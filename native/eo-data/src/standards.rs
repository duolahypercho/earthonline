//! California street standards, read from the same cited source the browser
//! game's table is generated from: `scripts/world-data/sources/california-street-standards.json`.
//! There are no street dimensions written as literals in this crate; every
//! width comes from an entry id here (the `caMetric()` rule of CLAUDE.md).

use anyhow::{Context, Result, anyhow};
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};

use crate::street_contract::{BikeStripOrderPolicy, SignStyleFamily};
use crate::{DataPaths, Road};

#[derive(Deserialize)]
struct Entry {
    id: String,
    #[serde(rename = "metricValue", default)]
    metric_value: Option<serde_json::Value>,
}

#[derive(Deserialize)]
struct Source {
    entries: Vec<Entry>,
}

#[derive(Clone)]
pub struct CaStandards {
    metric: HashMap<String, serde_json::Value>,
    /// Every id the table lists, verified or not: what a deviation may name.
    known: HashSet<String>,
}

/// Lane of an SF city street with no survey: SF Better Streets' 10 ft
/// (`SF_CITY_LANE_MIN_M` / `SURVEY_TRAVEL_LANE_M` in src/citygen/sf-data.js).
pub const CITY_LANE_ID: &str = "travel-lane-clearance-at-bulbout-auto-sf";
/// HDM 301.1 State route lane, 12 ft.
pub const STATE_LANE_ID: &str = "travel-lane-width-state-highway-min";
/// HDM 301.1 urban conventional State route posted <= 40 mph, 11 ft.
pub const STATE_URBAN_LANE_ID: &str = "travel-lane-width-state-highway-urban-low-speed-min";

impl CaStandards {
    pub fn load(paths: &DataPaths) -> Result<Self> {
        let p = paths.repo_root.join("scripts/world-data/sources/california-street-standards.json");
        let bytes = std::fs::read(&p).with_context(|| format!("reading {}", p.display()))?;
        Self::from_bytes(&bytes)
    }

    /// The same verified table for geometry built from embedded street inputs.
    pub fn bundled() -> Result<Self> {
        Self::from_bytes(include_bytes!("../../../scripts/world-data/sources/california-street-standards.json"))
    }

    fn from_bytes(bytes: &[u8]) -> Result<Self> {
        let src: Source = serde_json::from_slice(bytes)?;
        let known = src.entries.iter().map(|e| e.id.clone()).collect();
        let metric = src
            .entries
            .into_iter()
            .filter_map(|e| e.metric_value.filter(|v| !v.is_null()).map(|v| (e.id, v)))
            .collect();
        Ok(Self { metric, known })
    }

    /// `caMetric(id)` for a scalar entry. Errors when the source has no verified number.
    pub fn metric(&self, id: &str) -> Result<f64> {
        self.metric
            .get(id)
            .and_then(|v| v.as_f64())
            .ok_or_else(|| anyhow!("California street standard \"{id}\" has no verified scalar metric value"))
    }

    /// `caMetric(id, key)` for an entry whose metric is an object: the number under `key`.
    pub fn metric_key(&self, id: &str, key: &str) -> Result<f64> {
        self.metric
            .get(id)
            .and_then(|v| v.get(key))
            .and_then(|v| v.as_f64())
            .ok_or_else(|| anyhow!("California street standard \"{id}\" [{key}] has no verified scalar metric value"))
    }

    /// The metric value of an entry as the table holds it (an object or an
    /// array, for values no scalar accessor reads), or an error when the
    /// table has no verified value for it.
    pub fn metric_value(&self, id: &str) -> Result<&serde_json::Value> {
        self.metric.get(id).ok_or_else(|| anyhow!("California street standard \"{id}\" has no verified metric value"))
    }

    /// `caMetric(id, key)` for a `[lo, hi]` range under `key`.
    pub fn metric_range(&self, id: &str, key: &str) -> Result<[f64; 2]> {
        let v = self
            .metric
            .get(id)
            .and_then(|v| v.get(key))
            .and_then(|v| v.as_array())
            .ok_or_else(|| anyhow!("California street standard \"{id}\" [{key}] is not a range"))?;
        match (v.first().and_then(|x| x.as_f64()), v.get(1).and_then(|x| x.as_f64())) {
            (Some(a), Some(b)) => Ok([a, b]),
            _ => Err(anyhow!("California street standard \"{id}\" [{key}] is not a numeric range")),
        }
    }

    /// `caMetric(id, key)` for a table row: the numbers of the array under `key` (one per row).
    pub fn metric_list(&self, id: &str, key: &str) -> Result<Vec<f64>> {
        let v = self
            .metric
            .get(id)
            .and_then(|v| v.get(key))
            .and_then(|v| v.as_array())
            .ok_or_else(|| anyhow!("California street standard \"{id}\" [{key}] is not a list"))?;
        v.iter().map(|x| x.as_f64().ok_or_else(|| anyhow!("California street standard \"{id}\" [{key}] has a value that is not a number"))).collect()
    }

    /// `ceilToCm` in sf-data.js: a width drawn to the centimetre, never under its standard.
    pub fn ceil_to_cm(m: f64) -> f64 {
        (m * 100.0 - 1e-6).ceil() / 100.0
    }

    /// Class-model lane width of one way (`classLaneWidthOf` in sf-data.js):
    /// the HDM lane on a State route, else the 10 ft city lane.
    pub fn class_lane_width(&self, road: &Road) -> Result<f64> {
        let state = self.state_route_lane_min(road)?;
        Ok(if state > 0.0 { Self::ceil_to_cm(state) } else { Self::ceil_to_cm(self.metric(CITY_LANE_ID)?) })
    }

    /// `sfStateRouteLaneMin` in sf-data.js.
    pub fn state_route_lane_min(&self, road: &Road) -> Result<f64> {
        let hw = road.highway.trim().to_ascii_lowercase();
        if !is_sf_state_route(&hw, &road.name) {
            return Ok(0.0);
        }
        if hw == "motorway" || hw == "motorway_link" {
            return self.metric(STATE_LANE_ID);
        }
        let posted = if road.maxspeed.is_empty() { 0 } else { parse_speed_limit_kmh(&road.maxspeed) };
        if posted > parse_speed_limit_kmh("40 mph") {
            self.metric(STATE_LANE_ID)
        } else {
            self.metric(STATE_URBAN_LANE_ID)
        }
    }
}

/// `isSfStateRoute` in src/world/streets/california-street-standards.js.
pub fn is_sf_state_route(highway: &str, name: &str) -> bool {
    matches!(highway, "motorway" | "motorway_link" | "trunk" | "trunk_link") || {
        let n = name.trim().to_ascii_lowercase();
        highway == "primary" && (n == "sloat boulevard" || n == "skyline boulevard")
    }
}

/// `parseSpeedLimitKmh` in src/citygen/street-geometry.js.
pub fn parse_speed_limit_kmh(raw: &str) -> i64 {
    let v = raw.trim();
    if v.is_empty() {
        return 0;
    }
    let b = v.as_bytes();
    if b.len() >= 3 && b[0].is_ascii_uppercase() && b[1].is_ascii_uppercase() && b[2] == b':' {
        return 0;
    }
    let num_end = v.find(|c: char| !(c.is_ascii_digit() || c == '.')).unwrap_or(v.len());
    let Ok(speed) = v[..num_end].parse::<f64>() else { return 0 };
    let unit = v[num_end..].trim().to_ascii_lowercase();
    match unit.as_str() {
        "mph" => (speed * 1.609).round() as i64,
        "knots" => (speed * 1.852).round() as i64,
        "" | "km/h" | "kph" => speed.round() as i64,
        _ => 0,
    }
}

/// OSM highway classes this slice draws as carriageway ribbons. Footways,
/// paths, cycleways, pedestrian ways and steps are not drawn.
pub fn is_vehicle_way(highway: &str) -> bool {
    matches!(
        highway,
        "motorway"
            | "trunk"
            | "primary"
            | "secondary"
            | "tertiary"
            | "unclassified"
            | "residential"
            | "service"
            | "living_street"
            | "motorway_link"
            | "trunk_link"
            | "primary_link"
            | "secondary_link"
            | "tertiary_link"
            | "residential_link"
    )
}

// ---------------------------------------------------------------------------
// Game deviations (`CALIFORNIA_STREET_DEVIATIONS` / `caDeviation` in
// src/world/streets/california-street-standards.js, under the rules of
// Docs/CALIFORNIA-STREET-STANDARDS.md): a value that departs from the
// standard and from the survey is used only once the user has approved it in
// chat. An entry names the standard it departs from, the game value, the
// reason and the status; an approved entry also says who approved it and
// when. `deviation()` refuses anything else.
// ---------------------------------------------------------------------------

/// Where an entry stands. Only `Approved` can be read through `deviation()`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DeviationStatus {
    Pending,
    Approved,
    Rejected,
}

/// One recorded departure from a California street standard.
#[derive(Clone, Copy, Debug)]
pub struct Deviation {
    pub id: &'static str,
    /// The standards-table id the game value departs from (JS `standard`).
    pub standard: &'static str,
    /// Other standards-table ids of the same family the same value departs from.
    pub also: &'static [&'static str],
    /// The game value (JS `gameValue`).
    pub game_value: f64,
    /// What the game value is.
    pub unit: &'static str,
    pub reason: &'static str,
    pub status: DeviationStatus,
    /// Who approved it (JS `approvedBy`): a role, never a person's name or address.
    pub approved_by: Option<&'static str>,
    /// When (JS `approvedOn`, YYYY-MM-DD).
    pub approved_on: Option<&'static str>,
}

/// The reason every ground-plan entry carries.
const GROUND_PLAN_REASON: &str = "Street size, the street-size trial's variant (d): the city's ground plan was drawn 1.25 times \
wider about the map origin (every horizontal width of the street plan and the survey's horizontal distances; heights and models \
real size). Approved by the user in chat on 2026-11-15 and drawn until 2026-12-03, when the user withdrew it for a true 1:1 San \
Francisco (\"we need true SF in earth 1:1\"; \"Yes, go 1:1\"): every width is the surveyed or standard one again. \
`--ground-scale 1.25 --height-scale 1.25` still draws the trial for A/B.";

/// The game's recorded deviations. `ground-plan-*` record the one ground-plan
/// factor once per family of widths it changed, each against the standard
/// that governs that family's width where no survey exists (the JS registry
/// names one standard an entry; `also` lists the family's other table ids).
/// They and the terrain-heights entry are `Rejected` since 2026-12-03 (the
/// user withdrew the 1.25 plan for a true 1:1 city), so the drawn world is
/// the surveyed one; they stay recorded with what they were.
pub const CALIFORNIA_STREET_DEVIATIONS: &[Deviation] = &[
    Deviation {
        id: "ground-plan-travel-lanes",
        standard: CITY_LANE_ID,
        also: &[STATE_LANE_ID, STATE_URBAN_LANE_ID, "left-turn-lane-width-state-highway"],
        game_value: 1.25,
        unit: "times the surveyed or standard travel-lane width",
        reason: GROUND_PLAN_REASON,
        status: DeviationStatus::Rejected,
        approved_by: None,
        approved_on: None,
    },
    Deviation {
        id: "ground-plan-parking-lanes",
        standard: "parking-space-marking-layout",
        also: &["parking-stall-desirable-size", "parking-shoulder-width-state-highway"],
        game_value: 1.25,
        unit: "times the surveyed or standard parking-lane width",
        reason: GROUND_PLAN_REASON,
        status: DeviationStatus::Rejected,
        approved_by: None,
        approved_on: None,
    },
    Deviation {
        id: "ground-plan-bike-lanes",
        standard: "bike-lane-class-ii-width-min",
        also: &["bike-lane-class-ii-width-adjacent-parking", "bike-lane-class-ii-width-over-40mph", "bike-lane-class-iv-one-way-width"],
        game_value: 1.25,
        unit: "times the surveyed or standard bike-lane width",
        reason: GROUND_PLAN_REASON,
        status: DeviationStatus::Rejected,
        approved_by: None,
        approved_on: None,
    },
    Deviation {
        id: "ground-plan-buffers",
        standard: "bike-lane-buffer",
        also: &["bike-lane-class-iv-buffer", "shoulder-width-conventional-highway"],
        game_value: 1.25,
        unit: "times the surveyed or standard buffer and shoulder width",
        reason: GROUND_PLAN_REASON,
        status: DeviationStatus::Rejected,
        approved_by: None,
        approved_on: None,
    },
    Deviation {
        id: "ground-plan-medians",
        // The table's only median width is the two-way left-turn lane; a raised
        // median's width is surveyed only (the street contract's lane layout).
        standard: "twltl-width-state-highway",
        also: &[],
        game_value: 1.25,
        unit: "times the surveyed or standard median width",
        reason: GROUND_PLAN_REASON,
        status: DeviationStatus::Rejected,
        approved_by: None,
        approved_on: None,
    },
    Deviation {
        id: "ground-plan-sidewalks",
        standard: "sidewalk-width-sf-commercial-throughway",
        also: &[
            "sidewalk-width-sf-neighborhood-commercial",
            "sidewalk-width-sf-downtown-residential",
            "sidewalk-width-sf-residential-throughway",
            "sidewalk-width-sf-neighborhood-residential",
            "sidewalk-width-sf-industrial",
            "sidewalk-width-sf-mixed-use",
            "sidewalk-width-sf-parkway",
            "sidewalk-width-sf-park-edge",
            "sidewalk-width-sf-multi-way-boulevard",
            "sidewalk-width-sf-alley",
            "sidewalk-throughway-zone-sf",
            "sidewalk-frontage-zone-sf",
            "sidewalk-furnishing-zone-sf",
            "sidewalk-width-state-highway",
        ],
        game_value: 1.25,
        unit: "times the surveyed or standard sidewalk width",
        reason: GROUND_PLAN_REASON,
        status: DeviationStatus::Rejected,
        approved_by: None,
        approved_on: None,
    },
    // "keep the hills steep" (2026-11-16).
    Deviation {
        id: TERRAIN_HEIGHTS_DEVIATION,
        // The profile grades are what the decision keeps: with the plan 1.25 x
        // wider and the heights real, every grade was 1 / 1.25 of the surveyed
        // one; the heights above sea level follow the plan so each drawn grade
        // is the surveyed grade again (the table's grade limits are state
        // highway only; a city street's grade is surveyed only).
        standard: "ramp-profile-grade-max",
        also: &["connector-profile-grade-max", "freeway-profile-grade-max"],
        game_value: 1.25,
        unit: "times the surveyed terrain height above mean sea level (the ground-plan factor), so every drawn grade is the surveyed grade",
        reason: TERRAIN_HEIGHTS_REASON,
        status: DeviationStatus::Rejected,
        approved_by: None,
        approved_on: None,
    },
    Deviation {
        id: "signal-arm-ramp-junction-level",
        standard: "signal-mast-arm-caltrans",
        also: &["signal-mast-pole-top-caltrans"],
        game_value: 0.0,
        unit: "ft of mast-arm rise at a junction that meets a State route only through a freeway ramp (`motorway_link`, `trunk_link`): the city street's level arm (signal-mast-arm-sf-city-street)",
        reason: "Freeway-ramp junctions on city streets (5th St & Harrison St, 4th St & Bryant St, ...) drew Caltrans ES-7E's rising State-route arms because one approach is a ramp. Asked in chat whether those junctions should keep the State-route arm or take the city street's level arm; the user chose the level arm.",
        status: DeviationStatus::Approved,
        approved_by: Some("user (chat)"),
        approved_on: Some("2026-11-27"),
    },
    Deviation {
        id: "lot-stall-line-width",
        standard: "parking-lot-stall-marking",
        also: &["parking-space-markings"],
        game_value: 0.1016,
        unit: "m: the width of an off-street lot's white stall lines (and its access aisles' hatching), the narrower of CA MUTCD Section 3B.27's 4 to 6 in on-street stall lines",
        reason: "No source read sets the stripe of an ordinary off-street stall (CA MUTCD 3B.27 is on-street only; CBC 11B-502.2 says only that accessible spaces are marked to define their width), and the aerial survey cannot resolve a 4 in line. The car parks (`--lot-surface`) draw their stall lines and access-aisle hatching white at the on-street stall line's 4 in until a lot standard or a survey is found. Asked in chat (4 in white, 6 in white, or not yet); the user approved 4 in white.",
        status: DeviationStatus::Approved,
        approved_by: Some("user (chat)"),
        approved_on: Some("2026-12-01"),
    },
    Deviation {
        id: "garage-ramp-grade",
        standard: "driveway-state-highway",
        also: &["parking-garage-clear-height"],
        game_value: 0.15,
        unit: "rise over run of a parking garage's ramp between decks (`--garage-structures`): Caltrans' driveway grade-change limit (15 % from the gutter to the 5 ft point) applied to the whole ramp",
        reason: "No source read sets a garage ramp's grade (the CBC's parking-garage section is unread; OSM tags only the ramps' direction, up or down, on 8 aisles in SF). Asked in chat (15 %, 12 %, or sloped 6.67 % floors); the user chose 15 %: a 20 m ramp per 3.0 m deck, which fits small garages.",
        status: DeviationStatus::Approved,
        approved_by: Some("user (chat)"),
        approved_on: Some("2026-12-01"),
    },
    Deviation {
        id: "garage-aisle-arrows",
        standard: "arrow-marking-sizes",
        also: &["lane-use-arrow-warrant"],
        game_value: 5.4864,
        unit: "m: the length of a garage drive aisle's direction arrow (`--garage-arrows`), CA MUTCD Figure 3B-21(CA)'s 18 ft Type I lane-use arrow (18 x 3.5 ft, 1 ft stem), painted on a garage's decks on the aisle's centre line, off the road",
        reason: "The CA MUTCD's lane-use arrows are road markings; no source read sizes the direction arrows in a parking garage's drive aisles. The decks (`--garage-structures` with the deck finish) paint one straight arrow for each way of an aisle near that way's upstream end, on the aisle's centre line. Asked in chat (May garage aisles use the CA MUTCD road arrow sizes?); the user approved, then found the 10 ft arrow too small and off the aisle's middle: the 18 ft Type I arrow, about a car's length, centred between the rows.",
        status: DeviationStatus::Approved,
        approved_by: Some("user (chat)"),
        approved_on: Some("2026-12-02"),
    },
    Deviation {
        id: "garage-bay-stencil-height",
        standard: "word-marking-height",
        also: &["word-marking-spacing"],
        game_value: 0.3048,
        unit: "m: the letter height of the words stencilled at a garage bay's head (`--garage-bays`: CAR SHARE, RESERVED), 12 in, read from the aisle, a line a word where one line does not fit between the stall's lines",
        reason: "The CA MUTCD's word markings are road markings (6 ft letters, 4.5 ft below 25 mph): one word at that height cannot fit across a 2.57 m stall, and no source read sizes the words painted in a garage's stalls. 12 in is the common size of stall stencils; RESERVED fits across a stall at it, CAR SHARE on two lines. Asked in chat (12 in, 18 in or 24 in; the user asked for the most realistic choice that leaves the world's layout alone, then approved 12 in).",
        status: DeviationStatus::Approved,
        approved_by: Some("user (chat)"),
        approved_on: Some("2026-12-02"),
    },
    // The frontage workflow (2026-12-09) relayed "guards 36 in for 1-2 unit
    // dwellings (CRC)"; the sources read give 42 in for California dwellings,
    // so the value is recorded here, pending the user's own word in chat.
    Deviation {
        id: DWELLING_GUARD_36IN_DEVIATION,
        standard: "dwelling-stair-guard-crc",
        also: &["guard-height-cbc-1015"],
        game_value: 0.9144,
        unit: "m: the guard height on a one- or two-unit dwelling's stair, landing or yard wall (36 in, the national model code's IRC R312.1.2 dwelling guard)",
        reason: "The frontage design (frontage-design-v2.md, decision 3) asked whether dwelling guards take 42 in or the model code's 36 in; the frontage workflow's task text (2026-12-09) relayed the owner's choice as \"guards 36 in for 1-2 unit dwellings (CRC) and 42 in for 3+ units (CBC)\". The California sources read say 42 in for dwellings too: the 2025 CRC handout of a California building division (`dwelling-stair-guard-crc`) and other California CRC handouts found in a web search. Relayed text is not the user's word in chat, and the value departs from the sourced California row, so it stays pending until the user approves it in chat; until then dwelling guards are 42 in.",
        status: DeviationStatus::Pending,
        approved_by: None,
        approved_on: None,
    },
];

/// The pending entry that would set a one- or two-unit dwelling's guard to 36 in.
pub const DWELLING_GUARD_36IN_DEVIATION: &str = "dwelling-guard-height-36in";

/// the entry that makes the terrain heights follow the ground plan.
pub const TERRAIN_HEIGHTS_DEVIATION: &str = "ground-plan-terrain-heights";

/// The reason the terrain-heights entry carries.
const TERRAIN_HEIGHTS_REASON: &str = "Keep the hills steep: with the ground plan 1.25 times wider and the heights real, every \
slope was 1 / 1.25 of the surveyed one, so the terrain height above mean sea level was multiplied by the ground-plan factor and \
every grade was the surveyed grade again. Approved by the user in chat on 2026-11-16; withdrawn with the ground plan on \
2026-12-03 (a true 1:1 city): with the plan surveyed, the surveyed heights give the surveyed grades.";

/// true when the approved terrain-heights entry makes the heights
/// follow the ground plan (its factor must equal the ground-plan factor).
pub fn terrain_heights_follow_plan() -> Result<bool> {
    terrain_heights_follow_plan_in(CALIFORNIA_STREET_DEVIATIONS)
}

/// `terrain_heights_follow_plan` over `registry`: false when the entry is
/// absent or rejected; an error when it is pending, approved without its
/// record, or its factor is not the ground-plan factor.
pub fn terrain_heights_follow_plan_in(registry: &[Deviation]) -> Result<bool> {
    if registry.iter().find(|d| d.id == TERRAIN_HEIGHTS_DEVIATION).is_none_or(|d| d.status == DeviationStatus::Rejected) {
        return Ok(false);
    }
    let v = deviation_in(registry, TERRAIN_HEIGHTS_DEVIATION)?;
    let p = ground_plan_scale_in(registry)?;
    if v != p {
        return Err(anyhow!("deviation \"{TERRAIN_HEIGHTS_DEVIATION}\" is {v}, the ground-plan factor {p}"));
    }
    Ok(true)
}

/// The entries the ground-plan factor is read through (one per width family).
pub const GROUND_PLAN_DEVIATIONS: &[&str] = &["ground-plan-travel-lanes", "ground-plan-parking-lanes", "ground-plan-bike-lanes", "ground-plan-buffers", "ground-plan-medians", "ground-plan-sidewalks"];

/// `caDeviation(id)` over `registry`: the game value of an approved entry; an
/// error for an unknown id, an entry that is not approved, or one approved
/// without `approved_by` / `approved_on`.
pub fn deviation_in(registry: &[Deviation], id: &str) -> Result<f64> {
    let d = registry.iter().find(|d| d.id == id).ok_or_else(|| anyhow!("no recorded deviation \"{id}\""))?;
    if d.status != DeviationStatus::Approved {
        return Err(anyhow!("deviation \"{id}\" is {:?}, not approved by the user", d.status));
    }
    if d.approved_by.is_none_or(|s| s.trim().is_empty()) || d.approved_on.is_none_or(|s| s.trim().is_empty()) {
        return Err(anyhow!("deviation \"{id}\" is approved without approvedBy/approvedOn"));
    }
    Ok(d.game_value)
}

/// `caDeviation(id)` over the game's registry.
pub fn deviation(id: &str) -> Result<f64> {
    deviation_in(CALIFORNIA_STREET_DEVIATIONS, id)
}

/// The ground-plan factor read through every `GROUND_PLAN_DEVIATIONS` entry of
/// `registry`: 1.0 (the surveyed plan) when every one is absent or rejected;
/// otherwise each must be approved, and all must carry the same value.
pub fn ground_plan_scale_in(registry: &[Deviation]) -> Result<f64> {
    if GROUND_PLAN_DEVIATIONS.iter().all(|id| registry.iter().find(|d| d.id == *id).is_none_or(|d| d.status == DeviationStatus::Rejected)) {
        return Ok(1.0);
    }
    let mut value: Option<f64> = None;
    for id in GROUND_PLAN_DEVIATIONS {
        let v = deviation_in(registry, id)?;
        if !(v.is_finite() && v > 0.0) {
            return Err(anyhow!("deviation \"{id}\" has no usable factor ({v})"));
        }
        match value {
            None => value = Some(v),
            Some(w) if w == v => {}
            Some(w) => return Err(anyhow!("ground-plan deviations disagree: \"{id}\" is {v}, the others {w}")),
        }
    }
    value.ok_or_else(|| anyhow!("no ground-plan deviation recorded"))
}

/// The ground-plan factor: the default of `groundscale::scale()` (1.0, the
/// surveyed plan, since the 1.25 entries were withdrawn on 2026-12-03).
pub fn ground_plan_scale() -> Result<f64> {
    ground_plan_scale_in(CALIFORNIA_STREET_DEVIATIONS)
}

impl CaStandards {
    /// The browser verifier's deviation check (A) over a native registry:
    /// unique ids; every entry names a standard the table has (its `also` ids
    /// too), carries a reason and a finite game value; an approved entry
    /// carries `approved_by` and `approved_on`.
    pub fn check_deviations(&self, registry: &[Deviation]) -> Result<()> {
        let mut seen = HashSet::new();
        for d in registry {
            if !seen.insert(d.id) {
                return Err(anyhow!("deviation \"{}\" is recorded twice", d.id));
            }
            for s in std::iter::once(&d.standard).chain(d.also.iter()) {
                if !self.known.contains(*s) {
                    return Err(anyhow!("deviation \"{}\" names unknown standard \"{s}\"", d.id));
                }
            }
            if d.reason.trim().is_empty() || !d.game_value.is_finite() {
                return Err(anyhow!("deviation \"{}\" needs standard, gameValue, reason, status", d.id));
            }
            if d.status == DeviationStatus::Approved && (d.approved_by.is_none_or(|s| s.trim().is_empty()) || d.approved_on.is_none_or(|s| s.trim().is_empty())) {
                return Err(anyhow!("deviation \"{}\" is approved without approvedBy/approvedOn", d.id));
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod deviation_tests {
    use super::*;

    fn entry(id: &'static str, status: DeviationStatus, by: Option<&'static str>, on: Option<&'static str>, v: f64) -> Deviation {
        Deviation { id, standard: CITY_LANE_ID, also: &[], game_value: v, unit: "", reason: "test", status, approved_by: by, approved_on: on }
    }

    #[test]
    fn lookup_refuses_anything_not_approved() {
        let reg = [
            entry("a", DeviationStatus::Approved, Some("user (chat)"), Some("2026-11-15"), 1.25),
            entry("p", DeviationStatus::Pending, None, None, 1.25),
            entry("r", DeviationStatus::Rejected, None, None, 1.25),
            entry("nb", DeviationStatus::Approved, None, Some("2026-11-15"), 1.25),
            entry("no", DeviationStatus::Approved, Some("user (chat)"), None, 1.25),
        ];
        assert_eq!(deviation_in(&reg, "a").unwrap(), 1.25);
        for id in ["p", "r", "nb", "no", "missing"] {
            assert!(deviation_in(&reg, id).is_err(), "{id} must be refused");
        }
    }

    /// The registry as it stood from 2026-11-16 to 2026-12-03: the 1.25 plan
    /// and the terrain heights approved.
    fn trial_registry() -> Vec<Deviation> {
        CALIFORNIA_STREET_DEVIATIONS
            .iter()
            .map(|d| {
                let on = match d.id {
                    TERRAIN_HEIGHTS_DEVIATION => "2026-11-16",
                    id if GROUND_PLAN_DEVIATIONS.contains(&id) => "2026-11-15",
                    _ => return *d,
                };
                Deviation { status: DeviationStatus::Approved, approved_by: Some("user (chat)"), approved_on: Some(on), ..*d }
            })
            .collect()
    }

    #[test]
    fn ground_plan_factor_needs_every_family_approved_and_equal() {
        // withdrawn on 2026-12-03: the surveyed plan
        assert_eq!(ground_plan_scale().unwrap(), 1.0, "the 1.25 plan is withdrawn: the city is drawn 1:1");
        let reg: Vec<Deviation> = CALIFORNIA_STREET_DEVIATIONS.iter().copied().filter(|d| !GROUND_PLAN_DEVIATIONS.contains(&d.id)).collect();
        assert_eq!(ground_plan_scale_in(&reg).unwrap(), 1.0, "no ground-plan entry: the surveyed plan");
        let trial = trial_registry();
        assert_eq!(ground_plan_scale_in(&trial).unwrap(), 1.25, "every family approved: the trial's factor");
        let mut reg = trial.clone();
        reg[2].status = DeviationStatus::Pending;
        assert!(ground_plan_scale_in(&reg).is_err(), "one pending family refuses the factor");
        let mut reg = trial.clone();
        reg[3].status = DeviationStatus::Rejected;
        assert!(ground_plan_scale_in(&reg).is_err(), "one rejected family among approved ones refuses the factor");
        let mut reg = trial.clone();
        reg[0].game_value = 1.2;
        assert!(ground_plan_scale_in(&reg).is_err(), "families that disagree refuse the factor");
        let reg: Vec<Deviation> = trial.iter().copied().filter(|d| d.id != "ground-plan-medians").collect();
        assert!(ground_plan_scale_in(&reg).is_err(), "a missing family refuses the factor");
    }

    #[test]
    fn every_entry_is_well_formed_and_names_no_person() {
        for d in CALIFORNIA_STREET_DEVIATIONS {
            assert!(!d.reason.contains('@'), "{}: no address in the record", d.id);
            // the six width families (2026-11-15) and the terrain heights (2026-11-16) were
            // withdrawn on 2026-12-03; the level arms at freeway-ramp junctions (2026-11-27) stand.
            if GROUND_PLAN_DEVIATIONS.contains(&d.id) || d.id == TERRAIN_HEIGHTS_DEVIATION {
                assert_eq!(d.status, DeviationStatus::Rejected, "{}", d.id);
                assert!(d.reason.contains("2026-12-03"), "{}: the record says when it was withdrawn", d.id);
                continue;
            }
            // relayed by the frontage workflow on 2026-12-09, not yet the user's word in chat
            if d.id == DWELLING_GUARD_36IN_DEVIATION {
                assert_eq!(d.status, DeviationStatus::Pending, "{}", d.id);
                assert!(d.approved_by.is_none() && d.approved_on.is_none(), "{}", d.id);
                continue;
            }
            assert_eq!(d.status, DeviationStatus::Approved, "{}", d.id);
            assert_eq!(d.approved_by, Some("user (chat)"), "{}", d.id);
            // the level arms at freeway-ramp junctions on 2026-11-27, the car parks' stall lines
            // and garage ramps on 2026-12-01, the garages' aisle arrows and bay words on 2026-12-02.
            let on = match d.id {
                "signal-arm-ramp-junction-level" => "2026-11-27",
                "lot-stall-line-width" | "garage-ramp-grade" => "2026-12-01",
                "garage-aisle-arrows" | "garage-bay-stencil-height" => "2026-12-02",
                _ => panic!("{}: an entry this test does not know", d.id),
            };
            assert_eq!(d.approved_on, Some(on), "{}", d.id);
        }
        assert_eq!(CALIFORNIA_STREET_DEVIATIONS.len(), GROUND_PLAN_DEVIATIONS.len() + 7);
        assert!(deviation(DWELLING_GUARD_36IN_DEVIATION).is_err(), "a pending entry cannot be read");
        assert_eq!(deviation("garage-bay-stencil-height").unwrap(), 0.3048, "the garages' bay words: 12 in");
        assert_eq!(deviation("garage-aisle-arrows").unwrap(), 5.4864, "the garages' aisle arrows: 18 ft");
        assert_eq!(deviation("garage-ramp-grade").unwrap(), 0.15, "the garages' ramps: 15 %");
        assert_eq!(deviation("lot-stall-line-width").unwrap(), 0.1016, "the car parks' stall lines: 4 in");
        assert_eq!(deviation("signal-arm-ramp-junction-level").unwrap(), 0.0, "the ramp junctions' level arm: no rise");
        assert!(deviation("ground-plan-sidewalks").is_err(), "a withdrawn entry cannot be read");
    }

    #[test]
    fn terrain_heights_follow_the_plan_only_when_approved_and_equal() {
        // hills: withdrawn with the plan on 2026-12-03
        assert!(!terrain_heights_follow_plan().unwrap(), "the surveyed heights");
        let trial = trial_registry();
        assert!(terrain_heights_follow_plan_in(&trial).unwrap(), "the trial's heights followed its plan");
        let i = trial.iter().position(|d| d.id == TERRAIN_HEIGHTS_DEVIATION).unwrap();
        let mut reg = trial.clone();
        reg[i].status = DeviationStatus::Pending;
        assert!(terrain_heights_follow_plan_in(&reg).is_err(), "a pending entry refuses");
        let mut reg = trial.clone();
        reg[i].game_value = 1.2;
        assert!(terrain_heights_follow_plan_in(&reg).is_err(), "a factor other than the plan's refuses");
        let mut reg = trial.clone();
        reg[i].status = DeviationStatus::Rejected;
        assert!(!terrain_heights_follow_plan_in(&reg).unwrap(), "a rejected entry: heights stay surveyed");
        let reg: Vec<Deviation> = trial.iter().copied().filter(|d| d.id != TERRAIN_HEIGHTS_DEVIATION).collect();
        assert!(!terrain_heights_follow_plan_in(&reg).unwrap(), "no entry: heights stay surveyed");
    }
}

// ---------------------------------------------------------------------------
// Worldwide hierarchical multi-region street rulebook registry (D1).
// Preserves CaStandards and california-street-standards.json 100% untouched
// and binding for San Francisco, while allowing any jurisdiction worldwide
// (city -> state -> country fallback) with zero region-specific Rust branches.
// An entry with no verified metricValue across the entire parent chain returns
// an Err and never becomes a silent default.
// ---------------------------------------------------------------------------

/// Driving handedness of a jurisdiction. Mirrors lane order, turn paths, stop
/// bars, signal heads, emergency pull-over side, and curbside parking polarity.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum DrivingSide {
    #[default]
    Right,
    Left,
}

impl DrivingSide {
    /// +1.0 for Right-Hand Traffic (RHT), -1.0 for Left-Hand Traffic (LHT),
    /// matching `drivingSideSign` in street-options.
    #[inline]
    pub const fn sign(self) -> f64 {
        match self {
            DrivingSide::Right => 1.0,
            DrivingSide::Left => -1.0,
        }
    }

    #[inline]
    pub const fn sign_i8(self) -> i8 {
        match self {
            DrivingSide::Right => 1,
            DrivingSide::Left => -1,
        }
    }

    /// Lateral sign of the curbside side of forward travel (+1 right in RHT, -1 left in LHT).
    #[inline]
    pub const fn curb_side_sign(self) -> f64 {
        self.sign()
    }

    /// Lateral sign in `(dz, -dx)` left-normal coordinates toward the passing lane
    /// (`+1.0` left in RHT, `-1.0` right in LHT).
    #[inline]
    pub const fn passing_side_sign(self) -> f64 {
        self.sign()
    }

    /// Mirror a right-hand-traffic lateral offset into this jurisdiction's handedness.
    #[inline]
    pub fn mirror_lateral(self, lateral_rht: f64) -> f64 {
        lateral_rht * self.sign()
    }

    /// True when roundabouts circulate clockwise (Left-Hand Traffic, e.g. UK, Japan);
    /// false when they circulate counter-clockwise (Right-Hand Traffic, e.g. US, NL, UN Vienna).
    #[inline]
    pub const fn roundabout_clockwise(self) -> bool {
        matches!(self, DrivingSide::Left)
    }
}

/// Regional rule for clearing an approaching emergency vehicle corridor.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum EmergencyCorridorRule {
    /// Pull to the curb/shoulder side (`DrivingSide::curb_side_sign()`), e.g., CA CVC §21806 / Japan Art. 40.
    #[default]
    CurbPullOver,
    /// Multi-lane European emergency corridor between inner and adjacent lanes (*Rettungsgasse*).
    CenterRettungsgasse,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum CenterLineColor {
    Yellow,
    White,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum CrosswalkStyle {
    Continental,
    Zebra,
    Ladder,
    Transverse,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum SignalPlacementStyle {
    FarSideMastArm,
    NearSidePole,
    HorizontalOverhead,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RulebookMeta {
    pub id: String,
    pub name: String,
    #[serde(default)]
    pub parent: Option<String>,
    pub driving_side: DrivingSide,
    pub emergency_corridor_rule: EmergencyCorridorRule,
    pub center_line_color: CenterLineColor,
    pub crosswalk_style: CrosswalkStyle,
    pub signal_placement: SignalPlacementStyle,
    pub turn_on_red_allowed: bool,
    #[serde(default)]
    pub sign_style: SignStyleFamily,
    #[serde(default)]
    pub bike_strip_order: BikeStripOrderPolicy,
    /// Whether class minimums include the curb top. Widths supplied by
    /// surveys are normalized separately by the street importer.
    #[serde(default)]
    pub sidewalk_width_includes_curb: bool,
}

#[derive(Deserialize)]
struct RulebookFile {
    #[serde(default)]
    jurisdiction: Option<RulebookMeta>,
    entries: Vec<Entry>,
}

/// One loaded jurisdiction layer (e.g., city, state, or country).
#[derive(Clone, Debug)]
pub struct RulebookLayer {
    pub id: String,
    pub meta: Option<RulebookMeta>,
    metric: HashMap<String, serde_json::Value>,
    known: HashSet<String>,
}

impl RulebookLayer {
    pub fn from_bytes(fallback_id: &str, bytes: &[u8]) -> Result<Self> {
        let src: RulebookFile = serde_json::from_slice(bytes)?;
        let id = src.jurisdiction.as_ref().map(|m| m.id.clone()).unwrap_or_else(|| fallback_id.to_string());
        let known = src.entries.iter().map(|e| e.id.clone()).collect();
        let metric = src
            .entries
            .into_iter()
            .filter_map(|e| e.metric_value.filter(|v| !v.is_null()).map(|v| (e.id, v)))
            .collect();
        Ok(Self { id, meta: src.jurisdiction, metric, known })
    }
}

/// Canonical ID of the international UN Vienna Convention / UNECE / ISO baseline rulebook.
pub const UN_VIENNA_BASELINE_ID: &str = "un-vienna-baseline";

/// Canonical ID of the United Kingdom / London TSRGD + DMRB + LTN 1/20 rulebook.
pub const LONDON_UK_ID: &str = "london-uk";

/// Hierarchical worldwide street rulebook (`city -> state -> country -> un-vienna-baseline`).
/// Every lookup checks the most-specific layer first and walks up to its parent(s).
/// Missing or unverified (`null`) values return `Err` — never a silent default.
#[derive(Clone, Debug)]
pub struct Rulebook {
    pub meta: RulebookMeta,
    /// Ordered most-specific first (e.g. `[city, state, country, un-vienna-baseline]`).
    layers: Vec<RulebookLayer>,
}

/// An accessible parking space's minimum size (`parking-accessible-space`), metres.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AccessibleSpace {
    pub car_width: f64,
    pub van_width: f64,
    pub length: f64,
    /// A van space may be this narrow where its aisle is `wide_aisle_width`.
    pub van_width_with_wide_aisle: f64,
    pub wide_aisle_width: f64,
}

/// An accessible space's access aisle and its marking (`parking-accessible-access-aisle`), metres.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AccessibleAisle {
    pub width: f64,
    pub hatch_spacing_max: f64,
    pub no_parking_letter_height_min: f64,
}

/// The accessible spaces a parking facility needs (`parking-accessible-count`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AccessibleCount {
    pub accessible: u32,
    /// Of `accessible`, how many are van spaces.
    pub van: u32,
}

/// Cited urban roadside and overhead sign mounting clearances (`sign-mounting-height-urban`), metres.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SignMountingHeight {
    pub min_m: f64,
    pub secondary_sign_min_m: f64,
    pub overhead_min_m: f64,
    pub overhead_state_highway_min_m: f64,
}

/// Cited urban sign lateral clearances from curb face (`sign-lateral-offset-urban`), metres.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SignLateralOffset {
    pub typical_from_curb_face_m: f64,
    pub min_where_limited_m: f64,
}

/// Cited STOP sign plate dimensions (`stop-sign-size`), metres.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StopSignSize {
    pub single_lane_conventional_m: f64,
    pub multi_lane_conventional_m: f64,
    pub expressway_m: f64,
    pub oversized_m: f64,
}

/// Cited overhead traffic signal mounting heights above carriageway (`signal-mounting-height-over-roadway`), metres.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SignalOverheadHeight {
    pub min_m: f64,
    pub guidance_min_m: f64,
    pub max_top_guidance_m: f64,
}

/// Cited side/pole traffic signal mounting heights (`signal-mounting-height-side`), metres.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SignalSideHeight {
    pub min_above_sidewalk_m: f64,
    pub min_median_near_side_m: f64,
    pub max_vertical_face_m: f64,
    pub max_horizontal_face_m: f64,
}

/// Cited curb-extension bulb-out return radii (`bulbout-return-radii-sf`), metres.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BulboutReturnRadii {
    pub inner_m: f64,
    pub outer_m: f64,
    pub reduced_inner_m: f64,
}

/// Cited reverse-curve curb-extension bulb-out transition (`bulbout-transition-sfpw`), metres.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BulboutTransition {
    pub r1_m: f64,
    pub r2_m: f64,
    pub length_for_4ft_widening_m: f64,
    pub length_for_6ft_widening_m: f64,
    pub length_for_8ft_widening_m: f64,
}

impl BulboutTransition {
    /// Reverse-curve transition length for a bulb-out widening `widening_m` (`L = (R1+R2) sin(arccos((R1+R2-X)/(R1+R2)))`).
    #[inline]
    pub fn length_for_widening(&self, widening_m: f64) -> f64 {
        let r = self.r1_m + self.r2_m;
        if r <= 0.0 || widening_m <= 0.0 {
            return 0.0;
        }
        let w = widening_m.min(r);
        (r * r - (r - w) * (r - w)).max(0.0).sqrt()
    }
}

/// Cited accessible parking upright ISA & tow-away sign dimensions (`parking-accessible-signs`), metres / m^2.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AccessibleSignSpec {
    pub bottom_height_min_m: f64,
    pub bottom_height_in_circulation_path_min_m: f64,
    pub sign_area_min_m2: f64,
    pub tow_away_sign_width_min_m: f64,
    pub tow_away_sign_height_min_m: f64,
    pub tow_away_letter_height_min_m: f64,
}

/// Cited grade-crossing transverse stop bar setback (`rail-crossing-stop-bar-setback`), metres.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RailCrossingStopBarSpec {
    pub min_from_nearest_rail_m: f64,
    pub upstream_from_gate_m: f64,
}

/// Cited freeway/ramp neutral gore chevron marking dimensions (`gore-chevron-marking`), metres & degrees.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GoreChevronSpec {
    pub channelizing_line_width_m: f64,
    pub chevron_width_m: f64,
    pub spacing_min_m: f64,
    pub spacing_typical_m: f64,
    pub angle_deg: f64,
}

/// Cited yield-line / shark-teeth triangle marking dimensions (`yield-line-shark-teeth`), metres.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct YieldSharkTeethSpec {
    pub base_min_m: f64,
    pub base_max_m: f64,
    pub height_min_m: f64,
    pub height_max_m: f64,
    pub spacing_min_m: f64,
    pub spacing_max_m: f64,
}

/// Cited mini-roundabout traversable central dome & inscribed circle bounds (`mini-roundabout-dome-max-diameter`), metres.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MiniRoundaboutDomeSpec {
    pub dome_min_diameter_m: f64,
    pub dome_max_diameter_m: f64,
    pub dome_max_height_m: f64,
    pub inscribed_diameter_min_m: f64,
    pub inscribed_diameter_max_m: f64,
}

/// Cited pedestrian refuge / splitter island minimum and preferred widths (`pedestrian-refuge-island-min-width`), metres.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PedestrianRefugeSpec {
    pub min_width_m: f64,
    pub preferred_width_m: f64,
    pub cut_through_clear_width_min_m: f64,
}

/// Cited freeway ramp meter default timing and stop-bar setback (`ramp-meter-default-timing`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RampMeterDefaults {
    pub green_s: f64,
    pub red_min_s: f64,
    pub cycle_min_s: f64,
    pub cycle_max_s: f64,
    pub cars_per_green: u8,
    pub stop_line_setback_from_signal_m: f64,
}

/// Cited UK TSRGD 2016 Diag 1003A double-broken Give Way transverse marking (`uk-give-way-double-broken-line`), metres.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GiveWayDoubleBrokenSpec {
    pub line_width_m: f64,
    pub mark_length_m: f64,
    pub gap_length_m: f64,
    pub row_spacing_m: f64,
}

/// Cited UK TSRGD 2016 Diag 1023A inverted hollow Give Way road triangle (`uk-give-way-road-triangle`), metres.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GiveWayTriangleSpec {
    pub minor_width_m: f64,
    pub minor_length_m: f64,
    pub urban_width_m: f64,
    pub urban_length_m: f64,
    pub high_speed_width_m: f64,
    pub high_speed_length_m: f64,
    pub setback_min_m: f64,
    pub setback_max_m: f64,
}

/// Cited UK TSRGD 2016 Diag 1001.3 / Schedule 14 Part 2 crossing zig-zag controlled area (`uk-zebra-zigzag-controlled-area`), metres & mark counts.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ZigZagCrossingSpec {
    pub line_width_m: f64,
    pub mark_pitch_m: f64,
    pub lateral_offset_m: f64,
    pub standard_marks: u32,
    pub standard_length_m: f64,
    pub min_marks: u32,
    pub min_length_m: f64,
    pub max_marks: u32,
    pub max_length_m: f64,
}

/// Cited UK TSRGD 2016 Diag 1043 yellow cross-hatched box junction marking (`uk-yellow-box-junction`), metres & degrees.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct YellowBoxJunctionSpec {
    pub boundary_line_width_min_m: f64,
    pub boundary_line_width_max_m: f64,
    pub diagonal_line_width_min_m: f64,
    pub diagonal_line_width_max_m: f64,
    pub diagonal_spacing_min_m: f64,
    pub diagonal_spacing_max_m: f64,
    pub angle_deg: f64,
}

/// Cited UK TSRGD 2016 Schedule 14 & TSM Chapter 6 primary near-side + secondary far-side signal siting (`uk-signal-primary-secondary-placement`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct UkSignalSitingSpec {
    pub primary_near_side: bool,
    pub secondary_far_side: bool,
    pub red_amber_starting_s: f64,
    pub leaving_amber_s: f64,
}

/// Cited public stairway and continuous circular handrail dimensions read strictly from
/// the active `Rulebook` (`stair-riser-height`, `stair-tread-depth`, `stair-landing-depth`,
/// `stair-flight-rise-max`, `public-stair-circular-handrail`, and `ramp-running-slope-max`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StairStandards {
    pub riser_min_m: f64,
    pub riser_max_m: f64,
    pub tread_min_m: f64,
    pub landing_depth_m: f64,
    pub flight_rise_max_m: f64,
    pub handrail_height_min_m: f64,
    pub handrail_height_max_m: f64,
    pub handrail_diameter_min_m: f64,
    pub handrail_diameter_max_m: f64,
    pub handrail_extension_min_m: f64,
    /// Maximum accessible pedestrian ramp running slope (ratio, e.g. 0.0833 = 1:12 in CA);
    /// pedestrian flanks steeper than this transition to stepped stairways with handrails.
    pub ramp_slope_max: f64,
}

impl StairStandards {
    /// Nominal gripping height above stair nosings (midpoint of jurisdiction bounds).
    #[inline]
    pub fn handrail_height_m(&self) -> f64 {
        0.5 * (self.handrail_height_min_m + self.handrail_height_max_m)
    }

    /// Nominal tubular steel circular handrail outer diameter (midpoint of jurisdiction bounds).
    #[inline]
    pub fn handrail_diameter_m(&self) -> f64 {
        0.5 * (self.handrail_diameter_min_m + self.handrail_diameter_max_m)
    }
}

/// Who a frontage element serves, which picks its stair and guard rows: a
/// one- or two-unit dwelling (the California Residential Code) or anything
/// else (the California Building Code). Frontage design v2, section 7.3.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FrontageOccupancy {
    /// One or two dwelling units (CRC).
    Dwelling,
    /// Three or more units, or not a dwelling (CBC).
    Other,
}

impl FrontageOccupancy {
    /// The occupancy of a building with `units` dwelling units (the
    /// assessor's `residentialUnits`): one or two units are a CRC dwelling.
    pub fn from_units(units: u32) -> Self {
        if (1..=2).contains(&units) { FrontageOccupancy::Dwelling } else { FrontageOccupancy::Other }
    }
}

/// The stair, landing and guard rows of one occupancy, metres.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FrontageStairRows {
    pub riser_min_m: f64,
    pub riser_max_m: f64,
    pub tread_min_m: f64,
    /// Largest difference between risers (or treads) of one flight.
    pub variation_max_m: f64,
    pub width_min_m: f64,
    pub landing_depth_min_m: f64,
    pub flight_rise_max_m: f64,
    /// A handrail from this many risers on (dwellings); 0: every stair (CBC).
    pub handrail_risers_min: u32,
    pub handrail_height_m: [f64; 2],
    pub guard_height_m: f64,
    /// A guard on an open stair side that is also the handrail.
    pub guard_as_handrail_m: [f64; 2],
}

/// Every standards value the frontage planner and its census read
/// (frontage design v2, sections 7, 8 and 11), from the active `Rulebook`.
/// A jurisdiction missing a row errors: the element that needs it is not
/// built (P5). Measurement tolerances are not here (design 8.4).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FrontageStandards {
    pub dwelling: FrontageStairRows,
    pub other: FrontageStairRows,
    /// A walking surface more than this over the grade within `guard_zone_m` needs a guard.
    pub guard_drop_m: f64,
    pub guard_zone_m: f64,
    pub guard_opening_sphere_m: f64,
    pub stair_triangle_sphere_m: f64,
    /// A dwelling's outside landing may sit this far under its floor.
    pub landing_drop_dwelling_m: f64,
    pub landing_slope_max: f64,
    pub threshold_max_m: f64,
    pub level_change_max_m: f64,
    /// The bottom riser on a sloping walk: its slope across the stair's width.
    pub bottom_riser_slope_max: f64,
    pub shop_entry_steps_max: f64,
    pub ramp_slope_max: f64,
    /// Sidewalk slab (the base band's embed under the walk).
    pub walk_slab_thickness_m: f64,
    /// The walk rises this much per unit run from the curb to the property line.
    pub walk_cross_slope: f64,
    /// Street grade over which the walk may be stepped.
    pub stepped_walk_grade: f64,
    /// Walk grade over which a rough finish is required.
    pub rough_walk_grade: f64,
    pub throughway_m: f64,
    pub encroachment_width_share_max: f64,
    pub encroachment_area_share_max: f64,
    pub warp_rail_min_m: f64,
    /// Stairs and landings in a front setback: share of the lot's width.
    pub setback_stair_width_share_max: f64,
    pub setback_railing_max_m: f64,
    pub garage_door_red_zone_m: f64,
}

impl Rulebook {
    /// The frontage rows (`dwelling-stair-guard-crc`, `dwelling-stair-crc`,
    /// `stair-*`, `guard-*`, `exterior-door-landing-drop-dwelling`,
    /// `sidewalk-*`, `minor-sidewalk-encroachment-*`,
    /// `warped-driveway-encroachment-sf`, `front-setback-stairs-fences-sf`,
    /// `garage-door-width-sf-rdg`). A dwelling's guard height is the
    /// California row's unless the user approves
    /// `DWELLING_GUARD_36IN_DEVIATION`.
    pub fn frontage_standards(&self) -> Result<FrontageStandards> {
        let crc = "dwelling-stair-guard-crc";
        let hr = self.metric_range("public-stair-circular-handrail", "height")?;
        let guard_dwelling = match deviation(DWELLING_GUARD_36IN_DEVIATION) {
            Ok(v) => v,
            Err(_) => self.metric_key(crc, "guardHeightMin")?,
        };
        let variation = self.metric_key(crc, "variationMax")?;
        let as_handrail = [self.metric_key(crc, "guardAsHandrailHeightMin")?, self.metric_key(crc, "guardAsHandrailHeightMax")?];
        let dwelling = FrontageStairRows {
            riser_min_m: self.metric_key("stair-riser-height", "min")?,
            riser_max_m: self.metric_key(crc, "riserMax")?,
            tread_min_m: self.metric_key(crc, "treadMin")?,
            variation_max_m: variation,
            width_min_m: self.metric_key(crc, "widthMin")?,
            landing_depth_min_m: self.metric_key("dwelling-stair-crc", "landingDepthMin")?,
            flight_rise_max_m: self.metric_key("dwelling-stair-crc", "flightRiseMax")?,
            handrail_risers_min: self.metric_key(crc, "handrailRisersMin")? as u32,
            handrail_height_m: [self.metric_key(crc, "handrailHeightMin")?, self.metric_key(crc, "handrailHeightMax")?],
            guard_height_m: guard_dwelling,
            guard_as_handrail_m: as_handrail,
        };
        let other = FrontageStairRows {
            riser_min_m: self.metric_key("stair-riser-height", "min")?,
            riser_max_m: self.metric_key("stair-riser-height", "max")?,
            tread_min_m: self.metric("stair-tread-depth")?,
            variation_max_m: variation,
            width_min_m: self.metric_key(crc, "widthMin")?,
            landing_depth_min_m: self.metric("stair-landing-depth")?,
            flight_rise_max_m: self.metric("stair-flight-rise-max")?,
            handrail_risers_min: 0,
            handrail_height_m: hr,
            guard_height_m: self.metric_key("guard-height-cbc-1015", "min")?,
            guard_as_handrail_m: [self.metric_key("guard-height-cbc-1015", "guardAsHandrailMin")?, self.metric_key("guard-height-cbc-1015", "guardAsHandrailMax")?],
        };
        Ok(FrontageStandards {
            dwelling,
            other,
            guard_drop_m: self.metric_key("guard-required-drop", "dropTrigger")?,
            guard_zone_m: self.metric_key("guard-required-drop", "horizontalZone")?,
            guard_opening_sphere_m: self.metric_key(crc, "guardOpeningSphere")?,
            stair_triangle_sphere_m: self.metric_key(crc, "stairTriangleSphere")?,
            landing_drop_dwelling_m: self.metric_key("exterior-door-landing-drop-dwelling", "dwellingDropMax")?,
            landing_slope_max: self.metric_key("exterior-door-landing-drop-dwelling", "exteriorLandingSlopeMax")?,
            threshold_max_m: self.metric("door-threshold-height-max")?,
            level_change_max_m: self.metric("level-change-vertical-max")?,
            bottom_riser_slope_max: self.metric_key("stair-bottom-riser-sloped-walk", "slopeAcrossWidthMax")?,
            shop_entry_steps_max: self.metric("shop-entry-steps-max")?,
            ramp_slope_max: self.ramp_running_slope_max()?,
            walk_slab_thickness_m: self.metric_key("sidewalk-slab-thickness-color-sf", "thickness")?,
            walk_cross_slope: self.metric("sidewalk-cross-slope-sf-spec-204")?,
            stepped_walk_grade: self.metric("sidewalk-stepped-steep-street-sf")?,
            rough_walk_grade: self.metric("sidewalk-steep-rough-finish-sf")?,
            throughway_m: self.metric_key("sidewalk-throughway-zone-sf", "default")?,
            encroachment_width_share_max: self.metric_key("minor-sidewalk-encroachment-limits-sf", "widthShareMax")?,
            encroachment_area_share_max: self.metric_key("minor-sidewalk-encroachment-limits-sf", "areaShareMax")?,
            warp_rail_min_m: self.metric_key("warped-driveway-encroachment-sf", "railOrDiverterMin")?,
            setback_stair_width_share_max: self.metric_key("front-setback-stairs-fences-sf", "stairWidthShareMax")?,
            setback_railing_max_m: self.metric_key("front-setback-stairs-fences-sf", "railingAboveSurfaceMax")?,
            garage_door_red_zone_m: self.metric_key("garage-door-width-sf-rdg", "redZoneEachSide")?,
        })
    }
}

impl FrontageStandards {
    /// The stair, landing and guard rows of `occupancy`.
    pub fn stair(&self, occupancy: FrontageOccupancy) -> &FrontageStairRows {
        match occupancy {
            FrontageOccupancy::Dwelling => &self.dwelling,
            FrontageOccupancy::Other => &self.other,
        }
    }
}

/// Canonical entry ID for a jurisdiction's cited default street, sidewalk, plaza,
/// and curb paving palette (`paving-palette-default`).
pub const PAVING_PALETTE_ID: &str = "paving-palette-default";

/// Canonical entry ID for cited corridor/alley special paving overlays
/// (`special-paving-corridors`).
pub const SPECIAL_PAVING_CORRIDORS_ID: &str = "special-paving-corridors";

/// Cited default paving and curb material tokens for a jurisdiction, read from
/// `paving-palette-default` along the hierarchical `Rulebook` chain.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PavingPalette {
    pub carriageway_highway: String,
    pub carriageway_arterial: String,
    pub carriageway_residential: String,
    pub carriageway_alley: String,
    pub carriageway_shared: String,
    pub carriageway_rural: String,
    pub sidewalk_commercial: String,
    pub sidewalk_residential: String,
    pub sidewalk_alley: String,
    pub sidewalk_park: String,
    pub plaza: String,
    pub curb_standard: String,
    pub curb_historic: String,
    pub curb_shared: String,
}

/// One cited corridor or alley special-paving specification in a jurisdiction's
/// standards table (`special-paving-corridors`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SpecialPavingCorridor {
    pub id: String,
    pub street: String,
    #[serde(default)]
    pub from: Option<String>,
    #[serde(default)]
    pub to: Option<String>,
    #[serde(default)]
    pub carriageway: Option<String>,
    #[serde(default)]
    pub sidewalk: Option<String>,
    #[serde(default)]
    pub curb: Option<String>,
}

impl Rulebook {
    /// California + San Francisco jurisdiction metadata (derived from CA MUTCD 2026 & CVC).
    pub fn sf_meta() -> RulebookMeta {
        RulebookMeta {
            id: "us-ca-sf".to_string(),
            name: "San Francisco / California".to_string(),
            parent: Some(UN_VIENNA_BASELINE_ID.to_string()),
            driving_side: DrivingSide::Right,
            emergency_corridor_rule: EmergencyCorridorRule::CurbPullOver,
            center_line_color: CenterLineColor::Yellow,
            crosswalk_style: CrosswalkStyle::Continental,
            signal_placement: SignalPlacementStyle::FarSideMastArm,
            turn_on_red_allowed: true,
            sign_style: SignStyleFamily::UsMutcd,
            bike_strip_order: BikeStripOrderPolicy::SurveyOrClassIvCurbside,
            // SF Better Streets, Sidewalk Width, "as measured from the face of the curb".
            sidewalk_width_includes_curb: true,
        }
    }

    /// Bundled international UN Vienna / UNECE / ISO root baseline layer.
    pub fn un_vienna_baseline_layer() -> Result<RulebookLayer> {
        RulebookLayer::from_bytes(
            UN_VIENNA_BASELINE_ID,
            include_bytes!("../../../scripts/world-data/sources/un-vienna-baseline-street-standards.json"),
        )
    }

    /// Build a hierarchical rulebook from an ordered chain of layers (`[city, state, country, ...]`).
    pub fn from_chain(layers: Vec<RulebookLayer>, fallback_meta: Option<RulebookMeta>) -> Result<Self> {
        if layers.is_empty() {
            return Err(anyhow!("rulebook chain cannot be empty"));
        }
        let meta = layers
            .first()
            .and_then(|l| l.meta.clone())
            .or(fallback_meta)
            .or_else(|| layers.iter().find_map(|l| l.meta.clone()))
            .ok_or_else(|| anyhow!("rulebook chain has no jurisdiction metadata"))?;
        Ok(Self { meta, layers })
    }

    /// Build a hierarchical rulebook appending `un-vienna-baseline` as the root fallback layer
    /// unless it is already present in `layers`.
    pub fn from_chain_with_baseline(
        mut layers: Vec<RulebookLayer>,
        fallback_meta: Option<RulebookMeta>,
    ) -> Result<Self> {
        if !layers.iter().any(|l| l.id == UN_VIENNA_BASELINE_ID) {
            layers.push(Self::un_vienna_baseline_layer()?);
        }
        Self::from_chain(layers, fallback_meta)
    }

    /// Build a worldwide rulebook from a single city/state/country JSON layer, resolving any
    /// bundled `parent` chain and terminating at `un-vienna-baseline`.
    pub fn from_override_bytes(fallback_id: &str, bytes: &[u8]) -> Result<Self> {
        let leaf = RulebookLayer::from_bytes(fallback_id, bytes)?;
        let parent_id = leaf.meta.as_ref().and_then(|m| m.parent.clone());
        let mut layers = vec![leaf];
        if let Some(pid) = parent_id {
            if pid != UN_VIENNA_BASELINE_ID {
                let parent_rb = Self::bundled(&pid)?;
                layers.extend(parent_rb.layers);
            }
        }
        Self::from_chain_with_baseline(layers, None)
    }

    /// Bundled United Kingdom / London TSRGD + DMRB + LTN 1/20 LHT rulebook
    /// (inheriting cleanly from `un-vienna-baseline`).
    pub fn london_uk() -> Result<Self> {
        Self::bundled(LONDON_UK_ID)
    }

    /// Load a bundled verified rulebook by jurisdiction ID
    /// (`"us-ca-sf"`, `"jp-tokyo"`, `"nl-amsterdam"`, `"london-uk"`, `"un-vienna-baseline"`).
    /// All bundled jurisdictions chain cleanly to `un-vienna-baseline` at the root.
    pub fn bundled(jurisdiction_id: &str) -> Result<Self> {
        match jurisdiction_id {
            "us-ca-sf" | "sf" | "us-ca" => {
                let layer = RulebookLayer::from_bytes(
                    "us-ca-sf",
                    include_bytes!("../../../scripts/world-data/sources/california-street-standards.json"),
                )?;
                Self::from_chain_with_baseline(vec![layer], Some(Self::sf_meta()))
            }
            "jp-tokyo" | "tokyo-jp" | "tokyo" => {
                let layer = RulebookLayer::from_bytes(
                    "jp-tokyo",
                    include_bytes!("../../../scripts/world-data/sources/tokyo-jp-street-standards.json"),
                )?;
                Self::from_chain_with_baseline(vec![layer], None)
            }
            "nl-amsterdam" | "amsterdam-nl" | "amsterdam" => {
                let layer = RulebookLayer::from_bytes(
                    "nl-amsterdam",
                    include_bytes!("../../../scripts/world-data/sources/amsterdam-nl-street-standards.json"),
                )?;
                Self::from_chain_with_baseline(vec![layer], None)
            }
            "london-uk" | "uk-london" | "gb-london" | "london" | "gb" | "uk" => {
                let layer = RulebookLayer::from_bytes(
                    LONDON_UK_ID,
                    include_bytes!("../../../scripts/world-data/sources/london-uk-street-standards.json"),
                )?;
                Self::from_chain_with_baseline(vec![layer], None)
            }
            "un-vienna-baseline" | "un-vienna" | "vienna" => {
                let layer = Self::un_vienna_baseline_layer()?;
                Self::from_chain(vec![layer], None)
            }
            other => Err(anyhow!("unknown bundled street rulebook jurisdiction \"{other}\"")),
        }
    }

    /// Load a rulebook from `scripts/world-data/sources/` using `DataPaths`, resolving
    /// any `parent` chain recursively (`city -> state -> country -> un-vienna-baseline`).
    pub fn load(paths: &DataPaths, jurisdiction_id: &str) -> Result<Self> {
        let dir = paths.repo_root.join("scripts/world-data/sources");
        let file_for = |id: &str| -> std::path::PathBuf {
            match id {
                "us-ca-sf" | "sf" | "us-ca" => dir.join("california-street-standards.json"),
                "jp-tokyo" | "tokyo-jp" | "tokyo" => dir.join("tokyo-jp-street-standards.json"),
                "nl-amsterdam" | "amsterdam-nl" | "amsterdam" => dir.join("amsterdam-nl-street-standards.json"),
                "london-uk" | "uk-london" | "gb-london" | "london" | "gb" | "uk" => {
                    dir.join("london-uk-street-standards.json")
                }
                "un-vienna-baseline" | "un-vienna" | "vienna" => {
                    dir.join("un-vienna-baseline-street-standards.json")
                }
                other => dir.join(format!("{other}-street-standards.json")),
            }
        };
        let mut layers = Vec::new();
        let mut visited = HashSet::new();
        let mut current = Some(jurisdiction_id.to_string());
        while let Some(id) = current {
            if !visited.insert(id.clone()) {
                return Err(anyhow!("cycle in rulebook parent chain at \"{id}\""));
            }
            let p = file_for(&id);
            let layer = if p.exists() {
                let bytes = std::fs::read(&p).with_context(|| format!("reading rulebook {}", p.display()))?;
                RulebookLayer::from_bytes(&id, &bytes)?
            } else if id == UN_VIENNA_BASELINE_ID {
                Self::un_vienna_baseline_layer()?
            } else {
                return Err(anyhow!("reading rulebook {}: file not found", p.display()));
            };
            let parent = layer.meta.as_ref().and_then(|m| m.parent.clone());
            layers.push(layer);
            current = parent;
        }
        let fallback_meta = if matches!(jurisdiction_id, "us-ca-sf" | "sf" | "us-ca") {
            Some(Self::sf_meta())
        } else {
            None
        };
        Self::from_chain_with_baseline(layers, fallback_meta)
    }

    /// Ordered jurisdiction IDs in this rulebook's resolution chain (most-specific first).
    pub fn layer_ids(&self) -> Vec<&str> {
        self.layers.iter().map(|l| l.id.as_str()).collect()
    }

    pub fn id(&self) -> &str {
        &self.meta.id
    }

    pub fn driving_side(&self) -> DrivingSide {
        self.meta.driving_side
    }

    /// True when roundabouts circulate clockwise (`DrivingSide::Left`), false when counter-clockwise.
    pub fn roundabout_clockwise(&self) -> bool {
        self.meta.driving_side.roundabout_clockwise()
    }

    pub fn emergency_corridor_rule(&self) -> EmergencyCorridorRule {
        self.meta.emergency_corridor_rule
    }

    pub fn center_line_color(&self) -> CenterLineColor {
        self.meta.center_line_color
    }

    pub fn crosswalk_style(&self) -> CrosswalkStyle {
        self.meta.crosswalk_style
    }

    pub fn signal_placement(&self) -> SignalPlacementStyle {
        self.meta.signal_placement
    }

    pub fn turn_on_red_allowed(&self) -> bool {
        self.meta.turn_on_red_allowed
    }

    pub fn sign_style(&self) -> SignStyleFamily {
        self.meta.sign_style
    }

    pub fn bike_strip_order(&self) -> BikeStripOrderPolicy {
        self.meta.bike_strip_order
    }

    /// Which jurisdiction layer in the chain (`city -> state -> country`) supplied `id`.
    pub fn source_of(&self, id: &str) -> Option<&str> {
        self.layers.iter().find(|l| l.metric.contains_key(id)).map(|l| l.id.as_str())
    }

    /// True if any layer knows `id` (verified or unverified).
    pub fn knows(&self, id: &str) -> bool {
        self.layers.iter().any(|l| l.known.contains(id))
    }

    pub fn metric_value(&self, id: &str) -> Result<&serde_json::Value> {
        self.layers
            .iter()
            .find_map(|l| l.metric.get(id))
            .ok_or_else(|| anyhow!("rulebook \"{}\" has no verified metric value for \"{id}\"", self.meta.id))
    }

    pub fn metric(&self, id: &str) -> Result<f64> {
        self.metric_value(id)?
            .as_f64()
            .ok_or_else(|| anyhow!("rulebook \"{}\" entry \"{id}\" is not a verified scalar", self.meta.id))
    }

    pub fn metric_key(&self, id: &str, key: &str) -> Result<f64> {
        self.metric_value(id)?
            .get(key)
            .and_then(|v| v.as_f64())
            .ok_or_else(|| anyhow!("rulebook \"{}\" entry \"{id}\"[{key}] has no verified scalar", self.meta.id))
    }

    pub fn metric_bool(&self, id: &str, key: &str) -> Result<bool> {
        self.metric_value(id)?
            .get(key)
            .and_then(|v| v.as_bool())
            .ok_or_else(|| anyhow!("rulebook \"{}\" entry \"{id}\"[{key}] has no verified boolean", self.meta.id))
    }

    pub fn metric_str(&self, id: &str, key: &str) -> Result<&str> {
        self.metric_value(id)?
            .get(key)
            .and_then(|v| v.as_str())
            .filter(|s| !s.is_empty())
            .ok_or_else(|| anyhow!("rulebook \"{}\" entry \"{id}\"[{key}] has no verified string", self.meta.id))
    }

    pub fn metric_range(&self, id: &str, key: &str) -> Result<[f64; 2]> {
        let arr = self
            .metric_value(id)?
            .get(key)
            .and_then(|v| v.as_array())
            .ok_or_else(|| anyhow!("rulebook \"{}\" entry \"{id}\"[{key}] is not a range", self.meta.id))?;
        match (arr.first().and_then(|x| x.as_f64()), arr.get(1).and_then(|x| x.as_f64())) {
            (Some(a), Some(b)) => Ok([a, b]),
            _ => Err(anyhow!("rulebook \"{}\" entry \"{id}\"[{key}] is not a numeric range", self.meta.id)),
        }
    }

    pub fn metric_list(&self, id: &str, key: &str) -> Result<Vec<f64>> {
        let arr = self
            .metric_value(id)?
            .get(key)
            .and_then(|v| v.as_array())
            .ok_or_else(|| anyhow!("rulebook \"{}\" entry \"{id}\"[{key}] is not a list", self.meta.id))?;
        arr.iter()
            .map(|x| x.as_f64().ok_or_else(|| anyhow!("rulebook \"{}\" entry \"{id}\"[{key}] has non-numeric item", self.meta.id)))
            .collect()
    }

    // --- Typed zero-literal accessors shared identically across all worldwide regions ---

    pub fn lane_width_urban(&self) -> Result<f64> {
        self.metric(CITY_LANE_ID)
    }
    pub fn lane_width_arterial(&self) -> Result<f64> {
        self.metric(STATE_URBAN_LANE_ID)
    }
    pub fn lane_width_highway(&self) -> Result<f64> {
        self.metric(STATE_LANE_ID)
    }
    pub fn lane_width_transit(&self) -> Result<f64> {
        self.metric_key("travel-lane-clearance-at-bulbout-transit-sf", "min")
    }
    pub fn lane_width_freight(&self) -> Result<f64> {
        self.metric("travel-lane-clearance-at-bulbout-freight-sf")
    }
    pub fn turn_lane_width(&self) -> Result<f64> {
        self.metric_key("left-turn-lane-width-state-highway", "urbanLowSpeedMin")
    }
    pub fn twltl_width(&self) -> Result<f64> {
        self.metric_key("twltl-width-state-highway", "min")
    }
    pub fn ramp_lane_width(&self) -> Result<f64> {
        self.metric("ramp-lane-width-min")
    }
    pub fn bike_lane_width_min(&self) -> Result<f64> {
        self.metric("bike-lane-class-ii-width-min")
    }
    pub fn bike_lane_width_adjacent_parking(&self) -> Result<f64> {
        self.metric("bike-lane-class-ii-width-adjacent-parking")
    }
    pub fn bike_lane_separated_width(&self) -> Result<f64> {
        self.metric_key("bike-lane-class-iv-one-way-width", "preferred")
    }
    pub fn bike_lane_buffer_width(&self) -> Result<f64> {
        self.metric_key("bike-lane-class-iv-buffer", "postsOrBarrierMin")
    }
    pub fn parking_parallel_width(&self) -> Result<f64> {
        self.metric_key("parking-space-marking-layout", "laneWidth")
    }
    pub fn parking_parallel_length(&self) -> Result<f64> {
        self.metric_key("parking-stall-desirable-size", "length")
    }
    pub fn parking_parallel_min_length(&self) -> Result<f64> {
        self.metric_key("parking-stall-desirable-size", "minLength")
    }
    /// (P10) An on-street parallel stall's marked length: an interior stall's [least, most]
    /// and an end stall's (CA MUTCD Figure 3B-23), metres.
    pub fn parking_parallel_marked_lengths(&self) -> Result<([f64; 2], f64)> {
        Ok((self.metric_range("parking-space-marking-layout", "interiorStall")?, self.metric_key("parking-space-marking-layout", "endStall")?))
    }
    /// (P10) An on-street stall marking's line width [least, most] and its T's (or plus's) arm
    /// (CA MUTCD Section 3B.27, Figure 3B-23), metres.
    pub fn parking_space_marking(&self) -> Result<([f64; 2], f64)> {
        Ok((self.metric_range("parking-space-markings", "lineWidth")?, self.metric_key("parking-space-markings", "teeOrPlusArm")?))
    }
    /// One of CA MUTCD Figure 3B-21(CA)'s lane-use arrows (`typeI_10ft`, `typeI_18ft`, ...):
    /// [length, width] and the stem's width, metres.
    pub fn lane_arrow(&self, key: &str) -> Result<([f64; 2], f64)> {
        Ok((self.metric_range("arrow-marking-sizes", key)?, self.metric_key("arrow-marking-sizes", "stemWidth")?))
    }
    pub fn parking_offstreet_stall(&self) -> Result<(f64, f64)> {
        Ok((
            self.metric_key("parking-stall-off-street-sf", "width")?,
            self.metric_key("parking-stall-off-street-sf", "length")?,
        ))
    }
    /// The marked compact off-street stall (SF Planning Code Sec. 154), (width, length) in metres.
    pub fn parking_offstreet_compact_stall(&self) -> Result<(f64, f64)> {
        Ok((
            self.metric_key("parking-stall-off-street-sf", "compactWidth")?,
            self.metric_key("parking-stall-off-street-sf", "compactLength")?,
        ))
    }
    /// The accessible car and van space (CBC 11B-502.2), metres.
    pub fn parking_accessible_space(&self) -> Result<AccessibleSpace> {
        let id = "parking-accessible-space";
        Ok(AccessibleSpace {
            car_width: self.metric_key(id, "carWidth")?,
            van_width: self.metric_key(id, "vanWidth")?,
            length: self.metric_key(id, "length")?,
            van_width_with_wide_aisle: self.metric_key(id, "vanWidthWithWideAisle")?,
            wide_aisle_width: self.metric_key(id, "wideAisleWidth")?,
        })
    }
    /// The accessible space's access aisle and its marking (CBC 11B-502.3), metres.
    pub fn parking_accessible_aisle(&self) -> Result<AccessibleAisle> {
        let id = "parking-accessible-access-aisle";
        Ok(AccessibleAisle {
            width: self.metric_key(id, "width")?,
            hatch_spacing_max: self.metric_key(id, "hatchSpacingMax")?,
            no_parking_letter_height_min: self.metric_key(id, "noParkingLetterHeightMin")?,
        })
    }
    /// The surface International Symbol of Accessibility (CBC 11B-502.6.4):
    /// (minimum side, largest offset of its centreline from the space's), metres.
    pub fn parking_accessible_isa(&self) -> Result<(f64, f64)> {
        let id = "parking-accessible-surface-isa";
        Ok((self.metric_key(id, "symbolSizeMin")?, self.metric_key(id, "centerlineOffsetMax")?))
    }
    /// The steepest slope of an accessible space and its aisle (CBC 11B-502.4), a ratio.
    pub fn parking_accessible_max_slope(&self) -> Result<f64> {
        self.metric("parking-accessible-slope")
    }
    /// The least light on a means of egress's walking surface while it is occupied (CBC 2025
    /// Sec. 1008.2.1: 1 footcandle), lux: a parking structure's decks, drive aisles and ramps
    /// are its occupants' path out, lit at all hours it is open.
    pub fn egress_illumination_min(&self) -> Result<f64> {
        self.metric_key("garage-egress-illumination", "min")
    }
    /// Vertical clearance over accessible spaces, aisles and the routes to them (CBC 11B-502.5), metres.
    pub fn parking_vertical_clearance_accessible(&self) -> Result<f64> {
        self.metric_key("parking-vertical-clearance-accessible", "min")
    }
    /// How many accessible spaces, and of those how many van spaces, a parking
    /// facility of `total` spaces needs (CBC Table 11B-208.2, 11B-208.2.4; a
    /// percentage rounds up, 11B-104). Each lot or structure counts on its own.
    pub fn parking_accessible_required(&self, total: u32) -> Result<AccessibleCount> {
        let id = "parking-accessible-count";
        if total == 0 {
            return Ok(AccessibleCount { accessible: 0, van: 0 });
        }
        let table = self
            .metric_value(id)?
            .get("table")
            .and_then(|t| t.as_array())
            .ok_or_else(|| anyhow!("rulebook \"{}\" entry \"{id}\"[table] is not a table", self.meta.id))?;
        let mut rows = Vec::with_capacity(table.len());
        for row in table {
            match row.as_array().map(|r| (r.first().and_then(|x| x.as_f64()), r.get(1).and_then(|x| x.as_f64()))) {
                Some((Some(upto), Some(need))) => rows.push((upto, need)),
                _ => return Err(anyhow!("rulebook \"{}\" entry \"{id}\"[table] has a malformed row", self.meta.id)),
            }
        }
        let n = total as f64;
        let accessible = match rows.iter().find(|(upto, _)| n <= *upto) {
            Some((_, need)) => *need,
            None if n <= self.metric_key(id, "shareUpTo")? => (n * self.metric_key(id, "share")?).ceil(),
            None => {
                let over = n - self.metric_key(id, "shareUpTo")?;
                self.metric_key(id, "overBase")? + (over / self.metric_key(id, "overStepSpaces")?).ceil() * self.metric_key(id, "overPerStep")?
            }
        };
        let van = (accessible / self.metric_key(id, "vanEvery")?).ceil();
        Ok(AccessibleCount { accessible: accessible as u32, van: van as u32 })
    }
    pub fn parking_curb_distance(&self) -> Result<f64> {
        self.metric("parking-curb-distance")
    }
    pub fn shoulder_right_width(&self) -> Result<f64> {
        self.metric_key("shoulder-width-conventional-highway", "right")
    }
    pub fn shoulder_left_median_width(&self) -> Result<f64> {
        self.metric_key("shoulder-width-conventional-highway", "leftCurbedMedianUrbanLe45")
    }
    pub fn ramp_shoulders(&self) -> Result<(f64, f64)> {
        Ok((
            self.metric_key("ramp-shoulder-width", "left")?,
            self.metric_key("ramp-shoulder-width", "right")?,
        ))
    }
    pub fn curb_height(&self) -> Result<f64> {
        self.metric("curb-height-sf-standard")
    }
    pub fn gutter_width(&self) -> Result<f64> {
        self.metric_key("gutter-pan-state-highway", "typicalWidth")
    }
    pub fn gutter_cross_slope(&self) -> Result<f64> {
        self.metric_key("gutter-pan-state-highway", "crossSlope")
    }
    pub fn carriageway_cross_slope(&self) -> Result<f64> {
        self.metric("traveled-way-cross-slope-new")
    }
    pub fn sidewalk_cross_slope(&self) -> Result<f64> {
        self.metric_key("sidewalk-cross-slope-sf", "designMax")
    }
    pub fn sidewalk_width_commercial(&self) -> Result<f64> {
        self.metric_key("sidewalk-width-sf-commercial-throughway", "minimum")
    }
    pub fn sidewalk_width_residential(&self) -> Result<f64> {
        self.metric_key("sidewalk-width-sf-neighborhood-residential", "minimum")
    }
    pub fn sidewalk_width_industrial(&self) -> Result<f64> {
        self.metric_key("sidewalk-width-sf-industrial", "minimum")
    }
    pub fn sidewalk_width_alley(&self) -> Result<f64> {
        self.metric_key("sidewalk-width-sf-alley", "minimum")
    }
    pub fn sidewalk_throughway_default(&self) -> Result<f64> {
        self.metric_key("sidewalk-throughway-zone-sf", "default")
    }
    pub fn sidewalk_throughway_min(&self) -> Result<f64> {
        self.metric_key("sidewalk-throughway-zone-sf", "alleyOrAdaMin")
    }
    pub fn sidewalk_furnishing_min(&self) -> Result<f64> {
        self.metric_key("sidewalk-furnishing-zone-sf", "withTreesMin")
    }
    pub fn sidewalk_frontage_min(&self) -> Result<f64> {
        self.metric_key("sidewalk-frontage-zone-sf", "allStreets")
    }
    pub fn sidewalk_edge_zone(&self) -> Result<f64> {
        self.metric_key("sidewalk-edge-zone-sf", "verticalElementOffsetFromCurb")
    }
    pub fn sidewalk_scoring_grid(&self) -> Result<f64> {
        self.metric("sidewalk-scoring-grid-sf")
    }
    pub fn curb_ramp_width(&self) -> Result<f64> {
        self.metric_key("curb-ramp-width", "sfMin")
    }
    pub fn curb_ramp_slope(&self) -> Result<f64> {
        self.metric_key("curb-ramp-running-slope-sf", "designMax")
    }
    pub fn curb_ramp_flare_slope(&self) -> Result<f64> {
        self.metric_key("curb-ramp-flare-slope", "sfDesignMax")
    }
    pub fn detectable_warning_depth(&self) -> Result<f64> {
        self.metric_key("detectable-warning-size", "depthMin")
    }
    pub fn corner_radius_min(&self) -> Result<f64> {
        self.metric_key("corner-radius-minor-street-state", "min")
    }
    pub fn corner_radius_max(&self) -> Result<f64> {
        self.metric_key("corner-radius-minor-street-state", "max")
    }
    pub fn driveway_width_standard(&self) -> Result<f64> {
        self.metric_key("driveway-width-sf", "standard")
    }
    pub fn driveway_wing_width(&self) -> Result<f64> {
        self.metric_key("driveway-width-sf-bsp", "wingEach")
    }
    pub fn driveway_apron_depth(&self) -> Result<f64> {
        self.metric_key("driveway-apron-sf", "apronDepthApprox")
    }
    pub fn driveway_lip_height(&self) -> Result<f64> {
        self.metric_key("driveway-apron-sf", "lip")
    }
    pub fn taper_turn_bay_urban(&self) -> Result<f64> {
        self.metric_key("left-turn-bay-taper-urban", "restricted")
    }
    pub fn turn_storage_min(&self) -> Result<f64> {
        self.metric("left-turn-storage-min-unsignalized")
    }
    /// Cited lane-reduction taper length (m) for speed `speed_mps` and lateral offset `width_change_m`.
    pub fn taper_lane_reduction(&self, speed_mps: f64, width_change_m: f64) -> Result<f64> {
        let low_div = self.metric_key("lane-reduction-taper", "lowSpeedDivisor")?;
        let high_from = self.metric_key("lane-reduction-taper", "highSpeedFrom")?;
        let high_fac = self.metric_key("lane-reduction-taper", "highSpeedFactor")?;
        let min_urban = self.metric_key("lane-reduction-taper", "minUrban")?;
        let w = width_change_m.abs();
        let computed = if speed_mps >= high_from {
            high_fac * speed_mps * w
        } else {
            (w * speed_mps * speed_mps) / low_div.max(1e-6)
        };
        Ok(computed.max(min_urban))
    }
    pub fn no_park_crosswalk_daylighting(&self) -> Result<f64> {
        self.metric_key("no-parking-crosswalk-daylighting", "approachSide")
    }
    pub fn no_park_fire_hydrant(&self) -> Result<f64> {
        self.metric("no-parking-fire-hydrant")
    }
    pub fn no_park_signalized_approach(&self) -> Result<f64> {
        self.metric_key("no-parking-signalized-approach", "nearSide")
    }
    pub fn no_park_driveway(&self) -> Result<f64> {
        self.metric("no-parking-driveway")
    }
    pub fn no_park_curb_ramp(&self) -> Result<f64> {
        self.metric("curb-ramp-no-parking")
    }
    pub fn tree_spacing_medium(&self) -> Result<f64> {
        let r = self.metric_range("street-tree-spacing-sf", "mediumOnCenter")?;
        Ok((r[0] + r[1]) * 0.5)
    }
    pub fn tree_basin_size(&self) -> Result<(f64, f64)> {
        Ok((
            self.metric_key("street-tree-basin-sf", "basinAcrossWalk11")?,
            self.metric_key("street-tree-basin-sf", "basinAlongWalk11")?,
        ))
    }
    pub fn tree_hydrant_clearance(&self) -> Result<f64> {
        self.metric_key("street-tree-spacing-sf", "hydrant")
    }
    pub fn line_width_local_min(&self) -> Result<f64> {
        self.metric_key("line-width-local", "min")
    }
    pub fn line_width_local_max(&self) -> Result<f64> {
        self.metric_key("line-width-local", "max")
    }
    pub fn double_line_spacing(&self) -> Result<f64> {
        self.metric("double-yellow-spacing")
    }
    pub fn broken_line_urban(&self) -> Result<(f64, f64)> {
        Ok((
            self.metric_key("broken-line-pattern-le40mph", "line")?,
            self.metric_key("broken-line-pattern-le40mph", "gap")?,
        ))
    }
    pub fn dotted_drop_line(&self) -> Result<(f64, f64)> {
        Ok((
            self.metric_key("dotted-line-pattern", "laneDropLine")?,
            self.metric_key("dotted-line-pattern", "laneDropGap")?,
        ))
    }
    pub fn limit_line_width(&self) -> Result<f64> {
        self.metric_key("limit-line-width", "min")
    }
    pub fn limit_line_setback(&self) -> Result<f64> {
        self.metric_key("limit-line-setback-from-crosswalk", "minFromCrosswalk")
    }
    pub fn crosswalk_min_width(&self) -> Result<f64> {
        self.metric_key("crosswalk-min-width", "general")
    }
    pub fn crosswalk_bar_width(&self) -> Result<f64> {
        Ok(self.metric_range("crosswalk-continental-bars", "barWidth")?[1])
    }
    pub fn crosswalk_bar_spacing(&self) -> Result<f64> {
        Ok(self.metric_range("crosswalk-continental-bars", "spacing")?[0])
    }
    pub fn yellow_change_s(&self, speed_mps: f64) -> Result<f64> {
        let mph = (speed_mps * 2.23693629).round() as i32;
        let bucket = match mph {
            ..=17 => "15",
            18..=22 => "20",
            23..=27 => "25",
            28..=32 => "30",
            33..=37 => "35",
            38..=42 => "40",
            43..=47 => "45",
            48..=52 => "50",
            53..=57 => "55",
            _ => "60+",
        };
        self.metric_key("yellow-change-min-by-posted-speed", bucket)
    }
    pub fn all_red_clearance_s(&self) -> Result<f64> {
        self.metric_key("red-clearance", "typicalMax")
    }
    pub fn ped_walk_min_s(&self) -> Result<f64> {
        self.metric_key("ped-walk-interval", "min")
    }
    pub fn ped_walk_speed_mps(&self) -> Result<f64> {
        self.metric_key("ped-clearance-walking-speed", "default")
    }
    pub fn ped_buffer_s(&self) -> Result<f64> {
        self.metric("ped-buffer-interval")
    }
    pub fn ped_lpi_s(&self) -> Result<f64> {
        self.metric("ped-leading-interval")
    }
    pub fn max_grade_freeway(&self) -> Result<f64> {
        self.metric_key("freeway-profile-grade-max", "mountainous")
    }
    pub fn max_grade_connector(&self) -> Result<f64> {
        self.metric("connector-profile-grade-max")
    }
    pub fn max_grade_ramp(&self) -> Result<f64> {
        self.metric("ramp-profile-grade-max")
    }
    pub fn headroom_freeway(&self) -> Result<f64> {
        self.metric("structure-vertical-clearance-freeway")
    }
    pub fn headroom_local(&self) -> Result<f64> {
        self.metric("structure-vertical-clearance-local")
    }
    pub fn vehicle_width_max(&self) -> Result<f64> {
        self.metric("vehicle-width-max")
    }
    pub fn speed_urban_mps(&self) -> Result<f64> {
        self.metric("speed-prima-facie-business-residence")
    }
    pub fn speed_highway_mps(&self) -> Result<f64> {
        self.metric_key("speed-max-statewide", "max")
    }
    pub fn barrier_height(&self) -> Result<f64> {
        self.metric("concrete-barrier-type-60m-height")
    }
    pub fn barrier_base_width(&self) -> Result<f64> {
        self.metric("concrete-barrier-type-60m-base-width")
    }
    pub fn ramp_running_slope_max(&self) -> Result<f64> {
        self.metric("ramp-running-slope-max")
    }

    // --- Signs, signals, curb extensions, rail crossings, gores, yield lines, mini-roundabouts, refuges & ramp meters ---

    /// Cited urban roadside and overhead sign mounting heights (`sign-mounting-height-urban`), metres.
    pub fn sign_mounting_height_urban(&self) -> Result<SignMountingHeight> {
        let id = "sign-mounting-height-urban";
        Ok(SignMountingHeight {
            min_m: self.metric_key(id, "min")?,
            secondary_sign_min_m: self.metric_key(id, "secondarySignMin")?,
            overhead_min_m: self.metric_key(id, "overheadMin")?,
            overhead_state_highway_min_m: self.metric_key(id, "overheadStateHighwayMin")?,
        })
    }

    /// Cited urban roadside sign lateral offset from vertical curb face (`sign-lateral-offset-urban`), metres.
    pub fn sign_lateral_offset_urban(&self) -> Result<SignLateralOffset> {
        let id = "sign-lateral-offset-urban";
        Ok(SignLateralOffset {
            typical_from_curb_face_m: self.metric_key(id, "typicalFromCurbFace")?,
            min_where_limited_m: self.metric_key(id, "minWhereLimited")?,
        })
    }

    /// Cited STOP sign dimensions across roadway classes (`stop-sign-size`), metres.
    pub fn stop_sign_size(&self) -> Result<StopSignSize> {
        let id = "stop-sign-size";
        Ok(StopSignSize {
            single_lane_conventional_m: self.metric_key(id, "singleLaneConventional")?,
            multi_lane_conventional_m: self.metric_key(id, "multiLaneConventional")?,
            expressway_m: self.metric_key(id, "expressway")?,
            oversized_m: self.metric_key(id, "oversized")?,
        })
    }

    /// Cited one-way street width threshold at or above which STOP signs are mounted on both sides (`stop-sign-one-way-both-sides`), metres.
    pub fn stop_sign_one_way_both_sides(&self) -> Result<f64> {
        self.metric("stop-sign-one-way-both-sides")
    }

    /// Cited overhead traffic signal mounting heights above the carriageway (`signal-mounting-height-over-roadway`), metres.
    pub fn signal_mounting_height_over_roadway(&self) -> Result<SignalOverheadHeight> {
        let id = "signal-mounting-height-over-roadway";
        Ok(SignalOverheadHeight {
            min_m: self.metric_key(id, "min")?,
            guidance_min_m: self.metric_key(id, "caMinGuidance")?,
            max_top_guidance_m: self.metric_key(id, "maxTopGuidance")?,
        })
    }

    /// Cited side/pole traffic signal mounting heights (`signal-mounting-height-side`), metres.
    pub fn signal_mounting_height_side(&self) -> Result<SignalSideHeight> {
        let id = "signal-mounting-height-side";
        Ok(SignalSideHeight {
            min_above_sidewalk_m: self.metric_key(id, "minAboveSidewalk")?,
            min_median_near_side_m: self.metric_key(id, "minMedianNearSide")?,
            max_vertical_face_m: self.metric_key(id, "maxVerticalFace")?,
            max_horizontal_face_m: self.metric_key(id, "maxHorizontalFace")?,
        })
    }

    /// Cited lateral clearance from curb face to signal support/housing (`signal-lateral-offset`), metres.
    pub fn signal_lateral_offset(&self) -> Result<f64> {
        self.metric("signal-lateral-offset")
    }

    /// Cited curb-extension bulb-out return radii (`bulbout-return-radii-sf`), metres.
    pub fn bulbout_return_radii(&self) -> Result<BulboutReturnRadii> {
        let id = "bulbout-return-radii-sf";
        Ok(BulboutReturnRadii {
            inner_m: self.metric_key(id, "inner")?,
            outer_m: self.metric_key(id, "outer")?,
            reduced_inner_m: self.metric_key(id, "reducedInner")?,
        })
    }

    /// Cited reverse-curve curb-extension bulb-out transition geometry (`bulbout-transition-sfpw`), metres.
    pub fn bulbout_transition_length(&self) -> Result<BulboutTransition> {
        let id = "bulbout-transition-sfpw";
        Ok(BulboutTransition {
            r1_m: self.metric_key(id, "R1")?,
            r2_m: self.metric_key(id, "R2")?,
            length_for_4ft_widening_m: self.metric_key(id, "lengthFor4ftWidening")?,
            length_for_6ft_widening_m: self.metric_key(id, "lengthFor6ftWidening")?,
            length_for_8ft_widening_m: self.metric_key(id, "lengthFor8ftWidening")?,
        })
    }

    /// Cited advance stop/yield line setback range ahead of an uncontrolled multi-lane crosswalk (`advance-stop-yield-line-uncontrolled-multilane`), `[min, max]` metres.
    pub fn advance_stop_yield_line(&self) -> Result<[f64; 2]> {
        let id = "advance-stop-yield-line-uncontrolled-multilane";
        Ok([self.metric_key(id, "min")?, self.metric_key(id, "max")?])
    }

    /// Cited accessible parking upright sign dimensions (`parking-accessible-signs`), metres / m^2.
    pub fn parking_accessible_signs(&self) -> Result<AccessibleSignSpec> {
        let id = "parking-accessible-signs";
        Ok(AccessibleSignSpec {
            bottom_height_min_m: self.metric_key(id, "bottomHeightMin")?,
            bottom_height_in_circulation_path_min_m: self.metric_key(id, "bottomHeightInCirculationPathMin")?,
            sign_area_min_m2: self.metric_key(id, "signAreaMin")?,
            tow_away_sign_width_min_m: self.metric_key(id, "towAwaySignWidthMin")?,
            tow_away_sign_height_min_m: self.metric_key(id, "towAwaySignHeightMin")?,
            tow_away_letter_height_min_m: self.metric_key(id, "towAwayLetterHeightMin")?,
        })
    }

    /// Cited rail grade-crossing transverse stop-bar setback (`rail-crossing-stop-bar-setback`), metres.
    pub fn rail_crossing_stop_bar_setback(&self) -> Result<RailCrossingStopBarSpec> {
        let id = "rail-crossing-stop-bar-setback";
        Ok(RailCrossingStopBarSpec {
            min_from_nearest_rail_m: self.metric_key(id, "minFromNearestRail")?,
            upstream_from_gate_m: self.metric_key(id, "upstreamFromGate")?,
        })
    }

    /// Cited freeway/ramp neutral gore chevron marking specification (`gore-chevron-marking`), metres & degrees.
    pub fn gore_chevron_spec(&self) -> Result<GoreChevronSpec> {
        let id = "gore-chevron-marking";
        Ok(GoreChevronSpec {
            channelizing_line_width_m: self.metric_key(id, "channelizingLineWidth")?,
            chevron_width_m: self.metric_key(id, "chevronWidth")?,
            spacing_min_m: self.metric_key(id, "spacingMin")?,
            spacing_typical_m: self.metric_key(id, "spacingTypical")?,
            angle_deg: self.metric_key(id, "angleDeg")?,
        })
    }

    /// Cited yield-line / shark-teeth triangle dimensions (`yield-line-shark-teeth`), metres.
    pub fn yield_shark_teeth_size(&self) -> Result<YieldSharkTeethSpec> {
        let id = "yield-line-shark-teeth";
        Ok(YieldSharkTeethSpec {
            base_min_m: self.metric_key(id, "baseMin")?,
            base_max_m: self.metric_key(id, "baseMax")?,
            height_min_m: self.metric_key(id, "heightMin")?,
            height_max_m: self.metric_key(id, "heightMax")?,
            spacing_min_m: self.metric_key(id, "spacingMin")?,
            spacing_max_m: self.metric_key(id, "spacingMax")?,
        })
    }

    /// Cited mini-roundabout traversable dome and inscribed circle limits (`mini-roundabout-dome-max-diameter`), metres.
    pub fn mini_roundabout_max_diameter(&self) -> Result<MiniRoundaboutDomeSpec> {
        let id = "mini-roundabout-dome-max-diameter";
        Ok(MiniRoundaboutDomeSpec {
            dome_min_diameter_m: self.metric_key(id, "domeMinDiameter")?,
            dome_max_diameter_m: self.metric_key(id, "domeMaxDiameter")?,
            dome_max_height_m: self.metric_key(id, "domeMaxHeight")?,
            inscribed_diameter_min_m: self.metric_key(id, "inscribedDiameterMin")?,
            inscribed_diameter_max_m: self.metric_key(id, "inscribedDiameterMax")?,
        })
    }

    /// Cited pedestrian refuge / splitter island widths (`pedestrian-refuge-island-min-width`), metres.
    pub fn pedestrian_refuge_min_width(&self) -> Result<PedestrianRefugeSpec> {
        let id = "pedestrian-refuge-island-min-width";
        Ok(PedestrianRefugeSpec {
            min_width_m: self.metric_key(id, "minWidth")?,
            preferred_width_m: self.metric_key(id, "preferredWidth")?,
            cut_through_clear_width_min_m: self.metric_key(id, "cutThroughClearWidthMin")?,
        })
    }

    /// Cited ramp meter default timing and stop-bar setback (`ramp-meter-default-timing`).
    pub fn ramp_meter_defaults(&self) -> Result<RampMeterDefaults> {
        let id = "ramp-meter-default-timing";
        let cpg = self.metric_key(id, "carsPerGreen")?;
        if !(cpg.is_finite() && cpg >= 1.0 && cpg <= 10.0) {
            return Err(anyhow!(
                "rulebook \"{}\" entry \"{id}\"[carsPerGreen] is out of range ({cpg})",
                self.meta.id
            ));
        }
        Ok(RampMeterDefaults {
            green_s: self.metric_key(id, "greenS")?,
            red_min_s: self.metric_key(id, "redMinS")?,
            cycle_min_s: self.metric_key(id, "cycleMinS")?,
            cycle_max_s: self.metric_key(id, "cycleMaxS")?,
            cars_per_green: cpg.round() as u8,
            stop_line_setback_from_signal_m: self.metric_key(id, "stopLineSetbackFromSignal")?,
        })
    }

    /// Cited UK TSRGD 2016 Diag 1003A double-broken Give Way transverse marking (`uk-give-way-double-broken-line`), metres.
    pub fn uk_give_way_double_broken(&self) -> Result<GiveWayDoubleBrokenSpec> {
        let id = "uk-give-way-double-broken-line";
        Ok(GiveWayDoubleBrokenSpec {
            line_width_m: self.metric_key(id, "lineWidth")?,
            mark_length_m: self.metric_key(id, "markLength")?,
            gap_length_m: self.metric_key(id, "gapLength")?,
            row_spacing_m: self.metric_key(id, "rowSpacing")?,
        })
    }

    /// Cited UK TSRGD 2016 Diag 1023A inverted hollow Give Way road triangle (`uk-give-way-road-triangle`), metres.
    pub fn uk_give_way_road_triangle(&self) -> Result<GiveWayTriangleSpec> {
        let id = "uk-give-way-road-triangle";
        Ok(GiveWayTriangleSpec {
            minor_width_m: self.metric_key(id, "minorWidth")?,
            minor_length_m: self.metric_key(id, "minorLength")?,
            urban_width_m: self.metric_key(id, "urbanWidth")?,
            urban_length_m: self.metric_key(id, "urbanLength")?,
            high_speed_width_m: self.metric_key(id, "highSpeedWidth")?,
            high_speed_length_m: self.metric_key(id, "highSpeedLength")?,
            setback_min_m: self.metric_key(id, "setbackMin")?,
            setback_max_m: self.metric_key(id, "setbackMax")?,
        })
    }

    /// Cited UK TSRGD 2016 Diag 1001.3 / Schedule 14 Part 2 crossing zig-zag controlled area (`uk-zebra-zigzag-controlled-area`).
    pub fn uk_zebra_zigzag_controlled_area(&self) -> Result<ZigZagCrossingSpec> {
        let id = "uk-zebra-zigzag-controlled-area";
        let to_u32 = |k: &str| -> Result<u32> {
            let v = self.metric_key(id, k)?;
            if !(v.is_finite() && v >= 1.0 && v <= 100.0) {
                return Err(anyhow!("rulebook \"{}\" entry \"{id}\"[{k}] out of range ({v})", self.meta.id));
            }
            Ok(v.round() as u32)
        };
        Ok(ZigZagCrossingSpec {
            line_width_m: self.metric_key(id, "lineWidth")?,
            mark_pitch_m: self.metric_key(id, "markPitch")?,
            lateral_offset_m: self.metric_key(id, "lateralOffset")?,
            standard_marks: to_u32("standardMarks")?,
            standard_length_m: self.metric_key(id, "standardLength")?,
            min_marks: to_u32("minMarks")?,
            min_length_m: self.metric_key(id, "minLength")?,
            max_marks: to_u32("maxMarks")?,
            max_length_m: self.metric_key(id, "maxLength")?,
        })
    }

    /// Cited UK TSRGD 2016 Diag 1043 yellow cross-hatched box junction marking (`uk-yellow-box-junction`).
    pub fn uk_yellow_box_junction(&self) -> Result<YellowBoxJunctionSpec> {
        let id = "uk-yellow-box-junction";
        Ok(YellowBoxJunctionSpec {
            boundary_line_width_min_m: self.metric_key(id, "boundaryLineWidthMin")?,
            boundary_line_width_max_m: self.metric_key(id, "boundaryLineWidthMax")?,
            diagonal_line_width_min_m: self.metric_key(id, "diagonalLineWidthMin")?,
            diagonal_line_width_max_m: self.metric_key(id, "diagonalLineWidthMax")?,
            diagonal_spacing_min_m: self.metric_key(id, "diagonalSpacingMin")?,
            diagonal_spacing_max_m: self.metric_key(id, "diagonalSpacingMax")?,
            angle_deg: self.metric_key(id, "angleDeg")?,
        })
    }

    /// Cited UK TSRGD 2016 Schedule 14 & TSM Chapter 6 primary near-side + secondary far-side signal siting (`uk-signal-primary-secondary-placement`).
    pub fn uk_signal_siting(&self) -> Result<UkSignalSitingSpec> {
        let id = "uk-signal-primary-secondary-placement";
        Ok(UkSignalSitingSpec {
            primary_near_side: self.metric_bool(id, "primaryNearSide")?,
            secondary_far_side: self.metric_bool(id, "secondaryFarSide")?,
            red_amber_starting_s: self.metric_key(id, "redAmberStartingS")?,
            leaving_amber_s: self.metric_key(id, "leavingAmberS")?,
        })
    }

    /// Cited public stairway & circular handrail geometry (`stair-riser-height`,
    /// `stair-tread-depth`, `stair-landing-depth`, `stair-flight-rise-max`,
    /// `public-stair-circular-handrail`, and `ramp-running-slope-max`).
    pub fn stair_standards(&self) -> Result<StairStandards> {
        let hr_h = self.metric_range("public-stair-circular-handrail", "height")?;
        let hr_d = self.metric_range("public-stair-circular-handrail", "diameter")?;
        Ok(StairStandards {
            riser_min_m: self.metric_key("stair-riser-height", "min")?,
            riser_max_m: self.metric_key("stair-riser-height", "max")?,
            tread_min_m: self.metric("stair-tread-depth")?,
            landing_depth_m: self.metric("stair-landing-depth")?,
            flight_rise_max_m: self.metric("stair-flight-rise-max")?,
            handrail_height_min_m: hr_h[0],
            handrail_height_max_m: hr_h[1],
            handrail_diameter_min_m: hr_d[0],
            handrail_diameter_max_m: hr_d[1],
            handrail_extension_min_m: self.metric_key(
                "public-stair-circular-handrail",
                "horizontalExtensionMin",
            )?,
            ramp_slope_max: self.ramp_running_slope_max()?,
        })
    }

    /// Cited default street, sidewalk, plaza, and curb paving palette for this
    /// jurisdiction (`paving-palette-default`, inherited along the parent chain).
    pub fn paving_palette(&self) -> Result<PavingPalette> {
        let v = self.metric_value(PAVING_PALETTE_ID)?;
        serde_json::from_value(v.clone())
            .with_context(|| format!("rulebook \"{}\" entry \"{PAVING_PALETTE_ID}\" has malformed paving palette", self.meta.id))
    }

    /// Cited corridor/alley special paving specifications (`special-paving-corridors`,
    /// inherited along the parent chain; empty list in baseline if a jurisdiction defines none).
    pub fn special_paving_corridors(&self) -> Result<Vec<SpecialPavingCorridor>> {
        let v = self.metric_value(SPECIAL_PAVING_CORRIDORS_ID)?;
        serde_json::from_value(v.clone()).with_context(|| {
            format!(
                "rulebook \"{}\" entry \"{SPECIAL_PAVING_CORRIDORS_ID}\" has malformed corridor list",
                self.meta.id
            )
        })
    }
}

impl CaStandards {
    /// Cited California/SF default paving and curb palette (`paving-palette-default`).
    pub fn paving_palette(&self) -> Result<PavingPalette> {
        let v = self.metric_value(PAVING_PALETTE_ID)?;
        serde_json::from_value(v.clone())
            .with_context(|| format!("California street standard \"{PAVING_PALETTE_ID}\" has malformed paving palette"))
    }

    /// Cited California/SF corridor and alley special-paving table (`special-paving-corridors`).
    pub fn special_paving_corridors(&self) -> Result<Vec<SpecialPavingCorridor>> {
        let v = self.metric_value(SPECIAL_PAVING_CORRIDORS_ID)?;
        serde_json::from_value(v.clone())
            .with_context(|| format!("California street standard \"{SPECIAL_PAVING_CORRIDORS_ID}\" has malformed corridor list"))
    }

    /// Cited California Building Code / 2010 ADA stairway & circular handrail dimensions.
    pub fn stair_standards(&self) -> Result<StairStandards> {
        let hr_h = self.metric_range("public-stair-circular-handrail", "height")?;
        let hr_d = self.metric_range("public-stair-circular-handrail", "diameter")?;
        Ok(StairStandards {
            riser_min_m: self.metric_key("stair-riser-height", "min")?,
            riser_max_m: self.metric_key("stair-riser-height", "max")?,
            tread_min_m: self.metric("stair-tread-depth")?,
            landing_depth_m: self.metric("stair-landing-depth")?,
            flight_rise_max_m: self.metric("stair-flight-rise-max")?,
            handrail_height_min_m: hr_h[0],
            handrail_height_max_m: hr_h[1],
            handrail_diameter_min_m: hr_d[0],
            handrail_diameter_max_m: hr_d[1],
            handrail_extension_min_m: self.metric_key(
                "public-stair-circular-handrail",
                "horizontalExtensionMin",
            )?,
            ramp_slope_max: self.metric("ramp-running-slope-max")?,
        })
    }
}

#[cfg(test)]
mod rulebook_tests {
    use super::*;

    #[test]
    fn bundled_rulebooks_resolve_all_verified_parameters_without_region_branches() {
        for (id, want_side, want_color) in [
            ("us-ca-sf", DrivingSide::Right, CenterLineColor::Yellow),
            ("jp-tokyo", DrivingSide::Left, CenterLineColor::White),
            ("nl-amsterdam", DrivingSide::Right, CenterLineColor::White),
            ("london-uk", DrivingSide::Left, CenterLineColor::White),
            ("un-vienna-baseline", DrivingSide::Right, CenterLineColor::White),
        ] {
            let rb = Rulebook::bundled(id).unwrap_or_else(|e| panic!("{id} failed: {e}"));
            assert_eq!(rb.driving_side(), want_side, "{id}");
            assert_eq!(rb.center_line_color(), want_color, "{id}");
            assert_eq!(rb.layer_ids().last().copied(), Some(UN_VIENNA_BASELINE_ID), "{id}: must terminate at un-vienna-baseline");
            assert!(rb.lane_width_urban().unwrap() > 2.5, "{id}");
            assert!(rb.lane_width_arterial().unwrap() > 2.8, "{id}");
            assert!(rb.lane_width_highway().unwrap() >= 3.5, "{id}");
            assert!(rb.lane_width_transit().unwrap() >= 3.0, "{id}");
            assert!(rb.lane_width_freight().unwrap() >= 3.0, "{id}");
            assert!(rb.turn_lane_width().unwrap() > 2.5, "{id}");
            assert!(rb.twltl_width().unwrap() >= 2.5, "{id}");
            assert!(rb.ramp_lane_width().unwrap() >= 3.2, "{id}");
            assert!(rb.bike_lane_width_min().unwrap() > 1.0, "{id}");
            assert!(rb.bike_lane_width_adjacent_parking().unwrap() >= 1.5, "{id}");
            assert!(rb.bike_lane_separated_width().unwrap() >= 2.0, "{id}");
            assert!(rb.bike_lane_buffer_width().unwrap() >= 0.4, "{id}");
            assert!(rb.parking_parallel_width().unwrap() >= 2.0, "{id}");
            assert!(rb.parking_parallel_length().unwrap() >= 6.0, "{id}");
            assert!(rb.parking_parallel_min_length().unwrap() >= 5.0, "{id}");
            let (ow, ol) = rb.parking_offstreet_stall().unwrap();
            assert!(ow >= 2.4 && ol >= 4.8, "{id}");
            assert!(rb.parking_curb_distance().unwrap() >= 0.25, "{id}");
            assert!(rb.shoulder_right_width().unwrap() >= 0.75, "{id}");
            assert!(rb.shoulder_left_median_width().unwrap() >= 0.5, "{id}");
            let (rsl, rsr) = rb.ramp_shoulders().unwrap();
            assert!(rsl >= 0.5 && rsr >= 1.5, "{id}");
            assert!(rb.curb_height().unwrap() >= 0.1, "{id}");
            assert!(rb.gutter_width().unwrap() >= 0.3, "{id}");
            assert!(rb.gutter_cross_slope().unwrap() > 0.02, "{id}");
            assert!(rb.carriageway_cross_slope().unwrap() > 0.01, "{id}");
            assert!(rb.sidewalk_cross_slope().unwrap() > 0.005, "{id}");
            assert!(rb.sidewalk_width_commercial().unwrap() >= 3.0, "{id}");
            assert!(rb.sidewalk_width_residential().unwrap() >= 2.0, "{id}");
            assert!(rb.sidewalk_width_industrial().unwrap() >= 1.5, "{id}");
            assert!(rb.sidewalk_width_alley().unwrap() >= 0.75, "{id}");
            assert!(rb.sidewalk_throughway_default().unwrap() >= 1.5, "{id}");
            assert!(rb.sidewalk_throughway_min().unwrap() >= 1.2, "{id}");
            assert!(rb.sidewalk_furnishing_min().unwrap() >= 0.8, "{id}");
            assert!(rb.sidewalk_frontage_min().unwrap() >= 0.3, "{id}");
            assert!(rb.sidewalk_edge_zone().unwrap() >= 0.25, "{id}");
            assert!(rb.sidewalk_scoring_grid().unwrap() >= 0.25, "{id}");
            assert!(rb.curb_ramp_width().unwrap() >= 1.0, "{id}");
            assert!(rb.curb_ramp_slope().unwrap() > 0.03, "{id}");
            assert!(rb.curb_ramp_flare_slope().unwrap() > 0.04, "{id}");
            assert!(rb.detectable_warning_depth().unwrap() >= 0.5, "{id}");
            assert!(rb.corner_radius_min().unwrap() >= 4.0, "{id}");
            assert!(rb.corner_radius_max().unwrap() >= rb.corner_radius_min().unwrap(), "{id}");
            assert!(rb.driveway_width_standard().unwrap() >= 3.0, "{id}");
            assert!(rb.driveway_wing_width().unwrap() >= 0.4, "{id}");
            assert!(rb.driveway_apron_depth().unwrap() >= 0.5, "{id}");
            assert!(rb.driveway_lip_height().unwrap() >= 0.01, "{id}");
            assert!(rb.taper_turn_bay_urban().unwrap() >= 10.0, "{id}");
            assert!(rb.turn_storage_min().unwrap() >= 10.0, "{id}");
            assert!(rb.taper_lane_reduction(11.18, 3.0).unwrap() >= 30.0, "{id}");
            assert!(rb.no_park_crosswalk_daylighting().unwrap() >= 5.0, "{id}");
            assert!(rb.no_park_fire_hydrant().unwrap() >= 2.0, "{id}");
            assert!(rb.no_park_signalized_approach().unwrap() >= 5.0, "{id}");
            assert!(rb.no_park_driveway().unwrap() >= 0.0, "{id}");
            assert!(rb.no_park_curb_ramp().unwrap() >= 0.0, "{id}");
            assert!(rb.tree_spacing_medium().unwrap() >= 6.0, "{id}");
            let (tba, tbl) = rb.tree_basin_size().unwrap();
            assert!(tba >= 0.9 && tbl >= 1.0, "{id}");
            assert!(rb.tree_hydrant_clearance().unwrap() >= 1.0, "{id}");
            assert!(rb.line_width_local_min().unwrap() >= 0.1, "{id}");
            assert!(rb.line_width_local_max().unwrap() >= rb.line_width_local_min().unwrap(), "{id}");
            assert!(rb.double_line_spacing().unwrap() >= 0.07, "{id}");
            let (bl, bg) = rb.broken_line_urban().unwrap();
            assert!(bl > 0.5 && bg > 1.0, "{id}");
            let (dl, dg) = rb.dotted_drop_line().unwrap();
            assert!(dl > 0.3 && dg > 0.5, "{id}");
            assert!(rb.limit_line_width().unwrap() >= 0.25, "{id}");
            assert!(rb.limit_line_setback().unwrap() >= 1.0, "{id}");
            assert!(rb.crosswalk_min_width().unwrap() >= 1.8, "{id}");
            assert!(rb.crosswalk_bar_width().unwrap() >= 0.3, "{id}");
            assert!(rb.crosswalk_bar_spacing().unwrap() >= 0.3, "{id}");
            assert!(rb.yellow_change_s(11.18).unwrap() >= 3.0, "{id}");
            assert!(rb.all_red_clearance_s().unwrap() >= 1.0, "{id}");
            assert!(rb.ped_walk_min_s().unwrap() >= 4.0, "{id}");
            assert!(rb.ped_walk_speed_mps().unwrap() >= 0.8, "{id}");
            assert!(rb.ped_buffer_s().unwrap() >= 1.0, "{id}");
            assert!(rb.ped_lpi_s().unwrap() >= 0.0, "{id}");
            assert!(rb.max_grade_freeway().unwrap() >= 0.04, "{id}");
            assert!(rb.max_grade_connector().unwrap() >= 0.04, "{id}");
            assert!(rb.max_grade_ramp().unwrap() >= 0.05, "{id}");
            assert!(rb.headroom_freeway().unwrap() >= 4.5, "{id}");
            assert!(rb.headroom_local().unwrap() >= 4.0, "{id}");
            assert!(rb.vehicle_width_max().unwrap() >= 2.5, "{id}");
            assert!(rb.speed_urban_mps().unwrap() >= 8.0, "{id}");
            assert!(rb.speed_highway_mps().unwrap() >= 20.0, "{id}");
            assert!(rb.barrier_height().unwrap() >= 0.8, "{id}");
            assert!(rb.barrier_base_width().unwrap() >= 0.4, "{id}");
            assert!(rb.ramp_running_slope_max().unwrap() >= 0.05, "{id}");
            let st = rb.stair_standards().unwrap_or_else(|e| panic!("{id} stair_standards failed: {e}"));
            assert!(st.riser_min_m >= 0.09 && st.riser_max_m <= 0.20 && st.riser_max_m > st.riser_min_m, "{id}: {st:?}");
            assert!(st.tread_min_m >= 0.25 && st.tread_min_m <= 0.35, "{id}: {st:?}");
            assert!(st.landing_depth_m >= 1.0 && st.landing_depth_m <= 2.0, "{id}: {st:?}");
            assert!(st.flight_rise_max_m >= 2.4 && st.flight_rise_max_m <= 4.5, "{id}: {st:?}");
            assert!(st.handrail_height_min_m >= 0.70 && st.handrail_height_max_m <= 1.05 && st.handrail_height_max_m > st.handrail_height_min_m, "{id}: {st:?}");
            assert!(st.handrail_diameter_min_m >= 0.025 && st.handrail_diameter_max_m <= 0.06 && st.handrail_diameter_max_m > st.handrail_diameter_min_m, "{id}: {st:?}");
            assert!(st.handrail_extension_min_m >= 0.25, "{id}: {st:?}");
            assert!(st.ramp_slope_max >= 0.05 && st.ramp_slope_max <= 0.12, "{id}: {st:?}");

            // Wave 1 sign, signal, bulb-out, advance-yield, accessible-sign, and 6 new control/marking accessors
            let smh = rb.sign_mounting_height_urban().unwrap_or_else(|e| panic!("{id} sign_mounting_height_urban: {e}"));
            assert!(smh.min_m >= 2.0 && smh.secondary_sign_min_m >= 1.5 && smh.overhead_min_m >= 4.5 && smh.overhead_state_highway_min_m >= smh.overhead_min_m, "{id}: {smh:?}");
            let slo = rb.sign_lateral_offset_urban().unwrap_or_else(|e| panic!("{id} sign_lateral_offset_urban: {e}"));
            assert!(slo.typical_from_curb_face_m >= 0.4 && slo.min_where_limited_m >= 0.2 && slo.typical_from_curb_face_m >= slo.min_where_limited_m, "{id}: {slo:?}");
            let sss = rb.stop_sign_size().unwrap_or_else(|e| panic!("{id} stop_sign_size: {e}"));
            assert!(sss.single_lane_conventional_m >= 0.6 && sss.multi_lane_conventional_m >= sss.single_lane_conventional_m && sss.oversized_m >= sss.expressway_m, "{id}: {sss:?}");
            assert!(rb.stop_sign_one_way_both_sides().unwrap() >= 8.0, "{id}");
            let soh = rb.signal_mounting_height_over_roadway().unwrap_or_else(|e| panic!("{id} signal_mounting_height_over_roadway: {e}"));
            assert!(soh.min_m >= 4.5 && soh.guidance_min_m >= soh.min_m && soh.max_top_guidance_m > soh.guidance_min_m, "{id}: {soh:?}");
            let ssh = rb.signal_mounting_height_side().unwrap_or_else(|e| panic!("{id} signal_mounting_height_side: {e}"));
            assert!(ssh.min_above_sidewalk_m >= 2.0 && ssh.min_median_near_side_m >= 1.2 && ssh.max_vertical_face_m > ssh.min_above_sidewalk_m, "{id}: {ssh:?}");
            assert!(rb.signal_lateral_offset().unwrap() >= 0.4, "{id}");
            let brr = rb.bulbout_return_radii().unwrap_or_else(|e| panic!("{id} bulbout_return_radii: {e}"));
            assert!(brr.inner_m >= brr.reduced_inner_m && brr.reduced_inner_m > brr.outer_m && brr.outer_m >= 2.0, "{id}: {brr:?}");
            let btl = rb.bulbout_transition_length().unwrap_or_else(|e| panic!("{id} bulbout_transition_length: {e}"));
            assert!(btl.r1_m >= 4.0 && btl.r2_m >= 2.5 && btl.length_for_8ft_widening_m > btl.length_for_4ft_widening_m, "{id}: {btl:?}");
            assert!(btl.length_for_widening(1.829) > 4.0, "{id}");
            let [adv_min, adv_max] = rb.advance_stop_yield_line().unwrap_or_else(|e| panic!("{id} advance_stop_yield_line: {e}"));
            assert!(adv_min >= 5.0 && adv_max >= 15.0 && adv_max > adv_min, "{id}: [{adv_min}, {adv_max}]");
            let pas = rb.parking_accessible_signs().unwrap_or_else(|e| panic!("{id} parking_accessible_signs: {e}"));
            assert!(pas.bottom_height_min_m >= 1.5 && pas.bottom_height_in_circulation_path_min_m >= 2.0 && pas.sign_area_min_m2 >= 0.04, "{id}: {pas:?}");

            let rail = rb.rail_crossing_stop_bar_setback().unwrap_or_else(|e| panic!("{id} rail_crossing_stop_bar_setback: {e}"));
            assert!(rail.min_from_nearest_rail_m >= 4.5 && rail.upstream_from_gate_m >= 2.0 && rail.min_from_nearest_rail_m > rail.upstream_from_gate_m, "{id}: {rail:?}");
            let gore = rb.gore_chevron_spec().unwrap_or_else(|e| panic!("{id} gore_chevron_spec: {e}"));
            assert!(gore.channelizing_line_width_m >= 0.2 && gore.chevron_width_m >= 0.4 && gore.spacing_typical_m >= gore.spacing_min_m && (gore.angle_deg - 45.0).abs() < 1e-6, "{id}: {gore:?}");
            let yst = rb.yield_shark_teeth_size().unwrap_or_else(|e| panic!("{id} yield_shark_teeth_size: {e}"));
            assert!(yst.base_min_m >= 0.3 && yst.base_max_m >= yst.base_min_m && yst.height_min_m >= 0.45 && yst.height_max_m >= yst.height_min_m && yst.spacing_min_m >= 0.07, "{id}: {yst:?}");
            let mini = rb.mini_roundabout_max_diameter().unwrap_or_else(|e| panic!("{id} mini_roundabout_max_diameter: {e}"));
            assert!(mini.dome_min_diameter_m >= 1.0 && (mini.dome_max_diameter_m - 4.0).abs() < 1e-6 && mini.dome_max_height_m <= 0.13 && mini.inscribed_diameter_max_m > mini.inscribed_diameter_min_m, "{id}: {mini:?}");
            let refg = rb.pedestrian_refuge_min_width().unwrap_or_else(|e| panic!("{id} pedestrian_refuge_min_width: {e}"));
            assert!(refg.min_width_m >= 1.5 && refg.preferred_width_m >= refg.min_width_m && refg.cut_through_clear_width_min_m >= 1.5, "{id}: {refg:?}");
            let rm = rb.ramp_meter_defaults().unwrap_or_else(|e| panic!("{id} ramp_meter_defaults: {e}"));
            assert!(rm.green_s >= 1.5 && rm.red_min_s >= 2.0 && rm.cycle_min_s >= 4.0 && rm.cycle_max_s >= 15.0 && rm.cars_per_green >= 1 && rm.stop_line_setback_from_signal_m >= 3.0, "{id}: {rm:?}");

            assert!(rb.metric("definitely-missing-entry").is_err(), "{id}: missing key must error");
        }
    }

    #[test]
    fn bundled_rulebooks_expose_regional_sign_style_bike_order_and_ca_primary_values() {
        let sf = Rulebook::bundled("us-ca-sf").unwrap();
        let tokyo = Rulebook::bundled("jp-tokyo").unwrap();
        let ams = Rulebook::bundled("nl-amsterdam").unwrap();
        let uk = Rulebook::london_uk().unwrap();
        let vienna = Rulebook::bundled("un-vienna-baseline").unwrap();

        assert_eq!(sf.sign_style(), SignStyleFamily::UsMutcd);
        assert_eq!(sf.bike_strip_order(), BikeStripOrderPolicy::SurveyOrClassIvCurbside);
        assert_eq!(tokyo.sign_style(), SignStyleFamily::JapanMlit);
        assert_eq!(tokyo.bike_strip_order(), BikeStripOrderPolicy::SurveyOrClassIvCurbside);
        assert_eq!(ams.sign_style(), SignStyleFamily::UnVienna);
        assert_eq!(ams.bike_strip_order(), BikeStripOrderPolicy::CurbsideSeparated);
        assert_eq!(uk.sign_style(), SignStyleFamily::UkTsrgd);
        assert_eq!(uk.bike_strip_order(), BikeStripOrderPolicy::CurbsideSeparated);
        assert_eq!(vienna.sign_style(), SignStyleFamily::UnVienna);
        assert_eq!(vienna.bike_strip_order(), BikeStripOrderPolicy::CurbsideSeparated);

        // Verify exact CA primary-source values and that all 6 new entries resolve from each region (not fallback)
        for id in [
            "rail-crossing-stop-bar-setback",
            "gore-chevron-marking",
            "yield-line-shark-teeth",
            "mini-roundabout-dome-max-diameter",
            "pedestrian-refuge-island-min-width",
            "ramp-meter-default-timing",
        ] {
            assert_eq!(sf.source_of(id), Some("us-ca-sf"), "CA must own {id}");
            assert_eq!(tokyo.source_of(id), Some("jp-tokyo"), "Tokyo must own {id}");
            assert_eq!(ams.source_of(id), Some("nl-amsterdam"), "Amsterdam must own {id}");
            assert_eq!(uk.source_of(id), Some(LONDON_UK_ID), "London UK must own {id}");
            assert_eq!(vienna.source_of(id), Some(UN_VIENNA_BASELINE_ID), "UN Vienna must own {id}");
        }

        // Spot-check exact CA MUTCD / Caltrans / PROWAG / CROW / MLIT distinctions
        assert!((sf.rail_crossing_stop_bar_setback().unwrap().min_from_nearest_rail_m - 4.572).abs() < 1e-6);
        assert!((sf.gore_chevron_spec().unwrap().chevron_width_m - 0.457).abs() < 1e-6);
        assert!((sf.yield_shark_teeth_size().unwrap().base_min_m - 0.305).abs() < 1e-6);
        assert!((ams.yield_shark_teeth_size().unwrap().base_min_m - 0.50).abs() < 1e-6);
        assert!((sf.pedestrian_refuge_min_width().unwrap().min_width_m - 1.829).abs() < 1e-6);
        assert!((ams.pedestrian_refuge_min_width().unwrap().min_width_m - 2.0).abs() < 1e-6);
        assert!((tokyo.sign_mounting_height_urban().unwrap().min_m - 2.5).abs() < 1e-6);
        assert!((sf.ramp_meter_defaults().unwrap().green_s - 1.5).abs() < 1e-6);

        // Verify CaStandards error-on-missing-value contract remains intact
        let ca = CaStandards::bundled().unwrap();
        assert!(ca.metric("definitely-not-a-standard").is_err());
        assert_eq!(ca.metric_key("rail-crossing-stop-bar-setback", "minFromNearestRail").unwrap(), 4.572);
    }

    #[test]
    fn hierarchical_city_state_country_un_vienna_fallback_works_and_errors_on_null() {
        let city = RulebookLayer::from_bytes(
            "de-by-munich",
            br#"{
                "jurisdiction": {
                    "id": "de-by-munich", "name": "Munich", "parent": "de-by",
                    "drivingSide": "Right", "emergencyCorridorRule": "CenterRettungsgasse",
                    "centerLineColor": "White", "crosswalkStyle": "Zebra",
                    "signalPlacement": "NearSidePole", "turnOnRedAllowed": false
                },
                "entries": [
                    { "id": "travel-lane-clearance-at-bulbout-auto-sf", "metricValue": 3.05 },
                    { "id": "unverified-only", "metricValue": null }
                ]
            }"#,
        )
        .unwrap();
        let state = RulebookLayer::from_bytes(
            "de-by",
            br#"{
                "jurisdiction": {
                    "id": "de-by", "name": "Bavaria", "parent": "de",
                    "drivingSide": "Right", "emergencyCorridorRule": "CenterRettungsgasse",
                    "centerLineColor": "White", "crosswalkStyle": "Zebra",
                    "signalPlacement": "NearSidePole", "turnOnRedAllowed": false
                },
                "entries": [
                    { "id": "curb-height-sf-standard", "metricValue": 0.14 }
                ]
            }"#,
        )
        .unwrap();
        let country = RulebookLayer::from_bytes(
            "de",
            br#"{
                "jurisdiction": {
                    "id": "de", "name": "Germany", "parent": "un-vienna-baseline",
                    "drivingSide": "Right", "emergencyCorridorRule": "CenterRettungsgasse",
                    "centerLineColor": "White", "crosswalkStyle": "Zebra",
                    "signalPlacement": "NearSidePole", "turnOnRedAllowed": false
                },
                "entries": [
                    { "id": "bike-lane-class-ii-width-min", "metricValue": 1.85 }
                ]
            }"#,
        )
        .unwrap();
        let rb = Rulebook::from_chain_with_baseline(vec![city, state, country], None).unwrap();
        assert_eq!(rb.layer_ids(), vec!["de-by-munich", "de-by", "de", UN_VIENNA_BASELINE_ID]);
        assert_eq!(rb.lane_width_urban().unwrap(), 3.05);
        assert_eq!(rb.source_of(CITY_LANE_ID), Some("de-by-munich"));
        assert_eq!(rb.curb_height().unwrap(), 0.14);
        assert_eq!(rb.source_of("curb-height-sf-standard"), Some("de-by"));
        assert_eq!(rb.bike_lane_width_min().unwrap(), 1.85);
        assert_eq!(rb.source_of("bike-lane-class-ii-width-min"), Some("de"));
        assert_eq!(rb.headroom_freeway().unwrap(), 4.5);
        assert_eq!(rb.source_of("structure-vertical-clearance-freeway"), Some(UN_VIENNA_BASELINE_ID));
        assert!(rb.metric("unverified-only").is_err(), "null metricValue must never become a silent default");

        // Also test one-call partial city override inheriting 77 metrics from un-vienna-baseline!
        let synthetic = Rulebook::from_override_bytes(
            "au-nsw-sydney",
            br#"{
                "jurisdiction": {
                    "id": "au-nsw-sydney", "name": "Sydney (Synthetic Test)", "parent": "un-vienna-baseline",
                    "drivingSide": "Left", "emergencyCorridorRule": "CurbPullOver",
                    "centerLineColor": "White", "crosswalkStyle": "Zebra",
                    "signalPlacement": "NearSidePole", "turnOnRedAllowed": false
                },
                "entries": [
                    { "id": "travel-lane-clearance-at-bulbout-auto-sf", "metricValue": 3.1 },
                    { "id": "curb-height-sf-standard", "metricValue": 0.15 }
                ]
            }"#,
        )
        .unwrap();
        assert_eq!(synthetic.driving_side(), DrivingSide::Left);
        assert_eq!(synthetic.lane_width_urban().unwrap(), 3.1);
        assert_eq!(synthetic.source_of(CITY_LANE_ID), Some("au-nsw-sydney"));
        assert_eq!(synthetic.source_of("crosswalk-min-width"), Some(UN_VIENNA_BASELINE_ID));
        assert!(synthetic.taper_lane_reduction(11.18, 3.0).unwrap() >= 30.0);
        assert_eq!(DrivingSide::Left.mirror_lateral(1.5), -1.5);
        assert_eq!(DrivingSide::Right.mirror_lateral(1.5), 1.5);
    }

    #[test]
    fn worldwide_rulebooks_expose_distinct_cited_paving_palettes_and_sf_corridors() {
        let sf = Rulebook::bundled("us-ca-sf").unwrap();
        let tokyo = Rulebook::bundled("jp-tokyo").unwrap();
        let ams = Rulebook::bundled("nl-amsterdam").unwrap();
        let uk = Rulebook::london_uk().unwrap();
        let vienna = Rulebook::bundled("un-vienna-baseline").unwrap();

        let p_sf = sf.paving_palette().expect("us-ca-sf paving palette");
        let p_tokyo = tokyo.paving_palette().expect("jp-tokyo paving palette");
        let p_ams = ams.paving_palette().expect("nl-amsterdam paving palette");
        let p_uk = uk.paving_palette().expect("london-uk paving palette");
        let p_vienna = vienna.paving_palette().expect("un-vienna-baseline paving palette");

        // All five bundled jurisdictions must resolve pairwise-distinct cited palettes
        let palettes = [
            ("us-ca-sf", &p_sf),
            ("jp-tokyo", &p_tokyo),
            ("nl-amsterdam", &p_ams),
            ("london-uk", &p_uk),
            ("un-vienna-baseline", &p_vienna),
        ];
        for i in 0..palettes.len() {
            for j in (i + 1)..palettes.len() {
                assert_ne!(
                    palettes[i].1, palettes[j].1,
                    "{} and {} paving palettes must differ",
                    palettes[i].0, palettes[j].0
                );
            }
        }

        assert_eq!(p_sf.sidewalk_residential, "concrete_broom");
        assert_eq!(p_sf.sidewalk_commercial, "concrete_commercial");
        assert_eq!(p_sf.curb_standard, "concrete");
        assert_eq!(p_sf.curb_historic, "granite");

        assert_eq!(p_tokyo.sidewalk_commercial, "concrete_pavers");
        assert_eq!(p_tokyo.sidewalk_residential, "concrete_pavers");

        assert_eq!(p_ams.carriageway_residential, "brick_running_bond");
        assert_eq!(p_ams.curb_standard, "granite");
        assert_eq!(p_ams.curb_shared, "flush");

        assert_eq!(p_uk.carriageway_alley, "granite_sett");
        assert_eq!(p_uk.carriageway_shared, "granite_sett");
        assert_eq!(p_uk.curb_standard, "granite");
        assert_eq!(uk.source_of(SPECIAL_PAVING_CORRIDORS_ID), Some(UN_VIENNA_BASELINE_ID));
        assert!(uk.special_paving_corridors().unwrap().is_empty());

        assert_eq!(p_vienna.sidewalk_residential, "concrete_broom");
        assert_eq!(p_vienna.sidewalk_commercial, "concrete_pavers");

        // Partial override city inherits paving palette from un-vienna-baseline cleanly
        let partial = Rulebook::from_override_bytes(
            "de-be-berlin",
            br#"{
                "jurisdiction": {
                    "id": "de-be-berlin", "name": "Berlin (Test)", "parent": "un-vienna-baseline",
                    "drivingSide": "Right", "emergencyCorridorRule": "CenterRettungsgasse",
                    "centerLineColor": "White", "crosswalkStyle": "Zebra",
                    "signalPlacement": "NearSidePole", "turnOnRedAllowed": false
                },
                "entries": []
            }"#,
        )
        .unwrap();
        assert_eq!(partial.paving_palette().unwrap(), p_vienna);
        assert_eq!(partial.source_of(PAVING_PALETTE_ID), Some(UN_VIENNA_BASELINE_ID));

        // SF cited corridors must include Market St brick, Lombard St brick, Jackson Sq, and granite-curb corridors
        let corridors = sf.special_paving_corridors().expect("SF special paving corridors");
        assert!(corridors.len() >= 8, "expected cited SF corridors, got {}", corridors.len());
        assert!(corridors.iter().any(|c| c.street == "Market Street" && c.sidewalk.as_deref() == Some("brick_herringbone")));
        assert!(corridors.iter().any(|c| c.street == "Lombard Street" && c.carriageway.as_deref() == Some("brick_herringbone")));
        assert!(corridors.iter().any(|c| c.street == "Hotaling Place"));
        assert!(corridors.iter().any(|c| c.street == "Gold Street"));
    }

    #[test]
    fn london_uk_rulebook_aliases_disk_load_inheritance_and_tsrgd_markings() {
        let uk = Rulebook::london_uk().expect("Rulebook::london_uk()");
        assert_eq!(uk.id(), LONDON_UK_ID);
        assert_eq!(uk.layer_ids(), vec![LONDON_UK_ID, UN_VIENNA_BASELINE_ID]);

        // All UK lookup aliases resolve identically in bundled() and load()
        let paths = DataPaths::discover().expect("discover repo root");
        for alias in ["london-uk", "gb", "uk", "uk-london", "gb-london", "london"] {
            let b = Rulebook::bundled(alias).unwrap_or_else(|e| panic!("bundled({alias}) failed: {e}"));
            let d = Rulebook::load(&paths, alias).unwrap_or_else(|e| panic!("load({alias}) failed: {e}"));
            assert_eq!(b.id(), LONDON_UK_ID, "bundled({alias})");
            assert_eq!(d.id(), LONDON_UK_ID, "load({alias})");
            assert_eq!(d.layer_ids(), vec![LONDON_UK_ID, UN_VIENNA_BASELINE_ID], "load({alias}) chain");
        }

        // Core UK TSRGD / DMRB / LTN 1/20 geometric & regulatory distinctions
        assert_eq!(uk.driving_side(), DrivingSide::Left);
        assert!(uk.roundabout_clockwise());
        assert_eq!(uk.metric_str("roundabout-circulation-direction", "direction").unwrap(), "clockwise");
        assert!(uk.metric_bool("roundabout-circulation-direction", "clockwise").unwrap());
        assert_eq!(uk.metric_str("roundabout-circulation-direction", "yieldToSide").unwrap(), "right");
        assert_eq!(uk.sign_style(), SignStyleFamily::UkTsrgd);
        assert_eq!(uk.signal_placement(), SignalPlacementStyle::NearSidePole);
        assert!(!uk.turn_on_red_allowed());
        assert!((uk.lane_width_highway().unwrap() - 3.65).abs() < 1e-6, "DMRB CD 127 3.65 m lane");
        assert!((uk.headroom_freeway().unwrap() - 5.03).abs() < 1e-6, "DMRB CD 127 5.03 m headroom");
        assert!((uk.curb_height().unwrap() - 0.125).abs() < 1e-6, "UK 125 mm half-battered kerb");
        assert!((uk.carriageway_cross_slope().unwrap() - 0.025).abs() < 1e-6, "DMRB CD 127 2.5% camber");
        assert!((uk.detectable_warning_depth().unwrap() - 0.8).abs() < 1e-6, "DfT 800 mm blister paving");
        assert!((uk.bike_lane_separated_width().unwrap() - 2.2).abs() < 1e-6, "LTN 1/20 2.2 m separated cycle track");
        assert!((uk.yellow_change_s(13.4).unwrap() - 3.0).abs() < 1e-6, "UK fixed 3.0 s leaving amber");
        assert!((uk.yellow_change_s(31.3).unwrap() - 3.0).abs() < 1e-6, "UK fixed 3.0 s leaving amber at 70 mph");
        let (pw, pl) = uk.parking_offstreet_stall().unwrap();
        assert!((pw - 2.4).abs() < 1e-6 && (pl - 4.8).abs() < 1e-6, "UK 2.4 x 4.8 m off-street bay");
        let (pmw, pt) = uk.parking_space_marking().unwrap();
        assert_eq!(pmw, [0.05, 0.1]);
        assert!((pt - 0.6).abs() < 1e-6);

        // TSRGD 2016 Diag 1003A double-broken Give Way line
        let gw = uk.uk_give_way_double_broken().expect("Diag 1003A");
        assert!((gw.line_width_m - 0.2).abs() < 1e-6);
        assert!((gw.mark_length_m - 0.6).abs() < 1e-6);
        assert!((gw.gap_length_m - 0.3).abs() < 1e-6);
        assert!((gw.row_spacing_m - 0.3).abs() < 1e-6);

        // TSRGD 2016 Diag 1023A Give Way road triangle
        let tri = uk.uk_give_way_road_triangle().expect("Diag 1023A");
        assert!((tri.minor_width_m - 1.0).abs() < 1e-6 && (tri.minor_length_m - 2.0).abs() < 1e-6);
        assert!((tri.urban_width_m - 1.25).abs() < 1e-6 && (tri.urban_length_m - 3.75).abs() < 1e-6);
        assert!((tri.high_speed_width_m - 1.5).abs() < 1e-6 && (tri.high_speed_length_m - 4.5).abs() < 1e-6);
        assert!((tri.setback_min_m - 2.0).abs() < 1e-6 && (tri.setback_max_m - 2.75).abs() < 1e-6);

        // TSRGD 2016 Diag 1001.3 / Schedule 14 Part 2 Zebra zig-zag controlled area
        let zz = uk.uk_zebra_zigzag_controlled_area().expect("Diag 1001.3");
        assert!((zz.line_width_m - 0.1).abs() < 1e-6);
        assert!((zz.mark_pitch_m - 2.0).abs() < 1e-6);
        assert!((zz.lateral_offset_m - 0.5).abs() < 1e-6);
        assert_eq!(zz.standard_marks, 8);
        assert!((zz.standard_length_m - 17.5).abs() < 1e-6);
        assert_eq!(zz.min_marks, 2);
        assert!((zz.min_length_m - 5.5).abs() < 1e-6);
        assert_eq!(zz.max_marks, 18);
        assert!((zz.max_length_m - 37.5).abs() < 1e-6);

        // TSRGD 2016 Diag 1043 Yellow Box Junction
        let bx = uk.uk_yellow_box_junction().expect("Diag 1043");
        assert!((bx.boundary_line_width_min_m - 0.15).abs() < 1e-6);
        assert!((bx.boundary_line_width_max_m - 0.2).abs() < 1e-6);
        assert!((bx.diagonal_spacing_min_m - 2.0).abs() < 1e-6);
        assert!((bx.diagonal_spacing_max_m - 5.0).abs() < 1e-6);
        assert!((bx.angle_deg - 45.0).abs() < 1e-6);

        // TSRGD Schedule 14 & TSM Ch 6 Primary Near-Side + Secondary Far-Side signal siting
        let sig = uk.uk_signal_siting().expect("UK signal siting");
        assert!(sig.primary_near_side && sig.secondary_far_side);
        assert!((sig.red_amber_starting_s - 2.0).abs() < 1e-6);
        assert!((sig.leaving_amber_s - 3.0).abs() < 1e-6);

        // DMRB CD 116 Mini-roundabout traversable dome (<= 4.0 m)
        let mini = uk.mini_roundabout_max_diameter().expect("DMRB CD 116 mini-roundabout");
        assert!((mini.dome_min_diameter_m - 1.0).abs() < 1e-6);
        assert!((mini.dome_max_diameter_m - 4.0).abs() < 1e-6);
        assert!((mini.dome_max_height_m - 0.125).abs() < 1e-6);
        assert!((mini.inscribed_diameter_max_m - 28.0).abs() < 1e-6);

        // Non-UK rulebooks must error on UK-only TSRGD entries (no silent defaults)
        for non_uk in ["us-ca-sf", "jp-tokyo", "nl-amsterdam", "un-vienna-baseline"] {
            let rb = Rulebook::bundled(non_uk).unwrap();
            assert!(rb.uk_give_way_double_broken().is_err(), "{non_uk} must not silently synthesize Diag 1003A");
            assert!(rb.uk_zebra_zigzag_controlled_area().is_err(), "{non_uk} must not silently synthesize Diag 1001.3");
            assert!(rb.uk_yellow_box_junction().is_err(), "{non_uk} must not silently synthesize Diag 1043");
        }

        // Partial UK municipal override inherits cleanly from london-uk -> un-vienna-baseline
        let manchester = Rulebook::from_override_bytes(
            "gb-eng-manchester",
            br#"{
                "jurisdiction": {
                    "id": "gb-eng-manchester",
                    "name": "Manchester (Synthetic Override)",
                    "parent": "london-uk",
                    "drivingSide": "Left",
                    "emergencyCorridorRule": "CurbPullOver",
                    "centerLineColor": "White",
                    "crosswalkStyle": "Zebra",
                    "signalPlacement": "NearSidePole",
                    "turnOnRedAllowed": false,
                    "signStyle": "UkTsrgd",
                    "bikeStripOrder": "CurbsideSeparated"
                },
                "entries": [
                    { "id": "travel-lane-clearance-at-bulbout-auto-sf", "metricValue": 3.05 }
                ]
            }"#,
        )
        .unwrap();
        assert_eq!(manchester.layer_ids(), vec!["gb-eng-manchester", LONDON_UK_ID, UN_VIENNA_BASELINE_ID]);
        assert!((manchester.lane_width_urban().unwrap() - 3.05).abs() < 1e-6);
        assert_eq!(manchester.source_of(CITY_LANE_ID), Some("gb-eng-manchester"));
        assert_eq!(manchester.source_of("uk-yellow-box-junction"), Some(LONDON_UK_ID));
        assert_eq!(manchester.source_of(SPECIAL_PAVING_CORRIDORS_ID), Some(UN_VIENNA_BASELINE_ID));
    }

    #[test]
    fn five_jurisdiction_matrix_contrasts_rht_lht_turn_on_red_roundabout_and_sign_family() {
        struct Expect {
            id: &'static str,
            side: DrivingSide,
            clockwise_roundabout: bool,
            turn_on_red: bool,
            sign_style: SignStyleFamily,
            signal_placement: SignalPlacementStyle,
            center_line: CenterLineColor,
            emergency: EmergencyCorridorRule,
        }
        let matrix = [
            Expect {
                id: "us-ca-sf",
                side: DrivingSide::Right,
                clockwise_roundabout: false,
                turn_on_red: true,
                sign_style: SignStyleFamily::UsMutcd,
                signal_placement: SignalPlacementStyle::FarSideMastArm,
                center_line: CenterLineColor::Yellow,
                emergency: EmergencyCorridorRule::CurbPullOver,
            },
            Expect {
                id: "london-uk",
                side: DrivingSide::Left,
                clockwise_roundabout: true,
                turn_on_red: false,
                sign_style: SignStyleFamily::UkTsrgd,
                signal_placement: SignalPlacementStyle::NearSidePole,
                center_line: CenterLineColor::White,
                emergency: EmergencyCorridorRule::CurbPullOver,
            },
            Expect {
                id: "jp-tokyo",
                side: DrivingSide::Left,
                clockwise_roundabout: true,
                turn_on_red: false,
                sign_style: SignStyleFamily::JapanMlit,
                signal_placement: SignalPlacementStyle::HorizontalOverhead,
                center_line: CenterLineColor::White,
                emergency: EmergencyCorridorRule::CurbPullOver,
            },
            Expect {
                id: "nl-amsterdam",
                side: DrivingSide::Right,
                clockwise_roundabout: false,
                turn_on_red: false,
                sign_style: SignStyleFamily::UnVienna,
                signal_placement: SignalPlacementStyle::NearSidePole,
                center_line: CenterLineColor::White,
                emergency: EmergencyCorridorRule::CenterRettungsgasse,
            },
            Expect {
                id: "un-vienna-baseline",
                side: DrivingSide::Right,
                clockwise_roundabout: false,
                turn_on_red: false,
                sign_style: SignStyleFamily::UnVienna,
                signal_placement: SignalPlacementStyle::NearSidePole,
                center_line: CenterLineColor::White,
                emergency: EmergencyCorridorRule::CenterRettungsgasse,
            },
        ];

        for e in matrix {
            let rb = Rulebook::bundled(e.id).unwrap_or_else(|err| panic!("{} failed: {err}", e.id));
            assert_eq!(rb.id(), e.id);
            assert_eq!(rb.driving_side(), e.side, "{} driving_side", e.id);
            assert_eq!(rb.roundabout_clockwise(), e.clockwise_roundabout, "{} roundabout_clockwise", e.id);
            assert_eq!(rb.turn_on_red_allowed(), e.turn_on_red, "{} turn_on_red", e.id);
            assert_eq!(
                rb.metric_bool("turn-on-red-after-stop", "right").unwrap(),
                e.turn_on_red,
                "{} turn-on-red-after-stop[right]",
                e.id
            );
            assert_eq!(rb.sign_style(), e.sign_style, "{} sign_style", e.id);
            assert_eq!(rb.signal_placement(), e.signal_placement, "{} signal_placement", e.id);
            assert_eq!(rb.center_line_color(), e.center_line, "{} center_line_color", e.id);
            assert_eq!(rb.emergency_corridor_rule(), e.emergency, "{} emergency_corridor_rule", e.id);
        }
    }

    #[test]
    fn all_five_rulebook_sources_have_valid_schema_and_non_empty_primary_citations() {
        let paths = DataPaths::discover().expect("discover repo root");
        let dir = paths.repo_root.join("scripts/world-data/sources");
        let files = [
            ("california-street-standards.json", false),
            ("tokyo-jp-street-standards.json", true),
            ("amsterdam-nl-street-standards.json", true),
            ("london-uk-street-standards.json", true),
            ("un-vienna-baseline-street-standards.json", true),
        ];

        for (filename, require_all_non_null) in files {
            let full = dir.join(filename);
            let bytes = std::fs::read(&full).unwrap_or_else(|e| panic!("reading {}: {e}", full.display()));
            let doc: serde_json::Value =
                serde_json::from_slice(&bytes).unwrap_or_else(|e| panic!("parsing {filename}: {e}"));

            // Top-level sourceHierarchy must be non-empty with valid primary-source URLs and editions
            let hierarchy = doc
                .get("sourceHierarchy")
                .and_then(|v| v.as_array())
                .unwrap_or_else(|| panic!("{filename}: missing sourceHierarchy array"));
            assert!(!hierarchy.is_empty(), "{filename}: sourceHierarchy cannot be empty");
            for (idx, src) in hierarchy.iter().enumerate() {
                for field in ["name", "edition", "url", "scope", "confidence"] {
                    let s = src.get(field).and_then(|v| v.as_str()).unwrap_or("");
                    assert!(
                        !s.trim().is_empty(),
                        "{filename}: sourceHierarchy[{idx}].{field} must be non-empty"
                    );
                }
                let url = src.get("url").and_then(|v| v.as_str()).unwrap();
                assert!(
                    url.starts_with("https://"),
                    "{filename}: sourceHierarchy[{idx}].url must be https://, got {url}"
                );
            }

            let entries = doc
                .get("entries")
                .and_then(|v| v.as_array())
                .unwrap_or_else(|| panic!("{filename}: missing entries array"));
            assert!(entries.len() >= 95, "{filename}: expected full standards table, got {}", entries.len());

            let mut seen_ids = HashSet::new();
            for entry in entries {
                let id = entry
                    .get("id")
                    .and_then(|v| v.as_str())
                    .filter(|s| !s.trim().is_empty())
                    .unwrap_or_else(|| panic!("{filename}: entry missing non-empty id"));
                assert!(seen_ids.insert(id.to_string()), "{filename}: duplicate entry id \"{id}\"");

                let metric = entry.get("metricValue");
                let has_verified_metric = metric.is_some_and(|v| !v.is_null());
                if require_all_non_null {
                    assert!(has_verified_metric, "{filename}: entry \"{id}\" must have non-null metricValue");
                }

                // Every verified entry must carry full primary-source citation metadata
                if has_verified_metric {
                    for field in ["source", "section", "url", "condition", "applicability", "confidence"] {
                        let val = entry.get(field).and_then(|v| v.as_str()).unwrap_or("");
                        assert!(
                            !val.trim().is_empty(),
                            "{filename}: verified entry \"{id}\" missing non-empty \"{field}\""
                        );
                    }
                    let url = entry.get("url").and_then(|v| v.as_str()).unwrap();
                    assert!(
                        url.starts_with("https://"),
                        "{filename}: entry \"{id}\" url must start with https://, got {url}"
                    );
                    let url_lc = url.to_ascii_lowercase();
                    assert!(
                        !url_lc.contains("google.com") && !url_lc.contains("streetview"),
                        "{filename}: entry \"{id}\" uses prohibited source URL {url}"
                    );
                    if filename == "london-uk-street-standards.json" {
                        let uk_official = url_lc.starts_with("https://www.legislation.gov.uk/")
                            || url_lc.starts_with("https://www.standardsforhighways.co.uk/")
                            || url_lc.starts_with("https://www.gov.uk/")
                            || url_lc.starts_with("https://tfl.gov.uk/")
                            || url_lc.starts_with("https://www.orr.gov.uk/");
                        assert!(
                            uk_official,
                            "{filename}: entry \"{id}\" must cite an official UK primary source URL, got {url}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn frontage_rows_resolve_from_the_sf_rulebook() {
        let rb = Rulebook::bundled("us-ca-sf").unwrap();
        let f = rb.frontage_standards().unwrap();
        let inch = 0.0254;
        let near = |a: f64, b: f64| (a - b).abs() < 1e-3;
        // the 2025 CRC handout and CBC 1011.5.2
        assert!(near(f.dwelling.riser_max_m, 7.75 * inch) && near(f.dwelling.tread_min_m, 10.0 * inch));
        assert!(near(f.other.riser_max_m, 7.0 * inch) && near(f.other.tread_min_m, 11.0 * inch));
        assert!(near(f.dwelling.variation_max_m, 0.375 * inch));
        assert_eq!(f.dwelling.handrail_risers_min, 4);
        // guards: 30 in drop within 36 in; 42 in for both until the user approves the 36 in entry
        assert!(near(f.guard_drop_m, 30.0 * inch) && near(f.guard_zone_m, 36.0 * inch));
        assert!(near(f.other.guard_height_m, 42.0 * inch));
        assert!(near(f.dwelling.guard_height_m, 42.0 * inch), "the pending 36 in entry is not read");
        assert!(near(f.guard_opening_sphere_m, 4.0 * inch) && near(f.stair_triangle_sphere_m, 6.0 * inch));
        // landings and doors
        assert!(near(f.landing_drop_dwelling_m, 7.75 * inch) && near(f.dwelling.landing_depth_min_m, 36.0 * inch));
        assert!(near(f.other.landing_depth_min_m, 48.0 * inch));
        // the walk and the public way
        assert!(near(f.walk_slab_thickness_m, 3.5 * inch));
        assert!((f.walk_cross_slope - 0.2 / 12.0).abs() < 1e-4, "1/5 in per ft");
        assert!(near(f.throughway_m, 6.0 * 0.3048));
        assert!(near(f.encroachment_width_share_max, 0.25) && near(f.encroachment_area_share_max, 0.10));
        assert!(near(f.warp_rail_min_m, 30.0 * inch));
        assert!(near(f.stepped_walk_grade, 0.30) && near(f.rough_walk_grade, 0.10));
        assert!(near(f.bottom_riser_slope_max, 1.0 / 12.0));
        assert_eq!(FrontageOccupancy::from_units(2), FrontageOccupancy::Dwelling);
        assert_eq!(FrontageOccupancy::from_units(3), FrontageOccupancy::Other);
        assert_eq!(FrontageOccupancy::from_units(0), FrontageOccupancy::Other);
        // every row the frontage reads carries its citation
        let ca = CaStandards::bundled().unwrap();
        ca.check_deviations(CALIFORNIA_STREET_DEVIATIONS).unwrap();
        for id in [
            "dwelling-stair-guard-crc", "guard-height-cbc-1015", "stair-bottom-riser-sloped-walk", "stair-dwelling-riser-tread-cbc",
            "warped-driveway-encroachment-sf", "driveway-construction-sf-87171", "area-well-size", "garage-structure-in-setback-steep-sf",
        ] {
            assert!(rb.knows(id), "{id}");
            assert!(rb.source_of(id).is_some_and(|s| !s.trim().is_empty()), "{id} has a source");
        }
        // qualitative rows: known, no number to read
        for id in ["sidewalk-repair-by-lot-sf", "garage-floor-slope-to-door"] {
            assert!(rb.knows(id), "{id}");
            assert!(rb.metric_value(id).is_err(), "{id} has no number");
        }
    }
}
