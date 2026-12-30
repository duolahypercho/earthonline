//! Archetype `stucco-row` (src/world/buildings/archetypes/stucco-row.js): the
//! San Francisco tract and interwar stucco row house, its spec, its detail pass
//! and its close-range (LOD0) detail. The close-detail helpers cottage-garage
//! uses (`close_context`, `close_ring`, `close_grid`, ...) are public here.
//!
//! Not ported: `refreshWorld` (Rust parts carry no world box), the plan's
//! `diagnostics` and `checkPlanContainment` (reports only), and the entry
//! aperture's `y0`/`height`/`world` updates (the Rust aperture record has no such
//! fields; its `stoop` is recorded).

use crate::classify::Classified;
use crate::elevation::{BayRecord, DOOR_LEAF_FOOT_M, DOOR_LEAF_GAPS_M, DOOR_LEAF_M, DOOR_LEAF_TOLERANCE_M, OpeningRecord, Part, PartArgs, Plan, Shape, arc_points, real_doors, trim_profile, trim_profile_d};
use crate::frame::{Basis, Edge, Frame, P2, point_in_polygon};
use crate::js::*;
use crate::rng::Rng;
use std::collections::HashSet;
use std::f64::consts::PI;

pub const STUCCO_ROW_VERSION: &str = "sf-archetype-stucco-row-v8";

const TRACT_DISTRICTS: [&str; 12] = [
    "Sunset/Parkside",
    "Inner Sunset",
    "West of Twin Peaks",
    "Excelsior",
    "Oceanview/Merced/Ingleside",
    "Visitacion Valley",
    "Portola",
    "Outer Mission",
    "Bayview Hunters Point",
    "Lakeshore",
    "Seacliff",
    "Twin Peaks",
];
const RICHMOND_DISTRICTS: [&str; 2] = ["Inner Richmond", "Outer Richmond"];
const ROLL_YEAR_PLACEHOLDER: f64 = 1900.0;

const GARAGE_STOREY_MIN: f64 = 2.7;
const GARAGE_STOREY_MAX: f64 = 2.85;
const GARAGE_STOREY_LOW_M: f64 = 2.4;
const UPPER_STOREY_M: f64 = 2.95;
const MIN_STOREY_M: f64 = 2.3;
const FRONT_END_PIER_M: f64 = 0.3;
const ENTRY_BAY_M: f64 = 1.75;
const GARAGE_BAY_M: f64 = 3.3;
const WINDOW_BAY_M: f64 = 4.2;
const GARAGE_DOOR_WIDTH: f64 = 2.55;
const GARAGE_DOOR_HEIGHT: f64 = 2.15;
const RISER_M: f64 = 0.18;
const DOOR_CLEAR_M: f64 = 2.0;
/// The entry's door frame (`entranceSpec.frameWidth`) and the stair porch's.
const ENTRY_FRAME_M: f64 = 0.07;
const PORCH_RECESS_M: f64 = 0.9;
const WALL_THICKNESS_M: f64 = 0.28;
const PICTURE_MAX_M: f64 = 3.0;
const MODERNE_BAY_DEPTH_M: f64 = 0.4;
const ORNAMENT_STOREYS: usize = 2;
const CORNER_RETURN_MIN_M: f64 = 4.0;
const RETURN_BAY_M: f64 = 2.9;
const LOT_LINE_BAY_M: f64 = 3.0;
const STEPPED_MIN: f64 = 1.8;
const STEPPED_MAX: f64 = 6.0;
const STEPPED_SETBACK_MIN: f64 = 0.4;
const STEPPED_SETBACK_MAX: f64 = 5.0;
const STEPPED_PORCH_RECESS_M: f64 = 0.32;
const TREAD_M: f64 = 0.28;
const STAIR_MAX_RISER: f64 = 0.195;
const STAIR_TREAD: f64 = 0.26;
const STAIR_MIN_TREAD: f64 = 0.24;
const STAIR_LANDING: f64 = 0.95;
const STAIR_MIN_LANDING: f64 = 0.6;
const STAIR_MAX_WIDTH: f64 = 1.3;
const STAIR_DOOR: f64 = 2.05;
pub const STUCCO_ROW_TRIANGLE_BUDGET: f64 = 2200.0;
const ROOF_PLANT_RESERVE_TRI: f64 = 100.0;

// (`--doelger-blueprint`) Authentic 1940s San Francisco Outer Sunset / Henry Doelger
// 25-ft residential row-house proportions (calibrated to `sf-building-ds91422` & 37th–43rd Ave).
const DOELGER_GROUND_STOREY_M: f64 = 2.78;
const DOELGER_UPPER_STOREY_M: f64 = 3.28; // ~3.00 m (9'10") clear grand parlor ceiling under 0.25 m slab
const DOELGER_PARAPET_SHOULDER_M: f64 = 0.66;
const DOELGER_PARAPET_PEAK_M: f64 = 6.96; // scales cleanly with 3.28 m grand upper storey + stepped parapet crest
const DOELGER_END_PIER_M: f64 = 0.14;
const DOELGER_GARAGE_WIDTH_M: f64 = 2.70;
const DOELGER_GARAGE_HEIGHT_M: f64 = 2.18;
const DOELGER_GARAGE_RECESS_M: f64 = 0.40;
const DOELGER_TUNNEL_PORTAL_W_M: f64 = 1.65;
const DOELGER_TUNNEL_PORTAL_H_M: f64 = 2.68;
const DOELGER_TUNNEL_ARCH_RISE_M: f64 = 0.26;
const DOELGER_OPEN_STAIR_W_M: f64 = 1.52;
const DOELGER_BAY_SILL_M: f64 = 0.52;
const DOELGER_BAY_HEAD_M: f64 = 2.58;
const DOELGER_BARREL_BAY_W_M: f64 = 4.80;
const DOELGER_BARREL_BAY_DEPTH_M: f64 = 0.75;
const DOELGER_CANTED_BAY_W_M: f64 = 5.00;
const DOELGER_CANTED_BAY_DEPTH_M: f64 = 0.65;
const DOELGER_TRIANGLE_BUDGET: f64 = 4200.0;

/// The stair porch's door opening over its top tread: `STAIR_DOOR`, or with `--real-doors`
/// tall enough for a standard leaf (`DOOR_LEAF_M`) under the frame's head (2.13 m).
fn stair_door() -> f64 {
    if real_doors() { STAIR_DOOR.max(DOOR_LEAF_M + DOOR_LEAF_GAPS_M + ENTRY_FRAME_M) } else { STAIR_DOOR }
}

/// The stoop entry's opening over its top step: `DOOR_CLEAR_M` and 0.08 m of frame, or with
/// `--real-doors` tall enough for a standard leaf under the frame's head (2.13 m).
fn stoop_door_clear() -> f64 {
    let before = DOOR_CLEAR_M + 0.08;
    if real_doors() { before.max(DOOR_LEAF_M + DOOR_LEAF_GAPS_M + ENTRY_FRAME_M) } else { before }
}

/// Look development only (the `kit_export_obj` example): a list of (style, pitched
/// roof) that every stucco row takes in turn by its seed, so one street shows the
/// archetype's whole range. The game never sets it: None leaves the style to the
/// record's year and district and the roof to the survey, as before.
static STYLE_OVERRIDE: std::sync::RwLock<Option<Vec<(String, bool)>>> = std::sync::RwLock::new(None);

/// Set or clear the look-development style list (see `STYLE_OVERRIDE`).
pub fn set_style_override(list: Option<Vec<(String, bool)>>) {
    *STYLE_OVERRIDE.write().unwrap_or_else(|e| e.into_inner()) = list;
}

static VARIETY: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// `--stucco-variety`: every stucco row varies its facade within its style, as the
/// tract builders did on one block (one builder, one year, each front a little
/// different): its style's own features on or off per house (arches, hoods, bands,
/// glass block, eyebrows, veneer, balconettes), its parapet height and window reveal,
/// replacement windows on some, and the moderne curved bay on about half of the
/// moderne houses instead of all. Off: the style's features as before.
pub fn set_variety(on: bool) {
    VARIETY.store(on, std::sync::atomic::Ordering::Relaxed);
}

/// Whether `--stucco-variety` is on.
pub fn variety() -> bool {
    VARIETY.load(std::sync::atomic::Ordering::Relaxed)
}

static STOREY_HEIGHTS: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);

/// `--stucco-storey-heights` (on by default since the 1:1 world, 2026-12-03): a stucco row's
/// front is at least as tall as SF Planning's measured section of the type ("one story over
/// integrated garage"): a garage storey, one living storey and the parapet and roof zone
/// above it (`MEASURED_*`). The record's height (a roof median, which runs lower than the
/// front parapet the street sees) is kept where it is taller. `--no-stucco-storey-heights`:
/// the storeys as before.
pub fn set_storey_heights(on: bool) {
    STOREY_HEIGHTS.store(on, std::sync::atomic::Ordering::Relaxed);
}

/// Whether `--stucco-storey-heights` is on.
pub fn storey_heights() -> bool {
    STOREY_HEIGHTS.load(std::sync::atomic::Ordering::Relaxed)
}

/// A tag for the kit tile cache key (empty with all switches off).
pub fn cache_tag() -> String {
    let tags: Vec<&str> = [
        (variety(), "stucco-variety-v1"),
        (storey_heights(), "stucco-storeys-v1"),
        (ground_level_storeys(), "ground-level-storeys-v1"),
        (open_bay_windows(), "open-bay-windows-v7"),
        (open_bay_windows() && full_bay_openings(), "full-bay-openings-v1"),
        (crate::house_plans::doelger_active(), "doelger-blueprint-v5"),
    ]
    .into_iter()
    .filter(|t| t.0)
    .map(|t| t.1)
    .collect();
    tags.join("+")
}

static OPEN_BAY_WINDOWS: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// (`--enterable-houses` with `--house-interior-detail`, off by default) Cut real window openings
/// behind projecting stucco-row bays and split canted-bay walls into apron + head bands so
/// two-way glazing lets daylight in and lets viewers see out/in through the bay window.
pub fn set_open_bay_windows(on: bool) {
    OPEN_BAY_WINDOWS.store(on, std::sync::atomic::Ordering::Relaxed);
}

/// A shut leaf's clearance in its frame each side: a centimetre, none for a walk-in house,
/// where the slot let the street and its light into the hall.
fn leaf_gap() -> f64 {
    if open_bay_windows() { 0.0 } else { 0.01 }
}

pub fn open_bay_windows() -> bool {
    OPEN_BAY_WINDOWS.load(std::sync::atomic::Ordering::Relaxed)
}

static FULL_BAY_OPENINGS: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// `--full-bay-openings` (off by default; with open bay windows): the opening in the wall behind
/// a bay goes from the sill to the head of the bay's own glass. It stopped at 2.46 m whatever the
/// storey's height, and its sill and head then moved with the building's draw for its windows
/// (typology.rs), so a strip of the street's wall stood behind the glass, painted as the front,
/// in sight of the room.
pub fn set_full_bay_openings(on: bool) {
    FULL_BAY_OPENINGS.store(on, std::sync::atomic::Ordering::Relaxed);
}

pub fn full_bay_openings() -> bool {
    FULL_BAY_OPENINGS.load(std::sync::atomic::Ordering::Relaxed)
}

static GROUND_LEVEL_STOREYS: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// (`--ground-level`, off by default) with `--stucco-storey-heights`: a stucco row's
/// height is laid out as rows are built (`storey_stack_banded`): the garage storey in its
/// measured range, as many upper storeys as keep each in a real band (`UPPER_BAND_M`),
/// what is left into the parapet and roof zone and a raised entry floor up to their caps,
/// and the rest left off (the record's height is a roof median, not a measured front);
/// an upper window's head under its storey's top by a header (`HEADER_M`), so a taller
/// storey has taller windows, not a blank band. Off: the storeys as before.
pub fn set_ground_level_storeys(on: bool) {
    GROUND_LEVEL_STOREYS.store(on, std::sync::atomic::Ordering::Relaxed);
}

/// Whether the `--ground-level` storeys are on (with `--stucco-storey-heights`).
pub fn ground_level_storeys() -> bool {
    storey_heights() && GROUND_LEVEL_STOREYS.load(std::sync::atomic::Ordering::Relaxed)
}

/// The measured section of an Outer Sunset tract house (`--stucco-storey-heights`), from
/// SF Planning's discretionary-review packets of the type (sections and elevations of the
/// existing houses): the garage storey floor to floor 8'6" (2.59 m; 1856 29th Ave,
/// 2019-012023DRP; 2375 Funston Ave, 2019-015785DRP) to 9'0" (2.74 m; 3627 Ortega St,
/// 2020-001090DRP); the upper storey 8'9" (2.67 m) and the parapet and roof zone above it
/// 3'6" to 3'10" (1.07-1.17 m; 2375 Funston Ave). Whole heights in the same notices:
/// 19'6" to 23'0" (5.94-7.01 m).
const MEASURED_GARAGE_STOREY_M: (f64, f64) = (2.59, 2.74);
const MEASURED_UPPER_STOREY_M: f64 = 2.67;
const MEASURED_ROOF_ZONE_M: (f64, f64) = (1.07, 1.17);
/// The roof deck under a flat roof's parapet (the planner's own `reserve` rule).
const ROOF_DECK_M: f64 = 0.06;
/// (`--ground-level`) An upper storey floor to floor (m): 8'0" to 10'0", INFERRED round
/// the measured 2.67 m (two storeys over the garage on taller fronts, as both houses in
/// the Sunset reference photo R2, not one tall one).
const UPPER_BAND_M: (f64, f64) = (2.44, 3.05);
/// (`--ground-level`) The parapet and roof zone at most (m; INFERRED about 1.6 m over the
/// measured 1.07-1.17 m), and the garage storey at most when its entry floor is raised a
/// few more stoop risers (m; INFERRED: two 0.18 m risers over the measured 2.74 m).
const ROOF_ZONE_CAP_M: f64 = 1.6;
const RAISED_GARAGE_CAP_M: f64 = 3.1;
/// (`--ground-level`) An upper window's head under its storey's top (m; INFERRED: a
/// header of 0.3-0.45 m under the next floor; at the measured 2.67 m storey the head
/// stays where the old 2.3 m cap put it).
const HEADER_M: f64 = 0.37;

/// The style's own features a house may have or not, with each one's share of houses
/// (`--stucco-variety`). INFERRED shares from the city's tract fronts (reference
/// photos: arched or square picture windows and garages, hoods, speed-line bands, glass
/// block, brick veneer, iron balconettes all come and go house to house).
fn variety_features(style: &str) -> &'static [(&'static str, f64)] {
    match style {
        "tract-storybook" => &[("archedPicture", 0.75), ("archedGarage", 0.6), ("archedPorch", 0.7), ("entryHood", 0.55), ("pictureHood", 0.45), ("balconette", 0.2)],
        "interwar" => &[("archedPicture", 0.6), ("archedGarage", 0.5), ("archedPorch", 0.75), ("entryHood", 0.6), ("eyebrows", 0.3), ("balconette", 0.2)],
        "tract-moderne" => &[("bands", 0.7), ("glassBlock", 0.45), ("eyebrow", 0.25), ("balconette", 0.15)],
        "tract-postwar" => &[("eyebrow", 0.6), ("veneer", 0.5), ("band", 0.3)],
        "marina-mediterranean" => &[("eyebrows", 0.6), ("balconette", 0.5), ("archedTop", 0.7), ("archedPicture", 0.3), ("entryHood", 0.4)],
        "richmond-row" => &[("band", 0.6), ("eyebrows", 0.35), ("entryHood", 0.4), ("balconette", 0.15)],
        _ => &[],
    }
}

/// Vary one house's treatment within its style (`--stucco-variety`), on its own random
/// stream so every other draw of the house is unchanged.
fn vary_treatment(style: &str, seed: u32, t: &mut J) {
    let mut r = Rng::new(&format!("{seed}|stucco-row-variety"));
    if !t.is_object() {
        *t = json!({});
    }
    for (key, share) in variety_features(style) {
        let on = r.next() < *share;
        if t.at(key).is_none() {
            set(t, key, json!(on));
        }
    }
    let base = style_base(style);
    let parapet = base.num("parapet") * (0.75 + 0.6 * r.next());
    set(t, "parapet", json!(parapet));
    let reveal = base.num("reveal") + (-0.03 + 0.07 * r.next());
    set(t, "reveal", json!(reveal.max(0.06)));
    // replacement windows: aluminium sliders in the older styles, white vinyl in the post-war
    if r.next() < 0.3 {
        set(t, "frame", json!(if style == "tract-postwar" { "painted-white" } else { "anodized-aluminium" }));
    }
}

/// A Sunset tract lot's frontage (25 ft) on the true plan, in metres.
const TRACT_LOT_FRONT_M: f64 = 7.62;

/// The cell the lot count is measured in (drawn metres): neighbours share one but for
/// the few that straddle its edge, and within it a front's few-tenths-of-a-degree turn
/// from its neighbour's moves the count by well under a lot.
const LOT_CELL_M: f64 = 160.0;

/// The house's lot parity along its street (`--stucco-variety`): its front's midpoint
/// measured along the street from the corner of its 160 m cell (not from the map's
/// origin, kilometres away, where a neighbour's slightly turned front would land lots
/// apart), the direction pointed along its dominant axis so neighbours agree, in tract
/// lot widths. Neighbours differ by one lot, so alternate lots can take turns.
fn lot_parity(frame: &Frame) -> u32 {
    let Some(front) = frame.edge_for_role("front") else { return 0 };
    let (mut ux, mut uz) = (front.u.x, front.u.z);
    if (ux.abs() >= uz.abs() && ux < 0.0) || (uz.abs() > ux.abs() && uz < 0.0) {
        ux = -ux;
        uz = -uz;
    }
    let (mx, mz) = (front.midpoint.x, front.midpoint.z);
    let (ax, az) = ((mx / LOT_CELL_M).floor() * LOT_CELL_M, (mz / LOT_CELL_M).floor() * LOT_CELL_M);
    let lot_w = TRACT_LOT_FRONT_M * eo_data::groundscale::scale();
    let along = (mx - ax) * ux + (mz - az) * uz;
    ((along / lot_w).floor() as i64).rem_euclid(2) as u32
}

/// The share of houses of a style that draw a measured bay curved. With
/// `--stucco-variety` the moderne share drops to about half, and alternate lots take
/// turns (even lots 1.5 times the share, odd lots 0.3 times), so two curved bays side
/// by side are rare (a pair about 0.14 of the time on a moderne block, 0.30 with
/// independent draws, every pair without the switch).
fn curved_share(style: &str, parity: u32) -> f64 {
    let base = curved_bay_share(style).unwrap_or(0.0);
    if !variety() {
        return base;
    }
    let base = if style == "tract-moderne" { 0.55 } else { base };
    if parity == 0 { (base * 1.5).min(1.0) } else { base * 0.3 }
}

fn style_override(seed: u32) -> Option<(&'static str, bool)> {
    let g = STYLE_OVERRIDE.read().unwrap_or_else(|e| e.into_inner());
    let list = g.as_ref().filter(|l| !l.is_empty())?;
    let (name, pitched) = &list[seed as usize % list.len()];
    let style = ["tract-storybook", "interwar", "tract-moderne", "tract-postwar", "marina-mediterranean", "richmond-row"]
        .into_iter()
        .find(|s| s == name)?;
    Some((style, *pitched))
}

fn paint(name: &str) -> u32 {
    match name {
        "white" => 0xffffff,
        "cream" => 0xfff3dc,
        "butter" => 0xfff0c2,
        "peach" => 0xffe0c8,
        "blush" => 0xf9dad8,
        "salmon" => 0xf8d6c6,
        "pink" => 0xf7d8dc,
        "rose" => 0xf2d0d6,
        "mint" => 0xdaf0dc,
        "sage" => 0xdfe8cf,
        "powder" => 0xd9e7f5,
        "sky" => 0xcfe0f2,
        "lilac" => 0xe6dcf0,
        "sand" => 0xeedfc4,
        "stone" => 0xe0dbd1,
        "dove" => 0xd6d8da,
        _ => 0xffffff,
    }
}

fn district_palette(group: &str) -> &'static [&'static str] {
    match group {
        "marina" => &["white", "white", "cream", "sand", "butter", "peach", "stone"],
        "tract" => &["white", "white", "white", "cream", "cream", "dove", "stone", "pink", "salmon", "peach", "mint", "powder"],
        "richmond" => &["white", "dove", "stone", "sand", "powder", "sage", "cream"],
        _ => &["white", "cream", "sand", "sage", "powder", "peach", "stone", "butter"],
    }
}

fn style_palette_bias(style: &str) -> Option<&'static [&'static str]> {
    match style {
        "tract-moderne" => Some(&["white", "cream", "powder", "mint"]),
        "tract-postwar" => Some(&["dove", "sage", "sand", "sky"]),
        _ => None,
    }
}

/// `STYLE[style]` (undefined: null).
fn style_base(style: &str) -> J {
    let dr = if crate::typology::detail_enabled() { 0.055 } else { 0.0 };
    match style {
        "tract-storybook" => json!({
            "wall": "scanned-painted-plaster", "frame": "painted-white", "parapet": 0.6, "coping": "cast-stone-trim",
            "reveal": 0.16 + dr, "sill": { "height": 0.08, "projection": 0.05, "overhang": 0.06, "profile": "sloped" },
            "archedPicture": true, "archedPorch": true, "archedGarage": true, "gable": true, "pent": false,
            "entryHood": true, "pictureHood": true, "pictureMullions": 2, "smallTransoms": 1, "smallMullions": 0,
        }),
        "interwar" => json!({
            "wall": "scanned-painted-plaster", "frame": "painted-white", "parapet": 0.65, "coping": "cast-stone-trim",
            "reveal": 0.18 + dr, "sill": { "height": 0.08, "projection": 0.05, "overhang": 0.06, "profile": "sloped" },
            "archedPicture": true, "archedPorch": true, "archedGarage": true, "gable": false, "pent": true,
            "entryHood": true, "pictureHood": false, "pictureMullions": 2, "smallTransoms": 1, "smallMullions": 0,
        }),
        "tract-moderne" => json!({
            "wall": "painted-stucco", "frame": "painted-white", "parapet": 0.5, "coping": "cast-stone-trim",
            "reveal": 0.12 + dr, "sill": { "height": 0.05, "projection": 0.03, "overhang": 0.03, "profile": "flat" },
            "archedPicture": false, "archedPorch": false, "archedGarage": false, "gable": false, "pent": false,
            "moderneBay": true, "bands": true, "glassBlock": true, "pictureMullions": 2, "smallTransoms": 2, "smallMullions": 0,
        }),
        "tract-postwar" => json!({
            "wall": "scanned-painted-plaster", "frame": "anodized-aluminium", "parapet": 0.4, "coping": "anodized-aluminium",
            "reveal": 0.12 + dr, "sill": false,
            "archedPicture": false, "archedPorch": false, "archedGarage": false, "gable": false, "pent": false,
            "eyebrow": true, "veneer": true, "pictureMullions": 2, "smallTransoms": 0, "smallMullions": 1,
        }),
        "marina-mediterranean" => json!({
            "wall": "scanned-painted-plaster", "frame": "painted-white", "parapet": 0.7, "coping": "cast-stone-trim",
            "reveal": 0.2 + dr, "sill": { "height": 0.1, "projection": 0.06, "overhang": 0.08, "profile": "sloped" },
            "archedPicture": false, "archedTop": true, "archedPorch": true, "archedGarage": true, "gable": false, "pent": true,
            "entryHood": false, "eyebrows": true, "balconette": true, "pictureMullions": 2, "smallTransoms": 1, "smallMullions": 0,
        }),
        "richmond-row" => json!({
            "wall": "painted-stucco", "frame": "painted-white", "parapet": 0.6, "coping": "cast-stone-trim",
            "reveal": 0.12 + dr, "sill": false,
            "archedPicture": false, "archedPorch": false, "archedGarage": false, "gable": false, "pent": false,
            "band": true, "pictureMullions": 1, "smallTransoms": 1, "smallMullions": 0,
        }),
        _ => J::Null,
    }
}

// ---------------------------------------------------------------------------
// Evidence and style.
// ---------------------------------------------------------------------------

struct Evidence {
    year: Option<f64>,
    district: Option<String>,
    pitched: Option<bool>,
    peak: Option<f64>,
}

impl Evidence {
    fn to_json(&self) -> J {
        json!({ "year": self.year, "district": self.district, "pitched": self.pitched, "peak": self.peak })
    }
}

fn evidence_of(c: &Classified) -> Evidence {
    let civic = c.civic.as_ref();
    let civic_year = civic.and_then(|v| v.year_built).unwrap_or(f64::NAN);
    let placeholder = civic.and_then(|v| v.year_exact) == Some(false);
    let mut year = None;
    if civic_year.is_finite() && civic_year > 1800.0 && !placeholder {
        year = Some(civic_year);
    } else {
        let y = c.year_built;
        if y.is_finite() && y > 1800.0 && y != ROLL_YEAR_PLACEHOLDER {
            year = Some(y);
        }
    }
    let district = civic.and_then(|v| v.district.clone());
    let pitched = civic.and_then(|v| v.pitched_roof);
    let peak = civic.and_then(|v| v.roof_peak_m).filter(|p| p.is_finite() && *p > 0.0);
    Evidence { year, district, pitched, peak }
}

/// `stuccoRowFrontTreatment(style, roll)`.
pub fn stucco_row_front_treatment(style: &str, roll: f64) -> J {
    if crate::typology::detail_enabled() {
        if style == "tract-storybook" {
            return if roll < 0.55 {
                json!({ "gable": true, "pent": false })
            } else if roll < 0.85 {
                json!({ "gable": false, "pent": true })
            } else {
                json!({ "gable": false, "pent": false })
            };
        }
        if style == "interwar" {
            return if roll < 0.28 {
                json!({ "gable": true, "pent": false })
            } else {
                json!({ "pent": roll < 0.72 })
            };
        }
        if style == "marina-mediterranean" && roll < 0.28 {
            return json!({ "gable": true, "pent": true });
        }
    }
    if style == "tract-storybook" {
        return if roll < 0.4 {
            json!({ "gable": true, "pent": false })
        } else if roll < 0.75 {
            json!({ "gable": false, "pent": true })
        } else {
            json!({ "gable": false, "pent": false })
        };
    }
    if style == "interwar" {
        return json!({ "pent": roll < 0.6 });
    }
    json!({})
}

fn style_of(meta: &J) -> J {
    let treatment = if truthy(meta.at("treatment")) { meta.at("treatment") } else { None };
    spread(Some(&style_base(meta.s("style").unwrap_or(""))), treatment)
}

fn variant_of(c: &Classified) -> Option<&str> {
    (!c.variant.is_empty()).then_some(c.variant.as_str())
}

fn stucco_row_style(c: &Classified, ev: &Evidence, roll: f64) -> &'static str {
    let district = ev.district.as_deref();
    if variant_of(c) == Some("marina") || district == Some("Marina") {
        return "marina-mediterranean";
    }
    if district.map(|d| RICHMOND_DISTRICTS.contains(&d)).unwrap_or(false) {
        return "richmond-row";
    }
    if let Some(year) = ev.year {
        if year < 1939.0 {
            let d_truthy = district.map(|d| !d.is_empty()).unwrap_or(false);
            return if d_truthy && !TRACT_DISTRICTS.contains(&district.unwrap()) { "interwar" } else { "tract-storybook" };
        }
        if year < 1950.0 {
            return "tract-moderne";
        }
        return "tract-postwar";
    }
    if variant_of(c) == Some("tract") {
        return if roll < 0.45 { "tract-moderne" } else { "tract-postwar" };
    }
    if roll < 0.6 { "tract-storybook" } else { "interwar" }
}

fn pitched_roof_finishes(style: &str) -> &'static [(&'static str, f64)] {
    match style {
        "tract-storybook" | "interwar" => &[("composition-shingle", 4.0), ("cedar-shingle", 1.0), ("clay-barrel-tile", 4.0)],
        "richmond-row" => &[("composition-shingle", 5.0), ("cedar-shingle", 2.0), ("clay-barrel-tile", 1.0)],
        "marina-mediterranean" => &[("clay-barrel-tile", 3.0), ("composition-shingle", 1.0)],
        "tract-moderne" => &[("composition-shingle", 1.0), ("cedar-shingle", 1.0)],
        "tract-postwar" => &[("composition-shingle", 4.0), ("cedar-shingle", 1.0)],
        _ => &[("composition-shingle", 4.0), ("cedar-shingle", 1.0), ("clay-barrel-tile", 4.0)],
    }
}

fn pitched_roof_finish(style: &str, seed: u32) -> &'static str {
    let list = pitched_roof_finishes(style);
    let total = list.iter().fold(0.0, |t, (_, w)| t + w);
    let mut at = Rng::new(&format!("{seed}|pitched-roof")).next() * total;
    for (finish, w) in list {
        at -= w;
        if at < 0.0 {
            return finish;
        }
    }
    list[list.len() - 1].0
}

fn palette_for(style: &str, district: Option<&str>, roll_a: f64, roll_b: f64) -> u32 {
    let group = match district {
        Some("Marina") => "marina",
        Some(d) if RICHMOND_DISTRICTS.contains(&d) => "richmond",
        Some(d) if TRACT_DISTRICTS.contains(&d) => "tract",
        None => "tract",
        _ => "other",
    };
    let bias = style_palette_bias(style);
    let names = match bias {
        Some(b) if roll_a < 0.34 => b,
        _ => district_palette(group),
    };
    paint(names[((roll_b * names.len() as f64).floor() as usize) % names.len()])
}

// ---------------------------------------------------------------------------
// Massing.
// ---------------------------------------------------------------------------

fn storey_stack(height: f64, reserve: f64, garage: f64) -> Vec<f64> {
    let usable = (height - reserve).max(2.3);
    let mut garage = garage;
    if usable < garage + MIN_STOREY_M {
        if usable < GARAGE_STOREY_LOW_M + MIN_STOREY_M {
            return vec![usable];
        }
        garage = GARAGE_STOREY_LOW_M.max(usable - MIN_STOREY_M);
    }
    let mut upper_count = js_round((usable - garage) / UPPER_STOREY_M).max(1.0);
    while upper_count > 1.0 && (usable - garage) / upper_count < 2.55 {
        upper_count -= 1.0;
    }
    let upper = (usable - garage) / upper_count;
    let mut out = vec![garage];
    for _ in 0..upper_count as usize {
        out.push(upper);
    }
    out
}

/// (`--ground-level`) The storeys (garage first), the reserve over them and the drawn
/// height for a record `height` over `reserve`, the garage storey `garage`: as many
/// upper storeys as keep each one within `UPPER_BAND_M`; a remainder too small for
/// another storey into the parapet and roof zone (a flat roof) up to `ROOF_ZONE_CAP_M`,
/// then into a raised entry floor up to `RAISED_GARAGE_CAP_M`; the rest left off, so the
/// drawn front misses the record by less than half a storey instead of stretching one.
fn storey_stack_banded(height: f64, reserve: f64, garage: f64, flat: bool) -> (Vec<f64>, f64, f64) {
    let rest = height - reserve - garage;
    if rest < UPPER_BAND_M.0 {
        return (storey_stack(height, reserve, garage), reserve, height);
    }
    let n = (rest / UPPER_BAND_M.0).floor().max(1.0);
    let upper = (rest / n).min(UPPER_BAND_M.1);
    let mut left = rest - upper * n;
    let (mut reserve, mut garage) = (reserve, garage);
    if flat {
        let add = (ROOF_ZONE_CAP_M - reserve).max(0.0).min(left);
        reserve += add;
        left -= add;
    }
    let add = (RAISED_GARAGE_CAP_M - garage).max(0.0).min(left);
    garage += add;
    let mut out = vec![garage];
    out.extend(std::iter::repeat_n(upper, n as usize));
    (out, reserve, garage + upper * n + reserve)
}

fn front_bays(available: f64, garage: bool, centre_entry: bool, no_entry: bool) -> (Vec<&'static str>, Vec<f64>) {
    let mut kinds: Vec<&'static str> = vec![];
    let mut widths: Vec<f64> = vec![];
    let count_for = |rest: f64| if rest >= 1.3 { js_round(rest / WINDOW_BAY_M).max(1.0) as usize } else { 0 };
    let entry_bay_m = if open_bay_windows() { 1.82 } else { ENTRY_BAY_M };
    if no_entry {
        if garage && available >= GARAGE_DOOR_WIDTH + 0.4 {
            let rest = available - GARAGE_BAY_M;
            let count = count_for(rest);
            kinds.push("garage");
            widths.push(GARAGE_BAY_M + if count > 0 { 0.0 } else { rest.max(0.0) });
            for _ in 0..count {
                kinds.push("window");
                widths.push(rest / count as f64);
            }
        } else {
            kinds.push("window");
            widths.push(available);
        }
    } else if available < entry_bay_m + 0.2 {
        kinds.push("entry");
        widths.push(available);
    } else if !garage || available < entry_bay_m + GARAGE_BAY_M - 0.4 {
        kinds.push("entry");
        widths.push(entry_bay_m);
        let rest = available - entry_bay_m;
        let count = count_for(rest);
        for _ in 0..count {
            kinds.push("window");
            widths.push(rest / count as f64);
        }
        if count == 0 {
            widths[0] = available;
        }
    } else {
        let rest = available - entry_bay_m - GARAGE_BAY_M;
        let count = count_for(rest);
        let garage_w = GARAGE_BAY_M + if count > 0 { 0.0 } else { rest };
        if centre_entry && count > 0 {
            kinds.push("garage");
            widths.push(garage_w);
            kinds.push("entry");
            widths.push(entry_bay_m);
        } else {
            kinds.push("entry");
            widths.push(entry_bay_m);
            kinds.push("garage");
            widths.push(garage_w);
        }
        for _ in 0..count {
            kinds.push("window");
            widths.push(rest / count as f64);
        }
    }
    let total = widths.iter().fold(0.0, |a, b| a + b);
    let total = if total == 0.0 || total.is_nan() { 1.0 } else { total };
    (kinds, widths.iter().map(|w| (available * w) / total).collect())
}

/// The set-back entry run of a stepped front: (edge index, setback).
fn find_stepped_entry(frame: &Frame, front: Option<&Edge>) -> Option<(usize, f64)> {
    let front = front?;
    let front_z = frame.to_plan(front.start.x, front.start.z).z;
    let mut best: Option<(usize, f64)> = None;
    for edge in &frame.edges {
        if edge.role != "front-secondary" || edge.street_return {
            continue;
        }
        if edge.length < STEPPED_MIN || edge.length > STEPPED_MAX {
            continue;
        }
        let setback = front_z - frame.to_plan(edge.midpoint.x, edge.midpoint.z).z;
        if setback < STEPPED_SETBACK_MIN || setback > STEPPED_SETBACK_MAX {
            continue;
        }
        if best.map(|(i, _)| edge.length > frame.edges[i].length).unwrap_or(true) {
            best = Some((edge.index, setback));
        }
    }
    best
}

/// World point on an edge basis.
fn on_edge(basis: &Basis, s: f64, w: f64) -> P2 {
    P2::new(basis.origin[0] + basis.u[0] * s + basis.n[0] * w, basis.origin[1] + basis.u[1] * s + basis.n[1] * w)
}

/// `fitStairPorch`: { risers, riser, tread, depth, rise, width } or None.
fn fit_stair_porch(frame: &Frame, edge: Option<&Edge>, bay_s: [f64; 2], rise: f64) -> Option<J> {
    let risers = (rise / STAIR_MAX_RISER).ceil();
    let riser = rise / risers;
    let bay_width = bay_s[1] - bay_s[0];
    let (stair_max_w, pier_margin) = if open_bay_windows() { (1.46, 0.36) } else { (STAIR_MAX_WIDTH, 0.45) };
    let width = stair_max_w.min(bay_width - pier_margin);
    let edge = edge?;
    if !(width >= 0.9) {
        return None;
    }
    for (tread, landing) in [(STAIR_TREAD, STAIR_LANDING), (STAIR_MIN_TREAD, STAIR_MIN_LANDING)] {
        let depth = (risers - 1.0) * tread + landing;
        let mut ok = true;
        for s in [bay_s[0] + 0.05, (bay_s[0] + bay_s[1]) / 2.0, bay_s[1] - 0.05] {
            for w in [-depth - 0.2, -depth / 2.0] {
                let p = on_edge(&edge.basis, s, w);
                if !point_in_polygon(p.x, p.z, &frame.polygon) {
                    ok = false;
                }
            }
        }
        if ok {
            return Some(json!({ "risers": risers, "riser": riser, "tread": tread, "depth": depth, "rise": rise, "width": width }));
        }
    }
    None
}

/// (`--doelger-blueprint`) Choose authentic 1940s Outer Sunset row variant for 25-ft
/// 2-storey residential lots:
/// - `"doelger-tunnel"` (Option A): ALWAYS on `sf-building-ds91422` (1849 37th Ave), plus ~55%
///   of 1939+ Sunset row lots (lot-parity biased for natural block alternation).
/// - `"sunset-open-stair"` (Option B): ~45% of neighboring Sunset lots (1427 39th / 1850 23rd style).
fn doelger_facade_variant(c: &Classified, frame: &Frame, ev: &Evidence, style: &str) -> &'static str {
    if c.record_id == "sf-building-ds91422" {
        return "doelger-tunnel";
    }
    let mut r = Rng::new(&format!("{}|doelger-variant", c.seed));
    let roll = r.next();
    let parity = lot_parity(frame);
    let share = if ev.year.is_some_and(|y| y >= 1939.0) || style == "tract-moderne" {
        if parity == 0 { 0.68 } else { 0.42 }
    } else if parity == 0 {
        0.55
    } else {
        0.35
    };
    if roll < share { "doelger-tunnel" } else { "sunset-open-stair" }
}

/// (`--doelger-blueprint`) Fit the 15-riser Sunset entry stair:
/// - Option A (`"doelger-tunnel"`): flat `2.15 m` sheltered tile vestibule ahead of 15 sunlit
///   risers under the open-air lightwell rising to the top terrazzo landing (`w_leaf ≈ -6.65 m`).
/// - Option B (`"sunset-open-stair"`): wide `1.52 m` two-tone speckled terrazzo exterior steps
///   climbing straight from the sidewalk (`vestibule = 0.0`) into the segmental arched top alcove.
fn fit_doelger_stair(frame: &Frame, edge: Option<&Edge>, bay_s: [f64; 2], rise: f64, is_tunnel: bool) -> Option<J> {
    let edge = edge?;
    let bay_width = bay_s[1] - bay_s[0];
    let target_w = if is_tunnel { DOELGER_TUNNEL_PORTAL_W_M } else { DOELGER_OPEN_STAIR_W_M };
    let width = target_w.min(bay_width - 0.40);
    if !(width >= 0.95) {
        return None;
    }
    let risers = 15.0f64.max((rise / STAIR_MAX_RISER).ceil());
    let riser = rise / risers;
    let candidates: &[(f64, f64, f64, f64)] = if is_tunnel {
        // (vestibule, tread, landing, rear_margin)
        // Target depth = 5.75 m (`w_leaf = -5.75 m`) matching `sunset-doelger-master`'s
        // `entry_column()` (`y_leaf = 5.75 m`) so `sf-building-ds91422` (`wrear ≈ -13.9 m`)
        // achieves rear ratio `0.795 >= MIN_SQUEEZE (0.72)` and fits cleanly without fallback.
        &[
            (1.85, 0.250, 0.40, 2.50),
            (1.55, 0.245, 0.40, 1.80),
            (1.20, 0.240, 0.40, 0.80),
            (0.0, 0.240, 0.50, 0.20),
        ]
    } else {
        &[(0.0, 0.255, 0.85, 1.50), (0.0, 0.240, 0.65, 0.20)]
    };
    for &(vestibule, tread, landing, rear_margin) in candidates {
        let depth = vestibule + (risers - 1.0) * tread + landing;
        let mut ok = true;
        for s in [bay_s[0] + 0.08, (bay_s[0] + bay_s[1]) / 2.0, bay_s[1] - 0.08] {
            for w in [-depth - rear_margin, -depth - 0.2, -depth / 2.0] {
                let p = on_edge(&edge.basis, s, w);
                if !point_in_polygon(p.x, p.z, &frame.polygon) {
                    ok = false;
                }
            }
        }
        if ok {
            return Some(json!({
                "risers": risers,
                "riser": riser,
                "tread": tread,
                "depth": depth,
                "rise": rise,
                "width": width,
                "vestibule": vestibule,
                "doelgerVariant": if is_tunnel { "doelger-tunnel" } else { "sunset-open-stair" },
            }));
        }
    }
    None
}

fn curved_bay_share(style: &str) -> Option<f64> {
    match style {
        "tract-moderne" => Some(1.0),
        "tract-storybook" | "interwar" => Some(0.35),
        "richmond-row" => Some(0.25),
        "marina-mediterranean" => Some(0.2),
        "tract-postwar" => Some(0.0),
        _ => None,
    }
}
const GATE_SHARE: f64 = 0.55;
const GATE_BAR_PITCH_M: f64 = 0.12;
const GATE_BAR_M: f64 = 0.024;
const PORCH_ARCH_RISE_M: f64 = 0.55;
const BAY_HEADROOM_M: f64 = 2.35;

// ---------------------------------------------------------------------------
// Spec.
// ---------------------------------------------------------------------------

/// `stuccoRowSpec(classified, frame)`.
pub fn spec(c: &Classified, frame: &Frame) -> J {
    let mut random = Rng::new(&format!("{}|stucco-row", c.seed));
    let r_style = random.next();
    let r_paint_a = random.next();
    let r_paint_b = random.next();
    let r_flip = random.next();
    let r_centre = random.next();
    let r_garage = random.next();
    let r_garage_door = random.next();
    let r_door = random.next();
    let r_wall_alt = random.next();
    let r_front = random.next();
    let mut more = Rng::new(&format!("{}|stucco-row-front", c.seed));
    let m_curved = more.next();
    let m_gate = more.next();
    let evidence = evidence_of(c);
    let forced = style_override(c.seed);
    let style = forced.map(|f| f.0).unwrap_or_else(|| stucco_row_style(c, &evidence, r_style));
    let mut treatment = stucco_row_front_treatment(style, r_front);
    if variety() {
        vary_treatment(style, c.seed, &mut treatment);
    }
    let st = spread(Some(&style_base(style)), Some(&treatment));
    let retail = c.has_retail_ground;
    let mut height = if c.height == 0.0 || c.height.is_nan() { 6.5 } else { c.height };

    let pitched = forced.map(|f| f.1).unwrap_or(evidence.pitched == Some(true));
    let mut parapet_h = 0.15f64.max(st.num("parapet").min(height - ROOF_DECK_M - 2.3));
    let mut reserve = if pitched { 0.45 } else { parapet_h + ROOF_DECK_M };
    let mut garage_storey = GARAGE_STOREY_MIN + r_garage * (GARAGE_STOREY_MAX - GARAGE_STOREY_MIN);
    if storey_heights() && !retail {
        // the measured section, each house its own place in the measured ranges (own stream)
        let mut m = Rng::new(&format!("{}|stucco-row-storeys", c.seed));
        let (g, z) = (m.next(), m.next());
        garage_storey = MEASURED_GARAGE_STOREY_M.0 + g * (MEASURED_GARAGE_STOREY_M.1 - MEASURED_GARAGE_STOREY_M.0);
        if !pitched {
            reserve = MEASURED_ROOF_ZONE_M.0 + z * (MEASURED_ROOF_ZONE_M.1 - MEASURED_ROOF_ZONE_M.0);
            parapet_h = reserve - ROOF_DECK_M;
        }
        let upper_min = if open_bay_windows() { 2.98 } else { MEASURED_UPPER_STOREY_M };
        height = height.max(garage_storey + upper_min + reserve);
    } else if open_bay_windows() && !retail {
        height = height.max(garage_storey + 2.98 + reserve);
    }
    // (`--ground-level`) the height laid out in storeys of a real band
    let banded = ground_level_storeys() && !retail;
    let (mut storeys, mut reserve, mut parapet_h, mut height) = if banded {
        let (s, r, h) = storey_stack_banded(height, reserve, garage_storey, !pitched);
        (s, r, if pitched { parapet_h } else { r - ROOF_DECK_M }, h)
    } else {
        (storey_stack(height, reserve, garage_storey), reserve, parapet_h, height)
    };
    let living = storeys.len() as i64 - 1;

    let front = frame.edge_for_role("front");
    let max_len = frame.edges.iter().fold(0.0f64, |m, e| m.max(e.length));
    let front_length = match front.map(|e| e.length) {
        Some(l) if l != 0.0 && !l.is_nan() => l,
        _ => {
            if max_len != 0.0 {
                max_len
            } else {
                8.0
            }
        }
    };
    let stepped = if retail { None } else { find_stepped_entry(frame, front) };
    // (`--doelger-blueprint`) Authentic 1940s Outer Sunset / Henry Doelger 25-ft 2-storey
    // residential facade: replaces the legacy 3-column commercial grid with a 2-zone facade
    // (wide garage/living bay + entry bay), 2.78 m ground / 3.02 m upper storeys, stepped
    // parapet (6.75 m peak), and Option A (tunnel + 5-part barrel bay) / Option B (open
    // terrazzo stair + 3-part canted bay) neighborhood variety.
    let doelger_variant: Option<&'static str> = if crate::house_plans::doelger_active()
        && !retail
        && living == 1
        && stepped.is_none()
        && (5.2..=9.5).contains(&front_length)
    {
        Some(doelger_facade_variant(c, frame, &evidence, style))
    } else {
        None
    };
    let doelger_row = doelger_variant.is_some();
    let is_doelger_tunnel = doelger_variant == Some("doelger-tunnel");
    let is_doelger_open_stair = doelger_variant == Some("sunset-open-stair");

    let mut pitched = pitched;
    if doelger_row {
        storeys = vec![DOELGER_GROUND_STOREY_M, DOELGER_UPPER_STOREY_M];
        if is_doelger_tunnel {
            pitched = false;
            parapet_h = DOELGER_PARAPET_SHOULDER_M;
            reserve = parapet_h + ROOF_DECK_M;
            height = DOELGER_GROUND_STOREY_M + DOELGER_UPPER_STOREY_M + reserve;
        } else {
            // Option B: flat roof w/ clay-tile false mansard or stepped parapet (keep pitched if surveyed)
            if !pitched {
                parapet_h = 0.62;
                reserve = parapet_h + ROOF_DECK_M;
                height = DOELGER_GROUND_STOREY_M + DOELGER_UPPER_STOREY_M + reserve;
            } else {
                reserve = 0.45;
                height = DOELGER_GROUND_STOREY_M + DOELGER_UPPER_STOREY_M + reserve;
            }
        }
        if !treatment.is_object() {
            treatment = json!({});
        }
        // Clear legacy commercial/box balcony/grid ornaments on Doelger Sunset rows
        for k in [
            "moderneBay", "eyebrow", "eyebrows", "bands", "band", "glassBlock", "veneer",
            "entryHood", "pictureHood", "balconette", "archedGarage", "archedPicture",
            "archedTop", "gable",
        ] {
            set(&mut treatment, k, json!(false));
        }
        // Option A enables `archedPorch` even on `tract-moderne`; Option B carves its segmental arch at L1 alcove
        set(&mut treatment, "archedPorch", json!(is_doelger_tunnel));
        let opt_b_pent = is_doelger_open_stair && !pitched && Rng::new(&format!("{}|doelger-crest", c.seed)).next() < 0.55;
        set(&mut treatment, "pent", json!(opt_b_pent));
        set(&mut treatment, "frame", json!("painted-white"));
        set(&mut treatment, "wall", json!("scanned-painted-plaster"));
        set(&mut treatment, "coping", json!("cast-stone-trim"));
    }
    let st = if doelger_row { spread(Some(&style_base(style)), Some(&treatment)) } else { st };
    let excess = evidence.peak.map(|p| p - height);

    let wall = if doelger_row {
        "scanned-painted-plaster".to_string()
    } else if style == "tract-storybook" && r_wall_alt < 0.3 {
        "painted-stucco".to_string()
    } else {
        st.s("wall").unwrap_or("").to_string()
    };
    let end_pier = if doelger_row { DOELGER_END_PIER_M } else { FRONT_END_PIER_M };
    let available = 0.5f64.max(front_length - 2.0 * end_pier);
    let want_garage = !retail && living >= 1;
    let centre_entry =
        !doelger_row && stepped.is_none() && (if style == "marina-mediterranean" { r_centre < 0.45 } else { r_centre < 0.2 }) && available >= 8.2;
    let (lk, lw) = if doelger_row {
        let entry_w = if is_doelger_tunnel { 2.06f64.min(available * 0.36) } else { 1.94f64.min(available * 0.34) };
        (vec!["entry", "garage"], vec![entry_w, available - entry_w])
    } else {
        front_bays(available, want_garage, centre_entry, stepped.is_some())
    };
    let notch = frame.row_house.as_ref().map(|r| r.notch.clone()).filter(|n| truthy(Some(n)));
    let notch_mid = notch.as_ref().map(|n| (n.num("s0") + n.num("s1")) / 2.0);
    let flip = !centre_entry
        && match notch_mid {
            Some(m) if lk[0] == "entry" => m > front_length / 2.0,
            _ => r_flip < 0.5,
        };
    let kinds: Vec<&str> = if flip { lk.iter().rev().copied().collect() } else { lk.clone() };
    let widths: Vec<f64> = if flip { lw.iter().rev().copied().collect() } else { lw.clone() };
    let entry_bay = kinds.iter().position(|k| *k == "entry").map(|i| i as i64).unwrap_or(-1);
    let garage_bay = kinds.iter().position(|k| *k == "garage").map(|i| i as i64).unwrap_or(-1);
    let mut picture_bay = garage_bay;
    if picture_bay < 0 {
        let mut best: i64 = -1;
        for (i, k) in kinds.iter().enumerate() {
            if *k == "window" && (best < 0 || widths[i] > widths[best as usize]) {
                best = i as i64;
            }
        }
        picture_bay = best;
    }

    let measured: Vec<J> = if !retail && living >= 1 && !doelger_row {
        frame.row_house.as_ref().and_then(|r| r.bays.as_array().cloned()).unwrap_or_default()
    } else {
        vec![]
    };
    let canted_bays: Vec<J> = measured
        .iter()
        .enumerate()
        .map(|(i, b)| {
            let (s0, s1, depth) = (b.num("s0"), b.num("s1"), b.num("depth"));
            let b0 = (s0 - depth).max(if i > 0 { (measured[i - 1].num("s1") + s0) / 2.0 } else { 0.05 });
            let b1 = (s1 + depth).min(if i + 1 < measured.len() { (s1 + measured[i + 1].num("s0")) / 2.0 } else { front_length - 0.05 });
            let mut o = b.clone();
            set(&mut o, "b0", jn(b0));
            set(&mut o, "b1", jn(b1));
            o
        })
        .collect();
    let bay_starts: Vec<f64> = (0..widths.len()).map(|i| end_pier + widths[..i].iter().fold(0.0, |a, b| a + b)).collect();
    let under_bay = |i: usize| {
        canted_bays
            .iter()
            .any(|cb| (bay_starts[i] + widths[i]).min(cb.num("b1")) - bay_starts[i].max(cb.num("b0")) > 0.5 * widths[i])
    };

    let ground_storefront = retail;
    let glass_block = st.truthy("glassBlock");
    let make_bay = |kind: &str, width: f64, is_picture: bool, covered: bool| -> J {
        let mut per = Map::new();
        let g = if kind == "entry" {
            json!("entrance")
        } else if kind == "garage" {
            json!("roller")
        } else if ground_storefront {
            json!("storefront")
        } else if width >= 1.4 {
            json!({ "window": "punched", "openingWidth": 1.2f64.min(width - 0.8), "sillHeight": 1.0, "head": 2.1, "mullions": 0, "transoms": 0 })
        } else {
            json!("blind")
        };
        per.insert("0".into(), g);
        for s in 1..storeys.len() {
            if doelger_row && s == 1 {
                let v = if is_picture {
                    // Wide walk-in bay portal behind the projecting 5-part curved barrel bay
                    // (Option A) or 3-part canted bay (Option B): knee-high 0.55 m sill -> 2.35 m head.
                    let max_open = if is_doelger_tunnel { DOELGER_BARREL_BAY_W_M - 0.10 } else { DOELGER_CANTED_BAY_W_M - 0.10 };
                    json!({
                        "window": "punched",
                        "openingWidth": max_open.min(width - 0.50).max(1.80),
                        "sillHeight": DOELGER_BAY_SILL_M,
                        "head": DOELGER_BAY_HEAD_M,
                        "mullions": 0,
                        "transoms": 0,
                    })
                } else if kind == "entry" {
                    if is_doelger_tunnel {
                        // Secondary Living Room street window over the arched tunnel vestibule
                        // (x = 6.15..7.45 -> 1.30 m wide, matching 0.55..2.35 m bay datum + Juliette grille).
                        json!({
                            "window": "punched",
                            "openingWidth": 1.30f64.min((width - 0.62).max(0.85)),
                            "sillHeight": DOELGER_BAY_SILL_M,
                            "head": DOELGER_BAY_HEAD_M,
                            "mullions": 0,
                            "transoms": 0,
                        })
                    } else {
                        // Option B: open-front stairs & segmental arched top alcove carved in detail().
                        json!("blind")
                    }
                } else {
                    json!("blind")
                };
                per.insert(s.to_string(), v);
                continue;
            }
            // (`--ground-level`) the head under the storey's top by a header, uncapped;
            // (`open_bay_windows`, enterable Sunset houses) real 1940s SF Sunset 9'0" living-floor
            // windows run from knee-height sill (~0.52 m) up to ~2.44 m head (well above a 1.75 m person).
            let head = if open_bay_windows() && s == 1 {
                (storeys[s] - 0.34).min(2.46)
            } else if banded {
                storeys[s] - HEADER_M
            } else {
                (storeys[s] - 0.32).min(2.3)
            };
            let ornate = s <= ORNAMENT_STOREYS;
            let v = if covered || (is_picture && st.truthy("moderneBay") && s == 1) {
                if open_bay_windows() {
                    // Cut a real window portal behind projecting bays so two-way glazing lets
                    // daylight pour in and lets viewers see straight out/in through the bay window.
                    let full = full_bay_openings();
                    let mut portal = json!({
                        "window": "punched",
                        "openingWidth": (width - 0.38).max(0.95),
                        // (full) the sill and the head of the glass before it (`add_canted_bay`,
                        // `add_curved_bay`; the moderne bay's head 0.36)
                        "sillHeight": if s == 1 { 0.52 } else if full { 0.75 } else { 0.78 },
                        "head": if full { storeys[s] - if covered { 0.34 } else { 0.36 } } else { head },
                        "mullions": 0,
                        "transoms": 0,
                    });
                    if full {
                        set(&mut portal, "behindBay", json!(true)); // typology.rs `vary_window`
                    }
                    portal
                } else {
                    json!("blind")
                }
            } else if is_picture {
                json!({
                    "window": "punched",
                    "openingWidth": PICTURE_MAX_M.min(width - 0.7),
                    "sillHeight": if style == "marina-mediterranean" && s == 1 { 0.35 } else if open_bay_windows() && s == 1 { 0.52 } else { 0.75 },
                    "head": head,
                    "mullions": if ornate { st.at("pictureMullions").cloned().unwrap_or(J::Null) } else { json!(1) },
                    "transoms": if style == "richmond-row" { 1 } else { 0 },
                })
            } else if kind == "entry" {
                json!({
                    "window": "punched", "openingWidth": 0.85f64.min(width - 0.8), "sillHeight": 1.0, "head": head,
                    "mullions": if glass_block { 1 } else { 0 },
                    "transoms": if glass_block { json!(3) } else { st.at("smallTransoms").cloned().unwrap_or(J::Null) },
                })
            } else {
                json!({
                    "window": "punched", "openingWidth": 1.4f64.min(width - 0.8), "sillHeight": if open_bay_windows() && s == 1 { 0.56 } else { 0.9 }, "head": head,
                    "mullions": st.at("smallMullions").cloned().unwrap_or(J::Null),
                    "transoms": if s == 1 { st.at("smallTransoms").cloned().unwrap_or(J::Null) } else { json!(0) },
                })
            };
            per.insert(s.to_string(), v);
        }
        let mut bay = json!({ "width": width, "storeys": J::Object(per) });
        if kind == "entry" && glass_block && !doelger_row {
            set(&mut bay, "glassSlot", json!("glassBlock"));
        }
        bay
    };
    let bays: Vec<J> = kinds.iter().enumerate().map(|(i, k)| make_bay(k, widths[i], i as i64 == picture_bay, under_bay(i))).collect();

    let risers = if storeys[0] >= 2.6 { 2 } else { 1 };
    let mut stair: Option<J> = None;
    if stepped.is_none() && !retail && entry_bay >= 0 && garage_bay >= 0 && living >= 1 && storeys[0] >= GARAGE_STOREY_LOW_M {
        let eb = entry_bay as usize;
        let start = end_pier + widths[..eb].iter().fold(0.0, |a, b| a + b);
        stair = if doelger_row {
            fit_doelger_stair(frame, front, [start, start + widths[eb]], storeys[0], is_doelger_tunnel)
                .or_else(|| fit_stair_porch(frame, front, [start, start + widths[eb]], storeys[0]))
        } else {
            fit_stair_porch(frame, front, [start, start + widths[eb]], storeys[0])
        };
    }
    let head_inset = if is_doelger_tunnel {
        (storeys[0] - DOELGER_TUNNEL_PORTAL_H_M).max(0.05)
    } else if open_bay_windows() {
        0.05
    } else {
        0.12
    };
    let porch_head = if stair.is_some() { storeys[0] - head_inset } else { (storeys[0] - 0.12).min(risers as f64 * RISER_M + stoop_door_clear()) };
    let roller_spec = if doelger_row {
        let gw = DOELGER_GARAGE_WIDTH_M.min((widths[garage_bay as usize] - 0.50).max(2.0));
        json!({ "width": gw, "height": DOELGER_GARAGE_HEIGHT_M, "inset": DOELGER_GARAGE_RECESS_M, "hood": 0, "slat": 0.54 })
    } else {
        json!({ "width": GARAGE_DOOR_WIDTH, "height": GARAGE_DOOR_HEIGHT, "inset": 0.1, "hood": 0, "slat": 0.52 })
    };
    let front_elevation = json!({
        "bays": bays,
        "endPier": end_pier,
        "window": "punched",
        "reveal": st.at("reveal").cloned().unwrap_or(J::Null),
        "pierMin": if doelger_row { 0.45 } else { 0.6 },
        "sill": st.at("sill").cloned().unwrap_or(J::Null),
        "windowSpec": { "frameWidth": 0.065, "frameDepth": 0.08, "sillHeight": 0.9, "headClear": 0.35 },
        "entranceSpec": {
            "width": stair.as_ref().map(|s| s.num("width")).unwrap_or(1.1),
            "height": porch_head,
            "recess": stair.as_ref().map(|s| s.num("depth")).unwrap_or(PORCH_RECESS_M),
            "transom": 0,
            "leaf": if doelger_row { "single-solid" } else if style == "tract-postwar" || retail { "single-glass" } else { "single-solid" },
            "frameWidth": ENTRY_FRAME_M,
        },
        "rollerSpec": roller_spec,
        "storefrontSpec": {
            "stallRiser": 0.45, "headClear": 0.1f64.max(storeys[0] - porch_head), "pier": 0.15,
            "mullionSpacing": 1.8, "transom": 0, "frameWidth": 0.08, "frameDepth": 0.1,
        },
        "parapet": !(pitched || st.truthy("pent")),
        "cornice": false,
    });

    let blind = json!({ "window": "blind", "parapet": false });
    let mut by_edge = Map::new();
    let mut entry_edge = front.map(|f| f.index).unwrap_or(0);
    let mut entry_bay_index = entry_bay;
    let mut stoop_outside = 0.0;
    let mut porch_recess = stair.as_ref().map(|s| s.num("depth")).unwrap_or(PORCH_RECESS_M);
    if let Some((si, setback)) = stepped {
        let sedge = &frame.edges[si];
        let front = front.unwrap();
        let run = sedge.length - 0.4;
        let entry_kinds: Vec<&str> = if run >= ENTRY_BAY_M + 1.6 { vec!["entry", "window"] } else { vec!["entry"] };
        let entry_widths: Vec<f64> = if entry_kinds.len() > 1 { vec![ENTRY_BAY_M, run - ENTRY_BAY_M] } else { vec![run] };
        let front_at_end = sedge.next_index == front.index || frame.edges.get(sedge.next_index).map(|e| e.next_index == front.index).unwrap_or(false);
        let order_k: Vec<&str> = if front_at_end { entry_kinds.iter().rev().copied().collect() } else { entry_kinds.clone() };
        let order_w: Vec<f64> = if front_at_end { entry_widths.iter().rev().copied().collect() } else { entry_widths.clone() };
        entry_edge = sedge.index;
        entry_bay_index = order_k.iter().position(|k| *k == "entry").map(|i| i as i64).unwrap_or(-1);
        porch_recess = STEPPED_PORCH_RECESS_M;
        stoop_outside = 0.3f64.max((setback - 0.15).min(0.9));
        let mut e = front_elevation.clone();
        set(&mut e, "bays", J::Array(order_k.iter().enumerate().map(|(i, k)| make_bay(k, order_w[i], false, false)).collect()));
        set(&mut e, "endPier", json!(0.2));
        let mut es = front_elevation["entranceSpec"].clone();
        set(&mut es, "recess", jn(porch_recess));
        set(&mut e, "entranceSpec", es);
        by_edge.insert(entry_edge.to_string(), e);
    }
    let mut jogs: Vec<usize> = vec![];
    for index in [front.map(|f| f.index), stepped.map(|s| s.0)] {
        let Some(edge) = index.and_then(|i| frame.edges.get(i)) else { continue };
        for j in [edge.prev_index, edge.next_index] {
            if frame.edges.get(j).map(|e| e.length < 5.0).unwrap_or(false) && !jogs.contains(&j) {
                jogs.push(j);
            }
        }
    }
    for j in jogs {
        let edge = &frame.edges[j];
        if edge.role == "front" || by_edge.contains_key(&j.to_string()) || edge.role == "front-secondary" {
            continue;
        }
        by_edge.insert(j.to_string(), json!({ "window": "blind", "parapet": !pitched }));
    }
    for edge in &frame.edges {
        if edge.role != "front-secondary" || by_edge.contains_key(&edge.index.to_string()) {
            continue;
        }
        if edge.length < CORNER_RETURN_MIN_M {
            by_edge.insert(edge.index.to_string(), json!({ "window": "blind", "parapet": !pitched && edge.length >= 1.5 }));
            continue;
        }
        by_edge.insert(
            edge.index.to_string(),
            json!({
                "window": "punched", "ground": "blind", "bayWidth": RETURN_BAY_M, "endPier": 0.8,
                "reveal": st.at("reveal").cloned().unwrap_or(J::Null), "sill": false,
                "parapet": !pitched, "cornice": false,
                "windowSpec": { "width": 1.35, "sillHeight": 0.9, "headClear": 0.4, "frameWidth": 0.065, "frameDepth": 0.08, "mullions": 0, "transoms": 0 },
            }),
        );
    }

    let back_edge = frame.edge_for_role("back");
    let back_elevation = if doelger_row {
        if let (Some(front_e), Some(back_e)) = (front, back_edge) {
            if back_e.length >= 3.2 && storeys.len() >= 2 {
                // Align lower-storey `garden_family` (wide French-door/garden window) with the
                // garage/living side and `garden_mudroom` with the entry side; upper storey gets
                // 2 symmetric wide rear bedroom bay windows (`w07`, `w08`: sill 0.65 m, head 2.25 m).
                let g_idx = garage_bay.max(0) as usize;
                let garage_s = bay_starts.get(g_idx).copied().unwrap_or(0.0) + widths.get(g_idx).copied().unwrap_or(0.0) * 0.5;
                let s_start = (back_e.start.x - front_e.basis.origin[0]) * front_e.basis.u[0]
                    + (back_e.start.z - front_e.basis.origin[1]) * front_e.basis.u[1];
                let s_end = (back_e.end.x - front_e.basis.origin[0]) * front_e.basis.u[0]
                    + (back_e.end.z - front_e.basis.origin[1]) * front_e.basis.u[1];
                let bay0_is_family = (s_start - garage_s).abs() <= (s_end - garage_s).abs();
                let rear_end_pier = 0.30;
                let rear_avail = (back_e.length - 2.0 * rear_end_pier).max(2.0);
                let bay_w = rear_avail * 0.5;
                let mut rear_bays = Vec::with_capacity(2);
                for bi in 0..2 {
                    let is_family = (bi == 0) == bay0_is_family;
                    let g0 = if is_family {
                        json!({
                            "window": "punched",
                            "openingWidth": 2.20f64.min((bay_w - 0.50).max(1.0)),
                            "sillHeight": 0.15,
                            "head": 2.15,
                            "mullions": 1,
                            "transoms": 0,
                        })
                    } else {
                        json!({
                            "window": "punched",
                            "openingWidth": 1.10f64.min((bay_w - 0.50).max(0.75)),
                            "sillHeight": 1.00,
                            "head": 2.10,
                            "mullions": 0,
                            "transoms": 0,
                        })
                    };
                    let g1 = json!({
                        "window": "punched",
                        "openingWidth": 2.40f64.min((bay_w - 0.50).max(1.10)),
                        "sillHeight": 0.65,
                        "head": 2.25,
                        "mullions": 1,
                        "transoms": 0,
                    });
                    let mut per = Map::new();
                    per.insert("0".into(), g0);
                    per.insert("1".into(), g1);
                    rear_bays.push(json!({ "width": bay_w, "storeys": J::Object(per) }));
                }
                for edge in &frame.edges {
                    if edge.role == "back" && edge.length < 3.2 && !by_edge.contains_key(&edge.index.to_string()) {
                        by_edge.insert(edge.index.to_string(), blind.clone());
                    }
                }
                json!({
                    "bays": rear_bays,
                    "endPier": rear_end_pier,
                    "window": "punched",
                    "reveal": st.at("reveal").cloned().unwrap_or(J::Null),
                    "pierMin": 0.40,
                    "sill": st.at("sill").cloned().unwrap_or(J::Null),
                    "windowSpec": { "frameWidth": 0.065, "frameDepth": 0.08, "sillHeight": 0.65, "headClear": 0.45 },
                    "parapet": !pitched,
                    "cornice": false,
                })
            } else {
                blind.clone()
            }
        } else {
            blind.clone()
        }
    } else {
        blind.clone()
    };

    let pitched_rise = if pitched { 2.4f64.min(0.9f64.max(excess.map(|e| e + reserve * 0.5).unwrap_or(1.4))) } else { 0.0 };
    let gable_extra = if st.truthy("gable") && !pitched { excess.map(|e| 1.3f64.min(e)).unwrap_or(0.8) } else { 0.0 };

    let treatment_out = if canted_bays.is_empty() {
        treatment.clone()
    } else {
        let mut t = treatment.clone();
        set(&mut t, "moderneBay", json!(false));
        t
    };
    let curved = m_curved < curved_share(style, if variety() { lot_parity(frame) } else { 0 });
    let mut out = json!({
        "id": format!("sf-archetype-{}", c.seed),
        "seed": c.seed,
        "height": height,
        "storeys": storeys.iter().map(|h| json!({ "height": h })).collect::<Vec<_>>(),
        "wallThickness": WALL_THICKNESS_M,
        "parapet": { "height": if pitched { reserve } else { parapet_h }, "thickness": 0.22 },
        "coping": if pitched { json!(false) } else { json!({ "height": 0.06, "overhang": 0.04, "profile": "flat" }) },
        "roof": { "slab": 0.25, "sideFaces": false },
        "materials": {
            "wall": wall, "parapet": wall, "spandrel": wall, "recess": wall, "bulkhead": wall,
            "base": "concrete-precast", "trim": "cast-stone-trim",
            "coping": st.at("coping").cloned().unwrap_or(J::Null),
            "glass": "glass-clear", "doorGlass": "glass-door",
            "frame": st.at("frame").cloned().unwrap_or(J::Null),
            "storefront": "anodized-aluminium",
            "door": if is_doelger_open_stair { "wood-siding@842b24" } else if is_doelger_tunnel { "wood-siding@5c3c28" } else if r_door < 0.6 { "wood-siding" } else { "painted-steel" },
            // smooth paint: `garage_door_detail` models the panels (the sectional finish is a ribbed shutter's scan)
            "roller": if doelger_row { "painted-steel-light@e8e5de" } else if r_garage_door < 0.55 { "sectional-garage-door" } else { "wood-siding" },
            "metal": "painted-steel", "canopy": "concrete-precast", "tile": "clay-barrel-tile", "glassBlock": "glass-sky",
            "iron": if doelger_row { "painted-steel@2a2e34" } else { "painted-steel" },
            "brass": "anodized-aluminium@c8a558",
            "lanternLens": "lamp-lens",
            "vestibuleTile": "terracotta@9b5a42",
            "terrazzo": "cast-stone-trim@e2dacb",
            "veneer": "brick-buff", "roof": "asphalt-roof",
            "pitchedRoof": pitched_roof_finish(style, c.seed),
            "plant": "painted-steel",
        },
        "elevations": {
            "front": front_elevation,
            "left": blind, "right": blind, "back": back_elevation, "front-secondary": blind, "default": blind,
            "byEdge": J::Object(by_edge),
        },
        "archetype": {
            "kind": "stucco-row",
            "version": STUCCO_ROW_VERSION,
            "lotLineBay": LOT_LINE_BAY_M,
            "curvedBays": curved,
            "gate": if doelger_row { is_doelger_tunnel } else { st.truthy("archedPorch") && !retail && m_gate < GATE_SHARE },
            "style": style,
            "treatment": treatment_out,
            "stair": stair,
            "cantedBays": canted_bays,
            "variant": variant_of(c),
            "evidence": evidence.to_json(),
            "retail": retail,
            "wall": wall,
            "paint": palette_for(style, evidence.district.as_deref(), r_paint_a, r_paint_b),
            "kinds": kinds,
            "entryEdge": entry_edge,
            "entryBay": entry_bay_index,
            "porchRecess": porch_recess,
            "stoopOutside": stoop_outside,
            "garageBay": garage_bay,
            "pictureBay": picture_bay,
            "living": living,
            "risers": risers,
            "pitched": pitched,
            "pitchedRise": pitched_rise,
            "gableExtra": gable_extra,
        },
    });
    if let Some(dv) = doelger_variant {
        set(obj_mut(&mut out, "archetype"), "doelgerVariant", json!(dv));
        set(obj_mut(&mut out, "archetype"), "isHero", json!(c.record_id == "sf-building-ds91422"));
        set(obj_mut(&mut out, "materials"), "interiorPlaster", json!("scanned-painted-plaster@f4ebd6"));
    }
    // (frontage design v2, 3.6) with a frontage fit, the detail pass reads the
    // fit by the record's key: the entry's sill and whether the frontage draws
    // the stoop. Without one the spec is as before.
    if crate::frontage_fit::current(&c.record_id).is_some() {
        set(obj_mut(&mut out, "archetype"), "frontageKey", json!(c.record_id));
    }
    out
}

// ---------------------------------------------------------------------------
// Detail pass.
// ---------------------------------------------------------------------------

fn plate_args(kind: &str, slot: &str, edge: Option<usize>, points: Vec<[f64; 2]>, w0: f64, w1: f64, meta: Option<J>) -> PartArgs {
    PartArgs { kind: kind.into(), slot: slot.into(), edge, profile: points, w0, w1, meta, ..Default::default() }
}

fn prism_args(kind: &str, slot: &str, points: Vec<P2>, y0: f64, y1: f64, meta: J, cast: Option<bool>) -> PartArgs {
    PartArgs { kind: kind.into(), slot: slot.into(), points, y0, y1, meta: Some(meta), cast_shadow: cast, ..Default::default() }
}

/// `archInfill(plan, edge, { s0, s1, yTop, rise, w0, w1, meta, segments })`.
#[allow(clippy::too_many_arguments)]
pub fn arch_infill(plan: &mut Plan, edge: &Edge, s0: f64, s1: f64, y_top: f64, rise: f64, w0: f64, w1: f64, meta: J, segments: usize) -> Option<usize> {
    let half = (s1 - s0) / 2.0;
    if !(half > 0.2) {
        return None;
    }
    let h = 0.12f64.max(rise.min(half));
    let apex = y_top - 0.03;
    let r = (half * half + h * h) / (2.0 * h);
    let cy = apex - r;
    let spring = apex - h;
    let theta0 = (1f64.min(half / r)).acos();
    let mut points = vec![[s0, spring], [s0, y_top], [s1, y_top], [s1, spring]];
    let arc = arc_points((s0 + s1) / 2.0, cy, r, theta0, PI - theta0, segments);
    for p in arc.iter().take(arc.len() - 1).skip(1) {
        points.push(*p);
    }
    plan.add_plate(&edge.basis, plate_args("arch-infill", "wall", Some(edge.index), points, w0, w1, Some(meta)))
}

/// A shallow window bay with rounded front corners, as a world polygon.
fn rounded_bay(basis: &Basis, s0: f64, s1: f64, depth: f64, radius: f64, segments: usize) -> Vec<P2> {
    let mut pts = vec![on_edge(basis, s0, -0.02), on_edge(basis, s0, depth - radius)];
    for i in 1..segments {
        let a = PI - (PI / 2.0) * (i as f64 / segments as f64);
        pts.push(on_edge(basis, s0 + radius + radius * a.cos(), depth - radius + radius * a.sin()));
    }
    pts.push(on_edge(basis, s0 + radius, depth));
    pts.push(on_edge(basis, s1 - radius, depth));
    for i in 1..segments {
        let a = PI / 2.0 - (PI / 2.0) * (i as f64 / segments as f64);
        pts.push(on_edge(basis, s1 - radius + radius * a.cos(), depth - radius + radius * a.sin()));
    }
    pts.push(on_edge(basis, s1, depth - radius));
    pts.push(on_edge(basis, s1, -0.02));
    pts
}

fn key_num(v: f64) -> String {
    crate::rng::js_num(v + 0.0)
}

/// `mergeWallBands(plan)`.
fn merge_wall_bands(plan: &mut Plan) {
    let mut keys: Vec<String> = vec![];
    let mut groups: Vec<Vec<Part>> = vec![];
    let mut keep: Vec<Part> = vec![];
    for part in std::mem::take(&mut plan.parts) {
        if part.kind != "wall" || !part.is_box() || part.edge.is_none() {
            keep.push(part);
            continue;
        }
        let key = format!(
            "{}|{}|{}|{}|{}|{}",
            part.edge.unwrap(),
            part.slot,
            to_fixed(part.s0 + 0.0, 4),
            to_fixed(part.s1 + 0.0, 4),
            key_num(part.w0),
            key_num(part.w1)
        );
        match keys.iter().position(|k| *k == key) {
            Some(i) => groups[i].push(part),
            None => {
                keys.push(key);
                groups.push(vec![part]);
            }
        }
    }
    plan.parts = keep;
    for mut group in groups {
        group.sort_by(|a, b| a.y0.partial_cmp(&b.y0).unwrap_or(std::cmp::Ordering::Equal));
        // (first, y0, y1, count)
        let mut run: Option<(Part, f64, f64, usize)> = None;
        let flush = |plan: &mut Plan, run: Option<(Part, f64, f64, usize)>| {
            let Some((first, y0, y1, n)) = run else { return };
            if n == 1 {
                plan.parts.push(first);
                return;
            }
            plan.add_box(&first.basis, PartArgs::new("wall", &first.slot, first.s0, first.s1, y0, y1, first.w0, first.w1).edge_opt(first.edge));
        };
        for part in group {
            if let Some(r) = run.as_mut() {
                if part.y0 <= r.2 + 1e-3 {
                    r.2 = r.2.max(part.y1);
                    r.3 += 1;
                    continue;
                }
            }
            flush(plan, run.take());
            let (y0, y1) = (part.y0, part.y1);
            run = Some((part, y0, y1, 1));
        }
        flush(plan, run.take());
    }
}

/// Triangles one part draws (box 12; profile, plate and prism 4N-4; capless prism 2N-4).
pub fn close_part_triangles(part: &Part) -> f64 {
    match &part.shape {
        Shape::Box => 12.0,
        Shape::Prism(p) => {
            let n = p.len() as f64;
            if !part.side_faces { 2.0 * (n - 2.0) } else { 4.0 * n - 4.0 }
        }
        Shape::Plate(p) | Shape::Profile(p) => (4.0 * p.len() as f64 - 4.0).max(4.0),
    }
}

/// `stuccoRowPartTriangles`.
pub fn stucco_row_part_triangles(part: &Part) -> f64 {
    match &part.shape {
        Shape::Box => 12.0,
        Shape::Prism(p) => {
            let n = p.len() as f64;
            if !part.side_faces { 2.0 * (n - 2.0) } else { (4.0 * n - 4.0).max(4.0) }
        }
        Shape::Plate(p) | Shape::Profile(p) => (4.0 * p.len() as f64 - 4.0).max(4.0),
    }
}

fn total_triangles(plan: &Plan, f: fn(&Part) -> f64) -> f64 {
    plan.parts.iter().fold(0.0, |s, p| s + f(p))
}

/// `fitBudget(plan, frontIndex, budget)`.
fn fit_budget(plan: &mut Plan, front_index: usize, budget: f64) -> Vec<String> {
    let mut current = total_triangles(plan, stucco_row_part_triangles);
    let mut taken = vec![];
    if current <= budget {
        return taken;
    }
    let base_y = plan.base_y;
    let storey2 = plan.storeys.get(2).map(|s| s.y0).unwrap_or(f64::INFINITY);
    let on_front = |p: &Part| p.edge == Some(front_index);
    let bars = |p: &Part| p.kind == "transom" || p.kind == "mullion";
    let storey = |p: &Part| p.storey.unwrap_or(0);
    type Drop<'a> = Box<dyn Fn(&Part) -> bool + 'a>;
    let steps: Vec<(&str, Drop)> = vec![
        ("secondary-bars", Box::new(|p| bars(p) && !on_front(p))),
        ("secondary-sills", Box::new(|p| p.kind == "sill" && !on_front(p))),
        ("upper-bars", Box::new(|p| bars(p) && on_front(p) && storey(p) >= 2)),
        ("upper-eyebrows", Box::new(|p| p.kind == "eyebrow" && p.meta.s("part") == Some("window-eyebrow") && p.y0 > base_y + storey2)),
        ("balconette-bars", Box::new(|p| p.kind == "slat")),
        ("front-sills", Box::new(|p| p.kind == "sill" && on_front(p))),
        ("secondary-frames", Box::new(|p| p.kind == "frame" && !on_front(p))),
        ("front-bars", Box::new(|p| bars(p))),
        ("gate-pickets", Box::new(|p| p.kind == "gate-picket")),
        ("upper-frames", Box::new(|p| p.kind == "frame" && storey(p) >= 2)),
        ("frames", Box::new(|p| p.kind == "frame" && storey(p) >= 1)),
    ];
    for (name, drop) in steps {
        if current <= budget {
            break;
        }
        let before = plan.parts.len();
        plan.parts.retain(|p| {
            p.meta.truthy("shopJoinery")
                || p.meta.s("gate_aperture").is_some()
                || p.meta.s("part") == Some("barrel-bay-mullion")
                // an open canted bay's jambs are its corner posts
                || (open_bay_windows() && p.kind == "frame" && p.meta.s("part") == Some("canted-bay-window"))
                || !drop(p)
        });
        if plan.parts.len() != before {
            taken.push(name.to_string());
            current = total_triangles(plan, stucco_row_part_triangles);
        }
    }
    taken
}

fn record_for(plan: &Plan, index: usize) -> (Vec<BayRecord>, Vec<OpeningRecord>) {
    plan.edges.iter().find(|e| e.index == index).map(|e| (e.bays.clone(), e.openings.clone())).unwrap_or_default()
}

/// The short stoop.
#[allow(clippy::too_many_arguments)]
fn add_stoop(
    plan: &mut Plan,
    entry_edge: &Edge,
    entry: &OpeningRecord,
    entry_bay: i64,
    risers: f64,
    riser: f64,
    stoop_rise: f64,
    recess: f64,
    outside: f64,
    entry_allowance: f64,
    draw_steps: bool,
    tag: &dyn Fn(&str) -> J,
) {
    for part in plan.parts.iter_mut() {
        if part.edge != Some(entry_edge.index) || part.storey != Some(0) || part.bay != Some(entry_bay) {
            continue;
        }
        if part.kind == "door-leaf" {
            if part.y1 - part.y0 < 0.5 {
                part.y1 += stoop_rise;
            }
            part.y0 += stoop_rise;
        } else if part.kind == "threshold" {
            part.y0 = entry.y0 + stoop_rise - 0.06;
            part.y1 = entry.y0 + stoop_rise + 0.02;
            part.w0 = -recess - 0.05;
            part.w1 = -recess + 0.3f64.min(recess);
        }
    }
    if let Some(ap) = plan.apertures.iter_mut().find(|a| a.s("id") == Some(entry.id.as_str())) {
        set(ap, "stoop", json!({ "risers": risers, "riser": riser }));
    }
    let mut k = 1.0;
    while draw_steps && k <= risers {
        let reach = if outside > 0.0 {
            outside.min((risers - k + 1.0) * TREAD_M)
        } else if k == 1.0 {
            TREAD_M.min(entry_allowance - 0.04)
        } else {
            -0.02
        };
        let first = k == 1.0;
        let feet = first && crate::typology::wall_feet();
        let step_y0 = if feet {
            entry.y0 - crate::typology::WALL_FOOT_BELOW_FLOOR_M
        } else {
            entry.y0 + (k - 1.0) * riser - if first { 0.02 } else { 0.0 }
        };
        let mut sm = tag("stoop");
        if feet {
            set(&mut sm, "belowFloor", json!(true));
        }
        plan.add_box(
            &entry_edge.basis,
            PartArgs::new(
                "stoop-step",
                "base",
                entry.s0 - if first { 0.04 } else { 0.0 },
                entry.s1 + if first { 0.04 } else { 0.0 },
                step_y0,
                entry.y0 + k * riser,
                -recess,
                reach,
            )
            .edge(entry_edge.index)
            .storey(0)
            .bay(entry_bay)
            .meta(sm),
        );
        k += 1.0;
    }
}

/// The stair porch.
fn add_stair_porch(plan: &mut Plan, entry_edge: &Edge, entry: &OpeningRecord, entry_bay: i64, stair: &J, draw_steps: bool, tag: &dyn Fn(&str) -> J) {
    let risers = stair.num("risers");
    let riser = stair.num("riser");
    let tread = stair.num("tread");
    let depth = stair.num("depth");
    let rise = stair.num("rise");
    let basis = entry_edge.basis;
    let ei = entry_edge.index;
    let mine = |p: &Part| p.edge == Some(ei) && p.storey == Some(0) && p.bay == Some(entry_bay);
    plan.parts.retain(|p| !(mine(p) && ["door-leaf", "door-frame", "transom-glass", "threshold"].contains(&p.kind.as_str())));
    // Exterior wall thickness header (0.28 m) so the raked stair soffit clears
    // every tread with California Residential Code R311.7.2 headroom (>= 2.15 m)
    // and levels cleanly over the top landing ahead of the front door.
    let lintel = 0.28f64.min(depth / 6.0);
    for p in plan.parts.iter_mut() {
        if mine(p) && p.kind == "recess" && p.y0 >= entry.y1 - 1e-3 {
            p.w0 = -lintel;
        }
    }
    let base = entry.y0;
    let top = base + rise;
    let door = stair_door();
    let head = top + door + 0.15;
    let step_inset = if open_bay_windows() { 0.004 } else { 0.0 };
    let mut k = 1.0;
    while draw_steps && k <= risers {
        let feet = k == 1.0 && crate::typology::wall_feet();
        let step_y0 = if feet {
            base - crate::typology::WALL_FOOT_BELOW_FLOOR_M
        } else {
            base + (k - 1.0) * riser - if k == 1.0 { 0.02 } else { 0.0 }
        };
        let mut sm = tag("stair");
        if feet {
            set(&mut sm, "belowFloor", json!(true));
        }
        plan.add_box(
            &basis,
            PartArgs::new("stoop-step", "base", entry.s0 + step_inset, entry.s1 - step_inset, step_y0, base + k * riser, -depth, -(k - 1.0) * tread)
                .edge(ei)
                .storey(0)
                .bay(entry_bay)
                .meta(sm),
        );
        k += 1.0;
    }
    let cheek = 0.12;
    let landing_front = -((risers - 1.0) * tread).min((depth - 0.45).max(lintel + 0.25));
    let rake_mid_y = (top + 2.20).min(head);
    let rake = if landing_front < -lintel - 0.15 {
        vec![
            [-lintel, entry.y1],
            [landing_front, rake_mid_y],
            [-depth - 0.1, head],
            [-depth - 0.1, head + 0.12],
            [landing_front, rake_mid_y + 0.12],
            [-lintel, entry.y1 + 0.12],
        ]
    } else {
        vec![[-lintel, entry.y1], [-depth - 0.1, head], [-depth - 0.1, head + 0.12], [-lintel, entry.y1 + 0.12]]
    };
    plan.add_profile(&basis, PartArgs::profile("recess", "recess", entry.s0 - cheek, entry.s1 + cheek, rake).edge(ei).meta(tag("stair-soffit")));
    let wall = vec![[-lintel, entry.y1], [-depth - 0.1, entry.y1], [-depth - 0.1, head + 0.12], [-lintel, entry.y1 + 0.12]];
    plan.add_profile(&basis, PartArgs::profile("recess", "recess", entry.s0 - cheek, entry.s0, wall.clone()).edge(ei).meta(tag("stair-wall")));
    plan.add_profile(&basis, PartArgs::profile("recess", "recess", entry.s1, entry.s1 + cheek, wall).edge(ei).meta(tag("stair-wall")));
    plan.add_box(
        &basis,
        PartArgs::new("recess", "recess", entry.s0, entry.s1, top + door, head + 0.12, -depth - 0.1, -depth + 0.02).edge(ei).storey(0).bay(entry_bay).meta(tag("stair-head")),
    );
    let fw = ENTRY_FRAME_M;
    let w_leaf = -depth;
    for (s0, s1, y0, y1) in [
        (entry.s0, entry.s0 + fw, top, top + door),
        (entry.s1 - fw, entry.s1, top, top + door),
        (entry.s0, entry.s1, top + door - fw, top + door),
    ] {
        plan.add_box(&basis, PartArgs::new("door-frame", "door", s0, s1, y0, y1, w_leaf - 0.05, w_leaf + 0.05).edge(ei).storey(0).bay(entry_bay));
    }
    plan.add_box(
        &basis,
        PartArgs::new("door-leaf", "door", entry.s0 + fw + leaf_gap(), entry.s1 - fw - leaf_gap(), top + 0.02, top + door - fw - 0.01, w_leaf - 0.02, w_leaf + 0.02)
            .edge(ei)
            .storey(0)
            .bay(entry_bay)
            .meta(json!({ "aperture": entry.id, "leaf": 0, "hinge": { "s": entry.s0 + fw, "w": w_leaf }, "glazed": false })),
    );
    if let Some(ap) = plan.apertures.iter_mut().find(|a| a.s("id") == Some(entry.id.as_str())) {
        set(ap, "stoop", json!({ "risers": risers, "riser": riser }));
    }
}

fn allowance_of(e: &Edge) -> f64 {
    if e.allowance.is_finite() { e.allowance } else { 0.45 }
}

fn frame_allowance(frame: &Frame) -> f64 {
    if frame.allowance.is_finite() { frame.allowance } else { 0.45 }
}

/// The canted bay over the garage.
#[allow(clippy::too_many_arguments)]
fn add_canted_bay(plan: &mut Plan, frame: &Frame, front: &Edge, bay: &J, lift: f64, storeys: &[crate::elevation::Storey], wall_top: f64, tag: &dyn Fn(&str) -> J) {
    let (s0, s1) = (bay.num("s0"), bay.num("s1"));
    let depth = bay.num("depth").min(frame_allowance(frame) - 0.06).min(allowance_of(front) - 0.06);
    if !(depth >= 0.2) {
        return;
    }
    let l = front.length;
    let b0 = 0.05f64.max(bay.num("b0")).max(s0 - depth);
    let b1 = (l - 0.05).min(bay.num("b1")).min(s1 + depth);
    let f0 = (b0 + 0.05).max(s0);
    let f1 = (b1 - 0.05).min(s1);
    if !(f1 - f0 > 0.8) {
        return;
    }
    let y_base = (lift + BAY_HEADROOM_M).max(lift + storeys[1].y0 - 0.15);
    let fb = front.basis;
    let outline = |grow: f64| {
        vec![on_edge(&fb, b0 - grow, -0.05), on_edge(&fb, f0 - grow * 0.4, depth + grow), on_edge(&fb, f1 + grow * 0.4, depth + grow), on_edge(&fb, b1 + grow, -0.05)]
    };
    if crate::front_profile::enabled() {
        let room = frame_allowance(frame).min(allowance_of(front)) - depth - 0.02;
        let under = crate::front_profile::Under { basis: &fb, s: [f0, f1], base_y: y_base + 0.02, room, floor_y: lift + BAY_HEADROOM_M - 0.05 };
        crate::front_profile::draw_bay_foot(plan, &under, &outline, &tag("canted-bay-sill"));
    } else {
        plan.add_prism(prism_args("bay-sill", "trim", outline(0.025), y_base - 0.06, y_base + 0.04, tag("canted-bay-sill"), None));
    }
    if open_bay_windows() {
        // Strip any hidden flat backing window glass inside the wall behind the projecting bay
        // so non-Doelger canted bays never emit double-layer overlapping glass in `water_and_glass`.
        strip_opening_fill_span(plan, front.index, b0 - 0.15, b1 + 0.15);
        // Emit apron + head wall bands instead of one solid wall block so canted-bay windows stay two-way see-through.
        let mut y_band = y_base;
        for (s, st) in storeys.iter().enumerate().skip(1) {
            let sill_off = if s == 1 { 0.52 } else { 0.75 };
            let y_sill = (y_base + 0.16).max(lift + st.y0 + sill_off);
            let y_head = lift + st.y1 - 0.34;
            if y_sill > y_band + 0.02 {
                plan.add_prism(prism_args("bay", "wall", outline(0.0), y_band, y_sill, tag("canted-bay-apron"), None));
            }
            y_band = y_head;
        }
        if wall_top > y_band + 0.02 {
            plan.add_prism(prism_args("bay", "wall", outline(0.0), y_band, wall_top, tag("canted-bay-head"), None));
        }
    } else {
        plan.add_prism(prism_args("bay", "wall", outline(0.0), y_base, wall_top, tag("canted-bay"), None));
    }
    let corners = [on_edge(&fb, b0, 0.0), on_edge(&fb, f0, depth), on_edge(&fb, f1, depth), on_edge(&fb, b1, 0.0)];
    for f in 0..3 {
        let a = corners[f];
        let b = corners[f + 1];
        let len = (b.x - a.x).hypot(b.z - a.z);
        let u = P2::new((b.x - a.x) / len, (b.z - a.z) / len);
        let basis = Basis { origin: [a.x, a.z], u: [u.x, u.z], n: [-u.z, u.x] };
        let margin = if f == 1 { 0.16 } else { 0.12 };
        let w0 = margin;
        let w1 = len - margin;
        if w1 - w0 < 0.45 {
            // too narrow for a window: with the wall split into bands, close the slot between them
            if open_bay_windows() {
                for (s, st) in storeys.iter().enumerate().skip(1) {
                    let sill_off = if s == 1 { 0.52 } else { 0.75 };
                    let y_sill = (y_base + 0.16).max(lift + st.y0 + sill_off);
                    let y_head = lift + st.y1 - 0.34;
                    if y_head > y_sill {
                        plan.add_box(&basis, PartArgs::new("bay", "frame", 0.0, len, y_sill, y_head, -0.05, 0.0).edge(front.index).storey(s as i64).meta(tag("canted-bay-post")));
                    }
                }
            }
            continue;
        }
        let detail_on = crate::typology::detail_enabled();
        for (s, st) in storeys.iter().enumerate().skip(1) {
            let sill_off = if open_bay_windows() && s == 1 { 0.52 } else { 0.75 };
            let y_sill = (y_base + if open_bay_windows() { 0.16 } else { 0.25 }).max(lift + st.y0 + sill_off);
            let y_head = lift + st.y1 - if open_bay_windows() { 0.34 } else { 0.32 };
            if !(y_head - y_sill > 0.8) {
                continue;
            }
            let m = tag("canted-bay-window");
            let mut m_gl = m.clone();
            set(&mut m_gl, "faces", json!(1));
            let si = s as i64;
            plan.add_box(&basis, PartArgs::new("glass", "glass", w0, w1, y_sill, y_head, 0.002, 0.012).edge(front.index).storey(si).meta(m_gl).shadow(false));
            let fw = 0.07;
            let f_depth = if detail_on { 0.074 } else { 0.05 };
            // with the wall split into bands nothing else fills the corners: the jambs are the posts
            let (post0, post1) = if open_bay_windows() { (0.0, len) } else { (w0, w1) };
            for (p0, p1, q0, q1) in [(post0, w0 + fw, y_sill, y_head), (w1 - fw, post1, y_sill, y_head), (w0, w1, y_head - fw, y_head), (w0, w1, y_sill, y_sill + fw)] {
                plan.add_box(&basis, PartArgs::new("frame", "frame", p0, p1, q0, q1, 0.0, f_depth).edge(front.index).storey(si).meta(m.clone()));
            }
            let sill_depth = if detail_on { 0.092 } else { 0.06 };
            plan.add_box(&basis, PartArgs::new("sill", "trim", w0 - 0.04, w1 + 0.04, y_sill - 0.06, y_sill, 0.0, sill_depth).edge(front.index).storey(si).meta(m.clone()));
            if f == 1 {
                let m_depth = if detail_on { 0.068 } else { 0.045 };
                for t in [1.0 / 3.0, 2.0 / 3.0] {
                    let mm = w0 + (w1 - w0) * t;
                    plan.add_box(&basis, PartArgs::new("mullion", "frame", mm - 0.035, mm + 0.035, y_sill, y_head, 0.0, m_depth).edge(front.index).storey(si).meta(m.clone()));
                }
            }
            if detail_on {
                // Double-hung meeting rail, head cornice hood, under-sill shadow lip & lived-in blind variation
                let y_mid = y_sill + (y_head - y_sill) * 0.54;
                plan.add_box(&basis, PartArgs::new("mullion", "frame", w0 + fw * 0.5, w1 - fw * 0.5, y_mid - 0.02, y_mid + 0.02, 0.014, 0.060).edge(front.index).storey(si).meta(m.clone()));
                plan.add_box(&basis, PartArgs::new("window-head", "trim", w0 - 0.05, w1 + 0.05, y_head, y_head + 0.09, 0.0, 0.088).edge(front.index).storey(si).meta(m.clone()));
                plan.add_box(&basis, PartArgs::new("sill-drip", "recess", w0 - 0.02, w1 + 0.02, y_sill - 0.095, y_sill - 0.06, 0.0, 0.068).edge(front.index).storey(si).meta(m.clone()).shadow(false));
                let bh = ((front.index as u64).wrapping_mul(0x9e37_79b9)
                    ^ ((s as u64).wrapping_mul(0x517c_c1b7))
                    ^ ((f as u64).wrapping_mul(0x2545_f491))
                    ^ ((w0 * 100.0).round() as i64 as u64))
                    >> 2;
                if bh % 5 < 2 {
                    plan.materials.entry("glassBlind".into()).or_insert_with(|| "glass-louvre".into());
                    plan.materials.entry("glassShade".into()).or_insert_with(|| "glass-dark".into());
                    let slot = if (bh & 4) == 0 { "glassBlind" } else { "glassShade" };
                    let drop = 0.38 + ((bh >> 3) % 4) as f64 * 0.10;
                    let by1 = y_head - fw * 0.7;
                    let by0 = (by1 - (y_head - y_sill - fw * 1.4) * drop).max(y_sill + fw * 0.8);
                    if by1 - by0 > 0.22 {
                        let mut bm = m;
                        set(&mut bm, "faces", json!(1));
                        plan.add_box(&basis, PartArgs::new("window-blind", slot, w0 + fw * 0.7, w1 - fw * 0.7, by0, by1, 0.014, 0.020).edge(front.index).storey(si).shadow(false).meta(bm));
                    }
                }
            }
        }
    }
}

/// The measured bay drawn curved.
#[allow(clippy::too_many_arguments)]
fn add_curved_bay(plan: &mut Plan, frame: &Frame, front: &Edge, bay: &J, lift: f64, storeys: &[crate::elevation::Storey], wall_top: f64, tag: &dyn Fn(&str) -> J) {
    let depth = bay.num("depth").min(frame_allowance(frame) - 0.06).min(allowance_of(front) - 0.06);
    if !(depth >= 0.2) {
        return;
    }
    let l = front.length;
    let b0 = 0.05f64.max(bay.num("b0")).max(bay.num("s0") - depth * 0.5);
    let b1 = (l - 0.05).min(bay.num("b1")).min(bay.num("s1") + depth * 0.5);
    if !(b1 - b0 > 1.6) {
        return;
    }
    let radius = (depth - 0.02).min((b1 - b0) / 4.0).min(0.6);
    if open_bay_windows() {
        strip_opening_fill_span(plan, front.index, b0 - 0.15, b1 + 0.15);
    }
    let fb = front.basis;
    let solid = rounded_bay(&fb, b0, b1, depth, radius, 4);
    let glass = rounded_bay(&fb, b0 + 0.04, b1 - 0.04, depth - 0.03, 0.05f64.max(radius - 0.03), 4);
    let y_base = (lift + BAY_HEADROOM_M).max(lift + storeys[1].y0 - 0.15);
    plan.add_prism(prism_args(
        "bay-sill",
        "trim",
        rounded_bay(&fb, b0 - 0.03, b1 + 0.03, depth + 0.025, radius + 0.025, 4),
        y_base - 0.06,
        y_base + 0.04,
        tag("curved-bay-sill"),
        None,
    ));
    let mut y = y_base;
    for (s, st) in storeys.iter().enumerate().skip(1) {
        let sill_off = if open_bay_windows() && s == 1 { 0.52 } else { 0.75 };
        let y_sill = (y_base + if open_bay_windows() { 0.16 } else { 0.25 }).max(lift + st.y0 + sill_off);
        let y_head = lift + st.y1 - if open_bay_windows() { 0.34 } else { 0.32 };
        if !(y_head - y_sill > 0.8) {
            continue;
        }
        plan.add_prism(prism_args("bay", "wall", solid.clone(), y, y_sill, tag("curved-bay-apron"), None));
        plan.add_prism(prism_args("bay", "glass", glass.clone(), y_sill, y_head, tag("curved-bay-glass"), Some(false)));
        for t in [1.0 / 3.0, 2.0 / 3.0] {
            let sx = b0 + radius + (b1 - b0 - 2.0 * radius) * t;
            plan.add_box(&fb, PartArgs::new("mullion", "frame", sx - 0.03, sx + 0.03, y_sill, y_head, depth - 0.05, depth - 0.015).edge(front.index).storey(s as i64).meta(tag("curved-bay-bar")));
        }
        y = y_head;
    }
    if wall_top - y > 0.02 {
        plan.add_prism(prism_args("bay", "wall", solid, y, wall_top, tag("curved-bay-head"), None));
    }
}

/// An iron gate across the arched porch.
fn add_entry_gate(plan: &mut Plan, edge: &Edge, entry: &OpeningRecord, lift: f64, tag: &dyn Fn(&str) -> J) {
    let s0 = entry.s0 + 0.04;
    let s1 = entry.s1 - 0.04;
    let y0 = entry.y0.min(lift) + 0.04;
    let y1 = entry.y1 - PORCH_ARCH_RISE_M;
    if !(s1 - s0 > 0.6) || !(y1 - y0 > 1.4) {
        return;
    }
    let (w0, w1) = (0.005, 0.005 + GATE_BAR_M);
    let count = 2f64.max(js_round((s1 - s0) / GATE_BAR_PITCH_M)) as i64;
    for i in 1..count {
        let sx = s0 + ((s1 - s0) * i as f64) / count as f64;
        plan.add_box(&edge.basis, PartArgs::new("gate-picket", "iron", sx - GATE_BAR_M / 2.0, sx + GATE_BAR_M / 2.0, y0, y1, w0, w1).edge(edge.index).meta(tag("entry-gate")));
    }
    for yr in [y0, (y0 + y1) / 2.0, y1 - 0.05] {
        plan.add_box(&edge.basis, PartArgs::new("gate-rail", "iron", s0, s1, yr, yr + 0.05, w0, w1).edge(edge.index).meta(tag("entry-gate")));
    }
    for sx in [s0, s1 - 0.05] {
        plan.add_box(&edge.basis, PartArgs::new("gate-post", "iron", sx, sx + 0.05, y0, y1, w0, w1).edge(edge.index).meta(tag("entry-gate")));
    }
}

// ---------------------------------------------------------------------------
// (`--doelger-blueprint`) Authentic 1940s Outer Sunset / Henry Doelger facade
// architecture: Option A (arched tunnel vestibule + open-air stair lightwell +
// swinging ornate wrought-iron security gate + 5-part curved barrel bay +
// Juliette grille + stepped parapet) and Option B (wide open two-tone terrazzo
// exterior stair + stepped cheek walls + segmental arched alcove + 3-part
// canted bay + heritage-red speakeasy door).
// ---------------------------------------------------------------------------

/// Remove the flat backing window fill inside a punched bay portal so the
/// projecting barrel or canted bay opens cleanly to the interior room.
fn strip_opening_fill(plan: &mut Plan, edge_index: usize, storey: i64, bay: i64) {
    plan.parts.retain(|p| {
        !(p.edge == Some(edge_index)
            && p.storey == Some(storey)
            && p.bay == Some(bay)
            && matches!(
                p.kind.as_str(),
                "glass" | "frame" | "mullion" | "transom" | "sill" | "window-blind" | "window-head" | "sill-drip"
            ))
    });
    if let Some(er) = plan.edges.iter_mut().find(|e| e.index == edge_index) {
        er.openings.retain(|op| !(op.storey as i64 == storey && op.bay as i64 == bay && op.type_ == "punched"));
    }
}

/// Remove flat upper-storey backing window fill overlapping `[s0, s1]` along `edge_index`
/// behind projecting canted/curved/moderne bays so two layers of glass never overdraw.
fn strip_opening_fill_span(plan: &mut Plan, edge_index: usize, s0: f64, s1: f64) {
    plan.parts.retain(|p| {
        !(p.edge == Some(edge_index)
            && p.storey.is_some_and(|st| st >= 1)
            && p.is_box()
            && p.s1 > s0
            && p.s0 < s1
            && p.w1 <= 0.02
            && matches!(
                p.kind.as_str(),
                "glass" | "frame" | "mullion" | "transom" | "sill" | "window-blind" | "window-head" | "sill-drip"
            ))
    });
    if let Some(er) = plan.edges.iter_mut().find(|e| e.index == edge_index) {
        er.openings.retain(|op| !(op.storey >= 1 && op.type_ == "punched" && op.s1 > s0 && op.s0 < s1));
    }
}

/// Outward-facing local `Basis` along segment `a -> b`, oriented so `n` agrees
/// with `ref_n` (streetward outward).
fn facet_basis(a: P2, b: P2, ref_n: [f64; 2]) -> Option<(Basis, f64)> {
    let len = (b.x - a.x).hypot(b.z - a.z);
    if !(len > 1e-4) {
        return None;
    }
    let u = [(b.x - a.x) / len, (b.z - a.z) / len];
    let n_cand = [-u[1], u[0]];
    let n = if n_cand[0] * ref_n[0] + n_cand[1] * ref_n[1] >= 0.0 {
        n_cand
    } else {
        [u[1], -u[0]]
    };
    Some((Basis { origin: [a.x, a.z], u, n }, len))
}

/// Sample `segs + 1` points along an authentic 1940s Henry Doelger rounded-shoulder
/// barrel bow passing through `(s_mid - half_eff, 0)`, `(s_mid, depth_eff)`, and
/// `(s_mid + half_eff, 0)`. Tight rounded shoulders (`r_sh`) + gently bowed front
/// strictly enclose the interior walk-in oak bay floor (`bay_poly` + `bay_floor_rect`)
/// with >= 4.7 cm stucco clearance while terminating flush at `w = 0.0` on both returns.
fn barrel_arc_stations(basis: &Basis, s_mid: f64, half: f64, depth: f64, grow_w: f64, segs: usize) -> Vec<(f64, f64, P2)> {
    let half_grow = if grow_w < 0.0 { grow_w } else { grow_w * 0.45 };
    let half_eff = (half + half_grow).max(0.40);
    let depth_eff = (depth + grow_w).max(0.12);
    let r_sh = (depth_eff * 0.37).min(half_eff * 0.16).max(0.08);
    let front_bow = (depth_eff * 0.067).min(0.055);
    let w_sh = (depth_eff - front_bow).max(0.06);
    let s_l = s_mid - half_eff + r_sh;
    let s_r = s_mid + half_eff - r_sh;
    (0..=segs)
        .map(|i| {
            let t = i as f64 / segs as f64;
            let (s, w) = if i == 0 {
                (s_mid - half_eff, 0.0)
            } else if i == segs {
                (s_mid + half_eff, 0.0)
            } else if t <= 0.20 {
                let a = (PI * 0.5) * (t / 0.20);
                (s_l - r_sh * a.cos(), w_sh * a.sin())
            } else if t >= 0.80 {
                let a = (PI * 0.5) * ((1.0 - t) / 0.20);
                (s_r + r_sh * a.cos(), w_sh * a.sin())
            } else {
                let u = (t - 0.50) / 0.30;
                (s_mid + u * (half_eff - r_sh), w_sh + front_bow * (1.0 - u * u))
            };
            (s, w, on_edge(basis, s, w))
        })
        .collect()
}

/// Closed world polygon for a smooth curved barrel-bay prism anchored `-0.06 m`
/// inside the front stucco face and closed flush at `w = 0.0` along both returns.
fn barrel_arc_polygon(basis: &Basis, s_mid: f64, half: f64, depth: f64, grow_w: f64, segs: usize) -> Vec<P2> {
    let stations = barrel_arc_stations(basis, s_mid, half, depth, grow_w, segs);
    let mut pts = Vec::with_capacity(stations.len() + 2);
    if let Some(&(s_first, _, _)) = stations.first() {
        pts.push(on_edge(basis, s_first, -0.06));
    }
    for &(_, _, p) in &stations {
        pts.push(p);
    }
    if let Some(&(s_last, _, _)) = stations.last() {
        pts.push(on_edge(basis, s_last, -0.06));
    }
    pts
}

/// Hollow curved U-ring world polygon between `outer_grow` (streetward outer face)
/// and `inner_grow` (living-room inner face, strictly `< outer_grow`), anchored at
/// `w = -0.06 m` on both wall returns so the barrel bay opens cleanly inside while
/// keeping separate exterior stucco (`"wall"`) and warm cream plaster (`"interiorPlaster"`).
fn barrel_arc_ring_polygon(
    basis: &Basis,
    s_mid: f64,
    half: f64,
    depth: f64,
    outer_grow: f64,
    inner_grow: f64,
    segs: usize,
) -> Vec<P2> {
    let outer = barrel_arc_stations(basis, s_mid, half, depth, outer_grow, segs);
    let inner = barrel_arc_stations(basis, s_mid, half, depth, inner_grow, segs);
    let mut pts = Vec::with_capacity(outer.len() + inner.len() + 4);
    if let Some(&(s_first, _, _)) = outer.first() {
        pts.push(on_edge(basis, s_first, -0.06));
    }
    for &(_, _, p) in &outer {
        pts.push(p);
    }
    if let Some(&(s_last, _, _)) = outer.last() {
        pts.push(on_edge(basis, s_last, -0.06));
    }
    if let Some(&(s_last_in, _, _)) = inner.last() {
        pts.push(on_edge(basis, s_last_in, -0.06));
    }
    for &(_, _, p) in inner.iter().rev() {
        pts.push(p);
    }
    if let Some(&(s_first_in, _, _)) = inner.first() {
        pts.push(on_edge(basis, s_first_in, -0.06));
    }
    pts
}

/// Option A (`"doelger-tunnel"`): flat sheltered terracotta-tile vestibule (`~2.15 m`),
/// ceiling brass lantern, recessed interior garage-side vestibule door, 15 wide sunlit
/// terrazzo steps rising under an open-air sky lightwell to the top terrazzo landing
/// and `1.04 m` dark walnut front door.
#[allow(clippy::too_many_arguments)]
fn add_doelger_tunnel_stair(
    plan: &mut Plan,
    entry_edge: &Edge,
    entry: &OpeningRecord,
    entry_bay: i64,
    garage_bay: i64,
    stair: &J,
    wall_top: f64,
    draw_steps: bool,
    tag: &dyn Fn(&str) -> J,
) {
    let risers = stair.num("risers");
    let riser = stair.num("riser");
    let tread = stair.num("tread");
    let depth = stair.num("depth");
    let rise = stair.num("rise");
    let vestibule = stair.f("vestibule").unwrap_or(0.0).max(0.0);
    let basis = entry_edge.basis;
    let ei = entry_edge.index;
    let wt = plan.envelope.wall_thickness;
    let mine = |p: &Part| p.edge == Some(ei) && p.storey == Some(0) && p.bay == Some(entry_bay);
    plan.parts.retain(|p| !(mine(p) && ["door-leaf", "door-frame", "transom-glass", "threshold"].contains(&p.kind.as_str())));

    let base = entry.y0;
    let top = base + rise;
    let door = stair_door();
    let cheek = 0.12;

    // Truncate elevation.rs's horizontal ceiling recess so it shelters ONLY the flat
    // front vestibule (`-vestibule .. -0.02`), leaving the entire stair run open to the sky!
    let ceil_back = if vestibule > wt { -vestibule } else { -(0.28f64.min(depth / 6.0)) };
    for p in plan.parts.iter_mut() {
        if mine(p) && p.kind == "recess" && p.y0 >= entry.y1 - 1e-3 {
            p.w0 = ceil_back;
            p.w1 = -0.02;
        }
    }

    // Recessed interior garage-side vestibule door opening on the cheek wall facing the garage.
    if vestibule >= 1.45 && garage_bay >= 0 {
        let garage_on_right = garage_bay > entry_bay;
        let w_mid = -vestibule * 0.56;
        let w_d0 = (w_mid - 0.42).max(-vestibule + 0.16);
        let w_d1 = (w_mid + 0.42).min(-0.32);
        let d_y1 = (base + 2.08).min(entry.y1 - 0.24);
        if w_d1 - w_d0 >= 0.70 && d_y1 - base >= 1.90 {
            let mut split_parts: Vec<Part> = vec![];
            plan.parts.retain(|p| {
                let is_garage_cheek = mine(p)
                    && p.kind == "recess"
                    && p.is_box()
                    && p.y1 <= entry.y1 + 0.16
                    && p.y0 < base + 0.2
                    && ((garage_on_right && p.s0 >= entry.s1 - 0.02) || (!garage_on_right && p.s1 <= entry.s0 + 0.02));
                if !is_garage_cheek {
                    return true;
                }
                // Split cheek wall around `[w_d0, w_d1] x [base, d_y1]` so the vestibule door sits recessed.
                let (cs0, cs1, cy0, cy1, cw0, cw1) = (p.s0, p.s1, p.y0, p.y1, p.w0, p.w1);
                if cw0 < w_d0 - 0.01 {
                    let mut a = p.clone();
                    a.w1 = w_d0;
                    split_parts.push(a);
                }
                if cw1 > w_d1 + 0.01 {
                    let mut a = p.clone();
                    a.w0 = w_d1;
                    split_parts.push(a);
                }
                if cy1 > d_y1 + 0.01 {
                    let mut a = p.clone();
                    a.w0 = w_d0.max(cw0);
                    a.w1 = w_d1.min(cw1);
                    a.y0 = d_y1;
                    split_parts.push(a);
                }
                let _ = (cs0, cs1, cy0);
                false
            });
            plan.parts.extend(split_parts);

            let (s_face, s_deep) = if garage_on_right {
                (entry.s1, entry.s1 + 0.08)
            } else {
                (entry.s0 - 0.08, entry.s0)
            };
            let (s_leaf0, s_leaf1) = if garage_on_right {
                (entry.s1 + 0.035, entry.s1 + 0.075)
            } else {
                (entry.s0 - 0.075, entry.s0 - 0.035)
            };
            let (s_trim0, s_trim1) = if garage_on_right {
                (entry.s1 - 0.012, entry.s1 + 0.025)
            } else {
                (entry.s0 - 0.025, entry.s0 + 0.012)
            };
            let fw = 0.065;
            // White casing & recessed jambs (no `aperture` key so `doors::front_door` stays on top front door)
            for (w0, w1, y0, y1) in [
                (w_d0 - fw, w_d0, base + 0.03, d_y1 + fw),
                (w_d1, w_d1 + fw, base + 0.03, d_y1 + fw),
                (w_d0 - fw, w_d1 + fw, d_y1, d_y1 + fw),
            ] {
                plan.add_box(
                    &basis,
                    PartArgs::new("vestibule-door-frame", "frame", s_trim0, s_trim1, y0, y1, w0, w1)
                        .edge(ei)
                        .storey(0)
                        .bay(entry_bay)
                        .meta(tag("vestibule-garage-door")),
                );
            }
            // Jamb liners
            for (w0, w1, y0, y1) in [
                (w_d0, w_d0 + 0.03, base + 0.03, d_y1),
                (w_d1 - 0.03, w_d1, base + 0.03, d_y1),
                (w_d0, w_d1, d_y1 - 0.03, d_y1),
            ] {
                plan.add_box(
                    &basis,
                    PartArgs::new("vestibule-door-frame", "frame", s_face, s_deep, y0, y1, w0, w1)
                        .edge(ei)
                        .storey(0)
                        .bay(entry_bay)
                        .meta(tag("vestibule-garage-door")),
                );
            }
            // Solid wood garage-side vestibule door leaf + brass knob
            plan.add_box(
                &basis,
                PartArgs::new("vestibule-door", "door", s_leaf0, s_leaf1, base + 0.035, d_y1 - 0.03, w_d0 + 0.03, w_d1 - 0.03)
                    .edge(ei)
                    .storey(0)
                    .bay(entry_bay)
                    .meta(tag("vestibule-garage-door")),
            );
            let (ks0, ks1) = if garage_on_right { (s_leaf0 - 0.035, s_leaf0) } else { (s_leaf1, s_leaf1 + 0.035) };
            let kw = w_d1 - 0.12;
            plan.add_box(
                &basis,
                PartArgs::new("vestibule-door-knob", "brass", ks0, ks1, base + 0.96, base + 1.03, kw - 0.025, kw + 0.025)
                    .edge(ei)
                    .storey(0)
                    .bay(entry_bay)
                    .shadow(false)
                    .meta(tag("vestibule-garage-door")),
            );
        }
    }

    // Flat sheltered terracotta tile vestibule floor + terrazzo front sill under the iron gate.
    // Emitted as `kind = "threshold"` (not `"stoop-step"`) so stair ramps, camera tracking and
    // handrails treat `steps` as the exact 15 sunlit risers starting at `w = -vestibule`.
    let feet = crate::typology::wall_feet();
    let base_y0 = if feet {
        base - crate::typology::WALL_FOOT_BELOW_FLOOR_M
    } else {
        base - 0.08
    };
    if vestibule > 0.05 {
        let mut vm = tag("vestibule-floor");
        if feet {
            set(&mut vm, "belowFloor", json!(true));
        }
        plan.add_box(
            &basis,
            PartArgs::new("threshold", "vestibuleTile", entry.s0, entry.s1, base_y0, base + 0.035, -vestibule - 0.04, -0.06)
                .edge(ei)
                .storey(0)
                .bay(entry_bay)
                .receive(true)
                .meta(vm.clone()),
        );
        plan.add_box(
            &basis,
            PartArgs::new("threshold", "terrazzo", entry.s0 - 0.02, entry.s1 + 0.02, base_y0, base + 0.042, -0.08, 0.04)
                .edge(ei)
                .storey(0)
                .bay(entry_bay)
                .receive(true)
                .meta(vm),
        );
    }

    // Ceiling brass lantern hanging centered in the sheltered vestibule (`y >= 2.31 m` > 2.29 m headroom).
    if vestibule >= 0.95 {
        let sc = (entry.s0 + entry.s1) * 0.5;
        let wc = -(vestibule * 0.48).max(0.55);
        let yc = entry.y1;
        let lm = tag("vestibule-lantern");
        plan.add_box(&basis, PartArgs::new("vestibule-lantern", "brass", sc - 0.065, sc + 0.065, yc - 0.028, yc, wc - 0.065, wc + 0.065).edge(ei).storey(0).bay(entry_bay).shadow(false).meta(lm.clone()));
        plan.add_box(&basis, PartArgs::new("vestibule-lantern", "brass", sc - 0.014, sc + 0.014, yc - 0.135, yc - 0.028, wc - 0.014, wc + 0.014).edge(ei).storey(0).bay(entry_bay).shadow(false).meta(lm.clone()));
        plan.add_box(&basis, PartArgs::new("vestibule-lantern", "brass", sc - 0.095, sc + 0.095, yc - 0.17, yc - 0.135, wc - 0.095, wc + 0.095).edge(ei).storey(0).bay(entry_bay).shadow(false).meta(lm.clone()));
        plan.add_box(&basis, PartArgs::new("vestibule-lantern", "lanternLens", sc - 0.075, sc + 0.075, yc - 0.335, yc - 0.17, wc - 0.075, wc + 0.075).edge(ei).storey(0).bay(entry_bay).shadow(false).meta(lm.clone()));
        plan.add_box(&basis, PartArgs::new("vestibule-lantern", "brass", sc - 0.085, sc + 0.085, yc - 0.36, yc - 0.335, wc - 0.085, wc + 0.085).edge(ei).storey(0).bay(entry_bay).shadow(false).meta(lm));
    }

    // 15 sunlit speckled-terrazzo steps rising from `w = -vestibule` to the top landing (`w = -depth`).
    let step_inset = 0.004;
    let mut k = 1.0;
    while draw_steps && k <= risers {
        let step_feet = k == 1.0 && feet;
        let step_y0 = if step_feet {
            base - crate::typology::WALL_FOOT_BELOW_FLOOR_M
        } else {
            base + (k - 1.0) * riser - if k == 1.0 { 0.02 } else { 0.0 }
        };
        let mut sm = tag("doelger-stair");
        if step_feet {
            set(&mut sm, "belowFloor", json!(true));
        }
        plan.add_box(
            &basis,
            PartArgs::new(
                "stoop-step",
                "terrazzo",
                entry.s0 + step_inset,
                entry.s1 - step_inset,
                step_y0,
                base + k * riser,
                -depth,
                -vestibule - (k - 1.0) * tread,
            )
            .edge(ei)
            .storey(0)
            .bay(entry_bay)
            .meta(sm),
        );
        k += 1.0;
    }

    // Open-air entry stair lightwell enclosure walls (`y = entry.y1 .. wall_top`) leaving the
    // stair shaft behind `ceil_back` completely open to the sky!
    let lw_top = wall_top.max(top + door + 0.20);
    plan.add_box(&basis, PartArgs::new("recess", "recess", entry.s0 - cheek, entry.s0, entry.y1, lw_top, -depth - 0.10, ceil_back).edge(ei).meta(tag("stair-lightwell-wall")));
    plan.add_box(&basis, PartArgs::new("recess", "recess", entry.s1, entry.s1 + cheek, entry.y1, lw_top, -depth - 0.10, ceil_back).edge(ei).meta(tag("stair-lightwell-wall")));
    // Front header wall separating the Level 1 front living room above the vestibule from the open-air stair lightwell
    plan.add_box(&basis, PartArgs::new("recess", "recess", entry.s0 - cheek, entry.s1 + cheek, entry.y1, lw_top, ceil_back - 0.12, ceil_back).edge(ei).meta(tag("stair-lightwell-front")));
    // Back wall above the top front door
    plan.add_box(
        &basis,
        PartArgs::new("recess", "recess", entry.s0, entry.s1, top + door, lw_top, -depth - 0.10, -depth + 0.02)
            .edge(ei)
            .storey(0)
            .bay(entry_bay)
            .meta(tag("stair-head")),
    );

    // Top landing white door frame spanning `[entry.s0, entry.s1]` (so `FrontDoor.recess_s0..s1`
    // stays full tunnel width) around a realistically proportioned `1.04 m` residential wood leaf!
    let fw = ENTRY_FRAME_M;
    let w_leaf = -depth;
    let span = entry.s1 - entry.s0;
    let leaf_w = 0.96f64.min((span - 2.0 * fw - 0.02).max(0.78));
    let mid_s = (entry.s0 + entry.s1) * 0.5;
    let leaf_s0 = mid_s - leaf_w * 0.5;
    let leaf_s1 = mid_s + leaf_w * 0.5;
    for (s0, s1, y0, y1) in [
        (entry.s0, leaf_s0, top, top + door),
        (leaf_s1, entry.s1, top, top + door),
        (entry.s0, entry.s1, top + door - fw, top + door),
    ] {
        plan.add_box(&basis, PartArgs::new("door-frame", "frame", s0, s1, y0, y1, w_leaf - 0.05, w_leaf + 0.05).edge(ei).storey(0).bay(entry_bay));
    }
    plan.add_box(
        &basis,
        PartArgs::new("door-leaf", "door", leaf_s0 + leaf_gap(), leaf_s1 - leaf_gap(), top + 0.02, top + door - fw - 0.01, w_leaf - 0.02, w_leaf + 0.02)
            .edge(ei)
            .storey(0)
            .bay(entry_bay)
            .meta(json!({ "aperture": entry.id, "leaf": 0, "hinge": { "s": leaf_s0, "w": w_leaf }, "glazed": false })),
    );
    if let Some(ap) = plan.apertures.iter_mut().find(|a| a.s("id") == Some(entry.id.as_str())) {
        set(ap, "stoop", json!({ "risers": risers, "riser": riser }));
    }
}

/// Option A (`"doelger-tunnel"`): ornate swinging 1940s wrought-iron tunnel security gate,
/// recessed inside the arched portal and tagged with `"gate_aperture"` + `"hinge"` so
/// `doors::entry_gate` extracts every member cleanly (never welded shut!).
#[allow(clippy::too_many_arguments)]
fn add_doelger_entry_gate(plan: &mut Plan, edge: &Edge, entry: &OpeningRecord, lift: f64, garage_bay: i64, entry_bay: i64, tag: &dyn Fn(&str) -> J) {
    let s0 = entry.s0 + 0.03;
    let s1 = entry.s1 - 0.03;
    let y0 = entry.y0.min(lift) + 0.055;
    let arch_h = DOELGER_TUNNEL_ARCH_RISE_M;
    let y_apex = entry.y1 - 0.045;
    let y_spring = y_apex - arch_h;
    if !(s1 - s0 > 0.65) || !(y_spring - y0 > 1.55) {
        return;
    }
    let (w0, w1) = (-0.140, -0.102);
    let hinge_w = (w0 + w1) * 0.5;
    // Hinge on the outer/party-wall jamb so swinging inward folds flat against the blank wall
    // and never blocks the garage-side vestibule access door.
    let hinge_left = garage_bay >= entry_bay;
    let hinge_s = if hinge_left { s0 } else { s1 };
    let gate_meta = |part_name: &str| {
        let mut m = tag(part_name);
        set(&mut m, "gate_aperture", json!(entry.id));
        set(&mut m, "hinge", json!({ "s": hinge_s, "w": hinge_w }));
        set(&mut m, "pbr", json!("metallic"));
        m
    };

    let s_mid = (s0 + s1) * 0.5;
    let half = (s1 - s0) * 0.5;
    let r = (half * half + arch_h * arch_h) / (2.0 * arch_h);
    let cy = y_apex - r;
    let arch_y_at = |sx: f64| -> f64 {
        let dx = (sx - s_mid).abs().min(half);
        (cy + (r * r - dx * dx).max(0.0).sqrt()).min(y_apex)
    };

    // Outer vertical frame stiles
    let stile = 0.042;
    plan.add_box(&edge.basis, PartArgs::new("gate-post", "iron", s0, s0 + stile, y0, y_spring, w0, w1).edge(edge.index).meta(gate_meta("entry-gate")));
    plan.add_box(&edge.basis, PartArgs::new("gate-post", "iron", s1 - stile, s1, y0, y_spring, w0, w1).edge(edge.index).meta(gate_meta("entry-gate")));

    // Horizontal rails: bottom kick rail, twin 1940s decorative waist rails, and arch spring transom rail
    let y_waist0 = y0 + 0.94;
    let y_waist1 = y_waist0 + 0.14;
    for (ya, yb) in [
        (y0, y0 + 0.052),
        (y_waist0, y_waist0 + 0.032),
        (y_waist1, y_waist1 + 0.032),
        (y_spring - 0.036, y_spring),
    ] {
        plan.add_box(&edge.basis, PartArgs::new("gate-rail", "iron", s0, s1, ya, yb, w0, w1).edge(edge.index).meta(gate_meta("entry-gate")));
    }

    // Arched top crest bar following the segmental tunnel arch (`Shape::Plate`)
    let segs = 10usize;
    let mut crest_pts: Vec<[f64; 2]> = Vec::with_capacity((segs + 1) * 2);
    for i in 0..=segs {
        let sx = s0 + (s1 - s0) * (i as f64 / segs as f64);
        crest_pts.push([sx, arch_y_at(sx)]);
    }
    for i in (0..=segs).rev() {
        let sx = s0 + (s1 - s0) * (i as f64 / segs as f64);
        crest_pts.push([sx, arch_y_at(sx) - 0.038]);
    }
    plan.add_plate(&edge.basis, plate_args("gate-crest", "iron", Some(edge.index), crest_pts, w0, w1, Some(gate_meta("entry-gate-crest"))));

    // Vertical wrought-iron pickets rising up to the segmental arch crest
    let count = 6f64.max(js_round((s1 - s0 - 2.0 * stile) / 0.125)) as i64;
    let bar = 0.020;
    for i in 1..count {
        let sx = s0 + stile + ((s1 - s0 - 2.0 * stile) * i as f64) / count as f64;
        let py1 = arch_y_at(sx) - 0.02;
        plan.add_box(
            &edge.basis,
            PartArgs::new("gate-picket", "iron", sx - bar * 0.5, sx + bar * 0.5, y0 + 0.05, py1, w0 + 0.008, w1 - 0.008)
                .edge(edge.index)
                .meta(gate_meta("entry-gate")),
        );
    }

    // Decorative 1940s geometric diamond/scroll inlays inside the twin waist-rail band
    let band_y = (y_waist0 + 0.032 + y_waist1) * 0.5;
    let cell_n = (count / 2).max(3);
    for i in 0..cell_n {
        let sc = s0 + stile + ((s1 - s0 - 2.0 * stile) * (i as f64 + 0.5)) / cell_n as f64;
        let r_d = 0.042;
        let diamond = vec![[sc, band_y + r_d], [sc + r_d, band_y], [sc, band_y - r_d], [sc - r_d, band_y]];
        plan.add_plate(&edge.basis, plate_args("gate-scroll", "iron", Some(edge.index), diamond, w0 + 0.006, w1 - 0.006, Some(gate_meta("entry-gate-scroll"))));
    }

    // Central arch-lunette ring medallion
    let lun_y = (y_spring + y_apex - 0.038) * 0.5;
    let lun_r = ((y_apex - y_spring) * 0.32).clamp(0.055, 0.095);
    let oct: Vec<[f64; 2]> = (0..8)
        .map(|i| {
            let a = (i as f64) * (2.0 * PI / 8.0);
            [s_mid + lun_r * a.cos(), lun_y + lun_r * a.sin()]
        })
        .collect();
    plan.add_plate(&edge.basis, plate_args("gate-scroll", "iron", Some(edge.index), oct, w0 + 0.006, w1 - 0.006, Some(gate_meta("entry-gate-scroll"))));

    // Brass lockbox & latch handle on the latch stile (opposite the hinge)
    let (ls0, ls1) = if hinge_left {
        (s1 - stile - 0.085, s1 - stile + 0.006)
    } else {
        (s0 + stile - 0.006, s0 + stile + 0.085)
    };
    plan.add_box(
        &edge.basis,
        PartArgs::new("gate-lock", "brass", ls0, ls1, y_waist0 - 0.02, y_waist1 + 0.04, w0 - 0.010, w1 + 0.012)
            .edge(edge.index)
            .meta(gate_meta("entry-gate-lock")),
    );
}

/// Line ALL interior faces of a Doelger bay-window wall reveal (left jamb, right jamb,
/// head soffit, and lower apron) with warm cream `"interiorPlaster"` (`bay-liner`) so zero
/// exterior stucco shows inside the living room, plus crisp 1940s painted-white interior
/// window casing trim, thick interior sill stool, and apron molding.
#[allow(clippy::too_many_arguments)]
fn add_doelger_bay_interior_jambs(
    plan: &mut Plan,
    front: &Edge,
    garage_bay: i64,
    op_s0: f64,
    op_s1: f64,
    y_floor: f64,
    y_sill: f64,
    y_head: f64,
    tag: &dyn Fn(&str) -> J,
) {
    if !(op_s1 - op_s0 > 0.80) || !plan.materials.contains_key("interiorPlaster") {
        return;
    }
    let fb = front.basis;
    let wt = plan.envelope.wall_thickness.max(0.20);
    let w_in = -wt - 0.006;
    let w_bay = 0.015;

    // 1. Warm cream interior plaster liners wrapping all 4 cut faces of the front wall reveal
    //    (left jamb, right jamb, head soffit, and lower knee-wall apron below the sill).
    plan.add_box(
        &fb,
        PartArgs::new("bay-liner", "interiorPlaster", op_s0 - 0.004, op_s0 + 0.030, y_floor, y_head + 0.004, w_in, w_bay)
            .edge(front.index)
            .storey(1)
            .bay(garage_bay)
            .meta(tag("barrel-bay-jamb-left")),
    );
    plan.add_box(
        &fb,
        PartArgs::new("bay-liner", "interiorPlaster", op_s1 - 0.030, op_s1 + 0.004, y_floor, y_head + 0.004, w_in, w_bay)
            .edge(front.index)
            .storey(1)
            .bay(garage_bay)
            .meta(tag("barrel-bay-jamb-right")),
    );
    plan.add_box(
        &fb,
        PartArgs::new("bay-liner", "interiorPlaster", op_s0 - 0.004, op_s1 + 0.004, y_head - 0.028, y_head + 0.006, w_in, w_bay)
            .edge(front.index)
            .storey(1)
            .bay(garage_bay)
            .meta(tag("barrel-bay-head-soffit")),
    );
    if y_sill - 0.048 > y_floor + 0.02 {
        plan.add_box(
            &fb,
            PartArgs::new("bay-liner", "interiorPlaster", op_s0 - 0.004, op_s1 + 0.004, y_floor, y_sill - 0.048, w_in - 0.002, w_bay)
                .edge(front.index)
                .storey(1)
                .bay(garage_bay)
                .meta(tag("barrel-bay-lower-apron")),
        );
    }

    // 2. Thick painted-white interior window sill stool + lower apron casing + 1940s perimeter casing
    let m_casing = tag("barrel-bay-interior-casing");
    // Thick projecting interior window sill stool bridging the wall reveal into the bay sill
    plan.add_box(
        &fb,
        PartArgs::new("bay-sill", "frame", op_s0 - 0.095, op_s1 + 0.095, y_sill - 0.052, y_sill + 0.004, -wt - 0.046, 0.024)
            .edge(front.index)
            .storey(1)
            .bay(garage_bay)
            .meta(tag("barrel-bay-interior-stool")),
    );
    // Painted-white interior apron molding beneath the sill stool
    if y_sill - 0.135 > y_floor + 0.05 {
        plan.add_box(
            &fb,
            PartArgs::new("trim", "frame", op_s0 - 0.070, op_s1 + 0.070, y_sill - 0.132, y_sill - 0.052, -wt - 0.026, -wt + 0.004)
                .edge(front.index)
                .storey(1)
                .bay(garage_bay)
                .meta(m_casing.clone()),
        );
    }
    // Left & right vertical interior casings + header casing + stepped crown cap
    for (ca0, ca1, cy0, cy1, cw0, cw1) in [
        (op_s0 - 0.095, op_s0 + 0.014, y_sill - 0.052, y_head + 0.095, -wt - 0.024, -wt + 0.004),
        (op_s1 - 0.014, op_s1 + 0.095, y_sill - 0.052, y_head + 0.095, -wt - 0.024, -wt + 0.004),
        (op_s0 - 0.105, op_s1 + 0.105, y_head - 0.012, y_head + 0.105, -wt - 0.024, -wt + 0.004),
        (op_s0 - 0.125, op_s1 + 0.125, y_head + 0.105, y_head + 0.138, -wt - 0.036, -wt + 0.004),
    ] {
        plan.add_box(
            &fb,
            PartArgs::new("trim", "frame", ca0, ca1, cy0, cy1, cw0, cw1)
                .edge(front.index)
                .storey(1)
                .bay(garage_bay)
                .meta(m_casing.clone()),
        );
    }
}

/// Option A (`"doelger-tunnel"`): full-front projecting 5-part curved barrel bay window
/// (`4.80 m` wide, `+0.75 m` projection, `0.52..2.58 m` tall parlor sill/head), smooth-shaded
/// curved stucco apron/head & lower corbel soffit, crisp satin-white divided-light wood mullions,
/// upper transom row & double-hung sashes, warm cream interior bay jambs & white casing trim,
/// 2-tier curved stepped cornice molding + flat return, stepped Doelger parapet rising to
/// `6.96 m` peak (`"roof": true`), and flanking deco plaster sconces.
#[allow(clippy::too_many_arguments)]
fn add_doelger_barrel_bay(
    plan: &mut Plan,
    frame: &Frame,
    front: &Edge,
    gb: &BayRecord,
    garage_bay: i64,
    lift: f64,
    storeys: &[crate::elevation::Storey],
    wall_top: f64,
    roof_top: f64,
    tag: &dyn Fn(&str) -> J,
) {
    if storeys.len() < 2 {
        return;
    }
    let bay_opening = plan
        .edges
        .iter()
        .find(|e| e.index == front.index)
        .and_then(|e| e.openings.iter().find(|op| op.storey == 1 && op.bay as i64 == garage_bay && op.type_ == "punched"))
        .cloned();
    strip_opening_fill(plan, front.index, 1, garage_bay);

    let max_allow = frame_allowance(frame).min(allowance_of(front));
    let depth = DOELGER_BARREL_BAY_DEPTH_M.min(max_allow - 0.12).max(0.38);
    let w_bay = DOELGER_BARREL_BAY_W_M.min(gb.width - 0.14).max(2.40);
    let s_mid = (gb.s0 + gb.s1) * 0.5;
    let s0 = (s_mid - w_bay * 0.5).max(0.12);
    let s1 = (s_mid + w_bay * 0.5).min(front.length - 0.12);
    let half = (s1 - s0) * 0.5;
    if !(half >= 1.10) {
        return;
    }
    let s_mid = (s0 + s1) * 0.5;
    let fb = front.basis;
    let st1 = &storeys[1];
    let y_base = lift + st1.y0 - 0.14;
    let y_sill = lift + st1.y0 + DOELGER_BAY_SILL_M;
    let y_head = lift + st1.y0 + DOELGER_BAY_HEAD_M;
    let y_cornice_bot = wall_top - 0.18;
    let y_cornice_top = wall_top + 0.08;
    let smooth_segs = 15usize;
    let smooth_tag = |name: &str, is_roof: bool| {
        let mut m = tag(name);
        set(&mut m, "shade", json!("smooth"));
        if is_roof {
            set(&mut m, "roof", json!(true));
        }
        m
    };

    // 1. Two-step curved lower corbel soffit ledge under the floating barrel bay
    if crate::front_profile::enabled() {
        let under = crate::front_profile::Under { basis: &fb, s: [s0 + 0.25 * half, s1 - 0.25 * half], base_y: y_base, room: max_allow - 0.02 - depth, floor_y: lift + BAY_HEADROOM_M - 0.05 };
        let outline = |grow: f64| barrel_arc_polygon(&fb, s_mid, half, depth, grow, smooth_segs);
        crate::front_profile::draw_bay_foot(plan, &under, &outline, &smooth_tag("barrel-bay-corbel", false));
    } else {
        plan.add_prism(prism_args(
            "bay-sill",
            "trim",
            barrel_arc_polygon(&fb, s_mid, half, depth, -0.07, smooth_segs),
            y_base - 0.10,
            y_base - 0.04,
            smooth_tag("barrel-bay-corbel-low", false),
            None,
        ));
        plan.add_prism(prism_args(
            "bay-sill",
            "trim",
            barrel_arc_polygon(&fb, s_mid, half, depth, 0.03, smooth_segs),
            y_base - 0.04,
            y_base + 0.02,
            smooth_tag("barrel-bay-corbel", false),
            None,
        ));
    }

    // 2. Solid underside structural deck below living floor (`y_base + 0.02 .. y_floor`),
    //    then hollow curved exterior stucco knee wall (`"wall"`) + warm cream interior plaster
    //    liner (`"interiorPlaster"`) up to the projecting satin-white curved window sill shelf.
    let y_floor = lift + st1.y0;
    let has_interior_plaster = plan.materials.contains_key("interiorPlaster");
    if y_floor > y_base + 0.03 {
        plan.add_prism(prism_args(
            "bay",
            "wall",
            barrel_arc_polygon(&fb, s_mid, half, depth, 0.0, smooth_segs),
            y_base + 0.02,
            y_floor,
            smooth_tag("barrel-bay-deck", false),
            None,
        ));
    }
    let y_apron_lo = y_floor.max(y_base + 0.02);
    plan.add_prism(prism_args(
        "bay",
        "wall",
        barrel_arc_ring_polygon(&fb, s_mid, half, depth, 0.0, -0.065, smooth_segs),
        y_apron_lo,
        y_sill - 0.06,
        smooth_tag("barrel-bay-apron", false),
        None,
    ));
    if has_interior_plaster {
        plan.add_prism(prism_args(
            "bay-liner",
            "interiorPlaster",
            barrel_arc_ring_polygon(&fb, s_mid, half, depth, -0.060, -0.105, smooth_segs),
            y_apron_lo,
            y_sill - 0.055,
            smooth_tag("barrel-bay-interior-apron", false),
            None,
        ));
    }
    plan.add_prism(prism_args(
        "bay-sill",
        "frame",
        barrel_arc_ring_polygon(&fb, s_mid, half, depth, 0.045, -0.145, smooth_segs),
        y_sill - 0.055,
        y_sill + 0.004,
        smooth_tag("barrel-bay-window-sill", false),
        None,
    ));
    if has_interior_plaster && y_sill - 0.125 > y_apron_lo + 0.04 {
        plan.add_prism(prism_args(
            "trim",
            "frame",
            barrel_arc_ring_polygon(&fb, s_mid, half, depth, -0.095, -0.122, smooth_segs),
            y_sill - 0.125,
            y_sill - 0.055,
            smooth_tag("barrel-bay-interior-apron-trim", false),
            None,
        ));
    }

    // 3. 5-part curved barrel bay windows: 5 crisp angled `Shape::Box` panes (`glass-clear`,
    //    `meta.part = "barrel-bay-glass"`, `faces = 1` single outward quad to avoid 6x overdraw
    //    in `water_and_glass` while preserving `enterable_plans.rs` `bay_glass_facets` harvesting)
    //    + 6 satin-white structural mullions, double-hung sash frames, upper transom bar &
    //    classic 1940s SF Doelger divided-light wood mullions (`barrel-bay-mullion`).
    let stations = barrel_arc_stations(&fb, s_mid, half, depth, 0.0, 5);
    let mut m_glass = tag("barrel-bay-glass");
    set(&mut m_glass, "faces", json!(1));
    let m_trim = tag("barrel-bay-frame");
    let m_mullion = tag("barrel-bay-mullion");

    // 6 vertical structural mullions at each station along the bow (averaged adjacent facet normals)
    let facet_normals: Vec<[f64; 2]> = (0..5)
        .map(|f| facet_basis(stations[f].2, stations[f + 1].2, fb.n).map_or(fb.n, |(b, _)| b.n))
        .collect();
    for (si, &(_, _, mp)) in stations.iter().enumerate() {
        let mut rdx = 0.0;
        let mut rdz = 0.0;
        if si > 0 {
            rdx += facet_normals[si - 1][0];
            rdz += facet_normals[si - 1][1];
        }
        if si < 5 {
            rdx += facet_normals[si][0];
            rdz += facet_normals[si][1];
        }
        let rlen = rdx.hypot(rdz).max(1e-6);
        rdx /= rlen;
        rdz /= rlen;
        let tangent = [-rdz, rdx];
        let mb = Basis { origin: [mp.x, mp.z], u: tangent, n: [rdx, rdz] };
        plan.add_box(
            &mb,
            PartArgs::new("mullion", "frame", -0.040, 0.040, y_sill, y_head + 0.045, -0.048, 0.044)
                .edge(front.index)
                .storey(1)
                .bay(garage_bay)
                .meta(m_mullion.clone()),
        );
    }

    let y_transom = y_head - 0.44;
    let y_mid = y_sill + (y_transom - y_sill) * 0.52;
    for f in 0..5 {
        let a = stations[f].2;
        let b = stations[f + 1].2;
        let Some((basis, len)) = facet_basis(a, b, fb.n) else { continue };
        let margin = 0.034;
        let p0 = margin;
        let p1 = len - margin;
        if !(p1 - p0 > 0.25) {
            continue;
        }
        let fw = 0.052;
        // (a walk-in's open bay) the pane runs under the mullions, sill and head: inset from them
        // it left slots 2 cm wide that the eye and the street's light came through
        let (g0, g1, gy0, gy1) = if open_bay_windows() { (p0 - 0.006, p1 + 0.006, y_sill, y_head) } else { (p0 + fw * 0.5, p1 - fw * 0.5, y_sill + fw * 0.5, y_head - fw * 0.5) };
        // Clear planar glass pane (harvested by `enterable_plans.rs` `bay_glass_facets`)
        plan.add_box(
            &basis,
            PartArgs::new("glass", "glass", g0, g1, gy0, gy1, -0.022, -0.010)
                .edge(front.index)
                .storey(1)
                .bay(garage_bay)
                .shadow(false)
                .meta(m_glass.clone()),
        );
        // Satin-white sash perimeter frame
        for (a0, a1, q0, q1) in [
            (p0, p0 + fw, y_sill, y_head),
            (p1 - fw, p1, y_sill, y_head),
            (p0, p1, y_head - fw, y_head),
            (p0, p1, y_sill, y_sill + fw),
        ] {
            plan.add_box(
                &basis,
                PartArgs::new("frame", "frame", a0, a1, q0, q1, -0.036, 0.026)
                    .edge(front.index)
                    .storey(1)
                    .bay(garage_bay)
                    .meta(m_trim.clone()),
            );
        }
        // Crisp 4.5 cm painted-white upper transom bar across all 5 curved bay facets
        plan.add_box(
            &basis,
            PartArgs::new("mullion", "frame", p0 + fw * 0.4, p1 - fw * 0.4, y_transom - 0.0225, y_transom + 0.0225, -0.034, 0.024)
                .edge(front.index)
                .storey(1)
                .bay(garage_bay)
                .meta(m_mullion.clone()),
        );
        // Divided-light upper transom vertical muntin (4.0 cm wide) on every facet
        let pm = (p0 + p1) * 0.5;
        plan.add_box(
            &basis,
            PartArgs::new("mullion", "frame", pm - 0.020, pm + 0.020, y_transom, y_head - fw * 0.5, -0.026, 0.018)
                .edge(front.index)
                .storey(1)
                .bay(garage_bay)
                .meta(m_mullion.clone()),
        );
        // Classic 4.4 cm horizontal double-hung meeting rail
        plan.add_box(
            &basis,
            PartArgs::new("mullion", "frame", p0 + fw * 0.4, p1 - fw * 0.4, y_mid - 0.022, y_mid + 0.022, -0.032, 0.022)
                .edge(front.index)
                .storey(1)
                .bay(garage_bay)
                .meta(m_mullion.clone()),
        );
        // Classic 1940s SF Doelger upper-sash divided-light vertical muntin on flanking facets
        // (`f = 0, 1, 3, 4`), leaving the grand central picture pane (`f = 2`) open below its transom.
        if f != 2 {
            plan.add_box(
                &basis,
                PartArgs::new("mullion", "frame", pm - 0.020, pm + 0.020, y_mid, y_transom, -0.024, 0.016)
                    .edge(front.index)
                    .storey(1)
                    .bay(garage_bay)
                    .meta(m_mullion.clone()),
            );
        }
    }

    // 3b. Line ALL interior faces of the front-wall bay recess (left jamb, right jamb, head soffit,
    //     lower apron) with warm cream `"interiorPlaster"` + crisp white interior casing & sill stool.
    let (op_s0, op_s1) = bay_opening.as_ref().map(|op| (op.s0, op.s1)).unwrap_or((s0 + 0.05, s1 - 0.05));
    add_doelger_bay_interior_jambs(plan, front, garage_bay, op_s0, op_s1, y_floor, y_sill, y_head, tag);

    // 4. Curved stucco head spandrel (`y_head .. y_cornice_bot`) + head drip trim +
    //    warm cream interior plaster head liner so zero exterior stucco shows inside living room.
    plan.add_prism(prism_args(
        "bay-head",
        "frame",
        barrel_arc_ring_polygon(&fb, s_mid, half, depth, 0.035, -0.115, smooth_segs),
        y_head,
        y_head + 0.048,
        smooth_tag("barrel-bay-head-trim", false),
        None,
    ));
    plan.add_prism(prism_args(
        "bay",
        "wall",
        barrel_arc_ring_polygon(&fb, s_mid, half, depth, 0.0, -0.065, smooth_segs),
        y_head + 0.048,
        y_cornice_bot,
        smooth_tag("barrel-bay-head", false),
        None,
    ));
    if has_interior_plaster {
        plan.add_prism(prism_args(
            "bay-liner",
            "interiorPlaster",
            barrel_arc_ring_polygon(&fb, s_mid, half, depth, -0.060, -0.105, smooth_segs),
            y_head + 0.035,
            (lift + st1.y1).max(y_cornice_bot),
            smooth_tag("barrel-bay-interior-head", false),
            None,
        ));
    }

    // 5. 2-tier curved stepped white cornice molding + flat return across the entry bay
    let crown_grow = 0.105f64.min((max_allow - 0.02 - depth).max(0.05));
    plan.add_prism(prism_args(
        "cornice",
        "frame",
        barrel_arc_polygon(&fb, s_mid, half, depth, crown_grow * 0.45, smooth_segs),
        y_cornice_bot,
        y_cornice_bot + 0.11,
        smooth_tag("barrel-bay-cornice-low", false),
        None,
    ));
    plan.add_prism(prism_args(
        "cornice",
        "frame",
        barrel_arc_polygon(&fb, s_mid, half, depth, crown_grow, smooth_segs),
        y_cornice_bot + 0.11,
        y_cornice_top,
        smooth_tag("barrel-bay-cornice", false),
        None,
    ));
    let flat_proj = crown_grow.min(allowance_of(front) - 0.04).max(0.05);
    for (a, b) in [(0.0, s0 + 0.04), (s1 - 0.04, front.length)] {
        if b - a > 0.18 {
            let prof = trim_profile_d("stepped", flat_proj, y_cornice_top - y_cornice_bot, y_cornice_bot);
            plan.add_profile(&fb, PartArgs::profile("cornice", "frame", a, b, prof).edge(front.index).meta(tag("doelger-cornice-return")));
        }
    }

    // 6. Curved barrel parapet rising to shoulder `roof_top`, plus stepped Doelger parapet
    //    crown peaking at `lift + 6.75 m` (matching `sf-building-ds91422` LiDAR 6.77 m)
    //    with curved cast-stone coping cap (`"roof": true` so Clamp allows above `roof_top`).
    if roof_top > y_cornice_top + 0.02 {
        plan.add_prism(prism_args(
            "bay-parapet",
            "wall",
            barrel_arc_polygon(&fb, s_mid, half, depth, 0.0, smooth_segs),
            y_cornice_top,
            roof_top,
            smooth_tag("barrel-bay-parapet", false),
            None,
        ));
    }
    let y_peak = (lift + DOELGER_PARAPET_PEAK_M).max(roof_top + 0.18);
    let crest_half = (half * 0.80).max(0.90);
    let crest_depth = depth * (crest_half / half).min(0.95);
    plan.add_prism(prism_args(
        "bay-parapet",
        "wall",
        barrel_arc_polygon(&fb, s_mid, crest_half, crest_depth, 0.0, smooth_segs),
        roof_top - 0.02,
        y_peak,
        smooth_tag("doelger-stepped-parapet", true),
        None,
    ));
    plan.add_prism(prism_args(
        "coping",
        "coping",
        barrel_arc_polygon(&fb, s_mid, crest_half, crest_depth, 0.035, smooth_segs),
        y_peak,
        y_peak + 0.055,
        smooth_tag("doelger-parapet-coping", true),
        None,
    ));
    // Lower shoulder curved coping along the outer barrel parapet flanks
    plan.add_prism(prism_args(
        "coping",
        "coping",
        barrel_arc_polygon(&fb, s_mid, half, depth, 0.035, smooth_segs),
        roof_top - 0.01,
        roof_top + 0.055,
        smooth_tag("barrel-bay-coping", true),
        None,
    ));

    // 7. Flanking sculpted deco plaster sconces / wall medallions on piers beside the barrel bay
    let sc_y = y_sill + (y_head - y_sill) * 0.54;
    let pier_centers: Vec<f64> = [
        (s0 >= 0.30).then_some((s0 * 0.5).max(0.15)),
        (front.length - s1 >= 0.30).then_some((s1 + 0.24).min(front.length - 0.15)),
    ]
    .into_iter()
    .flatten()
    .collect();
    for sc in pier_centers {
        let mut sm = tag("doelger-plaster-sconce");
        set(&mut sm, "lod", json!(0));
        plan.add_box(&fb, PartArgs::new("ornament", "trim", sc - 0.085, sc + 0.085, sc_y - 0.18, sc_y + 0.18, -0.005, 0.032).edge(front.index).storey(1).meta(sm.clone()));
        plan.add_box(&fb, PartArgs::new("ornament", "trim", sc - 0.055, sc + 0.055, sc_y - 0.23, sc_y + 0.23, 0.010, 0.044).edge(front.index).storey(1).meta(sm));
    }
}

/// Option A (`"doelger-tunnel"`): delicate wrought-iron Juliette balcony grille on the
/// secondary Storey 1 living-room street window above the arched tunnel portal.
fn add_doelger_juliette_grille(plan: &mut Plan, front: &Edge, op: &OpeningRecord, entry_bay: i64, fit: &dyn Fn(f64) -> f64, tag: &dyn Fn(&str) -> J) {
    let sa = op.s0 - 0.06;
    let sb = op.s1 + 0.06;
    let d = fit(0.16);
    let yb = op.y0 + 0.02;
    let yt = (op.y0 + 0.62).min(op.y1 - 0.45);
    if !(sb - sa > 0.55 && yt - yb > 0.35) {
        return;
    }
    let fb = front.basis;
    let mut jm = tag("doelger-juliette");
    set(&mut jm, "pbr", json!("metallic"));
    // Matching white window head molding & projecting sill
    plan.add_box(&fb, PartArgs::new("sill", "frame", sa - 0.03, sb + 0.03, op.y0 - 0.06, op.y0, -0.02, fit(0.11)).edge(front.index).storey(1).bay(entry_bay).meta(tag("juliette-sill")));
    plan.add_box(&fb, PartArgs::new("window-head", "frame", sa - 0.03, sb + 0.03, op.y1, op.y1 + 0.065, -0.02, fit(0.08)).edge(front.index).storey(1).bay(entry_bay).meta(tag("juliette-head")));
    // Top & bottom iron rails + wall return brackets
    plan.add_box(&fb, PartArgs::new("balconette", "iron", sa, sb, yb, yb + 0.032, d - 0.032, d).edge(front.index).storey(1).bay(entry_bay).meta(jm.clone()));
    plan.add_box(&fb, PartArgs::new("balconette", "iron", sa, sb, yt - 0.032, yt, d - 0.032, d).edge(front.index).storey(1).bay(entry_bay).meta(jm.clone()));
    for sx in [sa, sb - 0.028] {
        plan.add_box(&fb, PartArgs::new("balconette", "iron", sx, sx + 0.028, yb, yt, d - 0.028, d).edge(front.index).storey(1).bay(entry_bay).meta(jm.clone()));
        plan.add_box(&fb, PartArgs::new("balconette", "iron", sx, sx + 0.028, yb, yb + 0.032, -0.01, d).edge(front.index).storey(1).bay(entry_bay).meta(jm.clone()));
        plan.add_box(&fb, PartArgs::new("balconette", "iron", sx, sx + 0.028, yt - 0.032, yt, -0.01, d).edge(front.index).storey(1).bay(entry_bay).meta(jm.clone()));
    }
    let bars = 4f64.max(10f64.min(js_round((sb - sa) / 0.115) - 1.0)) as i64;
    for k in 1..=bars {
        let sx = sa + ((sb - sa) * k as f64) / (bars + 1) as f64;
        plan.add_box(
            &fb,
            PartArgs::new("slat", "iron", sx - 0.010, sx + 0.010, yb + 0.028, yt - 0.028, d - 0.024, d - 0.004)
                .edge(front.index)
                .storey(1)
                .bay(entry_bay)
                .shadow(false)
                .meta(jm.clone()),
        );
    }
    // Delicate central diamond motif in the grille
    let sm = (sa + sb) * 0.5;
    let ym = (yb + yt) * 0.5;
    let dr = 0.085;
    plan.add_plate(
        &fb,
        plate_args("balconette", "iron", Some(front.index), vec![[sm, ym + dr], [sm + dr, ym], [sm, ym - dr], [sm - dr, ym]], d - 0.024, d - 0.004, Some(jm)),
    );
}

/// Option B (`"sunset-open-stair"`): wide `1.52 m` two-tone speckled terrazzo exterior steps
/// climbing straight from the sidewalk between stepped stucco cheek walls into a segmental
/// arched top alcove with ceiling brass lantern and recessed heritage-red speakeasy door.
#[allow(clippy::too_many_arguments)]
fn add_sunset_open_stair_alcove(
    plan: &mut Plan,
    front: &Edge,
    entry: &OpeningRecord,
    entry_bay: i64,
    stair: &J,
    wall_top: f64,
    draw_steps: bool,
    allowance: f64,
    tag: &dyn Fn(&str) -> J,
) {
    let risers = stair.num("risers");
    let riser = stair.num("riser");
    let tread = stair.num("tread");
    let depth = stair.num("depth");
    let rise = stair.num("rise");
    let basis = front.basis;
    let ei = front.index;
    let wt = plan.envelope.wall_thickness;
    let base = entry.y0;
    let top = base + rise;
    let door = stair_door();
    let alcove_top = (top + door + 0.42).min(wall_top - 0.30);

    // Strip elevation.rs's ground-floor door & low porch ceiling (Option B climbs open into the tall alcove!)
    let mine = |p: &Part| p.edge == Some(ei) && p.storey == Some(0) && p.bay == Some(entry_bay);
    plan.parts.retain(|p| {
        !(mine(p)
            && (["door-leaf", "door-frame", "transom-glass", "threshold"].contains(&p.kind.as_str())
                || (p.kind == "recess" && p.y0 >= entry.y1 - 1e-3)))
    });

    // Carve the front facade wall above the ground entrance (`[entry.s0, entry.s1] x [entry.y1 - 0.05, alcove_top]`)
    // so the open terrazzo stair climbs straight into a full-height segmental arched alcove.
    let mut carved: Vec<Part> = vec![];
    let carve_y0 = entry.y1 - 0.05;
    plan.parts.retain(|p| {
        let hits = p.edge == Some(ei)
            && p.kind == "wall"
            && p.is_box()
            && p.s0 < entry.s1 - 0.01
            && p.s1 > entry.s0 + 0.01
            && p.y0 < alcove_top - 0.01
            && p.y1 > carve_y0 + 0.01;
        if !hits {
            return true;
        }
        let ov_s0 = p.s0.max(entry.s0);
        let ov_s1 = p.s1.min(entry.s1);
        if p.s0 < entry.s0 - 0.01 {
            let mut a = p.clone();
            a.s1 = entry.s0;
            carved.push(a);
        }
        if p.s1 > entry.s1 + 0.01 {
            let mut a = p.clone();
            a.s0 = entry.s1;
            carved.push(a);
        }
        if p.y0 < carve_y0 - 0.01 {
            let mut a = p.clone();
            a.s0 = ov_s0;
            a.s1 = ov_s1;
            a.y1 = carve_y0;
            carved.push(a);
        }
        if p.y1 > alcove_top + 0.01 {
            let mut a = p.clone();
            a.s0 = ov_s0;
            a.s1 = ov_s1;
            a.y0 = alcove_top;
            carved.push(a);
        }
        false
    });
    plan.parts.extend(carved);

    // Segmental arched top alcove head (`rise = 0.24 m`)
    arch_infill(plan, front, entry.s0, entry.s1, alcove_top, 0.24, -wt, 0.005, tag("alcove-arch"), 10);

    // Full-height side enclosing walls, high alcove ceiling soffit, and back head wall
    let cheek = 0.12;
    plan.add_box(&basis, PartArgs::new("recess", "recess", entry.s0 - cheek, entry.s0, entry.y1, alcove_top + 0.14, -depth - 0.10, -wt).edge(ei).meta(tag("alcove-wall")));
    plan.add_box(&basis, PartArgs::new("recess", "recess", entry.s1, entry.s1 + cheek, entry.y1, alcove_top + 0.14, -depth - 0.10, -wt).edge(ei).meta(tag("alcove-wall")));
    plan.add_box(&basis, PartArgs::new("recess", "recess", entry.s0 - cheek, entry.s1 + cheek, alcove_top, alcove_top + 0.14, -depth - 0.10, -0.02).edge(ei).meta(tag("alcove-soffit")));
    plan.add_box(&basis, PartArgs::new("recess", "recess", entry.s0, entry.s1, top + door, alcove_top + 0.14, -depth - 0.10, -depth + 0.02).edge(ei).storey(0).bay(entry_bay).meta(tag("alcove-head")));

    // Wide 1.52 m two-tone speckled terrazzo exterior steps climbing straight from the sidewalk
    let feet = crate::typology::wall_feet();
    let step_inset = 0.004;
    let first_reach = 0.06f64.min((allowance - 0.06).max(0.0));
    let mut k = 1.0;
    while draw_steps && k <= risers {
        let first = k == 1.0;
        let step_feet = first && feet;
        let step_y0 = if step_feet {
            base - crate::typology::WALL_FOOT_BELOW_FLOOR_M
        } else {
            base + (k - 1.0) * riser - if first { 0.02 } else { 0.0 }
        };
        let mut sm = tag("sunset-open-stair");
        if step_feet {
            set(&mut sm, "belowFloor", json!(true));
        }
        let w1 = if first { first_reach } else { -(k - 1.0) * tread };
        plan.add_box(
            &basis,
            PartArgs::new("stoop-step", "terrazzo", entry.s0 + step_inset, entry.s1 - step_inset, step_y0, base + k * riser, -depth, w1)
                .edge(ei)
                .storey(0)
                .bay(entry_bay)
                .meta(sm),
        );
        k += 1.0;
    }

    // Stepped stucco cheek walls projecting toward the sidewalk with cast-stone coping caps
    // (preserves `wall_feet()` / `belowFloor` grounding on hillside slopes!)
    let cheek_out = 0.26f64.min((allowance - 0.06).max(0.10));
    let cheek_y0 = if feet { base - crate::typology::WALL_FOOT_BELOW_FLOOR_M } else { base - 0.08 };
    let mut cm = tag("sunset-cheek-wall");
    if feet {
        set(&mut cm, "belowFloor", json!(true));
    }
    for (cs0, cs1) in [(entry.s0 - 0.16, entry.s0), (entry.s1, entry.s1 + 0.16)] {
        if cs0 < -0.02 || cs1 > front.length + 0.02 || crate::front_profile::enabled() {
            continue;
        }
        // Lower sidewalk pier step
        plan.add_box(&basis, PartArgs::new("stoop-cheek", "wall", cs0, cs1, cheek_y0, base + 0.62, cheek_out * 0.45, cheek_out).edge(ei).meta(cm.clone()));
        plan.add_box(&basis, PartArgs::new("stoop-cheek", "trim", cs0 - 0.015, cs1 + 0.015, base + 0.62, base + 0.665, cheek_out * 0.45 - 0.015, cheek_out + 0.02).edge(ei).meta(tag("sunset-cheek-cap")));
        // Upper stepped cheek pier meeting the stucco facade
        plan.add_box(&basis, PartArgs::new("stoop-cheek", "wall", cs0, cs1, cheek_y0, base + 1.06, -0.04, cheek_out * 0.48).edge(ei).meta(cm.clone()));
        plan.add_box(&basis, PartArgs::new("stoop-cheek", "trim", cs0 - 0.015, cs1 + 0.015, base + 1.06, base + 1.105, -0.04, cheek_out * 0.48 + 0.02).edge(ei).meta(tag("sunset-cheek-cap")));
    }

    // Alcove ceiling brass lantern centered over the top terrazzo landing
    let sc = (entry.s0 + entry.s1) * 0.5;
    let wc = (-depth + 0.48).min(-0.45);
    let lm = tag("alcove-lantern");
    plan.add_box(&basis, PartArgs::new("vestibule-lantern", "brass", sc - 0.06, sc + 0.06, alcove_top - 0.028, alcove_top, wc - 0.06, wc + 0.06).edge(ei).shadow(false).meta(lm.clone()));
    plan.add_box(&basis, PartArgs::new("vestibule-lantern", "brass", sc - 0.014, sc + 0.014, alcove_top - 0.14, alcove_top - 0.028, wc - 0.014, wc + 0.014).edge(ei).shadow(false).meta(lm.clone()));
    plan.add_box(&basis, PartArgs::new("vestibule-lantern", "lanternLens", sc - 0.075, sc + 0.075, alcove_top - 0.32, alcove_top - 0.14, wc - 0.075, wc + 0.075).edge(ei).shadow(false).meta(lm.clone()));
    plan.add_box(&basis, PartArgs::new("vestibule-lantern", "brass", sc - 0.085, sc + 0.085, alcove_top - 0.345, alcove_top - 0.32, wc - 0.085, wc + 0.085).edge(ei).shadow(false).meta(lm));

    // Recessed heritage-red speakeasy front door (`wood-siding@842b24`) with satin-white framing
    let fw = ENTRY_FRAME_M;
    let w_leaf = -depth;
    let span = entry.s1 - entry.s0;
    let leaf_w = 0.96f64.min((span - 2.0 * fw - 0.02).max(0.78));
    let mid_s = (entry.s0 + entry.s1) * 0.5;
    let leaf_s0 = mid_s - leaf_w * 0.5;
    let leaf_s1 = mid_s + leaf_w * 0.5;
    for (s0, s1, y0, y1) in [
        (entry.s0, leaf_s0, top, top + door),
        (leaf_s1, entry.s1, top, top + door),
        (entry.s0, entry.s1, top + door - fw, top + door),
    ] {
        plan.add_box(&basis, PartArgs::new("door-frame", "frame", s0, s1, y0, y1, w_leaf - 0.05, w_leaf + 0.05).edge(ei).storey(0).bay(entry_bay));
    }
    plan.add_box(
        &basis,
        PartArgs::new("door-leaf", "door", leaf_s0 + leaf_gap(), leaf_s1 - leaf_gap(), top + 0.02, top + door - fw - 0.01, w_leaf - 0.02, w_leaf + 0.02)
            .edge(ei)
            .storey(0)
            .bay(entry_bay)
            .meta(json!({ "aperture": entry.id, "leaf": 0, "hinge": { "s": leaf_s0, "w": w_leaf }, "glazed": false })),
    );
    if let Some(ap) = plan.apertures.iter_mut().find(|a| a.s("id") == Some(entry.id.as_str())) {
        set(ap, "stoop", json!({ "risers": risers, "riser": riser }));
    }
}

/// Option B (`"sunset-open-stair"`): 3-part canted projecting bay window (`5.00 m` wide,
/// `+0.65 m` projection, `0.55..2.35 m` sill/head), open walk-in glazing (`meta.part =
/// "canted-bay-window"`), satin-white sash frames, cornice molding, and stepped parapet
/// crest (when not topped by a clay-tile false mansard or pitched roof).
#[allow(clippy::too_many_arguments)]
fn add_doelger_canted_bay(
    plan: &mut Plan,
    frame: &Frame,
    front: &Edge,
    gb: &BayRecord,
    garage_bay: i64,
    lift: f64,
    storeys: &[crate::elevation::Storey],
    wall_top: f64,
    roof_top: f64,
    has_pent: bool,
    pitched: bool,
    tag: &dyn Fn(&str) -> J,
) {
    if storeys.len() < 2 {
        return;
    }
    let bay_opening = plan
        .edges
        .iter()
        .find(|e| e.index == front.index)
        .and_then(|e| e.openings.iter().find(|op| op.storey == 1 && op.bay as i64 == garage_bay && op.type_ == "punched"))
        .cloned();
    strip_opening_fill(plan, front.index, 1, garage_bay);

    let max_allow = frame_allowance(frame).min(allowance_of(front));
    let depth = DOELGER_CANTED_BAY_DEPTH_M.min(max_allow - 0.10).max(0.36);
    let w_bay = DOELGER_CANTED_BAY_W_M.min(gb.width - 0.12).max(2.40);
    let s_mid = (gb.s0 + gb.s1) * 0.5;
    let b0 = (s_mid - w_bay * 0.5).max(0.10);
    let b1 = (s_mid + w_bay * 0.5).min(front.length - 0.10);
    let splay = (depth * 0.80).min((b1 - b0) * 0.24);
    let f0 = b0 + splay;
    let f1 = b1 - splay;
    if !(f1 - f0 > 0.90) {
        return;
    }

    let fb = front.basis;
    let st1 = &storeys[1];
    let y_floor = lift + st1.y0;
    let y_base = lift + st1.y0 - 0.14;
    let y_sill = lift + st1.y0 + DOELGER_BAY_SILL_M;
    let y_head = lift + st1.y0 + DOELGER_BAY_HEAD_M;
    let (op_s0, op_s1) = bay_opening.as_ref().map(|op| (op.s0, op.s1)).unwrap_or((b0 + 0.05, b1 - 0.05));
    add_doelger_bay_interior_jambs(plan, front, garage_bay, op_s0, op_s1, y_floor, y_sill, y_head, tag);
    let outline = |grow: f64| {
        vec![
            on_edge(&fb, b0 - grow, -0.06),
            on_edge(&fb, f0 - grow * 0.4, depth + grow),
            on_edge(&fb, f1 + grow * 0.4, depth + grow),
            on_edge(&fb, b1 + grow, -0.06),
        ]
    };

    if crate::front_profile::enabled() {
        let under = crate::front_profile::Under { basis: &fb, s: [f0, f1], base_y: y_base, room: max_allow - 0.02 - depth, floor_y: lift + BAY_HEADROOM_M - 0.05 };
        crate::front_profile::draw_bay_foot(plan, &under, &outline, &tag("canted-bay-sill"));
    } else {
        plan.add_prism(prism_args("bay-sill", "trim", outline(0.035), y_base - 0.08, y_base + 0.02, tag("canted-bay-sill"), None));
    }
    plan.add_prism(prism_args("bay", "wall", outline(0.0), y_base + 0.02, y_sill - 0.055, tag("canted-bay-apron"), None));
    plan.add_prism(prism_args("bay-sill", "frame", outline(0.045), y_sill - 0.055, y_sill, tag("canted-bay-window-sill"), None));
    plan.add_prism(prism_args("bay", "wall", outline(0.0), y_head, wall_top, tag("canted-bay-head"), None));
    let crown_grow = 0.085f64.min((max_allow - 0.02 - depth).max(0.04));
    plan.add_prism(prism_args("cornice", "frame", outline(crown_grow), wall_top - 0.14, wall_top + 0.04, tag("canted-bay-cornice"), None));

    // 3 angled window facets (`0 = left splay`, `1 = center picture`, `2 = right splay`)
    let corners = [on_edge(&fb, b0, 0.0), on_edge(&fb, f0, depth), on_edge(&fb, f1, depth), on_edge(&fb, b1, 0.0)];
    let m_win = tag("canted-bay-window");
    let mut m_win_gl = m_win.clone();
    set(&mut m_win_gl, "faces", json!(1));
    for f in 0..3 {
        let Some((basis, len)) = facet_basis(corners[f], corners[f + 1], fb.n) else { continue };
        let margin = if f == 1 { 0.10 } else { 0.08 };
        let p0 = margin;
        let p1 = len - margin;
        if !(p1 - p0 > 0.35) {
            continue;
        }
        let fw = 0.060;
        // Seat canted-bay glass cleanly `+0.020 m` proud of the bay face with `faces: 1`
        // (single outward quad) so zero backing geometry z-fights or overdraws `water_and_glass`.
        plan.add_box(
            &basis,
            PartArgs::new("glass", "glass", p0 + fw * 0.5, p1 - fw * 0.5, y_sill + fw * 0.5, y_head - fw * 0.5, 0.008, 0.020)
                .edge(front.index)
                .storey(1)
                .bay(garage_bay)
                .shadow(false)
                .meta(m_win_gl.clone()),
        );
        // the jambs run to the facet's ends: they are the bay's corner posts
        for (a0, a1, q0, q1) in [
            (0.0, p0 + fw, y_sill, y_head),
            (p1 - fw, len, y_sill, y_head),
            (p0, p1, y_head - fw, y_head),
            (p0, p1, y_sill, y_sill + fw),
        ] {
            plan.add_box(&basis, PartArgs::new("frame", "frame", a0, a1, q0, q1, -0.018, 0.046).edge(front.index).storey(1).bay(garage_bay).meta(m_win.clone()));
        }
        let y_mid = y_sill + (y_head - y_sill) * 0.54;
        plan.add_box(
            &basis,
            PartArgs::new("mullion", "frame", p0 + fw * 0.5, p1 - fw * 0.5, y_mid - 0.018, y_mid + 0.018, -0.010, 0.036)
                .edge(front.index)
                .storey(1)
                .bay(garage_bay)
                .meta(m_win.clone()),
        );
        if f == 1 {
            for t in [0.28, 0.72] {
                let mm = p0 + (p1 - p0) * t;
                plan.add_box(&basis, PartArgs::new("mullion", "frame", mm - 0.034, mm + 0.034, y_sill, y_head, -0.014, 0.050).edge(front.index).storey(1).bay(garage_bay).meta(m_win.clone()));
            }
        }
        plan.add_box(&basis, PartArgs::new("window-head", "frame", p0 - 0.04, p1 + 0.04, y_head, y_head + 0.055, -0.008, 0.064).edge(front.index).storey(1).bay(garage_bay).meta(m_win.clone()));
    }

    // Flat-roof Option B without clay-tile false mansard gets a stepped parapet crest over the canted bay
    if !has_pent && !pitched {
        let mut rm = tag("sunset-stepped-parapet");
        set(&mut rm, "roof", json!(true));
        let y_peak = roof_top + 0.20;
        plan.add_prism(prism_args("bay-parapet", "wall", outline(0.0), wall_top, roof_top, tag("canted-bay-parapet"), None));
        plan.add_box(&fb, PartArgs::new("parapet", "wall", b0 + 0.25, b1 - 0.25, roof_top - 0.02, y_peak, -0.24, 0.02).edge(front.index).meta(rm.clone()));
        plan.add_box(&fb, PartArgs::new("coping", "coping", b0 + 0.21, b1 - 0.21, y_peak, y_peak + 0.055, -0.27, 0.055).edge(front.index).meta(rm));
    }
}

/// Both Option A & Option B: recess the paneled `2.70 x 2.18 m` garage door `0.40 m` deep
/// inside the stucco reveal and equip the top section with sunburst / divided glass lites
/// (`glass-clear`, `storey = Some(0)` so `eo-render/src/kit.rs` strips them cleanly when
/// `furnished_building` animates the hero garage door).
fn recess_doelger_garage(plan: &mut Plan, front: &Edge, g: &OpeningRecord, garage_bay: i64, tag: &dyn Fn(&str) -> J) {
    let target_w = -DOELGER_GARAGE_RECESS_M;
    let cur_w = plan
        .parts
        .iter()
        .find(|p| p.kind == "roller-door" && p.meta.s("opening") == Some(g.id.as_str()))
        .map(|p| (p.w0 + p.w1) * 0.5)
        .unwrap_or(-0.24);
    let dw = target_w - cur_w;
    let mut has_recess = false;
    let mut has_lites = false;
    for p in plan.parts.iter_mut() {
        if p.edge != Some(front.index) || p.storey != Some(0) || p.bay != Some(garage_bay) {
            continue;
        }
        match p.kind.as_str() {
            "roller-door" | "roller-slat" | "roller-guide" | "door-handle" => {
                p.w0 += dw;
                p.w1 += dw;
            }
            "glass" | "frame" => {
                if p.s0 >= g.s0 - 0.05 && p.s1 <= g.s1 + 0.05 && p.y0 >= g.y0 - 0.05 && p.y1 <= g.y1 + 0.05 {
                    p.w0 += dw;
                    p.w1 += dw;
                    if p.kind == "glass" {
                        has_lites = true;
                    }
                }
            }
            "recess" => {
                has_recess = true;
                p.w0 = target_w - 0.04;
                p.w1 = -0.005;
            }
            _ => {}
        }
    }
    let fb = front.basis;
    if !has_recess {
        let rev = 0.06;
        plan.add_box(&fb, PartArgs::new("recess", "recess", g.s0, g.s0 + rev, g.y0, g.y1, target_w - 0.04, -0.005).edge(front.index).storey(0).bay(garage_bay).meta(tag("garage-reveal")));
        plan.add_box(&fb, PartArgs::new("recess", "recess", g.s1 - rev, g.s1, g.y0, g.y1, target_w - 0.04, -0.005).edge(front.index).storey(0).bay(garage_bay).meta(tag("garage-reveal")));
        plan.add_box(&fb, PartArgs::new("recess", "recess", g.s0, g.s1, g.y1 - rev, g.y1, target_w - 0.04, -0.005).edge(front.index).storey(0).bay(garage_bay).meta(tag("garage-reveal")));
    }

    // Ensure top transom divided / sunburst glass lites (`glass-clear`) on the recessed garage door:
    // emit one merged `faces: 1` `lod: 0` glass band behind the 4 muntin frames (2 tris near, 0 mid)
    // instead of 4 separate 6-face glass boxes (48 tris near & mid in `water_and_glass`).
    let rail = 0.08;
    let ds0 = g.s0 + rail + 0.05;
    let ds1 = g.s1 - rail - 0.05;
    let dw_span = ds1 - ds0;
    let lite_y1 = g.y1 - 0.14;
    let lite_y0 = (lite_y1 - 0.30).max(g.y0 + 1.45);
    if dw_span >= 1.4 && lite_y1 - lite_y0 >= 0.20 {
        let cols = if dw_span >= 2.2 { 4usize } else { 3usize };
        let cw = dw_span / cols as f64;
        let mut gm = tag("garage-lites");
        set(&mut gm, "lod", json!(0));
        let mut gm_gl = gm.clone();
        set(&mut gm_gl, "faces", json!(1));
        if !has_lites {
            plan.add_box(
                &fb,
                PartArgs::new("glass", "glass", ds0 + 0.06, ds1 - 0.06, lite_y0, lite_y1, target_w + 0.022, target_w + 0.030)
                    .edge(front.index)
                    .storey(0)
                    .bay(garage_bay)
                    .shadow(false)
                    .meta(gm_gl),
            );
        }
        for ci in 0..cols {
            let ls0 = ds0 + ci as f64 * cw + 0.06;
            let ls1 = ds0 + (ci + 1) as f64 * cw - 0.06;
            if ls1 - ls0 < 0.18 {
                continue;
            }
            if !has_lites {
                for [s0, s1, y0, y1] in crate::elevation::lite_rails(ls0, ls1, lite_y0, lite_y1) {
                    plan.add_box(&fb, PartArgs::new("frame", "frame", s0, s1, y0, y1, target_w + 0.015, target_w + 0.048).edge(front.index).storey(0).bay(garage_bay).shadow(false).meta(gm.clone()));
                }
            }
            // Crisp vertical muntin dividing each top lite into classic 1940s sunburst / divided panes
            let lm = (ls0 + ls1) * 0.5;
            plan.add_box(&fb, PartArgs::new("frame", "frame", lm - 0.012, lm + 0.012, lite_y0, lite_y1, target_w + 0.026, target_w + 0.048).edge(front.index).storey(0).bay(garage_bay).shadow(false).meta(gm.clone()));
        }
    }
}

/// `addStuccoRowDetail(plan, frame, spec)`.
pub fn detail(plan: &mut Plan, frame: &Frame, spec: &J) {
    let Some(meta) = spec.get_nn("archetype").filter(|m| truthy(Some(m))).cloned() else { return };
    let Some(front) = frame.edge_for_role("front") else { return };
    let st = style_of(&meta);
    let doelger_variant = meta.s("doelgerVariant");
    let is_doelger_tunnel = doelger_variant == Some("doelger-tunnel");
    let is_doelger_open_stair = doelger_variant == Some("sunset-open-stair");
    let (bays, openings) = record_for(plan, front.index);
    let lift = if plan.base_y.is_finite() { plan.base_y } else { 0.0 };
    let storeys = plan.storeys.clone();
    let wall_top = lift + plan.envelope.wall_top;
    let roof_top = lift + plan.envelope.roof_top;
    let allowance = allowance_of(front);
    let fit = |want: f64| 0.05f64.max(want.min(allowance - 0.04));
    let kind = meta.s("kind").unwrap_or("").to_string();
    let style = meta.s("style").unwrap_or("").to_string();
    let tag_fn = |part: &str| json!({ "archetype": kind, "style": style, "part": part });
    let tag: &dyn Fn(&str) -> J = &tag_fn;
    let opening_at = |storey: usize, bay: usize, type_: &str| openings.iter().find(|o| o.storey == storey && o.bay == bay && o.type_ == type_).cloned();
    let wt = plan.envelope.wall_thickness;

    // 1. The stoop.
    let entry_edge = meta.f("entryEdge").and_then(|i| frame.edges.get(i as usize)).unwrap_or(front);
    let entry_bay = meta.f("entryBay").unwrap_or(-1.0);
    let (_, entry_openings) = record_for(plan, entry_edge.index);
    let entry = if entry_bay >= 0.0 {
        entry_openings.iter().find(|o| o.storey == 0 && o.bay as f64 == entry_bay && o.type_ == "entrance").cloned()
    } else {
        None
    };
    let risers = meta.f("risers").unwrap_or(2.0);
    // (`--real-doors`) a stoop takes no more risers than leave a standard leaf under the entry's
    // head (a low storey or a shop's signband caps the head; the stoop lifts the leaf's foot)
    let risers = match &entry {
        Some(e) if real_doors() && meta.get_nn("stair").filter(|s| truthy(Some(s))).is_none() => {
            let top = plan.parts.iter().filter(|p| p.kind == "door-leaf" && p.meta.s("aperture") == Some(e.id.as_str())).fold(f64::NAN, |m, p| m.max(p.y1));
            let room = top - (e.y0 + DOOR_LEAF_FOOT_M) - DOOR_LEAF_M;
            if room.is_finite() { risers.min(((room + DOOR_LEAF_TOLERANCE_M) / RISER_M).floor().max(0.0)) } else { risers }
        }
        _ => risers,
    };
    // (frontage design v2, 3.6) with a frontage fit the entry's level is the
    // fit's: the door is lifted to the sill the frontage fixed (its floor rise
    // replaces the kit's riser count, never adds to it), and the frontage draws
    // the steps where it suppresses the stoop. The roof does not move.
    let frontage = meta.s("frontageKey").and_then(crate::frontage_fit::current);
    let fit_lift = match (&frontage, &entry) {
        (Some(f), Some(e)) => f.opening_at(entry_edge.index, e.s0, e.s1).or_else(|| f.opening(&e.id)).and_then(|o| o.sill_y).map(|y| (y - e.y0).max(0.0)),
        _ => None,
    };
    let draw_steps = !frontage.as_ref().is_some_and(|f| f.suppress.stoop);
    let (risers, riser, stoop_rise) = match fit_lift {
        Some(rise) if rise > 0.0 => {
            let n = (rise / RISER_M).ceil();
            (n, rise / n, rise)
        }
        Some(_) => (0.0, RISER_M, 0.0),
        None => (risers, RISER_M, RISER_M * risers),
    };
    let garage_bay = meta.f("garageBay").unwrap_or(-1.0);
    let recess = meta.f("porchRecess").unwrap_or(PORCH_RECESS_M);
    let outside = meta.f("stoopOutside").unwrap_or(0.0);
    let entry_allowance = allowance_of(entry_edge);
    if let Some(entry) = &entry {
        let eb = entry_bay as i64;
        let gb_idx = garage_bay as i64;
        match meta.get_nn("stair").filter(|s| truthy(Some(s))) {
            Some(stair) if is_doelger_tunnel => add_doelger_tunnel_stair(plan, entry_edge, entry, eb, gb_idx, stair, wall_top, draw_steps, tag),
            Some(stair) if is_doelger_open_stair => add_sunset_open_stair_alcove(plan, entry_edge, entry, eb, stair, wall_top, draw_steps, entry_allowance, tag),
            Some(stair) => add_stair_porch(plan, entry_edge, entry, eb, stair, draw_steps, tag),
            None => add_stoop(plan, entry_edge, entry, eb, risers, riser, stoop_rise, recess, outside, entry_allowance, draw_steps, tag),
        }
        if st.truthy("archedPorch") {
            let rise_m = if is_doelger_tunnel { DOELGER_TUNNEL_ARCH_RISE_M } else { PORCH_ARCH_RISE_M };
            let segs = if is_doelger_tunnel { 10 } else { 8 };
            arch_infill(plan, entry_edge, entry.s0, entry.s1, entry.y1, rise_m, -wt, 0.005, tag("porch-arch"), segs);
        }
        if st.truthy("archedPorch") && meta.truthy("gate") {
            if is_doelger_tunnel {
                add_doelger_entry_gate(plan, entry_edge, entry, lift, gb_idx, eb, tag);
            } else {
                add_entry_gate(plan, entry_edge, entry, lift, tag);
            }
        }
        if st.truthy("entryHood") {
            let profile = trim_profile_d("sloped", 0.05f64.max(0.32f64.min(entry_allowance - 0.04)), 0.24, entry.y1 + 0.12);
            plan.add_profile(&entry_edge.basis, PartArgs::profile("eyebrow", "tile", entry.s0 - 0.3, entry.s1 + 0.3, profile).edge(entry_edge.index).meta(tag("entry-hood")));
        }
        if st.truthy("eyebrow") {
            plan.add_box(
                &entry_edge.basis,
                PartArgs::new("canopy", "canopy", entry.s0 - 0.25, entry.s1 + 0.25, entry.y1 + 0.06, entry.y1 + 0.2, -0.02, 0.8)
                    .edge(entry_edge.index)
                    .shadow(true)
                    .meta(tag("entry-eyebrow")),
            );
        }
    }

    // 2. Garage head.
    let garage = if garage_bay >= 0.0 { opening_at(0, garage_bay as usize, "roller") } else { None };
    if let Some(g) = &garage {
        if doelger_variant.is_some() {
            recess_doelger_garage(plan, front, g, garage_bay as i64, tag);
            let profile = trim_profile_d("flat", fit(0.04), 0.08, g.y1 + 0.01);
            plan.add_profile(&front.basis, PartArgs::profile("string-course", "trim", g.s0 - 0.06, g.s1 + 0.06, profile).edge(front.index).meta(tag("garage-head")));
        } else if st.truthy("archedGarage") {
            arch_infill(plan, front, g.s0, g.s1, g.y1, 0.32, -wt, 0.005, tag("garage-arch"), 8);
        } else {
            let profile = trim_profile_d("flat", fit(0.05), 0.12, g.y1 + 0.02);
            plan.add_profile(&front.basis, PartArgs::profile("string-course", "trim", g.s0 - 0.08, g.s1 + 0.08, profile).edge(front.index).meta(tag("garage-head")));
        }
    }

    // 3. Postwar veneer.
    let retail = meta.truthy("retail");
    let entry_edge_meta = meta.f("entryEdge");
    if st.truthy("veneer") && !retail {
        for (i, bay) in bays.iter().enumerate() {
            if i as f64 == garage_bay || (i as f64 == entry_bay && entry_edge_meta == Some(front.index as f64)) {
                continue;
            }
            plan.add_box(
                &front.basis,
                PartArgs::new("veneer", "veneer", bay.s0, bay.s1, lift + storeys[0].y0, lift + storeys[0].y0 + 0.95, -0.01, 0.05)
                    .edge(front.index)
                    .storey(0)
                    .bay(i as i64)
                    .meta(tag("veneer")),
            );
        }
    }

    // 4. Upper storeys.
    let picture_bay = meta.f("pictureBay").unwrap_or(-1.0);
    let pitched = meta.truthy("pitched");
    let reveal = st.num("reveal");
    for s in 1..storeys.len() {
        let ornate = s <= ORNAMENT_STOREYS;
        let top = s == storeys.len() - 1;
        for b in 0..bays.len() {
            let Some(op) = opening_at(s, b, "punched") else { continue };
            let is_picture = b as f64 == picture_bay;
            let arched = ornate && ((is_picture && s == 1 && st.truthy("archedPicture")) || (st.truthy("archedTop") && top));
            if arched {
                arch_infill(plan, front, op.s0, op.s1, op.y1, if is_picture { 0.5 } else { 0.45 }, -(reveal - 0.03), 0.005, tag("window-arch"), 8);
            }
            let under_eave = pitched && op.y1 + 0.4 > wall_top - 0.12;
            if ornate && !under_eave && (st.truthy("eyebrows") || (st.truthy("pictureHood") && is_picture && s == 1)) {
                let profile = trim_profile_d("sloped", fit(0.3), 0.22, op.y1 + 0.06);
                plan.add_profile(&front.basis, PartArgs::profile("eyebrow", "tile", op.s0 - 0.18, op.s1 + 0.18, profile).edge(front.index).meta(tag("window-eyebrow")));
            }
            if st.truthy("balconette") && is_picture && s == 1 {
                let sa = op.s0 - 0.08;
                let sb = op.s1 + 0.08;
                let d = fit(0.26);
                let yb = op.y0 + 0.02;
                let yt = (op.y0 + 0.92).min(op.y1 - 0.2);
                let fb = front.basis;
                let add = |plan: &mut Plan, kind: &str, a: [f64; 6], m: J, cast: Option<bool>| {
                    let mut pa = PartArgs::new(kind, "iron", a[0], a[1], a[2], a[3], a[4], a[5]).edge(front.index).storey(s as i64).bay(b as i64).meta(m);
                    pa.cast_shadow = cast;
                    plan.add_box(&fb, pa);
                };
                add(plan, "balconette", [sa, sb, yb - 0.08, yb, -0.02, d], tag("balconette"), None);
                add(plan, "balconette", [sa, sb, yt - 0.04, yt, d - 0.04, d], tag("balconette"), None);
                for sx in [sa, sb - 0.04] {
                    add(plan, "balconette", [sx, sx + 0.04, yb, yt, d - 0.04, d], tag("balconette"), None);
                }
                let bars = 2f64.max(9f64.min(js_round((sb - sa) / 0.3) - 1.0)) as i64;
                for k in 1..=bars {
                    let sx = sa + ((sb - sa) * k as f64) / (bars + 1) as f64;
                    add(plan, "slat", [sx - 0.012, sx + 0.012, yb, yt - 0.04, d - 0.03, d - 0.006], tag("balconette-bar"), Some(false));
                }
            }
        }
    }

    // 5. Moderne bay.
    if st.truthy("moderneBay") && storeys.len() > 1 && picture_bay >= 0.0 && bays.get(picture_bay as usize).is_some() {
        let bay = &bays[picture_bay as usize];
        let width = (PICTURE_MAX_M + 0.4).min(bay.width - 0.3);
        let centre = (bay.s0 + bay.s1) / 2.0;
        let s0 = centre - width / 2.0;
        let s1 = centre + width / 2.0;
        let depth = 0.15f64.max(MODERNE_BAY_DEPTH_M.min(frame_allowance(frame) - 0.04).min(allowance - 0.04));
        let radius = 0.36f64.min(depth - 0.02);
        let storey = &storeys[1];
        let y0 = lift + storey.y0 + 0.1;
        let y_sill = lift + storey.y0 + if open_bay_windows() { 0.52 } else { 0.8 };
        let y_head = lift + storey.y1 - if open_bay_windows() { 0.36 } else { 0.38 };
        let y1 = lift + storey.y1 - 0.12;
        if y_head - y_sill > 0.6 && width > 2.0 * radius + 0.4 {
            if open_bay_windows() {
                strip_opening_fill_span(plan, front.index, s0 - 0.15, s1 + 0.15);
            }
            let solid = rounded_bay(&front.basis, s0, s1, depth, radius, 3);
            let glass = rounded_bay(&front.basis, s0 + 0.03, s1 - 0.03, depth - 0.035, 0.05f64.max(radius - 0.035), 3);
            plan.add_prism(prism_args("bay", "wall", solid.clone(), y0, y_sill, tag("moderne-bay-apron"), None));
            plan.add_prism(prism_args("bay", "glass", glass, y_sill, y_head, tag("moderne-bay-glass"), Some(false)));
            plan.add_prism(prism_args("bay", "wall", solid, y_head, y1, tag("moderne-bay-head"), None));
            for t in [1.0 / 3.0, 2.0 / 3.0] {
                let sx = s0 + radius + (width - 2.0 * radius) * t;
                plan.add_box(
                    &front.basis,
                    PartArgs::new("mullion", "frame", sx - 0.03, sx + 0.03, y_sill, y_head, depth - 0.05, depth - 0.015)
                        .edge(front.index)
                        .storey(1)
                        .bay(picture_bay as i64)
                        .meta(tag("moderne-bay-bar")),
                );
            }
        }
    }

    // 5b. Measured bays.
    if storeys.len() > 1 {
        let canted = meta.arr("cantedBays").cloned().unwrap_or_default();
        for bay in &canted {
            if meta.truthy("curvedBays") {
                add_curved_bay(plan, frame, front, bay, lift, &storeys, wall_top, tag);
            } else {
                add_canted_bay(plan, frame, front, bay, lift, &storeys, wall_top, tag);
            }
        }
    }

    // 5c. (`--doelger-blueprint`) Authentic 1940s Sunset curved barrel bay + Juliette grille
    // (Option A) or 3-part canted bay (Option B).
    if storeys.len() > 1 && garage_bay >= 0.0 {
        if let Some(gb) = bays.get(garage_bay as usize) {
            if is_doelger_tunnel {
                add_doelger_barrel_bay(plan, frame, front, gb, garage_bay as i64, lift, &storeys, wall_top, roof_top, tag);
                if entry_bay >= 0.0 {
                    if let Some(op) = opening_at(1, entry_bay as usize, "punched") {
                        add_doelger_juliette_grille(plan, front, &op, entry_bay as i64, &fit, tag);
                    }
                }
            } else if is_doelger_open_stair {
                add_doelger_canted_bay(plan, frame, front, gb, garage_bay as i64, lift, &storeys, wall_top, roof_top, st.truthy("pent"), pitched, tag);
            }
        }
    }
    // (`kit_street` glass LOD) On Doelger houses, keep all glass boxes single-quad (`faces: 1`)
    // to eliminate 6x overdraw in `water_and_glass`, and drop non-hero rear/secondary glass
    // past LOD 0 (`lod: 0`) while keeping featured `sf-building-ds91422` at full fidelity.
    if is_doelger_tunnel || is_doelger_open_stair {
        let is_hero = meta.truthy("isHero");
        let back_edges: Vec<usize> = frame.edges.iter().filter(|e| e.role == "back").map(|e| e.index).collect();
        for p in plan.parts.iter_mut() {
            if p.kind == "glass" && p.is_box() {
                if !p.meta.is_object() {
                    p.meta = json!({});
                }
                set(&mut p.meta, "faces", json!(1));
                if p.edge.is_some_and(|ei| back_edges.contains(&ei)) {
                    set(&mut p.meta, "part", json!("rear-window-glass"));
                    if !is_hero {
                        set(&mut p.meta, "lod", json!(0));
                    }
                }
            }
        }
    }

    if st.truthy("bands") && storeys.len() > 1 {
        let storey = &storeys[1];
        let y_base = lift + storey.y1 - 0.62;
        let bay = if picture_bay >= 0.0 { bays.get(picture_bay as usize) } else { None };
        let runs: Vec<(f64, f64)> = match bay {
            Some(b) => vec![(0.05, b.s0), (b.s1, front.length - 0.05)],
            None => vec![(0.05, front.length - 0.05)],
        };
        for (a, b) in runs {
            if b - a < 0.6 {
                continue;
            }
            for k in 0..3 {
                let profile = trim_profile_d("flat", fit(0.04), 0.05, y_base + k as f64 * 0.13);
                plan.add_profile(&front.basis, PartArgs::profile("string-course", "wall", a, b, profile).edge(front.index).meta(tag("moderne-band")));
            }
        }
    }

    if st.truthy("band") {
        let profile = trim_profile_d("flat", fit(0.05), 0.14, wall_top - 0.3);
        plan.add_profile(&front.basis, PartArgs::profile("string-course", "wall", 0.0, front.length, profile).edge(front.index).meta(tag("parapet-band")));
    }

    // 6. Roof treatment.
    let l = front.length;
    let ov = fit(0.3);
    let front_z = frame.to_plan(front.start.x, front.start.z).z;
    let inward = 0.6f64.max(front_z - frame.plan_bounds.min_z - 0.3);
    if pitched {
        let rise = meta.num("pitchedRise");
        let run = (inward * 0.7).min(1.6f64.max(5.0f64.min(rise / (22.0 * PI / 180.0).tan()).min(inward * 0.45)));
        let back = 0.05f64.max((run * 0.6).min(inward - run));
        let mut m = tag("front-roof");
        set(&mut m, "roof", json!(true));
        plan.add_profile(
            &front.basis,
            PartArgs::profile("roof-slope", "pitchedRoof", 0.0, l, vec![[ov, wall_top - 0.12], [ov, wall_top + 0.04], [-run, wall_top + rise], [-run - back, wall_top], [0.0, wall_top - 0.12]])
                .edge(front.index)
                .meta(m),
        );
    } else if st.truthy("pent") {
        let rise = roof_top - 0.02 - wall_top;
        let run = inward.min(1.0f64.max(2.2f64.min(rise / (32.0 * PI / 180.0).tan())));
        plan.add_profile(
            &front.basis,
            PartArgs::profile("roof-slope", "tile", 0.0, l, vec![[ov, wall_top - 0.1], [ov, wall_top + 0.04], [-run, wall_top + rise], [-run, wall_top], [0.0, wall_top - 0.1]])
                .edge(front.index)
                .meta(tag("front-pent")),
        );
        if entry_edge.index != front.index {
            let e_z = frame.to_plan(entry_edge.start.x, entry_edge.start.z).z;
            let e_run = run.min(0.6f64.max(e_z - frame.plan_bounds.min_z - 0.3));
            plan.add_profile(
                &entry_edge.basis,
                PartArgs::profile(
                    "roof-slope",
                    "tile",
                    0.0,
                    entry_edge.length,
                    vec![[ov, wall_top - 0.1], [ov, wall_top + 0.04], [-e_run, wall_top + rise], [-e_run, wall_top], [0.0, wall_top - 0.1]],
                )
                .edge(entry_edge.index)
                .meta(tag("entry-pent")),
            );
        }
    }

    if st.truthy("gable") && meta.num("gableExtra") >= 0.35 && storeys.len() > 1 {
        let bay = if picture_bay >= 0.0 { bays.get(picture_bay as usize) } else { None };
        let centre = bay.map(|b| (b.s0 + b.s1) / 2.0).unwrap_or(l / 2.0);
        let half = (bay.map(|b| b.width).unwrap_or(l) / 2.0 + 0.5).min(centre - 0.15).min(l - centre - 0.15);
        if half > 1.0 {
            let apex = roof_top + meta.num("gableExtra");
            let shoulder = roof_top;
            let inner = half * 0.82;
            let mut gm = tag("false-gable");
            set(&mut gm, "roof", json!(true));
            plan.add_plate(
                &front.basis,
                plate_args(
                    "gable",
                    "wall",
                    Some(front.index),
                    vec![
                        [centre - half, wall_top],
                        [centre + half, wall_top],
                        [centre + half, shoulder],
                        [centre + inner, shoulder],
                        [centre, apex],
                        [centre - inner, shoulder],
                        [centre - half, shoulder],
                    ],
                    -0.22,
                    0.03,
                    Some(gm.clone()),
                ),
            );
            for sign in [-1.0, 1.0] {
                let a = [centre + sign * (inner + 0.06), shoulder - 0.02];
                let c = [centre, apex + 0.02];
                plan.add_plate(&front.basis, plate_args("gable-rake", "tile", Some(front.index), vec![a, c, [c[0], c[1] + 0.12], [a[0], a[1] + 0.12]], -0.24, 0.07, Some(gm.clone())));
            }
        }
    }

    if pitched || st.truthy("pent") {
        plan.parts.retain(|p| {
            !((p.kind == "parapet" || p.kind == "coping")
                && p.edge != Some(front.index)
                && p.edge.and_then(|e| frame.edges.get(e)).map(|e| e.role) != Some("front-secondary"))
        });
    }
    merge_wall_bands(plan);
    let tri_budget = if doelger_variant.is_some() { DOELGER_TRIANGLE_BUDGET } else { STUCCO_ROW_TRIANGLE_BUDGET };
    let budget_drops = fit_budget(plan, front.index, tri_budget - ROOF_PLANT_RESERVE_TRI);
    let close = add_stucco_row_close_detail(plan, frame, &meta, front, entry_edge, entry.as_ref(), garage.as_ref(), wall_top, roof_top, lift);

    let mut tints = Map::new();
    tints.insert(meta.s("wall").unwrap_or("").to_string(), meta.at("paint").cloned().unwrap_or(J::Null));
    plan.extra.insert("tints".into(), J::Object(tints));
    let (ox, oz) = (front.basis.origin[0], front.basis.origin[1]);
    let (ux, uz) = (front.basis.u[0], front.basis.u[1]);
    let (nx, nz) = (front.basis.n[0], front.basis.n[1]);
    let close_budget = if doelger_variant.is_some() { 11200.0 } else { STUCCO_ROW_CLOSE_TRIANGLE_BUDGET };
    let roof_plant_triangles = ROOF_PLANT_RESERVE_TRI.max(close_budget - total_triangles(plan, close_part_triangles));
    let stair = meta.get_nn("stair").filter(|s| truthy(Some(s))).map(|s| json!({ "risers": s.at("risers"), "depth": s.at("depth") }));
    let garage_j = garage.as_ref().map(|g| {
        let centre = (g.s0 + g.s1) / 2.0;
        json!({ "edge": front.index, "width": g.s1 - g.s0, "world": { "x": ox + ux * centre, "z": oz + uz * centre }, "outward": [nx, nz] })
    });
    let mut arch_extra = json!({
        "kind": meta.at("kind"),
        "version": meta.at("version"),
        "style": meta.at("style"),
        "treatment": meta.at("treatment"),
        "stair": stair,
        "variant": meta.at("variant"),
        "retail": meta.at("retail"),
        "pitched": meta.at("pitched"),
        "bayCount": bays.len(),
        "paint": meta.at("paint"),
        "budgetDrops": budget_drops,
        "close": close,
        "roofPlantTriangles": roof_plant_triangles,
        "garage": garage_j,
    });
    if let Some(dv) = doelger_variant {
        set(&mut arch_extra, "doelgerVariant", json!(dv));
    }
    plan.extra.insert("archetype".into(), arch_extra);
}

// ---------------------------------------------------------------------------
// Close-range detail (LOD0 only).
// ---------------------------------------------------------------------------

/// Close-detail part kinds, each one the generic ladder drops at LOD1.
#[allow(non_snake_case)]
pub mod CLOSE_KIND {
    pub const BAR: &str = "mullion";
    pub const RAIL: &str = "transom";
    pub const TRIM: &str = "jamb";
    pub const FIXTURE: &str = "dentil";
    pub const BRACKET: &str = "corbel";
    pub const COURSE: &str = "slat";
}
use CLOSE_KIND as CK;

pub const PEDESTRIAN_HEADROOM_M: f64 = 2.29;
const FLUSH_M: f64 = 0.006;

/// The edge a close part is drawn on: a real edge, or a pseudo-edge (basis only).
#[derive(Clone, Copy, Debug)]
pub struct CEdge {
    pub index: Option<usize>,
    pub basis: Basis,
    /// `edge.outward !== false`: below headroom the part is pulled flush.
    pub outward: bool,
}

impl From<&Edge> for CEdge {
    fn from(e: &Edge) -> Self {
        CEdge { index: Some(e.index), basis: e.basis, outward: true }
    }
}

impl CEdge {
    /// `basisEdge(basis, outward)` in cottage-garage.js.
    pub fn basis(basis: Basis, outward: bool) -> Self {
        CEdge { index: None, basis, outward }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Out {
    W,
    S,
    None,
}

/// A drawing context for one building's close-detail pass (`closeContext`).
pub struct Cx {
    pub group: String,
    archetype: String,
    floor: f64,
    used: HashSet<String>,
}

/// `closeContext(plan, archetype)`.
pub fn close_context(plan: &Plan, archetype: &str) -> Cx {
    let base = if plan.base_y.is_finite() { plan.base_y } else { 0.0 };
    let mut used = HashSet::new();
    for part in &plan.parts {
        let name = plan.materials.get(&part.slot).filter(|s| !s.is_empty()).or(plan.materials.get("wall"));
        if let Some(n) = name {
            used.insert(n.clone());
        }
    }
    Cx { group: "detail".into(), archetype: archetype.into(), floor: base + PEDESTRIAN_HEADROOM_M, used }
}

fn flag(extra: Option<&J>, key: &str) -> bool {
    extra.map(|e| e.truthy(key)).unwrap_or(false)
}

impl Cx {
    /// The first preferred slot whose material the plan already draws.
    pub fn slot(&self, plan: &Plan, prefs: &[&str]) -> String {
        for slot in prefs {
            if let Some(name) = plan.materials.get(*slot) {
                if !name.is_empty() && self.used.contains(name) {
                    return slot.to_string();
                }
            }
        }
        "wall".into()
    }

    pub fn meta(&self, part: &str, extra: Option<&J>) -> J {
        let base = json!({ "archetype": self.archetype, "part": part, "close": self.group, "lod": 0 });
        spread(Some(&base), extra)
    }

    fn keep(&self, plan: &mut Plan, idx: Option<usize>, extra: Option<&J>, outward: Out) -> Option<usize> {
        let i = idx?;
        let p = &mut plan.parts[i];
        let fitting = flag(extra, "fitting");
        if fitting {
            p.fitting = true;
            if let Some(m) = p.meta.as_object_mut() {
                m.shift_remove("fitting");
            }
        }
        if p.meta.truthy("stoop") {
            if let Some(m) = p.meta.as_object_mut() {
                m.shift_remove("stoop");
            }
        }
        if outward != Out::None && !fitting && !flag(extra, "stoop") && p.y0 < self.floor - 1e-6 {
            match outward {
                Out::W => {
                    if !matches!(p.shape, Shape::Prism(_)) && p.w1 > FLUSH_M {
                        let d = p.w1 - FLUSH_M;
                        p.w0 -= d;
                        p.w1 -= d;
                        if let Shape::Profile(pr) = &mut p.shape {
                            for q in pr.iter_mut() {
                                q[0] -= d;
                            }
                        }
                    }
                }
                Out::S => {
                    if p.s1 > FLUSH_M {
                        let d = p.s1 - FLUSH_M;
                        p.s0 -= d;
                        p.s1 -= d;
                        if let Shape::Plate(pts) = &mut p.shape {
                            for q in pts.iter_mut() {
                                q[0] -= d;
                            }
                        }
                    }
                }
                Out::None => {}
            }
        }
        Some(i)
    }

    fn out_of(e: &CEdge, o: Out) -> Out {
        if e.outward { o } else { Out::None }
    }

    /// `cx.box(edge, kind, slot, part, { s0, s1, y0, y1, w0, w1 }, extra)`.
    #[allow(clippy::too_many_arguments)]
    pub fn bx(&self, plan: &mut Plan, e: impl Into<CEdge>, kind: &str, slot: &str, part: &str, b: [f64; 6], extra: Option<&J>) -> Option<usize> {
        let e: CEdge = e.into();
        let idx = plan.add_box(&e.basis, PartArgs::new(kind, slot, b[0], b[1], b[2], b[3], b[4], b[5]).edge_opt(e.index).meta(self.meta(part, extra)));
        self.keep(plan, idx, extra, Self::out_of(&e, Out::W))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn profile(&self, plan: &mut Plan, e: impl Into<CEdge>, kind: &str, slot: &str, part: &str, s0: f64, s1: f64, profile: Vec<[f64; 2]>, extra: Option<&J>) -> Option<usize> {
        let e: CEdge = e.into();
        let idx = plan.add_profile(&e.basis, PartArgs::profile(kind, slot, s0, s1, profile).edge_opt(e.index).meta(self.meta(part, extra)));
        self.keep(plan, idx, extra, Self::out_of(&e, Out::W))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn plate(&self, plan: &mut Plan, e: impl Into<CEdge>, kind: &str, slot: &str, part: &str, points: Vec<[f64; 2]>, w0: f64, w1: f64, extra: Option<&J>) -> Option<usize> {
        let e: CEdge = e.into();
        let idx = plan.add_plate(&e.basis, plate_args(kind, slot, e.index, points, w0, w1, Some(self.meta(part, extra))));
        self.keep(plan, idx, extra, Self::out_of(&e, Out::W))
    }

    /// A bar in the vertical plane through the wall normal: `points` are [w, y].
    #[allow(clippy::too_many_arguments)]
    pub fn section(&self, plan: &mut Plan, e: impl Into<CEdge>, kind: &str, slot: &str, part: &str, points: Vec<[f64; 2]>, s0: f64, s1: f64, extra: Option<&J>) -> Option<usize> {
        let e: CEdge = e.into();
        let u = e.basis.n;
        let basis = Basis { origin: e.basis.origin, u, n: [-u[1], u[0]] };
        let idx = plan.add_plate(&basis, plate_args(kind, slot, e.index, points, -s1, -s0, Some(self.meta(part, extra))));
        self.keep(plan, idx, extra, Self::out_of(&e, Out::S))
    }

    /// A vertical prism over a section given as [s, w] pairs on an edge.
    #[allow(clippy::too_many_arguments)]
    pub fn column(&self, plan: &mut Plan, e: impl Into<CEdge>, kind: &str, slot: &str, part: &str, section_sw: Vec<[f64; 2]>, y0: f64, y1: f64, extra: Option<&J>) -> Option<usize> {
        let e: CEdge = e.into();
        let b = e.basis;
        let proud = section_sw.iter().fold(f64::NEG_INFINITY, |m, q| m.max(q[1]));
        let d = if y0 < self.floor - 1e-6 && !flag(extra, "fitting") && proud > FLUSH_M { proud - FLUSH_M } else { 0.0 };
        let points: Vec<P2> = section_sw
            .iter()
            .map(|[s, w]| P2::new(b.origin[0] + b.u[0] * s + b.n[0] * (w - d), b.origin[1] + b.u[1] * s + b.n[1] * (w - d)))
            .collect();
        let idx = plan.add_prism(prism_args(kind, slot, points, y0, y1, self.meta(part, extra), None));
        self.keep(plan, idx, extra, Out::None)
    }

    /// `cx.keep(addPrismPart(plan, { kind, slot, points, y0, y1, meta: cx.meta(part) }))`.
    #[allow(clippy::too_many_arguments)]
    pub fn prism(&self, plan: &mut Plan, kind: &str, slot: &str, part: &str, points: Vec<P2>, y0: f64, y1: f64) -> Option<usize> {
        let idx = plan.add_prism(prism_args(kind, slot, points, y0, y1, self.meta(part, None), None));
        self.keep(plan, idx, None, Out::W)
    }
}

/// `fitCloseBudget(plan, budget, dropOrder)`.
pub fn fit_close_budget(plan: &mut Plan, budget: f64, drop_order: &[&str]) -> Vec<String> {
    let mut current = total_triangles(plan, close_part_triangles);
    let mut taken = vec![];
    for group in drop_order {
        if current <= budget {
            break;
        }
        let before = plan.parts.len();
        plan.parts.retain(|p| p.meta.s("close") != Some(*group));
        if plan.parts.len() != before {
            taken.push(group.to_string());
            current = total_triangles(plan, close_part_triangles);
        }
    }
    taken
}

/// The glazed lights of one punched opening (`openingLights`).
pub struct Lights {
    pub w_at: f64,
    pub framed: bool,
    pub frame_width: f64,
    pub cols: Vec<[f64; 2]>,
    pub rows: Vec<[f64; 2]>,
}

/// `openingLights(plan, edgeIndex, op)`.
pub fn opening_lights(plan: &Plan, edge_index: usize, op: &OpeningRecord) -> Option<Lights> {
    let eps = 1e-3;
    let inside = |p: &Part| {
        p.edge == Some(edge_index) && p.is_box() && p.s0 >= op.s0 - eps && p.s1 <= op.s1 + eps && p.y0 >= op.y0 - eps && p.y1 <= op.y1 + eps
    };
    let glass = plan.parts.iter().find(|p| p.kind == "glass" && p.meta.s("opening") == Some(op.id.as_str()))?;
    let frames: Vec<&Part> = plan.parts.iter().filter(|p| p.kind == "frame" && inside(p)).collect();
    let fw = if frames.is_empty() { 0.0 } else { frames.iter().fold(f64::INFINITY, |m, p| m.min((p.s1 - p.s0).min(p.y1 - p.y0))) };
    let w_at = glass.w1;
    let height = op.y1 - op.y0;
    let mut mullions: Vec<[f64; 2]> = plan
        .parts
        .iter()
        .filter(|p| p.kind == "mullion" && inside(p) && p.y1 - p.y0 > 0.5 * height && !p.meta.truthy("close"))
        .map(|p| [p.s0, p.s1])
        .collect();
    mullions.sort_by(|a, b| a[0].partial_cmp(&b[0]).unwrap_or(std::cmp::Ordering::Equal));
    let mut transoms: Vec<[f64; 2]> = plan
        .parts
        .iter()
        .filter(|p| p.kind == "transom" && inside(p) && p.s1 - p.s0 > 0.5 * (op.s1 - op.s0) && !p.meta.truthy("close"))
        .map(|p| [p.y0, p.y1])
        .collect();
    transoms.sort_by(|a, b| a[0].partial_cmp(&b[0]).unwrap_or(std::cmp::Ordering::Equal));
    let inset = if fw != 0.0 && !fw.is_nan() { fw } else { 0.065 };
    let mut cols = vec![];
    let mut a = op.s0 + inset;
    for [m0, m1] in mullions {
        cols.push([a, m0]);
        a = m1;
    }
    cols.push([a, op.s1 - inset]);
    let mut rows = vec![];
    let mut b = op.y0 + inset;
    for [t0, t1] in transoms {
        rows.push([b, t0]);
        b = t1;
    }
    rows.push([b, op.y1 - inset]);
    Some(Lights { w_at, framed: !frames.is_empty(), frame_width: inset, cols, rows })
}

pub const STUCCO_ROW_CLOSE_TRIANGLE_BUDGET: f64 = 8800.0;
const STUCCO_CLOSE_DROP_ORDER: [&str; 9] = ["secondary-windows", "lattice", "upper-muntins", "corbels", "tile-steps", "beads", "muntins", "tile-ribs", "sashes"];

fn stucco_glazing(style: &str) -> &'static [&'static str] {
    match style {
        "tract-storybook" => &["leaded", "casement-grid"],
        "interwar" => &["casement-grid", "leaded"],
        "tract-moderne" => &["steel-horizontal"],
        "tract-postwar" => &["slider"],
        "marina-mediterranean" => &["casement-grid", "french-grid"],
        "richmond-row" => &["double-hung"],
        _ => &["casement-grid"],
    }
}

fn door_styles(style: &str) -> &'static [&'static str] {
    match style {
        "tract-storybook" => &["plank", "arched-panel", "six-panel"],
        "interwar" => &["six-panel", "plank", "lite-top"],
        "tract-moderne" => &["three-horizontal", "lite-top"],
        "tract-postwar" => &["three-horizontal", "flush"],
        "marina-mediterranean" => &["plank", "six-panel", "arched-panel"],
        "richmond-row" => &["six-panel", "lite-top", "three-horizontal"],
        _ => &["six-panel"],
    }
}

const GARAGE_STYLES: [&str; 4] = ["short-panel", "short-panel", "long-panel", "ribbed"];

fn pick<'a>(list: &[&'a str], roll: f64) -> &'a str {
    list[(list.len() - 1).min((roll * list.len() as f64).floor() as usize)]
}

/// `closeRing`: a rectangle of four boxes inside [s0,s1]x[y0,y1] on one plane.
#[allow(clippy::too_many_arguments)]
pub fn close_ring(cx: &Cx, plan: &mut Plan, e: impl Into<CEdge>, kind: &str, slot: &str, part: &str, s0: f64, s1: f64, y0: f64, y1: f64, width: f64, w0: f64, w1: f64) {
    let e: CEdge = e.into();
    if !(s1 - s0 > 2.0 * width + 0.02 && y1 - y0 > 2.0 * width + 0.02) {
        return;
    }
    cx.bx(plan, e, kind, slot, part, [s0, s0 + width, y0, y1, w0, w1], None);
    cx.bx(plan, e, kind, slot, part, [s1 - width, s1, y0, y1, w0, w1], None);
    cx.bx(plan, e, CK::RAIL, slot, part, [s0 + width, s1 - width, y1 - width, y1, w0, w1], None);
    cx.bx(plan, e, CK::RAIL, slot, part, [s0 + width, s1 - width, y0, y0 + width * 1.2, w0, w1], None);
}

/// `closeGrid`: even glazing bars across a light, `cols` x `rows` panes.
#[allow(clippy::too_many_arguments)]
pub fn close_grid(cx: &Cx, plan: &mut Plan, e: impl Into<CEdge>, slot: &str, part: &str, s0: f64, s1: f64, y0: f64, y1: f64, cols: f64, rows: f64, bar: f64, w0: f64, w1: f64) {
    let e: CEdge = e.into();
    let mut i = 1.0;
    while i < cols {
        let s = s0 + ((s1 - s0) * i) / cols;
        cx.bx(plan, e, CK::BAR, slot, part, [s - bar / 2.0, s + bar / 2.0, y0, y1, w0, w1], None);
        i += 1.0;
    }
    let mut j = 1.0;
    while j < rows {
        let y = y0 + ((y1 - y0) * j) / rows;
        cx.bx(plan, e, CK::RAIL, slot, part, [s0, s1, y - bar / 2.0, y + bar / 2.0, w0, w1], None);
        j += 1.0;
    }
}

/// Diamond leading across a light.
#[allow(clippy::too_many_arguments)]
fn leaded(cx: &Cx, plan: &mut Plan, e: CEdge, slot: &str, part: &str, s0: f64, s1: f64, y0: f64, y1: f64, w0: f64, w1: f64) {
    let pitch = 0.17;
    let k = 1.45;
    let half = 0.006;
    for dir in [1.0f64, -1.0] {
        let span = (y1 - y0) / k;
        let off = if dir < 0.0 { y1 - y0 } else { 0.0 };
        let mut c = s0 - span;
        while c <= s1 + span {
            let y_at = |s: f64| y0 + dir * k * (s - c) + off;
            let s_at = |y: f64| c + (y - y0 - off) / (dir * k);
            let mut hits: Vec<[f64; 2]> = vec![];
            for s in [s0, s1] {
                let y = y_at(s);
                if y >= y0 - 1e-6 && y <= y1 + 1e-6 {
                    hits.push([s, y]);
                }
            }
            for y in [y0, y1] {
                let s = s_at(y);
                if s > s0 + 1e-6 && s < s1 - 1e-6 {
                    hits.push([s, y]);
                }
            }
            if hits.len() >= 2 {
                hits.sort_by(|p, q| p[0].partial_cmp(&q[0]).unwrap_or(std::cmp::Ordering::Equal));
                let a = hits[0];
                let b = hits[hits.len() - 1];
                if (b[0] - a[0]).hypot(b[1] - a[1]) >= 0.05 {
                    cx.plate(plan, e, CK::BAR, slot, part, vec![[a[0] - half, a[1]], [a[0] + half, a[1]], [b[0] + half, b[1]], [b[0] - half, b[1]]], w0, w1, None);
                }
            }
            c += pitch;
        }
    }
}

/// Options of `tileRibs`.
pub struct RibOpts {
    pub pitch: f64,
    pub width: f64,
    pub segments: usize,
    pub roof: bool,
    pub over: f64,
    pub rise: f64,
}

/// `tileRibs`: a cover-tile row every `pitch` along s, on the slope low -> high.
#[allow(clippy::too_many_arguments)]
pub fn tile_ribs(cx: &Cx, plan: &mut Plan, e: impl Into<CEdge>, slot: &str, part: &str, s0: f64, s1: f64, low: [f64; 2], high: [f64; 2], o: &RibOpts) -> usize {
    let e: CEdge = e.into();
    let count = 1f64.max(((s1 - s0) / o.pitch).floor()) as usize;
    let first = s0 + ((s1 - s0) - (count as f64 - 1.0) * o.pitch) / 2.0;
    let [wh, yh] = high;
    let len = {
        let l = (low[0] - wh).hypot(low[1] - yh);
        if l == 0.0 || l.is_nan() { 1.0 } else { l }
    };
    let wl = low[0] + ((low[0] - wh) / len) * o.over;
    let yl = low[1] + ((low[1] - yh) / len) * o.over;
    let extra = if o.roof { Some(json!({ "roof": true })) } else { None };
    let segments = o.segments;
    for kk in 0..count {
        let sc = first + kk as f64 * o.pitch;
        for g in 0..segments {
            let f0 = g as f64 / segments as f64 - if g > 0 { 0.04 } else { 0.0 };
            let f1 = (g + 1) as f64 / segments as f64;
            let pa = [wl + (wh - wl) * f0, yl + (yh - yl) * f0];
            let pb = [wl + (wh - wl) * f1, yl + (yh - yl) * f1];
            let t_low = if segments > 1 { o.rise + 0.012 } else { o.rise };
            cx.section(
                plan,
                e,
                CK::COURSE,
                slot,
                part,
                vec![[pa[0], pa[1] - 0.004], [pb[0], pb[1] - 0.004], [pb[0], pb[1] + o.rise * 0.7], [pa[0], pa[1] + t_low]],
                sc - o.width / 2.0,
                sc + o.width / 2.0,
                extra.as_ref(),
            );
        }
        let r = o.width / 2.0;
        cx.plate(
            plan,
            e,
            CK::COURSE,
            slot,
            &format!("{part}-end"),
            vec![[sc - r, yl - 0.006], [sc + r, yl - 0.006], [sc + r * 0.62, yl + o.rise * 0.85], [sc, yl + o.rise + 0.008], [sc - r * 0.62, yl + o.rise * 0.85]],
            wl - 0.004,
            wl + 0.012,
            extra.as_ref(),
        );
    }
    count * segments
}

/// `shingleCourses`: one wedge profile per course across a slope.
#[allow(clippy::too_many_arguments)]
pub fn shingle_courses(cx: &Cx, plan: &mut Plan, e: impl Into<CEdge>, slot: &str, part: &str, s0: f64, s1: f64, low: [f64; 2], high: [f64; 2], exposure: f64) {
    let e: CEdge = e.into();
    let [wl, yl] = low;
    let [wh, yh] = high;
    let length = (wh - wl).hypot(yh - yl);
    let n = 2f64.max(js_round(length / exposure)) as usize;
    let extra = json!({ "roof": true });
    for g in 0..n {
        let f0 = g as f64 / n as f64;
        let f1 = (g + 1) as f64 / n as f64;
        let pa = [wl + (wh - wl) * f0, yl + (yh - yl) * f0];
        let pb = [wl + (wh - wl) * f1, yl + (yh - yl) * f1];
        cx.profile(plan, e, CK::COURSE, slot, part, s0, s1, vec![[pa[0], pa[1] - 0.003], [pb[0], pb[1] - 0.003], [pb[0], pb[1] + 0.006], [pa[0], pa[1] + 0.022]], Some(&extra));
    }
}

/// A rounded bead proud of a convex vertical corner at (s, 0).
pub fn bead_section(s: f64, dir: f64) -> Vec<[f64; 2]> {
    vec![[s + dir * 0.045, 0.0], [s + dir * 0.022, 0.014], [s - dir * 0.006, 0.006], [s - dir * 0.014, -0.022], [s, -0.045]]
}

fn plate_points(p: &Part) -> &[[f64; 2]] {
    match &p.shape {
        Shape::Plate(v) | Shape::Profile(v) => v,
        _ => &[],
    }
}

/// The raised ring round an arched head.
fn archivolt(cx: &Cx, plan: &mut Plan, e: CEdge, arch: &Part, slot: &str) {
    let pts = plate_points(arch);
    if pts.len() < 4 {
        return;
    }
    let s0 = pts[0][0];
    let s1 = pts[3][0];
    let spring = pts[0][1];
    let apex = pts[1][1] - 0.03;
    let half = (s1 - s0) / 2.0;
    let h = apex - spring;
    if !(half > 0.2 && h > 0.05) {
        return;
    }
    let r = (half * half + h * h) / (2.0 * h);
    let cy = apex - r;
    let t0 = (1f64.min(half / r)).acos();
    let band = 0.07;
    let mut outer = arc_points((s0 + s1) / 2.0, cy, r + band, t0, PI - t0, 8);
    let inner = arc_points((s0 + s1) / 2.0, cy, r, PI - t0, t0, 8);
    outer.extend(inner);
    cx.plate(plan, e, CK::TRIM, slot, "archivolt", outer, -0.01, 0.022, None);
    cx.bx(plan, e, CK::TRIM, slot, "impost", [s0 - 0.08, s0 + 0.01, spring - 0.06, spring, -0.01, 0.03], None);
    cx.bx(plan, e, CK::TRIM, slot, "impost", [s1 - 0.01, s1 + 0.08, spring - 0.06, spring, -0.01, 0.03], None);
}

/// Arguments of `doorLeafDetail`.
pub struct DoorLeaf<'a> {
    pub s0: f64,
    pub s1: f64,
    pub y0: f64,
    pub y1: f64,
    pub face: f64,
    pub door_slot: &'a str,
    pub metal_slot: &'a str,
    pub frame_slot: &'a str,
    pub glass_slot: &'a str,
    pub hinge_left: bool,
}

/// `doorLeafDetail`: panels, hardware and a mail slot on a door leaf.
pub fn door_leaf_detail(cx: &Cx, plan: &mut Plan, e: impl Into<CEdge>, style: &str, d: &DoorLeaf) {
    let e: CEdge = e.into();
    let (s0, s1, y0, y1, face) = (d.s0, d.s1, d.y0, d.y1, d.face);
    let w = s1 - s0;
    let h = y1 - y0;
    if !(w > 0.5 && h > 1.6) {
        return;
    }
    let raised = [face, face + 0.014];
    let panel = |plan: &mut Plan, a: f64, b: f64, c: f64, dd: f64| {
        cx.bx(plan, e, CK::COURSE, d.door_slot, "door-panel", [a, b, c, dd, raised[0], raised[1]], None);
    };
    let m = 0.11;
    if style == "six-panel" {
        let cw = (w - 3.0 * m) / 2.0;
        let rows_h: Vec<f64> = [0.36, 0.3, 0.34].iter().map(|f| f * (h - 4.0 * m)).collect();
        let mut y = y0 + m;
        for rh in rows_h {
            for c in 0..2 {
                let c = c as f64;
                panel(plan, s0 + m + c * (cw + m), s0 + m + c * (cw + m) + cw, y, y + rh);
            }
            y += rh + m;
        }
    } else if style == "three-horizontal" {
        let ph = (h - 4.0 * m) / 3.0;
        for r in 0..3 {
            let r = r as f64;
            panel(plan, s0 + m, s1 - m, y0 + m + r * (ph + m), y0 + m + r * (ph + m) + ph);
        }
    } else if style == "lite-top" {
        let lite_h = h * 0.3;
        let lite_gl = json!({ "faces": 1 });
        cx.bx(plan, e, CK::COURSE, d.glass_slot, "door-lite", [s0 + m, s1 - m, y1 - m - lite_h, y1 - m, face - 0.004, face + 0.004], Some(&lite_gl));
        cx.bx(plan, e, CK::RAIL, d.frame_slot, "lite-bar", [s0 + m, s1 - m, y1 - m - lite_h / 2.0 - 0.012, y1 - m - lite_h / 2.0 + 0.012, face, face + 0.012], None);
        let ph = (h - lite_h - 3.0 * m) / 2.0;
        for r in 0..2 {
            let r = r as f64;
            panel(plan, s0 + m, s1 - m, y0 + m + r * (ph + m), y0 + m + r * (ph + m) + ph);
        }
    } else if style == "plank" || style == "arched-panel" {
        let n = 5;
        for k in 1..n {
            let s = s0 + (w * k as f64) / n as f64;
            cx.bx(plan, e, CK::BAR, d.door_slot, "plank-joint", [s - 0.006, s + 0.006, y0 + 0.02, y1 - 0.02, face - 0.004, face + 0.003], None);
        }
        if style == "arched-panel" {
            panel(plan, s0 + m, s1 - m, y0 + m, y0 + h * 0.45);
            panel(plan, s0 + m, s1 - m, y0 + h * 0.45 + m, y1 - m * 1.5);
        } else {
            cx.bx(plan, e, CK::RAIL, d.door_slot, "ledger", [s0 + 0.04, s1 - 0.04, y0 + 0.3, y0 + 0.4, face, face + 0.018], None);
            cx.bx(plan, e, CK::RAIL, d.door_slot, "ledger", [s0 + 0.04, s1 - 0.04, y1 - 0.42, y1 - 0.32, face, face + 0.018], None);
        }
        let gy = y0 + h * 0.72;
        let gs = (s0 + s1) / 2.0;
        cx.bx(plan, e, CK::FIXTURE, d.metal_slot, "grille-frame", [gs - 0.13, gs + 0.13, gy - 0.1, gy + 0.1, face, face + 0.012], None);
        for k in -1..=1 {
            let k = k as f64;
            cx.bx(plan, e, CK::BAR, d.metal_slot, "grille-bar", [gs + k * 0.07 - 0.008, gs + k * 0.07 + 0.008, gy - 0.1, gy + 0.1, face + 0.012, face + 0.03], None);
        }
    }
    let ls = if d.hinge_left { s1 - 0.08 } else { s0 + 0.08 };
    cx.bx(plan, e, CK::FIXTURE, d.metal_slot, "escutcheon", [ls - 0.025, ls + 0.025, y0 + 0.9, y0 + 1.12, face, face + 0.01], None);
    cx.bx(
        plan,
        e,
        CK::FIXTURE,
        d.metal_slot,
        "lever",
        [if d.hinge_left { ls - 0.13 } else { ls - 0.02 }, if d.hinge_left { ls + 0.02 } else { ls + 0.13 }, y0 + 1.0, y0 + 1.025, face + 0.03, face + 0.05],
        None,
    );
    cx.bx(plan, e, CK::FIXTURE, d.metal_slot, "lever-neck", [ls - 0.012, ls + 0.012, y0 + 0.995, y0 + 1.03, face + 0.01, face + 0.03], None);
    if style != "flush" || h > 1.8 {
        let ms = (s0 + s1) / 2.0;
        cx.bx(plan, e, CK::FIXTURE, d.metal_slot, "mail-slot", [ms - 0.15, ms + 0.15, y0 + 0.78, y0 + 0.85, face, face + 0.012], None);
    }
}

/// The closed roller curtain a garage door detail is drawn on.
pub struct Curtain {
    pub s0: f64,
    pub s1: f64,
}

/// `garageDoorDetail`: sectional garage door joinery on the closed curtain.
#[allow(clippy::too_many_arguments)]
pub fn garage_door_detail(cx: &Cx, plan: &mut Plan, e: impl Into<CEdge>, style: &str, door: &Curtain, cuts: &[f64], face: f64, roller_slot: &str, metal_slot: &str, glass_slot: &str, lites: bool) {
    let e: CEdge = e.into();
    let s0 = door.s0 + 0.04;
    let s1 = door.s1 - 0.04;
    let w = s1 - s0;
    let mut k = 0;
    while k + 1 < cuts.len() {
        let a = cuts[k] + 0.06;
        let b = cuts[k + 1] - 0.06;
        if !(b - a > 0.12) {
            k += 1;
            continue;
        }
        let top = k + 2 == cuts.len();
        if style == "ribbed" {
            for r in 1..4 {
                let y = a + ((b - a) * r as f64) / 4.0;
                cx.bx(plan, e, CK::COURSE, roller_slot, "door-rib", [s0, s1, y - 0.006, y + 0.006, face - 0.03, face - 0.018], None);
            }
            k += 1;
            continue;
        }
        let n = if style == "long-panel" { 2 } else { 4 };
        let gap = 0.07;
        let pw = (w - (n as f64 + 1.0) * gap) / n as f64;
        for i in 0..n {
            let ps0 = s0 + gap + i as f64 * (pw + gap);
            if top && lites {
                let lite_gl = json!({ "faces": 1 });
                cx.bx(plan, e, CK::COURSE, glass_slot, "door-lite", [ps0, ps0 + pw, a, b, face - 0.03, face - 0.016], Some(&lite_gl));
            } else {
                cx.bx(plan, e, CK::COURSE, roller_slot, "door-panel", [ps0, ps0 + pw, a, b, face - 0.03, face - 0.016], None);
            }
        }
        k += 1;
    }
    let ms = (door.s0 + door.s1) / 2.0;
    let y = cuts[0] + 0.32;
    cx.bx(plan, e, CK::FIXTURE, metal_slot, "garage-handle", [ms - 0.07, ms + 0.07, y, y + 0.035, face - 0.016, face + 0.01], None);
}

/// `downspout`: a downspout down the wall from `yTop` to grade.
#[allow(clippy::too_many_arguments)]
pub fn downspout(cx: &Cx, plan: &mut Plan, e: impl Into<CEdge>, slot: &str, s: f64, y_top: f64, lift: f64, reach: f64, from: Option<[f64; 2]>) {
    let e: CEdge = e.into();
    let w0 = 0.03f64.min(reach - 0.08);
    let w1 = w0 + 0.075;
    let mut top = y_top;
    let foot = lift + PEDESTRIAN_HEADROOM_M;
    if let Some([fw, fy]) = from {
        let drop_to = foot.max(fy - 0.25f64.max((fw - (w0 + w1) / 2.0).abs() * 1.2));
        if !(fy - drop_to > 0.1) {
            return;
        }
        cx.section(plan, e, CK::TRIM, slot, "swan-neck", vec![[fw - 0.035, fy], [fw + 0.035, fy], [w1, drop_to], [w0, drop_to]], s - 0.035, s + 0.035, None);
        top = drop_to;
    }
    if !(top - foot > 0.3) {
        let yb = foot.max(top - 0.09);
        cx.bx(plan, e, CK::TRIM, slot, "downspout-elbow", [s - 0.04, s + 0.04, yb, yb + 0.09, -0.02, w1 + 0.004], None);
        return;
    }
    cx.bx(plan, e, CK::TRIM, slot, "downspout", [s - 0.037, s + 0.037, foot + 0.08, top, w0, w1], None);
    cx.bx(plan, e, CK::TRIM, slot, "downspout-elbow", [s - 0.04, s + 0.04, foot, foot + 0.09, -0.02, w1 + 0.004], None);
    let mut y = foot + 0.6;
    while y < top - 0.3 {
        cx.bx(plan, e, CK::FIXTURE, slot, "strap", [s - 0.05, s + 0.05, y, y + 0.03, -0.005, w1 + 0.008], None);
        y += 1.6;
    }
}

fn profile_points(p: &Part) -> Vec<[f64; 2]> {
    match &p.shape {
        Shape::Profile(v) => v.clone(),
        _ => vec![],
    }
}

/// The upper surface of a slope profile: (lo, hi).
fn slope_of(p: &Part) -> (Option<[f64; 2]>, Option<[f64; 2]>) {
    let pr = profile_points(p);
    if pr.is_empty() {
        return (None, None);
    }
    let mut hi = pr[0];
    for q in &pr {
        if q[1] > hi[1] + 1e-6 || ((q[1] - hi[1]).abs() < 1e-6 && q[0] < hi[0]) {
            hi = *q;
        }
    }
    let outer = pr.iter().fold(f64::NEG_INFINITY, |m, q| m.max(q[0]));
    let mut lo: Option<[f64; 2]> = None;
    for q in &pr {
        if (q[0] - outer).abs() < 1e-6 && lo.map(|l| q[1] > l[1]).unwrap_or(true) {
            lo = Some(*q);
        }
    }
    (lo, Some(hi))
}

/// `addStuccoRowCloseDetail`.
#[allow(clippy::too_many_arguments)]
fn add_stucco_row_close_detail(
    plan: &mut Plan,
    frame: &Frame,
    meta: &J,
    front: &Edge,
    entry_edge: &Edge,
    entry: Option<&OpeningRecord>,
    garage: Option<&OpeningRecord>,
    wall_top: f64,
    _roof_top: f64,
    lift: f64,
) -> J {
    let st = style_of(meta);
    let style = meta.s("style").unwrap_or("").to_string();
    let doelger_variant = meta.s("doelgerVariant");
    let is_doelger = doelger_variant.is_some();
    let is_doelger_tunnel = doelger_variant == Some("doelger-tunnel");
    let is_doelger_open_stair = doelger_variant == Some("sunset-open-stair");
    let mut random = Rng::new(&format!("{}|stucco-row|close", plan.seed));
    let r_glazing = random.next();
    let r_upper = random.next();
    let r_door = random.next();
    let r_garage = random.next();
    let r_lites = random.next();
    let r_spout = random.next();
    let r_spout_colour = random.next();
    let r_meter = random.next();
    let r_dryer = random.next();
    let r_number = random.next();
    let r_lamp = random.next();
    let r_rail = random.next();
    let r_eyebrow_fin = random.next();
    let r_mailbox = random.next();
    let mut cx = close_context(plan, meta.s("kind").unwrap_or(""));
    let allowance = allowance_of(front);
    let fit = |want: f64, edge: &Edge| 0.03f64.max(want.min(allowance_of(edge) - 0.04));
    let fitf = |want: f64| fit(want, front);
    let glazing = if is_doelger { "double-hung" } else { pick(stucco_glazing(&style), r_glazing) };
    let frame_slot = cx.slot(plan, &["frame"]);
    let metal_slot = cx.slot(plan, &["metal", "iron", "frame"]);
    let trim_slot = cx.slot(plan, &["trim", "coping", "frame"]);
    let base_slot = cx.slot(plan, &["base", "trim"]);
    let tile_slot = cx.slot(plan, &["tile", "pitchedRoof"]);
    let door_slot = cx.slot(plan, &["door", "frame"]);
    let roller_slot = cx.slot(plan, &["roller", "door"]);
    let pipe_slot = if r_spout_colour < 0.55 { "wall".to_string() } else { metal_slot.clone() };
    let mut edges: Vec<&Edge> = vec![front];
    if entry_edge.index != front.index {
        edges.push(entry_edge);
    }
    let fs = frame_slot.as_str();
    let ms = metal_slot.as_str();

    // 1. Windows.
    let arches: Vec<Part> = plan.parts.iter().filter(|p| p.kind == "arch-infill").cloned().collect();
    let arch_over = |edge: &Edge, s0: f64, s1: f64, y1: f64| -> Option<Part> {
        arches.iter().find(|p| p.edge == Some(edge.index) && p.s0 >= s0 - 0.05 && p.s1 <= s1 + 0.05 && p.y1 >= y1 - 0.06 && p.y0 < y1).cloned()
    };
    let secondary: Vec<&Edge> = frame.edges.iter().filter(|e| e.role == "front-secondary" && e.index != entry_edge.index && !e.party).collect();
    let mut all_edges = edges.clone();
    all_edges.extend(secondary.iter().copied());
    let reveal_meta = meta.f("reveal").unwrap_or_else(|| st.num("reveal"));
    for edge in all_edges {
        let Some(record) = plan.edges.iter().find(|e| e.index == edge.index) else { continue };
        let ops = record.openings.clone();
        let on_secondary = !edges.iter().any(|e| e.index == edge.index);
        for op in &ops {
            if op.type_ != "punched" {
                continue;
            }
            let Some(lights) = opening_lights(plan, edge.index, op) else { continue };
            let w_at = lights.w_at;
            let upper = op.storey >= 2;
            cx.group = if on_secondary { "secondary-windows" } else { "sashes" }.into();
            if !lights.framed {
                close_ring(&cx, plan, edge, CK::TRIM, fs, "frame-restored", op.s0, op.s1, op.y0, op.y1, 0.065, w_at - 0.04, w_at + 0.04);
            }
            let sash_w = [w_at + 0.002, w_at + 0.03];
            let bar_w = [w_at + 0.001, w_at + 0.02];
            let bar = if glazing == "steel-horizontal" { 0.018 } else { 0.024 };
            let cols = &lights.cols;
            let rows = &lights.rows;
            let wide = cols.len() > 1;
            let muntin_group = if on_secondary { "secondary-windows" } else if upper { "upper-muntins" } else { "muntins" };
            for (ci, [a, b]) in cols.iter().enumerate() {
                let (a, b) = (*a, *b);
                for [c, d] in rows.iter() {
                    let (c, d) = (*c, *d);
                    let light_w = b - a;
                    let light_h = d - c;
                    if !(light_w > 0.2 && light_h > 0.2) {
                        continue;
                    }
                    let fixed_centre = wide && cols.len() >= 3 && ci == cols.len() / 2 && light_w > 1.0;
                    cx.group = if on_secondary { "secondary-windows" } else { "sashes" }.into();
                    if glazing == "double-hung" && rows.len() == 1 {
                        let mid = c + light_h * 0.52;
                        close_ring(&cx, plan, edge, CK::BAR, fs, "sash-upper", a, b, mid - 0.02, d, 0.045, sash_w[0], sash_w[1]);
                        close_ring(&cx, plan, edge, CK::BAR, fs, "sash-lower", a, b, c, mid + 0.02, 0.05, sash_w[0] + 0.025, sash_w[1] + 0.025);
                        cx.group = muntin_group.into();
                        let lites = if r_upper < 0.4 { 1.0 } else if r_upper < 0.75 { 2.0 } else { 3.0 };
                        if light_w > 0.55 {
                            close_grid(&cx, plan, edge, fs, "muntin", a + 0.045, b - 0.045, mid, d - 0.045, lites, 1.0, bar, bar_w[0], bar_w[1]);
                        }
                        continue;
                    }
                    if !fixed_centre {
                        let part = if glazing == "slider" { "slider-sash" } else { "sash" };
                        close_ring(&cx, plan, edge, CK::BAR, fs, part, a, b, c, d, if glazing == "steel-horizontal" { 0.03 } else { 0.045 }, sash_w[0], sash_w[1]);
                    }
                    if fixed_centre && glazing != "leaded" {
                        continue;
                    }
                    let ia = a + 0.045;
                    let ib = b - 0.045;
                    let ic = c + 0.05;
                    let id = d - 0.045;
                    if !(ib - ia > 0.15 && id - ic > 0.15) {
                        continue;
                    }
                    cx.group = muntin_group.into();
                    if glazing == "leaded" {
                        if fixed_centre {
                            let band = 0.45f64.min(light_h * 0.3);
                            cx.bx(plan, edge, CK::RAIL, fs, "leaded-band", [a, b, d - band - 0.02, d - band + 0.02, bar_w[0], bar_w[1]], None);
                            cx.group = "lattice".into();
                            leaded(&cx, plan, edge.into(), fs, "came", a, b, d - band, d, bar_w[0], bar_w[1]);
                        } else {
                            cx.group = "lattice".into();
                            leaded(&cx, plan, edge.into(), fs, "came", ia, ib, ic, id, bar_w[0], bar_w[1]);
                        }
                    } else if glazing == "casement-grid" || glazing == "french-grid" {
                        let cols_n = 1f64.max(4f64.min(js_round((ib - ia) / if glazing == "french-grid" { 0.26 } else { 0.32 })));
                        let rows_n = 1f64.max(6f64.min(js_round((id - ic) / if glazing == "french-grid" { 0.3 } else { 0.36 })));
                        close_grid(&cx, plan, edge, fs, "muntin", ia, ib, ic, id, cols_n, rows_n, bar, bar_w[0], bar_w[1]);
                    } else if glazing == "steel-horizontal" {
                        let rows_n = 2f64.max(6f64.min(js_round((id - ic) / 0.3)));
                        close_grid(&cx, plan, edge, fs, "steel-bar", ia, ib, ic, id, if light_w > 0.9 { 2.0 } else { 1.0 }, rows_n, bar, bar_w[0], bar_w[1]);
                    } else if glazing == "slider" && !wide {
                        let m = (ia + ib) / 2.0;
                        cx.bx(plan, edge, CK::BAR, fs, "meeting-stile", [m - 0.03, m + 0.03, ic, id, sash_w[0], sash_w[1] + 0.02], None);
                    }
                }
            }
            cx.group = if on_secondary { "secondary-windows" } else { "beads" }.into();
            let kit_sill = plan
                .parts
                .iter()
                .find(|p| p.kind == "sill" && p.edge == Some(edge.index) && p.storey == Some(op.storey as i64) && p.bay == Some(op.bay as i64) && p.y1 <= op.y0 + 0.02)
                .cloned();
            if let Some(ks) = kit_sill {
                let p = profile_points(&ks).iter().fold(f64::NEG_INFINITY, |m, q| m.max(q[0]));
                cx.bx(plan, edge, CK::TRIM, &ks.slot, "sill-drip", [ks.s0 + 0.01, ks.s1 - 0.01, ks.y0 - 0.014, ks.y0 + 0.002, p - 0.022, p - 0.004], None);
            } else {
                let p = fit(0.05, edge);
                let y = op.y0;
                let back = -reveal_meta + 0.005;
                let slot = if style == "tract-postwar" || style == "richmond-row" { fs } else { trim_slot.as_str() };
                cx.profile(
                    plan,
                    edge,
                    CK::TRIM,
                    slot,
                    "drip-sill",
                    op.s0 - 0.05,
                    op.s1 + 0.05,
                    vec![[back, y], [p, y - 0.018], [p, y - 0.055], [p - 0.018, y - 0.055], [p - 0.018, y - 0.04], [back, y - 0.04]],
                    None,
                );
            }
            let arch = arch_over(edge, op.s0, op.s1, op.y1);
            let spring = arch.as_ref().map(|a| plate_points(a)[0][1]).unwrap_or(op.y1);
            if spring - op.y0 > 0.3 {
                cx.column(plan, edge, CK::TRIM, "wall", "reveal-bead", bead_section(op.s0, -1.0), op.y0, spring, None);
                cx.column(plan, edge, CK::TRIM, "wall", "reveal-bead", bead_section(op.s1, 1.0), op.y0, spring, None);
            }
            if arch.is_none() {
                cx.profile(
                    plan,
                    edge,
                    CK::TRIM,
                    "wall",
                    "reveal-bead",
                    op.s0,
                    op.s1,
                    vec![[-0.045, op.y1], [-0.022, op.y1 - 0.014], [0.006, op.y1 - 0.006], [0.014, op.y1 + 0.022], [0.0, op.y1 + 0.045]],
                    None,
                );
            }
            cx.group = if on_secondary { "secondary-windows" } else { "beads" }.into();
            if let Some(a) = &arch {
                archivolt(&cx, plan, edge.into(), a, "wall");
            } else if style == "richmond-row" {
                let cw = 0.09;
                cx.bx(plan, edge, CK::TRIM, fs, "casing", [op.s0 - cw, op.s0, op.y0 - 0.04, op.y1 + cw, -0.01, 0.022], None);
                cx.bx(plan, edge, CK::TRIM, fs, "casing", [op.s1, op.s1 + cw, op.y0 - 0.04, op.y1 + cw, -0.01, 0.022], None);
                cx.profile(plan, edge, CK::TRIM, fs, "head-casing", op.s0 - cw - 0.03, op.s1 + cw + 0.03, trim_profile("stepped", fit(0.06, edge), 0.14, op.y1 + cw, -0.01), None);
            } else if style == "tract-postwar" && !is_doelger {
                cx.bx(plan, edge, CK::TRIM, fs, "head-flashing", [op.s0 - 0.03, op.s1 + 0.03, op.y1, op.y1 + 0.03, -0.01, fit(0.03, edge)], None);
            } else if style == "tract-moderne" && !is_doelger && r_eyebrow_fin < 0.6 {
                cx.bx(plan, edge, CK::TRIM, "wall", "head-fin", [op.s0 - 0.12, op.s1 + 0.12, op.y1 + 0.06, op.y1 + 0.11, -0.01, fit(0.18, edge)], None);
            } else if !is_doelger && !plan.parts.iter().any(|p| p.kind == "eyebrow" && p.edge == Some(edge.index) && p.s0 <= op.s0 && p.s1 >= op.s1 && (p.y0 - op.y1).abs() < 0.2) {
                cx.profile(plan, edge, CK::TRIM, "wall", "drip-cap", op.s0 - 0.06, op.s1 + 0.06, trim_profile_d("sloped", fit(0.045, edge), 0.09, op.y1 + 0.02), None);
            }
        }
    }

    // Glass block.
    if st.truthy("glassBlock") {
        cx.group = "muntins".into();
        for edge in &edges {
            let (_, ops) = record_for(plan, edge.index);
            for op in &ops {
                let Some(pane) = plan.parts.iter().find(|p| p.kind == "glass" && p.meta.s("opening") == Some(op.id.as_str()) && p.slot == "glassBlock").cloned() else { continue };
                close_grid(
                    &cx,
                    plan,
                    *edge,
                    fs,
                    "block-joint",
                    pane.s0,
                    pane.s1,
                    pane.y0,
                    pane.y1,
                    2f64.max(js_round((pane.s1 - pane.s0) / 0.2)),
                    2f64.max(js_round((pane.y1 - pane.y0) / 0.2)),
                    0.016,
                    pane.w1,
                    pane.w1 + 0.012,
                );
            }
        }
    }

    // 2. The entry.
    cx.group = "door".into();
    if let Some(entry) = entry {
        let leaf_parts: Vec<Part> = plan.parts.iter().filter(|p| p.kind == "door-leaf" && p.meta.s("aperture") == Some(entry.id.as_str())).cloned().collect();
        if !leaf_parts.is_empty() {
            let s0 = leaf_parts.iter().fold(f64::INFINITY, |m, p| m.min(p.s0));
            let s1 = leaf_parts.iter().fold(f64::NEG_INFINITY, |m, p| m.max(p.s1));
            let y0 = leaf_parts.iter().fold(f64::INFINITY, |m, p| m.min(p.y0));
            let y1 = leaf_parts.iter().fold(f64::NEG_INFINITY, |m, p| m.max(p.y1));
            let face = leaf_parts.iter().fold(f64::NEG_INFINITY, |m, p| m.max(p.w1));
            let glazed = leaf_parts.iter().any(|p| p.meta.truthy("glazed"));
            let glass_slot = cx.slot(plan, &["glass", "doorGlass"]);
            let dstyle = if glazed { "flush" } else if is_doelger { "arched-panel" } else { pick(door_styles(&style), r_door) };
            door_leaf_detail(
                &cx,
                plan,
                entry_edge,
                dstyle,
                &DoorLeaf { s0, s1, y0, y1, face, door_slot: &door_slot, metal_slot: ms, frame_slot: fs, glass_slot: &glass_slot, hinge_left: true },
            );
            let fw = 0.07;
            let cw = [face + 0.03, face + 0.05];
            let casing_slot = if is_doelger { fs } else { door_slot.as_str() };
            let (cs0, cs1) = if is_doelger {
                ((s0 - fw - 0.03).max(entry.s0), (s1 + fw + 0.03).min(entry.s1))
            } else {
                (entry.s0, entry.s1)
            };
            cx.bx(plan, entry_edge, CK::TRIM, casing_slot, "door-casing", [cs0, cs0 + fw + 0.03, y0 - 0.02, y1 + 0.1, cw[0], cw[1]], None);
            cx.bx(plan, entry_edge, CK::TRIM, casing_slot, "door-casing", [cs1 - fw - 0.03, cs1, y0 - 0.02, y1 + 0.1, cw[0], cw[1]], None);
            cx.bx(plan, entry_edge, CK::TRIM, casing_slot, "door-casing", [cs0, cs1, y1, y1 + 0.12, cw[0], cw[1]], None);
        }
        let steps: Vec<Part> = plan.parts.iter().filter(|p| p.kind == "stoop-step" && p.edge == Some(entry_edge.index)).cloned().collect();
        let stoop = json!({ "stoop": true });
        let nosing_lift = if open_bay_windows() { 0.002 } else { 0.0 };
        let nosing_slot = if is_doelger { "terrazzo" } else { "base" };
        for step in &steps {
            cx.bx(
                plan,
                entry_edge,
                CK::TRIM,
                nosing_slot,
                "nosing",
                [step.s0, step.s1, step.y1 - 0.035, step.y1 + nosing_lift, step.w1 - 0.01, (step.w1 + 0.02).min(fit(step.w1 + 0.02, entry_edge))],
                Some(&stoop),
            );
        }
        let stoop_outside = meta.f("stoopOutside").unwrap_or(0.0);
        if steps.len() >= 2 || (!steps.is_empty() && stoop_outside > 0.0) {
            let top = steps.iter().fold(f64::NEG_INFINITY, |m, p| m.max(p.y1));
            let raw_bottom = steps.iter().fold(f64::INFINITY, |m, p| m.min(p.y0));
            let bottom = if is_doelger { raw_bottom.max(entry.y0) } else { raw_bottom };
            let reach = steps.iter().fold(f64::NEG_INFINITY, |m, p| m.max(p.w1));
            let back = -meta.f("porchRecess").unwrap_or(PORCH_RECESS_M) + 0.1;
            let side = if r_rail < 0.5 { entry.s0 + 0.05 } else { entry.s1 - 0.09 };
            let rail_top = 0.9;
            let rail_slot = if is_doelger_open_stair { fs } else { ms };
            let lo = [(back + 0.2).max(reach - 0.06), bottom + 0.02 + RISER_M];
            let hi_w = if is_doelger {
                steps.iter().fold(f64::INFINITY, |m, p| m.min(p.w1)).max(back + 0.05)
            } else {
                back + 0.05
            };
            let hi = [hi_w, top];
            cx.bx(plan, entry_edge, CK::BAR, rail_slot, "rail-post", [side, side + 0.04, lo[1] - RISER_M, lo[1] + rail_top, lo[0] - 0.04, lo[0]], Some(&stoop));
            cx.bx(plan, entry_edge, CK::BAR, rail_slot, "rail-post", [side, side + 0.04, hi[1], hi[1] + rail_top, hi[0], hi[0] + 0.04], Some(&stoop));
            cx.section(
                plan,
                entry_edge,
                CK::RAIL,
                rail_slot,
                "handrail",
                vec![[lo[0], lo[1] + rail_top - 0.045], [hi[0], hi[1] + rail_top - 0.045], [hi[0], hi[1] + rail_top], [lo[0], lo[1] + rail_top]],
                side - 0.005,
                side + 0.045,
                Some(&stoop),
            );
            cx.section(
                plan,
                entry_edge,
                CK::RAIL,
                rail_slot,
                "handrail",
                vec![[lo[0], lo[1] + 0.12], [hi[0], hi[1] + 0.12], [hi[0], hi[1] + 0.15], [lo[0], lo[1] + 0.15]],
                side + 0.005,
                side + 0.035,
                Some(&stoop),
            );
        }
        cx.group = "fixtures".into();
        let (ebays, _) = record_for(plan, entry_edge.index);
        let entry_bay = meta.f("entryBay").unwrap_or(-1.0);
        let bay = if entry_bay >= 0.0 { ebays.get(entry_bay as usize) } else { None };
        let left = bay.map(|b| entry.s0 - b.s0).unwrap_or(0.3);
        let right = bay.map(|b| b.s1 - entry.s1).unwrap_or(0.3);
        let lamp_left = if r_lamp < 0.5 { left >= 0.22 } else { right < 0.22 };
        let lamp_s = if lamp_left { entry.s0 - 0.2f64.min(left / 2.0) } else { entry.s1 + 0.2f64.min(right / 2.0) };
        let num_s = if lamp_left { entry.s1 + 0.2f64.min(right / 2.0) } else { entry.s0 - 0.2f64.min(left / 2.0) };
        let lamp_y = (entry.y1 - 0.45).max(lift + PEDESTRIAN_HEADROOM_M + 0.18);
        let ee = entry_edge;
        if !is_doelger_tunnel && (if lamp_left { left } else { right }) >= 0.16 {
            cx.bx(plan, ee, CK::FIXTURE, ms, "lamp-plate", [lamp_s - 0.06, lamp_s + 0.06, lamp_y - 0.1, lamp_y + 0.12, -0.005, 0.02], None);
            cx.bx(plan, ee, CK::FIXTURE, ms, "lamp-arm", [lamp_s - 0.012, lamp_s + 0.012, lamp_y - 0.01, lamp_y + 0.015, 0.02, fit(0.1, ee)], None);
            cx.bx(plan, ee, CK::FIXTURE, fs, "lamp", [lamp_s - 0.065, lamp_s + 0.065, lamp_y - 0.17, lamp_y + 0.07, fit(0.06, ee), fit(0.19, ee)], None);
            cx.bx(plan, ee, CK::FIXTURE, ms, "lamp-cap", [lamp_s - 0.08, lamp_s + 0.08, lamp_y + 0.07, lamp_y + 0.1, fit(0.05, ee), fit(0.2, ee)], None);
        }
        let other = if lamp_left { right } else { left };
        if other >= 0.14 {
            let digits = if r_number < 0.3 { 3 } else { 4 };
            let ny = entry.y1 - 0.2;
            let pw = 0.05 * digits as f64 + 0.04;
            if pw < other + 0.2 {
                cx.bx(plan, ee, CK::FIXTURE, fs, "number-plate", [num_s - pw / 2.0, num_s + pw / 2.0, ny - 0.07, ny + 0.07, -0.005, 0.012], None);
                for d in 0..digits {
                    let ds = num_s - pw / 2.0 + 0.02 + 0.05 * d as f64 + 0.008;
                    cx.bx(plan, ee, CK::FIXTURE, ms, "number-digit", [ds, ds + 0.034, ny - 0.045, ny + 0.045, 0.012, 0.02], None);
                }
            }
            if r_mailbox < 0.65 {
                let my = (entry.y0 + 1.05).max(ny - 0.75);
                cx.bx(plan, ee, CK::FIXTURE, ms, "mailbox", [num_s - 0.13, num_s + 0.13, my, my + 0.32, -0.005, fit(0.09, ee)], None);
                cx.bx(plan, ee, CK::FIXTURE, ms, "mailbox-lid", [num_s - 0.145, num_s + 0.145, my + 0.32, my + 0.35, -0.005, fit(0.11, ee)], None);
            }
        }
    }

    // 3. The garage.
    cx.group = "garage".into();
    if let Some(garage) = garage {
        if let Some(door) = plan.parts.iter().find(|p| p.kind == "roller-door" && p.meta.s("opening") == Some(garage.id.as_str())).cloned() {
            let gstyle = if is_doelger { "short-panel" } else { pick(&GARAGE_STYLES, r_garage) };
            let face = door.w1 + 0.03;
            let mut joints: Vec<f64> = plan
                .parts
                .iter()
                .filter(|p| p.kind == "roller-slat" && p.edge == Some(front.index) && p.s0 >= door.s0 - 1e-3 && p.s1 <= door.s1 + 1e-3)
                .map(|p| (p.y0 + p.y1) / 2.0)
                .collect();
            joints.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
            let mut cuts = vec![door.y0 + 0.08];
            cuts.extend(joints);
            cuts.push(door.y1);
            let glass_slot = cx.slot(plan, &["glass", "doorGlass"]);
            // a door the plan has already glazed takes no second row of lites under the first
            let glazed = plan.parts.iter().any(|p| {
                p.kind == "glass" && p.edge == Some(front.index) && p.storey == Some(0) && p.s0 >= door.s0 - 0.05 && p.s1 <= door.s1 + 0.05 && p.y1 <= door.y1 + 0.05
            });
            garage_door_detail(&cx, plan, front, gstyle, &Curtain { s0: door.s0, s1: door.s1 }, &cuts, face, &roller_slot, ms, &glass_slot, (is_doelger || r_lites < 0.3) && !glazed);
            let arch = arch_over(front, garage.s0, garage.s1, garage.y1);
            let top = arch.as_ref().map(|a| plate_points(a)[0][1]).unwrap_or(garage.y1);
            cx.bx(plan, front, CK::TRIM, ms, "weatherstrip", [door.s0, door.s0 + 0.03, door.y0, door.y1, door.w1, door.w1 + 0.045], None);
            cx.bx(plan, front, CK::TRIM, ms, "weatherstrip", [door.s1 - 0.03, door.s1, door.y0, door.y1, door.w1, door.w1 + 0.045], None);
            cx.bx(plan, front, CK::TRIM, ms, "weatherstrip", [door.s0, door.s1, door.y1 - 0.03, door.y1, door.w1, door.w1 + 0.045], None);
            let cw = 0.1;
            let head = if arch.is_some() { 0.0 } else { cw };
            cx.bx(plan, front, CK::TRIM, &trim_slot, "garage-casing", [garage.s0 - cw, garage.s0, garage.y0, top + head, -0.01, fitf(0.025)], None);
            cx.bx(plan, front, CK::TRIM, &trim_slot, "garage-casing", [garage.s1, garage.s1 + cw, garage.y0, top + head, -0.01, fitf(0.025)], None);
            match &arch {
                None => {
                    cx.bx(plan, front, CK::TRIM, &trim_slot, "garage-casing", [garage.s0 - cw, garage.s1 + cw, garage.y1, garage.y1 + cw, -0.01, fitf(0.025)], None);
                }
                Some(a) => archivolt(&cx, plan, front.into(), a, "wall"),
            }
        }
    }

    // 4. Roof edge.
    cx.group = "roof-edge".into();
    let copings: Vec<Part> = plan.parts.iter().filter(|p| p.kind == "coping" && matches!(p.shape, Shape::Profile(_))).cloned().collect();
    for c in &copings {
        let Some(edge) = c.edge.and_then(|i| frame.edges.get(i)) else { continue };
        let pr = profile_points(c);
        let w0 = pr.iter().fold(f64::INFINITY, |m, q| m.min(q[0]));
        let w1 = pr.iter().fold(f64::NEG_INFINITY, |m, q| m.max(q[0]));
        let y0 = pr.iter().fold(f64::INFINITY, |m, q| m.min(q[1]));
        let y1 = pr.iter().fold(f64::NEG_INFINITY, |m, q| m.max(q[1]));
        let out = (w1 + 0.025).min(fit(w1 + 0.025, edge));
        cx.profile(
            plan,
            edge,
            CK::TRIM,
            &c.slot,
            "coping-cap",
            c.s0 - 0.012,
            c.s1 + 0.012,
            vec![
                [out, y0 - 0.022],
                [out, y1 + 0.02],
                [w0 - 0.02, y1 + 0.006],
                [w0 - 0.02, y0 - 0.022],
                [w0 - 0.006, y0 - 0.022],
                [w0 - 0.006, y0 - 0.004],
                [out - 0.016, y0 - 0.004],
                [out - 0.016, y0 - 0.022],
            ],
            None,
        );
        if edge.index == front.index && !is_doelger_tunnel && st.s("coping") == Some("cast-stone-trim") {
            cx.profile(plan, edge, CK::TRIM, "wall", "bed-moulding", 0.0, edge.length, trim_profile_d("cove", fitf(0.05), 0.09, y0 - 0.16), None);
        }
    }
    let l = front.length;
    let slopes: Vec<Part> = plan
        .parts
        .iter()
        .filter(|p| (p.kind == "roof-slope" || p.kind == "eyebrow") && matches!(p.shape, Shape::Profile(_)) && p.edge.and_then(|e| frame.edges.get(e)).is_some())
        .cloned()
        .collect();
    let is_tile = |p: &Part| plan.materials.get(&p.slot).map(|s| s == "clay-barrel-tile").unwrap_or(false);
    let ribbed: Vec<Part> = slopes.iter().filter(|p| is_tile(p)).cloned().collect();
    let coursed: Vec<Part> = slopes.iter().filter(|p| !is_tile(p)).cloned().collect();
    let base_cost = total_triangles(plan, close_part_triangles);
    let columns = ribbed.iter().fold(0.0, |n, p| n + 1f64.max(((p.s1 - p.s0) / if p.kind == "roof-slope" { 0.22 } else { 0.17 }).floor()));
    let spare = STUCCO_ROW_CLOSE_TRIANGLE_BUDGET - ROOF_PLANT_RESERVE_TRI - base_cost - 1400.0;
    let segments = if columns != 0.0 { 1f64.max(4f64.min((spare / (columns * 12.0)).floor() - 1.0)) } else { 1.0 };
    for p in &ribbed {
        let edge = &frame.edges[p.edge.unwrap()];
        let (lo, hi) = slope_of(p);
        let (Some(lo), Some(hi)) = (lo, hi) else { continue };
        if !(lo[0] - hi[0] > 0.12) {
            continue;
        }
        let is_roof = p.kind == "roof-slope";
        cx.group = if segments > 1.0 && is_roof { "tile-steps" } else { "tile-ribs" }.into();
        let opts = if is_roof {
            RibOpts { segments: segments as usize, roof: true, pitch: 0.22, width: 0.12, over: 0f64.max(0.04f64.min(fit(lo[0] + 0.04, edge) - lo[0])), rise: 0.045 }
        } else {
            RibOpts { segments: 1, roof: p.meta.truthy("roof"), pitch: 0.17, width: 0.1, over: 0f64.max(0.03f64.min(fit(lo[0] + 0.03, edge) - lo[0])), rise: 0.032 }
        };
        tile_ribs(&cx, plan, edge, &p.slot, "cover-tile", p.s0 + 0.04, p.s1 - 0.04, lo, hi, &opts);
        cx.group = "tile-ribs".into();
        if is_roof {
            cx.profile(
                plan,
                edge,
                CK::COURSE,
                &p.slot,
                "ridge-tile",
                p.s0,
                p.s1,
                vec![[hi[0] - 0.08, hi[1] - 0.01], [hi[0] + 0.08, hi[1] - 0.01], [hi[0] + 0.06, hi[1] + 0.07], [hi[0], hi[1] + 0.1], [hi[0] - 0.06, hi[1] + 0.07]],
                Some(&json!({ "roof": true })),
            );
        }
    }
    for p in &coursed {
        let edge = &frame.edges[p.edge.unwrap()];
        let (lo, hi) = slope_of(p);
        let (Some(lo), Some(hi)) = (lo, hi) else { continue };
        if !(lo[0] - hi[0] > 0.12) || p.kind != "roof-slope" {
            continue;
        }
        cx.group = "tile-ribs".into();
        let exposure = if plan.materials.get(&p.slot).map(|s| s == "cedar-shingle").unwrap_or(false) { 0.16 } else { 0.2 };
        shingle_courses(&cx, plan, edge, &p.slot, "shingle-course", p.s0, p.s1, lo, hi, exposure);
        cx.profile(
            plan,
            edge,
            CK::COURSE,
            &p.slot,
            "ridge-cap",
            p.s0,
            p.s1,
            vec![[hi[0] - 0.12, hi[1] - 0.01], [hi[0] + 0.12, hi[1] - 0.01], [hi[0], hi[1] + 0.05]],
            Some(&json!({ "roof": true })),
        );
    }
    let eave = slopes.iter().find(|p| p.kind == "roof-slope" && p.edge == Some(front.index));
    let spout_s = if is_doelger {
        if meta.f("entryBay").unwrap_or(0.0) == 0.0 { 0.10 } else { l - 0.10 }
    } else if r_spout < 0.5 {
        0.12
    } else {
        l - 0.12
    };
    let pent_or_pitched = meta.truthy("pitched") || st.truthy("pent");
    if let Some(eave) = eave {
        let (lo, _) = slope_of(eave);
        let lo = lo.unwrap_or([f64::NAN, f64::NAN]);
        let y_e = profile_points(eave).iter().fold(f64::INFINITY, |m, q| m.min(q[1]));
        let outer = (lo[0] + 0.12).min(allowance - 0.03);
        let inner = outer - 0.14;
        cx.group = "roof-edge".into();
        let y_g = y_e - 0.02;
        cx.profile(
            plan,
            front,
            CK::TRIM,
            &pipe_slot,
            "gutter",
            0.02,
            l - 0.02,
            vec![
                [inner, y_g],
                [inner + 0.01, y_g - 0.07],
                [inner + 0.035, y_g - 0.1],
                [outer - 0.035, y_g - 0.1],
                [outer - 0.005, y_g - 0.06],
                [outer, y_g + 0.01],
                [outer - 0.012, y_g + 0.01],
                [inner + 0.012, y_g],
            ],
            None,
        );
        if style != "tract-postwar" && style != "tract-moderne" {
            cx.group = "corbels".into();
            let n = 2f64.max(js_round(l / 0.62)) as usize;
            let d = 0.08f64.max((inner - 0.02).min(0.26));
            for k in 0..n {
                let s = 0.3 + ((l - 0.6) * k as f64) / 1f64.max(n as f64 - 1.0);
                cx.profile(plan, front, CK::BRACKET, "wall", "eave-corbel", s - 0.05, s + 0.05, vec![[-0.01, y_e], [d, y_e], [d, y_e - 0.07], [d * 0.45, y_e - 0.2], [-0.01, y_e - 0.24]], None);
            }
        }
        cx.group = "roof-edge".into();
        let mid = (inner + outer) / 2.0;
        downspout(&cx, plan, front, &pipe_slot, spout_s, y_e - 0.1, lift, fitf(0.13), Some([mid, y_e - 0.1]));
    } else if !pent_or_pitched && copings.iter().any(|c| c.edge == Some(front.index)) {
        cx.group = "roof-edge".into();
        cx.bx(plan, front, CK::FIXTURE, ms, "scupper", [spout_s - 0.1, spout_s + 0.1, wall_top + 0.02, wall_top + 0.12, -0.01, fitf(0.07)], None);
        cx.bx(plan, front, CK::FIXTURE, &pipe_slot, "conductor-head", [spout_s - 0.13, spout_s + 0.13, wall_top - 0.3, wall_top, 0.0, fitf(0.17)], None);
        downspout(&cx, plan, front, &pipe_slot, spout_s, wall_top - 0.3, lift, fitf(0.13), None);
    }

    // 5. Storybook false gable: a louvred vent and a finial.
    if let Some(gp) = plan.parts.iter().find(|p| p.kind == "gable").cloned() {
        cx.group = "fixtures".into();
        let pts = plate_points(&gp);
        let mut apex = pts[0];
        for q in pts.iter().skip(1) {
            if q[1] > apex[1] {
                apex = *q;
            }
        }
        let vy = (wall_top + apex[1]) / 2.0 + 0.1;
        let roof = json!({ "roof": true });
        if apex[1] - wall_top > 0.9 {
            cx.bx(plan, front, CK::FIXTURE, "wall", "gable-vent", [apex[0] - 0.16, apex[0] + 0.16, vy - 0.16, vy + 0.16, 0.02, 0.05], Some(&roof));
            for k in 0..4 {
                let y = vy - 0.12 + k as f64 * 0.075;
                cx.bx(plan, front, CK::COURSE, ms, "vent-louvre", [apex[0] - 0.12, apex[0] + 0.12, y, y + 0.025, 0.03, 0.06], Some(&roof));
            }
        }
        cx.bx(plan, front, CK::FIXTURE, &tile_slot, "finial", [apex[0] - 0.05, apex[0] + 0.05, apex[1], apex[1] + 0.22, -0.1, 0.06], Some(&roof));
    }
    let bay_head = plan.parts.iter().find(|p| p.kind == "bay" && p.meta.s("part") == Some("moderne-bay-head")).cloned();
    let bay_apron = plan.parts.iter().find(|p| p.kind == "bay" && p.meta.s("part") == Some("moderne-bay-apron")).cloned();
    if let (Some(bh), Some(ba)) = (bay_head, bay_apron) {
        cx.group = "beads".into();
        let grow = |points: &[P2], by: f64| -> Vec<P2> {
            let n = points.len() as f64;
            let c = points.iter().fold(P2::new(0.0, 0.0), |a, q| P2::new(a.x + q.x / n, a.z + q.z / n));
            points
                .iter()
                .map(|q| {
                    let p2 = frame.to_plan(q.x, q.z);
                    let front_z = frame.to_plan(front.start.x, front.start.z).z;
                    let out = if p2.z - front_z > 0.01 { by } else { 0.0 };
                    let dx = q.x - c.x;
                    let dz = q.z - c.z;
                    let len = {
                        let l = dx.hypot(dz);
                        if l == 0.0 || l.is_nan() { 1.0 } else { l }
                    };
                    P2::new(q.x + (dx / len) * out, q.z + (dz / len) * out)
                })
                .collect()
        };
        let head_pts = match &bh.shape {
            Shape::Prism(p) => p.clone(),
            _ => vec![],
        };
        let fin = grow(&head_pts, 0.08f64.min(0.02f64.max(frame_allowance(frame) - MODERNE_BAY_DEPTH_M - 0.06)));
        cx.prism(plan, CK::TRIM, "wall", "bay-fin", fin.clone(), bh.y1 - 0.05, bh.y1);
        cx.prism(plan, CK::TRIM, "wall", "bay-sill-fin", fin, ba.y1 - 0.04, ba.y1);
    }

    // 6. Services.
    cx.group = "fixtures".into();
    let (_, front_ops) = record_for(plan, front.index);
    let mut ground_ops: Vec<&OpeningRecord> = front_ops.iter().filter(|o| o.storey == 0).collect();
    ground_ops.sort_by(|a, b| a.s0.partial_cmp(&b.s0).unwrap_or(std::cmp::Ordering::Equal));
    let mut gaps: Vec<[f64; 2]> = vec![];
    let mut cursor = 0.25;
    for o in &ground_ops {
        if o.s0 - 0.14 - cursor >= 0.42 {
            gaps.push([cursor, o.s0 - 0.14]);
        }
        cursor = f64::max(cursor, o.s1 + 0.14 + 0.1);
    }
    if l - 0.25 - cursor >= 0.42 {
        gaps.push([cursor, l - 0.25]);
    }
    let usable: Vec<[f64; 2]> = gaps.iter().filter(|[a, b]| !(spout_s > a - 0.15 && spout_s < b + 0.15) || b - a > 0.9).copied().collect();
    if !usable.is_empty() && !meta.truthy("retail") {
        let ui = (r_meter * usable.len() as f64).floor() as usize;
        let [a, b] = usable[ui % usable.len()];
        let c = if (spout_s - a).abs() < (spout_s - b).abs() { (b - 0.2).min(a + 0.35) } else { (a + 0.2).max(b - 0.35) };
        if r_dryer < 0.7 {
            let other = if usable.len() > 1 { Some(usable[(ui + 1) % usable.len()]) } else { None };
            let ds = match other {
                Some(o) => (o[0] + o[1]) / 2.0,
                None => {
                    if c < (a + b) / 2.0 {
                        b - 0.12
                    } else {
                        a + 0.12
                    }
                }
            };
            if other.is_some() || b - a >= 0.95 {
                cx.bx(plan, front, CK::FIXTURE, ms, "dryer-vent", [ds - 0.08, ds + 0.08, lift + 0.42, lift + 0.58, -0.005, fitf(0.09)], None);
                cx.bx(plan, front, CK::FIXTURE, ms, "dryer-flap", [ds - 0.07, ds + 0.07, lift + 0.43, lift + 0.48, fitf(0.09), fitf(0.1)], None);
            }
        }
    }
    // Water table.
    cx.group = "base".into();
    if !meta.truthy("retail") {
        for edge in &edges {
            let (_, ops) = record_for(plan, edge.index);
            let mut cuts_at: Vec<[f64; 2]> = ops
                .iter()
                .filter(|o| o.storey == 0 && (o.type_ == "roller" || o.type_ == "entrance" || o.type_ == "storefront"))
                .map(|o| {
                    let pad = if o.type_ == "roller" { 0.1 } else { 0.0 };
                    [o.s0 - pad, o.s1 + pad]
                })
                .collect();
            cuts_at.sort_by(|p, q| p[0].partial_cmp(&q[0]).unwrap_or(std::cmp::Ordering::Equal));
            cuts_at.push([edge.length, edge.length]);
            let mut s = 0.0f64;
            for [a0, b] in cuts_at {
                let a = a0.min(edge.length);
                if a - s > 0.12 {
                    cx.profile(plan, *edge, CK::TRIM, &base_slot, "water-table", s, a, trim_profile("sloped", fit(0.03, edge), 0.32, lift, -0.01), None);
                }
                s = s.max(b);
            }
        }
    }
    // Corner beads.
    cx.group = "beads".into();
    let front_copings: Vec<&Part> = copings.iter().filter(|c| c.edge == Some(front.index)).collect();
    let bead_top = if front_copings.is_empty() { wall_top } else { front_copings.iter().fold(f64::INFINITY, |m, c| m.min(c.y0)) };
    let bead_from = lift + PEDESTRIAN_HEADROOM_M;
    if front.convex_start && bead_top - bead_from > 0.3 {
        cx.column(plan, front, CK::TRIM, "wall", "corner-bead", bead_section(0.0, 1.0), bead_from, bead_top, None);
    }
    if front.convex_end && bead_top - bead_from > 0.3 {
        cx.column(plan, front, CK::TRIM, "wall", "corner-bead", bead_section(l, -1.0), bead_from, bead_top, None);
    }

    let close_budget = if is_doelger { 11200.0 } else { STUCCO_ROW_CLOSE_TRIANGLE_BUDGET };
    let drops = fit_close_budget(plan, close_budget - ROOF_PLANT_RESERVE_TRI, &STUCCO_CLOSE_DROP_ORDER);
    json!({ "glazing": glazing, "tileSegments": segments, "drops": drops })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::city::KitCity;
    use crate::pipeline::plan_building;

    #[test]
    fn canted_bay_corners_are_closed_and_the_garage_has_one_row_of_lites() {
        let _flags = crate::house_plans::tests::FLAG_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let prev_open = open_bay_windows();
        let prev_doelger = crate::house_plans::doelger_blueprint();
        let root = crate::repo_root().expect("repo root");
        let (_, kc) = KitCity::load(&root).expect("city");
        set_open_bay_windows(true);
        for doelger in [true, false] {
            crate::house_plans::set_doelger_blueprint(doelger);
            let panes = |p: &crate::pipeline::Planned| {
                p.plan.parts.iter().filter(|x| x.kind == "glass" && x.storey == Some(1) && x.meta.s("part") == Some("canted-bay-window")).count()
            };
            let house = (0..kc.records.len())
                .filter(|i| !kc.excluded.contains(i))
                .filter_map(|i| plan_building(&kc.records[i], &kc.world, i as u32, 0.0))
                .find(|p| p.classified.archetype == crate::classify::STUCCO_ROW && p.spec["archetype"].get("doelgerVariant").is_some() == doelger && panes(p) == 3)
                .expect("a stucco row with a 3-part canted bay");
            let parts = &house.plan.parts;
            let jambs: Vec<&Part> = parts
                .iter()
                .filter(|p| p.kind == "frame" && p.storey == Some(1) && p.meta.s("part") == Some("canted-bay-window") && p.y1 - p.y0 > 0.8)
                .collect();
            assert_eq!(jambs.len(), 6, "two jambs a facet");
            let ends: Vec<(usize, [f64; 2])> = jambs
                .iter()
                .enumerate()
                .flat_map(|(i, p)| {
                    [p.s0, p.s1].map(|s| {
                        let (x, z) = p.basis.at(s, 0.0);
                        (i, [x, z])
                    })
                })
                .collect();
            let met = ends
                .iter()
                .enumerate()
                .flat_map(|(k, a)| ends[k + 1..].iter().map(move |b| (a, b)))
                .filter(|(a, b)| a.0 != b.0 && (a.1[0] - b.1[0]).hypot(a.1[1] - b.1[1]) < 0.002)
                .count();
            assert_eq!(met, 2, "the facets meet at both front corners (doelger {doelger})");
            let fb = house.frame.edge_for_role("front").expect("front").basis;
            let at_wall = ends.iter().filter(|e| ((e.1[0] - fb.origin[0]) * fb.n[0] + (e.1[1] - fb.origin[1]) * fb.n[1]).abs() < 0.002).count();
            assert_eq!(at_wall, 2, "the side facets reach the front wall (doelger {doelger})");
            if doelger {
                let head = parts.iter().find(|p| p.meta.s("part") == Some("canted-bay-head")).expect("head band");
                assert!((head.y0 - jambs[0].y1).abs() < 0.002, "no slot under the head: {} vs {}", head.y0, jambs[0].y1);
                let door = parts.iter().find(|p| p.kind == "roller-door").expect("garage door");
                assert!(
                    !parts.iter().any(|p| p.meta.s("part") == Some("door-lite") && p.edge == door.edge && p.s0 >= door.s0 && p.s1 <= door.s1),
                    "the glazed garage door takes no second row of lites"
                );
                let lites: Vec<&Part> = parts.iter().filter(|p| p.kind == "glass" && p.edge == door.edge && p.storey == Some(0) && p.s0 >= door.s0 && p.s1 <= door.s1).collect();
                assert!(!lites.is_empty(), "the garage door has lites");
                for l in &lites {
                    let (s, y) = (l.s0 + 0.3 * (l.s1 - l.s0), (l.y0 + l.y1) * 0.5);
                    assert!(
                        !parts.iter().any(|p| p.kind == "frame" && p.edge == l.edge && p.w1 > l.w1 && (p.s0..p.s1).contains(&s) && (p.y0..p.y1).contains(&y)),
                        "nothing stands before the glass"
                    );
                }
            }
        }
        crate::house_plans::set_doelger_blueprint(prev_doelger);
        set_open_bay_windows(prev_open);
    }

    /// The tallest strip of wall behind a storey's bay glass, hanging below the glass's own head
    /// or standing above its sill (m): [at the opening made for the bay, at the window of a
    /// neighbouring part of the front that the bay's side stands before].
    fn wall_behind_the_glass(house: &crate::pipeline::Planned) -> [f64; 2] {
        let parts = &house.plan.parts;
        let front = house.frame.edge_for_role("front").expect("front");
        let elevation = crate::elevation::resolve_elevation(&house.spec, front);
        let own_window = |w: &Part| {
            let spec = w.bay.and_then(|b| elevation["bays"].get(b as usize)).map(|b| &b["storeys"][w.storey.unwrap_or(0).to_string()]);
            full_bay_openings() && spec.is_some_and(|x| x["behindBay"] != json!(true))
        };
        let across = |p: &Part| -> [f64; 2] {
            let along = |s: f64| {
                let (x, z) = p.basis.at(s, 0.0);
                (x - front.basis.origin[0]) * front.basis.u[0] + (z - front.basis.origin[1]) * front.basis.u[1]
            };
            let (a, b) = (along(p.s0), along(p.s1));
            [a.min(b), a.max(b)]
        };
        let mut tallest = [0.0f64; 2];
        for g in parts.iter().filter(|p| p.kind == "glass" && p.meta.s("part") == Some("canted-bay-window")) {
            let [a, b] = across(g);
            for w in parts.iter().filter(|p| p.kind == "wall" && p.edge == Some(front.index) && p.storey == g.storey && p.w1 <= 0.001) {
                if w.s0 >= b - 0.1 || w.s1 <= a + 0.1 {
                    continue;
                }
                let middle = (g.y0 + g.y1) / 2.0;
                let strip = if w.y0 > middle {
                    g.y1 - w.y0
                } else if w.y1 < middle {
                    w.y1 - g.y0
                } else {
                    continue;
                };
                let t = &mut tallest[own_window(w) as usize];
                *t = t.max(strip);
            }
        }
        tallest
    }

    #[test]
    fn full_bay_openings_leave_no_wall_behind_the_bays_glass() {
        let _flags = crate::house_plans::tests::FLAG_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        /// Puts the switches back, also when a check below fails.
        struct Before(bool, bool, bool);
        impl Drop for Before {
            fn drop(&mut self) {
                set_open_bay_windows(self.0);
                crate::house_plans::set_doelger_blueprint(self.1);
                set_full_bay_openings(self.2);
            }
        }
        let before = Before(open_bay_windows(), crate::house_plans::doelger_blueprint(), full_bay_openings());
        assert!(!before.2, "off by default");
        let root = crate::repo_root().expect("repo root");
        let (_, kc) = KitCity::load(&root).expect("city");
        crate::house_plans::set_doelger_blueprint(true);
        set_open_bay_windows(true);
        assert!(!cache_tag().contains("full-bay-openings"));
        let plan = |i: usize| plan_building(&kc.records[i], &kc.world, i as u32, 0.0);
        let canted: Vec<usize> = (0..kc.records.len())
            .filter(|i| !kc.excluded.contains(i))
            .filter(|&i| {
                plan(i).is_some_and(|p| {
                    p.classified.archetype == crate::classify::STUCCO_ROW
                        && p.spec["archetype"].get("doelgerVariant").is_none()
                        && p.plan.parts.iter().any(|x| x.kind == "glass" && x.meta.s("part") == Some("canted-bay-window"))
                })
            })
            .take(40)
            .collect();
        assert_eq!(canted.len(), 40);
        let hung = canted.iter().filter(|&&i| wall_behind_the_glass(&plan(i).expect("planned"))[0] > 0.02).count();
        assert!(hung > 0, "off, wall stands behind the glass of some");
        set_full_bay_openings(true);
        assert!(cache_tag().contains("full-bay-openings-v1"));
        let strips: Vec<(&str, [f64; 2])> = canted.iter().map(|&i| (kc.records[i].id.as_str(), wall_behind_the_glass(&plan(i).expect("planned")))).collect();
        let beside: Vec<_> = strips.iter().filter(|s| s.1[1] > 0.02).collect();
        eprintln!("full-bay-openings: {hung} of {} houses had a wall behind their bay's glass; beside the opening {} still have: {beside:.3?}", canted.len(), beside.len());
        let left: Vec<_> = strips.iter().filter(|s| s.1[0] >= 0.002).collect();
        assert!(left.is_empty(), "wall behind the glass: {left:.3?}");
    }

    #[test]
    fn doelger_blueprint_hero_house_block_variety_and_kill_switch() {
        let _flags = crate::house_plans::tests::FLAG_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let prev_open = open_bay_windows();
        let prev_doelger = crate::house_plans::doelger_blueprint();

        let root = crate::repo_root().expect("repo root");
        let (city, kc) = KitCity::load(&root).expect("city");
        let pf = eo_data::roof_colours::PlanFrame::from_meta(&city.meta);
        let (cx, cz) = pf.to_plan(-122.495712, 37.752461);
        let [cx, cz] = eo_data::groundscale::plan([cx, cz]);
        let picks: Vec<usize> = (0..kc.records.len())
            .filter(|i| !kc.excluded.contains(i))
            .filter(|&i| kc.records[i].polygon.iter().all(|p| (p.x - cx).abs() < 120.0 && (p.z - cz).abs() < 120.0))
            .collect();

        // 1. Kill switch OFF: `doelger-blueprint-v5` absent from cache_tag and legacy plans match 1:1.
        set_open_bay_windows(true);
        crate::house_plans::set_doelger_blueprint(false);
        assert!(!cache_tag().contains("doelger-blueprint-v5"), "off: cache_tag must omit doelger tag");
        let hero_idx = kc.records.iter().position(|r| r.id == "sf-building-ds91422").expect("hero house sf-building-ds91422");
        let legacy_hero = plan_building(&kc.records[hero_idx], &kc.world, hero_idx as u32, 0.0).expect("legacy hero plan");
        assert!(legacy_hero.spec["archetype"].get("doelgerVariant").is_none());
        assert!(crate::doors::entry_gate(&legacy_hero.plan).is_none());

        // 2. Kill switch ON: `doelger-blueprint-v5` in cache_tag; hero house gets Option A tunnel + barrel bay + swinging gate.
        crate::house_plans::set_doelger_blueprint(true);
        assert!(cache_tag().contains("doelger-blueprint-v5"), "on: cache_tag must include doelger-blueprint-v5");
        let hero = plan_building(&kc.records[hero_idx], &kc.world, hero_idx as u32, 0.0).expect("doelger hero plan");
        assert_eq!(hero.spec["archetype"]["doelgerVariant"].as_str(), Some("doelger-tunnel"));
        let storeys: Vec<f64> = hero.spec["storeys"].as_array().unwrap().iter().filter_map(|s| s["height"].as_f64()).collect();
        assert_eq!(storeys, vec![DOELGER_GROUND_STOREY_M, DOELGER_UPPER_STOREY_M]);
        assert_eq!(hero.plan.extra["archetype"]["bayCount"].as_u64(), Some(2), "2-zone Outer Sunset facade");

        // Swinging wrought-iron tunnel gate extracted cleanly
        let gate = crate::doors::entry_gate(&hero.plan).expect("hero Option A must emit extractable EntryGate");
        let gate_parts = hero.plan.parts.iter().filter(|p| gate.is_gate_part(p)).count();
        assert!(gate_parts >= 12, "gate should have stiles, rails, crest, pickets, lockbox; got {gate_parts}");
        assert!(gate.s1 - gate.s0 >= 1.45, "wide tunnel gate span {:.2}", gate.s1 - gate.s0);

        // 5-part curved barrel bay glass facets (`faces: 1` single-quad glass, tall 0.52..2.58 m parlor panes) +
        // 3D white divided-light wood mullions & transoms (`barrel-bay-mullion`) + interior warm cream
        // plaster liner (`interiorPlaster`) on curved apron/head & all 4 front-wall reveal faces +
        // stepped parapet peak >= 6.96 m + recessed 0.40 m garage
        let barrel_panes: Vec<&Part> = hero.plan.parts.iter().filter(|p| p.kind == "glass" && p.meta.s("part") == Some("barrel-bay-glass")).collect();
        assert_eq!(barrel_panes.len(), 5, "5-part curved barrel bay should emit 5 angled glass panes");
        assert!(barrel_panes.iter().all(|p| p.meta.get("faces").and_then(|v| v.as_u64()) == Some(1)), "barrel-bay-glass must emit single outward face (`faces: 1`)");
        assert!(barrel_panes.iter().all(|p| p.y1 - p.y0 >= 1.95), "tall parlor barrel-bay glass should span ~2.0 m");
        let barrel_mullions = hero.plan.parts.iter().filter(|p| p.kind == "mullion" && p.meta.s("part") == Some("barrel-bay-mullion")).count();
        assert!(barrel_mullions >= 20, "barrel bay should emit 3D white structural mullions, transoms & divided-light muntins; got {barrel_mullions}");
        assert_eq!(
            hero.plan.materials.get("interiorPlaster").map(|s| s.as_str()),
            Some("scanned-painted-plaster@f4ebd6"),
            "hero house must bind warm cream interior plaster material slot"
        );
        let bay_liners = hero.plan.parts.iter().filter(|p| p.kind == "bay-liner" && p.slot == "interiorPlaster").count();
        assert!(bay_liners >= 6, "barrel bay apron, head & all 4 wall-reveal jambs/soffit/apron must be lined inside with warm cream plaster; got {bay_liners}");

        // Rear exterior bedroom & lower garden family room punched windows on `back` edge
        let back_idx = hero.frame.edge_for_role("back").expect("hero back edge").index;
        let rear_upper_glass = hero.plan.parts.iter().filter(|p| p.edge == Some(back_idx) && p.storey == Some(1) && p.kind == "glass").count();
        let rear_lower_glass = hero.plan.parts.iter().filter(|p| p.edge == Some(back_idx) && p.storey == Some(0) && p.kind == "glass").count();
        assert_eq!(rear_upper_glass, 2, "hero back wall must punch 2 upper rear bedroom windows, got {rear_upper_glass}");
        assert_eq!(rear_lower_glass, 2, "hero back wall must punch 2 lower garden/mudroom windows, got {rear_lower_glass}");

        // Verify barrel-bay rounded-shoulder bow strictly encloses interior `bay_poly` + `bay_floor_rect` (zero floor sliver!)
        let test_basis = Basis { origin: [0.0, 0.0], u: [1.0, 0.0], n: [0.0, 1.0] };
        let half = DOELGER_BARREL_BAY_W_M * 0.5;
        let depth = DOELGER_BARREL_BAY_DEPTH_M;
        let s_mid = 3.0;
        let bow = barrel_arc_stations(&test_basis, s_mid, half, depth, 0.0, 30);
        let w_at = |s_q: f64| -> f64 {
            for win in bow.windows(2) {
                let (sa, wa, _) = win[0];
                let (sb, wb, _) = win[1];
                if (sa <= s_q && s_q <= sb) || (sb <= s_q && s_q <= sa) {
                    let denom = (sb - sa).abs();
                    if denom < 1e-9 {
                        return wa.max(wb);
                    }
                    let t = (s_q - sa) / (sb - sa);
                    return wa + t * (wb - wa);
                }
            }
            0.0
        };
        let bs0 = s_mid - half + 0.06;
        let bs1 = s_mid + half - 0.06;
        let span = bs1 - bs0;
        let d_in = depth - 0.06;
        let r_corner = (d_in * 0.90).min(span * 0.25);
        for si in 0..=5 {
            let ang = PI * (1.0 - si as f64 / 5.0);
            let s_pos = if si as f64 / 5.0 <= 0.5 { bs0 + r_corner + r_corner * ang.cos() } else { bs1 - r_corner + r_corner * ang.cos() };
            let w_pos = d_in * ang.sin().powf(0.85);
            assert!(w_at(s_pos) >= w_pos + 0.035, "bay_poly[{si}] pokes out of barrel bow at s={s_pos:.3}: w_poly={w_pos:.3} vs w_bow={:.3}", w_at(s_pos));
        }
        let inset_s = (d_in * 0.55).min(span * 0.18);
        for s_c in [bs0 + inset_s, bs1 - inset_s] {
            assert!(w_at(s_c) >= (d_in - 0.03) + 0.035, "bay_floor_rect pokes out at s={s_c:.3}: w_rect={:.3} vs w_bow={:.3}", d_in - 0.03, w_at(s_c));
        }

        // Verify mid-distance LOD2 drops non-hero rear glass & garage-lites on kit_street
        if let Some(&non_hero_idx) = picks.iter().find(|&&i| i != hero_idx) {
            if let Some(nh) = plan_building(&kc.records[non_hero_idx], &kc.world, non_hero_idx as u32, 0.0) {
                if nh.spec["archetype"].get("doelgerVariant").is_some() {
                    let lod2 = crate::lod::reduce_plan_to_lod(&nh.plan, &nh.frame, 2);
                    assert!(
                        lod2.iter().all(|p| p.meta.s("part") != Some("garage-lites") && p.meta.s("part") != Some("rear-window-glass")),
                        "non-hero Doelger house must drop garage-lites and rear-window-glass at LOD2"
                    );
                }
            }
        }
        let max_y = hero.plan.parts.iter().map(|p| p.y1).fold(0.0f64, f64::max);
        assert!(max_y >= DOELGER_PARAPET_PEAK_M - 0.02, "stepped Doelger parapet should peak near 6.75 m, got {max_y:.2}");
        let roller = hero.plan.parts.iter().find(|p| p.kind == "roller-door").expect("garage roller door");
        assert!(((roller.w0 + roller.w1) * 0.5 + DOELGER_GARAGE_RECESS_M).abs() < 0.04, "garage door recessed 0.40 m, got w=[{:.2},{:.2}]", roller.w0, roller.w1);

        // Front door & sunlit stairs behind flat 1.85 m vestibule (`w_leaf ≈ -5.75 m` for `sunset-doelger-master` fit)
        let fd = crate::doors::front_door(&hero.plan).expect("hero front door");
        assert!(fd.s1 - fd.s0 >= 0.75 && fd.y1 - fd.y0 >= 1.9);
        assert!(fd.steps.len() >= 15, "15 sunlit steps behind vestibule, got {}", fd.steps.len());
        let first_step_w1 = fd.steps.iter().map(|s| s.w1).fold(f64::NEG_INFINITY, f64::max);
        assert!(first_step_w1 <= -1.25, "vestibule keeps first step behind mouth; first_step_w1={first_step_w1:.2}");
        let w_leaf = (fd.w0 + fd.w1) * 0.5;
        assert!((w_leaf + 5.75).abs() <= 0.15, "hero Option A w_leaf should match blueprint -5.75 m, got {w_leaf:.2}");
        // Emissive brass ceiling lantern lens (`lamp-lens`) preserved inside tunnel vestibule
        assert!(
            hero.plan.parts.iter().any(|p| p.kind == "vestibule-lantern" && p.slot == "lanternLens"),
            "Option A tunnel vestibule should emit emissive lamp-lens lantern globe"
        );

        // 3. Block variety across 37th Ave: mix of Option A ("doelger-tunnel") & Option B ("sunset-open-stair"), every row has valid front_door.
        let (mut opt_a, mut opt_b) = (0usize, 0usize);
        for &i in &picks {
            let Some(p) = plan_building(&kc.records[i], &kc.world, i as u32, 0.0) else { continue };
            if p.classified.archetype != crate::classify::STUCCO_ROW {
                continue;
            }
            match p.spec["archetype"]["doelgerVariant"].as_str() {
                Some("doelger-tunnel") => {
                    opt_a += 1;
                    assert!(crate::doors::entry_gate(&p.plan).is_some(), "{} Option A missing EntryGate", kc.records[i].id);
                }
                Some("sunset-open-stair") => {
                    opt_b += 1;
                    assert!(crate::doors::entry_gate(&p.plan).is_none(), "{} Option B should not have tunnel gate", kc.records[i].id);
                    let canted_panes = p.plan.parts.iter().filter(|pt| pt.kind == "glass" && pt.meta.s("part") == Some("canted-bay-window")).count();
                    assert_eq!(canted_panes, 3, "{} Option B should emit 3-part canted bay", kc.records[i].id);
                }
                _ => {}
            }
            let d = crate::doors::front_door(&p.plan).expect("every Sunset stucco row keeps valid front_door");
            assert!(d.s1 - d.s0 >= 0.75 && d.y1 - d.y0 >= 1.9);
            assert!(d.hinge_s >= d.s0 - 0.1 && d.hinge_s <= d.s1 + 0.1);
            assert!(d.recess_s0 <= d.s0 && d.recess_s1 >= d.s1);
            if let Some(top) = d.steps.iter().map(|s| s.y1).reduce(f64::max) {
                assert!((top - d.y0).abs() < 0.1, "{}: steps rise to {top:.2} vs sill {:.2}", kc.records[i].id, d.y0);
            }
        }
        assert!(opt_a >= 5 && opt_b >= 5, "expected authentic Option A/B mix on 37th Ave, got A={opt_a}, B={opt_b}");

        // (`--stucco-front-profile`) the bays end in moulded bands over the garage heads and the open
        // stairs lose their stubs; nothing else of a row changes, and off is as before.
        let ours = |p: &Part| ["bay-foot", "stoop-cheek"].contains(&p.kind.as_str()) || (p.kind == "bay-sill" && !p.is_box());
        let boxes = |parts: &[Part], want: bool| parts.iter().filter(|p| ours(p) == want).map(|p| (p.kind.clone(), p.y0, p.y1, p.w0, p.w1)).collect::<Vec<_>>();
        let (mut footed, mut stubs) = (0usize, 0usize);
        for &i in &picks {
            let plan = || plan_building(&kc.records[i], &kc.world, i as u32, 0.0).filter(|p| p.classified.archetype == crate::classify::STUCCO_ROW).map(|p| p.plan.parts);
            let Some(before) = plan() else { continue };
            crate::front_profile::set(true);
            let after = plan().expect("the same row");
            crate::front_profile::set(false);
            assert_eq!(boxes(&before, false), boxes(&after, false), "{}", kc.records[i].id);
            stubs += before.iter().filter(|p| p.kind == "stoop-cheek").count();
            assert!(after.iter().all(|p| p.kind != "stoop-cheek"));
            let Some(foot) = after.iter().filter(|p| p.kind == "bay-foot").map(|p| p.y0).reduce(f64::min) else { continue };
            footed += 1;
            let head = after.iter().filter(|p| p.kind == "roller-door").map(|p| p.y1).fold(f64::NEG_INFINITY, f64::max);
            assert!(foot > head + 0.05, "{}: the bay's foot {foot:.2} over the garage door {head:.2}", kc.records[i].id);
            let wall = after.iter().filter(|p| p.kind == "bay" && p.slot == "wall").map(|p| p.y0).fold(f64::INFINITY, f64::min);
            assert!(after.iter().any(|p| ["bay-foot", "bay-sill"].contains(&p.kind.as_str()) && !p.is_box() && (p.y0..=p.y1 + 1e-6).contains(&(wall - 1e-6))), "{}: no gap under the bay's wall", kc.records[i].id);
        }
        println!("bays with a moulded foot: {footed}; stub parts left out: {stubs}");
        assert!(footed >= 10 && stubs >= 20);

        // 4. Kill switch OFF again: exact 1:1 parity restored.
        crate::house_plans::set_doelger_blueprint(false);
        let restored = plan_building(&kc.records[hero_idx], &kc.world, hero_idx as u32, 0.0).expect("restored legacy hero");
        assert_eq!(restored.spec, legacy_hero.spec, "--no-doelger-blueprint restores legacy spec 1:1");
        assert_eq!(restored.plan.parts.len(), legacy_hero.plan.parts.len(), "--no-doelger-blueprint restores legacy part count 1:1");

        // Restore process-wide flags for any subsequent tests in the same binary.
        set_open_bay_windows(prev_open);
        crate::house_plans::set_doelger_blueprint(prev_doelger);
    }
}
