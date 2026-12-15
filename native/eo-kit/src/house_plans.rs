//! (`--enterable-houses`) Floor-plan templates for walk-in houses
//! (`public/data/sf/house-plans.json`, see its NOTICE): per archetype, the
//! rooms, doors and stairs of each storey of a typical house, 1:1, in a plan
//! frame of x along the front from the left party wall (seen from the street)
//! and y back from the front face. A house picks one by its archetype, its
//! storey count and its frame's size, weighted by the template's share of
//! that archetype, from a hash of its record; eo-render `enterable.rs` fits
//! it to the house's outline and front door.

use serde::Deserialize;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, Ordering};

/// (`--doelger-blueprint` / `--no-doelger-blueprint`, default `true`) 1940s Outer Sunset
/// Henry Doelger master floor-plan & architectural blueprint (gated with `open_bay_windows()`
/// so non-enterable and default benchmark modes remain unaffected; `--no-doelger-blueprint`
/// restores the legacy `sunset-classic` plan and `stucco_row` layout 1:1).
static DOELGER_BLUEPRINT: AtomicBool = AtomicBool::new(true);

pub fn set_doelger_blueprint(on: bool) {
    DOELGER_BLUEPRINT.store(on, Ordering::Relaxed);
}

pub fn doelger_blueprint() -> bool {
    DOELGER_BLUEPRINT.load(Ordering::Relaxed)
}

pub fn doelger_active() -> bool {
    doelger_blueprint() && crate::archetypes::stucco_row::open_bay_windows()
}

#[derive(Clone, Debug, Deserialize)]
pub struct HousePlan {
    pub id: String,
    pub archetype: String,
    pub storeys: usize,
    pub front_width_m: f64,
    pub depth_m: f64,
    #[serde(default = "default_exterior_wall")]
    pub exterior_wall_m: f64,
    #[serde(default)]
    pub selection_weight: f64,
    #[serde(default)]
    pub fits: Fits,
    pub levels: Vec<Level>,
    #[serde(default)]
    pub finishes: Vec<Finish>,
}

fn default_exterior_wall() -> f64 {
    0.28
}

#[derive(Clone, Debug, Default, Deserialize)]
pub struct Fits {
    #[serde(default)]
    pub width_m: Option<[f64; 2]>,
    #[serde(default)]
    pub depth_m: Option<[f64; 2]>,
}

#[derive(Clone, Debug, Deserialize)]
pub struct Level {
    pub height_m: f64,
    pub rooms: Vec<Room>,
    #[serde(default)]
    pub doors: Vec<Door>,
    #[serde(default)]
    pub stairs: Vec<Stair>,
    #[serde(default)]
    pub windows: Vec<PlanWindow>,
    #[serde(default)]
    pub skylights: Vec<Skylight>,
    #[serde(default)]
    pub bays: Vec<ProjectingBay>,
}

#[derive(Clone, Debug, Deserialize)]
pub struct PlanWindow {
    #[serde(default)]
    pub id: String,
    #[serde(default)]
    pub room: String,
    #[serde(default)]
    pub wall: String,
    #[serde(default)]
    pub at: Vec<f64>,
    #[serde(default)]
    pub width_m: f64,
    #[serde(default)]
    pub sill_m: f64,
    #[serde(default)]
    pub head_m: f64,
    #[serde(default)]
    pub style: Option<String>,
    #[serde(default)]
    pub faces: Option<String>,
}

#[derive(Clone, Debug, Deserialize)]
pub struct Skylight {
    #[serde(default)]
    pub id: String,
    #[serde(default)]
    pub room: String,
    pub rect: [f64; 4],
    #[serde(default)]
    pub frosted: bool,
}

#[derive(Clone, Debug, Deserialize)]
pub struct ProjectingBay {
    #[serde(default)]
    pub id: String,
    #[serde(default)]
    pub room: String,
    #[serde(default)]
    pub wall: String,
    pub span_m: [f64; 2],
    #[serde(default)]
    pub depth_m: f64,
    /// `"curved-5"` or `"canted-3"`.
    #[serde(default)]
    pub kind: String,
    #[serde(default)]
    pub sill_m: f64,
    #[serde(default)]
    pub head_m: f64,
}

#[derive(Clone, Debug, Deserialize)]
pub struct Room {
    pub id: String,
    pub kind: String,
    /// x0, y0, x1, y1 (m).
    pub rect: [f64; 4],
    /// True when the room is open to the sky (e.g., open-air center patio or lightwell).
    #[serde(default)]
    pub open_to_sky: bool,
    /// Optional coved-ceiling drop height (m) for 1940s plaster coves.
    #[serde(default)]
    pub ceiling_cove_m: Option<f64>,
    /// Additional rectangles joined to `rect` for L-shaped unified rooms.
    #[serde(default)]
    pub extra_rects: Vec<[f64; 4]>,
}

impl Room {
    /// A room open through its floor and ceiling (a stair's upper void, a recess, a light well).
    pub fn is_void(&self) -> bool {
        self.kind == "lightwell" || self.id.contains("recess") || self.id.contains("void")
    }

    /// All rectangles forming this room (`rect` followed by `extra_rects`).
    pub fn all_rects(&self) -> impl Iterator<Item = [f64; 4]> + '_ {
        std::iter::once(self.rect).chain(self.extra_rects.iter().copied())
    }

    /// Whether this room is open to the sky (open-air center patio or lightwell).
    pub fn is_open_sky(&self) -> bool {
        self.open_to_sky || self.kind == "patio" || self.kind == "lightwell"
    }
}

#[derive(Clone, Debug, Deserialize)]
pub struct Door {
    #[serde(default)]
    pub id: String,
    pub from: String,
    pub to: String,
    /// The opening's middle (x, y) on the wall's centre line.
    pub at: [f64; 2],
    #[serde(default = "default_door_width")]
    pub width_m: f64,
    #[serde(default, rename = "type")]
    pub kind: String,
    /// "y": the wall runs along x and the doorway is passed along y; "x" the other way.
    #[serde(default = "default_axis")]
    pub axis: String,
    /// The wall's two faces across the doorway (y for an "y" door, x for an "x" door).
    #[serde(default)]
    pub wall_faces_m: [f64; 2],
    #[serde(default)]
    pub height_m: Option<f64>,
    #[serde(default)]
    pub swing_into: Option<String>,
    /// Optional doorway style (e.g., `Some("arched")` for scalloped dining/foyer arches).
    #[serde(default)]
    pub style: Option<String>,
}

fn default_door_width() -> f64 {
    0.86
}

fn default_axis() -> String {
    "y".into()
}

impl Door {
    /// A door with a leaf that swings (not an open passage, a garage door or a pair).
    pub fn swings(&self) -> bool {
        !matches!(self.kind.as_str(), "open_passage" | "vehicle") && self.width_m <= 1.3
    }
}

#[derive(Clone, Debug, Deserialize)]
pub struct Stair {
    #[serde(default)]
    pub id: String,
    pub rect: [f64; 4],
    /// "+y", "-y", "+x" or "-x": the way the flight rises.
    pub run: String,
    pub risers: u32,
    #[serde(default)]
    pub from_room: Option<String>,
    #[serde(default)]
    pub bottom_landing: Option<String>,
    #[serde(default)]
    pub top_landing: Option<String>,
    #[serde(default)]
    pub upper_void: Option<String>,
    #[serde(default)]
    pub rises_from_level: Option<usize>,
    #[serde(default)]
    pub to_level: Option<usize>,
}

#[derive(Clone, Debug, Deserialize)]
pub struct Finish {
    #[serde(default)]
    pub name: String,
    #[serde(default)]
    pub by_kind: std::collections::BTreeMap<String, KindFinish>,
}

#[derive(Clone, Debug, Default, Deserialize)]
pub struct KindFinish {
    #[serde(default)]
    pub wall_color_srgb: Option<String>,
    #[serde(default)]
    pub floor: Option<String>,
    #[serde(default)]
    pub ceiling_color_srgb: Option<String>,
    #[serde(default)]
    pub base_trim_color_srgb: Option<String>,
    #[serde(default)]
    pub base_trim_height_m: Option<f64>,
}

/// The templates, read once (empty if the file is missing or unreadable: houses keep the open plan).
pub fn all() -> &'static [HousePlan] {
    static PLANS: OnceLock<Vec<HousePlan>> = OnceLock::new();
    PLANS.get_or_init(|| {
        let Some(root) = crate::repo_root() else { return vec![] };
        let path = root.join("public/data/sf/house-plans.json");
        match std::fs::read(&path).map_err(|e| e.to_string()).and_then(|b| serde_json::from_slice::<Vec<HousePlan>>(&b).map_err(|e| e.to_string())) {
            Ok(plans) => plans,
            Err(e) => {
                eprintln!("house plans: {} unreadable ({e}); walk-in houses keep the open plan", path.display());
                vec![]
            }
        }
    })
}

/// The templates a house may take, in the order to try them: its archetype's with its
/// storey count, first those whose size range holds the frame (with 10 % grace), then the
/// rest nearest in size first; within each, a weighted shuffle by each template's share,
/// from `seed` (the fitter takes the first that fits the house).
pub fn candidates<'a>(plans: &'a [HousePlan], archetype: &str, storeys: usize, width: f64, depth: f64, seed: u32) -> Vec<&'a HousePlan> {
    let within = |r: Option<[f64; 2]>, v: f64| r.is_none_or(|[lo, hi]| v >= lo * 0.9 && v <= hi * 1.1);
    let off = |r: Option<[f64; 2]>, v: f64| r.map_or(0.0, |[lo, hi]| (lo * 0.9 - v).max(v - hi * 1.1).max(0.0) / v.max(1.0));
    // Efraimidis-Spirakis: u^(1/w) per template, u from the seed and the template's id
    let key = |p: &HousePlan| {
        let h = crate::rng::hash_seed(&format!("{seed}:{}", p.id));
        let u = (f64::from(h) + 1.0) / (f64::from(u32::MAX) + 2.0);
        u.powf(1.0 / p.selection_weight.max(1e-3))
    };
    let mut all: Vec<(&HousePlan, bool, f64, f64)> = plans
        .iter()
        .filter(|p| p.archetype == archetype && p.storeys == storeys && p.levels.len() == storeys)
        .map(|p| {
            let fits = within(p.fits.width_m, width) && within(p.fits.depth_m, depth);
            (p, fits, off(p.fits.width_m, width) + off(p.fits.depth_m, depth), key(p))
        })
        .collect();
    all.sort_by(|a, b| b.1.cmp(&a.1).then(if a.1 { std::cmp::Ordering::Equal } else { a.2.total_cmp(&b.2) }).then(b.3.total_cmp(&a.3)));
    all.into_iter().map(|e| e.0).collect()
}

/// The first of `candidates`.
pub fn choose<'a>(plans: &'a [HousePlan], archetype: &str, storeys: usize, width: f64, depth: f64, seed: u32) -> Option<&'a HousePlan> {
    candidates(plans, archetype, storeys, width, depth, seed).into_iter().next()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_templates_load_and_every_stucco_row_size_has_one() {
        let plans = all();
        assert!(plans.len() >= 4, "{} templates", plans.len());
        for p in plans {
            assert_eq!(p.levels.len(), p.storeys, "{}", p.id);
            for lv in &p.levels {
                let closet = |id: &str| lv.rooms.iter().any(|r| r.id == id && r.kind == "storage");
                for d in &lv.doors {
                    // the 0.70 m capsule passes every door but a closet's (scripts/house-plans/walkable.py)
                    if d.swings() && !closet(&d.from) && !closet(&d.to) {
                        assert!(d.width_m >= 0.80, "{} door {} only {} m", p.id, d.id, d.width_m);
                    }
                }
            }
        }
        // a two-storey Sunset row house of the common size picks a template, and the pick spreads
        let mut seen = std::collections::BTreeSet::new();
        for seed in 0..64u32 {
            let p = choose(plans, "stucco-row", 2, 8.0, 16.0, seed.wrapping_mul(0x9e37_79b9)).expect("a two-storey stucco row plan");
            seen.insert(p.id.clone());
        }
        assert!(seen.len() >= 2, "{seen:?}");
        assert!(choose(plans, "stucco-row", 7, 8.0, 16.0, 1).is_none());
    }
}
