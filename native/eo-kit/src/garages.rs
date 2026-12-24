//! (`--garage-structures`, parking plan stage P8) The city's multi-storey
//! parking garages drawn as open-deck parking structures (archetype
//! `parking-structure`) instead of the warehouse, shed or shop the classifier
//! makes of them.
//!
//! Which buildings: `public/data/sf/sf-garages.json.gz` (built by
//! `scripts/world-data/build-sf-garages.py`), each garage by the game's
//! building id (the kit record's source key), of kind `multi-storey`.
//! Underground and rooftop car parks keep their building (only their
//! entrances show).
//!
//! How many decks: the record's height split at the city's surveyed
//! floor-to-floor (the registry's `survey.floorToFloor` median, height / levels
//! of the garages that record both); the record's own levels where it has them.
//! Where the columns stand: three surveyed stall spacings apart along a deck
//! edge (`sf-lot-survey.json.gz`, 90 degree stalls), the bay a deck parks
//! three cars in between columns.
//!
//! Off (the default): every building is classified and drawn as before, and
//! the kit tile cache key is unchanged (`cache_tag` is empty).

use std::cell::RefCell;
use std::collections::{BTreeMap, HashMap};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU8, Ordering};

/// Bump when what a garage draws changes (names the kit tile cache folder).
pub const VERSION: u32 = 9;

static ENABLED: AtomicBool = AtomicBool::new(false);
// (a test's own thread only: tests run side by side and the shaders read it)
thread_local! {
    static PINNED: std::cell::Cell<u8> = const { std::cell::Cell::new(0) };
}
/// Sutter-Stockton Garage (`444 Stockton St`) OSM building key enabled by default
/// as part of the Stockton Tunnel corridor (`--no-stockton-tunnel` turns it off).
pub const SUTTER_STOCKTON_KEY: &str = "332238072";
static STOCKTON_GARAGE: AtomicBool = AtomicBool::new(false);

/// Enable or disable the Sutter-Stockton Garage open-deck concrete parking structure
/// independently of the city-wide `--garage-structures` switch.
pub fn set_stockton_garage(on: bool) {
    STOCKTON_GARAGE.store(on, Ordering::Relaxed);
}

pub fn stockton_garage() -> bool {
    STOCKTON_GARAGE.load(Ordering::Relaxed)
}

/// True when either city-wide `--garage-structures` or the Stockton corridor's
/// Sutter-Stockton Garage (`332238072`) is active.
pub fn any_enabled() -> bool {
    enabled() || stockton_garage()
}

/// `--garage-structures` for every kit city this process builds.
pub fn set_enabled(on: bool) {
    ENABLED.store(on, Ordering::Relaxed);
}

/// Tests pin the rule on or off whatever the command line says.
pub fn pin(on: bool) {
    PINNED.set(if on { 2 } else { 1 });
}

pub fn enabled() -> bool {
    match PINNED.get() {
        1 => false,
        2 => true,
        _ => ENABLED.load(Ordering::Relaxed),
    }
}

/// A tag for the kit tile cache key (empty when off).
pub fn cache_tag() -> String {
    if !enabled() {
        return if stockton_garage() {
            format!("stockton-garage-v{VERSION}")
        } else {
            String::new()
        };
    }
    let mut tag = format!("garages-v{VERSION}");
    if lights() {
        tag += &format!("-lights-v{LIGHTS_VERSION}");
    }
    if deck_finish() {
        tag += &format!("-finish-v{FINISH_VERSION}");
    }
    if aisle_arrows() {
        tag += &format!("-arrows-v{ARROWS_VERSION}");
    }
    if pillars() {
        tag += &format!("-pillars-v{PILLARS_VERSION}");
    }
    if bays() {
        tag += &format!("-bays-v{BAYS_VERSION}");
    }
    if recorded_levels() {
        tag += &format!("-levels-v{LEVELS_VERSION}");
    }
    if cores() {
        tag += &format!("-cores-v{CORES_VERSION}");
    }
    if ceiling() {
        tag += &format!("-ceiling-v{CEILING_VERSION}");
    }
    if grime() {
        tag += &format!("-grime-v{GRIME_VERSION}");
    }
    tag
}

/// The grime, urban litter, and gritty garage hardware version (`--garage-grime`): in the kit cache's key with them.
pub const GRIME_VERSION: u32 = 4;
static GRIME: AtomicBool = AtomicBool::new(true);
static GRIME_PINNED: AtomicU8 = AtomicU8::new(0);

/// (`--no-garage-grime` off) Aged concrete cracks, mortar patches, flaking paint, rust/efflorescence
/// leaks, seepage puddles, lobby chewing gum, floor drain grates, 3D wind-trap litter, column corner
/// guards, fire cabinets, clearance bars, and convex ramp mirrors.
pub fn set_grime(on: bool) {
    GRIME.store(on, Ordering::Relaxed);
}

/// Tests pin garage grime on or off whatever the command line says.
pub fn pin_grime(on: bool) {
    GRIME_PINNED.store(if on { 2 } else { 1 }, Ordering::Relaxed);
}

/// Raw switch state (independent of `--garage-structures`, used by shader unit tests).
pub fn grime_flag() -> bool {
    match GRIME_PINNED.load(Ordering::Relaxed) {
        1 => false,
        2 => true,
        _ => GRIME.load(Ordering::Relaxed),
    }
}

/// Garage grime, aging, and 3D clutter active (only with `--garage-structures`).
pub fn grime() -> bool {
    any_enabled() && grime_flag()
}

/// The ceilings' version (`--garage-ceiling`): in the kit cache's key with them.
pub const CEILING_VERSION: u32 = 4;
static CEILING: AtomicBool = AtomicBool::new(true);
static CEILING_PINNED: AtomicU8 = AtomicU8::new(0);

/// (`--no-garage-ceiling` off) Each storey's ceiling as built (eo-render `garage_ceiling`): the
/// soffit in its own concrete (painted where surveyed) instead of the deck's worn floor, a
/// downstand beam at every column across the stall rows, pipe runs on hangers along the aisles,
/// the luminaires' conduit; off, the slab's underside in the deck's concrete and nothing under it
/// but the luminaires.
pub fn set_ceiling(on: bool) {
    CEILING.store(on, Ordering::Relaxed);
}

/// Tests pin the ceiling on or off whatever the command line says.
pub fn pin_ceiling(on: bool) {
    CEILING_PINNED.store(if on { 2 } else { 1 }, Ordering::Relaxed);
}

/// The garages' storeys have their built ceiling (only with the garages themselves).
pub fn ceiling() -> bool {
    any_enabled()
        && match CEILING_PINNED.load(Ordering::Relaxed) {
            1 => false,
            2 => true,
            _ => CEILING.load(Ordering::Relaxed),
        }
}

/// The cores' version (`--garage-cores`): in the kit cache's key with them.
pub const CORES_VERSION: u32 = 7;
static CORES: AtomicBool = AtomicBool::new(true);
static CORES_PINNED: AtomicU8 = AtomicU8::new(0);

/// (`--no-garage-cores` off) Each garage's stair and elevator cores (eo-kit
/// `parking_structure::place_cores`): towers set in its longest wall, a door on every deck, a
/// headhouse over the roof, kept clear of parked cars; off, the decks open end to end.
pub fn set_cores(on: bool) {
    CORES.store(on, Ordering::Relaxed);
}

/// Tests pin the cores on or off whatever the command line says.
pub fn pin_cores(on: bool) {
    CORES_PINNED.store(if on { 2 } else { 1 }, Ordering::Relaxed);
}

/// The garages have their cores (only with the garages themselves).
pub fn cores() -> bool {
    any_enabled()
        && match CORES_PINNED.load(Ordering::Relaxed) {
            1 => false,
            2 => true,
            _ => CORES.load(Ordering::Relaxed),
        }
}

/// The recorded levels' version (`--garage-recorded-levels`): in the kit cache's key with them.
pub const LEVELS_VERSION: u32 = 1;
static LEVELS: AtomicBool = AtomicBool::new(true);
static LEVELS_PINNED: AtomicU8 = AtomicU8::new(0);
/// A recorded storey count over this is a tower standing on its garage, not the garage's decks
/// (INFERRED: the tallest city garage, Sutter-Stockton, is recorded at 10 levels; the assessor's
/// roll gives one registry garage 19).
pub const MAX_RECORDED_STOREYS: f64 = 10.0;

/// (`--no-garage-recorded-levels` off) A garage's decks from what is recorded where its height
/// is only the area's guess (`deck_count`); off, the guess as before.
pub fn set_recorded_levels(on: bool) {
    LEVELS.store(on, Ordering::Relaxed);
}

/// Tests pin the recorded levels on or off whatever the command line says.
pub fn pin_recorded_levels(on: bool) {
    LEVELS_PINNED.store(if on { 2 } else { 1 }, Ordering::Relaxed);
}

/// The decks follow the recorded levels (only with the garages themselves).
pub fn recorded_levels() -> bool {
    any_enabled()
        && match LEVELS_PINNED.load(Ordering::Relaxed) {
            1 => false,
            2 => true,
            _ => LEVELS.load(Ordering::Relaxed),
        }
}

/// How many covered storeys (decks under the roof deck) garage `key` has: the registry's levels,
/// else its height over the surveyed floor-to-floor. With the recorded levels on, a surveyed
/// count first (`survey`: photographs, the builder's account), and where the height is only the
/// area's guess (no height or levels on the footprint) the storeys the assessor's roll records
/// (at most `MAX_RECORDED_STOREYS`) before the guess.
pub fn deck_count(key: &str, height: f64, height_guessed: bool, recorded_storeys: Option<f64>) -> Option<f64> {
    let (g, r) = (garage(key)?, registry()?);
    let from_height = crate::js::js_round(height / r.floor_to_floor);
    let n = if recorded_levels() {
        survey(key)
            .and_then(|s| s.storeys)
            .or(g.levels)
            .or_else(|| (!height_guessed).then_some(from_height))
            .or_else(|| recorded_storeys.filter(|n| (1.0..=MAX_RECORDED_STOREYS).contains(n)))
            .unwrap_or(from_height)
    } else {
        g.levels.unwrap_or(from_height)
    };
    Some(n.max(1.0))
}

/// The bays' version (`--garage-bays`): in the kit cache's key with them.
pub const BAYS_VERSION: u32 = 2;
static BAYS: AtomicBool = AtomicBool::new(true);
static BAYS_PINNED: AtomicU8 = AtomicU8::new(0);

/// (`--no-garage-bays` off) With the deck finish and the surveyed paint (`--garage-pillars`), a
/// surveyed garage's car-share and reserved bays marked (eo-render `garage_stalls`): the
/// car-share bays filled green, each bay's word stencilled at its head (12 in, the approved
/// `garage-bay-stencil-height`); off, every stall alike.
pub fn set_bays(on: bool) {
    BAYS.store(on, Ordering::Relaxed);
}

/// Tests pin the bays on or off whatever the command line says.
pub fn pin_bays(on: bool) {
    BAYS_PINNED.store(if on { 2 } else { 1 }, Ordering::Relaxed);
}

/// The decks' bays are marked (only with the deck finish's paint and the surveyed paint).
pub fn bays() -> bool {
    deck_finish()
        && pillars()
        && match BAYS_PINNED.load(Ordering::Relaxed) {
            1 => false,
            2 => true,
            _ => BAYS.load(Ordering::Relaxed),
        }
}

/// The pillars' version (`--garage-pillars`): in the kit cache's key with them.
pub const PILLARS_VERSION: u32 = 4;
static PILLARS: AtomicBool = AtomicBool::new(true);
static PILLARS_PINNED: AtomicU8 = AtomicU8::new(0);

/// (`--no-garage-pillars` off) The decks' columns where the stall layout puts them (eo-render
/// `garage_stalls::place_pillars`: along both edges of every drive aisle at the stall fronts, a
/// column bay of stalls apart, never in an aisle), painted in their level's colour where a
/// garage's paint is surveyed (`survey`); off, the plan's own column grid.
pub fn set_pillars(on: bool) {
    PILLARS.store(on, Ordering::Relaxed);
}

/// Tests pin the pillars on or off whatever the command line says.
pub fn pin_pillars(on: bool) {
    PILLARS_PINNED.store(if on { 2 } else { 1 }, Ordering::Relaxed);
}

/// The decks' columns stand where the stalls put them (only with the garages themselves).
pub fn pillars() -> bool {
    any_enabled()
        && match PILLARS_PINNED.load(Ordering::Relaxed) {
            1 => false,
            2 => true,
            _ => PILLARS.load(Ordering::Relaxed),
        }
}

/// How a garage is painted inside, as photographs show it
/// (`scripts/world-data/sources/sf-garage-survey.json`).
#[derive(Clone, Debug, PartialEq)]
pub struct GarageSurvey {
    /// The stall lines' colour: "white" or "yellow" (the street palette's marking colours).
    pub lines: String,
    /// The floor arrows' colour.
    pub arrows: String,
    /// The levels' colours, from the ground up and repeating: linear RGB reflectance.
    pub level_colours: Vec<[f64; 3]>,
    /// The white base under a column's level colour, metres.
    pub white_base: f64,
    /// The bays set aside (`--garage-bays`): car share, reserved (none listed: none).
    pub bays: Vec<BaySet>,
    /// The covered storeys under the roof deck, where a source counts them (`deck_count`).
    pub storeys: Option<f64>,
    /// The cores with elevators (`--garage-cores`), where a source counts them.
    pub lift_cores: Option<usize>,
    /// The posted height clearance, metres (`--garage-ceiling`: the beams' undersides over each deck).
    pub clearance: Option<f64>,
    /// The soffit and beams painted (`--garage-ceiling`), as photographed; else bare concrete.
    pub ceiling_painted: bool,
    /// How far a beam reaches past its column's aisle face, metres (`--garage-ceiling`), where photographed.
    pub beam_reach: Option<f64>,
}

/// What a set of bays is for.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum BayUse {
    CarShare,
    Reserved,
}

/// A garage's bays for one use: how many, on which decks (0 the ground), placed nearest its
/// mapped entrances (the first, the main one, alone on the ground), filled green or not, and the
/// word stencilled at each bay's head with its colour ("white", or "lines": the lines' colour).
#[derive(Clone, Debug, PartialEq)]
pub struct BaySet {
    pub use_: BayUse,
    pub count: usize,
    pub decks: Vec<usize>,
    pub green: bool,
    pub word: String,
    pub word_colour: String,
}

/// Oklab (L, hue in degrees, chroma) to linear sRGB, clamped to [0, 1].
fn oklab_to_linear(l: f64, hue_deg: f64, chroma: f64) -> [f64; 3] {
    let (a, b) = (chroma * hue_deg.to_radians().cos(), chroma * hue_deg.to_radians().sin());
    let l_ = (l + 0.3963377774 * a + 0.2158037573 * b).powi(3);
    let m_ = (l - 0.1055613458 * a - 0.0638541728 * b).powi(3);
    let s_ = (l - 0.0894841775 * a - 1.2914855480 * b).powi(3);
    [4.0767416621 * l_ - 3.3077115913 * m_ + 0.2309699292 * s_, -1.2684380046 * l_ + 2.6097574011 * m_ - 0.3413193965 * s_, -0.0041960863 * l_ - 0.7034186147 * m_ + 1.7076147010 * s_].map(|v| v.clamp(0.0, 1.0))
}

fn parse_survey(bytes: &[u8]) -> Result<HashMap<String, GarageSurvey>, String> {
    let v: serde_json::Value = serde_json::from_slice(bytes).map_err(|e| e.to_string())?;
    let mut out = HashMap::new();
    for (key, g) in v["garages"].as_object().ok_or("no garages")? {
        let l = g["paintLightness"].as_f64().ok_or_else(|| format!("{key}: no paintLightness"))?;
        let level_colours = g["levelColours"]
            .as_array()
            .map(|a| a.iter().filter_map(|c| Some(oklab_to_linear(l, c["oklabHueDeg"].as_f64()?, c["oklabChroma"].as_f64()?))).collect())
            .unwrap_or_default();
        let colour = |k: &str| g[k].as_str().filter(|c| matches!(*c, "white" | "yellow")).map(str::to_string).ok_or_else(|| format!("{key}: {k} is white or yellow"));
        let mut bays = vec![];
        for (name, use_) in [("carShare", BayUse::CarShare), ("reserved", BayUse::Reserved)] {
            let b = &g["bays"][name];
            if b.is_null() {
                continue;
            }
            let count = b["count"].as_u64().ok_or_else(|| format!("{key}: bays.{name}.count"))? as usize;
            let decks = b["decks"].as_array().map(|a| a.iter().filter_map(|d| d.as_u64().map(|d| d as usize)).collect()).unwrap_or_default();
            if b["near"].as_str() != Some("entrance") {
                return Err(format!("{key}: bays.{name}.near is entrance"));
            }
            let word_colour = b["wordColour"].as_str().filter(|c| matches!(*c, "white" | "lines")).ok_or_else(|| format!("{key}: bays.{name}.wordColour is white or lines"))?.to_string();
            bays.push(BaySet { use_, count, decks, green: b["fill"].as_str() == Some("green"), word: b["word"].as_str().unwrap_or_default().to_string(), word_colour });
        }
        let storeys = g["storeys"].as_f64().filter(|n| *n >= 1.0);
        let lift_cores = g["liftCores"].as_u64().map(|n| n as usize);
        let clearance = g["clearanceM"].as_f64().filter(|c| *c > 1.5);
        let ceiling_painted = match g["ceiling"]["finish"].as_str() {
            None | Some("bare") => false,
            Some("painted") => true,
            Some(f) => return Err(format!("{key}: ceiling.finish {f} is painted or bare")),
        };
        let beam_reach = g["ceiling"]["beamReachM"].as_f64().filter(|r| *r >= 0.0);
        out.insert(
            key.clone(),
            GarageSurvey { lines: colour("lines")?, arrows: colour("arrows")?, level_colours, white_base: g["whiteBaseM"].as_f64().unwrap_or(0.0), bays, storeys, lift_cores, clearance, ceiling_painted, beam_reach },
        );
    }
    Ok(out)
}

/// Garage `key`'s surveyed paint (None: not photographed; white lines and bare columns).
pub fn survey(key: &str) -> Option<&'static GarageSurvey> {
    static S: OnceLock<HashMap<String, GarageSurvey>> = OnceLock::new();
    S.get_or_init(|| {
        parse_survey(include_bytes!("../../../scripts/world-data/sources/sf-garage-survey.json")).unwrap_or_else(|e| {
            eprintln!("garage paint survey: {e}; none read");
            HashMap::new()
        })
    })
    .get(key)
}

/// The aisles' arrows' version (`--garage-arrows`): in the kit cache's key with them.
pub const ARROWS_VERSION: u32 = 1;
static ARROWS: AtomicBool = AtomicBool::new(true);
static ARROWS_PINNED: AtomicU8 = AtomicU8::new(0);

/// (`--no-garage-arrows` off) With the deck finish, each drive aisle's direction arrows painted
/// on the decks (eo-render `garage_stalls`, the approved `garage-aisle-arrows`); off, the stalls'
/// lines alone.
pub fn set_aisle_arrows(on: bool) {
    ARROWS.store(on, Ordering::Relaxed);
}

/// Tests pin the arrows on or off whatever the command line says.
pub fn pin_aisle_arrows(on: bool) {
    ARROWS_PINNED.store(if on { 2 } else { 1 }, Ordering::Relaxed);
}

/// The decks' aisles have their arrows (only with the deck finish's paint).
pub fn aisle_arrows() -> bool {
    deck_finish()
        && match ARROWS_PINNED.load(Ordering::Relaxed) {
            1 => false,
            2 => true,
            _ => ARROWS.load(Ordering::Relaxed),
        }
}

/// The decks' finish's version (`--garage-deck-finish`): in the kit cache's key with it.
pub const FINISH_VERSION: u32 = 3;
static FINISH: AtomicBool = AtomicBool::new(true);
static FINISH_PINNED: AtomicU8 = AtomicU8::new(0);

/// (`--no-garage-deck-finish` off) The decks in bare cast-in-place concrete (`deck-concrete`)
/// with their stalls' lines painted (eo-render `garage_stalls`); off, the roof membrane the decks
/// first took and no paint.
pub fn set_deck_finish(on: bool) {
    FINISH.store(on, Ordering::Relaxed);
}

/// Tests pin the finish on or off whatever the command line says.
pub fn pin_deck_finish(on: bool) {
    FINISH_PINNED.store(if on { 2 } else { 1 }, Ordering::Relaxed);
}

/// The decks have their finish (only with the garages themselves).
pub fn deck_finish() -> bool {
    any_enabled()
        && match FINISH_PINNED.load(Ordering::Relaxed) {
            1 => false,
            2 => true,
            _ => FINISH.load(Ordering::Relaxed),
        }
}

/// The luminaires' version: in the kit cache's key with `--garage-lights`.
pub const LIGHTS_VERSION: u32 = 1;
static LIGHTS: AtomicBool = AtomicBool::new(false);
// (a test's own thread only: tests run side by side and the shaders read it)
thread_local! {
    static LIGHTS_PINNED: std::cell::Cell<u8> = const { std::cell::Cell::new(0) };
}

/// (`--garage-lights`, with `--garage-structures`) The decks' luminaires, lit at all hours.
pub fn set_lights(on: bool) {
    LIGHTS.store(on, Ordering::Relaxed);
}

/// Tests pin the luminaires on or off whatever the command line says.
pub fn pin_lights(on: bool) {
    LIGHTS_PINNED.set(if on { 2 } else { 1 });
}

/// The decks have luminaires (only with the garages themselves).
pub fn lights() -> bool {
    enabled()
        && match LIGHTS_PINNED.get() {
            1 => false,
            2 => true,
            _ => LIGHTS.load(Ordering::Relaxed),
        }
}

/// One multi-storey garage of the registry.
#[derive(Clone, Debug)]
pub struct Garage {
    pub levels: Option<f64>,
    /// Its mapped entrances, on the scaled ground plan.
    pub entrances: Vec<[f64; 2]>,
    pub capacity: Option<u32>,
}

/// The registry as the kit reads it.
#[derive(Debug, Default)]
pub struct Registry {
    pub garages: HashMap<String, Garage>,
    /// The surveyed floor-to-floor (median), metres.
    pub floor_to_floor: f64,
    /// Column spacing along a deck edge, metres (three surveyed stall spacings).
    pub column_spacing: f64,
    /// A deck's module across: two surveyed stall depths and the aisle between them, metres.
    pub module_width: f64,
    /// The surveyed two-way drive aisle, metres: the width of a ramp between decks.
    pub aisle_width: f64,
    /// The vertical clearance a portal keeps over its apron's mouth, metres: the CBC's for the
    /// vehicular route to the accessible spaces (`parking-vertical-clearance-accessible`).
    pub portal_clearance: f64,
    /// The least light on the decks' walking surface, lux: the CBC's for a means of egress
    /// (`garage-egress-illumination`), what the luminaires are sized to.
    pub egress_lux: f64,
}

/// A file of `public/data/sf/`, as JSON.
fn read_sf(name: &str) -> Result<serde_json::Value, String> {
    let paths = eo_data::DataPaths::discover().map_err(|e| format!("{e:#}"))?;
    let bytes = eo_data::read_maybe_gzip(&paths.sf(name)).map_err(|e| format!("{name}: {e:#}"))?;
    serde_json::from_slice(&bytes).map_err(|e| format!("{name}: {e}"))
}

fn load() -> Result<Registry, String> {
    let reg = read_sf("sf-garages.json.gz")?;
    let survey = read_sf("sf-lot-survey.json.gz")?;
    let s = eo_data::groundscale::scale();
    let mut garages = HashMap::new();
    for g in reg["garages"].as_array().ok_or("sf-garages: no garages")? {
        if g["kind"].as_str() != Some("multi-storey") {
            continue;
        }
        let Some(id) = g["building"].as_str() else { continue };
        let entrances = g["entrances"].as_array().map(|a| a.iter().filter_map(|e| Some([e["at"][0].as_f64()? * s, e["at"][1].as_f64()? * s])).collect()).unwrap_or_default();
        garages.insert(id.to_string(), Garage { levels: g["levels"].as_f64().filter(|l| *l >= 1.0), entrances, capacity: g["city_facility"]["capacity"].as_u64().map(|c| c as u32) });
    }
    let median = |q: &serde_json::Value| q.as_array().and_then(|a| a.get(1)).and_then(|x| x.as_f64());
    let floor_to_floor = median(&reg["survey"]["floorToFloor"]["quartiles"]).ok_or("sf-garages: no surveyed floor-to-floor")?;
    let city = &survey["city"]["90"];
    let (spacing, depth, aisle) = match (median(&city["spacing"]), median(&city["depth"]), median(&city["aisle"])) {
        (Some(s), Some(d), Some(a)) => (s, d, a),
        _ => return Err("sf-lot-survey: no 90 degree spacing, depth and aisle".into()),
    };
    let rb = eo_data::standards::Rulebook::bundled("us-ca-sf").map_err(|e| format!("standards: {e:#}"))?;
    let portal_clearance = rb.parking_vertical_clearance_accessible().map_err(|e| format!("standards: {e:#}"))?;
    let egress_lux = rb.egress_illumination_min().map_err(|e| format!("standards: {e:#}"))?;
    Ok(Registry { garages, floor_to_floor, column_spacing: 3.0 * spacing, module_width: 2.0 * depth + aisle, aisle_width: aisle, portal_clearance, egress_lux })
}

/// What a garage's street side asks of its plan, measured from the street world by the caller
/// (eo-render `kit::plan_kit_building`): the deck a mapped entrance's bay opens on (a street
/// that stands at an upper deck's level, up a hill), and how high the ground outside a bay
/// stands over the ground deck's floor (an open bay below it is walled up to it, a retaining
/// wall where the hill rises against the garage).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Site {
    /// (edge index, bay index) to the deck its portal opens on (absent: the ground), and when
    /// its street stands under that deck, the street's height over the floor of the storey
    /// below: there the bay opens from the street to the deck (the portal's throat), its apron
    /// rising inside to the deck.
    pub portal_decks: BTreeMap<(usize, usize), (usize, Option<f64>)>,
    /// (edge index, bay index) to the ground outside it over the ground deck's floor, metres
    /// (absent: under every opening's sill).
    pub bay_grade: BTreeMap<(usize, usize), f64>,
}

impl Site {
    pub fn is_empty(&self) -> bool {
        self.portal_decks.is_empty() && self.bay_grade.is_empty()
    }
}

thread_local! {
    static SITE: RefCell<Option<(String, Site)>> = const { RefCell::new(None) };
}

/// Run `f` (a plan of garage `key`) with `site`, on this thread only; the site before it is
/// back afterwards, a panic in `f` included.
pub fn with_site<R>(key: &str, site: Site, f: impl FnOnce() -> R) -> R {
    struct Restore(Option<(String, Site)>);
    impl Drop for Restore {
        fn drop(&mut self) {
            let prev = self.0.take();
            SITE.with(|s| *s.borrow_mut() = prev);
        }
    }
    let _restore = Restore(SITE.with(|s| s.replace(Some((key.to_string(), site)))));
    f()
}

/// The site the plan of garage `key` runs with on this thread (None: the plain plan).
pub fn site(key: &str) -> Option<Site> {
    SITE.with(|s| s.borrow().as_ref().filter(|(k, _)| k == key).map(|(_, site)| site.clone()))
}

/// The registry (loaded once; None when a file is missing, and then no building is a garage).
pub fn registry() -> Option<&'static Registry> {
    static R: OnceLock<Option<Registry>> = OnceLock::new();
    R.get_or_init(|| match load() {
        Ok(r) => Some(r),
        Err(e) => {
            eprintln!("garage structures: {e}; garages drawn as before");
            None
        }
    })
    .as_ref()
}

/// The garage of record `key` (its source key), when the rule is on.
pub fn garage(key: &str) -> Option<&'static Garage> {
    if !enabled() && !(stockton_garage() && key == SUTTER_STOCKTON_KEY) {
        return None;
    }
    registry()?.garages.get(key)
}

/// One garage of the registry as the map marks it: every kind the registry
/// lists, not only the multi-storey structures the planner draws.
#[derive(Clone, Debug, PartialEq)]
pub struct Record {
    /// The game's building id (the kit record's source key).
    pub key: String,
    /// `multi-storey`, `underground`, `rooftop` or `unknown`.
    pub kind: String,
    /// The SFMTA facility's name, where the registry matched one.
    pub name: Option<String>,
    /// That facility's spaces, where the registry has them.
    pub capacity: Option<u32>,
    /// The footprint's mean vertex, in the city file's metres (unscaled): where
    /// the garage is, even where the game's merged building set no longer
    /// carries its record (one the footprint pack supersedes).
    pub centroid: [f64; 2],
    /// Its mapped entrances, in the city file's metres (unscaled).
    pub entrances: Vec<[f64; 2]>,
}

fn load_records() -> Result<Vec<Record>, String> {
    let reg = read_sf("sf-garages.json.gz")?;
    let mut out = Vec::new();
    for g in reg["garages"].as_array().ok_or("sf-garages: no garages")? {
        let Some(key) = g["building"].as_str() else { continue };
        let (Some(cx), Some(cz)) = (g["centroid"][0].as_f64(), g["centroid"][1].as_f64()) else {
            return Err(format!("sf-garages: garage {key} has no centroid"));
        };
        let entrances = g["entrances"]
            .as_array()
            .map(|a| a.iter().filter_map(|e| Some([e["at"][0].as_f64()?, e["at"][1].as_f64()?])).collect())
            .unwrap_or_default();
        out.push(Record {
            key: key.to_string(),
            kind: g["kind"].as_str().unwrap_or("unknown").to_string(),
            name: g["city_facility"]["name"].as_str().map(str::to_string),
            capacity: g["city_facility"]["capacity"].as_u64().map(|c| c as u32),
            centroid: [cx, cz],
            entrances,
        });
    }
    Ok(out)
}

/// Every garage of `public/data/sf/sf-garages.json.gz`, in the registry's order
/// (loaded once; None when the file is missing or unreadable). Unlike
/// [`registry`], which keeps the multi-storey structures the planner draws, this
/// lists the underground, rooftop and unknown kinds too.
pub fn records() -> Option<&'static [Record]> {
    static R: OnceLock<Option<Vec<Record>>> = OnceLock::new();
    R.get_or_init(|| match load_records() {
        Ok(r) => Some(r),
        Err(e) => {
            eprintln!("garage registry: {e}; no garages marked on the map");
            None
        }
    })
    .as_deref()
}

/// Make a classified record a parking structure when it is a registry garage:
/// its archetype, and its storeys as decks of the surveyed floor-to-floor.
pub fn reclassify(c: &mut crate::classify::Classified, key: &str, height_guessed: bool, recorded_storeys: Option<f64>) {
    let (Some(decks), Some(r)) = (deck_count(key, c.height, height_guessed, recorded_storeys), registry()) else { return };
    c.archetype = crate::classify::PARKING_STRUCTURE;
    c.storeys = decks;
    c.height = decks * r.floor_to_floor;
}
