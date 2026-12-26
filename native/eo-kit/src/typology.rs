//! per-building facade typology: the window module drawn per building, so
//! no two neighbours share one rhythm, and a tower's facade system drawn
//! from its family, its era and, where it is known, its identity.
//!
//! The archetype ports each write one window module (a Victorian's 3.3 m
//! bay at 0.52 of it, an Edwardian's 3.0 m at 0.48, a mid-century window
//! wall's 3.2 m mullions, a tower family's piers): across a census of the
//! city (`eo-kit/examples` census, 1 record in 7) every Edwardian, Victorian,
//! mid-century and tower record drew its archetype's one module, so the
//! city read as one tiled texture near and far. Here, after the spec is
//! written and before anything is planned (so the near rungs and the far
//! box, which both read the spec, agree):
//!
//! * *Residential and commercial fronts* (`vary`): the bay pitch, the window
//!   width share, sill and head move per building inside the ranges the
//!   city's building types show, from its own seeded draw (`<seed>|typology`,
//!   so the archetype's own random stream is untouched):
//!   - window width: a timber-era double-hung sash is about 0.75-1.0 m wide
//!     in a 2.4-3.6 m bay (SF Planning, Residential Design Guidelines,
//!     windows section: "vertically oriented, double-hung"; NPS Preservation
//!     Brief 9, The Repair of Historic Wooden Windows: sash windows of the
//!     period), a share of about 0.3-0.65;
//!   - sill height 0.6-1.1 m (the California Building Code's 24 in minimum
//!     sill for an operable window more than 72 in above grade, CBC 1015.8,
//!     and the 44 in maximum to an emergency escape opening, CBC 1031.3.1);
//!   - storey head clear 0.25-0.7 m;
//!   - a mid-century window wall's mullion pitch 1.2-3.6 m and spandrel
//!     0.8-1.3 m.
//! * *Towers* (`tower`): a family of facade systems instead of two, its
//!   module drawn per tower: a unitised curtain wall (a 5 ft, 1.52 m, or
//!   4 ft, 1.22 m, module: the common unitised panel widths, AAMA CW-DG-1
//!   Curtain Wall Design Guide), a stick curtain wall with expressed
//!   mullions, horizontal ribbon windows over deep spandrels, punched
//!   precast, precast with vertical fins, and the prewar masonry pier grid,
//!   with the pane's coating, the spandrel's finish and the stone's tone
//!   per tower. Known towers take their own system (`TOWER_IDENTITY`).
//!
//! * *Every face glazed* (`glaze_every_face`): a tower is windowed on all its
//!   sides off a lot line (the port glazed its four longest only).
//! * *Victorian height* (`reclassify`): a "Victorian row" front taller than a
//!   Victorian house stands is drawn as the apartment house it is.
//! * *Period paint and trim* (`PERIOD_BODY`, `period_trim`): the timber
//!   rows' bodies take the city's pastels as well as its period colours, and
//!   their trim is a white or a stone, not a signal red.
//!
//! Switch: `EO_FACADE_TYPOLOGY=off` (eo-app `--no-facade-typology`): every
//! spec as the port writes it. On, `cache_tag` names the kit tile cache.

use crate::classify::Classified;
use crate::js::*;
use crate::rng::Rng;

/// Bump when a draw changes (names the kit tile cache folder).
pub const VERSION: u32 = 8;

static PINNED: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
static DETAIL_TIER: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

/// Tests that compare the plan with the JS planner pin the typology off
/// (the JS game draws the port's one module), as they pin the ground plan to 1:1.
pub fn pin(on: bool) {
    PINNED.store(if on { 2 } else { 1 }, std::sync::atomic::Ordering::Relaxed);
}

/// Undo [`pin`]: the typology follows its switch again.
pub fn unpin() {
    PINNED.store(0, std::sync::atomic::Ordering::Relaxed);
}

/// Sets whether high-detail modular kit geometry is enabled by the active
/// quality tier (`Low`/`Medium` = `false`, `High`/`Hyper`/`--play` = `true`).
/// Explicit `EO_KIT_DETAIL` env and `--kit-detail` / `--no-kit-detail` CLI
/// overrides still take precedence over the tier default.
pub fn set_detail(on: bool) {
    DETAIL_TIER.store(if on { 2 } else { 1 }, std::sync::atomic::Ordering::Relaxed);
}

static ENABLED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);

/// Enable or disable facade typology (`--no-facade-typology`).
pub fn set_enabled(on: bool) {
    ENABLED.store(on, std::sync::atomic::Ordering::Relaxed);
}

/// Whether facade typology is enabled (`--no-facade-typology`).
pub fn enabled() -> bool {
    match PINNED.load(std::sync::atomic::Ordering::Relaxed) {
        1 => false,
        2 => true,
        _ => ENABLED.load(std::sync::atomic::Ordering::Relaxed),
    }
}

/// High-detail modular architectural geometry and LOD silhouette retention.
/// Follows `enabled()` (so JS parity tests pinning typology off stay untouched).
/// Defaults off for lean `low`/`medium` budgets unless enabled by `set_detail(true)`
/// (`high`/`hyper`/`--play`) or `--kit-detail`; `--no-kit-detail` disables it independently.
pub fn detail_enabled() -> bool {
    if !enabled() || crate::pcg::package::active() {
        return false;
    }
    if PINNED.load(std::sync::atomic::Ordering::Relaxed) == 2 {
        return true;
    }
    if let Some(flag) = std::env::args().rev().find(|a| a == "--kit-detail" || a == "--no-kit-detail") {
        return flag == "--kit-detail";
    }
    DETAIL_TIER.load(std::sync::atomic::Ordering::Relaxed) == 2
}

static WALL_FEET: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// How far below its floor a front's base course (a water table, a shop
/// front's kick and piers, a tower's portal plinth) is carried with
/// `--kit-wall-feet`, metres: past the drop of a sloped walk along the front
/// below the floor the frontage sets, so no undercut shows between the wall
/// and the paving. The global street creator's value (merged with it on
/// 2026-12-09): NOT sourced from a survey or a standard yet; a sourced rule
/// (the lowest drawn paving along the front, as eo-street's foundation skirt
/// reads the lowest ground under the outline) is owed before it turns on
/// outside `--streetscape`.
pub const WALL_FOOT_BELOW_FLOOR_M: f64 = 0.65;

/// `--kit-wall-feet` (eo-app: on with `--streetscape` unless
/// `--no-kit-wall-feet`; off by default): with high detail on, the fronts'
/// base courses run `WALL_FOOT_BELOW_FLOOR_M` below the floor (eo-kit mesh
/// `belowFloor`: not clamped at the floor). Off: they stop where they stood
/// before the global creator's merge.
pub fn set_wall_feet(on: bool) {
    WALL_FEET.store(on, std::sync::atomic::Ordering::Relaxed);
}

/// Whether the fronts' base courses run below the floor (`--kit-wall-feet`,
/// with high detail on).
pub fn wall_feet() -> bool {
    WALL_FEET.load(std::sync::atomic::Ordering::Relaxed) && detail_enabled()
}

/// A tag for the kit tile cache key (empty when off).
pub fn cache_tag() -> String {
    let feet = if wall_feet() { "+wall-feet-v2" } else { "" };
    let feet = if records() { format!("{feet}+tower-records-v2") } else { feet.to_string() };
    if !enabled() {
        String::new()
    } else if detail_enabled() {
        format!("typology-v{VERSION}-d3{feet}")
    } else {
        format!("typology-v{VERSION}-nodetail")
    }
}

/// A tower glazes every face off a lot line (downtown_tower.rs `glazed_edges`).
pub fn glaze_every_face() -> bool {
    enabled()
}

/// The tallest front a Victorian row house stands, metres. San Francisco's
/// Victorian-era row houses and flats (Italianate, Stick and Queen Anne,
/// 1860s-1900; SF Planning Department, Alamo Square Landmark District
/// walking tour: "houses and flats" in Victorian- and Edwardian-era styles)
/// are wood-framed houses of up to three storeys over a raised basement, at
/// the period's 10-12 ft (3.0-3.7 m) storeys: three of 3.7 m over a 1.5 m
/// basement and a 2 m cornice or gable is about 15 m. A taller front the
/// classifier calls a Victorian row is a later apartment house (the six- and
/// seven-storey walk-ups of the 1900s-1920s), drawn as one.
pub const VICTORIAN_MAX_HEIGHT_M: f64 = 15.5;

/// Correct a classification the facade rules know better: a Victorian row
/// taller than a Victorian house is drawn as a bay-window apartment house.
/// Runs on every classification (the kit and the far box agree).
pub fn reclassify(c: &mut Classified) {
    if !enabled() {
        return;
    }
    if c.archetype == crate::classify::VICTORIAN_ROW && c.height > VICTORIAN_MAX_HEIGHT_M {
        c.archetype = crate::classify::BAY_WINDOW_APARTMENT;
        c.reason = format!("{} (typology: {:.1} m is past a Victorian house's {VICTORIAN_MAX_HEIGHT_M} m)", c.reason, c.height);
    }
}

/// A timber row's trim finish: the port's signal red (#a32820, CIELAB C*
/// about 55) round every cornice, sill and surround drew red cages on dark
/// bodies; the period's polychrome puts its strong colour on small details,
/// with the trim white or a body tone (Pomada and Larsen, Painted Ladies:
/// San Francisco's Resplendent Victorians, 1978). Drawn as the white trim.
pub fn period_trim(trim: &'static str) -> &'static str {
    if enabled() && trim == "signal-red" {
        "painted-white"
    } else {
        trim
    }
}

/// The timber rows' painted bodies with the typology on (tint, weight): the
/// port's whites and period colours, fewer of the dark ones, and the pastels
/// that the city's Victorian and Edwardian streets are known for (the
/// colourist repaintings from the 1960s on: Pomada and Larsen, Painted
/// Ladies: San Francisco's Resplendent Victorians, 1978). Every body is
/// under the wall chroma cap (wall_paint.rs, C* 25; unit tested).
pub const PERIOD_BODY: [(u32, f64); 18] = [
    (0xffffff, 1.8), // white
    (0xf1e7d2, 1.4), // cream
    (0xc8cacc, 1.2), // pale grey
    (0xecdfb3, 1.4), // butter yellow
    (0xb8cee0, 1.6), // dusty blue
    (0xa3c2cc, 1.1), // robin's egg
    (0xebcbb8, 1.0), // peach
    (0xe2c1c2, 0.9), // blush rose
    (0xc8d1c2, 1.1), // muted SF sage
    (0xd8d2c0, 0.7), // putty
    (0xa2ac98, 1.1), // eucalyptus sage
    (0x74899e, 1.1), // slate blue
    (0x6c727a, 0.8), // slate charcoal (stays >= 0.11 linear in shade)
    (0x647690, 0.9), // coastal slate navy
    (0x888f6e, 0.6), // olive
    (0x74928f, 0.9), // teal
    (0x966c67, 0.8), // oxblood burgundy
    (0xc2b28f, 0.8), // warm ochre
];

/// The Postcard Row's bodies, house by house (710-720 Steiner Street): a
/// different pastel on each, the row's famous run of colours (its
/// polychrome: a body, a white trim and the detail colours; Wikipedia,
/// Painted ladies). The hues are the row's kind of colours, not a survey of
/// its present paint.
pub const POSTCARD_BODIES: [u32; 7] = [0xc0d2de, 0xecdfb3, 0xc9d7bf, 0xebcbb8, 0xd3e0e6, 0xe5d7ab, 0xe4c6c4];

fn lerp(a: f64, b: f64, t: f64) -> f64 {
    a + (b - a) * t
}

/// One building's draw of its window module.
#[derive(Clone, Copy, Debug)]
struct Module {
    /// Bay pitch factor.
    bay: f64,
    /// Window width factor.
    width: f64,
    /// Sill and head clear offsets, metres.
    sill: f64,
    head: f64,
    /// Lights across a window (None: the port's).
    mullions: Option<i64>,
    /// A ribbon's spandrel offset (m) and mullion pitch factor.
    spandrel: f64,
    ribbon: f64,
}

fn module_for(c: &Classified) -> Module {
    let mut r = Rng::new(&format!("{}|typology", c.seed));
    let (u0, u1, u2, u3, u4, u5, u6) = (r.next(), r.next(), r.next(), r.next(), r.next(), r.next(), r.next());
    // Per archetype: (bay factor range, width factor range, sill range, head range).
    let (bay, width, sill, head) = match c.archetype {
        crate::classify::VICTORIAN_ROW => ((0.86, 1.14), (0.78, 1.18), (-0.14, 0.1), (-0.16, 0.1)),
        crate::classify::EDWARDIAN_FLATS => ((0.86, 1.2), (0.8, 1.25), (-0.12, 0.14), (-0.14, 0.14)),
        crate::classify::STUCCO_ROW | crate::classify::COTTAGE_GARAGE => ((0.85, 1.18), (0.78, 1.22), (-0.12, 0.16), (-0.1, 0.18)),
        crate::classify::BAY_WINDOW_APARTMENT => ((0.86, 1.16), (0.8, 1.2), (-0.1, 0.14), (-0.12, 0.14)),
        crate::classify::MIDCENTURY_STUCCO => ((0.8, 1.25), (0.75, 1.3), (-0.15, 0.15), (-0.12, 0.15)),
        _ => ((0.85, 1.2), (0.8, 1.2), (-0.1, 0.12), (-0.12, 0.12)),
    };
    let mullions = match c.archetype {
        // timber-era sashes: one meeting rail; a pair or a three-light group now and then.
        crate::classify::VICTORIAN_ROW | crate::classify::EDWARDIAN_FLATS => Some(if u4 < 0.62 { 0 } else if u4 < 0.9 { 1 } else { 2 }),
        crate::classify::STUCCO_ROW | crate::classify::BAY_WINDOW_APARTMENT => Some(if u4 < 0.45 { 0 } else if u4 < 0.85 { 1 } else { 2 }),
        crate::classify::MIDCENTURY_STUCCO => Some(if u4 < 0.5 { 0 } else { 1 }),
        _ => None,
    };
    Module {
        bay: lerp(bay.0, bay.1, u0),
        width: lerp(width.0, width.1, u1),
        sill: lerp(sill.0, sill.1, u2),
        head: lerp(head.0, head.1, u3),
        mullions,
        spandrel: lerp(-0.25, 0.25, u5),
        ribbon: lerp(0.4, 1.12, u6),
    }
}

fn scale_key(o: &mut Map<String, J>, key: &str, k: f64, lo: f64, hi: f64) {
    if let Some(v) = o.get(key).and_then(|v| v.as_f64()) {
        o.insert(key.into(), jn((v * k).clamp(lo, hi)));
    }
}

fn add_key(o: &mut Map<String, J>, key: &str, d: f64, lo: f64, hi: f64) {
    if let Some(v) = o.get(key).and_then(|v| v.as_f64()) {
        o.insert(key.into(), jn((v + d).clamp(lo.min(v), hi.max(v))));
    }
}

/// A window's own keys (a windowSpec, a bay or a bay's storey override; a
/// bay's `width` is the bay's, `window_width` false there).
fn vary_window(o: &mut Map<String, J>, m: &Module, window_width: bool) {
    scale_key(o, "widthRatio", m.width, 0.22, 0.78);
    scale_key(o, "openingWidth", m.width, 0.5, 4.0);
    if window_width {
        scale_key(o, "width", m.width, 0.5, 4.0);
    }
    // (`--full-bay-openings`) The opening behind a bay is no window of its own: it ends where the
    // bay's glass does, whatever this building draws for its windows.
    if o.get("behindBay").and_then(|v| v.as_bool()) != Some(true) {
        add_key(o, "sillHeight", m.sill, 0.6, 1.1);
        add_key(o, "headClear", m.head, 0.25, 0.7);
        add_key(o, "head", -m.head, 1.6, 4.2);
    }
    if let (Some(n), true) = (m.mullions, o.contains_key("mullions")) {
        if o.get("mullions").and_then(|v| v.as_f64()).is_some() {
            o.insert("mullions".into(), json!(n));
        }
    }
}

fn vary_elevation(e: &mut J, m: &Module) {
    let Some(o) = e.as_object_mut() else { return };
    scale_key(o, "bayWidth", m.bay, 1.6, 8.0);
    // A punched elevation on the planner's default window (elevation.rs
    // defaults: widthRatio 0.55, sill 0.9 m, head clear 0.5 m) takes the
    // building's draw on those.
    let punched = matches!(o.get("window").and_then(|v| v.as_str()), Some("punched") | None);
    if punched && !o.contains_key("windowSpec") {
        o.insert("windowSpec".into(), json!({ "widthRatio": 0.55, "sillHeight": 0.9, "headClear": 0.5 }));
    }
    if let Some(ws) = o.get_mut("windowSpec").and_then(|v| v.as_object_mut()) {
        vary_window(ws, m, true);
    }
    if let Some(rs) = o.get_mut("ribbonSpec").and_then(|v| v.as_object_mut()) {
        add_key(rs, "spandrelHeight", m.spandrel, 0.75, 1.4);
        add_key(rs, "headClear", 0.5 * m.head, 0.25, 0.7);
        if rs.get("mullionSpacing").and_then(|v| v.as_f64()).is_some_and(|s| s < 20.0) {
            scale_key(rs, "mullionSpacing", m.ribbon, 1.2, 3.6);
        }
    }
    // The bays an archetype fitted to its front keep their widths (a lot's
    // entry, oriel and plain bays); their windows take the building's draw.
    if let Some(bays) = o.get_mut("bays").and_then(|v| v.as_array_mut()) {
        for b in bays.iter_mut() {
            let Some(bo) = b.as_object_mut() else { continue };
            vary_window(bo, m, false);
            if let Some(st) = bo.get_mut("storeys") {
                let items: Vec<&mut J> = match st {
                    J::Object(map) => map.values_mut().collect(),
                    J::Array(a) => a.iter_mut().collect(),
                    _ => vec![],
                };
                for s in items {
                    if let Some(so) = s.as_object_mut() {
                        vary_window(so, m, false);
                    }
                }
            }
        }
    }
}

/// Vary one spec's window module in place (towers draw theirs in `tower`).
pub fn vary(c: &Classified, spec: &mut J) {
    if !enabled() || c.archetype == crate::classify::DOWNTOWN_TOWER || !spec.is_object() {
        return;
    }
    let m = module_for(c);
    let Some(els) = spec.get_mut("elevations").and_then(|v| v.as_object_mut()) else { return };
    for (k, v) in els.iter_mut() {
        if k == "byEdge" {
            if let Some(by) = v.as_object_mut() {
                for e in by.values_mut() {
                    vary_elevation(e, &m);
                }
            }
        } else {
            vary_elevation(v, &m);
        }
    }
    if let Some(meta) = spec.get_mut("archetype").and_then(|v| v.as_object_mut()) {
        meta.insert("typology".into(), json!({ "bay": m.bay, "width": m.width, "sill": m.sill, "head": m.head }));
    }
}

// ---------------------------------------------------------------------------
// Towers.
// ---------------------------------------------------------------------------

/// A tower's facade system as the tower archetype draws it.
#[derive(Clone, Debug, PartialEq)]
pub struct Tower {
    /// The system's name (the far box reads it): `curtain-flush`,
    /// `curtain-mullion`, `ribbon-band`, `precast-punched`, `precast-fin`,
    /// `masonry-pier`, `granite-bay`.
    pub system: &'static str,
    /// The archetype family it stands in for (`curtain-wall`, `punched-grid`, `prewar-masonry`).
    pub family: &'static str,
    pub wall: &'static str,
    pub spandrel: &'static str,
    pub glass: &'static str,
    /// The piers' and mullion caps' finish (the `trim` slot).
    pub trim: &'static str,
    pub spandrel_band: f64,
    pub pier_width: f64,
    pub pier_projection: f64,
    pub pier_spacing: f64,
    pub band_projection: f64,
    pub reveal: f64,
    /// A multiply on the wall (and spandrel) stone, 0xRRGGBB (None: the finish's own colour).
    pub stone_tint: Option<u32>,
}

/// Towers whose facade system is on record: (source key, system, stone tint).
///
/// * 555 California Street (1969): "clad in costly polished or rough
///   carnelian granite", with "thousands of bay windows" (Wikipedia, 555
///   California Street). Carnelian granite is a deep red-brown, polished it
///   reads near black with the sky in it; drawn as a dark brown stone (on the
///   ashlar finish, #d6cbb6, the tint draws about #3c322f, a polished dark
///   granite's diffuse reflectance of about 0.03-0.05), bronze-dark glass.
/// * Embarcadero Center 1-4 (1971-1982): "a repetition of concrete and glass
///   panels that organize the facade in narrow and tall windows and vertical
///   concrete stripes that protrude slightly from the window plane"
///   (buildingsdb.com, One Embarcadero Center): light precast with fins.
pub const TOWER_IDENTITY: [(&str, &str, Option<u32>); 5] = [
    ("288511106", "granite-bay", Some(0x4a4044)),
    ("32612608", "precast-fin", Some(0xf4f1ea)),
    ("32612520", "precast-fin", Some(0xf4f1ea)),
    ("32612538", "precast-fin", Some(0xf4f1ea)),
    ("616812910", "precast-fin", Some(0xf4f1ea)),
];

/// A coated or tinted pane, a weight: what the city's curtain walls show
/// (grey and bronze tints of the 1960s-80s, silver reflective coatings of
/// the 1980s, the blue-grey and clear low-e glass of the 2000s).
const CURTAIN_GLASS: [(&str, f64); 5] = [("glass-film", 1.0), ("glass-reflective", 1.3), ("glass-sky", 1.0), ("glass-dark", 0.8), ("glass-clear", 0.9)];
/// Spandrel and mullion finishes of a curtain wall.
const CURTAIN_METAL: [&str; 4] = ["anodized-aluminium", "painted-steel-mid", "perforated-metal", "painted-steel-light"];
/// Stone and precast faces, and a per-tower tone over each (multiplies;
/// white cement precast reads lightest, aged grey concrete darker; a buff
/// limestone and a pink-grey granite).
const STONE: [&str; 4] = ["concrete-precast", "limestone-ashlar", "cast-stone", "painted-block"];
const STONE_TONES: [u32; 6] = [0xffffff, 0xf6f2ea, 0xe8e6e2, 0xf2e6d6, 0xd9d6d0, 0xeee4dc];
/// Calibrated real-world SF Financial District / Market Street stone, granite, and precast tones
/// used when `--kit-detail` is active (warm limestone buff, sandstone tan, rose-grey granite,
/// weathered precast grey, slate-charcoal granite, bronze-taupe precast) — breaks up uniform
/// pale-white tower facades while keeping linear dielectric reflectance in measured physical ranges.
const STONE_TONES_DETAIL: [u32; 10] = [
    0xd9cbb4, // warm buff limestone
    0xc6b397, // sandstone tan
    0xc4aba1, // rose-grey granite
    0xb8b4ab, // weathered grey precast
    0x787d83, // coastal slate granite
    0x94897c, // bronze-taupe precast
    0xd9d4c8, // muted off-white stone (no chalk blowout)
    0xd1cfc8, // cool architectural concrete
    0xccb89a, // warm ochre terracotta-stone
    0x8a8b8d, // mid pewter granite
];

fn weighted<'a>(roll: f64, list: &[(&'a str, f64)]) -> &'a str {
    let total: f64 = list.iter().map(|e| e.1).sum();
    let mut at = roll * total;
    for e in list {
        at -= e.1;
        if at < 0.0 {
            return e.0;
        }
    }
    list[list.len() - 1].0
}

/// `--tower-records` (off by default; off, the draws and the cache key are as
/// before): towers in `assets/sf-tower-records.json` take their sourced system,
/// wall colour and glass, and every other tower draws from a mix by family in
/// place of near-equal pale stones.
static RECORDS: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

pub fn set_records(on: bool) {
    RECORDS.store(on, std::sync::atomic::Ordering::Relaxed);
}

pub fn records() -> bool {
    RECORDS.load(std::sync::atomic::Ordering::Relaxed)
}

const SYSTEMS: [&str; 7] = ["curtain-flush", "curtain-mullion", "ribbon-band", "precast-punched", "precast-fin", "granite-bay", "masonry-pier"];

struct Recorded {
    key: String,
    system: &'static str,
    wall: &'static str,
    glass: &'static str,
    crown: Option<crate::tower_top::Top>,
}

fn recorded(key: &str) -> Option<&'static Recorded> {
    static TABLE: std::sync::OnceLock<Vec<Recorded>> = std::sync::OnceLock::new();
    let table = TABLE.get_or_init(|| {
        let json: J = serde_json::from_str(include_str!("../../assets/sf-tower-records.json")).expect("sf-tower-records.json");
        let rows = json.get("towers").and_then(|v| v.as_array()).cloned().unwrap_or_default();
        rows.iter()
            .filter_map(|r| {
                let text = |k: &str| r.get(k).and_then(|v| v.as_str());
                let system = SYSTEMS.into_iter().find(|s| Some(*s) == text("system"))?;
                let glass = CURTAIN_GLASS.iter().map(|g| g.0).find(|g| Some(*g) == text("glass"))?;
                // (leaked once: a few dozen names)
                let wall = &*format!("painted-white@{}", text("wall_srgb")?.trim_start_matches('#')).leak();
                Some(Recorded { key: text("key")?.to_string(), system, wall, glass, crown: text("top").and_then(crate::tower_top::Top::parse) })
            })
            .collect()
    });
    table.iter().find(|r| r.key == key)
}

/// The top form a listed tower's record names.
pub fn recorded_top(key: &str) -> Option<crate::tower_top::Top> {
    recorded(key).and_then(|r| r.crown)
}

// The mix for a tower without a record: tones read by eye from licensed
// photographs of downtown (INFERRED), about a third of them dark.
const WHITE: [&str; 3] = ["painted-white@e4e2dc", "painted-white@d8d6cf", "painted-white@cfd0cd"];
const BEIGE: [&str; 3] = ["painted-white@cbbfa8", "painted-white@b9a98e", "painted-white@d2c4a6"];
const GREY: [&str; 2] = ["painted-white@a3a29d", "painted-white@85878a"];
const DARK: [&str; 5] = ["painted-white@2e3033", "painted-white@3c4044", "painted-white@4a3a30", "painted-white@5e3f3a", "painted-white@54483c"];
const BRICK: [&str; 3] = ["painted-white@8e5a46", "painted-white@a9745a", "painted-white@c3a586"];
const TINTED: [(&str, &str); 3] = [("painted-white@6f827a", "glass-sky"), ("painted-white@76848f", "glass-sky"), ("painted-white@aeb6bc", "glass-reflective")];

/// (wall, glass) for an unrecorded tower of `family`; `u`, `v` in 0..1.
fn mix_of(family: &str, u: f64, v: f64) -> (&'static str, &'static str) {
    let pick = |list: &[&'static str]| list[(v * list.len() as f64) as usize % list.len()];
    // shares of white, beige, grey, dark, brick, tinted glass
    let shares: [f64; 6] = match family {
        "prewar-masonry" => [0.22, 0.40, 0.10, 0.06, 0.22, 0.0],
        "curtain-wall" => [0.08, 0.04, 0.05, 0.43, 0.0, 0.40],
        _ => [0.22, 0.24, 0.14, 0.30, 0.10, 0.0],
    };
    let mut at = u;
    let mut class = 0;
    while class < 5 && at >= shares[class] {
        at -= shares[class];
        class += 1;
    }
    let lit = if v < 0.5 { "glass-clear" } else { "glass-reflective" };
    match class {
        0 => (pick(&WHITE), lit),
        1 => (pick(&BEIGE), if v < 0.6 { "glass-dark" } else { "glass-clear" }),
        2 => (pick(&GREY), "glass-dark"),
        3 => (pick(&DARK), "glass-dark"),
        4 => (pick(&BRICK), "glass-clear"),
        _ => TINTED[(v * 3.0) as usize % 3],
    }
}

/// One tower's facade system (`family`: the family the port drew; `prewar`
/// when the record is a prewar tower). None with the typology off.
pub fn tower(c: &Classified, family: &'static str) -> Option<Tower> {
    if !enabled() {
        return None;
    }
    let mut r = Rng::new(&format!("{}|tower-typology", c.seed));
    let u: Vec<f64> = (0..10).map(|_| r.next()).collect();
    let key = c.record_id.strip_prefix("sf-building-").unwrap_or(&c.record_id);
    let row = if records() { recorded(key) } else { None };
    let known = TOWER_IDENTITY.iter().find(|(id, _, _)| *id == key);
    let system: &'static str = match row.map(|r| r.system).or(known.map(|k| k.1)) {
        Some(s) => s,
        None => match family {
            "prewar-masonry" => "masonry-pier",
            "curtain-wall" => {
                if u[0] < 0.55 {
                    "curtain-flush"
                } else if u[0] < 0.85 {
                    "curtain-mullion"
                } else {
                    "ribbon-band"
                }
            }
            _ => {
                if u[0] < 0.5 {
                    "precast-punched"
                } else if u[0] < 0.8 {
                    "precast-fin"
                } else {
                    "ribbon-band"
                }
            }
        },
    };
    let detail_on = detail_enabled();
    let stone = STONE[(u[1] * STONE.len() as f64) as usize % STONE.len()];
    let tone = if detail_on {
        STONE_TONES_DETAIL[(u[2] * STONE_TONES_DETAIL.len() as f64) as usize % STONE_TONES_DETAIL.len()]
    } else {
        STONE_TONES[(u[2] * STONE_TONES.len() as f64) as usize % STONE_TONES.len()]
    };
    let glass = weighted(u[3], &CURTAIN_GLASS);
    let metal = CURTAIN_METAL[(u[4] * CURTAIN_METAL.len() as f64) as usize % CURTAIN_METAL.len()];
    // Unitised panel modules: 5 ft (1.524 m) most often, 4 ft (1.219 m), 1.5 m metric, 6 ft (1.829 m).
    let pane = [1.524, 1.524, 1.219, 1.5, 1.829][(u[5] * 5.0) as usize % 5];
    let t = |i: usize, a: f64, b: f64| lerp(a, b, u[i]);
    let masonry_glass = if detail_on {
        if u[9] < 0.35 {
            "glass-dark"
        } else if u[9] < 0.65 {
            "glass-clear"
        } else {
            glass
        }
    } else {
        "glass-clear"
    };
    let punched_glass = if detail_on {
        if u[9] < 0.38 {
            "glass-dark"
        } else if u[9] < 0.68 {
            glass
        } else {
            "glass-clear"
        }
    } else if u[9] < 0.7 {
        "glass-clear"
    } else {
        glass
    };
    let mut tw = match system {
        "curtain-flush" => Tower {
            system,
            family: "curtain-wall",
            wall: "anodized-aluminium",
            spandrel: metal,
            glass,
            trim: metal,
            spandrel_band: t(6, 0.85, 1.3),
            pier_width: t(7, 0.06, 0.1),
            pier_projection: t(8, 0.04, 0.09),
            pier_spacing: pane,
            band_projection: 0.03,
            reveal: 0.06,
            stone_tint: None,
        },
        "curtain-mullion" => Tower {
            system,
            family: "curtain-wall",
            wall: "anodized-aluminium",
            spandrel: metal,
            glass,
            trim: metal,
            spandrel_band: t(6, 0.9, 1.4),
            pier_width: t(7, 0.12, 0.3),
            pier_projection: t(8, 0.15, 0.35),
            pier_spacing: pane * if u[9] < 0.5 { 1.0 } else { 2.0 },
            band_projection: 0.06,
            reveal: 0.1,
            stone_tint: None,
        },
        "ribbon-band" => Tower {
            system,
            family: "punched-grid",
            wall: stone,
            spandrel: stone,
            glass: if u[9] < 0.5 { glass } else { "glass-clear" },
            trim: "anodized-aluminium",
            spandrel_band: t(6, 1.35, 1.9),
            pier_width: t(7, 0.08, 0.16),
            pier_projection: t(8, 0.02, 0.06),
            pier_spacing: pane,
            band_projection: t(9, 0.1, 0.2),
            reveal: 0.18,
            stone_tint: Some(tone),
        },
        "precast-fin" => Tower {
            system,
            family: "punched-grid",
            wall: "concrete-precast",
            spandrel: "concrete-precast",
            glass: if known.is_some() { "glass-dark" } else if u[9] < 0.5 { "glass-dark" } else { glass },
            trim: "concrete-precast",
            spandrel_band: t(6, 0.7, 1.05),
            pier_width: t(7, 0.32, 0.55),
            pier_projection: t(8, 0.3, 0.6),
            pier_spacing: t(5, 1.45, 2.1),
            band_projection: 0.06,
            reveal: 0.3,
            stone_tint: Some(known.and_then(|k| k.2).unwrap_or(tone)),
        },
        "granite-bay" => Tower {
            system,
            family: "prewar-masonry",
            wall: "limestone-ashlar",
            spandrel: "limestone-ashlar",
            glass: "glass-dark",
            trim: "limestone-ashlar",
            spandrel_band: 1.05,
            pier_width: 0.34,
            pier_projection: 0.12,
            pier_spacing: 1.6,
            band_projection: 0.05,
            reveal: 0.16,
            stone_tint: known.and_then(|k| k.2),
        },
        "masonry-pier" => Tower {
            system,
            family: "prewar-masonry",
            wall: if u[9] < 0.6 { "limestone-ashlar" } else { "cast-stone" },
            spandrel: "cast-stone",
            glass: masonry_glass,
            trim: "cast-stone-trim",
            spandrel_band: t(6, 1.1, 1.6),
            pier_width: t(7, 0.75, 1.3),
            pier_projection: t(8, 0.08, 0.16) + if detail_on { 0.05 } else { 0.0 },
            pier_spacing: t(5, 2.4, 3.6),
            band_projection: if detail_on { 0.10 } else { 0.06 },
            reveal: if detail_on { 0.34 } else { 0.3 },
            stone_tint: Some(tone),
        },
        // precast-punched
        _ => Tower {
            system,
            family: "punched-grid",
            wall: stone,
            spandrel: stone,
            glass: punched_glass,
            trim: stone,
            spandrel_band: t(6, 1.2, 1.7),
            pier_width: t(7, 0.7, 1.3),
            pier_projection: t(8, 0.12, 0.26) + if detail_on { 0.06 } else { 0.0 },
            pier_spacing: t(5, 2.6, 4.6),
            band_projection: if detail_on { 0.16 } else { 0.12 },
            reveal: if detail_on { 0.32 } else { 0.26 },
            stone_tint: Some(tone),
        },
    };
    if records() {
        // (`--tower-records`) the recorded tower's own colours, else the mix's
        let (wall, glass) = match row {
            Some(r) => (r.wall, r.glass),
            None => mix_of(tw.family, u[1], u[2]),
        };
        (tw.wall, tw.spandrel, tw.trim, tw.glass, tw.stone_tint) = (wall, wall, wall, glass, None);
    }
    Some(tw)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn classified(archetype: &'static str, seed: u32) -> Classified {
        Classified { archetype, seed, ..Default::default() }
    }

    #[test]
    fn neighbours_draw_different_modules() {
        let a = module_for(&classified(crate::classify::EDWARDIAN_FLATS, 11));
        let b = module_for(&classified(crate::classify::EDWARDIAN_FLATS, 12));
        assert!((a.bay - b.bay).abs() > 1e-6 || (a.width - b.width).abs() > 1e-6);
        // Over many seeds the draw spans its range.
        let w: Vec<f64> = (0..400).map(|s| module_for(&classified(crate::classify::VICTORIAN_ROW, s)).width).collect();
        let (lo, hi) = w.iter().fold((f64::MAX, f64::MIN), |a, v| (a.0.min(*v), a.1.max(*v)));
        assert!(lo < 0.82 && hi > 1.14, "{lo} {hi}");
    }

    #[test]
    fn a_spec_varies_its_windows_and_keeps_its_fitted_bays() {
        if !enabled() {
            return;
        }
        let c = classified(crate::classify::VICTORIAN_ROW, 5);
        let mut spec = json!({
            "elevations": {
                "front": { "bayWidth": 3.3, "windowSpec": { "widthRatio": 0.52, "sillHeight": 0.82, "headClear": 0.44, "mullions": 1 },
                           "bays": [{ "width": 2.0, "storeys": { "0": "entrance" } }, { "width": 4.4, "openingWidth": 1.0 }] },
                "default": "blind",
            },
            "archetype": {},
        });
        vary(&c, &mut spec);
        let f = &spec["elevations"]["front"];
        assert_ne!(f["bayWidth"].as_f64(), Some(3.3));
        assert_eq!(f["bays"][0]["width"].as_f64(), Some(2.0));
        assert_eq!(f["bays"][1]["width"].as_f64(), Some(4.4));
        let s = f["windowSpec"]["sillHeight"].as_f64().unwrap();
        assert!((0.6..=1.1).contains(&s), "{s}");
        assert_eq!(spec["elevations"]["default"], json!("blind"));
    }

    #[test]
    fn a_victorian_taller_than_a_house_is_an_apartment_house() {
        if !enabled() {
            return;
        }
        let mut tall = classified(crate::classify::VICTORIAN_ROW, 7);
        tall.height = 24.0;
        reclassify(&mut tall);
        assert_eq!(tall.archetype, crate::classify::BAY_WINDOW_APARTMENT);
        let mut house = classified(crate::classify::VICTORIAN_ROW, 7);
        house.height = 11.0;
        reclassify(&mut house);
        assert_eq!(house.archetype, crate::classify::VICTORIAN_ROW);
        let mut flats = classified(crate::classify::EDWARDIAN_FLATS, 7);
        flats.height = 24.0;
        reclassify(&mut flats);
        assert_eq!(flats.archetype, crate::classify::EDWARDIAN_FLATS);
    }

    #[test]
    fn period_bodies_are_muted_and_trim_is_never_signal_red() {
        if !enabled() {
            return;
        }
        assert_eq!(period_trim("signal-red"), "painted-white");
        assert_eq!(period_trim("cast-stone-trim"), "cast-stone-trim");
        let lin = |c: u32| [(c >> 16) & 255, (c >> 8) & 255, c & 255].map(|v| eo_data::roof_colours::srgb_to_linear(v as f32 / 255.0));
        for c in PERIOD_BODY.iter().map(|e| e.0).chain(POSTCARD_BODIES.iter().copied()) {
            let lab = crate::wall_paint::cielab(lin(c));
            assert!(lab[1].hypot(lab[2]) <= crate::wall_paint::WALL_CHROMA_MAX as f32 + 0.5, "{c:06x} {lab:?}");
        }
        // the Postcard Row's seven houses: seven different bodies.
        let set: std::collections::BTreeSet<u32> = POSTCARD_BODIES.iter().copied().collect();
        assert_eq!(set.len(), POSTCARD_BODIES.len());
    }

    #[test]
    fn towers_draw_several_systems_and_known_towers_their_own() {
        if !enabled() {
            return;
        }
        let mut seen = std::collections::BTreeSet::new();
        for s in 0..200 {
            let fam = if s % 3 == 0 { "punched-grid" } else { "curtain-wall" };
            let t = tower(&classified(crate::classify::DOWNTOWN_TOWER, s), fam).unwrap();
            assert!(t.pier_spacing > t.pier_width, "{t:?}");
            seen.insert(t.system);
        }
        assert!(seen.len() >= 5, "{seen:?}");
        let mut c = classified(crate::classify::DOWNTOWN_TOWER, 3);
        c.record_id = "sf-building-288511106".into();
        assert_eq!(tower(&c, "punched-grid").unwrap().system, "granite-bay");
    }

    #[test]
    fn detail_tower_stone_palette_offers_broad_natural_variety() {
        let distinct: std::collections::BTreeSet<u32> = STONE_TONES_DETAIL.iter().copied().collect();
        assert!(distinct.len() >= 8, "expected >= 8 distinct calibrated downtown stone tones, got {}", distinct.len());
        for &c in &STONE_TONES_DETAIL {
            let max_ch = ((c >> 16) & 0xff).max((c >> 8) & 0xff).max(c & 0xff);
            let min_ch = ((c >> 16) & 0xff).min((c >> 8) & 0xff).min(c & 0xff);
            assert!(max_ch <= 0xdf && min_ch >= 0x48, "stone tone {c:06x} out of calibrated albedo range");
        }
    }
}
