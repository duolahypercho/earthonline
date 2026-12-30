//! the ground of the open spaces at the terrain's vertices: the
//! mapped greens' surface tones and the beach sand, as the JS streamed tiles
//! colour their ground.
//!
//! | Rust | JS |
//! | --- | --- |
//! | `surface_tone` | src/world/green-surface-tone.js `greenSurfaceTone`, `SURVEYED_SURFACE_TONES` |
//! | `GroundCover::tone_at` | src/world/stream/tile-ground-cover.js: greens painted parks first, then larger before smaller (a lawn, court or garden mapped inside a park draws over it), the fallback court / play surface / paved tone, playground beds (`playBedField`), inland water; `DERIVED_TONES` |
//! | `ground_mottle` | src/world/stream/city-tile-derive.js `groundMottle` (48 m value noise, `lattice` hash) mixing a tone pair |
//! | `GroundCover::beach_sand` | src/world/terrain/beach-sand.js `beachSandSampler` (inside a mapped beach, or within 150 m of one and 90 m of the sea), city-tile-derive.js `GROUND_SAND` / `GROUND_SAND_DARK` |
//!
//! The JS rasterises the tones on a 2 m grid per streamed tile; here they are
//! the terrain's 8 m vertex colours (a green narrower than a cell can miss
//! its vertices; the street surfaces draw over most park edges). Paved greens
//! keep the terrain's own colour (the JS draws them as lot ground or as plaza
//! paving, which the plaza port lays).

use crate::plaza::Area;
use crate::shore::BeachFeature;
use anyhow::Result;
use std::collections::HashMap;

pub type Linear = [f64; 3];

fn srgb_to_linear(c: f64) -> f64 {
    if c <= 0.04045 { c / 12.92 } else { ((c + 0.055) / 1.055).powf(2.4) }
}

fn hex(h: &str) -> Linear {
    let n = u32::from_str_radix(h.trim_start_matches('#'), 16).unwrap_or(0);
    [(n >> 16) & 255, (n >> 8) & 255, n & 255].map(|v| srgb_to_linear(v as f64 / 255.0))
}

/// The tone pairs (green-surface-tone.js `SURVEYED_SURFACE_TONES`, tile-ground-cover.js `DERIVED_TONES`).
const LAWN_PAIR: (&str, &str) = ("#56763f", "#66814b");

/// The two surveyed lawn tones blended by ground_mottle.
pub fn lawn_palette() -> [Linear; 2] { [hex(LAWN_PAIR.0), hex(LAWN_PAIR.1)] }

fn pair(name: &str) -> Option<(&'static str, &'static str)> {
    Some(match name {
        "lotAsphalt" => ("#565c64", "#636971"),
        "grass" => LAWN_PAIR,
        "understory" => ("#46553a", "#556043"),
        "sand" => ("#978b72", "#8c8169"),
        "dryGrass" => ("#7a7868", "#878473"),
        "wornDirt" => ("#8f8672", "#9b927d"),
        "urbanLot" => ("#6b6250", "#7c735e"),
        "duneScrub" => ("#5d6649", "#958a70"),
        "bareEarth" => ("#7a7262", "#887f6d"),
        "bareRock" => ("#7b7a73", "#8b8981"),
        "reservoirLid" => ("#86857f", "#93918a"),
        "court" => ("#5f6a62", "#6a7369"),
        "playSurface" => ("#8a8473", "#9c9584"),
        "water" => ("#1f3036", "#2a3d3f"),
        "wildGrass" => ("#5f6a40", "#7a7656"),
        "wildScrub" => ("#4e5639", "#646548"),
        "yardHard" => ("#6a675f", "#78756c"),
        _ => return None,
    })
}

/// the ground beyond the city's rings (the Marin headlands) by its
/// WorldCover class, in tile-ground-cover.js's tones for unmapped open ground
/// (`wildGrass`, `wildScrub`), under trees `understory`, bare `bareEarth`,
/// built `yardHard`; mixed by the ground mottle. Linear.
pub fn far_land_tone(class: u8, x: f64, z: f64) -> Linear {
    let name = match class {
        10 => "understory",
        30 | 40 | 100 => "wildGrass",
        50 => "yardHard",
        60 => "bareEarth",
        _ => "wildScrub",
    };
    let (a, b) = pair(name).unwrap_or(("#4e5639", "#646548"));
    let (a, b) = (hex(a), hex(b));
    let t = ground_mottle(x, z);
    [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t]
}

/// A named tone pair (`pair`) mixed by the ground mottle at (x, z), linear; None for an unknown name.
pub fn named_tone(name: &str, x: f64, z: f64) -> Option<Linear> {
    let (a, b) = pair(name)?;
    let (a, b) = (hex(a), hex(b));
    let t = ground_mottle(x, z);
    Some([a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t])
}

/// `greenSurfaceTone(g)`: the surveyed surface a green's own ground takes, or None.
pub fn surface_tone(g: &Area) -> Option<&'static str> {
    match g.ground.as_str() {
        "sand" | "bunker" => return Some("sand"),
        "bare" => return Some("bareEarth"),
        "rock" => return Some("bareRock"),
        "lid" => return Some("reservoirLid"),
        "vegetated" => {}
        _ => return None,
    }
    Some(match g.kind.as_str() {
        "park" if g.id == "osm-green-w609650218" => "duneScrub",
        "park" => "grass",
        "dog_park" => {
            if g.surface == "grass" {
                "grass"
            } else {
                "dryGrass"
            }
        }
        "vacant_lot" => "dryGrass",
        "playground" | "pitch" => "grass",
        "wood" | "forest" | "scrub" | "heath" | "nature_reserve" | "wetland" => "understory",
        _ => "grass",
    })
}

/// tile-ground-cover.js's tone id of a green: its surface tone, else sand /
/// paved / play surface / court. None for paved (the tile's own ground shows).
fn tone_of(g: &Area) -> Option<&'static str> {
    if let Some(t) = surface_tone(g) {
        return Some(t);
    }
    if g.ground == "sand" {
        Some("sand")
    } else if g.ground == "paved" {
        None
    } else if g.kind == "playground" {
        Some("playSurface")
    } else {
        Some("court")
    }
}

/// tile-ground-cover.js `hash2` / city-tile-derive.js `lattice`: [0, 1].
pub fn hash2(a: i64, b: i64) -> f64 {
    let h = (a as i32).wrapping_mul(374_761_393).wrapping_add((b as i32).wrapping_mul(668_265_263));
    let h = (h ^ ((h as u32 >> 13) as i32)).wrapping_mul(1_274_126_177);
    ((h ^ ((h as u32 >> 16) as i32)) as u32) as f64 / 4_294_967_295.0
}

fn value_noise(x: f64, z: f64, s: f64, off: i64) -> f64 {
    let (gx, gz) = (x / s, z / s);
    let (ix, iz) = (gx.floor(), gz.floor());
    let (fx, fz) = (gx - ix, gz - iz);
    let (ux, uz) = (fx * fx * (3.0 - 2.0 * fx), fz * fz * (3.0 - 2.0 * fz));
    let (ix, iz) = (ix as i64, iz as i64);
    let a = hash2(ix, iz + off);
    let b = hash2(ix + 1, iz + off);
    let c = hash2(ix, iz + off + 1);
    let d = hash2(ix + 1, iz + off + 1);
    (a + (b - a) * ux) * (1.0 - uz) + (c + (d - c) * ux) * uz
}

/// `groundMottle`: smooth value noise in [0, 1] at 48 m.
pub fn ground_mottle(x: f64, z: f64) -> f64 {
    value_noise(x, z, 48.0, 0)
}

/// `playBedField`: the playground's beds about 10 m across.
pub fn play_bed_field(x: f64, z: f64) -> f64 {
    value_noise(x, z, 9.0, 7717)
}

/// One park tree (tile-trees.js `plantTileTrees`'s record without its tint).
#[derive(Clone, Copy, Debug)]
pub struct ParkTree {
    pub x: f64,
    pub y: f64,
    pub z: f64,
    pub scale: f64,
    pub yaw: f64,
    /// The ez-tree species (`park-pine`, `park-oak`, `park-ash`).
    pub species: &'static str,
}

struct TreeRule {
    chance: f64,
    grove: f64,
    scale: [f64; 2],
    species: &'static [&'static str],
}

const BIG: &[&str] = &["park-pine", "park-oak", "park-ash"];
const GARDEN: &[&str] = &["park-ash", "park-oak"];

/// tile-trees.js `RULES` for the mapped classes (the derived yard classes are not ported).
fn tree_rule(class: u8) -> Option<TreeRule> {
    Some(match class {
        1 => TreeRule { chance: 0.86, grove: 0.2, scale: [1.3, 2.2], species: BIG },
        2 => TreeRule { chance: 0.62, grove: 1.0, scale: [1.1, 2.0], species: BIG },
        3 => TreeRule { chance: 0.28, grove: 1.0, scale: [0.8, 1.3], species: BIG },
        4 => TreeRule { chance: 0.3, grove: 0.5, scale: [0.6, 1.1], species: BIG },
        5 => TreeRule { chance: 0.26, grove: 0.4, scale: [0.45, 0.85], species: GARDEN },
        6 => TreeRule { chance: 0.14, grove: 0.8, scale: [0.35, 0.6], species: BIG },
        7 => TreeRule { chance: 0.04, grove: 0.6, scale: [0.5, 0.9], species: GARDEN },
        _ => return None,
    })
}

/// tile-trees.js `hash2(a, b, salt)`.
pub fn tree_hash(a: i64, b: i64, salt: i64) -> f64 {
    let h = (a as i32).wrapping_mul(73_856_093) ^ (b as i32).wrapping_mul(19_349_663) ^ (salt as i32).wrapping_mul(83_492_791);
    let h = (h ^ ((h as u32 >> 13) as i32)).wrapping_mul(1_274_126_177);
    ((h ^ ((h as u32 >> 16) as i32)) as u32) as f64 / 4_294_967_295.0
}

/// tile-trees.js `groveField`: the ~70 m grove field.
pub fn grove_field(x: f64, z: f64) -> f64 {
    let s = 70.0;
    let (gx, gz) = (x / s, z / s);
    let (ixf, izf) = (gx.floor(), gz.floor());
    let (fx, fz) = (gx - ixf, gz - izf);
    let (ux, uz) = (fx * fx * (3.0 - 2.0 * fx), fz * fz * (3.0 - 2.0 * fz));
    let (ix, iz) = (ixf as i64, izf as i64);
    let (a, b) = (tree_hash(ix, iz, 11), tree_hash(ix + 1, iz, 11));
    let (c, d) = (tree_hash(ix, iz + 1, 11), tree_hash(ix + 1, iz + 1, 11));
    let v = (a + (b - a) * ux) * (1.0 - uz) + (c + (d - c) * ux) * uz;
    let t = ((v - 0.4) / 0.25).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// the ground cover the props tiles plant park trees from (set
/// once at load; none with `--no-landmarks2`).
static INSTALLED: std::sync::OnceLock<std::sync::Arc<GroundCover>> = std::sync::OnceLock::new();

pub fn install(c: std::sync::Arc<GroundCover>) {
    let _ = INSTALLED.set(c);
}

pub fn installed() -> Option<&'static std::sync::Arc<GroundCover>> {
    INSTALLED.get()
}

/// city-tile-derive.js `GROUND_SAND` / `GROUND_SAND_DARK` (linear).
pub const GROUND_SAND: Linear = [0.366, 0.337, 0.275];
pub const GROUND_SAND_DARK: Linear = [0.305, 0.275, 0.216];
/// The dry beach sand's broadband albedo (`--no-sand-albedo`: the JS tones
/// above, whose mean luminance is 0.31): Ångström's pyranometer measurement
/// of dry sand, 0.182 (wet: 0.091), as tabulated in J. Lekner and M. C. Dorf,
/// "Why some things are darker when wet", Applied Optics 27, 1278 (1988).
/// The JS pair keeps its hue and mottle and is scaled to this mean luminance.
pub const DRY_SAND_ALBEDO: f64 = 0.182;
/// Wet over dry sand albedo, the same measurement: 0.091 / 0.182.
pub const WET_SAND_RATIO: f64 = 0.5;

/// San Francisco tide station 9414290 (Golden Gate), NOAA CO-OPS datums,
/// epoch 1983-2001 (api.tidesandcurrents.noaa.gov mdapi `datums`, metres on
/// station datum): MHHW 3.602, MHW 3.416, MSL 2.773. Real metres over mean
/// sea level (drawn at the height scale). The beach's strand line lies at the
/// higher high water and the sand stays damp below the high water
/// (eo-render cc0.rs `shore_ground_wgsl`); the shore's stones carry the same
/// stain and wetting (rocks.rs `tide_tone`). The one definition both read.
pub const MHW_OVER_MSL_M: f64 = 3.416 - 2.773;
pub const MHHW_OVER_MSL_M: f64 = 3.602 - 2.773;

/// Sand stops at the beach (`--no-beach-sand-limit`): the steepest ground,
/// rise over run across 12 m of the drawn grid (eo-app ground_tone
/// `slope_at`), that still carries sand. Derived from the 1 m 3DEP DEM
/// through the 8 m elevation grid: the 99th percentile of that slope at the
/// terrain vertices inside the mapped beaches (OSM `natural=beach`), 0.356
/// (eo-app ground_tone `the_sand_limits_match_the_mapped_beaches`
/// re-measures it). The ground plan and the heights are both scaled 1.25, so
/// the slope is the surveyed one. The sand limit (eo-app ground_tone) and the
/// cliff-toe boulders (rocks.rs) both read it.
pub const SAND_SLOPE_MAX: f64 = 0.36;
/// The steepest ground a park tree stands on (rise over run across 12 m):
/// tan 42 degrees, the near tier's coastal-stand limit (`vegetation::plant_coarse`),
/// INFERRED (steeper faces on the bluffs are bare rock or scrub).
pub const TREE_SLOPE_MAX: f64 = 0.90;
/// The berm crest, surveyed metres over the sea: the highest ground the
/// beach sand reaches (eo-app ground_tone `BERM_CREST_SURVEYED_M`, derived
/// there from the mapped beaches; a test in eo-app keeps the two equal).
pub const SAND_BERM_SURVEYED_M: f64 = 12.5;

fn luma(c: Linear) -> f64 {
    0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]
}

/// The factor that takes the JS sand pair to `DRY_SAND_ALBEDO` (the mean of
/// its two tones' luminance, as the mottle mixes them half and half).
pub fn sand_albedo_scale() -> f64 {
    DRY_SAND_ALBEDO / (0.5 * (luma(GROUND_SAND) + luma(GROUND_SAND_DARK)))
}

/// beach-sand.js: how far past a mapped beach the sand runs, and how near the sea it must be.
pub const BEACH_SAND_REACH_M: f64 = 150.0;
pub const BEACH_SAND_SHORE_M: f64 = 90.0;
/// `beach_sand_fit`: ground lies behind a beach when the way to the beach is
/// within 45 degrees of the way to the sea (the cosine).
pub const BEACH_SAND_FIT_COS: f64 = 0.7;
/// `beach_sand_fit`: the step of the shore distance's central difference (the way to the sea).
pub const BEACH_SAND_FIT_STEP_M: f64 = 4.0;
/// `beach_sand_fit`: how much farther off than the sea a beach behind the
/// ground may be, and how far off the line from the beach to the sea ground
/// in front of it may lie (a terrain cell and a half).
pub const BEACH_SAND_FIT_SLACK_M: f64 = 12.0;

struct Green {
    ring: Vec<[f64; 2]>,
    holes: Vec<Vec<[f64; 2]>>,
    min: [f64; 2],
    max: [f64; 2],
    /// Paint order: parks first, then larger boxes before smaller; the last painter wins.
    order: (u8, f64),
    tone: Option<&'static str>,
    beds: bool,
    /// tile-ground-cover.js `treeClassOf` (0 none), for the park trees.
    tree_class: u8,
    /// (`--mown-grass`) OSM `landuse=meadow` or `natural=grassland` (kind "meadow" or
    /// "grassland"): grass left to grow, which `tree_class_of` lumps with `landuse=grass`.
    meadow: bool,
    /// (`--mown-grass`) A mapped manicured lawn (`landuse=grass`), garden bed (`leisure=garden`),
    /// or an irrigated urban park whose interior mapped `landuse=grass` lawns cover at least
    /// `TENDED_PARK_GRASS_SHARE` of its area (e.g. Mission Dolores Park). Never planted as wild
    /// annual oats or coastal scrub even on steep slopes or path/picnic edges.
    tended_lawn: bool,
    /// Helen Diller Playground (`w276125152`): when `dolores_park` draws its crisp curved
    /// surfacing pads and retaining walls, keep the underlying 8 m terrain vertices green lawn
    /// instead of coarse `playSurface` blocks bleeding onto the surrounding turf.
    dolores_playground: bool,
    /// (`--corridor-grass`) Market Street open parcel (`w436484314`): OSM tags it as a paved
    /// park so `tone_of` returns `None`, letting `ground2::yard_tone` checkerboard it between
    /// grey concrete and green yard vertices. Under `--corridor-grass` it takes cohesive
    /// compacted earth/gravel (`wornDirt`) layered with coastal weeds and dry grass mats.
    market_vacant_parcel: bool,
    /// Kept ground the sand round a beach does not cover (`beach_sand_fit`):
    /// a lawn, garden, pitch, playground or other tended green, a paved
    /// green, inland water. Wild cover (scrub, heath, grassland, wetland,
    /// wood: the dunes behind a beach) and an enclosing park are not.
    own_ground: bool,
    /// A vegetated `leisure=park` no larger than [`MOWN_PARK_MAX_M2`].
    small_park: bool,
}

/// Share of a `leisure=park`'s area covered by interior `landuse=grass` polygons above which
/// the enclosing park (its walkway borders and lawn margins) is treated as a tended urban lawn
/// park rather than wild hill grassland (Mission Dolores Park is ~0.53; Bernal, McLaren, Twin
/// Peaks, Corona Heights and Glen Canyon are 0.00).
const TENDED_PARK_GRASS_SHARE: f64 = 0.35;

/// (`--turf-sward`) A `leisure=park` no larger than this (m2) with vegetated ground and none of
/// its points under a wood, scrub or rock is a neighbourhood green kept mown, though no
/// `landuse=grass` is mapped inside it (the Marina Green, 30,700 m2). JUDGED: the wild hill parks
/// that must stay wild (Bernal, Corona Heights, Twin Peaks, Glen Canyon) are all larger.
const MOWN_PARK_MAX_M2: f64 = 40_000.0;

/// OSM way id of Mission Dolores Park in `sf-lots-parks.json.gz` (bounded by 18th, 20th,
/// Church and Dolores Streets; `plaza::load_areas` prefixes `"osm-green-"`).
const DOLORES_PARK_ID: &str = "w23871270";

/// OSM way id of Helen Diller Playground inside Mission Dolores Park (`sf-lots-parks.json.gz`;
/// `plaza::load_areas` prefixes `"osm-green-"`).
const DOLORES_PLAYGROUND_ID: &str = "w276125152";

/// OSM way id of the Market & Fremont open parcel (`sf-lots-parks.json.gz`; `plaza::load_areas`
/// prefixes `"osm-green-"`).
const MARKET_VACANT_PARCEL_ID: &str = "w436484314";

/// (`--corridor-grass`, `--no-corridor-grass`; off by default on `medium`, on in `--play` /
/// `--play-look`) Photorealistic dense hillside grass blades, Market Street open-parcel
/// compacted earth & coastal-weed ground cover, and enriched Filbert Steps / Embarcadero
/// garden understory across the four focus corridors.
pub const CORRIDOR_GRASS_SWITCH: &str = "--corridor-grass";
pub const NO_CORRIDOR_GRASS_SWITCH: &str = "--no-corridor-grass";
pub const CORRIDOR_GRASS_SWITCHES: [&str; 2] = [CORRIDOR_GRASS_SWITCH, NO_CORRIDOR_GRASS_SWITCH];

static CORRIDOR_GRASS: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0); // 0 cli, 1 off, 2 on

std::thread_local! {
    static CORRIDOR_GRASS_TEST: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// Set `--corridor-grass` for this process (off on `medium`, on in `--play-look`).
pub fn set_corridor_grass(on: bool) {
    CORRIDOR_GRASS.store(if on { 2 } else { 1 }, std::sync::atomic::Ordering::Relaxed);
}

/// The last `--corridor-grass` / `--no-corridor-grass` flag in `args`, or `None`.
pub fn corridor_grass_last_given<S: AsRef<str>>(args: &[S]) -> Option<bool> {
    args.iter().rev().find_map(|a| match a.as_ref() {
        CORRIDOR_GRASS_SWITCH => Some(true),
        NO_CORRIDOR_GRASS_SWITCH => Some(false),
        _ => None,
    })
}

/// Apply `--corridor-grass` / `--no-corridor-grass` from CLI args (defaults to `false`).
pub fn set_corridor_grass_from_args<S: AsRef<str>>(args: &[S]) {
    set_corridor_grass(corridor_grass_last_given(args).unwrap_or(false));
}

/// Whether `--corridor-grass` is active (off by default on `medium`, on in `--play-look`).
pub fn corridor_grass() -> bool {
    if let Some(v) = CORRIDOR_GRASS_TEST.with(std::cell::Cell::get) {
        return v;
    }
    match CORRIDOR_GRASS.load(std::sync::atomic::Ordering::Relaxed) {
        1 => false,
        2 => true,
        _ => {
            static LINE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            *LINE.get_or_init(|| {
                let args: Vec<String> = std::env::args().collect();
                corridor_grass_last_given(&args).unwrap_or(false)
            })
        }
    }
}

/// Run `body` with a thread-local `--corridor-grass` override (restored on unwind).
pub fn with_corridor_grass<R>(on: bool, body: impl FnOnce() -> R) -> R {
    struct Guard(Option<bool>);
    impl Drop for Guard {
        fn drop(&mut self) {
            CORRIDOR_GRASS_TEST.with(|c| c.set(self.0));
        }
    }
    let prev = CORRIDOR_GRASS_TEST.with(|c| c.replace(Some(on)));
    let _g = Guard(prev);
    body()
}

/// Convert drawn world `(x, z)` metres back to surveyed 1:1 city metres (`sf-city.json.gz`).
#[inline]
fn surveyed_xz(x: f64, z: f64) -> (f64, f64) {
    let inv = 1.0 / eo_data::groundscale::scale().max(1e-6);
    (x * inv, z * inv)
}

/// Surveyed Russian Hill hillside corridor (Lombard, Hyde, Leavenworth, Vallejo, Filbert):
/// unmapped residential lawn slopes carry 3D `lawn_blades` under `--corridor-grass`.
#[inline]
pub fn in_russian_hill_turf_zone(x: f64, z: f64) -> bool {
    let (rx, rz) = surveyed_xz(x, z);
    (-160.0..=260.0).contains(&rx) && (-2840.0..=-2420.0).contains(&rz)
}

/// Surveyed Telegraph Hill / Filbert Street Steps garden corridor.
#[inline]
pub fn in_filbert_turf_zone(x: f64, z: f64) -> bool {
    let (rx, rz) = surveyed_xz(x, z);
    (1150.0..=1460.0).contains(&rx) && (-2780.0..=-2580.0).contains(&rz)
}

/// Surveyed Lower Market Street & Embarcadero waterfront corridor (zero overlap with
/// Folsom/Castro/Geary standard bench segments).
#[inline]
pub fn in_market_embarcadero_turf_zone(x: f64, z: f64) -> bool {
    let (rx, rz) = surveyed_xz(x, z);
    (1650.0..=2350.0).contains(&rx) && (-2200.0..=-1250.0).contains(&rz)
}

/// Surveyed hillside corridor turf zones (Russian Hill & Telegraph Hill / Filbert Steps):
/// scopes unmapped hillside `lawn_blades` extraction strictly to residential/bluff slopes
/// (excluding flat Downtown Market Street & Embarcadero where real parks are mapped in OSM
/// and unmapped ground includes BART stairwell cutouts and office plaza colonnades).
#[inline]
pub fn in_corridor_turf_zone(x: f64, z: f64) -> bool {
    in_russian_hill_turf_zone(x, z) || in_filbert_turf_zone(x, z)
}

/// Citywide San Francisco residential hillside & park-verge zones eligible for
/// `--corridor-grass` unmapped hillside verge blade extraction (in addition to all
/// OSM-mapped SF parks such as Alamo Square, Golden Gate Park, Dolores Park, Alta Plaza,
/// Lafayette Park, Washington Square, and Huntington Park):
/// - Russian Hill & Telegraph Hill / Filbert Steps (`in_corridor_turf_zone`),
/// - Alamo Square / Western Addition surrounding residential slopes,
/// - Nob Hill & North Beach / Telegraph western slopes,
/// - Pacific Heights / Alta Plaza / Lafayette slopes (strictly north of Geary),
/// - Buena Vista / Corona Heights / Twin Peaks residential verges (strictly west of Castro),
/// - Bernal Heights / Potrero Hill residential slopes (strictly south of Folsom).
/// Keeps Downtown BART/arcades and the Folsom/Castro/Geary bench paths strictly clear.
#[inline]
pub fn in_citywide_hillside_verge_zone(x: f64, z: f64) -> bool {
    if in_corridor_turf_zone(x, z) {
        return true;
    }
    let (rx, rz) = surveyed_xz(x, z);
    // Alamo Square / Painted Ladies hillside verges
    ((-1520.0..=-1140.0).contains(&rx) && (-20.0..=380.0).contains(&rz))
        // Nob Hill slopes (Huntington Park, California/Sacramento/Mason/Taylor hills)
        || ((380.0..=920.0).contains(&rx) && (-1820.0..=-1320.0).contains(&rz))
        // North Beach / western Telegraph Hill residential slopes
        || ((620.0..=1180.0).contains(&rx) && (-2780.0..=-2340.0).contains(&rz))
        // Pacific Heights / Alta Plaza / Lafayette slopes (north of Geary z ~ -1000)
        || ((-1820.0..=-540.0).contains(&rx) && (-2100.0..=-1320.0).contains(&rz))
        // Buena Vista / Corona Heights / Twin Peaks verges (west of Castro x ~ -1381)
        || ((-2780.0..=-1540.0).contains(&rx) && (620.0..=3150.0).contains(&rz))
        // Bernal Heights / Potrero Hill slopes (south of Folsom z ~ -387)
        || ((160.0..=1920.0).contains(&rx) && (1780.0..=4050.0).contains(&rz))
}

/// Union of all four surveyed focus corridors for street tree-well basin enrichment.
#[inline]
pub fn in_corridor_basin_zone(x: f64, z: f64) -> bool {
    in_corridor_turf_zone(x, z) || in_market_embarcadero_turf_zone(x, z)
}

/// Surveyed open/vacant parcels along Lower Market Street where unmapped terrain otherwise
/// dithers between flat pale-grey `CONCRETE` and dark-green `YARD` 8 m vertices:
/// - NW Market / Battery / Bush / 1st St open setback (`mkt_market_fremont_day` right side),
/// - Market & Fremont paved-park open parcel (`w436484314`),
/// - First & Mission bare construction parcel (`w475220207`).
#[inline]
pub fn in_market_vacant_parcel(x: f64, z: f64) -> bool {
    let (rx, rz) = surveyed_xz(x, z);
    ((1732.0..=1828.0).contains(&rx) && (-1530.0..=-1438.0).contains(&rz))
        || ((1938.0..=2008.0).contains(&rx) && (-1540.0..=-1470.0).contains(&rz))
        || ((1782.0..=1890.0).contains(&rx) && (-1384.0..=-1242.0).contains(&rz))
}

/// Surveyed real-life Fillmore–Geary landscaped turf polygons (matched 1:1 to USGS NAIP):
///   1. Webster Tower & Terrace NE corner garden bed (`[112.0, 132.5] × [27.5, 38.8]`, strictly north
///      of the real Safeway / Webster Plaza surface parking lot at `lz >= 41.5`);
///   2. Raymond Kimbell Playground north park lawn (`[-202.0, -157.5] × [27.0, 73.5]`, SW Steiner & Geary).
/// Strictly ZERO grass on Fillmore Bridge, inside Geary trench, or over the SE Steiner & Safeway parking lots!
pub const WEBSTER_COURTYARD_LAWN_BEDS_LOCAL: [&[[f64; 2]]; 2] = [
    // Webster Tower NE corner landscaped garden bed (north of diagonal walkway & parking lot)
    &[[112.0, 27.5], [132.5, 27.5], [132.5, 38.8], [112.0, 38.8]],
    // Raymond Kimbell Playground lush park lawn (SW Steiner & Geary)
    &[[-202.0, 27.0], [-157.5, 27.0], [-157.5, 73.5], [-202.0, 73.5]],
];

/// Convert drawn world `(x, z)` metres into surveyed 1:1 Fillmore–Geary local `(lx, lz)` metres
/// (`+X = East along Geary`, `+Z = South along Fillmore`, origin at Fillmore Bridge center).
#[inline]
fn fillmore_geary_local_xz(x: f64, z: f64) -> (f64, f64) {
    let (rx, rz) = surveyed_xz(x, z);
    let s_end = crate::fillmore_geary_detail::FILLMORE_BRIDGE_S_SURVEYED;
    let n_end = crate::fillmore_geary_detail::FILLMORE_BRIDGE_N_SURVEYED;
    let ox = 0.5 * (s_end[0] + n_end[0]);
    let oz = 0.5 * (s_end[1] + n_end[1]);
    let sx = s_end[0] - n_end[0];
    let sz = s_end[1] - n_end[1];
    let span = sx.hypot(sz).max(1.0);
    let (vx, vz) = (sx / span, sz / span);
    let (ux, uz) = (vz, -vx);
    let (dx, dz) = (rx - ox, rz - oz);
    (dx * ux + dz * uz, dx * vx + dz * vz)
}

/// Whether drawn world `(x, z)` lies inside the landscaped turf lawn beds of the
/// Webster Tower & Terrace SE courtyard (strictly zero grass on Fillmore Bridge or
/// inside the Geary Blvd street/trench).
#[inline]
pub fn in_webster_courtyard_lawn(x: f64, z: f64) -> bool {
    let (lx, lz) = fillmore_geary_local_xz(x, z);
    let in_webster = (111.5..=133.0).contains(&lx) && (27.0..=39.2).contains(&lz);
    let in_kimbell = (-202.5..=-157.0).contains(&lx) && (26.5..=74.0).contains(&lz);
    if !in_webster && !in_kimbell {
        return false;
    }
    WEBSTER_COURTYARD_LAWN_BEDS_LOCAL
        .iter()
        .any(|ring| in_ring(ring, lx, lz))
}

fn green_id_is(id: &str, raw: &str) -> bool {
    id == raw || id.strip_prefix("osm-green-") == Some(raw)
}

/// `Green::own_ground`'s tended green kinds.
const TENDED: &[&str] = &["grass", "garden", "pitch", "playground", "golf_course", "recreation_ground", "village_green", "common", "allotments", "dog_park", "cemetery", "reservoir_covered", "construction", "brownfield"];

fn in_ring(r: &[[f64; 2]], x: f64, z: f64) -> bool {
    crate::waterfront::point_in_ring(r, x, z)
}

/// The distance from (x, z) to a ring's edges and the nearest point on them.
fn ring_nearest(r: &[[f64; 2]], x: f64, z: f64) -> (f64, [f64; 2]) {
    let mut best = (f64::INFINITY, [x, z]);
    for i in 0..r.len() {
        let (a, b) = (r[i], r[(i + 1) % r.len()]);
        let (dx, dz) = (b[0] - a[0], b[1] - a[1]);
        let l2 = dx * dx + dz * dz;
        let t = if l2 > 0.0 { (((x - a[0]) * dx + (z - a[1]) * dz) / l2).clamp(0.0, 1.0) } else { 0.0 };
        let q = [a[0] + dx * t, a[1] + dz * t];
        let d = (x - q[0]).hypot(z - q[1]);
        if d < best.0 {
            best = (d, q);
        }
    }
    best
}

/// The greens, inland water and beaches, indexed on a coarse grid.
pub struct GroundCover {
    greens: Vec<Green>,
    cells: HashMap<(i64, i64), Vec<u32>>,
    beaches: Vec<(Vec<[f64; 2]>, [f64; 2], [f64; 2])>,
    beach_cells: HashMap<(i64, i64), Vec<u32>>,
    /// Index of Mission Dolores Park (`w23871270`), if present in the loaded greens.
    dolores_park: Option<usize>,
}

const CELL: f64 = 64.0;

/// (`--mown-grass`, `--no-mown-grass`; off by default, on in the play look) The
/// city's mapped grass as OSM tags it: `landuse=grass` is mown and tended grass
/// (the lawns of Dolores Park, the Sunset's medians, the verges), planted as a lawn
/// unless the park rules find it wild (too steep to mow, the Presidio's land cover,
/// or cured and bare in the summer aerial image: eo-app props `wild_park`), and its
/// ground keeps its lawn tone on a slope where that image shows it irrigated (eo-app
/// ground_tone.rs); only `landuse=meadow` and `natural=grassland` are grass left to
/// grow. Off, every grass polygon (tree class 7) is planted as wild grassland, shrubs,
/// scrub mounds, meadow and seed stalks, and the frame is as before.
static MOWN_GRASS: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0); // 0 the command line, 1 off, 2 on

/// Set `--mown-grass` for this process (the play look's default), before the world loads.
pub fn set_mown_grass(on: bool) {
    MOWN_GRASS.store(if on { 2 } else { 1 }, std::sync::atomic::Ordering::Relaxed);
}

/// Whether `--mown-grass` is on: as set, else the last of `--mown-grass` and
/// `--no-mown-grass` on the command line (neither: off).
pub fn mown_grass() -> bool {
    match MOWN_GRASS.load(std::sync::atomic::Ordering::Relaxed) {
        1 => false,
        2 => true,
        _ => {
            static LINE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            *LINE.get_or_init(|| std::env::args().rev().find(|a| a == "--mown-grass" || a == "--no-mown-grass").is_some_and(|a| a == "--mown-grass"))
        }
    }
}

/// tile-ground-cover.js `TREE_CLASS` by green kind (`treeClassOf`).
pub fn tree_class_of(kind: &str) -> u8 {
    match kind {
        "wood" | "forest" => 1,
        "park" | "common" | "recreation_ground" | "village_green" | "nature_reserve" | "zoo" => 2,
        "golf_course" => 3,
        "cemetery" => 4,
        "garden" | "allotments" => 5,
        "scrub" | "heath" | "wetland" => 6,
        "grass" | "meadow" | "grassland" => 7,
        _ => 0,
    }
}

impl GroundCover {
    /// A digest of the greens, water and beaches as loaded (64 bits, every
    /// float by its bits; the cell indexes follow from them), for the caches
    /// of what is built from the cover (eo-render's lawn blades).
    pub fn digest(&self) -> u64 {
        use std::hash::{Hash, Hasher};
        let mut h = std::collections::hash_map::DefaultHasher::new();
        let pts = |h: &mut std::collections::hash_map::DefaultHasher, ps: &[[f64; 2]]| {
            ps.len().hash(h);
            for p in ps {
                p.map(f64::to_bits).hash(h);
            }
        };
        let Self { greens, cells: _, beaches, beach_cells: _, dolores_park } = self;
        greens.len().hash(&mut h);
        for g in greens {
            let Green { ring, holes, min, max, order, tone, beds, tree_class, meadow, tended_lawn, dolores_playground, market_vacant_parcel, own_ground, small_park } = g;
            pts(&mut h, ring);
            holes.len().hash(&mut h);
            for r in holes {
                pts(&mut h, r);
            }
            pts(&mut h, &[*min, *max]);
            (order.0, order.1.to_bits(), tone, beds, tree_class, meadow, tended_lawn, dolores_playground, market_vacant_parcel, own_ground, small_park).hash(&mut h);
        }
        beaches.len().hash(&mut h);
        for (ring, a, b) in beaches {
            pts(&mut h, ring);
            pts(&mut h, &[*a, *b]);
        }
        dolores_park.hash(&mut h);
        let fg_on = crate::fillmore_geary_detail::enabled();
        fg_on.hash(&mut h);
        if fg_on {
            for bed in WEBSTER_COURTYARD_LAWN_BEDS_LOCAL {
                pts(&mut h, bed);
            }
        }
        h.finish()
    }

    pub fn load(repo_root: &std::path::Path) -> Result<Self> {
        let (greens, water) = crate::plaza::load_areas(repo_root)?;
        let beaches = crate::shore::load_beaches(repo_root)?;
        Ok(Self::new(&greens, &water, &beaches))
    }

    pub fn new(greens: &[Area], water: &[Area], beaches: &[BeachFeature]) -> Self {
        let bare = ["sand", "duneScrub", "bareEarth", "bareRock", "reservoirLid"];
        let ring_area = |r: &[[f64; 2]]| (0..r.len()).map(|i| r[i][0] * r[(i + 1) % r.len()][1] - r[(i + 1) % r.len()][0] * r[i][1]).sum::<f64>().abs() / 2.0;
        let mut list = Vec::new();
        let mut dolores_park = None;
        let mut grass_info: Vec<([f64; 2], f64)> = Vec::new();
        for g in greens {
            let (mut mn, mut mx) = ([f64::INFINITY; 2], [f64::NEG_INFINITY; 2]);
            for p in &g.polygon {
                for k in 0..2 {
                    mn[k] = mn[k].min(p[k]);
                    mx[k] = mx[k].max(p[k]);
                }
            }
            let tone = tone_of(g);
            let surface = surface_tone(g);
            let tree_class = if surface.is_some_and(|s| !bare.contains(&s)) && g.kind != "pitch" && g.kind != "playground" { tree_class_of(&g.kind) } else { 0 };
            let meadow = matches!(g.kind.as_str(), "meadow" | "grassland");
            let tended_lawn = matches!(g.kind.as_str(), "grass" | "garden");
            let dolores_playground = green_id_is(&g.id, DOLORES_PLAYGROUND_ID) && g.kind == "playground";
            let market_vacant_parcel = green_id_is(&g.id, MARKET_VACANT_PARCEL_ID);
            if g.kind == "grass" && g.polygon.len() >= 3 {
                let n = g.polygon.len() as f64;
                let cx = g.polygon.iter().map(|p| p[0]).sum::<f64>() / n;
                let cz = g.polygon.iter().map(|p| p[1]).sum::<f64>() / n;
                grass_info.push(([cx, cz], ring_area(&g.polygon)));
            }
            if green_id_is(&g.id, DOLORES_PARK_ID) && g.kind == "park" {
                dolores_park = Some(list.len());
            }
            list.push(Green {
                ring: g.polygon.clone(),
                holes: g.holes.clone(),
                min: mn,
                max: mx,
                order: (if g.kind == "park" { 0 } else { 1 }, -((mx[0] - mn[0]) * (mx[1] - mn[1]))),
                tone,
                beds: g.kind == "playground" && tone == Some("playSurface"),
                tree_class,
                meadow,
                tended_lawn,
                dolores_playground,
                market_vacant_parcel,
                own_ground: g.kind != "park" && (tone.is_none() || TENDED.contains(&g.kind.as_str())),
                small_park: g.kind == "park" && g.ground == "vegetated" && ring_area(&g.polygon) <= MOWN_PARK_MAX_M2,
            });
        }
        // An enclosing urban park whose mapped `landuse=grass` lawns cover a large share of
        // its area (e.g. Mission Dolores Park at 53%) keeps its walkway margins and lawn
        // shoulders tended too (wild hill parks like Bernal/McLaren/Twin Peaks have 0%).
        for g in &mut list {
            if g.order.0 != 0 || g.ring.len() < 3 {
                continue;
            }
            let area = ring_area(&g.ring);
            if area <= 0.0 {
                continue;
            }
            let interior_grass: f64 = grass_info
                .iter()
                .filter(|(c, ga)| *ga < area && c[0] >= g.min[0] && c[0] <= g.max[0] && c[1] >= g.min[1] && c[1] <= g.max[1] && in_ring(&g.ring, c[0], c[1]))
                .map(|(_, ga)| *ga)
                .sum();
            if interior_grass / area >= TENDED_PARK_GRASS_SHARE {
                g.tended_lawn = true;
            }
        }
        // Inland standing water, painted after every green (no tree stands in it).
        for w in water.iter().filter(|w| w.kind != "beach") {
            let (mut mn, mut mx) = ([f64::INFINITY; 2], [f64::NEG_INFINITY; 2]);
            for p in &w.polygon {
                for k in 0..2 {
                    mn[k] = mn[k].min(p[k]);
                    mx[k] = mx[k].max(p[k]);
                }
            }
            list.push(Green { ring: w.polygon.clone(), holes: w.holes.clone(), min: mn, max: mx, order: (2, 0.0), tone: Some("water"), beds: false, tree_class: 0, meadow: false, tended_lawn: false, dolores_playground: false, market_vacant_parcel: false, own_ground: true, small_park: false });
        }
        let mut cells: HashMap<(i64, i64), Vec<u32>> = HashMap::new();
        for (i, g) in list.iter().enumerate() {
            for r in (g.min[1] / CELL).floor() as i64..=(g.max[1] / CELL).floor() as i64 {
                for c in (g.min[0] / CELL).floor() as i64..=(g.max[0] / CELL).floor() as i64 {
                    cells.entry((c, r)).or_default().push(i as u32);
                }
            }
        }
        let mut bl = Vec::new();
        let mut beach_cells: HashMap<(i64, i64), Vec<u32>> = HashMap::new();
        for (i, b) in beaches.iter().enumerate() {
            let (mut mn, mut mx) = ([f64::INFINITY; 2], [f64::NEG_INFINITY; 2]);
            for p in &b.polygon {
                for k in 0..2 {
                    mn[k] = mn[k].min(p[k]);
                    mx[k] = mx[k].max(p[k]);
                }
            }
            let pad = BEACH_SAND_REACH_M;
            for r in ((mn[1] - pad) / CELL).floor() as i64..=((mx[1] + pad) / CELL).floor() as i64 {
                for c in ((mn[0] - pad) / CELL).floor() as i64..=((mx[0] + pad) / CELL).floor() as i64 {
                    beach_cells.entry((c, r)).or_default().push(i as u32);
                }
            }
            bl.push((b.polygon.clone(), mn, mx));
        }
        Self { greens: list, cells, beaches: bl, beach_cells, dolores_park }
    }

    /// The green (or inland water) painted last at (x, z), by the JS order.
    fn top(&self, x: f64, z: f64) -> Option<&Green> {
        let list = self.cells.get(&((x / CELL).floor() as i64, (z / CELL).floor() as i64))?;
        let mut best: Option<&Green> = None;
        for &i in list {
            let g = &self.greens[i as usize];
            if x < g.min[0] || x > g.max[0] || z < g.min[1] || z > g.max[1] {
                continue;
            }
            if best.is_some_and(|b| (g.order.0, g.order.1) <= (b.order.0, b.order.1)) {
                continue;
            }
            if in_ring(&g.ring, x, z) && !g.holes.iter().any(|h| h.len() >= 3 && in_ring(h, x, z)) {
                best = Some(g);
            }
        }
        best
    }

    fn tone_name_for(&self, x: f64, z: f64, dolores_park_on: bool) -> Option<&'static str> {
        self.tone_name_for_with(x, z, dolores_park_on, corridor_grass())
    }

    fn tone_name_for_with(&self, x: f64, z: f64, dolores_park_on: bool, corridor_grass_on: bool) -> Option<&'static str> {
        if let Some(g) = self.top(x, z) {
            if dolores_park_on && g.dolores_playground {
                Some("grass")
            } else if corridor_grass_on && g.market_vacant_parcel {
                Some("urbanLot")
            } else if g.beds && play_bed_field(x, z) < 0.5 {
                Some("grass")
            } else {
                g.tone
            }
        } else if corridor_grass_on && in_market_vacant_parcel(x, z) {
            Some("urbanLot")
        } else if crate::fillmore_geary_detail::enabled() && in_webster_courtyard_lawn(x, z) {
            Some("grass")
        } else {
            None
        }
    }

    /// The ground tone at (x, z), linear, or None (no green, or a paved one).
    pub fn tone_at(&self, x: f64, z: f64) -> Option<Linear> {
        let name = self.tone_name_for(x, z, crate::dolores_park::enabled())?;
        let (a, b) = pair(name)?;
        let (a, b) = (hex(a), hex(b));
        let t = ground_mottle(x, z);
        Some([a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t])
    }

    /// the tone name `tone_at` draws at (x, z) (`grass`, `understory`, `court`, ...), or None.
    pub fn tone_name_at(&self, x: f64, z: f64) -> Option<&'static str> {
        self.tone_name_for(x, z, crate::dolores_park::enabled())
    }

    /// The park-tree class at (x, z) (`treeClassOf` of the green painted there; 0 none).
    pub fn tree_class_at(&self, x: f64, z: f64) -> u8 {
        self.top(x, z).map(|g| g.tree_class).unwrap_or(0)
    }

    /// (`--mown-grass`) Whether the green painted at (x, z) is mapped as grass left to grow
    /// (OSM `landuse=meadow`, `natural=grassland`), not as mown grass (`landuse=grass`).
    pub fn meadow_at(&self, x: f64, z: f64) -> bool {
        self.top(x, z).is_some_and(|g| g.meadow)
    }

    /// (`--mown-grass`) Whether (x, z) lies on a mapped manicured lawn (`landuse=grass`),
    /// garden bed (`leisure=garden`), or an irrigated lawn-dominated urban park (such as
    /// Mission Dolores Park). Never carries wild annual oats or coyote-brush scrub.
    pub fn tended_lawn_at(&self, x: f64, z: f64) -> bool {
        let dp = crate::dolores_park::enabled();
        if self.top(x, z).is_some_and(|g| (g.tended_lawn || (dp && g.dolores_playground)) && !g.meadow) {
            return true;
        }
        crate::fillmore_geary_detail::enabled() && in_webster_courtyard_lawn(x, z)
    }

    /// (`--turf-sward`) Whether the mown sward grows at (x, z): a tended lawn
    /// ([`Self::tended_lawn_at`]) or, once the park build installed it (unless
    /// `--no-sward-park-map`), Golden Gate Park's surveyed open lawn
    /// (`park_verge_life::SwardMap`, the test the park's lawn mats were placed with).
    pub fn sward_lawn_at(&self, x: f64, z: f64) -> bool {
        self.sward_lawn_at_with(crate::park_verge_life::sward_map(), x, z)
    }

    /// [`Self::sward_lawn_at`] with the park's map `park`.
    pub fn sward_lawn_at_with(&self, park: Option<&crate::park_verge_life::SwardMap>, x: f64, z: f64) -> bool {
        self.tended_lawn_at(x, z) || park.is_some_and(|m| m.at(x, z))
    }

    /// (`--turf-sward`) The open grass of a small neighbourhood park ([`MOWN_PARK_MAX_M2`]):
    /// the topmost green here is the park itself, drawn grass.
    pub fn small_park_lawn_at(&self, x: f64, z: f64) -> bool {
        self.tone_name_at(x, z) == Some("grass") && self.top(x, z).is_some_and(|g| g.small_park && !g.meadow)
    }

    /// Whether (x, z) lies inside Mission Dolores Park (`w23871270`).
    pub fn in_dolores_park(&self, x: f64, z: f64) -> bool {
        self.dolores_park.is_some_and(|i| self.in_green(i, x, z))
    }

    /// `beachSandSampler`: inside a mapped beach, or within `BEACH_SAND_REACH_M`
    /// of one and `BEACH_SAND_SHORE_M` of the sea (`shore_m`: distance to the shoreline).
    pub fn beach_sand(&self, x: f64, z: f64, shore_m: f64) -> bool {
        let Some(list) = self.beach_cells.get(&((x / CELL).floor() as i64, (z / CELL).floor() as i64)) else { return false };
        let near_sea = shore_m <= BEACH_SAND_SHORE_M;
        for &i in list {
            let (ring, mn, mx) = &self.beaches[i as usize];
            if x >= mn[0] && x <= mx[0] && z >= mn[1] && z <= mx[1] && in_ring(ring, x, z) {
                return true;
            }
            if near_sea && x >= mn[0] - BEACH_SAND_REACH_M && x <= mx[0] + BEACH_SAND_REACH_M && z >= mn[1] - BEACH_SAND_REACH_M && z <= mx[1] + BEACH_SAND_REACH_M && crate::waterfront::ring_distance(ring, x, z) <= BEACH_SAND_REACH_M {
                return true;
            }
        }
        false
    }

    /// `beach_sand` fitted to a city shore (on unless `--no-ground-beach-fit`).
    /// Inside a mapped beach it is the same. In the reach band round it, sand
    /// only where the beach is this ground's shore and no kept ground is
    /// mapped there (`Green::own_ground`: a lawn, garden, pitch, paved green
    /// or inland water; not an enclosing park, nor the dunes' wild cover). The beach is the
    /// shore when the point lies behind it (the beach no more than
    /// `BEACH_SAND_FIT_SLACK_M` farther off than the sea, or the way to the
    /// beach within 45 degrees of the way to the sea) or in front of it (between the
    /// beach and the sea: the unmapped foreshore, where the beach's nearest
    /// point is as far from the sea as the point and the beach together).
    /// Beside a beach, by a seawall, a quay or a pier's root, it is neither.
    /// `shore(x, z)`: distance to the shoreline.
    pub fn beach_sand_fit(&self, x: f64, z: f64, shore: &dyn Fn(f64, f64) -> f64) -> bool {
        let Some(list) = self.beach_cells.get(&((x / CELL).floor() as i64, (z / CELL).floor() as i64)) else { return false };
        if list.iter().any(|&i| {
            let (ring, mn, mx) = &self.beaches[i as usize];
            x >= mn[0] && x <= mx[0] && z >= mn[1] && z <= mx[1] && in_ring(ring, x, z)
        }) {
            return true;
        }
        let s = shore(x, z);
        if s > BEACH_SAND_SHORE_M {
            return false;
        }
        for &i in list {
            let (ring, mn, mx) = &self.beaches[i as usize];
            if x < mn[0] - BEACH_SAND_REACH_M || x > mx[0] + BEACH_SAND_REACH_M || z < mn[1] - BEACH_SAND_REACH_M || z > mx[1] + BEACH_SAND_REACH_M {
                continue;
            }
            let (d, q) = ring_nearest(ring, x, z);
            if d > BEACH_SAND_REACH_M {
                continue;
            }
            // behind the beach: the beach no farther off than the sea, or the
            // way to it the way to the sea (down the shore distance), where it
            // lies just past the shoreline.
            let behind = d <= s + BEACH_SAND_FIT_SLACK_M || {
                let h = BEACH_SAND_FIT_STEP_M;
                let (gx, gz) = (shore(x + h, z) - shore(x - h, z), shore(x, z + h) - shore(x, z - h));
                let gl = gx.hypot(gz);
                gl < 1e-9 || -(gx * (q[0] - x) + gz * (q[1] - z)) / (gl * d) >= BEACH_SAND_FIT_COS
            };
            // in front of it: on the line from the beach to the sea (the foreshore).
            if !behind && s + d > shore(q[0], q[1]) + BEACH_SAND_FIT_SLACK_M {
                continue;
            }
            return !self.mapped_ground(x, z);
        }
        false
    }

    /// Whether (x, z) is mapped as kept ground (`Green::own_ground`: a lawn,
    /// garden, pitch, playground, paved green or inland water painted there).
    fn mapped_ground(&self, x: f64, z: f64) -> bool {
        self.top(x, z).is_some_and(|g| g.own_ground)
    }

    /// Whether (x, z) lies inside a mapped beach's ring (OSM `natural=beach`),
    /// not merely within `BEACH_SAND_REACH_M` of one.
    pub fn in_mapped_beach(&self, x: f64, z: f64) -> bool {
        let Some(list) = self.beach_cells.get(&((x / CELL).floor() as i64, (z / CELL).floor() as i64)) else { return false };
        list.iter().any(|&i| {
            let (ring, mn, mx) = &self.beaches[i as usize];
            x >= mn[0] && x <= mx[0] && z >= mn[1] && z <= mx[1] && in_ring(ring, x, z)
        })
    }

    /// Whether (x, z) lies within `BEACH_SAND_REACH_M` of a mapped beach (at
    /// any distance from the sea): the cliffs and bluffs over the beaches.
    pub fn near_mapped_beach(&self, x: f64, z: f64) -> bool {
        let Some(list) = self.beach_cells.get(&((x / CELL).floor() as i64, (z / CELL).floor() as i64)) else { return false };
        list.iter().any(|&i| {
            let (ring, mn, mx) = &self.beaches[i as usize];
            let r = BEACH_SAND_REACH_M;
            x >= mn[0] - r && x <= mx[0] + r && z >= mn[1] - r && z <= mx[1] + r && (in_ring(ring, x, z) || crate::waterfront::ring_distance(ring, x, z) <= r)
        })
    }

    /// Whether a tree may stand at (x, z) on the drawn ground `y_at`: not
    /// inside a mapped beach, not on the cliff over one (the sand limit's
    /// band: steeper than `SAND_SLOPE_MAX` across 12 m within
    /// `BEACH_SAND_REACH_M` of a mapped beach, eo-app ground_tone), not on a
    /// face steeper than [`TREE_SLOPE_MAX`] anywhere, and not on the sand the
    /// ground tone draws past a mapped beach's ring ([`GroundCover::beach_sand`]
    /// by the shore distance `vegetation::shore_distance`, no steeper than
    /// `SAND_SLOPE_MAX` and no higher than the berm crest: ground_tone's
    /// `sand_holds` without its seaward walk).
    pub fn tree_ground_ok(&self, x: f64, z: f64, y_at: &dyn Fn(f64, f64) -> f64) -> bool {
        if self.in_mapped_beach(x, z) {
            return false;
        }
        let slope = (y_at(x + 6.0, z) - y_at(x - 6.0, z)).hypot(y_at(x, z + 6.0) - y_at(x, z - 6.0)) / 12.0;
        if !slope.is_finite() {
            return true;
        }
        if slope > TREE_SLOPE_MAX || (slope > SAND_SLOPE_MAX && self.near_mapped_beach(x, z)) {
            return false;
        }
        !crate::vegetation::shore_distance(x, z).is_some_and(|s| self.on_beach_sand(x, z, s, y_at(x, z)))
    }

    /// Whether the ground tone draws beach sand at (x, z) on ground no steeper
    /// than `SAND_SLOPE_MAX` (the caller's test): [`GroundCover::beach_sand`]
    /// at the shore distance `shore_m`, and the ground `y` (drawn) no higher
    /// over the sea than the berm crest ([`SAND_BERM_SURVEYED_M`] at the height scale).
    pub fn on_beach_sand(&self, x: f64, z: f64, shore_m: f64, y: f64) -> bool {
        (y - eo_water::SEA_LEVEL_Y) / eo_data::groundscale::height_scale().max(1e-6) <= SAND_BERM_SURVEYED_M && self.beach_sand(x, z, shore_m)
    }

    /// The largest park green (OSM `leisure=park`) whose ring holds (px, pz):
    /// its index for [`GroundCover::in_green`].
    pub fn largest_park_holding(&self, px: f64, pz: f64) -> Option<usize> {
        let area = |r: &[[f64; 2]]| (0..r.len()).map(|i| r[i][0] * r[(i + 1) % r.len()][1] - r[(i + 1) % r.len()][0] * r[i][1]).sum::<f64>().abs() / 2.0;
        self.greens.iter().enumerate().filter(|(_, g)| g.order.0 == 0 && g.ring.len() >= 3 && in_ring(&g.ring, px, pz)).max_by(|a, b| area(&a.1.ring).total_cmp(&area(&b.1.ring))).map(|(i, _)| i)
    }

    /// Whether (x, z) lies in green `i`'s ring (its holes left out).
    pub fn in_green(&self, i: usize, x: f64, z: f64) -> bool {
        self.greens.get(i).is_some_and(|g| x >= g.min[0] && x <= g.max[0] && z >= g.min[1] && z <= g.max[1] && in_ring(&g.ring, x, z) && !g.holes.iter().any(|h| h.len() >= 3 && in_ring(h, x, z)))
    }

    /// tile-trees.js `plantTileTrees` over [x0, x1) x [z0, z1) (near tier): the
    /// world-anchored 14 m lattice jittered by `hash2`, a tree where the green
    /// painted there has a tree class, its rule's chance (times the grove
    /// field) passes and nothing within one 2 m cell (`blocked`: a footprint,
    /// a drawn street surface, water) is in the way; at most `maxNear`, thinned
    /// by hash. `y_at` is the drawn ground.
    pub fn park_trees(&self, x0: f64, z0: f64, x1: f64, z1: f64, y_at: &dyn Fn(f64, f64) -> f64, blocked: &dyn Fn(f64, f64) -> bool) -> Vec<ParkTree> {
        const S: f64 = 14.0;
        const CELL_M: f64 = 2.0;
        const MAX_NEAR: usize = 150;
        const ROOT_SINK_M: f64 = 0.08;
        let skip_dolores = crate::vegetation::dolores_foliage();
        let mut out: Vec<(ParkTree, f64)> = Vec::new();
        for iz in (z0 / S).floor() as i64 - 1..=(z1 / S).ceil() as i64 {
            for ix in (x0 / S).floor() as i64 - 1..=(x1 / S).ceil() as i64 {
                let x = (ix as f64 + 0.15 + tree_hash(ix, iz, 1) * 0.7) * S;
                let z = (iz as f64 + 0.15 + tree_hash(ix, iz, 2) * 0.7) * S;
                if x < x0 || x >= x1 || z < z0 || z >= z1 {
                    continue;
                }
                if skip_dolores && self.in_dolores_park(x, z) {
                    continue;
                }
                let Some(rule) = tree_rule(self.tree_class_at(x, z)) else { continue };
                let mut clear = true;
                'k: for dz in [-1.0, 0.0, 1.0] {
                    for dx in [-1.0, 0.0, 1.0] {
                        if blocked(x + dx * CELL_M, z + dz * CELL_M) {
                            clear = false;
                            break 'k;
                        }
                    }
                }
                if !clear {
                    continue;
                }
                let roll = tree_hash(ix, iz, 3);
                let grove = if rule.grove > 0.0 { (1.0 - rule.grove) + rule.grove * grove_field(x, z) } else { 1.0 };
                if roll >= rule.chance * grove {
                    continue;
                }
                let y = y_at(x, z);
                if !y.is_finite() {
                    continue;
                }
                // round 3 (`--no-cliff-rock-cover`): no park tree on a mapped beach, on the
                // cliff over one or on a face too steep for a tree (both tiers read this lattice).
                if crate::vegetation::gg3().cliff_rock_cover && !self.tree_ground_ok(x, z, y_at) {
                    continue;
                }
                let n = rule.species.len();
                let pick = ((tree_hash(ix, iz, 4) * n as f64).floor() as usize) % n;
                let scale = rule.scale[0] + tree_hash(ix, iz, 5) * (rule.scale[1] - rule.scale[0]);
                out.push((ParkTree { x, y: y - ROOT_SINK_M, z, scale, yaw: tree_hash(ix, iz, 6) * std::f64::consts::TAU, species: rule.species[pick] }, tree_hash(ix, iz, 8)));
            }
        }
        if out.len() > MAX_NEAR {
            out.sort_by(|a, b| a.1.total_cmp(&b.1));
            out.truncate(MAX_NEAR);
        }
        out.into_iter().map(|(t, _)| t).collect()
    }

    /// The beach sand's colour at (x, z): `GROUND_SAND` to `GROUND_SAND_DARK`
    /// by the mottle, scaled to the measured dry-sand albedo (`sand_albedo_scale`)
    /// unless `--no-sand-albedo`.
    pub fn sand_at(&self, x: f64, z: f64) -> Linear {
        sand_tone(x, z, crate::features::shore_ground("sand-albedo"))
    }
}

/// `GroundCover::sand_at` with the albedo switch given.
pub fn sand_tone(x: f64, z: f64, measured: bool) -> Linear {
    let t = ground_mottle(x, z);
    let k = if measured { sand_albedo_scale() } else { 1.0 };
    [0, 1, 2].map(|i| (GROUND_SAND[i] + (GROUND_SAND_DARK[i] - GROUND_SAND[i]) * t) * k)
}

#[cfg(test)]
mod sand_tests {
    use super::*;

    #[test]
    fn the_sand_has_the_measured_albedo() {
        // mean over the mottle: the measured dry albedo; the JS tones without the switch
        let mean = |on: bool| (0..400).map(|i| luma(sand_tone(i as f64 * 7.3, i as f64 * 3.1, on))).sum::<f64>() / 400.0;
        assert!((mean(true) - DRY_SAND_ALBEDO).abs() < 0.015, "{}", mean(true));
        assert!((mean(false) - 0.31).abs() < 0.02, "{}", mean(false));
        assert_eq!(sand_tone(5.0, 9.0, false)[0], GROUND_SAND[0] + (GROUND_SAND_DARK[0] - GROUND_SAND[0]) * ground_mottle(5.0, 9.0));
        // the hue is the JS pair's
        let (a, b) = (sand_tone(5.0, 9.0, true), sand_tone(5.0, 9.0, false));
        assert!((a[0] / a[2] - b[0] / b[2]).abs() < 1e-9);
    }
}

#[cfg(test)]
mod mown_grass_tests {
    use super::*;

    fn area(id: &str, kind: &str, x0: f64, x1: f64) -> Area {
        Area { id: id.into(), kind: kind.into(), ground: "vegetated".into(), surface: String::new(), polygon: vec![[x0, 0.0], [x1, 0.0], [x1, 10.0], [x0, 10.0]], holes: vec![] }
    }

    #[test]
    fn only_a_meadow_or_grassland_is_grass_left_to_grow() {
        // (`--mown-grass`) OSM landuse=grass, landuse=meadow and natural=grassland share the tone
        // "grass" and tree class 7; only the last two are meadow
        let park = Area { polygon: vec![[-5.0, -5.0], [60.0, -5.0], [60.0, 15.0], [-5.0, 15.0]], ..area("p", "park", 0.0, 0.0) };
        let c = GroundCover::new(&[park, area("g", "grass", 0.0, 10.0), area("m", "meadow", 20.0, 30.0), area("w", "grassland", 40.0, 50.0)], &[], &[]);
        for (x, kind, meadow) in [(5.0, "grass", false), (25.0, "meadow", true), (45.0, "grassland", true), (35.0, "park", false)] {
            assert_eq!(c.tone_name_at(x, 5.0), Some("grass"), "{kind}: the tone");
            assert_eq!(c.tree_class_at(x, 5.0), if kind == "park" { 2 } else { 7 }, "{kind}: the tree class");
            assert_eq!(c.meadow_at(x, 5.0), meadow, "{kind}");
        }
        assert!(!c.meadow_at(100.0, 5.0), "no green: not a meadow");
    }

    #[test]
    fn the_switch_is_set_or_read_from_the_line() {
        set_mown_grass(true);
        assert!(mown_grass());
        set_mown_grass(false);
        assert!(!mown_grass());
    }

    #[test]
    fn lawn_dominated_urban_parks_keep_walkway_margins_tended() {
        // An urban park with >= 35% interior mapped `landuse=grass` (like Mission Dolores Park,
        // whose `plaza::load_areas` id carries the `"osm-green-"` prefix) keeps its margins tended;
        // a wild hill park with no mapped `landuse=grass` does not.
        let urban_park = Area { polygon: vec![[0.0, 0.0], [100.0, 0.0], [100.0, 100.0], [0.0, 100.0]], ..area("osm-green-w23871270", "park", 0.0, 0.0) };
        let lawn = Area { polygon: vec![[10.0, 10.0], [80.0, 10.0], [80.0, 80.0], [10.0, 80.0]], ..area("osm-green-l1", "grass", 0.0, 0.0) };
        let wild_park = Area { polygon: vec![[200.0, 0.0], [300.0, 0.0], [300.0, 100.0], [200.0, 100.0]], ..area("osm-green-w_hill", "park", 0.0, 0.0) };
        let c = GroundCover::new(&[urban_park, lawn, wild_park], &[], &[]);
        assert!(c.tended_lawn_at(40.0, 40.0), "mapped landuse=grass");
        assert!(c.tended_lawn_at(5.0, 5.0), "tended urban park margin");
        assert!(c.in_dolores_park(5.0, 5.0));
        assert!(!c.tended_lawn_at(250.0, 50.0), "wild hill park stays wild");
        assert!(!c.in_dolores_park(250.0, 50.0));
        // Helen Diller Playground keeps green terrain vertices while dolores_park is active,
        // and restores its legacy mixed playSurface tone when disabled.
        let pg = Area { id: "osm-green-w276125152".into(), kind: "playground".into(), ground: "mixed".into(), surface: String::new(), polygon: vec![[20.0, 20.0], [60.0, 20.0], [60.0, 60.0], [20.0, 60.0]], holes: vec![] };
        let c2 = GroundCover::new(&[pg], &[], &[]);
        let mut saw_play_surface_off = false;
        for iy in 22..58 {
            for ix in 22..58 {
                assert_eq!(c2.tone_name_for(ix as f64, iy as f64, true), Some("grass"));
                if c2.tone_name_for(ix as f64, iy as f64, false) == Some("playSurface") {
                    saw_play_surface_off = true;
                }
            }
        }
        assert!(saw_play_surface_off, "disabling dolores_park restores playSurface beds");
    }

    #[test]
    fn the_sward_grows_on_the_tended_lawns_and_the_parks_open_lawn_map() {
        // (`--turf-sward`) a wild park (no mapped grass) has no tended lawn; its open-lawn map
        // adds its cells and nothing else; with no map the sward is the tended lawns only
        let park = Area { polygon: vec![[0.0, 0.0], [100.0, 0.0], [100.0, 100.0], [0.0, 100.0]], ..area("osm-green-w158602261", "park", 0.0, 0.0) };
        let lawn = Area { polygon: vec![[200.0, 0.0], [240.0, 0.0], [240.0, 40.0], [200.0, 40.0]], ..area("osm-green-g", "grass", 0.0, 0.0) };
        let c = GroundCover::new(&[park, lawn], &[], &[]);
        let mut margins = crate::park_margins::Margins::new(crate::plaza::Bounds { min_x: 0.0, max_x: 100.0, min_z: 0.0, max_z: 100.0 });
        // clear of trails and banks everywhere (red 255, green 255, alpha 255)
        margins.rgba.fill(255);
        let open = crate::park_ground_cover::GroundSample { canopy: 0.1, green: Some(0.6) };
        let map = crate::park_verge_life::SwardMap::build(&margins, &|x, _| (x < 50.0).then_some(open), &|_, _| false, &|_, _| true);
        for (x, z, want) in [(20.0, 50.0, true), (80.0, 50.0, false), (220.0, 20.0, true), (300.0, 20.0, false)] {
            assert_eq!(c.sward_lawn_at_with(Some(&map), x, z), want, "({x}, {z}) with the map");
        }
        assert!(!c.sward_lawn_at_with(None, 20.0, 50.0), "no map: the park's lawn is not the sward's");
        assert!(c.sward_lawn_at_with(None, 220.0, 20.0), "no map: the tended lawn still is");
    }

    #[test]
    fn a_small_vegetated_park_has_a_mown_lawn_and_a_large_one_does_not() {
        let park = |id: &str, x: f64, side: f64| Area { polygon: vec![[x, 0.0], [x + side, 0.0], [x + side, side], [x, side]], ..area(id, "park", 0.0, 0.0) };
        let c = GroundCover::new(&[park("osm-green-small", 0.0, 170.0), park("osm-green-large", 1000.0, 300.0)], &[], &[]);
        assert!(c.small_park_lawn_at(80.0, 80.0));
        assert!(!c.small_park_lawn_at(1100.0, 100.0), "a hill park stays as it was");
    }

    #[test]
    fn corridor_grass_switch_and_zones_respect_kill_switch_and_bench_clearance() {
        assert!(!corridor_grass(), "corridor_grass defaults off on medium");
        assert_eq!(corridor_grass_last_given::<&str>(&[]), None);
        assert_eq!(corridor_grass_last_given(&["--corridor-grass", "--no-corridor-grass"]), Some(false));
        assert_eq!(corridor_grass_last_given(&["--no-corridor-grass", "--corridor-grass"]), Some(true));
        with_corridor_grass(true, || assert!(corridor_grass()));
        assert!(!corridor_grass(), "thread-local override restores on drop");

        let s = eo_data::groundscale::scale();
        // Surveyed corridor points land inside their zones
        assert!(in_russian_hill_turf_zone(92.0 * s, -2684.0 * s), "Russian Hill Lombard slope");
        assert!(in_corridor_turf_zone(92.0 * s, -2684.0 * s));
        assert!(in_filbert_turf_zone(1355.0 * s, -2662.0 * s), "Filbert Steps mid-climb");
        assert!(in_corridor_turf_zone(1355.0 * s, -2662.0 * s));
        // Downtown Market / Embarcadero stay in basin zone only, NOT unmapped hillside turf
        // (protecting BART stairwell pits and slate colonnade arcades from unmapped turf bleed).
        assert!(in_market_embarcadero_turf_zone(1775.0 * s, -1476.0 * s), "Market & 1st/Battery");
        assert!(in_corridor_basin_zone(1775.0 * s, -1476.0 * s));
        assert!(!in_corridor_turf_zone(2058.6 * s, -1737.8 * s), "Embarcadero BART stays clear of unmapped turf");
        assert!(!in_corridor_turf_zone(2134.5 * s, -1852.1 * s), "Market arcade stays clear of unmapped turf");
        assert!(in_market_embarcadero_turf_zone(2060.0 * s, -1980.0 * s), "Embarcadero Sue Bierman Park");
        assert!(in_market_vacant_parcel(1775.0 * s, -1476.0 * s), "Market NW open parcel");
        assert!(in_market_vacant_parcel(1970.0 * s, -1505.0 * s), "Market & Fremont w436484314");

        // Standard bench paths (Folsom & 4th, Castro & 19th) stay outside corridor zones
        assert!(!in_corridor_turf_zone(1539.0 * s, -366.0 * s), "Folsom spawn stays clear");
        assert!(!in_corridor_basin_zone(1539.0 * s, -366.0 * s), "Folsom spawn stays clear of basin zone");
        assert!(!in_corridor_turf_zone(-1348.0 * s, 2246.0 * s), "Castro kit_street stays clear");

        // Market Street open parcels take cohesive darker urbanLot loam when ON, and None when OFF,
        // while mapped grass polygons inside the box keep their mapped "grass" tone.
        let grass_inside = Area {
            id: "osm-green-r8592891-1".into(),
            kind: "grass".into(),
            ground: "vegetated".into(),
            surface: String::new(),
            polygon: vec![[1750.0 * s, -1452.0 * s], [1758.0 * s, -1452.0 * s], [1758.0 * s, -1442.0 * s], [1750.0 * s, -1442.0 * s]],
            holes: vec![],
        };
        let paved_parcel = Area {
            id: "osm-green-w436484314".into(),
            kind: "park".into(),
            ground: "paved".into(),
            surface: String::new(),
            polygon: vec![[1941.0 * s, -1537.0 * s], [2004.0 * s, -1537.0 * s], [2004.0 * s, -1474.0 * s], [1941.0 * s, -1474.0 * s]],
            holes: vec![],
        };
        let c = GroundCover::new(&[grass_inside, paved_parcel], &[], &[]);
        assert_eq!(c.tone_name_for_with(1775.0 * s, -1476.0 * s, false, false), None);
        assert_eq!(c.tone_name_for_with(1775.0 * s, -1476.0 * s, false, true), Some("urbanLot"));
        assert_eq!(c.tone_name_for_with(1754.0 * s, -1447.0 * s, false, true), Some("grass"), "mapped grass preserved");
        assert_eq!(c.tone_name_for_with(1970.0 * s, -1505.0 * s, false, false), None);
        assert_eq!(c.tone_name_for_with(1970.0 * s, -1505.0 * s, false, true), Some("urbanLot"));

        // Citywide SF neighborhood hillside verge coverage: Alamo Square, Nob Hill, Pacific Heights,
        // Twin Peaks, Bernal/Potrero, Russian Hill & Filbert activate while Downtown/bench paths stay clear.
        assert!(in_citywide_hillside_verge_zone(-1337.0 * s, 188.0 * s), "Alamo Square slopes");
        assert!(in_citywide_hillside_verge_zone(642.0 * s, -1548.0 * s), "Nob Hill slopes");
        assert!(in_citywide_hillside_verge_zone(-1390.0 * s, -1824.0 * s), "Pacific Heights slopes");
        assert!(in_citywide_hillside_verge_zone(-2490.0 * s, 2919.0 * s), "Twin Peaks slopes");
        assert!(in_citywide_hillside_verge_zone(405.0 * s, 3837.0 * s), "Bernal Heights slopes");
        assert!(in_citywide_hillside_verge_zone(92.0 * s, -2684.0 * s), "Russian Hill preserved");
        assert!(!in_citywide_hillside_verge_zone(2058.6 * s, -1737.8 * s), "Embarcadero BART stays clear");
        assert!(!in_citywide_hillside_verge_zone(2134.5 * s, -1852.1 * s), "Market arcade stays clear");
        assert!(!in_citywide_hillside_verge_zone(1539.0 * s, -366.0 * s), "Folsom bench stays clear");
        assert!(!in_citywide_hillside_verge_zone(-1348.0 * s, 2246.0 * s), "Castro bench stays clear");
        assert!(!in_citywide_hillside_verge_zone(-900.0 * s, -980.0 * s), "Geary flat corridor stays clear");
    }

    #[test]
    fn webster_courtyard_lawn_registers_se_turf_only_and_respects_kill_switch() {
        let s_end = crate::fillmore_geary_detail::FILLMORE_BRIDGE_S_SURVEYED;
        let n_end = crate::fillmore_geary_detail::FILLMORE_BRIDGE_N_SURVEYED;
        let ox = 0.5 * (s_end[0] + n_end[0]);
        let oz = 0.5 * (s_end[1] + n_end[1]);
        let sx = s_end[0] - n_end[0];
        let sz = s_end[1] - n_end[1];
        let span = sx.hypot(sz);
        let (vx, vz) = (sx / span, sz / span);
        let (ux, uz) = (vz, -vx);
        let world_pt = |lx: f64, lz: f64| {
            let p = eo_data::groundscale::plan([ox + ux * lx + vx * lz, oz + uz * lx + vz * lz]);
            (p[0], p[1])
        };

        let c = GroundCover::new(&[], &[], &[]);
        // Webster Tower corner garden + Raymond Kimbell Playground park lawn activate when enabled
        let (nx, nz) = world_pt(118.0, 34.0);
        let (tx, tz) = world_pt(-180.0, 45.0);
        // Fillmore Bridge center, Geary trench, slim retaining wall, NW frontage, Safeway parking lot & SE Steiner lot stay grass-free
        let (bx, bz) = world_pt(0.0, 0.0);
        let (gx, gz) = world_pt(40.0, -6.0);
        let (wx, wz) = world_pt(40.0, 11.0);
        let (fx, fz) = world_pt(-30.0, -17.0);
        let (dx, dz) = world_pt(120.0, 56.2);

        crate::fillmore_geary_detail::with_enabled(true, || {
            assert!(in_webster_courtyard_lawn(nx, nz));
            assert!(in_webster_courtyard_lawn(tx, tz));
            assert_eq!(c.tone_name_at(nx, nz), Some("grass"));
            assert_eq!(c.tone_name_at(tx, tz), Some("grass"));
            assert!(c.tended_lawn_at(nx, nz));
            assert!(c.tended_lawn_at(tx, tz));
            assert!(c.sward_lawn_at_with(None, nx, nz));
            assert!(c.sward_lawn_at_with(None, tx, tz));

            for (label, x, z) in [
                ("fillmore_bridge", bx, bz),
                ("geary_trench", gx, gz),
                ("retaining_wall", wx, wz),
                ("nw_frontage", fx, fz),
                ("se_service_driveway", dx, dz),
            ] {
                assert!(!in_webster_courtyard_lawn(x, z), "{label} must not be courtyard lawn");
                assert_eq!(c.tone_name_at(x, z), None, "{label} must have zero grass tone");
                assert!(!c.tended_lawn_at(x, z), "{label} must not be tended lawn");
            }
        });

        let digest_on = crate::fillmore_geary_detail::with_enabled(true, || c.digest());
        let digest_off = crate::fillmore_geary_detail::with_enabled(false, || {
            assert_eq!(c.tone_name_at(nx, nz), None);
            assert!(!c.tended_lawn_at(nx, nz));
            assert!(!c.sward_lawn_at_with(None, nx, nz));
            c.digest()
        });
        assert_ne!(digest_on, digest_off, "GroundCover digest must distinguish Fillmore-Geary kill switch");
    }
}
