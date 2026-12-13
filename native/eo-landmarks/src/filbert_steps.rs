//! Filbert Street Steps (Telegraph Hill climb to Coit Tower) surveyed 1:1
//! architecture, stair aging, hillside cottages, and garden landscape.
//!
//! Covers the continuous pedestrian ascent from Sansome Street up the eastern
//! bluff of Telegraph Hill through Grace Marchant Garden, Napier Lane, Darrell
//! Place, Montgomery Street, and Filbert Steps Garden to Telegraph Hill
//! Boulevard below Coit Tower:
//!
//! * OpenStreetMap (ODbL, `external/osm/SanFrancisco.osm.gz`):
//!   - Lower concrete switchback & cliff flights: ways `1437026588`–`1437026593`, `231596854`
//!   - Wooden plank Filbert Steps: way `1157768091`
//!   - Napier Lane wooden boardwalk: way `8922899`
//!   - Darrell Place hillside lane: way `8916852`
//!   - Grace Marchant Garden: way `606005383`
//!   - Montgomery St east/west transitions: ways `1157768096`, `1574895241`–`1574895244`
//!   - Upper 72-step concrete flight & Telegraph Hill Blvd walk: ways `30518788`, `940067365`, `940067366`
//!   - Filbert Steps Garden: way `32611483`
//! * Elevation: USGS 3DEP 1 m DEM (`public/data/sf/sf-elevation.bin.gz`) via the
//!   runtime `ground_at` surface, with all stringer piers and retaining walls
//!   seated deeply below the lowest cross-slope ground sample so no step, wall,
//!   or fence floats on the 45° bluff face.
//! * Street and stair dimensions: read from `eo_data::CaStandards::bundled()`
//!   (California Building Code Title 24 Chapters 10 & 11B, SF Better Streets Plan).
//! * Materials: every opaque architectural and landscape surface routes through
//!   the shared 4K CC0 PBR pipeline (`:wood`, `:concrete`, `:brick`, `:granite`,
//!   `:steel`, `:stone`, `:planting`) paired with `eo-render`'s `lm-*` surface
//!   finishes (`lm-timber-plank`, `lm-redwood-bench`, `lm-park-concrete`,
//!   `lm-aged-brick`, `lm-basalt-rockery`, `lm-cedar-shingle`,
//!   `lm-victorian-woodwork`, `lm-forged-iron`, `lm-terracotta`).
//!
//! Kill switches:
//! * `--no-filbert-steps`: disables all geometry, lights, grove clearing, and
//!   walkable surfaces, restoring the prior output.
//! * `--no-filbert-steps-cache`: forces a fresh build and refreshes the on-disk
//!   cache under `<cache>/filbert-steps/`.

use crate::data::Material;
use crate::geometry::{ALL, Frozen, MeshArrays, Rgb, V3, srgb_hex};
use crate::set::{Draw, Landmark, Role, Structure, plain_material};
use crate::LandmarkLight;
use anyhow::{Context, Result, ensure};
use eo_data::CaStandards;
use sha2::{Digest, Sha256};
use std::f64::consts::{PI, TAU};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU8, Ordering};
use std::time::Instant;

/// Kill switch (`eo-app --no-filbert-steps`) restoring previous output.
pub const SWITCH: &str = "--no-filbert-steps";
/// Cache bypass switch (`eo-app --no-filbert-steps-cache`) forcing a rebuild.
pub const CACHE_SWITCH: &str = "--no-filbert-steps-cache";

const CACHE_DIR: &str = "filbert-steps";
const CACHE_MAGIC: &[u8; 8] = b"EOFILB01";
const CACHE_FORMAT: u32 = 1;
const SOURCE_BYTES: &[u8] = include_bytes!("filbert_steps.rs");

// 0 = read CLI args, 1 = forced off, 2 = forced on (for deterministic unit tests).
static OVERRIDE: AtomicU8 = AtomicU8::new(0);

#[cfg(test)]
thread_local! {
    static TEST_OVERRIDE: std::cell::Cell<u8> = const { std::cell::Cell::new(0) };
}

pub fn set_enabled(on: bool) {
    let v = if on { 2 } else { 1 };
    #[cfg(test)]
    TEST_OVERRIDE.with(|c| c.set(v));
    #[cfg(not(test))]
    OVERRIDE.store(v, Ordering::Relaxed);
}

pub fn clear_override() {
    #[cfg(test)]
    TEST_OVERRIDE.with(|c| c.set(0));
    #[cfg(not(test))]
    OVERRIDE.store(0, Ordering::Relaxed);
}

/// Whether Filbert Street Steps are enabled (`--no-filbert-steps` turns them off).
pub fn enabled() -> bool {
    #[cfg(test)]
    {
        match TEST_OVERRIDE.with(|c| c.get()) {
            1 => return false,
            2 => return true,
            _ => {}
        }
    }
    match OVERRIDE.load(Ordering::Relaxed) {
        1 => false,
        2 => true,
        _ => {
            static CLI_ON: OnceLock<bool> = OnceLock::new();
            *CLI_ON.get_or_init(|| !std::env::args().any(|a| a == SWITCH))
        }
    }
}

fn cache_read_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| !std::env::args().any(|a| a == CACHE_SWITCH || a == "--no-cache"))
}

fn cache_write_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| !std::env::args().any(|a| a == "--no-cache"))
}

/// Built Filbert Street Steps geometry, lights, and walkable collision triangles.
#[derive(Clone, Debug, Default)]
pub struct FilbertSteps {
    pub structures: Vec<Structure>,
    pub wire_landmark: Option<Landmark>,
    pub lights: Vec<LandmarkLight>,
    pub walk_faces: Vec<[[f32; 3]; 3]>,
    pub barrier_faces: Vec<[[f32; 3]; 3]>,
    pub triangles: usize,
}

// ---------------------------------------------------------------------------
// California Street & Stairway Standards (zero literal street/stair metrics)
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug)]
struct StairStandards {
    riser_min: f64,
    riser_max: f64,
    tread_min: f64,
    landing_depth_min: f64,
    flight_rise_max: f64,
    handrail_height: f64,
    handrail_diam: f64,
    handrail_ext_min: f64,
    guard_height: f64,
    alley_width_min: f64,
    throughway_default: f64,
    nosing_proj: f64,
    fence_max: f64,
    curb_height: f64,
}

impl StairStandards {
    fn load() -> Result<Self> {
        let ca = CaStandards::bundled()?;
        let hr_h = ca.metric_range("public-stair-circular-handrail", "height")?;
        let hr_d = ca.metric_range("public-stair-circular-handrail", "diameter")?;
        let nosing_min = ca.metric_key("dwelling-stair-crc", "nosingMin")?;
        let nosing_max = ca.metric_key("dwelling-stair-crc", "nosingMax")?;
        Ok(Self {
            riser_min: ca.metric_key("stair-riser-height", "min")?,
            riser_max: ca.metric_key("stair-riser-height", "max")?,
            tread_min: ca.metric("stair-tread-depth")?,
            landing_depth_min: ca.metric("stair-landing-depth")?,
            flight_rise_max: ca.metric("stair-flight-rise-max")?,
            handrail_height: 0.5 * (hr_h[0] + hr_h[1]),
            handrail_diam: hr_d[1],
            handrail_ext_min: ca.metric_key("public-stair-circular-handrail", "horizontalExtensionMin")?,
            guard_height: ca.metric_key("guard-height-cbc-1015", "min")?,
            alley_width_min: ca.metric_key("sidewalk-width-sf-alley", "minimum")?,
            throughway_default: ca.metric_key("sidewalk-throughway-zone-sf", "default")?,
            nosing_proj: 0.5 * (nosing_min + nosing_max),
            fence_max: ca.metric_key("front-setback-stairs-fences-sf", "fenceMax")?,
            curb_height: ca.metric("curb-height-sf-standard")?,
        })
    }
}

// ---------------------------------------------------------------------------
// Surveyed 1:1 Coordinates (OpenStreetMap `SanFrancisco.osm.gz`, metres)
// ---------------------------------------------------------------------------

/// Sansome St switchback entry steps & U-turn landing (ways 1437026588–1437026591).
const LOWER_SWITCHBACK_A: &[[f64; 2]] = &[[1414.12, -2662.85], [1413.72, -2665.31]];
const LOWER_SWITCHBACK_TURN: &[[f64; 2]] = &[
    [1413.72, -2665.31],
    [1413.06, -2665.81],
    [1412.21, -2665.65],
    [1411.88, -2665.02],
];
const LOWER_SWITCHBACK_B: &[[f64; 2]] = &[
    [1411.88, -2665.02],
    [1412.82, -2661.07],
    [1412.45, -2659.78],
];

/// Lower concrete cliff ascent from Sansome switchback to wooden stair base
/// (ways 231596854, 1437026593, 1437026592).
const LOWER_CONCRETE_PTS: &[[f64; 2]] = &[
    [1412.45, -2659.78],
    [1404.45, -2658.30],
    [1396.06, -2668.99],
    [1393.09, -2668.26],
    [1387.35, -2667.14],
    [1382.28, -2666.23],
    [1378.92, -2665.63],
];

/// Iconic wooden plank Filbert Steps from top of lower bluff past Napier Lane,
/// Grace Marchant Garden, and Darrell Place to Montgomery St approach (way 1157768091).
const WOODEN_MAIN_LOWER: &[[f64; 2]] = &[
    [1378.92, -2665.63],
    [1373.91, -2664.65], // Napier Lane junction
    [1360.04, -2663.43], // mid-lower Grace Marchant Garden
    [1333.00, -2659.14], // Darrell Place junction
];

/// Level wooden dogleg landing running south through Grace Marchant Garden.
const WOODEN_GARDEN_DOGLEG: &[[f64; 2]] = &[
    [1333.00, -2659.14],
    [1334.33, -2650.56],
];

/// Upper wooden flight from Grace Marchant Garden dogleg up toward Montgomery St.
const WOODEN_MAIN_UPPER: &[[f64; 2]] = &[
    [1334.33, -2650.56],
    [1322.53, -2648.46],
];

/// Concrete transition steps from top of wooden steps to Montgomery St east sidewalk
/// (way 1157768096 + east portion of 940067369; stops clear of Montgomery roadway).
const MONTGOMERY_EAST_STEPS: &[[f64; 2]] = &[
    [1322.53, -2648.46],
    [1316.86, -2647.42],
    [1312.60, -2646.70],
];

/// Napier Lane elevated wooden boardwalk heading north from Filbert Steps (way 8922899).
const NAPIER_LANE_PTS: &[[f64; 2]] = &[
    [1373.91, -2664.65],
    [1371.27, -2671.66],
    [1366.15, -2704.77],
];

/// Darrell Place hillside pedestrian lane heading north from Filbert Steps (way 8916852).
const DARRELL_PLACE_PTS: &[[f64; 2]] = &[
    [1333.00, -2659.14],
    [1332.15, -2663.85],
    [1329.81, -2666.57],
    [1319.86, -2726.33],
];

/// Montgomery St west terrace twin approach stairs (ways 1574895241–1574895244).
const MONTGOMERY_WEST_NORTH: &[[f64; 2]] = &[
    [1292.44, -2641.42],
    [1287.10, -2640.68],
    [1285.96, -2648.04],
];
const MONTGOMERY_WEST_SOUTH: &[[f64; 2]] = &[
    [1290.36, -2658.11],
    [1284.57, -2657.17],
    [1285.96, -2648.04],
];

/// Upper 72-step concrete Filbert Steps above Montgomery St (way 30518788 + 1574895242).
const UPPER_CONCRETE_72_PTS: &[[f64; 2]] = &[
    [1285.96, -2648.04],
    [1282.80, -2647.53],
    [1271.17, -2645.66],
    [1259.92, -2643.85],
    [1245.05, -2644.43],
];

/// Upper garden stepped concrete walkway to Telegraph Hill Blvd / Coit Tower (ways 940067366, 940067365).
const UPPER_GARDEN_WALK_PTS: &[[f64; 2]] = &[
    [1245.05, -2644.43],
    [1232.42, -2634.47],
    [1227.47, -2634.47],
    [1224.28, -2636.00],
    [1210.88, -2628.45],
];

/// Grace Marchant Garden polygon (OSM way 606005383).
const GRACE_MARCHANT_RING: &[[f64; 2]] = &[
    [1313.60, -2660.99],
    [1315.48, -2648.47],
    [1316.01, -2645.31],
    [1360.11, -2652.68],
    [1407.42, -2660.59],
    [1404.81, -2675.99],
    [1332.15, -2663.85],
];

/// Filbert Steps Garden polygon above Montgomery St (OSM way 32611483).
const FILBERT_GARDEN_RING: &[[f64; 2]] = &[
    [1293.69, -2639.17],
    [1286.04, -2640.05],
    [1283.79, -2654.64],
    [1236.64, -2647.47],
    [1228.47, -2638.15],
    [1212.62, -2626.15],
];

/// Anchor coordinates used to digest the runtime terrain for cache invalidation.
const CACHE_PROBES: &[[f64; 2]] = &[
    [1413.7, -2665.3], [1404.5, -2658.3], [1396.1, -2669.0], [1387.3, -2667.1],
    [1378.9, -2665.6], [1373.9, -2664.6], [1368.5, -2685.0], [1360.0, -2663.4],
    [1346.5, -2661.3], [1333.0, -2659.1], [1334.3, -2650.6], [1325.0, -2695.0],
    [1322.5, -2648.5], [1316.9, -2647.4], [1292.4, -2641.4], [1286.0, -2648.0],
    [1271.2, -2645.7], [1259.9, -2643.8], [1245.0, -2644.4], [1232.4, -2634.5],
    [1224.3, -2636.0], [1210.9, -2628.5],
];

/// Surveyed building footprint AABBs bordering the corridor `(min_x, max_x, min_z, max_z)`
/// so added garden walls, cottage porches, and trees never clip existing kit buildings.
const EXISTING_BUILDING_BOXES: &[[f64; 4]] = &[
    [1408.0, 1439.2, -2662.0, -2633.5], // 201 Filbert St
    [1399.8, 1432.2, -2705.6, -2675.8], // 1301 Sansome St
    [1380.0, 1390.0, -2688.8, -2673.0], // ds139259
    [1371.8, 1382.0, -2683.0, -2672.0], // ds147612
    [1356.5, 1366.8, -2684.6, -2670.2], // ds146203
    [1349.4, 1359.4, -2680.4, -2668.8], // ds156143
    [1340.3, 1349.8, -2679.6, -2667.3], // ds149672
    [1331.1, 1339.4, -2679.1, -2666.8], // ds156299
    [1352.3, 1361.0, -2651.3, -2638.6], // ds154377
    [1345.0, 1355.3, -2650.9, -2633.7], // ds113546
    [1337.1, 1347.8, -2649.1, -2631.1], // ds95078
    [1310.5, 1341.3, -2647.3, -2620.5], // 1360 Montgomery St
    [1306.3, 1326.3, -2671.8, -2660.7], // 1400 Montgomery St
    [1281.2, 1295.8, -2641.4, -2623.2], // ds26894
    [1273.4, 1289.3, -2672.2, -2659.7], // ds104450
    [1275.2, 1283.2, -2639.1, -2626.8], // ds157543
    [1268.3, 1277.3, -2637.8, -2623.8], // ds150870
    [1261.0, 1274.4, -2670.3, -2657.4], // ds122633
    [1261.3, 1270.8, -2637.3, -2622.9], // ds143096
    [1251.7, 1262.3, -2676.4, -2655.8], // ds74759
    [1242.9, 1255.0, -2677.6, -2654.2], // 262079661
    [1241.3, 1253.7, -2633.2, -2609.9], // 262083031
    [1249.6, 1258.4, -2634.8, -2620.2], // 262083057
];

// ---------------------------------------------------------------------------
// Geometry & Corridor Queries
// ---------------------------------------------------------------------------

#[inline]
fn plan(p: [f64; 2]) -> [f64; 2] {
    eo_data::groundscale::plan(p)
}

#[inline]
fn dist2(a: [f64; 2], b: [f64; 2]) -> f64 {
    (b[0] - a[0]).hypot(b[1] - a[1])
}

#[inline]
fn lerp2(a: [f64; 2], b: [f64; 2], t: f64) -> [f64; 2] {
    [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t]
}

#[inline]
fn lerp3(a: V3, b: V3, t: f64) -> V3 {
    [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t]
}

#[inline]
fn shade(c: Rgb, k: f64) -> Rgb {
    [c[0] * k, c[1] * k, c[2] * k]
}

#[inline]
fn tint(c: Rgb, m: [f64; 3]) -> Rgb {
    [c[0] * m[0], c[1] * m[1], c[2] * m[2]]
}

#[inline]
fn hash_u(a: i64, b: i64, salt: u32) -> f64 {
    let mut h = (a as u32).wrapping_mul(0x9e37_79b1) ^ (b as u32).wrapping_mul(0x85eb_ca77) ^ salt.wrapping_mul(0xc2b2_ae3d);
    h ^= h >> 15;
    h = h.wrapping_mul(0x2c1b_3c6d);
    h ^= h >> 12;
    h = h.wrapping_mul(0x297a_2d39);
    h ^= h >> 15;
    h as f64 / u32::MAX as f64
}

fn seg_dist(p: [f64; 2], a: [f64; 2], b: [f64; 2]) -> f64 {
    let (dx, dz) = (b[0] - a[0], b[1] - a[1]);
    let l2 = dx * dx + dz * dz;
    let t = if l2 > 1e-10 { (((p[0] - a[0]) * dx + (p[1] - a[1]) * dz) / l2).clamp(0.0, 1.0) } else { 0.0 };
    (p[0] - (a[0] + dx * t)).hypot(p[1] - (a[1] + dz * t))
}

fn poly_dist(p: [f64; 2], pts: &[[f64; 2]]) -> f64 {
    pts.windows(2).map(|w| seg_dist(p, w[0], w[1])).fold(f64::INFINITY, f64::min)
}

fn inside_existing_building_raw(sx: f64, sz: f64, pad: f64) -> bool {
    EXISTING_BUILDING_BOXES
        .iter()
        .any(|b| sx >= b[0] - pad && sx <= b[1] + pad && sz >= b[2] - pad && sz <= b[3] + pad)
}

fn on_stair_walkway_raw(sx: f64, sz: f64, pad: f64) -> bool {
    let p = [sx, sz];
    poly_dist(p, LOWER_SWITCHBACK_A) < pad * 0.9
        || poly_dist(p, LOWER_SWITCHBACK_TURN) < pad * 0.9
        || poly_dist(p, LOWER_SWITCHBACK_B) < pad * 0.9
        || poly_dist(p, LOWER_CONCRETE_PTS) < pad
        || poly_dist(p, WOODEN_MAIN_LOWER) < pad
        || poly_dist(p, WOODEN_GARDEN_DOGLEG) < pad
        || poly_dist(p, WOODEN_MAIN_UPPER) < pad
        || poly_dist(p, MONTGOMERY_EAST_STEPS) < pad
        || poly_dist(p, NAPIER_LANE_PTS) < pad * 0.9
        || poly_dist(p, DARRELL_PLACE_PTS) < pad * 0.9
        || poly_dist(p, MONTGOMERY_WEST_NORTH) < pad * 0.9
        || poly_dist(p, MONTGOMERY_WEST_SOUTH) < pad * 0.9
        || poly_dist(p, UPPER_CONCRETE_72_PTS) < pad
        || poly_dist(p, UPPER_GARDEN_WALK_PTS) < pad * 0.9
        || poly_dist(p, BRICK_PATH_RAW) < pad * 0.65
        || (sx >= 1293.0 && sx <= 1311.5 && sz >= -2670.0 && sz <= -2635.0) // Montgomery St carriageway
}

#[derive(Clone, Copy)]
struct CottageSpec {
    pos: [f64; 2],
    yaw: f64,
    half_w: f64,
    half_d: f64,
    wall_h: f64,
    siding: u32,
    trim: u32,
    shingle_body: bool,
    has_porch: bool,
    has_gatehood: bool,
}

impl CottageSpec {
    const fn porch_depth(&self) -> f64 {
        if self.has_porch { 1.05 } else { 0.0 }
    }
    const fn gatehood_z(&self) -> f64 {
        self.half_d + if self.has_porch { 1.15 } else { 0.58 }
    }
    const fn local_bounds(&self) -> (f64, f64, f64) {
        let x_ext = self.half_w + 0.34;
        let z_min = -(self.half_d + 0.38);
        let z_porch = self.half_d + self.porch_depth();
        let z_gate = if self.has_gatehood { self.gatehood_z() + 0.52 } else { 0.0 };
        let z_roof = self.half_d + 0.38;
        let z_max = if z_gate > z_porch {
            if z_gate > z_roof { z_gate } else { z_roof }
        } else if z_porch > z_roof {
            z_porch
        } else {
            z_roof
        };
        (x_ext, z_min, z_max)
    }
}

/// Surveyed cottage placements framing the wooden Filbert Steps, every oriented
/// footprint (body + eaves + porch + gatehood) verified clear of `EXISTING_BUILDING_BOXES`,
/// all stair/boardwalk walkways, the Grace Marchant brick path, and each other.
const COTTAGE_SPECS: &[CottageSpec] = &[
    // Cottage #224-inspired oxblood/barn-red horizontal clapboard cottage w/ white trim & porch (photo 02 & 05)
    CottageSpec {
        pos: [1363.2, -2667.9],
        yaw: 0.14,
        half_w: 2.4,
        half_d: 1.00,
        wall_h: 5.2,
        siding: 0x7c2c26,
        trim: 0xedeae2,
        shingle_body: false,
        has_porch: true,
        has_gatehood: false,
    },
    // Natural weathered cedar-shingle Telegraph Hill garden cottage flanking south garden edge
    CottageSpec {
        pos: [1365.8, -2656.3],
        yaw: -3.00,
        half_w: 2.8,
        half_d: 1.55,
        wall_h: 4.8,
        siding: 0x7a6552,
        trim: 0xe6e1d5,
        shingle_body: true,
        has_porch: true,
        has_gatehood: true,
    },
    // Cottage #230-inspired pale sage-white clapboard cottage w/ pitched shingle entry gatehood (photo 04 & 07)
    CottageSpec {
        pos: [1353.8, -2666.7],
        yaw: 0.14,
        half_w: 2.4,
        half_d: 0.90,
        wall_h: 4.6,
        siding: 0xcfd4cc,
        trim: 0xf0eee8,
        shingle_body: false,
        has_porch: false,
        has_gatehood: true,
    },
    // Warm ochre-yellow clapboard cottage w/ crisp white window trim overlooking Grace Marchant Garden
    CottageSpec {
        pos: [1326.8, -2654.2],
        yaw: -2.98,
        half_w: 2.6,
        half_d: 1.45,
        wall_h: 4.9,
        siding: 0xc9a857,
        trim: 0xf1eee6,
        shingle_body: false,
        has_porch: true,
        has_gatehood: false,
    },
    // Weathered grey-green shingle cottage flanking lower wooden entry / Napier terrace south
    CottageSpec {
        pos: [1377.8, -2658.2],
        yaw: -2.98,
        half_w: 2.5,
        half_d: 1.45,
        wall_h: 4.5,
        siding: 0x6f7a6c,
        trim: 0xe8e4da,
        shingle_body: true,
        has_porch: true,
        has_gatehood: true,
    },
];

/// Terraced stone & timber retaining walls + wooden picket garden fences bordering
/// the north & south flanks of Filbert Steps, split around cottages and the brick path.
const FENCE_SPECS: &[([f64; 2], [f64; 2], bool)] = &[
    ([1377.2, -2662.2], [1361.0, -2660.2], true),  // South border below Grace Marchant Garden
    ([1354.5, -2659.8], [1338.2, -2657.2], false), // South Grace Marchant Garden terrace edge (clear of brick path entry)
    ([1370.4, -2667.2], [1366.5, -2666.7], true),  // North border east of #224 cottage
    ([1360.0, -2666.0], [1357.0, -2665.6], true),  // North border between #224 and #230 cottages
    ([1350.6, -2664.9], [1346.5, -2664.2], true),  // North border west of #230 cottage
    ([1342.5, -2663.6], [1335.2, -2661.8], false), // North border approaching Darrell Place
    ([1280.5, -2643.8], [1252.0, -2640.5], true),  // Upper Filbert Steps Garden north terrace wall
    ([1280.5, -2650.8], [1250.0, -2647.8], false), // Upper Filbert Steps Garden south ivy retaining wall
];

const BRICK_PATH_RAW: &[[f64; 2]] = &[
    [1358.2, -2661.4],
    [1355.5, -2657.6],
    [1349.0, -2655.8],
    [1342.0, -2654.4],
    [1336.1, -2655.4],
];

const SANSOME_FORECOURT_RAW: ([f64; 2], f64, f64, f64) = ([1414.6, -2664.6], 2.0, 2.0, 0.14);
const NAP_SIGN_RAW: [f64; 2] = [1375.1, -2666.8];
const DAR_SIGN_RAW: [f64; 2] = [1331.4, -2660.5];
const CALL_BOX_RAW: [f64; 2] = [1371.4, -2662.5];
const BENCH_RAW: [f64; 2] = [1336.1, -2655.4];
const SCULPTURE_RAW: [f64; 2] = [1346.8, -2656.8];
const POLE_LOW_RAW: [f64; 2] = [1405.5, -2661.5];
const UTILITY_POLES_RAW: &[[f64; 2]] = &[[1359.0, -2666.8], [1329.5, -2662.2]];
const LAMP_SITES_RAW: &[[f64; 2]] = &[
    [1376.0, -2662.6], // Napier Lane lower terrace
    [1336.4, -2653.8], // Grace Marchant Garden dogleg overlook
    [1316.2, -2649.6], // Montgomery & Filbert overlook terrace (clear of 1360 Montgomery)
    [1262.0, -2641.8], // Upper 72-step Filbert Steps Garden mid-landing
];
const MAILBOX_SITES_RAW: &[([f64; 2], f64)] = &[
    ([1366.8, -2665.55], 0.16),
    ([1353.0, -2660.75], 0.16),
    ([1341.2, -2661.95], 0.16),
];

fn point_inside_cottage_raw(sx: f64, sz: f64, ct: &CottageSpec, pad: f64) -> bool {
    let (cy, sy) = (ct.yaw.cos(), ct.yaw.sin());
    let (dx, dz) = (sx - ct.pos[0], sz - ct.pos[1]);
    let lx = dx * cy + dz * sy;
    let lz = -dx * sy + dz * cy;
    let (x_ext, z_min, z_max) = ct.local_bounds();
    lx.abs() <= x_ext + pad && lz >= z_min - pad && lz <= z_max + pad
}

fn inside_filbert_cottage_raw(sx: f64, sz: f64, pad: f64) -> bool {
    COTTAGE_SPECS.iter().any(|ct| point_inside_cottage_raw(sx, sz, ct, pad))
}

/// Checks the full oriented cottage footprint (body + eaves + porch + gatehood)
/// against existing kit buildings and stair/boardwalk walkways.
fn cottage_footprint_clear_raw(ct: &CottageSpec, bld_pad: f64, walk_pad: f64) -> bool {
    let (cy, sy) = (ct.yaw.cos(), ct.yaw.sin());
    let (x_ext, z_min, z_max) = ct.local_bounds();
    for ix in 0..=4 {
        let lx = -x_ext + 2.0 * x_ext * (ix as f64 / 4.0);
        for iz in 0..=4 {
            let lz = z_min + (z_max - z_min) * (iz as f64 / 4.0);
            let wx = ct.pos[0] + lx * cy - lz * sy;
            let wz = ct.pos[1] + lx * sy + lz * cy;
            if inside_existing_building_raw(wx, wz, bld_pad) || on_stair_walkway_raw(wx, wz, walk_pad) {
                return false;
            }
        }
    }
    true
}

/// True when `(x, z)` (scaled world metres) lies inside the Filbert Street
/// Steps & cottage-garden corridor and Filbert Steps are enabled. Used by
/// `grove.rs` to keep Pioneer Park's coarse distant icosphere blobs and
/// elevated duff sheet off the detailed 1:1 stairway and gardens.
pub fn clears_grove(x: f64, z: f64) -> bool {
    if !enabled() {
        return false;
    }
    let s = eo_data::groundscale::scale().max(1e-6);
    let (sx, sz) = (x / s, z / s);
    if !(1206.0..=1418.0).contains(&sx) || !(-2718.0..=-2622.0).contains(&sz) {
        return false;
    }
    if crate::waterfront::point_in_ring(GRACE_MARCHANT_RING, sx, sz)
        || crate::waterfront::point_in_ring(FILBERT_GARDEN_RING, sx, sz)
    {
        return true;
    }
    let p = [sx, sz];
    poly_dist(p, LOWER_CONCRETE_PTS) < 11.0
        || poly_dist(p, WOODEN_MAIN_LOWER) < 15.0
        || poly_dist(p, WOODEN_GARDEN_DOGLEG) < 15.0
        || poly_dist(p, WOODEN_MAIN_UPPER) < 15.0
        || poly_dist(p, MONTGOMERY_EAST_STEPS) < 12.0
        || poly_dist(p, NAPIER_LANE_PTS) < 9.5
        || poly_dist(p, DARRELL_PLACE_PTS) < 9.5
        || poly_dist(p, MONTGOMERY_WEST_NORTH) < 11.0
        || poly_dist(p, MONTGOMERY_WEST_SOUTH) < 11.0
        || poly_dist(p, UPPER_CONCRETE_72_PTS) < 14.0
        || poly_dist(p, UPPER_GARDEN_WALK_PTS) < 12.0
}

/// Public alias matching corridor-query conventions.
pub fn is_filbert_corridor(x: f64, z: f64) -> bool {
    clears_grove(x, z)
}

// ---------------------------------------------------------------------------
// Low-level Mesh Helpers (guaranteed upward/outward normals & walkable export)
// ---------------------------------------------------------------------------

fn up_quad(m: &mut MeshArrays, a: V3, b: V3, c: V3, d: V3, col: Rgb) {
    let e1 = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
    let e2 = [d[0] - a[0], d[1] - a[1], d[2] - a[2]];
    let ny = e1[2] * e2[0] - e1[0] * e2[2];
    if ny >= 0.0 {
        m.quad(a, b, c, d, col);
    } else {
        m.quad(a, d, c, b, col);
    }
}

/// Double-sided foliage quad: top catches direct sun while underside shows warm
/// backlit translucency instead of disappearing under backface culling when looking up.
fn double_quad(m: &mut MeshArrays, a: V3, b: V3, c: V3, d: V3, top_col: Rgb) {
    let bot_col = tint(shade(top_col, 0.88), [1.06, 1.05, 0.90]);
    let e1 = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
    let e2 = [d[0] - a[0], d[1] - a[1], d[2] - a[2]];
    let ny = e1[2] * e2[0] - e1[0] * e2[2];
    if ny >= 0.0 {
        m.quad(a, b, c, d, top_col);
        m.quad(a, d, c, b, bot_col);
    } else {
        m.quad(a, d, c, b, top_col);
        m.quad(a, b, c, d, bot_col);
    }
}

fn facing_quad(m: &mut MeshArrays, a: V3, b: V3, c: V3, d: V3, want: V3, col: Rgb) {
    let e1 = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
    let e2 = [d[0] - a[0], d[1] - a[1], d[2] - a[2]];
    let nx = e1[1] * e2[2] - e1[2] * e2[1];
    let ny = e1[2] * e2[0] - e1[0] * e2[2];
    let nz = e1[0] * e2[1] - e1[1] * e2[0];
    if nx * want[0] + ny * want[1] + nz * want[2] >= 0.0 {
        m.quad(a, b, c, d, col);
    } else {
        m.quad(a, d, c, b, col);
    }
}

fn push_walk_quad(walk: &mut Vec<[[f32; 3]; 3]>, a: V3, b: V3, c: V3, d: V3) {
    let p = |v: V3| [v[0] as f32, v[1] as f32, v[2] as f32];
    let e1 = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
    let e2 = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
    let ny = e1[2] * e2[0] - e1[0] * e2[2];
    if ny >= 0.0 {
        walk.push([p(a), p(b), p(c)]);
        walk.push([p(a), p(c), p(d)]);
    } else {
        walk.push([p(a), p(c), p(b)]);
        walk.push([p(a), p(d), p(c)]);
    }
}

fn push_barrier_quad(barriers: &mut Vec<[[f32; 3]; 3]>, a: V3, b: V3, c: V3, d: V3) {
    let p = |v: V3| [v[0] as f32, v[1] as f32, v[2] as f32];
    barriers.push([p(a), p(b), p(c)]);
    barriers.push([p(a), p(c), p(d)]);
}

/// Wall prism from `p0` to `p1` of thickness `w`, spanning `y0b..y0t` to `y1b..y1t`.
#[allow(clippy::too_many_arguments)]
fn wall_seg(
    m: &mut MeshArrays,
    p0: [f64; 2],
    p1: [f64; 2],
    w: f64,
    y0b: f64,
    y0t: f64,
    y1b: f64,
    y1t: f64,
    col: Rgb,
) {
    let len = dist2(p0, p1);
    if len < 1e-4 {
        return;
    }
    let dx = (p1[0] - p0[0]) / len;
    let dz = (p1[1] - p0[1]) / len;
    let nx = -dz * (w * 0.5);
    let nz = dx * (w * 0.5);
    let a0 = [p0[0] - nx, p0[1] - nz];
    let b0 = [p0[0] + nx, p0[1] + nz];
    let a1 = [p1[0] - nx, p1[1] - nz];
    let b1 = [p1[0] + nx, p1[1] + nz];
    let bot = [[a0[0], y0b, a0[1]], [a1[0], y1b, a1[1]], [b1[0], y1b, b1[1]], [b0[0], y0b, b0[1]]];
    let top = [[a0[0], y0t, a0[1]], [a1[0], y1t, a1[1]], [b1[0], y1t, b1[1]], [b0[0], y0t, b0[1]]];
    up_quad(m, top[0], top[1], top[2], top[3], col);
    facing_quad(m, bot[0], bot[1], top[1], top[0], [-nx, 0.0, -nz], shade(col, 0.92));
    facing_quad(m, bot[2], bot[3], top[3], top[2], [nx, 0.0, nz], shade(col, 0.92));
    facing_quad(m, bot[3], bot[0], top[0], top[3], [-dx, 0.0, -dz], shade(col, 0.88));
    facing_quad(m, bot[1], bot[2], top[2], top[1], [dx, 0.0, dz], shade(col, 0.88));
}

/// Tapered 6-sided round post/tube between `p0` and `p1` (cleaner silhouette than square boxes for rails & trunks).
fn cylinder_seg(m: &mut MeshArrays, p0: V3, p1: V3, r0: f64, r1: f64, sides: usize, col: Rgb) {
    let ax = [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]];
    let len = (ax[0] * ax[0] + ax[1] * ax[1] + ax[2] * ax[2]).sqrt();
    if len < 1e-4 {
        return;
    }
    let d = [ax[0] / len, ax[1] / len, ax[2] / len];
    let up = if d[1].abs() > 0.95 { [1.0, 0.0, 0.0] } else { [0.0, 1.0, 0.0] };
    let sx = d[1] * up[2] - d[2] * up[1];
    let sy = d[2] * up[0] - d[0] * up[2];
    let sz = d[0] * up[1] - d[1] * up[0];
    let sl = (sx * sx + sy * sy + sz * sz).sqrt().max(1e-6);
    let u = [sx / sl, sy / sl, sz / sl];
    let v = [
        d[1] * u[2] - d[2] * u[1],
        d[2] * u[0] - d[0] * u[2],
        d[0] * u[1] - d[1] * u[0],
    ];
    let pt = |c: V3, r: f64, a: f64| -> V3 {
        let (ca, sa) = (a.cos(), a.sin());
        [
            c[0] + (u[0] * ca + v[0] * sa) * r,
            c[1] + (u[1] * ca + v[1] * sa) * r,
            c[2] + (u[2] * ca + v[2] * sa) * r,
        ]
    };
    for i in 0..sides {
        let a0 = TAU * (i as f64 / sides as f64);
        let a1 = TAU * ((i + 1) as f64 / sides as f64);
        let q0 = pt(p0, r0, a0);
        let q1 = pt(p0, r0, a1);
        let q2 = pt(p1, r1, a1);
        let q3 = pt(p1, r1, a0);
        let mid_a = 0.5 * (a0 + a1);
        let out_n = [
            u[0] * mid_a.cos() + v[0] * mid_a.sin(),
            u[1] * mid_a.cos() + v[1] * mid_a.sin(),
            u[2] * mid_a.cos() + v[2] * mid_a.sin(),
        ];
        facing_quad(m, q0, q1, q2, q3, out_n, shade(col, 0.90 + 0.14 * out_n[1].clamp(-0.5, 0.8)));
    }
}

/// Conservative terrain sampler across a width `hw` so stairs sit above any local
/// terrain triangulation diagonal while foundations sink below the lowest point.
fn ground_band(ground: &dyn Fn(f64, f64) -> f64, p: [f64; 2], n: [f64; 2], hw: f64) -> (f64, f64) {
    let g_c = ground(p[0], p[1]);
    let g_l = ground(p[0] + n[0] * hw, p[1] + n[1] * hw);
    let g_r = ground(p[0] - n[0] * hw, p[1] - n[1] * hw);
    let g_hl = ground(p[0] + n[0] * (hw * 0.5), p[1] + n[1] * (hw * 0.5));
    let g_hr = ground(p[0] - n[0] * (hw * 0.5), p[1] - n[1] * (hw * 0.5));
    let hi = g_c.max(g_l).max(g_r).max(g_hl).max(g_hr);
    let lo = g_c.min(g_l).min(g_r).min(g_hl).min(g_hr);
    (lo, hi)
}

// ---------------------------------------------------------------------------
// Accumulator bundle (every mesh routes into shared 4K CC0 PBR materials)
// ---------------------------------------------------------------------------

struct Builder {
    timber_stairs: MeshArrays,    // :wood + lm-timber-plank (weathered timber plank steps & boardwalk)
    redwood_rails: MeshArrays,    // :wood + lm-redwood-bench (timber handrails, posts, bench, crib walls)
    concrete_stairs: MeshArrays,  // :concrete + lm-park-concrete (lower & upper concrete stairs, cheek walls, piers)
    brick_landings: MeshArrays,   // :brick + lm-aged-brick (Sansome apron, Grace Marchant brick path & landings)
    stone_walls: MeshArrays,      // :granite + lm-basalt-rockery (bluff rockery, stone retaining walls, sculpture plinth)
    cottage_shingle: MeshArrays,  // :wood + lm-cedar-shingle (Telegraph Hill shingle roofs & cottages)
    cottage_woodwork: MeshArrays, // :wood + lm-victorian-woodwork (painted clapboard cottages, white trim, gates, signs)
    metal_rails: MeshArrays,      // :steel + lm-forged-iron (galvanized & forest-green tubular steel handrails, pickets)
    painted_steel: MeshArrays,    // :steel + painted-steel (red SF fire-alarm call box, mailboxes, sign poles, lamps)
    terracotta: MeshArrays,       // :stone + lm-terracotta (clay pots, garden sculpture, urns)
    garden_soil: MeshArrays,      // :planting + garden-soil (rich dark garden soil & mulch terraces)
    trunks: MeshArrays,           // :wood + lm-timber-plank (branching garden tree trunks, boughs, utility poles)
    foliage: MeshArrays,          // :leaves (ferns, English ivy drapes, rose leaves, shrubs, airy dappled tree canopies)
    blossoms: MeshArrays,         // :leaves (roses, Angel's Trumpet bells, Ceanothus, calla lilies, fallen leaf litter)
    glass: MeshArrays,            // glass-pane (cottage windows, streetlamp acorn globes, call-box lens)
    wires: MeshArrays,            // wire pass (overhead utility lines & fine trellis wires)
    lights: Vec<LandmarkLight>,
    walk_faces: Vec<[[f32; 3]; 3]>,
    barrier_faces: Vec<[[f32; 3]; 3]>,
}

impl Builder {
    fn new() -> Self {
        Self {
            timber_stairs: MeshArrays::new("filbert-steps:timber-stairs:wood"),
            redwood_rails: MeshArrays::new("filbert-steps:redwood-rails:wood"),
            concrete_stairs: MeshArrays::new("filbert-steps:concrete-stairs:concrete"),
            brick_landings: MeshArrays::new("filbert-steps:brick-landings:brick"),
            stone_walls: MeshArrays::new("filbert-steps:stone-walls:granite"),
            cottage_shingle: MeshArrays::new("filbert-steps:cottage-shingle:wood"),
            cottage_woodwork: MeshArrays::new("filbert-steps:cottage-clapboard:wood"),
            metal_rails: MeshArrays::new("filbert-steps:metal-rails:steel"),
            painted_steel: MeshArrays::new("filbert-steps:painted-steel:steel"),
            terracotta: MeshArrays::new("filbert-steps:terracotta:stone"),
            garden_soil: MeshArrays::new("filbert-steps:garden-soil:planting"),
            trunks: MeshArrays::new("filbert-steps:trunks:planting"),
            foliage: MeshArrays::new("filbert-steps:foliage:park"),
            blossoms: MeshArrays::new("filbert-steps:blossoms:leaves"),
            glass: MeshArrays::new("filbert-steps:glass"),
            wires: MeshArrays::wire("filbert-steps:wires", 0.018),
            lights: Vec::new(),
            walk_faces: Vec::new(),
            barrier_faces: Vec::new(),
        }
    }
}

// ---------------------------------------------------------------------------
// Anthropogenic Stair Aging Emitters (Micro-Bevel, 5-Zone Wear, Scuffs, Litter)
// ---------------------------------------------------------------------------

/// Emit one aged timber-plank step along `dir` (uphill unit vector) with right-hand
/// transverse normal `right`, width `2 * hw`, tread depth `depth`, riser height `riser`,
/// and overhanging nosing `nosing_proj`.
///
/// Implements the four physical human-traffic wear zones:
/// 1. Central walking desire line (`u ∈ 0.28..0.72`): bleached/burnished driftwood
///    timber with subtle 3 mm center wear cupping.
/// 2. 6 mm 45° micro-beveled leading nosing catching grazing sunlight, plus non-periodic
///    edge spalls/chips on ~22% of steps.
/// 3. Outer margins (`u < 0.14`, `u > 0.86`) & inner tread-riser cove: damp moss/grime
///    darkening + wind-trapped fallen dry leaves & petals.
/// 4. Warm cedar riser fascia with dark under-nosing shadow line & lower toe-kick scuffs.
#[allow(clippy::too_many_arguments)]
fn emit_aged_wooden_step(
    b: &mut Builder,
    center_front: [f64; 2],
    dir: [f64; 2],
    right: [f64; 2],
    hw: f64,
    depth: f64,
    tread_y: f64,
    riser_h: f64,
    nosing_proj: f64,
    step_id: usize,
) {
    let base_wood = srgb_hex(0x7c6f60); // weathered silver-brown Pacific timber
    let riser_wood = srgb_hex(0x6d4a36); // warm brownish-red cedar riser fascia (photo ref)
    let step_var = 0.94 + 0.12 * hash_u(step_id as i64, 17, 11);
    let w_step = shade(base_wood, step_var);
    let plank_thick = 0.046;
    let bevel = 0.007; // 7 mm physical 45-degree chamfer on leading nosing
    let gap = 0.008; // 8 mm drainage gap between front and back tread planks
    let total_d = depth + nosing_proj;
    let p1_d = total_d * 0.52; // front bullnose plank
    let p2_start = p1_d + gap;
    let p2_end = total_d;

    // 5 transverse wear zones across the stair width:
    // [outer moss left, transition, central walking corridor, transition, outer moss right]
    const U_BANDS: [f64; 6] = [0.0, 0.14, 0.28, 0.72, 0.86, 1.0];
    let pt_step = |u: f64, d_from_front: f64, y: f64| -> V3 {
        let s = (u * 2.0 - 1.0) * hw;
        [
            center_front[0] + right[0] * s + dir[0] * (d_from_front - nosing_proj),
            y,
            center_front[1] + right[1] * s + dir[1] * (d_from_front - nosing_proj),
        ]
    };

    // Determine whether this step carries a localized nosing chip (~22% of steps, non-periodic)
    let has_chip = hash_u(step_id as i64, 43, 29) < 0.22;
    let chip_band = if hash_u(step_id as i64, 61, 31) < 0.65 { 2 } else { 1 };

    for bi in 0..5 {
        let (u0, u1) = (U_BANDS[bi], U_BANDS[bi + 1]);
        let (col_mul, col_tint, dip) = match bi {
            0 | 4 => (0.80, [0.94, 1.03, 0.89], 0.0),    // softly damp mossy shaded edges
            1 | 3 => (0.95, [0.99, 1.00, 0.98], -0.001), // smooth transition wear zone
            _ => (1.09, [1.03, 1.01, 0.98], -0.003),     // central foot-worn bleached path
        };
        let tread_c = tint(shade(w_step, col_mul), col_tint);
        let is_chipped = has_chip && bi == chip_band;
        let chip_inset = if is_chipped { 0.014 } else { 0.0 };
        let nose_c = if is_chipped {
            shade(srgb_hex(0x9d8263), step_var) // fresher exposed inner wood fiber inside chip
        } else {
            shade(tread_c, 1.08) // sun-burnished polished leading arris
        };

        // 1. 45-degree micro-beveled leading nosing strip catching grazing light
        let n_bev = [-dir[0] * 0.62, 0.78, -dir[1] * 0.62];
        let b0 = pt_step(u0, chip_inset, tread_y - bevel + dip);
        let b1 = pt_step(u1, chip_inset, tread_y - bevel + dip);
        let t0 = pt_step(u0, bevel + chip_inset, tread_y + dip);
        let t1 = pt_step(u1, bevel + chip_inset, tread_y + dip);
        facing_quad(&mut b.timber_stairs, b0, b1, t1, t0, n_bev, nose_c);

        // Front bullnose vertical face
        let f0 = pt_step(u0, chip_inset, tread_y - plank_thick);
        let f1 = pt_step(u1, chip_inset, tread_y - plank_thick);
        facing_quad(&mut b.timber_stairs, f0, f1, b1, b0, [-dir[0], 0.0, -dir[1]], shade(tread_c, 0.84));

        // 2. Front tread plank top surface
        let m0 = pt_step(u0, p1_d, tread_y + dip);
        let m1 = pt_step(u1, p1_d, tread_y + dip);
        up_quad(&mut b.timber_stairs, t0, t1, m1, m0, tread_c);

        // 3. Back tread plank top surface (slight darkening into rear tread-riser cove)
        let r0 = pt_step(u0, p2_start, tread_y + dip * 0.5);
        let r1 = pt_step(u1, p2_start, tread_y + dip * 0.5);
        let cove_d = (p2_end - 0.045).max(p2_start + 0.04);
        let k0 = pt_step(u0, cove_d, tread_y);
        let k1 = pt_step(u1, cove_d, tread_y);
        let back_c = shade(tread_c, 0.91);
        up_quad(&mut b.timber_stairs, r0, r1, k1, k0, back_c);

        // Inner dusty tread-riser cove strip (strong micro-cavity darkening)
        let e0 = pt_step(u0, p2_end, tread_y);
        let e1 = pt_step(u1, p2_end, tread_y);
        let cove_c = tint(shade(w_step, 0.62), [0.92, 1.00, 0.86]);
        up_quad(&mut b.timber_stairs, k0, k1, e1, e0, cove_c);

        // 4. Riser fascia below nosing: dark shadow band directly under lip + scuffed lower riser
        let r_top_y = tread_y - plank_thick;
        let r_bot_y = tread_y - riser_h;
        let r_mid_y = (r_top_y - 0.025).max(r_bot_y + 0.02);
        let scuff = if bi == 2 { 0.82 } else if bi == 0 || bi == 4 { 0.74 } else { 0.93 };
        let rc_shadow = shade(riser_wood, 0.56 * step_var);
        let rc_body = shade(riser_wood, 0.90 * scuff * step_var);
        let rt0 = pt_step(u0, nosing_proj, r_top_y);
        let rt1 = pt_step(u1, nosing_proj, r_top_y);
        let rm0 = pt_step(u0, nosing_proj, r_mid_y);
        let rm1 = pt_step(u1, nosing_proj, r_mid_y);
        let rb0 = pt_step(u0, nosing_proj, r_bot_y);
        let rb1 = pt_step(u1, nosing_proj, r_bot_y);
        facing_quad(&mut b.timber_stairs, rm0, rm1, rt1, rt0, [-dir[0], 0.0, -dir[1]], rc_shadow);
        facing_quad(&mut b.timber_stairs, rb0, rb1, rm1, rm0, [-dir[0], 0.0, -dir[1]], rc_body);
    }

    // 5. Wind-trapped fallen dry leaves & petals strictly in outer margins and inner cove
    let leaf_count = if hash_u(step_id as i64, 91, 5) < 0.78 { 3 } else { 1 };
    for li in 0..leaf_count {
        let side_sel = hash_u(step_id as i64, li as i64, 71);
        let u_leaf = if side_sel < 0.45 {
            0.03 + 0.13 * hash_u(step_id as i64, li as i64, 73)
        } else if side_sel < 0.90 {
            0.84 + 0.13 * hash_u(step_id as i64, li as i64, 79)
        } else {
            0.20 + 0.60 * hash_u(step_id as i64, li as i64, 83)
        };
        let d_leaf = if side_sel >= 0.90 {
            total_d - 0.035 // trapped in back tread-riser cove
        } else {
            0.05 + (total_d - 0.09) * hash_u(step_id as i64, li as i64, 89)
        };
        let lp = pt_step(u_leaf, d_leaf, tread_y + 0.004);
        let yaw = hash_u(step_id as i64, li as i64, 97) * TAU;
        let r_l = 0.026 + 0.024 * hash_u(step_id as i64, li as i64, 101);
        let lc = match (step_id + li) % 5 {
            0 => srgb_hex(0x8e6b3e), // dry eucalyptus leaf ochre
            1 => srgb_hex(0x6d5034), // dark brown fallen oak leaf
            2 => srgb_hex(0xa8824c), // golden dry leaf
            3 => srgb_hex(0xd68c94), // fallen pink rose petal
            _ => srgb_hex(0x5c4731), // pine needle cluster
        };
        let (c, s) = (yaw.cos(), yaw.sin());
        let p_a = [lp[0] + c * r_l, lp[1], lp[2] + s * r_l];
        let p_b = [lp[0] - s * r_l * 0.55, lp[1] + 0.005, lp[2] + c * r_l * 0.55];
        let p_c = [lp[0] - c * r_l, lp[1], lp[2] - s * r_l];
        let p_d = [lp[0] + s * r_l * 0.55, lp[1] + 0.003, lp[2] - c * r_l * 0.55];
        up_quad(&mut b.blossoms, p_a, p_b, p_c, p_d, lc);
    }

    // 6. Occasional creeping ivy leaf peeking into lower outer edge (photo ref 01)
    if hash_u(step_id as i64, 131, 13) < 0.28 {
        let u_ivy = if hash_u(step_id as i64, 137, 17) < 0.5 { 0.04 } else { 0.96 };
        let ip = pt_step(u_ivy, total_d * 0.65, tread_y + 0.02);
        emit_ivy_sprig(&mut b.foliage, ip, hash_u(step_id as i64, 139, 19) * TAU, 0.14);
    }
}

/// Emit one aged cast-in-place concrete step (lower cliff & upper 72-step Filbert Steps)
/// with 7 mm 45° micro-beveled nosing, 5-zone foot wear, non-periodic spall chips,
/// pale repair patches, darkened inner coves, and riser scuffs.
#[allow(clippy::too_many_arguments)]
fn emit_aged_concrete_step(
    b: &mut Builder,
    center_front: [f64; 2],
    dir: [f64; 2],
    right: [f64; 2],
    hw: f64,
    depth: f64,
    tread_y: f64,
    riser_h: f64,
    step_id: usize,
    moss_right: bool,
) {
    let base_conc = srgb_hex(0xaba9a1); // weathered cool-grey SF concrete (photo ref 08)
    let step_var = 0.95 + 0.10 * hash_u(step_id as i64, 23, 37);
    let c_step = shade(base_conc, step_var);
    let bevel = 0.008;

    const U_BANDS: [f64; 6] = [0.0, 0.13, 0.26, 0.74, 0.87, 1.0];
    let pt_step = |u: f64, d_from_front: f64, y: f64| -> V3 {
        let s = (u * 2.0 - 1.0) * hw;
        [
            center_front[0] + right[0] * s + dir[0] * d_from_front,
            y,
            center_front[1] + right[1] * s + dir[1] * d_from_front,
        ]
    };

    let has_chip = hash_u(step_id as i64, 53, 41) < 0.20;
    let has_patch = hash_u(step_id as i64, 59, 43) < 0.09; // occasional pale concrete patch (photo ref 08)

    for bi in 0..5 {
        let (u0, u1) = (U_BANDS[bi], U_BANDS[bi + 1]);
        let (mut mul, mut t_rgb) = match bi {
            0 => (0.78, [0.94, 1.02, 0.90]), // shaded damp left cheek edge
            4 => if moss_right { (0.68, [0.87, 1.05, 0.82]) } else { (0.78, [0.94, 1.02, 0.90]) },
            1 | 3 => (0.95, [1.0, 1.0, 0.99]),
            _ => (1.09, [1.02, 1.01, 0.98]), // lighter exposed-aggregate walking path
        };
        if has_patch && bi == 2 {
            mul = 1.18;
            t_rgb = [1.02, 1.02, 1.00];
        }
        let tread_c = tint(shade(c_step, mul), t_rgb);
        let chipped = has_chip && bi == 2;
        let chip_in = if chipped { 0.015 } else { 0.0 };
        let nose_c = if chipped { shade(srgb_hex(0xc4c0b6), step_var) } else { shade(tread_c, 1.06) };

        // 45-degree beveled nosing arris
        let b0 = pt_step(u0, chip_in, tread_y - bevel);
        let b1 = pt_step(u1, chip_in, tread_y - bevel);
        let t0 = pt_step(u0, bevel + chip_in, tread_y);
        let t1 = pt_step(u1, bevel + chip_in, tread_y);
        facing_quad(&mut b.concrete_stairs, b0, b1, t1, t0, [-dir[0] * 0.65, 0.76, -dir[1] * 0.65], nose_c);

        // Main tread body + darkened inner tread-riser cove
        let cove_d = (depth - 0.045).max(bevel + 0.05);
        let k0 = pt_step(u0, cove_d, tread_y);
        let k1 = pt_step(u1, cove_d, tread_y);
        let e0 = pt_step(u0, depth, tread_y);
        let e1 = pt_step(u1, depth, tread_y);
        up_quad(&mut b.concrete_stairs, t0, t1, k1, k0, tread_c);
        up_quad(&mut b.concrete_stairs, k0, k1, e1, e0, tint(shade(c_step, 0.68), [0.92, 1.00, 0.88]));

        // Riser face with rubber toe-kick scuffing across center walking line
        let r_bot = tread_y - riser_h - 0.02;
        let r0 = pt_step(u0, chip_in, r_bot);
        let r1 = pt_step(u1, chip_in, r_bot);
        let riser_mul = if bi == 2 { 0.78 } else if bi == 0 || bi == 4 { 0.72 } else { 0.86 };
        facing_quad(&mut b.concrete_stairs, r0, r1, b1, b0, [-dir[0], 0.0, -dir[1]], shade(c_step, riser_mul));
    }

    // Sparse fallen leaf at shaded concrete stair margin
    if hash_u(step_id as i64, 107, 47) < 0.45 {
        let u_l = if moss_right { 0.86 + 0.11 * hash_u(step_id as i64, 3, 53) } else { 0.04 + 0.10 * hash_u(step_id as i64, 3, 53) };
        let lp = pt_step(u_l, depth * 0.75, tread_y + 0.004);
        let r_l = 0.028;
        up_quad(
            &mut b.blossoms,
            [lp[0] - r_l, lp[1], lp[2] - r_l * 0.6],
            [lp[0] + r_l, lp[1], lp[2] - r_l * 0.6],
            [lp[0] + r_l, lp[1] + 0.003, lp[2] + r_l * 0.6],
            [lp[0] - r_l, lp[1], lp[2] + r_l * 0.6],
            srgb_hex(0x9a7841),
        );
    }
}

// ---------------------------------------------------------------------------
// Authentic Filbert Steps Handrail Builders (CaStandards-driven)
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, PartialEq, Eq)]
enum RailStyle {
    /// Lower concrete switchback: double-bar galvanized tubular steel pipe rails.
    LowerPipe,
    /// Lower concrete cliffside piers: galvanized vertical-picket steel safety railing.
    LowerPicket,
    /// Iconic wooden Filbert Steps: square timber posts + 3 horizontal timber guard planks +
    /// chamfered flat top cap + inner continuous galvanized tubular steel grip rail on standoffs.
    WoodenFilbert { sage_green: bool },
    /// Upper 72-step concrete Filbert Steps: stubby square chamfered concrete balustrade posts
    /// carrying two continuous forest-green painted steel tubular rails.
    UpperConcreteGreenPipe,
}

/// Emit handrails along a polyline of 3D points `pts` offset by `side_sign * offset_m`
/// along each segment's right normal, cleanly clipping around any `(center, radius_m)`
/// T-junction openings (e.g., Napier Lane & Darrell Place doorways off Filbert Steps).
#[allow(clippy::too_many_arguments)]
fn emit_railing_run(
    b: &mut Builder,
    pts: &[V3],
    offset_m: f64,
    side_sign: f64,
    style: RailStyle,
    openings: &[([f64; 2], f64)],
    std: &StairStandards,
    ground: &dyn Fn(f64, f64) -> f64,
) {
    if pts.len() < 2 {
        return;
    }
    let galv = srgb_hex(0x9fa6ab); // weathered galvanized steel pipe
    let green_pipe = srgb_hex(0x2e4b3c); // classic SF forest-green painted handrail (photo ref 08)
    let conc_post = srgb_hex(0xb2b0a8); // cast-concrete balustrade post (photo ref 08)
    let timber_natural = srgb_hex(0x827564); // weathered silver-brown redwood railing (photo ref 01)
    let timber_sage = srgb_hex(0x6c7c69); // muted sage-green painted garden timber rail
    let h_grip = std.handrail_height;
    let h_guard = std.guard_height;
    let r_pipe = std.handrail_diam * 0.5;

    for seg in pts.windows(2) {
        let (raw_a, raw_c) = (seg[0], seg[1]);
        let full_dx = raw_c[0] - raw_a[0];
        let full_dz = raw_c[2] - raw_a[2];
        let full_len = full_dx.hypot(full_dz);
        if full_len < 0.25 {
            continue;
        }
        // Clip segment [0, 1] outside all T-junction opening discs
        let mut spans: Vec<(f64, f64)> = vec![(0.0, 1.0)];
        for &(oc, orad) in openings {
            let mut next = Vec::new();
            for (t0, t1) in spans {
                let p0x = raw_a[0] + full_dx * t0 - oc[0];
                let p0z = raw_a[2] + full_dz * t0 - oc[1];
                let dtx = full_dx * (t1 - t0);
                let dtz = full_dz * (t1 - t0);
                let qa = dtx * dtx + dtz * dtz;
                if qa < 1e-10 {
                    continue;
                }
                let qb = 2.0 * (p0x * dtx + p0z * dtz);
                let qc = p0x * p0x + p0z * p0z - orad * orad;
                let disc = qb * qb - 4.0 * qa * qc;
                if disc <= 0.0 {
                    next.push((t0, t1));
                } else {
                    let sq = disc.sqrt();
                    let r0 = ((-qb - sq) / (2.0 * qa)).clamp(0.0, 1.0);
                    let r1 = ((-qb + sq) / (2.0 * qa)).clamp(0.0, 1.0);
                    if r0 > 0.02 {
                        next.push((t0, t0 + (t1 - t0) * r0));
                    }
                    if r1 < 0.98 {
                        next.push((t0 + (t1 - t0) * r1, t1));
                    }
                }
            }
            spans = next;
        }

        for (t0, t1) in spans {
            let a = lerp3(raw_a, raw_c, t0);
            let c = lerp3(raw_a, raw_c, t1);
            let dx = c[0] - a[0];
            let dz = c[2] - a[2];
            let len = dx.hypot(dz);
            if len < 0.25 {
                continue;
            }
            let dir = [dx / len, dz / len];
            let right = [-dir[1], dir[0]];
            let off = [right[0] * offset_m * side_sign, right[1] * offset_m * side_sign];
            let p0 = [a[0] + off[0], a[1], a[2] + off[1]];
            let p1 = [c[0] + off[0], c[1], c[2] + off[1]];

            // Barrier collision plane along railing
            push_barrier_quad(
                &mut b.barrier_faces,
                [p0[0], p0[1], p0[2]],
                [p1[0], p1[1], p1[2]],
                [p1[0], p1[1] + h_guard, p1[2]],
                [p0[0], p0[1] + h_guard, p0[2]],
            );

            match style {
                RailStyle::LowerPipe => {
                    let top0 = [p0[0], p0[1] + h_grip, p0[2]];
                    let top1 = [p1[0], p1[1] + h_grip, p1[2]];
                    let mid0 = [p0[0], p0[1] + h_grip * 0.52, p0[2]];
                    let mid1 = [p1[0], p1[1] + h_grip * 0.52, p1[2]];
                    cylinder_seg(&mut b.metal_rails, top0, top1, r_pipe, r_pipe, 6, galv);
                    cylinder_seg(&mut b.metal_rails, mid0, mid1, r_pipe * 0.85, r_pipe * 0.85, 6, shade(galv, 0.92));
                    let n_posts = (len / 1.8).ceil().max(1.0) as usize;
                    for k in 0..=n_posts {
                        let t = k as f64 / n_posts as f64;
                        let bp = lerp3(p0, p1, t);
                        cylinder_seg(&mut b.metal_rails, [bp[0], bp[1] - 0.12, bp[2]], [bp[0], bp[1] + h_grip, bp[2]], r_pipe * 0.9, r_pipe * 0.9, 6, shade(galv, 0.90));
                    }
                }
                RailStyle::LowerPicket => {
                    let top0 = [p0[0], p0[1] + h_guard, p0[2]];
                    let top1 = [p1[0], p1[1] + h_guard, p1[2]];
                    let grip0 = [p0[0] - right[0] * 0.06 * side_sign, p0[1] + h_grip, p0[2] - right[1] * 0.06 * side_sign];
                    let grip1 = [p1[0] - right[0] * 0.06 * side_sign, p1[1] + h_grip, p1[2] - right[1] * 0.06 * side_sign];
                    let bot0 = [p0[0], p0[1] + 0.14, p0[2]];
                    let bot1 = [p1[0], p1[1] + 0.14, p1[2]];
                    b.metal_rails.beam(top0, top1, 0.048, 0.048, galv);
                    b.metal_rails.beam(bot0, bot1, 0.042, 0.038, shade(galv, 0.90));
                    cylinder_seg(&mut b.metal_rails, grip0, grip1, r_pipe * 0.88, r_pipe * 0.88, 6, shade(galv, 1.04));
                    let n_posts = (len / 1.9).ceil().max(1.0) as usize;
                    for k in 0..=n_posts {
                        let bp = lerp3(p0, p1, k as f64 / n_posts as f64);
                        b.metal_rails.beam([bp[0], bp[1] - 0.18, bp[2]], [bp[0], bp[1] + h_guard + 0.02, bp[2]], 0.056, 0.056, shade(galv, 0.88));
                    }
                    let n_pickets = (len / 0.16).floor().max(1.0) as usize;
                    for k in 1..n_pickets {
                        let t = k as f64 / n_pickets as f64;
                        let pb = lerp3(bot0, bot1, t);
                        let pt = lerp3(top0, top1, t);
                        b.metal_rails.beam(pb, pt, 0.018, 0.018, shade(galv, 0.92));
                    }
                }
                RailStyle::WoodenFilbert { sage_green } => {
                    let wood_c = if sage_green { timber_sage } else { timber_natural };
                    let cap_c = shade(wood_c, 1.12);
                    let n_posts = (len / 1.75).ceil().max(1.0) as usize;
                    for k in 0..=n_posts {
                        let bp = lerp3(p0, p1, k as f64 / n_posts as f64);
                        let g_p = ground(bp[0], bp[2]);
                        let post_bot = (bp[1] - 0.55).min(g_p - 0.50);
                        b.redwood_rails.box_(
                            bp[0],
                            bp[2],
                            post_bot,
                            bp[1] + h_guard - 0.02,
                            0.052,
                            0.052,
                            dir[1].atan2(dir[0]),
                            shade(wood_c, 0.88),
                            ALL,
                        );
                    }
                    let cap0 = [p0[0], p0[1] + h_guard, p0[2]];
                    let cap1 = [p1[0], p1[1] + h_guard, p1[2]];
                    b.redwood_rails.beam(cap0, cap1, 0.115, 0.042, cap_c);
                    let in_off = [-right[0] * 0.048 * side_sign, -right[1] * 0.048 * side_sign];
                    for &frac in &[0.24_f64, 0.52, 0.78] {
                        let r0 = [p0[0] + in_off[0], p0[1] + h_guard * frac, p0[2] + in_off[1]];
                        let r1 = [p1[0] + in_off[0], p1[1] + h_guard * frac, p1[2] + in_off[1]];
                        let plank_tone = 0.88 + 0.08 * frac;
                        b.redwood_rails.beam(r0, r1, 0.032, 0.125, shade(wood_c, plank_tone));
                    }
                    let grip_in = [-right[0] * 0.095 * side_sign, -right[1] * 0.095 * side_sign];
                    let g0 = [p0[0] + grip_in[0], p0[1] + h_grip, p0[2] + grip_in[1]];
                    let g1 = [p1[0] + grip_in[0], p1[1] + h_grip, p1[2] + grip_in[1]];
                    cylinder_seg(&mut b.metal_rails, g0, g1, r_pipe * 0.85, r_pipe * 0.85, 6, galv);
                    for k in 0..=n_posts {
                        let t = k as f64 / n_posts as f64;
                        let bp = lerp3(p0, p1, t);
                        let gp = lerp3(g0, g1, t);
                        b.redwood_rails.beam([bp[0], gp[1] - 0.02, bp[2]], [gp[0], gp[1] - 0.02, gp[2]], 0.045, 0.045, shade(wood_c, 0.82));
                    }
                }
                RailStyle::UpperConcreteGreenPipe => {
                    let n_posts = (len / 2.35).ceil().max(1.0) as usize;
                    let yaw = dir[1].atan2(dir[0]);
                    for k in 0..=n_posts {
                        let bp = lerp3(p0, p1, k as f64 / n_posts as f64);
                        let post_h = h_grip + 0.08;
                        b.concrete_stairs.box_(bp[0], bp[2], bp[1] - 0.25, bp[1] + post_h, 0.105, 0.105, yaw, conc_post, ALL);
                        b.concrete_stairs.box_(bp[0], bp[2], bp[1] + post_h, bp[1] + post_h + 0.028, 0.088, 0.088, yaw, shade(conc_post, 1.07), ALL);
                    }
                    let in_off = [-right[0] * 0.06 * side_sign, -right[1] * 0.06 * side_sign];
                    let top0 = [p0[0] + in_off[0], p0[1] + h_grip, p0[2] + in_off[1]];
                    let top1 = [p1[0] + in_off[0], p1[1] + h_grip, p1[2] + in_off[1]];
                    let mid0 = [p0[0] + in_off[0], p0[1] + h_grip * 0.50, p0[2] + in_off[1]];
                    let mid1 = [p1[0] + in_off[0], p1[1] + h_grip * 0.50, p1[2] + in_off[1]];
                    cylinder_seg(&mut b.metal_rails, top0, top1, r_pipe, r_pipe, 6, green_pipe);
                    cylinder_seg(&mut b.metal_rails, mid0, mid1, r_pipe * 0.85, r_pipe * 0.85, 6, shade(green_pipe, 0.90));
                }
            }
        }
    }

    // Horizontal handrail end extensions (CBC 11B-505.10: >= 0.305 m) unless start is inside an opening
    if let (Some(&first), Some(&second)) = (pts.first(), pts.get(1)) {
        let blocked = openings.iter().any(|&(oc, orad)| dist2([first[0], first[2]], oc) < orad + 0.25);
        if !blocked {
            let len = (second[0] - first[0]).hypot(second[2] - first[2]).max(1e-6);
            let dir = [(second[0] - first[0]) / len, (second[2] - first[2]) / len];
            let right = [-dir[1], dir[0]];
            let ext = std.handrail_ext_min;
            let p_base = [
                first[0] + right[0] * (offset_m - 0.08) * side_sign,
                first[1] + h_grip,
                first[2] + right[1] * (offset_m - 0.08) * side_sign,
            ];
            let p_ext = [p_base[0] - dir[0] * ext, p_base[1], p_base[2] - dir[1] * ext];
            let c = if style == RailStyle::UpperConcreteGreenPipe { green_pipe } else { galv };
            cylinder_seg(&mut b.metal_rails, p_base, p_ext, r_pipe * 0.85, r_pipe * 0.85, 6, c);
        }
    }
}

/// Iteratively lifts polyline vertex heights so straight chords between consecutive
/// nodes clear any convex terrain humps by at least `clear_m` across `hw + pad_w`.
fn lift_nodes_for_convex_terrain(
    pts: &[[f64; 2]],
    node_y: &mut [f64],
    half_span_w: f64,
    clear_m: f64,
    ground: &dyn Fn(f64, f64) -> f64,
) {
    for _ in 0..4 {
        let mut lifted = false;
        for seg_i in 0..pts.len().saturating_sub(1) {
            let (a, c) = (pts[seg_i], pts[seg_i + 1]);
            let seg_len = dist2(a, c);
            if seg_len < 0.25 {
                continue;
            }
            let dir = [(c[0] - a[0]) / seg_len, (c[1] - a[1]) / seg_len];
            let right = [-dir[1], dir[0]];
            let n_chk = (seg_len / 0.55).ceil().max(2.0) as usize;
            let mut max_ex = 0.0_f64;
            for k in 0..=n_chk {
                let t = k as f64 / n_chk as f64;
                let p = lerp2(a, c, t);
                let (_, hi) = ground_band(ground, p, right, half_span_w);
                let y_chord = node_y[seg_i] + (node_y[seg_i + 1] - node_y[seg_i]) * t;
                max_ex = max_ex.max(hi + clear_m - y_chord);
            }
            if max_ex > 1e-4 {
                node_y[seg_i] += max_ex;
                node_y[seg_i + 1] += max_ex;
                lifted = true;
            }
        }
        if !lifted {
            break;
        }
    }
}

// ---------------------------------------------------------------------------
// Continuous Multi-Flight Stairway Builders (Ground-Conformant, Zero Floating)
// ---------------------------------------------------------------------------

/// Build a wooden plank stairway along surveyed 1:1 polyline `raw_pts`, automatically
/// breaking flights whenever vertical rise approaches `std.flight_rise_max` (3.658 m)
/// with level wooden plank rest landings (`>= std.landing_depth_min`), heavy notched
/// timber stringers, deeply grounded vertical timber pier posts, and iconic Filbert
/// timber + galvanized-steel handrails.
#[allow(clippy::too_many_arguments)]
fn build_wooden_stair_run(
    b: &mut Builder,
    raw_pts: &[[f64; 2]],
    width_m: f64,
    sage_green_rails: bool,
    right_openings: &[([f64; 2], f64)],
    left_openings: &[([f64; 2], f64)],
    std: &StairStandards,
    ground: &dyn Fn(f64, f64) -> f64,
    step_counter: &mut usize,
) {
    let hw = width_m * 0.5;
    let stringer_c = srgb_hex(0x635547);
    let post_c = srgb_hex(0x584b3e);
    let rail_style = RailStyle::WoodenFilbert { sage_green: sage_green_rails };
    let mut rail_line: Vec<V3> = Vec::new();

    // Precompute ground-conforming vertex heights along the run, then lift chords over convex humps.
    let pts: Vec<[f64; 2]> = raw_pts.iter().map(|&p| plan(p)).collect();
    let mut node_y: Vec<f64> = Vec::with_capacity(pts.len());
    for i in 0..pts.len() {
        let dir = if i + 1 < pts.len() {
            let l = dist2(pts[i], pts[i + 1]).max(1e-6);
            [(pts[i + 1][0] - pts[i][0]) / l, (pts[i + 1][1] - pts[i][1]) / l]
        } else {
            let l = dist2(pts[i - 1], pts[i]).max(1e-6);
            [(pts[i][0] - pts[i - 1][0]) / l, (pts[i][1] - pts[i - 1][1]) / l]
        };
        let right = [-dir[1], dir[0]];
        let (_, hi) = ground_band(ground, pts[i], right, hw + 0.25);
        node_y.push(hi + 0.42);
    }
    lift_nodes_for_convex_terrain(&pts, &mut node_y, hw + 0.25, 0.38, ground);

    for seg_i in 0..pts.len() - 1 {
        let a = pts[seg_i];
        let c = pts[seg_i + 1];
        let seg_len = dist2(a, c);
        if seg_len < 0.3 {
            continue;
        }
        let dir = [(c[0] - a[0]) / seg_len, (c[1] - a[1]) / seg_len];
        let right = [-dir[1], dir[0]];
        let y0 = node_y[seg_i];
        let y1 = node_y[seg_i + 1];

        // Sample intermediate ground clearance so the stair profile stays comfortably above any ridge
        let n_sub = (seg_len / 2.2).ceil().max(1.0) as usize;
        let mut prof: Vec<(f64, f64)> = Vec::with_capacity(n_sub + 1);
        for k in 0..=n_sub {
            let t = k as f64 / n_sub as f64;
            let p = lerp2(a, c, t);
            let (_, hi) = ground_band(ground, p, right, hw + 0.12);
            let y_lin = y0 + (y1 - y0) * t;
            prof.push((t * seg_len, y_lin.max(hi + 0.32)));
        }
        // Keep endpoints pinned to `node_y` so segments join flush without vertical jumps
        prof[0].1 = y0;
        if let Some(last) = prof.last_mut() {
            last.1 = y1;
        }

        // Smooth monotonic profile if overall climbing (avoid accidental dips on humps)
        let climbing = y1 >= y0;
        let total_rise = (y1 - y0).abs();

        // Divide long climbs into CBC-compliant flights separated by level landings
        let n_flights = if total_rise > std.flight_rise_max * 0.92 {
            (total_rise / (std.flight_rise_max * 0.88)).ceil() as usize
        } else {
            1
        };
        let landing_len = if n_flights > 1 { std.landing_depth_min.max(1.45) } else { 0.0 };
        let usable_len = (seg_len - landing_len * (n_flights.saturating_sub(1)) as f64).max(seg_len * 0.55);
        let flight_len = usable_len / n_flights as f64;

        let sample_prof_y = |s: f64| -> f64 {
            let s = s.clamp(0.0, seg_len);
            for w in prof.windows(2) {
                if s <= w[1].0 + 1e-6 {
                    let t = ((s - w[0].0) / (w[1].0 - w[0].0).max(1e-6)).clamp(0.0, 1.0);
                    return w[0].1 + (w[1].1 - w[0].1) * t;
                }
            }
            y1
        };

        let mut cursor = 0.0;
        let mut cur_y = y0;
        for fi in 0..n_flights {
            let s_start = cursor;
            let s_end = if fi + 1 == n_flights { seg_len } else { (cursor + flight_len).min(seg_len) };
            let f_len = (s_end - s_start).max(0.2);
            let fy0 = cur_y;
            let fy1 = if fi + 1 == n_flights {
                y1
            } else {
                let l_end_est = (s_end + landing_len).min(seg_len);
                let target = y0 + (y1 - y0) * ((fi + 1) as f64 / n_flights as f64);
                let cleared = target.max(sample_prof_y(s_end)).max(sample_prof_y(l_end_est));
                if climbing { cleared.min(y1) } else { cleared }
            };
            let f_rise = (fy1 - fy0).abs();

            // Emit steps if sloped enough, else a level plank boardwalk deck
            if f_rise > std.riser_min * 1.4 {
                let target_riser = 0.162_f64.clamp(std.riser_min, std.riser_max);
                let n_by_rise = (f_rise / target_riser).round() as usize;
                let n_max_by_tread = (f_len / (std.tread_min * 0.92)).floor().max(2.0) as usize;
                let n_steps = n_by_rise.clamp(2, n_max_by_tread.max(2));
                let step_d = f_len / n_steps as f64;
                let step_r = (fy1 - fy0) / n_steps as f64;

                for k in 0..n_steps {
                    let s0 = s_start + k as f64 * step_d;
                    let tread_y = if climbing { fy0 + (k + 1) as f64 * step_r } else { fy0 + k as f64 * step_r };
                    let p_front = [a[0] + dir[0] * s0, a[1] + dir[1] * s0];
                    let (step_dir, step_right) = if climbing {
                        (dir, right)
                    } else {
                        ([-dir[0], -dir[1]], [-right[0], -right[1]])
                    };
                    let front_pos = if climbing {
                        p_front
                    } else {
                        [a[0] + dir[0] * (s0 + step_d), a[1] + dir[1] * (s0 + step_d)]
                    };
                    emit_aged_wooden_step(
                        b,
                        front_pos,
                        step_dir,
                        step_right,
                        hw,
                        step_d,
                        tread_y,
                        step_r.abs().max(std.riser_min),
                        std.nosing_proj,
                        *step_counter,
                    );
                    *step_counter += 1;
                }
            } else {
                // Nearly level wooden boardwalk segment (multi-plank longitudinal deck!)
                emit_wooden_boardwalk_span(
                    b,
                    [a[0] + dir[0] * s_start, a[1] + dir[1] * s_start],
                    [a[0] + dir[0] * s_end, a[1] + dir[1] * s_end],
                    fy0,
                    fy1,
                    width_m,
                    ground,
                );
            }

            // Heavy timber side stringers & center carriage beam + grounded vertical pier posts
            let p_st0 = [a[0] + dir[0] * s_start, a[1] + dir[1] * s_start];
            let p_st1 = [a[0] + dir[0] * s_end, a[1] + dir[1] * s_end];
            for &sx in &[-hw - 0.04, 0.0, hw + 0.04] {
                let b0 = [p_st0[0] + right[0] * sx, fy0 - 0.16, p_st0[1] + right[1] * sx];
                let b1 = [p_st1[0] + right[0] * sx, fy1 - 0.16, p_st1[1] + right[1] * sx];
                let w_str = if sx.abs() > 0.1 { 0.11 } else { 0.09 };
                b.redwood_rails.beam(b0, b1, w_str, 0.28, stringer_c);
            }
            // Grounded timber pier posts & cross-bents every ~2.6 m extending deep into the hillside
            let n_bents = (f_len / 2.6).ceil().max(1.0) as usize;
            for bi in 0..=n_bents {
                let t = bi as f64 / n_bents as f64;
                let s_b = s_start + t * f_len;
                let pc = [a[0] + dir[0] * s_b, a[1] + dir[1] * s_b];
                let yb = fy0 + (fy1 - fy0) * t;
                let (lo_g, _) = ground_band(ground, pc, right, hw + 0.2);
                let foot_y = lo_g - 1.65;
                for &side in &[-1.0_f64, 1.0] {
                    let px = pc[0] + right[0] * (hw + 0.02) * side;
                    let pz = pc[1] + right[1] * (hw + 0.02) * side;
                    b.redwood_rails.box_(px, pz, foot_y, yb - 0.06, 0.065, 0.065, dir[1].atan2(dir[0]), post_c, ALL);
                }
                // Cross-ledger beam linking left & right piers under the stringers
                b.redwood_rails.beam(
                    [pc[0] - right[0] * (hw + 0.08), yb - 0.30, pc[1] - right[1] * (hw + 0.08)],
                    [pc[0] + right[0] * (hw + 0.08), yb - 0.30, pc[1] + right[1] * (hw + 0.08)],
                    0.10,
                    0.16,
                    shade(post_c, 0.92),
                );
            }

            // Walkable collision ramp quad spanning this flight cleanly
            let qa = [p_st0[0] - right[0] * hw, fy0, p_st0[1] - right[1] * hw];
            let qb = [p_st0[0] + right[0] * hw, fy0, p_st0[1] + right[1] * hw];
            let qc = [p_st1[0] + right[0] * hw, fy1, p_st1[1] + right[1] * hw];
            let qd = [p_st1[0] - right[0] * hw, fy1, p_st1[1] - right[1] * hw];
            push_walk_quad(&mut b.walk_faces, qa, qb, qc, qd);

            if rail_line.is_empty() {
                rail_line.push([p_st0[0], fy0, p_st0[1]]);
            }
            rail_line.push([p_st1[0], fy1, p_st1[1]]);

            // Level intermediate wooden rest landing between flights
            if fi + 1 < n_flights {
                let l_start = s_end;
                let l_end = (s_end + landing_len).min(seg_len);
                let pl0 = [a[0] + dir[0] * l_start, a[1] + dir[1] * l_start];
                let pl1 = [a[0] + dir[0] * l_end, a[1] + dir[1] * l_end];
                emit_wooden_boardwalk_span(b, pl0, pl1, fy1, fy1, width_m + 0.20, ground);
                rail_line.push([pl1[0], fy1, pl1[1]]);
                cursor = l_end;
                cur_y = fy1;
            } else {
                cursor = s_end;
                cur_y = fy1;
            }
        }
    }

    // Emit authentic Filbert wooden + steel grip handrails along both edges (open at T-junctions)
    let right_op_w: Vec<([f64; 2], f64)> = right_openings.iter().map(|&(p, r)| (plan(p), r)).collect();
    let left_op_w: Vec<([f64; 2], f64)> = left_openings.iter().map(|&(p, r)| (plan(p), r)).collect();
    emit_railing_run(b, &rail_line, hw + 0.05, 1.0, rail_style, &right_op_w, std, ground);
    emit_railing_run(b, &rail_line, hw + 0.05, -1.0, rail_style, &left_op_w, std, ground);
}

/// Emit a weathered longitudinal multi-plank wooden boardwalk span (Napier Lane,
/// wooden landings, and Grace Marchant Garden dogleg, matching photo ref 01).
fn emit_wooden_boardwalk_span(
    b: &mut Builder,
    p0: [f64; 2],
    p1: [f64; 2],
    y0: f64,
    y1: f64,
    width_m: f64,
    ground: &dyn Fn(f64, f64) -> f64,
) {
    let len = dist2(p0, p1);
    if len < 0.15 {
        return;
    }
    let dir = [(p1[0] - p0[0]) / len, (p1[1] - p0[1]) / len];
    let right = [-dir[1], dir[0]];
    let hw = width_m * 0.5;
    let n_planks = ((width_m / 0.21).round() as usize).clamp(5, 12);
    let pitch = width_m / n_planks as f64;
    let gap = 0.011;
    let thick = 0.045;
    let base_wood = srgb_hex(0x827769); // weathered silver-grey Napier Lane planks
    let joist_c = srgb_hex(0x55493d);

    for pi in 0..n_planks {
        let s0 = -hw + pi as f64 * pitch + gap * 0.5;
        let s1 = -hw + (pi + 1) as f64 * pitch - gap * 0.5;
        let u_mid = (pi as f64 + 0.5) / n_planks as f64;
        // Center desire line bleached lighter; outer boards damp mossy darker
        let wear = if !(0.16..=0.84).contains(&u_mid) {
            0.76
        } else if (0.30..=0.70).contains(&u_mid) {
            1.10
        } else {
            0.96
        };
        let p_var = 0.94 + 0.12 * hash_u(pi as i64, (p0[0] * 10.0) as i64, 61);
        let col = shade(base_wood, wear * p_var);

        let a0 = [p0[0] + right[0] * s0, y0, p0[1] + right[1] * s0];
        let b0 = [p0[0] + right[0] * s1, y0, p0[1] + right[1] * s1];
        let c0 = [p1[0] + right[0] * s1, y1, p1[1] + right[1] * s1];
        let d0 = [p1[0] + right[0] * s0, y1, p1[1] + right[1] * s0];
        up_quad(&mut b.timber_stairs, a0, b0, c0, d0, col);
        // Side plank edges for crisp gap shadow depth
        if pi == 0 {
            facing_quad(
                &mut b.timber_stairs,
                [a0[0], y0 - thick, a0[2]],
                [d0[0], y1 - thick, d0[2]],
                d0,
                a0,
                [-right[0], 0.0, -right[1]],
                shade(col, 0.78),
            );
        }
        if pi + 1 == n_planks {
            facing_quad(
                &mut b.timber_stairs,
                [c0[0], y1 - thick, c0[2]],
                [b0[0], y0 - thick, b0[2]],
                b0,
                c0,
                [right[0], 0.0, right[1]],
                shade(col, 0.78),
            );
        }
    }

    // Dark recessed shadow sub-deck beneath plank gaps so gaps read crisp, never seeing sky
    let sub_c = srgb_hex(0x2c251d);
    up_quad(
        &mut b.redwood_rails,
        [p0[0] - right[0] * (hw - 0.02), y0 - thick, p0[1] - right[1] * (hw - 0.02)],
        [p0[0] + right[0] * (hw - 0.02), y0 - thick, p0[1] + right[1] * (hw - 0.02)],
        [p1[0] + right[0] * (hw - 0.02), y1 - thick, p1[1] + right[1] * (hw - 0.02)],
        [p1[0] - right[0] * (hw - 0.02), y1 - thick, p1[1] - right[1] * (hw - 0.02)],
        sub_c,
    );

    // Side edge stringers & grounded support posts extending deep into hillside
    for &side in &[-1.0_f64, 1.0] {
        b.redwood_rails.beam(
            [p0[0] + right[0] * hw * side, y0 - 0.14, p0[1] + right[1] * hw * side],
            [p1[0] + right[0] * hw * side, y1 - 0.14, p1[1] + right[1] * hw * side],
            0.09,
            0.22,
            joist_c,
        );
    }
    let n_bents = (len / 2.4).ceil().max(1.0) as usize;
    for k in 0..=n_bents {
        let t = k as f64 / n_bents as f64;
        let pc = lerp2(p0, p1, t);
        let yb = y0 + (y1 - y0) * t;
        let (lo_g, _) = ground_band(ground, pc, right, hw + 0.2);
        let foot_y = lo_g - 1.6;
        for &side in &[-1.0_f64, 1.0] {
            b.redwood_rails.box_(
                pc[0] + right[0] * (hw - 0.04) * side,
                pc[1] + right[1] * (hw - 0.04) * side,
                foot_y,
                yb - 0.04,
                0.06,
                0.06,
                dir[1].atan2(dir[0]),
                joist_c,
                ALL,
            );
        }
    }

    push_walk_quad(
        &mut b.walk_faces,
        [p0[0] - right[0] * hw, y0, p0[1] - right[1] * hw],
        [p0[0] + right[0] * hw, y0, p0[1] + right[1] * hw],
        [p1[0] + right[0] * hw, y1, p1[1] + right[1] * hw],
        [p1[0] - right[0] * hw, y1, p1[1] - right[1] * hw],
    );
}

/// Build a cast-in-place concrete stairway along surveyed 1:1 polyline `raw_pts`,
/// with stepped cast-concrete cheek walls deeply embedded into the cliff/slope,
/// intermediate concrete landings, micro-beveled worn concrete steps, and specified
/// handrails (`LowerPipe`, `LowerPicket`, or `UpperConcreteGreenPipe`).
#[allow(clippy::too_many_arguments)]
fn build_concrete_stair_run(
    b: &mut Builder,
    raw_pts: &[[f64; 2]],
    width_m: f64,
    clear_m: f64,
    rail_left: RailStyle,
    rail_right: Option<RailStyle>,
    center_pipe_rail: bool,
    moss_right: bool,
    elevated_piers: bool,
    std: &StairStandards,
    ground: &dyn Fn(f64, f64) -> f64,
    step_counter: &mut usize,
) {
    let hw = width_m * 0.5;
    let cheek_w = 0.22;
    let cheek_col = srgb_hex(0xa2a4a1);
    let pier_col = srgb_hex(0x8e8d87);
    let landing_col = srgb_hex(0xb0aea6);
    let pts: Vec<[f64; 2]> = raw_pts.iter().map(|&p| plan(p)).collect();
    if pts.len() < 2 {
        return;
    }

    let mut node_y: Vec<f64> = Vec::with_capacity(pts.len());
    for i in 0..pts.len() {
        let dir = if i + 1 < pts.len() {
            let l = dist2(pts[i], pts[i + 1]).max(1e-6);
            [(pts[i + 1][0] - pts[i][0]) / l, (pts[i + 1][1] - pts[i][1]) / l]
        } else {
            let l = dist2(pts[i - 1], pts[i]).max(1e-6);
            [(pts[i][0] - pts[i - 1][0]) / l, (pts[i][1] - pts[i - 1][1]) / l]
        };
        let right = [-dir[1], dir[0]];
        let (_, hi) = ground_band(ground, pts[i], right, hw + cheek_w + 0.25);
        node_y.push(hi + clear_m);
    }
    lift_nodes_for_convex_terrain(&pts, &mut node_y, hw + cheek_w + 0.25, clear_m, ground);

    let mut rail_line: Vec<V3> = Vec::new();
    for seg_i in 0..pts.len() - 1 {
        let a = pts[seg_i];
        let c = pts[seg_i + 1];
        let seg_len = dist2(a, c);
        if seg_len < 0.25 {
            continue;
        }
        let dir = [(c[0] - a[0]) / seg_len, (c[1] - a[1]) / seg_len];
        let right = [-dir[1], dir[0]];
        let y0 = node_y[seg_i];
        let y1 = node_y[seg_i + 1];

        // Ensure intermediate terrain ridges don't pierce the flight (dense 0.6 m profile)
        let n_sub = (seg_len / 0.6).ceil().max(2.0) as usize;
        let mut prof: Vec<(f64, f64)> = Vec::with_capacity(n_sub + 1);
        for k in 0..=n_sub {
            let t = k as f64 / n_sub as f64;
            let p = lerp2(a, c, t);
            let (_, hi) = ground_band(ground, p, right, hw + cheek_w + 0.25);
            let y_lin = y0 + (y1 - y0) * t;
            prof.push((t * seg_len, y_lin.max(hi + clear_m)));
        }
        prof[0].1 = y0;
        if let Some(last) = prof.last_mut() {
            last.1 = y1;
        }

        let sample_y = |s: f64| -> f64 {
            let s = s.clamp(0.0, seg_len);
            for w in prof.windows(2) {
                if s <= w[1].0 + 1e-6 {
                    let t = ((s - w[0].0) / (w[1].0 - w[0].0).max(1e-6)).clamp(0.0, 1.0);
                    return w[0].1 + (w[1].1 - w[0].1) * t;
                }
            }
            y1
        };

        let climbing = y1 >= y0;
        let total_rise = (y1 - y0).abs();
        let n_flights = if total_rise > std.flight_rise_max * 0.95 && seg_len > 6.0 {
            (total_rise / (std.flight_rise_max * 0.92)).ceil() as usize
        } else {
            1
        };
        let land_d = if n_flights > 1 { std.landing_depth_min.max(1.35) } else { 0.0 };
        let usable = (seg_len - land_d * n_flights.saturating_sub(1) as f64).max(seg_len * 0.55);
        let f_len = usable / n_flights as f64;
        let mut cursor = 0.0;
        let mut cur_y = y0;

        for fi in 0..n_flights {
            let s0 = cursor;
            let s1 = if fi + 1 == n_flights { seg_len } else { (cursor + f_len).min(seg_len) };
            let span = (s1 - s0).max(0.2);
            let fy0 = cur_y;
            let fy1 = if fi + 1 == n_flights {
                y1
            } else {
                let l1_est = (s1 + land_d).min(seg_len);
                let target = y0 + (y1 - y0) * ((fi + 1) as f64 / n_flights as f64);
                let cleared = target.max(sample_y(s1)).max(sample_y(l1_est));
                if climbing { cleared.min(y1) } else { cleared }
            };
            let frise = (fy1 - fy0).abs();
            let p_s0 = [a[0] + dir[0] * s0, a[1] + dir[1] * s0];
            let p_s1 = [a[0] + dir[0] * s1, a[1] + dir[1] * s1];

            if frise > std.riser_min * 1.4 {
                let target_r = 0.168_f64.clamp(std.riser_min, std.riser_max);
                let n_by_rise = (frise / target_r).round() as usize;
                let n_max_tread = (span / (std.tread_min * 0.85)).floor().max(2.0) as usize;
                let n_steps = n_by_rise.clamp(2, n_max_tread.max(2));
                let step_d = span / n_steps as f64;
                let step_r = (fy1 - fy0) / n_steps as f64;

                for k in 0..n_steps {
                    let sk = s0 + k as f64 * step_d;
                    let tread_y = if climbing { fy0 + (k + 1) as f64 * step_r } else { fy0 + k as f64 * step_r };
                    let (sd, sr, front_p) = if climbing {
                        (dir, right, [a[0] + dir[0] * sk, a[1] + dir[1] * sk])
                    } else {
                        ([-dir[0], -dir[1]], [-right[0], -right[1]], [a[0] + dir[0] * (sk + step_d), a[1] + dir[1] * (sk + step_d)])
                    };
                    emit_aged_concrete_step(
                        b,
                        front_p,
                        sd,
                        sr,
                        hw,
                        step_d,
                        tread_y,
                        step_r.abs().max(std.riser_min),
                        *step_counter,
                        moss_right,
                    );
                    *step_counter += 1;
                }
            } else {
                // Level poured-concrete slab walk / landing
                up_quad(
                    &mut b.concrete_stairs,
                    [p_s0[0] - right[0] * hw, fy0, p_s0[1] - right[1] * hw],
                    [p_s0[0] + right[0] * hw, fy0, p_s0[1] + right[1] * hw],
                    [p_s1[0] + right[0] * hw, fy1, p_s1[1] + right[1] * hw],
                    [p_s1[0] - right[0] * hw, fy1, p_s1[1] - right[1] * hw],
                    landing_col,
                );
            }

            // Deeply grounded concrete cheek walls & substructure (ZERO floating on steep cliffs!)
            let (lo0, _) = ground_band(ground, p_s0, right, hw + cheek_w + 0.25);
            let (lo1, _) = ground_band(ground, p_s1, right, hw + cheek_w + 0.25);
            let bot0 = lo0.min(fy0) - 2.8;
            let bot1 = lo1.min(fy1) - 2.8;
            let cheek_lift = std.curb_height * 0.9;

            // Solid structural concrete carriage slab beneath treads so undersides never float hollow
            wall_seg(
                &mut b.concrete_stairs,
                p_s0,
                p_s1,
                width_m + cheek_w * 0.4,
                if elevated_piers { fy0 - 0.42 } else { bot0 },
                fy0 - 0.04,
                if elevated_piers { fy1 - 0.42 } else { bot1 },
                fy1 - 0.04,
                shade(pier_col, 0.88),
            );
            for &side in &[-1.0_f64, 1.0] {
                let c0 = [p_s0[0] + right[0] * (hw + cheek_w * 0.5) * side, p_s0[1] + right[1] * (hw + cheek_w * 0.5) * side];
                let c1 = [p_s1[0] + right[0] * (hw + cheek_w * 0.5) * side, p_s1[1] + right[1] * (hw + cheek_w * 0.5) * side];
                let w_bot0 = if elevated_piers { fy0 - 0.44 } else { bot0 };
                let w_bot1 = if elevated_piers { fy1 - 0.44 } else { bot1 };
                wall_seg(&mut b.concrete_stairs, c0, c1, cheek_w, w_bot0, fy0 + cheek_lift, w_bot1, fy1 + cheek_lift, cheek_col);
            }

            // On the steep lower quarry cliff (photo ref 02), add bold square cast-concrete
            // support piers descending straight into the hillside rockery every ~3.2 m!
            if elevated_piers {
                let n_piers = (span / 3.2).ceil().max(1.0) as usize;
                let yaw = dir[1].atan2(dir[0]);
                for pk in 0..=n_piers {
                    let t = pk as f64 / n_piers as f64;
                    let pp = lerp2(p_s0, p_s1, t);
                    let yp = fy0 + (fy1 - fy0) * t;
                    let (glo, _) = ground_band(ground, pp, right, hw + 0.3);
                    for &side in &[-1.0_f64, 1.0] {
                        let px = pp[0] + right[0] * (hw - 0.14) * side;
                        let pz = pp[1] + right[1] * (hw - 0.14) * side;
                        b.concrete_stairs.box_(px, pz, glo - 2.4, yp - 0.18, 0.24, 0.24, yaw, pier_col, ALL);
                    }
                    // Concrete pier cap beam
                    b.concrete_stairs.beam(
                        [pp[0] - right[0] * (hw + 0.08), yp - 0.34, pp[1] - right[1] * (hw + 0.08)],
                        [pp[0] + right[0] * (hw + 0.08), yp - 0.34, pp[1] + right[1] * (hw + 0.08)],
                        0.38,
                        0.34,
                        shade(pier_col, 0.94),
                    );
                }
            }

            push_walk_quad(
                &mut b.walk_faces,
                [p_s0[0] - right[0] * hw, fy0, p_s0[1] - right[1] * hw],
                [p_s0[0] + right[0] * hw, fy0, p_s0[1] + right[1] * hw],
                [p_s1[0] + right[0] * hw, fy1, p_s1[1] + right[1] * hw],
                [p_s1[0] - right[0] * hw, fy1, p_s1[1] - right[1] * hw],
            );
            if rail_line.is_empty() {
                rail_line.push([p_s0[0], fy0, p_s0[1]]);
            }
            rail_line.push([p_s1[0], fy1, p_s1[1]]);

            // Level intermediate concrete landing
            if fi + 1 < n_flights {
                let l0 = s1;
                let l1 = (s1 + land_d).min(seg_len);
                let pl0 = [a[0] + dir[0] * l0, a[1] + dir[1] * l0];
                let pl1 = [a[0] + dir[0] * l1, a[1] + dir[1] * l1];
                let (l_lo, _) = ground_band(ground, lerp2(pl0, pl1, 0.5), right, hw + cheek_w);
                wall_seg(
                    &mut b.concrete_stairs,
                    pl0,
                    pl1,
                    width_m + cheek_w * 2.0,
                    l_lo - 2.8,
                    fy1,
                    l_lo - 2.8,
                    fy1,
                    landing_col,
                );
                // Subtle expansion joint line across landing center
                let lm = lerp2(pl0, pl1, 0.5);
                wall_seg(
                    &mut b.concrete_stairs,
                    [lm[0] - right[0] * hw, lm[1] - right[1] * hw],
                    [lm[0] + right[0] * hw, lm[1] + right[1] * hw],
                    0.018,
                    fy1 - 0.01,
                    fy1 + 0.004,
                    fy1 - 0.01,
                    fy1 + 0.004,
                    srgb_hex(0x6c6b66),
                );
                push_walk_quad(
                    &mut b.walk_faces,
                    [pl0[0] - right[0] * hw, fy1, pl0[1] - right[1] * hw],
                    [pl0[0] + right[0] * hw, fy1, pl0[1] + right[1] * hw],
                    [pl1[0] + right[0] * hw, fy1, pl1[1] + right[1] * hw],
                    [pl1[0] - right[0] * hw, fy1, pl1[1] - right[1] * hw],
                );
                rail_line.push([pl1[0], fy1, pl1[1]]);
                cursor = l1;
                cur_y = fy1;
            } else {
                cursor = s1;
                cur_y = fy1;
            }
        }
    }

    emit_railing_run(b, &rail_line, hw + cheek_w * 0.5, -1.0, rail_left, &[], std, ground);
    if let Some(rr) = rail_right {
        emit_railing_run(b, &rail_line, hw + cheek_w * 0.5, 1.0, rr, &[], std, ground);
    }
    if center_pipe_rail {
        emit_railing_run(b, &rail_line, 0.0, 1.0, RailStyle::LowerPipe, &[], std, ground);
    }
}

// ---------------------------------------------------------------------------
// Lower Sansome Switchback Forecourt, Napier Lane & Darrell Place
// ---------------------------------------------------------------------------

fn build_sansome_switchback(b: &mut Builder, std: &StairStandards, ground: &dyn Fn(f64, f64) -> f64, step_counter: &mut usize) {
    // Terracotta paver entry forecourt meeting Sansome/Filbert sidewalk (clear of 201 Filbert St)
    let (raw_fc, fc_hx, fc_hz, fc_yaw) = SANSOME_FORECOURT_RAW;
    let p_base = plan(raw_fc);
    let (cc, ss) = (fc_yaw.cos(), fc_yaw.sin());
    let mut g_hi = ground(p_base[0], p_base[1]);
    let mut g_lo = g_hi;
    for &lx in &[-fc_hx, 0.0, fc_hx] {
        for &lz in &[-fc_hz, 0.0, fc_hz] {
            let g = ground(p_base[0] + lx * cc - lz * ss, p_base[1] + lx * ss + lz * cc);
            g_hi = g_hi.max(g);
            g_lo = g_lo.min(g);
        }
    }
    let y_fc = g_hi + 0.10;
    let brick_c = srgb_hex(0x9a6d59);
    b.brick_landings.box_(p_base[0], p_base[1], g_lo - 0.8, y_fc, fc_hx, fc_hz, fc_yaw, brick_c, ALL);
    push_walk_quad(
        &mut b.walk_faces,
        [p_base[0] - (fc_hx - 0.1), y_fc, p_base[1] - (fc_hz - 0.1)],
        [p_base[0] + (fc_hx - 0.1), y_fc, p_base[1] - (fc_hz - 0.1)],
        [p_base[0] + (fc_hx - 0.1), y_fc, p_base[1] + (fc_hz - 0.1)],
        [p_base[0] - (fc_hx - 0.1), y_fc, p_base[1] + (fc_hz - 0.1)],
    );

    // Painted cool-grey concrete stairwell switchback walls + double-bar steel pipe rails
    build_concrete_stair_run(
        b,
        LOWER_SWITCHBACK_A,
        std.alley_width_min * 0.92,
        0.38,
        RailStyle::LowerPipe,
        Some(RailStyle::LowerPipe),
        false,
        false,
        false,
        std,
        ground,
        step_counter,
    );
    // U-turn concrete landing platform
    let turn: Vec<[f64; 2]> = LOWER_SWITCHBACK_TURN.iter().map(|&p| plan(p)).collect();
    let y_turn = turn.iter().map(|p| ground(p[0], p[1])).fold(f64::NEG_INFINITY, f64::max) + 0.24;
    let y_bot = turn.iter().map(|p| ground(p[0], p[1])).fold(f64::INFINITY, f64::min) - 1.5;
    let c_turn = [
        turn.iter().map(|p| p[0]).sum::<f64>() / turn.len() as f64,
        turn.iter().map(|p| p[1]).sum::<f64>() / turn.len() as f64,
    ];
    b.concrete_stairs.box_(c_turn[0], c_turn[1], y_bot, y_turn, 1.35, 1.25, 0.14, srgb_hex(0xb0b5bc), ALL);
    push_walk_quad(
        &mut b.walk_faces,
        [c_turn[0] - 1.3, y_turn, c_turn[1] - 1.2],
        [c_turn[0] + 1.3, y_turn, c_turn[1] - 1.2],
        [c_turn[0] + 1.3, y_turn, c_turn[1] + 1.2],
        [c_turn[0] - 1.3, y_turn, c_turn[1] + 1.2],
    );
    build_concrete_stair_run(
        b,
        LOWER_SWITCHBACK_B,
        std.alley_width_min * 0.92,
        0.38,
        RailStyle::LowerPipe,
        Some(RailStyle::LowerPipe),
        false,
        false,
        false,
        std,
        ground,
        step_counter,
    );

    // Tall painted cool-grey concrete front switchback retaining wall (photo ref 02)
    // with damp mossy lower stain band; leave hillside rockery to the engine's real scanned rocks.
    let w0 = plan([1414.2, -2660.2]);
    let w1 = plan([1410.6, -2666.0]);
    let g_w = ground(w0[0], w0[1]).min(ground(w1[0], w1[1]));
    wall_seg(&mut b.concrete_stairs, w0, w1, 0.34, g_w - 1.2, g_w + 3.4, g_w - 1.2, g_w + 1.35, srgb_hex(0xb6bdc5));
    // Damp moss/algae base strip along bottom 0.38 m of the concrete wall
    wall_seg(&mut b.concrete_stairs, w0, w1, 0.37, g_w - 0.15, g_w + 0.38, g_w - 0.15, g_w + 0.34, srgb_hex(0x556250));

    // Iconic weathered wooden SF utility / streetlamp pole beside lower concrete cliff stairs (photo ref 02)
    let pole = plan(POLE_LOW_RAW);
    let gp = ground(pole[0], pole[1]);
    cylinder_seg(&mut b.trunks, [pole[0], gp - 1.2, pole[1]], [pole[0], gp + 10.5, pole[1]], 0.16, 0.11, 8, srgb_hex(0x5b4634));
    // Cobra-head bracket arm
    b.metal_rails.beam([pole[0], gp + 9.2, pole[1]], [pole[0] - 1.4, gp + 9.6, pole[1] - 0.5], 0.05, 0.05, srgb_hex(0x7c8287));
    b.painted_steel.box_(pole[0] - 1.5, pole[1] - 0.55, gp + 9.48, gp + 9.66, 0.26, 0.14, 0.35, srgb_hex(0x888f94), ALL);
}

fn build_napier_and_darrell(b: &mut Builder, std: &StairStandards, ground: &dyn Fn(f64, f64) -> f64) {
    // Helper: advance the first polyline point along segment 0 by `trim_m` so branch boardwalks
    // and railings meet the north edge of Filbert Steps flush without cutting across the stairs!
    let trim_start = |pts: &[[f64; 2]], trim_m: f64| -> Vec<[f64; 2]> {
        let mut out: Vec<[f64; 2]> = pts.iter().map(|&p| plan(p)).collect();
        if out.len() >= 2 {
            let l = dist2(out[0], out[1]);
            if l > trim_m + 0.5 {
                let t = trim_m / l;
                out[0] = lerp2(out[0], out[1], t);
            }
        }
        out
    };

    // 1. Napier Lane elevated wooden boardwalk (photo ref 01: longitudinal planks, wooden rose trellis, terracotta pots!)
    let nap = trim_start(NAPIER_LANE_PTS, 1.15);
    let nap_w = std.alley_width_min * 0.92;
    let mut nap_rail_e: Vec<V3> = Vec::new();
    let mut nap_y: Vec<f64> = Vec::with_capacity(nap.len());
    for &p in &nap {
        let (_, hi) = ground_band(ground, p, [1.0, 0.0], nap_w * 0.55);
        nap_y.push(hi + 0.42);
    }
    lift_nodes_for_convex_terrain(&nap, &mut nap_y, nap_w * 0.55, 0.36, ground);
    for i in 0..nap.len() - 1 {
        let a = nap[i];
        let c = nap[i + 1];
        let seg_l = dist2(a, c);
        let n_sub = (seg_l / 4.0).ceil().max(1.0) as usize;
        for k in 0..n_sub {
            let t0 = k as f64 / n_sub as f64;
            let t1 = (k + 1) as f64 / n_sub as f64;
            let q0 = lerp2(a, c, t0);
            let q1 = lerp2(a, c, t1);
            let y0 = nap_y[i] + (nap_y[i + 1] - nap_y[i]) * t0;
            let y1 = nap_y[i] + (nap_y[i + 1] - nap_y[i]) * t1;
            emit_wooden_boardwalk_span(b, q0, q1, y0, y1, nap_w, ground);
            if nap_rail_e.is_empty() {
                nap_rail_e.push([q0[0], y0, q0[1]]);
            }
            nap_rail_e.push([q1[0], y1, q1[1]]);
        }
    }
    // Downhill east wooden rail + rustic wooden lattice rose trellis along Napier Lane (clear of Filbert Steps!)
    let filbert_nap_clear = [(plan([1373.91, -2664.65]), 1.15)];
    emit_railing_run(b, &nap_rail_e, nap_w * 0.5 + 0.04, 1.0, RailStyle::WoodenFilbert { sage_green: false }, &filbert_nap_clear, std, ground);
    let trellis_c = srgb_hex(0x7c7468);
    for seg in nap_rail_e.windows(2) {
        let (a, c) = (seg[0], seg[1]);
        let dx = c[0] - a[0];
        let dz = c[2] - a[2];
        let len = dx.hypot(dz);
        if len < 0.5 {
            continue;
        }
        let right = [-dz / len, dx / len];
        // West edge rustic garden lattice trellis & terracotta flower pots
        let w_off = -(nap_w * 0.5 + 0.08);
        let n_slats = (len / 0.45).floor().max(1.0) as usize;
        for k in 0..=n_slats {
            let p = lerp3(a, c, k as f64 / n_slats as f64);
            let tx = p[0] + right[0] * w_off;
            let tz = p[2] + right[1] * w_off;
            b.redwood_rails.beam([tx, p[1], tz], [tx, p[1] + std.fence_max * 1.45, tz], 0.028, 0.028, trellis_c);
        }
        for &h_bar in &[0.32_f64, 0.68, 1.04] {
            b.redwood_rails.beam(
                [a[0] + right[0] * w_off, a[1] + h_bar, a[2] + right[1] * w_off],
                [c[0] + right[0] * w_off, c[1] + h_bar, c[2] + right[1] * w_off],
                0.026,
                0.026,
                shade(trellis_c, 0.94),
            );
        }
        // Terracotta flower pots lined along the right-hand boardwalk edge (photo ref 01)
        let pot_pos = lerp3(a, c, 0.45);
        let px = pot_pos[0] + right[0] * (nap_w * 0.5 - 0.16);
        let pz = pot_pos[2] + right[1] * (nap_w * 0.5 - 0.16);
        emit_terracotta_pot(b, px, pot_pos[1], pz, 0.17, 0.30);
    }

    // 2. Darrell Place terraced hillside walk + mossy horizontal timber crib retaining wall (photo ref 11)
    let dar = trim_start(DARRELL_PLACE_PTS, 1.15);
    let dar_w = std.alley_width_min * 0.94;
    let mut dar_y: Vec<f64> = Vec::with_capacity(dar.len());
    for &p in &dar {
        let (_, hi) = ground_band(ground, p, [1.0, 0.0], dar_w * 0.55);
        dar_y.push(hi + 0.38);
    }
    lift_nodes_for_convex_terrain(&dar, &mut dar_y, dar_w * 0.55, 0.32, ground);
    let mut dar_rail: Vec<V3> = Vec::new();
    let crib_col = srgb_hex(0x636b54); // mossy-green weathered horizontal timber crib wall (photo ref 11)
    for i in 0..dar.len() - 1 {
        let a = dar[i];
        let c = dar[i + 1];
        let len = dist2(a, c);
        if len < 0.3 {
            continue;
        }
        let dir = [(c[0] - a[0]) / len, (c[1] - a[1]) / len];
        let right = [-dir[1], dir[0]];
        let n_sub = (len / 4.5).ceil().max(1.0) as usize;
        for k in 0..n_sub {
            let t0 = k as f64 / n_sub as f64;
            let t1 = (k + 1) as f64 / n_sub as f64;
            let q0 = lerp2(a, c, t0);
            let q1 = lerp2(a, c, t1);
            let y0 = dar_y[i] + (dar_y[i + 1] - dar_y[i]) * t0;
            let y1 = dar_y[i] + (dar_y[i + 1] - dar_y[i]) * t1;
            let (lo, _) = ground_band(ground, lerp2(q0, q1, 0.5), right, dar_w * 0.6);
            wall_seg(&mut b.concrete_stairs, q0, q1, dar_w, lo - 1.5, y0, lo - 1.5, y1, srgb_hex(0xa8a69e));
            push_walk_quad(
                &mut b.walk_faces,
                [q0[0] - right[0] * (dar_w * 0.5), y0, q0[1] - right[1] * (dar_w * 0.5)],
                [q0[0] + right[0] * (dar_w * 0.5), y0, q0[1] + right[1] * (dar_w * 0.5)],
                [q1[0] + right[0] * (dar_w * 0.5), y1, q1[1] + right[1] * (dar_w * 0.5)],
                [q1[0] - right[0] * (dar_w * 0.5), y1, q1[1] - right[1] * (dar_w * 0.5)],
            );
            // Mossy horizontal stacked timber crib retaining wall along uphill west flank (photo ref 11)
            let uw = -(dar_w * 0.5 + 0.14);
            let c0 = [q0[0] + right[0] * uw, q0[1] + right[1] * uw];
            let c1 = [q1[0] + right[0] * uw, q1[1] + right[1] * uw];
            for plank_row in 0..5 {
                let rh = 0.21;
                let ry0 = y0 + plank_row as f64 * rh;
                let ry1 = y1 + plank_row as f64 * rh;
                let tone = 0.86 + 0.14 * hash_u(k as i64, plank_row, 81);
                wall_seg(&mut b.redwood_rails, c0, c1, 0.18, ry0, ry0 + rh - 0.012, ry1, ry1 + rh - 0.012, shade(crib_col, tone));
            }
            // Spilling English ivy drape along the top of the timber crib wall
            let mid_c = lerp2(c0, c1, 0.5);
            emit_ivy_curtain(&mut b.foliage, mid_c, dir, len / n_sub as f64, 0.5 * (y0 + y1) + 1.05, 0.55, k + i * 13);

            if dar_rail.is_empty() {
                dar_rail.push([q0[0], y0, q0[1]]);
            }
            dar_rail.push([q1[0], y1, q1[1]]);
        }
    }
    let filbert_dar_clear = [(plan([1333.00, -2659.14]), 1.15)];
    emit_railing_run(b, &dar_rail, dar_w * 0.5 + 0.04, 1.0, RailStyle::WoodenFilbert { sage_green: false }, &filbert_dar_clear, std, ground);
}

// ---------------------------------------------------------------------------
// Signature Filbert Steps Furniture, Signage, Cottages & Hero Vignettes
// ---------------------------------------------------------------------------

fn emit_terracotta_pot(b: &mut Builder, x: f64, y: f64, z: f64, radius: f64, height: f64) {
    let terra = srgb_hex(0xa85f42);
    let soil = srgb_hex(0x3a2e22);
    let profile = [
        [radius * 0.68, y],
        [radius * 0.94, y + height * 0.82],
        [radius * 1.05, y + height * 0.84],
        [radius * 1.05, y + height],
        [radius * 0.88, y + height],
    ];
    b.terracotta.lathe(x, z, &profile, 10, terra, None, None);
    // Dark potting soil & leafy sprig inside pot
    b.garden_soil.box_(x, z, y + height * 0.72, y + height * 0.93, radius * 0.72, radius * 0.72, 0.0, soil, ALL);
    emit_fern_rosette(&mut b.foliage, [x, y + height * 0.92, z], 0.34, 6, (x * 10.0) as usize);
}

fn build_hero_vignettes(b: &mut Builder, std: &StairStandards, ground: &dyn Fn(f64, f64) -> f64) {
    // 1. Iconic "NAPIER LANE / 000 ->" enamel street sign on dark peeling post (outside Napier boardwalk rail)
    let nap_sign = plan(NAP_SIGN_RAW);
    let y_nap = ground(nap_sign[0], nap_sign[1]) + 0.35;
    cylinder_seg(&mut b.painted_steel, [nap_sign[0], y_nap - 1.2, nap_sign[1]], [nap_sign[0], y_nap + 2.55, nap_sign[1]], 0.045, 0.040, 8, srgb_hex(0x272d32));
    // White enamel rectangular street blade with navy blue border
    b.cottage_woodwork.box_(nap_sign[0], nap_sign[1], y_nap + 2.28, y_nap + 2.48, 0.44, 0.018, 0.16, srgb_hex(0xeae7df), ALL);
    b.painted_steel.box_(nap_sign[0], nap_sign[1], y_nap + 2.31, y_nap + 2.45, 0.41, 0.022, 0.16, srgb_hex(0x1f3a60), ALL);
    b.cottage_woodwork.box_(nap_sign[0], nap_sign[1], y_nap + 2.33, y_nap + 2.43, 0.38, 0.024, 0.16, srgb_hex(0xebe8e0), ALL);
    // Small "000 ->" block-number cap blade above
    b.cottage_woodwork.box_(nap_sign[0], nap_sign[1], y_nap + 2.49, y_nap + 2.59, 0.18, 0.018, 0.16, srgb_hex(0xeae7df), ALL);

    // 2. Hand-carved weathered wooden "DARRELL PLACE / NO EXIT" plaque on mossy crib wall (photo ref 11)
    let dar_sign = plan(DAR_SIGN_RAW);
    let y_dar = ground(dar_sign[0], dar_sign[1]) + 0.38;
    b.redwood_rails.box_(dar_sign[0], dar_sign[1], y_dar + 0.42, y_dar + 0.94, 0.36, 0.032, 1.48, srgb_hex(0x8e8677), ALL);
    // Dark carved letter-band relief bars across the wooden plaque
    for &dy in &[0.58_f64, 0.72, 0.84] {
        b.redwood_rails.box_(dar_sign[0] + 0.018, dar_sign[1], y_dar + dy, y_dar + dy + 0.045, 0.28, 0.014, 1.48, srgb_hex(0x464137), ALL);
    }

    // 3. Iconic Red San Francisco Fire-Alarm Call Box at Napier / Grace Marchant corner
    let box_p = plan(CALL_BOX_RAW);
    let y_box = ground(box_p[0], box_p[1]) + 0.30;
    let sf_red = srgb_hex(0xb32620);
    let iron_dark = srgb_hex(0x282c2f);
    // Fluted cast-iron pedestal column + stepped base
    let ped_prof = [
        [0.14, y_box - 0.8],
        [0.14, y_box + 0.18],
        [0.10, y_box + 0.28],
        [0.068, y_box + 0.35],
        [0.062, y_box + 1.18],
        [0.095, y_box + 1.24],
    ];
    b.painted_steel.lathe(box_p[0], box_p[1], &ped_prof, 8, iron_dark, None, None);
    // Cottage-roof red cast-iron signal box + white "FIRE" band + recessed glass door
    b.painted_steel.box_(box_p[0], box_p[1], y_box + 1.24, y_box + 1.66, 0.135, 0.115, 0.16, sf_red, ALL);
    b.cottage_woodwork.box_(box_p[0], box_p[1], y_box + 1.48, y_box + 1.56, 0.140, 0.120, 0.16, srgb_hex(0xeae6dc), ALL);
    // Sloped cottage cap + amber indicator beacon globe on top
    b.painted_steel.box_(box_p[0], box_p[1], y_box + 1.66, y_box + 1.74, 0.16, 0.135, 0.16, shade(sf_red, 0.85), ALL);
    b.glass.box_(box_p[0], box_p[1], y_box + 1.74, y_box + 1.90, 0.055, 0.055, 0.16, srgb_hex(0xe89832), ALL);

    // 4. Historic Fluted Cast-Concrete SF Acorn Post-Top Streetlamps (photo ref 10)
    // Placed at Napier Landing, Grace Marchant / Montgomery Overlook, and Upper Filbert Garden.
    let conc_lamp = srgb_hex(0xa8aaa6);
    let bronze_trim = srgb_hex(0x3a3d38);
    let warm_globe = srgb_hex(0xf4ecd8);
    for &raw_lp in LAMP_SITES_RAW {
        let lp = plan(raw_lp);
        let gy = ground(lp[0], lp[1]) + 0.20;
        // Square cast-concrete plinth + fluted tapered octagonal shaft + bronze fitter + frosted acorn globe
        b.concrete_stairs.box_(lp[0], lp[1], gy - 1.2, gy + 0.58, 0.22, 0.22, 0.15, shade(conc_lamp, 0.92), ALL);
        let shaft = [
            [0.145, gy + 0.58],
            [0.125, gy + 0.82],
            [0.092, gy + 3.45],
            [0.135, gy + 3.58],
            [0.110, gy + 3.66],
        ];
        b.concrete_stairs.lathe(lp[0], lp[1], &shaft, 10, conc_lamp, None, None);
        let fitter = [[0.10, gy + 3.66], [0.14, gy + 3.74], [0.09, gy + 3.78]];
        b.painted_steel.lathe(lp[0], lp[1], &fitter, 10, bronze_trim, None, None);
        let acorn = [
            [0.10, gy + 3.76],
            [0.19, gy + 3.92],
            [0.21, gy + 4.10],
            [0.14, gy + 4.26],
            [0.04, gy + 4.35],
            [0.0, gy + 4.38],
        ];
        b.glass.lathe(lp[0], lp[1], &acorn, 10, warm_globe, None, None);
        // Real warm tungsten night luminaire
        b.lights.push(LandmarkLight {
            meshed_lens: true,
            covered_road: false,
            pos: [lp[0], gy + 4.06, lp[1]],
            base: [lp[0], gy, lp[1]],
            colour_linear: [1.0, 0.72, 0.38],
            intensity: 260.0,
            range_m: 18.0,
            decay: 2.0,
            angle: std::f32::consts::PI,
            penumbra: 0.0,
            source_lift_m: 0.0,
        });
    }

    // 5. Weathered Redwood Park Bench & Running-Bond Red Brick Garden Path in Grace Marchant Garden (photo ref 09)
    let bench_p = plan(BENCH_RAW);
    let bench_yaw = 1.42_f64; // facing east toward the Bay & Grace Marchant Garden
    let (bc, bs) = (bench_yaw.cos(), bench_yaw.sin());
    let mut g_b_hi = ground(bench_p[0], bench_p[1]);
    let mut g_b_lo = g_b_hi;
    for &lx in &[-1.15_f64, 0.0, 1.15] {
        for &lz in &[-1.55_f64, 0.0, 1.55] {
            let g = ground(bench_p[0] + lx * bc - lz * bs, bench_p[1] + lx * bs + lz * bc);
            g_b_hi = g_b_hi.max(g);
            g_b_lo = g_b_lo.min(g);
        }
    }
    let y_bench = g_b_hi + 0.20;
    // Brick alcove pad beneath the bench
    b.brick_landings.box_(bench_p[0], bench_p[1], g_b_lo - 1.4, y_bench, 1.15, 1.55, bench_yaw, srgb_hex(0x9a5643), ALL);
    push_walk_quad(
        &mut b.walk_faces,
        [bench_p[0] - 1.1, y_bench, bench_p[1] - 1.5],
        [bench_p[0] + 1.1, y_bench, bench_p[1] - 1.5],
        [bench_p[0] + 1.1, y_bench, bench_p[1] + 1.5],
        [bench_p[0] - 1.1, y_bench, bench_p[1] + 1.5],
    );
    emit_redwood_bench(b, bench_p[0], y_bench, bench_p[1], bench_yaw);

    // Running-bond red brick garden path curving into Grace Marchant Garden (photo ref 09)
    for seg in BRICK_PATH_RAW.windows(2) {
        let a = plan(seg[0]);
        let c = plan(seg[1]);
        let ya = ground(a[0], a[1]) + 0.16;
        let yc = ground(c[0], c[1]) + 0.16;
        let lo = ya.min(yc) - 1.2;
        wall_seg(&mut b.brick_landings, a, c, 1.15, lo, ya, lo, yc, srgb_hex(0x9b5542));
    }

    // 6. Weathered Limestone Grace Marchant Garden Sculpture on Stone Plinth (photo ref 05)
    let sc_p = plan(SCULPTURE_RAW);
    let y_sc = ground(sc_p[0], sc_p[1]);
    let stone_pale = srgb_hex(0xc9c0b2);
    b.stone_walls.box_(sc_p[0], sc_p[1], y_sc - 1.0, y_sc + 0.55, 0.42, 0.42, 0.3, srgb_hex(0x837e76), ALL);
    let fig_prof = [
        [0.30, y_sc + 0.55],
        [0.34, y_sc + 0.95],
        [0.38, y_sc + 1.38],
        [0.32, y_sc + 1.68],
        [0.22, y_sc + 1.85],
        [0.10, y_sc + 1.94],
        [0.0, y_sc + 1.96],
    ];
    b.terracotta.lathe(sc_p[0], sc_p[1], &fig_prof, 9, stone_pale, None, None);

    // 7. Galvanized Rural Mailboxes on grounded timber posts outside wooden handrails (photo ref 02 & 05: #224!)
    for &(raw_mp, yaw) in MAILBOX_SITES_RAW {
        let mp = plan(raw_mp);
        let g_mp = ground(mp[0], mp[1]);
        let gy = g_mp + 0.35 + std.guard_height;
        let mb_col = srgb_hex(0x8e959c);
        // Deeply grounded timber mounting post & horizontal shelf plate beneath mailbox (zero floating)
        b.redwood_rails.box_(mp[0], mp[1], g_mp - 0.85, gy, 0.048, 0.048, yaw, srgb_hex(0x635547), ALL);
        b.redwood_rails.box_(mp[0], mp[1], gy - 0.025, gy + 0.005, 0.14, 0.09, yaw, srgb_hex(0x746656), ALL);
        b.painted_steel.box_(mp[0], mp[1], gy, gy + 0.22, 0.24, 0.10, yaw, mb_col, ALL);
        // Arched mailbox top cap & tiny red signal flag
        b.painted_steel.box_(mp[0], mp[1], gy + 0.22, gy + 0.27, 0.23, 0.08, yaw, shade(mb_col, 1.08), ALL);
        b.painted_steel.box_(mp[0] + 0.10, mp[1] + 0.10, gy + 0.10, gy + 0.24, 0.015, 0.02, yaw, srgb_hex(0xb82e24), ALL);
    }

    // 8. Historic Telegraph Hill Hillside Cottage Frontages, Porches, Entry Gatehoods & Fences
    // Placed strictly outside existing kit building boxes so they frame the wooden steps authentically!
    build_cottage_frontages(b, std, ground);

    // 9. Wooden Utility Pole & Overhead Lines mid-climb (photo ref 07)
    let up1 = plan(UTILITY_POLES_RAW[0]);
    let up2 = plan(UTILITY_POLES_RAW[1]);
    let gy1 = ground(up1[0], up1[1]);
    let gy2 = ground(up2[0], up2[1]);
    for &(p, gy) in &[(up1, gy1), (up2, gy2)] {
        cylinder_seg(&mut b.trunks, [p[0], gy - 1.2, p[1]], [p[0], gy + 9.2, p[1]], 0.15, 0.10, 8, srgb_hex(0x695949));
        b.redwood_rails.beam([p[0] - 0.1, gy + 8.5, p[1] - 0.9], [p[0] + 0.1, gy + 8.5, p[1] + 0.9], 0.09, 0.11, srgb_hex(0x5c4f41));
    }
    for &dz_w in &[-0.65_f64, 0.0, 0.65] {
        let p0 = [up1[0], gy1 + 8.55, up1[1] + dz_w];
        let p1 = [up2[0], gy2 + 8.55, up2[1] + dz_w];
        let mid = [0.5 * (p0[0] + p1[0]), 0.5 * (p0[1] + p1[1]) - 0.45, 0.5 * (p0[2] + p1[2])];
        b.wires.wire_segment(p0, mid, 0.016, srgb_hex(0x1f2224));
        b.wires.wire_segment(mid, p1, 0.016, srgb_hex(0x1f2224));
    }
}

fn emit_redwood_bench(b: &mut Builder, cx: f64, y: f64, cz: f64, yaw: f64) {
    let rw = srgb_hex(0x885c42);
    let iron = srgb_hex(0x2a2f31);
    let (c, s) = (yaw.cos(), yaw.sin());
    let local = |lx: f64, ly: f64, lz: f64| -> V3 { [cx + lx * c - lz * s, y + ly, cz + lx * s + lz * c] };
    // Cast-iron legs
    for &lx in &[-0.68_f64, 0.68] {
        b.painted_steel.beam(local(lx, 0.0, -0.22), local(lx, 0.44, -0.22), 0.055, 0.055, iron);
        b.painted_steel.beam(local(lx, 0.0, 0.22), local(lx, 0.86, 0.26), 0.055, 0.055, iron);
        b.painted_steel.beam(local(lx, 0.43, -0.24), local(lx, 0.43, 0.24), 0.05, 0.045, iron);
    }
    // Weathered redwood seat slats (4 slats) & backrest slats (3 slats)
    for k in 0..4 {
        let lz = -0.21 + k as f64 * 0.135;
        b.redwood_rails.beam(local(-0.82, 0.46, lz), local(0.82, 0.46, lz), 0.095, 0.036, shade(rw, 0.94 + 0.04 * k as f64));
    }
    for k in 0..3 {
        let ly = 0.58 + k as f64 * 0.125;
        let lz = 0.23 + k as f64 * 0.025;
        b.redwood_rails.beam(local(-0.82, ly, lz), local(0.82, ly, lz), 0.036, 0.092, shade(rw, 0.90 + 0.04 * k as f64));
    }
}

/// Historic Telegraph Hill cottage garden porches, shingled entry gatehoods,
/// painted clapboard & cedar-shingle facades, white porch balusters, and garden
/// fences bordering the wooden Filbert Steps (matching photos 02, 04, 05, 07).
fn build_cottage_frontages(b: &mut Builder, std: &StairStandards, ground: &dyn Fn(f64, f64) -> f64) {
    let roof_shingle = srgb_hex(0x6b5c4d);
    let door_col = srgb_hex(0x28392e);
    let glass_col = srgb_hex(0x22303c);
    let plinth_col = srgb_hex(0x88847c);

    for ct in COTTAGE_SPECS {
        if !cottage_footprint_clear_raw(ct, 0.15, 1.15) {
            continue;
        }
        let c_pt = plan(ct.pos);
        let (cy, sy) = (ct.yaw.cos(), ct.yaw.sin());
        let world_p = |lx: f64, ly: f64, lz: f64| -> V3 {
            [c_pt[0] + lx * cy - lz * sy, ly, c_pt[1] + lx * sy + lz * cy]
        };
        let (lo_g, hi_g) = ground_band(ground, c_pt, [cy, sy], ct.half_w);
        let floor_y = hi_g + 0.18;
        let base_y = lo_g - 2.2;
        let eave_y = floor_y + ct.wall_h;
        let ridge_y = eave_y + 1.55;
        let body_c = srgb_hex(ct.siding);
        let trim_c = srgb_hex(ct.trim);

        // Deeply grounded stepped concrete/stone foundation plinth
        b.concrete_stairs.box_(c_pt[0], c_pt[1], base_y, floor_y + 0.35, ct.half_w + 0.06, ct.half_d + 0.06, ct.yaw, plinth_col, ALL);

        // Main cottage body (either weathered cedar shingle or horizontal painted clapboard)
        let wall_mesh = if ct.shingle_body { &mut b.cottage_shingle } else { &mut b.cottage_woodwork };
        wall_mesh.box_(c_pt[0], c_pt[1], floor_y + 0.32, eave_y, ct.half_w, ct.half_d, ct.yaw, body_c, ALL);

        // Gable triangular end walls
        for &sx in &[-ct.half_w, ct.half_w] {
            let a = world_p(sx, eave_y, -ct.half_d);
            let p_b = world_p(sx, eave_y, ct.half_d);
            let apex = world_p(sx, ridge_y, 0.0);
            if sx > 0.0 {
                wall_mesh.tri(a, p_b, apex, shade(body_c, 0.94));
            } else {
                wall_mesh.tri(p_b, a, apex, shade(body_c, 0.94));
            }
        }

        // Pitched cedar-shingle roof planes with overhanging eaves & white bargeboards
        let ov_x = ct.half_w + 0.34;
        let ov_z = ct.half_d + 0.38;
        for &side in &[-1.0_f64, 1.0] {
            let r0 = world_p(-ov_x, ridge_y + 0.06, 0.0);
            let r1 = world_p(ov_x, ridge_y + 0.06, 0.0);
            let e0 = world_p(-ov_x, eave_y - 0.14, side * ov_z);
            let e1 = world_p(ov_x, eave_y - 0.14, side * ov_z);
            up_quad(&mut b.cottage_shingle, r0, r1, e1, e0, shade(roof_shingle, if side > 0.0 { 1.0 } else { 0.90 }));
            // White painted eave fascia & gable bargeboards
            b.cottage_woodwork.beam(e0, e1, 0.08, 0.16, trim_c);
            b.cottage_woodwork.beam(r0, e0, 0.07, 0.15, trim_c);
            b.cottage_woodwork.beam(r1, e1, 0.07, 0.15, trim_c);
        }

        // Front facade (+z local faces the Filbert Steps): recessed mullioned windows & paneled entry door
        let fz = ct.half_d + 0.025;
        // Upper pair of white-trimmed mullioned windows
        for &wx in &[-1.35_f64, 1.25] {
            let wy = floor_y + ct.wall_h * 0.62;
            // White surround frame
            b.cottage_woodwork.beam(world_p(wx - 0.68, wy - 0.56, fz), world_p(wx + 0.68, wy - 0.56, fz), 0.10, 0.11, trim_c);
            b.cottage_woodwork.beam(world_p(wx - 0.68, wy + 0.56, fz), world_p(wx + 0.68, wy + 0.56, fz), 0.10, 0.11, trim_c);
            b.cottage_woodwork.beam(world_p(wx - 0.64, wy - 0.56, fz), world_p(wx - 0.64, wy + 0.56, fz), 0.09, 0.10, trim_c);
            b.cottage_woodwork.beam(world_p(wx + 0.64, wy - 0.56, fz), world_p(wx + 0.64, wy + 0.56, fz), 0.09, 0.10, trim_c);
            // Cross mullions
            b.cottage_woodwork.beam(world_p(wx, wy - 0.52, fz + 0.01), world_p(wx, wy + 0.52, fz + 0.01), 0.045, 0.045, trim_c);
            b.cottage_woodwork.beam(world_p(wx - 0.60, wy, fz + 0.01), world_p(wx + 0.60, wy, fz + 0.01), 0.045, 0.045, trim_c);
            // Dark reflective window pane
            facing_quad(
                &mut b.glass,
                world_p(wx - 0.58, wy - 0.50, fz - 0.01),
                world_p(wx + 0.58, wy - 0.50, fz - 0.01),
                world_p(wx + 0.58, wy + 0.50, fz - 0.01),
                world_p(wx - 0.58, wy + 0.50, fz - 0.01),
                [-sy, 0.0, cy],
                glass_col,
            );
        }
        // Lower entry door with white casing & brass porch lantern
        let dx_door = 0.85;
        let d_bot = floor_y + 0.35;
        let d_top = d_bot + 2.08;
        facing_quad(
            &mut b.cottage_woodwork,
            world_p(dx_door - 0.45, d_bot, fz),
            world_p(dx_door + 0.45, d_bot, fz),
            world_p(dx_door + 0.45, d_top, fz),
            world_p(dx_door - 0.45, d_top, fz),
            [-sy, 0.0, cy],
            door_col,
        );
        b.cottage_woodwork.beam(world_p(dx_door - 0.50, d_bot, fz + 0.03), world_p(dx_door - 0.50, d_top + 0.06, fz + 0.03), 0.09, 0.09, trim_c);
        b.cottage_woodwork.beam(world_p(dx_door + 0.50, d_bot, fz + 0.03), world_p(dx_door + 0.50, d_top + 0.06, fz + 0.03), 0.09, 0.09, trim_c);
        b.cottage_woodwork.beam(world_p(dx_door - 0.54, d_top + 0.06, fz + 0.03), world_p(dx_door + 0.54, d_top + 0.06, fz + 0.03), 0.10, 0.10, trim_c);

        // Wooden porch deck & white vertical balusters (photo ref 04 & 05)
        if ct.has_porch {
            let pz0 = ct.half_d;
            let pz1 = ct.half_d + ct.porch_depth();
            let py = floor_y + 0.32;
            up_quad(
                &mut b.timber_stairs,
                world_p(-ct.half_w, py, pz0),
                world_p(ct.half_w, py, pz0),
                world_p(ct.half_w, py, pz1),
                world_p(-ct.half_w, py, pz1),
                srgb_hex(0x7c7062),
            );
            // Grounded porch skirt & posts
            facing_quad(
                &mut b.cottage_woodwork,
                world_p(-ct.half_w, base_y, pz1),
                world_p(ct.half_w, base_y, pz1),
                world_p(ct.half_w, py, pz1),
                world_p(-ct.half_w, py, pz1),
                [-sy, 0.0, cy],
                shade(body_c, 0.85),
            );
            // White painted porch rail & vertical balusters
            let rh = std.fence_max;
            b.cottage_woodwork.beam(world_p(-ct.half_w, py + rh, pz1 - 0.04), world_p(ct.half_w, py + rh, pz1 - 0.04), 0.08, 0.05, trim_c);
            b.cottage_woodwork.beam(world_p(-ct.half_w, py + 0.12, pz1 - 0.04), world_p(ct.half_w, py + 0.12, pz1 - 0.04), 0.06, 0.04, trim_c);
            let n_bal = ((ct.half_w * 2.0) / 0.18).floor().max(4.0) as usize;
            for k in 0..=n_bal {
                let lx = -ct.half_w + (ct.half_w * 2.0) * (k as f64 / n_bal as f64);
                b.cottage_woodwork.beam(world_p(lx, py + 0.12, pz1 - 0.04), world_p(lx, py + rh, pz1 - 0.04), 0.036, 0.022, trim_c);
            }
        }

        // Iconic pitched shingled entry gatehood with diagonal knee braces (photo ref 07: #230!)
        if ct.has_gatehood {
            let gz = ct.gatehood_z();
            let gp_c = world_p(0.0, 0.0, gz);
            let g_gate = ground(gp_c[0], gp_c[2]);
            let gy_base = g_gate.max(floor_y - 0.65);
            let post_foot = g_gate.min(gy_base) - 1.4;
            let gh = 2.28;
            let gw = 0.72;
            let g_wood = srgb_hex(0x635547);
            for &sx in &[-gw, gw] {
                b.redwood_rails.beam(world_p(sx, post_foot, gz), world_p(sx, gy_base + gh, gz), 0.11, 0.11, g_wood);
                // Diagonal knee brace supporting gable roof
                b.redwood_rails.beam(world_p(sx, gy_base + gh - 0.52, gz), world_p(sx * 0.45, gy_base + gh, gz), 0.075, 0.075, shade(g_wood, 0.92));
            }
            // Pitched cedar-shingle hood roof (double-sided so underside timber eaves read cleanly from below)
            for &side in &[-1.0_f64, 1.0] {
                double_quad(
                    &mut b.cottage_shingle,
                    world_p(-gw - 0.25, gy_base + gh + 0.48, gz),
                    world_p(gw + 0.25, gy_base + gh + 0.48, gz),
                    world_p(gw + 0.25, gy_base + gh - 0.05, gz + side * 0.52),
                    world_p(-gw - 0.25, gy_base + gh - 0.05, gz + side * 0.52),
                    roof_shingle,
                );
            }
            // Low wooden garden gate leaves
            b.redwood_rails.beam(world_p(-gw + 0.06, gy_base + 0.25, gz), world_p(gw - 0.06, gy_base + 0.25, gz), 0.05, 0.08, shade(g_wood, 1.05));
            b.redwood_rails.beam(world_p(-gw + 0.06, gy_base + std.fence_max * 1.1, gz), world_p(gw - 0.06, gy_base + std.fence_max * 1.1, gz), 0.05, 0.08, shade(g_wood, 1.05));
        }
    }

    // Terraced stone & timber retaining walls + wooden picket garden fences bordering
    // the north & south flanks of the wooden steps and upper garden!
    for &(r0, r1, with_fence) in FENCE_SPECS {
        let a = plan(r0);
        let c = plan(r1);
        let len = dist2(a, c);
        let n_seg = (len / 3.0).ceil().max(1.0) as usize;
        let dir = [(c[0] - a[0]) / len, (c[1] - a[1]) / len];
        for k in 0..n_seg {
            let q0 = lerp2(a, c, k as f64 / n_seg as f64);
            let q1 = lerp2(a, c, (k + 1) as f64 / n_seg as f64);
            let g0 = ground(q0[0], q0[1]);
            let g1 = ground(q1[0], q1[1]);
            // Dry-stack Telegraph Hill stone retaining base
            wall_seg(&mut b.stone_walls, q0, q1, 0.36, g0 - 1.4, g0 + 0.72, g1 - 1.4, g1 + 0.72, srgb_hex(0x7c786f));
            if with_fence {
                // Weathered cedar vertical-board garden fence atop stone base
                let fh = std.fence_max;
                let np = (dist2(q0, q1) / 0.19).floor().max(2.0) as usize;
                for pi in 0..np {
                    let pp = lerp2(q0, q1, (pi as f64 + 0.5) / np as f64);
                    let gp = g0 + (g1 - g0) * ((pi as f64 + 0.5) / np as f64);
                    let shade_p = 0.86 + 0.20 * hash_u(k as i64 * 31 + pi as i64, 7, 43);
                    b.redwood_rails.box_(
                        pp[0],
                        pp[1],
                        gp + 0.68,
                        gp + 0.68 + fh,
                        0.082,
                        0.024,
                        dir[1].atan2(dir[0]),
                        shade(srgb_hex(0x74695a), shade_p),
                        ALL,
                    );
                }
            } else {
                // Thick spilling English ivy cascade draping over the retaining wall (photo ref 07 & 08)
                emit_ivy_curtain(&mut b.foliage, lerp2(q0, q1, 0.5), dir, dist2(q0, q1), 0.5 * (g0 + g1) + 0.74, 0.65, k * 19 + 3);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Lush Multi-Layered Telegraph Hill Garden Flora (Organic, Dappled Shade)
// ---------------------------------------------------------------------------

/// Single diamond ivy sprig (used for stair edge peeks and cascading wall drapes).
fn emit_ivy_sprig(m: &mut MeshArrays, p: V3, yaw: f64, size: f64) {
    let (c, s) = (yaw.cos(), yaw.sin());
    let col = shade(srgb_hex(0x284e26), 0.85 + 0.30 * hash_u((p[0] * 20.0) as i64, (p[2] * 20.0) as i64, 3));
    let a = [p[0] - c * size * 0.5, p[1] + size * 0.2, p[2] - s * size * 0.5];
    let b = [p[0] - s * size * 0.45, p[1], p[2] + c * size * 0.45];
    let cc = [p[0] + c * size * 0.65, p[1] - size * 0.25, p[2] + s * size * 0.65];
    let d = [p[0] + s * size * 0.45, p[1] + size * 0.05, p[2] - c * size * 0.45];
    up_quad(m, a, b, cc, d, col);
}

/// Sculpted volumetric organic foliage bough lobe (8-sided, 4-ring softly irregular dome)
/// anchored directly to branches/shrubs so zero disconnected triangles float in open sky.
#[allow(clippy::too_many_arguments)]
fn emit_foliage_lobe(
    m: &mut MeshArrays,
    center: V3,
    rx: f64,
    ry: f64,
    rz: f64,
    yaw: f64,
    col: Rgb,
    seed: usize,
) {
    let sides = 8usize;
    let rings: &[(f64, f64, f64)] = &[
        (-0.82, 0.44, 0.62), // shaded underside base
        (-0.22, 0.98, 0.78), // wide lower-mid bough rim
        (0.36, 0.90, 0.96),  // sunlit upper shoulder
        (0.84, 0.42, 1.12),  // warm sunlit crown cap
    ];
    let (cy, sy) = (yaw.cos(), yaw.sin());
    let ring_pt = |ri: usize, si: usize| -> V3 {
        let a = TAU * (si as f64 / sides as f64);
        let wobble = 1.0
            + 0.13 * (3.0 * a + seed as f64 * 1.7).sin()
            + 0.08 * (5.0 * a - seed as f64 * 0.9 + ri as f64).cos();
        let (yf, rf, _) = rings[ri];
        let lx = a.cos() * rx * rf * wobble;
        let lz = a.sin() * rz * rf * wobble;
        [
            center[0] + lx * cy - lz * sy,
            center[1] + yf * ry * (0.94 + 0.12 * (2.0 * a + seed as f64).cos()),
            center[2] + lx * sy + lz * cy,
        ]
    };

    let bot_pole = [center[0], center[1] - ry, center[2]];
    let top_pole = [center[0], center[1] + ry, center[2]];
    let bot_c = shade(col, 0.56);
    let top_c = shade(col, 1.14);

    for si in 0..sides {
        let sj = (si + 1) % sides;
        // Bottom cap fan
        let b0 = ring_pt(0, si);
        let b1 = ring_pt(0, sj);
        m.tri(bot_pole, b1, b0, bot_c);
        // Side bands
        for ri in 0..rings.len() - 1 {
            let q0 = ring_pt(ri, si);
            let q1 = ring_pt(ri, sj);
            let q2 = ring_pt(ri + 1, sj);
            let q3 = ring_pt(ri + 1, si);
            let band_c = shade(col, 0.5 * (rings[ri].2 + rings[ri + 1].2));
            let mid_x = 0.25 * (q0[0] + q1[0] + q2[0] + q3[0]) - center[0];
            let mid_y = 0.25 * (q0[1] + q1[1] + q2[1] + q3[1]) - center[1];
            let mid_z = 0.25 * (q0[2] + q1[2] + q2[2] + q3[2]) - center[2];
            facing_quad(m, q0, q1, q2, q3, [mid_x, mid_y, mid_z], band_c);
        }
        // Top cap fan
        let t0 = ring_pt(rings.len() - 1, si);
        let t1 = ring_pt(rings.len() - 1, sj);
        m.tri(top_pole, t0, t1, top_c);
    }
}

/// Compact 6-sided rounded flower floret nestled directly into foliage crowns (zero floating squares).
fn emit_bloom_cluster(m: &mut MeshArrays, p: V3, r: f64, col: Rgb) {
    let prof = [
        [0.0, p[1] - r * 0.45],
        [r * 0.90, p[1] - r * 0.15],
        [r, p[1] + r * 0.22],
        [r * 0.55, p[1] + r * 0.55],
        [0.0, p[1] + r * 0.65],
    ];
    m.lathe(p[0], p[2], &prof, 6, col, None, None);
}

/// Cascading curtain of glossy English ivy draping tightly down over a retaining wall or crib wall.
fn emit_ivy_curtain(m: &mut MeshArrays, center: [f64; 2], dir: [f64; 2], span_m: f64, top_y: f64, drop_m: f64, seed: usize) {
    let right = [-dir[1], dir[0]];
    let n_clusters = (span_m * 2.6).round().max(3.0) as usize;
    for k in 0..n_clusters {
        let t = (k as f64 + 0.5) / n_clusters as f64 - 0.5;
        let along = t * span_m;
        for r in 0..2 {
            let rf = r as f64 * 0.55;
            let side_off = (0.14 + 0.08 * hash_u(seed as i64 + r as i64, k as i64, 19)) * if (k + r) % 2 == 0 { 1.0 } else { -1.0 };
            let px = center[0] + dir[0] * along + right[0] * side_off;
            let pz = center[1] + dir[1] * along + right[1] * side_off;
            let py = top_y + 0.04 - rf * drop_m * (0.7 + 0.4 * hash_u(seed as i64, k as i64 * 7 + r as i64, 23));
            let leaf_c = match (k + r) % 3 {
                0 => srgb_hex(0x285224),
                1 => srgb_hex(0x1d401b),
                _ => srgb_hex(0x336029),
            };
            emit_foliage_lobe(m, [px, py, pz], 0.24, 0.14, 0.18, dir[1].atan2(dir[0]), leaf_c, seed + k * 7 + r);
        }
    }
}

/// Graceful arched sword-fern rosette (multiple 4-segment slender tapering fronds).
fn emit_fern_rosette(m: &mut MeshArrays, base: V3, radius: f64, n_fronds: usize, seed: usize) {
    let base_g = srgb_hex(0x2f5e24);
    let tip_g = srgb_hex(0x4b8030);
    for i in 0..n_fronds {
        let ang = TAU * (i as f64 / n_fronds as f64) + 0.35 * hash_u(seed as i64, i as i64, 41);
        let len = radius * (0.78 + 0.34 * hash_u(seed as i64, i as i64, 43));
        let lift = len * (0.44 + 0.24 * hash_u(seed as i64, i as i64, 47));
        let (dx, dz) = (ang.cos(), ang.sin());
        let (rx, rz) = (-dz, dx);
        let segs = 4;
        for s in 0..segs {
            let t0 = s as f64 / segs as f64;
            let t1 = (s + 1) as f64 / segs as f64;
            let y0 = base[1] + lift * (2.1 * t0 - 1.35 * t0 * t0);
            let y1 = base[1] + lift * (2.1 * t1 - 1.35 * t1 * t1);
            let r0 = len * t0;
            let r1 = len * t1;
            let w0 = len * 0.115 * (0.30 + (t0 * PI).sin());
            let w1 = len * 0.115 * (0.30 + (t1 * PI).sin()) * (1.0 - 0.65 * t1);
            let col = [
                base_g[0] + (tip_g[0] - base_g[0]) * t1,
                base_g[1] + (tip_g[1] - base_g[1]) * t1,
                base_g[2] + (tip_g[2] - base_g[2]) * t1,
            ];
            let shade_f = 0.80 + 0.28 * t1;
            // Slightly V-folded frond blades so each fern catches sunlight along both sides
            let c0 = [base[0] + dx * r0, y0, base[2] + dz * r0];
            let c1 = [base[0] + dx * r1, y1, base[2] + dz * r1];
            let l0 = [c0[0] - rx * w0, y0 + w0 * 0.18, c0[2] - rz * w0];
            let l1 = [c1[0] - rx * w1, y1 + w1 * 0.14, c1[2] - rz * w1];
            let rr0 = [c0[0] + rx * w0, y0 + w0 * 0.18, c0[2] + rz * w0];
            let rr1 = [c1[0] + rx * w1, y1 + w1 * 0.14, c1[2] + rz * w1];
            double_quad(m, c0, l0, l1, c1, shade(col, shade_f));
            double_quad(m, c0, c1, rr1, rr0, shade(col, shade_f * 0.93));
        }
    }
}

/// Towering Dicksonia tree fern (fibrous dark trunk + wide arching umbrella of 10 fronds).
fn emit_tree_fern(b: &mut Builder, base: V3, trunk_h: f64, crown_r: f64, seed: usize) {
    let lean_x = (hash_u(seed as i64, 1, 53) - 0.5) * 0.35;
    let lean_z = (hash_u(seed as i64, 2, 59) - 0.5) * 0.35;
    let top = [base[0] + lean_x, base[1] + trunk_h, base[2] + lean_z];
    cylinder_seg(&mut b.trunks, [base[0], base[1] - 0.55, base[2]], top, 0.16, 0.12, 6, srgb_hex(0x473528));
    emit_fern_rosette(&mut b.foliage, top, crown_r, 10, seed + 100);
}

/// Architectural blue-green Agave / Cordyline succulent rosette (photo ref 01 & 05).
fn emit_agave_rosette(m: &mut MeshArrays, base: V3, radius: f64, seed: usize) {
    let agave_c = srgb_hex(0x4e7463); // dusty coastal blue-green agave
    for i in 0..12 {
        let ang = TAU * (i as f64 / 12.0) + 0.25 * hash_u(seed as i64, i as i64, 67);
        let elev = if i % 3 == 0 { 0.78 } else if i % 3 == 1 { 0.45 } else { 0.18 };
        let len = radius * (0.72 + 0.32 * hash_u(seed as i64, i as i64, 71));
        let (dx, dz) = (ang.cos(), ang.sin());
        let (rx, rz) = (-dz, dx);
        let tip = [base[0] + dx * len * (1.0 - elev * 0.35), base[1] + len * elev, base[2] + dz * len * (1.0 - elev * 0.35)];
        let mid = [base[0] + dx * len * 0.45, base[1] + len * elev * 0.55, base[2] + dz * len * 0.45];
        let bw = radius * 0.14;
        let col = shade(agave_c, 0.84 + 0.28 * elev);
        m.tri([base[0] - rx * bw, base[1], base[2] - rz * bw], [mid[0] - rx * bw * 0.7, mid[1], mid[2] - rz * bw * 0.7], tip, col);
        m.tri([base[0] + rx * bw, base[1], base[2] + rz * bw], tip, [mid[0] + rx * bw * 0.7, mid[1], mid[2] + rz * bw * 0.7], shade(col, 0.92));
    }
}

/// Lush flowering cottage shrub (climbing/bush roses, blue Ceanothus, hydrangea, calla lilies)
/// using grounded overlapping volumetric foliage mounds + nestled floret beads (zero floating cards).
fn emit_flowering_shrub(b: &mut Builder, base: V3, radius: f64, height: f64, flower_hex: u32, seed: usize) {
    let leaf_dark = srgb_hex(0x234720);
    let leaf_mid = srgb_hex(0x325e28);
    let bloom = srgb_hex(flower_hex);
    // Grounded multi-lobe organic shrub mass seated firmly into soil (base[1] - 0.18)
    let core_c = [base[0], base[1] + height * 0.42, base[2]];
    emit_foliage_lobe(&mut b.foliage, core_c, radius * 0.85, height * 0.56, radius * 0.80, hash_u(seed as i64, 1, 83) * TAU, leaf_dark, seed);
    for k in 0..3 {
        let a = TAU * (k as f64 / 3.0) + hash_u(seed as i64, k as i64, 89);
        let ox = a.cos() * radius * 0.42;
        let oz = a.sin() * radius * 0.42;
        let lc = [base[0] + ox, base[1] + height * (0.34 + 0.18 * hash_u(seed as i64, k as i64, 97)), base[2] + oz];
        let lr = radius * (0.50 + 0.16 * hash_u(seed as i64, k as i64, 101));
        let lh = height * (0.40 + 0.16 * hash_u(seed as i64, k as i64, 103));
        emit_foliage_lobe(&mut b.foliage, lc, lr, lh, lr * 0.92, a, leaf_mid, seed + k * 13 + 5);
        // Nestled rounded blossom clusters seated right on the sunlit upper lobe surface
        for bi in 0..2 {
            let ba = a + (bi as f64 - 0.5) * 1.1;
            let bp = [lc[0] + ba.cos() * lr * 0.58, lc[1] + lh * 0.68, lc[2] + ba.sin() * lr * 0.58];
            let br = 0.055 + 0.025 * hash_u(seed as i64 + k as i64, bi as i64, 131);
            emit_bloom_cluster(&mut b.blossoms, bp, br, shade(bloom, 0.90 + 0.18 * hash_u(seed as i64, k as i64 + bi as i64, 137)));
        }
    }
}

/// Iconic Filbert Steps Angel's Trumpet (`Brugmansia`) small tree with anchored leafy
/// crown lobes on every branch tip and delicately sculpted 10-sided hanging trumpet bells.
fn emit_angels_trumpet(b: &mut Builder, base: V3, height: f64, lean_dir: [f64; 2], trumpet_hex: u32, seed: usize) {
    let bark = srgb_hex(0x5b4d3e);
    let leaf_c = srgb_hex(0x345e27);
    let bell_c = srgb_hex(trumpet_hex);
    let fork = [base[0] + lean_dir[0] * 0.45, base[1] + height * 0.54, base[2] + lean_dir[1] * 0.45];
    cylinder_seg(&mut b.trunks, [base[0], base[1] - 0.6, base[2]], fork, 0.080, 0.052, 7, bark);
    for bi in 0..5 {
        let a = TAU * (bi as f64 / 5.0) + hash_u(seed as i64, bi as i64, 149);
        let tip = [
            fork[0] + lean_dir[0] * 0.62 + a.cos() * 0.88,
            base[1] + height * (0.84 + 0.15 * hash_u(seed as i64, bi as i64, 151)),
            fork[2] + lean_dir[1] * 0.62 + a.sin() * 0.88,
        ];
        cylinder_seg(&mut b.trunks, fork, tip, 0.044, 0.020, 6, shade(bark, 1.04));
        // Anchored volumetric leafy clusters directly on mid-branch and branch tip (zero disconnected triangles)
        let mid_b = lerp3(fork, tip, 0.62);
        emit_foliage_lobe(&mut b.foliage, [mid_b[0], mid_b[1] + 0.12, mid_b[2]], 0.36, 0.22, 0.32, a, shade(leaf_c, 0.92), seed + bi * 11);
        emit_foliage_lobe(&mut b.foliage, [tip[0], tip[1] + 0.10, tip[2]], 0.42, 0.25, 0.38, a + 0.5, leaf_c, seed + bi * 11 + 3);
        // Smooth 10-sided pendant flared trumpet blossoms hanging directly below the leafy canopy
        for ti in 0..2 {
            let tp = lerp3(mid_b, tip, 0.35 + 0.50 * ti as f64);
            let tx = tp[0] + (hash_u(seed as i64 + bi as i64, ti as i64, 163) - 0.5) * 0.20;
            let tz = tp[2] + (hash_u(seed as i64 + bi as i64, ti as i64, 167) - 0.5) * 0.20;
            let ty = tp[1] - 0.02;
            let bell_prof = [
                [0.064, ty - 0.18],
                [0.042, ty - 0.14],
                [0.024, ty - 0.08],
                [0.014, ty - 0.02],
                [0.006, ty],
            ];
            b.blossoms.lathe(tx, tz, &bell_prof, 10, shade(bell_c, 0.92 + 0.12 * ti as f64), None, None);
        }
    }
}

/// Multi-branching overhanging Telegraph Hill garden tree (gnarled coastal oak,
/// flowering pink camellia, purple Tibouchina, or slender cypress) with sculpted
/// volumetric multi-lobe crowns anchored directly onto every branch (zero floating triangles).
fn emit_garden_tree(
    b: &mut Builder,
    base: V3,
    height: f64,
    crown_r: f64,
    lean_dir: [f64; 2],
    leaf_hex: u32,
    blossom_hex: Option<u32>,
    cypress: bool,
    seed: usize,
) {
    let bark = srgb_hex(0x4b3f33);
    let leaf_c = srgb_hex(leaf_hex);

    if cypress {
        // Tall slender Italian/Monterey cypress spire built from seamlessly stacked sculpted lobes
        cylinder_seg(&mut b.trunks, [base[0], base[1] - 0.9, base[2]], [base[0], base[1] + height * 0.85, base[2]], 0.17, 0.045, 7, bark);
        let tiers = 9usize;
        for ti in 0..tiers {
            let f = ti as f64 / (tiers - 1) as f64;
            let ty = base[1] + height * (0.22 + 0.72 * f);
            let tr = crown_r * (1.0 - f * 0.72) * (0.68 + 0.32 * (f * PI).sin());
            let ry = height * 0.14 * (1.0 - 0.35 * f);
            emit_foliage_lobe(&mut b.foliage, [base[0], ty, base[2]], tr, ry, tr * 0.94, ti as f64 * 0.85, shade(leaf_c, 0.82 + 0.24 * f), seed + ti * 7);
        }
        return;
    }

    // Gnarled curved main trunk leaning gently over the Filbert Steps
    let trunk_mid = [base[0] + lean_dir[0] * 0.45, base[1] + height * 0.32, base[2] + lean_dir[1] * 0.45];
    let trunk_fork = [base[0] + lean_dir[0] * 1.10, base[1] + height * 0.56, base[2] + lean_dir[1] * 1.10];
    let r_base = (height * 0.030).clamp(0.13, 0.25);
    cylinder_seg(&mut b.trunks, [base[0], base[1] - 1.1, base[2]], trunk_mid, r_base, r_base * 0.80, 8, bark);
    cylinder_seg(&mut b.trunks, trunk_mid, trunk_fork, r_base * 0.80, r_base * 0.58, 8, shade(bark, 1.04));

    // Central upper crown mass anchoring the canopy core over the main fork
    emit_foliage_lobe(
        &mut b.foliage,
        [trunk_fork[0] + lean_dir[0] * 0.35, base[1] + height * 0.80, trunk_fork[2] + lean_dir[1] * 0.35],
        crown_r * 0.56,
        height * 0.20,
        crown_r * 0.52,
        hash_u(seed as i64, 3, 173) * TAU,
        shade(leaf_c, 0.95),
        seed + 99,
    );

    // 5 spreading primary boughs, each capped by overlapping rounded foliage lobes directly on the branch
    let n_boughs = 5;
    for bi in 0..n_boughs {
        let ang = TAU * (bi as f64 / n_boughs as f64) + hash_u(seed as i64, bi as i64, 173) * 0.55;
        let reach = crown_r * (0.62 + 0.28 * hash_u(seed as i64, bi as i64, 179));
        let top_y = base[1] + height * (0.74 + 0.22 * hash_u(seed as i64, bi as i64, 181));
        let b_mid = [
            trunk_fork[0] + ang.cos() * reach * 0.54 + lean_dir[0] * 0.42,
            0.5 * (trunk_fork[1] + top_y) + 0.18,
            trunk_fork[2] + ang.sin() * reach * 0.54 + lean_dir[1] * 0.42,
        ];
        let b_end = [
            trunk_fork[0] + ang.cos() * reach + lean_dir[0] * 0.72,
            top_y,
            trunk_fork[2] + ang.sin() * reach + lean_dir[1] * 0.72,
        ];
        cylinder_seg(&mut b.trunks, trunk_fork, b_mid, r_base * 0.46, r_base * 0.28, 6, bark);
        cylinder_seg(&mut b.trunks, b_mid, b_end, r_base * 0.28, r_base * 0.14, 5, shade(bark, 1.06));

        let mid_r = crown_r * (0.36 + 0.08 * hash_u(seed as i64, bi as i64, 191));
        let end_r = crown_r * (0.44 + 0.12 * hash_u(seed as i64, bi as i64, 193));
        let tone = 0.88 + 0.22 * hash_u(seed as i64, bi as i64, 197);
        emit_foliage_lobe(&mut b.foliage, [b_mid[0], b_mid[1] + mid_r * 0.28, b_mid[2]], mid_r, mid_r * 0.62, mid_r * 0.90, ang, shade(leaf_c, tone * 0.90), seed + bi * 17 + 1);
        emit_foliage_lobe(&mut b.foliage, [b_end[0], b_end[1] + end_r * 0.22, b_end[2]], end_r, end_r * 0.64, end_r * 0.92, ang + 0.7, shade(leaf_c, tone), seed + bi * 17 + 5);

        // Nestled camellia / purple Tibouchina blossom clusters embedded directly onto the outer lobe surface
        if let Some(b_hex) = blossom_hex {
            let bc = srgb_hex(b_hex);
            for si in 0..3 {
                let ba = ang + (si as f64 - 1.0) * 1.1;
                let bp = [
                    b_end[0] + ba.cos() * end_r * 0.76,
                    b_end[1] + end_r * (0.22 + 0.26 * (si % 2) as f64),
                    b_end[2] + ba.sin() * end_r * 0.76,
                ];
                emit_bloom_cluster(&mut b.blossoms, bp, 0.085, shade(bc, 0.92 + 0.16 * (si as f64 / 2.0)));
            }
        }
    }
}

/// Populate dense, multi-layered Telegraph Hill cottage gardens across the entire
/// Filbert Steps corridor (Lower bluff, Napier Lane, Grace Marchant Garden,
/// Darrell Place, Montgomery overlook, and Filbert Steps Garden).
fn build_garden_flora(b: &mut Builder, ground: &dyn Fn(f64, f64) -> f64) {
    // 1. Rich dark garden soil mulch terraces inside Grace Marchant Garden & Filbert Steps Garden
    for &(cx, cz, rx, rz, yaw) in &[
        (1355.0_f64, -2657.8_f64, 12.0_f64, 4.0_f64, 0.14_f64),
        (1341.0, -2655.6, 8.5, 4.5, 0.14),
        (1366.5, -2661.0, 6.5, 2.2, 0.14),
        (1268.0, -2648.6, 13.0, 2.8, 0.14),
        (1265.0, -2640.5, 11.0, 2.5, 0.14),
    ] {
        let c = plan([cx, cz]);
        let (cy, sy) = (yaw.cos(), yaw.sin());
        let nx = 5usize;
        let nz = 3usize;
        for ix in 0..nx {
            for iz in 0..nz {
                let u0 = -1.0 + 2.0 * ix as f64 / nx as f64;
                let u1 = -1.0 + 2.0 * (ix + 1) as f64 / nx as f64;
                let v0 = -1.0 + 2.0 * iz as f64 / nz as f64;
                let v1 = -1.0 + 2.0 * (iz + 1) as f64 / nz as f64;
                let pt = |u: f64, v: f64| -> V3 {
                    let x = c[0] + u * rx * cy - v * rz * sy;
                    let z = c[1] + u * rx * sy + v * rz * cy;
                    [x, ground(x, z) + 0.06, z]
                };
                up_quad(&mut b.garden_soil, pt(u0, v0), pt(u1, v0), pt(u1, v1), pt(u0, v1), srgb_hex(0x3a2e22));
            }
        }
    }

    // 2. Hero overhanging garden trees (casting dappled sunlight across wooden & concrete steps!)
    let trees: &[([f64; 2], f64, f64, [f64; 2], u32, Option<u32>, bool)] = &[
        // Lower bluff palms/trees framing Sansome cliff steps
        ([1401.0, -2662.2], 7.4, 2.8, [-0.3, -0.7], 0x2f5a27, None, false),
        ([1388.5, -2663.0], 7.8, 2.9, [0.1, -0.8], 0x35642a, Some(0xd86b72), false), // flowering pink camellia
        ([1383.5, -2670.2], 9.2, 1.2, [0.0, 0.0], 0x244622, None, true),             // slender cypress
        // Napier Lane & lower wooden steps canopy (purple Tibouchina + pink camellia + green coastal oak!)
        ([1375.6, -2668.2], 7.2, 2.9, [-0.1, 0.85], 0x315f29, Some(0x7c48b8), false), // purple Tibouchina (photo 01)
        ([1371.8, -2660.8], 7.6, 3.0, [0.1, -0.85], 0x2e5826, Some(0xdc6e78), false), // flowering camellia (photo 06)
        ([1361.8, -2666.8], 8.2, 3.2, [-0.1, 0.85], 0x2b5324, None, false),
        ([1356.5, -2659.2], 7.4, 2.8, [0.0, -0.85], 0x38662c, Some(0xe68488), false),
        ([1349.5, -2665.2], 8.4, 3.1, [0.1, 0.80], 0x2a5223, None, false),
        // Grace Marchant Garden & Darrell Place towering canopy (photo ref 06, 07, 10)
        ([1339.2, -2655.6], 8.8, 3.4, [-0.2, -0.65], 0x336028, None, false),
        ([1330.6, -2655.8], 7.8, 3.0, [0.65, 0.15], 0x2d5925, Some(0xd46a74), false),
        ([1337.2, -2647.5], 9.6, 1.3, [0.0, 0.0], 0x234420, None, true),             // tall cypress framing Bay view
        ([1323.5, -2652.8], 8.2, 3.1, [0.0, 0.80], 0x36652c, None, false),
        ([1319.8, -2644.2], 8.6, 3.2, [0.1, -0.75], 0x325e29, None, false),          // Montgomery overlook canopy
        // Upper Filbert Steps Garden overhanging trees toward Telegraph Hill Blvd / Coit Tower
        ([1276.8, -2642.2], 8.0, 3.0, [0.0, -0.85], 0x2c5625, None, false),
        ([1269.5, -2650.2], 7.8, 2.9, [0.0, 0.85], 0x34622a, Some(0x8054b8), false),
        ([1257.2, -2640.2], 8.4, 3.2, [0.0, -0.85], 0x295023, None, false),
        ([1249.5, -2648.6], 8.2, 3.0, [0.0, 0.85], 0x315e28, None, false),
        ([1236.5, -2639.0], 8.5, 3.2, [0.2, 0.75], 0x2d5826, None, false),
        ([1220.0, -2632.0], 8.8, 3.3, [0.1, -0.70], 0x2a5224, None, false),
    ];
    for (i, &(raw_p, h, r, lean, lhex, bhex, cyp)) in trees.iter().enumerate() {
        if inside_existing_building_raw(raw_p[0], raw_p[1], 0.4)
            || inside_filbert_cottage_raw(raw_p[0], raw_p[1], 0.4)
            || on_stair_walkway_raw(raw_p[0], raw_p[1], 1.35)
        {
            continue;
        }
        let p = plan(raw_p);
        emit_garden_tree(b, [p[0], ground(p[0], p[1]), p[1]], h, r, lean, lhex, bhex, cyp, i + 10);
    }

    // 3. Signature Angel's Trumpet (`Brugmansia`) trees hanging golden-yellow, white & coral bells over the steps!
    let trumpets: &[([f64; 2], [f64; 2], u32)] = &[
        ([1370.8, -2667.8], [0.0, 0.65], 0xf0ead6),  // white hanging Brugmansia framing Napier Lane corner (clear of climb view)
        ([1363.2, -2660.6], [0.0, -0.65], 0xebd05a), // golden-yellow Angel's Trumpet
        ([1346.4, -2661.8], [0.0, 0.65], 0xe68d80),  // coral-pink Angel's Trumpet
        ([1331.4, -2653.4], [0.65, 0.0], 0xecd262),  // yellow Angel's Trumpet at Grace Marchant dogleg
        ([1272.2, -2648.4], [0.0, 0.65], 0xf0ead6),  // white Brugmansia flanking upper concrete stairs
    ];
    for (i, &(raw_p, lean, hex)) in trumpets.iter().enumerate() {
        if inside_existing_building_raw(raw_p[0], raw_p[1], 0.2)
            || inside_filbert_cottage_raw(raw_p[0], raw_p[1], 0.25)
            || on_stair_walkway_raw(raw_p[0], raw_p[1], 1.15)
        {
            continue;
        }
        let p = plan(raw_p);
        emit_angels_trumpet(b, [p[0], ground(p[0], p[1]), p[1]], 3.2, lean, hex, i + 300);
    }

    // 4. Deterministic dense corridor-border garden planting along EVERY stair & lane segment:
    //    sword ferns, tree ferns, flowering roses, blue Ceanothus, white calla lilies, and sculptural agaves!
    let all_runs: &[(&[[f64; 2]], f64)] = &[
        (LOWER_CONCRETE_PTS, 2.4),
        (WOODEN_MAIN_LOWER, 2.3),
        (WOODEN_GARDEN_DOGLEG, 2.4),
        (WOODEN_MAIN_UPPER, 2.3),
        (NAPIER_LANE_PTS, 1.9),
        (DARRELL_PLACE_PTS, 2.0),
        (UPPER_CONCRETE_72_PTS, 2.4),
        (UPPER_GARDEN_WALK_PTS, 2.2),
    ];

    let flower_palette: [u32; 6] = [
        0xe05570, // vivid coral-pink climbing rose (photo 05)
        0xf0d66d, // Banksia pale yellow rose (photo 02 & 05)
        0x5a52b8, // California lilac / blue Ceanothus (photo 02)
        0xf0ede6, // crisp white Calla lily (photo 01 & 02)
        0xc43850, // crimson rose (photo 01)
        0xd888a4, // blush-peach garden rose (photo 01)
    ];

    let mut plant_id = 500usize;
    for &(run, base_off) in all_runs {
        for seg in run.windows(2) {
            let len = dist2(seg[0], seg[1]);
            if len < 0.8 {
                continue;
            }
            let dir = [(seg[1][0] - seg[0][0]) / len, (seg[1][1] - seg[0][1]) / len];
            let right = [-dir[1], dir[0]];
            let n_steps = (len / 2.35).ceil().max(1.0) as usize;
            for k in 0..n_steps {
                let t = (k as f64 + 0.5) / n_steps as f64;
                let base_c = lerp2(seg[0], seg[1], t);
                for &side in &[-1.0_f64, 1.0] {
                    plant_id += 1;
                    let off = base_off + 1.8 * hash_u(plant_id as i64, 1, 223);
                    let raw_p = [base_c[0] + right[0] * off * side, base_c[1] + right[1] * off * side];
                    if inside_existing_building_raw(raw_p[0], raw_p[1], 0.35)
                        || inside_filbert_cottage_raw(raw_p[0], raw_p[1], 0.35)
                        || on_stair_walkway_raw(raw_p[0], raw_p[1], 1.25)
                    {
                        continue;
                    }
                    let wp = plan(raw_p);
                    let gy = ground(wp[0], wp[1]);
                    let kind = hash_u(plant_id as i64, 7, 227);
                    if kind < 0.32 {
                        let rad = 0.72 + 0.48 * hash_u(plant_id as i64, 9, 229);
                        emit_fern_rosette(&mut b.foliage, [wp[0], gy + 0.04, wp[1]], rad, 8, plant_id);
                    } else if kind < 0.44 {
                        let th = 1.15 + 0.95 * hash_u(plant_id as i64, 11, 233);
                        emit_tree_fern(b, [wp[0], gy, wp[1]], th, 1.35, plant_id);
                    } else if kind < 0.84 {
                        let r = 0.85 + 0.55 * hash_u(plant_id as i64, 13, 239);
                        let h = 1.05 + 0.85 * hash_u(plant_id as i64, 15, 241);
                        let fhex = flower_palette[plant_id % flower_palette.len()];
                        emit_flowering_shrub(b, [wp[0], gy, wp[1]], r, h, fhex, plant_id);
                    } else {
                        let r = 0.65 + 0.42 * hash_u(plant_id as i64, 17, 251);
                        emit_agave_rosette(&mut b.foliage, [wp[0], gy + 0.02, wp[1]], r, plant_id);
                    }
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Top-level Assembly & Build-Once Disk Cache
// ---------------------------------------------------------------------------

/// Build Filbert Street Steps fresh on the runtime `ground` height function.
pub fn build(ground: &dyn Fn(f64, f64) -> f64) -> FilbertSteps {
    if !enabled() {
        return FilbertSteps::default();
    }
    let std = match StairStandards::load() {
        Ok(s) => s,
        Err(e) => {
            eprintln!("filbert-steps: CaStandards error: {e:#}");
            return FilbertSteps::default();
        }
    };

    let mut b = Builder::new();
    let mut step_counter = 1usize;

    // 1. Lower Sansome switchback + steep concrete bluff stairs on concrete piers
    build_sansome_switchback(&mut b, &std, ground, &mut step_counter);
    build_concrete_stair_run(
        &mut b,
        LOWER_CONCRETE_PTS,
        std.alley_width_min,
        0.38,
        RailStyle::LowerPicket,
        Some(RailStyle::LowerPicket),
        false,
        false,
        true, // steep quarry cliff: concrete pier bents embedded deeply into bluff
        &std,
        ground,
        &mut step_counter,
    );

    // 2. Iconic wooden plank Filbert Steps (open north rail at Napier Lane & Darrell Place T-junctions!)
    let lower_north_openings: &[([f64; 2], f64)] = &[
        ([1373.91, -2664.65], 1.15), // Napier Lane T-junction opening
        ([1333.00, -2659.14], 1.15), // Darrell Place T-junction opening
    ];
    let dogleg_west_openings: &[([f64; 2], f64)] = &[([1334.33, -2650.56], 1.25)];
    build_wooden_stair_run(&mut b, WOODEN_MAIN_LOWER, std.alley_width_min * 1.04, false, lower_north_openings, &[], &std, ground, &mut step_counter);
    build_wooden_stair_run(&mut b, WOODEN_GARDEN_DOGLEG, std.alley_width_min * 1.18, false, dogleg_west_openings, &[], &std, ground, &mut step_counter);
    build_wooden_stair_run(&mut b, WOODEN_MAIN_UPPER, std.alley_width_min * 1.04, true, &[], &[], &std, ground, &mut step_counter);

    // 3. Napier Lane wooden boardwalk & Darrell Place hillside lane
    build_napier_and_darrell(&mut b, &std, ground);

    // 4. Montgomery St east & west concrete approaches (keeping Montgomery carriageway open!)
    build_concrete_stair_run(
        &mut b,
        MONTGOMERY_EAST_STEPS,
        std.alley_width_min,
        0.38,
        RailStyle::LowerPipe,
        Some(RailStyle::LowerPipe),
        false,
        false,
        false,
        &std,
        ground,
        &mut step_counter,
    );
    build_concrete_stair_run(
        &mut b,
        MONTGOMERY_WEST_NORTH,
        std.alley_width_min * 0.92,
        0.92,
        RailStyle::LowerPipe,
        Some(RailStyle::LowerPipe),
        false,
        false,
        false,
        &std,
        ground,
        &mut step_counter,
    );
    build_concrete_stair_run(
        &mut b,
        MONTGOMERY_WEST_SOUTH,
        std.alley_width_min * 0.92,
        0.92,
        RailStyle::LowerPipe,
        Some(RailStyle::LowerPipe),
        false,
        false,
        false,
        &std,
        ground,
        &mut step_counter,
    );

    // 5. Upper 72-step concrete Filbert Steps & Telegraph Hill Blvd walk toward Coit Tower
    // Elevated +0.95 m above raw DEM with -2.8 m embedded concrete cheek walls/carriage so
    // 2 m rendered terrain relief and tall lawn_blades grass never poke through upper steps!
    build_concrete_stair_run(
        &mut b,
        UPPER_CONCRETE_72_PTS,
        std.throughway_default * 1.16,
        0.95,
        RailStyle::UpperConcreteGreenPipe,
        Some(RailStyle::UpperConcreteGreenPipe),
        false,
        true, // heavy ivy cascade along shaded north/right cheek wall (photo ref 08)
        false,
        &std,
        ground,
        &mut step_counter,
    );
    build_concrete_stair_run(
        &mut b,
        UPPER_GARDEN_WALK_PTS,
        std.throughway_default,
        0.95,
        RailStyle::UpperConcreteGreenPipe,
        None,
        false,
        true,
        false,
        &std,
        ground,
        &mut step_counter,
    );

    // 6. Hero streetscape vignettes, historic Telegraph Hill cottages, signage, bench, call box & lamps
    build_hero_vignettes(&mut b, &std, ground);

    // 7. Lush multi-layered Telegraph Hill garden flora & dappled canopy
    build_garden_flora(&mut b, ground);

    // Finalize all meshes tagged into shared 4K CC0 PBR materials
    let mut structures = Vec::new();
    let mut push = |name: &str, cast: bool, mat: Material, m: MeshArrays| {
        let f = m.freeze();
        if !f.is_empty() {
            structures.push(Structure { cast, footway: false, kit: None, name: name.into(), material: mat, mesh: f });
        }
    };

    push(
        "filbert-steps:timber-stairs:wood",
        true,
        Material { surface: Some("lm-timber-plank".into()), ..plain_material(0.78, 0.0, "facade-masonry") },
        b.timber_stairs,
    );
    push(
        "filbert-steps:redwood-rails:wood",
        true,
        Material { surface: Some("lm-redwood-bench".into()), ..plain_material(0.70, 0.0, "facade-masonry") },
        b.redwood_rails,
    );
    push(
        "filbert-steps:concrete-stairs:concrete",
        true,
        Material { surface: Some("lm-park-concrete".into()), ..plain_material(0.84, 0.0, "facade-masonry") },
        b.concrete_stairs,
    );
    push(
        "filbert-steps:brick-landings:brick",
        true,
        Material { surface: Some("lm-aged-brick".into()), ..plain_material(0.86, 0.0, "facade-masonry") },
        b.brick_landings,
    );
    push(
        "filbert-steps:stone-walls:granite",
        true,
        Material { surface: Some("lm-basalt-rockery".into()), ..plain_material(0.88, 0.0, "facade-masonry") },
        b.stone_walls,
    );
    push(
        "filbert-steps:cottage-shingle:wood",
        true,
        Material { surface: Some("lm-cedar-shingle".into()), ..plain_material(0.85, 0.0, "facade-masonry") },
        b.cottage_shingle,
    );
    push(
        "filbert-steps:cottage-clapboard:wood",
        true,
        Material { surface: Some("lm-victorian-woodwork".into()), ..plain_material(0.72, 0.0, "facade-painted") },
        b.cottage_woodwork,
    );
    push(
        "filbert-steps:metal-rails:steel",
        true,
        Material { surface: Some("lm-forged-iron".into()), ..plain_material(0.38, 0.48, "painted-metal") },
        b.metal_rails,
    );
    push(
        "filbert-steps:painted-steel:steel",
        true,
        Material { surface: Some("painted-steel".into()), ..plain_material(0.36, 0.24, "painted-metal") },
        b.painted_steel,
    );
    push(
        "filbert-steps:terracotta:stone",
        true,
        Material { surface: Some("lm-terracotta".into()), ..plain_material(0.82, 0.0, "facade-masonry") },
        b.terracotta,
    );
    push(
        "filbert-steps:garden-soil:planting",
        false,
        Material { surface: Some("garden-soil".into()), ..plain_material(0.96, 0.0, "sidewalk") },
        b.garden_soil,
    );
    push(
        "filbert-steps:trunks:planting",
        true,
        plain_material(0.92, 0.0, "facade-masonry"),
        b.trunks,
    );
    push(
        "filbert-steps:foliage:park",
        true,
        plain_material(0.68, 0.0, "facade-painted"),
        b.foliage,
    );
    push(
        "filbert-steps:blossoms:leaves",
        false,
        plain_material(0.62, 0.0, "facade-painted"),
        b.blossoms,
    );
    push(
        "filbert-steps:glass",
        false,
        Material { draw: Some("glass-pane".into()), ..plain_material(0.08, 0.0, "facade-glass") },
        b.glass,
    );

    let wire_frozen = b.wires.freeze();
    let wire_tris = wire_frozen.triangles();
    let wire_landmark = (!wire_frozen.is_empty()).then(|| {
        let (mut mn, mut mx) = ([f32::MAX; 3], [f32::MIN; 3]);
        for p in wire_frozen.positions.chunks_exact(3) {
            for k in 0..3 {
                mn[k] = mn[k].min(p[k]);
                mx[k] = mx[k].max(p[k]);
            }
        }
        let anchor = [((mn[0] + mx[0]) * 0.5) as f64, ((mn[2] + mx[2]) * 0.5) as f64];
        let wire_mat = Material { wire: true, ..plain_material(0.45, 0.15, "painted-metal") };
        Landmark {
            id: "filbert-steps-wires".into(),
            name: "Filbert Street Steps overhead utility wires".into(),
            version: "eo-native-filbert-steps-v1".into(),
            anchor,
            box_min: mn,
            box_max: mx,
            draws: vec![Draw { key: "wires".into(), role: Role::Near, material: wire_mat, mesh: wire_frozen }],
            colliders: Vec::new(),
            stats: serde_json::json!({ "wireTriangles": wire_tris }),
            build_ms: 0.0,
        }
    });

    let triangles = structures.iter().map(|s| s.mesh.triangles()).sum::<usize>() + wire_tris;
    FilbertSteps {
        structures,
        wire_landmark,
        lights: b.lights,
        walk_faces: b.walk_faces,
        barrier_faces: b.barrier_faces,
        triangles,
    }
}

/// Build-once startup entry point: reads `<cache>/filbert-steps/<key>.eofst`
/// on warm launches (skipping geometry generation) unless `--no-filbert-steps-cache`
/// or `--no-cache` was passed.
pub fn build_cached(ground: &dyn Fn(f64, f64) -> f64) -> FilbertSteps {
    if !enabled() {
        return FilbertSteps::default();
    }
    let t0 = Instant::now();
    let key = cache_key(ground);
    let cache_path = cache_file_path(&eo_data::native_cache_dir(), &key);

    if cache_read_enabled() {
        if let Ok(bytes) = std::fs::read(&cache_path) {
            if let Ok(loaded) = deserialize_cache(&key, &bytes) {
                eprintln!(
                    "startup: filbert-steps warm cache hit {} tris ({:.1} ms)",
                    loaded.triangles,
                    t0.elapsed().as_secs_f64() * 1e3
                );
                return loaded;
            }
        }
    }

    let built = build(ground);
    if cache_write_enabled() {
        if let Some(parent) = cache_path.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        let bytes = serialize_cache(&key, &built);
        let tmp = cache_path.with_extension(format!("tmp.{}", std::process::id()));
        if std::fs::write(&tmp, &bytes).is_ok() {
            let _ = std::fs::rename(&tmp, &cache_path);
        }
    }
    let forced = if cache_read_enabled() { "" } else { " (--no-filbert-steps-cache)" };
    eprintln!(
        "startup: filbert-steps cold build {} tris ({:.1} ms){forced}",
        built.triangles,
        t0.elapsed().as_secs_f64() * 1e3
    );
    built
}

fn cache_key(ground: &dyn Fn(f64, f64) -> f64) -> String {
    let mut h = Sha256::new();
    h.update(CACHE_MAGIC);
    h.update(CACHE_FORMAT.to_le_bytes());
    h.update(SOURCE_BYTES);
    h.update(eo_data::groundscale::scale().to_bits().to_le_bytes());
    h.update(eo_data::groundscale::height_scale().to_bits().to_le_bytes());
    for &raw_p in CACHE_PROBES {
        let p = plan(raw_p);
        let y_mm = (ground(p[0], p[1]) * 1000.0).round() as i64;
        h.update(y_mm.to_le_bytes());
    }
    h.finalize()[..12].iter().map(|b| format!("{b:02x}")).collect()
}

fn cache_file_path(cache_root: &Path, key: &str) -> PathBuf {
    cache_root.join(CACHE_DIR).join(format!("{key}.eofst"))
}

fn put_u32(out: &mut Vec<u8>, v: u32) {
    out.extend_from_slice(&v.to_le_bytes());
}
fn put_f32(out: &mut Vec<u8>, v: f32) {
    out.extend_from_slice(&v.to_le_bytes());
}
fn put_f64(out: &mut Vec<u8>, v: f64) {
    out.extend_from_slice(&v.to_le_bytes());
}
fn put_str(out: &mut Vec<u8>, s: &str) {
    put_u32(out, s.len() as u32);
    out.extend_from_slice(s.as_bytes());
}
fn put_f32_slice(out: &mut Vec<u8>, v: &[f32]) {
    put_u32(out, v.len() as u32);
    for &x in v {
        put_f32(out, x);
    }
}
fn put_u32_slice(out: &mut Vec<u8>, v: &[u32]) {
    put_u32(out, v.len() as u32);
    for &x in v {
        put_u32(out, x);
    }
}

fn put_opt_str(out: &mut Vec<u8>, s: Option<&str>) {
    match s {
        Some(v) => {
            out.push(1);
            put_str(out, v);
        }
        None => out.push(0),
    }
}

fn put_material(out: &mut Vec<u8>, m: &Material) {
    put_f64(out, m.roughness);
    put_f64(out, m.metalness);
    put_str(out, &m.env_class);
    put_opt_str(out, m.surface.as_deref());
    put_opt_str(out, m.draw.as_deref());
    out.push(u8::from(m.wire));
    let opts = m.surface_options.as_ref().and_then(|v| serde_json::to_string(v).ok());
    put_opt_str(out, opts.as_deref());
}

fn put_frozen(out: &mut Vec<u8>, f: &Frozen) {
    put_str(out, &f.name);
    put_f32_slice(out, &f.positions);
    put_f32_slice(out, &f.normals);
    put_f32_slice(out, &f.colors);
    put_u32_slice(out, &f.indices);
    put_f64(out, f.min_y);
    put_f64(out, f.max_y);
    let has_wire = f.axes.is_some() && f.dirs.is_some() && f.radii.is_some();
    out.push(u8::from(has_wire));
    if has_wire {
        put_f32_slice(out, f.axes.as_ref().unwrap());
        put_f32_slice(out, f.dirs.as_ref().unwrap());
        put_f32_slice(out, f.radii.as_ref().unwrap());
    }
}

pub(crate) fn serialize_cache(key: &str, fs: &FilbertSteps) -> Vec<u8> {
    let mut out = Vec::with_capacity(1 << 20);
    out.extend_from_slice(CACHE_MAGIC);
    put_u32(&mut out, CACHE_FORMAT);
    put_str(&mut out, key);

    put_u32(&mut out, fs.structures.len() as u32);
    for s in &fs.structures {
        put_str(&mut out, &s.name);
        out.push(u8::from(s.cast));
        out.push(u8::from(s.footway));
        put_str(&mut out, s.kit.as_deref().unwrap_or(""));
        put_material(&mut out, &s.material);
        put_frozen(&mut out, &s.mesh);
    }

    out.push(u8::from(fs.wire_landmark.is_some()));
    if let Some(lm) = &fs.wire_landmark {
        put_str(&mut out, &lm.id);
        put_str(&mut out, &lm.name);
        put_str(&mut out, &lm.version);
        put_f64(&mut out, lm.anchor[0]);
        put_f64(&mut out, lm.anchor[1]);
        for v in lm.box_min {
            put_f32(&mut out, v);
        }
        for v in lm.box_max {
            put_f32(&mut out, v);
        }
        put_u32(&mut out, lm.draws.len() as u32);
        for d in &lm.draws {
            put_str(&mut out, &d.key);
            put_material(&mut out, &d.material);
            put_frozen(&mut out, &d.mesh);
        }
    }

    put_u32(&mut out, fs.lights.len() as u32);
    for l in &fs.lights {
        out.push(u8::from(l.meshed_lens));
        out.push(u8::from(l.covered_road));
        for v in l.pos {
            put_f64(&mut out, v);
        }
        for v in l.base {
            put_f64(&mut out, v);
        }
        for v in l.colour_linear {
            put_f32(&mut out, v);
        }
        put_f32(&mut out, l.intensity);
        put_f32(&mut out, l.range_m);
        put_f32(&mut out, l.decay);
        put_f32(&mut out, l.angle);
        put_f32(&mut out, l.penumbra);
        put_f32(&mut out, l.source_lift_m);
    }

    for tris in [&fs.walk_faces, &fs.barrier_faces] {
        put_u32(&mut out, tris.len() as u32);
        for t in tris {
            for p in t {
                for &v in p {
                    put_f32(&mut out, v);
                }
            }
        }
    }

    let digest = Sha256::digest(&out);
    out.extend_from_slice(&digest);
    out
}

struct Reader<'a> {
    b: &'a [u8],
    i: usize,
}

impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        ensure!(self.i + n <= self.b.len(), "unexpected EOF");
        let s = &self.b[self.i..self.i + n];
        self.i += n;
        Ok(s)
    }
    fn u8(&mut self) -> Result<u8> {
        Ok(self.take(1)?[0])
    }
    fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn f32(&mut self) -> Result<f32> {
        Ok(f32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn f64(&mut self) -> Result<f64> {
        Ok(f64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
    fn str(&mut self) -> Result<String> {
        let n = self.u32()? as usize;
        Ok(std::str::from_utf8(self.take(n)?)?.to_string())
    }
    fn f32_vec(&mut self) -> Result<Vec<f32>> {
        let n = self.u32()? as usize;
        let byte_len = n.checked_mul(4).context("Filbert Steps cache f32_vec length overflow")?;
        let bytes = self.take(byte_len)?;
        Ok(bytes.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect())
    }
    fn u32_vec(&mut self) -> Result<Vec<u32>> {
        let n = self.u32()? as usize;
        let byte_len = n.checked_mul(4).context("Filbert Steps cache u32_vec length overflow")?;
        let bytes = self.take(byte_len)?;
        Ok(bytes.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect())
    }
    fn opt_str(&mut self) -> Result<Option<String>> {
        if self.u8()? == 0 {
            Ok(None)
        } else {
            Ok(Some(self.str()?))
        }
    }
    fn material(&mut self) -> Result<Material> {
        let roughness = self.f64()?;
        let metalness = self.f64()?;
        let env_class = self.str()?;
        let surface = self.opt_str()?;
        let draw = self.opt_str()?;
        let wire = self.u8()? != 0;
        let surface_options = match self.opt_str()? {
            Some(s) => Some(serde_json::from_str(&s)?),
            None => None,
        };
        Ok(Material { roughness, metalness, env_class, surface, draw, wire, surface_options })
    }
    fn frozen(&mut self) -> Result<Frozen> {
        let name = self.str()?;
        let positions = self.f32_vec()?;
        let normals = self.f32_vec()?;
        let colors = self.f32_vec()?;
        let indices = self.u32_vec()?;
        let min_y = self.f64()?;
        let max_y = self.f64()?;
        let has_wire = self.u8()? != 0;
        let (axes, dirs, radii) = if has_wire {
            (Some(self.f32_vec()?), Some(self.f32_vec()?), Some(self.f32_vec()?))
        } else {
            (None, None, None)
        };
        Ok(Frozen {
            name,
            positions,
            normals,
            colors,
            indices,
            marking_quads: Vec::new(),
            pavement_quads: Vec::new(),
            lens_quads: Vec::new(),
            axes,
            dirs,
            radii,
            min_y,
            max_y,
            sky: None,
            tags: None,
        })
    }
}

pub(crate) fn deserialize_cache(expected_key: &str, bytes: &[u8]) -> Result<FilbertSteps> {
    ensure!(bytes.len() > 44, "cache too short");
    let (payload, tail) = bytes.split_at(bytes.len() - 32);
    ensure!(Sha256::digest(payload).as_slice() == tail, "cache digest mismatch");
    let mut r = Reader { b: payload, i: 0 };
    ensure!(r.take(8)? == CACHE_MAGIC, "bad magic");
    ensure!(r.u32()? == CACHE_FORMAT, "format mismatch");
    ensure!(r.str()? == expected_key, "key mismatch");

    let ns = r.u32()? as usize;
    let mut structures = Vec::with_capacity(ns);
    for _ in 0..ns {
        let name = r.str()?;
        let cast = r.u8()? != 0;
        let footway = r.u8()? != 0;
        let kit_s = r.str()?;
        let kit = (!kit_s.is_empty()).then_some(kit_s);
        let material = r.material()?;
        let mesh = r.frozen()?;
        structures.push(Structure { name, cast, footway, kit, material, mesh });
    }

    let wire_landmark = if r.u8()? != 0 {
        let id = r.str()?;
        let name = r.str()?;
        let version = r.str()?;
        let anchor = [r.f64()?, r.f64()?];
        let box_min = [r.f32()?, r.f32()?, r.f32()?];
        let box_max = [r.f32()?, r.f32()?, r.f32()?];
        let nd = r.u32()? as usize;
        let mut draws = Vec::with_capacity(nd);
        for _ in 0..nd {
            let key = r.str()?;
            let material = r.material()?;
            let mesh = r.frozen()?;
            draws.push(Draw { key, role: Role::Near, material, mesh });
        }
        let wire_tris: usize = draws.iter().map(|d| d.mesh.triangles()).sum();
        Some(Landmark {
            id,
            name,
            version,
            anchor,
            box_min,
            box_max,
            draws,
            colliders: Vec::new(),
            stats: serde_json::json!({ "wireTriangles": wire_tris }),
            build_ms: 0.0,
        })
    } else {
        None
    };

    let nl = r.u32()? as usize;
    let mut lights = Vec::with_capacity(nl);
    for _ in 0..nl {
        lights.push(LandmarkLight {
            meshed_lens: r.u8()? != 0,
            covered_road: r.u8()? != 0,
            pos: [r.f64()?, r.f64()?, r.f64()?],
            base: [r.f64()?, r.f64()?, r.f64()?],
            colour_linear: [r.f32()?, r.f32()?, r.f32()?],
            intensity: r.f32()?,
            range_m: r.f32()?,
            decay: r.f32()?,
            angle: r.f32()?,
            penumbra: r.f32()?,
            source_lift_m: r.f32()?,
        });
    }

    let read_tris = |r: &mut Reader<'_>| -> Result<Vec<[[f32; 3]; 3]>> {
        let n = r.u32()? as usize;
        let mut v = Vec::with_capacity(n);
        for _ in 0..n {
            v.push([
                [r.f32()?, r.f32()?, r.f32()?],
                [r.f32()?, r.f32()?, r.f32()?],
                [r.f32()?, r.f32()?, r.f32()?],
            ]);
        }
        Ok(v)
    };
    let walk_faces = read_tris(&mut r)?;
    let barrier_faces = read_tris(&mut r)?;
    ensure!(r.i == payload.len(), "trailing bytes");

    let triangles = structures.iter().map(|s| s.mesh.triangles()).sum::<usize>()
        + wire_landmark.as_ref().map_or(0, |l| l.draws.iter().map(|d| d.mesh.triangles()).sum());
    Ok(FilbertSteps { structures, wire_landmark, lights, walk_faces, barrier_faces, triangles })
}

// ---------------------------------------------------------------------------
// Unit Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn synthetic_telegraph_hill(x: f64, z: f64) -> f64 {
        // Approximate Telegraph Hill eastern slope rising from ~4.5 m at Sansome (x=1414)
        // to ~78 m at Telegraph Hill Blvd (x=1211), with realistic cross-slope roll.
        let t = ((1414.0 - x) / (1414.0 - 1211.0)).clamp(0.0, 1.0);
        4.8 + t * 73.2 + (z + 2660.0) * 0.04
    }

    #[test]
    fn standards_load_from_california_table() {
        let s = StairStandards::load().expect("CaStandards stair entries must load");
        assert!(s.riser_min >= 0.10 && s.riser_max <= 0.18);
        assert!(s.tread_min >= 0.27);
        assert!(s.landing_depth_min >= 1.20);
        assert!(s.flight_rise_max >= 3.60);
        assert!((0.86..=0.97).contains(&s.handrail_height));
        assert!(s.guard_height >= 1.06);
        assert!(s.alley_width_min >= 1.80);
    }

    #[test]
    fn kill_switch_disables_geometry_and_grove_clear() {
        set_enabled(false);
        assert!(!enabled());
        assert!(!clears_grove(1355.0, -2662.0));
        let off = build(&synthetic_telegraph_hill);
        assert_eq!(off.triangles, 0);
        assert!(off.structures.is_empty());
        assert!(off.walk_faces.is_empty());

        set_enabled(true);
        assert!(enabled());
        assert!(clears_grove(1355.0, -2662.0));
        assert!(!clears_grove(1192.7, -2697.9)); // Coit Tower summit untouched
        clear_override();
    }

    #[test]
    fn filbert_steps_build_grounded_cc0_tagged_and_walkable() {
        set_enabled(true);
        let built = build(&synthetic_telegraph_hill);
        clear_override();

        assert!(built.triangles > 8_000, "expected rich Filbert Steps geometry, got {} tris", built.triangles);
        assert!(built.triangles < 250_000, "triangle budget guard tripped: {} tris", built.triangles);
        assert!(built.walk_faces.len() >= 20, "must emit walkable stair/landing faces for player and walkers");
        assert!(built.lights.len() >= 3, "must emit Telegraph Hill historic acorn streetlamps");

        // Every opaque structure must carry a shared 4K CC0 material suffix or leaves/glass exclusion
        for s in &built.structures {
            assert!(
                s.name.ends_with(":wood")
                    || s.name.ends_with(":concrete")
                    || s.name.ends_with(":brick")
                    || s.name.ends_with(":granite")
                    || s.name.ends_with(":steel")
                    || s.name.ends_with(":stone")
                    || s.name.ends_with(":planting")
                    || s.name.ends_with(":park")
                    || s.name.ends_with(":leaves")
                    || s.name.ends_with(":glass"),
                "structure {} missing shared 4K CC0 / material suffix",
                s.name
            );
            assert!(s.mesh.positions.iter().all(|v| v.is_finite()), "non-finite vertex in {}", s.name);
            assert!(s.mesh.normals.iter().all(|v| v.is_finite()), "non-finite normal in {}", s.name);
        }

        // Verify lower stairs & upper stairs both exist across the full 4.5..80 m Telegraph Hill elevation range
        let conc = built.structures.iter().find(|s| s.name == "filbert-steps:concrete-stairs:concrete").expect("concrete stairs");
        let wood = built.structures.iter().find(|s| s.name == "filbert-steps:timber-stairs:wood").expect("wooden stairs");
        assert!(conc.mesh.min_y < 5.0 && conc.mesh.max_y > 74.0, "concrete range [{}, {}]", conc.mesh.min_y, conc.mesh.max_y);
        assert!(wood.mesh.min_y > 15.0 && wood.mesh.max_y < 58.0, "wooden range [{}, {}]", wood.mesh.min_y, wood.mesh.max_y);
    }

    #[test]
    fn disk_cache_roundtrip_and_tamper_rejection() {
        set_enabled(true);
        let built = build(&synthetic_telegraph_hill);
        clear_override();

        let key = cache_key(&synthetic_telegraph_hill);
        let bytes = serialize_cache(&key, &built);
        let decoded = deserialize_cache(&key, &bytes).expect("valid cache must decode");
        assert_eq!(decoded.triangles, built.triangles);
        assert_eq!(decoded.structures.len(), built.structures.len());
        assert_eq!(decoded.walk_faces.len(), built.walk_faces.len());
        assert_eq!(decoded.lights.len(), built.lights.len());

        // Corrupt a payload byte -> must fail SHA-256 verification
        let mut tampered = bytes.clone();
        tampered[32] ^= 0xff;
        assert!(deserialize_cache(&key, &tampered).is_err(), "tampered cache must be rejected");
        assert!(deserialize_cache("wrong-key", &bytes).is_err(), "wrong cache key must be rejected");
    }

    #[test]
    fn multi_flight_walk_surfaces_join_without_vertical_jumps() {
        let std = StairStandards::load().expect("CaStandards load");
        let mut b = Builder::new();
        let mut sc = 1usize;
        build_wooden_stair_run(&mut b, WOODEN_MAIN_LOWER, std.alley_width_min, false, &[], &[], &std, &synthetic_telegraph_hill, &mut sc);
        // Each flight/landing emits one quad (2 triangles); check consecutive quads meet flush in Y.
        let quads: Vec<_> = b.walk_faces.chunks_exact(2).collect();
        assert!(quads.len() >= 4, "expected multiple flights and landings, got {} quads", quads.len());
        for pair in quads.windows(2) {
            // Quad A's trailing edge (vertices c, d) meets Quad B's leading edge (vertices a, b)
            let prev_end_y = 0.5 * (pair[0][0][2][1] + pair[0][1][2][1]);
            let next_start_y = 0.5 * (pair[1][0][0][1] + pair[1][0][1][1]);
            assert!(
                (prev_end_y - next_start_y).abs() < 0.05,
                "vertical discontinuity between consecutive wooden flight/landing quads: {prev_end_y:.3} -> {next_start_y:.3}"
            );
        }

        let mut bc = Builder::new();
        let mut sc2 = 1usize;
        build_concrete_stair_run(
            &mut bc,
            UPPER_CONCRETE_72_PTS,
            std.throughway_default * 1.16,
            0.95,
            RailStyle::UpperConcreteGreenPipe,
            Some(RailStyle::UpperConcreteGreenPipe),
            false,
            true,
            false,
            &std,
            &synthetic_telegraph_hill,
            &mut sc2,
        );
        let cquads: Vec<_> = bc.walk_faces.chunks_exact(2).collect();
        assert!(cquads.len() >= 4, "expected multiple concrete flights and landings, got {} quads", cquads.len());
        for pair in cquads.windows(2) {
            let prev_end_y = 0.5 * (pair[0][0][2][1] + pair[0][1][2][1]);
            let next_start_y = 0.5 * (pair[1][0][0][1] + pair[1][0][1][1]);
            assert!(
                (prev_end_y - next_start_y).abs() < 0.05,
                "vertical discontinuity between consecutive concrete flight/landing quads: {prev_end_y:.3} -> {next_start_y:.3}"
            );
        }
    }

    #[test]
    fn cottages_hero_props_forecourt_and_fences_have_zero_spatial_collisions() {
        let stair_runs: &[(&str, &[[f64; 2]], f64)] = &[
            ("LOWER_SWITCHBACK_A", LOWER_SWITCHBACK_A, 0.90),
            ("LOWER_SWITCHBACK_TURN", LOWER_SWITCHBACK_TURN, 0.90),
            ("LOWER_SWITCHBACK_B", LOWER_SWITCHBACK_B, 0.90),
            ("LOWER_CONCRETE_PTS", LOWER_CONCRETE_PTS, 1.15),
            ("WOODEN_MAIN_LOWER", WOODEN_MAIN_LOWER, 1.05),
            ("WOODEN_GARDEN_DOGLEG", WOODEN_GARDEN_DOGLEG, 1.15),
            ("WOODEN_MAIN_UPPER", WOODEN_MAIN_UPPER, 1.05),
            ("MONTGOMERY_EAST_STEPS", MONTGOMERY_EAST_STEPS, 1.15),
            ("NAPIER_LANE_PTS", NAPIER_LANE_PTS, 0.92),
            ("DARRELL_PLACE_PTS", DARRELL_PLACE_PTS, 0.94),
            ("MONTGOMERY_WEST_NORTH", MONTGOMERY_WEST_NORTH, 1.05),
            ("MONTGOMERY_WEST_SOUTH", MONTGOMERY_WEST_SOUTH, 1.05),
            ("UPPER_CONCRETE_72_PTS", UPPER_CONCRETE_72_PTS, 1.30),
            ("UPPER_GARDEN_WALK_PTS", UPPER_GARDEN_WALK_PTS, 1.15),
            ("BRICK_PATH_RAW", BRICK_PATH_RAW, 0.65),
        ];

        // 1. Every cottage spec must be emitted (non-dead) and its entire oriented envelope
        //    (body + eaves + porch + gatehood + overhang) must clear all existing buildings,
        //    all stair/boardwalk walkways, the brick garden path, and every other cottage.
        for (idx, ct) in COTTAGE_SPECS.iter().enumerate() {
            assert!(
                cottage_footprint_clear_raw(ct, 0.15, 1.15),
                "cottage #{idx} at {:?} failed runtime clearance guard (would be skipped)",
                ct.pos
            );
            let (cy, sy) = (ct.yaw.cos(), ct.yaw.sin());
            let (x_ext, z_min, z_max) = ct.local_bounds();
            for ix in 0..=8 {
                let lx = -x_ext + 2.0 * x_ext * (ix as f64 / 8.0);
                for iz in 0..=8 {
                    let lz = z_min + (z_max - z_min) * (iz as f64 / 8.0);
                    let wx = ct.pos[0] + lx * cy - lz * sy;
                    let wz = ct.pos[1] + lx * sy + lz * cy;
                    assert!(
                        !inside_existing_building_raw(wx, wz, 0.25),
                        "cottage #{idx} footprint point ({wx:.2}, {wz:.2}) overlaps an existing building"
                    );
                    for &(run_name, pts, hw) in stair_runs {
                        let d = poly_dist([wx, wz], pts);
                        assert!(
                            d >= hw + 0.25,
                            "cottage #{idx} footprint point ({wx:.2}, {wz:.2}) clips {run_name} (dist={d:.2} < {:.2})",
                            hw + 0.25
                        );
                    }
                    for (j, other) in COTTAGE_SPECS.iter().enumerate() {
                        if j != idx {
                            assert!(
                                !point_inside_cottage_raw(wx, wz, other, 0.20),
                                "cottage #{idx} overlaps cottage #{j} at ({wx:.2}, {wz:.2})"
                            );
                        }
                    }
                }
            }
        }

        // 2. Every hero prop must clear all existing buildings and all stair/boardwalk centerlines.
        let mut props: Vec<(&str, [f64; 2], f64)> = vec![
            ("nap_sign", NAP_SIGN_RAW, 0.45),
            ("dar_sign", DAR_SIGN_RAW, 0.36),
            ("call_box", CALL_BOX_RAW, 0.20),
            ("bench", BENCH_RAW, 0.55),
            ("sculpture", SCULPTURE_RAW, 0.45),
            ("pole_low", POLE_LOW_RAW, 0.20),
            ("utility_pole_1", UTILITY_POLES_RAW[0], 0.20),
            ("utility_pole_2", UTILITY_POLES_RAW[1], 0.20),
        ];
        for (i, &lp) in LAMP_SITES_RAW.iter().enumerate() {
            props.push((if i == 2 { "lamp2_mont" } else { "lamp" }, lp, 0.25));
        }
        for &(mp, _) in MAILBOX_SITES_RAW {
            props.push(("mailbox", mp, 0.25));
        }
        for (label, p, rad) in props {
            assert!(
                !inside_existing_building_raw(p[0], p[1], rad),
                "hero prop {label} at {p:?} overlaps an existing building (pad={rad})"
            );
            for &(run_name, pts, hw) in stair_runs {
                if run_name == "BRICK_PATH_RAW" && label == "bench" {
                    continue; // bench alcove terminates the Grace Marchant brick path by design
                }
                let d = poly_dist(p, pts);
                assert!(
                    d >= hw + rad,
                    "hero prop {label} at {p:?} clips {run_name} (dist={d:.2} < {:.2})",
                    hw + rad
                );
            }
        }

        // 3. Sansome forecourt box corners must stay clear of 201 Filbert St & all existing buildings.
        let (fc_c, fc_hx, fc_hz, fc_yaw) = SANSOME_FORECOURT_RAW;
        let (cc, ss) = (fc_yaw.cos(), fc_yaw.sin());
        for &lx in &[-fc_hx, fc_hx] {
            for &lz in &[-fc_hz, fc_hz] {
                let wx = fc_c[0] + lx * cc - lz * ss;
                let wz = fc_c[1] + lx * ss + lz * cc;
                assert!(
                    !inside_existing_building_raw(wx, wz, 0.20),
                    "Sansome forecourt corner ({wx:.2}, {wz:.2}) overlaps an existing building"
                );
            }
        }

        // 4. Every fence/retaining-wall segment must clear buildings, stairways, brick path, and cottages.
        for (fi, &(a, b, _)) in FENCE_SPECS.iter().enumerate() {
            for k in 0..=10 {
                let p = lerp2(a, b, k as f64 / 10.0);
                assert!(!inside_existing_building_raw(p[0], p[1], 0.25), "fence #{fi} overlaps existing building at {p:?}");
                assert!(!inside_filbert_cottage_raw(p[0], p[1], 0.15), "fence #{fi} overlaps cottage at {p:?}");
                for &(run_name, pts, hw) in stair_runs {
                    let d = poly_dist(p, pts);
                    assert!(
                        d >= hw + 0.15,
                        "fence #{fi} clips {run_name} at {p:?} (dist={d:.2} < {:.2})",
                        hw + 0.15
                    );
                }
            }
        }
    }

    #[test]
    fn real_sf_dem_stairs_clear_terrain_and_napier_junction_is_unobstructed() {
        let paths = eo_data::DataPaths::discover().expect("discover repo DataPaths");
        let grid = eo_data::ElevationGrid::load(&paths).expect("load real sf-elevation.bin.gz DEM");
        let ground = |x: f64, z: f64| grid.sample(x, z).unwrap_or(0.0);

        set_enabled(true);
        let built = build(&ground);
        clear_override();

        // 1. Every walkable stair/landing triangle centroid must clear the real 1 m SF DEM
        //    (and upper 72-step concrete flights must clear by >= 0.85 m for 2 m terrain detail + grass!).
        for (ti, tri) in built.walk_faces.iter().enumerate() {
            let cx = (tri[0][0] as f64 + tri[1][0] as f64 + tri[2][0] as f64) / 3.0;
            let cy = (tri[0][1] as f64 + tri[1][1] as f64 + tri[2][1] as f64) / 3.0;
            let cz = (tri[0][2] as f64 + tri[1][2] as f64 + tri[2][2] as f64) / 3.0;
            let dem_y = ground(cx, cz);
            let min_clear = if poly_dist([cx, cz], UPPER_CONCRETE_72_PTS) < 1.3 { 0.85 } else { 0.05 };
            assert!(
                cy >= dem_y + min_clear,
                "walk_face #{ti} at ({cx:.2}, {cz:.2}) dips below real SF DEM clearance ({min_clear:.2} m): y={cy:.2} vs dem={dem_y:.2}"
            );
        }

        // 2. Zero handrail vertices (above the stair tread plane) may cut across the central
        //    clear travel lane (±0.65 m) of WOODEN_MAIN_LOWER at the Napier Lane T-junction.
        let stair_y_at = |wx: f64, wz: f64| -> f64 {
            let mut best = f64::NEG_INFINITY;
            for tri in &built.walk_faces {
                let cx = (tri[0][0] as f64 + tri[1][0] as f64 + tri[2][0] as f64) / 3.0;
                let cz = (tri[0][2] as f64 + tri[1][2] as f64 + tri[2][2] as f64) / 3.0;
                if (cx - wx).hypot(cz - wz) < 3.5 {
                    let y = (tri[0][1] as f64 + tri[1][1] as f64 + tri[2][1] as f64) / 3.0;
                    best = best.max(y);
                }
            }
            best
        };
        for mesh_name in ["filbert-steps:redwood-rails:wood", "filbert-steps:metal-rails:steel"] {
            let s = built.structures.iter().find(|s| s.name == mesh_name).expect(mesh_name);
            for p in s.mesh.positions.chunks_exact(3) {
                let (wx, wy, wz) = (p[0] as f64, p[1] as f64, p[2] as f64);
                if (1371.5..=1376.5).contains(&wx) && wy > stair_y_at(wx, wz) + 0.20 {
                    let d_cl = poly_dist([wx, wz], WOODEN_MAIN_LOWER);
                    assert!(
                        d_cl >= 0.65,
                        "{mesh_name} vertex ({wx:.2}, {wy:.2}, {wz:.2}) intrudes above WOODEN_MAIN_LOWER at Napier T-junction (d={d_cl:.2} m)"
                    );
                }
            }
        }
    }
}
