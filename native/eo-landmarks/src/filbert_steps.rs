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
//! * Materials & Asset-First Botany: every opaque architectural/civil surface
//!   routes through the shared 4K CC0 PBR pipeline (`:wood`, `:concrete`,
//!   `:brick`, `:granite`, `:steel`, `:stone`, `:planting`) paired with
//!   `eo-render`'s `lm-*` surface finishes (`lm-timber-plank`,
//!   `lm-redwood-bench`, `lm-park-concrete`, `lm-aged-brick`,
//!   `lm-basalt-rockery`, `lm-cedar-shingle`, `lm-victorian-woodwork`,
//!   `lm-forged-iron`, `lm-terracotta`). Zero trees, tree trunks, shrubs,
//!   ferns, ivy, or blossoms are hand-coded as procedural meshes here; all
//!   corridor vegetation is exported as surveyed placement descriptors and
//!   instanced by `eo-app` through Earth Online's real foliage pipelines
//!   (`eo-props::arbor` Arbor 2 hero trees, `eo-props::eztree` garden/coastal
//!   species, `V_SPECIMEN` curated botanical alpha-card specimens,
//!   `eo-props::ground_plants` vines/perennials/litter/moss, and committed
//!   Cycles-baked `public/assets/park-heroes/*.glb` highland ferns and
//!   terracotta orchids).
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
    // Cottage #224-inspired weathered deep oxblood/barn-red horizontal clapboard cottage w/ white trim & scalloped porch (photo 02 & 05)
    CottageSpec {
        pos: [1363.2, -2667.9],
        yaw: 0.14,
        half_w: 2.4,
        half_d: 1.00,
        wall_h: 5.2,
        siding: 0x66231d,
        trim: 0xe6e1d5,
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
        siding: 0x725e4c,
        trim: 0xe2ddd0,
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
        siding: 0xc4cabf,
        trim: 0xe8e5dc,
        shingle_body: false,
        has_porch: false,
        has_gatehood: true,
    },
    // Warm weathered mustard-ochre clapboard cottage w/ crisp white window trim overlooking Grace Marchant Garden
    CottageSpec {
        pos: [1326.8, -2654.2],
        yaw: -2.98,
        half_w: 2.6,
        half_d: 1.45,
        wall_h: 4.9,
        siding: 0xb49048,
        trim: 0xe8e3d6,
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
        siding: 0x677264,
        trim: 0xe4dfd3,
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
    terracotta: MeshArrays,       // :stone + lm-terracotta (limestone garden sculpture, urns)
    garden_soil: MeshArrays,      // :planting + garden-soil (rich dark garden soil & mulch terraces)
    utility_poles: MeshArrays,    // :planting (creosote-treated wooden SF utility poles — fibrous wood grain, zero clapboard seams)
    cottage_glass: MeshArrays,    // :glass opaque dark architectural glazing (bypasses BLEND_GLASS_RT_HOOK full-sky washout)
    glass: MeshArrays,            // glass-pane (translucent streetlamp acorn globes, porch lanterns, call-box dome)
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
            utility_poles: MeshArrays::new("filbert-steps:utility-poles:planting"),
            cottage_glass: MeshArrays::new("filbert-steps:cottage-glass:glass"),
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

    // Real fallen leaf litter, moss cushions, and climbing ivy along stair margins are
    // placed via `eo-props::ground_plants` (`ground_plant_placements`) rather than quad meshes.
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

    // Fallen leaf litter and damp moss cushions along concrete stair margins route through
    // `eo-props::ground_plants` (`ground_plant_placements`) rather than hand-coded quads.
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
    cylinder_seg(&mut b.utility_poles, [pole[0], gp - 1.2, pole[1]], [pole[0], gp + 10.5, pole[1]], 0.16, 0.11, 10, srgb_hex(0x5b4634));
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
        // Terracotta orchid pots along Napier Lane boardwalk are placed via committed
        // Cycles-baked `public/assets/park-heroes/orchid_terracotta_hero-v1.glb` (`hero_botanical_placements`).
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
            // Real climbing English ivy drapes along the timber crib wall route through
            // `eo-props::ground_plants` ("ivy") via `ground_plant_placements`.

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

/// Sculpted historic San Francisco Gamewell cast-iron cottage-style fire-alarm call box
/// (fluted 14-sided cast-iron pedestal column, molded base cornice, chamfered corner pilasters,
/// recessed door frame with brass pull-handle & break-glass bezel, recessed white enameled band
/// with cast trim moldings, sloped 4-sided hipped cottage roof with finial crown, and 12-sided
/// smooth lathed amber-red glass signal beacon dome).
fn emit_sf_fire_call_box(b: &mut Builder, cx: f64, y_box: f64, cz: f64, yaw: f64) {
    let sf_red = srgb_hex(0x9a211b); // weathered cast-iron SF fire-alarm enamel crimson
    let sf_red_dark = shade(sf_red, 0.76);
    let sf_red_eave = shade(sf_red, 0.84);
    let iron_dark = srgb_hex(0x23272a);
    let iron_mid = srgb_hex(0x31363a);
    let enamel_white = srgb_hex(0xe5e0d5);
    let brass = srgb_hex(0xb8964c);
    let (cy, sy) = (yaw.cos(), yaw.sin());
    let loc = |lx: f64, ly: f64, lz: f64| -> V3 { [cx + lx * cy - lz * sy, y_box + ly, cz + lx * sy + lz * cy] };

    // 1. Fluted cast-iron pedestal column with stepped plinth, astragal ring, tapered shaft & mounting capital
    let ped_prof = [
        [0.145, y_box - 0.85],
        [0.145, y_box + 0.14],
        [0.125, y_box + 0.22],
        [0.132, y_box + 0.25],
        [0.095, y_box + 0.34],
        [0.072, y_box + 0.42],
        [0.064, y_box + 1.08],
        [0.078, y_box + 1.13],
        [0.066, y_box + 1.16],
        [0.096, y_box + 1.22],
        [0.128, y_box + 1.26],
    ];
    b.painted_steel.lathe(cx, cz, &ped_prof, 14, iron_dark, None, None);

    // 2. Stepped overhanging cast-iron shelf cornice beneath housing
    b.painted_steel.box_(cx, cz, y_box + 1.255, y_box + 1.285, 0.142, 0.122, yaw, sf_red_dark, ALL);
    b.painted_steel.box_(cx, cz, y_box + 1.285, y_box + 1.305, 0.128, 0.108, yaw, sf_red, ALL);

    // 3. Recessed main cast-iron body + 4 projecting beveled corner pilasters (eliminates harsh flat-box silhouette)
    let bx = 0.118;
    let bz = 0.098;
    let y0 = 1.305;
    let y1 = 1.675;
    b.painted_steel.box_(cx, cz, y_box + y0, y_box + y1, bx, bz, yaw, sf_red, ALL);
    for &sx in &[-1.0_f64, 1.0] {
        for &sz in &[-1.0_f64, 1.0] {
            let p = loc(sx * (bx - 0.008), 0.0, sz * (bz - 0.008));
            b.painted_steel.box_(p[0], p[2], y_box + y0 - 0.006, y_box + y1 + 0.006, 0.018, 0.018, yaw + PI * 0.25, sf_red_dark, ALL);
        }
    }

    // 4. Recessed front/back beveled cast-iron door frame, hinges, pull-handle bezel & break-glass plate
    for &face in &[-1.0_f64, 1.0] {
        let fz = face * (bz + 0.008);
        let door_c = loc(0.0, 0.0, fz);
        // Dark shadow reveal perimeter around hinged door
        b.painted_steel.box_(door_c[0], door_c[2], y_box + 1.325, y_box + 1.655, 0.092, 0.006, yaw, iron_dark, ALL);
        // Raised cast-iron door leaf
        let leaf_c = loc(0.0, 0.0, face * (bz + 0.014));
        b.painted_steel.box_(leaf_c[0], leaf_c[2], y_box + 1.335, y_box + 1.645, 0.084, 0.007, yaw, shade(sf_red, 1.04), ALL);
        if face > 0.0 {
            // Front door: recessed dark pull-box aperture, small break-glass window, brass T-handle & side hinges
            let ap = loc(0.0, 0.0, face * (bz + 0.020));
            b.painted_steel.box_(ap[0], ap[2], y_box + 1.365, y_box + 1.460, 0.044, 0.005, yaw, iron_mid, ALL);
            b.glass.box_(ap[0], ap[2], y_box + 1.375, y_box + 1.430, 0.032, 0.006, yaw, srgb_hex(0xcbd5dc), ALL);
            let hnd = loc(0.0, 0.0, face * (bz + 0.028));
            b.painted_steel.box_(hnd[0], hnd[2], y_box + 1.435, y_box + 1.452, 0.024, 0.009, yaw, brass, ALL);
            for &hy in &[1.365_f64, 1.600] {
                let hp = loc(-0.086, 0.0, face * (bz + 0.015));
                b.painted_steel.box_(hp[0], hp[2], y_box + hy, y_box + hy + 0.028, 0.009, 0.009, yaw, iron_dark, ALL);
            }
        }
    }

    // 5. Recessed enameled white "FIRE" band framed by crisp dark cast-iron trim moldings
    b.painted_steel.box_(cx, cz, y_box + 1.498, y_box + 1.508, bx + 0.014, bz + 0.022, yaw, iron_dark, ALL);
    b.cottage_woodwork.box_(cx, cz, y_box + 1.508, y_box + 1.576, bx + 0.011, bz + 0.020, yaw, enamel_white, ALL);
    b.painted_steel.box_(cx, cz, y_box + 1.576, y_box + 1.586, bx + 0.014, bz + 0.022, yaw, iron_dark, ALL);

    // 6. Projecting eaves molding + authentic 4-sided pitched hipped cottage roof + cast crown pedestal
    b.painted_steel.box_(cx, cz, y_box + 1.675, y_box + 1.698, 0.148, 0.128, yaw, sf_red_dark, ALL);
    let e0 = loc(-0.152, 1.698, -0.132);
    let e1 = loc(0.152, 1.698, -0.132);
    let e2 = loc(0.152, 1.698, 0.132);
    let e3 = loc(-0.152, 1.698, 0.132);
    let t0 = loc(-0.048, 1.792, -0.044);
    let t1 = loc(0.048, 1.792, -0.044);
    let t2 = loc(0.048, 1.792, 0.044);
    let t3 = loc(-0.048, 1.792, 0.044);
    let out_dir = |lx: f64, ly: f64, lz: f64| -> V3 { [lx * cy - lz * sy, ly, lx * sy + lz * cy] };
    facing_quad(&mut b.painted_steel, e0, e1, t1, t0, out_dir(0.0, 0.65, -0.76), sf_red_eave);
    facing_quad(&mut b.painted_steel, e1, e2, t2, t1, out_dir(0.76, 0.65, 0.0), shade(sf_red_eave, 0.94));
    facing_quad(&mut b.painted_steel, e2, e3, t3, t2, out_dir(0.0, 0.65, 0.76), shade(sf_red_eave, 1.04));
    facing_quad(&mut b.painted_steel, e3, e0, t0, t3, out_dir(-0.76, 0.65, 0.0), shade(sf_red_eave, 0.90));
    up_quad(&mut b.painted_steel, t0, t1, t2, t3, sf_red_dark);

    // 7. Cast-iron beacon fitter collar + smooth 12-sided lathed amber-red signal beacon globe + finial cap
    let collar_prof = [
        [0.052, y_box + 1.790],
        [0.042, y_box + 1.816],
        [0.056, y_box + 1.832],
        [0.046, y_box + 1.842],
    ];
    b.painted_steel.lathe(cx, cz, &collar_prof, 12, iron_dark, None, None);
    let globe_prof = [
        [0.044, y_box + 1.840],
        [0.064, y_box + 1.875],
        [0.068, y_box + 1.918],
        [0.056, y_box + 1.960],
        [0.032, y_box + 1.988],
        [0.0, y_box + 1.998],
    ];
    b.glass.lathe(cx, cz, &globe_prof, 12, srgb_hex(0xdc7e28), None, None);
    let cap_prof = [
        [0.032, y_box + 1.986],
        [0.022, y_box + 2.008],
        [0.008, y_box + 2.036],
        [0.0, y_box + 2.044],
    ];
    b.painted_steel.lathe(cx, cz, &cap_prof, 10, iron_dark, None, None);
}

fn build_hero_vignettes(b: &mut Builder, std: &StairStandards, ground: &dyn Fn(f64, f64) -> f64) {
    // 1. Iconic "NAPIER LANE / 000 ->" enamel street sign on dark peeling post (outside Napier boardwalk rail)
    let nap_sign = plan(NAP_SIGN_RAW);
    let y_nap = ground(nap_sign[0], nap_sign[1]) + 0.35;
    cylinder_seg(&mut b.painted_steel, [nap_sign[0], y_nap - 1.2, nap_sign[1]], [nap_sign[0], y_nap + 2.55, nap_sign[1]], 0.045, 0.040, 10, srgb_hex(0x272d32));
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

    // 3. Iconic Red San Francisco Gamewell Cast-Iron Fire-Alarm Call Box at Napier / Grace Marchant corner
    let box_p = plan(CALL_BOX_RAW);
    let y_box = ground(box_p[0], box_p[1]) + 0.30;
    emit_sf_fire_call_box(b, box_p[0], y_box, box_p[1], 0.16);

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
        let (cy, sy) = (yaw.cos(), yaw.sin());
        let loc = |lx: f64, ly: f64, lz: f64| -> V3 { [mp[0] + lx * cy - lz * sy, gy + ly, mp[1] + lx * sy + lz * cy] };
        // Deeply grounded timber mounting post, diagonal brace & horizontal shelf plate beneath mailbox
        b.redwood_rails.box_(mp[0], mp[1], g_mp - 0.85, gy, 0.048, 0.048, yaw, srgb_hex(0x635547), ALL);
        b.redwood_rails.box_(mp[0], mp[1], gy - 0.025, gy + 0.005, 0.14, 0.095, yaw, srgb_hex(0x746656), ALL);
        // Lower galvanized body + smooth 6-facet arched barrel roof
        b.painted_steel.box_(mp[0], mp[1], gy + 0.005, gy + 0.145, 0.23, 0.095, yaw, mb_col, ALL);
        let arch_segs = 6usize;
        for ai in 0..arch_segs {
            let a0 = PI * (ai as f64 / arch_segs as f64);
            let a1 = PI * ((ai + 1) as f64 / arch_segs as f64);
            let (z0, y0) = (a0.cos() * 0.095, 0.145 + a0.sin() * 0.092);
            let (z1, y1) = (a1.cos() * 0.095, 0.145 + a1.sin() * 0.092);
            let mid_a = 0.5 * (a0 + a1);
            let want = [-mid_a.cos() * sy, mid_a.sin(), mid_a.cos() * cy];
            facing_quad(
                &mut b.painted_steel,
                loc(-0.23, y0, z0),
                loc(0.23, y0, z0),
                loc(0.23, y1, z1),
                loc(-0.23, y1, z1),
                want,
                shade(mb_col, 0.96 + 0.14 * mid_a.sin()),
            );
        }
        // Dark door lip on front end + curved red signal flag on side
        let door = loc(0.232, 0.0, 0.0);
        b.painted_steel.box_(door[0], door[2], gy + 0.015, gy + 0.215, 0.008, 0.088, yaw, shade(mb_col, 0.72), ALL);
        let flag = loc(0.08, 0.0, 0.102);
        b.painted_steel.box_(flag[0], flag[2], gy + 0.10, gy + 0.235, 0.012, 0.008, yaw, srgb_hex(0xa82a20), ALL);
        let flag_tip = loc(0.055, 0.0, 0.102);
        b.painted_steel.box_(flag_tip[0], flag_tip[2], gy + 0.195, gy + 0.235, 0.028, 0.008, yaw, srgb_hex(0xa82a20), ALL);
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
        cylinder_seg(&mut b.utility_poles, [p[0], gy - 1.2, p[1]], [p[0], gy + 9.2, p[1]], 0.15, 0.10, 10, srgb_hex(0x695949));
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

/// Emit a multi-layered architectural Telegraph Hill cottage window onto any oriented elevation:
/// deep dark charcoal interior recess cavity (preventing siding bleed behind transparent `glass-pane`),
/// optional partial interior roller-blind/shade at varied draw heights, dark charcoal inner sash +
/// multi-pane muntins (matching #224 Wikimedia photos), reflective `glass-pane` glazing, crisp
/// cream-white outer casings, projecting molded head cornice drip hood, and sloped projecting sill
/// with under-sill apron board.
#[allow(clippy::too_many_arguments)]
fn emit_cottage_window(
    b: &mut Builder,
    center: V3,
    u_dir: [f64; 2],
    out_n: [f64; 2],
    half_w: f64,
    half_h: f64,
    mull_cols: usize,
    mull_rows: usize,
    blind_frac: f64,
    trim_c: Rgb,
    sash_c: Rgb,
    glass_c: Rgb,
) {
    let pt = |u: f64, dy: f64, w: f64| -> V3 {
        [
            center[0] + u_dir[0] * u + out_n[0] * w,
            center[1] + dy,
            center[2] + u_dir[1] * u + out_n[1] * w,
        ]
    };
    let n3 = [out_n[0], 0.0, out_n[1]];
    let yaw = u_dir[1].atan2(u_dir[0]);
    let blind_c = srgb_hex(0x22252a);
    let muntin_c = shade(trim_c, 0.94);

    // 1–3. Opaque dark glossy Victorian architectural glazing (`cottage_glass`, `rough=0.16`, dielectric F0=0.04)
    //      bypasses `BLEND_GLASS_RT_HOOK` full-sky washout so white 6-over-6 muntins pop sharply over deep dark glass.
    //      When `blind_frac > 0.08`, splits cleanly into a deeply shaded indoor upper blind zone + dark lower glass
    //      with zero coplanar overlap or Z-fighting.
    let gx0 = -half_w + 0.015;
    let gx1 = half_w - 0.015;
    let gy0 = -half_h + 0.015;
    let gy1 = half_h - 0.015;
    if blind_frac > 0.08 {
        let bf = blind_frac.clamp(0.10, 0.45);
        let by0 = (gy1 - (gy1 - gy0) * bf).max(gy0 + 0.08);
        // Deeply shaded upper indoor blind seen through dark glass
        facing_quad(
            &mut b.cottage_glass,
            pt(gx0, by0, 0.024),
            pt(gx1, by0, 0.024),
            pt(gx1, gy1, 0.024),
            pt(gx0, gy1, 0.024),
            n3,
            blind_c,
        );
        // Deep dark open lower pane
        facing_quad(
            &mut b.cottage_glass,
            pt(gx0, gy0, 0.024),
            pt(gx1, gy0, 0.024),
            pt(gx1, by0, 0.024),
            pt(gx0, by0, 0.024),
            n3,
            glass_c,
        );
        // Subtle dark shaded blind bottom bar
        b.cottage_woodwork.beam(
            pt(gx0 + 0.02, by0, 0.028),
            pt(gx1 - 0.02, by0, 0.028),
            0.012,
            0.014,
            shade(blind_c, 0.72),
        );
    } else {
        facing_quad(
            &mut b.cottage_glass,
            pt(gx0, gy0, 0.024),
            pt(gx1, gy0, 0.024),
            pt(gx1, gy1, 0.024),
            pt(gx0, gy1, 0.024),
            n3,
            glass_c,
        );
    }

    // 4. Crisp painted wooden Victorian inner sash perimeter + double-hung meeting rail & fine muntin grid
    //    popping cleanly over deep dark recessed glass (matching Wikimedia SF cottage refs)
    let sf = 0.044;
    let sw_mid = 0.036;
    let sw_hd = 0.022;
    let s_l = pt(-half_w + sf * 0.5, 0.0, sw_mid);
    let s_r = pt(half_w - sf * 0.5, 0.0, sw_mid);
    let s_c = pt(0.0, 0.0, sw_mid);
    // Slim dark shadow jamb liner right behind the painted sash for crisp depth reveal
    b.painted_steel.box_(s_l[0], s_l[2], center[1] - half_h, center[1] + half_h, sf * 0.42, 0.014, yaw, sash_c, ALL);
    b.painted_steel.box_(s_r[0], s_r[2], center[1] - half_h, center[1] + half_h, sf * 0.42, 0.014, yaw, sash_c, ALL);
    b.cottage_woodwork.box_(s_l[0], s_l[2], center[1] - half_h, center[1] + half_h, sf * 0.5, sw_hd, yaw, muntin_c, ALL);
    b.cottage_woodwork.box_(s_r[0], s_r[2], center[1] - half_h, center[1] + half_h, sf * 0.5, sw_hd, yaw, muntin_c, ALL);
    b.cottage_woodwork.box_(s_c[0], s_c[2], center[1] + half_h - sf, center[1] + half_h, half_w, sw_hd, yaw, muntin_c, ALL);
    b.cottage_woodwork.box_(s_c[0], s_c[2], center[1] - half_h, center[1] - half_h + sf, half_w, sw_hd, yaw, muntin_c, ALL);
    // Double-hung meeting rail slightly above center
    let meet_y = half_h * 0.08;
    let sm = pt(0.0, 0.0, sw_mid + 0.008);
    b.cottage_woodwork.box_(sm[0], sm[2], center[1] + meet_y - 0.020, center[1] + meet_y + 0.020, half_w - sf * 0.5, 0.018, yaw, muntin_c, ALL);
    // Vertical muntins / center mullion
    for ci in 1..mull_cols {
        let u = -half_w + (2.0 * half_w) * (ci as f64 / mull_cols as f64);
        let mp = pt(u, 0.0, sw_mid + 0.006);
        let hw_m = if mull_cols == 2 && half_w >= 0.56 { 0.024 } else { 0.014 };
        b.cottage_woodwork.box_(mp[0], mp[2], center[1] - half_h + sf * 0.5, center[1] + half_h - sf * 0.5, hw_m, 0.018, yaw, muntin_c, ALL);
    }
    // Optional upper/lower horizontal muntins for 6-over-6 sash rhythm
    if mull_rows >= 2 {
        let hm = pt(0.0, 0.0, sw_mid + 0.004);
        for &dy_m in &[(half_h + meet_y) * 0.5, (-half_h + meet_y) * 0.5] {
            b.cottage_woodwork.box_(hm[0], hm[2], center[1] + dy_m - 0.011, center[1] + dy_m + 0.011, half_w - sf * 0.5, 0.013, yaw, muntin_c, ALL);
        }
    }

    // 5. Crisp wide cream-white outer casings, projecting molded head drip cornice & sloped sill with apron
    let cw = 0.095;
    let c_depth = 0.072;
    let c_mid = c_depth * 0.5;
    // Left & right side casings
    let lp = pt(-half_w - cw * 0.5, 0.0, c_mid);
    let rp = pt(half_w + cw * 0.5, 0.0, c_mid);
    b.cottage_woodwork.box_(lp[0], lp[2], center[1] - half_h - 0.02, center[1] + half_h + cw, cw * 0.5, c_depth * 0.5, yaw, trim_c, ALL);
    b.cottage_woodwork.box_(rp[0], rp[2], center[1] - half_h - 0.02, center[1] + half_h + cw, cw * 0.5, c_depth * 0.5, yaw, trim_c, ALL);
    // Top header casing + projecting cornice drip cap
    let tp = pt(0.0, 0.0, c_mid);
    b.cottage_woodwork.box_(tp[0], tp[2], center[1] + half_h, center[1] + half_h + cw, half_w + cw, c_depth * 0.5, yaw, trim_c, ALL);
    let hp = pt(0.0, 0.0, 0.055);
    b.cottage_woodwork.box_(hp[0], hp[2], center[1] + half_h + cw - 0.01, center[1] + half_h + cw + 0.055, half_w + cw + 0.055, 0.058, yaw, shade(trim_c, 0.96), ALL);
    // Deep projecting sill ledge + under-sill apron board
    let sp = pt(0.0, 0.0, 0.062);
    b.cottage_woodwork.box_(sp[0], sp[2], center[1] - half_h - 0.065, center[1] - half_h + 0.005, half_w + cw + 0.045, 0.064, yaw, shade(trim_c, 0.94), ALL);
    let ap = pt(0.0, 0.0, 0.026);
    b.cottage_woodwork.box_(ap[0], ap[2], center[1] - half_h - 0.135, center[1] - half_h - 0.065, half_w + cw * 0.72, 0.028, yaw, shade(trim_c, 0.88), ALL);
}

/// Emit a small dark-louvered foundation/attic gable vent with crisp cream-white trim casing.
#[allow(clippy::too_many_arguments)]
fn emit_cottage_louver(
    b: &mut Builder,
    center: V3,
    u_dir: [f64; 2],
    out_n: [f64; 2],
    half_w: f64,
    half_h: f64,
    trim_c: Rgb,
    slat_c: Rgb,
) {
    let pt = |u: f64, dy: f64, w: f64| -> V3 {
        [
            center[0] + u_dir[0] * u + out_n[0] * w,
            center[1] + dy,
            center[2] + u_dir[1] * u + out_n[1] * w,
        ]
    };
    let n3 = [out_n[0], 0.0, out_n[1]];
    let yaw = u_dir[1].atan2(u_dir[0]);
    facing_quad(
        &mut b.painted_steel,
        pt(-half_w, -half_h, 0.012),
        pt(half_w, -half_h, 0.012),
        pt(half_w, half_h, 0.012),
        pt(-half_w, half_h, 0.012),
        n3,
        srgb_hex(0x0f1215),
    );
    let slats = ((2.0 * half_h) / 0.075).round().clamp(3.0, 7.0) as usize;
    for si in 0..slats {
        let dy = -half_h + (2.0 * half_h) * ((si as f64 + 0.5) / slats as f64);
        b.cottage_woodwork.beam(pt(-half_w + 0.03, dy, 0.026), pt(half_w - 0.03, dy, 0.026), 0.022, 0.024, slat_c);
    }
    let cw = 0.065;
    let lp = pt(-half_w - cw * 0.5, 0.0, 0.028);
    let rp = pt(half_w + cw * 0.5, 0.0, 0.028);
    let tp = pt(0.0, 0.0, 0.028);
    b.cottage_woodwork.box_(lp[0], lp[2], center[1] - half_h - cw, center[1] + half_h + cw, cw * 0.5, 0.030, yaw, trim_c, ALL);
    b.cottage_woodwork.box_(rp[0], rp[2], center[1] - half_h - cw, center[1] + half_h + cw, cw * 0.5, 0.030, yaw, trim_c, ALL);
    b.cottage_woodwork.box_(tp[0], tp[2], center[1] + half_h, center[1] + half_h + cw, half_w + cw, 0.030, yaw, trim_c, ALL);
    b.cottage_woodwork.box_(tp[0], tp[2], center[1] - half_h - cw, center[1] - half_h, half_w + cw, 0.030, yaw, shade(trim_c, 0.92), ALL);
}

/// Emit a Victorian scalloped porch balustrade run (top rail, bottom rail, corner newels, and
/// classic waisted scalloped balusters matching #224 Filbert Steps Wikimedia references).
#[allow(clippy::too_many_arguments)]
fn emit_scalloped_balustrade(
    b: &mut Builder,
    p0: V3,
    p1: V3,
    rail_h: f64,
    scalloped: bool,
    trim_c: Rgb,
) {
    let dx = p1[0] - p0[0];
    let dz = p1[2] - p0[2];
    let span = dx.hypot(dz);
    if span < 0.25 {
        return;
    }
    let yaw = dz.atan2(dx);
    // Molded top handrail cap + sub-rail + bottom rail
    b.cottage_woodwork.beam([p0[0], p0[1] + rail_h, p0[2]], [p1[0], p1[1] + rail_h, p1[2]], 0.095, 0.048, trim_c);
    b.cottage_woodwork.beam([p0[0], p0[1] + rail_h - 0.048, p0[2]], [p1[0], p1[1] + rail_h - 0.048, p1[2]], 0.062, 0.034, shade(trim_c, 0.94));
    b.cottage_woodwork.beam([p0[0], p0[1] + 0.11, p0[2]], [p1[0], p1[1] + 0.11, p1[2]], 0.068, 0.042, shade(trim_c, 0.92));

    let pitch = if scalloped { 0.155 } else { 0.165 };
    let n_bal = (span / pitch).floor().max(2.0) as usize;
    let y_bot = p0[1] + 0.12;
    let y_top = p0[1] + rail_h - 0.05;
    let h_bal = (y_top - y_bot).max(0.2);
    for k in 1..n_bal {
        let f = k as f64 / n_bal as f64;
        let bx = p0[0] + dx * f;
        let bz = p0[2] + dz * f;
        if scalloped {
            // Flat-cut Victorian scalloped slat: wider upper/lower swells flanking slender center waist
            b.cottage_woodwork.box_(bx, bz, y_bot, y_top, 0.022, 0.015, yaw, trim_c, ALL);
            b.cottage_woodwork.box_(bx, bz, y_bot + h_bal * 0.08, y_bot + h_bal * 0.36, 0.046, 0.014, yaw, shade(trim_c, 0.98), ALL);
            b.cottage_woodwork.box_(bx, bz, y_bot + h_bal * 0.62, y_bot + h_bal * 0.90, 0.046, 0.014, yaw, shade(trim_c, 0.98), ALL);
        } else {
            b.cottage_woodwork.box_(bx, bz, y_bot, y_top, 0.026, 0.016, yaw, trim_c, ALL);
        }
    }
    // Turned/capped corner newel posts
    for np in [p0, p1] {
        b.cottage_woodwork.box_(np[0], np[2], np[1] - 0.04, np[1] + rail_h + 0.09, 0.058, 0.058, yaw, trim_c, ALL);
        b.cottage_woodwork.box_(np[0], np[2], np[1] + rail_h + 0.09, np[1] + rail_h + 0.14, 0.072, 0.072, yaw, shade(trim_c, 0.95), ALL);
    }
}

/// Historic Telegraph Hill cottage garden porches, shingled entry gatehoods,
/// painted clapboard & cedar-shingle facades, white corner boards, overhanging
/// eaves with soffits & scalloped bargeboards, multi-pane trimmed windows on all
/// visible elevations (including stair-facing gable ends!), masonry plinths with
/// subtle base grime, and garden fences bordering the wooden Filbert Steps
/// (matching Wikimedia photos 02, 04, 05, 07, 08, 09).
fn build_cottage_frontages(b: &mut Builder, std: &StairStandards, ground: &dyn Fn(f64, f64) -> f64) {
    let roof_shingle = srgb_hex(0x635547);
    let door_col = srgb_hex(0x213128);
    let sash_dark = srgb_hex(0x161a1f);
    let glass_col = srgb_hex(0x0b1219);
    let stone_plinth = srgb_hex(0x7c776e);
    let brick_plinth = srgb_hex(0x7d4537);
    let chimney_brick = srgb_hex(0x83493a);

    for (c_idx, ct) in COTTAGE_SPECS.iter().enumerate() {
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
        let plinth_top = floor_y + 0.36;
        let eave_y = floor_y + ct.wall_h;
        let ridge_y = eave_y + 1.55;
        let body_c = srgb_hex(ct.siding);
        let trim_c = srgb_hex(ct.trim);
        let is_224_or_ochre = !ct.shingle_body && ct.has_porch;

        // 1. Weathered stone/brick foundation plinth with darker damp garden-base grime skirt
        //    and projecting stone/timber water-table drip cap separating masonry from siding.
        let use_brick_base = c_idx == 0 || c_idx == 3;
        let plinth_c = if use_brick_base { brick_plinth } else { stone_plinth };
        let grime_y = (lo_g + 0.55).min(plinth_top - 0.18).max(base_y + 0.5);
        {
            let pm = if use_brick_base { &mut b.brick_landings } else { &mut b.stone_walls };
            // Damp lower base band with subtle moss/splash darkening
            pm.box_(c_pt[0], c_pt[1], base_y, grime_y, ct.half_w + 0.065, ct.half_d + 0.065, ct.yaw, shade(plinth_c, 0.76), ALL);
            // Upper weathered masonry plinth wall
            pm.box_(c_pt[0], c_pt[1], grime_y - 0.02, plinth_top, ct.half_w + 0.055, ct.half_d + 0.055, ct.yaw, plinth_c, ALL);
        }
        // Projecting water-table drip cap ledge around full perimeter
        b.cottage_woodwork.box_(
            c_pt[0],
            c_pt[1],
            plinth_top - 0.04,
            plinth_top + 0.085,
            ct.half_w + 0.095,
            ct.half_d + 0.095,
            ct.yaw,
            shade(trim_c, 0.90),
            ALL,
        );

        // 2. Main cottage body (two subtle weathering bands: lower storey slightly aged vs upper)
        let mid_y = plinth_top + (eave_y - plinth_top) * 0.48;
        {
            let wall_mesh = if ct.shingle_body { &mut b.cottage_shingle } else { &mut b.cottage_woodwork };
            wall_mesh.box_(c_pt[0], c_pt[1], plinth_top + 0.04, mid_y, ct.half_w, ct.half_d, ct.yaw, shade(body_c, 0.94), ALL);
            wall_mesh.box_(c_pt[0], c_pt[1], mid_y - 0.01, eave_y, ct.half_w, ct.half_d, ct.yaw, body_c, ALL);
            // Gable triangular end walls
            for &sx in &[-ct.half_w, ct.half_w] {
                let a = world_p(sx, eave_y, -ct.half_d);
                let p_b = world_p(sx, eave_y, ct.half_d);
                let apex = world_p(sx, ridge_y, 0.0);
                if sx > 0.0 {
                    wall_mesh.tri(a, p_b, apex, shade(body_c, 0.96));
                } else {
                    wall_mesh.tri(p_b, a, apex, shade(body_c, 0.96));
                }
            }
        }

        // 3. Crisp cream-white vertical corner trim boards on all 4 corners + eave frieze + mid-belt trim
        for &cx_s in &[-1.0_f64, 1.0] {
            for &cz_s in &[-1.0_f64, 1.0] {
                let cp = world_p(cx_s * (ct.half_w - 0.015), 0.0, cz_s * (ct.half_d - 0.015));
                b.cottage_woodwork.box_(cp[0], cp[2], plinth_top + 0.05, eave_y + 0.02, 0.075, 0.075, ct.yaw, trim_c, ALL);
            }
        }
        // Horizontal under-eave frieze trim band around full perimeter
        b.cottage_woodwork.box_(
            c_pt[0],
            c_pt[1],
            eave_y - 0.16,
            eave_y + 0.02,
            ct.half_w + 0.035,
            ct.half_d + 0.035,
            ct.yaw,
            shade(trim_c, 0.95),
            ALL,
        );
        // Subtle horizontal mid-storey belt trim on tall 2-storey clapboard cottages
        if ct.wall_h >= 4.7 {
            b.cottage_woodwork.box_(
                c_pt[0],
                c_pt[1],
                mid_y - 0.045,
                mid_y + 0.045,
                ct.half_w + 0.038,
                ct.half_d + 0.038,
                ct.yaw,
                shade(trim_c, 0.92),
                ALL,
            );
        }

        // 4. Pitched cedar-shingle roof planes with overhanging eaves, solid painted soffits,
        //    exposed rafter tails, scalloped bargeboards (#224 & ochre), ridge cap, brick chimney & dormer
        let ov_x = ct.half_w + 0.34;
        let ov_z = ct.half_d + 0.38;
        let eave_drop_y = eave_y - 0.16;
        let ridge_top_y = ridge_y + 0.08;
        let soffit_c = shade(trim_c, 0.86);
        for &side in &[-1.0_f64, 1.0] {
            let r0 = world_p(-ov_x, ridge_top_y, 0.0);
            let r1 = world_p(ov_x, ridge_top_y, 0.0);
            let e0 = world_p(-ov_x, eave_drop_y, side * ov_z);
            let e1 = world_p(ov_x, eave_drop_y, side * ov_z);
            // Double-sided shingle plane so looking upward from the wooden stairs never back-face culls
            double_quad(&mut b.cottage_shingle, r0, r1, e1, e0, shade(roof_shingle, if side > 0.0 { 1.0 } else { 0.90 }));
            // Solid painted horizontal eave soffit underside between wall & fascia
            let w0 = world_p(-ov_x, eave_drop_y + 0.02, side * ct.half_d);
            let w1 = world_p(ov_x, eave_drop_y + 0.02, side * ct.half_d);
            facing_quad(&mut b.cottage_woodwork, w0, w1, e1, e0, [0.0, -1.0, 0.0], soffit_c);
            // Exposed painted timber rafter tails along overhanging eave soffit
            let n_raft = ((2.0 * ov_x) / 0.54).floor().max(4.0) as usize;
            for ri in 0..=n_raft {
                let rx = -ov_x + 0.08 + (2.0 * ov_x - 0.16) * (ri as f64 / n_raft as f64);
                b.cottage_woodwork.beam(
                    world_p(rx, eave_drop_y + 0.03, side * (ct.half_d - 0.02)),
                    world_p(rx, eave_drop_y - 0.01, side * (ov_z - 0.04)),
                    0.046,
                    0.072,
                    shade(trim_c, 0.90),
                );
            }
            // Crisp white eave fascia board + dark half-round gutter lip
            b.cottage_woodwork.beam(e0, e1, 0.065, 0.17, trim_c);
            b.painted_steel.beam(
                world_p(-ov_x, eave_drop_y - 0.05, side * (ov_z + 0.025)),
                world_p(ov_x, eave_drop_y - 0.05, side * (ov_z + 0.025)),
                0.045,
                0.055,
                srgb_hex(0x3a4044),
            );
            // Gable rake bargeboards + underside rake soffit at both ends (-x and +x)
            for &gx_s in &[-1.0_f64, 1.0] {
                let rg_out = world_p(gx_s * ov_x, ridge_top_y, 0.0);
                let eg_out = world_p(gx_s * ov_x, eave_drop_y, side * ov_z);
                let rg_in = world_p(gx_s * ct.half_w, ridge_top_y - 0.06, 0.0);
                let eg_in = world_p(gx_s * ct.half_w, eave_drop_y - 0.02, side * ov_z);
                // Rake soffit underside
                facing_quad(&mut b.cottage_woodwork, rg_in, rg_out, eg_out, eg_in, [0.0, -1.0, 0.0], soffit_c);
                // Main white bargeboard along gable rake
                b.cottage_woodwork.beam(rg_out, eg_out, 0.065, 0.18, trim_c);
                // Victorian scalloped pendant edge beneath #224 & ochre bargeboards (Wikimedia photo 09!)
                if is_224_or_ochre {
                    let n_sc = 7usize;
                    for si in 1..n_sc {
                        let t = si as f64 / n_sc as f64;
                        let p_sc = lerp3(rg_out, eg_out, t);
                        b.cottage_woodwork.box_(p_sc[0], p_sc[2], p_sc[1] - 0.145, p_sc[1] - 0.055, 0.032, 0.052, ct.yaw, trim_c, ALL);
                    }
                }
            }
        }
        // Roof ridge cap
        b.painted_steel.beam(
            world_p(-ov_x, ridge_top_y + 0.03, 0.0),
            world_p(ov_x, ridge_top_y + 0.03, 0.0),
            0.09,
            0.06,
            srgb_hex(0x3b3835),
        );
        // Weathered red-brick cottage chimney with corbel cap & terracotta flue pot
        let ch_p = world_p(-ct.half_w * 0.48, 0.0, -ct.half_d * 0.36);
        let ch_top = ridge_top_y + 0.62;
        b.brick_landings.box_(ch_p[0], ch_p[2], eave_y + 0.25, ch_top, 0.28, 0.24, ct.yaw, chimney_brick, ALL);
        b.brick_landings.box_(ch_p[0], ch_p[2], ch_top - 0.08, ch_top + 0.04, 0.33, 0.29, ct.yaw, shade(chimney_brick, 0.88), ALL);
        cylinder_seg(&mut b.terracotta, [ch_p[0], ch_top + 0.02, ch_p[2]], [ch_p[0], ch_top + 0.28, ch_p[2]], 0.095, 0.082, 8, srgb_hex(0x9a583f));

        // Roof shed/gable dormer on stair-facing slope of #224 & ochre cottage (photo 09)
        if is_224_or_ochre && ct.half_w >= 2.2 {
            let dm_x = -0.35;
            let dm_z = ct.half_d * 0.56;
            let dm_hw = 0.68;
            let dm_y0 = eave_y + 0.36;
            let dm_y1 = ridge_top_y - 0.08;
            let dm_c = world_p(dm_x, 0.0, dm_z * 0.5);
            b.cottage_woodwork.box_(dm_c[0], dm_c[2], dm_y0, dm_y1, dm_hw, dm_z * 0.5, ct.yaw, body_c, ALL);
            let dr_c = world_p(dm_x, 0.0, dm_z * 0.5 + 0.08);
            b.cottage_shingle.box_(dr_c[0], dr_c[2], dm_y1, dm_y1 + 0.14, dm_hw + 0.12, dm_z * 0.5 + 0.14, ct.yaw, roof_shingle, ALL);
            b.cottage_woodwork.box_(dr_c[0], dr_c[2], dm_y1 - 0.04, dm_y1 + 0.04, dm_hw + 0.13, dm_z * 0.5 + 0.15, ct.yaw, trim_c, ALL);
            emit_cottage_window(
                b,
                world_p(dm_x, 0.5 * (dm_y0 + dm_y1) + 0.04, dm_z),
                [cy, sy],
                [-sy, cy],
                0.44,
                0.34,
                2,
                1,
                0.28,
                trim_c,
                sash_dark,
                glass_col,
            );
        }

        // 5. Stair-approach GABLE END elevations (+x and -x): multi-pane trimmed windows on main &
        //    upper storeys + attic gable window/louver + downhill foundation cellar louver!
        //    (Directly faces the climber camera in `flb_01` and `flb_02` — eliminates blank sidewalls!)
        let gable_win_hw = if ct.half_d >= 1.35 { 0.62 } else { 0.46 };
        let gable_cols = if ct.half_d >= 1.35 { 2 } else { 2 };
        for (g_i, &gx_s) in [-1.0_f64, 1.0].iter().enumerate() {
            let out_n = [gx_s * cy, gx_s * sy];
            // u_dir runs along local z so cross(u_dir, +Y) aligns with outward normal
            let u_dir = if gx_s > 0.0 { [sy, -cy] } else { [-sy, cy] };
            let gx = gx_s * ct.half_w;
            let blind_lo = if (c_idx + g_i) % 2 == 0 { 0.0 } else { 0.30 };
            let blind_hi = if (c_idx + g_i) % 2 == 0 { 0.34 } else { 0.0 };

            // Lower-storey trimmed multi-pane window
            let wy_lo = plinth_top + (mid_y - plinth_top) * 0.54;
            if mid_y - plinth_top >= 1.6 {
                emit_cottage_window(
                    b,
                    world_p(gx, wy_lo, 0.0),
                    u_dir,
                    out_n,
                    gable_win_hw,
                    0.56,
                    gable_cols,
                    2,
                    blind_lo,
                    trim_c,
                    sash_dark,
                    glass_col,
                );
            }
            // Upper-storey trimmed multi-pane window
            let wy_hi = mid_y + (eave_y - mid_y) * 0.50;
            if eave_y - mid_y >= 1.6 {
                emit_cottage_window(
                    b,
                    world_p(gx, wy_hi, 0.0),
                    u_dir,
                    out_n,
                    gable_win_hw,
                    0.58,
                    gable_cols,
                    2,
                    blind_hi,
                    trim_c,
                    sash_dark,
                    glass_col,
                );
            }
            // Attic gable peak window or louvered vent centered in the gable triangle
            let attic_y = eave_y + 0.62;
            if (c_idx + g_i) % 2 == 0 {
                emit_cottage_window(
                    b,
                    world_p(gx, attic_y, 0.0),
                    u_dir,
                    out_n,
                    0.30,
                    0.34,
                    2,
                    1,
                    0.0,
                    trim_c,
                    sash_dark,
                    glass_col,
                );
            } else {
                emit_cottage_louver(b, world_p(gx, attic_y, 0.0), u_dir, out_n, 0.28, 0.32, trim_c, shade(trim_c, 0.78));
            }
            // Recessed cellar crawlspace louver on tall exposed downhill stone/brick plinths
            let g_end = ground(world_p(gx, 0.0, 0.0)[0], world_p(gx, 0.0, 0.0)[2]);
            let plinth_exp = plinth_top - g_end;
            if plinth_exp >= 0.85 {
                let vent_y = (plinth_top - 0.42).max(g_end + 0.35);
                emit_cottage_louver(
                    b,
                    world_p(gx + gx_s * 0.055, vent_y, 0.0),
                    u_dir,
                    out_n,
                    0.36,
                    0.18,
                    shade(trim_c, 0.82),
                    srgb_hex(0x282d30),
                );
            }
        }

        // 6. Front facade (+z local faces Filbert Steps): upper paired windows + lower window +
        //    recessed multi-pane French/paneled entry door + brass porch lantern + entry hood
        let f_out = [-sy, cy];
        let f_u = [cy, sy];
        let wy_upper = mid_y + (eave_y - mid_y) * 0.52;
        for (wi, &wx) in [-1.28_f64, 1.18].iter().enumerate() {
            if wx.abs() + 0.68 <= ct.half_w - 0.14 {
                emit_cottage_window(
                    b,
                    world_p(wx, wy_upper, ct.half_d),
                    f_u,
                    f_out,
                    0.58,
                    0.56,
                    2,
                    2,
                    if (c_idx + wi) % 2 == 0 { 0.34 } else { 0.0 },
                    trim_c,
                    sash_dark,
                    glass_col,
                );
            }
        }
        // Lower-storey garden window beside the entry door
        let wx_low: f64 = -1.18;
        let wy_low = plinth_top + (mid_y - plinth_top) * 0.56;
        if wx_low.abs() + 0.62 <= ct.half_w - 0.14 && mid_y - plinth_top >= 1.5 {
            emit_cottage_window(
                b,
                world_p(wx_low, wy_low, ct.half_d),
                f_u,
                f_out,
                0.54,
                0.56,
                2,
                2,
                if c_idx % 2 == 0 { 0.0 } else { 0.36 },
                trim_c,
                sash_dark,
                glass_col,
            );
        }
        // Lower recessed paneled entry door with 6-pane glass upper light, white casing, drip hood & brass lantern
        let dx_door = 0.88_f64.min(ct.half_w - 0.72);
        let d_bot = plinth_top + 0.04;
        let d_top = (d_bot + 2.08).min(mid_y - 0.12);
        let d_mid = 0.5 * (d_bot + d_top);
        let fz = ct.half_d + 0.025;
        // Dark door leaf panel
        facing_quad(
            &mut b.cottage_woodwork,
            world_p(dx_door - 0.44, d_bot, fz),
            world_p(dx_door + 0.44, d_bot, fz),
            world_p(dx_door + 0.44, d_top, fz),
            world_p(dx_door - 0.44, d_top, fz),
            [-sy, 0.0, cy],
            door_col,
        );
        // Upper 6-pane door glazing on dark opaque architectural glass
        let dl_y0 = d_bot + (d_top - d_bot) * 0.46;
        let dl_y1 = d_top - 0.14;
        if dl_y1 - dl_y0 > 0.35 {
            facing_quad(
                &mut b.cottage_glass,
                world_p(dx_door - 0.30, dl_y0, fz + 0.014),
                world_p(dx_door + 0.30, dl_y0, fz + 0.014),
                world_p(dx_door + 0.30, dl_y1, fz + 0.014),
                world_p(dx_door - 0.30, dl_y1, fz + 0.014),
                [-sy, 0.0, cy],
                glass_col,
            );
            let dm_p = world_p(dx_door, 0.0, fz + 0.024);
            b.cottage_woodwork.box_(dm_p[0], dm_p[2], dl_y0, dl_y1, 0.014, 0.014, ct.yaw, trim_c, ALL);
            for frac in [0.33, 0.67] {
                let ly = dl_y0 + (dl_y1 - dl_y0) * frac;
                b.cottage_woodwork.box_(dm_p[0], dm_p[2], ly - 0.012, ly + 0.012, 0.29, 0.014, ct.yaw, trim_c, ALL);
            }
        }
        // Crisp white door casing & projecting header cornice (wall-aligned boxes)
        let d_jl = world_p(dx_door - 0.49, 0.0, fz + 0.03);
        let d_jr = world_p(dx_door + 0.49, 0.0, fz + 0.03);
        let d_hd = world_p(dx_door, 0.0, fz + 0.045);
        b.cottage_woodwork.box_(d_jl[0], d_jl[2], d_bot, d_top + 0.09, 0.052, 0.048, ct.yaw, trim_c, ALL);
        b.cottage_woodwork.box_(d_jr[0], d_jr[2], d_bot, d_top + 0.09, 0.052, 0.048, ct.yaw, trim_c, ALL);
        b.cottage_woodwork.box_(d_hd[0], d_hd[2], d_top, d_top + 0.11, 0.56, 0.056, ct.yaw, trim_c, ALL);
        b.cottage_woodwork.box_(d_hd[0], d_hd[2], d_top + 0.10, d_top + 0.155, 0.61, 0.072, ct.yaw, shade(trim_c, 0.94), ALL);
        // Brass door handle & wall-mounted bronze porch sconce lantern beside entry
        let knob = world_p(dx_door + 0.34, d_mid - 0.08, fz + 0.04);
        b.painted_steel.box_(knob[0], knob[2], knob[1] - 0.04, knob[1] + 0.04, 0.025, 0.035, ct.yaw, srgb_hex(0xb8964e), ALL);
        let lan = world_p(dx_door - 0.64, d_top - 0.32, fz + 0.10);
        b.painted_steel.box_(lan[0], lan[2], lan[1] + 0.09, lan[1] + 0.14, 0.075, 0.075, ct.yaw, sash_dark, ALL);
        b.glass.box_(lan[0], lan[2], lan[1] - 0.09, lan[1] + 0.09, 0.055, 0.055, ct.yaw, srgb_hex(0xf4e3bd), ALL);

        // 7. Wooden porch deck, enclosed framed skirt, scalloped Victorian balusters & return railings
        //    (return railings wrap both ±x ends so stair-climbing views read the full porch!)
        if ct.has_porch {
            let pz0 = ct.half_d;
            let pz1 = ct.half_d + ct.porch_depth();
            let py = plinth_top;
            up_quad(
                &mut b.timber_stairs,
                world_p(-ct.half_w, py, pz0),
                world_p(ct.half_w, py, pz0),
                world_p(ct.half_w, py, pz1),
                world_p(-ct.half_w, py, pz1),
                srgb_hex(0x74685b),
            );
            // Projecting wooden porch deck rim fascia
            b.cottage_woodwork.beam(world_p(-ct.half_w, py - 0.07, pz1), world_p(ct.half_w, py - 0.07, pz1), 0.06, 0.14, shade(trim_c, 0.90));
            // Grounded enclosed porch skirt (front + both ±x side skirts down to base_y)
            facing_quad(
                &mut b.cottage_woodwork,
                world_p(-ct.half_w, base_y, pz1),
                world_p(ct.half_w, base_y, pz1),
                world_p(ct.half_w, py - 0.08, pz1),
                world_p(-ct.half_w, py - 0.08, pz1),
                [-sy, 0.0, cy],
                shade(body_c, 0.80),
            );
            for &sx in &[-1.0_f64, 1.0] {
                let px = sx * ct.half_w;
                facing_quad(
                    &mut b.cottage_woodwork,
                    world_p(px, base_y, pz0),
                    world_p(px, base_y, pz1),
                    world_p(px, py - 0.08, pz1),
                    world_p(px, py - 0.08, pz0),
                    [sx * cy, 0.0, sx * sy],
                    shade(body_c, 0.78),
                );
                // Vertical corner trim post on under-porch skirt
                let sp = world_p(px, 0.0, pz1);
                b.cottage_woodwork.box_(sp[0], sp[2], base_y, py, 0.06, 0.06, ct.yaw, shade(trim_c, 0.86), ALL);
            }
            // Front scalloped Victorian balustrade + left/right porch return railings
            let rh = std.fence_max;
            let rail_z = pz1 - 0.045;
            emit_scalloped_balustrade(b, world_p(-ct.half_w + 0.05, py, rail_z), world_p(ct.half_w - 0.05, py, rail_z), rh, is_224_or_ochre, trim_c);
            emit_scalloped_balustrade(b, world_p(-ct.half_w + 0.05, py, pz0 + 0.06), world_p(-ct.half_w + 0.05, py, rail_z), rh, is_224_or_ochre, trim_c);
            emit_scalloped_balustrade(b, world_p(ct.half_w - 0.05, py, pz0 + 0.06), world_p(ct.half_w - 0.05, py, rail_z), rh, is_224_or_ochre, trim_c);

            // Sloped shingled porch entry awning / rain hood with knee brackets over the entry door
            if !ct.has_gatehood && d_top + 0.55 < eave_y {
                let aw_y0 = d_top + 0.14;
                let aw_y1 = d_top + 0.46;
                let aw_x0 = (dx_door - 0.72).max(-ct.half_w + 0.12);
                let aw_x1 = (dx_door + 0.72).min(ct.half_w - 0.12);
                let aw_z1 = pz0 + 0.86_f64.min(ct.porch_depth() - 0.12);
                double_quad(
                    &mut b.cottage_shingle,
                    world_p(aw_x0, aw_y1, pz0 - 0.02),
                    world_p(aw_x1, aw_y1, pz0 - 0.02),
                    world_p(aw_x1, aw_y0, aw_z1),
                    world_p(aw_x0, aw_y0, aw_z1),
                    roof_shingle,
                );
                b.cottage_woodwork.beam(world_p(aw_x0, aw_y0, aw_z1), world_p(aw_x1, aw_y0, aw_z1), 0.055, 0.095, trim_c);
                for &kx in &[aw_x0 + 0.10, aw_x1 - 0.10] {
                    b.cottage_woodwork.beam(world_p(kx, aw_y0 - 0.42, pz0 + 0.02), world_p(kx, aw_y0, aw_z1 - 0.10), 0.052, 0.052, trim_c);
                }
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
                // Real climbing English ivy drapes along non-fenced dry-stack stone walls route
                // through `eo-props::ground_plants` ("ivy") via `ground_plant_placements`.
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Garden Mulch Terraces & Surveyed Asset-First Botanical Placement Planners
// ---------------------------------------------------------------------------
//
// Zero procedural trees, trunks, shrubs, ferns, ivy, or blossoms are built as
// landmark meshes here. Only terrain-conforming dark soil mulch terraces stay
// in the civil mesh; all vegetation is exported below as surveyed placement
// descriptors consumed by `eo-app` through Earth Online's real foliage
// pipelines (`Arbor 2`, `ez-tree`, `V_SPECIMEN`, `ground_plants`, and
// committed Cycles-baked `public/assets/park-heroes/*.glb` ferns & orchids).

/// Rich dark garden soil & bark-mulch terraces inside Grace Marchant Garden &
/// Filbert Steps Garden beneath the instanced ferns, shrubs, and trees.
fn build_garden_soil_beds(b: &mut Builder, ground: &dyn Fn(f64, f64) -> f64) {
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
}

/// Real Earth Online tree species pipeline routed for each Telegraph Hill garden tree.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FilbertTreeKind {
    /// Arbor 2 hero `SouthernMagnolia` (glossy dark evergreen broadleaf).
    SouthernMagnolia,
    /// Arbor 2 hero `NzChristmasTree` (classic SF spreading coastal crimson-flowering canopy).
    NzChristmasTree,
    /// Arbor 2 hero `BrisbaneBox` (lush rounded hillside shade canopy).
    BrisbaneBox,
    /// Arbor 2 hero `IndianLaurelFig` (dense overhanging shade tree).
    IndianLaurelFig,
    /// Arbor 2 hero `WaterGum` (graceful multi-stem coastal garden tree).
    WaterGum,
    /// Curated 512px alpha-cutout PBR `PARK_BLOSSOM_TREE` (airy spring pink/lavender cherry plum).
    BlossomPlum,
    /// ez-tree coastal `monterey-cypress` (`Kind::Tree(0)`).
    MontereyCypress,
    /// ez-tree `garden-tree-broadleaf` (`V_GARDEN_TREE + 0`, cottage fruit/ornamental tree).
    GardenBroadleaf,
    /// ez-tree `garden-tree-evergreen` (`V_GARDEN_TREE + 1`, dense cottage citrus/loquat).
    GardenEvergreen,
}

/// Surveyed hillside tree placement (scaled world metres) for `eo-app` real-tree pipelines.
#[derive(Clone, Copy, Debug)]
pub struct TreePlacement {
    pub pos: [f64; 3],
    pub yaw: f64,
    pub height_m: f64,
    pub crown_r_m: f64,
    pub kind: FilbertTreeKind,
    pub seed: u32,
}

/// Real Earth Online shrub / architectural flax species pipeline routed for border plantings.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FilbertShrubKind {
    /// Curated 512px alpha-cutout PBR `PARK_SHRUB_HEDGE` (glossy emerald + scarlet-blooming *Metrosideros*).
    ParkHedgeFlowering,
    /// Curated 512px alpha-cutout PBR `PARK_FLAX_AGAVE` (arching NZ flax / agave sword-blade drifts).
    ParkFlaxAgave,
    /// ez-tree `garden-pittosporum` (`V_GARDEN + 0`, lush 3 m screening garden shrub).
    GardenPittosporum,
    /// ez-tree `garden-boxwood` (`V_GARDEN + 1`, dense glossy rounded garden shrub).
    GardenBoxwood,
    /// ez-tree `garden-rosemary` (`V_GARDEN + 2`, grey-green Mediterranean hillside shrub).
    GardenRosemary,
}

/// Surveyed hillside shrub / flax placement (scaled world metres) with slope gradient.
#[derive(Clone, Copy, Debug)]
pub struct ShrubPlacement {
    pub pos: [f64; 3],
    pub yaw: f64,
    pub scale: [f32; 3],
    pub kind: FilbertShrubKind,
    pub tint: [f32; 3],
    pub grad: [f32; 2],
    pub seed: u32,
}

/// Surveyed `eo-props::ground_plants` placement (climbing ivy, perennials, succulents, litter, moss).
#[derive(Clone, Copy, Debug)]
pub struct GroundPlantPlacement {
    pub pos: [f64; 3],
    pub yaw: f32,
    pub scale: [f32; 3],
    pub species_id: &'static str,
    pub tint: [f32; 3],
    pub grad: [f32; 2],
    pub is_ivy: bool,
    pub seed: u32,
}

/// Committed Blender Cycles-baked hero `.glb` models (`public/assets/park-heroes/`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FilbertHeroKind {
    /// `public/assets/park-heroes/highland_fern_cluster-v1.glb` (12,952 tris, Cycles-baked PBR).
    HighlandFern,
    /// `public/assets/park-heroes/orchid_terracotta_hero-v1.glb` (12,780 tris, Cycles-baked PBR).
    TerracottaOrchid,
}

/// Surveyed placement for committed `public/assets/park-heroes/*.glb` botanical heroes.
#[derive(Clone, Copy, Debug)]
pub struct HeroBotanicalPlacement {
    pub pos: [f64; 3],
    pub yaw: f64,
    pub scale: [f64; 3],
    pub kind: FilbertHeroKind,
}

/// Fast O(1) tile / fine-cell bounding-box check (scaled world metres).
/// Always returns `false` when `--no-filbert-steps` is set.
pub fn tile_intersects(x0: f64, z0: f64, x1: f64, z1: f64) -> bool {
    if !enabled() {
        return false;
    }
    let s = eo_data::groundscale::scale().max(1e-6);
    let min_x = 1200.0 * s;
    let max_x = 1424.0 * s;
    let min_z = -2724.0 * s;
    let max_z = -2618.0 * s;
    x1 >= min_x && x0 <= max_x && z1 >= min_z && z0 <= max_z
}

fn terrain_grad(ground: &dyn Fn(f64, f64) -> f64, x: f64, z: f64) -> [f32; 2] {
    let d = 0.5;
    let gx = ((ground(x + d, z) - ground(x - d, z)) / (2.0 * d)).clamp(-1.2, 1.2) as f32;
    let gz = ((ground(x, z + d) - ground(x, z - d)) / (2.0 * d)).clamp(-1.2, 1.2) as f32;
    [gx, gz]
}

fn trim_polyline_start(pts: &[[f64; 2]], trim_m: f64) -> Vec<[f64; 2]> {
    let mut out: Vec<[f64; 2]> = pts.iter().map(|&p| plan(p)).collect();
    if out.len() >= 2 {
        let l = dist2(out[0], out[1]);
        if l > trim_m + 0.5 {
            let t = trim_m / l;
            out[0] = lerp2(out[0], out[1], t);
        }
    }
    out
}

/// Surveyed real-asset trees framing the Filbert Street Steps & Telegraph Hill gardens.
/// Every trunk strictly clears existing buildings, cottages, and all stair/boardwalk runs.
pub fn tree_placements(ground: &dyn Fn(f64, f64) -> f64) -> Vec<TreePlacement> {
    if !enabled() {
        return Vec::new();
    }
    use FilbertTreeKind::*;
    let specs: &[([f64; 2], f64, f64, FilbertTreeKind)] = &[
        // Lower Sansome bluff framing concrete cliff piers (flb_04)
        ([1401.0, -2661.8], 7.4, 2.8, WaterGum),
        ([1394.5, -2671.5], 7.2, 2.7, SouthernMagnolia),
        ([1394.0, -2661.5], 7.6, 2.9, BrisbaneBox),
        ([1388.5, -2661.8], 8.2, 3.0, NzChristmasTree),
        ([1383.5, -2670.8], 10.5, 2.2, MontereyCypress),
        // Napier Lane & lower wooden Filbert Steps canopy (flb_01)
        ([1376.8, -2669.2], 7.6, 3.0, SouthernMagnolia),
        ([1370.8, -2659.2], 6.4, 2.8, BlossomPlum),
        ([1369.5, -2668.8], 5.2, 2.2, GardenEvergreen),
        ([1360.5, -2657.8], 5.6, 2.3, GardenBroadleaf),
        ([1358.4, -2666.5], 8.2, 3.2, BrisbaneBox),
        ([1354.5, -2654.2], 6.8, 3.0, BlossomPlum),
        ([1347.8, -2665.5], 8.4, 3.1, NzChristmasTree),
        ([1345.5, -2652.8], 5.4, 2.2, GardenEvergreen),
        // Grace Marchant Garden, Darrell Place & Montgomery overlook canopy (flb_02)
        ([1338.8, -2652.2], 9.0, 3.4, IndianLaurelFig),
        ([1338.8, -2664.6], 7.4, 2.9, SouthernMagnolia),
        ([1336.5, -2651.2], 11.2, 2.4, MontereyCypress),
        ([1329.0, -2663.5], 6.0, 2.4, GardenBroadleaf),
        ([1320.5, -2654.5], 8.2, 3.1, BrisbaneBox),
        ([1318.0, -2657.8], 8.8, 3.3, NzChristmasTree),
        // Upper 72-step concrete Filbert Steps Garden toward Telegraph Hill Blvd / Coit Tower (flb_05)
        ([1276.8, -2641.8], 8.0, 3.0, SouthernMagnolia),
        ([1272.2, -2651.5], 5.4, 2.2, GardenEvergreen),
        ([1267.5, -2652.0], 7.8, 3.0, BlossomPlum),
        ([1263.5, -2640.2], 8.2, 3.0, WaterGum),
        ([1256.5, -2651.0], 8.6, 3.2, IndianLaurelFig),
        ([1249.5, -2649.4], 8.4, 3.1, BrisbaneBox),
        ([1236.5, -2639.5], 9.2, 3.3, NzChristmasTree),
        ([1220.0, -2632.0], 10.6, 2.4, MontereyCypress),
    ];

    let mut out = Vec::with_capacity(specs.len());
    for (i, &(raw_p, height_m, crown_r_m, kind)) in specs.iter().enumerate() {
        if inside_existing_building_raw(raw_p[0], raw_p[1], 0.55)
            || inside_filbert_cottage_raw(raw_p[0], raw_p[1], 0.55)
            || on_stair_walkway_raw(raw_p[0], raw_p[1], 1.50)
        {
            continue;
        }
        let p = plan(raw_p);
        let gy = ground(p[0], p[1]);
        let yaw = hash_u(i as i64 + 17, 3, 211) * TAU;
        let seed = ((i as u32 + 11).wrapping_mul(0x9e37_79b9)) ^ 0x51a7_3c1d;
        out.push(TreePlacement {
            pos: [p[0], gy - 0.14, p[1]],
            yaw,
            height_m,
            crown_r_m,
            kind,
            seed,
        });
    }
    out
}

/// Surveyed real-asset shrubs & architectural NZ flax/agave drifts lining Filbert Steps.
pub fn shrub_placements(ground: &dyn Fn(f64, f64) -> f64) -> Vec<ShrubPlacement> {
    if !enabled() {
        return Vec::new();
    }
    use FilbertShrubKind::*;
    let all_runs: &[(&[[f64; 2]], f64)] = &[
        (LOWER_CONCRETE_PTS, 2.45),
        (WOODEN_MAIN_LOWER, 2.35),
        (WOODEN_GARDEN_DOGLEG, 2.45),
        (WOODEN_MAIN_UPPER, 2.35),
        (NAPIER_LANE_PTS, 1.95),
        (DARRELL_PLACE_PTS, 2.05),
        (UPPER_CONCRETE_72_PTS, 2.45),
        (UPPER_GARDEN_WALK_PTS, 2.25),
    ];

    let mut out = Vec::new();
    let mut plant_id = 600usize;
    for &(run, base_off) in all_runs {
        for seg in run.windows(2) {
            let len = dist2(seg[0], seg[1]);
            if len < 0.8 {
                continue;
            }
            let dir = [(seg[1][0] - seg[0][0]) / len, (seg[1][1] - seg[0][1]) / len];
            let right = [-dir[1], dir[0]];
            let n_steps = (len / 2.85).ceil().max(1.0) as usize;
            for k in 0..n_steps {
                let t = (k as f64 + 0.5) / n_steps as f64;
                let base_c = lerp2(seg[0], seg[1], t);
                for &side in &[-1.0_f64, 1.0] {
                    plant_id += 1;
                    let off = base_off + 1.95 * hash_u(plant_id as i64, 1, 223);
                    let raw_p = [base_c[0] + right[0] * off * side, base_c[1] + right[1] * off * side];
                    if inside_existing_building_raw(raw_p[0], raw_p[1], 0.55)
                        || inside_filbert_cottage_raw(raw_p[0], raw_p[1], 0.55)
                        || on_stair_walkway_raw(raw_p[0], raw_p[1], 1.35)
                    {
                        continue;
                    }
                    let wp = plan(raw_p);
                    let gy = ground(wp[0], wp[1]);
                    let grad = terrain_grad(ground, wp[0], wp[1]);
                    let yaw = hash_u(plant_id as i64, 3, 227) * TAU;
                    let u_kind = hash_u(plant_id as i64, 7, 229);
                    let u_sz = hash_u(plant_id as i64, 9, 233) as f32;
                    let u_v = (0.86 + 0.28 * hash_u(plant_id as i64, 11, 239)) as f32;
                    let u_w = (hash_u(plant_id as i64, 13, 241) - 0.5) as f32 * 0.14;
                    let tint = [
                        (u_v * (1.0 + u_w)).clamp(0.76, 1.18),
                        u_v.clamp(0.78, 1.16),
                        (u_v * (1.0 - u_w)).clamp(0.76, 1.18),
                    ];
                    let (kind, scale, sink) = if u_kind < 0.28 {
                        // Curated Metrosideros / Pittosporum emerald + crimson flowering shrub (1.5 m native)
                        let s = 0.62 + 0.34 * u_sz;
                        (ParkHedgeFlowering, [s, s * (0.90 + 0.18 * u_sz), s], 0.08)
                    } else if u_kind < 0.44 {
                        // Curated architectural NZ Flax / Agave sweeping sword-blade drift (1.75 m native)
                        let s = 0.54 + 0.28 * u_sz;
                        (ParkFlaxAgave, [s, s * 0.92, s], 0.06)
                    } else if u_kind < 0.66 {
                        // ez-tree Pittosporum lush screening shrub (3.0 m native)
                        let s = 0.52 + 0.30 * u_sz;
                        (GardenPittosporum, [s, s, s * 0.95], 0.14)
                    } else if u_kind < 0.84 {
                        // ez-tree glossy dark rounded Boxwood (1.3 m native)
                        let s = 0.72 + 0.40 * u_sz;
                        (GardenBoxwood, [s, s * 0.94, s], 0.12)
                    } else {
                        // ez-tree Mediterranean Rosemary / Lavender shrub (0.9 m native)
                        let s = 0.88 + 0.42 * u_sz;
                        (GardenRosemary, [s, s * 0.95, s], 0.10)
                    };
                    let seed = (plant_id as u32).wrapping_mul(0x9e37_79b9) ^ 0x464c_4253;
                    out.push(ShrubPlacement {
                        pos: [wp[0], gy - sink, wp[1]],
                        yaw,
                        scale,
                        kind,
                        tint,
                        grad,
                        seed,
                    });
                }
            }
        }
    }
    out
}

/// Surveyed `eo-props::ground_plants` placements: climbing English ivy on Darrell crib walls,
/// stone garden retaining walls, and upper concrete cheek walls; blooming SF perennials
/// (agapanthus, red valerian, salvia, lavender, ceanothus, aeonium, sweet alyssum, rosemary);
/// and natural fallen dry leaf litter & moss cushions along shaded borders.
pub fn ground_plant_placements(ground: &dyn Fn(f64, f64) -> f64) -> Vec<GroundPlantPlacement> {
    if !enabled() {
        return Vec::new();
    }
    let mut out = Vec::new();
    let mut pid = 1200usize;

    // 1. Real climbing English ivy ("ivy", Form::Vine) on Darrell Place timber crib wall
    if let Ok(std) = StairStandards::load() {
        let dar = trim_polyline_start(DARRELL_PLACE_PTS, 1.15);
        let dar_w = std.alley_width_min * 0.94;
        for seg in dar.windows(2) {
            let len = dist2(seg[0], seg[1]);
            if len < 0.6 {
                continue;
            }
            let dir = [(seg[1][0] - seg[0][0]) / len, (seg[1][1] - seg[0][1]) / len];
            let right = [-dir[1], dir[0]]; // faces east toward Darrell walk from west crib wall
            let n_patches = (len / 2.6).ceil().max(1.0) as usize;
            for k in 0..n_patches {
                pid += 1;
                let p = lerp2(seg[0], seg[1], (k as f64 + 0.5) / n_patches as f64);
                let uw = -(dar_w * 0.5 + 0.04);
                let wp = [p[0] + right[0] * uw, p[1] + right[1] * uw];
                let gy = ground(wp[0], wp[1]);
                let yaw = right[0].atan2(right[1]) as f32;
                let sc = (0.85 + 0.35 * hash_u(pid as i64, 1, 307)) as f32;
                out.push(GroundPlantPlacement {
                    pos: [wp[0], gy + 0.10, wp[1]],
                    yaw,
                    scale: [sc, sc * 0.85, sc],
                    species_id: "ivy",
                    tint: [0.92, 1.0, 0.90],
                    grad: [0.0, 0.0],
                    is_ivy: true,
                    seed: (pid as u32).wrapping_mul(0x9e37_79b9),
                });
            }
        }
    }

    // 2. Real climbing English ivy along non-fenced dry-stack stone garden retaining walls
    for (fi, &(raw_a, raw_b, with_fence)) in FENCE_SPECS.iter().enumerate() {
        if with_fence {
            continue;
        }
        let a = plan(raw_a);
        let c = plan(raw_b);
        let len = dist2(a, c);
        if len < 0.8 {
            continue;
        }
        let dir = [(c[0] - a[0]) / len, (c[1] - a[1]) / len];
        let right = [-dir[1], dir[0]];
        let n_patches = (len / 2.5).ceil().max(1.0) as usize;
        for k in 0..n_patches {
            pid += 1;
            let p = lerp2(a, c, (k as f64 + 0.5) / n_patches as f64);
            let wp = [p[0] + right[0] * 0.16, p[1] + right[1] * 0.16];
            let gy = ground(wp[0], wp[1]);
            let yaw = right[0].atan2(right[1]) as f32;
            let sc = (0.80 + 0.35 * hash_u(pid as i64 + fi as i64, 3, 311)) as f32;
            out.push(GroundPlantPlacement {
                pos: [wp[0], gy - 0.04, wp[1]],
                yaw,
                scale: [sc, sc * 0.72, sc],
                species_id: "ivy",
                tint: [0.90, 0.98, 0.88],
                grad: [0.0, 0.0],
                is_ivy: true,
                seed: (pid as u32).wrapping_mul(0x9e37_79b9),
            });
        }
    }

    // 3. Real climbing English ivy flanking the shaded north concrete cheek wall of upper Filbert Steps
    for seg in UPPER_CONCRETE_72_PTS.windows(2).chain(UPPER_GARDEN_WALK_PTS.windows(2)) {
        let a = plan(seg[0]);
        let c = plan(seg[1]);
        let len = dist2(a, c);
        if len < 0.8 {
            continue;
        }
        let dir = [(c[0] - a[0]) / len, (c[1] - a[1]) / len];
        let right = [-dir[1], dir[0]];
        let n_patches = (len / 3.2).ceil().max(1.0) as usize;
        for k in 0..n_patches {
            pid += 1;
            let raw_m = lerp2(seg[0], seg[1], (k as f64 + 0.5) / n_patches as f64);
            let raw_p = [raw_m[0] + right[0] * 1.48, raw_m[1] + right[1] * 1.48];
            if inside_existing_building_raw(raw_p[0], raw_p[1], 0.25) {
                continue;
            }
            let wp = plan(raw_p);
            let gy = ground(wp[0], wp[1]);
            // Face inward toward the concrete stairs (-right)
            let yaw = (-right[0]).atan2(-right[1]) as f32;
            let sc = (0.90 + 0.35 * hash_u(pid as i64, 5, 313)) as f32;
            out.push(GroundPlantPlacement {
                pos: [wp[0], gy + 0.08, wp[1]],
                yaw,
                scale: [sc, sc * 0.82, sc],
                species_id: "ivy",
                tint: [0.88, 0.96, 0.86],
                grad: [0.0, 0.0],
                is_ivy: true,
                seed: (pid as u32).wrapping_mul(0x9e37_79b9),
            });
        }
    }

    // 4. Blooming Telegraph Hill cottage-garden perennials, succulents, moss & fallen leaf litter
    //    bordering every stair run strictly outside handrails.
    let species_cycle: [&str; 10] = [
        "agapanthus",
        "valerian",
        "salvia",
        "lavender",
        "ceanothus",
        "aeonium",
        "alyssum",
        "rosemary",
        "litter",
        "moss",
    ];
    let border_runs: &[(&[[f64; 2]], f64)] = &[
        (LOWER_CONCRETE_PTS, 1.75),
        (WOODEN_MAIN_LOWER, 1.60),
        (WOODEN_GARDEN_DOGLEG, 1.70),
        (WOODEN_MAIN_UPPER, 1.60),
        (NAPIER_LANE_PTS, 1.45),
        (DARRELL_PLACE_PTS, 1.50),
        (UPPER_CONCRETE_72_PTS, 1.85),
        (UPPER_GARDEN_WALK_PTS, 1.70),
    ];

    for &(run, base_off) in border_runs {
        for seg in run.windows(2) {
            let len = dist2(seg[0], seg[1]);
            if len < 0.7 {
                continue;
            }
            let dir = [(seg[1][0] - seg[0][0]) / len, (seg[1][1] - seg[0][1]) / len];
            let right = [-dir[1], dir[0]];
            let n_steps = (len / 1.55).ceil().max(1.0) as usize;
            for k in 0..n_steps {
                let t = (k as f64 + 0.5) / n_steps as f64;
                let base_c = lerp2(seg[0], seg[1], t);
                for &side in &[-1.0_f64, 1.0] {
                    pid += 1;
                    let off = base_off + 1.35 * hash_u(pid as i64, 2, 317);
                    let raw_p = [base_c[0] + right[0] * off * side, base_c[1] + right[1] * off * side];
                    if inside_existing_building_raw(raw_p[0], raw_p[1], 0.35)
                        || inside_filbert_cottage_raw(raw_p[0], raw_p[1], 0.35)
                        || on_stair_walkway_raw(raw_p[0], raw_p[1], 1.18)
                    {
                        continue;
                    }
                    let wp = plan(raw_p);
                    let gy = ground(wp[0], wp[1]);
                    let grad = terrain_grad(ground, wp[0], wp[1]);
                    let species_id = species_cycle[pid % species_cycle.len()];
                    let yaw = (hash_u(pid as i64, 5, 331) * TAU) as f32;
                    let sc = (0.95 + 0.45 * hash_u(pid as i64, 7, 337)) as f32;
                    let v = (0.88 + 0.24 * hash_u(pid as i64, 9, 347)) as f32;
                    let sink = if species_id == "litter" || species_id == "moss" { 0.01 } else { 0.05 };
                    out.push(GroundPlantPlacement {
                        pos: [wp[0], gy - sink, wp[1]],
                        yaw,
                        scale: [sc, sc * (0.92 + 0.18 * hash_u(pid as i64, 11, 349) as f32), sc],
                        species_id,
                        tint: [v, v, v],
                        grad,
                        is_ivy: false,
                        seed: (pid as u32).wrapping_mul(0x9e37_79b9),
                    });
                }
            }
        }
    }
    out
}

/// Surveyed placements for committed Blender Cycles-baked botanical hero `.glb`s
/// (`public/assets/park-heroes/highland_fern_cluster-v1.glb` and `orchid_terracotta_hero-v1.glb`).
pub fn hero_botanical_placements(ground: &dyn Fn(f64, f64) -> f64) -> Vec<HeroBotanicalPlacement> {
    if !enabled() {
        return Vec::new();
    }
    let mut out = Vec::new();

    // 1. Lush Cycles-baked 3D highland/sword fern clusters flanking the steep bluff piers,
    //    wooden Filbert Steps, Napier Lane, Grace Marchant Garden & upper concrete cheek walls.
    let fern_raw: &[([f64; 2], f64)] = &[
        // Lower concrete cliff bank (visible in flb_04 beneath tall concrete piers)
        ([1402.0, -2664.2], 1.12),
        ([1397.8, -2663.6], 1.04),
        ([1394.0, -2669.4], 0.96),
        ([1390.8, -2663.2], 1.15),
        ([1386.6, -2669.2], 1.08),
        // Lower wooden steps & Napier Lane corner (visible in flb_01)
        ([1377.4, -2662.2], 0.94),
        ([1375.8, -2667.4], 1.02),
        ([1371.4, -2661.4], 0.98),
        ([1369.6, -2667.2], 0.90),
        ([1365.4, -2661.2], 1.06),
        ([1364.2, -2666.6], 0.92),
        ([1359.8, -2660.4], 1.10),
        ([1358.2, -2666.0], 0.96),
        // Grace Marchant Garden mid-climb & dogleg (visible in flb_02)
        ([1353.4, -2659.6], 1.08),
        ([1351.8, -2665.2], 0.94),
        ([1346.8, -2658.6], 1.14),
        ([1345.2, -2664.4], 1.00),
        ([1339.6, -2657.8], 1.12),
        ([1338.0, -2662.4], 0.98),
        ([1331.8, -2654.8], 1.06),
        ([1327.6, -2648.6], 1.02),
        ([1323.0, -2653.8], 0.96),
        // Upper 72-step concrete stairs & Filbert Steps Garden (visible in flb_05)
        ([1278.4, -2643.2], 1.02),
        ([1274.2, -2649.0], 0.95),
        ([1266.8, -2642.0], 1.08),
        ([1261.2, -2648.2], 0.98),
        ([1252.4, -2640.8], 1.06),
        ([1244.6, -2647.2], 0.96),
    ];
    for (i, &(raw_p, sc)) in fern_raw.iter().enumerate() {
        if inside_existing_building_raw(raw_p[0], raw_p[1], 0.45)
            || inside_filbert_cottage_raw(raw_p[0], raw_p[1], 0.45)
            || on_stair_walkway_raw(raw_p[0], raw_p[1], 1.25)
        {
            continue;
        }
        let wp = plan(raw_p);
        let gy = ground(wp[0], wp[1]);
        let yaw = hash_u(i as i64 + 71, 3, 401) * TAU;
        out.push(HeroBotanicalPlacement {
            pos: [wp[0], gy - 0.08, wp[1]],
            yaw,
            scale: [sc, sc * (0.94 + 0.14 * hash_u(i as i64, 5, 409)), sc],
            kind: FilbertHeroKind::HighlandFern,
        });
    }

    // 2. Cycles-baked 3D terracotta potted orchids lined along the Napier Lane wooden boardwalk
    //    outer edge (replacing primitive terracotta lathes) & flanking Grace Marchant brick bench.
    if let Ok(std) = StairStandards::load() {
        let nap = trim_polyline_start(NAPIER_LANE_PTS, 1.15);
        let nap_w = std.alley_width_min * 0.92;
        let mut nap_y: Vec<f64> = Vec::with_capacity(nap.len());
        for &p in &nap {
            let (_, hi) = ground_band(ground, p, [1.0, 0.0], nap_w * 0.55);
            nap_y.push(hi + 0.42);
        }
        lift_nodes_for_convex_terrain(&nap, &mut nap_y, nap_w * 0.55, 0.36, ground);
        let mut pot_idx = 0usize;
        for i in 0..nap.len().saturating_sub(1) {
            let a = nap[i];
            let c = nap[i + 1];
            let seg_l = dist2(a, c);
            if seg_l < 0.8 {
                continue;
            }
            let n_sub = (seg_l / 4.0).ceil().max(1.0) as usize;
            let right = [-(c[1] - a[1]) / seg_l, (c[0] - a[0]) / seg_l];
            for k in (0..n_sub).step_by(2) {
                let t = (k as f64 + 0.45) / n_sub as f64;
                let p = lerp2(a, c, t);
                let py = nap_y[i] + (nap_y[i + 1] - nap_y[i]) * t;
                let px = p[0] + right[0] * (nap_w * 0.5 - 0.18);
                let pz = p[1] + right[1] * (nap_w * 0.5 - 0.18);
                let yaw = hash_u(pot_idx as i64 + 13, 1, 419) * TAU;
                let sc = 0.88 + 0.16 * hash_u(pot_idx as i64, 3, 421);
                out.push(HeroBotanicalPlacement {
                    pos: [px, py, pz],
                    yaw,
                    scale: [sc, sc, sc],
                    kind: FilbertHeroKind::TerracottaOrchid,
                });
                pot_idx += 1;
            }
        }
    }

    // Two terracotta potted orchids seated flush on the Grace Marchant Garden brick bench pad
    let bench_p = plan(BENCH_RAW);
    let bench_yaw = 1.42_f64;
    let (bc, bs) = (bench_yaw.cos(), bench_yaw.sin());
    let mut g_b_hi = ground(bench_p[0], bench_p[1]);
    for &lx in &[-1.15_f64, 0.0, 1.15] {
        for &lz in &[-1.55_f64, 0.0, 1.55] {
            g_b_hi = g_b_hi.max(ground(bench_p[0] + lx * bc - lz * bs, bench_p[1] + lx * bs + lz * bc));
        }
    }
    let y_bench = g_b_hi + 0.20;
    for &(lx, lz, yaw) in &[(-0.92_f64, -1.18_f64, 0.45_f64), (0.92, -1.18, 2.35)] {
        let px = bench_p[0] + lx * bc - lz * bs;
        let pz = bench_p[1] + lx * bs + lz * bc;
        out.push(HeroBotanicalPlacement {
            pos: [px, y_bench, pz],
            yaw,
            scale: [0.96, 0.96, 0.96],
            kind: FilbertHeroKind::TerracottaOrchid,
        });
    }

    out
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

    // 7. Grounded dark garden soil mulch beds beneath instanced botanical flora
    build_garden_soil_beds(&mut b, ground);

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
        "filbert-steps:utility-poles:planting",
        true,
        plain_material(0.90, 0.0, "facade-masonry"),
        b.utility_poles,
    );
    push(
        "filbert-steps:cottage-glass:glass",
        false,
        plain_material(0.16, 0.0, "facade-glass"),
        b.cottage_glass,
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

    static TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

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
        let _g = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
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
        let _g = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        set_enabled(true);
        let built = build(&synthetic_telegraph_hill);
        clear_override();

        assert!(built.triangles > 8_000, "expected rich Filbert Steps geometry, got {} tris", built.triangles);
        assert!(built.triangles < 250_000, "triangle budget guard tripped: {} tris", built.triangles);
        assert!(built.walk_faces.len() >= 20, "must emit walkable stair/landing faces for player and walkers");
        assert!(built.lights.len() >= 3, "must emit Telegraph Hill historic acorn streetlamps");

        // Every opaque structure must carry a shared 4K CC0 material suffix or glass exclusion,
        // and ZERO procedural foliage / tree-trunk / blossom meshes may exist in landmark geometry.
        for s in &built.structures {
            assert!(
                !s.name.contains("foliage")
                    && !s.name.contains("blossom")
                    && !s.name.contains("trunks")
                    && !s.name.ends_with(":park")
                    && !s.name.ends_with(":leaves"),
                "procedural foliage/tree mesh forbidden by Asset-First rule: {}",
                s.name
            );
            assert!(
                s.name.ends_with(":wood")
                    || s.name.ends_with(":concrete")
                    || s.name.ends_with(":brick")
                    || s.name.ends_with(":granite")
                    || s.name.ends_with(":steel")
                    || s.name.ends_with(":stone")
                    || s.name.ends_with(":planting")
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
        let _g = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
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
        let _g = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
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

    #[test]
    fn real_asset_botanical_placements_clear_stairs_cottages_and_respect_kill_switch() {
        let _g = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let paths = eo_data::DataPaths::discover().expect("discover repo DataPaths");
        let grid = eo_data::ElevationGrid::load(&paths).expect("load real sf-elevation.bin.gz DEM");
        let ground = |x: f64, z: f64| grid.sample(x, z).unwrap_or(0.0);

        // Kill switch off -> zero placements & O(1) tile_intersects false
        set_enabled(false);
        assert!(!tile_intersects(1200.0, -2700.0, 1420.0, -2620.0));
        assert!(tree_placements(&ground).is_empty());
        assert!(shrub_placements(&ground).is_empty());
        assert!(ground_plant_placements(&ground).is_empty());
        assert!(hero_botanical_placements(&ground).is_empty());

        // Enabled -> rich real-asset trees, shrubs, ground plants, and Cycles-baked GLB heroes
        set_enabled(true);
        assert!(tile_intersects(1280.0, -2688.0, 1408.0, -2560.0));
        assert!(!tile_intersects(0.0, 0.0, 128.0, 128.0));

        let trees = tree_placements(&ground);
        let shrubs = shrub_placements(&ground);
        let gp = ground_plant_placements(&ground);
        let heroes = hero_botanical_placements(&ground);
        clear_override();

        assert!(trees.len() >= 18, "expected >= 18 real hillside trees, got {}", trees.len());
        assert!(shrubs.len() >= 40, "expected >= 40 real hillside shrubs/flax, got {}", shrubs.len());
        assert!(gp.len() >= 80, "expected >= 80 real ground plants + climbing ivy, got {}", gp.len());
        assert!(gp.iter().any(|p| p.is_ivy && p.species_id == "ivy"), "must place real climbing ivy");
        let n_ferns = heroes.iter().filter(|h| h.kind == FilbertHeroKind::HighlandFern).count();
        let n_orchids = heroes.iter().filter(|h| h.kind == FilbertHeroKind::TerracottaOrchid).count();
        assert!(n_ferns >= 20, "expected >= 20 Cycles-baked highland fern clusters, got {n_ferns}");
        assert!(n_orchids >= 4, "expected >= 4 Cycles-baked terracotta orchids, got {n_orchids}");

        let s = eo_data::groundscale::scale().max(1e-6);
        for t in &trees {
            let (rx, rz) = (t.pos[0] / s, t.pos[2] / s);
            assert!(t.pos[1].is_finite() && t.height_m >= 4.0 && t.crown_r_m >= 1.5);
            assert!(!inside_existing_building_raw(rx, rz, 0.50), "tree at ({rx:.1}, {rz:.1}) inside building");
            assert!(!inside_filbert_cottage_raw(rx, rz, 0.50), "tree at ({rx:.1}, {rz:.1}) inside cottage");
            assert!(!on_stair_walkway_raw(rx, rz, 1.45), "tree at ({rx:.1}, {rz:.1}) intrudes on stairway");
        }
        for sh in &shrubs {
            let (rx, rz) = (sh.pos[0] / s, sh.pos[2] / s);
            assert!(sh.pos[1].is_finite());
            assert!(!inside_existing_building_raw(rx, rz, 0.50), "shrub inside building");
            assert!(!inside_filbert_cottage_raw(rx, rz, 0.50), "shrub inside cottage");
            assert!(!on_stair_walkway_raw(rx, rz, 1.30), "shrub intrudes on stairway");
        }
        for h in &heroes {
            assert!(h.pos.iter().all(|v| v.is_finite()));
            if h.kind == FilbertHeroKind::HighlandFern {
                let (rx, rz) = (h.pos[0] / s, h.pos[2] / s);
                assert!(!inside_existing_building_raw(rx, rz, 0.40), "fern inside building");
                assert!(!inside_filbert_cottage_raw(rx, rz, 0.40), "fern inside cottage");
                assert!(!on_stair_walkway_raw(rx, rz, 1.20), "fern intrudes on stairway");
            }
        }
    }

    #[test]
    fn cottages_carry_stair_facing_gable_windows_and_overhanging_eaves() {
        let _g = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let s = eo_data::groundscale::scale();
        set_enabled(true);
        let built = build(&|x, z| 22.0 + (1420.0 * s - x) * 0.24 + (z + 2665.0 * s) * 0.04);
        clear_override();

        let glass = built
            .structures
            .iter()
            .find(|st| st.name == "filbert-steps:cottage-glass:glass")
            .expect("filbert-steps:cottage-glass:glass");
        assert!(glass.material.draw.is_none(), "cottage glazing must stay opaque (draw=None) to avoid BLEND_GLASS_RT_HOOK sky washout");
        let shingle = built.structures.iter().find(|st| st.name == "filbert-steps:cottage-shingle:wood").expect("cottage-shingle");
        for (ci, ct) in COTTAGE_SPECS.iter().take(2).enumerate() {
            let c_pt = plan(ct.pos);
            let cx = c_pt[0];
            let cz = c_pt[1];
            let ux = ct.yaw.cos();
            let uz = ct.yaw.sin();
            let fx = -uz;
            let fz = ux;
            let (mut pos_x_gable_glass, mut neg_x_gable_glass, mut overhang_roof) = (0usize, 0usize, 0usize);
            let (mut gable_luma_sum, mut gable_luma_n) = (0.0_f64, 0usize);
            for (vi, p) in glass.mesh.positions.chunks_exact(3).enumerate() {
                let dx = p[0] as f64 - cx;
                let dz = p[2] as f64 - cz;
                let lx = dx * ux + dz * uz;
                let lz = dx * fx + dz * fz;
                if lz.abs() <= ct.half_d + 0.3 {
                    let is_pos = (lx - ct.half_w).abs() < 0.35;
                    let is_neg = (lx + ct.half_w).abs() < 0.35;
                    if is_pos {
                        pos_x_gable_glass += 1;
                    }
                    if is_neg {
                        neg_x_gable_glass += 1;
                    }
                    if (is_pos || is_neg) && vi * 3 + 2 < glass.mesh.colors.len() {
                        let c = &glass.mesh.colors[vi * 3..vi * 3 + 3];
                        gable_luma_sum += 0.2126 * c[0] as f64 + 0.7152 * c[1] as f64 + 0.0722 * c[2] as f64;
                        gable_luma_n += 1;
                    }
                }
            }
            for p in shingle.mesh.positions.chunks_exact(3) {
                let dx = p[0] as f64 - cx;
                let dz = p[2] as f64 - cz;
                let lx = dx * ux + dz * uz;
                let lz = dx * fx + dz * fz;
                if lx.abs() > ct.half_w + 0.20 && lx.abs() <= ct.half_w + 0.70 && lz.abs() <= ct.half_d + 0.70 {
                    overhang_roof += 1;
                }
            }
            assert!(pos_x_gable_glass >= 4, "cottage #{ci} missing +x stair-facing gable window glass");
            assert!(neg_x_gable_glass >= 4, "cottage #{ci} missing -x stair-facing gable window glass");
            assert!(overhang_roof >= 4, "cottage #{ci} missing overhanging roof eaves past gable walls");
            let avg_gable_luma = gable_luma_sum / gable_luma_n.max(1) as f64;
            assert!(avg_gable_luma < 0.03, "cottage #{ci} glass tint must stay deeply dark, got linear luma {avg_gable_luma:.4}");
        }
    }
}
