//! Russian Hill steep-grade San Francisco streetscape and hillside architectural detail.
//!
//! Grounds the iconic Russian Hill corridor (bounded by Hyde St, Leavenworth St,
//! Jones St, Taylor St, Chestnut St, Lombard St, Greenwich St, Filbert St, Union St,
//! Green St, and Vallejo St) in real-world San Francisco street geometry, USGS 1 m
//! elevation / drawn street surfaces, California street standards (`CaStandards`),
//! and shared 4K CC0 PBR materials (`eo_render::cc0`).
//!
//! Real-world elements built (all strictly grounded into steep 10–31.5% slopes with
//! deep foundation/retaining skirts so zero foundations, stairs, curbs, or props float):
//! 1. **Steep-hill grooved concrete sidewalks, historic granite curbs & red curb paint**:
//!    3-ft (`sidewalk-scoring-grid-sf`) traction scoring & expansion joints on grades
//!    >= `sidewalk-steep-rough-finish-sf` (10%), dressed granite curb caps on Hyde St
//!    and crest corridors (`curb-height-sf-standard`), and SF red no-parking curb paint
//!    (`no-parking-fire-hydrant`, `curb-colors`) at hydrants and corners.
//! 2. **Stepped concrete sidewalk stair flights & galvanized 2-rail pipe handrails**:
//!    Built on ultra-steep blocks (Filbert, Jones, Greenwich, Green, Vallejo, Taylor)
//!    with `CaStandards` risers/treads (`dwelling-stair-guard-crc`), level landings,
//!    solid embedded concrete cheek skirts, walkable `promenade_surfaces`, and 2-rail
//!    galvanized tubular steel handrails (`handrailHeightMin..Max`).
//! 3. **Vallejo Street classical balustrade retaining wall & Lombard St 1000-block edges**:
//!    Stepped rusticated concrete/stucco retaining walls with classical turned balusters
//!    (`guard-height-cbc-1015`), bronze carriage pedestal lanterns (with warm dusk/night
//!    practicals), cascading ivy & magenta bougainvillea; plus Lombard St brick/concrete
//!    retaining curbs, black wrought-iron garden edging, boxwood hedges, hydrangeas, and
//!    flanking stepped stairs.
//! 4. **Stepped Victorian/Edwardian bay-window ground-floor stoops, retaining walls,
//!    leveled hillside garage driveway aprons & residential entry gates/planters/fire escapes**:
//!    Stepped masonry/brick plinth skirts closing steep-lot downhill gaps, pedimented
//!    or pier-flanked entry stairs with wrought-iron gates & terracotta planters, leveled
//!    driveway curb cuts (`driveway-width-sf-bsp`, `driveway-apron-sf`) with trench drains
//!    and flush checkered steel transition plates, and black wrought-iron fire escapes.
//! 5. **Powell-Hyde cable car trackway & SFMTA Cable Car Stops along Hyde Street**:
//!    Surveyed OSM rail polylines (`sf-city.json.gz`, ways `144346227` / `197979148`)
//!    drawn at SFMTA 3 ft 6 in (`1.067 m`) narrow gauge with center `19 mm` cable slot,
//!    weathered trackbed collar, and maroon/white SFMTA Cable Car Stop signs.
//! 6. **Hyde Street corner cafe awnings, storefront knee walls & leveled sidewalk parklets**:
//!    Anchored to surveyed commercial restaurants/cafes along Hyde St (Union Larder,
//!    Hyde & Union / Swensen's corner, Hyde & Green, Hyde & Vallejo).
//! 7. **Russian Hill neighborhood streetscape props & hillside trees**:
//!    SF white-body / green- & blue-cap fire hydrants, weathered timber utility poles with
//!    3 vertical yellow reflector strips, crossarms, insulators, transformers & overhead
//!    wire spans, `"PARK AT 90 DEGREES"` / Permit / Lombard `"5 MPH"` signs, Recology
//!    blue/green/charcoal wheeled bins, and leveled rectangular concrete street-tree
//!    cutouts (`street-tree-basin-sf`) with dark glossy magnolias & mottled sycamores.
//!
//! Kill switches:
//! - `--no-russian-hill-detail`: disables all geometry, lights, and walkable surfaces,
//!   restoring exact previous output (`0.0 ms` cost).
//! - `--no-russian-hill-detail-cache`: bypasses the on-disk startup cache and rebuilds
//!   from live inputs.

use crate::data::Material;
use crate::geometry::{Frozen, MeshArrays, Rgb, V3, srgb_hex};
use crate::set::{Draw, Landmark, Role, Structure, plain_material};
use crate::LandmarkLight;
use anyhow::{Context, Result};
use eo_data::CaStandards;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::f64::consts::{PI, TAU};
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicI8, Ordering};
use std::time::Instant;

/// Kill switch restoring exact previous output (`0` meshes, `0` lights, `0` walk faces).
pub const SWITCH: &str = "--no-russian-hill-detail";
/// Cache-bypass switch forcing a cold rebuild of the Russian Hill detail cache.
pub const CACHE_SWITCH: &str = "--no-russian-hill-detail-cache";

/// Subdirectory under the native cache folder (`<cache>/russian-hill-detail/`).
pub const CACHE_DIR: &str = "russian-hill-detail";
const CACHE_MAGIC: &[u8; 8] = b"EORHDT01";
const CACHE_FORMAT: u32 = 5;
const SOURCE_BYTES: &[u8] = include_bytes!("russian_hill_detail.rs");

/// Burial depth (m) matching `eo_props::switchback_plants::ROOT_BURIAL_M` so GPU-sheared
/// instanced foliage roots seamlessly into steep Russian Hill slopes.
const PLANT_ROOT_BURIAL_M: f64 = 0.10;

/// Botanical archetype slot offsets matching `eo_render::props_lib2::switchback_plants` (`0..8`).
pub const PLANT_HEDGE_BOXWOOD_SEG: u8 = 0;
pub const PLANT_HEDGE_BOXWOOD_CORNER: u8 = 1;
pub const PLANT_HYDRANGEA_ROSE: u8 = 2;
pub const PLANT_HYDRANGEA_LAVENDER: u8 = 3;
pub const PLANT_HYDRANGEA_CREAM: u8 = 4;
pub const PLANT_HYDRANGEA_MAUVE: u8 = 5;
pub const PLANT_HILLSIDE_EVERGREEN: u8 = 6;
pub const PLANT_HILLSIDE_PERENNIAL: u8 = 7;

/// Core Russian Hill corridor bounding box in 1:1 surveyed metres (`x` east, `z` south).
const RH_MIN_X: f64 = -75.0;
const RH_MAX_X: f64 = 530.0;
const RH_MIN_Z: f64 = -2850.0;
const RH_MAX_Z: f64 = -2050.0;

/// Burial depth (m) below `min(surface_at, ground_at)` for walls, retaining skirts,
/// stair cheeks, and stepped building plinths so zero floating gaps appear on 31.5% grades.
pub const WALL_EMBED_M: f64 = 0.65;
/// Burial depth (m) for curbs, tree cutouts, hydrants, sign posts, and utility poles.
pub const PROP_EMBED_M: f64 = 0.38;

/// SFMTA Historic Cable Car track gauge (3 ft 6 in = 1067 mm; SFMTA specifications).
pub const CABLE_CAR_GAUGE_M: f64 = 1.067;
/// Cable car running rail head width (56 mm, EN 14811 girder groove rail) and center slot width (19 mm).
const CABLE_HEAD_M: f64 = 0.056;
const CABLE_SLOT_M: f64 = 0.019;
const CABLE_SLOT_LIP_M: f64 = 0.048;

/// Surveyed OSM way IDs for the Powell-Hyde cable car tracks along Hyde St (`sf-city.json.gz`).
const HYDE_CABLE_CAR_WAYS: [u64; 2] = [144_346_227, 197_979_148];

/// Surveyed OSM road way ID for the crooked 1000-block of Lombard Street (`sf-city.json.gz`).
const LOMBARD_CROOKED_WAY_ID: u64 = 402_111_597;

/// Surveyed Vallejo Street classical balustrade crest span (`Jones St` to `Taylor St`, 1:1 m).
const VALLEJO_CREST_A: [f64; 2] = [364.0, -2186.8];
const VALLEJO_CREST_B: [f64; 2] = [494.0, -2204.8];

/// Surveyed Lombard Street 1000-block crooked section (`Hyde St` to `Leavenworth St`, 1:1 m).
const LOMBARD_CROOKED_A: [f64; 2] = [-20.3, -2653.2];
const LOMBARD_CROOKED_B: [f64; 2] = [124.3, -2677.9];

/// Hyde Street commercial village latitude bounds in 1:1 surveyed metres (Union -> Vallejo).
const HYDE_CAFE_MIN_Z: f64 = -2395.0;
const HYDE_CAFE_MAX_Z: f64 = -2140.0;

/// Process-wide override: -1 = read CLI (`--no-russian-hill-detail`), 0 = off, 1 = on.
static ENABLED_OVERRIDE: AtomicI8 = AtomicI8::new(-1);
/// Process-wide cache override: -1 = read CLI (`--no-russian-hill-detail-cache`), 0 = off, 1 = on.
static CACHE_OVERRIDE: AtomicI8 = AtomicI8::new(-1);

pub fn set_enabled(on: bool) {
    ENABLED_OVERRIDE.store(if on { 1 } else { 0 }, Ordering::Relaxed);
}

pub fn clear_override() {
    ENABLED_OVERRIDE.store(-1, Ordering::Relaxed);
}

pub fn set_cache_enabled(on: bool) {
    CACHE_OVERRIDE.store(if on { 1 } else { 0 }, Ordering::Relaxed);
}

pub fn clear_cache_override() {
    CACHE_OVERRIDE.store(-1, Ordering::Relaxed);
}

pub fn enabled_in_args(args: &[String]) -> bool {
    !args.iter().any(|a| a == SWITCH)
}

pub fn cache_enabled_in_args(args: &[String]) -> bool {
    !args.iter().any(|a| a == CACHE_SWITCH || a == "--no-cache")
}

/// Whether Russian Hill detail is enabled (`--no-russian-hill-detail` turns it off).
pub fn enabled() -> bool {
    match ENABLED_OVERRIDE.load(Ordering::Relaxed) {
        0 => false,
        1 => true,
        _ => {
            static CLI: OnceLock<bool> = OnceLock::new();
            *CLI.get_or_init(|| enabled_in_args(&std::env::args().collect::<Vec<_>>()))
        }
    }
}

/// Whether the on-disk startup cache is active (`--no-russian-hill-detail-cache` disables it).
pub fn cache_enabled() -> bool {
    match CACHE_OVERRIDE.load(Ordering::Relaxed) {
        0 => false,
        1 => true,
        _ => {
            static CLI: OnceLock<bool> = OnceLock::new();
            *CLI.get_or_init(|| cache_enabled_in_args(&std::env::args().collect::<Vec<_>>()))
        }
    }
}

/// One planned street ribbon inside Russian Hill passed from `eo-app` (`StreetWorld::plan`),
/// carrying the exact drawn carriageway half-width and sidewalk widths so every element aligns
/// to the millimeter with the rendered curb and footway.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct StreetSpan {
    pub street_name: String,
    pub highway: String,
    /// Polyline vertices in runtime scaled world metres (`[x, z]`).
    pub points: Vec<[f64; 2]>,
    /// Drawn carriageway half-width (`Entry::half`), metres.
    pub half_width: f64,
    /// Drawn footway widths `[left (+n), right (-n)]` (`Entry::walks`), metres.
    pub walks: [f64; 2],
    /// Start station clear of the start intersection (`Entry::s0()`).
    pub s0: f64,
    /// End station clear of the end intersection (`Entry::s1()`).
    pub s1: f64,
    /// Station intervals `[lo, hi]` along each side `[left (+n), right (-n)]` where kerb ramps
    /// or `walk_yield_spans` forbid curb caps, driveways, poles, signs, parklets, and tree basins.
    #[serde(default)]
    pub blocked_curb: [Vec<[f64; 2]>; 2],
}

/// Verified California and San Francisco street standards read exclusively from
/// `eo_data::CaStandards` (zero literal street dimensions in code).
#[derive(Clone, Copy, Debug)]
pub struct RussianHillStandards {
    pub curb_height_m: f64,
    pub scoring_grid_m: f64,
    pub transverse_joint_m: f64,
    pub curb_joint_m: f64,
    pub steep_rough_grade: f64,
    pub stepped_grade: f64,
    pub riser_max_m: f64,
    pub tread_min_m: f64,
    pub stair_width_min_m: f64,
    pub handrail_h_min_m: f64,
    pub handrail_h_max_m: f64,
    pub guard_h_min_m: f64,
    pub frontage_zone_m: f64,
    pub frontage_commercial_m: f64,
    pub throughway_default_m: f64,
    pub throughway_ada_min_m: f64,
    pub edge_vertical_offset_m: f64,
    pub driveway_cut_m: f64,
    pub driveway_wing_m: f64,
    pub driveway_total_m: f64,
    pub driveway_lip_m: f64,
    pub driveway_apron_depth_m: f64,
    pub driveway_flare_m: f64,
    pub no_parking_hydrant_m: f64,
    pub retaining_encroach_max_m: f64,
    pub fence_max_m: f64,
    pub planter_box_min_m: f64,
    pub sign_mount_min_m: f64,
    pub sign_secondary_min_m: f64,
}

impl RussianHillStandards {
    pub fn load(ca: &CaStandards) -> Result<Self> {
        Ok(Self {
            curb_height_m: ca.metric("curb-height-sf-standard")?,
            scoring_grid_m: ca.metric("sidewalk-scoring-grid-sf")?,
            transverse_joint_m: ca.metric_key("sidewalk-transverse-joint-sf", "spacingApprox")?,
            curb_joint_m: ca.metric_key("curb-construction-joint-sf", "spacing")?,
            steep_rough_grade: ca.metric("sidewalk-steep-rough-finish-sf")?,
            stepped_grade: ca.metric("sidewalk-stepped-steep-street-sf")?,
            riser_max_m: ca.metric_key("dwelling-stair-guard-crc", "riserMax")?,
            tread_min_m: ca.metric_key("dwelling-stair-guard-crc", "treadMin")?,
            stair_width_min_m: ca.metric_key("dwelling-stair-guard-crc", "widthMin")?,
            handrail_h_min_m: ca.metric_key("dwelling-stair-guard-crc", "handrailHeightMin")?,
            handrail_h_max_m: ca.metric_key("dwelling-stair-guard-crc", "handrailHeightMax")?,
            guard_h_min_m: ca.metric_key("guard-height-cbc-1015", "min")?,
            frontage_zone_m: ca.metric_key("sidewalk-frontage-zone-sf", "allStreets")?,
            frontage_commercial_m: ca.metric_key("sidewalk-frontage-zone-sf", "commercialMin")?,
            throughway_default_m: ca.metric_key("sidewalk-throughway-zone-sf", "default")?,
            throughway_ada_min_m: ca.metric_key("sidewalk-throughway-zone-sf", "alleyOrAdaMin")?,
            edge_vertical_offset_m: ca.metric_key("sidewalk-edge-zone-sf", "verticalElementOffsetFromCurb")?,
            driveway_cut_m: ca.metric_key("driveway-width-sf-bsp", "residentialCutMax")?,
            driveway_wing_m: ca.metric_key("driveway-width-sf-bsp", "wingEach")?,
            driveway_total_m: ca.metric_key("driveway-width-sf-bsp", "residentialTotalMax")?,
            driveway_lip_m: ca.metric_key("driveway-apron-sf", "lip")?,
            driveway_apron_depth_m: ca.metric_key("driveway-apron-sf", "apronDepthApprox")?,
            driveway_flare_m: ca.metric_key("driveway-apron-sf", "flareEachSide")?,
            no_parking_hydrant_m: ca.metric("no-parking-fire-hydrant")?,
            retaining_encroach_max_m: ca.metric_key("minor-sidewalk-encroachment-heights-sf", "retainingWallOrFenceUnder")?,
            fence_max_m: ca.metric_key("minor-sidewalk-encroachment-heights-sf", "fenceTypicalMax")?,
            planter_box_min_m: ca.metric_key("minor-sidewalk-encroachment-heights-sf", "planterBoxMin")?,
            sign_mount_min_m: ca.metric_key("sign-mounting-height-urban", "min")?,
            sign_secondary_min_m: ca.metric_key("sign-mounting-height-urban", "secondarySignMin")?,
        })
    }
}

/// Summary report emitted at startup for diagnostics and tests.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct Report {
    pub from_cache: bool,
    pub build_ms: f64,
    pub triangles: usize,
    pub wire_triangles: usize,
    pub lights: usize,
    pub walk_faces: usize,
    pub stair_flights: usize,
    pub stoops: usize,
    pub driveways: usize,
    pub hydrants: usize,
    pub utility_poles: usize,
    pub trees: usize,
    pub plants: usize,
    pub cafes: usize,
    pub cable_car_stops: usize,
    pub cable_car_metres: f64,
}

/// One GPU-instanced botanical placement rendered through Earth Online's existing
/// `eo_render::props_lib2::switchback_plants` pipeline (sculpted 3D boxwood leaf rosettes,
/// 4-color V-folded hydrangea umbels, hillside evergreens/perennials, `P_BLADE_PBR` petal
/// translucency, GPU slope shear `pr_veg_grad`, and cascade shadows — zero hand-coded blobs).
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct CorridorPlant {
    /// Slot offset in `SWITCHBACK_PLANT_BASE + kind` (`0..8`).
    pub kind: u8,
    /// Root world position `[x, y_rooted, z]`.
    pub pos: [f64; 3],
    /// Rotation around `+Y`: local `+Z` faces `(sin yaw, cos yaw)`.
    pub yaw: f32,
    /// Instance scale `[width_x, height_y, length_z]`.
    pub scale: [f32; 3],
    /// Subtle naturalistic foliage tint multiplier around `[1.0, 1.0, 1.0]`.
    pub tint: [f32; 3],
    /// Exact local surface gradient `[dy/dx, dy/dz]` for GPU slope shear (`pr_veg_grad`).
    pub grad: [f32; 2],
    /// Deterministic per-instance seed (`0..=255`).
    pub seed: u32,
    /// True for trimmed boxwood border hedge segments, false for flowering hydrangeas / shrubs.
    pub is_hedge: bool,
}

/// Built Russian Hill corridor meshes, practical lights, walkable surfaces, and GPU-instanced plants.
#[derive(Clone, Debug, Default)]
pub struct BuiltRussianHill {
    pub landmarks: Vec<Landmark>,
    pub structures: Vec<Structure>,
    pub lights: Vec<LandmarkLight>,
    pub walk_faces: Vec<[[f32; 3]; 3]>,
    pub plants: Vec<CorridorPlant>,
    pub report: Report,
}

/// Whether scaled world coordinate `(x, z)` lies inside the Russian Hill corridor bounding box.
pub fn in_russian_hill(x: f64, z: f64) -> bool {
    let s = eo_data::groundscale::scale();
    x >= RH_MIN_X * s && x <= RH_MAX_X * s && z >= RH_MIN_Z * s && z <= RH_MAX_Z * s
}

/// Whether street `name` is one of the primary Russian Hill hillside corridor streets.
pub fn is_russian_hill_street(name: &str) -> bool {
    matches!(
        name,
        "Hyde Street"
            | "Lombard Street"
            | "Filbert Street"
            | "Greenwich Street"
            | "Union Street"
            | "Green Street"
            | "Vallejo Street"
            | "Jones Street"
            | "Leavenworth Street"
            | "Taylor Street"
            | "Chestnut Street"
            | "Macondray Lane"
    )
}

// ---------------------------------------------------------------------------
// Deterministic hashing & geometry helpers
// ---------------------------------------------------------------------------

#[inline]
fn hash_u64(mut x: u64) -> u64 {
    x ^= x >> 30;
    x = x.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x ^= x >> 27;
    x = x.wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

#[inline]
fn hash_xz(x: f64, z: f64, salt: u64) -> u64 {
    let ix = (x * 10.0).round() as i64 as u64;
    let iz = (z * 10.0).round() as i64 as u64;
    hash_u64(ix.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ iz.rotate_left(23) ^ salt)
}

#[inline]
fn unit_hash(h: u64, shift: u32) -> f64 {
    (((h >> shift) & 0xffff) as f64) / 65535.0
}

#[inline]
fn shade_rgb(c: Rgb, k: f64) -> Rgb {
    [c[0] * k, c[1] * k, c[2] * k]
}

fn push_walk_quad(walk: &mut Vec<[[f32; 3]; 3]>, a: V3, b: V3, c: V3, d: V3) {
    let p = |v: V3| [v[0] as f32, v[1] as f32, v[2] as f32];
    walk.push([p(a), p(b), p(c)]);
    walk.push([p(a), p(c), p(d)]);
}

/// Push a solid vertical prism / sloped curb / wall segment between `(p0_in, p0_out)` and
/// `(p1_in, p1_out)` with exact top & bottom heights per corner, guaranteed CCW outward normals.
#[allow(clippy::too_many_arguments)]
fn push_sloped_block(
    m: &mut MeshArrays,
    p0_in: [f64; 2],
    p0_out: [f64; 2],
    p1_in: [f64; 2],
    p1_out: [f64; 2],
    y0_bot: f64,
    y1_bot: f64,
    y0_top_in: f64,
    y0_top_out: f64,
    y1_top_in: f64,
    y1_top_out: f64,
    col_top: Rgb,
    col_side: Rgb,
    emit_walk: Option<&mut Vec<[[f32; 3]; 3]>>,
) {
    // Orient ring so (p0_in -> p1_in -> p1_out -> p0_out) has outward upward top normal (+Y).
    let cross_y = (p1_in[0] - p0_in[0]) * (p0_out[1] - p0_in[1]) - (p1_in[1] - p0_in[1]) * (p0_out[0] - p0_in[0]);
    let (a, b, c, d, yt_a, yt_b, yt_c, yt_d, yb_a, yb_b, yb_c, yb_d) = if cross_y < 0.0 {
        (p0_in, p1_in, p1_out, p0_out, y0_top_in, y1_top_in, y1_top_out, y0_top_out, y0_bot, y1_bot, y1_bot, y0_bot)
    } else {
        (p0_out, p1_out, p1_in, p0_in, y0_top_out, y1_top_out, y1_top_in, y0_top_in, y0_bot, y1_bot, y1_bot, y0_bot)
    };
    let top = [[a[0], yt_a, a[1]], [b[0], yt_b, b[1]], [c[0], yt_c, c[1]], [d[0], yt_d, d[1]]];
    let bot = [[a[0], yb_a, a[1]], [b[0], yb_b, b[1]], [c[0], yb_c, c[1]], [d[0], yb_d, d[1]]];

    // Top face (+Y normal)
    m.quad(top[0], top[3], top[2], top[1], col_top);
    if let Some(wf) = emit_walk {
        push_walk_quad(wf, top[0], top[3], top[2], top[1]);
    }
    // Four vertical side faces (CCW from outside)
    for i in 0..4 {
        let j = (i + 1) % 4;
        m.quad(bot[i], bot[j], top[j], top[i], col_side);
    }
}

/// Push a flat oriented ground-hugging strip quad with outward +Y normal (e.g., cable-car rail or stripe).
fn push_flat_strip(
    m: &mut MeshArrays,
    p0_l: V3,
    p0_r: V3,
    p1_l: V3,
    p1_r: V3,
    color: Rgb,
) {
    let cross_y = (p1_l[0] - p0_l[0]) * (p0_r[2] - p0_l[2]) - (p1_l[2] - p0_l[2]) * (p0_r[0] - p0_l[0]);
    if cross_y < 0.0 {
        m.quad(p0_l, p0_r, p1_r, p1_l, color);
    } else {
        m.quad(p0_r, p0_l, p1_l, p1_r, color);
    }
}

/// Push an oriented box centered at `(cx, cz)` with basis `(tx, tz)` along length `len` and
/// `(nx, nz)` along width `wid`, from `y0` to `y1`.
#[allow(clippy::too_many_arguments)]
fn push_oriented_box(
    m: &mut MeshArrays,
    cx: f64,
    cz: f64,
    tx: f64,
    tz: f64,
    nx: f64,
    nz: f64,
    half_len: f64,
    half_wid: f64,
    y0: f64,
    y1: f64,
    col_top: Rgb,
    col_side: Rgb,
    emit_walk: Option<&mut Vec<[[f32; 3]; 3]>>,
) {
    let p0_in = [cx - tx * half_len - nx * half_wid, cz - tz * half_len - nz * half_wid];
    let p0_out = [cx - tx * half_len + nx * half_wid, cz - tz * half_len + nz * half_wid];
    let p1_in = [cx + tx * half_len - nx * half_wid, cz + tz * half_len - nz * half_wid];
    let p1_out = [cx + tx * half_len + nx * half_wid, cz + tz * half_len + nz * half_wid];
    push_sloped_block(m, p0_in, p0_out, p1_in, p1_out, y0, y0, y1, y1, y1, y1, col_top, col_side, emit_walk);
}

/// Sample polyline `(points, cum)` at arc-length `s`: returns `(pos, unit_tangent, unit_left_normal)`.
fn sample_poly(pts: &[[f64; 2]], cum: &[f64], s: f64) -> ([f64; 2], [f64; 2], [f64; 2]) {
    let total = *cum.last().unwrap_or(&0.0);
    let s = s.clamp(0.0, total);
    let mut idx = 0usize;
    while idx + 2 < pts.len() && cum[idx + 1] < s {
        idx += 1;
    }
    let a = pts[idx];
    let b = pts[(idx + 1).min(pts.len() - 1)];
    let seg_len = (cum[idx + 1] - cum[idx]).max(1e-9);
    let t = ((s - cum[idx]) / seg_len).clamp(0.0, 1.0);
    let p = [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t];
    let dx = b[0] - a[0];
    let dz = b[1] - a[1];
    let l = dx.hypot(dz).max(1e-9);
    let tang = [dx / l, dz / l];
    let norm = [-tang[1], tang[0]];
    (p, tang, norm)
}

fn cum_lengths(pts: &[[f64; 2]]) -> Vec<f64> {
    let mut cum = Vec::with_capacity(pts.len());
    let mut acc = 0.0;
    cum.push(0.0);
    for w in pts.windows(2) {
        acc += (w[1][0] - w[0][0]).hypot(w[1][1] - w[0][1]);
        cum.push(acc);
    }
    cum
}

fn point_to_segment_dist(p: [f64; 2], a: [f64; 2], b: [f64; 2]) -> f64 {
    let dx = b[0] - a[0];
    let dz = b[1] - a[1];
    let len2 = dx * dx + dz * dz;
    if len2 <= 1e-12 {
        return (p[0] - a[0]).hypot(p[1] - a[1]);
    }
    let t = (((p[0] - a[0]) * dx + (p[1] - a[1]) * dz) / len2).clamp(0.0, 1.0);
    let qx = a[0] + dx * t;
    let qz = a[1] + dz * t;
    (p[0] - qx).hypot(p[1] - qz)
}

fn dist_to_polyline(p: [f64; 2], pts: &[[f64; 2]]) -> f64 {
    pts.windows(2)
        .map(|w| point_to_segment_dist(p, w[0], w[1]))
        .fold(f64::INFINITY, f64::min)
}

#[inline]
fn intervals_overlap(list: &[[f64; 2]], a: f64, b: f64) -> bool {
    let (lo, hi) = if a <= b { (a, b) } else { (b, a) };
    list.iter().any(|&[x0, x1]| lo < x1 && hi > x0)
}

/// Per-side station-interval reservation tracker guaranteeing zero sidewalk/curb overlap
/// between kerb ramps, hydrants, Hyde cafes/parklets, ultra-steep stair flights, driveways,
/// stoops, retaining walls, utility poles, signs, granite curb caps, grooves, and street trees.
#[derive(Default, Clone, Debug)]
struct SideIntervals {
    /// Kerb ramps & `walk_yield_spans` from `eo-street` (no curb caps, driveways, or curb props).
    ramps: Vec<[f64; 2]>,
    /// Reserved curb/furnishing-zone spans `[lo, hi]`.
    curb: Vec<[f64; 2]>,
    /// Reserved building-frontage spans `[lo, hi]`.
    frontage: Vec<[f64; 2]>,
    /// Placed driveway curb-cut spans `[lo, hi]` (granite curb caps and grooves skip these).
    driveways: Vec<[f64; 2]>,
    /// Placed ultra-steep stair flight + landing spans `[lo, hi]` (grooves and lot frontage skip these).
    stairs: Vec<[f64; 2]>,
    /// Audit lists (populated in all builds at negligible cost for strict invariant checks in tests).
    curb_caps: Vec<[f64; 2]>,
    frontage_lots: Vec<[f64; 2]>,
    cafes: Vec<[f64; 2]>,
    parklets: Vec<[f64; 2]>,
    hydrants_s: Vec<f64>,
    poles_s: Vec<f64>,
    signs_s: Vec<f64>,
}

impl SideIntervals {
    fn from_blocked(blocked: &[[f64; 2]]) -> Self {
        let mut s = Self::default();
        for &[a, b] in blocked {
            let (lo, hi) = if a <= b { (a, b) } else { (b, a) };
            s.ramps.push([lo, hi]);
            s.curb.push([lo - 0.45, hi + 0.45]);
        }
        s
    }

    fn curb_free(&self, a: f64, b: f64) -> bool {
        !intervals_overlap(&self.curb, a, b) && !intervals_overlap(&self.ramps, a, b)
    }

    fn frontage_free(&self, a: f64, b: f64) -> bool {
        !intervals_overlap(&self.frontage, a, b)
    }

    fn reserve_curb(&mut self, a: f64, b: f64) {
        let (lo, hi) = if a <= b { (a, b) } else { (b, a) };
        self.curb.push([lo, hi]);
    }

    fn reserve_frontage(&mut self, a: f64, b: f64) {
        let (lo, hi) = if a <= b { (a, b) } else { (b, a) };
        self.frontage.push([lo, hi]);
    }
}

// ---------------------------------------------------------------------------
// Material bucket collection (every key maps cleanly to 4K CC0 in eo-render)
// ---------------------------------------------------------------------------

struct Buckets {
    /// Smooth architectural concrete (`:precast` -> 4K `concrete_wall_008` MODE_DETAIL).
    precast: MeshArrays,
    /// Weathered / board-formed concrete (`:concrete` -> 4K `wood_textured_concrete` MODE_DETAIL).
    concrete: MeshArrays,
    /// Dressed granite curbs & base blocks (`:granite` -> 4K `granite_wall` MODE_DETAIL).
    granite: MeshArrays,
    /// Carved cast-stone balustrades & copings (`:stone` -> 4K `white_sandstone_blocks_02` MODE_DETAIL).
    stone: MeshArrays,
    /// Historic SF running-bond brick walls, stoops & plinths (`:brick` -> 4K `red_bricks_04` MODE_DETAIL).
    brick: MeshArrays,
    /// Painted stucco panels, piers, charcoal cafe awnings (`:stucco` -> 4K `white_stucco` MODE_PAINTED).
    stucco: MeshArrays,
    /// Weathered wood utility poles, cedar gates, parklets & tree trunks (`:wood` -> 4K `WoodSiding009` MODE_DETAIL).
    wood: MeshArrays,
    /// Painted & galvanized steel hardware: rails, hydrants, bins, signs, plates (`:steel` -> 4K `blue_metal_plate` MODE_PAINTED).
    steel: MeshArrays,
    /// Burnished bare steel cable-car rails & bronze lantern fixtures (`:metal` -> 4K `blue_metal_plate` MODE_PAINTED).
    metal: MeshArrays,
    /// Dark mulched soil inside retaining planters (`:planting` -> 4K `park_dirt` MODE_DETAIL).
    planting: MeshArrays,
    /// Cable-car trackbed asphalt collar & dark grip slot (`:asphalt` -> 4K `clean_asphalt` MODE_DETAIL).
    asphalt: MeshArrays,
    /// Coverage-faded wire elements (pipe rails, wrought-iron pickets, fire escapes, overhead wires).
    wires: MeshArrays,
    /// Walkable horizontal stair treads, stepped landings, and stoop tops.
    walk_faces: Vec<[[f32; 3]; 3]>,
    /// Warm dusk/night practical lights (Vallejo balustrade carriage lanterns & Hyde cafe glow).
    lights: Vec<LandmarkLight>,
    /// GPU-instanced botanicals routed through `eo_render::props_lib2::switchback_plants`.
    plants: Vec<CorridorPlant>,
}

impl Buckets {
    fn new() -> Self {
        Self {
            precast: MeshArrays::new("russian-hill:precast"),
            concrete: MeshArrays::new("russian-hill:concrete"),
            granite: MeshArrays::new("russian-hill:granite"),
            stone: MeshArrays::new("russian-hill:stone"),
            brick: MeshArrays::new("russian-hill:brick"),
            stucco: MeshArrays::new("russian-hill:stucco"),
            wood: MeshArrays::new("russian-hill:wood"),
            steel: MeshArrays::new("russian-hill:steel"),
            metal: MeshArrays::new("russian-hill:metal"),
            planting: MeshArrays::new("russian-hill:planting"),
            asphalt: MeshArrays::new("russian-hill:asphalt"),
            wires: MeshArrays::wire("russian-hill:wires", 0.018),
            walk_faces: Vec::new(),
            lights: Vec::new(),
            plants: Vec::new(),
        }
    }

    fn finish(self, mut report: Report) -> BuiltRussianHill {
        let mut draws = Vec::new();
        let mut mn = [f32::MAX; 3];
        let mut mx = [f32::MIN; 3];
        let mut total_tris = 0usize;

        let mut push_draw = |key: &str, mat: Material, mesh: MeshArrays| {
            let f = mesh.freeze();
            if f.is_empty() {
                return;
            }
            for p in f.positions.chunks_exact(3) {
                for k in 0..3 {
                    mn[k] = mn[k].min(p[k]);
                    mx[k] = mx[k].max(p[k]);
                }
            }
            total_tris += f.triangles();
            draws.push(Draw { key: key.into(), role: Role::Near, material: mat, mesh: f });
        };

        push_draw("precast", Material { surface: Some("precast".into()), ..plain_material(0.86, 0.0, "sidewalk") }, self.precast);
        push_draw("concrete", Material { surface: Some("concrete".into()), ..plain_material(0.90, 0.0, "facade-masonry") }, self.concrete);
        push_draw("granite", plain_material(0.82, 0.0, "facade-masonry"), self.granite);
        push_draw("stone", plain_material(0.84, 0.0, "facade-masonry"), self.stone);
        push_draw("brick", plain_material(0.86, 0.0, "facade-masonry"), self.brick);
        push_draw("stucco", plain_material(0.88, 0.0, "facade-painted"), self.stucco);
        push_draw("wood", plain_material(0.86, 0.0, "facade-painted"), self.wood);
        push_draw("steel", Material { surface: Some("painted-steel".into()), ..plain_material(0.46, 0.25, "painted-metal") }, self.steel);
        push_draw("metal", plain_material(0.28, 0.85, "facade-metal"), self.metal);
        push_draw("planting", plain_material(0.96, 0.0, "sidewalk"), self.planting);
        push_draw("asphalt", plain_material(0.90, 0.0, "asphalt"), self.asphalt);

        let wire_frozen = self.wires.freeze();
        let wire_tris = wire_frozen.triangles();
        if !wire_frozen.is_empty() {
            for p in wire_frozen.positions.chunks_exact(3) {
                for k in 0..3 {
                    mn[k] = mn[k].min(p[k]);
                    mx[k] = mx[k].max(p[k]);
                }
            }
            draws.push(Draw {
                key: "wires:steel".into(),
                role: Role::Near,
                material: Material { wire: true, surface: Some("painted-steel".into()), ..plain_material(0.45, 0.35, "painted-metal") },
                mesh: wire_frozen,
            });
        }

        let structures = Vec::new();

        let landmarks = if draws.is_empty() {
            Vec::new()
        } else {
            let anchor = [((mn[0] + mx[0]) * 0.5) as f64, ((mn[2] + mx[2]) * 0.5) as f64];
            vec![Landmark {
                id: "russian-hill-detail".into(),
                name: "Russian Hill steep streetscape and hillside detail".into(),
                version: "eo-native-russian-hill-detail-v1".into(),
                anchor,
                box_min: mn,
                box_max: mx,
                draws,
                colliders: Vec::new(),
                stats: serde_json::json!({ "triangles": total_tris, "wire_triangles": wire_tris }),
                build_ms: 0.0,
            }]
        };

        report.triangles = total_tris;
        report.wire_triangles = wire_tris;
        report.lights = self.lights.len();
        report.walk_faces = self.walk_faces.len();
        report.plants = self.plants.len();

        BuiltRussianHill {
            landmarks,
            structures,
            lights: self.lights,
            walk_faces: self.walk_faces,
            plants: self.plants,
            report,
        }
    }
}

// ---------------------------------------------------------------------------
// 1. Powell-Hyde Cable Car Trackway + SFMTA Cable Car Stop Signs
// ---------------------------------------------------------------------------

#[derive(Deserialize)]
struct CityWayFile {
    #[serde(rename = "railWays", default)]
    rail_ways: Vec<CityIdPoints>,
    #[serde(default)]
    roads: Vec<CityIdPoints>,
}

#[derive(Deserialize)]
struct CityIdPoints {
    #[serde(default)]
    id: u64,
    #[serde(default)]
    points: Vec<f64>,
}

/// Load the surveyed Powell-Hyde cable car track polylines AND the crooked Lombard Street
/// 1000-block centerline (`402111597`) from `sf-city.json.gz` in a single pass.
fn load_city_ways(repo_root: &Path) -> (Vec<Vec<[f64; 2]>>, Option<Vec<[f64; 2]>>) {
    let path = repo_root.join("public/data/sf/sf-city.json.gz");
    let Ok(bytes) = std::fs::read(&path) else { return (Vec::new(), None) };
    let mut text = String::new();
    if flate2::read::GzDecoder::new(&bytes[..]).read_to_string(&mut text).is_err() {
        return (Vec::new(), None);
    }
    let Ok(city) = serde_json::from_str::<CityWayFile>(&text) else { return (Vec::new(), None) };
    let k = eo_data::groundscale::scale();
    let mut cable_out = Vec::new();
    for rw in city.rail_ways {
        if !HYDE_CABLE_CAR_WAYS.contains(&rw.id) || rw.points.len() < 4 {
            continue;
        }
        let mut run = Vec::new();
        for c in rw.points.chunks_exact(2) {
            let p = [c[0] * k, c[1] * k];
            if p[1] >= RH_MIN_Z * k && p[1] <= RH_MAX_Z * k {
                run.push(p);
            } else if run.len() >= 2 {
                cable_out.push(std::mem::take(&mut run));
            } else {
                run.clear();
            }
        }
        if run.len() >= 2 {
            cable_out.push(run);
        }
    }
    let lombard_out = city
        .roads
        .into_iter()
        .find(|w| w.id == LOMBARD_CROOKED_WAY_ID && w.points.len() >= 8)
        .map(|w| w.points.chunks_exact(2).map(|c| [c[0] * k, c[1] * k]).collect());
    (cable_out, lombard_out)
}

fn build_cable_car_tracks(
    b: &mut Buckets,
    ways: &[Vec<[f64; 2]>],
    surface_at: &dyn Fn(f64, f64) -> f64,
    lift_m: f64,
) -> f64 {
    let half_g = CABLE_CAR_GAUGE_M * 0.5;
    let rail_steel = srgb_hex(0xa6acb2);
    let rail_oxide = srgb_hex(0x5c5148);
    let slot_dark = srgb_hex(0x161514);
    let bed_asphalt = srgb_hex(0x595753);

    let mut total_m = 0.0;
    for way in ways {
        let cum = cum_lengths(way);
        let len = *cum.last().unwrap_or(&0.0);
        if len < 2.0 {
            continue;
        }
        total_m += len;
        let step = 2.0;
        let n_steps = (len / step).ceil().max(1.0) as usize;
        let ds = len / n_steps as f64;

        let mut samples: Vec<([f64; 2], [f64; 2])> = Vec::with_capacity(n_steps + 1);
        for i in 0..=n_steps {
            let (p, _, n) = sample_poly(way, &cum, i as f64 * ds);
            samples.push((p, n));
        }

        let pt_at = |p: [f64; 2], n: [f64; 2], lat: f64, dy: f64| -> V3 {
            let x = p[0] + n[0] * lat;
            let z = p[1] + n[1] * lat;
            [x, surface_at(x, z) + lift_m + dy, z]
        };

        for w in samples.windows(2) {
            let ((p0, n0), (p1, n1)) = (w[0], w[1]);
            // Flush dark trackbed asphalt strip spanning gauge + shoulder
            let bed_w = half_g + CABLE_HEAD_M + 0.14;
            push_flat_strip(
                &mut b.asphalt,
                pt_at(p0, n0, -bed_w, 0.0),
                pt_at(p0, n0, bed_w, 0.0),
                pt_at(p1, n1, -bed_w, 0.0),
                pt_at(p1, n1, bed_w, 0.0),
                bed_asphalt,
            );
            // Twin narrow-gauge running steel rails + flangeway grooves
            for side in [-1.0, 1.0] {
                let r_in = side * half_g;
                let r_out = side * (half_g + CABLE_HEAD_M);
                let g_in = side * (half_g - 0.036);
                let (a, c) = if r_in < r_out { (r_in, r_out) } else { (r_out, r_in) };
                push_flat_strip(
                    &mut b.metal,
                    pt_at(p0, n0, a, 0.005),
                    pt_at(p0, n0, c, 0.005),
                    pt_at(p1, n1, a, 0.005),
                    pt_at(p1, n1, c, 0.005),
                    rail_steel,
                );
                let (ga, gc) = if g_in < r_in { (g_in, r_in) } else { (r_in, g_in) };
                push_flat_strip(
                    &mut b.asphalt,
                    pt_at(p0, n0, ga, 0.003),
                    pt_at(p0, n0, gc, 0.003),
                    pt_at(p1, n1, ga, 0.003),
                    pt_at(p1, n1, gc, 0.003),
                    slot_dark,
                );
            }
            // Iconic center cable grip slot flanked by twin steel slot rails
            let sh = CABLE_SLOT_M * 0.5;
            push_flat_strip(
                &mut b.asphalt,
                pt_at(p0, n0, -sh, 0.004),
                pt_at(p0, n0, sh, 0.004),
                pt_at(p1, n1, -sh, 0.004),
                pt_at(p1, n1, sh, 0.004),
                slot_dark,
            );
            for side in [-1.0, 1.0] {
                let s0 = side * sh;
                let s1 = side * (sh + CABLE_SLOT_LIP_M);
                let (a, c) = if s0 < s1 { (s0, s1) } else { (s1, s0) };
                push_flat_strip(
                    &mut b.steel,
                    pt_at(p0, n0, a, 0.005),
                    pt_at(p0, n0, c, 0.005),
                    pt_at(p1, n1, a, 0.005),
                    pt_at(p1, n1, c, 0.005),
                    rail_oxide,
                );
            }
        }
    }
    total_m
}

// ---------------------------------------------------------------------------
// 2. Sculpted Neighborhood Props (SF Hydrant, Utility Pole, Signs, Recology Bins, Trees)
// ---------------------------------------------------------------------------

/// Iconic SF white fire hydrant with pressure-zone colored bonnet (green or blue),
/// flanged bolted baseplate, twin hose outlets, street-facing pumper nozzle, and pentagon nut.
fn add_sf_fire_hydrant(
    b: &mut Buckets,
    x: f64,
    z: f64,
    curb_nx: f64,
    curb_nz: f64,
    surface_at: &dyn Fn(f64, f64) -> f64,
    ground_at: &dyn Fn(f64, f64) -> f64,
    green_cap: bool,
) {
    let y_s = surface_at(x, z);
    let y_g = ground_at(x, z);
    let y_bot = y_s.min(y_g) - PROP_EMBED_M;
    let body_col = srgb_hex(0xeeede6);
    let cap_col = if green_cap { srgb_hex(0x28784c) } else { srgb_hex(0x2c68a6) };
    let metal_dark = srgb_hex(0x4a4d50);
    let collar_col = srgb_hex(0x8c8a84);

    // Leveled concrete seating collar embedded below steep walk so baseplate never floats
    b.precast.lathe(
        x,
        z,
        &[[0.24, y_bot], [0.24, y_s + 0.025], [0.21, y_s + 0.035], [0.0, y_s + 0.035]],
        10,
        collar_col,
        None,
        None,
    );

    let y0 = y_s + 0.025;
    // Lower cast-iron barrel (white enamel)
    b.steel.lathe(
        x,
        z,
        &[
            [0.165, y0],
            [0.165, y0 + 0.045],
            [0.125, y0 + 0.06],
            [0.115, y0 + 0.34],
            [0.138, y0 + 0.36],
            [0.138, y0 + 0.40],
            [0.124, y0 + 0.42],
            [0.126, y0 + 0.59],
        ],
        12,
        body_col,
        None,
        None,
    );
    // Color-coded SF pressure-zone domed bonnet (green/blue) + pentagon nut
    b.steel.lathe(
        x,
        z,
        &[
            [0.142, y0 + 0.585],
            [0.142, y0 + 0.62],
            [0.120, y0 + 0.67],
            [0.068, y0 + 0.72],
            [0.032, y0 + 0.74],
            [0.030, y0 + 0.78],
            [0.0, y0 + 0.785],
        ],
        12,
        cap_col,
        None,
        None,
    );
    // Twin side hose outlets (along curb tangent) + street-facing pumper nozzle
    let tx = -curb_nz;
    let tz = curb_nx;
    for s in [-1.0, 1.0] {
        let p0 = [x + tx * 0.08 * s, y0 + 0.50, z + tz * 0.08 * s];
        let p1 = [x + tx * 0.22 * s, y0 + 0.50, z + tz * 0.22 * s];
        b.steel.beam(p0, p1, 0.095, 0.095, body_col);
        let p2 = [x + tx * 0.245 * s, y0 + 0.50, z + tz * 0.245 * s];
        b.steel.beam(p1, p2, 0.065, 0.065, metal_dark);
    }
    let pf0 = [x - curb_nx * 0.09, y0 + 0.46, z - curb_nz * 0.09];
    let pf1 = [x - curb_nx * 0.22, y0 + 0.46, z - curb_nz * 0.22];
    b.steel.beam(pf0, pf1, 0.125, 0.125, body_col);
}

/// Weathered timber Russian Hill utility pole with 3 stacked vertical yellow reflector strips,
/// upper wooden crossarms, insulators, and optional pole-mounted cylindrical transformer.
#[allow(clippy::too_many_arguments)]
fn add_utility_pole(
    b: &mut Buckets,
    x: f64,
    z: f64,
    tx: f64,
    tz: f64,
    nx: f64,
    nz: f64,
    surface_at: &dyn Fn(f64, f64) -> f64,
    ground_at: &dyn Fn(f64, f64) -> f64,
    with_transformer: bool,
) -> V3 {
    let y_s = surface_at(x, z);
    let y_g = ground_at(x, z);
    let y_bot = y_s.min(y_g) - PROP_EMBED_M - 0.15;
    let pole_h = 9.4;
    let y_top = y_s + pole_h;
    let timber = srgb_hex(0x4c3c31);
    let crossarm_wood = srgb_hex(0x584639);
    let yellow_ref = srgb_hex(0xf0c818);
    let steel_grey = srgb_hex(0x6d7175);
    let ceramic = srgb_hex(0xc9c6bc);

    // Tapered creosote timber pole embedded deep into steep walk
    b.wood.lathe(
        x,
        z,
        &[
            [0.165, y_bot],
            [0.155, y_s + 1.2],
            [0.135, y_s + 5.0],
            [0.112, y_top],
            [0.0, y_top + 0.04],
        ],
        10,
        timber,
        None,
        None,
    );

    // Three stacked vertical yellow reflector bands on street-facing side (authentic SF steep hills!)
    for k in 0..3 {
        let ry0 = y_s + 1.05 + k as f64 * 0.34;
        let rx = x - nx * 0.148;
        let rz = z - nz * 0.148;
        push_oriented_box(
            &mut b.steel,
            rx,
            rz,
            tx,
            tz,
            nx,
            nz,
            0.032,
            0.014,
            ry0,
            ry0 + 0.24,
            yellow_ref,
            yellow_ref,
            None,
        );
    }

    // Twin upper wooden crossarms + steel braces + ceramic insulators
    for (dh, half_arm) in [(0.35, 1.15), (1.05, 0.95)] {
        let ay = y_top - dh;
        let a0 = [x - nx * half_arm, ay, z - nz * half_arm];
        let a1 = [x + nx * half_arm, ay, z + nz * half_arm];
        b.wood.beam(a0, a1, 0.11, 0.12, crossarm_wood);
        // Diagonal steel V-braces
        for s in [-1.0, 1.0] {
            b.wires.wire_segment([x, ay - 0.55, z], [x + nx * 0.52 * s, ay - 0.04, z + nz * 0.52 * s], 0.022, steel_grey);
            // Insulator pins
            let ix = x + nx * (half_arm - 0.14) * s;
            let iz = z + nz * (half_arm - 0.14) * s;
            b.precast.lathe(ix, iz, &[[0.045, ay + 0.05], [0.038, ay + 0.18], [0.0, ay + 0.20]], 6, ceramic, None, None);
        }
    }

    // Optional weathered grey cylindrical pole-mounted distribution transformer
    if with_transformer {
        let trx = x + nx * 0.34;
        let trz = z + nz * 0.34;
        let ty0 = y_top - 2.35;
        b.steel.lathe(
            trx,
            trz,
            &[[0.22, ty0], [0.22, ty0 + 0.86], [0.24, ty0 + 0.90], [0.0, ty0 + 0.94]],
            10,
            steel_grey,
            None,
            None,
        );
        b.steel.beam([x, ty0 + 0.72, z], [trx, ty0 + 0.72, trz], 0.07, 0.06, srgb_hex(0x4a4e52));
        b.steel.beam([x, ty0 + 0.16, z], [trx, ty0 + 0.16, trz], 0.07, 0.06, srgb_hex(0x4a4e52));
    }

    [x, y_top - 0.35, z]
}

/// Sign kind along Russian Hill streets.
#[derive(Clone, Copy)]
enum SignKind {
    Park90Deg,
    CableCarStop,
    Lombard5Mph,
    DoNotEnter,
}

/// Grounded galvanized U-channel sign post with SF regulatory / transit sign plate,
/// mounted strictly at CA MUTCD `sign-mounting-height-urban` heights (`min` / `secondarySignMin`).
#[allow(clippy::too_many_arguments)]
fn add_street_sign(
    b: &mut Buckets,
    std: &RussianHillStandards,
    x: f64,
    z: f64,
    tx: f64,
    tz: f64,
    nx: f64,
    nz: f64,
    surface_at: &dyn Fn(f64, f64) -> f64,
    ground_at: &dyn Fn(f64, f64) -> f64,
    kind: SignKind,
) {
    let y_s = surface_at(x, z);
    let y_g = ground_at(x, z);
    let y_bot = y_s.min(y_g) - PROP_EMBED_M;
    let post_col = match kind {
        SignKind::CableCarStop => srgb_hex(0x2b2e30),
        _ => srgb_hex(0x7c8286),
    };
    let y_primary = y_s + std.sign_mount_min_m;
    let y_secondary = y_s + std.sign_secondary_min_m;
    let post_top = y_primary + 0.62;

    // Embedded steel post
    push_oriented_box(&mut b.steel, x, z, tx, tz, nx, nz, 0.028, 0.028, y_bot, post_top, post_col, post_col, None);

    match kind {
        SignKind::Park90Deg => {
            // Upper white Residential Permit plate (`>= sign_mount_min_m`) + lower green "PARK AT 90°" plaque (`>= sign_secondary_min_m`)
            let white_plate = srgb_hex(0xe4e3dc);
            let green_plate = srgb_hex(0x1f6b43);
            let accent = srgb_hex(0x283036);
            push_oriented_box(&mut b.steel, x, z, tx, tz, nx, nz, 0.014, 0.165, y_primary, y_primary + 0.44, white_plate, white_plate, None);
            push_oriented_box(&mut b.steel, x, z, tx, tz, nx, nz, 0.015, 0.145, y_primary + 0.30, y_primary + 0.37, accent, accent, None);
            push_oriented_box(&mut b.steel, x, z, tx, tz, nx, nz, 0.014, 0.165, y_secondary, y_secondary + 0.28, green_plate, green_plate, None);
            push_oriented_box(&mut b.steel, x, z, tx, tz, nx, nz, 0.016, 0.130, y_secondary + 0.10, y_secondary + 0.18, white_plate, white_plate, None);
        }
        SignKind::CableCarStop => {
            // Iconic SFMTA maroon & white Cable Car Stop sign (`>= sign_mount_min_m`)
            let maroon = srgb_hex(0x6e2034);
            let white = srgb_hex(0xeae9e2);
            push_oriented_box(&mut b.steel, x, z, tx, tz, nx, nz, 0.014, 0.19, y_primary, y_primary + 0.56, maroon, maroon, None);
            // White cable car header icon panel
            push_oriented_box(&mut b.steel, x, z, tx, tz, nx, nz, 0.016, 0.15, y_primary + 0.32, y_primary + 0.50, white, white, None);
            push_oriented_box(&mut b.steel, x, z, tx, tz, nx, nz, 0.017, 0.11, y_primary + 0.36, y_primary + 0.46, maroon, maroon, None);
        }
        SignKind::Lombard5Mph => {
            // Yellow diamond crooked-road warning (`>= sign_mount_min_m`) + 5 MPH plaque (`>= sign_secondary_min_m`)
            let yellow = srgb_hex(0xe8b923);
            let black = srgb_hex(0x232527);
            push_oriented_box(&mut b.steel, x, z, tx, tz, nx, nz, 0.014, 0.28, y_primary, y_primary + 0.56, yellow, yellow, None);
            push_oriented_box(&mut b.steel, x, z, tx, tz, nx, nz, 0.016, 0.20, y_secondary, y_secondary + 0.28, yellow, yellow, None);
            push_oriented_box(&mut b.steel, x, z, tx, tz, nx, nz, 0.018, 0.12, y_secondary + 0.10, y_secondary + 0.20, black, black, None);
        }
        SignKind::DoNotEnter => {
            // Red DO NOT ENTER square plate + white center bar + ONE WAY topper
            let red = srgb_hex(0xb82824);
            let white = srgb_hex(0xeaeae5);
            let black = srgb_hex(0x202224);
            push_oriented_box(&mut b.steel, x, z, tx, tz, nx, nz, 0.014, 0.34, y_primary, y_primary + 0.64, red, red, None);
            push_oriented_box(&mut b.steel, x, z, tx, tz, nx, nz, 0.017, 0.26, y_primary + 0.27, y_primary + 0.38, white, white, None);
            push_oriented_box(&mut b.steel, x, z, tx, tz, nx, nz, 0.014, 0.36, y_primary + 0.68, y_primary + 0.92, black, black, None);
        }
    }
}

/// San Francisco Recology wheeled residential curbside bins (blue recycling, green compost, charcoal landfill).
#[allow(clippy::too_many_arguments)]
fn add_recology_bins(
    b: &mut Buckets,
    x: f64,
    z: f64,
    tx: f64,
    tz: f64,
    nx: f64,
    nz: f64,
    surface_at: &dyn Fn(f64, f64) -> f64,
    ground_at: &dyn Fn(f64, f64) -> f64,
    seed: u64,
) {
    let colors = [
        srgb_hex(0x1c62ad), // Recology blue recycling
        srgb_hex(0x236f3e), // Recology green compost
        srgb_hex(0x2a2d30), // Recology charcoal landfill
    ];
    let count = if (seed & 1) == 0 { 2 } else { 3 };
    for k in 0..count {
        let off = (k as f64 - (count - 1) as f64 * 0.5) * 0.58;
        let bx = x + tx * off;
        let bz = z + tz * off;
        let ys = surface_at(bx, bz);
        let yg = ground_at(bx, bz);
        let y_bot = ys.min(yg) - 0.14;
        let col = colors[(k + (seed as usize % 2)) % 3];
        let lid = shade_rgb(col, 0.82);
        // Tapered wheeled bin body + slightly overhanging domed lid
        push_oriented_box(&mut b.steel, bx, bz, tx, tz, nx, nz, 0.24, 0.28, y_bot, ys + 0.88, col, col, None);
        push_oriented_box(&mut b.steel, bx, bz, tx, tz, nx, nz, 0.26, 0.30, ys + 0.88, ys + 0.96, lid, lid, None);
    }
}

/// Exact finite-difference surface gradient `[dy/dx, dy/dz]` for GPU slope shear (`pr_veg_grad`).
#[inline]
fn surface_grad(surface_at: &dyn Fn(f64, f64) -> f64, x: f64, z: f64) -> [f32; 2] {
    let eps = 0.35;
    let gx = ((surface_at(x + eps, z) - surface_at(x - eps, z)) / (2.0 * eps)).clamp(-0.65, 0.65);
    let gz = ((surface_at(x, z + eps) - surface_at(x, z - eps)) / (2.0 * eps)).clamp(-0.65, 0.65);
    [gx as f32, gz as f32]
}

/// Subtle naturalistic foliage tint multiplier around `[1.0, 1.0, 1.0]` (`pack_tint`).
#[inline]
fn foliage_tint(h: u64, cool_bias: f32) -> [f32; 3] {
    let val = 0.90 + 0.20 * unit_hash(h, 0) as f32;
    let warm = (unit_hash(h, 16) as f32 - 0.5) * 0.12 - cool_bias;
    [
        (val * (1.0 + warm)).clamp(0.76, 1.18),
        val.clamp(0.80, 1.16),
        (val * (1.0 - warm * 0.85)).clamp(0.76, 1.18),
    ]
}

// ---------------------------------------------------------------------------
// 3. Vallejo Street Classical Balustrade Retaining Wall & Lombard St Edges
// ---------------------------------------------------------------------------

fn build_vallejo_balustrade(
    b: &mut Buckets,
    std: &RussianHillStandards,
    surface_at: &dyn Fn(f64, f64) -> f64,
    ground_at: &dyn Fn(f64, f64) -> f64,
    in_building: &dyn Fn(f64, f64) -> bool,
) {
    let k = eo_data::groundscale::scale();
    let a = [VALLEJO_CREST_A[0] * k, VALLEJO_CREST_A[1] * k];
    let c = [VALLEJO_CREST_B[0] * k, VALLEJO_CREST_B[1] * k];
    let dx = c[0] - a[0];
    let dz = c[1] - a[1];
    let len = dx.hypot(dz);
    if len < 10.0 {
        return;
    }
    let tx = dx / len;
    let tz = dz / len;
    // Outward north normal (-z) faces downhill toward Vallejo north terrace
    let nx = tz;
    let nz = -tx;

    let wall_panel_top = srgb_hex(0xb2aea4);
    let wall_panel_grime = srgb_hex(0x848078);
    let wall_frame = srgb_hex(0x98948a);
    let stone_baluster = srgb_hex(0xa8a397);
    let bronze_dark = srgb_hex(0x3a3731);
    let lantern_glass = srgb_hex(0xf4dca8);

    // Build along the back of the north sidewalk terrace (~9.6 m north of Vallejo centerline,
    // clear of both carriageway & sidewalk throughway, and clear of buildings starting at 12.45 m).
    let lateral = 9.6 * k;
    let bay_m = std.curb_joint_m; // 4.572 m (15 ft pier rhythm)
    let n_bays = ((len - 12.0) / bay_m).floor().max(1.0) as usize;
    let start_s = 6.0;
    let wall_h_base = std.retaining_encroach_max_m + 0.72; // stepped classical hillside retaining base
    let guard_h = std.guard_h_min_m; // 42 in (1.0668 m) per CBC 1015

    for i in 0..n_bays {
        let s0 = start_s + i as f64 * bay_m;
        let s1 = s0 + bay_m;
        let sm = 0.5 * (s0 + s1);
        let p0 = [a[0] + tx * s0 + nx * lateral, a[1] + tz * s0 + nz * lateral];
        let p1 = [a[0] + tx * s1 + nx * lateral, a[1] + tz * s1 + nz * lateral];
        let pm = [a[0] + tx * sm + nx * lateral, a[1] + tz * sm + nz * lateral];
        if in_building(pm[0], pm[1]) {
            continue;
        }

        let y0_s = surface_at(p0[0], p0[1]);
        let y1_s = surface_at(p1[0], p1[1]);
        let y0_g = ground_at(p0[0], p0[1]);
        let y1_g = ground_at(p1[0], p1[1]);
        let y0_bot = y0_s.min(y0_g) - WALL_EMBED_M - 0.35;
        let y1_bot = y1_s.min(y1_g) - WALL_EMBED_M - 0.35;
        let y0_top = y0_s + wall_h_base;
        let y1_top = y1_s + wall_h_base;

        // Main sloped concrete retaining wall body (embedded >= 1.0 m below steep ground!)
        let half_t = 0.24;
        push_sloped_block(
            &mut b.concrete,
            [p0[0] - nx * half_t, p0[1] - nz * half_t],
            [p0[0] + nx * half_t, p0[1] + nz * half_t],
            [p1[0] - nx * half_t, p1[1] - nz * half_t],
            [p1[0] + nx * half_t, p1[1] + nz * half_t],
            y0_bot,
            y1_bot,
            y0_top,
            y0_top,
            y1_top,
            y1_top,
            wall_frame,
            wall_frame,
            None,
        );

        // Recessed weathered 4K concrete bay panel on the street-facing wall face (matches 1085 Vallejo St!)
        // Split into a lower damp splash-grime plinth band + upper weathered stone-grey concrete panel
        // with subtle per-bay tonal variation and a dark under-cornice shadow reveal seam.
        let ps0 = s0 + 0.42;
        let ps1 = s1 - 0.42;
        let q0 = [a[0] + tx * ps0 + nx * (lateral - half_t - 0.025), a[1] + tz * ps0 + nz * (lateral - half_t - 0.025)];
        let q1 = [a[0] + tx * ps1 + nx * (lateral - half_t - 0.025), a[1] + tz * ps1 + nz * (lateral - half_t - 0.025)];
        let qy0 = surface_at(q0[0], q0[1]);
        let qy1 = surface_at(q1[0], q1[1]);
        let bay_var = 0.95 + 0.04 * (i % 3) as f64;
        let top_col = shade_rgb(wall_panel_top, bay_var);
        let grime_col = shade_rgb(wall_panel_grime, bay_var);
        let grime_h = 0.52;
        // Lower damp splash-grime concrete band
        push_sloped_block(
            &mut b.concrete,
            q0,
            [q0[0] + nx * 0.04, q0[1] + nz * 0.04],
            q1,
            [q1[0] + nx * 0.04, q1[1] + nz * 0.04],
            qy0.min(y0_g) - 0.25,
            qy1.min(y1_g) - 0.25,
            qy0 + grime_h,
            qy0 + grime_h,
            qy1 + grime_h,
            qy1 + grime_h,
            shade_rgb(grime_col, 1.04),
            grime_col,
            None,
        );
        // Upper weathered stone-grey concrete recessed panel
        push_sloped_block(
            &mut b.concrete,
            q0,
            [q0[0] + nx * 0.04, q0[1] + nz * 0.04],
            q1,
            [q1[0] + nx * 0.04, q1[1] + nz * 0.04],
            qy0 + grime_h,
            qy1 + grime_h,
            qy0 + wall_h_base - 0.24,
            qy0 + wall_h_base - 0.24,
            qy1 + wall_h_base - 0.24,
            qy1 + wall_h_base - 0.24,
            top_col,
            shade_rgb(top_col, 0.94),
            None,
        );
        // Shadow reveal seam directly beneath the carved stone cornice
        push_sloped_block(
            &mut b.concrete,
            [q0[0] + nx * 0.01, q0[1] + nz * 0.01],
            [q0[0] + nx * 0.04, q0[1] + nz * 0.04],
            [q1[0] + nx * 0.01, q1[1] + nz * 0.01],
            [q1[0] + nx * 0.04, q1[1] + nz * 0.04],
            qy0 + wall_h_base - 0.24,
            qy1 + wall_h_base - 0.24,
            qy0 + wall_h_base - 0.16,
            qy0 + wall_h_base - 0.16,
            qy1 + wall_h_base - 0.16,
            qy1 + wall_h_base - 0.16,
            shade_rgb(grime_col, 0.92),
            shade_rgb(grime_col, 0.88),
            None,
        );

        // Molded stone cornice coping band along top of retaining wall
        let cope_w = half_t + 0.08;
        push_sloped_block(
            &mut b.stone,
            [p0[0] - nx * cope_w, p0[1] - nz * cope_w],
            [p0[0] + nx * cope_w, p0[1] + nz * cope_w],
            [p1[0] - nx * cope_w, p1[1] - nz * cope_w],
            [p1[0] + nx * cope_w, p1[1] + nz * cope_w],
            y0_top - 0.04,
            y1_top - 0.04,
            y0_top + 0.14,
            y0_top + 0.14,
            y1_top + 0.14,
            y1_top + 0.14,
            stone_baluster,
            shade_rgb(stone_baluster, 0.90),
            None,
        );

        // Top classical balustrade handrail (at guard_h above cornice)
        let rail_w = 0.15;
        let r0_y = y0_top + guard_h;
        let r1_y = y1_top + guard_h;
        push_sloped_block(
            &mut b.stone,
            [p0[0] - nx * rail_w, p0[1] - nz * rail_w],
            [p0[0] + nx * rail_w, p0[1] + nz * rail_w],
            [p1[0] - nx * rail_w, p1[1] - nz * rail_w],
            [p1[0] + nx * rail_w, p1[1] + nz * rail_w],
            r0_y - 0.11,
            r1_y - 0.11,
            r0_y,
            r0_y,
            r1_y,
            r1_y,
            stone_baluster,
            shade_rgb(stone_baluster, 0.88),
            None,
        );

        // Turned classical balusters stepping smoothly down the bay
        let n_bal = 9usize;
        for bi in 0..n_bal {
            let frac = (bi as f64 + 0.5) / n_bal as f64;
            let bs = ps0 + (ps1 - ps0) * frac;
            let bx = a[0] + tx * bs + nx * lateral;
            let bz = a[1] + tz * bs + nz * lateral;
            let by0 = y0_top + (y1_top - y0_top) * ((bs - s0) / bay_m) + 0.12;
            let bh = guard_h - 0.22;
            b.stone.lathe(
                bx,
                bz,
                &[
                    [0.072, by0],
                    [0.068, by0 + bh * 0.14],
                    [0.044, by0 + bh * 0.30],
                    [0.074, by0 + bh * 0.52],
                    [0.042, by0 + bh * 0.78],
                    [0.068, by0 + bh],
                ],
                7,
                stone_baluster,
                None,
                None,
            );
        }

        // Rusticated square pier at bay start
        push_oriented_box(
            &mut b.stone,
            p0[0],
            p0[1],
            tx,
            tz,
            nx,
            nz,
            0.34,
            0.34,
            y0_bot,
            y0_top + guard_h + 0.12,
            stone_baluster,
            wall_frame,
            None,
        );

        // Bronze carriage pedestal lantern on every 3rd pier (matches 1085 Vallejo St!)
        if i % 3 == 0 {
            let ly = y0_top + guard_h + 0.12;
            b.metal.lathe(
                p0[0],
                p0[1],
                &[
                    [0.14, ly],
                    [0.08, ly + 0.12],
                    [0.042, ly + 1.38],
                    [0.09, ly + 1.44],
                    [0.14, ly + 1.78],
                    [0.16, ly + 1.84],
                    [0.0, ly + 2.02],
                ],
                8,
                bronze_dark,
                None,
                None,
            );
            // Warm glowing glass diffuser
            b.stucco.lathe(
                p0[0],
                p0[1],
                &[[0.095, ly + 1.46], [0.115, ly + 1.76], [0.0, ly + 1.78]],
                6,
                lantern_glass,
                None,
                None,
            );
            b.lights.push(LandmarkLight {
                meshed_lens: true,
                covered_road: false,
                pos: [p0[0], ly + 1.62, p0[1]],
                base: [p0[0], y0_s, p0[1]],
                colour_linear: [1.0, 0.76, 0.44],
                intensity: 140.0,
                range_m: 16.0,
                decay: 2.0,
                angle: PI as f32,
                penumbra: 0.4,
                source_lift_m: 0.08,
            });
        } else {
            // Classical turned cast-stone ball finial crowning non-lantern balustrade piers
            let fy = y0_top + guard_h + 0.12;
            b.stone.lathe(
                p0[0],
                p0[1],
                &[
                    [0.16, fy],
                    [0.14, fy + 0.06],
                    [0.08, fy + 0.11],
                    [0.13, fy + 0.21],
                    [0.14, fy + 0.29],
                    [0.10, fy + 0.37],
                    [0.0, fy + 0.41],
                ],
                10,
                stone_baluster,
                None,
                None,
            );
        }
    }
}

/// Iconic Lombard Street 1000-block garden retaining curbs, low black wrought-iron loop
/// borders, trimmed boxwood hedges, pastel pink/lavender/cream hydrangeas, and flanking brick
/// stairs. Every single emitted vertex is verified strictly clear of the true curved `402111597`
/// brick carriageway (`dist_to_polyline >= lombard_half + margin`) and clear of buildings.
/// Skipped completely when `--switchback-streets` is active so zero double geometry occurs.
#[allow(clippy::too_many_arguments)]
fn build_lombard_crooked_edges(
    b: &mut Buckets,
    std: &RussianHillStandards,
    lombard_pts: &[[f64; 2]],
    lombard_half: f64,
    surface_at: &dyn Fn(f64, f64) -> f64,
    ground_at: &dyn Fn(f64, f64) -> f64,
    in_building: &dyn Fn(f64, f64) -> bool,
) {
    if lombard_pts.len() < 2 {
        return;
    }
    let k = eo_data::groundscale::scale();
    let a = lombard_pts[0];
    let c = *lombard_pts.last().unwrap();
    let dx = c[0] - a[0];
    let dz = c[1] - a[1];
    let len = dx.hypot(dz);
    if len < 20.0 {
        return;
    }
    let tx = dx / len;
    let tz = dz / len;
    let nx = -tz;
    let nz = tx;

    let brick_col = srgb_hex(0x8e4c3b);
    let curb_col = srgb_hex(0x9a958b);
    let iron_black = srgb_hex(0x1f2225);
    let wh = std.planter_box_min_m * 0.72; // ~0.55 m garden retaining curb

    // Strict interior chord window so ZERO curbs, rails, hedges, hydrangeas, or brick stairs spill
    // onto the Hyde St top crosswalk (`s < 11.5`) or Leavenworth St exit chute / sidewalks (`s > len - 15.5`).
    let chord_s = |p: [f64; 2]| -> f64 { (p[0] - a[0]) * tx + (p[1] - a[1]) * tz };
    let road_clear = |pts: &[[f64; 2]], min_d: f64| -> bool {
        pts.iter().all(|&q| dist_to_polyline(q, lombard_pts) >= min_d && !in_building(q[0], q[1]))
    };
    let garden_clear = |pts: &[[f64; 2]], min_d: f64| -> bool {
        pts.iter().all(|&q| {
            let s = chord_s(q);
            s >= 11.5 && s <= len - 15.5 && dist_to_polyline(q, lombard_pts) >= min_d && !in_building(q[0], q[1])
        })
    };

    // Part A: Curved-carriageway-hugging retaining curbs, low ornate black wrought-iron loop
    // railings, AND real GPU-instanced `switchback_plants` boxwood border hedges + 4-color
    // Lombard hydrangeas (sculpted 3D foliage rosettes, V-folded leaves, multi-floret umbels,
    // `P_BLADE_PBR` petal translucency, and GPU slope shear — zero hand-coded shrub blobs!).
    for w in lombard_pts.windows(2) {
        let sdx = w[1][0] - w[0][0];
        let sdz = w[1][1] - w[0][1];
        let seg_len = sdx.hypot(sdz);
        if seg_len < 1.5 {
            continue;
        }
        let stx = sdx / seg_len;
        let stz = sdz / seg_len;
        let snx = -stz;
        let snz = stx;
        let leg_yaw = stx.atan2(stz) as f32;
        let n_sub = (seg_len / 2.4).ceil().max(1.0) as usize;
        let ds = seg_len / n_sub as f64;

        for side in [-1.0f64, 1.0f64] {
            let curb_off = side * (lombard_half + 0.36);
            let hedge_off = side * (lombard_half + 0.78);

            // 1) Retaining curb + black wrought-iron loop border strictly outside curved road
            for si in 0..n_sub {
                let f0 = si as f64 * ds;
                let f1 = f0 + ds;
                let fm = 0.5 * (f0 + f1);

                let p0 = [w[0][0] + stx * f0 + snx * curb_off, w[0][1] + stz * f0 + snz * curb_off];
                let p1 = [w[0][0] + stx * f1 + snx * curb_off, w[0][1] + stz * f1 + snz * curb_off];
                let pm = [w[0][0] + stx * fm + snx * curb_off, w[0][1] + stz * fm + snz * curb_off];
                let c0_in = [p0[0] - snx * 0.13, p0[1] - snz * 0.13];
                let c0_out = [p0[0] + snx * 0.13, p0[1] + snz * 0.13];
                let c1_in = [p1[0] - snx * 0.13, p1[1] - snz * 0.13];
                let c1_out = [p1[0] + snx * 0.13, p1[1] + snz * 0.13];
                if garden_clear(&[c0_in, c0_out, c1_in, c1_out, pm], lombard_half + 0.14) {
                    let y0 = surface_at(p0[0], p0[1]);
                    let y1 = surface_at(p1[0], p1[1]);
                    let yb0 = y0.min(ground_at(p0[0], p0[1])) - WALL_EMBED_M;
                    let yb1 = y1.min(ground_at(p1[0], p1[1])) - WALL_EMBED_M;
                    push_sloped_block(
                        &mut b.concrete,
                        c0_in,
                        c0_out,
                        c1_in,
                        c1_out,
                        yb0,
                        yb1,
                        y0 + wh,
                        y0 + wh,
                        y1 + wh,
                        y1 + wh,
                        curb_col,
                        shade_rgb(curb_col, 0.88),
                        None,
                    );
                    b.wires.wire_segment([p0[0], y0 + wh + 0.24, p0[1]], [p1[0], y1 + wh + 0.24, p1[1]], 0.020, iron_black);
                    b.wires.wire_segment([p0[0], y0 + wh + 0.12, p0[1]], [p1[0], y1 + wh + 0.12, p1[1]], 0.015, iron_black);
                    for pk in 0..3 {
                        let pf = (pk as f64 + 0.5) / 3.0;
                        let px = p0[0] + (p1[0] - p0[0]) * pf;
                        let pz = p0[1] + (p1[1] - p0[1]) * pf;
                        let py = y0 + (y1 - y0) * pf;
                        b.wires.wire_segment([px, py + wh, pz], [px, py + wh + 0.26, pz], 0.014, iron_black);
                    }
                }
            }

            // 2) Continuous GPU-instanced trimmed evergreen boxwood border hedge ribbon
            //    (`HEDGE_BOXWOOD_SEG` + `HEDGE_BOXWOOD_CORNER`) nested cleanly behind the curb.
            let n_hedge = (seg_len / 0.78).ceil().max(1.0) as usize;
            let dh = seg_len / n_hedge as f64;
            let mut prev_placed = false;
            for hi in 0..n_hedge {
                let f0 = hi as f64 * dh;
                let f1 = f0 + dh;
                let fm = 0.5 * (f0 + f1);
                let hm = [w[0][0] + stx * fm + snx * hedge_off, w[0][1] + stz * fm + snz * hedge_off];
                let ha = [w[0][0] + stx * f0 + snx * hedge_off, w[0][1] + stz * f0 + snz * hedge_off];
                let hb = [w[0][0] + stx * f1 + snx * hedge_off, w[0][1] + stz * f1 + snz * hedge_off];
                if garden_clear(&[hm, ha, hb], lombard_half + 0.52) {
                    let h = hash_xz(hm[0], hm[1], 0x4845_4447);
                    let y_surf = surface_at(hm[0], hm[1]);
                    let grad = surface_grad(surface_at, hm[0], hm[1]);
                    let sx = 0.96 + 0.08 * unit_hash(h, 8) as f32;
                    let sy = 1.12 + 0.14 * unit_hash(h, 24) as f32;
                    let sz = ((dh + 0.18) / 0.92).clamp(0.75, 1.18) as f32;
                    b.plants.push(CorridorPlant {
                        kind: PLANT_HEDGE_BOXWOOD_SEG,
                        pos: [hm[0], y_surf - PLANT_ROOT_BURIAL_M, hm[1]],
                        yaw: leg_yaw,
                        scale: [sx, sy, sz],
                        tint: foliage_tint(h, 0.02),
                        grad,
                        seed: (h & 0xff) as u32,
                        is_hedge: true,
                    });
                    if !prev_placed && garden_clear(&[ha], lombard_half + 0.52) {
                        let hc = hash_xz(ha[0], ha[1], 0x434F_524E);
                        b.plants.push(CorridorPlant {
                            kind: PLANT_HEDGE_BOXWOOD_CORNER,
                            pos: [ha[0], surface_at(ha[0], ha[1]) - PLANT_ROOT_BURIAL_M, ha[1]],
                            yaw: unit_hash(hc, 12) as f32 * TAU as f32,
                            scale: [sx, sy, sx],
                            tint: foliage_tint(hc, 0.02),
                            grad: surface_grad(surface_at, ha[0], ha[1]),
                            seed: (hc & 0xff) as u32,
                            is_hedge: true,
                        });
                    }
                    prev_placed = true;
                } else {
                    prev_placed = false;
                }
            }

            // 3) Lush GPU-instanced 4-color Lombard hydrangea bushes & hillside evergreens filling
            //    the switchback garden pockets (zero floating domes or geometric cupcakes!).
            let n_bush = (seg_len / 1.32).ceil().max(1.0) as usize;
            let db = seg_len / n_bush as f64;
            for bi in 0..n_bush {
                let fm = (bi as f64 + 0.5) * db;
                for (row_idx, &bed_extra) in [1.46f64, 2.24, 3.02].iter().enumerate() {
                    let stagger = if row_idx % 2 == 1 { 0.35 * db } else { 0.0 };
                    let f_use = (fm + stagger).min(seg_len - 0.35).max(0.35);
                    let raw_x = w[0][0] + stx * f_use + snx * (side * (lombard_half + bed_extra));
                    let raw_z = w[0][1] + stz * f_use + snz * (side * (lombard_half + bed_extra));
                    let bh = hash_xz(raw_x, raw_z, 0x47D2 ^ (row_idx as u64 * 911));
                    let jx = (unit_hash(bh, 0) - 0.5) * 0.24;
                    let jz = (unit_hash(bh, 12) - 0.5) * 0.24;
                    let bx = raw_x + jx;
                    let bz = raw_z + jz;
                    let crown_r = 0.52;
                    let ring = [
                        [bx, bz],
                        [bx + crown_r, bz],
                        [bx - crown_r, bz],
                        [bx, bz + crown_r],
                        [bx, bz - crown_r],
                    ];
                    if !garden_clear(&ring, lombard_half + 0.48) {
                        continue;
                    }
                    // Authentic Lombard formal floral mix: ~76% 4-color hydrangeas + ~24% evergreens/perennials
                    let mix_u = unit_hash(bh, 24);
                    let kind = if mix_u < 0.23 {
                        PLANT_HYDRANGEA_ROSE
                    } else if mix_u < 0.44 {
                        PLANT_HYDRANGEA_LAVENDER
                    } else if mix_u < 0.61 {
                        PLANT_HYDRANGEA_CREAM
                    } else if mix_u < 0.77 {
                        PLANT_HYDRANGEA_MAUVE
                    } else if mix_u < 0.90 {
                        PLANT_HILLSIDE_EVERGREEN
                    } else {
                        PLANT_HILLSIDE_PERENNIAL
                    };
                    let depth_boost = (row_idx as f32) * 0.08;
                    let sx = (0.78 + depth_boost + 0.20 * unit_hash(bh, 36) as f32).clamp(0.70, 1.12);
                    let sz = (sx * (0.92 + 0.16 * unit_hash(bh, 44) as f32)).clamp(0.70, 1.14);
                    let sy = (0.86 + depth_boost + 0.24 * unit_hash(bh, 52) as f32).clamp(0.78, 1.22);
                    let ys = surface_at(bx, bz);
                    let grad = surface_grad(surface_at, bx, bz);
                    b.plants.push(CorridorPlant {
                        kind,
                        pos: [bx, ys - PLANT_ROOT_BURIAL_M, bz],
                        yaw: unit_hash(bh, 16) as f32 * TAU as f32,
                        scale: [sx, sy, sz],
                        tint: foliage_tint(bh, 0.0),
                        grad,
                        seed: ((bh >> 8) & 0xff) as u32,
                        is_hedge: false,
                    });
                }
            }
        }
    }

    // Part B: Outer flanking stepped brick pedestrian stairs & black tubular handrails along
    // the north & south residential edges (strictly inside the 1000-block garden interior).
    let step_s = 3.2;
    let step_w = (std.stair_width_min_m * 0.54).max(0.50);
    let rail_h = 0.5 * (std.handrail_h_min_m + std.handrail_h_max_m);
    for side in [-1.0f64, 1.0f64] {
        let stair_lat = side * 8.45 * k;
        let n_seg = ((len - 27.0) / step_s).floor().max(1.0) as usize;
        for i in 0..n_seg {
            let s0 = 11.5 + i as f64 * step_s;
            let s1 = s0 + step_s;
            let sm = 0.5 * (s0 + s1);
            let st0 = [a[0] + tx * s0 + nx * stair_lat, a[1] + tz * s0 + nz * stair_lat];
            let st1 = [a[0] + tx * s1 + nx * stair_lat, a[1] + tz * s1 + nz * stair_lat];
            let st_m = [a[0] + tx * sm + nx * stair_lat, a[1] + tz * sm + nz * stair_lat];
            let corners = [
                [st0[0] - nx * step_w, st0[1] - nz * step_w],
                [st0[0] + nx * step_w, st0[1] + nz * step_w],
                [st1[0] - nx * step_w, st1[1] - nz * step_w],
                [st1[0] + nx * step_w, st1[1] + nz * step_w],
                st_m,
            ];
            if !garden_clear(&corners, lombard_half + 0.22) {
                continue;
            }
            let sy0 = surface_at(st0[0], st0[1]);
            let sy1 = surface_at(st1[0], st1[1]);
            let dy = (sy1 - sy0).abs();
            let n_risers = (dy / std.riser_max_m).ceil().clamp(2.0, 10.0) as usize;
            let riser_hl = (step_s / n_risers as f64) * 0.52;
            for ri in 0..n_risers {
                let fm = (ri as f64 + 0.5) / n_risers as f64;
                let rx = st0[0] + (st1[0] - st0[0]) * fm;
                let rz = st0[1] + (st1[1] - st0[1]) * fm;
                let ry_top = sy0 + (sy1 - sy0) * fm + 0.05;
                let ry_bot = ry_top.min(ground_at(rx, rz)) - WALL_EMBED_M;
                push_oriented_box(
                    &mut b.brick,
                    rx,
                    rz,
                    tx,
                    tz,
                    nx,
                    nz,
                    riser_hl,
                    step_w,
                    ry_bot,
                    ry_top,
                    brick_col,
                    shade_rgb(brick_col, 0.84),
                    Some(&mut b.walk_faces),
                );
            }
            let rl_lat = stair_lat - side * (step_w - 0.05);
            let rp0_xz = [a[0] + tx * s0 + nx * rl_lat, a[1] + tz * s0 + nz * rl_lat];
            let rp1_xz = [a[0] + tx * s1 + nx * rl_lat, a[1] + tz * s1 + nz * rl_lat];
            if garden_clear(&[rp0_xz, rp1_xz], lombard_half + 0.18) {
                let rp0 = [rp0_xz[0], sy0 + rail_h, rp0_xz[1]];
                let rp1 = [rp1_xz[0], sy1 + rail_h, rp1_xz[1]];
                b.wires.wire_segment(rp0, rp1, 0.038, iron_black);
                b.wires.wire_segment([rp0[0], sy0 - 0.15, rp0[2]], rp0, 0.036, iron_black);
            }
        }
    }

    // Part C: Iconic Lombard warning signs ("5 MPH" at top/Hyde, twin "DO NOT ENTER" at bottom/Leavenworth)
    // verified strictly outside `lombard_half + 0.42 m` (covering full 0.36 m sign plate half-width).
    for attempt in 0..5 {
        let lat = (lombard_half + std.edge_vertical_offset_m + 0.55) + attempt as f64 * 0.55;
        let top_p = [a[0] + tx * 6.5 + nx * lat, a[1] + tz * 6.5 + nz * lat];
        if road_clear(&[top_p], lombard_half + 0.42) {
            add_street_sign(b, std, top_p[0], top_p[1], tx, tz, nx, nz, surface_at, ground_at, SignKind::Lombard5Mph);
            break;
        }
    }
    for side in [-1.0f64, 1.0f64] {
        for attempt in 0..5 {
            let lat = side * ((lombard_half + std.edge_vertical_offset_m + 0.55) + attempt as f64 * 0.55);
            let bot_p = [c[0] - tx * 6.5 + nx * lat, c[1] - tz * 6.5 + nz * lat];
            if road_clear(&[bot_p], lombard_half + 0.42) {
                add_street_sign(b, std, bot_p[0], bot_p[1], -tx, -tz, -nx, -nz, surface_at, ground_at, SignKind::DoNotEnter);
                break;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 4. Hyde Street Corner Cafe Awnings, Knee-Wall Plinths & Sidewalk-Strict Parklets
// ---------------------------------------------------------------------------

/// Emit one commercial storefront bay along a Hyde Street `StreetSpan`, anchored strictly to the
/// true drawn `back_lat` building facade edge (`half_width + walk_w`) so awnings, brick knee walls,
/// A-frames, and optional leveled cedar parklets stay 100% on the sidewalk with ZERO intrusion into
/// Hyde Street travel lanes or cable car tracks. Uses 4K CC0 `b.stucco` (`MODE_PAINTED`) for both
/// charcoal matte and crisp alternating striped canvas awnings (zero `kit_no_scan` / zero darkening).
#[allow(clippy::too_many_arguments)]
fn add_hyde_cafe_bay(
    b: &mut Buckets,
    std: &RussianHillStandards,
    span: &StreetSpan,
    cum: &[f64],
    side_sign: f64,
    walk_w: f64,
    cafe_s: f64,
    cafe_idx: usize,
    intervals: &mut SideIntervals,
    surface_at: &dyn Fn(f64, f64) -> f64,
    ground_at: &dyn Fn(f64, f64) -> f64,
    in_building: &dyn Fn(f64, f64) -> bool,
) -> bool {
    let cafe_hw = 3.5; // 7.0 m storefront bay
    if !intervals.frontage_free(cafe_s - cafe_hw - 0.5, cafe_s + cafe_hw + 0.5) {
        return false;
    }
    let (p, t, n) = sample_poly(&span.points, cum, cafe_s);
    // Outward unit normal pointing FROM the building facade TOWARD Hyde Street
    let out_nx = -n[0] * side_sign;
    let out_nz = -n[1] * side_sign;
    let back_lat = side_sign * (span.half_width + walk_w);
    let fx = p[0] + n[0] * back_lat;
    let fz = p[1] + n[1] * back_lat;

    // Require an actual building behind the facade edge and clear sidewalk immediately in front
    let probe_x = p[0] + n[0] * side_sign * (span.half_width + walk_w + 1.6);
    let probe_z = p[1] + n[1] * side_sign * (span.half_width + walk_w + 1.6);
    let front_check_x = fx + out_nx * 0.45;
    let front_check_z = fz + out_nz * 0.45;
    if !in_building(probe_x, probe_z) || in_building(front_check_x, front_check_z) {
        return false;
    }

    let charcoal_awning = srgb_hex(0x282b30);
    let stripe_cream = srgb_hex(0xe5decb);
    let stripe_accent = if (cafe_idx & 2) == 0 { srgb_hex(0x7e242b) } else { srgb_hex(0x1f4b34) };
    let iron_dark = srgb_hex(0x232528);
    let brick_plinth = srgb_hex(0x7c4335);
    let cedar_wood = srgb_hex(0x7c5538);
    let soil_dark = srgb_hex(0x3a2e25);
    let warm_board = srgb_hex(0x2a2d30);

    let ys_a = surface_at(fx - t[0] * cafe_hw, fz - t[1] * cafe_hw);
    let ys_b = surface_at(fx + t[0] * cafe_hw, fz + t[1] * cafe_hw);
    let ys_mid = surface_at(fx, fz);
    let yg_min = ground_at(fx, fz).min(ys_a).min(ys_b);

    // 1) Grounded brick storefront knee-wall plinth anchored along `back_lat` (extends <= 0.18 m into walk)
    let plinth_h = 0.68;
    push_sloped_block(
        &mut b.brick,
        [fx - t[0] * cafe_hw - out_nx * 0.08, fz - t[1] * cafe_hw - out_nz * 0.08],
        [fx - t[0] * cafe_hw + out_nx * 0.18, fz - t[1] * cafe_hw + out_nz * 0.18],
        [fx + t[0] * cafe_hw - out_nx * 0.08, fz + t[1] * cafe_hw - out_nz * 0.08],
        [fx + t[0] * cafe_hw + out_nx * 0.18, fz + t[1] * cafe_hw + out_nz * 0.18],
        yg_min - WALL_EMBED_M,
        yg_min - WALL_EMBED_M,
        ys_a + plinth_h,
        ys_a + plinth_h,
        ys_b + plinth_h,
        ys_b + plinth_h,
        srgb_hex(0x9a9488),
        brick_plinth,
        None,
    );

    let awn_y_wall = ys_mid.max(ys_a).max(ys_b) + 3.22;

    // 1b) Recessed storefront transom bar, vertical mullions, commercial fascia signboard & blade sign
    let trim_bronze = srgb_hex(0x23262b);
    let sign_field = match cafe_idx % 4 {
        0 => srgb_hex(0x222830),
        1 => srgb_hex(0x1f3a2c),
        2 => srgb_hex(0x522126),
        _ => srgb_hex(0x202e3e),
    };
    let sign_letter = srgb_hex(0xe2d8c0);
    let y_win_lo = ys_mid + plinth_h;
    let y_transom = awn_y_wall - 0.14;
    if y_transom - y_win_lo > 1.2 {
        // Horizontal storefront sill cap & transom bar anchored to `back_lat` (protrudes <= 0.14 m)
        push_oriented_box(
            &mut b.steel,
            fx + out_nx * 0.03,
            fz + out_nz * 0.03,
            t[0],
            t[1],
            out_nx,
            out_nz,
            cafe_hw,
            0.09,
            y_transom - 0.08,
            y_transom + 0.02,
            trim_bronze,
            trim_bronze,
            None,
        );
        for mu in [-0.96, -0.34, 0.34, 0.96] {
            let mx = fx + t[0] * (cafe_hw * mu) + out_nx * 0.02;
            let mz = fz + t[1] * (cafe_hw * mu) + out_nz * 0.02;
            push_oriented_box(
                &mut b.steel,
                mx,
                mz,
                t[0],
                t[1],
                out_nx,
                out_nz,
                0.045,
                0.07,
                y_win_lo - 0.04,
                y_transom,
                trim_bronze,
                trim_bronze,
                None,
            );
        }
    }
    // Framed matte commercial fascia signboard tucked cleanly above the awning header
    let fascia_y0 = awn_y_wall + 0.05;
    let fascia_y1 = fascia_y0 + 0.46;
    push_oriented_box(
        &mut b.steel,
        fx + out_nx * 0.03,
        fz + out_nz * 0.03,
        t[0],
        t[1],
        out_nx,
        out_nz,
        cafe_hw * 0.94,
        0.075,
        fascia_y0,
        fascia_y1,
        trim_bronze,
        trim_bronze,
        None,
    );
    push_oriented_box(
        &mut b.stucco,
        fx + out_nx * 0.08,
        fz + out_nz * 0.08,
        t[0],
        t[1],
        out_nx,
        out_nz,
        cafe_hw * 0.89,
        0.045,
        fascia_y0 + 0.045,
        fascia_y1 - 0.045,
        sign_field,
        sign_field,
        None,
    );
    for li in 0..3 {
        let u = (-0.52 + li as f64 * 0.52) * cafe_hw;
        let hw = cafe_hw * if li == 1 { 0.24 } else { 0.16 };
        push_oriented_box(
            &mut b.stucco,
            fx + t[0] * u + out_nx * 0.125,
            fz + t[1] * u + out_nz * 0.125,
            t[0],
            t[1],
            out_nx,
            out_nz,
            hw,
            0.014,
            fascia_y0 + 0.16,
            fascia_y1 - 0.16,
            sign_letter,
            sign_letter,
            None,
        );
    }
    // Projecting wrought-iron bracketed corner cafe blade sign (clears >= 3.1 m above walk, inside frontage)
    let bl_u = cafe_hw * if cafe_idx % 2 == 0 { -0.88 } else { 0.88 };
    let bl_proj = 0.58;
    let bl_x = fx + t[0] * bl_u;
    let bl_z = fz + t[1] * bl_u;
    let bl_y0 = awn_y_wall - 0.04;
    let bl_y1 = awn_y_wall + 0.42;
    b.wires.wire_segment([bl_x, bl_y1 + 0.04, bl_z], [bl_x + out_nx * (bl_proj + 0.06), bl_y1 + 0.04, bl_z + out_nz * (bl_proj + 0.06)], 0.018, iron_dark);
    b.wires.wire_segment([bl_x, bl_y0 - 0.06, bl_z], [bl_x + out_nx * (bl_proj * 0.72), bl_y1 + 0.04, bl_z + out_nz * (bl_proj * 0.72)], 0.014, iron_dark);
    push_oriented_box(
        &mut b.steel,
        bl_x + out_nx * (bl_proj * 0.54),
        bl_z + out_nz * (bl_proj * 0.54),
        t[0],
        t[1],
        out_nx,
        out_nz,
        0.028,
        bl_proj * 0.40,
        bl_y0,
        bl_y1,
        sign_field,
        sign_field,
        None,
    );

    // 2) Sloped storefront cafe awning strictly inside the sidewalk frontage zone
    //    (street edge stays >= half_width + walk_w - 1.38 m >= half_width + 1.2 m!)
    let awn_y_edge = awn_y_wall - 0.50;
    let awn_proj = (walk_w * 0.32).clamp(0.95, 1.38).min((walk_w - 1.10).max(0.80));
    let striped = cafe_idx % 2 == 1;
    let n_panels = if striped { 16usize } else { 1usize };
    let span_w = 2.0 * cafe_hw;
    for pi in 0..n_panels {
        let u0 = -cafe_hw + span_w * (pi as f64 / n_panels as f64);
        let u1 = -cafe_hw + span_w * ((pi + 1) as f64 / n_panels as f64);
        let col = if !striped {
            charcoal_awning
        } else if pi % 2 == 0 {
            stripe_accent
        } else {
            stripe_cream
        };
        let p0_w = [fx + t[0] * u0 - out_nx * 0.06, fz + t[1] * u0 - out_nz * 0.06];
        let p1_w = [fx + t[0] * u1 - out_nx * 0.06, fz + t[1] * u1 - out_nz * 0.06];
        let p0_e = [fx + t[0] * u0 + out_nx * awn_proj, fz + t[1] * u0 + out_nz * awn_proj];
        let p1_e = [fx + t[0] * u1 + out_nx * awn_proj, fz + t[1] * u1 + out_nz * awn_proj];
        push_sloped_block(
            &mut b.stucco,
            p0_w,
            p0_e,
            p1_w,
            p1_e,
            awn_y_edge - 0.05,
            awn_y_edge - 0.05,
            awn_y_wall,
            awn_y_edge,
            awn_y_wall,
            awn_y_edge,
            col,
            shade_rgb(col, 0.86),
            None,
        );
        // Hanging vertical valance flap
        push_sloped_block(
            &mut b.stucco,
            [p0_e[0] - out_nx * 0.035, p0_e[1] - out_nz * 0.035],
            p0_e,
            [p1_e[0] - out_nx * 0.035, p1_e[1] - out_nz * 0.035],
            p1_e,
            awn_y_edge - 0.26,
            awn_y_edge - 0.26,
            awn_y_edge,
            awn_y_edge,
            awn_y_edge,
            awn_y_edge,
            col,
            col,
            None,
        );
    }
    for s in [-0.88, 0.0, 0.88] {
        let sx = fx + t[0] * cafe_hw * s;
        let sz = fz + t[1] * cafe_hw * s;
        b.wires.wire_segment(
            [sx, awn_y_wall - 0.72, sz],
            [sx + out_nx * (awn_proj - 0.08), awn_y_edge - 0.04, sz + out_nz * (awn_proj - 0.08)],
            0.026,
            iron_dark,
        );
    }

    // Warm under-awning storefront practical sconce glow
    b.lights.push(LandmarkLight {
        meshed_lens: false,
        covered_road: false,
        pos: [fx + out_nx * 0.55, awn_y_edge - 0.12, fz + out_nz * 0.55],
        base: [fx + out_nx * 0.55, ys_mid, fz + out_nz * 0.55],
        colour_linear: [1.0, 0.78, 0.46],
        intensity: 110.0,
        range_m: 12.0,
        decay: 2.0,
        angle: 1.25,
        penumbra: 0.55,
        source_lift_m: 0.04,
    });

    // 3) Sidewalk chalkboard A-frame menu sign tucked strictly in the commercial frontage zone
    let af_out = (std.frontage_commercial_m * 0.55).min(0.45);
    let af_x = fx + t[0] * (cafe_hw * 0.72) + out_nx * af_out;
    let af_z = fz + t[1] * (cafe_hw * 0.72) + out_nz * af_out;
    if !in_building(af_x, af_z) {
        let af_y = surface_at(af_x, af_z);
        push_oriented_box(&mut b.wood, af_x, af_z, t[0], t[1], out_nx, out_nz, 0.26, 0.16, af_y - 0.10, af_y + 0.90, cedar_wood, cedar_wood, None);
        push_oriented_box(&mut b.steel, af_x, af_z, t[0], t[1], out_nx, out_nz, 0.21, 0.17, af_y + 0.16, af_y + 0.82, warm_board, warm_board, None);
    }

    intervals.reserve_frontage(cafe_s - cafe_hw - 0.5, cafe_s + cafe_hw + 0.5);
    intervals.cafes.push([cafe_s - cafe_hw, cafe_s + cafe_hw]);

    // 4) Leveled cedar-slat sidewalk parklet / planter rail on alternating cafes ONLY when the
    //    sidewalk fits frontage + default throughway + curb-edge offset + parklet width cleanly
    //    so EVERY parklet vertex sits >= half_width + edge_vertical_offset_m (0.0 m in roadway!).
    let pk_hl = 2.4;
    let pk_hw = 0.42;
    let min_walk_for_parklet = std.frontage_commercial_m + std.throughway_default_m + std.edge_vertical_offset_m + 2.0 * pk_hw + 0.08;
    if cafe_idx % 2 == 0
        && walk_w >= min_walk_for_parklet
        && intervals.curb_free(cafe_s - pk_hl - 0.65, cafe_s + pk_hl + 0.65)
    {
        let pk_lat = side_sign * (span.half_width + std.edge_vertical_offset_m + pk_hw + 0.05);
        let pk_x = p[0] + n[0] * pk_lat;
        let pk_z = p[1] + n[1] * pk_lat;
        if !in_building(pk_x, pk_z) {
            let py_a = surface_at(pk_x - t[0] * pk_hl, pk_z - t[1] * pk_hl);
            let py_b = surface_at(pk_x + t[0] * pk_hl, pk_z + t[1] * pk_hl);
            let py_top = py_a.max(py_b) + 0.18;
            let py_bot = py_a.min(py_b).min(ground_at(pk_x, pk_z)) - PROP_EMBED_M;
            // Leveled deck + steel leveling skirt (zero floating downhill corner on steep Hyde St!)
            push_oriented_box(&mut b.steel, pk_x, pk_z, t[0], t[1], out_nx, out_nz, pk_hl, pk_hw, py_bot, py_top - 0.05, iron_dark, iron_dark, None);
            push_oriented_box(&mut b.wood, pk_x, pk_z, t[0], t[1], out_nx, out_nz, pk_hl + 0.03, pk_hw + 0.03, py_top - 0.05, py_top, cedar_wood, shade_rgb(cedar_wood, 0.84), Some(&mut b.walk_faces));
            // End planter boxes + real GPU-instanced evergreen shrubs rooted in the planter soil
            for end in [-1.0, 1.0] {
                let ex = pk_x + t[0] * end * (pk_hl - 0.34);
                let ez = pk_z + t[1] * end * (pk_hl - 0.34);
                push_oriented_box(&mut b.wood, ex, ez, t[0], t[1], out_nx, out_nz, 0.30, pk_hw, py_top, py_top + 0.68, cedar_wood, shade_rgb(cedar_wood, 0.86), None);
                push_oriented_box(&mut b.planting, ex, ez, t[0], t[1], out_nx, out_nz, 0.24, pk_hw - 0.06, py_top + 0.56, py_top + 0.64, soil_dark, soil_dark, None);
                let ph = hash_xz(ex, ez, 0x504B_4C54);
                b.plants.push(CorridorPlant {
                    kind: PLANT_HILLSIDE_EVERGREEN,
                    pos: [ex, py_top + 0.56, ez],
                    yaw: unit_hash(ph, 8) as f32 * TAU as f32,
                    scale: [0.46, 0.48, 0.46],
                    tint: foliage_tint(ph, 0.02),
                    grad: [0.0, 0.0],
                    seed: (ph & 0xff) as u32,
                    is_hedge: false,
                });
            }
            // Low cedar bench + streetward privacy rail
            let bx = pk_x + out_nx * (pk_hw * 0.35);
            let bz = pk_z + out_nz * (pk_hw * 0.35);
            push_oriented_box(&mut b.wood, bx, bz, t[0], t[1], out_nx, out_nz, pk_hl - 0.72, 0.16, py_top + 0.40, py_top + 0.46, cedar_wood, cedar_wood, None);
            push_oriented_box(&mut b.wood, pk_x + out_nx * (pk_hw - 0.04), pk_z + out_nz * (pk_hw - 0.04), t[0], t[1], out_nx, out_nz, pk_hl - 0.66, 0.04, py_top, py_top + 0.86, cedar_wood, shade_rgb(cedar_wood, 0.82), None);

            intervals.reserve_curb(cafe_s - pk_hl - 0.65, cafe_s + pk_hl + 0.65);
            intervals.parklets.push([cafe_s - pk_hl, cafe_s + pk_hl]);
        }
    }

    true
}

// ---------------------------------------------------------------------------
// 5. Per-Street-Span Steep-Hillside Corridor Details
//    (Grooved Sidewalks, Granite Curbs, Red Paint, Stepped Stairs + Pipe Rails,
//     Stepped Stoops/Retaining Walls/Gates/Fire Escapes, Leveled Garage Aprons,
//     Hydrants, Utility Poles + Wires, Parking Signs, Recology Bins, Street Trees)
// ---------------------------------------------------------------------------

#[allow(clippy::too_many_arguments)]
fn build_steep_street_span(
    b: &mut Buckets,
    report: &mut Report,
    std: &RussianHillStandards,
    span: &StreetSpan,
    surface_at: &dyn Fn(f64, f64) -> f64,
    ground_at: &dyn Fn(f64, f64) -> f64,
    in_building: &dyn Fn(f64, f64) -> bool,
) -> [Option<SideIntervals>; 2] {
    let mut out_intervals: [Option<SideIntervals>; 2] = [None, None];
    if span.points.len() < 2 {
        return out_intervals;
    }
    let cum = cum_lengths(&span.points);
    let total_len = *cum.last().unwrap_or(&0.0);
    let s0 = span.s0.clamp(0.0, total_len);
    let s1 = span.s1.clamp(s0, total_len);
    let usable = s1 - s0;
    if usable < 12.0 {
        return out_intervals;
    }

    let k = eo_data::groundscale::scale();
    let (p_start, _, _) = sample_poly(&span.points, &cum, s0);
    let (p_end, _, _) = sample_poly(&span.points, &cum, s1);
    let avg_grade = ((surface_at(p_end[0], p_end[1]) - surface_at(p_start[0], p_start[1])) / usable).abs();

    let is_hyde = span.street_name == "Hyde Street";
    let is_lombard = span.street_name == "Lombard Street";
    let is_vallejo = span.street_name == "Vallejo Street";
    let is_steep_parking_st = matches!(
        span.street_name.as_str(),
        "Jones Street" | "Filbert Street" | "Green Street" | "Vallejo Street" | "Greenwich Street" | "Taylor Street"
    );

    let granite_col = srgb_hex(0xa29d93);
    let groove_dark = srgb_hex(0x6d6a64);
    let red_curb = srgb_hex(0x642b26); // deeply sun-weathered SF iron-oxide red zone paint (blends with street_pbr)
    let stair_conc = srgb_hex(0xb2aea4);
    let stair_nosing = srgb_hex(0x6f6c66);
    let pipe_galv = srgb_hex(0x90969a);
    let iron_black = srgb_hex(0x202327);
    let brick_stoop = srgb_hex(0x884b3c);
    let stucco_pier = srgb_hex(0xd9d4c8);
    let sage_wall = srgb_hex(0x7c867e);
    let cedar_gate = srgb_hex(0x5b402c);
    let steel_plate = srgb_hex(0x5c6166);
    let terracotta = srgb_hex(0xa8583c);

    // Midpoint between SF DPW 10% rough-finish grade (`sidewalk-steep-rough-finish-sf`) and
    // 30% stepped-sidewalk grade (`sidewalk-stepped-steep-street-sf`) from `CaStandards`.
    let stepped_threshold = 0.5 * (std.steep_rough_grade + std.stepped_grade);

    for (side_idx, side_sign) in [1.0f64, -1.0f64].into_iter().enumerate() {
        let walk_w = span.walks[side_idx];
        if walk_w < 1.6 {
            continue;
        }
        let mut intervals = SideIntervals::from_blocked(&span.blocked_curb[side_idx]);

        let curb_lat = side_sign * span.half_width;
        let edge_lat = side_sign * (span.half_width + std.edge_vertical_offset_m.min(walk_w * 0.25));
        let back_lat = side_sign * (span.half_width + walk_w);
        let frontage_lat = side_sign * (span.half_width + (walk_w - std.frontage_zone_m * 0.65).max(0.9));
        let curb_w = std.curb_height_m; // SF standard 6 in (0.152 m) dressed granite curb top width

        // -----------------------------------------------------------------
        // 1. SF White/Color-Cap Fire Hydrant (curb zone, clear of kerb ramps)
        // -----------------------------------------------------------------
        if !is_lombard {
            let base_hyd = if side_idx == 0 { s0 + 3.2 } else { s1 - 3.2 };
            let dir = if side_idx == 0 { 1.0 } else { -1.0 };
            for attempt in 0..4 {
                let hs = base_hyd + dir * attempt as f64 * 2.5;
                if hs <= s0 + 1.5 || hs >= s1 - 1.5 || !intervals.curb_free(hs - 0.85, hs + 0.85) {
                    continue;
                }
                let (hp, _, hn) = sample_poly(&span.points, &cum, hs);
                let hx = hp[0] + hn[0] * edge_lat;
                let hz = hp[1] + hn[1] * edge_lat;
                if !in_building(hx, hz) {
                    let green_cap = (hash_xz(hx, hz, 0x47D0) & 3) != 0;
                    add_sf_fire_hydrant(b, hx, hz, hn[0] * side_sign, hn[1] * side_sign, surface_at, ground_at, green_cap);
                    intervals.reserve_curb(hs - 0.90, hs + 0.90);
                    intervals.hydrants_s.push(hs);
                    report.hydrants += 1;
                    break;
                }
            }
        }

        // -----------------------------------------------------------------
        // 2. Hyde Street SFMTA Cable Car Stop Signs (`edge_lat` from StreetSpan + CaStandards)
        // -----------------------------------------------------------------
        if is_hyde && usable >= 18.0 {
            let mut stop_candidates = Vec::new();
            stop_candidates.push(if side_idx == 0 { s0 + 5.8 } else { s1 - 5.8 });
            if usable >= 150.0 {
                let mut ms = s0 + 102.0;
                while ms < s1 - 40.0 {
                    stop_candidates.push(ms);
                    ms += 102.0;
                }
            }
            for base_cs in stop_candidates {
                for delta in [0.0, 2.2, -2.2, 4.4, -4.4] {
                    let cs = base_cs + delta;
                    if cs <= s0 + 2.0 || cs >= s1 - 2.0 || !intervals.curb_free(cs - 0.90, cs + 0.90) {
                        continue;
                    }
                    let (sp, st, sn) = sample_poly(&span.points, &cum, cs);
                    let sx = sp[0] + sn[0] * edge_lat;
                    let sz = sp[1] + sn[1] * edge_lat;
                    if !in_building(sx, sz) {
                        add_street_sign(b, std, sx, sz, st[0], st[1], sn[0] * side_sign, sn[1] * side_sign, surface_at, ground_at, SignKind::CableCarStop);
                        intervals.reserve_curb(cs - 0.90, cs + 0.90);
                        intervals.signs_s.push(cs);
                        report.cable_car_stops += 1;
                        break;
                    }
                }
            }
        }

        // -----------------------------------------------------------------
        // 3. Hyde Street Commercial Corner Cafes, Awnings & Sidewalk-Strict Parklets
        // -----------------------------------------------------------------
        if is_hyde && walk_w >= std.frontage_commercial_m + std.throughway_ada_min_m {
            let mut cafe_s = s0 + 8.5;
            let mut cafe_idx = side_idx;
            while cafe_s < s1 - 8.5 {
                let (cp, _, _) = sample_poly(&span.points, &cum, cafe_s);
                if cp[1] >= HYDE_CAFE_MIN_Z * k && cp[1] <= HYDE_CAFE_MAX_Z * k {
                    if add_hyde_cafe_bay(
                        b,
                        std,
                        span,
                        &cum,
                        side_sign,
                        walk_w,
                        cafe_s,
                        cafe_idx,
                        &mut intervals,
                        surface_at,
                        ground_at,
                        in_building,
                    ) {
                        report.cafes += 1;
                        cafe_idx += 1;
                    }
                }
                cafe_s += 18.5;
            }
        }

        // -----------------------------------------------------------------
        // 4. Ultra-Steep Stepped Concrete Sidewalk Stair Flights + Pipe Handrails
        //    (grade >= 0.5 * (steep_rough_grade + stepped_grade) = 20%: Filbert 31.5%, Jones 24%, etc.)
        // -----------------------------------------------------------------
        if !is_lombard && usable >= 20.0 {
            let stair_w = std.stair_width_min_m.min(walk_w * 0.42).max(0.86);
            let half_sw = stair_w * 0.5;
            let stair_lat = side_sign * (span.half_width + (walk_w - half_sw - 0.16).max(half_sw + 0.25));
            let mut st_s = s0 + 5.5;
            while st_s + 7.5 < s1 - 5.5 {
                let flight_len = 6.4;
                let (pa, ta, na) = sample_poly(&span.points, &cum, st_s);
                let (pb, _, nb) = sample_poly(&span.points, &cum, st_s + flight_len);
                let qa = [pa[0] + na[0] * stair_lat, pa[1] + na[1] * stair_lat];
                let qb = [pb[0] + nb[0] * stair_lat, pb[1] + nb[1] * stair_lat];
                let ya = surface_at(qa[0], qa[1]);
                let yb = surface_at(qb[0], qb[1]);
                let grade = ((yb - ya) / flight_len).abs();

                let land_s = if yb > ya { st_s - 0.65 } else { st_s + flight_len + 0.65 };
                let flight_lo = (st_s.min(land_s - 0.62)).max(s0);
                let flight_hi = ((st_s + flight_len).max(land_s + 0.62)).min(s1);

                if grade >= stepped_threshold
                    && intervals.frontage_free(flight_lo - 0.45, flight_hi + 0.45)
                    && !in_building(qa[0], qa[1])
                    && !in_building(qb[0], qb[1])
                {
                    let total_rise = (yb - ya).abs();
                    let n_steps = (total_rise / (std.riser_max_m * 0.90)).ceil().clamp(4.0, 14.0) as usize;
                    let step_run = (flight_len / n_steps as f64).max(std.tread_min_m);
                    let actual_steps = ((flight_len / step_run).floor() as usize).max(3);

                    for k_step in 0..actual_steps {
                        let f0 = k_step as f64 / actual_steps as f64;
                        let f1 = (k_step + 1) as f64 / actual_steps as f64;
                        let fm = 0.5 * (f0 + f1);
                        let sx = qa[0] + (qb[0] - qa[0]) * fm;
                        let sz = qa[1] + (qb[1] - qa[1]) * fm;
                        let y_step_top = ya + (yb - ya) * fm + 0.08;
                        let y_step_bot = y_step_top.min(surface_at(sx, sz)).min(ground_at(sx, sz)) - WALL_EMBED_M;
                        push_oriented_box(
                            &mut b.precast,
                            sx,
                            sz,
                            ta[0],
                            ta[1],
                            na[0],
                            na[1],
                            (flight_len / actual_steps as f64) * 0.52,
                            half_sw,
                            y_step_bot,
                            y_step_top,
                            stair_conc,
                            shade_rgb(stair_conc, 0.88),
                            Some(&mut b.walk_faces),
                        );
                        // High-contrast beveled stair nosing strip on downhill lip
                        let lip_sign = if yb > ya { -1.0 } else { 1.0 };
                        let lx = sx + ta[0] * lip_sign * ((flight_len / actual_steps as f64) * 0.45);
                        let lz = sz + ta[1] * lip_sign * ((flight_len / actual_steps as f64) * 0.45);
                        push_oriented_box(
                            &mut b.precast,
                            lx,
                            lz,
                            ta[0],
                            ta[1],
                            na[0],
                            na[1],
                            0.035,
                            half_sw,
                            y_step_top - 0.025,
                            y_step_top + 0.006,
                            stair_nosing,
                            stair_nosing,
                            None,
                        );
                    }

                    // Level concrete resting landing at downhill foot of stair flight
                    let (pl, tl, nl) = sample_poly(&span.points, &cum, land_s);
                    let lx = pl[0] + nl[0] * stair_lat;
                    let lz = pl[1] + nl[1] * stair_lat;
                    if !in_building(lx, lz) {
                        let ly = surface_at(lx, lz) + 0.05;
                        let ly_bot = ly.min(ground_at(lx, lz)) - WALL_EMBED_M;
                        push_oriented_box(
                            &mut b.precast,
                            lx,
                            lz,
                            tl[0],
                            tl[1],
                            nl[0],
                            nl[1],
                            0.62,
                            half_sw + 0.04,
                            ly_bot,
                            ly,
                            stair_conc,
                            shade_rgb(stair_conc, 0.86),
                            Some(&mut b.walk_faces),
                        );
                    }

                    // Galvanized 2-rail steel pipe handrail along streetward cheek (`CaStandards` handrailHeight)
                    let rail_h = 0.5 * (std.handrail_h_min_m + std.handrail_h_max_m);
                    let r_lat = stair_lat - side_sign * (half_sw + 0.04);
                    let ra = [pa[0] + na[0] * r_lat, pa[1] + na[1] * r_lat];
                    let rb = [pb[0] + nb[0] * r_lat, pb[1] + nb[1] * r_lat];
                    let rya = surface_at(ra[0], ra[1]) + 0.08;
                    let ryb = surface_at(rb[0], rb[1]) + 0.08;
                    b.wires.wire_segment([ra[0], rya + rail_h, ra[1]], [rb[0], ryb + rail_h, rb[1]], 0.042, pipe_galv);
                    b.wires.wire_segment([ra[0], rya + rail_h * 0.52, ra[1]], [rb[0], ryb + rail_h * 0.52, rb[1]], 0.034, pipe_galv);
                    let n_posts = 4usize;
                    for pi in 0..=n_posts {
                        let pf = pi as f64 / n_posts as f64;
                        let px = ra[0] + (rb[0] - ra[0]) * pf;
                        let pz = ra[1] + (rb[1] - ra[1]) * pf;
                        let py = rya + (ryb - rya) * pf;
                        b.wires.wire_segment([px, py - 0.16, pz], [px, py + rail_h, pz], 0.038, pipe_galv);
                        b.steel.lathe(px, pz, &[[0.068, py - 0.06], [0.068, py + 0.02], [0.0, py + 0.02]], 6, pipe_galv, None, None);
                    }
                    intervals.reserve_frontage(flight_lo - 0.45, flight_hi + 0.45);
                    intervals.stairs.push([flight_lo, flight_hi]);
                    report.stair_flights += 1;
                    st_s += 16.5;
                } else {
                    st_s += 8.0;
                }
            }
        }

        // -----------------------------------------------------------------
        // 5. Stepped Victorian/Edwardian Stoops, Retaining Walls, Wrought-Iron
        //    Entry Gates, Planters, Fire Escapes, and Leveled Hillside Garage Aprons
        //    (strictly clear of cafes, stairs, hydrants, and kerb ramps via `SideIntervals`)
        // -----------------------------------------------------------------
        let mut lot_s = s0 + 7.5;
        let lot_pitch = 13.5;
        let mut lot_idx = 0usize;
        while lot_s < s1 - 7.5 {
            let (p, t, n) = sample_poly(&span.points, &cum, lot_s);
            let out_nx = -n[0] * side_sign; // points from frontage toward street
            let out_nz = -n[1] * side_sign;
            let fx = p[0] + n[0] * frontage_lat;
            let fz = p[1] + n[1] * frontage_lat;
            let h = hash_xz(fx, fz, 0x5700 ^ lot_idx as u64);

            // Skip north terrace side of Vallejo St Crest where the classical balustrade stands
            let on_vallejo_balustrade_side = is_vallejo && p[0] >= 360.0 * k && (n[1] * side_sign) < 0.0;

            let probe_bldg_x = p[0] + n[0] * (span.half_width + walk_w + 1.6) * side_sign;
            let probe_bldg_z = p[1] + n[1] * (span.half_width + walk_w + 1.6) * side_sign;
            let has_building = in_building(probe_bldg_x, probe_bldg_z);

            if has_building && !in_building(fx, fz) && !is_lombard && !on_vallejo_balustrade_side {
                let ys_c = surface_at(fx, fz);
                let ys_prev = surface_at(fx - t[0] * 2.2, fz - t[1] * 2.2);
                let ys_next = surface_at(fx + t[0] * 2.2, fz + t[1] * 2.2);
                let local_grade = ((ys_next - ys_prev) / 4.4).abs();
                let y_low = ys_prev.min(ys_next).min(ys_c).min(ground_at(fx, fz));

                let mode = (h as usize) % 3;

                if mode == 0 && !is_hyde {
                    // --- Leveled Hillside Garage Driveway Apron + Flush Checkered Steel Plate (`CaStandards`) ---
                    let cut_half = std.driveway_cut_m * 0.5;
                    let flare = std.driveway_flare_m;
                    let half_drive = cut_half + flare;
                    if intervals.frontage_free(lot_s - half_drive - 0.35, lot_s + half_drive + 0.35)
                        && intervals.curb_free(lot_s - half_drive - 0.35, lot_s + half_drive + 0.35)
                    {
                        let apron_d = std.driveway_apron_depth_m;
                        let cx = p[0] + n[0] * (curb_lat + side_sign * (apron_d * 0.55));
                        let cz = p[1] + n[1] * (curb_lat + side_sign * (apron_d * 0.55));
                        let yc_a = surface_at(cx - t[0] * cut_half, cz - t[1] * cut_half);
                        let yc_b = surface_at(cx + t[0] * cut_half, cz + t[1] * cut_half);
                        let y_apron = 0.5 * (yc_a + yc_b) + std.driveway_lip_m;
                        let y_bot = yc_a.min(yc_b).min(ground_at(cx, cz)) - PROP_EMBED_M;

                        push_oriented_box(
                            &mut b.precast,
                            cx,
                            cz,
                            t[0],
                            t[1],
                            n[0],
                            n[1],
                            cut_half,
                            apron_d * 0.5,
                            y_bot,
                            y_apron,
                            srgb_hex(0xb6b2a8),
                            srgb_hex(0x98948b),
                            Some(&mut b.walk_faces),
                        );
                        for ws in [-1.0, 1.0] {
                            let wx = cx + t[0] * ws * (cut_half + flare * 0.5);
                            let wz = cz + t[1] * ws * (cut_half + flare * 0.5);
                            let wy = surface_at(wx, wz);
                            push_oriented_box(
                                &mut b.precast,
                                wx,
                                wz,
                                t[0],
                                t[1],
                                n[0],
                                n[1],
                                flare * 0.5,
                                apron_d * 0.46,
                                y_bot,
                                0.5 * (wy + y_apron),
                                srgb_hex(0xa8a49a),
                                srgb_hex(0x908c84),
                                None,
                            );
                        }
                        if local_grade >= std.steep_rough_grade * 0.8 {
                            // Centered at +0.20 m behind curb face (half_wid 0.18 -> >= +0.02 m inside walk)
                            let px = p[0] + n[0] * (curb_lat + side_sign * 0.20);
                            let pz = p[1] + n[1] * (curb_lat + side_sign * 0.20);
                            push_oriented_box(
                                &mut b.steel,
                                px,
                                pz,
                                t[0],
                                t[1],
                                n[0],
                                n[1],
                                cut_half * 0.92,
                                0.18,
                                y_apron - 0.04,
                                y_apron + 0.014,
                                steel_plate,
                                shade_rgb(steel_plate, 0.78),
                                None,
                            );
                        }
                        push_oriented_box(
                            &mut b.steel,
                            fx,
                            fz,
                            t[0],
                            t[1],
                            n[0],
                            n[1],
                            cut_half * 0.95,
                            0.085,
                            ys_c - 0.03,
                            ys_c + 0.012,
                            srgb_hex(0x3a3e42),
                            srgb_hex(0x282b2e),
                            None,
                        );
                        // Leveled stepped hillside garage portal grounded to `y_low - WALL_EMBED_M` with zero slope gaps
                        let door_hw = (cut_half * 0.88).clamp(1.12, 1.38);
                        let pier_hw = 0.22;
                        let ys_gl = surface_at(fx - t[0] * (door_hw + pier_hw), fz - t[1] * (door_hw + pier_hw));
                        let ys_gr = surface_at(fx + t[0] * (door_hw + pier_hw), fz + t[1] * (door_hw + pier_hw));
                        let y_portal_bot = y_low.min(ys_gl).min(ys_gr) - WALL_EMBED_M;
                        let y_door_sill = ys_c + 0.016;
                        let door_h = 2.24;
                        let y_door_top = y_door_sill + door_h;
                        let portal_wall_col = match (h >> 3) % 4 {
                            0 => stucco_pier,
                            1 => sage_wall,
                            2 => srgb_hex(0xc8bfb0),
                            _ => srgb_hex(0x9a948a),
                        };
                        let door_col = match (h >> 5) % 4 {
                            0 => srgb_hex(0xd6cfc0), // muted SF coastal cream
                            1 => cedar_gate,          // weathered carriage cedar
                            2 => srgb_hex(0x52626f), // muted coastal slate-blue
                            _ => srgb_hex(0x3b4046), // charcoal carriage steel
                        };
                        let lintel_col = srgb_hex(0xbdb7aa);
                        let jamb_dark = srgb_hex(0x202327);
                        let lite_dark = srgb_hex(0x13171d);

                        // Grounded masonry threshold skirt under the leveled garage sill (seals steep hillside cross-slopes)
                        push_oriented_box(
                            &mut b.concrete,
                            fx - out_nx * 0.02,
                            fz - out_nz * 0.02,
                            t[0],
                            t[1],
                            out_nx,
                            out_nz,
                            door_hw + pier_hw * 1.9,
                            0.14,
                            y_portal_bot,
                            y_door_sill,
                            srgb_hex(0x949088),
                            srgb_hex(0x7c7870),
                            None,
                        );
                        // Flanking dressed cheek piers with stone plinth bases & capitals
                        for ps in [-1.0, 1.0] {
                            let px = fx + t[0] * ps * (door_hw + pier_hw);
                            let pz = fz + t[1] * ps * (door_hw + pier_hw);
                            push_oriented_box(
                                &mut b.stucco,
                                px - out_nx * 0.01,
                                pz - out_nz * 0.01,
                                t[0],
                                t[1],
                                out_nx,
                                out_nz,
                                pier_hw,
                                0.17,
                                y_portal_bot,
                                y_door_top + 0.04,
                                portal_wall_col,
                                shade_rgb(portal_wall_col, 0.90),
                                None,
                            );
                            // Dressed granite base block at sidewalk level
                            push_oriented_box(
                                &mut b.granite,
                                px + out_nx * 0.01,
                                pz + out_nz * 0.01,
                                t[0],
                                t[1],
                                out_nx,
                                out_nz,
                                pier_hw + 0.025,
                                0.18,
                                y_portal_bot,
                                y_door_sill + 0.34,
                                srgb_hex(0x8c8a84),
                                srgb_hex(0x76746f),
                                None,
                            );
                        }
                        // Projecting carved stone lintel & cornice header
                        push_oriented_box(
                            &mut b.stone,
                            fx + out_nx * 0.02,
                            fz + out_nz * 0.02,
                            t[0],
                            t[1],
                            out_nx,
                            out_nz,
                            door_hw + pier_hw * 2.0 + 0.06,
                            0.20,
                            y_door_top + 0.02,
                            y_door_top + 0.24,
                            lintel_col,
                            shade_rgb(lintel_col, 0.88),
                            None,
                        );
                        push_oriented_box(
                            &mut b.stone,
                            fx + out_nx * 0.04,
                            fz + out_nz * 0.04,
                            t[0],
                            t[1],
                            out_nx,
                            out_nz,
                            door_hw + pier_hw * 2.0 + 0.11,
                            0.22,
                            y_door_top + 0.24,
                            y_door_top + 0.32,
                            srgb_hex(0xc8c3b7),
                            shade_rgb(lintel_col, 0.92),
                            None,
                        );
                        // Recessed dark steel portal jamb & head casing
                        push_oriented_box(
                            &mut b.steel,
                            fx - out_nx * 0.03,
                            fz - out_nz * 0.03,
                            t[0],
                            t[1],
                            out_nx,
                            out_nz,
                            door_hw + 0.04,
                            0.11,
                            y_door_sill,
                            y_door_top + 0.03,
                            jamb_dark,
                            jamb_dark,
                            None,
                        );
                        // Recessed 4-section sectional carriage garage door leaf (sits recessed behind pier faces)
                        let use_wood_door = (h >> 5) % 4 == 1;
                        let door_mesh = if use_wood_door { &mut b.wood } else { &mut b.stucco };
                        let sec_h = door_h / 4.0;
                        for si in 0..4 {
                            let sy0 = y_door_sill + si as f64 * sec_h + 0.014;
                            let sy1 = y_door_sill + (si + 1) as f64 * sec_h - 0.014;
                            push_oriented_box(
                                door_mesh,
                                fx + out_nx * 0.045,
                                fz + out_nz * 0.045,
                                t[0],
                                t[1],
                                out_nx,
                                out_nz,
                                door_hw - 0.03,
                                0.032,
                                sy0,
                                sy1,
                                door_col,
                                shade_rgb(door_col, 0.94),
                                None,
                            );
                        }
                        // Upper transom row of 4 dark-recessed carriage door lite panels
                        let lite_y0 = y_door_sill + 3.0 * sec_h + 0.09;
                        let lite_y1 = y_door_top - 0.10;
                        let lite_pitch = (door_hw * 1.84) / 4.0;
                        for li in 0..4 {
                            let lu = -(door_hw * 0.92) + (li as f64 + 0.5) * lite_pitch;
                            push_oriented_box(
                                &mut b.steel,
                                fx + t[0] * lu + out_nx * 0.078,
                                fz + t[1] * lu + out_nz * 0.078,
                                t[0],
                                t[1],
                                out_nx,
                                out_nz,
                                lite_pitch * 0.38,
                                0.014,
                                lite_y0,
                                lite_y1,
                                lite_dark,
                                lite_dark,
                                None,
                            );
                        }
                        // Wrought-iron carriage pull handles on mid panel
                        let handle_y = y_door_sill + 1.12;
                        for hs in [-0.14, 0.14] {
                            let hx = fx + t[0] * hs + out_nx * 0.095;
                            let hz = fz + t[1] * hs + out_nz * 0.095;
                            b.wires.wire_segment([hx, handle_y - 0.11, hz], [hx, handle_y + 0.11, hz], 0.012, iron_black);
                        }
                        intervals.driveways.push([lot_s - half_drive, lot_s + half_drive]);
                        intervals.reserve_frontage(lot_s - half_drive - 0.35, lot_s + half_drive + 0.35);
                        intervals.reserve_curb(lot_s - half_drive - 0.35, lot_s + half_drive + 0.35);
                        intervals.frontage_lots.push([lot_s - half_drive, lot_s + half_drive]);
                        report.driveways += 1;
                    }
                } else if mode == 1 {
                    // --- Stepped Victorian / Edwardian Entry Stoop + Gate Piers + Planters ---
                    let stoop_hw = (std.stair_width_min_m * 0.78).max(0.75);
                    let half_stoop = stoop_hw + 0.18 + 0.44 + 0.28;
                    if intervals.frontage_free(lot_s - half_stoop - 0.25, lot_s + half_stoop + 0.25) {
                        let stoop_rise = (0.58 + unit_hash(h, 8) * 0.32).min(0.90);
                        let n_risers = (stoop_rise / std.riser_max_m).ceil().clamp(3.0, 5.0) as usize;
                        let riser_h = stoop_rise / n_risers as f64;
                        let max_depth = (walk_w - std.throughway_ada_min_m - 0.55).max(0.75);
                        let tread_d = (std.tread_min_m * 1.12).min(max_depth / n_risers as f64);
                        let use_brick = (h & 4) != 0;

                        for ri in 0..n_risers {
                            let depth_out = (n_risers - 1 - ri) as f64 * tread_d;
                            let sx = fx + out_nx * depth_out;
                            let sz = fz + out_nz * depth_out;
                            let ty = ys_c + (ri + 1) as f64 * riser_h;
                            let m_target = if use_brick { &mut b.brick } else { &mut b.precast };
                            let col = if use_brick { brick_stoop } else { stair_conc };
                            push_oriented_box(
                                m_target,
                                sx,
                                sz,
                                t[0],
                                t[1],
                                out_nx,
                                out_nz,
                                stoop_hw,
                                tread_d * 0.54,
                                y_low - WALL_EMBED_M,
                                ty,
                                col,
                                shade_rgb(col, 0.86),
                                Some(&mut b.walk_faces),
                            );
                        }

                        let rail_h = std.handrail_h_max_m;
                        for ps in [-1.0, 1.0] {
                            let pier_x = fx + t[0] * ps * (stoop_hw + 0.18) + out_nx * ((n_risers as f64) * tread_d * 0.55);
                            let pier_z = fz + t[1] * ps * (stoop_hw + 0.18) + out_nz * ((n_risers as f64) * tread_d * 0.55);
                            let pier_top = ys_c + stoop_rise + 0.52;
                            push_oriented_box(
                                &mut b.stucco,
                                pier_x,
                                pier_z,
                                t[0],
                                t[1],
                                out_nx,
                                out_nz,
                                0.18,
                                0.18,
                                y_low - WALL_EMBED_M,
                                pier_top,
                                stucco_pier,
                                shade_rgb(stucco_pier, 0.90),
                                None,
                            );
                            push_oriented_box(
                                &mut b.stone,
                                pier_x,
                                pier_z,
                                t[0],
                                t[1],
                                out_nx,
                                out_nz,
                                0.22,
                                0.22,
                                pier_top,
                                pier_top + 0.08,
                                srgb_hex(0xc4bfb3),
                                srgb_hex(0xaba69a),
                                None,
                            );
                            let r0 = [fx + t[0] * ps * (stoop_hw + 0.05) + out_nx * (n_risers as f64 * tread_d), ys_c + rail_h, fz + t[1] * ps * (stoop_hw + 0.05) + out_nz * (n_risers as f64 * tread_d)];
                            let r1 = [fx + t[0] * ps * (stoop_hw + 0.05), ys_c + stoop_rise + rail_h, fz + t[1] * ps * (stoop_hw + 0.05)];
                            b.wires.wire_segment(r0, r1, 0.032, iron_black);
                            b.wires.wire_segment([r0[0], ys_c - 0.10, r0[2]], r0, 0.028, iron_black);

                            let pl_x = pier_x + t[0] * ps * 0.44;
                            let pl_z = pier_z + t[1] * ps * 0.44;
                            let pl_y = surface_at(pl_x, pl_z);
                            let pot_c = if (h & 8) != 0 { terracotta } else { srgb_hex(0x363b3e) };
                            b.brick.lathe(
                                pl_x,
                                pl_z,
                                &[[0.16, pl_y - 0.14], [0.22, pl_y + 0.42], [0.24, pl_y + 0.48], [0.0, pl_y + 0.46]],
                                10,
                                pot_c,
                                None,
                                None,
                            );
                            let ph = hash_xz(pl_x, pl_z, 0x504F_5431);
                            b.plants.push(CorridorPlant {
                                kind: if (ph & 1) == 0 { PLANT_HILLSIDE_PERENNIAL } else { PLANT_HYDRANGEA_ROSE },
                                pos: [pl_x, pl_y + 0.38, pl_z],
                                yaw: unit_hash(ph, 12) as f32 * TAU as f32,
                                scale: [0.38, 0.44, 0.38],
                                tint: foliage_tint(ph, 0.0),
                                grad: [0.0, 0.0],
                                seed: (ph & 0xff) as u32,
                                is_hedge: false,
                            });
                        }

                        let gate_y0 = ys_c + stoop_rise;
                        let gate_y1 = gate_y0 + 1.38;
                        b.wires.wire_segment([fx - t[0] * stoop_hw, gate_y1, fz - t[1] * stoop_hw], [fx + t[0] * stoop_hw, gate_y1, fz + t[1] * stoop_hw], 0.026, iron_black);
                        b.wires.wire_segment([fx - t[0] * stoop_hw, gate_y0 + 0.14, fz - t[1] * stoop_hw], [fx + t[0] * stoop_hw, gate_y0 + 0.14, fz + t[1] * stoop_hw], 0.022, iron_black);
                        for pk in 0..7 {
                            let pf = (pk as f64 / 6.0) * 2.0 - 1.0;
                            let gx = fx + t[0] * stoop_hw * pf;
                            let gz = fz + t[1] * stoop_hw * pf;
                            b.wires.wire_segment([gx, gate_y0 + 0.08, gz], [gx, gate_y1 + 0.05, gz], 0.015, iron_black);
                        }
                        intervals.reserve_frontage(lot_s - half_stoop - 0.25, lot_s + half_stoop + 0.25);
                        intervals.frontage_lots.push([lot_s - half_stoop, lot_s + half_stoop]);
                        report.stoops += 1;
                    }
                } else {
                    // --- Stepped Retaining Plinth Wall + Hedge/Wood Gate + Upper Wrought-Iron Fire Escape ---
                    let rw_hl = 2.4;
                    let has_bins = (h & 64) != 0;
                    let rw_lo = lot_s - rw_hl - 0.25;
                    let rw_hi = lot_s + rw_hl + if has_bins { 1.55 } else { 0.25 };
                    if intervals.frontage_free(rw_lo, rw_hi) {
                        let rw_h = (std.fence_max_m + 0.28).min(std.retaining_encroach_max_m);
                        let wall_col = match (h >> 4) % 3 {
                            0 => sage_wall,
                            1 => stucco_pier,
                            _ => brick_stoop,
                        };
                        let rw_mesh = if (h >> 4) % 3 == 2 { &mut b.brick } else { &mut b.stucco };
                        push_oriented_box(
                            rw_mesh,
                            fx,
                            fz,
                            t[0],
                            t[1],
                            out_nx,
                            out_nz,
                            rw_hl,
                            0.18,
                            y_low - WALL_EMBED_M,
                            ys_c + rw_h,
                            srgb_hex(0xb8b3a8),
                            wall_col,
                            None,
                        );
                        if (h & 16) == 0 {
                            // Real GPU-instanced trimmed evergreen boxwood hedge atop retaining wall
                            let n_seg = 5usize;
                            let span_l = (rw_hl - 0.16) * 2.0;
                            let seg_step = span_l / n_seg as f64;
                            let yaw_w = t[0].atan2(t[1]) as f32;
                            for hi in 0..n_seg {
                                let u = -(rw_hl - 0.16) + (hi as f64 + 0.5) * seg_step;
                                let hx = fx - out_nx * 0.24 + t[0] * u;
                                let hz = fz - out_nz * 0.24 + t[1] * u;
                                let hh = hash_xz(hx, hz, 0x5257_4847);
                                b.plants.push(CorridorPlant {
                                    kind: PLANT_HEDGE_BOXWOOD_SEG,
                                    pos: [hx, ys_c + rw_h - PLANT_ROOT_BURIAL_M, hz],
                                    yaw: yaw_w,
                                    scale: [1.02, 1.25, ((seg_step + 0.14) / 0.92) as f32],
                                    tint: foliage_tint(hh, 0.02),
                                    grad: surface_grad(surface_at, hx, hz),
                                    seed: (hh & 0xff) as u32,
                                    is_hedge: true,
                                });
                            }
                        } else {
                            push_oriented_box(
                                &mut b.wood,
                                fx,
                                fz,
                                t[0],
                                t[1],
                                out_nx,
                                out_nz,
                                rw_hl - 0.08,
                                0.05,
                                ys_c + rw_h,
                                ys_c + rw_h + 0.56,
                                cedar_gate,
                                cedar_gate,
                                None,
                            );
                        }

                        if (h & 32) != 0 {
                            let fe_proj = 0.86;
                            let fe_hw = 1.32;
                            for level in 0..2 {
                                let fy = ys_c + 4.3 + level as f64 * 3.25;
                                let cx = fx + out_nx * (fe_proj * 0.5);
                                let cz = fz + out_nz * (fe_proj * 0.5);
                                // Slatted perimeter iron balcony frame
                                push_oriented_box(
                                    &mut b.steel,
                                    cx,
                                    cz,
                                    t[0],
                                    t[1],
                                    out_nx,
                                    out_nz,
                                    fe_hw,
                                    fe_proj * 0.5,
                                    fy - 0.065,
                                    fy,
                                    iron_black,
                                    iron_black,
                                    None,
                                );
                                // Three angled iron knee-brackets anchoring balcony into the facade wall
                                for bs in [-0.82, 0.0, 0.82] {
                                    let bx = fx + t[0] * (fe_hw * bs);
                                    let bz = fz + t[1] * (fe_hw * bs);
                                    b.wires.wire_segment(
                                        [bx, fy - 0.58, bz],
                                        [bx + out_nx * (fe_proj - 0.04), fy - 0.05, bz + out_nz * (fe_proj - 0.04)],
                                        0.022,
                                        iron_black,
                                    );
                                }
                                // Top, mid, and toe horizontal wrought-iron guard rails (front + both end returns)
                                for (rh, r_rad) in [(0.98, 0.025), (0.52, 0.016), (0.09, 0.016)] {
                                    let fl = [fx - t[0] * fe_hw + out_nx * fe_proj, fy + rh, fz - t[1] * fe_hw + out_nz * fe_proj];
                                    let fr = [fx + t[0] * fe_hw + out_nx * fe_proj, fy + rh, fz + t[1] * fe_hw + out_nz * fe_proj];
                                    let bl = [fx - t[0] * fe_hw, fy + rh, fz - t[1] * fe_hw];
                                    let br = [fx + t[0] * fe_hw, fy + rh, fz + t[1] * fe_hw];
                                    b.wires.wire_segment(fl, fr, r_rad, iron_black);
                                    b.wires.wire_segment(bl, fl, r_rad, iron_black);
                                    b.wires.wire_segment(br, fr, r_rad, iron_black);
                                }
                                // Front & side-return vertical iron pickets
                                let fl0 = [fx - t[0] * fe_hw + out_nx * fe_proj, fy, fz - t[1] * fe_hw + out_nz * fe_proj];
                                let fr0 = [fx + t[0] * fe_hw + out_nx * fe_proj, fy, fz + t[1] * fe_hw + out_nz * fe_proj];
                                for pk in 0..=10 {
                                    let pf = pk as f64 / 10.0;
                                    let px = fl0[0] + (fr0[0] - fl0[0]) * pf;
                                    let pz = fl0[2] + (fr0[2] - fl0[2]) * pf;
                                    b.wires.wire_segment([px, fy, pz], [px, fy + 0.98, pz], 0.014, iron_black);
                                }
                                for end_s in [-1.0, 1.0] {
                                    for sk in 1..=3 {
                                        let sf = sk as f64 / 4.0;
                                        let px = fx + t[0] * (fe_hw * end_s) + out_nx * (fe_proj * sf);
                                        let pz = fz + t[1] * (fe_hw * end_s) + out_nz * (fe_proj * sf);
                                        b.wires.wire_segment([px, fy, pz], [px, fy + 0.98, pz], 0.014, iron_black);
                                    }
                                }
                                if level == 0 {
                                    // Dual angled stair stringers + 7 horizontal tread rungs between landings
                                    let top_y = fy + 3.25;
                                    let p_lo = [fx - t[0] * (fe_hw * 0.56), fy + 0.08, fz - t[1] * (fe_hw * 0.56)];
                                    let p_hi = [fx + t[0] * (fe_hw * 0.56), top_y, fz + t[1] * (fe_hw * 0.56)];
                                    for off in [fe_proj * 0.30, fe_proj * 0.72] {
                                        b.wires.wire_segment(
                                            [p_lo[0] + out_nx * off, p_lo[1], p_lo[2] + out_nz * off],
                                            [p_hi[0] + out_nx * off, p_hi[1], p_hi[2] + out_nz * off],
                                            0.026,
                                            iron_black,
                                        );
                                    }
                                    for ri in 1..=7 {
                                        let rf = ri as f64 / 8.0;
                                        let rx = p_lo[0] + (p_hi[0] - p_lo[0]) * rf;
                                        let ry = p_lo[1] + (p_hi[1] - p_lo[1]) * rf;
                                        let rz = p_lo[2] + (p_hi[2] - p_lo[2]) * rf;
                                        b.wires.wire_segment(
                                            [rx + out_nx * (fe_proj * 0.30), ry, rz + out_nz * (fe_proj * 0.30)],
                                            [rx + out_nx * (fe_proj * 0.72), ry, rz + out_nz * (fe_proj * 0.72)],
                                            0.016,
                                            iron_black,
                                        );
                                    }
                                    // Raised counterweighted drop-ladder suspended >= 2.95 m above sidewalk
                                    let lad_s0 = fe_hw * 0.68;
                                    let lad_s1 = fe_hw * 0.92;
                                    let lad_bot = fy - 1.32;
                                    let lad_top = fy + 1.08;
                                    for ls in [lad_s0, lad_s1] {
                                        let lx = fx + t[0] * ls + out_nx * (fe_proj + 0.04);
                                        let lz = fz + t[1] * ls + out_nz * (fe_proj + 0.04);
                                        b.wires.wire_segment([lx, lad_bot, lz], [lx, lad_top, lz], 0.016, iron_black);
                                    }
                                    for li in 0..8 {
                                        let ly = lad_bot + 0.14 + li as f64 * 0.30;
                                        if ly < lad_top - 0.06 {
                                            b.wires.wire_segment(
                                                [fx + t[0] * lad_s0 + out_nx * (fe_proj + 0.04), ly, fz + t[1] * lad_s0 + out_nz * (fe_proj + 0.04)],
                                                [fx + t[0] * lad_s1 + out_nx * (fe_proj + 0.04), ly, fz + t[1] * lad_s1 + out_nz * (fe_proj + 0.04)],
                                                0.012,
                                                iron_black,
                                            );
                                        }
                                    }
                                }
                            }
                        }

                        if has_bins {
                            let bx = fx + t[0] * (rw_hl + 0.65) + out_nx * 0.36;
                            let bz = fz + t[1] * (rw_hl + 0.65) + out_nz * 0.36;
                            if !in_building(bx, bz) {
                                add_recology_bins(b, bx, bz, t[0], t[1], out_nx, out_nz, surface_at, ground_at, h);
                            }
                        }
                        intervals.reserve_frontage(rw_lo, rw_hi);
                        intervals.frontage_lots.push([rw_lo, rw_hi]);
                    }
                }
            }

            lot_s += lot_pitch;
            lot_idx += 1;
        }

        // -----------------------------------------------------------------
        // 6. Weathered Timber Utility Poles + 3 Yellow Reflectors + Overhead Wires (curb zone)
        // -----------------------------------------------------------------
        if side_idx == 0 && !is_lombard && usable >= 28.0 {
            let pole_pitch = 34.0;
            let mut prev_top: Option<V3> = None;
            let mut ps = s0 + 11.0;
            let mut p_idx = 0usize;
            while ps < s1 - 9.0 {
                let mut placed = None;
                for delta in [0.0, 3.0, -3.0, 5.5, -5.5] {
                    let cand = ps + delta;
                    if cand <= s0 + 5.0 || cand >= s1 - 5.0 || !intervals.curb_free(cand - 1.0, cand + 1.0) {
                        continue;
                    }
                    let (pp, pt, pn) = sample_poly(&span.points, &cum, cand);
                    let px = pp[0] + pn[0] * edge_lat;
                    let pz = pp[1] + pn[1] * edge_lat;
                    if !in_building(px, pz) {
                        placed = Some((cand, px, pz, pt, pn));
                        break;
                    }
                }
                if let Some((cand, px, pz, pt, pn)) = placed {
                    let top = add_utility_pole(
                        b,
                        px,
                        pz,
                        pt[0],
                        pt[1],
                        pn[0] * side_sign,
                        pn[1] * side_sign,
                        surface_at,
                        ground_at,
                        p_idx % 2 == 1,
                    );
                    if let Some(prev) = prev_top {
                        let mid = [0.5 * (prev[0] + top[0]), 0.5 * (prev[1] + top[1]) - 0.42, 0.5 * (prev[2] + top[2])];
                        for lateral_w in [-0.75, 0.0, 0.75] {
                            let ox = pn[0] * lateral_w;
                            let oz = pn[1] * lateral_w;
                            let a = [prev[0] + ox, prev[1], prev[2] + oz];
                            let m = [mid[0] + ox, mid[1], mid[2] + oz];
                            let c = [top[0] + ox, top[1], top[2] + oz];
                            b.wires.wire_segment(a, m, 0.016, iron_black);
                            b.wires.wire_segment(m, c, 0.016, iron_black);
                        }
                    }
                    prev_top = Some(top);
                    intervals.reserve_curb(cand - 1.0, cand + 1.0);
                    intervals.poles_s.push(cand);
                    report.utility_poles += 1;
                    p_idx += 1;
                }
                ps += pole_pitch;
            }
        }

        // -----------------------------------------------------------------
        // 7. "PARK AT 90 DEGREES" + Residential Permit Parking Signs (curb zone)
        // -----------------------------------------------------------------
        if is_steep_parking_st && avg_grade >= std.steep_rough_grade * 0.9 && usable >= 24.0 {
            let base_s = s0 + usable * 0.36;
            for delta in [0.0, 2.5, -2.5, 5.0, -5.0] {
                let sign_s = base_s + delta;
                if sign_s <= s0 + 3.0 || sign_s >= s1 - 3.0 || !intervals.curb_free(sign_s - 0.85, sign_s + 0.85) {
                    continue;
                }
                let (sp, st, sn) = sample_poly(&span.points, &cum, sign_s);
                let sx = sp[0] + sn[0] * edge_lat;
                let sz = sp[1] + sn[1] * edge_lat;
                if !in_building(sx, sz) {
                    add_street_sign(b, std, sx, sz, st[0], st[1], sn[0] * side_sign, sn[1] * side_sign, surface_at, ground_at, SignKind::Park90Deg);
                    intervals.reserve_curb(sign_s - 0.85, sign_s + 0.85);
                    intervals.signs_s.push(sign_s);
                    break;
                }
            }
        }

        // -----------------------------------------------------------------
        // 8. Dressed Granite Curb Caps & Red No-Parking Curb Paint
        //    (emitted AFTER driveways/ramps are finalized so zero curb cap ever cuts across a
        //     driveway apron or kerb ramp; inset +16 mm behind street curb plane so zero coplanar
        //     Z-fighting occurs against `eo-street`'s vertical curb face!)
        //    Note: Real high-detail Arbor street trees in brick basins already line Russian Hill,
        //    so we emit zero faceted procedural tree crowns here.
        // -----------------------------------------------------------------
        if !is_lombard && (is_hyde || avg_grade >= std.steep_rough_grade * 0.75) {
            // Pull straight granite curb caps cleanly back from curved intersection corner returns
            // (and pad kerb-ramp clearances) so zero red/granite cap ever protrudes onto cross-street asphalt.
            let corner_setback = 4.2;
            let cap_s0 = s0 + corner_setback;
            let cap_s1 = s1 - corner_setback;
            let cap_usable = cap_s1 - cap_s0;
            if cap_usable >= 1.5 {
                let step = 1.5;
                let n_curb = (cap_usable / step).ceil().max(1.0) as usize;
                let ds = cap_usable / n_curb as f64;
                let curb_face_inset = 0.016;
                for ci in 0..n_curb {
                    let cs0 = cap_s0 + ci as f64 * ds;
                    let cs1 = cs0 + ds;
                    if intervals_overlap(&intervals.driveways, cs0 - 0.15, cs1 + 0.15)
                        || intervals_overlap(&intervals.ramps, cs0 - 0.45, cs1 + 0.45)
                    {
                        continue;
                    }
                    let cs_mid = 0.5 * (cs0 + cs1);
                    let (pa, _, na) = sample_poly(&span.points, &cum, cs0);
                    let (pb, _, nb) = sample_poly(&span.points, &cum, cs1);
                    let lat_in = curb_lat + side_sign * curb_face_inset;
                    let lat_out = curb_lat + side_sign * (curb_w + curb_face_inset);
                    let inner_a = [pa[0] + na[0] * lat_in, pa[1] + na[1] * lat_in];
                    let outer_a = [pa[0] + na[0] * lat_out, pa[1] + na[1] * lat_out];
                    let inner_b = [pb[0] + nb[0] * lat_in, pb[1] + nb[1] * lat_in];
                    let outer_b = [pb[0] + nb[0] * lat_out, pb[1] + nb[1] * lat_out];
                    if in_building(outer_a[0], outer_a[1]) || in_building(outer_b[0], outer_b[1]) {
                        continue;
                    }
                    let ya = surface_at(outer_a[0], outer_a[1]);
                    let yb = surface_at(outer_b[0], outer_b[1]);
                    let y_bot_a = ya.min(ground_at(inner_a[0], inner_a[1])) - PROP_EMBED_M;
                    let y_bot_b = yb.min(ground_at(inner_b[0], inner_b[1])) - PROP_EMBED_M;

                    let dist_end = (cs0 - cap_s0).min(cap_s1 - cs1);
                    let near_hyd = intervals.hydrants_s.iter().any(|&hs| (cs_mid - hs).abs() <= std.no_parking_hydrant_m * 0.5);
                    let is_red_zone = dist_end < (std.no_parking_hydrant_m * 0.55) || near_hyd;
                    let top_c = if is_red_zone { red_curb } else { granite_col };
                    let side_c = if is_red_zone { shade_rgb(red_curb, 0.85) } else { shade_rgb(granite_col, 0.86) };

                    push_sloped_block(
                        &mut b.granite,
                        inner_a,
                        outer_a,
                        inner_b,
                        outer_b,
                        y_bot_a,
                        y_bot_b,
                        ya + 0.012,
                        ya + 0.012,
                        yb + 0.012,
                        yb + 0.012,
                        top_c,
                        side_c,
                        None,
                    );
                    intervals.curb_caps.push([cs0, cs1]);
                }
            }
        }

        // -----------------------------------------------------------------
        // 10. Steep-Grade Grooved Concrete Sidewalk Traction Bands (grade >= 10%)
        //     (skips driveways, stepped sidewalk stair flights, and Lombard's
        //     brick switchback block cleanly!)
        // -----------------------------------------------------------------
        if !is_lombard {
            let groove_pitch = std.scoring_grid_m; // 3 ft = 0.914 m (`sidewalk-scoring-grid-sf`)
            let mut s_cur = s0 + 1.2;
            let mut idx_g = 0usize;
            while s_cur < s1 - 1.2 {
                if !intervals_overlap(&intervals.driveways, s_cur - 0.2, s_cur + 0.2)
                    && !intervals_overlap(&intervals.stairs, s_cur - 0.2, s_cur + 0.2)
                {
                    let (p0, t0, n0) = sample_poly(&span.points, &cum, s_cur);
                    let (p1, _, _) = sample_poly(&span.points, &cum, (s_cur + groove_pitch).min(s1));
                    let local_grade = ((surface_at(p1[0], p1[1]) - surface_at(p0[0], p0[1])) / groove_pitch).abs();

                    if local_grade >= std.steep_rough_grade {
                        let lat_in = curb_lat + side_sign * 0.20;
                        let lat_out = back_lat - side_sign * 0.25;
                        let q0 = [p0[0] + n0[0] * lat_in, p0[1] + n0[1] * lat_in];
                        let q1 = [p0[0] + n0[0] * lat_out, p0[1] + n0[1] * lat_out];
                        if !in_building(q1[0], q1[1]) {
                            let is_exp = idx_g % 10 == 0; // ~9.144 m (`sidewalk-transverse-joint-sf`)
                            let gw = if is_exp { 0.042 } else { 0.022 };
                            let y_in = surface_at(q0[0], q0[1]) + 0.014;
                            let y_out = surface_at(q1[0], q1[1]) + 0.014;
                            let col = if is_exp { shade_rgb(groove_dark, 0.72) } else { groove_dark };
                            push_flat_strip(
                                &mut b.precast,
                                [q0[0] - t0[0] * gw, y_in, q0[1] - t0[1] * gw],
                                [q1[0] - t0[0] * gw, y_out, q1[1] - t0[1] * gw],
                                [q0[0] + t0[0] * gw, y_in, q0[1] + t0[1] * gw],
                                [q1[0] + t0[0] * gw, y_out, q1[1] + t0[1] * gw],
                                col,
                            );
                        }
                    }
                }
                s_cur += groove_pitch;
                idx_g += 1;
            }
        }

        out_intervals[side_idx] = Some(intervals);
    }
    out_intervals
}

// ---------------------------------------------------------------------------
// On-disk startup cache (`<cache>/russian-hill-detail/<key>.eorh`)
// ---------------------------------------------------------------------------

#[derive(Serialize, Deserialize)]
struct CachedFrozen {
    name: String,
    positions: Vec<f32>,
    normals: Vec<f32>,
    colors: Vec<f32>,
    indices: Vec<u32>,
    axes: Option<Vec<f32>>,
    dirs: Option<Vec<f32>>,
    radii: Option<Vec<f32>>,
    min_y: f64,
    max_y: f64,
}

impl From<&Frozen> for CachedFrozen {
    fn from(f: &Frozen) -> Self {
        Self {
            name: f.name.clone(),
            positions: f.positions.clone(),
            normals: f.normals.clone(),
            colors: f.colors.clone(),
            indices: f.indices.clone(),
            axes: f.axes.clone(),
            dirs: f.dirs.clone(),
            radii: f.radii.clone(),
            min_y: f.min_y,
            max_y: f.max_y,
        }
    }
}

impl From<CachedFrozen> for Frozen {
    fn from(c: CachedFrozen) -> Self {
        Self {
            name: c.name,
            positions: c.positions,
            normals: c.normals,
            colors: c.colors,
            indices: c.indices,
            axes: c.axes,
            dirs: c.dirs,
            radii: c.radii,
            min_y: c.min_y,
            max_y: c.max_y,
            ..Default::default()
        }
    }
}

#[derive(Serialize, Deserialize)]
struct CachedMaterial {
    roughness: f64,
    metalness: f64,
    env_class: String,
    surface: Option<String>,
    draw: Option<String>,
    wire: bool,
    surface_options: Option<serde_json::Value>,
}

impl From<&Material> for CachedMaterial {
    fn from(m: &Material) -> Self {
        Self {
            roughness: m.roughness,
            metalness: m.metalness,
            env_class: m.env_class.clone(),
            surface: m.surface.clone(),
            draw: m.draw.clone(),
            wire: m.wire,
            surface_options: m.surface_options.clone(),
        }
    }
}

impl From<CachedMaterial> for Material {
    fn from(m: CachedMaterial) -> Self {
        Self {
            roughness: m.roughness,
            metalness: m.metalness,
            env_class: m.env_class,
            surface: m.surface,
            draw: m.draw,
            wire: m.wire,
            surface_options: m.surface_options,
        }
    }
}

#[derive(Serialize, Deserialize)]
struct CachedDraw {
    key: String,
    material: CachedMaterial,
    mesh: CachedFrozen,
}

#[derive(Serialize, Deserialize)]
struct CachedStructure {
    name: String,
    cast: bool,
    footway: bool,
    kit: Option<String>,
    material: CachedMaterial,
    mesh: CachedFrozen,
}

#[derive(Serialize, Deserialize)]
struct CachedLight {
    meshed_lens: bool,
    covered_road: bool,
    pos: [f64; 3],
    base: [f64; 3],
    colour_linear: [f32; 3],
    intensity: f32,
    range_m: f32,
    decay: f32,
    angle: f32,
    penumbra: f32,
    source_lift_m: f32,
}

#[derive(Serialize, Deserialize)]
struct CacheBlob {
    anchor: [f64; 2],
    box_min: [f32; 3],
    box_max: [f32; 3],
    draws: Vec<CachedDraw>,
    structures: Vec<CachedStructure>,
    lights: Vec<CachedLight>,
    walk_faces: Vec<[[f32; 3]; 3]>,
    #[serde(default)]
    plants: Vec<CorridorPlant>,
    report: Report,
}

fn cache_key(
    spans: &[StreetSpan],
    surface_at: &dyn Fn(f64, f64) -> f64,
    ground_at: &dyn Fn(f64, f64) -> f64,
    switchback_active: bool,
) -> String {
    let mut h = Sha256::new();
    h.update(CACHE_MAGIC);
    h.update(CACHE_FORMAT.to_le_bytes());
    h.update(SOURCE_BYTES);
    h.update([u8::from(switchback_active)]);
    let s = eo_data::groundscale::scale();
    h.update(s.to_bits().to_le_bytes());
    h.update((spans.len() as u64).to_le_bytes());
    for sp in spans {
        h.update(sp.street_name.as_bytes());
        h.update(sp.half_width.to_bits().to_le_bytes());
        h.update(sp.walks[0].to_bits().to_le_bytes());
        h.update(sp.walks[1].to_bits().to_le_bytes());
        h.update(sp.s0.to_bits().to_le_bytes());
        h.update(sp.s1.to_bits().to_le_bytes());
        if let Some(p) = sp.points.first() {
            h.update(((p[0] * 10.0).round() as i64).to_le_bytes());
            h.update(((p[1] * 10.0).round() as i64).to_le_bytes());
        }
        if let Some(p) = sp.points.last() {
            h.update(((p[0] * 10.0).round() as i64).to_le_bytes());
            h.update(((p[1] * 10.0).round() as i64).to_le_bytes());
        }
        for side in 0..2 {
            h.update((sp.blocked_curb[side].len() as u64).to_le_bytes());
            for &[a, b] in &sp.blocked_curb[side] {
                h.update(((a * 100.0).round() as i64).to_le_bytes());
                h.update(((b * 100.0).round() as i64).to_le_bytes());
            }
        }
    }
    // Probe a 4x4 grid across Russian Hill so any ground/surface change invalidates automatically
    for ix in 0..4 {
        for iz in 0..4 {
            let x = (RH_MIN_X + (RH_MAX_X - RH_MIN_X) * (ix as f64 + 0.5) / 4.0) * s;
            let z = (RH_MIN_Z + (RH_MAX_Z - RH_MIN_Z) * (iz as f64 + 0.5) / 4.0) * s;
            let ys = (surface_at(x, z) * 100.0).round() as i64;
            let yg = (ground_at(x, z) * 100.0).round() as i64;
            h.update(ys.to_le_bytes());
            h.update(yg.to_le_bytes());
        }
    }
    let dig = h.finalize();
    dig[..12].iter().map(|b| format!("{b:02x}")).collect()
}

fn cache_path(cache_root: &Path, key: &str) -> PathBuf {
    cache_root.join(CACHE_DIR).join(format!("{key}.eorh"))
}

fn try_read_cache(path: &Path) -> Option<BuiltRussianHill> {
    let bytes = std::fs::read(path).ok()?;
    if bytes.len() < 40 || &bytes[0..8] != CACHE_MAGIC {
        return None;
    }
    let stored_sha = &bytes[8..40];
    let payload = &bytes[40..];
    let mut h = Sha256::new();
    h.update(payload);
    if h.finalize().as_slice() != stored_sha {
        return None;
    }
    let mut dec = flate2::read::GzDecoder::new(payload);
    let mut json_bytes = Vec::new();
    dec.read_to_end(&mut json_bytes).ok()?;
    let blob: CacheBlob = serde_json::from_slice(&json_bytes).ok()?;

    let draws: Vec<Draw> = blob
        .draws
        .into_iter()
        .map(|d| Draw { key: d.key, role: Role::Near, material: d.material.into(), mesh: d.mesh.into() })
        .collect();
    let landmarks = if draws.is_empty() {
        Vec::new()
    } else {
        vec![Landmark {
            id: "russian-hill-detail".into(),
            name: "Russian Hill steep streetscape and hillside detail".into(),
            version: "eo-native-russian-hill-detail-v1".into(),
            anchor: blob.anchor,
            box_min: blob.box_min,
            box_max: blob.box_max,
            draws,
            colliders: Vec::new(),
            stats: serde_json::json!({ "triangles": blob.report.triangles, "wire_triangles": blob.report.wire_triangles, "cached": true }),
            build_ms: 0.0,
        }]
    };
    let structures = blob
        .structures
        .into_iter()
        .map(|s| Structure { name: s.name, cast: s.cast, footway: s.footway, kit: s.kit, material: s.material.into(), mesh: s.mesh.into() })
        .collect();
    let lights = blob
        .lights
        .into_iter()
        .map(|l| LandmarkLight {
            meshed_lens: l.meshed_lens,
            covered_road: l.covered_road,
            pos: l.pos,
            base: l.base,
            colour_linear: l.colour_linear,
            intensity: l.intensity,
            range_m: l.range_m,
            decay: l.decay,
            angle: l.angle,
            penumbra: l.penumbra,
            source_lift_m: l.source_lift_m,
        })
        .collect();
    let mut report = blob.report;
    report.from_cache = true;
    Some(BuiltRussianHill { landmarks, structures, lights, walk_faces: blob.walk_faces, plants: blob.plants, report })
}

fn write_cache(path: &Path, built: &BuiltRussianHill) -> Result<()> {
    let (anchor, box_min, box_max, draws) = if let Some(lm) = built.landmarks.first() {
        (
            lm.anchor,
            lm.box_min,
            lm.box_max,
            lm.draws
                .iter()
                .map(|d| CachedDraw { key: d.key.clone(), material: (&d.material).into(), mesh: (&d.mesh).into() })
                .collect(),
        )
    } else {
        ([0.0, 0.0], [0.0; 3], [0.0; 3], Vec::new())
    };
    let blob = CacheBlob {
        anchor,
        box_min,
        box_max,
        draws,
        structures: built
            .structures
            .iter()
            .map(|s| CachedStructure {
                name: s.name.clone(),
                cast: s.cast,
                footway: s.footway,
                kit: s.kit.clone(),
                material: (&s.material).into(),
                mesh: (&s.mesh).into(),
            })
            .collect(),
        lights: built
            .lights
            .iter()
            .map(|l| CachedLight {
                meshed_lens: l.meshed_lens,
                covered_road: l.covered_road,
                pos: l.pos,
                base: l.base,
                colour_linear: l.colour_linear,
                intensity: l.intensity,
                range_m: l.range_m,
                decay: l.decay,
                angle: l.angle,
                penumbra: l.penumbra,
                source_lift_m: l.source_lift_m,
            })
            .collect(),
        walk_faces: built.walk_faces.clone(),
        plants: built.plants.clone(),
        report: built.report.clone(),
    };
    let json_bytes = serde_json::to_vec(&blob).context("serializing russian-hill-detail cache")?;
    let mut enc = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::fast());
    std::io::Write::write_all(&mut enc, &json_bytes)?;
    let gz = enc.finish()?;

    let mut sha = Sha256::new();
    sha.update(&gz);
    let dig = sha.finalize();

    let mut out = Vec::with_capacity(40 + gz.len());
    out.extend_from_slice(CACHE_MAGIC);
    out.extend_from_slice(&dig);
    out.extend_from_slice(&gz);

    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let tmp = path.with_extension(format!("tmp.{}", std::process::id()));
    std::fs::write(&tmp, &out)?;
    std::fs::rename(&tmp, path)?;
    Ok(())
}

// ---------------------------------------------------------------------------
// Public build entry point
// ---------------------------------------------------------------------------

fn resolve_lombard_crooked_way(
    spans: &[StreetSpan],
    city_lombard: Option<Vec<[f64; 2]>>,
) -> Option<(Vec<[f64; 2]>, f64)> {
    let k = eo_data::groundscale::scale();
    let near_1000_block = |pts: &[[f64; 2]]| -> bool {
        pts.iter().any(|p| p[0] >= (LOMBARD_CROOKED_A[0] - 8.0) * k && p[0] <= (LOMBARD_CROOKED_B[0] + 8.0) * k && p[1] >= -2690.0 * k && p[1] <= -2640.0 * k)
    };
    let mut fallback_half: Option<f64> = None;
    for sp in spans {
        if sp.street_name == "Lombard Street" && near_1000_block(&sp.points) {
            if sp.points.len() >= 4 {
                return Some((sp.points.clone(), sp.half_width));
            }
            fallback_half = Some(sp.half_width);
        }
    }
    city_lombard.map(|pts| (pts, fallback_half.unwrap_or(3.0 * k)))
}

/// Build all Russian Hill steep-grade streetscape & architectural detail meshes, lights,
/// and walkable surfaces. Uses the content-addressed disk cache unless `--no-russian-hill-detail-cache`
/// or `cache_root` is `None`. Returns an empty result immediately when `--no-russian-hill-detail` is active.
#[allow(clippy::too_many_arguments)]
pub fn build(
    repo_root: &Path,
    cache_root: Option<&Path>,
    spans: &[StreetSpan],
    surface_at: &dyn Fn(f64, f64) -> f64,
    ground_at: &dyn Fn(f64, f64) -> f64,
    in_building: &dyn Fn(f64, f64) -> bool,
    rail_lift_m: f64,
    switchback_active: bool,
) -> Result<BuiltRussianHill> {
    if !enabled() {
        return Ok(BuiltRussianHill::default());
    }
    let t0 = Instant::now();
    let rh_spans: Vec<&StreetSpan> = spans
        .iter()
        .filter(|s| is_russian_hill_street(&s.street_name) && s.points.iter().any(|p| in_russian_hill(p[0], p[1])))
        .collect();

    let owned_rh: Vec<StreetSpan> = rh_spans.iter().map(|s| (*s).clone()).collect();
    let c_path = if cache_enabled() {
        cache_root.map(|root| cache_path(root, &cache_key(&owned_rh, surface_at, ground_at, switchback_active)))
    } else {
        None
    };

    if let Some(p) = c_path.as_deref()
        && let Some(mut cached) = try_read_cache(p)
    {
        cached.report.build_ms = t0.elapsed().as_secs_f64() * 1e3;
        eprintln!(
            "startup: russian-hill-detail warm {:.1} ms ({} tris, {} wire tris, {} lights, {} walk faces, {} plants)",
            cached.report.build_ms,
            cached.report.triangles,
            cached.report.wire_triangles,
            cached.report.lights,
            cached.report.walk_faces,
            cached.report.plants
        );
        return Ok(cached);
    }

    let ca = CaStandards::bundled()?;
    let std = RussianHillStandards::load(&ca)?;
    let mut buckets = Buckets::new();
    let mut report = Report::default();

    // 1. Powell-Hyde cable car trackway + exact crooked Lombard Street 402111597 polyline
    let (cable_ways, city_lombard) = load_city_ways(repo_root);
    report.cable_car_metres = build_cable_car_tracks(&mut buckets, &cable_ways, surface_at, rail_lift_m.max(0.014));

    // 2. Iconic Vallejo Street classical balustrade retaining wall & Lombard St 1000-block garden edges
    //    (Lombard edges strictly clear the curved 402111597 carriageway and skip when `--switchback-streets` is on)
    build_vallejo_balustrade(&mut buckets, &std, surface_at, ground_at, in_building);
    if !switchback_active
        && let Some((lombard_pts, lombard_half)) = resolve_lombard_crooked_way(&owned_rh, city_lombard)
    {
        build_lombard_crooked_edges(&mut buckets, &std, &lombard_pts, lombard_half, surface_at, ground_at, in_building);
    }

    // 3. Per-span steep-hillside streetscape details across all Russian Hill streets
    //    (includes Hyde St commercial cafes/sidewalk parklets, SFMTA Cable Car Stop signs,
    //     stepped stairs, stoops, driveways, hydrants, poles, signs, trees, granite curbs & grooves)
    let mut seen_keys: HashMap<(i64, i64), bool> = HashMap::new();
    for sp in &owned_rh {
        if let Some(p0) = sp.points.first() {
            let key = ((p0[0] * 2.0).round() as i64, (p0[1] * 2.0).round() as i64);
            if seen_keys.insert(key, true).is_some() {
                continue;
            }
        }
        let _ = build_steep_street_span(&mut buckets, &mut report, &std, sp, surface_at, ground_at, in_building);
    }

    let mut built = buckets.finish(report);
    built.report.build_ms = t0.elapsed().as_secs_f64() * 1e3;

    if let Some(p) = c_path.as_deref()
        && let Err(e) = write_cache(p, &built)
    {
        eprintln!("warning: russian-hill-detail cache write failed ({e:#})");
    }

    eprintln!(
        "startup: russian-hill-detail cold {:.1} ms ({} tris, {} wire tris, {} stairs, {} stoops, {} drives, {} cafes, {} cc_stops, {} hydrants, {} poles, {} plants, {:.0} m cable car rails)",
        built.report.build_ms,
        built.report.triangles,
        built.report.wire_triangles,
        built.report.stair_flights,
        built.report.stoops,
        built.report.driveways,
        built.report.cafes,
        built.report.cable_car_stops,
        built.report.hydrants,
        built.report.utility_poles,
        built.report.plants,
        built.report.cable_car_metres,
    );
    Ok(built)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;

    static TEST_LOCK: Mutex<()> = Mutex::new(());

    fn sample_steep_spans() -> Vec<StreetSpan> {
        let s = eo_data::groundscale::scale();
        vec![
            // Filbert St ultra-steep 31.5% block (Hyde -> Leavenworth) with sample kerb ramps
            StreetSpan {
                street_name: "Filbert Street".into(),
                highway: "residential".into(),
                points: vec![[12.6 * s, -2448.0 * s], [157.5 * s, -2471.0 * s]],
                half_width: 5.5 * s,
                walks: [4.57 * s, 4.57 * s],
                s0: 6.0,
                s1: 140.0,
                blocked_curb: [vec![[6.0, 9.5], [136.5, 140.0]], vec![[6.0, 9.5], [136.5, 140.0]]],
            },
            // Jones St steep residential block (Filbert -> Vallejo)
            StreetSpan {
                street_name: "Jones Street".into(),
                highway: "residential".into(),
                points: vec![[302.0 * s, -2493.8 * s], [361.8 * s, -2186.4 * s]],
                half_width: 5.5 * s,
                walks: [4.57 * s, 4.57 * s],
                s0: 6.0,
                s1: 300.0,
                blocked_curb: [vec![[6.0, 9.0]], vec![[295.0, 300.0]]],
            },
            // Hyde St cable car & cafe corridor (Lombard -> Vallejo)
            StreetSpan {
                street_name: "Hyde Street".into(),
                highway: "tertiary".into(),
                points: vec![[-20.3 * s, -2653.2 * s], [62.9 * s, -2137.4 * s]],
                half_width: 5.8 * s,
                walks: [4.57 * s, 4.57 * s],
                s0: 6.0,
                s1: 515.0,
                blocked_curb: [vec![[6.0, 8.8]], vec![[511.0, 515.0]]],
            },
        ]
    }

    /// Synthetic 28% steep Russian Hill terrain profile.
    fn steep_hill_surface(x: f64, z: f64) -> f64 {
        40.0 + (x - 100.0) * -0.28 + (z + 2450.0) * 0.18
    }

    #[test]
    fn standards_load_from_california_table_with_verified_values() {
        let ca = CaStandards::bundled().expect("bundled California street standards");
        let st = RussianHillStandards::load(&ca).expect("Russian Hill standards");
        assert!((st.curb_height_m - 0.152).abs() < 0.005);
        assert!((st.scoring_grid_m - 0.914).abs() < 0.005);
        assert!((st.steep_rough_grade - 0.10).abs() < 1e-6);
        assert!((st.stepped_grade - 0.30).abs() < 1e-6);
        assert!(st.riser_max_m > 0.18 && st.riser_max_m <= 0.20);
        assert!(st.tread_min_m >= 0.25);
        assert!(st.guard_h_min_m >= 1.06);
        assert!(st.no_parking_hydrant_m >= 4.5);
        assert!(st.driveway_lip_m > 0.01 && st.driveway_lip_m <= 0.03);
        assert!((st.sign_mount_min_m - 2.134).abs() < 0.01);
        assert!((st.sign_secondary_min_m - 1.829).abs() < 0.01);
    }

    #[test]
    fn real_sf_dem_russian_hill_builds_fast_and_grounds_every_slope() {
        let _g = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        set_enabled(true);
        set_cache_enabled(false);
        let paths = eo_data::DataPaths::discover().expect("repo root");
        let elev = eo_data::ElevationGrid::load(&paths).expect("sf-elevation.bin.gz");
        let s = eo_data::groundscale::scale();
        let real_ground = |x: f64, z: f64| elev.ground(x, z);

        let real_spans = vec![
            StreetSpan { street_name: "Hyde Street".into(), highway: "tertiary".into(), points: vec![[-36.6 * s, -2755.4 * s], [62.9 * s, -2137.4 * s]], half_width: 5.8 * s, walks: [4.57 * s, 4.57 * s], s0: 6.0, s1: 615.0, blocked_curb: [Vec::new(), Vec::new()] },
            StreetSpan { street_name: "Filbert Street".into(), highway: "residential".into(), points: vec![[12.6 * s, -2448.0 * s], [302.0 * s, -2493.8 * s]], half_width: 5.5 * s, walks: [4.57 * s, 4.57 * s], s0: 6.0, s1: 280.0, blocked_curb: [Vec::new(), Vec::new()] },
            StreetSpan { street_name: "Jones Street".into(), highway: "residential".into(), points: vec![[269.2 * s, -2700.2 * s], [361.8 * s, -2186.4 * s]], half_width: 5.5 * s, walks: [4.57 * s, 4.57 * s], s0: 6.0, s1: 510.0, blocked_curb: [Vec::new(), Vec::new()] },
            StreetSpan { street_name: "Vallejo Street".into(), highway: "residential".into(), points: vec![[62.9 * s, -2137.4 * s], [497.1 * s, -2205.3 * s]], half_width: 5.5 * s, walks: [4.57 * s, 4.57 * s], s0: 6.0, s1: 425.0, blocked_curb: [Vec::new(), Vec::new()] },
            StreetSpan { street_name: "Green Street".into(), highway: "residential".into(), points: vec![[46.1 * s, -2241.7 * s], [480.2 * s, -2310.9 * s]], half_width: 5.5 * s, walks: [4.57 * s, 4.57 * s], s0: 6.0, s1: 425.0, blocked_curb: [Vec::new(), Vec::new()] },
            StreetSpan { street_name: "Lombard Street".into(), highway: "residential".into(), points: vec![[-20.3 * s, -2653.2 * s], [124.3 * s, -2677.9 * s]], half_width: 3.0 * s, walks: [3.66 * s, 3.66 * s], s0: 6.0, s1: 140.0, blocked_curb: [Vec::new(), Vec::new()] },
        ];

        let built = build(&paths.repo_root, None, &real_spans, &real_ground, &real_ground, &|_, _| false, 0.016, false)
            .expect("real SF DEM Russian Hill build");
        assert!(built.report.triangles > 35_000, "got {}", built.report.triangles);
        assert!(built.report.stair_flights >= 6, "expected >=6 real ultra-steep stair flights, got {}", built.report.stair_flights);
        assert!(built.report.cable_car_metres > 500.0);
        assert!(built.report.cable_car_stops >= 4, "expected SFMTA Cable Car Stop signs, got {}", built.report.cable_car_stops);
        assert!(built.report.hydrants >= 10);
        assert!(built.report.utility_poles >= 20);
        assert_eq!(built.report.trees, 0, "Arbor owns Russian Hill street-tree canopies (zero faceted mushroom trees)");
        assert!(!built.walk_faces.is_empty());
        assert!(built.structures.is_empty(), "all opaque draws must route via shared 4K CC0 landmark suffixes (zero kit_no_scan)");

        let lm = &built.landmarks[0];
        let mut embedded_verts = 0usize;
        for d in &lm.draws {
            for p in d.mesh.positions.chunks_exact(3) {
                assert!(p[0].is_finite() && p[1].is_finite() && p[2].is_finite());
                let g = real_ground(p[0] as f64, p[2] as f64);
                let dy = p[1] as f64 - g;
                assert!(dy >= -2.5 && dy <= 16.0, "unexpected vertical excursion {dy:.2} m in draw {}", d.key);
                if dy < -0.25 {
                    embedded_verts += 1;
                }
            }
        }
        assert!(embedded_verts > 1_000, "expected deep hillside foundation skirts below real USGS DEM, got {embedded_verts}");
        clear_override();
        clear_cache_override();
    }

    #[test]
    fn kill_switch_restores_exact_empty_output() {
        let _g = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let args = |v: &[&str]| v.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        assert!(enabled_in_args(&args(&["eo-app"])));
        assert!(!enabled_in_args(&args(&["eo-app", SWITCH])));
        assert!(cache_enabled_in_args(&args(&["eo-app"])));
        assert!(!cache_enabled_in_args(&args(&["eo-app", CACHE_SWITCH])));

        set_enabled(false);
        let paths = eo_data::DataPaths::discover().expect("repo root");
        let built = build(
            &paths.repo_root,
            None,
            &sample_steep_spans(),
            &steep_hill_surface,
            &steep_hill_surface,
            &|_, _| false,
            0.016,
            false,
        )
        .expect("disabled build");
        assert!(built.landmarks.is_empty());
        assert!(built.structures.is_empty());
        assert!(built.lights.is_empty());
        assert!(built.walk_faces.is_empty());
        assert!(built.plants.is_empty());
        assert_eq!(built.report.triangles, 0);
        clear_override();
    }

    #[test]
    fn steep_hill_build_has_4k_cc0_tags_grounded_skirts_and_cache_roundtrip() {
        let _g = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        set_enabled(true);
        set_cache_enabled(true);
        let paths = eo_data::DataPaths::discover().expect("repo root");
        let tmp_cache = std::env::temp_dir().join(format!("eo-rh-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp_cache);

        let spans = sample_steep_spans();
        let in_bldg = |x: f64, z: f64| -> bool {
            let d_filbert = ((z + 2448.0) + (x - 12.6) * 0.158).abs();
            let d_jones = ((x - 302.0) - (z + 2493.8) * 0.194).abs();
            let d_hyde = ((x + 20.3) - (z + 2653.2) * 0.161).abs();
            d_filbert.min(d_jones).min(d_hyde) > 10.6 && d_filbert.min(d_jones).min(d_hyde) < 22.0
        };

        let cold = build(
            &paths.repo_root,
            Some(&tmp_cache),
            &spans,
            &steep_hill_surface,
            &|x, z| steep_hill_surface(x, z) - 0.15,
            &in_bldg,
            0.016,
            false,
        )
        .expect("cold build");

        assert!(!cold.report.from_cache);
        assert_eq!(cold.landmarks.len(), 1);
        assert!(cold.structures.is_empty());
        assert!(cold.report.triangles > 3_000, "expected rich Russian Hill geometry, got {}", cold.report.triangles);
        assert!(cold.report.wire_triangles > 200);
        assert!(cold.report.stair_flights >= 4, "got {}", cold.report.stair_flights);
        assert!(cold.report.stoops >= 2, "got {}", cold.report.stoops);
        assert!(cold.report.driveways >= 2, "got {}", cold.report.driveways);
        assert!(cold.report.cafes >= 4, "expected Hyde commercial cafes, got {}", cold.report.cafes);
        assert!(cold.report.cable_car_stops >= 4, "expected Hyde cable car stops, got {}", cold.report.cable_car_stops);
        assert!(cold.report.hydrants >= 4);
        assert!(cold.report.utility_poles >= 4);
        assert_eq!(cold.report.trees, 0);
        assert!(cold.plants.len() > 150, "expected real GPU-instanced switchback_plants botanicals, got {}", cold.plants.len());
        assert_eq!(cold.report.plants, cold.plants.len());
        assert!(cold.report.cable_car_metres > 500.0, "Powell-Hyde cable car trackway must be built");
        assert!(!cold.walk_faces.is_empty(), "stepped stairs and stoops must emit walkable faces");
        assert!(!cold.lights.is_empty(), "Vallejo lanterns and Hyde cafes must emit practical lights");

        let lm = &cold.landmarks[0];
        assert!(
            lm.draws.iter().all(|d| d.key != "park"),
            "zero hand-coded foliage mesh draws may remain (all foliage must route through switchback_plants)"
        );
        let valid_suffixes = [":precast", ":concrete", ":granite", ":stone", ":brick", ":stucco", ":wood", ":steel", ":metal", ":planting", ":asphalt"];
        for d in &lm.draws {
            let full_key = format!("landmark:{}:{}", lm.id, d.key);
            assert!(
                valid_suffixes.iter().any(|suf| full_key.ends_with(suf)),
                "draw key `{full_key}` must end with a shared 4K CC0 material suffix"
            );
            assert!(d.mesh.positions.iter().all(|v| v.is_finite()), "non-finite position in {}", d.key);
            assert!(d.mesh.normals.iter().all(|v| v.is_finite()), "non-finite normal in {}", d.key);
        }

        for key in ["precast", "concrete", "brick", "granite"] {
            if let Some(d) = lm.draws.iter().find(|d| d.key == key) {
                let mut embedded = 0usize;
                for p in d.mesh.positions.chunks_exact(3) {
                    let g = steep_hill_surface(p[0] as f64, p[2] as f64) - 0.15;
                    if (p[1] as f64) < g - 0.20 {
                        embedded += 1;
                    }
                }
                assert!(embedded > 0, "draw `{key}` must carry deep embedded foundation skirts on 28% grades");
            }
        }

        // Warm cache roundtrip must match triangle/light/walk counts bit-for-bit
        let warm = build(
            &paths.repo_root,
            Some(&tmp_cache),
            &spans,
            &steep_hill_surface,
            &|x, z| steep_hill_surface(x, z) - 0.15,
            &in_bldg,
            0.016,
            false,
        )
        .expect("warm build");
        assert!(warm.report.from_cache, "second launch must hit disk cache");
        assert_eq!(warm.report.triangles, cold.report.triangles);
        assert_eq!(warm.report.wire_triangles, cold.report.wire_triangles);
        assert_eq!(warm.lights.len(), cold.lights.len());
        assert_eq!(warm.walk_faces.len(), cold.walk_faces.len());
        assert_eq!(warm.plants.len(), cold.plants.len());

        // Switching `--switchback-streets` on must miss the `false` cache key and skip Lombard crooked edges + plants
        let sw_on = build(
            &paths.repo_root,
            Some(&tmp_cache),
            &spans,
            &steep_hill_surface,
            &|x, z| steep_hill_surface(x, z) - 0.15,
            &in_bldg,
            0.016,
            true,
        )
        .expect("switchback_active build");
        assert!(!sw_on.report.from_cache, "switchback_active must hash into cache key");
        assert!(sw_on.report.triangles < cold.report.triangles, "switchback_active=true must skip Lombard 1000-block edges");
        assert!(sw_on.plants.len() < cold.plants.len(), "switchback_active=true must skip Lombard switchback_plants (zero duplication)");

        // Disabling cache forces a fresh cold build
        set_cache_enabled(false);
        let bypass = build(
            &paths.repo_root,
            Some(&tmp_cache),
            &spans,
            &steep_hill_surface,
            &|x, z| steep_hill_surface(x, z) - 0.15,
            &in_bldg,
            0.016,
            false,
        )
        .expect("cache bypass build");
        assert!(!bypass.report.from_cache);
        assert_eq!(bypass.report.triangles, cold.report.triangles);

        let _ = std::fs::remove_dir_all(&tmp_cache);
        clear_override();
        clear_cache_override();
    }

    #[test]
    fn spatial_invariants_zero_roadway_intrusion_and_zero_sidewalk_overlap() {
        let _g = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let paths = eo_data::DataPaths::discover().expect("repo root");
        let ca = CaStandards::bundled().expect("CaStandards");
        let std = RussianHillStandards::load(&ca).expect("RussianHillStandards");
        let (_, city_lombard) = load_city_ways(&paths.repo_root);
        let lombard_pts = city_lombard.expect("OSM Lombard crooked way 402111597 in sf-city.json.gz");
        assert!(lombard_pts.len() >= 10, "expected 12 crooked vertices for Lombard 402111597");
        let k = eo_data::groundscale::scale();
        let lombard_half = 3.0 * k;

        // 1) Lombard crooked edges: ZERO vertex intrusion into curved 402111597 carriageway!
        let mut lb = Buckets::new();
        build_lombard_crooked_edges(
            &mut lb,
            &std,
            &lombard_pts,
            lombard_half,
            &steep_hill_surface,
            &|x, z| steep_hill_surface(x, z) - 0.15,
            &|_, _| false,
        );
        let built_lombard = lb.finish(Report::default());
        assert!(built_lombard.report.triangles > 200, "Lombard crooked garden edges must emit hardscape geometry");
        assert!(
            built_lombard.landmarks[0].draws.iter().all(|d| d.key != "park"),
            "Lombard must use GPU-instanced switchback_plants (zero hand-coded foliage mesh draws)"
        );
        assert!(built_lombard.plants.len() > 150, "expected rich Lombard boxwood + 4-color hydrangea instances, got {}", built_lombard.plants.len());
        let la = lombard_pts[0];
        let lc = *lombard_pts.last().unwrap();
        let l_len = (lc[0] - la[0]).hypot(lc[1] - la[1]);
        let ltx = (lc[0] - la[0]) / l_len;
        let ltz = (lc[1] - la[1]) / l_len;
        for d in &built_lombard.landmarks[0].draws {
            for p in d.mesh.positions.chunks_exact(3) {
                let x = p[0] as f64;
                let z = p[2] as f64;
                let dist = dist_to_polyline([x, z], &lombard_pts);
                assert!(
                    dist >= lombard_half - 0.02,
                    "Lombard draw `{}` vertex ({x:.2}, {z:.2}) intrudes into curved carriageway 402111597 (dist={dist:.3} < half={lombard_half:.3})",
                    d.key,
                );
            }
        }
        let mut hedge_count = 0usize;
        let mut hydrangea_count = 0usize;
        for pl in &built_lombard.plants {
            assert!(pl.kind < 8, "invalid switchback_plants slot {}", pl.kind);
            assert!(pl.pos.iter().all(|v| v.is_finite()));
            assert!(pl.grad.iter().all(|v| v.is_finite()));
            assert!(pl.scale.iter().all(|v| v.is_finite() && *v > 0.0));
            let s_chord = (pl.pos[0] - la[0]) * ltx + (pl.pos[2] - la[1]) * ltz;
            assert!(
                s_chord >= 11.0 && s_chord <= l_len - 15.0,
                "Lombard plant spilled outside 1000-block interior into Hyde/Leavenworth cross-street (s={s_chord:.2}, len={l_len:.2})"
            );
            let dist = dist_to_polyline([pl.pos[0], pl.pos[2]], &lombard_pts);
            assert!(
                dist >= lombard_half + 0.45,
                "Lombard plant kind={} ({:.2},{:.2}) intrudes into carriageway (dist={dist:.3} < {:.3})",
                pl.kind,
                pl.pos[0],
                pl.pos[2],
                lombard_half + 0.45
            );
            let y_surf = steep_hill_surface(pl.pos[0], pl.pos[2]);
            assert!(
                (pl.pos[1] - (y_surf - PLANT_ROOT_BURIAL_M)).abs() < 0.02,
                "Lombard plant must root strictly at surface - PLANT_ROOT_BURIAL_M"
            );
            if pl.is_hedge {
                hedge_count += 1;
            } else if (PLANT_HYDRANGEA_ROSE..=PLANT_HYDRANGEA_MAUVE).contains(&pl.kind) {
                hydrangea_count += 1;
            }
        }
        assert!(hedge_count >= 60, "expected continuous Lombard boxwood border hedges, got {hedge_count}");
        assert!(hydrangea_count >= 40, "expected lush 4-color Lombard hydrangea bushes, got {hydrangea_count}");

        // 2) Hyde Street commercial corridor: ZERO ground/street-level vertex intrusion into carriageway!
        let spans = sample_steep_spans();
        let hyde_span = spans.iter().find(|sp| sp.street_name == "Hyde Street").unwrap();
        let in_bldg = |x: f64, z: f64| -> bool {
            let d_filbert = ((z + 2448.0) + (x - 12.6) * 0.158).abs();
            let d_jones = ((x - 302.0) - (z + 2493.8) * 0.194).abs();
            let d_hyde = ((x + 20.3) - (z + 2653.2) * 0.161).abs();
            d_filbert.min(d_jones).min(d_hyde) > 10.6 && d_filbert.min(d_jones).min(d_hyde) < 22.0
        };
        let mut hb = Buckets::new();
        let mut hrep = Report::default();
        let hyde_sides = build_steep_street_span(
            &mut hb,
            &mut hrep,
            &std,
            hyde_span,
            &steep_hill_surface,
            &|x, z| steep_hill_surface(x, z) - 0.15,
            &in_bldg,
        );
        assert!(hrep.cafes >= 4, "expected Hyde commercial cafes, got {}", hrep.cafes);
        assert!(hrep.cable_car_stops >= 4, "expected Hyde Cable Car Stop signs, got {}", hrep.cable_car_stops);
        let parklet_count: usize = hyde_sides.iter().flatten().map(|s| s.parklets.len()).sum();
        assert!(parklet_count >= 2, "expected sidewalk-strict Hyde parklets, got {parklet_count}");
        let built_hyde = hb.finish(hrep);
        for d in &built_hyde.landmarks[0].draws {
            // Overhead utility crossarms/wires sit above +3.6 m; ALL pedestrian/vehicle/cable-car
            // clearance height geometry (`dy < 3.6 m`, including every `park` shrub!) must clear `half_width`!
            for p in d.mesh.positions.chunks_exact(3) {
                let x = p[0] as f64;
                let y = p[1] as f64;
                let z = p[2] as f64;
                let dy = y - steep_hill_surface(x, z);
                if dy < 3.6 {
                    let dist = dist_to_polyline([x, z], &hyde_span.points);
                    assert!(
                        dist >= hyde_span.half_width - 0.02,
                        "Hyde draw `{}` vertex ({x:.2}, y+{dy:.2}, {z:.2}) intrudes into Hyde travel lanes (dist={dist:.3} < half={:.3})",
                        d.key,
                        hyde_span.half_width
                    );
                }
            }
        }

        // 3) Sidewalk interval non-overlap across Filbert, Jones, and Hyde with kerb ramps!
        let mut sb = Buckets::new();
        let mut srep = Report::default();
        let mut checked_sides = 0usize;
        for sp in &spans {
            let sides = build_steep_street_span(
                &mut sb,
                &mut srep,
                &std,
                sp,
                &steep_hill_surface,
                &|x, z| steep_hill_surface(x, z) - 0.15,
                &in_bldg,
            );
            for (side_idx, side_opt) in sides.into_iter().enumerate() {
                let Some(iv) = side_opt else { continue };
                checked_sides += 1;

                // a) ZERO granite curb cap overlapping any driveway, kerb ramp, or curved corner return
                for &[c0, c1] in &iv.curb_caps {
                    assert!(
                        c0 >= sp.s0 + 4.0 && c1 <= sp.s1 - 4.0,
                        "{} side {side_idx}: granite curb [{c0:.2},{c1:.2}] enters curved corner return [{:.2},{:.2}]",
                        sp.street_name,
                        sp.s0 + 4.0,
                        sp.s1 - 4.0
                    );
                    assert!(
                        !intervals_overlap(&iv.driveways, c0, c1),
                        "{} side {side_idx}: granite curb [{c0:.2},{c1:.2}] overlaps driveway",
                        sp.street_name
                    );
                    assert!(
                        !intervals_overlap(&iv.ramps, c0, c1),
                        "{} side {side_idx}: granite curb [{c0:.2},{c1:.2}] overlaps kerb ramp",
                        sp.street_name
                    );
                }

                // b) ZERO ultra-steep stair flight overlapping any stoop, retaining wall, driveway, or cafe
                for &[st0, st1] in &iv.stairs {
                    assert!(
                        !intervals_overlap(&iv.frontage_lots, st0, st1),
                        "{} side {side_idx}: stair [{st0:.2},{st1:.2}] overlaps lot stoop/wall/driveway",
                        sp.street_name
                    );
                    assert!(
                        !intervals_overlap(&iv.cafes, st0, st1),
                        "{} side {side_idx}: stair [{st0:.2},{st1:.2}] overlaps cafe",
                        sp.street_name
                    );
                }

                // c) ZERO utility pole, hydrant, sign, or parklet overlapping any driveway or kerb ramp
                for &ps in &iv.poles_s {
                    assert!(!intervals_overlap(&iv.driveways, ps - 0.8, ps + 0.8));
                    assert!(!intervals_overlap(&iv.ramps, ps - 0.3, ps + 0.3));
                }
                for &hs in &iv.hydrants_s {
                    assert!(!intervals_overlap(&iv.driveways, hs - 0.8, hs + 0.8));
                    assert!(!intervals_overlap(&iv.ramps, hs - 0.3, hs + 0.3));
                }
                for &[p0, p1] in &iv.parklets {
                    assert!(!intervals_overlap(&iv.driveways, p0, p1));
                    assert!(!intervals_overlap(&iv.ramps, p0, p1));
                }
            }
        }
        assert_eq!(checked_sides, 6);
        assert!(srep.stair_flights >= 4);
        assert!(srep.driveways >= 2);
        assert_eq!(srep.trees, 0);
    }
}
