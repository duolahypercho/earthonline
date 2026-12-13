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
const CACHE_FORMAT: u32 = 1;
const SOURCE_BYTES: &[u8] = include_bytes!("russian_hill_detail.rs");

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

/// Surveyed Vallejo Street classical balustrade crest span (`Jones St` to `Taylor St`, 1:1 m).
const VALLEJO_CREST_A: [f64; 2] = [364.0, -2186.8];
const VALLEJO_CREST_B: [f64; 2] = [494.0, -2204.8];

/// Surveyed Lombard Street 1000-block crooked section (`Hyde St` to `Leavenworth St`, 1:1 m).
const LOMBARD_CROOKED_A: [f64; 2] = [-20.3, -2653.2];
const LOMBARD_CROOKED_B: [f64; 2] = [124.3, -2677.9];

/// Surveyed Hyde St cable car stops (1:1 m; intersections from `sf-city.json.gz`).
const CABLE_CAR_STOPS: [([f64; 2], &str); 6] = [
    ([-36.6, -2755.4], "Chestnut"),
    ([-20.3, -2653.2], "Lombard"),
    ([12.6, -2448.0], "Filbert"),
    ([29.5, -2343.9], "Union"),
    ([46.1, -2241.7], "Green"),
    ([62.9, -2137.4], "Vallejo"),
];

/// Surveyed Hyde St commercial corner cafes & shops (`sf-city.json.gz` restaurants/cafes).
const HYDE_CAFE_SITES: [([f64; 2], f64, f64, bool); 7] = [
    // (1:1 surveyed center near sidewalk frontage, frontage width m, facing side sign +1=east/-1=west, striped awning)
    ([21.0, -2307.0], 8.2, 1.0, false),  // Union Larder (1945 Hyde St, west side facing east)
    ([38.0, -2327.0], 9.0, -1.0, true),  // 1954-1964 Hyde St / Swensen's corner (east side facing west)
    ([33.0, -2363.0], 8.4, -1.0, false), // 2002-2012 Hyde St corner (east side facing west)
    ([31.0, -2273.0], 7.8, 1.0, false),  // 1919-1929 Hyde St (west side facing east)
    ([49.5, -2265.0], 7.6, -1.0, true),  // 1900-1906 Hyde St (east side facing west)
    ([56.0, -2224.0], 8.0, -1.0, false), // Hyde & Green restaurant corner (east side facing west)
    ([69.5, -2153.0], 7.4, -1.0, true),  // Hyde & Vallejo corner cafe (east side facing west)
];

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
    pub tree_basin_across_m: f64,
    pub tree_basin_along_m: f64,
    pub tree_curb_to_basin_m: f64,
    pub tree_min_sidewalk_m: f64,
    pub tree_spacing_small_m: [f64; 2],
    pub tree_hydrant_clear_m: f64,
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
            tree_basin_across_m: ca.metric_key("street-tree-basin-sf", "basinAcrossWalk11")?,
            tree_basin_along_m: ca.metric_key("street-tree-basin-sf", "basinAlongWalk11")?,
            tree_curb_to_basin_m: ca.metric_key("street-tree-basin-sf", "curbFaceToBasinWalk11")?,
            tree_min_sidewalk_m: ca.metric_key("street-tree-basin-sf", "minSidewalkForTrees")?,
            tree_spacing_small_m: ca.metric_range("street-tree-spacing-sf", "smallOnCenter")?,
            tree_hydrant_clear_m: ca.metric_key("street-tree-spacing-sf", "hydrant")?,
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
    pub cable_car_metres: f64,
}

/// Built Russian Hill corridor meshes, practical lights, and walkable surfaces.
#[derive(Clone, Debug, Default)]
pub struct BuiltRussianHill {
    pub landmarks: Vec<Landmark>,
    pub structures: Vec<Structure>,
    pub lights: Vec<LandmarkLight>,
    pub walk_faces: Vec<[[f32; 3]; 3]>,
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
    /// Dark mulched soil inside tree cutouts & retaining planters (`:planting` -> 4K `park_dirt` MODE_DETAIL).
    planting: MeshArrays,
    /// Volumetric dark-green foliage, boxwood hedges, ivy & bougainvillea (`:park` -> 4K `Grass004` MODE_DETAIL).
    park: MeshArrays,
    /// Cable-car trackbed asphalt collar & dark grip slot (`:asphalt` -> 4K `clean_asphalt` MODE_DETAIL).
    asphalt: MeshArrays,
    /// Striped canvas storefront awnings (routed via `Structure::kit = Some("awning-canvas")`).
    awning_striped: MeshArrays,
    /// Coverage-faded wire elements (pipe rails, wrought-iron pickets, fire escapes, overhead wires).
    wires: MeshArrays,
    /// Walkable horizontal stair treads, stepped landings, and stoop tops.
    walk_faces: Vec<[[f32; 3]; 3]>,
    /// Warm dusk/night practical lights (Vallejo balustrade carriage lanterns & Hyde cafe glow).
    lights: Vec<LandmarkLight>,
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
            park: MeshArrays::new("russian-hill:park"),
            asphalt: MeshArrays::new("russian-hill:asphalt"),
            awning_striped: MeshArrays::new("russian-hill:awning-striped"),
            wires: MeshArrays::wire("russian-hill:wires", 0.018),
            walk_faces: Vec::new(),
            lights: Vec::new(),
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
        push_draw("park", plain_material(0.74, 0.0, "facade-painted"), self.park);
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

        let mut structures = Vec::new();
        let awning_frozen = self.awning_striped.freeze();
        if !awning_frozen.is_empty() {
            total_tris += awning_frozen.triangles();
            structures.push(Structure {
                name: "russian-hill:cafe-awnings-striped".into(),
                cast: true,
                footway: false,
                kit: Some("awning-canvas".into()),
                material: plain_material(0.92, 0.0, "fabric"),
                mesh: awning_frozen,
            });
        }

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

        BuiltRussianHill {
            landmarks,
            structures,
            lights: self.lights,
            walk_faces: self.walk_faces,
            report,
        }
    }
}

// ---------------------------------------------------------------------------
// 1. Powell-Hyde Cable Car Trackway + SFMTA Cable Car Stop Signs
// ---------------------------------------------------------------------------

#[derive(Deserialize)]
struct CityRailFile {
    #[serde(rename = "railWays", default)]
    rail_ways: Vec<CityRailWay>,
}

#[derive(Deserialize)]
struct CityRailWay {
    #[serde(default)]
    id: u64,
    #[serde(default)]
    points: Vec<f64>,
}

/// Load the surveyed Powell-Hyde cable car track polylines inside Russian Hill from `sf-city.json.gz`.
fn load_hyde_cable_car_ways(repo_root: &Path) -> Vec<Vec<[f64; 2]>> {
    let path = repo_root.join("public/data/sf/sf-city.json.gz");
    let Ok(bytes) = std::fs::read(&path) else { return Vec::new() };
    let mut text = String::new();
    if flate2::read::GzDecoder::new(&bytes[..]).read_to_string(&mut text).is_err() {
        return Vec::new();
    }
    let Ok(city) = serde_json::from_str::<CityRailFile>(&text) else { return Vec::new() };
    let k = eo_data::groundscale::scale();
    let mut out = Vec::new();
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
                out.push(std::mem::take(&mut run));
            } else {
                run.clear();
            }
        }
        if run.len() >= 2 {
            out.push(run);
        }
    }
    out
}

fn build_cable_car_tracks(
    b: &mut Buckets,
    ways: &[Vec<[f64; 2]>],
    surface_at: &dyn Fn(f64, f64) -> f64,
    lift_m: f64,
) -> f64 {
    let half_g = CABLE_CAR_GAUGE_M * 0.5;
    let rail_steel = srgb_hex(0x9ca2a8);
    let rail_oxide = srgb_hex(0x524840);
    let slot_dark = srgb_hex(0x161514);
    let bed_asphalt = srgb_hex(0x43423f);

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

/// Leveled rectangular SF street-tree concrete cutout (`street-tree-basin-sf`) with dark mulched
/// soil and a multi-branched Southern Magnolia (dark glossy canopy) or mottled-bark Sycamore.
#[allow(clippy::too_many_arguments)]
fn add_hillside_street_tree(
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
    seed: u64,
) {
    let hl = std.tree_basin_along_m * 0.5;
    let hw = std.tree_basin_across_m * 0.5;
    let mut y_max = f64::NEG_INFINITY;
    let mut y_min = f64::INFINITY;
    for sl in [-1.0, 1.0] {
        for sw in [-1.0, 1.0] {
            let cx = x + tx * sl * hl + nx * sw * hw;
            let cz = z + tz * sl * hl + nz * sw * hw;
            let ys = surface_at(cx, cz);
            let yg = ground_at(cx, cz);
            y_max = y_max.max(ys);
            y_min = y_min.min(ys.min(yg));
        }
    }
    let y_bot = y_min - PROP_EMBED_M;
    let y_curb = y_max + 0.075;
    let y_soil = y_max + 0.02;
    let curb_col = srgb_hex(0x9b978e);
    let soil_col = srgb_hex(0x3a2e25);
    let rim_t = 0.11;

    // Four solid perimeter concrete edging strips rooted into the steep hillside (zero downhill gap!)
    for sw in [-1.0, 1.0] {
        let rx = x + nx * sw * (hw - rim_t * 0.5);
        let rz = z + nz * sw * (hw - rim_t * 0.5);
        push_oriented_box(&mut b.precast, rx, rz, tx, tz, nx, nz, hl, rim_t * 0.5, y_bot, y_curb, curb_col, shade_rgb(curb_col, 0.88), None);
    }
    for sl in [-1.0, 1.0] {
        let rx = x + tx * sl * (hl - rim_t * 0.5);
        let rz = z + tz * sl * (hl - rim_t * 0.5);
        push_oriented_box(&mut b.precast, rx, rz, tx, tz, nx, nz, rim_t * 0.5, hw - rim_t, y_bot, y_curb, curb_col, shade_rgb(curb_col, 0.88), None);
    }
    // Mulched planter soil fill
    push_oriented_box(&mut b.planting, x, z, tx, tz, nx, nz, hl - rim_t, hw - rim_t, y_bot, y_soil, soil_col, soil_col, None);

    // Tree species: alternating Southern Magnolia (dark glossy) and mottled London Plane / Sycamore
    let is_magnolia = (seed & 1) == 0;
    let trunk_h = if is_magnolia { 2.35 + unit_hash(seed, 8) * 0.55 } else { 2.85 + unit_hash(seed, 8) * 0.70 };
    let bark = if is_magnolia { srgb_hex(0x4c463f) } else { srgb_hex(0x7c7466) };
    let crown_col_base = if is_magnolia { srgb_hex(0x1f3f26) } else { srgb_hex(0x3a5c2c) };

    // Root flare + slightly leaning natural trunk
    let lean_x = (unit_hash(seed, 16) - 0.5) * 0.14;
    let lean_z = (unit_hash(seed, 24) - 0.5) * 0.14;
    b.wood.lathe(
        x,
        z,
        &[
            [0.24, y_bot],
            [0.21, y_soil + 0.15],
            [0.15, y_soil + 0.8],
            [0.125, y_soil + trunk_h],
            [0.09, y_soil + trunk_h + 0.4],
        ],
        8,
        bark,
        None,
        None,
    );

    // Primary scaffold limbs + layered volumetric foliage clusters (organic, airy silhouette)
    let n_limbs = if is_magnolia { 5 } else { 6 };
    let fork_y = y_soil + trunk_h;
    for k in 0..n_limbs {
        let ang = (k as f64 / n_limbs as f64) * TAU + unit_hash(seed, 32) * 0.8;
        let reach = (if is_magnolia { 1.25 } else { 1.65 }) * (0.82 + 0.36 * unit_hash(hash_u64(seed + k as u64), 0));
        let rise = (if is_magnolia { 1.45 } else { 1.95 }) * (0.85 + 0.30 * unit_hash(hash_u64(seed + k as u64 + 17), 4));
        let tip = [x + lean_x + ang.cos() * reach, fork_y + rise, z + lean_z + ang.sin() * reach];
        b.wood.beam([x, fork_y - 0.15, z], tip, 0.11, 0.11, bark);

        // Two overlapping leaf domes per limb for layered volumetric canopy
        for sub in 0..2 {
            let sub_h = hash_u64(seed ^ ((k as u64 + 1) * 7919) ^ ((sub as u64 + 1) * 104_729));
            let frac = if sub == 0 { 0.72 } else { 1.04 };
            let cx = x + lean_x + ang.cos() * reach * frac + (unit_hash(sub_h, 0) - 0.5) * 0.45;
            let cz = z + lean_z + ang.sin() * reach * frac + (unit_hash(sub_h, 12) - 0.5) * 0.45;
            let cy = fork_y + rise * (0.78 + sub as f64 * 0.25) + (unit_hash(sub_h, 24) - 0.5) * 0.35;
            let rad = (if is_magnolia { 1.05 } else { 1.28 }) * (0.80 + 0.35 * unit_hash(sub_h, 36));
            let dome_h = rad * 1.15;
            let shade_k = 0.82 + 0.30 * unit_hash(sub_h, 48);
            let col = shade_rgb(crown_col_base, shade_k);
            b.park.lathe(
                cx,
                cz,
                &[
                    [0.0, cy - dome_h * 0.42],
                    [rad * 0.82, cy - dome_h * 0.22],
                    [rad, cy + dome_h * 0.05],
                    [rad * 0.76, cy + dome_h * 0.38],
                    [0.0, cy + dome_h * 0.58],
                ],
                7,
                col,
                None,
                None,
            );
        }
    }
    // Crown apex dome
    let apex_r = if is_magnolia { 1.32 } else { 1.58 };
    let apex_y = fork_y + (if is_magnolia { 2.05 } else { 2.55 });
    b.park.lathe(
        x + lean_x,
        z + lean_z,
        &[
            [0.0, apex_y - apex_r * 0.5],
            [apex_r * 0.92, apex_y - apex_r * 0.12],
            [apex_r * 0.86, apex_y + apex_r * 0.32],
            [0.0, apex_y + apex_r * 0.65],
        ],
        8,
        shade_rgb(crown_col_base, 1.08),
        None,
        None,
    );
}

/// Cascading magenta bougainvillea or dark ivy cluster spilling over a retaining wall / planter.
fn add_bougainvillea_cascade(b: &mut Buckets, x: f64, y_top: f64, z: f64, nx: f64, nz: f64, seed: u64, with_magenta: bool) {
    let leaf_dark = srgb_hex(0x214424);
    let leaf_mid = srgb_hex(0x2c562c);
    let magenta_a = srgb_hex(0xb81e6a);
    let magenta_b = srgb_hex(0xd43586);
    for k in 0..4 {
        let h = hash_u64(seed ^ ((k as u64 + 1) * 3571));
        let along = (k as f64 - 1.5) * 0.55 + (unit_hash(h, 0) - 0.5) * 0.25;
        let tx = -nz;
        let tz = nx;
        let out = 0.22 + 0.16 * unit_hash(h, 12);
        let drop = 0.20 + 0.45 * unit_hash(h, 24);
        let cx = x + tx * along + nx * out;
        let cz = z + tz * along + nz * out;
        let cy = y_top - drop * 0.4;
        let r = 0.36 + 0.16 * unit_hash(h, 36);
        b.park.lathe(
            cx,
            cz,
            &[[0.0, cy - r * 0.85], [r * 0.95, cy - r * 0.15], [r * 0.82, cy + r * 0.45], [0.0, cy + r * 0.72]],
            6,
            if k % 2 == 0 { leaf_dark } else { leaf_mid },
            None,
            None,
        );
        if with_magenta {
            let fx = cx + nx * (r * 0.45);
            let fz = cz + nz * (r * 0.45);
            let fy = cy + 0.10;
            let fr = r * 0.56;
            b.park.lathe(
                fx,
                fz,
                &[[0.0, fy - fr * 0.7], [fr, fy], [fr * 0.7, fy + fr * 0.5], [0.0, fy + fr * 0.7]],
                5,
                if k % 2 == 0 { magenta_a } else { magenta_b },
                None,
                None,
            );
        }
    }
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
    let nx = -tz;
    let nz = tx;

    let wall_plaster = srgb_hex(0xd6d2c7);
    let wall_frame = srgb_hex(0x98948a);
    let stone_baluster = srgb_hex(0xa8a397);
    let bronze_dark = srgb_hex(0x3a3731);
    let lantern_glass = srgb_hex(0xf4dca8);

    // Build along the north retaining side (offset ~6.6 m north of Vallejo centerline, matching 1085 Vallejo St!)
    let lateral = 6.6 * k;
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

        // Recessed pale plaster bay panel on the street-facing wall face (matches 1085 Vallejo St!)
        let ps0 = s0 + 0.42;
        let ps1 = s1 - 0.42;
        let q0 = [a[0] + tx * ps0 + nx * (lateral - half_t - 0.025), a[1] + tz * ps0 + nz * (lateral - half_t - 0.025)];
        let q1 = [a[0] + tx * ps1 + nx * (lateral - half_t - 0.025), a[1] + tz * ps1 + nz * (lateral - half_t - 0.025)];
        let qy0 = surface_at(q0[0], q0[1]);
        let qy1 = surface_at(q1[0], q1[1]);
        push_sloped_block(
            &mut b.stucco,
            q0,
            [q0[0] + nx * 0.04, q0[1] + nz * 0.04],
            q1,
            [q1[0] + nx * 0.04, q1[1] + nz * 0.04],
            qy0.min(y0_g) - 0.25,
            qy1.min(y1_g) - 0.25,
            qy0 + wall_h_base - 0.22,
            qy0 + wall_h_base - 0.22,
            qy1 + wall_h_base - 0.22,
            qy1 + wall_h_base - 0.22,
            wall_plaster,
            wall_plaster,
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
        }

        // Cascading bougainvillea & ivy over alternating crest bays
        if i % 2 == 1 {
            add_bougainvillea_cascade(b, pm[0], y0_top.min(y1_top) + 0.25, pm[1], -nx, -nz, hash_xz(pm[0], pm[1], 0xB006), i % 4 == 1);
        }
    }
}

/// Iconic Lombard Street 1000-block flanking garden retaining curbs, low black wrought-iron loop
/// borders, trimmed boxwood hedges, pastel pink/lavender/cream hydrangeas, and flanking brick stairs.
fn build_lombard_crooked_edges(
    b: &mut Buckets,
    std: &RussianHillStandards,
    surface_at: &dyn Fn(f64, f64) -> f64,
    ground_at: &dyn Fn(f64, f64) -> f64,
    in_building: &dyn Fn(f64, f64) -> bool,
) {
    let k = eo_data::groundscale::scale();
    let a = [LOMBARD_CROOKED_A[0] * k, LOMBARD_CROOKED_A[1] * k];
    let c = [LOMBARD_CROOKED_B[0] * k, LOMBARD_CROOKED_B[1] * k];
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
    let hedge_col = srgb_hex(0x214122);
    let iron_black = srgb_hex(0x1f2225);
    let hydra_palette = [srgb_hex(0xd992ac), srgb_hex(0xb89ad6), srgb_hex(0xe8e2d4), srgb_hex(0xc96b96)];

    // Both north (+1) and south (-1) garden shoulders along the 1000-block
    for side in [-1.0, 1.0] {
        let wall_lat = side * 6.4 * k;
        let hedge_lat = side * 5.75 * k;
        let stair_lat = side * 7.55 * k;
        let step_s = 4.0;
        let n_seg = ((len - 18.0) / step_s).floor().max(1.0) as usize;
        for i in 0..n_seg {
            let s0 = 9.0 + i as f64 * step_s;
            let s1 = s0 + step_s;
            let sm = 0.5 * (s0 + s1);
            let p0 = [a[0] + tx * s0 + nx * wall_lat, a[1] + tz * s0 + nz * wall_lat];
            let p1 = [a[0] + tx * s1 + nx * wall_lat, a[1] + tz * s1 + nz * wall_lat];
            let pm = [a[0] + tx * sm + nx * wall_lat, a[1] + tz * sm + nz * wall_lat];
            if in_building(pm[0], pm[1]) {
                continue;
            }
            let y0 = surface_at(p0[0], p0[1]);
            let y1 = surface_at(p1[0], p1[1]);
            let yb0 = y0.min(ground_at(p0[0], p0[1])) - WALL_EMBED_M;
            let yb1 = y1.min(ground_at(p1[0], p1[1])) - WALL_EMBED_M;
            let wh = std.planter_box_min_m * 0.72; // ~0.55 m garden retaining curb

            // Weathered concrete/brick retaining planter cheek wall
            push_sloped_block(
                &mut b.concrete,
                [p0[0] - nx * 0.14, p0[1] - nz * 0.14],
                [p0[0] + nx * 0.14, p0[1] + nz * 0.14],
                [p1[0] - nx * 0.14, p1[1] - nz * 0.14],
                [p1[0] + nx * 0.14, p1[1] + nz * 0.14],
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
            // Low ornate black wrought-iron garden loop railing atop the retaining curb (matches Lombard photo!)
            b.wires.wire_segment([p0[0], y0 + wh + 0.24, p0[1]], [p1[0], y1 + wh + 0.24, p1[1]], 0.020, iron_black);
            b.wires.wire_segment([p0[0], y0 + wh + 0.12, p0[1]], [p1[0], y1 + wh + 0.12, p1[1]], 0.015, iron_black);
            for pk in 0..4 {
                let pf = (pk as f64 + 0.5) / 4.0;
                let px = p0[0] + (p1[0] - p0[0]) * pf;
                let pz = p0[1] + (p1[1] - p0[1]) * pf;
                let py = y0 + (y1 - y0) * pf;
                b.wires.wire_segment([px, py + wh, pz], [px, py + wh + 0.26, pz], 0.014, iron_black);
            }

            // Trimmed evergreen boxwood border hedge + hydrangea flower clusters inside bed
            let h0 = [a[0] + tx * s0 + nx * hedge_lat, a[1] + tz * s0 + nz * hedge_lat];
            let h1 = [a[0] + tx * s1 + nx * hedge_lat, a[1] + tz * s1 + nz * hedge_lat];
            let hy0 = surface_at(h0[0], h0[1]);
            let hy1 = surface_at(h1[0], h1[1]);
            if !in_building(0.5 * (h0[0] + h1[0]), 0.5 * (h0[1] + h1[1])) {
                push_sloped_block(
                    &mut b.park,
                    [h0[0] - nx * 0.26, h0[1] - nz * 0.26],
                    [h0[0] + nx * 0.26, h0[1] + nz * 0.26],
                    [h1[0] - nx * 0.26, h1[1] - nz * 0.26],
                    [h1[0] + nx * 0.26, h1[1] + nz * 0.26],
                    hy0.min(ground_at(h0[0], h0[1])) - 0.30,
                    hy1.min(ground_at(h1[0], h1[1])) - 0.30,
                    hy0 + 0.58,
                    hy0 + 0.58,
                    hy1 + 0.58,
                    hy1 + 0.58,
                    shade_rgb(hedge_col, 1.08),
                    hedge_col,
                    None,
                );
                // Blooming hydrangea mounds rising behind the boxwood border
                for bk in 0..2 {
                    let bs = s0 + (bk as f64 + 0.5) * (step_s * 0.5);
                    let bx = a[0] + tx * bs + nx * (wall_lat - side * 0.35);
                    let bz = a[1] + tz * bs + nz * (wall_lat - side * 0.35);
                    let by = surface_at(bx, bz) + wh + 0.14;
                    let bh = hash_xz(bx, bz, 0x47D2);
                    let col = hydra_palette[(bh as usize) % hydra_palette.len()];
                    let r = 0.34 + 0.14 * unit_hash(bh, 8);
                    b.park.lathe(bx, bz, &[[0.0, by - 0.12], [r, by + 0.08], [r * 0.78, by + 0.34], [0.0, by + 0.46]], 6, col, None, None);
                }
            }

            // Flanking brick pedestrian stair steps + black tubular handrail along outer Lombard walk
            let st_m = [a[0] + tx * sm + nx * stair_lat, a[1] + tz * sm + nz * stair_lat];
            if !in_building(st_m[0], st_m[1]) {
                let st0 = [a[0] + tx * s0 + nx * stair_lat, a[1] + tz * s0 + nz * stair_lat];
                let st1 = [a[0] + tx * s1 + nx * stair_lat, a[1] + tz * s1 + nz * stair_lat];
                let sy0 = surface_at(st0[0], st0[1]);
                let sy1 = surface_at(st1[0], st1[1]);
                let dy = (sy1 - sy0).abs();
                let n_risers = (dy / std.riser_max_m).ceil().clamp(2.0, 12.0) as usize;
                let step_w = (std.stair_width_min_m * 0.58).max(0.55);
                for ri in 0..n_risers {
                    let f0 = ri as f64 / n_risers as f64;
                    let f1 = (ri + 1) as f64 / n_risers as f64;
                    let fm = 0.5 * (f0 + f1);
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
                        (step_s / n_risers as f64) * 0.52,
                        step_w,
                        ry_bot,
                        ry_top,
                        brick_col,
                        shade_rgb(brick_col, 0.84),
                        Some(&mut b.walk_faces),
                    );
                }
                let rail_h = 0.5 * (std.handrail_h_min_m + std.handrail_h_max_m);
                let rl_lat = stair_lat - side * (step_w - 0.05);
                let rp0 = [a[0] + tx * s0 + nx * rl_lat, sy0 + rail_h, a[1] + tz * s0 + nz * rl_lat];
                let rp1 = [a[0] + tx * s1 + nx * rl_lat, sy1 + rail_h, a[1] + tz * s1 + nz * rl_lat];
                b.wires.wire_segment(rp0, rp1, 0.038, iron_black);
                b.wires.wire_segment([rp0[0], sy0 - 0.15, rp0[2]], rp0, 0.036, iron_black);
            }
        }
    }

    // Iconic Lombard warning signs: "5 MPH" at top (Hyde) and twin "DO NOT ENTER" at bottom (Leavenworth)
    let top_p = [a[0] + tx * 6.5 + nx * (6.2 * k), a[1] + tz * 6.5 + nz * (6.2 * k)];
    if !in_building(top_p[0], top_p[1]) {
        add_street_sign(b, std, top_p[0], top_p[1], tx, tz, nx, nz, surface_at, ground_at, SignKind::Lombard5Mph);
    }
    for side in [-1.0, 1.0] {
        let bot_p = [c[0] - tx * 6.5 + nx * (side * 6.0 * k), c[1] - tz * 6.5 + nz * (side * 6.0 * k)];
        if !in_building(bot_p[0], bot_p[1]) {
            add_street_sign(b, std, bot_p[0], bot_p[1], -tx, -tz, -nx, -nz, surface_at, ground_at, SignKind::DoNotEnter);
        }
    }
}

// ---------------------------------------------------------------------------
// 4. Hyde Street Corner Cafe Awnings, Knee-Wall Plinths & Leveled Parklets
// ---------------------------------------------------------------------------

fn build_hyde_cafe_storefronts(
    b: &mut Buckets,
    std: &RussianHillStandards,
    surface_at: &dyn Fn(f64, f64) -> f64,
    ground_at: &dyn Fn(f64, f64) -> f64,
    in_building: &dyn Fn(f64, f64) -> bool,
) {
    let k = eo_data::groundscale::scale();
    // Hyde St south bearing is 170.8 deg -> unit tangent southward along Hyde: (0.160, 0.987)
    let tx = 0.160;
    let tz = 0.987;
    // Left normal (+n) points east: (-tz, tx) = (-0.987, 0.160) -> negate for east (+0.987, -0.160)
    let east_nx = 0.987;
    let east_nz = -0.160;

    let charcoal_awning = srgb_hex(0x272a2e);
    let iron_dark = srgb_hex(0x232528);
    let brick_plinth = srgb_hex(0x7c4335);
    let cedar_wood = srgb_hex(0x7c5538);
    let soil_dark = srgb_hex(0x3a2e25);
    let planter_green = srgb_hex(0x2b502a);
    let warm_board = srgb_hex(0x2a2d30);

    for (idx, &(pos_s, width_m, face_east, striped)) in HYDE_CAFE_SITES.iter().enumerate() {
        let cx = pos_s[0] * k;
        let cz = pos_s[1] * k;
        // Outward normal from storefront into Hyde St sidewalk
        let nx = east_nx * face_east;
        let nz = east_nz * face_east;

        // Walk out slightly until clear of building interior so awning/plinth hugs the true facade edge
        let mut fx = cx;
        let mut fz = cz;
        for step in 0..8 {
            let px = cx + nx * (step as f64 * 0.65);
            let pz = cz + nz * (step as f64 * 0.65);
            if !in_building(px, pz) {
                fx = px;
                fz = pz;
                break;
            }
        }
        let ys_a = surface_at(fx - tx * (width_m * 0.45), fz - tz * (width_m * 0.45));
        let ys_b = surface_at(fx + tx * (width_m * 0.45), fz + tz * (width_m * 0.45));
        let ys_mid = surface_at(fx, fz);
        let yg_min = ground_at(fx, fz).min(ys_a).min(ys_b);

        // 1) Grounded brick storefront knee-wall plinth (closes any steep-slope facade bottom gap!)
        let plinth_h = 0.68;
        push_sloped_block(
            &mut b.brick,
            [fx - tx * (width_m * 0.46) - nx * 0.20, fz - tz * (width_m * 0.46) - nz * 0.20],
            [fx - tx * (width_m * 0.46) + nx * 0.14, fz - tz * (width_m * 0.46) + nz * 0.14],
            [fx + tx * (width_m * 0.46) - nx * 0.20, fz + tz * (width_m * 0.46) - nz * 0.20],
            [fx + tx * (width_m * 0.46) + nx * 0.14, fz + tz * (width_m * 0.46) + nz * 0.14],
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

        // 2) Sloped storefront cafe awning (charcoal matte fabric or classic SF striped canvas)
        let awn_y_wall = ys_mid.max(ys_a).max(ys_b) + 3.25;
        let awn_y_edge = awn_y_wall - 0.52;
        let awn_proj = 1.48;
        let hw = width_m * 0.46;
        let p0_w = [fx - tx * hw - nx * 0.08, fz - tz * hw - nz * 0.08];
        let p1_w = [fx + tx * hw - nx * 0.08, fz + tz * hw - nz * 0.08];
        let p0_e = [fx - tx * hw + nx * awn_proj, fz - tz * hw + nz * awn_proj];
        let p1_e = [fx + tx * hw + nx * awn_proj, fz + tz * hw + nz * awn_proj];
        let target_mesh = if striped { &mut b.awning_striped } else { &mut b.stucco };
        push_sloped_block(
            target_mesh,
            p0_w,
            p0_e,
            p1_w,
            p1_e,
            awn_y_edge - 0.06,
            awn_y_edge - 0.06,
            awn_y_wall,
            awn_y_edge,
            awn_y_wall,
            awn_y_edge,
            charcoal_awning,
            shade_rgb(charcoal_awning, 0.85),
            None,
        );
        // Hanging vertical valance flap + iron support struts
        push_sloped_block(
            target_mesh,
            [p0_e[0] - nx * 0.04, p0_e[1] - nz * 0.04],
            p0_e,
            [p1_e[0] - nx * 0.04, p1_e[1] - nz * 0.04],
            p1_e,
            awn_y_edge - 0.28,
            awn_y_edge - 0.28,
            awn_y_edge,
            awn_y_edge,
            awn_y_edge,
            awn_y_edge,
            charcoal_awning,
            charcoal_awning,
            None,
        );
        for s in [-0.88, 0.0, 0.88] {
            let sx = fx + tx * hw * s;
            let sz = fz + tz * hw * s;
            b.wires.wire_segment([sx, awn_y_wall - 0.75, sz], [sx + nx * (awn_proj - 0.1), awn_y_edge - 0.04, sz + nz * (awn_proj - 0.1)], 0.026, iron_dark);
        }

        // Warm under-awning storefront practical sconce glow (matches Swensen's golden-hour warmth!)
        b.lights.push(LandmarkLight {
            meshed_lens: false,
            covered_road: false,
            pos: [fx + nx * 0.55, awn_y_edge - 0.12, fz + nz * 0.55],
            base: [fx + nx * 0.55, ys_mid, fz + nz * 0.55],
            colour_linear: [1.0, 0.78, 0.46],
            intensity: 110.0,
            range_m: 12.0,
            decay: 2.0,
            angle: 1.25,
            penumbra: 0.55,
            source_lift_m: 0.04,
        });

        // 3) Sidewalk chalkboard A-frame menu sign tucked cleanly in the commercial frontage zone
        let af_x = fx + tx * (hw * 0.72) + nx * (std.frontage_commercial_m * 0.85);
        let af_z = fz + tz * (hw * 0.72) + nz * (std.frontage_commercial_m * 0.85);
        let af_y = surface_at(af_x, af_z);
        push_oriented_box(&mut b.wood, af_x, af_z, tx, tz, nx, nz, 0.28, 0.18, af_y - 0.10, af_y + 0.92, cedar_wood, cedar_wood, None);
        push_oriented_box(&mut b.steel, af_x, af_z, tx, tz, nx, nz, 0.23, 0.19, af_y + 0.16, af_y + 0.84, warm_board, warm_board, None);

        // 4) Leveled cedar-slat sidewalk cafe parklet / planter bench on alternating cafes
        if idx % 2 == 0 {
            let pk_x = fx + nx * (std.frontage_commercial_m + std.throughway_default_m + 0.85);
            let pk_z = fz + nz * (std.frontage_commercial_m + std.throughway_default_m + 0.85);
            if !in_building(pk_x, pk_z) {
                let pk_len = 2.6;
                let pk_wid = 0.72;
                let py_a = surface_at(pk_x - tx * pk_len, pk_z - tz * pk_len);
                let py_b = surface_at(pk_x + tx * pk_len, pk_z + tz * pk_len);
                let py_top = py_a.max(py_b) + 0.18;
                let py_bot = py_a.min(py_b).min(ground_at(pk_x, pk_z)) - PROP_EMBED_M;
                // Leveled deck + steel leveling skirt (zero floating downhill corner on steep Hyde St!)
                push_oriented_box(&mut b.steel, pk_x, pk_z, tx, tz, nx, nz, pk_len, pk_wid, py_bot, py_top - 0.05, iron_dark, iron_dark, None);
                push_oriented_box(&mut b.wood, pk_x, pk_z, tx, tz, nx, nz, pk_len + 0.04, pk_wid + 0.04, py_top - 0.05, py_top, cedar_wood, shade_rgb(cedar_wood, 0.84), Some(&mut b.walk_faces));
                // End planter boxes + dark evergreen shrubs
                for end in [-1.0, 1.0] {
                    let ex = pk_x + tx * end * (pk_len - 0.34);
                    let ez = pk_z + tz * end * (pk_len - 0.34);
                    push_oriented_box(&mut b.wood, ex, ez, tx, tz, nx, nz, 0.32, pk_wid, py_top, py_top + 0.68, cedar_wood, shade_rgb(cedar_wood, 0.86), None);
                    push_oriented_box(&mut b.planting, ex, ez, tx, tz, nx, nz, 0.26, pk_wid - 0.08, py_top + 0.56, py_top + 0.64, soil_dark, soil_dark, None);
                    b.park.lathe(ex, ez, &[[0.0, py_top + 0.60], [0.34, py_top + 0.78], [0.28, py_top + 1.06], [0.0, py_top + 1.18]], 6, planter_green, None, None);
                }
                // Low cedar bench along street rail + cafe bistro table
                let bx = pk_x + nx * (pk_wid * 0.45);
                let bz = pk_z + nz * (pk_wid * 0.45);
                push_oriented_box(&mut b.wood, bx, bz, tx, tz, nx, nz, pk_len - 0.72, 0.18, py_top + 0.40, py_top + 0.46, cedar_wood, cedar_wood, None);
                push_oriented_box(&mut b.wood, pk_x + nx * (pk_wid - 0.05), pk_z + nz * (pk_wid - 0.05), tx, tz, nx, nz, pk_len - 0.66, 0.05, py_top, py_top + 0.88, cedar_wood, shade_rgb(cedar_wood, 0.82), None);
            }
        }
    }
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
) {
    if span.points.len() < 2 {
        return;
    }
    let cum = cum_lengths(&span.points);
    let total_len = *cum.last().unwrap_or(&0.0);
    let s0 = span.s0.clamp(0.0, total_len);
    let s1 = span.s1.clamp(s0, total_len);
    let usable = s1 - s0;
    if usable < 12.0 {
        return;
    }

    // Measure average and peak grade along this span
    let (p_start, _, _) = sample_poly(&span.points, &cum, s0);
    let (p_end, _, _) = sample_poly(&span.points, &cum, s1);
    let avg_grade = ((surface_at(p_end[0], p_end[1]) - surface_at(p_start[0], p_start[1])) / usable).abs();

    let is_hyde = span.street_name == "Hyde Street";
    let is_lombard = span.street_name == "Lombard Street";
    let is_steep_parking_st = matches!(
        span.street_name.as_str(),
        "Jones Street" | "Filbert Street" | "Green Street" | "Vallejo Street" | "Greenwich Street" | "Taylor Street"
    );

    let granite_col = srgb_hex(0xa29d93);
    let groove_dark = srgb_hex(0x6d6a64);
    let red_curb = srgb_hex(0xa82a26);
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

    for (side_idx, side_sign) in [1.0f64, -1.0f64].into_iter().enumerate() {
        let walk_w = span.walks[side_idx];
        if walk_w < 1.6 {
            continue;
        }
        let curb_lat = side_sign * span.half_width;
        let edge_lat = side_sign * (span.half_width + std.edge_vertical_offset_m.min(walk_w * 0.25));
        let back_lat = side_sign * (span.half_width + walk_w);
        let frontage_lat = side_sign * (span.half_width + (walk_w - std.frontage_zone_m * 0.65).max(0.9));

        let curb_w = std.curb_height_m; // SF standard 6 in (0.152 m) dressed granite curb top width
        let hyd_s = if side_idx == 0 { s0 + 3.2 } else { s1 - 3.2 };

        // -----------------------------------------------------------------
        // A. Dressed Granite Curb Caps (Hyde St & Steep Russian Hill Crest)
        //    + Red No-Parking Curb Paint at Corners & Hydrants (`CaStandards`)
        // -----------------------------------------------------------------
        if is_hyde || avg_grade >= std.steep_rough_grade * 0.75 {
            let step = 3.0;
            let n_curb = (usable / step).ceil().max(1.0) as usize;
            let ds = usable / n_curb as f64;
            for ci in 0..n_curb {
                let cs0 = s0 + ci as f64 * ds;
                let cs1 = cs0 + ds;
                let cs_mid = 0.5 * (cs0 + cs1);
                let (pa, _, na) = sample_poly(&span.points, &cum, cs0);
                let (pb, _, nb) = sample_poly(&span.points, &cum, cs1);
                let inner_a = [pa[0] + na[0] * curb_lat, pa[1] + na[1] * curb_lat];
                let outer_a = [pa[0] + na[0] * (curb_lat + side_sign * curb_w), pa[1] + na[1] * (curb_lat + side_sign * curb_w)];
                let inner_b = [pb[0] + nb[0] * curb_lat, pb[1] + nb[1] * curb_lat];
                let outer_b = [pb[0] + nb[0] * (curb_lat + side_sign * curb_w), pb[1] + nb[1] * (curb_lat + side_sign * curb_w)];
                if in_building(outer_a[0], outer_a[1]) || in_building(outer_b[0], outer_b[1]) {
                    continue;
                }
                let ya = surface_at(outer_a[0], outer_a[1]);
                let yb = surface_at(outer_b[0], outer_b[1]);
                let y_bot_a = ya.min(ground_at(inner_a[0], inner_a[1])) - PROP_EMBED_M;
                let y_bot_b = yb.min(ground_at(inner_b[0], inner_b[1])) - PROP_EMBED_M;

                // Corner & fire-hydrant red no-parking daylighting zone (`no-parking-fire-hydrant` = 4.572 m)
                let dist_end = (cs0 - s0).min(s1 - cs1);
                let is_red_zone = dist_end < std.no_parking_hydrant_m || (cs_mid - hyd_s).abs() <= std.no_parking_hydrant_m * 0.5;
                let top_c = if is_red_zone { red_curb } else { granite_col };
                let side_c = if is_red_zone { shade_rgb(red_curb, 0.88) } else { shade_rgb(granite_col, 0.86) };

                push_sloped_block(
                    &mut b.granite,
                    inner_a,
                    outer_a,
                    inner_b,
                    outer_b,
                    y_bot_a,
                    y_bot_b,
                    ya + 0.018,
                    ya + 0.018,
                    yb + 0.018,
                    yb + 0.018,
                    top_c,
                    side_c,
                    None,
                );
            }
        }

        // -----------------------------------------------------------------
        // B. Steep-Grade Grooved Concrete Sidewalk Traction Bands (grade >= 10%)
        // -----------------------------------------------------------------
        let groove_pitch = std.scoring_grid_m; // 3 ft = 0.914 m (`sidewalk-scoring-grid-sf`)
        let mut s_cur = s0 + 1.2;
        let mut idx_g = 0usize;
        while s_cur < s1 - 1.2 {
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
            s_cur += groove_pitch;
            idx_g += 1;
        }

        // -----------------------------------------------------------------
        // C. Ultra-Steep Stepped Concrete Sidewalk Stair Flights + Pipe Handrails
        //    (grade >= 16%, e.g., Filbert 31.5%, Jones 24%, Green, Vallejo, Greenwich)
        // -----------------------------------------------------------------
        if !is_lombard && usable >= 20.0 {
            let mut st_s = s0 + 5.5;
            while st_s + 7.5 < s1 - 5.5 {
                let flight_len = 6.4;
                let (pa, ta, na) = sample_poly(&span.points, &cum, st_s);
                let (pb, _, nb) = sample_poly(&span.points, &cum, st_s + flight_len);
                let stair_lat = side_sign * (span.half_width + walk_w - 0.62);
                let qa = [pa[0] + na[0] * stair_lat, pa[1] + na[1] * stair_lat];
                let qb = [pb[0] + nb[0] * stair_lat, pb[1] + nb[1] * stair_lat];
                let ya = surface_at(qa[0], qa[1]);
                let yb = surface_at(qb[0], qb[1]);
                let grade = ((yb - ya) / flight_len).abs();

                if grade >= std.steep_rough_grade * 1.55 && !in_building(qa[0], qa[1]) && !in_building(qb[0], qb[1]) {
                    let stair_w = std.stair_width_min_m.min(walk_w * 0.42).max(0.86);
                    let half_sw = stair_w * 0.5;
                    let total_rise = (yb - ya).abs();
                    let n_steps = (total_rise / (std.riser_max_m * 0.90)).ceil().clamp(4.0, 14.0) as usize;
                    let step_run = (flight_len / n_steps as f64).max(std.tread_min_m);
                    let actual_steps = ((flight_len / step_run).floor() as usize).max(3);

                    for k in 0..actual_steps {
                        let f0 = k as f64 / actual_steps as f64;
                        let f1 = (k + 1) as f64 / actual_steps as f64;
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
                    let land_s = if yb > ya { st_s - 0.65 } else { st_s + flight_len + 0.65 };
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
                    // Top rail + mid safety rail
                    b.wires.wire_segment([ra[0], rya + rail_h, ra[1]], [rb[0], ryb + rail_h, rb[1]], 0.042, pipe_galv);
                    b.wires.wire_segment([ra[0], rya + rail_h * 0.52, ra[1]], [rb[0], ryb + rail_h * 0.52, rb[1]], 0.034, pipe_galv);
                    // Vertical stanchion posts + cast flange baseplates rooted into the concrete
                    let n_posts = 4usize;
                    for pi in 0..=n_posts {
                        let pf = pi as f64 / n_posts as f64;
                        let px = ra[0] + (rb[0] - ra[0]) * pf;
                        let pz = ra[1] + (rb[1] - ra[1]) * pf;
                        let py = rya + (ryb - rya) * pf;
                        b.wires.wire_segment([px, py - 0.16, pz], [px, py + rail_h, pz], 0.038, pipe_galv);
                        b.steel.lathe(px, pz, &[[0.068, py - 0.06], [0.068, py + 0.02], [0.0, py + 0.02]], 6, pipe_galv, None, None);
                    }
                    report.stair_flights += 1;
                    st_s += 16.5;
                } else {
                    st_s += 8.0;
                }
            }
        }

        // -----------------------------------------------------------------
        // D. Stepped Victorian/Edwardian Stoops, Retaining Walls, Wrought-Iron
        //    Entry Gates, Planters, Fire Escapes, and Leveled Hillside Garage Aprons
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

            // Check whether a building wall sits right behind this frontage station
            let probe_bldg_x = p[0] + n[0] * (span.half_width + walk_w + 1.6) * side_sign;
            let probe_bldg_z = p[1] + n[1] * (span.half_width + walk_w + 1.6) * side_sign;
            let has_building = in_building(probe_bldg_x, probe_bldg_z);

            if has_building && !in_building(fx, fz) && !is_lombard {
                let ys_c = surface_at(fx, fz);
                let ys_prev = surface_at(fx - t[0] * 2.2, fz - t[1] * 2.2);
                let ys_next = surface_at(fx + t[0] * 2.2, fz + t[1] * 2.2);
                let local_grade = ((ys_next - ys_prev) / 4.4).abs();
                let y_low = ys_prev.min(ys_next).min(ys_c).min(ground_at(fx, fz));

                // Alternate between (0) Leveled Garage Driveway Apron w/ steel plate,
                // (1) Stepped Victorian/Edwardian Entry Stoop w/ gate & planters,
                // (2) Stepped Masonry/Stucco Retaining Wall w/ hedge & fire escape above.
                let mode = (h as usize) % 3;

                if mode == 0 && !is_hyde {
                    // --- Leveled Hillside Garage Driveway Apron + Flush Checkered Steel Plate (`CaStandards`) ---
                    let cut_half = std.driveway_cut_m * 0.5;
                    let flare = std.driveway_flare_m;
                    let apron_d = std.driveway_apron_depth_m;
                    let cx = p[0] + n[0] * (curb_lat + side_sign * (apron_d * 0.55));
                    let cz = p[1] + n[1] * (curb_lat + side_sign * (apron_d * 0.55));
                    let yc_a = surface_at(cx - t[0] * cut_half, cz - t[1] * cut_half);
                    let yc_b = surface_at(cx + t[0] * cut_half, cz + t[1] * cut_half);
                    let y_apron = 0.5 * (yc_a + yc_b) + std.driveway_lip_m;
                    let y_bot = yc_a.min(yc_b).min(ground_at(cx, cz)) - PROP_EMBED_M;

                    // Concrete apron slab stepping cleanly into the sloped walk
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
                    // Flared concrete wings on both sides (`driveway-apron-sf` flareEachSide = 0.457 m)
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
                    // Flush checkered galvanized steel transition ramp plate on steep grades (iconic Russian Hill!)
                    if local_grade >= std.steep_rough_grade * 0.8 {
                        let px = p[0] + n[0] * (curb_lat + side_sign * 0.14);
                        let pz = p[1] + n[1] * (curb_lat + side_sign * 0.14);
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
                    // Linear galvanized trench drain grate at the garage threshold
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
                    report.driveways += 1;
                } else if mode == 1 {
                    // --- Stepped Victorian / Edwardian Entry Stoop + Gate Piers + Planters ---
                    let stoop_hw = (std.stair_width_min_m * 0.78).max(0.75);
                    let stoop_rise = (0.58 + unit_hash(h, 8) * 0.32).min(0.90);
                    let n_risers = (stoop_rise / std.riser_max_m).ceil().clamp(3.0, 5.0) as usize;
                    let riser_h = stoop_rise / n_risers as f64;
                    let tread_d = std.tread_min_m * 1.12;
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

                    // Flanking stepped stucco/stone cheek piers with pyramidal caps (980 Green St / 1918 Jones St!)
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
                        // Molded cast-stone pier cap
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
                        // Wrought-iron stair side handrail
                        let r0 = [fx + t[0] * ps * (stoop_hw + 0.05) + out_nx * (n_risers as f64 * tread_d), ys_c + rail_h, fz + t[1] * ps * (stoop_hw + 0.05) + out_nz * (n_risers as f64 * tread_d)];
                        let r1 = [fx + t[0] * ps * (stoop_hw + 0.05), ys_c + stoop_rise + rail_h, fz + t[1] * ps * (stoop_hw + 0.05)];
                        b.wires.wire_segment(r0, r1, 0.032, iron_black);
                        b.wires.wire_segment([r0[0], ys_c - 0.10, r0[2]], r0, 0.028, iron_black);

                        // Terracotta or dark ceramic entry planter flanking the stoop
                        let pl_x = pier_x + t[0] * ps * 0.44;
                        let pl_z = pier_z + t[1] * ps * 0.44;
                        let pl_y = surface_at(pl_x, pl_z);
                        let pot_c = if (h & 8) != 0 { terracotta } else { srgb_hex(0x363b3e) };
                        b.brick.lathe(
                            pl_x,
                            pl_z,
                            &[[0.16, pl_y - 0.14], [0.22, pl_y + 0.42], [0.24, pl_y + 0.48], [0.0, pl_y + 0.46]],
                            8,
                            pot_c,
                            None,
                            None,
                        );
                        b.park.lathe(
                            pl_x,
                            pl_z,
                            &[[0.0, pl_y + 0.42], [0.28, pl_y + 0.62], [0.24, pl_y + 0.88], [0.0, pl_y + 0.98]],
                            6,
                            srgb_hex(0x285228),
                            None,
                            None,
                        );
                    }

                    // Ornate black wrought-iron residential entry gate spanning top of stoop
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
                    report.stoops += 1;
                } else {
                    // --- Stepped Retaining Plinth Wall + Hedge/Wood Gate + Upper Wrought-Iron Fire Escape ---
                    let rw_hl = 2.4;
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
                    // Trimmed evergreen hedge or slatted cedar fence atop the retaining wall
                    if (h & 16) == 0 {
                        push_oriented_box(
                            &mut b.park,
                            fx - out_nx * 0.24,
                            fz - out_nz * 0.24,
                            t[0],
                            t[1],
                            out_nx,
                            out_nz,
                            rw_hl - 0.12,
                            0.28,
                            ys_c + rw_h - 0.10,
                            ys_c + rw_h + 0.72,
                            srgb_hex(0x284b26),
                            srgb_hex(0x1f3d1e),
                            None,
                        );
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

                    // Iconic SF black wrought-iron fire escape balcony + angled ladder on Edwardian facades
                    if (h & 32) != 0 {
                        let fe_proj = 0.82;
                        let fe_hw = 1.25;
                        for level in 0..2 {
                            let fy = ys_c + 4.3 + level as f64 * 3.25;
                            let cx = fx + out_nx * (fe_proj * 0.5);
                            let cz = fz + out_nz * (fe_proj * 0.5);
                            // Steel grate balcony deck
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
                                fy - 0.07,
                                fy,
                                iron_black,
                                iron_black,
                                None,
                            );
                            // Balcony rail + vertical pickets (wire pipeline for zero aliasing)
                            let fl = [fx - t[0] * fe_hw + out_nx * fe_proj, fy + 0.96, fz - t[1] * fe_hw + out_nz * fe_proj];
                            let fr = [fx + t[0] * fe_hw + out_nx * fe_proj, fy + 0.96, fz + t[1] * fe_hw + out_nz * fe_proj];
                            let bl = [fx - t[0] * fe_hw, fy + 0.96, fz - t[1] * fe_hw];
                            let br = [fx + t[0] * fe_hw, fy + 0.96, fz + t[1] * fe_hw];
                            b.wires.wire_segment(fl, fr, 0.024, iron_black);
                            b.wires.wire_segment(bl, fl, 0.024, iron_black);
                            b.wires.wire_segment(br, fr, 0.024, iron_black);
                            for pk in 0..=8 {
                                let pf = pk as f64 / 8.0;
                                let px = fl[0] + (fr[0] - fl[0]) * pf;
                                let pz = fl[2] + (fr[2] - fl[2]) * pf;
                                b.wires.wire_segment([px, fy, pz], [px, fy + 0.96, pz], 0.014, iron_black);
                            }
                            // Diagonal connecting fire-escape stair stringers between floors
                            if level == 0 {
                                let top_y = fy + 3.25;
                                b.wires.wire_segment(
                                    [fx - t[0] * (fe_hw * 0.55) + out_nx * (fe_proj * 0.55), fy + 0.1, fz - t[1] * (fe_hw * 0.55) + out_nz * (fe_proj * 0.55)],
                                    [fx + t[0] * (fe_hw * 0.55) + out_nx * (fe_proj * 0.55), top_y, fz + t[1] * (fe_hw * 0.55) + out_nz * (fe_proj * 0.55)],
                                    0.032,
                                    iron_black,
                                );
                            }
                        }
                    }

                    // Occasional Recology blue/green/charcoal bins tucked neatly beside the retaining wall
                    if (h & 64) != 0 {
                        let bx = fx + t[0] * (rw_hl + 0.65) + out_nx * 0.36;
                        let bz = fz + t[1] * (rw_hl + 0.65) + out_nz * 0.36;
                        if !in_building(bx, bz) {
                            add_recology_bins(b, bx, bz, t[0], t[1], out_nx, out_nz, surface_at, ground_at, h);
                        }
                    }
                }
            }

            lot_s += lot_pitch;
            lot_idx += 1;
        }

        // -----------------------------------------------------------------
        // E. Neighborhood Curb-Edge Assets: SF White/Color-Cap Fire Hydrants,
        //    Weathered Timber Utility Poles + Yellow Reflectors + Overhead Wires,
        //    "PARK AT 90 DEGREES" Signs, and Hillside Street Trees in Cutouts
        // -----------------------------------------------------------------
        // 1) SF Fire Hydrant near one end of each block (paired with red curb zone above!)
        let (hp, _, hn) = sample_poly(&span.points, &cum, hyd_s);
        let hx = hp[0] + hn[0] * edge_lat;
        let hz = hp[1] + hn[1] * edge_lat;
        if !in_building(hx, hz) && !is_lombard {
            let green_cap = (hash_xz(hx, hz, 0x47D0) & 3) != 0; // SF residential hydrants: ~75% green/low-pressure or blue
            add_sf_fire_hydrant(b, hx, hz, hn[0] * side_sign, hn[1] * side_sign, surface_at, ground_at, green_cap);
            report.hydrants += 1;
        }

        // 2) Weathered Timber Utility Poles + 3 Yellow Reflectors + Overhead Wire Spans (one side per residential hill street)
        if side_idx == 0 && !is_lombard && usable >= 28.0 {
            let pole_pitch = 34.0;
            let mut prev_top: Option<V3> = None;
            let mut ps = s0 + 11.0;
            let mut p_idx = 0usize;
            while ps < s1 - 9.0 {
                let (pp, pt, pn) = sample_poly(&span.points, &cum, ps);
                let px = pp[0] + pn[0] * edge_lat;
                let pz = pp[1] + pn[1] * edge_lat;
                if !in_building(px, pz) {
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
                        // Sagging overhead conductor triad connecting sequential utility poles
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
                    report.utility_poles += 1;
                    p_idx += 1;
                }
                ps += pole_pitch;
            }
        }

        // 3) "PARK AT 90 DEGREES" + Residential Permit Parking signs on steep hillside blocks
        if is_steep_parking_st && avg_grade >= std.steep_rough_grade * 0.9 && usable >= 24.0 {
            let sign_s = s0 + usable * 0.36;
            let (sp, st, sn) = sample_poly(&span.points, &cum, sign_s);
            let sx = sp[0] + sn[0] * edge_lat;
            let sz = sp[1] + sn[1] * edge_lat;
            if !in_building(sx, sz) {
                add_street_sign(b, std, sx, sz, st[0], st[1], sn[0] * side_sign, sn[1] * side_sign, surface_at, ground_at, SignKind::Park90Deg);
            }
        }

        // 4) Hillside Street Trees in Leveled Rectangular Concrete Cutouts (`street-tree-basin-sf`)
        if walk_w >= std.tree_min_sidewalk_m && !is_lombard && usable >= 24.0 {
            let tree_pitch = std.tree_spacing_small_m[1] * 2.85; // ~17.4 m stately Russian Hill spacing
            let tree_lat = side_sign * (span.half_width + std.tree_curb_to_basin_m + std.tree_basin_across_m * 0.5);
            let mut ts = s0 + 9.5;
            while ts < s1 - 9.5 {
                // Respect hydrant clearance (`street-tree-spacing-sf` hydrant = 1.524 m)
                if (ts - hyd_s).abs() >= std.tree_hydrant_clear_m + 1.2 {
                    let (tp, tt, tn) = sample_poly(&span.points, &cum, ts);
                    let tx_p = tp[0] + tn[0] * tree_lat;
                    let tz_p = tp[1] + tn[1] * tree_lat;
                    if !in_building(tx_p, tz_p) {
                        add_hillside_street_tree(
                            b,
                            std,
                            tx_p,
                            tz_p,
                            tt[0],
                            tt[1],
                            tn[0] * side_sign,
                            tn[1] * side_sign,
                            surface_at,
                            ground_at,
                            hash_xz(tx_p, tz_p, 0x72EE),
                        );
                        report.trees += 1;
                    }
                }
                ts += tree_pitch;
            }
        }
    }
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
    report: Report,
}

fn cache_key(
    spans: &[StreetSpan],
    surface_at: &dyn Fn(f64, f64) -> f64,
    ground_at: &dyn Fn(f64, f64) -> f64,
) -> String {
    let mut h = Sha256::new();
    h.update(CACHE_MAGIC);
    h.update(CACHE_FORMAT.to_le_bytes());
    h.update(SOURCE_BYTES);
    let s = eo_data::groundscale::scale();
    h.update(s.to_bits().to_le_bytes());
    h.update((spans.len() as u64).to_le_bytes());
    for sp in spans {
        h.update(sp.street_name.as_bytes());
        h.update(sp.half_width.to_bits().to_le_bytes());
        h.update(sp.walks[0].to_bits().to_le_bytes());
        h.update(sp.walks[1].to_bits().to_le_bytes());
        if let Some(p) = sp.points.first() {
            h.update(((p[0] * 10.0).round() as i64).to_le_bytes());
            h.update(((p[1] * 10.0).round() as i64).to_le_bytes());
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
    Some(BuiltRussianHill { landmarks, structures, lights, walk_faces: blob.walk_faces, report })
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
        cache_root.map(|root| cache_path(root, &cache_key(&owned_rh, surface_at, ground_at)))
    } else {
        None
    };

    if let Some(p) = c_path.as_deref()
        && let Some(mut cached) = try_read_cache(p)
    {
        cached.report.build_ms = t0.elapsed().as_secs_f64() * 1e3;
        eprintln!(
            "startup: russian-hill-detail warm {:.1} ms ({} tris, {} wire tris, {} lights, {} walk faces)",
            cached.report.build_ms,
            cached.report.triangles,
            cached.report.wire_triangles,
            cached.report.lights,
            cached.report.walk_faces
        );
        return Ok(cached);
    }

    let ca = CaStandards::bundled()?;
    let std = RussianHillStandards::load(&ca)?;
    let mut buckets = Buckets::new();
    let mut report = Report::default();

    // 1. Powell-Hyde cable car trackway + SFMTA Cable Car Stop signs along Hyde St
    let cable_ways = load_hyde_cable_car_ways(repo_root);
    report.cable_car_metres = build_cable_car_tracks(&mut buckets, &cable_ways, surface_at, rail_lift_m.max(0.014));
    let k = eo_data::groundscale::scale();
    for &(stop_pos, _name) in &CABLE_CAR_STOPS {
        // Place maroon SFMTA Cable Car Stop sign on east/west Hyde curb edge clear of junction
        let sx = stop_pos[0] * k + 6.1 * k;
        let sz = stop_pos[1] * k + 5.8 * k;
        if !in_building(sx, sz) {
            add_street_sign(&mut buckets, &std, sx, sz, 0.160, 0.987, 0.987, -0.160, surface_at, ground_at, SignKind::CableCarStop);
        }
    }

    // 2. Iconic Vallejo Street classical balustrade retaining wall & Lombard St 1000-block garden edges
    build_vallejo_balustrade(&mut buckets, &std, surface_at, ground_at, in_building);
    build_lombard_crooked_edges(&mut buckets, &std, surface_at, ground_at, in_building);

    // 3. Hyde St corner cafe awnings, brick knee walls & leveled sidewalk parklets
    build_hyde_cafe_storefronts(&mut buckets, &std, surface_at, ground_at, in_building);

    // 4. Per-span steep-hillside streetscape details across all Russian Hill streets
    let mut seen_keys: HashMap<(i64, i64), bool> = HashMap::new();
    for sp in &owned_rh {
        if let Some(p0) = sp.points.first() {
            let key = ((p0[0] * 2.0).round() as i64, (p0[1] * 2.0).round() as i64);
            if seen_keys.insert(key, true).is_some() {
                continue;
            }
        }
        build_steep_street_span(&mut buckets, &mut report, &std, sp, surface_at, ground_at, in_building);
    }

    let mut built = buckets.finish(report);
    built.report.build_ms = t0.elapsed().as_secs_f64() * 1e3;

    if let Some(p) = c_path.as_deref()
        && let Err(e) = write_cache(p, &built)
    {
        eprintln!("warning: russian-hill-detail cache write failed ({e:#})");
    }

    eprintln!(
        "startup: russian-hill-detail cold {:.1} ms ({} tris, {} wire tris, {} stairs, {} stoops, {} drives, {} hydrants, {} poles, {} trees, {:.0} m cable car rails)",
        built.report.build_ms,
        built.report.triangles,
        built.report.wire_triangles,
        built.report.stair_flights,
        built.report.stoops,
        built.report.driveways,
        built.report.hydrants,
        built.report.utility_poles,
        built.report.trees,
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
            // Filbert St ultra-steep 31.5% block (Hyde -> Leavenworth)
            StreetSpan {
                street_name: "Filbert Street".into(),
                highway: "residential".into(),
                points: vec![[12.6 * s, -2448.0 * s], [157.5 * s, -2471.0 * s]],
                half_width: 5.5 * s,
                walks: [4.57 * s, 4.57 * s],
                s0: 6.0,
                s1: 140.0,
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
            },
            // Hyde St cable car & cafe corridor (Lombard -> Green)
            StreetSpan {
                street_name: "Hyde Street".into(),
                highway: "tertiary".into(),
                points: vec![[-20.3 * s, -2653.2 * s], [46.1 * s, -2241.7 * s]],
                half_width: 5.8 * s,
                walks: [4.57 * s, 4.57 * s],
                s0: 6.0,
                s1: 405.0,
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

        // Real Russian Hill spans covering Hyde, Filbert (31.5% grade), Lombard, Jones, Vallejo, Green
        let real_spans = vec![
            StreetSpan { street_name: "Hyde Street".into(), highway: "tertiary".into(), points: vec![[-36.6 * s, -2755.4 * s], [62.9 * s, -2137.4 * s]], half_width: 5.8 * s, walks: [4.57 * s, 4.57 * s], s0: 6.0, s1: 615.0 },
            StreetSpan { street_name: "Filbert Street".into(), highway: "residential".into(), points: vec![[12.6 * s, -2448.0 * s], [302.0 * s, -2493.8 * s]], half_width: 5.5 * s, walks: [4.57 * s, 4.57 * s], s0: 6.0, s1: 280.0 },
            StreetSpan { street_name: "Jones Street".into(), highway: "residential".into(), points: vec![[269.2 * s, -2700.2 * s], [361.8 * s, -2186.4 * s]], half_width: 5.5 * s, walks: [4.57 * s, 4.57 * s], s0: 6.0, s1: 510.0 },
            StreetSpan { street_name: "Vallejo Street".into(), highway: "residential".into(), points: vec![[62.9 * s, -2137.4 * s], [497.1 * s, -2205.3 * s]], half_width: 5.5 * s, walks: [4.57 * s, 4.57 * s], s0: 6.0, s1: 425.0 },
            StreetSpan { street_name: "Green Street".into(), highway: "residential".into(), points: vec![[46.1 * s, -2241.7 * s], [480.2 * s, -2310.9 * s]], half_width: 5.5 * s, walks: [4.57 * s, 4.57 * s], s0: 6.0, s1: 425.0 },
            StreetSpan { street_name: "Lombard Street".into(), highway: "residential".into(), points: vec![[-20.3 * s, -2653.2 * s], [124.3 * s, -2677.9 * s]], half_width: 5.0 * s, walks: [3.66 * s, 3.66 * s], s0: 6.0, s1: 140.0 },
        ];

        let built = build(&paths.repo_root, None, &real_spans, &real_ground, &real_ground, &|_, _| false, 0.016)
            .expect("real SF DEM Russian Hill build");
        assert!(built.report.triangles > 50_000);
        assert!(built.report.stair_flights >= 10, "expected >=10 real ultra-steep stair flights, got {}", built.report.stair_flights);
        assert!(built.report.cable_car_metres > 500.0);
        assert!(built.report.hydrants >= 10);
        assert!(built.report.utility_poles >= 20);
        assert!(built.report.trees >= 40);
        assert!(!built.walk_faces.is_empty());

        // Check every vertex against real USGS DEM: zero NaNs, zero wild vertical excursions, deep foundation embedding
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
        )
        .expect("disabled build");
        assert!(built.landmarks.is_empty());
        assert!(built.structures.is_empty());
        assert!(built.lights.is_empty());
        assert!(built.walk_faces.is_empty());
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

        // Simulate buildings lining the outer back of sidewalks so stoops, driveways & retaining walls build
        let spans = sample_steep_spans();
        let in_bldg = |x: f64, z: f64| -> bool {
            // Building frontage starts ~10.8 m off Filbert/Jones/Hyde centerlines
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
        )
        .expect("cold build");

        assert!(!cold.report.from_cache);
        assert_eq!(cold.landmarks.len(), 1);
        assert!(cold.report.triangles > 3_000, "expected rich Russian Hill geometry, got {}", cold.report.triangles);
        assert!(cold.report.wire_triangles > 200);
        assert!(cold.report.stair_flights >= 4);
        assert!(cold.report.stoops >= 2);
        assert!(cold.report.driveways >= 2);
        assert!(cold.report.hydrants >= 4);
        assert!(cold.report.utility_poles >= 4);
        assert!(cold.report.trees >= 6);
        assert!(cold.report.cable_car_metres > 500.0, "Powell-Hyde cable car trackway must be built");
        assert!(!cold.walk_faces.is_empty(), "stepped stairs and stoops must emit walkable faces");
        assert!(!cold.lights.is_empty(), "Vallejo lanterns and Hyde cafes must emit practical lights");

        // Verify every non-wire draw uses a standard 4K CC0 suffix and has finite vertices + grounded skirt
        let lm = &cold.landmarks[0];
        let valid_suffixes = [":precast", ":concrete", ":granite", ":stone", ":brick", ":stucco", ":wood", ":steel", ":metal", ":planting", ":park", ":asphalt"];
        for d in &lm.draws {
            let full_key = format!("landmark:{}:{}", lm.id, d.key);
            assert!(
                valid_suffixes.iter().any(|suf| full_key.ends_with(suf)),
                "draw key `{full_key}` must end with a shared 4K CC0 material suffix"
            );
            assert!(d.mesh.positions.iter().all(|v| v.is_finite()), "non-finite position in {}", d.key);
            assert!(d.mesh.normals.iter().all(|v| v.is_finite()), "non-finite normal in {}", d.key);
        }

        // Verify solid retaining/stair structures embed below steep ground (zero floating foundations!)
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
        )
        .expect("warm build");
        assert!(warm.report.from_cache, "second launch must hit disk cache");
        assert_eq!(warm.report.triangles, cold.report.triangles);
        assert_eq!(warm.report.wire_triangles, cold.report.wire_triangles);
        assert_eq!(warm.lights.len(), cold.lights.len());
        assert_eq!(warm.walk_faces.len(), cold.walk_faces.len());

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
        )
        .expect("cache bypass build");
        assert!(!bypass.report.from_cache);
        assert_eq!(bypass.report.triangles, cold.report.triangles);

        let _ = std::fs::remove_dir_all(&tmp_cache);
        clear_override();
        clear_cache_override();
    }
}
