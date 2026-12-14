//! Market Street corridor photorealism and 1:1 San Francisco streetscape detail
//! (`--no-market-street-detail` disables all geometry, walkable island decks, and
//! shelter/kiosk night lights, cleanly restoring previous output).
//!
//! Grounded directly in California street standards (`CaStandards`,
//! `scripts/world-data/sources/california-street-standards.json`), OpenStreetMap
//! surveyed geometry (`sf-city.json.gz`, `sf-rail-platforms.json`,
//! `sf-rail-tunnels.json`, `sf-subway.json`), and open-licensed eye-level
//! Market Street photography (Wikimedia Commons CC0 / CC BY / CC BY-SA):
//!
//! 1. **Muni F-Market & Bus Boarding Islands** (all surveyed Market Street
//!    platforms in `sf-rail-platforms.json` from The Embarcadero to Octavia):
//!    dressed Sierra granite curb coping (`curb-height-sf-standard`), terracotta
//!    herringbone brick deck (walkable via `promenade_surfaces`), safety-yellow
//!    trackside warning border + 3D ADA truncated-dome detectable warning strips
//!    (`detectable-warning-size`, `detectable-warning-dome-geometry`), raised
//!    wheelchair mini-high boarding platforms (`wc == "designated"`) with 1:12
//!    ADA access ramps (`curb-ramp-running-slope-sf`) and brushed-steel handrails,
//!    iconic SF JCDecaux undulating golden-yellow wave-canopy transit shelters
//!    with translucent tempered-glass windscreens, perforated metal benches,
//!    backlit route/ad vitrines + night downlights, dark-bronze NextMuni vertical
//!    totems, and black inverted-U tubular steel pedestrian barriers
//!    (`minor-sidewalk-encroachment-heights-sf`).
//! 2. **Extended F-Market Surface Streetcar Rails & Red Transit Lanes**:
//!    continues EN 14811 59R2 girder groove tracks + concrete trackway bed along
//!    Market Street beyond `tram::CORRIDOR_M` (1500 m) all the way to Octavia
//!    Blvd with zero overlap against `tram.rs`, plus weathered terracotta-red
//!    Muni transit-only lane surfacing and flush cast-iron street manholes.
//! 3. **Market Street Sidewalk Craft**:
//!    dressed Sierra granite curb block coping with mortar joints
//!    (`curb-construction-joint-sf`), deterministic grey poured-concrete utility
//!    patch slabs (`sidewalk-scoring-grid-sf`), flush steel PG&E/SFPUC sidewalk
//!    vault hatches, and concrete tree-well collars.
//! 4. **Signature SF Market Street Furniture & Powell Turnaround**:
//!    dark hunter-green cylindrical JCDecaux advertising kiosks (Morris columns)
//!    with ribbed bell domes and backlit poster drums, paired Bigbelly solar
//!    compactor trash/recycling stations, clustered dark-green multi-bay SF
//!    pedestal newsrack banks, white SF fire hydrants with blue/red bonnets,
//!    hanging floral baskets on Path of Gold lamp zones, and the Powell Street
//!    cable-car wooden-plank turntable deck & chained granite bollards — all
//!    clear of `sf-subway.json` station stairwells, curb ramps, and throughway
//!    zones (`sidewalk-throughway-zone-sf`).
//! 5. **Ground-Floor Market Street Storefront Depth**:
//!    along surveyed Market Street commercial frontages (`detailBuildings`),
//!    grounded stone/glazed-tile stall riser plinths & pilasters, 3D dark-bronze
//!    mullion frames & recessed entry shadows, cantilevered dark-steel canopies
//!    and sloped woven-fabric awnings (`>= 2.55 m` clear headroom, within
//!    SF frontage projection limits), vertical black architectural building
//!    banners, projecting blade signs, and terracotta storefront planter pots.
//!
//! Every surface tags into existing shared 4K CC0 PBR materials
//! (`kit-material-specs.json` or `eo_render::cc0::structure_class_for`).

use crate::LandmarkLight;
use crate::data::Material;
use crate::geometry::{ALL, Faces, Frozen, MeshArrays, NO_BOTTOM, Rgb, V3, orient_ring, signed_area, srgb_hex};
use crate::set::{Structure, plain_material};
use crate::subway;
use crate::tram;
use crate::transit_stops::{self, Platform};
use anyhow::{Context, Result, ensure};
use eo_data::CaStandards;
use serde::Deserialize;
use sha2::{Digest, Sha256};
use std::collections::HashSet;
use std::f64::consts::{PI, TAU};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU8, Ordering};
use std::time::Instant;

/// Command-line kill switch (`eo-app --no-market-street-detail`) restoring previous output.
pub const SWITCH: &str = "--no-market-street-detail";
/// Explicit enable switch (`eo-app --market-street-detail`).
pub const ENABLE_SWITCH: &str = "--market-street-detail";
/// Cache bypass switch (`eo-app --no-market-street-detail-cache`) forcing a cold rebuild.
pub const NO_CACHE_SWITCH: &str = "--no-market-street-detail-cache";

const CACHE_DIR: &str = "market-street-detail";
const CACHE_MAGIC: &[u8; 8] = b"EOMSDT01";
const CACHE_FORMAT: u32 = 1;
const SOURCE_SELF: &[u8] = include_bytes!("market_street_detail.rs");

/// Whether the build-once startup disk cache is enabled (`--no-market-street-detail-cache` disables reads).
pub fn cache_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| !std::env::args().any(|a| a == NO_CACHE_SWITCH))
}

// 0 = read CLI args, 1 = forced off, 2 = forced on (for deterministic unit tests).
static OVERRIDE: AtomicU8 = AtomicU8::new(0);

/// Explicitly enable or disable Market Street detail (for tests and CLI wiring).
pub fn set_enabled(on: bool) {
    OVERRIDE.store(if on { 2 } else { 1 }, Ordering::Relaxed);
}

/// Restore default CLI-driven toggle state.
pub fn clear_override() {
    OVERRIDE.store(0, Ordering::Relaxed);
}

/// Whether Market Street detail is active (default ON; `--no-market-street-detail` turns it off).
pub fn enabled() -> bool {
    match OVERRIDE.load(Ordering::Relaxed) {
        1 => false,
        2 => true,
        _ => {
            static CLI_ON: OnceLock<bool> = OnceLock::new();
            *CLI_ON.get_or_init(|| {
                let mut on = true;
                for a in std::env::args() {
                    if a == SWITCH {
                        on = false;
                    } else if a == ENABLE_SWITCH {
                        on = true;
                    }
                }
                on
            })
        }
    }
}

/// Surveyed Market Street bounding endpoints (1:1 metres from `sf-city.json.gz`,
/// scaled at runtime via `eo_data::groundscale::plan`).
/// - Start: Market & The Embarcadero (`37.79487, -122.39432`).
/// - End:   Market & Octavia Boulevard (`37.77187, -122.42332`).
const MARKET_START_SURVEYED: [f64; 2] = [2206.4, -1865.1];
const MARKET_END_SURVEYED: [f64; 2] = [-345.3, 678.3];

/// Surveyed Powell Street cable-car turntable center (`sf-city.json.gz` railWays
/// 680987099 / 680987100 junction at Market & Powell).
const POWELL_TURNTABLE_SURVEYED: [f64; 2] = [1028.5, -744.5];

/// Clear radius (m) kept around every mapped BART/Muni subway stairwell entrance
/// in `sf-subway.json` so street furniture and patches never obstruct stairwells.
const SUBWAY_CLEARANCE_M: f64 = 9.5;

/// California street standards values read through `eo_data::CaStandards`.
#[derive(Clone, Copy, Debug)]
pub struct MarketStandards {
    /// SF standard curb height (`curb-height-sf-standard`, 0.152 m).
    pub curb_height: f64,
    /// Granite curb segment joint pitch (`curb-construction-joint-sf.returnSegmentMin`, 1.524 m).
    pub curb_joint_m: f64,
    /// Sidewalk scoring grid (`sidewalk-scoring-grid-sf`, 0.914 m).
    pub scoring_grid_m: f64,
    /// Clear offset from curb face to vertical elements (`sidewalk-edge-zone-sf.verticalElementOffsetFromCurb`, 0.457 m).
    pub edge_offset_m: f64,
    /// Minimum unobstructed pedestrian throughway (`sidewalk-throughway-zone-sf.default`, 1.829 m).
    pub throughway_min_m: f64,
    /// Commercial building frontage zone (`sidewalk-frontage-zone-sf.commercialMin`, 0.61 m).
    pub frontage_zone_m: f64,
    /// Furnishing zone minimum with trees (`sidewalk-furnishing-zone-sf.withTreesMin`, 0.914 m).
    pub furnishing_zone_m: f64,
    /// ADA detectable warning depth (`detectable-warning-size.depthMin`, 0.914 m).
    pub tactile_depth_m: f64,
    /// Truncated dome height (`detectable-warning-dome-geometry.height` midpoint, 0.0055 m).
    pub dome_height_m: f64,
    /// SF dome spacing (`detectable-warning-dome-geometry.spacingSF` midpoint, 0.0425 m).
    pub dome_spacing_m: f64,
    /// Curb ramp maximum constructed slope (`curb-ramp-running-slope-sf.constructedMax`, 0.0833 = 1:12).
    pub ramp_max_slope: f64,
    /// Curb ramp minimum width (`curb-ramp-width.sfMin`, 1.219 m).
    pub ramp_min_width_m: f64,
    /// Typical pedestrian barrier/guardrail height (`minor-sidewalk-encroachment-heights-sf.fenceTypicalMax`, 0.914 m).
    pub guardrail_height_m: f64,
    /// Street tree basin size for >= 13 ft commercial sidewalks (`street-tree-basin-sf.basinAcrossWalk13`, 1.524 m).
    pub tree_basin_m: f64,
    /// Minimum hydrant clearance from street trees (`street-tree-spacing-sf.hydrant`, 1.524 m).
    pub hydrant_clear_m: f64,
    /// Standard SF city travel lane width (`travel-lane-clearance-at-bulbout-auto-sf`, 3.048 m).
    pub lane_width_m: f64,
}

impl MarketStandards {
    pub fn load(ca: &CaStandards) -> Result<Self> {
        let dh = ca.metric_range("detectable-warning-dome-geometry", "height")?;
        let ds = ca.metric_range("detectable-warning-dome-geometry", "spacingSF")?;
        Ok(Self {
            curb_height: ca.metric("curb-height-sf-standard")?,
            curb_joint_m: ca.metric_key("curb-construction-joint-sf", "returnSegmentMin")?,
            scoring_grid_m: ca.metric("sidewalk-scoring-grid-sf")?,
            edge_offset_m: ca.metric_key("sidewalk-edge-zone-sf", "verticalElementOffsetFromCurb")?,
            throughway_min_m: ca.metric_key("sidewalk-throughway-zone-sf", "default")?,
            frontage_zone_m: ca.metric_key("sidewalk-frontage-zone-sf", "commercialMin")?,
            furnishing_zone_m: ca.metric_key("sidewalk-furnishing-zone-sf", "withTreesMin")?,
            tactile_depth_m: ca.metric_key("detectable-warning-size", "depthMin")?,
            dome_height_m: 0.5 * (dh[0] + dh[1]),
            dome_spacing_m: 0.5 * (ds[0] + ds[1]),
            ramp_max_slope: ca.metric_key("curb-ramp-running-slope-sf", "constructedMax")?,
            ramp_min_width_m: ca.metric_key("curb-ramp-width", "sfMin")?,
            guardrail_height_m: ca.metric_key("minor-sidewalk-encroachment-heights-sf", "fenceTypicalMax")?,
            tree_basin_m: ca.metric_key("street-tree-basin-sf", "basinAcrossWalk13")?,
            hydrant_clear_m: ca.metric_key("street-tree-spacing-sf", "hydrant")?,
            lane_width_m: ca.metric(eo_data::standards::CITY_LANE_ID)?,
        })
    }
}

/// One Market Street carriageway ribbon extracted from the runtime street plan.
#[derive(Clone, Debug)]
pub struct MarketRun {
    pub id: String,
    pub points: Vec<[f64; 2]>,
    pub half_width: f64,
    pub walks: [f64; 2],
    pub s0: f64,
    pub s1: f64,
    /// Blocked station intervals `[lo, hi]` along each side (`0 = +n`, `1 = -n`) for curb ramps.
    pub ramp_spans: [Vec<[f64; 2]>; 2],
}

impl MarketRun {
    fn sample(&self, s: f64) -> Option<([f64; 2], [f64; 2], [f64; 2])> {
        if self.points.len() < 2 {
            return None;
        }
        let mut acc = 0.0;
        for w in self.points.windows(2) {
            let (a, b) = (w[0], w[1]);
            let dx = b[0] - a[0];
            let dz = b[1] - a[1];
            let l = dx.hypot(dz);
            if l < 1e-6 {
                continue;
            }
            if s <= acc + l || std::ptr::eq(&w[1], self.points.last().unwrap()) {
                let t = ((s - acc) / l).clamp(0.0, 1.0);
                let p = [a[0] + dx * t, a[1] + dz * t];
                let tan = [dx / l, dz / l];
                // Match eo-street Frame convention: +n is right of tangent (-tz, tx)
                let nrm = [-tan[1], tan[0]];
                return Some((p, tan, nrm));
            }
            acc += l;
        }
        None
    }

    fn total_len(&self) -> f64 {
        self.points.windows(2).map(|w| (w[1][0] - w[0][0]).hypot(w[1][1] - w[0][1])).sum()
    }

    fn in_ramp(&self, side_idx: usize, s: f64, pad: f64) -> bool {
        self.ramp_spans[side_idx].iter().any(|sp| s >= sp[0] - pad && s <= sp[1] + pad)
    }
}

/// One surveyed building footprint bordering Market Street (already in drawn plan coords).
#[derive(Clone, Debug)]
pub struct MarketBuilding {
    pub id: String,
    pub height: f64,
    pub ring: Vec<[f64; 2]>,
}

/// Street-world query interface provided by the caller (`eo-app`), keeping
/// `eo-landmarks` decoupled from `eo-street`.
pub struct StreetQuery<'a> {
    /// Drawn surface elevation (road or sidewalk) at `(x, z)`.
    pub surface_at: &'a dyn Fn(f64, f64) -> f64,
    /// Highest drawn open-ground elevation (`street_ground.max(surface_at)`) for terrain-draped plazas.
    pub open_ground_at: Option<&'a dyn Fn(f64, f64) -> f64>,
    /// True when `(x, z)` lies on hard sidewalk paving.
    pub is_sidewalk: &'a dyn Fn(f64, f64) -> bool,
    /// True when `(x, z)` lies on carriageway/gutter/crossing asphalt.
    pub is_carriageway: &'a dyn Fn(f64, f64) -> bool,
    /// True when `(x, z)` lies inside a building footprint.
    pub is_building: &'a dyn Fn(f64, f64) -> bool,
    /// True when `(x, z)` lies on a curb ramp.
    pub is_ramp: &'a dyn Fn(f64, f64) -> bool,
    /// Street marking lift over road/sidewalk paving (`StreetOptions::marking_lift`).
    pub marking_lift: f64,
    /// Rail lift over road paving (matching `tram::build`).
    pub rail_lift: f64,
    /// Surveyed curb top width from `StreetOptions::curb_top_width` (`CaStandards`).
    pub curb_top_width: f64,
    /// Market Street runs extracted from the street plan.
    pub runs: Vec<MarketRun>,
    /// Surveyed street tree positions along Market Street (drawn plan `[x, z]`).
    pub tree_sites: Vec<[f64; 2]>,
    /// Pre-loaded Market Street corridor buildings (empty -> fall back to `sf-city.json.gz`).
    pub buildings: Vec<MarketBuilding>,
    /// Building record keys already claimed by hero landmarks (skip storefront overlay).
    pub claimed_buildings: HashSet<String>,
}

/// Summary counters for start-up diagnostics and verification tests.
#[derive(Clone, Debug, Default)]
pub struct Report {
    pub islands: usize,
    pub shelters: usize,
    pub mini_highs: usize,
    pub totems: usize,
    pub guardrails: usize,
    pub extra_rail_metres: f64,
    pub transit_lane_panels: usize,
    pub granite_curb_blocks: usize,
    pub utility_patches: usize,
    pub vault_hatches: usize,
    pub kiosks: usize,
    pub bigbelly_stations: usize,
    pub newsrack_banks: usize,
    pub hydrants: usize,
    pub flower_baskets: usize,
    pub storefront_bays: usize,
    pub triangles: usize,
    pub lights: usize,
    pub cache_hit: bool,
    pub ms: f64,
}

/// Output meshes, night lights, walkable island triangles, and report.
#[derive(Clone, Debug, Default)]
pub struct MarketStreetDetail {
    pub structures: Vec<Structure>,
    pub lights: Vec<LandmarkLight>,
    pub walk_faces: Vec<[[f32; 3]; 3]>,
    pub barrier_faces: Vec<[[f32; 3]; 3]>,
    pub report: Report,
}

// ---------------------------------------------------------------------------
// Corridor local frame & deterministic hashing
// ---------------------------------------------------------------------------

struct CorridorFrame {
    start: [f64; 2],
    u: [f64; 2],      // unit vector SW along Market Street (Embarcadero -> Octavia)
    n_se: [f64; 2],   // unit vector SE perpendicular to Market Street (toward Mission St)
    len: f64,
}

impl CorridorFrame {
    fn new() -> Self {
        let start = eo_data::groundscale::plan(MARKET_START_SURVEYED);
        let end = eo_data::groundscale::plan(MARKET_END_SURVEYED);
        let dx = end[0] - start[0];
        let dz = end[1] - start[1];
        let len = dx.hypot(dz).max(1.0);
        let u = [dx / len, dz / len];
        // u ≈ (-0.708, +0.706) -> SE perpendicular = (+u[1], -u[0]) ≈ (+0.706, +0.708)
        let n_se = [u[1], -u[0]];
        Self { start, u, n_se, len }
    }

    fn uv(&self, p: [f64; 2]) -> (f64, f64) {
        let dx = p[0] - self.start[0];
        let dz = p[1] - self.start[1];
        (dx * self.u[0] + dz * self.u[1], dx * self.n_se[0] + dz * self.n_se[1])
    }

    fn in_corridor(&self, p: [f64; 2], half_width: f64) -> bool {
        let (along, perp) = self.uv(p);
        along >= -40.0 && along <= self.len + 60.0 && perp.abs() <= half_width
    }
}

fn hash_u32(mut x: u64) -> u32 {
    x ^= x >> 30;
    x = x.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x ^= x >> 27;
    x = x.wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^= x >> 31;
    x as u32
}

fn hash_f64(seed: u64) -> f64 {
    (hash_u32(seed) as f64) / (u32::MAX as f64)
}

fn hash_str(s: &str) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for b in s.as_bytes() {
        h ^= *b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

/// Returns whether point `(x, z)` lies within `SUBWAY_CLEARANCE_M` of any
/// surveyed Market Street BART/Muni station entrance.
fn load_subway_entrances() -> Vec<[f64; 2]> {
    let Ok(txt) = subway::plan_json() else { return vec![] };
    #[derive(Deserialize)]
    struct Plan {
        #[serde(default)]
        stations: Vec<subway::Station>,
    }
    let Ok(plan) = serde_json::from_str::<Plan>(txt) else { return vec![] };
    let mut out = Vec::new();
    for st in &plan.stations {
        for e in &st.entrances {
            out.push(eo_data::groundscale::plan([e.x, e.z]));
        }
    }
    out
}

fn near_any(pts: &[[f64; 2]], p: [f64; 2], dist: f64) -> bool {
    let d2 = dist * dist;
    pts.iter().any(|q| {
        let dx = q[0] - p[0];
        let dz = q[1] - p[1];
        dx * dx + dz * dz < d2
    })
}

// ---------------------------------------------------------------------------
// Mesh batch container (all tagged into shared 4K CC0 PBR materials)
// ---------------------------------------------------------------------------

struct Batches {
    island_granite: MeshArrays,
    island_brick: MeshArrays,
    tactile_yellow: MeshArrays,
    shelter_canopy: MeshArrays,
    shelter_frame: MeshArrays,
    shelter_glass: MeshArrays,
    shelter_bench: MeshArrays,
    shelter_vitrine: MeshArrays,
    transit_lane: MeshArrays,
    curb_granite: MeshArrays,
    utility_patches: MeshArrays,
    vault_hatches: MeshArrays,
    kiosk_green: MeshArrays,
    kiosk_enamel: MeshArrays,
    kiosk_brass: MeshArrays,
    bigbelly: MeshArrays,
    floral_foliage: MeshArrays,
    floral_petals: MeshArrays,
    powell_wood: MeshArrays,
    storefront_stone: MeshArrays,
    storefront_tile: MeshArrays,
    storefront_metal: MeshArrays,
    storefront_awning: MeshArrays,
    storefront_glass: MeshArrays,
    forecourt_granite: MeshArrays,
    forecourt_mortar: MeshArrays,
    walk_faces: Vec<[[f32; 3]; 3]>,
    barrier_faces: Vec<[[f32; 3]; 3]>,
    lights: Vec<LandmarkLight>,
}

impl Batches {
    fn new() -> Self {
        Self {
            island_granite: MeshArrays::new("market-st:island-granite:granite"),
            island_brick: MeshArrays::new("market-st:island-brick:brick"),
            tactile_yellow: MeshArrays::new("market-st:tactile-yellow:precast"),
            shelter_canopy: MeshArrays::new("market-st:shelter-canopy:metal"),
            shelter_frame: MeshArrays::new("market-st:shelter-frame:steel"),
            shelter_glass: MeshArrays::new("market-st:shelter-glass:glass"),
            shelter_bench: MeshArrays::new("market-st:shelter-bench:steel"),
            shelter_vitrine: MeshArrays::new("market-st:shelter-vitrine:precast"),
            transit_lane: MeshArrays::new("market-st:transit-lane:asphalt"),
            curb_granite: MeshArrays::new("market-st:curb-granite:granite"),
            utility_patches: MeshArrays::new("market-st:utility-patches:precast"),
            vault_hatches: MeshArrays::new("market-st:vault-hatches:steel"),
            kiosk_green: MeshArrays::new("market-st:kiosk-green:steel"),
            kiosk_enamel: MeshArrays::new("market-st:kiosk-enamel:steel"),
            kiosk_brass: MeshArrays::new("market-st:kiosk-brass:metallic"),
            bigbelly: MeshArrays::new("market-st:bigbelly:steel"),
            floral_foliage: MeshArrays::new("market-st:floral-foliage:grass"),
            floral_petals: MeshArrays::new("market-st:floral-petals:stucco"),
            powell_wood: MeshArrays::new("market-st:powell-turntable:wood"),
            storefront_stone: MeshArrays::new("market-st:storefront-stone:stone"),
            storefront_tile: MeshArrays::new("market-st:storefront-tile:stone"),
            storefront_metal: MeshArrays::new("market-st:storefront-metal:steel"),
            storefront_awning: MeshArrays::new("market-st:storefront-awning:stucco"),
            storefront_glass: MeshArrays::new("market-st:storefront-glass:glass"),
            forecourt_granite: MeshArrays::new("market-st:forecourt-granite:honed-granite"),
            forecourt_mortar: MeshArrays::new("market-st:forecourt-mortar:honed-granite"),
            walk_faces: Vec::new(),
            barrier_faces: Vec::new(),
            lights: Vec::new(),
        }
    }

    fn into_structures(self) -> Vec<Structure> {
        let mut out = Vec::new();
        let mut push = |mesh: MeshArrays, cast: bool, footway: bool, kit: Option<&str>, material: Material| {
            let frozen = mesh.freeze();
            if !frozen.is_empty() {
                out.push(Structure {
                    name: frozen.name.clone(),
                    cast,
                    footway,
                    kit: kit.map(str::to_string),
                    material,
                    mesh: frozen,
                });
            }
        };
        let glass_mat = |opacity: f64| Material {
            draw: Some("glass-pane".into()),
            surface_options: Some(serde_json::json!({ "opacity": opacity })),
            ..plain_material(0.055, 0.0, "facade-glass")
        };

        // Every opaque vertex-colored Structure keeps `kit: None` so `eo_render::cc0::structure_class_for()`
        // routes its `:granite`/`:brick`/`:precast`/`:metal`/`:steel`/`:asphalt`/`:grass`/`:stucco`/`:wood`/`:stone`
        // suffix through the shared 4K CC0 PBR pipeline normalized to mean 1.0 (avoiding `cc0.wgsl`
        // `kit` base-color double-multiplication that darkens/muddies calibrated SF albedos).
        push(self.island_granite, true, false, None, plain_material(0.78, 0.0, "sidewalk"));
        push(self.island_brick, false, false, None, plain_material(0.84, 0.0, "sidewalk"));
        push(self.tactile_yellow, false, false, None, plain_material(0.74, 0.0, "sidewalk"));
        push(self.shelter_canopy, true, false, None, plain_material(0.24, 0.05, "painted-metal"));
        push(self.shelter_frame, true, false, None, plain_material(0.42, 0.25, "painted-metal"));
        push(self.shelter_glass, false, false, None, glass_mat(0.30));
        push(self.shelter_bench, true, false, None, plain_material(0.48, 0.35, "painted-metal"));
        push(self.shelter_vitrine, false, false, None, plain_material(0.34, 0.0, "painted-metal"));
        push(self.transit_lane, false, false, None, plain_material(0.88, 0.0, "asphalt"));
        push(self.curb_granite, false, false, None, plain_material(0.76, 0.0, "sidewalk"));
        push(self.utility_patches, false, false, None, plain_material(0.86, 0.0, "sidewalk"));
        push(self.vault_hatches, false, false, None, plain_material(0.58, 0.55, "facade-metal"));
        push(self.kiosk_green, true, false, None, plain_material(0.44, 0.12, "painted-metal"));
        push(self.kiosk_enamel, true, false, None, plain_material(0.26, 0.14, "painted-metal"));
        push(self.kiosk_brass, true, false, None, plain_material(0.24, 0.90, "facade-metal"));
        push(self.bigbelly, true, false, None, plain_material(0.48, 0.18, "painted-metal"));
        push(self.floral_foliage, true, false, None, plain_material(0.72, 0.0, "facade-painted"));
        push(self.floral_petals, true, false, None, plain_material(0.76, 0.0, "facade-painted"));
        push(self.powell_wood, false, false, None, plain_material(0.82, 0.0, "sidewalk"));
        push(self.storefront_stone, true, false, None, plain_material(0.72, 0.0, "facade-masonry"));
        push(self.storefront_tile, true, false, None, plain_material(0.32, 0.0, "facade-masonry"));
        push(self.storefront_metal, true, false, None, plain_material(0.40, 0.35, "painted-metal"));
        push(self.storefront_awning, true, false, None, plain_material(0.90, 0.0, "fabric"));
        push(self.storefront_glass, false, false, None, glass_mat(0.38));
        push(self.forecourt_granite, false, false, None, plain_material(0.64, 0.0, "sidewalk"));
        push(self.forecourt_mortar, false, false, None, plain_material(0.72, 0.0, "sidewalk"));

        out
    }
}

// ---------------------------------------------------------------------------
// Local coordinate frame helper for rotated architectural pieces
// ---------------------------------------------------------------------------

#[derive(Clone, Copy)]
struct LocalFrame {
    ox: f64,
    oy: f64,
    oz: f64,
    /// Local +X direction in XZ (unit).
    ux: f64,
    uz: f64,
    /// Local +Z direction in XZ (unit, right-handed: ux*vz - uz*vx = +1 or -1; we keep yaw consistent).
    vx: f64,
    vz: f64,
}

impl LocalFrame {
    /// Frame with local +X along `(tx, tz)` and local +Z along `(-tz, tx)` (left-normal in XZ).
    fn from_dir(origin: [f64; 3], dir: [f64; 2]) -> Self {
        let l = dir[0].hypot(dir[1]).max(1e-9);
        let ux = dir[0] / l;
        let uz = dir[1] / l;
        // Local +Z = right-hand perpendicular so (+X, +Y, +Z) is right-handed: cross(+X, +Y) = (-uz, 0, ux)
        let vx = -uz;
        let vz = ux;
        Self { ox: origin[0], oy: origin[1], oz: origin[2], ux, uz, vx, vz }
    }

    fn pt(&self, lx: f64, ly: f64, lz: f64) -> V3 {
        [
            self.ox + self.ux * lx + self.vx * lz,
            self.oy + ly,
            self.oz + self.uz * lx + self.vz * lz,
        ]
    }

    fn yaw(&self) -> f64 {
        self.uz.atan2(self.ux)
    }

    /// Emit an axis-aligned box in local coordinates `[x0..x1] x [y0..y1] x [z0..z1]`.
    fn add_box(&self, m: &mut MeshArrays, x0: f64, x1: f64, y0: f64, y1: f64, z0: f64, z1: f64, col: Rgb, faces: Faces) {
        let cx = 0.5 * (x0 + x1);
        let cz = 0.5 * (z0 + z1);
        let hx = 0.5 * (x1 - x0).abs();
        let hz = 0.5 * (z1 - z0).abs();
        if hx < 1e-5 || hz < 1e-5 || (y1 - y0).abs() < 1e-5 {
            return;
        }
        let p = self.pt(cx, 0.0, cz);
        m.box_(p[0], p[2], self.oy + y0.min(y1), self.oy + y0.max(y1), hx, hz, self.yaw(), col, faces);
    }

    /// Emit an upright polygonal prism (cylinder/octagon) centered at local `(cx, cz)`.
    fn add_cyl(&self, m: &mut MeshArrays, cx: f64, cz: f64, y0: f64, y1: f64, r0: f64, r1: f64, segs: usize, col: Rgb, top_cap: bool) {
        let segs = segs.max(5);
        let base_c = self.pt(cx, y0, cz);
        let top_c = self.pt(cx, y1, cz);
        let mut bot = Vec::with_capacity(segs);
        let mut top = Vec::with_capacity(segs);
        for i in 0..segs {
            let a = (i as f64 / segs as f64) * TAU;
            let (ca, sa) = (a.cos(), a.sin());
            bot.push(self.pt(cx + ca * r0, y0, cz + sa * r0));
            top.push(self.pt(cx + ca * r1, y1, cz + sa * r1));
        }
        for i in 0..segs {
            let j = (i + 1) % segs;
            // Outward winding
            m.quad(bot[j], bot[i], top[i], top[j], col);
        }
        if top_cap && r1 > 1e-5 {
            for i in 0..segs {
                let j = (i + 1) % segs;
                m.tri(top_c, top[j], top[i], col);
            }
        }
        let _ = base_c;
    }

    fn add_beam(&self, m: &mut MeshArrays, p0: [f64; 3], p1: [f64; 3], w: f64, d: f64, col: Rgb) {
        m.beam(self.pt(p0[0], p0[1], p0[2]), self.pt(p1[0], p1[1], p1[2]), w, d, col);
    }

    /// Emit a planar quad facing up (ensuring +Y normal).
    fn add_up_quad(&self, m: &mut MeshArrays, a: [f64; 3], b: [f64; 3], c: [f64; 3], d: [f64; 3], col: Rgb) {
        let pa = self.pt(a[0], a[1], a[2]);
        let pb = self.pt(b[0], b[1], b[2]);
        let pc = self.pt(c[0], c[1], c[2]);
        let pd = self.pt(d[0], d[1], d[2]);
        let e1 = [pb[0] - pa[0], pb[2] - pa[2]];
        let e2 = [pd[0] - pa[0], pd[2] - pa[2]];
        if e1[1] * e2[0] - e1[0] * e2[1] > 0.0 {
            m.quad_n(pa, pb, pc, pd, col, [0.0, 1.0, 0.0]);
        } else {
            m.quad_n(pd, pc, pb, pa, col, [0.0, 1.0, 0.0]);
        }
    }
}

fn push_up_quad_world(m: &mut MeshArrays, q: [V3; 4], col: Rgb) {
    let e1 = [q[1][0] - q[0][0], q[1][2] - q[0][2]];
    let e2 = [q[3][0] - q[0][0], q[3][2] - q[0][2]];
    if e1[1] * e2[0] - e1[0] * e2[1] > 0.0 {
        m.quad_n(q[0], q[1], q[2], q[3], col, [0.0, 1.0, 0.0]);
    } else {
        m.quad_n(q[3], q[2], q[1], q[0], col, [0.0, 1.0, 0.0]);
    }
}

fn offset_ring(ring: &[[f64; 2]], d: f64) -> Vec<[f64; 2]> {
    let n = ring.len();
    let out = |p: [f64; 2], q: [f64; 2]| {
        let (dx, dz) = (q[0] - p[0], q[1] - p[1]);
        let l = dx.hypot(dz).max(1e-9);
        [-dz / l, dx / l]
    };
    (0..n)
        .map(|i| {
            let (a, b, c) = (ring[(i + n - 1) % n], ring[i], ring[(i + 1) % n]);
            let (n0, n1) = (out(a, b), out(b, c));
            let m = [n0[0] + n1[0], n0[1] + n1[1]];
            let ml = m[0].hypot(m[1]).max(1e-9);
            let m = [m[0] / ml, m[1] / ml];
            let cos = (m[0] * n0[0] + m[1] * n0[1]).max(0.35);
            [b[0] + m[0] * d / cos, b[1] + m[1] * d / cos]
        })
        .collect()
}

fn tri_area_2d(a: [f64; 2], b: [f64; 2], c: [f64; 2]) -> f64 {
    0.5 * ((b[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (b[1] - a[1]))
}

// ---------------------------------------------------------------------------
// Subsystem A: Muni F-Market & Bus Boarding Islands, Wave Shelters, Totems & Barriers
// ---------------------------------------------------------------------------

/// Compute principal axis, length, width, and oriented bounding frame of a platform ring.
fn platform_box(ring: &[[f64; 2]], corridor: &CorridorFrame) -> ([f64; 2], [f64; 2], f64, f64) {
    // Align platform longitudinal axis along Market Street corridor SW vector (or longest edge).
    let mut best_dir = corridor.u;
    let mut best_len = 0.0;
    for i in 0..ring.len() {
        let a = ring[i];
        let b = ring[(i + 1) % ring.len()];
        let l = (b[0] - a[0]).hypot(b[1] - a[1]);
        if l > best_len {
            best_len = l;
            best_dir = [(b[0] - a[0]) / l, (b[1] - a[1]) / l];
        }
    }
    // Keep axis oriented consistently SW along Market Street
    if best_dir[0] * corridor.u[0] + best_dir[1] * corridor.u[1] < 0.0 {
        best_dir = [-best_dir[0], -best_dir[1]];
    }
    let perp = [-best_dir[1], best_dir[0]];
    let (mut umin, mut umax) = (f64::INFINITY, f64::NEG_INFINITY);
    let (mut vmin, mut vmax) = (f64::INFINITY, f64::NEG_INFINITY);
    for p in ring {
        let u = p[0] * best_dir[0] + p[1] * best_dir[1];
        let v = p[0] * perp[0] + p[1] * perp[1];
        umin = umin.min(u);
        umax = umax.max(u);
        vmin = vmin.min(v);
        vmax = vmax.max(v);
    }
    let umid = 0.5 * (umin + umax);
    let vmid = 0.5 * (vmin + vmax);
    let center = [best_dir[0] * umid + perp[0] * vmid, best_dir[1] * umid + perp[1] * vmid];
    (center, best_dir, (umax - umin).max(0.1), (vmax - vmin).max(0.1))
}

fn build_boarding_islands(
    corridor: &CorridorFrame,
    std: &MarketStandards,
    q: &StreetQuery<'_>,
    b: &mut Batches,
    rep: &mut Report,
) {
    let Ok((_, all_platforms)) = transit_stops::platforms() else { return };
    let k = eo_data::groundscale::scale();

    // Filter to Market Street platforms between The Embarcadero and Octavia Boulevard.
    let mut mkt: Vec<Platform> = all_platforms
        .into_iter()
        .filter_map(|mut p| {
            for pt in &mut p.ring {
                *pt = [pt[0] * k, pt[1] * k];
            }
            if p.ring.len() < 3 || p.area() < 1.0 {
                return None;
            }
            let c = p.centroid();
            let (along, perp) = corridor.uv(c);
            // Exclude Embarcadero terminal plaza platform (along < 20 m, owned by Embarcadero corridor)
            if along >= 25.0 && along <= corridor.len + 20.0 && perp.abs() <= 26.0 {
                Some(p)
            } else {
                None
            }
        })
        .collect();

    // Sort largest first so overlapping mini-high platforms are paired cleanly with their parent island.
    mkt.sort_by(|a, b| b.area().total_cmp(&a.area()).then(a.id.cmp(&b.id)));

    // Separate full boarding islands from small designated wheelchair mini-high decks (`area < 10 m^2`).
    let mut main_islands: Vec<Platform> = Vec::new();
    let mut mini_highs: Vec<Platform> = Vec::new();
    for p in mkt {
        let (_, _, plen, pwid) = platform_box(&p.ring, corridor);
        if p.wheelchair == "designated" && plen <= 4.5 && pwid <= 3.0 {
            mini_highs.push(p);
        } else if plen >= 8.0 && pwid >= 1.1 && pwid <= 4.5 {
            if !main_islands.iter().any(|m| transit_stops::rings_overlap(&m.ring, &p.ring)) {
                main_islands.push(p);
            }
        }
    }

    // Palette grounded in Wikimedia Commons `04_Muni_1050` & `04_1061_Streetcar`:
    let granite_base = srgb_hex(0x9b9890);
    let granite_top = srgb_hex(0xb4b0a7);
    let brick_main = srgb_hex(0x945950);
    let brick_var = srgb_hex(0x885149);
    let safety_yellow = srgb_hex(0xdcb125);
    let tactile_dome_col = srgb_hex(0xe8c034);
    let bronze_frame = srgb_hex(0x232528);
    let canopy_gold = srgb_hex(0xe4a81d);
    let glass_tint = srgb_hex(0xc8d8dd);
    let bench_steel = srgb_hex(0x3a3e44);
    let vitrine_glow = srgb_hex(0xf5e8c8);
    let muni_red = srgb_hex(0xb82924);
    let ramp_concrete = srgb_hex(0xa3a098);

    let curb_h = std.curb_height; // 0.152 m from CaStandards
    let coping_w = q.curb_top_width.max(std.curb_height); // from StreetOptions::curb_top_width / CaStandards
    let batter: f64 = 0.25; // SF Public Works Standard Plan 87,170 1:4 batter
    let tilt = batter.atan();
    let sink_m = 0.05; // embed firmly below crowned asphalt
    let wrap_transit_stops = crate::features::transit_stops();
    let top_bump = if wrap_transit_stops { 0.006 } else { 0.0 };

    for island in &main_islands {
        let base_ring = orient_ring(&island.ring);
        // When `--transit-stops` is also enabled, expand outer kerb ring by +10 mm so vertical
        // battered granite faces cleanly wrap `transit:island-kerbs` with zero coplanar Z-fighting.
        let ring = if wrap_transit_stops { offset_ring(&base_ring, 0.010) } else { base_ring };
        let foot = offset_ring(&ring, curb_h * batter);
        let top_y = |pt: [f64; 2]| (q.surface_at)(pt[0], pt[1]) + curb_h + top_bump;

        // 1. Dressed Sierra granite curb perimeter with subtle per-block tone variation.
        let n = ring.len();
        for i in 0..n {
            let j = (i + 1) % n;
            let (a, c) = (ring[i], ring[j]);
            let (fa, fc) = (foot[i], foot[j]);
            let edge_len = (c[0] - a[0]).hypot(c[1] - a[1]);
            if edge_len < 1e-4 {
                continue;
            }
            let segs = (edge_len / std.curb_joint_m).ceil().max(1.0) as usize;
            let (dx, dz) = (c[0] - a[0], c[1] - a[1]);
            let nrm: V3 = [-dz / edge_len * tilt.cos(), tilt.sin(), dx / edge_len * tilt.cos()];
            for s in 0..segs {
                let t0 = s as f64 / segs as f64;
                let t1 = (s + 1) as f64 / segs as f64;
                let lerp2 = |u: [f64; 2], v: [f64; 2], t: f64| [u[0] + (v[0] - u[0]) * t, u[1] + (v[1] - u[1]) * t];
                let p0 = lerp2(a, c, t0);
                let p1 = lerp2(a, c, t1);
                let f0 = lerp2(fa, fc, t0);
                let f1 = lerp2(fa, fc, t1);
                let shade_k = 0.94 + 0.12 * hash_f64(island.id ^ (i as u64 * 131 + s as u64 * 17));
                let fc_col = [granite_base[0] * shade_k, granite_base[1] * shade_k, granite_base[2] * shade_k];
                let base = b.island_granite.vertex_count();
                b.island_granite.vertex([f0[0], (q.surface_at)(f0[0], f0[1]) - sink_m, f0[1]], nrm, fc_col);
                b.island_granite.vertex([f1[0], (q.surface_at)(f1[0], f1[1]) - sink_m, f1[1]], nrm, fc_col);
                b.island_granite.vertex([p1[0], top_y(p1), p1[1]], nrm, fc_col);
                b.island_granite.vertex([p0[0], top_y(p0), p0[1]], nrm, fc_col);
                b.island_granite.tri_idx(base, base + 1, base + 2);
                b.island_granite.tri_idx(base, base + 2, base + 3);
            }
        }

        // 2. Granite top coping band + terracotta herringbone brick interior deck.
        let inner = offset_ring(&ring, -coping_w);
        let (ra, ia) = (signed_area(&ring), signed_area(&inner));
        let inner_ok = ia < 0.0 && ia.abs() > 0.08 * ra.abs();
        let fill_ring = if inner_ok {
            for i in 0..n {
                let j = (i + 1) % n;
                let shade_k = 0.96 + 0.08 * hash_f64(island.id ^ (i as u64 * 97));
                let tc = [granite_top[0] * shade_k, granite_top[1] * shade_k, granite_top[2] * shade_k];
                let qpts = [
                    [ring[i][0], top_y(ring[i]), ring[i][1]],
                    [ring[j][0], top_y(ring[j]), ring[j][1]],
                    [inner[j][0], top_y(inner[j]), inner[j][1]],
                    [inner[i][0], top_y(inner[i]), inner[i][1]],
                ];
                push_up_quad_world(&mut b.island_granite, qpts, tc);
            }
            inner
        } else {
            ring.clone()
        };

        let mut idx: Vec<u32> = Vec::new();
        earcut::Earcut::<f64>::new().earcut(fill_ring.iter().copied(), &[] as &[u32], &mut idx);
        let brick_col = if island.id % 2 == 0 { brick_main } else { brick_var };
        let base_v = b.island_brick.vertex_count();
        for pt in &fill_ring {
            b.island_brick.vertex([pt[0], top_y(*pt), pt[1]], [0.0, 1.0, 0.0], brick_col);
        }
        for tri in idx.chunks_exact(3) {
            let (a, c, d) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
            let (ia, ib, ic) = if tri_area_2d(fill_ring[a], fill_ring[c], fill_ring[d]) <= 0.0 {
                (a, c, d)
            } else {
                (a, d, c)
            };
            b.island_brick.tri_idx(base_v + ia as u32, base_v + ib as u32, base_v + ic as u32);
            // Emit walkable collision triangles into promenade_surfaces (`Decks::top` for player & commuters!)
            let wf = [fill_ring[ia], fill_ring[ib], fill_ring[ic]].map(|pt| {
                [pt[0] as f32, top_y(pt) as f32, pt[1] as f32]
            });
            b.walk_faces.push(wf);
        }
        rep.islands += 1;

        // Compute island oriented frame for superstructures (shelter, barriers, yellow stripe, totem).
        let (center, dir, plen, pwid) = platform_box(&ring, corridor);
        let (_, island_perp) = corridor.uv(center);
        // Determine which local +Z side faces Market Street center (the streetcar trackside boarding edge)
        // vs outer curb/bike-lane side (where the shelter windscreen & black inverted-U guardrails sit).
        let frame_raw = LocalFrame::from_dir([center[0], top_y(center), center[1]], dir);
        // Check which side of the island (+Z or -Z) is closer to the actual Market St carriageway
        // centerline (trackway) using nearest `MarketRun` polyline point, falling back to corridor centerline.
        let p_plus = frame_raw.pt(0.0, 0.0, 1.5);
        let p_minus = frame_raw.pt(0.0, 0.0, -1.5);
        let nearest_run_center = |pt: [f64; 2]| -> Option<[f64; 2]> {
            let mut best: Option<(f64, [f64; 2])> = None;
            for run in &q.runs {
                for w in run.points.windows(2) {
                    let (a, b) = (w[0], w[1]);
                    let (dx, dz) = (b[0] - a[0], b[1] - a[1]);
                    let l2 = dx * dx + dz * dz;
                    if l2 < 1e-9 {
                        continue;
                    }
                    let t = (((pt[0] - a[0]) * dx + (pt[1] - a[1]) * dz) / l2).clamp(0.0, 1.0);
                    let qpt = [a[0] + dx * t, a[1] + dz * t];
                    let d2 = (pt[0] - qpt[0]).powi(2) + (pt[1] - qpt[1]).powi(2);
                    if best.is_none_or(|(bd, _)| d2 < bd) {
                        best = Some((d2, qpt));
                    }
                }
            }
            best.map(|(_, qpt)| qpt)
        };
        let track_sign: f64 = if let Some(rc) = nearest_run_center(center) {
            let d_plus = (p_plus[0] - rc[0]).hypot(p_plus[2] - rc[1]);
            let d_minus = (p_minus[0] - rc[0]).hypot(p_minus[2] - rc[1]);
            if d_plus < d_minus { 1.0 } else { -1.0 }
        } else {
            let (_, perp_plus) = corridor.uv([p_plus[0], p_plus[2]]);
            let (_, perp_minus) = corridor.uv([p_minus[0], p_minus[2]]);
            if perp_plus.abs() < perp_minus.abs() { 1.0 } else { -1.0 }
        };
        let outer_sign = -track_sign;
        let _ = island_perp;

        let half_l = 0.5 * plen;
        let half_w = 0.5 * pwid;
        let y_at_local = |lx: f64, lz: f64| -> f64 {
            let p = frame_raw.pt(lx, 0.0, lz);
            top_y([p[0], p[2]]) - frame_raw.oy
        };

        // 3. Safety-yellow painted trackside warning stripe ("STAY BEHIND YELLOW LINE") + ADA tactile strip.
        let stripe_z_outer = track_sign * (half_w - coping_w - 0.02);
        let stripe_z_inner = track_sign * (half_w - coping_w - 0.16);
        let segs_l = ((plen - 1.2) / 3.0).ceil().max(1.0) as usize;
        let x_start = -half_l + 0.6;
        let x_end = half_l - 0.6;
        for s in 0..segs_l {
            let lx0 = x_start + (x_end - x_start) * (s as f64 / segs_l as f64);
            let lx1 = x_start + (x_end - x_start) * ((s + 1) as f64 / segs_l as f64);
            let lift = 0.005;
            let a = [lx0, y_at_local(lx0, stripe_z_inner) + lift, stripe_z_inner];
            let c = [lx1, y_at_local(lx1, stripe_z_inner) + lift, stripe_z_inner];
            let d = [lx1, y_at_local(lx1, stripe_z_outer) + lift, stripe_z_outer];
            let e = [lx0, y_at_local(lx0, stripe_z_outer) + lift, stripe_z_outer];
            frame_raw.add_up_quad(&mut b.tactile_yellow, a, c, d, e, safety_yellow);
        }

        // ADA yellow truncated-dome tactile pads at both boarding island crosswalk ends (`detectable-warning-size`).
        let pad_depth = (std.tactile_depth_m * 0.72).min(half_w * 1.4);
        let pad_w = (pwid - 2.0 * coping_w - 0.12).clamp(0.65, 1.55);
        for &end_sign in &[-1.0_f64, 1.0_f64] {
            let ex0 = end_sign * (half_l - 0.35);
            let ex1 = end_sign * (half_l - 0.35 - pad_depth);
            let (xa, xb) = if ex0 < ex1 { (ex0, ex1) } else { (ex1, ex0) };
            let y0 = y_at_local(0.5 * (xa + xb), 0.0);
            frame_raw.add_box(&mut b.tactile_yellow, xa, xb, y0 + 0.002, y0 + 0.007, -0.5 * pad_w, 0.5 * pad_w, safety_yellow, NO_BOTTOM);
            // Crisp tactile dome rows per `detectable-warning-dome-geometry` (grouped tactile ribs so triangles stay lean).
            let rib_pitch = (std.dome_spacing_m * 3.0).max(0.11);
            let mut rx = xa + 0.07;
            while rx <= xb - 0.06 {
                frame_raw.add_box(
                    &mut b.tactile_yellow,
                    rx - 0.016,
                    rx + 0.016,
                    y0 + 0.007,
                    y0 + 0.007 + std.dome_height_m,
                    -0.46 * pad_w,
                    0.46 * pad_w,
                    tactile_dome_col,
                    NO_BOTTOM,
                );
                rx += rib_pitch;
            }
        }

        // 4. Iconic SF Muni JCDecaux undulating golden-yellow wave-canopy shelter (`04_Muni_1050` & `02_Main_Street`).
        let has_shelter = (island.shelter == 1 || plen >= 22.0) && plen >= 12.0 && pwid >= 1.45;
        let shelter_len = 4.40_f64.min(plen * 0.35).max(3.60);
        let shelter_x_center = -0.10 * plen; // slightly back from leading end so passengers queue cleanly
        if has_shelter {
            let sh_y0 = y_at_local(shelter_x_center, outer_sign * (half_w - 0.22));
            let back_z = outer_sign * (half_w - 0.22);
            let front_z = back_z + track_sign * (pwid * 0.68).clamp(1.05, 1.38);
            let roof_h = 2.46;
            let sh_x0 = shelter_x_center - 0.5 * shelter_len;
            let sh_x1 = shelter_x_center + 0.5 * shelter_len;

            // 4 slender dark-bronze H-columns + bolted baseplates along the back edge.
            let cols = 4usize;
            for ci in 0..cols {
                let cx = sh_x0 + shelter_len * (ci as f64 / (cols - 1) as f64);
                let cy0 = y_at_local(cx, back_z) - 0.02;
                // Baseplate
                frame_raw.add_box(&mut b.shelter_frame, cx - 0.11, cx + 0.11, cy0, cy0 + 0.04, back_z - 0.09, back_z + 0.09, bronze_frame, NO_BOTTOM);
                // Upright steel column
                frame_raw.add_box(&mut b.shelter_frame, cx - 0.048, cx + 0.048, cy0, sh_y0 + roof_h + 0.04, back_z - 0.048, back_z + 0.048, bronze_frame, ALL);
                // Cantilevered curved-profile roof support arm extending over island toward trackside
                let arm_p0 = [cx, sh_y0 + roof_h - 0.06, back_z];
                let arm_p1 = [cx, sh_y0 + roof_h + 0.02, front_z];
                frame_raw.add_beam(&mut b.shelter_frame, arm_p0, arm_p1, 0.055, 0.065, bronze_frame);
                // Diagonal brace knee
                let brace_p0 = [cx, sh_y0 + roof_h - 0.36, back_z];
                let brace_p1 = [cx, sh_y0 + roof_h - 0.02, back_z + track_sign * 0.42];
                frame_raw.add_beam(&mut b.shelter_frame, brace_p0, brace_p1, 0.038, 0.038, bronze_frame);
            }

            // Upper & lower horizontal bronze frame rails along rear windscreen.
            frame_raw.add_box(&mut b.shelter_frame, sh_x0 - 0.12, sh_x1 + 0.12, sh_y0 + roof_h - 0.06, sh_y0 + roof_h + 0.03, back_z - 0.05, back_z + 0.05, bronze_frame, ALL);
            frame_raw.add_box(&mut b.shelter_frame, sh_x0 - 0.12, sh_x1 + 0.12, sh_y0 + roof_h - 0.02, sh_y0 + roof_h + 0.05, front_z - 0.04, front_z + 0.04, bronze_frame, ALL);
            frame_raw.add_box(&mut b.shelter_frame, sh_x0, sh_x1, sh_y0 + 0.18, sh_y0 + 0.24, back_z - 0.035, back_z + 0.035, bronze_frame, ALL);

            // 3 translucent tempered-glass rear windscreen panels (`draw: "glass-pane"`).
            for bay in 0..(cols - 1) {
                let bx0 = sh_x0 + shelter_len * (bay as f64 / (cols - 1) as f64) + 0.055;
                let bx1 = sh_x0 + shelter_len * ((bay + 1) as f64 / (cols - 1) as f64) - 0.055;
                frame_raw.add_box(&mut b.shelter_glass, bx0, bx1, sh_y0 + 0.24, sh_y0 + roof_h - 0.08, back_z - 0.012, back_z + 0.012, glass_tint, ALL);
            }

            // Signature SF JCDecaux undulating golden-yellow wave polycarbonate roof canopy (6 waves across length).
            let wave_steps = 24usize;
            let wave_cycles = 5.5_f64;
            let wave_amp = 0.068_f64;
            let roof_thick = 0.042_f64;
            let z_lo = back_z.min(front_z) - 0.08;
            let z_hi = back_z.max(front_z) + 0.08;
            for wi in 0..wave_steps {
                let u0 = wi as f64 / wave_steps as f64;
                let u1 = (wi + 1) as f64 / wave_steps as f64;
                let x0 = (sh_x0 - 0.22) + (shelter_len + 0.44) * u0;
                let x1 = (sh_x0 - 0.22) + (shelter_len + 0.44) * u1;
                let y_w0 = sh_y0 + roof_h + 0.06 + wave_amp * (u0 * wave_cycles * TAU).sin();
                let y_w1 = sh_y0 + roof_h + 0.06 + wave_amp * (u1 * wave_cycles * TAU).sin();
                let b_ring = [
                    frame_raw.pt(x0, y_w0, z_lo),
                    frame_raw.pt(x1, y_w1, z_lo),
                    frame_raw.pt(x1, y_w1, z_hi),
                    frame_raw.pt(x0, y_w0, z_hi),
                ];
                let t_ring = [
                    frame_raw.pt(x0, y_w0 + roof_thick, z_lo),
                    frame_raw.pt(x1, y_w1 + roof_thick, z_lo),
                    frame_raw.pt(x1, y_w1 + roof_thick, z_hi),
                    frame_raw.pt(x0, y_w0 + roof_thick, z_hi),
                ];
                b.shelter_canopy.hexahedron(b_ring, t_ring, canopy_gold, ALL);
            }

            // Illuminated vertical ad vitrine box at one end of the shelter (`07_F_Market`!).
            let vit_x = sh_x1 + 0.04;
            let vit_z0 = back_z.min(front_z) + 0.06;
            let vit_z1 = back_z.max(front_z) - 0.06;
            frame_raw.add_box(&mut b.shelter_frame, vit_x - 0.09, vit_x + 0.09, sh_y0 + 0.16, sh_y0 + roof_h - 0.04, vit_z0, vit_z1, bronze_frame, ALL);
            // Backlit cream-amber poster faces on both sides
            frame_raw.add_box(&mut b.shelter_vitrine, vit_x - 0.105, vit_x + 0.105, sh_y0 + 0.34, sh_y0 + roof_h - 0.22, vit_z0 + 0.07, vit_z1 - 0.07, vitrine_glow, ALL);

            // Perforated metal Muni transit bench with center anti-skate armrests.
            let bench_z_back = back_z + track_sign * 0.12;
            let bench_z_front = back_z + track_sign * 0.56;
            let (bz0, bz1) = (bench_z_back.min(bench_z_front), bench_z_back.max(bench_z_front));
            let bx0 = sh_x0 + 0.45;
            let bx1 = sh_x1 - 0.45;
            frame_raw.add_box(&mut b.shelter_bench, bx0, bx1, sh_y0 + 0.43, sh_y0 + 0.48, bz0, bz1, bench_steel, ALL);
            frame_raw.add_box(&mut b.shelter_bench, bx0, bx1, sh_y0 + 0.52, sh_y0 + 0.86, bench_z_back - 0.025, bench_z_back + 0.025, bench_steel, ALL);
            for &leg_x in &[bx0 + 0.25, 0.5 * (bx0 + bx1), bx1 - 0.25] {
                frame_raw.add_box(&mut b.shelter_frame, leg_x - 0.03, leg_x + 0.03, sh_y0 - 0.02, sh_y0 + 0.44, bz0 + 0.06, bz1 - 0.06, bronze_frame, NO_BOTTOM);
                // Armrest divider
                frame_raw.add_box(&mut b.shelter_frame, leg_x - 0.02, leg_x + 0.02, sh_y0 + 0.48, sh_y0 + 0.68, bz0 + 0.05, bz1 - 0.05, bronze_frame, ALL);
            }

            // Warm night canopy downlight (`LandmarkLight`) illuminating the brick island & waiting commuters!
            let lamp_world = frame_raw.pt(shelter_x_center, sh_y0 + roof_h - 0.05, 0.5 * (back_z + front_z));
            let base_world = frame_raw.pt(shelter_x_center, sh_y0, back_z);
            b.lights.push(LandmarkLight {
                meshed_lens: false,
                covered_road: false,
                pos: lamp_world,
                base: base_world,
                colour_linear: [1.0, 0.82, 0.55], // warm 3200K canopy fluorescent/LED
                intensity: 260.0,
                range_m: 11.0,
                decay: 2.0,
                angle: 1.05,
                penumbra: 0.55,
                source_lift_m: 0.0,
            });
            rep.shelters += 1;
        }

        // 5. Dark-bronze vertical Muni route-map & NextMuni totem pylon (`04_1061_Streetcar`).
        let totem_x = (shelter_x_center + 0.5 * shelter_len + 2.8).min(half_l - 2.2);
        let totem_z = outer_sign * (half_w - 0.28);
        let ty0 = y_at_local(totem_x, totem_z);
        for &ox in &[-0.20_f64, 0.20_f64] {
            frame_raw.add_box(&mut b.shelter_frame, totem_x + ox - 0.03, totem_x + ox + 0.03, ty0 - 0.03, ty0 + 2.48, totem_z - 0.03, totem_z + 0.03, bronze_frame, NO_BOTTOM);
        }
        // Dark schedule sign panel + Muni red top crest + backlit LED strip
        frame_raw.add_box(&mut b.shelter_frame, totem_x - 0.19, totem_x + 0.19, ty0 + 0.92, ty0 + 2.44, totem_z - 0.045, totem_z + 0.045, bronze_frame, ALL);
        frame_raw.add_box(&mut b.shelter_vitrine, totem_x - 0.16, totem_x + 0.16, ty0 + 2.12, ty0 + 2.38, totem_z - 0.052, totem_z + 0.052, muni_red, ALL);
        frame_raw.add_box(&mut b.shelter_vitrine, totem_x - 0.15, totem_x + 0.15, ty0 + 1.02, ty0 + 2.04, totem_z - 0.050, totem_z + 0.050, srgb_hex(0xd6d2c6), ALL);
        rep.totems += 1;

        // 6. Sleek black inverted-U tubular pedestrian barriers along outer (bike-lane/curb) edge (`04_Muni_1050`!).
        let bar_h = std.guardrail_height_m; // 0.914 m from CaStandards
        let bar_w = 1.48;
        let bar_pitch = 1.84;
        let bar_z = outer_sign * (half_w - 0.14);
        let mut bx = -half_l + 1.65;
        while bx <= half_l - 1.65 {
            // Skip right behind the shelter windscreen & totem
            let in_shelter = has_shelter && (bx - shelter_x_center).abs() < 0.5 * shelter_len + 0.85;
            let in_totem = (bx - totem_x).abs() < 0.95;
            if !in_shelter && !in_totem {
                let by0 = y_at_local(bx, bar_z);
                let x_l = bx - 0.5 * bar_w;
                let x_r = bx + 0.5 * bar_w;
                let corner_r = 0.16;
                // Left & right vertical tubular legs
                frame_raw.add_beam(&mut b.shelter_frame, [x_l, by0 - 0.03, bar_z], [x_l, by0 + bar_h - corner_r, bar_z], 0.058, 0.058, bronze_frame);
                frame_raw.add_beam(&mut b.shelter_frame, [x_r, by0 - 0.03, bar_z], [x_r, by0 + bar_h - corner_r, bar_z], 0.058, 0.058, bronze_frame);
                // Chamfered top corners + horizontal top bar
                frame_raw.add_beam(&mut b.shelter_frame, [x_l, by0 + bar_h - corner_r, bar_z], [x_l + corner_r, by0 + bar_h, bar_z], 0.058, 0.058, bronze_frame);
                frame_raw.add_beam(&mut b.shelter_frame, [x_l + corner_r, by0 + bar_h, bar_z], [x_r - corner_r, by0 + bar_h, bar_z], 0.058, 0.058, bronze_frame);
                frame_raw.add_beam(&mut b.shelter_frame, [x_r - corner_r, by0 + bar_h, bar_z], [x_r, by0 + bar_h - corner_r, bar_z], 0.058, 0.058, bronze_frame);
                // Secondary horizontal mid-rail (exact `04_Muni_1050` twin-bar look!)
                frame_raw.add_beam(&mut b.shelter_frame, [x_l, by0 + bar_h - 0.18, bar_z], [x_r, by0 + bar_h - 0.18, bar_z], 0.042, 0.042, bronze_frame);
                rep.guardrails += 1;
            }
            bx += bar_pitch;
        }
    }

    // 7. Designated ADA Wheelchair Mini-High Boarding Platforms (`wc == "designated"`).
    for mh in &mini_highs {
        let ring = orient_ring(&mh.ring);
        let (center, dir, plen, pwid) = platform_box(&ring, corridor);
        let base_y = (q.surface_at)(center[0], center[1]) + curb_h;
        let deck_rise = 0.68; // rises to ~0.83 m above track for level historic streetcar boarding
        let frame = LocalFrame::from_dir([center[0], base_y, center[1]], dir);
        let hl = (0.5 * plen).clamp(0.85, 1.45);
        let hw = (0.5 * pwid).clamp(0.65, 1.05);

        // Raised concrete platform block embedded into street/island
        frame.add_box(&mut b.island_granite, -hl, hl, -curb_h - sink_m, deck_rise, -hw, hw, ramp_concrete, ALL);
        // Yellow ADA warning lip along deck edge
        frame.add_box(&mut b.tactile_yellow, -hl + 0.05, hl - 0.05, deck_rise, deck_rise + 0.008, hw - 0.32, hw - 0.04, safety_yellow, NO_BOTTOM);
        // Gentle 1:12 ADA access ramp leading down to island level (`curb-ramp-running-slope-sf`)
        let ramp_len = (deck_rise / std.ramp_max_slope).clamp(3.2, 5.5);
        let ramp_b = [
            frame.pt(hl, -0.04, -hw),
            frame.pt(hl + ramp_len, -0.04, -hw),
            frame.pt(hl + ramp_len, -0.04, hw),
            frame.pt(hl, -0.04, hw),
        ];
        let ramp_t = [
            frame.pt(hl, deck_rise, -hw),
            frame.pt(hl + ramp_len, 0.01, -hw),
            frame.pt(hl + ramp_len, 0.01, hw),
            frame.pt(hl, deck_rise, hw),
        ];
        b.island_granite.hexahedron(ramp_b, ramp_t, ramp_concrete, ALL);

        // Brushed-steel double-rail ADA handrails along deck & ramp edges
        let rail_h = std.guardrail_height_m;
        for &sz in &[-hw + 0.06, hw - 0.06] {
            frame.add_beam(&mut b.shelter_frame, [-hl, deck_rise, sz], [-hl, deck_rise + rail_h, sz], 0.045, 0.045, bench_steel);
            frame.add_beam(&mut b.shelter_frame, [hl, deck_rise, sz], [hl, deck_rise + rail_h, sz], 0.045, 0.045, bench_steel);
            frame.add_beam(&mut b.shelter_frame, [hl + ramp_len, 0.0, sz], [hl + ramp_len, rail_h, sz], 0.045, 0.045, bench_steel);
            frame.add_beam(&mut b.shelter_frame, [-hl, deck_rise + rail_h, sz], [hl, deck_rise + rail_h, sz], 0.045, 0.045, bench_steel);
            frame.add_beam(&mut b.shelter_frame, [hl, deck_rise + rail_h, sz], [hl + ramp_len, rail_h, sz], 0.045, 0.045, bench_steel);
            frame.add_beam(&mut b.shelter_frame, [hl, deck_rise + 0.5 * rail_h, sz], [hl + ramp_len, 0.5 * rail_h, sz], 0.036, 0.036, bench_steel);
        }
        rep.mini_highs += 1;
    }
}

// ---------------------------------------------------------------------------
// Subsystem B: Extended F-Market Rails (> 1500 m to Octavia) & Red Transit Lanes
// ---------------------------------------------------------------------------

fn load_market_tram_ways(repo_root: &Path, corridor: &CorridorFrame) -> Result<(Vec<Vec<[f64; 2]>>, Vec<Vec<[f64; 2]>>)> {
    use std::io::Read;
    #[derive(Deserialize)]
    struct CityWay {
        #[serde(default)]
        id: u64,
        #[serde(default)]
        railway: String,
        #[serde(default)]
        points: Vec<f64>,
    }
    #[derive(Deserialize)]
    struct CityRails {
        #[serde(rename = "railWays", default)]
        rail_ways: Vec<CityWay>,
    }
    let bytes = std::fs::read(repo_root.join("public/data/sf/sf-city.json.gz"))?;
    let mut s = String::new();
    flate2::read::GzDecoder::new(&bytes[..]).read_to_string(&mut s)?;
    let rails: CityRails = serde_json::from_str(&s)?;
    let tunnels = tram::tunnel_ids().unwrap_or_default();
    let k = eo_data::groundscale::scale();
    let ferry = eo_data::groundscale::plan(crate::ferry_building::spec().tower.centre_surveyed);
    let cutoff = tram::CORRIDOR_M * k;

    let mut all_market = Vec::new();
    let mut beyond_cutoff = Vec::new();
    for w in rails.rail_ways {
        if !(w.railway == "tram" || w.railway == "light_rail") || w.points.len() < 4 || tunnels.contains(&w.id) {
            continue;
        }
        let pts: Vec<[f64; 2]> = w.points.chunks_exact(2).map(|c| [c[0] * k, c[1] * k]).collect();
        let mut run_all: Vec<[f64; 2]> = Vec::new();
        let mut run_ext: Vec<[f64; 2]> = Vec::new();
        for seg in pts.windows(2) {
            let mid = [0.5 * (seg[0][0] + seg[1][0]), 0.5 * (seg[0][1] + seg[1][1])];
            let on_mkt = corridor.in_corridor(mid, 18.0);
            if on_mkt {
                if run_all.is_empty() {
                    run_all.push(seg[0]);
                }
                run_all.push(seg[1]);
                // Strictly past tram.rs's CORRIDOR_M radius (both endpoints outside CORRIDOR_M) so zero z-fighting!
                let d0 = (seg[0][0] - ferry[0]).hypot(seg[0][1] - ferry[1]);
                let d1 = (seg[1][0] - ferry[0]).hypot(seg[1][1] - ferry[1]);
                if d0 > cutoff && d1 > cutoff {
                    if run_ext.is_empty() {
                        run_ext.push(seg[0]);
                    }
                    run_ext.push(seg[1]);
                } else if run_ext.len() >= 2 {
                    beyond_cutoff.push(std::mem::take(&mut run_ext));
                } else {
                    run_ext.clear();
                }
            } else {
                if run_all.len() >= 2 {
                    all_market.push(std::mem::take(&mut run_all));
                } else {
                    run_all.clear();
                }
                if run_ext.len() >= 2 {
                    beyond_cutoff.push(std::mem::take(&mut run_ext));
                } else {
                    run_ext.clear();
                }
            }
        }
        if run_all.len() >= 2 {
            all_market.push(run_all);
        }
        if run_ext.len() >= 2 {
            beyond_cutoff.push(run_ext);
        }
    }
    Ok((all_market, beyond_cutoff))
}

fn build_extended_rails_and_transit_lanes(
    repo_root: &Path,
    corridor: &CorridorFrame,
    std: &MarketStandards,
    q: &StreetQuery<'_>,
    b: &mut Batches,
    extra_structures: &mut Vec<Structure>,
    rep: &mut Report,
) {
    let Ok((all_market_ways, ext_ways)) = load_market_tram_ways(repo_root, corridor) else { return };

    // 1. Extended EN 14811 59R2 girder groove streetcar rails beyond 1500 m (4th St -> Octavia Blvd).
    if !ext_ways.is_empty() {
        let t = tram::build(&ext_ways, q.surface_at, q.rail_lift);
        rep.extra_rail_metres = t.metres;
        if !t.bed.is_empty() {
            extra_structures.push(Structure {
                cast: false,
                footway: false,
                kit: None,
                name: "market-st:tram-bed:concrete".into(),
                material: Material { surface: Some("concrete".into()), ..plain_material(0.92, 0.0, "asphalt") },
                mesh: t.bed,
            });
        }
        let (band_rough, band_metal) = if t.sides.is_empty() { (0.36, 1.0) } else { (tram::BAND_ROUGHNESS, tram::BAND_METALNESS) };
        if !t.heads.is_empty() {
            extra_structures.push(Structure {
                cast: false,
                footway: false,
                kit: None,
                name: "market-st:tram-heads".into(),
                material: plain_material(band_rough, band_metal, "facade-metal"),
                mesh: t.heads,
            });
        }
        if !t.grooves.is_empty() {
            extra_structures.push(Structure {
                cast: false,
                footway: false,
                kit: None,
                name: "market-st:tram-grooves".into(),
                material: plain_material(if t.sides.is_empty() { 0.9 } else { 0.95 }, 0.0, "asphalt"),
                mesh: t.grooves,
            });
        }
        if !t.sides.is_empty() {
            extra_structures.push(Structure {
                cast: false,
                footway: false,
                kit: None,
                name: "market-st:tram-sides".into(),
                material: plain_material(tram::OXIDE_ROUGHNESS, 0.0, "painted-metal"),
                mesh: t.sides,
            });
        }
        if !t.polish.is_empty() {
            extra_structures.push(Structure {
                cast: false,
                footway: false,
                kit: None,
                name: "market-st:tram-polish".into(),
                material: plain_material(tram::POLISH_ROUGHNESS, tram::POLISH_METALNESS, "facade-metal"),
                mesh: t.polish,
            });
        }
    }

    // 2. Weathered terracotta-red "MUNI ONLY" transit lane surfacing along Market Street
    //    (`08_No_Cars_-_Market_Street_-_San_Francisco.jpg`: muted brick-red epoxy coating
    //    flanking and between the F-Market rails, stopping cleanly before intersections & sidewalks).
    // Lift sits strictly above asphalt (`marking_lift * 0.55`) and below rails (`rail_lift`) and crosswalks.
    let red_lift = (q.marking_lift * 0.52).clamp(0.004, 0.010);
    let red_base = srgb_hex(0x9a4f4a);
    let manhole_iron = srgb_hex(0x323438);
    let half_lane = 0.5 * std.lane_width_m; // CaStandards `CITY_LANE_ID` (3.048 m / 2)

    for (wi, way) in all_market_ways.iter().enumerate() {
        let mut s_acc = 0.0;
        for seg in way.windows(2) {
            let (a, c) = (seg[0], seg[1]);
            let l = (c[0] - a[0]).hypot(c[1] - a[1]);
            if l < 1.0 {
                continue;
            }
            let (tx, tz) = ((c[0] - a[0]) / l, (c[1] - a[1]) / l);
            let (nx, nz) = (-tz, tx);
            let step = 4.0;
            let n_sub = (l / step).ceil().max(1.0) as usize;
            for si in 0..n_sub {
                let t0 = si as f64 / n_sub as f64;
                let t1 = (si + 1) as f64 / n_sub as f64;
                let p0 = [a[0] + (c[0] - a[0]) * t0, a[1] + (c[1] - a[1]) * t0];
                let p1 = [a[0] + (c[0] - a[0]) * t1, a[1] + (c[1] - a[1]) * t1];
                let pm = [0.5 * (p0[0] + p1[0]), 0.5 * (p0[1] + p1[1])];
                // Only paint strictly on mid-block Market Street carriageway, clear of sidewalks/crossings
                if !(q.is_carriageway)(pm[0], pm[1])
                    || (q.is_sidewalk)(pm[0] + nx * half_lane, pm[1] + nz * half_lane)
                    || (q.is_sidewalk)(pm[0] - nx * half_lane, pm[1] - nz * half_lane)
                {
                    continue;
                }
                let (along, _) = corridor.uv(pm);
                // Market Street red transit lanes run prominently from Fremont/1st St up to Van Ness (Better Market Street)
                if along < 420.0 || along > corridor.len - 180.0 {
                    continue;
                }
                // Subtle per-panel wear variation so red paint never looks like flat plastic
                let wear = 0.88 + 0.22 * hash_f64((wi as u64 * 1009) ^ (si as u64 * 37));
                let col = [red_base[0] * wear, red_base[1] * wear, red_base[2] * wear];
                let corner = |p: [f64; 2], off: f64| -> V3 {
                    let x = p[0] + nx * off;
                    let z = p[1] + nz * off;
                    [x, (q.surface_at)(x, z) + red_lift, z]
                };
                // Split into 3 lateral bands so carriageway crown never pokes through
                for &(o0, o1) in &[(-half_lane, -0.5), (-0.5, 0.5), (0.5, half_lane)] {
                    push_up_quad_world(&mut b.transit_lane, [corner(p0, o0), corner(p1, o0), corner(p1, o1), corner(p0, o1)], col);
                }
                rep.transit_lane_panels += 1;

                // Periodic flush circular cast-iron street manhole covers beside tracks (`04_1061_Streetcar`, `06_Muni_1059`).
                let seg_s = s_acc + t0 * l;
                if ((seg_s / 38.0).floor() as u64 != ((seg_s + step) / 38.0).floor() as u64) && hash_f64((wi as u64 * 73) ^ (si as u64 * 19)) > 0.35 {
                    let mx = pm[0] + nx * 2.15;
                    let mz = pm[1] + nz * 2.15;
                    if (q.is_carriageway)(mx, mz) && !(q.is_sidewalk)(mx, mz) {
                        let my = (q.surface_at)(mx, mz);
                        let mf = LocalFrame::from_dir([mx, my, mz], [tx, tz]);
                        mf.add_cyl(&mut b.vault_hatches, 0.0, 0.0, -0.01, 0.006, 0.36, 0.35, 12, manhole_iron, true);
                    }
                }
            }
            s_acc += l;
        }
    }
}

// ---------------------------------------------------------------------------
// Subsystem C & D: Sidewalk Craft (Granite Curbs, Patches, Vault Hatches, Tree Collars)
// & Signature SF Furniture (Morris Kiosks, Bigbelly Bins, Newsracks, Hydrants, Baskets)
// ---------------------------------------------------------------------------

fn build_sidewalk_and_furniture(
    corridor: &CorridorFrame,
    std: &MarketStandards,
    q: &StreetQuery<'_>,
    subway_entrances: &[[f64; 2]],
    b: &mut Batches,
    rep: &mut Report,
) {
    let granite_light = srgb_hex(0xb8b5ad);
    let granite_warm = srgb_hex(0xa8a399);
    let patch_concrete = srgb_hex(0xa3a19a);
    let patch_tar = srgb_hex(0x28282a);
    let hatch_steel = srgb_hex(0x4a4d52);
    let hatch_seam = srgb_hex(0x1f2124);
    let kiosk_green = srgb_hex(0x1d3128);
    let kiosk_gold = srgb_hex(0xc9a354);
    let poster_cream = srgb_hex(0xe8dcc2);
    let bigbelly_body = srgb_hex(0x34383e);
    let bigbelly_solar = srgb_hex(0x18202c);
    let recycle_blue = srgb_hex(0x2268a8);
    let compost_green = srgb_hex(0x2f7d44);
    let hydrant_white = srgb_hex(0xe2dfd8);
    let hydrant_blue_cap = srgb_hex(0x1e60a6);
    let hydrant_red_cap = srgb_hex(0xb32a24);
    let leaf_green = srgb_hex(0x2e5a2c);
    let petal_pink = srgb_hex(0xd44b7a);
    let petal_red = srgb_hex(0xc42b3c);
    let petal_white = srgb_hex(0xeee8e0);
    let tree_collar_col = srgb_hex(0xa6a39b);

    let mut placed_furniture: Vec<[f64; 2]> = Vec::new();
    let mut placed_kiosks: Vec<[f64; 2]> = Vec::new();
    let mut placed_bigbelly: Vec<[f64; 2]> = Vec::new();
    let mut placed_newsracks: Vec<[f64; 2]> = Vec::new();
    let mut placed_floral: Vec<[f64; 2]> = Vec::new();
    let mut placed_patches: Vec<[f64; 2]> = Vec::new();

    for (ri, run) in q.runs.iter().enumerate() {
        let rlen = run.total_len();
        if rlen < 6.0 || run.s1 <= run.s0 + 3.0 {
            continue;
        }
        let seed_run = hash_str(&run.id) ^ (ri as u64 * 997);

        for side_idx in 0..2 {
            let walk = run.walks[side_idx];
            if walk < 2.2 {
                continue;
            }
            let side = if side_idx == 0 { 1.0 } else { -1.0 };

            // 1. Dressed Sierra granite curb block coping along brick-paved Market Street runs (`07_F_Market`!).
            let block_len = std.curb_joint_m; // 1.524 m (5 ft) from CaStandards
            let curb_w = q.curb_top_width.max(std.curb_height); // from StreetOptions::curb_top_width / CaStandards
            let mut s = run.s0 + 0.6;
            let mut bi = 0u64;
            while s + block_len <= run.s1 - 0.6 {
                let sm = s + 0.5 * block_len;
                if !run.in_ramp(side_idx, sm, 0.9) {
                    if let (Some((p0, _, n0)), Some((p1, _, n1))) = (run.sample(s + 0.01), run.sample(s + block_len - 0.01)) {
                        let lat0 = run.half_width + 0.02;
                        let lat1 = run.half_width + curb_w;
                        let pt = |p: [f64; 2], n: [f64; 2], lat: f64| -> V3 {
                            let x = p[0] + n[0] * side * lat;
                            let z = p[1] + n[1] * side * lat;
                            [x, (q.surface_at)(x, z) + 0.004, z]
                        };
                        let mid_x = 0.5 * (p0[0] + p1[0]) + n0[0] * side * (run.half_width + 0.12);
                        let mid_z = 0.5 * (p0[1] + p1[1]) + n0[1] * side * (run.half_width + 0.12);
                        if !(q.is_ramp)(mid_x, mid_z) && !(q.is_building)(mid_x, mid_z) && !near_any(subway_entrances, [mid_x, mid_z], 4.0) {
                            let k = 0.93 + 0.14 * hash_f64(seed_run ^ (bi * 41 + side_idx as u64 * 7));
                            let base = if (bi + side_idx as u64) % 3 == 0 { granite_warm } else { granite_light };
                            let col = [base[0] * k, base[1] * k, base[2] * k];
                            push_up_quad_world(&mut b.curb_granite, [pt(p0, n0, lat0), pt(p1, n1, lat0), pt(p1, n1, lat1), pt(p0, n0, lat1)], col);
                            rep.granite_curb_blocks += 1;
                        }
                    }
                }
                s += block_len;
                bi += 1;
            }

            // Furnishing zone lateral offset per CaStandards (`edge_offset_m` + half fixture width, keeping `throughway_min_m` clear).
            let furn_lat = run.half_width + (std.edge_offset_m + 0.48).min(walk - std.throughway_min_m - 0.45).max(std.edge_offset_m + 0.28);
            let outer_walk_clear = walk >= std.throughway_min_m + std.furnishing_zone_m + 0.35;

            // 2. Deterministic grey poured-concrete utility patch squares & PG&E/SFPUC metal vault hatches.
            let patch_pitch = 16.0;
            let mut ps = run.s0 + 5.0 + 4.0 * hash_f64(seed_run ^ (side_idx as u64 + 11));
            let mut pi = 0u64;
            while ps <= run.s1 - 5.0 {
                if !run.in_ramp(side_idx, ps, 2.5) {
                    if let Some((p, tan, nrm)) = run.sample(ps) {
                        let lat = run.half_width + 1.05 + (walk - 2.1).max(0.0) * 0.45 * hash_f64(seed_run ^ (pi * 53 + 3));
                        let cx = p[0] + nrm[0] * side * lat;
                        let cz = p[1] + nrm[1] * side * lat;
                        if (q.is_sidewalk)(cx, cz)
                            && !(q.is_carriageway)(cx, cz)
                            && !(q.is_building)(cx, cz)
                            && !(q.is_ramp)(cx, cz)
                            && !near_any(subway_entrances, [cx, cz], SUBWAY_CLEARANCE_M)
                            && !near_any(&q.tree_sites, [cx, cz], 2.2)
                            && !near_any(&placed_patches, [cx, cz], 9.0)
                        {
                            let h_roll = hash_f64(seed_run ^ (pi * 71 + side_idx as u64 * 19));
                            let frame = LocalFrame::from_dir([cx, (q.surface_at)(cx, cz), cz], tan);
                            if h_roll < 0.55 {
                                // Grey concrete utility repair slab (1x2 or 2x2 scoring grid units) with dark saw-cut border.
                                let pw = std.scoring_grid_m * if h_roll < 0.25 { 1.4 } else { 1.8 };
                                let pl = std.scoring_grid_m * if h_roll < 0.35 { 1.6 } else { 2.2 };
                                let corners_ok = [[-0.5 * pl, -0.5 * pw], [0.5 * pl, -0.5 * pw], [0.5 * pl, 0.5 * pw], [-0.5 * pl, 0.5 * pw]]
                                    .iter()
                                    .all(|&[lx, lz]| {
                                        let wpt = frame.pt(lx, 0.0, lz);
                                        (q.is_sidewalk)(wpt[0], wpt[2]) && !(q.is_building)(wpt[0], wpt[2]) && !(q.is_carriageway)(wpt[0], wpt[2])
                                    });
                                if corners_ok {
                                    let emit_patch_quad = |m: &mut MeshArrays, x0: f64, x1: f64, z0: f64, z1: f64, lift: f64, col: Rgb| {
                                        let corner = |lx: f64, lz: f64| -> V3 {
                                            let wp = frame.pt(lx, 0.0, lz);
                                            [wp[0], (q.surface_at)(wp[0], wp[2]) + lift, wp[2]]
                                        };
                                        push_up_quad_world(m, [corner(x0, z0), corner(x1, z0), corner(x1, z1), corner(x0, z1)], col);
                                    };
                                    let shade_k = 0.90 + 0.16 * hash_f64(seed_run ^ (pi * 199));
                                    let col = [patch_concrete[0] * shade_k, patch_concrete[1] * shade_k, patch_concrete[2] * shade_k];
                                    // Dark asphalt/tar cut border
                                    emit_patch_quad(&mut b.utility_patches, -0.5 * pl - 0.03, 0.5 * pl + 0.03, -0.5 * pw - 0.03, 0.5 * pw + 0.03, 0.0035, patch_tar);
                                    // Inner scored concrete repair slab
                                    emit_patch_quad(&mut b.utility_patches, -0.5 * pl, 0.5 * pl, -0.5 * pw, 0.5 * pw, 0.0050, col);
                                    placed_patches.push([cx, cz]);
                                    rep.utility_patches += 1;
                                }
                            } else {
                                // Flush cast-iron / steel twin-door PG&E / SFPUC sidewalk utility vault hatch (`07_San_Francisco_721`!).
                                let hl = 0.72;
                                let hw = 0.48;
                                let corners_ok = [[-hl, -hw], [hl, -hw], [hl, hw], [-hl, hw]].iter().all(|&[lx, lz]| {
                                    let wpt = frame.pt(lx, 0.0, lz);
                                    (q.is_sidewalk)(wpt[0], wpt[2]) && !(q.is_building)(wpt[0], wpt[2]) && !(q.is_carriageway)(wpt[0], wpt[2])
                                });
                                if corners_ok {
                                    let emit_hatch = |m: &mut MeshArrays, x0: f64, x1: f64, z0: f64, z1: f64, lift: f64, col: Rgb| {
                                        let corner = |lx: f64, lz: f64| -> V3 {
                                            let wp = frame.pt(lx, 0.0, lz);
                                            [wp[0], (q.surface_at)(wp[0], wp[2]) + lift, wp[2]]
                                        };
                                        push_up_quad_world(m, [corner(x0, z0), corner(x1, z0), corner(x1, z1), corner(x0, z1)], col);
                                    };
                                    // Outer iron frame + twin doors + center seam
                                    emit_hatch(&mut b.vault_hatches, -hl, hl, -hw, hw, 0.0040, hatch_seam);
                                    emit_hatch(&mut b.vault_hatches, -hl + 0.05, -0.015, -hw + 0.05, hw - 0.05, 0.0055, hatch_steel);
                                    emit_hatch(&mut b.vault_hatches, 0.015, hl - 0.05, -hw + 0.05, hw - 0.05, 0.0055, hatch_steel);
                                    placed_patches.push([cx, cz]);
                                    rep.vault_hatches += 1;
                                }
                            }
                        }
                    }
                }
                ps += patch_pitch;
                pi += 1;
            }

            if !outer_walk_clear {
                continue;
            }

            // Helper to test whether a furnishing-zone point is clear of roads, ramps, buildings, trees, subways, and prior props.
            let can_place_at = |x: f64, z: f64, rad: f64, placed: &[[f64; 2]]| -> bool {
                (q.is_sidewalk)(x, z)
                    && !(q.is_carriageway)(x, z)
                    && !(q.is_building)(x, z)
                    && !(q.is_ramp)(x, z)
                    && !near_any(subway_entrances, [x, z], SUBWAY_CLEARANCE_M)
                    && !near_any(&q.tree_sites, [x, z], std.hydrant_clear_m + rad)
                    && !near_any(placed, [x, z], 4.2 + rad)
            };

            // 3. Iconic Dark Hunter-Green Cylindrical SF JCDecaux Advertising Kiosk (Morris Column, `05_Market_Street_at_Kearny`!).
            if walk >= 3.8 && rlen >= 28.0 {
                let ks = run.s0 + (run.s1 - run.s0) * 0.28;
                if !run.in_ramp(side_idx, ks, 3.0) {
                    if let Some((p, tan, nrm)) = run.sample(ks) {
                        let klat = run.half_width + (std.edge_offset_m + 0.85).min(walk - std.throughway_min_m - 0.72);
                        let kx = p[0] + nrm[0] * side * klat;
                        let kz = p[1] + nrm[1] * side * klat;
                        if can_place_at(kx, kz, 0.85, &placed_furniture) && !near_any(&placed_kiosks, [kx, kz], 58.0) {
                            let ky = (q.surface_at)(kx, kz);
                            let kf = LocalFrame::from_dir([kx, ky, kz], tan);
                            if crate::features::market_corridor_look() {
                                // (`--market-corridor-look`, 01_market_spear_sw_1to1.png): authentic glossy
                                // hunter-green cast-iron JCDecaux Morris kiosk with metallic brass trim,
                                // multi-band backlit SF cultural poster drum, and curved reflective glass.
                                let enamel_green = srgb_hex(0x224637);
                                let enamel_dark = srgb_hex(0x19362a);
                                let brass_gold = srgb_hex(0xd4af58);
                                let poster_alt = (placed_kiosks.len() + ri) % 2 == 1;
                                let (p_main, p_head, p_band, p_accent) = if poster_alt {
                                    (srgb_hex(0x1f5278), srgb_hex(0xebe5da), srgb_hex(0xc43c2c), srgb_hex(0xd8a846))
                                } else {
                                    (srgb_hex(0x155ea8), srgb_hex(0x3a8ed8), srgb_hex(0xede8de), srgb_hex(0xc83c2c))
                                };
                                // Stepped molded cast-iron pedestal plinth + brass base collar
                                kf.add_cyl(&mut b.kiosk_enamel, 0.0, 0.0, -0.06, 0.28, 0.74, 0.70, 16, enamel_dark, true);
                                kf.add_cyl(&mut b.kiosk_enamel, 0.0, 0.0, 0.28, 0.64, 0.66, 0.60, 16, enamel_green, true);
                                kf.add_cyl(&mut b.kiosk_brass, 0.0, 0.0, 0.64, 0.70, 0.615, 0.605, 16, brass_gold, true);
                                // Backlit multi-band SF cultural poster drum (deep cobalt/ivory/vermilion blocks)
                                kf.add_cyl(&mut b.shelter_vitrine, 0.0, 0.0, 0.70, 0.96, 0.545, 0.545, 16, p_accent, false);
                                kf.add_cyl(&mut b.shelter_vitrine, 0.0, 0.0, 0.96, 1.56, 0.545, 0.545, 16, p_main, false);
                                kf.add_cyl(&mut b.shelter_vitrine, 0.0, 0.0, 1.56, 1.98, 0.545, 0.545, 16, p_band, false);
                                kf.add_cyl(&mut b.shelter_vitrine, 0.0, 0.0, 1.98, 2.34, 0.545, 0.545, 16, p_main, false);
                                kf.add_cyl(&mut b.shelter_vitrine, 0.0, 0.0, 2.34, 2.58, 0.545, 0.545, 16, p_head, false);
                                // Curved reflective tempered-glass outer vitrine cylinder
                                kf.add_cyl(&mut b.shelter_glass, 0.0, 0.0, 0.70, 2.58, 0.570, 0.570, 16, srgb_hex(0xb8c8d4), false);
                                // 4 fluted hunter-green cast-iron pilasters with metallic brass capitals
                                for k_i in 0..4 {
                                    let ang = k_i as f64 * (PI * 0.5) + 0.4;
                                    let (px, pz) = (ang.cos() * 0.582, ang.sin() * 0.582);
                                    kf.add_cyl(&mut b.kiosk_enamel, px, pz, 0.66, 2.52, 0.052, 0.048, 8, enamel_green, true);
                                    kf.add_cyl(&mut b.kiosk_brass, px, pz, 2.50, 2.60, 0.062, 0.068, 8, brass_gold, true);
                                }
                                // Ornate cornice + gleaming metallic brass "SAN FRANCISCO" frieze ring
                                kf.add_cyl(&mut b.kiosk_enamel, 0.0, 0.0, 2.58, 2.86, 0.66, 0.74, 16, enamel_green, true);
                                kf.add_cyl(&mut b.kiosk_brass, 0.0, 0.0, 2.65, 2.78, 0.715, 0.725, 16, brass_gold, false);
                                // Stepped ribbed bell-dome roof + brass crown collar, orb & finial spire
                                kf.add_cyl(&mut b.kiosk_enamel, 0.0, 0.0, 2.86, 3.26, 0.70, 0.54, 16, enamel_green, true);
                                kf.add_cyl(&mut b.kiosk_enamel, 0.0, 0.0, 3.26, 3.64, 0.54, 0.24, 16, enamel_dark, true);
                                kf.add_cyl(&mut b.kiosk_brass, 0.0, 0.0, 3.62, 3.74, 0.24, 0.16, 12, brass_gold, true);
                                kf.add_cyl(&mut b.kiosk_enamel, 0.0, 0.0, 3.74, 3.92, 0.15, 0.09, 12, enamel_green, true);
                                kf.add_cyl(&mut b.kiosk_brass, 0.0, 0.0, 3.92, 4.04, 0.095, 0.095, 10, brass_gold, true);
                                kf.add_cyl(&mut b.kiosk_brass, 0.0, 0.0, 4.04, 4.30, 0.045, 0.014, 8, brass_gold, true);
                            } else {
                                // Circular molded cast-iron base plinth embedded into sidewalk
                                kf.add_cyl(&mut b.kiosk_green, 0.0, 0.0, -0.06, 0.34, 0.72, 0.68, 14, kiosk_green, true);
                                kf.add_cyl(&mut b.kiosk_green, 0.0, 0.0, 0.34, 0.68, 0.64, 0.60, 14, kiosk_green, true);
                                // Illuminated cylindrical poster drum
                                kf.add_cyl(&mut b.shelter_vitrine, 0.0, 0.0, 0.68, 2.58, 0.56, 0.56, 14, poster_cream, false);
                                // 4 fluted vertical dark-green cast-iron pilasters framing poster bays
                                for k_i in 0..4 {
                                    let ang = k_i as f64 * (PI * 0.5) + 0.4;
                                    let (px, pz) = (ang.cos() * 0.57, ang.sin() * 0.57);
                                    kf.add_cyl(&mut b.kiosk_green, px, pz, 0.66, 2.62, 0.055, 0.050, 6, kiosk_green, true);
                                }
                                // Cornice frieze ring + gold-bronze "SAN FRANCISCO" trim accent
                                kf.add_cyl(&mut b.kiosk_green, 0.0, 0.0, 2.58, 2.84, 0.65, 0.72, 14, kiosk_green, true);
                                kf.add_cyl(&mut b.kiosk_green, 0.0, 0.0, 2.66, 2.75, 0.69, 0.69, 14, kiosk_gold, false);
                                // Stepped ribbed bell-dome roof + finial spire
                                kf.add_cyl(&mut b.kiosk_green, 0.0, 0.0, 2.84, 3.24, 0.68, 0.52, 14, kiosk_green, true);
                                kf.add_cyl(&mut b.kiosk_green, 0.0, 0.0, 3.24, 3.62, 0.52, 0.24, 14, kiosk_green, true);
                                kf.add_cyl(&mut b.kiosk_green, 0.0, 0.0, 3.62, 3.88, 0.16, 0.08, 10, kiosk_green, true);
                                kf.add_cyl(&mut b.kiosk_green, 0.0, 0.0, 3.88, 4.24, 0.045, 0.018, 8, kiosk_gold, true);
                            }

                            // Soft warm poster-drum night glow
                            b.lights.push(LandmarkLight {
                                meshed_lens: false,
                                covered_road: false,
                                pos: [kx, ky + 1.95, kz],
                                base: [kx, ky, kz],
                                colour_linear: [1.0, 0.88, 0.66],
                                intensity: 110.0,
                                range_m: 7.5,
                                decay: 2.0,
                                angle: 1.35,
                                penumbra: 0.65,
                                source_lift_m: 0.0,
                            });
                            placed_kiosks.push([kx, kz]);
                            placed_furniture.push([kx, kz]);
                            rep.kiosks += 1;
                        }
                    }
                }
            }

            // 4. Bigbelly Twin Solar Compactor Trash & Recycling Stations (near block ends, realistic ~38 m spacing).
            let bb_fracs: &[f64] = if rlen >= 34.0 { &[0.14_f64, 0.86_f64] } else { &[0.18_f64] };
            for &frac in bb_fracs {
                let bs = run.s0 + (run.s1 - run.s0) * frac;
                if run.in_ramp(side_idx, bs, 2.2) {
                    continue;
                }
                let Some((p, tan, nrm)) = run.sample(bs) else { continue };
                let bx = p[0] + nrm[0] * side * furn_lat;
                let bz = p[1] + nrm[1] * side * furn_lat;
                if !can_place_at(bx, bz, 0.70, &placed_furniture) || near_any(&placed_bigbelly, [bx, bz], 38.0) {
                    continue;
                }
                let by = (q.surface_at)(bx, bz);
                let bf = LocalFrame::from_dir([bx, by, bz], tan);
                // Paired twin bins: Recycle (blue accent) + Landfill/Compost (green/charcoal accent)
                for (bi_k, (ox, accent)) in [(-0.36_f64, recycle_blue), (0.36_f64, compost_green)].iter().enumerate() {
                    let _ = bi_k;
                    // Body cabinet embedded -0.04 m into brick
                    bf.add_box(&mut b.bigbelly, ox - 0.30, ox + 0.30, -0.04, 1.12, -0.31, 0.31, bigbelly_body, ALL);
                    // Color-coded SF recycling/compost header stripe
                    bf.add_box(&mut b.bigbelly, ox - 0.31, ox + 0.31, 0.84, 1.02, -0.32, 0.32, *accent, ALL);
                    // Sloped photovoltaic solar hood on top
                    bf.add_box(&mut b.bigbelly, ox - 0.31, ox + 0.31, 1.12, 1.24, -0.30, 0.30, bigbelly_solar, ALL);
                    // Brushed stainless hopper handle + foot pedal
                    bf.add_box(&mut b.shelter_bench, ox - 0.14, ox + 0.14, 0.90, 0.94, 0.31, 0.36, srgb_hex(0xb8bcc2), ALL);
                    bf.add_box(&mut b.shelter_bench, ox - 0.10, ox + 0.10, 0.04, 0.08, 0.31, 0.40, srgb_hex(0x989ca2), ALL);
                }
                placed_bigbelly.push([bx, bz]);
                placed_furniture.push([bx, bz]);
                rep.bigbelly_stations += 1;
            }

            // 5. Clustered Dark Hunter-Green SF Multi-Bay Pedestal Newsrack Banks (`07_F_Market` & `02_Main_Street`).
            let ns = run.s0 + (run.s1 - run.s0) * 0.56;
            if !run.in_ramp(side_idx, ns, 2.0) {
                if let Some((p, tan, nrm)) = run.sample(ns) {
                    let nx_p = p[0] + nrm[0] * side * furn_lat;
                    let nz_p = p[1] + nrm[1] * side * furn_lat;
                    if can_place_at(nx_p, nz_p, 1.0, &placed_furniture) && !near_any(&placed_newsracks, [nx_p, nz_p], 62.0) {
                        let ny = (q.surface_at)(nx_p, nz_p);
                        let nf = LocalFrame::from_dir([nx_p, ny, nz_p], tan);
                        // 3-bay dark green steel pedestal bank
                        let bays = 3usize;
                        let bay_w = 0.50;
                        let total_w = bays as f64 * bay_w;
                        // Shared steel mounting rail & legs
                        nf.add_box(&mut b.kiosk_green, -0.5 * total_w, 0.5 * total_w, 0.24, 0.32, -0.18, 0.18, kiosk_green, ALL);
                        for &lx in &[-0.42 * total_w, 0.42 * total_w] {
                            nf.add_box(&mut b.kiosk_green, lx - 0.05, lx + 0.05, -0.04, 0.28, -0.16, 0.16, kiosk_green, NO_BOTTOM);
                        }
                        for bi_k in 0..bays {
                            let x0 = -0.5 * total_w + bi_k as f64 * bay_w + 0.02;
                            let x1 = x0 + bay_w - 0.04;
                            nf.add_box(&mut b.kiosk_green, x0, x1, 0.32, 1.18, -0.22, 0.22, kiosk_green, ALL);
                            // Rounded-top hood cap
                            nf.add_box(&mut b.kiosk_green, x0 - 0.01, x1 + 0.01, 1.18, 1.24, -0.20, 0.20, kiosk_green, ALL);
                            // Front clear display window over paper stack
                            nf.add_box(&mut b.shelter_vitrine, x0 + 0.06, x1 - 0.06, 0.62, 1.06, 0.215, 0.232, poster_cream, ALL);
                        }
                        placed_newsracks.push([nx_p, nz_p]);
                        placed_furniture.push([nx_p, nz_p]);
                        rep.newsrack_banks += 1;
                    }
                }
            }

            // 6. Authentic White SF Fire Hydrant with Blue/Red Bonnet near corner (`07_F_Market` left foreground!).
            let hs = run.s0 + 3.2;
            if hs < run.s1 - 4.0 && !run.in_ramp(side_idx, hs, 1.6) {
                if let Some((p, tan, nrm)) = run.sample(hs) {
                    let hlat = run.half_width + std.edge_offset_m + 0.14;
                    let hx = p[0] + nrm[0] * side * hlat;
                    let hz = p[1] + nrm[1] * side * hlat;
                    if can_place_at(hx, hz, 0.35, &placed_furniture) && hash_f64(seed_run ^ (side_idx as u64 * 313)) < 0.65 {
                        let hy = (q.surface_at)(hx, hz);
                        let hf = LocalFrame::from_dir([hx, hy, hz], tan);
                        let cap_col = if (ri + side_idx) % 4 == 0 { hydrant_red_cap } else { hydrant_blue_cap };
                        // Lower flange & barrel embedded into brick
                        hf.add_cyl(&mut b.bigbelly, 0.0, 0.0, -0.05, 0.12, 0.17, 0.15, 10, hydrant_white, true);
                        hf.add_cyl(&mut b.bigbelly, 0.0, 0.0, 0.12, 0.66, 0.135, 0.13, 10, hydrant_white, true);
                        // Side hose nozzles
                        hf.add_box(&mut b.bigbelly, -0.20, 0.20, 0.44, 0.56, -0.06, 0.06, hydrant_white, ALL);
                        hf.add_box(&mut b.bigbelly, -0.06, 0.06, 0.42, 0.56, -0.18, 0.18, hydrant_white, ALL);
                        // Color-coded SF AWSS/pressure bonnet & pentagon operating nut
                        hf.add_cyl(&mut b.bigbelly, 0.0, 0.0, 0.66, 0.80, 0.145, 0.09, 10, cap_col, true);
                        hf.add_cyl(&mut b.bigbelly, 0.0, 0.0, 0.80, 0.86, 0.045, 0.040, 6, cap_col, true);
                        placed_furniture.push([hx, hz]);
                        rep.hydrants += 1;
                    }
                }
            }

            // 7. Grounded Ornamental Cast-Iron Market Street Floral Standards & Hanging Basket Pairs (`07_San_Francisco_721`!).
            // Every basket pair hangs from a solid cast-iron fluted standard embedded -0.06 m into the
            // brick sidewalk (zero floating mid-air brackets), clear of ramps, trees, subways, and prior props.
            let basket_pitch = 42.0;
            let mut fl_s = run.s0 + 12.0;
            let mut fi = 0u64;
            while fl_s <= run.s1 - 12.0 {
                if !run.in_ramp(side_idx, fl_s, 2.0) {
                    if let Some((p, tan, nrm)) = run.sample(fl_s) {
                        let fx = p[0] + nrm[0] * side * furn_lat;
                        let fz = p[1] + nrm[1] * side * furn_lat;
                        if can_place_at(fx, fz, 0.55, &placed_furniture) && !near_any(&placed_floral, [fx, fz], 38.0) {
                            let fy = (q.surface_at)(fx, fz);
                            let ff = LocalFrame::from_dir([fx, fy, fz], tan);
                            let post_h = 3.55;
                            let iron_col = srgb_hex(0x282b30);
                            let gold_ring = srgb_hex(0xb8964c);
                            // Grounded octagonal cast-iron pedestal base & fluted column shaft (embedded -0.06 m)
                            ff.add_cyl(&mut b.shelter_frame, 0.0, 0.0, -0.06, 0.48, 0.19, 0.145, 8, iron_col, true);
                            ff.add_cyl(&mut b.shelter_frame, 0.0, 0.0, 0.48, 0.66, 0.15, 0.105, 8, iron_col, true);
                            ff.add_cyl(&mut b.shelter_frame, 0.0, 0.0, 0.66, 3.88, 0.10, 0.072, 8, iron_col, true);
                            ff.add_cyl(&mut b.shelter_frame, 0.0, 0.0, 3.88, 4.02, 0.105, 0.095, 8, gold_ring, true);
                            ff.add_cyl(&mut b.shelter_frame, 0.0, 0.0, 4.02, 4.28, 0.065, 0.020, 8, iron_col, true);
                            // Twin dark-iron cross-bracket & diagonal scroll knee braces bolted to shaft
                            ff.add_box(&mut b.shelter_frame, -0.58, 0.58, post_h, post_h + 0.045, -0.025, 0.025, iron_col, ALL);
                            for &bx_off in &[-0.50_f64, 0.50_f64] {
                                // Diagonal support brace from shaft to hanger arm
                                ff.add_beam(&mut b.shelter_frame, [bx_off.signum() * 0.06, post_h - 0.32, 0.0], [bx_off * 0.78, post_h + 0.01, 0.0], 0.020, 0.020, iron_col);
                                // Hanging chain rod
                                ff.add_beam(&mut b.shelter_frame, [bx_off, post_h, 0.0], [bx_off, post_h - 0.34, 0.0], 0.018, 0.018, iron_col);
                                // Mossy hanging basket bowl
                                ff.add_cyl(&mut b.floral_foliage, bx_off, 0.0, post_h - 0.58, post_h - 0.34, 0.14, 0.28, 8, leaf_green, true);
                                // Overflowing lush trailing foliage & pink/red/white geranium blossom clusters
                                ff.add_cyl(&mut b.floral_foliage, bx_off, 0.0, post_h - 0.42, post_h - 0.20, 0.32, 0.22, 8, leaf_green, true);
                                let pcol = match (fi + if bx_off > 0.0 { 1 } else { 0 }) % 3 {
                                    0 => petal_pink,
                                    1 => petal_red,
                                    _ => petal_white,
                                };
                                for c_i in 0..5 {
                                    let ang = c_i as f64 * TAU / 5.0 + fi as f64 * 0.7;
                                    let (ox, oz) = (bx_off + ang.cos() * 0.21, ang.sin() * 0.21);
                                    ff.add_cyl(&mut b.floral_petals, ox, oz, post_h - 0.36, post_h - 0.18, 0.11, 0.07, 6, pcol, true);
                                }
                                rep.flower_baskets += 1;
                            }
                            placed_floral.push([fx, fz]);
                            placed_furniture.push([fx, fz]);
                        }
                    }
                }
                fl_s += basket_pitch;
                fi += 1;
            }
        }
    }

    // 8. Flush concrete tree-well collar rings strictly outside `EmbarcaderoTreeGrate`
    //    (`basins.rs` grate outer radius = `0.5 * across * 0.92`; `0.96` keeps >= 30 mm radial clearance).
    //    Under `--market-corridor-look` (01_market_spear_sw_1to1.png & 06_market_main_tree_grates.png),
    //    real Market St cast-iron tree grates sit flush in the clay bricks without pale concrete rings
    //    (and empty unplanted survey sites must never show floating white circles on bare brick).
    if !crate::features::market_corridor_look() {
        let collar_r_inner = 0.5 * std.tree_basin_m * 0.96;
        let collar_r_outer = collar_r_inner + 0.14;
        for &tsite in &q.tree_sites {
            if !corridor.in_corridor(tsite, 26.0)
                || !(q.is_sidewalk)(tsite[0], tsite[1])
                || (q.is_building)(tsite[0], tsite[1])
                || (q.is_carriageway)(tsite[0], tsite[1])
            {
                continue;
            }
            let segs = 12usize;
            let outer_clear = (0..segs).all(|i| {
                let a = (i as f64 / segs as f64) * TAU;
                let ox = tsite[0] + a.cos() * collar_r_outer;
                let oz = tsite[1] + a.sin() * collar_r_outer;
                !(q.is_building)(ox, oz) && !(q.is_carriageway)(ox, oz)
            });
            if !outer_clear {
                continue;
            }
            for i in 0..segs {
                let a0 = (i as f64 / segs as f64) * TAU;
                let a1 = ((i + 1) as f64 / segs as f64) * TAU;
                let pt = |ang: f64, r: f64| -> V3 {
                    let x = tsite[0] + ang.cos() * r;
                    let z = tsite[1] + ang.sin() * r;
                    [x, (q.surface_at)(x, z) + 0.005, z]
                };
                push_up_quad_world(
                    &mut b.utility_patches,
                    [pt(a0, collar_r_inner), pt(a0, collar_r_outer), pt(a1, collar_r_outer), pt(a1, collar_r_inner)],
                    tree_collar_col,
                );
            }
        }
    }

    // 9. Powell Street Cable Car Wooden-Plank Turntable & Chained Granite Bollards (`07_San_Francisco_721`!).
    let pt_c = eo_data::groundscale::plan(POWELL_TURNTABLE_SURVEYED);
    if !(q.is_building)(pt_c[0], pt_c[1]) {
        let py = (q.surface_at)(pt_c[0], pt_c[1]);
        let tf = LocalFrame::from_dir([pt_c[0], py, pt_c[1]], corridor.u);
        let r_deck = 3.85;
        let plank_wood = srgb_hex(0x6d6152);
        let plank_wood_alt = srgb_hex(0x615648);
        let steel_ring = srgb_hex(0x3a3d42);
        // Circular wooden plank deck (16 wedges) flush at +0.007 m + steel rim collar
        let segs = 20usize;
        for i in 0..segs {
            let a0 = (i as f64 / segs as f64) * TAU;
            let a1 = ((i + 1) as f64 / segs as f64) * TAU;
            let p_at = |ang: f64, r: f64, lift: f64| -> V3 {
                let x = pt_c[0] + ang.cos() * r;
                let z = pt_c[1] + ang.sin() * r;
                [x, (q.surface_at)(x, z) + lift, z]
            };
            let wcol = if i % 2 == 0 { plank_wood } else { plank_wood_alt };
            let c3 = [pt_c[0], py + 0.007, pt_c[1]];
            let v0 = p_at(a0, r_deck - 0.12, 0.007);
            let v1 = p_at(a1, r_deck - 0.12, 0.007);
            let e1 = [v0[0] - c3[0], v0[2] - c3[2]];
            let e2 = [v1[0] - c3[0], v1[2] - c3[2]];
            if e1[1] * e2[0] - e1[0] * e2[1] > 0.0 {
                b.powell_wood.tri(c3, v0, v1, wcol);
            } else {
                b.powell_wood.tri(c3, v1, v0, wcol);
            }
            push_up_quad_world(
                &mut b.vault_hatches,
                [p_at(a0, r_deck - 0.12, 0.008), p_at(a0, r_deck, 0.008), p_at(a1, r_deck, 0.008), p_at(a1, r_deck - 0.12, 0.008)],
                steel_ring,
            );
        }
        // Semi-circular ring of chunky grey granite crowd-control bollards with iron chains on the Market/Hallidie side
        let bollard_r = r_deck + 1.05;
        let mut prev_top: Option<[f64; 3]> = None;
        for bi in 0..9 {
            let ang = -0.25 * PI + (bi as f64 / 8.0) * (1.25 * PI);
            let lx = ang.cos() * bollard_r;
            let lz = ang.sin() * bollard_r;
            let wp = tf.pt(lx, 0.0, lz);
            if (q.is_building)(wp[0], wp[2]) || (q.is_carriageway)(wp[0], wp[2]) {
                prev_top = None;
                continue;
            }
            let by = (q.surface_at)(wp[0], wp[2]) - tf.oy;
            tf.add_cyl(&mut b.island_granite, lx, lz, by - 0.06, by + 0.86, 0.15, 0.145, 10, granite_light, true);
            let top_p = [lx, by + 0.72, lz];
            if let Some(prev) = prev_top {
                let mid = [0.5 * (prev[0] + top_p[0]), 0.5 * (prev[1] + top_p[1]) - 0.11, 0.5 * (prev[2] + top_p[2])];
                tf.add_beam(&mut b.shelter_frame, prev, mid, 0.022, 0.022, srgb_hex(0x36393f));
                tf.add_beam(&mut b.shelter_frame, mid, top_p, 0.022, 0.022, srgb_hex(0x36393f));
            }
            prev_top = Some(top_p);
        }
    }
}

// ---------------------------------------------------------------------------
// Subsystem E: Rich Ground-Floor Market Street Storefront Depth, Canopies, Awnings & Banners
// ---------------------------------------------------------------------------

fn build_storefront_details(
    repo_root: &Path,
    corridor: &CorridorFrame,
    std: &MarketStandards,
    q: &StreetQuery<'_>,
    subway_entrances: &[[f64; 2]],
    b: &mut Batches,
    rep: &mut Report,
) {
    use std::io::Read;
    #[derive(Deserialize)]
    struct CityBuilding {
        #[serde(default)]
        id: serde_json::Value,
        #[serde(default)]
        height: Option<f64>,
        #[serde(default)]
        levels: Option<f64>,
        #[serde(default)]
        points: Vec<f64>,
    }
    #[derive(Deserialize)]
    struct CityFile {
        #[serde(rename = "detailBuildings", default)]
        detail_buildings: Vec<CityBuilding>,
    }

    let fallback_buildings: Vec<MarketBuilding>;
    let buildings: &[MarketBuilding] = if !q.buildings.is_empty() {
        &q.buildings
    } else {
        let Ok(bytes) = std::fs::read(repo_root.join("public/data/sf/sf-city.json.gz")) else { return };
        let mut txt = String::new();
        if flate2::read::GzDecoder::new(&bytes[..]).read_to_string(&mut txt).is_err() {
            return;
        }
        let Ok(city) = serde_json::from_str::<CityFile>(&txt) else { return };
        let k = eo_data::groundscale::scale();
        fallback_buildings = city
            .detail_buildings
            .into_iter()
            .filter_map(|bld| {
                let id_str = match bld.id {
                    serde_json::Value::String(s) => s.trim_start_matches("sf-building-").to_string(),
                    serde_json::Value::Number(n) => n.to_string(),
                    _ => return None,
                };
                let h = bld.height.unwrap_or_else(|| bld.levels.unwrap_or(0.0) * 3.5);
                if h < 4.0 || bld.points.len() < 6 {
                    return None;
                }
                let ring = bld.points.chunks_exact(2).map(|c| [c[0] * k, c[1] * k]).collect();
                Some(MarketBuilding { id: id_str, height: h, ring })
            })
            .collect();
        &fallback_buildings
    };

    // Curated SF Market Street storefront palettes (grounded in `07_F_Market`, `05_Walking_in_the_Streets`, `08_No_Cars`).
    let stone_plinths = [srgb_hex(0x3a3b3e), srgb_hex(0x7c7870), srgb_hex(0xb8ad9b), srgb_hex(0x5a5650)];
    let tile_risers = [srgb_hex(0x283834), srgb_hex(0x4b352c), srgb_hex(0x2c3645), srgb_hex(0x63302b)];
    let awning_fabrics = [srgb_hex(0x5e2024), srgb_hex(0x1f362c), srgb_hex(0x252830), srgb_hex(0x213148), srgb_hex(0x4a3b2c)];
    let dark_bronze = srgb_hex(0x212326);
    let banner_black = srgb_hex(0x191b1f);
    let banner_accent = srgb_hex(0xc8b896);
    let recess_dark = srgb_hex(0x0c0e11);
    let glass_tint = srgb_hex(0xb8ccd6);
    let terracotta_pot = srgb_hex(0x9b573b);
    let recess_tones = [srgb_hex(0x0b0e12), srgb_hex(0x110e0c), srgb_hex(0x0b1015), srgb_hex(0x0f0d12)];
    let fascia_colors = [srgb_hex(0x1d232b), srgb_hex(0x471e1e), srgb_hex(0x1b2f26), srgb_hex(0x2b2928), srgb_hex(0x212c3c)];
    let blade_colors = [srgb_hex(0x263242), srgb_hex(0x6b2824), srgb_hex(0x1e382e), srgb_hex(0x363438)];

    let clear_head_m = 2.62; // > 2.44 m SF Planning Code minimum awning clearance
    let max_proj = (std.frontage_zone_m + 0.50).min(1.12); // <= 1.219 m SF Planning Code awning max

    for bld in buildings {
        let id_str = bld.id.trim_start_matches("sf-building-");
        // Skip buildings already drawn by bespoke hero landmarks or authored GLBs
        if q.claimed_buildings.contains(id_str) {
            continue;
        }
        let h = bld.height;
        if h < 4.0 || bld.ring.len() < 3 {
            continue;
        }
        let ring = &bld.ring;
        let n = ring.len();
        let area2: f64 = (0..n).map(|i| ring[i][0] * ring[(i + 1) % n][1] - ring[(i + 1) % n][0] * ring[i][1]).sum();
        let orient = if area2 >= 0.0 { 1.0 } else { -1.0 };

        for i in 0..n {
            let a = ring[i];
            let c = ring[(i + 1) % n];
            let (ex, ez) = (c[0] - a[0], c[1] - a[1]);
            let el = ex.hypot(ez);
            if el < 6.0 {
                continue;
            }
            let (ux, uz) = (ex / el, ez / el);
            // Outward normal of building wall
            let (ox, oz) = (uz * orient, -ux * orient);
            // Must run nearly parallel to Market Street
            if (ux * corridor.u[0] + uz * corridor.u[1]).abs() < 0.90 {
                continue;
            }
            let mid = [0.5 * (a[0] + c[0]), 0.5 * (a[1] + c[1])];
            let (along, perp) = corridor.uv(mid);
            if along < 15.0 || along > corridor.len - 20.0 || perp.abs() < 12.5 || perp.abs() > 26.5 {
                continue;
            }
            // Outward normal must face TOWARD Market Street centerline
            let toward_mkt = -(ox * corridor.n_se[0] + oz * corridor.n_se[1]) * perp.signum();
            if toward_mkt < 0.85 {
                continue;
            }

            // Divide long frontage into realistic 4.8–6.8 m commercial shop bays.
            let seed_e = hash_str(&id_str) ^ (i as u64 * 131);
            let bay_pitch = 5.2 + 1.4 * hash_f64(seed_e ^ 7);
            let n_bays = ((el - 1.2) / bay_pitch).floor().max(1.0) as usize;
            let actual_pitch = (el - 1.2) / n_bays as f64;
            let plinth_col = stone_plinths[(hash_u32(seed_e ^ 13) as usize) % stone_plinths.len()];
            let tile_col = tile_risers[(hash_u32(seed_e ^ 29) as usize) % tile_risers.len()];
            let awning_col = awning_fabrics[(hash_u32(seed_e ^ 43) as usize) % awning_fabrics.len()];
            let use_steel_canopy = hash_f64(seed_e ^ 59) < 0.45;
            let has_banners = el >= 18.0 && h >= 14.0 && hash_f64(seed_e ^ 73) < 0.55;

            for bi in 0..n_bays {
                let s0 = 0.6 + bi as f64 * actual_pitch;
                let s1 = s0 + actual_pitch;
                let sm = 0.5 * (s0 + s1);
                let bw = actual_pitch;
                let bx = a[0] + ux * sm;
                let bz = a[1] + uz * sm;
                // Probe 0.65 m in front of wall: must be open sidewalk (not carriageway, building, or subway stairs)
                let probe = [bx + ox * 0.65, bz + oz * 0.65];
                if !(q.is_sidewalk)(probe[0], probe[1])
                    || (q.is_carriageway)(probe[0], probe[1])
                    || (q.is_building)(probe[0], probe[1])
                    || near_any(subway_entrances, probe, 7.5)
                {
                    continue;
                }

                // Sample sidewalk elevation at left, center, and right of the bay; anchor to minimum so zero gaps!
                let p_l = [a[0] + ux * s0 + ox * 0.25, a[1] + uz * s0 + oz * 0.25];
                let p_r = [a[0] + ux * s1 + ox * 0.25, a[1] + uz * s1 + oz * 0.25];
                let y_min = (q.surface_at)(p_l[0], p_l[1]).min((q.surface_at)(p_r[0], p_r[1])).min((q.surface_at)(probe[0], probe[1]));
                let y_max = (q.surface_at)(p_l[0], p_l[1]).max((q.surface_at)(p_r[0], p_r[1]));
                let sink = (y_max - y_min) + 0.10;

                // Build frame where local +X runs along facade and local +Z projects OUTWARD onto Market St sidewalk!
                // Check cross(+X, +Y) = (-uz, 0, ux). Ensure local +Z aligns with outward normal `(ox, oz)`.
                let (fx_dir, out_sgn) = if (-uz) * ox + ux * oz >= 0.0 {
                    ([ux, uz], 1.0_f64)
                } else {
                    ([-ux, -uz], 1.0_f64)
                };
                let sf = LocalFrame::from_dir([bx, y_min, bz], fx_dir);
                let _ = out_sgn;
                let hw = 0.5 * bw;
                let bay_seed = seed_e ^ (bi as u64 * 89 + 5);

                // 1. Grounded stone pilasters framing each shop bay (embedded -sink into brick sidewalk, tucked -0.06 m into wall).
                let pil_w = 0.22;
                let bay_h = 3.85_f64.min(h - 0.5).max(3.10);
                for &px in &[-hw + 0.5 * pil_w, hw - 0.5 * pil_w] {
                    sf.add_box(&mut b.storefront_stone, px - 0.5 * pil_w, px + 0.5 * pil_w, -sink, bay_h, -0.06, 0.16, plinth_col, ALL);
                }

                // 2. Glazed-tile / polished stone stall riser bulkhead (split around recessed shop doorway).
                let door_w = 1.28_f64.min(bw * 0.34);
                let door_cx = if bi % 2 == 0 { -hw + 0.36 + 0.5 * door_w } else { 0.0 };
                let door_x0 = door_cx - 0.5 * door_w;
                let door_x1 = door_cx + 0.5 * door_w;
                let riser_h = 0.56;
                // Left stall riser segment
                if door_x0 - (-hw + pil_w) > 0.45 {
                    sf.add_box(&mut b.storefront_tile, -hw + pil_w, door_x0, -sink, riser_h, -0.05, 0.13, tile_col, ALL);
                    // Window sill lip
                    sf.add_box(&mut b.storefront_stone, -hw + pil_w, door_x0, riser_h, riser_h + 0.05, -0.05, 0.17, plinth_col, ALL);
                }
                // Right stall riser segment
                if (hw - pil_w) - door_x1 > 0.45 {
                    sf.add_box(&mut b.storefront_tile, door_x1, hw - pil_w, -sink, riser_h, -0.05, 0.13, tile_col, ALL);
                    sf.add_box(&mut b.storefront_stone, door_x1, hw - pil_w, riser_h, riser_h + 0.05, -0.05, 0.17, plinth_col, ALL);
                }

                // 3. Deeply recessed shadowed commercial doorway vestibule + full-height dark-backed
                //    display glazing + dark-bronze mullions + weathered commercial fascia signboard.
                let bay_recess_c = recess_tones[(hash_u32(bay_seed ^ 37) as usize) % recess_tones.len()];
                let fascia_col = fascia_colors[(hash_u32(bay_seed ^ 61) as usize) % fascia_colors.len()];
                let fascia_y0 = (bay_h - 0.58).max(2.68);
                let fascia_y1 = bay_h - 0.22;

                // Deep dark shadowed entry vestibule backing, recessed ceiling soffit, and deep jamb cheeks
                sf.add_box(&mut b.storefront_metal, door_x0, door_x1, -sink, 2.38, -0.05, 0.025, recess_dark, ALL);
                sf.add_box(&mut b.storefront_metal, door_x0, door_x1, 2.32, 2.40, -0.04, 0.23, dark_bronze, ALL);
                sf.add_box(&mut b.storefront_metal, door_x0 - 0.06, door_x0 + 0.045, -sink, bay_h - 0.22, -0.05, 0.24, dark_bronze, ALL);
                sf.add_box(&mut b.storefront_metal, door_x1 - 0.045, door_x1 + 0.06, -sink, bay_h - 0.22, -0.05, 0.24, dark_bronze, ALL);
                // Recessed shop door lower kickplate, reflective door glass, & brass vertical pull handle
                sf.add_box(&mut b.storefront_metal, door_x0 + 0.05, door_x1 - 0.05, 0.0, 0.28, 0.02, 0.075, dark_bronze, ALL);
                sf.add_box(&mut b.storefront_glass, door_x0 + 0.08, door_x1 - 0.08, 0.30, 2.28, 0.045, 0.065, glass_tint, ALL);
                sf.add_box(&mut b.kiosk_green, door_cx + 0.34, door_cx + 0.39, 0.92, 1.38, 0.065, 0.125, srgb_hex(0xc29e52), ALL);

                // Dark shadowed interior display cavity & full-height reflective plate glass on BOTH display wings
                for &(wx0, wx1) in &[(-hw + pil_w, door_x0 - 0.04), (door_x1 + 0.04, hw - pil_w)] {
                    if wx1 - wx0 > 0.38 {
                        // Recessed dark low-contrast shop interior backing (prevents pale kit-wall bleed-through)
                        sf.add_box(&mut b.storefront_metal, wx0, wx1, riser_h + 0.03, 2.38, -0.05, 0.022, bay_recess_c, ALL);
                        // Subtle recessed interior display ledge / warm back-panel depth hint on ~45% of bays
                        if hash_f64(bay_seed ^ 71) < 0.45 {
                            sf.add_box(&mut b.storefront_stone, wx0 + 0.14, wx1 - 0.14, riser_h + 0.12, riser_h + 0.62, 0.022, 0.042, srgb_hex(0x24201c), ALL);
                            sf.add_box(&mut b.shelter_vitrine, wx0 + 0.18, wx1 - 0.18, 2.16, 2.28, 0.022, 0.036, srgb_hex(0x5a4c38), ALL);
                        }
                        // Full-height reflective storefront plate glass (`glass-pane`, proud of dark recess)
                        sf.add_box(&mut b.storefront_glass, wx0 + 0.015, wx1 - 0.015, riser_h + 0.05, 2.38, 0.068, 0.088, glass_tint, ALL);
                    }
                }

                // Horizontal transom bar across full bay at y = 2.40 m + upper stone cornice fascia molding
                sf.add_box(&mut b.storefront_metal, -hw + pil_w, hw - pil_w, 2.37, 2.47, -0.04, 0.21, dark_bronze, ALL);
                sf.add_box(&mut b.storefront_stone, -hw - 0.02, hw + 0.02, bay_h - 0.22, bay_h + 0.02, -0.06, 0.25, plinth_col, ALL);

                // Weathered commercial fascia signboard above transom (matte framed panel + graphic relief bars)
                if fascia_y1 - fascia_y0 >= 0.30 {
                    let fx0 = -hw + pil_w + 0.04;
                    let fx1 = hw - pil_w - 0.04;
                    if fx1 - fx0 > 1.2 {
                        sf.add_box(&mut b.storefront_metal, fx0, fx1, fascia_y0, fascia_y1, -0.02, 0.17, fascia_col, ALL);
                        // Slim dark-bronze trim border frame around fascia signboard
                        sf.add_box(&mut b.storefront_metal, fx0 - 0.02, fx1 + 0.02, fascia_y1 - 0.03, fascia_y1 + 0.02, 0.04, 0.20, dark_bronze, ALL);
                        sf.add_box(&mut b.storefront_metal, fx0 - 0.02, fx1 + 0.02, fascia_y0 - 0.02, fascia_y0 + 0.03, 0.04, 0.20, dark_bronze, ALL);
                        // Weathered cream/gold commercial lettering-band relief bars (zero brand names)
                        let sign_mid_y = 0.5 * (fascia_y0 + fascia_y1);
                        let lx0 = fx0 + (fx1 - fx0) * 0.14;
                        let lx1 = fx1 - (fx1 - fx0) * 0.14;
                        sf.add_box(&mut b.shelter_vitrine, lx0, lx1, sign_mid_y - 0.045, sign_mid_y + 0.055, 0.165, 0.188, banner_accent, ALL);
                    }
                }

                // Vertical window mullions across display glazing + dark-backed transom glass strip
                let n_mull = ((bw - 2.0 * pil_w) / 1.35).round().max(2.0) as usize;
                for mi in 1..n_mull {
                    let mx = (-hw + pil_w) + (bw - 2.0 * pil_w) * (mi as f64 / n_mull as f64);
                    if (mx - door_cx).abs() > 0.5 * door_w + 0.10 {
                        sf.add_box(&mut b.storefront_metal, mx - 0.032, mx + 0.032, riser_h + 0.04, fascia_y0, 0.01, 0.16, dark_bronze, ALL);
                    }
                }
                // Crisp reflective transom glass strip above transom bar (over dark interior shadow)
                if fascia_y0 - 2.48 >= 0.16 {
                    sf.add_box(&mut b.storefront_metal, -hw + pil_w, hw - pil_w, 2.47, fascia_y0, -0.04, 0.025, recess_dark, ALL);
                    sf.add_box(&mut b.storefront_glass, -hw + pil_w + 0.02, hw - pil_w - 0.02, 2.48, fascia_y0 - 0.01, 0.068, 0.088, glass_tint, ALL);
                }

                // 4. Cantilevered Dark-Steel Canopy (660 Market style) OR Sloped Woven-Fabric Commercial Awning (`08_No_Cars`).
                let aw_x0 = -hw + pil_w + 0.06;
                let aw_x1 = hw - pil_w - 0.06;
                if use_steel_canopy {
                    // Flat sleek dark-steel architectural canopy with twin diagonal tie rods (`05_Walking_in_the_Streets`)
                    let cy = clear_head_m + 0.12;
                    sf.add_box(&mut b.storefront_metal, aw_x0, aw_x1, cy, cy + 0.11, -0.04, max_proj, dark_bronze, ALL);
                    for &rx in &[aw_x0 + 0.45, aw_x1 - 0.45] {
                        sf.add_beam(&mut b.storefront_metal, [rx, cy + 0.10, max_proj - 0.12], [rx, cy + 0.85, 0.02], 0.028, 0.028, dark_bronze);
                    }
                } else if hash_f64(bay_seed ^ 101) < 0.72 {
                    // Sloped woven-canvas awning with vertical front valance (`awning-canvas` 4K CC0 fabric)
                    let top_y = (bay_h - 0.30).max(clear_head_m + 0.58);
                    let front_y = clear_head_m + 0.14;
                    let aw_b = [
                        sf.pt(aw_x0, top_y - 0.04, 0.02),
                        sf.pt(aw_x1, top_y - 0.04, 0.02),
                        sf.pt(aw_x1, front_y - 0.04, max_proj),
                        sf.pt(aw_x0, front_y - 0.04, max_proj),
                    ];
                    let aw_t = [
                        sf.pt(aw_x0, top_y, 0.02),
                        sf.pt(aw_x1, top_y, 0.02),
                        sf.pt(aw_x1, front_y, max_proj),
                        sf.pt(aw_x0, front_y, max_proj),
                    ];
                    b.storefront_awning.hexahedron(aw_b, aw_t, awning_col, ALL);
                    // Front vertical valance skirt
                    sf.add_box(&mut b.storefront_awning, aw_x0, aw_x1, front_y - 0.24, front_y, max_proj - 0.02, max_proj + 0.01, awning_col, ALL);
                    // Side triangular gusset frames & metal support arms
                    for &sx in &[aw_x0 + 0.04, aw_x1 - 0.04] {
                        sf.add_beam(&mut b.storefront_metal, [sx, front_y - 0.02, 0.02], [sx, front_y - 0.02, max_proj - 0.04], 0.028, 0.028, dark_bronze);
                    }
                }

                // 5. Projecting Commercial Blade Sign OR Vertical Black Architectural Building Banner (`05_Walking_in_the_Streets`).
                if has_banners && bi % 2 == 0 && h >= 12.0 {
                    // Vertical black architectural banner on angled iron flagstaffs above canopy
                    let ban_x = -hw + 0.22;
                    let ban_y0 = bay_h + 0.55;
                    let ban_y1 = ban_y0 + 1.95;
                    sf.add_beam(&mut b.storefront_metal, [ban_x, ban_y1 - 0.05, -0.02], [ban_x, ban_y1 + 0.14, 1.05], 0.032, 0.032, dark_bronze);
                    sf.add_beam(&mut b.storefront_metal, [ban_x, ban_y0, -0.02], [ban_x, ban_y0 + 0.10, 1.02], 0.028, 0.028, dark_bronze);
                    sf.add_box(&mut b.storefront_awning, ban_x - 0.014, ban_x + 0.014, ban_y0 + 0.06, ban_y1 + 0.06, 0.18, 0.96, banner_black, ALL);
                    // Crisp horizontal cream/gold graphic band on banner
                    sf.add_box(&mut b.shelter_vitrine, ban_x - 0.018, ban_x + 0.018, ban_y0 + 0.72, ban_y0 + 1.04, 0.26, 0.88, banner_accent, ALL);
                } else if bi == 0 && hash_f64(bay_seed ^ 151) < 0.62 {
                    // Projecting weathered vertical blade sign on scrolled iron brackets
                    let bl_x = hw - 0.18;
                    let bl_y0 = clear_head_m + 0.45;
                    let bl_y1 = bl_y0 + 1.35;
                    let bcol = blade_colors[(hash_u32(bay_seed ^ 163) as usize) % blade_colors.len()];
                    sf.add_beam(&mut b.storefront_metal, [bl_x, bl_y1 - 0.10, -0.02], [bl_x, bl_y1 - 0.10, 0.88], 0.032, 0.032, dark_bronze);
                    sf.add_beam(&mut b.storefront_metal, [bl_x, bl_y0 + 0.10, -0.02], [bl_x, bl_y0 + 0.10, 0.88], 0.032, 0.032, dark_bronze);
                    sf.add_box(&mut b.storefront_metal, bl_x - 0.045, bl_x + 0.045, bl_y0, bl_y1, 0.22, 0.84, bcol, ALL);
                    sf.add_box(&mut b.shelter_vitrine, bl_x - 0.052, bl_x + 0.052, bl_y0 + 0.12, bl_y1 - 0.12, 0.28, 0.78, srgb_hex(0xe2d6be), ALL);
                }

                // 6. Flanking Grounded Terracotta Storefront Planter Urns (strictly architectural vessels;
                //    zero hand-coded primitive foliage cylinders/cones per Asset-First rule).
                if hash_f64(bay_seed ^ 211) < 0.35 {
                    let pot_x = hw - 0.42;
                    let pot_z = 0.38;
                    let wp = sf.pt(pot_x, 0.0, pot_z);
                    if (q.is_sidewalk)(wp[0], wp[2]) && !(q.is_carriageway)(wp[0], wp[2]) && !(q.is_building)(wp[0], wp[2]) {
                        let py = (q.surface_at)(wp[0], wp[2]) - sf.oy;
                        sf.add_cyl(&mut b.storefront_tile, pot_x, pot_z, py - 0.04, py + 0.54, 0.20, 0.27, 12, terracotta_pot, true);
                        sf.add_cyl(&mut b.storefront_tile, pot_x, pot_z, py + 0.48, py + 0.56, 0.28, 0.29, 12, terracotta_pot, true);
                        // Dark damp potting-soil bed inside the rim
                        sf.add_cyl(&mut b.storefront_stone, pot_x, pot_z, py + 0.46, py + 0.51, 0.23, 0.23, 10, srgb_hex(0x28211b), true);
                    }
                }

                rep.storefront_bays += 1;
            }
        }
    }
}

/// (`--market-corridor-look`) Build terrain-conformed 1.25 m Market-aligned honed silver-grey
/// Embarcadero Center granite forecourt plazas with a flush 1.25 m sage-slate border runner on
/// bare Financial District setback terrain (Embarcadero to 2nd St, strictly outside surveyed
/// Embarcadero / Harry Bridges Plazas, brick sidewalks, roadways, ramps, stairwells, and buildings).
/// Keeps `CITY_GENERAL` (`cc0_ground`) 100% untouched for 0.00 ms city-wide GPU overhead.
fn build_fidi_honed_granite_forecourts(
    corridor: &CorridorFrame,
    q: &StreetQuery<'_>,
    b: &mut Batches,
) {
    let pitch = 1.25_f64;
    let inset = 0.007_f64; // 14 mm mortar joint between adjacent 1.25 m slabs
    let scale = eo_data::groundscale::scale();
    let excl_x1 = 2071.0 * scale;
    let excl_z1 = -1757.5 * scale;
    let excl_x2 = 2160.0 * scale;
    let excl_z2 = -1810.0 * scale;
    let in_surveyed_plaza = |x: f64, z: f64| (x >= excl_x1 && z <= excl_z1) || (x >= excl_x2 && z <= excl_z2);
    let ground_y = |x: f64, z: f64| -> f64 {
        let s = (q.surface_at)(x, z);
        match q.open_ground_at {
            Some(og) => og(x, z).max(s),
            None => s,
        }
    };
    let to_world = |u: f64, v: f64| -> [f64; 2] {
        [
            corridor.start[0] + corridor.u[0] * u + corridor.n_se[0] * v,
            corridor.start[1] + corridor.u[1] * u + corridor.n_se[1] * v,
        ]
    };

    let iu_min = (-15.0 / pitch).floor() as i32;
    let iu_max = (680.0 / pitch).ceil() as i32;
    let iv_max = (68.0 / pitch).ceil() as i32;
    let iv_min_abs = (7.0 / pitch).floor() as i32;

    // Calibrated physical honed Embarcadero silver-grey granite & flush sage-slate border runner
    // (mean-one multiplied by 4K `Concrete042A` in `MODE_PAINTED`, matching real vlog shade med ~105).
    let granite_base: Rgb = [0.300, 0.306, 0.322];
    let runner_base: Rgb = [0.235, 0.268, 0.262];
    let mortar_granite: Rgb = [0.215, 0.220, 0.232];
    let mortar_runner: Rgb = [0.175, 0.200, 0.196];

    for iu in iu_min..iu_max {
        let u0 = iu as f64 * pitch;
        let u1 = u0 + pitch;
        let uc = 0.5 * (u0 + u1);
        for iv in -iv_max..iv_max {
            if iv.abs() < iv_min_abs {
                continue;
            }
            let v0 = iv as f64 * pitch;
            let v1 = v0 + pitch;
            let vc = 0.5 * (v0 + v1);
            let c = to_world(uc, vc);
            if in_surveyed_plaza(c[0], c[1])
                || (q.is_carriageway)(c[0], c[1])
                || (q.is_sidewalk)(c[0], c[1])
                || (q.is_ramp)(c[0], c[1])
                || (q.is_building)(c[0], c[1])
            {
                continue;
            }
            // Keep slabs clear of roadways and ADA ramps on all four corners.
            let corners_m = [
                to_world(u0, v0),
                to_world(u1, v0),
                to_world(u1, v1),
                to_world(u0, v1),
            ];
            if corners_m.iter().any(|p| (q.is_carriageway)(p[0], p[1]) || (q.is_ramp)(p[0], p[1])) {
                continue;
            }
            let yc = ground_y(c[0], c[1]);
            // Skip steep hillside / cut-bank terrain outside flat downtown plaza decks.
            if yc > 9.0 {
                continue;
            }
            let sample_y = |p: [f64; 2]| -> f64 {
                if (q.is_sidewalk)(p[0], p[1]) || (q.is_building)(p[0], p[1]) {
                    yc
                } else {
                    let y = ground_y(p[0], p[1]);
                    yc + (y - yc).clamp(-0.22, 0.22)
                }
            };
            let is_runner = vc.abs() < 16.4;
            let mortar_col = if is_runner { mortar_runner } else { mortar_granite };
            let qm = [
                [corners_m[0][0], sample_y(corners_m[0]) + 0.036, corners_m[0][1]],
                [corners_m[1][0], sample_y(corners_m[1]) + 0.036, corners_m[1][1]],
                [corners_m[2][0], sample_y(corners_m[2]) + 0.036, corners_m[2][1]],
                [corners_m[3][0], sample_y(corners_m[3]) + 0.036, corners_m[3][1]],
            ];
            push_up_quad_world(&mut b.forecourt_mortar, qm, mortar_col);

            let corners_s = [
                to_world(u0 + inset, v0 + inset),
                to_world(u1 - inset, v0 + inset),
                to_world(u1 - inset, v1 - inset),
                to_world(u0 + inset, v1 - inset),
            ];
            let rnd = hash_f64(((iu as i64 as u64).wrapping_mul(73856093)) ^ ((iv as i64 as u64).wrapping_mul(19349663)));
            let tone = 1.0 + (rnd - 0.5) * 0.09;
            let base = if is_runner { runner_base } else { granite_base };
            let slab_col: Rgb = [
                (base[0] * tone * (1.0 + (rnd - 0.5) * 0.020)).clamp(0.0, 1.0),
                (base[1] * tone).clamp(0.0, 1.0),
                (base[2] * tone * (1.0 - (rnd - 0.5) * 0.022)).clamp(0.0, 1.0),
            ];
            let qs = [
                [corners_s[0][0], sample_y(corners_s[0]) + 0.043, corners_s[0][1]],
                [corners_s[1][0], sample_y(corners_s[1]) + 0.043, corners_s[1][1]],
                [corners_s[2][0], sample_y(corners_s[2]) + 0.043, corners_s[2][1]],
                [corners_s[3][0], sample_y(corners_s[3]) + 0.043, corners_s[3][1]],
            ];
            push_up_quad_world(&mut b.forecourt_granite, qs, slab_col);
        }
    }
}

// ---------------------------------------------------------------------------
// Public entry point
// ---------------------------------------------------------------------------

/// Build all Market Street photorealism geometry, walkable boarding-island decks,
/// and night practicals. Returns an empty `MarketStreetDetail` when
/// `--no-market-street-detail` is active.
pub fn build(repo_root: &Path, ca: &CaStandards, q: &StreetQuery<'_>) -> Result<MarketStreetDetail> {
    if !enabled() {
        return Ok(MarketStreetDetail::default());
    }
    let t0 = Instant::now();
    let std = MarketStandards::load(ca)?;
    let corridor = CorridorFrame::new();
    let subway_entrances = load_subway_entrances();
    let mut batches = Batches::new();
    let mut extra_structures = Vec::new();
    let mut report = Report::default();

    build_boarding_islands(&corridor, &std, q, &mut batches, &mut report);
    build_extended_rails_and_transit_lanes(repo_root, &corridor, &std, q, &mut batches, &mut extra_structures, &mut report);
    build_sidewalk_and_furniture(&corridor, &std, q, &subway_entrances, &mut batches, &mut report);
    build_storefront_details(repo_root, &corridor, &std, q, &subway_entrances, &mut batches, &mut report);
    if crate::features::market_corridor_look() {
        build_fidi_honed_granite_forecourts(&corridor, q, &mut batches);
    }

    let walk_faces = std::mem::take(&mut batches.walk_faces);
    let barrier_faces = std::mem::take(&mut batches.barrier_faces);
    let lights = std::mem::take(&mut batches.lights);
    let mut structures = batches.into_structures();
    structures.extend(extra_structures);

    report.triangles = structures.iter().map(|s| s.mesh.triangles()).sum();
    report.lights = lights.len();
    report.ms = t0.elapsed().as_secs_f64() * 1e3;

    Ok(MarketStreetDetail {
        structures,
        lights,
        walk_faces,
        barrier_faces,
        report,
    })
}

// ---------------------------------------------------------------------------
// Build-once startup disk cache (`--no-market-street-detail-cache`)
// ---------------------------------------------------------------------------

fn cache_key(cache_tag: &str) -> String {
    let mut h = Sha256::new();
    h.update(CACHE_MAGIC);
    h.update(CACHE_FORMAT.to_le_bytes());
    h.update(SOURCE_SELF);
    h.update(eo_data::groundscale::scale().to_bits().to_le_bytes());
    h.update([u8::from(crate::features::transit_stops())]);
    h.update(cache_tag.as_bytes());
    h.finalize()[..12].iter().map(|b| format!("{b:02x}")).collect()
}

fn cache_path(cache_dir: &Path, key: &str) -> PathBuf {
    cache_dir.join(CACHE_DIR).join(format!("{key}.eoms"))
}

fn write_str(buf: &mut Vec<u8>, s: &str) {
    buf.extend_from_slice(&(s.len() as u32).to_le_bytes());
    buf.extend_from_slice(s.as_bytes());
}

fn write_opt_str(buf: &mut Vec<u8>, s: Option<&str>) {
    match s {
        Some(v) => {
            buf.push(1);
            write_str(buf, v);
        }
        None => buf.push(0),
    }
}

fn write_f32_slice(buf: &mut Vec<u8>, v: &[f32]) {
    buf.extend_from_slice(&(v.len() as u32).to_le_bytes());
    for &x in v {
        buf.extend_from_slice(&x.to_le_bytes());
    }
}

fn write_u32_slice(buf: &mut Vec<u8>, v: &[u32]) {
    buf.extend_from_slice(&(v.len() as u32).to_le_bytes());
    for &x in v {
        buf.extend_from_slice(&x.to_le_bytes());
    }
}

struct Reader<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        ensure!(self.pos + n <= self.bytes.len(), "truncated market street cache");
        let s = &self.bytes[self.pos..self.pos + n];
        self.pos += n;
        Ok(s)
    }
    fn u8(&mut self) -> Result<u8> { Ok(self.take(1)?[0]) }
    fn u32(&mut self) -> Result<u32> { Ok(u32::from_le_bytes(self.take(4)?.try_into()?)) }
    fn u64(&mut self) -> Result<u64> { Ok(u64::from_le_bytes(self.take(8)?.try_into()?)) }
    fn f32(&mut self) -> Result<f32> { Ok(f32::from_le_bytes(self.take(4)?.try_into()?)) }
    fn f64(&mut self) -> Result<f64> { Ok(f64::from_le_bytes(self.take(8)?.try_into()?)) }
    fn string(&mut self) -> Result<String> {
        let len = self.u32()? as usize;
        Ok(String::from_utf8(self.take(len)?.to_vec())?)
    }
    fn opt_string(&mut self) -> Result<Option<String>> {
        Ok(if self.u8()? != 0 { Some(self.string()?) } else { None })
    }
    fn f32_vec(&mut self) -> Result<Vec<f32>> {
        let len = self.u32()? as usize;
        let raw = self.take(len * 4)?;
        let mut out = Vec::with_capacity(len);
        for c in raw.chunks_exact(4) {
            out.push(f32::from_le_bytes(c.try_into()?));
        }
        Ok(out)
    }
    fn u32_vec(&mut self) -> Result<Vec<u32>> {
        let len = self.u32()? as usize;
        let raw = self.take(len * 4)?;
        let mut out = Vec::with_capacity(len);
        for c in raw.chunks_exact(4) {
            out.push(u32::from_le_bytes(c.try_into()?));
        }
        Ok(out)
    }
}

fn encode_detail(d: &MarketStreetDetail) -> Vec<u8> {
    let mut buf = Vec::with_capacity(4 * 1024 * 1024);
    buf.extend_from_slice(CACHE_MAGIC);
    buf.extend_from_slice(&CACHE_FORMAT.to_le_bytes());

    let r = &d.report;
    for &u in &[
        r.islands, r.shelters, r.mini_highs, r.totems, r.guardrails, r.transit_lane_panels,
        r.granite_curb_blocks, r.utility_patches, r.vault_hatches, r.kiosks, r.bigbelly_stations,
        r.newsrack_banks, r.hydrants, r.flower_baskets, r.storefront_bays, r.triangles, r.lights,
    ] {
        buf.extend_from_slice(&(u as u64).to_le_bytes());
    }
    buf.extend_from_slice(&r.extra_rail_metres.to_le_bytes());

    buf.extend_from_slice(&(d.structures.len() as u32).to_le_bytes());
    for s in &d.structures {
        write_str(&mut buf, &s.name);
        buf.push(u8::from(s.cast));
        buf.push(u8::from(s.footway));
        write_opt_str(&mut buf, s.kit.as_deref());
        buf.extend_from_slice(&s.material.roughness.to_le_bytes());
        buf.extend_from_slice(&s.material.metalness.to_le_bytes());
        write_str(&mut buf, &s.material.env_class);
        write_opt_str(&mut buf, s.material.surface.as_deref());
        write_opt_str(&mut buf, s.material.draw.as_deref());
        buf.push(u8::from(s.material.wire));
        let opts_json = s.material.surface_options.as_ref().map(|v| v.to_string());
        write_opt_str(&mut buf, opts_json.as_deref());

        write_str(&mut buf, &s.mesh.name);
        write_f32_slice(&mut buf, &s.mesh.positions);
        write_f32_slice(&mut buf, &s.mesh.normals);
        write_f32_slice(&mut buf, &s.mesh.colors);
        write_u32_slice(&mut buf, &s.mesh.indices);
        write_u32_slice(&mut buf, &s.mesh.marking_quads);
        write_u32_slice(&mut buf, &s.mesh.pavement_quads);
        write_u32_slice(&mut buf, &s.mesh.lens_quads);
        buf.extend_from_slice(&s.mesh.min_y.to_le_bytes());
        buf.extend_from_slice(&s.mesh.max_y.to_le_bytes());
    }

    buf.extend_from_slice(&(d.lights.len() as u32).to_le_bytes());
    for l in &d.lights {
        buf.push(u8::from(l.meshed_lens));
        buf.push(u8::from(l.covered_road));
        for &v in &l.pos { buf.extend_from_slice(&v.to_le_bytes()); }
        for &v in &l.base { buf.extend_from_slice(&v.to_le_bytes()); }
        for &v in &l.colour_linear { buf.extend_from_slice(&v.to_le_bytes()); }
        for &v in &[l.intensity, l.range_m, l.decay, l.angle, l.penumbra, l.source_lift_m] {
            buf.extend_from_slice(&v.to_le_bytes());
        }
    }

    for faces in [&d.walk_faces, &d.barrier_faces] {
        buf.extend_from_slice(&(faces.len() as u32).to_le_bytes());
        for tri in faces {
            for p in tri {
                for &v in p { buf.extend_from_slice(&v.to_le_bytes()); }
            }
        }
    }

    let digest = Sha256::digest(&buf);
    buf.extend_from_slice(&digest);
    buf
}

fn decode_detail(bytes: &[u8]) -> Result<MarketStreetDetail> {
    ensure!(bytes.len() > 44, "market street cache too small");
    let (body, tail) = bytes.split_at(bytes.len() - 32);
    ensure!(Sha256::digest(body).as_slice() == tail, "market street cache digest mismatch");
    let mut rd = Reader { bytes: body, pos: 0 };
    ensure!(rd.take(8)? == CACHE_MAGIC, "market street cache magic mismatch");
    ensure!(rd.u32()? == CACHE_FORMAT, "market street cache format mismatch");

    let mut report = Report {
        islands: rd.u64()? as usize,
        shelters: rd.u64()? as usize,
        mini_highs: rd.u64()? as usize,
        totems: rd.u64()? as usize,
        guardrails: rd.u64()? as usize,
        transit_lane_panels: rd.u64()? as usize,
        granite_curb_blocks: rd.u64()? as usize,
        utility_patches: rd.u64()? as usize,
        vault_hatches: rd.u64()? as usize,
        kiosks: rd.u64()? as usize,
        bigbelly_stations: rd.u64()? as usize,
        newsrack_banks: rd.u64()? as usize,
        hydrants: rd.u64()? as usize,
        flower_baskets: rd.u64()? as usize,
        storefront_bays: rd.u64()? as usize,
        triangles: rd.u64()? as usize,
        lights: rd.u64()? as usize,
        extra_rail_metres: rd.f64()?,
        cache_hit: true,
        ms: 0.0,
    };

    let n_struct = rd.u32()? as usize;
    let mut structures = Vec::with_capacity(n_struct);
    for _ in 0..n_struct {
        let name = rd.string()?;
        let cast = rd.u8()? != 0;
        let footway = rd.u8()? != 0;
        let kit = rd.opt_string()?;
        let roughness = rd.f64()?;
        let metalness = rd.f64()?;
        let env_class = rd.string()?;
        let surface = rd.opt_string()?;
        let draw = rd.opt_string()?;
        let wire = rd.u8()? != 0;
        let surface_options = match rd.opt_string()? {
            Some(s) => Some(serde_json::from_str(&s)?),
            None => None,
        };
        let mesh = Frozen {
            name: rd.string()?,
            positions: rd.f32_vec()?,
            normals: rd.f32_vec()?,
            colors: rd.f32_vec()?,
            indices: rd.u32_vec()?,
            marking_quads: rd.u32_vec()?,
            pavement_quads: rd.u32_vec()?,
            lens_quads: rd.u32_vec()?,
            axes: None,
            dirs: None,
            radii: None,
            min_y: rd.f64()?,
            max_y: rd.f64()?,
            sky: None,
            tags: None,
        };
        structures.push(Structure {
            name,
            cast,
            footway,
            kit,
            material: Material { roughness, metalness, env_class, surface, draw, wire, surface_options },
            mesh,
        });
    }

    let n_lights = rd.u32()? as usize;
    let mut lights = Vec::with_capacity(n_lights);
    for _ in 0..n_lights {
        lights.push(LandmarkLight {
            meshed_lens: rd.u8()? != 0,
            covered_road: rd.u8()? != 0,
            pos: [rd.f64()?, rd.f64()?, rd.f64()?],
            base: [rd.f64()?, rd.f64()?, rd.f64()?],
            colour_linear: [rd.f32()?, rd.f32()?, rd.f32()?],
            intensity: rd.f32()?,
            range_m: rd.f32()?,
            decay: rd.f32()?,
            angle: rd.f32()?,
            penumbra: rd.f32()?,
            source_lift_m: rd.f32()?,
        });
    }

    let read_faces = |rd: &mut Reader<'_>| -> Result<Vec<[[f32; 3]; 3]>> {
        let n = rd.u32()? as usize;
        let mut out = Vec::with_capacity(n);
        for _ in 0..n {
            out.push([
                [rd.f32()?, rd.f32()?, rd.f32()?],
                [rd.f32()?, rd.f32()?, rd.f32()?],
                [rd.f32()?, rd.f32()?, rd.f32()?],
            ]);
        }
        Ok(out)
    };
    let walk_faces = read_faces(&mut rd)?;
    let barrier_faces = read_faces(&mut rd)?;
    ensure!(rd.pos == body.len(), "trailing bytes in market street cache");
    report.triangles = structures.iter().map(|s| s.mesh.triangles()).sum();
    report.lights = lights.len();

    Ok(MarketStreetDetail { structures, lights, walk_faces, barrier_faces, report })
}

fn write_cache_atomic(path: &Path, bytes: &[u8]) -> Result<()> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).with_context(|| format!("create {}", parent.display()))?;
    }
    let tmp = path.with_extension(format!("eoms.tmp.{}", std::process::id()));
    std::fs::write(&tmp, bytes).with_context(|| format!("write {}", tmp.display()))?;
    std::fs::rename(&tmp, path).with_context(|| format!("rename to {}", path.display()))?;
    Ok(())
}

/// Build or load Market Street corridor detail from the build-once startup disk cache.
/// On a cache hit, `build_query` is never invoked (avoiding all street-tile and tree reads).
/// `--no-market-street-detail-cache` bypasses reads and refreshes the cache entry.
pub fn build_cached<'a>(
    repo_root: &Path,
    ca: &CaStandards,
    cache_dir: Option<&Path>,
    cache_tag: &str,
    build_query: impl FnOnce() -> StreetQuery<'a>,
) -> Result<MarketStreetDetail> {
    if !enabled() {
        return Ok(MarketStreetDetail::default());
    }
    let t0 = Instant::now();
    let key = cache_key(cache_tag);
    let path = cache_dir.map(|d| cache_path(d, &key));
    if cache_enabled()
        && let Some(p) = path.as_deref()
        && let Ok(bytes) = std::fs::read(p)
        && let Ok(mut cached) = decode_detail(&bytes)
    {
        cached.report.ms = t0.elapsed().as_secs_f64() * 1e3;
        return Ok(cached);
    }
    let q = build_query();
    let mut built = build(repo_root, ca, &q)?;
    built.report.cache_hit = false;
    built.report.ms = t0.elapsed().as_secs_f64() * 1e3;
    if let Some(p) = path.as_deref() {
        let encoded = encode_detail(&built);
        let _ = write_cache_atomic(p, &encoded);
    }
    Ok(built)
}

#[cfg(test)]
mod tests {
    use super::*;

    static TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    #[test]
    fn standards_load_from_california_table_without_magic_numbers() {
        let ca = CaStandards::bundled().expect("bundled CaStandards");
        let s = MarketStandards::load(&ca).expect("MarketStandards");
        assert!((s.curb_height - 0.152).abs() < 1e-6);
        assert!((s.tactile_depth_m - 0.914).abs() < 1e-6);
        assert!((s.throughway_min_m - 1.829).abs() < 1e-6);
        assert!((s.guardrail_height_m - 0.914).abs() < 1e-6);
        assert!((s.lane_width_m - 3.048).abs() < 1e-6);
        assert!(s.ramp_max_slope > 0.05 && s.ramp_max_slope <= 0.085);
    }

    #[test]
    fn kill_switch_disables_all_market_street_geometry() {
        let _g = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let ca = CaStandards::bundled().expect("bundled CaStandards");
        let paths = eo_data::DataPaths::discover().expect("repo root");
        set_enabled(false);
        let q = StreetQuery {
            surface_at: &|_, _| 5.0,
            open_ground_at: None,
            is_sidewalk: &|_, _| true,
            is_carriageway: &|_, _| false,
            is_building: &|_, _| false,
            is_ramp: &|_, _| false,
            marking_lift: 0.015,
            rail_lift: 0.025,
            curb_top_width: 0.152,
            runs: vec![],
            tree_sites: vec![],
            buildings: vec![],
            claimed_buildings: HashSet::new(),
        };
        let off = build(&paths.repo_root, &ca, &q).expect("build off");
        clear_override();
        assert!(off.structures.is_empty());
        assert!(off.lights.is_empty());
        assert!(off.walk_faces.is_empty());
        assert_eq!(off.report.triangles, 0);
    }

    #[test]
    fn market_street_detail_builds_islands_shelters_rails_furniture_and_storefronts() {
        let _g = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let ca = CaStandards::bundled().expect("bundled CaStandards");
        let paths = eo_data::DataPaths::discover().expect("repo root");
        let corridor = CorridorFrame::new();
        // Synthetic representative Market Street run (200 m stretch) + street trees.
        let p0 = corridor.start;
        let p1 = [p0[0] + corridor.u[0] * 300.0, p0[1] + corridor.u[1] * 300.0];
        let run = MarketRun {
            id: "test-market-1".into(),
            points: vec![p0, p1],
            half_width: 9.0,
            walks: [5.5, 5.5],
            s0: 10.0,
            s1: 290.0,
            ramp_spans: [vec![], vec![]],
        };
        let tree = [p0[0] + corridor.u[0] * 120.0 + corridor.n_se[0] * 11.5, p0[1] + corridor.u[1] * 120.0 + corridor.n_se[1] * 11.5];
        set_enabled(true);
        let q = StreetQuery {
            surface_at: &|_, _| 5.0,
            open_ground_at: None,
            is_sidewalk: &|x, z| corridor.uv([x, z]).1.abs() >= 8.5,
            is_carriageway: &|x, z| corridor.uv([x, z]).1.abs() < 8.5,
            is_building: &|_, _| false,
            is_ramp: &|_, _| false,
            marking_lift: 0.015,
            rail_lift: 0.025,
            curb_top_width: 0.152,
            runs: vec![run],
            tree_sites: vec![tree],
            buildings: vec![],
            claimed_buildings: HashSet::new(),
        };
        let built = build(&paths.repo_root, &ca, &q).expect("build market detail");
        clear_override();

        assert!(built.report.islands >= 15, "expected >= 15 Market St boarding islands, got {}", built.report.islands);
        assert!(built.report.shelters >= 10, "expected >= 10 Muni wave shelters, got {}", built.report.shelters);
        assert!(built.report.mini_highs >= 5, "expected >= 5 ADA mini-high platforms, got {}", built.report.mini_highs);
        assert!(built.report.extra_rail_metres > 3000.0, "expected extended F-Market rails past 1500m, got {:.1}", built.report.extra_rail_metres);
        assert!(built.report.granite_curb_blocks > 100, "expected granite curb blocks");
        assert!(built.report.kiosks >= 1, "expected JCDecaux Morris kiosks");
        assert!(built.report.bigbelly_stations >= 2, "expected Bigbelly solar compactor bins");
        assert!(built.report.newsrack_banks >= 1, "expected newsrack banks");
        assert!(built.report.flower_baskets >= 2, "expected grounded floral basket standards");
        assert!(built.report.storefront_bays >= 50, "expected Market St storefront bays, got {}", built.report.storefront_bays);
        assert!(!built.walk_faces.is_empty(), "boarding islands must emit walkable deck triangles");
        assert!(!built.lights.is_empty(), "shelters and kiosks must emit night practical lights");

        // Verify zero non-finite coordinates, zero kit double-multiplied albedos, and 100% 4K CC0 routing suffixes.
        for s in &built.structures {
            assert!(s.mesh.positions.iter().all(|v| v.is_finite()), "non-finite vertex in {}", s.name);
            assert!(s.mesh.normals.iter().all(|v| v.is_finite()), "non-finite normal in {}", s.name);
            assert!(s.kit.is_none(), "vertex-colored structure {} must keep kit=None to avoid cc0.wgsl double albedo darkening", s.name);
            let tagged = s.name.ends_with(":granite")
                || s.name.ends_with(":brick")
                || s.name.ends_with(":precast")
                || s.name.ends_with(":metal")
                || s.name.ends_with(":steel")
                || s.name.ends_with(":asphalt")
                || s.name.ends_with(":grass")
                || s.name.ends_with(":stucco")
                || s.name.ends_with(":wood")
                || s.name.ends_with(":stone")
                || s.name.ends_with(":glass")
                || s.name.starts_with("market-st:tram-");
            assert!(tagged, "structure {} missing 4K CC0 structure_class_for suffix", s.name);
        }
        // Verify grounded floral standard bases embed below the 5.0 m synthetic sidewalk datum.
        let frame_mesh = built.structures.iter().find(|s| s.name == "market-st:shelter-frame:steel").expect("shelter-frame");
        assert!(frame_mesh.mesh.min_y < 4.97, "grounded standards must embed into sidewalk, min_y={}", frame_mesh.mesh.min_y);
        // Verify Market St storefronts carry full-height display plate glass (below 1.5 m above sidewalk, not only >2.48 m transoms).
        let sf_glass = built.structures.iter().find(|s| s.name == "market-st:storefront-glass:glass").expect("storefront-glass");
        assert!(sf_glass.mesh.min_y < 5.0 + 1.5, "storefront glazing must extend into display windows, min_y={}", sf_glass.mesh.min_y);

        // Verify build-once startup disk cache binary codec round-trips losslessly.
        let encoded = encode_detail(&built);
        let decoded = decode_detail(&encoded).expect("decode cached detail");
        assert!(decoded.report.cache_hit);
        assert_eq!(decoded.structures.len(), built.structures.len());
        assert_eq!(decoded.lights.len(), built.lights.len());
        assert_eq!(decoded.walk_faces.len(), built.walk_faces.len());
        assert_eq!(decoded.report.triangles, built.report.triangles);
    }
}
