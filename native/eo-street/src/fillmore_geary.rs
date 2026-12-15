//! Fillmore St Bridge & Geary Blvd corridor (Steiner to Webster, 340 m) native
//! street markings, transit lanes, bikeways, colored curbs, dark-charcoal brick
//! bridge sidewalks, 4-corner pale scored-concrete aprons, ADA curb ramps, and
//! aligned continental crosswalks (`--fillmore-geary-detail` / `--no-fillmore-geary-detail`).
//!
//! All standard street, lane, curb, stall, bikeway, ramp, chevron, word-marking,
//! and crosswalk dimensions are loaded from `eo_data::standards::CaStandards` and
//! `StreetOptions`; surveyed local coordinates match the Fillmore Bridge & Geary
//! Underpass 6-sheet CAD blueprint, `eo-structures`, and `eo-landmarks`.

use eo_data::parking_census::{Meter, MeterState, MeterUse};
use eo_data::standards::CaStandards;
use eo_streetscape::paving_material::PavingMaterial;
use eo_streetscape::{SurfaceKind, VertexSemantics, sem_flags};

use crate::bikeway::BikeDims;
use crate::city::Segment;
use crate::mesh::{TileMesh, rgba};
use crate::{Layer, StreetOptions, StreetWorld, tile_key};

// ---------------------------------------------------------------------------
// Surveyed local architectural frame (Fillmore Bridge `254466689` origin)
// ---------------------------------------------------------------------------

/// Midpoint of Fillmore Bridge (`254466689`) between South `[-1188.4, -687.5]`
/// and North `[-1193.7, -721.3]`.
const ORIGIN_XZ: [f64; 2] = [-1191.05, -704.40];
/// South - North span vector (`+Z` = South along Fillmore).
const SPAN_V: [f64; 2] = [5.3, 33.8];

/// Surveyed OSM way IDs in the corridor.
pub(crate) const FILLMORE_BRIDGE_WAY: &str = "sf-street-254466689";
pub(crate) const NE_GEARY_FRONTAGE_WAY: &str = "sf-street-84733312";
const NW_GEARY_FRONTAGE_WAY: &str = "sf-street-254466692";
const SW_GEARY_FRONTAGE_WAY: &str = "sf-street-1416025530";
const SW_GEARY_WEST_WAY: &str = "sf-street-84733307";
const SE_GEARY_FRONTAGE_WAY: &str = "sf-street-254466693";
const FILLMORE_NORTH_WAY: &str = "sf-street-512283898";
const FILLMORE_SOUTH_WAY: &str = "sf-street-399138121";

/// Sunken Geary trench and underpass bore OSM way IDs (strictly NO parking, NO bikeways).
const SUNKEN_TRENCH_WAYS: &[&str] = &[
    "sf-street-398846302",
    "sf-street-398846303",
    "sf-street-8919251",
    "sf-street-398846305",
    "sf-street-84733296",
    "sf-street-84733273",
    "sf-street-84733269",
    "sf-street-398846304",
];

/// Surveyed Fillmore Bridge geometry bounds in local `(lx, lz)` metres.
pub(crate) const BRIDGE_WEST_CURB_X: f64 = -7.40;
pub(crate) const BRIDGE_EAST_CURB_X: f64 = 6.40;
pub(crate) const BRIDGE_WEST_WALK_OUTER_X: f64 = -12.20;
pub(crate) const BRIDGE_EAST_WALK_OUTER_X: f64 = 11.20;
pub(crate) const BRIDGE_HALF_Z: f64 = 12.80;

/// Corridor local extent (Steiner `-147 m` through Fillmore `0 m` to Webster `+158 m`).
const CORRIDOR_X_MIN: f64 = -170.0;
const CORRIDOR_X_MAX: f64 = 185.0;
const CORRIDOR_Z_MAX: f64 = 68.0;

/// Corridor world AABB for O(1) tile rejection outside the 6 corridor tiles.
const CORRIDOR_WORLD_X: [f64; 2] = [-1385.0, -995.0];
const CORRIDOR_WORLD_Z: [f64; 2] = [-805.0, -605.0];

// ---------------------------------------------------------------------------
// Palette constants coordinated with `eo-render` (#15 / #18 / #22)
// ---------------------------------------------------------------------------

/// Unified dark-charcoal weathered `asphalt_04` tint (`#3a3e44`).
pub(crate) const DARK_ASPHALT_RGB: [u8; 3] = [58, 62, 68];
/// SFMTA terracotta-red Geary Rapid `38/38R` bus lane tint (`#a8443e`).
/// Satisfies `r > g * 1.65 && r > b * 1.65` for `eo-render` transit-red wear PBR.
pub(crate) const BUS_LANE_RED_RGB: [u8; 3] = [168, 68, 62];
/// Pale poured-concrete bus boarding pad tint (`#b2b0a8`).
pub(crate) const BUS_PAD_CONCRETE_RGB: [u8; 3] = [178, 176, 168];
/// Dark-charcoal Fillmore Bridge running-bond interlocking brick paver tint (`#5c5d5a`).
pub(crate) const DARK_BRICK_PAVER_RGB: [u8; 3] = [92, 93, 90];
/// Pale scored-concrete 4-corner bridge apron tint (`#b8b6ae`).
const CORNER_APRON_CONCRETE_RGB: [u8; 3] = [184, 182, 174];
/// Dressed concrete/granite coping header framing bridge brick pavers into corner aprons.
const BRIDGE_HEADER_CONCRETE_RGB: [u8; 3] = [156, 154, 148];
/// Federal Yellow ADA truncated-dome detectable warning pad (`#e0b820`).
const ADA_TACTILE_YELLOW_RGB: [u8; 3] = [224, 184, 32];

/// SFMTA curb-color tints (`CaStandards` `curb-colors`).
const CURB_RED_RGB: [u8; 3] = [176, 50, 44];
const CURB_YELLOW_RGB: [u8; 3] = [216, 180, 40];
const CURB_GREEN_RGB: [u8; 3] = [47, 138, 72];
const CURB_BLUE_RGB: [u8; 3] = [38, 104, 184];
const CURB_WHITE_RGB: [u8; 3] = [226, 224, 218];
const CURB_GREY_RGB: [u8; 3] = [174, 172, 166];

/// Packed `VertexSemantics::material_id` bit for `eo-render` `SF_REAL_PAVING`
/// (`eo-street/src/streetscape_adapter.rs` / `eo-render/src/street_pbr.rs`).
const REAL_PAVING_PACKED_BIT: u8 = 0x80;

#[inline]
fn packed_paving(mat: PavingMaterial) -> u8 {
    REAL_PAVING_PACKED_BIT | ((mat as u8) & 0x7f)
}

#[inline]
fn axes() -> ([f64; 2], [f64; 2]) {
    let span = SPAN_V[0].hypot(SPAN_V[1]);
    let az = [SPAN_V[0] / span, SPAN_V[1] / span];
    let ax = [az[1], -az[0]];
    (ax, az)
}

#[inline]
pub(crate) fn world_of(lx: f64, lz: f64) -> [f64; 2] {
    let (ax, az) = axes();
    let s = eo_data::groundscale::scale();
    let ox = ORIGIN_XZ[0] * s;
    let oz = ORIGIN_XZ[1] * s;
    [ox + ax[0] * lx * s + az[0] * lz * s, oz + ax[1] * lx * s + az[1] * lz * s]
}

#[inline]
pub(crate) fn local_of(wx: f64, wz: f64) -> [f64; 2] {
    let (ax, az) = axes();
    let s = eo_data::groundscale::scale().max(1e-6);
    let dx = wx / s - ORIGIN_XZ[0];
    let dz = wz / s - ORIGIN_XZ[1];
    [dx * ax[0] + dz * ax[1], dx * az[0] + dz * az[1]]
}

#[inline]
pub(crate) fn in_corridor_local(lx: f64, lz: f64) -> bool {
    (CORRIDOR_X_MIN..=CORRIDOR_X_MAX).contains(&lx) && lz.abs() <= CORRIDOR_Z_MAX
}

#[inline]
pub(crate) fn in_corridor_world(wx: f64, wz: f64) -> bool {
    let [lx, lz] = local_of(wx, wz);
    in_corridor_local(lx, lz)
}

/// Fast AABB check so 99.8% of SF tiles skip corridor detail in O(1).
#[inline]
pub(crate) fn tile_intersects_corridor(key: (i32, i32)) -> bool {
    let s = eo_data::groundscale::scale();
    let tx0 = key.0 as f64 * crate::STREET_TILE_M;
    let tx1 = tx0 + crate::STREET_TILE_M;
    let tz0 = key.1 as f64 * crate::STREET_TILE_M;
    let tz1 = tz0 + crate::STREET_TILE_M;
    tx1 >= CORRIDOR_WORLD_X[0] * s
        && tx0 <= CORRIDOR_WORLD_X[1] * s
        && tz1 >= CORRIDOR_WORLD_Z[0] * s
        && tz0 <= CORRIDOR_WORLD_Z[1] * s
}

#[inline]
pub(crate) fn active(o: &StreetOptions) -> bool {
    o.underpass_bridge_fix && o.fillmore_geary_detail
}

// ---------------------------------------------------------------------------
// CaStandards-backed corridor dimensions (zero bare standard literals)
// ---------------------------------------------------------------------------

struct CorridorDims {
    curb_h: f64,
    auto_lane_w: f64,
    local_line_w: f64,
    wide_line_w: f64,
    chevron_w: f64,
    word_h: f64,
    tactile_depth: f64,
    #[cfg_attr(not(test), allow(dead_code))]
    outer_return_r: f64,
    bike_lane_w: f64,
    bike_symbol_len: f64,
    bike_green_rgb: [u8; 3],
}

impl CorridorDims {
    fn get(o: &StreetOptions) -> &'static Self {
        static DIMS: std::sync::OnceLock<CorridorDims> = std::sync::OnceLock::new();
        DIMS.get_or_init(|| {
            let ca = CaStandards::bundled().expect("bundled California street standards");
            let curb_h = ca.metric("curb-height-sf-standard").expect("curb-height-sf-standard");
            let auto_lane_w = ca
                .metric("travel-lane-clearance-at-bulbout-auto-sf")
                .expect("travel-lane-clearance-at-bulbout-auto-sf");
            let local_line_w = ca.metric_key("line-width-local", "min").expect("line-width-local.min");
            let wide_line_w = ca.metric_key("line-width-local", "max").expect("line-width-local.max");
            let chevron_w = ca
                .metric_key("gore-chevron-marking", "chevronWidth")
                .expect("gore-chevron-marking.chevronWidth");
            let word_h = ca
                .metric_key("word-marking-height", "guidanceMin")
                .expect("word-marking-height.guidanceMin");
            let tactile_depth = ca
                .metric_key("detectable-warning-size", "depthMin")
                .expect("detectable-warning-size.depthMin");
            let outer_return_r = ca
                .metric_key("bulbout-return-radii-sf", "outer")
                .expect("bulbout-return-radii-sf.outer");
            let bike_lane_w = ca
                .metric("bike-lane-class-ii-width-adjacent-parking")
                .expect("bike-lane-class-ii-width-adjacent-parking");
            let bike_symbol_len = ca
                .metric_key("bike-lane-symbol-size", "bikeSymbolLength")
                .expect("bike-lane-symbol-size.bikeSymbolLength");
            let bike_green_rgb = BikeDims::load(&ca, o)
                .map(|d| crate::bikeway::srgb_bytes(d.green))
                .unwrap_or_else(|_| crate::material::StreetMaterial::get().tint("markingBikeGreen"));
            Self {
                curb_h,
                auto_lane_w,
                local_line_w,
                wide_line_w,
                chevron_w,
                word_h,
                tactile_depth,
                outer_return_r,
                bike_lane_w,
                bike_symbol_len,
                bike_green_rgb,
            }
        })
    }
}

// ---------------------------------------------------------------------------
// Plan & street-segment helpers
// ---------------------------------------------------------------------------

#[inline]
pub(crate) fn is_ne_geary_frontage_seg(seg: &Segment) -> bool {
    seg.street_id.as_deref() == Some(NE_GEARY_FRONTAGE_WAY)
}

/// True for North Geary WB Rapid `38/38R` frontage segments (NW & NE Geary), where
/// `emit_geary_rapid_transit` owns the authoritative solid/dashed transit lane separator.
#[inline]
pub(crate) fn is_north_geary_rapid_seg(seg: &Segment) -> bool {
    matches!(
        seg.street_id.as_deref(),
        Some(NW_GEARY_FRONTAGE_WAY | NE_GEARY_FRONTAGE_WAY)
    )
}

/// True for South Geary EB frontage segments (SW & SE Geary) carrying legal metered/loading stalls.
#[inline]
pub(crate) fn is_south_geary_frontage_seg(seg: &Segment) -> bool {
    matches!(
        seg.street_id.as_deref(),
        Some(SW_GEARY_FRONTAGE_WAY | SW_GEARY_WEST_WAY | SE_GEARY_FRONTAGE_WAY)
    )
}

/// 2-lane half-width for NE Geary WB frontage (`84733312`), widened from 1 lane (3.05 m)
/// to 2 lanes (`2 × travel-lane-clearance-at-bulbout-auto-sf` = 6.096 m) matching NW Geary.
pub(crate) fn ne_geary_half_width(o: &StreetOptions) -> f64 {
    CorridorDims::get(o).auto_lane_w * eo_data::groundscale::scale()
}

/// Exact structure-leg trim distance from a North or South Fillmore×Geary junction mouth
/// along the bridge leg (`leg_length` m) to the surveyed `lz = ±12.80 m` concrete bridge
/// expansion-joint line.
pub(crate) fn fillmore_bridge_leg_trim(leg_length: f64) -> f64 {
    let s = eo_data::groundscale::scale();
    (0.5 * leg_length - BRIDGE_HALF_Z * s).max(0.5)
}

/// True when a junction's `structure_leg` approach is Fillmore Bridge (`254466689`)
/// entering the North or South Fillmore×Geary intersection.
pub(crate) fn is_fillmore_bridge_leg(node_xz: [f64; 2], app_u: [f64; 2]) -> bool {
    let [lx, lz] = local_of(node_xz[0], node_xz[1]);
    if lx.abs() > 5.0 || !(13.5..=21.5).contains(&lz.abs()) {
        return false;
    }
    let (_, az) = axes();
    (app_u[0] * az[0] + app_u[1] * az[1]).abs() > 0.85
}

/// True for corridor segments where on-street parking stalls are strictly prohibited:
/// North Geary Rapid `38/38R` red transit lane, Fillmore Bridge deck, and sunken Geary trench.
pub(crate) fn is_forbidden_parking_seg(seg: &Segment) -> bool {
    let Some(sid) = seg.street_id.as_deref() else {
        return false;
    };
    sid == FILLMORE_BRIDGE_WAY
        || sid == NW_GEARY_FRONTAGE_WAY
        || sid == NE_GEARY_FRONTAGE_WAY
        || SUNKEN_TRENCH_WAYS.contains(&sid)
}

/// World-space exclusion for corridor `kerb_stalls`: strictly forbids stalls inside
/// North Geary Rapid `38/38R` bus lane, Fillmore Bridge, sunken Geary trench, and
/// Steiner St / Webster St green Class II bike lane corridors.
pub(crate) fn is_forbidden_parking_world(wx: f64, wz: f64) -> bool {
    let [lx, lz] = local_of(wx, wz);
    if !in_corridor_local(lx, lz) {
        return false;
    }
    // Steiner St (`lx ≈ -147`) and Webster St (`lx ≈ +150`) green Class II bike lanes.
    if ((-158.0..=-136.0).contains(&lx) || (136.0..=166.0).contains(&lx)) && lz.abs() <= 64.0 {
        return true;
    }
    // North Geary Rapid `38/38R` red bus lane (`NO STOPPING`).
    if lx.abs() <= 138.0 && (-25.5..=0.0).contains(&lz) {
        return true;
    }
    // Sunken Geary trench & Fillmore Bridge span.
    if lx.abs() <= 138.0 && lz.abs() < 13.0 {
        return true;
    }
    lx.abs() <= 18.0 && lz.abs() <= 14.0
}

/// South Geary EB frontage zones where parallel stalls must not be placed:
/// SE Geary `38/38R` red bus stop (`lx ∈ [+27.8, +64.2]`) and Fillmore×Geary crosswalk approaches.
pub(crate) fn is_south_geary_no_stall_world(wx: f64, wz: f64) -> bool {
    let [lx, lz] = local_of(wx, wz);
    (13.0..=27.0).contains(&lz)
        && ((27.8..=64.2).contains(&lx) || (-14.0..=14.0).contains(&lx))
}

/// Include surveyed South Geary frontage meters (`1801–1847` SW & `1711–1747` SE outside
/// the SE bus stop) even when recorded as `MeterState::Unmetered` in DataSF, matching
/// Blueprint Sheet 6 and `eo-props::fillmore_geary_props`.
pub(crate) fn include_south_geary_meter(m: &Meter) -> bool {
    if m.off_street || m.pay_station || !matches!(m.state, MeterState::Unmetered) {
        return false;
    }
    let s = eo_data::groundscale::scale();
    let [lx, lz] = local_of(m.at[0] * s, m.at[1] * s);
    if !(20.5..=26.5).contains(&lz) {
        return false;
    }
    let legal_x = (-132.0..=-14.0).contains(&lx)
        || (16.5..=26.5).contains(&lx)
        || (66.0..=125.0).contains(&lx);
    legal_x
        && matches!(
            m.use_,
            MeterUse::CommercialLoading | MeterUse::Accessible | MeterUse::General
        )
}

/// True when a segment belongs to the Fillmore–Geary corridor (for scoped kerb-stall planning
/// when global `--kerb-stalls` is off).
pub(crate) fn is_corridor_segment(seg: &Segment) -> bool {
    seg.points.iter().any(|p| in_corridor_world(p[0], p[1]))
}

/// Suppress legacy auto-painted crosswalks on the 6 Fillmore×Geary approaches right at
/// the North and South bridge intersections where `fillmore_geary` paints the 6 exact
/// sidewalk-aligned continental zebra crosswalks (eliminating the ~5 m outboard shift).
pub(crate) fn suppress_auto_crosswalk_at_node(seg: &Segment, node_xz: [f64; 2]) -> bool {
    let [lx, lz] = local_of(node_xz[0], node_xz[1]);
    if lx.abs() > 16.0 || !(12.0..=26.0).contains(&lz.abs()) {
        return false;
    }
    matches!(
        seg.street_id.as_deref(),
        Some(
            NW_GEARY_FRONTAGE_WAY
                | NE_GEARY_FRONTAGE_WAY
                | SW_GEARY_FRONTAGE_WAY
                | SE_GEARY_FRONTAGE_WAY
                | FILLMORE_NORTH_WAY
                | FILLMORE_SOUTH_WAY
        )
    )
}

/// True at Steiner St (`lx ≈ -147 m`) and Webster St (`lx ≈ +146..+158 m`) Geary crossings,
/// where California MUTCD CVC 21368 (`crosswalk-color.nearSchools`) paints yellow school crosswalks.
pub(crate) fn is_school_crosswalk_at_node(node_xz: [f64; 2]) -> bool {
    let [lx, lz] = local_of(node_xz[0], node_xz[1]);
    lz.abs() <= 45.0 && ((-160.0..=-134.0).contains(&lx) || (134.0..=170.0).contains(&lx))
}

// ---------------------------------------------------------------------------
// SFMTA colored curb mapping (`CaStandards` `curb-colors` + `sem_flags` bits 13..=15)
// ---------------------------------------------------------------------------

fn meter_use_curb_style(use_: MeterUse) -> Option<([u8; 3], u32)> {
    match use_ {
        MeterUse::CommercialLoading => Some((CURB_YELLOW_RGB, sem_flags::CURB_COLOR_YELLOW)),
        MeterUse::SixWheelLoading | MeterUse::TourBus => {
            Some((CURB_RED_RGB, sem_flags::RED_CURB | sem_flags::CURB_COLOR_RED))
        }
        MeterUse::ShortTerm => Some((CURB_GREEN_RGB, sem_flags::CURB_COLOR_GREEN)),
        MeterUse::Accessible => Some((CURB_BLUE_RGB, sem_flags::CURB_COLOR_BLUE)),
        MeterUse::PassengerLoading => Some((CURB_WHITE_RGB, sem_flags::CURB_COLOR_WHITE)),
        MeterUse::General | MeterUse::Motorcycle | MeterUse::BoatTrailer | MeterUse::Unknown => None,
    }
}

/// World-space curb zone (polyline segment + radius + RGB + `sem_flags`) collected from
/// `StreetWorld::kerb_stalls` and SFMTA bus/loading zones in the corridor.
struct CurbZone {
    a: [f64; 2],
    b: [f64; 2],
    rgb: [u8; 3],
    flags: u32,
}

impl CurbZone {
    fn contains(&self, wx: f64, wz: f64, radius: f64) -> bool {
        let (dx, dz) = (self.b[0] - self.a[0], self.b[1] - self.a[1]);
        let l2 = dx * dx + dz * dz;
        let t = if l2 > 1e-9 {
            (((wx - self.a[0]) * dx + (wz - self.a[1]) * dz) / l2).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let qx = self.a[0] + dx * t;
        let qz = self.a[1] + dz * t;
        (wx - qx).hypot(wz - qz) <= radius
    }
}

fn collect_curb_zones(world: &StreetWorld) -> Vec<CurbZone> {
    let mut zones = Vec::new();
    // 1. Meter-driven SFMTA curb colors from `kerb_stalls` (Yellow/Red/Green/Blue).
    for (ei, sides) in world.kerb_stalls.iter().enumerate() {
        let e = &world.plan.entries[ei];
        let seg = &world.city.segments[e.road];
        if !is_corridor_segment(seg) || is_forbidden_parking_seg(seg) {
            continue;
        }
        for (k, side_sign) in [(0usize, 1.0_f64), (1, -1.0)] {
            for st in &sides[k] {
                let Some((rgb, flags)) = meter_use_curb_style(st.use_) else {
                    continue;
                };
                let f0 = e.frame(st.s0.clamp(0.0, e.length), false);
                let f1 = e.frame(st.s1.clamp(0.0, e.length), false);
                let a = f0.at(side_sign * e.half);
                let b = f1.at(side_sign * e.half);
                zones.push(CurbZone { a, b, rgb, flags });
            }
        }
    }
    // 2. Surveyed SFMTA bus-stop red curbs & commercial loading zones from Blueprint Sheet 2 & 6:
    //    - NW Geary Rapid 38/38R bus stop curb (`lx ∈ [-48, -14]`, North curb `lz = -20.5`)
    //    - SE Geary Rapid 38/38R bus stop curb (`lx ∈ [+28, +64]`, South curb `lz = +20.5`)
    //    - Commercial yellow loading outside The Fillmore (`lx ∈ [-42, -16]`, SW frontage `lz = +21.5`,
    //      and Fillmore N East curb `lz ∈ [-46, -28]`, `lx = +5.6`)
    //    - White passenger loading outside concert venue / Safeway frontage (`lx ∈ [+16, +26]`, `lz = +20.5`)
    let local_zone = |lx0: f64, lz0: f64, lx1: f64, lz1: f64, rgb: [u8; 3], flags: u32| CurbZone {
        a: world_of(lx0, lz0),
        b: world_of(lx1, lz1),
        rgb,
        flags,
    };
    zones.push(local_zone(
        -48.0,
        -20.5,
        -14.0,
        -20.5,
        CURB_RED_RGB,
        sem_flags::RED_CURB | sem_flags::BUS_STOP | sem_flags::CURB_COLOR_RED,
    ));
    zones.push(local_zone(
        28.0,
        20.5,
        64.0,
        20.5,
        CURB_RED_RGB,
        sem_flags::RED_CURB | sem_flags::BUS_STOP | sem_flags::CURB_COLOR_RED,
    ));
    zones.push(local_zone(
        -44.0,
        21.4,
        -16.0,
        21.4,
        CURB_YELLOW_RGB,
        sem_flags::CURB_COLOR_YELLOW,
    ));
    zones.push(local_zone(
        5.5,
        -46.0,
        5.5,
        -28.0,
        CURB_YELLOW_RGB,
        sem_flags::CURB_COLOR_YELLOW,
    ));
    zones.push(local_zone(
        14.0,
        20.5,
        27.0,
        20.5,
        CURB_WHITE_RGB,
        sem_flags::CURB_COLOR_WHITE,
    ));
    zones
}

// ---------------------------------------------------------------------------
// Fast per-tile carriageway elevation sampler (zero floating / zero Z-fight)
// ---------------------------------------------------------------------------

struct RoadSampler {
    tris: Vec<[[f64; 3]; 3]>,
}

impl RoadSampler {
    fn from_mesh(m: &TileMesh) -> Self {
        let mut tris = Vec::new();
        for (ti, tri) in m.indices.chunks_exact(3).enumerate() {
            if m.layers[ti] != Layer::Carriageway {
                continue;
            }
            let p0 = m.positions[tri[0] as usize].map(f64::from);
            let p1 = m.positions[tri[1] as usize].map(f64::from);
            let p2 = m.positions[tri[2] as usize].map(f64::from);
            tris.push([p0, p1, p2]);
        }
        Self { tris }
    }

    /// Highest carriageway triangle elevation over `(wx, wz)` (preferring upper frontage
    /// over sunken trench when both exist near a retaining-wall edge).
    fn height_at(&self, wx: f64, wz: f64, min_y: Option<f64>) -> Option<f64> {
        let mut best: Option<f64> = None;
        for t in &self.tris {
            let [a, b, c] = *t;
            let min_x = a[0].min(b[0]).min(c[0]);
            let max_x = a[0].max(b[0]).max(c[0]);
            if wx < min_x - 1e-4 || wx > max_x + 1e-4 {
                continue;
            }
            let min_z = a[2].min(b[2]).min(c[2]);
            let max_z = a[2].max(b[2]).max(c[2]);
            if wz < min_z - 1e-4 || wz > max_z + 1e-4 {
                continue;
            }
            let det = (b[2] - c[2]) * (a[0] - c[0]) + (c[0] - b[0]) * (a[2] - c[2]);
            if det.abs() < 1e-12 {
                continue;
            }
            let l1 = ((b[2] - c[2]) * (wx - c[0]) + (c[0] - b[0]) * (wz - c[2])) / det;
            let l2 = ((c[2] - a[2]) * (wx - c[0]) + (a[0] - c[0]) * (wz - c[2])) / det;
            let l3 = 1.0 - l1 - l2;
            if l1 >= -1e-4 && l2 >= -1e-4 && l3 >= -1e-4 {
                let y = l1 * a[1] + l2 * b[1] + l3 * c[1];
                if min_y.is_none_or(|lo| y >= lo) {
                    best = Some(best.map_or(y, |cur| cur.max(y)));
                }
            }
        }
        best
    }
}

/// Bridge deck elevation helper: reads exact `eo-structures` `BridgeDeckProfile` when
/// available (`0.0 mm` vertical gap!), falling back to North/South Fillmore street surface
/// interpolation if built standalone without `eo-structures`.
struct BridgeHeights<'a> {
    world: &'a StreetWorld,
    road: &'a RoadSampler,
    fallback_n: [f64; 3], // [y_west, y_east, y_center] at lz = -12.80
    fallback_s: [f64; 3], // [y_west, y_east, y_center] at lz = +12.80
}

impl<'a> BridgeHeights<'a> {
    fn new(world: &'a StreetWorld, road: &'a RoadSampler) -> Self {
        let sample_end = |lz: f64| -> [f64; 3] {
            let y_at = |lx: f64| {
                let [wx, wz] = world_of(lx, lz);
                road.height_at(wx, wz, Some(34.5))
                    .unwrap_or_else(|| world.ground(wx, wz) + world.o.road_lift)
            };
            [y_at(BRIDGE_WEST_CURB_X), y_at(BRIDGE_EAST_CURB_X), y_at(-0.50)]
        };
        Self {
            world,
            road,
            fallback_n: sample_end(-13.2),
            fallback_s: sample_end(13.2),
        }
    }

    /// `(y_west_curb, y_east_curb, y_center)` at local `lz ∈ [-12.80, +12.80]`.
    fn at_lz(&self, lz: f64) -> [f64; 3] {
        if let Some(profile) = self.world.fillmore_bridge_deck.as_ref() {
            if let Some(ys) = profile.sample(lz) {
                return ys;
            }
        }
        let t = ((lz + BRIDGE_HALF_Z) / (2.0 * BRIDGE_HALF_Z)).clamp(0.0, 1.0);
        [
            self.fallback_n[0] + (self.fallback_s[0] - self.fallback_n[0]) * t,
            self.fallback_n[1] + (self.fallback_s[1] - self.fallback_n[1]) * t,
            self.fallback_n[2] + (self.fallback_s[2] - self.fallback_n[2]) * t,
        ]
    }

    /// Deck elevation across `lx ∈ [-7.40, +6.40]` at `lz`.
    fn deck_y(&self, lx: f64, lz: f64) -> f64 {
        let [yw, ye, yc] = self.at_lz(lz);
        let mid = 0.5 * (BRIDGE_WEST_CURB_X + BRIDGE_EAST_CURB_X);
        if lx <= mid {
            let t = ((lx - BRIDGE_WEST_CURB_X) / (mid - BRIDGE_WEST_CURB_X)).clamp(0.0, 1.0);
            yw + (yc - yw) * t
        } else {
            let t = ((lx - mid) / (BRIDGE_EAST_CURB_X - mid)).clamp(0.0, 1.0);
            yc + (ye - yc) * t
        }
    }

    /// Upper-level frontage carriageway elevation over `(lx, lz)`.
    /// Strictly avoids calling `tile_mesh` / `surface_at` (which would re-enter
    /// `apply_tile_detail`): queries the tile's already-built carriageway triangles
    /// first, then falls back to O(1) analytic road height (`analytic_paved_layer_and_height`).
    fn upper_road_y(&self, lx: f64, lz: f64) -> Option<f64> {
        let [wx, wz] = world_of(lx, lz);
        // Reject sunken trench floor (~30-33 m) when placing upper frontage markings.
        self.road.height_at(wx, wz, Some(34.2)).or_else(|| {
            self.world
                .analytic_paved_layer_and_height(wx, wz)
                .filter(|&(y, layer)| layer == Layer::Carriageway && y >= 34.2 && y.is_finite())
                .map(|(y, _)| y)
        })
    }

    /// Query the exact centerline `lz` and unscaled half-width `half_m` of a Geary frontage
    /// segment (matching any of `way_ids`) at local `lx` directly from `StreetWorld::plan`.
    fn frontage_center_and_half(&self, way_ids: &[&str], lx: f64) -> Option<(f64, f64)> {
        let s = eo_data::groundscale::scale().max(1e-6);
        let mut best: Option<(f64, f64, f64)> = None; // (dist_to_span, z_center, half_m)
        for e in &self.world.plan.entries {
            let Some(sid) = self.world.city.segments[e.road].street_id.as_deref() else {
                continue;
            };
            if !way_ids.contains(&sid) || e.points.len() < 2 {
                continue;
            }
            for w in e.points.windows(2) {
                let a = local_of(w[0][0], w[0][1]);
                let b = local_of(w[1][0], w[1][1]);
                let (x_lo, x_hi) = (a[0].min(b[0]), a[0].max(b[0]));
                let dist = if lx < x_lo {
                    x_lo - lx
                } else if lx > x_hi {
                    lx - x_hi
                } else {
                    0.0
                };
                if dist > 4.0 {
                    continue;
                }
                let dx = b[0] - a[0];
                let t = if dx.abs() > 1e-6 {
                    ((lx - a[0]) / dx).clamp(0.0, 1.0)
                } else {
                    0.5
                };
                let zc = a[1] + (b[1] - a[1]) * t;
                let half_m = e.half / s;
                if best.is_none_or(|cur| dist < cur.0) {
                    best = Some((dist, zc, half_m));
                }
            }
        }
        best.map(|(_, zc, half_m)| (zc, half_m))
    }

    /// Clamp a nominal target `z_target` inward toward `z_inside` until `(lx, z)` lies strictly
    /// on legal upper carriageway surface (`upper_road_y` returns `Some`), preventing edge quads
    /// from being silently dropped when a curb drifts or tapers by a few centimetres.
    fn clamp_road_z(&self, lx: f64, z_inside: f64, z_target: f64) -> Option<(f64, f64)> {
        if let Some(y) = self.upper_road_y(lx, z_target) {
            return Some((z_target, y));
        }
        // Verify seed `z_inside` is on carriageway (probe tiny lateral nudges if right on a seam).
        let (mut lo_z, mut lo_y) = match self.upper_road_y(lx, z_inside) {
            Some(y) => (z_inside, y),
            None => {
                let mut found = None;
                for &d in &[0.25_f64, -0.25, 0.55, -0.55, 0.90, -0.90] {
                    if let Some(y) = self.upper_road_y(lx, z_inside + d) {
                        found = Some((z_inside + d, y));
                        break;
                    }
                }
                found?
            }
        };
        let mut hi_z = z_target;
        for _ in 0..10 {
            let mid = 0.5 * (lo_z + hi_z);
            if let Some(y) = self.upper_road_y(lx, mid) {
                lo_z = mid;
                lo_y = y;
            } else {
                hi_z = mid;
            }
        }
        // Back off 3 cm inward from the curb transition for crisp non-clipping edges.
        let dir = (lo_z - z_target).signum();
        let safe_z = lo_z + dir * 0.03;
        if let Some(y) = self.upper_road_y(lx, safe_z) {
            Some((safe_z, y))
        } else {
            Some((lo_z, lo_y))
        }
    }

    /// Seam-safe fallback height probe along a verified carriageway centerline (used when a tile
    /// boundary splits a bus pad or bus lane strip so zero strips drop out mid-pad).
    fn road_y_seam_safe(&self, lx: f64, lz: f64, z_inside: f64) -> Option<(f64, f64)> {
        if let Some(hit) = self.clamp_road_z(lx, z_inside, lz) {
            return Some(hit);
        }
        // Probe tiny longitudinal offsets across a tile seam (`±0.45 m`, `±0.95 m`) and interpolate height.
        for &dx in &[0.45_f64, -0.45, 0.95, -0.95, 1.60, -1.60] {
            if let Some((zc, yc)) = self.clamp_road_z(lx + dx, z_inside, lz) {
                let [wx, wz] = world_of(lx, zc);
                let [wxn, wzn] = world_of(lx + dx, zc);
                let dy_g = self.world.ground(wx, wz) - self.world.ground(wxn, wzn);
                return Some((zc, yc + dy_g));
            }
        }
        let [wx, wz] = world_of(lx, lz);
        let gy = self.world.ground(wx, wz) + self.world.o.road_lift;
        if gy.is_finite() && gy >= 34.2 {
            Some((lz, gy))
        } else {
            None
        }
    }

    /// Probe actual surveyed North-South street carriageway curb-to-curb `[x_west, x_east]` bounds
    /// at local `lz` around nominal street center `x_nom` (e.g. Steiner `-146.9`, Webster `+146.4/+158.4`),
    /// strictly rejecting sidewalks & curbs so green Class II bike lanes NEVER bleed onto sidewalks!
    fn ns_carriageway_x_bounds(&self, x_nom: f64, lz: f64, max_half: f64) -> Option<(f64, f64)> {
        // Find a guaranteed carriageway seed near `x_nom`.
        let mut x_seed = None;
        for &dx in &[0.0_f64, 0.5, -0.5, 1.0, -1.0, 1.8, -1.8, 2.5, -2.5] {
            if self.upper_road_y(x_nom + dx, lz).is_some() {
                x_seed = Some(x_nom + dx);
                break;
            }
        }
        let seed = x_seed?;
        // Walk outward West & East in 0.40 m steps until leaving `Layer::Carriageway`, then refine via bisection.
        let find_edge = |dir: f64| -> f64 {
            let mut in_x = seed;
            let mut out_x = seed + dir * max_half;
            let mut hit_out = false;
            let mut step = 0.40_f64;
            while step <= max_half {
                let test_x = seed + dir * step;
                if self.upper_road_y(test_x, lz).is_some() {
                    in_x = test_x;
                } else {
                    out_x = test_x;
                    hit_out = true;
                    break;
                }
                step += 0.40;
            }
            if !hit_out {
                return in_x;
            }
            let (mut lo, mut hi) = (in_x, out_x);
            for _ in 0..8 {
                let mid = 0.5 * (lo + hi);
                if self.upper_road_y(mid, lz).is_some() {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            lo
        };
        let xw = find_edge(-1.0);
        let xe = find_edge(1.0);
        if xe - xw >= 4.2 {
            Some((xw, xe))
        } else {
            None
        }
    }
}

// ---------------------------------------------------------------------------
// Semantics initialization & primitive helpers
// ---------------------------------------------------------------------------

fn surface_kind_for_layer(layer: Layer) -> SurfaceKind {
    match layer {
        Layer::Carriageway => SurfaceKind::Asphalt,
        Layer::Sidewalk => SurfaceKind::Sidewalk,
        Layer::CurbTop => SurfaceKind::CurbTop,
        Layer::CurbFace => SurfaceKind::CurbFace,
        Layer::Ramp => SurfaceKind::CurbRamp,
        Layer::Marking => SurfaceKind::Marking,
        Layer::Verge => SurfaceKind::Verge,
        Layer::Ground => SurfaceKind::Grass,
    }
}

/// Ensure `mesh.semantics` has exact 1:1 per-vertex `VertexSemantics` on corridor tiles
/// so `eo-render` activates `SF_REAL_PAVING` + `ssl_street` in BOTH `--play-look` and `--streetscape`.
fn ensure_semantics(m: &mut TileMesh) {
    let n = m.positions.len();
    if m.semantics.len() == n && n > 0 {
        return;
    }
    let old_len = m.semantics.len();
    m.semantics.resize(n, VertexSemantics::default());
    for (ti, tri) in m.indices.chunks_exact(3).enumerate() {
        let sk = surface_kind_for_layer(m.layers[ti]) as u8;
        for &vi in tri {
            let idx = vi as usize;
            if idx < old_len {
                continue;
            }
            let p = m.positions[idx];
            let mut sem = VertexSemantics::default();
            sem.surface_kind = sk;
            sem.uv = [p[0], p[2]];
            if m.layers[ti] == Layer::Sidewalk {
                sem.material_id = packed_paving(PavingMaterial::ConcreteBroom);
            } else if m.layers[ti] == Layer::Ramp {
                // Preserve the native storefront ramps' warning pads when this
                // corridor supplies the semantics instead of streetscape_adapter.
                sem.flags |= sem_flags::TACTILE_DOME | sem_flags::NO_PARK_ZONE;
            }
            m.semantics[idx] = sem;
        }
    }
}

fn push_sem_quad(
    m: &mut TileMesh,
    key: (i32, i32),
    layer: Layer,
    pts: [[f64; 3]; 4],
    rgb: [u8; 3],
    kerb: [f32; 4],
    uvs: [[f32; 2]; 4],
    sem_template: VertexSemantics,
    face_ref: Option<[f64; 2]>,
) {
    let cx = 0.25 * (pts[0][0] + pts[1][0] + pts[2][0] + pts[3][0]);
    let cz = 0.25 * (pts[0][2] + pts[1][2] + pts[2][2] + pts[3][2]);
    if tile_key(cx, cz) != key {
        return;
    }
    let first = m.positions.len();
    m.quad(layer, pts, [rgb; 4], face_ref);
    if m.positions.len() == first + 4 {
        m.kerb[first..first + 4].copy_from_slice(&kerb);
        for k in 0..4 {
            let mut s = sem_template;
            s.uv = uvs[k];
            m.semantics.push(s);
        }
    }
}

fn push_sem_tri(
    m: &mut TileMesh,
    key: (i32, i32),
    layer: Layer,
    pts: [[f64; 3]; 3],
    rgb: [u8; 3],
    kerb: [f32; 3],
    uvs: [[f32; 2]; 3],
    sem_template: VertexSemantics,
) {
    let cx = (pts[0][0] + pts[1][0] + pts[2][0]) / 3.0;
    let cz = (pts[0][2] + pts[1][2] + pts[2][2]) / 3.0;
    if tile_key(cx, cz) != key {
        return;
    }
    let first = m.positions.len();
    m.tri_kerb(layer, pts, [rgb; 3], kerb);
    if m.positions.len() == first + 3 {
        for k in 0..3 {
            let mut s = sem_template;
            s.uv = uvs[k];
            m.semantics.push(s);
        }
    }
}

/// Emit a subdivided marking strip over local rectangle `[lx0, lx1] × [lz0, lz1]`
/// hugging the upper carriageway surface at `+lift`.
#[allow(clippy::too_many_arguments)]
fn emit_road_rect(
    m: &mut TileMesh,
    key: (i32, i32),
    bh: &BridgeHeights,
    lx0: f64,
    lx1: f64,
    lz0: f64,
    lz1: f64,
    step_m: f64,
    lift: f64,
    rgb: [u8; 3],
    surface_kind: SurfaceKind,
    flags: u32,
) {
    let (xa, xb) = (lx0.min(lx1), lx0.max(lx1));
    let (za, zb) = (lz0.min(lz1), lz0.max(lz1));
    let nx = (((xb - xa) / step_m).ceil() as usize).max(1);
    let nz = (((zb - za) / step_m).ceil() as usize).max(1);
    let mut sem = VertexSemantics::default();
    sem.surface_kind = surface_kind as u8;
    sem.flags = flags;
    for ix in 0..nx {
        let x0 = xa + (xb - xa) * ix as f64 / nx as f64;
        let x1 = xa + (xb - xa) * (ix + 1) as f64 / nx as f64;
        for iz in 0..nz {
            let z0 = za + (zb - za) * iz as f64 / nz as f64;
            let z1 = za + (zb - za) * (iz + 1) as f64 / nz as f64;
            let Some(y00) = bh.upper_road_y(x0, z0) else { continue };
            let Some(y10) = bh.upper_road_y(x1, z0) else { continue };
            let Some(y11) = bh.upper_road_y(x1, z1) else { continue };
            let Some(y01) = bh.upper_road_y(x0, z1) else { continue };
            let p00 = world_of(x0, z0);
            let p10 = world_of(x1, z0);
            let p11 = world_of(x1, z1);
            let p01 = world_of(x0, z1);
            push_sem_quad(
                m,
                key,
                Layer::Marking,
                [
                    [p00[0], y00 + lift, p00[1]],
                    [p10[0], y10 + lift, p10[1]],
                    [p11[0], y11 + lift, p11[1]],
                    [p01[0], y01 + lift, p01[1]],
                ],
                rgb,
                [0.0, 1.0, 1.0, 0.0],
                [
                    [x0 as f32, z0 as f32],
                    [x1 as f32, z0 as f32],
                    [x1 as f32, z1 as f32],
                    [x0 as f32, z1 as f32],
                ],
                sem,
                None,
            );
        }
    }
}

/// Emit a subdivided marking strip over `[lx0, lx1]` whose transverse `(z_lo, z_hi)` edges
/// follow exact surveyed road curves `bounds(x) -> Option<(z_inside, z_lo, z_hi)>`, clamping
/// outer edges cleanly onto the legal carriageway surface so zero bus-lane or bus-pad quads drop.
#[allow(clippy::too_many_arguments)]
fn emit_road_strip(
    m: &mut TileMesh,
    key: (i32, i32),
    bh: &BridgeHeights,
    lx0: f64,
    lx1: f64,
    step_m: f64,
    lift: f64,
    rgb: [u8; 3],
    surface_kind: SurfaceKind,
    flags: u32,
    bounds: impl Fn(f64) -> Option<(f64, f64, f64)>,
) {
    let (xa, xb) = (lx0.min(lx1), lx0.max(lx1));
    let nx = (((xb - xa) / step_m).ceil() as usize).max(1);
    let mut sem = VertexSemantics::default();
    sem.surface_kind = surface_kind as u8;
    sem.flags = flags;
    let is_concrete_pad = surface_kind == SurfaceKind::Sidewalk;
    if is_concrete_pad {
        sem.material_id = packed_paving(PavingMaterial::ConcreteBroom);
    }
    let layer = if is_concrete_pad { Layer::Sidewalk } else { Layer::Marking };
    let kd_vals = if is_concrete_pad { [0.5, 0.5, 0.5, 0.5] } else { [0.0, 1.0, 1.0, 0.0] };
    for ix in 0..nx {
        let x0 = xa + (xb - xa) * ix as f64 / nx as f64;
        let x1 = xa + (xb - xa) * (ix + 1) as f64 / nx as f64;
        let (Some((zi0, za0, zb0)), Some((zi1, za1, zb1))) = (bounds(x0), bounds(x1)) else {
            continue;
        };
        let Some((z00, y00)) = bh.road_y_seam_safe(x0, za0, zi0) else { continue };
        let Some((z01, y01)) = bh.road_y_seam_safe(x0, zb0, zi0) else { continue };
        let Some((z10, y10)) = bh.road_y_seam_safe(x1, za1, zi1) else { continue };
        let Some((z11, y11)) = bh.road_y_seam_safe(x1, zb1, zi1) else { continue };
        if (z01 - z00).abs() < 0.04 || (z11 - z10).abs() < 0.04 {
            continue;
        }
        // Split wide strips (bus pads / bus lanes) into 2 transverse sub-strips and guard every
        // sub-quad against convex carriageway triangle ridges (e.g. NW Geary `lx = -33` hill crest)
        // so ZERO black asphalt triangles can poke through concrete bus pads or transit markings!
        let nz_sub: usize = if (z01 - z00).abs().max((z11 - z10).abs()) > 1.2 { 2 } else { 1 };
        for iz in 0..nz_sub {
            let t0 = iz as f64 / nz_sub as f64;
            let t1 = (iz + 1) as f64 / nz_sub as f64;
            let sz00 = z00 + (z01 - z00) * t0;
            let sz01 = z00 + (z01 - z00) * t1;
            let sz10 = z10 + (z11 - z10) * t0;
            let sz11 = z10 + (z11 - z10) * t1;
            let sy00 = bh.upper_road_y(x0, sz00).unwrap_or(y00 + (y01 - y00) * t0);
            let sy01 = bh.upper_road_y(x0, sz01).unwrap_or(y00 + (y01 - y00) * t1);
            let sy10 = bh.upper_road_y(x1, sz10).unwrap_or(y10 + (y11 - y10) * t0);
            let sy11 = bh.upper_road_y(x1, sz11).unwrap_or(y10 + (y11 - y10) * t1);
            // Measure any convex road crown/ridge inside the quad and clear it cleanly.
            let mut ridge_dh = 0.0_f64;
            for &(u, v) in &[(0.5_f64, 0.5_f64), (0.5, 0.0), (0.5, 1.0), (0.0, 0.5), (1.0, 0.5)] {
                let lx_p = x0 + (x1 - x0) * u;
                let lz_p = (sz00 * (1.0 - u) + sz10 * u) * (1.0 - v) + (sz01 * (1.0 - u) + sz11 * u) * v;
                let y_bi = (sy00 * (1.0 - u) + sy10 * u) * (1.0 - v) + (sy01 * (1.0 - u) + sy11 * u) * v;
                if let Some(y_r) = bh.upper_road_y(lx_p, lz_p) {
                    ridge_dh = ridge_dh.max(y_r - y_bi);
                }
            }
            let extra = lift + ridge_dh.clamp(0.0, 0.08) + if ridge_dh > 0.001 { 0.005 } else { 0.0 };
            let p00 = world_of(x0, sz00);
            let p10 = world_of(x1, sz10);
            let p11 = world_of(x1, sz11);
            let p01 = world_of(x0, sz01);
            push_sem_quad(
                m,
                key,
                layer,
                [
                    [p00[0], sy00 + extra, p00[1]],
                    [p10[0], sy10 + extra, p10[1]],
                    [p11[0], sy11 + extra, p11[1]],
                    [p01[0], sy01 + extra, p01[1]],
                ],
                rgb,
                kd_vals,
                [
                    [x0 as f32, sz00 as f32],
                    [x1 as f32, sz10 as f32],
                    [x1 as f32, sz11 as f32],
                    [x0 as f32, sz01 as f32],
                ],
                sem,
                None,
            );
        }
    }
}

/// Emit a single convex marking quad specified in local `(lx, lz)` coordinates.
#[allow(clippy::too_many_arguments)]
fn emit_local_marking_quad(
    m: &mut TileMesh,
    key: (i32, i32),
    bh: &BridgeHeights,
    mut corners: [(f64, f64); 4],
    lift: f64,
    rgb: [u8; 3],
    surface_kind: SurfaceKind,
    flags: u32,
) {
    // Normalize 2D winding in local `(lx, lz)` to match `emit_road_rect` (`(p1-p0)×(p2-p0) > 0` in XZ).
    let cross_xz = (corners[1].0 - corners[0].0) * (corners[2].1 - corners[0].1)
        - (corners[1].1 - corners[0].1) * (corners[2].0 - corners[0].0);
    if cross_xz < 0.0 {
        corners.swap(1, 3);
    }
    let mut pts = [[0.0; 3]; 4];
    let mut uvs = [[0.0f32; 2]; 4];
    let mut ys = [0.0_f64; 4];
    for (k, &(lx, lz)) in corners.iter().enumerate() {
        let Some(y) = bh.upper_road_y(lx, lz) else { return };
        ys[k] = y;
        let w = world_of(lx, lz);
        pts[k] = [w[0], y + lift, w[1]];
        uvs[k] = [lx as f32, lz as f32];
    }
    let mx = 0.25 * (corners[0].0 + corners[1].0 + corners[2].0 + corners[3].0);
    let mz = 0.25 * (corners[0].1 + corners[1].1 + corners[2].1 + corners[3].1);
    let y_avg = 0.25 * (ys[0] + ys[1] + ys[2] + ys[3]);
    if let Some(y_mid) = bh.upper_road_y(mx, mz) {
        let dh = (y_mid - y_avg).clamp(0.0, 0.08);
        if dh > 0.001 {
            for p in &mut pts {
                p[1] += dh + 0.004;
            }
        }
    }
    let mut sem = VertexSemantics::default();
    sem.surface_kind = surface_kind as u8;
    sem.flags = flags;
    push_sem_quad(m, key, Layer::Marking, pts, rgb, [0.0, 1.0, 1.0, 0.0], uvs, sem, None);
}

// ---------------------------------------------------------------------------
// Main per-tile detail pass (runs on the ~6 Fillmore-Geary corridor tiles)
// ---------------------------------------------------------------------------

/// Apply Fillmore Bridge & Geary Blvd corridor detail to a built tile mesh
/// (invoked in BOTH `default_tile_mesh` / `--play-look` AND `streetscape_native_tile_mesh`).
pub(crate) fn apply_tile_detail(world: &StreetWorld, key: (i32, i32), m: &mut TileMesh) {
    if !active(&world.o) || !tile_intersects_corridor(key) || m.positions.is_empty() {
        return;
    }
    let dims = CorridorDims::get(&world.o);
    ensure_semantics(m);

    // 1. Retint corridor carriageways to unified dark-charcoal weathered `asphalt_04` (`#3a3e44`)
    //    and apply SFMTA colored curbs (`CaStandards` `curb-colors` + `sem_flags` bits 13..=15).
    apply_asphalt_and_curb_colors(world, m);

    // Build fast triangle height sampler over the tile's drawn carriageways.
    let road = RoadSampler::from_mesh(m);
    let bh = BridgeHeights::new(world, &road);
    let lift = world.o.marking_lift.max(0.008);
    let jlift = world.o.junction_paint_lift.max(0.010);

    // 2. North & South Fillmore Bridge intersection mouth transition caps (0 mm step at lz = ±12.80).
    emit_bridge_mouth_transitions(m, key, &bh);

    // 3. Fillmore Bridge dark-charcoal running-bond brick sidewalks & flush crimson bus curbs.
    emit_bridge_sidewalks(m, key, &bh, dims);

    // 4. Curved 4-corner pale scored-concrete aprons (R = 2.0 m / 3.048 m), flush yellow
    //    truncated-dome ADA curb ramps, and 6 aligned white continental zebra crosswalks.
    emit_four_corners_and_crosswalks(world, m, key, &bh, dims, jlift);

    // 5. SFMTA terracotta-red Geary Rapid `38/38R` bus lanes, mixing zones, pale poured-concrete
    //    bus pads, `"BUS ONLY"` stencils, and WB diagonal shoulder hatching.
    emit_geary_rapid_transit(m, key, &bh, dims, lift);

    // 6. Green Class II bike lanes & green intersection bike boxes on Webster (+146) & Steiner (-147),
    //    plus Class III bike sharrows on Fillmore St N & S approaches (zero in sunken trench).
    emit_corridor_bikeways(m, key, &bh, dims, lift, jlift);

    // 7. Crisp white `6.0 × 2.4 m` parallel parking stall T/L markings along legal SW Geary
    //    (outside The Fillmore) and SE Geary (Fillmore Center / Webster Tower) metered kerbs.
    emit_corridor_parking_stalls(world, m, key, &bh, dims, lift);
}

fn apply_asphalt_and_curb_colors(world: &StreetWorld, m: &mut TileMesh) {
    let curb_zones = collect_curb_zones(world);
    let curb_hit_r = 1.65 * eo_data::groundscale::scale();

    let mut vert_layer: Vec<Option<Layer>> = vec![None; m.positions.len()];
    for (ti, tri) in m.indices.chunks_exact(3).enumerate() {
        let layer = m.layers[ti];
        for &vi in tri {
            vert_layer[vi as usize] = Some(layer);
        }
    }

    for (vi, &pos) in m.positions.iter().enumerate() {
        let Some(layer) = vert_layer[vi] else { continue };
        let [lx, lz] = local_of(pos[0] as f64, pos[2] as f64);
        if !in_corridor_local(lx, lz) {
            continue;
        }
        match layer {
            Layer::Carriageway => {
                // Darken carriageway cleanly to dark-charcoal `asphalt_04` (`#3a3e44`) across
                // intersections, frontages, and sunken Geary trench (leaving Steiner/Webster edge blend smooth).
                if (-162.0..=172.0).contains(&lx) && lz.abs() <= 52.0 {
                    let k = m.kerb.get(vi).copied().unwrap_or(-1.0);
                    let col = if (0.0..=0.45).contains(&k) {
                        // Preserve subtle gutter-pan contrast along curb flowlines.
                        [52, 56, 62]
                    } else {
                        DARK_ASPHALT_RGB
                    };
                    m.colors[vi] = rgba(col);
                }
            }
            Layer::CurbFace | Layer::CurbTop => {
                // Match against meter-driven SFMTA curb zones & bus stops.
                if let Some(zone) = curb_zones.iter().find(|z| z.contains(pos[0] as f64, pos[2] as f64, curb_hit_r)) {
                    m.colors[vi] = rgba(zone.rgb);
                    m.semantics[vi].flags =
                        (m.semantics[vi].flags & !sem_flags::CURB_COLOR_MASK) | zone.flags;
                }
            }
            _ => {}
        }
    }
}

/// True when `(lx, lz)` lies inside (or on the curb boundary of) one of the 4 curved
/// Fillmore Bridge corner aprons (`|lz| ∈ [12.80, 14.00]`, quarter-ellipse nose `r_x = 1.80, r_z = 1.20`).
fn inside_bridge_corner_apron(lx: f64, lz: f64) -> bool {
    let az = lz.abs();
    if !(12.75..=14.04).contains(&az) {
        return false;
    }
    let (x_out, x_in, sx) = if lx < 0.0 {
        (BRIDGE_WEST_WALK_OUTER_X, BRIDGE_WEST_CURB_X, 1.0_f64)
    } else {
        (BRIDGE_EAST_WALK_OUTER_X, BRIDGE_EAST_CURB_X, -1.0_f64)
    };
    let (x_lo, x_hi) = (x_out.min(x_in), x_out.max(x_in));
    if lx < x_lo - 0.04 || lx > x_hi + 0.04 {
        return false;
    }
    let r_x = 1.80_f64;
    let r_z = 1.20_f64;
    let cx = x_in - sx * r_x;
    // Flat portion between `x_out` and `cx` extends all the way to `az = 14.00`.
    if (sx > 0.0 && lx <= cx) || (sx < 0.0 && lx >= cx) {
        return true;
    }
    // Rounded quarter-ellipse nose between `cx` and `x_in`: `(dx/r_x)^2 + (dz/r_z)^2 <= 1`.
    let dx = (lx - cx) / r_x;
    let dz = (az - BRIDGE_HALF_Z) / r_z;
    dx * dx + dz * dz <= 1.02
}

/// Bridge-to-intersection flush dark-charcoal asphalt transition caps at `lz = ±12.80 m`
/// spanning the full unified `13.80 m` bridge roadway (`lx ∈ [-7.40, +6.40]`) plus the
/// curved-apron roadway pockets (`[-9.40, +8.40]`) so there is zero 40 cm mouth drop, zero
/// gap on the West edge, and zero protruding pre-widening concrete apron tabs at the NE/NW/SW/SE corners.
fn emit_bridge_mouth_transitions(m: &mut TileMesh, key: (i32, i32), bh: &BridgeHeights) {
    // Suppress any pre-existing pre-widening `eo-street` Sidewalk/CurbTop/CurbFace/Verge triangles
    // that protrude outside our 4 curved bridge-head aprons into the intersection roadway mouth
    // (fixes the pale triangular tab poking past the NE curved curb edge in `01_bridge_overview_day`).
    let mut suppress_vert = vec![false; m.positions.len()];
    for (ti, tri) in m.indices.chunks_exact(3).enumerate() {
        if !matches!(
            m.layers[ti],
            Layer::Sidewalk | Layer::CurbTop | Layer::CurbFace | Layer::Verge
        ) {
            continue;
        }
        let cx = (m.positions[tri[0] as usize][0]
            + m.positions[tri[1] as usize][0]
            + m.positions[tri[2] as usize][0]) as f64
            / 3.0;
        let cz = (m.positions[tri[0] as usize][2]
            + m.positions[tri[1] as usize][2]
            + m.positions[tri[2] as usize][2]) as f64
            / 3.0;
        let [lx, lz] = local_of(cx, cz);
        let in_bridge_walk_legacy = lz.abs() <= 14.20
            && (((BRIDGE_WEST_WALK_OUTER_X - 0.85..=BRIDGE_WEST_CURB_X + 0.35).contains(&lx))
                || ((BRIDGE_EAST_CURB_X - 0.35..=BRIDGE_EAST_WALK_OUTER_X + 0.85).contains(&lx)));
        let in_mouth_tab = (BRIDGE_WEST_CURB_X - 2.2..=BRIDGE_EAST_CURB_X + 2.2).contains(&lx)
            && (12.70..=14.45).contains(&lz.abs())
            && !inside_bridge_corner_apron(lx, lz);
        if in_bridge_walk_legacy || in_mouth_tab {
            for &vi in tri {
                let p = m.positions[vi as usize];
                if (p[1] as f64) < 35.0 {
                    continue;
                }
                let [vlx, vlz] = local_of(p[0] as f64, p[2] as f64);
                let v_walk = vlz.abs() <= 14.30
                    && (((BRIDGE_WEST_WALK_OUTER_X - 1.0..=BRIDGE_WEST_CURB_X + 0.45).contains(&vlx))
                        || ((BRIDGE_EAST_CURB_X - 0.45..=BRIDGE_EAST_WALK_OUTER_X + 1.0).contains(&vlx)));
                let v_mouth = (BRIDGE_WEST_CURB_X - 2.4..=BRIDGE_EAST_CURB_X + 2.4).contains(&vlx)
                    && (12.65..=14.55).contains(&vlz.abs())
                    && !inside_bridge_corner_apron(vlx, vlz);
                if v_walk || v_mouth {
                    suppress_vert[vi as usize] = true;
                }
            }
        }
    }
    for (vi, &drop) in suppress_vert.iter().enumerate() {
        if drop {
            m.positions[vi][1] -= 0.35;
            m.colors[vi] = rgba(DARK_ASPHALT_RGB);
        }
    }

    let mut sem = VertexSemantics::default();
    sem.surface_kind = SurfaceKind::Asphalt as u8;
    sem.flags = sem_flags::JUNCTION;
    let x_min = BRIDGE_WEST_CURB_X - 2.0; // -9.40 (tucks cleanly beneath West curved apron!)
    let x_max = BRIDGE_EAST_CURB_X + 2.0; // +8.40 (tucks cleanly beneath East curved apron!)
    let nx = 12usize;
    for &(lz_joint, lz_inter) in &[(-BRIDGE_HALF_Z, -14.40_f64), (BRIDGE_HALF_Z, 14.40_f64)] {
        let (za, zb) = (lz_joint.min(lz_inter), lz_joint.max(lz_inter));
        for ix in 0..nx {
            let x0 = x_min + (x_max - x_min) * ix as f64 / nx as f64;
            let x1 = x_min + (x_max - x_min) * (ix + 1) as f64 / nx as f64;
            // Anchor the `lz_joint` edge directly to `BridgeDeckProfile` (`0.0 mm` vertical step!)
            // and the `lz_inter` edge to the North/South intersection asphalt.
            let y_j0 = bh.deck_y(x0, lz_joint);
            let y_j1 = bh.deck_y(x1, lz_joint);
            let y_i0 = bh.upper_road_y(x0, lz_inter).unwrap_or(y_j0);
            let y_i1 = bh.upper_road_y(x1, lz_inter).unwrap_or(y_j1);
            let (ya0, ya1, yb0, yb1) = if lz_joint < lz_inter {
                (y_j0, y_j1, y_i0, y_i1)
            } else {
                (y_i0, y_i1, y_j0, y_j1)
            };
            let p00 = world_of(x0, za);
            let p10 = world_of(x1, za);
            let p11 = world_of(x1, zb);
            let p01 = world_of(x0, zb);
            push_sem_quad(
                m,
                key,
                Layer::Carriageway,
                [
                    [p00[0], ya0, p00[1]],
                    [p10[0], ya1, p10[1]],
                    [p11[0], yb1, p11[1]],
                    [p01[0], yb0, p01[1]],
                ],
                DARK_ASPHALT_RGB,
                [1.0, 1.0, 1.0, 1.0],
                [
                    [x0 as f32, za as f32],
                    [x1 as f32, za as f32],
                    [x1 as f32, zb as f32],
                    [x0 as f32, zb as f32],
                ],
                sem,
                None,
            );
        }
    }
}

/// Emit Fillmore Bridge's West (`lx ∈ [-12.20, -7.40]`) and East (`lx ∈ [+6.40, +11.20]`)
/// 4.80 m dark-charcoal running-bond interlocking brick sidewalks (`PavingMaterial::BrickRunningBond`,
/// `#5c5d5a`, `sem_flags::DARK_PAVER | ELEVATED`, `uv = [lz_m, lx_m]`) and flush crimson
/// `BUS STOP - TOWAWAY` curbs (`curb-height-sf-standard = 0.152 m`) docked with `0.0 mm` gap
/// to the `eo-structures` concrete bridge deck.
fn emit_bridge_sidewalks(m: &mut TileMesh, key: (i32, i32), bh: &BridgeHeights, dims: &CorridorDims) {
    let curb_h = dims.curb_h;
    let curb_w = 0.20_f64; // crisp 20 cm flush granite/concrete curb band
    let walk_slope = 0.015_f64; // 1.5% ADA sidewalk cross-slope away from curb
    let nz = 16usize;
    let (ax, _) = axes();

    // Side config: (is_west, curb_road_x, curb_back_x, walk_outer_x, face_normal_2d)
    let sides = [
        (true, BRIDGE_WEST_CURB_X, BRIDGE_WEST_CURB_X - curb_w, BRIDGE_WEST_WALK_OUTER_X, [ax[0], ax[1]]),
        (false, BRIDGE_EAST_CURB_X, BRIDGE_EAST_CURB_X + curb_w, BRIDGE_EAST_WALK_OUTER_X, [-ax[0], -ax[1]]),
    ];

    for (is_west, x_road, x_curb_back, x_outer, face_ref) in sides {
        let walk_w = (x_outer - x_curb_back).abs();
        let outer_rise = walk_slope * walk_w;

        for iz in 0..nz {
            let z0 = -BRIDGE_HALF_Z + (2.0 * BRIDGE_HALF_Z) * iz as f64 / nz as f64;
            let z1 = -BRIDGE_HALF_Z + (2.0 * BRIDGE_HALF_Z) * (iz + 1) as f64 / nz as f64;
            let z_mid = 0.5 * (z0 + z1);
            let ys0 = bh.at_lz(z0);
            let ys1 = bh.at_lz(z1);
            let y_deck0 = if is_west { ys0[0] } else { ys0[1] };
            let y_deck1 = if is_west { ys1[0] } else { ys1[1] };

            let is_bus_curb = (-10.50..=11.20).contains(&z_mid);
            let (curb_rgb, curb_flags) = if is_bus_curb {
                (CURB_RED_RGB, sem_flags::RED_CURB | sem_flags::BUS_STOP | sem_flags::CURB_COLOR_RED | sem_flags::ELEVATED)
            } else {
                (CURB_GREY_RGB, sem_flags::ELEVATED)
            };

            // 1. Vertical CurbFace along roadway edge `x_road`, from `y_deck - 0.03` to `y_deck + curb_h`.
            let pr0 = world_of(x_road, z0);
            let pr1 = world_of(x_road, z1);
            let mut face_sem = VertexSemantics::default();
            face_sem.surface_kind = SurfaceKind::CurbFace as u8;
            face_sem.flags = curb_flags;
            let face_pts = if is_west {
                [
                    [pr0[0], y_deck0 - 0.03, pr0[1]],
                    [pr1[0], y_deck1 - 0.03, pr1[1]],
                    [pr1[0], y_deck1 + curb_h, pr1[1]],
                    [pr0[0], y_deck0 + curb_h, pr0[1]],
                ]
            } else {
                [
                    [pr1[0], y_deck1 - 0.03, pr1[1]],
                    [pr0[0], y_deck0 - 0.03, pr0[1]],
                    [pr0[0], y_deck0 + curb_h, pr0[1]],
                    [pr1[0], y_deck1 + curb_h, pr1[1]],
                ]
            };
            push_sem_quad(
                m,
                key,
                Layer::CurbFace,
                face_pts,
                curb_rgb,
                [0.0, 0.0, curb_h as f32, curb_h as f32],
                [
                    [z0 as f32, 0.0],
                    [z1 as f32, 0.0],
                    [z1 as f32, curb_h as f32],
                    [z0 as f32, curb_h as f32],
                ],
                face_sem,
                Some(face_ref),
            );

            // 2. Flush CurbTop (`x_road` .. `x_curb_back`).
            let pb0 = world_of(x_curb_back, z0);
            let pb1 = world_of(x_curb_back, z1);
            let mut top_sem = VertexSemantics::default();
            top_sem.surface_kind = SurfaceKind::CurbTop as u8;
            top_sem.flags = curb_flags;
            push_sem_quad(
                m,
                key,
                Layer::CurbTop,
                [
                    [pr0[0], y_deck0 + curb_h, pr0[1]],
                    [pr1[0], y_deck1 + curb_h, pr1[1]],
                    [pb1[0], y_deck1 + curb_h, pb1[1]],
                    [pb0[0], y_deck0 + curb_h, pb0[1]],
                ],
                curb_rgb,
                [0.0, 0.0, curb_w as f32, curb_w as f32],
                [
                    [z0 as f32, x_road as f32],
                    [z1 as f32, x_road as f32],
                    [z1 as f32, x_curb_back as f32],
                    [z0 as f32, x_curb_back as f32],
                ],
                top_sem,
                None,
            );

            // 3. Dark-charcoal running-bond brick sidewalk (`x_curb_back` .. `x_outer`, 4.60 m).
            let po0 = world_of(x_outer, z0);
            let po1 = world_of(x_outer, z1);
            let mut brick_sem = VertexSemantics::default();
            brick_sem.surface_kind = SurfaceKind::Sidewalk as u8;
            brick_sem.material_id = packed_paving(PavingMaterial::BrickRunningBond);
            brick_sem.flags = sem_flags::DARK_PAVER | sem_flags::ELEVATED;
            push_sem_quad(
                m,
                key,
                Layer::Sidewalk,
                [
                    [pb0[0], y_deck0 + curb_h, pb0[1]],
                    [pb1[0], y_deck1 + curb_h, pb1[1]],
                    [po1[0], y_deck1 + curb_h + outer_rise, po1[1]],
                    [po0[0], y_deck0 + curb_h + outer_rise, po0[1]],
                ],
                DARK_BRICK_PAVER_RGB,
                [curb_w as f32, curb_w as f32, (curb_w + walk_w) as f32, (curb_w + walk_w) as f32],
                [
                    [z0 as f32, x_curb_back as f32],
                    [z1 as f32, x_curb_back as f32],
                    [z1 as f32, x_outer as f32],
                    [z0 as f32, x_outer as f32],
                ],
                brick_sem,
                None,
            );

            // 4. Outer bridge sidewalk apron skirt (`x_outer`, dropping 0.45 m below deck so zero daylight slit).
            let out_ref = [-face_ref[0], -face_ref[1]];
            let mut skirt_sem = VertexSemantics::default();
            skirt_sem.surface_kind = SurfaceKind::CurbFace as u8;
            skirt_sem.flags = sem_flags::ELEVATED;
            push_sem_quad(
                m,
                key,
                Layer::CurbFace,
                [
                    [po0[0], y_deck0 - 0.45, po0[1]],
                    [po1[0], y_deck1 - 0.45, po1[1]],
                    [po1[0], y_deck1 + curb_h + outer_rise, po1[1]],
                    [po0[0], y_deck0 + curb_h + outer_rise, po0[1]],
                ],
                CURB_GREY_RGB,
                [0.0, 0.0, 0.6, 0.6],
                [
                    [z0 as f32, 0.0],
                    [z1 as f32, 0.0],
                    [z1 as f32, 0.6],
                    [z0 as f32, 0.6],
                ],
                skirt_sem,
                Some(out_ref),
            );
        }
    }
}

/// Emit the 4 curved pale scored-concrete bridge-head corner aprons (`r_x = 1.80 m, r_z = 1.20 m`),
/// 4 flush Federal Yellow truncated-dome ADA curb ramps seated strictly *inside* those 4 bridge-head
/// aprons (`detectable-warning-size.depthMin = 0.914 m`, never duplicating or protruding past outer
/// storefront corners that `eo-street` already ramps cleanly), and 6 aligned white continental zebra
/// crosswalks + white stop bars at Fillmore×Geary.
fn emit_four_corners_and_crosswalks(
    world: &StreetWorld,
    m: &mut TileMesh,
    key: (i32, i32),
    bh: &BridgeHeights,
    dims: &CorridorDims,
    jlift: f64,
) {
    let curb_h = dims.curb_h;
    let tactile_d = dims.tactile_depth; // 0.914 m
    let cw_rgb = crate::material::StreetMaterial::get().tint("crosswalk");
    let white_rgb = crate::material::StreetMaterial::get().tint("markingWhite");

    // --- A. 4 Curved Pale Scored-Concrete Bridge-Head Corner Aprons (NW, NE, SW, SE) ---
    // Each apron connects the dark-brick bridge sidewalk at `lz = ±12.80 m` smoothly to the
    // Geary frontage curb at `lz = ±14.00 m`, with a quarter-ellipse rounded nose facing the
    // Fillmore×Geary intersection, trimmed strictly flush to the curb face (zero overhang tabs).
    let mut apron_sem = VertexSemantics::default();
    apron_sem.surface_kind = SurfaceKind::Sidewalk as u8;
    apron_sem.material_id = packed_paving(PavingMaterial::ConcreteBroom);

    let mut curb_sem = VertexSemantics::default();
    curb_sem.surface_kind = SurfaceKind::CurbFace as u8;

    let mut ramp_sem = VertexSemantics::default();
    ramp_sem.surface_kind = SurfaceKind::CurbRamp as u8;
    ramp_sem.flags = sem_flags::TACTILE_DOME | sem_flags::CROSSWALK;

    let corners = [
        // (is_west, is_north, x_outer, x_inner_curb, z_brick, z_frontage_curb, ramp_center_x)
        (true, true, BRIDGE_WEST_WALK_OUTER_X, BRIDGE_WEST_CURB_X, -BRIDGE_HALF_Z, -14.00_f64, -10.30_f64),
        (false, true, BRIDGE_EAST_WALK_OUTER_X, BRIDGE_EAST_CURB_X, -BRIDGE_HALF_Z, -14.00_f64, 9.40_f64),
        (true, false, BRIDGE_WEST_WALK_OUTER_X, BRIDGE_WEST_CURB_X, BRIDGE_HALF_Z, 14.00_f64, -10.30_f64),
        (false, false, BRIDGE_EAST_WALK_OUTER_X, BRIDGE_EAST_CURB_X, BRIDGE_HALF_Z, 14.00_f64, 9.40_f64),
    ];

    let ramp_half_w = 0.85_f64; // 1.70 m wide ADA ramp strictly inside flat [x_out, cx] curb span

    for (is_west, is_north, x_out, x_in, z_brick, z_front, ramp_cx) in corners {
        let ys = bh.at_lz(z_brick);
        let y_road = if is_west { ys[0] } else { ys[1] };
        let y_walk = y_road + curb_h;
        let sx = if is_west { 1.0 } else { -1.0 }; // inward toward bridge roadway
        let sz = if is_north { -1.0 } else { 1.0 }; // outward toward Geary frontage
        let r_x = 1.80_f64;
        let r_z = (z_front - z_brick).abs(); // 1.20 m
        // Pivot of the quarter-ellipse rounded bridge nose:
        let cx = x_in - sx * r_x;
        let cz = z_brick;
        let anchor_w = world_of(x_out, z_brick);
        let anchor_pt = [anchor_w[0], y_walk, anchor_w[1]];

        // Build curved outer boundary points from (x_out, z_front) -> (cx, z_front) -> arc -> (x_in, z_brick).
        let arc_steps = 8usize;
        let mut ring: Vec<(f64, f64)> = Vec::with_capacity(arc_steps + 3);
        ring.push((x_out, z_front));
        ring.push((cx, z_front));
        for k in 1..=arc_steps {
            let theta = std::f64::consts::FRAC_PI_2 * k as f64 / arc_steps as f64;
            let px = cx + sx * r_x * theta.sin();
            let pz = cz + sz * r_z * theta.cos();
            ring.push((px, pz));
        }
        // Fan triangles from `(x_out, z_brick)` across the curved apron top + vertical curb face along `ring`.
        for w in ring.windows(2) {
            let (a, b) = (w[0], w[1]);
            let wa = world_of(a.0, a.1);
            let wb = world_of(b.0, b.1);
            let pa = [wa[0], y_walk, wa[1]];
            let pb = [wb[0], y_walk, wb[1]];
            push_sem_tri(
                m,
                key,
                Layer::Sidewalk,
                [anchor_pt, pa, pb],
                CORNER_APRON_CONCRETE_RGB,
                [0.5, 0.5, 0.5],
                [
                    [z_brick as f32, x_out as f32],
                    [a.1 as f32, a.0 as f32],
                    [b.1 as f32, b.0 as f32],
                ],
                apron_sem,
            );
            // Vertical curved concrete curb return down cleanly into road grade.
            let y_ra = bh.upper_road_y(a.0, a.1).unwrap_or(y_road);
            let y_rb = bh.upper_road_y(b.0, b.1).unwrap_or(y_road);
            let mid_x = 0.5 * (a.0 + b.0);
            let mid_z = 0.5 * (a.1 + b.1);
            let (ax, az) = axes();
            let out_lx = mid_x - cx;
            let out_lz = mid_z - cz;
            let out_w = [ax[0] * out_lx + az[0] * out_lz, ax[1] * out_lx + az[1] * out_lz];
            push_sem_quad(
                m,
                key,
                Layer::CurbFace,
                [
                    [wa[0], y_ra - 0.05, wa[1]],
                    [wb[0], y_rb - 0.05, wb[1]],
                    [wb[0], y_walk, wb[1]],
                    [wa[0], y_walk, wa[1]],
                ],
                CURB_GREY_RGB,
                [0.0, 0.0, curb_h as f32, curb_h as f32],
                [
                    [a.0 as f32, 0.0],
                    [b.0 as f32, 0.0],
                    [b.0 as f32, curb_h as f32],
                    [a.0 as f32, curb_h as f32],
                ],
                curb_sem,
                Some(out_w),
            );
        }

        // Dressed 0.26 m concrete/granite header coping framing the brick pavers cleanly into the apron!
        let hdr_in = z_brick - sz * 0.26;
        let (hx0, hx1) = (x_out.min(x_in), x_out.max(x_in));
        let (hz0, hz1) = (hdr_in.min(z_brick), hdr_in.max(z_brick));
        let hw0 = world_of(hx0, hz0);
        let hw1 = world_of(hx1, hz0);
        let hw2 = world_of(hx1, hz1);
        let hw3 = world_of(hx0, hz1);
        push_sem_quad(
            m,
            key,
            Layer::Sidewalk,
            [
                [hw0[0], y_walk + 0.002, hw0[1]],
                [hw1[0], y_walk + 0.002, hw1[1]],
                [hw2[0], y_walk + 0.002, hw2[1]],
                [hw3[0], y_walk + 0.002, hw3[1]],
            ],
            BRIDGE_HEADER_CONCRETE_RGB,
            [0.5, 0.5, 0.5, 0.5],
            [
                [hz0 as f32, hx0 as f32],
                [hz0 as f32, hx1 as f32],
                [hz1 as f32, hx1 as f32],
                [hz1 as f32, hx0 as f32],
            ],
            apron_sem,
            None,
        );

        // Flush Federal Yellow truncated-dome ADA detectable-warning pad seated STRICTLY inside
        // this bridge-head apron (`z_lip` 6 cm behind `z_front`, extending `tactile_d = 0.914 m`
        // inward toward `z_brick`, well within the flat `[x_out, cx]` segment!).
        let flat_lo = x_out.min(cx) + 0.10;
        let flat_hi = x_out.max(cx) - 0.10;
        let rx0 = (ramp_cx - ramp_half_w).clamp(flat_lo, flat_hi);
        let rx1 = (ramp_cx + ramp_half_w).clamp(flat_lo, flat_hi);
        let inward_z = -sz; // toward bridge center (`+1` on North aprons, `-1` on South aprons)
        let z_lip = z_front + inward_z * 0.08;
        let z_back = z_front + inward_z * (0.08 + tactile_d).min(r_z - 0.12);
        let y_pad_lip = y_walk + 0.006;
        let y_pad_back = y_walk + 0.010;
        let w0 = world_of(rx0, z_lip);
        let w1 = world_of(rx1, z_lip);
        let w2 = world_of(rx1, z_back);
        let w3 = world_of(rx0, z_back);
        push_sem_quad(
            m,
            key,
            Layer::Ramp,
            [
                [w0[0], y_pad_lip, w0[1]],
                [w1[0], y_pad_lip, w1[1]],
                [w2[0], y_pad_back, w2[1]],
                [w3[0], y_pad_back, w3[1]],
            ],
            ADA_TACTILE_YELLOW_RGB,
            [0.0, 0.0, tactile_d as f32, tactile_d as f32],
            [
                [0.0, 0.0],
                [(rx1 - rx0) as f32, 0.0],
                [(rx1 - rx0) as f32, tactile_d as f32],
                [0.0, tactile_d as f32],
            ],
            ramp_sem,
            None,
        );
    }

    // --- B. 6 Aligned White Continental Zebra Crosswalks at Fillmore×Geary ---
    // Exact bar width & pitch from `StreetOptions` (sourced from `crosswalk-continental-bars`).
    // Outer storefront corners ALREADY have crisp native `eo-street` curved sidewalks & ADA ramps:
    // never duplicate hardcoded outer-corner ramps or overlay triangles over them!
    let bar_w = world.o.crossing_stripe_width;
    let bar_pitch = world.o.crossing_stripe_pitch;
    let band_d = world.o.crosswalk_band_depth.max(3.0);
    let inset = world.o.crosswalk_edge_inset;
    let stop_w = world.o.stop_bar_depth;

    let mut emit_crosswalk =
        |along_x: bool, span_lo: f64, span_hi: f64, center_perp: f64, stop_bar_perp: Option<f64>| {
            let half_b = 0.5 * band_d;
            let a = span_lo + inset;
            let b = span_hi - inset;
            let len = b - a;
            if len < bar_w {
                return;
            }
            let n_bars = (((len - bar_w) / bar_pitch).floor() as usize + 1).max(3);
            let actual_span = (n_bars - 1) as f64 * bar_pitch + bar_w;
            let start = 0.5 * (a + b) - 0.5 * actual_span;

            for bi in 0..n_bars {
                let s0 = start + bi as f64 * bar_pitch;
                let s1 = s0 + bar_w;
                if along_x {
                    emit_road_rect(
                        m,
                        key,
                        bh,
                        s0,
                        s1,
                        center_perp - half_b,
                        center_perp + half_b,
                        1.5,
                        jlift,
                        cw_rgb,
                        SurfaceKind::Marking,
                        sem_flags::CROSSWALK,
                    );
                } else {
                    emit_road_rect(
                        m,
                        key,
                        bh,
                        center_perp - half_b,
                        center_perp + half_b,
                        s0,
                        s1,
                        1.5,
                        jlift,
                        cw_rgb,
                        SurfaceKind::Marking,
                        sem_flags::CROSSWALK,
                    );
                }
            }

            if let Some(sb) = stop_bar_perp {
                if along_x {
                    emit_road_rect(
                        m,
                        key,
                        bh,
                        span_lo + 0.4,
                        span_hi - 0.4,
                        sb - 0.5 * stop_w,
                        sb + 0.5 * stop_w,
                        2.0,
                        jlift,
                        white_rgb,
                        SurfaceKind::Marking,
                        sem_flags::JUNCTION,
                    );
                } else {
                    emit_road_rect(
                        m,
                        key,
                        bh,
                        sb - 0.5 * stop_w,
                        sb + 0.5 * stop_w,
                        span_lo + 0.4,
                        span_hi - 0.4,
                        2.0,
                        jlift,
                        white_rgb,
                        SurfaceKind::Marking,
                        sem_flags::JUNCTION,
                    );
                }
            }
        };

    // 1. NW Geary WB frontage crosswalk (`lx = -10.30`, aligned with West bridge sidewalk & NW apron ramp).
    emit_crosswalk(false, -20.00, -14.25, -10.30, None);
    // 2. NE Geary WB frontage crosswalk (`lx = +9.40`, aligned with East bridge sidewalk & NE apron ramp).
    emit_crosswalk(false, -20.05, -14.25, 9.40, Some(12.20));
    // 3. SW Geary EB frontage crosswalk (`lx = -10.30`, aligned with West bridge sidewalk & SW apron ramp).
    emit_crosswalk(false, 14.25, 21.55, -10.30, Some(-13.10));
    // 4. SE Geary EB frontage crosswalk (`lx = +9.40`, aligned with East bridge sidewalk & SE apron ramp).
    emit_crosswalk(false, 14.25, 20.05, 9.40, None);
    // 5. Fillmore North crosswalk (`lz = -23.80`, matching surveyed `1392188647` at `-23.82`).
    emit_crosswalk(true, -5.35, 5.35, -23.80, Some(-26.40));
    // 6. Fillmore South crosswalk (`lz = +24.50`, matching surveyed `1392188648` at `+24.50`).
    emit_crosswalk(true, -4.15, 4.15, 24.50, Some(27.10));
}

/// Emit SFMTA terracotta-red Geary Rapid `38/38R` transit-only bus lanes (`#a8443e`),
/// red/white mixing zones, pale poured-concrete bus pads (`#c4c2ba`), white `"BUS ONLY"`
/// stencils, and WB Geary white diagonal shoulder hatching.
///
/// Lane edges follow each frontage's surveyed polyline centerline and half-width (`StreetWorld::plan`)
/// with automatic inward carriageway clamping (`clamp_road_z`) so NW and SE bus lanes & concrete
/// pads render 100% continuously with crisp curb-hugging edges.
fn emit_geary_rapid_transit(
    m: &mut TileMesh,
    key: (i32, i32),
    bh: &BridgeHeights,
    dims: &CorridorDims,
    lift: f64,
) {
    let white = crate::material::StreetMaterial::get().tint("markingWhite");
    let line_w = dims.wide_line_w; // 0.152 m (6 in transit-lane stripe)
    let word_h = dims.word_h; // 1.829 m (`word-marking-height.guidanceMin`)
    let chev_w = dims.chevron_w * 0.65; // crisp diagonal shoulder hatching bar

    // Surveyed North Geary WB bus-lane bounds `(z_inside, z_north_curb, z_lane_divider)` at `lx`.
    let north_bus_bounds = |lx: f64| -> Option<(f64, f64, f64)> {
        let ways: &[&str] = if lx < 0.0 {
            &[NW_GEARY_FRONTAGE_WAY]
        } else {
            &[NE_GEARY_FRONTAGE_WAY]
        };
        let (zc, half) = bh.frontage_center_and_half(ways, lx)?;
        let z_curb = zc - (half - 0.06);
        let z_div = zc;
        Some((0.5 * (z_curb + z_div), z_curb, z_div))
    };
    let north_line_bounds = |lx: f64| -> Option<(f64, f64, f64)> {
        let (zi, _, z_div) = north_bus_bounds(lx)?;
        Some((zi, z_div - 0.5 * line_w, z_div + 0.5 * line_w))
    };

    // --- A. North WB Geary Rapid `38/38R` Bus Lane (NW `[-136, -13.5]` + NE `[+13.5, +135]`) ---
    // Solid terracotta-red transit-only segments:
    //   West of NW bus pad: [-122.0, -44.0]
    //   Between NW bus pad & Fillmore: [-19.0, -13.5]
    //   East of Fillmore mixing zone: [+28.0, +135.0]
    for &(x0, x1) in &[(-122.0_f64, -44.0_f64), (-19.0, -13.5), (28.0, 135.0)] {
        emit_road_strip(
            m,
            key,
            bh,
            x0,
            x1,
            1.4,
            lift + 0.004,
            BUS_LANE_RED_RGB,
            SurfaceKind::Marking,
            sem_flags::BUS_STOP | sem_flags::NO_PARK_ZONE,
            north_bus_bounds,
        );
        emit_road_strip(
            m,
            key,
            bh,
            x0,
            x1,
            1.4,
            lift + 0.006,
            white,
            SurfaceKind::Marking,
            0,
            north_line_bounds,
        );
    }

    // Red/white right-turn mixing zones (`[-136.0, -122.0]` & `[+13.5, +28.0]`):
    // Alternating red pavement blocks + dashed white lane border.
    for &(x0, x1) in &[(-136.0_f64, -122.0_f64), (13.5, 28.0)] {
        let mut x = x0;
        let dash = 1.60_f64;
        let gap = 1.40_f64;
        while x < x1 - 0.2 {
            let xe = (x + dash).min(x1);
            emit_road_strip(
                m,
                key,
                bh,
                x,
                xe,
                2.0,
                lift,
                BUS_LANE_RED_RGB,
                SurfaceKind::Marking,
                sem_flags::BUS_STOP,
                north_bus_bounds,
            );
            emit_road_strip(
                m,
                key,
                bh,
                x,
                xe,
                2.0,
                lift + 0.002,
                white,
                SurfaceKind::Marking,
                0,
                north_line_bounds,
            );
            x += dash + gap;
        }
    }

    // NW pale poured-concrete bus boarding pad (`lx ∈ [-44.0, -19.0]`, finely subdivided at `0.75 m`
    // + ridge-guarded so convex Geary grade crests like `lx = -33` never poke through!).
    emit_road_strip(
        m,
        key,
        bh,
        -44.0,
        -19.0,
        0.75,
        lift + 0.008,
        BUS_PAD_CONCRETE_RGB,
        SurfaceKind::Sidewalk,
        sem_flags::BUS_STOP | sem_flags::NO_PARK_ZONE,
        north_bus_bounds,
    );
    emit_road_strip(
        m,
        key,
        bh,
        -44.0,
        -19.0,
        1.0,
        lift + 0.011,
        white,
        SurfaceKind::Marking,
        0,
        north_line_bounds,
    );

    // White `"BUS ONLY"` stencils along WB North Geary Rapid lane (drivers travel West `-X`),
    // centered dynamically on the local bus-lane midline and clear of the `-73 m` side-street mouth.
    for &xc in &[-106.0_f64, -84.0, -31.5, 54.0, 92.0, 120.0] {
        let Some((_, z_lo, z_hi)) = north_bus_bounds(xc) else { continue };
        let z_mid = 0.5 * (z_lo + z_hi);
        let w_lift = if (-45.0..=-18.0).contains(&xc) { lift + 0.018 } else { lift + 0.008 };
        emit_horizontal_word(m, key, bh, "BUS", xc + 2.1, z_mid, word_h, true, w_lift, white);
        emit_horizontal_word(m, key, bh, "ONLY", xc - 2.1, z_mid, word_h, true, w_lift, white);
    }

    // --- B. SE EB Geary Rapid `38/38R` Bus Stop (`lx ∈ [+28.0, +64.0]`) ---
    let se_bus_bounds = |lx: f64| -> Option<(f64, f64, f64)> {
        let (zc, half) = bh.frontage_center_and_half(&[SE_GEARY_FRONTAGE_WAY], lx)?;
        let z_div = zc;
        let z_curb = zc + (half - 0.06);
        Some((0.5 * (z_div + z_curb), z_div, z_curb))
    };
    let se_line_bounds = |lx: f64| -> Option<(f64, f64, f64)> {
        let (zi, z_div, _) = se_bus_bounds(lx)?;
        Some((zi, z_div - 0.5 * line_w, z_div + 0.5 * line_w))
    };

    // Red approach & departure tapers `[+28, +38]` & `[+58, +64]`:
    for &(x0, x1) in &[(28.0_f64, 38.0_f64), (58.0, 64.0)] {
        emit_road_strip(
            m,
            key,
            bh,
            x0,
            x1,
            2.5,
            lift,
            BUS_LANE_RED_RGB,
            SurfaceKind::Marking,
            sem_flags::BUS_STOP | sem_flags::NO_PARK_ZONE,
            se_bus_bounds,
        );
    }
    // SE pale poured-concrete bus boarding pad `[+38, +58]` (`#c4c2ba`):
    emit_road_strip(
        m,
        key,
        bh,
        38.0,
        58.0,
        2.5,
        lift,
        BUS_PAD_CONCRETE_RGB,
        SurfaceKind::Sidewalk,
        sem_flags::BUS_STOP | sem_flags::NO_PARK_ZONE,
        se_bus_bounds,
    );
    // White northern border line along full SE bus stop `[+28, +64]`:
    emit_road_strip(
        m,
        key,
        bh,
        28.0,
        64.0,
        3.5,
        lift + 0.002,
        white,
        SurfaceKind::Marking,
        0,
        se_line_bounds,
    );
    // Eastbound `"BUS ONLY"` stencil centered on SE concrete bus pad (drivers travel East `+X`).
    if let Some((_, z_lo, z_hi)) = se_bus_bounds(48.0) {
        let se_mid = 0.5 * (z_lo + z_hi);
        emit_horizontal_word(m, key, bh, "BUS", 45.8, se_mid, word_h, false, lift + 0.003, white);
        emit_horizontal_word(m, key, bh, "ONLY", 50.2, se_mid, word_h, false, lift + 0.003, white);
    }

    // --- C. WB Geary White Diagonal Shoulder Hatching hugging trench-side south curb ---
    let north_hatch_bounds = |lx: f64| -> Option<(f64, f64, f64)> {
        let ways: &[&str] = if lx < 0.0 {
            &[NW_GEARY_FRONTAGE_WAY]
        } else {
            &[NE_GEARY_FRONTAGE_WAY]
        };
        let (zc, half) = bh.frontage_center_and_half(ways, lx)?;
        let z_hi = zc + (half - 0.06);
        let z_lo = z_hi - 0.68;
        Some((0.5 * (z_lo + z_hi), z_lo, z_hi))
    };
    let dx_bar = chev_w * std::f64::consts::SQRT_2;
    let pitch = 1.90_f64;
    for &(xa, xb) in &[(-66.0_f64, -15.5_f64), (15.5, 66.0)] {
        emit_road_strip(
            m,
            key,
            bh,
            xa,
            xb,
            1.25,
            lift + 0.006,
            white,
            SurfaceKind::Marking,
            0,
            |lx| {
                let (zi, z_lo, _) = north_hatch_bounds(lx)?;
                Some((zi, z_lo - 0.5 * dims.local_line_w, z_lo + 0.5 * dims.local_line_w))
            },
        );
        let mut x = xa;
        while x < xb - dx_bar {
            let Some((_, sh_lo_a, sh_hi_a)) = north_hatch_bounds(x) else {
                x += pitch;
                continue;
            };
            let x_top = (x + (sh_hi_a - sh_lo_a)).min(xb);
            let Some((_, _, sh_hi_b)) = north_hatch_bounds(x_top) else {
                x += pitch;
                continue;
            };
            let x_r = (x + dx_bar).min(xb);
            let x_tr = (x_top + dx_bar).min(xb);
            if x_top - x > 0.25 {
                emit_local_marking_quad(
                    m,
                    key,
                    bh,
                    [
                        (x, sh_lo_a),
                        (x_top, sh_hi_b),
                        (x_tr, sh_hi_b),
                        (x_r, sh_lo_a),
                    ],
                    lift,
                    white,
                    SurfaceKind::Marking,
                    0,
                );
            }
            x += pitch;
        }
    }
}

/// Emit crisp white `CaStandards`-backed parallel parking stall T/L markings (`6.0 × 2.4 m`)
/// along legal metered/loading stalls of SW Geary (outside The Fillmore & west) and SE Geary
/// (Fillmore Center & Webster Tower). Never emits stalls in the SE bus stop, North Geary red
/// bus lane, sunken trench, or Steiner/Webster green Class II bike lanes.
fn emit_corridor_parking_stalls(
    world: &StreetWorld,
    m: &mut TileMesh,
    key: (i32, i32),
    bh: &BridgeHeights,
    dims: &CorridorDims,
    lift: f64,
) {
    let Some(sd) = world.stall_dims else { return };
    let white = crate::material::StreetMaterial::get().tint("markingWhite");
    let line_w = dims.wide_line_w; // 0.152 m (`parking-space-markings` 6 in crisp stall line)
    let arm = (sd.arm * 2.0).max(0.60); // crisp visible 0.61 m T/L bar & stem
    let stall_lift = lift + 0.002;

    for (ei, sides) in world.kerb_stalls.iter().enumerate() {
        let e = &world.plan.entries[ei];
        let seg = &world.city.segments[e.road];
        if !is_south_geary_frontage_seg(seg) {
            continue;
        }
        for (k, side_sign) in [(0usize, 1.0_f64), (1, -1.0)] {
            if sides[k].is_empty() {
                continue;
            }
            let lane_w = world.parking_lane_width(ei, k);
            let line_u = side_sign * (e.half - lane_w);
            let to_local_pt = |s: f64, u: f64| -> (f64, f64) {
                let f = e.frame(s.clamp(0.0, e.length), false);
                let w = f.at(u);
                let l = local_of(w[0], w[1]);
                (l[0], l[1])
            };

            // Emit T-mark where two stalls join and L-mark at each stall run's ends.
            for mk in crate::kerb_stalls::marks(&sides[k]) {
                let (at, bar_s0, bar_s1) = match mk {
                    crate::kerb_stalls::Mark::T(s) => (s, s - arm, s + arm),
                    crate::kerb_stalls::Mark::L(s, dir) => (s, s.min(s + dir * arm), s.max(s + dir * arm)),
                };
                // Longitudinal bar along the parking-lane boundary (`2.4 m` from south curb).
                let b0 = to_local_pt(bar_s0, line_u - 0.5 * line_w);
                let b1 = to_local_pt(bar_s1, line_u - 0.5 * line_w);
                let b2 = to_local_pt(bar_s1, line_u + 0.5 * line_w);
                let b3 = to_local_pt(bar_s0, line_u + 0.5 * line_w);
                emit_local_marking_quad(
                    m,
                    key,
                    bh,
                    [b0, b1, b2, b3],
                    stall_lift,
                    white,
                    SurfaceKind::Marking,
                    0,
                );
                // Transverse stem pointing from the parking-lane boundary toward the south curb.
                let stem_u0 = line_u + side_sign * (0.5 * line_w);
                let stem_u1 = line_u + side_sign * (0.5 * line_w + arm);
                let t0 = to_local_pt(at - 0.5 * line_w, stem_u0);
                let t1 = to_local_pt(at + 0.5 * line_w, stem_u0);
                let t2 = to_local_pt(at + 0.5 * line_w, stem_u1);
                let t3 = to_local_pt(at - 0.5 * line_w, stem_u1);
                emit_local_marking_quad(
                    m,
                    key,
                    bh,
                    [t0, t1, t2, t3],
                    stall_lift,
                    white,
                    SurfaceKind::Marking,
                    0,
                );
            }
        }
    }
}

/// Emit green Class II bike lanes & green intersection bike boxes on Webster St (`+146..+158 m`)
/// and Steiner St (`-147 m`), plus Class III shared bike sharrows on Fillmore St N & S approaches
/// (`lz = ±30, ±44, ±58`). Strictly ZERO bikeways inside the sunken Geary trench.
fn emit_corridor_bikeways(
    m: &mut TileMesh,
    key: (i32, i32),
    bh: &BridgeHeights,
    dims: &CorridorDims,
    lift: f64,
    jlift: f64,
) {
    let green = dims.bike_green_rgb;
    let white = crate::material::StreetMaterial::get().tint("markingWhite");
    let lane_w = dims.bike_lane_w; // 1.524 m (`bike-lane-class-ii-width-adjacent-parking`)
    let line_w = dims.wide_line_w; // 0.152 m
    let sym_len = dims.bike_symbol_len; // 1.829 m (`bike-lane-symbol-size`)

    // 1. Steiner St (`x_nom ≈ -146.9`) & Webster St (`x_nom ≈ +146.4` SB / `+158.4` NB):
    //    Probe ACTUAL surveyed carriageway curb-to-curb `[x_west(lz), x_east(lz)]` every 2.0 m so
    //    green Class II bike lanes, white stripes, and bike boxes sit STRICTLY inside the real street
    //    curbs with ZERO sidewalk overlap or diagonal curb-ramp spikes!
    let emit_ns_strip = |m: &mut TileMesh,
                         z0: f64,
                         z1: f64,
                         step_m: f64,
                         y_lift: f64,
                         rgb: [u8; 3],
                         sk: SurfaceKind,
                         flags: u32,
                         x_bounds: &dyn Fn(f64) -> Option<(f64, f64)>| {
        let (za, zb) = (z0.min(z1), z0.max(z1));
        let nz = (((zb - za) / step_m).ceil() as usize).max(1);
        let mut sem = VertexSemantics::default();
        sem.surface_kind = sk as u8;
        sem.flags = flags;
        for iz in 0..nz {
            let s0 = za + (zb - za) * iz as f64 / nz as f64;
            let s1 = za + (zb - za) * (iz + 1) as f64 / nz as f64;
            let (Some((xa0, xb0)), Some((xa1, xb1))) = (x_bounds(s0), x_bounds(s1)) else { continue };
            if (xb0 - xa0).abs() < 0.04 || (xb1 - xa1).abs() < 0.04 {
                continue;
            }
            let Some(y00) = bh.upper_road_y(xa0, s0) else { continue };
            let Some(y10) = bh.upper_road_y(xb0, s0) else { continue };
            let Some(y11) = bh.upper_road_y(xb1, s1) else { continue };
            let Some(y01) = bh.upper_road_y(xa1, s1) else { continue };
            let p00 = world_of(xa0, s0);
            let p10 = world_of(xb0, s0);
            let p11 = world_of(xb1, s1);
            let p01 = world_of(xa1, s1);
            push_sem_quad(
                m,
                key,
                Layer::Marking,
                [
                    [p00[0], y00 + y_lift, p00[1]],
                    [p10[0], y10 + y_lift, p10[1]],
                    [p11[0], y11 + y_lift, p11[1]],
                    [p01[0], y01 + y_lift, p01[1]],
                ],
                rgb,
                [0.0, 1.0, 1.0, 0.0],
                [
                    [s0 as f32, xa0 as f32],
                    [s0 as f32, xb0 as f32],
                    [s1 as f32, xb1 as f32],
                    [s1 as f32, xa1 as f32],
                ],
                sem,
                None,
            );
        }
    };

    // (sb_seed_x, nb_seed_x, max_half, curb_margin):
    // Steiner is undivided (`-146.9`); Webster has split SB (`+146.4`) and NB (`+158.4`) carriageways
    // around its raised center median, so probing each carriageway independently keeps bike lanes &
    // boxes strictly inside real curbs and completely off both sidewalks and the median!
    for &(sb_seed, nb_seed, max_half, margin) in &[
        (-146.9_f64, -146.9_f64, 7.2_f64, 0.22_f64),
        (146.4_f64, 158.4_f64, 7.2_f64, 0.22_f64),
    ] {
        let divided = (nb_seed - sb_seed).abs() > 1.0;
        let sb_lane = |lz: f64| -> Option<(f64, f64)> {
            let (xw, xe) = bh.ns_carriageway_x_bounds(sb_seed, lz, max_half)?;
            let u0 = xw + margin;
            let limit = if divided { xe - margin } else { 0.5 * (xw + xe) - 0.35 };
            let u1 = (u0 + lane_w).min(limit);
            (u1 - u0 >= 0.85).then_some((u0, u1))
        };
        let nb_lane = |lz: f64| -> Option<(f64, f64)> {
            let (xw, xe) = bh.ns_carriageway_x_bounds(nb_seed, lz, max_half)?;
            let u1 = xe - margin;
            let limit = if divided { xw + margin } else { 0.5 * (xw + xe) + 0.35 };
            let u0 = (u1 - lane_w).max(limit);
            (u1 - u0 >= 0.85).then_some((u0, u1))
        };
        let sb_inner_line = |lz: f64| -> Option<(f64, f64)> {
            let (_, u1) = sb_lane(lz)?;
            Some((u1 - 0.5 * line_w, u1 + 0.5 * line_w))
        };
        let nb_inner_line = |lz: f64| -> Option<(f64, f64)> {
            let (u0, _) = nb_lane(lz)?;
            Some((u0 - 0.5 * line_w, u0 + 0.5 * line_w))
        };

        // North leg (`lz ∈ [-56.0, -25.2]`) & South leg (`lz ∈ [+25.2, +56.0]`):
        for &(za, zb) in &[(-56.0_f64, -25.2_f64), (25.2_f64, 56.0_f64)] {
            emit_ns_strip(m, za, zb, 2.0, lift, green, SurfaceKind::BikeLane, 0, &sb_lane);
            emit_ns_strip(m, za, zb, 2.0, lift + 0.002, white, SurfaceKind::Marking, 0, &sb_inner_line);
            emit_ns_strip(m, za, zb, 2.0, lift, green, SurfaceKind::BikeLane, 0, &nb_lane);
            emit_ns_strip(m, za, zb, 2.0, lift + 0.002, white, SurfaceKind::Marking, 0, &nb_inner_line);
            let z_sym = 0.5 * (za + zb);
            if let Some((u0, u1)) = sb_lane(z_sym) {
                emit_bike_symbol(m, key, bh, 0.5 * (u0 + u1), z_sym, sym_len, false, false, lift + 0.003, white);
            }
            if let Some((u0, u1)) = nb_lane(z_sym) {
                emit_bike_symbol(m, key, bh, 0.5 * (u0 + u1), z_sym, sym_len, true, false, lift + 0.003, white);
            }
        }

        // Green intersection Bike Boxes strictly clamped inside surveyed carriageway curbs:
        let sb_box = |lz: f64| -> Option<(f64, f64)> {
            let (xw, xe) = bh.ns_carriageway_x_bounds(sb_seed, lz, max_half)?;
            let hi = if divided { xe - margin } else { 0.5 * (xw + xe) - 0.15 };
            (hi - (xw + margin) >= 1.5).then_some((xw + margin, hi))
        };
        let nb_box = |lz: f64| -> Option<(f64, f64)> {
            let (xw, xe) = bh.ns_carriageway_x_bounds(nb_seed, lz, max_half)?;
            let lo = if divided { xw + margin } else { 0.5 * (xw + xe) + 0.15 };
            ((xe - margin) - lo >= 1.5).then_some((lo, xe - margin))
        };
        emit_ns_strip(m, -25.2, -21.2, 1.5, jlift, green, SurfaceKind::BikeLane, sem_flags::JUNCTION, &sb_box);
        emit_ns_strip(m, -21.35, -21.15, 1.5, jlift + 0.002, white, SurfaceKind::Marking, sem_flags::JUNCTION, &sb_box);
        if let Some((u0, u1)) = sb_box(-23.2) {
            emit_bike_symbol(m, key, bh, 0.5 * (u0 + u1), -23.2, sym_len, false, false, jlift + 0.003, white);
        }
        emit_ns_strip(m, 21.2, 25.2, 1.5, jlift, green, SurfaceKind::BikeLane, sem_flags::JUNCTION, &nb_box);
        emit_ns_strip(m, 21.15, 21.35, 1.5, jlift + 0.002, white, SurfaceKind::Marking, sem_flags::JUNCTION, &nb_box);
        if let Some((u0, u1)) = nb_box(23.2) {
            emit_bike_symbol(m, key, bh, 0.5 * (u0 + u1), 23.2, sym_len, true, false, jlift + 0.003, white);
        }

        // Dashed green conflict-zone crossing markers across Geary (`lz ∈ [-18.5, +18.5]`):
        // Use the approach lane centerlines so dashes run straight across the intersection!
        if let (Some(sb_n), Some(nb_s)) = (sb_lane(-26.0), nb_lane(26.0)) {
            let mut z = -18.0_f64;
            while z < 17.0 {
                let ze = (z + 1.35).min(18.0);
                emit_road_rect(m, key, bh, sb_n.0, sb_n.1, z, ze, 1.5, jlift, green, SurfaceKind::BikeLane, sem_flags::JUNCTION);
                emit_road_rect(m, key, bh, nb_s.0, nb_s.1, z, ze, 1.5, jlift, green, SurfaceKind::BikeLane, sem_flags::JUNCTION);
                z += 2.75;
            }
        }
    }

    // 2. Class III shared-lane bike Sharrows on Fillmore St North & South approaches (outside bridge!).
    for &z_sh in &[-31.0_f64, -44.0, -57.0] {
        // Fillmore North: SB (`lx = -2.6`) & NB (`lx = +2.4`)
        emit_bike_symbol(m, key, bh, -2.6, z_sh, sym_len, false, true, lift + 0.002, white);
        emit_bike_symbol(m, key, bh, 2.4, z_sh, sym_len, true, true, lift + 0.002, white);
    }
    for &z_sh in &[31.0_f64, 44.0, 57.0] {
        // Fillmore South: SB (`lx = -2.2`) & NB (`lx = +2.2`)
        emit_bike_symbol(m, key, bh, -2.2, z_sh, sym_len, false, true, lift + 0.002, white);
        emit_bike_symbol(m, key, bh, 2.2, z_sh, sym_len, true, true, lift + 0.002, white);
    }
}

/// Emit a crisp MUTCD vector bicycle symbol (plus optional twin forward chevrons for Class III sharrows)
/// centered at `(lx, lz)`, oriented Northbound (`northbound = true`, heading `-Z`) or Southbound (`+Z`).
#[allow(clippy::too_many_arguments)]
fn emit_bike_symbol(
    m: &mut TileMesh,
    key: (i32, i32),
    bh: &BridgeHeights,
    lx: f64,
    lz: f64,
    sym_len: f64,
    northbound: bool,
    sharrow_chevrons: bool,
    lift: f64,
    rgb: [u8; 3],
) {
    let fwd = if northbound { -1.0_f64 } else { 1.0 }; // +1 = South (+Z), -1 = North (-Z)
    let w = sym_len * 0.48; // ~0.88 m wide
    let st = 0.10_f64;

    let mut rect_rel = |dx0: f64, dz0: f64, dx1: f64, dz1: f64| {
        let x0 = lx + dx0;
        let x1 = lx + dx1;
        let z0 = lz + fwd * dz0;
        let z1 = lz + fwd * dz1;
        emit_local_marking_quad(
            m,
            key,
            bh,
            [(x0, z0), (x1, z0), (x1, z1), (x0, z1)],
            lift,
            rgb,
            SurfaceKind::Marking,
            0,
        );
    };

    // Rear wheel & front wheel (elongated diamond-ring blocks) + frame + handlebars:
    let wheel_r = sym_len * 0.16;
    let rear_z = -sym_len * 0.30;
    let front_z = sym_len * 0.30;
    for &wz in &[rear_z, front_z] {
        rect_rel(-0.5 * st, wz - wheel_r, 0.5 * st, wz + wheel_r);
        rect_rel(-0.18 * w, wz - 0.5 * wheel_r, 0.18 * w, wz + 0.5 * wheel_r);
    }
    // Frame crossbar & fork:
    rect_rel(-0.08 * w, rear_z, 0.08 * w, front_z);
    // Handlebars across front wheel:
    rect_rel(-0.42 * w, front_z - 0.12, 0.42 * w, front_z + 0.04);
    // Rider/seat accent:
    rect_rel(-0.22 * w, -0.10, 0.22 * w, 0.06);

    // Twin forward sharrow chevrons ahead of bicycle (CA MUTCD Figure 9E-8):
    if sharrow_chevrons {
        for &cz in &[sym_len * 0.62, sym_len * 0.92] {
            let tip_z = lz + fwd * (cz + 0.28);
            let base_z = lz + fwd * (cz - 0.14);
            let thick = 0.14 * fwd;
            // Left chevron arm:
            emit_local_marking_quad(
                m,
                key,
                bh,
                [
                    (lx - 0.48 * w, base_z),
                    (lx, tip_z),
                    (lx, tip_z - thick),
                    (lx - 0.48 * w, base_z - thick),
                ],
                lift,
                rgb,
                SurfaceKind::Marking,
                0,
            );
            // Right chevron arm:
            emit_local_marking_quad(
                m,
                key,
                bh,
                [
                    (lx, tip_z),
                    (lx + 0.48 * w, base_z),
                    (lx + 0.48 * w, base_z - thick),
                    (lx, tip_z - thick),
                ],
                lift,
                rgb,
                SurfaceKind::Marking,
                0,
            );
        }
    }
}

/// Emit horizontal single-struck block-letter word (`"BUS"` / `"ONLY"`) along Geary Blvd (`X` axis).
/// `westbound = true`: driver travels West (`-X`, so letter tops point `-X`).
/// `westbound = false`: driver travels East (`+X`, so letter tops point `+X`).
#[allow(clippy::too_many_arguments)]
fn emit_horizontal_word(
    m: &mut TileMesh,
    key: (i32, i32),
    bh: &BridgeHeights,
    word: &str,
    lx_center: f64,
    lz_center: f64,
    letter_h: f64,
    westbound: bool,
    lift: f64,
    rgb: [u8; 3],
) {
    let chars: Vec<char> = word.chars().collect();
    if chars.is_empty() {
        return;
    }
    let letter_w = 0.44_f64;
    let letter_gap = 0.16_f64;
    let total_w = chars.len() as f64 * letter_w + (chars.len() - 1) as f64 * letter_gap;
    let dir_fwd = if westbound { -1.0_f64 } else { 1.0 }; // along X
    let dir_right = if westbound { -1.0_f64 } else { 1.0 }; // along Z (WB driver's right = North `-Z`, EB right = South `+Z`)

    for (ci, ch) in chars.into_iter().enumerate() {
        let r0 = -0.5 * total_w + ci as f64 * (letter_w + letter_gap);
        for &quad in glyph_quads(ch) {
            let mut corners = [(0.0_f64, 0.0_f64); 4];
            for (k, &(gx, gy)) in quad.iter().enumerate() {
                let lx = lx_center + dir_fwd * ((gy - 0.5) * letter_h);
                let lz = lz_center + dir_right * (r0 + gx * letter_w);
                corners[k] = (lx, lz);
            }
            emit_local_marking_quad(
                m,
                key,
                bh,
                corners,
                lift,
                rgb,
                SurfaceKind::Marking,
                0,
            );
        }
    }
}

/// Strictly non-overlapping, single-struck convex-quad strokes in `[0, 1] × [0, 1]` glyph space
/// (`gx`: left->right, `gy`: bottom->top) so every `"BUS ONLY"` character renders razor-sharp
/// with true diagonal `'N'` and angled-V `'Y'` strokes and zero overlapping corner artifacts.
fn glyph_quads(ch: char) -> &'static [[(f64, f64); 4]] {
    const T: f64 = 0.20;
    const H: f64 = 0.13;
    const HALF_H: f64 = 0.5 * H;
    const DIAG_H: f64 = 0.19;
    match ch {
        'B' => &[
            [(0.0, 0.0), (T, 0.0), (T, 1.0), (0.0, 1.0)],
            [(T, 1.0 - H), (1.0 - T, 1.0 - H), (1.0 - T, 1.0), (T, 1.0)],
            [(T, 0.5 - HALF_H), (1.0 - T, 0.5 - HALF_H), (1.0 - T, 0.5 + HALF_H), (T, 0.5 + HALF_H)],
            [(T, 0.0), (1.0 - T, 0.0), (1.0 - T, H), (T, H)],
            [(1.0 - T, 0.5 + HALF_H), (1.0, 0.5 + HALF_H), (1.0, 1.0 - HALF_H), (1.0 - T, 1.0)],
            [(1.0 - T, 0.0), (1.0, HALF_H), (1.0, 0.5 - HALF_H), (1.0 - T, 0.5 - HALF_H)],
        ],
        'U' => &[
            [(0.0, H), (T, H), (T, 1.0), (0.0, 1.0)],
            [(1.0 - T, H), (1.0, H), (1.0, 1.0), (1.0 - T, 1.0)],
            [(0.0, 0.0), (1.0, 0.0), (1.0, H), (0.0, H)],
        ],
        'S' => &[
            [(0.0, 1.0 - H), (1.0, 1.0 - H), (1.0, 1.0), (0.0, 1.0)],
            [(0.0, 0.5 + HALF_H), (T, 0.5 + HALF_H), (T, 1.0 - H), (0.0, 1.0 - H)],
            [(0.0, 0.5 - HALF_H), (1.0, 0.5 - HALF_H), (1.0, 0.5 + HALF_H), (0.0, 0.5 + HALF_H)],
            [(1.0 - T, H), (1.0, H), (1.0, 0.5 - HALF_H), (1.0 - T, 0.5 - HALF_H)],
            [(0.0, 0.0), (1.0, 0.0), (1.0, H), (0.0, H)],
        ],
        'O' => &[
            [(0.0, H), (T, H), (T, 1.0 - H), (0.0, 1.0 - H)],
            [(1.0 - T, H), (1.0, H), (1.0, 1.0 - H), (1.0 - T, 1.0 - H)],
            [(0.0, 1.0 - H), (1.0, 1.0 - H), (1.0, 1.0), (0.0, 1.0)],
            [(0.0, 0.0), (1.0, 0.0), (1.0, H), (0.0, H)],
        ],
        'N' => &[
            [(0.0, 0.0), (T, 0.0), (T, 1.0), (0.0, 1.0)],
            [(1.0 - T, 0.0), (1.0, 0.0), (1.0, 1.0), (1.0 - T, 1.0)],
            [(T, 1.0 - DIAG_H), (1.0 - T, 0.0), (1.0 - T, DIAG_H), (T, 1.0)],
        ],
        'L' => &[
            [(0.0, H), (T, H), (T, 1.0), (0.0, 1.0)],
            [(0.0, 0.0), (1.0, 0.0), (1.0, H), (0.0, H)],
        ],
        'Y' => &[
            [(0.0, 1.0), (0.5 - 0.5 * T, 0.48), (0.5, 0.48), (T, 1.0)],
            [(1.0 - T, 1.0), (0.5, 0.48), (0.5 + 0.5 * T, 0.48), (1.0, 1.0)],
            [(0.5 - 0.5 * T, 0.0), (0.5 + 0.5 * T, 0.0), (0.5 + 0.5 * T, 0.48), (0.5 - 0.5 * T, 0.48)],
        ],
        _ => &[],
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn corridor_dims_load_from_ca_standards_and_local_frame_round_trips() {
        let o = StreetOptions::load().expect("street options");
        let d = CorridorDims::get(&o);
        assert!((d.curb_h - 0.152).abs() < 1e-3);
        assert!((d.auto_lane_w - 3.048).abs() < 1e-3);
        assert!((d.tactile_depth - 0.914).abs() < 1e-3);
        assert!((d.outer_return_r - 3.048).abs() < 1e-3);
        assert!((d.bike_lane_w - 1.524).abs() < 1e-3);
        assert!((d.bike_symbol_len - 1.829).abs() < 1e-3);
        // Verify terracotta-red satisfies `eo-render` `r > g*2.1 && r > b*2.1` threshold.
        assert!(BUS_LANE_RED_RGB[0] as f64 > BUS_LANE_RED_RGB[1] as f64 * 2.1);
        assert!(BUS_LANE_RED_RGB[0] as f64 > BUS_LANE_RED_RGB[2] as f64 * 2.1);
        // Verify local <-> world frame round-trip across Steiner, Fillmore, Webster.
        for &(lx, lz) in &[(-147.0, 0.0), (-7.40, -12.80), (6.40, 12.80), (150.0, -20.0)] {
            let w = world_of(lx, lz);
            let [rx, rz] = local_of(w[0], w[1]);
            assert!((rx - lx).abs() < 1e-6 && (rz - lz).abs() < 1e-6);
        }
        // Verify Steiner & Webster school crosswalk detection and Fillmore bridge trim.
        assert!(is_school_crosswalk_at_node(world_of(-147.0, -16.0)));
        assert!(is_school_crosswalk_at_node(world_of(150.0, 16.0)));
        assert!(!is_school_crosswalk_at_node(world_of(0.0, -17.0)));
        assert!((fillmore_bridge_leg_trim(34.213 * eo_data::groundscale::scale()) - 4.3065 * eo_data::groundscale::scale()).abs() < 0.05);
        // Verify SFMTA curb color flags mapping.
        assert_eq!(meter_use_curb_style(MeterUse::CommercialLoading).unwrap().1, sem_flags::CURB_COLOR_YELLOW);
        assert_eq!(meter_use_curb_style(MeterUse::ShortTerm).unwrap().1, sem_flags::CURB_COLOR_GREEN);
        assert_eq!(meter_use_curb_style(MeterUse::Accessible).unwrap().1, sem_flags::CURB_COLOR_BLUE);
        assert_eq!(
            meter_use_curb_style(MeterUse::SixWheelLoading).unwrap().1,
            sem_flags::RED_CURB | sem_flags::CURB_COLOR_RED
        );
        assert!(meter_use_curb_style(MeterUse::General).is_none());

        // Verify single-struck convex glyph quads for `"BUS ONLY"` (true diagonal N, V-shaped Y).
        assert_eq!(glyph_quads('N').len(), 3);
        assert_eq!(glyph_quads('Y').len(), 3);
        for ch in ['B', 'U', 'S', 'O', 'N', 'L', 'Y'] {
            let qs = glyph_quads(ch);
            assert!(!qs.is_empty(), "empty glyph {ch}");
            for q in qs {
                for i in 0..4 {
                    let a = q[i];
                    let b = q[(i + 1) % 4];
                    let c = q[(i + 2) % 4];
                    let cross = (b.0 - a.0) * (c.1 - b.1) - (b.1 - a.1) * (c.0 - b.0);
                    assert!(cross > 1e-6, "non-convex stroke in glyph {ch}: {q:?}");
                }
            }
        }
    }

    #[test]
    fn fillmore_geary_nw_se_bus_lanes_pads_ramps_and_stalls_regression() {
        use std::sync::Arc;
        let paths = eo_data::DataPaths::discover().expect("repo root");
        let city = eo_data::City::load(&paths).expect("city");
        let elev = eo_data::ElevationGrid::load(&paths).expect("elev");
        let sc = crate::StreetCity::load().expect("street city");
        let mut o = StreetOptions::load().expect("options");
        o.fillmore_geary_detail = true;
        let lift = o.open_ground_lift;
        let rings = city.buildings.iter().map(|b| b.ring.iter().map(|p| [p[0] as f64, p[1] as f64]).collect()).collect();
        let w = StreetWorld::build(o, sc, crate::Terrain { grid: Arc::new(elev), carpet_lift: lift }, crate::BuildingIndex::new(rings));

        // 1. Verify NW/NE Geary have no duplicate generic dashed divider, legal SW/SE Geary have
        //    kerb_stalls, SE bus stop has zero stalls, and Steiner green bike lane has zero stalls.
        let mut sw_stalls = 0usize;
        let mut se_stalls = 0usize;
        for (ei, e) in w.plan.entries.iter().enumerate() {
            let seg = &w.city.segments[e.road];
            let sid = seg.street_id.as_deref().unwrap_or("");
            if sid == NW_GEARY_FRONTAGE_WAY || sid == NE_GEARY_FRONTAGE_WAY {
                assert!(
                    w.lines[ei].iter().all(|l| l.role != "divider"),
                    "duplicate generic dashed divider on North Geary Rapid lane {sid}"
                );
            }
            let sides = &w.kerb_stalls[ei];
            for side in sides {
                for st in side {
                    let fm = e.frame(0.5 * (st.s0 + st.s1), false);
                    let [lx, lz] = local_of(fm.x, fm.z);
                    assert!(
                        !((-158.0..=-136.0).contains(&lx) && lz.abs() <= 64.0),
                        "illegal kerb_stall on Steiner green Class II bike lane at ({lx:.2}, {lz:.2})"
                    );
                    if sid == SW_GEARY_FRONTAGE_WAY || sid == SW_GEARY_WEST_WAY {
                        sw_stalls += 1;
                    } else if sid == SE_GEARY_FRONTAGE_WAY {
                        assert!(
                            !(27.8..=64.2).contains(&lx),
                            "illegal kerb_stall inside SE Geary red bus stop at lx={lx:.2}"
                        );
                        se_stalls += 1;
                    }
                }
            }
        }
        assert!(sw_stalls >= 8, "expected >= 8 SW Geary parallel stalls, got {sw_stalls}");
        assert!(se_stalls >= 8, "expected >= 8 SE Geary parallel stalls, got {se_stalls}");

        // 2. Verify continuous NW & SE terracotta-red 38/38R bus lanes, NW & SE pale concrete bus
        //    pads, and strict bridge-head containment of all `fillmore_geary` yellow ADA ramps.
        let mut keys = Vec::new();
        for lx in [-130.0_f64, -70.0, -30.0, 0.0, 45.0, 100.0] {
            for lz in [-18.0_f64, 0.0, 18.0] {
                let p = world_of(lx, lz);
                keys.push(tile_key(p[0], p[1]));
            }
        }
        keys.sort_unstable();
        keys.dedup();
        let (mut nw_red, mut nw_pad, mut se_red, mut se_pad, mut bridge_ramps) = (0usize, 0usize, 0usize, 0usize, 0usize);
        for &k in &keys {
            let m = w.tile_mesh(k);
            for (ti, tri) in m.indices.chunks_exact(3).enumerate() {
                let c = m.colors[tri[0] as usize];
                let cx = (m.positions[tri[0] as usize][0]
                    + m.positions[tri[1] as usize][0]
                    + m.positions[tri[2] as usize][0]) as f64
                    / 3.0;
                let cz = (m.positions[tri[0] as usize][2]
                    + m.positions[tri[1] as usize][2]
                    + m.positions[tri[2] as usize][2]) as f64
                    / 3.0;
                let [lx, lz] = local_of(cx, cz);
                if m.layers[ti] == Layer::Marking {
                    if c == rgba(BUS_LANE_RED_RGB) {
                        if (-137.0..=-13.0).contains(&lx) && (-21.0..=-16.0).contains(&lz) {
                            nw_red += 1;
                        }
                        if (27.5..=64.5).contains(&lx) && (16.5..=21.0).contains(&lz) {
                            se_red += 1;
                        }
                    }
                } else if m.layers[ti] == Layer::Sidewalk && c == rgba(BUS_PAD_CONCRETE_RGB) {
                    if (-44.5..=-18.5).contains(&lx) && (-21.0..=-16.0).contains(&lz) {
                        nw_pad += 1;
                    }
                    if (37.5..=58.5).contains(&lx) && (16.5..=21.0).contains(&lz) {
                        se_pad += 1;
                    }
                } else if m.layers[ti] == Layer::Ramp && c == rgba(ADA_TACTILE_YELLOW_RGB) {
                    // Every Fillmore-Geary authored yellow ramp must sit strictly inside one of the
                    // 4 curved bridge-head aprons — never protruding onto outer storefront corners!
                    for &vi in tri {
                        let p = m.positions[vi as usize];
                        let [vlx, vlz] = local_of(p[0] as f64, p[2] as f64);
                        assert!(
                            inside_bridge_corner_apron(vlx, vlz),
                            "Fillmore-Geary yellow ADA ramp vertex ({vlx:.2}, {vlz:.2}) protrudes outside bridge apron!"
                        );
                    }
                    bridge_ramps += 1;
                }
            }
        }
        eprintln!(
            "Fillmore-Geary street regression: nw_red={nw_red}, nw_pad={nw_pad}, se_red={se_red}, se_pad={se_pad}, bridge_ramp_tris={bridge_ramps}, sw_stalls={sw_stalls}, se_stalls={se_stalls}"
        );
        assert!(nw_red >= 50, "expected continuous NW red bus lane, got {nw_red} tris");
        assert!(nw_pad >= 16, "expected NW concrete bus pad, got {nw_pad} tris");
        assert!(se_red >= 12, "expected SE red bus stop tapers, got {se_red} tris");
        assert!(se_pad >= 14, "expected SE concrete bus pad, got {se_pad} tris");
        assert_eq!(bridge_ramps, 8, "expected exactly 4 bridge-head ADA ramps (8 tris), got {bridge_ramps}");
    }
}
