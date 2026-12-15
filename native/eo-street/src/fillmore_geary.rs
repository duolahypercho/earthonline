//! Fillmore St Bridge & Geary Blvd corridor (Steiner to Webster, 340 m) native
//! street markings, transit lanes, bikeways, colored curbs, dark-charcoal brick
//! bridge sidewalks, 4-corner pale scored-concrete aprons, ADA curb ramps, and
//! aligned continental crosswalks (`--fillmore-geary-detail` / `--no-fillmore-geary-detail`).
//!
//! All standard street, lane, curb, stall, bikeway, ramp, chevron, word-marking,
//! and crosswalk dimensions are loaded from `eo_data::standards::CaStandards` and
//! `StreetOptions`; surveyed local coordinates match the Fillmore Bridge & Geary
//! Underpass 6-sheet CAD blueprint, `eo-structures`, and `eo-landmarks`.

use eo_data::parking_census::MeterUse;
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
/// Pale poured-concrete bus boarding pad tint (`#c4c2ba`).
pub(crate) const BUS_PAD_CONCRETE_RGB: [u8; 3] = [196, 194, 186];
/// Dark-charcoal Fillmore Bridge running-bond interlocking brick paver tint (`#5c5d5a`).
pub(crate) const DARK_BRICK_PAVER_RGB: [u8; 3] = [92, 93, 90];
/// Pale scored-concrete 4-corner bridge apron tint (`#c8c6be`).
const CORNER_APRON_CONCRETE_RGB: [u8; 3] = [200, 198, 190];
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

/// Emit a single convex marking quad specified in local `(lx, lz)` coordinates.
#[allow(clippy::too_many_arguments)]
fn emit_local_marking_quad(
    m: &mut TileMesh,
    key: (i32, i32),
    bh: &BridgeHeights,
    corners: [(f64, f64); 4],
    lift: f64,
    rgb: [u8; 3],
    surface_kind: SurfaceKind,
    flags: u32,
) {
    let mut pts = [[0.0; 3]; 4];
    let mut uvs = [[0.0f32; 2]; 4];
    for (k, &(lx, lz)) in corners.iter().enumerate() {
        let Some(y) = bh.upper_road_y(lx, lz) else { return };
        let w = world_of(lx, lz);
        pts[k] = [w[0], y + lift, w[1]];
        uvs[k] = [lx as f32, lz as f32];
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

/// Bridge-to-intersection flush dark-charcoal asphalt transition caps at `lz = ±12.80 m`
/// spanning the full unified `13.80 m` bridge roadway (`lx ∈ [-7.40, +6.40]`) so there is
/// zero 40 cm mouth drop and zero gap on the 0.50 m West edge (`[-7.40, -6.90]`).
fn emit_bridge_mouth_transitions(m: &mut TileMesh, key: (i32, i32), bh: &BridgeHeights) {
    let mut sem = VertexSemantics::default();
    sem.surface_kind = SurfaceKind::Asphalt as u8;
    sem.flags = sem_flags::JUNCTION;
    let nx = 8usize;
    for &(lz_joint, lz_inter) in &[(-BRIDGE_HALF_Z, -14.30_f64), (BRIDGE_HALF_Z, 14.30_f64)] {
        let (za, zb) = (lz_joint.min(lz_inter), lz_joint.max(lz_inter));
        for ix in 0..nx {
            let x0 = BRIDGE_WEST_CURB_X + (BRIDGE_EAST_CURB_X - BRIDGE_WEST_CURB_X) * ix as f64 / nx as f64;
            let x1 = BRIDGE_WEST_CURB_X + (BRIDGE_EAST_CURB_X - BRIDGE_WEST_CURB_X) * (ix + 1) as f64 / nx as f64;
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

/// Emit the 4 curved pale scored-concrete bridge-head corner aprons (`R = 2.0 m` bridge noses,
/// `R = 3.048 m` outer storefront corners from `bulbout-return-radii-sf.outer`), 12 flush
/// Federal Yellow truncated-dome ADA curb ramps (`detectable-warning-size.depthMin = 0.914 m`),
/// and 6 aligned white continental zebra crosswalks + white stop bars at Fillmore×Geary.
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
    // Geary frontage curb at `lz = ±14.00 m`, with a quarter-round `R = 1.20..2.00 m` rounded nose
    // facing the Fillmore×Geary intersection.
    let mut apron_sem = VertexSemantics::default();
    apron_sem.surface_kind = SurfaceKind::Sidewalk as u8;
    apron_sem.material_id = packed_paving(PavingMaterial::ConcreteBroom);

    let mut curb_sem = VertexSemantics::default();
    curb_sem.surface_kind = SurfaceKind::CurbFace as u8;

    let corners = [
        // (is_west, is_north, x_outer, x_inner_curb, z_brick, z_frontage_curb)
        (true, true, BRIDGE_WEST_WALK_OUTER_X, BRIDGE_WEST_CURB_X, -BRIDGE_HALF_Z, -14.00_f64),
        (false, true, BRIDGE_EAST_WALK_OUTER_X, BRIDGE_EAST_CURB_X, -BRIDGE_HALF_Z, -14.00_f64),
        (true, false, BRIDGE_WEST_WALK_OUTER_X, BRIDGE_WEST_CURB_X, BRIDGE_HALF_Z, 14.00_f64),
        (false, false, BRIDGE_EAST_WALK_OUTER_X, BRIDGE_EAST_CURB_X, BRIDGE_HALF_Z, 14.00_f64),
    ];

    for (is_west, is_north, x_out, x_in, z_brick, z_front) in corners {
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
                [1.0, 0.2, 0.2],
                [
                    [z_brick as f32, x_out as f32],
                    [a.1 as f32, a.0 as f32],
                    [b.1 as f32, b.0 as f32],
                ],
                apron_sem,
            );
            // Vertical curved concrete curb return down to road grade.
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
                    [wa[0], y_ra - 0.03, wa[1]],
                    [wb[0], y_rb - 0.03, wb[1]],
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
    }

    // --- B. 6 Aligned White Continental Zebra Crosswalks at Fillmore×Geary ---
    // Exact bar width & pitch from `StreetOptions` (sourced from `crosswalk-continental-bars`).
    let bar_w = world.o.crossing_stripe_width;
    let bar_pitch = world.o.crossing_stripe_pitch;
    let band_d = world.o.crosswalk_band_depth.max(3.0);
    let inset = world.o.crosswalk_edge_inset;
    let stop_w = world.o.stop_bar_depth;

    // Helper: emit one continental zebra crosswalk along X (`along_x = true`, crossing N-S traffic)
    // or along Z (`along_x = false`, crossing E-W traffic), plus flush yellow ADA ramps at BOTH ends.
    let mut emit_crosswalk_with_ramps =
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
                    // Bars stretch along Z (`center_perp ± half_b`), spaced along X (`s0..s1`).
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
                    // Bars stretch along X (`center_perp ± half_b`), spaced along Z (`s0..s1`).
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

            // Optional crisp white stop/limit bar upstream of crosswalk.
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

            // Flush Federal Yellow truncated-dome ADA curb ramps aimed dead-center at BOTH ends!
            let ramp_half_w = 0.90_f64; // 1.80 m wide ADA ramp
            let mut ramp_sem = VertexSemantics::default();
            ramp_sem.surface_kind = SurfaceKind::CurbRamp as u8;
            ramp_sem.flags = sem_flags::TACTILE_DOME | sem_flags::CROSSWALK;

            for &(edge_s, out_dir) in &[(span_lo, -1.0_f64), (span_hi, 1.0_f64)] {
                let s_lip = edge_s + out_dir * 0.05;
                let s_back = edge_s + out_dir * (0.05 + tactile_d);
                let (c0, c1, c2, c3) = if along_x {
                    (
                        (s_lip, center_perp - ramp_half_w),
                        (s_lip, center_perp + ramp_half_w),
                        (s_back, center_perp + ramp_half_w),
                        (s_back, center_perp - ramp_half_w),
                    )
                } else {
                    (
                        (center_perp - ramp_half_w, s_lip),
                        (center_perp + ramp_half_w, s_lip),
                        (center_perp + ramp_half_w, s_back),
                        (center_perp - ramp_half_w, s_back),
                    )
                };
                let y_lip = bh.upper_road_y(c0.0, c0.1).unwrap_or(36.5) + 0.012;
                let y_back = y_lip + curb_h * 0.88;
                let w0 = world_of(c0.0, c0.1);
                let w1 = world_of(c1.0, c1.1);
                let w2 = world_of(c2.0, c2.1);
                let w3 = world_of(c3.0, c3.1);
                push_sem_quad(
                    m,
                    key,
                    Layer::Ramp,
                    [
                        [w0[0], y_lip, w0[1]],
                        [w1[0], y_lip, w1[1]],
                        [w2[0], y_back, w2[1]],
                        [w3[0], y_back, w3[1]],
                    ],
                    ADA_TACTILE_YELLOW_RGB,
                    [0.0, 0.0, tactile_d as f32, tactile_d as f32],
                    [
                        [0.0, 0.0],
                        [1.8, 0.0],
                        [1.8, tactile_d as f32],
                        [0.0, tactile_d as f32],
                    ],
                    ramp_sem,
                    None,
                );
            }
        };

    // 1. NW Geary WB frontage crosswalk (`lx = -9.80`, aligned with West bridge sidewalk `[-12.2, -7.4]`).
    emit_crosswalk_with_ramps(false, -20.30, -14.10, -9.80, None);
    // 2. NE Geary WB frontage crosswalk (`lx = +8.80`, aligned with East bridge sidewalk `[+6.4, +11.2]`).
    emit_crosswalk_with_ramps(false, -20.30, -14.10, 8.80, Some(11.60));
    // 3. SW Geary EB frontage crosswalk (`lx = -9.80`, aligned with West bridge sidewalk `[-12.2, -7.4]`).
    emit_crosswalk_with_ramps(false, 14.10, 21.40, -9.80, Some(-12.60));
    // 4. SE Geary EB frontage crosswalk (`lx = +8.80`, aligned with East bridge sidewalk `[+6.4, +11.2]`).
    emit_crosswalk_with_ramps(false, 14.10, 20.40, 8.80, None);
    // 5. Fillmore North crosswalk (`lz = -23.80`, matching surveyed `1392188647` at `-23.82`).
    emit_crosswalk_with_ramps(true, -5.50, 5.50, -23.80, Some(-26.40));
    // 6. Fillmore South crosswalk (`lz = +24.50`, matching surveyed `1392188648` at `+24.50`).
    emit_crosswalk_with_ramps(true, -4.40, 4.40, 24.50, Some(27.10));

    // Also ensure curved outer storefront corner returns (`R = 3.048 m` from `bulbout-return-radii-sf.outer`)
    // carry clean pale scored-concrete aprons behind the outer Fillmore×Geary ramps.
    let r_out = dims.outer_return_r;
    for &(sx, sz, cx, cz) in &[
        (-1.0_f64, -1.0_f64, -8.50_f64, -22.20_f64),
        (1.0_f64, -1.0_f64, 8.20_f64, -22.20_f64),
        (-1.0_f64, 1.0_f64, -8.50_f64, 22.80_f64),
        (1.0_f64, 1.0_f64, 8.20_f64, 22.80_f64),
    ] {
        let Some(y_road) = bh.upper_road_y(cx - sx * 1.5, cz - sz * 1.5) else { continue };
        let y_walk = y_road + curb_h;
        let pivot = world_of(cx + sx * r_out, cz + sz * r_out);
        let p_pivot = [pivot[0], y_walk, pivot[1]];
        let steps = 6usize;
        let mut pts_2d = Vec::with_capacity(steps + 1);
        for k in 0..=steps {
            let th = std::f64::consts::FRAC_PI_2 * k as f64 / steps as f64;
            pts_2d.push((cx + sx * r_out * (1.0 - th.cos()), cz + sz * r_out * (1.0 - th.sin())));
        }
        for w in pts_2d.windows(2) {
            let wa = world_of(w[0].0, w[0].1);
            let wb = world_of(w[1].0, w[1].1);
            push_sem_tri(
                m,
                key,
                Layer::Sidewalk,
                [p_pivot, [wa[0], y_walk, wa[1]], [wb[0], y_walk, wb[1]]],
                CORNER_APRON_CONCRETE_RGB,
                [1.0, 0.2, 0.2],
                [
                    [(cz + sz * r_out) as f32, (cx + sx * r_out) as f32],
                    [w[0].1 as f32, w[0].0 as f32],
                    [w[1].1 as f32, w[1].0 as f32],
                ],
                apron_sem,
            );
        }
    }
}

/// Emit SFMTA terracotta-red Geary Rapid `38/38R` transit-only bus lanes (`#a8443e`),
/// red/white mixing zones, pale poured-concrete bus pads (`#c4c2ba`), white `"BUS ONLY"`
/// stencils, and WB Geary white diagonal shoulder hatching.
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

    // --- A. North WB Geary Rapid `38/38R` Bus Lane (`lz ∈ [-20.2, -17.3]`) ---
    let nb_lo = -20.15_f64;
    let nb_hi = -17.35_f64;
    let nb_mid = 0.5 * (nb_lo + nb_hi);

    // Solid red transit-only segments:
    //   West of NW bus pad: [-122.0, -44.0]
    //   Between NW bus pad & Fillmore: [-19.0, -13.5]
    //   East of Fillmore mixing zone: [+28.0, +135.0]
    for &(x0, x1) in &[(-122.0_f64, -44.0_f64), (-19.0, -13.5), (28.0, 135.0)] {
        emit_road_rect(
            m,
            key,
            bh,
            x0,
            x1,
            nb_lo,
            nb_hi,
            4.0,
            lift,
            BUS_LANE_RED_RGB,
            SurfaceKind::Marking,
            sem_flags::BUS_STOP | sem_flags::NO_PARK_ZONE,
        );
        // Crisp solid white southern lane separator at `lz = nb_hi`.
        emit_road_rect(
            m,
            key,
            bh,
            x0,
            x1,
            nb_hi - 0.5 * line_w,
            nb_hi + 0.5 * line_w,
            4.0,
            lift + 0.002,
            white,
            SurfaceKind::Marking,
            0,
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
            emit_road_rect(
                m,
                key,
                bh,
                x,
                xe,
                nb_lo,
                nb_hi,
                2.0,
                lift,
                BUS_LANE_RED_RGB,
                SurfaceKind::Marking,
                sem_flags::BUS_STOP,
            );
            emit_road_rect(
                m,
                key,
                bh,
                x,
                xe,
                nb_hi - 0.5 * line_w,
                nb_hi + 0.5 * line_w,
                2.0,
                lift + 0.002,
                white,
                SurfaceKind::Marking,
                0,
            );
            x += dash + gap;
        }
    }

    // NW pale poured-concrete bus boarding pad (`lx ∈ [-44.0, -19.0]`, `lz ∈ [-20.15, -17.35]`).
    emit_road_rect(
        m,
        key,
        bh,
        -44.0,
        -19.0,
        nb_lo,
        nb_hi,
        3.0,
        lift,
        BUS_PAD_CONCRETE_RGB,
        SurfaceKind::Sidewalk,
        sem_flags::BUS_STOP | sem_flags::NO_PARK_ZONE,
    );
    emit_road_rect(
        m,
        key,
        bh,
        -44.0,
        -19.0,
        nb_hi - 0.5 * line_w,
        nb_hi + 0.5 * line_w,
        4.0,
        lift + 0.002,
        white,
        SurfaceKind::Marking,
        0,
    );

    // White `"BUS ONLY"` stencils along WB North Geary Rapid lane (drivers travel West `-X`).
    for &xc in &[-96.0_f64, -64.0, -31.5, 54.0, 92.0, 120.0] {
        emit_horizontal_word(m, key, bh, "BUS", xc + 2.1, nb_mid, word_h, true, lift + 0.003, white);
        emit_horizontal_word(m, key, bh, "ONLY", xc - 2.1, nb_mid, word_h, true, lift + 0.003, white);
    }

    // --- B. SE EB Geary Rapid `38/38R` Bus Stop (`lx ∈ [+28.0, +64.0]`, `lz ∈ [+17.4, +20.4]`) ---
    let se_lo = 17.45_f64;
    let se_hi = 20.35_f64;
    let se_mid = 0.5 * (se_lo + se_hi);
    // Red approach & departure tapers `[+28, +38]` & `[+58, +64]`:
    for &(x0, x1) in &[(28.0_f64, 38.0_f64), (58.0, 64.0)] {
        emit_road_rect(
            m,
            key,
            bh,
            x0,
            x1,
            se_lo,
            se_hi,
            3.0,
            lift,
            BUS_LANE_RED_RGB,
            SurfaceKind::Marking,
            sem_flags::BUS_STOP | sem_flags::NO_PARK_ZONE,
        );
    }
    // SE pale poured-concrete bus boarding pad `[+38, +58]`:
    emit_road_rect(
        m,
        key,
        bh,
        38.0,
        58.0,
        se_lo,
        se_hi,
        3.0,
        lift,
        BUS_PAD_CONCRETE_RGB,
        SurfaceKind::Sidewalk,
        sem_flags::BUS_STOP | sem_flags::NO_PARK_ZONE,
    );
    // White northern border line along full SE bus stop `[+28, +64]`:
    emit_road_rect(
        m,
        key,
        bh,
        28.0,
        64.0,
        se_lo - 0.5 * line_w,
        se_lo + 0.5 * line_w,
        4.0,
        lift + 0.002,
        white,
        SurfaceKind::Marking,
        0,
    );
    // Eastbound `"BUS ONLY"` stencil on SE bus pad (drivers travel East `+X`).
    emit_horizontal_word(m, key, bh, "BUS", 45.8, se_mid, word_h, false, lift + 0.003, white);
    emit_horizontal_word(m, key, bh, "ONLY", 50.2, se_mid, word_h, false, lift + 0.003, white);

    // --- C. WB Geary White Diagonal Shoulder Hatching along trench-side gore (`lz ∈ [-14.85, -14.15]`) ---
    let sh_lo = -14.85_f64;
    let sh_hi = -14.15_f64;
    let dx_bar = chev_w * std::f64::consts::SQRT_2;
    let pitch = 1.90_f64;
    for &(xa, xb) in &[(-66.0_f64, -15.5_f64), (15.5, 66.0)] {
        // Solid white inner shoulder edge lines:
        emit_road_rect(m, key, bh, xa, xb, sh_lo - 0.5 * dims.local_line_w, sh_lo + 0.5 * dims.local_line_w, 4.0, lift, white, SurfaceKind::Marking, 0);
        let mut x = xa;
        while x < xb - dx_bar {
            let x_top = (x + (sh_hi - sh_lo)).min(xb);
            if x_top - x > 0.25 {
                emit_local_marking_quad(
                    m,
                    key,
                    bh,
                    [
                        (x, sh_lo),
                        (x_top, sh_hi),
                        ((x_top + dx_bar).min(xb), sh_hi),
                        ((x + dx_bar).min(xb), sh_lo),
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

    // 1. Webster St (`lx_center = +150.0`, crossing Geary around `lz ∈ [-22, +22]`)
    //    & Steiner St (`lx_center = -147.0`, crossing Geary around `lz ∈ [-22, +22]`):
    //    Green Class II NB (East side) & SB (West side) bike lanes + green intersection bike boxes!
    for &(cx, road_half) in &[(-147.0_f64, 5.8_f64), (150.0_f64, 6.2_f64)] {
        let sb_u0 = cx - road_half + 0.15;
        let sb_u1 = sb_u0 + lane_w;
        let nb_u1 = cx + road_half - 0.15;
        let nb_u0 = nb_u1 - lane_w;

        // North leg (`lz ∈ [-56.0, -24.0]`) & South leg (`lz ∈ [+24.0, +56.0]`):
        for &(za, zb) in &[(-56.0_f64, -24.5_f64), (24.5_f64, 56.0_f64)] {
            for &(u0, u1) in &[(sb_u0, sb_u1), (nb_u0, nb_u1)] {
                emit_road_rect(m, key, bh, u0, u1, za, zb, 4.0, lift, green, SurfaceKind::BikeLane, 0);
                // Crisp solid white bike-lane edge lines:
                emit_road_rect(m, key, bh, u0 - 0.5 * line_w, u0 + 0.5 * line_w, za, zb, 4.0, lift + 0.002, white, SurfaceKind::Marking, 0);
                emit_road_rect(m, key, bh, u1 - 0.5 * line_w, u1 + 0.5 * line_w, za, zb, 4.0, lift + 0.002, white, SurfaceKind::Marking, 0);
            }
            // White bicycle symbols in both Class II lanes:
            let z_sym = 0.5 * (za + zb);
            emit_bike_symbol(m, key, bh, 0.5 * (sb_u0 + sb_u1), z_sym, sym_len, false, false, lift + 0.003, white);
            emit_bike_symbol(m, key, bh, 0.5 * (nb_u0 + nb_u1), z_sym, sym_len, true, false, lift + 0.003, white);
        }

        // Green intersection Bike Boxes (4.2 m deep right upstream of North & South Geary crosswalks):
        // North approach (SB cyclists waiting for Geary): `lz ∈ [-24.5, -20.3]`, full SB half `cx - road_half .. cx`.
        emit_road_rect(m, key, bh, cx - road_half + 0.15, cx - 0.15, -24.5, -20.3, 2.0, jlift, green, SurfaceKind::BikeLane, sem_flags::JUNCTION);
        emit_road_rect(m, key, bh, cx - road_half + 0.15, cx - 0.15, -20.45, -20.25, 2.0, jlift + 0.002, white, SurfaceKind::Marking, sem_flags::JUNCTION);
        emit_bike_symbol(m, key, bh, cx - 0.5 * road_half, -22.4, sym_len, false, false, jlift + 0.003, white);

        // South approach (NB cyclists waiting for Geary): `lz ∈ [+20.3, +24.5]`, full NB half `cx .. cx + road_half`.
        emit_road_rect(m, key, bh, cx + 0.15, cx + road_half - 0.15, 20.3, 24.5, 2.0, jlift, green, SurfaceKind::BikeLane, sem_flags::JUNCTION);
        emit_road_rect(m, key, bh, cx + 0.15, cx + road_half - 0.15, 20.25, 20.45, 2.0, jlift + 0.002, white, SurfaceKind::Marking, sem_flags::JUNCTION);
        emit_bike_symbol(m, key, bh, cx + 0.5 * road_half, 22.4, sym_len, true, false, jlift + 0.003, white);

        // Dashed green conflict-zone lane extensions across the Geary intersection (`lz ∈ [-19.5, +19.5]`):
        let mut z = -18.5_f64;
        while z < 17.5 {
            let ze = (z + 1.4).min(18.5);
            for &(u0, u1) in &[(sb_u0, sb_u1), (nb_u0, nb_u1)] {
                emit_road_rect(m, key, bh, u0, u1, z, ze, 1.5, jlift, green, SurfaceKind::BikeLane, sem_flags::JUNCTION);
            }
            z += 2.8;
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

/// Emit horizontal block-letter word (`"BUS"` / `"ONLY"`) along Geary Blvd (`X` axis).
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
    let letter_w = 0.42_f64;
    let letter_gap = 0.14_f64;
    let total_w = chars.len() as f64 * letter_w + (chars.len() - 1) as f64 * letter_gap;
    let dir_fwd = if westbound { -1.0_f64 } else { 1.0 }; // along X
    let dir_right = if westbound { -1.0_f64 } else { 1.0 }; // along Z (WB driver's right = North `-Z`, EB right = South `+Z`)

    for (ci, ch) in chars.into_iter().enumerate() {
        let r0 = -0.5 * total_w + ci as f64 * (letter_w + letter_gap);
        for &(gx0, gy0, gx1, gy1) in glyph_rects(ch) {
            let z0 = lz_center + dir_right * (r0 + gx0 * letter_w);
            let z1 = lz_center + dir_right * (r0 + gx1 * letter_w);
            let x0 = lx_center + dir_fwd * ((gy0 - 0.5) * letter_h);
            let x1 = lx_center + dir_fwd * ((gy1 - 0.5) * letter_h);
            emit_local_marking_quad(
                m,
                key,
                bh,
                [
                    (x0.min(x1), z0.min(z1)),
                    (x0.max(x1), z0.min(z1)),
                    (x0.max(x1), z0.max(z1)),
                    (x0.min(x1), z0.max(z1)),
                ],
                lift,
                rgb,
                SurfaceKind::Marking,
                0,
            );
        }
    }
}

fn glyph_rects(ch: char) -> &'static [(f64, f64, f64, f64)] {
    const T: f64 = 0.22;
    const H: f64 = 0.13;
    match ch {
        'B' => &[
            (0.0, 0.0, T, 1.0),
            (0.0, 1.0 - H, 0.88, 1.0),
            (0.0, 0.5 - 0.5 * H, 0.88, 0.5 + 0.5 * H),
            (0.0, 0.0, 0.88, H),
            (1.0 - T, 0.54, 1.0, 1.0 - H),
            (1.0 - T, H, 1.0, 0.46),
        ],
        'U' => &[
            (0.0, H, T, 1.0),
            (1.0 - T, H, 1.0, 1.0),
            (0.0, 0.0, 1.0, H),
        ],
        'S' => &[
            (0.0, 1.0 - H, 1.0, 1.0),
            (0.0, 0.5 - 0.5 * H, 1.0, 0.5 + 0.5 * H),
            (0.0, 0.0, 1.0, H),
            (0.0, 0.5, T, 1.0),
            (1.0 - T, 0.0, 1.0, 0.5),
        ],
        'O' => &[
            (0.0, 0.0, T, 1.0),
            (1.0 - T, 0.0, 1.0, 1.0),
            (0.0, 1.0 - H, 1.0, 1.0),
            (0.0, 0.0, 1.0, H),
        ],
        'N' => &[
            (0.0, 0.0, T, 1.0),
            (1.0 - T, 0.0, 1.0, 1.0),
            (T, 0.60, 0.48, 0.88),
            (0.38, 0.36, 0.62, 0.64),
            (0.52, 0.12, 1.0 - T, 0.40),
        ],
        'L' => &[(0.0, 0.0, T, 1.0), (0.0, 0.0, 1.0, H)],
        'Y' => &[
            (0.0, 0.55, T, 1.0),
            (1.0 - T, 0.55, 1.0, 1.0),
            (0.0, 0.46, 1.0, 0.58),
            (0.5 - 0.5 * T, 0.0, 0.5 + 0.5 * T, 0.52),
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
    }
}
