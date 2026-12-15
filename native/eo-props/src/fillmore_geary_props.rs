//! Fillmore Street Bridge & Geary Boulevard (Steiner to Webster, 340 m) 100% native `eo-props`
//! street trees, cast-iron tree grates, SFMTA color-capped parking meters, DataSF inverted-U
//! bike rack rows, 4K transit & corner street furniture, `L4` outer storefront streetlights,
//! North Geary `NO STOPPING` regulatory signage, and Muni 22 Fillmore Bridge overhead catenary.
//!
//! Honors `--no-fillmore-geary-detail` (`eo_landmarks::fillmore_geary_detail::enabled()`): when
//! disabled, every hook is a strict no-op restoring prior output bit-for-bit.
//!
//! Every street dimension and clearance comes from `eo_data::CaStandards` (`PropsWorld::std` and
//! `StreetOptions`) and real-world public datasets already shipped in the repository:
//! - DataSF Public Works StreetTreeSF (`public/data/sf/sf-tree-sizes.json.gz`, `tree_survey`)
//! - DataSF SFMTA Parking Meter Inventory (`public/data/sf/sf-parking.json.gz`, `parking_census`)
//! - DataSF Sidewalk Bike Racks (`21` surveyed inverted-U clusters around Fillmore & Geary)
//! - SFMTA / SF Better Streets Plan standards (`street-tree-basin-sf`, `sidewalk-edge-zone-sf`,
//!   `sidewalk-throughway-zone-sf`, `curb-height-sf-standard`, `sign-mounting-height-urban`).
//!
//! Cross-crate contracts (locked on the swarm board `#15`, `#17`, `#19`, `#20`, `#21`):
//! - `Model::ParkingMeter` (`10`) encodes SFMTA cap color directly in `Prop::variant`:
//!   `0 = Grey`, `1 = Yellow`, `2 = Green`, `3 = Red`, `4 = Blue`, `5 = White`.
//! - Fillmore Bridge deck (`254466689`): roadway `lx ∈ [-7.40, +6.40]`, West brick sidewalk
//!   `lx ∈ [-12.20, -7.40]` (outer fascia `-12.55`, trolley masts `-12.41`), East brick sidewalk
//!   `lx ∈ [+6.40, +11.20]` (outer fascia `+11.55`, trolley masts `+11.41`).
//! - Geary sunken trench & slim retaining walls (`|lx| <= 138`, `|lz| < 20.5`): strictly ZERO
//!   trees, ZERO tree grates, ZERO parking meters, ZERO bike racks, ZERO duplicate median poles
//!   (`8× L1` median twin-arm poles stay in `eo-landmarks::fillmore_geary_detail`).
//! - North Geary Rapid `38/38R` red bus lane (`|lx| <= 138`, `lz ∈ [-25.5, 0.0]`): strictly ZERO
//!   parking meters and ZERO parked cars.

use crate::clearance::{self, Extent};
use crate::overhead::{OverheadTile, TrolleyGauge, Wire, WireKind, WireSystem, owner_of};
use crate::{Live, Model, Prop, PropsWorld, TilePlacement, station_at};
use eo_data::parking_census::{MeterState, MeterUse, ParkingCensus};
use eo_landmarks::fillmore_geary_detail::{
    FILLMORE_BRIDGE_N_SURVEYED, FILLMORE_BRIDGE_S_SURVEYED,
};
use eo_street::plan::Entry;
use std::cell::Cell;
use std::f64::consts::{FRAC_PI_2, PI, TAU};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU8, Ordering};

// ---------------------------------------------------------------------------
// SFMTA ParkingMeter cap-color `Prop::variant` contract (`eo-render/src/props_draw.wgsl`)
// ---------------------------------------------------------------------------

pub const METER_CAP_GREY: u16 = 0;
pub const METER_CAP_YELLOW: u16 = 1;
pub const METER_CAP_GREEN: u16 = 2;
pub const METER_CAP_RED: u16 = 3;
pub const METER_CAP_BLUE: u16 = 4;
pub const METER_CAP_WHITE: u16 = 5;

/// Map a surveyed SFMTA `MeterUse` to the locked `props_draw.wgsl` `ParkingMeter` cap `variant`.
#[inline]
pub fn meter_cap_variant(use_: MeterUse) -> u16 {
    match use_ {
        MeterUse::General | MeterUse::Motorcycle | MeterUse::Unknown => METER_CAP_GREY,
        MeterUse::CommercialLoading => METER_CAP_YELLOW,
        MeterUse::ShortTerm => METER_CAP_GREEN,
        MeterUse::SixWheelLoading | MeterUse::TourBus | MeterUse::BoatTrailer => METER_CAP_RED,
        MeterUse::Accessible => METER_CAP_BLUE,
        MeterUse::PassengerLoading => METER_CAP_WHITE,
    }
}

// ---------------------------------------------------------------------------
// Kill switch & thread-safe test overrides
// ---------------------------------------------------------------------------

// 0 = follow `eo_landmarks::fillmore_geary_detail::enabled()`, 1 = forced off, 2 = forced on.
static OVERRIDE: AtomicU8 = AtomicU8::new(0);

thread_local! {
    static TEST_OVERRIDE: Cell<Option<bool>> = const { Cell::new(None) };
}

/// Explicitly override Fillmore–Geary native props activation (process-wide).
pub fn set_enabled(on: Option<bool>) {
    OVERRIDE.store(
        match on {
            None => 0,
            Some(false) => 1,
            Some(true) => 2,
        },
        Ordering::Relaxed,
    );
}

/// Run `body` with a thread-local Fillmore–Geary props override (restored on unwind).
pub fn with_enabled<R>(on: bool, body: impl FnOnce() -> R) -> R {
    struct Guard(Option<bool>);
    impl Drop for Guard {
        fn drop(&mut self) {
            TEST_OVERRIDE.with(|c| c.set(self.0));
        }
    }
    let prev = TEST_OVERRIDE.with(|c| c.replace(Some(on)));
    let _g = Guard(prev);
    body()
}

/// Whether Fillmore–Geary corridor native props are active (honors `--no-fillmore-geary-detail`).
pub fn enabled() -> bool {
    if let Some(v) = TEST_OVERRIDE.with(Cell::get) {
        return v;
    }
    match OVERRIDE.load(Ordering::Relaxed) {
        1 => false,
        2 => true,
        _ => eo_landmarks::fillmore_geary_detail::enabled(),
    }
}

// ---------------------------------------------------------------------------
// Locked Fillmore–Geary corridor geometry & local architectural frame
// ---------------------------------------------------------------------------

/// Surveyed corridor bounding half-extents (1:1 metres) around Fillmore Bridge center.
const CORRIDOR_HALF_X_M: f64 = 178.0;
const CORRIDOR_HALF_Z_M: f64 = 122.0;

/// Geary underpass trench + retaining-wall exclusion span (1:1 metres).
const TRENCH_HALF_X_M: f64 = 138.0;
const TRENCH_WALL_CLEAR_Z_M: f64 = 20.5;

/// Locked Fillmore Bridge sidewalk & canopy mast X coordinates (`#19`, `#20`, `#21`, 1:1 metres).
const BRIDGE_WEST_OUTER_X: f64 = -12.55;
const BRIDGE_EAST_OUTER_X: f64 = 11.55;
const BRIDGE_WEST_MAST_X: f64 = BRIDGE_WEST_OUTER_X + 0.14; // -12.41
const BRIDGE_EAST_MAST_X: f64 = BRIDGE_EAST_OUTER_X - 0.14; // +11.41
const BRIDGE_WEST_BENCH_X: f64 = -11.85;
const BRIDGE_EAST_BENCH_X: f64 = 10.85;
const BRIDGE_WEST_BIN_X: f64 = -11.75;
const BRIDGE_EAST_BIN_X: f64 = 10.75;
const BRIDGE_WEST_FLAG_X: f64 = -8.05;
const BRIDGE_EAST_FLAG_X: f64 = 7.05;

/// Canopy column / trolley mast layout matching `fillmore_geary_detail.rs` (9 bays over [-9.45, +10.45]).
const CANOPY_Z_LO: f64 = -9.45;
const CANOPY_Z_HI: f64 = 10.45;
const CANOPY_BAYS: usize = 9;
const CANOPY_COL_H: f64 = 3.04;
const CANOPY_MAST_INDICES: [usize; 5] = [1, 3, 5, 7, 8];

/// Minimum Muni 22 Fillmore Bridge overhead trolleybus contact wire height above bridge deck (m);
/// runtime prefers `STREET_OVERHEAD.contactHeightM` (`5.90 m`) for seamless approach continuity.
const MUNI_22_CONTACT_HEIGHT_FALLBACK_M: f64 = 5.90;

/// Neutral-white 3800–4000K LED linear RGB for `L4` outer storefront streetlights.
const L4_LED_LINEAR_RGB: [f32; 3] = [1.0, 0.91, 0.78];

/// Target `L4` outer storefront streetlight height (`H = 8.5–9.2 m`; `lampCobra-v2` is `7.659 m`).
const L4_LAMP_SCALE_Y: f32 = 1.15;

/// Right-handed Fillmore–Geary architectural frame:
/// `+X` = East along Geary Blvd (`u`), `+Z` = South along Fillmore St (`v`).
#[derive(Clone, Copy, Debug)]
pub struct FillmoreFrame {
    pub ox: f64,
    pub oz: f64,
    pub ux: f64,
    pub uz: f64,
    pub vx: f64,
    pub vz: f64,
    pub half_span_m: f64,
    pub gs: f64,
}

impl FillmoreFrame {
    pub fn current() -> Self {
        let gs = eo_data::groundscale::scale();
        let s_end = eo_data::groundscale::plan(FILLMORE_BRIDGE_S_SURVEYED);
        let n_end = eo_data::groundscale::plan(FILLMORE_BRIDGE_N_SURVEYED);
        let ox = 0.5 * (s_end[0] + n_end[0]);
        let oz = 0.5 * (s_end[1] + n_end[1]);
        let sx = s_end[0] - n_end[0];
        let sz = s_end[1] - n_end[1];
        let span = sx.hypot(sz).max(1.0);
        let vx = sx / span;
        let vz = sz / span;
        let ux = vz;
        let uz = -vx;
        Self { ox, oz, ux, uz, vx, vz, half_span_m: 0.5 * (span / gs), gs }
    }

    /// Project world `[x, z]` (scaled plan metres) into 1:1 surveyed local `(lx, lz)`.
    #[inline]
    pub fn to_local(&self, x: f64, z: f64) -> (f64, f64) {
        let dx = x - self.ox;
        let dz = z - self.oz;
        ((dx * self.ux + dz * self.uz) / self.gs, (dx * self.vx + dz * self.vz) / self.gs)
    }

    /// Convert 1:1 surveyed local `(lx, lz)` to world `[x, z]` (scaled plan metres).
    #[inline]
    pub fn to_world(&self, lx: f64, lz: f64) -> [f64; 2] {
        let sx = lx * self.gs;
        let sz = lz * self.gs;
        [self.ox + self.ux * sx + self.vx * sz, self.oz + self.uz * sx + self.vz * sz]
    }

    /// Fast O(1) rejection for tiles completely outside the Fillmore–Geary corridor.
    #[inline]
    pub fn tile_touches_corridor(&self, key: (i32, i32)) -> bool {
        let t = eo_street::STREET_TILE_M;
        let cx = (key.0 as f64 + 0.5) * t;
        let cz = (key.1 as f64 + 0.5) * t;
        let (lx, lz) = self.to_local(cx, cz);
        let tile_pad = (0.75 * t) / self.gs;
        lx.abs() <= CORRIDOR_HALF_X_M + tile_pad && lz.abs() <= CORRIDOR_HALF_Z_M + tile_pad
    }

    /// Prop yaw where local `+Z` points along `(dx, dz)` in local frame (and local `-Z` faces opposite).
    #[inline]
    pub fn yaw_local_plus_z(&self, dx: f64, dz: f64) -> f64 {
        let wx = self.ux * dx + self.vx * dz;
        let wz = self.uz * dx + self.vz * dz;
        wx.atan2(wz)
    }
}

/// Whether `(lx, lz)` lies inside the depressed Geary expressway trench or on the slim trench
/// retaining walls (`|lx| <= 138 m`, `|lz| < 20.5 m`), where trees, grates, meters, bike racks,
/// and duplicate furniture must NEVER be placed.
#[inline]
pub fn in_geary_trench_or_walls(lx: f64, lz: f64) -> bool {
    lx.abs() <= TRENCH_HALF_X_M && lz.abs() < TRENCH_WALL_CLEAR_Z_M
}

/// Whether `(lx, lz)` lies on the Fillmore Street Bridge span (`|lx| <= 18 m`, `|lz| <= 20.5 m`).
#[inline]
pub fn on_fillmore_bridge(lx: f64, lz: f64) -> bool {
    lx.abs() <= 18.0 && lz.abs() <= TRENCH_WALL_CLEAR_Z_M
}

/// Whether `(lx, lz)` lies along the North Geary Rapid `38/38R` terracotta-red bus lane curb
/// (`NO STOPPING`, `|lx| <= 138 m`, `lz ∈ [-25.5, 0.0]`), where ZERO parking meters are permitted.
#[inline]
pub fn in_north_geary_bus_lane(lx: f64, lz: f64) -> bool {
    lx.abs() <= TRENCH_HALF_X_M && lz > -25.5 && lz <= 0.0
}

/// Whether `(lx, lz)` lies inside the SE Geary `38/38R` EB red bus stop zone (`lx ∈ [+28, +61.5]`).
#[inline]
pub fn in_se_geary_bus_stop(lx: f64, lz: f64) -> bool {
    (28.0..=61.5).contains(&lx) && (13.0..=26.0).contains(&lz)
}

/// Whether `(lx, lz)` lies inside the SW Steiner 31-dock Bay Wheels bike-share station footprint
/// (centered at `(-151.65, +38.81)`, `22.32 m` dock row + concrete apron + docked bikes), where
/// street trees, basins, and grates must be suppressed so zero trunks punch through the docks.
#[inline]
pub fn in_sw_steiner_baywheels(lx: f64, lz: f64) -> bool {
    (-154.5..=-149.8).contains(&lx) && (26.2..=51.5).contains(&lz)
}

/// Whether `(lx, lz)` lies inside the Steiner St green Class II bike lane corridor (`lx ≈ -147 m`).
#[inline]
pub fn in_steiner_bike_lane(lx: f64, lz: f64) -> bool {
    (-153.5..=-140.0).contains(&lx) && lz.abs() <= 64.0
}

/// Whether street entry `e` belongs to the Fillmore–Geary corridor (so `basins::entry_basins`
/// emits flush cast-iron `Model::EmbarcaderoTreeGrate` inside every corridor tree basin).
pub fn is_corridor_entry(w: &PropsWorld, e: &Entry) -> bool {
    let seg = w.segment_of(e);
    if !matches!(
        seg.street_name.as_str(),
        "Geary Boulevard" | "Fillmore Street" | "Steiner Street" | "Webster Street"
    ) {
        return false;
    }
    let f = FillmoreFrame::current();
    let mid = station_at(e, 0.5 * e.length, false);
    let (lx, lz) = f.to_local(mid.x, mid.z);
    lx.abs() <= CORRIDOR_HALF_X_M && lz.abs() <= CORRIDOR_HALF_Z_M
}

// ---------------------------------------------------------------------------
// Cached surveyed corridor datasets (loaded once per process from shipped data)
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
struct SurveyedTree {
    lx: f64,
    lz: f64,
    species: String,
    genus: String,
    crown_m: Option<f64>,
    height_m: Option<f64>,
    basin_ft: Option<[f64; 2]>,
}

fn parse_plot_ft(plot: &str) -> Option<[f64; 2]> {
    let s = plot.trim().to_ascii_lowercase();
    let (a, b) = s.split_once('x')?;
    let wa: f64 = a.trim().parse().ok()?;
    let wb: f64 = b.trim().parse().ok()?;
    if (2.5..=8.0).contains(&wa) && (2.5..=8.0).contains(&wb) {
        Some([wa, wb])
    } else {
        None
    }
}

fn corridor_trees() -> &'static [SurveyedTree] {
    static CACHE: OnceLock<Vec<SurveyedTree>> = OnceLock::new();
    CACHE
        .get_or_init(|| {
            let Ok(table) = crate::tree_survey::shared_records() else {
                return Vec::new();
            };
            // Frame in 1:1 surveyed coordinates (TreeRow x/z are pre-groundscale city metres).
            let s_end = FILLMORE_BRIDGE_S_SURVEYED;
            let n_end = FILLMORE_BRIDGE_N_SURVEYED;
            let ox = 0.5 * (s_end[0] + n_end[0]);
            let oz = 0.5 * (s_end[1] + n_end[1]);
            let sx = s_end[0] - n_end[0];
            let sz = s_end[1] - n_end[1];
            let span = sx.hypot(sz).max(1.0);
            let (vx, vz) = (sx / span, sz / span);
            let (ux, uz) = (vz, -vx);

            let mut out = Vec::new();
            for (i, row) in table.trees.iter().enumerate() {
                let dx = row.x - ox;
                let dz = row.z - oz;
                let lx = dx * ux + dz * uz;
                let lz = dx * vx + dz * vz;
                if lx.abs() > 160.0 || lz.abs() > 100.0 {
                    continue;
                }
                let sp = table.species.get(row.species as usize).map(String::as_str).unwrap_or("");
                let sp_low = sp.to_ascii_lowercase();
                if sp.is_empty()
                    || sp_low.contains("stump")
                    || sp_low.contains("vacant")
                    || sp_low.contains("potential site")
                {
                    continue;
                }
                let genus = table.genus(i).to_string();
                let (crown_m, height_m) = match table.size(i) {
                    Some((c, h)) => (Some(c), Some(h)),
                    None => (None, None),
                };
                let basin_ft = row
                    .plot
                    .and_then(|pi| table.plots.get(pi as usize))
                    .and_then(|p| parse_plot_ft(p));
                out.push(SurveyedTree {
                    lx,
                    lz,
                    species: sp.to_string(),
                    genus,
                    crown_m,
                    height_m,
                    basin_ft,
                });
            }
            // Deterministic ordering so deduplication & variant seeding never depend on input order.
            out.sort_by(|a, b| a.lx.total_cmp(&b.lx).then_with(|| a.lz.total_cmp(&b.lz)));
            out
        })
        .as_slice()
}

#[derive(Clone, Copy, Debug)]
struct SurveyedMeter {
    lx: f64,
    lz: f64,
    use_: MeterUse,
    state: MeterState,
    off_street: bool,
    pay_station: bool,
}

fn corridor_meters() -> &'static [SurveyedMeter] {
    static CACHE: OnceLock<Vec<SurveyedMeter>> = OnceLock::new();
    CACHE
        .get_or_init(|| {
            let Ok(paths) = eo_data::DataPaths::discover() else {
                return Vec::new();
            };
            let Ok(census) = ParkingCensus::load(&paths) else {
                return Vec::new();
            };
            let s_end = FILLMORE_BRIDGE_S_SURVEYED;
            let n_end = FILLMORE_BRIDGE_N_SURVEYED;
            let ox = 0.5 * (s_end[0] + n_end[0]);
            let oz = 0.5 * (s_end[1] + n_end[1]);
            let sx = s_end[0] - n_end[0];
            let sz = s_end[1] - n_end[1];
            let span = sx.hypot(sz).max(1.0);
            let (vx, vz) = (sx / span, sz / span);
            let (ux, uz) = (vz, -vx);

            let mut out = Vec::new();
            for m in &census.meters {
                let dx = m.at[0] - ox;
                let dz = m.at[1] - oz;
                let lx = dx * ux + dz * uz;
                let lz = dx * vx + dz * vz;
                if lx.abs() > 170.0 || lz.abs() > 112.0 {
                    continue;
                }
                out.push(SurveyedMeter {
                    lx,
                    lz,
                    use_: m.use_,
                    state: m.state,
                    off_street: m.off_street,
                    pay_station: m.pay_station,
                });
            }
            out.sort_by(|a, b| a.lx.total_cmp(&b.lx).then_with(|| a.lz.total_cmp(&b.lz)));
            out
        })
        .as_slice()
}

/// Surveyed DataSF Sidewalk Inverted-U Bike Rack clusters (`21` real clusters in the Fillmore–Geary
/// corridor, sourced from DataSF Bicycle Parking Racks open dataset, PDDL 1.0).
/// Fields: `(lx, lz, racks, align_east_west, outward_sign)` in 1:1 surveyed local metres.
/// Three North Geary addresses whose parcel-centroid geocodes landed inside the frontage/wall band
/// (`1720 Geary`, `1849 Geary`, `1881 Geary`) are seated cleanly on the outer North Geary sidewalk
/// furnishing zone (`lz = -22.20 m`) preserving `sidewalk-throughway-zone-sf` (`1.829 m`).
#[derive(Clone, Copy, Debug)]
struct BikeRackCluster {
    lx: f64,
    lz: f64,
    racks: u8,
    /// True = row runs East–West along Geary/Post curb; false = North–South along Fillmore/Steiner/Webster.
    along_x: bool,
    /// Outward normal sign away from carriageway (`-1.0` = North/West, `+1.0` = South/East).
    outward: f64,
}

const DATASF_BIKE_RACKS: [BikeRackCluster; 21] = [
    BikeRackCluster { lx: -58.04, lz: 22.80, racks: 5, along_x: true, outward: 1.0 },     // 1849 GEARY BLVD (SW outer sidewalk, odd=S)
    BikeRackCluster { lx: 27.88, lz: -22.20, racks: 1, along_x: true, outward: -1.0 },    // 1720 Geary Blvd (NE AMC outer sidewalk)
    BikeRackCluster { lx: -63.72, lz: -22.20, racks: 2, along_x: true, outward: -1.0 },   // 1849 Geary (NW outer sidewalk)
    BikeRackCluster { lx: 13.33, lz: 23.46, racks: 2, along_x: true, outward: 1.0 },      // 1795 Geary Blvd (SE Fillmore corner)
    BikeRackCluster { lx: -168.00, lz: 22.80, racks: 3, along_x: true, outward: 1.0 },    // 1901 Geary (SW west of Steiner)
    BikeRackCluster { lx: -125.07, lz: -22.20, racks: 3, along_x: true, outward: -1.0 },  // 1881 Geary (NW outer sidewalk)
    BikeRackCluster { lx: -6.80, lz: 92.71, racks: 1, along_x: false, outward: -1.0 },    // 1515 FILLMORE ST (Fillmore S West walk)
    BikeRackCluster { lx: 7.40, lz: -102.00, racks: 1, along_x: false, outward: 1.0 },    // 1714 FILLMORE ST (Fillmore N East walk)
    BikeRackCluster { lx: -6.80, lz: 47.70, racks: 1, along_x: false, outward: -1.0 },    // 1539 FILLMORE ST (Fillmore S West walk)
    BikeRackCluster { lx: -6.80, lz: -65.35, racks: 1, along_x: false, outward: -1.0 },   // 1669 Fillmore Street (Fillmore N West walk)
    BikeRackCluster { lx: -6.80, lz: 84.50, racks: 2, along_x: false, outward: -1.0 },    // 1521 Fillmore (Fillmore S West walk)
    BikeRackCluster { lx: -6.80, lz: 78.50, racks: 1, along_x: false, outward: -1.0 },    // 1525 Fillmore Street (Fillmore S West walk)
    BikeRackCluster { lx: 7.40, lz: 94.52, racks: 1, along_x: false, outward: 1.0 },      // 1520 FILLMORE ST (Fillmore S East walk)
    BikeRackCluster { lx: 168.00, lz: -95.46, racks: 2, along_x: true, outward: -1.0 },   // 1770 Post Street (Post E of Webster)
    BikeRackCluster { lx: 102.00, lz: -81.50, racks: 1, along_x: true, outward: 1.0 },    // 1825 Post st. (Post S sidewalk)
    BikeRackCluster { lx: 109.50, lz: -81.50, racks: 4, along_x: true, outward: 1.0 },    // 1825A Post Street (Post S sidewalk)
    BikeRackCluster { lx: -58.10, lz: -81.50, racks: 1, along_x: true, outward: 1.0 },    // 1949 POST ST (Post S sidewalk)
    BikeRackCluster { lx: 66.54, lz: -81.50, racks: 3, along_x: true, outward: 1.0 },     // 1881 POST ST (AMC Kabuki Post frontage)
    BikeRackCluster { lx: 139.20, lz: 23.20, racks: 2, along_x: false, outward: -1.0 },   // 1489 Webster Street (SE Webster corner)
    BikeRackCluster { lx: -139.60, lz: 24.00, racks: 4, along_x: false, outward: 1.0 },   // 1589 Steiner Street (SW Steiner corner)
    BikeRackCluster { lx: -139.60, lz: 60.56, racks: 2, along_x: false, outward: 1.0 },   // 1550 Steiner (Steiner E sidewalk)
];

// ---------------------------------------------------------------------------
// Locked bench & transit shelter poses (shared with `eo-app/src/corridor_life.rs`)
// ---------------------------------------------------------------------------

/// One locked native bench/shelter placement (exposed for deterministic verification tests).
#[derive(Clone, Copy, Debug)]
pub struct TransitSeatSpec {
    pub id: &'static str,
    pub model: Model,
    pub lx: f64,
    pub lz: f64,
    /// Local `(dx, dz)` direction of local `+Z` (backrest / back glass; seat faces `-Z`).
    pub back_local: [f64; 2],
    pub on_bridge: bool,
    pub bridge_side: f64,
}

pub const LOCKED_SEATS: [TransitSeatSpec; 8] = [
    TransitSeatSpec {
        id: "bridge-west-north",
        model: Model::Bench,
        lx: BRIDGE_WEST_BENCH_X,
        lz: -5.20,
        back_local: [-1.0, 0.0],
        on_bridge: true,
        bridge_side: -1.0,
    },
    TransitSeatSpec {
        id: "bridge-west-south-0",
        model: Model::Bench,
        lx: BRIDGE_WEST_BENCH_X,
        lz: 4.65,
        back_local: [-1.0, 0.0],
        on_bridge: true,
        bridge_side: -1.0,
    },
    TransitSeatSpec {
        id: "bridge-west-south-1",
        model: Model::Bench,
        lx: BRIDGE_WEST_BENCH_X,
        lz: 5.75,
        back_local: [-1.0, 0.0],
        on_bridge: true,
        bridge_side: -1.0,
    },
    TransitSeatSpec {
        id: "bridge-east-north",
        model: Model::Bench,
        lx: BRIDGE_EAST_BENCH_X,
        lz: -5.20,
        back_local: [1.0, 0.0],
        on_bridge: true,
        bridge_side: 1.0,
    },
    TransitSeatSpec {
        id: "bridge-east-south",
        model: Model::Bench,
        lx: BRIDGE_EAST_BENCH_X,
        lz: 5.20,
        back_local: [1.0, 0.0],
        on_bridge: true,
        bridge_side: 1.0,
    },
    TransitSeatSpec {
        id: "nw-geary-shelter",
        model: Model::TransitShelter,
        lx: -27.40,
        lz: -23.40,
        back_local: [0.0, -1.0],
        on_bridge: false,
        bridge_side: 0.0,
    },
    TransitSeatSpec {
        id: "se-geary-shelter",
        model: Model::TransitShelter,
        lx: 48.00,
        lz: 23.40,
        back_local: [0.0, 1.0],
        on_bridge: false,
        bridge_side: 0.0,
    },
    TransitSeatSpec {
        id: "se-geary-webster-bench",
        model: Model::Bench,
        lx: 78.60,
        lz: 23.40,
        back_local: [0.0, 1.0],
        on_bridge: false,
        bridge_side: 0.0,
    },
];

// ---------------------------------------------------------------------------
// Elevation & clearance helpers
// ---------------------------------------------------------------------------

/// Exact Fillmore Bridge roadway deck top elevation at surveyed `lz` (uses `eo-structures`
/// `deck_surface_at("254466689", ...)` when available, falling back smoothly to the bridge ends).
pub fn bridge_deck_y(
    w: &PropsWorld,
    clear: Option<&eo_structures::StructureWorld>,
    f: &FillmoreFrame,
    probe_lx: f64,
    lz: f64,
) -> f64 {
    let clamped_lz = lz.clamp(-f.half_span_m, f.half_span_m);
    let p = f.to_world(probe_lx, clamped_lz);
    if let Some((ry, _)) = clear.and_then(|s| s.deck_surface_at("254466689", p[0], p[1])) {
        return ry;
    }
    // Centerline probe fallback (in case `probe_lx` lies outside an un-widened 3.05 m deck).
    let pc = f.to_world(0.0, clamped_lz);
    if let Some((ry, _)) = clear.and_then(|s| s.deck_surface_at("254466689", pc[0], pc[1])) {
        return ry;
    }
    let n_pt = eo_data::groundscale::plan(FILLMORE_BRIDGE_N_SURVEYED);
    let s_pt = eo_data::groundscale::plan(FILLMORE_BRIDGE_S_SURVEYED);
    let y_n = w.street.surface_at(n_pt[0], n_pt[1], None);
    let y_s = w.street.surface_at(s_pt[0], s_pt[1], None);
    let t = ((clamped_lz + f.half_span_m) / (2.0 * f.half_span_m)).clamp(0.0, 1.0);
    let lin = y_n + (y_s - y_n) * t;
    let under = f.to_world(0.0, 0.0);
    let under_y = w.street.surface_at(under[0], under[1], None);
    // Keep at least CA MUTCD 14'-0" (`4.267 m`) + girder depth headroom above sunken Geary roadbed.
    let mid_min = under_y + 4.72;
    let lift = (mid_min - 0.5 * (y_n + y_s)).max(0.0);
    let arch = (PI * t).sin();
    lin + lift * arch * arch
}

/// Exact Fillmore Bridge pedestrian sidewalk top elevation (`deck_y + curb-height-sf-standard`).
pub fn bridge_sidewalk_y(
    w: &PropsWorld,
    clear: Option<&eo_structures::StructureWorld>,
    f: &FillmoreFrame,
    side: f64,
    lz: f64,
) -> f64 {
    let probe_lx = if side < 0.0 { -3.0 } else { 3.0 };
    bridge_deck_y(w, clear, f, probe_lx, lz) + w.street.o.curb_face_height
}

fn on_carriageway_or_ramp(w: &PropsWorld, x: f64, z: f64, r: f64) -> bool {
    let ramp_r = (w.std.detectable_warning_depth * 0.5).max(0.30);
    w.roadway.hit(x, z, r).is_some()
        || w.roadway.ramp_hit(x, z, ramp_r)
        || matches!(
            w.street.paved_layer_at(x, z),
            Some(eo_street::Layer::Carriageway | eo_street::Layer::Ramp)
        )
}

fn near_building(w: &PropsWorld, x: f64, z: f64, r: f64) -> bool {
    let b = &w.street.buildings;
    b.contains(x, z)
        || b.contains(x + r, z)
        || b.contains(x - r, z)
        || b.contains(x, z + r)
        || b.contains(x, z - r)
}

fn blocked_by_structures(
    clear: Option<&eo_structures::StructureWorld>,
    x: f64,
    z: f64,
    r: f64,
    y0: f64,
    y1: f64,
) -> bool {
    clear.is_some_and(|s| clearance::blocked(s, &Extent { x, z, r, y0, y1 }, None))
}

/// Verify at least `CaStandards` `sidewalk-throughway-zone-sf` (`default` 1.829 m) unobstructed
/// pedestrian clear path exists behind a furnishing-zone fixture along outward unit vector `(ox, oz)`.
fn throughway_clear(
    w: &PropsWorld,
    x: f64,
    z: f64,
    ox: f64,
    oz: f64,
    prop_half_depth: f64,
    min_clear_m: f64,
) -> bool {
    let steps = 4usize;
    for k in 1..=steps {
        let d = prop_half_depth + min_clear_m * (k as f64 / steps as f64);
        let px = x + ox * d;
        let pz = z + oz * d;
        if w.street.buildings.contains(px, pz) {
            return false;
        }
        if matches!(w.street.paved_layer_at(px, pz), Some(eo_street::Layer::Carriageway)) {
            return false;
        }
    }
    true
}

// ---------------------------------------------------------------------------
// Pass 1: Trench, retaining-wall, bridge & North Geary bus-lane exclusions
// ---------------------------------------------------------------------------

fn apply_exclusions(f: &FillmoreFrame, out: &mut TilePlacement) {
    let signal_lum_bases: Vec<[u64; 3]> = out
        .fittings
        .iter()
        .filter_map(|fit| match fit {
            crate::signals::Fitting::Luminaire { pole } => Some(pole.map(f64::to_bits)),
            _ => None,
        })
        .collect();
    let mut dropped_lamp_bases: Vec<[u64; 3]> = Vec::new();

    out.props.retain_mut(|p| {
        let (lx, lz) = f.to_local(p.pos[0], p.pos[2]);
        if lx.abs() > CORRIDOR_HALF_X_M || lz.abs() > CORRIDOR_HALF_Z_M {
            return true;
        }

        // 1. Strictly ZERO street trees, palms, basins, or grates inside Geary trench / retaining
        //    walls (`|lz| < 20.5`), on Fillmore Bridge (`|lx| <= 18, |lz| <= 20.5`), or inside the
        //    SW Steiner 31-dock Bay Wheels station footprint.
        if matches!(
            p.model,
            Model::Tree | Model::Palm | Model::TreeBasin | Model::EmbarcaderoTreeGrate
        ) && (in_geary_trench_or_walls(lx, lz)
            || on_fillmore_bridge(lx, lz)
            || in_sw_steiner_baywheels(lx, lz))
        {
            return false;
        }

        // 2. Strictly ZERO parking meters or pay stations along North Geary Rapid red bus lane,
        //    inside Geary trench / retaining walls, on Fillmore Bridge, or in SE red bus stop.
        if matches!(p.model, Model::ParkingMeter | Model::PayStation)
            && (in_north_geary_bus_lane(lx, lz)
                || in_geary_trench_or_walls(lx, lz)
                || on_fillmore_bridge(lx, lz)
                || in_se_geary_bus_stop(lx, lz))
        {
            return false;
        }

        // 3. Keep depressed Geary trench & slim retaining walls (`|lz| < 20.5`) clear of stray
        //    furniture, bike racks, and duplicate median lamps (preserving center-median
        //    guide/regulatory `SignPost`/`SignPlate` at `|lz| <= 2.2` and `eo-landmarks` `L1` poles).
        if in_geary_trench_or_walls(lx, lz) {
            let stray_trench_prop = matches!(
                p.model,
                Model::Hydrant
                    | Model::SfAwssHydrant
                    | Model::WasteBin
                    | Model::SfBigbellyBin
                    | Model::Bench
                    | Model::TransitShelter
                    | Model::BusStopFlag
                    | Model::BikeRack
                    | Model::Planter
                    | Model::Mailbox
                    | Model::NewsBox
                    | Model::Bollard
                    | Model::CafeSet
                    | Model::SandwichBoard
                    | Model::Standpipe
                    | Model::LampCobra
                    | Model::LampBanner
                    | Model::LampHistoric
                    | Model::LampEmbarcadero
            );
            if stray_trench_prop {
                if matches!(
                    p.model,
                    Model::LampCobra | Model::LampBanner | Model::LampHistoric | Model::LampEmbarcadero
                ) {
                    dropped_lamp_bases.push(p.pos.map(f64::to_bits));
                }
                return false;
            }
        }

        // 4. Clear generic furniture on Fillmore Bridge sidewalks so our locked native bridge
        //    benches, Bigbelly bins, and Muni 22 flags seat cleanly without duplicates.
        if on_fillmore_bridge(lx, lz)
            && matches!(
                p.model,
                Model::Bench
                    | Model::TransitShelter
                    | Model::BusStopFlag
                    | Model::WasteBin
                    | Model::SfBigbellyBin
                    | Model::Hydrant
                    | Model::SfAwssHydrant
                    | Model::BikeRack
            )
        {
            return false;
        }

        // 5. Clear generic Geary outer-sidewalk lamps so our `16× L4` streetlights own the
        //    frontage lighting rhythm cleanly (preserving signal-mounted combination luminaires).
        if lx.abs() <= 135.0
            && (20.5..=25.5).contains(&lz.abs())
            && matches!(p.model, Model::LampCobra | Model::LampBanner | Model::LampHistoric)
            && !signal_lum_bases.contains(&p.pos.map(f64::to_bits))
        {
            dropped_lamp_bases.push(p.pos.map(f64::to_bits));
            return false;
        }

        // 6. Clear generic transit shelters / benches within 4.5 m of our locked NW & SE Geary stops.
        if matches!(p.model, Model::TransitShelter | Model::Bench | Model::BusStopFlag) {
            let near_locked = LOCKED_SEATS
                .iter()
                .filter(|s| !s.on_bridge)
                .any(|s| (lx - s.lx).hypot(lz - s.lz) < 4.5);
            if near_locked {
                return false;
            }
        }

        // 7. Upgrade generic corridor hydrants & waste bins to shipped 4K SF models.
        if p.model == Model::Hydrant {
            p.model = Model::SfAwssHydrant;
            p.scale = [1.0, 1.0, 1.0];
        } else if p.model == Model::WasteBin {
            p.model = Model::SfBigbellyBin;
            p.scale = [1.0, 1.0, 1.0];
        }

        true
    });

    if !dropped_lamp_bases.is_empty() {
        out.lights.retain(|l| !dropped_lamp_bases.contains(&l.base.map(f64::to_bits)));
    }

    // Also suppress any distant impostor fate (`out.trees`) inside the Geary trench/walls/bridge/Bay Wheels.
    for (_, at) in &mut out.trees {
        if let Some(pt) = *at {
            let (lx, lz) = f.to_local(pt[0], pt[1]);
            if in_geary_trench_or_walls(lx, lz)
                || on_fillmore_bridge(lx, lz)
                || in_sw_steiner_baywheels(lx, lz)
            {
                *at = None;
            }
        }
    }

    // Keep Geary sunken trench, North Geary Rapid red bus lane, SE red bus stop, Steiner green
    // Class II bike lane, and SW Fillmore crosswalk daylighting free of static parked cars.
    out.parked.retain(|c| {
        let (lx, lz) = f.to_local(c.pos[0], c.pos[2]);
        if in_steiner_bike_lane(lx, lz) {
            return false;
        }
        if lx.abs() > TRENCH_HALF_X_M {
            return true;
        }
        if lz.abs() < 12.5 {
            return false;
        }
        if lz > -22.5 && lz < -12.0 {
            return false;
        }
        if in_se_geary_bus_stop(lx, lz) {
            return false;
        }
        if (-14.5..=-6.0).contains(&lx) && (12.0..=23.5).contains(&lz) {
            return false;
        }
        true
    });
}

// ---------------------------------------------------------------------------
// Pass 2: DataSF surveyed street trees (`Model::Tree` + `arbor`) + cast-iron grates
// ---------------------------------------------------------------------------

fn tree_variant_and_scale(t: &SurveyedTree, arbor_on: bool, seed_idx: usize) -> (u16, [f32; 3]) {
    let species_list = crate::eztree::street_tree_species().ok();
    let table = crate::arbor::species::SpeciesTable::get().ok();
    let form_name = table
        .and_then(|st| st.street_form(&t.species))
        .unwrap_or_else(|| match t.genus.as_str() {
            "Platanus" => "street-canopy",
            "Eucalyptus" | "Liquidambar" => "street-high",
            "Podocarpus" | "Afrocarpus" => "street-ash",
            "Prunus" => "street-round",
            "Ficus" => "street-full",
            _ => "street-oak",
        });

    let base_idx = species_list
        .and_then(|list| list.iter().position(|s| s == form_name))
        .unwrap_or(0);

    // Species-authentic default dimensions when DBH allometry is unavailable or placeholder.
    let (def_crown, def_height) = match t.genus.as_str() {
        "Platanus" => (6.4, 10.6),
        "Eucalyptus" => (5.2, 11.8),
        "Podocarpus" | "Afrocarpus" => (3.8, 7.6),
        "Prunus" => (4.4, 6.2),
        "Fraxinus" => (5.4, 8.8),
        "Pyrus" => (4.2, 7.4),
        "Lophostemon" => (5.2, 9.2),
        "Liquidambar" => (5.2, 10.4),
        "Ficus" => (5.6, 8.6),
        _ => (4.6, 8.0),
    };
    let jitter = ((seed_idx as f64 * 0.618_033_988_7).fract() - 0.5) * 0.14;
    let target_h = t.height_m.unwrap_or(def_height).clamp(4.8, 13.5) * (1.0 + jitter * 0.5);
    let target_c = t.crown_m.unwrap_or(def_crown).clamp(2.8, 8.2) * (1.0 - jitter * 0.35);

    let (c_scale, h_scale) = match crate::eztree::ez_species(form_name) {
        Ok(sp) => {
            let hs = if sp.height_m > 0.1 {
                (target_h / sp.height_m).clamp(0.55, 1.30)
            } else {
                0.90
            };
            let cw = 2.0 * sp.max_half_crown_m;
            let cs = if cw > 0.5 {
                (target_c / cw).clamp(0.55, 1.25)
            } else {
                0.85
            };
            (cs as f32, hs as f32)
        }
        Err(_) => (0.85, 0.90),
    };

    let variant = if arbor_on {
        if let Some(taxon) = crate::arbor::taxon_for(&t.genus, Some(&t.species)) {
            let h = crate::arbor::instance_hash(t.lx, t.lz) as usize;
            let arbor_var = (h + seed_idx * 3) % crate::arbor::VARIANTS;
            crate::arbor::tag_variant(base_idx as u16, taxon, arbor_var)
        } else {
            base_idx as u16
        }
    } else {
        base_idx as u16
    };

    (variant, [c_scale, h_scale, c_scale])
}

/// Basin `[across, along]` (metres) from `CaStandards` `street-tree-basin-sf`, optionally
/// honoring a surveyed DataSF plot size (`3x3`..`5x5` ft) within the standard bounds.
fn corridor_basin_dims(w: &PropsWorld, plot_ft: Option<[f64; 2]>) -> [f64; 2] {
    let t = &w.std.tree_basin;
    let min_across = t[0][1];
    let min_along = t[0][2];
    let max_across = t[t.len() - 1][1];
    let max_along = t[t.len() - 1][2];
    if let Some([ft_a, ft_b]) = plot_ft {
        let a = (ft_a * 0.3048).clamp(min_across, max_across);
        let b = (ft_b * 0.3048).clamp(min_along, max_along);
        [a, b]
    } else {
        // Default commercial arterial corridor basin (4×4 ft class in `street-tree-basin-sf`).
        [t[2][1], t[2][2]]
    }
}

fn push_basin_and_grate(
    w: &PropsWorld,
    x: f64,
    z: f64,
    yaw: f64,
    dims: [f64; 2],
    out: &mut TilePlacement,
) {
    let [across, along] = dims;
    let (sy, cy) = yaw.sin_cos();
    let (tx, tz) = (sy, cy);
    let (nx, nz) = (cy, -sy);
    let (ha, hc) = (0.5 * along, 0.5 * across);
    let at = |a: f64, c: f64| w.ground(x + tx * a + nx * c, z + tz * a + nz * c);
    let corners = [(-ha, at(-ha, -hc)), (-ha, at(-ha, hc)), (ha, at(ha, -hc)), (ha, at(ha, hc))];
    let (back, front) = (at(-ha, 0.0), at(ha, 0.0));
    let slope = if along > 0.1 { ((front - back) / along).clamp(-0.35, 0.35) } else { 0.0 };
    let y = corners.iter().map(|&(a, g)| g - a * slope).fold(f64::MIN, f64::max) + w.street.o.marking_lift;

    let has_basin = out
        .props
        .iter()
        .any(|p| p.model == Model::TreeBasin && (p.pos[0] - x).hypot(p.pos[2] - z) < 0.75);
    if !has_basin {
        out.props.push(Prop {
            model: Model::TreeBasin,
            pos: [x, y, z],
            yaw,
            scale: [across as f32, 1.0, along as f32],
            variant: crate::basins::encode(slope, 0.0),
            live: Live::None,
        });
    }

    let has_grate = out
        .props
        .iter()
        .any(|p| p.model == Model::EmbarcaderoTreeGrate && (p.pos[0] - x).hypot(p.pos[2] - z) < 0.75);
    if !has_grate {
        let grate_d = 2.0 * crate::embarcadero_props::TREE_GRATE_RADIUS_M;
        let sx = ((across * 0.92) / grate_d).clamp(0.45, 0.95) as f32;
        let sz = ((along * 0.92) / grate_d).clamp(0.45, 0.95) as f32;
        out.props.push(Prop {
            model: Model::EmbarcaderoTreeGrate,
            pos: [x, y + 0.004, z],
            yaw,
            scale: [sx, 1.0, sz],
            variant: 0,
            live: Live::None,
        });
    }
}

fn plan_datasf_trees_and_grates(
    w: &PropsWorld,
    key: (i32, i32),
    clear: Option<&eo_structures::StructureWorld>,
    f: &FillmoreFrame,
    out: &mut TilePlacement,
) {
    let arbor_on = crate::arbor::enabled();
    let geary_basin_yaw = f.ux.atan2(f.uz);
    let fillmore_basin_yaw = f.vx.atan2(f.vz);

    // 1. Place every surveyed DataSF corridor tree not already placed on an outer sidewalk.
    for (ti, t) in corridor_trees().iter().enumerate() {
        // Strictly reject trench / retaining wall / bridge / SW Steiner Bay Wheels points.
        if in_geary_trench_or_walls(t.lx, t.lz)
            || on_fillmore_bridge(t.lx, t.lz)
            || in_sw_steiner_baywheels(t.lx, t.lz)
        {
            continue;
        }
        // Along Geary (`|lx| <= 135`, outside Fillmore N/S approaches), strictly enforce outer
        // storefront sidewalks `|lz| ∈ [21.5, 25.5]`.
        let along_geary = t.lx.abs() <= 135.0 && t.lz.abs() <= 27.0;
        let along_fillmore = t.lx.abs() <= 18.0 && t.lz.abs() >= 22.5;
        let along_cross = t.lx.abs() > 135.0 && t.lz.abs() >= 21.5;
        if !(along_geary || along_fillmore || along_cross) {
            continue;
        }
        if along_geary && !(21.5..=25.5).contains(&t.lz.abs()) {
            continue;
        }

        // Probe tiny sidewalk-safe nudges only if the raw DataSF point grazes a curb or building.
        let (nudge_dir_x, nudge_dir_z) = if along_geary {
            (0.0, if t.lz < 0.0 { -1.0 } else { 1.0 })
        } else {
            (if t.lx < 0.0 { -1.0 } else { 1.0 }, 0.0)
        };
        let mut seat: Option<([f64; 2], f64, f64)> = None;
        for &d in &[0.0_f64, 0.35, -0.35, 0.70, -0.70] {
            let nlx = t.lx + nudge_dir_x * d;
            let nlz = t.lz + nudge_dir_z * d;
            if in_geary_trench_or_walls(nlx, nlz)
                || on_fillmore_bridge(nlx, nlz)
                || in_sw_steiner_baywheels(nlx, nlz)
            {
                continue;
            }
            if along_geary && !(21.5..=25.5).contains(&nlz.abs()) {
                continue;
            }
            let pt = f.to_world(nlx, nlz);
            if eo_street::tile_key(pt[0], pt[1]) != key {
                continue;
            }
            if near_building(w, pt[0], pt[1], 0.45) || on_carriageway_or_ramp(w, pt[0], pt[1], 0.35) {
                continue;
            }
            // Keep clear of locked transit shelters so no trunk pierces a shelter roof.
            if LOCKED_SEATS
                .iter()
                .filter(|s| s.model == Model::TransitShelter)
                .any(|s| (nlx - s.lx).hypot(nlz - s.lz) < 3.0)
            {
                continue;
            }
            seat = Some((pt, nlx, nlz));
            break;
        }
        let Some((pt, nlx, nlz)) = seat else { continue };

        // Deduplicate against already-placed trees (from `furniture/mod.rs` or earlier records).
        if out.props.iter().any(|p| {
            matches!(p.model, Model::Tree | Model::Palm)
                && (p.pos[0] - pt[0]).hypot(p.pos[2] - pt[1]) < 3.2
        }) {
            continue;
        }

        let ty = w.ground(pt[0], pt[1]);
        let (variant, scale) = tree_variant_and_scale(t, arbor_on, ti);
        let approx_h = (scale[1] as f64) * 10.0;
        if blocked_by_structures(clear, pt[0], pt[1], 0.40, ty, ty + approx_h) {
            continue;
        }

        let yaw = ((crate::arbor::instance_hash(nlx, nlz) & 0xffff) as f64 / 65536.0) * TAU;
        out.props.push(Prop {
            model: Model::Tree,
            pos: [pt[0], ty - 0.04, pt[1]],
            yaw,
            scale,
            variant,
            live: Live::None,
        });

        let basin_yaw = if along_geary { geary_basin_yaw } else { fillmore_basin_yaw };
        let dims = corridor_basin_dims(w, t.basin_ft);
        push_basin_and_grate(w, pt[0], pt[1], basin_yaw, dims, out);
    }

    // 2. Guarantee EVERY surviving outer-sidewalk corridor street tree carries a flush cast-iron grate.
    let existing_trees: Vec<([f64; 2], f64)> = out
        .props
        .iter()
        .filter(|p| matches!(p.model, Model::Tree | Model::Palm))
        .filter_map(|p| {
            let (lx, lz) = f.to_local(p.pos[0], p.pos[2]);
            if lx.abs() <= 160.0 && lz.abs() <= 100.0 && !in_geary_trench_or_walls(lx, lz) {
                let byaw = if lx.abs() <= 135.0 && lz.abs() <= 27.0 {
                    geary_basin_yaw
                } else {
                    fillmore_basin_yaw
                };
                Some(([p.pos[0], p.pos[2]], byaw))
            } else {
                None
            }
        })
        .collect();
    let default_dims = corridor_basin_dims(w, None);
    for (pt, byaw) in existing_trees {
        push_basin_and_grate(w, pt[0], pt[1], byaw, default_dims, out);
    }
}

// ---------------------------------------------------------------------------
// Pass 3: SFMTA surveyed parking meters (`Model::ParkingMeter`, `variant 0..5`)
// ---------------------------------------------------------------------------

fn plan_sfmta_parking_meters(
    w: &PropsWorld,
    key: (i32, i32),
    clear: Option<&eo_structures::StructureWorld>,
    f: &FillmoreFrame,
    out: &mut TilePlacement,
) {
    let meters = corridor_meters();
    if meters.is_empty() {
        return;
    }

    // 1. Apply exact SFMTA cap color `variant` to every surviving corridor `Model::ParkingMeter`.
    for p in &mut out.props {
        if p.model != Model::ParkingMeter {
            continue;
        }
        let (lx, lz) = f.to_local(p.pos[0], p.pos[2]);
        if lx.abs() > 170.0 || lz.abs() > 112.0 {
            continue;
        }
        if let Some(m) = meters
            .iter()
            .filter(|m| !m.off_street && !m.pay_station)
            .min_by(|a, b| (a.lx - lx).hypot(a.lz - lz).total_cmp(&(b.lx - lx).hypot(b.lz - lz)))
            .filter(|m| (m.lx - lx).hypot(m.lz - lz) <= 4.0)
        {
            p.variant = meter_cap_variant(m.use_);
        }
    }

    // 2. Place missing surveyed legal corridor meters along South Geary (`1801–1847` SW &
    //    `1711–1747` SE outside the SE red bus stop) and Fillmore St N/S metered curbs.
    let edge_off = w.std.kerb_vertical_offset.max(w.street.o.curb_top_width + 0.20);
    let yaw_south_geary = f.yaw_local_plus_z(0.0, 1.0); // +Z South (building), -Z North (curb/street)
    let yaw_fillmore_w = f.yaw_local_plus_z(-1.0, 0.0); // +Z West (building), -Z East (curb/street)
    let yaw_fillmore_e = f.yaw_local_plus_z(1.0, 0.0);  // +Z East (building), -Z West (curb/street)

    for m in meters {
        if m.off_street || m.pay_station {
            continue;
        }
        // Strictly ZERO meters along North Geary Rapid red bus lane, inside trench, on bridge,
        // or inside the SE red bus stop.
        if in_north_geary_bus_lane(m.lx, m.lz)
            || in_geary_trench_or_walls(m.lx, m.lz)
            || on_fillmore_bridge(m.lx, m.lz)
            || in_se_geary_bus_stop(m.lx, m.lz)
        {
            continue;
        }

        let on_south_geary = m.lx.abs() <= 135.0 && (20.5..=26.0).contains(&m.lz);
        let on_fillmore_ns = m.lx.abs() <= 12.0 && m.lz.abs() >= 26.0 && m.lz.abs() <= 108.0;
        if !on_south_geary && !on_fillmore_ns {
            continue;
        }

        // On Fillmore N/S, keep strictly active/temporarily-inactive/blue meters.
        // On South Geary, also include surveyed `1801` Yellow, `1847` Blue, and `1711–1729` SE Grey
        // stalls matching Sheet 6 (`bp_06`).
        let allowed_state = matches!(m.state, MeterState::Active | MeterState::TemporarilyInactive)
            || m.use_ == MeterUse::Accessible
            || (on_south_geary
                && matches!(m.state, MeterState::Unmetered)
                && (m.use_ == MeterUse::CommercialLoading
                    || (m.lx >= 17.0 && m.lx <= 115.0 && m.use_ == MeterUse::General)));
        if !allowed_state {
            continue;
        }

        // Skip if a meter already stands for this surveyed post (prevents longitudinal fallback
        // nudges from duplicating an existing curb-edge meter 2.3 m away).
        let already_present = out.props.iter().any(|p| {
            if !matches!(p.model, Model::ParkingMeter | Model::PayStation) {
                return false;
            }
            let (plx, plz) = f.to_local(p.pos[0], p.pos[2]);
            if on_south_geary {
                (plx - m.lx).abs() < 2.2 && (20.5..=26.5).contains(&plz)
            } else {
                (plx - m.lx).hypot(plz - m.lz) < 2.2
            }
        });
        if already_present {
            continue;
        }

        let (yaw, candidates): (f64, Vec<(f64, f64)>) = if on_south_geary {
            // Exact interpolated South Geary outer curb (`254466693` SE & `1416025530` SW):
            // seat meter cleanly 0.45 m behind the drawn curb face inside the furnishing edge zone.
            let curb_z = if m.lx < 0.0 {
                21.69 + (-m.lx / 110.38).clamp(0.0, 1.0) * 0.30
            } else {
                20.16 - (m.lx / 146.39).clamp(0.0, 1.0) * 0.13
            };
            let z_min = TRENCH_WALL_CLEAR_Z_M + 0.10;
            let z_edge = (curb_z + edge_off.max(0.45)).clamp(z_min, 24.4);
            let mut cands = vec![
                (m.lx, z_edge),
                (m.lx, (z_edge + 0.30).clamp(z_min, 24.5)),
                (m.lx, (curb_z + 0.35).clamp(z_min, 24.4)),
            ];
            // For The Fillmore commercial loading zone (`1801–1811 Geary`), prefer curb-edge shifts
            // strictly west of the SW corner ADA ramp flare (`lx ≈ -14.05 m`) so all 6 surveyed
            // Yellow commercial meters seat cleanly on flat sidewalk 0.45 m behind the SW curb.
            if m.use_ == MeterUse::CommercialLoading && (-42.0..=-8.0).contains(&m.lx) {
                for &dx in &[-3.60_f64, -3.75, -3.90] {
                    cands.push((m.lx + dx, z_edge));
                    cands.push((m.lx + dx, (z_edge + 0.30).clamp(z_min, 24.5)));
                }
            }
            cands.push((m.lx, m.lz.clamp(z_min, 24.5)));
            (yaw_south_geary, cands)
        } else {
            let y = if m.lx < 0.0 { yaw_fillmore_w } else { yaw_fillmore_e };
            let sgn = if m.lx < 0.0 { -1.0 } else { 1.0 };
            (
                y,
                vec![
                    (m.lx, m.lz),
                    (m.lx + sgn * 0.45, m.lz),
                    (m.lx + sgn * 0.90, m.lz),
                    (m.lx - sgn * 0.35, m.lz),
                ],
            )
        };

        for (clx, clz) in candidates {
            if in_geary_trench_or_walls(clx, clz)
                || in_north_geary_bus_lane(clx, clz)
                || on_fillmore_bridge(clx, clz)
                || in_se_geary_bus_stop(clx, clz)
            {
                continue;
            }
            let pt = f.to_world(clx, clz);
            if eo_street::tile_key(pt[0], pt[1]) != key {
                continue;
            }
            // A parking meter post is ~6 cm wide: verify it sits cleanly off the carriageway,
            // strictly on non-ramp pavement (`paved_layer_at`), and clear of the ramp lip by its post radius.
            let meter_blocked = w.roadway.hit(pt[0], pt[1], 0.22).is_some()
                || w.roadway.ramp_hit(pt[0], pt[1], 0.08)
                || matches!(
                    w.street.paved_layer_at(pt[0], pt[1]),
                    Some(eo_street::Layer::Carriageway | eo_street::Layer::Ramp)
                )
                || near_building(w, pt[0], pt[1], 0.25);
            if meter_blocked {
                continue;
            }
            let min_meter_gap = if m.use_ == MeterUse::CommercialLoading && (-13.0..=-8.0).contains(&m.lx) {
                1.40
            } else {
                2.20
            };
            let too_close = out.props.iter().any(|p| {
                let d = (p.pos[0] - pt[0]).hypot(p.pos[2] - pt[1]);
                match p.model {
                    Model::ParkingMeter | Model::PayStation => d < min_meter_gap,
                    Model::Tree | Model::Palm => d < 0.85,
                    Model::SfAwssHydrant | Model::Hydrant => d < 1.20,
                    Model::TransitShelter | Model::SfBigbellyBin | Model::Bench => d < 1.35,
                    _ => d < 0.55,
                }
            });
            if too_close {
                continue;
            }
            let y = w.ground(pt[0], pt[1]);
            if blocked_by_structures(clear, pt[0], pt[1], 0.18, y, y + 1.35) {
                continue;
            }
            out.props.push(Prop {
                model: Model::ParkingMeter,
                pos: [pt[0], y, pt[1]],
                yaw,
                scale: [1.0, 1.0, 1.0],
                variant: meter_cap_variant(m.use_),
                live: Live::None,
            });
            break;
        }
    }
}

// ---------------------------------------------------------------------------
// Pass 4: 21 DataSF Sidewalk Inverted-U Bike Rack Rows (`Model::BikeRack`)
// ---------------------------------------------------------------------------

fn plan_datasf_bike_racks(
    w: &PropsWorld,
    key: (i32, i32),
    clear: Option<&eo_structures::StructureWorld>,
    f: &FillmoreFrame,
    out: &mut TilePlacement,
) {
    // `bikeRack-4k-v1.glb` holds 3 galvanized inverted-U staples at 0.9 m o.c. (1.94 m wide × 0.72 m deep).
    const RACK_HALF_DEPTH_M: f64 = 0.36;
    const DOUBLE_CLUSTER_PITCH_M: f64 = 2.70; // 3 staples × 0.90 m o.c. = continuous 0.9 m staple pitch!
    let throughway = w.std.sidewalk_throughway; // `sidewalk-throughway-zone-sf.default` (1.829 m)
    let ada_min = w.std.throughway_min;         // `sidewalk-throughway-zone-sf.alleyOrAdaMin` (1.219 m)

    for c in &DATASF_BIKE_RACKS {
        if in_geary_trench_or_walls(c.lx, c.lz) || on_fillmore_bridge(c.lx, c.lz) {
            continue;
        }
        // `1..=3` racks -> 1 native 3-staple unit; `4..=5` racks -> 2 units end-to-end at `2.70 m` (`0.9 m o.c.`).
        let offsets: &[f64] = if c.racks >= 4 {
            &[-0.5 * DOUBLE_CLUSTER_PITCH_M, 0.5 * DOUBLE_CLUSTER_PITCH_M]
        } else {
            &[0.0]
        };

        let (yaw, out_dx, out_dz, along_dx, along_dz) = if c.along_x {
            (f.yaw_local_plus_z(0.0, c.outward), 0.0, c.outward, 1.0, 0.0)
        } else {
            (f.yaw_local_plus_z(c.outward, 0.0), c.outward, 0.0, 0.0, 1.0)
        };
        let out_wx = f.ux * out_dx + f.vx * out_dz;
        let out_wz = f.uz * out_dx + f.vz * out_dz;

        for &off in offsets {
            let base_lx = c.lx + along_dx * off;
            let base_lz = c.lz + along_dz * off;
            // Try exact position first, then small furnishing-zone nudges along/across the walk.
            let mut placed = false;
            for &(da, dc) in &[
                (0.0, 0.0),
                (0.0, -0.45),
                (0.0, 0.45),
                (1.2, 0.0),
                (-1.2, 0.0),
                (0.0, -0.95),
                (0.0, 0.95),
                (2.2, 0.0),
                (-2.2, 0.0),
            ] {
                let nlx = base_lx + along_dx * da + out_dx * dc;
                let nlz = base_lz + along_dz * da + out_dz * dc;
                if in_geary_trench_or_walls(nlx, nlz) || on_fillmore_bridge(nlx, nlz) {
                    continue;
                }
                let pt = f.to_world(nlx, nlz);
                if eo_street::tile_key(pt[0], pt[1]) != key {
                    continue;
                }
                if on_carriageway_or_ramp(w, pt[0], pt[1], 0.40) || near_building(w, pt[0], pt[1], 0.45) {
                    continue;
                }
                // Preserve `sidewalk-throughway-zone-sf` (`1.829 m` default, falling back to ADA min only
                // if a narrow cross-street walk cannot physically fit 1.829 m + 0.72 m).
                let clear_ok = throughway_clear(w, pt[0], pt[1], out_wx, out_wz, RACK_HALF_DEPTH_M, throughway)
                    || throughway_clear(w, pt[0], pt[1], -out_wx, -out_wz, RACK_HALF_DEPTH_M, throughway)
                    || throughway_clear(w, pt[0], pt[1], out_wx, out_wz, RACK_HALF_DEPTH_M, ada_min);
                if !clear_ok {
                    continue;
                }
                let overlap = out.props.iter().any(|p| {
                    let d = (p.pos[0] - pt[0]).hypot(p.pos[2] - pt[1]);
                    match p.model {
                        Model::BikeRack => d < 2.10,
                        Model::Tree | Model::Palm | Model::TreeBasin | Model::EmbarcaderoTreeGrate => d < 1.35,
                        Model::SfAwssHydrant | Model::Hydrant => d < 1.40,
                        Model::TransitShelter => d < 2.60,
                        Model::Bench | Model::SfBigbellyBin => d < 1.35,
                        Model::ParkingMeter => d < 0.95,
                        _ => d < 0.75,
                    }
                });
                if overlap {
                    continue;
                }
                let y = w.ground(pt[0], pt[1]);
                if blocked_by_structures(clear, pt[0], pt[1], 0.95, y, y + 1.0) {
                    continue;
                }
                out.props.push(Prop {
                    model: Model::BikeRack,
                    pos: [pt[0], y, pt[1]],
                    yaw,
                    scale: [1.0, 1.0, 1.0],
                    variant: 0,
                    live: Live::None,
                });
                placed = true;
                break;
            }
            let _ = placed;
        }
    }
}

// ---------------------------------------------------------------------------
// Pass 5: Native 4K Transit Furniture, 4-Corner Hydrants/Bins, 16× L4 Lamps & Signs
// ---------------------------------------------------------------------------

fn plan_furniture_lamps_and_signs(
    w: &PropsWorld,
    key: (i32, i32),
    clear: Option<&eo_structures::StructureWorld>,
    f: &FillmoreFrame,
    out: &mut TilePlacement,
) {
    // 1. Locked Fillmore Bridge + NW/SE Geary Muni benches & transit shelters (`LOCKED_SEATS`).
    for s in &LOCKED_SEATS {
        let pt = f.to_world(s.lx, s.lz);
        if eo_street::tile_key(pt[0], pt[1]) != key {
            continue;
        }
        let y = if s.on_bridge {
            bridge_sidewalk_y(w, clear, f, s.bridge_side, s.lz)
        } else {
            if on_carriageway_or_ramp(w, pt[0], pt[1], 0.35) || near_building(w, pt[0], pt[1], 0.35) {
                continue;
            }
            w.ground(pt[0], pt[1])
        };
        let yaw = f.yaw_local_plus_z(s.back_local[0], s.back_local[1]);
        out.props.push(Prop {
            model: s.model,
            pos: [pt[0], y, pt[1]],
            yaw,
            scale: [1.0, 1.0, 1.0],
            variant: 0,
            live: Live::None,
        });
    }

    // 2. Fillmore Bridge Muni 22 Bigbelly bins & stop flags (seated on exact `bridge_sidewalk_y`).
    let bridge_props: [(Model, f64, f64, [f64; 2], f64); 4] = [
        (Model::SfBigbellyBin, BRIDGE_WEST_BIN_X, 9.00, [-1.0, 0.0], -1.0),
        (Model::SfBigbellyBin, BRIDGE_EAST_BIN_X, 9.00, [1.0, 0.0], 1.0),
        (Model::BusStopFlag, BRIDGE_WEST_FLAG_X, -9.60, [-1.0, 0.0], -1.0),
        (Model::BusStopFlag, BRIDGE_EAST_FLAG_X, 9.60, [1.0, 0.0], 1.0),
    ];
    for &(model, lx, lz, back, side) in &bridge_props {
        let pt = f.to_world(lx, lz);
        if eo_street::tile_key(pt[0], pt[1]) != key {
            continue;
        }
        let y = bridge_sidewalk_y(w, clear, f, side, lz);
        out.props.push(Prop {
            model,
            pos: [pt[0], y, pt[1]],
            yaw: f.yaw_local_plus_z(back[0], back[1]),
            scale: [1.0, 1.0, 1.0],
            variant: 0,
            live: Live::None,
        });
    }

    // 3. NW & SE Geary Muni 38/38R stop flags & flanking Bigbelly solar waste stations.
    let stop_ancillary: [(Model, f64, f64, [f64; 2]); 5] = [
        (Model::BusStopFlag, -24.20, -21.85, [0.0, -1.0]),   // NW 38/38R WB flag
        (Model::SfBigbellyBin, -30.60, -22.50, [0.0, -1.0]), // NW 38/38R WB Bigbelly
        (Model::BusStopFlag, 51.20, 22.10, [0.0, 1.0]),      // SE 38/38R EB flag
        (Model::SfBigbellyBin, 44.50, 23.00, [0.0, 1.0]),    // SE 38/38R EB Bigbelly
        (Model::BusStopFlag, 81.40, 22.15, [0.0, 1.0]),      // SE Webster-side stop flag
    ];
    for &(model, lx, lz, back) in &stop_ancillary {
        let pt = f.to_world(lx, lz);
        if eo_street::tile_key(pt[0], pt[1]) != key {
            continue;
        }
        if on_carriageway_or_ramp(w, pt[0], pt[1], 0.25) || near_building(w, pt[0], pt[1], 0.30) {
            continue;
        }
        let y = w.ground(pt[0], pt[1]);
        if blocked_by_structures(clear, pt[0], pt[1], 0.45, y, y + 2.9) {
            continue;
        }
        out.props.push(Prop {
            model,
            pos: [pt[0], y, pt[1]],
            yaw: f.yaw_local_plus_z(back[0], back[1]),
            scale: [1.0, 1.0, 1.0],
            variant: 0,
            live: Live::None,
        });
    }

    // 4. 4-Corner SF white AWSS fire hydrants & Bigbelly waste stations (NW, NE AMC, SW Fillmore, SE).
    let corners: [(f64, f64, f64, f64, [f64; 2]); 4] = [
        (-15.6, -21.8, -18.2, -22.3, [0.0, -1.0]), // NW Fillmore & Geary
        (15.6, -21.8, 18.2, -22.3, [0.0, -1.0]),   // NE Fillmore & Geary (AMC Kabuki)
        (-15.4, 22.4, -18.0, 23.2, [0.0, 1.0]),    // SW Fillmore & Geary (The Fillmore)
        (15.8, 22.2, 18.4, 23.0, [0.0, 1.0]),      // SE Fillmore & Geary (Fillmore Center)
    ];
    for &(hx, hz, bx, bz, back) in &corners {
        let yaw = f.yaw_local_plus_z(back[0], back[1]);
        // Hydrant
        let hpt = f.to_world(hx, hz);
        if eo_street::tile_key(hpt[0], hpt[1]) == key
            && !on_carriageway_or_ramp(w, hpt[0], hpt[1], 0.22)
            && !near_building(w, hpt[0], hpt[1], 0.28)
            && !out.props.iter().any(|p| {
                matches!(p.model, Model::SfAwssHydrant | Model::Hydrant)
                    && (p.pos[0] - hpt[0]).hypot(p.pos[2] - hpt[1]) < 4.5
            })
        {
            let hy = w.ground(hpt[0], hpt[1]);
            if !blocked_by_structures(clear, hpt[0], hpt[1], 0.28, hy, hy + 0.95) {
                out.props.push(Prop {
                    model: Model::SfAwssHydrant,
                    pos: [hpt[0], hy, hpt[1]],
                    yaw,
                    scale: [1.0, 1.0, 1.0],
                    variant: 0,
                    live: Live::None,
                });
            }
        }
        // Bigbelly waste/recycling duo
        let bpt = f.to_world(bx, bz);
        if eo_street::tile_key(bpt[0], bpt[1]) == key
            && !on_carriageway_or_ramp(w, bpt[0], bpt[1], 0.30)
            && !near_building(w, bpt[0], bpt[1], 0.35)
            && !out.props.iter().any(|p| {
                matches!(p.model, Model::SfBigbellyBin | Model::WasteBin)
                    && (p.pos[0] - bpt[0]).hypot(p.pos[2] - bpt[1]) < 4.5
            })
        {
            let by = w.ground(bpt[0], bpt[1]);
            if !blocked_by_structures(clear, bpt[0], bpt[1], 0.65, by, by + 1.35) {
                out.props.push(Prop {
                    model: Model::SfBigbellyBin,
                    pos: [bpt[0], by, bpt[1]],
                    yaw,
                    scale: [1.0, 1.0, 1.0],
                    variant: 0,
                    live: Live::None,
                });
            }
        }
    }

    // 5. `16×` Outer Storefront Sidewalk `L4` Streetlights (`H = 8.81 m`, `3800–4000K` LED):
    //    4 Fillmore × Geary corners + 6 North outer sidewalk + 6 South outer sidewalk.
    //    Never duplicate existing signal-mounted corner luminaires or `L1` Geary median poles!
    let fur = w.furniture();
    let cobra_spec = fur.js.consts.lamp_head["district"];
    let l4_head_h = cobra_spec.height_m * L4_LAMP_SCALE_Y as f64;
    let l4_reach = cobra_spec.reach_m;
    let l4_sites: [(f64, f64, [f64; 2], bool); 16] = [
        // 4 Fillmore × Geary outer corners (skip if a SignalPole luminaire already stands within 6.5 m)
        (-13.8, -21.6, [0.0, -1.0], true),
        (13.8, -21.6, [0.0, -1.0], true),
        (-13.8, 22.3, [0.0, 1.0], true),
        (13.8, 22.1, [0.0, 1.0], true),
        // 6 North outer storefront sidewalk `L4` poles (`lz ≈ -21.45`, arm reaches South over bus lane)
        (-122.0, -21.45, [0.0, -1.0], false),
        (-86.0, -21.45, [0.0, -1.0], false),
        (-48.0, -21.45, [0.0, -1.0], false),
        (48.0, -21.45, [0.0, -1.0], false),
        (86.0, -21.45, [0.0, -1.0], false),
        (122.0, -21.45, [0.0, -1.0], false),
        // 6 South outer storefront sidewalk `L4` poles (arm reaches North over Geary EB frontage)
        (-122.0, 22.40, [0.0, 1.0], false),
        (-86.0, 22.40, [0.0, 1.0], false),
        (-48.0, 22.40, [0.0, 1.0], false),
        (54.5, 21.85, [0.0, 1.0], false), // shifted +6.5 m from SE shelter at +48.0
        (86.0, 21.85, [0.0, 1.0], false),
        (122.0, 21.85, [0.0, 1.0], false),
    ];
    for &(lx0, lz0, back, is_corner) in &l4_sites {
        let yaw = f.yaw_local_plus_z(back[0], back[1]);
        for &dx in &[0.0_f64, 2.2, -2.2, 4.0, -4.0] {
            let nlx = lx0 + dx;
            let pt = f.to_world(nlx, lz0);
            if eo_street::tile_key(pt[0], pt[1]) != key {
                continue;
            }
            if on_carriageway_or_ramp(w, pt[0], pt[1], 0.22) || near_building(w, pt[0], pt[1], 0.30) {
                continue;
            }
            if is_corner {
                let has_signal_lum = out.props.iter().any(|p| {
                    matches!(p.model, Model::SignalPole | Model::LampCobra | Model::LampHistoric | Model::LampBanner)
                        && (p.pos[0] - pt[0]).hypot(p.pos[2] - pt[1]) < 6.5
                });
                if has_signal_lum {
                    break;
                }
            }
            let overlap = out.props.iter().any(|p| {
                let d = (p.pos[0] - pt[0]).hypot(p.pos[2] - pt[1]);
                match p.model {
                    Model::Tree | Model::Palm => d < 3.0,
                    Model::TransitShelter => d < 3.5,
                    Model::LampCobra | Model::LampHistoric | Model::LampBanner => d < 10.0,
                    Model::BikeRack | Model::SfBigbellyBin | Model::SfAwssHydrant => d < 1.2,
                    _ => d < 0.65,
                }
            });
            if overlap {
                continue;
            }
            let y = w.ground(pt[0], pt[1]);
            if blocked_by_structures(clear, pt[0], pt[1], 0.35, y, y + l4_head_h + 0.4) {
                continue;
            }
            let pos = [pt[0], y, pt[1]];
            out.props.push(Prop {
                model: Model::LampCobra,
                pos,
                yaw,
                scale: [1.0, L4_LAMP_SCALE_Y, 1.0],
                variant: 0,
                live: Live::None,
            });
            let toward = [-yaw.sin(), -yaw.cos()];
            let head = [pos[0] + toward[0] * l4_reach, pos[1] + l4_head_h, pos[2] + toward[1] * l4_reach];
            let mut light = fur.luminaire(head, pos, l4_head_h, Model::LampCobra);
            light.colour_linear = L4_LED_LINEAR_RGB;
            out.lights.push(light);
            break;
        }
    }

    // 6. North Geary Rapid bus lane `NO STOPPING ANY TIME` (`towAway`) signs (Photo 05, facing WB traffic).
    let face_tow = w
        .js
        .signs
        .faces
        .iter()
        .position(|s| s == "towAway")
        .or_else(|| w.js.signs.faces.iter().position(|s| s == "noParking"))
        .unwrap_or(0) as u16;
    let post_bottom = w.std.sign_mount_min;
    let post_r = w.js.consts["signPostRadiusM"].as_f64().unwrap_or(0.03);
    // Face oncoming WB traffic (east-facing `+u`, slightly angled toward the frontage lane).
    let yaw_face_wb = f.yaw_local_plus_z(1.0, 0.0);
    let sign_pw = 0.36_f64;
    let sign_ph = 0.54_f64;
    for &(slx, slz) in &[(-36.5_f64, -21.40_f64), (-95.0, -21.40), (36.5, -21.40), (95.0, -21.40)] {
        let pt = f.to_world(slx, slz);
        if eo_street::tile_key(pt[0], pt[1]) != key {
            continue;
        }
        if on_carriageway_or_ramp(w, pt[0], pt[1], 0.18) || near_building(w, pt[0], pt[1], 0.25) {
            continue;
        }
        if out
            .props
            .iter()
            .any(|p| matches!(p.model, Model::SignPost) && (p.pos[0] - pt[0]).hypot(p.pos[2] - pt[1]) < 6.0)
        {
            continue;
        }
        let sy = w.ground(pt[0], pt[1]);
        let top = post_bottom + sign_ph;
        if blocked_by_structures(clear, pt[0], pt[1], 0.25, sy, sy + top) {
            continue;
        }
        let lean = crate::signs::post_lean_xz(pt[0], pt[1]);
        let h_mid = post_bottom + 0.5 * sign_ph;
        out.props.push(Prop {
            model: Model::SignPost,
            pos: [pt[0], sy, pt[1]],
            yaw: yaw_face_wb,
            scale: [1.0, top as f32, 1.0],
            variant: crate::signs::pack_post_lean_variant(lean),
            live: Live::None,
        });
        out.props.push(Prop {
            model: Model::SignPlate,
            pos: [
                pt[0] + lean[0] * h_mid + yaw_face_wb.sin() * post_r,
                sy + h_mid,
                pt[1] + lean[1] * h_mid + yaw_face_wb.cos() * post_r,
            ],
            yaw: yaw_face_wb,
            scale: [sign_pw as f32, sign_ph as f32, 1.0],
            variant: face_tow,
            live: Live::None,
        });
    }
}

// ---------------------------------------------------------------------------
// Public entry points: `plan_tile` (`lib.rs`) & `plan_bridge_catenary` (`overhead.rs`)
// ---------------------------------------------------------------------------

/// Plan all Fillmore–Geary corridor native street props, trees, cast-iron grates, SFMTA
/// color-capped meters, DataSF bike rack rows, `L4` streetlights, and trench/bus-lane exclusions
/// for 128 m tile `key`. O(1) no-op outside Fillmore–Geary or when `--no-fillmore-geary-detail`.
pub fn plan_tile(
    w: &PropsWorld,
    key: (i32, i32),
    clear: Option<&eo_structures::StructureWorld>,
    out: &mut TilePlacement,
) {
    if !enabled() {
        return;
    }
    let f = FillmoreFrame::current();
    if !f.tile_touches_corridor(key) {
        return;
    }

    apply_exclusions(&f, out);
    plan_datasf_trees_and_grates(w, key, clear, &f, out);
    plan_sfmta_parking_meters(w, key, clear, &f, out);
    plan_datasf_bike_racks(w, key, clear, &f, out);
    plan_furniture_lamps_and_signs(w, key, clear, &f, out);
}

/// Emit native Muni Route 22 twin `H = 5.9 m` trolleybus overhead contact wires, cross-span
/// support cables anchored to the 10 Fillmore Bridge canopy trolley masts, and thin insulated
/// hangers into `OverheadTile` (rendered natively via `props_wires.wgsl`).
///
/// Uses authentic published trolleybus wire radii from `TrolleyGauge::get()`
/// (`data/trolley-overhead-gauge.json`: 4/0 grooved copper contact `6.12 mm`, 8 mm steel span
/// & hanger rope `4.0 mm`) and recalibrates any pre-existing thick legacy bridge-junction
/// trolley wires in the bridge zone so overhead lines stay gossamer-thin and never slash like
/// black beams across Fillmore views.
/// O(1) no-op outside the Fillmore Bridge tile or when `--no-fillmore-geary-detail`.
pub fn plan_bridge_catenary(
    w: &PropsWorld,
    key: (i32, i32),
    clear: Option<&eo_structures::StructureWorld>,
    out: &mut OverheadTile,
) {
    if !enabled() {
        return;
    }
    let f = FillmoreFrame::current();
    if !f.tile_touches_corridor(key) {
        return;
    }

    let oh = crate::overhead::shared(w);
    let pair_half = oh
        .js
        .consts["streetOverhead"]["contactPairHalfGapM"]
        .as_f64()
        .unwrap_or(0.30);
    let contact_h = oh
        .js
        .consts["streetOverhead"]["contactHeightM"]
        .as_f64()
        .unwrap_or(MUNI_22_CONTACT_HEIGHT_FALLBACK_M);
    // Always use published thin `TrolleyGauge` radii (6.12 mm contact, 4.0 mm span/hanger) on
    // Fillmore Bridge so overhead lines match authentic Muni 22 wire gauge even in default `--play-look`.
    let g = TrolleyGauge::get();
    let contact_r = g.contact_r as f32;
    let span_r = g.span_r as f32;
    let hanger_r = g.span_r as f32;

    // Recalibrate pre-existing thick legacy overhead trolley/span/hanger wires spanning the
    // Fillmore Bridge & N/S Fillmore×Geary junctions (`|lx| <= 16 m, |lz| <= 28 m`) to the same
    // authentic `TrolleyGauge` radii so no 24–30 mm legacy cables slash across the bridge or Fillmore.
    for wr in &mut out.wires {
        if wr.points.is_empty() {
            continue;
        }
        let mid = wr.points[wr.points.len() / 2];
        let (lx, lz) = f.to_local(mid[0] as f64, mid[2] as f64);
        if lx.abs() <= 16.0 && lz.abs() <= 28.0 {
            match wr.kind {
                WireKind::Contact => wr.radius_m = wr.radius_m.min(contact_r),
                WireKind::Span | WireKind::Hanger => wr.radius_m = wr.radius_m.min(span_r),
                _ => {}
            }
        }
    }

    let f3 = |lx: f64, y: f64, lz: f64| -> [f32; 3] {
        let p = f.to_world(lx, lz);
        [p[0] as f32, y as f32, p[1] as f32]
    };

    // Smooth lateral lane centers connecting Fillmore N/S trolley runs (`±2.75 m` at `±19.5 m`)
    // cleanly over Fillmore Bridge's outer Muni 22 boarding lanes (`-4.20 m` SB, `+3.40 m` NB).
    let lane_center = |is_nb: bool, lz: f64| -> f64 {
        let approach = if is_nb { 2.75 } else { -2.75 };
        let bridge = if is_nb { 3.40 } else { -4.20 };
        let t = ((lz.abs() - 12.0) / 7.5).clamp(0.0, 1.0);
        let smooth = t * t * (3.0 - 2.0 * t);
        bridge + (approach - bridge) * smooth
    };

    // Longitudinal wire span across Fillmore Bridge (`lz ∈ [-19.5, +19.5]`, 5 spans between mast/ends).
    let bay_len = (CANOPY_Z_HI - CANOPY_Z_LO) / CANOPY_BAYS as f64;
    let mast_zs: [f64; 5] = CANOPY_MAST_INDICES.map(|i| CANOPY_Z_LO + i as f64 * bay_len);
    let cuts: [f64; 7] = [-19.5, mast_zs[0], mast_zs[1], mast_zs[2], mast_zs[3], mast_zs[4], 19.5];

    let contact_y_at = |lx: f64, lz: f64, span_frac: f64| -> f64 {
        let deck = bridge_deck_y(w, clear, &f, lx.clamp(-6.5, 5.5), lz);
        let sag = 0.045 * (PI * span_frac).sin();
        deck + contact_h - sag
    };

    // 1. Two twin pairs (4 parallel 4/0 grooved copper contact wires) spanning Fillmore Bridge continuously.
    for is_nb in [false, true] {
        for &pair_off in &[-pair_half, pair_half] {
            for w_span in cuts.windows(2) {
                let (za, zb) = (w_span[0], w_span[1]);
                let steps = 6usize;
                let mut pts = Vec::with_capacity(steps + 1);
                for k in 0..=steps {
                    let frac = k as f64 / steps as f64;
                    let lz = za + (zb - za) * frac;
                    let lx = lane_center(is_nb, lz) + pair_off;
                    pts.push(f3(lx, contact_y_at(lx, lz, frac), lz));
                }
                let wire = Wire {
                    kind: WireKind::Contact,
                    system: WireSystem::Trolley,
                    points: pts,
                    radius_m: contact_r,
                };
                if owner_of(&wire) == key {
                    out.wires.push(wire);
                }
            }
        }
    }

    // 2. Five transverse 8 mm cross-span support wires anchored onto the 10 canopy trolley masts
    //    (`west_mast_x = -12.41`, `east_mast_x = +11.41`) + 4 thin insulated vertical hangers per span.
    let span_samples = 8usize;
    for &mz in &mast_zs {
        let wy_w = bridge_sidewalk_y(w, clear, &f, -1.0, mz) + CANOPY_COL_H + 2.82;
        let wy_e = bridge_sidewalk_y(w, clear, &f, 1.0, mz) + CANOPY_COL_H + 2.82;
        let wy_mid = bridge_deck_y(w, clear, &f, 0.0, mz) + contact_h + 0.20;
        let span_y = |u: f64| -> f64 {
            let lin = wy_w + (wy_e - wy_w) * u;
            let sag = (0.5 * (wy_w + wy_e) - wy_mid).max(0.08);
            lin - sag * (PI * u).sin()
        };
        let mut pts = Vec::with_capacity(span_samples + 1);
        for k in 0..=span_samples {
            let u = k as f64 / span_samples as f64;
            let lx = BRIDGE_WEST_MAST_X + (BRIDGE_EAST_MAST_X - BRIDGE_WEST_MAST_X) * u;
            pts.push(f3(lx, span_y(u), mz));
        }
        let span_wire = Wire {
            kind: WireKind::Span,
            system: WireSystem::Trolley,
            points: pts,
            radius_m: span_r,
        };
        if owner_of(&span_wire) == key {
            out.wires.push(span_wire);
        }

        // Thin 4 mm insulated hanger droppers linking cross-span cable down to each contact wire.
        for is_nb in [false, true] {
            for &pair_off in &[-pair_half, pair_half] {
                let lx = lane_center(is_nb, mz) + pair_off;
                let u = ((lx - BRIDGE_WEST_MAST_X) / (BRIDGE_EAST_MAST_X - BRIDGE_WEST_MAST_X))
                    .clamp(0.0, 1.0);
                let top_y = span_y(u);
                let bot_y = contact_y_at(lx, mz, 0.0);
                if top_y > bot_y + 0.02 {
                    let hanger = Wire {
                        kind: WireKind::Hanger,
                        system: WireSystem::Trolley,
                        points: vec![f3(lx, top_y, mz), f3(lx, bot_y, mz)],
                        radius_m: hanger_r,
                    };
                    if owner_of(&hanger) == key {
                        out.wires.push(hanger);
                    }
                }
            }
        }
    }
}

// Keep unused-import-free even if FRAC_PI_2 is referenced only in tests.
const _: f64 = FRAC_PI_2;

// ---------------------------------------------------------------------------
// Targeted unit tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn corridor_tiles(f: &FillmoreFrame) -> Vec<(i32, i32)> {
        let mut keys = Vec::new();
        for lx in [-150.0_f64, -75.0, 0.0, 75.0, 150.0] {
            for lz in [-95.0_f64, -22.0, 0.0, 22.0, 95.0] {
                let p = f.to_world(lx, lz);
                keys.push(eo_street::tile_key(p[0], p[1]));
            }
        }
        keys.sort_unstable();
        keys.dedup();
        keys
    }

    #[test]
    fn fillmore_geary_trees_meters_racks_furniture_and_catenary() {
        let paths = eo_data::DataPaths::discover().expect("repo root");
        let w = crate::load_world(&paths).expect("props world");
        let f = FillmoreFrame::current();
        let keys = corridor_tiles(&f);

        let (mut trees, mut grates, mut meters, mut racks, mut benches, mut shelters, mut hydrants, mut bins, mut l4_lamps, mut signal_poles, mut signs) =
            (0usize, 0usize, 0usize, 0usize, 0usize, 0usize, 0usize, 0usize, 0usize, 0usize, 0usize);
        let mut meter_caps = [0usize; 6];
        let mut eucalypt_found = false;

        with_enabled(true, || {
            for &key in &keys {
                let tile = w.plan_tile(key);
                for p in &tile.props {
                    let (lx, lz) = f.to_local(p.pos[0], p.pos[2]);
                    if lx.abs() > CORRIDOR_HALF_X_M || lz.abs() > CORRIDOR_HALF_Z_M {
                        continue;
                    }
                    match p.model {
                        Model::Tree => {
                            assert!(
                                !in_geary_trench_or_walls(lx, lz),
                                "stray tree inside Geary trench/retaining walls at local ({lx:.2}, {lz:.2})"
                            );
                            assert!(
                                !on_fillmore_bridge(lx, lz),
                                "stray tree on Fillmore Bridge at local ({lx:.2}, {lz:.2})"
                            );
                            if (22.0..=38.0).contains(&lx) && (-24.0..=-20.5).contains(&lz) {
                                eucalypt_found = true;
                            }
                            trees += 1;
                        }
                        Model::EmbarcaderoTreeGrate => {
                            assert!(!in_geary_trench_or_walls(lx, lz), "stray grate in trench ({lx:.2}, {lz:.2})");
                            grates += 1;
                        }
                        Model::ParkingMeter => {
                            assert!(
                                !in_north_geary_bus_lane(lx, lz),
                                "illegal parking meter on North Geary Rapid red bus lane at local ({lx:.2}, {lz:.2})"
                            );
                            assert!(
                                !in_geary_trench_or_walls(lx, lz),
                                "illegal parking meter inside Geary trench at local ({lx:.2}, {lz:.2})"
                            );
                            assert!(
                                !in_se_geary_bus_stop(lx, lz),
                                "illegal parking meter inside SE Geary bus stop at local ({lx:.2}, {lz:.2})"
                            );
                            assert!(p.variant <= METER_CAP_WHITE, "invalid meter cap variant {}", p.variant);
                            meter_caps[p.variant as usize] += 1;
                            meters += 1;
                        }
                        Model::BikeRack => {
                            assert!(!in_geary_trench_or_walls(lx, lz), "stray bike rack in trench ({lx:.2}, {lz:.2})");
                            racks += 1;
                        }
                        Model::Bench => benches += 1,
                        Model::TransitShelter => shelters += 1,
                        Model::SfAwssHydrant => hydrants += 1,
                        Model::SfBigbellyBin => bins += 1,
                        Model::LampCobra if lx.abs() <= 135.0 && (20.5..=25.5).contains(&lz.abs()) => {
                            l4_lamps += 1;
                        }
                        Model::SignalPole => signal_poles += 1,
                        Model::SignPlate => signs += 1,
                        _ => {}
                    }
                }
            }
        });

        eprintln!(
            "Fillmore-Geary summary: trees={trees}, grates={grates}, meters={meters} (caps={meter_caps:?}), racks={racks}, benches={benches}, shelters={shelters}, hydrants={hydrants}, bins={bins}, l4_lamps={l4_lamps}, signal_poles={signal_poles}, signs={signs}"
        );
        assert!(trees >= 35, "expected surveyed DataSF corridor trees, got {trees}");
        assert!(eucalypt_found, "expected AMC Kabuki Eucalyptus nicholii trees around +25..+35 m");
        assert!(grates >= 30, "expected flush cast-iron tree grates around corridor basins, got {grates}");
        assert!(meters >= 45, "expected surveyed SFMTA corridor meters, got {meters}");
        assert!(meter_caps[METER_CAP_YELLOW as usize] >= 5, "expected Yellow commercial meters outside The Fillmore, got {:?}", meter_caps);
        assert!(meter_caps[METER_CAP_RED as usize] >= 2, "expected Red 6-wheel truck meters, got {:?}", meter_caps);
        assert!(meter_caps[METER_CAP_GREEN as usize] >= 5, "expected Green 15-30m retail meters, got {:?}", meter_caps);
        assert!(meter_caps[METER_CAP_BLUE as usize] >= 1, "expected Blue ADA meter, got {:?}", meter_caps);
        assert!(meter_caps[METER_CAP_GREY as usize] >= 15, "expected Grey general meters (SE Geary + Fillmore), got {:?}", meter_caps);
        assert!(racks >= 15, "expected DataSF inverted-U bike rack units, got {racks}");
        assert!(benches >= 6, "expected 5 Fillmore Bridge + SE Webster benches, got {benches}");
        assert!(shelters >= 2, "expected NW & SE Geary 38/38R transit shelters, got {shelters}");
        assert!(hydrants >= 4, "expected 4-corner SF AWSS hydrants, got {hydrants}");
        assert!(bins >= 6, "expected bridge + stop + corner Bigbelly stations, got {bins}");
        assert!(l4_lamps >= 10, "expected outer storefront L4 streetlights, got {l4_lamps}");
        assert!(signal_poles >= 20, "expected signalized mast-arm poles across corridor nodes, got {signal_poles}");
        assert!(signs >= 10, "expected corridor regulatory/expressway signs, got {signs}");

        // Verify Fillmore Bridge native overhead trolleybus catenary wires (`H = 5.8 m`).
        let bridge_key = {
            let p = f.to_world(0.0, 0.0);
            eo_street::tile_key(p[0], p[1])
        };
        let (oh_on, oh_off) = (
            with_enabled(true, || crate::overhead::plan_tile(&w, bridge_key)),
            with_enabled(false, || crate::overhead::plan_tile(&w, bridge_key)),
        );
        // Regression assertions: Bay Wheels tree clearance, 6× Fillmore yellow commercial meters,
        // Steiner bike-lane parked car exclusion, and authentic thin Muni 22 catenary wire gauge.
        let mut fillmore_yellow_meters = 0usize;
        with_enabled(true, || {
            for &key in &keys {
                let tile = w.plan_tile(key);
                for p in &tile.props {
                    let (lx, lz) = f.to_local(p.pos[0], p.pos[2]);
                    if matches!(p.model, Model::Tree | Model::Palm | Model::EmbarcaderoTreeGrate | Model::TreeBasin) {
                        assert!(
                            !in_sw_steiner_baywheels(lx, lz),
                            "colliding {:?} inside SW Steiner Bay Wheels station at local ({lx:.2}, {lz:.2})",
                            p.model
                        );
                    }
                    if p.model == Model::ParkingMeter
                        && p.variant == METER_CAP_YELLOW
                        && (-42.0..=-9.5).contains(&lx)
                        && (21.5..=23.5).contains(&lz)
                    {
                        assert!(
                            !near_building(&w, p.pos[0], p.pos[2], 0.10),
                            "Fillmore yellow meter buried in building at ({lx:.2}, {lz:.2})"
                        );
                        fillmore_yellow_meters += 1;
                    }
                }
                for (_, at) in &tile.trees {
                    if let Some(pt) = *at {
                        let (lx, lz) = f.to_local(pt[0], pt[1]);
                        assert!(
                            !in_sw_steiner_baywheels(lx, lz),
                            "stray tree impostor inside SW Steiner Bay Wheels station at ({lx:.2}, {lz:.2})"
                        );
                    }
                }
                for c in &tile.parked {
                    let (lx, lz) = f.to_local(c.pos[0], c.pos[2]);
                    assert!(
                        !in_steiner_bike_lane(lx, lz),
                        "parked car straddling Steiner green bike lane at ({lx:.2}, {lz:.2})"
                    );
                }
            }
        });
        assert_eq!(
            fillmore_yellow_meters, 6,
            "expected all 6 Yellow-capped commercial meters cleanly seated outside The Fillmore (1801–1811 Geary), got {fillmore_yellow_meters}"
        );

        let g = TrolleyGauge::get();
        let mut thin_bridge_wires = 0usize;
        for wr in &oh_on.wires {
            if wr.points.is_empty() {
                continue;
            }
            let mid = wr.points[wr.points.len() / 2];
            let (lx, lz) = f.to_local(mid[0] as f64, mid[2] as f64);
            if lx.abs() <= 16.0 && lz.abs() <= 28.0 {
                match wr.kind {
                    WireKind::Contact => {
                        assert!(
                            wr.radius_m <= g.contact_r as f32 + 1e-4,
                            "oversized Fillmore Bridge contact wire radius {} m (expected <= {} m)",
                            wr.radius_m,
                            g.contact_r
                        );
                        thin_bridge_wires += 1;
                    }
                    WireKind::Span | WireKind::Hanger => {
                        assert!(
                            wr.radius_m <= g.span_r as f32 + 1e-4,
                            "oversized Fillmore Bridge {:?} wire radius {} m (expected <= {} m)",
                            wr.kind,
                            wr.radius_m,
                            g.span_r
                        );
                        thin_bridge_wires += 1;
                    }
                    _ => {}
                }
            }
        }
        assert!(thin_bridge_wires >= 45, "expected >= 45 thin bridge catenary wires, got {thin_bridge_wires}");
        assert!(
            oh_on.wires.len() >= oh_off.wires.len() + 40,
            "expected Fillmore Bridge Muni 22 twin contact + 5 span + 20 hanger wires (on={}, off={})",
            oh_on.wires.len(),
            oh_off.wires.len()
        );
    }

    #[test]
    fn fillmore_geary_kill_switch_restores_prior_output() {
        let paths = eo_data::DataPaths::discover().expect("repo root");
        let w = crate::load_world(&paths).expect("props world");
        let f = FillmoreFrame::current();
        let p = f.to_world(0.0, 0.0);
        let bridge_key = eo_street::tile_key(p[0], p[1]);

        let off_a = with_enabled(false, || w.plan_tile(bridge_key));
        let on = with_enabled(true, || w.plan_tile(bridge_key));
        let off_b = with_enabled(false, || w.plan_tile(bridge_key));

        assert_eq!(off_a.props.len(), off_b.props.len(), "kill switch off must be deterministic");
        assert!(on.props.len() != off_a.props.len(), "Fillmore-Geary enabled must apply native corridor props");
    }

    #[test]
    fn locked_bridge_and_geary_seats_stay_clear_of_curbs_and_walls() {
        let f = FillmoreFrame::current();
        for s in &LOCKED_SEATS {
            if s.on_bridge {
                if s.bridge_side < 0.0 {
                    // West bridge sidewalk `[-12.20, -7.40]` (`#19`, `#20`).
                    assert!(s.lx >= -12.00 && s.lx <= -8.00, "{} out of West bridge walk: {}", s.id, s.lx);
                } else {
                    // East bridge sidewalk `[+6.40, +11.20]` (`#19`, `#20`).
                    assert!(s.lx >= 7.00 && s.lx <= 11.00, "{} out of East bridge walk: {}", s.id, s.lx);
                }
            } else {
                assert!(s.lz.abs() >= 22.5 && s.lz.abs() <= 24.5, "{} out of outer Geary walk: {}", s.id, s.lz);
            }
            let wpt = f.to_world(s.lx, s.lz);
            assert!(wpt[0].is_finite() && wpt[1].is_finite());
        }
    }
}
