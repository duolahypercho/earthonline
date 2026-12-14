//! Citywide San Francisco street-vlog hero props & maximized shipped prop reuse
//! (`--vlog-street-assets` / `--no-vlog-street-assets`).
//!
//! Off by default (`medium` parity: `0.000 ms`, zero extra meshes/VRAM/instances).
//! On in `--play-look` / `--play` (`PlayGlobals`) with `--no-vlog-street-assets`
//! restoring exact baseline output.
//!
//! Integrates six Cycles-baked 4K hero `.glb` props (`sf-vlog-props-v1.provenance.json`):
//! - [`Model::RecologyCartCluster`] (`recologyCartCluster-v1.glb`): SF 3-bin residential carts
//!   tucked cleanly at residential frontage/curb edges citywide (Russian Hill, Nob Hill, Pacific
//!   Heights, Alamo Square, Haight, Castro, Mission, Sunset, Richmond, North Beach, Noe Valley, ...).
//! - [`Model::SfGamewellBox`] (`sfGamewellBox-v1.glb`): red cast-iron SFFD Gamewell fire-alarm
//!   call boxes at historic SF intersections citywide.
//! - [`Model::SfKioskJCDecaux`] (`sfKioskJCDecaux-v1.glb`): hunter-green domed cylindrical street
//!   kiosks on wide downtown & major transit/commercial corners.
//! - [`Model::SfCafeParklet`] (`sfCafeParklet-v1.glb`): SF Shared Spaces redwood cafe parklets on
//!   wide commercial sidewalks or non-bike-lane curbside parking bays along retail corridors.
//! - [`Model::SfAwssHydrant`] (`sfAwssHydrant-v1.glb`): white high-pressure cast-iron SF AWSS fire
//!   hydrants upgrading surveyed corners and filling un-hydranted blocks at surveyed spacing.
//! - [`Model::SfBigbellyBin`] (`sfBigbellyBin-v1.glb`): solar compactor trash/recycling duos at
//!   commercial corners and flanking Muni transit stops.
//!
//! Also maximizes reuse of existing shipped `public/assets/street-props/*.glb` models
//! (`cafeSet-v1.glb`, `sandwichBoard-v1.glb`, `utilityBox-v1.glb`, `wallMeter-v1.glb`,
//! `wallMeterRecessed-v1.glb`) across SF retail fronts and residential blocks.
//!
//! Every placement runs deterministically per 128 m tile (`PropsWorld::plan_tile_stats`), enforces
//! `CaStandards` (`w.std`) clearances, checks multi-corner slope grounding against
//! `StreetWorld::surface_at` + `StructureWorld` decks/clearances, and guarantees zero overlap with
//! driveways, curb ramps, crosswalks, bike lanes, Muni platforms/tracks, BART stairwell pits,
//! existing hero corridors (`embarcadero_props`, `market_street_props`, `russian_hill_detail`),
//! buildings, or prior props.

use crate::clearance::{self, Extent};
use crate::embarcadero_props;
use crate::{Live, Model, Prop, PropsWorld, StreetRandom, TilePlacement, project, station_at};
use eo_street::plan::{Entry, segment_kerb_ramps};
use serde::Deserialize;
use std::cell::Cell;
use std::f64::consts::{FRAC_PI_2, PI};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU8, Ordering};

/// Provenance manifest beside the six SF street-vlog hero GLBs.
pub const PROVENANCE: &str = "public/assets/street-props/sf-vlog-props-v1.provenance.json";

/// CLI switches enabling/disabling citywide SF street-vlog props.
pub const SWITCH: &str = "--vlog-street-assets";
pub const NO_SWITCH: &str = "--no-vlog-street-assets";
pub const SWITCHES: [&str; 2] = [SWITCH, NO_SWITCH];

// 0 = unset (read CLI args once), 1 = forced off, 2 = forced on.
static ENABLED: AtomicU8 = AtomicU8::new(0);

thread_local! {
    static TEST_OVERRIDE: Cell<Option<bool>> = const { Cell::new(None) };
}

/// Set `--vlog-street-assets` for this process (off on default `medium`, on in `--play-look`).
pub fn set_enabled(on: bool) {
    ENABLED.store(if on { 2 } else { 1 }, Ordering::Relaxed);
}

/// The last `--vlog-street-assets` / `--no-vlog-street-assets` switch in `args`, or `None`.
pub fn last_given<S: AsRef<str>>(args: &[S]) -> Option<bool> {
    args.iter().rev().find_map(|a| match a.as_ref() {
        SWITCH => Some(true),
        NO_SWITCH => Some(false),
        _ => None,
    })
}

/// Apply `--vlog-street-assets` / `--no-vlog-street-assets` from CLI args (defaults to `false`).
pub fn set_from_args<S: AsRef<str>>(args: &[S]) {
    set_enabled(last_given(args).unwrap_or(false));
}

/// Whether `--vlog-street-assets` is active (off by default on `medium`, on in `--play-look`).
pub fn enabled() -> bool {
    if let Some(v) = TEST_OVERRIDE.with(Cell::get) {
        return v;
    }
    match ENABLED.load(Ordering::Relaxed) {
        1 => false,
        2 => true,
        _ => {
            static CLI_ON: OnceLock<bool> = OnceLock::new();
            *CLI_ON.get_or_init(|| {
                let args: Vec<String> = std::env::args().collect();
                last_given(&args).unwrap_or(false)
            })
        }
    }
}

/// Run `body` with a thread-local `--vlog-street-assets` override (restored on unwind).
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

// Physical half-extents `[half_x_along_street, half_z_depth]` and downward skirt depth `skirt_m`
// matching the locked Blender asset spec (`sf-vlog-props-v1.provenance.json` and
// `street-props-v1.provenance.json`).
#[derive(Clone, Copy, Debug)]
pub struct PropFootprint {
    pub half_x: f64,
    pub half_z: f64,
    pub height_m: f64,
    pub skirt_m: f64,
    pub max_span_m: f64,
}

pub const FP_RECOLOGY: PropFootprint = PropFootprint {
    half_x: 0.95,
    half_z: 0.41,
    height_m: 1.06,
    skirt_m: 0.00,
    max_span_m: 0.20,
};
pub const FP_GAMEWELL: PropFootprint = PropFootprint {
    half_x: 0.19,
    half_z: 0.18,
    height_m: 2.06,
    skirt_m: 0.05,
    max_span_m: 0.14,
};
pub const FP_KIOSK: PropFootprint = PropFootprint {
    half_x: 0.79,
    half_z: 0.79,
    height_m: 4.15,
    skirt_m: 0.08,
    max_span_m: 0.15,
};
pub const FP_PARKLET: PropFootprint = PropFootprint {
    half_x: 2.70,
    half_z: 1.00,
    height_m: 2.62,
    skirt_m: 0.24,
    max_span_m: 0.34,
};
pub const FP_AWSS_HYDRANT: PropFootprint = PropFootprint {
    half_x: 0.27,
    half_z: 0.28,
    height_m: 0.88,
    skirt_m: 0.05,
    max_span_m: 0.14,
};
pub const FP_BIGBELLY: PropFootprint = PropFootprint {
    half_x: 0.65,
    half_z: 0.42,
    height_m: 1.30,
    skirt_m: 0.06,
    max_span_m: 0.13,
};
pub const FP_CAFE_SET: PropFootprint = PropFootprint {
    half_x: 0.86,
    half_z: 0.37,
    height_m: 0.86,
    skirt_m: 0.02,
    max_span_m: 0.11,
};
pub const FP_SANDWICH_BOARD: PropFootprint = PropFootprint {
    half_x: 0.25,
    half_z: 0.31,
    height_m: 1.00,
    skirt_m: 0.02,
    max_span_m: 0.12,
};
pub const FP_UTILITY_BOX: PropFootprint = PropFootprint {
    half_x: 0.46,
    half_z: 0.22,
    height_m: 1.12,
    skirt_m: 0.03,
    max_span_m: 0.13,
};

/// Clearance radius around BART/Muni subway stairwell openings (m, matches `market_street_props`).
const SUBWAY_CLEARANCE_M: f64 = 9.5;

/// Surveyed San Francisco commercial & neighborhood retail corridors.
const COMMERCIAL_CORRIDORS: &[&str] = &[
    "Market Street",
    "Valencia Street",
    "Polk Street",
    "Columbus Avenue",
    "Green Street",
    "Grant Avenue",
    "Fillmore Street",
    "Chestnut Street",
    "Clement Street",
    "Haight Street",
    "Irving Street",
    "The Embarcadero",
    "Castro Street",
    "18th Street",
    "19th Street",
    "20th Street",
    "24th Street",
    "Union Street",
    "Hayes Street",
    "Divisadero Street",
    "Mission Street",
    "Geary Boulevard",
    "Geary Street",
    "Taraval Street",
    "Judah Street",
    "Balboa Street",
    "Cortland Avenue",
    "West Portal Avenue",
    "9th Avenue",
    "Leland Avenue",
    "San Bruno Avenue",
    "Stockton Street",
    "Kearny Street",
    "Montgomery Street",
    "Powell Street",
    "Sutter Street",
    "Post Street",
    "Bush Street",
    "California Street",
    "Howard Street",
    "Folsom Street",
    "Harrison Street",
    "Brannan Street",
    "3rd Street",
    "4th Street",
    "Van Ness Avenue",
    "North Point Street",
    "Jefferson Street",
    "Beach Street",
];

/// Major downtown & transit corridors eligible for JCDecaux street kiosks.
const MAJOR_KIOSK_CORRIDORS: &[&str] = &[
    "Market Street",
    "The Embarcadero",
    "Mission Street",
    "Van Ness Avenue",
    "Geary Boulevard",
    "Geary Street",
    "Powell Street",
    "Stockton Street",
    "Kearny Street",
    "Montgomery Street",
    "California Street",
    "Sutter Street",
    "Post Street",
    "Columbus Avenue",
    "Polk Street",
    "Valencia Street",
    "Fillmore Street",
    "Castro Street",
    "Haight Street",
    "Clement Street",
    "Irving Street",
    "Chestnut Street",
    "3rd Street",
    "4th Street",
    "16th Street",
    "24th Street",
    "Church Street",
    "Divisadero Street",
    "Folsom Street",
    "Howard Street",
];

/// Streets carrying surface Muni streetcar/light-rail or cable-car tracks where curbside
/// roadway parklets must never enter the carriageway (wide sidewalk parklets remain eligible).
const MUNI_RAIL_CORRIDORS: &[&str] = &[
    "Market Street",
    "The Embarcadero",
    "Church Street",
    "Judah Street",
    "Taraval Street",
    "Ocean Avenue",
    "Carl Street",
    "Irving Street",
    "Powell Street",
    "Mason Street",
    "Hyde Street",
    "California Street",
    "3rd Street",
    "4th Street",
    "King Street",
    "San Jose Avenue",
    "Geneva Avenue",
    "West Portal Avenue",
    "Ulloa Street",
    "Wawona Street",
    "Duboce Avenue",
];

/// Primary SF neighborhood dining corridors prioritized for Shared Spaces cafe parklets.
const PARKLET_CORRIDORS: &[&str] = &[
    "Valencia Street",
    "Polk Street",
    "Columbus Avenue",
    "Green Street",
    "Grant Avenue",
    "Stockton Street",
    "Fillmore Street",
    "Chestnut Street",
    "Clement Street",
    "Haight Street",
    "Irving Street",
    "Castro Street",
    "18th Street",
    "19th Street",
    "20th Street",
    "24th Street",
    "Union Street",
    "Hayes Street",
    "Divisadero Street",
    "Cortland Avenue",
    "Taraval Street",
    "9th Avenue",
    "North Point Street",
    "Balboa Street",
    "West Portal Avenue",
];

fn is_commercial_street_name(name: &str) -> bool {
    COMMERCIAL_CORRIDORS.iter().any(|&c| c == name)
}

fn is_kiosk_corridor_name(name: &str) -> bool {
    MAJOR_KIOSK_CORRIDORS.iter().any(|&c| c == name)
}

fn is_muni_rail_street(name: &str) -> bool {
    MUNI_RAIL_CORRIDORS.iter().any(|&c| c == name)
}

fn is_parklet_corridor_name(name: &str) -> bool {
    PARKLET_CORRIDORS.iter().any(|&c| c == name)
}

fn subway_openings() -> &'static [[f64; 2]] {
    static PTS: OnceLock<Vec<[f64; 2]>> = OnceLock::new();
    PTS.get_or_init(|| {
        let Ok(txt) = eo_landmarks::subway::plan_json() else { return vec![] };
        #[derive(Deserialize)]
        struct Plan {
            #[serde(default)]
            stations: Vec<eo_landmarks::subway::Station>,
        }
        let Ok(plan) = serde_json::from_str::<Plan>(txt) else { return vec![] };
        plan.stations
            .iter()
            .flat_map(|s| s.entrances.iter().map(|e| eo_data::groundscale::plan([e.x, e.z])))
            .collect()
    })
}

fn near_subway(x: f64, z: f64) -> bool {
    let r2 = SUBWAY_CLEARANCE_M * SUBWAY_CLEARANCE_M;
    subway_openings().iter().any(|p| {
        let (dx, dz) = (p[0] - x, p[1] - z);
        dx * dx + dz * dz < r2
    })
}

/// Exact drawn surface elevation at `(x, z)` from `StreetWorld::surface_at`, reconciled with any
/// near-grade `StructureWorld` deck (`deck_at_near`) so props never float or dip into slabs.
fn surface_height(w: &PropsWorld, clear: Option<&eo_structures::StructureWorld>, x: f64, z: f64) -> f64 {
    let y = w.street.surface_at(x, z, None);
    if let Some(sw) = clear {
        if let Some((_, dp)) = sw.deck_at_near(x, z, y, 0.35) {
            return y.max(dp.y);
        }
    }
    y
}

/// Footprint corner & mid-edge sample offsets in local `(x_along, z_depth)` rotated by `yaw`
/// (`+Z = (sin yaw, cos yaw)`, `+X = (cos yaw, -sin yaw)` matching three.js `rotation.y`).
fn footprint_sample_points(x: f64, z: f64, yaw: f64, fp: PropFootprint) -> [[f64; 2]; 7] {
    let (sy, cy) = yaw.sin_cos();
    let world = |lx: f64, lz: f64| [x + cy * lx + sy * lz, z - sy * lx + cy * lz];
    [
        [x, z],
        world(-fp.half_x, -fp.half_z),
        world(fp.half_x, -fp.half_z),
        world(-fp.half_x, fp.half_z),
        world(fp.half_x, fp.half_z),
        world(0.0, -fp.half_z),
        world(0.0, fp.half_z),
    ]
}

/// Validate multi-corner slope grounding on `Layer::Sidewalk` and return the seated origin `y`
/// such that the lowest downhill corner never floats above the paving (`y - skirt_m <= y_min`).
fn ground_on_sidewalk(
    w: &PropsWorld,
    clear: Option<&eo_structures::StructureWorld>,
    x: f64,
    z: f64,
    yaw: f64,
    fp: PropFootprint,
    require_all_sidewalk: bool,
) -> Option<f64> {
    let pts = footprint_sample_points(x, z, yaw, fp);
    let mut y_center = 0.0;
    let mut y_min = f64::INFINITY;
    let mut y_max = f64::NEG_INFINITY;
    for (idx, p) in pts.iter().enumerate() {
        if require_all_sidewalk || idx == 0 {
            if w.street.paved_layer_at(p[0], p[1]) != Some(eo_street::Layer::Sidewalk) {
                return None;
            }
        }
        let y = surface_height(w, clear, p[0], p[1]);
        if !y.is_finite() {
            return None;
        }
        if idx == 0 {
            y_center = y;
        }
        y_min = y_min.min(y);
        y_max = y_max.max(y);
    }
    let span = y_max - y_min;
    if span > fp.max_span_m {
        return None;
    }
    // Lower origin just enough that the downward seating skirt stays below the lowest downhill
    // corner while capping uphill embedment cleanly. For skirtless wheeled props (`skirt_m == 0`,
    // e.g. Recology cart clusters on 8-10% SF grades), seat directly at `y_min` so downhill
    // wheels sit dead flush with zero float while uphill embedment stays within `max_span_m`.
    let drop = y_center - y_min;
    let allowed_drop = if fp.skirt_m <= 0.005 {
        (fp.max_span_m * 0.60).max(0.06)
    } else {
        (fp.skirt_m * 0.90).max(0.035) + 0.025
    };
    if drop > allowed_drop {
        return None;
    }
    let y_seated = y_center.min(y_min + fp.skirt_m * 0.90);
    if y_max - y_seated > fp.max_span_m {
        return None;
    }
    Some(y_seated)
}

/// Check whether station span `[st - half_len, st + half_len]` overlaps any kerb ramp, driveway
/// cut, alley mouth, yield span, or bus zone on side `si` (`0` = `+1`, `1` = `-1`) of entry `ei`.
fn station_blocked(
    w: &PropsWorld,
    e: &Entry,
    ei: usize,
    si: usize,
    st: f64,
    half_len: f64,
    ramp_wins: &[eo_street::plan::RampWin],
    ramp_clear: f64,
    driveway_margin: f64,
) -> bool {
    let lo_req = st - half_len;
    let hi_req = st + half_len;
    if lo_req < e.s0() || hi_req > e.s1() {
        return true;
    }
    if e.in_yield_span(st) || e.in_yield_span(lo_req) || e.in_yield_span(hi_req) {
        return true;
    }
    if e.walk_yield_spans[si].iter().any(|s| hi_req > s[0] && lo_req < s[1]) {
        return true;
    }
    if ramp_wins.iter().any(|win| {
        let rlo = (if win.flare_lo.is_finite() { win.flare_lo.min(win.lo) } else { win.lo }) - ramp_clear;
        let rhi = (if win.flare_hi.is_finite() { win.flare_hi.max(win.hi) } else { win.hi }) + ramp_clear;
        hi_req > rlo && lo_req < rhi
    }) {
        return true;
    }
    let cuts = eo_street::street_dress::driveway_cuts(e, si);
    if cuts.iter().any(|(c, _)| hi_req > c[0] - driveway_margin && lo_req < c[3] + driveway_margin) {
        return true;
    }
    let side_i: i8 = if si == 0 { 1 } else { -1 };
    if crate::parking::kerb_mouths(w)
        .get(&(ei as u32, side_i))
        .is_some_and(|v| v.iter().any(|m| hi_req > m[0] - driveway_margin && lo_req < m[1] + driveway_margin))
    {
        return true;
    }
    false
}

/// Minimum horizontal separation between two props given the existing prop's model.
fn prop_clear_radius(m: Model) -> f64 {
    match m {
        Model::Tree | Model::Palm | Model::EmbarcaderoTreeGrate => 1.55,
        Model::TransitShelter => 2.60,
        Model::FerryCafePatio => 2.80,
        Model::SfCafeParklet => 3.20,
        Model::SfKioskJCDecaux => 2.20,
        Model::Bench => 1.45,
        Model::RecologyCartCluster => 1.35,
        Model::CafeSet => 1.25,
        Model::SignalPole | Model::SignalCabinet | Model::UtilityBox | Model::PedSignalPost => 1.25,
        Model::SfGamewellBox => 1.15,
        Model::ParkingMeter | Model::PayStation | Model::Mailbox => 1.10,
        Model::SfBigbellyBin | Model::BikeRack => 1.05,
        Model::SignPole | Model::SignPost => 0.95,
        Model::LampHistoric | Model::LampBanner | Model::LampCobra | Model::LampEmbarcadero => 0.95,
        Model::TactilePad | Model::TreeBasin => 0.35,
        _ => 0.80,
    }
}

/// Clearance radius around overhead utility/trolley/distribution poles & controller cabinets (m).
const OVERHEAD_POLE_CLEAR_R: f64 = 1.25;
/// Clearance radius around overhead kerbside sign pickets (m).
const OVERHEAD_PICKET_CLEAR_R: f64 = 0.95;

/// Whether any 2D footprint point in `pts` lies within `min_dist_m` of `(x, z)`.
fn has_point_near(pts: &[[f64; 2]], x: f64, z: f64, min_dist_m: f64) -> bool {
    let d2 = min_dist_m * min_dist_m;
    pts.iter().any(|p| {
        let (dx, dz) = (p[0] - x, p[1] - z);
        dx * dx + dz * dz < d2
    })
}

/// Whether another prop (optionally excluding `skip_idx`) matching `pred` stands within `min_dist_m`.
fn has_model_near_except(
    props: &[Prop],
    skip_idx: Option<usize>,
    x: f64,
    z: f64,
    min_dist_m: f64,
    pred: impl Fn(Model) -> bool,
) -> bool {
    let d2 = min_dist_m * min_dist_m;
    props.iter().enumerate().any(|(j, p)| {
        skip_idx != Some(j)
            && pred(p.model)
            && {
                let (dx, dz) = (p.pos[0] - x, p.pos[2] - z);
                dx * dx + dz * dz < d2
            }
    })
}

/// Enforce CVC 22514 hydrant clearance and pole/meter separation for both Pass 1 upgrades and
/// Pass 2B new SF AWSS hydrants: never within 2.5 m of `ParkingMeter`/`PayStation` or 1.25 m of
/// `SignPole`/`SignPost`/`SignalPole`/`PedSignalPost`/`Mailbox`/overhead poles/sign pickets.
fn hydrant_clear(
    x: f64,
    z: f64,
    skip_idx: Option<usize>,
    tile_props: &[Prop],
    ribbon_props: &[Prop],
    overhead: &crate::overhead::TileOverheadFootprints,
) -> bool {
    let is_meter = |m: Model| matches!(m, Model::ParkingMeter | Model::PayStation);
    let is_post = |m: Model| {
        matches!(
            m,
            Model::SignPole
                | Model::SignPost
                | Model::SignalPole
                | Model::PedSignalPost
                | Model::SignalCabinet
                | Model::UtilityBox
                | Model::Mailbox
        )
    };
    if has_model_near_except(tile_props, skip_idx, x, z, 2.5, is_meter)
        || has_model_near_except(ribbon_props, None, x, z, 2.5, is_meter)
        || has_model_near_except(tile_props, skip_idx, x, z, 1.25, is_post)
        || has_model_near_except(ribbon_props, None, x, z, 1.25, is_post)
        || has_point_near(&overhead.poles, x, z, 1.25)
        || has_point_near(&overhead.pickets, x, z, 1.25)
    {
        return false;
    }
    if skip_idx.is_some() {
        // Guard Pass 1 upgrades against immediate clipping with any adjacent prop (lamp/bench/bin).
        let clips_any = tile_props.iter().enumerate().any(|(j, q)| {
            skip_idx != Some(j)
                && !matches!(q.model, Model::TreeBasin | Model::TactilePad)
                && (q.pos[0] - x).hypot(q.pos[2] - z) < 0.85
        });
        if clips_any {
            return false;
        }
    }
    true
}

/// Check that `(x, z)` with footprint `fp` is strictly clear of roadways, curb ramps, crosswalk
/// aprons, BART stairwells, Ferry Plaza exclusion, switchback lanes/stairs, buildings, overhead
/// structures (`--structures`), overhead utility/trolley poles & sign pickets, and every existing
/// prop in `tile_props` and `ribbon_props`.
#[allow(clippy::too_many_arguments)]
fn spot_clear_sidewalk(
    w: &PropsWorld,
    clear: Option<&eo_structures::StructureWorld>,
    x: f64,
    z: f64,
    yaw: f64,
    fp: PropFootprint,
    building_margin: f64,
    tile_props: &[Prop],
    ribbon_props: &[Prop],
    overhead: &crate::overhead::TileOverheadFootprints,
    skip_tile: Option<(usize, [f64; 2])>,
    y_hint: f64,
) -> bool {
    let foot_r = fp.half_x.hypot(fp.half_z);
    let ramp_r = (w.std.detectable_warning_depth * 0.5).max(0.30) + fp.half_z.min(0.45);
    if embarcadero_props::in_ferry_plaza_exclusion(x, z)
        || embarcadero_props::in_fmarket_platform_footprint(x, z)
        || near_subway(x, z)
    {
        return false;
    }
    if w.roadway.hit(x, z, fp.half_z + 0.08).is_some() || w.roadway.ramp_hit(x, z, ramp_r) {
        return false;
    }
    if w.street.uses_streetscape_for_tile(eo_street::tile_key(x, z))
        && w.street.streetscape_on_curb_ramp_or_crosswalk_apron_at(x, z, ramp_r)
    {
        return false;
    }
    if w.street.switchbacks_active()
        && (w.street.streetscape_in_switchback_roadway_at(x, z, foot_r + 0.35)
            || w.street.streetscape_in_stairway_at(x, z, foot_r + 0.25)
            || w.street.streetscape_in_switchback_terrace_at(x, z, 0.25))
    {
        return false;
    }
    // Verify center and all corners stay strictly clear of building footprints & roadway edges.
    for p in footprint_sample_points(x, z, yaw, fp) {
        if w.street.buildings.contains(p[0], p[1]) {
            return false;
        }
        if building_margin > 0.0 && w.street.buildings.push_outside(p[0], p[1], building_margin).is_some() {
            return false;
        }
        if w.roadway.hit(p[0], p[1], 0.06).is_some() {
            return false;
        }
    }
    if let Some(sw) = clear {
        let ext = Extent { x, z, r: foot_r, y0: y_hint, y1: y_hint + fp.height_m };
        if clearance::blocked(sw, &ext, None) {
            return false;
        }
    }
    // Exact oriented bounding-box (OBB) clearance in this prop's local `(along_x, across_z)` frame
    // so wide props (`SfCafeParklet`, `RecologyCartCluster`, `CafeSet`, `SfBigbellyBin`) never
    // falsely collide with trees/lamps cleanly separated across the sidewalk while strictly
    // forbidding any footprint touch with props or overhead utility/trolley poles & sign pickets.
    let (sy, cy) = yaw.sin_cos();
    let hits_points = |pts: &[[f64; 2]], r_other: f64| {
        pts.iter().any(|p| {
            let (dx, dz) = (p[0] - x, p[1] - z);
            let lx = (dx * cy - dz * sy).abs();
            let lz = (dx * sy + dz * cy).abs();
            lx < fp.half_x + r_other && lz < fp.half_z + r_other
        })
    };
    if hits_points(&overhead.poles, OVERHEAD_POLE_CLEAR_R)
        || hits_points(&overhead.pickets, OVERHEAD_PICKET_CLEAR_R)
    {
        return false;
    }
    let skip_idx = skip_tile.map(|(i, _)| i);
    let skip_pos = skip_tile.map(|(_, p)| p);
    let hits_tile = tile_props.iter().enumerate().any(|(j, p)| {
        if skip_idx == Some(j) || p.model == Model::TreeBasin {
            return false;
        }
        let (dx, dz) = (p.pos[0] - x, p.pos[2] - z);
        let lx = (dx * cy - dz * sy).abs();
        let lz = (dx * sy + dz * cy).abs();
        let r_other = prop_clear_radius(p.model);
        lx < fp.half_x + r_other && lz < fp.half_z + r_other
    });
    if hits_tile {
        return false;
    }
    let hits_ribbon = ribbon_props.iter().any(|p| {
        if p.model == Model::TreeBasin {
            return false;
        }
        if let Some(sp) = skip_pos {
            if (p.pos[0] - sp[0]).hypot(p.pos[2] - sp[1]) < 0.08 {
                return false;
            }
        }
        let (dx, dz) = (p.pos[0] - x, p.pos[2] - z);
        let lx = (dx * cy - dz * sy).abs();
        let lz = (dx * sy + dz * cy).abs();
        let r_other = prop_clear_radius(p.model);
        lx < fp.half_x + r_other && lz < fp.half_z + r_other
    });
    !hits_ribbon
}

/// Deterministic 0..1 hash from world position `(x, z)` and a salt label.
fn pos_hash01(seed: &str, tag: &str, x: f64, z: f64) -> f64 {
    let qx = (x * 10.0).round() as i64;
    let qz = (z * 10.0).round() as i64;
    let mut r = StreetRandom::new(&format!("{seed}:{tag}:{qx}:{qz}"));
    r.next()
}

/// Whether another prop of any matching `models` stands within `min_dist_m` in `props`.
fn has_model_near(props: &[Prop], x: f64, z: f64, min_dist_m: f64, pred: impl Fn(Model) -> bool) -> bool {
    has_model_near_except(props, None, x, z, min_dist_m, pred)
}

/// Find the closest street entry frame near `(x, z)` from `entries` so upgraded hydrants/bins orient
/// accurately perpendicular to their own curb and know the unit vector moving inward from the curb.
fn nearest_curb_facing(w: &PropsWorld, entries: &[u32], x: f64, z: f64) -> Option<(f64, [f64; 2], u32, usize)> {
    let mut best: Option<(f64, f64, [f64; 2], u32, usize)> = None;
    for &ei in entries {
        let e = &w.street.plan.entries[ei as usize];
        if e.structure_leg.is_some() || e.length < 4.0 {
            continue;
        }
        let Some((st, dist, lat)) = project(e, x, z) else { continue };
        if dist > e.half + e.walks[0].max(e.walks[1]) + 4.0 {
            continue;
        }
        if best.is_none_or(|b| dist < b.0) {
            let fr = station_at(e, st, false);
            let side = if lat >= 0.0 { 1.0 } else { -1.0 };
            let nlen = fr.nx.hypot(fr.nz).max(1e-9);
            let dir_inward = [side * fr.nx / nlen, side * fr.nz / nlen];
            let facing = (side * fr.nx).atan2(side * fr.nz);
            let si = if side > 0.0 { 0 } else { 1 };
            best = Some((dist, facing, dir_inward, ei, si));
        }
    }
    best.map(|(_, facing, dir_inward, ei, si)| (facing, dir_inward, ei, si))
}

/// Plan citywide San Francisco street-vlog hero props and maximized shipped prop reuse for 128 m
/// tile `key`. Called from `PropsWorld::plan_tile_stats` after ribbon props, junction signals,
/// curb ramps, and signs are in `out`.
///
/// When `--vlog-street-assets` is OFF (default `medium`), returns immediately with zero work.
pub(crate) fn plan_tile(
    w: &PropsWorld,
    key: (i32, i32),
    clear: Option<&eo_structures::StructureWorld>,
    out: &mut TilePlacement,
) {
    if !enabled() {
        return;
    }

    // Gather every street ribbon touching this tile or its immediate 8 neighbours so boundary
    // blocks plan identically from every tile without duplication or edge cutoffs.
    let mut entries: Vec<u32> = Vec::new();
    for dz in -1..=1 {
        for dx in -1..=1 {
            if let Some(t) = w.street.tiles.get(&(key.0 + dx, key.1 + dz)) {
                entries.extend(t.spans.iter().map(|s| s.0));
            }
        }
    }
    entries.sort_unstable();
    entries.dedup();
    if entries.is_empty() {
        return;
    }

    let furn = w.furniture();
    let overhead = crate::overhead::tile_footprints(w, key);
    let curb = w.street.o.curb_top_width;
    let kerb_off = w.std.kerb_vertical_offset.max(curb + 0.15);
    let throughway = w.std.throughway_min;
    let ramp_clear = furn.js.options.kerb_ramp_clear_m;
    let driveway_margin = w.std.no_parking_driveway.clamp(0.45, 1.25);
    let daylighting = w.std.no_parking_daylighting;
    let corner_setback = w.street.o.ramp_width.max(throughway) + 1.35;

    let tile_m = eo_street::STREET_TILE_M;
    let (tx0, tz0) = (key.0 as f64 * tile_m, key.1 as f64 * tile_m);
    let (tx1, tz1) = (tx0 + tile_m, tz0 + tile_m);
    let near_tile = |x: f64, z: f64, pad: f64| {
        x >= tx0 - pad && x <= tx1 + pad && z >= tz0 - pad && z <= tz1 + pad
    };

    // Collect surveyed/ribbon WasteBins across the 3x3 neighborhood so Pass 1 / Pass 2D(2) / Pass 3
    // never place back-to-back Bigbelly duos within 16 m even across 128 m tile boundaries
    // (e.g. Market & Fremont, x = 1920 m).
    let mut nearby_waste_bins: Vec<[f64; 2]> = Vec::new();
    for &ei in &entries {
        for p in &w.entry_props(ei).props {
            if p.model == Model::WasteBin
                && near_tile(p.pos[0], p.pos[2], 24.0)
                && !has_point_near(&nearby_waste_bins, p.pos[0], p.pos[2], 0.08)
            {
                nearby_waste_bins.push([p.pos[0], p.pos[2]]);
            }
        }
    }
    let mut planned_bigbellies: Vec<[f64; 2]> = Vec::new();

    // -----------------------------------------------------------------------
    // Pass 1: In-place hero upgrades of surveyed hydrants -> SF AWSS hydrants
    //         and eligible commercial WasteBins -> SF Bigbelly solar duos.
    // -----------------------------------------------------------------------
    let snapshot_len = out.props.len();
    for i in 0..snapshot_len {
        let p = out.props[i];
        let (x, z) = (p.pos[0], p.pos[2]);
        if embarcadero_props::in_ferry_plaza_exclusion(x, z)
            || embarcadero_props::in_fmarket_platform_footprint(x, z)
        {
            continue;
        }
        match p.model {
            Model::Hydrant => {
                // Upgrade ~65% of surveyed SF hydrants citywide to iconic white cast-iron AWSS
                // high-pressure hydrants, preserving exact surveyed locations while strictly
                // enforcing CVC 22514 parking-meter / sign-pole / utility-pole clearance.
                if pos_hash01(&w.seed, "awss_upgrade", x, z) > 0.65 {
                    continue;
                }
                let curb_hit = nearest_curb_facing(w, &entries, x, z);
                let facing = curb_hit.map(|(f, _, _, _)| f).unwrap_or(p.yaw);
                let ep_props = curb_hit.map(|(_, _, ei, _)| w.entry_props(ei));
                let ribbon_slice: &[Prop] = ep_props.as_deref().map_or(&[], |ep| &ep.props);
                if !hydrant_clear(x, z, Some(i), &out.props, ribbon_slice, &overhead) {
                    continue;
                }
                if let Some(y) = ground_on_sidewalk(w, clear, x, z, facing, FP_AWSS_HYDRANT, false) {
                    out.props[i].model = Model::SfAwssHydrant;
                    out.props[i].pos[1] = y;
                    out.props[i].yaw = facing;
                    out.props[i].scale = [1.0, 1.0, 1.0];
                    out.props[i].variant = 0;
                }
            }
            Model::WasteBin => {
                let Some((facing, dir_inward, ei, si)) = nearest_curb_facing(w, &entries, x, z) else {
                    continue;
                };
                let e = &w.street.plan.entries[ei as usize];
                let seg = w.segment_of(e);
                let commercial = is_commercial_street_name(&seg.street_name)
                    || furn.is_trade_frontage(x, z, 6.0);
                if !commercial || near_subway(x, z) {
                    continue;
                }
                // Dedupe adjacent WasteBin upgrades within 16 m (same-tile AND across 128 m tile
                // boundaries via deterministic lexicographic tie-break on neighbor-tile WasteBins).
                if has_model_near_except(&out.props, Some(i), x, z, 16.0, |m| m == Model::SfBigbellyBin) {
                    continue;
                }
                let q_self = ((x * 100.0).round() as i64, (z * 100.0).round() as i64);
                let yields_cross_tile = nearby_waste_bins.iter().any(|q| {
                    eo_street::tile_key(q[0], q[1]) != key
                        && (q[0] - x).hypot(q[1] - z) < 16.5
                        && ((q[0] * 100.0).round() as i64, (q[1] * 100.0).round() as i64) < q_self
                });
                if yields_cross_tile {
                    continue;
                }
                let ep = w.entry_props(ei);
                // Orient `-Z` hopper chute handle & recycling slot toward sidewalk pedestrians.
                let yaw = facing + PI;
                // Surveyed waste bins sit very tight to the curb face; nudge slightly inward away
                // from the carriageway so the wider 1.30 m Bigbelly duo seats 100% on sidewalk
                // paving with exact OBB clearance (excluding index `i`) and full ADA throughway.
                for nudge_in in [0.0_f64, 0.16, 0.28, 0.40] {
                    let cx = x + dir_inward[0] * nudge_in;
                    let cz = z + dir_inward[1] * nudge_in;
                    if eo_street::tile_key(cx, cz) != key {
                        continue;
                    }
                    let Some((_, _, lat_c)) = project(e, cx, cz) else { continue };
                    if (e.half + e.walks[si]) - (lat_c.abs() + FP_BIGBELLY.half_z) < throughway {
                        continue;
                    }
                    if has_model_near_except(&out.props, Some(i), cx, cz, 16.0, |m| m == Model::SfBigbellyBin)
                        || has_point_near(&planned_bigbellies, cx, cz, 16.0)
                    {
                        continue;
                    }
                    let Some(y) = ground_on_sidewalk(w, clear, cx, cz, yaw, FP_BIGBELLY, true) else {
                        continue;
                    };
                    if spot_clear_sidewalk(
                        w,
                        clear,
                        cx,
                        cz,
                        yaw,
                        FP_BIGBELLY,
                        0.35,
                        &out.props,
                        &ep.props,
                        &overhead,
                        Some((i, [x, z])),
                        y,
                    ) {
                        out.props[i].model = Model::SfBigbellyBin;
                        out.props[i].pos = [cx, y, cz];
                        out.props[i].yaw = yaw;
                        out.props[i].scale = [1.0, 1.0, 1.0];
                        out.props[i].variant = 0;
                        planned_bigbellies.push([cx, cz]);
                        break;
                    }
                }
            }
            _ => {}
        }
    }

    // Track curbside parklet boxes `(center, car_radius, sin_yaw, cos_yaw)` so any overlapping
    // static parked car or converted-bay parking meter is removed cleanly at end of tile plan.
    let mut curbside_parklet_boxes: Vec<([f64; 2], f64, f64, f64)> = Vec::new();

    // -----------------------------------------------------------------------
    // Pass 2: District-aware, survey-grounded placement along each ribbon.
    // -----------------------------------------------------------------------
    for &ei in &entries {
        let e = &w.street.plan.entries[ei as usize];
        if e.structure_leg.is_some() || e.length < 12.0 || e.class_rank < 2 || e.class_rank >= 7 {
            continue;
        }
        let seg = w.segment_of(e);
        if seg.separated {
            continue;
        }
        let s0 = e.s0();
        let s1 = e.s1();
        if s1 - s0 < 10.0 {
            continue;
        }

        let name = seg.street_name.as_str();
        let commercial_corridor = is_commercial_street_name(name);
        let kiosk_corridor = is_kiosk_corridor_name(name);
        let parklet_corridor = is_parklet_corridor_name(name);
        let muni_rail = is_muni_rail_street(name);
        let residential_way = matches!(
            e.highway.as_str(),
            "residential" | "living_street" | "unclassified" | "tertiary"
        ) && !commercial_corridor;

        let ep = w.entry_props(ei);
        let ramps = segment_kerb_ramps(e, &w.street.o);

        for (si, &side) in [1.0_f64, -1.0_f64].iter().enumerate() {
            let walk = e.walks[si];
            if !(walk >= w.street.o.min_sidewalk_width) {
                continue;
            }
            let side_i: i8 = if si == 0 { 1 } else { -1 };
            let mut rng = StreetRandom::new(&format!("{}:vlog_r3:{}:{}", w.seed, seg.seed(), side_i));
            let r_wins = &ramps[si];

            // Helper: lateral offset inside curb furnishing zone for a prop of depth `2 * half_z`.
            let curb_furn_lat = |half_z: f64| -> Option<f64> {
                let lat = e.half + curb + kerb_off + half_z;
                let inner_edge = lat + half_z;
                let outer_walk = e.half + walk;
                if outer_walk - inner_edge >= throughway {
                    Some(lat)
                } else {
                    None
                }
            };

            // Helper: lateral offset tucked in the building frontage zone leaving `throughway` clear.
            let frontage_lat = |half_z: f64| -> Option<f64> {
                let lat = e.half + walk - half_z - 0.10;
                let clear_between = (lat - half_z) - (e.half + curb + kerb_off * 0.5);
                if clear_between >= throughway {
                    Some(lat)
                } else {
                    None
                }
            };

            // Determine if this block-side has retail/trade frontage near mid-block.
            let mid_fr = station_at(e, 0.5 * (s0 + s1), false);
            let front_probe = [
                mid_fr.x + mid_fr.nx * side * (e.half + walk + 1.5),
                mid_fr.z + mid_fr.nz * side * (e.half + walk + 1.5),
            ];
            let block_trades = commercial_corridor || furn.is_trade_frontage(front_probe[0], front_probe[1], 4.0);
            let is_residential_block = residential_way && !block_trades;

            // ---------------------------------------------------------------
            // 2A. SF Gamewell Red Fire-Alarm Call Box at historic corners.
            // ---------------------------------------------------------------
            if let Some(lat) = curb_furn_lat(FP_GAMEWELL.half_z) {
                let pick = rng.next();
                if pick < 0.48 {
                    let base_st = if rng.next() < 0.5 { s0 + corner_setback } else { s1 - corner_setback };
                    for nudge in [0.0_f64, 2.0, -2.0, 4.0, -4.0] {
                        let st = base_st + nudge;
                        if station_blocked(w, e, ei as usize, si, st, FP_GAMEWELL.half_x + 0.30, r_wins, ramp_clear, driveway_margin) {
                            continue;
                        }
                        let fr = station_at(e, st, false);
                        let (x, z) = (fr.x + fr.nx * side * lat, fr.z + fr.nz * side * lat);
                        if eo_street::tile_key(x, z) != key
                            || has_model_near(&out.props, x, z, 60.0, |m| m == Model::SfGamewellBox)
                            || has_model_near(&out.props, x, z, 3.5, |m| m == Model::SfKioskJCDecaux)
                            || has_point_near(&overhead.poles, x, z, 1.50)
                        {
                            continue;
                        }
                        // Face pull door (`-Z`) into sidewalk toward pedestrians.
                        let yaw = (side * fr.nx).atan2(side * fr.nz) + PI;
                        if let Some(y) = ground_on_sidewalk(w, clear, x, z, yaw, FP_GAMEWELL, true) {
                            if spot_clear_sidewalk(w, clear, x, z, yaw, FP_GAMEWELL, 0.35, &out.props, &ep.props, &overhead, None, y) {
                                out.props.push(Prop {
                                    model: Model::SfGamewellBox,
                                    pos: [x, y, z],
                                    yaw,
                                    scale: [1.0, 1.0, 1.0],
                                    variant: 0,
                                    live: Live::None,
                                });
                                break;
                            }
                        }
                    }
                }
            }

            // ---------------------------------------------------------------
            // 2B. SF White High-Pressure AWSS Hydrant on un-hydranted corners.
            // ---------------------------------------------------------------
            if let Some(lat) = curb_furn_lat(FP_AWSS_HYDRANT.half_z) {
                let base_st = if rng.next() < 0.5 { s0 + corner_setback + 0.6 } else { s1 - corner_setback - 0.6 };
                for nudge in [0.0_f64, 2.2, -2.2, 4.5, -4.5] {
                    let corner_st = base_st + nudge;
                    if station_blocked(w, e, ei as usize, si, corner_st, FP_AWSS_HYDRANT.half_x + 0.40, r_wins, ramp_clear, driveway_margin) {
                        continue;
                    }
                    let fr = station_at(e, corner_st, false);
                    let (x, z) = (fr.x + fr.nx * side * lat, fr.z + fr.nz * side * lat);
                    if eo_street::tile_key(x, z) != key
                        || has_model_near(&out.props, x, z, 48.0, |m| matches!(m, Model::Hydrant | Model::SfAwssHydrant))
                        || !hydrant_clear(x, z, None, &out.props, &ep.props, &overhead)
                    {
                        continue;
                    }
                    // Steamer nozzle (`-Z`) perpendicular toward roadway.
                    let yaw = (side * fr.nx).atan2(side * fr.nz);
                    if let Some(y) = ground_on_sidewalk(w, clear, x, z, yaw, FP_AWSS_HYDRANT, true) {
                        if spot_clear_sidewalk(w, clear, x, z, yaw, FP_AWSS_HYDRANT, 0.40, &out.props, &ep.props, &overhead, None, y) {
                            out.props.push(Prop {
                                model: Model::SfAwssHydrant,
                                pos: [x, y, z],
                                yaw,
                                scale: [1.0, 1.0, 1.0],
                                variant: 0,
                                live: Live::None,
                            });
                            break;
                        }
                    }
                }
            }

            // ---------------------------------------------------------------
            // 2C. Residential Neighborhoods Citywide: Recology 3-bin Clusters
            //     + curb-edge UtilityBox + tucked WallMeter reuse.
            // ---------------------------------------------------------------
            if is_residential_block {
                // Recology 3-bin wheeled cart cluster tucked neatly at frontage/garage flanks
                // (or wide residential curb edge), strictly clear of garage driveway cuts.
                let rec_lat = frontage_lat(FP_RECOLOGY.half_z).or_else(|| {
                    // Fallback to outer furnishing zone on extra-broad residential sidewalks.
                    curb_furn_lat(FP_RECOLOGY.half_z)
                });
                if let Some(lat) = rec_lat {
                    let span_lo = s0 + daylighting + 2.0;
                    let span_hi = s1 - daylighting - 2.0;
                    if span_hi > span_lo + 3.5 {
                        let mut st = span_lo + rng.next() * 11.0;
                        while st <= span_hi {
                            let step = 24.0 + rng.next() * 14.0;
                            let spawn = rng.next() < 0.62;
                            let jitter = (rng.next() - 0.5) * 0.12;
                            let try_s = st;
                            st += step;
                            if !spawn {
                                continue;
                            }
                            for nudge in [0.0_f64, 2.5, -2.5, 5.0, -5.0, 7.5, -7.5] {
                                let cand_s = try_s + nudge;
                                if cand_s < span_lo || cand_s > span_hi {
                                    continue;
                                }
                                if station_blocked(w, e, ei as usize, si, cand_s, FP_RECOLOGY.half_x + 0.50, r_wins, ramp_clear, driveway_margin + 0.30) {
                                    continue;
                                }
                                let fr = station_at(e, cand_s, false);
                                let (x, z) = (fr.x + fr.nx * side * lat, fr.z + fr.nz * side * lat);
                                if eo_street::tile_key(x, z) != key {
                                    continue;
                                }
                                if has_model_near(&out.props, x, z, 18.0, |m| m == Model::RecologyCartCluster)
                                    || has_model_near(&out.props, x, z, 2.2, |m| matches!(m, Model::Hydrant | Model::SfAwssHydrant))
                                {
                                    continue;
                                }
                                // `-Z` front lifter pocket toward curb/street, `+Z` handles toward building.
                                let yaw = (side * fr.nx).atan2(side * fr.nz) + jitter;
                                if let Some(y) = ground_on_sidewalk(w, clear, x, z, yaw, FP_RECOLOGY, true) {
                                    if spot_clear_sidewalk(w, clear, x, z, yaw, FP_RECOLOGY, 0.14, &out.props, &ep.props, &overhead, None, y) {
                                        out.props.push(Prop {
                                            model: Model::RecologyCartCluster,
                                            pos: [x, y, z],
                                            yaw,
                                            scale: [1.0, 1.0, 1.0],
                                            variant: 0,
                                            live: Live::None,
                                        });
                                        break;
                                    }
                                }
                            }
                        }
                    }
                }

                // Existing shipped `utilityBox-v1.glb` at residential/neighborhood curb edges.
                if let Some(lat) = curb_furn_lat(FP_UTILITY_BOX.half_z) {
                    if rng.next() < 0.24 && s1 - s0 >= 22.0 {
                        let st = s0 + corner_setback + 2.8;
                        if !station_blocked(w, e, ei as usize, si, st, FP_UTILITY_BOX.half_x + 0.35, r_wins, ramp_clear, driveway_margin) {
                            let fr = station_at(e, st, false);
                            let (x, z) = (fr.x + fr.nx * side * lat, fr.z + fr.nz * side * lat);
                            if eo_street::tile_key(x, z) == key
                                && !has_model_near(&out.props, x, z, 58.0, |m| matches!(m, Model::UtilityBox | Model::SignalCabinet))
                            {
                                let yaw = (side * fr.nx).atan2(side * fr.nz) + PI;
                                if let Some(y) = ground_on_sidewalk(w, clear, x, z, yaw, FP_UTILITY_BOX, true) {
                                    if spot_clear_sidewalk(w, clear, x, z, yaw, FP_UTILITY_BOX, 0.35, &out.props, &ep.props, &overhead, None, y) {
                                        out.props.push(Prop {
                                            model: Model::UtilityBox,
                                            pos: [x, y, z],
                                            yaw,
                                            scale: [1.0, 1.0, 1.0],
                                            variant: 0,
                                            live: Live::None,
                                        });
                                    }
                                }
                            }
                        }
                    }
                }
            }

            // Existing shipped flush recessed PG&E meter door (`wallMeterRecessed-v1.glb`) on
            // non-trade residential piers along secondary/tertiary neighborhood streets where
            // `furniture::residential_wall_meters` (which filters `highway == "residential"`) skips.
            if !block_trades && e.highway != "residential" && crate::wall_meter::enabled() && s1 - s0 >= 20.0 {
                let st = 0.5 * (s0 + s1) + (rng.next() - 0.5) * (s1 - s0) * 0.4;
                if rng.next() < 0.38
                    && !station_blocked(w, e, ei as usize, si, st, 0.9, r_wins, ramp_clear, driveway_margin + 0.5)
                {
                    let fr = station_at(e, st, false);
                    let nlen = fr.nx.hypot(fr.nz);
                    if nlen > 1e-9 {
                        let dir = [side * fr.nx / nlen, side * fr.nz / nlen];
                        let kerb = [fr.x + dir[0] * (e.half + curb), fr.z + dir[1] * (e.half + curb)];
                        let max_ray = walk + 2.5;
                        if let Some(hit) = w.street.buildings.ray_wall(kerb, dir, max_ray) {
                            let face_dot = hit.normal[0] * (-dir[0]) + hit.normal[1] * (-dir[1]);
                            if hit.length >= 3.6
                                && face_dot >= 0.82
                                && !furn.is_trade_frontage(hit.point[0], hit.point[1], 2.0)
                            {
                                let u = [(hit.b[0] - hit.a[0]) / hit.length, (hit.b[1] - hit.a[1]) / hit.length];
                                let q = [hit.a[0] + u[0] * 0.32, hit.a[1] + u[1] * 0.32];
                                let pos_x = q[0] + hit.normal[0] * 0.002;
                                let pos_z = q[1] + hit.normal[1] * 0.002;
                                let front_x = q[0] + hit.normal[0] * 0.14;
                                let front_z = q[1] + hit.normal[1] * 0.14;
                                if eo_street::tile_key(pos_x, pos_z) == key
                                    && !w.street.buildings.contains(front_x, front_z)
                                    && w.roadway.hit(front_x, front_z, 0.35).is_none()
                                    && !has_model_near(&out.props, pos_x, pos_z, 22.0, |m| m == Model::WallMeter)
                                    && !has_model_near(&out.props, pos_x, pos_z, 1.2, |m| m != Model::TreeBasin)
                                {
                                    let y_wall = surface_height(w, clear, front_x, front_z);
                                    let y_walk = surface_height(w, clear, kerb[0] + dir[0] * 0.5, kerb[1] + dir[1] * 0.5);
                                    if (y_wall - y_walk).abs() <= 0.45 {
                                        let yaw = (-hit.normal[0]).atan2(-hit.normal[1]);
                                        out.props.push(Prop {
                                            model: Model::WallMeter,
                                            pos: [pos_x, y_wall, pos_z],
                                            yaw,
                                            scale: [1.0, 1.0, 1.0],
                                            variant: crate::wall_meter::VARIANT_RECESSED,
                                            live: Live::None,
                                        });
                                    }
                                }
                            }
                        }
                    }
                }
            }

            // ---------------------------------------------------------------
            // 2D. Commercial & Neighborhood Retail Corridors Citywide:
            //     - JCDecaux Dark-Green Domed Street Kiosk
            //     - Bigbelly Solar Compactor Bin Duo
            //     - SF Shared Spaces Redwood Cafe Parklet
            //     - Shipped CafeSet (`cafeSet-v1.glb`) & SandwichBoard (`sandwichBoard-v1.glb`)
            // ---------------------------------------------------------------
            if block_trades {
                // (1) JCDecaux dark hunter-green domed street kiosk on wide major corners.
                if (kiosk_corridor || e.class_rank >= 5) && s1 - s0 >= 22.0 {
                    if let Some(lat) = curb_furn_lat(FP_KIOSK.half_z) {
                        let pick = rng.next();
                        if pick < 0.55 {
                            let base_st = if rng.next() < 0.5 {
                                (s0 + daylighting + 2.5).min(0.5 * (s0 + s1))
                            } else {
                                (s1 - daylighting - 2.5).max(0.5 * (s0 + s1))
                            };
                            for nudge in [0.0_f64, 4.0, -4.0, 8.0, -8.0, 14.0, -14.0] {
                                let st = base_st + nudge;
                                if station_blocked(w, e, ei as usize, si, st, FP_KIOSK.half_x + 0.50, r_wins, ramp_clear, driveway_margin) {
                                    continue;
                                }
                                let fr = station_at(e, st, false);
                                let (x, z) = (fr.x + fr.nx * side * lat, fr.z + fr.nz * side * lat);
                                let is_kiosk_conflict = |m: Model| {
                                    matches!(
                                        m,
                                        Model::SfGamewellBox
                                            | Model::Bench
                                            | Model::SignalPole
                                            | Model::PedSignalPost
                                            | Model::SignalCabinet
                                            | Model::UtilityBox
                                    )
                                };
                                if eo_street::tile_key(x, z) != key
                                    || has_model_near(&out.props, x, z, 95.0, |m| m == Model::SfKioskJCDecaux)
                                    || has_model_near(&out.props, x, z, 4.2, |m| m == Model::TransitShelter)
                                    || has_model_near(&out.props, x, z, 3.5, is_kiosk_conflict)
                                    || has_model_near(&ep.props, x, z, 3.5, is_kiosk_conflict)
                                    || has_point_near(&overhead.poles, x, z, 3.5)
                                    || has_point_near(&overhead.pickets, x, z, 2.0)
                                {
                                    continue;
                                }
                                let yaw = (side * fr.nx).atan2(side * fr.nz);
                                if let Some(y) = ground_on_sidewalk(w, clear, x, z, yaw, FP_KIOSK, true) {
                                    if spot_clear_sidewalk(w, clear, x, z, yaw, FP_KIOSK, 0.35, &out.props, &ep.props, &overhead, None, y) {
                                        out.props.push(Prop {
                                            model: Model::SfKioskJCDecaux,
                                            pos: [x, y, z],
                                            yaw,
                                            scale: [1.0, 1.0, 1.0],
                                            variant: 0,
                                            live: Live::None,
                                        });
                                        break;
                                    }
                                }
                            }
                        }
                    }
                }

                // (2) Bigbelly solar compactor trash/recycling duo at commercial corners & Muni stops.
                if let Some(lat) = curb_furn_lat(FP_BIGBELLY.half_z) {
                    let candidates = [s0 + corner_setback + 1.2, s1 - corner_setback - 1.2];
                    let prob = if commercial_corridor { 0.72 } else { 0.55 };
                    for &base_st in &candidates {
                        if rng.next() > prob {
                            continue;
                        }
                        for nudge in [0.0_f64, 2.5, -2.5, 5.0, -5.0, 8.0, -8.0] {
                            let st = base_st + nudge;
                            if st < s0 + 2.0 || st > s1 - 2.0 {
                                continue;
                            }
                            if station_blocked(w, e, ei as usize, si, st, FP_BIGBELLY.half_x + 0.35, r_wins, ramp_clear, driveway_margin) {
                                continue;
                            }
                            let fr = station_at(e, st, false);
                            let (x, z) = (fr.x + fr.nx * side * lat, fr.z + fr.nz * side * lat);
                            if !near_tile(x, z, 36.0)
                                || has_point_near(&planned_bigbellies, x, z, 34.0)
                                || has_point_near(&nearby_waste_bins, x, z, 16.0)
                                || has_model_near(&out.props, x, z, 34.0, |m| m == Model::SfBigbellyBin)
                                || has_model_near(&out.props, x, z, 16.0, |m| m == Model::WasteBin)
                            {
                                continue;
                            }
                            // `-Z` chute handle & recycling slot facing sidewalk pedestrians.
                            let yaw = (side * fr.nx).atan2(side * fr.nz) + PI;
                            if let Some(y) = ground_on_sidewalk(w, clear, x, z, yaw, FP_BIGBELLY, true) {
                                if spot_clear_sidewalk(w, clear, x, z, yaw, FP_BIGBELLY, 0.45, &out.props, &ep.props, &overhead, None, y) {
                                    planned_bigbellies.push([x, z]);
                                    if eo_street::tile_key(x, z) == key {
                                        out.props.push(Prop {
                                            model: Model::SfBigbellyBin,
                                            pos: [x, y, z],
                                            yaw,
                                            scale: [1.0, 1.0, 1.0],
                                            variant: 0,
                                            live: Live::None,
                                        });
                                    }
                                    break;
                                }
                            }
                        }
                    }
                }

                // (3) SF Shared Spaces Redwood Cafe Parklet (`sfCafeParklet-v1.glb`).
                //     Restricted to neighborhood dining corridors (never on Market Street's transit
                //     boulevard, where `market_street_detail` places Morris kiosks & boarding islands).
                //     Mode A (wide dining sidewalks >= 4.06 m, e.g. Valencia/18th/Clement/Fillmore/
                //     Irving/Castro): seated 100% on `Layer::Sidewalk` behind the curb top, preserving
                //     full `CaStandards::throughway_min` ADA pedestrian path with zero bike-lane contact.
                //     Mode B (narrower dining corridors with dedicated non-kerbside-bike parking lane,
                //     e.g. Columbus/Green/Grant/Union/Stockton/18th-24th/Chestnut): seated flush at curb
                //     in parking bay, removing displaced parked cars & converted-bay parking meters.
                if parklet_corridor && name != "Market Street" && s1 - s0 >= 20.0 {
                    let span_lo = s0 + daylighting + FP_PARKLET.half_x + 1.5;
                    let span_hi = s1 - daylighting - FP_PARKLET.half_x - 1.5;
                    if span_hi > span_lo {
                        let sidewalk_lat = curb_furn_lat(FP_PARKLET.half_z).or_else(|| {
                            // Curb-flush sidewalk parklet behind the curb top, preserving the
                            // full `CaStandards::throughway_min` ADA pedestrian path on wide
                            // dining sidewalks (e.g. Valencia St 4.14 m, 18th St 4.13 m).
                            let lat = e.half + curb + 0.08 + FP_PARKLET.half_z;
                            let inner_edge = lat + FP_PARKLET.half_z;
                            ((e.half + walk) - inner_edge >= throughway).then_some(lat)
                        });
                        let cycle_clear = !seg.cycle_kerbside[si]
                            && (seg.cycle[si] <= 0.0
                                || (seg.parking[si] >= 2.15
                                    && (e.half - seg.parking[si] - seg.cycle[si] - seg.cycle_buffer[si]) >= 2.75));
                        let min_running = if seg.is_oneway() { 3.05 } else { 5.50 };
                        let running_w = 2.0 * e.half
                            - seg.parking[0].max(0.0)
                            - seg.parking[1].max(0.0)
                            - seg.cycle[0].max(0.0)
                            - seg.cycle[1].max(0.0);
                        let has_curb_bay = parklet_corridor
                            && !muni_rail
                            && seg.parking[si] >= 2.00
                            && cycle_clear
                            && running_w >= min_running
                            && walk >= throughway + 0.45;

                        let mut st = span_lo + rng.next() * 8.0;
                        while st <= span_hi {
                            let step = 34.0 + rng.next() * 16.0;
                            let try_s = st;
                            st += step;
                            if rng.next() > 0.78 {
                                continue;
                            }
                            let mut placed_parklet = false;
                            if let Some(lat) = sidewalk_lat {
                                for nudge in [0.0_f64, 2.5, -2.5, 5.0, -5.0, 8.0, -8.0, 11.5, -11.5] {
                                    let cand_s = try_s + nudge;
                                    if cand_s < span_lo || cand_s > span_hi {
                                        continue;
                                    }
                                    if station_blocked(w, e, ei as usize, si, cand_s, FP_PARKLET.half_x + 0.65, r_wins, ramp_clear, driveway_margin + 0.55) {
                                        continue;
                                    }
                                    let fr = station_at(e, cand_s, false);
                                    let yaw = (side * fr.nx).atan2(side * fr.nz); // -Z roadway barrier, +Z open sidewalk entry
                                    let (x, z) = (fr.x + fr.nx * side * lat, fr.z + fr.nz * side * lat);
                                    if eo_street::tile_key(x, z) != key
                                        || has_model_near(&out.props, x, z, 36.0, |m| matches!(m, Model::SfCafeParklet | Model::FerryCafePatio))
                                        || has_model_near(&out.props, x, z, w.std.hydrant_clear, |m| matches!(m, Model::Hydrant | Model::SfAwssHydrant))
                                        || has_model_near(&out.props, x, z, 9.0, |m| matches!(m, Model::TransitShelter | Model::BusStopFlag))
                                    {
                                        continue;
                                    }
                                    if let Some(y) = ground_on_sidewalk(w, clear, x, z, yaw, FP_PARKLET, true) {
                                        if spot_clear_sidewalk(w, clear, x, z, yaw, FP_PARKLET, 0.35, &out.props, &ep.props, &overhead, None, y) {
                                            out.props.push(Prop {
                                                model: Model::SfCafeParklet,
                                                pos: [x, y, z],
                                                yaw,
                                                scale: [1.0, 1.0, 1.0],
                                                variant: 0,
                                                live: Live::None,
                                            });
                                            placed_parklet = true;
                                            break;
                                        }
                                    }
                                }
                            }
                            if !placed_parklet && has_curb_bay {
                                let lat = e.half - FP_PARKLET.half_z;
                                for nudge in [0.0_f64, 2.5, -2.5, 5.0, -5.0, 8.0, -8.0, 11.5, -11.5] {
                                    let cand_s = try_s + nudge;
                                    if cand_s < span_lo || cand_s > span_hi {
                                        continue;
                                    }
                                    if station_blocked(w, e, ei as usize, si, cand_s, FP_PARKLET.half_x + 0.65, r_wins, ramp_clear, driveway_margin + 0.55) {
                                        continue;
                                    }
                                    let fr = station_at(e, cand_s, false);
                                    let yaw = (side * fr.nx).atan2(side * fr.nz);
                                    let (x, z) = (fr.x + fr.nx * side * lat, fr.z + fr.nz * side * lat);
                                    if eo_street::tile_key(x, z) != key
                                        || embarcadero_props::in_ferry_plaza_exclusion(x, z)
                                        || embarcadero_props::in_fmarket_platform_footprint(x, z)
                                        || near_subway(x, z)
                                        || has_model_near(&out.props, x, z, 36.0, |m| matches!(m, Model::SfCafeParklet | Model::FerryCafePatio))
                                        || has_model_near(&out.props, x, z, w.std.hydrant_clear + 1.0, |m| matches!(m, Model::Hydrant | Model::SfAwssHydrant))
                                        || has_model_near(&out.props, x, z, 11.0, |m| matches!(m, Model::TransitShelter | Model::BusStopFlag))
                                    {
                                        continue;
                                    }
                                    // Verify adjacent sidewalk curb top and asphalt gutter slope fit within the
                                    // parklet's -0.24 m downward curb skirt without floating or burying the deck.
                                    let (sy, cy) = yaw.sin_cos();
                                    let mut curb_min = f64::INFINITY;
                                    let mut curb_max = f64::NEG_INFINITY;
                                    let mut gutter_min = f64::INFINITY;
                                    let mut ok_ground = true;
                                    for lx in [-FP_PARKLET.half_x, 0.0, FP_PARKLET.half_x] {
                                        let cx = x + cy * lx + sy * (FP_PARKLET.half_z + 0.22);
                                        let cz = z - sy * lx + cy * (FP_PARKLET.half_z + 0.22);
                                        let gx = x + cy * lx - sy * (FP_PARKLET.half_z - 0.05);
                                        let gz = z - sy * lx - cy * (FP_PARKLET.half_z - 0.05);
                                        if w.street.paved_layer_at(cx, cz) != Some(eo_street::Layer::Sidewalk)
                                            || w.street.paved_layer_at(gx, gz) != Some(eo_street::Layer::Carriageway)
                                            || w.street.buildings.contains(cx, cz)
                                            || w.roadway.ramp_hit(cx, cz, 0.8)
                                        {
                                            ok_ground = false;
                                            break;
                                        }
                                        let yc = surface_height(w, clear, cx, cz);
                                        let yg = surface_height(w, clear, gx, gz);
                                        curb_min = curb_min.min(yc);
                                        curb_max = curb_max.max(yc);
                                        gutter_min = gutter_min.min(yg);
                                    }
                                    if !ok_ground || (curb_max - curb_min) > 0.30 {
                                        continue;
                                    }
                                    let y = (curb_min - 0.04).min(gutter_min + FP_PARKLET.skirt_m * 0.92);
                                    if (y - FP_PARKLET.skirt_m) > gutter_min + 0.005 || (curb_max - (y + 0.044)) > 0.32 {
                                        continue;
                                    }
                                    if let Some(sw) = clear {
                                        let ext = Extent { x, z, r: FP_PARKLET.half_x.hypot(FP_PARKLET.half_z), y0: y, y1: y + FP_PARKLET.height_m };
                                        if clearance::blocked(sw, &ext, None) {
                                            continue;
                                        }
                                    }
                                    // OBB check against props and overhead poles/pickets so the parking-lane
                                    // parklet never clips any prop while allowing sidewalk trees/lamps safely
                                    // behind the curb face.
                                    let clips_overhead = overhead.poles.iter().chain(overhead.pickets.iter()).any(|p| {
                                        let (dx, dz) = (p[0] - x, p[1] - z);
                                        let lx = (dx * cy - dz * sy).abs();
                                        let lz = (dx * sy + dz * cy).abs();
                                        lx < FP_PARKLET.half_x + 0.65 && lz < FP_PARKLET.half_z + 0.55
                                    });
                                    let clips_prop = clips_overhead
                                        || out.props.iter().chain(ep.props.iter()).any(|p| {
                                            if matches!(p.model, Model::TreeBasin | Model::ParkingMeter) {
                                                return false;
                                            }
                                            let (dx, dz) = (p.pos[0] - x, p.pos[2] - z);
                                            let lx = (dx * cy - dz * sy).abs();
                                            let lz = (dx * sy + dz * cy).abs();
                                            lx < FP_PARKLET.half_x + 0.45 && lz < FP_PARKLET.half_z + 0.35
                                        });
                                    if clips_prop {
                                        continue;
                                    }
                                    out.props.push(Prop {
                                        model: Model::SfCafeParklet,
                                        pos: [x, y, z],
                                        yaw,
                                        scale: [1.0, 1.0, 1.0],
                                        variant: 0,
                                        live: Live::None,
                                    });
                                    curbside_parklet_boxes.push(([x, z], FP_PARKLET.half_x + 2.8, sy, cy));
                                    break;
                                }
                            }
                        }
                    }
                }

                // (4) Existing shipped `cafeSet-v1.glb` along wide retail storefronts.
                if let Some(lat) = frontage_lat(FP_CAFE_SET.half_z) {
                    let span_lo = s0 + corner_setback + 2.0;
                    let span_hi = s1 - corner_setback - 2.0;
                    if span_hi > span_lo + 2.0 {
                        let mut st = span_lo + rng.next() * 10.0;
                        while st <= span_hi {
                            let step = 20.0 + rng.next() * 14.0;
                            let try_s = st;
                            st += step;
                            if rng.next() > 0.45 {
                                continue;
                            }
                            if station_blocked(w, e, ei as usize, si, try_s, FP_CAFE_SET.half_x + 0.35, r_wins, ramp_clear, driveway_margin) {
                                continue;
                            }
                            let fr = station_at(e, try_s, false);
                            let (x, z) = (fr.x + fr.nx * side * lat, fr.z + fr.nz * side * lat);
                            if eo_street::tile_key(x, z) != key
                                || has_model_near(&out.props, x, z, 16.0, |m| matches!(m, Model::CafeSet | Model::FerryCafePatio))
                            {
                                continue;
                            }
                            let yaw = (side * fr.nx).atan2(side * fr.nz);
                            if let Some(y) = ground_on_sidewalk(w, clear, x, z, yaw, FP_CAFE_SET, true) {
                                if spot_clear_sidewalk(w, clear, x, z, yaw, FP_CAFE_SET, 0.25, &out.props, &ep.props, &overhead, None, y) {
                                    out.props.push(Prop {
                                        model: Model::CafeSet,
                                        pos: [x, y, z],
                                        yaw,
                                        scale: [1.0, 1.0, 1.0],
                                        variant: 0,
                                        live: Live::None,
                                    });
                                }
                            }
                        }
                    }
                }

                // (5) Existing shipped `sandwichBoard-v1.glb` beside retail storefronts & cafe fronts.
                if let Some(lat) = frontage_lat(FP_SANDWICH_BOARD.half_z)
                    .or_else(|| curb_furn_lat(FP_SANDWICH_BOARD.half_z))
                {
                    let span_lo = s0 + corner_setback + 1.5;
                    let span_hi = s1 - corner_setback - 1.5;
                    if span_hi > span_lo + 2.0 {
                        let mut st = span_lo + rng.next() * 9.0;
                        while st <= span_hi {
                            let step = 18.0 + rng.next() * 14.0;
                            let try_s = st;
                            let angle_jitter = (rng.next() - 0.5) * 0.36;
                            let var = (rng.next() * 3.0) as u16;
                            st += step;
                            if rng.next() > 0.42 {
                                continue;
                            }
                            if station_blocked(w, e, ei as usize, si, try_s, FP_SANDWICH_BOARD.half_x + 0.30, r_wins, ramp_clear, driveway_margin) {
                                continue;
                            }
                            let fr = station_at(e, try_s, false);
                            let (x, z) = (fr.x + fr.nx * side * lat, fr.z + fr.nz * side * lat);
                            if eo_street::tile_key(x, z) != key
                                || has_model_near(&out.props, x, z, 15.0, |m| m == Model::SandwichBoard)
                            {
                                continue;
                            }
                            // Angle A-frame roughly facing pedestrian flow along the sidewalk.
                            let yaw = (side * fr.nx).atan2(side * fr.nz) + FRAC_PI_2 + angle_jitter;
                            if let Some(y) = ground_on_sidewalk(w, clear, x, z, yaw, FP_SANDWICH_BOARD, true) {
                                if spot_clear_sidewalk(w, clear, x, z, yaw, FP_SANDWICH_BOARD, 0.25, &out.props, &ep.props, &overhead, None, y) {
                                    out.props.push(Prop {
                                        model: Model::SandwichBoard,
                                        pos: [x, y, z],
                                        yaw,
                                        scale: [1.0, 1.0, 1.0],
                                        variant: var.min(2),
                                        live: Live::None,
                                    });
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    // -----------------------------------------------------------------------
    // Pass 3: Muni stop Bigbelly solar bin pairing (outside boarding pad).
    // -----------------------------------------------------------------------
    let stop_anchors: Vec<(f64, f64)> = out
        .props
        .iter()
        .filter(|p| matches!(p.model, Model::TransitShelter | Model::BusStopFlag))
        .map(|p| (p.pos[0], p.pos[2]))
        .collect();
    for (sx, sz) in stop_anchors {
        if has_model_near(&out.props, sx, sz, 18.0, |m| m == Model::SfBigbellyBin)
            || has_point_near(&planned_bigbellies, sx, sz, 18.0)
        {
            continue;
        }
        let Some((facing, _, ei, si)) = nearest_curb_facing(w, &entries, sx, sz) else { continue };
        let e = &w.street.plan.entries[ei as usize];
        let Some((st0, _, _)) = project(e, sx, sz) else { continue };
        let walk = e.walks[si];
        let side = if si == 0 { 1.0 } else { -1.0 };
        let lat = e.half + curb + kerb_off + FP_BIGBELLY.half_z;
        if (e.half + walk) - (lat + FP_BIGBELLY.half_z) < throughway {
            continue;
        }
        let r_wins = segment_kerb_ramps(e, &w.street.o);
        let ep = w.entry_props(ei);
        for offset in [3.2_f64, -3.2_f64, 5.5_f64, -5.5_f64] {
            let st = st0 + offset;
            if station_blocked(w, e, ei as usize, si, st, FP_BIGBELLY.half_x + 0.35, &r_wins[si], ramp_clear, driveway_margin) {
                continue;
            }
            let fr = station_at(e, st, false);
            let (x, z) = (fr.x + fr.nx * side * lat, fr.z + fr.nz * side * lat);
            if eo_street::tile_key(x, z) != key
                || has_point_near(&planned_bigbellies, x, z, 16.0)
                || has_point_near(&nearby_waste_bins, x, z, 16.0)
                || has_model_near(&out.props, x, z, 16.0, |m| matches!(m, Model::SfBigbellyBin | Model::WasteBin))
            {
                continue;
            }
            let yaw = facing + PI;
            if let Some(y) = ground_on_sidewalk(w, clear, x, z, yaw, FP_BIGBELLY, true) {
                if spot_clear_sidewalk(w, clear, x, z, yaw, FP_BIGBELLY, 0.45, &out.props, &ep.props, &overhead, None, y) {
                    planned_bigbellies.push([x, z]);
                    out.props.push(Prop {
                        model: Model::SfBigbellyBin,
                        pos: [x, y, z],
                        yaw,
                        scale: [1.0, 1.0, 1.0],
                        variant: 0,
                        live: Live::None,
                    });
                    break;
                }
            }
        }
    }

    // Remove any static parked car and converted-bay parking meter displaced by a curbside
    // Shared Spaces parklet so meters never overhang the redwood top rail at the curb lip.
    if !curbside_parklet_boxes.is_empty() {
        out.parked.retain(|c| {
            !curbside_parklet_boxes
                .iter()
                .any(|(center, r, _, _)| (c.pos[0] - center[0]).hypot(c.pos[2] - center[1]) < *r)
        });
        out.props.retain(|p| {
            if p.model != Model::ParkingMeter {
                return true;
            }
            !curbside_parklet_boxes.iter().any(|(center, _, sy, cy)| {
                let (dx, dz) = (p.pos[0] - center[0], p.pos[2] - center[1]);
                let lx = (dx * cy - dz * sy).abs();
                let lz = (dx * sy + dz * cy).abs();
                lx < FP_PARKLET.half_x + 0.35 && lz < FP_PARKLET.half_z + 0.90
            })
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::{BTreeMap, BTreeSet};

    #[test]
    fn switch_helpers_respect_default_off_and_last_flag_wins() {
        assert_eq!(last_given(&["--play-look"]), None);
        assert_eq!(last_given(&["--vlog-street-assets"]), Some(true));
        assert_eq!(last_given(&["--vlog-street-assets", "--no-vlog-street-assets"]), Some(false));
        assert_eq!(last_given(&["--no-vlog-street-assets", "--vlog-street-assets"]), Some(true));
        with_enabled(false, || assert!(!enabled()));
        with_enabled(true, || assert!(enabled()));
    }

    #[test]
    fn kill_switch_off_leaves_tiles_exact_and_on_populates_sf_districts_cleanly() {
        let paths = eo_data::DataPaths::discover().expect("repo root");
        let city = eo_data::City::load(&paths).expect("city data");
        let w = crate::load_world(&paths).expect("props world");
        // Match `--play-look` (`--surveyed-furniture` + buildings + overhead poles/pickets)
        // without mutating process-global atomics so parallel `eo-props` tests never race.
        let mut f = crate::furniture::Furniture::with_buildings(
            &w,
            crate::furniture::data::FurnitureJs::load().expect("furniture js"),
            &city.buildings,
        )
        .expect("furniture world");
        f.surveyed_first = true;
        let _ = w.furniture.set(std::sync::Arc::new(f));
        crate::overhead::install(&w, crate::overhead::DropBuilding::from_city(&city.buildings))
            .expect("overhead install");

        // Sample iconic tiles across all major Round 3 SF districts & commercial/residential corridors,
        // anchored near the real SF neighborhood hearts (Market St, Valencia 16th-24th, North Beach
        // Columbus & Green, Russian Hill Hyde & Lombard, Alamo Square Steiner, Clement/Irving, Embarcadero).
        let frame = eo_data::Frame::sf();
        let gscale = eo_data::groundscale::scale();
        let districts: &[(&str, [f64; 2], &[&str])] = &[
            ("Market St", [37.7910, -122.3976], &["Market Street"]),
            ("Valencia / Mission", [37.7615, -122.4215], &["Valencia Street", "18th Street", "24th Street"]),
            ("North Beach", [37.7995, -122.4090], &["Columbus Avenue", "Green Street", "Grant Avenue", "Union Street"]),
            ("Russian Hill", [37.8015, -122.4195], &["Hyde Street", "Lombard Street", "Filbert Street"]),
            ("Alamo Square", [37.7765, -122.4328], &["Steiner Street", "Fulton Street", "Hayes Street"]),
            ("Richmond / Sunset", [37.7825, -122.4640], &["Clement Street", "Irving Street"]),
            ("Embarcadero", [37.7955, -122.3935], &["The Embarcadero"]),
        ];
        let mut district_tiles: Vec<(&str, BTreeSet<(i32, i32)>)> = Vec::new();
        let mut tile_label: BTreeMap<(i32, i32), &'static str> = BTreeMap::new();
        let mut ordered_tiles: Vec<(i32, i32)> = Vec::new();
        let mut tiles: BTreeSet<(i32, i32)> = BTreeSet::new();
        for &(label, anchor, streets) in districts {
            let ax = (anchor[1] - frame.center_lon) * frame.m_per_deg_lon * gscale;
            let az = -(anchor[0] - frame.center_lat) * frame.m_per_deg_lat * gscale;
            let mut dt = BTreeSet::new();
            for &name in streets {
                let mut cands: Vec<(f64, (i32, i32))> = w
                    .street
                    .plan
                    .entries
                    .iter()
                    .filter(|e| w.segment_of(e).street_name == name && e.length >= 20.0)
                    .map(|e| {
                        let mid = station_at(e, 0.5 * e.length, false);
                        let d = (mid.x - ax).hypot(mid.z - az);
                        (d, eo_street::tile_key(mid.x, mid.z))
                    })
                    .collect();
                cands.sort_by(|a, b| a.0.total_cmp(&b.0));
                for (_, tk) in cands {
                    if dt.len() >= 3 {
                        break;
                    }
                    if dt.insert(tk) && tiles.insert(tk) {
                        tile_label.insert(tk, label);
                        ordered_tiles.push(tk);
                    }
                }
            }
            district_tiles.push((label, dt));
        }
        assert!(tiles.len() >= 14, "expected >= 14 multi-district SF tiles, got {}", tiles.len());

        // 1. Kill switch OFF: zero vlog hero models placed.
        let off_counts: BTreeMap<(i32, i32), usize> = with_enabled(false, || {
            ordered_tiles
                .iter()
                .map(|&tk| {
                    let tp = w.plan_tile(tk);
                    let vlog_n = tp
                        .props
                        .iter()
                        .filter(|p| {
                            matches!(
                                p.model,
                                Model::RecologyCartCluster
                                    | Model::SfGamewellBox
                                    | Model::SfKioskJCDecaux
                                    | Model::SfCafeParklet
                                    | Model::SfAwssHydrant
                                    | Model::SfBigbellyBin
                            )
                        })
                        .count();
                    assert_eq!(vlog_n, 0, "OFF must emit zero vlog props in tile {tk:?}");
                    (tk, tp.props.len())
                })
                .collect()
        });

        // 2. Kill switch ON: citywide residential & commercial hero props appear with strict
        //    grounding, CVC 22514 hydrant clearance, overhead pole clearance & zero collisions.
        let mut totals: BTreeMap<Model, usize> = BTreeMap::new();
        let mut per_tile: BTreeMap<(i32, i32), BTreeMap<Model, usize>> = BTreeMap::new();
        let mut samples: BTreeMap<Model, Vec<(&'static str, f64, f64, f64)>> = BTreeMap::new();
        let mut all_bigbellies: Vec<[f64; 2]> = Vec::new();
        with_enabled(true, || {
            for &tk in &ordered_tiles {
                let tp = w.plan_tile(tk);
                let ov = crate::overhead::tile_footprints(&w, tk);
                let parklet_n = tp.props.iter().filter(|p| p.model == Model::SfCafeParklet).count();
                assert!(
                    tp.props.len() + parklet_n * 4 >= off_counts[&tk],
                    "ON must not drop baseline tile props beyond converted parklet-bay meters in {tk:?}"
                );
                let mut tile_entries: Vec<u32> = Vec::new();
                for dz in -1..=1 {
                    for dx in -1..=1 {
                        if let Some(t) = w.street.tiles.get(&(tk.0 + dx, tk.1 + dz)) {
                            tile_entries.extend(t.spans.iter().map(|s| s.0));
                        }
                    }
                }
                tile_entries.sort_unstable();
                tile_entries.dedup();
                for (pi, p) in tp.props.iter().enumerate() {
                    if !matches!(
                        p.model,
                        Model::RecologyCartCluster
                            | Model::SfGamewellBox
                            | Model::SfKioskJCDecaux
                            | Model::SfCafeParklet
                            | Model::SfAwssHydrant
                            | Model::SfBigbellyBin
                            | Model::CafeSet
                            | Model::SandwichBoard
                            | Model::UtilityBox
                    ) {
                        continue;
                    }
                    *totals.entry(p.model).or_default() += 1;
                    *per_tile.entry(tk).or_default().entry(p.model).or_default() += 1;
                    if !matches!(
                        p.model,
                        Model::RecologyCartCluster
                            | Model::SfGamewellBox
                            | Model::SfKioskJCDecaux
                            | Model::SfCafeParklet
                            | Model::SfAwssHydrant
                            | Model::SfBigbellyBin
                    ) {
                        continue;
                    }
                    let (lat, lon) = frame.unproject(p.pos[0] / gscale, p.pos[2] / gscale);
                    let list = samples.entry(p.model).or_default();
                    let dist_name = tile_label[&tk];
                    if list.len() < 4 && !list.iter().any(|(d, _, _, _)| *d == dist_name) {
                        list.push((dist_name, lat, lon, p.yaw.to_degrees()));
                    }
                    assert_eq!(eo_street::tile_key(p.pos[0], p.pos[2]), tk, "prop owned by wrong tile");
                    assert!(p.pos[1].is_finite(), "non-finite height for {:?}", p.model);
                    assert!(
                        !w.street.buildings.contains(p.pos[0], p.pos[2]),
                        "{:?} inside building at {:?}",
                        p.model,
                        p.pos
                    );
                    assert!(
                        !embarcadero_props::in_ferry_plaza_exclusion(p.pos[0], p.pos[2]),
                        "{:?} intruded into Ferry Plaza exclusion",
                        p.model
                    );
                    assert!(
                        !near_subway(p.pos[0], p.pos[2]),
                        "{:?} intruded into BART/Muni stairwell pit",
                        p.model
                    );
                    if p.model != Model::SfCafeParklet {
                        assert_eq!(
                            w.street.paved_layer_at(p.pos[0], p.pos[2]),
                            Some(eo_street::Layer::Sidewalk),
                            "{:?} must sit on Layer::Sidewalk at {:?}",
                            p.model,
                            p.pos
                        );
                    }
                    // Verify Round 3B & 3C collision, CVC 22514, Market St & Bigbelly dedup invariants:
                    if p.model == Model::SfBigbellyBin {
                        all_bigbellies.push([p.pos[0], p.pos[2]]);
                    }
                    if p.model == Model::SfCafeParklet {
                        if let Some((_, _, ei, _)) = nearest_curb_facing(&w, &tile_entries, p.pos[0], p.pos[2]) {
                            let sname = &w.segment_of(&w.street.plan.entries[ei as usize]).street_name;
                            assert_ne!(
                                sname, "Market Street",
                                "SfCafeParklet must not be placed on Market Street ({lat:.6},{lon:.6})"
                            );
                        }
                        let (sy, cy) = p.yaw.sin_cos();
                        let hits_meter = tp.props.iter().any(|q| {
                            if q.model != Model::ParkingMeter {
                                return false;
                            }
                            let (dx, dz) = (q.pos[0] - p.pos[0], q.pos[2] - p.pos[2]);
                            let lx = (dx * cy - dz * sy).abs();
                            let lz = (dx * sy + dz * cy).abs();
                            lx < FP_PARKLET.half_x + 0.35 && lz < FP_PARKLET.half_z + 0.90
                        });
                        assert!(
                            !hits_meter,
                            "SfCafeParklet has overhanging curb-bay ParkingMeter at {lat:.6},{lon:.6}"
                        );
                    }
                    if p.model == Model::SfKioskJCDecaux {
                        assert!(
                            !has_point_near(&ov.poles, p.pos[0], p.pos[2], 3.45),
                            "SfKioskJCDecaux within 3.5 m of overhead pole at {lat:.6},{lon:.6}"
                        );
                        assert!(
                            !has_model_near_except(&tp.props, Some(pi), p.pos[0], p.pos[2], 3.45, |m| {
                                matches!(
                                    m,
                                    Model::SfGamewellBox
                                        | Model::Bench
                                        | Model::SignalPole
                                        | Model::PedSignalPost
                                        | Model::SignalCabinet
                                        | Model::UtilityBox
                                )
                            }),
                            "SfKioskJCDecaux within 3.5 m of Gamewell/Bench/SignalPole at {lat:.6},{lon:.6}"
                        );
                    }
                    if p.model == Model::SfGamewellBox {
                        assert!(
                            !has_point_near(&ov.poles, p.pos[0], p.pos[2], 1.25),
                            "SfGamewellBox within 1.25 m of overhead pole at {lat:.6},{lon:.6}"
                        );
                    }
                    if p.model == Model::SfAwssHydrant {
                        assert!(
                            !has_model_near_except(&tp.props, Some(pi), p.pos[0], p.pos[2], 2.45, |m| {
                                matches!(m, Model::ParkingMeter | Model::PayStation)
                            }),
                            "CVC 22514 violation: SfAwssHydrant within 2.5 m of meter at {lat:.6},{lon:.6}"
                        );
                        assert!(
                            !has_model_near_except(&tp.props, Some(pi), p.pos[0], p.pos[2], 1.20, |m| {
                                matches!(
                                    m,
                                    Model::SignPole
                                        | Model::SignPost
                                        | Model::SignalPole
                                        | Model::PedSignalPost
                                        | Model::Mailbox
                                )
                            }),
                            "SfAwssHydrant within 1.2 m of sign/signal/mailbox at {lat:.6},{lon:.6}"
                        );
                        assert!(
                            !has_point_near(&ov.poles, p.pos[0], p.pos[2], 1.20)
                                && !has_point_near(&ov.pickets, p.pos[0], p.pos[2], 1.20),
                            "SfAwssHydrant within 1.2 m of overhead pole/picket at {lat:.6},{lon:.6}"
                        );
                    }
                    // Verify seated height never floats above drawn ground:
                    let ground_y = w.street.surface_at(p.pos[0], p.pos[2], None);
                    if p.model == Model::SfCafeParklet {
                        assert!(
                            p.pos[1] - FP_PARKLET.skirt_m <= ground_y + 0.01,
                            "SfCafeParklet skirt floats above surface ({} > {})",
                            p.pos[1] - FP_PARKLET.skirt_m,
                            ground_y
                        );
                        assert!(
                            p.pos[1] <= ground_y + 0.23,
                            "SfCafeParklet origin too high above gutter ({} > {} + 0.23)",
                            p.pos[1],
                            ground_y
                        );
                    } else {
                        assert!(
                            p.pos[1] <= ground_y + 0.02,
                            "{:?} floats above surface ({} > {})",
                            p.model,
                            p.pos[1],
                            ground_y
                        );
                    }
                }
            }
        });

        let mut district_totals: BTreeMap<&str, BTreeMap<Model, usize>> = BTreeMap::new();
        for (label, dt) in &district_tiles {
            let mut sum: BTreeMap<Model, usize> = BTreeMap::new();
            for tk in dt {
                if let Some(m) = per_tile.get(tk) {
                    for (&k, &v) in m {
                        *sum.entry(k).or_default() += v;
                    }
                }
            }
            eprintln!("  district [{label:18}] ({} tiles): {sum:?}", dt.len());
            district_totals.insert(label, sum);
        }
        eprintln!("vlog_street_props multi-district totals across {} tiles: {totals:?}", tiles.len());
        for (model, pts) in &samples {
            for (dist, lat, lon, yaw_deg) in pts {
                eprintln!("  hero-closeup {model:?} [{dist}]: lat={lat:.6}, lon={lon:.6}, yaw={yaw_deg:.1}deg");
            }
        }
        // Cross-tile & same-tile Bigbelly dedup invariant: zero pairs within 16.0 m anywhere.
        for a in 0..all_bigbellies.len() {
            for b in (a + 1)..all_bigbellies.len() {
                let d = (all_bigbellies[a][0] - all_bigbellies[b][0])
                    .hypot(all_bigbellies[a][1] - all_bigbellies[b][1]);
                assert!(
                    d >= 15.9,
                    "back-to-back SfBigbellyBin pair {:.2} m apart (< 16 m): {:?} vs {:?}",
                    d,
                    frame.unproject(all_bigbellies[a][0] / gscale, all_bigbellies[a][1] / gscale),
                    frame.unproject(all_bigbellies[b][0] / gscale, all_bigbellies[b][1] / gscale),
                );
            }
        }
        assert_eq!(
            district_totals["Market St"].get(&Model::SfCafeParklet).copied().unwrap_or(0),
            0,
            "expected zero SfCafeParklet on Market St"
        );
        assert!(totals.get(&Model::RecologyCartCluster).copied().unwrap_or(0) >= 4, "expected Recology clusters in residential SF");
        assert!(totals.get(&Model::SfGamewellBox).copied().unwrap_or(0) > 0, "expected Gamewell call boxes at SF corners");
        assert!(totals.get(&Model::SfAwssHydrant).copied().unwrap_or(0) > 0, "expected AWSS hydrants across SF");
        assert!(totals.get(&Model::SfBigbellyBin).copied().unwrap_or(0) >= 12, "expected >= 12 Bigbelly bins across commercial corridors");
        assert!(totals.get(&Model::SfCafeParklet).copied().unwrap_or(0) >= 3, "expected SF Cafe Parklets across dining corridors");
        assert!(totals.get(&Model::SfKioskJCDecaux).copied().unwrap_or(0) > 0, "expected JCDecaux kiosks on major SF corridors");
        assert!(
            district_totals["Market St"].get(&Model::SfBigbellyBin).copied().unwrap_or(0) > 0,
            "expected Bigbelly bin on Market St"
        );
        assert!(
            district_totals["Valencia / Mission"].get(&Model::SfBigbellyBin).copied().unwrap_or(0) > 0,
            "expected Bigbelly bin in Valencia / Mission"
        );
        assert!(
            district_totals["North Beach"].get(&Model::SfBigbellyBin).copied().unwrap_or(0) > 0,
            "expected Bigbelly bin in North Beach"
        );
        assert!(
            district_totals["Valencia / Mission"].get(&Model::SfCafeParklet).copied().unwrap_or(0) > 0,
            "expected SfCafeParklet in Valencia / Mission"
        );
        assert!(
            district_totals["North Beach"].get(&Model::SfCafeParklet).copied().unwrap_or(0) > 0,
            "expected SfCafeParklet in North Beach"
        );
        let res_recology = district_totals["Russian Hill"].get(&Model::RecologyCartCluster).copied().unwrap_or(0)
            + district_totals["Alamo Square"].get(&Model::RecologyCartCluster).copied().unwrap_or(0);
        assert!(res_recology >= 3, "expected >= 3 Recology clusters across Russian Hill + Alamo Square, got {res_recology}");
    }
}
