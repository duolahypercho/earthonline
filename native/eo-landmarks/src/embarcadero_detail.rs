//! The Embarcadero corridor architectural waterfront detail (1:1 surveyed San Francisco).
//!
//! Grounds The Embarcadero — from Pier 7 and Broadway past Pier 5, Pier 3, Pier 1,
//! the San Francisco Ferry Building, Harry Bridges Plaza, and F-Market streetcar
//! platforms south to Pier 14 and Rincon Park — in surveyed San Francisco geometry,
//! California street standards (`eo_data::CaStandards`), and 4K CC0 PBR surface tags
//! (`eo_render::cc0::structure_class_for`).
//!
//! Surveyed sources:
//! - Ferry Building local frame & parapet datum: `data/ferry-building.json` (OSM way 558731934).
//! - F-Market boarding platforms: `data/sf-rail-platforms.json` (OSM ways 196670577, 196670575,
//!   556413478, 556413473; ODbL).
//! - Pier 7 outline & timber deck: OpenStreetMap `way/23605169` (ODbL, `surface=wood`).
//! - Canary Island date palm sites: DataSF street tree list (`props-js.json.gz`, PDDL 1.0).
//! - Waterfront benches, bins, wayfinding kiosks, historic plaques, flagpoles & Harry Bridges
//!   Plaza bounds: OpenStreetMap (`external/osm/SanFrancisco.osm.gz`, ODbL).
//! - Street, curb, tactile warning, railing, planter, and clearance metrics:
//!   `scripts/world-data/sources/california-street-standards.json` via `CaStandards`.
//!
//! Horizontal coordinates are stored in 1:1 surveyed metres (`x` east, `z` south from
//! 37.778 N, 122.4194 W) and scaled to the runtime plan via `eo_data::groundscale::plan`.
//! Vertical architectural dimensions remain true 1:1 metres.
//!
//! Kill switch: `--no-embarcadero-detail` disables all geometry, lights, walkable deck
//! overlays, Pier 7 railing replacement, and Embarcadero prop overrides, restoring
//! previous output cleanly.

use crate::data::Material;
use crate::geometry::{ALL, MeshArrays, NO_BOTTOM, Rgb, V3, srgb_hex};
use crate::set::{Structure, plain_material};
use crate::LandmarkLight;
use eo_data::CaStandards;
use std::f64::consts::{FRAC_PI_2, PI, TAU};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU8, Ordering};

/// Command-line kill switch (`eo-app --no-embarcadero-detail`) restoring previous output.
pub const SWITCH: &str = "--no-embarcadero-detail";

// 0 = read CLI args, 1 = forced off, 2 = forced on (deterministic unit tests).
static OVERRIDE: AtomicU8 = AtomicU8::new(0);

pub fn set_enabled(on: bool) {
    OVERRIDE.store(if on { 2 } else { 1 }, Ordering::Relaxed);
}

pub fn clear_override() {
    OVERRIDE.store(0, Ordering::Relaxed);
}

/// Whether Embarcadero corridor architectural detail is enabled (`--no-embarcadero-detail` turns it off).
pub fn enabled() -> bool {
    match OVERRIDE.load(Ordering::Relaxed) {
        1 => false,
        2 => true,
        _ => {
            static CLI_ON: OnceLock<bool> = OnceLock::new();
            *CLI_ON.get_or_init(|| !std::env::args().any(|a| a == SWITCH))
        }
    }
}

/// Result of building The Embarcadero corridor architectural detail.
#[derive(Clone, Debug, Default)]
pub struct EmbarcaderoDetail {
    pub structures: Vec<Structure>,
    pub lights: Vec<LandmarkLight>,
    pub walk_faces: Vec<[[f32; 3]; 3]>,
    pub barrier_faces: Vec<[[f32; 3]; 3]>,
    pub triangles: usize,
}

/// Street, curb, tactile, railing, planter, and clearance metrics loaded from `CaStandards`.
#[derive(Clone, Copy, Debug)]
pub struct EmbarcaderoStandards {
    pub curb_height_m: f64,
    pub tactile_depth_m: f64,
    pub tactile_dome_h_m: f64,
    pub level_change_max_m: f64,
    pub throughway_clear_m: f64,
    pub curb_vertical_offset_m: f64,
    pub planter_solid_max_m: f64,
    pub railing_typical_h_m: f64,
    pub scoring_grid_m: f64,
}

impl EmbarcaderoStandards {
    pub fn load() -> Self {
        let std = CaStandards::bundled().expect("bundled california-street-standards.json");
        let dome_h = std
            .metric_range("detectable-warning-dome-geometry", "height")
            .map(|r| 0.5 * (r[0] + r[1]))
            .expect("detectable-warning-dome-geometry height");
        Self {
            curb_height_m: std.metric("curb-height-sf-standard").expect("curb-height-sf-standard"),
            tactile_depth_m: std
                .metric_key("detectable-warning-size", "depthMin")
                .expect("detectable-warning-size depthMin"),
            tactile_dome_h_m: dome_h,
            level_change_max_m: std.metric("level-change-vertical-max").expect("level-change-vertical-max"),
            throughway_clear_m: std
                .metric_key("sidewalk-throughway-zone-sf", "default")
                .expect("sidewalk-throughway-zone-sf default"),
            curb_vertical_offset_m: std
                .metric_key("sidewalk-edge-zone-sf", "verticalElementOffsetFromCurb")
                .expect("sidewalk-edge-zone-sf verticalElementOffsetFromCurb"),
            planter_solid_max_m: std
                .metric_key("minor-sidewalk-encroachment-heights-sf", "planterSolidBelow")
                .expect("minor-sidewalk-encroachment-heights-sf planterSolidBelow"),
            railing_typical_h_m: std
                .metric_key("minor-sidewalk-encroachment-heights-sf", "fenceTypicalMax")
                .expect("minor-sidewalk-encroachment-heights-sf fenceTypicalMax"),
            scoring_grid_m: std.metric("sidewalk-scoring-grid-sf").expect("sidewalk-scoring-grid-sf"),
        }
    }
}

// ---------------------------------------------------------------------------
// Ferry Building local frame (matches `ferry_building.rs` & `embarcadero_props.rs`)
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug)]
struct Frame {
    o: [f64; 2],
    /// Unit vector NW -> SE along Ferry Building west arcade (`+u`).
    u: [f64; 2],
    /// Unit vector bayside -> cityside (`+v`, toward Market Street).
    v: [f64; 2],
    /// Scaled Ferry Building depth (`west -> bay`, positive metres).
    depth: f64,
    /// Ferry Building nave hipped roof eave height above floor datum (`ferry-building.json`, `15.6 m`).
    roof_eave_m: f64,
    /// Parapet top above Ferry Building floor datum (`16.1 m`).
    parapet_m: f64,
    /// Current runtime groundscale factor.
    gs: f64,
}

impl Frame {
    fn current() -> Self {
        let sp = crate::ferry_building::spec();
        let gs = eo_data::groundscale::scale();
        let sc = |p: [f64; 2]| [p[0] * gs, p[1] * gs];
        let nw = sc(sp.record.north_west);
        let nb = sc(sp.record.north_bay);
        let sb = sc(sp.record.south_bay);
        let sw = sc(sp.record.south_west);
        let len = (sw[0] - nw[0]).hypot(sw[1] - nw[1]);
        let u = [(sw[0] - nw[0]) / len, (sw[1] - nw[1]) / len];
        let mut v = [-u[1], u[0]];
        if (nw[0] - nb[0]) * v[0] + (nw[1] - nb[1]) * v[1] < 0.0 {
            v = [-v[0], -v[1]];
        }
        let local = |p: [f64; 2]| {
            let d = [p[0] - nw[0], p[1] - nw[1]];
            [d[0] * u[0] + d[1] * u[1], d[0] * v[0] + d[1] * v[1]]
        };
        let depth = -local(nb)[1].min(local(sb)[1]);
        Self {
            o: nw,
            u,
            v,
            depth,
            roof_eave_m: sp.inferred.roof_eave_m,
            parapet_m: sp.body.parapet_top_m,
            gs,
        }
    }

    /// Surveyed Ferry-local `(u_surv, v_surv)` to drawn world `[x, z]`.
    fn uv_world(&self, u_surv: f64, v_surv: f64) -> [f64; 2] {
        let us = u_surv * self.gs;
        let vs = v_surv * self.gs;
        [
            self.o[0] + self.u[0] * us + self.v[0] * vs,
            self.o[1] + self.u[1] * us + self.v[1] * vs,
        ]
    }

    /// Surveyed world `[x, z]` to drawn world `[x, z]`.
    fn plan(&self, p: [f64; 2]) -> [f64; 2] {
        [p[0] * self.gs, p[1] * self.gs]
    }

    /// Drawn world `[x, z]` to surveyed Ferry-local `(u, v)`.
    fn world_to_uv_surv(&self, x: f64, z: f64) -> (f64, f64) {
        let dx = x - self.o[0];
        let dz = z - self.o[1];
        ((dx * self.u[0] + dz * self.u[1]) / self.gs, (dx * self.v[0] + dz * self.v[1]) / self.gs)
    }

    /// Yaw angle (for `MeshArrays::box_`) aligning local `+X` with `+u` (NW -> SE).
    fn yaw_u(&self) -> f64 {
        self.u[1].atan2(self.u[0])
    }
}

/// Whether drawn world `(x, z)` lies within Pier 7 (`way/23605169`, `u in [-375, -335]`,
/// `v in [-268, -2]`). Used by `waterfront.rs` to yield Pier 7's generic concrete
/// railings to our surveyed heritage-green Victorian X-lattice railings and lanterns.
pub fn is_pier7(x: f64, z: f64) -> bool {
    let f = Frame::current();
    let (u, v) = f.world_to_uv_surv(x, z);
    (-375.0..=-335.0).contains(&u) && (-268.0..=-2.0).contains(&v)
}

/// Check if a surveyed Ferry-local `(u, v)` falls inside the Ferry Building south-arcade
/// café patios (`embarcadero_props.rs`, `u in [148.5, 192.5]`, `v in [0.0, 4.8]`) or
/// inside the Ferry Building footprint itself (`u in [-1, 202]`, `v in [-depth-1, 0.5]`).
fn inside_cafe_or_ferry(u_surv: f64, v_surv: f64) -> bool {
    let in_cafe = (148.0..=193.0).contains(&u_surv) && (-0.5..=5.0).contains(&v_surv);
    let in_building = (-1.5..=202.5).contains(&u_surv) && (-52.0..=0.8).contains(&v_surv);
    let in_pavilion = (76.0..=124.0).contains(&u_surv) && (-5.0..=5.5).contains(&v_surv);
    in_cafe || in_building || in_pavilion
}

// ---------------------------------------------------------------------------
// Surveyed coordinates (1:1 metres, OSM / DataSF / sf-rail-platforms.json)
// ---------------------------------------------------------------------------

/// Surveyed Embarcadero north-median Canary Island date palms (DataSF `props-js.json.gz`,
/// Broadway -> Washington `u=-554..-173`): `(x_surv, z_surv, compact_half_w)`.
/// Standard wide median islands use `hz = 0.66 m` (`>= 1.1 m` road margin); tight median curb
/// strips (`road_m >= 0.60 m`) use compact `hz = 0.50 m` so zero planter walls encroach on travel lanes.
const MEDIAN_PALMS_SURVEYED: &[(f64, f64, bool)] = &[
    (1847.30, -2430.10, false), (1857.70, -2437.10, false),
    (1863.90, -2405.60, false), (1875.00, -2412.60, false),
    (1875.10, -2391.30, false), (1884.90, -2397.60, false),
    (1943.60, -2294.50, false), (1959.60, -2271.90, false),
    (1975.40, -2248.70, false), (1992.40, -2225.30, false),
    (2054.30, -2138.10, false), (2063.40, -2144.60, false),
    // Compact curb-strip planter on the foreground Embarcadero/Washington median palm (`road_m=0.64m, rail_d=4.47m`)
    (2075.80, -2125.60, true),
];

/// Surveyed Harry Bridges Plaza crescent of Canary Island date palms (DataSF `props-js.json.gz`,
/// sweeping arc across from the Ferry Building along `v = 65..84 m`, keeping `>= 5.1 m` road
/// clearance and `>= 8.4 m` F-Market rail clearance).
const HARRY_BRIDGES_PALMS_SURVEYED: &[[f64; 2]] = &[
    [2150.30, -1963.80], [2155.00, -1955.60],
    [2158.40, -1947.00], [2161.90, -1938.50],
    [2165.20, -1931.20], [2169.40, -1923.80],
    [2173.30, -1915.30], [2177.60, -1907.20],
    [2181.90, -1900.00], [2186.20, -1892.90],
    [2191.60, -1885.20],
    [2225.20, -1843.80], [2231.70, -1837.90],
    [2237.70, -1832.00], [2244.90, -1826.70],
    [2252.40, -1820.40], [2258.80, -1815.20],
    [2266.30, -1809.50], [2273.90, -1805.20],
];

/// Surveyed F-Market boarding platforms (`data/sf-rail-platforms.json` ways
/// 196670577, 196670575, 556413478, 556413473): `(u0, u1, v0, v1, track_on_high_v, has_ferry_blade)`.
/// - `track_on_high_v = true`: tracks run on `+v` (west) edge, bike lane / carriageway on `-v` (east).
/// - `track_on_high_v = false`: tracks run on `-v` (east) edge, southbound carriageway on `+v` (west).
const FMARKET_PLATFORMS: &[(f64, f64, f64, f64, bool, bool)] = &[
    // Ferry Building Northbound (way 196670577) — tracks on +v (west), NB Embarcadero on -v (east)
    (60.3, 83.4, 34.8, 37.8, true, true),
    // Ferry Building Southbound (way 196670575, stop 17283) — tracks on -v (east), SB Embarcadero on +v (west)
    (118.4, 142.3, 46.4, 49.1, false, true),
    // Washington / Pier 1 Southbound (way 556413478)
    (-86.1, -60.1, 45.9, 49.0, false, false),
    // Washington / Pier 3 Northbound (way 556413473)
    (-157.7, -134.7, 34.4, 38.0, true, false),
];

/// Surveyed 29-vertex Pier 7 perimeter from `public/data/sf/sf-map-citywide.json.gz`
/// (OSM `way/23605169`, `surface=wood`, 1:1 surveyed metres). Used as fallback when
/// `ShorePress::pier_at` is unavailable (e.g. headless unit tests); at runtime `ShorePress`
/// supplies its exact built Pier 7 ring and `deck_y`.
const PIER7_FALLBACK_RING_SURVEYED: &[[f64; 2]] = &[
    [2003.50, -2287.50], [2011.00, -2293.50], [2011.50, -2296.00], [2010.50, -2298.50],
    [2086.50, -2354.00], [2094.50, -2354.00], [2103.50, -2360.50], [2106.00, -2368.00],
    [2196.00, -2433.50], [2197.00, -2431.50], [2202.00, -2432.00], [2205.00, -2428.00],
    [2210.50, -2432.00], [2209.50, -2441.00], [2202.50, -2450.50], [2195.00, -2454.00],
    [2189.00, -2450.00], [2192.00, -2446.00], [2190.00, -2441.00], [2191.50, -2439.50],
    [2101.50, -2374.00], [2094.00, -2374.00], [2085.00, -2367.50], [2082.50, -2360.00],
    [2006.00, -2304.50], [2003.00, -2306.50], [1998.00, -2303.50], [1995.00, -2307.00],
    [1991.00, -2304.00],
];

/// Surveyed waterfront benches `(u_surv, v_surv, facing_bay)`:
/// placed along Herb Caen Way furnishing band & bayside overlooks, strictly on dry land
/// (`>= 2.0 m` inland of open SF Bay shoreline) and clear of all building footprints
/// (`Pier 1/3/5`, `Ferry Building`, `Agriculture Bldg`), south-arcade cafés (`u=148..193, v<=5`),
/// Ribbon of Light (`v=12..14.6`), tree grates, teal lamps, rails, and keeping `>= 1.829 m`
/// unobstructed pedestrian throughway.
const PROMENADE_BENCHES: &[(f64, f64, bool)] = &[
    // Ferry Building north forecourt furnishing band (facing west toward Embarcadero / plaza)
    (16.0, 9.6, false), (28.0, 9.6, false), (42.0, 9.6, false), (56.0, 9.6, false), (68.0, 9.6, false),
    // Ferry Building south forecourt furnishing band (well west of v=3.8 café patios & east of v=12 Ribbon)
    (132.0, 9.6, false), (144.0, 9.6, false), (158.0, 9.6, false), (172.0, 9.6, false), (186.0, 9.6, false),
    // Ferry Building bayward waterfront promenade (outside bay arcade v=-50, facing east over SF Bay)
    (22.0, -56.5, true), (48.0, -56.5, true), (138.0, -56.5, true), (178.0, -56.5, true),
    // Pier 1 / Pier 3 / Pier 5 bayside Herb Caen Way promenade (strictly west of v=10.5 bulkhead walls)
    (-52.0, 13.8, false), (-112.0, 14.2, false), (-186.0, 14.2, false),
    (-248.0, 14.0, false), (-314.0, 12.2, false), (-378.0, 2.5, false),
    // South Herb Caen Way promenade toward Pier 14 & Rincon Park (strictly on dry seawall land)
    (234.0, 4.2, true), (254.0, 3.6, true), (282.0, 3.8, true),
    (306.0, 3.6, true), (332.0, -4.8, true), (356.0, -7.8, true),
    (406.0, -4.5, true), (444.0, -9.2, true),
];

/// Surveyed SF slatted cylindrical metal trash & recycling bin pairs `(u_surv, v_surv)`.
/// Bins on F-Market platforms (`(61.5, 36.2)`, `(140.5, 47.6)`) are placed directly onto
/// the raised charcoal-granite platform deck inside `build_fmarket_platforms` so they never sink.
const TRASH_BIN_PAIRS: &[(f64, f64)] = &[
    (12.5, 10.0), (48.0, 10.0), (74.0, 15.8), (126.5, 15.8),
    (150.0, 10.0), (190.5, 10.0),
    (-46.0, 14.0), (-124.0, 14.4), (-204.0, 14.4), (-296.0, 12.4), (-345.0, 3.8),
    (228.0, 5.0), (266.0, 3.8), (318.0, 2.2), (360.0, -8.2), (422.0, -6.5),
    // Harry Bridges Plaza perimeter (clear of Market St F-Market track curve)
    (34.0, 87.5), (84.0, 90.5), (140.0, 90.5), (168.0, 85.0),
];

/// Surveyed brushed-steel `"CITY'S EDGE"` cylindrical wayfinding pylons `(u_surv, v_surv)`.
const CITYS_EDGE_PYLONS: &[(f64, f64)] = &[
    (-341.0, 2.2),   // Pier 7 entry
    (-148.0, 14.4),  // Pier 1½ / Pier 3 promenade
    (71.5, 16.0),    // Ferry Building north plaza
    (129.0, 16.0),   // Ferry Building south plaza
    (225.2, 5.5),    // Ferry Plaza south gate
    (302.0, 3.6),    // Agriculture Bldg / Herb Caen Way
    (368.0, -8.8),   // Pier 14 entry
    (436.0, -8.2),   // Rincon Park north (dry seawall promenade)
];

/// Surveyed cantilevered concrete waterfront map/brochure kiosks `(u_surv, v_surv, yaw_offset)`.
const MAP_KIOSKS: &[(f64, f64, f64)] = &[
    (75.5, 10.6, 0.0),      // Ferry Building north forecourt
    (124.5, 10.6, 0.0),     // Ferry Building south forecourt
    (245.0, 3.8, 0.0),      // Ferry Plaza south promenade
    (-138.0, 14.6, 0.0),    // Pier 3 promenade entrance (west of bulkhead)
    (102.0, 96.0, PI),      // Harry Bridges Plaza east edge
];

/// Surveyed historic bronze interpretive plaques on tilted granite pedestals `(u_surv, v_surv, facing_west)`.
/// Matches OSM `historic=memorial` / `information=board` plaques along Herb Caen Way:
/// `Herb Caen Way`, `The Ferry Terminal, A Landmark Transformed`, `Splendid Survivor`,
/// `Getting Around`, `Pier 14`, `The Big Strike`, `Embarcadero Freeway`, `Klebingat Recalls`.
const HISTORIC_PLAQUES: &[(f64, f64, bool)] = &[
    (-363.5, -0.5, true),   // Pier 7 / Broadway waterfront marker
    (-222.0, 14.2, true),   // Klebingat Recalls the Waterfront (Pier 3 promenade)
    (-88.0, 14.2, true),    // Pier 1 / Agriculture Building history
    (64.0, 15.8, false),    // The Ferry Terminal, A Landmark Transformed
    (138.5, 10.2, false),   // Splendid Survivor (south forecourt)
    (216.0, 6.4, true),     // Herb Caen Way dedication plaque
    (348.0, -6.5, true),    // The Big Strike / Pier 14 history
    (82.0, 91.5, false),    // Location of former Embarcadero Freeway (Harry Bridges Plaza)
];

/// Surveyed heavy cast-iron maritime mooring bollards along the dry seawall & open pier gaps `(u_surv, v_surv)`.
const MARITIME_BOLLARDS: &[(f64, f64)] = &[
    // North seawall / Pier 7 / Pier 5 / Pier 1 open waterfront gaps
    (-370.0, -2.5), (-342.0, -2.5),
    (-261.0, -1.5),
    (-68.0, -1.0), (-40.0, -1.0),
    // South Herb Caen Way dry seawall apron (`>= 2.0 m` inland of open SF Bay shoreline)
    (220.0, -1.5), (242.0, -2.5), (258.0, -3.5),
    (322.0, -9.2), (336.0, -10.6), (352.0, -12.4), (370.0, -14.0),
    (394.0, -5.2), (416.0, -8.2), (438.0, -10.8), (460.0, -13.6),
];

/// Surveyed Embarcadero fluted slate-teal banner-arm lamp stations `(u_surv, v_surv, banner_palette_idx)`.
/// Positioned strictly on verified open median curb islands (`>= 1.05 m` road margin, `>= 2.5 m`
/// rail clearance, staggered midway between palm planters) and wide dry south bayside promenade.
const MEDIAN_BANNER_LAMPS: &[(f64, f64, usize)] = &[
    (-539.0, 26.5, 0), (-515.0, 27.0, 1), (-445.0, 40.0, 2),
    (-374.0, 40.5, 0), (-318.0, 33.0, 1), (-272.0, 34.0, 2),
    (-182.0, 45.0, 0),
    // South Herb Caen Way dry bayside promenade (`>= 3 m` inland of bay, clear of road & rails)
    (248.0, -3.5, 1), (342.0, -8.5, 2), (410.0, -5.5, 0),
];

/// Surveyed Ferry Building bayside promenade stations (`u_surv`) receiving weathered blue/white
/// `"TSUNAMI HAZARD ZONE"` aluminum signs on grounded slate-teal posts.
const TSUNAMI_SIGN_LAMP_U: &[f64] = &[15.2, 55.5, 110.2, 168.5, 189.0];

/// Flush circular cast-iron manhole covers `(u_surv, v_surv)` across level concrete bays of
/// Ferry Plaza, Herb Caen Way, Pier 7 threshold, and Harry Bridges Plaza.
const MANHOLE_COVERS: &[(f64, f64)] = &[
    (-355.0, -4.9),  // Level Pier 7 entry apron behind threshold strip (zero slope puck!)
    (-245.0, 14.2), (-135.0, 14.2), (-42.0, 13.8),
    (22.0, 8.8), (68.0, 8.8), (132.0, 8.8), (178.0, 8.8),
    (238.0, 4.0), (296.0, 3.8), (356.0, -7.2),
    (48.0, 94.0), (154.0, 94.0),
];

/// Surveyed flagpoles along Harry Bridges Plaza & Ferry Plaza perimeter `(u_surv, v_surv)`.
const PLAZA_FLAGPOLES: &[(f64, f64)] = &[
    (28.0, 93.0), (44.0, 95.0), (60.0, 96.5),
    (140.0, 96.5), (156.0, 95.0), (172.0, 93.0),
    (80.0, 16.2), (120.5, 16.2),
];

// ---------------------------------------------------------------------------
// Palette (linear RGB from photo-matched SF Embarcadero materials)
// ---------------------------------------------------------------------------

struct Palette {
    granite_pink: Rgb,
    granite_charcoal: Rgb,
    granite_plaza: Rgb,
    precast_warm: Rgb,
    precast_cap: Rgb,
    precast_dark: Rgb,
    pier_timber: Rgb,
    pier_timber_alt: Rgb,
    bench_redwood: Rgb,
    iron_black: Rgb,
    iron_dark: Rgb,
    pier7_green: Rgb,
    teal_lamp: Rgb,
    stainless: Rgb,
    stainless_dark: Rgb,
    bronze_patina: Rgb,
    canopy_silver: Rgb,
    canopy_rib: Rgb,
    ferry_green: Rgb,
    ferry_gold: Rgb,
    tactile_yellow: Rgb,
    mulch_dark: Rgb,
    glass_smoke: Rgb,
    globe_frost: Rgb,
    tsunami_blue: Rgb,
    sign_white: Rgb,
    banners: [Rgb; 3],
}

impl Palette {
    fn sf_embarcadero() -> Self {
        Self {
            granite_pink: srgb_hex(0x9a8f87),
            granite_charcoal: srgb_hex(0x4b4e52),
            granite_plaza: srgb_hex(0x7c7872),
            precast_warm: srgb_hex(0x9d9990),
            precast_cap: srgb_hex(0xb0aba1),
            precast_dark: srgb_hex(0x525558),
            pier_timber: srgb_hex(0x6e5946),
            pier_timber_alt: srgb_hex(0x5e4c3c),
            bench_redwood: srgb_hex(0x6b4530),
            iron_black: srgb_hex(0x23272a),
            iron_dark: srgb_hex(0x32383c),
            pier7_green: srgb_hex(0x233d30),
            teal_lamp: srgb_hex(0x1f525c),
            stainless: srgb_hex(0x9aa2a8),
            stainless_dark: srgb_hex(0x5b6369),
            bronze_patina: srgb_hex(0x574b38),
            canopy_silver: srgb_hex(0xa4acb2),
            canopy_rib: srgb_hex(0x7e878e),
            ferry_green: srgb_hex(0x1c5942),
            ferry_gold: srgb_hex(0xc49c45),
            tactile_yellow: srgb_hex(0xc9a32a),
            mulch_dark: srgb_hex(0x2d241d),
            glass_smoke: [0.022, 0.026, 0.028],
            globe_frost: srgb_hex(0xe4decb),
            tsunami_blue: srgb_hex(0x184e82),
            sign_white: srgb_hex(0xd6d8d6),
            banners: [
                srgb_hex(0xb85b28), // SF waterfront museum terracotta-orange
                srgb_hex(0x225a6a), // maritime deep coastal teal
                srgb_hex(0x9e782d), // warm California ochre
            ],
        }
    }
}

// ---------------------------------------------------------------------------
// Mesh collector (every mesh maps to a verified 4K CC0 PBR class)
// ---------------------------------------------------------------------------

struct Meshes {
    granite: MeshArrays,
    precast: MeshArrays,
    pier_wood: MeshArrays,
    bench_wood: MeshArrays,
    iron: MeshArrays,
    canopy: MeshArrays,
    stainless: MeshArrays,
    tactile: MeshArrays,
    planting: MeshArrays,
    glass: MeshArrays,
    lights: Vec<LandmarkLight>,
    walk_faces: Vec<[[f32; 3]; 3]>,
}

impl Meshes {
    fn new() -> Self {
        Self {
            granite: MeshArrays::new("embarcadero:granite:granite"),
            precast: MeshArrays::new("embarcadero:precast:precast"),
            pier_wood: MeshArrays::new("embarcadero:pier7-deck:wood"),
            bench_wood: MeshArrays::new("embarcadero:benches:wood"),
            iron: MeshArrays::new("embarcadero:iron:steel"),
            canopy: MeshArrays::new("embarcadero:canopy:steel"),
            stainless: MeshArrays::new("embarcadero:stainless:metal"),
            tactile: MeshArrays::new("embarcadero:tactile:precast"),
            planting: MeshArrays::new("embarcadero:planting:planting"),
            glass: MeshArrays::new("embarcadero:glass:glass"),
            lights: Vec::new(),
            walk_faces: Vec::new(),
        }
    }

    fn push_walk_quad(&mut self, a: V3, b: V3, c: V3, d: V3) {
        let f = |p: V3| [p[0] as f32, p[1] as f32, p[2] as f32];
        // Ensure upward winding (+Y normal)
        let cr = (b[0] - a[0]) * (d[2] - a[2]) - (b[2] - a[2]) * (d[0] - a[0]);
        if cr < 0.0 {
            self.walk_faces.push([f(a), f(b), f(c)]);
            self.walk_faces.push([f(a), f(c), f(d)]);
        } else {
            self.walk_faces.push([f(a), f(d), f(c)]);
            self.walk_faces.push([f(a), f(c), f(b)]);
        }
    }

    fn finish(self) -> EmbarcaderoDetail {
        let mut structures = Vec::with_capacity(10);
        let mut triangles = 0usize;
        let mut push = |m: MeshArrays, cast: bool, material: Material| {
            let frozen = m.freeze();
            if !frozen.is_empty() {
                triangles += frozen.triangles();
                structures.push(Structure {
                    cast,
                    footway: false,
                    kit: None,
                    name: frozen.name.clone(),
                    material,
                    mesh: frozen,
                });
            }
        };

        push(self.granite, true, plain_material(0.86, 0.0, "facade-masonry"));
        push(self.precast, true, plain_material(0.88, 0.0, "facade-masonry"));
        push(
            self.pier_wood,
            false,
            Material {
                surface: Some("lm-timber-plank".into()),
                ..plain_material(0.84, 0.0, "facade-wood")
            },
        );
        push(
            self.bench_wood,
            true,
            Material {
                surface: Some("lm-redwood-bench".into()),
                ..plain_material(0.82, 0.0, "facade-wood")
            },
        );
        push(
            self.iron,
            true,
            Material {
                surface: Some("lm-forged-iron".into()),
                ..plain_material(0.56, 0.48, "facade-metal")
            },
        );
        push(self.canopy, true, plain_material(0.46, 0.52, "facade-metal"));
        push(self.stainless, true, plain_material(0.36, 0.74, "facade-metal"));
        push(self.tactile, false, plain_material(0.82, 0.0, "sidewalk"));
        push(self.planting, false, plain_material(0.95, 0.0, "sidewalk"));
        push(self.glass, false, plain_material(0.08, 0.0, "facade-glass"));

        EmbarcaderoDetail {
            structures,
            lights: self.lights,
            walk_faces: self.walk_faces,
            barrier_faces: Vec::new(),
            triangles,
        }
    }
}

// ---------------------------------------------------------------------------
// Low-level oriented geometry helpers (always skirted against floating!)
// ---------------------------------------------------------------------------

/// Minimum ground sample across a footprint (`hx` along `dir`, `hz` across) to anchor skirts solidly.
fn footprint_ground_min_max(
    c: [f64; 2],
    dir: [f64; 2],
    hx: f64,
    hz: f64,
    ground_at: &dyn Fn(f64, f64) -> f64,
) -> (f64, f64, f64) {
    let across = [-dir[1], dir[0]];
    let y_mid = ground_at(c[0], c[1]);
    let mut y_min = y_mid;
    let mut y_max = y_mid;
    for sx in [-1.0, 1.0] {
        for sz in [-1.0, 1.0] {
            let p = [
                c[0] + dir[0] * sx * hx + across[0] * sz * hz,
                c[1] + dir[1] * sx * hx + across[1] * sz * hz,
            ];
            let y = ground_at(p[0], p[1]);
            y_min = y_min.min(y);
            y_max = y_max.max(y);
        }
    }
    (y_mid, y_min, y_max)
}

/// Outward-facing vertical cylinder or tapered frustum (`seg` sides) with optional caps.
#[allow(clippy::too_many_arguments)]
fn add_frustum(
    m: &mut MeshArrays,
    cx: f64,
    cz: f64,
    y0: f64,
    y1: f64,
    r0: f64,
    r1: f64,
    seg: usize,
    col: Rgb,
    cap_top: bool,
) {
    if y1 <= y0 || seg < 3 {
        return;
    }
    for i in 0..seg {
        let a0 = i as f64 / seg as f64 * TAU;
        let a1 = (i + 1) as f64 / seg as f64 * TAU;
        let (c0, s0) = (a0.cos(), a0.sin());
        let (c1, s1) = (a1.cos(), a1.sin());
        let b0 = [cx + r0 * c0, y0, cz + r0 * s0];
        let b1 = [cx + r0 * c1, y0, cz + r0 * s1];
        let t1 = [cx + r1 * c1, y1, cz + r1 * s1];
        let t0 = [cx + r1 * c0, y1, cz + r1 * s0];
        // Outward normal check
        let mid_n = [0.5 * (c0 + c1), 0.0, 0.5 * (s0 + s1)];
        let e1 = [b1[0] - b0[0], b1[1] - b0[1], b1[2] - b0[2]];
        let e2 = [t0[0] - b0[0], t0[1] - b0[1], t0[2] - b0[2]];
        let cr = [
            e1[1] * e2[2] - e1[2] * e2[1],
            e1[2] * e2[0] - e1[0] * e2[2],
            e1[0] * e2[1] - e1[1] * e2[0],
        ];
        if cr[0] * mid_n[0] + cr[2] * mid_n[2] >= 0.0 {
            m.quad(b0, b1, t1, t0, col);
        } else {
            m.quad(b1, b0, t0, t1, col);
        }
        if cap_top && r1 > 1e-4 {
            let ctr = [cx, y1, cz];
            let tc = (t0[0] - ctr[0]) * (t1[2] - ctr[2]) - (t0[2] - ctr[2]) * (t1[0] - ctr[0]);
            if tc < 0.0 {
                m.tri(ctr, t0, t1, col);
            } else {
                m.tri(ctr, t1, t0, col);
            }
        }
    }
}

/// Low-poly faceted sphere / globe (`rings` latitude bands x `seg` longitude segments).
fn add_globe(m: &mut MeshArrays, cx: f64, cy: f64, cz: f64, r: f64, seg: usize, rings: usize, col: Rgb) {
    for lat in 0..rings {
        let p0 = -FRAC_PI_2 + PI * lat as f64 / rings as f64;
        let p1 = -FRAC_PI_2 + PI * (lat + 1) as f64 / rings as f64;
        let (y0, r0) = (cy + r * p0.sin(), r * p0.cos());
        let (y1, r1) = (cy + r * p1.sin(), r * p1.cos());
        for i in 0..seg {
            let a0 = i as f64 / seg as f64 * TAU;
            let a1 = (i + 1) as f64 / seg as f64 * TAU;
            let q0 = [cx + r0 * a0.cos(), y0, cz + r0 * a0.sin()];
            let q1 = [cx + r0 * a1.cos(), y0, cz + r0 * a1.sin()];
            let q2 = [cx + r1 * a1.cos(), y1, cz + r1 * a1.sin()];
            let q3 = [cx + r1 * a0.cos(), y1, cz + r1 * a0.sin()];
            if lat == 0 {
                m.tri([cx, cy - r, cz], q2, q3, col);
            } else if lat + 1 == rings {
                m.tri([cx, cy + r, cz], q0, q1, col);
            } else {
                m.quad(q0, q1, q2, q3, col);
            }
        }
    }
}

/// Oriented upward-facing quad (`+Y` normal guaranteed).
fn add_up_quad(m: &mut MeshArrays, a: V3, b: V3, c: V3, d: V3, col: Rgb) {
    let cr = (b[0] - a[0]) * (d[2] - a[2]) - (b[2] - a[2]) * (d[0] - a[0]);
    if cr < 0.0 {
        m.quad_n(a, b, c, d, col, [0.0, 1.0, 0.0]);
    } else {
        m.quad_n(a, d, c, b, col, [0.0, 1.0, 0.0]);
    }
}

/// Oriented quad facing `want` normal direction.
fn add_facing_quad(m: &mut MeshArrays, a: V3, b: V3, c: V3, d: V3, want: V3, col: Rgb) {
    let e1 = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
    let e2 = [d[0] - a[0], d[1] - a[1], d[2] - a[2]];
    let n = [
        e1[1] * e2[2] - e1[2] * e2[1],
        e1[2] * e2[0] - e1[0] * e2[2],
        e1[0] * e2[1] - e1[1] * e2[0],
    ];
    if n[0] * want[0] + n[1] * want[1] + n[2] * want[2] >= 0.0 {
        m.quad(a, b, c, d, col);
    } else {
        m.quad(d, c, b, a, col);
    }
}

/// Deterministic subtle per-item weathering brightness jitter in `[0.92, 1.06]`.
fn weather_tint(col: Rgb, seed: usize) -> Rgb {
    let h = ((seed as f64 * 12.9898 + 78.233).sin() * 43758.5453).fract().abs();
    let k = 0.92 + 0.14 * h;
    [col[0] * k, col[1] * k, col[2] * k]
}

// ---------------------------------------------------------------------------
// 1. Raised Cast-Concrete Median Palm Planters + Harry Bridges Granite Rings
// ---------------------------------------------------------------------------

fn build_palm_planters(
    f: &Frame,
    std: &EmbarcaderoStandards,
    pal: &Palette,
    m: &mut Meshes,
    ground_at: &dyn Fn(f64, f64) -> f64,
    building_at: &dyn Fn(f64, f64) -> bool,
) {
    let yaw = f.yaw_u();
    // Strictly below SF `minor-sidewalk-encroachment-heights-sf.planterSolidBelow` (0.61 m).
    let wall_h = (std.planter_solid_max_m - 0.07).clamp(0.46, 0.56);
    let skirt = 0.22;

    for (idx, &(rx, rz, compact)) in MEDIAN_PALMS_SURVEYED.iter().enumerate() {
        let p = f.plan([rx, rz]);
        if building_at(p[0], p[1]) {
            continue;
        }
        let hx = if compact { 0.86 } else { 1.04 };
        let hz = if compact { 0.48 } else { 0.66 };
        let wall_t = if compact { 0.13 } else { 0.16 };
        let rim = if compact { 0.04 } else { 0.08 };
        let (y_mid, y_min, y_max) = footprint_ground_min_max(p, f.u, hx + rim, hz + rim, ground_at);
        let y_bot = y_min - skirt;
        let y_top = y_max + wall_h;
        let cap_col = weather_tint(pal.precast_cap, idx);
        let body_col = weather_tint(pal.precast_warm, idx + 17);

        // Flush granite-sett perimeter reveal band (`<= level_change_max_m` above high corner)
        m.granite.box_(
            p[0],
            p[1],
            y_bot,
            y_mid + std.level_change_max_m * 0.9,
            hx + rim,
            hz + rim,
            yaw,
            weather_tint(pal.granite_charcoal, idx),
            NO_BOTTOM,
        );

        // Four cast-concrete planter walls (hollow center for bark/mulch bed around palm trunk)
        let along_off = hx - wall_t * 0.5;
        let across_off = hz - wall_t * 0.5;
        for s in [-1.0, 1.0] {
            let cx = p[0] + f.u[0] * s * along_off;
            let cz = p[1] + f.u[1] * s * along_off;
            m.precast.box_(cx, cz, y_bot, y_top - 0.06, wall_t * 0.5, hz, yaw, body_col, NO_BOTTOM);
            // Overhanging chamfered cap coping
            m.precast.box_(cx, cz, y_top - 0.06, y_top, wall_t * 0.5 + 0.03, hz + 0.03, yaw, cap_col, ALL);

            let sx = p[0] + f.v[0] * s * across_off;
            let sz = p[1] + f.v[1] * s * across_off;
            m.precast.box_(
                sx,
                sz,
                y_bot,
                y_top - 0.06,
                hx - wall_t,
                wall_t * 0.5,
                yaw,
                body_col,
                NO_BOTTOM,
            );
            m.precast.box_(
                sx,
                sz,
                y_top - 0.06,
                y_top,
                hx - wall_t + 0.03,
                wall_t * 0.5 + 0.03,
                yaw,
                cap_col,
                ALL,
            );
        }

        // Recessed dark bark/soil mulch fill (0.11 m below coping rim)
        m.planting.box_(
            p[0],
            p[1],
            y_bot,
            y_top - 0.11,
            hx - wall_t + 0.02,
            hz - wall_t + 0.02,
            yaw,
            pal.mulch_dark,
            NO_BOTTOM,
        );
    }

    // Harry Bridges Plaza crescent palms: circular-octagonal seating-height granite curbs (`0.44 m`).
    let ring_h = 0.44;
    let r_out = 1.32;
    let r_in = 1.06;
    for (idx, &raw) in HARRY_BRIDGES_PALMS_SURVEYED.iter().enumerate() {
        let p = f.plan(raw);
        if building_at(p[0], p[1]) {
            continue;
        }
        let (_, y_min, y_max) = footprint_ground_min_max(p, f.u, r_out, r_out, ground_at);
        let y_bot = y_min - 0.18;
        let y_top = y_max + ring_h;
        let g_col = weather_tint(pal.granite_plaza, idx + 41);
        let seg = 8usize;
        for i in 0..seg {
            let a0 = i as f64 / seg as f64 * TAU + FRAC_PI_2 * 0.25;
            let a1 = (i + 1) as f64 / seg as f64 * TAU + FRAC_PI_2 * 0.25;
            let p0 = [p[0] + r_out * a0.cos(), p[1] + r_out * a0.sin()];
            let p1 = [p[0] + r_out * a1.cos(), p[1] + r_out * a1.sin()];
            let q0 = [p[0] + r_in * a0.cos(), p[1] + r_in * a0.sin()];
            let q1 = [p[0] + r_in * a1.cos(), p[1] + r_in * a1.sin()];
            let mid = [0.5 * (p0[0] + p1[0]) - p[0], 0.0, 0.5 * (p0[1] + p1[1]) - p[1]];
            // Outer stone face
            add_facing_quad(
                &mut m.granite,
                [p0[0], y_bot, p0[1]],
                [p1[0], y_bot, p1[1]],
                [p1[0], y_top, p1[1]],
                [p0[0], y_top, p0[1]],
                mid,
                g_col,
            );
            // Inner stone rim face
            add_facing_quad(
                &mut m.granite,
                [q0[0], y_top - 0.14, q0[1]],
                [q1[0], y_top - 0.14, q1[1]],
                [q1[0], y_top, q1[1]],
                [q0[0], y_top, q0[1]],
                [-mid[0], 0.0, -mid[2]],
                g_col,
            );
            // Wide top seating coping
            add_up_quad(
                &mut m.granite,
                [p0[0], y_top, p0[1]],
                [p1[0], y_top, p1[1]],
                [q1[0], y_top, q1[1]],
                [q0[0], y_top, q0[1]],
                weather_tint(pal.granite_pink, idx + i),
            );
        }
        // Dark coastal mulch bed inside ring
        add_frustum(&mut m.planting, p[0], p[1], y_bot, y_top - 0.10, r_in + 0.02, r_in + 0.02, 8, pal.mulch_dark, true);
    }
}

// ---------------------------------------------------------------------------
// 2. F-Market Streetcar Boarding Platforms & Crossings
// ---------------------------------------------------------------------------

fn build_fmarket_platforms(
    f: &Frame,
    std: &EmbarcaderoStandards,
    pal: &Palette,
    m: &mut Meshes,
    ground_at: &dyn Fn(f64, f64) -> f64,
    building_at: &dyn Fn(f64, f64) -> bool,
) {
    let yaw = f.yaw_u();
    let tac_w = std.tactile_depth_m; // 0.914 m ADA detectable warning strip
    let rail_h = std.railing_typical_h_m; // 0.914 m perimeter guardrail

    for (idx, &(u0, u1, v0, v1, track_high_v, is_ferry)) in FMARKET_PLATFORMS.iter().enumerate() {
        let u_mid = 0.5 * (u0 + u1);
        let v_mid = 0.5 * (v0 + v1);
        let len = (u1 - u0) * f.gs;
        let wid = (v1 - v0) * f.gs;
        let ctr = f.uv_world(u_mid, v_mid);
        if building_at(ctr[0], ctr[1]) || len < 6.0 || wid < 1.8 {
            continue;
        }
        // Sample drawn street platform surface across 5 stations to ground flush without floating.
        let mut y_sum = 0.0;
        let mut y_min = f64::INFINITY;
        let mut y_max = f64::NEG_INFINITY;
        for k in 0..=4 {
            let uk = u0 + (u1 - u0) * k as f64 / 4.0;
            let pk = f.uv_world(uk, v_mid);
            let yk = ground_at(pk[0], pk[1]);
            y_sum += yk;
            y_min = y_min.min(yk);
            y_max = y_max.max(yk);
        }
        // Raise boarding island cleanly to standard SF curb height (`curb-height-sf-standard`, 152 mm).
        // When opt-in `--transit-stops` is also active, clear its top by `+14 mm` and wrap its 1:4
        // battered kerb foot (`curb_height_m * 0.25 = 38 mm`) with `+18 mm` radial clearance so zero
        // coplanar faces or battered curb edges can poke through or Z-fight.
        let ts_on = crate::features::transit_stops();
        let slab_lift = if ts_on { std.curb_height_m + 0.014 } else { std.curb_height_m };
        let skirt_pad = if ts_on { std.curb_height_m * 0.25 + 0.018 } else { 0.0 };
        let y_plat = (y_sum / 5.0).max(y_max) + slab_lift;
        let y_bot = y_min - std.curb_height_m - 0.14;

        // 2a. Charcoal granite platform slab paving + deep skirted granite curb edge
        m.granite.box_(
            ctr[0],
            ctr[1],
            y_bot,
            y_plat,
            len * 0.5 + skirt_pad,
            wid * 0.5 + skirt_pad,
            yaw,
            pal.granite_charcoal,
            NO_BOTTOM,
        );
        // Walkable top deck faces for NPCs & player collision
        let c00 = f.uv_world(u0, v0);
        let c10 = f.uv_world(u1, v0);
        let c11 = f.uv_world(u1, v1);
        let c01 = f.uv_world(u0, v1);
        m.push_walk_quad([c00[0], y_plat, c00[1]], [c10[0], y_plat, c10[1]], [c11[0], y_plat, c11[1]], [c01[0], y_plat, c01[1]]);

        // 2b. Safety-yellow ADA truncated-dome detectable warning strip along track-side edge
        let v_track_edge = if track_high_v { v1 } else { v0 };
        let v_in_sign = if track_high_v { -1.0 } else { 1.0 };
        let v_tac_ctr = v_track_edge + v_in_sign * (0.14 + tac_w * 0.5 / f.gs);
        let tac_p = f.uv_world(u_mid, v_tac_ctr);
        let tac_top = y_plat + std.level_change_max_m * 0.85;
        m.tactile.box_(
            tac_p[0],
            tac_p[1],
            y_plat - 0.01,
            tac_top,
            len * 0.48,
            tac_w * 0.5,
            yaw,
            pal.tactile_yellow,
            NO_BOTTOM,
        );
        // Subtle 3D raised truncated-dome tactile rib rows (strictly at `tactile_dome_h_m`)
        let rib_count = ((len * 0.94) / 0.65).floor() as usize;
        for r in 0..rib_count {
            let ur = u0 + 0.6 + ((u1 - u0) - 1.2) * (r as f64 + 0.5) / rib_count.max(1) as f64;
            let rp = f.uv_world(ur, v_tac_ctr);
            m.tactile.box_(
                rp[0],
                rp[1],
                tac_top - 0.001,
                tac_top + std.tactile_dome_h_m,
                0.04,
                tac_w * 0.44,
                yaw,
                weather_tint(pal.tactile_yellow, r + idx * 13),
                NO_BOTTOM,
            );
        }

        // 2c. Curved corrugated steel F-Market transit shelter canopy (matching real Ferry Terminal photo)
        let v_back_edge = if track_high_v { v0 } else { v1 };
        let back_sign = -v_in_sign; // points toward non-track back edge
        let sh_len = (len * 0.48).clamp(8.5, 11.2);
        let sh_depth = (wid - tac_w - 0.45).clamp(1.35, 1.95);
        let sh_v_ctr = v_back_edge - back_sign * (0.28 + sh_depth * 0.5 / f.gs);
        let sh_p = f.uv_world(u_mid, sh_v_ctr);
        let eave_y = y_plat + 2.68;
        let arch_rise = 0.42;

        // 4 pairs of cylindrical columns seated in brushed stainless-steel kick collars
        let col_us = [-0.46 * sh_len, -0.15 * sh_len, 0.15 * sh_len, 0.46 * sh_len];
        for &cu in &col_us {
            let col_p = [
                sh_p[0] + f.u[0] * cu + f.v[0] * back_sign * (sh_depth * 0.36),
                sh_p[1] + f.u[1] * cu + f.v[1] * back_sign * (sh_depth * 0.36),
            ];
            // Brushed stainless kick-collar sleeve (first 0.52 m, exact detail from ref photo 01_1007_Streetcar)
            add_frustum(&mut m.stainless, col_p[0], col_p[1], y_plat - 0.04, y_plat + 0.52, 0.095, 0.095, 8, pal.stainless, true);
            // Dark structural steel cylindrical column up to curved roof beam
            add_frustum(&mut m.iron, col_p[0], col_p[1], y_plat + 0.50, eave_y + 0.06, 0.072, 0.072, 8, pal.iron_dark, false);
            // Cantilevered arched steel roof rib supporting curved corrugated canopy
            let rear_pt = [
                sh_p[0] + f.u[0] * cu + f.v[0] * back_sign * (sh_depth * 0.54),
                eave_y,
                sh_p[1] + f.u[1] * cu + f.v[1] * back_sign * (sh_depth * 0.54),
            ];
            let crest_pt = [
                sh_p[0] + f.u[0] * cu,
                eave_y + arch_rise,
                sh_p[1] + f.u[1] * cu,
            ];
            let front_pt = [
                sh_p[0] + f.u[0] * cu - f.v[0] * back_sign * (sh_depth * 0.56),
                eave_y + 0.04,
                sh_p[1] + f.u[1] * cu - f.v[1] * back_sign * (sh_depth * 0.56),
            ];
            m.iron.beam(rear_pt, crest_pt, 0.08, 0.09, pal.iron_black);
            m.iron.beam(crest_pt, front_pt, 0.08, 0.09, pal.iron_black);
        }

        // Longitudinal steel fascia beams along front and rear eaves
        for s_edge in [-1.0, 1.0] {
            let off = s_edge * sh_depth * 0.54;
            let ep = [sh_p[0] + f.v[0] * off, sh_p[1] + f.v[1] * off];
            m.iron.box_(ep[0], ep[1], eave_y - 0.04, eave_y + 0.06, sh_len * 0.52, 0.055, yaw, pal.iron_black, ALL);
        }

        // Arched corrugated metal canopy deck (6-segment barrel arch)
        let arch_segs = 6usize;
        let half_w = sh_depth * 0.58;
        let half_l = sh_len * 0.53;
        for k in 0..arch_segs {
            let t0 = -1.0 + 2.0 * k as f64 / arch_segs as f64;
            let t1 = -1.0 + 2.0 * (k + 1) as f64 / arch_segs as f64;
            let yk0 = eave_y + arch_rise * (1.0 - t0 * t0);
            let yk1 = eave_y + arch_rise * (1.0 - t1 * t1);
            let p_at = |du: f64, tv: f64, y: f64| -> V3 {
                [
                    sh_p[0] + f.u[0] * du + f.v[0] * (tv * half_w),
                    y,
                    sh_p[1] + f.u[1] * du + f.v[1] * (tv * half_w),
                ]
            };
            let roof_col = if k % 2 == 0 { pal.canopy_silver } else { pal.canopy_rib };
            // Top corrugated skin
            add_up_quad(
                &mut m.canopy,
                p_at(-half_l, t0, yk0 + 0.05),
                p_at(half_l, t0, yk0 + 0.05),
                p_at(half_l, t1, yk1 + 0.05),
                p_at(-half_l, t1, yk1 + 0.05),
                roof_col,
            );
            // Underside soffit
            add_facing_quad(
                &mut m.canopy,
                p_at(-half_l, t0, yk0),
                p_at(half_l, t0, yk0),
                p_at(half_l, t1, yk1),
                p_at(-half_l, t1, yk1),
                [0.0, -1.0, 0.0],
                pal.iron_dark,
            );
        }

        // Recessed smoked glass rear windscreens between middle bays (leaving ends open for circulation)
        for bay in 0..3 {
            let bu0 = col_us[bay] + 0.10;
            let bu1 = col_us[bay + 1] - 0.10;
            let bv = back_sign * (sh_depth * 0.36);
            let g0 = [sh_p[0] + f.u[0] * bu0 + f.v[0] * bv, y_plat + 0.28, sh_p[1] + f.u[1] * bu0 + f.v[1] * bv];
            let g1 = [sh_p[0] + f.u[0] * bu1 + f.v[0] * bv, y_plat + 0.28, sh_p[1] + f.u[1] * bu1 + f.v[1] * bv];
            let g2 = [g1[0], y_plat + 2.22, g1[2]];
            let g3 = [g0[0], y_plat + 2.22, g0[2]];
            let gn = [f.v[0] * back_sign, 0.0, f.v[1] * back_sign];
            add_facing_quad(&mut m.glass, g0, g1, g2, g3, gn, pal.glass_smoke);
            add_facing_quad(&mut m.glass, g0, g1, g2, g3, [-gn[0], 0.0, -gn[2]], pal.glass_smoke);
            // Top & bottom glass retainer rails
            let gm = [0.5 * (g0[0] + g1[0]), 0.5 * (g0[2] + g1[2])];
            m.iron.box_(gm[0], gm[1], y_plat + 0.24, y_plat + 0.30, 0.5 * (bu1 - bu0), 0.03, yaw, pal.iron_black, ALL);
            m.iron.box_(gm[0], gm[1], y_plat + 2.20, y_plat + 2.26, 0.5 * (bu1 - bu0), 0.03, yaw, pal.iron_black, ALL);
        }

        // Circular hanging green-and-gold "FERRY TERMINAL" blade medallions under canopy eave
        if is_ferry {
            for &bu in &[-0.31 * sh_len, 0.31 * sh_len] {
                let bp = [
                    sh_p[0] + f.u[0] * bu - f.v[0] * back_sign * (sh_depth * 0.16),
                    sh_p[1] + f.u[1] * bu - f.v[1] * back_sign * (sh_depth * 0.16),
                ];
                // Twin suspension rods + circular green medallion with gold band
                m.iron.box_(bp[0], bp[1], eave_y - 0.22, eave_y + 0.02, 0.02, 0.02, yaw, pal.iron_black, ALL);
                m.canopy.box_(bp[0], bp[1], eave_y - 0.62, eave_y - 0.20, 0.035, 0.24, yaw, pal.ferry_green, ALL);
                m.canopy.box_(bp[0], bp[1], eave_y - 0.44, eave_y - 0.38, 0.042, 0.26, yaw, pal.ferry_gold, ALL);
            }
        }

        // Under-canopy integrated platform bench (slatted timber + dark steel supports)
        let bench_p = [
            sh_p[0] + f.v[0] * back_sign * (sh_depth * 0.08),
            sh_p[1] + f.v[1] * back_sign * (sh_depth * 0.08),
        ];
        m.bench_wood.box_(bench_p[0], bench_p[1], y_plat + 0.42, y_plat + 0.47, 1.35, 0.22, yaw, pal.bench_redwood, ALL);
        for su in [-1.1, 0.0, 1.1] {
            let lp = [bench_p[0] + f.u[0] * su, bench_p[1] + f.u[1] * su];
            m.iron.box_(lp[0], lp[1], y_plat - 0.04, y_plat + 0.43, 0.04, 0.18, yaw, pal.iron_black, NO_BOTTOM);
        }

        // Under-canopy warm architectural transit downlight (night lighting)
        m.lights.push(crate::lights::light(
            [sh_p[0], eave_y + 0.18, sh_p[1]],
            [sh_p[0], y_plat, sh_p[1]],
            crate::lights::unit_luminance(0xffeed6),
            850.0,
            16.0,
            1.15,
            0.45,
        ));

        // 2d. Dark wrought-iron perimeter guardrail along carriageway/bike-lane back edge
        let rail_v = v_back_edge - back_sign * 0.14 / f.gs;
        let rail_len = len - 2.6;
        if rail_len > 2.0 {
            let rp = f.uv_world(u_mid, rail_v);
            // Top & bottom horizontal bars
            m.iron.box_(rp[0], rp[1], y_plat + rail_h - 0.04, y_plat + rail_h, rail_len * 0.5, 0.032, yaw, pal.iron_black, ALL);
            m.iron.box_(rp[0], rp[1], y_plat + 0.14, y_plat + 0.18, rail_len * 0.5, 0.026, yaw, pal.iron_black, ALL);
            // Vertical pickets every ~0.55 m
            let posts = (rail_len / 0.55).round().max(4.0) as usize;
            for k in 0..=posts {
                let du = -rail_len * 0.5 + rail_len * k as f64 / posts as f64;
                let pp = [rp[0] + f.u[0] * du, rp[1] + f.u[1] * du];
                let w = if k % 4 == 0 { 0.036 } else { 0.016 };
                m.iron.box_(pp[0], pp[1], y_plat - 0.05, y_plat + rail_h - 0.02, w, w, yaw, pal.iron_black, NO_BOTTOM);
            }
        }

        // 2e. Tapered cast-concrete track-edge bollards + spherical concrete end bollards
        //     (verified detail from Wikimedia `01_1007_Streetcar_26515696443.jpg`; setback per
        //     `CaStandards` `sidewalk-edge-zone-sf.verticalElementOffsetFromCurb` = 0.457 m).
        let v_bol = v_track_edge + v_in_sign * (std.curb_vertical_offset_m / f.gs);
        for &end_u in &[u0 + 0.55, u1 - 0.55] {
            let bp = f.uv_world(end_u, v_bol);
            let by = y_plat;
            // Spherical granite/concrete crosswalk end bollard
            add_frustum(&mut m.precast, bp[0], bp[1], by - 0.10, by + 0.14, 0.24, 0.20, 8, pal.precast_warm, false);
            add_globe(&mut m.precast, bp[0], by + 0.34, bp[1], 0.25, 8, 5, pal.precast_cap);
        }
        // Tapered rectangular/octagonal precast bollards flanking shelter ends
        for &off_u in &[u0 + 3.0, u0 + 5.6, u1 - 5.6, u1 - 3.0] {
            let bp = f.uv_world(off_u, v_bol);
            let by = y_plat;
            add_frustum(&mut m.precast, bp[0], bp[1], by - 0.10, by + 0.88, 0.14, 0.10, 8, pal.precast_warm, true);
            add_frustum(&mut m.precast, bp[0], bp[1], by + 0.88, by + 0.94, 0.10, 0.06, 8, pal.precast_cap, true);
        }

        // 2f-plat. Paired slatted trash & recycling bins grounded directly ON the raised platform slab
        //          (never grounded to street height below `y_plat`).
        if is_ferry {
            let bin_u = if track_high_v { u0 + 1.8 } else { u1 - 1.8 };
            let bin_p = f.uv_world(bin_u, v_mid);
            add_trash_bin_pair(m, pal, f.u, bin_p, y_plat, y_plat - 0.08, idx + 40);
        }
    }

    // 2f. Crisp `<- LOOK ->` precast concrete track-crossing threshold pads across F-Market tracks
    //     (verified Wikimedia `10_San_Francisco_California_USA_Embarcadero_--_2012.jpg`)
    for &cross_u in &[45.5, 100.2, 155.5] {
        for &cross_v in &[38.8, 45.4] {
            let cp = f.uv_world(cross_u, cross_v);
            if building_at(cp[0], cp[1]) {
                continue;
            }
            let (y_mid, y_min, _) = footprint_ground_min_max(cp, f.u, 1.1, 0.45, ground_at);
            let y_pad = y_mid + std.level_change_max_m * 0.85;
            // Charcoal concrete pad band
            m.precast.box_(cp[0], cp[1], y_min - 0.08, y_pad, 1.15, 0.42, yaw, pal.precast_dark, NO_BOTTOM);
            // Weathered white-grey stenciled geometric bars + twin `<-` / `->` directional chevrons
            let y_mark = y_pad + 0.002;
            m.precast.box_(cp[0], cp[1], y_pad, y_mark, 0.36, 0.08, yaw, pal.sign_white, NO_BOTTOM);
            for dir_s in [-1.0, 1.0] {
                let tip = [cp[0] + f.u[0] * dir_s * 0.88, y_mark, cp[1] + f.u[1] * dir_s * 0.88];
                let w1 = [
                    cp[0] + f.u[0] * dir_s * 0.56 + f.v[0] * 0.22,
                    y_mark,
                    cp[1] + f.u[1] * dir_s * 0.56 + f.v[1] * 0.22,
                ];
                let w2 = [
                    cp[0] + f.u[0] * dir_s * 0.56 - f.v[0] * 0.22,
                    y_mark,
                    cp[1] + f.u[1] * dir_s * 0.56 - f.v[1] * 0.22,
                ];
                let cr = (w1[0] - tip[0]) * (w2[2] - tip[2]) - (w1[2] - tip[2]) * (w2[0] - tip[0]);
                if cr < 0.0 {
                    m.precast.tri(tip, w1, w2, pal.sign_white);
                } else {
                    m.precast.tri(tip, w2, w1, pal.sign_white);
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 3. Pier 7 Hero Waterfront Entry & Promenade (real 29-vert ring from ShorePress)
// ---------------------------------------------------------------------------

/// Compute a clean miter-clamped inward offset of a closed polygon `ring`, verifying every
/// inset vertex remains strictly inside `ring`.
fn inset_ring_strict(ring: &[[f64; 2]], inset_m: f64) -> Vec<[f64; 2]> {
    let n = ring.len();
    if n < 3 {
        return Vec::new();
    }
    let edge_inward = |a: [f64; 2], b: [f64; 2]| -> [f64; 2] {
        let l = (b[0] - a[0]).hypot(b[1] - a[1]).max(1e-9);
        let n1 = [-(b[1] - a[1]) / l, (b[0] - a[0]) / l];
        let mid = [0.5 * (a[0] + b[0]), 0.5 * (a[1] + b[1])];
        if crate::waterfront::point_in_ring(ring, mid[0] + n1[0] * 0.25, mid[1] + n1[1] * 0.25) {
            n1
        } else {
            [-n1[0], -n1[1]]
        }
    };
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let prev = ring[(i + n - 1) % n];
        let cur = ring[i];
        let next = ring[(i + 1) % n];
        let n0 = edge_inward(prev, cur);
        let n1 = edge_inward(cur, next);
        let sum = [n0[0] + n1[0], n0[1] + n1[1]];
        let sl = sum[0].hypot(sum[1]);
        let cand = if sl > 0.25 {
            let bis = [sum[0] / sl, sum[1] / sl];
            let dot = (bis[0] * n0[0] + bis[1] * n0[1]).max(0.45);
            let step = (inset_m / dot).min(inset_m * 1.85);
            [cur[0] + bis[0] * step, cur[1] + bis[1] * step]
        } else {
            [cur[0] + n0[0] * inset_m, cur[1] + n0[1] * inset_m]
        };
        if crate::waterfront::point_in_ring(ring, cand[0], cand[1]) {
            out.push(cand);
        } else {
            // Reflex corner: pull halfway toward edge bisector interior until inside
            let alt = [cur[0] + n0[0] * inset_m * 0.5 + n1[0] * inset_m * 0.5, cur[1] + n0[1] * inset_m * 0.5 + n1[1] * inset_m * 0.5];
            if crate::waterfront::point_in_ring(ring, alt[0], alt[1]) {
                out.push(alt);
            } else {
                out.push(cur);
            }
        }
    }
    out
}

/// Find the `[u_min, u_max]` span strictly inside Pier 7 `ring` at surveyed Ferry-local `v_surv`.
fn pier7_u_span_at_v(f: &Frame, ring: &[[f64; 2]], v_surv: f64) -> Option<(f64, f64)> {
    let mut hits: Vec<f64> = Vec::new();
    let n = ring.len();
    for i in 0..n {
        let (ua, va) = f.world_to_uv_surv(ring[i][0], ring[i][1]);
        let (ub, vb) = f.world_to_uv_surv(ring[(i + 1) % n][0], ring[(i + 1) % n][1]);
        if (va > v_surv) != (vb > v_surv) {
            let t = (v_surv - va) / (vb - va);
            hits.push(ua + t * (ub - ua));
        }
    }
    if hits.len() < 2 {
        return None;
    }
    hits.sort_by(|a, b| a.total_cmp(b));
    Some((hits[0], *hits.last().unwrap()))
}

fn build_pier7(
    f: &Frame,
    std: &EmbarcaderoStandards,
    pal: &Palette,
    m: &mut Meshes,
    ground_at: &dyn Fn(f64, f64) -> f64,
    pier7: Option<(&[[f64; 2]], f64)>,
) {
    let yaw = f.yaw_u();
    let fallback_ring: Vec<[f64; 2]> = PIER7_FALLBACK_RING_SURVEYED.iter().map(|&p| f.plan(p)).collect();
    let (ring, base_deck_y) = match pier7 {
        Some((r, y)) if r.len() >= 3 => (r, y),
        _ => {
            let entry_p = f.uv_world(-355.0, -3.5);
            (fallback_ring.as_slice(), ground_at(entry_p[0], entry_p[1]))
        }
    };
    // Sit Pier 7's weathered timber planking flush (26 mm plank thickness) on the real pier
    // concrete deck (`base_deck_y`) so there is zero threshold step, the 24 cm perimeter bull-rail
    // curb stays exposed, and pedestrians walking at `base_deck_y` stand cleanly on the planks.
    // (`ShorePress::suppresses_street_ground` keeps `eo-street`'s unpressed `ground_overlay`
    // triangles off the pier throat so no artificial lift is needed.)
    let deck_y = base_deck_y;
    let wood_top = deck_y + 0.026;
    // Standard SF pier guard height (`waterfront::PIER_GUARD_M`, 42 in = 1.067 m).
    let rail_h = crate::waterfront::PIER_GUARD_M;

    // 3a. Weathered warm-brown timber pier deck: exact inset of the real 29-vertex Pier 7 ring
    //     triangulated via `earcut` so zero vertices can ever overhang open SF Bay water!
    let deck_ring = inset_ring_strict(ring, 0.42);
    if deck_ring.len() >= 3 {
        let mut ear = earcut::Earcut::<f64>::new();
        let mut indices = Vec::<u32>::new();
        ear.earcut(deck_ring.iter().copied(), &[] as &[u32], &mut indices);
        for (ti, tri) in indices.chunks_exact(3).enumerate() {
            let p0 = deck_ring[tri[0] as usize];
            let p1 = deck_ring[tri[1] as usize];
            let p2 = deck_ring[tri[2] as usize];
            let a = [p0[0], wood_top, p0[1]];
            let b = [p1[0], wood_top, p1[1]];
            let c = [p2[0], wood_top, p2[1]];
            let col = weather_tint(if ti % 2 == 0 { pal.pier_timber } else { pal.pier_timber_alt }, ti);
            let cr = (b[0] - a[0]) * (c[2] - a[2]) - (b[2] - a[2]) * (c[0] - a[0]);
            let (ta, tb, tc) = if cr < 0.0 { (a, b, c) } else { (a, c, b) };
            m.pier_wood.tri(ta, tb, tc, col);
            m.walk_faces.push([
                [ta[0] as f32, ta[1] as f32, ta[2] as f32],
                [tb[0] as f32, tb[1] as f32, tb[2] as f32],
                [tc[0] as f32, tc[1] as f32, tc[2] as f32],
            ]);
        }
        // Solid perimeter timber fascia strip closing the 26 mm step cleanly down onto the concrete pier slab.
        for i in 0..deck_ring.len() {
            let a = deck_ring[i];
            let b = deck_ring[(i + 1) % deck_ring.len()];
            let dx = b[0] - a[0];
            let dz = b[1] - a[1];
            let l = dx.hypot(dz);
            if l < 0.1 {
                continue;
            }
            let out_n = [-dz / l, dx / l];
            let mid = [0.5 * (a[0] + b[0]), 0.5 * (a[1] + b[1])];
            let want = if crate::waterfront::point_in_ring(&deck_ring, mid[0] + out_n[0] * 0.15, mid[1] + out_n[1] * 0.15) {
                [-out_n[0], 0.0, -out_n[1]]
            } else {
                [out_n[0], 0.0, out_n[1]]
            };
            add_facing_quad(
                &mut m.pier_wood,
                [a[0], deck_y - 0.01, a[1]],
                [b[0], deck_y - 0.01, b[1]],
                [b[0], wood_top, b[1]],
                [a[0], wood_top, a[1]],
                want,
                pal.pier_timber_alt,
            );
        }
    }

    // 3b. Flush brushed-stainless concrete-to-timber threshold plate at Pier 7 landward throat
    if let Some((ua, ub)) = pier7_u_span_at_v(f, ring, -4.1) {
        let thr_u = 0.5 * (ua + ub);
        let thr_hw = ((ub - ua) * 0.5 * f.gs - 0.55).max(2.0);
        let thr_p = f.uv_world(thr_u, -4.1);
        m.stainless.box_(
            thr_p[0],
            thr_p[1],
            deck_y - 0.04,
            wood_top + std.level_change_max_m * 0.4,
            thr_hw,
            0.18,
            yaw,
            pal.stainless,
            NO_BOTTOM,
        );
    }

    // 3c. Two massive rough-hewn pink-grey granite bench blocks symmetrically framing Pier 7 entry
    //     (verified detail from Wikimedia `04_Pontoon_Pier_7_San_Francisco_July_2022.jpg`,
    //     placed at `v = -9.8 m` past the north-west notch edge `v = -8.62..-8.28 m` so both
    //     left & right blocks sit symmetrically >= 2.4 m inside Pier 7's real 29-vertex ring).
    if let Some((ua, ub)) = pier7_u_span_at_v(f, ring, -9.8) {
        for (i, bu) in [ua + 2.45, ub - 2.45].into_iter().enumerate() {
            let gp = f.uv_world(bu, -9.8);
            if !crate::waterfront::point_in_ring(ring, gp[0], gp[1])
                || crate::waterfront::ring_distance(ring, gp[0], gp[1]) < 0.95
            {
                continue;
            }
            m.granite.box_(
                gp[0],
                gp[1],
                deck_y - 0.14,
                wood_top + 0.46,
                1.22,
                0.54,
                yaw,
                weather_tint(pal.granite_pink, i + 90),
                NO_BOTTOM,
            );
            m.granite.box_(
                gp[0],
                gp[1],
                wood_top + 0.45,
                wood_top + 0.48,
                1.16,
                0.49,
                yaw,
                weather_tint(pal.granite_pink, i + 95),
                NO_BOTTOM,
            );
        }
    }

    // 3d. Ornate heritage-green Victorian X-lattice wrought-iron railings along EVERY over-water
    //     edge of the real 29-vertex Pier 7 ring (skipping only landward entry throat `v > -4.0`).
    let rail_ring = inset_ring_strict(ring, 0.24);
    let add_victorian_rail_run = |m: &mut Meshes, a: [f64; 2], b: [f64; 2]| {
        let dx = b[0] - a[0];
        let dz = b[1] - a[1];
        let len = dx.hypot(dz);
        if len < 0.45 {
            return;
        }
        let dir = [dx / len, dz / len];
        let r_yaw = dir[1].atan2(dir[0]);
        let mid = [0.5 * (a[0] + b[0]), 0.5 * (a[1] + b[1])];
        let y0 = wood_top;
        let y1 = wood_top + rail_h;
        // Molded top handrail + mid-upper bar + bottom rail
        m.iron.box_(mid[0], mid[1], y1 - 0.055, y1 + 0.015, len * 0.5, 0.048, r_yaw, pal.pier7_green, ALL);
        m.iron.box_(mid[0], mid[1], y1 - 0.18, y1 - 0.14, len * 0.5, 0.026, r_yaw, pal.pier7_green, ALL);
        m.iron.box_(mid[0], mid[1], y0 + 0.10, y0 + 0.14, len * 0.5, 0.028, r_yaw, pal.pier7_green, ALL);
        // Cast-iron newel posts + crossed X-lattice braces per ~2.2 m bay
        let bays = (len / 2.2).round().max(1.0) as usize;
        for k in 0..=bays {
            let s = len * k as f64 / bays as f64;
            let pp = [a[0] + dir[0] * s, a[1] + dir[1] * s];
            m.iron.box_(pp[0], pp[1], deck_y - 0.06, y1 + 0.04, 0.048, 0.048, r_yaw, pal.pier7_green, NO_BOTTOM);
            if k % 2 == 0 {
                add_globe(&mut m.iron, pp[0], y1 + 0.085, pp[1], 0.052, 6, 4, pal.pier7_green);
            }
            if k < bays {
                let s_next = len * (k + 1) as f64 / bays as f64;
                let q0 = [a[0] + dir[0] * s, a[1] + dir[1] * s];
                let q1 = [a[0] + dir[0] * s_next, a[1] + dir[1] * s_next];
                let y_lo = y0 + 0.14;
                let y_hi = y1 - 0.18;
                m.iron.beam([q0[0], y_lo, q0[1]], [q1[0], y_hi, q1[1]], 0.026, 0.026, pal.pier7_green);
                m.iron.beam([q0[0], y_hi, q0[1]], [q1[0], y_lo, q1[1]], 0.026, 0.026, pal.pier7_green);
            }
        }
    };
    if rail_ring.len() == ring.len() {
        for i in 0..ring.len() {
            let j = (i + 1) % ring.len();
            let (_, va) = f.world_to_uv_surv(ring[i][0], ring[i][1]);
            let (_, vb) = f.world_to_uv_surv(ring[j][0], ring[j][1]);
            // Keep landward entry throat open for pedestrians stepping onto Pier 7
            if 0.5 * (va + vb) > -4.0 {
                continue;
            }
            add_victorian_rail_run(m, rail_ring[i], rail_ring[j]);
        }
    }

    // 3e. Twin parallel rows of heritage-green fluted Victorian single-lantern lampposts marching down Pier 7,
    //     positioned strictly `0.80 m` inside the real 29-vertex pier edges (`ring_distance >= 0.55 m`).
    let lamp_vs: [f64; 15] = [
        -10.0, -24.0, -40.0, -56.0, -72.0, -88.0, -104.0, -122.0,
        -142.0, -162.0, -182.0, -202.0, -222.0, -242.0, -255.0,
    ];
    for (li, &lv) in lamp_vs.iter().enumerate() {
        let Some((u_min, u_max)) = pier7_u_span_at_v(f, ring, lv) else { continue };
        let margin = 0.85 / f.gs;
        if u_max - u_min < 2.0 * margin + 1.5 {
            continue;
        }
        for &lu in &[u_min + margin, u_max - margin] {
            let lp = f.uv_world(lu, lv);
            if !crate::waterfront::point_in_ring(ring, lp[0], lp[1])
                || crate::waterfront::ring_distance(ring, lp[0], lp[1]) < 0.55
            {
                continue;
            }
            add_frustum(&mut m.iron, lp[0], lp[1], deck_y - 0.08, wood_top + 0.52, 0.22, 0.16, 8, pal.pier7_green, true);
            add_frustum(&mut m.iron, lp[0], lp[1], wood_top + 0.52, wood_top + 0.85, 0.15, 0.10, 8, pal.pier7_green, false);
            add_frustum(&mut m.iron, lp[0], lp[1], wood_top + 0.85, wood_top + 3.45, 0.095, 0.062, 8, pal.pier7_green, false);
            add_frustum(&mut m.iron, lp[0], lp[1], wood_top + 3.45, wood_top + 3.64, 0.068, 0.16, 6, pal.pier7_green, true);
            add_frustum(&mut m.glass, lp[0], lp[1], wood_top + 3.64, wood_top + 4.02, 0.13, 0.18, 6, pal.globe_frost, true);
            add_frustum(&mut m.iron, lp[0], lp[1], wood_top + 4.02, wood_top + 4.30, 0.20, 0.02, 6, pal.pier7_green, true);
            if li % 2 == 0 || li + 1 == lamp_vs.len() {
                m.lights.push(crate::lights::light(
                    [lp[0], wood_top + 3.85, lp[1]],
                    [lp[0], wood_top, lp[1]],
                    crate::lights::unit_luminance(0xffdca8),
                    650.0,
                    18.0,
                    PI,
                    0.40,
                ));
            }
        }
    }

    // 3f. Pier 7 timber & cast-iron viewing benches at mid-pier and bay-tip overlooks (`>= 0.90 m` inside ring)
    let p7_benches: &[(f64, f64, f64)] = &[
        (-361.0, -118.5, yaw + FRAC_PI_2), (-361.0, -125.5, yaw + FRAC_PI_2),
        (-348.0, -118.5, yaw - FRAC_PI_2), (-348.0, -125.5, yaw - FRAC_PI_2),
        (-359.0, -258.2, yaw + PI), (-354.0, -258.2, yaw + PI), (-349.0, -258.2, yaw + PI),
    ];
    for &(bu, bv, byaw) in p7_benches {
        let bp = f.uv_world(bu, bv);
        if crate::waterfront::point_in_ring(ring, bp[0], bp[1])
            && crate::waterfront::ring_distance(ring, bp[0], bp[1]) >= 0.90
        {
            add_waterfront_bench(m, pal, bp, wood_top, deck_y - 0.04, byaw);
        }
    }
}

// ---------------------------------------------------------------------------
// 4. Ferry Building Forecourt Trench Drain, Manholes, Tsunami Signs & Rooftop Truss
// ---------------------------------------------------------------------------

fn build_ferry_forecourt_details(
    f: &Frame,
    std: &EmbarcaderoStandards,
    pal: &Palette,
    m: &mut Meshes,
    ground_at: &dyn Fn(f64, f64) -> f64,
    building_at: &dyn Fn(f64, f64) -> bool,
) {
    let yaw = f.yaw_u();

    // 4a. Continuous recessed brushed-steel linear trench drain parallel to Ferry Building arcade
    //     (v = 7.4 m, clearing v<=3.8 café patios and v=12.0 Ribbon of Light by >= `throughway_clear_m`,
    //     subdivided on SF's `scoring_grid_m` module; breaks cleanly around the central pavilion).
    for &(u_start, u_end) in &[(4.0, 73.0), (127.0, 196.0)] {
        let module = (std.scoring_grid_m * 6.0).max(2.0);
        let segs = (((u_end - u_start) * f.gs) / module).round().max(6.0) as usize;
        for s in 0..segs {
            let ua = u_start + (u_end - u_start) * s as f64 / segs as f64;
            let ub = u_start + (u_end - u_start) * (s + 1) as f64 / segs as f64;
            let pm = f.uv_world(0.5 * (ua + ub), 7.4);
            let seg_len = (ub - ua) * f.gs;
            let (y_mid, y_min, _) = footprint_ground_min_max(pm, f.u, seg_len * 0.5, 0.16, ground_at);
            let y_top = y_mid + std.level_change_max_m * 0.75;
            // Twin brushed-stainless perimeter rails framing a dark recessed slot channel
            for side in [-1.0, 1.0] {
                let rp = [pm[0] + f.v[0] * side * 0.11, pm[1] + f.v[1] * side * 0.11];
                m.stainless.box_(rp[0], rp[1], y_min - 0.06, y_top, seg_len * 0.5, 0.032, yaw, pal.stainless, NO_BOTTOM);
            }
            m.iron.box_(pm[0], pm[1], y_min - 0.06, y_top - 0.002, seg_len * 0.5, 0.078, yaw, pal.iron_black, NO_BOTTOM);
        }
    }

    // 4b. Flush circular cast-iron manhole & utility covers across level concrete bays
    //     (skip any steeply sloped transition `> 40 mm` across the 0.8 m lid so covers never poke out like pucks).
    for &(mu, mv) in MANHOLE_COVERS {
        let mp = f.uv_world(mu, mv);
        if building_at(mp[0], mp[1]) {
            continue;
        }
        let (y_mid, y_min, y_max) = footprint_ground_min_max(mp, f.u, 0.40, 0.40, ground_at);
        if y_max - y_min > 0.04 {
            continue;
        }
        let y_top = y_max + std.level_change_max_m * 0.70;
        add_frustum(&mut m.iron, mp[0], mp[1], y_min - 0.05, y_top, 0.41, 0.41, 12, pal.iron_dark, true);
        add_frustum(&mut m.iron, mp[0], mp[1], y_top - 0.002, y_top + 0.002, 0.34, 0.34, 12, pal.iron_black, true);
        let _ = y_mid;
    }

    // 4c. Weathered blue/white "TSUNAMI HAZARD ZONE" aluminum signs on grounded slate-teal posts
    //     along the bayside furnishing strip (`v = 16.4 m`, strictly clear of the Ribbon of Light
    //     `v <= 14.6 m` and the curb/tree-grate line `v >= 18.8 m`; ref `07_...Warning_sign.jpg`).
    for &lu in TSUNAMI_SIGN_LAMP_U {
        let lp = f.uv_world(lu, 16.4);
        if building_at(lp[0], lp[1]) {
            continue;
        }
        let (y0, y_min, _) = footprint_ground_min_max(lp, f.u, 0.14, 0.14, ground_at);
        // Grounded bolted base collar + slender slate-teal tubular sign post (buried -0.14 m)
        add_frustum(&mut m.iron, lp[0], lp[1], y_min - 0.14, y0 + 0.14, 0.10, 0.075, 8, pal.teal_lamp, true);
        add_frustum(&mut m.iron, lp[0], lp[1], y0 + 0.14, y0 + 3.06, 0.042, 0.038, 8, pal.teal_lamp, true);
        let sp = [lp[0] - f.v[0] * 0.055, lp[1] - f.v[1] * 0.055];
        // Aluminum backing plate + crisp blue upper wave band & white legend band
        m.iron.box_(sp[0], sp[1], y0 + 2.34, y0 + 2.98, 0.24, 0.018, yaw, pal.iron_dark, ALL);
        m.canopy.box_(
            sp[0] - f.v[0] * 0.014,
            sp[1] - f.v[1] * 0.014,
            y0 + 2.66,
            y0 + 2.96,
            0.22,
            0.010,
            yaw,
            pal.tsunami_blue,
            ALL,
        );
        m.canopy.box_(
            sp[0] - f.v[0] * 0.014,
            sp[1] - f.v[1] * 0.014,
            y0 + 2.36,
            y0 + 2.66,
            0.22,
            0.010,
            yaw,
            pal.sign_white,
            ALL,
        );
    }

    // 4d. Bay-side Ferry Building rooftop open-truss "PORT OF SAN FRANCISCO" sign gantry
    //     (verified Wikimedia `03_Ferry_Building_clock_tower_as_seen_from_the_Nort.jpg`)
    let mut lv: Vec<f64> = (0..=16)
        .map(|k| {
            let p = f.uv_world(200.75 * k as f64 / 16.0, 2.0);
            ground_at(p[0], p[1])
        })
        .collect();
    lv.sort_by(|a, b| a.total_cmp(b));
    let ferry_base = lv[lv.len() / 2];
    let roof_y = ferry_base + f.parapet_m;
    // Anchor sign gantry legs solidly into the nave hipped roof below `roof_eave_m` (15.6 m)
    // so zero vertical columns or rear diagonal tie-backs ever float above the sloping roof.
    let eave_anchor_y = ferry_base + f.roof_eave_m - 0.25;
    let v_sign = -(f.depth / f.gs) + 1.15;

    // Two symmetrical structural truss sign wings flanking the clock tower (`u = 28..76` & `u = 124..180`)
    for &(su0, su1) in &[(28.0, 76.0), (124.0, 180.0)] {
        let span = (su1 - su0) * f.gs;
        let sm = f.uv_world(0.5 * (su0 + su1), v_sign);
        let truss_bot = eave_anchor_y;
        let sign_bot = roof_y + 0.65;
        let sign_top = roof_y + 3.05;
        // Horizontal lower & upper steel lattice chords
        m.iron.box_(sm[0], sm[1], sign_bot - 0.08, sign_bot + 0.08, span * 0.5, 0.07, yaw, pal.iron_dark, ALL);
        m.iron.box_(sm[0], sm[1], sign_top - 0.08, sign_top + 0.08, span * 0.5, 0.07, yaw, pal.iron_dark, ALL);
        // Vertical truss columns + diagonal rear tie-back struts into the nave roof
        let bays = (span / 4.2).round().max(6.0) as usize;
        for k in 0..=bays {
            let uk = su0 + (su1 - su0) * k as f64 / bays as f64;
            let kp = f.uv_world(uk, v_sign);
            m.iron.box_(kp[0], kp[1], truss_bot, sign_top + 0.08, 0.07, 0.07, yaw, pal.iron_dark, NO_BOTTOM);
            // Diagonal rear roof brace (toward west `+v`)
            let foot = f.uv_world(uk, v_sign + 2.4);
            m.iron.beam([kp[0], sign_top - 0.25, kp[1]], [foot[0], truss_bot, foot[1]], 0.06, 0.06, pal.iron_black);
            // Open-truss structural block letter strokes between posts
            if k < bays {
                let um = su0 + (su1 - su0) * (k as f64 + 0.5) / bays as f64;
                let lp = f.uv_world(um, v_sign - 0.06);
                let l_w = (span / bays as f64) * 0.34;
                // Crisp vertical & crossbar illuminated-letter steel silhouettes
                m.canopy.box_(lp[0], lp[1], sign_bot + 0.12, sign_top - 0.12, l_w * 0.22, 0.055, yaw, pal.sign_white, ALL);
                if k % 2 == 0 {
                    m.canopy.box_(lp[0], lp[1], 0.5 * (sign_bot + sign_top) - 0.10, 0.5 * (sign_bot + sign_top) + 0.10, l_w, 0.055, yaw, pal.sign_white, ALL);
                } else {
                    m.canopy.box_(lp[0], lp[1], sign_top - 0.30, sign_top - 0.12, l_w, 0.055, yaw, pal.sign_white, ALL);
                    m.canopy.box_(lp[0], lp[1], sign_bot + 0.12, sign_bot + 0.30, l_w, 0.055, yaw, pal.sign_white, ALL);
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 5. Surveyed Waterfront Benches, Slatted Bins, Kiosks, Plaques & Bollards
// ---------------------------------------------------------------------------

/// Detailed SF waterfront bench (`1.92 m` long): ergonomic curved redwood-slat seat & backrest +
/// sculpted cast-iron end frames & center armrest, seated solidly to `y_bot`.
fn add_waterfront_bench(m: &mut Meshes, pal: &Palette, p: [f64; 2], y_ground: f64, y_bot: f64, yaw: f64) {
    let dir = [yaw.cos(), yaw.sin()];
    let fwd = [-dir[1], dir[0]];
    let half_l = 0.96;

    // 3 sculpted cast-iron leg & armrest frames (left, center, right)
    for &su in &[-0.84, 0.0, 0.84] {
        let fx = p[0] + dir[0] * su;
        let fz = p[1] + dir[1] * su;
        // Front & back legs extending below grade (`y_bot`)
        for &sd in &[-0.22, 0.22] {
            m.iron.box_(
                fx + fwd[0] * sd,
                fz + fwd[1] * sd,
                y_bot,
                y_ground + 0.44,
                0.032,
                0.038,
                yaw,
                pal.iron_black,
                NO_BOTTOM,
            );
        }
        // Horizontal seat brace + angled backrest stanchion + curved armrest bar
        m.iron.box_(fx, fz, y_ground + 0.40, y_ground + 0.44, 0.032, 0.27, yaw, pal.iron_black, ALL);
        m.iron.beam(
            [fx - fwd[0] * 0.22, y_ground + 0.42, fz - fwd[1] * 0.22],
            [fx - fwd[0] * 0.31, y_ground + 0.84, fz - fwd[1] * 0.31],
            0.035,
            0.04,
            pal.iron_black,
        );
        m.iron.box_(
            fx + fwd[0] * 0.02,
            fz + fwd[1] * 0.02,
            y_ground + 0.61,
            y_ground + 0.645,
            0.030,
            0.22,
            yaw,
            pal.iron_black,
            ALL,
        );
    }

    // 4 redwood seat slats + 3 angled redwood backrest slats
    for (i, &sd) in [-0.16, -0.04, 0.08, 0.20].iter().enumerate() {
        let sx = p[0] + fwd[0] * sd;
        let sz = p[1] + fwd[1] * sd;
        let sy = y_ground + 0.44 + if i == 3 { -0.01 } else { 0.0 };
        m.bench_wood.box_(sx, sz, sy, sy + 0.038, half_l, 0.046, yaw, weather_tint(pal.bench_redwood, i), ALL);
    }
    for (i, &(sd, sh)) in [(-0.24, 0.56), (-0.27, 0.68), (-0.30, 0.80)].iter().enumerate() {
        let sx = p[0] + fwd[0] * sd;
        let sz = p[1] + fwd[1] * sd;
        m.bench_wood.box_(
            sx,
            sz,
            y_ground + sh,
            y_ground + sh + 0.085,
            half_l,
            0.022,
            yaw,
            weather_tint(pal.bench_redwood, i + 10),
            ALL,
        );
    }
}

/// Paired slatted charcoal landfill & coastal-teal recycling bins grounded cleanly to `y_ground`.
fn add_trash_bin_pair(
    m: &mut Meshes,
    pal: &Palette,
    axis_u: [f64; 2],
    p: [f64; 2],
    y_ground: f64,
    y_bot: f64,
    seed: usize,
) {
    for (bi, &off) in [-0.36, 0.36].iter().enumerate() {
        let bp = [p[0] + axis_u[0] * off, p[1] + axis_u[1] * off];
        let body_col = if bi == 0 { pal.iron_dark } else { pal.teal_lamp };
        add_frustum(&mut m.iron, bp[0], bp[1], y_bot, y_ground + 0.08, 0.30, 0.28, 10, pal.iron_black, true);
        add_frustum(&mut m.iron, bp[0], bp[1], y_ground + 0.08, y_ground + 0.78, 0.27, 0.27, 10, weather_tint(body_col, seed + bi), true);
        add_frustum(&mut m.iron, bp[0], bp[1], y_ground + 0.78, y_ground + 0.92, 0.22, 0.24, 10, pal.iron_black, false);
        add_frustum(&mut m.iron, bp[0], bp[1], y_ground + 0.92, y_ground + 1.04, 0.29, 0.12, 10, body_col, true);
    }
}

fn build_promenade_furniture(
    f: &Frame,
    pal: &Palette,
    m: &mut Meshes,
    ground_at: &dyn Fn(f64, f64) -> f64,
    building_at: &dyn Fn(f64, f64) -> bool,
) {
    let yaw = f.yaw_u();
    // When `--corridor-plaza-arch` is active, `plaza_architecture` + `embarcadero_props`
    // own Ferry Building forecourt & Harry Bridges Plaza (`u in [0, 205]`), while this pass
    // keeps north waterfront (Pier 1-7, `u < 0`) and south Herb Caen Way (`u > 205`).
    let skip_ferry_plaza = crate::features::corridor_plaza_arch();
    let in_ferry_plaza = |u: f64| skip_ferry_plaza && (0.0..=205.0).contains(&u);

    // 5a. Surveyed waterfront benches along Herb Caen Way & Ferry Plaza
    for &(bu, bv, facing_bay) in PROMENADE_BENCHES {
        if inside_cafe_or_ferry(bu, bv) || in_ferry_plaza(bu) {
            continue;
        }
        let p = f.uv_world(bu, bv);
        if building_at(p[0], p[1]) {
            continue;
        }
        let (y_mid, y_min, _) = footprint_ground_min_max(p, f.u, 1.0, 0.35, ground_at);
        let byaw = if facing_bay { yaw + PI } else { yaw };
        add_waterfront_bench(m, pal, p, y_mid, y_min - 0.12, byaw);
    }

    // 5b. SF slatted cylindrical metal trash & recycling bin pairs
    for (idx, &(tu, tv)) in TRASH_BIN_PAIRS.iter().enumerate() {
        if inside_cafe_or_ferry(tu, tv) || in_ferry_plaza(tu) {
            continue;
        }
        let p = f.uv_world(tu, tv);
        if building_at(p[0], p[1]) {
            continue;
        }
        let (y_mid, y_min, _) = footprint_ground_min_max(p, f.u, 0.72, 0.34, ground_at);
        add_trash_bin_pair(m, pal, f.u, p, y_mid, y_min - 0.10, idx);
    }

    // 5c. Brushed-steel ribbed cylindrical "CITY'S EDGE" waterfront wayfinding pylons
    for &(pu, pv) in CITYS_EDGE_PYLONS {
        if inside_cafe_or_ferry(pu, pv) || in_ferry_plaza(pu) {
            continue;
        }
        let p = f.uv_world(pu, pv);
        if building_at(p[0], p[1]) {
            continue;
        }
        let (y_mid, y_min, _) = footprint_ground_min_max(p, f.u, 0.42, 0.42, ground_at);
        // Stepped granite anchor plinth
        add_frustum(&mut m.granite, p[0], p[1], y_min - 0.16, y_mid + 0.26, 0.36, 0.32, 10, pal.granite_charcoal, true);
        // Brushed-steel ribbed cylindrical shaft (`2.85 m` total height)
        add_frustum(&mut m.stainless, p[0], p[1], y_mid + 0.26, y_mid + 2.35, 0.24, 0.24, 12, pal.stainless, false);
        // Recessed dark blue/charcoal header band + crown disc cap
        add_frustum(&mut m.iron, p[0], p[1], y_mid + 2.35, y_mid + 2.74, 0.23, 0.23, 12, pal.iron_black, false);
        add_frustum(&mut m.stainless, p[0], p[1], y_mid + 2.74, y_mid + 2.88, 0.27, 0.22, 12, pal.stainless, true);
    }

    // 5d. Cantilevered architectural concrete map/brochure kiosks (`:precast` + `:glass`)
    for &(ku, kv, yaw_off) in MAP_KIOSKS {
        if inside_cafe_or_ferry(ku, kv) || in_ferry_plaza(ku) {
            continue;
        }
        let p = f.uv_world(ku, kv);
        if building_at(p[0], p[1]) {
            continue;
        }
        let kyaw = yaw + yaw_off;
        let kdir = [kyaw.cos(), kyaw.sin()];
        let kfwd = [-kdir[1], kdir[0]];
        let (y_mid, y_min, _) = footprint_ground_min_max(p, kdir, 1.15, 0.45, ground_at);
        // Concrete base plinth + thick sculpted concrete display monolith + overhanging cantilevered roof
        m.precast.box_(p[0], p[1], y_min - 0.18, y_mid + 0.22, 1.10, 0.36, kyaw, pal.precast_dark, NO_BOTTOM);
        m.precast.box_(p[0], p[1], y_mid + 0.22, y_mid + 2.35, 0.96, 0.22, kyaw, pal.precast_warm, ALL);
        // Cantilevered upper concrete eyebrow hood projecting forward over display panel
        let hood_p = [p[0] + kfwd[0] * 0.22, p[1] + kfwd[1] * 0.22];
        m.precast.box_(hood_p[0], hood_p[1], y_mid + 2.32, y_mid + 2.52, 1.16, 0.56, kyaw, pal.precast_cap, ALL);
        // Recessed glazed waterfront map display faces (both sides) with brushed-steel frame
        for side in [-1.0, 1.0] {
            let gp = [p[0] + kfwd[0] * side * 0.23, p[1] + kfwd[1] * side * 0.23];
            m.stainless.box_(gp[0], gp[1], y_mid + 0.88, y_mid + 2.08, 0.82, 0.018, kyaw, pal.stainless_dark, ALL);
            let gn = [kfwd[0] * side, 0.0, kfwd[1] * side];
            let g0 = [gp[0] - kdir[0] * 0.76 + kfwd[0] * side * 0.022, y_mid + 0.94, gp[1] - kdir[1] * 0.76 + kfwd[1] * side * 0.022];
            let g1 = [gp[0] + kdir[0] * 0.76 + kfwd[0] * side * 0.022, y_mid + 0.94, gp[1] + kdir[1] * 0.76 + kfwd[1] * side * 0.022];
            add_facing_quad(&mut m.glass, g0, g1, [g1[0], y_mid + 2.02, g1[2]], [g0[0], y_mid + 2.02, g0[2]], gn, pal.glass_smoke);
        }
    }

    // 5e. Weathered bronze historic interpretive plaques on tilted granite pedestals
    for &(hu, hv, face_west) in HISTORIC_PLAQUES {
        if inside_cafe_or_ferry(hu, hv) || in_ferry_plaza(hu) {
            continue;
        }
        let p = f.uv_world(hu, hv);
        if building_at(p[0], p[1]) {
            continue;
        }
        let hyaw = if face_west { yaw } else { yaw + PI };
        let hdir = [hyaw.cos(), hyaw.sin()];
        let hfwd = [-hdir[1], hdir[0]];
        let (y_mid, y_min, _) = footprint_ground_min_max(p, hdir, 0.45, 0.30, ground_at);
        // Granite pedestal base & column
        m.granite.box_(p[0], p[1], y_min - 0.14, y_mid + 0.88, 0.42, 0.24, hyaw, pal.granite_plaza, NO_BOTTOM);
        // Slanted patinated bronze interpretive reading plate (tilted 32 degrees toward walkers)
        let a = [p[0] - hdir[0] * 0.44 + hfwd[0] * 0.26, y_mid + 0.82, p[1] - hdir[1] * 0.44 + hfwd[1] * 0.26];
        let b = [p[0] + hdir[0] * 0.44 + hfwd[0] * 0.26, y_mid + 0.82, p[1] + hdir[1] * 0.44 + hfwd[1] * 0.26];
        let c = [p[0] + hdir[0] * 0.44 - hfwd[0] * 0.22, y_mid + 1.12, p[1] + hdir[1] * 0.44 - hfwd[1] * 0.22];
        let d = [p[0] - hdir[0] * 0.44 - hfwd[0] * 0.22, y_mid + 1.12, p[1] - hdir[1] * 0.44 - hfwd[1] * 0.22];
        let n_tilt = [hfwd[0] * 0.53, 0.85, hfwd[1] * 0.53];
        add_facing_quad(&mut m.stainless, a, b, c, d, n_tilt, pal.bronze_patina);
        // Solid stone cheek wedge under tilted plaque
        m.granite.box_(p[0], p[1], y_mid + 0.82, y_mid + 0.96, 0.41, 0.22, hyaw, pal.granite_charcoal, ALL);
    }

    // 5f. Heavy cast-iron maritime mooring bollards along Herb Caen Way seawall & pier thresholds
    for &(bu, bv) in MARITIME_BOLLARDS {
        let p = f.uv_world(bu, bv);
        if building_at(p[0], p[1]) {
            continue;
        }
        let (y_mid, y_min, _) = footprint_ground_min_max(p, f.u, 0.30, 0.30, ground_at);
        // Chamfered concrete collar + cast-iron base flange + tapered barrel + overhanging domed cap
        add_frustum(&mut m.precast, p[0], p[1], y_min - 0.16, y_mid + 0.06, 0.32, 0.30, 8, pal.precast_dark, true);
        add_frustum(&mut m.iron, p[0], p[1], y_mid + 0.06, y_mid + 0.12, 0.26, 0.25, 10, pal.iron_black, true);
        add_frustum(&mut m.iron, p[0], p[1], y_mid + 0.12, y_mid + 0.64, 0.15, 0.13, 10, pal.iron_dark, false);
        add_frustum(&mut m.iron, p[0], p[1], y_mid + 0.64, y_mid + 0.76, 0.19, 0.16, 10, pal.iron_black, true);
        add_globe(&mut m.iron, p[0], y_mid + 0.75, p[1], 0.14, 8, 4, pal.iron_dark);
    }
}

// ---------------------------------------------------------------------------
// 6. Harry Bridges Plaza Civic Foreground (Seat Walls, Flared Light Pylons, Flagpoles)
// ---------------------------------------------------------------------------

fn build_harry_bridges_plaza(
    f: &Frame,
    pal: &Palette,
    m: &mut Meshes,
    ground_at: &dyn Fn(f64, f64) -> f64,
    building_at: &dyn Fn(f64, f64) -> bool,
) {
    let yaw = f.yaw_u();

    // 6a. Granite low civic seat walls framing north & south wings of Harry Bridges Plaza
    //     (leaving central Market St axial corridor `u = 70..140` & F-Market track curve open!)
    for &(u_a, u_b, v_line) in &[(18.0, 66.0, 91.5), (144.0, 184.0, 91.5)] {
        let segs = 6usize;
        for s in 0..segs {
            let ua = u_a + (u_b - u_a) * s as f64 / segs as f64;
            let ub = u_a + (u_b - u_a) * (s + 1) as f64 / segs as f64;
            // Break center bay slightly for pedestrian passage
            if s == 3 {
                continue;
            }
            let pm = f.uv_world(0.5 * (ua + ub), v_line);
            if building_at(pm[0], pm[1]) {
                continue;
            }
            let slen = (ub - ua) * f.gs - 0.18;
            let (y_mid, y_min, y_max) = footprint_ground_min_max(pm, f.u, slen * 0.5, 0.34, ground_at);
            m.granite.box_(pm[0], pm[1], y_min - 0.18, y_max + 0.42, slen * 0.5, 0.30, yaw, weather_tint(pal.granite_plaza, s), NO_BOTTOM);
            m.granite.box_(pm[0], pm[1], y_max + 0.42, y_max + 0.48, slen * 0.5 + 0.03, 0.34, yaw, weather_tint(pal.granite_pink, s + 5), ALL);
            let _ = y_mid;
        }
    }

    // 6b. Sculptural flared brushed-stainless civic light pylons flanking Market St / Harry Bridges axis
    //     (clearing the Market St F-Market surface track curve at u ~ 125..131 by >= 5 m).
    for &(pu, pv) in &[(74.0, 89.0), (138.0, 88.0), (42.0, 94.0), (160.0, 94.0), (74.0, 108.0), (142.0, 108.0)] {
        let p = f.uv_world(pu, pv);
        if building_at(p[0], p[1]) {
            continue;
        }
        let (y_mid, y_min, _) = footprint_ground_min_max(p, f.u, 0.40, 0.40, ground_at);
        // Circular charcoal granite plinth + tall tapered brushed-steel shaft + frosted luminaire lantern ring
        add_frustum(&mut m.granite, p[0], p[1], y_min - 0.18, y_mid + 0.42, 0.38, 0.32, 10, pal.granite_charcoal, true);
        add_frustum(&mut m.stainless, p[0], p[1], y_mid + 0.42, y_mid + 5.15, 0.22, 0.12, 10, pal.stainless, false);
        add_frustum(&mut m.glass, p[0], p[1], y_mid + 5.15, y_mid + 5.85, 0.15, 0.22, 10, pal.globe_frost, true);
        add_frustum(&mut m.stainless, p[0], p[1], y_mid + 5.85, y_mid + 6.12, 0.26, 0.08, 10, pal.stainless_dark, true);
        m.lights.push(crate::lights::light(
            [p[0], y_mid + 5.55, p[1]],
            [p[0], y_mid, p[1]],
            crate::lights::unit_luminance(0xfff0d8),
            1250.0,
            26.0,
            PI,
            0.45,
        ));
    }

    // 6c. Surveyed Ferry Plaza & Harry Bridges Plaza tapered aluminum flagpoles
    for &(fu, fv) in PLAZA_FLAGPOLES {
        let p = f.uv_world(fu, fv);
        if building_at(p[0], p[1]) {
            continue;
        }
        let (y_mid, y_min, _) = footprint_ground_min_max(p, f.u, 0.36, 0.36, ground_at);
        add_frustum(&mut m.granite, p[0], p[1], y_min - 0.18, y_mid + 0.55, 0.34, 0.26, 8, pal.granite_plaza, true);
        add_frustum(&mut m.stainless, p[0], p[1], y_mid + 0.55, y_mid + 10.4, 0.10, 0.048, 8, pal.stainless, true);
        add_globe(&mut m.canopy, p[0], y_mid + 10.52, p[1], 0.12, 6, 4, pal.ferry_gold);
    }
}

// ---------------------------------------------------------------------------
// 7. Fluted Slate-Teal Median Twin-Globe Banner Lamps (`05_Embarcadero...jpg`)
// ---------------------------------------------------------------------------

fn build_median_banner_lamps(
    f: &Frame,
    pal: &Palette,
    m: &mut Meshes,
    ground_at: &dyn Fn(f64, f64) -> f64,
    building_at: &dyn Fn(f64, f64) -> bool,
) {
    let yaw = f.yaw_u();

    for &(lu, lv, banner_idx) in MEDIAN_BANNER_LAMPS {
        let p = f.uv_world(lu, lv);
        if building_at(p[0], p[1]) {
            continue;
        }
        let (y_mid, y_min, _) = footprint_ground_min_max(p, f.u, 0.28, 0.28, ground_at);
        // Stepped octagonal slate-teal cast-iron pedestal + fluted shaft + top crown finial
        add_frustum(&mut m.iron, p[0], p[1], y_min - 0.18, y_mid + 0.72, 0.25, 0.17, 8, pal.teal_lamp, true);
        add_frustum(&mut m.iron, p[0], p[1], y_mid + 0.72, y_mid + 5.25, 0.12, 0.08, 8, pal.teal_lamp, true);
        add_frustum(&mut m.iron, p[0], p[1], y_mid + 5.25, y_mid + 5.62, 0.10, 0.02, 8, pal.teal_lamp, true);

        // Twin horizontal cultural banner arms (parallel to Embarcadero `+u/-u`) + warm matte banners
        let banner_col = pal.banners[banner_idx % pal.banners.len()];
        for side in [-1.0, 1.0] {
            let b_ctr = [p[0] + f.u[0] * side * 0.46, p[1] + f.u[1] * side * 0.46];
            m.iron.box_(b_ctr[0], b_ctr[1], y_mid + 4.30, y_mid + 4.35, 0.38, 0.022, yaw, pal.teal_lamp, ALL);
            m.iron.box_(b_ctr[0], b_ctr[1], y_mid + 2.88, y_mid + 2.93, 0.38, 0.022, yaw, pal.teal_lamp, ALL);
            m.canopy.box_(b_ctr[0], b_ctr[1], y_mid + 2.93, y_mid + 4.30, 0.34, 0.016, yaw, banner_col, ALL);
        }

        // Twin scrolled luminaire arms (perpendicular across median `+v/-v`) + twin frosted globes
        for side in [-1.0, 1.0] {
            let g_pt = [p[0] + f.v[0] * side * 0.68, p[1] + f.v[1] * side * 0.68];
            m.iron.beam([p[0], y_mid + 4.65, p[1]], [g_pt[0], y_mid + 4.92, g_pt[1]], 0.045, 0.045, pal.teal_lamp);
            add_frustum(&mut m.iron, g_pt[0], g_pt[1], y_mid + 4.86, y_mid + 4.98, 0.06, 0.14, 8, pal.teal_lamp, true);
            add_globe(&mut m.glass, g_pt[0], y_mid + 5.14, g_pt[1], 0.19, 8, 5, pal.globe_frost);
        }

        // Warm historic dusk/night luminaire
        m.lights.push(crate::lights::light(
            [p[0], y_mid + 5.10, p[1]],
            [p[0], y_mid, p[1]],
            crate::lights::unit_luminance(0xffdfb0),
            1150.0,
            24.0,
            PI,
            0.42,
        ));
    }
}

// ---------------------------------------------------------------------------
// Public entry point
// ---------------------------------------------------------------------------

/// Build all Embarcadero corridor architectural details grounded to `ground_at`
/// (exact drawn street/sidewalk/plaza surface) and `pier7` (exact built Pier 7 perimeter ring
/// and deck elevation from `ShorePress::pier_at`). Returns an empty `EmbarcaderoDetail` when
/// `--no-embarcadero-detail` is active.
pub fn build(
    ground_at: &dyn Fn(f64, f64) -> f64,
    building_at: &dyn Fn(f64, f64) -> bool,
    pier7: Option<(&[[f64; 2]], f64)>,
) -> EmbarcaderoDetail {
    if !enabled() {
        return EmbarcaderoDetail::default();
    }
    let f = Frame::current();
    let std = EmbarcaderoStandards::load();
    let pal = Palette::sf_embarcadero();
    let mut m = Meshes::new();

    build_palm_planters(&f, &std, &pal, &mut m, ground_at, building_at);
    // Avoid duplicating the 4 F-Market boarding platforms when citywide `--transit-stops` draws them.
    if !crate::features::transit_stops() {
        build_fmarket_platforms(&f, &std, &pal, &mut m, ground_at, building_at);
    }
    build_pier7(&f, &std, &pal, &mut m, ground_at, pier7);
    // Yield Ferry Building forecourt & Harry Bridges Plaza to `--ferry-architecture` / `--corridor-plaza-arch`.
    if !crate::features::corridor_plaza_arch() && !crate::features::ferry_architecture() {
        build_ferry_forecourt_details(&f, &std, &pal, &mut m, ground_at, building_at);
    }
    build_promenade_furniture(&f, &pal, &mut m, ground_at, building_at);
    if !crate::features::corridor_plaza_arch() {
        build_harry_bridges_plaza(&f, &pal, &mut m, ground_at, building_at);
    }
    build_median_banner_lamps(&f, &pal, &mut m, ground_at, building_at);

    m.finish()
}

/// Exact Pier 7 probe point in drawn world coordinates (`u = -355.0`, `v = -60.0` on main timber stem)
/// used by `LandmarkSet::add_embarcadero_detail` to query Pier 7's exact drawn `deck_y` from `ShorePress`.
pub fn pier7_probe_xz() -> [f64; 2] {
    Frame::current().uv_world(-355.0, -60.0)
}

// ---------------------------------------------------------------------------
// Unit tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;

    static TEST_LOCK: Mutex<()> = Mutex::new(());

    #[test]
    fn kill_switch_disables_all_embarcadero_detail() {
        let _g = TEST_LOCK.lock().unwrap();
        set_enabled(false);
        let built = build(&|_, _| 2.5, &|_, _| false, None);
        clear_override();
        assert!(built.structures.is_empty(), "off switch must emit 0 structures");
        assert!(built.lights.is_empty(), "off switch must emit 0 lights");
        assert!(built.walk_faces.is_empty(), "off switch must emit 0 walk faces");
        assert_eq!(built.triangles, 0, "off switch must emit 0 triangles");
    }

    #[test]
    fn embarcadero_detail_meshes_are_valid_grounded_4k_tagged_and_within_budget() {
        let _g = TEST_LOCK.lock().unwrap();
        set_enabled(true);
        let t0 = std::time::Instant::now();
        let flat_y = 2.6;
        let f = Frame::current();
        let p7_ring: Vec<[f64; 2]> = PIER7_FALLBACK_RING_SURVEYED.iter().map(|&p| f.plan(p)).collect();
        let built = build(&|_, _| flat_y, &|_, _| false, Some((p7_ring.as_slice(), 2.45)));
        let build_ms = t0.elapsed().as_secs_f64() * 1e3;
        clear_override();

        assert!(!built.structures.is_empty(), "expected Embarcadero detail structures");
        assert!(built.lights.len() >= 20, "expected Pier 7 + F-Market + plaza + median lights, got {}", built.lights.len());
        assert!(!built.walk_faces.is_empty(), "expected Pier 7 & F-Market walkable deck faces");
        assert!(
            built.triangles > 5_000 && built.triangles < 95_000,
            "triangle budget out of range: {}",
            built.triangles
        );
        assert!(build_ms < 500.0, "startup build should be fast without cache, took {build_ms:.1} ms");

        // Every emitted structure must have valid finite vertices, unit normals, non-negative colors,
        // `kit: None` (avoiding cc0.wgsl double-multiplication), and a recognized 4K CC0 PBR tag.
        let valid_suffixes = [":granite", ":precast", ":wood", ":steel", ":metal", ":planting", ":glass"];
        for s in &built.structures {
            assert!(s.kit.is_none(), "structure {} must route through mean-1 4K CC0 (kit: None)", s.name);
            assert!(
                valid_suffixes.iter().any(|suf| s.name.ends_with(suf)),
                "structure {} missing verified 4K CC0 PBR tag",
                s.name
            );
            assert!(!s.mesh.is_empty(), "empty structure {}", s.name);
            assert!(s.mesh.positions.iter().all(|v| v.is_finite()), "non-finite position in {}", s.name);
            assert!(s.mesh.colors.iter().all(|v| v.is_finite() && *v >= 0.0), "bad color in {}", s.name);
            for n in s.mesh.normals.chunks_exact(3) {
                let l = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
                assert!((l - 1.0).abs() < 0.02, "non-unit normal in {}: len={l}", s.name);
            }
        }

        // Anti-floating skirt check: masonry/precast bases extend strictly below grade on flat terrain.
        let granite = built.structures.iter().find(|s| s.name == "embarcadero:granite:granite").unwrap();
        let precast = built.structures.iter().find(|s| s.name == "embarcadero:precast:precast").unwrap();
        assert!(granite.mesh.min_y < flat_y - 0.10, "granite planters/curbs must skirt below grade: min_y={}", granite.mesh.min_y);
        assert!(precast.mesh.min_y < flat_y - 0.10, "precast planters/bollards must skirt below grade: min_y={}", precast.mesh.min_y);

        // Pier 7 timber deck sits flush (`deck_y + 0.026`) on the real pier slab (zero threshold
        // step), while every Pier 7 timber vertex stays strictly inside the real 29-vertex ring.
        let pier_wood = built.structures.iter().find(|s| s.name == "embarcadero:pier7-deck:wood").unwrap();
        let expected_wood_y = 2.45 + 0.026;
        assert!(
            (pier_wood.mesh.max_y - expected_wood_y).abs() < 0.01,
            "Pier 7 timber deck height mismatch: {} vs {expected_wood_y}",
            pier_wood.mesh.max_y
        );
        for v in pier_wood.mesh.positions.chunks_exact(3) {
            let (vx, vz) = (v[0] as f64, v[2] as f64);
            assert!(
                crate::waterfront::point_in_ring(&p7_ring, vx, vz),
                "Pier 7 timber vertex ({vx:.2}, {vz:.2}) overhangs open water outside real ring!"
            );
        }
    }

    #[test]
    fn standards_and_cafe_clearances_hold() {
        let std = EmbarcaderoStandards::load();
        assert!((std.curb_height_m - 0.152).abs() < 1e-4);
        assert!((std.tactile_depth_m - 0.914).abs() < 1e-4);
        assert!(std.throughway_clear_m >= 1.82);
        assert!(std.level_change_max_m <= 0.007);
        assert!(std.planter_solid_max_m >= 0.60);
        // Verify Ferry Building forecourt pedestrian throughway between café bays (`v = 3.8 m`),
        // bench furnishing line (`v = 9.6 m`), and Ribbon of Light (`v = 12.0 m`) exceeds `throughway_clear_m`.
        let cafe_to_bench_clear = 9.6 - 0.35 - 3.8;
        let bench_to_ribbon_clear = 12.0 - (9.6 + 0.35);
        assert!(cafe_to_bench_clear >= std.throughway_clear_m, "cafe->bench clear={cafe_to_bench_clear:.2}");
        assert!(bench_to_ribbon_clear >= std.throughway_clear_m, "bench->ribbon clear={bench_to_ribbon_clear:.2}");

        // Zero benches, bins, kiosks, or plaques may encroach on Ferry Building arcade or south café patios.
        for &(u, v, _) in PROMENADE_BENCHES {
            assert!(!inside_cafe_or_ferry(u, v), "bench ({u}, {v}) collides with café or Ferry Building");
        }
        for &(u, v) in TRASH_BIN_PAIRS {
            assert!(!inside_cafe_or_ferry(u, v), "bin ({u}, {v}) collides with café or Ferry Building");
        }
        for &(u, v, _) in MAP_KIOSKS {
            assert!(!inside_cafe_or_ferry(u, v), "kiosk ({u}, {v}) collides with café or Ferry Building");
        }
        for &(u, v, _) in HISTORIC_PLAQUES {
            assert!(!inside_cafe_or_ferry(u, v), "plaque ({u}, {v}) collides with café or Ferry Building");
        }

        // Pier 7 probe classifies inside Pier 7.
        let p7 = pier7_probe_xz();
        assert!(is_pier7(p7[0], p7[1]), "Pier 7 probe must classify inside is_pier7");
        // Ferry Building itself must NOT classify as Pier 7.
        let fb = Frame::current().uv_world(100.0, -10.0);
        assert!(!is_pier7(fb[0], fb[1]), "Ferry Building must not classify as Pier 7");
    }

    #[test]
    fn real_sf_coastline_and_pier7_ring_containment_hold() {
        let _g = TEST_LOCK.lock().unwrap();
        let paths = eo_data::DataPaths::discover().expect("discover SF data paths");
        let boundary = eo_water::load_boundary(&paths.repo_root).expect("load SF coastline boundary");
        let shore = eo_water::shoreline::Oracle::citywide(&boundary).expect("citywide shoreline oracle");
        let rings = crate::waterfront::load_pier_rings(&paths.repo_root).expect("load sf-map-citywide piers");
        let probe = pier7_probe_xz();
        let p7_ring = rings
            .iter()
            .find(|r| crate::waterfront::point_in_ring(r, probe[0], probe[1]))
            .expect("Pier 7 ring in sf-map-citywide.json.gz");

        // 1. Every Pier 7 timber deck vertex, Pier 7 railing/lamp/bench vertex, and Pier 7 light stays inside Pier 7!
        set_enabled(true);
        let built = build(&|_, _| 2.5, &|_, _| false, Some((p7_ring.as_slice(), 2.45)));
        clear_override();
        let f = Frame::current();
        for s in &built.structures {
            for v in s.mesh.positions.chunks_exact(3) {
                let (vx, vz) = (v[0] as f64, v[2] as f64);
                let (u, vv) = f.world_to_uv_surv(vx, vz);
                if (-375.0..=-335.0).contains(&u) && vv < -4.2 {
                    assert!(
                        crate::waterfront::point_in_ring(p7_ring, vx, vz),
                        "Pier 7 vertex in {} at ({vx:.2}, {vz:.2}) uv=({u:.1}, {vv:.1}) overhangs open SF Bay!",
                        s.name
                    );
                }
            }
        }
        for l in &built.lights {
            let (u, vv) = f.world_to_uv_surv(l.pos[0], l.pos[2]);
            if (-375.0..=-335.0).contains(&u) && vv < -4.2 {
                assert!(
                    crate::waterfront::point_in_ring(p7_ring, l.pos[0], l.pos[2])
                        && crate::waterfront::ring_distance(p7_ring, l.pos[0], l.pos[2]) >= 0.50,
                    "Pier 7 lamp light at uv=({u:.1}, {vv:.1}) too close to or over water!"
                );
            }
        }

        // 2. Every non-Pier-7 promenade bench, bin, pylon, kiosk, plaque, bollard, banner lamp, and flagpole
        //    sits strictly on dry SF land or a built pier (never over open SF Bay water!).
        let on_land_or_pier = |p: [f64; 2]| -> bool {
            !shore.is_water(p[0], p[1]) || rings.iter().any(|r| crate::waterfront::point_in_ring(r, p[0], p[1]))
        };
        for (i, &(u, v, _)) in PROMENADE_BENCHES.iter().enumerate() {
            assert!(on_land_or_pier(f.uv_world(u, v)), "PROMENADE_BENCHES[{i}] uv=({u},{v}) sits over open water!");
        }
        for (i, &(u, v)) in TRASH_BIN_PAIRS.iter().enumerate() {
            assert!(on_land_or_pier(f.uv_world(u, v)), "TRASH_BIN_PAIRS[{i}] uv=({u},{v}) sits over open water!");
        }
        for (i, &(u, v)) in CITYS_EDGE_PYLONS.iter().enumerate() {
            assert!(on_land_or_pier(f.uv_world(u, v)), "CITYS_EDGE_PYLONS[{i}] uv=({u},{v}) sits over open water!");
        }
        for (i, &(u, v, _)) in MAP_KIOSKS.iter().enumerate() {
            assert!(on_land_or_pier(f.uv_world(u, v)), "MAP_KIOSKS[{i}] uv=({u},{v}) sits over open water!");
        }
        for (i, &(u, v, _)) in HISTORIC_PLAQUES.iter().enumerate() {
            assert!(on_land_or_pier(f.uv_world(u, v)), "HISTORIC_PLAQUES[{i}] uv=({u},{v}) sits over open water!");
        }
        for (i, &(u, v)) in MARITIME_BOLLARDS.iter().enumerate() {
            assert!(on_land_or_pier(f.uv_world(u, v)), "MARITIME_BOLLARDS[{i}] uv=({u},{v}) sits over open water!");
        }
        for (i, &(u, v, _)) in MEDIAN_BANNER_LAMPS.iter().enumerate() {
            assert!(on_land_or_pier(f.uv_world(u, v)), "MEDIAN_BANNER_LAMPS[{i}] uv=({u},{v}) sits over open water!");
        }
        for (i, &(u, v)) in PLAZA_FLAGPOLES.iter().enumerate() {
            assert!(on_land_or_pier(f.uv_world(u, v)), "PLAZA_FLAGPOLES[{i}] uv=({u},{v}) sits over open water!");
        }
    }

    #[test]
    fn real_sf_dem_embarcadero_builds_fast_and_grounds_all_structures() {
        let _g = TEST_LOCK.lock().unwrap();
        let paths = eo_data::DataPaths::discover().expect("discover SF data paths");
        let elev = eo_data::ElevationGrid::load(&paths).expect("load sf-elevation.bin.gz");
        set_enabled(true);
        let t0 = std::time::Instant::now();
        let built = build(&|x, z| elev.ground(x, z), &|_, _| false, None);
        let ms = t0.elapsed().as_secs_f64() * 1e3;
        clear_override();
        eprintln!(
            "embarcadero_detail real SF DEM: {} structures, {} tris, {} lights, {} walk faces in {:.2} ms",
            built.structures.len(),
            built.triangles,
            built.lights.len(),
            built.walk_faces.len(),
            ms
        );
        assert!(built.triangles > 10_000 && built.triangles < 95_000, "tris={}", built.triangles);
        assert!(ms < 250.0, "cold build on real DEM too slow: {ms:.2} ms");
        for s in &built.structures {
            assert!(s.mesh.positions.iter().all(|v| v.is_finite()), "NaN/Inf in {}", s.name);
        }
    }

    #[test]
    fn pairwise_furniture_separation_and_ribbon_of_light_clearance() {
        let f = Frame::current();
        let mut pts: Vec<(&'static str, usize, [f64; 2], f64)> = Vec::new();
        for (i, &(u, v, _)) in PROMENADE_BENCHES.iter().enumerate() {
            assert!(!(11.6..=14.9).contains(&v) || !(0.0..=200.75).contains(&u), "bench {i} clips Ribbon of Light");
            pts.push(("bench", i, f.uv_world(u, v), 0.96));
        }
        for (i, &(u, v)) in TRASH_BIN_PAIRS.iter().enumerate() {
            pts.push(("bin", i, f.uv_world(u, v), 0.65));
        }
        for (i, &(u, v)) in CITYS_EDGE_PYLONS.iter().enumerate() {
            pts.push(("pylon", i, f.uv_world(u, v), 0.36));
        }
        for (i, &(u, v, _)) in MAP_KIOSKS.iter().enumerate() {
            pts.push(("kiosk", i, f.uv_world(u, v), 1.10));
        }
        for (i, &(u, v, _)) in HISTORIC_PLAQUES.iter().enumerate() {
            pts.push(("plaque", i, f.uv_world(u, v), 0.42));
        }
        for (i, &(u, v)) in MARITIME_BOLLARDS.iter().enumerate() {
            pts.push(("bollard", i, f.uv_world(u, v), 0.32));
        }
        for (i, &(u, v, _)) in MEDIAN_BANNER_LAMPS.iter().enumerate() {
            pts.push(("banner_lamp", i, f.uv_world(u, v), 0.30));
        }
        for (i, &(u, v)) in PLAZA_FLAGPOLES.iter().enumerate() {
            pts.push(("flagpole", i, f.uv_world(u, v), 0.36));
        }
        for i in 0..pts.len() {
            for j in (i + 1)..pts.len() {
                let d = (pts[i].2[0] - pts[j].2[0]).hypot(pts[i].2[1] - pts[j].2[1]);
                let min_d = pts[i].3 + pts[j].3 + 0.35;
                assert!(
                    d >= min_d,
                    "overlap: {}#{} vs {}#{} dist={d:.2}m < {min_d:.2}m",
                    pts[i].0, pts[i].1, pts[j].0, pts[j].1
                );
            }
        }
    }

    #[test]
    fn pier7_flush_deck_symmetric_granite_benches_and_throat_overlay_suppression() {
        let _g = TEST_LOCK.lock().unwrap();
        let old_gs = eo_data::groundscale::scale();
        eo_data::groundscale::set_scale(1.0);
        let paths = eo_data::DataPaths::discover().expect("discover SF data paths");
        let elev = eo_data::ElevationGrid::load(&paths).expect("load sf-elevation.bin.gz");
        let boundary = eo_water::load_boundary(&paths.repo_root).expect("load boundary");
        let oracle = eo_water::shoreline::Oracle::citywide(&boundary).expect("oracle");
        let js = crate::LandmarksJs::get();
        let sh = &js.shore;
        let beaches = crate::shore::load_beaches(&paths.repo_root).expect("beaches");
        let rule = crate::shore::BeachRule {
            beaches: &beaches,
            reach_m: sh.beach_wall_reach_m,
            wide_reach_m: sh.wide_foreshore_reach_m,
            wide_sources: &sh.wide_foreshore_sources,
        };
        let road_lift = eo_data::one_ground::on_street(sh.road_lift);
        let mut rings = crate::waterfront::load_pier_rings(&paths.repo_root).expect("pier rings");
        let line_rings = crate::waterfront::load_pier_line_rings(&paths.repo_root, &rings).expect("line rings");
        rings.extend(line_rings);
        let piers = crate::waterfront::plan_piers(&rings, &oracle, &|x, z| elev.sample(x, z), js.sea_level_y, road_lift);
        let (edges, _) = crate::waterfront::classify_edges(&oracle, &|x, z| elev.sample(x, z), js.sea_level_y, &rule, &piers);
        let press = crate::waterfront::ShorePress::new(js.sea_level_y, &edges, &piers);

        let f = Frame::current();
        let probe = pier7_probe_xz();
        let (ring, deck_y) = press.pier_at(probe[0], probe[1]).expect("real Pier 7 ring");

        // 1. Timber deck stays flush (`deck_y + 0.026`, zero 35 cm threshold step) even when
        //    raw unpressed ground returns `deck_y + 0.35 m` across Pier 7's throat.
        set_enabled(true);
        let built = build(&|_, _| deck_y + 0.35, &|_, _| false, Some((ring, deck_y)));
        clear_override();
        let deck = built
            .structures
            .iter()
            .find(|s| s.name == "embarcadero:pier7-deck:wood")
            .expect("pier7 timber deck");
        let max_deck_y = deck
            .mesh
            .positions
            .chunks_exact(3)
            .map(|p| f64::from(p[1]))
            .fold(f64::NEG_INFINITY, f64::max);
        assert!(
            (max_deck_y - (deck_y + 0.026)).abs() < 0.005,
            "Pier 7 timber deck must sit flush at deck_y + 0.026 ({:.3}), got {max_deck_y:.3}",
            deck_y + 0.026
        );

        // 2. Both left and right rough-hewn pink-grey granite entry bench blocks must exist
        //    symmetrically inside Pier 7's real 29-vertex ring at `v = -9.8 m`.
        let (ua, ub) = pier7_u_span_at_v(&f, ring, -9.8).expect("Pier 7 span at v=-9.8");
        let mid_u = 0.5 * (ua + ub);
        for (side, bu) in [("left", ua + 2.45), ("right", ub - 2.45)] {
            let gp = f.uv_world(bu, -9.8);
            assert!(
                crate::waterfront::point_in_ring(ring, gp[0], gp[1]),
                "{side} granite bench block outside Pier 7 ring"
            );
            let rd = crate::waterfront::ring_distance(ring, gp[0], gp[1]);
            assert!(rd >= 1.5, "{side} granite bench block too close to Pier 7 edge: {rd:.2} m");
        }
        let granite = built
            .structures
            .iter()
            .find(|s| s.name == "embarcadero:granite:granite")
            .expect("granite structure");
        let mut left_verts = 0usize;
        let mut right_verts = 0usize;
        for p in granite.mesh.positions.chunks_exact(3) {
            let (u, v) = f.world_to_uv_surv(f64::from(p[0]), f64::from(p[2]));
            if (-12.0..=-7.5).contains(&v) && (-368.0..=-344.0).contains(&u) {
                if u < mid_u - 2.0 {
                    left_verts += 1;
                } else if u > mid_u + 2.0 {
                    right_verts += 1;
                }
            }
        }
        assert!(left_verts >= 24, "missing left Pier 7 granite bench block (verts={left_verts})");
        assert!(right_verts >= 24, "missing right Pier 7 granite bench block (verts={right_verts})");

        // 3. `ShorePress::suppresses_street_ground` suppresses every floating 2 m `ground_overlay`
        //    vertex across Pier 7's throat while leaving the Embarcadero promenade untouched.
        for &(x, z) in &[
            (1996.0, -2296.0), (1998.0, -2296.0), (2000.0, -2296.0),
            (1996.0, -2294.0), (1998.0, -2294.0), (2000.0, -2294.0),
            (1998.0, -2292.0), (2000.0, -2292.0), (1998.0, -2290.0),
        ] {
            let y = elev.ground(x, z);
            assert!(
                press.suppresses_street_ground(x, z, y),
                "Pier 7 throat lattice vertex ({x},{z}) must suppress street ground_overlay"
            );
        }
        for &(label, u, v) in &[
            ("ferry_plaza", 0.0, 22.0),
            ("fmarket", 0.0, 42.0),
            ("median", -220.0, 35.0),
            ("south_prom", 280.0, 6.0),
        ] {
            let pt = f.uv_world(u, v);
            let y = elev.ground(pt[0], pt[1]);
            assert!(
                !press.suppresses_street_ground(pt[0], pt[1], y),
                "promenade site {label} must not suppress street ground_overlay"
            );
        }
        eo_data::groundscale::set_scale(old_gs);
    }
}
