//! Curated, grounded San Francisco street life across five signature corridors:
//! **The Embarcadero**, **Market Street**, **Russian Hill**, **Filbert Steps**,
//! and **Fillmore Street & Geary Boulevard** (underpass, Fillmore Bridge,
//! Muni 22/38 transit stops, and Japantown frontage).
//!
//! Uses only verified Rocketbox MIT avatars, 100STYLE CC-BY-4.0 / Rocketbox
//! motions (including the corridor slope/stair/carry locomotion cycles and
//! Round 4 transit poses with `--no-lounge` fallback), shipped verified
//! handheld props (`public/assets/props/handheld/`), and the shipped
//! skinned French bulldog + catenary leash (`public/assets/animals/`).
//!
//! Architecture matches `dolores_visitors.rs`:
//! - Gated cleanly by `--no-corridor-life` (`eo_agents::corridor_life::enabled()`).
//! - `active_near(focus)` limits placement to the surveyed corridors. Ahead
//!   of a crossing, a worker warms street surfaces along the walking paths.
//! - Every person queries exact walkable deck surfaces (`Decks::top`, covering
//!   Ferry Plaza / quay aprons, `@filbert-steps` `promenade_surfaces` treads
//!   and landings, and elevated Fillmore Street Bridge sidewalks with an
//!   explicit `> 35 m` elevated-deck guard) with fallback to `detail_ground` /
//!   `Ground::y` on street sidewalks.
//! - Every spawn validates building footprint clearance (`StreetWorld::buildings`),
//!   camera near-plane clearance (`EYE_CLEAR_M`), carriageway & Geary expressway
//!   trench exclusion, and existing-crowd separation so zero people clip into
//!   buildings, roadways, or simulated walkers.

use crate::play::resident::{self, world_abi::{WorldInput, WorldSnapshot}};
use eo_agents::corridor_life::{
    SF_CASUAL_AVATARS, SF_COMMUTER_AVATARS, SF_JOGGER_AVATARS, enabled, resolve_avatar_pool,
    slope_pace_factor,
};
use eo_agents::feed::{
    Decks, Ground, LEASH_M, LEASH_RADIUS_M, dog_gait_speeds, leash_instances, leash_points,
};
use eo_agents::library::Library;
use eo_agents::motion::Family;
use eo_agents::{CLIP_IDLE, CLIP_PHONE, CLIP_TALK, GpuAgent};
use eo_sim::output::HeldPropKind;
use glam::{DVec2, Quat, Vec3};

/// Corridor activation centres in 1:1 surveyed metres (scaled by `groundscale::plan`).
const EMBARCADERO_CENTER_RAW: [f64; 2] = [2265.0, -1910.0];
const EMBARCADERO_RADIUS_M: f64 = 440.0;

const MARKET_CENTER_RAW: [f64; 2] = [1940.0, -1590.0];
const MARKET_RADIUS_M: f64 = 520.0;

const RUSSIAN_HILL_CENTER_RAW: [f64; 2] = [25.0, -2610.0];
const RUSSIAN_HILL_RADIUS_M: f64 = 380.0;

const FILBERT_STEPS_CENTER_RAW: [f64; 2] = [1325.0, -2655.0];
const FILBERT_STEPS_RADIUS_M: f64 = 290.0;

// Citywide signature SF neighborhood corridors (strictly clear of Folsom/Castro/Geary bench paths).
const VALENCIA_CENTER_RAW: [f64; 2] = [-185.0, 1890.0];
const VALENCIA_RADIUS_M: f64 = 220.0;

const ALAMO_SQUARE_CENTER_RAW: [f64; 2] = [-1290.0, 175.0];
const ALAMO_SQUARE_RADIUS_M: f64 = 250.0;

const NORTH_BEACH_CENTER_RAW: [f64; 2] = [825.0, -2495.0];
const NORTH_BEACH_RADIUS_M: f64 = 230.0;

const NOB_HILL_CENTER_RAW: [f64; 2] = [620.0, -1515.0];
const NOB_HILL_RADIUS_M: f64 = 220.0;

const UNION_SQUARE_CENTER_RAW: [f64; 2] = [1055.0, -1085.0];
const UNION_SQUARE_RADIUS_M: f64 = 210.0;

const FILLMORE_GEARY_CENTER_RAW: [f64; 2] = [-1191.1, -704.0];
const FILLMORE_GEARY_RADIUS_M: f64 = 280.0;
/// Minimum elevated Fillmore Street Bridge deck height above MSL (1:1 metres).
/// The depressed Geary expressway trench floor underneath sits near `31.8–32.8 m`,
/// while the upper Fillmore Bridge deck sits near `38.1–38.8 m`.
const FILLMORE_BRIDGE_MIN_Y_M: f64 = 35.0;

/// Geary Boulevard depressed expressway trench axis through Fillmore underpass
/// (1:1 surveyed metres: tilted ~-9 deg ENE-WSW, retaining walls + frontage roadways
/// span `|s_south| < 20.5 m` around centerline while outer building-side sidewalks
/// sit at `|s_south| >= 22.8 m`).
const GEARY_AXIS_ORIGIN_RAW: [f64; 2] = [-1191.1, -703.85];
const GEARY_EAST_UNIT: [f64; 2] = [0.98767, -0.15656];
const GEARY_SOUTH_UNIT: [f64; 2] = [0.15656, 0.98767];
const GEARY_TRENCH_HALF_LEN_M: f64 = 165.0;
const GEARY_TRENCH_HALF_WIDTH_M: f64 = 20.5;

/// Surveyed Fillmore Street Bridge elevated sidewalks (1:1 metres, OSM `1392188645` & `1392188646`).
pub const FILLMORE_BRIDGE_WEST_WALK: &[[f64; 2]] = &[[-1202.74, -715.48], [-1198.51, -689.63]];
pub const FILLMORE_BRIDGE_EAST_WALK: &[[f64; 2]] = &[[-1184.84, -718.51], [-1180.88, -693.43]];

/// Surveyed Geary Blvd outer building-side frontage sidewalks & Fillmore St approaches
/// (strictly outside buildings, carriageways, and the depressed Geary expressway trench).
const FG_NW_GEARY_WB_WALK: &[[f64; 2]] = &[[-1206.5, -726.6], [-1255.0, -719.2]];
const FG_NE_GEARY_WB_WALK: &[[f64; 2]] = &[[-1183.0, -730.2], [-1132.0, -738.5]];
const FG_SW_GEARY_EB_WALK: &[[f64; 2]] = &[[-1258.0, -669.5], [-1200.0, -678.5]];
const FG_SE_GEARY_EB_WALK: &[[f64; 2]] = &[[-1175.0, -682.3], [-1100.0, -694.1]];
const FG_NW_FILLMORE_WALK: &[[f64; 2]] = &[[-1205.2, -730.0], [-1211.8, -774.0]];
const FG_NE_FILLMORE_WALK: &[[f64; 2]] = &[[-1187.2, -732.0], [-1191.5, -759.0]];

/// Never place a corridor person inside the camera near plane.
const EYE_CLEAR_M: f64 = 1.85;
/// Minimum horizontal spacing from any already-emitted pedestrian in `out`.
const CROWD_CLEAR_M: f64 = 0.82;

/// Surveyed Ferry Building west-facade corners (`eo-props/src/embarcadero_props.rs`).
const FERRY_NW_RAW: [f64; 2] = [2206.4, -2006.2];
const FERRY_SW_RAW: [f64; 2] = [2325.5, -1844.6];

/// Exact 1:1 surveyed Filbert Steps waypoints (East -> West climb, from `@filbert-steps` #14).
pub const FILBERT_LOWER_CONCRETE: &[[f64; 2]] = &[
    [1412.45, -2659.78],
    [1404.45, -2658.30],
    [1396.06, -2668.99],
    [1393.09, -2668.26],
    [1387.35, -2667.14],
    [1382.28, -2666.23],
    [1378.92, -2665.63],
];

pub const FILBERT_WOODEN_STEPS: &[[f64; 2]] = &[
    [1378.92, -2665.63],
    [1373.91, -2664.65], // Napier Lane junction landing
    [1360.04, -2663.43],
    [1333.00, -2659.14], // Darrell Place junction landing
    [1334.33, -2650.56], // Grace Marchant Garden dogleg landing
    [1322.53, -2648.46],
    [1316.86, -2647.42],
];

pub const FILBERT_UPPER_CONCRETE: &[[f64; 2]] = &[
    [1285.96, -2648.04],
    [1282.80, -2647.53],
    [1271.17, -2645.66],
    [1259.92, -2643.85],
    [1245.05, -2644.43],
    [1232.42, -2634.47],
    [1227.47, -2634.47],
    [1224.28, -2636.00],
    [1210.88, -2628.45],
];

/// Surveyed Market Street brick sidewalk stretches (1:1 metres from `sf-city.json.gz`).
const MARKET_NW_MAIN_FREMONT: &[[f64; 2]] = &[
    [2090.7, -1729.1],
    [2031.0, -1671.7],
    [2015.8, -1657.5],
    [1949.2, -1591.0],
    [1936.2, -1578.4],
    [1871.6, -1514.8],
];

const MARKET_SE_MAIN_FIRST: &[[f64; 2]] = &[
    [2017.1, -1697.5],
    [1940.0, -1621.4],
    [1922.2, -1601.2],
    [1848.7, -1533.5],
];

const MARKET_MID_MONTGOMERY: &[[f64; 2]] = &[
    [1784.0, -1425.5],
    [1690.0, -1332.5],
    [1599.0, -1243.4],
];

/// Surveyed steep Russian Hill sidewalks (1:1 metres from `sf-city.json.gz`).
/// Hyde St Chestnut -> Lombard (~19% uphill heading south).
const HYDE_WEST_LOWER: &[[f64; 2]] = &[[-44.3, -2747.9], [-29.8, -2660.9]];
const HYDE_EAST_LOWER: &[[f64; 2]] = &[[-27.4, -2750.8], [-13.3, -2663.9]];
/// Hyde St Lombard -> Filbert -> Union (Swensen's corner).
const HYDE_EAST_UPPER: &[[f64; 2]] = &[[-10.9, -2646.4], [2.3, -2560.4], [4.8, -2545.4], [19.3, -2458.1]];
const HYDE_WEST_UPPER: &[[f64; 2]] = &[[-27.2, -2645.6], [-12.8, -2560.9], [-11.5, -2542.8], [1.8, -2455.6]];

/// Surveyed Valencia St / Mission sidewalks (`sf-city.json.gz` `sidewalkWays`).
const VALENCIA_WEST: &[[f64; 2]] = &[[-201.3, 1811.3], [-197.4, 1867.9], [-193.0, 1929.2], [-191.4, 1966.4]];
const VALENCIA_EAST: &[[f64; 2]] = &[[-183.0, 1810.0], [-182.2, 1820.2], [-175.8, 1906.0], [-170.3, 1969.9]];
const VALENCIA_19TH: &[[f64; 2]] = &[[-190.1, 1986.6], [-273.9, 1991.3], [-301.7, 1992.9]];

/// Surveyed Alamo Square / Painted Ladies perimeter sidewalks (`sf-city.json.gz` `sidewalkWays`).
const STEINER_PARK_NORTH: &[[f64; 2]] = &[[-1225.0, 66.8], [-1211.1, 151.3]];
const STEINER_LADIES_EAST: &[[f64; 2]] = &[[-1208.7, 63.7], [-1193.9, 147.8]];
const STEINER_PARK_SOUTH: &[[f64; 2]] = &[[-1194.8, 253.8], [-1208.3, 167.4]];
const ALAMO_NORTH_FULTON: &[[f64; 2]] = &[[-1225.9, 66.2], [-1352.4, 85.9]];
const ALAMO_SOUTH_HAYES: &[[f64; 2]] = &[[-1320.9, 274.7], [-1195.5, 254.7]];

/// Surveyed North Beach / Columbus Ave & Washington Square sidewalks (`sf-city.json.gz`).
const COLUMBUS_SW: &[[f64; 2]] = &[[801.5, -2458.7], [886.1, -2385.6]];
const COLUMBUS_NE: &[[f64; 2]] = &[[832.0, -2460.2], [896.8, -2404.0]];
const WASH_SQ_SOUTH: &[[f64; 2]] = &[[813.2, -2478.0], [838.3, -2482.3], [858.1, -2482.9], [888.3, -2488.0]];
const WASH_SQ_NORTH: &[[f64; 2]] = &[[873.9, -2576.2], [816.2, -2566.9], [780.1, -2561.6], [745.9, -2555.7]];

/// Surveyed Nob Hill steep sidewalks (`sf-city.json.gz`: California St & Taylor St).
const CALIFORNIA_SOUTH: &[[f64; 2]] = &[[615.3, -1520.7], [642.5, -1525.1], [672.7, -1530.2], [741.6, -1541.7]];
const CALIFORNIA_NORTH: &[[f64; 2]] = &[[618.1, -1498.3], [745.5, -1518.5]];
const CALIFORNIA_WEST: &[[f64; 2]] = &[[470.2, -1498.3], [567.1, -1513.7], [597.0, -1517.8]];
const TAYLOR_HILL: &[[f64; 2]] = &[[631.9, -1411.7], [618.1, -1498.3]];

/// Surveyed Downtown / Union Square sidewalks (`sf-city.json.gz`: Post, Geary, Powell, Stockton).
const UNION_SQ_POST: &[[f64; 2]] = &[[992.0, -1130.4], [1038.5, -1138.2], [1086.8, -1146.2]];
const UNION_SQ_GEARY: &[[f64; 2]] = &[[1113.0, -1068.4], [1053.5, -1059.8], [992.1, -1050.3]];
const UNION_SQ_POWELL: &[[f64; 2]] = &[[957.5, -1130.2], [972.9, -1043.0]];
const UNION_SQ_STOCKTON: &[[f64; 2]] = &[[1117.5, -1052.3], [1132.0, -963.2]];

#[inline]
fn plan(raw: [f64; 2]) -> [f64; 2] {
    eo_data::groundscale::plan(raw)
}

#[inline]
fn fract(x: f64) -> f64 {
    x - x.floor()
}

#[inline]
fn yaw_toward(dx: f64, dz: f64) -> f32 {
    (dx as f32).atan2(dz as f32)
}

#[inline]
fn within(focus: [f64; 3], center_raw: [f64; 2], radius_m: f64) -> bool {
    let c = plan(center_raw);
    let r = radius_m * eo_data::groundscale::scale().max(0.5);
    (focus[0] - c[0]).hypot(focus[1] - c[1]) <= r
}

// Keep activation, draw order and the walking paths whose surfaces we can
// request in advance together. The cache never decides which people to draw.
struct Corridor {
    centre: [f64; 2],
    radius: f64,
    walks: &'static [&'static [[f64; 2]]],
    append: fn(&Library, &Ground, Option<&Decks>, [f64; 3], f64, &mut Vec<[f32; 2]>, &mut Vec<GpuAgent>),
}

const CORRIDORS: [Corridor; 10] = [
    Corridor {
        centre: EMBARCADERO_CENTER_RAW, radius: EMBARCADERO_RADIUS_M,
        walks: &[&[FERRY_NW_RAW, FERRY_SW_RAW]], append: append_embarcadero,
    },
    Corridor {
        centre: MARKET_CENTER_RAW, radius: MARKET_RADIUS_M,
        walks: &[MARKET_NW_MAIN_FREMONT, MARKET_SE_MAIN_FIRST, MARKET_MID_MONTGOMERY], append: append_market_street,
    },
    Corridor {
        centre: RUSSIAN_HILL_CENTER_RAW, radius: RUSSIAN_HILL_RADIUS_M,
        walks: &[HYDE_WEST_LOWER, HYDE_EAST_LOWER, HYDE_EAST_UPPER, HYDE_WEST_UPPER], append: append_russian_hill,
    },
    Corridor {
        centre: FILBERT_STEPS_CENTER_RAW, radius: FILBERT_STEPS_RADIUS_M,
        walks: &[FILBERT_LOWER_CONCRETE, FILBERT_WOODEN_STEPS, FILBERT_UPPER_CONCRETE], append: append_filbert_steps,
    },
    Corridor {
        centre: VALENCIA_CENTER_RAW, radius: VALENCIA_RADIUS_M,
        walks: &[VALENCIA_WEST, VALENCIA_EAST, VALENCIA_19TH], append: append_valencia,
    },
    Corridor {
        centre: ALAMO_SQUARE_CENTER_RAW, radius: ALAMO_SQUARE_RADIUS_M,
        walks: &[STEINER_PARK_NORTH, STEINER_LADIES_EAST, STEINER_PARK_SOUTH, ALAMO_NORTH_FULTON, ALAMO_SOUTH_HAYES],
        append: append_alamo_square,
    },
    Corridor {
        centre: NORTH_BEACH_CENTER_RAW, radius: NORTH_BEACH_RADIUS_M,
        walks: &[COLUMBUS_SW, COLUMBUS_NE, WASH_SQ_SOUTH, WASH_SQ_NORTH], append: append_north_beach,
    },
    Corridor {
        centre: NOB_HILL_CENTER_RAW, radius: NOB_HILL_RADIUS_M,
        walks: &[CALIFORNIA_SOUTH, CALIFORNIA_NORTH, CALIFORNIA_WEST, TAYLOR_HILL], append: append_nob_hill,
    },
    Corridor {
        centre: UNION_SQUARE_CENTER_RAW, radius: UNION_SQUARE_RADIUS_M,
        walks: &[UNION_SQ_POST, UNION_SQ_GEARY, UNION_SQ_POWELL, UNION_SQ_STOCKTON], append: append_union_square,
    },
    Corridor {
        centre: FILLMORE_GEARY_CENTER_RAW, radius: FILLMORE_GEARY_RADIUS_M,
        walks: &[
            FILLMORE_BRIDGE_WEST_WALK, FILLMORE_BRIDGE_EAST_WALK,
            FG_NW_GEARY_WB_WALK, FG_NE_GEARY_WB_WALK, FG_SW_GEARY_EB_WALK, FG_SE_GEARY_EB_WALK,
            FG_NW_FILLMORE_WALK, FG_NE_FILLMORE_WALK,
        ],
        append: append_fillmore_geary,
    },
];

impl Corridor {
    fn active(&self, focus: [f64; 3]) -> bool {
        within(focus, self.centre, self.radius)
    }

    fn approaching(&self, eye: DVec2, travel: DVec2, turn: Option<DVec2>) -> bool {
        let to = DVec2::from(plan(self.centre)) - eye;
        let r = self.radius * eo_data::groundscale::scale().max(0.5);
        let along = to.dot(travel);
        if along <= 0.0 || to.length_squared() <= r * r {
            return false;
        }
        let nearest = travel * (along / travel.length_squared()).min(1.0);
        to.distance_squared(nearest) <= r * r || turn.is_some_and(|end| to.distance_squared(end) <= r * r)
    }

    fn surfaces(&self) -> eo_street::WarmTiles {
        // Most offsets from a path fit inside a dog's lead. At the Ferry
        // Building the paths fan out on the apron around the facade instead.
        let margin = if self.centre == EMBARCADERO_CENTER_RAW {
            eo_street::STREET_TILE_M * 0.5
        } else {
            // The dog's offset follows the ground plan. The grade probes
            // have fixed reach even when the drawn people are smaller.
            f64::from(LEASH_M) * eo_data::groundscale::scale().max(1.0)
        };
        let mut tiles = eo_street::WarmTiles::default();
        for segment in self.walks.iter().flat_map(|p| p.windows(2)) {
            let a = DVec2::from(plan(segment[0]));
            let b = DVec2::from(plan(segment[1]));
            let lo = a.min(b) - margin;
            let hi = a.max(b) + margin;
            let (x0, z0) = eo_street::tile_key(lo.x, lo.y);
            let (x1, z1) = eo_street::tile_key(hi.x, hi.y);
            for z in z0..=z1 {
                for x in x0..=x1 {
                    if !tiles.surfaces.contains(&(x, z)) {
                        tiles.surfaces.push((x, z));
                    }
                }
            }
        }
        tiles
    }
}

/// Anticipate a crossing without doing a cold street tile solve in the
/// agent pump. The same exact surface lookup still works on a camera cut,
/// a cache eviction, or if the worker has not caught up.
pub struct FootingPrefetch {
    tx: std::sync::mpsc::SyncSender<usize>,
    prediction: WorldSnapshot,
    requested: [Option<std::time::Instant>; CORRIDORS.len()],
}

impl FootingPrefetch {
    pub(crate) fn for_shot(&self) -> Self {
        Self { tx: self.tx.clone(), prediction: WorldSnapshot::default(), requested: [None; CORRIDORS.len()] }
    }

    #[cfg(eo_resident_host)]
    pub(crate) fn exchange_prediction(&mut self, state: WorldSnapshot) -> WorldSnapshot {
        std::mem::replace(&mut self.prediction, state)
    }

    pub fn start(ground: &Ground) -> Option<Self> {
        let Ground::Street(world) = ground else { return None };
        if !enabled() {
            return None;
        }
        let world = std::sync::Arc::downgrade(world);
        let (tx, rx) = std::sync::mpsc::sync_channel::<usize>(1);
        std::thread::Builder::new().name("eo-walk-surfaces".into()).spawn(move || {
            eo_render::hitch::worker_started();
            for i in rx {
                let Some(world) = world.upgrade() else { break };
                world.warm_tiles(&CORRIDORS[i].surfaces(), 2);
            }
        }).ok()?;
        Some(Self { tx, prediction: WorldSnapshot::default(), requested: [None; CORRIDORS.len()] })
    }

    pub fn update(&mut self, focus: [f64; 3], dt: f64) {
        let eye = DVec2::new(focus[0], focus[1]);
        let next = resident::world(&WorldInput {
            state: self.prediction,
            focus: eye.to_array(),
            dt,
            tile_m: eo_street::STREET_TILE_M,
            radius_m: crate::agents::SIM_RADIUS_M,
        });
        self.prediction = next.state;
        if !next.valid {
            return;
        }
        let travel = DVec2::from(next.travel);
        let turn = next.has_turn.then_some(DVec2::from(next.turn));
        for (i, corridor) in CORRIDORS.iter().enumerate() {
            if corridor.approaching(eye, travel, turn)
                && self.requested[i].is_none_or(|t| t.elapsed().as_secs() >= 15)
                && self.tx.try_send(i).is_ok()
            {
                self.requested[i] = Some(std::time::Instant::now());
            }
        }
    }
}

/// Skip street-life work outside the surveyed corridors or under `--no-corridor-life`.
pub fn active_near(focus: [f64; 3]) -> bool {
    enabled() && CORRIDORS.iter().any(|c| c.active(focus))
}

/// True when 1:1 surveyed coordinate `raw` lies inside the depressed Geary Blvd
/// expressway trench, retaining walls, or upper frontage carriageways (strictly
/// excluding non-bridge ground-level pedestrians from the underpass cut).
#[inline]
pub fn in_geary_trench_raw(raw: [f64; 2]) -> bool {
    let dx = raw[0] - GEARY_AXIS_ORIGIN_RAW[0];
    let dz = raw[1] - GEARY_AXIS_ORIGIN_RAW[1];
    let t_east = dx * GEARY_EAST_UNIT[0] + dz * GEARY_EAST_UNIT[1];
    let s_south = dx * GEARY_SOUTH_UNIT[0] + dz * GEARY_SOUTH_UNIT[1];
    t_east.abs() <= GEARY_TRENCH_HALF_LEN_M && s_south.abs() < GEARY_TRENCH_HALF_WIDTH_M
}

/// Convert local Ferry Building `(u, v)` (where `u` runs NW -> SW along the west
/// facade and `v` runs WSW across the promenade apron) to 1:1 surveyed `[x, z]`.
fn ferry_uv_raw(u: f64, v: f64) -> [f64; 2] {
    let dx = FERRY_SW_RAW[0] - FERRY_NW_RAW[0];
    let dz = FERRY_SW_RAW[1] - FERRY_NW_RAW[1];
    let len = dx.hypot(dz).max(1e-6);
    let ux = dx / len;
    let uz = dz / len;
    // Outward WSW normal from west facade into Ferry Plaza / Herb Caen Way.
    let vx = -uz;
    let vz = ux;
    [FERRY_NW_RAW[0] + ux * u + vx * v, FERRY_NW_RAW[1] + uz * u + vz * v]
}

/// Sample a polyline at distance `dist_m` (ping-pong or wrapped) returning `(raw_pos, forward_unit, right_unit)`.
fn sample_polyline(pts: &[[f64; 2]], dist_m: f64, reverse: bool) -> ([f64; 2], [f64; 2], [f64; 2]) {
    let total = polyline_len(pts).max(1e-4);
    let mut s = dist_m.rem_euclid(total);
    if reverse {
        s = total - s;
    }
    let mut acc = 0.0;
    for seg in pts.windows(2) {
        let dx = seg[1][0] - seg[0][0];
        let dz = seg[1][1] - seg[0][1];
        let l = dx.hypot(dz).max(1e-6);
        if acc + l >= s || std::ptr::eq(&seg[1], pts.last().unwrap()) {
            let t = ((s - acc) / l).clamp(0.0, 1.0);
            let p = [seg[0][0] + dx * t, seg[0][1] + dz * t];
            let (fx, fz) = if reverse { (-dx / l, -dz / l) } else { (dx / l, dz / l) };
            // Right-hand side perpendicular when facing `(fx, fz)` in (+X east, +Z south):
            // rotating forward 90 deg clockwise around +Y (down-looking) gives `(-fz, fx)`.
            return (p, [fx, fz], [-fz, fx]);
        }
        acc += l;
    }
    let p = pts[0];
    (p, [1.0, 0.0], [0.0, 1.0])
}

/// Continuous piecewise-constant ping-pong along `pts` with distinct constant
/// forward (`fwd_speed`) and reverse (`rev_speed`) speeds (e.g. slower uphill,
/// brisker downhill). Position and cumulative odometer `travel` are 100%
/// continuous in `time_s` with zero jumps across turnarounds or large timestamps.
fn asymmetric_ping_pong_along(
    pts: &[[f64; 2]],
    fwd_speed: f64,
    rev_speed: f64,
    time_s: f64,
    seed_frac: f64,
    margin_m: f64,
) -> ([f64; 2], [f64; 2], [f64; 2], f64, f64, bool) {
    let total = polyline_len(pts).max(2.0);
    let span = (total - 2.0 * margin_m).max(1.0);
    let vf = fwd_speed.max(0.20);
    let vr = rev_speed.max(0.20);
    let t_fwd = span / vf;
    let t_rev = span / vr;
    let period = t_fwd + t_rev;
    let total_t = time_s + seed_frac * period;
    let cycles = (total_t / period).floor();
    let t_cyc = total_t - cycles * period;
    let (s, travel, cur_speed, rev) = if t_cyc <= t_fwd {
        let d = t_cyc * vf;
        (margin_m + d, cycles * (2.0 * span) + d, vf, false)
    } else {
        let d = (t_cyc - t_fwd) * vr;
        (margin_m + (span - d).clamp(0.0, span), cycles * (2.0 * span) + span + d, vr, true)
    };
    let (p, fwd, right) = sample_polyline(pts, if rev { total - s } else { s }, rev);
    (p, fwd, right, travel, cur_speed, rev)
}

/// Ping-pong distance along a bounded polyline of length `total` (leaving `margin` m at ends).
fn ping_pong_along(pts: &[[f64; 2]], speed_m_s: f64, time_s: f64, seed_frac: f64, margin_m: f64) -> ([f64; 2], [f64; 2], [f64; 2], f64, bool) {
    let (p, fwd, right, travel, _, rev) = asymmetric_ping_pong_along(pts, speed_m_s, speed_m_s, time_s, seed_frac, margin_m);
    (p, fwd, right, travel, rev)
}

fn polyline_len(pts: &[[f64; 2]]) -> f64 {
    pts.windows(2).map(|w| (w[1][0] - w[0][0]).hypot(w[1][1] - w[0][1])).sum()
}

/// Sample an elevated walkable deck surface (`Decks::support`) at `(wx, wz)`,
/// returning `None` if no deck covers `(wx, wz)` (so elevated-stairway standing
/// actors never fall back to raw terrain underneath stairs or boardwalks).
#[inline]
fn deck_surface_y(ground: &Ground, decks: Option<&Decks>, wx: f64, wz: f64) -> Option<f64> {
    let d = decks?;
    let paved_street = matches!(ground, Ground::Street(sw) if sw.paved_at(wx, wz).is_some());
    let base = if paved_street {
        ground.y(wx, wz)
    } else {
        eo_data::detail_ground::height(wx, wz).unwrap_or_else(|| ground.y(wx, wz))
    };
    d.support(wx, wz, base + 14.0).filter(|&top| top >= base - 1.5)
}

/// Exact drawn ground/deck height at `(wx, wz)`, matching `eo_agents::feed::walker_y_parts`:
/// - On paved streets (`StreetWorld::paved_at`), reads `ground.y(wx, wz)` directly so
///   terrain relief patches never undercut drawn sidewalks; on unpaved ground, falls back
///   to `detail_ground::height` -> `ground.y`.
/// - Always queries walkable `decks` (`Decks::support`): uses a `base + 14.0 m` ceiling
///   when `prefer_deck` is true (elevated Filbert Steps piers & Embarcadero quay aprons),
///   and a tight `base + 1.5 m` ceiling on streets so walkers ground cleanly on Muni
///   boarding islands and stepped Russian Hill sidewalk stair flights without snapping
///   to overhead viaducts or roofs.
#[inline]
fn surface_y(ground: &Ground, decks: Option<&Decks>, wx: f64, wz: f64, prefer_deck: bool) -> f64 {
    if prefer_deck {
        if let Some(top) = deck_surface_y(ground, decks, wx, wz) {
            return top;
        }
    }
    let paved_street = matches!(ground, Ground::Street(sw) if sw.paved_at(wx, wz).is_some());
    let base = if paved_street {
        ground.y(wx, wz)
    } else {
        eo_data::detail_ground::height(wx, wz).unwrap_or_else(|| ground.y(wx, wz))
    };
    if !prefer_deck {
        if let Some(d) = decks {
            if let Some(top) = d.support(wx, wz, base + 1.5) {
                return base.max(top);
            }
        }
    }
    base
}

/// Check that `(wx, wz)` clears camera near-plane, building footprints, and existing people.
fn spot_is_clear(
    ground: &Ground,
    focus: [f64; 3],
    wx: f64,
    wz: f64,
    existing_people: &[[f32; 2]],
    min_crowd_sep: f64,
) -> bool {
    if (wx - focus[0]).hypot(wz - focus[1]) < EYE_CLEAR_M {
        return false;
    }
    if let Ground::Street(sw) = ground {
        if sw.buildings.contains(wx, wz) {
            return false;
        }
    }
    let sep2 = (min_crowd_sep * min_crowd_sep) as f32;
    let (fx, fz) = (wx as f32, wz as f32);
    !existing_people.iter().any(|p| {
        let dx = p[0] - fx;
        let dz = p[1] - fz;
        dx * dx + dz * dz < sep2
    })
}

/// Choose a baked walk style index by name, falling back cleanly if absent.
fn style_or(lib: &Library, names: &[&str]) -> usize {
    let mo = &lib.meta.motion;
    for &n in names {
        if let Some(i) = mo.style_index(n) {
            return i;
        }
    }
    0
}

/// Prefer PR #127 Vicon 120 Hz HOLD NPC archetypes (`--npc-hero-gait`) when cooked,
/// falling back cleanly to legacy 100STYLE names when `--no-npc-hero-gait` is set.
fn style_prefer_vicon(lib: &Library, vicon: &[&str], legacy: &[&str]) -> usize {
    let mo = &lib.meta.motion;
    if mo.npc_hero_gait {
        for &n in vicon {
            if let Some(i) = mo.style_index(n) {
                return i;
            }
        }
    }
    style_or(lib, legacy)
}

/// Pick a standing or seated `(clip_slot, clip_phase)` for `family` with graceful
/// fallback when `--no-lounge` disables transit/seated/lean motion clips.
fn standing_pose(lib: &Library, fam: Family, key: &str, time_s: f64, phase_off: f64) -> (u32, f32) {
    let mo = &lib.meta.motion;
    if let Some(res) = mo.sample_loop(fam, key, time_s, phase_off) {
        return res;
    }
    let fallbacks: &[Family] = match fam {
        Family::Photo | Family::Point => &[Family::Idle],
        Family::PhoneBrowse => &[Family::Text, Family::Wait, Family::Idle],
        Family::SitBench => &[Family::Wait, Family::Idle],
        Family::SitBenchPhone => &[Family::SitBench, Family::Text, Family::Wait, Family::Idle],
        Family::LeanWall => &[Family::Wait, Family::Idle],
        Family::Call => &[Family::Text, Family::Wait, Family::Idle],
        Family::Talk => &[Family::Talk, Family::Idle],
        Family::Listen => &[Family::Listen, Family::Idle],
        Family::Wait => &[Family::Wait, Family::Idle],
        _ => &[Family::Idle],
    };
    for &fb in fallbacks {
        if let Some(res) = mo.sample_loop(fb, key, time_s, phase_off) {
            return res;
        }
    }
    let slot = match fam {
        Family::Talk | Family::Listen => CLIP_TALK,
        Family::Call | Family::Text | Family::PhoneBrowse | Family::SitBenchPhone => CLIP_PHONE,
        _ => CLIP_IDLE,
    };
    let secs = lib.meta.clip_seconds[slot as usize].max(0.1) as f64;
    (slot, fract(time_s / secs + phase_off) as f32)
}

/// Deterministic natural height variation around the avatar's real-stature scale (`±3.5%`).
fn person_scale(lib: &Library, pool_idx: usize, key: &str) -> f32 {
    let shape = eo_sim::rng::keyed_random(key, "corridor-height") * 2.0 - 1.0;
    ((1.0 + 0.035 * shape) * lib.meta.person_scale(pool_idx)) as f32
}

/// Emit a moving corridor pedestrian (with optional handheld prop) into `out` and `placed`.
#[allow(clippy::too_many_arguments)]
/// The wardrobe's outfit for the person `key` (the generated cast draws its
/// clothes from `color`; without one they are the bare white base cloth).
pub(crate) fn clothes(lib: &Library, key: &str) -> u32 {
    lib.generator.map_or(u32::MAX, |g| g.park((eo_sim::rng::keyed_random(key, "clothes") * 262_143.0) as usize))
}

fn emit_walker(
    lib: &Library,
    ground: &Ground,
    decks: Option<&Decks>,
    focus: [f64; 3],
    pool: &[(usize, u32)],
    slot: usize,
    key: &str,
    raw_pos: [f64; 2],
    yaw: f32,
    speed_m_s: f64,
    travel_m: f64,
    style_idx: usize,
    prop: Option<HeldPropKind>,
    prefer_deck: bool,
    min_sep: f64,
    placed: &mut Vec<[f32; 2]>,
    out: &mut Vec<GpuAgent>,
) -> Option<usize> {
    if pool.is_empty() {
        return None;
    }
    let [wx, wz] = plan(raw_pos);
    if !spot_is_clear(ground, focus, wx, wz, placed, min_sep) {
        return None;
    }
    let wy = surface_y(ground, decks, wx, wz, prefer_deck);
    let (pool_idx, model) = pool[slot % pool.len()];
    let scale = person_scale(lib, pool_idx, key);
    let mo = &lib.meta.motion;
    let stride = (mo.walk_of(pool_idx, style_idx)[0] as f64 * scale as f64).max(0.35);
    let phase_off = eo_sim::rng::keyed_random(key, "corridor-phase");
    let phase = fract(travel_m / stride + phase_off);
    let anim = mo.walk_anim(style_idx, phase);
    let (clip, clip_phase) = standing_pose(lib, Family::Idle, key, 0.0, phase_off);
    let idx = out.len();
    let person = GpuAgent {
        pos: [wx as f32, wy as f32, wz as f32],
        model,
        rot: Quat::from_rotation_y(yaw).to_array(),
        color: clothes(lib, key),
        flags: 0,
        anim,
        // Keep `steer: 0.0` (never `1.0`, which `agents_common.wgsl` decodes as explicit
        // `ww = clamp(steer - 1.0, 0, 1) = 0.0` standing idle while `sky_velocity.wgsl`
        // evaluates `smoothstep(0.15, 0.60, speed) = 1.0`!). All corridor walkers move at
        // `>= 0.62 m/s`, so both current and previous pose stay 100% gait-active and
        // velocity-coherent with zero TAA/motion-blur smear.
        steer: 0.0,
        speed: speed_m_s as f32,
        scale,
        clip_phase,
        clip,
    };
    out.push(person);
    placed.push([wx as f32, wz as f32]);
    if let Some(kind) = prop {
        if let Some(prop_agent) = eo_agents::props::emit_handheld_prop(lib, &person, kind, None, wy as f32) {
            out.push(prop_agent);
        }
    }
    Some(idx)
}

/// Emit a stationary corridor pedestrian (waiting, chatting, taking a photo, admiring views)
/// with optional socketed handheld prop.
#[allow(clippy::too_many_arguments)]
fn emit_standing(
    lib: &Library,
    ground: &Ground,
    decks: Option<&Decks>,
    focus: [f64; 3],
    pool: &[(usize, u32)],
    slot: usize,
    key: &str,
    raw_pos: [f64; 2],
    yaw: f32,
    family: Family,
    time_s: f64,
    prop: Option<HeldPropKind>,
    prefer_deck: bool,
    min_sep: f64,
    placed: &mut Vec<[f32; 2]>,
    out: &mut Vec<GpuAgent>,
) -> Option<usize> {
    if pool.is_empty() {
        return None;
    }
    let [wx, wz] = plan(raw_pos);
    if !spot_is_clear(ground, focus, wx, wz, placed, min_sep) {
        return None;
    }
    let wy = surface_y(ground, decks, wx, wz, prefer_deck);
    let (pool_idx, model) = pool[slot % pool.len()];
    let scale = person_scale(lib, pool_idx, key);
    let phase_off = eo_sim::rng::keyed_random(key, "corridor-stand-phase");
    let (clip, clip_phase) = standing_pose(lib, family, key, time_s, phase_off);
    let idx = out.len();
    let person = GpuAgent {
        pos: [wx as f32, wy as f32, wz as f32],
        model,
        rot: Quat::from_rotation_y(yaw).to_array(),
        color: clothes(lib, key),
        flags: 0,
        anim: 0.0,
        steer: 0.0,
        speed: 0.0,
        scale,
        clip_phase,
        clip,
    };
    out.push(person);
    placed.push([wx as f32, wz as f32]);
    if let Some(kind) = prop {
        let prop_agent = if kind == HeldPropKind::Phone && family.holds_phone() {
            eo_agents::feed::person_held_phone_instance(lib, &person, family)
                .or_else(|| eo_agents::props::emit_handheld_prop(lib, &person, kind, None, wy as f32))
        } else {
            eo_agents::props::emit_handheld_prop(lib, &person, kind, None, wy as f32)
        };
        if let Some(prop_agent) = prop_agent {
            out.push(prop_agent);
        }
    }
    Some(idx)
}

/// Pick a clear position for a leashed dog beside/ahead of its owner, strictly
/// verifying camera near-plane clearance, zero building-footprint overlap, and
/// (on street sidewalks) zero carriageway intrusion.
fn clear_dog_pos(
    ground: &Ground,
    focus: [f64; 3],
    owner_raw: [f64; 2],
    fwd: [f64; 2],
    right: [f64; 2],
    lateral_m: f64,
    prefer_deck: bool,
) -> Option<[f64; 2]> {
    let candidates = [
        [owner_raw[0] + fwd[0] * 0.90 + right[0] * lateral_m, owner_raw[1] + fwd[1] * 0.90 + right[1] * lateral_m],
        [owner_raw[0] + fwd[0] * 0.90 - right[0] * lateral_m, owner_raw[1] + fwd[1] * 0.90 - right[1] * lateral_m],
        [owner_raw[0] + fwd[0] * 0.96, owner_raw[1] + fwd[1] * 0.96],
    ];
    for cand in candidates {
        let [wx, wz] = plan(cand);
        if (wx - focus[0]).hypot(wz - focus[1]) < EYE_CLEAR_M {
            continue;
        }
        if let Ground::Street(sw) = ground {
            if sw.buildings.contains(wx, wz) {
                continue;
            }
            if !prefer_deck && matches!(sw.paved_layer_at(wx, wz), Some(eo_street::Layer::Carriageway)) {
                continue;
            }
        }
        return Some(cand);
    }
    None
}

/// `color`'s outfit (the shader reads `!color`: wardrobe.wgsl `dress_cloth`)
/// with its trousers dark blue (bits 8..10: 2) and its shoes the darkest
/// (bits 15..19: 0), whose sole is pale.
fn in_jeans(color: u32) -> u32 {
    let code = (!color & 0x00ff_ffff & !(7 << 8 | 31 << 15)) | 2 << 8;
    !code
}

#[cfg(test)]
#[test]
fn the_staged_walker_wears_jeans_and_dark_shoes() {
    for color in [0u32, 0xff12_3456, 0xffff_ffff] {
        let code = !in_jeans(color) & 0x00ff_ffff;
        assert_eq!(((code >> 8) & 7, (code >> 15) & 31, code & 0xff), (2, 0, !color & 0xff));
    }
}

/// (a clip's `dog_walk`) One walker with a leashed bulldog, `speed` m/s from
/// `from` toward `to` (surveyed x, z), `t` seconds after the clip starts.
pub(crate) fn dog_walk(lib: &Library, ground: &Ground, decks: Option<&Decks>, focus: [f64; 3], (from, to, speed): ([f64; 2], [f64; 2], f64), t: f64, out: &mut Vec<GpuAgent>) {
    let (dx, dz) = (to[0] - from[0], to[1] - from[1]);
    let len = dx.hypot(dz).max(0.01);
    let fwd = [dx / len, dz / len];
    let travel = (speed * t).min(len);
    let pos = [from[0] + fwd[0] * travel, from[1] + fwd[1] * travel];
    let casual = crate::dolores_visitors::casual_pool(lib);
    let yaw = yaw_toward(fwd[0], fwd[1]);
    let style = lib.meta.motion.style_index("Neutral").unwrap_or(0);
    let moving = if travel < len { speed } else { 0.0 };
    let mut placed = Vec::new();
    if let Some(owner) = emit_walker(lib, ground, decks, focus, &casual, 0, "clip-dogwalker", pos, yaw, moving, travel, style, None, false, 0.0, &mut placed, out) {
        // the staged walker is seen close: dark blue jeans and dark running shoes
        out[owner].color = in_jeans(out[owner].color);
        emit_leashed_dog(lib, ground, decks, focus, owner, pos, fwd, [-fwd[1], fwd[0]], 0.56, yaw, moving, travel, false, out);
    }
}

/// Emit a skinned French bulldog trotting beside its owner on an 8-segment catenary leash.
#[allow(clippy::too_many_arguments)]
fn emit_leashed_dog(
    lib: &Library,
    ground: &Ground,
    decks: Option<&Decks>,
    focus: [f64; 3],
    owner_idx: usize,
    owner_raw: [f64; 2],
    fwd: [f64; 2],
    right: [f64; 2],
    lateral_m: f64,
    dog_yaw: f32,
    speed_m_s: f64,
    travel_m: f64,
    prefer_deck: bool,
    out: &mut Vec<GpuAgent>,
) {
    let Some(dog_raw_pos) = clear_dog_pos(ground, focus, owner_raw, fwd, right, lateral_m, prefer_deck) else { return };
    let [dx, dz] = plan(dog_raw_pos);
    let dy = surface_y(ground, decks, dx, dz, prefer_deck);
    // Pitch dog subtly along local slope so all four paws stay planted on hills.
    let (sy, cy) = (dog_yaw as f64).sin_cos();
    let y_front = surface_y(ground, decks, dx + 0.25 * sy, dz + 0.25 * cy, prefer_deck);
    let y_back = surface_y(ground, decks, dx - 0.25 * sy, dz - 0.25 * cy, prefer_deck);
    let pitch = (((y_front - y_back) / 0.50).atan() as f32).clamp(-0.35, 0.35);
    let dog_rot = (Quat::from_rotation_y(dog_yaw) * Quat::from_rotation_x(-pitch)).normalize();
    let dog_pos = Vec3::new(dx as f32, dy as f32, dz as f32);

    append_leashed_dog(lib, owner_idx, dog_pos, dog_rot, speed_m_s, travel_m, travel_m, out);
}

pub(super) fn append_leashed_dog(
    lib: &Library, owner_idx: usize, dog_pos: Vec3, dog_rot: Quat,
    speed_m_s: f64, travel_m: f64, idle_clock: f64, out: &mut Vec<GpuAgent>,
) {
    let Some(dog) = lib.creature(eo_agents::creatures::BULLDOG.name) else { return };
    let scale = dog.game_scale * eo_data::groundscale::people() as f32;
    let walk_idx = dog.find("Walk").unwrap_or(0);
    let run_idx = dog.find("Run").unwrap_or(walk_idx);
    let idle_idx = dog.find("Idle").unwrap_or(0);
    let (run_above, _) = dog_gait_speeds(&dog.loops[walk_idx], &dog.loops[run_idx], scale);
    let active_lp = if speed_m_s as f32 > run_above { run_idx } else { walk_idx };
    let stride = (dog.loops[active_lp].stride_m * scale).max(0.20) as f64;
    let anim = dog.phase(active_lp, fract(travel_m / stride), true);
    let idle_clip = dog.loops[idle_idx].slot;
    let idle_phase = dog.phase(idle_idx, fract(idle_clock * 0.15), true);
    let walk_weight = if speed_m_s > 0.08 { 1.0f32 } else { 0.0f32 };
    out.push(GpuAgent {
        pos: dog_pos.to_array(),
        model: dog.model,
        rot: dog_rot.to_array(),
        color: 0xffffffff,
        flags: 0,
        anim,
        steer: walk_weight,
        speed: speed_m_s as f32,
        scale,
        clip_phase: idle_phase,
        clip: idle_clip,
    });

    // Attach 8-segment catenary leash from owner's right hand to dog's collar socket.
    let Some(leash_model) = lib.meta.leash_model else { return };
    let owner = out[owner_idx];
    let hand = eo_agents::rig::right_hand(lib, &owner)
        .map(|(w, f, n, _)| w + f * (0.055 * owner.scale) + n * (0.022 * owner.scale))
        .unwrap_or_else(|| {
            let r = Quat::from_array(owner.rot);
            Vec3::from(owner.pos) + r * Vec3::new(-0.24 * owner.scale, 0.86 * owner.scale, 0.10 * owner.scale)
        });
    let collar_local = dog
        .collar_at(anim, idle_clip, idle_phase, walk_weight)
        .unwrap_or(Vec3::new(0.0, 0.32, 0.22));
    let collar = dog_pos + dog_rot * (collar_local * scale);
    let floor = dog_pos.y.min(owner.pos[1]) + 0.02;
    let pts = leash_points(hand, collar, LEASH_M * eo_data::groundscale::people() as f32, floor);
    leash_instances(leash_model, &pts, LEASH_RADIUS_M, 0, out);
}

// ------------------------------------------------------------------ Corridor 1: The Embarcadero

fn append_embarcadero(
    lib: &Library,
    ground: &Ground,
    decks: Option<&Decks>,
    focus: [f64; 3],
    time_s: f64,
    placed: &mut Vec<[f32; 2]>,
    out: &mut Vec<GpuAgent>,
) {
    let joggers = resolve_avatar_pool(lib, SF_JOGGER_AVATARS);
    let casual = resolve_avatar_pool(lib, SF_CASUAL_AVATARS);
    let jog_a = style_prefer_vicon(lib, &["HoldRunEasyJog", "HoldRunTempoJog"], &["NeutralJog", "ProudJog", "Rushed"]);
    let jog_b = style_prefer_vicon(lib, &["HoldRunTempoJog", "HoldRunEasyJog"], &["ProudJog", "NeutralJog", "Rushed"]);
    let walk_stroll = style_prefer_vicon(lib, &["HoldWalkStroll", "HoldWalkEveryday"], &["Neutral"]);
    let walk_everyday = style_prefer_vicon(lib, &["HoldWalkEveryday", "HoldWalkConfident"], &["Proud", "Neutral"]);
    let walk_coffee = style_or(lib, &["CarryCoffeeRight", "HoldWalkEveryday", "Neutral"]);
    let walk_phone = style_or(lib, &["OnPhoneRight", "OnPhoneLeft", "HoldWalkEveryday", "Neutral"]);
    let walk_pockets = style_or(lib, &["HandsInPockets", "HoldWalkStroll", "Neutral"]);

    // 1. Waterfront joggers running along the wide Ferry Plaza / Herb Caen Way promenade:
    //    Ferry Building central pavilion (u=78..121 m) projects to v=8.9 m and Ribbon of Light
    //    occupies v=12.0..14.6 m, so full-length lanes run strictly in v=10.0..11.3 m (inner
    //    promenade) and v=15.8..19.5 m (outer Ferry Plaza / Herb Caen Way).
    let jogger_lanes: [(f64, f64, f64, f64, bool, usize); 5] = [
        (10.2, -20.0, 235.0, 2.85, false, jog_a),
        (11.1, -15.0, 240.0, 2.65, true, jog_a),
        (16.2, -10.0, 225.0, 3.05, false, jog_b),
        (18.0, 10.0, 215.0, 2.72, true, jog_a),
        (10.6, 128.0, 245.0, 2.95, false, jog_b), // south-wing promenade tempo jog
    ];
    for (i, &(v_lane, u0, u1, speed, rev_init, style)) in jogger_lanes.iter().enumerate() {
        let pts = [ferry_uv_raw(u0, v_lane), ferry_uv_raw(u1, v_lane)];
        let seed_f = fract(0.13 + i as f64 * 0.21 + if rev_init { 0.5 } else { 0.0 });
        let (pos, fwd, _, travel, _) = ping_pong_along(&pts, speed, time_s, seed_f, 3.0);
        let key = format!("emb-jogger-{i}");
        emit_walker(
            lib, ground, decks, focus, &joggers, i, &key, pos,
            yaw_toward(fwd[0], fwd[1]), speed, travel, style, None, true, CROWD_CLEAR_M, placed, out,
        );
    }

    // 2. Couples walking side-by-side along the sunlit Ferry Building promenade (0.76 m abreast),
    //    strictly clear of the central pavilion (v <= 8.9 m) and Ribbon of Light (v = 12.0..14.6 m).
    let couple_defs: [(f64, f64, f64, f64, f64); 3] = [
        (10.6, 25.0, 195.0, 1.14, 0.18),
        (16.8, 15.0, 195.0, 1.18, 0.62),
        (7.4, 128.0, 235.0, 1.08, 0.84), // south wing promenade (clear of central pavilion u <= 121.2 m)
    ];
    for (ci, &(v_mid, u0, u1, speed, seed_f)) in couple_defs.iter().enumerate() {
        let pts = [ferry_uv_raw(u0, v_mid), ferry_uv_raw(u1, v_mid)];
        let (center, fwd, right, travel, _) = ping_pong_along(&pts, speed, time_s, seed_f, 3.0);
        let yaw = yaw_toward(fwd[0], fwd[1]);
        for side in [-1.0f64, 1.0f64] {
            let raw = [center[0] + right[0] * (side * 0.39), center[1] + right[1] * (side * 0.39)];
            let slot = ci * 2 + if side < 0.0 { 0 } else { 1 };
            let key = format!("emb-couple-{ci}-{}", if side < 0.0 { "a" } else { "b" });
            let (st, prop) = if ci == 0 && side > 0.0 {
                (walk_coffee, Some(HeldPropKind::CoffeeCup))
            } else if side < 0.0 {
                (walk_stroll, None)
            } else {
                (walk_everyday, None)
            };
            // Allow couples to stay 0.72 m abreast while still avoiding unrelated crowd overlap.
            emit_walker(
                lib, ground, decks, focus, &casual, slot, &key, raw,
                yaw, speed, travel, st, prop, true, 0.62, placed, out,
            );
        }
    }

    // 3. Casual strollers & solo promenade walkers (coffee, phone, hands-in-pockets variety).
    let strollers: [(f64, f64, f64, f64, f64, usize, Option<HeldPropKind>); 4] = [
        (10.8, 60.0, 185.0, 1.24, 0.08, walk_coffee, Some(HeldPropKind::CoffeeCup)),
        (11.3, 20.0, 225.0, 1.32, 0.44, walk_phone, Some(HeldPropKind::Phone)),
        (6.8, 130.0, 235.0, 1.16, 0.71, walk_pockets, None), // south wing promenade
        (17.5, 65.0, 145.0, 1.22, 0.33, walk_everyday, None), // Harry Bridges Plaza forecourt
    ];
    for (i, &(v_lane, u0, u1, speed, seed_f, st, prop)) in strollers.iter().enumerate() {
        let pts = [ferry_uv_raw(u0, v_lane), ferry_uv_raw(u1, v_lane)];
        let (pos, fwd, _, travel, _) = ping_pong_along(&pts, speed, time_s, seed_f, 2.0);
        let key = format!("emb-stroller-{i}");
        emit_walker(
            lib, ground, decks, focus, &casual, 8 + i, &key, pos,
            yaw_toward(fwd[0], fwd[1]), speed, travel, st, prop, true, CROWD_CLEAR_M, placed, out,
        );
    }

    // 4. Dog walkers with skinned French bulldogs on catenary leashes along Ferry Plaza!
    let dog_walks: [(f64, f64, f64, f64, f64); 2] = [
        (10.5, 15.0, 175.0, 1.08, 0.27),
        (17.2, 95.0, 215.0, 1.04, 0.76),
    ];
    for (di, &(v_lane, u0, u1, speed, seed_f)) in dog_walks.iter().enumerate() {
        let pts = [ferry_uv_raw(u0, v_lane), ferry_uv_raw(u1, v_lane)];
        let (pos, fwd, right, travel, _) = ping_pong_along(&pts, speed, time_s, seed_f, 3.0);
        let yaw = yaw_toward(fwd[0], fwd[1]);
        let key = format!("emb-dogwalker-{di}");
        if let Some(owner_idx) = emit_walker(
            lib, ground, decks, focus, &casual, 14 + di, &key, pos,
            yaw, speed, travel, walk_stroll, None, true, CROWD_CLEAR_M, placed, out,
        ) {
            emit_leashed_dog(lib, ground, decks, focus, owner_idx, pos, fwd, right, 0.56, yaw, speed, travel, true, out);
        }
    }

    // 5. Tourists paused admiring the Ferry Building clock tower & Bay views (photos, pointing, chatting).
    let ferry_tower = ferry_uv_raw(100.0, -8.0);
    let tourists: [(f64, f64, [f64; 2], Family, Option<HeldPropKind>); 6] = [
        // Photographer facing the Ferry Building central pavilion & clock tower
        (104.0, 18.2, ferry_tower, Family::Photo, Some(HeldPropKind::Phone)),
        // Companion beside photographer pointing up at the clock tower
        (106.2, 18.8, ferry_tower, Family::Point, None),
        // Tourist pair chatting on the sunlit plaza apron south of pavilion (u > 125 m)
        (130.0, 8.4, ferry_uv_raw(131.6, 8.8), Family::Talk, Some(HeldPropKind::CoffeeCup)),
        (131.6, 8.8, ferry_uv_raw(130.0, 8.4), Family::Listen, None),
        // Visitor pausing near north arcade checking phone / map (u < 74 m)
        (68.0, 8.6, ferry_tower, Family::PhoneBrowse, Some(HeldPropKind::Phone)),
        // Tourist taking photo near south Ferry Plaza forecourt
        (178.0, 10.4, ferry_tower, Family::Photo, Some(HeldPropKind::Phone)),
    ];
    for (ti, &(u, v, look_raw, fam, prop)) in tourists.iter().enumerate() {
        let raw = ferry_uv_raw(u, v);
        let yaw = yaw_toward(look_raw[0] - raw[0], look_raw[1] - raw[1]);
        let key = format!("emb-tourist-{ti}");
        emit_standing(
            lib, ground, decks, focus, &casual, 18 + ti, &key, raw,
            yaw, fam, time_s, prop, true, CROWD_CLEAR_M, placed, out,
        );
    }

    // 6. (`--ferry-interior`) Living Ferry Building Marketplace interior life: working shop vendors
    //    behind 1F artisan counters, gourmet bakery shoppers, cozy Parisian bistro café patrons,
    //    and 2F historic Grand Nave mezzanine visitors (zero cost / zero actors when OFF).
    if eo_landmarks::features::ferry_interior()
        && let Some(deck_ref) = decks
    {
        append_ferry_interior_life(lib, ground, deck_ref, focus, time_s, placed, out);
    }
}

/// Emit a grounded stationary person inside the walkable Ferry Building Great Nave (`1F` or `2F`),
/// querying exact `WALK_DECK_1F` support (`base_y + 0.012 m`) without rejecting the Ferry Building's
/// exterior footprint polygon.
#[allow(clippy::too_many_arguments)]
fn emit_ferry_interior_person(
    lib: &Library,
    ground: &Ground,
    decks: &Decks,
    focus: [f64; 3],
    pool: &[(usize, u32)],
    slot: usize,
    key: &str,
    u_s: f64,
    v_s: f64,
    look_u_s: f64,
    look_v_s: f64,
    level_2f: bool,
    family: Family,
    time_s: f64,
    prop: Option<HeldPropKind>,
    min_sep: f64,
    placed: &mut Vec<[f32; 2]>,
    out: &mut Vec<GpuAgent>,
) {
    if pool.is_empty() {
        return;
    }
    let s = eo_data::groundscale::scale();
    let [wx, wz] = eo_props::embarcadero_props::ferry_xz(u_s * s, v_s * s);
    let [lx, lz] = eo_props::embarcadero_props::ferry_xz(look_u_s * s, look_v_s * s);
    if (wx - focus[0]).hypot(wz - focus[1]) < EYE_CLEAR_M {
        return;
    }
    // Check horizontal spacing only among same-level actors for 1F vs 2F, or general spacing against `placed`.
    let sep2 = (min_sep * min_sep) as f32;
    let (fx, fz) = (wx as f32, wz as f32);
    if !level_2f
        && placed.iter().any(|p| {
            let dx = p[0] - fx;
            let dz = p[1] - fz;
            dx * dx + dz * dz < sep2
        })
    {
        return;
    }
    // Query exact 1F Great Nave walkable deck (`WALK_DECK_1F = base_y + 0.012 m`, covering
    // `v in [-26.2, -16.8]`). Clamp the sample `v` into the central concourse band so behind-the-counter
    // shop vendors (`v = -14.55 / -28.45`) and outer 2F portico visitors still resolve exact flat
    // Ferry Building slab elevation when `ferry_interior` is loaded, and skip cleanly when absent.
    let [sx, sz] = eo_props::embarcadero_props::ferry_xz(u_s * s, v_s.clamp(-25.8, -17.2) * s);
    let base_g = ground.y(sx, sz);
    let Some(y_deck_1f) = decks.support(sx, sz, base_g + 2.5).filter(|&top| top >= base_g - 1.5) else {
        return;
    };
    // Exact floor elevation: 1F polished concrete sits at `base_y + 0.020 m` (+0.008 above walk deck);
    // 2F Venetian marble mosaic sits at `base_y + 5.200 m` (+5.188 above walk deck).
    let wy = if level_2f { y_deck_1f + 5.188 } else { y_deck_1f + 0.008 };
    let yaw = yaw_toward(lx - wx, lz - wz);
    let (pool_idx, model) = pool[slot % pool.len()];
    let scale = person_scale(lib, pool_idx, key);
    let phase_off = eo_sim::rng::keyed_random(key, "ferry-int-phase");
    let (clip, clip_phase) = standing_pose(lib, family, key, time_s, phase_off);
    let person = GpuAgent {
        pos: [wx as f32, wy as f32, wz as f32],
        model,
        rot: Quat::from_rotation_y(yaw).to_array(),
        color: clothes(lib, key),
        flags: 0,
        anim: 0.0,
        steer: 0.0,
        speed: 0.0,
        scale,
        clip_phase,
        clip,
    };
    out.push(person);
    if !level_2f {
        placed.push([fx, fz]);
    }
    if let Some(kind) = prop
        && let Some(prop_agent) = eo_agents::props::emit_handheld_prop(lib, &person, kind, None, wy as f32)
    {
        out.push(prop_agent);
    }
}

/// Curated living interior life for the San Francisco Ferry Building Marketplace (`--ferry-interior`,
/// Sheet A-02): working vendors behind 1F artisan counters, gourmet pastry/espresso hosts & browsers,
/// Parisian bistro café patrons, florists beside wheeled flower carts, and 2F mosaic mezzanine visitors.
fn append_ferry_interior_life(
    lib: &Library,
    ground: &Ground,
    decks: &Decks,
    focus: [f64; 3],
    time_s: f64,
    placed: &mut Vec<[f32; 2]>,
    out: &mut Vec<GpuAgent>,
) {
    let casual = resolve_avatar_pool(lib, SF_CASUAL_AVATARS);
    let commuters = resolve_avatar_pool(lib, SF_COMMUTER_AVATARS);
    let bay_u = eo_props::embarcadero_props::market_stall_bay_u;

    // 1. 12 Working Shop Vendors behind open procedural 1F counters, 4K stall side passes & carved open-back NE Info Kiosk
    //    (standing squarely inside the behind-counter/side-pass workspaces facing out into the nave).
    let vendors: [(&str, f64, f64, f64, f64, Family, Option<HeldPropKind>); 12] = [
        // West procedural counters (facing East `-v` into Great Nave)
        ("vendor-w1-bakery",   bay_u(1),  -14.55, bay_u(1),  -21.50, Family::Talk, None),
        ("vendor-w5-wine",     bay_u(5),  -13.35, bay_u(5),  -21.50, Family::Idle, None),
        ("vendor-w9-grill",    bay_u(9),  -14.55, bay_u(9),  -21.50, Family::Wait, None),
        ("vendor-w18-coffee",  bay_u(18), -14.55, bay_u(18), -21.50, Family::Talk, Some(HeldPropKind::CoffeeCup)),
        ("vendor-w22-oyster",  bay_u(22), -14.55, bay_u(22), -21.50, Family::Idle, None),
        // East procedural counters & Bay 3/17 stall side-passes (facing West `+v` into Great Nave)
        ("vendor-e1-coffee",   bay_u(1),  -28.45, bay_u(1),  -21.50, Family::Talk, Some(HeldPropKind::CoffeeCup)),
        ("vendor-e3-barista",  bay_u(3) + 2.15, -26.45, bay_u(3) + 0.4, -21.50, Family::Talk, Some(HeldPropKind::CoffeeCup)),
        ("vendor-e4-grill",    bay_u(4),  -28.45, bay_u(4),  -21.50, Family::Wait, None),
        ("vendor-e8-wine",     bay_u(8),  -29.65, bay_u(8),  -21.50, Family::Idle, None),
        ("vendor-e17-host",    bay_u(17) - 2.15, -26.45, bay_u(17), -21.50, Family::Talk, Some(HeldPropKind::GroceryBag)),
        ("vendor-e18-pantry",  bay_u(18), -28.45, bay_u(18), -21.50, Family::Talk, None),
        // NE Central Crossing Info / Espresso Kiosk attendant in crisp light shirt right behind the front marble counter!
        ("vendor-crossing-info", 91.20, -30.55, 93.80, -26.00, Family::Talk, Some(HeldPropKind::CoffeeCup)),
    ];
    let vendor_slots: [usize; 12] = [0, 3, 4, 7, 10, 12, 13, 15, 17, 19, 21, 9];
    for (vi, &(key, u, v, lu, lv, fam, prop)) in vendors.iter().enumerate() {
        let pool = if vi % 2 == 0 { &commuters } else { &casual };
        emit_ferry_interior_person(
            lib, ground, decks, focus, pool, vendor_slots[vi], key, u, v, lu, lv, false, fam, time_s, prop, 0.55, placed, out,
        );
    }

    // 2. 4K Gourmet Counter & Wheeled Flower-Cart Hosts + Browsing Shoppers (hero foregrounds in
    //    `hero4`, `interior-gourmet-bistro-vendors`, `interior1` & `interior3` — TWO active baristas
    //    standing directly inside the open behind-counter corridor `v = -16.18` of BOTH West Bay 7
    //    [`hero4` / `A7`-`A8` foreground!] AND West Bay 3, plus East Bay 6 & Bay 2 baristas!).
    let gourmet_life: [(&str, f64, f64, f64, f64, Family, Option<HeldPropKind>, bool, usize); 13] = [
        // West Bay 7 (`A7`-`A8`, `hero4` & `interior-gourmet-bistro-vendors` HERO foreground!): TWO active baristas!
        ("gourmet-w7-barista-a", bay_u(7) - 0.32, -16.18, bay_u(7) - 0.30, -18.50, Family::Talk, Some(HeldPropKind::CoffeeCup), true, 1),
        ("gourmet-w7-barista-b", bay_u(7) + 0.85, -16.18, bay_u(7) + 0.55, -18.50, Family::Idle, Some(HeldPropKind::CoffeeCup), false, 9),
        ("gourmet-w7-shop",      bay_u(7) + 0.35, -17.88, bay_u(7),        -16.45, Family::Talk, Some(HeldPropKind::GroceryBag), false, 10),
        // East Bay 6 (opposite Bay 7 across the nave!): active barista behind counter + shopper
        ("gourmet-e6-barista",   bay_u(6) + 0.25, -26.82, bay_u(6) + 0.25, -24.50, Family::Talk, Some(HeldPropKind::CoffeeCup), true, 3),
        ("gourmet-e6-shop",      bay_u(6) - 0.25, -25.12, bay_u(6),        -26.55, Family::Wait, Some(HeldPropKind::CoffeeCup), false, 11),
        // West Bay 3 (`ferryGourmetCounter-v1.glb`): TWO active baristas + shoppers
        ("gourmet-w3-barista-a", bay_u(3) - 0.30, -16.18, bay_u(3) - 0.30, -18.50, Family::Talk, Some(HeldPropKind::CoffeeCup), true, 2),
        ("gourmet-w3-barista-b", bay_u(3) + 0.85, -16.18, bay_u(3) + 0.55, -18.50, Family::Idle, Some(HeldPropKind::CoffeeCup), true, 4),
        ("gourmet-w3-shop-a",    bay_u(3) - 0.85, -17.88, bay_u(3) - 0.4,  -16.45, Family::Point, Some(HeldPropKind::CoffeeCup), false, 2),
        ("gourmet-w3-shop-b",    bay_u(3) + 0.45, -17.96, bay_u(3) + 0.2,  -16.45, Family::Talk, Some(HeldPropKind::GroceryBag), false, 5),
        // East Bay 2 (`ferryGourmetCounter-v1.glb`): active behind-counter vendor + shopper
        ("gourmet-e2-barista",   bay_u(2) + 0.25, -26.82, bay_u(2) + 0.25, -24.50, Family::Talk, Some(HeldPropKind::CoffeeCup), true, 6),
        ("gourmet-e2-shop",      bay_u(2) - 0.30, -25.12, bay_u(2),        -26.55, Family::Idle, Some(HeldPropKind::CoffeeCup), false, 7),
        // Bay 10 Wheeled Artisan Flower Carts (`West bay 10` & `East bay 10`)
        ("flower-w10-browse", 81.95, -17.85, 81.95, -16.12, Family::Photo, Some(HeldPropKind::Phone), false, 14),
        ("flower-e10-browse", 80.90, -25.15, 80.90, -26.88, Family::Idle, Some(HeldPropKind::GroceryBag), false, 19),
    ];
    for &(key, u, v, lu, lv, fam, prop, use_commuter, slot) in &gourmet_life {
        let pool = if use_commuter { &commuters } else { &casual };
        emit_ferry_interior_person(
            lib, ground, decks, focus, pool, slot, key, u, v, lu, lv, false, fam, time_s, prop, 0.58, placed, out,
        );
    }

    // 3. Cozy Parisian Bistro Café Patrons, 2 family stroller parents & foreground Central Crossing shoppers
    //    (strictly clear of bistro table footprints and clear of the `v = -19.25..-23.75` walking lanes!).
    let bistro_patrons: [(&str, f64, f64, f64, f64, Family, Option<HeldPropKind>, usize); 11] = [
        // Beside West Bay 1 bistro set (`u = 15.65 ± 0.86`)
        ("bistro-w1-a", bay_u(1) + 1.42, -17.95, bay_u(1) + 2.26, -17.95, Family::Talk, Some(HeldPropKind::CoffeeCup), 3),
        ("bistro-w1-b", bay_u(1) + 2.26, -17.95, bay_u(1) + 1.42, -17.95, Family::Listen, None, 8),
        // Beside East Bay 4 bistro set (`u = 37.76 ± 0.86`)
        ("bistro-e4-a", bay_u(4) + 1.42, -25.05, bay_u(4) + 2.26, -25.05, Family::Talk, Some(HeldPropKind::CoffeeCup), 9),
        ("bistro-e4-b", bay_u(4) + 2.26, -25.05, bay_u(4) + 1.42, -25.05, Family::Listen, Some(HeldPropKind::CoffeeCup), 13),
        // Beside West Bay 5 & West Bay 18 bistro sets
        ("bistro-w5-solo",  bay_u(5) + 1.45,  -17.95, bay_u(5),  -17.95, Family::PhoneBrowse, Some(HeldPropKind::CoffeeCup), 18),
        ("bistro-w18-solo", bay_u(18) + 1.45, -17.95, bay_u(18), -17.95, Family::Idle, Some(HeldPropKind::CoffeeCup), 21),
        // Parents standing cleanly behind the handles of the 2 sculpted 1F nave family strollers!
        ("stroller-parent-south", 137.98, -25.86, 132.00, -25.86, Family::Idle, Some(HeldPropKind::CoffeeCup), 6),
        ("stroller-parent-north",  33.35, -25.84,  38.00, -25.84, Family::Idle, Some(HeldPropKind::CoffeeCup), 15),
        // Warm foreground Central Crossing visitors (`r14_04`, animating the wide concourse & SE Market Showcase!)
        ("crossing-chat-a",   96.40, -19.60,  97.60, -19.80, Family::Talk, Some(HeldPropKind::CoffeeCup), 20),
        ("crossing-chat-b",   97.60, -19.80,  96.40, -19.60, Family::Listen, Some(HeldPropKind::GroceryBag), 23),
        ("crossing-market-v", 110.80, -34.20, 111.50, -37.20, Family::Point, Some(HeldPropKind::CoffeeCup), 25),
    ];
    for &(key, u, v, lu, lv, fam, prop, slot) in &bistro_patrons {
        emit_ferry_interior_person(
            lib, ground, decks, focus, &casual, slot, key, u, v, lu, lv, false, fam, time_s, prop, 0.58, placed, out,
        );
    }

    // 4. 2F Historic Grand Nave Mezzanine Visitors (`y = base_y + 5.20 m`, `interior4` & `interior5`):
    //    admiring the 4K California Great Seal from its clean perimeter (`r > 3.6 m`), overlooking the
    //    sunlit 1F light well over the glass balustrade, and chatting beside the South communal oak table.
    let mezz_visitors: [(&str, f64, f64, f64, f64, Family, Option<HeldPropKind>, usize); 6] = [
        ("mezz-seal-photo-a", 103.85, -19.15, 100.40, -21.50, Family::Photo, Some(HeldPropKind::Phone), 0),
        ("mezz-seal-photo-b", 104.25, -20.25, 100.40, -21.50, Family::Point, None, 5),
        ("mezz-south-rail",   113.75, -21.50, 125.00, -21.50, Family::Idle, Some(HeldPropKind::CoffeeCup), 8),
        ("mezz-oak-chat-a",   108.35, -20.45, 108.35, -21.75, Family::Talk, Some(HeldPropKind::CoffeeCup), 11),
        ("mezz-oak-chat-b",   108.35, -21.75, 108.35, -20.45, Family::Listen, None, 14),
        ("mezz-east-portico", 99.60,  -26.85, 100.40, -21.50, Family::Idle, None, 19),
    ];
    for (mi, &(key, u, v, lu, lv, fam, prop, slot)) in mezz_visitors.iter().enumerate() {
        let pool = if mi % 2 == 0 { &casual } else { &commuters };
        emit_ferry_interior_person(
            lib, ground, decks, focus, pool, slot, key, u, v, lu, lv, true, fam, time_s, prop, 0.62, placed, out,
        );
    }
}

// ------------------------------------------------------------------ Corridor 2: Market Street

fn append_market_street(
    lib: &Library,
    ground: &Ground,
    decks: Option<&Decks>,
    focus: [f64; 3],
    time_s: f64,
    placed: &mut Vec<[f32; 2]>,
    out: &mut Vec<GpuAgent>,
) {
    let commuters = resolve_avatar_pool(lib, SF_COMMUTER_AVATARS);
    let walk_rushed = style_prefer_vicon(lib, &["HoldWalkBrisk", "HoldWalkConfident"], &["Rushed", "Proud", "Neutral"]);
    let walk_proud = style_prefer_vicon(lib, &["HoldWalkConfident", "HoldWalkEveryday"], &["Proud", "Neutral"]);
    let walk_neutral = style_prefer_vicon(lib, &["HoldWalkEveryday", "HoldWalkStroll"], &["Neutral"]);
    let walk_bag = style_or(lib, &["CarryBagRight", "HoldWalkEveryday", "Neutral"]);
    let walk_coffee = style_or(lib, &["CarryCoffeeRight", "HoldWalkEveryday", "Neutral"]);
    let walk_phone_r = style_or(lib, &["OnPhoneRight", "OnPhoneLeft", "HoldWalkEveryday", "Neutral"]);

    // 1. Brisk commuters with varied stride speeds (1.32-1.66 m/s) along wide Market St brick sidewalks.
    struct CommuterSpec {
        path: &'static [[f64; 2]],
        lateral_m: f64,
        speed: f64,
        seed_f: f64,
        style: usize,
        prop: Option<HeldPropKind>,
    }
    let specs = [
        CommuterSpec { path: MARKET_NW_MAIN_FREMONT, lateral_m: -0.9, speed: 1.62, seed_f: 0.06, style: walk_rushed, prop: None },
        CommuterSpec { path: MARKET_NW_MAIN_FREMONT, lateral_m: 0.8, speed: 1.44, seed_f: 0.24, style: walk_bag, prop: Some(HeldPropKind::Briefcase) },
        CommuterSpec { path: MARKET_NW_MAIN_FREMONT, lateral_m: -0.3, speed: 1.38, seed_f: 0.42, style: walk_coffee, prop: Some(HeldPropKind::CoffeeCup) },
        CommuterSpec { path: MARKET_NW_MAIN_FREMONT, lateral_m: 1.1, speed: 1.54, seed_f: 0.63, style: walk_phone_r, prop: Some(HeldPropKind::Phone) },
        CommuterSpec { path: MARKET_NW_MAIN_FREMONT, lateral_m: -0.6, speed: 1.48, seed_f: 0.81, style: walk_bag, prop: Some(HeldPropKind::GroceryBag) },
        CommuterSpec { path: MARKET_SE_MAIN_FIRST, lateral_m: 0.7, speed: 1.58, seed_f: 0.14, style: walk_rushed, prop: None },
        CommuterSpec { path: MARKET_SE_MAIN_FIRST, lateral_m: -0.8, speed: 1.36, seed_f: 0.37, style: walk_coffee, prop: Some(HeldPropKind::CoffeeCup) },
        CommuterSpec { path: MARKET_SE_MAIN_FIRST, lateral_m: 0.2, speed: 1.46, seed_f: 0.68, style: walk_bag, prop: Some(HeldPropKind::Briefcase) },
        CommuterSpec { path: MARKET_MID_MONTGOMERY, lateral_m: 0.6, speed: 1.52, seed_f: 0.22, style: walk_proud, prop: None },
        CommuterSpec { path: MARKET_MID_MONTGOMERY, lateral_m: -0.7, speed: 1.40, seed_f: 0.73, style: walk_bag, prop: Some(HeldPropKind::Briefcase) },
    ];
    for (i, sp) in specs.iter().enumerate() {
        let (pos, fwd, right, travel, _) = ping_pong_along(sp.path, sp.speed, time_s, sp.seed_f, 4.0);
        let raw = [pos[0] + right[0] * sp.lateral_m, pos[1] + right[1] * sp.lateral_m];
        let key = format!("mkt-commuter-{i}");
        emit_walker(
            lib, ground, decks, focus, &commuters, i, &key, raw,
            yaw_toward(fwd[0], fwd[1]), sp.speed, travel, sp.style, sp.prop, false, CROWD_CLEAR_M, placed, out,
        );
    }

    // 2. Crosswalk corner waiters, Muni shelter / boarding-area waiters, and phone/coffee pauses.
    //    Positioned cleanly on surveyed Market St sidewalk corners (clear of subway stairwell openings).
    let waiters: [([f64; 2], [f64; 2], Family, Option<HeldPropKind>); 8] = [
        // Main & Market NW corner waiting to cross Market
        ([2025.5, -1666.8], [2017.1, -1697.5], Family::Wait, Some(HeldPropKind::CoffeeCup)),
        ([2023.4, -1664.9], [2017.1, -1697.5], Family::PhoneBrowse, Some(HeldPropKind::Phone)),
        // Fremont & Market NW corner waiting & chatting
        ([1947.0, -1589.2], [1940.0, -1621.4], Family::Wait, Some(HeldPropKind::Briefcase)),
        ([1944.6, -1586.8], [1940.0, -1621.4], Family::Call, Some(HeldPropKind::Phone)),
        // Fremont & Market SE sidewalk commuter pair talking
        ([1956.0, -1637.5], [1957.3, -1638.7], Family::Talk, Some(HeldPropKind::CoffeeCup)),
        ([1957.3, -1638.7], [1956.0, -1637.5], Family::Listen, Some(HeldPropKind::GroceryBag)),
        // 1st & Market NW commuter pair checking phone / talking
        ([1885.5, -1528.8], [1886.9, -1530.1], Family::Talk, None),
        ([1886.9, -1530.1], [1885.5, -1528.8], Family::Listen, Some(HeldPropKind::Briefcase)),
    ];
    for (wi, &(raw, look_raw, fam, prop)) in waiters.iter().enumerate() {
        let yaw = yaw_toward(look_raw[0] - raw[0], look_raw[1] - raw[1]);
        let key = format!("mkt-waiter-{wi}");
        emit_standing(
            lib, ground, decks, focus, &commuters, 11 + wi, &key, raw,
            yaw, fam, time_s, prop, false, CROWD_CLEAR_M, placed, out,
        );
    }

    // 3. One Market St lunch-walk pair walking side-by-side SW along Main -> Fremont.
    let (center, fwd, right, travel, _) = ping_pong_along(MARKET_NW_MAIN_FREMONT, 1.26, time_s, 0.51, 5.0);
    let yaw = yaw_toward(fwd[0], fwd[1]);
    for (si, side) in [-1.0f64, 1.0f64].into_iter().enumerate() {
        let raw = [center[0] + right[0] * (side * 0.40), center[1] + right[1] * (side * 0.40)];
        let key = format!("mkt-pair-{si}");
        let (st, prop) = if si == 0 { (walk_coffee, Some(HeldPropKind::CoffeeCup)) } else { (walk_neutral, None) };
        emit_walker(
            lib, ground, decks, focus, &commuters, 20 + si, &key, raw,
            yaw, 1.26, travel, st, prop, false, 0.62, placed, out,
        );
    }
}

// ------------------------------------------------------------------ Corridor 3: Russian Hill

fn append_russian_hill(
    lib: &Library,
    ground: &Ground,
    decks: Option<&Decks>,
    focus: [f64; 3],
    time_s: f64,
    placed: &mut Vec<[f32; 2]>,
    out: &mut Vec<GpuAgent>,
) {
    let casual = resolve_avatar_pool(lib, SF_CASUAL_AVATARS);
    let uphill_st = style_or(lib, &["UphillWalk", "Neutral"]);
    let downhill_st = style_or(lib, &["DownhillWalk", "Neutral"]);
    let flat_st = style_prefer_vicon(lib, &["HoldWalkEveryday", "HoldWalkStroll"], &["Neutral"]);

    // Helper: emit a hill walker with continuous piecewise-constant uphill/downhill
    // half-cycle durations (zero teleportation across turnarounds or grade changes)
    // and local grade-gated UphillWalk / DownhillWalk / Neutral posture selection.
    let mut emit_hill_walker = |slot: usize, key: &str, pts: &[[f64; 2]], base_speed: f64, seed_f: f64, prop: Option<HeldPropKind>, with_dog: bool| {
        let total = polyline_len(pts).max(1.0);
        let [x0, z0] = plan(*pts.first().unwrap());
        let [x1, z1] = plan(*pts.last().unwrap());
        let avg_grade = ((surface_y(ground, decks, x1, z1, false) - surface_y(ground, decks, x0, z0, false)) / total) as f32;
        let fwd_speed = base_speed * slope_pace_factor(avg_grade) as f64;
        let rev_speed = base_speed * slope_pace_factor(-avg_grade) as f64;
        let (pos, fwd, right, travel, cur_speed, _) =
            asymmetric_ping_pong_along(pts, fwd_speed, rev_speed, time_s, seed_f, 4.0);
        let [wx, wz] = plan(pos);
        let y_ahead = surface_y(ground, decks, wx + 0.75 * fwd[0], wz + 0.75 * fwd[1], false);
        let y_behind = surface_y(ground, decks, wx - 0.75 * fwd[0], wz - 0.75 * fwd[1], false);
        let local_grade = ((y_ahead - y_behind) / 1.50) as f32;
        let st = if local_grade >= 0.08 {
            uphill_st
        } else if local_grade <= -0.08 {
            downhill_st
        } else {
            flat_st
        };
        let yaw = yaw_toward(fwd[0], fwd[1]);
        if let Some(owner_idx) = emit_walker(
            lib, ground, decks, focus, &casual, slot, key, pos,
            yaw, cur_speed, travel, st, prop, false, CROWD_CLEAR_M, placed, out,
        ) {
            if with_dog {
                emit_leashed_dog(lib, ground, decks, focus, owner_idx, pos, fwd, right, 0.42, yaw, cur_speed, travel, false, out);
            }
        }
    };

    // 1. Steep Hyde St Chestnut -> Lombard block (~19% grade!): climbers & descenders on both sidewalks.
    emit_hill_walker(0, "rh-hyde-w-up-0", HYDE_WEST_LOWER, 1.24, 0.14, Some(HeldPropKind::GroceryBag), false);
    emit_hill_walker(1, "rh-hyde-w-dn-0", HYDE_WEST_LOWER, 1.26, 0.68, None, false);
    emit_hill_walker(2, "rh-hyde-e-up-0", HYDE_EAST_LOWER, 1.18, 0.22, Some(HeldPropKind::CoffeeCup), false);
    emit_hill_walker(3, "rh-hyde-e-dn-0", HYDE_EAST_LOWER, 1.22, 0.78, None, false);
    // Dog walker climbing steep Hyde St sidewalk!
    emit_hill_walker(4, "rh-hyde-dog-0", HYDE_EAST_LOWER, 1.12, 0.36, None, true);

    // 2. Hyde St Lombard -> Filbert -> Union (Swensen's corner / Powell-Hyde cable car hill).
    emit_hill_walker(5, "rh-hyde-upper-e-0", HYDE_EAST_UPPER, 1.24, 0.11, None, false);
    emit_hill_walker(6, "rh-hyde-upper-e-1", HYDE_EAST_UPPER, 1.22, 0.56, Some(HeldPropKind::CoffeeCup), false);
    emit_hill_walker(7, "rh-hyde-upper-w-0", HYDE_WEST_UPPER, 1.26, 0.29, Some(HeldPropKind::GroceryBag), false);
    emit_hill_walker(8, "rh-hyde-upper-w-1", HYDE_WEST_UPPER, 1.20, 0.79, None, false);

    // 3. Tourists & locals paused at Hyde & Lombard crest (admiring/photographing the crooked street & Bay)
    //    and Hyde & Union (Swensen's / cable car corner).
    let hill_spots: [([f64; 2], [f64; 2], Family, Option<HeldPropKind>); 6] = [
        // Hyde & Lombard SE crest corner photographing east down Lombard crooked street
        ([-13.3, -2662.5], [124.3, -2677.9], Family::Photo, Some(HeldPropKind::Phone)),
        // Companion admiring view beside photographer
        ([-11.8, -2663.6], [124.3, -2677.9], Family::Point, None),
        // Hyde & Lombard NW corner catching breath after climbing 19% Hyde hill
        ([-29.2, -2659.8], [-13.3, -2662.5], Family::Wait, Some(HeldPropKind::CoffeeCup)),
        // Hyde & Filbert local checking phone at corner
        ([4.6, -2546.8], [-11.5, -2542.8], Family::PhoneBrowse, Some(HeldPropKind::Phone)),
        // Hyde & Union (Swensen's corner) neighbors chatting
        ([18.4, -2462.0], [17.1, -2461.1], Family::Talk, None),
        ([17.1, -2461.1], [18.4, -2462.0], Family::Listen, Some(HeldPropKind::CoffeeCup)),
    ];
    for (si, &(raw, look_raw, fam, prop)) in hill_spots.iter().enumerate() {
        let yaw = yaw_toward(look_raw[0] - raw[0], look_raw[1] - raw[1]);
        let key = format!("rh-spot-{si}");
        emit_standing(
            lib, ground, decks, focus, &casual, 11 + si, &key, raw,
            yaw, fam, time_s, prop, false, CROWD_CLEAR_M, placed, out,
        );
    }
}

// ------------------------------------------------------------------ Corridor 4: Filbert Steps

/// Standing garden-view admirers, photographers, and breath-catchers on Filbert Steps.
/// Every coordinate sits strictly inside its surveyed `filbert_steps.rs` deck polygon
/// (`>= 0.75 m` inside deck half-width and `>= 1.5 m` past Napier/Darrell start trims),
/// keeping stair stringers and railing drop-offs completely clear.
const FILBERT_LANDINGS: [([f64; 2], [f64; 2], Family, Option<HeldPropKind>); 6] = [
    // Open Napier Lane elevated wooden boardwalk (2.56 m past trimmed start, 3.57 m north of Filbert stringer)
    ([1372.60, -2668.12], [1365.0, -2673.0], Family::Photo, Some(HeldPropKind::Phone)),
    // Open Darrell Place terraced walkway (1.58 m past trimmed start, 3.20 m north of Filbert stringer)
    ([1332.43, -2662.29], [1345.0, -2655.0], Family::Point, None),
    // Couple paused cleanly inside the wide Grace Marchant Garden wooden dogleg landing
    ([1333.96, -2655.07], [1334.14, -2653.87], Family::Talk, Some(HeldPropKind::CoffeeCup)),
    ([1334.14, -2653.87], [1333.96, -2655.07], Family::Listen, None),
    // Upper flat concrete landing catching breath & enjoying the hill view
    ([1229.95, -2634.47], [1285.9, -2648.0], Family::Wait, Some(HeldPropKind::CoffeeCup)),
    // Upper overlook taking a photo east toward the Bay
    ([1214.63, -2630.56], [1380.0, -2665.0], Family::Photo, Some(HeldPropKind::Phone)),
];

/// Minimum sampled grade along a Filbert Steps segment to play baked `±38%` stair
/// cycles; shallower landings (e.g. Grace Marchant Garden dogleg, Napier/Darrell
/// landings) smoothly use flat `Neutral` walking so neither foot hovers or sinks.
const STAIR_CYCLE_GRADE_MIN: f32 = 0.14;

/// Vertical tread-nosing clearance (metres) applied strictly on steep surveyed
/// stair decks (`|local_grade| >= STAIR_CYCLE_GRADE_MIN` with `decks.is_some()`),
/// preventing the leading sneaker toe of `StairClimb` / `StairDescend` cycles from
/// dipping 2–3 cm into discrete plank nosings while keeping flat landings at 0.0 m.
#[inline]
fn stair_tread_clearance_m(local_grade: f32, has_decks: bool) -> f64 {
    if has_decks && local_grade.abs() >= STAIR_CYCLE_GRADE_MIN {
        0.032
    } else {
        0.0
    }
}

#[inline]
fn select_stair_style(local_grade: f32, climb_st: usize, descend_st: usize, flat_st: usize) -> usize {
    if local_grade >= STAIR_CYCLE_GRADE_MIN {
        climb_st
    } else if local_grade <= -STAIR_CYCLE_GRADE_MIN {
        descend_st
    } else {
        flat_st
    }
}

fn append_filbert_steps(
    lib: &Library,
    ground: &Ground,
    decks: Option<&Decks>,
    focus: [f64; 3],
    time_s: f64,
    placed: &mut Vec<[f32; 2]>,
    out: &mut Vec<GpuAgent>,
) {
    let casual = resolve_avatar_pool(lib, SF_CASUAL_AVATARS);
    let climb_st = style_or(lib, &["StairClimb", "UphillWalk", "Neutral"]);
    let descend_st = style_or(lib, &["StairDescend", "DownhillWalk", "Neutral"]);
    let flat_st = style_prefer_vicon(lib, &["HoldWalkStroll", "HoldWalkEveryday"], &["Neutral"]);

    // Helper for climbing/descending one Filbert Steps flight along exact `@filbert-steps` #14 waypoints.
    // Right-hand side offset (`+0.34 m`) lets ascending & descending walkers pass naturally on the 1.85-2.10 m treads,
    // and local grade gating switches to flat `Neutral` walk across level landings!
    let mut emit_stair_walker = |slot: usize, key: &str, pts: &[[f64; 2]], speed: f64, seed_f: f64, prop: Option<HeldPropKind>| {
        let (pos, fwd, right, travel, _) = ping_pong_along(pts, speed, time_s, seed_f, 1.5);
        let lat = 0.34; // Keep right along travel direction so climbers and descenders share stairs cleanly.
        let raw = [pos[0] + right[0] * lat, pos[1] + right[1] * lat];
        let [wx, wz] = plan(raw);
        let y_ahead = surface_y(ground, decks, wx + 0.60 * fwd[0], wz + 0.60 * fwd[1], true);
        let y_behind = surface_y(ground, decks, wx - 0.60 * fwd[0], wz - 0.60 * fwd[1], true);
        let local_grade = ((y_ahead - y_behind) / 1.20) as f32;
        let st = select_stair_style(local_grade, climb_st, descend_st, flat_st);
        let yaw = yaw_toward(fwd[0], fwd[1]);
        let y_clear = stair_tread_clearance_m(local_grade, decks.is_some()) as f32;
        if let Some(person_idx) = emit_walker(
            lib, ground, decks, focus, &casual, slot, key, raw,
            yaw, speed, travel, st, prop, true, 0.72, placed, out,
        ) {
            if y_clear > 0.0 {
                // Keep walker + any socketed handheld prop aligned above wooden/concrete tread nosings.
                for a in &mut out[person_idx..] {
                    a.pos[1] += y_clear;
                }
            }
        }
    };

    // 1. Wooden plank stairs through Grace Marchant Garden (iconic center section: 5 active climbers/descenders).
    emit_stair_walker(17, "fs-wood-0", FILBERT_WOODEN_STEPS, 0.64, 0.08, None); // red-jacket accent like Napier ref!
    emit_stair_walker(0, "fs-wood-1", FILBERT_WOODEN_STEPS, 0.68, 0.28, Some(HeldPropKind::CoffeeCup));
    emit_stair_walker(2, "fs-wood-2", FILBERT_WOODEN_STEPS, 0.72, 0.56, None);
    emit_stair_walker(5, "fs-wood-3", FILBERT_WOODEN_STEPS, 0.62, 0.77, None);
    emit_stair_walker(8, "fs-wood-4", FILBERT_WOODEN_STEPS, 0.70, 0.91, None);

    // 2. Lower concrete steps from Sansome Street bluff base (2 climbers/descenders).
    emit_stair_walker(3, "fs-lower-0", FILBERT_LOWER_CONCRETE, 0.62, 0.19, None);
    emit_stair_walker(6, "fs-lower-1", FILBERT_LOWER_CONCRETE, 0.68, 0.71, None);

    // 3. Upper concrete steps (Montgomery -> Telegraph Hill Blvd / Coit Tower: 3 climbers/descenders).
    emit_stair_walker(9, "fs-upper-0", FILBERT_UPPER_CONCRETE, 0.65, 0.14, None);
    emit_stair_walker(11, "fs-upper-1", FILBERT_UPPER_CONCRETE, 0.70, 0.48, Some(HeldPropKind::CoffeeCup));
    emit_stair_walker(13, "fs-upper-2", FILBERT_UPPER_CONCRETE, 0.66, 0.83, None);

    // 4. Garden-view admirers, photographers, and breath-catchers paused on open
    //    boardwalks and wide landings (Napier Lane, Darrell Place, Grace Marchant
    //    Garden dogleg, and upper concrete overlook).
    //    When walkable decks are loaded, strictly require `Decks::support` so
    //    no standing actor ever falls back to raw terrain under elevated stairs.
    for (li, &(raw, look_raw, fam, prop)) in FILBERT_LANDINGS.iter().enumerate() {
        let [wx, wz] = plan(raw);
        if decks.is_some() && deck_surface_y(ground, decks, wx, wz).is_none() {
            continue;
        }
        let yaw = yaw_toward(look_raw[0] - raw[0], look_raw[1] - raw[1]);
        let key = format!("fs-landing-{li}");
        emit_standing(
            lib, ground, decks, focus, &casual, 18 + li, &key, raw,
            yaw, fam, time_s, prop, true, 0.70, placed, out,
        );
    }
}

// ------------------------------------------------------------------ Corridor 5: Valencia / Mission

fn append_valencia(
    lib: &Library,
    ground: &Ground,
    decks: Option<&Decks>,
    focus: [f64; 3],
    time_s: f64,
    placed: &mut Vec<[f32; 2]>,
    out: &mut Vec<GpuAgent>,
) {
    let casual = resolve_avatar_pool(lib, SF_CASUAL_AVATARS);
    let joggers = resolve_avatar_pool(lib, SF_JOGGER_AVATARS);
    let jog_easy = style_prefer_vicon(lib, &["HoldRunEasyJog", "HoldRunTempoJog"], &["Jog", "Neutral"]);
    let walk_stroll = style_prefer_vicon(lib, &["HoldWalkStroll", "HoldWalkEveryday"], &["Neutral"]);
    let walk_everyday = style_prefer_vicon(lib, &["HoldWalkEveryday", "HoldWalkConfident"], &["Neutral"]);
    let walk_coffee = style_or(lib, &["CarryCoffeeRight", "HoldWalkEveryday", "Neutral"]);
    let walk_bag = style_or(lib, &["CarryBagRight", "HoldWalkEveryday", "Neutral"]);
    let walk_phone = style_or(lib, &["OnPhoneRight", "OnPhoneLeft", "HoldWalkEveryday", "Neutral"]);

    // 1. Morning/afternoon Mission jogger on Valencia west sidewalk.
    let (jpos, jfwd, _, jtrav, _) = ping_pong_along(VALENCIA_WEST, 2.38, time_s, 0.19, 3.0);
    emit_walker(
        lib, ground, decks, focus, &joggers, 0, "val-jogger-0", jpos,
        yaw_toward(jfwd[0], jfwd[1]), 2.38, jtrav, jog_easy, None, false, CROWD_CLEAR_M, placed, out,
    );

    // 2. Everyday Valencia shoppers, coffee walkers & phone walkers on both sidewalks.
    let walkers: [(&[[f64; 2]], f64, f64, usize, Option<HeldPropKind>); 6] = [
        (VALENCIA_WEST, 1.24, 0.09, walk_coffee, Some(HeldPropKind::CoffeeCup)),
        (VALENCIA_WEST, 1.30, 0.54, walk_bag, Some(HeldPropKind::GroceryBag)),
        (VALENCIA_EAST, 1.28, 0.21, walk_phone, Some(HeldPropKind::Phone)),
        (VALENCIA_EAST, 1.36, 0.67, walk_bag, Some(HeldPropKind::GroceryBag)),
        (VALENCIA_EAST, 1.18, 0.86, walk_stroll, None),
        (VALENCIA_19TH, 1.26, 0.38, walk_coffee, Some(HeldPropKind::CoffeeCup)),
    ];
    for (i, &(pts, speed, seed_f, st, prop)) in walkers.iter().enumerate() {
        let (pos, fwd, _, travel, _) = ping_pong_along(pts, speed, time_s, seed_f, 3.0);
        let key = format!("val-walk-{i}");
        emit_walker(
            lib, ground, decks, focus, &casual, i, &key, pos,
            yaw_toward(fwd[0], fwd[1]), speed, travel, st, prop, false, CROWD_CLEAR_M, placed, out,
        );
    }

    // 3. Strolling Mission couple along Valencia east sidewalk.
    let (cc, cfwd, cright, ctrav, _) = ping_pong_along(VALENCIA_EAST, 1.14, time_s, 0.41, 4.0);
    let cyaw = yaw_toward(cfwd[0], cfwd[1]);
    for (si, side) in [-1.0f64, 1.0f64].into_iter().enumerate() {
        let raw = [cc[0] + cright[0] * (side * 0.36), cc[1] + cright[1] * (side * 0.36)];
        let (st, prop) = if si == 0 { (walk_coffee, Some(HeldPropKind::CoffeeCup)) } else { (walk_everyday, None) };
        emit_walker(
            lib, ground, decks, focus, &casual, 8 + si, &format!("val-couple-{si}"), raw,
            cyaw, 1.14, ctrav, st, prop, false, 0.58, placed, out,
        );
    }

    // 4. Local dog walker with leashed French bulldog along Valencia west sidewalk.
    let (dpos, dfwd, dright, dtrav, _) = ping_pong_along(VALENCIA_WEST, 1.06, time_s, 0.77, 4.0);
    let dyaw = yaw_toward(dfwd[0], dfwd[1]);
    if let Some(owner_idx) = emit_walker(
        lib, ground, decks, focus, &casual, 12, "val-dogwalker-0", dpos,
        dyaw, 1.06, dtrav, walk_stroll, None, false, CROWD_CLEAR_M, placed, out,
    ) {
        emit_leashed_dog(lib, ground, decks, focus, owner_idx, dpos, dfwd, dright, 0.44, dyaw, 1.06, dtrav, false, out);
    }

    // 5. Crosswalk corner waiters & cafe-front chatting pairs on Valencia sidewalks.
    let spots: [([f64; 2], [f64; 2], Family, Option<HeldPropKind>); 6] = [
        ([-196.2, 1884.0], [-196.0, 1885.4], Family::Talk, Some(HeldPropKind::CoffeeCup)),
        ([-196.0, 1885.4], [-196.2, 1884.0], Family::Listen, None),
        ([-174.6, 1920.0], [-174.4, 1921.5], Family::Talk, None),
        ([-174.4, 1921.5], [-174.6, 1920.0], Family::Listen, Some(HeldPropKind::GroceryBag)),
        ([-181.2, 1833.0], [-197.4, 1833.0], Family::Wait, Some(HeldPropKind::CoffeeCup)),
        ([-192.2, 1954.0], [-175.0, 1954.0], Family::PhoneBrowse, Some(HeldPropKind::Phone)),
    ];
    for (si, &(raw, look_raw, fam, prop)) in spots.iter().enumerate() {
        let yaw = yaw_toward(look_raw[0] - raw[0], look_raw[1] - raw[1]);
        emit_standing(
            lib, ground, decks, focus, &casual, 14 + si, &format!("val-spot-{si}"), raw,
            yaw, fam, time_s, prop, false, CROWD_CLEAR_M, placed, out,
        );
    }
}

// ------------------------------------------------------------------ Corridor 6: Alamo Square

fn append_alamo_square(
    lib: &Library,
    ground: &Ground,
    decks: Option<&Decks>,
    focus: [f64; 3],
    time_s: f64,
    placed: &mut Vec<[f32; 2]>,
    out: &mut Vec<GpuAgent>,
) {
    let casual = resolve_avatar_pool(lib, SF_CASUAL_AVATARS);
    let joggers = resolve_avatar_pool(lib, SF_JOGGER_AVATARS);
    let jog_easy = style_prefer_vicon(lib, &["HoldRunEasyJog", "HoldRunTempoJog"], &["Jog", "Neutral"]);
    let jog_tempo = style_prefer_vicon(lib, &["HoldRunTempoJog", "HoldRunEasyJog"], &["Jog", "Neutral"]);
    let walk_stroll = style_prefer_vicon(lib, &["HoldWalkStroll", "HoldWalkEveryday"], &["Neutral"]);
    let walk_coffee = style_or(lib, &["CarryCoffeeRight", "HoldWalkEveryday", "Neutral"]);
    let uphill_st = style_or(lib, &["UphillWalk", "Neutral"]);
    let downhill_st = style_or(lib, &["DownhillWalk", "Neutral"]);

    // 1. Neighborhood joggers looping Alamo Square perimeter (Steiner, Fulton, Hayes).
    for (ji, &(pts, speed, seed_f, st)) in [
        (STEINER_PARK_NORTH, 2.42, 0.14, jog_easy),
        (ALAMO_SOUTH_HAYES, 2.60, 0.62, jog_tempo),
    ]
    .iter()
    .enumerate()
    {
        let (pos, fwd, _, travel, _) = ping_pong_along(pts, speed, time_s, seed_f, 3.0);
        emit_walker(
            lib, ground, decks, focus, &joggers, ji, &format!("alamo-jog-{ji}"), pos,
            yaw_toward(fwd[0], fwd[1]), speed, travel, st, None, false, CROWD_CLEAR_M, placed, out,
        );
    }

    // 2. Slope-adapted walkers along Alamo Square hill streets (Steiner & Hayes/Fulton).
    let hill_paths: [(&[[f64; 2]], f64, f64, Option<HeldPropKind>, bool); 5] = [
        (STEINER_PARK_NORTH, 1.20, 0.35, Some(HeldPropKind::CoffeeCup), false),
        (STEINER_LADIES_EAST, 1.26, 0.72, None, false),
        (STEINER_PARK_SOUTH, 1.12, 0.28, None, true), // dog walker along Alamo Square park!
        (ALAMO_NORTH_FULTON, 1.24, 0.48, Some(HeldPropKind::GroceryBag), false),
        (ALAMO_SOUTH_HAYES, 1.16, 0.84, Some(HeldPropKind::CoffeeCup), true),
    ];
    for (hi, &(pts, base_speed, seed_f, prop, with_dog)) in hill_paths.iter().enumerate() {
        let total = polyline_len(pts).max(1.0);
        let [x0, z0] = plan(*pts.first().unwrap());
        let [x1, z1] = plan(*pts.last().unwrap());
        let avg_grade = ((surface_y(ground, decks, x1, z1, false) - surface_y(ground, decks, x0, z0, false)) / total) as f32;
        let (pos, fwd, right, travel, cur_speed, _) = asymmetric_ping_pong_along(
            pts,
            base_speed * slope_pace_factor(avg_grade) as f64,
            base_speed * slope_pace_factor(-avg_grade) as f64,
            time_s,
            seed_f,
            3.5,
        );
        let [wx, wz] = plan(pos);
        let local_grade = ((surface_y(ground, decks, wx + 0.75 * fwd[0], wz + 0.75 * fwd[1], false)
            - surface_y(ground, decks, wx - 0.75 * fwd[0], wz - 0.75 * fwd[1], false))
            / 1.50) as f32;
        let st = if local_grade >= 0.08 {
            uphill_st
        } else if local_grade <= -0.08 {
            downhill_st
        } else if prop == Some(HeldPropKind::CoffeeCup) {
            walk_coffee
        } else {
            walk_stroll
        };
        let yaw = yaw_toward(fwd[0], fwd[1]);
        if let Some(owner_idx) = emit_walker(
            lib, ground, decks, focus, &casual, hi, &format!("alamo-walk-{hi}"), pos,
            yaw, cur_speed, travel, st, prop, false, CROWD_CLEAR_M, placed, out,
        ) {
            if with_dog {
                emit_leashed_dog(lib, ground, decks, focus, owner_idx, pos, fwd, right, 0.46, yaw, cur_speed, travel, false, out);
            }
        }
    }

    // 3. Sightseers & locals along Steiner St photographing the Painted Ladies & chatting.
    let ladies_view = [-1175.0, 140.0];
    let spots: [([f64; 2], [f64; 2], Family, Option<HeldPropKind>); 6] = [
        ([-1219.5, 100.0], ladies_view, Family::Photo, Some(HeldPropKind::Phone)),
        ([-1218.2, 108.0], ladies_view, Family::Point, None),
        ([-1202.2, 206.0], ladies_view, Family::Photo, Some(HeldPropKind::Phone)),
        ([-1201.4, 211.0], [-1202.2, 206.0], Family::Talk, Some(HeldPropKind::CoffeeCup)),
        ([-1260.0, 265.0], [-1258.5, 264.8], Family::Talk, None),
        ([-1258.5, 264.8], [-1260.0, 265.0], Family::Listen, Some(HeldPropKind::CoffeeCup)),
    ];
    for (si, &(raw, look_raw, fam, prop)) in spots.iter().enumerate() {
        let yaw = yaw_toward(look_raw[0] - raw[0], look_raw[1] - raw[1]);
        emit_standing(
            lib, ground, decks, focus, &casual, 10 + si, &format!("alamo-spot-{si}"), raw,
            yaw, fam, time_s, prop, false, CROWD_CLEAR_M, placed, out,
        );
    }
}

// ------------------------------------------------------------------ Corridor 7: North Beach / Columbus

fn append_north_beach(
    lib: &Library,
    ground: &Ground,
    decks: Option<&Decks>,
    focus: [f64; 3],
    time_s: f64,
    placed: &mut Vec<[f32; 2]>,
    out: &mut Vec<GpuAgent>,
) {
    let casual = resolve_avatar_pool(lib, SF_CASUAL_AVATARS);
    let joggers = resolve_avatar_pool(lib, SF_JOGGER_AVATARS);
    let jog_easy = style_prefer_vicon(lib, &["HoldRunEasyJog", "HoldRunTempoJog"], &["Jog", "Neutral"]);
    let walk_stroll = style_prefer_vicon(lib, &["HoldWalkStroll", "HoldWalkEveryday"], &["Neutral"]);
    let walk_everyday = style_prefer_vicon(lib, &["HoldWalkEveryday", "HoldWalkConfident"], &["Neutral"]);
    let walk_coffee = style_or(lib, &["CarryCoffeeRight", "HoldWalkEveryday", "Neutral"]);
    let walk_bag = style_or(lib, &["CarryBagRight", "HoldWalkEveryday", "Neutral"]);
    let walk_phone = style_or(lib, &["OnPhoneRight", "OnPhoneLeft", "HoldWalkEveryday", "Neutral"]);

    // 1. Morning jogger along Washington Square perimeter.
    let (jpos, jfwd, _, jtrav, _) = ping_pong_along(WASH_SQ_NORTH, 2.40, time_s, 0.25, 3.0);
    emit_walker(
        lib, ground, decks, focus, &joggers, 2, "nb-jogger-0", jpos,
        yaw_toward(jfwd[0], jfwd[1]), 2.40, jtrav, jog_easy, None, false, CROWD_CLEAR_M, placed, out,
    );

    // 2. Columbus Ave espresso/bakery strollers & neighborhood shoppers.
    let specs: [(&[[f64; 2]], f64, f64, usize, Option<HeldPropKind>); 5] = [
        (COLUMBUS_SW, 1.24, 0.12, walk_coffee, Some(HeldPropKind::CoffeeCup)),
        (COLUMBUS_SW, 1.32, 0.58, walk_bag, Some(HeldPropKind::GroceryBag)),
        (COLUMBUS_NE, 1.28, 0.34, walk_phone, Some(HeldPropKind::Phone)),
        (COLUMBUS_NE, 1.20, 0.78, walk_everyday, None),
        (WASH_SQ_SOUTH, 1.18, 0.44, walk_coffee, Some(HeldPropKind::CoffeeCup)),
    ];
    for (i, &(pts, speed, seed_f, st, prop)) in specs.iter().enumerate() {
        let (pos, fwd, _, travel, _) = ping_pong_along(pts, speed, time_s, seed_f, 3.0);
        emit_walker(
            lib, ground, decks, focus, &casual, i, &format!("nb-walk-{i}"), pos,
            yaw_toward(fwd[0], fwd[1]), speed, travel, st, prop, false, CROWD_CLEAR_M, placed, out,
        );
    }

    // 3. Strolling couple & dog walker along Washington Square south promenade.
    let (cc, cfwd, cright, ctrav, _) = ping_pong_along(WASH_SQ_SOUTH, 1.10, time_s, 0.16, 3.5);
    let cyaw = yaw_toward(cfwd[0], cfwd[1]);
    for (si, side) in [-1.0f64, 1.0f64].into_iter().enumerate() {
        let raw = [cc[0] + cright[0] * (side * 0.36), cc[1] + cright[1] * (side * 0.36)];
        emit_walker(
            lib, ground, decks, focus, &casual, 7 + si, &format!("nb-couple-{si}"), raw,
            cyaw, 1.10, ctrav, if si == 0 { walk_coffee } else { walk_stroll },
            if si == 0 { Some(HeldPropKind::CoffeeCup) } else { None }, false, 0.58, placed, out,
        );
    }
    let (dpos, dfwd, dright, dtrav, _) = ping_pong_along(WASH_SQ_NORTH, 1.04, time_s, 0.68, 3.5);
    let dyaw = yaw_toward(dfwd[0], dfwd[1]);
    if let Some(owner_idx) = emit_walker(
        lib, ground, decks, focus, &casual, 10, "nb-dogwalker-0", dpos,
        dyaw, 1.04, dtrav, walk_stroll, None, false, CROWD_CLEAR_M, placed, out,
    ) {
        emit_leashed_dog(lib, ground, decks, focus, owner_idx, dpos, dfwd, dright, 0.44, dyaw, 1.04, dtrav, false, out);
    }

    // 4. Locals chatting & crosswalk waiters along Columbus Ave & Washington Square.
    let spots: [([f64; 2], [f64; 2], Family, Option<HeldPropKind>); 6] = [
        ([844.0, -2422.0], [845.1, -2421.0], Family::Talk, Some(HeldPropKind::CoffeeCup)),
        ([845.1, -2421.0], [844.0, -2422.0], Family::Listen, None),
        ([862.0, -2434.0], [840.0, -2422.0], Family::Wait, Some(HeldPropKind::Phone)),
        ([838.3, -2482.3], [830.0, -2520.0], Family::Photo, Some(HeldPropKind::Phone)),
        ([858.1, -2482.9], [859.6, -2483.2], Family::Talk, None),
        ([859.6, -2483.2], [858.1, -2482.9], Family::Listen, Some(HeldPropKind::CoffeeCup)),
    ];
    for (si, &(raw, look_raw, fam, prop)) in spots.iter().enumerate() {
        let yaw = yaw_toward(look_raw[0] - raw[0], look_raw[1] - raw[1]);
        emit_standing(
            lib, ground, decks, focus, &casual, 12 + si, &format!("nb-spot-{si}"), raw,
            yaw, fam, time_s, prop, false, CROWD_CLEAR_M, placed, out,
        );
    }
}

// ------------------------------------------------------------------ Corridor 8: Nob Hill

fn append_nob_hill(
    lib: &Library,
    ground: &Ground,
    decks: Option<&Decks>,
    focus: [f64; 3],
    time_s: f64,
    placed: &mut Vec<[f32; 2]>,
    out: &mut Vec<GpuAgent>,
) {
    let commuters = resolve_avatar_pool(lib, SF_COMMUTER_AVATARS);
    let casual = resolve_avatar_pool(lib, SF_CASUAL_AVATARS);
    let uphill_st = style_or(lib, &["UphillWalk", "Neutral"]);
    let downhill_st = style_or(lib, &["DownhillWalk", "Neutral"]);
    let walk_everyday = style_prefer_vicon(lib, &["HoldWalkEveryday", "HoldWalkConfident"], &["Neutral"]);
    let walk_bag = style_or(lib, &["CarryBagRight", "HoldWalkEveryday", "Neutral"]);
    let walk_coffee = style_or(lib, &["CarryCoffeeRight", "HoldWalkEveryday", "Neutral"]);

    // Steep Nob Hill California St & Taylor St climbers/descenders with slope gait + pace!
    let hill_specs: [(&[[f64; 2]], f64, f64, Option<HeldPropKind>, bool, bool); 8] = [
        (CALIFORNIA_SOUTH, 1.30, 0.08, Some(HeldPropKind::Briefcase), false, true),
        (CALIFORNIA_SOUTH, 1.24, 0.56, Some(HeldPropKind::CoffeeCup), false, true),
        (CALIFORNIA_NORTH, 1.34, 0.22, None, false, true),
        (CALIFORNIA_NORTH, 1.16, 0.71, None, true, false), // dog walker on Nob Hill!
        (CALIFORNIA_WEST, 1.26, 0.15, Some(HeldPropKind::Briefcase), false, true),
        (CALIFORNIA_WEST, 1.22, 0.64, Some(HeldPropKind::GroceryBag), false, false),
        (TAYLOR_HILL, 1.20, 0.31, Some(HeldPropKind::CoffeeCup), false, false),
        (TAYLOR_HILL, 1.26, 0.80, None, false, true),
    ];
    for (hi, &(pts, base_speed, seed_f, prop, with_dog, is_commuter)) in hill_specs.iter().enumerate() {
        let total = polyline_len(pts).max(1.0);
        let [x0, z0] = plan(*pts.first().unwrap());
        let [x1, z1] = plan(*pts.last().unwrap());
        let avg_grade = ((surface_y(ground, decks, x1, z1, false) - surface_y(ground, decks, x0, z0, false)) / total) as f32;
        let (pos, fwd, right, travel, cur_speed, _) = asymmetric_ping_pong_along(
            pts,
            base_speed * slope_pace_factor(avg_grade) as f64,
            base_speed * slope_pace_factor(-avg_grade) as f64,
            time_s,
            seed_f,
            3.5,
        );
        let [wx, wz] = plan(pos);
        let local_grade = ((surface_y(ground, decks, wx + 0.75 * fwd[0], wz + 0.75 * fwd[1], false)
            - surface_y(ground, decks, wx - 0.75 * fwd[0], wz - 0.75 * fwd[1], false))
            / 1.50) as f32;
        let st = if local_grade >= 0.08 {
            uphill_st
        } else if local_grade <= -0.08 {
            downhill_st
        } else if prop == Some(HeldPropKind::CoffeeCup) {
            walk_coffee
        } else if matches!(prop, Some(HeldPropKind::Briefcase | HeldPropKind::GroceryBag)) {
            walk_bag
        } else {
            walk_everyday
        };
        let pool = if is_commuter { &commuters } else { &casual };
        let yaw = yaw_toward(fwd[0], fwd[1]);
        if let Some(owner_idx) = emit_walker(
            lib, ground, decks, focus, pool, hi, &format!("nob-hill-{hi}"), pos,
            yaw, cur_speed, travel, st, prop, false, CROWD_CLEAR_M, placed, out,
        ) {
            if with_dog {
                emit_leashed_dog(lib, ground, decks, focus, owner_idx, pos, fwd, right, 0.42, yaw, cur_speed, travel, false, out);
            }
        }
    }

    // Neighbors chatting, crosswalk waiters, and cable-car crest photographers on California St.
    let spots: [([f64; 2], [f64; 2], Family, Option<HeldPropKind>); 6] = [
        ([642.5, -1525.1], [741.6, -1541.7], Family::Photo, Some(HeldPropKind::Phone)),
        ([644.0, -1525.4], [741.6, -1541.7], Family::Point, None),
        ([672.7, -1530.2], [674.2, -1530.5], Family::Talk, Some(HeldPropKind::CoffeeCup)),
        ([674.2, -1530.5], [672.7, -1530.2], Family::Listen, Some(HeldPropKind::Briefcase)),
        ([618.1, -1498.3], [615.3, -1520.7], Family::Wait, Some(HeldPropKind::Briefcase)),
        ([567.1, -1513.7], [567.1, -1495.0], Family::PhoneBrowse, Some(HeldPropKind::Phone)),
    ];
    for (si, &(raw, look_raw, fam, prop)) in spots.iter().enumerate() {
        let yaw = yaw_toward(look_raw[0] - raw[0], look_raw[1] - raw[1]);
        emit_standing(
            lib, ground, decks, focus, &commuters, 10 + si, &format!("nob-spot-{si}"), raw,
            yaw, fam, time_s, prop, false, CROWD_CLEAR_M, placed, out,
        );
    }
}

// ------------------------------------------------------------------ Corridor 9: Downtown / Union Square

fn append_union_square(
    lib: &Library,
    ground: &Ground,
    decks: Option<&Decks>,
    focus: [f64; 3],
    time_s: f64,
    placed: &mut Vec<[f32; 2]>,
    out: &mut Vec<GpuAgent>,
) {
    let commuters = resolve_avatar_pool(lib, SF_COMMUTER_AVATARS);
    let casual = resolve_avatar_pool(lib, SF_CASUAL_AVATARS);
    let walk_brisk = style_prefer_vicon(lib, &["HoldWalkBrisk", "HoldWalkConfident"], &["Rushed", "Neutral"]);
    let walk_confident = style_prefer_vicon(lib, &["HoldWalkConfident", "HoldWalkEveryday"], &["Proud", "Neutral"]);
    let walk_everyday = style_prefer_vicon(lib, &["HoldWalkEveryday", "HoldWalkStroll"], &["Neutral"]);
    let walk_bag = style_or(lib, &["CarryBagRight", "HoldWalkEveryday", "Neutral"]);
    let walk_coffee = style_or(lib, &["CarryCoffeeRight", "HoldWalkEveryday", "Neutral"]);
    let walk_phone = style_or(lib, &["OnPhoneRight", "OnPhoneLeft", "HoldWalkEveryday", "Neutral"]);

    // 1. Brisk downtown commuters & Union Square shoppers on Post, Geary, Powell & Stockton.
    let specs: [(&[[f64; 2]], f64, f64, usize, Option<HeldPropKind>, bool); 8] = [
        (UNION_SQ_POST, 1.54, 0.09, walk_brisk, None, true),
        (UNION_SQ_POST, 1.40, 0.52, walk_bag, Some(HeldPropKind::GroceryBag), false),
        (UNION_SQ_GEARY, 1.48, 0.17, walk_bag, Some(HeldPropKind::Briefcase), true),
        (UNION_SQ_GEARY, 1.34, 0.63, walk_coffee, Some(HeldPropKind::CoffeeCup), false),
        (UNION_SQ_POWELL, 1.44, 0.25, walk_phone, Some(HeldPropKind::Phone), true),
        (UNION_SQ_POWELL, 1.38, 0.74, walk_confident, None, true),
        (UNION_SQ_STOCKTON, 1.50, 0.36, walk_bag, Some(HeldPropKind::Briefcase), true),
        (UNION_SQ_STOCKTON, 1.32, 0.81, walk_coffee, Some(HeldPropKind::CoffeeCup), false),
    ];
    for (i, &(pts, speed, seed_f, st, prop, is_commuter)) in specs.iter().enumerate() {
        let (pos, fwd, _, travel, _) = ping_pong_along(pts, speed, time_s, seed_f, 3.0);
        let pool = if is_commuter { &commuters } else { &casual };
        emit_walker(
            lib, ground, decks, focus, pool, i, &format!("usq-walk-{i}"), pos,
            yaw_toward(fwd[0], fwd[1]), speed, travel, st, prop, false, CROWD_CLEAR_M, placed, out,
        );
    }

    // 2. Lunch-walk pair along Post St north side of Union Square.
    let (cc, cfwd, cright, ctrav, _) = ping_pong_along(UNION_SQ_POST, 1.24, time_s, 0.77, 4.0);
    let cyaw = yaw_toward(cfwd[0], cfwd[1]);
    for (si, side) in [-1.0f64, 1.0f64].into_iter().enumerate() {
        let raw = [cc[0] + cright[0] * (side * 0.38), cc[1] + cright[1] * (side * 0.38)];
        emit_walker(
            lib, ground, decks, focus, &commuters, 10 + si, &format!("usq-pair-{si}"), raw,
            cyaw, 1.24, ctrav, if si == 0 { walk_coffee } else { walk_everyday },
            if si == 0 { Some(HeldPropKind::CoffeeCup) } else { None }, false, 0.60, placed, out,
        );
    }

    // 3. Crosswalk waiters, phone calls & plaza photographers around Union Square.
    let plaza_center = [1047.0, -1100.0];
    let spots: [([f64; 2], [f64; 2], Family, Option<HeldPropKind>); 6] = [
        ([1038.5, -1138.2], plaza_center, Family::Photo, Some(HeldPropKind::Phone)),
        ([1053.5, -1059.8], plaza_center, Family::Wait, Some(HeldPropKind::Briefcase)),
        ([1051.8, -1059.5], [1053.5, -1059.8], Family::Talk, Some(HeldPropKind::CoffeeCup)),
        ([992.1, -1050.3], [972.9, -1043.0], Family::Wait, Some(HeldPropKind::GroceryBag)),
        ([1117.5, -1052.3], [1113.0, -1068.4], Family::Call, Some(HeldPropKind::Phone)),
        ([1086.8, -1146.2], plaza_center, Family::PhoneBrowse, Some(HeldPropKind::Phone)),
    ];
    for (si, &(raw, look_raw, fam, prop)) in spots.iter().enumerate() {
        let yaw = yaw_toward(look_raw[0] - raw[0], look_raw[1] - raw[1]);
        emit_standing(
            lib, ground, decks, focus, &commuters, 14 + si, &format!("usq-spot-{si}"), raw,
            yaw, fam, time_s, prop, false, CROWD_CLEAR_M, placed, out,
        );
    }
}

// ------------------------------------------------------------------ Corridor 5: Fillmore Street & Geary Boulevard

/// Minimum elevated Fillmore Bridge deck Y in active world height units.
#[inline]
fn fillmore_bridge_min_y() -> f64 {
    FILLMORE_BRIDGE_MIN_Y_M * eo_data::groundscale::height_scale()
}

/// Resolve elevated Fillmore Street Bridge sidewalk deck height at `(wx, wz)`.
/// Returns `None` if no elevated bridge deck is loaded above `FILLMORE_BRIDGE_MIN_Y_M`
/// (e.g. `--no-fillmore-geary-detail` or off-deck), preventing actors from ever
/// floating or dropping into the `~32.3 m` depressed Geary expressway trench below.
#[inline]
fn fillmore_bridge_deck_y(
    ground: &Ground,
    decks: Option<&Decks>,
    wx: f64,
    wz: f64,
) -> Option<f64> {
    let min_y = fillmore_bridge_min_y();
    deck_surface_y(ground, decks, wx, wz).filter(|&top| top > min_y)
}

/// True when a ground-level Fillmore/Geary sidewalk spawn clears the depressed
/// Geary expressway trench AND any vehicle carriageway in `StreetWorld`.
#[inline]
fn fg_ground_sidewalk_clear(ground: &Ground, raw_pos: [f64; 2], wx: f64, wz: f64) -> bool {
    if in_geary_trench_raw(raw_pos) {
        return false;
    }
    if let Ground::Street(sw) = ground {
        if matches!(sw.paved_layer_at(wx, wz), Some(eo_street::Layer::Carriageway)) {
            return false;
        }
    }
    true
}

/// Probe outward along a Fillmore Bridge sidewalk toward its outer parapet/canopy
/// edge, returning the first candidate offset where BOTH the actor position and an
/// additional `+0.35 m` outward safety probe sit cleanly on the elevated bridge deck.
fn probe_bridge_deck_offset(
    ground: &Ground,
    decks: Option<&Decks>,
    base_raw: [f64; 2],
    outward: [f64; 2],
    offsets: &[f64],
) -> Option<[f64; 2]> {
    for &off in offsets {
        let cand = [base_raw[0] + outward[0] * off, base_raw[1] + outward[1] * off];
        let [wx, wz] = plan(cand);
        if fillmore_bridge_deck_y(ground, decks, wx, wz).is_none() {
            continue;
        }
        let guard = [cand[0] + outward[0] * 0.35, cand[1] + outward[1] * 0.35];
        let [gx, gz] = plan(guard);
        if fillmore_bridge_deck_y(ground, decks, gx, gz).is_some() {
            return Some(cand);
        }
    }
    let [wx, wz] = plan(base_raw);
    fillmore_bridge_deck_y(ground, decks, wx, wz).map(|_| base_raw)
}

/// Emit a moving Fillmore Bridge pedestrian only when `fillmore_bridge_deck_y`
/// confirms elevated bridge deck support (`wy > 35.0 m`).
#[allow(clippy::too_many_arguments)]
fn emit_bridge_walker(
    lib: &Library,
    ground: &Ground,
    decks: Option<&Decks>,
    focus: [f64; 3],
    pool: &[(usize, u32)],
    slot: usize,
    key: &str,
    raw_pos: [f64; 2],
    yaw: f32,
    speed_m_s: f64,
    travel_m: f64,
    style_idx: usize,
    prop: Option<HeldPropKind>,
    min_sep: f64,
    placed: &mut Vec<[f32; 2]>,
    out: &mut Vec<GpuAgent>,
) -> Option<usize> {
    let [wx, wz] = plan(raw_pos);
    fillmore_bridge_deck_y(ground, decks, wx, wz)?;
    emit_walker(
        lib, ground, decks, focus, pool, slot, key, raw_pos,
        yaw, speed_m_s, travel_m, style_idx, prop, true, min_sep, placed, out,
    )
}

/// Emit a stationary or seated Fillmore Bridge pedestrian only when
/// `fillmore_bridge_deck_y` confirms elevated bridge deck support (`wy > 35.0 m`).
#[allow(clippy::too_many_arguments)]
fn emit_bridge_standing(
    lib: &Library,
    ground: &Ground,
    decks: Option<&Decks>,
    focus: [f64; 3],
    pool: &[(usize, u32)],
    slot: usize,
    key: &str,
    raw_pos: [f64; 2],
    yaw: f32,
    family: Family,
    time_s: f64,
    prop: Option<HeldPropKind>,
    min_sep: f64,
    placed: &mut Vec<[f32; 2]>,
    out: &mut Vec<GpuAgent>,
) -> Option<usize> {
    let [wx, wz] = plan(raw_pos);
    fillmore_bridge_deck_y(ground, decks, wx, wz)?;
    emit_standing(
        lib, ground, decks, focus, pool, slot, key, raw_pos,
        yaw, family, time_s, prop, true, min_sep, placed, out,
    )
}

/// Emit a skinned French bulldog on an 8-segment catenary leash along a Fillmore
/// Bridge sidewalk, verifying that every candidate dog position and pitch sample
/// sits cleanly on the elevated bridge sidewalk deck (`> 35.0 m`, clear of traffic).
#[allow(clippy::too_many_arguments)]
fn emit_bridge_leashed_dog(
    lib: &Library,
    ground: &Ground,
    decks: Option<&Decks>,
    focus: [f64; 3],
    owner_idx: usize,
    owner_raw: [f64; 2],
    fwd: [f64; 2],
    right: [f64; 2],
    lateral_m: f64,
    dog_yaw: f32,
    speed_m_s: f64,
    travel_m: f64,
    out: &mut Vec<GpuAgent>,
) {
    let Some(dog) = lib.creature(eo_agents::creatures::BULLDOG.name) else { return };
    // Prefer ahead-and-outward, ahead-and-inward, or straight ahead along sidewalk centerline.
    let candidates = [
        [owner_raw[0] + fwd[0] * 0.90 + right[0] * lateral_m, owner_raw[1] + fwd[1] * 0.90 + right[1] * lateral_m],
        [owner_raw[0] + fwd[0] * 0.90 - right[0] * lateral_m, owner_raw[1] + fwd[1] * 0.90 - right[1] * lateral_m],
        [owner_raw[0] + fwd[0] * 0.96, owner_raw[1] + fwd[1] * 0.96],
    ];
    let mut chosen = None;
    for cand in candidates {
        let [dx, dz] = plan(cand);
        if (dx - focus[0]).hypot(dz - focus[1]) < EYE_CLEAR_M {
            continue;
        }
        if let Ground::Street(sw) = ground {
            if sw.buildings.contains(dx, dz) {
                continue;
            }
        }
        if let Some(dy) = fillmore_bridge_deck_y(ground, decks, dx, dz) {
            // Keep dog strictly outside Fillmore St bridge roadway (`lat_east in [-6.8, +6.8]`).
            // Check 0.30 m inward & outward margins on the bridge deck.
            let [mx1, mz1] = plan([cand[0] + right[0] * 0.30, cand[1] + right[1] * 0.30]);
            let [mx2, mz2] = plan([cand[0] - right[0] * 0.30, cand[1] - right[1] * 0.30]);
            if fillmore_bridge_deck_y(ground, decks, mx1, mz1).is_some()
                && fillmore_bridge_deck_y(ground, decks, mx2, mz2).is_some()
            {
                chosen = Some((dx, dy, dz));
                break;
            }
        }
    }
    let Some((dx, dy, dz)) = chosen else { return };
    let scale = dog.game_scale * eo_data::groundscale::people() as f32;
    let walk_idx = dog.find("Walk").unwrap_or(0);
    let run_idx = dog.find("Run").unwrap_or(walk_idx);
    let idle_idx = dog.find("Idle").unwrap_or(0);
    let (run_above, _) = dog_gait_speeds(&dog.loops[walk_idx], &dog.loops[run_idx], scale);
    let active_lp = if speed_m_s as f32 > run_above { run_idx } else { walk_idx };
    let stride = (dog.loops[active_lp].stride_m * scale).max(0.20) as f64;
    let anim = dog.phase(active_lp, fract(travel_m / stride), true);
    let idle_clip = dog.loops[idle_idx].slot;
    let idle_phase = dog.phase(idle_idx, fract(travel_m * 0.15), true);
    let walk_weight = if speed_m_s > 0.08 { 1.0f32 } else { 0.0f32 };

    let (sy, cy) = (dog_yaw as f64).sin_cos();
    let y_front = fillmore_bridge_deck_y(ground, decks, dx + 0.25 * sy, dz + 0.25 * cy).unwrap_or(dy);
    let y_back = fillmore_bridge_deck_y(ground, decks, dx - 0.25 * sy, dz - 0.25 * cy).unwrap_or(dy);
    let pitch = (((y_front - y_back) / 0.50).atan() as f32).clamp(-0.30, 0.30);
    let dog_rot = (Quat::from_rotation_y(dog_yaw) * Quat::from_rotation_x(-pitch)).normalize();
    let dog_pos = Vec3::new(dx as f32, dy as f32, dz as f32);

    out.push(GpuAgent {
        pos: dog_pos.to_array(),
        model: dog.model,
        rot: dog_rot.to_array(),
        color: 0xffffffff,
        flags: 0,
        anim,
        steer: walk_weight,
        speed: speed_m_s as f32,
        scale,
        clip_phase: idle_phase,
        clip: idle_clip,
    });

    let Some(leash_model) = lib.meta.leash_model else { return };
    let owner = out[owner_idx];
    let hand = eo_agents::rig::right_hand(lib, &owner)
        .map(|(w, f, n, _)| w + f * (0.055 * owner.scale) + n * (0.022 * owner.scale))
        .unwrap_or_else(|| {
            let r = Quat::from_array(owner.rot);
            Vec3::from(owner.pos) + r * Vec3::new(-0.24 * owner.scale, 0.86 * owner.scale, 0.10 * owner.scale)
        });
    let collar_local = dog
        .collar_at(anim, idle_clip, idle_phase, walk_weight)
        .unwrap_or(Vec3::new(0.0, 0.32, 0.22));
    let collar = dog_pos + dog_rot * (collar_local * scale);
    let floor = dy.min(owner.pos[1] as f64) as f32 + 0.02;
    let pts = leash_points(hand, collar, LEASH_M * eo_data::groundscale::people() as f32, floor);
    leash_instances(leash_model, &pts, LEASH_RADIUS_M, 0, out);
}

/// Ground-level standing/seated Fillmore & Geary sidewalk vignettes:
/// Muni 38/38R WB & EB frontage bus stops, 4 signalized Fillmore x Geary corners,
/// The Fillmore auditorium patrons, and Japantown / Japan Center / Peace Plaza frontage.
/// Every coordinate is verified clear of buildings, carriageways, and the Geary trench.
const FILLMORE_GEARY_GROUND_SPOTS: [(&str, [f64; 2], [f64; 2], Family, Option<HeldPropKind>, bool); 46] = [
    // --- Muni 38/38R Geary WB frontage bus stop (NW, surveyed 'S' stop (-1221.8, -723.3) — Photo 05!) ---
    ("fg-wb-stop-seat-0", [-1222.4, -723.6], [-1221.0, -716.8], Family::SitBench, None, true),
    ("fg-wb-stop-seat-1", [-1221.2, -723.8], [-1220.0, -716.8], Family::SitBenchPhone, Some(HeldPropKind::Phone), true),
    ("fg-wb-stop-wait-0", [-1219.4, -723.7], [-1193.7, -721.3], Family::Wait, Some(HeldPropKind::CoffeeCup), true),
    ("fg-wb-stop-phone-0", [-1224.2, -723.2], [-1222.8, -716.8], Family::PhoneBrowse, Some(HeldPropKind::Phone), false),
    ("fg-wb-stop-talk-0", [-1217.2, -724.3], [-1215.9, -724.5], Family::Talk, Some(HeldPropKind::GroceryBag), false),
    ("fg-wb-stop-listen-0", [-1215.9, -724.5], [-1217.2, -724.3], Family::Listen, None, false),
    // --- NW Geary upper frontage storefront & bakery/restaurant life (visible in 07-geary-wide-elevated!) ---
    ("fg-nw-bakery-talk", [-1252.0, -719.8], [-1250.7, -720.0], Family::Talk, Some(HeldPropKind::CoffeeCup), false),
    ("fg-nw-bakery-listen", [-1250.7, -720.0], [-1252.0, -719.8], Family::Listen, Some(HeldPropKind::GroceryBag), false),
    ("fg-nw-rest-phone", [-1241.5, -721.4], [-1240.0, -716.0], Family::PhoneBrowse, Some(HeldPropKind::Phone), true),
    ("fg-nw-cleaners-wait", [-1232.0, -722.9], [-1230.5, -716.0], Family::Wait, Some(HeldPropKind::Briefcase), true),
    // --- SW Geary upper frontage Liquor & Deli / Fillmore promenade (visible in 07-geary-wide-elevated!) ---
    ("fg-sw-deli-talk", [-1248.5, -671.0], [-1247.2, -671.2], Family::Talk, Some(HeldPropKind::CoffeeCup), false),
    ("fg-sw-deli-listen", [-1247.2, -671.2], [-1248.5, -671.0], Family::Listen, None, false),
    ("fg-sw-deli-call", [-1236.0, -673.0], [-1234.5, -679.0], Family::Call, Some(HeldPropKind::Phone), true),
    ("fg-sw-shop-wait", [-1224.0, -674.9], [-1222.5, -681.0], Family::Wait, Some(HeldPropKind::GroceryBag), false),
    // --- NE Geary Used Books / Cocktails & AMC Kabuki frontage (visible in 05-geary-wb-approach!) ---
    ("fg-ne-books-talk", [-1167.0, -733.5], [-1165.7, -733.7], Family::Talk, Some(HeldPropKind::CoffeeCup), false),
    ("fg-ne-books-listen", [-1165.7, -733.7], [-1167.0, -733.5], Family::Listen, Some(HeldPropKind::GroceryBag), false),
    ("fg-ne-cocktails-phone", [-1159.5, -734.8], [-1158.0, -728.0], Family::PhoneBrowse, Some(HeldPropKind::Phone), false),
    // --- SE Geary Lounge & Fillmore Center frontage (visible in 05-geary-wb-approach!) ---
    ("fg-se-lounge-talk", [-1154.0, -685.6], [-1152.7, -685.8], Family::Talk, Some(HeldPropKind::CoffeeCup), false),
    ("fg-se-lounge-listen", [-1152.7, -685.8], [-1154.0, -685.6], Family::Listen, None, false),
    ("fg-se-promenade-photo", [-1144.0, -687.2], [-1165.0, -708.0], Family::Photo, Some(HeldPropKind::Phone), false),
    // --- Signalized Fillmore x Geary 4-corner crosswalk waiters (2 per corner) ---
    ("fg-corner-nw-0", [-1204.6, -726.6], [-1186.4, -729.5], Family::Wait, Some(HeldPropKind::CoffeeCup), true),
    ("fg-corner-nw-1", [-1206.0, -726.9], [-1202.7, -715.5], Family::PhoneBrowse, Some(HeldPropKind::Phone), false),
    ("fg-corner-ne-0", [-1186.1, -729.9], [-1204.5, -726.2], Family::Wait, Some(HeldPropKind::GroceryBag), false),
    ("fg-corner-ne-1", [-1184.8, -730.2], [-1184.8, -718.5], Family::Call, Some(HeldPropKind::Phone), true),
    ("fg-corner-sw-0", [-1197.2, -678.7], [-1198.5, -689.6], Family::Wait, Some(HeldPropKind::Briefcase), true),
    ("fg-corner-sw-1", [-1198.6, -678.5], [-1178.7, -681.6], Family::Wait, None, false),
    ("fg-corner-se-0", [-1178.4, -681.7], [-1180.9, -693.4], Family::Wait, Some(HeldPropKind::CoffeeCup), true),
    ("fg-corner-se-1", [-1177.1, -681.9], [-1196.9, -678.6], Family::PhoneBrowse, Some(HeldPropKind::Phone), false),
    // --- The Fillmore Auditorium / SW storefront music-venue patrons ---
    ("fg-fillmore-aud-talk", [-1208.4, -677.6], [-1207.0, -677.8], Family::Talk, Some(HeldPropKind::CoffeeCup), false),
    ("fg-fillmore-aud-listen", [-1207.0, -677.8], [-1208.4, -677.6], Family::Listen, None, false),
    ("fg-fillmore-aud-phone", [-1213.8, -677.1], [-1212.5, -684.0], Family::PhoneBrowse, Some(HeldPropKind::Phone), false),
    // --- Muni 38/38R Geary EB frontage bus stop & Fillmore Center SE storefront ---
    ("fg-eb-stop-near-0", [-1168.0, -683.6], [-1188.4, -687.5], Family::Wait, Some(HeldPropKind::Briefcase), true),
    ("fg-eb-stop-near-1", [-1166.5, -683.8], [-1168.0, -690.5], Family::Call, Some(HeldPropKind::Phone), false),
    // Exact native `eo-props` SE Geary EB `38/38R` Model::TransitShelter (open North, bench center `(-1140.15, -688.35)`)
    ("fg-se-shelter-seat-0", [-1140.7, -688.25], [-1141.7, -695.0], Family::SitBench, Some(HeldPropKind::CoffeeCup), true),
    ("fg-se-shelter-seat-1", [-1139.6, -688.45], [-1140.6, -695.0], Family::SitBenchPhone, Some(HeldPropKind::Phone), true),
    ("fg-se-shelter-wait-0", [-1137.8, -688.7], [-1155.0, -692.0], Family::Wait, Some(HeldPropKind::Briefcase), true),
    // Exact native `eo-props` SE Geary Webster Stop Model::Bench (open North, `(-1109.77, -693.46)`)
    ("fg-eb-stop-seat-0", [-1109.77, -693.46], [-1110.8, -700.0], Family::SitBench, None, true),
    ("fg-eb-stop-wait-0", [-1108.2, -693.8], [-1130.0, -696.5], Family::Wait, Some(HeldPropKind::CoffeeCup), true),
    ("fg-eb-stop-phone-0", [-1111.5, -693.2], [-1112.5, -700.0], Family::PhoneBrowse, Some(HeldPropKind::Phone), false),
    // --- Japantown / Kabuki & Japan Center / Peace Plaza forecourt visitors (NE) ---
    ("fg-jtown-talk-0", [-1155.0, -735.8], [-1153.6, -736.0], Family::Talk, Some(HeldPropKind::GroceryBag), false),
    ("fg-jtown-listen-0", [-1153.6, -736.0], [-1155.0, -735.8], Family::Listen, Some(HeldPropKind::CoffeeCup), false),
    ("fg-jtown-phone-0", [-1146.5, -737.2], [-1148.0, -746.0], Family::PhoneBrowse, Some(HeldPropKind::Phone), false),
    ("fg-jtown-photo-0", [-1136.0, -738.8], [-1115.0, -765.0], Family::Photo, Some(HeldPropKind::Phone), false),
    ("fg-jtown-plaza-talk", [-1134.2, -739.1], [-1132.8, -739.3], Family::Talk, None, false),
    ("fg-jtown-plaza-listen", [-1132.8, -739.3], [-1134.2, -739.1], Family::Listen, Some(HeldPropKind::CoffeeCup), false),
    ("fg-jtown-kino-wait", [-1095.0, -742.5], [-1096.5, -756.0], Family::Wait, Some(HeldPropKind::GroceryBag), false),
];

fn append_fillmore_geary(
    lib: &Library,
    ground: &Ground,
    decks: Option<&Decks>,
    focus: [f64; 3],
    time_s: f64,
    placed: &mut Vec<[f32; 2]>,
    out: &mut Vec<GpuAgent>,
) {
    let casual = resolve_avatar_pool(lib, SF_CASUAL_AVATARS);
    let commuters = resolve_avatar_pool(lib, SF_COMMUTER_AVATARS);
    let joggers = resolve_avatar_pool(lib, SF_JOGGER_AVATARS);

    let walk_neutral = style_or(lib, &["Neutral"]);
    let walk_proud = style_or(lib, &["Proud", "Neutral"]);
    let walk_pockets = style_or(lib, &["HandsInPockets", "Neutral"]);
    let walk_bag = style_or(lib, &["CarryBagRight", "Neutral"]);
    let walk_coffee = style_or(lib, &["CarryCoffeeRight", "Neutral"]);
    let walk_phone = style_or(lib, &["OnPhoneRight", "OnPhoneLeft", "Neutral"]);
    let jog_a = style_or(lib, &["NeutralJog", "ProudJog", "Rushed"]);

    // ======================================================================
    // A. Fillmore Street Bridge Sidewalks (prefer_deck = true, strict wy > 35 m)
    // ======================================================================
    // West sidewalk `1392188645` (N -> S): outward = West (over Geary WB/EB underpass),
    // inward = East (toward Fillmore St roadway).
    // East sidewalk `1392188646` (N -> S): outward = East (over Geary toward Japantown),
    // inward = West (toward Fillmore St roadway).
    let west_outward: [f64; 2] = [-0.9869, 0.1615];
    let west_inward: [f64; 2] = [0.9869, -0.1615];
    let east_outward: [f64; 2] = [0.9878, -0.1560];
    let east_inward: [f64; 2] = [-0.9878, 0.1560];

    let lerp_walk = |pts: &[[f64; 2]], t: f64| -> [f64; 2] {
        [
            pts[0][0] + (pts[1][0] - pts[0][0]) * t,
            pts[0][1] + (pts[1][1] - pts[0][1]) * t,
        ]
    };

    // 1. Muni 22 Fillmore Bridge bus-stop commuters (Photo 11!):
    //    Strict lane separation + generous personal space (`BRIDGE_CLEAR_M = 1.28 m`) so seated
    //    commuters, rail spectators, standing bus riders, and moving walkers/joggers NEVER overlap:
    //    - Outer canopy zone (`west_outward` / `east_outward`): benches, totem checkers, rail viewers,
    //      and waiting commuters spaced >= 2.2 m apart along the shelter.
    //    - Inner curb-side pedestrian aisle: moving walkers, walking pairs, jogger, and dog-walker.
    const BRIDGE_CLEAR_M: f64 = 1.28;
    const BRIDGE_SEAT_CLEAR_M: f64 = 0.90;
    let w_bench_s0 = lerp_walk(FILLMORE_BRIDGE_WEST_WALK, 0.665); // exact West South bench (`lz = +4.65`)
    let w_bench_s1 = lerp_walk(FILLMORE_BRIDGE_WEST_WALK, 0.708); // exact West South bench (`lz = +5.75`, 1.10 m apart)
    let w_bench_n0 = lerp_walk(FILLMORE_BRIDGE_WEST_WALK, 0.289); // exact West North bench (`lz = -5.20`)
    let e_bench_s0 = lerp_walk(FILLMORE_BRIDGE_EAST_WALK, 0.716); // exact East South bench (`lz = +5.20`)
    let e_bench_n0 = lerp_walk(FILLMORE_BRIDGE_EAST_WALK, 0.306); // exact East North bench (`lz = -5.20`)
    let w_stop_d = lerp_walk(FILLMORE_BRIDGE_WEST_WALK, 0.79);    // clear of South bench (0.71) & bin (0.84)
    let w_totem_check = lerp_walk(FILLMORE_BRIDGE_WEST_WALK, 0.14); // checking West NextMuni totem (`z ≈ -8.2`)
    let e_stop_a = lerp_walk(FILLMORE_BRIDGE_EAST_WALK, 0.43);    // clear of North bench (0.31) & talk pair (0.53)
    let e_stop_b = lerp_walk(FILLMORE_BRIDGE_EAST_WALK, 0.80);    // clear of South bench (0.72) & bin (0.85)
    let e_totem_check = lerp_walk(FILLMORE_BRIDGE_EAST_WALK, 0.14); // checking East NextMuni totem

    let yaw_face_road_from_w = yaw_toward(west_inward[0], west_inward[1]);
    let yaw_face_road_from_e = yaw_toward(east_inward[0], east_inward[1]);
    let yaw_north = yaw_toward(-0.155, -0.988);

    // West & East Fillmore Bridge native `eo-props` Model::Bench exact world coordinates (#17, #20, #21):
    // - West North: (-1203.56, -707.70) [local -11.85, -5.20]
    // - West South Pair: (-1202.04, -697.97) [local -11.85, +4.65] & (-1201.87, -696.88) [local -11.85, +5.75]
    // - East North: (-1181.13, -711.22) [local +10.85, -5.20]
    // - East South: (-1179.52, -700.94) [local +10.85, +5.20]
    // Prefer the exact native bench seat when on the real 4.80 m Fillmore Bridge deck, falling back
    // gracefully to `probe_bridge_deck_offset` on narrow synthetic test decks.
    let resolve_bridge_bench = |exact_raw: [f64; 2], walk_pt: [f64; 2], outward: [f64; 2], offsets: &[f64]| -> Option<[f64; 2]> {
        let [ex, ez] = plan(exact_raw);
        if fillmore_bridge_deck_y(ground, decks, ex, ez).is_some() {
            Some(exact_raw)
        } else {
            probe_bridge_deck_offset(ground, decks, walk_pt, outward, offsets)
        }
    };

    // West South bench pair (facing East toward Fillmore St roadway — crisp in 06-fillmore-bridge-ped!)
    if let Some(p) = resolve_bridge_bench([-1202.04, -697.97], w_bench_s0, west_outward, &[1.85, 1.45, 1.05, 0.70, 0.35]) {
        emit_bridge_standing(
            lib, ground, decks, focus, &commuters, 0, "fg-br-muni22-seat-0", p,
            yaw_face_road_from_w, Family::SitBench, time_s, Some(HeldPropKind::CoffeeCup), BRIDGE_SEAT_CLEAR_M, placed, out,
        );
    }
    if let Some(p) = resolve_bridge_bench([-1201.87, -696.88], w_bench_s1, west_outward, &[1.85, 1.45, 1.05, 0.70, 0.35]) {
        emit_bridge_standing(
            lib, ground, decks, focus, &commuters, 1, "fg-br-muni22-seat-1", p,
            yaw_face_road_from_w, Family::SitBenchPhone, time_s, Some(HeldPropKind::Phone), BRIDGE_SEAT_CLEAR_M, placed, out,
        );
    }
    // West North bench commuter + East North & South bench commuters
    if let Some(p) = resolve_bridge_bench([-1203.56, -707.70], w_bench_n0, west_outward, &[1.85, 1.45, 1.05, 0.70, 0.35]) {
        emit_bridge_standing(
            lib, ground, decks, focus, &casual, 10, "fg-br-muni22-seat-wn", p,
            yaw_face_road_from_w, Family::SitBenchPhone, time_s, Some(HeldPropKind::Phone), BRIDGE_SEAT_CLEAR_M, placed, out,
        );
    }
    if let Some(p) = resolve_bridge_bench([-1179.52, -700.94], e_bench_s0, east_outward, &[2.50, 2.00, 1.50, 1.00, 0.50]) {
        emit_bridge_standing(
            lib, ground, decks, focus, &commuters, 11, "fg-br-muni22-seat-es", p,
            yaw_face_road_from_e, Family::SitBench, time_s, None, BRIDGE_SEAT_CLEAR_M, placed, out,
        );
    }
    if let Some(p) = resolve_bridge_bench([-1181.13, -711.22], e_bench_n0, east_outward, &[2.50, 2.00, 1.50, 1.00, 0.50]) {
        emit_bridge_standing(
            lib, ground, decks, focus, &casual, 12, "fg-br-muni22-seat-en", p,
            yaw_face_road_from_e, Family::SitBenchPhone, time_s, Some(HeldPropKind::Phone), BRIDGE_SEAT_CLEAR_M, placed, out,
        );
    }
    // Standing Muni 22 commuters & NextMuni arrival totem checkers (strictly in outer shelter bay!)
    if let Some(p) = probe_bridge_deck_offset(ground, decks, w_stop_d, west_outward, &[1.45, 1.15, 0.85]) {
        emit_bridge_standing(
            lib, ground, decks, focus, &casual, 3, "fg-br-muni22-stand-1", p,
            yaw_face_road_from_w, Family::PhoneBrowse, time_s, Some(HeldPropKind::Phone), BRIDGE_CLEAR_M, placed, out,
        );
    }
    if let Some(p) = probe_bridge_deck_offset(ground, decks, w_totem_check, west_outward, &[1.55, 1.20, 0.85, 0.45]) {
        emit_bridge_standing(
            lib, ground, decks, focus, &commuters, 13, "fg-br-muni22-totem-w", p,
            yaw_north, Family::Wait, time_s, Some(HeldPropKind::Briefcase), BRIDGE_CLEAR_M, placed, out,
        );
    }
    if let Some(p) = probe_bridge_deck_offset(ground, decks, e_stop_a, east_outward, &[2.15, 1.75, 1.35, 0.95]) {
        emit_bridge_standing(
            lib, ground, decks, focus, &commuters, 4, "fg-br-muni22-stand-2", p,
            yaw_face_road_from_e, Family::Call, time_s, Some(HeldPropKind::Phone), BRIDGE_CLEAR_M, placed, out,
        );
    }
    if let Some(p) = probe_bridge_deck_offset(ground, decks, e_stop_b, east_outward, &[2.15, 1.75, 1.35, 0.95]) {
        emit_bridge_standing(
            lib, ground, decks, focus, &casual, 5, "fg-br-muni22-stand-3", p,
            yaw_face_road_from_e, Family::Wait, time_s, Some(HeldPropKind::GroceryBag), BRIDGE_CLEAR_M, placed, out,
        );
    }
    if let Some(p) = probe_bridge_deck_offset(ground, decks, e_totem_check, east_outward, &[2.35, 1.85, 1.35, 0.85]) {
        emit_bridge_standing(
            lib, ground, decks, focus, &casual, 14, "fg-br-muni22-totem-e", p,
            yaw_north, Family::PhoneBrowse, time_s, Some(HeldPropKind::Phone), BRIDGE_CLEAR_M, placed, out,
        );
    }

    // 2. Bridge-railing spectators along the outer west & east blue-glass parapets
    //    facing out over Geary Blvd underpass traffic & Japantown (creating cinematic silhouettes
    //    behind the laminated blue glass in 01-geary-eb-day, 05-geary-wb-approach & 08-closeup!).
    let w_rail_photo = lerp_walk(FILLMORE_BRIDGE_WEST_WALK, 0.41);
    let w_rail_talk = lerp_walk(FILLMORE_BRIDGE_WEST_WALK, 0.51);
    let w_rail_listen = lerp_walk(FILLMORE_BRIDGE_WEST_WALK, 0.57);
    let e_rail_talk = lerp_walk(FILLMORE_BRIDGE_EAST_WALK, 0.53);
    let e_rail_listen = lerp_walk(FILLMORE_BRIDGE_EAST_WALK, 0.595);
    let e_rail_photo = lerp_walk(FILLMORE_BRIDGE_EAST_WALK, 0.23);

    // Photographer facing straight west over Geary Blvd underpass (`04-geary-underpass` hero view!).
    if let Some(p) = probe_bridge_deck_offset(ground, decks, w_rail_photo, west_outward, &[1.75, 1.40, 1.05, 0.70]) {
        emit_bridge_standing(
            lib, ground, decks, focus, &casual, 7, "fg-br-rail-photo-0", p,
            yaw_toward(west_outward[0], west_outward[1]), Family::Photo, time_s, Some(HeldPropKind::Phone), BRIDGE_CLEAR_M, placed, out,
        );
    }
    // West parapet chatting friends overlooking Geary underpass (~1.55 m apart, facing each other)!
    if let Some(p1) = probe_bridge_deck_offset(ground, decks, w_rail_talk, west_outward, &[1.75, 1.40, 1.05, 0.70]) {
        let look_w = [p1[0] + west_outward[0] * 4.0 + 0.4, p1[1] + west_outward[1] * 4.0 + 3.0];
        emit_bridge_standing(
            lib, ground, decks, focus, &casual, 15, "fg-br-rail-wtalk-0", p1,
            yaw_toward(look_w[0] - p1[0], look_w[1] - p1[1]), Family::Talk, time_s, Some(HeldPropKind::CoffeeCup), BRIDGE_CLEAR_M, placed, out,
        );
    }
    if let Some(p2) = probe_bridge_deck_offset(ground, decks, w_rail_listen, west_outward, &[1.75, 1.40, 1.05, 0.70]) {
        let look_w = [p2[0] + west_outward[0] * 4.0 - 0.4, p2[1] + west_outward[1] * 4.0 - 3.0];
        emit_bridge_standing(
            lib, ground, decks, focus, &commuters, 16, "fg-br-rail-wlisten-0", p2,
            yaw_toward(look_w[0] - p2[0], look_w[1] - p2[1]), Family::Listen, time_s, None, BRIDGE_CLEAR_M, placed, out,
        );
    }
    // East parapet pair chatting & photographer looking out over Geary Blvd toward Japantown!
    if let Some(p1) = probe_bridge_deck_offset(ground, decks, e_rail_talk, east_outward, &[2.65, 2.25, 1.85, 1.35]) {
        let look_e = [p1[0] + east_outward[0] * 4.0 + 0.5, p1[1] + east_outward[1] * 4.0 + 3.0];
        emit_bridge_standing(
            lib, ground, decks, focus, &casual, 8, "fg-br-rail-talk-0", p1,
            yaw_toward(look_e[0] - p1[0], look_e[1] - p1[1]), Family::Talk, time_s, Some(HeldPropKind::CoffeeCup), BRIDGE_CLEAR_M, placed, out,
        );
    }
    if let Some(p2) = probe_bridge_deck_offset(ground, decks, e_rail_listen, east_outward, &[2.65, 2.25, 1.85, 1.35]) {
        let look_e = [p2[0] + east_outward[0] * 4.0 - 0.5, p2[1] + east_outward[1] * 4.0 - 3.0];
        emit_bridge_standing(
            lib, ground, decks, focus, &casual, 9, "fg-br-rail-listen-0", p2,
            yaw_toward(look_e[0] - p2[0], look_e[1] - p2[1]), Family::Listen, time_s, None, BRIDGE_CLEAR_M, placed, out,
        );
    }
    if let Some(p3) = probe_bridge_deck_offset(ground, decks, e_rail_photo, east_outward, &[2.65, 2.25, 1.85, 1.35]) {
        emit_bridge_standing(
            lib, ground, decks, focus, &casual, 18, "fg-br-rail-ephoto-0", p3,
            yaw_toward(east_outward[0], east_outward[1]), Family::Photo, time_s, Some(HeldPropKind::Phone), BRIDGE_CLEAR_M, placed, out,
        );
    }

    // 3. Commuters & neighborhood strollers walking N/S in the clear curb-side pedestrian aisle
    //    (explicit world-inward lane offsets so oncoming walkers stay strictly clear of canopy
    //    benches/queues AND pass each other with >= 1.28 m separation).
    struct BridgeWalkSpec {
        path: &'static [[f64; 2]],
        inward_dir: [f64; 2],
        inward_m: f64,
        speed: f64,
        seed_f: f64,
        style: usize,
        prop: Option<HeldPropKind>,
        commuter_pool: bool,
    }
    let bridge_walkers = [
        BridgeWalkSpec { path: FILLMORE_BRIDGE_WEST_WALK, inward_dir: west_inward, inward_m: 0.45, speed: 1.28, seed_f: 0.12, style: walk_coffee, prop: Some(HeldPropKind::CoffeeCup), commuter_pool: true },
        BridgeWalkSpec { path: FILLMORE_BRIDGE_WEST_WALK, inward_dir: west_inward, inward_m: -0.35, speed: 1.42, seed_f: 0.54, style: walk_bag, prop: Some(HeldPropKind::Briefcase), commuter_pool: true },
        BridgeWalkSpec { path: FILLMORE_BRIDGE_WEST_WALK, inward_dir: west_inward, inward_m: 0.35, speed: 1.18, seed_f: 0.80, style: walk_bag, prop: Some(HeldPropKind::GroceryBag), commuter_pool: false },
        BridgeWalkSpec { path: FILLMORE_BRIDGE_EAST_WALK, inward_dir: east_inward, inward_m: -0.45, speed: 1.34, seed_f: 0.22, style: walk_phone, prop: Some(HeldPropKind::Phone), commuter_pool: true },
        BridgeWalkSpec { path: FILLMORE_BRIDGE_EAST_WALK, inward_dir: east_inward, inward_m: -1.15, speed: 1.16, seed_f: 0.68, style: walk_pockets, prop: None, commuter_pool: false },
    ];
    for (i, sp) in bridge_walkers.iter().enumerate() {
        let (pos, fwd, _, travel, _) = ping_pong_along(sp.path, sp.speed, time_s, sp.seed_f, 2.2);
        let raw = [pos[0] + sp.inward_dir[0] * sp.inward_m, pos[1] + sp.inward_dir[1] * sp.inward_m];
        let pool = if sp.commuter_pool { &commuters } else { &casual };
        let key = format!("fg-br-walker-{i}");
        emit_bridge_walker(
            lib, ground, decks, focus, pool, 6 + i, &key, raw,
            yaw_toward(fwd[0], fwd[1]), sp.speed, travel, sp.style, sp.prop, BRIDGE_CLEAR_M, placed, out,
        );
    }

    // 4. Two bridge pairs walking & chatting side-by-side (`0.96 m` shoulder clearance between
    //    partners, strictly `>= BRIDGE_CLEAR_M` from every other person on the bridge).
    let bridge_pairs: [(&[[f64; 2]], [f64; 2], f64, f64, f64, Option<HeldPropKind>); 2] = [
        (FILLMORE_BRIDGE_WEST_WALK, west_inward, 0.15, 1.12, 0.34, Some(HeldPropKind::CoffeeCup)),
        (FILLMORE_BRIDGE_EAST_WALK, east_inward, -0.75, 1.15, 0.86, Some(HeldPropKind::GroceryBag)),
    ];
    for (pi, &(path, in_dir, lane_off, speed, seed_f, pair_prop)) in bridge_pairs.iter().enumerate() {
        let (center, fwd, _, travel, _) = ping_pong_along(path, speed, time_s, seed_f, 2.4);
        let base = [center[0] + in_dir[0] * lane_off, center[1] + in_dir[1] * lane_off];
        let yaw = yaw_toward(fwd[0], fwd[1]);
        let pair_raws = [
            [base[0] - in_dir[0] * 0.48, base[1] - in_dir[1] * 0.48],
            [base[0] + in_dir[0] * 0.48, base[1] + in_dir[1] * 0.48],
        ];
        let clear_of_others = pair_raws.iter().all(|&r| {
            let [wx, wz] = plan(r);
            placed.iter().all(|p| ((wx as f32 - p[0]).hypot(wz as f32 - p[1]) as f64) >= BRIDGE_CLEAR_M)
        });
        if !clear_of_others {
            continue;
        }
        for (si, raw) in pair_raws.into_iter().enumerate() {
            let key = format!("fg-br-pair-{pi}-{si}");
            let (st, prop) = if si == 0 {
                let style = match pair_prop {
                    Some(HeldPropKind::CoffeeCup) => walk_coffee,
                    Some(HeldPropKind::GroceryBag) => walk_bag,
                    _ => walk_neutral,
                };
                (style, pair_prop)
            } else {
                (walk_proud, None)
            };
            emit_bridge_walker(
                lib, ground, decks, focus, &casual, 12 + pi * 2 + si, &key, raw,
                yaw, speed, travel, st, prop, 0.88, placed, out,
            );
        }
    }

    // 5. One athletic jogger jogging smoothly northbound/southbound in the clear curb-side East lane.
    {
        let (pos, fwd, _, travel, _) = ping_pong_along(FILLMORE_BRIDGE_EAST_WALK, 2.75, time_s, 0.44, 2.2);
        let raw = [pos[0] - east_inward[0] * 0.15, pos[1] - east_inward[1] * 0.15];
        emit_bridge_walker(
            lib, ground, decks, focus, &joggers, 0, "fg-br-jogger-0", raw,
            yaw_toward(fwd[0], fwd[1]), 2.75, travel, jog_a, None, BRIDGE_CLEAR_M, placed, out,
        );
    }

    // 6. One resident walking a leashed French bulldog along the wide West Fillmore Bridge sidewalk.
    {
        let (pos, fwd, right, travel, _) = ping_pong_along(FILLMORE_BRIDGE_WEST_WALK, 1.06, time_s, 0.91, 2.6);
        let raw = [pos[0] + west_inward[0] * 0.10, pos[1] + west_inward[1] * 0.10];
        let yaw = yaw_toward(fwd[0], fwd[1]);
        if let Some(owner_idx) = emit_bridge_walker(
            lib, ground, decks, focus, &casual, 17, "fg-br-dogwalker-0", raw,
            yaw, 1.06, travel, walk_neutral, None, BRIDGE_CLEAR_M, placed, out,
        ) {
            emit_bridge_leashed_dog(
                lib, ground, decks, focus, owner_idx, raw, fwd, right, 0.44, yaw, 1.06, travel, out,
            );
        }
    }

    // ======================================================================
    // B. Geary Blvd Upper Frontage Sidewalks, Bus Stops & 4-Corner Life
    //    (prefer_deck = false, strictly clear of Geary expressway trench!)
    // ======================================================================
    // 1. Ground-level standing & seated vignettes (Muni 38/38R WB/EB stops,
    //    4 Fillmore x Geary corners, The Fillmore auditorium, Japantown / Japan Center).
    for (si, &(key, raw, look_raw, fam, prop, use_commuter)) in FILLMORE_GEARY_GROUND_SPOTS.iter().enumerate() {
        let [wx, wz] = plan(raw);
        if !fg_ground_sidewalk_clear(ground, raw, wx, wz) {
            continue;
        }
        let pool = if use_commuter { &commuters } else { &casual };
        let yaw = yaw_toward(look_raw[0] - raw[0], look_raw[1] - raw[1]);
        emit_standing(
            lib, ground, decks, focus, pool, 8 + si, key, raw,
            yaw, fam, time_s, prop, false, CROWD_CLEAR_M, placed, out,
        );
    }

    // 2. Strollers & shoppers moving along outer building-side Geary frontage sidewalks
    //    and North Fillmore St approaches (NW/NE/SW/SE).
    struct FrontageWalkSpec {
        path: &'static [[f64; 2]],
        speed: f64,
        seed_f: f64,
        style: usize,
        prop: Option<HeldPropKind>,
        commuter_pool: bool,
    }
    let frontage_walkers = [
        FrontageWalkSpec { path: FG_NW_GEARY_WB_WALK, speed: 1.22, seed_f: 0.14, style: walk_bag, prop: Some(HeldPropKind::GroceryBag), commuter_pool: false },
        FrontageWalkSpec { path: FG_NW_GEARY_WB_WALK, speed: 1.36, seed_f: 0.45, style: walk_coffee, prop: Some(HeldPropKind::CoffeeCup), commuter_pool: true },
        FrontageWalkSpec { path: FG_NW_GEARY_WB_WALK, speed: 1.18, seed_f: 0.78, style: walk_pockets, prop: None, commuter_pool: false },
        FrontageWalkSpec { path: FG_NE_GEARY_WB_WALK, speed: 1.24, seed_f: 0.19, style: walk_bag, prop: Some(HeldPropKind::GroceryBag), commuter_pool: false },
        FrontageWalkSpec { path: FG_NE_GEARY_WB_WALK, speed: 1.32, seed_f: 0.55, style: walk_phone, prop: Some(HeldPropKind::Phone), commuter_pool: true },
        FrontageWalkSpec { path: FG_NE_GEARY_WB_WALK, speed: 2.65, seed_f: 0.82, style: jog_a, prop: None, commuter_pool: false },
        FrontageWalkSpec { path: FG_SW_GEARY_EB_WALK, speed: 1.26, seed_f: 0.24, style: walk_pockets, prop: None, commuter_pool: false },
        FrontageWalkSpec { path: FG_SW_GEARY_EB_WALK, speed: 1.34, seed_f: 0.68, style: walk_coffee, prop: Some(HeldPropKind::CoffeeCup), commuter_pool: true },
        FrontageWalkSpec { path: FG_SE_GEARY_EB_WALK, speed: 1.38, seed_f: 0.30, style: walk_bag, prop: Some(HeldPropKind::Briefcase), commuter_pool: true },
        FrontageWalkSpec { path: FG_SE_GEARY_EB_WALK, speed: 1.20, seed_f: 0.72, style: walk_bag, prop: Some(HeldPropKind::GroceryBag), commuter_pool: false },
        FrontageWalkSpec { path: FG_NW_FILLMORE_WALK, speed: 1.28, seed_f: 0.27, style: walk_coffee, prop: Some(HeldPropKind::CoffeeCup), commuter_pool: false },
        FrontageWalkSpec { path: FG_NE_FILLMORE_WALK, speed: 1.20, seed_f: 0.78, style: walk_proud, prop: None, commuter_pool: false },
    ];
    for (wi, sp) in frontage_walkers.iter().enumerate() {
        let (pos, fwd, _, travel, _) = ping_pong_along(sp.path, sp.speed, time_s, sp.seed_f, 3.0);
        let [wx, wz] = plan(pos);
        if !fg_ground_sidewalk_clear(ground, pos, wx, wz) {
            continue;
        }
        let pool = if sp.commuter_pool { &commuters } else { &casual };
        let key = format!("fg-frontage-walk-{wi}");
        emit_walker(
            lib, ground, decks, focus, pool, 14 + wi, &key, pos,
            yaw_toward(fwd[0], fwd[1]), sp.speed, travel, sp.style, sp.prop, false, CROWD_CLEAR_M, placed, out,
        );
    }
}

/// Append grounded, lively neighborhood pedestrians, handheld props, and leashed dogs
/// for whichever of the 10 surveyed SF corridors lies within range of `focus`.
///
/// No-op when `--no-corridor-life` is set or when `focus` is outside all 10 corridors.
pub fn append_people(
    lib: &Library,
    ground: &Ground,
    decks: Option<&Decks>,
    focus: [f64; 3],
    time_s: f64,
    out: &mut Vec<GpuAgent>,
) {
    if !enabled() || lib.meta.people_models.is_empty() {
        return;
    }

    let mut active = CORRIDORS.iter().filter(|c| c.active(focus)).peekable();
    if active.peek().is_none() {
        return;
    }

    // Collect existing pedestrian positions in `out` so curated corridor people never overlap simulated walkers.
    let mut placed: Vec<[f32; 2]> = out
        .iter()
        .filter(|a| lib.models.get(a.model as usize).is_some_and(|m| m.class == eo_agents::CLASS_PERSON))
        .map(|a| [a.pos[0], a.pos[2]])
        .collect();

    for corridor in active {
        (corridor.append)(lib, ground, decks, focus, time_s, &mut placed, out);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use eo_agents::corridor_life::{clear_override, set_enabled};

    #[test]
    fn approaching_walkers_warm_their_footing_before_they_appear() {
        let hill = CORRIDORS.iter().find(|c| c.centre == RUSSIAN_HILL_CENTER_RAW).unwrap();
        let centre = DVec2::from(plan(hill.centre));
        let r = hill.radius * eo_data::groundscale::scale().max(0.5);
        let eye = centre + DVec2::X * (r + 10.0);
        assert!(!hill.active([eye.x, eye.y, 0.0]));
        assert!(hill.approaching(eye, -DVec2::X * 20.0, None));
        assert!(!hill.approaching(eye, DVec2::X * 20.0, None));
        assert!(!hill.approaching(eye, DVec2::Y * 20.0, None));
        assert!(!hill.approaching(eye, -DVec2::X * 5.0, None));
        assert!(!hill.approaching(centre, DVec2::X * 20.0, None));

        // Include the two grade probes and both ends of each walk at
        // arbitrary motion phases, even when they cross a tile boundary.
        let tiles = hill.surfaces().surfaces;
        for path in [HYDE_WEST_LOWER, HYDE_EAST_LOWER, HYDE_EAST_UPPER, HYDE_WEST_UPPER] {
            for &end in [path.first().unwrap(), path.last().unwrap()] {
                let [x, z] = plan(end);
                assert!(tiles.contains(&eo_street::tile_key(x, z)));
            }
            for i in 0..=100 {
                let (p, fwd, _) = sample_polyline(path, polyline_len(path) * i as f64 / 100., false);
                let [x, z] = plan(p);
                for d in [-0.75, 0.0, 0.75] {
                    assert!(tiles.contains(&eo_street::tile_key(x + d * fwd[0], z + d * fwd[1])));
                }
            }
        }
    }

    #[test]
    fn shot_agents_footing_retains_live_prediction_and_request_throttle() {
        let (tx, rx) = std::sync::mpsc::sync_channel(1);
        let live = FootingPrefetch {
            tx, prediction: WorldSnapshot { last: [1., 2.], has_last: true, ..Default::default() },
            requested: [Some(std::time::Instant::now()); CORRIDORS.len()],
        };
        let job = live.for_shot();
        assert_eq!(job.prediction, WorldSnapshot::default());
        assert!(job.requested.iter().all(Option::is_none));
        job.tx.try_send(0).unwrap();
        assert_eq!(rx.try_recv().unwrap(), 0);
        assert!(live.prediction.has_last && live.requested.iter().all(Option::is_some));
    }

    #[test]
    fn footing_prefetch_anticipates_a_bend_without_extending_its_reach() {
        let hill = CORRIDORS.iter().position(|c| c.centre == RUSSIAN_HILL_CENTER_RAW).unwrap();
        let centre = DVec2::from(plan(CORRIDORS[hill].centre));
        let r = CORRIDORS[hill].radius * eo_data::groundscale::scale().max(0.5);
        // The last step runs parallel to the edge, 40 m outside. A
        // continuing gentle turn reaches the hill within two seconds.
        let requested = |offset: f64, previous: DVec2| {
            let (tx, rx) = std::sync::mpsc::sync_channel(CORRIDORS.len());
            let mut prefetch = FootingPrefetch { tx, prediction: WorldSnapshot::default(), requested: [None; CORRIDORS.len()] };
            let eye = centre + DVec2::new(-offset, r + 40.0);
            let last = eye - DVec2::X * 4.0;
            for p in [last - previous, last, eye] {
                let focus = [p.x, p.y, 0.0];
                assert!(!CORRIDORS[hill].active(focus));
                prefetch.update(focus, 0.02);
            }
            rx.try_iter().any(|i| i == hill)
        };
        let turning = DVec2::new(4.0, 0.024);
        assert!(requested(400.0, turning));
        assert!(!requested(400.0, DVec2::X * 4.0));
        assert!(!requested(400.0, DVec2::new(4.0, -0.024)));
        assert!(!requested(400.0, turning * eo_street::STREET_TILE_M));
        assert!(!requested(400.0 + r, turning));
    }

    #[test]
    fn active_near_gates_all_four_corridors_and_respects_kill_switch() {
        set_enabled(true);
        for c_raw in [
            EMBARCADERO_CENTER_RAW,
            MARKET_CENTER_RAW,
            RUSSIAN_HILL_CENTER_RAW,
            FILBERT_STEPS_CENTER_RAW,
            VALENCIA_CENTER_RAW,
            ALAMO_SQUARE_CENTER_RAW,
            NORTH_BEACH_CENTER_RAW,
            NOB_HILL_CENTER_RAW,
            UNION_SQUARE_CENTER_RAW,
            FILLMORE_GEARY_CENTER_RAW,
        ] {
            let c = plan(c_raw);
            assert!(active_near([c[0], c[1], 0.0]), "should activate at {c_raw:?}");
        }
        // Far from all 5 corridors (e.g., Sunset District / Ocean Beach / Folsom bench / Geary west bench).
        let far = plan([-5500.0, 200.0]);
        assert!(!active_near([far[0], far[1], 0.0]), "inactive far from corridors");
        let folsom_bench = plan([800.0, -500.0]);
        assert!(!active_near([folsom_bench[0], folsom_bench[1], 0.0]), "inactive at Folsom bench");
        let geary_west_bench = plan([-1600.0, -650.0]);
        assert!(!active_near([geary_west_bench[0], geary_west_bench[1], 0.0]), "inactive at Geary west bench start");

        set_enabled(false);
        for c_raw in [
            EMBARCADERO_CENTER_RAW,
            MARKET_CENTER_RAW,
            RUSSIAN_HILL_CENTER_RAW,
            FILBERT_STEPS_CENTER_RAW,
            VALENCIA_CENTER_RAW,
            ALAMO_SQUARE_CENTER_RAW,
            NORTH_BEACH_CENTER_RAW,
            NOB_HILL_CENTER_RAW,
            UNION_SQUARE_CENTER_RAW,
            FILLMORE_GEARY_CENTER_RAW,
        ] {
            let c = plan(c_raw);
            assert!(!active_near([c[0], c[1], 0.0]), "inactive when --no-corridor-life is set");
        }
        clear_override();
    }

    #[test]
    fn ferry_promenade_lanes_clear_cafe_patios_and_ribbon_of_light() {
        // Cafe patios occupy v <= 3.78 m; Ribbon of Light occupies v = 12.0..14.6 m.
        let p_facade = ferry_uv_raw(100.0, 0.0);
        let p_prom = ferry_uv_raw(100.0, 8.5);
        let dist = (p_prom[0] - p_facade[0]).hypot(p_prom[1] - p_facade[1]);
        assert!((dist - 8.5).abs() < 1e-6, "orthogonal distance v=8.5 m");
        // Verify outward normal points WSW (negative x, positive z relative to Ferry facade).
        assert!(p_prom[0] < p_facade[0] && p_prom[1] > p_facade[1], "promenade lies WSW of west facade");
    }

    #[test]
    fn filbert_steps_waypoints_stay_inside_surveyed_corridor_and_progress_west() {
        for flight in [FILBERT_LOWER_CONCRETE, FILBERT_WOODEN_STEPS, FILBERT_UPPER_CONCRETE] {
            assert!(polyline_len(flight) > 30.0, "flight has real span");
            assert!(
                flight.first().unwrap()[0] > flight.last().unwrap()[0],
                "Filbert Steps flights ascend East -> West (decreasing X)"
            );
        }
    }

    #[test]
    fn all_four_corridors_emit_grounded_people_props_and_dogs_on_real_sf_data() {
        let people = eo_agents::library::PeopleSource::from_env();
        if matches!(people, eo_agents::library::PeopleSource::Off) {
            eprintln!("corridor_life: no Rocketbox copy in external/people; skipped");
            return;
        }
        let paths = eo_data::DataPaths::discover().expect("repo paths");
        let city = eo_data::City::load(&paths).expect("sf-city.json.gz");
        let elev = eo_data::ElevationGrid::load(&paths).expect("sf-elevation.bin.gz");
        let ground = Ground::Elevation(std::sync::Arc::new(elev));
        let rings: Vec<Vec<[f64; 2]>> = city
            .buildings
            .iter()
            .map(|b| b.ring.iter().map(|p| [p[0] as f64, p[1] as f64]).collect())
            .collect();
        let bldgs = eo_street::BuildingIndex::new(rings);

        let cook = eo_agents::library::CookOptions {
            steady_heads: true,
            more_idles: true,
            realistic_gait: true,
            corridor_life: true,
            npc_hero_gait: true,
            ..Default::default()
        };
        let lib = eo_agents::library::Library::load_opts(
            &paths.repo_root,
            Some(&eo_assets::default_cache_dir()),
            &people,
            cook,
        )
        .expect("cook agent library with corridor_life");
        assert!(lib.meta.motion.corridor_life);
        assert!(lib.meta.motion.uphill_style.is_some());
        assert!(lib.meta.motion.downhill_style.is_some());
        assert!(lib.meta.motion.stair_climb_style.is_some());
        assert!(lib.meta.motion.stair_descend_style.is_some());
        assert!(lib.meta.motion.carry_bag_style.is_some());
        assert!(lib.meta.motion.carry_coffee_style.is_some());
        assert!(!lib.meta.handheld_prop_models.is_empty());
        assert!(lib.creature(eo_agents::creatures::BULLDOG.name).is_some());
        assert!(lib.meta.leash_model.is_some());

        set_enabled(true);
        let corridors = [
            ("embarcadero", EMBARCADERO_CENTER_RAW, 16usize, true),
            ("market_street", MARKET_CENTER_RAW, 14usize, false),
            ("russian_hill", RUSSIAN_HILL_CENTER_RAW, 12usize, true),
            ("filbert_steps", FILBERT_STEPS_CENTER_RAW, 12usize, false),
            ("valencia", VALENCIA_CENTER_RAW, 12usize, true),
            ("alamo_square", ALAMO_SQUARE_CENTER_RAW, 11usize, true),
            ("north_beach", NORTH_BEACH_CENTER_RAW, 12usize, true),
            ("nob_hill", NOB_HILL_CENTER_RAW, 12usize, true),
            ("union_square", UNION_SQUARE_CENTER_RAW, 12usize, false),
        ];
        for (name, center_raw, min_people, expect_dog) in corridors {
            let c = plan(center_raw);
            let focus = [c[0] + 40.0, c[1] + 40.0, 0.0];
            let mut out = Vec::new();
            append_people(&lib, &ground, None, focus, 2.5, &mut out);
            let people_agents: Vec<&GpuAgent> = out
                .iter()
                .filter(|a| lib.models.get(a.model as usize).is_some_and(|m| m.class == eo_agents::CLASS_PERSON))
                .collect();
            assert!(
                people_agents.len() >= min_people,
                "{name}: expected >= {min_people} people, got {}",
                people_agents.len()
            );
            let dog_agents: Vec<&GpuAgent> = out
                .iter()
                .filter(|a| lib.creature(eo_agents::creatures::BULLDOG.name).is_some_and(|d| d.model == a.model))
                .collect();
            if expect_dog {
                assert!(!dog_agents.is_empty(), "{name}: expected skinned bulldog on leash");
                let has_leash = out.iter().any(|a| Some(a.model) == lib.meta.leash_model);
                assert!(has_leash, "{name}: expected catenary leash segments");
            }
            for d in &dog_agents {
                assert!(d.pos.iter().all(|v| v.is_finite()), "{name}: finite dog pos");
                let qlen = (d.rot[0] * d.rot[0] + d.rot[1] * d.rot[1] + d.rot[2] * d.rot[2] + d.rot[3] * d.rot[3]).sqrt();
                assert!((qlen - 1.0).abs() < 1e-3, "{name}: unit dog quaternion {qlen}");
                let gy = surface_y(&ground, None, d.pos[0] as f64, d.pos[2] as f64, false) as f32;
                assert!(
                    (d.pos[1] - gy).abs() < 0.02,
                    "{name}: bulldog grounded at y={:.3} vs ground={:.3}",
                    d.pos[1],
                    gy
                );
                assert!(
                    !bldgs.contains(d.pos[0] as f64, d.pos[2] as f64),
                    "{name}: bulldog at ({:.1}, {:.1}) must not sit inside a building footprint",
                    d.pos[0],
                    d.pos[2]
                );
            }
            for a in &people_agents {
                assert!(a.pos.iter().all(|v| v.is_finite()), "{name}: finite pos");
                assert!(a.rot.iter().all(|v| v.is_finite()), "{name}: finite rot");
                let qlen = (a.rot[0] * a.rot[0] + a.rot[1] * a.rot[1] + a.rot[2] * a.rot[2] + a.rot[3] * a.rot[3]).sqrt();
                assert!((qlen - 1.0).abs() < 1e-3, "{name}: unit quaternion {qlen}");
                let gy = surface_y(&ground, None, a.pos[0] as f64, a.pos[2] as f64, false) as f32;
                assert!(
                    (a.pos[1] - gy).abs() < 0.02,
                    "{name}: person grounded at y={:.3} vs ground={:.3}",
                    a.pos[1],
                    gy
                );
                assert!(
                    !bldgs.contains(a.pos[0] as f64, a.pos[2] as f64),
                    "{name}: person at ({:.1}, {:.1}) must not sit inside a building footprint",
                    a.pos[0],
                    a.pos[2]
                );
                // Every moving corridor walker must keep `steer == 0.0` (never >= 1.0) so `ag_pose`
                // and `sky_velocity.wgsl::ag_prev_world` stay 100% velocity-coherent (zero TAA smear)
                // and active gait weights apply cleanly.
                assert!(
                    a.steer == 0.0,
                    "{name}: person must emit steer=0.0 for active gait & zero TAA smear (got steer={}, speed={})",
                    a.steer,
                    a.speed
                );
                if a.speed > 0.0 {
                    assert!(
                        a.speed >= 0.60,
                        "{name}: moving walker speed {:.2} m/s must stay >= 0.60 for full walk weight",
                        a.speed
                    );
                }
                // Curated SF avatars must never include traditional robes, neon outliers, or sports uniforms.
                let mname = lib.meta.model_names.get(a.model as usize).map(String::as_str).unwrap_or("");
                assert!(
                    eo_agents::corridor_life::is_everyday_sf_avatar(mname),
                    "{name}: unexpected avatar {mname}"
                );
            }
        }

        // Kill switch `--no-corridor-life` emits zero agents everywhere.
        set_enabled(false);
        for center_raw in [
            EMBARCADERO_CENTER_RAW,
            MARKET_CENTER_RAW,
            RUSSIAN_HILL_CENTER_RAW,
            FILBERT_STEPS_CENTER_RAW,
            VALENCIA_CENTER_RAW,
            ALAMO_SQUARE_CENTER_RAW,
            NORTH_BEACH_CENTER_RAW,
            NOB_HILL_CENTER_RAW,
            UNION_SQUARE_CENTER_RAW,
        ] {
            let c = plan(center_raw);
            let mut out = Vec::new();
            append_people(&lib, &ground, None, [c[0], c[1], 0.0], 2.5, &mut out);
            assert!(out.is_empty(), "--no-corridor-life must emit zero agents");
        }
        clear_override();
    }

    #[test]
    fn russian_hill_asymmetric_ping_pong_stays_continuous_across_turnarounds_at_large_time() {
        let base_speed = 1.26f64;
        let up_speed = base_speed * slope_pace_factor(0.19) as f64;
        let dn_speed = base_speed * slope_pace_factor(-0.19) as f64;
        let dt = 0.1f64;
        for &pts in &[HYDE_WEST_LOWER, HYDE_EAST_LOWER, HYDE_EAST_UPPER, HYDE_WEST_UPPER] {
            let mut prev = asymmetric_ping_pong_along(pts, up_speed, dn_speed, 450.0, 0.22, 4.0);
            for step in 1..=2500 {
                let t = 450.0 + step as f64 * dt;
                let cur = asymmetric_ping_pong_along(pts, up_speed, dn_speed, t, 0.22, 4.0);
                let dist = (cur.0[0] - prev.0[0]).hypot(cur.0[1] - prev.0[1]);
                let dtravel = (cur.3 - prev.3).abs();
                assert!(
                    dist <= base_speed * dt * 1.15,
                    "teleport detected at t={t:.1}s: dist={dist:.3} m (max {:.3} m)",
                    base_speed * dt * 1.15
                );
                assert!(
                    dtravel <= base_speed * dt * 1.15,
                    "odometer jump at t={t:.1}s: dtravel={dtravel:.3} m"
                );
                prev = cur;
            }
        }
    }

    #[test]
    fn filbert_steps_selects_flat_walk_on_level_landings_and_stair_cycles_on_flights() {
        assert_eq!(select_stair_style(0.0, 10, 11, 0), 0, "level Grace Marchant landing uses flat walk");
        assert_eq!(select_stair_style(0.09, 10, 11, 0), 0, "shallow ramp uses flat walk");
        assert_eq!(select_stair_style(-0.08, 10, 11, 0), 0, "shallow landing descent uses flat walk");
        assert_eq!(select_stair_style(0.33, 10, 11, 0), 10, "ascending wooden stairs uses StairClimb");
        assert_eq!(select_stair_style(-0.33, 10, 11, 0), 11, "descending wooden stairs uses StairDescend");
        assert_eq!(stair_tread_clearance_m(0.0, true), 0.0, "flat landing needs zero vertical offset");
        assert_eq!(stair_tread_clearance_m(0.33, false), 0.0, "without stair deck mesh, no offset");
        assert!((stair_tread_clearance_m(0.33, true) - 0.032).abs() < 1e-6, "ascending stair deck clears plank nosing");
        assert!((stair_tread_clearance_m(-0.33, true) - 0.032).abs() < 1e-6, "descending stair deck clears plank nosing");
    }

    #[test]
    fn surface_y_grounds_on_decks_for_all_corridors_without_snapping_to_high_viaducts() {
        // Synthetic flat street at y=10.0 with a Muni boarding island / stepped stair deck at y=10.35
        // and an overhead freeway deck at y=22.0.
        let flat = Ground::Flat;
        let island_tri = [
            [-5.0f32, 0.35, -5.0],
            [5.0f32, 0.35, -5.0],
            [0.0f32, 0.35, 5.0],
        ];
        let decks = Decks::new(vec![island_tri]);
        // Street mode (`prefer_deck = false`) still snaps cleanly onto +0.35 m island/stair deck!
        assert!(
            (surface_y(&flat, Some(&decks), 0.0, 0.0, false) - 0.35).abs() < 1e-4,
            "street corridors must ground onto Muni islands and stepped sidewalk flights"
        );
        // Overhead viaduct at y=12.0 m is ignored in street mode (`ceiling = base + 1.5 m`).
        let high_tri = [
            [-5.0f32, 12.0, -5.0],
            [5.0f32, 12.0, -5.0],
            [0.0f32, 12.0, 5.0],
        ];
        let high_decks = Decks::new(vec![high_tri]);
        assert!(
            surface_y(&flat, Some(&high_decks), 0.0, 0.0, false).abs() < 1e-4,
            "street corridors must never snap to overhead viaducts"
        );
    }

    #[test]
    fn filbert_steps_landings_clear_stair_edges_and_skip_without_deck_support() {
        // Surveyed `filbert_steps.rs` trimmed deck ribbons & half-widths:
        // - Napier Lane boardwalk (`NAPIER_LANE_PTS` trimmed 1.15 m, hw = 0.841 m)
        // - Darrell Place walkway (`DARRELL_PLACE_PTS` trimmed 1.15 m, hw = 0.860 m)
        // - Grace Marchant Garden wooden dogleg (hw = 1.079 m)
        // - Upper concrete garden walk (hw = 0.914 m)
        let trim_start = |a: [f64; 2], b: [f64; 2], trim_m: f64| -> [f64; 2] {
            let l = (b[0] - a[0]).hypot(b[1] - a[1]);
            let t = trim_m / l;
            [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t]
        };
        let nap0 = trim_start([1373.91, -2664.65], [1371.27, -2671.66], 1.15);
        let dar0 = trim_start([1333.00, -2659.14], [1332.15, -2663.85], 1.15);
        let ribbons: &[(&str, [f64; 2], [f64; 2], f64)] = &[
            ("napier", nap0, [1371.27, -2671.66], 0.841),
            ("darrell", dar0, [1332.15, -2663.85], 0.860),
            ("dogleg", [1333.00, -2659.14], [1334.33, -2650.56], 1.079),
            ("upper-flat", [1232.42, -2634.47], [1227.47, -2634.47], 0.914),
            ("upper-top", [1224.28, -2636.00], [1210.88, -2628.45], 0.914),
        ];
        let wooden_main_lower: &[[f64; 2]] = &[
            [1378.92, -2665.63],
            [1373.91, -2664.65],
            [1360.04, -2663.43],
            [1333.00, -2659.14],
        ];
        let seg_dist = |p: [f64; 2], a: [f64; 2], b: [f64; 2]| -> (f64, f64, f64) {
            let (dx, dz) = (b[0] - a[0], b[1] - a[1]);
            let l = dx.hypot(dz);
            let t_raw = ((p[0] - a[0]) * dx + (p[1] - a[1]) * dz) / (l * l);
            let t = t_raw.clamp(0.0, 1.0);
            let d = (p[0] - (a[0] + t * dx)).hypot(p[1] - (a[1] + t * dz));
            (d, t_raw, (t_raw * l).min((1.0 - t_raw) * l))
        };

        // Build elevated `y = 2.0 m` synthetic walkable deck triangles for all 5 ribbons.
        let mut tris: Vec<[[f32; 3]; 3]> = Vec::new();
        for &(_, a_raw, b_raw, hw) in ribbons {
            let a = plan(a_raw);
            let b = plan(b_raw);
            let (dx, dz) = (b[0] - a[0], b[1] - a[1]);
            let l = dx.hypot(dz);
            let (rx, rz) = (-dz / l * hw, dx / l * hw);
            let p0 = [(a[0] - rx) as f32, 2.0, (a[1] - rz) as f32];
            let p1 = [(a[0] + rx) as f32, 2.0, (a[1] + rz) as f32];
            let p2 = [(b[0] + rx) as f32, 2.0, (b[1] + rz) as f32];
            let p3 = [(b[0] - rx) as f32, 2.0, (b[1] - rz) as f32];
            tris.push([p0, p1, p2]);
            tris.push([p0, p2, p3]);
        }
        let decks = Decks::new(tris);
        let flat = Ground::Flat;

        for (i, &(raw, _, _, _)) in FILBERT_LANDINGS.iter().enumerate() {
            // Every landing actor must sit strictly inside a surveyed deck with >= 0.70 m edge margin
            // and >= 1.50 m inside its trimmed endpoints.
            let best_margin = ribbons
                .iter()
                .filter_map(|&(_, a, b, hw)| {
                    let (d, tr, end_m) = seg_dist(raw, a, b);
                    (tr >= 0.0 && tr <= 1.0 && end_m >= 1.50).then_some(hw - d)
                })
                .fold(f64::NEG_INFINITY, f64::max);
            assert!(
                best_margin >= 0.70,
                "FILBERT_LANDINGS[{i}] at {raw:?} lacks >= 0.70 m inward deck margin (got {best_margin:.3} m)"
            );
            // Branch-walkway landings [0] & [1] must also clear the main wooden stair stringer by >= 2.2 m.
            if i <= 1 {
                let stair_d = wooden_main_lower
                    .windows(2)
                    .map(|w| seg_dist(raw, w[0], w[1]).0)
                    .fold(f64::INFINITY, f64::min);
                assert!(
                    stair_d - 0.951 >= 2.20,
                    "FILBERT_LANDINGS[{i}] too close to wooden stair stringer ({:.2} m)",
                    stair_d - 0.951
                );
            }
            // Must resolve to elevated deck `y = 2.0 m` via `deck_surface_y`.
            let [wx, wz] = plan(raw);
            let y = deck_surface_y(&flat, Some(&decks), wx, wz)
                .unwrap_or_else(|| panic!("FILBERT_LANDINGS[{i}] missing deck support"));
            assert!((y - 2.0).abs() < 1e-4, "FILBERT_LANDINGS[{i}] grounded to {y}, expected 2.0");
        }

        // Regression: the former Napier stair-edge seam `[1373.4, -2665.6]` has NO deck support
        // and is therefore skipped instead of falling back to raw terrain under the stairs.
        let [bx, bz] = plan([1373.4, -2665.6]);
        assert!(
            deck_surface_y(&flat, Some(&decks), bx, bz).is_none(),
            "off-deck seam point must return None from deck_surface_y so it is skipped"
        );
    }

    #[test]
    fn style_prefer_vicon_uses_hold_archetypes_when_npc_hero_gait_is_on_and_falls_back_when_off() {
        let mut lib = Library::default();
        lib.meta.motion.styles = vec![
            eo_agents::motion::StyleMeta { name: "Neutral".into(), ..Default::default() },
            eo_agents::motion::StyleMeta { name: "NeutralJog".into(), ..Default::default() },
            eo_agents::motion::StyleMeta { name: "Rushed".into(), ..Default::default() },
            eo_agents::motion::StyleMeta { name: "HoldWalkStroll".into(), ..Default::default() },
            eo_agents::motion::StyleMeta { name: "HoldWalkBrisk".into(), ..Default::default() },
            eo_agents::motion::StyleMeta { name: "HoldRunEasyJog".into(), ..Default::default() },
        ];
        // When `--npc-hero-gait` is off, corridor walkers fall back to legacy 100STYLE names.
        lib.meta.motion.npc_hero_gait = false;
        assert_eq!(style_prefer_vicon(&lib, &["HoldWalkStroll"], &["Neutral"]), 0);
        assert_eq!(style_prefer_vicon(&lib, &["HoldRunEasyJog"], &["NeutralJog", "Rushed"]), 1);
        assert_eq!(style_prefer_vicon(&lib, &["HoldWalkBrisk"], &["Rushed", "Neutral"]), 2);

        // When `--npc-hero-gait` is on, corridor walkers select the Vicon 120 Hz HOLD archetypes.
        lib.meta.motion.npc_hero_gait = true;
        assert_eq!(style_prefer_vicon(&lib, &["HoldWalkStroll"], &["Neutral"]), 3);
        assert_eq!(style_prefer_vicon(&lib, &["HoldWalkBrisk"], &["Rushed", "Neutral"]), 4);
        assert_eq!(style_prefer_vicon(&lib, &["HoldRunEasyJog"], &["NeutralJog", "Rushed"]), 5);
    }

    #[test]
    fn fillmore_geary_ground_spots_and_walks_stay_outside_depressed_trench() {
        // Points inside the depressed Geary expressway trench must be flagged by `in_geary_trench_raw`.
        for trench_pt in [
            [-1191.1, -704.0], // directly under Fillmore Bridge center
            [-1200.0, -706.0], // WB expressway underpass
            [-1185.0, -698.0], // EB expressway underpass
            [-1240.0, -696.0], // western depressed cut
            [-1140.0, -712.0], // eastern depressed cut
        ] {
            assert!(
                in_geary_trench_raw(trench_pt),
                "expected {trench_pt:?} to be inside depressed Geary expressway trench"
            );
        }

        // Every ground-level standing/seated Fillmore & Geary vignette must stay strictly outside the trench.
        for &(key, raw, _, _, _, _) in &FILLMORE_GEARY_GROUND_SPOTS {
            assert!(
                !in_geary_trench_raw(raw),
                "ground spot {key} at {raw:?} must never lie inside Geary expressway trench"
            );
        }

        // Every ground-level Fillmore & Geary walk polyline must stay strictly outside the trench at all samples.
        for (name, path) in [
            ("FG_NW_GEARY_WB_WALK", FG_NW_GEARY_WB_WALK),
            ("FG_NE_GEARY_WB_WALK", FG_NE_GEARY_WB_WALK),
            ("FG_SW_GEARY_EB_WALK", FG_SW_GEARY_EB_WALK),
            ("FG_SE_GEARY_EB_WALK", FG_SE_GEARY_EB_WALK),
            ("FG_NW_FILLMORE_WALK", FG_NW_FILLMORE_WALK),
            ("FG_NE_FILLMORE_WALK", FG_NE_FILLMORE_WALK),
        ] {
            for k in 0..=20 {
                let t = k as f64 / 20.0;
                let raw = [
                    path[0][0] + (path[1][0] - path[0][0]) * t,
                    path[0][1] + (path[1][1] - path[0][1]) * t,
                ];
                assert!(
                    !in_geary_trench_raw(raw),
                    "{name} sample t={t:.2} at {raw:?} must stay outside depressed Geary trench"
                );
            }
        }
    }

    #[test]
    fn fillmore_bridge_deck_guard_rejects_trench_floor_and_probes_outer_edge() {
        let paths = eo_data::DataPaths::discover().expect("repo paths");
        let elev = eo_data::ElevationGrid::load(&paths).expect("sf-elevation.bin.gz");
        let ground = Ground::Elevation(std::sync::Arc::new(elev));
        let mid_raw = [-1200.62, -702.55];
        let [mx, mz] = plan(mid_raw);
        let low_y = (32.0 * eo_data::groundscale::height_scale()) as f32;
        let high_y = (38.3 * eo_data::groundscale::height_scale()) as f32;
        let make_deck = |y: f32, hw: f64| {
            let a = plan(FILLMORE_BRIDGE_WEST_WALK[0]);
            let b = plan(FILLMORE_BRIDGE_WEST_WALK[1]);
            let (dx, dz) = (b[0] - a[0], b[1] - a[1]);
            let l = dx.hypot(dz);
            let hws = hw * eo_data::groundscale::scale();
            let (rx, rz) = (-dz / l * hws, dx / l * hws);
            let p0 = [(a[0] - rx) as f32, y, (a[1] - rz) as f32];
            let p1 = [(a[0] + rx) as f32, y, (a[1] + rz) as f32];
            let p2 = [(b[0] + rx) as f32, y, (b[1] + rz) as f32];
            let p3 = [(b[0] - rx) as f32, y, (b[1] - rz) as f32];
            Decks::new(vec![[p0, p1, p2], [p0, p2, p3]])
        };
        // No deck or a low 32 m trench-floor deck must be rejected by `fillmore_bridge_deck_y`.
        assert!(fillmore_bridge_deck_y(&ground, None, mx, mz).is_none());
        let low_deck = make_deck(low_y, 2.0);
        assert!(fillmore_bridge_deck_y(&ground, Some(&low_deck), mx, mz).is_none());

        // Elevated 38.3 m bridge sidewalk deck resolves cleanly and outer-edge probe respects the +0.35 m margin.
        let high_deck = make_deck(high_y, 1.5);
        let y = fillmore_bridge_deck_y(&ground, Some(&high_deck), mx, mz).expect("elevated bridge deck");
        assert!((y - high_y as f64).abs() < 1e-3);
        let west_outward = [-0.9869, 0.1615];
        let probed = probe_bridge_deck_offset(
            &ground,
            Some(&high_deck),
            mid_raw,
            west_outward,
            &[1.40, 1.05, 0.70],
        )
        .expect("probed outer edge inside 1.5 m half-width");
        // 1.40 + 0.35 = 1.75 > 1.50 (rejected), so probe must pick 1.05 (1.05 + 0.35 = 1.40 <= 1.50).
        let off = (probed[0] - mid_raw[0]) * west_outward[0] + (probed[1] - mid_raw[1]) * west_outward[1];
        assert!((off - 1.05).abs() < 1e-3, "expected outer probe at 1.05 m, got {off:.3} m");
    }

    #[test]
    fn fillmore_geary_emits_bridge_deck_and_frontage_life_with_no_lounge_fallback() {
        let people = eo_agents::library::PeopleSource::from_env();
        if matches!(people, eo_agents::library::PeopleSource::Off) {
            eprintln!("corridor_life: no Rocketbox copy in external/people; skipped");
            return;
        }
        let paths = eo_data::DataPaths::discover().expect("repo paths");
        let city = eo_data::City::load(&paths).expect("sf-city.json.gz");
        let elev = eo_data::ElevationGrid::load(&paths).expect("sf-elevation.bin.gz");
        let ground = Ground::Elevation(std::sync::Arc::new(elev));
        let rings: Vec<Vec<[f64; 2]>> = city
            .buildings
            .iter()
            .map(|b| b.ring.iter().map(|p| [p[0] as f64, p[1] as f64]).collect())
            .collect();
        let bldgs = eo_street::BuildingIndex::new(rings);

        // Build synthetic Fillmore Bridge West & East sidewalk decks at elevated y = 38.3 m
        // (`hw = 2.0 m` around `1392188645` and `1392188646`) to verify elevated deck grounding.
        let deck_y = (38.3 * eo_data::groundscale::height_scale()) as f32;
        let mut tris: Vec<[[f32; 3]; 3]> = Vec::new();
        for walk in [FILLMORE_BRIDGE_WEST_WALK, FILLMORE_BRIDGE_EAST_WALK] {
            let a = plan(walk[0]);
            let b = plan(walk[1]);
            let (dx, dz) = (b[0] - a[0], b[1] - a[1]);
            let l = dx.hypot(dz);
            let hw = 2.0 * eo_data::groundscale::scale();
            let (rx, rz) = (-dz / l * hw, dx / l * hw);
            let p0 = [(a[0] - rx) as f32, deck_y, (a[1] - rz) as f32];
            let p1 = [(a[0] + rx) as f32, deck_y, (a[1] + rz) as f32];
            let p2 = [(b[0] + rx) as f32, deck_y, (b[1] + rz) as f32];
            let p3 = [(b[0] - rx) as f32, deck_y, (b[1] - rz) as f32];
            tris.push([p0, p1, p2]);
            tris.push([p0, p2, p3]);
        }
        let bridge_decks = Decks::new(tris);

        // Verify both default (`lounge_motions = true`) and `--no-lounge` (`lounge_motions = false`).
        for lounge_on in [true, false] {
            let cook = eo_agents::library::CookOptions {
                steady_heads: true,
                more_idles: true,
                realistic_gait: true,
                corridor_life: true,
                lounge_motions: lounge_on,
                ..Default::default()
            };
            let lib = eo_agents::library::Library::load_opts(
                &paths.repo_root,
                Some(&eo_assets::default_cache_dir()),
                &people,
                cook,
            )
            .expect("cook agent library for Fillmore/Geary");

            // Check `standing_pose` handles all bridge/bus-stop families cleanly with or without lounge.
            for fam in [
                Family::SitBench,
                Family::SitBenchPhone,
                Family::LeanWall,
                Family::PhoneBrowse,
                Family::Call,
                Family::Photo,
                Family::Wait,
            ] {
                let (slot, phase) = standing_pose(&lib, fam, "fg-test", 2.5, 0.3);
                assert!(phase.is_finite() && (0.0..=1.0).contains(&phase), "lounge={lounge_on} fam={fam:?} phase={phase}");
                assert!((slot as usize) < lib.meta.clip_seconds.len(), "lounge={lounge_on} fam={fam:?} valid clip slot");
            }

            set_enabled(true);
            let c = plan(FILLMORE_GEARY_CENTER_RAW);
            let focus = [c[0] + 45.0, c[1] + 45.0, 0.0];

            // 1. Without bridge decks (`decks = None`): bridge spawns skip cleanly; zero people in trench!
            let mut out_ground = Vec::new();
            append_people(&lib, &ground, None, focus, 3.0, &mut out_ground);
            let ground_people: Vec<&GpuAgent> = out_ground
                .iter()
                .filter(|a| lib.models.get(a.model as usize).is_some_and(|m| m.class == eo_agents::CLASS_PERSON))
                .collect();
            assert!(
                ground_people.len() >= 25,
                "lounge={lounge_on}: expected >= 25 ground frontage people, got {}",
                ground_people.len()
            );
            let inv_s = 1.0 / eo_data::groundscale::scale().max(0.5);
            for a in &ground_people {
                let raw = [a.pos[0] as f64 * inv_s, a.pos[2] as f64 * inv_s];
                assert!(
                    !in_geary_trench_raw(raw),
                    "lounge={lounge_on}: ground person at {raw:?} (y={:.2}) dropped into Geary trench!",
                    a.pos[1]
                );
                assert!(
                    f64::from(a.pos[1]) > fillmore_bridge_min_y(),
                    "lounge={lounge_on}: ground person at {raw:?} y={:.2} must sit on upper frontage (> 35 m)",
                    a.pos[1]
                );
                assert!(
                    !bldgs.contains(a.pos[0] as f64, a.pos[2] as f64),
                    "lounge={lounge_on}: person at ({:.1}, {:.1}) clipped into building",
                    a.pos[0], a.pos[2]
                );
            }

            // 2. With Fillmore Bridge decks loaded: elevated bridge walkers, jogger, bulldog + leash,
            //    railing spectators, and Muni 22 bus-stop commuters all emit cleanly on deck_y!
            let mut out_full = Vec::new();
            append_people(&lib, &ground, Some(&bridge_decks), focus, 3.0, &mut out_full);
            let full_people: Vec<&GpuAgent> = out_full
                .iter()
                .filter(|a| lib.models.get(a.model as usize).is_some_and(|m| m.class == eo_agents::CLASS_PERSON))
                .collect();
            let bridge_added = full_people.len().saturating_sub(ground_people.len());
            assert!(
                bridge_added >= 16,
                "lounge={lounge_on}: expected >= 16 Fillmore Bridge people when bridge decks loaded, got {bridge_added}"
            );
            let has_dog = out_full
                .iter()
                .any(|a| lib.creature(eo_agents::creatures::BULLDOG.name).is_some_and(|d| d.model == a.model));
            let has_leash = out_full.iter().any(|a| Some(a.model) == lib.meta.leash_model);
            assert!(has_dog && has_leash, "lounge={lounge_on}: expected leashed French bulldog on Fillmore Bridge");
            for a in &full_people {
                assert!(
                    f64::from(a.pos[1]) > fillmore_bridge_min_y(),
                    "lounge={lounge_on}: Fillmore/Geary person y={:.2} must never drop into trench",
                    a.pos[1]
                );
                assert!(
                    !bldgs.contains(a.pos[0] as f64, a.pos[2] as f64),
                    "lounge={lounge_on}: person at ({:.1}, {:.1}) clipped into building",
                    a.pos[0], a.pos[2]
                );
            }

            // 3. Kill switch `--no-corridor-life` emits zero agents at Fillmore/Geary.
            set_enabled(false);
            let mut out_off = Vec::new();
            append_people(&lib, &ground, Some(&bridge_decks), focus, 3.0, &mut out_off);
            assert!(out_off.is_empty(), "--no-corridor-life must emit zero agents at Fillmore/Geary");
        }
        clear_override();
    }
}
