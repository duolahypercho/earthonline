//! Curated, grounded San Francisco street life across four signature corridors:
//! **The Embarcadero**, **Market Street**, **Russian Hill**, and **Filbert Steps**.
//!
//! Uses only verified Rocketbox MIT avatars, 100STYLE CC-BY-4.0 / Rocketbox
//! motions (including the corridor slope/stair/carry locomotion cycles), shipped
//! verified handheld props (`public/assets/props/handheld/`), and the shipped
//! skinned French bulldog + catenary leash (`public/assets/animals/`).
//!
//! Architecture matches `dolores_visitors.rs`:
//! - Gated cleanly by `--no-corridor-life` (`eo_agents::corridor_life::enabled()`).
//! - Fast O(1) `active_near(focus)` guard skips all work outside the 4 corridors
//!   (0 CPU/GPU cost on Folsom/Castro/Geary benches and elsewhere in SF).
//! - Every person queries exact walkable deck surfaces (`Decks::top`, covering
//!   Ferry Plaza / quay aprons AND `@filbert-steps` `promenade_surfaces` treads
//!   and landings) with fallback to `detail_ground` / `Ground::y`.
//! - Every spawn validates building footprint clearance (`StreetWorld::buildings`),
//!   camera near-plane clearance (`EYE_CLEAR_M`), and existing-crowd separation
//!   so zero people clip into buildings, roadways, or simulated walkers.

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
use glam::{Quat, Vec3};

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

/// Fast O(1) check used by `AgentRuntime::pump` to skip all curated neighborhood
/// street-life work outside the 9 surveyed SF corridors or when `--no-corridor-life` is set.
pub fn active_near(focus: [f64; 3]) -> bool {
    if !enabled() {
        return false;
    }
    within(focus, EMBARCADERO_CENTER_RAW, EMBARCADERO_RADIUS_M)
        || within(focus, MARKET_CENTER_RAW, MARKET_RADIUS_M)
        || within(focus, RUSSIAN_HILL_CENTER_RAW, RUSSIAN_HILL_RADIUS_M)
        || within(focus, FILBERT_STEPS_CENTER_RAW, FILBERT_STEPS_RADIUS_M)
        || within(focus, VALENCIA_CENTER_RAW, VALENCIA_RADIUS_M)
        || within(focus, ALAMO_SQUARE_CENTER_RAW, ALAMO_SQUARE_RADIUS_M)
        || within(focus, NORTH_BEACH_CENTER_RAW, NORTH_BEACH_RADIUS_M)
        || within(focus, NOB_HILL_CENTER_RAW, NOB_HILL_RADIUS_M)
        || within(focus, UNION_SQUARE_CENTER_RAW, UNION_SQUARE_RADIUS_M)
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

/// Pick a standing `(clip_slot, clip_phase)` for `family` with graceful fallback.
fn standing_pose(lib: &Library, fam: Family, key: &str, time_s: f64, phase_off: f64) -> (u32, f32) {
    let mo = &lib.meta.motion;
    let fallback = match fam {
        Family::Photo | Family::Point => Family::Idle,
        Family::PhoneBrowse => Family::Text,
        Family::Talk => Family::Talk,
        Family::Listen => Family::Listen,
        Family::Wait => Family::Wait,
        _ => Family::Idle,
    };
    if let Some((slot, phase)) = mo
        .sample_loop(fam, key, time_s, phase_off)
        .or_else(|| mo.sample_loop(fallback, key, time_s, phase_off))
        .or_else(|| mo.sample_loop(Family::Idle, key, time_s, phase_off))
    {
        return (slot, phase);
    }
    let slot = match fam {
        Family::Talk | Family::Listen => CLIP_TALK,
        Family::Call | Family::Text | Family::PhoneBrowse => CLIP_PHONE,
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
        color: 0xffffffff,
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
        color: 0xffffffff,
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
        if let Some(prop_agent) = eo_agents::props::emit_handheld_prop(lib, &person, kind, None, wy as f32) {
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
        color: 0xffffffff,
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

/// Append grounded, lively neighborhood pedestrians, handheld props, and leashed dogs
/// for whichever of the 9 surveyed SF corridors lies within range of `focus`.
///
/// No-op when `--no-corridor-life` is set or when `focus` is outside all 9 corridors.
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
    let in_emb = within(focus, EMBARCADERO_CENTER_RAW, EMBARCADERO_RADIUS_M);
    let in_mkt = within(focus, MARKET_CENTER_RAW, MARKET_RADIUS_M);
    let in_rh = within(focus, RUSSIAN_HILL_CENTER_RAW, RUSSIAN_HILL_RADIUS_M);
    let in_fs = within(focus, FILBERT_STEPS_CENTER_RAW, FILBERT_STEPS_RADIUS_M);
    let in_val = within(focus, VALENCIA_CENTER_RAW, VALENCIA_RADIUS_M);
    let in_alamo = within(focus, ALAMO_SQUARE_CENTER_RAW, ALAMO_SQUARE_RADIUS_M);
    let in_nb = within(focus, NORTH_BEACH_CENTER_RAW, NORTH_BEACH_RADIUS_M);
    let in_nob = within(focus, NOB_HILL_CENTER_RAW, NOB_HILL_RADIUS_M);
    let in_usq = within(focus, UNION_SQUARE_CENTER_RAW, UNION_SQUARE_RADIUS_M);
    if !(in_emb || in_mkt || in_rh || in_fs || in_val || in_alamo || in_nb || in_nob || in_usq) {
        return;
    }

    // Collect existing pedestrian positions in `out` so curated corridor people never overlap simulated walkers.
    let mut placed: Vec<[f32; 2]> = out
        .iter()
        .filter(|a| lib.models.get(a.model as usize).is_some_and(|m| m.class == eo_agents::CLASS_PERSON))
        .map(|a| [a.pos[0], a.pos[2]])
        .collect();

    if in_emb {
        append_embarcadero(lib, ground, decks, focus, time_s, &mut placed, out);
    }
    if in_mkt {
        append_market_street(lib, ground, decks, focus, time_s, &mut placed, out);
    }
    if in_rh {
        append_russian_hill(lib, ground, decks, focus, time_s, &mut placed, out);
    }
    if in_fs {
        append_filbert_steps(lib, ground, decks, focus, time_s, &mut placed, out);
    }
    if in_val {
        append_valencia(lib, ground, decks, focus, time_s, &mut placed, out);
    }
    if in_alamo {
        append_alamo_square(lib, ground, decks, focus, time_s, &mut placed, out);
    }
    if in_nb {
        append_north_beach(lib, ground, decks, focus, time_s, &mut placed, out);
    }
    if in_nob {
        append_nob_hill(lib, ground, decks, focus, time_s, &mut placed, out);
    }
    if in_usq {
        append_union_square(lib, ground, decks, focus, time_s, &mut placed, out);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use eo_agents::corridor_life::{clear_override, set_enabled};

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
        ] {
            let c = plan(c_raw);
            assert!(active_near([c[0], c[1], 0.0]), "should activate at {c_raw:?}");
        }
        // Far from all 4 corridors (e.g., Sunset District / Ocean Beach / Folsom bench).
        let far = plan([-5500.0, 200.0]);
        assert!(!active_near([far[0], far[1], 0.0]), "inactive far from corridors");
        let folsom_bench = plan([800.0, -500.0]);
        assert!(!active_near([folsom_bench[0], folsom_bench[1], 0.0]), "inactive at Folsom bench");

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
}
