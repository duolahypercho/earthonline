//! Grounded, rigged Mission Dolores Park visitors using the existing skinned
//! Rocketbox avatar library (`eo-agents`) and 100STYLE / Rocketbox motions.
//!
//! Spawns casual San Francisco park visitors only when `eo_landmarks::dolores_life::enabled()`
//! is active (`--no-dolores-life` disables them cleanly) and the camera/sim focus
//! is near Mission Dolores Park (`ACTIVE_RADIUS_M`), adding zero CPU or GPU work
//! elsewhere in San Francisco.
//!
//! Every visitor uses authentic casual adult Rocketbox avatars (`female-adult-*`,
//! `male-adult-*`), is grounded onto the exact drawn terrain (`detail_ground` /
//! `Ground`) or walkable deck surface (`Decks::top` for the Red Footbridge and
//! curving concrete walkways), and casts true directional sun shadows through
//! the agent shadow cascades (never opaque contact-patch quads).

use eo_agents::feed::{Decks, Ground};
use eo_agents::library::Library;
use eo_agents::motion::Family;
use eo_agents::{CLIP_IDLE, CLIP_PHONE, CLIP_TALK, CLIP_WALK, GpuAgent};
use eo_landmarks::dolores_life::{BLANKET_SITES, enabled};
use glam::{Quat, Vec3};

/// Approximate centre of Mission Dolores Park in surveyed 1:1 metres.
const PARK_CENTER_RAW: [f64; 2] = [-670.0, 2020.0];
/// Visitors are only emitted when `focus` is within this horizontal distance of
/// Mission Dolores Park (keeps downtown / Embarcadero / bridge benches at 0 cost).
const ACTIVE_RADIUS_M: f64 = 420.0;
/// Never spawn a curated visitor directly inside the camera's near plane (still
/// allows close-up 3–6 m inspection cameras and players walking beside blankets).
const EYE_CLEAR_M: f64 = 1.8;

#[inline]
fn plan(raw: [f64; 2]) -> [f64; 2] {
    eo_data::groundscale::plan(raw)
}

#[inline]
fn fract(x: f64) -> f64 {
    x - x.floor()
}

/// Fast O(1) check used by `AgentRuntime::pump` to skip all work outside Dolores Park
/// or when `--no-dolores-life` is set.
///
/// `focus` is `[x, z, yaw]` on the runtime ground plan.
pub fn active_near(focus: [f64; 3]) -> bool {
    if !enabled() {
        return false;
    }
    let c = plan(PARK_CENTER_RAW);
    (focus[0] - c[0]).hypot(focus[1] - c[1]) <= ACTIVE_RADIUS_M
}

/// Exact drawn terrain height at `(wx, wz)` (matching `dolores_life::build` / `dolores_park::build`).
#[inline]
fn drawn_ground_y(ground: &Ground, wx: f64, wz: f64) -> f64 {
    eo_data::detail_ground::height(wx, wz).unwrap_or_else(|| ground.y(wx, wz))
}

/// Exact walkable deck height (Red Footbridge planks or concrete walkways), falling back to ground.
#[inline]
fn deck_or_ground_y(ground: &Ground, decks: Option<&Decks>, wx: f64, wz: f64, fallback_lift: f64) -> f64 {
    let base = drawn_ground_y(ground, wx, wz);
    decks.and_then(|d| d.top(wx, wz)).unwrap_or(base + fallback_lift)
}

/// Verified casual everyday San Francisco park attire from the Rocketbox street pool
/// (jeans, tees, hoodies, casual sweaters, track jackets, sneakers — strictly excluding
/// formal office skirt-suits, blazers, and traditional formal robes/headscarves).
/// Ordered with alternating natural muted SF tones first so nearby groups never share
/// loud accent colours or cloned outfits.
const CASUAL_PARK_AVATARS: &[&str] = &[
    "female-adult-08", // heather grey tee + blue jeans
    "male-adult-07",   // dark casual jacket + blue jeans
    "female-adult-04", // brown cardigan/jacket + olive pants
    "male-adult-09",   // black tee + blue jeans + sneakers
    "female-adult-15", // slate-blue shirt + dark pants
    "male-adult-11",   // olive casual shirt + blue jeans
    "female-adult-07", // warm brown jacket + blue jeans
    "male-adult-13",   // grey sweater + blue jeans
    "female-adult-12", // dark hoodie + jeans + sneakers
    "male-adult-02",   // warm beige polo + dark pants
    "female-adult-13", // charcoal knit top + blue jeans
    "male-adult-16",   // slate-blue tee + blue jeans
    "female-adult-05", // soft blush top + blue jeans
    "male-adult-05",   // tan jacket + olive shirt + dark pants
    "female-adult-17", // sage-green tee + light jeans
    "male-adult-20",   // brown casual tee + dark jeans
    "female-adult-01", // muted coral top + blue jeans
    "male-adult-10",   // burgundy track jacket + dark pants
    "male-adult-14",   // olive jacket + khaki pants
    "male-adult-08",   // light blue shirt + dark jeans
    "male-adult-12",   // denim casual + sneakers
    "male-adult-06",   // red casual tee + black jeans
    "male-adult-01",   // striped tee + khaki shorts
    "male-adult-17",   // blue/white sporty hoodie + jeans
    "female-adult-03", // purple casual top + dark pants
];

/// Pick the subset of `lib.meta.people_models` wearing verified casual everyday park clothes,
/// ordered deterministically to match `CASUAL_PARK_AVATARS` (falling back to the full street
/// pool only if none match).
pub(super) fn casual_pool(lib: &Library) -> Vec<(usize, u32)> {
    let mut out: Vec<(usize, u32)> = Vec::with_capacity(CASUAL_PARK_AVATARS.len());
    for &wanted in CASUAL_PARK_AVATARS {
        if let Some((pool_idx, &model_id)) = lib
            .meta
            .people_models
            .iter()
            .enumerate()
            .find(|&(_, &m)| lib.meta.model_names.get(m as usize).map(String::as_str) == Some(wanted))
        {
            out.push((pool_idx, model_id));
        }
    }
    if out.is_empty() {
        out = lib.meta.people_models.iter().copied().enumerate().collect();
    }
    out
}

/// Deterministic collision-free slot-to-pool index (strictly bijective over every
/// full cycle of `pool_len` so consecutive visitors never repeat an outfit).
#[inline]
fn unique_pool_slot(slot: usize, pool_len: usize) -> usize {
    slot % pool_len
}

/// Deterministic yaw in `GpuAgent` convention (`Quat::from_rotation_y(yaw)` faces `(sin yaw, 0, cos yaw)`).
#[inline]
fn yaw_toward(dx: f64, dz: f64) -> f32 {
    (dx as f32).atan2(dz as f32)
}

/// Terrain-aligned rotation quaternion for a ground-lounging visitor at `(wx, wz)`.
///
/// `slope_blend == 1.0` places the visitor's local `y = 0` plane directly on the
/// sampled hillside tangent plane (clamped to `<= 25 deg` for safety) so backs,
/// hips, elbows, hands, and feet hug sloped blankets without floating or burying.
fn slope_rot_from_normal(normal: Vec3, yaw: f32, slope_blend: f32) -> [f32; 4] {
    let y_rot = Quat::from_rotation_y(yaw);
    if slope_blend <= 1e-4 {
        return y_rot.to_array();
    }
    let raw_n = normal.normalize_or(Vec3::Y);
    let max_sin = 25.0_f32.to_radians().sin();
    let horiz = raw_n.x.hypot(raw_n.z);
    let n = if horiz > max_sin {
        let s = max_sin / horiz;
        Vec3::new(raw_n.x * s, (1.0 - max_sin * max_sin).sqrt(), raw_n.z * s)
    } else {
        raw_n
    };
    let blended_up = Vec3::Y.lerp(n, slope_blend.clamp(0.0, 1.0)).normalize_or(Vec3::Y);
    let tilt = Quat::from_rotation_arc(Vec3::Y, blended_up);
    (tilt * y_rot).normalize().to_array()
}

/// Compute terrain-hugging `(surface_y, rot)` for a lounging visitor resting either
/// on a woven picnic blanket (`on_blanket = true`, cloth top `+0.040 m`) or directly
/// on clipped grass (`on_blanket = false`, turf cushion `+0.008 m`).
fn lounge_pose(ground: &Ground, wx: f64, wz: f64, yaw: f32, slope_blend: f32, on_blanket: bool) -> (f64, [f32; 4]) {
    let eps = 0.75;
    let yc = drawn_ground_y(ground, wx, wz);
    let yxp = drawn_ground_y(ground, wx + eps, wz);
    let yxm = drawn_ground_y(ground, wx - eps, wz);
    let yzp = drawn_ground_y(ground, wx, wz + eps);
    let yzm = drawn_ground_y(ground, wx, wz - eps);
    let dx = (yxp - yxm) / (2.0 * eps);
    let dz = (yzp - yzm) / (2.0 * eps);
    let rot = slope_rot_from_normal(Vec3::new(-dx as f32, 1.0, -dz as f32), yaw, slope_blend);
    // On gently convex/concave hillside curvature, keep the body center on or slightly
    // above the chord of its 1.5 m span so neither torso nor extremities clip below cloth.
    let y_chord = 0.5 * yc + 0.125 * (yxp + yxm + yzp + yzm);
    let lift = if on_blanket { 0.052 } else { 0.018 };
    (yc.max(y_chord) + lift, rot)
}

/// Slope alignment weight per lounging family: full tangent hug for supine/side/prone
/// bodies (`~1.5 m` span), slightly softer (`0.88`) for seated lean-back (`SitLounge`).
#[inline]
fn lounge_slope_blend(family: Family) -> f32 {
    match family {
        Family::SitLounge => 0.88,
        Family::LieBack | Family::LieSide | Family::LieStomach => 1.0,
        _ => 0.0,
    }
}

/// Pick a standing clip slot + loop phase for `family`, falling back smoothly when
/// `MotionMeta` has no styled/looped table.
fn standing_pose(lib: &Library, family: Family, key: &str, time_s: f64, phase_off: f64) -> (u32, f32) {
    let mo = &lib.meta.motion;
    if let Some((slot, lp)) = mo.pick_loop(family, key) {
        let secs = mo.loop_seconds(slot, lp).max(0.5);
        return (slot as u32, mo.clip_phase(slot, lp, time_s / secs + phase_off));
    }
    let slot = match family {
        Family::Talk | Family::Listen => CLIP_TALK,
        Family::Sit | Family::Text | Family::Call | Family::Photo => CLIP_PHONE,
        _ => CLIP_IDLE,
    };
    let secs = lib.meta.clip_seconds[slot as usize].max(0.5) as f64;
    (slot, fract(time_s / secs + phase_off) as f32)
}

/// Build one grounded `GpuAgent` standing/crouching or walking at `(wx, y, wz)`.
#[allow(clippy::too_many_arguments)]
pub(super) fn make_visitor(
    lib: &Library,
    pool_idx: usize,
    model_id: u32,
    wx: f64,
    y: f64,
    wz: f64,
    rot: [f32; 4],
    family: Family,
    speed_mps: f32,
    key: &str,
    time_s: f64,
    phase_off: f64,
    scale_jitter: f32,
) -> GpuAgent {
    let mo = &lib.meta.motion;
    let base_scale = lib.meta.person_scale(pool_idx) as f32;
    let scale = base_scale * scale_jitter;
    let (clip, clip_phase) = standing_pose(lib, family, key, time_s, phase_off);
    let anim = if speed_mps > 0.1 {
        let style = mo.pick_style(pool_idx, speed_mps as f64, scale, false, key);
        let stride = mo.walk_of(pool_idx, style)[0].max(0.6) as f64 * scale as f64;
        let walk_cycles = (time_s * speed_mps as f64) / stride + phase_off;
        mo.walk_anim(style, walk_cycles)
    } else {
        0.0
    };
    GpuAgent {
        pos: [wx as f32, y as f32, wz as f32],
        model: model_id,
        rot,
        color: crate::corridor_life::clothes(lib, key),
        flags: 0,
        anim,
        steer: 0.0,
        speed: speed_mps,
        scale,
        clip_phase,
        clip: if speed_mps > 0.1 { CLIP_WALK } else { clip },
    }
}

/// Specification for one strolling path walker (`a -> b` in 1:1 surveyed metres).
struct StrollSpec {
    a: [f64; 2],
    b: [f64; 2],
    t0: f64,
    speed: f32,
    use_deck: bool,
    avatar_slot: usize,
    tag: &'static str,
}

/// Red Steel Truss Footbridge walkers, curving rim-walkway strollers, SE terrace
/// strollers, lower-lawn right-side stroller, and hillside strolling pair.
/// Every `avatar_slot` is disjoint within every camera frustum (unit-test verified).
const STROLLERS: &[StrollSpec] = &[
    // Red pedestrian footbridge (`[-667.8, 2146.8]` <-> `[-658.0, 2124.8]`, offset ±0.55 m lanes)
    StrollSpec { a: [-667.0, 2145.4], b: [-658.9, 2126.8], t0: 0.24, speed: 1.18, use_deck: true, avatar_slot: 21, tag: "dp-bridge-1" },
    StrollSpec { a: [-657.7, 2126.2], b: [-665.9, 2144.8], t0: 0.48, speed: 1.24, use_deck: true, avatar_slot: 22, tag: "dp-bridge-2" },
    StrollSpec { a: [-667.2, 2145.6], b: [-659.1, 2127.0], t0: 0.80, speed: 1.12, use_deck: true, avatar_slot: 23, tag: "dp-bridge-3" },
    // Curving Helen Diller Playground west & north rim concrete walkway (`PLAYGROUND_WEST_RIM_WALK`)
    StrollSpec { a: [-685.1, 2131.7], b: [-674.0, 2143.6], t0: 0.26, speed: 1.22, use_deck: true, avatar_slot: 4, tag: "dp-rim-1" },
    StrollSpec { a: [-673.2, 2144.2], b: [-681.5, 2136.5], t0: 0.22, speed: 1.15, use_deck: true, avatar_slot: 5, tag: "dp-rim-2" },
    StrollSpec { a: [-689.2, 2123.5], b: [-685.0, 2131.8], t0: 0.45, speed: 1.26, use_deck: true, avatar_slot: 6, tag: "dp-rim-3" },
    StrollSpec { a: [-660.2, 2099.0], b: [-649.9, 2101.7], t0: 0.52, speed: 1.20, use_deck: true, avatar_slot: 7, tag: "dp-rim-4" },
    // SE curved terrace walkway (`PLAYGROUND_SE_CURVE_WALK`, visible in `dolores-overview-sw`)
    StrollSpec { a: [-610.2, 2133.2], b: [-621.3, 2126.3], t0: 0.34, speed: 1.18, use_deck: true, avatar_slot: 8, tag: "dp-se-1" },
    StrollSpec { a: [-628.4, 2119.5], b: [-618.6, 2128.5], t0: 0.42, speed: 1.24, use_deck: true, avatar_slot: 9, tag: "dp-se-2" },
    // Lower north lawn right-side casual stroller (cleanly inside `dolores-mission-high` x=79..89%)
    StrollSpec { a: [-683.2, 1929.0], b: [-684.0, 1923.0], t0: 0.35, speed: 1.08, use_deck: false, avatar_slot: 17, tag: "dp-mh-walk" },
    // Casual pair strolling across the sunlit SW hillside lawn (`dolores-lawn-close` mid-right)
    StrollSpec { a: [-716.8, 2155.2], b: [-721.8, 2147.8], t0: 0.32, speed: 1.06, use_deck: false, avatar_slot: 19, tag: "dp-hill-walk-1" },
    StrollSpec { a: [-715.8, 2155.8], b: [-720.8, 2148.4], t0: 0.30, speed: 1.06, use_deck: false, avatar_slot: 20, tag: "dp-hill-walk-2" },
];

/// Standing/chatting adults supervising inside clear open zones of Helen Diller Playground.
struct PlaygroundSpot {
    raw: [f64; 2],
    yaw: f32,
    family: Family,
    avatar_slot: usize,
    tag: &'static str,
}

const PLAYGROUND_SPOTS: &[PlaygroundSpot] = &[
    PlaygroundSpot { raw: [-666.0, 2114.5], yaw: 1.08, family: Family::Talk, avatar_slot: 10, tag: "dp-pg-1" },
    PlaygroundSpot { raw: [-664.8, 2113.8], yaw: -2.04, family: Family::Listen, avatar_slot: 11, tag: "dp-pg-2" },
    PlaygroundSpot { raw: [-651.5, 2116.5], yaw: -0.65, family: Family::Idle, avatar_slot: 12, tag: "dp-pg-3" },
    PlaygroundSpot { raw: [-645.5, 2122.0], yaw: -1.85, family: Family::Text, avatar_slot: 13, tag: "dp-pg-4" },
    PlaygroundSpot { raw: [-678.5, 2115.5], yaw: 1.35, family: Family::Idle, avatar_slot: 14, tag: "dp-pg-5" },
];

/// Ping-pong position and travel tangent along segment `a -> b` so live walkers
/// stroll back and forth naturally without ever leaving the walkway or bridge deck.
fn patrol_along(a: [f64; 2], b: [f64; 2], t0: f64, speed_mps: f64, time_s: f64) -> ([f64; 2], [f64; 2]) {
    let dx = b[0] - a[0];
    let dz = b[1] - a[1];
    let len = dx.hypot(dz).max(0.5);
    let cyc = fract(t0 + (time_s.max(0.0) * speed_mps) / (2.0 * len));
    let (u, dir_sign) = if cyc <= 0.5 {
        (0.08 + cyc * 2.0 * 0.84, 1.0)
    } else {
        (0.08 + (1.0 - cyc) * 2.0 * 0.84, -1.0)
    };
    let pos = [a[0] + dx * u, a[1] + dz * u];
    let dir = [dx / len * dir_sign, dz / len * dir_sign];
    (pos, dir)
}

/// One planned picnic-blanket or adjacent-grass visitor (shared between runtime
/// emission and the deterministic prop/sibling clearance geometry tests).
#[derive(Clone, Debug)]
struct PlannedBlanketVisitor {
    #[cfg_attr(not(test), allow(dead_code))]
    site_seed: u32,
    slot: usize,
    pos: [f64; 2],
    yaw: f32,
    family: Family,
    is_lounge: bool,
    on_cloth: bool,
    #[cfg_attr(not(test), allow(dead_code))]
    reading_book: bool,
    key: String,
    phase_off: f64,
}

/// Deterministic layout of all Mission Dolores Park blanket & sun-shade visitors.
///
/// Every position and yaw is oriented clear of corner backpacks/totes/jackets/coolers/
/// thermoses/sunhats/tents/bicycles (unit-test verified across every body sample point)
/// and avoids head-downhill lounging on Dolores Park's NE-sloping hillside.
fn plan_blanket_visitors() -> Vec<PlannedBlanketVisitor> {
    let mut out = Vec::with_capacity(32);
    let mut zone_b_cursor = 3usize; // slots 3..=18 for Zone B (`dolores-lawn-close`)
    let mut zone_d_cursor = 0usize; // slots [0, 1, 2, 15, 16] for Zone D (`dolores-mission-high`)
    let zone_d_slots = [0usize, 1, 2, 15, 16];
    let mut zone_e_cursor = 0usize; // slots [18, 19, 24] for distant Zone E (`hero-ne`/`overview-sw`)
    let zone_e_slots = [18usize, 19, 24];

    // Natural SF skyline direction (+East, -North = NE, downhill on Dolores hillside)
    let ne_dir = [0.64_f64, -0.77];
    let ne_yaw = yaw_toward(ne_dir[0], ne_dir[1]);

    for (idx, site) in BLANKET_SITES.iter().enumerate() {
        // Leave several sunlit blankets naturally unoccupied (and skip `207`/`B5`, which sits in a
        // ~10 cm coarse terrain-mesh sag) so woven cloth, grass, and bicycles breathe cleanly.
        if matches!(site.seed, 203 | 205 | 207 | 209 | 213 | 303 | 305 | 404) {
            continue;
        }
        let c = plan(site.raw);
        let (cy, sy) = (site.yaw.cos(), site.yaw.sin());
        let on_blanket = |lx: f64, lz: f64| -> [f64; 2] { [c[0] + lx * cy - lz * sy, c[1] + lx * sy + lz * cy] };
        let bp_side = if site.seed % 2 == 0 { -1.0_f64 } else { 1.0_f64 };
        let mut push_v = |slot: usize,
                          pos: [f64; 2],
                          yaw: f32,
                          family: Family,
                          is_lounge: bool,
                          on_cloth: bool,
                          reading_book: bool,
                          key: &str,
                          phase_off: f64| {
            out.push(PlannedBlanketVisitor {
                site_seed: site.seed,
                slot,
                pos,
                yaw,
                family,
                is_lounge,
                on_cloth,
                reading_book,
                key: key.to_string(),
                phase_off,
            });
        };

        // Hero Foreground Group (`A1-hero-fg`, seed 101): matches `01-view-ne-2026.jpg` x=39..48%, y=77..87%
        // Slots 0 (F), 1 (M), 2 (F) — disjoint from rim 4..7, pg 10..14, E 18/19/24, bridge 21..23.
        if site.seed == 101 {
            // Left woman sits leaning back on sunny grass just left of blanket (clear of beige tote at `(-0.79, +0.41)`);
            // center man lounges on right elbow in the open downhill center of the striped blanket;
            // right woman sunbathes on back on sunny grass east of the blanket.
            let p0 = on_blanket(-1.42, -0.24);
            let p1 = on_blanket(0.02, -0.22);
            let p2 = on_blanket(1.66, 0.24);
            push_v(0, p0, ne_yaw - 0.14, Family::SitLounge, true, false, false, "dp-a1-lounge", 0.14);
            push_v(1, p1, ne_yaw - 0.18, Family::LieSide, true, true, false, "dp-a1-side", 0.42);
            push_v(2, p2, ne_yaw + 0.14, Family::LieBack, true, false, false, "dp-a1-back", 0.72);
            continue;
        }

        // Mission High lower clipped lawn (`D1`, `D2`, `D4`; `D3` & `D5` stay peaceful sunlit blankets with book/hat):
        // Slots [0 (F), 1 (M), 2 (F), 15 (M), 16 (F)] (+ `dp-mh-walk` slot 17) — 100% unique & showcases all 4 lounging poses!
        if matches!(site.seed, 301 | 302 | 304) {
            let mut next_d = || -> usize {
                let sl = zone_d_slots[zone_d_cursor % zone_d_slots.len()];
                zone_d_cursor += 1;
                sl
            };
            match site.seed {
                301 => {
                    // Left foreground blanket: male leaning back on hands cleanly in the open center of the blanket
                    // facing north toward Mission High (clear of all 4 corner props) + female sunbathing on back
                    // on the sunlit clipped Mission High lawn right beside the blanket.
                    let p0 = on_blanket(-site.hw - 0.88, 0.06);
                    let p1 = on_blanket(-0.02, 0.14);
                    let d_dir = on_blanket(0.08, -0.86);
                    let yaw1 = yaw_toward(d_dir[0] - p1[0], d_dir[1] - p1[1]);
                    push_v(next_d(), p0, yaw_toward(0.55, -0.84), Family::LieBack, true, false, false, "dp-mh-301-back", 0.21);
                    push_v(next_d(), p1, yaw1, Family::SitLounge, true, true, false, "dp-mh-301-sit", 0.64);
                }
                302 => {
                    // Center lawn blanket with open book at `(-0.06, +0.24)`: female propped on elbows reading!
                    // Positioned so hands rest right behind the open book while elbows, shoulders & hips stay
                    // well clear of jacket `(-0.48, +0.45)`, backpack `(-0.78, -0.44)` & sunhat `(+0.37, -0.33)`.
                    let book = on_blanket(0.06 * bp_side, 0.24);
                    let p1 = on_blanket(-0.15, -0.28);
                    let yaw_book = yaw_toward(book[0] - p1[0], book[1] - p1[1]);
                    push_v(next_d(), p1, yaw_book, Family::LieStomach, true, true, true, "dp-mh-302-read", 0.37);
                }
                _ => {
                    // Right mid-ground blanket (`304`): male propped on elbow facing lawn + female leaning back on hands
                    let p0 = on_blanket(0.04, 0.04);
                    let p1 = on_blanket(site.hw + 0.72, 0.28);
                    let yaw_to_him = yaw_toward(p0[0] - p1[0], p0[1] - p1[1]) + 0.34;
                    push_v(next_d(), p0, yaw_toward(-0.22, 0.97), Family::LieSide, true, true, false, "dp-mh-304-side", 0.18);
                    push_v(next_d(), p1, yaw_to_him, Family::SitLounge, true, false, false, "dp-mh-304-sit", 0.53);
                }
            }
            continue;
        }

        let is_zone_e = site.seed >= 400;
        let mut next_slot = || -> usize {
            if is_zone_e {
                let sl = zone_e_slots[zone_e_cursor % zone_e_slots.len()];
                zone_e_cursor += 1;
                sl
            } else {
                let sl = zone_b_cursor;
                zone_b_cursor += 1;
                sl
            }
        };

        // Hillside (`B0..B10`, `dolores-lawn-close`, slots 3..=18) & central bowl (`E1..E3`, slots 18, 19, 24):
        // Rich mix of all 4 terrain-hugging lounging poses on BOTH male & female avatars (never head-downhill,
        // verified clear of every corner backpack/tote/jacket/cooler/thermos/hat/tent/bike).
        match site.seed {
            201 => {
                // B0 foreground left: male sunbathing on back aligned cleanly along blanket length
                // (head uphill WSW clear of tote `(-0.80, +0.42)` & hat `(-0.40, -0.37)`; feet downhill ENE clear of backpack `(+0.85, -0.49)`).
                let p = on_blanket(0.28, 0.32);
                push_v(next_slot(), p, ne_yaw - 0.64, Family::LieBack, true, true, false, "dp-b0-back", 0.19);
            }
            202 => {
                // B1 foreground center-left: female propped on right elbow + male leaning back on hands chatting
                let p0 = on_blanket(0.24, -0.16);
                let p1 = on_blanket(1.72, 0.24);
                let yaw1 = yaw_toward(p0[0] - p1[0], p0[1] - p1[1]) - 0.34;
                push_v(next_slot(), p0, ne_yaw + 0.45, Family::LieSide, true, true, false, "dp-b1-side", 0.31);
                push_v(next_slot(), p1, yaw1, Family::SitLounge, true, false, false, "dp-b1-sit", 0.67);
            }
            204 => {
                // B3 charcoal/orange sun-shade cluster: female seated-lounging on blanket, male propped on
                // elbows cross-slope on sunny grass, and female friend standing chatting by the shade mouth
                let p0 = on_blanket(0.08, -0.02);
                let p1 = on_blanket(-1.46, 0.68);
                let st = on_blanket(1.48, 0.96);
                let yaw1 = yaw_toward(p0[0] - p1[0], p0[1] - p1[1]);
                let yaw_st = yaw_toward(p0[0] - st[0], p0[1] - st[1]);
                push_v(next_slot(), p0, ne_yaw + 0.15, Family::SitLounge, true, true, false, "dp-b3-sit", 0.23);
                push_v(next_slot(), p1, yaw1, Family::LieStomach, true, false, false, "dp-b3-stomach", 0.58);
                push_v(next_slot(), st, yaw_st, Family::Talk, false, false, false, "dp-b3-stand", 0.41);
            }
            206 => {
                // B4 mid-left near laid bicycles: male seated-lounging + female sunbathing on back beside him
                let p0 = on_blanket(0.14, 0.06);
                let p1 = on_blanket(-1.46, 1.28);
                push_v(next_slot(), p0, ne_yaw - 0.18, Family::SitLounge, true, true, false, "dp-b4-sit", 0.28);
                push_v(next_slot(), p1, ne_yaw + 0.08, Family::LieBack, true, false, false, "dp-b4-back", 0.74);
            }
            208 => {
                // B6 crisp sunlit mid-hill blanket: featured Male `LieStomach` facing gently uphill SE (never head-downhill,
                // completely clear of corner props!) + Female `LieSide` propped on right elbow on sunny grass beside him.
                let p0 = on_blanket(0.08, 0.06);
                let p1 = on_blanket(-1.38, 0.56);
                let yaw1 = yaw_toward(p0[0] - p1[0], p0[1] - p1[1]);
                push_v(next_slot(), p0, ne_yaw - 1.55, Family::LieStomach, true, true, false, "dp-b6-stomach-m", 0.15);
                push_v(next_slot(), p1, yaw1, Family::LieSide, true, false, false, "dp-b6-side-f", 0.62);
            }
            210 => {
                // B8 downslope center: male standing snapping skyline photo + female sunbathing on back on blanket
                let st = on_blanket(-site.hw - 0.58, 0.28);
                let p0 = on_blanket(0.14, -0.22);
                push_v(next_slot(), st, ne_yaw, Family::Photo, false, false, false, "dp-b8-photo", 0.71);
                push_v(next_slot(), p0, ne_yaw - 0.52, Family::LieBack, true, true, false, "dp-b8-back", 0.35);
            }
            211 => {
                // B9 compact terracotta dome downslope: male standing chatting + female seated-lounging on blanket
                let st = on_blanket(-site.hw - 0.54, 0.36);
                let p0 = on_blanket(-0.10, -0.02);
                let yaw_st = yaw_toward(p0[0] - st[0], p0[1] - st[1]);
                push_v(next_slot(), st, yaw_st, Family::Talk, false, false, false, "dp-b9-stand", 0.82);
                push_v(next_slot(), p0, ne_yaw + 0.12, Family::SitLounge, true, true, false, "dp-b9-sit", 0.48);
            }
            212 => {
                // B10 right slope: male standing snapping SF skyline + friend seated-lounging on blanket
                let st = on_blanket(site.hw + 0.46, 0.10);
                let p0 = on_blanket(0.24, -0.14);
                push_v(next_slot(), st, ne_yaw, Family::Photo, false, false, false, "dp-b10-photo", 0.33);
                push_v(next_slot(), p0, ne_yaw - 0.10, Family::SitLounge, true, true, false, "dp-b10-sit", 0.57);
            }
            401 => {
                let p = on_blanket(-0.12, 0.36);
                push_v(next_slot(), p, ne_yaw - 0.72, Family::LieBack, true, true, false, "dp-e1-back", 0.29);
            }
            402 => {
                let p = on_blanket(0.04, 0.02);
                push_v(next_slot(), p, ne_yaw + 0.25, Family::SitLounge, true, true, false, "dp-e2-sit", 0.54);
            }
            _ => {
                // 403 and any future site
                let p = on_blanket(0.02, 0.02);
                let key = format!("dp-s{idx}-side");
                push_v(next_slot(), p, ne_yaw - 0.15, Family::LieSide, true, true, false, &key, fract(idx as f64 * 0.37));
            }
        }
    }
    out
}

/// Emit all grounded, rigged Mission Dolores Park visitors into `out` when enabled
/// and `focus` is near the park. Returns the number of visitor instances appended
/// (excluding contact shadow patches).
pub fn append_visitors(
    lib: &Library,
    ground: &Ground,
    decks: Option<&Decks>,
    focus: [f64; 3],
    time_s: f64,
    out: &mut Vec<GpuAgent>,
) -> usize {
    if !active_near(focus) || lib.meta.people_models.is_empty() {
        return 0;
    }
    let pool = casual_pool(lib);
    if pool.is_empty() {
        return 0;
    }

    let mut emitted = 0usize;
    let mut push_one = |slot: usize,
                        wx: f64,
                        y: f64,
                        wz: f64,
                        rot: [f32; 4],
                        family: Family,
                        speed: f32,
                        key: &str,
                        phase_off: f64| {
        let dist_focus = (wx - focus[0]).hypot(wz - focus[1]);
        if dist_focus < EYE_CLEAR_M {
            return;
        }
        // Per-zone disjoint bijection over all 25 verified casual avatars: zero clones within any shot
        let (pool_idx, model_id) = pool[unique_pool_slot(slot, pool.len())];
        let scale_jitter = 0.96 + ((slot * 17) % 9) as f32 * 0.01; // 0.96..1.04 natural adult height variety
        let mut agent = make_visitor(lib, pool_idx, model_id, wx, y, wz, rot, family, speed, key, time_s, phase_off, scale_jitter);
        if let Some(g) = lib.generator { agent.color = g.park(slot); }
        out.push(agent);
        emitted += 1;
    };

    // 1. Picnic blanket & sun-shade groups (exact coordinates from `BLANKET_SITES`)
    let has_lounge = lib.meta.motion.pick_loop(Family::LieBack, "dp-check").is_some();
    for v in plan_blanket_visitors() {
        if v.is_lounge {
            if has_lounge {
                let (y, rot) = lounge_pose(ground, v.pos[0], v.pos[1], v.yaw, lounge_slope_blend(v.family), v.on_cloth);
                push_one(v.slot, v.pos[0], y, v.pos[1], rot, v.family, 0.0, &v.key, v.phase_off);
            } else {
                // Graceful `--no-lounge` fallback: upright level standing pose (never tilts standing legs on a slope)
                let y = drawn_ground_y(ground, v.pos[0], v.pos[1]) + if v.on_cloth { 0.036 } else { 0.0 };
                push_one(v.slot, v.pos[0], y, v.pos[1], Quat::from_rotation_y(v.yaw).to_array(), Family::Idle, 0.0, &v.key, v.phase_off);
            }
        } else {
            let y = drawn_ground_y(ground, v.pos[0], v.pos[1]);
            push_one(v.slot, v.pos[0], y, v.pos[1], Quat::from_rotation_y(v.yaw).to_array(), v.family, 0.0, &v.key, v.phase_off);
        }
    }

    // 2. Red Footbridge, curving walkway, Mission High right-side & hillside strollers
    for (i, st) in STROLLERS.iter().enumerate() {
        let a_plan = plan(st.a);
        let b_plan = plan(st.b);
        let (pos, dir) = patrol_along(a_plan, b_plan, st.t0, st.speed as f64, time_s);
        let y = if st.use_deck {
            deck_or_ground_y(ground, decks, pos[0], pos[1], 0.08)
        } else {
            drawn_ground_y(ground, pos[0], pos[1])
        };
        let yaw = yaw_toward(dir[0], dir[1]);
        push_one(
            st.avatar_slot,
            pos[0],
            y,
            pos[1],
            Quat::from_rotation_y(yaw).to_array(),
            Family::Idle,
            st.speed,
            st.tag,
            fract(i as f64 * 0.23 + 0.11),
        );
    }

    // 3. Parents & visitors chatting inside Helen Diller Playground
    for (i, pg) in PLAYGROUND_SPOTS.iter().enumerate() {
        let p = plan(pg.raw);
        let y = deck_or_ground_y(ground, decks, p[0], p[1], 0.14);
        let rot = Quat::from_rotation_y(pg.yaw).to_array();
        push_one(pg.avatar_slot, p[0], y, p[1], rot, pg.family, 0.0, pg.tag, fract(i as f64 * 0.31 + 0.07));
    }

    emitted
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;

    static TEST_LOCK: Mutex<()> = Mutex::new(());

    #[test]
    fn active_near_respects_distance_and_kill_switch() {
        let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        eo_landmarks::dolores_life::set_enabled(true);
        let c = plan(PARK_CENTER_RAW);
        assert!(active_near([c[0], c[1], 0.0]), "active inside Dolores Park");
        let catalog = eo_sim::activities::Catalog::default();
        register(&catalog, &Ground::Flat, None);
        assert!(catalog.has("dolores"));
        let ne = plan([-686.4, 2179.2]); // the hero-ne camera, surveyed
        assert!(active_near([ne[0], ne[1], 0.5]), "active at hero-ne camera");
        assert!(!active_near([0.0, 0.0, 0.0]), "inactive downtown far from Dolores Park");

        eo_landmarks::dolores_life::set_enabled(false);
        assert!(!active_near([c[0], c[1], 0.0]), "inactive when --no-dolores-life is set");
        eo_landmarks::dolores_life::clear_override();
    }

    #[test]
    fn patrol_and_yaw_convention_match_gpu_agent_forward() {
        // Facing north (dx=0, dz=-1) -> yaw = PI -> Quat::from_rotation_y(PI) * +Z = (0, 0, -1)
        let yaw_n = yaw_toward(0.0, -1.0);
        let fwd_n = Quat::from_rotation_y(yaw_n) * Vec3::Z;
        assert!(fwd_n.x.abs() < 1e-5 && (fwd_n.z + 1.0).abs() < 1e-5, "unexpected north fwd: {fwd_n:?}");

        // Facing east (dx=1, dz=0) -> +X
        let yaw_e = yaw_toward(1.0, 0.0);
        let fwd_e = Quat::from_rotation_y(yaw_e) * Vec3::Z;
        assert!((fwd_e.x - 1.0).abs() < 1e-5 && fwd_e.z.abs() < 1e-5, "unexpected east fwd: {fwd_e:?}");

        let (p0, d0) = patrol_along([0.0, 0.0], [10.0, 0.0], 0.25, 1.0, 0.0);
        assert!((p0[0] - 5.0).abs() < 1e-6 && d0[0] > 0.99);
        let (p1, d1) = patrol_along([0.0, 0.0], [10.0, 0.0], 0.75, 1.0, 0.0);
        assert!((p1[0] - 5.0).abs() < 1e-6 && d1[0] < -0.99);
    }

    #[test]
    fn avatar_assignment_uses_every_casual_model_without_clones() {
        let n = CASUAL_PARK_AVATARS.len();
        let uniq: std::collections::HashSet<&str> = CASUAL_PARK_AVATARS.iter().copied().collect();
        assert_eq!(uniq.len(), n, "CASUAL_PARK_AVATARS must have no duplicate names");
        let picked: std::collections::HashSet<usize> = (0..n).map(|s| unique_pool_slot(s, n)).collect();
        assert_eq!(picked.len(), n, "every slot in 0..{n} must resolve to a distinct casual avatar");

        // Verify per-camera visible sets have ZERO avatar slot collisions:
        let hero_ne_slots: Vec<usize> = [0, 1, 2, 18, 19, 24]
            .into_iter()
            .chain(STROLLERS.iter().filter(|s| s.tag.starts_with("dp-bridge-") || s.tag.starts_with("dp-rim-")).map(|s| s.avatar_slot))
            .chain(PLAYGROUND_SPOTS.iter().map(|p| p.avatar_slot))
            .collect();
        let hero_uniq: std::collections::HashSet<usize> = hero_ne_slots.iter().copied().collect();
        assert_eq!(hero_uniq.len(), hero_ne_slots.len(), "hero-ne visible slots must be 100% unique: {hero_ne_slots:?}");

        let lawn_close_slots: Vec<usize> = (3..=18)
            .chain(STROLLERS.iter().filter(|s| s.tag.starts_with("dp-hill-") || s.tag.starts_with("dp-bridge-")).map(|s| s.avatar_slot))
            .collect();
        let lawn_uniq: std::collections::HashSet<usize> = lawn_close_slots.iter().copied().collect();
        assert_eq!(lawn_uniq.len(), lawn_close_slots.len(), "lawn-close visible slots must be 100% unique: {lawn_close_slots:?}");

        let mh_slots: Vec<usize> = [0, 1, 2, 15, 16]
            .into_iter()
            .chain(STROLLERS.iter().filter(|s| s.tag == "dp-mh-walk").map(|s| s.avatar_slot))
            .collect();
        let mh_uniq: std::collections::HashSet<usize> = mh_slots.iter().copied().collect();
        assert_eq!(mh_uniq.len(), mh_slots.len(), "mission-high visible slots must be 100% unique: {mh_slots:?}");
    }

    #[test]
    fn slope_rotation_hugs_hillside_plane_and_clamps_extreme_pitch() {
        // Synthetic 11 deg Dolores hillside: y(x, z) = -0.14*x + 0.12*z -> normal = (0.14, 1.0, -0.12)
        let n = Vec3::new(0.14, 1.0, -0.12).normalize();
        let q = Quat::from_array(slope_rot_from_normal(n, 2.45, 1.0));
        for local in [Vec3::new(0.0, 0.0, 0.85), Vec3::new(0.0, 0.0, -0.85), Vec3::new(0.80, 0.0, 0.0)] {
            let world = q * local;
            let expected_y = -0.14 * world.x + 0.12 * world.z;
            assert!(
                (world.y - expected_y).abs() < 1e-4,
                "local {local:?} rotated to {world:?}, plane y={expected_y:.5}"
            );
        }

        // Extreme 60 deg cliff normal must clamp safely to <= 25 deg
        let steep = Vec3::new(0.866, 0.5, 0.0).normalize();
        let q_clamped = Quat::from_array(slope_rot_from_normal(steep, 0.0, 1.0));
        let up = q_clamped * Vec3::Y;
        let tilt_deg = up.y.clamp(-1.0, 1.0).acos().to_degrees();
        assert!(tilt_deg <= 25.05 && tilt_deg >= 24.5, "expected ~25 deg clamp, got {tilt_deg:.2} deg");
    }

    #[test]
    fn all_lounging_visitors_clear_blanket_props_and_siblings() {
        // Exact deterministic prop-placement hash matching `eo-landmarks/src/dolores_life.rs::hash01`
        let hash01 = |seed: u32, salt: u32| -> f64 {
            let mut x = seed.wrapping_mul(0x9e37_79b9).wrapping_add(salt.wrapping_mul(0x85eb_ca6b));
            x ^= x >> 16;
            x = x.wrapping_mul(0x7feb_352d);
            x ^= x >> 15;
            x = x.wrapping_mul(0x846c_a68b);
            x ^= x >> 16;
            (x as f64) / (u32::MAX as f64)
        };

        // Conservative body footprint sample points in character local `(x, z)` (+Z forward, +X left)
        let body_points = |v: &PlannedBlanketVisitor| -> Vec<(&'static str, [f64; 2])> {
            let local: &[(&str, [f64; 2])] = match v.family {
                Family::LieBack => &[
                    ("head", [0.0, -0.64]),
                    ("elbow-l", [0.34, -0.52]),
                    ("elbow-r", [-0.34, -0.52]),
                    ("torso", [0.0, -0.15]),
                    ("hips", [0.0, 0.18]),
                    ("foot-l", [0.14, 0.78]),
                    ("foot-r", [-0.12, 0.66]),
                ],
                Family::LieSide => &[
                    ("elbow-r", [-0.50, 0.04]),
                    ("shoulder", [-0.26, 0.0]),
                    ("hips", [0.14, -0.02]),
                    ("knee", [0.46, 0.16]),
                    ("feet", [0.68, 0.22]),
                ],
                Family::LieStomach => &[
                    ("hand-l", [0.15, 0.52]),
                    ("hand-r", [-0.15, 0.52]),
                    ("elbow-l", [0.24, 0.34]),
                    ("elbow-r", [-0.24, 0.34]),
                    ("shoulder-l", [0.24, 0.20]),
                    ("shoulder-r", [-0.24, 0.20]),
                    ("hip-l", [0.18, -0.22]),
                    ("hip-r", [-0.18, -0.22]),
                    ("knees", [0.0, -0.58]),
                ],
                Family::SitLounge => &[
                    ("hand-l", [0.26, -0.44]),
                    ("hand-r", [-0.26, -0.44]),
                    ("hips", [0.0, 0.0]),
                    ("foot-l", [0.14, 0.64]),
                    ("foot-r", [-0.14, 0.72]),
                ],
                _ => &[("feet", [0.0, 0.0])],
            };
            let (sy, cy) = ((v.yaw as f64).sin(), (v.yaw as f64).cos());
            // `Quat::from_rotation_y(yaw)` maps local `(x, 0, z)` to `(x*cy + z*sy, 0, -x*sy + z*cy)`
            local
                .iter()
                .map(|&(part, [lx, lz])| (part, [v.pos[0] + lx * cy + lz * sy, v.pos[1] - lx * sy + lz * cy]))
                .collect()
        };

        let visitors = plan_blanket_visitors();
        let mut violations = Vec::new();

        for site in BLANKET_SITES {
            let group: Vec<&PlannedBlanketVisitor> = visitors.iter().filter(|v| v.site_seed == site.seed).collect();
            if group.is_empty() {
                continue;
            }
            let c = plan(site.raw);
            let (cy, sy) = (site.yaw.cos(), site.yaw.sin());
            let on_b = |lx: f64, lz: f64| -> [f64; 2] { [c[0] + lx * cy - lz * sy, c[1] + lx * sy + lz * cy] };
            let bp_side = if site.seed % 2 == 0 { -1.0 } else { 1.0 };
            let s = site.seed;

            // Exact props matching `dolores_life::dress_blanket_props`
            let mut props: Vec<(&str, [f64; 2], f64)> = vec![
                ("backpack", on_b(bp_side * (site.hw * 0.72), -site.hd * 0.56), 0.24),
            ];
            if hash01(s, 5) < 0.52 {
                props.push(("tote", on_b(-bp_side * (site.hw * 0.68), site.hd * 0.48), 0.22));
            }
            if hash01(s, 9) < 0.65 {
                props.push(("jacket", on_b(bp_side * (site.hw * 0.44), site.hd * 0.58), 0.20));
            }
            if matches!(s, 203 | 204 | 206 | 210) {
                props.push(("cooler", on_b(-bp_side * (site.hw + 0.30), -site.hd * 0.25), 0.24));
            }
            if hash01(s, 23) < 0.68 {
                props.push(("thermos", on_b(bp_side * (site.hw * 0.34), -site.hd * 0.34), 0.08));
            }
            if site.style == 6 || matches!(s, 201 | 205 | 301 | 303) {
                props.push(("sunhat", on_b(-bp_side * (site.hw * 0.34), -site.hd * 0.42), 0.19));
            }
            if matches!(s, 302 | 303 | 305 | 207 | 101) {
                props.push(("book", on_b(0.06 * bp_side, 0.24), 0.14));
            }
            if site.shade != 0 {
                let (ox, oz, rad) = if site.shade == 1 { (1.65, -0.75, 1.05) } else { (1.30, -0.55, 0.85) };
                props.push(("tent", plan(eo_landmarks::dolores_life::gear_raw(site.raw, [ox, oz])), rad));
            }
            if site.bikes == 1 {
                props.push(("bike1", plan(eo_landmarks::dolores_life::gear_raw(site.raw, [-2.45, 0.85])), 0.85));
                props.push(("bike2", plan(eo_landmarks::dolores_life::gear_raw(site.raw, [-2.15, 2.35])), 0.85));
            }

            // 1. Check every body part against every prop
            for v in &group {
                for (part, pt) in body_points(v) {
                    for &(pname, ppos, prad) in &props {
                        if pname == "book" && v.reading_book && (part == "hand-l" || part == "hand-r") {
                            continue; // hands are meant to rest right beside the open book being read
                        }
                        let dist = (pt[0] - ppos[0]).hypot(pt[1] - ppos[1]);
                        let min_clear = prad + 0.12;
                        if dist < min_clear {
                            violations.push(format!(
                                "seed {} visitor {} ({:?}) {} dist={:.2}m < {:.2}m from {}",
                                site.seed, v.key, v.family, part, dist, min_clear, pname
                            ));
                        }
                    }
                }
            }

            // 2. Check sibling visitors on the same blanket never overlap limbs
            for i in 0..group.len() {
                let pts_a = body_points(group[i]);
                for j in (i + 1)..group.len() {
                    let pts_b = body_points(group[j]);
                    for (pa, a) in &pts_a {
                        for (pb, b) in &pts_b {
                            let d = (a[0] - b[0]).hypot(a[1] - b[1]);
                            if d < 0.26 {
                                violations.push(format!(
                                    "seed {} {} ({}) too close ({:.2}m) to {} ({})",
                                    site.seed, group[i].key, pa, d, group[j].key, pb
                                ));
                            }
                        }
                    }
                }
            }
        }

        assert!(violations.is_empty(), "Blanket prop/sibling collisions found:\n{}", violations.join("\n"));
    }
}

pub(crate) fn pose(family:Family)->eo_sim::activities::Pose {
    use eo_sim::activities::Pose;
    match family {
        Family::LieBack=>Pose::LieBack, Family::LieSide=>Pose::LieSide, Family::LieStomach=>Pose::LieStomach,
        Family::Wait=>Pose::Wait, Family::SitBench=>Pose::Sit, Family::SitBenchPhone=>Pose::SitPhone,
        Family::SitLounge=>Pose::Lounge, Family::Talk=>Pose::Talk, Family::Listen=>Pose::Listen,
        Family::Photo=>Pose::Photo, Family::Call=>Pose::Call, Family::PhoneBrowse | Family::Text=>Pose::Browse,
        _=>Pose::Idle,
    }
}

/// The park supplies the blanket, play area and supported paths. LifeSim
/// decides when each person walks, rests, watches or talks.
pub(crate) fn register(catalog:&eo_sim::activities::Catalog,ground:&Ground,decks:Option<&Decks>) {
    use eo_sim::activities::{Site,Pose};
    if !enabled() {return;}
    let mut sites=vec![];
    for v in plan_blanket_visitors() {
        let mut s=Site::new(format!("dolores/{}",v.key));
        let [x,z]=v.pos;
        let (y,tilt)=if v.is_lounge {
            let (y,rot)=lounge_pose(ground,x,z,v.yaw,lounge_slope_blend(v.family),v.on_cloth);
            (y,(Quat::from_array(rot)*Quat::from_rotation_y(-v.yaw)).to_array())
        } else {(drawn_ground_y(ground,x,z),Quat::IDENTITY.to_array())};
        let a=s.point([x,y,z]);s.tilt(a,tilt);s.start(a);
        s.action(a,pose(v.family),v.yaw as f64,16.,[0.,24.]);sites.push(s);
    }
    for st in STROLLERS.iter() {
        let mut s=Site::new(format!("dolores/{}",st.tag));
        let a=plan(st.a);let b=plan(st.b);
        let n=((a[0]-b[0]).hypot(a[1]-b[1])).ceil().max(2.) as usize;
        for i in 0..=n {
            let [x,z]=[0,1].map(|j|a[j]+(b[j]-a[j])*i as f64/n as f64);
            let y=if st.use_deck {deck_or_ground_y(ground,decks,x,z,0.08)}else{drawn_ground_y(ground,x,z)};
            let node=s.point([x,y,z]);
            if i>0 {s.path(i-1,node,st.speed as f64);}
            if i==n || i==0 || i==n/2 {
                let yaw=(a[0]-b[0]).atan2(a[1]-b[1]);
                s.action(node,if i==n/2 {Pose::Photo} else {Pose::Wait},yaw,3.,[0.,24.]);
            }
        }
        s.start((n as f64*st.t0.rem_euclid(1.)) as usize);
        sites.push(s);
    }
    for pg in PLAYGROUND_SPOTS {
        let mut s=Site::new(format!("dolores/{}",pg.tag));
        let [x,z]=plan(pg.raw);
        let a=s.point([x,deck_or_ground_y(ground,decks,x,z,0.14),z]);
        s.action(a,pose(pg.family),pg.yaw as f64,8.,[0.,24.]);s.start(a);sites.push(s);
    }
    catalog.publish("dolores",sites);
}
