//! Street signs from SFMTA's own inventory (street-signs.js): every listed
//! post with its plates stacked in inventory order, the top plate's bottom at
//! the CA MUTCD 2A.18 mounting height (`sign-mounting-height-urban`: 7 ft, or
//! higher so the lowest plate stays at 6 ft), each plate facing its listed
//! yaw; a post the city geocoded onto carriageway, a junction, a driveway
//! mouth or a kerb ramp moved to the nearest kerb seat
//! (`createStreetSignKerbSnap`, CA MUTCD 2A.16 lateral offset
//! `sign-lateral-offset-urban`), dropped when no kerb is within the snap
//! reach; a post repeating every plate of a post already placed within the
//! merge radius collapsed (F3). With [`set_merge_posts`] (eo-app; its
//! `--no-sign-post-merge` leaves it off), a post seated within the merge
//! radius of one already placed is that pole: the inventory lists the signs
//! of one physical pole under several records, often at the same point, and
//! each stood its own post (one 0-15 cm in front of another's plates). Its
//! plates hang on the pole already standing: a repeated plate (same face,
//! same facing) is dropped; a plate back to back with the pole's plates
//! (facings at least `BACK_TO_BACK_DEG` apart) shares their height; any other
//! plate that would cross one goes under the pole's plates of that facing
//! (keeping the secondary-plate minimum), else over all of them, and the pole
//! reaches its top plate.
//!
//! Differences from the JS, stated: posts are planned per 128 m tile of their
//! listed point in inventory order (the JS plans a 180 m window round the
//! camera in cell order), so a merge across a tile border is not made; the
//! post is grounded on the drawn surface at its seat.

use crate::{Live, Model, Prop, PropsWorld, station_at};
use std::collections::HashMap;

const INCH_M: f64 = 0.0254;
/// The JS merge rule (`SIGN_MERGE`: 0.9 m, 20 deg).
const MERGE_M: f64 = 0.9;
const MERGE_YAW_DEG: f64 = 20.0;
/// Two plates on one pole facing at least this far apart are back to back and may share a
/// height; nearer facings (a corner's two plates at 90 deg) would cross each other's edges.
const BACK_TO_BACK_DEG: f64 = 150.0;
/// Clean CA MUTCD inter-plate vertical clearance gap (m) when [`clean_sign_stacks`] is active so
/// stacked rectangular and diamond plates never touch or clip brackets/corners.
const CLEAN_STACK_GAP_M: f64 = 0.06;
/// Co-axial/duplicate curb sign-pole merge radius (m) under [`clean_sign_stacks`] (eliminating
/// duplicate poles jammed `< 1.5 m` apart while preserving orthogonal crosswalk/curb pairs).
const CLEAN_MERGE_M: f64 = 1.65;
/// Maximum plates merged onto a single urban curb post under [`clean_sign_stacks`] (eliminating
/// 4-5 plate colliding totem stacks; critical regulatory/crossing plates may use up to 3 if within cap).
const MAX_CLEAN_MERGED_PLATES: usize = 2;
/// Maximum top height (m) allowed when merging extra plates onto an urban post under [`clean_sign_stacks`].
const MAX_CLEAN_POST_TOP_M: f64 = 3.60;

static MERGE_POSTS: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
static AGED_SIGNS: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Clean CA MUTCD vertical plate separation, stack capping, and duplicate curb-pole deduplication.
fn clean_sign_stacks_at(x: f64, z: f64) -> bool {
    if aged_signs() {
        return true;
    }
    if !eo_landmarks::features::corridor_plaza_arch() {
        return false;
    }
    let s = eo_data::groundscale::scale().max(1e-6);
    let (u, v) = crate::embarcadero_props::ferry_uv(x, z);
    let (us, vs) = (u / s, v / s);
    (-160.0..=380.0).contains(&us) && (-180.0..=210.0).contains(&vs)
}

/// Whether clean CA MUTCD single-post deduplication is active for tile `key`:
/// `--aged-signs` activates it citywide; `--corridor-plaza-arch` activates it strictly inside
/// the Embarcadero / Ferry Building corridor so distant downtown/SoMa tiles stay bit-identical.
fn clean_sign_stacks_tile(key: (i32, i32)) -> bool {
    if aged_signs() {
        return true;
    }
    if !eo_landmarks::features::corridor_plaza_arch() {
        return false;
    }
    let cx = (key.0 as f64 + 0.5) * 128.0;
    let cz = (key.1 as f64 + 0.5) * 128.0;
    clean_sign_stacks_at(cx, cz)
}

/// One pole per spot: a post seated within the merge radius of one already placed hangs its
/// plates on it (eo-app; `--no-sign-post-merge` leaves it off). Off in the library unless set.
pub fn set_merge_posts(on: bool) {
    MERGE_POSTS.store(on, std::sync::atomic::Ordering::Relaxed);
}

pub fn merge_posts() -> bool {
    MERGE_POSTS.load(std::sync::atomic::Ordering::Relaxed)
}

/// (`--aged-signs` / `--no-aged-signs`) Enable subtle deterministic post lean (`<= 1.2°` max,
/// strictly within CA MUTCD tolerance) on non-critical standalone street sign posts (never tilting
/// critical regulatory/crossing posts, signal poles, or mast arms). Off by default so baseline
/// `medium` stays bit-identical.
pub fn set_aged_signs(on: bool) {
    AGED_SIGNS.store(on, std::sync::atomic::Ordering::Relaxed);
}

pub fn aged_signs() -> bool {
    AGED_SIGNS.load(std::sync::atomic::Ordering::Relaxed)
}

/// Hard upper bound on standalone street-sign post lean tangent (`tan(1.5°) = 0.026186` m/m),
/// kept strictly within CA MUTCD legibility & plumbness tolerances.
pub const MAX_POST_LEAN_TAN: f64 = 0.0261859215654415; // 1.5 deg

/// Organic upper lean bound for non-critical weathered sign posts (`1.2°` max).
pub const AGED_POST_LEAN_MAX_DEG: f64 = 1.2;

/// True for safety-critical regulatory and pedestrian/school crossing sign faces whose standalone
/// posts remain strictly plumb (`0°` lean) even when `--aged-signs` is enabled.
pub fn is_critical_sign_face(face: &str) -> bool {
    matches!(
        face,
        "stop"
            | "allWay"
            | "yield"
            | "doNotEnter"
            | "school"
            | "schoolAhead"
            | "pedestrian"
            | "oneWayRight"
            | "oneWayLeft"
    )
}

/// Deterministic subtle post lean `(dx_per_m, dz_per_m)` for a non-critical standalone street sign
/// post at `(x, z)` when `--aged-signs` is enabled (zero when disabled). Never applied to critical
/// regulatory/crossing posts, signal poles, or overhead mast arms.
///
/// ~35% of non-critical posts stay nearly plumb (`< 0.38°`), ~45% carry mild urban lean
/// (`0.45°..0.95°`), and ~20% carry noticeable coastal aged lean (`0.95°..1.20°`), strictly clamped
/// to `<= 1.2°` (`<= MAX_POST_LEAN_TAN`).
pub fn post_lean_xz(x: f64, z: f64) -> [f64; 2] {
    if !aged_signs() {
        return [0.0, 0.0];
    }
    post_lean_xz_forced(x, z)
}

/// Pure deterministic post-lean generator (used by [`post_lean_xz`] and unit tests).
pub fn post_lean_xz_forced(x: f64, z: f64) -> [f64; 2] {
    let qx = (x * 10.0).round() as i64 as u64;
    let qz = (z * 10.0).round() as i64 as u64;
    let mut h = qx.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ qz.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    h ^= h >> 30;
    h = h.wrapping_mul(0x94D0_49BB_1331_11EB);
    h ^= h >> 27;
    let u_ang = ((h & 0xffff) as f64) / 65536.0;
    let u_mag = (((h >> 16) & 0xffff) as f64) / 65536.0;
    // Skewed distribution: ~35% nearly vertical, ~45% mild 0.45°..0.95°, ~20% aged 0.95°..1.20°.
    let deg = if u_mag < 0.35 {
        u_mag / 0.35 * 0.38
    } else if u_mag < 0.80 {
        0.45 + (u_mag - 0.35) / 0.45 * 0.50
    } else {
        0.95 + (u_mag - 0.80) / 0.20 * (AGED_POST_LEAN_MAX_DEG - 0.95)
    };
    let mag = deg.min(AGED_POST_LEAN_MAX_DEG).to_radians().tan().min(MAX_POST_LEAN_TAN);
    let ang = u_ang * std::f64::consts::TAU;
    [ang.cos() * mag, ang.sin() * mag]
}

/// Pure deterministic post-lean resolver honoring [`is_critical_sign_face`]: returns `[0.0, 0.0]`
/// when any mounted face is safety-critical, otherwise [`post_lean_xz_forced`].
pub fn post_lean_xz_for_faces_forced(x: f64, z: f64, faces: &[&str]) -> [f64; 2] {
    if faces.iter().any(|f| is_critical_sign_face(f)) {
        return [0.0, 0.0];
    }
    post_lean_xz_forced(x, z)
}

/// Pack a standalone `Model::SignPost` lean `(lx, lz)` (`|l| <= 0.03` m/m) into its unused
/// `Prop::variant: u16` field (`0` encodes exact plumb `[0.0, 0.0]`).
pub fn pack_post_lean_variant(lean: [f64; 2]) -> u16 {
    if lean[0].abs() < 1e-6 && lean[1].abs() < 1e-6 {
        return 0;
    }
    let q = |v: f64| -> u8 {
        ((v / 0.03).clamp(-1.0, 1.0) * 127.0).round().clamp(-127.0, 127.0) as i8 as u8
    };
    (q(lean[0]) as u16) | ((q(lean[1]) as u16) << 8)
}

/// Unpack a `Model::SignPost` lean `(dx_per_m, dz_per_m)` from `Prop::variant`.
pub fn unpack_post_lean_variant(variant: u16) -> [f32; 2] {
    if variant == 0 {
        return [0.0, 0.0];
    }
    let lx = ((variant & 0xff) as u8 as i8) as f32 / 127.0 * 0.03;
    let lz = ((variant >> 8) as u8 as i8) as f32 / 127.0 * 0.03;
    [lx, lz]
}

#[allow(non_snake_case)]
pub fn SIGN_CELL_M(js: &crate::JsProps) -> f64 {
    js.num("streetSigns", "cellM")
}

fn plate_yaw(code: i32, fallback: f64) -> f64 {
    if code == 255 { fallback } else { code as f64 / 254.0 * std::f64::consts::TAU }
}

fn yaw_gap(a: f64, b: f64) -> f64 {
    let d = (a - b).abs() % std::f64::consts::TAU;
    if d > std::f64::consts::PI { std::f64::consts::TAU - d } else { d }
}

/// `SNAP_CELL_M` of street-signs.js.
const SNAP_CELL_M: f64 = 32.0;

/// `segmentCells`: plan ribbons bucketed by 32 m cells, padded by their own reach.
pub fn entry_cells(w: &PropsWorld) -> &HashMap<(i32, i32), Vec<u32>> {
    let reach = w.js.num("streetSigns", "snapReachM");
    w.snap_cells.get_or_init(|| {
        let mut cells: HashMap<(i32, i32), Vec<u32>> = HashMap::new();
        for (ei, e) in w.street.plan.entries.iter().enumerate() {
            // (a structure's leg into a junction, eo-street joins, is not drawn.)
            if e.points.len() < 2 || !(e.half > 0.0) || e.structure_leg.is_some() {
                continue;
            }
            let pad = e.half + e.walks[0].max(e.walks[1]) + reach;
            let (mut x0, mut x1, mut z0, mut z1) = (f64::INFINITY, f64::NEG_INFINITY, f64::INFINITY, f64::NEG_INFINITY);
            for p in &e.points {
                x0 = x0.min(p[0]);
                x1 = x1.max(p[0]);
                z0 = z0.min(p[1]);
                z1 = z1.max(p[1]);
            }
            for gx in ((x0 - pad) / SNAP_CELL_M).floor() as i32..=((x1 + pad) / SNAP_CELL_M).floor() as i32 {
                for gz in ((z0 - pad) / SNAP_CELL_M).floor() as i32..=((z1 + pad) / SNAP_CELL_M).floor() as i32 {
                    cells.entry((gx, gz)).or_default().push(ei as u32);
                }
            }
        }
        cells
    })
}

/// True when `(x, z)` lies on or at a corner of a major arterial / boulevard corridor
/// (motorway/trunk/primary/secondary or named SF arterial) where residential speed-hump
/// (`W17-1`) signs must never appear (`embarcadero_mission` Pin ⑥).
pub fn is_major_arterial_at(w: &PropsWorld, x: f64, z: f64) -> bool {
    let cells = entry_cells(w);
    let cell = ((x / SNAP_CELL_M).floor() as i32, (z / SNAP_CELL_M).floor() as i32);
    let Some(list) = cells.get(&cell) else {
        return false;
    };
    let corner_reach = w.std.no_parking_daylighting.max(w.std.sign_lateral_typical * 4.0);
    for &ei in list {
        let e = &w.street.plan.entries[ei as usize];
        let seg = w.segment_of(e);
        let major_hw = matches!(
            seg.highway.as_str(),
            "motorway"
                | "motorway_link"
                | "trunk"
                | "trunk_link"
                | "primary"
                | "primary_link"
                | "secondary"
                | "secondary_link"
        );
        let major_name = matches!(
            seg.street_name.as_str(),
            "The Embarcadero"
                | "Market Street"
                | "Van Ness Avenue"
                | "Octavia Boulevard"
                | "Fell Street"
                | "Oak Street"
                | "Mission Street"
                | "Cesar Chavez Street"
                | "Bayshore Boulevard"
                | "Geary Boulevard"
                | "19th Avenue"
                | "Lombard Street"
        );
        if !major_hw && !major_name {
            continue;
        }
        let max_d = e.half + e.walks[0].max(e.walks[1]) + corner_reach;
        for seg_pts in e.points.windows(2) {
            let (a, b) = (seg_pts[0], seg_pts[1]);
            let (dx, dz) = (b[0] - a[0], b[1] - a[1]);
            let len2 = dx * dx + dz * dz;
            let t = if len2 > 1e-12 {
                (((x - a[0]) * dx + (z - a[1]) * dz) / len2).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let px = a[0] + dx * t;
            let pz = a[1] + dz * t;
            if (x - px).hypot(z - pz) <= max_d {
                return true;
            }
        }
    }
    false
}

/// Urban post-mounted plate dimension caps `(max_width_m, max_height_m)` read strictly
/// from `CaStandards` (`stop-sign-size`: `multiLaneConventional` / `singleLaneConventional`).
fn urban_post_plate_cap() -> (f64, f64) {
    static CAP: std::sync::OnceLock<(f64, f64)> = std::sync::OnceLock::new();
    *CAP.get_or_init(|| {
        let ca = eo_data::CaStandards::bundled().ok();
        let w = ca
            .as_ref()
            .and_then(|c| c.metric_key("stop-sign-size", "multiLaneConventional").ok())
            .unwrap_or(0.9144);
        let h = ca
            .as_ref()
            .and_then(|c| c.metric_key("stop-sign-size", "singleLaneConventional").ok())
            .unwrap_or(0.762);
        (w, h)
    })
}

/// `createStreetSignKerbSnap(plan, { postRadiusM })` applied to one listed point:
/// the seat, or None (dropped). `paved` refuses a seat with no drawn paving.
pub fn snap(w: &PropsWorld, x: f64, z: f64, edge_m: f64, post_r: f64, paved: bool) -> Option<(f64, f64, f64)> {
    snap_with(w, x, z, edge_m, post_r, paved, &|_, _| true)
}

/// `snap` refusing every seat `free` does not take too (the listed point
/// and each kerb seat tried): `--structures` keeps a post off the columns
/// and out of the decks (`plan_tile_clear`).
pub fn snap_with(w: &PropsWorld, x: f64, z: f64, edge_m: f64, post_r: f64, paved: bool, free: &dyn Fn(f64, f64) -> bool) -> Option<(f64, f64, f64)> {
    let typical = w.std.sign_lateral_typical;
    let limited = w.std.sign_lateral_limited;
    let reach = w.js.num("streetSigns", "snapReachM");
    let step = w.js.num("streetSigns", "snapStepM");
    let r = post_r.max(0.0);
    let edge = r.max(edge_m);
    let ramp_r = if w.street.o.streetscape {
        (w.std.detectable_warning_depth * 0.5).max(r)
    } else {
        r
    };
    let on_planned_sidewalk = |x: f64, z: f64| -> bool {
        if !w.street.uses_streetscape_for_tile(eo_street::tile_key(x, z)) {
            return w.street.paved_at(x, z).is_some();
        }
        // Under `--streetscape` (or localized `--real-switchbacks`), require actual `eo-streetscape`
        // sidewalk paving strictly outside curb ramps, tactile detectable-warning pads, and
        // crosswalk aprons (`embarcadero_mission` Pin ⑥), and never `Layer::Verge` slopes or deep building aprons.
        w.street.streetscape_is_walk_surface_at(x, z)
    };
    let clear = |x: f64, z: f64, clear_m: f64| {
        w.roadway.hit(x, z, clear_m).is_none()
            && !w.roadway.ramp_hit(x, z, ramp_r)
            && (!w.street.uses_streetscape_for_tile(eo_street::tile_key(x, z))
                || !w.street.streetscape_on_curb_ramp_or_crosswalk_apron_at(x, z, ramp_r))
            && (!paved || on_planned_sidewalk(x, z))
            && !w.street.streetscape_in_stairway_at(x, z, r.max(0.15))
            && !w.street.streetscape_in_switchback_roadway_at(x, z, clear_m)
            && !w.street.streetscape_in_switchback_terrace_at(x, z, 0.25)
            && free(x, z)
    };
    let clear_m = edge + limited;
    let listed_clear = clear(x, z, clear_m);
    if listed_clear && !w.street.o.streetscape {
        return Some((x, z, 0.0));
    }
    // Under `--streetscape`, keep listed urban sign posts in the curbside furnishing zone
    // (CA MUTCD 2A.16 `sign_lateral_typical`) aligned with meters, bins, and trees rather than
    // accepting raw geocoded points stranded inland across the pedestrian clear path (`valencia_18th`).
    let mut inland_in_walk = false;
    if listed_clear && w.street.o.streetscape {
        let cells = entry_cells(w);
        let mut nearest_d_curb = f64::INFINITY;
        let mut nearest_walk = 0.0f64;
        if let Some(list) = cells.get(&((x / SNAP_CELL_M).floor() as i32, (z / SNAP_CELL_M).floor() as i32)) {
            for &ei in list {
                let e = &w.street.plan.entries[ei as usize];
                for seg_pts in e.points.windows(2) {
                    let (a, b) = (seg_pts[0], seg_pts[1]);
                    let (dx, dz) = (b[0] - a[0], b[1] - a[1]);
                    let len2 = dx * dx + dz * dz;
                    let t = if len2 > 1e-12 {
                        (((x - a[0]) * dx + (z - a[1]) * dz) / len2).clamp(0.0, 1.0)
                    } else {
                        0.0
                    };
                    let px = a[0] + dx * t;
                    let pz = a[1] + dz * t;
                    let d = (x - px).hypot(z - pz);
                    let d_curb = d - e.half;
                    if d_curb >= 0.0 && d_curb < nearest_d_curb {
                        let len = len2.sqrt().max(1e-9);
                        let lat = (x - px) * (-dz / len) + (z - pz) * (dx / len);
                        nearest_d_curb = d_curb;
                        nearest_walk = if lat >= 0.0 { e.walks[0] } else { e.walks[1] };
                    }
                }
            }
        }
        let furnish_max = typical + edge + limited;
        if nearest_d_curb.is_finite() && nearest_d_curb > furnish_max && nearest_d_curb < nearest_walk {
            inland_in_walk = true;
        } else {
            return Some((x, z, 0.0));
        }
    }
    let mut best: Option<(f64, f64, f64)> = None;
    // Ribbons whose padded box reaches the point (the JS buckets them by 32 m cells).
    let cells = entry_cells(w);
    let empty = vec![];
    for &ei in cells.get(&((x / SNAP_CELL_M).floor() as i32, (z / SNAP_CELL_M).floor() as i32)).unwrap_or(&empty) {
        let e = &w.street.plan.entries[ei as usize];
        // projectOnto: arc length and signed lateral.
        let mut hit: Option<(f64, f64, f64)> = None;
        for i in 0..e.points.len() - 1 {
            let (a, b) = (e.points[i], e.points[i + 1]);
            let (dx, dz) = (b[0] - a[0], b[1] - a[1]);
            let len = dx.hypot(dz);
            if !(len > 1e-9) {
                continue;
            }
            let (tx, tz) = (dx / len, dz / len);
            let along = ((x - a[0]) * tx + (z - a[1]) * tz).clamp(0.0, len);
            let (px, pz) = (a[0] + tx * along, a[1] + tz * along);
            let d = (x - px).hypot(z - pz);
            if hit.is_some_and(|h| d >= h.2) {
                continue;
            }
            hit = Some((e.cum[i] + along, (x - px) * -tz + (z - pz) * tx, d));
        }
        let Some((hs, hu, hd)) = hit else { continue };
        if hd - e.half > reach {
            continue;
        }
        let near = if hu >= 0.0 { 1.0 } else { -1.0 };
        for side in [near, -near] {
            let walk = if side > 0.0 { e.walks[0] } else { e.walks[1] };
            if !(walk > 0.0) {
                continue;
            }
            for offset in [typical, limited] {
                if offset + edge + r > walk {
                    continue;
                }
                let lateral = e.half + offset + edge;
                let mut found = false;
                let mut k = 0usize;
                loop {
                    let ds = (if k % 2 == 0 { 1.0 } else { -1.0 }) * (k as f64 / 2.0).ceil() * step;
                    k += 1;
                    if ds.abs() > reach || best.is_some_and(|b| ds.abs() > b.2) {
                        break;
                    }
                    let s = hs + ds;
                    if s < 0.0 || s > e.length {
                        continue;
                    }
                    let f = station_at(e, s, true);
                    let miter = if f.miter != 0.0 { f.miter } else { 1.0 };
                    let px = f.x + f.nx * side * lateral * miter;
                    let pz = f.z + f.nz * side * lateral * miter;
                    let moved = (px - x).hypot(pz - z);
                    if moved > reach || best.is_some_and(|b| moved >= b.2) {
                        continue;
                    }
                    if !clear(px, pz, clear_m - 0.01) {
                        continue;
                    }
                    best = Some((px, pz, moved));
                    found = true;
                }
                if found {
                    break;
                }
            }
        }
    }
    if best.is_none() && inland_in_walk {
        return Some((x, z, 0.0));
    }
    best
}

/// The posts and plates of one tile (posts whose listed point is in it).
pub fn plan_tile(w: &PropsWorld, key: (i32, i32)) -> Vec<Prop> {
    plan_posts(w, key, true).into_iter().flat_map(|p| p.props).collect()
}

/// `plan_tile` with every post kept clear of the grade-separated roads `s`
/// (`--structures`, stage A6): the kerb snap moves a post whose seat is on
/// a column or under a deck too low for it to the nearest clear seat along
/// its kerb, and drops it where none is.
pub fn plan_tile_clear(w: &PropsWorld, s: &eo_structures::StructureWorld, key: (i32, i32)) -> Vec<Prop> {
    plan_posts_with(w, key, true, Some(s)).into_iter().flat_map(|p| p.props).collect()
}

pub struct PlacedPost {
    pub index: u32,
    pub listed: [f64; 2],
    pub seat: [f64; 2],
    pub moved_m: f64,
    /// (face index, yaw, centre y above ground) per plate.
    pub plates: Vec<(u16, f64, f64)>,
    /// (yaw, bottom, top above ground) per plate: what a plate hung on this pole must not cross.
    pub spans: Vec<(f64, f64, f64)>,
    /// The drawn surface at the seat, and the pole's top above it.
    pub ground: f64,
    pub top: f64,
    pub props: Vec<Prop>,
}

fn is_one_way_face(face: &str) -> bool {
    matches!(face, "oneWayRight" | "oneWayLeft")
}

fn is_do_not_enter_face(face: &str) -> bool {
    face == "doNotEnter"
}

/// Hang the plates of a post seated on `host`'s spot (`merge_posts`) on `host`.
#[allow(clippy::too_many_arguments)]
fn mount_on(
    host: &mut PlacedPost,
    stack: &[(u16, f64, f64, i32)],
    faces: &[String],
    top: f64,
    post_yaw: Option<f64>,
    post_r: f64,
    secondary_min: f64,
    stack_has_critical: bool,
    clean: bool,
) {
    let max_yaw = MERGE_YAW_DEG.to_radians();
    let back = BACK_TO_BACK_DEG.to_radians();
    let host_has_dne = host
        .plates
        .iter()
        .any(|q| faces.get(q.0 as usize).is_some_and(|f| is_do_not_enter_face(f)));
    // Follow the host post's actual packed lean so merged plates stay 100% flush with the pole shaft,
    // EXCEPT if any newly mounted plate is a safety-critical regulatory/crossing sign (`STOP`, `YIELD`,
    // `ONE WAY`, `DO NOT ENTER`, `PED XING`, `SCHOOL`): straighten the host post and its existing
    // plates cleanly back to strictly plumb `[0.0, 0.0]`.
    let old_lean = host
        .props
        .last()
        .filter(|p| p.model == Model::SignPost)
        .map(|p| {
            let u = unpack_post_lean_variant(p.variant);
            [u[0] as f64, u[1] as f64]
        })
        .unwrap_or([0.0, 0.0]);
    let mut lean = old_lean;
    let mut straightened = false;
    let ensure_plumb = |host: &mut PlacedPost, lean: &mut [f64; 2], straightened: &mut bool| {
        if *straightened {
            return;
        }
        if lean[0].abs() > 1e-6 || lean[1].abs() > 1e-6 {
            for prop in &mut host.props {
                match prop.model {
                    Model::SignPlate => {
                        let h_mid = prop.pos[1] - host.ground;
                        prop.pos[0] -= lean[0] * h_mid;
                        prop.pos[2] -= lean[1] * h_mid;
                    }
                    Model::SignPost => {
                        prop.variant = 0;
                    }
                    _ => {}
                }
            }
        }
        *lean = [0.0, 0.0];
        *straightened = true;
    };
    if !clean && stack_has_critical {
        ensure_plumb(host, &mut lean, &mut straightened);
    }
    let host_primary_yaw = host.plates.first().map(|q| q.1);
    let mut cursor = top;
    for pl in stack {
        let h = pl.2;
        let yaw = plate_yaw(pl.3, post_yaw.unwrap_or(0.0));
        let is_crit = faces.get(pl.0 as usize).is_some_and(|f| is_critical_sign_face(f));
        let mut bottom = cursor - h;
        cursor = if clean { bottom - CLEAN_STACK_GAP_M } else { bottom };
        // CA MUTCD Fig. 2B-12: when `ONE WAY` (R6-1) shares a corner pole with `DO NOT ENTER`
        // (R5-1), mount `ONE WAY` cleanly above `DO NOT ENTER` rather than tucking it underneath.
        let mount_above_dne =
            host_has_dne && faces.get(pl.0 as usize).is_some_and(|f| is_one_way_face(f));
        if clean {
            // 1. Never duplicate an existing sign face category on the same curb pole (at any yaw).
            if host.plates.iter().any(|q| q.0 == pl.0) {
                continue;
            }
            // 2. Keep non-critical plates facing with the pole's primary traffic direction so
            //    mismatched opposite-facing backs never jut out behind front-facing signs.
            if !is_crit && host_primary_yaw.is_some_and(|hy| yaw_gap(hy, yaw) > 65.0_f64.to_radians()) {
                continue;
            }
            // 3. Enforce CA MUTCD urban single-post plate count cap (no 4-5 plate totem stacks).
            let max_plates = if is_crit { MAX_CLEAN_MERGED_PLATES + 1 } else { MAX_CLEAN_MERGED_PLATES };
            if host.plates.len() >= max_plates {
                continue;
            }
            // 4. Require strictly disjoint vertical spans with `CLEAN_STACK_GAP_M` breathing room
            //    across ALL plates on the pole so no two plates ever overlap or clip.
            let gap = CLEAN_STACK_GAP_M;
            let overlaps = |b: f64, spans: &[(f64, f64, f64)]| {
                spans.iter().any(|s| b < s.2 + gap - 1e-4 && b + h > s.1 - gap + 1e-4)
            };
            if mount_above_dne {
                let high = host.spans.iter().map(|s| s.2).fold(host.top, f64::max);
                bottom = high + gap;
            } else if overlaps(bottom, &host.spans) {
                let low = host.spans.iter().map(|s| s.1).fold(f64::INFINITY, f64::min);
                let high = host.spans.iter().map(|s| s.2).fold(host.top, f64::max);
                let cand_below = low - gap - h;
                let cand_above = high + gap;
                if cand_below >= secondary_min && !overlaps(cand_below, &host.spans) {
                    bottom = cand_below;
                } else if cand_above + h <= MAX_CLEAN_POST_TOP_M && !overlaps(cand_above, &host.spans) {
                    bottom = cand_above;
                } else {
                    continue;
                }
            } else if bottom + h > MAX_CLEAN_POST_TOP_M {
                continue;
            }
            if is_crit {
                ensure_plumb(host, &mut lean, &mut straightened);
            }
        } else {
            // the pole already carries this face this way.
            if host.plates.iter().any(|q| q.0 == pl.0 && yaw_gap(q.1, yaw) <= max_yaw) {
                continue;
            }
            let crosses = |b: f64, spans: &[(f64, f64, f64)]| spans.iter().any(|s| yaw_gap(s.0, yaw) < back && b < s.2 - 0.01 && b + h > s.1 + 0.01);
            if mount_above_dne {
                bottom = host.spans.iter().map(|s| s.2).fold(host.top, f64::max) + 0.02;
            } else if crosses(bottom, &host.spans) {
                let low = host.spans.iter().filter(|s| yaw_gap(s.0, yaw) < back).map(|s| s.1).fold(f64::INFINITY, f64::min);
                bottom = low - h;
                if bottom < secondary_min || crosses(bottom, &host.spans) {
                    bottom = host.spans.iter().map(|s| s.2).fold(host.top, f64::max);
                }
            }
        }
        host.spans.push((yaw, bottom, bottom + h));
        host.plates.push((pl.0, yaw, bottom + h / 2.0));
        host.top = host.top.max(bottom + h);
        let h_mid = bottom + h / 2.0;
        let plate = Prop {
            model: Model::SignPlate,
            pos: [
                host.seat[0] + lean[0] * h_mid + yaw.sin() * post_r,
                host.ground + h_mid,
                host.seat[1] + lean[1] * h_mid + yaw.cos() * post_r,
            ],
            yaw,
            scale: [pl.1 as f32, h as f32, 1.0],
            variant: pl.0,
            live: Live::None,
        };
        let at = host.props.len().saturating_sub(1); // before the post (the last prop)
        host.props.insert(at, plate);
    }
    if let Some(post) = host.props.last_mut().filter(|p| p.model == Model::SignPost) {
        post.scale[1] = host.top as f32;
    }
}

pub fn plan_posts(w: &PropsWorld, key: (i32, i32), paved: bool) -> Vec<PlacedPost> {
    plan_posts_with(w, key, paved, None)
}

/// `plan_posts`, the posts kept clear of `structures` when given (`plan_tile_clear`).
pub fn plan_posts_with(w: &PropsWorld, key: (i32, i32), paved: bool, structures: Option<&eo_structures::StructureWorld>) -> Vec<PlacedPost> {
    let inv = &w.js.signs;
    let cell = SIGN_CELL_M(&w.js);
    let post_r = w.js.consts["signPostRadiusM"].as_f64().unwrap_or(0.0);
    let tile = eo_street::STREET_TILE_M;
    let (x0, z0) = (key.0 as f64 * tile, key.1 as f64 * tile);
    let mut idx: Vec<u32> = vec![];
    for cz in (z0 / cell).floor() as i32..=((z0 + tile) / cell).floor() as i32 {
        for cx in (x0 / cell).floor() as i32..=((x0 + tile) / cell).floor() as i32 {
            if let Some(v) = w.sign_cells_get(cx, cz) {
                idx.extend(v.iter().filter(|&&i| {
                    let (x, z) = (inv.posts[i as usize * 4] as f64 / 10.0, inv.posts[i as usize * 4 + 1] as f64 / 10.0);
                    eo_street::tile_key(x, z) == key
                }));
            }
        }
    }
    idx.sort_unstable();
    let mut placed: Vec<PlacedPost> = vec![];
    let mut seats: HashMap<(i64, i64), Vec<usize>> = HashMap::new();
    let max_yaw = MERGE_YAW_DEG.to_radians();
    let clean = clean_sign_stacks_tile(key);
    let seat_cell = if clean { CLEAN_MERGE_M } else { MERGE_M };
    let warning_face = inv.faces.iter().position(|f| f == "warning").map(|p| p as u16);
    let (cap_w, cap_h) = if w.street.o.streetscape { urban_post_plate_cap() } else { (f64::INFINITY, f64::INFINITY) };
    for i in idx {
        let o = i as usize * 4;
        let (lx, lz) = (inv.posts[o] as f64 / 10.0, inv.posts[o + 1] as f64 / 10.0);
        let on_major_arterial = w.street.o.streetscape && is_major_arterial_at(w, lx, lz);
        let n = inv.posts[o + 3] as usize;
        let first = w.sign_plate_start[i as usize] as usize * 4;
        let mut stack = vec![];
        let mut lower = 0.0;
        let mut post_yaw: Option<f64> = None;
        for k in 0..n {
            let q = first + k * 4;
            let (face, wi, hi, code) = (inv.plates[q], inv.plates[q + 1], inv.plates[q + 2], inv.plates[q + 3]);
            // Under `--streetscape`, never place W17-1 `"SPEED HUMP"` (`"warning"` face)
            // signs on major arterial intersections such as The Embarcadero & Mission
            // (`embarcadero_mission` Pin ⑥).
            if on_major_arterial && warning_face == Some(face as u16) {
                continue;
            }
            if code != 255 && post_yaw.is_none() {
                post_yaw = Some(plate_yaw(code, 0.0));
            }
            let mut pw = wi as f64 * INCH_M;
            let mut h = hi as f64 * INCH_M;
            // Under `--streetscape`, keep urban post-mounted corner plates within CA MUTCD
            // urban post-mount dimensions so oversized expressway plates never dominate
            // foreground pedestrian corners (`octavia_fell` Pin ④).
            if w.street.o.streetscape && (pw > cap_w || h > cap_h) {
                let s = (cap_w / pw.max(1e-6)).min(cap_h / h.max(1e-6)).min(1.0);
                pw *= s;
                h *= s;
            }
            if !stack.is_empty() {
                lower += h + if clean { CLEAN_STACK_GAP_M } else { 0.0 };
            }
            stack.push((face as u16, pw, h, code));
        }
        if stack.is_empty() {
            continue;
        }
        let edge = stack.iter().fold(0.0f64, |m, p| m.max(p.1 / 2.0));
        let top = w.std.sign_mount_min.max(w.std.sign_mount_secondary_min + lower) + stack[0].2;
        let seat = match structures {
            None => snap(w, lx, lz, edge, post_r, paved),
            Some(s) => {
                // the post and its widest plate, from the ground to its top.
                let free = |x: f64, z: f64| {
                    let g = w.ground(x, z);
                    !crate::clearance::blocked(s, &crate::clearance::Extent { x, z, r: edge.max(post_r), y0: g, y1: g + top }, None)
                };
                snap_with(w, lx, lz, edge, post_r, paved, &free)
            }
        };
        let Some((x, z, moved)) = seat else { continue };
        let (gx, gz) = ((x / seat_cell).floor() as i64, (z / seat_cell).floor() as i64);
        // One pole per spot (`merge_posts`): the nearest post placed within the merge radius takes the plates.
        // Under `clean_sign_stacks()`, also deduplicate co-axial or shared-face curb poles jammed `< 1.65 m`
        // apart while preserving distinct orthogonal pairs (such as `card7a`'s crosswalk diamond beside
        // its curb `NO STOPPING` / `BIKE ROUTE` pole).
        if merge_posts() {
            let coaxial_tol = 35.0_f64.to_radians();
            let coaxial_opp = 145.0_f64.to_radians();
            let mut host: Option<(f64, usize)> = None;
            for di in -1..=1 {
                for dj in -1..=1 {
                    for &p in seats.get(&(gx + di, gz + dj)).map(|v| v.as_slice()).unwrap_or(&[]) {
                        let d = (placed[p].seat[0] - x).hypot(placed[p].seat[1] - z);
                        let eligible = if d <= MERGE_M {
                            true
                        } else if clean && d <= CLEAN_MERGE_M {
                            let other = &placed[p];
                            stack.iter().any(|pl| {
                                let yaw = plate_yaw(pl.3, post_yaw.unwrap_or(0.0));
                                other.plates.iter().any(|q| {
                                    let g = yaw_gap(q.1, yaw);
                                    q.0 == pl.0 || g <= coaxial_tol || g >= coaxial_opp
                                })
                            })
                        } else {
                            false
                        };
                        if eligible && host.is_none_or(|h| d < h.0) {
                            host = Some((d, p));
                        }
                    }
                }
            }
            // CA MUTCD 2B.40 / Fig. 2B-12 wrong-way corner assembly pairing: when streetscape /
            // switchback geometry causes curb-snap to push a co-located `ONE WAY` (R6-1) or
            // `DO NOT ENTER` (R5-1) record onto a separate nearby kerb spot (while their listed
            // inventory points sit within 3.0 m on the same corner), stack both on one pole.
            if host.is_none() && (w.street.o.streetscape || w.street.o.real_switchbacks) {
                let all_ww = stack.iter().all(|pl| {
                    inv.faces
                        .get(pl.0 as usize)
                        .is_some_and(|f| is_one_way_face(f) || is_do_not_enter_face(f))
                });
                let has_ow = stack
                    .iter()
                    .any(|pl| inv.faces.get(pl.0 as usize).is_some_and(|f| is_one_way_face(f)));
                let has_dne = stack
                    .iter()
                    .any(|pl| inv.faces.get(pl.0 as usize).is_some_and(|f| is_do_not_enter_face(f)));
                if all_ww && (has_ow ^ has_dne) {
                    for (p, other) in placed.iter().enumerate() {
                        if moved <= 0.5 && other.moved_m <= 0.5 {
                            continue;
                        }
                        let d_listed = (other.listed[0] - lx).hypot(other.listed[1] - lz);
                        if d_listed > 3.0 {
                            continue;
                        }
                        let d_seat = (other.seat[0] - x).hypot(other.seat[1] - z);
                        if d_seat > 6.0 {
                            continue;
                        }
                        let other_complements = if has_ow {
                            other.plates.iter().any(|q| {
                                inv.faces.get(q.0 as usize).is_some_and(|f| is_do_not_enter_face(f))
                            })
                        } else {
                            other.plates.iter().any(|q| {
                                inv.faces.get(q.0 as usize).is_some_and(|f| is_one_way_face(f))
                            })
                        };
                        if other_complements && host.is_none_or(|h| d_listed < h.0) {
                            host = Some((d_listed, p));
                        }
                    }
                }
            }
            if let Some((_, p)) = host {
                let stack_has_critical = stack
                    .iter()
                    .any(|pl| inv.faces.get(pl.0 as usize).is_some_and(|f| is_critical_sign_face(f)));
                mount_on(
                    &mut placed[p],
                    &stack,
                    &inv.faces,
                    top,
                    post_yaw,
                    post_r,
                    w.std.sign_mount_secondary_min,
                    stack_has_critical,
                    clean,
                );
                continue;
            }
        }
        // F3: a post repeating every plate of a post placed within 0.9 m.
        let repeats = (-1..=1).any(|di| {
            (-1..=1).any(|dj| {
                seats.get(&(gx + di, gz + dj)).is_some_and(|v| {
                    v.iter().any(|&p| {
                        let other = &placed[p];
                        (other.seat[0] - x).hypot(other.seat[1] - z) <= MERGE_M
                            && stack.iter().all(|pl| {
                                let yaw = plate_yaw(pl.3, post_yaw.unwrap_or(0.0));
                                other.plates.iter().any(|q| q.0 == pl.0 && yaw_gap(q.1, yaw) <= max_yaw)
                            })
                    })
                })
            })
        });
        if repeats {
            continue;
        }
        let ground = w.ground(x, z);
        let has_critical = stack
            .iter()
            .any(|pl| inv.faces.get(pl.0 as usize).is_some_and(|f| is_critical_sign_face(f)));
        let lean = if has_critical { [0.0, 0.0] } else { post_lean_xz(x, z) };
        let mut cursor = top;
        let mut plates = vec![];
        let mut spans = vec![];
        let mut props = vec![];
        for pl in &stack {
            let bottom = cursor - pl.2;
            cursor = if clean { bottom - CLEAN_STACK_GAP_M } else { bottom };
            let yaw = plate_yaw(pl.3, post_yaw.unwrap_or(0.0));
            let h_mid = bottom + pl.2 / 2.0;
            plates.push((pl.0, yaw, h_mid));
            spans.push((yaw, bottom, bottom + pl.2));
            props.push(Prop {
                model: Model::SignPlate,
                pos: [
                    x + lean[0] * h_mid + yaw.sin() * post_r,
                    ground + h_mid,
                    z + lean[1] * h_mid + yaw.cos() * post_r,
                ],
                yaw,
                scale: [pl.1 as f32, pl.2 as f32, 1.0],
                variant: pl.0,
                live: Live::None,
            });
        }
        props.push(Prop {
            model: Model::SignPost,
            pos: [x, ground, z],
            yaw: post_yaw.unwrap_or(0.0),
            scale: [1.0, top as f32, 1.0],
            variant: pack_post_lean_variant(lean),
            live: Live::None,
        });
        seats.entry((gx, gz)).or_default().push(placed.len());
        placed.push(PlacedPost { index: i, listed: [lx, lz], seat: [x, z], moved_m: moved, plates, spans, ground, top, props });
    }
    placed
}

impl PropsWorld {
    fn sign_cells_get(&self, cx: i32, cz: i32) -> Option<&Vec<u32>> {
        self.sign_cells.get(&(cx, cz))
    }
}

/// Regional sign rendering profile derived purely from `StreetContract` (`SignKind` +
/// `SignStyleFamily`) with zero hardcoded city-name branches:
/// - `UsMutcd`: FHWA MUTCD rectangular regulatory, diamond warning, octagonal STOP
/// - `UnVienna`: UN Vienna circular regulatory, equilateral-triangle warning, octagonal STOP
/// - `UkTsrgd`: UK TSRGD circular regulatory, triangular warning/give-way, LHT left-verge placement
/// - `JapanMlit`: Japan MLIT inverted-triangle red STOP (`tomare`), circular regulatory, diamond warning
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RegionalSignProfile {
    pub style: eo_data::street_contract::SignStyleFamily,
    pub face: &'static str,
    pub width_scale: f64,
    pub height_scale: f64,
}

/// Map `(kind, style)` to the matching sign atlas face name across all 4 global style families.
pub fn streetscape_sign_face_for_style(
    kind: eo_data::street_contract::SignKind,
    style: eo_data::street_contract::SignStyleFamily,
) -> &'static str {
    use eo_data::street_contract::{SignKind, SignStyleFamily};
    match (kind, style) {
        (SignKind::Stop, _) => "stop",
        (SignKind::AllWayPlaque, _) => "allWay",
        (SignKind::OneWay { dir }, _) if dir >= 0 => "oneWayRight",
        (SignKind::OneWay { .. }, _) => "oneWayLeft",
        (SignKind::DoNotEnter, _) => "doNotEnter",
        (SignKind::NoTurnOnRed, _) => "noRightTurn",
        (SignKind::SpeedLimit { .. }, _) => "speedLimit",
        (SignKind::PedestrianCrossing, _) => "pedestrian",
        (SignKind::AdaParking, _) => "disabledParking",
        (SignKind::FreewayEntrance, _) => "guide",
        (SignKind::KeepLeft, SignStyleFamily::UkTsrgd | SignStyleFamily::JapanMlit) => "regulatory",
        (
            SignKind::Yield
            | SignKind::KeepRight
            | SignKind::KeepLeft
            | SignKind::TwoWayLeftTurn
            | SignKind::LaneUse { .. },
            _,
        ) => "regulatory",
        (
            SignKind::Merge { .. }
            | SignKind::LaneEnds { .. }
            | SignKind::NoOutlet
            | SignKind::RailCrossbuck
            | SignKind::RoundaboutAhead
            | SignKind::ClearanceMaxHeight { .. }
            | SignKind::CurveAdvisory { .. },
            _,
        ) => "warning",
    }
}

/// Resolve [`RegionalSignProfile`] purely from `SignKind` and `SignStyleFamily`.
pub fn regional_sign_profile(
    kind: eo_data::street_contract::SignKind,
    style: eo_data::street_contract::SignStyleFamily,
) -> RegionalSignProfile {
    use eo_data::street_contract::{SignKind, SignStyleFamily};
    let face = streetscape_sign_face_for_style(kind, style);
    let (width_scale, height_scale) = match (style, kind) {
        // US MUTCD: canonical rectangle/diamond/octagon plate aspect from SignSpec.
        (SignStyleFamily::UsMutcd, _) => (1.0, 1.0),
        // UN Vienna & UK TSRGD: circular speed/regulatory discs (1:1 aspect), triangular warnings.
        (
            SignStyleFamily::UnVienna | SignStyleFamily::UkTsrgd,
            SignKind::SpeedLimit { .. } | SignKind::KeepRight | SignKind::KeepLeft | SignKind::DoNotEnter,
        ) => (1.0, 1.0),
        (SignStyleFamily::UnVienna | SignStyleFamily::UkTsrgd, SignKind::Yield) => (1.0, 0.88),
        // Japan MLIT: distinctive inverted-triangle red STOP (`tomare`, 0.80 m side -> 0.88 height ratio)
        // and compact circular regulatory / blue pedestrian discs.
        (SignStyleFamily::JapanMlit, SignKind::Stop) => (1.0, 0.88),
        (SignStyleFamily::JapanMlit, SignKind::SpeedLimit { .. } | SignKind::KeepLeft) => (0.92, 0.92),
        _ => (1.0, 1.0),
    };
    RegionalSignProfile {
        style,
        face,
        width_scale,
        height_scale,
    }
}

fn lookup_sign_face(w: &PropsWorld, name: &str) -> u16 {
    w.js
        .signs
        .faces
        .iter()
        .position(|f| f == name)
        .or_else(|| w.js.signs.faces.iter().position(|f| f == "regulatory"))
        .unwrap_or(0) as u16
}

/// Plan procedural `eo-streetscape` traffic signs (`SignSpec`) for 128 m tile `key`.
///
/// Preserves SF's surveyed inventory first (`existing_posts`), filling every missing
/// procedural STOP/YIELD/ONE WAY/DNE/MERGE/SPEED/CLEARANCE/NO OUTLET/ADA sign deduped
/// within [`MERGE_M`] and honoring `--no-procedural-signs` (`w.street.o.procedural_signs`).
pub fn plan_streetscape_signs(
    w: &PropsWorld,
    key: (i32, i32),
    existing_posts: &[crate::P2],
) -> Vec<Prop> {
    plan_streetscape_signs_clear(w, None, key, existing_posts)
}

/// Like [`plan_streetscape_signs`], also checking optional `structures` clearance (`--structures`).
pub fn plan_streetscape_signs_clear(
    w: &PropsWorld,
    structures: Option<&eo_structures::StructureWorld>,
    key: (i32, i32),
    existing_posts: &[crate::P2],
) -> Vec<Prop> {
    if !w.street.o.streetscape || !w.street.o.procedural_signs {
        return Vec::new();
    }
    let specs = w.street.streetscape_signs(key);
    plan_streetscape_sign_specs_with(w, structures, &specs, existing_posts)
}

/// Convert a slice of [`eo_data::street_contract::SignSpec`] into regional `Prop` hardware
/// (`UsMutcd`, `UnVienna`, `UkTsrgd`, `JapanMlit` — including LHT left-verge coordinates and
/// facings emitted from `Rulebook::driving_side()`).
pub fn plan_streetscape_sign_specs(
    w: &PropsWorld,
    specs: &[eo_data::street_contract::SignSpec],
    existing_posts: &[crate::P2],
) -> Vec<Prop> {
    plan_streetscape_sign_specs_with(w, None, specs, existing_posts)
}

fn plan_streetscape_sign_specs_with(
    w: &PropsWorld,
    structures: Option<&eo_structures::StructureWorld>,
    all_specs: &[eo_data::street_contract::SignSpec],
    existing_posts: &[crate::P2],
) -> Vec<Prop> {
    use eo_data::street_contract::{SignKind, SignMountKind};

    // Grade-separated (`level_id != 0`) signs stay in the `StreetContract` for `eo-sim`, but
    // their decks are not drawn on the ground street tiles (`eo-structures` owns them, at its
    // own deck heights): a post seated at the contract's solved deck height would hang in the
    // air over the ground street, so only ground-level signs become props — except overhead
    // low-clearance (`ClearanceMaxHeight`) warnings on underpass/tunnel portals (e.g. Geary
    // Blvd under Fillmore St Bridge), which mount over the lower roadway at signed clearance.
    let specs: Vec<_> = all_specs
        .iter()
        .filter(|s| s.level_id == 0 || matches!(s.kind, SignKind::ClearanceMaxHeight { .. }))
        .collect();
    if specs.is_empty() {
        return Vec::new();
    }
    let post_r = w.js.consts["signPostRadiusM"].as_f64().unwrap_or(0.03);
    let ramp_r = (w.std.detectable_warning_depth * 0.5).max(post_r);
    let (cap_w, cap_h) = urban_post_plate_cap();

    // Spatial hash of surveyed posts + placed procedural posts for O(1) dedup (`CLEAN_MERGE_M` when
    // clean sign stacks are active, `MERGE_M` for exact baseline parity).
    let dedup_r = if specs.first().is_some_and(|sp| clean_sign_stacks_at(sp.pos_3d[0], sp.pos_3d[2])) { CLEAN_MERGE_M } else { MERGE_M };
    let mut occupied: HashMap<(i64, i64), Vec<[f64; 2]>> = HashMap::new();
    let mark_occupied = |p: [f64; 2], map: &mut HashMap<(i64, i64), Vec<[f64; 2]>>| {
        let g = ((p[0] / dedup_r).floor() as i64, (p[1] / dedup_r).floor() as i64);
        map.entry(g).or_default().push(p);
    };
    for &p in existing_posts {
        mark_occupied(p, &mut occupied);
    }

    let has_nearby = |p: [f64; 2], map: &HashMap<(i64, i64), Vec<[f64; 2]>>, radius: f64| -> bool {
        let gx = (p[0] / dedup_r).floor() as i64;
        let gz = (p[1] / dedup_r).floor() as i64;
        for dj in -1..=1 {
            for di in -1..=1 {
                if let Some(list) = map.get(&(gx + di, gz + dj)) {
                    if list.iter().any(|q| (q[0] - p[0]).hypot(q[1] - p[1]) <= radius) {
                        return true;
                    }
                }
            }
        }
        false
    };

    // Place primary signs before supplemental `AllWayPlaque` plates so an ALL WAY plaque
    // mounts cleanly onto its co-located procedural STOP pole instead of creating a second post.
    let mut order: Vec<usize> = (0..specs.len()).collect();
    order.sort_by_key(|&i| (matches!(specs[i].kind, SignKind::AllWayPlaque) as u8, specs[i].id));

    let mut out = Vec::new();
    let mut placed_stop_posts: Vec<([f64; 2], f64, f64)> = Vec::new(); // (xz, ground_y, bottom_m)

    for idx in order {
        let spec = specs[idx];
        let x = spec.pos_3d[0];
        let z = spec.pos_3d[2];
        let is_overhead = matches!(
            spec.mount,
            SignMountKind::OverheadGantry | SignMountKind::MastArmMounted
        );
        let profile = regional_sign_profile(spec.kind, spec.style);
        let mut pw = (spec.plate_width_m * profile.width_scale).clamp(0.25, 2.4);
        let mut ph = (spec.plate_height_m * profile.height_scale).clamp(0.18, 1.8);
        if !is_overhead && (pw > cap_w || ph > cap_h) {
            let s = (cap_w / pw.max(1e-6)).min(cap_h / ph.max(1e-6)).min(1.0);
            pw *= s;
            ph *= s;
        }
        let bottom = spec.bottom_height_m.max(w.std.sign_mount_secondary_min);
        let top = bottom + ph;
        let raw_face_name = profile.face;
        // Never paint W17-1 `"SPEED HUMP"` (`"warning"` art) on major arterial intersections,
        // while preserving yellow warning plates on `ClearanceMaxHeight` underpass/portal signs.
        let face_name = if raw_face_name == "warning"
            && !matches!(spec.kind, SignKind::ClearanceMaxHeight { .. })
            && is_major_arterial_at(w, x, z)
        {
            "regulatory"
        } else {
            raw_face_name
        };
        let face = lookup_sign_face(w, face_name);
        let yaw = spec.face_yaw_rad;

        // Supplemental ALL WAY plaque shares its co-located procedural STOP pole (kept strictly plumb).
        if matches!(spec.kind, SignKind::AllWayPlaque) {
            if let Some(&(sp_xz, sp_g, sp_bot)) = placed_stop_posts
                .iter()
                .find(|(p, _, _)| (p[0] - x).hypot(p[1] - z) <= 0.35)
            {
                let plaque_h = (sp_bot - ph * 0.5).max(w.std.sign_mount_secondary_min);
                out.push(Prop {
                    model: Model::SignPlate,
                    pos: [
                        sp_xz[0] + yaw.sin() * post_r,
                        sp_g + plaque_h,
                        sp_xz[1] + yaw.cos() * post_r,
                    ],
                    yaw,
                    scale: [pw as f32, ph as f32, 1.0],
                    variant: face,
                    live: Live::None,
                });
                continue;
            }
        }

        if !is_overhead && has_nearby([x, z], &occupied, dedup_r) {
            continue;
        }

        // Keep ground-mounted posts off roadways, yellow tactile curb ramps, and crosswalk aprons
        // (`embarcadero_mission` Pin ⑥; snap cleanly into the furniture strip behind the curb).
        let on_ramp_or_apron = !is_overhead
            && (w.roadway.ramp_hit(x, z, ramp_r)
                || w.street.streetscape_on_curb_ramp_or_crosswalk_apron_at(x, z, ramp_r));
        let on_road = !is_overhead
            && !matches!(spec.mount, SignMountKind::StallHeadPost | SignMountKind::MedianNosePost)
            && w.roadway.hit(x, z, post_r).is_some();
        let (sx, sz) = if on_road || on_ramp_or_apron {
            match snap(w, x, z, pw * 0.5, post_r, true) {
                Some((nx, nz, moved)) if moved <= 4.0 && !has_nearby([nx, nz], &occupied, dedup_r) => {
                    (nx, nz)
                }
                _ => continue,
            }
        } else {
            (x, z)
        };

        let ground = w.ground(sx, sz);

        if let Some(s) = structures {
            if !(is_overhead && matches!(spec.kind, SignKind::ClearanceMaxHeight { .. })) {
                let ext = crate::clearance::Extent {
                    x: sx,
                    z: sz,
                    r: (pw * 0.5).max(post_r),
                    y0: ground,
                    y1: ground + top,
                };
                if crate::clearance::blocked(s, &ext, None) {
                    continue;
                }
            }
        }

        let is_critical_kind = matches!(
            spec.kind,
            SignKind::Stop
                | SignKind::AllWayPlaque
                | SignKind::Yield
                | SignKind::DoNotEnter
                | SignKind::RailCrossbuck
                | SignKind::PedestrianCrossing
                | SignKind::OneWay { .. }
        );
        let lean = if !is_overhead && !is_critical_kind { post_lean_xz(sx, sz) } else { [0.0, 0.0] };
        let h_mid = bottom + ph * 0.5;
        out.push(Prop {
            model: Model::SignPlate,
            pos: [
                sx + lean[0] * h_mid + yaw.sin() * post_r,
                ground + h_mid,
                sz + lean[1] * h_mid + yaw.cos() * post_r,
            ],
            yaw,
            scale: [pw as f32, ph as f32, 1.0],
            variant: face,
            live: Live::None,
        });
        if !is_overhead {
            out.push(Prop {
                model: Model::SignPost,
                pos: [sx, ground, sz],
                yaw,
                scale: [1.0, top as f32, 1.0],
                variant: pack_post_lean_variant(lean),
                live: Live::None,
            });
            mark_occupied([sx, sz], &mut occupied);
            if matches!(spec.kind, SignKind::Stop) {
                placed_stop_posts.push(([sx, sz], ground, bottom));
            }
        }
    }

    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn critical_sign_faces_stay_strictly_plumb_while_non_critical_lean_within_1_2_deg() {
        for f in ["stop", "allWay", "yield", "doNotEnter", "school", "schoolAhead", "pedestrian", "oneWayRight", "oneWayLeft"] {
            assert!(is_critical_sign_face(f), "{f} should be classified critical");
            assert_eq!(post_lean_xz_for_faces_forced(2248.8, -1914.6, &[f]), [0.0, 0.0]);
            assert_eq!(post_lean_xz_for_faces_forced(2248.8, -1914.6, &["regulatory", f]), [0.0, 0.0]);
        }
        for f in ["regulatory", "guide", "streetCleaning", "bikeGuide", "towAway", "noParking", "permitParking"] {
            assert!(!is_critical_sign_face(f), "{f} should be non-critical");
        }
        let cap_tan = AGED_POST_LEAN_MAX_DEG.to_radians().tan();
        let mut mid_band = 0usize;
        let mut max_tan = 0.0f64;
        for i in 0..500 {
            let x = 2200.0 + (i as f64) * 1.9;
            let z = -2000.0 + ((i * 11 % 97) as f64) * 2.3;
            let l = post_lean_xz_for_faces_forced(x, z, &["guide"]);
            let mag = l[0].hypot(l[1]);
            assert!(mag <= cap_tan + 1e-12 && mag <= MAX_POST_LEAN_TAN + 1e-12);
            let deg = mag.atan().to_degrees();
            if (0.5..=1.2).contains(&deg) {
                mid_band += 1;
            }
            max_tan = max_tan.max(mag);
        }
        assert!(mid_band > 180, "organic 0.5..1.2 deg lean should cover non-critical aged posts ({mid_band}/500)");
        assert!(max_tan > 0.018 && max_tan <= cap_tan + 1e-12);
    }

    #[test]
    fn merging_critical_plate_straightens_leaning_host_post_to_plumb() {
        let seat = [2248.8, -1914.6];
        let ground = 4.2;
        let post_r = 0.03;
        let lean = [0.016, -0.011];
        let packed = pack_post_lean_variant(lean);
        let unpacked = unpack_post_lean_variant(packed);
        let h_mid0 = 2.4;
        let yaw0 = 0.0f64;
        let mut host = PlacedPost {
            index: 1,
            listed: seat,
            seat,
            moved_m: 0.0,
            plates: vec![(5, yaw0, h_mid0)],
            spans: vec![(yaw0, 2.15, 2.65)],
            ground,
            top: 2.65,
            props: vec![
                Prop {
                    model: Model::SignPlate,
                    pos: [
                        seat[0] + unpacked[0] as f64 * h_mid0 + yaw0.sin() * post_r,
                        ground + h_mid0,
                        seat[1] + unpacked[1] as f64 * h_mid0 + yaw0.cos() * post_r,
                    ],
                    yaw: yaw0,
                    scale: [0.30, 0.50, 1.0],
                    variant: 5,
                    live: Live::None,
                },
                Prop {
                    model: Model::SignPost,
                    pos: [seat[0], ground, seat[1]],
                    yaw: yaw0,
                    scale: [1.0, 2.65, 1.0],
                    variant: packed,
                    live: Live::None,
                },
            ],
        };
        // Mounting a critical STOP plate (face 0) straightens the host post and re-centers all plates.
        let faces: Vec<String> = ["stop", "a", "b", "c", "d", "noParking"].iter().map(|s| (*s).to_string()).collect();
        mount_on(&mut host, &[(0, 0.762, 0.762, 255)], &faces, 3.10, Some(yaw0), post_r, 1.83, true, true);
        let post = host.props.last().expect("host sign post");
        assert_eq!(post.model, Model::SignPost);
        assert_eq!(post.variant, 0, "merged critical regulatory post must be strictly plumb");
        for plate in host.props.iter().filter(|p| p.model == Model::SignPlate) {
            let ex = seat[0] + plate.yaw.sin() * post_r;
            let ez = seat[1] + plate.yaw.cos() * post_r;
            assert!((plate.pos[0] - ex).abs() < 1e-6, "plate x should sit flush on plumb post");
            assert!((plate.pos[2] - ez).abs() < 1e-6, "plate z should sit flush on plumb post");
        }
    }

    #[test]
    fn post_lean_is_deterministic_bounded_and_varied() {
        let mut near_plumb = 0usize;
        let mut leaned = 0usize;
        for i in 0..400 {
            let x = 100.0 + (i as f64) * 3.7;
            let z = -2000.0 + ((i * 19) % 97) as f64 * 4.3;
            let a = post_lean_xz_forced(x, z);
            let b = post_lean_xz_forced(x, z);
            assert_eq!(a, b, "post lean must be strictly deterministic per world position");
            let mag = a[0].hypot(a[1]);
            assert!(mag <= MAX_POST_LEAN_TAN + 1e-9, "post lean {mag} exceeds CA MUTCD 1.5 deg cap");
            if mag < 0.3f64.to_radians().tan() {
                near_plumb += 1;
            } else {
                leaned += 1;
            }
            let packed = pack_post_lean_variant(a);
            let unpacked = unpack_post_lean_variant(packed);
            assert!((unpacked[0] as f64 - a[0]).abs() < 4e-4, "packed x round-trip drift");
            assert!((unpacked[1] as f64 - a[1]).abs() < 4e-4, "packed z round-trip drift");
        }
        assert!(near_plumb > 100 && leaned > 120, "expected natural mix of plumb ({near_plumb}) and leaned ({leaned}) posts");
        assert_eq!(pack_post_lean_variant([0.0, 0.0]), 0);
        assert_eq!(unpack_post_lean_variant(0), [0.0, 0.0]);
    }
}
