//! (`--house-plans`, with `--enterable-houses`) A walk-in house laid out from a
//! floor-plan template (eo-kit `house_plans`): its rooms' partitions, their
//! doors standing open and the template's stairs, fitted to the house.
//!
//! The fit is piecewise linear on each axis of the front door's basis (s along
//! the front wall, w out of it), so walls stay straight and rooms stay whole:
//!
//! * across, the template's entry column (the void of its stair porch, or its
//!   front doorway) lands on the house's door recess, and its party walls on the
//!   outline's extent, mirrored if the template's entry is on the other side;
//! * back, the front face lands on the wall face (w = 0), the front edge of the
//!   room behind the porch on the leaf, and the rear wall on the outline's rear.
//!
//! The house's own outline, recess and leaf stay the shell; a partition that
//! falls in the recess or outside the outline is left out. The template's
//! porch flight is the house's porch steps; its other flights are rebuilt to
//! the house's storey heights. A template that cannot be fitted (no entry
//! column, a stretch past 2:1, a flight that does not fit) leaves the open plan.

use crate::enterable::{
    BasisBox, CHEEK_M, CeilingFixture, ColoredBox, FloorMaterial, Interior, PlanDoor, PlanFlight, PlanRoom,
    eo_player_free_point_in_ring, house_interior_detail, storey_floors, subtract_rect,
};
use eo_kit::doors::FrontDoor;
use eo_kit::house_plans::{HousePlan, Room};

/// The plan raster's cell (m): partitions are 0.12 m, so three cells across.
const CELL_M: f64 = 0.04;
/// A doorway's cut runs this far past each face of its wall (m).
const DOOR_CUT_M: f64 = 0.06;
/// How far under the floor above a storey's walls stop (m): below the near pack's 0.2 m slab.
const UNDER_SLAB_M: f64 = 0.21;
/// The leaves' thickness (m), and how far they stop short of the head of the storey.
const LEAF_M: f64 = 0.04;
const DOOR_HEAD_M: f64 = 2.03;
/// The steepest flight a fit may make: risers to 0.196 m (7 3/4 in), treads from 0.22 m
/// (8 5/8 in: the period's steeper service stairs; the body's step needs 0.2 m).
const MAX_RISER_M: f64 = 0.196;
const MIN_TREAD_M: f64 = 0.22;
/// A fit may stretch an axis segment to this ratio at most, and squeeze it to `MIN_SQUEEZE`
/// (a 3 m bedroom keeps its code 2.13 m).
const MAX_STRETCH: f64 = 2.0;
const MIN_SQUEEZE: f64 = 0.72;
/// A fitted flight, landing or hall narrower than this (m) is no fit: the body is 0.70 m across.
const MIN_CLEAR_M: f64 = 0.80;
/// Each house's walls take one of the template's finishes; without a finish, warm white.
const DEFAULT_WALL_RGB: u32 = 0xe9dfc7;

/// A monotone piecewise-linear map from plan metres to basis metres.
struct Knots(Vec<(f64, f64)>);

impl Knots {
    fn new(mut k: Vec<(f64, f64)>) -> Option<Self> {
        k.dedup_by(|b, a| (b.0 - a.0).abs() < 1e-6);
        if k.len() < 2 {
            return None;
        }
        let rising = k[1].1 > k[0].1;
        for w in k.windows(2) {
            let (dx, dv) = (w[1].0 - w[0].0, w[1].1 - w[0].1);
            if dx <= 1e-6 || (dv > 0.0) != rising || dv.abs() < 1e-6 {
                return None;
            }
            let ratio = dv.abs() / dx;
            // a short segment (a party wall's band) may take any stretch
            if dx > 0.5 && !(MIN_SQUEEZE..=MAX_STRETCH).contains(&ratio) {
                return None;
            }
        }
        Some(Self(k))
    }

    fn at(&self, x: f64) -> f64 {
        let k = &self.0;
        let i = k.windows(2).position(|w| x <= w[1].0).unwrap_or(k.len() - 2);
        let (a, b) = (k[i], k[i + 1]);
        a.1 + (b.1 - a.1) * (x - a.0) / (b.0 - a.0)
    }
}

/// The outline's crossings of a line of constant w (`along_w` false) or of constant s, as
/// (lowest, highest) of the other coordinate; None where it misses.
fn crossings(ring: &[[f64; 2]], s_of: &dyn Fn([f64; 2]) -> f64, w_of: &dyn Fn([f64; 2]) -> f64, at: f64, constant_w: bool) -> Option<(f64, f64)> {
    let mut xs = vec![];
    for i in 0..ring.len() {
        let (a, b) = (ring[i], ring[(i + 1) % ring.len()]);
        let (ka, kb, va, vb) = if constant_w { (w_of(a), w_of(b), s_of(a), s_of(b)) } else { (s_of(a), s_of(b), w_of(a), w_of(b)) };
        if (ka > at) != (kb > at) {
            xs.push(va + (vb - va) * (at - ka) / (kb - ka));
        }
    }
    (xs.len() >= 2).then(|| xs.iter().fold((f64::MAX, f64::MIN), |m, v| (m.0.min(*v), m.1.max(*v))))
}

/// The outline's main body as a box (s0, s1, rear w): back from the front, the span across
/// that every depth shares, as long as it keeps 85 % of the front's width (a narrower rear
/// wing is left as open floor), and the shallowest rear across it; so a fitted room lies
/// inside the outline however it jogs.
fn inner_box(ring: &[[f64; 2]], s_of: &dyn Fn([f64; 2]) -> f64, w_of: &dyn Fn([f64; 2]) -> f64) -> Option<(f64, f64, f64)> {
    inner_box_for(ring, s_of, w_of, house_interior_detail())
}

fn inner_box_for(ring: &[[f64; 2]], s_of: &dyn Fn([f64; 2]) -> f64, w_of: &dyn Fn([f64; 2]) -> f64, wide_front: bool) -> Option<(f64, f64, f64)> {
    let (smin, smax) = ring.iter().map(|p| s_of(*p)).fold((f64::MAX, f64::MIN), |a, v| (a.0.min(v), a.1.max(v)));
    let rear_over = |s0: f64, s1: f64| -> Option<f64> {
        let mut rear = f64::MIN;
        let mut s = s0;
        while s <= s1 + 1e-9 {
            rear = rear.max(crossings(ring, s_of, w_of, s, false)?.0);
            s += 0.25;
        }
        Some(rear)
    };
    let quarter = (smax - smin) / 4.0;
    let deepest = rear_over(smin + quarter, smax - quarter)?;
    // On SF row houses with a projecting front bay (0.6-1.5 m ahead of the entry wall),
    // sampling only w = -0.3 locks onto the narrow bay instead of the full main-body width.
    let (mut front_w, mut front) = (-0.3, crossings(ring, s_of, w_of, -0.3, true)?);
    if wide_front {
        for probe in [-0.8, -1.3, -1.8] {
            if probe <= deepest + 2.0 {
                break;
            }
            if let Some(span) = crossings(ring, s_of, w_of, probe, true)
                && (span.1 - span.0) > (front.1 - front.0) + 0.15
            {
                front_w = probe;
                front = span;
            }
        }
    }
    let keep = 0.85 * (front.1 - front.0);
    let (mut lo, mut hi) = front;
    let mut body_rear = deepest;
    let mut w = front_w - 0.25;
    while w >= deepest + 0.3 {
        let (a, b) = crossings(ring, s_of, w_of, w, true)?;
        if b.min(hi) - a.max(lo) < keep {
            body_rear = w + 0.25;
            break;
        }
        lo = lo.max(a);
        hi = hi.min(b);
        w -= 0.25;
    }
    (hi - lo > 3.0).then_some(())?;
    Some((lo, hi, rear_over(lo + 0.3, hi - 0.3)?.max(body_rear)))
}

/// The template's entry column on its entry level: the x span the way in takes from the
/// street, and how far back the room behind it starts (where the house's leaf goes).
fn entry_column(hp: &HousePlan, entry: usize) -> Option<(f64, f64, f64)> {
    let lv = hp.levels.get(entry)?;
    let front = hp.exterior_wall_m + 0.5;
    // a stair porch: void rooms at the front (the recess, the void over its flight)
    if let Some(r) = lv.rooms.iter().filter(|r| r.is_void() && r.rect[1] < front).min_by(|a, b| a.rect[1].total_cmp(&b.rect[1])) {
        let (x0, x1) = (r.rect[0], r.rect[2]);
        let behind = lv
            .rooms
            .iter()
            .filter(|q| !q.is_void() && q.rect[0] < x1 - 0.05 && q.rect[2] > x0 + 0.05)
            .map(|q| q.rect[1])
            .fold(f64::MAX, f64::min);
        return (behind < hp.depth_m).then_some((x0, x1, behind));
    }
    // a front doorway from the street on this level
    let d = lv.doors.iter().find(|d| (d.from == "outside" || d.to == "outside") && d.at[1] < front && d.kind != "vehicle")?;
    Some((d.at[0] - d.width_m / 2.0, d.at[0] + d.width_m / 2.0, hp.exterior_wall_m))
}

fn rect_contains(r: [f64; 4], x: f64, y: f64) -> bool {
    x >= r[0] - 1e-3 && x <= r[2] + 1e-3 && y >= r[1] - 1e-3 && y <= r[3] + 1e-3
}

/// The doorway's cut through its wall, in plan metres (x0, y0, x1, y1).
fn door_cut(d: &eo_kit::house_plans::Door) -> [f64; 4] {
    let (f0, f1) = (d.wall_faces_m[0].min(d.wall_faces_m[1]), d.wall_faces_m[0].max(d.wall_faces_m[1]));
    let (f0, f1) = if f1 - f0 < 1e-3 { (d.at[if d.axis == "x" { 0 } else { 1 }] - 0.08, d.at[if d.axis == "x" { 0 } else { 1 }] + 0.08) } else { (f0, f1) };
    let half = d.width_m / 2.0;
    if d.axis == "x" {
        [f0 - DOOR_CUT_M, d.at[1] - half, f1 + DOOR_CUT_M, d.at[1] + half]
    } else {
        [d.at[0] - half, f0 - DOOR_CUT_M, d.at[0] + half, f1 + DOOR_CUT_M]
    }
}

/// `partitions(hp, level, false)`, worked out once per template and level (it depends on
/// nothing of the house).
fn partitions_cached(hp: &HousePlan, level: usize) -> std::sync::Arc<Vec<[f64; 4]>> {
    use std::collections::HashMap;
    use std::sync::{Arc, Mutex, OnceLock};
    static CACHE: OnceLock<Mutex<HashMap<(String, usize), Arc<Vec<[f64; 4]>>>>> = OnceLock::new();
    let cache = CACHE.get_or_init(Default::default);
    let key = (hp.id.clone(), level);
    if let Some(v) = cache.lock().ok().and_then(|c| c.get(&key).cloned()) {
        return v;
    }
    let v = Arc::new(partitions(hp, level, false));
    if let Ok(mut c) = cache.lock() {
        c.insert(key, v.clone());
    }
    v
}

/// The partitions of one level: the cells inside the outer walls that no room covers (and,
/// with `cut_doors`, no doorway), merged into rectangles (plan metres).
fn partitions(hp: &HousePlan, level: usize, cut_doors: bool) -> Vec<[f64; 4]> {
    let lv = &hp.levels[level];
    let (w, d, ext) = (hp.front_width_m, hp.depth_m, hp.exterior_wall_m);
    let nx = (w / CELL_M).ceil() as usize;
    let ny = (d / CELL_M).ceil() as usize;
    let cuts: Vec<[f64; 4]> = if cut_doors { lv.doors.iter().map(door_cut).collect() } else { vec![] };
    let mut wall = vec![false; nx * ny];
    for j in 0..ny {
        for i in 0..nx {
            let (x, y) = ((i as f64 + 0.5) * CELL_M, (j as f64 + 0.5) * CELL_M);
            if x < ext || x > w - ext || y < ext || y > d - ext {
                continue; // the outer walls: the house's own shell
            }
            if lv.rooms.iter().any(|r| rect_contains(r.rect, x, y)) || cuts.iter().any(|c| rect_contains(*c, x, y)) {
                continue;
            }
            wall[j * nx + i] = true;
        }
    }
    // greedy rectangles: along a row, then down while the whole run is wall
    let mut used = vec![false; nx * ny];
    let mut out = vec![];
    for j in 0..ny {
        for i in 0..nx {
            if !wall[j * nx + i] || used[j * nx + i] {
                continue;
            }
            let mut i1 = i;
            while i1 + 1 < nx && wall[j * nx + i1 + 1] && !used[j * nx + i1 + 1] {
                i1 += 1;
            }
            let mut j1 = j;
            while j1 + 1 < ny && (i..=i1).all(|q| wall[(j1 + 1) * nx + q] && !used[(j1 + 1) * nx + q]) {
                j1 += 1;
            }
            for jj in j..=j1 {
                for q in i..=i1 {
                    used[jj * nx + q] = true;
                }
            }
            let r = [i as f64 * CELL_M, j as f64 * CELL_M, (i1 + 1) as f64 * CELL_M, (j1 + 1) as f64 * CELL_M];
            // a sliver of a cell or two (a rounding at a corner) is no wall
            if (r[2] - r[0]).min(r[3] - r[1]) >= 0.06 || (r[2] - r[0]).max(r[3] - r[1]) >= 0.3 {
                out.push(r);
            }
        }
    }
    out
}

/// The parts of box `a` (s0, s1, w0, w1) outside box `b`.
fn minus(a: [f64; 4], b: [f64; 4]) -> Vec<[f64; 4]> {
    if a[1] <= b[0] || a[0] >= b[1] || a[3] <= b[2] || a[2] >= b[3] {
        return vec![a];
    }
    let mut out = vec![];
    if a[0] < b[0] {
        out.push([a[0], b[0], a[2], a[3]]);
    }
    if a[1] > b[1] {
        out.push([b[1], a[1], a[2], a[3]]);
    }
    let (s0, s1) = (a[0].max(b[0]), a[1].min(b[1]));
    if a[2] < b[2] {
        out.push([s0, s1, a[2], b[2]]);
    }
    if a[3] > b[3] {
        out.push([s0, s1, b[3], a[3]]);
    }
    out
}

fn hex_rgb(h: &str) -> Option<u32> {
    u32::from_str_radix(h.trim_start_matches('#'), 16).ok()
}

fn classify_floor(floor_desc: Option<&str>, kind: &str) -> FloorMaterial {
    let s = floor_desc.unwrap_or("").to_ascii_lowercase();
    if s.contains("concrete") || matches!(kind, "garage" | "utility") {
        FloorMaterial::SealedConcrete
    } else if s.contains("hexagonal") || kind == "bath" {
        FloorMaterial::CeramicTile
    } else if s.contains("linoleum") || kind == "kitchen" {
        FloorMaterial::KitchenTile
    } else if s.contains("quarry") || s.contains("terrazzo") || matches!(kind, "entry" | "landing") {
        FloorMaterial::QuarryTile
    } else if s.contains("fir") {
        FloorMaterial::FirHardwood
    } else {
        FloorMaterial::OakHardwood
    }
}

/// Subtract open intervals `cuts` from `[a0, a1]`, keeping pieces at least `min_len` long.
fn subtract_intervals(a0: f64, a1: f64, cuts: &[(f64, f64)], min_len: f64) -> Vec<(f64, f64)> {
    let mut segs = vec![(a0, a1)];
    for &(c0, c1) in cuts {
        let (lo, hi) = (c0.min(c1), c0.max(c1));
        let mut next = Vec::with_capacity(segs.len() + 1);
        for (s0, s1) in segs {
            if hi <= s0 || lo >= s1 {
                next.push((s0, s1));
            } else {
                if lo > s0 + min_len {
                    next.push((s0, lo));
                }
                if hi < s1 - min_len {
                    next.push((hi, s1));
                }
            }
        }
        segs = next;
    }
    segs.into_iter().filter(|(s0, s1)| s1 - s0 >= min_len).collect()
}

/// `planned`'s interior from a template, or None (the open plan then).
pub fn plan_interior(planned: &eo_kit::pipeline::Planned, door: &FrontDoor, floor: f64, ring: &[[f64; 2]], building: u32) -> Option<Interior> {
    fit(planned, door, floor, ring, building).ok()
}

/// Why a house keeps the open plan (diagnostics and tests), or None when a template fits.
pub fn open_plan_reason(planned: &eo_kit::pipeline::Planned, door: &FrontDoor, floor: f64, ring: &[[f64; 2]], building: u32) -> Option<String> {
    fit(planned, door, floor, ring, building).err()
}

fn fit(planned: &eo_kit::pipeline::Planned, door: &FrontDoor, floor: f64, ring: &[[f64; 2]], building: u32) -> Result<Interior, String> {
    let (ys, _) = storey_floors(&planned.plan, door, floor);
    let ring_s = |p: [f64; 2]| (p[0] - door.basis.origin[0]) * door.basis.u[0] + (p[1] - door.basis.origin[1]) * door.basis.u[1];
    let ring_w = |p: [f64; 2]| (p[0] - door.basis.origin[0]) * door.basis.n[0] + (p[1] - door.basis.origin[1]) * door.basis.n[1];
    let (smin, smax, wrear) = inner_box(ring, &ring_s, &ring_w).ok_or_else(|| "no inner box in the outline".to_string())?;
    let seed = eo_kit::rng::hash_seed(&format!("house-plan {building}"));
    let archetype = planned.classified.archetype;
    let tried = eo_kit::house_plans::candidates(eo_kit::house_plans::all(), archetype, ys.len(), smax - smin, -wrear, seed);
    if tried.is_empty() {
        return Err(format!("no {archetype} template of {} storeys", ys.len()));
    }
    let mut why = vec![];
    for hp in tried {
        match fit_template(hp, planned, door, floor, ring, seed) {
            Ok(inner) => return Ok(inner),
            Err(e) => why.push(e),
        }
    }
    Err(why.join("; "))
}

fn fit_template(hp: &'static HousePlan, planned: &eo_kit::pipeline::Planned, door: &FrontDoor, floor: f64, ring: &[[f64; 2]], seed: u32) -> Result<Interior, String> {
    let plan = &planned.plan;
    let bs = door.basis;
    let s_of = |p: [f64; 2]| (p[0] - bs.origin[0]) * bs.u[0] + (p[1] - bs.origin[1]) * bs.u[1];
    let w_of = |p: [f64; 2]| (p[0] - bs.origin[0]) * bs.n[0] + (p[1] - bs.origin[1]) * bs.n[1];
    let (ys, entry) = storey_floors(plan, door, floor);
    let (smin, smax, wrear) = inner_box(ring, &|p| s_of(p), &|p| w_of(p)).ok_or_else(|| format!("{}: no inner box in the outline", hp.id))?;
    let (xc0, xc1, y_leaf) = entry_column(hp, entry).ok_or_else(|| format!("{}: no entry column on level {entry}", hp.id))?;
    let (pw, pd) = (hp.front_width_m, hp.depth_m);
    // the template mirrored so its entry column is on the door's side of the house
    let (rs0, rs1) = (door.recess_s0, door.recess_s1);
    let mirror = ((xc0 + xc1) / 2.0 > pw / 2.0) != ((rs0 + rs1) / 2.0 > (smin + smax) / 2.0);
    let mx = |x: f64| if mirror { pw - x } else { x };
    let (c0, c1) = if mirror { (pw - xc1, pw - xc0) } else { (xc0, xc1) };
    let w_leaf = (door.w0 + door.w1) / 2.0;
    // a column against a party wall: the template's outer wall band beside it goes where the
    // recess's own cheek stands, wherever the outline's inner box ends
    let smin = if c0 < 0.5 { smin.min(rs0 - c0) } else { smin };
    let smax = if pw - c1 < 0.5 { smax.max(rs1 + (pw - c1)) } else { smax };
    let across = Knots::new(vec![(0.0, smin), (c0, rs0), (c1, rs1), (pw, smax)])
        .ok_or_else(|| format!("{}: across, column {c0:.2}..{c1:.2} of {pw:.1} onto recess {:.2}..{:.2} of {smin:.2}..{smax:.2}", hp.id, rs0, rs1))?;
    let back = if y_leaf > 1.0 && w_leaf < -0.5 {
        Knots::new(vec![(0.0, 0.0), (y_leaf, w_leaf), (pd, wrear)])
    } else {
        Knots::new(vec![(0.0, 0.0), (pd, wrear)])
    }
    .ok_or_else(|| format!("{}: back, entry {y_leaf:.2} of {pd:.1} onto leaf {w_leaf:.2} of {wrear:.2}", hp.id))?;
    // plan rect (x0, y0, x1, y1) -> basis (s0, s1, w0, w1)
    let to_basis = |r: [f64; 4]| -> [f64; 4] {
        let (sa, sb) = (across.at(mx(r[0])), across.at(mx(r[2])));
        let (wa, wb) = (back.at(r[1]), back.at(r[3]));
        [sa.min(sb), sa.max(sb), wa.min(wb), wa.max(wb)]
    };
    let inside = |s: f64, w: f64| {
        let (x, z) = bs.at(s, w);
        eo_player_free_point_in_ring([x, z], ring)
    };
    let recess = [rs0 - CHEEK_M, rs1 + CHEEK_M, w_leaf, 1.0];
    let head = door.y1 + 0.2;
    let roof_underside_y = plan
        .parts
        .iter()
        .filter(|p| p.kind == "roof-slab")
        .map(|p| p.y0)
        .fold(f64::INFINITY, f64::min);
    let tops: Vec<f64> = (0..ys.len())
        .map(|k| {
            let mut top = ys.get(k + 1).copied().unwrap_or_else(|| ys[k] + plan.storeys.get(k).map_or(2.7, |s| s.height));
            if k + 1 == ys.len() && roof_underside_y.is_finite() && roof_underside_y > ys[k] + 2.20 {
                top = top.min(roof_underside_y - 0.02);
            }
            top
        })
        .collect();
    let mut out = Interior { template: Some(hp.id.as_str()), ..Default::default() };
    let detail_on = house_interior_detail();
    // Locate the ground-floor front garage roller-door opening first so we can keep the
    // garage bay aligned with the real exterior door (no interior partition slicing across it!).
    if detail_on {
        for part in &plan.parts {
            if part.kind != "roller-door" || part.y0 > floor + 1.0 {
                continue;
            }
            let (mut s0, mut s1, mut w0, mut w1) = (f64::INFINITY, f64::NEG_INFINITY, f64::INFINITY, f64::NEG_INFINITY);
            for &(ps, pw) in &[(part.s0, part.w0), (part.s1, part.w0), (part.s1, part.w1), (part.s0, part.w1)] {
                let (x, z) = part.basis.at(ps, pw);
                let s = s_of([x, z]);
                let w = w_of([x, z]);
                s0 = s0.min(s);
                s1 = s1.max(s);
                w0 = w0.min(w);
                w1 = w1.max(w);
            }
            if s1.is_finite() && (s1 - s0) > 1.8 {
                out.garage_opening = Some(BasisBox { basis: bs, s0, s1, y0: floor, y1: part.y1, w0, w1 });
                break;
            }
        }
    }
    // If storey 0 has a front garage + adjacent front storage room separated by a partition that
    // falls across or within 0.45 m of the real exterior garage opening, merge storage into one
    // unified open Sunset concrete garage bay (eliminating any wall/oak floor slicing the opening).
    let merged_garage: Option<(String, String, [f64; 4])> = if detail_on
        && let Some(go) = &out.garage_opening
        && let Some(lv0) = hp.levels.first()
    {
        let garage_room = lv0.rooms.iter().find(|r| r.kind == "garage" && !r.is_void());
        garage_room.and_then(|gr| {
            let gr_b = to_basis(gr.rect);
            lv0.rooms.iter().find_map(|st| {
                if st.id == gr.id || st.kind != "storage" || st.is_void() {
                    return None;
                }
                let st_b = to_basis(st.rect);
                // Must sit side-by-side at the front of storey 0 (similar front/rear depth).
                let same_band = (st_b[2] - gr_b[2]).abs() < 0.6 && (st_b[3] - gr_b[3]).abs() < 0.6;
                let seam_s = if st_b[0] >= gr_b[1] - 0.35 && st_b[0] <= gr_b[1] + 0.35 {
                    Some((gr_b[1] + st_b[0]) * 0.5)
                } else if gr_b[0] >= st_b[1] - 0.35 && gr_b[0] <= st_b[1] + 0.35 {
                    Some((st_b[1] + gr_b[0]) * 0.5)
                } else {
                    None
                };
                if same_band && let Some(seam) = seam_s && seam >= go.s0 - 0.45 && seam <= go.s1 + 0.45 {
                    Some((
                        gr.id.clone(),
                        st.id.clone(),
                        [gr_b[0].min(st_b[0]), gr_b[1].max(st_b[1]), gr_b[2].min(st_b[2]), gr_b[3].max(st_b[3])],
                    ))
                } else {
                    None
                }
            })
        })
    } else {
        None
    };
    // (`--house-interior-detail`) Real SF Sunset / Marina row houses open their main living room
    // across the full front bay width beside the entry stair (no dead front coat-closet wall slicing
    // through the center front bay window). When a front `living` room sits beside an adjacent front
    // `storage`/`entry` column (e.g. `coat` + `foyer` on `sunset-classic`), fold that column into
    // one grand full-bay living room while preserving all surrounding walls and doorways cleanly.
    struct MergedLiving {
        living_id: String,
        absorbed: Vec<String>,
        union: [f64; 4],
        seam_s: f64,
        col_s: [f64; 2],
        col_w: [f64; 2],
    }
    let merged_living: Option<MergedLiving> = if detail_on
        && let Some(lve) = hp.levels.get(entry)
    {
        lve.rooms
            .iter()
            .find(|r| r.kind == "living" && !r.is_void() && to_basis(r.rect)[3] > -1.2)
            .and_then(|lv_r| {
                let lv_b = to_basis(lv_r.rect);
                // Look for an adjacent column on either the high-s or low-s side of `living`.
                for high_side in [true, false] {
                    let seam_edge = if high_side { lv_b[1] } else { lv_b[0] };
                    let mut side_rooms: Vec<(&Room, [f64; 4])> = Vec::new();
                    for cand in lve.rooms.iter().filter(|r| !r.is_void() && r.id != lv_r.id && matches!(r.kind.as_str(), "storage" | "entry")) {
                        let cb = to_basis(cand.rect);
                        let touches_seam = if high_side {
                            (cb[0] - seam_edge).abs() <= 0.35
                        } else {
                            (cb[1] - seam_edge).abs() <= 0.35
                        };
                        let in_front_band = cb[3] <= lv_b[3] + 0.25 && cb[2] >= lv_b[2] - 0.55;
                        let reasonable_w = (cb[1] - cb[0]) >= 0.65 && (cb[1] - cb[0]) <= 2.40;
                        if touches_seam && in_front_band && reasonable_w {
                            side_rooms.push((cand, cb));
                        }
                    }
                    if side_rooms.is_empty() {
                        continue;
                    }
                    let has_front_storage = side_rooms.iter().any(|(r, cb)| r.kind == "storage" && cb[3] >= lv_b[3] - 0.35);
                    if !has_front_storage {
                        continue;
                    }
                    let col_s0 = side_rooms.iter().map(|(_, b)| b[0]).fold(f64::INFINITY, f64::min);
                    let col_s1 = side_rooms.iter().map(|(_, b)| b[1]).fold(f64::NEG_INFINITY, f64::max);
                    let col_w0 = side_rooms.iter().map(|(_, b)| b[2]).fold(f64::INFINITY, f64::min);
                    let col_w1 = side_rooms.iter().map(|(_, b)| b[3]).fold(f64::NEG_INFINITY, f64::max);
                    // Side rooms must share the same column width and span from the front wall back to living's rear.
                    let aligned_col = side_rooms.iter().all(|(_, b)| (b[0] - col_s0).abs() < 0.25 && (b[1] - col_s1).abs() < 0.25);
                    let spans_band = col_w1 >= lv_b[3] - 0.35 && col_w0 <= lv_b[2] + 0.55;
                    let absorbed: Vec<String> = side_rooms.iter().map(|(r, _)| r.id.clone()).collect();
                    let linked = lve.doors.iter().any(|d| {
                        (d.from == lv_r.id && absorbed.iter().any(|a| a == &d.to))
                            || (d.to == lv_r.id && absorbed.iter().any(|a| a == &d.from))
                    });
                    if aligned_col && spans_band && linked {
                        let seam_s = if high_side { (lv_b[1] + col_s0) * 0.5 } else { (col_s1 + lv_b[0]) * 0.5 };
                        let union = [lv_b[0].min(col_s0), lv_b[1].max(col_s1), lv_b[2], lv_b[3]];
                        return Some(MergedLiving {
                            living_id: lv_r.id.clone(),
                            absorbed,
                            union,
                            seam_s,
                            col_s: [col_s0, col_s1],
                            col_w: [col_w0, col_w1],
                        });
                    }
                }
                None
            })
    } else {
        None
    };
    let finish = (!hp.finishes.is_empty()).then(|| &hp.finishes[(seed >> 8) as usize % hp.finishes.len()]);
    out.wall_rgb = finish
        .and_then(|f| f.by_kind.get("living").or_else(|| f.by_kind.values().next()))
        .and_then(|k| k.wall_color_srgb.as_deref())
        .and_then(hex_rgb)
        .unwrap_or(DEFAULT_WALL_RGB);
    let boxed = |r: [f64; 4], y0: f64, y1: f64| BasisBox { basis: bs, s0: r[0], s1: r[1], y0, y1, w0: r[2], w1: r[3] };
    // a box less the recess where the recess stands (below its head)
    let less_recess = |r: [f64; 4], y: f64| -> Vec<[f64; 4]> {
        if y >= head || r[1] <= recess[0] || r[0] >= recess[1] || r[3] <= recess[2] || r[2] >= recess[3] {
            return vec![r];
        }
        let mut parts = vec![];
        if r[0] < recess[0] {
            parts.push([r[0], recess[0], r[2], r[3]]);
        }
        if r[1] > recess[1] {
            parts.push([recess[1], r[1], r[2], r[3]]);
        }
        let (a, b) = (r[0].max(recess[0]), r[1].min(recess[1]));
        if r[2] < recess[2] {
            parts.push([a, b, r[2], recess[2]]);
        }
        parts
    };
    let centre_in = |r: [f64; 4]| inside((r[0] + r[1]) / 2.0, (r[2] + r[3]) / 2.0);
    // a doorway in the basis at its real width (the fit may squeeze a wall, never a door below
    // its drafted width): (s0, s1, w0, w1) through its wall, its middle, and whether it is passed along s
    let opening = |d: &eo_kit::house_plans::Door| -> ([f64; 4], [f64; 2], bool) {
        let along_s = d.axis == "x";
        let c = [across.at(mx(d.at[0])), back.at(d.at[1])];
        let (f0, f1) = (d.wall_faces_m[0].min(d.wall_faces_m[1]), d.wall_faces_m[0].max(d.wall_faces_m[1]));
        let mid = if along_s { d.at[0] } else { d.at[1] };
        let (f0, f1) = if f1 - f0 < 1e-3 { (mid - 0.08, mid + 0.08) } else { (f0, f1) };
        let half = d.width_m / 2.0;
        if along_s {
            let (a, b) = (across.at(mx(f0)), across.at(mx(f1)));
            let (l0, l1) = (back.at(d.at[1] - half), back.at(d.at[1] + half));
            // Keep hinged single-leaf interior doors at authentic US residential millwork width
            // (0.76–0.86 m = 30"–34"), never stretched by lot scale; wide archways keep planned span.
            let width = if d.width_m <= 1.15 {
                d.width_m.clamp(0.76, 0.86)
            } else {
                (l1 - l0).abs().max(d.width_m)
            };
            ([a.min(b) - DOOR_CUT_M, a.max(b) + DOOR_CUT_M, c[1] - width / 2.0, c[1] + width / 2.0], c, true)
        } else {
            let (a, b) = (back.at(f0), back.at(f1));
            let (l0, l1) = (across.at(mx(d.at[0] - half)), across.at(mx(d.at[0] + half)));
            let width = if d.width_m <= 1.15 {
                d.width_m.clamp(0.76, 0.86)
            } else {
                (l1 - l0).abs().max(d.width_m)
            };
            ([c[0] - width / 2.0, c[0] + width / 2.0, a.min(b) - DOOR_CUT_M, a.max(b) + DOOR_CUT_M], c, false)
        }
    };
    for (k, &y) in ys.iter().enumerate() {
        // under a floor above, the walls stop beneath its slab (the near pack draws it 0.2 m thick):
        // a wall's top flush with the floor would fight it in depth
        let top = if k + 1 < ys.len() { tops[k] - UNDER_SLAB_M } else { tops[k] };
        let holes: Vec<[f64; 4]> = hp.levels[k].doors.iter().map(|d| opening(d).0).collect();
        let mut wall_holes = holes.clone();
        if k == entry
            && let Some(ml) = &merged_living
        {
            // Cut away the dividing wall between `living` and the merged front `coat`/`foyer`
            // column (even when the rasterized partition continues past `living` into `dining`/`linen`),
            // plus any internal partition inside the absorbed column (e.g. `coat <-> foyer`).
            wall_holes.push([ml.seam_s - 0.16, ml.seam_s + 0.16, ml.union[2] - 0.04, ml.union[3] + 0.08]);
            wall_holes.push([ml.col_s[0] - 0.06, ml.col_s[1] + 0.06, ml.col_w[0] + 0.10, ml.col_w[1] - 0.10]);
        }
        for &r in partitions_cached(hp, k).iter() {
            for b in less_recess(to_basis(r), y) {
                let mut pieces = vec![b];
                for h in &wall_holes {
                    pieces = pieces.into_iter().flat_map(|p| minus(p, *h)).collect();
                }
                for b in pieces {
                    if k == 0
                        && let Some((_, _, union)) = &merged_garage
                        && b[0] > union[0] + 0.08
                        && b[1] < union[1] - 0.08
                        && b[2] > union[2] - 0.20
                        && b[3] < union[3] + 0.20
                    {
                        continue;
                    }
                    if (b[1] - b[0]).min(b[3] - b[2]) > 0.02 && (b[1] - b[0]).max(b[3] - b[2]) > 0.08 && centre_in(b) {
                        out.walls.push(boxed(b, y - 0.02, top));
                    }
                }
            }
        }
        let lv = &hp.levels[k];
        let detail = house_interior_detail();
        let ceil_y = if k + 1 < ys.len() { tops[k] - UNDER_SLAB_M } else { tops[k] - 0.02 };
        let default_ceil_rgb = 0xfaf4e8;
        let default_trim_rgb = 0xf5ecdd;
        for r in lv.rooms.iter().filter(|r| !r.is_void()) {
            if k == 0 && merged_garage.as_ref().is_some_and(|(_, st_id, _)| r.id == *st_id) {
                continue;
            }
            if k == entry && merged_living.as_ref().is_some_and(|ml| ml.absorbed.iter().any(|a| a == &r.id)) {
                continue;
            }
            let rect = if k == 0 && let Some((gr_id, _, union)) = &merged_garage && r.id == *gr_id {
                *union
            } else if k == entry && let Some(ml) = &merged_living && r.id == ml.living_id {
                ml.union
            } else {
                to_basis(r.rect)
            };
            let porch = rect[0] >= recess[0] - 0.05 && rect[1] <= recess[1] + 0.05 && rect[2] >= w_leaf - 0.05 && y < head;
            if !porch && matches!(r.kind.as_str(), "hall" | "stair" | "landing") && (rect[1] - rect[0]).min(rect[3] - rect[2]) < MIN_CLEAR_M.min((r.rect[2] - r.rect[0]).min(r.rect[3] - r.rect[1]) - 0.01) {
                return Err(format!("{}: L{k} {} {} squeezed to {:.2} m", hp.id, r.kind, r.id, (rect[1] - rect[0]).min(rect[3] - rect[2])));
            }
            let kf = finish.and_then(|f| f.by_kind.get(&r.kind));
            let floor_mat = classify_floor(kf.and_then(|f| f.floor.as_deref()), &r.kind);
            let wall_rgb = kf.and_then(|f| f.wall_color_srgb.as_deref()).and_then(hex_rgb).unwrap_or(out.wall_rgb);
            let ceiling_rgb = kf.and_then(|f| f.ceiling_color_srgb.as_deref()).and_then(hex_rgb).unwrap_or(default_ceil_rgb);
            let trim_rgb = kf.and_then(|f| f.base_trim_color_srgb.as_deref()).and_then(hex_rgb).unwrap_or(default_trim_rgb);
            let trim_height_m = kf.and_then(|f| f.base_trim_height_m).unwrap_or(if matches!(r.kind.as_str(), "garage" | "utility" | "stair") { 0.0 } else { 0.095 });
            let room_rec = PlanRoom {
                storey: k,
                id: r.id.clone(),
                kind: r.kind.clone(),
                rect,
                floor_y: y,
                ceiling_y: ceil_y,
                floor_mat,
                wall_rgb,
                ceiling_rgb,
                trim_rgb,
                trim_height_m,
            };
            if detail && !porch && r.kind != "stair" {
                let area = (rect[1] - rect[0]).max(0.0) * (rect[3] - rect[2]).max(0.0);
                // Baseboards along the 4 inner walls, clipped cleanly at every doorway opening.
                if trim_height_m > 0.01 {
                    let thick = 0.018;
                    let pad = 0.03;
                    let cuts_on_s = |s_wall: f64| -> Vec<(f64, f64)> {
                        holes.iter().filter(|h| h[0] <= s_wall + 0.16 && h[1] >= s_wall - 0.16).map(|h| (h[2] - pad, h[3] + pad)).collect()
                    };
                    let cuts_on_w = |w_wall: f64| -> Vec<(f64, f64)> {
                        holes.iter().filter(|h| h[2] <= w_wall + 0.16 && h[3] >= w_wall - 0.16).map(|h| (h[0] - pad, h[1] + pad)).collect()
                    };
                    for (s0, s1, w_lo, w_hi, cuts) in [
                        (rect[0], rect[0] + thick, rect[2], rect[3], cuts_on_s(rect[0])),
                        (rect[1] - thick, rect[1], rect[2], rect[3], cuts_on_s(rect[1])),
                    ] {
                        for (a, b) in subtract_intervals(w_lo, w_hi, &cuts, 0.12) {
                            let bx = [s0, s1, a, b];
                            if less_recess(bx, y).len() == 1 && centre_in(bx) {
                                out.trim_boxes.push(ColoredBox { bx: boxed(bx, y, y + trim_height_m), rgb: trim_rgb });
                            }
                        }
                    }
                    let merged_rear_step = (k == entry)
                        .then_some(merged_living.as_ref())
                        .flatten()
                        .filter(|ml| ml.living_id == r.id && ml.col_w[0] < rect[2] - 0.04);
                    let mut rear_w_runs: Vec<(f64, f64, f64, f64)> = Vec::new();
                    if let Some(ml) = merged_rear_step {
                        if ml.col_s[0] > rect[0] + 0.12 {
                            rear_w_runs.push((rect[2], rect[2] + thick, rect[0], ml.col_s[0]));
                        }
                        if rect[1] > ml.col_s[1] + 0.12 {
                            rear_w_runs.push((rect[2], rect[2] + thick, ml.col_s[1], rect[1]));
                        }
                        rear_w_runs.push((ml.col_w[0], ml.col_w[0] + thick, ml.col_s[0], ml.col_s[1]));
                    } else {
                        rear_w_runs.push((rect[2], rect[2] + thick, rect[0], rect[1]));
                    }
                    rear_w_runs.push((rect[3] - thick, rect[3], rect[0], rect[1]));
                    for (w0, w1, s_lo, s_hi) in rear_w_runs {
                        let cuts = cuts_on_w(w0);
                        for (a, b) in subtract_intervals(s_lo, s_hi, &cuts, 0.12) {
                            let bx = [a, b, w0, w1];
                            if less_recess(bx, y).len() == 1 && centre_in(bx) {
                                out.trim_boxes.push(ColoredBox { bx: boxed(bx, y, y + trim_height_m), rgb: trim_rgb });
                            }
                        }
                    }
                }
                // Period crown moulding along ceiling perimeter in habitable rooms.
                if matches!(r.kind.as_str(), "living" | "dining" | "bedroom" | "hall" | "entry" | "landing") && ceil_y - y > 2.2 {
                    let ch = 0.062;
                    let cp = 0.030;
                    let merged_rear_step = (k == entry)
                        .then_some(merged_living.as_ref())
                        .flatten()
                        .filter(|ml| ml.living_id == r.id && ml.col_w[0] < rect[2] - 0.04);
                    let mut crown_boxes = vec![
                        [rect[0], rect[0] + cp, rect[2], rect[3]],
                        [rect[1] - cp, rect[1], rect[2], rect[3]],
                        [rect[0] + cp, rect[1] - cp, rect[3] - cp, rect[3]],
                    ];
                    if let Some(ml) = merged_rear_step {
                        if ml.col_s[0] > rect[0] + cp + 0.04 {
                            crown_boxes.push([rect[0] + cp, ml.col_s[0], rect[2], rect[2] + cp]);
                        }
                        if rect[1] - cp > ml.col_s[1] + 0.04 {
                            crown_boxes.push([ml.col_s[1], rect[1] - cp, rect[2], rect[2] + cp]);
                        }
                        crown_boxes.push([ml.col_s[0], ml.col_s[1], ml.col_w[0], ml.col_w[0] + cp]);
                    } else {
                        crown_boxes.push([rect[0] + cp, rect[1] - cp, rect[2], rect[2] + cp]);
                    }
                    for bx in crown_boxes {
                        if (bx[1] - bx[0]) > 0.02 && (bx[3] - bx[2]) > 0.02 && less_recess(bx, ceil_y - ch).len() == 1 && centre_in(bx) {
                            out.trim_boxes.push(ColoredBox { bx: boxed(bx, ceil_y - ch, ceil_y), rgb: trim_rgb });
                        }
                    }
                }
                // Ceiling luminaires: architectural 2x2 recessed LED cans in spacious Sunset living rooms
                // (matching real renovated SF Sunset ceilings), single centered luminaire elsewhere.
                let min_light_area = if matches!(r.kind.as_str(), "landing" | "entry") { 0.85 } else { 1.8 };
                if area >= min_light_area && ceil_y - y > 2.1 {
                    let span_s = rect[1] - rect[0];
                    let span_w = rect[3] - rect[2];
                    if r.kind == "living" && span_s >= 4.2 && span_w >= 4.0 {
                        for fs_u in [0.27, 0.73] {
                            for fw_u in [0.28, 0.72] {
                                let (fs, fw) = (rect[0] + span_s * fs_u, rect[2] + span_w * fw_u);
                                if inside(fs, fw) {
                                    let (fx, fz) = bs.at(fs, fw);
                                    out.fixtures.push(CeilingFixture { pos: [fx, ceil_y, fz], radius: 0.11, kind: 0 });
                                }
                            }
                        }
                    } else {
                        let (ms, mw) = ((rect[0] + rect[1]) * 0.5, (rect[2] + rect[3]) * 0.5);
                        if inside(ms, mw) {
                            let (fx, fz) = bs.at(ms, mw);
                            let kind = match r.kind.as_str() {
                                "kitchen" | "bath" | "laundry" => 1,
                                "garage" | "utility" | "storage" => 2,
                                _ => 0,
                            };
                            let radius = if matches!(r.kind.as_str(), "living" | "dining") { 0.22 } else if matches!(r.kind.as_str(), "bedroom" | "kitchen" | "garage") { 0.18 } else { 0.14 };
                            out.fixtures.push(CeilingFixture { pos: [fx, ceil_y, fz], radius, kind });
                        }
                    }
                }
            }
            out.rooms.push(room_rec);
        }
        for d in &lv.doors {
            if k == 0
                && let Some((gr_id, st_id, _)) = &merged_garage
                && ((d.from == *gr_id && d.to == *st_id) || (d.from == *st_id && d.to == *gr_id))
            {
                continue;
            }
            if k == entry
                && let Some(ml) = &merged_living
                && (d.from == ml.living_id || ml.absorbed.iter().any(|a| a == &d.from))
                && (d.to == ml.living_id || ml.absorbed.iter().any(|a| a == &d.to))
            {
                continue;
            }
            let (hole, c, along_s) = opening(d);
            let width = if along_s { hole[3] - hole[2] } else { hole[1] - hole[0] };
            let remap = |id: &str| -> String {
                if k == 0 && let Some((gr_id, st_id, _)) = &merged_garage && id == st_id {
                    gr_id.clone()
                } else if k == entry && let Some(ml) = &merged_living && ml.absorbed.iter().any(|a| a == id) {
                    ml.living_id.clone()
                } else {
                    id.to_string()
                }
            };
            out.doors.push(PlanDoor { storey: k, from: remap(&d.from), to: remap(&d.to), at: c, along_s, width });
            // Interior doorway casings & headers (pure visual trim, never narrows walk width).
            if detail
                && d.from != "outside"
                && d.to != "outside"
                && d.from != "entry_bottom"
                && d.to != "entry_bottom"
                && !d.from.contains("void")
                && !d.to.contains("void")
                && !d.from.contains("recess")
                && !d.to.contains("recess")
            {
                let head_y = (y + DOOR_HEAD_M).min(top - 0.10);
                if head_y > y + 1.8 {
                    let cw = 0.085;
                    let proud = 0.022;
                    let trim_rgb = default_trim_rgb;
                    let (w_lo, w_hi, l_lo, l_hi) = if along_s {
                        (hole[0] + DOOR_CUT_M - proud, hole[1] - DOOR_CUT_M + proud, hole[2], hole[3])
                    } else {
                        (hole[2] + DOOR_CUT_M - proud, hole[3] - DOOR_CUT_M + proud, hole[0], hole[1])
                    };
                    let casing_boxes = if along_s {
                        [
                            [w_lo, w_hi, l_lo - cw, l_lo],
                            [w_lo, w_hi, l_hi, l_hi + cw],
                            [w_lo, w_hi, l_lo - cw, l_hi + cw],
                        ]
                    } else {
                        [
                            [l_lo - cw, l_lo, w_lo, w_hi],
                            [l_hi, l_hi + cw, w_lo, w_hi],
                            [l_lo - cw, l_hi + cw, w_lo, w_hi],
                        ]
                    };
                    for (ci, cb) in casing_boxes.into_iter().enumerate() {
                        let (y0, y1) = if ci < 2 { (y, head_y + cw) } else { (head_y, head_y + cw) };
                        for piece in less_recess(cb, y0) {
                            if centre_in(piece) {
                                out.trim_boxes.push(ColoredBox { bx: boxed(piece, y0, y1), rgb: trim_rgb });
                            }
                        }
                    }
                    // Header wall lintel panel above the doorway up to the ceiling so doorways have real headers!
                    let wall_span = if along_s {
                        [hole[0] + DOOR_CUT_M, hole[1] - DOOR_CUT_M, l_lo, l_hi]
                    } else {
                        [l_lo, l_hi, hole[2] + DOOR_CUT_M, hole[3] - DOOR_CUT_M]
                    };
                    if head_y + 0.02 < top {
                        for piece in less_recess(wall_span, head_y) {
                            if centre_in(piece) {
                                out.trim_boxes.push(ColoredBox { bx: boxed(piece, head_y, top), rgb: out.wall_rgb });
                            }
                        }
                    }
                }
            }
        }
        // the rooms' doors, open flat against the wall beside the doorway, hinged on the side
        // nearer the room's corner so the leaf folds out of the way
        let room = |id: &str| lv.rooms.iter().find(|r| r.id == id);
        // (a template's `entry` door is its front door: the house's own leaf at the back of the porch
        // is that, so the template's stands open without a leaf)
        for d in lv.doors.iter().filter(|d| d.swings() && d.kind != "entry" && d.from != "entry_bottom" && d.to != "entry_bottom") {
            if k == 0
                && let Some((gr_id, st_id, _)) = &merged_garage
                && ((d.from == *gr_id && d.to == *st_id) || (d.from == *st_id && d.to == *gr_id))
            {
                continue;
            }
            if k == entry
                && let Some(ml) = &merged_living
                && (d.from == ml.living_id || ml.absorbed.iter().any(|a| a == &d.from))
                && (d.to == ml.living_id || ml.absorbed.iter().any(|a| a == &d.to))
            {
                continue;
            }
            let (Some(_), Some(_)) = (room(&d.from), room(&d.to)) else { continue };
            let Some(into) = d.swing_into.as_deref().and_then(room).or_else(|| room(&d.to)) else { continue };
            // an open leaf never stands across a hall, a landing or an entry: it swings into the room
            let way = |r: &Room| matches!(r.kind.as_str(), "hall" | "landing" | "entry" | "stair");
            let other = if into.id == d.from { room(&d.to) } else { room(&d.from) };
            let (first, second) = match other {
                Some(o) if way(into) && !way(o) => (o, Some(into)),
                Some(o) => (into, Some(o)),
                None => (into, None),
            };
            let (hole, c, along_s) = opening(d);
            // the other doorways of this floor with the way through each: a leaf must stand clear of them
            let ways: Vec<[f64; 4]> = lv
                .doors
                .iter()
                .filter(|o| !std::ptr::eq(*o, d))
                .map(|o| {
                    let (h, _, a) = opening(o);
                    if a { [h[0] - 0.6, h[1] + 0.6, h[2], h[3]] } else { [h[0], h[1], h[2] - 0.6, h[3] + 0.6] }
                })
                .collect();
            let clear = |b: &[f64; 4]| !ways.iter().any(|w| b[1] > w[0] && b[0] < w[1] && b[3] > w[2] && b[2] < w[3]);
            // the preferred room and hinge first, then the other hinge, then the other room; none clear: no leaf
            let mut tries = vec![];
            for r in std::iter::once(first).chain(second) {
                let rb = to_basis(r.rect);
                let pref = leaf_box(hole, c, along_s, rb, None);
                let lat = if along_s { (pref[2] + pref[3]) / 2.0 } else { (pref[0] + pref[1]) / 2.0 };
                let mid = if along_s { (hole[2] + hole[3]) / 2.0 } else { (hole[0] + hole[1]) / 2.0 };
                tries.push(pref);
                tries.push(leaf_box(hole, c, along_s, rb, Some(lat < mid)));
            }
            let Some(b) = tries.into_iter().find(|b| clear(b)) else { continue };
            let h = (DOOR_HEAD_M - 0.02).min(top - y - 0.1);
            if less_recess(b, y).len() == 1 && centre_in(b) {
                if detail {
                    // (`--house-interior-detail`) Build every interior room door CLOSED in its frame
                    // with exact hinge pivot & clear swing direction so `HouseInteraction` animates
                    // it smoothly open/closed with real blocking collision and brass lever handles!
                    let half_t = LEAF_M * 0.5;
                    let pad = 0.012;
                    let (closed_rect, hinge_sw, latch_sw, open_far_sw, leaf_w) = if along_s {
                        let w0 = hole[2] + pad;
                        let w1 = hole[3] - pad;
                        let lw = (w1 - w0).max(0.45);
                        let bm = (b[2] + b[3]) * 0.5;
                        let hinge_high = (bm - w1).abs() < (bm - w0).abs();
                        let (hw, lw_far) = if hinge_high { (w1, w0) } else { (w0, w1) };
                        let open_far_s = if (b[0] - c[0]).abs() > (b[1] - c[0]).abs() { b[0] } else { b[1] };
                        ([c[0] - half_t, c[0] + half_t, w0, w1], [c[0], hw], [c[0], lw_far], [open_far_s, hw], lw)
                    } else {
                        let s0 = hole[0] + pad;
                        let s1 = hole[1] - pad;
                        let lw = (s1 - s0).max(0.45);
                        let bm = (b[0] + b[1]) * 0.5;
                        let hinge_high = (bm - s1).abs() < (bm - s0).abs();
                        let (hs, ls_far) = if hinge_high { (s1, s0) } else { (s0, s1) };
                        let open_far_w = if (b[2] - c[1]).abs() > (b[3] - c[1]).abs() { b[2] } else { b[3] };
                        ([s0, s1, c[1] - half_t, c[1] + half_t], [hs, c[1]], [ls_far, c[1]], [hs, open_far_w], lw)
                    };
                    let (hx, hz) = bs.at(hinge_sw[0], hinge_sw[1]);
                    let (lx, lz) = bs.at(latch_sw[0], latch_sw[1]);
                    let (ox, oz) = bs.at(open_far_sw[0], open_far_sw[1]);
                    let v_closed = glam::DVec3::new(lx - hx, 0.0, lz - hz).normalize_or(glam::DVec3::X);
                    let v_open = glam::DVec3::new(ox - hx, 0.0, oz - hz).normalize_or(glam::DVec3::Z);
                    let max_rad = 93.0_f64.to_radians();
                    let dot_pos = (glam::DQuat::from_rotation_y(max_rad) * v_closed).dot(v_open);
                    let dot_neg = (glam::DQuat::from_rotation_y(-max_rad) * v_closed).dot(v_open);
                    let swing_rad = if dot_pos >= dot_neg { max_rad } else { -max_rad };
                    let closed_yaw = v_closed.z.atan2(v_closed.x);
                    let leaf_h = (h - 0.01).max(1.60);
                    let mid_y = y + 0.01 + leaf_h * 0.5;
                    let (cx_w, cz_w) = ((hx + lx) * 0.5, (hz + lz) * 0.5);
                    let handle_frac = 0.87;
                    let handle_world = [
                        hx + (lx - hx) * handle_frac,
                        y + 0.93,
                        hz + (lz - hz) * handle_frac,
                    ];
                    let remap = |id: &str| -> String {
                        if k == 0 && let Some((gr_id, st_id, _)) = &merged_garage && id == st_id {
                            gr_id.clone()
                        } else if k == entry && let Some(ml) = &merged_living && ml.absorbed.iter().any(|a| a == id) {
                            ml.living_id.clone()
                        } else {
                            id.to_string()
                        }
                    };
                    out.interactive_doors.push(crate::enterable::InteractiveDoor {
                        id: format!("L{k}_{}", d.id),
                        storey: k,
                        from: remap(&d.from),
                        to: remap(&d.to),
                        closed_box: boxed(closed_rect, y + 0.01, y + h),
                        hinge: [hx, y + 0.01, hz],
                        closed_centre: [cx_w, mid_y, cz_w],
                        half: [leaf_w * 0.5, leaf_h * 0.5, half_t],
                        closed_yaw: -closed_yaw,
                        swing_rad,
                        handle_world,
                        along_s,
                        width: leaf_w,
                        height: leaf_h,
                    });
                } else {
                    out.leaves.push(boxed(b, y + 0.01, y + h));
                }
            }
        }
    }
    // the template's flights but the porch's (the house's own porch steps), to the house's storeys
    let detail = house_interior_detail();
    let mut wells: Vec<Vec<[f64; 4]>> = vec![vec![]; ys.len()];
    for (k, lv) in hp.levels.iter().enumerate() {
        for st in &lv.stairs {
            let lo = st.rises_from_level.unwrap_or(k);
            let hi = st.to_level.unwrap_or(lo + 1);
            if hi >= ys.len() || hi != lo + 1 {
                continue;
            }
            let b = to_basis(st.rect);
            let overlap = (b[1].min(recess[1]) - b[0].max(recess[0])).max(0.0) * (b[3].min(recess[3]) - b[2].max(recess[2])).max(0.0);
            if overlap > 0.3 * (b[1] - b[0]) * (b[3] - b[2]) {
                continue; // the porch's flight
            }
            let rise = ys[hi] - ys[lo];
            if rise < 1.0 {
                continue;
            }
            let n = (st.risers as f64).max((rise / MAX_RISER_M).ceil());
            let riser = rise / n;
            // the way the flight rises in the basis: along s (plan x, mirrored) or w (plan y: back is -w)
            let along_s = st.run.ends_with('x');
            let plus = st.run.starts_with('+');
            let rising_up_s = if along_s { plus != mirror } else { false };
            let rising_up_w = if along_s { false } else { !plus };
            let length = if along_s { b[1] - b[0] } else { b[3] - b[2] };
            // a squeezed flight may run on into its bottom landing, leaving 1 m to stand at its foot
            let landing = st
                .bottom_landing
                .as_deref()
                .and_then(|id| hp.levels[lo].rooms.iter().find(|r: &&Room| r.id == id))
                .map(|r| to_basis(r.rect));
            let spare = landing.map_or(0.0, |l| ((if along_s { l[1] - l[0] } else { l[3] - l[2] }) - 1.0).max(0.0));
            let tread = length / (n - 1.0);
            let tread = if tread < MIN_TREAD_M { (length + spare) / (n - 1.0) } else { tread };
            if tread < MIN_TREAD_M {
                // the house's storeys need a steeper flight than code allows here
                return Err(format!("{}: flight {} {n} risers of {riser:.3} m on a {length:.2} m run (+{spare:.2} m of landing)", hp.id, st.id));
            }
            let tread = tread.min(0.30);
            // the flight ends at the top landing's edge (the far end along its rise)
            let top_edge = if along_s { if rising_up_s { b[1] } else { b[0] } } else if rising_up_w { b[3] } else { b[2] };
            let sign = if along_s { if rising_up_s { 1.0 } else { -1.0 } } else if rising_up_w { 1.0 } else { -1.0 };
            // n - 1 treads up to the edge, and the last riser's top: a tread flush with the floor above, under it
            for i in 1..=(n as usize) {
                let (far, near) = (top_edge - sign * (n - i as f64 - 1.0) * tread, top_edge - sign * (n - i as f64) * tread);
                let (a, c) = (far.min(near), far.max(near));
                let r = if along_s { [a, c, b[2], b[3]] } else { [b[0], b[1], a, c] };
                let step_top = ys[lo] + i as f64 * riser;
                out.steps.push(boxed(r, ys[lo], step_top));
                if detail {
                    // Crafted staircase: crisp warm-white painted riser/carriage + overhanging honey-oak bullnose tread.
                    let tread_t = 0.036;
                    let nosing = 0.022;
                    let nose_near = near - sign * nosing;
                    let (ta, tc) = (far.min(nose_near), far.max(nose_near));
                    let tread_r = if along_s { [ta, tc, b[2], b[3]] } else { [b[0], b[1], ta, tc] };
                    out.stair_risers.push(ColoredBox { bx: boxed(r, ys[lo], step_top - tread_t), rgb: 0xf2ece0 });
                    out.stair_treads.push(ColoredBox { bx: boxed(tread_r, step_top - tread_t, step_top), rgb: 0xd0a77a });
                    // Wall-mounted honey-oak handrail segment along one side wall + bronze bracket every 4th step.
                    let rail_y = step_top + 0.88;
                    let rail_r = if along_s {
                        [a, c, b[2] + 0.04, b[2] + 0.09]
                    } else {
                        [b[0] + 0.04, b[0] + 0.09, a, c]
                    };
                    out.wood_trim.push(ColoredBox { bx: boxed(rail_r, rail_y, rail_y + 0.052), rgb: 0xc29362 });
                    if i % 4 == 2 {
                        let brk_r = if along_s {
                            [a + 0.08, (a + 0.14).min(c), b[2], b[2] + 0.07]
                        } else {
                            [b[0], b[0] + 0.07, a + 0.08, (a + 0.14).min(c)]
                        };
                        out.brass_boxes.push(ColoredBox { bx: boxed(brk_r, rail_y - 0.06, rail_y + 0.01), rgb: 0x3f3a35 });
                    }
                }
            }
            // the way on and off it: 0.75 m before the first riser, 0.55 m past the top edge, mid-width
            let foot_along = top_edge - sign * ((n - 1.0) * tread + 0.75);
            let head_along = top_edge + sign * 0.55;
            let mid = if along_s { (b[2] + b[3]) / 2.0 } else { (b[0] + b[1]) / 2.0 };
            let point = |a: f64| if along_s { [a, mid] } else { [mid, a] };
            // the foot inside the landing, a body's width from its walls
            let foot = landing.map_or(point(foot_along), |l| {
                let p = point(foot_along);
                let inset = |lo: f64, hi: f64, v: f64| if hi - lo > 0.72 { v.clamp(lo + 0.36, hi - 0.36) } else { (lo + hi) / 2.0 };
                [inset(l[0], l[1], p[0]), inset(l[2], l[3], p[1])]
            });
            out.flights.push(PlanFlight {
                lo,
                hi,
                bottom: st.bottom_landing.clone().or_else(|| st.from_room.clone()).unwrap_or_default(),
                top: st.top_landing.clone().unwrap_or_default(),
                foot,
                head: point(head_along),
            });
            // the hole in the floor above: the template's void over the flight, else the flight
            let void = st
                .upper_void
                .as_deref()
                .and_then(|id| hp.levels[hi].rooms.iter().find(|r: &&Room| r.id == id))
                .map_or(st.rect, |r| r.rect);
            wells[hi].push(to_basis(void));
            // the walls the template stands round a flight's void on the floor above are partitions there
        }
    }
    // floors: the outline, less the recess below its head, less the wells
    let s_of2 = |p: [f64; 2]| s_of(p);
    let w_of2 = |p: [f64; 2]| w_of(p);
    for (k, y) in ys.iter().enumerate() {
        let mut polys = vec![ring.to_vec()];
        if *y < head {
            polys = polys.iter().flat_map(|p| subtract_rect(p, &s_of2, &w_of2, recess)).collect();
        }
        for r in &wells[k] {
            polys = polys.iter().flat_map(|p| subtract_rect(p, &s_of2, &w_of2, *r)).collect();
        }
        out.floors.push((*y, polys));
        if detail {
            let ceil_y = if k + 1 < ys.len() { tops[k] - UNDER_SLAB_M } else { tops[k] - 0.02 };
            let mut cpolys = vec![ring.to_vec()];
            if ceil_y < head + 0.05 {
                cpolys = cpolys.iter().flat_map(|p| subtract_rect(p, &s_of2, &w_of2, recess)).collect();
            }
            if let Some(upper_wells) = wells.get(k + 1) {
                for r in upper_wells {
                    cpolys = cpolys.iter().flat_map(|p| subtract_rect(p, &s_of2, &w_of2, *r)).collect();
                }
            }
            out.ceilings.push((ceil_y, 0xfaf4e8, cpolys));
        }
    }
    // Warm recessed porch ceiling luminaire right over the front door landing, plus exterior
    // window aperture boxes (for crystal-clear thin glass, interior casings/sills, and blinds).
    if detail {
        let (px, pz) = bs.at((door.s0 + door.s1) * 0.5, w_leaf + 0.48);
        out.fixtures.push(CeilingFixture { pos: [px, door.y1 + 0.14, pz], radius: 0.14, kind: 3 });
        let win_floor_min = floor + 0.45;
        for part in &plan.parts {
            // Collect individual punched wall window openings (`Shape::Box` glass parts) across both
            // ground-floor garage and upper living storeys for crystal-clear thin glass, interior
            // painted-wood casings/sills, clean interior front-wall liners, and per-window blinds.
            let is_door_glass = part.meta.get("close").and_then(|v| v.as_str()) == Some("door")
                || part.meta.get("part").and_then(|v| v.as_str()) == Some("door-lite")
                || part.kind == "door-leaf"
                || part.kind == "transom-glass";
            let is_win = !is_door_glass
                && matches!(part.shape, eo_kit::elevation::Shape::Box)
                && (part.kind == "glass" || part.slot == "glass" || part.slot == "glassBlock");
            if !is_win || part.y1 <= win_floor_min || (part.y1 - part.y0) < 0.35 {
                continue;
            }
            let (mut s0, mut s1, mut w0, mut w1) = (f64::INFINITY, f64::NEG_INFINITY, f64::INFINITY, f64::NEG_INFINITY);
            for &(ps, pw) in &[(part.s0, part.w0), (part.s1, part.w0), (part.s1, part.w1), (part.s0, part.w1)] {
                let (x, z) = part.basis.at(ps, pw);
                let s = s_of([x, z]);
                let w = w_of([x, z]);
                s0 = s0.min(s);
                s1 = s1.max(s);
                w0 = w0.min(w);
                w1 = w1.max(w);
            }
            if s1.is_finite() && w1.is_finite() && (s1 - s0).max(w1 - w0) > 0.35 {
                out.windows.push(BasisBox { basis: bs, s0, s1, y0: part.y0, y1: part.y1, w0, w1 });
            }
        }
    }
    Ok(out)
}

/// A door's leaf, open flat into the room `into` (basis rect), standing beside the doorway
/// `hole` (middle `c`; passed along s or w), hinged on the jamb nearer the room's side wall so it
/// folds against it (basis metres).
fn leaf_box(hole: [f64; 4], c: [f64; 2], along_s: bool, into: [f64; 4], hinge: Option<bool>) -> [f64; 4] {
    // lateral: across the passage; axial: along it
    let (lat0, lat1, room_lat0, room_lat1) = if along_s { (hole[2], hole[3], into[2], into[3]) } else { (hole[0], hole[1], into[0], into[1]) };
    let (wall_c, room_c) = if along_s { (c[0], (into[0] + into[1]) / 2.0) } else { (c[1], (into[2] + into[3]) / 2.0) };
    let length = (lat1 - lat0) - LEAF_M;
    let high = hinge.unwrap_or((room_lat1 - lat1) < (lat0 - room_lat0));
    let (l0, l1) = if high { (lat1, lat1 + LEAF_M) } else { (lat0 - LEAF_M, lat0) };
    let (a0, a1) = if room_c > wall_c { (wall_c, wall_c + length) } else { (wall_c - length, wall_c) };
    if along_s {
        [a0, a1, l0, l1]
    } else {
        [l0, l1, a0, a1]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn knots_map_monotonically_and_refuse_a_fold_or_a_wild_stretch() {
        let k = Knots::new(vec![(0.0, -4.0), (6.6, 1.0), (7.7, 2.3), (8.0, 2.6)]).unwrap();
        assert!((k.at(0.0) + 4.0).abs() < 1e-9 && (k.at(8.0) - 2.6).abs() < 1e-9);
        assert!((k.at(7.15) - 1.65).abs() < 1e-9);
        assert!(Knots::new(vec![(0.0, 0.0), (5.0, -6.0), (16.0, -5.0)]).is_none(), "folds back");
        assert!(Knots::new(vec![(0.0, 0.0), (5.0, -15.0), (16.0, -17.0)]).is_none(), "3:1 stretch");
    }

    #[test]
    fn a_sunset_template_raster_has_partitions_and_no_wall_in_a_doorway() {
        let plans = eo_kit::house_plans::all();
        let hp = plans.iter().find(|p| p.id == "sunset-classic").expect("sunset-classic");
        for (k, lv) in hp.levels.iter().enumerate() {
            let walls = partitions(hp, k, true);
            assert!(walls.len() >= 6, "L{k}: {} walls", walls.len());
            for d in &lv.doors {
                let c = door_cut(d);
                let mid = [(c[0] + c[2]) / 2.0, (c[1] + c[3]) / 2.0];
                assert!(!walls.iter().any(|w| rect_contains(*w, mid[0], mid[1])), "L{k} door {} blocked", d.id);
            }
            for r in &lv.rooms {
                let mid = [(r.rect[0] + r.rect[2]) / 2.0, (r.rect[1] + r.rect[3]) / 2.0];
                assert!(!walls.iter().any(|w| rect_contains(*w, mid[0], mid[1]) && (w[2] - w[0]).min(w[3] - w[1]) > 0.2), "L{k} room {} walled", r.id);
            }
        }
    }
}
