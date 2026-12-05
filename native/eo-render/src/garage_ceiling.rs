//! (`--garage-ceiling`, on unless `--no-garage-ceiling`) Each garage storey's ceiling as the
//! photographed garage has it (eo-kit `garages::survey`: 833 Mission St, photos 1 and 5), under
//! the soffit's skin the kit lays (`parking_structure::SOFFIT_SKIN_M`: the soffit in its own
//! concrete, painted where surveyed, not the deck's worn floor drawn upside down):
//!
//! - a downstand beam at every column (`garage_stalls::place_pillars`), square to its aisle, across
//!   the stall rows behind it to the column back to back with it (or to the wall, a core or the
//!   ramp strip, whichever it meets first), reaching past each column's aisle face by the
//!   surveyed reach and stopping there: the aisle's own soffit flat between the beams' ends. Its
//!   underside is at the garage's posted clearance where surveyed (833 Mission St: 6'-8", the
//!   lowest a car meets), else the facade's slab edge's depth under the slab; none over a zone kept
//!   for driving on its storey's deck (an apron climbing to the deck over it rides higher);
//! - a run of services along one side of every drive aisle, just past the beams' ends: a 6 in, a
//!   4 in and a 2 in pipe and two 1 in conduits side by side on strut trapezes hung from the soffit
//!   on rods, the 6 in pipe's grooved couplings at every pipe length (photo 1: bundles of pipes
//!   along the aisle), broken where a zone kept for driving lies under it;
//! - each row of luminaires joined end to end by conduit on the soffit, a box at each turn and at
//!   each row's head;
//! - any luminaire under a beam or a run moved the least distance along or across itself that
//!   clears it (the lights are read from the plan afterwards: eo-render `garage_lights`).
//!
//! The services' sizes are trade sizes (ASME B36.10 pipe and EMT outside diameters, 1-5/8 in strut,
//! 3/8 in rod); where they hang, how far apart and in what order are INFERRED from the photographs.

use eo_kit::archetypes::parking_structure::{COLUMN_M, LUMINAIRE_LEN_M, LUMINAIRE_W_M, SLAB_EDGE_M, SLAB_M, SOFFIT_SKIN_M};
use eo_kit::elevation::PartArgs;
use eo_kit::frame::Basis;
use serde_json::json;

use crate::garage_stalls::{inside, ring_dist};

type P = [f64; 2];

/// A beam's width: its column's (photo 5: the beams as wide as the columns under them). A column
/// carrying a beam stops at the beam's underside.
pub const BEAM_W_M: f64 = COLUMN_M;
/// An unsurveyed garage's beams: the depth of its facade's slab edge under the slab, and a reach
/// of half a column past the column's aisle face (INFERRED).
pub const BEAM_DEPTH_M: f64 = SLAB_EDGE_M - SLAB_M;
pub const BEAM_REACH_M: f64 = COLUMN_M / 2.0;
/// A beam shallower than this is not drawn (the clearance leaves the slab nearly flat).
pub const BEAM_MIN_DEPTH_M: f64 = 0.15;
/// A run's services, from the column side: (outside diameter, slot, sides drawn). 6, 4 and 2 in
/// steel pipe (ASME B36.10: 6.625, 4.5 and 2.375 in) and two 1 in EMT conduits (1.163 in); the
/// smaller drawn with fewer sides.
pub const RUN: [(f64, &str, usize); 5] = [(0.1683, "pipe", 8), (0.1143, "pipe", 8), (0.0603, "pipe-grey", 6), (0.0295, "conduit", 4), (0.0295, "conduit", 4)];
/// The gap between two services on a trapeze (INFERRED).
pub const RUN_GAP_M: f64 = 0.05;
/// How far a run keeps past the beams' ends, and off the walls (inside their thickness and the
/// slab edge's over the open bays) (INFERRED).
pub const RUN_CLEAR_M: f64 = 0.3;
pub const RUN_WALL_M: f64 = 0.45;
/// A run shorter than this is not hung.
pub const RUN_MIN_M: f64 = 2.0;
/// A trapeze: 1-5/8 in strut, its top this far under the soffit, one every 12 ft, on two 3/8 in rods
/// (INFERRED: about the spacing such runs are hung at).
pub const STRUT_M: f64 = 0.041;
pub const HANG_M: f64 = 0.30;
pub const HANGER_STEP_M: f64 = 3.66;
pub const ROD_M: f64 = 0.0095;
/// A pipe's length between its grooved couplings (21 ft), and a coupling's rise over the pipe and
/// its length (INFERRED).
pub const PIPE_LENGTH_M: f64 = 6.4;
pub const COUPLING_M: [f64; 2] = [0.016, 0.07];
/// The luminaires' conduit: 1-5/8 in galvanized fixture raceway channel on the soffit, and a 4 in
/// square junction box, 2-1/8 in deep.
pub const FEED_M: f64 = 0.042;
pub const BOX_M: [f64; 2] = [0.108, 0.058];
/// How far a luminaire may move to clear a beam or a run, at most.
pub const NUDGE_MAX_M: f64 = 3.0;
/// The clear gap kept round a luminaire.
const LUMINAIRE_GAP_M: f64 = 0.1;

fn add(a: P, b: P) -> P {
    [a[0] + b[0], a[1] + b[1]]
}
fn sub(a: P, b: P) -> P {
    [a[0] - b[0], a[1] - b[1]]
}
fn mul(a: P, k: f64) -> P {
    [a[0] * k, a[1] * k]
}
fn dot(a: P, b: P) -> f64 {
    a[0] * b[0] + a[1] * b[1]
}
fn perp(a: P) -> P {
    [-a[1], a[0]]
}
fn unit(a: P) -> (P, f64) {
    let l = a[0].hypot(a[1]);
    if l < 1e-12 {
        ([0.0, 0.0], 0.0)
    } else {
        ([a[0] / l, a[1] / l], l)
    }
}

/// An oriented rectangle on plan: middle, unit axis, half length along it, half width across.
#[derive(Clone, Copy, Debug)]
pub struct Rect {
    pub c: P,
    pub u: P,
    pub hl: f64,
    pub hw: f64,
}

impl Rect {
    fn radius(&self, axis: P) -> f64 {
        self.hl * dot(self.u, axis).abs() + self.hw * dot(perp(self.u), axis).abs()
    }
    /// Whether two rectangles overlap (separating axes).
    pub fn meets(&self, o: &Rect) -> bool {
        let d = sub(o.c, self.c);
        [self.u, perp(self.u), o.u, perp(o.u)].iter().all(|&ax| dot(d, ax).abs() <= self.radius(ax) + o.radius(ax))
    }
    fn grown(&self, by: f64) -> Rect {
        Rect { hl: self.hl + by, hw: self.hw + by, ..*self }
    }
    /// The rectangle from `a` to `b`, `w` wide.
    pub fn span(a: P, b: P, w: f64) -> Rect {
        let (u, l) = unit(sub(b, a));
        Rect { c: mul(add(a, b), 0.5), u, hl: l / 2.0, hw: w / 2.0 }
    }
}

/// What a garage's ceiling holds, every storey counted.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Ceiling {
    /// Beams on the middle storey (each storey has the same, less those over its zones).
    pub beams: usize,
    /// Metres of service run on the middle storey.
    pub run_m: f64,
    /// Trapezes on the middle storey.
    pub hangers: usize,
    /// Metres of the luminaires' conduit, every storey.
    pub feed_m: f64,
    /// Luminaires moved off a beam or a run, and any left under one (no room within reach).
    pub moved: usize,
    pub stuck: usize,
}

/// The walls of the cores and the ramp strip with its guards (from the plan's record of them):
/// what a beam or a run stops at.
fn obstacles(planned: &eo_kit::pipeline::Planned) -> Vec<[P; 4]> {
    let a = planned.plan.extra.get("archetype");
    let quad = |edge: Option<u64>, s: &serde_json::Value, w: &serde_json::Value, grow: f64| -> Option<[P; 4]> {
        let e = planned.frame.edges.iter().find(|e| Some(e.index as u64) == edge)?;
        let (s0, s1) = (s.get(0)?.as_f64()?, s.get(1)?.as_f64()?);
        let (w0, w1) = (w.get(0)?.as_f64()? - grow, w.get(1)?.as_f64()? + grow);
        let at = |s: f64, w: f64| -> P {
            let (x, z) = e.basis.at(s, w);
            [x, z]
        };
        Some([at(s0, w0), at(s1, w0), at(s1, w1), at(s0, w1)])
    };
    let mut out = vec![];
    if let Some(cores) = a.and_then(|a| a.get("cores")).and_then(|c| c.as_array()) {
        out.extend(cores.iter().filter_map(|c| quad(c["edge"].as_u64(), &c["s"], &c["w"], 0.0)));
    }
    // (the strip's guards stand 0.2 m outside its w span: parking_structure GUARD_THICKNESS_M)
    if let Some(r) = a.and_then(|a| a.get("ramp")).filter(|r| !r.is_null()) {
        out.extend(quad(r["edge"].as_u64(), &r["s"], &r["w"], 0.2));
    }
    out
}

/// (`--garage-ceiling`) Builds every storey's ceiling of a garage planned as a parking structure
/// (see the module's doc). None for anything else or with the switch off.
pub fn build(planned: &mut eo_kit::pipeline::Planned, rec: &eo_kit::pipeline::LoadedRecord) -> Option<Ceiling> {
    if !eo_kit::garages::ceiling() {
        return None;
    }
    let reg = eo_kit::garages::registry()?;
    let g = reg.garages.get(&rec.key)?;
    if planned.classified.archetype != eo_kit::classify::PARKING_STRUCTURE || rec.polygon.len() < 3 || planned.plan.storeys.is_empty() {
        return None;
    }
    let ring: Vec<P> = rec.polygon.iter().map(|p| [p.x, p.z]).collect();
    let solved = crate::garage_stalls::layouts(&rec.key, &ring, &g.entrances)?;
    let deck = &solved[1];
    let survey = eo_kit::garages::survey(&rec.key);
    let reach = survey.and_then(|s| s.beam_reach).unwrap_or(BEAM_REACH_M);
    let clearance = survey.and_then(|s| s.clearance);
    let walls = obstacles(planned);
    // the zones kept for driving (eo-kit `parking_structure::keep_clear`: the ramp strip and its
    // landings, the aprons, an upper deck's apron down to its street through the storey under it,
    // the cores' lobbies): on a storey whose deck has one, nothing hangs over it (a car on an apron
    // climbing to the deck over it rides over this storey's clearance)
    let zones = eo_kit::archetypes::parking_structure::keep_clear(&planned.plan, &planned.frame);
    let zoned = |k: usize, p: P| zones.iter().any(|z| z.decks.contains(&k) && inside(p, &z.quad[..]));
    let blocked = |p: P| !inside(p, &ring) || walls.iter().any(|q| inside(p, &q[..]));
    let base = planned.plan.base_y;
    // each storey: its index, its deck's top and the slab's underside over it
    let storeys: Vec<(usize, f64, f64)> = planned.plan.storeys.iter().map(|s| (s.index, base + s.y0, base + s.y1 - SLAB_M)).collect();
    let first = storeys[0].0 as u64;
    let h = COLUMN_M / 2.0;
    let depth = deck
        .stalls
        .iter()
        .find(|s| s.kind == eo_street::lots::StallKind::Regular)
        .map(|s| s.corners.iter().map(|c| dot(sub(*c, s.corners[0]), s.inward)).fold(0.0, f64::max))
        .unwrap_or(5.5);

    // the columns (one storey's), and the way from each to the middle of the aisle it fronts
    // (a painted column is two parts, its white base and its level's band: one place)
    let mut pillars: Vec<(P, P)> = vec![];
    for p in planned.plan.parts.iter().filter(|p| p.kind == "column" && p.meta.get("pillar").and_then(|v| v.as_bool()) == Some(true) && p.meta.get("storey").and_then(|v| v.as_u64()) == Some(first)) {
        if !pillars.iter().any(|(q, _)| (q[0] - p.basis.origin[0]).hypot(q[1] - p.basis.origin[1]) < 0.05) {
            pillars.push((p.basis.origin, p.basis.u));
        }
    }
    let toward = |c: P| -> Option<P> {
        deck.aisles.iter().find_map(|a| {
            let (d, l) = unit(sub(a.b, a.a));
            let along = dot(sub(c, a.a), d);
            let lat = dot(sub(c, a.a), perp(d));
            (l > 1e-9 && along > -1.0 && along < l + 1.0 && (lat.abs() - (a.width / 2.0 + h)).abs() < 0.3).then(|| mul(perp(d), -lat.signum()))
        })
    };

    // the beams on plan: from past each column's aisle face back across its stalls
    let max_span = 2.0 * depth + COLUMN_M + 1.0;
    let mut paired = vec![false; pillars.len()];
    let mut beams: Vec<Rect> = vec![];
    for i in 0..pillars.len() {
        if paired[i] {
            continue;
        }
        let (c, t) = pillars[i];
        let Some(to) = toward(c) else { continue };
        let back = mul(to, -1.0);
        let mut start = add(c, mul(to, h + reach));
        if blocked(start) {
            start = add(c, mul(to, h));
        }
        // the column back to back with it: on its station, behind it, fronting the aisle beyond
        let partner = (0..pillars.len())
            .filter(|&j| j != i)
            .filter_map(|j| {
                let d = sub(pillars[j].0, c);
                let b = dot(d, back);
                (dot(d, t).abs() < 0.3 && b > COLUMN_M && b <= max_span && toward(pillars[j].0).is_some_and(|w| dot(w, back) > 0.9)).then_some((j, b))
            })
            .min_by(|a, b| a.1.total_cmp(&b.1));
        // walking back from the column, the first wall, core or ramp strip ends the beam (found to
        // a centimetre), unless the partner comes first
        let limit = partner.map(|(_, b)| b + h + reach).unwrap_or(max_span);
        let mut end: Option<f64> = None;
        let mut s = h;
        while s <= limit {
            if blocked(add(c, mul(back, s))) {
                let (mut lo, mut hi) = (s - 0.25, s);
                for _ in 0..5 {
                    let m = (lo + hi) / 2.0;
                    if blocked(add(c, mul(back, m))) {
                        hi = m;
                    } else {
                        lo = m;
                    }
                }
                end = Some(lo);
                break;
            }
            s += 0.25;
        }
        let far = match (end, partner) {
            (Some(e), _) if e > h => add(c, mul(back, e)),
            (Some(_), _) => continue,
            (None, Some((j, b))) => {
                paired[j] = true;
                add(c, mul(back, b + h + reach))
            }
            // nothing holds it up within a span: none
            (None, None) => continue,
        };
        beams.push(Rect::span(start, far, BEAM_W_M));
    }

    // the runs on plan: along one side of each aisle, the column side's service first
    let run_w: f64 = RUN.iter().map(|r| r.0).sum::<f64>() + RUN_GAP_M * (RUN.len() - 1) as f64;
    let mut runs: Vec<(P, P, P)> = vec![]; // (start, end, across: from the column side into the aisle)
    for a in &deck.aisles {
        let (d, l) = unit(sub(a.b, a.a));
        let n = perp(d);
        let off = a.width / 2.0 - reach - RUN_CLEAR_M - run_w / 2.0;
        if l < RUN_MIN_M || off < run_w / 2.0 {
            continue;
        }
        let mid = |s: f64| add(add(a.a, mul(d, s)), mul(n, off));
        let clear = |s: f64| {
            let r = Rect { c: mid(s), u: d, hl: 0.05, hw: run_w / 2.0 };
            [-run_w / 2.0, 0.0, run_w / 2.0].iter().all(|&w| {
                let p = add(mid(s), mul(n, w));
                !blocked(p) && ring_dist(p, &ring) > RUN_WALL_M
            }) && !beams.iter().any(|b| b.grown(0.05).meets(&r))
        };
        let steps = (l / 0.25).floor() as usize;
        let mut open: Option<f64> = None;
        for k in 0..=steps + 1 {
            let s = (k as f64 * 0.25).min(l);
            let ok = k <= steps && clear(s);
            match (open, ok) {
                (None, true) => open = Some(s),
                (Some(s0), false) => {
                    let s1 = ((k as f64 - 1.0) * 0.25).min(l);
                    if s1 - s0 >= RUN_MIN_M {
                        runs.push((mid(s0), mid(s1), mul(n, -1.0)));
                    }
                    open = None;
                }
                _ => {}
            }
        }
    }

    // the luminaires moved clear of the beams and the runs, on every storey
    let mut fixed: Vec<Rect> = beams.iter().map(|b| b.grown(LUMINAIRE_GAP_M)).collect();
    fixed.extend(runs.iter().map(|(a, b, _)| Rect::span(*a, *b, run_w).grown(LUMINAIRE_GAP_M)));
    let (mut moved, mut stuck) = (0, 0);
    let bodies: Vec<usize> = planned.plan.parts.iter().enumerate().filter(|(_, p)| p.kind == "luminaire").map(|(i, _)| i).collect();
    for i in bodies {
        let (o, u) = (planned.plan.parts[i].basis.origin, planned.plan.parts[i].basis.u);
        let lamp = |c: P| Rect { c, u, hl: LUMINAIRE_LEN_M / 2.0, hw: LUMINAIRE_W_M / 2.0 };
        let free = |c: P| !fixed.iter().any(|f| f.meets(&lamp(c)));
        if free(o) {
            continue;
        }
        // (moved within the garage, its ends as far in as the kit keeps them, and on the same side
        // of every core and the ramp strip as it was: one hung from a ramp stays under it)
        let end = |c: P, k: f64| add(c, mul(u, k * LUMINAIRE_LEN_M / 2.0));
        let fits = |c: P| {
            free(c) && [-1.0, 1.0].iter().all(|&k| {
                let (p, was) = (end(c, k), end(o, k));
                inside(p, &ring) && ring_dist(p, &ring) > LUMINAIRE_LEN_M / 2.0 && walls.iter().all(|q| inside(p, &q[..]) == inside(was, &q[..]))
            })
        };
        let to = (1..=(NUDGE_MAX_M / 0.1) as usize)
            .flat_map(|k| {
                let d = k as f64 * 0.1;
                [mul(u, d), mul(u, -d), mul(perp(u), d), mul(perp(u), -d)]
            })
            .map(|v| add(o, v))
            .find(|&c| fits(c));
        let Some(to) = to else {
            if std::env::var_os("EO_CEILING_DEBUG").is_some() {
                eprintln!("garage ceiling: a luminaire at {o:?} (axis {u:?}) has no clear place within {NUDGE_MAX_M} m");
            }
            stuck += 1;
            continue;
        };
        moved += 1;
        let storey = planned.plan.parts[i].meta.get("storey").cloned();
        for p in planned.plan.parts.iter_mut().filter(|p| (p.kind == "luminaire" || p.kind == "luminaire-lens") && p.basis.origin == o && p.meta.get("storey").cloned() == storey) {
            p.basis.origin = to;
        }
    }

    // every storey: the beams, the runs, the luminaires' conduit
    let tag = |part: &str, k: usize| json!({ "archetype": "parking-structure", "part": part, "storey": k });
    let mut hangers = 0;
    let mut run_here_m = 0.0;
    let mut feed_m = 0.0;
    let mut beams_drawn = 0;
    for &(k, floor, under) in &storeys {
        let soffit = under - SOFFIT_SKIN_M;
        // the beams: down to the posted clearance where surveyed
        let bottom = clearance.map(|c| floor + c).unwrap_or(under - BEAM_DEPTH_M);
        if under - bottom >= BEAM_MIN_DEPTH_M {
            for b in &beams {
                let over_zone = (0..=40).any(|q| {
                    let along = -b.hl + 2.0 * b.hl * q as f64 / 40.0;
                    [-b.hw, b.hw].iter().any(|&w| zoned(k, add(add(b.c, mul(b.u, along)), mul(perp(b.u), w))))
                });
                if over_zone {
                    continue;
                }
                let basis = Basis { origin: b.c, u: b.u, n: perp(b.u) };
                planned.plan.add_box(&basis, PartArgs::new("ceiling-beam", "beam", -b.hl, b.hl, bottom, under, -b.hw, b.hw).meta(tag("beam", k)));
                // (BP-01C) Chamfered beam-to-soffit upper haunch flares along the beam sides so drop-beams
                // transition architecturally into the slab instead of reading as raw 90-deg blocks (INFERRED).
                let haunch_h = ((under - bottom) * 0.24).clamp(0.06, 0.14);
                planned.plan.add_box(
                    &basis,
                    PartArgs::new("beam-haunch", "beam", -b.hl + 0.06, b.hl - 0.06, under - haunch_h, under, -b.hw - 0.045, b.hw + 0.045)
                        .meta(tag("beam-haunch", k))
                        .shadow(false),
                );
                // the columns under it stop at its underside (their paint not up its sides)
                for q in planned.plan.parts.iter_mut().filter(|q| q.kind == "column" && q.meta.get("storey").and_then(|v| v.as_u64()) == Some(k as u64)) {
                    let c = q.basis.origin;
                    let d = sub(c, b.c);
                    if dot(d, b.u).abs() <= b.hl && dot(d, perp(b.u)).abs() <= b.hw && q.y1 > bottom && q.y0 < bottom {
                        q.y1 = bottom;
                    }
                }
            }
            if k == storeys[storeys.len() / 2].0 {
                beams_drawn = planned.plan.parts.iter().filter(|q| q.kind == "ceiling-beam" && q.meta.get("storey").and_then(|v| v.as_u64()) == Some(k as u64)).count();
            }
        }
        // (BP-01C) Vertical 4 in cast-iron storm drain downspouts (every 3rd column) and crimson red
        // 4 in fire standpipes with valve manifold (every 6th column) mounted cleanly on column flanks (INFERRED).
        let has_drain = planned.plan.materials.contains_key("drain-pipe");
        let has_fire = planned.plan.materials.contains_key("fire-pipe");
        if has_drain || has_fire {
            let pipe_top = bottom.min(soffit);
            for (pi, &(c, t)) in pillars.iter().enumerate() {
                if zoned(k, c) || pipe_top - floor < 1.8 {
                    continue;
                }
                if has_drain && pi % 3 == 0 {
                    let at = add(c, mul(t, h + 0.065));
                    let pts: Vec<eo_kit::frame::P2> = (0..8)
                        .map(|q| {
                            let a = std::f64::consts::TAU * q as f64 / 8.0;
                            eo_kit::frame::P2 { x: at[0] + 0.056 * a.cos(), z: at[1] + 0.056 * a.sin() }
                        })
                        .collect();
                    planned.plan.add_prism(PartArgs { kind: "column-drain".into(), slot: "drain-pipe".into(), points: pts, y0: floor, y1: pipe_top, ..Default::default() }.meta(tag("column-drain", k)).shadow(false));
                    let cb = Basis { origin: at, u: t, n: perp(t) };
                    for cy in [floor + 0.95, floor + 1.85] {
                        if cy + 0.04 < pipe_top {
                            planned.plan.add_box(&cb, PartArgs::new("column-drain", "hanger", -0.070, 0.070, cy, cy + 0.032, -0.072, 0.072).meta(tag("column-drain", k)).shadow(false));
                        }
                    }
                }
                if has_fire && pi % 6 == 2 {
                    let at = add(c, mul(t, -(h + 0.065)));
                    let pts: Vec<eo_kit::frame::P2> = (0..8)
                        .map(|q| {
                            let a = std::f64::consts::TAU * q as f64 / 8.0;
                            eo_kit::frame::P2 { x: at[0] + 0.054 * a.cos(), z: at[1] + 0.054 * a.sin() }
                        })
                        .collect();
                    planned.plan.add_prism(PartArgs { kind: "fire-standpipe".into(), slot: "fire-pipe".into(), points: pts, y0: floor, y1: pipe_top, ..Default::default() }.meta(tag("fire-standpipe", k)).shadow(false));
                    let cb = Basis { origin: at, u: t, n: perp(t) };
                    // Brass/steel valve manifold & handwheel housing at ADA 1.15 m height
                    planned.plan.add_box(&cb, PartArgs::new("fire-standpipe", "fire-pipe", -0.085, 0.085, floor + 1.06, floor + 1.24, -0.095, 0.095).meta(tag("fire-standpipe", k)).shadow(false));
                    planned.plan.add_box(&cb, PartArgs::new("fire-standpipe", "hanger", -0.072, 0.072, floor + 1.80, floor + 1.84, -0.072, 0.072).meta(tag("fire-standpipe", k)).shadow(false));
                }
            }
        }
        // the runs: the trapezes, then each service on them
        let strut_top = soffit - HANG_M;
        let mut here: Vec<(P, P, P)> = vec![];
        for (a, b, across) in &runs {
            let (d, l) = unit(sub(*b, *a));
            let clear = |s: f64| [-run_w / 2.0, 0.0, run_w / 2.0].iter().all(|&w| !zoned(k, add(add(*a, mul(d, s)), mul(*across, w))));
            let steps = (l / 0.25).floor() as usize;
            let mut open: Option<f64> = None;
            for q in 0..=steps + 1 {
                let s = (q as f64 * 0.25).min(l);
                let ok = q <= steps && clear(s);
                match (open, ok) {
                    (None, true) => open = Some(s),
                    (Some(s0), false) => {
                        let s1 = ((q as f64 - 1.0) * 0.25).min(l);
                        if s1 - s0 >= RUN_MIN_M {
                            here.push((add(*a, mul(d, s0)), add(*a, mul(d, s1)), *across));
                        }
                        open = None;
                    }
                    _ => {}
                }
            }
        }
        if k == storeys[storeys.len() / 2].0 {
            run_here_m = here.iter().map(|(a, b, _)| unit(sub(*b, *a)).1).sum();
        }
        for (a, b, across) in &here {
            let (d, l) = unit(sub(*b, *a));
            // the services' middles across the run, from the column side
            let mut offs = vec![];
            let mut x = -run_w / 2.0;
            for (dia, _, _) in RUN {
                offs.push(x + dia / 2.0);
                x += dia + RUN_GAP_M;
            }
            let n_hang = ((l - 1.0) / HANGER_STEP_M).ceil().max(1.0) as usize;
            for j in 0..=n_hang {
                let s = 0.5 + (l - 1.0) * j as f64 / n_hang as f64;
                let at = add(*a, mul(d, s));
                // the trapeze: the strut across the run, a rod up from each end to the soffit
                let basis = Basis { origin: at, u: *across, n: perp(*across) };
                let half = run_w / 2.0 + 0.06;
                planned.plan.add_box(&basis, PartArgs::new("pipe-hanger", "hanger", -half, half, strut_top - STRUT_M, strut_top, -STRUT_M / 2.0, STRUT_M / 2.0).meta(tag("hanger", k)).shadow(false));
                for e in [-1.0, 1.0] {
                    let r = e * (run_w / 2.0 + 0.03);
                    planned.plan.add_box(&basis, PartArgs::new("pipe-hanger", "hanger", r - ROD_M / 2.0, r + ROD_M / 2.0, strut_top, soffit, -ROD_M / 2.0, ROD_M / 2.0).meta(tag("hanger", k)).shadow(false));
                }
                if k == storeys[storeys.len() / 2].0 {
                    hangers += 1;
                }
            }
            // a pipe along the run: an octagon in the plane square to it, swept its length
            // (sat on the strut: its middle a radius over the strut's top; a polygon of `sides`)
            let pipe = |plan: &mut eo_kit::elevation::Plan, kind: &str, slot: &str, at: P, r: f64, sides: usize, w0: f64, w1: f64, cast: bool| {
                let yc = strut_top + r;
                let ring: Vec<[f64; 2]> = (0..sides).map(|q| {
                    let t = (q as f64 + 0.5) * std::f64::consts::TAU / sides as f64;
                    [r * t.cos(), yc + r * t.sin()]
                }).collect();
                let basis = Basis { origin: at, u: [d[1], -d[0]], n: d };
                let mut p = PartArgs::profile(kind, slot, -r, r, ring);
                p.w0 = w0;
                p.w1 = w1;
                plan.add_plate(&basis, p.meta(tag(kind, k)).shadow(cast));
            };
            for (q, (dia, slot, sides)) in RUN.iter().enumerate() {
                let at = add(*a, mul(*across, offs[q]));
                pipe(&mut planned.plan, "ceiling-pipe", slot, at, dia / 2.0, *sides, 0.0, l, *dia > 0.05);
                // (the 6 in pipe's couplings, one at every pipe length)
                if q == 0 {
                    let mut s = PIPE_LENGTH_M;
                    while s < l - 0.2 {
                        let r = dia / 2.0 + COUPLING_M[0];
                        // (sat on the strut as the pipe: its middle where the pipe's is)
                        let ring: Vec<[f64; 2]> = (0..6).map(|qq| {
                            let t = (qq as f64 + 0.5) * std::f64::consts::TAU / 6.0;
                            [r * t.cos(), strut_top + dia / 2.0 + r * t.sin()]
                        }).collect();
                        let basis = Basis { origin: at, u: [d[1], -d[0]], n: d };
                        let mut p = PartArgs::profile("pipe-coupling", slot, -r, r, ring);
                        p.w0 = s - COUPLING_M[1] / 2.0;
                        p.w1 = s + COUPLING_M[1] / 2.0;
                        planned.plan.add_plate(&basis, p.meta(tag("pipe-coupling", k)).shadow(false));
                        s += PIPE_LENGTH_M;
                    }
                }
            }
        }
        // the luminaires' conduit: each row's fixtures end to end on the soffit (the ones on this
        // storey's flat soffit: none over the ramp strip, hung from the ramps)
        let lamps: Vec<(P, P)> = planned
            .plan
            .parts
            .iter()
            .filter(|p| p.kind == "luminaire" && p.meta.get("storey").and_then(|v| v.as_u64()) == Some(k as u64) && (p.y1 - under).abs() < 0.01)
            .map(|p| (p.basis.origin, p.basis.u))
            .collect();
        let pitch = reg.column_spacing * 1.6;
        let y = (soffit - FEED_M, soffit);
        let mut has_prev = vec![false; lamps.len()];
        let mut feeds: Vec<(P, P)> = vec![];
        let mut boxes: Vec<(P, P)> = vec![];
        for (i, &(c, u)) in lamps.iter().enumerate() {
            let next = lamps
                .iter()
                .enumerate()
                .filter(|&(j, _)| j != i)
                .filter_map(|(j, &(cj, _))| {
                    let d = sub(cj, c);
                    let along = dot(d, u);
                    (along > LUMINAIRE_LEN_M && along <= pitch && dot(d, perp(u)).abs() < 1.0).then_some((j, along))
                })
                .min_by(|a, b| a.1.total_cmp(&b.1));
            let Some((j, _)) = next else { continue };
            has_prev[j] = true;
            let e = add(c, mul(u, LUMINAIRE_LEN_M / 2.0));
            let s = sub(lamps[j].0, mul(u, LUMINAIRE_LEN_M / 2.0));
            let turn = add(e, mul(u, dot(sub(s, e), u)));
            feeds.push((e, turn));
            if dot(sub(s, turn), perp(u)).abs() > 0.03 {
                feeds.push((turn, s));
                boxes.push((turn, u));
            }
        }
        for (i, &(c, u)) in lamps.iter().enumerate() {
            if !has_prev[i] {
                boxes.push((sub(c, mul(u, LUMINAIRE_LEN_M / 2.0 + BOX_M[0] / 2.0)), u));
            }
        }
        for (a, b) in feeds {
            let (d, l) = unit(sub(b, a));
            if l < 1e-3 {
                continue;
            }
            let basis = Basis { origin: a, u: d, n: perp(d) };
            planned.plan.add_box(&basis, PartArgs::new("ceiling-conduit", "conduit", 0.0, l, y.0, y.1, -FEED_M / 2.0, FEED_M / 2.0).meta(tag("conduit", k)).shadow(false));
            feed_m += l;
        }
        for (c, u) in boxes {
            let basis = Basis { origin: c, u, n: perp(u) };
            let r = BOX_M[0] / 2.0;
            planned.plan.add_box(&basis, PartArgs::new("junction-box", "conduit", -r, r, soffit - BOX_M[1], soffit, -r, r).meta(tag("junction-box", k)).shadow(false));
        }
    }
    let out = Ceiling { beams: beams_drawn, run_m: run_here_m, hangers, feed_m, moved, stuck };
    if let Some(a) = planned.plan.extra.get_mut("archetype").and_then(|a| a.as_object_mut()) {
        a.insert("ceiling".into(), json!({ "beams": out.beams, "runM": out.run_m, "hangers": out.hangers, "feedM": out.feed_m, "moved": out.moved, "stuck": out.stuck }));
    }
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use eo_kit::archetypes::parking_structure::luminaires;

    /// The part's plan footprint: its basis rectangle (a box's or a plate's s and w spans).
    fn footprint(q: &eo_kit::elevation::Part) -> Rect {
        let b = q.basis;
        let (sm, wm) = ((q.s0 + q.s1) / 2.0, (q.w0 + q.w1) / 2.0);
        Rect { c: add(add(b.origin, mul(b.u, sm)), mul(b.n, wm)), u: b.u, hl: (q.s1 - q.s0) / 2.0, hw: (q.w1 - q.w0) / 2.0 }
    }

    /// (`--garage-ceiling`) At 833 Mission St each storey's ceiling is built as photographed: the
    /// soffit's skin in painted concrete under every slab and the roof; a beam at the columns,
    /// its underside at the posted 6'-8" over its deck, square to its aisle and reaching no further
    /// into it than the surveyed reach past the column (the aisle's middle flat); a run of services
    /// along the aisles, every piece of it over the clearance and inside an aisle; the luminaires
    /// all still there, none under a beam or a run, joined by conduit; the services in material
    /// names of their own (the collision leaves them out) and gone from the far rungs. Off: none of
    /// it, the deck's concrete under each slab, the luminaires where the kit put them.
    #[test]
    fn the_ceiling_hangs_its_beams_and_services_over_the_clearance() {
        use eo_kit::archetypes::parking_structure::SLAB_M;
        let _switches = crate::garage_lights::SWITCHES.lock().unwrap_or_else(|e| e.into_inner());
        eo_kit::garages::pin(true);
        eo_kit::garages::pin_lights(true);
        eo_kit::garages::pin_deck_finish(true);
        eo_kit::garages::pin_pillars(true);
        eo_kit::garages::pin_cores(true);
        let root = eo_kit::repo_root().expect("repo root");
        let (_, kc) = eo_kit::city::KitCity::load(&root).expect("city");
        let i = kc.records.iter().position(|r| r.key == "156123224").unwrap();
        let rec = &kc.records[i];
        let ours = ["soffit", "ceiling-beam", "ceiling-pipe", "pipe-coupling", "pipe-hanger", "ceiling-conduit", "junction-box"];
        // off
        eo_kit::garages::pin_ceiling(false);
        let mut bare = eo_kit::pipeline::plan_building(rec, &kc.world, i as u32, 10.0).expect("plans");
        crate::garage_stalls::place_pillars(&mut bare, rec);
        assert!(build(&mut bare, rec).is_none());
        assert!(!bare.plan.parts.iter().any(|q| ours.contains(&q.kind.as_str())), "nothing of the ceiling off");
        assert_eq!(bare.plan.material("soffit"), None);
        let lamps_bare = luminaires(&bare.plan).len();
        let tris_bare = eo_kit::pipeline::build_rung_with(&bare, 0, 0).triangles();
        // on
        eo_kit::garages::pin_ceiling(true);
        assert!(eo_kit::garages::cache_tag().contains("-ceiling-v"), "the kit tiles keyed on it");
        let mut p = eo_kit::pipeline::plan_building(rec, &kc.world, i as u32, 10.0).expect("plans");
        assert_eq!((p.plan.material("soffit"), p.plan.material("beam")), (Some("painted-concrete"), Some("painted-concrete")), "the photographed white paint");
        crate::garage_stalls::place_pillars(&mut p, rec);
        let c = build(&mut p, rec).expect("built");
        let tris = eo_kit::pipeline::build_rung_with(&p, 0, 0).triangles();
        let mut by_kind: std::collections::BTreeMap<&str, usize> = Default::default();
        for q in p.plan.parts.iter().filter(|q| ours.contains(&q.kind.as_str())) {
            *by_kind.entry(q.kind.as_str()).or_default() += eo_kit::lod::triangles_for_part(q);
        }
        eprintln!("ceiling triangles by part: {by_kind:?}");
        eprintln!(
            "833 Mission St: {} beams and {:.0} m of services on {} trapezes a storey, {:.0} m of conduit in all; {} luminaires moved, {} stuck; near rung {} -> {} triangles",
            c.beams, c.run_m, c.hangers, c.feed_m, c.moved, c.stuck, tris_bare, tris
        );
        let base = p.plan.base_y;
        let survey = eo_kit::garages::survey("156123224").expect("surveyed");
        let clear = survey.clearance.expect("the posted clearance");
        let reach = survey.beam_reach.expect("the photographed reach");
        assert!((clear - 2.032).abs() < 1e-9, "6'-8\"");
        // every storey has its skin, the roof's included
        for st in &p.plan.storeys {
            assert!(p.plan.parts.iter().any(|q| q.kind == "soffit" && q.meta.get("storey").and_then(|v| v.as_u64()) == Some(st.index as u64)), "storey {} has no soffit", st.index);
        }
        // the beams
        assert!(c.beams > 60, "{} beams", c.beams);
        let storey_of = |q: &eo_kit::elevation::Part| q.meta.get("storey").and_then(|v| v.as_u64()).unwrap() as usize;
        let floor = |k: usize| base + p.plan.storeys.iter().find(|s| s.index == k).unwrap().y0;
        let under = |k: usize| base + p.plan.storeys.iter().find(|s| s.index == k).unwrap().y1 - SLAB_M;
        let beams: Vec<_> = p.plan.parts.iter().filter(|q| q.kind == "ceiling-beam").collect();
        let zones = eo_kit::archetypes::parking_structure::keep_clear(&p.plan, &p.frame);
        for st in &p.plan.storeys {
            let n = beams.iter().filter(|q| storey_of(q) == st.index).count();
            assert!(n * 2 > c.beams, "storey {}: {n} beams against the middle storey's {}", st.index, c.beams);
        }
        // nothing hangs over a zone kept for driving on its storey's deck (an apron rising through it)
        let over_zone = |q: &eo_kit::elevation::Part| {
            let r = footprint(q);
            let k = storey_of(q);
            (0..=20).any(|j| {
                let pt = add(r.c, mul(r.u, -r.hl + 2.0 * r.hl * j as f64 / 20.0));
                zones.iter().any(|z| z.decks.contains(&k) && inside(pt, &z.quad[..]))
            })
        };
        for q in p.plan.parts.iter().filter(|q| matches!(q.kind.as_str(), "ceiling-beam" | "ceiling-pipe" | "pipe-hanger")) {
            assert!(!over_zone(q), "a {} over a zone kept for driving on storey {}", q.kind, storey_of(q));
        }
        for q in &beams {
            let k = storey_of(q);
            assert!((q.y0 - floor(k) - clear).abs() < 1e-6, "a beam's underside {:.3} m over its deck", q.y0 - floor(k));
            assert!((q.y1 - under(k)).abs() < 1e-6, "a beam not up to the slab");
        }
        let ring: Vec<P> = rec.polygon.iter().map(|q| [q.x, q.z]).collect();
        let layouts = crate::garage_stalls::layouts(&rec.key, &ring, &eo_kit::garages::registry().unwrap().garages[&rec.key].entrances).unwrap();
        let aisles = &layouts[1].aisles;
        // each aisle's middle (all but the reach past its columns' faces either side) has no beam over it
        let middle = |pt: P| {
            aisles.iter().any(|a| {
                let (d, l) = unit(sub(a.b, a.a));
                let along = dot(sub(pt, a.a), d);
                along > 0.5 && along < l - 0.5 && dot(sub(pt, a.a), perp(d)).abs() < a.width / 2.0 - reach - 0.05
            })
        };
        for q in beams.iter().filter(|q| storey_of(q) == p.plan.storeys[0].index) {
            let r = footprint(q);
            for k in 0..=40 {
                let pt = add(r.c, mul(r.u, -r.hl + 2.0 * r.hl * k as f64 / 40.0));
                assert!(!middle(pt), "a beam over an aisle's middle at {pt:?}");
                assert!(inside(pt, &ring), "a beam outside the garage at {pt:?}");
            }
        }
        // a column under a beam stops at its underside
        for q in p.plan.parts.iter().filter(|q| q.kind == "column") {
            let k = storey_of(q);
            let under_beam = beams.iter().filter(|b| storey_of(b) == k).any(|b| {
                let r = footprint(b);
                let d = sub(q.basis.origin, r.c);
                dot(d, r.u).abs() <= r.hl && dot(d, perp(r.u)).abs() <= r.hw
            });
            if under_beam {
                assert!(q.y1 <= floor(k) + clear + 1e-6, "a column {:.2} m over its deck under a beam at {:.2}", q.y1 - floor(k), clear);
            }
        }
        // the services: over the clearance, inside an aisle, on every storey
        assert!(c.run_m > 100.0 && c.hangers > 30, "{:.0} m on {} trapezes", c.run_m, c.hangers);
        let in_aisle = |pt: P| {
            aisles.iter().any(|a| {
                let (d, l) = unit(sub(a.b, a.a));
                let along = dot(sub(pt, a.a), d);
                along > -0.1 && along < l + 0.1 && dot(sub(pt, a.a), perp(d)).abs() < a.width / 2.0
            })
        };
        for q in p.plan.parts.iter().filter(|q| matches!(q.kind.as_str(), "ceiling-pipe" | "pipe-coupling" | "pipe-hanger")) {
            let k = storey_of(q);
            assert!(q.y0 > floor(k) + clear, "a service {:.3} m over its deck, under the clearance", q.y0 - floor(k));
            assert!(q.y1 <= under(k) + 1e-9, "a service through the slab");
            let r = footprint(q);
            for e in [-1.0, 1.0] {
                let pt = add(r.c, mul(r.u, e * r.hl));
                assert!(in_aisle(pt), "a service off its aisle at {pt:?}");
            }
        }
        // the luminaires: all there, none under a beam or a run
        assert_eq!(luminaires(&p.plan).len(), lamps_bare, "a luminaire lost");
        assert_eq!(c.stuck, 0, "a luminaire left under a beam or a run");
        let lamps: Vec<_> = p.plan.parts.iter().filter(|q| q.kind == "luminaire").collect();
        let obstacles: Vec<_> = p.plan.parts.iter().filter(|q| matches!(q.kind.as_str(), "ceiling-beam" | "pipe-hanger")).collect();
        for l in &lamps {
            let r = footprint(l);
            for o in obstacles.iter().filter(|o| storey_of(o) == storey_of(l)) {
                assert!(!footprint(o).meets(&r), "a luminaire under a {}", o.kind);
            }
        }
        assert!(c.feed_m > 100.0, "{:.0} m of conduit", c.feed_m);
        // the services' materials are theirs alone (the collision leaves them out by name)
        for slot in ["pipe", "pipe-grey", "conduit", "hanger"] {
            let m = p.plan.material(slot).expect("a service's material");
            assert!(m.contains('@'), "{slot}: {m}");
            for (other, name) in &p.plan.materials {
                if !["pipe", "pipe-grey", "conduit", "hanger"].contains(&other.as_str()) {
                    assert_ne!(name, m, "{slot} shares {m} with {other}");
                }
            }
        }
        // the far rungs leave the services out, the farthest the beams too
        let far = eo_kit::lod::reduce_plan_to_lod(&p.plan, &p.frame, 1);
        assert!(!far.iter().any(|q| matches!(q.kind.as_str(), "ceiling-pipe" | "pipe-coupling" | "pipe-hanger" | "ceiling-conduit" | "junction-box")));
        let farther = eo_kit::lod::reduce_plan_to_lod(&p.plan, &p.frame, 2);
        assert!(!farther.iter().any(|q| q.kind == "ceiling-beam"));
        eo_kit::garages::pin_ceiling(false);
        eo_kit::garages::pin_cores(false);
        eo_kit::garages::pin_pillars(false);
        eo_kit::garages::pin_deck_finish(false);
        eo_kit::garages::pin_lights(false);
        eo_kit::garages::pin(false);
    }
}
