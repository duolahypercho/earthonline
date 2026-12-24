//! (`--fit-front-to-slope`, off by default) A house's front made to meet a street that slopes
//! along it.
//!
//! A house has one floor level and the walk before it does not: 4.8 % along a 7.4 m front is
//! 35 cm. The kit's stair ends at the floor's level and its garage door stands on it, so where
//! the walk lies lower the stair's first riser is as high as two, and where it lies higher the
//! paving hides the door's foot. Built fronts take the slope up in the concrete, as the
//! photographs of Sunset rows show: the door stays level and the driveway before it warps, and
//! the lower stairs of a row have a step more, one end of it higher than the other.
//!
//! * [`with_foot_steps`]: the steps a stair needs down to the paving at its foot, in the flight's
//!   own riser and tread, so that no riser is higher than the building code's.
//! * [`apron`]: the driveway as a surface that starts at one level line along the garage door and
//!   ends on the walk, with its wings (the standard driveway's) falling to the paving beside it.
//!
//! Only on the house's own ground, before the street's right of way. No place or house is named:
//! it asks the plan for its stairs and garage doors and the street for its paving.

use crate::front_yard::{Finish, Quad};
use eo_kit::elevation::{Part, PartArgs, Shape};
use eo_kit::pipeline::Planned;
use eo_street::StreetWorld;
use serde_json::json;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, Ordering};

/// The last of the two wins; off without either.
pub const SWITCHES: [&str; 2] = ["--fit-front-to-slope", "--no-fit-front-to-slope"];

static ON: AtomicBool = AtomicBool::new(false);

pub fn on() -> bool {
    ON.load(Ordering::Relaxed)
}

/// Before any kit tile is cooked.
pub fn set(on: bool) {
    ON.store(on, Ordering::Relaxed);
}

fn asked(args: &[String]) -> bool {
    args.iter().rev().find(|a| SWITCHES.contains(&a.as_str())).is_some_and(|a| a == SWITCHES[0])
}

pub fn set_from_args(args: &[String]) {
    set(asked(args));
}

/// The most steps added to one stair.
const MAX_STEPS: usize = 3;
/// An added step reaches this far under the lowest paving at its foot (m).
const STEP_EMBED_M: f64 = 0.10;
/// The driveway keeps the door's level this far past the opening, under its casing (m).
const CASING_M: f64 = 0.10;
/// The steepest an apron is made (rise over run). Chosen: about what a car's nose clears.
const APRON_MAX_SLOPE: f64 = 0.25;
/// Paving that differs by this much more than the steepest slope between two neighbouring points
/// of the apron's grid has a step or a kerb there (m), not a slope to take up.
const STEP_M: f64 = 0.05;
/// Columns along the front (m) and rows out from the wall.
const APRON_COL_M: f64 = 0.25;
const APRON_ROWS: usize = 4;
/// Over the street's paving (m), as the yard's other slabs.
const LIFT_M: f64 = 0.014;

/// A dwelling stair's highest riser and the most two risers of a flight differ (m).
fn riser_rule() -> (f64, f64) {
    static R: OnceLock<(f64, f64)> = OnceLock::new();
    *R.get_or_init(|| {
        let rows = eo_data::DataPaths::discover().ok().and_then(|p| eo_data::CaStandards::load(&p).ok());
        let get = |key: &str| rows.as_ref().and_then(|ca| ca.metric_key("dwelling-stair-crc", key).ok());
        // (7 3/4 in and 3/8 in: California Residential Code R311.7.5, the same rows)
        (get("riserMax").unwrap_or(0.19685), get("variationMax").unwrap_or(0.009525))
    })
}

/// A stair's lowest tread: its level (world), how far out it reaches (m), the flight's riser and
/// tread, and the part it was read from.
#[derive(Clone, Debug)]
struct Foot {
    top: f64,
    reach: f64,
    riser: f64,
    tread: f64,
    part: Part,
}

/// The tread of a flight that has only one (m; the archetypes' own, stucco_row.rs `TREAD_M`).
const TREAD_M: f64 = 0.28;

fn foot_of_levels(mut treads: Vec<(f64, f64)>, floor: f64, part: &Part) -> Option<Foot> {
    treads.sort_by(|a, b| a.0.total_cmp(&b.0));
    treads.dedup_by(|a, b| (a.0 - b.0).abs() < 0.01);
    let &(top, reach) = treads.first()?;
    let riser = treads.get(1).map_or(top - floor, |t| t.0 - top);
    // (the lowest step may stand a little further out than its tread)
    let tread = treads.windows(2).map(|t| t[0].1 - t[1].1).filter(|t| *t > 0.15).fold(f64::MAX, f64::min);
    let tread = if tread < 0.6 { tread } else { TREAD_M };
    (riser > 0.08 && riser < 0.25).then(|| Foot { top, reach, riser, tread, part: part.clone() })
}

/// The feet of the stairs that stand before a planned building's walls, one for each edge.
fn feet(planned: &Planned, floor: f64) -> Vec<Foot> {
    let plan = &planned.plan;
    let mut out: Vec<Foot> = vec![];
    // a flight drawn as one box a step
    let mut edges: Vec<usize> = plan.parts.iter().chain(&plan.stoop_parts).filter(|p| p.kind == "stoop-step").filter_map(|p| p.edge).collect();
    edges.sort_unstable();
    edges.dedup();
    for e in edges {
        let steps: Vec<&Part> = plan.parts.iter().chain(&plan.stoop_parts).filter(|p| p.kind == "stoop-step" && p.edge == Some(e) && matches!(p.shape, Shape::Box)).collect();
        let Some(low) = steps.iter().min_by(|a, b| a.y1.total_cmp(&b.y1)) else { continue };
        let flight: Vec<(f64, f64)> = steps.iter().filter(|p| p.s0 < low.s1 && p.s1 > low.s0).map(|p| (p.y1, p.w1)).collect();
        out.extend(foot_of_levels(flight, floor, low));
    }
    // a flight drawn as one profile
    for p in plan.parts.iter().chain(&plan.stoop_parts).filter(|p| p.kind == "stoop" && p.edge.is_some()) {
        let Shape::Profile(pts) = &p.shape else { continue };
        let run = pts.iter().fold(f64::MIN, |m, q| m.max(q[0]));
        let mut treads: Vec<(f64, f64)> = vec![];
        // a tread's level is the higher end of each upright; its reach where that upright stands
        for (a, b) in pts.iter().zip(pts.iter().cycle().skip(1)) {
            if (a[0] - b[0]).abs() < 1e-6 && (a[1] - b[1]).abs() > 0.05 && a[0] > 0.05 {
                treads.push((a[1].max(b[1]), a[0]));
            }
        }
        if treads.iter().any(|t| (t.1 - run).abs() < 1e-6) {
            out.extend(foot_of_levels(treads, floor, p));
        }
    }
    out
}

/// The planned building with the steps its stairs need down to the paving at their feet
/// (as it was with the switch off, or where the paving is near enough).
pub fn with_foot_steps(mut planned: Planned, sw: &StreetWorld, b: u32, base_y: f64) -> Planned {
    if !on() || !crate::front_yard::RESIDENTIAL.contains(&planned.classified.archetype) {
        return planned;
    }
    let floor = base_y + planned.plan.storeys.first().map_or(0.0, |s| s.y0);
    for f in feet(&planned, floor) {
        for step in steps_below(&f, sw, b) {
            planned.plan.parts.push(step);
        }
    }
    planned
}

fn steps_below(f: &Foot, sw: &StreetWorld, b: u32) -> Vec<Part> {
    let (riser_max, variation) = riser_rule();
    let p = &f.part;
    let stations = [0.02, 0.25, 0.5, 0.75, 0.98].map(|t| p.s0 + (p.s1 - p.s0) * t);
    // the lowest paving across the stair at `w`; None where it is not the house's own ground
    let low = |w: f64| -> Option<f64> {
        let mut y = f64::MAX;
        for s in stations {
            let (x, z) = p.basis.at(s, w);
            if sw.in_right_of_way(x, z) || sw.buildings.at(x, z).is_some_and(|k| k != b) {
                return None;
            }
            y = y.min(sw.paved_at(x, z).unwrap_or_else(|| sw.surface_at(x, z, Some(p.basis.n))));
        }
        Some(y)
    };
    let (mut top, mut reach) = (f.top, f.reach);
    let mut out: Vec<Part> = vec![];
    while out.len() < MAX_STEPS {
        let Some(ground) = low(reach + 0.02) else { break };
        if top - ground <= riser_max.max(f.riser) + variation {
            break;
        }
        let Some(before) = low(reach + f.tread) else { break };
        top -= f.riser;
        let step = PartArgs::new("stoop-tread", &p.slot, p.s0, p.s1, before.min(ground) - STEP_EMBED_M, top, reach - 0.02, reach + f.tread);
        let mut part = p.clone();
        part.id = format!("{}-foot-{}", p.id, out.len() + 1);
        part.kind = step.kind;
        part.shape = Shape::Box;
        (part.y0, part.y1, part.w0, part.w1) = (step.y0, step.y1, step.w0, step.w1);
        part.meta = json!({ "belowFloor": true, "footStep": out.len() + 1 });
        out.push(part);
        reach += f.tread;
    }
    out
}

/// A garage door's driveway: the span its paving takes along the front, the door's opening, the
/// outer face of its leaf (m out of the wall, negative inside), and the house's floor (world).
pub struct Drive {
    pub span: (f64, f64),
    pub door: (f64, f64),
    pub leaf_w: f64,
    pub floor: f64,
}

/// The outer face of the garage door's leaf in the opening `s0..s1` of edge `fi`.
pub fn leaf_face(planned: &Planned, fi: usize, s0: f64, s1: f64) -> f64 {
    planned
        .plan
        .parts
        .iter()
        .filter(|p| p.kind == "roller-door" && p.edge == Some(fi) && p.s0 < s1 - 0.1 && p.s1 > s0 + 0.1)
        .map(|p| p.w1)
        .fold(f64::MAX, f64::min)
        .clamp(-1.5, 0.0)
}

/// The driveway's surface as quads: level along the door, falling to the walk at `depth(s)` and to
/// the paving at the ends of its wings. Returns the level of the line at the door and the most it
/// stands over the paving there; None where the paving or the yard's depth is not known, where the
/// paving has a step in it, or where no level line at the door can be reached within the steepest slope.
pub fn apron(quads: &mut Vec<Quad>, at: &dyn Fn(f64, f64) -> [f64; 2], paving: &dyn Fn(f64, f64) -> Option<f64>, depth: &dyn Fn(f64) -> Option<f64>, d: &Drive, finish: Finish) -> Option<(f64, f64)> {
    let (s0, s1) = d.span;
    let (a, b) = ((d.door.0 - CASING_M).max(s0), (d.door.1 + CASING_M).min(s1));
    if b - a < 0.5 {
        return None;
    }
    let mut cols = vec![s0];
    for (p, q) in [(s0, a), (a, b), (b, s1)] {
        let n = ((q - p) / APRON_COL_M).ceil() as usize;
        cols.extend((1..=n).map(|k| p + (q - p) * k as f64 / n as f64).filter(|_| q - p > 1e-3));
    }
    // the paving at the wall, and how far out the yard runs, at each column
    let foot: Vec<(f64, f64)> = cols.iter().map(|&s| Some((paving(s, 0.02)?, depth(s)?))).collect::<Option<_>>()?;
    let at_door = || cols.iter().zip(&foot).filter(|(s, _)| **s >= a - 1e-6 && **s <= b + 1e-6).map(|(_, f)| *f);
    let steepest = at_door().map(|(y, run)| y + APRON_MAX_SLOPE * run).fold(f64::MAX, f64::min);
    let highest = at_door().map(|f| f.0).fold(f64::MIN, f64::max);
    if highest > steepest {
        return None; // too steep across the door for a level line in so short a yard: the paving as it lies
    }
    // the paving at each column and row
    let ground: Vec<Vec<f64>> = cols
        .iter()
        .zip(&foot)
        .map(|(&s, f)| (0..=APRON_ROWS).map(|r| paving(s, (f.1 * r as f64 / APRON_ROWS as f64).max(0.02))).collect())
        .collect::<Option<_>>()?;
    let steps = |a: f64, b: f64, run: f64| (a - b).abs() > APRON_MAX_SLOPE * run + STEP_M;
    let stepped = (0..cols.len()).any(|k| {
        (0..=APRON_ROWS).any(|r| {
            (k > 0 && steps(ground[k][r], ground[k - 1][r], cols[k] - cols[k - 1]))
                || (r > 0 && steps(ground[k][r], ground[k][r - 1], foot[k].1 / APRON_ROWS as f64))
        })
    });
    if stepped {
        return None;
    }
    let sill = highest.max(d.floor).min(steepest);
    let rise: Vec<f64> = cols
        .iter()
        .zip(&foot)
        .map(|(&s, f)| {
            let wing = if s < a { (s - s0) / (a - s0) } else if s > b { (s1 - s) / (s1 - b) } else { 1.0 };
            (sill - f.0).max(0.0) * wing.clamp(0.0, 1.0)
        })
        .collect();
    let point = |k: usize, r: usize| -> [f64; 3] {
        let t = r as f64 / APRON_ROWS as f64;
        let [x, z] = at(cols[k], foot[k].1 * t);
        [x, ground[k][r] + LIFT_M + rise[k] * (1.0 - t), z]
    };
    let mut made = vec![];
    for k in 0..cols.len() - 1 {
        for r in 0..APRON_ROWS {
            let corners = [point(k, r), point(k + 1, r), point(k + 1, r + 1), point(k, r + 1)];
            made.push(Quad { finish, corners, normal: up_normal(&corners) });
        }
    }
    // the level strip under the door, from its leaf to the wall's face
    if d.leaf_w < -0.02 {
        let y = sill + LIFT_M;
        let c = [(d.door.0, d.leaf_w), (d.door.1, d.leaf_w), (d.door.1, 0.0), (d.door.0, 0.0)].map(|(s, w)| {
            let [x, z] = at(s, w);
            [x, y, z]
        });
        made.push(Quad { finish, corners: c, normal: [0.0, 1.0, 0.0] });
    }
    // where a neighbouring path cut a wing off, its edge has a side
    for k in [0, cols.len() - 1] {
        if rise[k] < 0.005 {
            continue;
        }
        let (o, i) = (at(cols[k], 0.0), at(cols[if k == 0 { 1 } else { k - 1 }], 0.0));
        let l = (o[0] - i[0]).hypot(o[1] - i[1]).max(1e-6);
        let normal = [(o[0] - i[0]) / l, 0.0, (o[1] - i[1]) / l];
        for r in 0..APRON_ROWS {
            let (p, q) = (point(k, r), point(k, r + 1));
            let under = |v: [f64; 3], r: usize| [v[0], v[1] - LIFT_M - rise[k] * (1.0 - r as f64 / APRON_ROWS as f64) - 0.02, v[2]];
            made.push(Quad { finish, corners: [under(p, r), under(q, r + 1), q, p], normal });
        }
    }
    let most = at_door().map(|f| sill - f.0).fold(0.0, f64::max);
    quads.extend(made);
    Some((sill, most))
}

/// A nearly level quad's normal, upward (its two diagonals crossed).
fn up_normal(c: &[[f64; 3]; 4]) -> [f64; 3] {
    let d = |i: usize, j: usize| [c[j][0] - c[i][0], c[j][1] - c[i][1], c[j][2] - c[i][2]];
    let (p, q) = (d(0, 2), d(1, 3));
    let n = [p[1] * q[2] - p[2] * q[1], p[2] * q[0] - p[0] * q[2], p[0] * q[1] - p[1] * q[0]];
    let l = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt().max(1e-12) * if n[1] < 0.0 { -1.0 } else { 1.0 };
    n.map(|v| v / l)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn off_unless_asked_and_the_last_switch_wins() {
        let s = |v: &[&str]| v.iter().map(|x| x.to_string()).collect::<Vec<_>>();
        assert!(!asked(&s(&[])));
        assert!(asked(&s(&["--no-fit-front-to-slope", "--fit-front-to-slope"])));
        assert!(!asked(&s(&["--fit-front-to-slope", "--no-fit-front-to-slope"])));
    }

    /// On a walk that rises 4.8 % along the front (the home's), the line at the door is level at
    /// the walk's high end, the outer edge lies on the walk and no part is under the paving.
    #[test]
    fn an_apron_is_level_at_the_door_and_lies_on_the_walk_at_its_edge() {
        let at = |s: f64, w: f64| [s, w];
        let paving = |s: f64, w: f64| Some(10.0 + 0.048 * (s - 3.3) - 0.02 * w);
        let depth = |_: f64| Some(0.95);
        let d = Drive { span: (2.7, 6.6), door: (3.3, 6.0), leaf_w: -0.2, floor: 10.0 };
        let mut quads = vec![];
        let (sill, most) = apron(&mut quads, &at, &paving, &depth, &d, Finish::RichDriveway).unwrap();
        let high = paving(6.1, 0.02).unwrap();
        assert!((sill - high).abs() < 1e-9, "the door's line {sill} at the walk's high end {high}");
        assert!((most - 0.048 * 2.9).abs() < 1e-9, "{most}");
        for q in &quads {
            assert!(q.normal[1] > 0.95, "{:?}", q.normal);
            for c in &q.corners {
                let (s, w) = (c[0], c[2]);
                let over = c[1] - paving(s, w).unwrap();
                assert!(over > 0.012 && over < 0.17, "{over} over the paving at s {s} w {w}");
                if (3.3..=6.0).contains(&s) && w <= 0.0 {
                    assert!((c[1] - sill - LIFT_M).abs() < 1e-3, "level at the door: {} at s {s}", c[1] - sill);
                }
                if (w - 0.95).abs() < 1e-9 || s < 2.7 + 1e-9 || s > 6.6 - 1e-9 {
                    assert!((over - LIFT_M).abs() < 1e-3, "on the walk at its edges: {over} at s {s} w {w}");
                }
            }
        }
    }

    /// Paving with a 0.6 m step under the door, in a yard deep enough for a level line over it.
    #[test]
    fn an_apron_does_not_bridge_a_step_in_the_paving() {
        let at = |s: f64, w: f64| [s, w];
        let depth = |_: f64| Some(3.0);
        let d = Drive { span: (2.7, 6.6), door: (3.3, 6.0), leaf_w: -0.2, floor: 10.0 };
        for wall in [0.0, 0.6] {
            let paving = |s: f64, _: f64| Some(if s < 4.5 { 10.0 } else { 10.0 - wall });
            let mut quads = vec![];
            assert_eq!(apron(&mut quads, &at, &paving, &depth, &d, Finish::RichDriveway).is_some(), wall == 0.0);
            assert_eq!(quads.is_empty(), wall > 0.0);
        }
        // the same step between the door and the walk
        let paving = |_: f64, w: f64| Some(if w < 1.6 { 10.0 } else { 9.4 });
        assert!(apron(&mut vec![], &at, &paving, &depth, &d, Finish::RichDriveway).is_none());
    }

    #[test]
    fn an_apron_is_no_steeper_than_its_limit() {
        let at = |s: f64, w: f64| [s, w];
        let d = Drive { span: (0.0, 3.0), door: (0.3, 2.7), leaf_w: -0.1, floor: 0.0 };
        // a yard 0.8 m deep: a walk that climbs 7 % along the door is met, one of 20 % is not
        let mut quads = vec![];
        let (sill, most) = apron(&mut quads, &at, &|s, _| Some(0.07 * s), &|_| Some(0.8), &d, Finish::RichDriveway).unwrap();
        assert!(most <= APRON_MAX_SLOPE * 0.8 + 1e-9, "{most}");
        assert!(sill >= 0.07 * 2.8 - 1e-9, "{sill}: under no paving along the door");
        quads.clear();
        assert!(apron(&mut quads, &at, &|s, _| Some(0.2 * s), &|_| Some(0.8), &d, Finish::RichDriveway).is_none() && quads.is_empty());
    }
}
