//! (`--wall-condition`, off by default) The marks on a building's street walls,
//! each with its cause on the building's own plan: a dirt run under a sill end,
//! a vent, a pipe or a hose bib; rust below metal fixed to the wall; repaint
//! patches; a torn peel beside one window; the dirt line at the wall's foot.
//! How much of each is the building's record (`condition.rs`).
//!
//! A mark is a flat polygon a few millimetres off the wall part it lies on, in
//! that wall's own material with its paint changed. So it is lit, shadowed,
//! aged and wetted as the wall, with the wall's albedo texture, roughness and
//! normal, and needs no shader, texture or pass of its own. It is cut to the
//! drawn wall parts, so none hangs over a window, a door or a garage. Where a
//! thin band (a water table) lies on the wall, the mark lies on the band and
//! takes the band's paint. A dirt run's soft edge is three nested polygons,
//! each a step darker.
//!
//! The near rung draws all of them; the mid rung the patches, peel and foot
//! line at `mid_rung_strength` (the runs are under a pixel there); the far box
//! none. Walls made of other part kinds (bay faces) take no marks yet.

use crate::condition::{Condition, Knobs};
use crate::elevation::{Part, Shape};
use crate::frame::Basis;
use crate::js::JExt;
use crate::mesh::Sink;
use crate::pipeline::{DrawnMaterials, Planned, RungMesh, front_edge_index, rung_parts};
use crate::rng::Rng;

/// A wall part's street face, in its edge's basis.
#[derive(Clone, Debug)]
struct Wall {
    edge: usize,
    basis: Basis,
    slot: String,
    s0: f64,
    s1: f64,
    y0: f64,
    y1: f64,
    /// Its face, off the edge line.
    w: f64,
}

/// A plan part that causes a mark.
#[derive(Clone, Debug)]
struct Cause {
    edge: usize,
    kind: String,
    s0: f64,
    s1: f64,
    y0: f64,
    y1: f64,
    w0: f64,
    w1: f64,
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum What {
    Run,
    Rust,
    Patch,
    Peel,
    Foot,
}

/// The mark's paint, from the wall's.
#[derive(Clone, Copy, Debug)]
enum Tint {
    /// Each channel times this.
    Times([f64; 3]),
    /// This far toward the pale coat under the paint.
    Pale(f64),
}

/// A convex polygon on an edge's wall, as (s along, y).
#[derive(Clone, Debug)]
struct Mark {
    edge: usize,
    what: What,
    poly: Vec<[f64; 2]>,
    /// Off the wall (m): what lies over what.
    lift: f64,
    tint: Tint,
}

/// What lies over what, m off the wall. The cook keeps world positions in f32,
/// about 0.5 mm apart 8 km from the origin, so the layers stand over 1 mm apart.
const STEP_M: f64 = 0.0012;
const PATCH_M: f64 = 0.002; // three levels
const PEEL_M: f64 = 0.0056;
const FOOT_M: f64 = 0.0068; // two levels
const RUN_M: f64 = 0.0092; // three levels
const RUST_M: f64 = 0.0128; // three levels
/// A band this far off its wall or less (m) lies under the marks' layers.
const BAND_M: f64 = 0.02;
/// The pale coat a peel shows (an sRGB multiply, like the kit's paint). INFERRED.
const PALE: [f64; 3] = [214.0, 209.0, 196.0];
/// Metal whose lower end fixes it to the wall: the wall below it takes rust.
const RAIL_FEET: [&str; 6] = ["rail-post", "stoop-rail", "balconet-rail", "balcony-rail", "juliet-rail", "strap"];
/// Water runs off these onto the wall below.
const SPOUTS: [&str; 6] = ["dryer-vent", "gable-vent", "vent", "hose-bib", "downpipe", "downspout"];

fn rng(c: &Condition, what: &str, edge: usize, s: f64, y: f64) -> Rng {
    Rng::new(&format!("{}|wall-condition|{what}|{edge}|{}|{}", c.seed, (s * 100.0).round(), (y * 100.0).round()))
}

/// A run hanging from (`x`, `top`): nested layers, narrower, shorter, stronger.
#[allow(clippy::too_many_arguments)]
fn run(out: &mut Vec<Mark>, edge: usize, what: What, x: f64, top: f64, wide: f64, len: f64, drift: f64, strength: f64, channel: [f64; 3]) {
    const WIDTH: [f64; 3] = [1.0, 0.66, 0.36];
    const LENGTH: [f64; 3] = [1.0, 0.7, 0.42];
    for i in 0..3 {
        let (w, l) = (wide * WIDTH[i] * 0.5, len * LENGTH[i]);
        let d = drift * LENGTH[i];
        let k = strength * (i + 1) as f64 / 3.0;
        out.push(Mark {
            edge,
            what,
            poly: vec![[x - w, top], [x - w * 0.55 + d * 0.7, top - l * 0.7], [x + d, top - l], [x + w * 0.55 + d * 0.7, top - l * 0.7], [x + w, top]],
            lift: if what == What::Rust { RUST_M } else { RUN_M } + STEP_M * i as f64,
            tint: Tint::Times(channel.map(|c| 1.0 - k * c)),
        });
    }
}

/// Every mark of a building, from its causes and its walls. `front`: the edge
/// that takes the patches and the peel.
fn marks(c: &Condition, k: &Knobs, front: usize, causes: &[Cause], walls: &[Wall]) -> Vec<Mark> {
    let mut out = vec![];
    // The wall's face at a point of an edge, if wall is there.
    let face = |edge: usize, s: f64, y: f64| {
        walls.iter().filter(|w| w.edge == edge && s >= w.s0 && s <= w.s1 && y >= w.y0 && y <= w.y1).map(|w| w.w).fold(None, |a: Option<f64>, w| Some(a.map_or(w, |a| a.max(w))))
    };
    for p in causes {
        let kind = p.kind.as_str();
        if kind == "sill" || kind == "bay-sill" {
            if p.s1 - p.s0 < 0.2 {
                continue;
            }
            for (end, x) in [p.s0 + 0.03, p.s1 - 0.03].into_iter().enumerate() {
                let mut r = rng(c, "sill", p.edge, x, p.y0 + end as f64);
                if r.next() >= k.run_share {
                    continue;
                }
                let len = k.run_length_m * (0.5 + r.next());
                let wide = k.run_width_m * (0.6 + 0.8 * r.next());
                let drift = (r.next() - 0.5) * 0.04;
                run(&mut out, p.edge, What::Run, x, p.y0 - 0.035, wide, len, drift, c.run, [1.0, 1.05, 1.15]);
            }
        } else if SPOUTS.contains(&kind) {
            let x = (p.s0 + p.s1) * 0.5;
            let mut r = rng(c, "spout", p.edge, x, p.y0);
            let len = k.run_length_m * (0.5 + r.next());
            let wide = (p.s1 - p.s0).clamp(0.03, 0.14);
            let drift = (r.next() - 0.5) * 0.04;
            run(&mut out, p.edge, What::Run, x, p.y0, wide, len, drift, c.run, [1.0, 1.05, 1.15]);
        } else {
            // Rust: the points where metal meets the wall. A gate's post hangs
            // by two hinges at its sides (the side with wall keeps its run).
            let spots: Vec<[f64; 2]> = if kind == "gate-post" {
                [p.y0 + 0.25, p.y1 - 0.3].into_iter().filter(|y| *y > p.y0 && *y < p.y1).flat_map(|y| [[p.s0 - 0.015, y], [p.s1 + 0.015, y]]).collect()
            } else if RAIL_FEET.contains(&kind) {
                vec![[(p.s0 + p.s1) * 0.5, p.y0]]
            } else {
                continue;
            };
            for [x, top] in spots {
                // fixed to it: the metal reaches the wall's face there
                let Some(w) = face(p.edge, x, top - 0.02) else { continue };
                if p.w0 > w + 0.06 || p.w1 < w - 0.06 {
                    continue;
                }
                let mut r = rng(c, "rust", p.edge, x, top);
                let len = k.rust_length_m * (0.5 + r.next());
                let wide = 0.025 + 0.03 * r.next();
                run(&mut out, p.edge, What::Rust, x, top, wide, len, (r.next() - 0.5) * 0.02, c.rust, [0.1, 0.55, 0.95]);
            }
        }
    }

    // The dirt line: along the lowest wall of each edge, its top uneven.
    let mut edges: Vec<usize> = walls.iter().map(|w| w.edge).collect();
    edges.sort_unstable();
    edges.dedup();
    for edge in edges {
        let foot = walls.iter().filter(|w| w.edge == edge).map(|w| w.y0).fold(f64::INFINITY, f64::min);
        for w in walls.iter().filter(|w| w.edge == edge && w.y0 <= foot + 0.05) {
            let n = ((w.s1 - w.s0) / 0.35).ceil().max(1.0) as usize;
            // the height at each joint, keyed on its place so segments meet
            let height = |s: f64| k.foot_height_m * (0.5 + rng(c, "foot", edge, s, w.y0).next());
            for i in 0..n {
                let a = w.s0 + (w.s1 - w.s0) * i as f64 / n as f64;
                let b = w.s0 + (w.s1 - w.s0) * (i + 1) as f64 / n as f64;
                let (ha, hb) = (height(a), height(b));
                for (layer, (share, strength)) in [(1.0, 0.45), (0.45, 1.0)].into_iter().enumerate() {
                    let s = c.foot * strength;
                    out.push(Mark {
                        edge,
                        what: What::Foot,
                        poly: vec![[a, w.y0], [b, w.y0], [b, w.y0 + hb * share], [a, w.y0 + ha * share]],
                        lift: FOOT_M + STEP_M * layer as f64,
                        tint: Tint::Times([1.0 - s, 1.0 - s * 1.05, 1.0 - s * 1.15]),
                    });
                }
            }
        }
    }

    // Repaint patches: rectangles rolled on, each inside one piece of wall.
    let room: Vec<&Wall> = walls.iter().filter(|w| w.edge == front && w.s1 - w.s0 > 0.3 && w.y1 - w.y0 > 0.3).collect();
    let area: f64 = room.iter().map(|w| (w.s1 - w.s0) * (w.y1 - w.y0)).sum();
    for i in 0..c.patches {
        if room.is_empty() {
            break;
        }
        let mut r = rng(c, "patch", front, i as f64, 0.0);
        let mut at = r.next() * area;
        let mut wall = room[room.len() - 1];
        for w in &room {
            at -= (w.s1 - w.s0) * (w.y1 - w.y0);
            if at <= 0.0 {
                wall = w;
                break;
            }
        }
        let pw = (k.patch_size_m * (0.5 + 0.9 * r.next())).min(wall.s1 - wall.s0 - 0.06);
        let ph = (pw * (0.4 + 0.8 * r.next())).min(wall.y1 - wall.y0 - 0.06);
        let s = wall.s0 + 0.03 + r.next() * (wall.s1 - wall.s0 - 0.06 - pw).max(0.0);
        // (most touch-ups are low, where a hand reaches and the wall gets hurt)
        let y = wall.y0 + 0.03 + r.next().powi(2) * (wall.y1 - wall.y0 - 0.06 - ph).max(0.0);
        let lighter = r.next() < 0.5;
        let f = if lighter { 1.0 + k.patch_contrast } else { 1.0 - k.patch_contrast };
        let mut j = || (r.next() - 0.5) * 0.02;
        out.push(Mark {
            edge: front,
            what: What::Patch,
            poly: vec![[s + j(), y + j()], [s + pw + j(), y + j()], [s + pw + j(), y + ph + j()], [s + j(), y + ph + j()]],
            // each a hair apart, so two that overlap do not fight
            lift: PATCH_M + STEP_M * i as f64,
            tint: Tint::Times([f, f, f * 0.99]),
        });
    }

    // The peel: beside one window, its edge torn.
    let sills: Vec<&Cause> = causes.iter().filter(|p| p.edge == front && p.kind == "sill").collect();
    if c.peel && !sills.is_empty() {
        let mut r = rng(c, "peel", front, 0.0, 0.0);
        let sill = sills[((r.next() * sills.len() as f64) as usize).min(sills.len() - 1)];
        let size = k.peel_size_m;
        let x = if r.next() < 0.5 { sill.s0 - size * 0.55 } else { sill.s1 + size * 0.55 };
        let y = sill.y1 + size * (0.5 + 1.5 * r.next());
        const POINTS: usize = 11;
        let rim: Vec<[f64; 2]> = (0..POINTS)
            .map(|i| {
                let a = i as f64 / POINTS as f64 * std::f64::consts::TAU;
                let d = size * 0.5 * (0.45 + 0.55 * r.next());
                [x + d * a.cos(), y + d * 0.8 * a.sin()]
            })
            .collect();
        for i in 0..POINTS {
            out.push(Mark { edge: front, what: What::Peel, poly: vec![[x, y], rim[i], rim[(i + 1) % POINTS]], lift: PEEL_M, tint: Tint::Pale(0.6) });
        }
    }
    out
}

/// A polygon cut to a rectangle (Sutherland-Hodgman).
fn clip(poly: &[[f64; 2]], s0: f64, s1: f64, y0: f64, y1: f64) -> Vec<[f64; 2]> {
    let mut p = poly.to_vec();
    for (axis, limit, sign) in [(0, s0, 1.0), (0, s1, -1.0), (1, y0, 1.0), (1, y1, -1.0)] {
        let mut q = Vec::with_capacity(p.len() + 2);
        for i in 0..p.len() {
            let (a, b) = (p[i], p[(i + 1) % p.len()]);
            let (da, db) = ((a[axis] - limit) * sign, (b[axis] - limit) * sign);
            if da >= 0.0 {
                q.push(a);
            }
            if (da >= 0.0) != (db >= 0.0) {
                let t = da / (da - db);
                q.push([a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t]);
            }
        }
        p = q;
        if p.is_empty() {
            break;
        }
    }
    p
}

/// The wall's paint with the mark's tint, at `strength` (1 near).
fn paint(wall: u32, tint: Tint, strength: f64) -> u32 {
    let ch = |k: usize| {
        let c = ((wall >> (16 - 8 * k)) & 255) as f64;
        let v = match tint {
            Tint::Times(f) => {
                // a lighter patch on a paint already at the top is darker instead
                let f = if f[0] > 1.0 && ((wall >> 16) & 255).max((wall >> 8) & 255) as f64 * f[0] > 255.0 { f.map(|v| 2.0 - v) } else { f };
                c * (1.0 + (f[k] - 1.0) * strength)
            }
            Tint::Pale(t) => c + (PALE[k] - c) * t * strength,
        };
        v.round().clamp(0.0, 255.0) as u32
    };
    ch(0) << 16 | ch(1) << 8 | ch(2)
}

/// One convex polygon off a wall, facing out.
fn face_out(sink: &mut Sink, b: &Basis, w: f64, poly: &[[f64; 2]]) {
    if poly.len() < 3 {
        return;
    }
    let n = [b.n[0] as f32, 0.0, b.n[1] as f32];
    let at = |p: [f64; 2]| {
        let (x, z) = b.at(p[0], w);
        [x, p[1], z]
    };
    let base = sink.positions.len() as u32;
    for &p in poly {
        sink.positions.push(at(p));
        sink.normals.push(n);
    }
    // counter-clockwise seen from outside
    let area: f64 = (0..poly.len()).map(|i| poly[i][0] * poly[(i + 1) % poly.len()][1] - poly[(i + 1) % poly.len()][0] * poly[i][1]).sum();
    let turns = (b.u[0] * b.n[1] - b.u[1] * b.n[0]).signum(); // the sign of (u x up) . n
    let ccw = area * turns > 0.0;
    for i in 1..poly.len() as u32 - 1 {
        let (i1, i2) = if ccw { (i, i + 1) } else { (i + 1, i) };
        sink.indices.extend_from_slice(&[base, base + i1, base + i2]);
    }
}

/// The street walls of the edges `on`, among `parts`.
fn walls(planned: &Planned, on: &[usize], parts: &[Part]) -> Vec<Wall> {
    parts
        .iter()
        .filter(|p| matches!(p.kind.as_str(), "wall" | "pier" | "plinth") && p.is_box() && p.fenestration.is_none())
        .filter_map(|p| {
            let edge = p.edge.filter(|e| on.contains(e))?;
            (p.basis == planned.frame.edges.get(edge)?.basis).then(|| Wall { edge, basis: p.basis, slot: p.slot.clone(), s0: p.s0, s1: p.s1, y0: p.y0, y1: p.y1, w: p.w1 })
        })
        .collect()
}

/// A band so thin that marks laid on the wall behind it would show in front of it.
#[derive(Clone, Debug)]
struct Band {
    /// Its upright street face.
    face: Wall,
    /// Where its top runs back into the wall.
    top: f64,
}

/// The thin water tables on `walls`, among `parts`.
fn bands(parts: &[Part], walls: &[Wall]) -> Vec<Band> {
    let mut out = vec![];
    for p in parts.iter().filter(|p| p.meta.s("part") == Some("water-table")) {
        let on = |w: &&Wall| Some(w.edge) == p.edge && w.basis == p.basis && w.s0 < p.s1 && w.s1 > p.s0 && w.y0 < p.y1 && w.y1 > p.y0 && p.w1 > w.w && p.w1 <= w.w + BAND_M;
        let Some(wall) = walls.iter().find(on) else { continue };
        let (mut y1, mut top) = (p.y1, p.y1);
        if let Shape::Profile(points) = &p.shape {
            y1 = points.iter().filter(|q| q[0] > p.w1 - 5e-4).map(|q| q[1]).fold(p.y0, f64::max);
            let back = |[a, b]: [[f64; 2]; 2]| (a[0] > wall.w && b[0] <= wall.w && b[1] >= a[1]).then(|| a[1] + (b[1] - a[1]) * (a[0] - wall.w) / (a[0] - b[0]));
            top = points.windows(2).filter_map(|e| back([e[0], e[1]])).fold(y1, f64::max);
        }
        out.push(Band { face: Wall { edge: wall.edge, basis: p.basis, slot: p.slot.clone(), s0: p.s0, s1: p.s1, y0: p.y0, y1, w: p.w1 }, top });
    }
    out
}

/// A mark's polygon on the wall `w`, parted where a band lies over it: what is beside the band
/// stays on the wall, what is over its upright face lies on that. Its sloped top stays clean.
fn lay<'a>(poly: Vec<[f64; 2]>, w: &'a Wall, thin: &'a [Band]) -> Vec<(&'a Wall, Vec<[f64; 2]>)> {
    let mut on_wall = vec![poly];
    let mut out = vec![];
    let over = |b: &&Band| b.face.edge == w.edge && b.face.w > w.w && b.face.w <= w.w + BAND_M;
    let met: Vec<&Band> = thin.iter().filter(over).filter(|b| area(&clip(&on_wall[0], b.face.s0, b.face.s1, b.face.y0, b.top)) > PIECE_M2).collect();
    for Band { face: b, top } in met {
        out.extend(on_wall.iter().map(|p| (b, clip(p, b.s0, b.s1, b.y0, b.y1))).filter(|p| area(&p.1) > PIECE_M2));
        on_wall = on_wall.iter().flat_map(|p| cut_out(p, [b.s0, b.s1, b.y0, *top])).collect();
    }
    on_wall.into_iter().map(|p| (w, p)).chain(out).collect()
}

/// The least a piece of a mark covers (m2): a cut along its own edge leaves pieces of nothing.
const PIECE_M2: f64 = 1e-6;

/// A polygon's area.
fn area(p: &[[f64; 2]]) -> f64 {
    (0..p.len()).map(|i| p[i][0] * p[(i + 1) % p.len()][1] - p[(i + 1) % p.len()][0] * p[i][1]).sum::<f64>().abs() / 2.0
}

/// `poly` without what lies over the rectangle `s0..s1`, `y0..y1`: the convex pieces round it.
fn cut_out(poly: &[[f64; 2]], [s0, s1, y0, y1]: [f64; 4]) -> Vec<Vec<[f64; 2]>> {
    let all = f64::INFINITY;
    [[-all, s0, -all, all], [s1, all, -all, all], [s0, s1, -all, y0], [s0, s1, y1, all]].iter().map(|r| clip(poly, r[0], r[1], r[2], r[3])).filter(|p| area(p) > PIECE_M2).collect()
}

/// What a part is to the marks. The close-detail fittings share one kind; their meta names them.
fn cause_kind(p: &Part) -> String {
    p.meta.s("part").filter(|m| SPOUTS.contains(m)).unwrap_or(&p.kind).to_string()
}

/// The marks into a rung's mesh, as groups of their own (pipeline.rs, with the switch on).
pub(crate) fn emit(planned: &Planned, rung: u32, drawn: &DrawnMaterials, out: &mut RungMesh) {
    if rung != 0 && rung != 2 {
        return;
    }
    let k = Knobs::default();
    let c = Condition::of(planned.classified.seed, &k);
    let strength = if rung == 0 { 1.0 } else { k.mid_rung_strength };
    if strength <= 0.0 {
        return;
    }
    let front = front_edge_index(&planned.frame, &planned.front);
    let on: Vec<usize> = planned.frame.edges.iter().filter(|e| !e.party && (e.index == front || e.street_return)).map(|e| e.index).collect();
    // The marks are placed on the whole plan's walls, so both rungs put them in
    // the same places; then each is cut to the walls this rung draws.
    let causes: Vec<Cause> = planned
        .plan
        .parts
        .iter()
        .chain(&planned.plan.stoop_parts)
        .chain(&planned.stripped)
        .filter_map(|p| {
            let edge = p.edge.filter(|e| on.contains(e))?;
            (p.basis == planned.frame.edges.get(edge)?.basis).then(|| Cause { edge, kind: cause_kind(p), s0: p.s0, s1: p.s1, y0: p.y0, y1: p.y1, w0: p.w0, w1: p.w1 })
        })
        .collect();
    let all = marks(&c, &k, front, &causes, &walls(planned, &on, &planned.plan.parts));
    let drawn_parts = rung_parts(planned, rung);
    let here = walls(planned, &on, &drawn_parts);
    let thin = bands(&drawn_parts, &here);
    let wall_material = drawn.materials.get("wall").cloned().unwrap_or_else(|| "brick-running-bond".into());
    let first = out.groups.len();
    for mark in all.iter().filter(|m| rung == 0 || matches!(m.what, What::Patch | What::Peel | What::Foot)) {
        for w in here.iter().filter(|w| w.edge == mark.edge) {
            let poly = clip(&mark.poly, w.s0, w.s1, w.y0, w.y1);
            if poly.len() < 3 {
                continue;
            }
            for (on, poly) in lay(poly, w, &thin) {
                let name = drawn.materials.get(&on.slot).filter(|s| !s.is_empty()).unwrap_or(&wall_material);
                let tint = Some(paint(drawn.tints.get(name).copied().unwrap_or(0xffffff), mark.tint, strength));
                let g = match (first..out.groups.len()).find(|&g| out.groups[g].0 == *name && out.groups[g].1 == tint) {
                    Some(g) => g,
                    None => {
                        out.groups.push((name.clone(), tint, Sink::default()));
                        out.groups.len() - 1
                    }
                };
                face_out(&mut out.groups[g].2, &on.basis, on.w + mark.lift, &poly);
            }
        }
    }
    // the per-group lists, where the clutter made them
    if !out.glow.is_empty() {
        out.glow.resize(out.groups.len(), 0);
    }
    if !out.letters.is_empty() {
        out.letters.resize(out.groups.len(), vec![]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn wall(s0: f64, s1: f64, y0: f64, y1: f64) -> Wall {
        Wall { edge: 0, basis: Basis { origin: [0.0, 0.0], u: [1.0, 0.0], n: [0.0, 1.0] }, slot: "wall".into(), s0, s1, y0, y1, w: 0.0 }
    }

    fn cause(kind: &str, s0: f64, s1: f64, y0: f64, y1: f64, w: [f64; 2]) -> Cause {
        Cause { edge: 0, kind: kind.into(), s0, s1, y0, y1, w0: w[0], w1: w[1] }
    }

    fn house() -> (Vec<Cause>, Vec<Wall>) {
        let causes = vec![
            cause("sill", 1.0, 2.4, 3.4, 3.46, [0.0, 0.08]),
            cause("dryer-vent", 5.0, 5.16, 0.4, 0.56, [0.0, 0.09]),
            cause("gate-post", 3.0, 3.04, 0.0, 2.1, [-0.03, 0.02]),
            cause("rail-post", 6.0, 6.04, 0.9, 1.9, [-0.02, 0.02]),
            // a rail out on the steps, not fixed to the wall
            cause("rail-post", 6.5, 6.54, 0.9, 1.9, [0.8, 0.84]),
        ];
        (causes, vec![wall(0.0, 7.6, 0.0, 6.0)])
    }

    fn all(c: &Condition, k: &Knobs) -> Vec<Mark> {
        let (causes, walls) = house();
        marks(c, k, 0, &causes, &walls)
    }

    #[test]
    fn the_same_building_gets_the_same_marks() {
        let k = Knobs::default();
        let c = Condition::of(7, &k);
        let (a, b) = (all(&c, &k), all(&c, &k));
        assert_eq!(format!("{a:?}"), format!("{b:?}"));
        assert!(a.iter().any(|m| m.what == What::Foot));
    }

    #[test]
    fn rust_only_below_metal_that_is_fixed_to_the_wall() {
        let k = Knobs::default();
        for seed in 0..40 {
            let rust: Vec<Mark> = all(&Condition::of(seed, &k), &k).into_iter().filter(|m| m.what == What::Rust).collect();
            assert!(!rust.is_empty());
            for m in rust {
                let top = m.poly.iter().map(|p| p[1]).fold(f64::MIN, f64::max);
                let x = m.poly[0][0];
                // the gate's two hinges, or the fixed rail's foot
                let hinge = (x - 3.0).abs() < 0.1 || (x - 3.04).abs() < 0.1;
                let foot = (x - 6.02).abs() < 0.1;
                assert!(hinge && (top - 0.25).abs() < 1e-9 || hinge && (top - 1.8).abs() < 1e-9 || foot && (top - 0.9).abs() < 1e-9, "{x} {top}");
            }
        }
        // no metal, no rust
        let (_, walls) = house();
        let c = Condition::of(1, &k);
        assert!(marks(&c, &k, 0, &[cause("sill", 1.0, 2.4, 3.4, 3.46, [0.0, 0.08])], &walls).iter().all(|m| m.what != What::Rust));
    }

    #[test]
    fn counts_stay_in_their_limits_and_nothing_leaves_the_wall() {
        let k = Knobs::default();
        for seed in 0..100 {
            let c = Condition::of(seed, &k);
            let m = all(&c, &k);
            assert_eq!(m.iter().filter(|m| m.what == What::Patch).count(), c.patches as usize);
            assert!(c.patches <= 3);
            assert_eq!(m.iter().filter(|m| m.what == What::Peel).count(), if c.peel { 11 } else { 0 });
            for mark in &m {
                for p in clip(&mark.poly, 0.0, 7.6, 0.0, 6.0) {
                    assert!((-1e-9..=7.6 + 1e-9).contains(&p[0]) && (-1e-9..=6.0 + 1e-9).contains(&p[1]));
                }
            }
        }
        assert!(clip(&[[1.0, 1.0], [2.0, 1.0], [2.0, 2.0]], 3.0, 4.0, 0.0, 9.0).is_empty(), "off the wall: nothing");
    }

    #[test]
    fn a_mark_faces_out_and_keeps_the_walls_paint_as_its_base() {
        let b = Basis { origin: [0.0, 0.0], u: [1.0, 0.0], n: [0.0, 1.0] };
        for poly in [[[0.0, 0.0], [1.0, 0.0], [1.0, 1.0]], [[0.0, 0.0], [1.0, 1.0], [1.0, 0.0]]] {
            let mut s = Sink::default();
            face_out(&mut s, &b, 0.002, &poly);
            let p: Vec<[f64; 3]> = s.indices.iter().map(|&i| s.positions[i as usize]).collect();
            let (u, v) = ([p[1][0] - p[0][0], p[1][1] - p[0][1]], [p[2][0] - p[0][0], p[2][1] - p[0][1]]);
            // the normal is +z here: a counter-clockwise turn in x, y
            assert!(u[0] * v[1] - u[1] * v[0] > 0.0, "{p:?}");
        }
        assert_eq!(paint(0x808080, Tint::Times([1.0, 0.5, 0.25]), 1.0), 0x804020);
        assert_eq!(paint(0x808080, Tint::Times([0.5; 3]), 0.5), 0x606060);
        assert_eq!(paint(0xffffff, Tint::Times([1.25; 3]), 1.0), 0xbfbfbf, "no room above white: darker");
    }

    /// Dirt over a 6 mm water table lies on the table; none of the wall's paint stands before it.
    #[test]
    fn dirt_over_a_thin_band_lies_on_the_band() {
        let w = wall(0.0, 7.6, 0.0, 6.0);
        let b = w.basis;
        let mut plan = crate::elevation::Plan::empty();
        let table = |s0, s1, out: f64| {
            crate::elevation::PartArgs::profile("jamb", "trim", s0, s1, vec![[-0.034, 0.0], [out, 0.0], [out, 0.176], [-0.034, 0.32]]).edge(0).meta(serde_json::json!({ "part": "water-table" }))
        };
        plan.add_profile(&b, table(1.0, 3.0, 0.006));
        plan.add_profile(&b, table(5.0, 6.0, 0.05)); // stands clear of the marks by itself
        let thin = bands(&plan.parts, std::slice::from_ref(&w));
        assert!(thin.len() == 1 && (thin[0].face.y1 - 0.176).abs() < 1e-9 && (thin[0].top - 0.1976).abs() < 1e-9, "{thin:?}");
        let foot = vec![[0.5, 0.0], [3.5, 0.0], [3.5, 0.3], [0.5, 0.3]];
        let laid = lay(foot.clone(), &w, &thin);
        let sum = |slot: &str| laid.iter().filter(|p| p.0.slot == slot).map(|p| area(&p.1)).sum::<f64>();
        assert!((sum("trim") - 2.0 * 0.176).abs() < 1e-9 && (sum("wall") - (0.9 - 2.0 * 0.1976)).abs() < 1e-9, "{} {}", sum("trim"), sum("wall"));
        // on the wall, nothing over the band
        assert!(laid.iter().filter(|p| p.0.slot == "wall").all(|p| area(&p.1) > PIECE_M2 && area(&clip(&p.1, 1.0, 3.0, 0.0, 0.1976)) < 1e-9));
        // a mark that meets no band is the polygon it was
        let high = vec![[1.5, 1.0], [2.5, 1.0], [2.5, 2.0]];
        let laid = lay(high.clone(), &w, &thin);
        assert!(laid.len() == 1 && laid[0].1 == high && laid[0].0.slot == "wall");
        let laid = lay(high.clone(), &w, &[]);
        assert!(laid.len() == 1 && laid[0].1 == high);
    }

    #[test]
    fn a_vent_the_plan_calls_a_fitting_is_still_a_cause() {
        let b = Basis { origin: [0.0, 0.0], u: [1.0, 0.0], n: [0.0, 1.0] };
        let mut plan = crate::elevation::Plan::empty();
        for part in ["dryer-vent", "porch-lamp"] {
            let args = crate::elevation::PartArgs::new("dentil", "wall", 5.0, 5.16, 0.4, 0.56, 0.0, 0.09);
            plan.add_box(&b, args.meta(serde_json::json!({ "part": part })));
        }
        let kinds: Vec<String> = plan.parts.iter().map(cause_kind).collect();
        assert_eq!(kinds, ["dryer-vent", "dentil"]);
    }
}
