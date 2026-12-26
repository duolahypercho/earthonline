//! (`--bevel-free-edges`, with `--edge-bevel`) A wall is drawn from many boxes: piers, spandrels, one
//! course per storey. `--edge-bevel` cuts all twelve edges of each, also where two boxes meet in one
//! flat face, so every joint of the wall became a groove two to four centimetres wide with a pale line
//! on either side and a black one at its foot. Here an edge is cut only where nothing touches it.
//!
//! An edge is touched when another part fills one of the three quarters round it that the box leaves
//! open: beside it (the wall goes on), on it (a trim stands there) or across the corner. The test is
//! made on the drawn parts themselves, for any building, whatever drew them.

use crate::elevation::{Part, Shape};
use crate::frame::{P2, point_in_polygon};
use crate::mesh::Sink;
use std::sync::atomic::{AtomicBool, Ordering};

static FREE_ONLY: AtomicBool = AtomicBool::new(false);

/// (`--bevel-free-edges` / `--no-bevel-free-edges`) Off by default; no effect without `--edge-bevel`.
pub fn set(on: bool) {
    FREE_ONLY.store(on, Ordering::Relaxed);
}

pub fn enabled() -> bool {
    FREE_ONLY.load(Ordering::Relaxed)
}

/// All twelve edges.
pub const ALL: u16 = 0xfff;

/// The edges of a box as the two faces that meet there. Faces as in `mesh::emit_box`:
/// +n, -n, +u, -u, top, bottom.
pub const EDGES: [(usize, usize); 12] =
    [(0, 2), (2, 1), (1, 3), (3, 0), (0, 4), (1, 4), (2, 4), (3, 4), (0, 5), (1, 5), (2, 5), (3, 5)];

/// Each face's axis in (s, y, w) and whether it is the axis' high side.
const FACE: [(usize, bool); 6] = [(2, true), (2, false), (0, true), (0, false), (1, true), (1, false)];

/// How far from the edge the quarters round it are looked at: less than the smallest cut (1.8 cm), more
/// than the play between two parts that are meant to meet.
const REACH_M: f64 = 0.01;
/// A part that lies along the edge for less than this does not touch it.
const TOUCH_M: f64 = 0.04;

fn ordered(a: f64, b: f64) -> (f64, f64) {
    if a <= b { (a, b) } else { (b, a) }
}

/// The parts a building draws, ready to be asked what touches an edge.
pub struct Neighbours<'a> {
    parts: Vec<(&'a Part, [f64; 3], [f64; 3])>,
}

impl<'a> Neighbours<'a> {
    pub fn new(parts: impl Iterator<Item = &'a Part>) -> Self {
        let parts = parts
            // panes stand behind the wall's face, and a tapered prism's sides do not fill its outline
            .filter(|p| !p.slot.contains("glass") && !p.kind.contains("glass") && !tapered(p))
            .map(|p| {
                let (lo, hi) = bounds(p);
                (p, lo, hi)
            })
            .collect();
        Self { parts }
    }

    /// The edges of a box part that nothing touches, one bit each in the order of `EDGES`.
    pub fn free(&self, part: &Part) -> u16 {
        let (lo, hi) = bounds(part);
        let near: Vec<&Part> = self
            .parts
            .iter()
            .filter(|(q, a, b)| !std::ptr::eq(*q, part) && (0..3).all(|k| a[k] <= hi[k] + REACH_M && b[k] >= lo[k] - REACH_M))
            .map(|(q, ..)| *q)
            .collect();
        let (s, y, w) = (ordered(part.s0, part.s1), ordered(part.y0, part.y1), ordered(part.w0, part.w1));
        let (low, high) = ([s.0, y.0, w.0], [s.1, y.1, w.1]);
        let mut free = 0u16;
        for (k, (a, b)) in EDGES.into_iter().enumerate() {
            let ((xa, ha), (xb, hb)) = (FACE[a], FACE[b]);
            let along = 3 - xa - xb;
            let touched = [(-1.0, 1.0), (1.0, -1.0), (1.0, 1.0)].into_iter().any(|(oa, ob)| {
                let mut at = [0.0; 3];
                at[xa] = if ha { high[xa] + oa * REACH_M } else { low[xa] - oa * REACH_M };
                at[xb] = if hb { high[xb] + ob * REACH_M } else { low[xb] - ob * REACH_M };
                at[along] = low[along];
                let mut end = at;
                end[along] = high[along];
                let world = |q: [f64; 3]| {
                    let (x, z) = part.basis.at(q[0], q[2]);
                    [x, q[1], z]
                };
                let (p0, p1) = (world(at), world(end));
                near.iter().any(|q| length_inside(q, p0, p1) > TOUCH_M)
            });
            if !touched {
                free |= 1 << k;
            }
        }
        free
    }
}

fn tapered(part: &Part) -> bool {
    matches!(part.shape, Shape::Prism(_)) && part.meta.get("taper").and_then(|v| v.as_f64()).is_some_and(|t| (t - 1.0).abs() > 1e-6)
}

/// How much a prism's top rises over `y1` at a place (a pitched roof's plane).
fn roof_rise(part: &Part, x: f64, z: f64) -> f64 {
    match part.meta.get("roofPlane").and_then(|p| p.as_array()) {
        Some(p) => {
            let c = |i: usize| p.get(i).and_then(|v| v.as_f64()).unwrap_or(0.0);
            c(0) * x + c(1) * z + c(2)
        }
        None => 0.0,
    }
}

/// The outline a plate, profile or prism is drawn from, and the box it fills in its own (s, y, w).
fn own_box(part: &Part) -> ([f64; 3], [f64; 3]) {
    let (mut s, mut y, mut w) = (ordered(part.s0, part.s1), ordered(part.y0, part.y1), ordered(part.w0, part.w1));
    let span = |pts: &[[f64; 2]], k: usize| pts.iter().fold((f64::MAX, f64::MIN), |m, p| (m.0.min(p[k]), m.1.max(p[k])));
    match &part.shape {
        Shape::Plate(p) => (s, y) = (span(p, 0), span(p, 1)),
        Shape::Profile(p) => (w, y) = (span(p, 0), span(p, 1)),
        _ => {}
    }
    ([s.0, y.0, w.0], [s.1, y.1, w.1])
}

/// A part's box in the world.
fn bounds(part: &Part) -> ([f64; 3], [f64; 3]) {
    let (mut lo, mut hi) = ([f64::MAX; 3], [f64::MIN; 3]);
    let mut add = |x: f64, y: f64, z: f64| {
        for (k, v) in [x, y, z].into_iter().enumerate() {
            lo[k] = lo[k].min(v);
            hi[k] = hi[k].max(v);
        }
    };
    if let Shape::Prism(pts) = &part.shape {
        for p in pts {
            add(p.x, part.y0, p.z);
            add(p.x, part.y1 + roof_rise(part, p.x, p.z), p.z);
        }
    } else {
        let (a, b) = own_box(part);
        for (s, w) in [(a[0], a[2]), (b[0], a[2]), (a[0], b[2]), (b[0], b[2])] {
            let (x, z) = part.basis.at(s, w);
            add(x, a[1], z);
            add(x, b[1], z);
        }
    }
    (lo, hi)
}

/// How much of the line from `p0` to `p1` (world) lies inside a part.
fn length_inside(part: &Part, p0: [f64; 3], p1: [f64; 3]) -> f64 {
    let length = ((p1[0] - p0[0]).powi(2) + (p1[1] - p0[1]).powi(2) + (p1[2] - p0[2]).powi(2)).sqrt();
    // the line's share between two bounds of one coordinate
    let clip = |t: &mut (f64, f64), a: f64, b: f64, lo: f64, hi: f64| {
        let d = b - a;
        if d.abs() < 1e-9 {
            if a < lo || a > hi {
                *t = (1.0, 0.0);
            }
        } else {
            let (u, v) = ordered((lo - a) / d, (hi - a) / d);
            *t = (t.0.max(u), t.1.min(v));
        }
    };
    // a drawn outline is asked every 5 cm of the share its box leaves
    let sampled = |t: (f64, f64), inside: &dyn Fn(f64) -> bool| {
        let n = (((t.1 - t.0) * length / 0.05).ceil() as usize).clamp(1, 400);
        let step = (t.1 - t.0) / n as f64;
        (0..n).filter(|&i| inside(t.0 + (i as f64 + 0.5) * step)).count() as f64 * step * length
    };
    let mix = |a: f64, b: f64, t: f64| a + (b - a) * t;
    let mut t = (0.0, 1.0);
    if let Shape::Prism(pts) = &part.shape {
        clip(&mut t, p0[1], p1[1], part.y0, f64::MAX);
        if t.1 <= t.0 {
            return 0.0;
        }
        return sampled(t, &|k| {
            let (x, y, z) = (mix(p0[0], p1[0], k), mix(p0[1], p1[1], k), mix(p0[2], p1[2], k));
            y <= part.y1 + roof_rise(part, x, z) && point_in_polygon(x, z, pts)
        });
    }
    let b = &part.basis;
    let own = |p: [f64; 3]| {
        let (x, z) = (p[0] - b.origin[0], p[2] - b.origin[1]);
        [x * b.u[0] + z * b.u[1], p[1], x * b.n[0] + z * b.n[1]]
    };
    let (q0, q1) = (own(p0), own(p1));
    let (lo, hi) = own_box(part);
    for k in 0..3 {
        clip(&mut t, q0[k], q1[k], lo[k], hi[k]);
    }
    if t.1 <= t.0 {
        return 0.0;
    }
    let outline = |pts: &[[f64; 2]], axis: usize| {
        let polygon: Vec<P2> = pts.iter().map(|p| P2 { x: p[0], z: p[1] }).collect();
        sampled(t, &|k| point_in_polygon(mix(q0[axis], q1[axis], k), mix(q0[1], q1[1], k), &polygon))
    };
    match &part.shape {
        Shape::Plate(pts) => outline(pts, 0),
        Shape::Profile(pts) => outline(pts, 2),
        _ => (t.1 - t.0) * length,
    }
}

type Polygon = Vec<[f64; 3]>;

/// The part of a convex polygon where `keep` is not negative.
fn cut(polygon: Polygon, keep: impl Fn([f64; 3]) -> f64) -> Polygon {
    let mut out: Polygon = Vec::with_capacity(polygon.len() + 1);
    let mut push = |p: [f64; 3]| {
        if out.last().is_none_or(|q| (0..3).any(|k| (p[k] - q[k]).abs() > 1e-7)) {
            out.push(p);
        }
    };
    for (i, &a) in polygon.iter().enumerate() {
        let b = polygon[(i + 1) % polygon.len()];
        let (da, db) = (keep(a), keep(b));
        if da >= -1e-9 {
            push(a);
        }
        if (da > 1e-9 && db < -1e-9) || (da < -1e-9 && db > 1e-9) {
            let t = da / (da - db);
            push([0, 1, 2].map(|k| a[k] + (b[k] - a[k]) * t));
        }
    }
    while out.len() > 1 && (0..3).all(|k| (out[0][k] - out[out.len() - 1][k]).abs() <= 1e-7) {
        out.pop();
    }
    if out.len() < 3 { vec![] } else { out }
}

/// A box with only the edges in `edges` cut by `b`, closed whichever they are: the solid that is left
/// when each such edge is planed off, faces flat, each cut shaded from the one face into the other as
/// `mesh::emit_box_beveled_geom` shades it. `(u, y, n)` has to be right-handed.
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_box(
    sink: &mut Sink,
    u: [f64; 2],
    n: [f64; 2],
    s: (f64, f64),
    y: (f64, f64),
    w: (f64, f64),
    faces: u32,
    edges: u16,
    b: f64,
    mut p: impl FnMut(f64, f64, f64) -> [f64; 3],
) {
    let (s, y, w) = (ordered(s.0, s.1), ordered(y.0, y.1), ordered(w.0, w.1));
    let (lo, hi) = ([s.0, y.0, w.0], [s.1, y.1, w.1]);
    let has = |k: usize| faces & (1 << k) != 0;
    // an edge beside a face that is not drawn stays whole, or the wall would end short of it
    let is_cut = |k: usize| edges & (1 << k) != 0 && has(EDGES[k].0) && has(EDGES[k].1);
    let between = |a: usize, c: usize| (0..12).find(|&k| EDGES[k] == (a, c) || EDGES[k] == (c, a));
    // how deep under a face a place lies
    let deep = |q: [f64; 3], f: usize| if FACE[f].1 { hi[FACE[f].0] - q[FACE[f].0] } else { q[FACE[f].0] - lo[FACE[f].0] };
    let corners: Vec<[usize; 3]> = (0..8)
        .map(|i| [i & 1, 2 + (i >> 1 & 1), 4 + (i >> 2 & 1)])
        .filter(|c| [(c[0], c[1]), (c[1], c[2]), (c[0], c[2])].into_iter().all(|(a, d)| between(a, d).is_some_and(is_cut)))
        .collect();
    let planed = |mut polygon: Polygon, skip: Option<usize>| {
        for k in (0..12).filter(|&k| Some(k) != skip && is_cut(k)) {
            polygon = cut(polygon, |q| deep(q, EDGES[k].0) + deep(q, EDGES[k].1) - b);
        }
        for c in &corners {
            polygon = cut(polygon, |q| deep(q, c[0]) + deep(q, c[1]) + deep(q, c[2]) - 2.0 * b);
        }
        polygon
    };
    // a place given by how deep it lies under three faces that meet
    let under = |at: [(usize, f64); 3]| {
        let mut q = [0.0; 3];
        for (f, d) in at {
            let (axis, high) = FACE[f];
            q[axis] = if high { hi[axis] - d } else { lo[axis] + d };
        }
        q
    };
    let normal = |f: usize| match f {
        0 => [n[0], 0.0, n[1]],
        1 => [-n[0], 0.0, -n[1]],
        2 => [u[0], 0.0, u[1]],
        3 => [-u[0], 0.0, -u[1]],
        4 => [0.0, 1.0, 0.0],
        _ => [0.0, -1.0, 0.0],
    };
    let out = |f: usize| {
        let mut v = [0.0; 3];
        v[FACE[f].0] = if FACE[f].1 { 1.0 } else { -1.0 };
        v
    };
    let mut draw = |mut polygon: Polygon, outward: [f64; 3], shade: &dyn Fn([f64; 3]) -> [f64; 3]| {
        if polygon.len() < 3 {
            return;
        }
        let mut area = [0.0; 3];
        for i in 0..polygon.len() {
            let (a, c) = (polygon[i], polygon[(i + 1) % polygon.len()]);
            for k in 0..3 {
                area[k] += a[(k + 1) % 3] * c[(k + 2) % 3] - a[(k + 2) % 3] * c[(k + 1) % 3];
            }
        }
        let turn: f64 = (0..3).map(|k| area[k] * outward[k]).sum();
        if turn.abs() < 1e-9 {
            return;
        }
        if turn < 0.0 {
            polygon.reverse();
        }
        let base = sink.positions.len() as u32;
        for &q in &polygon {
            let m = shade(q);
            sink.positions.push(p(q[0], q[1], q[2]));
            sink.normals.push([m[0] as f32, m[1] as f32, m[2] as f32]);
        }
        for i in 1..polygon.len() as u32 - 1 {
            sink.indices.extend_from_slice(&[base, base + i, base + i + 1]);
        }
    };
    let ring = |f: usize| {
        let (a, c) = ((FACE[f].0 + 1) % 3, (FACE[f].0 + 2) % 3);
        let at = |x: f64, z: f64| {
            let mut q = [0.0; 3];
            q[FACE[f].0] = if FACE[f].1 { hi[FACE[f].0] } else { lo[FACE[f].0] };
            q[a] = x;
            q[c] = z;
            q
        };
        vec![at(lo[a], lo[c]), at(hi[a], lo[c]), at(hi[a], hi[c]), at(lo[a], hi[c])]
    };
    for f in (0..6).filter(|&f| has(f)) {
        draw(planed(ring(f), None), out(f), &|_| normal(f));
    }
    for k in (0..12).filter(|&k| is_cut(k)) {
        let (f, g) = EDGES[k];
        let along = 3 - FACE[f].0 - FACE[g].0;
        let end = (0..6).find(|&e| FACE[e] == (along, false)).expect("a face at each end");
        let length = hi[along] - lo[along];
        let strip = vec![
            under([(f, 0.0), (g, b), (end, 0.0)]),
            under([(f, 0.0), (g, b), (end, length)]),
            under([(f, b), (g, 0.0), (end, length)]),
            under([(f, b), (g, 0.0), (end, 0.0)]),
        ];
        let (nf, ng) = (normal(f), normal(g));
        let (of, og) = (out(f), out(g));
        draw(planed(strip, Some(k)), [0, 1, 2].map(|i| of[i] + og[i]), &|q| if deep(q, f) < 1e-6 { nf } else { ng });
    }
    for c in &corners {
        let triangle = (0..3).map(|i| under([0, 1, 2].map(|j| (c[j], if i == j { 0.0 } else { b })))).collect();
        let o = c.map(out);
        draw(triangle, [0, 1, 2].map(|i| o[0][i] + o[1][i] + o[2][i]), &|q| normal(*c.iter().find(|&&f| deep(q, f) < 1e-6).unwrap_or(&c[0])));
    }
}

#[cfg(test)]
#[path = "free_edges_tests.rs"]
mod tests;
