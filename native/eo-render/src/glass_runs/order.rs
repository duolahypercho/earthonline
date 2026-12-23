//! The order the panes are drawn in: farthest from the eye first, so the pane in front blends last.
//!
//! A pane's key is the distance from the eye to the nearest point of its glass. A pane that covers
//! the nearest point of what is behind it is nearer than that point, so it is drawn later. A centre
//! distance does not give that for a long pane seen at an angle.
//!
//! The world box of a pane that stands at an angle to the axes reaches far in front of its glass,
//! and the box of all a hall's windows holds the whole hall. So a pane that is wide enough for it to
//! matter gets, from its triangles, a box turned about the vertical for each of its separate pieces.
//!
//! A nearest point is still no painter's order: a long pane whose near end is closer than a small
//! thing before its far end would be drawn over it. So a wide flat piece also places its object by
//! its plane (`paint`): after every pane it covers on screen that lies wholly behind the plane,
//! before every one wholly in front of it.

use crate::GpuObject;
use crate::scene::Vertex;
use std::collections::HashMap;

/// A pane whose world box has a shorter diagonal keeps that box.
const SMALL_M: f32 = 0.5;
/// A pane of more separate pieces than this is boxed as one.
const PIECES: usize = 256;

/// A box turned about the vertical: along `(cos, sin)` and across it in the ground plane, and up.
#[derive(Clone, Copy, Debug)]
pub(super) struct Turned {
    cos: f32,
    sin: f32,
    min: [f32; 3],
    max: [f32; 3],
}

/// The boxes of one pane's pieces, and the record they were made from.
#[derive(Clone, Debug)]
pub(super) struct Shape {
    of: GpuObject,
    pieces: Vec<Turned>,
}

impl Shape {
    /// Whether the record still draws the geometry these boxes are of.
    fn made_from(&self, o: &GpuObject) -> bool {
        (self.of.min, self.of.max, self.of.first_index, self.of.index_count, self.of.base_vertex) == (o.min, o.max, o.first_index, o.index_count, o.base_vertex)
    }
}

/// The squared distance from `p` to the box.
fn to_box(p: [f32; 3], min: [f32; 3], max: [f32; 3]) -> f32 {
    (0..3).map(|k| (min[k] - p[k]).max(p[k] - max[k]).max(0.0).powi(2)).sum()
}

/// The squared distance from `eye` to the nearest point of the pane. `shape` counts only while
/// the record is the one it was made from: a written slot falls back to its world box.
pub(super) fn key(o: &GpuObject, shape: Option<&Shape>, eye: [f32; 3]) -> f32 {
    let Some(shape) = shape.filter(|s| s.made_from(o)) else { return to_box(eye, o.min, o.max) };
    shape.pieces.iter().fold(f32::INFINITY, |near, b| {
        let turned = [b.cos * eye[0] + b.sin * eye[2], eye[1], b.cos * eye[2] - b.sin * eye[0]];
        near.min(to_box(turned, b.min, b.max))
    })
}

/// The box of `points` turned by `(cos, sin)`.
fn boxed(points: impl Iterator<Item = [f32; 3]>, cos: f32, sin: f32) -> Turned {
    let mut b = Turned { cos, sin, min: [f32::INFINITY; 3], max: [f32::NEG_INFINITY; 3] };
    for p in points {
        let q = [cos * p[0] + sin * p[2], p[1], cos * p[2] - sin * p[0]];
        for k in 0..3 {
            b.min[k] = b.min[k].min(q[k]);
            b.max[k] = b.max[k].max(q[k]);
        }
    }
    b
}

/// The smaller of the piece's world box and its box along its largest triangle's face.
fn fit(corners: &[[[f32; 3]; 3]]) -> Turned {
    let mut best = (0.0f32, [1.0f32, 0.0]);
    for [a, b, c] in corners {
        let (u, v) = (glam::Vec3::from(*b) - glam::Vec3::from(*a), glam::Vec3::from(*c) - glam::Vec3::from(*a));
        let n = u.cross(v);
        let flat = n.x.hypot(n.z);
        if flat > best.0 {
            best = (flat, [n.x / flat, n.z / flat]);
        }
    }
    let points = || corners.iter().flatten().copied();
    let (world, turned) = (boxed(points(), 1.0, 0.0), boxed(points(), best.1[0], best.1[1]));
    let ground = |b: &Turned| (b.max[0] - b.min[0] + 0.01) * (b.max[2] - b.min[2] + 0.01);
    if ground(&turned) < ground(&world) { turned } else { world }
}

fn find(parent: &mut [u32], mut a: u32) -> u32 {
    while parent[a as usize] != a {
        parent[a as usize] = parent[parent[a as usize] as usize];
        a = parent[a as usize];
    }
    a
}

/// The boxes of `o`'s pieces (triangles that share a corner's place); none for a small pane, or
/// where its triangles are not in these arrays.
pub(super) fn shape(o: &GpuObject, vertices: &[Vertex], indices: &[u32]) -> Option<Shape> {
    let span: f32 = (0..3).map(|k| (o.max[k] - o.min[k]).powi(2)).sum();
    if span < SMALL_M * SMALL_M {
        return None;
    }
    let range = indices.get(o.first_index as usize..(o.first_index + o.index_count) as usize)?;
    // the corners' places, welded to a millimetre
    let (mut by_index, mut by_place, mut places, mut parent) = (HashMap::new(), HashMap::new(), vec![], vec![]);
    let mut triangles = Vec::with_capacity(range.len() / 3);
    for t in range.chunks_exact(3) {
        let mut ids = [0u32; 3];
        for (id, &i) in ids.iter_mut().zip(t) {
            *id = match by_index.get(&i) {
                Some(&id) => id,
                None => {
                    let pos = vertices.get(usize::try_from(i64::from(o.base_vertex) + i64::from(i)).ok()?)?.pos;
                    let new = places.len() as u32;
                    let id = *by_place.entry(pos.map(|c| (c * 1000.0).round() as i64)).or_insert(new);
                    if id == new {
                        places.push(pos);
                        parent.push(new);
                    }
                    by_index.insert(i, id);
                    id
                }
            };
        }
        for other in [ids[1], ids[2]] {
            let (a, b) = (find(&mut parent, ids[0]), find(&mut parent, other));
            parent[a as usize] = b;
        }
        triangles.push(ids);
    }
    let mut pieces: HashMap<u32, Vec<[[f32; 3]; 3]>> = HashMap::new();
    for ids in &triangles {
        pieces.entry(find(&mut parent, ids[0])).or_default().push(ids.map(|i| places[i as usize]));
    }
    let pieces = if pieces.len() > PIECES {
        vec![fit(&pieces.into_values().flatten().collect::<Vec<_>>())]
    } else {
        pieces.into_values().map(|corners| fit(&corners)).collect()
    };
    (!triangles.is_empty()).then_some(Shape { of: *o, pieces })
}

/// A piece is wide from this length, and flat up to this thickness.
const WIDE_M: f32 = 0.8;
const FLAT_M: f32 = 0.15;
/// How far from a plane counts as on a side of it.
const SIDE_M: f32 = 0.01;

/// What a box covers as seen from the eye: a span of bearings and of slopes (height by ground
/// distance). No trigonometry, and no smaller than the truth.
#[derive(Clone, Copy)]
struct Seen {
    at: f32,
    half: f32,
    low: f32,
    high: f32,
}

/// A bearing in quarter turns, 0..4: grows with the angle, without the angle's cost.
fn bearing(x: f32, z: f32) -> f32 {
    let p = x / (x.abs() + z.abs()).max(1e-9);
    if z >= 0.0 { 1.0 - p } else { 3.0 + p }
}

/// `b` from -2 to 2 quarter turns off `a`.
fn turn(a: f32, b: f32) -> f32 {
    (b - a + 6.0).rem_euclid(4.0) - 2.0
}

/// The box's corners on the ground, in the world.
fn corners(b: &Turned) -> [[f32; 2]; 4] {
    [(b.min[0], b.min[2]), (b.max[0], b.min[2]), (b.min[0], b.max[2]), (b.max[0], b.max[2])].map(|(u, w)| [b.cos * u - b.sin * w, b.sin * u + b.cos * w])
}

fn seen(b: &Turned, eye: [f32; 3]) -> Seen {
    let turned = [b.cos * eye[0] + b.sin * eye[2], b.cos * eye[2] - b.sin * eye[0]];
    let near = (b.min[0] - turned[0]).max(turned[0] - b.max[0]).max(0.0).hypot((b.min[2] - turned[1]).max(turned[1] - b.max[2]).max(0.0));
    if near < 0.05 {
        return Seen { at: 0.0, half: 4.0, low: f32::NEG_INFINITY, high: f32::INFINITY };
    }
    let c = corners(b);
    let first = bearing(c[0][0] - eye[0], c[0][1] - eye[2]);
    let (mut from, mut to, mut far) = (0.0f32, 0.0f32, 0.0f32);
    for [x, z] in c {
        let (dx, dz) = (x - eye[0], z - eye[2]);
        let d = turn(first, bearing(dx, dz));
        (from, to, far) = (from.min(d), to.max(d), far.max(dx.hypot(dz)));
    }
    let (down, up) = (b.min[1] - eye[1], b.max[1] - eye[1]);
    let slope = |h: f32, steep: bool| h / if steep { near } else { far.max(near) };
    Seen { at: (first + 0.5 * (from + to)).rem_euclid(4.0), half: 0.5 * (to - from), low: slope(down, down < 0.0), high: slope(up, up > 0.0) }
}

fn covers(a: &Seen, b: &Seen) -> bool {
    turn(a.at, b.at).abs() <= a.half + b.half && a.low <= b.high && b.low <= a.high
}

/// The plane of a wide flat box, `n . p = d`; None for any other box.
fn plane(b: &Turned) -> Option<([f32; 3], f32)> {
    let size = [0, 1, 2].map(|k| b.max[k] - b.min[k]);
    let mid = |k: usize| 0.5 * (b.min[k] + b.max[k]);
    let (along, across) = ([b.cos, 0.0, b.sin], [-b.sin, 0.0, b.cos]);
    if size[0] <= FLAT_M && size[2] >= WIDE_M && size[1] >= FLAT_M {
        Some((along, mid(0)))
    } else if size[2] <= FLAT_M && size[0] >= WIDE_M && size[1] >= FLAT_M {
        Some((across, mid(2)))
    } else if size[1] <= FLAT_M && size[0] >= WIDE_M && size[2] >= WIDE_M {
        Some(([0.0, 1.0, 0.0], mid(1)))
    } else {
        None
    }
}

/// Which side of the plane all of `boxes` lies on: 1 the eye's, -1 the other, 0 neither.
fn side(boxes: &[Turned], (n, d): ([f32; 3], f32), eye_at: f32) -> i32 {
    let (mut low, mut high) = (f32::INFINITY, f32::NEG_INFINITY);
    for b in boxes {
        for [x, z] in corners(b) {
            for y in [b.min[1], b.max[1]] {
                let v = n[0] * x + n[1] * y + n[2] * z - d;
                (low, high) = (low.min(v), high.max(v));
            }
        }
    }
    let sign = eye_at.signum();
    let (low, high) = if sign > 0.0 { (low, high) } else { (-high, -low) };
    if low > SIDE_M {
        1
    } else if high < -SIDE_M {
        -1
    } else {
        0
    }
}

/// What `paint` could not do.
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub(super) struct Unsure {
    /// Objects of several wide pieces that ask for places on both sides of a pane.
    pub(super) split: u32,
    /// Orders that would have to hold both ways (panes that cross, or go round in a ring).
    pub(super) crossed: u32,
}

/// Puts `ranked` (farthest first) right by the planes of the wide flat pieces. A pane only moves
/// forward, to come before one that it lies behind. `record` and `shape` are by object.
pub(super) fn paint<'a>(ranked: &mut Vec<(f32, u32)>, record: impl Fn(u32) -> &'a GpuObject, shape: impl Fn(u32) -> Option<&'a Shape>, eye: [f32; 3]) -> Unsure {
    let boxes: Vec<std::borrow::Cow<'a, [Turned]>> = ranked
        .iter()
        .map(|&(_, object)| {
            let o = record(object);
            match shape(object).filter(|s| s.made_from(o)) {
                Some(s) => std::borrow::Cow::Borrowed(s.pieces.as_slice()),
                None => std::borrow::Cow::Owned(vec![Turned { cos: 1.0, sin: 0.0, min: o.min, max: o.max }]),
            }
        })
        .collect();
    let mut unsure = Unsure::default();
    if !boxes.iter().any(|b| b.iter().any(|b| plane(b).is_some())) {
        return unsure;
    }
    // each pane as a whole: its world box, or its one turned box
    let whole: Vec<Turned> = ranked.iter().zip(&boxes).map(|(&(_, object), b)| {
        let o = record(object);
        if b.len() == 1 { b[0] } else { Turned { cos: 1.0, sin: 0.0, min: o.min, max: o.max } }
    }).collect();
    let views: Vec<Seen> = whole.iter().map(|b| seen(b, eye)).collect();
    // by place: the places that must be drawn before it
    let mut before: Vec<Vec<u32>> = vec![vec![]; ranked.len()];
    for (w, pieces) in boxes.iter().enumerate() {
        // the wide flat pieces, the one that covers most of the screen first
        let mut wide: Vec<(Seen, ([f32; 3], f32), f32)> = pieces
            .iter()
            .filter_map(|b| {
                let plane @ (n, d) = plane(b)?;
                let eye_at = n[0] * eye[0] + n[1] * eye[1] + n[2] * eye[2] - d;
                (eye_at.abs() > SIDE_M).then(|| (seen(b, eye), plane, eye_at))
            })
            .collect();
        let area = |s: &Seen| s.half * (s.high.min(10.0) - s.low.max(-10.0));
        let Some(most) = (0..wide.len()).max_by(|&a, &b| area(&wide[a].0).total_cmp(&area(&wide[b].0))) else { continue };
        wide.swap(0, most);
        let mut split = false;
        for x in 0..ranked.len() {
            if x == w {
                continue;
            }
            let at = |(view, plane, eye_at): &(Seen, ([f32; 3], f32), f32)| if covers(view, &views[x]) { side(std::slice::from_ref(&whole[x]), *plane, *eye_at) } else { 0 };
            let wants = at(&wide[0]);
            match wants {
                -1 => before[w].push(x as u32),
                1 => before[x].push(w as u32),
                _ => {}
            }
            split |= wants != 0 && wide[1..].iter().any(|p| at(p) == -wants);
        }
        unsure.split += u32::from(split);
    }
    // farthest first still, and whatever a pane must follow comes just before it
    let mut state = vec![0u8; ranked.len()]; // 0 not yet, 1 waiting for what comes before, 2 placed
    let mut placed = Vec::with_capacity(ranked.len());
    let mut waiting: Vec<(usize, usize)> = vec![];
    for start in 0..ranked.len() {
        if state[start] != 0 {
            continue;
        }
        state[start] = 1;
        waiting.push((start, 0));
        while let Some(&mut (place, ref mut next)) = waiting.last_mut() {
            match before[place].get(*next) {
                Some(&p) => {
                    *next += 1;
                    match state[p as usize] {
                        0 => {
                            state[p as usize] = 1;
                            waiting.push((p as usize, 0));
                        }
                        1 => unsure.crossed += 1,
                        _ => {}
                    }
                }
                None => {
                    state[place] = 2;
                    placed.push(ranked[place]);
                    waiting.pop();
                }
            }
        }
    }
    *ranked = placed;
    unsure
}

/// (test) The pairs of places (wide pane, later pane) that break the rule, each wide pane judged
/// by its largest piece on screen as `paint` does.
#[cfg(test)]
pub(super) fn wrongly_after<'a>(ranked: &[(f32, u32)], record: impl Fn(u32) -> &'a GpuObject, shape: impl Fn(u32) -> Option<&'a Shape>, eye: [f32; 3]) -> Vec<(u32, u32)> {
    let boxes = |object: u32| {
        let o = record(object);
        shape(object).filter(|s| s.made_from(o)).map_or_else(|| vec![Turned { cos: 1.0, sin: 0.0, min: o.min, max: o.max }], |s| s.pieces.clone())
    };
    let mut wrong = vec![];
    for (place, &(_, object)) in ranked.iter().enumerate() {
        let area = |b: &Turned| {
            let s = seen(b, eye);
            s.half * (s.high.min(10.0) - s.low.max(-10.0))
        };
        let Some(piece) = boxes(object).into_iter().filter(|b| plane(b).is_some()).max_by(|a, b| area(a).total_cmp(&area(b))) else { continue };
        let (n, d) = plane(&piece).unwrap();
        let eye_at = n[0] * eye[0] + n[1] * eye[1] + n[2] * eye[2] - d;
        // drawn before the wide pane, so under it, though wholly in front of it
        for &(_, other) in &ranked[..place] {
            let o = record(other);
            let all = boxes(other);
            let whole = if all.len() == 1 { all[0] } else { Turned { cos: 1.0, sin: 0.0, min: o.min, max: o.max } };
            if eye_at.abs() > SIDE_M && covers(&seen(&piece, eye), &seen(&whole, eye)) && side(&[whole], (n, d), eye_at) == 1 {
                wrong.push((object, other));
            }
        }
    }
    wrong
}
