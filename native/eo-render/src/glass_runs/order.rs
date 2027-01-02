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
    /// Translate only the incoming ranges. The stored identity stays in
    /// final arena coordinates so a different upload cannot claim it.
    pub(super) fn uploaded(
        o: &GpuObject, base: crate::authored::ArenaBase, vertices: &[Vertex], indices: &[u32],
    ) -> Option<Self> {
        let local = GpuObject {
            first_index: o.first_index.checked_sub(base.index)?,
            base_vertex: i32::try_from(u32::try_from(o.base_vertex).ok()?.checked_sub(base.vertex)?).ok()?,
            ..*o
        };
        let mut fitted = shape(&local, vertices, indices)?;
        fitted.of = *o;
        Some(fitted)
    }

    pub(super) fn matches_upload(&self, o: &GpuObject) -> bool {
        self.of == *o
    }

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
    if !span.is_finite() || span < SMALL_M * SMALL_M || !o.index_count.is_multiple_of(3) {
        return None;
    }
    let range = indices.get(o.first_index as usize..o.first_index.checked_add(o.index_count)? as usize)?;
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
                    if !pos.into_iter().all(f32::is_finite) { return None; }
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

/// Panes farther than this keep the nearest-point order: what one draws over another there is a
/// few pixels.
pub(super) const PAINT_M: f32 = 40.0;
/// Pane pairs looked at for one order, at most (about 0.1 ms). The widest on screen go first.
pub(super) const MAX_PAIRS: u32 = 10_000;
/// Slices of the bearings.
const BINS: usize = 32;

/// What `paint` could not do, and what it cost.
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub(super) struct Unsure {
    /// Objects of several wide pieces that ask for places on both sides of a pane.
    pub(super) split: u32,
    /// Orders that would have to hold both ways (panes that cross, or go round in a ring).
    pub(super) crossed: u32,
    /// Wide panes left in the nearest-point order: their pairs did not fit in `MAX_PAIRS`.
    pub(super) left: u32,
    /// Pane pairs looked at.
    pub(super) pairs: u32,
}

/// How much of the screen, roughly: bearings by slopes.
fn area(s: &Seen) -> f32 {
    s.half * (s.high.min(10.0) - s.low.max(-10.0))
}

/// The bins a span of bearings touches.
fn bins(at: f32, half: f32) -> impl Iterator<Item = usize> {
    let per = BINS as f32 / 4.0;
    let (first, count) = if half >= 1.9 {
        (0, BINS)
    } else {
        let first = ((at - half) * per).floor() as i32;
        let last = ((at + half) * per).floor() as i32;
        (first.rem_euclid(BINS as i32) as usize, ((last - first + 1) as usize).min(BINS))
    };
    (0..count).map(move |k| (first + k) % BINS)
}

/// A pane's pieces, or its world box.
fn pieces<'a>(o: &GpuObject, shape: Option<&'a Shape>) -> std::borrow::Cow<'a, [Turned]> {
    match shape.filter(|s| s.made_from(o)) {
        Some(s) => std::borrow::Cow::Borrowed(s.pieces.as_slice()),
        None => std::borrow::Cow::Owned(vec![world(o)]),
    }
}

fn world(o: &GpuObject) -> Turned {
    Turned { cos: 1.0, sin: 0.0, min: o.min, max: o.max }
}

/// A pane as a whole: its one box, or its world box.
fn whole(o: &GpuObject, shape: Option<&Shape>) -> Turned {
    shape.filter(|s| s.made_from(o) && s.pieces.len() == 1).map_or_else(|| world(o), |s| s.pieces[0])
}

/// Whether the order of this pane can show: near enough, and in the frustum.
pub(super) fn shows(key: f32, o: &GpuObject, planes: &[[f32; 4]]) -> bool {
    key <= PAINT_M * PAINT_M && crate::draw_ranges::meets(o, planes)
}

/// The wide flat piece of a pane that covers most of the screen, with its view, plane and the
/// eye's side of it.
fn widest(all: &[Turned], eye: [f32; 3]) -> Option<(Seen, ([f32; 3], f32), f32, usize)> {
    all.iter()
        .enumerate()
        .filter_map(|(k, b)| {
            let plane @ (n, d) = plane(b)?;
            let eye_at = n[0] * eye[0] + n[1] * eye[1] + n[2] * eye[2] - d;
            (eye_at.abs() > SIDE_M).then(|| (seen(b, eye), plane, eye_at, k))
        })
        .max_by(|a, b| area(&a.0).total_cmp(&area(&b.0)))
}

/// Puts `ranked` (farthest first, keys squared distances) right by the planes of the wide flat
/// pieces, among the panes that show (`shows`). A pane only moves forward, to come before one that
/// it lies behind. `record` and `shape` are by object; `painted` gets the wide panes placed.
pub(super) fn paint<'a>(
    ranked: &mut Vec<(f32, u32)>,
    record: impl Fn(u32) -> &'a GpuObject,
    shape: impl Fn(u32) -> Option<&'a Shape>,
    eye: [f32; 3],
    planes: &[[f32; 4]],
    painted: &mut Vec<u32>,
) -> Unsure {
    painted.clear();
    let mut unsure = Unsure::default();
    let shown: Vec<u32> = (0..ranked.len() as u32).filter(|&r| shows(ranked[r as usize].0, record(ranked[r as usize].1), planes)).collect();
    let mut wide: Vec<_> = shown
        .iter()
        .filter_map(|&r| {
            let object = ranked[r as usize].1;
            widest(&pieces(record(object), shape(object)), eye).map(|w| (r, w))
        })
        .collect();
    if wide.is_empty() {
        return unsure;
    }
    wide.sort_by(|a, b| area(&b.1.0).total_cmp(&area(&a.1.0)));
    // the shown panes by the bearings their round bounds can reach
    let mut slices: [Vec<u32>; BINS] = std::array::from_fn(|_| vec![]);
    for &r in &shown {
        let o = record(ranked[r as usize].1);
        let (x, z) = (0.5 * (o.min[0] + o.max[0]) - eye[0], 0.5 * (o.min[2] + o.max[2]) - eye[2]);
        let (round, away) = (0.5 * (o.max[0] - o.min[0]).hypot(o.max[2] - o.min[2]), x.hypot(z));
        // (a bearing moves at most a quarter turn a radian, a round bound spans at most pi / 2 * r / d)
        let half = if round >= away { 2.0 } else { 1.6 * round / away };
        bins(bearing(x, z), half).for_each(|b| slices[b].push(r));
    }
    let mut views: Vec<Option<Seen>> = vec![None; ranked.len()];
    let mut met = vec![u32::MAX; ranked.len()];
    // by place: the places that must be drawn before it
    let mut before: Vec<Vec<u32>> = vec![vec![]; ranked.len()];
    for &(w, (view, plane_of, eye_at, chosen)) in &wide {
        let most: usize = bins(view.at, view.half).map(|b| slices[b].len()).sum::<usize>().min(shown.len());
        if unsure.pairs as usize + most > MAX_PAIRS as usize {
            unsure.left += 1;
            continue;
        }
        let object = ranked[w as usize].1;
        painted.push(object);
        let others = pieces(record(object), shape(object));
        let mut split = false;
        for b in bins(view.at, view.half) {
            for &x in &slices[b] {
                if x == w || std::mem::replace(&mut met[x as usize], w) == w {
                    continue;
                }
                unsure.pairs += 1;
                let other = ranked[x as usize].1;
                let body = whole(record(other), shape(other));
                let wants = side(std::slice::from_ref(&body), plane_of, eye_at);
                if wants == 0 && others.len() == 1 {
                    continue;
                }
                let seen_x = *views[x as usize].get_or_insert_with(|| seen(&body, eye));
                let wants = if covers(&view, &seen_x) { wants } else { 0 };
                match wants {
                    -1 => before[w as usize].push(x),
                    1 => before[x as usize].push(w),
                    _ => continue,
                }
                split |= others.iter().enumerate().any(|(k, p)| {
                    k != chosen
                        && plane(p).is_some_and(|(n, d)| {
                            let at = n[0] * eye[0] + n[1] * eye[1] + n[2] * eye[2] - d;
                            at.abs() > SIDE_M && side(std::slice::from_ref(&body), (n, d), at) == -wants && covers(&seen(p, eye), &seen_x)
                        })
                });
            }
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

/// (test) The pairs (wide pane, pane drawn under it) that break the rule, for the wide panes
/// `paint` placed and the panes that show.
#[cfg(test)]
pub(super) fn wrongly_after<'a>(
    ranked: &[(f32, u32)],
    record: impl Fn(u32) -> &'a GpuObject,
    shape: impl Fn(u32) -> Option<&'a Shape>,
    eye: [f32; 3],
    planes: &[[f32; 4]],
    painted: &[u32],
) -> Vec<(u32, u32)> {
    let mut wrong = vec![];
    for (place, &(_, object)) in ranked.iter().enumerate() {
        if !painted.contains(&object) {
            continue;
        }
        let Some((view, plane_of, eye_at, _)) = widest(&pieces(record(object), shape(object)), eye) else { continue };
        // drawn before the wide pane, so under it, though wholly in front of it
        for &(key, other) in &ranked[..place] {
            let body = whole(record(other), shape(other));
            if shows(key, record(other), planes) && covers(&view, &seen(&body, eye)) && side(&[body], plane_of, eye_at) == 1 {
                wrong.push((object, other));
            }
        }
    }
    wrong
}
