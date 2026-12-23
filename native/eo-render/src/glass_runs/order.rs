//! The order the panes are drawn in: farthest from the eye first, so the pane in front blends last.
//!
//! A pane's key is the distance from the eye to the nearest point of its glass. A pane that covers
//! the nearest point of what is behind it is nearer than that point, so it is drawn later. A centre
//! distance does not give that for a long pane seen at an angle.
//!
//! The world box of a pane that stands at an angle to the axes reaches far in front of its glass,
//! and the box of all a hall's windows holds the whole hall. So a pane that is wide enough for it to
//! matter gets, from its triangles, a box turned about the vertical for each of its separate pieces.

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

/// The squared distance from `p` to the box.
fn to_box(p: [f32; 3], min: [f32; 3], max: [f32; 3]) -> f32 {
    (0..3).map(|k| (min[k] - p[k]).max(p[k] - max[k]).max(0.0).powi(2)).sum()
}

/// The squared distance from `eye` to the nearest point of the pane. `shape` counts only while
/// the record is the one it was made from: a written slot falls back to its world box.
pub(super) fn key(o: &GpuObject, shape: Option<&Shape>, eye: [f32; 3]) -> f32 {
    let same = |s: &&Shape| (s.of.min, s.of.max, s.of.first_index, s.of.index_count, s.of.base_vertex) == (o.min, o.max, o.first_index, o.index_count, o.base_vertex);
    let Some(shape) = shape.filter(same) else { return to_box(eye, o.min, o.max) };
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
