//! Complete the narrow voids between the two drive surfaces and the existing
//! raised curb faces. A section is emitted only between two real boundaries.
use super::{Axis, ExportBuilding, GlbMeshBucket, SurfaceTag, Triangle, WalkTri};
use eo_streetscape::geom2d::{dist, intersect_segments};
use std::collections::BTreeMap;

pub(super) fn edges(
    street: &BTreeMap<SurfaceTag, GlbMeshBucket>,
    halo: &BTreeMap<SurfaceTag, GlbMeshBucket>,
) -> Vec<[[f64; 3]; 2]> {
    let mut result = Vec::new();
    for buckets in [street, halo] {
        for tag in [SurfaceTag::CurbFace, SurfaceTag::CurbFaceRed] {
            let Some(bucket) = buckets.get(&tag) else {
                continue;
            };
            for tri in bucket.indices.chunks_exact(3) {
                let points = [tri[0], tri[1], tri[2]].map(|i| {
                    let p = bucket.positions[i as usize];
                    [p[0] as f64, -(p[2] as f64), p[1] as f64]
                });
                let bottom = points.iter().map(|p| p[2]).fold(f64::INFINITY, f64::min);
                let mut top = points.into_iter().filter(|p| p[2] > bottom + 0.08);
                if let (Some(a), Some(b)) = (top.next(), top.next()) {
                    if dist([a[0], a[1]], [b[0], b[1]]) > 0.01 {
                        result.push([a, b]);
                    }
                }
            }
        }
    }
    result
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kind {
    Road,
    Walk,
    Wall,
    Other,
}

#[derive(Clone, Copy, PartialEq)]
struct Edge {
    a: [f64; 3],
    b: [f64; 3],
    kind: Kind,
}

impl Edge {
    fn at(&self, s: f64) -> [f64; 3] {
        let t = (s - self.a[0]) / (self.b[0] - self.a[0]);
        std::array::from_fn(|k| self.a[k] + t * (self.b[k] - self.a[k]))
    }

    fn contains(&self, s: f64) -> bool {
        self.a[0] <= s && s <= self.b[0]
    }
}

fn edge(axis: &Axis, a: [f64; 3], b: [f64; 3], kind: Kind) -> Option<Edge> {
    let project = |p: [f64; 3]| {
        let [s, u] = axis.project([p[0], p[1]]);
        [s, u, p[2]]
    };
    let mut a = project(a);
    let mut b = project(b);
    if a[0] > b[0] {
        std::mem::swap(&mut a, &mut b);
    }
    if b[0] - a[0] < 1e-7 || b[0] < -1.5 || a[0] > axis.length + 1.5 {
        return None;
    }
    Some(Edge { a, b, kind })
}

fn ring(axis: &Axis, vertices: &[[f64; 3]], kind: Kind) -> Vec<Edge> {
    (0..vertices.len())
        .filter_map(|i| edge(axis, vertices[i], vertices[(i + 1) % vertices.len()], kind))
        .collect()
}

// A triangle or a closed building wall ring contributes one or more occupied
// lateral intervals. Merge only after computing the intersections on each ring.
fn occupied(rings: &[Vec<Edge>], s: f64) -> Vec<[Edge; 2]> {
    let mut spans = Vec::new();
    for ring in rings {
        let mut edges = ring
            .iter()
            .filter(|e| e.contains(s))
            .copied()
            .collect::<Vec<_>>();
        edges.sort_by(|a, b| a.at(s)[1].total_cmp(&b.at(s)[1]));
        spans.extend(edges.chunks_exact(2).map(|pair| [pair[0], pair[1]]));
    }
    spans.sort_by(|a, b| a[0].at(s)[1].total_cmp(&b[0].at(s)[1]));
    let mut merged: Vec<[Edge; 2]> = Vec::new();
    for span in spans {
        if let Some(previous) = merged.last_mut() {
            let end = previous[1].at(s)[1];
            if end >= span[0].at(s)[1] - 1e-5 {
                if end < span[1].at(s)[1] {
                    previous[1] = span[1];
                }
                continue;
            }
        }
        merged.push(span);
    }
    merged
}

fn stations(axis: &Axis, rings: &[Vec<Edge>], curbs: &[Edge]) -> Vec<f64> {
    let start = -1.5;
    let end = axis.length + 1.5;
    let mut cuts = vec![start, 0., axis.length, end];
    let mut edges = rings
        .iter()
        .flatten()
        .chain(curbs)
        .filter(|e| e.a[1].min(e.b[1]) < 5. && e.a[1].max(e.b[1]) > -5.)
        .collect::<Vec<_>>();
    edges.sort_by(|a, b| a.a[0].total_cmp(&b.a[0]));
    for (i, e) in edges.iter().enumerate() {
        cuts.extend([e.a[0].clamp(start, end), e.b[0].clamp(start, end)]);
        // A change of the uppermost edge of the union is also a station.
        for f in &edges[i + 1..] {
            if f.a[0] >= e.b[0] {
                break;
            }
            if e.a[1].min(e.b[1]) > f.a[1].max(f.b[1]) || e.a[1].max(e.b[1]) < f.a[1].min(f.b[1]) {
                continue;
            }
            let xy = |p: [f64; 3]| [p[0], p[1]];
            if let Some((p, _, _)) = intersect_segments(xy(e.a), xy(e.b), xy(f.a), xy(f.b), 0.) {
                if p[0] > start && p[0] < end {
                    cuts.push(p[0]);
                }
            }
        }
    }
    cuts.sort_by(f64::total_cmp);
    cuts.dedup_by(|a, b| (*a - *b).abs() < 0.0001);
    cuts
}

fn matched_curb(curbs: &[Edge], s: f64, u: f64) -> Option<Edge> {
    curbs
        .iter()
        .filter(|e| e.contains(s) && (e.at(s)[1] - u).abs() < 0.012)
        .min_by(|a, b| (a.at(s)[1] - u).abs().total_cmp(&(b.at(s)[1] - u).abs()))
        .copied()
}

fn emit(
    axis: &Axis,
    section: &[f64],
    left: Edge,
    right: Edge,
    curb: Option<Edge>,
    output: &mut Vec<Triangle>,
) {
    let point = |e: Edge, s: f64| {
        let [_, u, z] = e.at(s);
        // Building footprints remain f64, while GLB coordinates are f32.
        // Keep the cap just outside the wall after coordinate quantization.
        let u = if e.kind == Kind::Wall {
            u - u.signum() * 0.00035
        } else {
            u
        };
        let [x, y] = axis.at(s, u);
        let z = match (e.kind, curb) {
            (Kind::Road, Some(top)) => top.at(s)[2],
            (Kind::Wall, Some(top)) => {
                let [_, offset, height] = top.at(s);
                height + (u - offset).abs() * 0.018
            }
            _ => z,
        };
        [x, y, z]
    };
    let [a, b] = [section[0], section[1]];
    let corners = [
        point(left, a),
        point(right, a),
        point(right, b),
        point(left, b),
    ];
    for tri in [
        [corners[0], corners[1], corners[2]],
        [corners[0], corners[2], corners[3]],
    ] {
        let [a, b, c] = tri.map(glam::DVec3::from_array);
        let normal = (b - a).cross(c - a);
        // A thin triangle whose edges seem level can still be a vertical
        // spike. Require the whole surface to stay below a 20% grade.
        if normal.z > 1e-7
            && normal.x.hypot(normal.y) < normal.z * 0.20
            && (a - b).length().min((b - c).length()).min((a - c).length()) >= 0.0008
        {
            output.push(tri);
        }
    }
}

pub(super) fn finish(
    axis: &Axis,
    edges: &[[[f64; 3]; 2]],
    ground: &[&WalkTri],
    buildings: &[ExportBuilding],
    origin: [f64; 3],
) -> (Vec<Triangle>, Vec<Triangle>) {
    let mut rings = Vec::new();
    for tri in ground {
        let kind = if super::road(tri.tag) {
            Kind::Road
        } else if matches!(
            tri.tag,
            SurfaceTag::Sidewalk
                | SurfaceTag::CurbTop
                | SurfaceTag::CurbTopRed
                | SurfaceTag::CurbRamp
                | SurfaceTag::DrivewayApron
        ) {
            Kind::Walk
        } else {
            Kind::Other
        };
        rings.push(ring(axis, &tri.v, kind));
    }
    for b in buildings {
        let verts = b
            .ring_game
            .iter()
            .map(|&p| {
                let [x, y] = super::super::game_xz_to_blender_xy(p, origin);
                [x, y, 0.]
            })
            .collect::<Vec<_>>();
        rings.push(ring(axis, &verts, Kind::Wall));
    }
    let curbs = edges
        .iter()
        .filter_map(|&[a, b]| edge(axis, a, b, Kind::Walk))
        .collect::<Vec<_>>();
    let cuts = stations(axis, &rings, &curbs);
    let mut pieces = Vec::<([f64; 2], Edge, Edge, Option<Edge>)>::new();
    let mut collect = |section: &[f64], left, right, curb| {
        // Many unrelated triangle edges cut the same station. Keep the
        // physical side edges intact instead of producing needle triangles.
        if let Some(previous) = pieces
            .iter_mut()
            .rev()
            .find(|p| p.1 == left && p.2 == right && p.3 == curb && p.0[1] == section[0])
        {
            previous.0[1] = section[1];
        } else {
            pieces.push(([section[0], section[1]], left, right, curb));
        }
    };
    for section in cuts.windows(2) {
        let s = (section[0] + section[1]) * 0.5;
        let spans = occupied(&rings, s);
        for slot in spans.windows(2) {
            let left = slot[0][1];
            let right = slot[1][0];
            let u0 = left.at(s)[1];
            let u1 = right.at(s)[1];
            let width = u1 - u0;
            if width < 0.003 || width > 1.2 {
                continue;
            }
            if left.kind == Kind::Road
                && right.kind == Kind::Road
                && u0.abs().max(u1.abs()) < 0.70
                && width < 0.65
                && (left.at(s)[2] - right.at(s)[2]).abs() < 0.10 * width + 0.001
            {
                collect(section, left, right, None);
            } else if u0.abs().min(u1.abs()) > axis.width * 0.8
                && u0.abs().max(u1.abs()) < axis.width * 1.5
            {
                let curb = match (left.kind, right.kind) {
                    (Kind::Road, Kind::Walk | Kind::Wall) => matched_curb(&curbs, s, u0),
                    (Kind::Walk | Kind::Wall, Kind::Road) => matched_curb(&curbs, s, u1),
                    (Kind::Walk, Kind::Wall) if width < 0.20 => Some(left),
                    (Kind::Wall, Kind::Walk) if width < 0.20 => Some(right),
                    _ => None,
                };
                if curb.is_some() {
                    collect(section, left, right, curb);
                }
            }
        }
    }
    let mut road = Vec::new();
    let mut caps = Vec::new();
    for (mut section, left, right, curb) in pieces {
        // At the end of a wall the support also meets a transverse walk.
        // Trim the station at the corner to account for world-coordinate
        // rounding in the native adapter as well as the local GLB.
        if curb.is_some() {
            for (i, s) in section.iter_mut().enumerate() {
                let u0 = left.at(*s)[1];
                let u1 = right.at(*s)[1];
                let corner = rings
                    .iter()
                    .flatten()
                    .filter(|e| e.kind == Kind::Wall)
                    .flat_map(|e| [e.a, e.b])
                    .any(|p| {
                        (p[0] - *s).abs() < 0.0001 && p[1] > u0 + 0.0001 && p[1] < u1 - 0.0001
                    });
                if corner {
                    *s += if i == 0 { 0.00025 } else { -0.00025 };
                }
            }
        }
        if section[1] - section[0] < 0.001 {
            continue;
        }
        let target = if curb.is_some() { &mut caps } else { &mut road };
        emit(axis, &section, left, right, curb, target);
    }
    (road, caps)
}
