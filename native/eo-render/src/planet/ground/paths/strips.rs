//! Give surveyed, on-grade paths their own camera leaves. Their mesh is
//! the existing stitched terrain. The cooked centreline and round joins
//! use the same metric capsules as paths_query.wgsl. Never introduce a
//! second depth surface or infer a join between unrelated survey knots.
use super::{MAX_PER_CELL, MAX_SEGMENTS, Paths, SIDE, Scene, Stroke, Vec2};
use crate::planet::clusters::terrain::Strip;
use eo_data::planet::INTERVALS;
use glam::Vec4;
use serde_json::{Value, json};

const _: () = assert!(
    SIDE * SIDE <= u16::MAX as usize
        && MAX_PER_CELL <= u16::MAX as usize
        && MAX_SEGMENTS <= u16::MAX as usize
);

pub(super) struct Control {
    pub(super) way: u16,
    pub(super) segment: u16,
    pub(super) cell: u16,
    pub(super) row: u16,
}

struct Line {
    a: Vec2,
    b: Vec2,
    radius: f32,
    next: Option<Vec2>,
}

impl Paths {
    fn endpoints(&self, id: usize) -> Option<(Vec2, Vec2, f32)> {
        let c = self.controls.get(id)?;
        let at = 48 + 8 * c.cell as usize;
        let [start, count]: [u32; 2] = bytemuck::pod_read_unaligned(self.bytes.get(at..at + 8)?);
        if u32::from(c.row) >= count {
            return None;
        }
        let base = 48 + 8 * SIDE * SIDE + (start as usize + c.row as usize) * size_of::<Stroke>();
        let stroke: Stroke =
            bytemuck::pod_read_unaligned(self.bytes.get(base..base + size_of::<Stroke>())?);
        let [x, z, dx, dz] = stroke.ends;
        let [radius, _, layer, winding] = stroke.data;
        let a = Vec2::new(x, z);
        let b = a + Vec2::new(dx, dz);
        (winding == 0.
            && (0.0..=3.0).contains(&layer)
            && radius > 0.
            && a.is_finite()
            && b.is_finite()
            && a != b)
            .then_some((a, b, radius))
    }

    fn line(&self, id: usize) -> Option<Line> {
        let (a, b, radius) = self.endpoints(id)?;
        let mut next = None;
        if self.controls.get(id + 1).is_some_and(|c| {
            c.way == self.controls[id].way && c.segment == self.controls[id].segment + 1
        }) {
            let (p, q, _) = self.endpoints(id + 1)?;
            // Do not bridge dropped, malformed or disconnected control points.
            if b.distance(p) <= 0.001
                && (b - a).normalize().perp_dot((q - p).normalize()).abs() > 1e-5
            {
                next = Some(q);
            }
        }
        Some(Line { a, b, radius, next })
    }
}

fn near(p: Vec2, a: Vec2, b: Vec2, radius2: f32) -> bool {
    let d = b - a;
    let t = ((p - a).dot(d) / d.length_squared().max(1e-12)).clamp(0., 1.);
    p.distance_squared(a + d * t) <= radius2
}

// The closest pair is either a face interior, a proper edge crossing,
// or an endpoint and a segment. Checking only triangle vertices loses
// narrow strips where both controls and the entire bend fit in one face.
fn touches(face: [Vec2; 3], line: &Line) -> Option<bool> {
    let Line { a, b, radius, .. } = *line;
    let radius2 = radius * radius;
    let edges = [(face[0], face[1]), (face[1], face[2]), (face[2], face[0])];
    let winding = (face[1] - face[0]).perp_dot(face[2] - face[0]);
    if winding.abs() < 1e-9 {
        return None;
    }
    let in_disk = |p: Vec2| {
        edges
            .iter()
            .all(|&(s, t)| (t - s).perp_dot(p - s) * winding >= 0.)
            || edges.iter().any(|&(s, t)| near(p, s, t, radius2))
    };
    if in_disk(b) {
        return Some(line.next.is_some());
    }
    if in_disk(a)
        || edges.iter().any(|&(s, t)| {
            near(s, a, b, radius2)
                || ((b - a).perp_dot(s - a) * (b - a).perp_dot(t - a) < 0.
                    && (t - s).perp_dot(a - s) * (t - s).perp_dot(b - s) < 0.)
        })
    {
        return Some(false);
    }
    None
}

#[test]
fn nanite_surveyed_controls_do_not_join_unrelated_ways_or_dropped_points() {
    use super::{PathFinish, SurveyedPath};
    let site = eo_data::planet::GeoPos::new(0., 179.999, 0.).unwrap();
    let frame = eo_data::planet::LocalFrame::at(site);
    let paths = Paths::new(
        frame,
        frame,
        vec![
            SurveyedPath {
                key: 1,
                width_m: 1.,
                finish: PathFinish::Concrete,
                points: &[[-70., 0.], [0., 0.]],
            },
            SurveyedPath {
                key: 2,
                width_m: 2.,
                finish: PathFinish::Gravel,
                points: &[[0., 0.], [0., 19.], [0., 19.0001], [5., 19.], [5., 42.]],
            },
        ],
    )
    .unwrap();
    assert_eq!(paths.controls.len(), 4);
    assert!(paths.line(0).unwrap().next.is_none());
    assert!(paths.line(1).unwrap().next.is_none());
    assert_eq!(paths.line(2).unwrap().next, Some(Vec2::new(5., 42.)));
    assert_eq!(paths.controls[2].segment, 2);
    assert_eq!(paths.line(1).unwrap().radius, 1.);
}

#[test]
fn nanite_surveyed_paths_follow_capsules_and_true_turns() {
    let triangle = [Vec2::ZERO, Vec2::new(5., 0.), Vec2::new(0., 5.)];
    let mut line = Line {
        a: Vec2::new(-1., 1.),
        b: Vec2::new(8., 1.),
        radius: 0.1,
        next: Some(Vec2::new(8., 9.)),
    };
    // Crosses the whole face with neither endpoint nor a vertex inside.
    assert_eq!(touches(triangle, &line), Some(false));
    line.b = Vec2::new(1., 2.);
    assert_eq!(touches(triangle, &line), Some(true));
    assert_eq!(
        touches([triangle[0], triangle[2], triangle[1]], &line),
        Some(true)
    );
    // The stroke's bounding box overlaps but its diagonal misses the face.
    line.a = Vec2::new(2., 5.);
    line.b = Vec2::new(5., 2.);
    assert_eq!(touches(triangle, &line), None);
    line.b = Vec2::new(7., 0.);
    line.radius = 1.5;
    assert_eq!(touches(triangle, &line), Some(false));
    line.b = Vec2::new(5., 1.);
    assert_eq!(touches(triangle, &line), Some(true));
    assert_eq!(touches([Vec2::ZERO; 3], &line), None);
}

impl Scene {
    pub(in crate::planet) fn surveyed_strips(&self, cap: usize) -> Option<Vec<Strip>> {
        let surface = self.surface.as_ref()?;
        let paths = surface.paths.as_ref()?;
        if paths.controls.is_empty() || paths.controls.len() != paths.segments {
            return None;
        }
        let lines = (0..paths.controls.len())
            .map(|i| paths.line(i))
            .collect::<Option<Vec<_>>>()?;
        let axes: [[f32; 4]; 2] = bytemuck::pod_read_unaligned(paths.bytes.get(..32)?);
        let axes = axes.map(Vec4::from_array);
        // Project once per stitched vertex in the same local frame as the
        // fragment. The height correction maps each edge to a line.
        const POINTS: usize = (INTERVALS + 1) * (INTERVALS + 1);
        const INDICES: usize = INTERVALS * INTERVALS * 6;
        if !surface.terrain.is_multiple_of(POINTS)
            || surface.terrain / POINTS * INDICES != self.terrain_indices
        {
            return None;
        }
        let mut runs: Vec<Strip> = Vec::new();
        let mut candidates = Vec::new();
        for (patch, chunk) in self
            .indices
            .get(..self.terrain_indices)?
            .chunks_exact(INDICES)
            .enumerate()
        {
            let base = patch * POINTS;
            let vertices = self.vertices.get(base..base + POINTS)?;
            let heights = surface.mask.get(base..base + POINTS)?;
            // Reject the other side of the planet on the local tangent.
            if !vertices.iter().any(|v| v.pos[1].abs() < 32_768.) {
                continue;
            }
            let mut lo = Vec2::splat(f32::INFINITY);
            let mut hi = Vec2::splat(f32::NEG_INFINITY);
            let mut uv = [Vec2::ZERO; POINTS];
            for (i, v) in vertices.iter().enumerate() {
                let [x, y, z] = v.pos;
                let p = Vec4::new(x, y, z, 1.);
                let q = Vec2::new(axes[0].dot(p), axes[1].dot(p)) / (1. + heights[i] / 6371000.);
                if !q.is_finite() {
                    return None;
                }
                uv[i] = q;
                lo = lo.min(q);
                hi = hi.max(q);
            }
            candidates.clear();
            candidates.extend(lines.iter().enumerate().filter_map(|(i, l)| {
                let pad = Vec2::splat(l.radius);
                ((l.a.min(l.b) - pad).cmple(hi).all() && (l.a.max(l.b) + pad).cmpge(lo).all())
                    .then_some(i)
            }));
            if candidates.is_empty() {
                continue;
            }
            for (tri, indices) in chunk.chunks_exact(3).enumerate() {
                let mut points = [Vec2::ZERO; 3];
                let mut dry = true;
                for i in 0..3 {
                    let j = (indices[i] as usize).checked_sub(base)?;
                    points[i] = *uv.get(j)?;
                    dry &= heights[j] > super::super::DRY_M && vertices[j].pos[1].abs() < 32_768.;
                }
                if !dry {
                    continue;
                }
                let mut hit = None;
                for &id in &candidates {
                    if let Some(bend) = touches(points, &lines[id]) {
                        if hit.is_none() || bend {
                            hit = Some((id as u16, bend));
                        }
                        if bend {
                            break;
                        }
                    }
                }
                let Some((control, bend)) = hit else { continue };
                let start = (patch * INDICES + 3 * tri) as u32;
                if let Some(last) = runs.last_mut()
                    && last.indices.end == start
                    && last.control == control
                    && last.bend == bend
                {
                    last.indices.end += 3;
                } else {
                    if runs.len() == cap {
                        return None;
                    }
                    runs.push(Strip {
                        indices: start..start + 3,
                        control,
                        bend,
                    });
                }
            }
        }
        Some(runs)
    }

    pub(in crate::planet) fn curved_strip(&self, id: u16) -> Option<bool> {
        let paths = self.surface.as_ref()?.paths.as_ref()?;
        let control = paths.controls.get(id as usize)?;
        Some(paths.splines.curved(*paths.ways.get(control.way as usize)?, control.segment))
    }

    pub(in crate::planet) fn strip_source(&self, id: u16, bend: bool) -> Option<Value> {
        let paths = self.surface.as_ref()?.paths.as_ref()?;
        let i = id as usize;
        let control = paths.controls.get(i)?;
        let line = paths.line(i)?;
        if bend && line.next.is_none() {
            return None;
        }
        let way = *paths.ways.get(control.way as usize)?;
        let (segment, spline) = paths.splines.sample(way, control.segment);
        Some(json!({
            "way":way, "segment":segment, "spline":spline,
            "width_m":2.*line.radius,"bend":bend,
            "from_xz_m":line.a.to_array(),"to_xz_m":line.b.to_array(),
            "next_xz_m":line.next.map(|v|v.to_array())
        }))
    }
}
