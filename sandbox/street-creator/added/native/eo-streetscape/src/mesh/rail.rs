//! Surface rails use the same finished ground triangles as the street. An
//! inferred datum cannot describe a warped junction or the edge of a gutter.
mod seam;
use super::{material_id_for, sem_flags, SurfaceKind, TileBuilder, VertexSemantics};
use crate::geom2d::{add, bbox, bboxes_overlap, cross, dist, dot, offset_polyline, scale, sub, P2};
use std::collections::{BTreeMap, HashMap};

type Row = [P2; 5];
type Cell = (i32, i32);
type Point = [f64; 3];
type Track = (u64, Vec<P2>, Option<f64>);

// Distance from the gauge face, lift, and V across the running head,
// two flangeway cheeks and keeper. The groove always faces the track axis.
const PROFILE: [(f64, f64, f32); 5] = [
    (0.060, 0.011, 0.00),
    (0.000, 0.011, 0.50),
    (-0.007, 0.002, 0.65),
    (-0.012, 0.009, 0.80),
    (-0.034, 0.009, 1.00),
];
const CELL: f64 = 2.0;
const EDGE_EPS: f64 = 0.0005;

fn cells(bounds: (P2, P2)) -> impl Iterator<Item = Cell> {
    let index = |v: f64| (v / CELL).floor() as i32;
    let (lo, hi) = bounds;
    (index(lo[0])..=index(hi[0]))
        .flat_map(move |x| (index(lo[1])..=index(hi[1])).map(move |z| (x, z)))
}

struct Face {
    xy: [P2; 3],
    y: [f64; 3],
    road: bool,
}

impl Face {
    fn new(points: [Point; 3], road: bool) -> Option<Self> {
        let xy = points.map(|p| [p[0], p[2]]);
        let area = cross(sub(xy[1], xy[0]), sub(xy[2], xy[0]));
        if area.abs() < 1e-10 {
            return None;
        }
        Some(Self {
            xy,
            y: points.map(|p| p[1]),
            road,
        })
    }

    fn height(&self, p: P2) -> Option<f64> {
        let a = self.xy[0];
        let b = sub(self.xy[1], a);
        let c = sub(self.xy[2], a);
        let q = sub(p, a);
        let det = cross(b, c);
        let u = cross(q, c) / det;
        let v = cross(b, q) / det;
        let w = 1.0 - u - v;
        // Allow only a fraction of the 1 mm vertex weld at ground seams.
        for (weight, edge) in [(u, c), (v, b), (w, sub(b, c))] {
            if weight * det.abs() < -EDGE_EPS * dot(edge, edge).sqrt() {
                return None;
            }
        }
        Some(w * self.y[0] + u * self.y[1] + v * self.y[2])
    }
}

#[derive(Default)]
pub(super) struct Bed {
    faces: Vec<Face>,
    cells: HashMap<Cell, Vec<usize>>,
}

impl Bed {
    pub(super) fn prepare(builders: &mut BTreeMap<Cell, TileBuilder>, tracks: &[Track]) -> Self {
        let bed = Self::from_mesh(builders, tracks);
        if seam::close(builders, tracks, &bed) {
            return Self::from_mesh(builders, tracks);
        }
        bed
    }

    fn from_mesh(builders: &BTreeMap<Cell, TileBuilder>, tracks: &[Track]) -> Self {
        let mut bed = Self::default();
        // Allocate a sparse index only along the tracks, also for a full-city cook.
        for (_, pts, gauge) in tracks {
            let margin = gauge.filter(|g| g.is_finite() && *g > 0.).unwrap_or(1.435) + 0.2;
            for pair in pts.windows(2) {
                let (lo, hi) = bbox(pair);
                let pad = [margin; 2];
                for cell in cells((sub(lo, pad), add(hi, pad))) {
                    bed.cells.entry(cell).or_default();
                }
            }
        }
        for tile in builders.values() {
            for (kind, face) in tile.surface_kinds.iter().zip(tile.indices.chunks_exact(3)) {
                if matches!(
                    kind,
                    SurfaceKind::Marking | SurfaceKind::Handrail | SurfaceKind::Rail
                ) {
                    continue;
                }
                let first = face[0] as usize;
                if tile.semantics[first].flags & (sem_flags::ELEVATED | sem_flags::UNDERGROUND) != 0
                {
                    continue;
                }
                let road = matches!(
                    kind,
                    SurfaceKind::Asphalt
                        | SurfaceKind::JunctionPad
                        | SurfaceKind::Gutter
                        | SurfaceKind::BikeLane
                );
                let points =
                    std::array::from_fn(|k| tile.positions[face[k] as usize].map(f64::from));
                if let Some(face) = Face::new(points, road) {
                    bed.insert(face);
                }
            }
        }
        bed
    }

    fn insert(&mut self, face: Face) {
        let mut found = false;
        for cell in cells(bbox(&face.xy)) {
            if let Some(list) = self.cells.get_mut(&cell) {
                list.push(self.faces.len());
                found = true;
            }
        }
        if found {
            self.faces.push(face);
        }
    }

    fn road_height(&self, p: P2) -> Option<f64> {
        let cell = ((p[0] / CELL).floor() as i32, (p[1] / CELL).floor() as i32);
        self.cells
            .get(&cell)?
            .iter()
            .filter_map(|&i| {
                let face = &self.faces[i];
                face.road.then(|| face.height(p)).flatten()
            })
            .reduce(f64::max)
    }

    fn ground(&self, p: P2) -> Option<f64> {
        self.road_height(p).or_else(|| {
            // Bridge only a narrow weld seam bounded by road on BOTH sides.
            // The footprint test still rejects any intervening non-road face.
            [[0.002, 0.], [0., 0.002]].into_iter().find_map(|delta| {
                let a = self.road_height(sub(p, delta))?;
                let b = self.road_height(add(p, delta))?;
                ((a - b).abs() <= 0.010).then_some((a + b) * 0.5)
            })
        })
    }

    fn blocked(&self, a: &Row, b: &Row) -> bool {
        let strip = [a[0], a[4], b[4], b[0]];
        let tracks = bbox(&strip);
        cells(tracks)
            .filter_map(|cell| self.cells.get(&cell))
            .flatten()
            .any(|&i| {
                let face = &self.faces[i];
                !face.road
                    && bboxes_overlap(tracks, bbox(&face.xy), 0.0)
                    && overlaps(&strip, &face.xy)
            })
    }
}

// Separating axes on convex strips and ground triangles catch a thin curb
// entirely between samples. Edge contact alone does not suppress steel.
fn overlaps(strip: &[P2; 4], face: &[P2; 3]) -> bool {
    for ring in [&strip[..], &face[..]] {
        for i in 0..ring.len() {
            let dir = sub(ring[(i + 1) % ring.len()], ring[i]);
            let normal = [-dir[1], dir[0]];
            let extent = |pts: &[P2]| {
                pts.iter()
                    .map(|&p| dot(p, normal))
                    .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), v| {
                        (lo.min(v), hi.max(v))
                    })
            };
            let (a, b) = extent(strip);
            let (c, d) = extent(face);
            if b.min(d) - a.max(c) <= EDGE_EPS * dot(normal, normal).sqrt() {
                return false;
            }
        }
    }
    true
}

fn mid(a: P2, b: P2) -> P2 {
    scale(add(a, b), 0.5)
}

fn drape(bed: &Bed, a: &Row, b: &Row, tolerance: f64) -> Option<[[Point; 5]; 2]> {
    if bed.blocked(a, b) {
        return None;
    }
    let mut rows = [[[0.; 3]; 5]; 2];
    for k in 0..5 {
        let y0 = bed.ground(a[k])?;
        let y1 = bed.ground(b[k])?;
        let center = bed.ground(mid(a[k], b[k]))?;
        if (center - (y0 + y1) * 0.5).abs() > tolerance {
            return None;
        }
        rows[0][k] = [a[k][0], y0 + PROFILE[k].1, a[k][1]];
        rows[1][k] = [b[k][0], y1 + PROFILE[k].1, b[k][1]];
        if k > 0 {
            // Diagonal between adjacent profiles is also a rendered edge.
            let diagonal = mid(a[k - 1], b[k]);
            let z = (rows[0][k - 1][1] - PROFILE[k - 1].1 + y1) * 0.5;
            if (bed.ground(diagonal)? - z).abs() > tolerance {
                return None;
            }
            if bed.ground(mid(a[k - 1], a[k])).is_none()
                || bed.ground(mid(b[k - 1], b[k])).is_none()
            {
                return None;
            }
        }
    }
    Some(rows)
}

fn run(
    bed: &Bed,
    a: &Row,
    b: &Row,
    stations: [f64; 2],
    emit: &mut impl FnMut([[Point; 5]; 2], [f64; 2]),
) {
    let span = stations[1] - stations[0];
    // At a sub-centimetre step between independently triangulated road
    // patches, a continuous steel head can bridge a small height change.
    // Still require a carriageway at every sample and a clear footprint.
    let tolerance = if span <= 0.012 { 0.006 } else { 0.0015 };
    if let Some(rows) = drape(bed, a, b, tolerance) {
        emit(rows, stations);
    } else if span > 0.004 {
        // Resolve the edge of a support or a grade break without discarding
        // a whole metre. A disconnected gap remains a gap.
        let middle = std::array::from_fn(|k| mid(a[k], b[k]));
        let s = (stations[0] + stations[1]) * 0.5;
        run(bed, a, &middle, [stations[0], s], emit);
        run(bed, &middle, b, [s, stations[1]], emit);
    }
}

fn rows(points: &[P2], gauge: f64, sign: f64) -> Vec<Row> {
    let offsets = PROFILE.map(|(d, _, _)| offset_polyline(points, sign * (gauge * 0.5 + d)));
    (0..points.len())
        .map(|i| std::array::from_fn(|k| offsets[k][i]))
        .collect()
}

pub(super) fn emit(
    bed: &Bed,
    tracks: &[Track],
    hits_target: impl Fn((P2, P2), f64) -> bool,
    mut push: impl FnMut([Point; 3], [VertexSemantics; 3]),
) {
    for (id, path, gauge) in tracks {
        if !hits_target(bbox(path), 2.0) {
            continue;
        }
        let gauge = gauge.filter(|g| g.is_finite() && *g > 0.).unwrap_or(1.435);
        let points = super::subdivide_polyline_edges(path, 1.);
        let stations = crate::geom2d::arc_lengths(&points);
        for sign in [-1., 1.] {
            let rail = rows(&points, gauge, sign);
            for (i, pair) in rail.windows(2).enumerate() {
                if dist(points[i], points[i + 1]) < 0.001
                    || !hits_target(bbox(&[points[i], points[i + 1]]), gauge)
                {
                    continue;
                }
                run(
                    bed,
                    &pair[0],
                    &pair[1],
                    [stations[i], stations[i + 1]],
                    &mut |[a, b], [s0, s1]| {
                        let semantic = |s: f64, k: usize| VertexSemantics {
                            surface_kind: SurfaceKind::Rail as u8,
                            material_id: material_id_for(SurfaceKind::Rail),
                            lane_id: 0,
                            uv: [s as f32, PROFILE[k].2],
                            wheel_path_coord: -2.0,
                            stop_line_dist_m: -1.0,
                            gutter_dist_m: -1.0,
                            wear_seed: *id as u32,
                            flags: sem_flags::NO_PARK_ZONE,
                        };
                        for k in 0..4 {
                            let sa0 = semantic(s0, k);
                            let sa1 = semantic(s0, k + 1);
                            let sb0 = semantic(s1, k);
                            let sb1 = semantic(s1, k + 1);
                            push([a[k], b[k], b[k + 1]], [sa0, sb0, sb1]);
                            push([a[k], b[k + 1], a[k + 1]], [sa0, sb1, sa1]);
                        }
                    },
                );
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bed() -> Bed {
        let mut result = Bed::default();
        for cell in cells(([-4., -4.], [4., 4.])) {
            result.cells.insert(cell, Vec::new());
        }
        result
    }

    fn quad(bed: &mut Bed, x: [f64; 2], z: [f64; 2], y: [f64; 2], road: bool) {
        let a = [x[0], y[0], z[0]];
        let b = [x[0], y[0], z[1]];
        let c = [x[1], y[1], z[0]];
        let d = [x[1], y[1], z[1]];
        for triangle in [[a, b, c], [b, c, d]] {
            bed.insert(Face::new(triangle, road).unwrap());
        }
    }

    #[test]
    fn rail_drapes_over_an_actual_grade_break() {
        let mut bed = bed();
        quad(&mut bed, [0., 0.25], [-2., 2.], [0., 0.04], true);
        quad(&mut bed, [0.25, 1.], [-2., 2.], [0.04, 0.04], true);
        let line = [[0., 0.], [1., 0.]];
        for side in [-1., 1.] {
            let rail = rows(&line, 1.067, side);
            let mut length = 0.;
            run(&bed, &rail[0], &rail[1], [0., 1.], &mut |points, s| {
                length += s[1] - s[0];
                for row in points {
                    for (k, p) in row.iter().enumerate() {
                        assert!((p[1] - 0.16 * p[0].min(0.25) - PROFILE[k].1).abs() < 1e-8);
                    }
                }
            });
            assert!((length - 1.).abs() < 1e-8);
        }
    }

    #[test]
    fn rail_keeps_its_gauge_and_inner_groove_on_a_bend() {
        let path = [[0., 0.], [2., 0.], [4., 1.]];
        let a = rows(&path, 1.435, 1.);
        let b = rows(&path, 1.435, -1.);
        for segment in 0..2 {
            let dir = sub(path[segment + 1], path[segment]);
            let normal = crate::geom2d::right_normal(crate::geom2d::normalize(dir));
            for i in [segment, segment + 1] {
                assert!((dot(sub(a[i][1], b[i][1]), normal) - 1.435).abs() < 1e-8);
                assert!((dot(sub(a[i][1], a[i][2]), normal) - 0.007).abs() < 1e-8);
                assert!((dot(sub(b[i][2], b[i][1]), normal) - 0.007).abs() < 1e-8);
            }
        }
    }

    #[test]
    fn small_grade_step_does_not_cut_the_running_head() {
        let mut bed = bed();
        quad(&mut bed, [0., 0.5], [-2., 2.], [0.; 2], true);
        quad(&mut bed, [0.5, 1.], [-2., 2.], [0.008; 2], true);
        let rail = rows(&[[0., 0.], [1., 0.]], 1.435, 1.);
        let mut length = 0.;
        run(&bed, &rail[0], &rail[1], [0., 1.], &mut |_, s| {
            length += s[1] - s[0];
        });
        assert!((length - 1.).abs() < 1e-8);
    }

    #[test]
    fn rail_can_cross_a_narrow_weld_seam_only_with_two_road_edges() {
        let mut bed = bed();
        quad(&mut bed, [0., 0.499], [-2., 2.], [0.; 2], true);
        quad(&mut bed, [0.501, 1.], [-2., 2.], [0.008; 2], true);
        assert!((bed.ground([0.5, 0.]).unwrap() - 0.004).abs() < 1e-8);
        assert_eq!(bed.ground([1.001, 0.]), None);
        let rail = rows(&[[0., 0.], [1., 0.]], 1.435, 1.);
        let mut length = 0.;
        run(&bed, &rail[0], &rail[1], [0., 1.], &mut |_, s| {
            length += s[1] - s[0];
        });
        assert!((length - 1.).abs() < 1e-8);
    }

    #[test]
    fn rail_never_spans_a_curb_or_unsupported_gap() {
        let mut bed = bed();
        quad(&mut bed, [0., 0.75], [-2., 2.], [0.; 2], true);
        quad(&mut bed, [0.4, 0.42], [0.65, 0.9], [0.1; 2], false);
        let rail = rows(&[[0., 0.], [1., 0.]], 1.435, 1.);
        let mut length = 0.;
        run(&bed, &rail[0], &rail[1], [0., 1.], &mut |_, s| {
            assert!(s[1] <= 0.4 || s[0] >= 0.42);
            assert!(s[1] <= 0.75);
            length += s[1] - s[0];
        });
        assert!(length > 0.70);
    }
}
