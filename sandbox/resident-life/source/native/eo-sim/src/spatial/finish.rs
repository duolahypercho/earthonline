//! Thin, measured finishes above a verified walk surface. Only the supplying
//! scene knows which materials are solid floors. This index never creates
//! support where the walk callback returned an invalid height.
use anyhow::{Result, ensure};
use std::{cmp::Ordering, collections::HashMap};

type Point = [f64; 3];
type Cell = (i32, i32);

const MAX_LIFT_M: f64 = 0.035;
// Reject ramps, risers and the sides of furniture. The grade is rise/run
// of the whole plane, independent of the winding or its longest edge.
const MAX_GRADE: f64 = 0.10;
const CELL_M: f64 = 1.;
const MAX_COORD_M: f64 = 1e7;
const MAX_INPUT: usize = 262_144;
const MAX_FACE_CELLS: u64 = 16_384;
const MAX_REFERENCES: u64 = 1_048_576;
const MAX_CELL_FACES: usize = 4096;

fn valid(v: f64) -> bool {
    v.is_finite() && v.abs() <= MAX_COORD_M
}

fn cell(x: f64, z: f64) -> Cell {
    ((x / CELL_M).floor() as i32, (z / CELL_M).floor() as i32)
}

fn compare(a: &Point, b: &Point) -> Ordering {
    a[0].total_cmp(&b[0])
        .then_with(|| a[2].total_cmp(&b[2]))
        .then_with(|| a[1].total_cmp(&b[1]))
}

// Evaluate each shared edge in a canonical direction. Oppositely wound
// neighboring triangles then use opposite signs of the same computation.
fn side(a: Point, b: Point, x: f64, z: f64) -> f64 {
    let cross = |p: Point, q: Point| (q[0] - p[0]) * (z - p[2]) - (q[2] - p[2]) * (x - p[0]);
    if compare(&a, &b).is_gt() {
        -cross(b, a)
    } else {
        cross(a, b)
    }
}

#[derive(Debug)]
struct Face {
    points: [Point; 3],
    det: f64,
    min: Point,
    max: Point,
}

impl Face {
    fn new(mut points: [Point; 3]) -> Option<Self> {
        points.sort_unstable_by(compare);
        let [a, b, c] = points;
        let det = side(a, b, c[0], c[2]);
        if det.abs() <= 1e-12 {
            return None;
        }
        let dx = (b[1] - a[1]) * (c[2] - a[2]) - (c[1] - a[1]) * (b[2] - a[2]);
        let dz = (b[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (b[1] - a[1]);
        if dx.hypot(dz) > det.abs() * MAX_GRADE {
            return None;
        }
        let min = std::array::from_fn(|i| a[i].min(b[i]).min(c[i]));
        let max = std::array::from_fn(|i| a[i].max(b[i]).max(c[i]));
        Some(Self {
            points,
            det,
            min,
            max,
        })
    }

    fn height(&self, x: f64, z: f64, base: f64, limit: f64) -> Option<f64> {
        if x < self.min[0]
            || x > self.max[0]
            || z < self.min[2]
            || z > self.max[2]
            || self.max[1] <= base
            || self.min[1] > limit
        {
            return None;
        }
        let [a, b, c] = self.points;
        let sign = self.det.signum();
        let wa = sign * side(b, c, x, z);
        let wb = sign * side(c, a, x, z);
        let wc = sign * side(a, b, x, z);
        // No expanded bounds or negative barycentric tolerance: a hole
        // in the finish must expose the original support, however narrow.
        if wa < 0. || wb < 0. || wc < 0. {
            return None;
        }
        let y = a[1] + ((b[1] - a[1]) * wb + (c[1] - a[1]) * wc) / self.det.abs();
        (y > base && y <= limit).then_some(y)
    }
}

/// Immutable sparse index for one local scene. Build once on the loader,
/// then share read-only across pose evaluations.
#[derive(Debug, Default)]
pub struct Finish {
    faces: Vec<Face>,
    cells: HashMap<Cell, Vec<u32>>,
}

impl Finish {
    pub fn new(triangles: impl IntoIterator<Item = [[f64; 3]; 3]>) -> Result<Self> {
        let mut result = Self::default();
        let mut references = 0;
        for (i, triangle) in triangles.into_iter().enumerate() {
            ensure!(i < MAX_INPUT, "too many finish triangles");
            ensure!(
                triangle.iter().flatten().copied().all(valid),
                "invalid finish triangle {i}"
            );
            let Some(face) = Face::new(triangle) else {
                continue;
            };
            let (x0, z0) = cell(face.min[0], face.min[2]);
            let (x1, z1) = cell(face.max[0], face.max[2]);
            let count = (u64::from(x1.abs_diff(x0)) + 1) * (u64::from(z1.abs_diff(z0)) + 1);
            ensure!(
                count <= MAX_FACE_CELLS && references + count <= MAX_REFERENCES,
                "unbounded finish grid at triangle {i}"
            );
            references += count;
            let id = result.faces.len() as u32;
            for x in x0..=x1 {
                for z in z0..=z1 {
                    let list = result.cells.entry((x, z)).or_default();
                    ensure!(
                        list.len() < MAX_CELL_FACES,
                        "too many overlapping finish faces"
                    );
                    list.push(id);
                }
            }
            result.faces.push(face);
        }
        Ok(result)
    }

    /// Highest eligible triangle at the exact world XZ point. The upper
    /// bound is always measured from the original base, never from an
    /// earlier candidate, so stacked veneers cannot reach another storey.
    pub fn surface(&self, x: f64, z: f64, base: f64) -> f64 {
        if !valid(x) || !valid(z) || !valid(base) {
            return base;
        }
        let Some(faces) = self.cells.get(&cell(x, z)) else {
            return base;
        };
        let limit = base + MAX_LIFT_M;
        let mut top = base;
        for &id in faces {
            if let Some(y) = self.faces[id as usize].height(x, z, base, limit) {
                top = top.max(y);
            }
        }
        top
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn panel(x0: f64, x1: f64, y: f64) -> [[Point; 3]; 2] {
        let a = [x0, y, -1.];
        let b = [x1, y, -1.];
        let c = [x1, y, 1.];
        let d = [x0, y, 1.];
        [[a, b, c], [a, c, d]]
    }

    #[test]
    fn lip_and_oak_are_local_and_do_not_stack() {
        let base = 62.62835817918929;
        let oak = panel(-2., 1., base + 0.008);
        let lip = panel(0., 0.32, base + 0.020);
        let invalid = panel(0., 0.32, base + 0.040);
        let finish = Finish::new(oak.into_iter().chain(lip).chain(invalid)).unwrap();
        assert_eq!(finish.surface(-1.5, 0., base), base + 0.008);
        assert_eq!(finish.surface(0., 0., base), base + 0.020);
        assert_eq!(finish.surface(0.32, 0., base), base + 0.020);
        assert_eq!(finish.surface(0.321, 0., base), base + 0.008);
        assert_eq!(finish.surface(1.1, 0., base), base);
        assert_eq!(finish.surface(0.1, 0., base + 0.025), base + 0.040);
    }

    #[test]
    fn exact_edges_and_holes_without_extrapolation() {
        let left = panel(-1., 0., 0.008);
        let right = panel(0.000001, 1., 0.020);
        let finish = Finish::new(left.into_iter().chain(right)).unwrap();
        for z in [-1., -0.3, 0., 0.8, 1.] {
            assert_eq!(finish.surface(0., z, 0.), 0.008);
            assert_eq!(finish.surface(0.000001, z, 0.), 0.020);
            assert_eq!(finish.surface(0.0000005, z, 0.), 0.);
            assert_eq!(finish.surface(-1., z, 0.), 0.008);
        }
        assert_eq!(finish.surface(-0.5, 1.000001, 0.), 0.);
        let triangle = Finish::new([[[0., 0.02, 0.], [1., 0.02, 0.], [0., 0.02, 1.]]]).unwrap();
        assert_eq!(triangle.surface(0.5, 0.5, 0.), 0.02);
        assert_eq!(triangle.surface(0.5, 0.500001, 0.), 0.);
    }

    #[test]
    fn winding_order_and_storey_selection_are_independent() {
        let tilted = [[-1., 0.01, -1.], [1., 0.02, -1.], [-1., 0.01, 1.]];
        let upstairs = panel(-1., 1., 3.02);
        let lower = panel(-1., 1., -0.012);
        let faces = [tilted, upstairs[0], upstairs[1], lower[0], lower[1]];
        let a = Finish::new(faces).unwrap();
        let b = Finish::new(faces.into_iter().rev().map(|mut t| {
            t.reverse();
            t
        }))
        .unwrap();
        for (x, z) in [(0., -0.5), (-0.5, 0.), (-1., 1.), (1., -1.)] {
            assert_eq!(a.surface(x, z, 0.), b.surface(x, z, 0.));
            assert_eq!(a.surface(x, z, 3.), 3.02);
        }
        assert!((a.surface(0., -0.5, 0.) - 0.015).abs() < 1e-12);
        assert_eq!(a.surface(0.9, 0.9, 0.), 0.);
        assert_eq!(a.surface(0., 0., 1.), 1.);
    }

    #[test]
    fn limits_are_inclusive_and_steep_or_degenerate_faces_are_ignored() {
        let vertical = [[0., 0., 0.], [0., 0.021, 0.], [0., 0., 1.]];
        let steep = [[0., 0., 0.], [0.01, 0.03, 0.], [0., 0., 1.]];
        let flat = [[0., 0.01, 0.]; 3];
        let finish = Finish::new([vertical, steep, flat]).unwrap();
        assert_eq!(finish.surface(0.005, 0.1, 0.), 0.);
        let finish = Finish::new(
            panel(-1., 1., 0.035)
                .into_iter()
                .chain(panel(-1., 1., 0.035001)),
        )
        .unwrap();
        assert_eq!(finish.surface(0., 0., 0.), 0.035);
        assert_eq!(finish.surface(0., 0., 0.035001), 0.035001);
    }

    #[test]
    fn rejects_unbounded_input_and_preserves_invalid_base() {
        assert!(Finish::new([[[f64::NAN, 0., 0.]; 3]]).is_err());
        assert!(Finish::new([[[1e20, 0., 0.]; 3]]).is_err());
        assert!(Finish::new([[[0., 0., 0.], [300., 0., 0.], [0., 0., 300.]]]).is_err());
        assert!(
            Finish::new(std::iter::repeat_n(
                panel(0., 0.5, 0.01)[0],
                MAX_CELL_FACES + 1
            ))
            .is_err()
        );
        let finish = Finish::new(panel(-1., 1., 0.008)).unwrap();
        assert!(finish.surface(0., 0., f64::NAN).is_nan());
        assert_eq!(finish.surface(0., 0., f64::INFINITY), f64::INFINITY);
        assert_eq!(finish.surface(f64::NAN, 0., 0.), 0.);
        assert_eq!(Finish::new([]).unwrap().surface(0., 0., 2.), 2.);
    }
}
