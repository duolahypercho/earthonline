//! World-space solid footprints shared by movement and perception.
//! A sweep moves an upright cylinder continuously between two foot positions.
//! The bottom 20 mm are reserved for contact with the supporting floor.
use super::perception::Occluder;
use anyhow::{Result, ensure};
use std::collections::HashMap;

type Point = [f64; 2];
type Cell = (i64, i64);
const CELL_M: f64 = 4.;
const FLOOR_M: f64 = 0.02;
const MAX_CELLS: u64 = 4096;
const INVALID: u64 = u64::MAX;

#[derive(Clone, Copy)]
struct Bounds {
    lo: Point,
    hi: Point,
}

impl Bounds {
    fn between(a: Point, b: Point, margin: f64) -> Self {
        Self {
            lo: std::array::from_fn(|i| a[i].min(b[i]) - margin),
            hi: std::array::from_fn(|i| a[i].max(b[i]) + margin),
        }
    }

    fn overlaps(self, other: Self) -> bool {
        (0..2).all(|i| self.lo[i] <= other.hi[i] && other.lo[i] <= self.hi[i])
    }

    fn cells(self) -> Option<impl Iterator<Item = Cell>> {
        let cell = |v: f64| (v / CELL_M).floor() as i64;
        let [x0, z0] = self.lo.map(cell);
        let [x1, z1] = self.hi.map(cell);
        let width = x1.abs_diff(x0).checked_add(1)?;
        let depth = z1.abs_diff(z0).checked_add(1)?;
        if width.checked_mul(depth)? > MAX_CELLS {
            return None;
        }
        Some((x0..=x1).flat_map(move |x| (z0..=z1).map(move |z| (x, z))))
    }
}

fn xz(p: [f64; 3]) -> Point {
    [p[0], p[2]]
}

fn side(a: Point, b: Point, p: Point) -> f64 {
    (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0])
}

fn intersects(a: Point, b: Point, p: Point, q: Point) -> bool {
    let straddles = |u: f64, v: f64| (u <= 0. && v >= 0.) || (u >= 0. && v <= 0.);
    Bounds::between(a, b, 0.).overlaps(Bounds::between(p, q, 0.))
        && straddles(side(a, b, p), side(a, b, q))
        && straddles(side(p, q, a), side(p, q, b))
}

fn distance_sq(p: Point, a: Point, b: Point) -> f64 {
    let dx = b[0] - a[0];
    let dz = b[1] - a[1];
    let len = dx * dx + dz * dz;
    let t = if len == 0. {
        0.
    } else {
        (((p[0] - a[0]) * dx + (p[1] - a[1]) * dz) / len).clamp(0., 1.)
    };
    (p[0] - a[0] - t * dx).powi(2) + (p[1] - a[1] - t * dz).powi(2)
}

/// Inclusive closest approach to a filled polygon or a wall. For disjoint
/// line segments a closest pair includes at least one endpoint.
fn touches(ring: &[Point], p: Point, q: Point, radius_sq: f64) -> bool {
    let mut inside = false;
    let mut a = ring[ring.len() - 1];
    for &b in ring {
        if intersects(a, b, p, q)
            || distance_sq(p, a, b) <= radius_sq
            || distance_sq(q, a, b) <= radius_sq
            || distance_sq(a, p, q) <= radius_sq
        {
            return true;
        }
        if (a[1] > p[1]) != (b[1] > p[1])
            && p[0] < a[0] + (b[0] - a[0]) * (p[1] - a[1]) / (b[1] - a[1])
        {
            inside = !inside;
        }
        a = b;
    }
    inside
}

fn valid(v: f64) -> bool {
    // Bound intermediate products as well as input coordinates. This is
    // well outside the supported city scale and keeps all grid keys exact.
    v.is_finite() && v.abs() <= 1e12
}

fn footprint(solid: &Occluder) -> Result<Bounds> {
    let ring = &solid.ring;
    ensure!(
        solid.y.into_iter().all(valid)
            && solid.y[0] <= solid.y[1]
            && ring.len() >= 2
            && ring.iter().flatten().copied().all(valid),
        "invalid solid {}",
        solid.id
    );
    let mut bounds = Bounds::between(ring[0], ring[0], 0.);
    for p in ring {
        for i in 0..2 {
            bounds.lo[i] = bounds.lo[i].min(p[i]);
            bounds.hi[i] = bounds.hi[i].max(p[i]);
        }
    }
    ensure!(bounds.lo != bounds.hi, "point-sized solid {}", solid.id);
    // Preserve a collapsed triangle as a wall. Reject crossing polygons,
    // including a bow tie with zero signed area. Skip repeated endpoints.
    if ring.len() <= 3 {
        return Ok(bounds);
    }
    let mut vertices = ring.clone();
    vertices.dedup();
    if vertices.first() == vertices.last() {
        vertices.pop();
    }
    let n = vertices.len();
    if n > 3
        && vertices
            .iter()
            .any(|&p| side(vertices[0], vertices[1], p) != 0.)
    {
        for i in 0..n {
            for j in i + 2..n {
                if i == 0 && j == n - 1 {
                    continue;
                }
                ensure!(
                    !intersects(
                        vertices[i],
                        vertices[(i + 1) % n],
                        vertices[j],
                        vertices[(j + 1) % n]
                    ),
                    "crossing solid {}",
                    solid.id
                );
            }
        }
    }
    Ok(bounds)
}

/// Several distinct footprints may share an object ID. Keep all of them:
/// a visible portion of a fixture cannot stand in for its other walls.
#[derive(Clone)]
pub struct Solids {
    records: std::sync::Arc<[Occluder]>,
    bounds: std::sync::Arc<[Bounds]>,
    cells: std::sync::Arc<HashMap<Cell, Vec<usize>>>,
    large: std::sync::Arc<[usize]>,
}

impl Solids {
    pub fn new(solids: Vec<Occluder>) -> Result<Self> {
        let bounds = solids.iter().map(footprint).collect::<Result<Vec<_>>>()?;
        let mut cells: HashMap<Cell, Vec<usize>> = HashMap::new();
        let mut large = Vec::new();
        for (index, bounds) in bounds.iter().enumerate() {
            if let Some(keys) = bounds.cells() {
                for key in keys {
                    cells.entry(key).or_default().push(index);
                }
            } else {
                // A long wall must not allocate an unbounded grid.
                large.push(index);
            }
        }
        Ok(Self {
            records: solids.into(),
            bounds: bounds.into(),
            cells: std::sync::Arc::new(cells),
            large: large.into(),
        })
    }

    fn candidates(&self, query: Bounds) -> impl Iterator<Item = usize> + '_ {
        let keys = query.cells();
        let full = keys.is_none();
        let local = keys
            .into_iter()
            .flatten()
            .filter_map(|key| self.cells.get(&key))
            .flatten()
            .copied();
        self.large
            .iter()
            .copied()
            .filter(move |_| !full)
            .chain(local)
            .chain(0..if full { self.records.len() } else { 0 })
            .filter(move |&i| self.bounds[i].overlaps(query))
    }

    pub fn clear(&self, from: [f64; 3], to: [f64; 3], radius: f64, height: f64) -> bool {
        self.hit(from, to, radius, height).is_none()
    }

    /// Return any intersected object, not necessarily the first in travel
    /// order. Invalid measurements fail closed with the reserved diagnostic
    /// value u64::MAX. A zero radius is a valid line sweep.
    pub fn hit(&self, from: [f64; 3], to: [f64; 3], radius: f64, height: f64) -> Option<u64> {
        self.trace(from, to, radius, height, |_| true)
    }

    /// Record every obstacle affecting one edge. Nearby boxes can overlap,
    /// and one street fixture can have several physical parts.
    pub fn hits(&self, from: [f64; 3], to: [f64; 3], radius: f64, height: f64) -> Vec<u64> {
        let mut ids = Vec::new();
        if let Some(invalid) = self.trace(from, to, radius, height, |id| {
            ids.push(id);
            false
        }) {
            ids.push(invalid);
        }
        ids.sort_unstable();
        ids.dedup();
        ids
    }

    fn trace(
        &self,
        from: [f64; 3],
        to: [f64; 3],
        radius: f64,
        height: f64,
        mut stop: impl FnMut(u64) -> bool,
    ) -> Option<u64> {
        if !from.into_iter().chain(to).all(valid)
            || !valid(radius)
            || radius < 0.
            || !valid(height)
            || height <= FLOOR_M
        {
            return Some(INVALID);
        }
        let query = Bounds::between(xz(from), xz(to), radius);
        let dy = to[1] - from[1];
        let point = |t: f64| {
            std::array::from_fn(|i| {
                let axis = i * 2;
                if t == 1. {
                    return to[axis];
                }
                from[axis] + t * (to[axis] - from[axis])
            })
        };
        for i in self.candidates(query) {
            let solid = &self.records[i];
            // The cylinder overlaps only when its feet are in this band.
            // Clip time before testing XZ so a ramp cannot hit the wrong
            // end of an overhang or a wall on a different storey.
            let low = solid.y[0] - height;
            let high = solid.y[1] - FLOOR_M;
            if from[1].max(to[1]) < low || from[1].min(to[1]) > high {
                continue;
            }
            let (a, b) = if dy == 0. {
                (0., 1.)
            } else {
                let t = (low - from[1]) / dy;
                let u = (high - from[1]) / dy;
                (t.min(u).max(0.), t.max(u).min(1.))
            };
            if a <= b && touches(&solid.ring, point(a), point(b), radius * radius) && stop(solid.id)
            {
                return Some(solid.id);
            }
        }
        None
    }

    /// Exact point-to-solid distance, including vertical separation. This
    /// returns candidates for a sightline, never a claim that they are visible.
    pub fn near(&self, at: [f64; 3], radius: f64) -> Vec<&Occluder> {
        if !at.into_iter().all(valid) || !valid(radius) || radius < 0. {
            return Vec::new();
        }
        let p = xz(at);
        let mut indices: Vec<_> = self.candidates(Bounds::between(p, p, radius)).collect();
        indices.sort_unstable_by_key(|&i| (self.records[i].id, i));
        indices.dedup();
        indices
            .into_iter()
            .filter_map(|i| {
                let solid = &self.records[i];
                let dy = (solid.y[0] - at[1]).max(at[1] - solid.y[1]).max(0.);
                let remaining = radius * radius - dy * dy;
                (remaining >= 0. && touches(&solid.ring, p, p, remaining)).then_some(solid)
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn wall(id: u64, x: f64, y: [f64; 2]) -> Occluder {
        Occluder {
            id,
            ring: vec![[x, -2.], [x, 2.]],
            y,
        }
    }

    #[test]
    fn solid_sweep_catches_fast_motion_and_stationary_tangency() {
        let scene = Solids::new(vec![wall(7, -4., [0., 2.])]).unwrap();
        let a = [-60., 0., 0.];
        let b = [60., 0., 0.];
        assert_eq!(scene.hit(a, b, 0.36, 1.8), Some(7));
        assert_eq!(scene.hit(b, a, 0., 1.8), Some(7));
        let p = [-4.25, 0., 2.];
        assert!(!scene.clear(p, p, 0.25, 1.8));
        assert!(scene.clear(p, p, 0.249, 1.8));
        assert!(scene.clear([-60., 0., 3.], [60., 0., 3.], 0.36, 1.8));
        assert!(!scene.clear([-4., 0., -3.], [-4., 0., -2.], 0., 1.8));
    }

    #[test]
    fn solid_concave_notch_and_inside_are_independent_of_winding() {
        let mut ring = vec![
            [0., 0.],
            [4., 0.],
            [4., 1.],
            [1., 1.],
            [1., 4.],
            [0., 4.],
            [0., 0.],
        ];
        for _ in 0..2 {
            let scene = Solids::new(vec![Occluder {
                id: 1,
                ring: ring.clone(),
                y: [0., 1.],
            }])
            .unwrap();
            assert!(scene.clear([2., 0., 2.], [3., 0., 3.], 0.4, 1.7));
            assert!(!scene.clear([0.5, 0., 2.], [0.5, 0., 3.], 0., 1.7));
            assert!(!scene.clear([2., 0., 2.], [0.5, 0., 2.], 0., 1.7));
            assert!(scene.near([2., 0., 2.], 0.99).is_empty());
            assert_eq!(scene.near([2., 0., 2.], 1.).len(), 1);
            ring.reverse();
        }
    }

    #[test]
    fn solid_grade_clips_the_horizontal_path_and_keeps_touching_heights() {
        let scene = Solids::new(vec![wall(3, 0., [2., 3.])]).unwrap();
        assert!(scene.clear([-1., 0., 0.], [3., 4., 0.], 0., 0.5));
        assert!(!scene.clear([-2., 0., 0.], [2., 4., 0.], 0., 0.5));
        assert!(!scene.clear([0., 0., 0.], [0., 0., 0.], 0., 2.));
        assert!(!scene.clear([0., 2.98, 0.], [0., 2.98, 0.], 0., 1.));
        assert!(scene.clear([0., 2.981, 0.], [0., 2.981, 0.], 0., 1.));
        let floor = Solids::new(vec![wall(4, 0., [-0.1, 0.019])]).unwrap();
        assert!(floor.clear([-1., 0., 0.], [1., 0., 0.], 0.36, 1.8));
    }

    #[test]
    fn solid_near_deduplicates_cells_but_keeps_real_parts_and_filters_height() {
        let scene = Solids::new(vec![
            wall(9, 1., [0., 1.]),
            wall(2, 0., [0., 1.]),
            wall(9, -1., [0., 1.]),
            wall(5, 0., [4., 5.]),
            wall(7, 4., [0., 1.]),
        ])
        .unwrap();
        let ids: Vec<_> = scene.near([0., 1., 0.], 1.).iter().map(|s| s.id).collect();
        assert_eq!(ids, [2, 9, 9]);
        assert!(scene.near([0., 2., 0.], 0.9).is_empty());
        assert_eq!(scene.near([0., 2., 0.], 1.).len(), 1);
        assert_eq!(scene.near([0., 1., 0.], 1000.).len(), 5);
    }

    #[test]
    fn solid_handles_projected_walls_and_large_footprints_without_unbounded_indexing() {
        let scene = Solids::new(vec![Occluder {
            id: 12,
            ring: vec![[-1e6, 0.], [0., 0.], [1e6, 0.]],
            y: [0., 2.],
        }])
        .unwrap();
        assert!(scene.cells.is_empty());
        assert_eq!(scene.hit([50., 0., 1.], [50., 0., -1.], 0., 1.8), Some(12));
        assert_eq!(scene.near([50., 1., 0.], 0.).len(), 1);
        assert!(scene.clear([50., 0., 1.], [51., 0., 1.], 0.2, 1.8));
    }

    #[test]
    fn solid_invalid_geometry_and_queries_fail_closed() {
        for ring in [
            vec![],
            vec![[0., 0.]],
            vec![[1., 0.], [1., 0.]],
            vec![[0., 0.], [f64::NAN, 1.]],
            vec![[0., 0.], [1., 1.], [0., 1.], [1., 0.]],
        ] {
            assert!(
                Solids::new(vec![Occluder {
                    id: 1,
                    ring,
                    y: [0., 1.]
                }])
                .is_err()
            );
        }
        assert!(Solids::new(vec![wall(1, 0., [1., 0.])]).is_err());
        let empty = Solids::new(vec![]).unwrap();
        assert!(empty.clear([0.; 3], [0.; 3], 0.36, 1.8));
        assert!(!empty.clear([0.; 3], [0.; 3], -1., 1.8));
        assert!(!empty.clear([0.; 3], [0.; 3], 0.36, 0.));
        assert_eq!(empty.hit([f64::NAN; 3], [0.; 3], 0.36, 1.8), Some(u64::MAX));
        assert!(empty.near([0.; 3], f64::INFINITY).is_empty());
    }
}
