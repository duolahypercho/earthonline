//! Measured first-level support for the local navigator. The renderer publishes
//! the fitted entry and floor faces; an app adapter can supply street queries
//! instead of the recorded grid. No rendering dependency in eo-sim.
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use std::{fs, path::Path, sync::Arc};

type Xz = [f64; 2];
type Point = [f64; 3];
const EPS: f64 = 1e-8;
// Player capsule maximum step. A discontinuity larger than this is not a slope.
const STEP_M: f64 = 0.30;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub enum Kind {
    CurbTop,
    Sidewalk,
    Ramp,
    Threshold,
    Room,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
pub struct Support {
    pub y: f64,
    /// Zero outside and on the landing. Room index plus one inside.
    pub zone: u32,
    pub kind: Kind,
}

#[derive(Clone, Copy, Debug)]
pub struct Pavement {
    pub y: f64,
    pub kind: Kind,
    pub occupied: bool,
}

impl Pavement {
    /// eo-street Layer, not a traffic classification. A road, marking, curb
    /// face, verge or uncovered terrain cannot supply a pedestrian floor.
    pub fn from_layer(y: f64, layer: u8, occupied: bool) -> Option<Self> {
        let kind = match layer {
            2 => Kind::CurbTop,
            3 => Kind::Sidewalk,
            4 => Kind::Ramp,
            _ => return None,
        };
        y.is_finite().then_some(Self { y, kind, occupied })
    }

    fn support(self) -> Option<Support> {
        (!self.occupied
            && self.y.is_finite()
            && matches!(self.kind, Kind::CurbTop | Kind::Sidewalk | Kind::Ramp))
        .then_some(Support {
            y: self.y,
            zone: 0,
            kind: self.kind,
        })
    }
}

/// Exact inputs shared by the recorded survey and live native adapters.
#[derive(Clone, Debug, Deserialize)]
pub struct Site {
    pub floor: f64,
    pub sill: f64,
    pub normal: Xz,
    pub ring: Vec<Xz>,
    pub opening: Opening,
    pub rooms: Vec<Room>,
    pub walk: Vec<[Point; 3]>,
}

#[derive(Clone, Debug, Deserialize)]
pub struct Opening {
    pub mid: Xz,
    pub mouth: Xz,
    pub half: Point,
    pub orientation: f64,
}

#[derive(Clone, Debug, Deserialize)]
pub struct Room {
    pub id: String,
    pub rects: Vec<[Point; 4]>,
}

#[derive(Deserialize)]
struct Metadata {
    min: Xz,
    n: usize,
    step: f64,
    counts: [usize; 10],
    file: String,
}

struct Grid {
    min: Xz,
    n: usize,
    step: f64,
    cells: Vec<Option<Support>>,
}

fn finite(v: f64) -> bool {
    v.is_finite() && v.abs() <= 1e12
}

impl Grid {
    fn read(meta: Metadata, data: &[u8]) -> Result<Self> {
        let Metadata {
            min,
            n,
            step,
            counts,
            file,
        } = meta;
        ensure!(
            file == "surface.bin"
                && n >= 2
                && step > 0.
                && finite(step)
                && min.into_iter().all(finite)
                && min
                    .into_iter()
                    .all(|m| finite(m + step * (n - 1) as f64) && m + step > m),
            "invalid pavement grid"
        );
        let samples = n.checked_mul(n).context("pavement grid overflow")?;
        ensure!(
            samples.checked_mul(5) == Some(data.len()),
            "wrong surface.bin length"
        );
        let mut found = [0usize; 10];
        let mut cells = Vec::with_capacity(samples);
        for row in data.chunks_exact(5) {
            let y = f32::from_le_bytes(row[..4].try_into().unwrap()) as f64;
            let flags = row[4];
            let layer = flags & 15;
            let occupied = flags & 16 != 0;
            ensure!(
                finite(y) && flags & !31 == 0 && layer <= 8,
                "invalid surface sample"
            );
            found[if occupied { 9 } else { layer as usize }] += 1;
            cells.push(Pavement::from_layer(y, layer, occupied).and_then(Pavement::support));
        }
        ensure!(found == counts, "surface grid counts changed");
        Ok(Self {
            min,
            n,
            step,
            cells,
        })
    }

    fn sample(&self, p: Xz) -> Option<Support> {
        let axis = |k: usize| {
            let v = (p[k] - self.min[k]) / self.step;
            let v = if (v - v.round()).abs() < EPS {
                v.round()
            } else {
                v
            };
            if !(0. ..=(self.n - 1) as f64).contains(&v) {
                return None;
            }
            let i = (v.floor() as usize).min(self.n - 2);
            Some((i, v - i as f64))
        };
        let (x, u) = axis(0)?;
        let (z, v) = axis(1)?;
        let base = z * self.n + x;
        let corners = [
            (base, (1. - u) * (1. - v)),
            (base + 1, u * (1. - v)),
            (base + self.n, (1. - u) * v),
            (base + self.n + 1, u * v),
        ];
        let mut best = None;
        let mut lo = f64::INFINITY;
        let mut hi = f64::NEG_INFINITY;
        let mut y = 0.;
        for (index, weight) in corners {
            if weight == 0. {
                continue;
            }
            let cell = self.cells[index]?;
            lo = lo.min(cell.y);
            hi = hi.max(cell.y);
            y += cell.y * weight;
            if best.is_none_or(|(w, _)| weight > w) {
                best = Some((weight, cell.kind));
            }
        }
        if hi - lo > STEP_M {
            return None;
        }
        Some(Support {
            kind: best?.1,
            y,
            zone: 0,
        })
    }
}

type Query = dyn Fn(f64, f64) -> Option<Pavement> + Send + Sync;
enum Exterior {
    Grid(Grid),
    Live(Arc<Query>),
}

fn xz(p: Point) -> Xz {
    [p[0], p[2]]
}
fn sub(a: Xz, b: Xz) -> Xz {
    [a[0] - b[0], a[1] - b[1]]
}
fn dot(a: Xz, b: Xz) -> f64 {
    a[0] * b[0] + a[1] * b[1]
}
fn cross(a: Xz, b: Xz) -> f64 {
    a[0] * b[1] - a[1] * b[0]
}

struct Bounds {
    lo: Xz,
    hi: Xz,
}
impl Bounds {
    fn of(points: &[Xz]) -> Self {
        let mut lo = [f64::INFINITY; 2];
        let mut hi = [f64::NEG_INFINITY; 2];
        for p in points {
            for i in 0..2 {
                lo[i] = lo[i].min(p[i]);
                hi[i] = hi[i].max(p[i]);
            }
        }
        Self { lo, hi }
    }
    fn contains(&self, p: Xz) -> bool {
        (0..2).all(|i| p[i] >= self.lo[i] - EPS && p[i] <= self.hi[i] + EPS)
    }
}

fn inside(ring: &[Xz], p: Xz) -> bool {
    let mut odd = false;
    let mut a = ring[ring.len() - 1];
    for &b in ring {
        let edge = sub(b, a);
        let q = sub(p, a);
        let len = dot(edge, edge);
        if len > 0.
            && cross(edge, q).abs() <= EPS * len.sqrt()
            && dot(edge, q) >= -EPS
            && dot(edge, q) <= len + EPS
        {
            return true;
        }
        if (a[1] > p[1]) != (b[1] > p[1]) && p[0] < a[0] + edge[0] * q[1] / edge[1] {
            odd = !odd;
        }
        a = b;
    }
    odd
}

struct Face {
    bounds: Bounds,
    a: Point,
    u: Xz,
    v: Xz,
    det: f64,
    rise: Xz,
}
impl Face {
    fn new([a, b, c]: [Point; 3]) -> Option<Self> {
        let u = sub(xz(b), xz(a));
        let v = sub(xz(c), xz(a));
        let det = cross(u, v);
        (det.abs() > 1e-12).then(|| Self {
            bounds: Bounds::of(&[xz(a), xz(b), xz(c)]),
            a,
            u,
            v,
            det,
            rise: [b[1] - a[1], c[1] - a[1]],
        })
    }
    fn height(&self, p: Xz) -> Option<f64> {
        if !self.bounds.contains(p) {
            return None;
        }
        let q = sub(p, xz(self.a));
        let u = cross(q, self.v) / self.det;
        let v = cross(self.u, q) / self.det;
        (u >= -EPS && v >= -EPS && u + v <= 1. + EPS).then(|| self.a[1] + dot(self.rise, [u, v]))
    }
}

pub struct Ground {
    exterior: Exterior,
    site: Site,
    footprint: Bounds,
    floor: Vec<Face>,
    rooms: Vec<(u32, [Xz; 4])>,
    tangent: Xz,
    mouth_depth: f64,
}

impl Ground {
    pub fn load(dir: &Path) -> Result<Self> {
        let site: Site = serde_json::from_slice(&fs::read(dir.join("site.json"))?)?;
        let meta: Metadata = serde_json::from_slice(&fs::read(dir.join("surface.json"))?)?;
        let grid = Grid::read(meta, &fs::read(dir.join("surface.bin"))?)?;
        Self::build(site, Exterior::Grid(grid))
    }

    pub fn from_live(
        site: Site,
        pavement: impl Fn(f64, f64) -> Option<Pavement> + Send + Sync + 'static,
    ) -> Result<Self> {
        Self::build(site, Exterior::Live(Arc::new(pavement)))
    }

    fn build(site: Site, exterior: Exterior) -> Result<Self> {
        let opening = &site.opening;
        ensure!(
            finite(site.floor)
                && finite(site.sill)
                && (site.floor - site.sill).abs() <= STEP_M
                && site.normal.into_iter().all(finite)
                && (dot(site.normal, site.normal) - 1.).abs() < 1e-6
                && opening.mid.into_iter().chain(opening.mouth).all(finite)
                && opening.half.into_iter().all(|v| finite(v) && v > 0.)
                && finite(opening.orientation),
            "invalid entrance"
        );
        let (s, c) = opening.orientation.sin_cos();
        let tangent = [c, -s];
        let mouth_depth = dot(sub(opening.mouth, opening.mid), site.normal);
        ensure!(
            dot(tangent, site.normal).abs() < 1e-6 && mouth_depth >= -EPS,
            "misaligned entrance"
        );
        ensure!(
            site.ring.len() >= 3
                && site.ring.iter().flatten().copied().all(finite)
                && site.walk.iter().flatten().flatten().copied().all(finite),
            "invalid fitted floor"
        );
        let footprint = Bounds::of(&site.ring);
        let mut rooms = Vec::new();
        let mut ids = std::collections::BTreeSet::new();
        for (i, room) in site.rooms.iter().enumerate() {
            ensure!(
                !room.id.is_empty() && ids.insert(&room.id) && !room.rects.is_empty(),
                "missing or repeated room"
            );
            let zone = u32::try_from(i + 1)?;
            for &corners in &room.rects {
                ensure!(
                    corners.iter().flatten().copied().all(finite)
                        && corners.iter().all(|p| (p[1] - site.floor).abs() < 1e-6),
                    "room {} at wrong floor",
                    room.id
                );
                let points = corners.map(xz);
                let u = sub(points[1], points[0]);
                let v = sub(points[3], points[0]);
                let opposite = sub(points[2], points[1]);
                ensure!(
                    cross(u, v).abs() > 1e-10
                        && dot(u, v).abs() < 1e-6
                        && sub(opposite, v).into_iter().all(|w| w.abs() < 1e-6),
                    "invalid room rectangle {}",
                    room.id
                );
                rooms.push((zone, points));
            }
        }
        // A single first-level site is not a stack of floors. Retain the
        // entrance's actual walk triangles, including tilted ramp surfaces.
        let floor: Vec<_> = site
            .walk
            .iter()
            .copied()
            .filter(|tri| {
                tri.iter()
                    .all(|p| (p[1] - site.floor).abs() <= STEP_M + EPS)
            })
            .filter_map(Face::new)
            .collect();
        ensure!(
            !rooms.is_empty() && !floor.is_empty(),
            "no surveyed first floor"
        );
        Ok(Self {
            exterior,
            site,
            footprint,
            floor,
            rooms,
            tangent,
            mouth_depth,
        })
    }

    fn walk_height(&self, p: Xz) -> Option<f64> {
        self.floor
            .iter()
            .filter_map(|f| f.height(p))
            .max_by(f64::total_cmp)
    }

    fn exterior(&self, p: Xz) -> Option<Support> {
        match &self.exterior {
            Exterior::Grid(grid) => grid.sample(p),
            Exterior::Live(query) => query(p[0], p[1])?.support(),
        }
    }

    /// Query each shoe vertex directly. Grid values interpolate only among
    /// valid corners; room and threshold heights come from the true faces.
    pub fn sample(&self, x: f64, z: f64) -> Option<Support> {
        if !finite(x) || !finite(z) {
            return None;
        }
        let p = [x, z];
        let delta = sub(p, self.site.opening.mid);
        let depth = dot(delta, self.site.normal);
        let lateral = dot(delta, self.tangent).abs();
        let in_ring = self.footprint.contains(p) && inside(&self.site.ring, p);
        let opening = lateral <= self.site.opening.half[0] + EPS;
        if in_ring && depth < -EPS {
            let zone = self.rooms.iter().find(|(_, r)| inside(r, p))?.0;
            return Some(Support {
                y: self.walk_height(p)?,
                zone,
                kind: Kind::Room,
            });
        }
        if opening && depth >= -EPS {
            // At the leaf itself, the room side starts only behind the
            // plane. Sill is a wall extent, not an invented horizontal floor.
            if let Some(y) = self.walk_height(p) {
                if in_ring && depth > self.mouth_depth + EPS {
                    return None;
                }
                return Some(Support {
                    y,
                    zone: 0,
                    kind: Kind::Threshold,
                });
            }
        }
        if in_ring {
            return None;
        }
        self.exterior(p)
    }

    /// Check a shoe/body disc with center, perimeter, and an intermediate
    /// ring for wider bodies. This is support sampling, not a wall sweep;
    /// static and moving collision shapes are checked separately.
    pub fn on_foot(&self, x: f64, z: f64, radius: f64) -> Option<Support> {
        if !radius.is_finite() || !(0. ..=1.).contains(&radius) {
            return None;
        }
        let center = self.sample(x, z)?;
        if radius == 0. {
            return Some(center);
        }
        let delta = sub([x, z], self.site.opening.mid);
        let depth = dot(delta, self.site.normal).abs();
        if depth < radius && dot(delta, self.tangent).abs() <= self.site.opening.half[0] + radius {
            let span = (radius * radius - depth * depth).sqrt();
            if dot(delta, self.tangent).abs() + span > self.site.opening.half[0] + EPS {
                return None;
            }
        }
        let check = |r: f64, n: usize| {
            (0..n).all(|i| {
                let (s, c) = (std::f64::consts::TAU * i as f64 / n as f64).sin_cos();
                self.sample(x + r * c, z + r * s)
                    .is_some_and(|p| (center.y - p.y).abs() <= STEP_M)
            })
        };
        (check(radius, 16) && (radius <= 0.16 || check(radius * 0.5, 8))).then_some(center)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn site() -> Site {
        let p = |x, z| [x, 2., z];
        Site {
            floor: 2.,
            sill: 1.98,
            normal: [0., 1.],
            ring: vec![[-2., -3.], [2., -3.], [2., 0.], [-2., 0.]],
            opening: Opening {
                mid: [0., -0.5],
                mouth: [0., 0.],
                half: [0.5, 1., 0.02],
                orientation: 0.,
            },
            rooms: vec![Room {
                id: "front".into(),
                rects: vec![[p(-2., -3.), p(2., -3.), p(2., -0.5), p(-2., -0.5)]],
            }],
            walk: vec![
                [p(-2., -3.), p(2., -3.), p(2., -0.5)],
                [p(-2., -3.), p(-2., -0.5), p(2., -0.5)],
                [p(-0.7, -0.5), p(0.7, -0.5), p(0.7, 0.3)],
                [p(-0.7, -0.5), p(-0.7, 0.3), p(0.7, 0.3)],
            ],
        }
    }
    fn ground() -> Ground {
        Ground::from_live(site(), |x, z| {
            Pavement::from_layer(2., if z > 1. || x > 2.5 { 0 } else { 3 }, false)
        })
        .unwrap()
    }

    #[test]
    fn zones_and_footprints_use_the_leaf_and_actual_walk_faces() {
        let g = ground();
        assert_eq!(g.sample(0., -1.).unwrap().zone, 1);
        assert_eq!(g.sample(0., -0.5).unwrap().kind, Kind::Threshold);
        assert_eq!(g.sample(0., 0.29).unwrap().kind, Kind::Threshold);
        assert_eq!(g.sample(0., 0.31).unwrap().kind, Kind::Sidewalk);
        assert!(g.sample(0.6, -0.2).is_none());
        assert!(g.on_foot(0., -0.5, 0.34).is_some());
        assert!(g.on_foot(0.2, -0.5, 0.34).is_none());
        assert!(g.on_foot(0., 0.9, 0.12).is_none());
        assert!(g.sample(f64::NAN, 0.).is_none());
        assert!(g.on_foot(0., 0., -0.2).is_none());
        let mut bare = site();
        bare.walk.truncate(2);
        let g = Ground::from_live(bare, |_, _| Pavement::from_layer(2., 3, false)).unwrap();
        assert!(g.sample(0., -0.2).is_none());
    }

    #[test]
    fn mesh_slopes_differ_from_the_nearest_grid_floor() {
        let mut room = site();
        for face in &mut room.walk[2..] {
            for p in face {
                if p[2] > 0. {
                    p[1] += 0.16;
                }
            }
        }
        let g = Ground::from_live(room, |_, _| Pavement::from_layer(2., 4, false)).unwrap();
        assert!((g.sample(0., -0.1).unwrap().y - 2.08).abs() < 1e-9);
    }

    #[test]
    fn grid_interpolation_uses_only_valid_weighted_neighbors() {
        let mut data = Vec::new();
        for (height, flag) in [(2f32, 3), (2.125, 4), (2.125, 4), (2.25, 3)] {
            data.extend_from_slice(&height.to_le_bytes());
            data.push(flag);
        }
        let meta = |counts| Metadata {
            min: [-1., 1.],
            n: 2,
            step: 0.16,
            counts,
            file: "surface.bin".into(),
        };
        let grid = Grid::read(meta([0, 0, 0, 2, 2, 0, 0, 0, 0, 0]), &data).unwrap();
        assert!((grid.sample([-0.92, 1.08]).unwrap().y - 2.125).abs() < 1e-9);
        assert!(grid.sample([-0.81, 1.]).is_none());
        data[19] = 19;
        assert!(Grid::read(meta([0, 0, 0, 2, 2, 0, 0, 0, 0, 0]), &data).is_err());
        let grid = Grid::read(meta([0, 0, 0, 1, 2, 0, 0, 0, 0, 1]), &data).unwrap();
        assert!(grid.sample([-0.92, 1.08]).is_none());
        assert!(grid.sample([-1., 1.]).is_some());
        assert!(Grid::read(meta([0; 10]), &data[..19]).is_err());
        for layer in [0, 1, 5, 6, 7, 8] {
            assert!(Pavement::from_layer(2., layer, false).is_none());
        }
    }
}
