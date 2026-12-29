//! Local, reusable pedestrian topology. Cook this on the map loader, never
//! on the simulation thread. The inputs come from the fully placed building
//! and street. No recorded walk, resident ID or destination is baked into it.
mod connector;
use super::{
    Space, Survey,
    door::Door,
    ground::{Ground, Support},
    mesh::{Mesh, Point},
    perception::{Cue, Occluder},
    solid::Solids,
};
use crate::property::Scope;
use anyhow::{Context, Result, ensure};
pub use connector::{attach_exterior, attach_exterior_owned};
use std::collections::HashMap;

#[derive(Clone, Copy)]
pub struct LocalGrid {
    /// The horizontal orientation of the fitted entrance. Cell (0,0) is
    /// centered on the hinge opening rather than an arbitrary world voxel.
    pub origin: [f64; 2],
    pub forward: [f64; 2],
    pub step: f64,
    /// Min tangent, min normal, max tangent, max normal, in metres.
    pub extent: [f64; 4],
}
impl LocalGrid {
    pub fn world(&self, tangent: f64, normal: f64) -> [f64; 2] {
        [
            self.origin[0] + self.forward[1] * tangent + self.forward[0] * normal,
            self.origin[1] - self.forward[0] * tangent + self.forward[1] * normal,
        ]
    }
    pub fn local(&self, x: f64, z: f64) -> [f64; 2] {
        let (x, z) = (x - self.origin[0], z - self.origin[1]);
        [
            x * self.forward[1] - z * self.forward[0],
            x * self.forward[0] + z * self.forward[1],
        ]
    }
    fn bounds(&self) -> Result<[i32; 4]> {
        ensure!(
            self.origin
                .iter()
                .chain(&self.forward)
                .chain(&self.extent)
                .all(|v| v.is_finite() && v.abs() < 1e7)
                && (self.forward[0].hypot(self.forward[1]) - 1.).abs() < 1e-5
                && (0.15..=0.55).contains(&self.step),
            "invalid local grid"
        );
        let [x, z, u, v] = self.extent.map(|x| (x / self.step).round() as i32);
        ensure!(
            x <= 0
                && z <= 0
                && u >= 0
                && v >= 0
                && (u - x + 1) as i64 * (v - z + 1) as i64 <= 160_000,
            "unbounded or displaced survey"
        );
        Ok([x, z, u, v])
    }
}
pub struct Inputs {
    pub scope: Scope,
    pub revision: u64,
    pub spaces: Vec<Space>,
    pub cues: Vec<Cue>,
    /// Structure identified on the map. Barriers here always constrain the
    /// graph. A cafe chair, vendor stand or van belongs in discoverable.
    pub structure: Vec<Occluder>,
    pub discoverable: Vec<Occluder>,
    /// Sight-only surfaces, for example a privacy partition above a rail.
    pub screens: Vec<Occluder>,
    pub door: Door,
    pub radius: f64,
    pub standing: f64,
    pub grid: LocalGrid,
}
pub struct Cooked {
    pub survey: Survey,
    /// A pin is a measured station or actual feet, never an approximate
    /// nearest point. A failed pin does not erase any other destination.
    pub pins: Vec<Option<u32>>,
    pub edges: usize,
    pub obstructed: usize,
}

struct Graph<'a> {
    ground: &'a Ground,
    permanent: Solids,
    moveable: Solids,
    door: Door,
    radius: f64,
    standing: f64,
    points: Vec<Point>,
    zones: Vec<u32>,
    arcs: Vec<[u32; 2]>,
    affected: Vec<(u32, u32, u64)>,
    cache: HashMap<(i64, i64), Option<Support>>,
}
fn near_opening(a: Point, b: Point, center: Point) -> bool {
    [a, b]
        .iter()
        .any(|p| (p[0] - center[0]).hypot(p[2] - center[2]) <= 2.0)
}

impl Graph<'_> {
    fn sample(&mut self, x: f64, z: f64) -> Option<Support> {
        let Self {
            cache,
            ground,
            radius,
            ..
        } = self;
        let key = ((x * 1e6).round() as i64, (z * 1e6).round() as i64);
        *cache
            .entry(key)
            .or_insert_with(|| ground.on_foot(x, z, *radius))
    }
    fn node(&mut self, p: [f64; 2], requested: Option<f64>) -> Option<u32> {
        let [x, z] = p;
        // An exact pin must be checked at its own XZ, even when its grid
        // neighbour rounded to the same micrometre in the shared cache.
        let sample = if requested.is_some() {
            self.ground.on_foot(x, z, self.radius)?
        } else {
            self.sample(x, z)?
        };
        let y = requested.unwrap_or(sample.y);
        if !y.is_finite() || (y - sample.y).abs() > 0.012 {
            return None;
        }
        let at = [x, y, z];
        if !self.permanent.clear(at, at, self.radius, self.standing) {
            return None;
        }
        let id = self.points.len() as u32;
        self.points.push(at);
        self.zones.push(sample.zone);
        Some(id)
    }
    fn connect(&mut self, i: u32, j: u32) {
        if i == j {
            return;
        }
        let a = self.points[i as usize];
        let b = self.points[j as usize];
        let az = self.zones[i as usize];
        let bz = self.zones[j as usize];
        let d = super::diff(a, b);
        if d < 1e-5 || super::length(a, b) > 1.49 || (a[1] - b[1]).abs() > 0.30 {
            return;
        }
        if !self.permanent.clear(a, b, self.radius, self.standing) {
            return;
        }
        // Even a body whose centre samples fall on different valid floors
        // cannot jump from one to the other through a side wall.
        if (az == 0) != (bz == 0) {
            let [x, _, z] = self.door.centre;
            let [nx, nz] = self.door.outward;
            let depth = |p: Point| (p[0] - x) * nx + (p[2] - z) * nz;
            let (da, db) = (depth(a), depth(b));
            if (da - db).abs() < 1e-8 {
                return;
            }
            let t = da / (da - db);
            if !(-0.0001..=1.0001).contains(&t) {
                return;
            }
            let lateral = (a[0] + (b[0] - a[0]) * t - x) * nz - (a[2] + (b[2] - a[2]) * t - z) * nx;
            if lateral.abs() + self.radius > self.door.half[0] + 1e-6 {
                return;
            }
        }
        // The narrow seam between a sloped sidewalk and a level sill can
        // disappear between two ordinary street samples. Check the last
        // approach to the handle at sub-step spacing in either direction.
        let spacing = if near_opening(a, b, self.door.centre) {
            0.008
        } else {
            0.08
        };
        let samples = (d / spacing).ceil() as usize;
        let mut zone = az;
        for k in 1..samples {
            let t = k as f64 / samples as f64;
            let p: Point = std::array::from_fn(|l| a[l] + t * (b[l] - a[l]));
            let Some(q) = self.sample(p[0], p[2]) else {
                return;
            };
            if (q.y - p[1]).abs() > 0.018 || (q.zone != zone && q.zone != bz) {
                return;
            }
            zone = q.zone;
        }
        for id in self.moveable.hits(a, b, self.radius, self.standing) {
            self.affected.push((i, j, id));
        }
        self.arcs.extend([[i, j], [j, i]]);
    }
}

impl Inputs {
    pub fn cook(self, ground: &Ground, pins: &[Point]) -> Result<Cooked> {
        let [xmin, zmin, xmax, zmax] = self.grid.bounds()?;
        self.door.validate()?;
        self.scope.check()?;
        ensure!(
            !self.spaces.is_empty()
                && pins.len() <= 4096
                && pins.iter().flatten().all(|x| x.is_finite()),
            "invalid rooms or stations"
        );
        ensure!(
            self.discoverable
                .iter()
                .all(|s| self.cues.iter().any(|c| c.id == s.id)),
            "unnamed obstruction"
        );
        let building = self.spaces[0].address.building.clone();
        let walls = self.structure.clone();
        // While crossing we need the open panel's footprint. After stepping
        // clear, the actual closer can make that floor available again.
        // Never bake the moving panel into the permanent shell.
        let mut moveable = self.discoverable.clone();
        ensure!(
            !moveable.iter().any(|o| o.id == self.door.id),
            "duplicated door identity"
        );
        moveable.push(self.door.shape(std::f64::consts::FRAC_PI_2));
        let mut graph = Graph {
            ground,
            permanent: Solids::new(walls)?,
            moveable: Solids::new(moveable)?,
            radius: self.radius,
            standing: self.standing,
            door: self.door,
            points: vec![],
            zones: vec![],
            arcs: vec![],
            affected: vec![],
            cache: HashMap::new(),
        };
        let step = self.grid.step;
        let mut ids = HashMap::new();
        for z in zmin..=zmax {
            for x in xmin..=xmax {
                let p = self.grid.world(step * x as f64, step * z as f64);
                if let Some(id) = graph.node(p, None) {
                    ids.insert((x, z), id);
                }
            }
        }
        // Stable construction order and more headings than a compass grid.
        // Slanted edges get exactly the same intervening support/sweep checks.
        for z in zmin..=zmax {
            for x in xmin..=xmax {
                let Some(&i) = ids.get(&(x, z)) else { continue };
                for (dx, dz) in [
                    (1, 0),
                    (0, 1),
                    (-1, 1),
                    (1, 1),
                    (2, 1),
                    (-2, 1),
                    (1, 2),
                    (-1, 2),
                ] {
                    if let Some(&j) = ids.get(&(x + dx, z + dz)) {
                        graph.connect(i, j)
                    }
                }
            }
        }
        let mut pinned = vec![];
        for &p in pins {
            let [x, _, z] = p;
            let [tx, tz] = self.grid.local(x, z).map(|v| (v / step).round() as i32);
            if tx < xmin || tz < zmin || tx > xmax || tz > zmax {
                pinned.push(None);
                continue;
            }
            if let Some(n) = graph.points.iter().position(|&q| q == p) {
                pinned.push(Some(n as u32));
                continue;
            }
            let Some(i) = graph.node([x, z], Some(p[1])) else {
                pinned.push(None);
                continue;
            };
            let count = graph.arcs.len();
            for dz in -3..=3 {
                for dx in -3..=3 {
                    if let Some(&j) = ids.get(&(tx + dx, tz + dz))
                        && super::diff(p, graph.points[j as usize]) < step * 2.8
                    {
                        graph.connect(i, j);
                    }
                }
            }
            pinned.push((graph.arcs.len() > count).then_some(i));
        }
        ensure!(!graph.arcs.is_empty(), "no supported edges");
        let edges = graph.arcs.len();
        let obstructed = graph.affected.len();
        let mesh = Mesh::new(graph.points, graph.zones, graph.arcs)
            .context("cooking local walking graph")?;
        let mut sight = self.structure;
        sight.extend(self.discoverable);
        let solids = Solids::new(sight.clone())?;
        sight.extend(self.screens);
        let mut survey = Survey::new(
            self.scope,
            self.revision,
            mesh,
            self.spaces,
            self.cues,
            sight,
            solids,
            graph.affected,
            self.radius,
            self.standing,
        )?;
        survey.bind_entrance(self.door.id, &building)?;
        survey.bind_door(self.door)?;
        Ok(Cooked {
            survey,
            pins: pinned,
            edges,
            obstructed,
        })
    }
}
