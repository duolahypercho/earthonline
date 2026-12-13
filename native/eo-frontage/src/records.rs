//! Ground records: the plan's surfaces are the ground (design 3.3).
//!
//! Every frontage surface (yard, path, driveway, landing, tread, terrace, wall
//! top, walk extension) is a record: an exact polygon, a height function, a
//! class and an owner. The street core serves the records through one overlay
//! hook (interface I1, `StreetWorld::ground_at`), so the drawn ground, the
//! collision, props, agents, parked cars and the lattice all get one answer.
//!
//! Owned by track W2-4 after the skeleton (C0). The planner's modules (`yard`,
//! `drive`, `entry`) emit their surfaces as [`GroundRecord`]s;
//! [`records_of`] gathers every record of a plan, adding the stair treads,
//! landings and wall tops (W2-4, commit F0).

use crate::{FrontagePlan, P2, P3, Source};
use serde::{Deserialize, Serialize};

/// Who owns (computes and draws) a record (design 3.7: one owner per element).
#[derive(Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum Owner {
    /// The building, by kit record index.
    Building(u32),
    /// The lot, by assessor block and lot (lot-line elements: the lower blklot).
    Lot(String),
    /// Public walk in front of a lot (built only by the global creator, P8).
    PublicWalk(u32),
}

/// A soft (planted) area's class, as the yard survey classifies it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum SoftClass {
    Lawn,
    Planting,
    Bare,
}

/// What a record's surface is.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum FrontageClass {
    /// The public walk carried to the property line.
    WalkExtension,
    /// Private hard paving (a path, a paved yard).
    Paving,
    /// A private driveway (the ruled surface from the PL to the sill).
    Driveway,
    /// A warped walk at a driveway (public side; global creator only).
    Warp,
    /// A landing at a door or between flights.
    Landing,
    /// A stair tread.
    Tread,
    /// A level yard terrace between measured breaks.
    Terrace,
    /// The top of a retaining wall.
    WallTop,
    /// A recessed entry's floor.
    RecessFloor,
    Soft(SoftClass),
}

/// A record's height over its polygon.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum HeightFn {
    /// One level, metres.
    Level(f64),
    /// The plane y = a x + b z + c.
    Plane { a: f64, b: f64, c: f64 },
    /// The ruled surface between two polylines with the same vertex count
    /// (edge0[i] to edge1[i] is one ruling), each vertex (x, y, z).
    Ruled { edge0: Vec<P3>, edge1: Vec<P3> },
    /// Explicit triangles, each vertex (x, y, z).
    Tin(Vec<[P3; 3]>),
}

impl HeightFn {
    /// The height at (x, z), where the function defines one there (a `Ruled`
    /// or `Tin` surface answers only over its own triangles).
    pub fn at(&self, x: f64, z: f64) -> Option<f64> {
        match self {
            HeightFn::Level(y) => Some(*y),
            HeightFn::Plane { a, b, c } => Some(a * x + b * z + c),
            HeightFn::Ruled { edge0, edge1 } => {
                if edge0.len() != edge1.len() || edge0.len() < 2 {
                    return None;
                }
                for i in 0..edge0.len() - 1 {
                    let (p, q, r, s) = (edge0[i], edge0[i + 1], edge1[i + 1], edge1[i]);
                    if let Some(y) = tri_at(&[p, q, r], x, z).or_else(|| tri_at(&[p, r, s], x, z)) {
                        return Some(y);
                    }
                }
                None
            }
            HeightFn::Tin(tris) => tris.iter().find_map(|t| tri_at(t, x, z)),
        }
    }
}

/// Barycentric height of a triangle at (x, z), None outside it (an edge
/// counts as inside, within a numerical zero).
pub fn tri_at(t: &[P3; 3], x: f64, z: f64) -> Option<f64> {
    let [a, b, c] = *t;
    let det = (b[2] - c[2]) * (a[0] - c[0]) + (c[0] - b[0]) * (a[2] - c[2]);
    if det.abs() < 1e-12 {
        return None;
    }
    let l1 = ((b[2] - c[2]) * (x - c[0]) + (c[0] - b[0]) * (z - c[2])) / det;
    let l2 = ((c[2] - a[2]) * (x - c[0]) + (a[0] - c[0]) * (z - c[2])) / det;
    let l3 = 1.0 - l1 - l2;
    let tol = -1e-9;
    (l1 >= tol && l2 >= tol && l3 >= tol).then(|| l1 * a[1] + l2 * b[1] + l3 * c[1])
}

/// One ground record (design 3.3).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct GroundRecord {
    pub owner: Owner,
    pub class: FrontageClass,
    /// Exact polygon, world x/z, counter-clockwise seen from above.
    pub ring: Vec<P2>,
    pub height: HeightFn,
    /// Where its values came from (gate G17).
    pub sources: Vec<Source>,
    /// A public-side piece (walk extension, warp): built only by the global
    /// creator (design P8); the legacy core leaves the walk as it is.
    pub public_side: bool,
}

/// Every ground record of a plan: the planner's surfaces plus the stair treads,
/// landings and wall tops (stub until W2-4's F0: the planner's surfaces only).
pub fn records_of(plan: &FrontagePlan) -> Vec<GroundRecord> {
    let mut out = vec![];
    for y in &plan.yards {
        out.extend(y.surfaces.iter().cloned());
    }
    for d in &plan.drives {
        out.extend(d.surfaces.iter().cloned());
    }
    for e in &plan.entries {
        out.extend(e.surfaces.iter().cloned());
    }
    out
}
