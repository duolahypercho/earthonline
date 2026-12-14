//! Ground records: the plan's surfaces are the ground (design 3.3).
//!
//! Every frontage surface (yard, path, driveway, landing, tread, terrace, wall
//! top, walk extension) is a record: an exact polygon, a height function, a
//! class and an owner. The street core serves the records through one overlay
//! hook (interface I1, `StreetWorld::ground_at`), so the drawn ground, the
//! collision, props, agents, parked cars and the lattice all get one answer.
//!
//! The planner's modules (`yard`, `drive`, `entry`) emit their surfaces as
//! [`GroundRecord`]s; [`records_of`] gathers every record of a plan and adds
//! the stair treads, landings and retaining wall tops.

use crate::tolerances::{EPS_M, T_COL};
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

/// Signed plan area in world (x, z) coordinates; positive is CCW seen from +Y
/// (right-handed Y-up: `(b - a) x (c - a)` has `y > 0` when `a -> b -> c` is
/// clockwise in `(x, z)` and counter-clockwise seen from above).
pub(crate) fn plan_signed_area(ring: &[P2]) -> f64 {
    let n = ring.len();
    if n < 3 {
        return 0.0;
    }
    let mut sum = 0.0;
    for i in 0..n {
        let a = ring[i];
        let b = ring[(i + 1) % n];
        sum += a[0] * b[1] - b[0] * a[1];
    }
    0.5 * sum
}

/// Ensure a world (x, z) ring is wound counter-clockwise when viewed from +Y
/// (so `(b - a) x (c - a)` points +Y in right-handed Y-up coordinates).
pub(crate) fn ensure_ccw_top(mut ring: Vec<P2>) -> Vec<P2> {
    if plan_signed_area(&ring) > 0.0 {
        ring.reverse();
    }
    ring
}

/// The slab embed depth recorded on the plan's base band (from `SLAB_EMBED`),
/// falling back to `T_COL` when no base band was planned.
pub(crate) fn plan_embed(plan: &FrontagePlan) -> f64 {
    plan.base
        .iter()
        .flat_map(|b| b.stations.iter())
        .map(|s| (s.ground - s.bottom).max(0.0))
        .find(|&e| e > EPS_M)
        .unwrap_or(T_COL)
}

/// Outward plan unit normal for a front edge, read from `YardPlan::pl - foot`
/// when setback > 0 or from the front foot curve otherwise.
pub(crate) fn edge_outward_normal(plan: &FrontagePlan, edge: usize) -> Option<P2> {
    let yard = plan.yards.iter().find(|y| y.edge == edge)?;
    for (f, p) in yard.foot.iter().zip(yard.pl.iter()) {
        let dx = p[0] - f[0];
        let dz = p[2] - f[2];
        let len = (dx * dx + dz * dz).sqrt();
        if len > EPS_M {
            return Some([dx / len, dz / len]);
        }
    }
    if yard.foot.len() >= 2 {
        let a = yard.foot[0];
        let b = yard.foot[yard.foot.len() - 1];
        let dx = b[0] - a[0];
        let dz = b[2] - a[2];
        let len = (dx * dx + dz * dz).sqrt();
        if len > EPS_M {
            let cand = [dz / len, -dx / len];
            // Check against storey-0 ring centroid when available so the normal points outward.
            if let Some(ring) = plan.fit.as_ref().and_then(|f| f.storey0_ring.as_ref()).filter(|r| !r.is_empty()) {
                let n = ring.len() as f64;
                let cx = ring.iter().map(|p| p[0]).sum::<f64>() / n;
                let cz = ring.iter().map(|p| p[1]).sum::<f64>() / n;
                let mx = 0.5 * (a[0] + b[0]) - cx;
                let mz = 0.5 * (a[2] + b[2]) - cz;
                if mx * cand[0] + mz * cand[1] < 0.0 {
                    return Some([-cand[0], -cand[1]]);
                }
            }
            return Some(cand);
        }
    }
    None
}

/// Outward unit normal of a retaining wall face (points from the higher
/// retained ground toward the lower side).
pub(crate) fn wall_face_normal(plan: &FrontagePlan, w: &crate::walls::WallPlan) -> P2 {
    if let Some(n_out) = edge_outward_normal(plan, w.edge) {
        if let Some(yard) = plan.yards.iter().find(|y| y.edge == w.edge) {
            if let (Some(&p0), Some(&top0)) = (w.line.first(), w.top.first()) {
                // Find nearest PL station to check whether the yard sits above or below the walk.
                if let Some(pl) = yard.pl.iter().min_by(|a, b| {
                    let da = (a[0] - p0[0]).powi(2) + (a[2] - p0[1]).powi(2);
                    let db = (b[0] - p0[0]).powi(2) + (b[2] - p0[1]).powi(2);
                    da.total_cmp(&db)
                }) {
                    if top0 <= pl[1] + EPS_M {
                        // Sunken yard: walk is higher, so the retaining face faces inward toward the yard.
                        return [-n_out[0], -n_out[1]];
                    }
                }
            }
        }
        return n_out;
    }
    if w.line.len() >= 2 {
        let dx = w.line[w.line.len() - 1][0] - w.line[0][0];
        let dz = w.line[w.line.len() - 1][1] - w.line[0][1];
        let len = (dx * dx + dz * dz).sqrt();
        if len > EPS_M {
            return [dz / len, -dx / len];
        }
    }
    [0.0, 1.0]
}

fn plan_owner(plan: &FrontagePlan) -> Owner {
    match &plan.blklot {
        Some(b) => Owner::Lot(b.clone()),
        None => Owner::Building(plan.building),
    }
}

/// Every ground record of a plan: the planner's yard, driveway and storefront
/// surfaces plus the stair landings, stair treads and retaining wall tops.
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
    let owner = plan_owner(plan);
    for st in &plan.stairs {
        for l in &st.landings {
            if l.ring.len() < 3 {
                continue;
            }
            out.push(GroundRecord {
                owner: owner.clone(),
                class: FrontageClass::Landing,
                ring: ensure_ccw_top(l.ring.clone()),
                height: HeightFn::Level(l.y),
                sources: st.sources.clone(),
                public_side: false,
            });
        }
        for f in &st.flights {
            let perp = [-f.dir[1], f.dir[0]];
            let hw = 0.5 * f.width;
            for j in 1..f.risers {
                let t0 = (j - 1) as f64 * f.tread;
                let t1 = j as f64 * f.tread;
                let y = f.foot[1] + j as f64 * f.riser;
                let at = |t: f64, s: f64| -> P2 {
                    [f.foot[0] + f.dir[0] * t + perp[0] * s, f.foot[2] + f.dir[1] * t + perp[1] * s]
                };
                let ring = ensure_ccw_top(vec![at(t0, -hw), at(t1, -hw), at(t1, hw), at(t0, hw)]);
                out.push(GroundRecord {
                    owner: owner.clone(),
                    class: FrontageClass::Tread,
                    ring,
                    height: HeightFn::Level(y),
                    sources: st.sources.clone(),
                    public_side: false,
                });
            }
        }
    }
    let cap_w = plan_embed(plan);
    for w in &plan.walls {
        if w.line.len() < 2 || w.line.len() != w.top.len() {
            continue;
        }
        let face_n = wall_face_normal(plan, w);
        let back_n = [-face_n[0], -face_n[1]];
        let edge0: Vec<P3> = w.line.iter().zip(w.top.iter()).map(|(&p, &y)| [p[0], y, p[1]]).collect();
        let edge1: Vec<P3> = w
            .line
            .iter()
            .zip(w.top.iter())
            .map(|(&p, &y)| [p[0] + back_n[0] * cap_w, y, p[1] + back_n[1] * cap_w])
            .collect();
        let ring = ensure_ccw_top(
            edge0
                .iter()
                .map(|p| [p[0], p[2]])
                .chain(edge1.iter().rev().map(|p| [p[0], p[2]]))
                .collect(),
        );
        out.push(GroundRecord {
            owner: owner.clone(),
            class: FrontageClass::WallTop,
            ring,
            height: HeightFn::Ruled { edge0, edge1 },
            sources: w.sources.clone(),
            public_side: false,
        });
    }
    out
}
