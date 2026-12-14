//! Neutral collision output (design 3.4): what the collision track's
//! `SolidSource` adapter (hook K-C1, `eo-player/src/frontage_source.rs`) turns
//! into `TileSolids`.

use crate::mesh::{ground_at_edge, pieces_of, triangulate_surface};
use crate::records::{plan_embed, records_of};
use crate::tolerances::EPS_M;
use crate::{FrontagePlan, P2, P3};
use serde::{Deserialize, Serialize};

/// A box solid in world space, axis-aligned in its own basis.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SolidBox {
    /// Centre (x, y, z).
    pub centre: P3,
    /// Half extents along (u, y, n).
    pub half: P3,
    /// The box's u direction in plan (unit x/z); n is u turned left.
    pub u: P2,
    /// A tread or landing the body stands on (`SolidBox.support` in eo-player).
    pub support: bool,
}

/// The frontage's solids for one tile (design 3.4).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct FrontageSolids {
    /// Walkable record triangles exactly as drawn (one world trimesh).
    pub triangles: Vec<[P3; 3]>,
    /// Per triangle: a vertical face (walls, cheeks, sill steps).
    pub vertical: Vec<bool>,
    pub boxes: Vec<SolidBox>,
    /// Interface I2: (building, storey-0 ring outline minus recess polygons, storey-0 top).
    pub prism_rings: Vec<(u32, Vec<P2>, f64)>,
    /// Interface I2: polygons whose heightfield cells are removed.
    pub ground_cuts: Vec<Vec<P2>>,
}

fn tri_is_vertical(tri: &[P3; 3]) -> bool {
    let [a, b, c] = *tri;
    let ab = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
    let ac = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
    let ny = (ab[2] * ac[0] - ab[0] * ac[2]).abs();
    let nx = ab[1] * ac[2] - ab[2] * ac[1];
    let nz = ab[0] * ac[1] - ab[1] * ac[0];
    let len = (nx * nx + ny * ny + nz * nz).sqrt();
    len > 1e-12 && ny / len < 0.5
}

fn landing_box(plan: &FrontagePlan, edge: usize, ring: &[P2], y_top: f64, embed: f64) -> Option<SolidBox> {
    if ring.len() < 3 {
        return None;
    }
    let dx = ring[1][0] - ring[0][0];
    let dz = ring[1][1] - ring[0][1];
    let len = (dx * dx + dz * dz).sqrt();
    if len <= EPS_M {
        return None;
    }
    let u = [dx / len, dz / len];
    let n = [-u[1], u[0]];
    let (mut u_lo, mut u_hi) = (f64::INFINITY, f64::NEG_INFINITY);
    let (mut n_lo, mut n_hi) = (f64::INFINITY, f64::NEG_INFINITY);
    let mut y_bot = y_top - embed;
    for &p in ring {
        let up = p[0] * u[0] + p[1] * u[1];
        let np = p[0] * n[0] + p[1] * n[1];
        u_lo = u_lo.min(up);
        u_hi = u_hi.max(up);
        n_lo = n_lo.min(np);
        n_hi = n_hi.max(np);
        y_bot = y_bot.min(ground_at_edge(plan, edge, p[0], p[1], y_top) - embed);
    }
    let hu = 0.5 * (u_hi - u_lo);
    let hn = 0.5 * (n_hi - n_lo);
    let hy = 0.5 * (y_top - y_bot).max(embed);
    if hu <= EPS_M || hn <= EPS_M {
        return None;
    }
    let uc = 0.5 * (u_lo + u_hi);
    let nc = 0.5 * (n_lo + n_hi);
    Some(SolidBox {
        centre: [u[0] * uc + n[0] * nc, y_top - hy, u[1] * uc + n[1] * nc],
        half: [hu, hy, hn],
        u,
        support: true,
    })
}

/// The neutral collision solids of one building's plan: walkable record
/// trimesh matching the drawn surfaces, vertical wall/cheek/skirt blockers,
/// support boxes for stair treads and landings, and recess cuts for storefront
/// entries.
pub fn solids_of(plan: &FrontagePlan) -> FrontageSolids {
    let mut out = FrontageSolids::default();
    let embed = plan_embed(plan);
    // 1. Walkable record triangles exactly as drawn (non-public surfaces).
    for rec in records_of(plan) {
        if rec.public_side {
            continue;
        }
        for tri in triangulate_surface(&rec.ring, &rec.height) {
            out.triangles.push(tri);
            out.vertical.push(false);
        }
    }
    // 2. Vertical faces from rung-0 neutral mesh (walls, stair risers/cheeks, driveway skirts, base bands).
    for piece in pieces_of(plan).into_iter().filter(|p| p.rung == 0) {
        for idx in piece.indices.chunks_exact(3) {
            let tri = [
                piece.positions[idx[0] as usize],
                piece.positions[idx[1] as usize],
                piece.positions[idx[2] as usize],
            ];
            if tri_is_vertical(&tri) {
                out.triangles.push(tri);
                out.vertical.push(true);
            }
        }
    }
    // 3. Support boxes for stair landings and treads (`SolidBox.support = true`).
    for st in &plan.stairs {
        for l in &st.landings {
            if let Some(b) = landing_box(plan, st.edge, &l.ring, l.y, embed) {
                out.boxes.push(b);
            }
        }
        for f in &st.flights {
            let perp = [-f.dir[1], f.dir[0]];
            let hw = 0.5 * f.width;
            let ht = 0.5 * f.tread;
            let hr = 0.5 * f.riser;
            for j in 1..f.risers {
                let tc = (j as f64 - 0.5) * f.tread;
                let y_top = f.foot[1] + j as f64 * f.riser;
                let cx = f.foot[0] + f.dir[0] * tc;
                let cz = f.foot[2] + f.dir[1] * tc;
                let _ = perp;
                out.boxes.push(SolidBox {
                    centre: [cx, y_top - hr, cz],
                    half: [ht, hr, hw],
                    u: f.dir,
                    support: true,
                });
            }
        }
    }
    // 4. Interface I2: recessed storefront entry cuts so collision opens the alcove.
    for e in &plan.entries {
        if let Some(ring) = &e.recess_ring {
            if ring.len() >= 3 {
                out.prism_rings.push((plan.building, ring.clone(), e.sill_y));
                out.ground_cuts.push(ring.clone());
            }
        }
    }
    out
}
