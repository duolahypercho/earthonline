//! Neutral kit-pack geometry (design 3.5): the stairs, landings, retaining
//! walls, driveways, recessed storefront entries, base bands and hard yard
//! paving as outward-normal triangles per existing 4K CC0 kit material, near
//! (rung 0) and mid (rung 1) rungs, for the render track to merge into kit
//! tile packs (hook E1).
//!
//! Every vertical skirt, stoop flight, landing, retaining wall and driveway
//! edge grounds down to the local sloped street/yard elevation minus `embed`
//! (`SLAB_EMBED`), eliminating floating or clipped corners on steep hills.

use crate::drive::DoorMeet;
use crate::entry::EntryKind;
use crate::records::{FrontageClass, HeightFn, edge_outward_normal, plan_embed, wall_face_normal};
use crate::stair::FootKind;
use crate::tolerances::EPS_M;
use crate::{FrontagePlan, P2, P3};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// Existing 4K CC0 kit materials (`kit-material-specs.json`, `eo_render::cc0::kit_class`).
pub const MAT_BASE_CONCRETE: &str = "concrete-precast";
pub const MAT_STONE_TREAD: &str = "cast-stone";
pub const MAT_PAVING_CONCRETE: &str = "deck-concrete";

/// Triangles in one existing kit material.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct MeshPiece {
    /// A kit material name from `kit-material-specs.json` (shared materials only).
    pub material: String,
    /// The LOD rung (0 near, 1 mid).
    pub rung: u32,
    pub positions: Vec<P3>,
    pub indices: Vec<u32>,
}

#[derive(Default)]
struct Builder {
    buckets: BTreeMap<(u32, &'static str), MeshPiece>,
}

impl Builder {
    fn piece(&mut self, rung: u32, mat: &'static str) -> &mut MeshPiece {
        self.buckets.entry((rung, mat)).or_insert_with(|| MeshPiece {
            material: mat.to_string(),
            rung,
            positions: vec![],
            indices: vec![],
        })
    }

    fn push_tri(&mut self, rung: u32, mat: &'static str, a: P3, b: P3, c: P3, desired_n: P3) {
        let ab = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
        let ac = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
        let cross = [
            ab[1] * ac[2] - ab[2] * ac[1],
            ab[2] * ac[0] - ab[0] * ac[2],
            ab[0] * ac[1] - ab[1] * ac[0],
        ];
        let area2 = cross[0] * cross[0] + cross[1] * cross[1] + cross[2] * cross[2];
        if area2 <= 1e-12 {
            return;
        }
        let dot = cross[0] * desired_n[0] + cross[1] * desired_n[1] + cross[2] * desired_n[2];
        let p = self.piece(rung, mat);
        let base = p.positions.len() as u32;
        if dot >= 0.0 {
            p.positions.extend_from_slice(&[a, b, c]);
        } else {
            p.positions.extend_from_slice(&[a, c, b]);
        }
        p.indices.extend_from_slice(&[base, base + 1, base + 2]);
    }

    fn push_quad(&mut self, rung: u32, mat: &'static str, a: P3, b: P3, c: P3, d: P3, desired_n: P3) {
        self.push_tri(rung, mat, a, b, c, desired_n);
        self.push_tri(rung, mat, a, c, d, desired_n);
    }

    fn push_both_rungs_quad(&mut self, mat: &'static str, a: P3, b: P3, c: P3, d: P3, desired_n: P3) {
        self.push_quad(0, mat, a, b, c, d, desired_n);
        self.push_quad(1, mat, a, b, c, d, desired_n);
    }

    fn push_both_rungs_tri(&mut self, mat: &'static str, a: P3, b: P3, c: P3, desired_n: P3) {
        self.push_tri(0, mat, a, b, c, desired_n);
        self.push_tri(1, mat, a, b, c, desired_n);
    }

    fn finish(self) -> Vec<MeshPiece> {
        self.buckets.into_values().filter(|p| !p.indices.is_empty()).collect()
    }
}

/// Interpolated ground elevation on `edge` at world `(x, z)`, checking yard
/// surfaces first and falling back to the nearest foot/PL station line so
/// downhill skirts never float above steep grades.
pub(crate) fn ground_at_edge(plan: &FrontagePlan, edge: usize, x: f64, z: f64, fallback_y: f64) -> f64 {
    if let Some(yard) = plan.yards.iter().find(|y| y.edge == edge) {
        for surf in &yard.surfaces {
            if let Some(y) = surf.height.at(x, z) {
                return y;
            }
        }
        let sample_curve = |pts: &[P3]| -> Option<(f64, f64)> {
            if pts.is_empty() {
                return None;
            }
            if pts.len() == 1 {
                let d2 = (pts[0][0] - x).powi(2) + (pts[0][2] - z).powi(2);
                return Some((d2, pts[0][1]));
            }
            let mut best = (f64::INFINITY, pts[0][1]);
            for w in pts.windows(2) {
                let abx = w[1][0] - w[0][0];
                let abz = w[1][2] - w[0][2];
                let l2 = abx * abx + abz * abz;
                let t = if l2 > 1e-12 {
                    (((x - w[0][0]) * abx + (z - w[0][2]) * abz) / l2).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                let px = w[0][0] + abx * t;
                let pz = w[0][2] + abz * t;
                let d2 = (px - x).powi(2) + (pz - z).powi(2);
                if d2 < best.0 {
                    best = (d2, w[0][1] * (1.0 - t) + w[1][1] * t);
                }
            }
            Some(best)
        };
        let bf = sample_curve(&yard.foot);
        let bp = sample_curve(&yard.pl);
        match (bf, bp) {
            (Some(a), Some(b)) => return if a.0 <= b.0 { a.1 } else { b.1 },
            (Some(a), None) | (None, Some(a)) => return a.1,
            (None, None) => {}
        }
    }
    fallback_y
}

/// Triangulate a simple convex or star-shaped polygon ring with a height function.
pub(crate) fn triangulate_surface(ring: &[P2], height: &HeightFn) -> Vec<[P3; 3]> {
    let mut tris = vec![];
    match height {
        HeightFn::Tin(t) => return t.clone(),
        HeightFn::Ruled { edge0, edge1 } => {
            if edge0.len() == edge1.len() && edge0.len() >= 2 {
                for i in 0..edge0.len() - 1 {
                    let (a, b, c, d) = (edge0[i], edge0[i + 1], edge1[i + 1], edge1[i]);
                    tris.push([a, b, c]);
                    tris.push([a, c, d]);
                }
            }
            return tris;
        }
        HeightFn::Level(y) => {
            if ring.len() >= 3 {
                let p0 = [ring[0][0], *y, ring[0][1]];
                for i in 1..ring.len() - 1 {
                    tris.push([p0, [ring[i][0], *y, ring[i][1]], [ring[i + 1][0], *y, ring[i + 1][1]]]);
                }
            }
        }
        HeightFn::Plane { a, b, c } => {
            if ring.len() >= 3 {
                let lift = |p: P2| [p[0], a * p[0] + b * p[1] + c, p[1]];
                let p0 = lift(ring[0]);
                for i in 1..ring.len() - 1 {
                    tris.push([p0, lift(ring[i]), lift(ring[i + 1])]);
                }
            }
        }
    }
    tris
}

/// Outward horizontal unit normal for a vertical skirt edge `p0 -> p1` of a
/// polygon whose centroid is `ctr`.
fn edge_out_normal_2d(p0: P2, p1: P2, ctr: P2) -> P3 {
    let dx = p1[0] - p0[0];
    let dz = p1[1] - p0[1];
    let len = (dx * dx + dz * dz).sqrt();
    if len <= 1e-12 {
        return [0.0, 0.0, 1.0];
    }
    let mut n = [dz / len, -dx / len];
    let mx = 0.5 * (p0[0] + p1[0]) - ctr[0];
    let mz = 0.5 * (p0[1] + p1[1]) - ctr[1];
    if mx * n[0] + mz * n[1] < 0.0 {
        n = [-n[0], -n[1]];
    }
    [n[0], 0.0, n[1]]
}

fn emit_base_bands(plan: &FrontagePlan, out: &mut Builder) {
    for band in &plan.base {
        let Some(yard) = plan.yards.iter().find(|y| y.edge == band.edge) else {
            continue;
        };
        let n_pts = band.stations.len().min(yard.foot.len());
        if n_pts < 2 {
            continue;
        }
        let n_out = edge_outward_normal(plan, band.edge).unwrap_or([0.0, 1.0]);
        let desired = [n_out[0], 0.0, n_out[1]];
        for i in 0..n_pts - 1 {
            let s0 = &band.stations[i];
            let s1 = &band.stations[i + 1];
            let f0 = yard.foot[i];
            let f1 = yard.foot[i + 1];
            if s0.top <= s0.bottom + EPS_M && s1.top <= s1.bottom + EPS_M {
                continue;
            }
            let a = [f0[0], s0.bottom, f0[2]];
            let b = [f1[0], s1.bottom, f1[2]];
            let c = [f1[0], s1.top, f1[2]];
            let d = [f0[0], s0.top, f0[2]];
            out.push_both_rungs_quad(MAT_BASE_CONCRETE, a, b, c, d, desired);
        }
    }
}

fn emit_walls(plan: &FrontagePlan, embed: f64, out: &mut Builder) {
    for w in &plan.walls {
        let n = w.line.len().min(w.foot.len()).min(w.top.len());
        if n < 2 {
            continue;
        }
        let fn2 = wall_face_normal(plan, w);
        let face_n = [fn2[0], 0.0, fn2[1]];
        let back_n = [-fn2[0], -fn2[1]];
        for i in 0..n - 1 {
            let p0 = w.line[i];
            let p1 = w.line[i + 1];
            let a = [p0[0], w.foot[i], p0[1]];
            let b = [p1[0], w.foot[i + 1], p1[1]];
            let c = [p1[0], w.top[i + 1], p1[1]];
            let d = [p0[0], w.top[i], p0[1]];
            out.push_both_rungs_quad(MAT_BASE_CONCRETE, a, b, c, d, face_n);
            // Watertight coping/top cap strip inward into the retained ground.
            let c_back = [p1[0] + back_n[0] * embed, w.top[i + 1], p1[1] + back_n[1] * embed];
            let d_back = [p0[0] + back_n[0] * embed, w.top[i], p0[1] + back_n[1] * embed];
            out.push_both_rungs_quad(MAT_STONE_TREAD, d, c, c_back, d_back, [0.0, 1.0, 0.0]);
        }
        // End returns closing both extremities of the retaining wall.
        let ends = [(0usize, 1usize, -1.0), (n - 1, n - 2, 1.0)];
        for (idx, prev, _sgn) in ends {
            let p = w.line[idx];
            let q = w.line[prev];
            let tx = p[0] - q[0];
            let tz = p[1] - q[1];
            let tl = (tx * tx + tz * tz).sqrt();
            if tl <= 1e-12 {
                continue;
            }
            let en = [tx / tl, 0.0, tz / tl];
            let pb = [p[0] + back_n[0] * embed, p[1] + back_n[1] * embed];
            out.push_both_rungs_quad(
                MAT_BASE_CONCRETE,
                [p[0], w.foot[idx], p[1]],
                [pb[0], w.foot[idx], pb[1]],
                [pb[0], w.top[idx], pb[1]],
                [p[0], w.top[idx], p[1]],
                en,
            );
        }
    }
}

fn emit_stairs(plan: &FrontagePlan, embed: f64, out: &mut Builder) {
    let up = [0.0, 1.0, 0.0];
    for st in &plan.stairs {
        // 1. Landings: level stone top + full skirt down to local sloped ground minus embed.
        for l in &st.landings {
            if l.ring.len() < 3 {
                continue;
            }
            for tri in triangulate_surface(&l.ring, &HeightFn::Level(l.y)) {
                out.push_both_rungs_tri(MAT_STONE_TREAD, tri[0], tri[1], tri[2], up);
            }
            let rn = l.ring.len() as f64;
            let ctr = [
                l.ring.iter().map(|p| p[0]).sum::<f64>() / rn,
                l.ring.iter().map(|p| p[1]).sum::<f64>() / rn,
            ];
            for i in 0..l.ring.len() {
                let p0 = l.ring[i];
                let p1 = l.ring[(i + 1) % l.ring.len()];
                let g0 = ground_at_edge(plan, st.edge, p0[0], p0[1], l.y).min(l.y) - embed;
                let g1 = ground_at_edge(plan, st.edge, p1[0], p1[1], l.y).min(l.y) - embed;
                let n = edge_out_normal_2d(p0, p1, ctr);
                out.push_both_rungs_quad(
                    MAT_BASE_CONCRETE,
                    [p0[0], g0, p0[1]],
                    [p1[0], g1, p1[1]],
                    [p1[0], l.y, p1[1]],
                    [p0[0], l.y, p0[1]],
                    n,
                );
            }
        }
        // 2. Flights: individual risers, stone treads, solid-mass grounded side cheeks, and
        //    sloped / stepped downhill foot apron so steep cross-slopes never gap.
        let n_flights = st.flights.len();
        for (fi, f) in st.flights.iter().enumerate() {
            if f.risers == 0 {
                continue;
            }
            let dir = f.dir;
            let perp = [-dir[1], dir[0]];
            let hw = 0.5 * f.width;
            let riser_n = [-dir[0], 0.0, -dir[1]];
            let pt = |t: f64, s: f64| -> P2 {
                [f.foot[0] + dir[0] * t + perp[0] * s, f.foot[2] + dir[1] * t + perp[1] * s]
            };
            let bot_y = |p: P2, ref_y: f64| -> f64 {
                let g = ground_at_edge(plan, st.edge, p[0], p[1], ref_y);
                let pad_drop = if fi + 1 == n_flights {
                    match st.foot {
                        FootKind::Pad { face, .. } => face,
                        FootKind::Sloped { variation } => variation,
                    }
                } else {
                    0.0
                };
                g.min(f.foot[1] - pad_drop).min(ref_y) - embed
            };
            for j in 0..f.risers {
                let t0 = j as f64 * f.tread;
                let y_top = f.foot[1] + (j + 1) as f64 * f.riser;
                let y_prev = f.foot[1] + j as f64 * f.riser;
                let p_l = pt(t0, -hw);
                let p_r = pt(t0, hw);
                // Riser face: bottom riser skirts all the way down to sloped ground minus embed.
                let (rl_bot, rr_bot) = if j == 0 {
                    (bot_y(p_l, y_prev), bot_y(p_r, y_prev))
                } else {
                    (y_prev, y_prev)
                };
                out.push_both_rungs_quad(
                    MAT_BASE_CONCRETE,
                    [p_l[0], rl_bot, p_l[1]],
                    [p_r[0], rr_bot, p_r[1]],
                    [p_r[0], y_top, p_r[1]],
                    [p_l[0], y_top, p_l[1]],
                    riser_n,
                );
                // Tread top and flush solid-mass side cheeks (for treads 0..risers-1).
                if j + 1 < f.risers {
                    let t1 = (j + 1) as f64 * f.tread;
                    let q_l = pt(t1, -hw);
                    let q_r = pt(t1, hw);
                    out.push_both_rungs_quad(
                        MAT_STONE_TREAD,
                        [p_l[0], y_top, p_l[1]],
                        [p_r[0], y_top, p_r[1]],
                        [q_r[0], y_top, q_r[1]],
                        [q_l[0], y_top, q_l[1]],
                        up,
                    );
                    if st.solid_sides {
                        let gl0 = bot_y(p_l, y_prev);
                        let gl1 = bot_y(q_l, y_prev);
                        out.push_both_rungs_quad(
                            MAT_BASE_CONCRETE,
                            [p_l[0], gl0, p_l[1]],
                            [q_l[0], gl1, q_l[1]],
                            [q_l[0], y_top, q_l[1]],
                            [p_l[0], y_top, p_l[1]],
                            [-perp[0], 0.0, -perp[1]],
                        );
                        let gr0 = bot_y(p_r, y_prev);
                        let gr1 = bot_y(q_r, y_prev);
                        out.push_both_rungs_quad(
                            MAT_BASE_CONCRETE,
                            [p_r[0], gr0, p_r[1]],
                            [q_r[0], gr1, q_r[1]],
                            [q_r[0], y_top, q_r[1]],
                            [p_r[0], y_top, p_r[1]],
                            [perp[0], 0.0, perp[1]],
                        );
                    }
                }
            }
            // Stepped downhill foot-pad apron at the lowest flight when `FootKind::Pad` splits a
            // steep cross-slope into multiple steps (rung 0 detail; main skirt already grounds it).
            if fi + 1 == n_flights {
                if let FootKind::Pad { face, steps } = st.foot {
                    if face > EPS_M && steps > 1 {
                        let p_l = pt(0.0, -hw);
                        let p_r = pt(0.0, hw);
                        let gl = ground_at_edge(plan, st.edge, p_l[0], p_l[1], f.foot[1]);
                        let gr = ground_at_edge(plan, st.edge, p_r[0], p_r[1], f.foot[1]);
                        let step_h = face / steps as f64;
                        let step_d = embed;
                        for k in 1..steps {
                            let y_k = f.foot[1] - k as f64 * step_h;
                            let d_k = k as f64 * step_d;
                            let a_l = pt(-d_k, -hw);
                            let a_r = pt(-d_k, hw);
                            let b_l = pt(-(d_k - step_d), -hw);
                            let b_r = pt(-(d_k - step_d), hw);
                            // Only draw the part of the step that emerges above the sloped grade.
                            if y_k > gl.min(gr) + EPS_M {
                                out.push_quad(
                                    0,
                                    MAT_STONE_TREAD,
                                    [a_l[0], y_k, a_l[1]],
                                    [a_r[0], y_k, a_r[1]],
                                    [b_r[0], y_k, b_r[1]],
                                    [b_l[0], y_k, b_l[1]],
                                    up,
                                );
                                let y_lo = (y_k - step_h).min(gl.min(gr)) - embed;
                                out.push_quad(
                                    0,
                                    MAT_BASE_CONCRETE,
                                    [a_l[0], y_lo, a_l[1]],
                                    [a_r[0], y_lo, a_r[1]],
                                    [a_r[0], y_k, a_r[1]],
                                    [a_l[0], y_k, a_l[1]],
                                    riser_n,
                                );
                            }
                        }
                    }
                }
            }
        }
    }
}

fn emit_drives(plan: &FrontagePlan, embed: f64, out: &mut Builder) {
    let up = [0.0, 1.0, 0.0];
    for d in &plan.drives {
        for surf in &d.surfaces {
            if surf.public_side {
                continue;
            }
            for tri in triangulate_surface(&surf.ring, &surf.height) {
                out.push_both_rungs_tri(MAT_PAVING_CONCRETE, tri[0], tri[1], tri[2], up);
            }
            // Grounded side skirts along both sides of a private ruled driveway on cross-sloped hills.
            if let HeightFn::Ruled { edge0, edge1 } = &surf.height {
                if edge0.len() == edge1.len() && edge0.len() >= 2 {
                    let last = edge0.len() - 1;
                    let side_pairs = [(edge0[0], edge1[0], edge0[last]), (edge0[last], edge1[last], edge0[0])];
                    for (p0, p1, opp) in side_pairs {
                        let n = edge_out_normal_2d([p0[0], p0[2]], [p1[0], p1[2]], [opp[0], opp[2]]);
                        let g0 = ground_at_edge(plan, d.edge, p0[0], p0[2], p0[1]).min(p0[1]) - embed;
                        let g1 = ground_at_edge(plan, d.edge, p1[0], p1[2], p1[1]).min(p1[1]) - embed;
                        out.push_both_rungs_quad(
                            MAT_BASE_CONCRETE,
                            [p0[0], g0, p0[2]],
                            [p1[0], g1, p1[2]],
                            p1,
                            p0,
                            n,
                        );
                    }
                }
            }
        }
        // Zero-setback downhill sill-step riser along the garage doorway (`DoorMeet::SillStep`).
        if let DoorMeet::SillStep { step } = d.meet {
            if step > EPS_M {
                if let (Some(fit), Some(yard)) = (&plan.fit, plan.yards.iter().find(|y| y.edge == d.edge)) {
                    if let Some(op) = fit.openings.iter().find(|o| o.id == d.opening && o.edge == d.edge) {
                        if yard.foot.len() >= 2 {
                            let p0 = sample_foot_at_s(&yard.foot, op.s0);
                            let p1 = sample_foot_at_s(&yard.foot, op.s1);
                            let n_out = edge_outward_normal(plan, d.edge).unwrap_or([0.0, 1.0]);
                            let g0 = p0[1].min(d.sill_y) - embed;
                            let g1 = p1[1].min(d.sill_y) - embed;
                            out.push_both_rungs_quad(
                                MAT_BASE_CONCRETE,
                                [p0[0], g0, p0[2]],
                                [p1[0], g1, p1[2]],
                                [p1[0], d.sill_y, p1[2]],
                                [p0[0], d.sill_y, p0[2]],
                                [n_out[0], 0.0, n_out[1]],
                            );
                        }
                    }
                }
            }
        }
    }
}

fn sample_foot_at_s(foot: &[P3], s: f64) -> P3 {
    if foot.len() == 1 || s <= 0.0 {
        return foot[0];
    }
    let mut acc = 0.0;
    for w in foot.windows(2) {
        let seg = ((w[1][0] - w[0][0]).powi(2) + (w[1][2] - w[0][2]).powi(2)).sqrt();
        if acc + seg >= s && seg > 1e-12 {
            let t = ((s - acc) / seg).clamp(0.0, 1.0);
            return [
                w[0][0] * (1.0 - t) + w[1][0] * t,
                w[0][1] * (1.0 - t) + w[1][1] * t,
                w[0][2] * (1.0 - t) + w[1][2] * t,
            ];
        }
        acc += seg;
    }
    foot[foot.len() - 1]
}

fn emit_entries(plan: &FrontagePlan, embed: f64, out: &mut Builder) {
    let up = [0.0, 1.0, 0.0];
    for e in &plan.entries {
        for surf in &e.surfaces {
            if surf.public_side {
                continue;
            }
            for tri in triangulate_surface(&surf.ring, &surf.height) {
                out.push_both_rungs_tri(MAT_PAVING_CONCRETE, tri[0], tri[1], tri[2], up);
            }
            // Recessed storefront interior steps rising from `floor_at_door` up to `e.sill_y`.
            if let EntryKind::Recessed { steps, riser } = e.kind {
                if steps > 0 && riser > EPS_M {
                    if let HeightFn::Ruled { edge0, edge1 } = &surf.height {
                        if edge0.len() >= 2 && edge1.len() >= 2 {
                            let pl_a = edge0[0];
                            let bk_a = edge1[0];
                            let bk_b = edge1[edge1.len() - 1];
                            let dx = pl_a[0] - bk_a[0];
                            let dz = pl_a[2] - bk_a[2];
                            let depth = (dx * dx + dz * dz).sqrt();
                            if depth > EPS_M {
                                let out_n = [dx / depth, 0.0, dz / depth];
                                // Divide at most half the recess depth among the interior steps.
                                let step_run = (0.5 * depth) / steps as f64;
                                for k in 0..steps {
                                    let d0 = (steps - k) as f64 * step_run;
                                    let d1 = (steps - k - 1) as f64 * step_run;
                                    let y_bot = bk_a[1] + k as f64 * riser;
                                    let y_top = (bk_a[1] + (k + 1) as f64 * riser).min(e.sill_y);
                                    let a0 = [bk_a[0] + out_n[0] * d0, y_bot, bk_a[2] + out_n[2] * d0];
                                    let b0 = [bk_b[0] + out_n[0] * d0, y_bot, bk_b[2] + out_n[2] * d0];
                                    let a1 = [bk_a[0] + out_n[0] * d0, y_top, bk_a[2] + out_n[2] * d0];
                                    let b1 = [bk_b[0] + out_n[0] * d0, y_top, bk_b[2] + out_n[2] * d0];
                                    let c1 = [bk_b[0] + out_n[0] * d1, y_top, bk_b[2] + out_n[2] * d1];
                                    let d1p = [bk_a[0] + out_n[0] * d1, y_top, bk_a[2] + out_n[2] * d1];
                                    out.push_both_rungs_quad(MAT_BASE_CONCRETE, a0, b0, b1, a1, out_n);
                                    out.push_both_rungs_quad(MAT_STONE_TREAD, a1, b1, c1, d1p, up);
                                }
                            }
                        }
                    }
                }
            }
            // Grounded front threshold apron where the recess floor meets a sloped street.
            if let HeightFn::Ruled { edge0, .. } = &surf.height {
                if edge0.len() >= 2 {
                    let n_out = edge_outward_normal(plan, e.edge).unwrap_or([0.0, 1.0]);
                    let desired = [n_out[0], 0.0, n_out[1]];
                    for w in edge0.windows(2) {
                        let g0 = ground_at_edge(plan, e.edge, w[0][0], w[0][2], w[0][1]).min(w[0][1]) - embed;
                        let g1 = ground_at_edge(plan, e.edge, w[1][0], w[1][2], w[1][1]).min(w[1][1]) - embed;
                        out.push_quad(
                            0,
                            MAT_BASE_CONCRETE,
                            [w[0][0], g0, w[0][2]],
                            [w[1][0], g1, w[1][2]],
                            w[1],
                            w[0],
                            desired,
                        );
                    }
                }
            }
        }
    }
}

fn emit_hard_yards(plan: &FrontagePlan, out: &mut Builder) {
    let up = [0.0, 1.0, 0.0];
    for y in &plan.yards {
        for surf in &y.surfaces {
            if surf.public_side {
                continue;
            }
            if matches!(surf.class, FrontageClass::Paving | FrontageClass::Terrace) {
                for tri in triangulate_surface(&surf.ring, &surf.height) {
                    out.push_both_rungs_tri(MAT_PAVING_CONCRETE, tri[0], tri[1], tri[2], up);
                }
            }
        }
    }
}

/// The neutral 4K CC0 kit-pack mesh pieces of one building's plan (rungs 0 and 1).
pub fn pieces_of(plan: &FrontagePlan) -> Vec<MeshPiece> {
    let embed = plan_embed(plan);
    let mut out = Builder::default();
    emit_base_bands(plan, &mut out);
    emit_walls(plan, embed, &mut out);
    emit_stairs(plan, embed, &mut out);
    emit_drives(plan, embed, &mut out);
    emit_entries(plan, embed, &mut out);
    emit_hard_yards(plan, &mut out);
    out.finish()
}
