//! A terrain vertex can be below the nearby street while its coarse triangle
//! still crosses that street on a hill. Lower only terrain triangles that
//! intersect the finished roadway, using the game's elevation grid.
//!
//! (`--one-ground`) The walks and their frontage too: the street stands on the
//! survey with no fill under it, so on a cross slope a carpet triangle (a
//! terrain cell, 11.3 m along its diagonal) reaching from the band
//! `StreetWorld::terrain_cap` holds to the open ground past it rose through the
//! walk and, mostly, the frontage paved past the walk's back edge.
use crate::StreetWorld;
use std::collections::HashMap;
type Point = [f64; 3];
type Key = (i32, i32);

struct Fit<'a> {
    w: &'a StreetWorld,
    cell: f32,
    origin: [f32; 2],
    vertices: HashMap<Key, Point>,
    caps: HashMap<Key, f32>,
}

/// How `Fit::road` lowers a carpet triangle that rises through the road.
#[derive(Clone, Copy)]
enum Lower {
    /// Every vertex by the most it rises through (the carriageway's fit).
    ByExcess,
    /// (`--one-ground`, the walks and frontage) Only the vertices not already `margin`
    /// under the road's plane, all by the least that puts the triangle `margin` under the
    /// road where they meet (`offending_drop`): the ones held under the paving keep their
    /// height (lowered by the excess, a vertex held under the walk was dug that far
    /// again, and the walk stood over a pit), and one up the hill past the frontage goes
    /// down only as far as the frontage needs, not to the frontage's level.
    Offending,
}

/// (`Lower::Offending`) How far the vertices of carpet triangle `ground` not already
/// `margin` under the road's plane must all go down for the triangle to stand `margin`
/// under the road over `poly` (their common polygon; both heights affine on it, so its
/// corners decide): at each corner q the carpet stands e(q) over the road, and lowering
/// those vertices by d lowers it there by d times their share of q (barycentric).
/// Where that share is nought the corner lies between the others, already under.
fn offending_drop(ground: &[Point; 3], poly: &[Point], road_y: &dyn Fn(Point) -> f64, margin: f64) -> f64 {
    let [g0, g1, g2] = *ground;
    let det = (g1[0] - g0[0]) * (g2[2] - g0[2]) - (g2[0] - g0[0]) * (g1[2] - g0[2]);
    if det.abs() < 1e-12 {
        return 0.0;
    }
    let off = ground.map(|g| g[1] > road_y(g) - margin);
    poly.iter()
        .filter_map(|&q| {
            let need = q[1] - road_y(q) + margin;
            if need <= 0.0 {
                return None;
            }
            let l1 = ((q[0] - g0[0]) * (g2[2] - g0[2]) - (g2[0] - g0[0]) * (q[2] - g0[2])) / det;
            let l2 = ((g1[0] - g0[0]) * (q[2] - g0[2]) - (q[0] - g0[0]) * (g1[2] - g0[2])) / det;
            let share: f64 = [1.0 - l1 - l2, l1, l2].iter().zip(off).filter(|(_, o)| *o).map(|(l, _)| l.max(0.0)).sum();
            Some(if share > 1e-6 { need / share } else { need })
        })
        .fold(0.0, f64::max)
}

impl Fit<'_> {
    fn point(&mut self, key: Key) -> Point {
        *self.vertices.entry(key).or_insert_with(|| {
            let x = self.origin[0] + (key.0 as f32 + 0.5) * self.cell;
            let z = self.origin[1] + (key.1 as f32 + 0.5) * self.cell;
            [
                f64::from(x),
                f64::from(self.w.base_carpet_vertex(x, z)),
                f64::from(z),
            ]
        })
    }
    /// Lower the carpet triangles `road` crosses to `margin` under it, as `lower` says.
    fn road(&mut self, road: [Point; 3], margin: f64, lower: Lower) {
        let [a, b, c] = road;
        let [bx, by, bz] = std::array::from_fn(|i| b[i] - a[i]);
        let [cx, cy, cz] = std::array::from_fn(|i| c[i] - a[i]);
        let det = bx * cz - bz * cx;
        if det.abs() < 1e-9 {
            return;
        }
        let sx = (by * cz - bz * cy) / det;
        let sz = (bx * cy - by * cx) / det;
        let road_y = |p: Point| a[1] + sx * (p[0] - a[0]) + sz * (p[2] - a[2]);
        let cell = |p: f64, k: usize| {
            ((p - f64::from(self.origin[k])) / f64::from(self.cell) - 0.5).floor() as i32
        };
        let ext = |i: usize, k: usize| {
            cell(road.iter().map(|p| p[i]).fold(f64::INFINITY, f64::min), k)
                ..=cell(
                    road.iter().map(|p| p[i]).fold(f64::NEG_INFINITY, f64::max),
                    k,
                )
        };
        let rows = ext(2, 1);
        let columns = ext(0, 0);
        for x in columns {
            for z in rows.clone() {
                for keys in [
                    [(x, z), (x + 1, z), (x, z + 1)],
                    [(x + 1, z + 1), (x, z + 1), (x + 1, z)],
                ] {
                    let ground = keys.map(|key| self.point(key));
                    let clear = match lower {
                        Lower::ByExcess => 0.0,
                        Lower::Offending => margin,
                    };
                    if ground.iter().all(|&p| p[1] <= road_y(p) - clear) {
                        continue;
                    }
                    let mut poly = ground.to_vec();
                    for i in 0..3 {
                        let p = road[i];
                        let q = road[(i + 1) % 3];
                        let distance = |v: Point| {
                            ((q[0] - p[0]) * (v[2] - p[2]) - (q[2] - p[2]) * (v[0] - p[0]))
                                * det.signum()
                        };
                        let Some(mut previous) = poly.last().copied() else {
                            break;
                        };
                        let mut result = Vec::with_capacity(poly.len() + 1);
                        let mut u = distance(previous);
                        for v in poly {
                            let d = distance(v);
                            if d * u < 0.0 {
                                let t = u / (u - d);
                                result.push(std::array::from_fn(|j| {
                                    previous[j] + t * (v[j] - previous[j])
                                }));
                            }
                            if d >= 0.0 {
                                result.push(v);
                            }
                            previous = v;
                            u = d;
                        }
                        poly = result;
                    }
                    let excess = poly.iter().map(|&p| p[1] - road_y(p)).fold(f64::NEG_INFINITY, f64::max);
                    if excess <= -clear {
                        continue;
                    }
                    // Both heights are affine on their common polygon. Its
                    // highest penetration is attained at one of those vertices.
                    let drop = match lower {
                        Lower::ByExcess => 0.0,
                        Lower::Offending => offending_drop(&ground, &poly, &road_y, margin),
                    };
                    for (key, p) in keys.into_iter().zip(ground) {
                        let cap = match lower {
                            Lower::ByExcess => p[1] - excess - margin,
                            Lower::Offending if p[1] <= road_y(p) - margin => continue,
                            Lower::Offending => p[1] - drop,
                        } as f32;
                        self.caps
                            .entry(key)
                            .and_modify(|c| *c = c.min(cap))
                            .or_insert(cap);
                    }
                }
            }
        }
    }
}

pub(crate) fn fit(w: &StreetWorld) -> HashMap<Key, f32> {
    let meta = &w.terrain.grid.meta;
    let mut fit = Fit {
        w,
        cell: meta.cell_size as f32,
        origin: [meta.origin_x as f32, meta.origin_z as f32],
        vertices: HashMap::new(),
        caps: HashMap::new(),
    };
    for (ei, g) in w.geoms.iter().enumerate().filter(|_| w.o.pavement_repairs) {
        let e = &w.plan.entries[ei];
        if w.city.segments[e.road].separated
            || !e.structure_ramps.is_empty()
            || e.structure_ends.iter().any(Option::is_some)
        {
            continue;
        }
        let offs = g.section_offsets(&w.o, e.half);
        for (i, &keep) in g.keep.iter().enumerate() {
            if !keep {
                continue;
            }
            let vertex = |i: usize, u: f64| {
                let [x, z] = g.stations[i].at(u);
                [x, g.pavement_y(&w.o, i, u, e.half), z].map(|v| f64::from(v as f32))
            };
            for u in offs.windows(2) {
                let [a, b, c, d] = [
                    vertex(i, u[0]),
                    vertex(i + 1, u[0]),
                    vertex(i + 1, u[1]),
                    vertex(i, u[1]),
                ];
                fit.road([a, b, c], w.o.marking_lift, Lower::ByExcess);
                fit.road([a, c, d], w.o.marking_lift, Lower::ByExcess);
            }
        }
    }
    if let Some(surface) = &w.surveyed_junction {
        for &face in &surface.pavement {
            fit.road(face.map(|p| p.map(|v| f64::from(v as f32))), w.o.marking_lift, Lower::ByExcess);
        }
    }
    if eo_data::one_ground::on() && w.o.pavement_repairs {
        for [a, b, c, d] in walk_faces(w) {
            fit.road([a, b, c], crate::ground::UNDER_PAVING_M, Lower::Offending);
            fit.road([a, c, d], crate::ground::UNDER_PAVING_M, Lower::Offending);
        }
    }
    fit.caps
}

/// Whether run `ei` is fitted at all (a separated carriageway and a structure's
/// stub or ramp keep their own ground).
fn fitted(w: &StreetWorld, ei: usize) -> bool {
    let e = &w.plan.entries[ei];
    !(w.city.segments[e.road].separated || !e.structure_ramps.is_empty() || e.structure_ends.iter().any(Option::is_some))
}

/// (`--one-ground`) Each run's walks and frontage as quads under their drawn
/// surface, per station span and side, as `mesh` lays them: the walk from the
/// kerb line (its kerb top, or the gutter's invert where a kerb ramp or a
/// driveway depresses it) to its back edge (`sidewalk_surface_y`, or the busier
/// walk it meets, `seams`), straight between them (the kerb top's fall is
/// steeper than the walk's, so the straight section lies under it); the
/// frontage at the back edge's height (it stands `frontageLiftM` over it) out
/// to `frontage_depth` at each station. Not where the side is clipped, the walk
/// yields, a site frontage follows its own ground, or the walk meets a busier
/// one (no frontage). The frontage depths are read on worker threads.
fn walk_faces(w: &StreetWorld) -> Vec<[Point; 4]> {
    let n = w.geoms.len();
    let threads = std::thread::available_parallelism().map_or(4, |t| t.get()).clamp(1, 16);
    let chunk = n.div_ceil(threads).max(1);
    std::thread::scope(|sc| {
        let jobs: Vec<_> = (0..n)
            .step_by(chunk)
            .map(|lo| {
                sc.spawn(move || {
                    let mut out = vec![];
                    for ei in (lo..(lo + chunk).min(n)).filter(|&ei| fitted(w, ei)) {
                        run_walk_faces(w, ei, &mut out);
                    }
                    out
                })
            })
            .collect();
        jobs.into_iter().flat_map(|j| j.join().expect("walk faces")).collect()
    })
}

fn run_walk_faces(w: &StreetWorld, ei: usize, out: &mut Vec<[Point; 4]>) {
    let o = &w.o;
    let e = &w.plan.entries[ei];
    let g = &w.geoms[ei];
    if g.stations.len() < 2 {
        return;
    }
    let half = e.half;
    for (k, side) in [(0usize, 1.0f64), (1, -1.0)] {
        let walk = e.walks[k];
        if !(walk >= o.min_sidewalk_width) {
            continue;
        }
        let met = |j: usize| g.walk_met(k, j, walk);
        let depth: Vec<f64> = g.stations.iter().enumerate().map(|(j, f)| if met(j) || e.site_frontage_lift(k, f.s).is_some() { 0.0 } else { w.frontage_depth(ei, f, side, walk) }).collect();
        for (i, &keep) in g.keep.iter().enumerate() {
            let (a, b) = (&g.stations[i], &g.stations[i + 1]);
            let mid = 0.5 * (a.s + b.s);
            if !keep || g.side_clipped(i, k, half) || e.walk_yield_spans[k].iter().any(|sp| mid >= sp[0] && mid <= sp[1]) {
                continue;
            }
            let at = |j: usize, u: f64, y: f64| -> Point {
                let [x, z] = g.stations[j].at(side * u);
                [x, y, z].map(|v| f64::from(v as f32))
            };
            let inner = |j: usize| {
                let d = g.datums[j];
                let low = g.dep[k][j] > 0.0 || crate::mesh::dep_at(&e.driveway_cuts[k], g.stations[j].s) > 0.0;
                if low { d - o.gutter_depth } else { o.curb_top_y(d) }
            };
            let wj = |j: usize| g.walk_at(k, j, walk);
            let back = |j: usize| g.walk_y[k].get(j).copied().filter(|y| y.is_finite()).unwrap_or_else(|| o.sidewalk_surface_y(g.datums[j], half + wj(j), w.half_at(ei, g.stations[j].s)));
            let (ha, hb) = (w.half_at(ei, a.s), w.half_at(ei, b.s));
            let (ea, eb) = (back(i), back(i + 1));
            out.push([at(i, ha, inner(i)), at(i + 1, hb, inner(i + 1)), at(i + 1, half + wj(i + 1), eb), at(i, half + wj(i), ea)]);
            let (fa, fb) = (depth[i], depth[i + 1]);
            if fa > o.frontage_step || fb > o.frontage_step {
                out.push([at(i, half + wj(i), ea), at(i + 1, half + wj(i + 1), eb), at(i + 1, half + wj(i + 1) + fb, eb), at(i, half + wj(i) + fa, ea)]);
            }
        }
    }
}
