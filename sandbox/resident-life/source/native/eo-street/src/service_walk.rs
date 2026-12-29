//! Survey ordinary sidewalks on a narrow service street that ends on a
//! through sidewalk without a junction. Driveways without walks already
//! have a separate fit. Never add pavement or change the XZ road footprint.
use crate::{Layer, StreetWorld, TileMesh};

#[derive(Debug)]
pub(crate) struct Landing {
    mouth: [f64; 2],
    along: [f64; 2],
    across: [f64; 2],
    start: f64,
    end: f64,
    pub(crate) width: f64,
    lift: f64,
    tilt: f64,
    // Distance from mouth, left edge correction and right edge correction.
    profile: Vec<(f64, [f64; 2])>,
}

impl Landing {
    pub(crate) fn fit(&self, mesh: &mut TileMesh, first: usize, a: f64, b: f64, edge: [f64; 2]) {
        if a >= self.start.max(self.end) || b <= self.start.min(self.end) {
            return;
        }
        let middle = ((a + b) * 0.5 - self.start).abs();
        let Some(section) = self
            .profile
            .windows(2)
            .find(|p| middle >= p[0].0 && middle < p[1].0)
        else {
            return;
        };
        let (s0, from) = section[0];
        let (s1, to) = section[1];
        for (p, n) in mesh.positions[first..]
            .iter_mut()
            .zip(&mut mesh.normals[first..])
        {
            let x = p[0] as f64 - self.mouth[0];
            let z = p[2] as f64 - self.mouth[1];
            let u = self.across[0] * x + self.across[1] * z;
            let s = self.along[0] * x + self.along[1] * z;
            // Leave site frontage, bank toes and vertical skirt feet
            // attached to terrain. Only their top seam moves with the walk.
            if u.abs() >= self.width - 0.001 {
                let station = self.start + s * (self.end - self.start).signum();
                let f = ((station - a) / (b - a)).clamp(0., 1.);
                let before = edge[0] * (1. - f) + edge[1] * f;
                if u.abs() > self.width + 0.001 || (p[1] as f64 - before).abs() > 0.02 {
                    continue;
                }
            }
            // Bilinear displacement and inverse-transpose normal.
            let t = ((s - s0) / (s1 - s0)).clamp(0., 1.);
            let w = (0.5 + 0.5 * u / self.width).clamp(0., 1.);
            let at = |c: [f64; 2]| c[0] * (1. - w) + c[1] * w;
            p[1] += ((1. - t) * at(from) + t * at(to)) as f32;
            let du = ((1. - t) * (from[1] - from[0]) + t * (to[1] - to[0])) / (2. * self.width);
            let ds = (at(to) - at(from)) / (s1 - s0);
            let slope = |i: usize| (self.across[i] * du + self.along[i] * ds) as f32;
            let v = [n[0] - slope(0) * n[1], n[1], n[2] - slope(1) * n[1]];
            let len = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
            if len > 1e-8 {
                *n = v.map(|a| a / len);
            }
        }
    }
}

impl StreetWorld {
    /// Opt-in on a stationary delivery. Read only the receiver geometry,
    /// then install all fits together before the surface queries begin.
    pub fn fit_service_walks(&mut self) -> Vec<(usize, usize, usize, f64, f64)> {
        self.service_walks.clear();
        let mut fits = std::collections::HashMap::<_, Vec<_>>::new();
        let mut report = vec![];
        for (i, e) in self.plan.entries.iter().enumerate() {
            if !self.o.pavement_repairs
                || e.highway != "service"
                || e.half > 2.
                || e.structure_leg.is_some()
                || self.city.segments[e.road].separated
                || e.walks
                    .iter()
                    .any(|&w| w < self.o.min_sidewalk_width || w > 1.5)
                || self.geoms[i].driveways.is_some()
                || e.yield_spans.is_empty()
            {
                continue;
            }
            for end in 0..2 {
                if let Some((owner, fit)) = self.service_landing(i, end) {
                    if fits.get(&i).is_some_and(|old| {
                        old.iter().any(|other: &Landing| {
                            fit.start.min(fit.end) < other.start.max(other.end)
                                && fit.start.max(fit.end) > other.start.min(other.end)
                        })
                    }) {
                        continue;
                    }
                    report.push((i, end, owner, fit.lift, fit.tilt));
                    fits.entry(i).or_default().push(fit);
                }
            }
        }
        self.service_walks = fits;
        self.paving_cache.clear();
        self.surface_cache.clear();
        self.mesh_cache.clear();
        self.drawn_cache.clear();
        self.overlay_cache.clear();
        self.streetscape_cache.clear();
        self.switchback_tile_candidates.lock().unwrap().clear();
        report
    }

    /// A narrow service sidewalk is a poor place to wait. Identify
    /// connectors across its fitted mouth for the resident route survey.
    pub fn crosses_service_walk(&self, a: [f64; 2], b: [f64; 2]) -> bool {
        self.service_walks.values().flatten().any(|fit| {
            let project = |p: [f64; 2], axis: [f64; 2]| {
                (p[0] - fit.mouth[0]) * axis[0] + (p[1] - fit.mouth[1]) * axis[1]
            };
            let u = project(a, fit.along);
            let v = project(b, fit.along);
            if u * v > 0. || (v - u).abs() < 0.01 {
                return false;
            }
            let t = u / (u - v);
            (project(a, fit.across) * (1. - t) + project(b, fit.across) * t).abs()
                <= fit.width + 0.05
        })
    }

    fn service_landing(&self, i: usize, end: usize) -> Option<(usize, Landing)> {
        let e = &self.plan.entries[i];
        if [e.approach_start, e.approach_end][end].is_some() || e.structure_ends[end].is_some() {
            return None;
        }
        let g = &self.geoms[i];
        let j = if end == 0 {
            g.keep.iter().position(|&k| k)?
        } else {
            g.keep.iter().rposition(|&k| k)? + 1
        };
        let f = g.stations[j];
        let boundary = if end == 0 {
            e.yield_spans.first()?[1]
        } else {
            e.yield_spans.last()?[0]
        };
        if (f.s - boundary).abs() > 1e-4
            || (f.miter - 1.).abs() > 1e-5
            || g.dep.iter().any(|v| v[j] > 0.)
        {
            return None;
        }
        let sign = if end == 0 { 1. } else { -1. };
        let along = [sign * f.tx, sign * f.tz];
        let k = ((f.x / 32.).floor() as i32, (f.z / 32.).floor() as i32);
        let mut candidates = vec![];
        for &index in self.road_cells.get(&k)? {
            let (owner, a, b, half) = self.road_pieces[index as usize];
            let main = &self.plan.entries[owner as usize];
            if main.highway == "service"
                || main.structure_leg.is_some()
                || self.city.segments[main.road].separated
                || half <= e.half
            {
                continue;
            }
            let (x, z) = (b[0] - a[0], b[1] - a[1]);
            let len = x.hypot(z);
            if len < 1e-4 || (x * f.tx + z * f.tz).abs() > 0.1 * len {
                continue;
            }
            let axis = ((f.x - a[0]) * x + (f.z - a[1]) * z) / len;
            if !(0.0..=len).contains(&axis) {
                continue;
            }
            let side = ((f.x - a[0]) * z - (f.z - a[1]) * x) / len;
            let reach = half + main.walks[usize::from(side < 0.)];
            if (side.abs() - reach).abs() > 0.08 {
                continue;
            }
            candidates.push(owner as usize);
        }
        candidates.sort_unstable();
        candidates.dedup();
        let [owner] = candidates.as_slice() else {
            return None;
        };
        let (_, paving) = self.receiver_paving(*owner, crate::tile_key(f.x, f.z));
        // The projected mouth can coincide with a triangle boundary.
        // Sample a narrow strip on the receiving side of the joint.
        let elevation = |u: f64| -> Option<f64> {
            let [x, z] = f.at(u);
            let mut heights = vec![];
            for back in [0.04, 0.10] {
                let h = paving.layered_heights(x - back * along[0], z - back * along[1]);
                let y = h.iter().find(|q| q.1 == Layer::Sidewalk)?.0;
                if !y.is_finite()
                    || h.iter()
                        .any(|q| q.1 != Layer::Sidewalk || (q.0 - y).abs() > 0.02)
                {
                    return None;
                }
                heights.push(y);
            }
            ((heights[0] - heights[1]).abs() <= 0.01).then_some(heights[0])
        };
        let width = e.half + e.walks[0].max(e.walks[1]);
        let edge = |u: f64| self.o.sidewalk_surface_y(g.datums[j], u, e.half);
        let left = -(e.half + 0.5 * e.walks[1]);
        let right = e.half + 0.5 * e.walks[0];
        let l = elevation(left)? - edge(left);
        let r = elevation(right)? - edge(right);
        let tilt = (r - l) / (right - left);
        let lift = l - tilt * left;
        let peak = lift.abs() + tilt.abs() * width;
        if !(0.08..=0.4).contains(&peak) || tilt.abs() > 0.125 {
            return None;
        }
        for k in -10..=10 {
            let u = if k < 0 {
                e.half + e.walks[1]
            } else {
                e.half + e.walks[0]
            } * k as f64
                / 10.;
            let correction = elevation(u)? - edge(u);
            if (correction - lift - tilt * u).abs() > 0.025 {
                return None;
            }
        }
        let limit = self.o.ramp_running_slope_max;
        let mut correction = [lift - width * tilt, lift + width * tilt];
        let mut profile = vec![(0., correction)];
        let mut index = j;
        loop {
            let span = if end == 0 {
                index
            } else {
                index.checked_sub(1)?
            };
            if !*g.keep.get(span)? {
                return None;
            }
            index = if end == 0 { span + 1 } else { span };
            let h = g.stations[index];
            let d = (h.s - f.s).abs();
            if d > 0.5 * e.length
                || (h.tx - f.tx).abs() + (h.tz - f.tz).abs() > 1e-5
                || g.dep.iter().any(|v| v[index] > 0.)
            {
                return None;
            }
            // Spend only the grade available on THIS span. Carry any
            // remaining correction to the next span, independently at
            // each edge. Both the original and finished slopes matter.
            let ds = g.stations[span + 1].s - g.stations[span].s;
            let grade = sign * (g.datums[span + 1] - g.datums[span]) / ds;
            if ds <= 1e-5 || !grade.is_finite() || grade.abs() > limit {
                return None;
            }
            let bound = limit.min(peak * 0.5);
            let low = (grade - limit).max(-bound) * ds;
            let high = (grade + limit).min(bound) * ds;
            for delta in &mut correction {
                *delta -= delta.clamp(low, high);
            }
            profile.push((d, correction));
            if correction == [0., 0.] {
                return Some((
                    *owner,
                    Landing {
                        mouth: [f.x, f.z],
                        along,
                        across: [f.nx, f.nz],
                        start: f.s,
                        end: h.s,
                        width,
                        lift,
                        tilt,
                        profile,
                    },
                ));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mouth_follows_receiver_without_moving_anchors_or_opposite_end() {
        for s in [-1., 1.] {
            let fit = Landing {
                mouth: [0., 0.],
                along: [s, 0.],
                across: [0., 1.],
                start: 5.,
                end: 5. + 5. * s,
                width: 2.5,
                lift: 0.1,
                tilt: -0.06,
                profile: vec![(0., [0.25, -0.05]), (5., [0., 0.])],
            };
            let mut mesh = TileMesh::default();
            let end = (5. * s) as f32;
            mesh.positions = vec![
                [0., 3., 0.],
                [0., 3., 2.],
                [0., 3., -2.],
                [end, 3., -2.],
                [0., 1., 2.5],
                [0., 3., 2.8],
                [end * 0.5, 3., 0.],
            ];
            mesh.normals = vec![[0., 1., 0.]; mesh.positions.len()];
            let original = mesh.positions.clone();
            fit.fit(
                &mut mesh,
                1,
                fit.start.min(fit.end),
                fit.start.max(fit.end),
                [3., 3.],
            );
            for (i, p) in mesh.positions.iter().enumerate() {
                assert_eq!([p[0], p[2]], [original[i][0], original[i][2]]);
                assert!((p[1] - [3., 2.98, 3.22, 3., 1., 3., 3.05][i]).abs() < 1e-5);
                let [x, y, z] = mesh.normals[i];
                assert!((x * x + y * y + z * z - 1.).abs() < 1e-6 && y > 0.);
            }
        }
    }
}
