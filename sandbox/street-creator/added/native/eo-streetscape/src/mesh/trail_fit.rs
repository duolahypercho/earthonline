//! Grade the bend on the triangles the walker actually crosses. Directly
//! projecting a hairpin's two sides onto the nearest leg can introduce a
//! step where the nearest arm changes, even on an otherwise smooth hill.
use super::{Trail, fade};
use crate::geom2d::{
    P2, add, cross, dist, dot, normalize, right_normal, sample_polyline, scale, sub,
};

/// A linear combination of mesh heights evaluated at one or two points.
struct Constraint {
    terms: Vec<(usize, f64)>,
    low: f64,
    high: f64,
}

impl Constraint {
    fn value(&self, heights: &[f64]) -> f64 {
        self.terms.iter().map(|&(i, w)| w * heights[i]).sum()
    }

    fn apply(&self, heights: &mut [f64], freedom: &[f64]) {
        let here = self.value(heights);
        let excess = here - here.clamp(self.low, self.high);
        if excess.abs() < 1e-6 {
            return;
        }
        let denom: f64 = self.terms.iter().map(|&(i, w)| w * w * freedom[i]).sum();
        if denom > 1e-10 {
            for &(i, w) in &self.terms {
                heights[i] -= excess * w * freedom[i] / denom;
            }
        }
    }
}

fn sample(vertices: &[P2], tris: &[[usize; 3]], p: P2) -> Option<Vec<(usize, f64)>> {
    for &[i, j, k] in tris {
        let a = vertices[i];
        let ab = sub(vertices[j], a);
        let ac = sub(vertices[k], a);
        let det = cross(ab, ac);
        if det.abs() <= 1e-10 {
            continue;
        }
        let u = cross(sub(p, a), ac) / det;
        let v = cross(ab, sub(p, a)) / det;
        if u >= -1e-6 && v >= -1e-6 && u + v <= 1.0 + 1e-6 {
            return Some(vec![(i, 1.0 - u - v), (j, u), (k, v)]);
        }
    }
    None
}

fn difference(a: &[(usize, f64)], b: &[(usize, f64)], max: f64) -> Constraint {
    let mut terms = a.to_vec();
    for &(i, w) in b {
        if let Some(entry) = terms.iter_mut().find(|e| e.0 == i) {
            entry.1 -= w;
        } else {
            terms.push((i, -w));
        }
    }
    Constraint {
        terms,
        low: -max,
        high: max,
    }
}

fn error(rows: &[Constraint], ys: &[f64]) -> f64 {
    rows.iter()
        .map(|row| {
            let v = row.value(ys);
            (v - v.clamp(row.low, row.high)).abs()
        })
        .fold(0.0, f64::max)
}

impl Trail<'_> {
    pub(in crate::mesh) fn smooth(
        &self,
        vertices: &[P2],
        tris: &[[usize; 3]],
        heights: &mut [f64],
        cuts: &[Vec<P2>],
    ) {
        let half = self.half_width;
        let total = *self.stations.last().unwrap();
        for (i, triple) in self.line.windows(3).enumerate() {
            let before = normalize(sub(triple[1], triple[0]));
            let after = normalize(sub(triple[2], triple[1]));
            // A steep hillside can also produce a diagonal ledge at a
            // moderate bend, where the incoming tread meets the exit.
            if dot(before, after) >= 0.8 {
                continue;
            }
            let turn = triple[1];
            let mid = self.stations[i + 1];
            let radius = 10.0 * half;
            let freedom = vertices
                .iter()
                .map(|&p| {
                    let d = dist(turn, p);
                    if d >= radius {
                        return 0.0;
                    }
                    self.freedom(p, cuts) * fade(0.0, 3.0 * half, radius - d).powi(2)
                })
                .collect::<Vec<_>>();
            let start = (mid - 8.0 * half).max(0.0);
            let end = (mid + 8.0 * half).min(total);
            let mut transverse = Vec::new();
            let mut grade = Vec::new();
            let mut center = Vec::new();
            let mut prior: Option<(f64, Vec<(usize, f64)>)> = None;
            let mut s = start;
            while s <= end {
                let (p, dir) = sample_polyline(self.line, self.stations, s);
                let n = scale(right_normal(dir), half * 0.82);
                if let (Some(left), Some(right), Some(midpoint)) = (
                    sample(vertices, tris, sub(p, n)),
                    sample(vertices, tris, add(p, n)),
                    sample(vertices, tris, p),
                ) {
                    let max_cross = if (s - mid).abs() <= 5.0 * half {
                        0.048
                    } else {
                        0.068
                    };
                    transverse.push(difference(&left, &right, 2.0 * 0.82 * half * max_cross));
                    if let Some((last, row)) = prior.take() {
                        if s - last <= 0.75 {
                            grade.push(difference(&midpoint, &row, (s - last) * 0.24));
                        }
                    }
                    prior = Some((s, midpoint.clone()));
                    let y = midpoint.iter().map(|&(k, w)| heights[k] * w).sum::<f64>();
                    center.push(Constraint {
                        terms: midpoint,
                        low: y - 0.15,
                        high: y + 0.15,
                    });
                }
                s += 0.10;
            }

            let before = error(&transverse, heights);
            if before < 0.01 {
                continue;
            }
            let mut candidate = heights.to_vec();
            // Project conflicts in a fixed order. Never move a locked
            // connection, and cap both the cut and fill at the trail edge.
            for _ in 0..80 {
                for row in transverse.iter().chain(&grade).chain(&center) {
                    row.apply(&mut candidate, &freedom);
                }
                for (u, &v) in candidate.iter_mut().zip(heights.iter()) {
                    *u = u.clamp(v - 0.32, v + 0.32);
                }
            }
            if error(&transverse, &candidate) < before
                && error(&grade, &candidate) <= error(&grade, heights) + 0.005
                && error(&center, &candidate) <= 0.005
            {
                heights.copy_from_slice(&candidate);
            }
        }
        self.moderate_spikes(vertices, tris, heights, cuts);
        self.balance_edges(vertices, tris, heights, cuts);
    }

    /// A short inside edge can still be pitched after two neighboring
    /// bends have shared an elevation correction. Fit the remaining banks
    /// together, sampling both shoulders and limiting changes to the spine.
    fn balance_edges(
        &self,
        vertices: &[P2],
        tris: &[[usize; 3]],
        heights: &mut [f64],
        cuts: &[Vec<P2>],
    ) {
        let mut banks = Vec::new();
        let mut grade = Vec::new();
        let mut pins = Vec::new();
        let mut severe = false;
        let half = self.half_width;
        let mut last_end: f64 = 0.0;
        for (i, triple) in self.line.windows(3).enumerate() {
            let a = normalize(sub(triple[1], triple[0]));
            let b = normalize(sub(triple[2], triple[1]));
            if dot(a, b) >= 0.8 {
                continue;
            }
            let turn = self.stations[i + 1];
            let start = (turn - 7.0 * half).max(last_end);
            let end = (turn + 7.0 * half).min(*self.stations.last().unwrap());
            last_end = end;
            let mut prior: Option<(f64, Vec<(usize, f64)>)> = None;
            let mut s = start;
            while s <= end {
                let (p, dir) = sample_polyline(self.line, self.stations, s);
                if let Some(mid) = sample(vertices, tris, p) {
                    let y = mid.iter().map(|&(k, w)| heights[k] * w).sum::<f64>();
                    pins.push(Constraint {
                        terms: mid.clone(),
                        low: y - 0.04,
                        high: y + 0.04,
                    });
                    if let Some((t, row)) = prior.take() {
                        let mut q = difference(&mid, &row, 0.0);
                        let limit = q.value(heights).abs().max((s - t) * 0.22);
                        q.low = -limit;
                        q.high = limit;
                        grade.push(q);
                    }
                    prior = Some((s, mid));
                    for frac in [0.75, 0.90] {
                        let offset = scale(right_normal(dir), half * frac);
                        if let (Some(left), Some(right)) = (
                            sample(vertices, tris, sub(p, offset)),
                            sample(vertices, tris, add(p, offset)),
                        ) {
                            let span = 2.0 * half * frac;
                            let row = difference(&left, &right, span * 0.068);
                            severe |= row.value(heights).abs() > span * 0.08;
                            banks.push(row);
                        }
                    }
                } else {
                    prior = None;
                }
                s += 0.05;
            }
        }
        if !severe {
            return;
        }
        let mut freedom = vec![0.0; vertices.len()];
        for row in banks.iter().chain(&pins) {
            for &(i, _) in &row.terms {
                if freedom[i] == 0.0 {
                    freedom[i] = self.freedom(vertices[i], cuts);
                }
            }
        }
        let mut fit = heights.to_vec();
        for _ in 0..60 {
            for row in banks.iter().chain(&grade).chain(&pins) {
                row.apply(&mut fit, &freedom);
            }
            for (v, &base) in fit.iter_mut().zip(heights.iter()) {
                *v = v.clamp(base - 0.06, base + 0.06);
            }
            if error(&banks, &fit) < 0.0001 && error(&grade, &fit) < 0.0001 {
                break;
            }
        }
        if error(&banks, &fit) < error(&banks, heights)
            && error(&grade, &fit) < 0.001
            && error(&pins, &fit) < 0.001
        {
            heights.copy_from_slice(&fit);
        }
    }

    /// Only correct short, resolved spikes above the grade of the sampled
    /// terrain. Hold the profile at each source node and preserve the
    /// existing crossfall and each separately meshed curb connection.
    fn moderate_spikes(
        &self,
        vertices: &[P2],
        tris: &[[usize; 3]],
        heights: &mut [f64],
        cuts: &[Vec<P2>],
    ) {
        for pair in self.stations.windows(2) {
            let length = pair[1] - pair[0];
            if !(1.0..=12.0).contains(&length) {
                continue;
            }
            let steps = (length / 0.25).ceil() as usize;
            let step = length / steps as f64;
            let mut grade = Vec::new();
            let mut transverse = Vec::new();
            let mut pins = Vec::new();
            let mut prior: Option<(Vec<(usize, f64)>, f64)> = None;
            for k in 0..=steps {
                let s = pair[0] + k as f64 * step;
                let (p, dir) = sample_polyline(self.line, self.stations, s);
                let Some(center) = sample(vertices, tris, p) else {
                    prior = None;
                    continue;
                };
                let ground = self.terrain.sample_street_datum(p[0], p[1]);
                if let Some((last, base)) = prior.take() {
                    let mut constraint = difference(&center, &last, 0.0);
                    let rise = ground - base;
                    let delta = constraint.value(heights);
                    let limit = rise.abs() + step * 0.04;
                    if delta.abs() > limit + step * 0.03 && delta.abs() > step * 0.18 {
                        constraint.low = -limit;
                        constraint.high = limit;
                    } else {
                        let keep = limit.max(delta.abs() + 0.003);
                        constraint.low = -keep;
                        constraint.high = keep;
                    }
                    grade.push(constraint);
                }
                if k == 0 || k == steps {
                    let y = center.iter().map(|&(idx, w)| heights[idx] * w).sum::<f64>();
                    pins.push(Constraint {
                        terms: center.clone(),
                        low: y - 0.002,
                        high: y + 0.002,
                    });
                }
                prior = Some((center, ground));
                let offset = scale(right_normal(dir), self.half_width * 0.82);
                if let (Some(lhs), Some(rhs)) = (
                    sample(vertices, tris, sub(p, offset)),
                    sample(vertices, tris, add(p, offset)),
                ) {
                    let mut row = difference(&lhs, &rhs, 0.0);
                    let limit = row.value(heights).abs().max(0.12 * self.half_width);
                    row.low = -limit;
                    row.high = limit;
                    transverse.push(row);
                }
            }
            let initial = error(&grade, heights);
            if initial < 0.01 || pins.len() != 2 {
                continue;
            }
            let mut freedom = vec![0.0; heights.len()];
            for row in grade.iter().chain(&transverse) {
                for &(i, _) in &row.terms {
                    freedom[i] = self.freedom(vertices[i], cuts);
                }
            }
            let mut candidate = heights.to_vec();
            for _ in 0..64 {
                for row in grade.iter().chain(&transverse).chain(&pins) {
                    row.apply(&mut candidate, &freedom);
                }
                for (v, &start) in candidate.iter_mut().zip(heights.iter()) {
                    *v = v.clamp(start - 0.10, start + 0.10);
                }
            }
            if error(&grade, &candidate) < initial * 0.75
                && error(&pins, &candidate) < 0.002
                && error(&transverse, &candidate) < 0.01
            {
                heights.copy_from_slice(&candidate);
            }
        }
    }
}
