// SPDX-License-Identifier: Apache-2.0
//! Pose weights from radial basis interpolation. Fit once when importing,
//! then reuse one pair of work buffers across all the active solvers.
use super::reader::{Layers, Mapping, Reader, check};
use anyhow::{Context, Result, ensure};

#[derive(Default)]
pub(super) struct Network {
    levels: Mapping,
    solvers: Vec<Solver>,
    poses: Vec<Pose>,
    pub extra: usize,
    pub scratch: usize,
}

struct Pose {
    scale: f32,
    drivers: Vec<u16>,
    sinks: Vec<(u16, f32)>,
}

struct Solver {
    controls: Vec<u16>,
    poses: Vec<u16>,
    points: Vec<f32>,
    kernel: Kernel,
    inverse: Option<Vec<f32>>,
    threshold: f32,
    unconditional: bool,
}

struct Kernel {
    distance: u16,
    axis: usize,
    function: u16,
    radius: f32,
}

impl Kernel {
    fn convert(&self, values: &mut [f32]) {
        if self.distance < 2 {
            return;
        }
        let i = self.axis;
        let j = (i + 1) % 3;
        let k = (i + 2) % 3;
        for q in values.chunks_exact_mut(4) {
            let (u, v, w, r) = (q[i], q[j], q[k], q[3]);
            let norm = (u * u + r * r).sqrt();
            if norm == 0. {
                // The axial rotation is undefined on a perpendicular half-turn.
                // Choose zero twist, retaining the full swing.
                if self.distance == 3 {
                    q.copy_from_slice(&[0., 0., 0., 1.]);
                }
            } else if self.distance == 2 {
                q[i] = 0.;
                q[j] = (r * v - u * w) / (-norm);
                q[k] = (r * w + u * v) / (-norm);
                q[3] = -norm;
            } else {
                q[i] = u / norm;
                q[j] = 0.;
                q[k] = 0.;
                q[3] = r / norm;
            }
        }
    }

    fn distance(&self, a: &[f32], b: &[f32]) -> f32 {
        if self.distance == 0 {
            return a
                .iter()
                .zip(b)
                .map(|(x, y)| (x - y) * (x - y))
                .sum::<f32>()
                .sqrt();
        }
        let mut sum = 0.;
        for (x, y) in a.chunks_exact(4).zip(b.chunks_exact(4)) {
            let d = if self.distance == 3 {
                let angle = |q: &[f32]| {
                    use std::f32::consts::{PI, TAU};
                    let t = 2. * q[self.axis].atan2(q[3]);
                    if t > PI {
                        t - TAU
                    } else if t < -PI {
                        t + TAU
                    } else {
                        t
                    }
                };
                angle(x) - angle(y)
            } else {
                let dot = x[0] * y[0] + x[1] * y[1] + x[2] * y[2] + x[3] * y[3];
                (2. * (dot * dot) - 1.).clamp(-1., 1.).acos()
            };
            sum += d * d;
        }
        sum.sqrt()
    }

    fn weight(&self, a: &[f32], b: &[f32]) -> f32 {
        let d = self.distance(a, b);
        let t = d / self.radius;
        match self.function {
            0 => (-d / (self.radius * self.radius)).exp(),
            1 => (-2. * t).exp(),
            2 => (1. - t).max(0.),
            3 => (1. - t.powi(3)).max(0.),
            _ => (1. - t.powi(5)).max(0.),
        }
    }
}

// Pivot in double precision. The interpolative network needs only small
// matrices and does this once per source, outside the animation loop.
fn inverse(n: usize, entry: impl Fn(usize, usize) -> f32) -> Result<Vec<f32>> {
    let stride = 2 * n;
    let mut rows = vec![0f64; n * stride];
    for i in 0..n {
        for j in 0..n {
            rows[i * stride + j] = f64::from(entry(i, j));
        }
        rows[i * stride + n + i] = 1.;
    }
    for c in 0..n {
        let key = |i: usize| rows[i * stride + c].abs();
        let pivot = (c..n)
            .max_by(|&i, &j| key(i).total_cmp(&key(j)))
            .context("empty basis")?;
        ensure!(key(pivot) > 1e-12, "degenerate radial basis");
        if pivot != c {
            for k in 0..stride {
                rows.swap(c * stride + k, pivot * stride + k);
            }
        }
        let pivot = rows[c * stride + c];
        for k in c..stride {
            rows[c * stride + k] /= pivot;
        }
        for i in 0..n {
            if i == c {
                continue;
            }
            let v = rows[i * stride + c];
            if v == 0. {
                continue;
            }
            for k in c..stride {
                rows[i * stride + k] -= rows[c * stride + k] * v;
            }
        }
    }
    let data: Vec<_> = rows
        .chunks_exact(stride)
        .flat_map(|r| r[n..].iter().map(|&v| v as f32))
        .collect();
    ensure!(
        data.iter().all(|x| x.is_finite()),
        "invalid radial coefficients"
    );
    Ok(data)
}

impl Solver {
    fn read(data: &mut Reader<'_>, raw: usize, degrees: bool, work: &mut usize) -> Result<Self> {
        let mut r = data.section()?;
        let _name = r.text()?;
        let controls = r.ids()?;
        check(&controls, raw)?;
        let poses = r.ids()?;
        let mut points = r.numbers()?;
        let radius = r.scalar()?;
        let threshold = r.scalar()?;
        let method = r.u16()?;
        let auto = r.u16()?;
        let distance = r.u16()?;
        let normalize = r.u16()?;
        let function = r.u16()?;
        let axis = usize::from(r.u16()?);
        r.end()?;
        ensure!(
            distance <= 3
                && normalize <= 1
                && function <= 4
                && axis < 3
                && method <= 1
                && auto <= 1
                && threshold >= 0.,
            "unsupported radial solver"
        );
        let dim = controls.len();
        let n = poses.len();
        ensure!(
            (1..=128).contains(&n)
                && (1..=128).contains(&dim)
                && (distance == 0 || dim % 4 == 0)
                && points.len() == dim * n,
            "invalid radial targets"
        );
        *work = work
            .checked_sub(n * n * (dim + n))
            .context("excessive radial compute")?;
        let mut kernel = Kernel {
            distance,
            axis,
            function,
            radius: if degrees { radius.to_radians() } else { radius },
        };
        for p in points.chunks_exact_mut(dim) {
            kernel.convert(p);
        }
        let point = |i: usize| &points[i * dim..(i + 1) * dim];
        if auto == 0 {
            ensure!(n >= 2, "automatic radius requires two points");
            let mut sum = 0.;
            for i in 0..n {
                for j in i + 1..n {
                    sum += kernel.distance(point(i), point(j));
                }
            }
            kernel.radius = sum / ((n * (n - 1) / 2) as f32);
        }
        ensure!(
            kernel.radius > 0. && kernel.radius.is_finite(),
            "invalid kernel radius"
        );
        let inverse = if method == 1 {
            Some(inverse(n, |i, j| kernel.weight(point(i), point(j)))?)
        } else {
            None
        };
        Ok(Self {
            controls,
            poses,
            points,
            kernel,
            inverse,
            threshold,
            unconditional: normalize == 1,
        })
    }

    fn apply(&self, table: &[Pose], controls: &mut [f32], scratch: &mut [f32]) {
        let dim = self.controls.len();
        let n = self.poses.len();
        let (input, temp) = scratch.split_at_mut(dim);
        let (basis, rest) = temp.split_at_mut(n);
        let weights = &mut rest[..n];
        for (dst, &src) in input.iter_mut().zip(&self.controls) {
            *dst = controls[src as usize];
        }
        self.kernel.convert(input);
        for (x, p) in basis.iter_mut().zip(self.points.chunks_exact(dim)) {
            *x = self.kernel.weight(p, input);
        }
        if let Some(matrix) = &self.inverse {
            for (w, row) in weights.iter_mut().zip(matrix.chunks_exact(n)) {
                *w = row
                    .iter()
                    .zip(basis.iter())
                    .map(|(&a, &b)| a * b)
                    .sum::<f32>()
                    .clamp(0., 1.);
            }
        } else {
            weights.copy_from_slice(basis);
        }
        let total: f32 = weights.iter().sum();
        let scale = if total > 1. || (self.unconditional && total > 0.) {
            1. / total
        } else {
            1.
        };
        for &id in &self.poses {
            for &(out, _) in &table[id as usize].sinks {
                controls[out as usize] = 0.;
            }
        }
        for (&id, &w) in self.poses.iter().zip(weights.iter()) {
            let pose = &table[id as usize];
            let contribution = w * scale * pose.scale;
            if contribution <= self.threshold {
                continue;
            }
            let input: f32 = pose.drivers.iter().map(|&i| controls[i as usize]).product();
            for &(out, gain) in &pose.sinks {
                controls[out as usize] += gain * contribution * input;
            }
        }
    }
}

impl Network {
    pub fn read(
        layers: &Layers<'_>,
        raw: usize,
        psds: usize,
        lods: usize,
        degrees: bool,
    ) -> Result<Self> {
        let Some(mut r) = layers.optional(b"rbfb")? else {
            ensure!(layers.optional(b"rbfe")?.is_none(), "orphan pose controls");
            return Ok(Self::default());
        };
        let levels = r.mapping()?;
        let mut work = 32 << 20;
        let n = r.count(4096)?;
        let solvers = (0..n)
            .map(|_| Solver::read(&mut r, raw, degrees, &mut work))
            .collect::<Result<Vec<_>>>()?;
        levels.validate(lods, n)?;
        let mut poses = Vec::new();
        for _ in 0..r.count(u16::MAX.into())? {
            let _name = r.text()?;
            poses.push(Pose {
                scale: r.scalar()?,
                drivers: Vec::new(),
                sinks: Vec::new(),
            });
        }
        r.end()?;
        let mut extra = 0;
        if let Some(mut ext) = layers.optional(b"rbfe")? {
            extra = ext.names()?.len();
            ensure!(
                ext.count(u16::MAX.into())? == poses.len(),
                "pose behavior length"
            );
            for p in &mut poses {
                p.drivers = ext.ids()?;
                check(&p.drivers, raw + psds + extra)?;
                let dest = ext.ids()?;
                check(&dest, raw + psds + extra)?;
                let gain = ext.numbers()?;
                ensure!(gain.len() == dest.len(), "pose output weights");
                p.sinks = dest.into_iter().zip(gain).collect();
            }
            ext.end()?;
        } else {
            ensure!(poses.is_empty(), "missing radial pose outputs");
        }
        let mut scratch = 0;
        for s in &solvers {
            check(&s.poses, poses.len())?;
            scratch = scratch.max(s.controls.len() + 2 * s.poses.len());
        }
        Ok(Self {
            levels,
            solvers,
            poses,
            extra,
            scratch,
        })
    }

    /// Export just the six swing samples and the five non-neutral outputs of
    /// a calf driver. The existing reader has already fitted the interpolant.
    pub(super) fn calf(&self, start: usize) -> Result<(super::knee::Curve, [u16; 5])> {
        let mut matching = self
            .levels
            .at(0)
            .iter()
            .map(|&i| &self.solvers[i as usize])
            .filter(|s| s.controls.iter().map(|&i| i as usize).eq(start..start + 4));
        let s = matching.next().context("missing calf solver")?;
        ensure!(
            matching.next().is_none()
                && s.poses.len() == 6
                && s.kernel.distance == 2
                && s.kernel.axis == 0
                && s.kernel.function == 0
                && s.unconditional
                && s.inverse.is_some(),
            "unsupported calf solver"
        );
        let mut channels = [0; 6];
        for (out, &index) in channels.iter_mut().zip(&s.poses) {
            let p = &self.poses[index as usize];
            ensure!(
                p.scale == 1. && p.drivers.is_empty() && p.sinks.len() == 1 && p.sinks[0].1 == 1.,
                "unsupported calf output"
            );
            *out = p.sinks[0].0;
        }
        ensure!(
            (0..6).all(|i| !channels[..i].contains(&channels[i]))
                && self
                    .levels
                    .at(0)
                    .iter()
                    .map(|&i| &self.solvers[i as usize])
                    .filter(|other| !std::ptr::eq(*other, s))
                    .flat_map(|other| other.poses.iter())
                    .flat_map(|&id| self.poses[id as usize].sinks.iter())
                    .all(|&(id, _)| !channels[1..].contains(&id)),
            "shared calf output"
        );
        let inverse = s.inverse.as_ref().context("missing calf interpolant")?;
        let curve = super::knee::Curve {
            samples: std::array::from_fn(|i| std::array::from_fn(|j| s.points[i * 4 + j])),
            inverse: std::array::from_fn(|i| std::array::from_fn(|j| inverse[i * 6 + j])),
            radius: s.kernel.radius,
            threshold: s.threshold,
        };
        Ok((curve, channels[1..].try_into().unwrap()))
    }

    pub fn apply(&self, lod: usize, controls: &mut [f32], scratch: &mut [f32]) {
        for &i in self.levels.at(lod) {
            self.solvers[i as usize].apply(&self.poses, controls, scratch);
        }
    }
}

impl super::knee::Curve {
    fn kernel(&self) -> Kernel {
        Kernel {
            distance: 2,
            axis: 0,
            function: 0,
            radius: self.radius,
        }
    }

    pub(super) fn validate(&self) -> Result<()> {
        ensure!(
            (0.25..=2.).contains(&self.radius)
                && (0.0..=0.01).contains(&self.threshold)
                && self
                    .samples
                    .iter()
                    .all(|&p| p[0] == 0. && glam::Quat::from_array(p).is_normalized())
                && self.samples[0][3].abs() > 0.99999
                && self.inverse.iter().flatten().all(|v| v.abs() < 32.),
            "invalid calf coefficients"
        );
        let kernel = self.kernel();
        for (i, row) in self.inverse.iter().enumerate() {
            for (j, p) in self.samples.iter().enumerate() {
                let value: f32 = row
                    .iter()
                    .zip(&self.samples)
                    .map(|(&x, q)| x * kernel.weight(q, p))
                    .sum();
                ensure!(
                    (value - if i == j { 1. } else { 0. }).abs() < 0.002,
                    "wrong calf interpolant"
                );
            }
        }
        Ok(())
    }

    pub(super) fn weights(&self, q: glam::Quat) -> [f32; 5] {
        let kernel = self.kernel();
        let mut input = q.to_array();
        kernel.convert(&mut input);
        let basis = self.samples.map(|p| kernel.weight(&p, &input));
        let values = self.inverse.map(|row| {
            row.iter()
                .zip(basis)
                .map(|(&x, b)| x * b)
                .sum::<f32>()
                .clamp(0., 1.)
        });
        let sum = values.iter().sum::<f32>();
        let scale = if sum > 0. { 1. / sum } else { 1. };
        std::array::from_fn(|i| {
            let value = values[i + 1] * scale;
            if value > self.threshold { value } else { 0. }
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn swing_and_twist_separate_and_opposite_quaternions_match() {
        let half = std::f32::consts::FRAC_PI_4;
        let q = [half.sin(), 0., 0., half.cos()];
        let mut k = Kernel {
            distance: 2,
            axis: 0,
            function: 2,
            radius: 2.,
        };
        let mut swing = q;
        k.convert(&mut swing);
        assert!(swing[0] == 0. && swing[3].abs() > 0.99999);
        k.distance = 3;
        let mut twist = q;
        k.convert(&mut twist);
        assert!((k.distance(&twist, &[0., 0., 0., 1.]) - 2. * half).abs() < 1e-6);
        k.distance = 1;
        assert!(k.distance(&twist, &twist.map(|x| -x)) < 0.001);
    }
    #[test]
    fn interpolator_rejects_duplicate_targets_and_can_pivot() {
        assert!(inverse(2, |_, _| 1.).is_err());
        let a = [0., 1., 1., 0.];
        assert_eq!(inverse(2, |r, c| a[2 * r + c]).unwrap(), a);
    }
}
