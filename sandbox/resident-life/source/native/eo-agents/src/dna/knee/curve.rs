// SPDX-License-Identifier: Apache-2.0
//! Six authored calf samples. The runtime needs only the swing kernel.
use anyhow::{Result, ensure};

impl super::Curve {
    // Gaussian kernel on the shortest angular distance between rotations.
    fn weight(&self, x: &[f32; 4], y: &[f32; 4]) -> f32 {
        let dot = x[0] * y[0] + x[1] * y[1] + x[2] * y[2] + x[3] * y[3];
        let angle = (2. * (dot * dot) - 1.).clamp(-1., 1.).acos();
        (-angle / (self.radius * self.radius)).exp()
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

        for (i, row) in self.inverse.iter().enumerate() {
            for (j, p) in self.samples.iter().enumerate() {
                let value: f32 = row
                    .iter()
                    .zip(&self.samples)
                    .map(|(&x, q)| x * self.weight(q, p))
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
        // Remove the axial twist, retaining the swing in the authored frame.
        let [u, v, w, r] = q.to_array();
        let norm = (u * u + r * r).sqrt();
        let input = if norm == 0. {
            q.to_array()
        } else {
            [
                0.,
                (r * v - u * w) / (-norm),
                (r * w + u * v) / (-norm),
                -norm,
            ]
        };
        let basis = self.samples.map(|p| self.weight(&p, &input));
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
