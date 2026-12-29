// SPDX-License-Identifier: Apache-2.0
//! Transport measured strands along the fitted outer cut. The root triangle,
//! radius, priority, seed and the number of knots stay with the source.
use super::{Cut, Sample};
use glam::Vec3;

struct Departure {
    point: Vec3,
    start: usize,
    row: usize,
    along: usize,
}

pub(crate) struct Routes<'a> {
    vertices: &'a [Sample],
    starts: Vec<Departure>,
    short: bool,
}

fn ease(t: f32) -> f32 {
    let x = t.clamp(0., 1.);
    x * x * (3. - 2. * x)
}

impl<'a> Routes<'a> {
    pub(crate) fn new(cut: &'a Cut) -> Self {
        let mut starts = Vec::new();
        let short = cut.portrait.is_empty();
        let sheets = cut.portrait.iter().map(|&(base, grid, _)| (base, grid));
        let curls = cut
            .sheets
            .iter()
            .copied()
            .filter(|&(_, [_, along])| short && along == 18);
        for (base, [across, along]) in sheets.chain(curls) {
            if across != 3 || along < 16 {
                continue;
            }
            let start = base as usize;
            for row in 0..=along * 2 / 5 {
                let k = start + 4 * row;
                let point = (cut.vertices[k + 1].p + cut.vertices[k + 2].p) * 0.5;
                starts.push(Departure {
                    point,
                    start,
                    row,
                    along,
                });
            }
        }
        Self {
            vertices: &cut.vertices,
            starts,
            short,
        }
    }

    fn point(&self, route: &Departure, row: f32, u: f32) -> Vec3 {
        let v = row.min(route.along as f32);
        let j = (v as usize).min(route.along - 1);
        let u = 3. * u.clamp(0., 1.);
        let i = (u as usize).min(2);
        let k = route.start + 4 * j + i;
        // Use the same diagonal as Cut::emit_strip, including twisted rows.
        let (du, dv) = (u - i as f32, v - j as f32);
        let b = self.vertices[k + 1].p;
        let c = self.vertices[k + 4].p;
        if du + dv <= 1. {
            let a = self.vertices[k].p;
            a + (b - a) * du + (c - a) * dv
        } else {
            let d = self.vertices[k + 5].p;
            d + (b - d) * (1. - dv) + (c - d) * (1. - du)
        }
    }

    pub(crate) fn trace(
        &self,
        root: Vec3,
        seed: f32,
        turn: f32,
        radii: Vec3,
    ) -> Option<[Vec3; 16]> {
        // Retain the original short hairs at the nape and hairline.
        if root.y < -0.2 || (root.z > 0.5 && root.y < 0.64 && seed < 0.28) {
            return None;
        }
        let route = self.starts.iter().min_by(|a, b| {
            root.distance_squared(a.point)
                .total_cmp(&root.distance_squared(b.point))
        })?;
        if route.point.distance_squared(root) > 0.15 {
            return None;
        }
        let u = 0.5 + 0.7 * turn;
        let base = self.point(route, route.row as f32, u);
        let shift = root - base;
        let reach = if self.short {
            0.76 + 0.24 * seed
        } else {
            0.84 + 0.16 * seed
        };
        let mut points = [root; 16];
        let mut support = [root; 16];
        let mut limits = [0.; 16];
        for (j, p) in points.iter_mut().enumerate().skip(1) {
            let t = j as f32 / 15.;
            let progress = t * (1. - 0.43 * (1. - t).powi(2));
            let row = route.row as f32 + (route.along as f32 * reach - route.row as f32) * progress;
            let lock = self.point(
                route,
                row,
                u + 0.16 * turn * (std::f32::consts::PI * t).sin(),
            );
            let outward = Vec3::new(lock.x, lock.y.max(0.), lock.z).normalize_or(Vec3::Z);
            let release = 1. - ease(3. * t);
            // Keep a few millimetres of varying separation above the fitted
            // lock. The root offset fades as the strand joins the sheet.
            support[j] = lock + shift * release;
            let gap = (0.0028 + 0.0026 * seed) * (0.60 + 0.40 * ease(5. * t));
            limits[j] = gap * (1. - 0.40 * ease(2. * t - 1.));
            *p = support[j] + outward * (limits[j] / (outward * radii).length());
        }
        // Round the four-row transitions without moving the root or tip.
        let raw = points;
        for i in 1..15 {
            let a = (raw[i] - raw[i - 1]) * radii;
            let b = (raw[i + 1] - raw[i]) * radii;
            let turn = 1. - a.normalize_or_zero().dot(b.normalize_or_zero());
            let blend = 0.55 * ease(5. * turn);
            let rounded = raw[i].lerp((raw[i - 1] + raw[i + 1]) * 0.5, blend);
            // Rounding may lift a corner clear of the underlying triangle.
            let offset = (rounded - support[i]) * radii;
            points[i] = support[i] + offset.clamp_length_max(limits[i]) / radii;
        }
        if self.short
            && points.windows(3).any(|p| {
                let a = (p[1] - p[0]).normalize_or_zero();
                let b = (p[2] - p[1]).normalize_or_zero();
                a.dot(b) < 0.77
            })
        {
            return None;
        }
        Some(points)
    }
}
