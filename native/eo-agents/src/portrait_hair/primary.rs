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

#[cfg(test)]
mod tests {
    use super::super::{PortraitHair, build};
    use super::*;

    #[test]
    fn traced_knots_stay_within_the_physical_lock_envelope() {
        let cut = build(PortraitHair::Lob, 0, 0, true);
        let routes = Routes::new(&cut);
        let radii = Vec3::new(0.079, 0.103, 0.090);
        let route = routes
            .starts
            .iter()
            .find(|s| s.row == 0 && s.point.y > 0.4)
            .unwrap();
        let root = route.point;
        let points = routes.trace(root, 0.99, 0., radii).unwrap();
        assert_eq!(points[0], root);
        for (i, point) in points.iter().enumerate().skip(5) {
            let t = i as f32 / 15.;
            let row =
                route.along as f32 * (0.84 + 0.16 * 0.99) * t * (1. - 0.43 * (1. - t).powi(2));
            let lock = routes.point(route, row, 0.5);
            let gap = ((*point - lock) * radii).length();
            assert!(gap > 0. && gap <= 0.00541);
        }
    }

    #[test]
    fn a_short_cut_keeps_its_source_root_and_rejects_sharp_turns() {
        let cut = build(PortraitHair::Crop, 0, 0, true);
        let routes = Routes::new(&cut);
        let mut accepted = 0;
        for start in &routes.starts {
            if start.row != 0 || start.point.y < 0.4 || start.point.z < 0.2 {
                continue;
            }
            let root = start.point.normalize() * 0.99;
            let Some(points) = routes.trace(root, 0.61, 0.14, Vec3::new(0.08, 0.1, 0.09)) else {
                continue;
            };
            assert_eq!(points[0], root);
            assert!(points.iter().all(|p| p.is_finite()));
            assert!(points.windows(3).all(|p| {
                let a = (p[1] - p[0]).normalize_or_zero();
                let b = (p[2] - p[1]).normalize_or_zero();
                a.dot(b) >= 0.77
            }));
            accepted += 1;
        }
        assert!(accepted > 0);
    }

    #[test]
    fn routes_follow_the_outer_locks_without_moving_the_root() {
        let radii = Vec3::new(0.08, 0.1, 0.09);
        for index in [0, 4, 13] {
            let cut = build(PortraitHair::Lob, index, 0, true);
            let routes = Routes::new(&cut);
            let mut accepted = 0;
            for start in &routes.starts {
                if start.row != 0 || start.point.y < 0.4 || start.point.z < 0.2 {
                    continue;
                }
                let root = start.point.normalize() * 0.99;
                let Some(points) = routes.trace(root, 0.61, -0.13, radii) else {
                    continue;
                };
                assert_eq!(points[0], root);
                assert!(points.iter().all(|p| p.is_finite()));
                assert!(
                    points
                        .windows(2)
                        .all(|pair| pair[0].distance_squared(pair[1]) > 0.)
                );
                accepted += 1;
            }
            assert!(accepted > 0);
            assert!(
                routes
                    .trace(Vec3::new(0., 0.5, 0.87), 0.18, 0., radii)
                    .is_none()
            );
            assert!(
                routes
                    .trace(Vec3::new(0., -0.5, -0.87), 0.75, 0., radii)
                    .is_none()
            );
        }
        let proxy = build(PortraitHair::Lob, 0, 0, false);
        let routes = Routes::new(&proxy);
        assert!(routes.trace(Vec3::Y, 0.6, 0.1, radii).is_none());
    }
}
