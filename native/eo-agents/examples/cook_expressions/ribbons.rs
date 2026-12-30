// SPDX-License-Identifier: Apache-2.0
//! Keep a brow or lash ribbon rigid relative to its own supporting triangle.
//! Closest points are computed on fitted skin, including the eyelid margins.
use anyhow::{Context, Result, ensure};
use glam::{Mat3, Vec3};

pub struct Ribbon {
    start: usize,
    support: [usize; 3],
    bary: Vec3,
    inverse: Mat3,
}

fn frame([a, b, c]: [Vec3; 3]) -> Option<Mat3> {
    let x = (b - a).try_normalize()?;
    let z = x.cross(c - a).try_normalize()?;
    Some(Mat3::from_cols(x, z.cross(x), z))
}

fn interpolate([a, b, c]: [Vec3; 3], w: Vec3) -> Vec3 {
    a * w.x + b * w.y + c * w.z
}

// The closest point is either the plane projection or on one of the three edges.
fn nearest(p: Vec3, t: [Vec3; 3]) -> (f32, Vec3) {
    let [a, b, c] = t;
    let n = (b - a).cross(c - a);
    let size = n.length_squared();
    let wa = (b - p).cross(c - p).dot(n) / size;
    let wb = (c - p).cross(a - p).dot(n) / size;
    let w = Vec3::new(wa, wb, 1. - wa - wb);
    if w.min_element() >= 0. {
        return (interpolate(t, w).distance_squared(p), w);
    }
    let mut best = (f32::INFINITY, Vec3::ZERO);
    for i in 0..3 {
        let j = (i + 1) % 3;
        let edge = t[j] - t[i];
        let u = ((p - t[i]).dot(edge) / edge.length_squared()).clamp(0., 1.);
        let error = (t[i] + u * edge).distance_squared(p);
        if error < best.0 {
            best = (error, Vec3::AXES[i] * (1. - u) + Vec3::AXES[j] * u);
        }
    }
    best
}

pub fn bind(points: &[Vec3], attrs: &[[u8; 4]], triangles: &[[usize; 3]]) -> Result<Vec<Ribbon>> {
    let mut skin = Vec::new();
    let mut ranges = vec![0; points.len()];
    for &t in triangles {
        if t.iter().all(|&i| attrs[i][3] == 0x11) {
            let v = t.map(|i| points[i]);
            if let Some(f) = frame(v) {
                let lo = v[0].min(v[1]).min(v[2]);
                let hi = v[0].max(v[1]).max(v[2]);
                skin.push((t, lo, hi, f.transpose()));
            }
        }
        if t.iter().any(|&i| attrs[i][3] == 0x87) {
            ensure!(
                t.iter().all(|&i| attrs[i][3] == 0x87),
                "ribbon crosses surface"
            );
            let first = t.into_iter().min().unwrap();
            for i in t {
                ranges[i] = ranges[i].max(i.abs_diff(first));
            }
        }
    }
    let mut ribbons = vec![];
    let mut cursor = 0;
    let mut worst = 0f32;
    while cursor < points.len() {
        if attrs[cursor][3] != 0x87 {
            cursor += 1;
            continue;
        }
        const N: usize = 12;
        let start = cursor;
        cursor += N;
        let strip = attrs
            .get(start..cursor)
            .context("incomplete brow or lash")?;
        ensure!(
            matches!(strip[0][0], 66 | 67)
                && strip.iter().enumerate().all(|(j, a)| a[0] == strip[0][0]
                    && a[1] == (j / 2 * 51) as u8
                    && a[3] == 0x87
                    && ranges[start + j] <= j),
            "unrecognised hair strip layout"
        );
        let mut best = None;
        let mut least = 0.008f32;
        for j in [start, cursor - 2] {
            let p = (points[j] + points[j + 1]) * 0.5;
            for &(support, lo, hi, inverse) in &skin {
                if p.clamp(lo, hi).distance_squared(p) > least * least {
                    continue;
                }
                let (err, bary) = nearest(p, support.map(|i| points[i]));
                // Keep the authored root if the two ends are almost equally close.
                let err = err.sqrt() + if j == start { 0. } else { 0.0001 };
                if err < least {
                    least = err;
                    best = Some(Ribbon {
                        start,
                        support,
                        bary,
                        inverse,
                    });
                }
            }
        }
        worst = worst.max(least);
        ribbons.push(best.context("could not attach strip within 8 mm")?);
    }
    eprintln!(
        "bound {} brow/lash strips, worst root search {:.3} mm",
        ribbons.len(),
        worst * 1000.
    );
    Ok(ribbons)
}

impl Ribbon {
    pub fn follow(&self, points: &[Vec3], dp: &mut [Vec3]) -> Result<()> {
        let old = self.support.map(|i| points[i]);
        let posed = self.support.map(|i| points[i] + dp[i]);
        let root = interpolate(old, self.bary);
        let next = interpolate(posed, self.bary);
        let rotation = frame(posed).context("collapsed attachment triangle")? * self.inverse;
        for i in self.start..self.start + 12 {
            dp[i] = next + rotation * (points[i] - root) - points[i];
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn projections_keep_internal_and_boundary_contacts() {
        let tri = [Vec3::ZERO, Vec3::X, Vec3::Y];
        let (d, w) = nearest(Vec3::new(0.25, 0.5, 0.5), tri);
        assert_eq!(w, Vec3::new(0.25, 0.25, 0.5));
        assert_eq!(d, 0.25);
        let (_, w) = nearest(Vec3::new(1., 1., -1.), tri);
        assert_eq!(w, Vec3::new(0., 0.5, 0.5));
        let (_, w) = nearest(Vec3::new(2., -1., 0.), tri);
        assert_eq!(w, Vec3::Y);
        assert_eq!(interpolate(tri, w), Vec3::X);
        let (_, origin) = nearest(Vec3::new(-1., -1., 0.), tri);
        assert_eq!(origin, Vec3::X);
        assert_eq!(interpolate(tri, origin), Vec3::ZERO);
    }
}
