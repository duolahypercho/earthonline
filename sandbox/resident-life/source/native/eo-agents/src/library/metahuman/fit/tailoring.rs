// SPDX-License-Identifier: Apache-2.0
//! Resolve submillimetre rear hem intersections on measured two-piece
//! outfits before tangent generation, LOD reduction and contact fitting.
//! Keep the source topology, seam duplicates, material charts and weights.
use super::{VERTEX, xyz};
use anyhow::{Result, ensure};
use glam::{DVec2, DVec3};
use std::collections::BTreeMap;

const ALLOWANCE_M: f64 = 0.001;
const MAX_INTERSECTION_M: f64 = 0.001;

struct Face {
    indices: [usize; 3],
    p: [DVec3; 3],
    min: DVec2,
    max: DVec2,
}

impl Face {
    fn new(indices: [usize; 3], p: [DVec3; 3]) -> Self {
        let [a, b, c] = p.map(DVec3::truncate);
        Self {
            indices,
            p,
            min: a.min(b).min(c),
            max: a.max(b).max(c),
        }
    }

    fn depth(&self, xy: DVec2) -> Option<f64> {
        let [a, b, c] = self.p;
        let u = (b - a).truncate();
        let v = (c - a).truncate();
        let det = u.perp_dot(v);
        if det.abs() < 1e-12 {
            return None;
        }
        let d = xy - a.truncate();
        let s = d.perp_dot(v) / det;
        let t = u.perp_dot(d) / det;
        (s.min(t).min(1. - s - t) >= -1e-6).then_some(a.z + s * (b.z - a.z) + t * (c.z - a.z))
    }

    /// Depth separation is affine over the intersection polygon. Its
    /// maximum is at a contained vertex or a crossing of two edges.
    fn overlap(&self, shorts: &Self) -> f64 {
        if self.max.cmplt(shorts.min).any() || shorts.max.cmplt(self.min).any() {
            return 0.;
        }
        let mut gap = 0.0f64;
        for p in self.p {
            if let Some(z) = shorts.depth(p.truncate()) {
                gap = gap.max(p.z - z);
            }
        }
        for p in shorts.p {
            if let Some(z) = self.depth(p.truncate()) {
                gap = gap.max(z - p.z);
            }
        }
        for i in 0..3 {
            let a = self.p[i];
            let u = self.p[(i + 1) % 3] - a;
            for j in 0..3 {
                let b = shorts.p[j];
                let v = shorts.p[(j + 1) % 3] - b;
                let det = u.truncate().perp_dot(v.truncate());
                if det.abs() < 1e-12 {
                    continue;
                }
                let d = (b - a).truncate();
                let s = d.perp_dot(v.truncate()) / det;
                let t = d.perp_dot(u.truncate()) / det;
                if (0.0..=1.0).contains(&s) && (0.0..=1.0).contains(&t) {
                    gap = gap.max(a.z + s * u.z - (b.z + t * v.z));
                }
            }
        }
        gap
    }
}

/// The parent already checked the EOM header, part hashes and slot roles.
/// Only the paired untucked garment charts have a known layer order.
pub(super) fn separate_hem(bytes: &mut [u8]) -> Result<()> {
    let n = u32::from_le_bytes(bytes[4..8].try_into()?) as usize;
    let ni = u32::from_le_bytes(bytes[8..12].try_into()?) as usize;
    let (rows, indices) = bytes[16..].split_at_mut(n * VERTEX);
    let mut points = Vec::with_capacity(n);
    let mut upper = f64::NEG_INFINITY;
    let mut lower = f64::INFINITY;
    for row in rows.chunks_exact(VERTEX) {
        let p = xyz(row).as_dvec3();
        ensure!(p.is_finite(), "invalid garment position");
        let u = f32::from_le_bytes(row[32..36].try_into()?);
        let v = f32::from_le_bytes(row[36..40].try_into()?);
        let top = row[48] == 127;
        if row[51] != 0x59
            || !matches!(row[48], 127 | 128)
            || !(0.5..=1.).contains(&u)
            || !(0.0..0.25).contains(&v)
            || top != (u < 0.75)
        {
            return Ok(());
        }
        if top {
            lower = lower.min(p.y);
        } else {
            upper = upper.max(p.y);
        }
        points.push((p, top));
    }
    let mut shirts = Vec::new();
    let mut shorts = Vec::new();
    for face in indices[..ni * 4].chunks_exact(12) {
        let ids =
            [0, 4, 8].map(|i| u32::from_le_bytes(face[i..i + 4].try_into().unwrap()) as usize);
        ensure!(ids.iter().all(|&id| id < n), "invalid garment index");
        let vertices = ids.map(|id| points[id]);
        let top = vertices[0].1;
        if vertices.iter().any(|v| v.1 != top) {
            return Ok(());
        }
        let p = vertices.map(|v| v.0);
        if p.iter().any(|v| v.z >= 0.) {
            continue;
        }
        if top && p.iter().any(|v| v.y <= upper) {
            shirts.push(Face::new(ids, p));
        } else if !top && p.iter().any(|v| v.y >= lower) {
            shorts.push(Face::new(ids, p));
        }
    }
    // Bound the work for an unfamiliar garment. Do not force a tucked
    // shirt or a substantially different cut into the same layer order.
    if shirts.len().saturating_mul(shorts.len()) > 2_000_000 {
        return Ok(());
    }
    let key = |p: DVec3| p.to_array().map(f64::to_bits);
    let mut offsets = BTreeMap::<[u64; 3], f64>::new();
    for shirt in shirts {
        let gap = shorts
            .iter()
            .map(|short| shirt.overlap(short))
            .fold(0., f64::max);
        if gap > MAX_INTERSECTION_M {
            return Ok(());
        }
        if gap > 0. {
            for id in shirt.indices {
                let shift = offsets.entry(key(points[id].0)).or_default();
                *shift = shift.max(gap + ALLOWANCE_M);
            }
        }
    }
    for (row, (p, top)) in rows.chunks_exact_mut(VERTEX).zip(points) {
        if top && let Some(shift) = offsets.get(&key(p)) {
            row[8..12].copy_from_slice(&((p.z - shift) as f32).to_le_bytes());
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn metahuman_hem_detects_crossing_edges_without_contained_corners() {
        let face =
            |p: [[f64; 2]; 3], z: f64| Face::new([0, 1, 2], p.map(|[x, y]| DVec3::new(x, y, z)));
        let shirt = face([[-1., -1.], [1., -1.], [0., 1.]], -0.1);
        let shorts = face([[-1., 1.], [1., 1.], [0., -1.]], -0.1005);
        assert!((shirt.overlap(&shorts) - 0.0005).abs() < 1e-9);
        assert_eq!(shorts.overlap(&shirt), 0.);
    }

    #[test]
    fn metahuman_hem_moves_only_intersecting_shirt_and_its_uv_duplicate() {
        let mut bytes = b"EOH1".to_vec();
        for count in [7u32, 6, 0] {
            bytes.extend(count.to_le_bytes());
        }
        for (i, (x, y)) in [
            (0., 0.),
            (0.1, 0.),
            (0., 0.1),
            (0., 0.),
            (0.1, 0.),
            (0., 0.1),
            (0., 0.),
        ]
        .into_iter()
        .enumerate()
        {
            let top = !(3..6).contains(&i);
            let mut row = [0u8; VERTEX];
            let z = if top { -0.1f32 } else { -0.1005 };
            for (s, value) in row.chunks_exact_mut(4).zip([x, y, z]) {
                s.copy_from_slice(&value.to_le_bytes());
            }
            let u = if top { 0.6f32 } else { 0.8 };
            row[32..36].copy_from_slice(&u.to_le_bytes());
            row[36..40].copy_from_slice(&0.1f32.to_le_bytes());
            row[48] = if top { 127 } else { 128 };
            row[51] = 0x59;
            bytes.extend(row);
        }
        for id in 0..6u32 {
            bytes.extend(id.to_le_bytes());
        }
        let before = bytes.clone();
        separate_hem(&mut bytes).unwrap();
        for i in [0, 1, 2, 6] {
            let start = 16 + i * VERTEX + 8;
            let z = f32::from_le_bytes(bytes[start..start + 4].try_into().unwrap());
            assert!((z + 0.1015).abs() < 1e-6);
            bytes[start..start + 4].copy_from_slice(&before[start..start + 4]);
        }
        assert_eq!(before, bytes);
    }
}
