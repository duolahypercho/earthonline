// SPDX-License-Identifier: Apache-2.0
use anyhow::{Context, Result, ensure};
use eo_agents::dna::Mesh;
use glam::{Quat, Vec2, Vec3};
use std::collections::{BTreeMap, BTreeSet};

pub(super) struct Packed {
    pub points: Vec<Vec3>,
    pub normals: Vec<Vec3>,
    pub triangles: Vec<[usize; 3]>,
    uv: Vec<Vec2>,
}

fn u32le(bytes: &[u8]) -> usize {
    u32::from_le_bytes(bytes[..4].try_into().unwrap()) as usize
}

impl Packed {
    pub fn read(bytes: &[u8], role: u8) -> Result<Self> {
        ensure!(
            bytes.len() >= 16 && bytes.starts_with(b"EOH1"),
            "expected r05 rest geometry"
        );
        let n = u32le(&bytes[4..]);
        let indices = u32le(&bytes[8..]);
        ensure!(
            (3..=100_000).contains(&n)
                && (3..=600_000).contains(&indices)
                && indices.is_multiple_of(3)
                && u32le(&bytes[12..]) == 0
                && bytes.len() == 16 + n * 52 + indices * 4,
            "invalid r05 mesh size"
        );
        let mut points = Vec::with_capacity(n);
        let mut normals = Vec::with_capacity(n);
        let mut uv = Vec::with_capacity(n);
        for row in bytes[16..16 + n * 52].chunks_exact(52) {
            let f = |i| f32::from_le_bytes(row[i..i + 4].try_into().unwrap());
            let p = Vec3::new(f(0), f(4), f(8));
            let normal = Vec3::new(f(12), f(16), f(20));
            let tex = Vec2::new(f(24), f(28));
            ensure!(
                row[51] == role
                    && p.is_finite()
                    && p.abs().max_element() < 3.
                    && normal.is_normalized()
                    && tex.is_finite()
                    && tex.abs().max_element() <= 1.0001,
                "invalid r05 vertex"
            );
            ensure!(
                row[40..44].iter().all(|&j| j < 55)
                    && row[44..48].iter().map(|&w| u16::from(w)).sum::<u16>() == 255,
                "invalid bind weights"
            );
            points.push(p);
            normals.push(normal);
            uv.push(tex);
        }
        let mut triangles = Vec::with_capacity(indices / 3);
        for t in bytes[16 + n * 52..].chunks_exact(12) {
            let ids = [u32le(t), u32le(&t[4..]), u32le(&t[8..])];
            ensure!(ids.iter().all(|&i| i < n), "invalid r05 face");
            triangles.push(ids);
        }
        Ok(Self {
            points,
            normals,
            triangles,
            uv,
        })
    }

    /// The visible body omits covered regions. Match each remaining corner
    /// by source position and chart UV, then verify the original quad.
    pub fn correspondence(&self, source: &Mesh) -> Result<Vec<usize>> {
        let cell = |uv: Vec2| (uv * 10_000.).floor().as_ivec2().to_array();
        let mut grid = BTreeMap::<[i32; 2], Vec<(usize, Vec2)>>::new();
        for (i, corner) in source.corners.iter().enumerate() {
            let [u, v] = source.texcoords[corner.uv as usize];
            let uv = Vec2::new(u - 1., 1. - v);
            grid.entry(cell(uv)).or_default().push((i, uv));
        }
        let mut mapped = Vec::with_capacity(self.points.len());
        let mut used = BTreeSet::new();
        for (i, (&p, &uv)) in self.points.iter().zip(&self.uv).enumerate() {
            let [x, y] = cell(uv);
            let mut found = None;
            for dx in -1..=1 {
                for dy in -1..=1 {
                    if let Some(candidates) = grid.get(&[x + dx, y + dy]) {
                        for &(corner, q) in candidates {
                            let id = source.corners[corner].position as usize;
                            if q.distance(uv) <= 3.6e-5
                                && (source.positions[id] * 0.01).distance(p) < 1e-6
                            {
                                ensure!(
                                    found.replace(corner).is_none(),
                                    "ambiguous body corner {i}"
                                );
                            }
                        }
                    }
                }
            }
            let corner =
                found.with_context(|| format!("body vertex {i} does not match source DNA"))?;
            ensure!(used.insert(corner), "duplicate packed body corner");
            mapped.push(corner as u32);
        }
        let mut choices = BTreeSet::new();
        for &[a, b, c, d] in &source.polygons {
            for mut t in [[a, b, c], [a, b, d], [a, c, d], [b, c, d]] {
                t.sort_unstable();
                choices.insert(t);
            }
        }
        for face in &self.triangles {
            let mut t = face.map(|i| mapped[i]);
            t.sort_unstable();
            ensure!(
                choices.remove(&t),
                "body triangle does not match the DNA topology"
            );
        }
        Ok(mapped
            .into_iter()
            .map(|c| source.corners[c as usize].position as usize)
            .collect())
    }

    /// Preserve the original normal detail by transporting it between
    /// incident triangle frames. Duplicate UV vertices stay independent.
    pub fn normals_for(&self, points: &[Vec3]) -> Result<Vec<Vec3>> {
        let old = normals(&self.points, &self.triangles);
        let new = normals(points, &self.triangles);
        self.normals
            .iter()
            .zip(old)
            .zip(new)
            .enumerate()
            .map(|(i, ((&n, a), b))| {
                ensure!(
                    a.length_squared() > 0. && b.length_squared() > 0. && a.dot(b) > 0.,
                    "attachment normal turned over at vertex {i}"
                );
                Ok((Quat::from_rotation_arc(a, b) * n).normalize())
            })
            .collect()
    }

    /// Prepare a complete replacement before any caller-owned bytes change.
    pub fn encode(&self, original: &[u8], points: &[Vec3], normals: &[Vec3]) -> Result<Vec<u8>> {
        ensure!(
            points.len() == self.points.len() && normals.len() == points.len(),
            "mesh size changed"
        );
        let mut out = original.to_vec();
        for (i, (&p, &n)) in points.iter().zip(normals).enumerate() {
            ensure!(
                p.is_finite()
                    && p.abs().max_element() < 3.
                    && n.is_normalized()
                    && self.points[i].distance(p) < 0.15,
                "invalid deformation at vertex {i}"
            );
            for (j, value) in p.to_array().into_iter().chain(n.to_array()).enumerate() {
                let offset = 16 + i * 52 + j * 4;
                out[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
            }
        }
        for &[a, b, c] in &self.triangles {
            let u = (self.points[b] - self.points[a]).cross(self.points[c] - self.points[a]);
            let v = (points[b] - points[a]).cross(points[c] - points[a]);
            let ratio = v.length() / u.length();
            ensure!(
                u.dot(v) > 0. && (0.25..=4.).contains(&ratio),
                "excessive triangle distortion at {a}/{b}/{c} ({ratio})"
            );
        }
        Ok(out)
    }
}

pub(super) fn normals(points: &[Vec3], triangles: &[[usize; 3]]) -> Vec<Vec3> {
    let mut normals = vec![Vec3::ZERO; points.len()];
    for &[a, b, c] in triangles {
        let n = (points[b] - points[a]).cross(points[c] - points[a]);
        for i in [a, b, c] {
            normals[i] += n;
        }
    }
    for v in &mut normals {
        *v = v.normalize_or_zero();
    }
    normals
}

/// Include the authored collar and neck skin in clearance checks without
/// touching its expression channels, eyes, teeth or other attachments.
pub(super) fn head_skin(
    bytes: &[u8],
    ring: &[Vec3],
    head: Vec3,
    source: &mut Vec<Vec3>,
    target: &mut Vec<Vec3>,
    faces: &mut Vec<[usize; 3]>,
) -> Result<()> {
    ensure!(
        bytes.len() >= 16 && bytes.starts_with(b"EOH2"),
        "expected r05 head"
    );
    let n = u32le(&bytes[4..]);
    let ni = u32le(&bytes[8..]);
    let nd = u32le(&bytes[12..]);
    ensure!(
        n == 47_071
            && ni == 221_466
            && nd <= n * 8
            && bytes.len() == 16 + 52 * n + 4 * ni + 32 * nd,
        "invalid r05 head layout"
    );
    let start = source.len();
    let mut ids = vec![None; n];
    for (i, row) in bytes[16..16 + 52 * n].chunks_exact(52).enumerate() {
        if row[51] != 0x11 {
            continue;
        }
        let p = Vec3::from_array(std::array::from_fn(|k| {
            f32::from_le_bytes(row[k * 4..k * 4 + 4].try_into().unwrap())
        }));
        ensure!(
            p.is_finite() && p.abs().max_element() < 3.,
            "bad head position"
        );
        ids[i] = Some(source.len());
        source.push(p);
        target.push(p + head);
    }
    ensure!(
        source.len() - start == 24_408
            && ring
                .iter()
                .all(|&p| source[start..].iter().any(|q| p.distance(*q) < 1e-6)),
        "head and body do not share the source neck seam"
    );
    for row in bytes[16 + 52 * n..16 + 52 * n + 4 * ni].chunks_exact(12) {
        let tri = [u32le(row), u32le(&row[4..]), u32le(&row[8..])];
        ensure!(tri.iter().all(|&i| i < n), "invalid head index");
        if let [Some(a), Some(b), Some(c)] = tri.map(|i| ids[i]) {
            faces.push([a, b, c]);
        }
    }
    Ok(())
}
