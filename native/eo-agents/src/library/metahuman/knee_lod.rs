// SPDX-License-Identifier: Apache-2.0
//! Repair slivers after the live reduction. Exchange a diagonal only inside
//! one smooth, continuous skin chart. Never change a source vertex or remap.

use super::{AgentVertex, CookedTier, HeroVertexExtra, envelope};
use crate::pose_pool::{J_L_CALF, J_R_CALF};
use glam::{Vec2, Vec3};
use std::collections::{BTreeMap, BTreeSet};

fn knee(v: &AgentVertex, e: &HeroVertexExtra, bind: &[[f32; 3]]) -> Option<(usize, f32)> {
    if crate::vertex_role(v.tag) != crate::M_ROLE_BODY_SKIN
        || !matches!(e.attrs, [150, _, _, 0x52])
        || e.morph_vertex != u32::MAX
    {
        return None;
    }
    for calf in [J_L_CALF, J_R_CALF] {
        if Vec3::from(v.pos).distance_squared(bind[calf].into()) > 0.18f32.powi(2) {
            continue;
        }
        let mut lower = 0;
        for (j, w) in v.joints.into_iter().zip(v.weights) {
            if w == 0 {
                continue;
            }
            if usize::from(j) == calf {
                lower += u16::from(w);
            } else if usize::from(j) != calf - 1 {
                return None;
            }
        }
        return Some((calf, f32::from(lower) / 255.));
    }
    None
}

// A, B are the shared edge. C and D are opposite corners. Both
// triangulations must cover the same oriented patch in both charts.
const BEFORE: [[usize; 3]; 2] = [[0, 1, 2], [1, 0, 3]];
const AFTER: [[usize; 3]; 2] = [[2, 0, 3], [3, 1, 2]];

fn chart(uv: [[u16; 2]; 4], at: [f32; 2], resolution: u32, limit: f32) -> bool {
    let p = uv.map(|v| Vec2::from(v.map(f32::from)));
    let det = |[a, b, c]: [usize; 3]| {
        let [a, b, c] = [a, b, c].map(|i| uv[i].map(i64::from));
        (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
    };
    let sign = det(BEFORE[0]).signum();
    if sign == 0
        || BEFORE
            .into_iter()
            .chain(AFTER)
            .any(|t| det(t).signum() != sign)
    {
        return false;
    }
    // The difference between the two linear UV interpolants is zero on
    // the boundary and largest where the diagonals meet.
    let delta = p[0].lerp(p[1], at[0]) - p[2].lerp(p[3], at[1]);
    delta.length() * resolution as f32 <= limit * 65535.
}

fn quality(p: [Vec3; 4], pair: [[usize; 3]; 2]) -> (f32, [Vec3; 2]) {
    let mut worst = 1.0f32;
    let normals = pair.map(|ids| {
        let [a, b, c] = ids.map(|i| p[i]);
        let n = (b - a).cross(c - a);
        let sides = a.distance_squared(b) + b.distance_squared(c) + c.distance_squared(a);
        // Normalized area, 1 for an equilateral triangle and 0 on collapse.
        worst = worst.min(2. * 3.0f32.sqrt() * n.length() / sides);
        n.normalize_or_zero()
    });
    (worst, normals)
}

fn better(
    v: [AgentVertex; 4],
    hd: [[u16; 2]; 4],
    resolution: u32,
    pivot: Vec3,
    w: [f32; 4],
) -> bool {
    // A uniformly weighted patch moves as a single surface. Leave its
    // authored diagonal alone even if its rest shape is narrow.
    if w.iter().all(|&weight| weight == w[0]) {
        return false;
    }
    let p = v.map(|v| Vec3::from(v.pos));
    let (rest, old) = quality(p, BEFORE);
    if rest >= 0.20 {
        return false;
    }
    let (next, new) = quality(p, AFTER);
    if next < 1.5 * rest {
        return false;
    }
    // Bound the surface change on a nearly planar patch. A shorter
    // internal edge must preserve both normals and the shading frame.
    let u = p[1] - p[0];
    let s = p[3] - p[2];
    let axis = u.cross(s);
    let area = axis.length_squared();
    if area <= 1e-16 || u.length() > 0.09 || s.length_squared() > u.length_squared() {
        return false;
    }
    if old.iter().any(|a| new.iter().any(|b| a.dot(*b) < 0.99)) {
        return false;
    }
    for (ids, n) in BEFORE
        .into_iter()
        .chain(AFTER)
        .zip(old.into_iter().chain(new))
    {
        if ids
            .into_iter()
            .map(|i| envelope::normal(&v[i]))
            .sum::<Vec3>()
            .dot(n)
            < 2.85
        {
            return false;
        }
    }
    let d = p[2] - p[0];
    let at = [d.cross(s).dot(axis) / area, d.cross(u).dot(axis) / area];
    if !at.into_iter().all(|t| (0.0..1.0).contains(&t))
        || p[0].lerp(p[1], at[0]).distance(p[2].lerp(p[3], at[1])) > 0.0005
        || !chart(v.map(|v| v.uv), at, 256, 0.125)
        || !chart(hd, at, resolution, 3.)
    {
        return false;
    }

    // Stress the original two-bone skin about its measured pivot. The
    // probe is a conservative shape test, independent of any clip or
    // live corrective solver. Reject a new fold at any sampled bend.
    let mut before = rest;
    let mut after = next;
    for angle in [30.0f32, 60., 80.] {
        let turn = glam::Quat::from_rotation_x(angle.to_radians());
        let q = std::array::from_fn(|i| p[i].lerp(pivot + turn * (p[i] - pivot), w[i]));
        let (a, _) = quality(q, BEFORE);
        let (b, [n, m]) = quality(q, AFTER);
        if n.dot(m) < 0.5 || b < a {
            return false;
        }
        before = before.min(a);
        after = after.min(b);
    }
    before < 0.15 && after > 0.20 && after >= 1.5 * before
}

fn edge(a: u32, b: u32) -> [u32; 2] {
    [a.min(b), a.max(b)]
}

pub(super) fn improve(
    tier: &mut CookedTier,
    extra: &[HeroVertexExtra],
    bind: &[[f32; 3]],
    body_res: u32,
) {
    if bind.len() <= J_R_CALF || extra.len() != tier.vertices.len() || body_res == 0 {
        return;
    }
    let mut positions = BTreeSet::new();
    let mut seams = BTreeSet::new();
    let mut skin = Vec::with_capacity(tier.vertices.len());
    for (v, e) in tier.vertices.iter().zip(extra) {
        let sample = knee(v, e, bind);
        let key = v.pos.map(f32::to_bits);
        if sample.is_some() && !positions.insert(key) {
            seams.insert(key);
        }
        skin.push(sample);
    }
    let mut edges = BTreeMap::<[u32; 2], Vec<(usize, [u32; 3])>>::new();
    for (face, tri) in tier.indices.chunks_exact(3).enumerate() {
        for k in 0..3 {
            let [a, b, c] = [tri[k], tri[(k + 1) % 3], tri[(k + 2) % 3]];
            if skin[a as usize].is_some() && skin[b as usize].is_some() {
                edges.entry(edge(a, b)).or_default().push((face, [a, b, c]));
            }
        }
    }
    let mut changed = BTreeSet::new();
    let mut diagonals = BTreeSet::new();
    for pair in edges.values() {
        let &[(i, [a, b, c]), (j, [d, f, g])] = pair.as_slice() else {
            continue;
        };
        if a != f || b != d || c == g || changed.contains(&i) || changed.contains(&j) {
            continue;
        }
        let key = edge(c, g);
        if edges.contains_key(&key) || diagonals.contains(&key) {
            continue;
        }
        let ids = [a, b, c, g].map(|id| id as usize);
        let [
            Some((calf, x)),
            Some((second, y)),
            Some((third, z)),
            Some((fourth, t)),
        ] = ids.map(|id| skin[id])
        else {
            continue;
        };
        let v = ids.map(|id| tier.vertices[id]);
        if [second, third, fourth] != [calf; 3]
            || v.iter()
                .any(|point| point.tag != v[0].tag || seams.contains(&point.pos.map(f32::to_bits)))
        {
            continue;
        }
        let hd = ids.map(|id| extra[id].hd_uv);
        if better(v, hd, body_res, bind[calf].into(), [x, y, z, t]) {
            for (face, tri) in [i, j].into_iter().zip(AFTER) {
                tier.indices[3 * face..3 * face + 3].copy_from_slice(&tri.map(|k| ids[k] as u32));
                changed.insert(face);
            }
            diagonals.insert(key);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vehicles::pack_normal;

    fn patch() -> (CookedTier, Vec<HeroVertexExtra>) {
        let mut tier = CookedTier {
            indices: vec![0, 1, 2, 1, 0, 3],
            ..Default::default()
        };
        let mut extra = Vec::new();
        // A flat patch in a sloping plane, with a narrow first triangle.
        for (y, z, weight) in [(80, -13, 32), (20, -32, 185), (56, -25, 69), (20, -25, 187)] {
            let uv = [(10000 + 100 * y) as u16, (10000 + 100 * z) as u16];
            tier.vertices.push(AgentVertex {
                pos: [
                    (50. - 0.5 * (z as f32 + 25.)) * 0.001,
                    y as f32 * 0.001,
                    z as f32 * 0.001,
                ],
                normal: pack_normal(Vec3::new(1., 0., 0.5)),
                uv,
                joints: [(J_L_CALF - 1) as u8, J_L_CALF as u8, 0, 0],
                weights: [255 - weight, weight, 0, 0],
                tag: crate::tag_with_role(0, 0, crate::M_ROLE_BODY_SKIN),
            });
            extra.push(HeroVertexExtra {
                attrs: [150, 0, 255, 0x52],
                hd_uv: uv,
                morph_vertex: u32::MAX,
                ..Default::default()
            });
        }
        (tier, extra)
    }

    #[test]
    fn improves_a_bending_sliver_once_without_changing_any_vertex() {
        let (mut tier, extra) = patch();
        let bind = [[0.; 3]; 55];
        let original = tier.vertices.clone();
        improve(&mut tier, &extra, &bind, 2048);
        assert_eq!(tier.indices, [2, 0, 3, 3, 1, 2]);
        assert_eq!(tier.vertices, original);
        improve(&mut tier, &extra, &bind, 2048);
        assert_eq!(tier.indices, [2, 0, 3, 3, 1, 2]);
    }

    #[test]
    fn rejects_material_seam_rig_uv_and_topology_changes() {
        let bind = [[0.; 3]; 55];
        for case in 0..11 {
            let (mut tier, mut extra) = patch();
            match case {
                0 => tier.vertices[2].tag = crate::tag_with_role(0, 0, crate::M_ROLE_CLOTH),
                1 => tier.vertices[2].joints[1] = J_R_CALF as u8,
                2 => tier.vertices[2].uv = tier.vertices[1].uv,
                3 => extra[2].hd_uv = extra[0].hd_uv,
                4 => extra[2].hd_uv[0] += 2000,
                5 => extra[2].morph_vertex = 0,
                6 => tier.vertices[2].pos[0] += 0.01,
                7 => tier.indices.extend([2, 3, 0]),
                8 => tier.indices.extend([1, 0, 2]),
                9 => {
                    tier.vertices.push(tier.vertices[2]);
                    extra.push(extra[2]);
                }
                10 => {
                    for v in &mut tier.vertices {
                        v.weights = [0, 255, 0, 0];
                    }
                }
                _ => unreachable!(),
            }
            let original = tier.indices.clone();
            improve(&mut tier, &extra, &bind, 2048);
            assert_eq!(tier.indices, original, "guard {case}");
        }
    }
}
