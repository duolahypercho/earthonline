//! Fit the woven crossing to the actual instep. Reuse each curved trim
//! strip and its UVs. No new vertices, draw calls, textures or joints.
//! Soles, toe pivots and the indices used by the contact solver stay put.
use super::{Mesh, rocketbox};
use crate::pose_pool::{J_L_FOOT, J_R_FOOT};
use crate::vehicles::pack_normal;
use glam::{Vec2, Vec3, Vec3Swizzles, Vec4, Vec4Swizzles};

// Project down to the upper. Interpolate the toe weight on the same
// triangle, so a lace stays on that panel as the foot rolls forward.
fn surface(upper: &[[Vec4; 3]], uv: Vec2) -> Option<Vec2> {
    let mut top = None;
    for &[a, b, c] in upper {
        let ab = (b - a).xz();
        let ac = (c - a).xz();
        let det = ab.perp_dot(ac);
        if det.abs() < 1e-9 {
            continue;
        }
        let d = uv - a.xz();
        let s = d.perp_dot(ac) / det;
        let t = ab.perp_dot(d) / det;
        if s.min(t) < -1e-5 || s + t > 1.00001 {
            continue;
        }
        let h = a.y + (b.y - a.y) * s + (c.y - a.y) * t;
        if top.is_none_or(|v: Vec2| h > v.x) {
            top = Some(Vec2::new(h, a.w + (b.w - a.w) * s + (c.w - a.w) * t));
        }
    }
    top
}

// Each disjoint strip is a rectangular UV chart. Fold it at the
// midpoint under the facing. Its two halves cross above the tongue.
fn fit_band(mesh: &mut Mesh, ids: &[usize], upper: &[[Vec4; 3]], foot: usize) -> bool {
    let mut lo = Vec3::splat(f32::MAX);
    let mut hi = Vec3::splat(f32::MIN);
    for &i in ids {
        let p = Vec3::from(mesh.tier.vertices[i].pos);
        lo = lo.min(p);
        hi = hi.max(p);
    }
    let span = hi - lo;
    if !(0.042..0.084).contains(&span.x)
        || !(0.005..0.020).contains(&span.z)
        || span.y > 0.025
        || ids.len() < 40
    {
        return false;
    }
    let mut corners = 0u8;
    for &i in ids {
        let [u, v] = mesh.extra[i].hd_uv;
        if (u == 0 || u == u16::MAX) && (v == 0 || v == u16::MAX) {
            corners |= 1 << (u8::from(u > 0) + 2 * u8::from(v > 0));
        }
    }
    if corners != 15 {
        return false;
    }
    let mid = (lo + hi) * 0.5;
    let mut moved = Vec::with_capacity(ids.len());
    for &i in ids {
        let [u, v] = mesh.extra[i].hd_uv.map(|v| v as f32 / 65535.);
        let d = 2. * u - 1.;
        let across = 1. - 2. * d.abs();
        let strand = if u < 0.5 { 1. } else { -1. };
        let edge = 1. - 2. * v;
        let p = mid.xz()
            + Vec2::new(
                span.x * 0.384 * across,
                strand * (0.0065 * across + 0.0026 * edge),
            );
        let Some(hit) = surface(upper, p) else {
            return false;
        };
        let bury = 0.005 * ((across.abs() - 0.70) / 0.30).clamp(0., 1.);
        let overlap = if strand > 0. {
            0.0028 * (1. - across.abs()).powi(2)
        } else {
            0.
        };
        let y = hit.x + 0.0023 - 0.0013 * edge * edge + overlap - bury;
        moved.push((i, Vec3::new(p.x, y, p.y), hit.y));
    }
    for (i, p, weight) in moved {
        let v = &mut mesh.tier.vertices[i];
        v.pos = p.to_array();
        let toe = (255. * weight).round() as u8;
        v.joints = [foot as u8, (foot + 1) as u8, 0, 0];
        v.weights = [255 - toe, toe, 0, 0];
    }
    true
}

pub(super) fn fit(mesh: &mut Mesh, bind: &[[f32; 3]]) {
    for foot in [J_L_FOOT, J_R_FOOT] {
        let Some(&joint) = bind.get(foot) else {
            continue;
        };
        let mut ids = Vec::new();
        let mut lookup = vec![u32::MAX; mesh.extra.len()];
        let mut bands = Vec::new();
        for (i, (e, v)) in mesh.extra.iter().zip(&mesh.tier.vertices).enumerate() {
            if !matches!(e.attrs, [150, _, _, 9])
                || !v
                    .joints
                    .iter()
                    .zip(v.weights)
                    .all(|(&j, w)| w == 0 || (foot..=foot + 1).contains(&(j as usize)))
            {
                continue;
            }
            lookup[i] = ids.len() as u32;
            ids.push(i);
            if v.uv[1] >= 49152 && v.pos[1] > 0.052 {
                bands.push(i);
            }
        }
        if bands.is_empty() || bands.len() > 1024 {
            continue;
        }
        let mut upper = Vec::new();
        let mut triangles = Vec::new();
        for tri in mesh.tier.indices.chunks_exact(3) {
            let ix = [tri[0], tri[1], tri[2]].map(|i| lookup[i as usize]);
            if ix.contains(&u32::MAX) {
                continue;
            }
            triangles.extend_from_slice(&ix);
            let v = ix.map(|i| mesh.tier.vertices[ids[i as usize]]);
            if v.iter().all(|v| v.uv[0] >= 32768 && v.pos[1] > 0.044) {
                upper.push(v.map(|v| {
                    let toe = v
                        .joints
                        .into_iter()
                        .zip(v.weights)
                        .find(|(j, _)| *j as usize == foot + 1)
                        .map_or(0., |(_, w)| w as f32 / 255.);
                    Vec3::from(v.pos).extend(toe)
                }));
            }
        }
        if upper.is_empty() || upper.len() > 4096 {
            continue;
        }
        // The separate piping pieces sit in strictly disjoint depth
        // intervals. Split at a gap wider than the spacing of their knots.
        bands.sort_by(|&a, &b| {
            mesh.tier.vertices[a].pos[2].total_cmp(&mesh.tier.vertices[b].pos[2])
        });
        let mut start = 0;
        let mut adapted = false;
        for end in 1..=bands.len() {
            let z = |j: usize| mesh.tier.vertices[bands[j]].pos[2];
            if end == bands.len() || z(end) - z(end - 1) > 0.005 {
                adapted |= fit_band(mesh, &bands[start..end], &upper, foot);
                start = end;
            }
        }
        if !adapted {
            continue;
        }
        let positions: Vec<_> = ids
            .iter()
            .map(|&i| Vec3::from(mesh.tier.vertices[i].pos))
            .collect();
        let uv: Vec<_> = ids
            .iter()
            .map(|&i| mesh.tier.vertices[i].uv.map(|v| v as f32 / 65535.))
            .collect();
        let mut normals = vec![Vec3::ZERO; ids.len()];
        for tri in triangles.chunks_exact(3) {
            let [a, b, c] = [tri[0], tri[1], tri[2]].map(|i| positions[i as usize]);
            let n = (b - a).cross(c - a);
            for &i in tri {
                normals[i as usize] += n;
            }
        }
        for (k, &i) in ids.iter().enumerate() {
            let v = &mut mesh.tier.vertices[i];
            let [x, y, z, _] = v.normal;
            let rest = Vec3::new(x as f32, y as f32, z as f32).normalize_or(Vec3::Y);
            if v.uv[1] >= 49152 && v.pos[1] > 0.052 {
                normals[k] = normals[k].normalize_or(rest);
                v.normal = pack_normal(normals[k]);
            } else {
                normals[k] = rest;
            }
        }
        let tan = rocketbox::compute_mikkt_tangents(&positions, &normals, &uv, &triangles);
        for (k, &i) in ids.iter().enumerate() {
            let e = &mut mesh.extra[i];
            e.tangent = tan[k];
            // A rigid shoe should not flutter with the shirt. The spare
            // second UV now carries local metres about the ankle.
            e.attrs[0] = 149;
            e.attrs[1] = 0;
            let q = positions[k] - Vec3::from(joint);
            e.hd_uv = [q.x * joint[0].signum() / 0.16 + 0.5, (q.z + 0.1) / 0.40]
                .map(|v| (65535. * v.clamp(0., 1.)).round() as u16);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn portrait_laces_follow_the_upper_panel_and_the_toe_hinge() {
        let heel = Vec4::new(0., 0.050, 0., 0.);
        let outside = Vec4::new(1., 0.050, 0., 0.);
        let toe = Vec4::new(0., 0.036, 1., 1.);
        let panel = [heel, outside, toe];
        let sole = panel.map(|p| Vec4::new(p.x, 0., p.z, 0.));
        let p = Vec2::new(0.2, 0.5);
        for triangles in [[panel, sole], [sole, [toe, outside, heel]]] {
            let contact = surface(&triangles, p).unwrap();
            assert!(contact.distance(Vec2::new(0.043, 0.5)) < 1e-6);
            assert!(surface(&triangles, Vec2::splat(0.8)).is_none());
        }
        assert!(surface(&[[heel, heel, toe]], p).is_none());
    }
}
