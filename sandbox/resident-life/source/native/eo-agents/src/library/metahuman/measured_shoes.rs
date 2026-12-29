// SPDX-License-Identifier: Apache-2.0
//! Post-decode shoe fitting for the authenticated, measured walking study.
//! Work in packed atlas coordinates and preserve all source vertex identities.

#[path = "measured_shirt.rs"]
mod measured_shirt;

use super::{AgentVertex, HeroVertexExtra, Mesh};
use crate::pose_pool::{J_L_FOOT, J_R_FOOT};
use crate::vehicles::pack_normal;
use anyhow::{Result, ensure};
use glam::{Vec2, Vec3, Vec3Swizzles, Vec4, Vec4Swizzles};

/// The caller has verified the source part hashes, EOM ranges and slot roles.
/// Fit the opening to the ankle before projecting laces, then share the
/// upper rim with the calf. These passes depend on the original order.
pub(super) fn fit(mesh: &mut Mesh, bind: &[[f32; 3]]) -> Result<()> {
    ensure!(
        bind.len() == 55 && mesh.tier.vertices.len() == mesh.extra.len(),
        "invalid measured shoe source"
    );
    footwear(mesh);
    laces(mesh, bind);
    for foot in [J_L_FOOT, J_R_FOOT] {
        opening(mesh, bind, foot);
    }
    measured_shirt::fit(mesh, bind);
    Ok(())
}

fn normal(v: &AgentVertex) -> Vec3 {
    let [x, y, z, _] = v.normal;
    Vec3::new(x as f32, y as f32, z as f32).normalize_or(Vec3::Y)
}

fn extent(points: impl Iterator<Item = Vec2>) -> Option<(Vec2, Vec2)> {
    let (mut lo, mut hi) = (Vec2::splat(f32::MAX), Vec2::splat(f32::MIN));
    let mut count = 0;
    for p in points {
        lo = lo.min(p);
        hi = hi.max(p);
        count += 1;
    }
    (count >= 8 && (hi - lo).min_element() > 0.025).then(|| ((lo + hi) * 0.5, (hi - lo) * 0.5))
}

/// Taper a loose high-top opening around the measured ankle. The rigid sole,
/// toe, laces and the lower edge of the upper retain their authored shape.
fn footwear(mesh: &mut Mesh) {
    let vs = &mut mesh.tier.vertices;
    let extra = &mesh.extra;
    for foot in [J_L_FOOT, J_R_FOOT] {
        let collar = |i: usize, v: &AgentVertex| {
            extra[i].attrs[3] == 9 && v.joints[0] as usize == foot && v.weights[0] == 255
        };
        let top = vs
            .iter()
            .enumerate()
            .filter(|&(i, v)| collar(i, v))
            .map(|(_, v)| v.pos[1])
            .fold(0., f32::max);
        if !(0.11..=0.20).contains(&top) {
            continue;
        }
        let Some((centre, radius)) = extent(vs.iter().enumerate().filter_map(|(i, v)| {
            (collar(i, v) && v.pos[1] > top - 0.003).then(|| Vec3::from(v.pos).xz())
        })) else {
            continue;
        };
        if radius.max_element() > 0.085 {
            continue;
        }
        let Some((ankle, skin)) = extent(vs.iter().zip(extra).filter_map(|(v, e)| {
            let p = Vec3::from(v.pos);
            (e.attrs[3] == 0x52 && (p.y - top).abs() < 0.010 && p.xz().distance(centre) < 0.08)
                .then(|| p.xz())
        })) else {
            continue;
        };
        if ankle.distance(centre) > 0.031 {
            continue;
        }
        let rate = ((skin + Vec2::splat(0.007)) / radius).clamp(Vec2::splat(0.64), Vec2::ONE);
        let taper = 0.047;
        for (i, v) in vs.iter_mut().enumerate() {
            let p = Vec3::from(v.pos);
            if !collar(i, v) || p.y <= top - taper {
                continue;
            }
            let u = ((p.y - top) / taper + 1.).clamp(0., 1.);
            let w = u * u * (3. - 2. * u);
            let delta = ankle - centre + (p.xz() - centre) * (rate - Vec2::ONE);
            let q = p.xz() + delta * w;
            v.pos = [q.x, p.y, q.y];
            // Inverse transpose of the differentiable collar taper.
            let n = normal(v);
            let nxz = n.xz() / Vec2::ONE.lerp(rate, w);
            let ny = n.y - nxz.dot(delta) * (6. * u * (1. - u) / taper);
            v.normal = pack_normal(Vec3::new(nxz.x, ny, nxz.y).normalize());
        }
    }
}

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

fn laces(mesh: &mut Mesh, bind: &[[f32; 3]]) {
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
        let tan = crate::rocketbox::compute_mikkt_tangents(&positions, &normals, &uv, &triangles);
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

fn ease(t: f32) -> f32 {
    let v = t.clamp(0., 1.);
    v * v * (3. - 2. * v)
}

/// Transform the authored normal with the cofactor matrix and the tangent
/// with the forward mapping. Chart duplicates keep the same orientation.
fn transport(v: &mut AgentVertex, e: &mut HeroVertexExtra, [dx, dy, dz]: [Vec3; 3]) {
    let n = normal(v);
    let bent = (n.x * dy.cross(dz) + n.y * dz.cross(dx) + n.z * dx.cross(dy)).normalize_or(n);
    v.normal = pack_normal(bent);
    let [x, y, z, sign] = e.tangent;
    let tangent = x as f32 * dx + y as f32 * dy + z as f32 * dz;
    e.tangent = pack_normal(tangent - bent * tangent.dot(bent));
    e.tangent[3] = sign;
}

// Only the ankle-rigid upper can share the turn of the calf. Leave
// the tread, toe and eyelets on their original foot/toe bindings.
fn opening(mesh: &mut Mesh, bind: &[[f32; 3]], foot: usize) {
    let upper = |v: &AgentVertex, e: &HeroVertexExtra| {
        // The lace fit marks the entire shoe as 149. The piping strips
        // occupy the upper quarter of the packed chart in either case.
        matches!(e.attrs, [149 | 150, _, _, 9])
            && v.uv[1] < 49152
            && e.morph_vertex == u32::MAX
            && usize::from(v.joints[0]) == foot
            && v.weights == [255, 0, 0, 0]
    };
    let top = mesh
        .tier
        .vertices
        .iter()
        .zip(&mesh.extra)
        .filter(|(v, e)| upper(v, e))
        .map(|(v, _)| v.pos[1])
        .fold(f32::MIN, f32::max);
    let rise = top - bind[foot][1];
    if !(0.025..=0.060).contains(&rise) {
        return;
    }
    let ankle = Vec3::from(bind[foot]);
    let side = ankle.x.signum();
    // The top opening can clear the ankle but still pinch the medial
    // malleolus one row lower. Measure the skin and upper at that height.
    let mut skin = f32::MAX;
    let mut leather = f32::MAX;
    for (v, e) in mesh.tier.vertices.iter().zip(&mesh.extra) {
        let p = Vec3::from(v.pos) - ankle;
        if p.x.abs() >= 0.06 || p.z.abs() >= 0.04 || !(0.0..0.025).contains(&p.y) {
            continue;
        }
        if matches!(e.attrs, [150, _, _, 0x52]) {
            skin = skin.min(side * p.x);
        } else if upper(v, e) {
            leather = leather.min(side * p.x);
        }
    }
    let gap = skin - leather;
    let relief = if skin < 0. && leather < 0. && gap.abs() < 0.010 {
        (0.003 - gap).clamp(0., 0.003)
    } else {
        0.
    };
    let adjustment = |p: Vec3| {
        let local = p - ankle;
        let medial = ease((-local.x * side - 0.007) / 0.020);
        let height = ease((local.y + 0.018) / 0.025);
        let depth = ease((0.070 - local.z.abs()) / 0.020);
        Vec3::X * (-side * relief * medial * height * depth)
    };
    for (v, e) in mesh.tier.vertices.iter_mut().zip(&mut mesh.extra) {
        if !upper(v, e) {
            continue;
        }
        let p = Vec3::from(v.pos);
        let delta = adjustment(p);
        if delta != Vec3::ZERO {
            let q = p + delta;
            v.pos = q.to_array();
            let axes = [Vec3::X, Vec3::Y, Vec3::Z].map(|axis| {
                axis + (adjustment(p + 0.001 * axis) - adjustment(p - 0.001 * axis)) / 0.002
            });
            transport(v, e, axes);
            if e.attrs[0] == 149 {
                // Keep the material coordinates in the ankle frame used by the lace fit.
                e.hd_uv[0] =
                    (65535. * ((q.x - ankle.x) * side / 0.16 + 0.5).clamp(0., 1.)).round() as u16;
            }
        }
        if v.pos[1] <= ankle.y {
            continue;
        }
        // Limit the gradient at the back of the opening. Transferring
        // the entire rim to the calf can invert the heel during a stride.
        let share = (1. - 1.30 * (top - v.pos[1]) / rise).max(0.);
        let calf = (255. * 0.75 * share).round() as u8;
        if calf > 0 {
            v.joints[1] = (foot - 1) as u8;
            v.weights = [255 - calf, calf, 0, 0];
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn empty() -> Mesh {
        Mesh {
            tier: Default::default(),
            extra: Vec::new(),
            morphs: Default::default(),
        }
    }

    fn vertex(mesh: &mut Mesh, p: [f32; 3], surface: [u8; 4], joint: usize) {
        mesh.tier.vertices.push(AgentVertex {
            pos: p,
            joints: [joint as u8, 0, 0, 0],
            weights: [255, 0, 0, 0],
            normal: pack_normal(Vec3::Z),
            ..Default::default()
        });
        mesh.extra.push(HeroVertexExtra {
            attrs: surface,
            morph_vertex: u32::MAX,
            tangent: [127, 0, 0, -127],
            ..Default::default()
        });
    }

    #[test]
    fn measured_shirt_drapes_the_hem_without_moving_shorts_or_rigging() {
        use crate::pose_pool::{J_L_UARM, J_R_UARM, J_SPINE2};
        let mut mesh = empty();
        let mut bind = [[0.; 3]; 55];
        bind[J_L_UARM][1] = 1.34;
        bind[J_R_UARM][1] = 1.34;
        bind[J_SPINE2][1] = 1.23;
        let shirt = [127, 0, 255, 0x59];
        vertex(&mut mesh, [0.18, 0.86, 0.02], shirt, 0);
        vertex(&mut mesh, [0.18, 0.91, 0.02], shirt, 0);
        vertex(&mut mesh, [0.16, 1.15, 0.02], shirt, J_L_UARM);
        vertex(&mut mesh, [0.10, 1.44, 0.01], shirt, J_SPINE2);
        vertex(&mut mesh, [0.18, 0.91, 0.02], [128, 0, 255, 0x59], 0);
        let before = mesh.tier.vertices.clone();
        fit(&mut mesh, &bind).unwrap();
        let after = &mesh.tier.vertices;
        assert!(after[1].pos[0] > before[1].pos[0]);
        assert!(after[1].pos[1] < before[1].pos[1]);
        assert_eq!(after[4], before[4]);
        for (new, old) in after.iter().zip(before) {
            assert_eq!(new.joints, old.joints);
            assert_eq!(new.weights, old.weights);
            assert_eq!(new.uv, old.uv);
        }
        assert!(mesh.extra.iter().all(|e| e.tangent[3] == -127));
    }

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

    #[test]
    fn measured_lace_strip_updates_both_sides_or_neither() {
        let mut mesh = empty();
        let foot = J_L_FOOT;
        for i in 0..20 {
            for side in [0, 1] {
                let u = i as f32 / 19.;
                vertex(
                    &mut mesh,
                    [0.10 + 0.06 * u, 0.08, 0.01 * side as f32],
                    [150, 0, 0, 9],
                    foot,
                );
                mesh.extra.last_mut().unwrap().hd_uv = [(u * 65535.).round() as u16, side * 65535];
            }
        }
        let ids: Vec<_> = (0..40).collect();
        let before = mesh.tier.vertices.clone();
        let panel = [
            Vec4::new(0., 0.07, -0.10, 0.),
            Vec4::new(0.50, 0.07, -0.10, 0.5),
            Vec4::new(0., 0.07, 0.30, 0.),
        ];
        assert!(!fit_band(&mut mesh, &ids, &[], foot));
        assert_eq!(mesh.tier.vertices, before);
        assert!(fit_band(&mut mesh, &ids, &[panel], foot));
        for (v, orig) in mesh.tier.vertices.iter().zip(before) {
            assert_ne!(v.pos, orig.pos);
            assert_eq!(v.joints, [foot as u8, (foot + 1) as u8, 0, 0]);
            assert_eq!(v.weights[1], (255. * v.pos[0]).round() as u8);
            assert_eq!(u16::from(v.weights[0]) + u16::from(v.weights[1]), 255);
        }
    }

    #[test]
    fn measured_medial_contact_releases_only_the_crowded_side() {
        for side in [-1., 1.] {
            let foot = if side > 0. { J_L_FOOT } else { J_R_FOOT };
            let mut bind = [[0.; 3]; 55];
            bind[foot] = [side * 0.13, 0.08, 0.];
            let mut mesh = empty();
            let upper = [149, 0, 255, 9];
            vertex(&mut mesh, [side * 0.095, 0.10, 0.], upper, foot);
            vertex(&mut mesh, [side * 0.165, 0.10, 0.], upper, foot);
            vertex(&mut mesh, [side * 0.130, 0.12, 0.05], upper, foot);
            vertex(&mut mesh, [side * 0.095, 0.05, 0.], upper, foot);
            vertex(
                &mut mesh,
                [side * 0.094, 0.10, 0.],
                [150, 0, 255, 0x52],
                foot - 1,
            );
            let before = mesh.tier.vertices.clone();
            opening(&mut mesh, &bind, foot);
            let after = &mesh.tier.vertices;
            assert!((after[0].pos[0] - side * 0.092).abs() < 1e-6);
            assert_eq!(after[1].pos, before[1].pos);
            assert_eq!(after[2].pos, before[2].pos);
            assert_eq!(after[3..], before[3..]);
            assert_eq!(after[0].uv, before[0].uv);
            assert_eq!(after[0].weights, after[1].weights);
            assert_eq!(after[0].joints, after[1].joints);
            assert_eq!(mesh.extra[0].tangent[3], -127);

            mesh.tier.vertices = before.clone();
            mesh.tier.vertices[4].pos[0] = side * 0.103;
            opening(&mut mesh, &bind, foot);
            assert_eq!(mesh.tier.vertices[0].pos, before[0].pos);
        }
    }

    #[test]
    fn opening_bends_with_the_calf_but_keeps_sole_and_laces_rigid() {
        let mut mesh = empty();
        let mut bind = [[0.; 3]; 55];
        bind[J_L_FOOT][1] = 0.08;
        let leather = [149, 0, 255, 9];
        for y in [0., 0.08, 0.10, 0.12, 0.12] {
            vertex(&mut mesh, [0.15, y, 0.04], leather, J_L_FOOT);
        }
        vertex(&mut mesh, [0.15, 0.11, 0.06], leather, J_L_FOOT);
        mesh.tier.vertices[5].uv[1] = 49152;
        vertex(&mut mesh, [0.15, 0.10, 0.07], leather, J_L_FOOT + 1);
        mesh.tier.vertices[4].uv = [10, 90];
        let before = mesh.tier.vertices.clone();
        fit(&mut mesh, &bind).unwrap();
        let v = &mesh.tier.vertices;
        assert_eq!(v[..2], before[..2]);
        assert_eq!(v[5..], before[5..]);
        assert_eq!(v[3].joints[1] as usize, J_L_FOOT - 1);
        assert_eq!(v[3].weights, v[4].weights);
        assert_eq!(v[3].joints, v[4].joints);
        assert_eq!(v[4].uv, before[4].uv);
        assert!(0 < v[2].weights[1] && v[2].weights[1] < v[3].weights[1]);
        for (point, orig) in v.iter().zip(before) {
            assert_eq!(point.pos, orig.pos);
            assert_eq!(point.weights.into_iter().map(u16::from).sum::<u16>(), 255);
        }
    }
}
