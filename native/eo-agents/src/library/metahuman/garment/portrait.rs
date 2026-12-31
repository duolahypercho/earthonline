// SPDX-License-Identifier: Apache-2.0
//! The authored fit already includes a relaxed shirt. Keep its relief and
//! ease the fabric across the chest and waist in the measured bind.

use super::super::{AgentVertex, HeroVertexExtra, Mesh, envelope};
use crate::pose_pool::{J_L_FOOT, J_L_UARM, J_R_FOOT, J_R_UARM, J_SPINE2};
use glam::Vec3;

fn shirt(extra: &HeroVertexExtra) -> bool {
    matches!(extra.attrs, [127, _, _, 0x59]) && extra.morph_vertex == u32::MAX
}

struct Panel {
    hem: f32,
    length: f32,
    upper: f32,
    span: f32,
    chest: f32,
    bridge: f32,
    hollow: [f32; 2],
}

impl Panel {
    fn measure(mesh: &Mesh, bind: &[[f32; 3]]) -> Option<Self> {
        let points = || {
            mesh.tier
                .vertices
                .iter()
                .zip(&mesh.extra)
                .filter(|(_, e)| shirt(e))
        };
        let mut hem = f32::MAX;
        let mut collar = f32::MIN;
        let mut arm = f32::MAX;
        for (v, _) in points() {
            let y = v.pos[1];
            hem = hem.min(y);
            collar = collar.max(y);
            if v.joints
                .into_iter()
                .zip(v.weights)
                .any(|(j, w)| w > 0 && matches!(usize::from(j), J_L_UARM | J_R_UARM))
            {
                arm = arm.min(y);
            }
        }
        let length = collar - hem;
        if !(0.35..=0.90).contains(&length) {
            return None;
        }
        let upper = ((arm - hem) / length).min(0.52);
        let span = (bind[J_L_UARM][1] + bind[J_R_UARM][1]) * 0.5 - hem;
        let chest = (bind[J_SPINE2][1] - hem) / span;
        if upper < 0.35 || !(0.30..=0.75).contains(&span) || !(0.65..=0.95).contains(&chest) {
            return None;
        }

        // Compare the centre of the front panel with its two shoulders
        // below the chest pivot. A convex panel needs no extra room.
        let mut depth = [0.; 2];
        let mut weight = [0.; 2];
        let mut profile = [0.; 6];
        let mut rows = [0.; 6];
        for (v, _) in points() {
            let [x, y, z] = v.pos;
            let x = x.abs() / span;
            let h = (y - hem) / span;
            let front = envelope::ease((z / span - 0.15) / 0.067);
            // Measure the lateral front panel between the ribs and the
            // chest pivot. The centre bridge misses the return under the
            // chest on some fits, even when the centre itself is convex.
            let lateral = envelope::ease((0.055 - (x - 0.22).abs()) / 0.035);
            if lateral * front > 0. {
                for i in 0..rows.len() {
                    let level = chest - 0.31 + i as f32 * 0.06;
                    let w = lateral * front * envelope::ease((0.045 - (h - level).abs()) / 0.029);
                    profile[i] += w * z;
                    rows[i] += w;
                }
            }
            let band = envelope::ease((h - chest + 0.16) / 0.05)
                * envelope::ease((chest - 0.04 - h) / 0.05);
            let center = envelope::ease((0.05 - x) / 0.027);
            let side = envelope::ease((x - 0.08) / 0.036) * envelope::ease((0.19 - x) / 0.042);
            for (i, sample) in [center, side].into_iter().enumerate() {
                let w = front * band * sample;
                depth[i] += z * w;
                weight[i] += w;
            }
        }
        let bridge = if weight[0].min(weight[1]) >= 4. {
            (depth[1] / weight[1] - depth[0] / weight[0]).clamp(0., 0.04 * span)
        } else {
            0.
        };
        // Bridge only a measured depression. Its depth comes from the
        // chord between the ends of the profile, its height from the
        // centroid of the recessed rows.
        let mut hollow = [0.; 2];
        if rows.iter().all(|&w| w >= 3.) {
            let first = profile[0] / rows[0];
            let last = profile[5] / rows[5];
            let mut moment = 0.;
            let mut total = 0.;
            let mut depth = 0.0f32;
            for i in 1..5 {
                let chord = first + (last - first) * i as f32 / 5.;
                let gap = (chord - profile[i] / rows[i]).max(0.);
                moment += gap * (0.31 - i as f32 * 0.06);
                total += gap;
                depth = depth.max(gap);
            }
            if depth > 0.003 * span {
                hollow = [moment / total, (0.82 * depth).min(0.018 * span)];
            }
        }
        Some(Self {
            hem,
            length,
            upper,
            span,
            chest,
            bridge,
            hollow,
        })
    }

    fn offset(&self, p: Vec3) -> Vec3 {
        let y = p.y - self.hem;
        let h = y / self.span;
        let x = p.x.abs() / self.span;
        let front = envelope::ease((p.z / self.span - 0.15) / 0.067);
        let center = envelope::ease((0.155 - x) / 0.112);
        let rise = envelope::ease((h - self.chest + 0.30) / 0.20)
            * envelope::ease((self.chest + 0.14 - h) / 0.24);
        let bridge = self.bridge * front * center * rise;

        // Let the sides hang straighter across the waist and leave
        // the armhole free. Retain the measured volume at the front.
        let waist = envelope::ease((h - 0.12) / 0.36)
            * envelope::ease((self.chest - 0.04 - h) / 0.32)
            * envelope::ease((0.48 - x) / 0.08);
        let panel =
            Vec3::new(0.057 * p.x, 0., 0.028 * p.z - 0.007 * self.span) * waist + Vec3::Z * bridge;

        // The original hem clearance protects the waistband through
        // hip flexion. Release it over the lower panel as the two separate.
        let clearance = envelope::ease((0.215 - y) / 0.135);
        if clearance == 0. {
            return panel;
        }
        let local = (p - Vec3::Y * self.hem) / self.length;
        let hem = self.length * envelope::drape(local, self.upper);
        let adjusted = panel.lerp(hem, clearance);
        // The front edge crosses the shorts in deep hip flexion. Give
        // the overlapping part a slight lift and clearance before the
        // panel turns inward. Preserve the side seams and the back.
        let front = p + adjusted;
        let allowance = envelope::ease((0.075 - (front.y - self.hem)) / 0.060)
            * envelope::ease((0.145 - front.x.abs()) / 0.070)
            * envelope::ease((front.z - 0.105) / 0.028);
        adjusted + Vec3::new(0., 0.002, 0.001) * allowance
    }
}

/// Ease the fitted chart after simplification. Otherwise the small change to
/// its surface metric can redirect collapses into the unrelated armhole.
pub(in super::super) struct Chest {
    span: f32,
    pivot: f32,
    bridge: f32,
    level: f32,
    depth: f32,
}

impl Chest {
    fn offset(&self, p: Vec3) -> Vec3 {
        let x = p.x.abs() / self.span;
        let h = (p.y - self.pivot) / self.span;
        let front = envelope::ease((p.z / self.span - 0.15) / 0.067);
        let side = envelope::ease((0.34 - x) / 0.09);
        let rib = envelope::ease(1. - (h + self.level).abs() / 0.135);
        // The two bridges meet at the sternum. Avoid applying the full
        // lateral relief where the centre is already being raised.
        let overlap = envelope::ease((self.bridge / self.span - 0.003) / 0.025);
        let middle = 1. - overlap * envelope::ease((0.14 - x) / 0.115);
        Vec3::Z * (self.depth * front * side * rib * middle)
    }

    pub(in super::super) fn apply(&self, vertices: &mut [AgentVertex], extra: &mut [HeroVertexExtra]) {
        for (v, e) in vertices.iter_mut().zip(extra) {
            // Distant tiers retain the cloth role but omit the HD chart.
            if !shirt(e) && !(e.attrs[3] == 0 && crate::vertex_role(v.tag) == crate::M_ROLE_CLOTH) {
                continue;
            }
            let p = Vec3::from(v.pos);
            let delta = self.offset(p);
            if delta == Vec3::ZERO {
                continue;
            }
            v.pos = (p + delta).to_array();
            let axes = [Vec3::X, Vec3::Y, Vec3::Z].map(|axis| {
                axis + (self.offset(p + 0.001 * axis) - self.offset(p - 0.001 * axis)) / 0.002
            });
            envelope::transport(v, e, axes);
        }
    }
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
        let medial = envelope::ease((-local.x * side - 0.007) / 0.020);
        let height = envelope::ease((local.y + 0.018) / 0.025);
        let depth = envelope::ease((0.070 - local.z.abs()) / 0.020);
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
            envelope::transport(v, e, axes);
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

pub(in super::super) fn fit(mesh: &mut Mesh, bind: &[[f32; 3]]) -> Option<Chest> {
    if bind.len() <= J_R_FOOT {
        return None;
    }
    for foot in [J_L_FOOT, J_R_FOOT] {
        opening(mesh, bind, foot);
    }
    let panel = Panel::measure(mesh, bind)?;
    let mut lo = Vec3::from(mesh.tier.min);
    let mut hi = Vec3::from(mesh.tier.max);
    for (v, e) in mesh.tier.vertices.iter_mut().zip(&mut mesh.extra) {
        if !shirt(e) {
            continue;
        }
        let p = Vec3::from(v.pos);
        let offset = panel.offset(p);
        if offset == Vec3::ZERO {
            continue;
        }
        let q = p + offset;
        v.pos = q.to_array();
        lo = lo.min(q);
        hi = hi.max(q);
        let axes = [Vec3::X, Vec3::Y, Vec3::Z].map(|axis| {
            axis + (panel.offset(p + 0.001 * axis) - panel.offset(p - 0.001 * axis)) / 0.002
        });
        envelope::transport(v, e, axes);
    }
    mesh.tier.min = lo.to_array();
    mesh.tier.max = hi.to_array();
    let [level, depth] = panel.hollow;
    (depth > 0.).then_some(Chest {
        span: panel.span,
        pivot: bind[J_SPINE2][1],
        bridge: panel.bridge,
        level,
        depth,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vehicles::pack_normal;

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

    fn empty() -> Mesh {
        Mesh {
            tier: Default::default(),
            extra: Vec::new(),
            morphs: Default::default(),
        }
    }

    #[test]
    fn measured_front_bridges_a_hollow_and_keeps_hem_clearance() {
        let mut mesh = empty();
        let mut bind = [[0.; 3]; 55];
        bind[J_L_UARM][1] = 1.4;
        bind[J_R_UARM][1] = 1.4;
        bind[J_SPINE2][1] = 1.32;
        let top = [127, 70, 255, 0x59];
        for y in [1.26, 1.265, 1.27, 1.275, 1.28] {
            for x in [-0.07, 0., 0.07] {
                vertex(
                    &mut mesh,
                    [x, y, if x == 0. { 0.125 } else { 0.14 }],
                    top,
                    J_SPINE2,
                );
            }
        }
        vertex(&mut mesh, [0.12, 0.90, 0.09], top, J_SPINE2);
        vertex(&mut mesh, [0.12, 0.96, 0.09], top, J_SPINE2);
        vertex(&mut mesh, [0.24, 1.24, 0.05], top, J_L_UARM);
        vertex(&mut mesh, [0.03, 1.5, 0.02], top, J_SPINE2);
        vertex(&mut mesh, [0.12, 1.14, 0.10], top, J_SPINE2);
        vertex(&mut mesh, [0.12, 1.14, 0.10], top, J_SPINE2);
        mesh.tier.vertices[20].uv = [400, 200];
        mesh.extra[20].hd_uv = [150, 100];
        vertex(
            &mut mesh,
            [0.12, 1.14, 0.10],
            [128, 70, 255, 0x59],
            J_SPINE2,
        );
        let before = mesh.tier.vertices.clone();
        let panel = Panel::measure(&mesh, &bind).unwrap();
        assert!((panel.bridge - 0.015).abs() < 1e-6);
        let expected = Vec3::from(before[16].pos);
        let local = (expected - Vec3::Y * panel.hem) / panel.length;
        let expected = expected + panel.length * envelope::drape(local, panel.upper);
        let _ = fit(&mut mesh, &bind);
        let after = &mesh.tier.vertices;
        assert!((Vec3::from(after[16].pos) - expected).length() < 1e-6);
        assert_eq!(after[17], before[17]);
        assert_eq!(after[18], before[18]);
        assert_eq!(after[21], before[21]);
        assert!(after[7].pos[2] > before[7].pos[2] + 0.010);
        assert!(after[19].pos[0] > before[19].pos[0]);
        assert_eq!(after[19].pos, after[20].pos);
        assert_eq!(after[19].normal, after[20].normal);
        assert_eq!(after[20].uv, before[20].uv);
        assert_eq!(mesh.extra[20].hd_uv, [150, 100]);
        assert_eq!(mesh.extra[20].tangent[3], -127);
        for (v, orig) in after.iter().zip(before) {
            assert_eq!(v.joints, orig.joints);
            assert_eq!(v.weights, orig.weights);
        }
    }

    #[test]
    fn a_lateral_hollow_relaxes_before_the_armhole() {
        let mut mesh = empty();
        let mut bind = [[0.; 3]; 55];
        bind[J_SPINE2][1] = 1.32;
        bind[J_L_UARM][1] = 1.4;
        bind[J_R_UARM][1] = 1.4;
        let shirt = [127, 70, 255, 0x59];
        vertex(&mut mesh, [0., 0.9, 0.1], shirt, J_SPINE2);
        vertex(&mut mesh, [0.25, 1.24, 0.05], shirt, J_L_UARM);
        vertex(&mut mesh, [0.04, 1.5, 0.02], shirt, J_SPINE2);
        for i in 0..6 {
            let y = 1.32 - 0.5 * (0.31 - i as f32 * 0.06);
            let z = if i == 3 { 0.13 } else { 0.14 };
            for x in [-0.115, -0.110, 0.110, 0.115] {
                vertex(&mut mesh, [x, y, z], shirt, J_SPINE2);
            }
        }
        let panel = Panel::measure(&mesh, &bind).unwrap();
        assert!((panel.hollow[0] - 0.13).abs() < 1e-5);
        assert!((panel.hollow[1] - 0.0082).abs() < 1e-5);
        let chest = fit(&mut mesh, &bind).unwrap();
        let change = |p| chest.offset(p);
        let p = Vec3::new(0.11, 1.255, 0.13);
        assert!((change(p).z - 0.0082).abs() < 1e-5);
        assert_eq!(change(p), change(Vec3::new(-p.x, p.y, p.z)));
        for outside in [
            Vec3::new(0.18, p.y, p.z),
            Vec3::new(p.x, 1.40, p.z),
            Vec3::new(p.x, 1.08, p.z),
            Vec3::new(p.x, p.y, -p.z),
        ] {
            assert_eq!(change(outside), Vec3::ZERO);
        }
        let prior = mesh.tier.vertices.clone();
        let charts = mesh.extra.clone();
        chest.apply(&mut mesh.tier.vertices, &mut mesh.extra);
        assert_eq!(mesh.tier.vertices[..3], prior[..3]);
        assert!((mesh.tier.vertices[15].pos[2] - prior[15].pos[2] - 0.0082).abs() < 1e-5);
        for (v, old) in mesh.tier.vertices.iter().zip(prior) {
            assert_eq!(v.weights, old.weights);
            assert_eq!(v.joints, old.joints);
            assert_eq!(v.uv, old.uv);
        }
        for (e, old) in mesh.extra.iter().zip(charts) {
            assert_eq!(e.hd_uv, old.hd_uv);
            assert_eq!(e.attrs, old.attrs);
            assert_eq!(e.tangent[3], old.tangent[3]);
        }
        for point in &mut mesh.tier.vertices[3..] {
            point.pos[2] = 0.14;
        }
        assert_eq!(Panel::measure(&mesh, &bind).unwrap().hollow, [0.; 2]);
    }

    #[test]
    fn the_waistband_relief_is_local_to_the_front_turn() {
        let panel = Panel {
            hem: 0.9,
            length: 0.60,
            upper: 0.52,
            span: 0.50,
            chest: 0.84,
            bridge: 0.,
            hollow: [0.; 2],
        };
        for (p, correction) in [
            (Vec3::new(0.04, 0.91, 0.16), Vec3::new(0., 0.002, 0.001)),
            (Vec3::new(0.04, 0.91, -0.16), Vec3::ZERO),
            (Vec3::new(0.16, 0.91, 0.08), Vec3::ZERO),
            (Vec3::new(0.04, 0.979, 0.16), Vec3::ZERO),
        ] {
            let local = (p - Vec3::Y * panel.hem) / panel.length;
            let baseline = panel.length * envelope::drape(local, panel.upper);
            assert!((panel.offset(p) - baseline - correction).length() < 1e-6);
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
        let _ = fit(&mut mesh, &bind);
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
