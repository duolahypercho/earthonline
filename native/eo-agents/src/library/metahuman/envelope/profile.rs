//! Fitted body changes in rest space. The imported shirt and shorts are
//! the visible surface of the torso. Preserve ease over the hips and let
//! the jersey bridge the abdomen. The only muscle relief is on exposed skin.
use super::{ease, transport};
use crate::humans::Build;
use crate::library::metahuman::Mesh;
use crate::pose_pool::{
    J_L_CALF, J_L_FARM, J_L_FOOT, J_L_THIGH, J_L_UARM, J_R_CALF, J_R_FARM, J_R_FOOT, J_R_THIGH,
    J_R_UARM,
};
use glam::Vec3;

fn band(y: f32, low: f32, peak: f32, high: f32) -> f32 {
    ease((y - low) / (peak - low)) * ease((high - y) / (high - peak))
}

fn torso(p: Vec3, b: &Build) -> Vec3 {
    let waist = band(p.y, 1.07, 1.15, 1.26);
    let hips = band(p.y, 0.82, 0.95, 1.08);
    let chest = band(p.y, 1.20, 1.31, 1.39);
    let front = ease((p.z - 0.04) / 0.06);
    let panel = ease((0.13 - p.x.abs()) / 0.07);
    let back = ease((-p.z - 0.02) / 0.075);
    let fat = b.fat - 0.30;
    let muscle = b.muscle - 0.32;
    let width = waist * (0.080 * b.waist - 0.075 * b.frame + 0.05 * fat)
        + hips * (0.072 * b.hips + 0.010 * b.frame + 0.015 * fat)
        + chest * (0.036 * b.chest - 0.032 * b.frame + 0.04 * muscle);
    let depth = waist * (0.06 * b.waist - (0.04 + 0.08 * front) * b.frame + 0.07 * fat)
        + hips * 0.012 * fat;
    Vec3::new(
        p.x * width,
        0.,
        p.z * depth + front * panel * chest * (0.014 * b.frame + 0.019 * b.chest)
            - back * hips * (0.022 * b.seat + 0.004 * b.frame),
    )
}

fn limb(p: Vec3, b: &Build, bind: &[[f32; 3]], joint: usize) -> Vec3 {
    let start = Vec3::from(bind[joint]);
    let axis = Vec3::from(bind[joint + 1]) - start;
    let t = (p - start).dot(axis) / axis.length_squared();
    let radial = p - (start + axis * t);
    let upper = matches!(joint, J_L_UARM | J_R_UARM | J_L_THIGH | J_R_THIGH);
    let belly = band(t, 0., if upper { 0.46 } else { 0.32 }, 1.);
    let soft = ease(t / 0.18) * ease((1. - t) / 0.19);
    let muscle = 0.095 * (b.muscle - 0.32) * belly;
    let fat = 0.065 * (b.fat - 0.30) * soft;
    let tone = 0.026
        * b.definition
        * belly
        * (1. - b.fat)
        * (2. * radial.z.powi(2) / radial.length_squared().max(0.0001) - 1.);
    radial * (muscle + fat + tone)
}

fn offset(p: Vec3, b: &Build, bind: &[[f32; 3]], tag: u8) -> Vec3 {
    let left = p.x > 0.;
    if tag == 9 {
        let ankle = bind[if left { J_L_FOOT } else { J_R_FOOT }];
        return Vec3::X * ((p.x - ankle[0]) * 0.075 * b.shoe * ease((0.13 - p.y) / 0.05));
    }
    if p.y < 0.88 {
        let knee = if left { J_L_CALF } else { J_R_CALF };
        let thigh = if left { J_L_THIGH } else { J_R_THIGH };
        let above = ease((p.y - bind[knee][1] + 0.04) / 0.08);
        let radius = limb(p, b, bind, knee).lerp(limb(p, b, bind, thigh), above)
            * ease((p.x.abs() - 0.04) / 0.07);
        let blend = ease((p.y - 0.66) / 0.07);
        return (radius * ease((p.y - 0.22) / 0.09)).lerp(torso(p, b), blend);
    }
    if p.x.abs() < 0.23 {
        return torso(p, b);
    }
    let shoulder = if left { J_L_UARM } else { J_R_UARM };
    let elbow = if left { J_L_FARM } else { J_R_FARM };
    let upper = ease((p.x.abs() - bind[elbow][0].abs() + 0.04) / 0.08);
    let arm = limb(p, b, bind, shoulder).lerp(limb(p, b, bind, elbow), upper);
    let mix = ease((p.x.abs() - 0.25) / 0.06);
    torso(p, b).lerp(arm, mix)
}

pub(in super::super) fn fit_profile(mesh: &mut Mesh, build: &Build, bind: &[[f32; 3]]) {
    if bind.len() <= J_R_FOOT
        || !mesh
            .extra
            .iter()
            .any(|e| matches!(e.attrs, [127, _, _, 0x59]))
    {
        return;
    }
    let mut lo = Vec3::from(mesh.tier.min);
    let mut hi = Vec3::from(mesh.tier.max);
    for (v, e) in mesh.tier.vertices.iter_mut().zip(&mut mesh.extra) {
        if !matches!(
            e.attrs,
            [127 | 128, _, _, 0x59] | [150, _, _, 0x52] | [149, _, _, 9]
        ) {
            continue;
        }
        let p = Vec3::from(v.pos);
        let field = |p| offset(p, build, bind, e.attrs[3]);
        let delta = field(p);
        if delta == Vec3::ZERO {
            continue;
        }
        let q = p + delta;
        lo = lo.min(q);
        hi = hi.max(q);
        v.pos = q.to_array();
        let axes = [Vec3::X, Vec3::Y, Vec3::Z]
            .map(|axis| axis + (field(p + 0.001 * axis) - field(p - 0.001 * axis)) / 0.002);
        transport(v, e, axes);
    }
    mesh.tier.min = lo.to_array();
    mesh.tier.max = hi.to_array();
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{AgentVertex, HeroVertexExtra, people::CookedTier, vehicles::pack_normal};

    #[test]
    fn profile_preserves_contacts_and_chart_seams() {
        let ids = [
            ([0.08, 1.31, 0.12], [127, 0, 0, 0x59]),
            ([0.08, 1.31, 0.12], [127, 0, 0, 0x59]),
            ([0.18, 1.14, 0.], [127, 0, 0, 0x59]),
            ([0.18, 0.95, 0.], [128, 0, 0, 0x59]),
            ([0.05, 0.95, -0.12], [128, 0, 0, 0x59]),
            ([0.10, 1.52, 0.03], [127, 0, 0, 0x59]),
            ([0.02, 1.65, 0.11], [158, 0, 0, 0x11]),
            ([0.19, 0.00, 0.12], [149, 0, 0, 9]),
            ([0.16, 0.15, 0.01], [149, 0, 0, 9]),
        ];
        let mut mesh = Mesh {
            tier: CookedTier {
                vertices: ids
                    .iter()
                    .map(|&(pos, _)| AgentVertex {
                        pos,
                        normal: pack_normal(Vec3::Z),
                        weights: [255, 0, 0, 0],
                        ..Default::default()
                    })
                    .collect(),
                ..Default::default()
            },
            extra: ids
                .iter()
                .map(|&(_, attrs)| HeroVertexExtra {
                    attrs,
                    tangent: [127, 0, 0, -127],
                    ..Default::default()
                })
                .collect(),
            morphs: Default::default(),
        };
        mesh.tier.vertices[1].uv = [0, 65535];
        let mut bind = [[0.; 3]; 55];
        bind[J_L_FOOT] = [0.14, 0.095, -0.02];
        bind[J_L_CALF] = [0.13, 0.51, 0.];
        bind[J_L_THIGH] = [0.11, 0.96, 0.];
        let original = mesh.tier.vertices.clone();
        fit_profile(&mut mesh, &Build::default(), &bind);
        assert_eq!(mesh.tier.vertices, original);
        fit_profile(
            &mut mesh,
            &Build {
                chest: 1.,
                waist: -1.,
                hips: 1.,
                seat: 1.,
                shoe: 1.,
                ..Default::default()
            },
            &bind,
        );
        let v = &mesh.tier.vertices;
        assert_eq!(v[0].pos, v[1].pos);
        assert_eq!(v[0].normal, v[1].normal);
        assert_eq!(v[1].uv, original[1].uv);
        assert!(v[0].pos[2] > original[0].pos[2]);
        assert!(v[2].pos[0] < original[2].pos[0]);
        assert!(v[3].pos[0] > original[3].pos[0]);
        assert!(v[4].pos[2] < original[4].pos[2]);
        assert_eq!(v[5..7], original[5..7]);
        assert!(v[7].pos[0] > original[7].pos[0]);
        assert_eq!(v[7].pos[1], original[7].pos[1]);
        assert_eq!(v[8], original[8]);
    }
}
