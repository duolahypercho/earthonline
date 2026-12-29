// SPDX-License-Identifier: Apache-2.0
//! Approximate external landmarks on a specific fitted portrait mesh.
//! Bind once per model and live tier. Interpolate *after* skinning all three
//! local corners. These are surface observations, not anatomical joint centres.
use anyhow::{Context, Result, ensure};
use eo_agents::{
    AgentVertex, CLASS_PERSON, M_ROLE_BODY_SKIN, M_ROLE_CLOTH, library::Library, pose_pool::*,
    vertex_role,
};
use glam::Vec3;

#[derive(Clone, Copy, Debug)]
pub(crate) struct Anchor {
    pub name: &'static str,
    pub joint: usize,
    pub indices: [u32; 3],
    pub bary: [f32; 3],
    pub rest: Vec3,
}

struct Site {
    name: &'static str,
    joint: usize,
    side: f32,
    centre: Vec3,
    out: Vec3,
    reach: f32,
    bones: u64,
    // Centre ray plus four near neighbours to avoid chart seams and slivers.
    offsets: [Vec3; 5],
    hits: [Option<(f32, Anchor)>; 5],
}

impl Site {
    fn accepts(&self, v: &AgentVertex) -> bool {
        if self.side != 0. && self.side * v.pos[0] <= 0. {
            return false;
        }
        let mut total = 0u16;
        let mut local = 0u16;
        for (j, w) in v.joints.into_iter().zip(v.weights) {
            if w == 0 {
                continue;
            }
            if usize::from(j) >= LIVE_POSE_JOINTS {
                return false;
            }
            total += u16::from(w);
            if self.bones & (1u64 << j) != 0 {
                local += u16::from(w);
            }
        }
        total > 0 && local * 2 >= total
    }

    fn consider(&mut self, indices: [u32; 3], [a, b, c]: [Vec3; 3]) {
        // Intersect the outward line with the triangle in bind space.
        // Retain the outermost layer on each ray, independent of winding.
        let ab = b - a;
        let ac = c - a;
        let n = ab.cross(ac);
        let det = n.dot(self.out);
        if det.abs() < 1e-10 || det.abs() < 0.08 * n.length() {
            return;
        }
        for (hit, offset) in self.hits.iter_mut().zip(self.offsets) {
            let ap = self.centre + offset - a;
            let t = -ap.dot(n) / det;
            if !(0.002..=self.reach).contains(&t) || hit.is_some_and(|(d, _)| d >= t) {
                continue;
            }
            let v = ap.cross(ac).dot(self.out) / det;
            let w = ab.cross(ap).dot(self.out) / det;
            let bary = [1. - v - w, v, w];
            if bary.iter().all(|x| *x >= 0.) {
                *hit = Some((
                    t,
                    Anchor {
                        name: self.name,
                        joint: self.joint,
                        indices,
                        bary,
                        rest: a * bary[0] + b * v + c * w,
                    },
                ));
            }
        }
    }

    fn finish(self) -> Option<Anchor> {
        // Prefer the centre unless it lands within 2% of a triangle edge.
        let mut best = None;
        let mut margin = -1.0f32;
        for (_, anchor) in self.hits.into_iter().flatten() {
            let m = Vec3::from(anchor.bary).min_element();
            if m > margin {
                best = Some(anchor);
                margin = m;
                if m >= 0.02 {
                    break;
                }
            }
        }
        best
    }
}

fn site(
    name: &'static str,
    joint: usize,
    side: f32,
    centre: Vec3,
    direction: Vec3,
    reach: f32,
    bones: &[usize],
) -> Site {
    let out = direction.normalize();
    let (u, v) = out.any_orthonormal_pair();
    Site {
        name,
        joint,
        side,
        centre,
        out,
        reach,
        bones: bones.iter().fold(0, |m, &j| m | (1u64 << j)),
        offsets: [Vec3::ZERO, u, -u, v, -v].map(|p| p * 0.005),
        hits: [None; 5],
    }
}

fn layout(bind: &[[f32; 3]]) -> Vec<Site> {
    let p = |j: usize| Vec3::from(bind[j]);
    let front = Vec3::Z;
    let up = Vec3::Y;
    let chest = p(J_SPINE2).lerp(p(J_NECK), 0.48);
    let ribs = p(J_SPINE1).lerp(p(J_SPINE2), 0.58);
    let trunk = &[J_SPINE, J_SPINE1, J_SPINE2, J_NECK, J_L_CLAV, J_R_CLAV];
    let mut sites = vec![
        site("CLAV", J_SPINE2, 0., chest, front, 0.24, trunk),
        site("C7", J_NECK, 0., chest, -front, 0.20, trunk),
        site("STRN", J_SPINE2, 0., ribs, front, 0.25, trunk),
        site("T10", J_SPINE1, 0., ribs, -front, 0.21, trunk),
    ];
    // Bip01 bind axes are +X left, +Y up and +Z anterior. The arms slope
    // downwards, so take wrist and elbow directions across the arm axis.
    for (s, [clav, arm, elbow, hand, hip, knee, foot, toe], names) in [
        (
            1.0f32,
            [
                J_L_CLAV, J_L_UARM, J_L_FARM, J_L_HAND, J_L_THIGH, J_L_CALF, J_L_FOOT, J_L_TOE,
            ],
            [
                "LSHO", "LUPA", "LELB", "LFRM", "LWRA", "LWRB", "LASI", "LPSI", "LTHI", "LKNE",
                "LTIB", "LANK", "LHEE", "LTOE",
            ],
        ),
        (
            -1.,
            [
                J_R_CLAV, J_R_UARM, J_R_FARM, J_R_HAND, J_R_THIGH, J_R_CALF, J_R_FOOT, J_R_TOE,
            ],
            [
                "RSHO", "RUPA", "RELB", "RFRM", "RWRA", "RWRB", "RASI", "RPSI", "RTHI", "RKNE",
                "RTIB", "RANK", "RHEE", "RTOE",
            ],
        ),
    ] {
        let [
            sho,
            upa,
            elb,
            frm,
            wra,
            wrb,
            asi,
            psi,
            thi,
            kne,
            tib,
            ank,
            hee,
            tip,
        ] = names;
        let lateral = Vec3::X * s;
        let radial = front.cross(p(hand) - p(elbow)).normalize_or(up) * s;
        let wrist = p(hand).lerp(p(elbow), 0.065);
        let pelvis = p(hip).lerp(p(J_PELVIS), 0.12) + up * 0.035;
        let heel = p(foot).with_y(p(foot).y * 0.50);
        let arm_bones = &[arm, elbow, hand];
        let leg_bones = &[hip, knee, foot];
        let waist = &[J_PELVIS, J_SPINE, hip];
        sites.extend([
            site(
                sho,
                arm,
                s,
                p(arm),
                up + lateral * 3.0 + front * 1.5,
                0.15,
                &[J_SPINE2, clav, arm],
            ),
            site(
                upa,
                arm,
                s,
                p(arm).lerp(p(elbow), 0.55),
                radial,
                0.14,
                arm_bones,
            ),
            site(
                elb,
                elbow,
                s,
                p(elbow),
                radial - front * 0.4,
                0.11,
                arm_bones,
            ),
            site(
                frm,
                elbow,
                s,
                p(elbow).lerp(p(hand), 0.45),
                radial,
                0.10,
                arm_bones,
            ),
            site(wra, hand, s, wrist, radial, 0.085, arm_bones),
            site(wrb, hand, s, wrist, -radial, 0.085, arm_bones),
            site(asi, hip, s, pelvis, front + lateral * 0.22, 0.22, waist),
            site(psi, hip, s, pelvis, -front, 0.22, waist),
            site(
                thi,
                hip,
                s,
                p(hip).lerp(p(knee), 0.67),
                lateral + front * 0.80,
                0.17,
                leg_bones,
            ),
            site(kne, knee, s, p(knee), lateral, 0.13, leg_bones),
            site(
                tib,
                knee,
                s,
                p(knee).lerp(p(foot), 0.5),
                lateral + front * 0.35,
                0.12,
                leg_bones,
            ),
            site(ank, foot, s, p(foot), lateral, 0.10, &[knee, foot, toe]),
            site(hee, foot, s, heel, -front, 0.15, &[foot, toe]),
            site(tip, toe, s, p(toe), up + front * 0.25, 0.12, &[foot, toe]),
        ]);
    }
    sites
}

pub(crate) fn bind(lib: &Library, model: u32, mesh_id: u32) -> Result<Vec<Anchor>> {
    let actor = lib.models.get(model as usize).context("missing actor")?;
    let cast = lib
        .meta
        .metahuman_actor
        .as_ref()
        .context("missing fitted cast")?;
    let rest = cast.actor_bind(model).context("missing fitted rest pose")?;
    let mesh = lib
        .meshes
        .get(mesh_id as usize)
        .context("missing portrait tier")?;
    ensure!(
        actor.class == CLASS_PERSON
            && actor.joints as usize == LIVE_POSE_JOINTS
            && rest.len() == LIVE_POSE_JOINTS
            && rest.iter().flatten().all(|v| v.is_finite())
            && (mesh_id == actor.meshes[0] || Some(mesh_id) == cast.portrait_mesh_for(model))
            && mesh.pad[..2] == [actor.skeleton, actor.joints]
            && mesh.index_count % 3 == 0,
        "expected fitted live portrait topology"
    );
    let base = usize::try_from(mesh.base_vertex)?;
    let first = mesh.first_index as usize;
    let indices = lib
        .indices
        .get(first..first + mesh.index_count as usize)
        .context("missing opaque portrait triangles")?;
    let count = *indices.iter().max().context("no portrait triangles")? as usize + 1;
    let vertices = lib
        .vertices
        .get(base..base + count)
        .context("missing portrait corners")?;
    let extra = lib
        .hero_extra
        .get(base..base + count)
        .context("missing portrait attributes")?;
    let mut sites = layout(rest);
    for tri in indices.chunks_exact(3) {
        let ids = [tri[0], tri[1], tri[2]];
        let corners = ids.map(|i| &vertices[i as usize]);
        // The first corner controls the draw. Exclude mixed surfaces, hair,
        // eyes, animated face charts and unweighted corners from all sites.
        let role = vertex_role(corners[0].tag);
        if !matches!(role, M_ROLE_CLOTH | M_ROLE_BODY_SKIN)
            || !ids.iter().all(|&id| {
                let i = id as usize;
                let attr = &extra[i];
                let ext_role = u32::from(attr.attrs[3] & 15);
                vertex_role(vertices[i].tag) == role
                    && (ext_role == 0 || ext_role == role)
                    && attr.morph_vertex == u32::MAX
                    && attr.attrs[3] & 0xa0 == 0
            })
        {
            continue;
        }
        let points = corners.map(|v| Vec3::from(v.pos));
        let [a, b, c] = points;
        let radius = a.distance(b).max(a.distance(c));
        for probe in &mut sites {
            // Conservative broad phase covers every corner and offset ray.
            let bound = probe.reach + radius + 0.005;
            if a.distance_squared(probe.centre) <= bound * bound
                && corners.iter().all(|v| probe.accepts(v))
            {
                probe.consider(ids, points);
            }
        }
    }
    let anchors: Vec<_> = sites.into_iter().filter_map(Site::finish).collect();
    ensure!(
        !anchors.is_empty(),
        "no supported external portrait landmarks"
    );
    Ok(anchors)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn probe() -> Site {
        site(
            "test",
            J_L_FARM,
            1.,
            Vec3::X,
            Vec3::Z,
            0.12,
            &[J_L_UARM, J_L_FARM],
        )
    }

    fn plane(z: f32) -> [Vec3; 3] {
        [[0.94, -0.04, z], [1.06, -0.04, z], [1., 0.04, z]].map(Vec3::from)
    }

    #[test]
    fn outer_layer_keeps_local_order_and_barycentrics() {
        let mut p = probe();
        let [a, b, c] = plane(0.09);
        p.consider([54, 12, 8], [c, b, a]);
        p.consider([1, 2, 3], plane(0.06));
        let hit = p.finish().unwrap();
        assert_eq!(hit.indices, [54, 12, 8]);
        assert!(Vec3::from(hit.bary).distance(Vec3::new(0.5, 0.25, 0.25)) < 1e-5);
        assert!(hit.rest.distance(Vec3::new(1., 0., 0.09)) < 1e-6);
    }

    #[test]
    fn rejects_misses_and_degenerate_geometry() {
        let mut p = probe();
        for tri in [
            plane(-0.03),
            plane(0.15),
            [Vec3::X; 3],
            plane(0.05).map(|v| v + Vec3::Y),
        ] {
            p.consider([0, 1, 2], tri);
        }
        assert!(p.finish().is_none());
    }

    #[test]
    fn both_position_and_influences_must_agree_on_side() {
        let p = probe();
        let mut v = AgentVertex {
            pos: [1., 0., 0.],
            joints: [J_L_UARM as u8, J_L_FARM as u8, 0, 0],
            weights: [120, 135, 0, 0],
            ..Default::default()
        };
        assert!(p.accepts(&v));
        v.pos[0] = -1.;
        assert!(!p.accepts(&v));
        v.pos[0] = 1.;
        v.joints[1] = J_R_FARM as u8;
        assert!(!p.accepts(&v));
    }
}
