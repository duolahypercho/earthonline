// SPDX-License-Identifier: Apache-2.0
//! Bake the fitted hand and ear contacts for the standing phone loops.
//! The existing 55 bones and the handset socket are the only runtime data.

use super::{ActorRest, AgentVertex, BipPose, JOINT_PARENT};
use crate::motion::Family;
use crate::pose_pool::{J_LEYE, J_L_HAND, J_REYE, J_R_HAND, solve_two_bone_ik};
use crate::rig::PHONE_M;
use glam::{Mat3, Quat, Vec3};

fn grip(rest: &ActorRest, p: &mut BipPose, right: bool, w: usize) {
    let (_, _, normal) = crate::pose_pool::hand_local_basis(p, right);
    // A flat slab needs a shallow grip. Starting from the measured
    // phalanges avoids adding this bend on top of the source curl.
    for i in w + 1..w + 16 {
        let parent = JOINT_PARENT[i].unwrap();
        p.dq[i] = p.dq[w];
        p.pos[i] = p.pos[parent] + p.dq[parent] * rest.offset[i];
    }
    for finger in 0..5 {
        let base = w + 1 + 3 * finger;
        let bend: [f32; 3] = if finger == 0 { [-25., -20., -10.] } else { [-16., 8., 6.] };
        for (segment, angle) in bend.into_iter().enumerate() {
            let j = base + segment;
            let dir = if segment == 2 { p.pos[j] - p.pos[j - 1] } else { p.pos[j + 1] - p.pos[j] };
            let axis = dir.cross(normal).normalize_or_zero();
            if axis != Vec3::ZERO {
                p.rotate_subtree(j, Quat::from_axis_angle(axis, angle.to_radians()));
            }
        }
    }
}

// Clip a triangle against the back's footprint before measuring depth.
// A protruding vertex beyond a rail cannot support the handset.
fn palm_support(triangle: [Vec3; 3]) -> Option<f32> {
    let mut poly = [Vec3::ZERO; 8];
    poly[..3].copy_from_slice(&triangle);
    let mut count = 3;
    for axis in 0..2 {
        let half = 0.5 * PHONE_M[axis] + 0.001;
        for sign in [-1., 1.] {
            let mut next = [Vec3::ZERO; 8];
            let mut n = 0;
            for i in 0..count {
                let a = poly[i];
                let b = poly[(i + 1) % count];
                let x = sign * a[axis] - half;
                let y = sign * b[axis] - half;
                if x <= 0. {
                    next[n] = a;
                    n += 1;
                }
                if (x <= 0.) != (y <= 0.) {
                    next[n] = a.lerp(b, x / (x - y));
                    n += 1;
                }
            }
            if n == 0 {
                return None;
            }
            count = n;
            poly = next;
        }
    }
    poly[..count].iter().map(|p| p.z).reduce(f32::max)
}

fn palm_depth(rest: &ActorRest, mesh: &[AgentVertex], indices: &[u32], right: bool) -> Option<f32> {
    let mut p = BipPose::bind(&rest.bind);
    let w = if right { J_R_HAND } else { J_L_HAND };
    grip(rest, &mut p, right, w);
    let (f, _, n) = crate::pose_pool::hand_local_basis(&p, right);
    let socket = p.pos[w] + f * 0.076;
    let to_local = Mat3::from_cols(f.cross(n), f, n).transpose();
    let point = rest.skin_points(&p, mesh);
    let hand = |i: u32| {
        let v = &mesh[i as usize];
        crate::vertex_role(v.tag) == crate::M_ROLE_BODY_SKIN &&
            v.joints.iter().zip(v.weights).filter(|(j, _)| (w..w + 16).contains(&usize::from(**j)))
                .map(|(_, weight)| u16::from(weight)).sum::<u16>() > 127
    };
    let depth = indices.chunks_exact(3)
        .filter(|tri| tri.iter().copied().all(hand))
        .filter_map(|t| palm_support([t[0], t[1], t[2]].map(|i| to_local * (point(&i) - socket))))
        .reduce(f32::max)?;
    (depth.is_finite() && depth > 0. && depth < 0.080).then_some(depth + 0.0005)
}

pub(super) struct Contact<'a> {
    mesh: &'a [AgentVertex],
    face: Vec<[u32; 3]>,
    vertices: Vec<u32>,
    posed: Vec<Vec3>,
    projected: Vec<Vec3>,
    ear: [Vec<u32>; 2],
    pub(super) depth: [Option<f32>; 2],
}

impl<'a> Contact<'a> {
    pub(super) fn measure(mesh: &'a [AgentVertex], indices: &[u32], rest: &ActorRest) -> Self {
        let eye = 0.5 * (Vec3::from(rest.bind[J_LEYE]) + Vec3::from(rest.bind[J_REYE]));
        let skin = |i: u32| crate::vertex_role(mesh[i as usize].tag) == crate::M_ROLE_FACE_SKIN;
        // Many triangles share a corner. Gather the indexed skin once and
        // reuse the two compact buffers throughout the standing sequences.
        let mut vertices = Vec::new();
        let mut remap = vec![u32::MAX; mesh.len()];
        let face = indices.chunks_exact(3)
            .filter(|v| v.iter().copied().all(skin))
            .map(|v| [v[0], v[1], v[2]].map(|corner| {
                let slot = &mut remap[corner as usize];
                if *slot == u32::MAX {
                    *slot = vertices.len() as u32;
                    vertices.push(corner);
                }
                *slot
            }))
            .collect();
        let posed = Vec::with_capacity(vertices.len());
        let projected = Vec::with_capacity(vertices.len());
        let mut ear = [Vec::new(), Vec::new()];
        for (i, v) in mesh.iter().enumerate() {
            let p = Vec3::from(v.pos);
            if skin(i as u32) && p.x.abs() > 0.075 && (p.y - eye.y).abs() < 0.055
                && (p.z - eye.z + 0.075).abs() < 0.060
            {
                ear[usize::from(p.x < 0.)].push(i as u32);
            }
        }
        let depth = [false, true].map(|right| palm_depth(rest, mesh, indices, right));
        Self { mesh, face, vertices, posed, projected, ear, depth }
    }

    pub(super) fn place(&mut self, rest: &ActorRest, p: &mut BipPose, family: Family) {
        let right = p.pos[J_L_HAND].y <= p.pos[J_R_HAND].y + 0.10;
        let w = if right { J_R_HAND } else { J_L_HAND };
        let Some(depth) = self.depth[usize::from(right)] else { return };
        grip(rest, p, right, w);
        let ear = &self.ear[usize::from(right)];
        if family != Family::Call || ear.is_empty() {
            return;
        }
        let point = rest.skin_points(p, self.mesh);
        let center = ear.iter().map(&point).sum::<Vec3>() / ear.len() as f32;
        self.posed.clear();
        self.posed.extend(self.vertices.iter().map(&point));
        let shoulder = w - 2;
        let elbow = w - 1;
        let span = rest.offset[elbow].length() + rest.offset[w].length();
        for pass in 0..3 {
            let (f, _, n) = crate::pose_pool::hand_local_basis(p, right);
            let socket = p.pos[w] + f * 0.076 + n * (depth + 0.5 * PHONE_M[2]);
            // The ear sample spans the pinna. Keep the shoulders clear of
            // the bottom edge and the receiver near the upper part of it.
            let aim = center - 0.029 * f - 0.5 * PHONE_M[2] * n;
            let mut target = aim + (socket - aim).clamp_length_max(0.040) * 0.2;
            let local = Mat3::from_cols(f.cross(n), f, n).transpose();
            self.projected.clear();
            self.projected.extend(self.posed.iter().map(|&p| local * (p - target)));
            let mut front = f32::INFINITY;
            for tri in &self.face {
                let [a, b, c] = tri.map(|i| self.projected[i as usize]);
                let lo = a.min(b).min(c);
                let hi = a.max(b).max(c);
                if lo.x <= 0.5 * PHONE_M[0] && hi.x >= -0.5 * PHONE_M[0]
                    && lo.y <= 0.5 * PHONE_M[1] && hi.y >= -0.5 * PHONE_M[1]
                {
                    front = front.min(lo.z);
                }
            }
            // Conservative triangle support covers edges between vertices.
            target += n * (front - 0.005).min(0.);
            let mut wrist = p.pos[w] + target - socket;
            let ray = wrist - p.pos[shoulder];
            let limit = 0.245 * span;
            if ray.length() < limit {
                let plane = ray - n * ray.dot(n);
                wrist = p.pos[shoulder] + plane - n * (limit * limit - plane.length_squared()).max(0.).sqrt();
            }
            let rotation = p.dq[w];
            solve_two_bone_ik(p, shoulder, elbow, w, wrist, -f);
            p.rotate_subtree(w, rotation * p.dq[w].inverse());
            // Keep the original hand orientation except at the limit of
            // wrist extension. Re-seat the surface after turning the hand.
            let forearm = p.pos[w] - p.pos[elbow];
            let excess = f.angle_between(forearm) - 0.93;
            if pass == 2 || excess < 0.01 {
                break;
            }
            let axis = f.cross(forearm).normalize_or_zero();
            if axis == Vec3::ZERO {
                break;
            }
            p.rotate_subtree(w, Quat::from_axis_angle(axis, excess));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn handset_contact_is_bounded_by_the_projected_rails() {
        let x = 0.5 * PHONE_M[0] + 0.001;
        let outside = [
            Vec3::new(x + 0.001, 0., 0.09),
            Vec3::new(x + 0.002, 0.01, 0.06),
            Vec3::new(x + 0.001, -0.01, 0.04),
        ];
        assert_eq!(palm_support(outside), None);

        // All three corners lie outside, but both long edges span the back.
        let crossing = [
            Vec3::new(-2. * x, -0.01, 0.010),
            Vec3::new(-2. * x, 0.01, 0.010),
            Vec3::new(2. * x, 0., 0.050),
        ];
        let depth = palm_support(crossing).unwrap();
        assert!((depth - 0.040).abs() < 1e-6);
    }

    #[test]
    fn calibrated_depth_stays_on_standing_handset_slots() {
        use crate::motion::{LoopMeta, MotionMeta};
        let mut motion = MotionMeta::default();
        let slot = crate::CLIP_PHONE as usize;
        motion.slot_frames[slot] = 30;
        motion.loops[slot] = vec![
            LoopMeta { family: Family::Call, first: 0, frames: 9, ..Default::default() },
            LoopMeta { family: Family::Text, first: 10, frames: 9, ..Default::default() },
            LoopMeta { family: Family::SitBenchPhone, first: 20, frames: 9, ..Default::default() },
        ];
        let mut person = crate::GpuAgent { clip: crate::CLIP_PHONE, scale: 1., ..Default::default() };
        for (frame, valid) in [(0, true), (9, true), (10, true), (19, true), (20, false), (29, false)] {
            person.clip_phase = (frame as f32 + 0.1) / 30.;
            assert_eq!(crate::rig::standing_handset(&motion, &person), valid);
        }
        person.clip_phase = 0.;
        person.speed = 1.;
        assert!(!crate::rig::standing_handset(&motion, &person));
        person.speed = 0.;
        person.clip = crate::CLIP_WALK;
        assert!(!crate::rig::standing_handset(&motion, &person));
    }
}
