// SPDX-License-Identifier: Apache-2.0
//! Planted and rolling contact for the single measured walker. The toe has
//! its own skin rows, so ankle height alone does not locate the tread.

use super::{ActorRest, AgentVertex, BipPose, M_ROLE_CLOTH};
use crate::pose_pool::{J_L_FOOT, J_R_FOOT};
use anyhow::{Result, ensure};
use glam::{Quat, Vec3};

impl Shoe {
    // Both imported and generated shoes retain stable heel and toe vertices.
    fn marks(&self) -> Option<SoleMarks> {
        *self.marks.get_or_init(|| {
            let floor = self.points.iter().fold(f32::INFINITY, |low, (p, _)| low.min(p.y));
            let tread = self.points.iter().copied().filter(|(p, _)| p.y <= floor + 0.012);
            let heel = tread.clone().min_by(|a, b| a.0.z.total_cmp(&b.0.z))?;
            let toe = tread.max_by(|a, b| a.0.z.total_cmp(&b.0.z))?;
            (toe.0.z - heel.0.z > 0.025).then_some([heel, toe])
        })
    }
}

pub(in crate::pose_pool) type SoleMarks = [(Vec3, f32); 2];

/// Follow the same material points through the ankle/toe palette. Merely
/// tracking the lowest point would jump to another vertex during toe-off.
pub(in crate::pose_pool) fn skin_marks(
    pose: &BipPose, bind: &[[f32; 3]], foot: usize, marks: SoleMarks,
) -> [Vec3; 2] {
    marks.map(|(p, toe_weight)| {
        let skin = |joint: usize| {
            pose.pos[joint] + pose.dq[joint] * (p - Vec3::from(bind[joint]))
        };
        skin(foot).lerp(skin(foot + 1), toe_weight)
    })
}

impl ActorRest {
    pub(in crate::pose_pool) fn sole_marks(&self, foot: usize) -> Option<SoleMarks> {
        self.shoes[usize::from(foot == J_R_FOOT)].marks()
    }

    /// Project the final skinned sole into world up after contact IK.
    /// A seated foot may be on a rung, independent of the walking plane.
    pub(in crate::pose_pool) fn sole_height(
        &self, pose: &BipPose, foot: usize, vertical: Vec3,
    ) -> Option<f32> {
        let shoe = &self.shoes[usize::from(foot == J_R_FOOT)];
        let [ankle, toe] = [foot, foot + 1].map(|joint| {
            let normal = pose.dq[joint].inverse() * vertical;
            let height = pose.pos[joint].dot(vertical);
            let origin = Vec3::from(self.bind[joint]);
            move |p: Vec3| height + normal.dot(p - origin)
        });
        let low = shoe.points.iter().fold(f32::INFINITY, |low, &(p, weight)| {
            low.min((1. - weight) * ankle(p) + weight * toe(p))
        });
        low.is_finite().then_some(low)
    }
}

#[cfg(test)]
impl ActorRest {
    pub(in crate::pose_pool) fn with_test_shoes(sole_y: f32) -> Self {
        let mut library = crate::library::Library::default();
        crate::humans::bake(&mut library, false, true);
        let bind: [[f32; 3]; 55] = library.meta.motion.group_bind[0].as_slice().try_into().unwrap();
        let mut rest = ActorRest::from_metres(bind, bind).unwrap();
        let pose = BipPose::bind(&bind);
        let mut mesh = Vec::new();
        for (i, foot) in ANKLES.into_iter().enumerate() {
            for x in [-0.05, 0.05] {
                for (z, w) in [(-0.07, 0), (0.13, 128), (0.23, 255)] {
                    mesh.push(AgentVertex {
                        pos: [bind[foot][0] + x, sole_y, z],
                        joints: [foot as u8, foot as u8 + 1, 0, 0],
                        weights: [255 - w, w, 0, 0],
                        tag: crate::tag_with_role(0, 0, M_ROLE_CLOTH),
                        ..Default::default()
                    });
                }
            }
            rest.shoes[i] = Shoe::measured(&mesh, foot, pose.pos[foot]).unwrap();
        }
        rest
    }
}

const ANKLES: [usize; 2] = [J_L_FOOT, J_R_FOOT];

/// Measure the actual source mesh, not the following model in the shared
/// vertex buffer. Cache only the four selected points for ordinary walkers.
pub(in crate::pose_pool) fn model_marks(
    lib: &crate::library::Library, mesh: &crate::GpuMesh, bind: &[[f32; 3]],
) -> Option<[SoleMarks; 2]> {
    let first = mesh.first_index as usize;
    let last = first.checked_add(mesh.index_count as usize)?;
    let count = (*lib.indices.get(first..last)?.iter().max()? as usize).checked_add(1)?;
    let base = usize::try_from(mesh.base_vertex).ok()?;
    let vertices = lib.vertices.get(base..base.checked_add(count)?)?;
    let shoe = |foot| Shoe::measured(vertices, foot, Vec3::from(bind[foot])).ok()?.marks();
    Some([shoe(J_L_FOOT)?, shoe(J_R_FOOT)?])
}

#[derive(Clone, Debug, Default)]
pub(super) struct Shoe {
    // Rest point and toe weight. The remainder belongs to the ankle.
    points: Vec<(Vec3, f32)>,
    // Fixed heel and forefoot vertices, chosen once at rig registration.
    marks: std::sync::OnceLock<Option<SoleMarks>>,
    min: Vec3,
    max: Vec3,
}

impl Shoe {
    pub(super) fn measured(mesh: &[AgentVertex], ankle: usize, bind: Vec3) -> Result<Self> {
        let mut shoe = Self {
            min: Vec3::splat(f32::INFINITY),
            max: Vec3::splat(f32::NEG_INFINITY),
            ..Default::default()
        };
        for v in mesh {
            if crate::vertex_role(v.tag) != M_ROLE_CLOTH {
                continue;
            }
            let mut weights = [0u16; 2];
            for (joint, weight) in v.joints.into_iter().zip(v.weights) {
                if usize::from(joint) == ankle {
                    weights[0] += u16::from(weight);
                } else if usize::from(joint) == ankle + 1 {
                    weights[1] += u16::from(weight);
                }
            }
            if weights[0] + weights[1] == 255 {
                let p = Vec3::from(v.pos);
                shoe.points.push((p, f32::from(weights[1]) / 255.));
                shoe.min = shoe.min.min(p - bind);
                shoe.max = shoe.max.max(p - bind);
            }
        }
        let size = shoe.max - shoe.min;
        ensure!(size.x > 0. && size.z > 0., "missing shoe at joint {ankle}");
        Ok(shoe)
    }

    // Project the actual skin onto local up. A toe flexes around the ball,
    // and a blend can lower the sole below either of its bracketing frames.
    fn lowest(&self, pose: &BipPose, bind: &[[f32; 3]], ankle: usize) -> f32 {
        let [foot, toe] = [ankle, ankle + 1].map(|j| {
            let up = pose.dq[j].inverse() * Vec3::Y;
            let offset = pose.pos[j].y - up.dot(Vec3::from(bind[j]));
            move |p| up.dot(p) + offset
        });
        self.points.iter().fold(f32::INFINITY, |low, &(p, w)| {
            low.min(foot(p) * (1. - w) + toe(p) * w)
        })
    }

    /// Height at the ankle in actor units relative to the walker's floor,
    /// and world-space normal. Four samples share the walker's support query.
    fn surface(
        &self,
        origin: Vec3,
        ankle: Vec3,
        rotation: Quat,
        scale: f32,
        ground: &impl Fn(f64, f64) -> f64,
    ) -> (f32, Vec3) {
        let x = rotation * Vec3::X;
        let right = Vec3::new(x.x, 0., x.z).normalize_or(Vec3::X);
        let forward = right.cross(Vec3::Y);
        let height = |x: f32, z: f32| {
            let offset = (ankle + right * x + forward * z) * scale;
            let y = ground(
                f64::from(origin.x) + f64::from(offset.x),
                f64::from(origin.z) + f64::from(offset.z),
            );
            ((y - f64::from(origin.y)) / f64::from(scale)) as f32
        };
        let a = height(self.min.x, self.min.z);
        let b = height(self.max.x, self.min.z);
        let c = height(self.min.x, self.max.z);
        let d = height(self.max.x, self.max.z);
        // A surface farther away than the ordinary live leg can reach may
        // be on a different storey. Keep the floor supplied by the feeder.
        if [a, b, c, d].iter().any(|h| !h.is_finite() || h.abs() > 0.42) {
            return (0., Vec3::Y);
        }
        let size = self.max - self.min;
        let dx = (b + d - a - c) / (2. * size.x);
        let dz = (c + d - a - b) / (2. * size.z);
        // If the corners disagree on a plane by over a centimetre or
        // demand over 27 degrees of ankle bend, stand on the higher tread.
        if (a + d - b - c).abs() > 0.04 || dx * dx + dz * dz > 0.25 {
            return (a.max(b).max(c).max(d), Vec3::Y);
        }
        let center = (self.min + self.max) * 0.5;
        let y = (a + b + c + d) * 0.25 - dx * center.x - dz * center.z;
        (y, (Vec3::Y - dx * right - dz * forward).normalize())
    }
}

impl ActorRest {
    /// Solve once after pose interpolation. Keep the two source rotations
    /// relative to each other, including push-off, while tilting the shoe
    /// onto its support. Never write terrain correction into blend history.
    pub(in crate::pose_pool) fn grounded(
        &self,
        pose: &BipPose,
        origin: Vec3,
        rotation: Quat,
        scale: f32,
        ground: impl Fn(f64, f64) -> f64,
    ) -> Result<BipPose> {
        let low: [f32; 2] = std::array::from_fn(|i| {
            self.shoes[i].lowest(pose, &self.bind, ANKLES[i])
        });
        // These are walking and standing clips. Keep the swing lift and
        // remove only the penetration or common gap introduced by blending.
        let gap = low[0].min(low[1]).max(0.);
        let inv = rotation.inverse();
        let mut targets = [Vec3::ZERO; 2];
        let mut tilt = [Quat::IDENTITY; 2];
        let mut drop = 0.0f32;
        for (i, foot) in ANKLES.into_iter().enumerate() {
            let ankle = pose.pos[foot];
            let world = rotation * ankle;
            let (floor, normal) = self.shoes[i].surface(
                origin, world, rotation * pose.dq[foot], scale, &ground,
            );
            tilt[i] = Quat::from_rotation_arc(Vec3::Y, inv * normal);
            // After the tilt, the old vertical distances are distances
            // along the surface normal. Move vertically to avoid skating.
            let height = ankle.y - low[i].min(gap);
            let shift = floor + height / normal.y - world.y;
            targets[i] = ankle + (inv * Vec3::Y) * shift;
            let hip = foot - 2;
            drop = drop.min(self.vertical_limit(hip, pose.pos[hip] - targets[i])?);
        }
        let mut result = pose.clone();
        for p in &mut result.pos {
            p.y += drop;
        }
        for (i, foot) in ANKLES.into_iter().enumerate() {
            let hip = foot - 2;
            let pole = Self::knee_pole(pose, hip)?;
            self.solve(&mut result, hip, targets[i], pole)?;
            let toe = foot + 1;
            result.pos[toe] = targets[i] + tilt[i] * (pose.pos[toe] - pose.pos[foot]);
            for joint in [foot, toe] {
                result.dq[joint] = (tilt[i] * pose.dq[joint]).normalize();
            }
        }
        Ok(result)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn metahuman_fit_keeps_both_soles_on_a_bank_without_moving_the_swing_foot_sideways() {
        let mut library = crate::library::Library::default();
        crate::humans::bake(&mut library, false, true);
        let bind: [[f32; 3]; 55] = library.meta.motion.group_bind[0].as_slice().try_into().unwrap();
        let mut rest = ActorRest::from_metres(bind, bind).unwrap();
        let mut pose = BipPose::bind(&bind);
        let mut mesh = Vec::new();
        for (i, foot) in ANKLES.into_iter().enumerate() {
            for x in [-0.05, 0.05] {
                for (z, w) in [(-0.07, 0), (0.13, 128), (0.23, 255)] {
                    mesh.push(AgentVertex {
                        pos: [bind[foot][0] + x, 0., z],
                        joints: [foot as u8, foot as u8 + 1, 0, 0],
                        weights: [255 - w, w, 0, 0],
                        tag: crate::tag_with_role(0, 0, M_ROLE_CLOTH),
                        ..Default::default()
                    });
                }
            }
            rest.shoes[i] = Shoe::measured(&mesh, foot, pose.pos[foot]).unwrap();
        }
        let rot = Quat::from_rotation_y(0.8) * Quat::from_rotation_z(0.04);
        let origin = Vec3::new(-2300., 5., 3400.);
        let scale = 1.12;
        let surface = |x, z| 5. + 0.17 * (x + 2300.) - 0.09 * (z - 3400.);
        for swing in [0., 0.04] {
            for joint in [J_R_FOOT, J_R_FOOT + 1] {
                pose.pos[joint].y = bind[joint][1] + swing;
            }
            let result = rest.grounded(&pose, origin, rot, scale, surface).unwrap();
            let up = Vec3::new(-0.17, 1., 0.09).normalize();
            for foot in ANKLES {
                let shift = rot * (result.pos[foot] - pose.pos[foot]);
                assert!(shift.x.hypot(shift.z) < 1.0e-5);
                let expected = if foot == J_R_FOOT { swing } else { 0. };
                for joint in [foot, foot + 1] {
                    let ground = result.pos[joint] - result.dq[joint] * Vec3::Y * bind[joint][1];
                    assert!(((rot * ground).dot(up) - expected).abs() < 1.0e-5);
                }
            }
        }
        let stepped = rest.grounded(&pose, Vec3::ZERO, Quat::IDENTITY, 1., |_, z| {
            if z > 0.1 { 0.16 } else { 0. }
        }).unwrap();
        let left = J_L_FOOT;
        assert!((stepped.pos[left].y - bind[left][1] - 0.16).abs() < 1.0e-5);
        assert!((stepped.dq[left] * Vec3::Y).distance(Vec3::Y) < 1.0e-5);
    }
}
