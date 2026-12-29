//! Seated rider contact pass. The rigid commuter is in metres. The baked
//! avatar palette is in unscaled body space, so scaling a rider also scales
//! the reach to the pedals and grips. Keep the source rows intact and solve
//! the final joint transforms against the actual unscaled hardware.
use super::{Model, RIDING_CLIP, VEHICLE_CLIP};
use crate::{
    GpuAgent, library::Library,
    pose_pool::{BipPose, J_L_FINGER2, J_L_FOOT, J_L_HAND, J_L_TOE, J_R_FINGER2, J_R_FOOT,
        J_R_HAND, J_R_TOE, LIVE_POSE_JOINTS, live_bind, solve_two_bone_ik},
};
use anyhow::{Context, Result, ensure};
use glam::{Mat4, Quat, Vec3, Vec4};
#[path = "transfer.rs"]
mod transfer;

/// A compact outline of the underside of each shoe, relative to the ankle.
/// Keep the measured material points so short legs can lower the toe without
/// the sole passing through the front of the pedal.
pub struct RiderFit<'a> {
    model: u32,
    bind: &'a [[f32; 3]],
    bike: &'a Model,
    soles: [Vec<Vec3>; 2],
}

impl<'a> RiderFit<'a> {
    pub fn new(lib: &'a Library, model: u32) -> Result<Self> {
        let bike = lib.meta.bicycle.as_ref().context("missing commuter")?;
        let bind = live_bind(lib, model).context("missing rider bind")?;
        let body = lib.models.get(model as usize).context("missing rider")?;
        ensure!(body.joints as usize == LIVE_POSE_JOINTS && bind.len() == LIVE_POSE_JOINTS,
            "rider needs 55 bind joints");
        let mesh = lib.meshes.get(body.meshes[0] as usize).context("missing rider mesh")?;
        let start = usize::try_from(mesh.base_vertex)?;
        let first = mesh.first_index as usize;
        let indices = lib.indices.get(first..first + mesh.index_count as usize).context("missing rider indices")?;
        let count = *indices.iter().max().context("empty rider mesh")? as usize + 1;
        let vertices = lib.vertices.get(start..start + count).context("short rider mesh")?;
        let mut soles = [Vec::new(), Vec::new()];
        for (i, foot) in [J_L_FOOT, J_R_FOOT].into_iter().enumerate() {
            let ankle = Vec3::from(bind[foot]);
            for v in vertices {
                let p = Vec3::from(v.pos);
                if p.y > 0.026 || p.z < 0.08 { continue; }
                if v.joints.iter().zip(v.weights).any(|(&j, w)| {
                    w > 0 && (usize::from(j) == foot || usize::from(j) == foot + 1)
                }) {
                    soles[i].push(p - ankle);
                }
            }
            ensure!(!soles[i].is_empty(), "missing shoe tread");
        }
        Ok(Self { model, bind, bike, soles })
    }

    /// Adjust only the arm and leg chains. No root, scale, model, stride,
    /// saddle or source clip changes. Return the two ankle pitches in radians.
    pub fn apply(&self, rider: &GpuAgent, body: &GpuAgent, rows: &mut [[f32; 4]]) -> Result<[f32; 2]> {
        ensure!(rider.model == self.model && rider.clip == RIDING_CLIP
            && body.model == self.bike.index && body.clip == VEHICLE_CLIP
            && rider.scale.is_finite() && rider.scale > 0. && body.clip_phase.is_finite(),
            "invalid seated rider");
        let mut pose = BipPose::default();
        let rows = rows.get_mut(..LIVE_POSE_JOINTS * 3).context("missing rider rows")?;
        for (k, m) in rows.chunks_exact(3).enumerate() {
            let matrix = Mat4::from_cols(Vec4::from(m[0]), Vec4::from(m[1]), Vec4::from(m[2]), Vec4::W).transpose();
            let point = matrix.transform_point3(self.bind[k].into());
            let rotation = Quat::from_mat4(&matrix).normalize();
            ensure!(point.is_finite() && rotation.is_finite(), "bad rider joint {k}");
            pose.pos[k] = point;
            pose.dq[k] = rotation;
        }
        // Matrix interpolation slightly shortens a bent chain. Rebuild only
        // its children using the actual bind lengths before solving contacts.
        for k in 9..LIVE_POSE_JOINTS {
            let parent = crate::pose_pool::JOINT_PARENT[k].context("missing limb parent")?;
            let local = Vec3::from(self.bind[k]) - Vec3::from(self.bind[parent]);
            pose.pos[k] = pose.pos[parent] + pose.dq[parent] * local;
        }
        let rig = &self.bike.anchors;
        let saddle = Vec3::from(rig.saddle);
        let crank = Vec3::from(rig.crank);
        let turn = Quat::from_rotation_x(body.clip_phase);
        let mut pitches = [0.; 2];
        for (i, (foot, toe, hand, finger, pedal, grip)) in [
            (J_L_FOOT, J_L_TOE, J_L_HAND, J_L_FINGER2, rig.pedal_left, rig.grip_left),
            (J_R_FOOT, J_R_TOE, J_R_HAND, J_R_FINGER2, rig.pedal_right, rig.grip_right),
        ].into_iter().enumerate() {
            let side = if i == 0 { 1. } else { -1. };
            let platform = crank + turn * (Vec3::from(pedal) - crank) + Vec3::Y * 0.012;
            let target = (platform - saddle) / rider.scale;
            let hip = foot - 2;
            let knee = foot - 1;
            let reach = (pose.pos[hip].distance(pose.pos[knee]) + pose.pos[knee].distance(pose.pos[foot])) * 0.995;
            // Project the ball of the shoe, not the joint floating above
            // it. A pitched toe joint alone can move outside the pedal.
            let toe = Vec3::from(self.bind[toe]);
            let toe_offset = toe.with_y(0.) - Vec3::from(self.bind[foot]);
            let ankle = |pitch: f32| {
                let tilt = Quat::from_rotation_x(pitch);
                let mut offset = tilt * toe_offset;
                // The platform stays level. Find the lowest projected sole
                // sample above its perimeter and two transverse bridges.
                let lower = self.soles[i].iter().filter_map(|&v| {
                    let p = tilt * v;
                    let dz = (p.z - offset.z) * rider.scale;
                    (dz.abs() <= 0.044 && p.x.abs() * rider.scale <= 0.048).then_some(p.y)
                }).fold(f32::INFINITY, f32::min);
                offset.y = lower;
                target - offset
            };
            let mut lo = 0.;
            let mut hi = 0.74;
            if ankle(lo).distance(pose.pos[hip]) > reach {
                for _ in 0..12 {
                    let mid = (lo + hi) * 0.5;
                    if ankle(mid).distance(pose.pos[hip]) > reach { lo = mid; } else { hi = mid; }
                }
                pitches[i] = hi;
            }
            let goal = ankle(pitches[i]);
            ensure!(goal.is_finite() && goal.distance(pose.pos[hip]) <= reach + 0.001,
                "pedal outside anatomical reach");
            solve_two_bone_ik(&mut pose, hip, knee, foot, goal, Vec3::new(side * 0.14, 0., 1.));
            let tilt = Quat::from_rotation_x(pitches[i]);
            pose.rotate_subtree(foot, tilt * pose.dq[foot].inverse());
            // Preserve the authored finger curl and wrist orientation. Aim
            // the palm above the rubber, allowing the fingers to close around
            // the bar. Steering is applied downstream, as in agents_common.
            let hand_turn = pose.dq[hand];
            let palm = pose.pos[hand].lerp(pose.pos[finger], 0.65);
            let wrist_target = (Vec3::from(grip) - saddle + Vec3::Y * 0.016) / rider.scale
                - (palm - pose.pos[hand]);
            solve_two_bone_ik(&mut pose, hand - 2, hand - 1, hand, wrist_target,
                Vec3::new(side * 0.6, -0.8, 0.));
            ensure!(pose.pos[hand].distance(wrist_target) * rider.scale < 0.006,
                "grip outside anatomical reach");
            pose.rotate_subtree(hand, hand_turn * pose.dq[hand].inverse());
        }
        for k in 9..LIVE_POSE_JOINTS {
            let rotation = pose.dq[k];
            let matrix = Mat4::from_rotation_translation(rotation, pose.pos[k] - rotation * Vec3::from(self.bind[k]));
            rows[k * 3..k * 3 + 3].copy_from_slice(&matrix.transpose().to_cols_array_2d()[..3]);
        }
        Ok(pitches)
    }
}
