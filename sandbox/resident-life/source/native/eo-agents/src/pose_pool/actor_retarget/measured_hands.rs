// SPDX-License-Identifier: Apache-2.0
//! Free-swing packed clips only. The live pose uses the same palm
//! supports after breathing and other upper-body layers have run.

use super::{ActorRest, AgentVertex, BipPose, J_L_HAND, J_R_HAND, Quat, WRISTS, swing_clear};

impl ActorRest {
    pub(in crate::pose_pool) fn measured_walk_cycle(&self, frames: &mut [BipPose], mesh: &[AgentVertex], stride: f32) {
        let n = frames.len() - 1;
        // Stride fitting extends the legs in the travel direction. Carry
        // part of that change through the free shoulders around the centre
        // of the captured swing, preserving the elbow and finger rotations.
        let gain = stride.clamp(1., 1.3).sqrt() - 1.;
        if gain > 0. {
            for wrist in WRISTS {
                let ray = |p: &BipPose| p.pos[wrist] - p.pos[wrist - 2];
                let mean = frames[..n].iter().map(|p| ray(p).z).sum::<f32>() / n as f32;
                for pose in &mut frames[..n] {
                    let d = ray(pose);
                    let free = crate::pose_pool::smoothstep(0.1, 0.3, -d.y);
                    let angle = free * gain * (d.z - mean) / d.y.min(-0.1);
                    pose.rotate_subtree(wrist - 2, Quat::from_rotation_x(angle.clamp(-0.08, 0.08)));
                }
            }
        }
        let needed: Vec<_> = frames[..n].iter()
            .map(|pose| self.palm_clearance(pose, mesh, [true; 2]))
            .collect();
        for (pose, [left, right]) in frames[..n].iter_mut().zip(super::super::loop_clearance(&needed)) {
            swing_clear(pose, J_L_HAND, left);
            swing_clear(pose, J_R_HAND, -right);
        }
        frames[n] = frames[0].clone();
    }
}
