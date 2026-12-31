// SPDX-License-Identifier: Apache-2.0
//! Support against the level blanket in the fitted lounge loops.
use super::{ActorRest, AgentVertex, BipPose, JOINT_PARENT};
use crate::motion::{Family, LoopMeta};
use anyhow::Result;
use glam::Vec3;

pub(super) fn active(role: &LoopMeta) -> bool {
    matches!(
        role.family,
        Family::LieBack | Family::LieSide | Family::LieStomach | Family::SitLounge
    )
}

// The dominant joint selects the support region. All four weights still
// contribute to its surface height, including seams across the hips.
struct Point {
    area: usize,
    skin: [(usize, Vec3, f32); 4],
}

pub(super) struct Support(Vec<Point>);

impl Support {
    pub(super) fn measure(mesh: &[AgentVertex], bind: &[[f32; 3]]) -> Self {
        Self(
            mesh.iter()
                .filter_map(|v| {
                    // Fitted vertices normally lead with their strongest weight.
                    // A tie stays on the first influence.
                    let mut joint = 0;
                    for i in 1..4 {
                        if v.weights[i] > v.weights[joint] {
                            joint = i;
                        }
                    }
                    let area = match v.joints[joint] {
                        0..=4 => 0,
                        9..=27 => 1,
                        28..=46 => 2,
                        47 | 48 => 3,
                        51 | 52 => 4,
                        49 | 50 => 5,
                        53 | 54 => 6,
                        _ => return None,
                    };
                    let skin = std::array::from_fn(|i| {
                        let j = v.joints[i] as usize;
                        (
                            j,
                            Vec3::from(v.pos) - Vec3::from(bind[j]),
                            v.weights[i] as f32 / 255.,
                        )
                    });
                    Some(Point { area, skin })
                })
                .collect(),
        )
    }

    pub(super) fn heights(&self, p: &BipPose) -> [f32; 7] {
        let mut height = [f32::INFINITY; 7];
        for point in &self.0 {
            let mut y = 0.;
            for (j, offset, weight) in point.skin {
                if weight > 0. {
                    y += (p.pos[j] + p.dq[j] * offset).y * weight;
                }
            }
            height[point.area] = height[point.area].min(y);
        }
        height
    }

    pub(super) fn settle(&self, fit: &ActorRest, p: &mut BipPose, role: Family) -> Result<()> {
        // Keep the raised calves in the prone loop. The upper arm in a
        // side recline follows the waist, and both hands cradle the head
        // when supine. Only the planted palms have independent targets.
        let free = role == Family::LieStomach;
        let arms = [
            matches!(role, Family::LieStomach | Family::SitLounge),
            role != Family::LieBack,
        ];
        // A change to the hip or elbow can move another weighted point
        // through the floor. Recheck the surface after each IK pass.
        for _ in 0..4 {
            let h = self.heights(p);
            // A partial surface cannot establish a contact for each limb.
            if h.iter().any(|y| !y.is_finite()) {
                return Ok(());
            }
            let mut lift = -h[0].min(h[3]).min(h[4]);
            if role == Family::LieBack {
                lift = lift.max(-h[1]).max(-h[2]);
            }
            let mut dy = [lift; 4];
            for side in 0..2 {
                if arms[side] {
                    // Prone wrists may already be high because the initial
                    // retarget clipped the reach. Seat the measured hand
                    // surface and allow the elbow to bend as the wrist moves.
                    dy[side] = if role == Family::LieStomach {
                        -h[side + 1]
                    } else {
                        -h[side + 1].min(0.)
                    };
                }
                if !free {
                    dy[side + 2] = -h[side + 5];
                }
            }
            if lift.abs() < 0.0001 && dy.iter().all(|d| d.abs() < 0.0001) {
                break;
            }
            let before = p.clone();
            for pos in &mut p.pos {
                pos.y += lift;
            }
            for (i, a) in [10, 29, 47, 51].into_iter().enumerate() {
                if (dy[i] - lift).abs() < 0.0001 {
                    continue;
                }
                let mut target = before.pos[a + 2] + Vec3::Y * dy[i];
                let from = p.pos[a];
                // Reserve a small bend and shorten horizontal travel first
                // if the target lies outside the measured reach sphere.
                let upper = fit.offset[a + 1].length();
                let lower = fit.offset[a + 2].length();
                let mut reach = upper + lower - 0.0005;
                if role == Family::LieStomach && i < 2 {
                    // Keep a soft bend while the wrist takes up the remaining reach.
                    reach = (upper * upper
                        + lower * lower
                        + 2. * upper * lower * 18.0_f32.to_radians().cos())
                    .sqrt();
                }
                // Never straighten the supporting elbow to reach the floor.
                if role == Family::LieSide && i == 1 {
                    reach = reach.min(before.pos[a].distance(before.pos[a + 2]));
                }
                let delta = target - from;
                let max = (reach * reach - delta.y * delta.y).max(0.).sqrt();
                let horizontal = Vec3::new(delta.x, 0., delta.z).clamp_length_max(max);
                target = from + horizontal + Vec3::Y * delta.y.clamp(-reach, reach);
                if target.distance(from) <= (upper - lower).abs() + 0.0005 {
                    continue;
                }
                let pole = ActorRest::knee_pole(&before, a)?;
                fit.solve(p, a, target, pole)?;
                if i < 2 {
                    let wrist = p.dq[a + 2];
                    let forearm = p.dq[a + 1];
                    let angle = wrist.angle_between(forearm);
                    // Leave room for interpolation between successive keys.
                    let limit = 103.0_f32.to_radians();
                    if angle > limit {
                        let corrected = forearm.slerp(wrist, limit / angle).normalize();
                        let turn = corrected * wrist.inverse();
                        for q in &mut p.dq[a + 2..a + 18] {
                            *q = (turn * *q).normalize();
                        }
                    }
                }
                let end = if i < 2 { a + 18 } else { a + 4 };
                for j in a + 3..end {
                    let parent = JOINT_PARENT[j].unwrap();
                    p.pos[j] = p.pos[parent] + p.dq[parent] * fit.offset[j];
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{humans, pose_edit};

    #[test]
    fn side_support_uses_the_weighted_surface_and_keeps_bone_lengths() {
        let sk = humans::bind();
        let bind = std::array::from_fn(|i| sk.pos[i].to_array());
        let fit = ActorRest::from_authored_metres(bind, bind).unwrap();
        let (mut pos, mut rot) = (sk.pos.clone(), sk.rot.clone());
        pose_edit::apply(
            &sk,
            &crate::motion::Edit::LieSide,
            &mut pos,
            &mut rot,
            20,
            79,
            None,
        );
        let mut pose = BipPose {
            pos: std::array::from_fn(|i| pos[i]),
            dq: std::array::from_fn(|i| rot[i]),
        };
        let before = pose.clone();
        let point = |joint: usize, y: f32| {
            let pos = pose.pos[joint].with_y(y);
            let rest = Vec3::from(bind[joint]) + pose.dq[joint].inverse() * (pos - pose.pos[joint]);
            AgentVertex {
                pos: rest.to_array(),
                joints: [joint as u8, 0, 0, 0],
                weights: [255, 0, 0, 0],
                ..Default::default()
            }
        };
        let mut thigh = point(51, -0.03);
        thigh.joints = [51, 0, 1, 0];
        thigh.weights = [160, 80, 15, 0];
        let support = Support::measure(
            &[
                point(0, 0.015),
                point(10, 0.1),
                point(31, -0.007),
                point(47, 0.07),
                thigh,
                point(49, -0.004),
                point(53, 0.01),
            ],
            &bind,
        );
        assert!(support.heights(&pose)[4] < -0.02);
        support.settle(&fit, &mut pose, Family::LieSide).unwrap();
        let h = support.heights(&pose);
        assert!(h.into_iter().all(|y| y >= -0.0005));
        for i in [2, 4, 5, 6] {
            assert!(h[i].abs() < 0.0005);
        }
        for (i, parent) in JOINT_PARENT.iter().enumerate() {
            if let Some(parent) = *parent {
                let before = before.pos[i].distance(before.pos[parent]);
                let after = pose.pos[i].distance(pose.pos[parent]);
                assert!((before - after).abs() < 0.00001);
            }
        }
        for foot in [49, 53] {
            assert!(pose.dq[foot].angle_between(before.dq[foot]) < 0.001);
        }
        assert_eq!(pose.dq[12], before.dq[12]);
        assert!(pose.pos[0].y > before.pos[0].y);
    }

    #[test]
    fn prone_contact_lowers_hovering_hands_without_moving_the_raised_feet() {
        let sk = humans::bind();
        let bind = std::array::from_fn(|i| sk.pos[i].to_array());
        let fit = ActorRest::from_authored_metres(bind, bind).unwrap();
        let (mut pos, mut rot) = (sk.pos.clone(), sk.rot.clone());
        pose_edit::apply(
            &sk,
            &crate::motion::Edit::LieStomach,
            &mut pos,
            &mut rot,
            18,
            73,
            None,
        );
        let mut pose = BipPose {
            pos: std::array::from_fn(|i| pos[i]),
            dq: std::array::from_fn(|i| rot[i]),
        };
        let before = pose.clone();
        let point = |joint: usize, y: f32| {
            let offset = pose.dq[joint].inverse() * Vec3::Y * (y - pose.pos[joint].y);
            AgentVertex {
                pos: (Vec3::from(bind[joint]) + offset).to_array(),
                joints: [joint as u8, 0, 0, 0],
                weights: [255, 0, 0, 0],
                ..Default::default()
            }
        };
        let support = Support::measure(
            &[
                point(0, 0.0),
                point(12, 0.035),
                point(31, 0.049),
                point(47, 0.02),
                point(51, 0.02),
                point(49, 0.3),
                point(53, 0.3),
            ],
            &bind,
        );
        support.settle(&fit, &mut pose, Family::LieStomach).unwrap();
        let h = support.heights(&pose);
        assert!(h[1].abs() < 0.0005 && h[2].abs() < 0.0005);
        for joint in [0, 10, 29, 49, 50, 53, 54] {
            assert_eq!(before.pos[joint], pose.pos[joint]);
        }
        for arm in [10, 29] {
            let upper = pose.pos[arm + 1] - pose.pos[arm];
            let lower = pose.pos[arm + 2] - pose.pos[arm + 1];
            assert!(upper.angle_between(lower).to_degrees() > 17.);
            assert!((upper.length() - fit.offset[arm + 1].length()).abs() < 0.00001);
            assert!((lower.length() - fit.offset[arm + 2].length()).abs() < 0.00001);
        }
    }

    #[test]
    fn partial_mesh_falls_back_to_the_unmodified_pose() {
        let sk = humans::bind();
        let bind = std::array::from_fn(|i| sk.pos[i].to_array());
        let fit = ActorRest::from_authored_metres(bind, bind).unwrap();
        let mut pose = BipPose::bind(&bind);
        let before = pose.clone();
        let support = Support::measure(&[], &bind);
        support.settle(&fit, &mut pose, Family::LieBack).unwrap();
        assert_eq!(before.pos, pose.pos);
        assert_eq!(before.dq, pose.dq);
    }

    #[test]
    fn only_lounge_roles_use_blanket_contact() {
        for family in [
            Family::LieSide,
            Family::LieStomach,
            Family::LieBack,
            Family::SitLounge,
        ] {
            assert!(active(&LoopMeta {
                family,
                ..Default::default()
            }));
        }
        for family in [
            Family::Sit,
            Family::SitDown,
            Family::StandUp,
            Family::PhoneBrowse,
        ] {
            assert!(!active(&LoopMeta {
                family,
                ..Default::default()
            }));
        }
    }
}
