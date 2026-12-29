//! Reversible foot-of-bed transfer. The simulation owns the slot and clock.
//! All support targets here are metres in the mattress frame: +Z towards
//! the feet, +Y up, and the origin on the top surface at the foot edge.
use super::{
    orient_hand_frame, solve_two_bone_ik, BipPose, J_HEAD, J_L_CALF, J_L_FARM, J_L_FOOT, J_L_HAND,
    J_L_THIGH, J_L_UARM, J_NECK, J_PELVIS, J_R_CALF, J_R_FARM, J_R_FOOT, J_R_HAND, J_R_THIGH,
    J_R_UARM, J_SPINE, J_SPINE1, J_SPINE2, LIVE_POSE_JOINTS,
};
use crate::GpuAgent;
use eo_sim::interaction::BedTarget;
use glam::{Quat, Vec3};

fn ramp(t: f32, start: f32, end: f32) -> f32 {
    let u = ((t - start) / (end - start)).clamp(0., 1.);
    u * u * (3. - 2. * u)
}

fn lerp(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}

struct Surface {
    origin: Vec3,
    rotation: Quat,
    floor: f32,
    scale: f32,
    length: f32,
    width: f32,
}

impl Surface {
    fn from_agent(agent: &GpuAgent, bed: &BedTarget) -> Option<Self> {
        let center = Vec3::from(bed.point);
        let root = Vec3::from(agent.pos);
        let q = Quat::from_array(agent.rot);
        if !root.is_finite()
            || !center.is_finite()
            || !q.is_finite()
            || !bed.yaw.is_finite()
            || !bed.breath_s.is_finite()
            || !(0.0..=1.).contains(&bed.progress)
            || !(0.55..=1.4).contains(&agent.scale)
            || !(0.25..=0.8).contains(&(center.y - root.y))
            || !(1.2..=3.).contains(&bed.length_m)
            || !(0.85..=3.).contains(&bed.width_m)
            || !(0.99..=1.01).contains(&q.length_squared())
        {
            return None;
        }
        let heading = Quat::from_rotation_y(bed.yaw);
        let origin = heading.inverse() * (root - center);
        if origin.x.abs() > bed.width_m * 0.25
            || !(0.10..=0.68).contains(&origin.z)
            || (q * Vec3::Z).dot(heading * Vec3::Z) < 0.90
        {
            return None;
        }
        Some(Self {
            origin,
            rotation: heading.inverse() * q.normalize(),
            floor: origin.y,
            scale: agent.scale,
            length: bed.length_m,
            width: bed.width_m,
        })
    }

    fn local(&self, p: Vec3) -> Vec3 {
        self.origin + self.rotation * (p * self.scale)
    }

    fn to_actor(&self, pose: &mut BipPose) {
        let q = self.rotation.inverse();
        for (p, r) in pose.pos.iter_mut().zip(&mut pose.dq) {
            *p = q * (*p - self.origin) / self.scale;
            *r = (q * *r).normalize();
        }
    }
}

/// Keep the planted ankle on the floor until its own lift. Turning a
/// planted foot to point up through the mattress would drive the heel
/// through the edge. Lift first, then sweep backward above the bedding.
fn leg(pose: &mut BipPose, stand: &BipPose, bed: &Surface, progress: f32, right: bool) {
    let (thigh, calf, foot, side, delay) = if right {
        // In reverse the right shoe lands first and stays at its own
        // standing anchor while the other leg clears the footboard.
        (J_R_THIGH, J_R_CALF, J_R_FOOT, -1., 0.083)
    } else {
        (J_L_THIGH, J_L_CALF, J_L_FOOT, 1., 0.)
    };
    let ankle = bed.local(stand.pos[foot]);
    let lift = ramp(progress, 0.23 + delay, 0.40 + delay);
    let swing = ramp(progress, 0.35 + delay, 0.66 + delay);
    let land = ramp(progress, 0.58 + delay, 0.81 + delay);
    let settle = ramp(progress, 0.40 + delay, 0.76 + delay);
    let length = pose.pos[thigh].distance(pose.pos[calf]) + pose.pos[calf].distance(pose.pos[foot]);
    let base = pose.pos[thigh];
    let target_x = base.x + side * 0.035 * bed.scale;
    // Let the left knee soften a little farther than the right. The two
    // heel anchors remain distinct even when the legs straighten.
    let far = base.z + length * if right { 0.989 } else { 0.935 };
    let mut target = ankle;
    target.x = lerp(ankle.x, target_x, swing);
    target.z = lerp(ankle.z, far.min(-0.04 * bed.scale), swing);
    target.y = lerp(ankle.y, 0.21 * bed.scale, lift);
    target.y = lerp(target.y, 0.104 * bed.scale, land);
    // The knee follows an arc from forwards to upwards as the shin levels.
    // Its pole stays perpendicular to the leg even when the feet are raised.
    let axis = target - base;
    let pole = Vec3::new(side * 0.12, axis.z, -axis.y);
    solve_two_bone_ik(pose, thigh, calf, foot, target, pole);
    let toe_out = Quat::from_rotation_y(side * 0.09);
    let start = bed.rotation * stand.dq[foot];
    let toe = toe_out * Quat::from_rotation_x(-1.22 - 0.10 * side);
    let rotation = start.slerp(toe, settle);
    pose.rotate_subtree(foot, rotation * pose.dq[foot].inverse());
    let toe_rotation = rotation.slerp(bed.rotation * stand.dq[foot + 1], 1. - lift);
    pose.rotate_subtree(foot + 1, toe_rotation * pose.dq[foot + 1].inverse());
}

/// A load-bearing palm remains on the mattress while the other advances.
/// At rest the elbows soften and the hands face inwards beside the hips.
fn arm(pose: &mut BipPose, stand: &BipPose, bed: &Surface, progress: f32, right: bool) {
    let (upper, elbow, hand, side) = if right {
        (J_R_UARM, J_R_FARM, J_R_HAND, -1.)
    } else {
        (J_L_UARM, J_L_FARM, J_L_HAND, 1.)
    };
    let plant = ramp(progress, 0.07, 0.25);
    // On waking, the right hand first braces beside the reclined torso.
    // The left takes over halfway along the mattress. Keep its palm
    // planted while the right reaches the edge for the final push.
    let (reach, release, back_z) = if right {
        (ramp(progress, 0.40, 0.56), ramp(progress, 0.67, 0.86), -0.96)
    } else {
        (ramp(progress, 0.26, 0.44), ramp(progress, 0.53, 0.79), -0.60)
    };
    let shoulder = pose.pos[upper];
    let distance =
        pose.pos[upper].distance(pose.pos[elbow]) + pose.pos[elbow].distance(pose.pos[hand]);
    let side_x = side * (bed.width * 0.40).min(0.32 * bed.scale);
    let first = Vec3::new(side_x, 0.044 * bed.scale, -0.13 * bed.scale);
    let second = Vec3::new(side_x, 0.044 * bed.scale, back_z * bed.scale);
    let mut support = first.lerp(second, reach);
    support.y += 0.105 * bed.scale * 4. * reach * (1. - reach);
    let rest = if right {
        Vec3::new(
            side_x * 0.91,
            0.049 * bed.scale,
            shoulder.z + distance * 0.88,
        )
    } else {
        // A softly bent forearm crosses the abdomen. Rest the other
        // elbow on the mattress with the palm alongside the thigh.
        Vec3::new(
            side_x * 0.36,
            0.268 * bed.scale,
            shoulder.z + distance * 0.67,
        )
    };
    let mut target = bed
        .local(stand.pos[hand])
        .lerp(support, plant)
        .lerp(rest, release);
    // Approach the top from above. The knuckles must clear the mattress
    // edge before the fingers turn from hanging to bearing weight.
    let clear = 0.038 * bed.scale + 0.12 * bed.scale * (1. - plant);
    let margin = ramp(-target.z, -0.10, 0.04);
    target.y = lerp(target.y, target.y.max(clear), margin);
    let rest_pole = if right {
        Vec3::new(side * 0.8, -0.28, -0.20)
    } else {
        Vec3::new(side * 0.8, -0.38, 0.04)
    };
    let pole = Vec3::new(side * 0.70, -0.12, -0.9).lerp(rest_pole, release);
    solve_two_bone_ik(pose, upper, elbow, hand, target, pole);
    let hanging = bed.rotation * stand.dq[hand];
    pose.rotate_subtree(hand, hanging * pose.dq[hand].inverse());
    let prior = pose.dq[hand];
    let fingers = Vec3::new(-side * 0.12, 0., 1.).lerp(
        if right {
            Vec3::Z
        } else {
            Vec3::new(-0.72, 0., 0.69)
        },
        release,
    );
    let palm = if right {
        Vec3::NEG_Y.lerp(-side * Vec3::X, release)
    } else {
        Vec3::NEG_Y
    };
    orient_hand_frame(pose, right, fingers, palm);
    let desired = prior.slerp(pose.dq[hand], plant);
    pose.rotate_subtree(hand, desired * pose.dq[hand].inverse());
}

/// Apply one reversible pose to the native live skeleton. No clock, root,
/// ownership, or scheduling mutation. The optional result is lid closure.
pub(super) fn solve(
    pose: &mut BipPose,
    bind: &[[f32; 3]],
    agent: &GpuAgent,
    bed: BedTarget,
) -> Option<f32> {
    let surface = Surface::from_agent(agent, &bed)?;
    if bind.len() != LIVE_POSE_JOINTS
        || !bind.iter().flatten().all(|v| v.is_finite())
        || !pose.pos.iter().all(|p| p.is_finite())
        || !pose.dq.iter().all(|q| q.is_finite())
    {
        return None;
    }
    let progress = bed.progress;
    if progress == 0. {
        return Some(0.);
    }
    let s = surface.scale;
    let mut result = BipPose::bind(bind);
    for p in &mut result.pos {
        *p *= s;
    }
    let original = surface.local(pose.pos[J_PELVIS]);
    let hip = result.pos[J_PELVIS];
    let thigh = result.pos[J_L_THIGH].distance(result.pos[J_L_CALF]);
    let leg_length = thigh + result.pos[J_L_CALF].distance(result.pos[J_L_FOOT]);
    let head_length = result.pos[J_HEAD].distance(hip);
    let near = leg_length + 0.06 * s;
    let far = surface.length - head_length - 0.14 * s;
    if !(0.45..=1.4).contains(&leg_length)
        || !(0.3..=1.0).contains(&head_length)
        || near > far
        || surface.width < 0.75 * s
    {
        return None;
    }
    let sit = ramp(progress, 0., 0.27);
    let lean = ramp(progress, 0.32, 0.76);
    // Finish the rearward slide with the lean. Arriving at the pillow
    // earlier pulls the short arm beyond its planted rear brace.
    let transfer = ramp(progress, 0.31, 0.76);
    let settle = ramp(progress, 0.62, 0.86);
    let breath = (bed.breath_s * std::f32::consts::TAU / 4.5).sin() * settle;
    // The generated fitted wardrobe's outer seat extends past the joint
    // clearance used by the chair solver. Give it a thicker support pad.
    let seat_y = thigh * 0.35;
    let rest_z = -(surface.length * 0.50).clamp(near, far);
    // Press off with the arms, shift the pelvis back in two small lifts,
    // then settle with the shoulders and head on the pillow.
    let lift = ramp(progress, 0.27, 0.39) - ramp(progress, 0.4, 0.51) + ramp(progress, 0.51, 0.62)
        - ramp(progress, 0.62, 0.74);
    // Roll about the torso's own long axis, starting before the head
    // leaves the pillow. Raise the centre by the lower shoulder's drop.
    let side_roll = ramp(progress, 0.65, 0.84) - ramp(progress, 0.84, 1.);
    let mut center = original.lerp(Vec3::new(0., seat_y, -0.045 * s), sit);
    center.z = lerp(center.z, rest_z, transfer);
    center.y += lift * 0.046 * s;
    // Clear the forward edge before drawing the second knee onto the bed.
    // This lift is only present during the transfer, never in the rest pose.
    center.y += 0.051 * s * (ramp(progress, 0.21, 0.33) - ramp(progress, 0.34, 0.46));
    center.x += 0.055 * s * (ramp(progress, 0.29, 0.48) - ramp(progress, 0.48, 0.77));
    center.x -= 0.036 * s * side_roll;
    center.y += 0.055 * s * side_roll;
    for p in &mut result.pos {
        *p += center - hip;
    }
    // Load the shoulders in turn. A level chest at the raised pelvis
    // makes the planted wrist unreachable on the fitted skeleton.
    let edge = ramp(progress, 0.16, 0.31) - ramp(progress, 0.36, 0.48);
    let middle = ramp(progress, 0.36, 0.46) - ramp(progress, 0.50, 0.65);
    let roll = 0.48 * edge - 0.39 * middle;
    let bow = 0.22 * 4. * sit * (1. - sit);
    // A swept-back cervical bind brings the collar into the near edge
    // of the pillow before the head arrives. Flex the upper back as the
    // shoulder settles, keeping the head's resting angle and the hip
    // and foot contacts unchanged. A straight generated spine needs none.
    let posterior = bind[J_PELVIS][2] - bind[J_NECK][2];
    let upper_back = (bind[J_NECK][1] - bind[J_SPINE1][1]).max(0.20);
    let cushion = posterior.atan2(0.80 * upper_back).clamp(0., 0.18)
        * ramp(progress, 0.67, 0.74)
        * (0.25 + 0.75 * ramp(progress, 0.84, 1.));
    result.rotate_subtree(
        J_PELVIS,
        Quat::from_rotation_x(-1.565 * lean) * Quat::from_rotation_y(-0.30 * side_roll),
    );
    result.rotate_subtree(
        J_SPINE,
        Quat::from_rotation_z(roll) * Quat::from_rotation_x(bow),
    );
    result.rotate_subtree(
        J_SPINE1,
        Quat::from_rotation_x(-0.075 * sit * (1. - lean) + 0.009 * breath + cushion),
    );
    result.rotate_subtree(J_SPINE2, Quat::from_rotation_x(0.009 * breath));
    result.rotate_subtree(J_NECK, Quat::from_rotation_x(0.22 * settle - cushion));
    result.rotate_subtree(
        J_HEAD,
        Quat::from_rotation_y(0.06 * settle) * Quat::from_rotation_x(-0.05 * settle),
    );
    for right in [false, true] {
        leg(&mut result, pose, &surface, progress, right);
        arm(&mut result, pose, &surface, progress, right);
    }
    surface.to_actor(&mut result);
    let weight = ramp(progress, 0., 0.15);
    if weight < 1. {
        let mut aligned = pose.clone();
        aligned.blend_uniform(&result, bind, weight);
        // The final FK blend interpolates joint angles, so even identical
        // ankle endpoints can drift between them. Restore the two planted
        // shoes using the same pole as the transfer, in actor coordinates.
        for (thigh, calf, foot, side) in [
            (J_L_THIGH, J_L_CALF, J_L_FOOT, 1.),
            (J_R_THIGH, J_R_CALF, J_R_FOOT, -1.),
        ] {
            let target = pose.pos[foot];
            if aligned.pos[foot].distance(target) < 0.001 {
                continue;
            }
            let axis = surface.rotation * (target - aligned.pos[thigh]);
            let pole = surface.rotation.inverse() * Vec3::new(side * 0.12, axis.z, -axis.y);
            solve_two_bone_ik(&mut aligned, thigh, calf, foot, target, pole);
            for joint in [foot, foot + 1] {
                let delta = pose.dq[joint] * aligned.dq[joint].inverse();
                aligned.rotate_subtree(joint, delta);
            }
        }
        result = aligned;
    }
    if !result
        .pos
        .iter()
        .all(|p| p.is_finite() && surface.local(*p).y >= surface.floor - 0.002)
        || !result.dq.iter().all(|q| q.is_finite())
    {
        return None;
    }
    *pose = result;
    Some(ramp(progress, 0.75, 0.94))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        humans::{refit::generated_bind, BodyStyle},
        pose_pool::JOINT_PARENT,
    };

    fn bind() -> Vec<[f32; 3]> {
        generated_bind(BodyStyle::Fitted)
            .pos
            .into_iter()
            .map(|v| v.to_array())
            .collect()
    }

    fn setup(scale: f32, yaw: f32) -> (GpuAgent, BedTarget) {
        let rotation = Quat::from_rotation_y(yaw);
        let point = Vec3::new(1.5, 1.75, -5.);
        let bed = BedTarget {
            point: point.to_array(),
            yaw,
            length_m: 2.,
            width_m: 1.65,
            progress: 0.,
            breath_s: 0.,
        };
        let pos = point + rotation * Vec3::new(0., -0.5, 0.37);
        (
            GpuAgent {
                pos: pos.to_array(),
                rot: rotation.to_array(),
                scale,
                ..Default::default()
            },
            bed,
        )
    }

    fn at(bind: &[[f32; 3]], agent: &GpuAgent, bed: BedTarget) -> (BipPose, f32) {
        let mut pose = BipPose::bind(bind);
        let closed = solve(&mut pose, bind, agent, bed).unwrap_or_else(|| {
            panic!("unsupported bed pose at progress {}, scale {}", bed.progress, agent.scale)
        });
        (pose, closed)
    }

    #[test]
    fn bed_reversible_supported_transfer() {
        let bind = bind();
        for scale in [0.9, 1., 1.07] {
            let (agent, mut bed) = setup(scale, 0.7);
            let surface = Surface::from_agent(&agent, &bed).unwrap();
            let mut prior = at(&bind, &agent, bed).0;
            let mut largest = 0_f32;
            for tick in 0..=360 {
                bed.progress = tick as f32 / 360.;
                let (pose, closed) = at(&bind, &agent, bed);
                assert!((0.0..=1.).contains(&closed));
                let world = pose.pos.map(|p| surface.local(p));
                for (i, point) in world.iter().enumerate() {
                    assert!(point.y >= surface.floor - 0.002);
                    if let Some(parent) = JOINT_PARENT[i] {
                        let len = Vec3::from(bind[i]).distance(Vec3::from(bind[parent])) * scale;
                        assert!((point.distance(world[parent]) - len).abs() < 0.0001);
                    }
                    largest = largest.max(pose.pos[i].distance(prior.pos[i]) * scale);
                }
                if tick == 82 {
                    assert!((0.10..0.20).contains(&world[J_PELVIS].y));
                    assert!(world[J_PELVIS].z < 0. && world[J_HEAD].y > 0.5);
                    for foot in [J_L_FOOT, J_R_FOOT] {
                        assert!(world[foot].distance(surface.local(Vec3::from(bind[foot]))) < 0.02);
                    }
                }
                if tick == 360 {
                    assert_eq!(closed, 1.);
                    assert!((-1.95..-1.35).contains(&world[J_HEAD].z));
                    assert!((0.10..0.25).contains(&world[J_HEAD].y));
                    assert!(world[J_PELVIS].z < -0.87);
                    for foot in [J_L_FOOT, J_R_FOOT] {
                        assert!(world[foot].z < 0. && (0.05..0.13).contains(&world[foot].y));
                    }
                }
                prior = pose;
            }
            assert!(largest < 0.09, "maximum joint travel {largest} m");
        }
    }

    #[test]
    fn waking_roll_braces_then_plants_each_foot_in_order() {
        let bind = bind();
        for scale in [0.90, 1., 1.07] {
            let (agent, mut bed) = setup(scale, -1.2);
            let surface = Surface::from_agent(&agent, &bed).unwrap();
            let mut landed = [None; 2];
            let feet = [J_R_FOOT, J_L_FOOT];
            let mut previous = None;
            for tick in 0..=360 {
                bed.progress = (360 - tick) as f32 / 360.;
                let (pose, _) = at(&bind, &agent, bed);
                let points = pose.pos.map(|p| surface.local(p));
                // Shoulders separate vertically before the pelvis moves
                // forward. The head must still be over the pillow.
                if tick == 58 {
                    assert!(points[J_L_UARM].y - points[J_R_UARM].y > 0.08 * scale,
                        "shoulder roll at {tick}, scale {scale}");
                    assert!(points[J_HEAD].z < -1.35, "head at {tick}, scale {scale}");
                    assert!(points[J_PELVIS].z < -0.87, "pelvis at {tick}, scale {scale}");
                }
                // The two fixed supports must survive several consecutive
                // frames, including the interval while the other hand moves.
                let brace = match tick {
                    137..=144 => Some((J_R_HAND, -0.32, -0.96)),
                    180..=191 => Some((J_L_HAND, 0.32, -0.60)),
                    252..=259 => Some((J_R_HAND, -0.32, -0.13)),
                    _ => None,
                };
                if let Some((hand, x, z)) = brace {
                    let anchor = Vec3::new(x, 0.044, z) * scale;
                    assert!(points[hand].distance(anchor) < 0.01,
                        "wrist {hand} missed the mattress at {tick}, scale {scale}: {:?}, expected {anchor:?}",
                        points[hand]);
                }
                for (i, foot) in feet.into_iter().enumerate() {
                    let anchor = surface.local(Vec3::from(bind[foot]));
                    let distance = points[foot].distance(anchor);
                    // The shared IK solver reserves 0.4% of the leg
                    // length at full extension to keep the knee stable.
                    if distance < 0.005 {
                        landed[i].get_or_insert(tick);
                    }
                    if landed[i].is_some() {
                        assert!(distance < 0.005,
                            "planted foot {foot} moved {distance} m at {tick}, scale {scale}");
                    }
                }
                if let Some(last) = previous {
                    for (joint, (point, prior)) in points.iter().zip(last).enumerate() {
                        assert!(point.distance(prior) < 0.09,
                            "joint {joint} jump at {tick}, scale {scale}");
                    }
                }
                previous = Some(points);
            }
            let [right, left] = landed.map(|t| t.unwrap_or_else(|| {
                panic!("both soles must return to the floor at scale {scale}")
            }));
            assert!(left >= right + 20, "landing separation {right} to {left}, scale {scale}");
        }
    }

    #[test]
    fn bed_posterior_neck_support_keeps_the_original_braces_and_heel_path() {
        let mut bind = bind();
        bind[J_NECK][2] -= 0.04;
        let (agent, mut bed) = setup(1., 0.);
        let surface = Surface::from_agent(&agent, &bed).unwrap();
        // Check the local rotation against a rigid collar patch between
        // the upper spine and the neck. The correction fades before any
        // of the measured braces, without disturbing the shoe solve.
        let collar = Vec3::from(bind[J_NECK]) - Vec3::new(0.03, 0.035, 0.11);
        bed.progress = 1.;
        let (pose, _) = at(&bind, &agent, bed);
        let p = pose.pos[J_NECK] + pose.dq[J_NECK] * (collar - Vec3::from(bind[J_NECK]));
        assert!(surface.local(p).y >= 0.025, "collar inside pillow: {p:?}");
        for tick in [137, 144, 180, 191, 252, 259] {
            bed.progress = (360 - tick) as f32 / 360.;
            let (pose, _) = at(&bind, &agent, bed);
            let (hand, x, z) = match tick {
                137 | 144 => (J_R_HAND, -0.32, -0.96),
                180 | 191 => (J_L_HAND, 0.32, -0.60),
                _ => (J_R_HAND, -0.32, -0.13),
            };
            assert!(surface.local(pose.pos[hand]).distance(Vec3::new(x, 0.044, z)) < 0.01);
            if tick >= 252 {
                assert!(pose.pos[J_R_FOOT].distance(Vec3::from(bind[J_R_FOOT])) < 0.005);
            }
        }
    }

    #[test]
    #[ignore = "requires local EO_REPO_ROOT, EO_GRP24B and the original motion packs"]
    fn bed_lob_collar_and_skin_clear_the_compressed_pillow() {
        use std::path::PathBuf;
        let repo = PathBuf::from(std::env::var_os("EO_REPO_ROOT").unwrap());
        let group = PathBuf::from(std::env::var_os("EO_GRP24B").unwrap());
        let lib = crate::library::cook_lob_sample(&repo, &group.join("actor"), &group.join("fit"), 1)
            .expect("verified fitted actor");
        let model = lib.meta.metahuman_actor.as_ref().unwrap().portrait_model().unwrap();
        let bind = super::super::live_bind(&lib, model).unwrap();
        let hero = lib.meta.hero_models.iter().find(|h| h.model == model).unwrap();
        let start = hero.base_vertex as usize;
        let vertices = &lib.vertices[start..start + hero.vertex_count as usize];
        let upper: Vec<_> = vertices.iter().enumerate().filter(|(_, v)| {
            v.pos[1] > bind[J_SPINE1][1] && v.pos[2] < 0.
                && matches!(crate::vertex_role(v.tag),
                    crate::M_ROLE_CLOTH | crate::M_ROLE_BODY_SKIN | crate::M_ROLE_FACE_SKIN)
                && v.joints.iter().zip(v.weights).all(|(&j, w)| w == 0 || j <= 6)
        }).collect();
        assert!(!upper.is_empty());
        let (agent, mut bed) = setup(1.0069517, 0.);
        let surface = Surface::from_agent(&agent, &bed).unwrap();
        let mut lowest = f32::INFINITY;
        for tick in 0..=118 {
            bed.progress = 0.9995533 - tick as f32 / 360.;
            bed.breath_s = 53.663334 + tick as f32 / 60.;
            let (pose, _) = at(bind, &agent, bed);
            for &(id, v) in &upper {
                let mut p = Vec3::ZERO;
                for (j, w) in v.joints.into_iter().zip(v.weights) {
                    if w == 0 { continue; }
                    let j = j as usize;
                    let point = pose.pos[j] + pose.dq[j] * (Vec3::from(v.pos) - Vec3::from(bind[j]));
                    p += point * (f32::from(w) / 255.);
                }
                let d = surface.local(p);
                if (-1.91..=-1.48).contains(&d.z) && d.x.abs() < 0.425 {
                    lowest = lowest.min(d.y);
                    assert!(d.y >= 0.025, "skin/cloth vertex {id}, wake tick {tick}: {d:?}");
                }
            }
        }
        assert!(lowest.is_finite() && lowest < 0.065, "missing pillow contact {lowest}");
    }

    #[test]
    fn bed_breath_is_local_and_yaw_independent() {
        let bind = bind();
        let (agent, mut bed) = setup(1., 0.);
        let (turn, mut other) = setup(1., -2.3);
        bed.progress = 1.;
        other.progress = 1.;
        let rest = at(&bind, &agent, bed).0;
        let rotated = at(&bind, &turn, other).0;
        for (a, b) in rest.pos.iter().zip(rotated.pos) {
            assert!(a.distance(b) < 0.0001);
        }
        bed.breath_s = 1.125;
        let inhale = at(&bind, &agent, bed).0;
        assert!(inhale.pos[J_HEAD].distance(rest.pos[J_HEAD]) > 0.001);
        for j in [J_PELVIS, J_L_FOOT, J_R_FOOT] {
            assert!(inhale.pos[j].distance(rest.pos[j]) < 0.0001);
        }
    }

    #[test]
    fn bed_rejects_invalid_or_unreachable_contacts_without_mutating_pose() {
        let bind = bind();
        let (agent, mut bed) = setup(1., 0.);
        bed.progress = 0.45;
        let mut pose = BipPose::bind(&bind);
        let original = pose.clone();
        for invalid in [
            BedTarget {
                length_m: 1.2,
                ..bed
            },
            BedTarget { width_m: 0., ..bed },
            BedTarget {
                point: [f32::NAN; 3],
                ..bed
            },
            BedTarget {
                progress: 1.1,
                ..bed
            },
            BedTarget {
                yaw: std::f32::consts::PI,
                ..bed
            },
        ] {
            assert!(solve(&mut pose, &bind, &agent, invalid).is_none());
            assert_eq!(pose.pos, original.pos);
            assert_eq!(pose.dq, original.dq);
        }
    }
}
