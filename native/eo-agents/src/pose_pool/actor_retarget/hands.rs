// SPDX-License-Identifier: Apache-2.0
//! Contact for fitted walkers after clip blending and shoulder breathing.
//! The measurements are LOD0 indices. The immutable vertex stream already
//! contains their skin weights, so a live pose needs no duplicate mesh.

use super::{ActorRest, AgentVertex, BipPose, M_ROLE_BODY_SKIN, M_ROLE_CLOTH, N};
use crate::pose_pool::{J_L_HAND, J_R_HAND, hand_local_basis};
use anyhow::{Result, ensure};
use eo_sim::output::HeldPropKind;
use glam::{Affine3A, Quat, Vec3, Vec4};

pub(super) const GAP: f32 = 0.0035;
const WRISTS: [usize; 2] = [J_L_HAND, J_R_HAND];

#[derive(Clone, Debug, Default)]
pub(super) struct Contacts {
    pub(super) palms: [Vec<u32>; 2],
    pub(super) lower: Vec<u32>,
    torso: Vec<u32>,
    pub(super) carrier_leg: Vec<u32>,
    pub(super) slopes: [f32; 2],
}

impl Contacts {
    pub(super) fn measure(mesh: &[AgentVertex], waist_y: f32) -> Result<Self> {
        let mut result = Self::default();
        // Retain the lateral extreme in each 1/60 m garment cell. This
        // bounds the pose work independently of the imported tessellation.
        const BINS: usize = 32;
        let mut torso = vec![None; 2 * BINS * BINS];
        for (i, v) in mesh.iter().enumerate() {
            if crate::vertex_role(v.tag) == M_ROLE_CLOTH
                && v.joints.into_iter().zip(v.weights).any(|(j, w)| usize::from(j) <= crate::pose_pool::J_SPINE2 && w > 127)
            {
                let y = ((v.pos[1] - waist_y + 0.16) * 60.).floor() as i32;
                let z = ((v.pos[2] + 0.25) * 60.).floor() as i32;
                if (0..BINS as i32).contains(&y) && (0..BINS as i32).contains(&z) {
                    let side = usize::from(v.pos[0] < 0.);
                    let cell = &mut torso[(side * BINS + y as usize) * BINS + z as usize];
                    if cell.is_none_or(|id: u32| mesh[id as usize].pos[0].abs() < v.pos[0].abs()) {
                        *cell = Some(i as u32);
                    }
                }
            }
            match crate::vertex_role(v.tag) {
                M_ROLE_BODY_SKIN => {
                    if v.joints.into_iter().zip(v.weights).any(|(joint, weight)| {
                        weight > 0 && matches!(usize::from(joint),
                            crate::pose_pool::J_R_THIGH | crate::pose_pool::J_R_CALF)
                    }) {
                        result.carrier_leg.push(i as u32);
                    }
                    for (side, w) in WRISTS.into_iter().enumerate() {
                        let weight: u16 = v.joints.iter().zip(v.weights)
                            .filter(|(j, _)| (w..w + 16).contains(&usize::from(**j)))
                            .map(|(_, x)| u16::from(x))
                            .sum();
                        if weight > 127 {
                            result.palms[side].push(i as u32);
                        }
                    }
                }
                M_ROLE_CLOTH if v.uv[0] >= 32768 && v.uv[1] < 16384
                    && v.pos[1] < waist_y + 0.025 => result.lower.push(i as u32),
                _ => {}
            }
        }
        result.torso = torso.into_iter().flatten().collect();
        ensure!(
            !result.lower.is_empty() && result.palms.iter().all(|a| !a.is_empty()),
            "missing hand/garment measurements"
        );
        Ok(result)
    }
}

impl ActorRest {
    pub(super) fn skin_points<'m>(&self, pose: &BipPose, mesh: &'m [AgentVertex]) -> impl Fn(&u32) -> Vec3 + 'm + use<'m> {
        let skin: [Affine3A; N] = std::array::from_fn(|j| {
            let q = pose.dq[j];
            Affine3A::from_rotation_translation(q, pose.pos[j] - q * Vec3::from(self.bind[j]))
        });
        move |&i: &u32| {
            let v = &mesh[i as usize];
            let rest = Vec3::from(v.pos);
            if v.weights[0] == 255 {
                return skin[v.joints[0] as usize].transform_point3(rest);
            }
            let mut p = Vec3::ZERO;
            for (joint, weight) in v.joints.into_iter().zip(v.weights) {
                if weight != 0 {
                    p += skin[joint as usize].transform_point3(rest)
                        * (f32::from(weight) / 255.);
                }
            }
            p
        }
    }

    /// The fingers can pass clear of the hem while the inside of a bent
    /// forearm cuts through the shirt. Sweep the free forearm from elbow to
    /// wrist against tapered torso sections before solving the palms.
    pub(in crate::pose_pool) fn clear_forearms(&self, pose: &mut BipPose, mesh: &[AgentVertex]) {
        use crate::pose_pool::{J_L_UARM, J_PELVIS, J_R_UARM, J_SPINE2};
        let span = Vec3::from(self.bind[J_L_UARM]).distance(Vec3::from(self.bind[J_R_UARM]));
        let pelvis = pose.pos[J_PELVIS];
        let chest = pose.pos[J_SPINE2];
        let height = (chest.y - pelvis.y).max(0.10);
        // Precompute both arms so each measured extreme is skinned only
        // once. Keep the fourteen sample spheres on the stack even when
        // the shirt has hundreds of measured points.
        const STEPS: usize = 6;
        let mut probes = [[(Vec3::ZERO, 0., 0.); STEPS + 1]; 2];
        let mut angles = [0.0_f32; 2];
        for (index, w) in WRISTS.into_iter().enumerate() {
            let shoulder = pose.pos[w - 2];
            for i in 0..=STEPS {
                let t = i as f32 / STEPS as f32;
                let p = pose.pos[w - 1].lerp(pose.pos[w], t);
                let h = (p.y - pelvis.y) / height;
                let drop = shoulder.y - p.y;
                if drop <= 0.05 || !(-0.24..=1.13).contains(&h) {
                    continue;
                }
                let fade = crate::pose_pool::smoothstep(-0.24, -0.12, h)
                    * (1. - crate::pose_pool::smoothstep(0.94, 1.13, h));
                let arm = span * (0.16 - 0.066 * t * t) + GAP;
                if !self.hands.torso.is_empty() {
                    // Allow four millimetres for the space between cloth samples.
                    probes[index][i] = (p, (arm + 0.004).powi(2), fade / drop);
                    continue;
                }
                // For an unmeasured shirt use the original tapered section.
                let side = if index == 0 { 1. } else { -1. };
                let h = h.clamp(0., 1.);
                let d = p - pelvis.lerp(chest, h);
                let front = d.z / (span * 0.47 + arm);
                let width = (span * (0.655 - 0.165 * h) + arm) * (1. - front * front).max(0.).sqrt();
                let gap = width - side * d.x;
                angles[index] = angles[index].max(fade * gap / drop);
            }
        }
        if !self.hands.torso.is_empty() {
            for v in self.hands.torso.iter().map(self.skin_points(pose, mesh)) {
                let index = usize::from(v.x < pelvis.x);
                let side = if index == 0 { 1. } else { -1. };
                for &(p, r2, factor) in &probes[index] {
                    let reach = r2 - (p.y - v.y).powi(2) - (p.z - v.z).powi(2);
                    if reach > 0. {
                        let gap = side * (v.x - p.x) + reach.sqrt();
                        angles[index] = angles[index].max(factor * gap);
                    }
                }
            }
        }
        for (w, angle) in WRISTS.into_iter().zip(angles) {
            if angle > 1e-6 {
                let side = if w == J_L_HAND { 1. } else { -1. };
                turn_arm(pose, w, Quat::from_rotation_z(side * angle.min(0.245)));
            }
        }
    }

    pub(in crate::pose_pool) fn clear_hands(
        &self,
        pose: &mut BipPose,
        held: HeldPropKind,
        mesh: &[AgentVertex],
        rotation: Quat,
    ) {
        use HeldPropKind::*;
        let free = match held {
            None => [true, true],
            ShoppingBasket => {
                self.hook_grip(pose, rotation);
                [false, true]
            }
            // The phone can be socketed to whichever hand is higher.
            ShoppingCart | Phone => return,
            _ => [true, false],
        };
        let shifts = self.palm_clearance(pose, mesh, free);
        for (side, wrist) in WRISTS.into_iter().enumerate() {
            if free[side] {
                let sign = if side == 0 { 1. } else { -1. };
                swing_clear(pose, wrist, sign * shifts[side]);
            }
        }
    }

    // A packed walking slot contains independent captured cycles with a
    // duplicate final sample. Fit one smooth clearance curve per cycle.
    // A sharp change of the nearest hip plane should not snap the wrist.
    pub(super) fn walk_cycle(&self, frames: &mut [BipPose], mesh: &[AgentVertex], stride: f32) {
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
        for (pose, [left, right]) in frames[..n].iter_mut().zip(super::loop_clearance(&needed)) {
            swing_clear(pose, J_L_HAND, left);
            swing_clear(pose, J_R_HAND, -right);
        }
        frames[n] = frames[0].clone();
    }

    fn palm_clearance(&self, pose: &BipPose, mesh: &[AgentVertex], free: [bool; 2]) -> [f32; 2] {
        let point = self.skin_points(pose, mesh);
        // Three horizontal supports and a vertical distance in four lanes.
        // The first plane is fitted to this actor's gait. The diagonal
        // planes let a swinging hand pass in front of or behind the hip.
        let project = |side: usize, p: Vec3| {
            let x = if side == 0 { p.x } else { -p.x };
            Vec4::new(x + self.hands.slopes[side] * p.z, x + p.z, x - p.z, p.y)
        };
        let mut cloth = [Vec4::splat(f32::NEG_INFINITY); 2];
        for p in self.hands.lower.iter().map(&point) {
            for side in 0..2 {
                if free[side] {
                    cloth[side] = cloth[side].max(project(side, p));
                }
            }
        }
        std::array::from_fn(|side| {
            if !free[side] {
                return 0.;
            }
            let hand = self.hands.palms[side].iter().map(&point)
                .map(|p| project(side, p))
                .fold(Vec4::splat(f32::INFINITY), Vec4::min);
            displacement(cloth[side] - hand, self.hands.slopes[side])
        })
    }

    // Use the measured phalanges instead of adding a second curl to a
    // pre-flexed hand. The socket uses the wrist and the finger bases, so
    // only their rotations and the more distal joints can change.
    fn hook_grip(&self, pose: &mut BipPose, rotation: Quat) {
        let wrist = J_L_HAND;
        let (along, lateral, palm) = hand_local_basis(pose, false);
        // props::emit_handheld_prop translates with the hand but keeps the
        // bar level in the walker's heading, including on banked ground.
        let center = pose.pos[wrist] + along * 0.105 + palm * 0.024;
        let forward = rotation * Vec3::Z;
        let across = (forward.cross(Vec3::Y)).normalize_or(Vec3::NEG_X);
        let inward = rotation.inverse() * across;
        let down = rotation.inverse() * Vec3::NEG_Y;
        let weight = crate::pose_pool::smoothstep(0.5, 0.95, along.dot(down).min(palm.dot(inward)));
        if weight == 0. {
            return;
        }
        // build-handheld-props-v1.py places the two 8 mm tubes at +/-12 mm.
        const TUBE: f32 = 0.008;
        let pad = TUBE + PAD;
        let near = center - inward * 0.012;
        let far = center + inward * 0.012;
        let outer = near + (down - inward) * pad;
        let under = far + down * pad;
        let inner = far + inward * pad;
        let aim = |p: &mut BipPose, joint: usize, dir: Vec3| {
            // Extend the last measured segment along the unjointed tip.
            let bone = if (joint - wrist) % 3 == 0 { joint } else { joint + 1 };
            let current = p.dq[joint] * self.offset[bone];
            if let Ok(q) = super::swing(current, dir) {
                p.rotate_subtree(joint, Quat::IDENTITY.slerp(q, weight).normalize());
            }
        };

        // Oppose the thumb over the upper surface. Limit its base swing
        // from bind, then the two successive bends from their parent rays.
        let index = wrist + 4;
        let edge = (pose.pos[index] - pose.pos[wrist]).dot(lateral);
        let top = far - down * pad;
        let mut axis = pose.dq[wrist] * self.offset[wrist + 2];
        for (i, (target, limit)) in [
            (top + lateral * (edge + 2. * PAD), 45.0_f32),
            (top + lateral * edge, 60.),
            (near - down * pad, 75.),
        ].into_iter().enumerate() {
            let j = wrist + i + 1;
            let Ok(q) = super::swing(axis, target - pose.pos[j]) else { break };
            let fraction = (limit.to_radians() / q.to_axis_angle().1.max(1.0e-6)).min(1.);
            axis = Quat::IDENTITY.slerp(q, fraction) * axis;
            aim(pose, j, axis);
        }

        // A short finger still descends on the near side while a longer
        // one can already reach around the second tube. Keep each knuckle
        // in its own flexion plane with limited extension at the base.
        for base in (index..wrist + 16).step_by(3) {
            let mut bend = 0.0;
            for (i, (min, max)) in [(-15.0_f32, 80.0_f32), (0., 95.), (0., 65.)]
                .into_iter().enumerate()
            {
                let j = base + i;
                let offset = pose.pos[j] - center;
                let below = crate::pose_pool::smoothstep(0., pad, offset.dot(down));
                let inside = crate::pose_pool::smoothstep(-0.012, 0.012, offset.dot(inward));
                let target = match i {
                    0 => outer,
                    1 => outer.lerp(under, below),
                    _ => outer.lerp(under, below).lerp(inner, inside),
                };
                let ray = target - pose.pos[j];
                let angle = ray.dot(palm).atan2(ray.dot(along));
                bend = angle.clamp(bend + min.to_radians(), bend + max.to_radians());
                let (s, c) = bend.sin_cos();
                aim(pose, j, along * c + palm * s);
            }
        }
    }
}

const PAD: f32 = 0.009;

fn displacement(delta: Vec4, slope: f32) -> f32 {
    let diagonal = std::f32::consts::SQRT_2;
    let needed = delta.truncate() + GAP * Vec3::new((1. + slope * slope).sqrt(), diagonal, diagonal);
    // Start the lateral correction two finger widths above the waistband
    // so arrival and departure are continuous. It is full by first contact.
    let overlap = crate::pose_pool::smoothstep(-4. * PAD, 0., delta.w);
    needed.min_element().max(0.) * overlap
}

// Preserve reach and elbow flexion. A rotation about the shoulder followed
// by the inverse at the wrist translates the whole hand without changing
// the gesture. Bound the swing for unreachable or crossed-arm poses.
fn swing_clear(pose: &mut BipPose, wrist: usize, shift: f32) {
    let shoulder = wrist - 2;
    let d = pose.pos[wrist] - pose.pos[shoulder];
    if shift.abs() < 1.0e-6 || d.y >= 0. {
        return;
    }
    let r = d.x.hypot(d.y);
    let angle = ((d.x + shift) / r).clamp(-1., 1.).asin() - d.x.atan2(-d.y);
    let turn = Quat::from_rotation_z(angle.clamp(-0.14, 0.14));
    turn_arm(pose, wrist, turn);
}

fn turn_arm(pose: &mut BipPose, wrist: usize, turn: Quat) {
    pose.rotate_subtree(wrist - 2, turn);
    pose.rotate_subtree(wrist, turn.inverse());
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fixture() -> (ActorRest, BipPose) {
        let mut library = crate::library::Library::default();
        crate::humans::bake(&mut library, false);
        let bind: [[f32; 3]; N] = library.meta.motion.group_bind[0].as_slice().try_into().unwrap();
        (ActorRest::from_metres(bind, bind).unwrap(), BipPose::bind(&bind))
    }

    fn contacts(right_x: f32) -> (ActorRest, BipPose, Vec<AgentVertex>) {
        let (mut rest, pose) = fixture();
        let mut mesh = Vec::new();
        for (joint, x, role) in [
            (J_L_HAND, 0.18, M_ROLE_BODY_SKIN),
            (J_R_HAND, right_x, M_ROLE_BODY_SKIN),
            (0, 0.20, M_ROLE_CLOTH),
            (0, -0.20, M_ROLE_CLOTH),
        ] {
            mesh.push(AgentVertex {
                pos: [x, 0.8, 0.],
                joints: [joint as u8; 4],
                weights: [255, 0, 0, 0],
                uv: [32768, 0],
                tag: crate::tag_with_role(0, 0, role),
                ..Default::default()
            });
        }
        rest.hands = Contacts::measure(&mesh, 0.9).unwrap();
        (rest, pose, mesh)
    }

    #[test]
    fn portrait_forearms_follow_measured_folds_without_inflating_both_sides() {
        use crate::pose_pool::{J_PELVIS, J_SPINE2};
        let (mut rest, mut pose, mut mesh) = contacts(-0.22);
        let waist = 1.;
        // Put a close fold and an inner point in the very same left cell.
        // The right sleeve is well clear. The order must not change contact.
        let mut fold = mesh[2];
        fold.pos = [0.191, 1.16, 0.];
        mesh.push(fold);
        fold.pos[0] = 0.05;
        mesh.push(fold);
        fold.pos[0] = -0.103;
        mesh.push(fold);
        rest.hands = Contacts::measure(&mesh, waist).unwrap();
        assert_eq!(rest.hands.torso, [4, 6]);
        rest.bind[J_PELVIS] = [0., waist, 0.];
        pose.pos[J_PELVIS] = rest.bind[J_PELVIS].into();
        pose.pos[J_SPINE2] = Vec3::Y * 1.36;
        for (w, side) in [(J_L_HAND, 1.), (J_R_HAND, -1.)] {
            rest.bind[w - 2] = [side * 0.158, 1.43, 0.];
            pose.pos[w - 2] = rest.bind[w - 2].into();
            pose.pos[w - 1] = Vec3::new(side * 0.215, 1.16, 0.);
            pose.pos[w] = Vec3::new(side * 0.215, 0.94, 0.);
        }
        let before = pose.clone();
        rest.clear_forearms(&mut pose, &mesh);
        assert!(pose.pos[J_L_HAND - 1].x > 0.191 + 0.045 + GAP);
        assert_eq!(pose.pos[J_R_HAND], before.pos[J_R_HAND]);
        assert!(pose.dq[J_L_HAND].dot(before.dq[J_L_HAND]).abs() > 0.99999);
        mesh.swap(4, 5);
        rest.hands = Contacts::measure(&mesh, waist).unwrap();
        assert_eq!(rest.hands.torso, [5, 6]);
        let mut reordered = before;
        rest.clear_forearms(&mut reordered, &mesh);
        assert_eq!(pose.pos, reordered.pos);
    }

    #[test]
    fn portrait_forearm_clears_the_shirt_without_twisting_the_hand() {
        use crate::pose_pool::{J_PELVIS, J_SPINE2};
        let (mut rest, mut pose) = fixture();
        pose.pos[J_PELVIS] = Vec3::Y;
        pose.pos[J_SPINE2] = Vec3::Y * 1.36;
        for (w, side) in [(J_L_HAND, 1.), (J_R_HAND, -1.)] {
            rest.bind[w - 2] = [side * 0.158, 1.43, -0.048];
            pose.pos[w - 2] = rest.bind[w - 2].into();
            pose.pos[w - 1] = Vec3::new(side * 0.21, 1.16, -0.06);
            pose.pos[w] = Vec3::new(side * 0.18, 1.06, 0.17);
        }
        let before = pose.clone();
        rest.clear_forearms(&mut pose, &[]);
        for w in WRISTS {
            let inside = pose.pos[w - 1].lerp(pose.pos[w], 0.33);
            assert!(inside.x.abs() > 0.185 + 0.045 + GAP);
            for k in w - 1..=w {
                let length = |p: &BipPose| p.pos[k].distance(p.pos[k - 1]);
                assert!((length(&pose) - length(&before)).abs() < 1e-5);
            }
            for k in w..w + 16 {
                let expected = before.pos[k] + pose.pos[w] - before.pos[w];
                assert!(expected.distance(pose.pos[k]) < 1e-5);
                assert!(pose.dq[k].dot(before.dq[k]).abs() > 0.99999);
            }
        }
        // A free arm swinging in front of the torso is already clear.
        for w in WRISTS {
            pose.pos[w - 1].z = 0.25;
            pose.pos[w].z = 0.45;
        }
        let clear = pose.pos;
        rest.clear_forearms(&mut pose, &[]);
        assert_eq!(pose.pos, clear);
    }

    #[test]
    fn metahuman_fit_translates_only_the_intersecting_free_hand() {
        let (rest, mut pose, mesh) = contacts(-0.25);
        let before = pose.clone();
        rest.clear_hands(&mut pose, HeldPropKind::None, &mesh, Quat::IDENTITY);
        for w in WRISTS {
            for k in w..w + 16 {
                let delta = pose.pos[k] - before.pos[k];
                if w == J_L_HAND {
                    assert!((delta.x - 0.020 - GAP).abs() < 1.0e-5);
                    assert!(pose.dq[k].dot(before.dq[k]).abs() > 0.99999);
                } else {
                    assert_eq!(delta, Vec3::ZERO);
                }
            }
        }
        let mut check = pose.clone();
        check.solve_fk(&rest.bind);
        for k in 0..N {
            assert!(check.pos[k].distance(pose.pos[k]) < 1.0e-5);
        }
    }

    #[test]
    fn metahuman_fit_wraps_digits_without_moving_the_basket_socket() {
        let (rest, mut pose) = fixture();
        crate::pose_pool::apply_prop_upper_body_layer_with_bind(
            &mut pose, Some(&rest.bind), HeldPropKind::ShoppingBasket, 1.,
        );
        let before = pose.clone();
        rest.hook_grip(&mut pose, Quat::IDENTITY);
        let w = J_L_HAND;
        for joint in [w, w + 1, w + 4, w + 7, w + 10, w + 13] {
            assert_eq!(pose.pos[joint], before.pos[joint]);
        }
        let mut check = pose.clone();
        check.solve_fk(&rest.bind);
        for k in w..w + 16 {
            assert!(check.pos[k].distance(pose.pos[k]) < 1.0e-5);
        }
        let (along, _, inward) = hand_local_basis(&pose, false);
        let grip = pose.pos[w] + along * 0.105 + inward * 0.024;
        assert!((pose.pos[w + 3] - grip).dot(along) < 0.);
        assert!((pose.pos[w + 9] - grip).dot(along) > 0.);

        let mut previous = pose.dq[w] * rest.offset[w + 2];
        for (i, limit) in [45.0_f32, 60., 75.].into_iter().enumerate() {
            let ray = pose.dq[w + 1 + i] * rest.offset[w + 1 + (i + 1).min(2)];
            assert!(previous.angle_between(ray).to_degrees() <= limit + 0.2);
            previous = ray;
        }
        for j in (w + 4..w + 16).step_by(3) {
            let mut source = along;
            for (i, max) in [80.0_f32, 95., 65.].into_iter().enumerate() {
                let axis = pose.dq[j + i] * rest.offset[j + (i + 1).min(2)];
                assert!(source.angle_between(axis).to_degrees() <= max + 0.2);
                source = axis;
            }
        }
    }

    #[test]
    fn metahuman_fit_raises_clearance_before_waist_contact() {
        let shift = |height| displacement(Vec4::new(0.02, 0.05, 0.05, height), 0.);
        assert_eq!(shift(-0.10), 0.);
        assert!(shift(-0.01) > shift(-0.02) && shift(-0.02) > 0.);
        assert!((shift(0.) - shift(-0.0001)).abs() < 1.0e-5);
        assert_eq!(shift(0.), shift(0.10));
    }

    #[test]
    fn metahuman_fit_keeps_ambient_attachments_on_the_selected_agent_only() {
        use crate::pose_pool::occupied_prop;
        use eo_sim::output::NpcRichState;
        let (rest, original, mesh) = contacts(-0.18);
        let rich = NpcRichState::default();
        for kind in [
            HeldPropKind::CoffeeCup, HeldPropKind::GroceryBag, HeldPropKind::Briefcase,
            HeldPropKind::Phone, HeldPropKind::ShoppingCart,
        ] {
            let attachment = Some((9, kind));
            assert_eq!(occupied_prop(8, None, attachment), HeldPropKind::None);
            for source in [None, Some(&rich)] {
                let mut pose = original.clone();
                let held = occupied_prop(9, source, attachment);
                rest.clear_hands(&mut pose, held, &mesh, Quat::IDENTITY);
                assert_eq!(pose.pos[J_R_HAND..J_R_HAND + 16], original.pos[J_R_HAND..J_R_HAND + 16]);
                if matches!(kind, HeldPropKind::Phone | HeldPropKind::ShoppingCart) {
                    assert_eq!(pose.pos, original.pos);
                } else {
                    assert!(pose.pos[J_L_HAND].x > original.pos[J_L_HAND].x + 0.02);
                }
            }
        }
    }
}
