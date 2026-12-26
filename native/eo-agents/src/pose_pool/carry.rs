// SPDX-License-Identifier: Apache-2.0
//! Contact on the emitted prop, in the final pose's body frame.
//! Rigid item dimensions in metres come from build-handheld-props-v1.py.
//! Only the human scales. Convert each fixed radius and offset back to
//! the skeleton frame before solving, then publish one world-space origin.

use super::{
    BipPose, J_PELVIS, J_R_CALF, J_R_FARM, J_R_FINGER0, J_R_FINGER1, J_R_FINGER2, J_R_FINGER4,
    J_R_HAND, J_R_THIGH, J_R_UARM, J_SPINE2, orient_hand_frame, solve_two_bone_ik,
};
use eo_sim::output::HeldPropKind;
use glam::{Quat, Vec3};

const PAD: f32 = 0.009;
const TUBE: f32 = 0.0055;
/// Outer rim of the shipped coffee cup. The entire tapered body, sleeve
/// and lid fit inside this radius, including the procedural replacement.
pub(super) const CUP_RADIUS_M: f32 = 0.0455;

pub(super) fn digit_pad(digit: usize) -> f32 {
    if digit == 0 { 0.0115 } else { PAD }
}

/// A Bip01 finger ends at the DIP. The last segment follows its own
/// skinning row, which can rotate independently of the preceding bone.
pub(super) fn digit_tip(pose: &BipPose, bind: &[[f32; 3]], digit: usize, distal: usize) -> Vec3 {
    let length = [0.020, 0.018, 0.019, 0.018, 0.016][digit];
    let extension = Vec3::from(bind[distal]) - Vec3::from(bind[distal - 1]);
    pose.pos[distal] + pose.dq[distal] * extension.normalize_or_zero() * length
}

/// Minimum distance to the cup's axis over a whole phalanx, including
/// the two end points. Use the cylinder enclosing the whole prop.
fn axis_distance(a: Vec3, b: Vec3, axis: Vec3) -> f32 {
    let a = a - axis * a.dot(axis);
    let b = b - axis * b.dot(axis);
    let d = b - a;
    let t = (-a.dot(d) / d.length_squared().max(1e-12)).clamp(0., 1.);
    (a + d * t).length()
}

pub(super) fn cup_penetration(
    pose: &BipPose, bind: &[[f32; 3]], base: usize, centre: Vec3, axis: Vec3, scale: f32,
) -> f32 {
    let mut depth = 0.0f32;
    for digit in 0..5 {
        let j = base + digit * 3;
        let points = [pose.pos[j], pose.pos[j + 1], pose.pos[j + 2], digit_tip(pose, bind, digit, j + 2)];
        for link in points.windows(2) {
            let distance = axis_distance(link[0] - centre, link[1] - centre, axis);
            depth = depth.max(CUP_RADIUS_M + (digit_pad(digit) - distance) * scale);
        }
    }
    depth
}

/// Closest legal planar direction for a finger link intersecting a
/// cylinder. A short link first touches at its tip. Turning it all the
/// way to the tangent at that instant would pop the next hinge out.
fn wrap_direction(d: f32, radius: f32, length: f32) -> (f32, f32) {
    let tangent_sq = (d * d - radius * radius).max(0.);
    if length * length < tangent_sq {
        // |root + bone|² = radius², with |bone| fixed.
        let inward = ((tangent_sq + length * length) / (2. * d * length).max(1e-12)).min(1.);
        (inward, (1. - inward * inward).sqrt())
    } else {
        let side = (radius / d.max(1e-6)).min(1.);
        ((1. - side * side).sqrt(), side)
    }
}

/// Redirect only links that cross the padded cup. Preserve each link's
/// axial component and length.
pub(super) fn wrap_cup(
    pose: &mut BipPose, bind: &[[f32; 3]], base: usize, centre: Vec3, axis: Vec3, scale: f32,
) {
    for digit in 0..5 {
        let radius = CUP_RADIUS_M / scale + digit_pad(digit);
        let start = base + digit * 3;
        for j in start..start + 3 {
            let end = if j == start + 2 { digit_tip(pose, bind, digit, j) } else { pose.pos[j + 1] };
            let offset = pose.pos[j] - centre;
            if axis_distance(offset, end - centre, axis) >= radius {
                continue;
            }
            let radial = offset - axis * offset.dot(axis);
            let d = radial.length();
            let normal = radial.normalize_or(axis.any_orthonormal_vector());
            let bone = end - pose.pos[j];
            let planar = bone - axis * bone.dot(axis);
            let tangent = (planar - normal * planar.dot(normal)).normalize_or(axis.cross(normal));
            let length = planar.length();
            let (inward, side) = wrap_direction(d, radius, length);
            let corrected = (tangent * side - normal * inward) * length + axis * bone.dot(axis);
            if let (Some(before), Some(after)) = (bone.try_normalize(), corrected.try_normalize()) {
                pose.rotate_subtree(j, Quat::from_rotation_arc(before, after));
            }
        }
    }
}
const DIGITS: [usize; 5] = [J_R_FINGER0, J_R_FINGER1, J_R_FINGER2, J_R_FINGER2 + 3, J_R_FINGER4];

#[derive(Clone, Debug)]
pub(super) struct Arm([Quat; J_R_FINGER4 + 3 - J_R_UARM]);

impl Arm {
    pub(super) fn read(pose: &BipPose) -> Self {
        Self(std::array::from_fn(|i| pose.dq[J_R_UARM + i]))
    }

    // The same 18 joints in every bind. Rebuild only this chain so a
    // transition cannot reset grounded toes, eyes or the opposite hand.
    pub(super) fn mix_into(&self, pose: &mut BipPose, bind: &[[f32; 3]], weight: f32) {
        for (i, &q) in self.0.iter().enumerate() {
            let j = J_R_UARM + i;
            let parent = super::JOINT_PARENT[j].unwrap();
            pose.dq[j] = pose.dq[j].slerp(q, weight).normalize();
            pose.pos[j] = pose.pos[parent] + pose.dq[parent] * (Vec3::from(bind[j]) - Vec3::from(bind[parent]));
        }
    }
}

#[derive(Clone, Debug)]
pub(super) struct Transition {
    kind: Option<HeldPropKind>,
    crowd: f32,
    last: Arm,
    admission: f32,
    from: Option<(Arm, f64, f32)>,
    // Re-evaluating a paused frame, even from a different camera, must
    // use the preceding publication and never feed itself back.
    history: [Option<Correction>; 2],
}

#[derive(Clone, Copy, Debug)]
pub(super) struct Correction {
    pub time: f64,
    pub offset: Vec3,
    pub shift: f32,
}

impl Transition {
    pub(super) fn previous(&self, time: f64) -> Option<Correction> {
        self.history.into_iter().flatten().find(|c| c.time < time)
    }

    pub(super) fn publish(&mut self, pose: &BipPose, contact: Correction) {
        self.history = [Some(contact), self.previous(contact.time)];
        self.last = Arm::read(pose);
    }
}

// Track the 2 m admission band per citizen, before smoothstep. A new
// citizen starts at the current cutoff. A retained citizen takes at
// least 320 ms to traverse a full jump. Use publication time so repeated
// captures do not advance the arm and coalesced updates keep pace.
pub(super) fn crowd_progress(
    previous: Option<&Transition>, excluded: Option<f32>, distance: f32, elapsed: f64,
) -> f32 {
    let target = excluded.map_or(1., |edge| ((edge - distance) / 2.).clamp(0., 1.));
    let Some(previous) = previous else { return target };
    let step = (elapsed / 0.32) as f32;
    target.clamp(previous.crowd - step, previous.crowd + step)
}

pub(super) fn transition(
    state: &mut Option<Box<Transition>>, pose: &mut BipPose, bind: &[[f32; 3]],
    kind: Option<HeldPropKind>, time: f64, crowd: f32, weight: f32, fitted: Option<Vec3>,
) -> bool {
    let t = state.get_or_insert_with(|| Box::new(Transition {
        kind, crowd, last: Arm::read(pose), admission: weight, from: None, history: [None; 2],
    }));
    t.crowd = crowd;
    if t.kind != kind {
        t.kind = kind;
        t.history = [None; 2];
        t.from = Some((t.last.clone(), time, t.admission));
    }
    t.admission = weight;
    if let Some((from, start, previous_weight)) = &t.from {
        let elapsed = (time - start) as f32;
        let duration = if fitted.is_some() { 0.30 } else { 0.24 };
        if elapsed < duration {
            let t = super::smoothstep(0., duration, elapsed);
            // The published arm already contains its admission blend.
            // Fade only the share lost since then, including on a paused
            // camera cut. Never pull a nearby grip across the baked edge.
            let keep = if weight < *previous_weight {
                weight / previous_weight
            } else { 1. };
            from.mix_into(pose, bind, (1. - t) * keep);
            // Leave space for the item to pass the hip. A short shoulder
            // arc preserves both bone lengths and vanishes at both ends.
            if let (Some(kind), Some(outward)) = (kind, fitted) && weight > 0. {
                // Relax the old grip while lifting the new one past the hip.
                let grasp = Arm::read(pose);
                super::reset_fingers_to_bind(pose, Some(bind), true);
                let (u, lat, _) = super::hand_local_basis(pose, true);
                // When the hand hangs beside the leg, extend the wrist
                // and open the four fingers to admit both paper handles.
                let hang = if kind == HeldPropKind::GroceryBag {
                    super::smoothstep(0.64, 0.94, -u.y) * (1. - t)
                } else { 0. };
                let keep = (1. - 4. * t * (1. - t)) * (1. - hang);
                grasp.mix_into(pose, bind, 1. - (1. - keep) * weight);
                if hang > 0. {
                    let angle = hang * weight * u.cross(outward.normalize()).dot(lat);
                    pose.rotate_subtree(J_R_HAND, Quat::from_axis_angle(lat, 0.24 * angle));
                    for &base in &DIGITS[1..] {
                        pose.rotate_subtree(base, Quat::from_axis_angle(lat, 0.28 * angle));
                    }
                }
                let span = pose.pos[J_R_HAND] - pose.pos[J_R_UARM];
                let half_width = if kind == HeldPropKind::GroceryBag { 0.092 } else { 0.046 };
                let aim = span + outward * (half_width * (4. * t * (1. - t)));
                if let (Some(a), Some(b)) = (span.try_normalize(), aim.try_normalize()) {
                    let delta = Quat::from_rotation_arc(a, b);
                    pose.rotate_subtree(J_R_UARM, delta);
                    pose.rotate_subtree(J_R_HAND, delta.inverse());
                }
            }
        } else {
            t.from = None;
            t.history = [None; 2];
        }
    }
    t.last = Arm::read(pose);
    t.from.is_none()
}

// A finger flexes in a plane at a fixed lateral coordinate x. At every
// point on a handle the tube, expanded by the finger pad, cuts the plane
// in a disc. For the proposed supporting line, minimise signed height
// minus disc radius over the finite segment, including both ends.
fn supports(x: f32, radius: f32, a: (f32, f32), b: (f32, f32)) -> bool {
    let (xa, ha) = a;
    let (xb, hb) = b;
    if xa >= x + radius || xb <= x - radius {
        return true;
    }
    let dx = xb - xa;
    let dh = hb - ha;
    let closest = (x - radius * dh / dx.hypot(dh)).clamp(xa, xb);
    let height = ha + (closest - xa) * dh / dx;
    height >= 0. && height * height + (closest - x).powi(2) >= radius * radius
}

// Metres in the rigid item's frame. The two handles are mirror images
// across Z. The lower of their two supports is always the limiting one.
// Across X, the nearer half of the arch has the larger section at every
// height, so the same test covers all ten original segments.
fn clear(ray: Vec3, pad: f32, bag: bool, thumb: bool, angle: f32) -> bool {
    let (s, c) = angle.sin_cos();
    let side = if thumb { -1. } else { 1. };
    let h = side * (ray.y * c - ray.x * s);
    if !bag {
        return h >= 0.0415 + pad;
    }
    let x = ray.z.abs();
    let r = TUBE + pad;
    let crown = h - 0.012 * c.abs();
    let bend = h - side * 0.021 * s - 0.04125 * c.abs();
    let end = h - side * 0.074 * s - 0.075 * c.abs();
    supports(x, r, (0., crown), (0.025, crown))
        && supports(x, r, (0.025, crown), (0.056, bend))
        && supports(x, r, (0.056, bend), (0.062, end))
}

pub(super) fn solve(
    pose: &mut BipPose,
    bind: &[[f32; 3]],
    kind: HeldPropKind,
    rotation: Quat,
    scale: f32,
    fitted: bool,
) -> Vec3 {
    let to_body = rotation.inverse();
    let up = to_body * Vec3::Y;
    let inward = to_body * Vec3::Y.cross(rotation * Vec3::Z).normalize_or(Vec3::X);
    let forward = inward.cross(up);
    let shoulder = pose.pos[J_R_UARM];
    let wrist = pose.pos[J_R_HAND];
    let palm = Vec3::from(bind[J_R_HAND]).distance(Vec3::from(bind[J_R_FINGER2]));
    let elbow = pose.pos[J_R_FARM];
    let upper = elbow.distance(shoulder);
    let lower = elbow.distance(wrist);
    let bag = kind == HeldPropKind::GroceryBag;
    let (along, normal, reach, depth) = if bag {
        // Allow for the slopes outside the 50 mm crown, including the
        // outward bend needed by the two prominent outer knuckles.
        (-up, inward, palm + 0.018, 0.0275 / scale + PAD)
    } else {
        let along = (forward + 0.46 * inward).normalize();
        // The wider fitted web needs the sleeve just beyond the middle
        // knuckle. The stock hand wraps from behind it.
        let (reach, pad) = if fitted { (palm + 0.014, 0.016) } else { (palm - 0.020, 0.014) };
        (along, up.cross(along), reach, 0.0415 / scale + pad)
    };
    let lateral = along.cross(normal);
    let (u, _, n) = super::hand_local_basis(pose, true);
    let prominence = DIGITS[1..].iter()
        .map(|&i| (pose.pos[i] - wrist).dot(n))
        .fold(0.0_f32, f32::max);
    let depth = depth + prominence;
    let middle = (pose.pos[J_R_FINGER1] + pose.pos[J_R_FINGER4]) * 0.5 - wrist;
    let x = middle.dot(u.cross(n));
    let target = if bag {
        let hip = pose.pos[J_R_THIGH].dot(inward) - 0.11;
        let knee = pose.pos[J_R_CALF].dot(inward) - 0.09;
        let dx = hip.min(knee).min(shoulder.dot(inward)) - shoulder.dot(inward)
            - 0.095 / scale - depth;
        let dz = 0.035 + 0.18 * (wrist - pose.pos[J_PELVIS]).dot(forward);
        let hang = ((0.97 * (upper + lower)).powi(2) - dx * dx - dz * dz).max(0.).sqrt();
        shoulder + dx * inward + dz * forward - hang * up
    } else {
        pose.pos[J_SPINE2] - inward * 0.17
            + forward * (lower + 0.025) - up * (0.3 * upper)
    };
    solve_two_bone_ik(pose, J_R_UARM, J_R_FARM, J_R_HAND, target, -forward - 0.5 * inward - up);
    orient_hand_frame(pose, true, along, normal);
    super::reset_fingers_to_bind(pose, Some(bind), true);
    let center = pose.pos[J_R_HAND] + along * reach + normal * depth + lateral * x;
    for base in DIGITS {
        let thumb = base == J_R_FINGER0;
        // The fitted proximal thumb web reaches 15 mm from the second
        // hinge. It must clear the sleeve through the whole walk cycle.
        let pad = if thumb && fitted && !bag { 0.015 } else if thumb { 0.0115 } else { PAD };
        let mut bend = if thumb {
            if bag { std::f32::consts::FRAC_PI_2 } else { 135.0_f32.to_radians() }
        } else if bag {
            -0.24
        } else {
            0.
        };
        for i in 0..3 {
            let j = base + i;
            let delta = (center - pose.pos[j]) * scale;
            let ray = Vec3::new(delta.dot(along), delta.dot(normal), delta.dot(lateral));
            let mut limit = if thumb {
                bend - [75.0_f32, 60., 55.][i].to_radians()
            } else {
                bend + [94.0_f32, 95., 65.][i].to_radians()
            };
            // A supporting line remains safe to the next hinge. Approach
            // the tangent from the open side, never curling past it.
            for _ in 0..10 {
                let a = (bend + limit) * 0.5;
                if clear(ray, pad * scale, bag, thumb, a) {
                    bend = a;
                } else {
                    limit = a;
                }
            }
            let (s, c) = bend.sin_cos();
            let end = (j + 1).min(base + 2);
            let current = pose.dq[j] * (Vec3::from(bind[end]) - Vec3::from(bind[end - 1]));
            if let Some(from) = current.try_normalize() {
                pose.rotate_subtree(j, Quat::from_rotation_arc(from, (along * c + normal * s).normalize()));
            }
        }
    }
    if bag { center - up * (0.006 / scale) } else { center }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::library::Library;
    use crate::pose_pool::{LiveHeroRequest, LivePosePool};
    use crate::props::{emit_with_grip, prop_slot};
    use crate::{CLASS_PERSON, GpuAgent, GpuMesh, GpuModel};
    use eo_sim::output::{CarAccessPhase, NpcRichState};
    use glam::Vec4;

    #[test]
    fn short_digit_first_contacts_the_cylinder_at_its_tip() {
        let radius = 0.050;
        let mut previous = None;
        for i in 0..=150 {
            let length = 0.012 + i as f32 * 0.0002;
            let start = Vec3::new(0.062, 0., 0.);
            let (inward, side) = wrap_direction(start.x, radius, length);
            let end = start + Vec3::new(-inward, 0., side) * length;
            assert!((start.distance(end) - length).abs() < 1e-6);
            assert!((axis_distance(start, end, Vec3::Y) - radius).abs() < 1e-6);
            if length <= 0.036 {
                assert!((end.length() - radius).abs() < 1e-6);
            }
            if let Some(old) = previous {
                assert!(end.distance(old) < 0.0021, "jump at {length} m");
            }
            previous = Some(end);
        }
    }

    fn crowd(fitted: bool) -> Library {
        let mut lib = Library::default();
        lib.generator = Some(crate::wardrobe::Generator::new(42));
        crate::humans::bake(&mut lib, false, fitted);
        lib.models.push(GpuModel { class: CLASS_PERSON, joints: 55, ..Default::default() });
        lib.meshes.push(GpuMesh { pad: [0, 55, 0], ..Default::default() });
        lib.meta.people_models.push(0);
        lib.meta.motion.person_group.push(0);
        lib.meta.family_heights.push(1.75);
        lib.meta.model_names.push("base".into());
        lib
    }

    fn request(agent: &GpuAgent) -> LiveHeroRequest<'_> {
        LiveHeroRequest {
            citizen_key: 101, agent_index: 3, agent, rich: None, region_origin: [0.; 2],
            dist_to_cam: 2., seated_wheel_local: None, seated_steer_rad: 0.,
            ev100: 10., cold_fog: 0., rain_wetness: 0., wind_world: Vec3::ZERO, dna: None,
            emit_strands: false, pose_override: None,
        }
    }

    // Independent segment-to-segment witness. Check both endpoints
    // of each bone and tube plus a possible interior closest pair.
    fn distance(a: Vec3, b: Vec3, c: Vec3, d: Vec3) -> f32 {
        let point = |p: Vec3, x: Vec3, y: Vec3| {
            let v = y - x;
            let t = ((p - x).dot(v) / v.length_squared()).clamp(0., 1.);
            p.distance(x + v * t)
        };
        let mut gap = point(a, c, d).min(point(b, c, d))
            .min(point(c, a, b)).min(point(d, a, b));
        let u = b - a;
        let v = d - c;
        let n = u.cross(v);
        if n.length_squared() > 1e-16 {
            let m = n / n.length_squared();
            let s = (c - a).cross(v).dot(m);
            let t = (c - a).cross(u).dot(m);
            if (0.0..=1.).contains(&s) && (0.0..=1.).contains(&t) {
                gap = gap.min((a + s * u).distance(c + t * v));
            }
        }
        gap
    }

    fn check_segments(skin: impl Fn(usize, Vec3) -> Vec3, bind: &[[f32; 3]], scale: f32, bag: bool) {
        for (digit, root) in DIGITS.into_iter().enumerate() {
            let at = |i: usize| Vec3::from(bind[i]);
            let j = root + 2;
            // The 55-joint rig ends at the DIP. Include the terminal
            // segment along its skinned extension, not just three pivots.
            let tip = at(j) + (at(j) - at(j - 1)).normalize() * [0.020, 0.018, 0.019, 0.018, 0.016][digit];
            let path = [skin(root, at(root)), skin(root + 1, at(root + 1)), skin(j, at(j)), skin(j, tip)];
            let pad = digit_pad(digit);
            for (i, bone) in path.windows(2).enumerate() {
                if bag {
                    for sign in [-1., 1.] {
                        let handle = [
                            Vec3::new(-0.062, -0.068, sign * 0.075),
                            Vec3::new(-0.056, -0.015, sign * 0.04125),
                            Vec3::new(-0.025, 0.006, sign * 0.012),
                            Vec3::new(0.025, 0.006, sign * 0.012),
                            Vec3::new(0.056, -0.015, sign * 0.04125),
                            Vec3::new(0.062, -0.068, sign * 0.075),
                        ];
                        for (k, tube) in handle.windows(2).enumerate() {
                            let d = distance(bone[0], bone[1], tube[0], tube[1]);
                            // World positions near Market quantise to 0.24 mm.
                            assert!(d >= 0.0055 + pad * scale - 0.0005,
                                "digit {digit} link {i} vs loop {sign} span {k} at {scale}: {d}");
                        }
                    }
                } else {
                    let d = distance(bone[0], bone[1], -Vec3::Y, Vec3::Y);
                    assert!(d >= 0.0415 + pad * scale - 0.0005,
                        "digit {digit} link {i} vs sleeve at {scale}: {d}");
                }
            }
        }
    }

    fn with_runtime_models(mut lib: Library, root: &std::path::Path) -> Library {
        lib.install_runtime_models(root, crate::library::CookOptions {
            handheld_props: true, carry_grip: true, ..Default::default()
        });
        lib
    }

    fn check_contact(lib: Library, model: u32) {
        let bind = lib.meta.metahuman_actor.as_ref().and_then(|a| a.actor_bind(model))
            .unwrap_or(&lib.meta.motion.group_bind[0]);
        let mut tick = 0;
        for kind in [HeldPropKind::GroceryBag, HeldPropKind::CoffeeCup] {
            check_boundary(&lib, model, kind);
            let mut pool = LivePosePool::new(1);
            let slot = prop_slot(kind).unwrap();
            assert!(lib.meta.carry_grip[slot]);
            for i in 0..24 {
                let phase = i as f32 / 24.;
                let rot = Quat::from_rotation_y(phase * 6.) * Quat::from_rotation_z(0.07);
                let agent = GpuAgent {
                    model, pos: [2150., 3., -1761.], rot: rot.to_array(), scale: 0.9 + phase * 0.2,
                    anim: phase, clip_phase: phase, speed: if i < 8 { 1.3 } else { 0. },
                    clip: if i < 15 { crate::CLIP_IDLE } else { crate::CLIP_TALK },
                    color: 0x97ff_ffff, ..Default::default()
                };
                let rich = NpcRichState { held_prop: kind, ..Default::default() };
                let mut req = request(&agent);
                req.rich = (i % 2 != 0).then_some(&rich);
                let (frame, heroes) = pool.evaluate_with_attachment(
                    &lib, &[req], tick as f64 / 30., &[(1, HeldPropKind::Phone, 0), (3, kind, 2)], 16., |_, _| 3.,
                );
                tick += 1;
                let hero = &heroes[0];
                let hands = hero.live_hands();
                let prop = emit_with_grip(&lib, &agent, kind, Some(&hands), 3., hero.carry_origin).unwrap();
                assert_eq!(prop.model, lib.meta.handheld_prop_models[slot]);
                assert_eq!(prop.color, agent.color);
                assert_eq!(prop.scale, 1.);
                let item = Quat::from_array(prop.rot);
                assert!((item * Vec3::Y).distance(Vec3::Y) < 1e-5);
                // Reconstruct contact from the rows actually sent for skinning.
                let skin = |j: usize, p: Vec3| {
                    let p = p.extend(1.);
                    let rows = &frame.live_bones[j * 3..];
                    let body = Vec3::from_array(std::array::from_fn(|k| Vec4::from(rows[k]).dot(p)));
                    let delta = Vec3::from(agent.pos) - Vec3::from(prop.pos) + rot * (body * agent.scale);
                    item.inverse() * delta
                };
                let bag = kind == HeldPropKind::GroceryBag;
                check_segments(skin, bind, agent.scale, bag);
                let joint = |j: usize| skin(j, Vec3::from(bind[j]));
                let axis = if bag { Vec3::X } else { Vec3::Y };
                let projection = |p: Vec3| p - axis * p.dot(axis);
                let base = joint(J_R_FINGER2);
                let ray = projection(joint(J_R_FINGER2 + 1) - base);
                let error = if bag {
                    assert!(hands.right.fingers.y < -0.99);
                    assert!(joint(J_R_FINGER2 + 1).y < 0.);
                    assert!(joint(J_R_FINGER0 + 2).y > 0.);
                    projection(base - Vec3::new(0., 0.006, -0.012))
                } else {
                    assert!(hands.right.lateral.y > 0.99);
                    assert!(base.y.abs() < 0.027);
                    projection(base)
                };
                let t = (-error.dot(ray) / ray.length_squared()).clamp(0., 1.);
                let gap = (error + t * ray).length() - PAD * agent.scale;
                let radius = if bag { 0.0055 } else { 0.040 };
                assert!((gap - radius).abs() < 0.003, "{kind:?} step {i}: gap {gap}");
            }
        }
    }

    fn check_boundary(lib: &Library, model: u32, kind: HeldPropKind) {
        let mut pool = LivePosePool::new(1);
        let agent = GpuAgent {
            model, pos: [2150., 3., -1761.], scale: 1.,
            rot: (Quat::from_rotation_y(2.1) * Quat::from_rotation_z(0.07)).to_array(),
            speed: 1.3, anim: 0.25, clip: crate::CLIP_IDLE, ..Default::default()
        };
        let baked = emit_with_grip(lib, &agent, kind, None, 3., None).unwrap();
        let mut previous = None::<Vec3>;
        let mut initial = Vec3::ZERO;
        for step in 0..=40 {
            let mut req = request(&agent);
            req.dist_to_cam = 14. + step as f32 / 20.;
            let (_, heroes) = pool.evaluate_with_attachment(
                lib, &[req], step as f64 / 60., &[(3, kind, 2)], 16., |_, _| 3.,
            );
            let hero = &heroes[0];
            let hands = hero.live_hands();
            let item = emit_with_grip(lib, &agent, kind, Some(&hands), 3., hero.carry_origin).unwrap();
            let p = Vec3::from(item.pos);
            if let Some(prev) = previous {
                assert!(p.distance(prev) < 0.08, "discontinuous {kind:?} at step {step}");
            } else {
                initial = p;
            }
            previous = Some(p);
            assert!(Quat::from_array(item.rot).dot(Quat::from_array(baked.rot)).abs() > 0.99999);
            if step == 40 {
                assert!(p.distance(Vec3::from(baked.pos)) < 0.0005);
                assert!(p.distance(initial) > 0.01);
                let bind = lib.meta.metahuman_actor.as_ref().and_then(|a| a.actor_bind(model))
                    .unwrap_or(&lib.meta.motion.group_bind[0]);
                let joint = |j: usize| crate::rig::point(lib, &agent, j, bind[j].into()).unwrap();
                let fingers = (joint(J_R_FINGER2) - joint(J_R_HAND)).normalize();
                let lateral = joint(J_R_FINGER1) - joint(J_R_FINGER4);
                assert!(hands.right.fingers.dot(fingers) > 0.999);
                assert!(hands.right.palm_normal.dot(lateral.cross(fingers).normalize()) > 0.999);
            }
        }
    }

    #[test]
    fn carry_grip_follows_the_wrist_across_radius_and_crowded_slot_cutovers() {
        use crate::props::HandSocketWorld;
        let root = eo_data::DataPaths::discover().unwrap().repo_root;
        let mut lib = crowd(true);
        lib.install_props_with_grip(&root, true);
        let agent = GpuAgent {
            scale: 1., rot: Quat::from_rotation_y(1.3).to_array(),
            anim: 0.25, speed: 1.3, clip: crate::CLIP_IDLE, ..Default::default()
        };
        for kind in [HeldPropKind::CoffeeCup, HeldPropKind::GroceryBag] {
            let baked = emit_with_grip(&lib, &agent, kind, None, 0., None).unwrap();
            for edge in [16., 3.25] {
                let sample = |d: f32| {
                    let req = LiveHeroRequest { dist_to_cam: d, ..request(&agent) };
                    let competitor = LiveHeroRequest {
                        citizen_key: 102, agent_index: 4, dist_to_cam: edge, ..req
                    };
                    let requests = [req, competitor];
                    let count = if edge < 4. { 2 } else { 1 };
                    // Hold time and clip phase fixed. Move only through the
                    // camera boundary or the last available hero slot.
                    let (_, heroes) = LivePosePool::new(1).evaluate_with_attachment(
                        &lib, &requests[..count], 0., &[(3, kind, 2)], 16., |_, _| 0.,
                    );
                    let hero = &heroes[0];
                    let hands = hero.live_hands();
                    let item = emit_with_grip(
                        &lib, &agent, kind, Some(&hands), 0., hero.carry_origin,
                    ).unwrap();
                    assert!(Quat::from_array(item.rot).dot(Quat::from_array(baked.rot)).abs() > 0.99999);
                    (hands.right, Vec3::from(item.pos))
                };
                let basis = |h: HandSocketWorld| {
                    glam::Mat3::from_cols(h.fingers, h.palm_normal, h.lateral)
                };
                let (start, a) = sample(edge - 2.);
                let (end, b) = sample(edge);
                assert!(b.distance(Vec3::from(baked.pos)) < 0.0005);
                let grip = basis(start).transpose() * (a - start.wrist);
                let socket = basis(end).transpose() * (b - end.wrist);
                for step in 1..20 {
                    let t = step as f32 / 20.;
                    let (h, p) = sample(edge - 2. + 2. * t);
                    let local = basis(h).transpose() * (p - h.wrist);
                    // With this level, exact-frame walk the only nonlocal
                    // corrections are the 6 mm vertical loop bias and the
                    // sub-centimetre breathing/grounding shift.
                    let near = grip.lerp(socket, t * t * (3. - 2. * t));
                    assert!(local.distance(near) < 0.012,
                        "{kind:?} grip left the wrist at {edge} m, step {step}: {local:?} vs {near:?}");
                }
            }
        }
    }

    #[test]
    fn carry_grip_retained_carrier_tracks_crowd_churn_on_the_publication_clock() {
        let root = eo_data::DataPaths::discover().unwrap().repo_root;
        let lib = with_runtime_models(crowd(true), &root);
        let agent = GpuAgent {
            scale: 1., rot: Quat::IDENTITY.to_array(), speed: 1.3, anim: 0.25,
            clip: crate::CLIP_IDLE, ..Default::default()
        };
        for kind in [HeldPropKind::CoffeeCup, HeldPropKind::GroceryBag] {
            let baked = Vec3::from(emit_with_grip(&lib, &agent, kind, None, 0., None).unwrap().pos);
            let mut pool = LivePosePool::new(1);
            let mut sample = |citizen_key: u64, crowded: bool, time: f64| {
                let carrier = LiveHeroRequest { citizen_key, dist_to_cam: 3.24, ..request(&agent) };
                let competitor = LiveHeroRequest {
                    citizen_key: 900, agent_index: 4, dist_to_cam: 3.25, ..carrier
                };
                let requests = [carrier, competitor];
                let count = if crowded { 2 } else { 1 };
                let (_, heroes) = pool.evaluate_with_attachment(
                    &lib, &requests[..count], time, &[(3, kind, 2)], 16., |_, _| 0.,
                );
                let hero = &heroes[0];
                assert_eq!(hero.instance.mesh_slice[3], 3);
                let item = emit_with_grip(
                    &lib, &agent, kind, Some(&hero.live_hands()), 0., hero.carry_origin,
                ).unwrap();
                (hero.right_hand, Vec3::from(item.pos))
            };
            let mut last = sample(101, true, 0.);
            assert!(last.1.distance(baked) < 0.001);
            for (start, crowded) in [(0., false), (0.4, true)] {
                for i in 0..=24 {
                    let next = sample(101, crowded, start + i as f64 / 60.);
                    // The first sample repeats the prior timestamp with
                    // the other request added or removed.
                    let max_step = match i { 0 => 0.001, 1 => 0.025, _ => 0.16 };
                    assert!(last.0.wrist.distance(next.0.wrist) < max_step);
                    assert!(last.1.distance(next.1) < max_step);
                    assert!(last.0.fingers.dot(next.0.fingers) > 0.95);
                    assert!(last.0.palm_normal.dot(next.0.palm_normal) > 0.95);
                    last = next;
                }
                if crowded {
                    assert!(last.1.distance(baked) < 0.001);
                } else {
                    assert!(last.1.distance(baked) > 0.01);
                }
            }

            // The same instance index now belongs to a different citizen.
            // It must start fully live, with no inherited fade or arm pose.
            assert!(sample(202, false, 0.81).1.distance(baked) > 0.01);
            assert!(sample(101, true, 0.82).1.distance(baked) < 0.001);

            // A capture jump or rewind discards stale grip state. For a
            // continuous interval one coalesced publication reaches the
            // same pose as four short publications at the same final time.
            assert!(sample(101, false, 4.).1.distance(baked) > 0.01);
            assert!(sample(101, true, 1.).1.distance(baked) < 0.001);
            let coarse = sample(101, false, 1.16);
            assert!(sample(101, true, 1.).1.distance(baked) < 0.001);
            for i in 1..=4 {
                last = sample(101, false, 1. + i as f64 * 0.04);
            }
            assert!(last.1.distance(coarse.1) < 0.001);
            assert!(last.0.wrist.distance(coarse.0.wrist) < 0.001);
            assert!(last.0.fingers.dot(coarse.0.fingers) > 0.999);
            assert!(last.0.palm_normal.dot(coarse.0.palm_normal) > 0.999);
        }
    }

    #[test]
    fn carry_grip_publishes_the_admitted_arm_before_a_pickup_swap_or_release() {
        let root = eo_data::DataPaths::discover().unwrap().repo_root;
        let mut lib = crowd(true);
        lib.install_props_with_grip(&root, true);
        let agent = GpuAgent {
            scale: 1., rot: Quat::IDENTITY.to_array(),
            clip: crate::CLIP_IDLE, ..Default::default()
        };
        for dist_to_cam in [15., 15.5, 16.] {
            let mut pool = LivePosePool::new(1);
            let req = LiveHeroRequest { dist_to_cam, ..request(&agent) };
            let mut previous = None::<crate::props::HandSocketWorld>;
            let sequence = [
                None, Some(HeldPropKind::GroceryBag), Some(HeldPropKind::CoffeeCup),
                None, Some(HeldPropKind::GroceryBag), None,
            ];
            for (k, kind) in sequence.into_iter().enumerate() {
                let held: Vec<_> = kind.into_iter().map(|p| (3, p, 2)).collect();
                for i in 0..18 {
                    let (_, heroes) = pool.evaluate_with_attachment(
                        &lib, &[req], (18 * k + i) as f64 / 60., &held, 16., |_, _| 0.,
                    );
                    let hero = &heroes[0];
                    let h = hero.right_hand;
                    assert_eq!(hero.carry_origin.map(|g| g.kind), kind);
                    if let Some(last) = previous {
                        assert!(last.wrist.distance(h.wrist) < if i == 0 { 0.005 } else { 0.16 });
                        assert!(last.fingers.dot(h.fingers) > if i == 0 { 0.999 } else { 0.84 });
                        assert!(last.palm_normal.dot(h.palm_normal) > if i == 0 { 0.999 } else { 0.84 });
                    }
                    if let Some(kind) = kind {
                        let item = emit_with_grip(
                            &lib, &agent, kind, Some(&hero.live_hands()), 0., hero.carry_origin,
                        ).unwrap();
                        assert!(h.wrist.distance(Vec3::from(item.pos)) < 0.14);
                    }
                    previous = Some(h);
                }
            }
        }
    }

    #[test]
    fn carry_grip_pickup_swap_and_release_follow_the_previous_right_arm() {
        let root = eo_data::DataPaths::discover().unwrap().repo_root;
        let mut lib = crowd(true);
        lib.install_props_with_grip(&root, true);
        let agent = GpuAgent {
            rot: Quat::IDENTITY.to_array(), scale: 1., clip: crate::CLIP_IDLE,
            ..Default::default()
        };
        let mut pool = LivePosePool::new(1);
        let mut previous = None::<crate::props::HandSocketWorld>;
        for (k, kind) in [None, Some(HeldPropKind::GroceryBag), Some(HeldPropKind::CoffeeCup), None]
            .into_iter().enumerate()
        {
            let held: Vec<_> = kind.into_iter().map(|p| (3, p, 2)).collect();
            let start = previous;
            for i in 0..18 {
                let t = (18 * k + i) as f64 / 60.;
                let (_, heroes) = pool.evaluate_with_attachment(
                    &lib, &[request(&agent)], t, &held, 16., |_, _| 0.,
                );
                let h = heroes[0].right_hand;
                assert_eq!(heroes[0].carry_origin.map(|g| g.kind), kind);
                if let Some(p) = previous {
                    assert!(p.wrist.distance(h.wrist) < if i == 0 { 0.005 } else { 0.16 });
                    assert!(p.fingers.dot(h.fingers) > if i == 0 { 0.999 } else { 0.84 });
                    assert!(p.palm_normal.dot(h.palm_normal) > if i == 0 { 0.999 } else { 0.84 });
                }
                previous = Some(h);
            }
            if let Some(h) = start {
                assert!(h.wrist.distance(previous.unwrap().wrist) > 0.01);
            }
        }
    }

    #[test]
    fn carry_grip_cold_and_hum1_restore_the_same_corridor_props_and_dog() {
        use crate::library::{CookOptions, read_hum1_cache, write_hum1_cache};
        let root = eo_data::DataPaths::discover().unwrap().repo_root;
        let file = std::env::temp_dir().join(format!("eo-carry-{}.hum1", std::process::id()));
        let source = crowd(true);
        write_hum1_cache(&file, &source).unwrap();
        let restored = read_hum1_cache(&file).unwrap();
        std::fs::remove_file(file).unwrap();
        for enabled in [true, false] {
            let opts = CookOptions { corridor_life: true, carry_grip: enabled, ..Default::default() };
            let mut cold = source.clone();
            let mut warm = restored.clone();
            cold.install_runtime_models(&root, opts);
            warm.install_runtime_models(&root, opts);
            assert_eq!(warm.meta.handheld_prop_models, cold.meta.handheld_prop_models);
            assert_eq!(warm.meta.model_names, cold.meta.model_names);
            assert_eq!(warm.meta.carry_grip, cold.meta.carry_grip);
            assert!(warm.meta.dog_model.is_some() && warm.meta.leash_model.is_some());
            assert!(warm.creature(crate::creatures::BULLDOG.name).is_some());
            for kind in [HeldPropKind::CoffeeCup, HeldPropKind::GroceryBag] {
                let slot = prop_slot(kind).unwrap();
                assert_eq!(warm.meta.carry_grip[slot], enabled);
                let id = warm.meta.handheld_prop_models[slot] as usize;
                assert_eq!(warm.meta.model_names[id], crate::props::prop_model_name(kind));
                if enabled {
                    let mesh = warm.meshes[warm.models[id].meshes[0] as usize];
                    let (body, verified) = crate::props::load_prop_with_uv(&root, kind, true);
                    assert!(verified);
                    assert!(body.vertices.iter().any(|v| v.uv != [0; 2]));
                    let name = crate::props::prop_glb_name(kind).unwrap();
                    let path = root.join("public/assets/props/handheld").join(name);
                    let bytes = crate::props::read_verified_glb(&path).unwrap();
                    let source = gltf::Gltf::from_slice(&bytes).unwrap();
                    let mut charts = vec![];
                    for part in source.meshes() {
                        for prim in part.primitives() {
                            let reader = prim.reader(|_| source.blob.as_deref());
                            for uv in reader.read_tex_coords(0).unwrap().into_f32() {
                                assert!(uv.into_iter().all(|u| u.is_finite() && (0.0..=1.).contains(&u)));
                                charts.push(uv.map(|u| (u * 65535.).round() as u16));
                            }
                        }
                    }
                    assert_eq!(charts.len(), body.vertices.len());
                    let start = mesh.base_vertex as usize;
                    let vertices = &warm.vertices[start..start + charts.len()];
                    for ((source, v), uv) in body.vertices.iter().zip(vertices).zip(charts) {
                        assert_eq!(source.uv, v.uv);
                        assert_eq!(uv, v.uv);
                        assert_eq!(source.normal, v.normal);
                    }
                    let first = mesh.first_index as usize;
                    let indices = &warm.indices[first..first + mesh.index_count as usize];
                    assert_eq!(indices.len(), body.triangles as usize * 3);
                    for tri in indices.chunks_exact(3) {
                        let uv = |i: usize| vertices[tri[i] as usize].uv.map(i64::from);
                        let [u, v] = uv(0);
                        let [a, b] = uv(1);
                        let [c, d] = uv(2);
                        assert_ne!((a - u) * (d - v) - (b - v) * (c - u), 0, "{kind:?} {tri:?}");
                    }
                }
            }
        }
        let mut fallback = crate::props::procedural_prop_body(HeldPropKind::GroceryBag);
        let positions: Vec<_> = fallback.vertices.iter().map(|v| v.pos).collect();
        assert!(!crate::props::seat_groceries(&mut fallback));
        assert!(positions.iter().copied().eq(fallback.vertices.iter().map(|v| v.pos)));
    }

    #[test]
    fn carry_grip_keeps_unverified_cups_and_bags_on_ordinary_sockets() {
        use crate::props::{load_prop_with_uv, measured_sleeve};
        let repo = eo_data::DataPaths::discover().unwrap().repo_root;
        let nonce = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
        let root = std::env::temp_dir().join(format!("eo-carry-refused-{}-{nonce}", std::process::id()));
        std::fs::create_dir(&root).unwrap();
        let dir = root.join("public/assets/props/handheld");
        std::fs::create_dir_all(&dir).unwrap();
        // The cup is missing on the first pass and digest-mismatched on
        // the second. No bag file is present for either pass.
        for refused in [false, true] {
            if refused {
                let source = repo.join("public/assets/props/handheld");
                let name = "coffee-cup.provenance.json";
                std::fs::copy(source.join(name), dir.join(name)).unwrap();
                let mut bytes = std::fs::read(source.join("coffee-cup.glb")).unwrap();
                bytes[0] ^= 1;
                std::fs::write(dir.join("coffee-cup.glb"), bytes).unwrap();
            }
            let lib = with_runtime_models(crowd(true), &root);
            assert!(lib.meta.carry_grip_requested);
            let (cup, verified) = load_prop_with_uv(&root, HeldPropKind::CoffeeCup, true);
            assert!(!verified && !measured_sleeve(&cup));
            check_ordinary_sockets(&lib, 0);
        }
        std::fs::remove_dir_all(root).unwrap();
    }

    fn check_ordinary_sockets(lib: &Library, model: u32) {
        let agent = GpuAgent {
            model, scale: 1., rot: Quat::IDENTITY.to_array(), clip: crate::CLIP_IDLE, ..Default::default()
        };
        for kind in [HeldPropKind::GroceryBag, HeldPropKind::CoffeeCup] {
            let slot = prop_slot(kind).unwrap();
            assert!(!lib.meta.carry_grip[slot]);
            let (_, heroes) = LivePosePool::new(1).evaluate_with_attachment(
                lib, &[request(&agent)], 0., &[(3, kind, 0)], 16., |_, _| 0.,
            );
            let hero = &heroes[0];
            assert!(hero.carry_origin.is_none());
            let hands = hero.live_hands();
            for live in [Some(&hands), None] {
                let prop = emit_with_grip(lib, &agent, kind, live, 0., hero.carry_origin).unwrap();
                assert_eq!(prop.model, lib.meta.handheld_prop_models[slot]);
                assert!(Vec3::from(prop.pos).is_finite());
            }
        }
    }

    #[test]
    fn carry_grip_tracks_emission_through_walk_idle_and_talk() {
        for fitted in [false, true] {
            let root = eo_data::DataPaths::discover().unwrap().repo_root;
            check_contact(with_runtime_models(crowd(fitted), &root), 0);
        }
    }


    // A registered prop consists of small convex pieces (each capped tube,
    // carton, fruit, etc.) and open sheets (the bag walls and leaf blades).
    // Derive the planes from the registered triangles, after any seating
    // of the groceries. Shared-position edges reconnect UV seams but keep
    // touching pieces with separate cap fans apart.
    type ClearanceTriangle = [Vec3; 3];

    fn triangle_bounds(tri: ClearanceTriangle) -> (Vec3, Vec3) {
        (tri[0].min(tri[1]).min(tri[2]), tri[0].max(tri[1]).max(tri[2]))
    }

    fn overlap(a: (Vec3, Vec3), b: (Vec3, Vec3)) -> bool {
        a.0.cmple(b.1).all() && b.0.cmple(a.1).all()
    }

    struct ClearancePiece {
        bounds: (Vec3, Vec3),
        planes: Vec<(Vec3, f32)>,
        faces: Vec<ClearanceTriangle>,
    }

    fn clearance_pieces(lib: &Library, kind: HeldPropKind) -> Vec<ClearancePiece> {
        use std::collections::BTreeMap;
        let model = lib.meta.handheld_prop_models[prop_slot(kind).unwrap()];
        let mesh = lib.meshes[lib.models[model as usize].meshes[0] as usize];
        assert_eq!(mesh.glass_count, 0);
        let mut faces = Vec::new();
        let mut edges = BTreeMap::<_, Vec<usize>>::new();
        for tri in lib.indices[mesh.first_index as usize..][..mesh.index_count as usize].chunks_exact(3) {
            let vertices: [_; 3] = std::array::from_fn(|k| &lib.vertices[mesh.base_vertex as usize + tri[k] as usize]);
            let positions = vertices.map(|v| Vec3::from(v.pos));
            let corners = positions.map(|p| (p * 100_000.).round().as_ivec3().to_array());
            if corners[0] == corners[1] || corners[1] == corners[2] || corners[2] == corners[0] {
                continue;
            }
            assert!((positions[1] - positions[0]).cross(positions[2] - positions[0]).length_squared() > 0.);
            let material = vertices[0].tag & 0xffff;
            assert!(vertices.iter().all(|v| v.tag & 0xffff == material));
            for k in 0..3 {
                let mut edge = [corners[k], corners[(k + 1) % 3]];
                edge.sort_unstable();
                edges.entry((material, edge)).or_default().push(faces.len());
            }
            faces.push(positions);
        }

        let mut adjacent = vec![Vec::new(); faces.len()];
        for incident in edges.values() {
            if let [a, b] = incident.as_slice() {
                adjacent[*a].push(*b);
                adjacent[*b].push(*a);
            }
        }
        let mut components = Vec::<Vec<ClearanceTriangle>>::new();
        let mut group = vec![usize::MAX; faces.len()];
        for i in 0..faces.len() {
            if group[i] != usize::MAX {
                continue;
            }
            let id = components.len();
            let mut triangles = Vec::new();
            let mut pending = vec![i];
            group[i] = id;
            while let Some(face) = pending.pop() {
                triangles.push(faces[face]);
                for &next in &adjacent[face] {
                    if group[next] == usize::MAX {
                        pending.push(next);
                        group[next] = id;
                    }
                }
            }
            components.push(triangles);
        }
        let mut closed = vec![true; components.len()];
        for incident in edges.values() {
            for &face in incident {
                let id = group[face];
                if incident.iter().filter(|&&f| group[f] == id).count() != 2 {
                    closed[id] = false;
                }
            }
        }

        let mut pieces = Vec::new();
        for (triangles, closed) in components.into_iter().zip(closed) {
            let (lo, hi) = triangles.iter().map(|&t| triangle_bounds(t))
                .fold((Vec3::splat(f32::INFINITY), Vec3::splat(f32::NEG_INFINITY)),
                    |(lo, hi), (a, b)| (lo.min(a), hi.max(b)));
            if !closed && kind == HeldPropKind::GroceryBag {
                // Paper walls and leaf sheets have no closed interior.
                // Test crossings of their actual surfaces, including the
                // open bag rim, without filling the mouth with phantom food.
                pieces.push(ClearancePiece { bounds: (lo, hi), planes: Vec::new(), faces: triangles });
                continue;
            }

            let center = (lo + hi) * 0.5;
            let mut planes: Vec<(Vec3, f32)> = Vec::new();
            for [a, b, c] in triangles.iter().copied() {
                let mut normal = (b - a).cross(c - a).normalize();
                if normal.dot(center - a) < 0. {
                    normal = -normal;
                }
                let offset = normal.dot(a);
                // Every component used as a solid must be convex. A new
                // concave asset needs a different clearance representation.
                assert!(triangles.iter().flatten().all(|&p| normal.dot(p) >= offset - 0.00005),
                    "non-convex clearance piece in {kind:?} at {center:?}");
                if !planes.iter().any(|&(n, d)| n.dot(normal) > 0.99999 && (d - offset).abs() < 0.00001) {
                    planes.push((normal, offset));
                }
            }
            if !closed {
                // The open-ended coffee sleeve and its ribs enclose the
                // solid cup. Close them at their measured axial ends.
                planes.extend([(Vec3::Y, lo.y), (-Vec3::Y, -hi.y)]);
            }
            pieces.push(ClearancePiece { bounds: (lo, hi), planes, faces: triangles });
        }
        assert!(pieces.iter().any(|p| !p.planes.is_empty()));
        if kind == HeldPropKind::GroceryBag {
            assert!(pieces.iter().any(|p| !p.planes.is_empty() && p.bounds.1.y > -0.04),
                "cooked contents or carry handles missing");
            assert!(pieces.iter().any(|p| p.planes.is_empty() && !p.faces.is_empty()), "open bag walls missing");
        }
        pieces
    }

    // Clip the full skinned triangle to inward half-spaces. Unlike a
    // vertex or centroid probe, this catches a large triangle that passes
    // through a small solid even when every original corner is outside.
    fn clip_clearance_triangle(
        tri: ClearanceTriangle, planes: &[(Vec3, f32)], inset: f32,
    ) -> Vec<Vec3> {
        let mut polygon = tri.to_vec();
        let mut clipped = Vec::new();
        for &(normal, offset) in planes {
            clipped.clear();
            let Some(&last) = polygon.last() else { break };
            let mut previous = last;
            let mut distance = normal.dot(last) - offset - inset;
            for &current in &polygon {
                let next = normal.dot(current) - offset - inset;
                if (distance >= 0.) != (next >= 0.) {
                    clipped.push(previous.lerp(current, distance / (distance - next)));
                }
                if next >= 0. {
                    clipped.push(current);
                }
                previous = current;
                distance = next;
            }
            std::mem::swap(&mut polygon, &mut clipped);
        }
        polygon
    }


    const CLEARANCE_TOLERANCE: f32 = 0.002;

    fn solid_crossing(tri: ClearanceTriangle, piece: &ClearancePiece) -> bool {
        overlap(triangle_bounds(tri), piece.bounds)
            && !piece.planes.iter().any(|&(n, d)| tri.iter().all(|p| n.dot(*p) < d + CLEARANCE_TOLERANCE))
            && !clip_clearance_triangle(tri, &piece.planes, CLEARANCE_TOLERANCE).is_empty()
    }

    type ProbeFace = ([usize; 3], usize, ClearanceTriangle);
    type Weld = [i32; 3];

    fn weld(p: Vec3) -> Weld {
        (p * 100_000.).round().as_ivec3().to_array()
    }

    struct ClearanceSheet {
        bounds: (Vec3, Vec3),
        normal: Vec3,
        offset: f32,
        sides: Vec<(Vec3, f32)>,
    }

    fn clearance_sheets(pieces: &[ClearancePiece]) -> Vec<ClearanceSheet> {
        use std::collections::BTreeMap;
        let mut sheets = Vec::new();
        for piece in pieces.iter().filter(|p| p.planes.is_empty()) {
            let mut groups: Vec<(Vec3, f32, Vec<ClearanceTriangle>)> = Vec::new();
            for &[a, b, c] in &piece.faces {
                let face = [a, b, c];
                let n = (b - a).cross(c - a).normalize();
                let d = n.dot(a);
                if let Some((_, _, faces)) = groups.iter_mut().find(|(m, e, _)| {
                    (m.dot(n) > 0.99999 && (*e - d).abs() < 0.00001)
                        || (m.dot(n) < -0.99999 && (*e + d).abs() < 0.00001)
                }) {
                    faces.push(face);
                } else {
                    groups.push((n, d, vec![face]));
                }
            }
            // Merge the triangles of each convex paper panel. Its
            // internal diagonal should never hide a crossing.
            for (normal, offset, faces) in groups {
                let mut edges = BTreeMap::<[Weld; 2], (Vec3, Vec3, usize)>::new();
                let center = faces.iter().flatten().copied().sum::<Vec3>() / (3 * faces.len()) as f32;
                for face in &faces {
                    for k in 0..3 {
                        let (a, b) = (face[k], face[(k + 1) % 3]);
                        let mut key = [weld(a), weld(b)];
                        key.sort_unstable();
                        edges.entry(key).or_insert((a, b, 0)).2 += 1;
                    }
                }
                let mut sides = Vec::new();
                for (a, b, count) in edges.into_values() {
                    if count == 2 {
                        continue;
                    }
                    assert_eq!(count, 1, "non-manifold paper panel");
                    let mut n = normal.cross(b - a).normalize();
                    if n.dot(center - a) < 0. {
                        n = -n;
                    }
                    let d = n.dot(a);
                    assert!(faces.iter().flatten().all(|&p| n.dot(p) >= d - 0.00005),
                        "non-convex paper panel");
                    sides.push((n, d));
                }
                let bounds = faces.iter().map(|&t| triangle_bounds(t))
                    .fold((Vec3::splat(f32::INFINITY), Vec3::splat(f32::NEG_INFINITY)),
                        |(lo, hi), (a, b)| (lo.min(a), hi.max(b)));
                sheets.push(ClearanceSheet { bounds, normal, offset, sides });
            }
        }
        sheets
    }

    fn segment_in_sheet(a: Vec3, b: Vec3, sides: &[(Vec3, f32)]) -> bool {
        let (mut lo, mut hi) = (0.0_f32, 1.0_f32);
        for &(n, d) in sides {
            let (start, end) = (n.dot(a) - d, n.dot(b) - d);
            if start < 0. && end < 0. {
                return false;
            }
            if (start < 0.) != (end < 0.) {
                let t = start / (start - end);
                if start < 0. { lo = lo.max(t); } else { hi = hi.min(t); }
            }
        }
        lo <= hi
    }

    fn sheet_crossings(
        sheet: &ClearanceSheet, faces: &[ProbeFace],
    ) -> (usize, [Option<[usize; 3]>; 2]) {
        use std::collections::BTreeMap;
        let pad = Vec3::splat(2. * CLEARANCE_TOLERANCE);
        let bounds = (sheet.bounds.0 - pad, sheet.bounds.1 + pad);
        let mut raw = 0;
        let mut candidates = Vec::new();
        let mut edges = BTreeMap::<[Weld; 2], Vec<usize>>::new();
        for &(ids, part, tri) in faces {
            if !overlap(bounds, triangle_bounds(tri)) {
                continue;
            }
            let polygon = clip_clearance_triangle(tri, &sheet.sides, 0.);
            if polygon.is_empty() {
                continue;
            }
            let (lo, hi) = polygon.iter().map(|&p| sheet.normal.dot(p) - sheet.offset)
                .fold((f32::INFINITY, f32::NEG_INFINITY), |(lo, hi), d| (lo.min(d), hi.max(d)));
            let crossing = lo <= 0. && hi >= 0.;
            raw += usize::from(crossing);
            let i = candidates.len();
            candidates.push((ids, part, lo, hi, crossing));
            for k in 0..3 {
                let (a, b) = (tri[k], tri[(k + 1) % 3]);
                if segment_in_sheet(a, b, &sheet.sides) {
                    let mut key = [weld(a), weld(b)];
                    key.sort_unstable();
                    if key[0] != key[1] {
                        edges.entry(key).or_default().push(i);
                    }
                }
            }
        }
        let mut adjacent = vec![Vec::new(); candidates.len()];
        for incident in edges.into_values() {
            for pair in incident.windows(2) {
                adjacent[pair[0]].push(pair[1]);
                adjacent[pair[1]].push(pair[0]);
            }
        }
        let mut seen = vec![false; candidates.len()];
        let mut hit = [None; 2];
        for i in 0..candidates.len() {
            if seen[i] { continue; }
            seen[i] = true;
            let mut pending = vec![i];
            let (mut lo, mut hi, mut crosses) = (f32::INFINITY, f32::NEG_INFINITY, false);
            let mut parts = [None; 2];
            while let Some(j) = pending.pop() {
                let (ids, part, a, b, crossing) = candidates[j];
                lo = lo.min(a);
                hi = hi.max(b);
                crosses |= crossing;
                if crossing || parts[part].is_none() { parts[part] = Some(ids); }
                for &next in &adjacent[j] {
                    if !seen[next] {
                        seen[next] = true;
                        pending.push(next);
                    }
                }
            }
            // Connected faces can cross the paper beyond tolerance even
            // when none of the individual faces spans both signed depths.
            if crosses && lo < -CLEARANCE_TOLERANCE && hi > CLEARANCE_TOLERANCE {
                for part in 0..2 { hit[part] = hit[part].or(parts[part]); }
            }
        }
        (raw, hit)
    }

    #[test]
    fn carry_grip_fitted_actor_swap_clearance_on_published_rows_sheet_strip() {
        let sheet = ClearanceSheet {
            bounds: (Vec3::new(-0.03, 0., -0.03), Vec3::new(0.03, 0., 0.03)),
            normal: Vec3::Y, offset: 0.,
            sides: vec![(Vec3::X, -0.03), (-Vec3::X, -0.03), (Vec3::Z, -0.03), (-Vec3::Z, -0.03)],
        };
        let mut faces = Vec::new();
        let rows = [-0.005, -0.001, 0.001, 0.005];
        for i in 0..3 {
            let x = (i as f32 - 1.5) * 0.01;
            let a = Vec3::new(x, rows[i], -0.01);
            let b = Vec3::new(x, rows[i], 0.01);
            let c = Vec3::new(x + 0.01, rows[i + 1], -0.01);
            let d = Vec3::new(x + 0.01, rows[i + 1], 0.01);
            faces.extend([([2 * i, 2 * i + 1, 2 * i + 2], 0, [a, b, c]),
                ([2 * i + 1, 2 * i + 3, 2 * i + 2], 0, [b, d, c])]);
        }
        assert!(faces.iter().all(|(_, _, tri)| {
            !tri.iter().any(|p| p.y < -CLEARANCE_TOLERANCE)
                || !tri.iter().any(|p| p.y > CLEARANCE_TOLERANCE)
        }));
        let (raw, hit) = sheet_crossings(&sheet, &faces);
        assert!(raw > 0 && hit[0].is_some());
        let (raw, hit) = sheet_crossings(&sheet, &faces[2..4]);
        assert!(raw > 0 && hit[0].is_none(), "single shallow crossing stays below tolerance");
    }

    fn point_segment_gap(p: Vec3, a: Vec3, b: Vec3) -> f32 {
        let ab = b - a;
        let t = ((p - a).dot(ab) / ab.length_squared()).clamp(0., 1.);
        p.distance(a + t * ab)
    }

    fn point_in_face(p: Vec3, face: ClearanceTriangle, normal: Vec3) -> bool {
        (0..3).all(|k| normal.dot((face[(k + 1) % 3] - face[k]).cross(p - face[k])) >= -1e-9)
    }

    fn point_face_gap(p: Vec3, face: ClearanceTriangle, n: Vec3) -> f32 {
        let d = n.dot(p - face[0]);
        if point_in_face(p - d * n, face, n) { return d.abs(); }
        (0..3).map(|k| point_segment_gap(p, face[k], face[(k + 1) % 3])).fold(f32::INFINITY, f32::min)
    }

    fn face_gap(a: ClearanceTriangle, b: ClearanceTriangle) -> f32 {
        let unit = |t: ClearanceTriangle| (t[1] - t[0]).cross(t[2] - t[0]).normalize();
        let (na, nb) = (unit(a), unit(b));
        let edge_hits = |edges: ClearanceTriangle, face: ClearanceTriangle, n: Vec3| {
            (0..3).any(|k| {
                let (a, b) = (edges[k], edges[(k + 1) % 3]);
                let (da, db) = (n.dot(a - face[0]), n.dot(b - face[0]));
                (da < 0.) != (db < 0.) && point_in_face(a.lerp(b, da / (da - db)), face, n)
            })
        };
        if edge_hits(a, b, nb) || edge_hits(b, a, na) { return 0.; }
        let mut gap = a.iter().map(|&p| point_face_gap(p, b, nb))
            .chain(b.iter().map(|&p| point_face_gap(p, a, na))).fold(f32::INFINITY, f32::min);
        for i in 0..3 {
            for j in 0..3 {
                gap = gap.min(distance(a[i], a[(i + 1) % 3], b[j], b[(j + 1) % 3]));
            }
        }
        gap
    }

    type ContactFace = (ClearanceTriangle, (Vec3, Vec3));

    fn contact_surfaces(pieces: &[ClearancePiece], kind: HeldPropKind) -> Vec<Vec<ContactFace>> {
        let mut contacts = vec![Vec::new(); if kind == HeldPropKind::CoffeeCup { 1 } else { 2 }];
        for piece in pieces {
            let (lo, hi) = piece.bounds;
            // Identify the sleeve/ribs and two distinct paper loops of the
            // matching verified props. The distance uses registered faces.
            let slot = if kind == HeldPropKind::CoffeeCup {
                (lo.y >= -0.027 && hi.y <= 0.029).then_some(0)
            } else {
                (lo.y >= -0.075 && hi.y <= 0.013 && (hi - lo).max_element() < 0.075
                    && (lo.z > 0. || hi.z < 0.)).then_some(usize::from(lo.z > 0.))
            };
            if let Some(slot) = slot {
                contacts[slot].extend(piece.faces.iter().map(|&t| (t, triangle_bounds(t))));
            }
        }
        assert!(contacts.iter().all(|c| !c.is_empty()), "missing grip contact geometry for {kind:?}");
        contacts
    }

    fn closest_hand_gap(hand: &[ClearanceTriangle], contact: &[ContactFace]) -> f32 {
        let mut closest = f32::INFINITY;
        for &tri in hand {
            let (a, b) = triangle_bounds(tri);
            if (tri[1] - tri[0]).cross(tri[2] - tri[0]).length_squared() <= 1e-18 { continue; }
            for &(surface, (c, d)) in contact {
                let lower = (a - d).max(c - b).max(Vec3::ZERO);
                if lower.length_squared() < closest * closest {
                    closest = closest.min(face_gap(tri, surface));
                }
            }
        }
        closest
    }

    fn clearance_morph_position(lib: &Library, vertex: usize, weights: &[f32], flags: u32) -> Vec3 {
        let mut p = Vec3::from(lib.vertices[vertex].pos);
        if flags & crate::HERO_FLAG_MORPHS == 0 { return p; }
        let morph = lib.hero_extra[vertex].morph_vertex;
        if morph == u32::MAX { return p; }
        let header = lib.morph_headers[morph as usize];
        let weight = |i: usize| if i < crate::HERO_MORPH_COUNT { weights[i] } else { 0. };
        for &delta in &lib.morph_deltas[header.delta_offset as usize..][..header.delta_count as usize] {
            let (shape, dp, _) = crate::morphs::unpack_morph_delta(delta);
            let w = if shape < 0x8000 {
                weight(shape as usize)
            } else {
                let a = ((shape >> 8) & 0x7f) as usize;
                let b = (shape & 0xff) as usize;
                let wa = weight(a).clamp(0., 1.);
                if a == b { 4. * wa * (1. - wa) } else { wa * weight(b).clamp(0., 1.) }
            };
            if w.abs() > 1e-4 { p += w * dp; }
        }
        p
    }



    fn fitted_clearance_actor() -> Option<(Library, u32)> {
        let Some(dir) = std::env::var_os("EO_METAHUMAN_FIT") else {
            eprintln!("skipping optional fitted actor clearance");
            return None;
        };
        let source = std::env::var_os("EO_METAHUMAN_ACTOR").unwrap();
        let repo = eo_data::DataPaths::discover().unwrap().repo_root;
        let lib = with_runtime_models(crowd(true), &repo)
            .with_metahuman_fit(source.as_ref(), dir.as_ref()).unwrap();
        let model = lib.meta.metahuman_actor.as_ref().unwrap().models[0];
        Some((lib, model))
    }

    struct CarryItemGeometry {
        pieces: Vec<ClearancePiece>,
        contacts: Vec<Vec<ContactFace>>,
        sheets: Vec<ClearanceSheet>,
        bounds: (Vec3, Vec3),
    }

    impl CarryItemGeometry {
        fn new(lib: &Library, kind: HeldPropKind) -> Self {
            assert!(lib.meta.carry_grip[prop_slot(kind).unwrap()]);
            let pieces = clearance_pieces(lib, kind);
            let contacts = contact_surfaces(&pieces, kind);
            let sheets = clearance_sheets(&pieces);
            let (lo, hi) = pieces.iter().map(|p| p.bounds)
                .fold((Vec3::splat(f32::INFINITY), Vec3::splat(f32::NEG_INFINITY)),
                    |(lo, hi), (a, b)| (lo.min(a), hi.max(b)));
            let pad = Vec3::splat(2. * CLEARANCE_TOLERANCE);
            Self { pieces, contacts, sheets, bounds: (lo - pad, hi + pad) }
        }
    }

    struct CarrySkinGeometry {
        mesh: GpuMesh,
        triangles: Vec<([usize; 3], usize, bool, bool)>,
        indices: Vec<usize>,
        skinned: Vec<Vec3>,
    }

    struct CarrySkinProbe {
        hit: [Option<[usize; 3]>; 2],
        raw: usize,
        gaps: Vec<f32>,
        finger_gaps: Vec<f32>,
    }

    impl CarrySkinGeometry {
        fn new(lib: &Library, model: u32) -> Self {
            let mesh = lib.meshes[lib.models[model as usize].meshes[0] as usize];
            let at_least_half = |v: &crate::AgentVertex, first: usize| {
                v.joints.into_iter().zip(v.weights)
                    .filter(|(j, _)| (first..=J_R_FINGER4 + 2).contains(&(*j as usize)))
                    .map(|(_, w)| u32::from(w)).sum::<u32>() >= 128
            };
            let base = mesh.base_vertex as usize;
            let vertex = |i: usize| &lib.vertices[base + i];
            let role = |i: usize| {
                let extra = u32::from(lib.hero_extra[base + i].attrs[3] & 15);
                if extra != 0 { extra } else { crate::vertex_role(vertex(i).tag) }
            };
            let mut triangles = Vec::new();
            let mut indices = Vec::new();
            for tri in lib.indices[mesh.first_index as usize..][..mesh.index_count as usize].chunks_exact(3) {
                let ids: [usize; 3] = std::array::from_fn(|k| tri[k] as usize);
                if !ids.iter().all(|&i| matches!(role(i), crate::M_ROLE_BODY_SKIN | crate::M_ROLE_CLOTH)) {
                    continue;
                }
                let hand = ids.iter().filter(|&&i| at_least_half(vertex(i), J_R_HAND)).count() >= 2;
                let hand_skin = hand && ids.iter().all(|&i| role(i) == crate::M_ROLE_BODY_SKIN);
                let finger_skin = hand_skin
                    && ids.iter().filter(|&&i| at_least_half(vertex(i), J_R_FINGER0)).count() >= 2;
                triangles.push((ids, usize::from(!hand), hand_skin, finger_skin));
                indices.extend(ids);
            }
            assert!(triangles.iter().any(|t| t.2) && triangles.iter().any(|t| t.1 == 1));
            indices.sort_unstable();
            indices.dedup();
            let skinned = vec![Vec3::ZERO; indices.last().unwrap() + 1];
            Self { mesh, triangles, indices, skinned }
        }

        fn probe(
            &mut self, lib: &Library, frame: &crate::HeroFrameOutput, h: &crate::pose_pool::EvaluatedHero,
            item: &GpuAgent, geometry: &CarryItemGeometry, measure_fingers: bool,
        ) -> CarrySkinProbe {
            let instance = h.instance;
            assert_eq!(instance.mesh_slice[0], self.mesh.base_vertex as u32);
            assert_eq!(item.scale, 1.);
            let item_rot = Quat::from_array(item.rot);
            assert!((item_rot * Vec3::Y).distance(Vec3::Y) < 1e-5);
            // The fitted actor uses the live palette and no generated DNA
            // cloth sway. Include any active sparse position morphs.
            assert!(h.dna.is_none());
            assert_eq!(instance.rig_info[3] & crate::HERO_FLAG_HUMAN_DNA, 0);
            assert!((instance.rig_info[0] as usize) < crate::HERO_MAX_SLOTS);
            assert!(*self.indices.last().unwrap() < instance.mesh_slice[1] as usize);
            let to_item = item_rot.inverse() * Quat::from_array(instance.rot);
            let delta = item_rot.inverse() * (Vec3::new(
                instance.pos_scale[0], instance.pos_scale[1], instance.pos_scale[2],
            ) - Vec3::from(item.pos));
            let start = instance.rig_info[0] as usize * crate::HERO_MAX_JOINTS * 3;
            let morph_start = instance.rig_info[0] as usize * crate::HERO_MORPH_WEIGHTS;
            let weights = &frame.morph_weights[morph_start..][..crate::HERO_MORPH_WEIGHTS];
            assert!(weights.iter().all(|w| w.is_finite()));
            let base = self.mesh.base_vertex as usize;
            for &i in &self.indices {
                let v = &lib.vertices[base + i];
                let p = clearance_morph_position(lib, base + i, weights, instance.rig_info[3]);
                let total: u32 = v.weights.into_iter().map(u32::from).sum();
                let local = if total == 0 { p } else {
                    v.joints.into_iter().zip(v.weights).filter(|(_, w)| *w != 0)
                        .map(|(joint, w)| {
                            assert!((joint as u32) < instance.rig_info[1]);
                            let rows = &frame.live_bones[start + joint as usize * 3..];
                            Vec3::from_array(std::array::from_fn(|k| Vec4::from(rows[k]).dot(p.extend(1.))))
                                * (f32::from(w) / total as f32)
                        }).sum::<Vec3>()
                };
                self.skinned[i] = delta + to_item * (instance.pos_scale[3] * local);
                assert!(self.skinned[i].is_finite());
            }
            let mut nearby = Vec::new();
            let mut hand = Vec::new();
            let mut fingers = Vec::new();
            let mut hit = [None; 2];
            for &(ids, part, hand_skin, finger_skin) in &self.triangles {
                let tri = ids.map(|i| self.skinned[i]);
                if hand_skin { hand.push(tri); }
                if measure_fingers && finger_skin { fingers.push(tri); }
                if !overlap(geometry.bounds, triangle_bounds(tri)) { continue; }
                nearby.push((ids, part, tri));
                if hit[part].is_none() && geometry.pieces.iter().filter(|p| !p.planes.is_empty())
                    .any(|p| solid_crossing(tri, p)) {
                    hit[part] = Some(ids);
                }
            }
            let mut raw = 0;
            for sheet in &geometry.sheets {
                let (count, crossings) = sheet_crossings(sheet, &nearby);
                raw += count;
                for part in 0..2 { hit[part] = hit[part].or(crossings[part]); }
            }
            let gaps: Vec<_> = geometry.contacts.iter().map(|surface| closest_hand_gap(&hand, surface)).collect();
            assert!(gaps.iter().all(|g| g.is_finite()));
            // Restrict this second witness to triangles weighted mostly to
            // the fingers (excluding the palm/wrist). It is a rig-based
            // subset, rather than a geometric fingertip-only mask.
            let finger_gaps: Vec<_> = if measure_fingers {
                assert!(!fingers.is_empty(), "no visible finger-weighted skin triangles");
                geometry.contacts.iter().map(|surface| closest_hand_gap(&fingers, surface)).collect()
            } else { Vec::new() };
            assert!(finger_gaps.iter().all(|g| g.is_finite()));
            CarrySkinProbe { hit, raw, gaps, finger_gaps }
        }
    }

    #[test]
    fn carry_grip_fitted_actor_radius_cutover_with_paused_crowd_and_reassignment() {
        use crate::pose_pool::EvaluatedHero;
        use crate::props::HandSocketWorld;

        let Some((lib, model)) = fitted_clearance_actor() else { return };
        let agent = GpuAgent {
            model, pos: [2150., 3., -1761.], scale: 1.,
            rot: Quat::from_rotation_y(1.3).to_array(), speed: 1.3,
            color: u32::MAX, clip: crate::CLIP_WALK,
            anim: lib.meta.motion.walk_anim(0, 0.37), ..Default::default()
        };
        let other = GpuAgent { model: lib.meta.people_models[0], ..agent };
        assert_ne!(agent.model, other.model);
        let geometry = CarrySkinGeometry::new(&lib, model);
        let base = geometry.mesh.base_vertex as usize;
        let mut hand_vertices: Vec<_> = geometry.triangles.iter()
            .filter(|t| t.2).flat_map(|t| t.0).collect();
        hand_vertices.sort_unstable();
        hand_vertices.dedup();
        assert!(!hand_vertices.is_empty());

        // The same real right-hand skin vertices, through either published
        // live rows or the baked rows used at the camera boundary.
        let surface = |live: Option<(&crate::HeroFrameOutput, &EvaluatedHero)>| {
            hand_vertices.iter().map(|&i| {
                let v = &lib.vertices[base + i];
                let total = v.weights.into_iter().map(u32::from).sum::<u32>();
                assert!(total > 0);
                let p = if let Some((frame, h)) = live {
                    let start = h.instance.rig_info[0] as usize * crate::HERO_MORPH_WEIGHTS;
                    clearance_morph_position(&lib, base + i,
                        &frame.morph_weights[start..][..crate::HERO_MORPH_WEIGHTS],
                        h.instance.rig_info[3])
                } else { Vec3::from(v.pos) };
                v.joints.into_iter().zip(v.weights).filter(|(_, w)| *w != 0)
                    .map(|(j, w)| {
                        let world = if let Some((frame, h)) = live {
                            let start = (h.instance.rig_info[0] as usize * crate::HERO_MAX_JOINTS
                                + j as usize) * 3;
                            let local = Vec3::from_array(std::array::from_fn(|k| {
                                Vec4::from(frame.live_bones[start + k]).dot(p.extend(1.))
                            }));
                            Vec3::from(agent.pos) + Quat::from_array(agent.rot) * (local * agent.scale)
                        } else {
                            crate::rig::point(&lib, &agent, j as usize, p).unwrap()
                        };
                        world * (f32::from(w) / total as f32)
                    }).sum::<Vec3>()
            }).collect::<Vec<_>>()
        };
        struct Sample {
            hand: HandSocketWorld,
            skin: Vec<Vec3>,
            item: Option<GpuAgent>,
            weight: Option<f32>,
        }
        let close = |a: &Sample, b: &Sample, context: &str| {
            assert!(a.hand.wrist.distance(b.hand.wrist) < 0.005, "{context}: wrist");
            assert!(a.hand.fingers.dot(b.hand.fingers) > 0.999, "{context}: fingers");
            assert!(a.hand.palm_normal.dot(b.hand.palm_normal) > 0.999, "{context}: palm");
            let skin_step = a.skin.iter().zip(&b.skin)
                .map(|(p, q)| p.distance(*q)).fold(0.0_f32, f32::max);
            assert!(skin_step < 0.005, "{context}: skin step {skin_step} m");
            if let (Some(a), Some(b)) = (a.item, b.item) {
                assert!(Vec3::from(a.pos).distance(Vec3::from(b.pos)) < 0.005, "{context}: item");
                assert!(Quat::from_array(a.rot).dot(Quat::from_array(b.rot)).abs() > 0.99999);
            }
        };

        let sample = |pool: &mut LivePosePool, key, d, crowded, kind: Option<HeldPropKind>, time| {
            let req = LiveHeroRequest { citizen_key: key, dist_to_cam: d, ..request(&agent) };
            let competitor = LiveHeroRequest {
                citizen_key: 900, agent_index: 4, agent: &other, dist_to_cam: 1., ..req
            };
            let requests = [req, competitor];
            let held: Vec<_> = kind.into_iter().map(|p| (3, p, 2)).collect();
            let (frame, heroes) = pool.evaluate_with_attachment(
                &lib, &requests[..if crowded { 2 } else { 1 }], time, &held, 16., |_, _| 3.,
            );
            assert_eq!(heroes.len(), 1);
            let h = &heroes[0];
            assert_eq!(frame.crowd_dedup_indices, vec![3]);
            assert_eq!(h.instance.mesh_slice[0], base as u32);
            assert_eq!(h.carry_origin.map(|g| g.kind), kind);
            let held_kind = kind.unwrap_or(HeldPropKind::None);
            let emitted = crate::props::emit_with_grip_receipt(
                &lib, &agent, held_kind, Some(&h.live_hands()), 3., h.carry_origin,
            );
            assert_eq!(emitted.is_some(), kind.is_some());
            let (item, weight) = if let Some((item, receipt)) = emitted {
                let receipt = receipt.unwrap();
                assert!(receipt.grip_eligible);
                assert_eq!(receipt.hand, "right");
                assert_eq!(item.model, lib.meta.handheld_prop_models[prop_slot(held_kind).unwrap()]);
                (Some(item), receipt.origin_weight)
            } else { (None, None) };
            Sample { hand: h.right_hand, skin: surface(Some((&frame, h))), item, weight }
        };

        for kind in [HeldPropKind::CoffeeCup, HeldPropKind::GroceryBag] {
            let held = Some(kind);
            let (wrist, fingers, palm_normal, lateral) = crate::rig::right_hand(&lib, &agent).unwrap();
            let baked = Sample {
                hand: HandSocketWorld { wrist, fingers, palm_normal, lateral },
                skin: surface(None),
                item: Some(emit_with_grip(&lib, &agent, kind, None, 3., None).unwrap()),
                weight: None,
            };
            let mut pool = LivePosePool::new(1);
            let near = sample(&mut pool, 101, 2., false, held, 0.);
            assert_eq!(near.weight, Some(1.));
            assert!(near.hand.wrist.distance(baked.hand.wrist) > 0.01);
            // A closer ordinary walker cannot displace this reserved actor.
            close(&near, &sample(&mut pool, 101, 2., true, held, 0.), "crowd at pause");
            let inside = sample(&mut pool, 101, 15.99, true, held, 0.);
            let weight = inside.weight.unwrap();
            assert!(weight > 0. && weight < 0.001, "{kind:?}: {weight}");
            let edge = sample(&mut pool, 101, 16., true, held, 0.);
            assert_eq!(edge.weight, Some(0.));
            close(&inside, &edge, "last centimetre to cutover");
            close(&edge, &baked, "live/baked cutover");
            close(&inside, &sample(&mut pool, 101, 15.99, false, held, 0.), "paused camera return");
            close(&near, &sample(&mut pool, 101, 2., false, held, 0.), "paused near return");
            close(&near, &sample(&mut pool, 101, 2., false, held, 0.), "repeated publication");

            // The old, fully engaged arm must fade with the new grip
            // when the camera crosses the boundary during the swap.
            let mut swapping = LivePosePool::new(1);
            let other = if kind == HeldPropKind::CoffeeCup {
                HeldPropKind::GroceryBag
            } else { HeldPropKind::CoffeeCup };
            sample(&mut swapping, 101, 2., false, Some(other), 0.);
            sample(&mut swapping, 101, 2., false, held, 0.04);
            let midway = sample(&mut swapping, 101, 2., false, held, 0.14);
            let band = sample(&mut swapping, 101, 15.99, false, held, 0.14);
            let edge = sample(&mut swapping, 101, 16., false, held, 0.14);
            close(&band, &edge, "last centimetre during swap");
            close(&edge, &baked, "baked wrist during swap");
            close(&midway, &sample(&mut swapping, 101, 2., false, held, 0.14), "paused swap return");
            close(&midway, &sample(&mut swapping, 101, 2., false, held, 0.14), "paused swap repeat");

            let released = sample(&mut pool, 101, 2., false, None, 0.);
            close(&near, &released, "first release publication");
            assert!(released.item.is_none());
            // Same instance index, new citizen, while the old release is pending.
            let reassigned = sample(&mut pool, 202, 2., true, held, 0.);
            close(&near, &reassigned, "reassigned slot");
            assert_eq!(reassigned.weight, Some(1.));
            let free = sample(&mut pool, 101, 2., false, None, 0.4);
            let fresh = sample(&mut LivePosePool::new(1), 101, 2., false, None, 0.4);
            close(&fresh, &free, "settled release");
        }
    }

    #[test]
    fn carry_grip_fitted_actor_swap_clearance_on_published_rows() {

        let Some((lib, model)) = fitted_clearance_actor() else { return };
        let mut skin = CarrySkinGeometry::new(&lib, model);
        let mesh = skin.mesh;
        let cup = CarryItemGeometry::new(&lib, HeldPropKind::CoffeeCup);
        let bag = CarryItemGeometry::new(&lib, HeldPropKind::GroceryBag);

        // Counts are ordered [transition, settled] and [right hand, other body].
        let mut hits = [[0; 2]; 2];
        let mut raw_sheet = [0; 2];
        // Contact columns: cup sleeve, negative-Z hook, positive-Z hook.
        let mut farthest = [[0.0_f32; 3]; 2];
        let mut detached = [[0; 3]; 2];
        let mut max_step = [0.0_f32; 2];
        let mut wrist_step = [0.0_f32; 2];
        let mut onset = [0.0_f32; 2];
        let mut item_step = [0.0_f32; 2];
        let mut sampled = 0;
        for (walking, yaw, bank, scale, hz, origin) in [
            (false, 0., 0., 1., 30, 0.83), (true, 1.7, 0.07, 1.08, 30, 0.83),
            (false, -1.1, -0.035, 0.94, 60, 0.83), (true, 0.2, 0., 1., 60, 0.83),
            (false, 1.3, -0.07, 0.90, 30, 0.6), (true, -0.5, -0.055, 0.96, 30, 0.38),
            (true, 2.9, 0.055, 1.10, 60, 0.15), (true, -2., -0.07, 0.94, 60, 0.01),
        ] {
            let rate = usize::from(hz == 60);
            let mut pool = LivePosePool::new(1);
            let rot = Quat::from_rotation_y(yaw) * Quat::from_rotation_z(bank);
            let mut tick = 0;
                        let mut last_hand: Option<crate::props::HandSocketWorld> = None;
            for kind in [None, Some(HeldPropKind::CoffeeCup), Some(HeldPropKind::GroceryBag),
                Some(HeldPropKind::CoffeeCup), None, Some(HeldPropKind::GroceryBag), None] {
                let mut last = None;
                let mut last_item = None;
                let held: Vec<_> = kind.into_iter().map(|p| (3, p, 2)).collect();
                let mut phases = [0; 2];
                for step in 0..if kind.is_some() { 12 * hz / 30 } else if tick == 0 { 3 } else { hz / 3 } {
                    let time = tick as f64 / f64::from(hz);
                    let agent = GpuAgent {
                        model, pos: [2150., 3., -1761.], rot: rot.to_array(), scale, color: u32::MAX,
                        clip: if walking { crate::CLIP_WALK } else { crate::CLIP_IDLE },
                        speed: if walking { 1.3 } else { 0. },
                        anim: (origin + time as f32 * 1.5).fract(),
                        clip_phase: (origin - 0.02 + time as f32 * 0.9).fract(),
                        ..Default::default()
                    };
                    tick += 1;
                    let (frame, heroes) = pool.evaluate_with_attachment(
                        &lib, &[request(&agent)], time, &held, 16., |_, _| 3.,
                    );
                    let h = &heroes[0];
                    assert_eq!(h.instance.mesh_slice[0], mesh.base_vertex as u32);
                    assert_eq!(h.carry_origin.map(|origin| origin.kind), kind);
                    let hand = h.right_hand;
                    if let Some(prev) = last_hand {
                        let step_m = hand.wrist.distance(prev.wrist);
                        wrist_step[rate] = wrist_step[rate].max(step_m);
                        if step == 0 { onset[rate] = onset[rate].max(step_m); }
                        assert!(hand.fingers.dot(prev.fingers) > 0.94);
                        assert!(hand.palm_normal.dot(prev.palm_normal) > 0.94);
                    }
                    last_hand = Some(hand);
                    let Some(kind) = kind else { continue };
                    let grip = h.carry_origin.unwrap();
                    assert_eq!(grip.transition_candidate, (!grip.transition_settled).then_some(true));
                    let phase = usize::from(grip.transition_settled);
                    sampled += 1;
                    phases[phase] += 1;
                    let slot = prop_slot(kind).unwrap();
                    let item = emit_with_grip(
                        &lib, &agent, kind, Some(&h.live_hands()), 3., h.carry_origin,
                    ).unwrap();
                    assert_eq!(item.model, lib.meta.handheld_prop_models[slot]);
                    assert_eq!(item.scale, 1.);

                    let (geometry, first_contact) = if kind == HeldPropKind::CoffeeCup {
                        (&cup, 0)
                    } else {
                        (&bag, 1)
                    };
                    let offset = Vec3::from(item.pos) - h.right_hand.wrist;
                    if let Some(prior) = last {
                        max_step[rate] = max_step[rate].max(offset.distance(prior));
                    }
                    last = Some(offset);
                    let at = Vec3::from(item.pos);
                    if let Some(prev) = last_item {
                        item_step[rate] = item_step[rate].max(at.distance(prev));
                    }
                    last_item = Some(at);
                    let probe = skin.probe(&lib, &frame, h, &item, geometry, false);
                    raw_sheet[phase] += probe.raw;
                    for (i, &gap) in probe.gaps.iter().enumerate() {
                        let col = first_contact + i;
                        farthest[phase][col] = farthest[phase][col].max(gap);
                        // 12 mm is a visible separation for these contacts.
                        // Both paper handles must remain within hand reach.
                        detached[phase][col] += usize::from(gap > 0.012);
                    }
                    eprintln!("{kind:?} walk={walking} hz={hz} sample={step} settled={} crossings={:?} raw_sheet={} gap_m={:?}",
                        phase == 1, probe.hit, probe.raw, probe.gaps);
                    for (part, hit) in probe.hit.into_iter().enumerate() {
                        hits[phase][part] += usize::from(hit.is_some());
                    }
                }
                if kind.is_some() {
                    assert!(phases.into_iter().all(|n| n > 0), "transition or settled phase not sampled: {kind:?}");
                }
            }
        }
        eprintln!("{sampled} items [30, 60 Hz] onset {onset:?} wrist {wrist_step:?} item {item_step:?}");
        // A fast reach can cover 15 cm in 1/30 s. A newly attached item
        // must not move a resting wrist that far in a single update, or
        // jump from one side of the palm to the other during the reach.
        assert!(onset.into_iter().all(|step| step < 0.045));
        for i in 0..2 {
            let rate = [30., 60.][i];
            assert!(wrist_step[i] * rate < 4.5 && item_step[i] * rate < 4.5);
            assert!(max_step[i] < [0.065, 0.050][i]);
        }
        eprintln!("max_step {max_step:?} raw paper crossings={raw_sheet:?}; max closest skin gaps_m={farthest:?}; detached frames={detached:?}");
        assert_eq!(hits, [[0; 2]; 2], "clearance crossing frames: {hits:?}; detached: {detached:?}");
        assert_eq!(detached, [[0; 3]; 2], "detached contact frames: {detached:?}; gaps_m: {farthest:?}");
    }


    #[test]
    fn carry_grip_fitted_actor_stock_cadence_hold_and_release() {
        let Some((lib, model)) = fitted_clearance_actor() else { return };
        let mut skin = CarrySkinGeometry::new(&lib, model);
        let cup = CarryItemGeometry::new(&lib, HeldPropKind::CoffeeCup);
        let bag = CarryItemGeometry::new(&lib, HeldPropKind::GroceryBag);
        let walk_seconds = f64::from(lib.meta.clip_seconds[0]);
        let idle_seconds = f64::from(lib.meta.clip_seconds[crate::CLIP_IDLE as usize]);
        assert!(walk_seconds.is_finite() && walk_seconds > 0.);
        assert!(idle_seconds.is_finite() && idle_seconds > 0.);
        let mut crossings = [0; 2];
        let mut raw = 0;
        let mut detached = [0; 3];
        let mut finger_detached = [0; 3];
        let mut max_gap = [0.0_f32; 3];
        let mut max_finger_gap = [0.0_f32; 3];
        for walking in [false, true] {
            let period = if walking { walk_seconds } else { idle_seconds };
            let hold_frames = ((period + 0.36) * 30.).ceil() as usize;
            let sample_stride = (period * 30. / 12.).ceil().max(1.) as usize;
            let mut pool = LivePosePool::new(1);
            let mut tick = 0_u32;
            let agent_at = |elapsed: f64| GpuAgent {
                model, pos: [2150., 3., -1761.], rot: Quat::IDENTITY.to_array(), scale: 1., color: u32::MAX,
                clip: if walking { crate::CLIP_WALK } else { crate::CLIP_IDLE },
                speed: if walking { 1.3 } else { 0. },
                anim: lib.meta.motion.walk_anim(0, elapsed / walk_seconds),
                clip_phase: lib.meta.motion.clip_phase(crate::CLIP_IDLE as usize, 0, elapsed / idle_seconds),
                ..Default::default()
            };
            let used_phase = |a: &GpuAgent| if walking { a.anim } else { a.clip_phase };
            // Run the pose pool on every 30 Hz animation tick. Sample the
            // expensive mesh witness at twelve evenly spaced positions per
            // cycle, plus the first settled frame and both sides of the wrap.
            for _ in 0..4 {
                let time = f64::from(tick) / 30.;
                tick += 1;
                let agent = agent_at(time);
                let (_, heroes) = pool.evaluate_with_attachment(
                    &lib, &[request(&agent)], time, &[], 16., |_, _| 3.,
                );
                assert!(heroes[0].carry_origin.is_none());
            }
            for kind in [HeldPropKind::CoffeeCup, HeldPropKind::GroceryBag] {
                let (geometry, first_contact) = if kind == HeldPropKind::CoffeeCup { (&cup, 0) } else { (&bag, 1) };
                let mut previous_phase: Option<f32> = None;
                let mut before_wrap = false;
                let mut after_wrap = false;
                let mut settled_samples = 0;
                let mut first: Option<(Vec3, Vec3)> = None;
                let mut movement = 0.0_f32;
                let mut held_hand = None;
                for step in 0..hold_frames {
                    let time = f64::from(tick) / 30.;
                    tick += 1;
                    let agent = agent_at(time);
                    let (frame, heroes) = pool.evaluate_with_attachment(
                        &lib, &[request(&agent)], time, &[(3, kind, 2)], 16., |_, _| 3.,
                    );
                    let h = &heroes[0];
                    let origin = h.carry_origin.unwrap();
                    assert_eq!(origin.kind, kind);
                    let (item, receipt) = crate::props::emit_with_grip_receipt(
                        &lib, &agent, kind, Some(&h.live_hands()), 3., h.carry_origin,
                    ).unwrap();
                    let receipt = receipt.unwrap();
                    assert_eq!(receipt.hand, "right");
                    assert!(receipt.grip_eligible);
                    assert_eq!(receipt.origin_weight, Some(1.));
                    assert_eq!(receipt.transition_settled, Some(origin.transition_settled));
                    assert_eq!(item.model, lib.meta.handheld_prop_models[prop_slot(kind).unwrap()]);
                    held_hand = Some(h.right_hand);
                    if !origin.transition_settled {
                        continue;
                    }
                    let phase = used_phase(&agent);
                    let wrapped = previous_phase.is_some_and(|last| phase < last);
                    let approaching_wrap = used_phase(&agent_at(f64::from(tick) / 30.)) < phase;
                    previous_phase = Some(phase);
                    let (wrist, pelvis) = *first.get_or_insert((h.left_hand.wrist, h.pelvis_world));
                    movement = movement.max(h.left_hand.wrist.distance(wrist))
                        .max(h.pelvis_world.distance(pelvis));
                    if settled_samples != 0 && step % sample_stride != 0
                        && !wrapped && !approaching_wrap && step + 1 != hold_frames {
                        continue;
                    }
                    before_wrap |= approaching_wrap;
                    after_wrap |= wrapped;
                    settled_samples += 1;
                    let probe = skin.probe(&lib, &frame, h, &item, geometry, true);
                    raw += probe.raw;
                    for (part, hit) in probe.hit.into_iter().enumerate() {
                        crossings[part] += usize::from(hit.is_some());
                    }
                    for (i, (&gap, &finger_gap)) in probe.gaps.iter().zip(&probe.finger_gaps).enumerate() {
                        let col = first_contact + i;
                        max_gap[col] = max_gap[col].max(gap);
                        max_finger_gap[col] = max_finger_gap[col].max(finger_gap);
                        detached[col] += usize::from(gap > 0.012);
                        finger_detached[col] += usize::from(finger_gap > 0.012);
                    }
                    eprintln!("{kind:?} walk={walking} stock_phase={phase:.4} crossings={:?} raw={} hand_gap_m={:?} finger_gap_m={:?}",
                        probe.hit, probe.raw, probe.gaps, probe.finger_gaps);
                }
                assert!(settled_samples >= 8 && before_wrap && after_wrap,
                    "{kind:?} walk={walking} did not sample both sides of settled stock wrap");
                assert!(movement > 0.002, "{kind:?} walk={walking} visible free-arm/root movement {movement} m");
                let held_hand = held_hand.unwrap();
                for release in 0..13 {
                    let time = f64::from(tick) / 30.;
                    tick += 1;
                    let agent = agent_at(time);
                    let (_, heroes) = pool.evaluate_with_attachment(
                        &lib, &[request(&agent)], time, &[], 16., |_, _| 3.,
                    );
                    let h = &heroes[0];
                    assert!(h.carry_origin.is_none());
                    assert!(emit_with_grip(&lib, &agent, HeldPropKind::None, Some(&h.live_hands()), 3., h.carry_origin).is_none());
                    if release == 12 {
                        // The release has had longer than the 240 ms arm
                        // transition. Compare to a newly evaluated unheld
                        // actor at the exact same stock phase.
                        let (_, reference) = LivePosePool::new(1).evaluate_with_attachment(
                            &lib, &[request(&agent)], time, &[], 16., |_, _| 3.,
                        );
                        let free = reference[0].right_hand;
                        let hand = h.right_hand;
                        assert!(hand.wrist.distance(free.wrist) < 0.02
                            && hand.fingers.dot(free.fingers) > 0.97
                            && hand.palm_normal.dot(free.palm_normal) > 0.97,
                            "{kind:?} walk={walking} release did not recover free stock hand");
                        assert!(hand.wrist.distance(held_hand.wrist) > 0.01
                            || hand.fingers.dot(held_hand.fingers) < 0.99,
                            "{kind:?} walk={walking} release held pose persisted");
                    }
                }
                eprintln!("{kind:?} walk={walking} settled_samples={settled_samples} free_arm_or_root_range_m={movement}");
            }
        }
        eprintln!("stock clearance crossing frames={crossings:?}; raw paper faces={raw}; max_hand_gap_m={max_gap:?}; max_finger_gap_m={max_finger_gap:?}; detached={detached:?}; finger_detached={finger_detached:?}");
        assert_eq!(crossings, [0; 2], "stock cadence clearance crossings");
        assert_eq!(detached, [0; 3], "stock cadence detached hand contacts: {max_gap:?}");
        assert_eq!(finger_detached, [0; 3], "stock cadence detached finger contacts: {max_finger_gap:?}");
    }

    #[test]
    fn carry_grip_metahuman_fit_and_original_use_their_own_binds() {
        let Some(dir) = std::env::var_os("EO_METAHUMAN_FIT") else {
            eprintln!("skipping optional fitted actor grip");
            return;
        };
        let root = std::env::var_os("EO_METAHUMAN_ACTOR").unwrap();
        for fit in [false, true] {
            // Match eo-app startup. The fitted model is appended after
            // contact and prop meshes have claimed their actual indices.
            let repo = eo_data::DataPaths::discover().unwrap().repo_root;
            let source = with_runtime_models(crowd(true), &repo);
            let lib = if fit {
                source.with_metahuman_fit(root.as_ref(), dir.as_ref()).unwrap()
            } else {
                source.with_metahuman_actor(root.as_ref()).unwrap()
            };
            let model = lib.meta.metahuman_actor.as_ref().unwrap().models[0];
            assert!(lib.meta.handheld_prop_models.iter().all(|&id| id < model));
            check_contact(lib, model);
        }
        // A single original actor is outside the ordinary person pool.
        // Missing GLBs still emit both procedural models beyond live range.
        let absent = std::env::temp_dir().join(format!("eo-carry-missing-{}", std::process::id()));
        let lib = with_runtime_models(crowd(true), &absent).with_metahuman_actor(root.as_ref()).unwrap();
        let model = lib.meta.metahuman_actor.as_ref().unwrap().models[0];
        check_ordinary_sockets(&lib, model);
    }

    #[test]
    fn carry_grip_keeps_rollback_other_walkers_driver_and_player_rows() {
        let root = eo_data::DataPaths::discover().unwrap().repo_root;
        let mut base = crowd(true);
        let mut on = base.clone();
        base.install_handheld_props(&root);
        on.install_props_with_grip(&root, true);
        let agent = GpuAgent { scale: 1., rot: Quat::IDENTITY.to_array(), ..Default::default() };
        let held = [(3, HeldPropKind::GroceryBag, 2)];
        let evaluate = |lib: &Library, req: LiveHeroRequest<'_>, attached: &[(usize, HeldPropKind, usize)]| {
            let (frame, heroes) = LivePosePool::new(1).evaluate_with_attachment(
                lib, &[req], 0., attached, 16., |_, _| 0.,
            );
            assert!(heroes[0].carry_origin.is_none());
            frame.live_bones
        };
        let plain = request(&agent);
        assert_eq!(evaluate(&base, plain, &[]), evaluate(&base, plain, &held));
        let other = [(2, HeldPropKind::GroceryBag, 1)];
        assert_eq!(evaluate(&base, plain, &[]), evaluate(&on, plain, &other));
        let player = GpuAgent { flags: crate::AGENT_PLAYER, ..agent };
        let pose = BipPose::bind(&on.meta.motion.group_bind[0]);
        let transfer = NpcRichState { car_access: CarAccessPhase::EnterCar, ..Default::default() };
        for protected in [
            request(&player),
            LiveHeroRequest { pose_override: Some(&pose), ..plain },
            LiveHeroRequest { seated_wheel_local: Some(Vec3::new(0., 0.56, 0.31)), ..plain },
            LiveHeroRequest { rich: Some(&transfer), ..plain },
        ] {
            assert_eq!(evaluate(&base, protected, &[]), evaluate(&on, protected, &held));
        }
    }
}
