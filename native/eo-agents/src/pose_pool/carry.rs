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
    from: Option<(Arm, f64)>,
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
    kind: Option<HeldPropKind>, time: f64, crowd: f32,
) -> bool {
    let t = state.get_or_insert_with(|| Box::new(Transition { kind, crowd, last: Arm::read(pose), from: None }));
    t.crowd = crowd;
    if t.kind != kind {
        t.kind = kind;
        t.from = Some((t.last.clone(), time));
    }
    if let Some((from, start)) = &t.from {
        let elapsed = (time - start) as f32;
        if elapsed < 0.24 {
            from.mix_into(pose, bind, 1. - super::smoothstep(0., 0.24, elapsed));
        } else {
            t.from = None;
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
        (along, up.cross(along), palm - 0.020, 0.0415 / scale + 0.014)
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
        let pad = if thumb { 0.0115 } else { PAD };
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
            let pad = if digit == 0 { 0.0115 } else { 0.009 };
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
