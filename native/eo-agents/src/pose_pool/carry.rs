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
    last: Arm,
    from: Option<(Arm, f64)>,
}

pub(super) fn transition(
    state: &mut Option<Box<Transition>>, pose: &mut BipPose, bind: &[[f32; 3]],
    kind: Option<HeldPropKind>, time: f64,
) {
    let t = state.get_or_insert_with(|| Box::new(Transition { kind, last: Arm::read(pose), from: None }));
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

    fn check_contact(mut lib: Library, model: u32) {
        let root = eo_data::DataPaths::discover().unwrap().repo_root;
        lib.install_props_with_grip(&root, true);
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
                assert_eq!(heroes[0].carry_origin.map(|x| x.0), kind);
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
                    let body = crate::props::load_prop_with_uv(&root, kind, true);
                    assert!(body.vertices.iter().any(|v| v.uv != [0; 2]));
                    let vertices = &warm.vertices[mesh.base_vertex as usize..];
                    for (source, v) in body.vertices.iter().zip(vertices) {
                        assert_eq!(source.uv, v.uv);
                        assert_eq!(source.normal, v.normal);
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
    fn carry_grip_tracks_emission_through_walk_idle_and_talk() {
        for fitted in [false, true] {
            check_contact(crowd(fitted), 0);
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
            let source = crowd(true);
            let lib = if fit {
                source.with_metahuman_fit(root.as_ref(), dir.as_ref()).unwrap()
            } else {
                source.with_metahuman_actor(root.as_ref()).unwrap()
            };
            let model = lib.meta.metahuman_actor.as_ref().unwrap().models[0];
            check_contact(lib, model);
        }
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
