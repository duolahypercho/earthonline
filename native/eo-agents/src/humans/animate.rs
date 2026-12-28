//! Neutral motion tracks for the shared MetaHuman target rig.
use crate::{
    library::Library,
    motion::{Family, LoopMeta},
    skeleton::{BipSkeleton, JOINTS, Pose},
};
use glam::{Mat4, Quat, Vec3};
use std::f32::consts::{PI, TAU};

fn pivot(p: Vec3, rot: Quat) -> Mat4 {
    Mat4::from_rotation_translation(rot, p - rot * p)
}

// Absolute bone angles around a joint carried by the parent. This also
// permits a small independent counter-rotation of the chest and head.
fn joint(parent: Mat4, origin: Vec3, rot: Quat) -> Mat4 {
    Mat4::from_rotation_translation(rot, parent.transform_point3(origin) - rot * origin)
}

fn turn(pitch: f32, yaw: f32, roll: f32) -> Quat {
    Quat::from_rotation_y(yaw) * Quat::from_rotation_x(pitch) * Quat::from_rotation_z(roll)
}

fn ramp(lo: f32, hi: f32, x: f32) -> f32 {
    let t = ((x - lo) / (hi - lo)).clamp(0., 1.);
    t * t * (3. - 2. * t)
}

fn stride() -> f32 {
    crate::gait::stride(
        crate::motion::STREET_PACE as f64,
        crate::gait::REFERENCE_HEIGHT_M,
    ) as f32
}

/// Progress relative to the start of a step, reference stride
/// in metres and sole clearance. Shared by the bake and moving feet.
pub(crate) fn step_path(phase: f32) -> (f32, f32, f32) {
    let progress = ramp(0.60, 1., phase);
    (progress - phase, stride(), 0.053 * (PI * progress).sin())
}

// At street pace the planted shoe travels backwards by exactly the
// distance the body advances. Rock about the heel on landing, transfer
// pressure to the ball at push-off, then let the toe follow in swing.
fn shoe(ankle: Vec3, k: f32, phase: f32, walking: bool, ball_z: f32) -> [Mat4; 2] {
    let ground = Vec3::new(ankle.x, 0., 0.);
    if !walking {
        let flat = Mat4::from_translation(Vec3::Z * (0.015 - k * 0.043))
            * pivot(ground, Quat::from_rotation_y(k * 0.12 - 0.03));
        return [flat; 2];
    }
    let (distance, stride, clearance) = step_path(phase);
    let advance = 0.325 + stride * distance;
    let heel = 0.245 * (1. - ramp(0., 0.105, phase) + ramp(0.85, 1., phase));
    let push = 0.83 * ramp(0.38, 0.62, phase) * (1. - ramp(0.62, 0.84, phase));
    let ball = ground + Vec3::Z * ball_z;
    let foot = Mat4::from_translation(Vec3::new(-0.033 * k, clearance, advance))
        * pivot(ground, Quat::from_rotation_y(k * 0.067))
        * pivot(ground - Vec3::Z * 0.073, Quat::from_rotation_x(-heel))
        * pivot(ball, Quat::from_rotation_x(push));
    let toe = foot
        * pivot(
            ball,
            Quat::from_rotation_x(-push * (1. - ramp(0.60, 0.79, phase))),
        );
    [foot, toe]
}

fn leg(hip: Vec3, bind: &[Vec3], foot: [Mat4; 2], k: f32) -> [Mat4; 4] {
    let thigh = bind[1] - bind[0];
    let shin = bind[2] - bind[1];
    let ankle = foot[0].transform_point3(bind[2]);
    let line = ankle - hip;
    let d = line.length();
    let axis = line / d;
    let pole = Vec3::new(k * 0.11, 0., 1.);
    let front = (pole - axis * axis.dot(pole)).normalize();
    let along = (d * d + thigh.length_squared() - shin.length_squared()) / (2. * d);
    let bend = (thigh.length_squared() - along * along).max(0.).sqrt();
    let knee = hip + along * axis + bend * front;
    let bone = |origin: Vec3, start: Vec3, from: Vec3, to: Vec3| {
        let rot = Quat::from_rotation_arc(from.normalize(), to.normalize());
        Mat4::from_rotation_translation(rot, start - rot * origin)
    };
    [
        bone(bind[0], hip, thigh, knee - hip),
        bone(bind[1], knee, shin, ankle - knee),
        foot[0],
        foot[1],
    ]
}

// Aim the palm-mounted display at the eyes by rolling the forearm and hand
// together. This preserves the wrist position and the fingers' grip.
fn phone_arm(sk: &BipSkeleton, head: Mat4, lower: Mat4, hand: Mat4) -> (Mat4, Mat4) {
    use crate::pose_pool::{
        J_LEYE, J_R_FARM, J_R_FINGER1, J_R_FINGER2, J_R_FINGER4, J_R_HAND, J_REYE,
    };

    let elbow = sk.pos[J_R_FARM];
    let wrist = sk.pos[J_R_HAND];
    // Open the elbow a little to keep the handset clear of the chest.
    let hinge = pivot(lower.transform_point3(elbow), Quat::from_rotation_x(0.19));
    let lower = hinge * lower;
    let hand = hinge * hand;
    let fingers = (sk.pos[J_R_FINGER2] - wrist).normalize();
    let across = sk.pos[J_R_FINGER1] - sk.pos[J_R_FINGER4];
    let palm = hand.transform_vector3(across.cross(fingers).normalize());
    let eye = head.transform_point3((sk.pos[J_LEYE] + sk.pos[J_REYE]) * 0.5);
    let view = (eye - hand.transform_point3(wrist)).normalize();
    let axis = lower.transform_vector3((wrist - elbow).normalize());
    // Signed angle between the palm and the view projected around the forearm.
    let turn = axis
        .dot(palm.cross(view))
        .atan2(palm.dot(view) - axis.dot(palm) * axis.dot(view));
    let twist = pivot(
        lower.transform_point3(elbow),
        Quat::from_axis_angle(axis, turn),
    );
    (twist * lower, twist * hand)
}

/// (`--people-alive`) What a living loop adds to the idle pose.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct Life {
    /// Head turned (radians, +left), and bowed.
    look: f32,
    nod: f32,
    /// The right forearm raised to be looked at, 0..1.
    wrist: f32,
    /// Weight moved across the hips, metres.
    lean: f32,
    /// The left foot set aside, metres, and lifted while it travels.
    step: f32,
    lift: f32,
}

/// Living loop `v` at `p` (0..1 of its 11.4 s). Every one begins and ends in
/// the idle pose, so any may follow any.
fn life(v: u32, p: f32) -> Life {
    // up over 0.08 of the loop from `a`, down from `b`
    let held = |a: f32, b: f32| ramp(a, a + 0.08, p) * (1. - ramp(b, b + 0.08, p));
    let mut l = Life::default();
    match v % crate::alive::VARIANTS {
        0 => {
            l.look = 0.85 * held(0.10, 0.30) - 0.55 * held(0.58, 0.72);
            l.lean = 0.035 * held(0.35, 0.80);
        }
        1 => {
            l.look = -0.75 * held(0.06, 0.20) + 0.30 * held(0.70, 0.84);
            l.nod = 0.32 * held(0.36, 0.62);
            l.lean = -0.04 * held(0.25, 0.70);
        }
        2 => {
            l.wrist = held(0.24, 0.48);
            l.nod = 0.38 * held(0.28, 0.46);
            l.look = -0.25 * held(0.28, 0.46) + 0.70 * held(0.66, 0.84);
        }
        _ => {
            // aside and, later, back: the foot is off the ground only as it goes
            l.step = 0.17 * held(0.22, 0.66);
            // (sin of PI in f32 is a hair under zero)
            let travel = |a: f32| (PI * ((p - a) / 0.08).clamp(0., 1.)).sin().max(0.);
            l.lift = 0.045 * (travel(0.22) + travel(0.66));
            l.lean = 0.05 * held(0.27, 0.66);
            l.look = 0.60 * held(0.40, 0.55);
        }
    }
    l
}

fn pose(sk: &BipSkeleton, clip: u32, phase: f32) -> [Mat4; 55] {
    living_pose(sk, clip, phase, Life::default())
}

fn living_pose(sk: &BipSkeleton, clip: u32, phase: f32, life: Life) -> [Mat4; 55] {
    let t = phase * TAU;
    let walking = clip == crate::CLIP_WALK;
    let talking = clip == crate::CLIP_TALK;
    let phone = clip == crate::CLIP_PHONE;
    let ball = sk.pos[50].z;
    let feet = [
        shoe(sk.pos[49], 1., phase, walking, ball),
        shoe(sk.pos[53], -1., (phase + 0.5).fract(), walking, ball),
    ];
    let mut feet = feet;
    let aside = Mat4::from_translation(Vec3::new(life.step, life.lift, 0.));
    feet[0] = feet[0].map(|m| aside * m);
    let (mut shift, pelvis, chest_yaw, roll) = if walking {
        let step = (2. * t - 0.41).cos();
        (
            Vec3::new(0.032 * t.sin(), -0.038 - 0.023 * step, 0.),
            turn(0., -0.09 * t.cos(), 0.033 * t.sin()),
            0.093 * (t - 0.20).cos(),
            -0.038 * (t - 0.16).sin(),
        )
    } else {
        (
            Vec3::new(0.016 + 0.046 * t.sin(), -0.0024, -0.005),
            turn(0., 0.032 + 0.016 * t.sin(), 0.014 + 0.019 * t.sin()),
            -0.042 + 0.025 * (t - 0.54).sin(),
            -0.027 - 0.021 * (t - 0.48).sin(),
        )
    };
    shift.x += life.lean + 0.5 * life.step;
    let chest_yaw = chest_yaw + 0.22 * life.look;
    // At long strides lower the pelvis just enough to keep both knees
    // within reach. The solver never stretches the leg to reach a shoe.
    for (i, j) in [47, 51].into_iter().enumerate() {
        let hip = sk.pos[0] + pelvis * (sk.pos[j] - sk.pos[0]) + shift;
        let ankle = feet[i][0].transform_point3(sk.pos[j + 2]);
        let reach =
            sk.pos[j].distance(sk.pos[j + 1]) + sk.pos[j + 1].distance(sk.pos[j + 2]) - 0.0005;
        let dh = hip - ankle;
        let vertical = (reach * reach - dh.x * dh.x - dh.z * dh.z).max(0.).sqrt();
        // Ease into extension over the last 14 mm. A hard reach limit makes
        // the knee visibly snap back just before the opposite heel lands.
        let excess = dh.y - vertical;
        shift.y -= if walking && excess.abs() < 0.014 {
            (excess + 0.014).powi(2) / 0.056
        } else {
            excess.max(0.)
        };
    }
    let root = Mat4::from_translation(shift) * pivot(sk.pos[0], pelvis);
    let mut bones = [root; 55];
    let breath = if walking { 0.018 } else { -0.009 * t.sin() };
    bones[1] = joint(root, sk.pos[1], turn(breath, 0., 0.));
    bones[2] = joint(
        bones[1],
        sk.pos[2],
        turn(breath, chest_yaw * 0.45, roll * 0.50),
    );
    let chest = joint(bones[2], sk.pos[3], turn(breath, chest_yaw, roll));
    bones[3] = chest;
    let (nod, glance) = if phone {
        (0.36 + 0.026 * t.sin(), -0.17)
    } else if talking {
        (
            0.028 + 0.044 * (2. * t).sin() + 0.019 * (5. * t).sin(),
            0.082 * t.sin(),
        )
    } else if walking {
        (0.023 + 0.015 * (2. * t - 0.64).cos(), 0.018 * t.cos())
    } else {
        (0.012 + 0.025 * t.sin(), 0.06 * (t - 0.31).sin())
    };
    let (nod, glance) = (nod + life.nod, glance + 0.85 * life.look);
    bones[4] = joint(
        chest,
        sk.pos[4],
        turn(0.03 + nod * 0.48, glance * 0.58, roll * 0.4),
    );
    let head = joint(bones[4], sk.pos[5], turn(nod, glance, -roll * 0.29));
    bones[5..9].fill(head);
    {
        // A small anticipatory shift, within the overlap of the eyelids
        // and the eye caps. Keep the larger blink on the eyelids.
        let lead = if walking {
            0.012 * (t + 0.7).cos()
        } else {
            0.033 * (t + 0.8).sin()
        };
        let gaze = turn(if phone { 0.038 } else { 0.009 * t.sin() }, lead, 0.);
        for j in [7, 8] {
            bones[j] = head * pivot(sk.pos[j], gaze);
        }
        if talking {
            let open =
                (0.5 + 0.32 * (7. * t).sin() + 0.18 * (11. * t).sin()) * (0.5 - 0.5 * t.cos());
            bones[6] = head * pivot(sk.pos[6], Quat::from_rotation_x(0.032 * open));
        }
    }
    for (side, k) in [1., -1.].into_iter().enumerate() {
        let j = 47 + side * 4;
        let hip = root.transform_point3(sk.pos[j]);
        bones[j..j + 4].copy_from_slice(&leg(hip, &sk.pos[j..], feet[side], k));
        let arm = 10 + side * 19;
        let [shoulder, elbow, wrist] = [sk.pos[arm], sk.pos[arm + 1], sk.pos[arm + 2]];
        let holding = phone && k < 0.;
        let gesturing = talking && k > 0.;
        let gesture = if holding {
            1.78 + 0.032 * t.sin()
        } else if gesturing {
            0.67 + 0.18 * (t - 0.51).cos() + 0.12 * (3. * t).sin()
        } else if k < 0. {
            1.25 * life.wrist
        } else {
            0.
        };
        let swing = |lag: f32| {
            if walking {
                k * (t - lag).cos()
            } else {
                k * 0.073 * (t - lag).sin()
            }
        };
        let clavicle = joint(
            chest,
            sk.pos[arm - 1],
            turn(
                0.,
                chest_yaw + k * (0.04 * swing(0.13) - 0.055 * gesture),
                roll - k * (0.028 + breath) + k * 0.029 * gesture,
            ),
        );
        let upper = joint(
            clavicle,
            shoulder,
            turn(
                0.106 + 0.31 * swing(0.24) - 0.12 * gesture,
                chest_yaw,
                -k * 0.648,
            ),
        );
        let lower = joint(
            upper,
            elbow,
            turn(
                -0.184 + 0.365 * swing(0.41) - gesture,
                -k * (0.061 + gesture * 0.21),
                -k * 0.79,
            ),
        );
        let hand = joint(
            lower,
            wrist,
            turn(
                -0.151 + 0.34 * swing(0.58) - gesture,
                -k * (0.196 + gesture * 0.24),
                -k * 0.763,
            ),
        );
        let (lower, hand) = if holding {
            phone_arm(sk, head, lower, hand)
        } else {
            (lower, hand)
        };
        bones[arm - 1..arm + 3].copy_from_slice(&[clavicle, upper, lower, hand]);
        for finger in 0..5 {
            let mut parent = hand;
            let strength = if holding {
                1.72
            } else if gesturing {
                0.55
            } else {
                1.
            };
            let curl = (0.48 + 0.16 * finger as f32) * (strength - 0.10 * swing(0.65));
            for (segment, angle) in [0.114, 0.205, 0.076].into_iter().enumerate() {
                let index = arm + 3 + 3 * finger + segment;
                let rotation = if finger == 0 {
                    // The thumb leaves the palm obliquely. Swing its base
                    // inwards and fold the two phalanges toward the index.
                    let distal = Vec3::new(0.68 * k, -0.733212, 0.);
                    let inward = Vec3::new(-0.733212 * k, -0.68, 0.);
                    let opposition = if segment == 0 {
                        0.18 * k * strength
                    } else {
                        0.
                    };
                    Quat::from_axis_angle(distal.normalize(), opposition)
                        * Quat::from_axis_angle(inward.normalize(), -k * angle * curl)
                } else {
                    Quat::from_rotation_z(-k * angle * curl)
                };
                parent *= pivot(sk.pos[index], rotation);
                bones[index] = parent;
            }
        }
    }
    bones
}
// Native animation reference in metres. Each fitted actor retains its own
// measured bind and receives the same motion in that local frame.
// indices consumed by the renderer, including each individual finger.
pub fn bind() -> BipSkeleton {
    let n = JOINTS.len();
    let mut pos = vec![Vec3::ZERO; n];
    let mut parent = vec![None; n];
    pos[0] = Vec3::Y * 0.93;
    let chin = Vec3::new(0., 1.535, 0.020);
    let mut put = |index: usize, p: Vec3, par: usize| {
        pos[index] = p;
        parent[index] = Some(par);
    };
    put(1, Vec3::Y * 1.055, 0);
    put(2, Vec3::Y * 1.197, 1);
    put(3, Vec3::Y * 1.338, 2);
    put(4, Vec3::Y * 1.464, 3);
    put(5, chin, 4);
    put(6, Vec3::new(0., 1.615, 0.013), 5);
    for (side, k) in [1., -1.].into_iter().enumerate() {
        put(7 + side, chin + Vec3::new(k * 0.034, 0.123, 0.078), 5);
        let [upper, lower, hand] = [10, 11, 12].map(|j| j + 19 * side);
        let shoulder = Vec3::new(k * 0.185, 1.435, 0.);
        let elbow = Vec3::new(k * 0.412, 1.25, -0.014);
        let wrist = Vec3::new(k * 0.603, 1.061, 0.028);
        put(upper - 1, Vec3::new(k * 0.049, 1.406, 0.), 3);
        put(upper, shoulder, upper - 1);
        put(lower, elbow, upper);
        put(hand, wrist, lower);
        let d = Vec3::new(k * 0.68, -0.733212, 0.);
        let normal = Vec3::new(-k * 0.733212, -0.68, 0.);
        let digit = |l: f32, v: f32, z: f32| wrist + 0.001 * (d * l + normal * v + Vec3::Z * z);
        for (f, points) in [
            [
                digit(24., 5., 21.),
                digit(43., 11., 43.),
                digit(63., 18., 57.),
            ],
            [
                digit(91., 0., 31.),
                digit(129., 3., 32.),
                digit(152., 10., 33.),
            ],
            [
                digit(96., 0., 10.),
                digit(139., 3., 10.),
                digit(164., 10., 10.),
            ],
            [
                digit(92., 0., -11.),
                digit(132., 3., -12.),
                digit(156., 10., -13.),
            ],
            [
                digit(82., 0., -30.),
                digit(112., 3., -32.),
                digit(131., 10., -34.),
            ],
        ]
        .into_iter()
        .enumerate()
        {
            for (j, p) in points.into_iter().enumerate() {
                let joint = hand + 1 + 3 * f + j;
                put(joint, p, if j == 0 { hand } else { joint - 1 });
            }
        }
        let leg = 47 + 4 * side;
        put(leg, Vec3::new(k * 0.092, 0.91, 0.), 0);
        put(leg + 1, Vec3::new(k * 0.109, 0.51, 0.02), leg);
        put(leg + 2, Vec3::new(k * 0.116, 0.095, 0.), leg + 1);
        put(leg + 3, Vec3::new(k * 0.116, 0.043, 0.183), leg + 2);
    }
    BipSkeleton {
        pos,
        parent,
        rot: vec![Quat::IDENTITY; n],
        present: vec![true; n],
        nodes: vec![],
        node_of: vec![None; n],
        face: Quat::IDENTITY,
    }
}

fn standing_and_seated(sk: &BipSkeleton) -> (Pose, Pose) {
    let idle = pose(sk, crate::CLIP_IDLE, 0.);
    let stand: Pose = sk
        .pos
        .iter()
        .zip(idle)
        .map(|(&p, m)| (m.transform_point3(p), Quat::from_mat4(&m).normalize()))
        .unzip();
    // Sit on both ischia. Solve from level, planted shoes instead of
    // rotating an already flexed standing leg through a fixed angle.
    let mut frame = [Mat4::IDENTITY; 55];
    frame[0] = Mat4::from_translation(Vec3::Y * -0.407) * pivot(sk.pos[0], turn(-0.09, 0., 0.));
    for (j, angle) in [(1, 0.045), (2, 0.117), (3, 0.156), (4, 0.105), (5, 0.04)] {
        frame[j] = joint(frame[j - 1], sk.pos[j], turn(angle, 0., 0.));
    }
    let head = frame[5];
    frame[6..9].fill(head);
    for (side, k) in [1., -1.].into_iter().enumerate() {
        let j = 47 + side * 4;
        let sole = Mat4::from_translation(Vec3::new(0.043 * k, 0., 0.375 - 0.026 * k))
            * pivot(sk.pos[j + 2], turn(0., 0.105 * k, 0.));
        let hip = frame[0].transform_point3(sk.pos[j]);
        frame[j..j + 4].copy_from_slice(&leg(hip, &sk.pos[j..], [sole; 2], k));
        let arm = 10 + side * 19;
        frame[arm - 1] = joint(frame[3], sk.pos[arm - 1], turn(0., -0.13 * k, 0.));
        frame[arm] = joint(frame[arm - 1], sk.pos[arm], turn(-0.12, 0., -0.61 * k));
        frame[arm + 1] = joint(
            frame[arm],
            sk.pos[arm + 1],
            turn(-0.953, -0.27 * k, -0.80 * k),
        );
        let wrist = arm + 2;
        // Turn the palm down about the hand's long axis to rest
        // across the distal thigh without swinging the wrist sideways.
        let wrist_rot = turn(-1.28, -0.34 * k, -0.69 * k);
        let axis = (sk.pos[wrist + 7] - sk.pos[wrist]).normalize();
        frame[wrist] = joint(
            frame[arm + 1],
            sk.pos[wrist],
            wrist_rot * Quat::from_axis_angle(axis, 1.05 * k),
        );
        for finger in wrist + 1..=wrist + 15 {
            frame[finger] = frame[wrist] * idle[wrist].inverse() * idle[finger];
        }
    }
    let seat = sk
        .pos
        .iter()
        .zip(frame)
        .map(|(&p, m)| (m.transform_point3(p), Quat::from_mat4(&m).normalize()))
        .unzip();
    (stand, seat)
}

/// (`--people-alive`) The standing slot as `VARIANTS` loops of `CYCLES` idle
/// cycles each, every loop with its closing frame; standing families pick among
/// them.
fn bake_living(bones: &mut Vec<[f32; 4]>, start: usize, meta: &mut crate::library::Meta, sk: &BipSkeleton, cycle: u32) {
    let slot = crate::CLIP_IDLE as usize;
    let frames = cycle * crate::alive::CYCLES;
    let seconds = meta.clip_seconds[slot] * crate::alive::CYCLES as f32;
    meta.clip_base[slot] = ((bones.len() - start) / (3 * JOINTS.len())) as u32;
    meta.clip_frames[slot] = (frames + 1) * crate::alive::VARIANTS;
    // a whole-slot sweep plays at the right speed; one loop alone is the player's
    meta.clip_seconds[slot] = seconds * crate::alive::VARIANTS as f32;
    meta.motion.player_seconds[slot] = seconds;
    for v in 0..crate::alive::VARIANTS {
        for i in 0..=frames {
            let p = (i % frames) as f32 / frames as f32;
            for mat in living_pose(sk, slot as u32, (p * crate::alive::CYCLES as f32).fract(), life(v, p)) {
                bones.extend((0..3).map(|r| mat.row(r).to_array()));
            }
        }
        for family in [Family::Idle, Family::Wait, Family::Listen] {
            meta.motion.loops[slot].push(LoopMeta {
                family,
                role: format!("living-{v}-{family:?}"),
                first: v * (frames + 1),
                frames,
                seconds,
                ..Default::default()
            });
        }
    }
}

pub(crate) fn bake(lib: &mut Library, vehicle_poses: bool) {
    let sk = bind();
    let meta = &mut lib.meta;
    let cycles = [32, 32, 24, 16];
    meta.clip_seconds = [1.12, 3.8, 2.5, 2.9];
    meta.skeletons = 1;
    meta.people_groups = 1;
    meta.vehicle_poses = vehicle_poses;
    meta.motion.group_bind = vec![sk.pos.iter().map(|p| p.to_array()).collect()];
    meta.motion.group_female = vec![false];
    meta.motion.player_seconds = meta.clip_seconds;
    let start = lib.bones.len();
    // Each standing loop stores a copy of frame zero at the end. Even at
    // the wrap, linear interpolation never reaches the next pose in a slot.
    let living = crate::alive::on();
    for (slot, frames) in cycles.into_iter().enumerate() {
        if living && slot == crate::CLIP_IDLE as usize {
            bake_living(&mut lib.bones, start, meta, &sk, frames);
            continue;
        }
        meta.clip_base[slot] = ((lib.bones.len() - start) / (3 * JOINTS.len())) as u32;
        let count = frames + u32::from(slot != 0);
        meta.clip_frames[slot] = count;
        for i in 0..count {
            for mat in pose(&sk, slot as u32, (i % frames) as f32 / frames as f32) {
                lib.bones.extend((0..3).map(|r| mat.row(r).to_array()));
            }
        }
        let families: &[Family] = match slot {
            1 => &[Family::Idle, Family::Wait, Family::Listen],
            2 => &[Family::Talk],
            3 => &[
                Family::Text,
                Family::Call,
                Family::Photo,
                Family::PhoneBrowse,
            ],
            _ => &[],
        };
        for &family in families {
            meta.motion.loops[slot].push(LoopMeta {
                family,
                role: format!("reference-{family:?}"),
                frames,
                seconds: meta.clip_seconds[slot],
                ..Default::default()
            });
        }
    }
    let (standing, mut seated) = standing_and_seated(&sk);
    let mut store = |p: &Pose| {
        for (j, &origin) in sk.pos.iter().enumerate() {
            let rot = p.1[j];
            let matrix = Mat4::from_rotation_translation(rot, p.0[j] - rot * origin);
            lib.bones.extend((0..3).map(|r| matrix.row(r).to_array()));
        }
    };
    let phone = crate::CLIP_PHONE as usize;
    let first = meta.clip_frames[phone];
    let ground = seated.0[49].y - sk.pos[49].y;
    for point in &mut seated.0 {
        point.y -= ground;
    }
    for _ in 0..2 {
        store(&seated);
    }
    meta.clip_frames[phone] += 2;
    for family in [Family::Sit, Family::SitChair, Family::SitBench] {
        meta.motion.loops[phone].push(LoopMeta {
            family,
            role: format!("reference-{family:?}"),
            first,
            frames: 1,
            seconds: 1.0,
            ..Default::default()
        });
    }
    if vehicle_poses {
        let frames = crate::occupants::bake(&sk, standing, seated);
        assert_eq!(frames.len(), crate::occupants::FRAMES as usize);
        meta.clip_frames[phone] += frames.len() as u32;
        for frame in &frames {
            store(frame);
        }
    }
    meta.motion.slot_frames = meta.clip_frames;
    meta.people_bone_bytes = ((lib.bones.len() - start) * 16) as u64;
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        CLASS_PERSON, GpuAgent, GpuMesh, GpuModel,
        occupants::{FRAMES, Posture},
        rig,
    };

    #[test]
    fn reference_stride_plants_the_stance_foot_and_preserves_leg_lengths() {
        let sk = bind();
        for tick in 0..128 {
            let phase = tick as f32 / 128.;
            let frame = pose(&sk, crate::CLIP_WALK, phase);
            for (hip, offset) in [(47, 0.), (51, 0.5)] {
                let local_phase = (phase + offset).fract();
                for j in [hip, hip + 1] {
                    // A rigid thigh and shin must meet at the knee and
                    // carry the ankle exactly to the planted shoe.
                    let p = sk.pos[j + 1];
                    let gap = frame[j].transform_point3(p) - frame[j + 1].transform_point3(p);
                    assert!(gap.length() < 0.0001, "phase {phase}, joint {j}: {gap:?}");
                }
                let ankle = sk.pos[hip + 2];
                let sole = Vec3::new(ankle.x, 0., 0.);
                let heel = frame[hip + 2].transform_point3(sole - 0.073 * Vec3::Z);
                let toe = frame[hip + 3].transform_point3(sole + 0.205 * Vec3::Z);
                assert!(heel.y > -0.0001 && toe.y > -0.0001);
                if (0.11..0.38).contains(&local_phase) {
                    let at = frame[hip + 2].transform_point3(sole);
                    assert!(at.y.abs() < 0.0001);
                    assert!((at.z + stride() * local_phase - 0.325).abs() < 0.0001);
                } else if (0.73..0.87).contains(&local_phase) {
                    assert!(heel.y.min(toe.y) > 0.02);
                }
            }
        }
    }

    #[test]
    fn reference_browse_keeps_the_screen_facing_the_eyes_through_the_loop() {
        let mut lib = Library::default();
        bake(&mut lib, true);
        lib.meta.people_models.push(0);
        lib.meta.motion.person_group.push(0);
        lib.meta.phone_model = Some(1);
        lib.meshes.push(GpuMesh {
            pad: [0, JOINTS.len() as u32, 0],
            ..Default::default()
        });
        lib.models.push(GpuModel {
            class: CLASS_PERSON,
            ..Default::default()
        });
        let mut a = GpuAgent {
            rot: Quat::from_rotation_y(0.74).to_array(),
            scale: 1.,
            ..Default::default()
        };
        for i in 0..64 {
            (a.clip, a.clip_phase) = lib
                .meta
                .motion
                .sample_loop(Family::PhoneBrowse, "person", 2.9 * i as f64 / 64., 0.)
                .unwrap();
            let ph =
                crate::feed::person_held_phone_instance(&lib, &a, Family::PhoneBrowse).unwrap();
            let joint = |j| rig::joint_at(&lib, &a, j).unwrap();
            let eye = (joint(7) + joint(8)) * 0.5;
            let direction = (eye - Vec3::from(ph.pos)).normalize();
            let screen = Quat::from_array(ph.rot) * Vec3::Z;
            assert!(
                screen.dot(direction) > 0.9,
                "phase {i}: screen {screen}, eyes {direction}"
            );
            let (wrist, fingers, _, _) = rig::right_hand(&lib, &a).unwrap();
            assert!(fingers.dot((wrist - joint(30)).normalize()) > 0.95);
            assert!(wrist.distance(Vec3::from(ph.pos)) < 0.10);
        }
    }

    #[test]
    fn reference_bind_supports_contacts_and_keeps_phone_separate_from_vehicles() {
        for occupied in [false, true] {
            let mut lib = Library::default();
            bake(&mut lib, occupied);
            lib.meta.people_models.push(0);
            lib.meta.motion.person_group.push(0);
            lib.meshes.push(GpuMesh {
                pad: [0, JOINTS.len() as u32, 0],
                ..Default::default()
            });
            lib.models.push(GpuModel {
                class: CLASS_PERSON,
                ..Default::default()
            });
            let mut a = GpuAgent {
                rot: Quat::IDENTITY.to_array(),
                scale: 1.,
                clip: crate::CLIP_IDLE,
                ..Default::default()
            };
            assert!(lib.bones.iter().flatten().all(|v| v.is_finite()));
            assert_eq!(
                lib.bones.len(),
                lib.meta.clip_frames.iter().sum::<u32>() as usize * JOINTS.len() * 3
            );
            for j in 0..JOINTS.len() {
                assert!(rig::joint_at(&lib, &a, j).unwrap().is_finite());
            }
            let head = rig::head(&lib, &a).unwrap();
            // The tag's cranium centre is 15 mm above the eye line.
            assert!((head.centre.y - (1.658 + 0.015)).abs() < 0.005);
            let count = lib.meta.clip_frames[3];
            let first_vehicle = if occupied { count - FRAMES } else { count };
            for family in [Family::Text, Family::Call, Family::Photo, Family::Sit] {
                for time in [0., 0.1, 0.3, 0.9, 1.0, 2.8999, 12.9] {
                    let (slot, phase) = lib
                        .meta
                        .motion
                        .sample_loop(family, "person", time, 0.)
                        .unwrap();
                    assert_eq!(slot, crate::CLIP_PHONE);
                    assert!((phase * count as f32).floor() + 1. < first_vehicle as f32);
                }
            }
            assert_eq!(Posture::Steering(0.).apply(&lib, &mut a), occupied);
            if occupied {
                assert!(rig::joint_at(&lib, &a, 0).unwrap().y < 0.2);
                let mut sample = |phase| {
                    assert!(Posture::Pedal(phase).apply(&lib, &mut a));
                    rig::joint_at(&lib, &a, 49).unwrap()
                };
                assert!(sample(0.).distance(sample(0.5)) > 0.10);
            }
        }
    }
}

#[cfg(test)]
#[test]
fn people_alive_loops_start_and_end_in_the_idle_pose() {
    for v in 0..crate::alive::VARIANTS {
        assert_eq!(life(v, 0.), Life::default());
        assert_eq!(life(v, 0.999_99), Life::default());
        assert!((1..100).any(|i| life(v, i as f32 / 100.) != Life::default()), "{v}");
    }
    let sk = bind();
    let head = |l: Life| living_pose(&sk, crate::CLIP_IDLE, 0.2, l)[5].transform_vector3(Vec3::Z).x;
    assert!(head(life(0, 0.2)) - head(Life::default()) > 0.4);
    let foot = |p: f32| living_pose(&sk, crate::CLIP_IDLE, 0., life(3, p))[49].transform_point3(sk.pos[49]);
    assert!((foot(0.5).x - foot(0.0).x - 0.17).abs() < 0.01 && foot(0.26).y > foot(0.0).y + 0.02);
}

