//! Bake-time edits of a standing loop's poses (`motion::Edit`): what the
//! players' emotes need that no Rocketbox take holds as it is. A pose here
//! is every `rocketbox::JOINTS` entry's position and rotation in the cooked
//! frame (the avatar facing +Z, feet on y = 0), one frame of a loop, before
//! it becomes skinning matrices. Every edit is a rigid turn of a joint and
//! everything hanging from it, so a limb keeps its bone lengths and the
//! skin follows as it follows any take.
//!
//! * `Edit::Wave`: the right arm (clavicle to fingertips) as it is at one
//!   instant of another take, set on this loop's torso (the arm's own local
//!   rotations, so it hangs from wherever the idle's shoulder is), and the
//!   forearm swung about the elbow across the body's front.
//! * `Edit::Point`: the pointing hand's index finger as at bind (straight),
//!   the other fingers and the thumb curled toward the palm, the head and
//!   neck turned toward where the arm points.
//! * `Edit::Selfie`: the right hand reaches out, up and to the side of the face
//!   (an analytic two-bone IK, the elbow down and out), the hand turned so
//!   the palm faces the face with the index side up (a phone held upright
//!   in it, screen toward the face), the fingers round it, the head toward it.
//!
//! Angles and reaches are a person's ordinary ones: a finger's three joints
//! flex up to about 90, 100 and 80 degrees (a loose fist is about 70 / 85 /
//! 50); a selfie is taken at most of an arm's reach (the hand about 0.4 m
//! from the eyes, about their height, off to the side).

use crate::motion::Edit;
use crate::rocketbox::{BipSkeleton, JOINTS};
use glam::{Mat3, Quat, Vec3};

/// A joint's index in `JOINTS` (the names are this crate's own table).
pub fn joint(name: &str) -> usize {
    JOINTS.iter().position(|(b, _)| *b == name).unwrap_or_else(|| panic!("no joint {name}"))
}

/// Interpolate each joint in its parent's frame so bent limbs keep their length.
pub(crate) fn blend(sk: &BipSkeleton, from: &crate::rocketbox::Pose, to: &crate::rocketbox::Pose, t: f32) -> crate::rocketbox::Pose {
    let mut pose = from.clone();
    for (j, parent) in sk.parent.iter().enumerate() {
        if let Some(parent) = *parent {
            let offset = |p: &crate::rocketbox::Pose| p.1[parent].inverse() * (p.0[j] - p.0[parent]);
            let rotation = |p: &crate::rocketbox::Pose| p.1[parent].inverse() * p.1[j];
            pose.0[j] = pose.0[parent] + pose.1[parent] * offset(from).lerp(offset(to), t);
            pose.1[j] = (pose.1[parent] * rotation(from).slerp(rotation(to), t)).normalize();
        } else {
            pose.0[j] = from.0[j].lerp(to.0[j], t);
            pose.1[j] = from.1[j].slerp(to.1[j], t);
        }
    }
    pose
}

pub(crate) fn sole(sk: &BipSkeleton, pose: &crate::rocketbox::Pose, side: Side) -> Vec3 {
    let toe = side.j("Toe0");
    pose.0[toe] - Vec3::Y * sk.pos[toe].y.max(0.015)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Side {
    Left,
    Right,
}

impl Side {
    fn tag(self) -> &'static str {
        match self {
            Side::Left => "L",
            Side::Right => "R",
        }
    }
    /// The palm normal's sign (`hand_frame`): the right hand's is cross(lateral, fingers).
    fn sign(self) -> f32 {
        match self {
            Side::Left => -1.0,
            Side::Right => 1.0,
        }
    }
    pub fn j(self, part: &str) -> usize {
        joint(&format!("Bip01 {} {part}", self.tag()))
    }
}

/// `k` and every joint hanging from it, parents first.
fn subtree(sk: &BipSkeleton, k: usize) -> Vec<usize> {
    let mut out = vec![k];
    let mut i = 0;
    while i < out.len() {
        let p = out[i];
        for c in 0..JOINTS.len() {
            if sk.parent[c] == Some(p) && !out.contains(&c) {
                out.push(c);
            }
        }
        i += 1;
    }
    out
}

/// Turn joint `k` and everything hanging from it by `d` about `pivot`.
pub fn rotate(sk: &BipSkeleton, p: &mut [Vec3], q: &mut [Quat], k: usize, pivot: Vec3, d: Quat) {
    for c in subtree(sk, k) {
        p[c] = pivot + d * (p[c] - pivot);
        q[c] = (d * q[c]).normalize();
    }
}

/// Set `k`'s rotation relative to its parent to `local` (in the bind's
/// terms: identity is the bind's own relation), carrying its subtree.
fn set_local(sk: &BipSkeleton, p: &mut [Vec3], q: &mut [Quat], k: usize, local: Quat) {
    let Some(par) = sk.parent[k] else { return };
    let bind_rel = sk.rot[par].inverse() * sk.rot[k];
    let want = (q[par] * local * bind_rel).normalize();
    let d = (want * q[k].inverse()).normalize();
    let at = p[k];
    rotate(sk, p, q, k, at, d);
}

/// The local rotations of `root`'s subtree (root's own, relative to its
/// parent, included) copied from another pose of the same skeleton.
pub fn copy_chain(sk: &BipSkeleton, p: &mut [Vec3], q: &mut [Quat], src_q: &[Quat], root: usize) {
    for k in subtree(sk, root) {
        let Some(par) = sk.parent[k] else { continue };
        let want = (q[par] * (src_q[par].inverse() * src_q[k])).normalize();
        let d = (want * q[k].inverse()).normalize();
        // The joint itself stays where it hangs from its parent (bind offset in the parent's frame).
        let at = p[par] + q[par] * (sk.rot[par].inverse() * (sk.pos[k] - sk.pos[par]));
        let shift = at - p[k];
        for c in subtree(sk, k) {
            p[c] += shift;
        }
        rotate(sk, p, q, k, at, d);
    }
}

/// The hand's frame: the fingers' direction (wrist to the middle finger's
/// knuckle), the palm normal (toward the palm side) and the lateral axis
/// (pinky to index knuckle).
pub fn hand_frame(p: &[Vec3], side: Side) -> (Vec3, Vec3, Vec3) {
    let h = p[side.j("Hand")];
    let f = (p[side.j("Finger2")] - h).normalize_or(Vec3::NEG_Y);
    let l = (p[side.j("Finger1")] - p[side.j("Finger4")]).normalize_or(Vec3::Z);
    let n = (side.sign() * l.cross(f)).normalize_or(Vec3::X);
    (f, n, f.cross(n).normalize_or(l) * side.sign())
}

/// Flex finger `finger` (0 the thumb .. 4 the pinky) by `deg` at each of its
/// three joints, toward the palm.
pub fn curl(sk: &BipSkeleton, p: &mut [Vec3], q: &mut [Quat], side: Side, finger: usize, deg: [f32; 3]) {
    let names = if finger == 0 { ["Finger0".to_string(), "Finger01".to_string(), "Finger02".to_string()] } else { [format!("Finger{finger}"), format!("Finger{finger}1"), format!("Finger{finger}2")] };
    for (i, n) in names.iter().enumerate() {
        let k = side.j(n);
        let (_, normal, _) = hand_frame(p, side);
        // The segment's direction: to the next joint, or the last segment's own.
        let d = if i < 2 { p[side.j(&names[i + 1])] - p[k] } else { p[k] - p[side.j(&names[i - 1])] };
        let axis = d.normalize_or(Vec3::Y).cross(normal).normalize_or(Vec3::X);
        let at = p[k];
        rotate(sk, p, q, k, at, Quat::from_axis_angle(axis, deg[i].to_radians()));
    }
}

/// A finger's three joints as at bind (the bind hand is open, fingers nearly straight).
pub fn straighten(sk: &BipSkeleton, p: &mut [Vec3], q: &mut [Quat], side: Side, finger: usize) {
    let names = if finger == 0 { ["Finger0".to_string(), "Finger01".to_string(), "Finger02".to_string()] } else { [format!("Finger{finger}"), format!("Finger{finger}1"), format!("Finger{finger}2")] };
    for n in &names {
        set_local(sk, p, q, side.j(n), Quat::IDENTITY);
    }
}

/// Aim the ball of the shoe at a footrest or pedal, bending the knee forwards.
pub(crate) fn plant_shoe(sk: &BipSkeleton, pose: &mut crate::rocketbox::Pose, side: Side, contact: Vec3, sign: f32) {
    let (p, q) = pose;
    let (hip, knee, foot) = (side.j("Thigh"), side.j("Calf"), side.j("Foot"));
    // Toe0 lies near the ball of the shoe, just above the platform.
    let toe = side.j("Toe0");
    let shoe_to_ankle = sk.pos[foot] - sk.pos[toe];
    let target = contact + shoe_to_ankle + Vec3::Y * sk.pos[toe].y.max(0.015);
    let (l1, l2) = (p[hip].distance(p[knee]), p[knee].distance(p[foot]));
    let axis = (target - p[hip]).normalize_or(Vec3::NEG_Y);
    let dist = p[hip]
        .distance(target)
        .clamp((l1 - l2).abs() + 0.001, (l1 + l2) * 0.999);
    let adj = (l1 * l1 + dist * dist - l2 * l2) / (2.0 * dist);
    let pole = Vec3::new(sign * 0.14, 0.0, 1.0);
    let bend = (pole - axis * pole.dot(axis)).normalize_or(Vec3::Z);
    let k = p[hip] + axis * adj + bend * (l1 * l1 - adj * adj).max(0.0).sqrt();
    let at = p[hip];
    let turn = Quat::from_rotation_arc((p[knee] - at).normalize(), (k - at).normalize());
    rotate(sk, p, q, hip, at, turn);
    let at = p[knee];
    let end = p[hip] + axis * dist;
    let turn = Quat::from_rotation_arc((p[foot] - at).normalize(), (end - at).normalize());
    rotate(sk, p, q, knee, at, turn);
    let at = p[foot];
    let level = sk.rot[foot] * q[foot].inverse();
    rotate(sk, p, q, foot, at, level);
}

/// Two-bone IK: the hand of `side` to `target`, the elbow toward `pole`.
pub fn reach(sk: &BipSkeleton, p: &mut [Vec3], q: &mut [Quat], side: Side, target: Vec3, pole: Vec3) {
    let (u, e, h) = (side.j("UpperArm"), side.j("Forearm"), side.j("Hand"));
    let a = (p[e] - p[u]).length();
    let b = (p[h] - p[e]).length();
    let c = (target - p[u]).length().clamp(0.05, (a + b) * 0.999);
    // The elbow's interior angle for that reach.
    let want = ((a * a + b * b - c * c) / (2.0 * a * b)).clamp(-1.0, 1.0).acos();
    let (ue, he) = (p[u] - p[e], p[h] - p[e]);
    let now = ue.angle_between(he);
    let mut axis = ue.cross(he);
    if axis.length_squared() < 1e-8 {
        axis = ue.cross(pole);
    }
    let axis = axis.normalize_or(Vec3::X);
    let pe = p[e];
    rotate(sk, p, q, e, pe, Quat::from_axis_angle(axis, want - now));
    // Aim the arm at the target.
    let pu = p[u];
    let d = Quat::from_rotation_arc((p[h] - pu).normalize(), (target - pu).normalize());
    rotate(sk, p, q, u, pu, d);
    // Swing the elbow about the shoulder-target line toward the pole.
    let w = (target - pu).normalize();
    let flat = |v: Vec3| (v - w * v.dot(w)).normalize_or_zero();
    let (now_e, want_e) = (flat(p[e] - pu), flat(pole));
    if now_e != Vec3::ZERO && want_e != Vec3::ZERO {
        let ang = now_e.angle_between(want_e);
        let sign = if now_e.cross(want_e).dot(w) < 0.0 { -1.0 } else { 1.0 };
        rotate(sk, p, q, u, pu, Quat::from_axis_angle(w, sign * ang));
    }
}

/// Turn the hand of `side` (and the fingers) so its fingers point along
/// `fingers` and its palm faces `normal` (both re-made orthogonal).
pub fn orient_hand(sk: &BipSkeleton, p: &mut [Vec3], q: &mut [Quat], side: Side, fingers: Vec3, normal: Vec3) {
    let h = side.j("Hand");
    let (f0, n0, _) = hand_frame(p, side);
    let n1 = normal.normalize();
    let f1 = (fingers - n1 * fingers.dot(n1)).normalize_or(f0);
    let m0 = Mat3::from_cols(f0, n0, f0.cross(n0));
    let m1 = Mat3::from_cols(f1, n1, f1.cross(n1));
    let d = Quat::from_mat3(&(m1 * m0.transpose())).normalize();
    let at = p[h];
    rotate(sk, p, q, h, at, d);
}

/// Where the face points (the bind faces +Z), from the head's rotation.
fn face_dir(sk: &BipSkeleton, q: &[Quat]) -> Vec3 {
    let hd = joint("Bip01 Head");
    (q[hd] * sk.rot[hd].inverse() * Vec3::Z).normalize_or(Vec3::Z)
}

/// The eyes' midpoint (the head joint's, raised to eye height, where the skeleton has no eyes).
pub fn eyes(p: &[Vec3]) -> Vec3 {
    (p[joint("Bip01 LEye")] + p[joint("Bip01 REye")]) * 0.5
}

/// Turn the neck and head a share `weight` of the way to look at `target`
/// (the turn at most `max_deg`), 40 % at the neck and 60 % at the head.
pub fn look_at(sk: &BipSkeleton, p: &mut [Vec3], q: &mut [Quat], target: Vec3, weight: f32, max_deg: f32) {
    let (neck, head) = (joint("Bip01 Neck"), joint("Bip01 Head"));
    let from = face_dir(sk, q);
    let to = (target - eyes(p)).normalize_or(from);
    let full = Quat::from_rotation_arc(from, to);
    let (axis, ang) = full.to_axis_angle();
    let ang = (ang * weight).min(max_deg.to_radians());
    if ang < 1e-4 {
        return;
    }
    let pn = p[neck];
    rotate(sk, p, q, neck, pn, Quat::from_axis_angle(axis, ang * 0.4));
    let ph = p[head];
    rotate(sk, p, q, head, ph, Quat::from_axis_angle(axis, ang * 0.6));
}

/// The chest's facing, level (the bind faces +Z), and its right.
fn body_frame(sk: &BipSkeleton, q: &[Quat]) -> (Vec3, Vec3) {
    let s2 = joint("Bip01 Spine2");
    let f = q[s2] * sk.rot[s2].inverse() * Vec3::Z;
    let f = Vec3::new(f.x, 0.0, f.z).normalize_or(Vec3::Z);
    (f, f.cross(Vec3::Y))
}

/// Apply `edit` to frame `i` of a closed loop of `n` frames (`layer`: the
/// edit's other take's pose, for the wave).
pub fn apply(sk: &BipSkeleton, edit: &Edit, p: &mut [Vec3], q: &mut [Quat], i: usize, n: usize, layer: Option<&[Quat]>) {
    let u = if n > 1 { i as f32 / (n - 1) as f32 } else { 0.0 };
    match *edit {
        Edit::None => {}
        Edit::Wave { cycles, swing_deg, .. } => {
            let r = Side::Right;
            if let Some(src) = layer {
                copy_chain(sk, p, q, src, r.j("Clavicle"));
            }
            // The forearm swings across the body's front about the elbow.
            let (f, _) = body_frame(sk, q);
            let ang = swing_deg.to_radians() * (std::f32::consts::TAU * cycles as f32 * u).sin();
            let e = r.j("Forearm");
            let pe = p[e];
            rotate(sk, p, q, e, pe, Quat::from_axis_angle(f, ang));
            // A wave is open-handed: the fingers as at bind.
            for k in 1..5 {
                straighten(sk, p, q, r, k);
            }
        }
        Edit::Point => {
            let r = Side::Right;
            straighten(sk, p, q, r, 1);
            for (k, deg) in [(2, [72.0, 88.0, 55.0]), (3, [76.0, 90.0, 55.0]), (4, [80.0, 90.0, 55.0])] {
                curl(sk, p, q, r, k, deg);
            }
            curl(sk, p, q, r, 0, [10.0, 25.0, 20.0]);
            // The gaze along the arm, 3 m out.
            let (sh, hd) = (p[r.j("UpperArm")], p[r.j("Hand")]);
            let dir = (hd - sh).normalize_or(Vec3::Z);
            let target = sh + dir * 3.0;
            look_at(sk, p, q, target, 0.75, 60.0);
        }
        Edit::Selfie => {
            let r = Side::Right;
            let (f, right) = body_frame(sk, q);
            let sh = p[r.j("UpperArm")];
            let reach_m = (p[r.j("Forearm")] - sh).length() + (p[r.j("Hand")] - p[r.j("Forearm")]).length();
            // Out in front, up and to the right: the hand a little over eye
            // height, about 0.4 m from the eyes and 60 degrees off the face's
            // line (the face stays clear of the phone from the front).
            let dir = (f * 0.70 + Vec3::Y * 0.55 + right * 0.46).normalize();
            let target = sh + dir * reach_m * 0.93;
            reach(sk, p, q, r, target, Vec3::NEG_Y * 0.7 + right * 0.7);
            // The palm toward the face, the index side up (a phone upright in it).
            let face = eyes(p);
            let hd = p[r.j("Hand")];
            let normal = (face - hd).normalize_or(-f);
            let lateral = (Vec3::Y - normal * Vec3::Y.dot(normal)).normalize_or(Vec3::Y);
            orient_hand(sk, p, q, r, normal.cross(lateral), normal);
            for k in 1..5 {
                curl(sk, p, q, r, k, [38.0, 42.0, 25.0]);
            }
            curl(sk, p, q, r, 0, [5.0, 12.0, 10.0]);
            let phone = p[r.j("Hand")] + (p[r.j("Finger2")] - p[r.j("Hand")]) * 0.6;
            look_at(sk, p, q, phone, 0.55, 30.0);
        }
        Edit::LieBack => apply_lie_back(sk, p, q, u),
        Edit::LieSide => apply_lie_side(sk, p, q, u),
        Edit::LieStomach => apply_lie_stomach(sk, p, q, u),
        Edit::SitLounge => apply_sit_lounge(sk, p, q, u),
        Edit::SitBench => apply_sit_bench(sk, p, q, u),
        Edit::SitBenchRest => apply_sit_bench_rest(sk, p, q, u),
        Edit::SitBenchPhone => apply_sit_bench_phone(sk, p, q, u),
        Edit::SitDown => apply_sit_down(sk, p, q, u),
        Edit::StandUp => apply_stand_up(sk, p, q, u),
        Edit::LeanWall => apply_lean_wall(sk, p, q, u),
        Edit::PhoneBrowse => apply_phone_browse(sk, p, q, u),
        Edit::FaregateTap => apply_faregate_tap(sk, p, q, u),
        Edit::TvmUse => apply_tvm_use(sk, p, q, u),
    }
}

// ------------------------------------------------------------------ park lounging

/// True torso forward vector in `sk`'s bind space (Rocketbox bind feet are
/// slightly duck-footed so `L Foot -> L Toe0` sits ~14 deg off hip symmetry).
fn bind_forward(sk: &BipSkeleton) -> Vec3 {
    let hl = sk.pos[Side::Left.j("Thigh")] - sk.pos[Side::Right.j("Thigh")];
    let left = Vec3::new(hl.x, 0.0, hl.z).normalize_or(Vec3::X);
    left.cross(Vec3::Y).normalize_or(Vec3::Z)
}

/// Reset `(p, q)` to `sk`'s rigid bind pose, de-yawed so hips/shoulders are
/// strictly aligned to `+-X`, torso faces `+Z`, and pelvis sits at `(0, y, 0)`.
/// Returns `bind_forward(sk)` for anatomical anterior references.
fn reset_canonical(sk: &BipSkeleton, p: &mut [Vec3], q: &mut [Quat]) -> Vec3 {
    let bfwd = bind_forward(sk);
    let de_yaw = Quat::from_rotation_arc(bfwd, Vec3::Z);
    let pelv = joint("Bip01 Pelvis");
    let origin = Vec3::new(sk.pos[pelv].x, 0.0, sk.pos[pelv].z);
    for k in 0..JOINTS.len() {
        p[k] = de_yaw * (sk.pos[k] - origin);
        q[k] = (de_yaw * sk.rot[k]).normalize();
    }
    bfwd
}

/// Rigidly translate every joint by `delta`.
fn translate_all(p: &mut [Vec3], delta: Vec3) {
    for v in p.iter_mut() {
        *v += delta;
    }
}

/// Rotate joint `k` and its subtree about `p[k]` by `deg` degrees around `axis`.
fn rotate_deg(sk: &BipSkeleton, p: &mut [Vec3], q: &mut [Quat], k: usize, axis: Vec3, deg: f32) {
    if deg.abs() < 1e-4 {
        return;
    }
    let ax = axis.normalize_or(Vec3::X);
    let at = p[k];
    rotate(sk, p, q, k, at, Quat::from_axis_angle(ax, deg.to_radians()));
}

/// Smooth closed-loop resting breath wave in `[0, 1]` (inhale ~42%, relaxed exhale ~58%).
/// Periodic over `u in [0, 1]` with `cycles` full breaths so `u = 0` and `u = 1` match identically.
fn breath_wave(u: f32, cycles: f32) -> f32 {
    let t = std::f32::consts::TAU * cycles * u;
    (0.5 - 0.5 * (t + 0.22 * t.sin()).cos()).clamp(0.0, 1.0)
}

/// Two-bone arm IK with soft reach clamp (keeps a subtle >= 7 deg bend so arms
/// never snap straight or hit singular elbow flip). Assumes `p`/`q` start from
/// canonical bind arm where the elbow is pre-flexed ~21-23 deg anatomically.
fn reach_arm(sk: &BipSkeleton, p: &mut [Vec3], q: &mut [Quat], side: Side, target: Vec3, pole: Vec3) {
    let (u, e, h) = (side.j("UpperArm"), side.j("Forearm"), side.j("Hand"));
    let a = (p[e] - p[u]).length();
    let b = (p[h] - p[e]).length();
    let c = (target - p[u]).length().clamp(0.10, (a + b) * 0.992);
    let want = ((a * a + b * b - c * c) / (2.0 * a * b)).clamp(-1.0, 1.0).acos();
    let (ue, he) = (p[u] - p[e], p[h] - p[e]);
    let now = ue.angle_between(he);
    let mut axis = ue.cross(he);
    if axis.length_squared() < 1e-8 {
        axis = ue.cross(pole);
    }
    let axis = axis.normalize_or(Vec3::X);
    let pe = p[e];
    rotate(sk, p, q, e, pe, Quat::from_axis_angle(axis, want - now));
    let pu = p[u];
    let d = Quat::from_rotation_arc((p[h] - pu).normalize_or(Vec3::NEG_Y), (target - pu).normalize_or(Vec3::NEG_Y));
    rotate(sk, p, q, u, pu, d);
    let w = (target - pu).normalize_or(Vec3::NEG_Y);
    let flat = |v: Vec3| (v - w * v.dot(w)).normalize_or_zero();
    let (now_e, want_e) = (flat(p[e] - pu), flat(pole));
    if now_e != Vec3::ZERO && want_e != Vec3::ZERO {
        let ang = now_e.angle_between(want_e);
        let sign = if now_e.cross(want_e).dot(w) < 0.0 { -1.0 } else { 1.0 };
        rotate(sk, p, q, u, pu, Quat::from_axis_angle(w, sign * ang));
    }
}

/// Orient the hand toward `(fingers_want, normal_want)` while sharing 78 % of
/// axial forearm pronation/supination twist onto `Forearm` (keeping elbow and
/// wrist positions fixed) so wrists never pinch like a candy wrapper.
fn orient_hand_smooth(sk: &BipSkeleton, p: &mut [Vec3], q: &mut [Quat], side: Side, fingers_want: Vec3, normal_want: Vec3) {
    let e = side.j("Forearm");
    let h = side.j("Hand");
    let compute_delta = |p: &[Vec3]| -> Quat {
        let (f0, n0, _) = hand_frame(p, side);
        let n1 = normal_want.normalize_or(n0);
        let f1 = (fingers_want - n1 * fingers_want.dot(n1)).normalize_or(f0);
        let m0 = Mat3::from_cols(f0, n0, f0.cross(n0));
        let m1 = Mat3::from_cols(f1, n1, f1.cross(n1));
        Quat::from_mat3(&(m1 * m0.transpose())).normalize()
    };
    let mut d = compute_delta(p);
    if d.w < 0.0 {
        d = -d;
    }
    let a = (p[h] - p[e]).normalize_or(Vec3::Y);
    let proj = a * d.xyz().dot(a);
    let twist = Quat::from_xyzw(proj.x, proj.y, proj.z, d.w);
    if twist.length_squared() > 1e-8 {
        let twist = twist.normalize();
        let ang = 2.0 * twist.xyz().dot(a).atan2(twist.w);
        let pe = p[e];
        rotate(sk, p, q, e, pe, Quat::from_axis_angle(a, ang * 0.85));
    }
    let d2 = compute_delta(p);
    let ph = p[h];
    rotate(sk, p, q, h, ph, d2);
}

/// Relaxed progressive anatomical finger curl (`curl_finger_chain`), scaled by `scale`.
/// `thumb_scale` lets planted-palm poses keep the thumb clear of the ground plane.
fn curl_relaxed_hand_ex(sk: &BipSkeleton, p: &mut [Vec3], q: &mut [Quat], side: Side, scale: f32, thumb_scale: f32) {
    for (f, deg, s) in [
        (1, [18.0, 22.0, 12.0], scale),
        (2, [22.0, 26.0, 14.0], scale),
        (3, [26.0, 30.0, 16.0], scale),
        (4, [30.0, 34.0, 18.0], scale),
        (0, [10.0, 14.0, 8.0], thumb_scale),
    ] {
        curl_finger_chain(sk, p, q, side, f, [deg[0] * s, deg[1] * s, deg[2] * s]);
    }
}

fn curl_relaxed_hand(sk: &BipSkeleton, p: &mut [Vec3], q: &mut [Quat], side: Side, scale: f32) {
    curl_relaxed_hand_ex(sk, p, q, side, scale, scale);
}

/// Canonical bind spine forward pitch in degrees (`< 0` when the bind neck sits
/// behind the pelvis, e.g. `-7.3 deg` on Rocketbox female vs `-1.1 deg` on male).
fn canonical_spine_pitch_deg(p: &[Vec3]) -> f32 {
    let d = p[joint("Bip01 Neck")] - p[joint("Bip01 Pelvis")];
    d.z.atan2(d.y).to_degrees()
}

/// Analytic two-bone leg IK with anatomical kneecap alignment (guarantees the
/// knee bends purely posteriorly toward the hamstring and never twists or flips
/// backwards on either female or male bind skeletons).
fn reach_leg(sk: &BipSkeleton, p: &mut [Vec3], q: &mut [Quat], side: Side, ankle_target: Vec3, knee_pole: Vec3, bind_fwd: Vec3) {
    let (hip, knee, ankle) = (side.j("Thigh"), side.j("Calf"), side.j("Foot"));
    let l1 = (p[knee] - p[hip]).length();
    let l2 = (p[ankle] - p[knee]).length();
    let d = ankle_target - p[hip];
    let dist = d.length().clamp((l1 - l2).abs() + 0.04, (l1 + l2) * 0.995);
    let dn = d.normalize_or(Vec3::NEG_Y);
    let pole = (knee_pole - dn * knee_pole.dot(dn)).normalize_or(Vec3::Z);
    let cos_a = ((l1 * l1 + dist * dist - l2 * l2) / (2.0 * l1 * dist)).clamp(-1.0, 1.0);
    let sin_a = (1.0 - cos_a * cos_a).max(0.0).sqrt();
    let knee_want = p[hip] + dn * (l1 * cos_a) + pole * (l1 * sin_a);
    let ankle_want = p[hip] + dn * dist;

    // 1. Aim thigh toward knee_want.
    let ph = p[hip];
    let thigh_now = (p[knee] - ph).normalize_or(Vec3::NEG_Y);
    let thigh_want = (knee_want - ph).normalize_or(Vec3::NEG_Y);
    rotate(sk, p, q, hip, ph, Quat::from_rotation_arc(thigh_now, thigh_want));

    // 2. Align thigh's anatomical anterior direction (kneecap) with knee_pole.
    let kc_now = q[hip] * sk.rot[hip].inverse() * bind_fwd;
    let flat = |v: Vec3| (v - thigh_want * v.dot(thigh_want)).normalize_or_zero();
    let (kc, kp) = (flat(kc_now), flat(pole));
    if kc != Vec3::ZERO && kp != Vec3::ZERO {
        let ang = kc.angle_between(kp);
        let sign = if kc.cross(kp).dot(thigh_want) < 0.0 { -1.0 } else { 1.0 };
        rotate(sk, p, q, hip, ph, Quat::from_axis_angle(thigh_want, sign * ang));
    }

    // 3. Hinge calf purely in the knee's sagittal flexion plane.
    let pk = p[knee];
    let calf_now = (p[ankle] - pk).normalize_or(Vec3::NEG_Y);
    let calf_want = (ankle_want - pk).normalize_or(Vec3::NEG_Y);
    rotate(sk, p, q, knee, pk, Quat::from_rotation_arc(calf_now, calf_want));
}

/// Orient `side`'s foot so its sole normal (toward shin/head at bind) aligns to
/// `sole_up_want` and its toe direction aligns to `sole_fwd_want`.
fn orient_foot(sk: &BipSkeleton, p: &mut [Vec3], q: &mut [Quat], side: Side, sole_fwd_want: Vec3, sole_up_want: Vec3) {
    let foot = side.j("Foot");
    let toe = side.j("Toe0");
    let df = sk.pos[toe] - sk.pos[foot];
    let bind_sole_fwd = Vec3::new(df.x, 0.0, df.z).normalize_or(Vec3::Z);
    let delta_bind = q[foot] * sk.rot[foot].inverse();
    let u0 = (delta_bind * Vec3::Y).normalize_or(Vec3::Y);
    let f_cur = (delta_bind * bind_sole_fwd).normalize_or(Vec3::Z);
    let f0 = (f_cur - u0 * f_cur.dot(u0)).normalize_or(f_cur);
    let r0 = u0.cross(f0);

    let u1 = sole_up_want.normalize_or(u0);
    let f1 = (sole_fwd_want - u1 * sole_fwd_want.dot(u1)).normalize_or(f0);
    let r1 = u1.cross(f1);

    let m0 = Mat3::from_cols(r0, u0, f0);
    let m1 = Mat3::from_cols(r1, u1, f1);
    let d = Quat::from_mat3(&(m1 * m0.transpose())).normalize();
    let pf = p[foot];
    rotate(sk, p, q, foot, pf, d);
}

/// Arm segment lengths `(upper_arm, forearm)` of `side` from bind positions.
fn arm_lengths(sk: &BipSkeleton, side: Side) -> (f32, f32) {
    let (u, e, h) = (side.j("UpperArm"), side.j("Forearm"), side.j("Hand"));
    ((sk.pos[e] - sk.pos[u]).length(), (sk.pos[h] - sk.pos[e]).length())
}

/// Leg segment lengths `(thigh, calf)` of `side` from bind positions.
fn leg_lengths(sk: &BipSkeleton, side: Side) -> (f32, f32) {
    let (h, k, f) = (side.j("Thigh"), side.j("Calf"), side.j("Foot"));
    ((sk.pos[k] - sk.pos[h]).length(), (sk.pos[f] - sk.pos[k]).length())
}

/// `Edit::LieBack` — Supine cloud-watching resting heavily flat on the blanket (`y = 0`),
/// hands cupped behind the head with elbows settled down onto the blanket, left knee lazily
/// bent up with sole flat on the blanket, right leg stretched heavy and relaxed along the ground.
fn apply_lie_back(sk: &BipSkeleton, p: &mut [Vec3], q: &mut [Quat], u: f32) {
    let bfwd = reset_canonical(sk, p, q);
    let bind_pitch = canonical_spine_pitch_deg(p);
    let tau = std::f32::consts::TAU;
    let br = breath_wave(u, 2.0);
    let gaze_yaw = (tau * u).sin();
    let gaze_pitch = (tau * u + 1.1).sin();

    let (pelv, s0, s1, s2, neck, head) = (
        joint("Bip01 Pelvis"),
        joint("Bip01 Spine"),
        joint("Bip01 Spine1"),
        joint("Bip01 Spine2"),
        joint("Bip01 Neck"),
        joint("Bip01 Head"),
    );

    // 1. Lay pelvis truly flat supine (-90 deg about +X, compensating bind lordosis
    //    so glutes, upper back, shoulder blades, and skull all rest heavily on the blanket).
    rotate_deg(sk, p, q, pelv, Vec3::X, -90.5 - bind_pitch);
    let target_pelv = Vec3::new(0.0, 0.125, 0.04);
    translate_all(p, target_pelv - p[pelv]);

    // 2. Flat grounded supine torso with gentle organic ribcage breathing rise (no ab-crunch lift).
    rotate_deg(sk, p, q, s0, Vec3::X, -0.5);
    rotate_deg(sk, p, q, s1, Vec3::X, 0.6 + 2.0 * br);
    rotate_deg(sk, p, q, s2, Vec3::X, 0.8 + 2.0 * br);

    // 3. Relaxed head cradled gently ~14-18 deg on cupped hands, gazing peacefully at the sky.
    rotate_deg(sk, p, q, neck, Vec3::X, 5.0 + 1.2 * gaze_pitch);
    rotate_deg(sk, p, q, head, Vec3::X, 7.0 + 1.8 * gaze_pitch);
    // Turning head left/right while supine rotates about the body's -Z spine axis.
    rotate_deg(sk, p, q, neck, Vec3::NEG_Z, 4.0 * gaze_yaw);
    rotate_deg(sk, p, q, head, Vec3::NEG_Z, 6.0 * gaze_yaw);

    // 4. Both hands cupped softly behind the head with wide elbows resting DOWN ON the blanket.
    rotate_deg(sk, p, q, Side::Left.j("Clavicle"), Vec3::Y, 17.0);
    rotate_deg(sk, p, q, Side::Left.j("Clavicle"), Vec3::Z, -6.0 + 1.6 * br);
    rotate_deg(sk, p, q, Side::Right.j("Clavicle"), Vec3::Y, -17.0);
    rotate_deg(sk, p, q, Side::Right.j("Clavicle"), Vec3::Z, 6.0 - 1.6 * br);

    let hd = p[head];
    for (side, sx) in [(Side::Left, 1.0f32), (Side::Right, -1.0f32)] {
        let hand_y = (hd.y - 0.095).clamp(0.046, 0.080);
        let hand_target = Vec3::new(hd.x + sx * 0.068, hand_y, hd.z - 0.045);
        // Nearly horizontal outward pole settles both elbows cleanly ON the blanket (y ~ 0.055..0.075 m).
        let elbow_pole = Vec3::new(sx * 0.97, 0.02, -0.22);
        reach_arm(sk, p, q, side, hand_target, elbow_pole);
        // Palms facing up (+Y) cradling the back of the skull, fingers inward.
        let fingers_dir = Vec3::new(-sx * 0.92, 0.12, -0.37);
        orient_hand_smooth(sk, p, q, side, fingers_dir, Vec3::Y);
        curl_relaxed_hand_ex(sk, p, q, side, 0.72 + 0.06 * br, 0.40);
    }

    // 5. Legs: left knee bent lazily up with flat sole on y = 0; right leg stretched
    //    heavy and relaxed along the blanket (soft ~10 deg knee rolled casually outward, heel grounded).
    let (ll1, ll2) = leg_lengths(sk, Side::Left);
    let l_hip = p[Side::Left.j("Thigh")];
    let l_ankle = Vec3::new(l_hip.x + 0.055, sk.pos[Side::Left.j("Foot")].y, l_hip.z + (ll1 + ll2) * 0.62);
    reach_leg(sk, p, q, Side::Left, l_ankle, Vec3::new(0.20, 0.98, 0.0), bfwd);
    orient_foot(sk, p, q, Side::Left, Vec3::new(0.16, 0.0, 0.99), Vec3::Y);

    let (rl1, rl2) = leg_lengths(sk, Side::Right);
    let r_hip = p[Side::Right.j("Thigh")];
    let r_ankle = Vec3::new(r_hip.x - 0.105, 0.074, r_hip.z + (rl1 + rl2) * 0.990);
    reach_leg(sk, p, q, Side::Right, r_ankle, Vec3::new(-0.52, 0.85, 0.0), bfwd);
    let ankle_sway = 0.06 * (tau * u + 0.5).sin();
    orient_foot(
        sk,
        p,
        q,
        Side::Right,
        Vec3::new(-0.38 + ankle_sway, 0.82, 0.42),
        Vec3::new(-0.22, 0.36, -0.91),
    );
}

/// `Edit::LieSide` — Relaxed right-side recline propped cleanly on the right elbow
/// (planted directly beneath the right shoulder, ~90-100 deg bend) and forearm lying
/// flat forward on the blanket, chest & head facing `+Z`, upper left arm draped low
/// along the waist/thigh (no chicken-wing elbow), legs staggered heavy on `y = 0`.
fn apply_lie_side(sk: &BipSkeleton, p: &mut [Vec3], q: &mut [Quat], u: f32) {
    let bfwd = reset_canonical(sk, p, q);
    let tau = std::f32::consts::TAU;
    let br = breath_wave(u, 2.0);
    let gaze_yaw = (tau * u).sin();
    let gaze_pitch = (tau * u + 1.2).sin();

    let (pelv, s0, s1, s2, neck, head) = (
        joint("Bip01 Pelvis"),
        joint("Bip01 Spine"),
        joint("Bip01 Spine1"),
        joint("Bip01 Spine2"),
        joint("Bip01 Neck"),
        joint("Bip01 Head"),
    );

    // 1. Snug right hip cleanly ON the blanket (+83 deg about +Z -> lying on right hip,
    //    gently rolled -6 deg back onto right glute so chest opens toward +Z).
    rotate_deg(sk, p, q, pelv, Vec3::Z, 83.0);
    rotate_deg(sk, p, q, pelv, Vec3::X, -6.0);
    let pelv_y = if (sk.pos[neck] - sk.pos[pelv]).length() > 0.58 { 0.166 } else { 0.156 };
    let target_pelv = Vec3::new(0.08, pelv_y, -0.02);
    translate_all(p, target_pelv - p[pelv]);

    // 2. Smooth lateral curve lifting the ribcage cleanly (~48 deg above ground)
    //    so the right shoulder sits ~24-27 cm above the blanket directly over the right elbow!
    rotate_deg(sk, p, q, s0, Vec3::Z, -14.0);
    rotate_deg(sk, p, q, s1, Vec3::Z, -16.0 - 2.2 * br);
    rotate_deg(sk, p, q, s2, Vec3::Z, -15.0 - 2.2 * br);
    rotate_deg(sk, p, q, s1, Vec3::X, -2.0);
    rotate_deg(sk, p, q, s2, Vec3::X, -2.0);

    // 3. Level neck and head comfortably (~10 deg relaxed tilt) looking out at +Z.
    rotate_deg(sk, p, q, neck, Vec3::Z, -12.0);
    rotate_deg(sk, p, q, head, Vec3::Z, -14.0);
    rotate_deg(sk, p, q, neck, Vec3::Y, 4.5 * gaze_yaw);
    rotate_deg(sk, p, q, head, Vec3::Y, 6.5 * gaze_yaw);
    rotate_deg(sk, p, q, neck, Vec3::X, 1.2 * gaze_pitch);
    rotate_deg(sk, p, q, head, Vec3::X, 1.8 * gaze_pitch);

    // 4. Right arm: supporting elbow planted directly beneath the right shoulder (y = 0.058 m),
    //    humerus nearly vertical, elbow bent ~92-102 deg with forearm flat forward on the blanket.
    rotate_deg(sk, p, q, Side::Right.j("Clavicle"), Vec3::Z, -6.0);
    let (r_upper, r_fore) = arm_lengths(sk, Side::Right);
    let r_sh = p[Side::Right.j("UpperArm")];
    let elbow_y = 0.058;
    let dy = (r_sh.y - elbow_y).clamp(0.05, r_upper * 0.985);
    let horiz = (r_upper * r_upper - dy * dy).max(0.0).sqrt();
    let r_elbow_want = Vec3::new(r_sh.x - horiz * 0.97, r_sh.y - dy, r_sh.z + horiz * 0.24);
    let r_hand_y = 0.048;
    let fdy = r_hand_y - r_elbow_want.y;
    let fhor = (r_fore * r_fore - fdy * fdy).max(0.01).sqrt();
    // Forearm lies flat forward-and-inward on the blanket (~95 deg elbow prop).
    let r_hand_target = Vec3::new(r_elbow_want.x + fhor * 0.56, r_hand_y, r_elbow_want.z + fhor * 0.83);
    reach_arm(sk, p, q, Side::Right, r_hand_target, r_elbow_want - r_sh);
    orient_hand_smooth(sk, p, q, Side::Right, Vec3::new(0.56, 0.0, 0.83), Vec3::NEG_Y);
    curl_relaxed_hand_ex(sk, p, q, Side::Right, 0.32, 0.14);

    // 5. Legs: heavy, staggered relaxed side-recline on the blanket (lower knee soft ~25 deg,
    //    upper leg bent ~55 deg resting forward on the blanket ahead of the lower shin).
    let (rl1, rl2) = leg_lengths(sk, Side::Right);
    let r_hip = p[Side::Right.j("Thigh")];
    let r_ankle = Vec3::new(r_hip.x + (rl1 + rl2) * 0.935, 0.068, r_hip.z + 0.06);
    reach_leg(sk, p, q, Side::Right, r_ankle, Vec3::new(0.0, 0.14, 0.99), bfwd);
    orient_foot(sk, p, q, Side::Right, Vec3::new(0.24, 0.04, 0.97), Vec3::new(-0.92, 0.34, 0.20));

    let (ll1, ll2) = leg_lengths(sk, Side::Left);
    let l_hip = p[Side::Left.j("Thigh")];
    let l_ankle = Vec3::new(l_hip.x + (ll1 + ll2) * 0.70, 0.092, l_hip.z + 0.24);
    reach_leg(sk, p, q, Side::Left, l_ankle, Vec3::new(0.08, 0.06, 0.99), bfwd);
    orient_foot(sk, p, q, Side::Left, Vec3::new(0.32, -0.06, 0.94), Vec3::new(-0.88, 0.42, 0.22));

    // 6. Upper (left) arm: relaxed low along the ribcage/waist with elbow dropped down
    //    beside the side (never poking up!) and hand resting casually along the upper hip/thigh.
    rotate_deg(sk, p, q, Side::Left.j("Clavicle"), Vec3::Z, -10.0 - 1.4 * br);
    let l_knee = p[Side::Left.j("Calf")];
    let thigh_dir = (l_knee - l_hip).normalize_or(Vec3::X);
    let l_hand_target = l_hip.lerp(l_knee, 0.22) + Vec3::new(0.02, 0.095 + 0.008 * br, 0.055);
    let l_elbow_pole = Vec3::new(0.10, -0.35, -0.93);
    reach_arm(sk, p, q, Side::Left, l_hand_target, l_elbow_pole);
    orient_hand_smooth(sk, p, q, Side::Left, thigh_dir, Vec3::new(0.0, -0.82, -0.57));
    curl_relaxed_hand(sk, p, q, Side::Left, 0.80);
}

/// `Edit::LieStomach` — Prone sunbathing on the blanket propped cleanly on both
/// elbows (`y ~ 0.06 m`) and parallel forearms (`y ~ 0.055 m`) at `+Z`, smooth
/// progressive lumbar-to-thoracic arch (zero plank spine / neck kink), gazing
/// comfortably forward/slightly down, with calves lazily raised and alternating.
fn apply_lie_stomach(sk: &BipSkeleton, p: &mut [Vec3], q: &mut [Quat], u: f32) {
    let bfwd = reset_canonical(sk, p, q);
    let bind_pitch = canonical_spine_pitch_deg(p);
    let tau = std::f32::consts::TAU;
    let br = breath_wave(u, 2.0);
    let gaze_yaw = (tau * u).sin();
    let gaze_pitch = (tau * u + 0.9).sin();

    let (pelv, s0, s1, s2, neck, head) = (
        joint("Bip01 Pelvis"),
        joint("Bip01 Spine"),
        joint("Bip01 Spine1"),
        joint("Bip01 Spine2"),
        joint("Bip01 Neck"),
        joint("Bip01 Head"),
    );

    // 1. Ground pelvis and belly flat & heavy on the blanket (+89 deg about +X) so
    //    shoulders stay within easy natural humerus reach of y = 0.06 m on both sexes.
    rotate_deg(sk, p, q, pelv, Vec3::X, 89.0 - bind_pitch * 0.55);
    let pelv_y = if (sk.pos[neck] - sk.pos[pelv]).length() > 0.58 { 0.148 } else { 0.128 };
    let target_pelv = Vec3::new(0.0, pelv_y, -0.10);
    translate_all(p, target_pelv - p[pelv]);

    // 2. Smooth progressive lumbar-to-thoracic cobra arch + calm breathing expansion.
    rotate_deg(sk, p, q, s0, Vec3::X, -7.0);
    rotate_deg(sk, p, q, s1, Vec3::X, -11.5 - 2.2 * br);
    rotate_deg(sk, p, q, s2, Vec3::X, -13.0 - 2.3 * br);

    // 3. Soft natural neck & head lift gazing gently forward/down (~12-16 deg below horizon,
    //    natural for reading a book or chatting across the blanket without any sharp neck kink).
    rotate_deg(sk, p, q, neck, Vec3::X, -19.0 + 1.0 * gaze_pitch);
    rotate_deg(sk, p, q, head, Vec3::X, -21.5 + 1.5 * gaze_pitch);
    rotate_deg(sk, p, q, neck, Vec3::Y, 4.0 * gaze_yaw);
    rotate_deg(sk, p, q, head, Vec3::Y, 6.0 * gaze_yaw);

    // 4. Both elbows planted solidly on the blanket (y = 0.062 m) with forearms lying
    //    parallel to the ground (y = 0.056 m -> hands stay cleanly above grass/blanket!).
    rotate_deg(sk, p, q, Side::Left.j("Clavicle"), Vec3::Y, -10.0);
    rotate_deg(sk, p, q, Side::Right.j("Clavicle"), Vec3::Y, 10.0);
    for (side, sx) in [(Side::Left, 1.0f32), (Side::Right, -1.0f32)] {
        let (upper_len, fore_len) = arm_lengths(sk, side);
        let sh = p[side.j("UpperArm")];
        let elbow_y = 0.062;
        let dy = (sh.y - elbow_y).clamp(0.04, upper_len * 0.94);
        let horiz = (upper_len * upper_len - dy * dy).max(0.0).sqrt();
        // Exact humerus sphere -> elbow plants cleanly at y = 0.062 m on BOTH female & male.
        let elbow_want = Vec3::new(sh.x + sx * horiz * 0.14, sh.y - dy, sh.z + horiz * 0.99);
        let hand_y = 0.056;
        let fdy = hand_y - elbow_want.y;
        let fhor = (fore_len * fore_len - fdy * fdy).max(0.01).sqrt();
        let max_inward = ((elbow_want.x.abs() - 0.072) / fhor).clamp(0.05, 0.48);
        let fwd_comp = (1.0 - max_inward * max_inward).max(0.1).sqrt();
        let hand_target = Vec3::new(elbow_want.x - sx * fhor * max_inward, hand_y, elbow_want.z + fhor * fwd_comp);
        reach_arm(sk, p, q, side, hand_target, elbow_want - sh);
        orient_hand_smooth(sk, p, q, side, Vec3::new(-sx * max_inward, 0.0, fwd_comp), Vec3::NEG_Y);
        curl_relaxed_hand_ex(sk, p, q, side, 0.34, 0.14);
    }

    // 5. Legs: thighs resting flat on blanket, knees at y = 0.088 m, calves bent
    //    lazily upward ~45-70 deg gently alternating in the sun.
    let sway_l = (58.0 + 11.0 * (tau * u).sin()).to_radians();
    let sway_r = (50.0 + 11.0 * (tau * u + 2.3).sin()).to_radians();
    for (side, sx, sway) in [(Side::Left, 1.0f32, sway_l), (Side::Right, -1.0f32, sway_r)] {
        let (l1, l2) = leg_lengths(sk, side);
        let hip = p[side.j("Thigh")];
        let knee_y = 0.088;
        let dx_k = sx * 0.035;
        let dy_k = hip.y - knee_y;
        let dz_k = (l1 * l1 - dx_k * dx_k - dy_k * dy_k).max(0.04).sqrt();
        let knee_want = Vec3::new(hip.x + dx_k, knee_y, hip.z - dz_k);
        let ankle_x = (knee_want.x - sx * 0.035).clamp(-0.35, 0.35);
        let ankle_x = if sx > 0.0 { ankle_x.max(0.085) } else { ankle_x.min(-0.085) };
        let ankle_target = Vec3::new(ankle_x, knee_want.y + l2 * sway.sin(), knee_want.z - l2 * sway.cos());
        reach_leg(sk, p, q, side, ankle_target, Vec3::NEG_Y, bfwd);

        let calf_dir = (p[side.j("Foot")] - p[side.j("Calf")]).normalize_or(Vec3::Y);
        let anterior = (Vec3::NEG_Y - calf_dir * Vec3::NEG_Y.dot(calf_dir)).normalize_or(Vec3::NEG_Y);
        let pf = 34.0f32.to_radians();
        let sole_up = (-calf_dir * pf.cos() + anterior * pf.sin()).normalize();
        let sole_fwd = (anterior * pf.cos() + calf_dir * pf.sin()).normalize();
        orient_foot(sk, p, q, side, sole_fwd, sole_up);
    }
}

/// `Edit::SitLounge` — Classic Dolores Park sit: hips grounded on `y = 0`,
/// torso reclined ~35 deg supported on both palms planted flat behind the hips
/// with softly bent relaxed elbows, left knee drawn up and right leg stretched forward.
fn apply_sit_lounge(sk: &BipSkeleton, p: &mut [Vec3], q: &mut [Quat], u: f32) {
    let bfwd = reset_canonical(sk, p, q);
    let bind_pitch = canonical_spine_pitch_deg(p);
    let tau = std::f32::consts::TAU;
    let br = breath_wave(u, 2.0);
    let gaze_yaw = (tau * u).sin();
    let gaze_pitch = (tau * u + 1.4).sin();

    let (pelv, s0, s1, s2, neck, head) = (
        joint("Bip01 Pelvis"),
        joint("Bip01 Spine"),
        joint("Bip01 Spine1"),
        joint("Bip01 Spine2"),
        joint("Bip01 Neck"),
        joint("Bip01 Head"),
    );

    // 1. Ground seated hips cleanly on blanket and recline ~37 deg back (-X) so both
    //    male & female arms plant palms flat behind hips with soft ~34-44 deg relaxed elbows.
    let pelv_y = if (sk.pos[neck] - sk.pos[pelv]).length() > 0.58 { 0.130 } else { 0.118 };
    rotate_deg(sk, p, q, pelv, Vec3::X, -37.0 - bind_pitch * 0.65);
    let target_pelv = Vec3::new(0.0, pelv_y, 0.02);
    translate_all(p, target_pelv - p[pelv]);

    // 2. Relaxed open chest & visible calm breathing expansion.
    rotate_deg(sk, p, q, s0, Vec3::X, -3.0);
    rotate_deg(sk, p, q, s1, Vec3::X, 1.5 - 2.2 * br);
    rotate_deg(sk, p, q, s2, Vec3::X, 3.0 - 2.2 * br);

    // 3. Counter-pitch neck & head so gaze sits comfortably level toward the view (+Z).
    rotate_deg(sk, p, q, neck, Vec3::X, 16.5 + 1.2 * gaze_pitch);
    rotate_deg(sk, p, q, head, Vec3::X, 17.5 + 1.8 * gaze_pitch);
    rotate_deg(sk, p, q, neck, Vec3::Y, 5.2 * gaze_yaw);
    rotate_deg(sk, p, q, head, Vec3::Y, 7.8 * gaze_yaw);

    // 4. Both arms reaching behind hips with palms planted flat on blanket (y = 0.048 m)
    //    and relaxed soft elbows (~32-40 deg bend, never locked straight!).
    rotate_deg(sk, p, q, Side::Left.j("Clavicle"), Vec3::Y, 12.0);
    rotate_deg(sk, p, q, Side::Left.j("Clavicle"), Vec3::Z, 6.0 + 1.4 * br);
    rotate_deg(sk, p, q, Side::Right.j("Clavicle"), Vec3::Y, -12.0);
    rotate_deg(sk, p, q, Side::Right.j("Clavicle"), Vec3::Z, -6.0 - 1.4 * br);

    for (side, sx) in [(Side::Left, 1.0f32), (Side::Right, -1.0f32)] {
        let (upper_len, fore_len) = arm_lengths(sk, side);
        let reach_r = (upper_len + fore_len) * 0.935;
        let sh = p[side.j("UpperArm")];
        let hand_y = 0.048;
        let dy = (sh.y - hand_y).clamp(0.05, reach_r * 0.95);
        let horiz = (reach_r * reach_r - dy * dy).max(0.0025).sqrt();
        let hand_target = Vec3::new(sh.x + sx * horiz * 0.56, hand_y, sh.z - horiz * 0.83);
        let elbow_pole = Vec3::new(sx * 0.46, 0.18, -0.87);
        reach_arm(sk, p, q, side, hand_target, elbow_pole);
        let fingers_dir = Vec3::new(sx * 0.65, 0.0, -0.76);
        orient_hand_smooth(sk, p, q, side, fingers_dir, Vec3::NEG_Y);
        curl_relaxed_hand_ex(sk, p, q, side, 0.16, 0.10);
    }

    // 5. Legs: left knee casually drawn up (flat foot on y = 0), right leg stretched forward.
    let (ll1, ll2) = leg_lengths(sk, Side::Left);
    let l_hip = p[Side::Left.j("Thigh")];
    let l_ankle = Vec3::new(l_hip.x + 0.085, sk.pos[Side::Left.j("Foot")].y, l_hip.z + (ll1 + ll2) * 0.56);
    reach_leg(sk, p, q, Side::Left, l_ankle, Vec3::new(0.28, 0.96, 0.0), bfwd);
    orient_foot(sk, p, q, Side::Left, Vec3::new(0.24, 0.0, 0.97), Vec3::Y);

    let (rl1, rl2) = leg_lengths(sk, Side::Right);
    let r_hip = p[Side::Right.j("Thigh")];
    let r_ankle = Vec3::new(r_hip.x - 0.105, 0.086, r_hip.z + (rl1 + rl2) * 0.945);
    reach_leg(sk, p, q, Side::Right, r_ankle, Vec3::new(-0.28, 0.96, 0.0), bfwd);
    let ankle_sway = 0.045 * (tau * u + 0.8).sin();
    orient_foot(
        sk,
        p,
        q,
        Side::Right,
        Vec3::new(-0.28 + ankle_sway, 0.86, 0.42),
        Vec3::new(-0.15, 0.38, -0.91),
    );
}

/// Anatomically chain-linked 3-phalanx curl (`Hand -> Finger{f} -> Finger{f}1 -> Finger{f}2`)
/// so the PIP joint (`Finger{f}1`) properly carries the DIP joint (`Finger{f}2`) at exact bind
/// bone lengths without altering `BipSkeleton::parent` for non-rich cooks.
fn curl_finger_chain(sk: &BipSkeleton, p: &mut [Vec3], q: &mut [Quat], side: Side, finger: usize, deg: [f32; 3]) {
    let hand = side.j("Hand");
    let k0 = side.j(&format!("Finger{finger}"));
    let k1 = side.j(&format!("Finger{finger}1"));
    let k2 = side.j(&format!("Finger{finger}2"));
    let (_, normal, _) = hand_frame(p, side);

    // Re-seat the 3-phalanx chain from bind offsets relative to the current hand pose.
    let q_hand = q[hand];
    p[k0] = p[hand] + q_hand * (sk.rot[hand].inverse() * (sk.pos[k0] - sk.pos[hand]));
    q[k0] = (q_hand * (sk.rot[hand].inverse() * sk.rot[k0])).normalize();
    p[k1] = p[k0] + q[k0] * (sk.rot[k0].inverse() * (sk.pos[k1] - sk.pos[k0]));
    q[k1] = (q[k0] * (sk.rot[k0].inverse() * sk.rot[k1])).normalize();
    p[k2] = p[k1] + q[k1] * (sk.rot[k1].inverse() * (sk.pos[k2] - sk.pos[k1]));
    q[k2] = (q[k1] * (sk.rot[k1].inverse() * sk.rot[k2])).normalize();

    let rot_chain = |p: &mut [Vec3], q: &mut [Quat], chain: &[usize], pivot: Vec3, d: Quat| {
        for &c in chain {
            p[c] = pivot + d * (p[c] - pivot);
            q[c] = (d * q[c]).normalize();
        }
    };

    // MCP joint (`k0`, carries k0..k2)
    let dir0 = (p[k1] - p[k0]).normalize_or(Vec3::Y);
    let ax0 = dir0.cross(normal).normalize_or(Vec3::X);
    rot_chain(p, q, &[k0, k1, k2], p[k0], Quat::from_axis_angle(ax0, deg[0].to_radians()));

    // PIP joint (`k1`, carries k1..k2)
    let dir1 = (p[k2] - p[k1]).normalize_or(dir0);
    let ax1 = dir1.cross(normal).normalize_or(ax0);
    rot_chain(p, q, &[k1, k2], p[k1], Quat::from_axis_angle(ax1, deg[1].to_radians()));

    // DIP joint (`k2`, fingertip phalanx)
    let dir2 = (p[k2] - p[k1]).normalize_or(dir1);
    let ax2 = dir2.cross(normal).normalize_or(ax1);
    rot_chain(p, q, &[k2], p[k2], Quat::from_axis_angle(ax2, deg[2].to_radians()));
}

/// (`--npc-life`) Ergonomic curled-finger handset grip for an ear-call hand
/// (`OnPhoneLeft`, `OnPhoneRight`, `Family::Call`): replaces flat open idle
/// fingers with progressive anatomically linked inward curl cradling the smartphone rails.
pub fn apply_phone_call_grip(sk: &BipSkeleton, p: &mut [Vec3], q: &mut [Quat], side: Side) {
    for (k, deg) in [
        (1, [20.0, 34.0, 22.0]),
        (2, [24.0, 38.0, 24.0]),
        (3, [28.0, 42.0, 26.0]),
        (4, [32.0, 44.0, 28.0]),
        (0, [12.0, 18.0, 12.0]),
    ] {
        curl_finger_chain(sk, p, q, side, k, deg);
    }
}

/// (`--npc-life`) Cradle curl for standing texting loops (`Family::Text`):
/// curls both hands when held close together in front of the torso, or only
/// the raised texting hand when the opposite arm hangs relaxed at the side.
pub fn apply_phone_text_grip(sk: &BipSkeleton, p: &mut [Vec3], q: &mut [Quat]) {
    let lw = p[Side::Left.j("Hand")];
    let rw = p[Side::Right.j("Hand")];
    let sides: &[Side] = if (lw - rw).length() < 0.28 {
        &[Side::Left, Side::Right]
    } else if lw.y > rw.y + 0.08 {
        &[Side::Left]
    } else {
        &[Side::Right]
    };
    for &side in sides {
        for (k, deg) in [
            (1, [18.0, 32.0, 20.0]),
            (2, [22.0, 36.0, 22.0]),
            (3, [26.0, 40.0, 24.0]),
            (4, [30.0, 42.0, 26.0]),
            (0, [10.0, 16.0, 12.0]),
        ] {
            curl_finger_chain(sk, p, q, side, k, deg);
        }
    }
}

// ------------------------------------------------------------------ transit bench, wall lean & phone browsing

/// Target bench / office swivel chair seat surface height (m), matching
/// Embarcadero platform benches and Station Agent Booth swivel chairs.
pub const BENCH_SEAT_HEIGHT_M: f32 = 0.455;

/// C2-continuous quintic smootherstep on `[0, 1]` (zero velocity & acceleration at both ends).
fn smootherstep(x: f32) -> f32 {
    let t = x.clamp(0.0, 1.0);
    t * t * t * (t * (t * 6.0 - 15.0) + 10.0)
}

/// True anatomical parent of joint `k` (`Finger{f}2` hangs from `Finger{f}1`,
/// matching `curl_finger_chain` and preserving exact phalanx bone lengths).
fn anatomical_parent(sk: &BipSkeleton, k: usize) -> Option<usize> {
    let name = JOINTS[k].0;
    if name.contains("Finger") && name.ends_with('2') && name.len() >= 15 {
        let pip = format!("{}1", &name[..name.len() - 1]);
        JOINTS.iter().position(|(b, _)| *b == pip).or(sk.parent[k])
    } else {
        sk.parent[k]
    }
}

/// Anatomically exact parent-relative slerp blend between two poses of `sk`:
/// uses `anatomical_parent` and bind offsets so EVERY bone (including curled
/// fingertip phalanges) keeps exact bind length (`< 1e-5` drift) at all `t`.
fn blend_anatomical(
    sk: &BipSkeleton,
    from: &crate::rocketbox::Pose,
    to: &crate::rocketbox::Pose,
    t: f32,
) -> crate::rocketbox::Pose {
    let n = JOINTS.len();
    let mut p = from.0.clone();
    let mut q = from.1.clone();
    // Parents always precede children in `JOINTS`, including `Finger{f}1` before `Finger{f}2`.
    for j in 0..n {
        if let Some(par) = anatomical_parent(sk, j) {
            let r_from = (from.1[par].inverse() * from.1[j]).normalize();
            let mut r_to = (to.1[par].inverse() * to.1[j]).normalize();
            if r_from.dot(r_to) < 0.0 {
                r_to = -r_to;
            }
            let bind_off = sk.rot[par].inverse() * (sk.pos[j] - sk.pos[par]);
            p[j] = p[par] + q[par] * bind_off;
            q[j] = (q[par] * r_from.slerp(r_to, t)).normalize();
        } else {
            p[j] = from.0[j].lerp(to.0[j], t);
            let mut q_to = to.1[j];
            if from.1[j].dot(q_to) < 0.0 {
                q_to = -q_to;
            }
            q[j] = from.1[j].slerp(q_to, t).normalize();
        }
    }
    (p, q)
}

/// Ankle height that plants `side`'s shoe sole flat on `y = 0.0` while keeping
/// both skinned Rocketbox shoe vertices and `sole(sk, pose, side).y` within `< 1 cm` of `y = 0.0`.
fn grounded_ankle_y(sk: &BipSkeleton, side: Side) -> f32 {
    let foot = side.j("Foot");
    let toe = side.j("Toe0");
    // Rocketbox avatars place `Toe0` ~2 mm above the cooked shoe sole (`skin_min_y == 0`),
    // while `sole()` clamps toe clearance to `>= 15 mm`. A capped 5 mm lift keeps the
    // rendered shoe soles flush on the floor (`+4 mm`, zero sinking/hover) and `|sole.y| <= 8 mm`.
    let toe_lift = (0.015 - sk.pos[toe].y).clamp(0.0, 0.005);
    sk.pos[foot].y + toe_lift
}

/// Solve `side`'s leg to a flat shoe sole on `y = 0.0` at `(ankle_x, grounded_ankle_y, ankle_z)`.
fn plant_grounded_foot(
    sk: &BipSkeleton,
    p: &mut [Vec3],
    q: &mut [Quat],
    side: Side,
    ankle_x: f32,
    ankle_z: f32,
    knee_pole: Vec3,
    sole_fwd: Vec3,
    bfwd: Vec3,
) {
    let ankle_y = grounded_ankle_y(sk, side);
    reach_leg(sk, p, q, side, Vec3::new(ankle_x, ankle_y, ankle_z), knee_pole, bfwd);
    orient_foot(sk, p, q, side, sole_fwd, Vec3::Y);
}

/// Natural relaxed upright standing reference pose (`u = 0` of `SitDown`, `u = 1` of `StandUp`):
/// canonical `+Z` facing, soft ~7 deg standing knee micro-bend, flat grounded soles on `y = 0.0`,
/// relaxed hanging arms with ~18 deg elbow bend.
fn apply_stand_ready(sk: &BipSkeleton, p: &mut [Vec3], q: &mut [Quat]) {
    let bfwd = reset_canonical(sk, p, q);
    let bind_pitch = canonical_spine_pitch_deg(p);

    let (pelv, s0, s1, s2, neck, head) = (
        joint("Bip01 Pelvis"),
        joint("Bip01 Spine"),
        joint("Bip01 Spine1"),
        joint("Bip01 Spine2"),
        joint("Bip01 Neck"),
        joint("Bip01 Head"),
    );

    // Slight vertical drop (~5 mm) keeps crisp natural ~10-14 deg standing knees and flat soles on y = 0.0.
    let toe_lift = 0.5
        * ((0.015 - sk.pos[Side::Left.j("Toe0")].y).clamp(0.0, 0.005)
            + (0.015 - sk.pos[Side::Right.j("Toe0")].y).clamp(0.0, 0.005));
    let target_pelv = Vec3::new(0.0, sk.pos[pelv].y + toe_lift - 0.005, 0.0);
    translate_all(p, target_pelv - p[pelv]);

    // Balanced upright spine & level forward gaze.
    rotate_deg(sk, p, q, s0, Vec3::X, -bind_pitch * 0.25);
    rotate_deg(sk, p, q, s1, Vec3::X, -bind_pitch * 0.25);
    rotate_deg(sk, p, q, s2, Vec3::X, -bind_pitch * 0.15);
    rotate_deg(sk, p, q, neck, Vec3::X, bind_pitch * 0.15);
    rotate_deg(sk, p, q, head, Vec3::X, bind_pitch * 0.10);

    // Grounded symmetric stance with flat soles on y = 0.0.
    for (side, sx) in [(Side::Left, 1.0f32), (Side::Right, -1.0f32)] {
        let hip = p[side.j("Thigh")];
        plant_grounded_foot(
            sk,
            p,
            q,
            side,
            hip.x + sx * 0.025,
            0.03,
            Vec3::new(sx * 0.12, 0.0, 0.99),
            Vec3::new(sx * 0.11, 0.0, 0.994),
            bfwd,
        );
    }

    // Relaxed hanging arms with soft ~20 deg elbow bend beside the thighs.
    rotate_deg(sk, p, q, Side::Left.j("Clavicle"), Vec3::Z, 4.0);
    rotate_deg(sk, p, q, Side::Right.j("Clavicle"), Vec3::Z, -4.0);
    for (side, sx) in [(Side::Left, 1.0f32), (Side::Right, -1.0f32)] {
        let (upper_len, fore_len) = arm_lengths(sk, side);
        let sh = p[side.j("UpperArm")];
        let reach_r = (upper_len + fore_len) * 0.962;
        let hand_target = Vec3::new(sh.x + sx * 0.045, sh.y - reach_r * 0.985, sh.z + 0.055);
        let elbow_pole = Vec3::new(sx * 0.35, -0.35, -0.87);
        reach_arm(sk, p, q, side, hand_target, elbow_pole);
        orient_hand_smooth(sk, p, q, side, Vec3::new(-sx * 0.08, -0.96, 0.27).normalize(), Vec3::new(-sx, 0.0, 0.12).normalize());
        curl_relaxed_hand(sk, p, q, side, 0.65);
    }
}

/// Shared seated lower body + upright reclined torso for `Edit::SitBench` and `Edit::SitBenchPhone`:
/// pelvis lowered cleanly for a `0.455 m` seat height (hips slightly aft at `z = -0.11 m`),
/// thighs horizontal forward (`~88-92 deg` hip flexion), knees bent `~92 deg`, shins vertical,
/// and both shoe soles grounded flat on `y = 0.0`.
/// Returns `(bfwd, br, gaze_yaw, gaze_pitch)`.
fn apply_sit_bench_base(sk: &BipSkeleton, p: &mut [Vec3], q: &mut [Quat], u: f32) -> (Vec3, f32, f32, f32) {
    let bfwd = reset_canonical(sk, p, q);
    let bind_pitch = canonical_spine_pitch_deg(p);
    let tau = std::f32::consts::TAU;
    let br = breath_wave(u, 2.0);
    let gaze_yaw = (tau * u).sin();
    let gaze_pitch = (tau * u + 1.1).sin();

    let (pelv, s0, s1, s2) = (
        joint("Bip01 Pelvis"),
        joint("Bip01 Spine"),
        joint("Bip01 Spine1"),
        joint("Bip01 Spine2"),
    );

    // 1. Comfortable upright bench / chair recline (~6 deg back about +X).
    rotate_deg(sk, p, q, pelv, Vec3::X, -6.0 - bind_pitch * 0.45);

    // 2. Lower pelvis cleanly so seated glutes/thighs rest squarely on a 0.455 m bench seat
    //    while keeping horizontal thighs (~88-92 deg) and vertical shins on both female & male rigs.
    let (ll1, ll2) = leg_lengths(sk, Side::Left);
    let (rl1, rl2) = leg_lengths(sk, Side::Right);
    let avg_l2 = 0.5 * (ll2 + rl2);
    let avg_ankle_y = 0.5 * (grounded_ankle_y(sk, Side::Left) + grounded_ankle_y(sk, Side::Right));
    let natural_knee_y = avg_ankle_y + avg_l2;
    // Ischial / glute + trouser underside lies ~0.11-0.12 m below Rocketbox pelvis/thigh centers (cf. `occupants.rs`).
    // Placing hip centers ~0.105 m above the 0.455 m slat top (~0.560 m, softly clamped to vertical-shin
    // knee height + 0.055 m) seats the glutes flush on `0.455 m` with horizontal thighs and flat y = 0 soles.
    let target_hip_y = (BENCH_SEAT_HEIGHT_M + 0.105).clamp(natural_knee_y - 0.025, natural_knee_y + 0.055);
    let thigh_offset_y = 0.5 * (p[Side::Left.j("Thigh")].y + p[Side::Right.j("Thigh")].y) - p[pelv].y;
    let target_pelv = Vec3::new(0.0, target_hip_y - thigh_offset_y, -0.11);
    translate_all(p, target_pelv - p[pelv]);

    // 3. Natural lumbar support & gentle closed-loop chest breathing.
    rotate_deg(sk, p, q, s0, Vec3::X, -1.5);
    rotate_deg(sk, p, q, s1, Vec3::X, 0.5 - 1.6 * br);
    rotate_deg(sk, p, q, s2, Vec3::X, 1.0 - 1.6 * br);

    // 4. Both legs: horizontal forward thighs, ~92 deg knee flexion, vertical shins, flat soles on y = 0.0.
    for (side, sx, l1) in [(Side::Left, 1.0f32, ll1), (Side::Right, -1.0f32, rl1)] {
        let hip = p[side.j("Thigh")];
        // Ankle sits directly below the knee (~92 deg knee bend, shins vertical).
        let ankle_x = hip.x + sx * 0.048;
        let ankle_z = hip.z + l1 * 0.845;
        plant_grounded_foot(
            sk,
            p,
            q,
            side,
            ankle_x,
            ankle_z,
            Vec3::new(sx * 0.14, 0.35, 0.93),
            Vec3::new(sx * 0.10, 0.0, 0.995),
            bfwd,
        );
    }

    (bfwd, br, gaze_yaw, gaze_pitch)
}

/// `Edit::SitBench` — Upright `0.455 m` transit bench / office chair sitting pose:
/// grounded soles on `y = 0.0`, horizontal thighs, ~92 deg knees, upright torso with ~6 deg
/// recline, relaxed forearms/hands resting naturally on thighs/lap, gentle breathing & head glance.
fn apply_sit_bench(sk: &BipSkeleton, p: &mut [Vec3], q: &mut [Quat], u: f32) {
    let (_bfwd, br, gaze_yaw, gaze_pitch) = apply_sit_bench_base(sk, p, q, u);
    let (neck, head) = (joint("Bip01 Neck"), joint("Bip01 Head"));

    // Level forward gaze with calm occasional glance left/right.
    rotate_deg(sk, p, q, neck, Vec3::X, 2.5 + 0.8 * gaze_pitch);
    rotate_deg(sk, p, q, head, Vec3::X, 3.0 + 1.2 * gaze_pitch);
    rotate_deg(sk, p, q, neck, Vec3::Y, 3.2 * gaze_yaw);
    rotate_deg(sk, p, q, head, Vec3::Y, 4.8 * gaze_yaw);

    // Relaxed shoulders & forearms resting comfortably on top of the thighs/lap (~50-65 deg elbows).
    rotate_deg(sk, p, q, Side::Left.j("Clavicle"), Vec3::Z, 4.5 + 1.0 * br);
    rotate_deg(sk, p, q, Side::Right.j("Clavicle"), Vec3::Z, -4.5 - 1.0 * br);
    for (side, sx) in [(Side::Left, 1.0f32), (Side::Right, -1.0f32)] {
        let hip = p[side.j("Thigh")];
        let knee = p[side.j("Calf")];
        let lap_pt = hip.lerp(knee, 0.44);
        // Rest palms comfortably on upper-mid thighs (~0.11 m above thigh bone center -> zero thigh clipping).
        let hand_target = Vec3::new(lap_pt.x - sx * 0.015, lap_pt.y + 0.112 + 0.004 * br, lap_pt.z);
        let elbow_pole = Vec3::new(sx * 0.36, -0.58, -0.73);
        reach_arm(sk, p, q, side, hand_target, elbow_pole);
        let fingers_dir = Vec3::new(-sx * 0.28, -0.18, 0.94).normalize();
        let palm_norm = Vec3::new(-sx * 0.18, -0.96, -0.18).normalize();
        orient_hand_smooth(sk, p, q, side, fingers_dir, palm_norm);
        curl_relaxed_hand(sk, p, q, side, 0.72);
    }
}

/// Seated, resting weight forward with one hand just behind the knee.
/// Keep the bench solve's pelvis, thigh lengths and planted feet intact.
/// The rider lifts their gaze briefly and settles over their hands again.
fn apply_sit_bench_rest(sk: &BipSkeleton, p: &mut [Vec3], q: &mut [Quat], u: f32) {
    let (_, br, glance, nod) = apply_sit_bench_base(sk, p, q, u);
    let lift = glance.max(0.).powi(3);
    let lower = joint("Bip01 Spine");
    let chest = joint("Bip01 Spine1");
    let neck = joint("Bip01 Neck");
    let head = joint("Bip01 Head");
    rotate_deg(sk, p, q, lower, Vec3::X, 16.0 - 3.0 * lift);
    rotate_deg(sk, p, q, chest, Vec3::X, 11.0 + 1.5 * br);
    rotate_deg(sk, p, q, chest, Vec3::Z, 3.0 + 1.5 * nod);
    rotate_deg(sk, p, q, neck, Vec3::X, 5.0 - 5.0 * lift);
    rotate_deg(sk, p, q, head, Vec3::X, 7.0 + 1.5 * nod - 8.0 * lift);
    rotate_deg(sk, p, q, neck, Vec3::Y, 3.0 + 4.0 * glance);
    rotate_deg(sk, p, q, head, Vec3::Y, 5.0 + 9.0 * glance);

    for side in [Side::Left, Side::Right] {
        let sign = side.sign();
        let hip = p[side.j("Thigh")];
        let knee = p[side.j("Calf")];
        let lap = hip.lerp(knee, if side == Side::Left { 0.84 } else { 0.57 + 0.05 * lift });
        let wrist = lap + Vec3::new(sign * 0.034, 0.111, 0.);
        reach_arm(sk, p, q, side, wrist, Vec3::new(-sign * 0.36, -0.42, -0.66));
        let fingers = Vec3::new(sign * 0.30, -0.22, 0.93);
        let palm = Vec3::new(sign * 0.14, -0.96, -0.18);
        orient_hand_smooth(sk, p, q, side, fingers, palm);
        curl_relaxed_hand(sk, p, q, side, 0.79);
    }
}

/// Standing two-hand smartphone browsing upper-arm & thumb-scroll helper.
/// Places the right hand cleanly at `r_hand_target` with palm normal facing the eyes
/// (portrait orientation matching `props::emit_handheld_prop` & `feed::person_held_phone_instance`),
/// left hand supporting the lower-left handset edge, and animated thumb-scroll on `R Finger0`.
fn apply_phone_hands(
    sk: &BipSkeleton,
    p: &mut [Vec3],
    q: &mut [Quat],
    r_hand_target: Vec3,
    u: f32,
    br: f32,
) {
    let tau = std::f32::consts::TAU;
    let scroll = (tau * 2.0 * u).sin();

    // Soft shoulder set forward for comfortable phone holding.
    rotate_deg(sk, p, q, Side::Left.j("Clavicle"), Vec3::Y, -8.0);
    rotate_deg(sk, p, q, Side::Left.j("Clavicle"), Vec3::Z, 3.0 + 0.8 * br);
    rotate_deg(sk, p, q, Side::Right.j("Clavicle"), Vec3::Y, 8.0);
    rotate_deg(sk, p, q, Side::Right.j("Clavicle"), Vec3::Z, -3.0 - 0.8 * br);

    // Right hand: primary smartphone cradle (elbow bent ~90-105 deg tucked comfortably near ribs).
    let r_elbow_pole = Vec3::new(-0.36, -0.86, -0.35);
    reach_arm(sk, p, q, Side::Right, r_hand_target, r_elbow_pole);

    // Palm normal aims directly toward the eyes; fingers run upward-forward along portrait handset Y.
    let r_wrist = p[Side::Right.j("Hand")];
    let to_eyes = (eyes(p) - r_wrist).normalize_or(Vec3::new(0.0, 0.78, -0.62));
    // Ensure palm normal tilts comfortably upward (`y >= 0.55`) so the portrait screen is easy to read
    // and matches `props::emit_handheld_prop`'s `along_fingers` portrait smartphone socket.
    let palm_norm = Vec3::new(to_eyes.x * 0.45, to_eyes.y.max(0.62), to_eyes.z.min(-0.48)).normalize();
    let fingers_dir = (Vec3::Y - palm_norm * Vec3::Y.dot(palm_norm)).normalize_or(Vec3::new(0.0, 0.62, 0.78));
    orient_hand_smooth(sk, p, q, Side::Right, fingers_dir, palm_norm);

    // Ergonomic cradle curl on fingers 1..4 + live thumb-scroll motion on thumb (`Finger0`).
    for (k, deg) in [
        (1, [20.0, 34.0, 22.0]),
        (2, [24.0, 38.0, 24.0]),
        (3, [28.0, 42.0, 26.0]),
        (4, [32.0, 44.0, 28.0]),
    ] {
        curl_finger_chain(sk, p, q, Side::Right, k, deg);
    }
    let thumb_flex = 16.0 + 9.0 * scroll;
    curl_finger_chain(sk, p, q, Side::Right, 0, [thumb_flex * 0.65, thumb_flex, thumb_flex * 0.70]);

    // Left hand: supportive cradle along lower-left side of phone (kept slightly below right wrist
    // so `r_wrist.y >= l_wrist.y` and phone prop attachment unambiguously selects the right hand).
    let l_hand_target = r_hand_target + Vec3::new(0.098, -0.028, 0.014);
    let l_elbow_pole = Vec3::new(0.42, -0.82, -0.38);
    reach_arm(sk, p, q, Side::Left, l_hand_target, l_elbow_pole);
    let l_palm = Vec3::new(-0.55, 0.68, -0.48).normalize();
    let l_fingers = (Vec3::new(-0.35, 0.48, 0.80) - l_palm * Vec3::new(-0.35, 0.48, 0.80).dot(l_palm))
        .normalize_or(Vec3::new(-0.3, 0.5, 0.8));
    orient_hand_smooth(sk, p, q, Side::Left, l_fingers, l_palm);
    for (k, deg) in [
        (1, [22.0, 34.0, 20.0]),
        (2, [26.0, 38.0, 22.0]),
        (3, [30.0, 40.0, 24.0]),
        (4, [34.0, 42.0, 26.0]),
        (0, [10.0, 14.0, 10.0]),
    ] {
        curl_finger_chain(sk, p, q, Side::Left, k, deg);
    }
}

// Offset of the primary wrist from the grip centre, in actor metres.
pub(crate) const SEATED_WRIST_OFFSET: Vec3 = Vec3::new(-0.062, 0.014, 0.010);

/// Portrait screen at a seated reader's lap. Use the same plane for the
/// animated thumb pads and for attaching the handset to the two wrists.
pub(crate) fn seated_phone_frame() -> Quat {
    Quat::from_rotation_x(35.0_f32.to_radians()) * Quat::from_rotation_y(std::f32::consts::PI)
}

// Oppose each thumb across the near face of the phone. Curling toward the
// palm like a finger leaves the thumb sticking out past the side of the hand.
fn oppose_thumb(sk: &BipSkeleton, p: &mut [Vec3], q: &mut [Quat], side: Side, scroll: f32) {
    // Rebuild the chain for reduced rigs whose fingers parent directly to the hand.
    curl_finger_chain(sk, p, q, side, 0, [0.; 3]);
    let thumb = [side.j("Finger0"), side.j("Finger01"), side.j("Finger02")];
    let up = seated_phone_frame() * Vec3::Y;
    let inward = Vec3::X * side.sign();
    for (i, lift) in [0.63 + 0.14 * scroll, 0.30 + 0.18 * scroll].into_iter().enumerate() {
        let at = p[thumb[i]];
        let from = (p[thumb[i + 1]] - at).normalize_or(inward);
        let d = Quat::from_rotation_arc(from, (inward + up * lift).normalize());
        for &j in &thumb[i..] {
            p[j] = at + d * (p[j] - at);
            q[j] = (d * q[j]).normalize();
        }
    }
}

/// `Edit::SitBenchPhone` — Rest the elbows near the ribs, hands just above
/// the lap. The lower thumb supports the handset while the other scrolls.
fn apply_sit_bench_phone(sk: &BipSkeleton, p: &mut [Vec3], q: &mut [Quat], u: f32) {
    let (_, br, gaze_yaw, gaze_pitch) = apply_sit_bench_base(sk, p, q, u);
    let (s1, neck, head) = (joint("Bip01 Spine1"), joint("Bip01 Neck"), joint("Bip01 Head"));
    rotate_deg(sk, p, q, s1, Vec3::X, 8.0 + 0.8 * br);
    rotate_deg(sk, p, q, neck, Vec3::X, 13.0 + 0.8 * gaze_pitch);
    rotate_deg(sk, p, q, head, Vec3::X, 16.0 + 1.2 * gaze_pitch);
    rotate_deg(sk, p, q, neck, Vec3::Y, 1.4 * gaze_yaw);
    rotate_deg(sk, p, q, head, Vec3::Y, 2.2 * gaze_yaw);

    let scroll = (std::f32::consts::TAU * 2.0 * u).sin();
    // Adapt to arm span. A fixed reach nearly straightens the smaller rigs.
    let arm = Side::Right;
    let length = p[arm.j("UpperArm")].distance(p[arm.j("Forearm")])
        + p[arm.j("Forearm")].distance(p[arm.j("Hand")]);
    let grip = p[s1] + Vec3::new(0., -0.014 + 0.006 * br, 0.64 * length);
    for side in [Side::Right, Side::Left] {
        let sign = side.sign();
        let shoulder = side.j("Clavicle");
        rotate_deg(sk, p, q, shoulder, Vec3::Y, sign * 8.0);
        rotate_deg(sk, p, q, shoulder, Vec3::Z, -sign * (3.0 + 0.8 * br));
        let target = grip + sign * SEATED_WRIST_OFFSET;
        let pole = Vec3::new(-sign * 0.25, -0.92, -0.17);
        reach_arm(sk, p, q, side, target, pole);
        let fingers = Vec3::new(sign * 0.16, 0.44, 0.88);
        let palm = Vec3::new(sign * 0.58, 0.69, -0.44);
        orient_hand_smooth(sk, p, q, side, fingers, palm);
        // The adult bind poses differ by up to nine degrees of resting
        // finger flex. Aim the first segment at the back of the handset,
        // passing a quarter of that correction on to the curled fingertips.
        let (_, normal, _) = hand_frame(&sk.pos, side);
        for (k, goal, bend) in [(1, 23., 18.), (2, 34., 22.), (3, 40., 27.), (4, 57., 31.)] {
            let root = side.j(&format!("Finger{k}"));
            let next = side.j(&format!("Finger{k}1"));
            let dir = (sk.pos[next] - sk.pos[root]).normalize_or_zero();
            let rest = dir.dot(normal).clamp(-1., 1.).asin().to_degrees();
            let correction = (goal - rest - bend).clamp(-10., 10.);
            let curl = bend + 0.25 * correction;
            curl_finger_chain(sk, p, q, side, k, [bend + correction, curl + 6., curl * 0.55]);
        }
        oppose_thumb(sk, p, q, side, if side == Side::Right { scroll } else { 0. });
    }
}

/// `Edit::SitDown` — Smooth `0.70 s` multi-frame skeletal transition (`u: 0 -> 1`) from
/// standing idle -> mid-squat forward-torso counterbalance -> `Edit::SitBench(0.0)`:
/// strictly monotonic pelvis descent, exact bone lengths, and grounded soles on `y = 0.0`.
fn apply_sit_down(sk: &BipSkeleton, p: &mut [Vec3], q: &mut [Quat], u: f32) {
    let u = u.clamp(0.0, 1.0);
    if u <= 1e-5 {
        apply_stand_ready(sk, p, q);
        return;
    }
    if u >= 1.0 - 1e-5 {
        apply_sit_bench(sk, p, q, 0.0);
        return;
    }

    let bfwd = bind_forward(sk);
    let mut stand = (p.to_vec(), q.to_vec());
    apply_stand_ready(sk, &mut stand.0, &mut stand.1);
    let mut seat = (p.to_vec(), q.to_vec());
    apply_sit_bench(sk, &mut seat.0, &mut seat.1, 0.0);

    let s = smootherstep(u);
    let (mut bp, mut bq) = blend_anatomical(sk, &stand, &seat, s);

    let (pelv, s0, s1, s2, neck, head) = (
        joint("Bip01 Pelvis"),
        joint("Bip01 Spine"),
        joint("Bip01 Spine1"),
        joint("Bip01 Spine2"),
        joint("Bip01 Neck"),
        joint("Bip01 Head"),
    );

    // Strictly monotonic vertical descent; hips ease aft smoothly as knees flex.
    let aft_s = smootherstep(((u - 0.04) / 0.88).clamp(0.0, 1.0));
    let target_pelv = Vec3::new(
        stand.0[pelv].x + (seat.0[pelv].x - stand.0[pelv].x) * s,
        stand.0[pelv].y + (seat.0[pelv].y - stand.0[pelv].y) * s,
        stand.0[pelv].z + (seat.0[pelv].z - stand.0[pelv].z) * aft_s,
    );
    let shift = target_pelv - bp[pelv];
    translate_all(&mut bp, shift);

    // Natural mid-squat forward trunk counterbalance (+20 deg peak at u ~ 0.5, 0 at ends)
    // with level head stabilization and subtle forward balance arm swing.
    let counter = (std::f32::consts::PI * u).sin().powf(1.35);
    rotate_deg(sk, &mut bp, &mut bq, s0, Vec3::X, 6.0 * counter);
    rotate_deg(sk, &mut bp, &mut bq, s1, Vec3::X, 8.0 * counter);
    rotate_deg(sk, &mut bp, &mut bq, s2, Vec3::X, 6.0 * counter);
    rotate_deg(sk, &mut bp, &mut bq, neck, Vec3::X, -7.0 * counter);
    rotate_deg(sk, &mut bp, &mut bq, head, Vec3::X, -9.0 * counter);
    rotate_deg(sk, &mut bp, &mut bq, Side::Left.j("UpperArm"), Vec3::X, -12.0 * counter);
    rotate_deg(sk, &mut bp, &mut bq, Side::Right.j("UpperArm"), Vec3::X, -12.0 * counter);

    // Lock both shoe soles smoothly onto y = 0.0 throughout the entire descent.
    for (side, sx) in [(Side::Left, 1.0f32), (Side::Right, -1.0f32)] {
        let foot = side.j("Foot");
        let ax = stand.0[foot].x + (seat.0[foot].x - stand.0[foot].x) * s;
        let az = stand.0[foot].z + (seat.0[foot].z - stand.0[foot].z) * s;
        let pole = Vec3::new(sx * (0.12 + 0.02 * s), 0.35 * s, 0.99 - 0.06 * s).normalize();
        let sole_fwd = Vec3::new(sx * (0.11 - 0.01 * s), 0.0, 0.994).normalize();
        plant_grounded_foot(sk, &mut bp, &mut bq, side, ax, az, pole, sole_fwd, bfwd);
    }

    p.copy_from_slice(&bp);
    q.copy_from_slice(&bq);
}

/// `Edit::StandUp` — Smooth `0.65 s` multi-frame skeletal transition (`u: 0 -> 1`) from
/// `Edit::SitBench(0.0)` -> forward-lean weight transfer -> upward leg drive -> standing idle:
/// strictly monotonic pelvis ascent, exact bone lengths, and grounded soles on `y = 0.0`.
fn apply_stand_up(sk: &BipSkeleton, p: &mut [Vec3], q: &mut [Quat], u: f32) {
    let u = u.clamp(0.0, 1.0);
    if u <= 1e-5 {
        apply_sit_bench(sk, p, q, 0.0);
        return;
    }
    if u >= 1.0 - 1e-5 {
        apply_stand_ready(sk, p, q);
        return;
    }

    let bfwd = bind_forward(sk);
    let mut seat = (p.to_vec(), q.to_vec());
    apply_sit_bench(sk, &mut seat.0, &mut seat.1, 0.0);
    let mut stand = (p.to_vec(), q.to_vec());
    apply_stand_ready(sk, &mut stand.0, &mut stand.1);

    // Slower initial hip rise during the forward-lean weight transfer, then crisp upward leg drive.
    let lift_s = smootherstep(u).powf(1.25);
    let (mut bp, mut bq) = blend_anatomical(sk, &seat, &stand, lift_s);

    let (pelv, s0, s1, s2, neck, head) = (
        joint("Bip01 Pelvis"),
        joint("Bip01 Spine"),
        joint("Bip01 Spine1"),
        joint("Bip01 Spine2"),
        joint("Bip01 Neck"),
        joint("Bip01 Head"),
    );

    // Strictly monotonic vertical ascent; hips shift forward over the feet as weight transfers.
    let fwd_s = smootherstep(((u - 0.08) / 0.84).clamp(0.0, 1.0));
    let target_pelv = Vec3::new(
        seat.0[pelv].x + (stand.0[pelv].x - seat.0[pelv].x) * lift_s,
        seat.0[pelv].y + (stand.0[pelv].y - seat.0[pelv].y) * lift_s,
        seat.0[pelv].z + (stand.0[pelv].z - seat.0[pelv].z) * fwd_s,
    );
    let shift = target_pelv - bp[pelv];
    translate_all(&mut bp, shift);

    // Pronounced early nose-over-toes weight-transfer lean (peaks ~u = 0.38, zero at ends).
    let lean_w = (std::f32::consts::PI * u).sin() * (1.0 - 0.42 * u);
    rotate_deg(sk, &mut bp, &mut bq, s0, Vec3::X, 8.5 * lean_w);
    rotate_deg(sk, &mut bp, &mut bq, s1, Vec3::X, 10.5 * lean_w);
    rotate_deg(sk, &mut bp, &mut bq, s2, Vec3::X, 8.0 * lean_w);
    rotate_deg(sk, &mut bp, &mut bq, neck, Vec3::X, -9.0 * lean_w);
    rotate_deg(sk, &mut bp, &mut bq, head, Vec3::X, -11.5 * lean_w);
    rotate_deg(sk, &mut bp, &mut bq, Side::Left.j("UpperArm"), Vec3::X, -11.0 * lean_w);
    rotate_deg(sk, &mut bp, &mut bq, Side::Right.j("UpperArm"), Vec3::X, -11.0 * lean_w);

    // Keep both shoe soles firmly planted flat on y = 0.0 throughout the entire stand-up.
    for (side, sx) in [(Side::Left, 1.0f32), (Side::Right, -1.0f32)] {
        let foot = side.j("Foot");
        let ax = seat.0[foot].x + (stand.0[foot].x - seat.0[foot].x) * lift_s;
        let az = seat.0[foot].z + (stand.0[foot].z - seat.0[foot].z) * lift_s;
        let pole = Vec3::new(sx * (0.14 - 0.02 * lift_s), 0.35 * (1.0 - lift_s), 0.93 + 0.06 * lift_s).normalize();
        let sole_fwd = Vec3::new(sx * (0.10 + 0.01 * lift_s), 0.0, 0.995).normalize();
        plant_grounded_foot(sk, &mut bp, &mut bq, side, ax, az, pole, sole_fwd, bfwd);
    }

    p.copy_from_slice(&bp);
    q.copy_from_slice(&bq);
}

/// `Edit::LeanWall` — Casual subway wall/column lean: pelvis & upper back shifted aft
/// (`-0.08 m` Z toward wall behind avatar), torso reclined `~9 deg`, left leg planted
/// straight/firm and right leg extended forward (`+0.14 m`) with relaxed `~18 deg` knee bend,
/// loosely folded arms across torso, natural breathing & slow head look left/right.
fn apply_lean_wall(sk: &BipSkeleton, p: &mut [Vec3], q: &mut [Quat], u: f32) {
    let bfwd = reset_canonical(sk, p, q);
    let bind_pitch = canonical_spine_pitch_deg(p);
    let tau = std::f32::consts::TAU;
    let br = breath_wave(u, 2.0);
    let gaze_yaw = (tau * u).sin();
    let gaze_pitch = (tau * u + 0.8).sin();

    let (pelv, s0, s1, s2, neck, head) = (
        joint("Bip01 Pelvis"),
        joint("Bip01 Spine"),
        joint("Bip01 Spine1"),
        joint("Bip01 Spine2"),
        joint("Bip01 Neck"),
        joint("Bip01 Head"),
    );

    // 1. Shift pelvis aft (-0.08 m Z toward wall behind avatar) with natural contrapposto weight shift
    //    onto the planted left hip (+10 deg pelvic roll, counter-rolled in lumbar spine so shoulders stay level).
    //    Solve exact hip height from the rig's leg length so the planted leg stands straight (~10-15 deg)
    //    and the forward right leg (+0.14 m ahead) holds a relaxed ~18 deg bend with ZERO foot lift!
    rotate_deg(sk, p, q, pelv, Vec3::X, -9.0 - bind_pitch * 0.45);
    rotate_deg(sk, p, q, pelv, Vec3::Z, 10.0);

    let (ll1, ll2) = leg_lengths(sk, Side::Left);
    let (rl1, rl2) = leg_lengths(sk, Side::Right);
    let l_ankle_y = grounded_ankle_y(sk, Side::Left);
    let r_ankle_y = grounded_ankle_y(sk, Side::Right);
    let l_hip_rel = p[Side::Left.j("Thigh")] - p[pelv];
    let r_hip_rel = p[Side::Right.j("Thigh")] - p[pelv];

    // Feet in world/cooked space: left planted under wall lean (`z = +0.02`), right `+0.14 m` ahead (`z = +0.16`).
    let pelv_x = 0.018f32;
    let pelv_z = -0.08f32;
    let l_dx = 0.025f32;
    let l_dz = 0.02 - (pelv_z + l_hip_rel.z);
    let r_dx = -0.042f32;
    let r_dz = 0.16 - (pelv_z + r_hip_rel.z);

    // Target knee flexion: ~10 deg on planted left leg, ~18 deg on forward right leg.
    // Exact hip-to-ankle distance for flexion `theta`: `sqrt(l1^2 + l2^2 + 2*l1*l2*cos(theta))`.
    let dist_for = |l1: f32, l2: f32, deg: f32| -> f32 {
        (l1 * l1 + l2 * l2 + 2.0 * l1 * l2 * deg.to_radians().cos()).sqrt()
    };
    let max_pelv_y_l = l_ankle_y + (dist_for(ll1, ll2, 10.0).powi(2) - l_dx * l_dx - l_dz * l_dz).max(0.04).sqrt() - l_hip_rel.y;
    let max_pelv_y_r = r_ankle_y + (dist_for(rl1, rl2, 18.0).powi(2) - r_dx * r_dx - r_dz * r_dz).max(0.04).sqrt() - r_hip_rel.y;
    let target_pelv = Vec3::new(pelv_x, max_pelv_y_l.min(max_pelv_y_r), pelv_z);
    translate_all(p, target_pelv - p[pelv]);

    // 2. Relaxed reclined spine counter-rolling the pelvic tilt so shoulders rest square against the wall.
    rotate_deg(sk, p, q, s0, Vec3::Z, -6.0);
    rotate_deg(sk, p, q, s1, Vec3::Z, -4.0);
    rotate_deg(sk, p, q, s0, Vec3::X, -0.8);
    rotate_deg(sk, p, q, s1, Vec3::X, 0.5 - 1.5 * br);
    rotate_deg(sk, p, q, s2, Vec3::X, 1.0 - 1.5 * br);

    // 3. Level forward head gaze with slow casual scan left & right across platform.
    rotate_deg(sk, p, q, neck, Vec3::X, 3.8 + 0.9 * gaze_pitch);
    rotate_deg(sk, p, q, head, Vec3::X, 4.8 + 1.3 * gaze_pitch);
    rotate_deg(sk, p, q, neck, Vec3::Y, 4.5 * gaze_yaw);
    rotate_deg(sk, p, q, head, Vec3::Y, 6.8 * gaze_yaw);

    // 4. Legs: left leg planted solidly; right leg extended +0.14 m forward with relaxed ~18 deg bend.
    let l_hip = p[Side::Left.j("Thigh")];
    plant_grounded_foot(
        sk,
        p,
        q,
        Side::Left,
        l_hip.x + l_dx,
        0.02,
        Vec3::new(0.10, 0.0, 0.995),
        Vec3::new(0.12, 0.0, 0.993),
        bfwd,
    );

    let r_hip = p[Side::Right.j("Thigh")];
    plant_grounded_foot(
        sk,
        p,
        q,
        Side::Right,
        r_hip.x + r_dx,
        0.16,
        Vec3::new(-0.22, 0.0, 0.975),
        Vec3::new(-0.24, 0.0, 0.971),
        bfwd,
    );

    // 5. Loosely folded arms across lower chest with clear Z/Y offset so forearms never intersect.
    rotate_deg(sk, p, q, Side::Left.j("Clavicle"), Vec3::Y, -6.0);
    rotate_deg(sk, p, q, Side::Left.j("Clavicle"), Vec3::Z, 4.0 + 0.8 * br);
    rotate_deg(sk, p, q, Side::Right.j("Clavicle"), Vec3::Y, 6.0);
    rotate_deg(sk, p, q, Side::Right.j("Clavicle"), Vec3::Z, -4.0 - 0.8 * br);

    let chest = p[s1];
    // Left forearm tucked cleanly under/behind right forearm (~85-100 deg elbow bend).
    let l_hand_target = Vec3::new(-0.125, chest.y + 0.095 + 0.005 * br, chest.z + 0.165);
    reach_arm(sk, p, q, Side::Left, l_hand_target, Vec3::new(0.66, -0.72, 0.18));
    orient_hand_smooth(sk, p, q, Side::Left, Vec3::new(-0.92, 0.12, -0.37).normalize(), Vec3::new(-0.10, 0.28, -0.95).normalize());
    curl_relaxed_hand(sk, p, q, Side::Left, 0.78);

    // Right forearm draped casually over left forearm (~80-95 deg elbow bend).
    let r_hand_target = Vec3::new(0.125, chest.y + 0.048 + 0.005 * br, chest.z + 0.212);
    reach_arm(sk, p, q, Side::Right, r_hand_target, Vec3::new(-0.66, -0.74, 0.14));
    orient_hand_smooth(sk, p, q, Side::Right, Vec3::new(0.92, -0.10, -0.38).normalize(), Vec3::new(0.10, -0.35, -0.93).normalize());
    curl_relaxed_hand(sk, p, q, Side::Right, 0.76);
}

/// `Edit::PhoneBrowse` — Standing commuter gazing downward (`~25 deg`) at a smartphone
/// held naturally in front of the lower chest (`~0.32 m` forward, `~95 deg` elbow bend,
/// palm tilted toward eyes for `HeldPropKind::Phone`), subtle thumb-scroll & relaxed weight shift.
fn apply_phone_browse(sk: &BipSkeleton, p: &mut [Vec3], q: &mut [Quat], u: f32) {
    let bfwd = reset_canonical(sk, p, q);
    let bind_pitch = canonical_spine_pitch_deg(p);
    let tau = std::f32::consts::TAU;
    let br = breath_wave(u, 2.0);
    let shift = (tau * u).sin();
    let gaze_pitch = (tau * u + 1.0).sin();

    let (pelv, s0, s1, s2, neck, head) = (
        joint("Bip01 Pelvis"),
        joint("Bip01 Spine"),
        joint("Bip01 Spine1"),
        joint("Bip01 Spine2"),
        joint("Bip01 Neck"),
        joint("Bip01 Head"),
    );

    // 1. Relaxed standing weight shift (±1.6 cm lateral sway) with crisp natural standing knees (~10-14 deg).
    let toe_lift = 0.5
        * ((0.015 - sk.pos[Side::Left.j("Toe0")].y).clamp(0.0, 0.005)
            + (0.015 - sk.pos[Side::Right.j("Toe0")].y).clamp(0.0, 0.005));
    let target_pelv = Vec3::new(0.016 * shift, sk.pos[pelv].y + toe_lift - 0.005, 0.0);
    translate_all(p, target_pelv - p[pelv]);
    rotate_deg(sk, p, q, pelv, Vec3::Z, -1.2 * shift);

    // 2. Subtle relaxed forward upper-spine engagement & ~25 deg downward head gaze at the phone.
    rotate_deg(sk, p, q, s0, Vec3::X, -bind_pitch * 0.25 + 0.8);
    rotate_deg(sk, p, q, s1, Vec3::X, -bind_pitch * 0.20 + 1.6 - 1.4 * br);
    rotate_deg(sk, p, q, s2, Vec3::X, -bind_pitch * 0.10 + 1.8 - 1.4 * br);
    rotate_deg(sk, p, q, neck, Vec3::X, 8.5 + 0.8 * gaze_pitch);
    rotate_deg(sk, p, q, head, Vec3::X, 12.0 + 1.2 * gaze_pitch);
    rotate_deg(sk, p, q, neck, Vec3::Y, 1.2 * shift);
    rotate_deg(sk, p, q, head, Vec3::Y, 1.8 * shift);

    // 3. Grounded relaxed standing stance (slight natural stagger, both soles flat on y = 0.0).
    let l_hip_x = sk.pos[Side::Left.j("Thigh")].x - sk.pos[pelv].x;
    let r_hip_x = sk.pos[Side::Right.j("Thigh")].x - sk.pos[pelv].x;
    plant_grounded_foot(
        sk,
        p,
        q,
        Side::Left,
        l_hip_x.abs() + 0.030,
        0.02,
        Vec3::new(0.14, 0.0, 0.99),
        Vec3::new(0.14, 0.0, 0.99),
        bfwd,
    );
    plant_grounded_foot(
        sk,
        p,
        q,
        Side::Right,
        -r_hip_x.abs() - 0.032,
        0.075,
        Vec3::new(-0.14, 0.0, 0.99),
        Vec3::new(-0.15, 0.0, 0.989),
        bfwd,
    );

    // 4. Right hand holding smartphone ~0.30-0.32 m forward of lower chest, ~95 deg elbow bend,
    //    palm tilted toward eyes, live thumb-scroll, left hand lightly supporting.
    let chest = p[s1];
    let r_hand_target = Vec3::new(-0.045 + 0.008 * shift, chest.y + 0.125 + 0.005 * br, chest.z + 0.295);
    apply_phone_hands(sk, p, q, r_hand_target, u, br);
}

/// `Edit::FaregateTap` — Smooth one-shot (`0.85 s`, `u: 0 -> 1`) commuter Clipper card / phone tap
/// animation at a Next-Gen BART faregate: subtle forward-right lean toward the right-hand console
/// (`-X` in Rocketbox `+Z`-forward space), gaze pitched down toward the glowing blue NFC reader,
/// right arm sweeping cleanly forward & down onto the angled `1.06 m` reader pad (`u ~ 0.36..0.58`),
/// and smooth arm retraction back into walking stance.
fn apply_faregate_tap(sk: &BipSkeleton, p: &mut [Vec3], q: &mut [Quat], u: f32) {
    let bfwd = reset_canonical(sk, p, q);
    let bind_pitch = canonical_spine_pitch_deg(p);

    // Smooth asymmetric reach -> crisp tap dwell -> natural retract bell (`tap in [0..1]`).
    let smooth01 = |t: f32| {
        let t = t.clamp(0.0, 1.0);
        t * t * (3.0 - 2.0 * t)
    };
    let rise = smooth01(u / 0.34);
    let fall = 1.0 - smooth01((u - 0.56) / 0.40);
    let tap = rise * fall;
    // Small tactile dip right during the dwell (`u in 0.36..0.56`) as the card touches the pad.
    let press = smooth01((u - 0.30) / 0.14) * (1.0 - smooth01((u - 0.50) / 0.14));

    let (pelv, s0, s1, s2, neck, head) = (
        joint("Bip01 Pelvis"),
        joint("Bip01 Spine"),
        joint("Bip01 Spine1"),
        joint("Bip01 Spine2"),
        joint("Bip01 Neck"),
        joint("Bip01 Head"),
    );

    let toe_lift = 0.5
        * ((0.015 - sk.pos[Side::Left.j("Toe0")].y).clamp(0.0, 0.005)
            + (0.015 - sk.pos[Side::Right.j("Toe0")].y).clamp(0.0, 0.005));
    // Slight forward + right weight transfer onto the lead foot as the commuter reaches to tap.
    let target_pelv = Vec3::new(-0.024 * tap, sk.pos[pelv].y + toe_lift - 0.012 * tap, 0.045 * tap);
    translate_all(p, target_pelv - p[pelv]);
    rotate_deg(sk, p, q, pelv, Vec3::Y, -4.0 * tap);

    // Natural forward lean + slight right twist toward the right-hand faregate Clipper deck.
    rotate_deg(sk, p, q, s0, Vec3::X, -bind_pitch * 0.25 + 2.2 * tap);
    rotate_deg(sk, p, q, s1, Vec3::X, -bind_pitch * 0.20 + 3.4 * tap);
    rotate_deg(sk, p, q, s2, Vec3::X, -bind_pitch * 0.10 + 2.8 * tap);
    rotate_deg(sk, p, q, s1, Vec3::Y, -4.5 * tap);
    rotate_deg(sk, p, q, s2, Vec3::Y, -4.5 * tap);
    rotate_deg(sk, p, q, neck, Vec3::X, 9.0 * tap + 2.0 * press);
    rotate_deg(sk, p, q, head, Vec3::X, 13.5 * tap + 2.5 * press);
    rotate_deg(sk, p, q, neck, Vec3::Y, -5.5 * tap);
    rotate_deg(sk, p, q, head, Vec3::Y, -7.5 * tap);

    // Grounded stride-pause stance (both soles planted on `y = 0`, right foot slightly forward).
    let l_hip_x = sk.pos[Side::Left.j("Thigh")].x - sk.pos[pelv].x;
    let r_hip_x = sk.pos[Side::Right.j("Thigh")].x - sk.pos[pelv].x;
    plant_grounded_foot(
        sk,
        p,
        q,
        Side::Left,
        l_hip_x.abs() + 0.028,
        -0.055,
        Vec3::new(0.10, 0.0, 0.995),
        Vec3::new(0.10, 0.0, 0.995),
        bfwd,
    );
    plant_grounded_foot(
        sk,
        p,
        q,
        Side::Right,
        -r_hip_x.abs() - 0.032,
        0.105,
        Vec3::new(-0.10, 0.0, 0.995),
        Vec3::new(-0.10, 0.0, 0.995),
        bfwd,
    );

    // Right arm: smooth arc from ready-at-hip to directly over the 1.06 m angled blue Clipper NFC pad!
    rotate_deg(sk, p, q, Side::Right.j("Clavicle"), Vec3::Y, 10.0 * tap);
    rotate_deg(sk, p, q, Side::Right.j("Clavicle"), Vec3::Z, -5.0 * tap);
    let r_sh = p[Side::Right.j("UpperArm")];
    let r_rest = Vec3::new(r_sh.x - 0.02, p[pelv].y + 0.04, r_sh.z + 0.14);
    let r_tap_pos = Vec3::new(r_sh.x - 0.14, (p[pelv].y + 0.14).clamp(0.98, 1.14) - 0.035 * press, r_sh.z + 0.41);
    let r_target = r_rest.lerp(r_tap_pos, tap);
    let r_pole = Vec3::new(-0.55, -0.72, -0.42);
    reach_arm(sk, p, q, Side::Right, r_target, r_pole);

    // Rotate palm face-downward (`palm_norm ~ (0, -0.82, 0.52)`) on tap so phone/Clipper card taps flat on NFC pad.
    let fingers_dir = Vec3::new(-0.26 * tap, -0.22 - 0.16 * press, 0.94).normalize();
    let palm_norm = Vec3::new(0.35 * (1.0 - tap), -0.80 * tap + 0.15 * (1.0 - tap), 0.45 * tap).normalize();
    orient_hand_smooth(sk, p, q, Side::Right, fingers_dir, palm_norm);
    for (k, deg) in [
        (0, [14.0, 20.0, 14.0]),
        (1, [22.0, 34.0, 20.0]),
        (2, [26.0, 38.0, 22.0]),
        (3, [30.0, 40.0, 24.0]),
        (4, [34.0, 42.0, 26.0]),
    ] {
        curl_finger_chain(sk, p, q, Side::Right, k, deg);
    }

    // Left arm: relaxed natural hang with subtle counterbalance swing.
    rotate_deg(sk, p, q, Side::Left.j("Clavicle"), Vec3::Z, 2.0);
    let l_sh = p[Side::Left.j("UpperArm")];
    let l_target = Vec3::new(l_sh.x + 0.045, p[pelv].y - 0.06, l_sh.z + 0.04 - 0.06 * tap);
    reach_arm(sk, p, q, Side::Left, l_target, Vec3::new(0.45, -0.78, -0.44));
    orient_hand_smooth(sk, p, q, Side::Left, Vec3::new(-0.08, -0.94, 0.32).normalize(), Vec3::new(-0.96, -0.10, -0.24).normalize());
    curl_relaxed_hand(sk, p, q, Side::Left, 0.65);
}

/// `Edit::TvmUse` — Looping (`4.0 s`) commuter interacting with a Clipper Ticket Vending Machine:
/// grounded upright stance facing the machine, gaze tracking between the upper touchscreen and lower
/// payment deck, right hand raising cleanly to poke touchscreen buttons (`u ~ 0.25`) and tap/enter PIN (`u ~ 0.70`).
fn apply_tvm_use(sk: &BipSkeleton, p: &mut [Vec3], q: &mut [Quat], u: f32) {
    let bfwd = reset_canonical(sk, p, q);
    let bind_pitch = canonical_spine_pitch_deg(p);
    let tau = std::f32::consts::TAU;
    let br = breath_wave(u, 2.0);
    let sway = (tau * u).sin();

    // Two clean periodic touch/poke pulses (upper screen option at u=0.25, lower keypad/NFC at u=0.72)
    // using periodic cosine bumps so loop endpoints `u = 0.0` and `u = 1.0` match identically!
    let bump = |center: f32, width: f32| -> f32 {
        let mut d = (u - center).abs();
        if d > 0.5 {
            d = 1.0 - d;
        }
        let t = (1.0 - d / width).clamp(0.0, 1.0);
        t * t * (3.0 - 2.0 * t)
    };
    let screen_poke = bump(0.25, 0.16);
    let lower_poke = bump(0.72, 0.16);
    let look_low = bump(0.72, 0.24);

    let (pelv, s0, s1, s2, neck, head) = (
        joint("Bip01 Pelvis"),
        joint("Bip01 Spine"),
        joint("Bip01 Spine1"),
        joint("Bip01 Spine2"),
        joint("Bip01 Neck"),
        joint("Bip01 Head"),
    );

    let toe_lift = 0.5
        * ((0.015 - sk.pos[Side::Left.j("Toe0")].y).clamp(0.0, 0.005)
            + (0.015 - sk.pos[Side::Right.j("Toe0")].y).clamp(0.0, 0.005));
    let target_pelv = Vec3::new(0.014 * sway, sk.pos[pelv].y + toe_lift - 0.004, 0.012 * (screen_poke + lower_poke));
    translate_all(p, target_pelv - p[pelv]);

    rotate_deg(sk, p, q, s0, Vec3::X, -bind_pitch * 0.25 + 1.0);
    rotate_deg(sk, p, q, s1, Vec3::X, -bind_pitch * 0.20 + 1.4 - 1.2 * br);
    rotate_deg(sk, p, q, s2, Vec3::X, -bind_pitch * 0.10 + 1.4 - 1.0 * br);
    rotate_deg(sk, p, q, neck, Vec3::X, 4.0 + 7.5 * look_low);
    rotate_deg(sk, p, q, head, Vec3::X, 6.0 + 9.5 * look_low);
    rotate_deg(sk, p, q, head, Vec3::Y, -4.0 * sway);

    let l_hip_x = sk.pos[Side::Left.j("Thigh")].x - sk.pos[pelv].x;
    let r_hip_x = sk.pos[Side::Right.j("Thigh")].x - sk.pos[pelv].x;
    plant_grounded_foot(
        sk,
        p,
        q,
        Side::Left,
        l_hip_x.abs() + 0.036,
        0.00,
        Vec3::new(0.12, 0.0, 0.99),
        Vec3::new(0.12, 0.0, 0.99),
        bfwd,
    );
    plant_grounded_foot(
        sk,
        p,
        q,
        Side::Right,
        -r_hip_x.abs() - 0.036,
        0.04,
        Vec3::new(-0.12, 0.0, 0.99),
        Vec3::new(-0.12, 0.0, 0.99),
        bfwd,
    );

    // Right arm: raised ready at screen/panel height, smoothly poking upper touchscreen then lower keypad/NFC!
    rotate_deg(sk, p, q, Side::Right.j("Clavicle"), Vec3::Y, 9.0);
    let chest = p[s2];
    let ready = Vec3::new(-0.11, chest.y - 0.04 + 0.006 * br, chest.z + 0.28);
    let hi_touch = Vec3::new(-0.07, chest.y + 0.07, chest.z + 0.42);
    let lo_touch = Vec3::new(-0.14, chest.y - 0.18, chest.z + 0.40);
    let r_target = ready + (hi_touch - ready) * screen_poke + (lo_touch - ready) * lower_poke;
    reach_arm(sk, p, q, Side::Right, r_target, Vec3::new(-0.42, -0.82, -0.38));
    let fingers_dir = Vec3::new(0.05, 0.18 - 0.28 * look_low, 0.96).normalize();
    let palm_norm = Vec3::new(0.32, -0.88, -0.34).normalize();
    orient_hand_smooth(sk, p, q, Side::Right, fingers_dir, palm_norm);
    // Pointing index finger (`Finger1` straight, `Finger2..4` gently curled).
    curl_finger_chain(sk, p, q, Side::Right, 0, [18.0, 22.0, 14.0]);
    curl_finger_chain(sk, p, q, Side::Right, 1, [4.0, 6.0, 4.0]);
    for k in 2..=4 {
        curl_finger_chain(sk, p, q, Side::Right, k, [44.0, 62.0, 42.0]);
    }

    // Left arm: relaxed natural hang beside hip.
    let l_sh = p[Side::Left.j("UpperArm")];
    let l_target = Vec3::new(l_sh.x + 0.04, p[pelv].y - 0.05, l_sh.z + 0.05);
    reach_arm(sk, p, q, Side::Left, l_target, Vec3::new(0.45, -0.78, -0.44));
    orient_hand_smooth(sk, p, q, Side::Left, Vec3::new(-0.08, -0.94, 0.32).normalize(), Vec3::new(-0.96, -0.10, -0.24).normalize());
    curl_relaxed_hand(sk, p, q, Side::Left, 0.68);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::motion::{self, Edit, Family};
    use crate::rocketbox::{self, BakeSrc, BipSkeleton, JOINTS};
    use glam::Vec4;

    /// Build a realistic 55-joint adult `BipSkeleton` at canonical T/A-pose facing `+Z`,
    /// feet flat on `y = 0.0`, so core kinematic invariants run even without external GLBs.
    fn synthetic_adult_skeleton() -> BipSkeleton {
        let n = JOINTS.len();
        let mut pos = vec![Vec3::ZERO; n];
        let rot = vec![Quat::IDENTITY; n];
        let present = vec![true; n];
        let mut parent = vec![None; n];

        let mut set = |name: &str, par: Option<&str>, v: Vec3| {
            let k = joint(name);
            pos[k] = v;
            parent[k] = par.map(joint);
        };

        set("Bip01 Pelvis", None, Vec3::new(0.0, 0.94, 0.0));
        set("Bip01 Spine", Some("Bip01 Pelvis"), Vec3::new(0.0, 1.04, 0.0));
        set("Bip01 Spine1", Some("Bip01 Spine"), Vec3::new(0.0, 1.19, 0.0));
        set("Bip01 Spine2", Some("Bip01 Spine1"), Vec3::new(0.0, 1.35, 0.0));
        set("Bip01 Neck", Some("Bip01 Spine2"), Vec3::new(0.0, 1.47, 0.0));
        set("Bip01 Head", Some("Bip01 Neck"), Vec3::new(0.0, 1.56, 0.0));
        set("Bip01 MJaw", Some("Bip01 Head"), Vec3::new(0.0, 1.55, 0.06));
        set("Bip01 LEye", Some("Bip01 Head"), Vec3::new(0.032, 1.63, 0.095));
        set("Bip01 REye", Some("Bip01 Head"), Vec3::new(-0.032, 1.63, 0.095));

        for (tag, sx) in [("L", 1.0f32), ("R", -1.0f32)] {
            let jn = |part: &str| format!("Bip01 {tag} {part}");
            set(&jn("Clavicle"), Some("Bip01 Spine2"), Vec3::new(sx * 0.06, 1.42, 0.0));
            set(&jn("UpperArm"), Some(&jn("Clavicle")), Vec3::new(sx * 0.18, 1.42, 0.0));
            // Slight anatomical pre-bend at elbow (~15 deg forward) matching Rocketbox bind.
            set(&jn("Forearm"), Some(&jn("UpperArm")), Vec3::new(sx * 0.21, 1.14, -0.02));
            set(&jn("Hand"), Some(&jn("Forearm")), Vec3::new(sx * 0.22, 0.88, 0.03));

            let finger_z = [0.055, 0.035, 0.010, -0.015, -0.038];
            for f in 0..5 {
                let base = Vec3::new(sx * 0.225, 0.80, 0.03 + finger_z[f]);
                let f0 = format!("Finger{f}");
                let f1 = format!("Finger{f}1");
                let f2 = format!("Finger{f}2");
                set(&jn(&f0), Some(&jn("Hand")), base);
                set(&jn(&f1), Some(&jn(&f0)), base + Vec3::new(0.0, -0.032, 0.0));
                // Match Rocketbox `joint_parent` (`Finger{f}2` lists `Finger{f}` as sk.parent).
                set(&jn(&f2), Some(&jn(&f0)), base + Vec3::new(0.0, -0.058, 0.0));
            }

            set(&jn("Thigh"), Some("Bip01 Pelvis"), Vec3::new(sx * 0.095, 0.91, 0.0));
            set(&jn("Calf"), Some(&jn("Thigh")), Vec3::new(sx * 0.095, 0.50, 0.01));
            set(&jn("Foot"), Some(&jn("Calf")), Vec3::new(sx * 0.095, 0.095, 0.0));
            set(&jn("Toe0"), Some(&jn("Foot")), Vec3::new(sx * 0.095, 0.022, 0.145));
        }

        BipSkeleton {
            pos,
            rot,
            present,
            parent,
            nodes: Vec::new(),
            node_of: vec![None; n],
            face: Quat::IDENTITY,
        }
    }

    fn max_bone_length_error(sk: &BipSkeleton, p: &[Vec3]) -> (f32, &'static str) {
        let mut max_err = 0.0f32;
        let mut worst = "";
        for k in 0..JOINTS.len() {
            if let Some(par) = anatomical_parent(sk, k) {
                let l0 = (sk.pos[k] - sk.pos[par]).length();
                let l1 = (p[k] - p[par]).length();
                let err = (l1 - l0).abs();
                if err > max_err {
                    max_err = err;
                    worst = JOINTS[k].0;
                }
            }
        }
        (max_err, worst)
    }

    fn knee_bend_deg(p: &[Vec3], side: Side) -> f32 {
        let h = p[side.j("Thigh")];
        let k = p[side.j("Calf")];
        let a = p[side.j("Foot")];
        (k - h).normalize().angle_between((a - k).normalize()).to_degrees()
    }

    fn elbow_bend_deg(p: &[Vec3], side: Side) -> f32 {
        let u = p[side.j("UpperArm")];
        let e = p[side.j("Forearm")];
        let h = p[side.j("Hand")];
        (e - u).normalize().angle_between((h - e).normalize()).to_degrees()
    }

    fn head_down_pitch_deg(sk: &BipSkeleton, q: &[Quat]) -> f32 {
        let hd = joint("Bip01 Head");
        let fwd = (q[hd] * sk.rot[hd].inverse() * Vec3::Z).normalize();
        (-fwd.y).clamp(-1.0, 1.0).asin().to_degrees()
    }

    #[test]
    fn transit_poses_preserve_bone_lengths_soles_and_monotonic_transitions_synthetic() {
        let sk = synthetic_adult_skeleton();
        let edits = [
            ("sit-bench", Edit::SitBench, true),
            ("sit-bench-rest", Edit::SitBenchRest, true),
            ("sit-bench-phone", Edit::SitBenchPhone, true),
            ("sit-down", Edit::SitDown, false),
            ("stand-up", Edit::StandUp, false),
            ("lean-wall", Edit::LeanWall, true),
            ("phone-browse", Edit::PhoneBrowse, true),
            ("faregate-tap", Edit::FaregateTap, false),
            ("tvm-use", Edit::TvmUse, true),
        ];

        for (name, edit, is_loop) in edits {
            let n = 25usize;
            let mut frames: Vec<crate::rocketbox::Pose> = Vec::with_capacity(n);
            for i in 0..n {
                let mut p = sk.pos.clone();
                let mut q = sk.rot.clone();
                apply(&sk, &edit, &mut p, &mut q, i, n, None);
                for k in 0..JOINTS.len() {
                    assert!(p[k].is_finite() && q[k].is_finite(), "{name} f={i} non-finite joint {}", JOINTS[k].0);
                }
                let (err, worst) = max_bone_length_error(&sk, &p);
                assert!(err < 1e-4, "{name} f={i}: bone length drift {err:.6} m at {worst}");

                let pose = (p, q);
                let sl = sole(&sk, &pose, Side::Left);
                let sr = sole(&sk, &pose, Side::Right);
                assert!(sl.y.abs() < 0.012, "{name} f={i}: left sole y={:.4}", sl.y);
                assert!(sr.y.abs() < 0.012, "{name} f={i}: right sole y={:.4}", sr.y);
                frames.push(pose);
            }

            if is_loop {
                let seam = (0..JOINTS.len())
                    .map(|k| (frames[0].0[k] - frames[n - 1].0[k]).length())
                    .fold(0.0f32, f32::max);
                assert!(seam < 1e-4, "{name}: loop seam {seam:.6} m");
            }

            let mid = &frames[n / 2];
            let pelv = joint("Bip01 Pelvis");
            match edit {
                Edit::SitBench => {
                    let hip_y = 0.5 * (mid.0[Side::Left.j("Thigh")].y + mid.0[Side::Right.j("Thigh")].y);
                    assert!((0.48..0.57).contains(&hip_y), "sit-bench hip_y={hip_y:.3}");
                    assert!(mid.0[pelv].z < -0.05, "sit-bench pelvis should sit aft ({:.3})", mid.0[pelv].z);
                    let kb_l = knee_bend_deg(&mid.0, Side::Left);
                    let kb_r = knee_bend_deg(&mid.0, Side::Right);
                    assert!((82.0..104.0).contains(&kb_l) && (82.0..104.0).contains(&kb_r), "sit-bench knees ({kb_l:.1}, {kb_r:.1})");
                }
                Edit::SitBenchRest => {
                    let mut p = sk.pos.clone();
                    let mut q = sk.rot.clone();
                    apply_sit_bench(&sk, &mut p, &mut q, 0.);
                    for (rest, _) in &frames {
                        assert!(rest[pelv].distance(p[pelv]) < 0.001);
                        for side in [Side::Left, Side::Right] {
                            for bone in ["Calf", "Foot", "Toe0"] {
                                assert!(rest[side.j(bone)].distance(p[side.j(bone)]) < 0.001);
                            }
                        }
                        let knee = rest[Side::Left.j("Calf")];
                        let eye = eyes(rest);
                        assert!(eye.z > eyes(&p).z + 0.13, "no forward weight shift");
                        assert!(eye.z < knee.z + 0.03 && eye.y > knee.y + 0.42, "lean enters the aisle");
                        assert!(rest[Side::Left.j("Hand")].z > rest[Side::Right.j("Hand")].z + 0.05);
                    }
                }
                Edit::SitBenchPhone => {
                    let pitch = head_down_pitch_deg(&sk, &mid.1);
                    assert!((16.0..38.0).contains(&pitch), "sit-bench-phone head pitch={pitch:.1} deg");
                    let (_, palm_n, _) = hand_frame(&mid.0, Side::Right);
                    let to_eyes = (eyes(&mid.0) - mid.0[Side::Right.j("Hand")]).normalize();
                    assert!(palm_n.dot(to_eyes) > 0.72, "sit-bench-phone palm should face eyes (dot={:.2})", palm_n.dot(to_eyes));
                    let mut scroll = Vec::new();
                    for (p, _) in &frames {
                        let wrist = p[Side::Right.j("Hand")];
                        let other = p[Side::Left.j("Hand")];
                        assert!(wrist.y < p[joint("Bip01 Spine1")].y + 0.03, "phone held too high");
                        assert!((wrist - other).distance(2.0 * SEATED_WRIST_OFFSET) < 0.003);
                        for side in [Side::Left, Side::Right] {
                            let thumb = p[side.j("Finger02")] - p[side.j("Finger0")];
                            assert!(thumb.x * side.sign() > 0.025, "thumb points away from the screen");
                        }
                        let tip = p[Side::Right.j("Finger02")] - wrist;
                        scroll.push(tip.dot(seated_phone_frame() * Vec3::Y));
                    }
                    let lo = scroll.iter().copied().fold(f32::INFINITY, f32::min);
                    let hi = scroll.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                    assert!(hi - lo > 0.008, "seated thumb did not scroll");
                }
                Edit::LeanWall => {
                    assert!((mid.0[pelv].z + 0.08).abs() < 0.02, "lean-wall pelvis z={:.3}", mid.0[pelv].z);
                    assert!(mid.0[Side::Right.j("Foot")].z > mid.0[Side::Left.j("Foot")].z + 0.10, "lean-wall right foot should extend forward");
                    let kb_r = knee_bend_deg(&mid.0, Side::Right);
                    assert!((10.0..32.0).contains(&kb_r), "lean-wall forward knee bend={kb_r:.1} deg");
                }
                Edit::PhoneBrowse => {
                    let pitch = head_down_pitch_deg(&sk, &mid.1);
                    assert!((18.0..38.0).contains(&pitch), "phone-browse head pitch={pitch:.1} deg");
                    let eb_r = elbow_bend_deg(&mid.0, Side::Right);
                    assert!((70.0..122.0).contains(&eb_r), "phone-browse right elbow={eb_r:.1} deg");
                    let r_fwd = mid.0[Side::Right.j("Hand")].z - mid.0[joint("Bip01 Spine1")].z;
                    assert!((0.24..0.40).contains(&r_fwd), "phone-browse hand forward={r_fwd:.3} m");
                }
                Edit::FaregateTap => {
                    let tap_f = &frames[(n * 45) / 100];
                    let r_fwd0 = frames[0].0[Side::Right.j("Hand")].z - frames[0].0[pelv].z;
                    let r_fwd_tap = tap_f.0[Side::Right.j("Hand")].z - tap_f.0[pelv].z;
                    assert!(r_fwd_tap > r_fwd0 + 0.18, "faregate-tap must reach right hand forward ({r_fwd0:.3} -> {r_fwd_tap:.3})");
                    assert!(tap_f.0[Side::Right.j("Hand")].x < -0.20, "faregate-tap must reach toward right console (x={:.3})", tap_f.0[Side::Right.j("Hand")].x);
                }
                Edit::TvmUse => {
                    let hi = &frames[n / 4];
                    let r_fwd = hi.0[Side::Right.j("Hand")].z - hi.0[joint("Bip01 Spine2")].z;
                    assert!(r_fwd > 0.30, "tvm-use right hand must reach forward to screen ({r_fwd:.3})");
                }
                Edit::SitDown => {
                    for w in frames.windows(2) {
                        assert!(w[1].0[pelv].y <= w[0].0[pelv].y + 1e-4, "sit-down pelvis must descend monotonically");
                    }
                    assert!(frames[0].0[pelv].y - frames[n - 1].0[pelv].y > 0.30, "sit-down must lower pelvis >= 0.30 m");
                    // Final frame matches SitBench(u = 0.0) identically.
                    let mut seat0 = (sk.pos.clone(), sk.rot.clone());
                    apply(&sk, &Edit::SitBench, &mut seat0.0, &mut seat0.1, 0, 25, None);
                    let end_diff = (0..JOINTS.len())
                        .map(|k| (frames[n - 1].0[k] - seat0.0[k]).length())
                        .fold(0.0f32, f32::max);
                    assert!(end_diff < 1e-4, "sit-down end must match SitBench(0) (diff={end_diff:.6} m)");
                }
                Edit::StandUp => {
                    for w in frames.windows(2) {
                        assert!(w[1].0[pelv].y >= w[0].0[pelv].y - 1e-4, "stand-up pelvis must ascend monotonically");
                    }
                    assert!(frames[n - 1].0[pelv].y - frames[0].0[pelv].y > 0.30, "stand-up must raise pelvis >= 0.30 m");
                    // Start frame matches SitBench(u = 0.0) identically.
                    let mut seat0 = (sk.pos.clone(), sk.rot.clone());
                    apply(&sk, &Edit::SitBench, &mut seat0.0, &mut seat0.1, 0, 25, None);
                    let start_diff = (0..JOINTS.len())
                        .map(|k| (frames[0].0[k] - seat0.0[k]).length())
                        .fold(0.0f32, f32::max);
                    assert!(start_diff < 1e-4, "stand-up start must match SitBench(0) (diff={start_diff:.6} m)");
                }
                _ => unreachable!(),
            }
        }
    }

    /// Full end-to-end Rocketbox female + male baked verification of all 6 transit poses & transitions
    /// (exact bone lengths, shoe soles on `y = 0`, `0.455 m` seat alignment, monotonic `SitDown`/`StandUp`,
    /// finite skinning matrices, natural joint angles, and smartphone socket alignment).
    #[test]
    fn transit_poses_rocketbox_female_and_male_baked_verification() {
        let Some(people_root) = rocketbox::root_from_env() else {
            eprintln!("pose_edit transit check: no Rocketbox people folder; skipped");
            return;
        };
        let roots = motion::MotionRoots::from_env();
        let Some(clips_root) = roots.clips else {
            eprintln!("pose_edit transit check: no Rocketbox motions folder; skipped");
            return;
        };

        let pm = rocketbox::Manifest::load().unwrap();
        let cm = motion::Manifest::clips().unwrap();

        let at = |rows: &[[f32; 4]], sk: &BipSkeleton, frame: usize, k: usize| -> Vec3 {
            let n = JOINTS.len();
            let p = sk.pos[k].extend(1.0);
            let r = &rows[(frame * n + k) * 3..(frame * n + k) * 3 + 3];
            Vec3::new(Vec4::from(r[0]).dot(p), Vec4::from(r[1]).dot(p), Vec4::from(r[2]).dot(p))
        };

        let head_fwd_at = |rows: &[[f32; 4]], sk: &BipSkeleton, f: usize| -> Vec3 {
            let n = JOINTS.len();
            let h = joint("Bip01 Head");
            let r = &rows[(f * n + h) * 3..(f * n + h) * 3 + 3];
            let bfwd = bind_forward(sk);
            Vec3::new(
                Vec3::new(r[0][0], r[0][1], r[0][2]).dot(bfwd),
                Vec3::new(r[1][0], r[1][1], r[1][2]).dot(bfwd),
                Vec3::new(r[2][0], r[2][1], r[2][2]).dot(bfwd),
            )
            .normalize()
        };

        let wrist_delta_deg = |rows: &[[f32; 4]], f: usize, side: Side| -> f32 {
            let n = JOINTS.len();
            let mat3_of = |j: usize| -> Mat3 {
                let r = &rows[(f * n + j) * 3..(f * n + j) * 3 + 3];
                Mat3::from_cols(
                    Vec3::new(r[0][0], r[1][0], r[2][0]),
                    Vec3::new(r[0][1], r[1][1], r[2][1]),
                    Vec3::new(r[0][2], r[1][2], r[2][2]),
                )
            };
            let rf = Quat::from_mat3(&mat3_of(side.j("Forearm"))).normalize();
            let rh = Quat::from_mat3(&mat3_of(side.j("Hand"))).normalize();
            rf.angle_between(rh).to_degrees()
        };

        let skin_min_max_y = |rows: &[[f32; 4]], verts: &[crate::AgentVertex], frame: usize| -> (f32, f32) {
            let n = JOINTS.len();
            let mut mn = f32::MAX;
            let mut mx = f32::MIN;
            for v in verts {
                let p = Vec3::from(v.pos).extend(1.0);
                let mut y = 0.0f32;
                let mut wsum = 0.0f32;
                for i in 0..4 {
                    let w = v.weights[i] as f32 / 255.0;
                    if w <= 0.0 {
                        continue;
                    }
                    let j = v.joints[i] as usize;
                    let r1 = Vec4::from(rows[(frame * n + j) * 3 + 1]);
                    y += w * r1.dot(p);
                    wsum += w;
                }
                if wsum > 0.01 {
                    y /= wsum;
                    mn = mn.min(y);
                    mx = mx.max(y);
                }
            }
            (mn, mx)
        };

        for av_id in ["female-adult-08", "male-adult-07"] {
            let female = av_id.contains("female");
            let av_def = pm.avatars.iter().find(|a| a.id == av_id).unwrap();
            let cooked = rocketbox::cook_avatar(&people_root, &pm, av_def).unwrap();
            let sk = &cooked.skeleton;
            let verts = &cooked.tiers[0].vertices;

            println!(
                "=== TRANSIT BIND {av_id}: pelv.y={:.3} thigh.y={:.3} calf.y={:.3} foot.y={:.3} toe.y={:.3} l1={:.3} l2={:.3} ===",
                sk.pos[joint("Bip01 Pelvis")].y,
                sk.pos[Side::Left.j("Thigh")].y,
                sk.pos[Side::Left.j("Calf")].y,
                sk.pos[Side::Left.j("Foot")].y,
                sk.pos[Side::Left.j("Toe0")].y,
                leg_lengths(sk, Side::Left).0,
                leg_lengths(sk, Side::Left).1,
            );

            let roles: Vec<_> = motion::transit_roles(true).copied().collect();
            let loaded: Vec<motion::RbClip> = roles
                .iter()
                .map(|r| motion::load_rb_clip(&clips_root, &cm, if female { r.female } else { r.male }).unwrap())
                .collect();
            let mut srcs = Vec::new();
            let mut counts = Vec::new();
            for (r, c) in roles.iter().zip(&loaded) {
                let n = (r.seconds * r.fps).round() as u32 + 1;
                srcs.push(BakeSrc::Clip { clip: c, role: r, frames: n, layer: None });
                counts.push(n as usize);
            }
            // Bake with `steady = true` to verify `steady_head` does NOT flatten downward phone gaze.
            let baked = rocketbox::bake_list_opts(sk, &srcs, None, true).unwrap();
            assert!(baked.rows.iter().all(|r| r.iter().all(|x| x.is_finite())), "{av_id}: non-finite skinning matrix");

            let mut f0 = 0usize;
            for (i, (role, &n)) in roles.iter().zip(&counts).enumerate() {
                assert_eq!(baked.lifts[i], 0.0, "{av_id} {}: lift must be 0", role.name);
                assert!(baked.nods[i].is_none(), "{av_id} {}: steady_head must leave transit pose untouched", role.name);

                let mut max_bone_err = 0.0f32;
                let mut worst_bone = "";
                let mut max_sole_err = 0.0f32;
                let mut max_wrist_deg = 0.0f32;
                let mut max_step = 0.0f32;
                let mut min_skin_y = f32::MAX;
                let mut max_skin_y = f32::MIN;
                let mut pelv_ys = Vec::with_capacity(n);

                for df in 0..n {
                    let f = f0 + df;
                    let mut p = Vec::with_capacity(JOINTS.len());
                    for k in 0..JOINTS.len() {
                        p.push(at(&baked.rows, sk, f, k));
                    }
                    let (berr, bname) = max_bone_length_error(sk, &p);
                    if berr > max_bone_err {
                        max_bone_err = berr;
                        worst_bone = bname;
                    }
                    pelv_ys.push(p[joint("Bip01 Pelvis")].y);

                    let dummy_q = vec![Quat::IDENTITY; JOINTS.len()];
                    let pose = (p, dummy_q);
                    let sly = sole(sk, &pose, Side::Left).y;
                    let sry = sole(sk, &pose, Side::Right).y;
                    max_sole_err = max_sole_err.max(sly.abs()).max(sry.abs());

                    for side in [Side::Left, Side::Right] {
                        max_wrist_deg = max_wrist_deg.max(wrist_delta_deg(&baked.rows, f, side));
                    }
                    if df + 1 < n {
                        let step = (0..JOINTS.len())
                            .map(|k| (at(&baked.rows, sk, f + 1, k) - at(&baked.rows, sk, f, k)).length())
                            .fold(0.0f32, f32::max);
                        max_step = max_step.max(step);
                    }
                    if df == 0 || df == n / 4 || df == n / 2 || df == (3 * n) / 4 || df == n - 1 {
                        let (sy0, sy1) = skin_min_max_y(&baked.rows, verts, f);
                        min_skin_y = min_skin_y.min(sy0);
                        max_skin_y = max_skin_y.max(sy1);
                    }
                }

                let mf = f0 + n / 2;
                let mp: Vec<Vec3> = (0..JOINTS.len()).map(|k| at(&baked.rows, sk, mf, k)).collect();
                let pel = mp[joint("Bip01 Pelvis")];
                let lhip = mp[Side::Left.j("Thigh")];
                let rhip = mp[Side::Right.j("Thigh")];
                let lknee = mp[Side::Left.j("Calf")];
                let lfoot = mp[Side::Left.j("Foot")];
                let rhand = mp[Side::Right.j("Hand")];
                let fwd = head_fwd_at(&baked.rows, sk, mf);
                let head_pitch = (-fwd.y).clamp(-1.0, 1.0).asin().to_degrees();
                let kb_l = knee_bend_deg(&mp, Side::Left);
                let kb_r = knee_bend_deg(&mp, Side::Right);
                let eb_l = elbow_bend_deg(&mp, Side::Left);
                let eb_r = elbow_bend_deg(&mp, Side::Right);
                let seam_err = (0..JOINTS.len())
                    .map(|k| (at(&baked.rows, sk, f0, k) - at(&baked.rows, sk, f0 + n - 1, k)).length())
                    .fold(0.0f32, f32::max);

                println!(
                    "  {:<16} bone_err={:.5}m({worst_bone}) sole_err={:.4}m skin_y=[{:+.3},{:+.3}] pel=({:+.2},{:+.2},{:+.2}) hip.y={:.3} knee=({:.1},{:.1})deg eb=({:.1},{:.1})deg head_pitch={:+.1}deg wrist={:.1}deg step={:.4}m seam={:.5}m rh=({:+.2},{:+.2},{:+.2})",
                    role.name,
                    max_bone_err,
                    max_sole_err,
                    min_skin_y,
                    max_skin_y,
                    pel.x,
                    pel.y,
                    pel.z,
                    0.5 * (lhip.y + rhip.y),
                    kb_l,
                    kb_r,
                    eb_l,
                    eb_r,
                    head_pitch,
                    max_wrist_deg,
                    max_step,
                    seam_err,
                    rhand.x,
                    rhand.y,
                    rhand.z,
                );

                assert!(max_bone_err < 1e-4, "{av_id} {}: bone drift {max_bone_err:.6} m at {worst_bone}", role.name);
                assert!(max_sole_err < 0.012, "{av_id} {}: sole error {max_sole_err:.4} m", role.name);
                assert!(min_skin_y >= -0.025 && min_skin_y <= 0.035, "{av_id} {}: skin_min_y={min_skin_y:+.3}", role.name);
                assert!(max_step < 0.055, "{av_id} {}: step {max_step:.4} m", role.name);
                assert!(max_wrist_deg < 110.0, "{av_id} {}: wrist twist {max_wrist_deg:.1} deg", role.name);

                match role.family {
                    Family::SitBench => {
                        assert!(seam_err < 1e-4, "{av_id} sit-bench loop seam={seam_err:.6}");
                        let hip_y = 0.5 * (lhip.y + rhip.y);
                        assert!((0.48..0.57).contains(&hip_y), "{av_id} sit-bench hip_y={hip_y:.3}");
                        // Measure actual skinned glute / proximal-thigh contact over the bench slats (`z < hip.z + 0.22`).
                        let (pel_j, lt_j, rt_j) = (joint("Bip01 Pelvis") as u8, Side::Left.j("Thigh") as u8, Side::Right.j("Thigh") as u8);
                        let mut seat_skin_min = f32::MAX;
                        for v in verts {
                            let is_seat = (0..4).any(|idx| v.weights[idx] > 120 && (v.joints[idx] == pel_j || v.joints[idx] == lt_j || v.joints[idx] == rt_j));
                            if !is_seat {
                                continue;
                            }
                            let vp = Vec3::from(v.pos).extend(1.0);
                            let mut vy = 0.0f32;
                            let mut vz = 0.0f32;
                            let mut wsum = 0.0f32;
                            for idx in 0..4 {
                                let w = v.weights[idx] as f32 / 255.0;
                                if w <= 0.0 { continue; }
                                let base = (mf * JOINTS.len() + v.joints[idx] as usize) * 3;
                                vy += w * Vec4::from(baked.rows[base + 1]).dot(vp);
                                vz += w * Vec4::from(baked.rows[base + 2]).dot(vp);
                                wsum += w;
                            }
                            if wsum > 0.01 && vz / wsum < lhip.z + 0.22 {
                                seat_skin_min = seat_skin_min.min(vy / wsum);
                            }
                        }
                        println!("    {av_id} sit-bench glute/thigh underside skin_y={seat_skin_min:.3}m (bench={BENCH_SEAT_HEIGHT_M:.3}m)");
                        assert!((BENCH_SEAT_HEIGHT_M - 0.030..=BENCH_SEAT_HEIGHT_M + 0.025).contains(&seat_skin_min), "{av_id} sit-bench seat contact {seat_skin_min:.3} m vs {BENCH_SEAT_HEIGHT_M:.3} m");
                        assert!((lknee.y - lhip.y).abs() < 0.07, "{av_id} sit-bench thigh not horizontal (hip={:.3}, knee={:.3})", lhip.y, lknee.y);
                        assert!((lfoot.z - lknee.z).abs() < 0.09, "{av_id} sit-bench shin not vertical (knee.z={:.3}, foot.z={:.3})", lknee.z, lfoot.z);
                        assert!((82.0..104.0).contains(&kb_l) && (82.0..104.0).contains(&kb_r), "{av_id} sit-bench knees ({kb_l:.1}, {kb_r:.1})");
                        assert!(head_pitch.abs() < 12.0, "{av_id} sit-bench gaze should be roughly level ({head_pitch:.1} deg)");
                    }
                    Family::SitBenchRest => {
                        assert!(seam_err < 1e-4, "{av_id} rest seam {seam_err:.6}");
                        assert!(head_pitch > 18. && head_pitch < 45., "{av_id} rest gaze {head_pitch:.1} deg");
                        assert!(eyes(&mp).z <= lknee.z + 0.03 && eyes(&mp).y > lknee.y + 0.42, "{av_id} lean enters the aisle");
                        assert!((lhip.y - lknee.y).abs() < 0.07, "{av_id} rest lifts the knee");
                    }
                    Family::SitBenchPhone => {
                        assert!(seam_err < 1e-4, "{av_id} sit-bench-phone loop seam={seam_err:.6}");
                        assert!((16.0..38.0).contains(&head_pitch), "{av_id} sit-bench-phone head pitch={head_pitch:.1} deg");
                        let (_, palm_n, _) = hand_frame(&mp, Side::Right);
                        let to_eyes = (eyes(&mp) - rhand).normalize();
                        assert!(palm_n.dot(to_eyes) > 0.70, "{av_id} sit-bench-phone palm->eyes dot={:.2}", palm_n.dot(to_eyes));
                        assert!(rhand.y >= mp[Side::Left.j("Hand")].y - 0.02, "{av_id} sit-bench-phone right hand primary");
                    }
                    Family::SitDown => {
                        for w in pelv_ys.windows(2) {
                            assert!(w[1] <= w[0] + 1e-4, "{av_id} sit-down pelvis not monotonic: {:.4} -> {:.4}", w[0], w[1]);
                        }
                        assert!(pelv_ys[0] - *pelv_ys.last().unwrap() > 0.30, "{av_id} sit-down drop too small");
                    }
                    Family::StandUp => {
                        for w in pelv_ys.windows(2) {
                            assert!(w[1] >= w[0] - 1e-4, "{av_id} stand-up pelvis not monotonic: {:.4} -> {:.4}", w[0], w[1]);
                        }
                        assert!(*pelv_ys.last().unwrap() - pelv_ys[0] > 0.30, "{av_id} stand-up rise too small");
                    }
                    Family::LeanWall => {
                        assert!(seam_err < 1e-4, "{av_id} lean-wall loop seam={seam_err:.6}");
                        assert!((pel.z + 0.08).abs() < 0.02, "{av_id} lean-wall pelvis z={:.3}", pel.z);
                        assert!(mp[Side::Right.j("Foot")].z > mp[Side::Left.j("Foot")].z + 0.10, "{av_id} lean-wall staggered right foot");
                        assert!(head_pitch.abs() < 12.0, "{av_id} lean-wall gaze level ({head_pitch:.1} deg)");
                    }
                    Family::PhoneBrowse => {
                        assert!(seam_err < 1e-4, "{av_id} phone-browse loop seam={seam_err:.6}");
                        assert!((18.0..38.0).contains(&head_pitch), "{av_id} phone-browse head pitch={head_pitch:.1} deg");
                        assert!((70.0..122.0).contains(&eb_r), "{av_id} phone-browse right elbow={eb_r:.1} deg");
                        let (_, palm_n, _) = hand_frame(&mp, Side::Right);
                        let to_eyes = (eyes(&mp) - rhand).normalize();
                        assert!(palm_n.dot(to_eyes) > 0.70, "{av_id} phone-browse palm->eyes dot={:.2}", palm_n.dot(to_eyes));
                        // Verify live thumb-scroll motion across the loop.
                        let thumb_tip = Side::Right.j("Finger02");
                        let mut t_min = Vec3::splat(f32::MAX);
                        let mut t_max = Vec3::splat(f32::MIN);
                        for df in 0..n {
                            let pt = at(&baked.rows, sk, f0 + df, thumb_tip) - at(&baked.rows, sk, f0 + df, Side::Right.j("Hand"));
                            t_min = t_min.min(pt);
                            t_max = t_max.max(pt);
                        }
                        assert!((t_max - t_min).length() > 0.008, "{av_id} phone-browse thumb-scroll motion too small");
                    }
                    Family::FaregateTap => {
                        let r0 = at(&baked.rows, sk, f0, Side::Right.j("Hand")).z - at(&baked.rows, sk, f0, joint("Bip01 Pelvis")).z;
                        let rmid = rhand.z - pel.z;
                        assert!(rmid > r0 + 0.16, "{av_id} faregate-tap reach too small ({r0:.3} -> {rmid:.3})");
                    }
                    Family::TvmUse => {
                        assert!(seam_err < 1e-4, "{av_id} tvm-use loop seam={seam_err:.6}");
                    }
                    _ => unreachable!(),
                }

                f0 += n;
            }

            // End-to-end check: build a lightweight `Library` holding `baked.rows` for this skeleton,
            // apply `SitBenchPhone` and `PhoneBrowse` via `Library::apply_motion_loop`, and verify
            // `feed::person_held_phone_instance` attaches a 3D smartphone facing the eyes inside the right palm!
            let total_frames: u32 = counts.iter().map(|&c| c as u32).sum();
            let mut lib = crate::library::Library::default();
            lib.bones = baked.rows.clone();
            lib.meshes.push(crate::GpuMesh { pad: [0, JOINTS.len() as u32, 0], ..Default::default() });
            lib.models.push(crate::GpuModel { class: crate::CLASS_PERSON, ..Default::default() });
            lib.meta.people_models.push(0);
            lib.meta.phone_model = Some(55);
            lib.meta.clip_frames = [1, 1, 1, total_frames];
            lib.meta.clip_base = [0, 0, 0, 0];
            lib.meta.motion.slot_frames = [1, 1, 1, total_frames];
            lib.meta.motion.person_group.push(0);
            lib.meta.motion.group_bind.push(sk.pos.iter().map(|v| v.to_array()).collect());
            let mut cursor = 0u32;
            for (role, &cnt) in roles.iter().zip(&counts) {
                lib.meta.motion.loops[3].push(motion::LoopMeta {
                    role: role.name.into(),
                    family: role.family,
                    first: cursor,
                    frames: cnt as u32 - 1,
                    seconds: role.seconds,
                    female: role.female.into(),
                    male: role.male.into(),
                });
                cursor += cnt as u32;
            }
            for fam in [Family::SitBench, Family::SitBenchPhone, Family::SitBenchRest, Family::SitDown, Family::StandUp, Family::LeanWall, Family::PhoneBrowse, Family::FaregateTap, Family::TvmUse] {
                assert!(lib.has_motion_family(fam), "{av_id}: missing {fam:?}");
            }
            for fam in [Family::PhoneBrowse, Family::SitBenchPhone] {
                let mut person = crate::GpuAgent {
                    pos: [2.0, -10.0, -3.0],
                    model: 0,
                    rot: Quat::from_rotation_y(0.75).to_array(),
                    color: 0xffff_ffff,
                    flags: crate::bore_flags(25.0),
                    scale: 1.0,
                    ..Default::default()
                };
                assert!(lib.apply_motion_loop(&mut person, fam, "commuter-1", 1.5, 0.25));
                let ph = crate::feed::person_held_phone_instance(&lib, &person, fam)
                    .unwrap_or_else(|| panic!("{av_id} {fam:?}: missing phone instance"));
                assert_eq!(ph.model, 55);
                let rw = crate::rig::right_hand(&lib, &person).expect("right hand").0;
                let eye_w = 0.5
                    * (crate::rig::joint_at(&lib, &person, joint("Bip01 LEye")).unwrap()
                        + crate::rig::joint_at(&lib, &person, joint("Bip01 REye")).unwrap());
                let ppos = Vec3::from(ph.pos);
                let screen_n = Quat::from_array(ph.rot) * Vec3::Z;
                let to_eyes = (eye_w - ppos).normalize();
                assert!(ppos.distance(rw) < 0.14, "{av_id} {fam:?}: phone detached from palm ({:.3} m)", ppos.distance(rw));
                assert!(screen_n.dot(to_eyes) > 0.70, "{av_id} {fam:?}: phone screen not facing eyes (dot={:.2})", screen_n.dot(to_eyes));
            }
            // Verify smooth transition sampling via `Library::apply_motion_transition` moves pelvis cleanly.
            let mut person_t = crate::GpuAgent {
                pos: [0.0, 0.0, 0.0],
                model: 0,
                rot: Quat::IDENTITY.to_array(),
                color: 0xffff_ffff,
                scale: 1.0,
                ..Default::default()
            };
            assert!(lib.apply_motion_transition(&mut person_t, Family::SitDown, "player", 0.0));
            let y_start = crate::rig::joint_at(&lib, &person_t, joint("Bip01 Pelvis")).unwrap().y;
            assert!(lib.apply_motion_transition(&mut person_t, Family::SitDown, "player", 0.5));
            let y_mid = crate::rig::joint_at(&lib, &person_t, joint("Bip01 Pelvis")).unwrap().y;
            assert!(lib.apply_motion_transition(&mut person_t, Family::SitDown, "player", 1.0));
            let y_end = crate::rig::joint_at(&lib, &person_t, joint("Bip01 Pelvis")).unwrap().y;
            assert!(y_start > y_mid + 0.12 && y_mid > y_end + 0.12, "{av_id} SitDown apply_motion_transition: {y_start:.3} -> {y_mid:.3} -> {y_end:.3}");
            assert!(lib.apply_motion_transition(&mut person_t, Family::StandUp, "player", 0.0));
            let u_start = crate::rig::joint_at(&lib, &person_t, joint("Bip01 Pelvis")).unwrap().y;
            assert!(lib.apply_motion_transition(&mut person_t, Family::StandUp, "player", 1.0));
            let u_end = crate::rig::joint_at(&lib, &person_t, joint("Bip01 Pelvis")).unwrap().y;
            assert!((u_start - y_end).abs() < 0.01 && (u_end - y_start).abs() < 0.01, "{av_id} StandUp endpoints mismatch SitDown");
        }
    }
}
