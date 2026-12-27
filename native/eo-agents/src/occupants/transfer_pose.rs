//! (`--car-openings`) The player's body while getting in, getting out and working a part: the
//! baked pose of the moment, posed live so that it can be mirrored for the other side, slid
//! across the cabin, and its hand put on the thing that moves (BODY's `wheel_grip::reach`).

use super::door_clear::{self, Give};
use crate::library::Library;
use crate::pose_pool::{self as pp, BipPose};
use crate::GpuAgent;
use glam::{Quat, Vec3};

/// A hand on something. `at`: world metres from the person's `pos`.
#[derive(Clone, Copy, Debug)]
pub struct Grip {
    pub right: bool,
    pub at: Vec3,
    /// 0 the pose's own hand, 1 on the point.
    pub weight: f32,
    pub palm_up: bool,
    /// 0..1 of the lean-out before the reach ([`lean_out`]): a seated pull on an open door.
    pub lean: f32,
}

/// What differs from the baked pose.
#[derive(Clone, Copy, Debug, Default)]
pub struct Live {
    /// The other side of the car's clip: left and right change places.
    pub mirrored: bool,
    /// The way across the seats, 0..1: the legs go over the console one after the other.
    /// Positive: toward the person's left (+x of the car); negative: the other way.
    pub slide: Option<(f32, bool)>,
    pub grip: Option<Grip>,
    /// The hips let down with the feet where they were (bent knees), in the pose's metres.
    pub crouch: f32,
    /// The hips and trunk turned over planted feet, rad about up: in back first by the pillar.
    pub turn: f32,
    /// Each foot (left, right) away from where the pose has it, world metres: a step taken.
    pub feet: [Vec3; 2],
    /// What the body gives to stay out of the open door ([`door_clear`]), world axes.
    pub give: Option<Give>,
}

impl Live {
    pub fn is_plain(&self) -> bool {
        !self.mirrored && self.slide.is_none() && self.grip.is_none() && self.crouch <= 0.0 && self.turn == 0.0 && self.feet == [Vec3::ZERO; 2] && self.give.is_none()
    }
}

/// The joint on the other side of the body (the middle ones are their own).
fn partner(j: usize) -> usize {
    match j {
        pp::J_LEYE => pp::J_REYE,
        pp::J_REYE => pp::J_LEYE,
        pp::J_L_CLAV..pp::J_R_CLAV => j + (pp::J_R_CLAV - pp::J_L_CLAV),
        pp::J_R_CLAV..pp::J_L_THIGH => j - (pp::J_R_CLAV - pp::J_L_CLAV),
        pp::J_L_THIGH..pp::J_R_THIGH => j + (pp::J_R_THIGH - pp::J_L_THIGH),
        pp::J_R_THIGH.. => j - (pp::J_R_THIGH - pp::J_L_THIGH),
        _ => j,
    }
}

/// The pose seen in a mirror across the body's middle. The bind is symmetric.
pub fn mirror(pose: &BipPose) -> BipPose {
    let mut out = BipPose::default();
    for j in 0..pp::LIVE_POSE_JOINTS {
        let k = partner(j);
        let p = pose.pos[k];
        let q = pose.dq[k];
        out.pos[j] = Vec3::new(-p.x, p.y, p.z);
        out.dq[j] = Quat::from_xyzw(q.x, -q.y, -q.z, q.w);
    }
    out
}

fn smooth(a: f32, b: f32, x: f32) -> f32 {
    super::smooth(a, b, x)
}

/// The legs over the console, the leading one first, the back bent under the roof.
fn slide_across(pose: &mut BipPose, u: f32, to_left: bool) {
    let arch = (u * std::f32::consts::PI).sin().max(0.0);
    pose.rotate_subtree(pp::J_SPINE, Quat::from_rotation_x(0.35 * arch));
    let way = if to_left { 1.0 } else { -1.0 };
    let legs = [(pp::J_L_THIGH, pp::J_L_CALF, pp::J_L_FOOT, 1.0), (pp::J_R_THIGH, pp::J_R_CALF, pp::J_R_FOOT, -1.0)];
    for (thigh, calf, foot, side) in legs {
        let lead = side * way > 0.0;
        let own = if lead { smooth(0.0, 0.6, u) } else { smooth(0.4, 1.0, u) };
        let step = (own * std::f32::consts::PI).sin().max(0.0);
        // a lead foot goes ahead of the hips, the trailing one stays behind
        let ahead = if lead { step } else { -step };
        let at = pose.pos[foot] + Vec3::new(way * 0.22 * ahead, 0.22 * step, -0.06 * step);
        pp::solve_two_bone_ik(pose, thigh, calf, foot, at, Vec3::new(0.15 * side, 0.2, 1.0));
    }
}

/// Bends the knees: everything but the feet comes down by `by`, the legs re-solved.
pub fn crouch(pose: &mut BipPose, by: f32) {
    let feet = [pose.pos[pp::J_L_FOOT], pose.pos[pp::J_R_FOOT]];
    for p in &mut pose.pos {
        p.y -= by;
    }
    for ((thigh, calf, foot, side), at) in [(pp::J_L_THIGH, pp::J_L_CALF, pp::J_L_FOOT, 1.0), (pp::J_R_THIGH, pp::J_R_CALF, pp::J_R_FOOT, -1.0)].into_iter().zip(feet) {
        pp::solve_two_bone_ik(pose, thigh, calf, foot, at, Vec3::new(0.15 * side, 0.1, 1.0));
    }
}

/// Moves each foot by its share (pose metres), the knee on the side it is and the shoe level.
fn step(pose: &mut BipPose, by: [Vec3; 2]) {
    for ((thigh, calf, foot), by) in [(pp::J_L_THIGH, pp::J_L_CALF, pp::J_L_FOOT), (pp::J_R_THIGH, pp::J_R_CALF, pp::J_R_FOOT)].into_iter().zip(by) {
        let (held, knee) = (pose.dq[foot], pose.pos[calf] - pose.pos[thigh]);
        pp::solve_two_bone_ik(pose, thigh, calf, foot, pose.pos[foot] + by, knee);
        pose.rotate_subtree(foot, held * pose.dq[foot].inverse());
    }
}

/// The player's baked pose for `posture`, to try a reach on. None without a live rig.
pub fn sample(lib: &Library, posture: super::Posture) -> Option<BipPose> {
    let bind = lib.hero_locomotion.as_ref().map(|h| &h.bind).or_else(|| lib.player_live_rig.as_ref().map(|r| &r.bind))?;
    let mesh = lib.meshes.get(lib.models.get(lib.meta.player_model as usize)?.meshes[0] as usize)?;
    let mut person = GpuAgent { model: lib.meta.player_model, ..Default::default() };
    posture.apply(lib, &mut person).then(|| pp::sample_baked_slot(lib, mesh.pad[0] as usize, mesh.pad[1] as usize, person.clip as usize, person.clip_phase, bind))
}

/// How far the wrist stops short of putting the palm on `target` (pose metres), leaning as
/// [`take`] does.
pub fn miss(pose: &BipPose, right: bool, target: Vec3, palm_up: bool) -> f32 {
    let mut trial = pose.clone();
    let upper = if right { pp::J_R_UARM } else { pp::J_L_UARM };
    let fingers = ((target - trial.pos[upper]) * Vec3::new(1.0, 0.0, 1.0)).normalize_or(Vec3::Z);
    crate::wheel_grip::reach(&mut trial, right, target, fingers, if palm_up { Vec3::Y } else { Vec3::NEG_Y })
}

/// Turns everything but the feet by `by` about the upright through the hips, the legs re-solved.
pub fn turn(pose: &mut BipPose, by: f32) {
    let feet = [pose.pos[pp::J_L_FOOT], pose.pos[pp::J_R_FOOT]];
    let about = pose.pos[pp::J_PELVIS];
    pose.rotate_subtree(pp::J_PELVIS, Quat::from_rotation_y(by));
    debug_assert!(pose.pos[pp::J_PELVIS].abs_diff_eq(about, 1e-4));
    for ((thigh, calf, foot, side), at) in [(pp::J_L_THIGH, pp::J_L_CALF, pp::J_L_FOOT, 1.0), (pp::J_R_THIGH, pp::J_R_CALF, pp::J_R_FOOT, -1.0)].into_iter().zip(feet) {
        let knee = Quat::from_rotation_y(by) * Vec3::new(0.15 * side, 0.1, 1.0);
        pp::solve_two_bone_ik(pose, thigh, calf, foot, at, knee);
    }
}

/// What a seated body gives toward a point beyond the arm, on top of the reach's own bend: the
/// hips slide to the seat's edge, the chest turns toward it and the trunk leans that way.
const SLIDE_OUT_M: f32 = 0.21;
const TWIST_RAD: f32 = 0.8;
const LEAN_RAD: f32 = 0.62;

const LEGS: [(usize, usize, usize); 2] = [(pp::J_L_THIGH, pp::J_L_CALF, pp::J_L_FOOT), (pp::J_R_THIGH, pp::J_R_CALF, pp::J_R_FOOT)];

/// How much of a slide of the hips by `by` each foot goes along with: none where it is planted,
/// all of it on a leg stretched out (its knee would be thrown up) and on one folded so far that
/// the hips would come over the foot (its knee would swing round).
pub(super) fn feet_along(pose: &BipPose, by: Vec3) -> [f32; 2] {
    LEGS.map(|(thigh, calf, foot)| {
        let whole = (pose.pos[thigh].distance(pose.pos[calf]) + pose.pos[calf].distance(pose.pos[foot])).max(0.1);
        let [now, then] = [Vec3::ZERO, by].map(|by| (pose.pos[thigh] + by).distance(pose.pos[foot]) / whole);
        smooth(0.93, 0.99, now).max(1.0 - smooth(0.35, 0.6, now.min(then)))
    })
}

/// Slides everything by `by`, each foot by its share of it. A knee stays on the side it is; in a
/// leg nearly straight it bends the way the kneecap looks.
pub(super) fn slide_hips(pose: &mut BipPose, by: Vec3, along: [f32; 2]) {
    let legs = LEGS.map(|(thigh, calf, foot)| {
        let line = (pose.pos[foot] - pose.pos[thigh]).normalize_or(Vec3::NEG_Y);
        let knee = (pose.pos[calf] - pose.pos[thigh]).reject_from_normalized(line) + (pose.dq[thigh] * Vec3::Z).reject_from_normalized(line) * 0.06;
        (pose.pos[foot], pose.dq[foot], knee)
    });
    for p in &mut pose.pos {
        *p += by;
    }
    for (((thigh, calf, foot), (at, held, knee)), share) in LEGS.into_iter().zip(legs).zip(along) {
        pp::solve_two_bone_ik(pose, thigh, calf, foot, at + by * share, knee);
        let back = held * pose.dq[foot].inverse();
        pose.rotate_subtree(foot, back);
    }
}

pub fn lean_out(pose: &mut BipPose, target: Vec3, amount: f32) {
    // 1: the usual lean-out; up to 1.25 where a car's pull is a little farther
    let amount = amount.clamp(0.0, 1.25);
    let toward = (target - pose.pos[pp::J_SPINE]) * Vec3::new(1.0, 0.0, 1.0);
    let Some(way) = toward.try_normalize() else { return };
    // only as far as the point is away: as the pulled door comes in, the body comes back with it
    let amount = amount * crate::occupants::smooth(0.35, 0.65, toward.length());
    let out = way * (SLIDE_OUT_M * amount).min(toward.length());
    let along = feet_along(pose, out);
    slide_hips(pose, out, along);
    // which way the chest faces, from the shoulders
    let across = (pose.pos[pp::J_L_UARM] - pose.pos[pp::J_R_UARM]) * Vec3::new(1.0, 0.0, 1.0);
    let faces = across.cross(Vec3::Y).normalize_or(Vec3::Z);
    let turn = faces.cross(way).y.atan2(faces.dot(way)).clamp(-TWIST_RAD, TWIST_RAD);
    pose.rotate_subtree(pp::J_SPINE, Quat::from_rotation_y(turn * amount));
    pose.rotate_subtree(pp::J_SPINE, Quat::from_axis_angle(Vec3::Y.cross(way).normalize_or(Vec3::X), LEAN_RAD * amount));
}

/// Puts the hand of `grip` on its point (model space `target`). The hand lets go, smoothly, of
/// what is beyond the arm and the lean. The share held and the wrist's miss in metres.
pub fn take(pose: &mut BipPose, right: bool, target: Vec3, weight: f32, palm_up: bool) -> (f32, f32) {
    let (upper, hand, middle) = if right { (pp::J_R_UARM, pp::J_R_HAND, pp::J_R_FINGER2) } else { (pp::J_L_UARM, pp::J_L_HAND, pp::J_L_FINGER2) };
    let palm = if palm_up { Vec3::Y } else { Vec3::NEG_Y };
    let aim = |pose: &BipPose, at: Vec3| ((at - pose.pos[upper]) * Vec3::new(1.0, 0.0, 1.0)).normalize_or(Vec3::Z);
    let mut trial = pose.clone();
    let fingers = aim(&trial, target);
    let short = crate::wheel_grip::reach(&mut trial, right, target, fingers, palm);
    let held = weight.clamp(0.0, 1.0) * (1.0 - smooth(0.03, 0.15, short));
    if held <= 0.001 {
        return (0.0, short);
    }
    if held >= 0.999 {
        *pose = trial;
        return (held, short);
    }
    let own = pose.pos[hand].lerp(pose.pos[middle], 0.65);
    let at = own.lerp(target, held);
    let fingers = aim(pose, at);
    let miss = crate::wheel_grip::reach(pose, right, at, fingers, palm);
    (held, miss)
}

/// `out` with `live`'s changes, on a body turned `rot` and scaled `scale`: what is drawn, and what
/// the player's own eye goes with (drive_eye.rs).
pub fn change(out: &mut BipPose, rot: Quat, scale: f32, live: &Live) {
    if live.mirrored {
        *out = mirror(out);
    }
    if live.turn != 0.0 {
        turn(out, live.turn);
    }
    if live.crouch > 0.0 {
        crouch(out, live.crouch);
    }
    if let Some((u, to_left)) = live.slide {
        slide_across(out, u, to_left);
    }
    if live.feet != [Vec3::ZERO; 2] {
        step(out, live.feet.map(|f| rot.inverse() * f / scale.max(0.01)));
    }
    let held = live.grip.map(|grip| (grip, rot.inverse() * grip.at / scale.max(0.01)));
    if let Some((grip, target)) = held && grip.lean > 0.0 {
        lean_out(out, target, grip.lean);
    }
    if let Some((grip, target)) = held {
        take(out, grip.right, target, grip.weight, grip.palm_up);
    }
    if let Some(give) = live.give {
        door_clear::play(out, rot, give, live.grip);
    }
}

/// Poses `person` (whose baked posture is applied) live with `live`'s changes: rows for the live
/// palette, and the person in the live rig's model. False (all untouched) without a live rig.
pub fn pose(lib: &Library, person: &mut GpuAgent, rows: &mut Vec<[f32; 4]>, live: &Live) -> bool {
    if live.is_plain() || person.model != lib.meta.player_model {
        return false;
    }
    let Some((model, joints, bind)) = lib.hero_locomotion.as_ref().map(|h| (h.model, h.joints as usize, &h.bind))
        .or_else(|| lib.player_live_rig.as_ref().map(|r| (r.model, r.joints as usize, &r.bind))) else { return false };
    let Some(mesh) = lib.models.get(person.model as usize).and_then(|m| lib.meshes.get(m.meshes[0] as usize)) else { return false };
    let mut out = pp::sample_baked_slot(lib, mesh.pad[0] as usize, mesh.pad[1] as usize, person.clip as usize, person.clip_phase, bind);
    change(&mut out, Quat::from_array(person.rot), person.scale, live);
    rows.clear();
    crate::hero_locomotion::write_skin_rows_exact(&out, bind, joints, rows);
    person.model = model;
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_mirrored_pose_twice_is_itself_and_the_hands_change_places() {
        let mut p = BipPose::default();
        for j in 0..pp::LIVE_POSE_JOINTS {
            p.pos[j] = Vec3::new(j as f32 * 0.01, 1.0, 0.2);
            p.dq[j] = Quat::from_rotation_y(j as f32 * 0.02);
        }
        let m = mirror(&p);
        assert_eq!(m.pos[pp::J_L_HAND].x, -p.pos[pp::J_R_HAND].x);
        assert_eq!(m.pos[pp::J_R_FOOT].x, -p.pos[pp::J_L_FOOT].x);
        let back = mirror(&m);
        for j in 0..pp::LIVE_POSE_JOINTS {
            assert!(back.pos[j].abs_diff_eq(p.pos[j], 1e-6) && back.dq[j].abs_diff_eq(p.dq[j], 1e-6), "{j}");
        }
    }
}
