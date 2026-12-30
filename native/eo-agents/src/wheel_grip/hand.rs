//! The fingers on the rim: each knuckle turns about its own hinge until the body's own skin
//! (the vertices of that bone, as the mesh has them) rests on the measured tube, and the thumb
//! reaches for a point on the face of the rim toward the driver.

use super::Wheel;
use crate::library::Library;
use crate::pose_pool::BipPose;
use crate::{NO_MESH, pose_pool as pp};
use glam::{Quat, Vec3};
use std::sync::Arc;

/// The hand's bone and its fifteen finger bones.
const BONES: usize = 16;

/// Each hand's skin, bone by bone (left, right), as offsets from the bone's joint in the bind pose.
#[derive(Default)]
pub struct HandSkin {
    bones: [[Vec<Vec3>; BONES]; 2],
}

impl HandSkin {
    /// The finest mesh of `model`. The last one read is kept: it is asked for every frame.
    pub fn of(lib: &Library, model: u32, bind: &[[f32; 3]]) -> Arc<Self> {
        type Kept = ((usize, usize, u32), Arc<HandSkin>);
        static KEPT: std::sync::Mutex<Option<Kept>> = std::sync::Mutex::new(None);
        let key = (std::ptr::from_ref(lib) as usize, lib.vertices.len(), model);
        let mut kept = KEPT.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((k, skin)) = kept.as_ref() && *k == key {
            return skin.clone();
        }
        let skin = Arc::new(Self::read(lib, model, bind));
        *kept = Some((key, skin.clone()));
        skin
    }

    fn read(lib: &Library, model: u32, bind: &[[f32; 3]]) -> Self {
        let mut out = Self::default();
        let Some(mesh) = lib.models.get(model as usize).and_then(|m| m.meshes.iter().find(|&&m| m != NO_MESH)).and_then(|&m| lib.meshes.get(m as usize)) else { return out };
        let range = mesh.first_index as usize..(mesh.first_index + mesh.index_count) as usize;
        let mut used: Vec<u32> = lib.indices.get(range).map(<[u32]>::to_vec).unwrap_or_default();
        used.sort_unstable();
        used.dedup();
        for v in used.into_iter().filter_map(|i| lib.vertices.get((i64::from(i) + i64::from(mesh.base_vertex)) as usize)) {
            let joint = (0..4).max_by_key(|&k| v.weights[k]).map_or(0, |k| usize::from(v.joints[k]));
            for (side, hand) in [pp::J_L_HAND, pp::J_R_HAND].into_iter().enumerate() {
                if (hand..hand + BONES).contains(&joint) && let Some(&from) = bind.get(joint) {
                    out.bones[side][joint - hand].push(Vec3::from(v.pos) - Vec3::from(from));
                }
            }
        }
        out
    }

    /// The skin of `joint` of hand `side`, posed.
    fn posed<'a>(&'a self, pose: &'a BipPose, side: usize, joint: usize) -> impl Iterator<Item = Vec3> + 'a {
        let hand = [pp::J_L_HAND, pp::J_R_HAND][side];
        self.bones[side][joint - hand].iter().map(move |&o| pose.pos[joint] + pose.dq[joint] * o)
    }

    /// The nearest of that skin to the rim's surface (m, below zero inside it).
    pub fn gap(&self, pose: &BipPose, wheel: &Wheel, side: usize, joint: usize) -> f32 {
        self.posed(pose, side, joint).map(|p| wheel.from_rim(side, p)).fold(f32::MAX, f32::min) - wheel.grips[side].tube
    }

    /// The same with the joint turned by `turn`, counting only the skin that the turn moves.
    fn gap_turned(&self, pose: &BipPose, wheel: &Wheel, side: usize, joint: usize, turn: Quat, reach: f32) -> f32 {
        let at = pose.pos[joint];
        self.posed(pose, side, joint)
            .filter(|p| p.distance(at) > reach)
            .map(|p| wheel.from_rim(side, at + turn * (p - at)))
            .fold(f32::MAX, f32::min)
            - wheel.grips[side].tube
    }

    /// The far end of `joint`'s bone: its skin's point farthest along `toward`.
    fn end(&self, pose: &BipPose, side: usize, joint: usize, toward: Vec3) -> Vec3 {
        self.posed(pose, side, joint).max_by(|a, b| a.dot(toward).total_cmp(&b.dot(toward))).unwrap_or(pose.pos[joint])
    }

    /// Turn `joint` about `axis` (positive: closing) from `open` to at most `shut` (rad from
    /// where it is) until its skin is `want` off the rim. The angle turned.
    fn close_on(&self, pose: &mut BipPose, wheel: &Wheel, side: usize, joint: usize, axis: Vec3, open: f32, shut: f32, want: f32, reach: f32) -> f32 {
        let gap = |a: f32| self.gap_turned(pose, wheel, side, joint, Quat::from_axis_angle(axis, a), reach);
        let step = 6.0_f32.to_radians();
        // opened as far as it must be to start off the rim, then closed until it meets it
        let mut free = 0.0_f32;
        while free > open && gap(free) < want {
            free = (free - step).max(open);
        }
        let mut hit = free;
        while hit < shut && gap(hit) >= want {
            free = hit;
            hit = (hit + step).min(shut);
        }
        let angle = if gap(hit) >= want {
            hit
        } else {
            for _ in 0..5 {
                let mid = (free + hit) * 0.5;
                if gap(mid) < want { hit = mid } else { free = mid }
            }
            free
        };
        pose.rotate_subtree(joint, Quat::from_axis_angle(axis, angle));
        angle
    }

    /// How far the skin of the finger from `base` is inside `want`, all of it together: unlike
    /// the deepest point it still falls while a finger is being drawn out from the tube's middle.
    fn depth(&self, pose: &BipPose, wheel: &Wheel, side: usize, base: usize, want: f32) -> f32 {
        let tube = wheel.grips[side].tube + want;
        (base..base + 3).flat_map(|j| self.posed(pose, side, j)).map(|p| (tube - wheel.from_rim(side, p)).max(0.0)).sum()
    }

    fn worst(&self, pose: &BipPose, wheel: &Wheel, side: usize, base: usize) -> f32 {
        (base..base + 3).map(|j| self.gap(pose, wheel, side, j)).fold(f32::MAX, f32::min)
    }

    /// Where the finger from `base` still goes into the rim, turn whichever of its knuckles lets
    /// it out the most, about that knuckle's `axes`.
    fn let_out(&self, pose: &mut BipPose, wheel: &Wheel, side: usize, base: usize, axes: [Vec3; 3], want: f32) {
        for _ in 0..30 {
            if self.worst(pose, wheel, side, base) >= want - 0.001 {
                return;
            }
            let before = self.depth(pose, wheel, side, base, want);
            let best = (0..3).flat_map(|i| [-6.0_f32, 6.0].map(|d| (i, d.to_radians()))).filter_map(|(i, d)| {
                let mut trial = pose.clone();
                trial.rotate_subtree(base + i, Quat::from_axis_angle(axes[i], d));
                let depth = self.depth(&trial, wheel, side, base, want);
                (depth < before * 0.98).then_some((depth, trial))
            }).min_by(|a, b| a.0.total_cmp(&b.0));
            let Some((_, better)) = best else { return };
            *pose = better;
        }
    }

    /// Where the finger's end still stands off the rim, close whichever knuckle brings it
    /// down without the finger going in.
    fn draw_in(&self, pose: &mut BipPose, wheel: &Wheel, side: usize, base: usize, axes: [Vec3; 3], want: f32) {
        for _ in 0..20 {
            let now = self.gap(pose, wheel, side, base + 2);
            if now <= want + 0.0015 {
                return;
            }
            let floor = self.worst(pose, wheel, side, base).min(want - 0.0015);
            let best = (0..3).flat_map(|i| [4.0_f32, -4.0].map(|d| (i, d.to_radians()))).filter_map(|(i, d)| {
                let mut trial = pose.clone();
                trial.rotate_subtree(base + i, Quat::from_axis_angle(axes[i], d));
                let gap = self.gap(&trial, wheel, side, base + 2);
                (gap < now - 0.0002 && self.worst(&trial, wheel, side, base) >= floor).then_some((gap, trial))
            }).min_by(|a, b| a.0.total_cmp(&b.0));
            let Some((_, better)) = best else { return };
            *pose = better;
        }
    }
}

/// How each finger lies on the rim: its spread toward the thumb and how far each knuckle may
/// open and close from the body's own rest (degrees: the knuckle, the middle joint, the end one).
pub struct Finger {
    pub spread: f32,
    pub open: [f32; 3],
    pub shut: [f32; 3],
}

/// Index to little.
pub const FINGERS: [Finger; 4] = [
    Finger { spread: 4.0, open: [-25.0, -15.0, -5.0], shut: [85.0, 95.0, 65.0] },
    Finger { spread: 0.0, open: [-25.0, -15.0, -5.0], shut: [88.0, 100.0, 70.0] },
    Finger { spread: -3.5, open: [-25.0, -15.0, -5.0], shut: [88.0, 102.0, 72.0] },
    Finger { spread: -8.0, open: [-25.0, -15.0, -5.0], shut: [92.0, 105.0, 75.0] },
];

/// Close finger `n` (0 index) of hand `side` on the rim, `palm` the way the palm faces, its skin
/// `want` metres off the tube.
pub fn finger(skin: &HandSkin, pose: &mut BipPose, wheel: &Wheel, side: usize, n: usize, palm: Vec3, want: f32) {
    let base = [pp::J_L_FINGER1, pp::J_R_FINGER1][side] + 3 * n;
    let shape = &FINGERS[n];
    let along = (pose.pos[base + 1] - pose.pos[base]).normalize_or_zero();
    let thumbward = pose.pos[[pp::J_L_FINGER1, pp::J_R_FINGER1][side]] - pose.pos[[pp::J_L_FINGER4, pp::J_R_FINGER4][side]];
    let splay = along.cross(thumbward).normalize_or_zero();
    pose.rotate_subtree(base, Quat::from_axis_angle(splay, shape.spread.to_radians()));
    // one hinge for the three joints: closing takes the finger toward the palm's side
    let along = (pose.pos[base + 1] - pose.pos[base]).normalize_or_zero();
    let hinge = along.cross(palm).normalize_or_zero();
    if hinge == Vec3::ZERO {
        return;
    }
    let mut last = 0.0;
    for i in 0..3 {
        let joint = base + i;
        let length = if i < 2 { pose.pos[joint].distance(pose.pos[joint + 1]) } else { 0.02 };
        let mut open = shape.open[i].to_radians();
        // the end joint follows the middle one, as one tendon moves them
        if i == 2 {
            open = open.max(last * 0.35);
            pose.rotate_subtree(joint, Quat::from_axis_angle(hinge, open));
            last = skin.close_on(pose, wheel, side, joint, hinge, -open, shape.shut[i].to_radians() - open, want, length * 0.3);
        } else {
            last = skin.close_on(pose, wheel, side, joint, hinge, open, shape.shut[i].to_radians(), want, length * 0.3);
        }
    }
    skin.let_out(pose, wheel, side, base, [hinge; 3], want);
    skin.draw_in(pose, wheel, side, base, [hinge; 3], want);
}

/// The thumb: its end reaches for the rim's face toward the driver (`face` radians round the
/// tube from its outside), `ahead` metres up the rim from the hand, and then rests on it.
pub fn thumb(skin: &HandSkin, pose: &mut BipPose, wheel: &Wheel, side: usize, ahead: f32, face: f32, want: f32) {
    let base = [pp::J_L_FINGER0, pp::J_R_FINGER0][side];
    let hand = [pp::J_L_HAND, pp::J_R_HAND][side];
    let end_of = |pose: &BipPose| {
        let bone = (pose.pos[base + 2] - pose.pos[base + 1]).normalize_or_zero();
        skin.end(pose, side, base + 2, bone)
    };
    // up the rim is the thumb's side of the hand
    let near = wheel.nearest(side, pose.pos[hand]);
    let along = wheel.axis.cross((near - wheel.hub).normalize_or_zero()).normalize_or_zero();
    let thumbward = pose.pos[base] - pose.pos[[pp::J_L_FINGER4, pp::J_R_FINGER4][side]];
    let along = if along.dot(thumbward) < 0.0 { -along } else { along };
    let ring = wheel.nearest(side, pose.pos[base] + along * ahead);
    let out = (ring - wheel.hub - wheel.axis * (ring - wheel.hub).dot(wheel.axis)).normalize_or_zero();
    let target = ring + (out * face.cos() - wheel.axis * face.sin()) * (wheel.grips[side].tube + 0.008);
    // a thumb at rest is bent at both its joints, not held out straight
    for (i, bend) in [(1, 8.0_f32), (2, 15.0)] {
        let joint = base + i;
        let tip = end_of(pose);
        let axis = (tip - pose.pos[joint]).cross(wheel.nearest(side, tip) - pose.pos[joint]).normalize_or_zero();
        if axis != Vec3::ZERO {
            pose.rotate_subtree(joint, Quat::from_axis_angle(axis, bend.to_radians()));
        }
    }
    let limits = [18.0_f32, 35.0].map(f32::to_radians);
    let mut used = [0.0_f32; 2];
    for _ in 0..4 {
        for i in 0..2 {
            let joint = base + i;
            let at = pose.pos[joint];
            let turn = Quat::from_rotation_arc((end_of(pose) - at).normalize_or(along), (target - at).normalize_or(along));
            let (axis, angle) = turn.to_axis_angle();
            let angle = angle.min(limits[i] - used[i]).max(0.0);
            used[i] += angle;
            pose.rotate_subtree(joint, Quat::from_axis_angle(axis, angle));
        }
    }
    // rolled so its pad faces the rim and its nail the driver: the pad as the body's thumb is
    // built at rest (toward the palm, and toward the fingers' side)
    let hand_side = if side == 0 { 1.0 } else { -1.0 };
    let pad = pose.dq[base + 2] * Vec3::new(-hand_side * 0.733_212, -0.68, -1.05).normalize();
    let bone = (pose.pos[base + 2] - pose.pos[base + 1]).normalize_or_zero();
    let tip = end_of(pose);
    let flat = |v: Vec3| (v - bone * v.dot(bone)).normalize_or_zero();
    let (from, to) = (flat(pad), flat(wheel.nearest(side, tip) - tip));
    if from != Vec3::ZERO && to != Vec3::ZERO {
        let roll = bone.dot(from.cross(to)).atan2(from.dot(to)).clamp(-1.3, 1.3);
        pose.rotate_subtree(base + 1, Quat::from_axis_angle(bone, roll));
    }
    // then off the rim where it went in, and down onto it where it stands off
    let axes = [0, 1, 2].map(|i| {
        let at = pose.pos[base + i];
        let tip = end_of(pose);
        (tip - at).cross(wheel.nearest(side, tip) - at).normalize_or(wheel.axis)
    });
    skin.let_out(pose, wheel, side, base, axes, want);
    skin.draw_in(pose, wheel, side, base, axes, want);
}
