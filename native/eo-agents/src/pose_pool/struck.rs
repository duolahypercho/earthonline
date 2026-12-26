//! (`--struck-joints`) A person whom a car knocked down, between the thirteen parts that the
//! physics moves (eo-player `people_joints`) and the 55 joints that are drawn. The parts, in both:
//! pelvis, trunk, head, left upper arm and forearm, right the same, left thigh, shin and foot,
//! right the same. A part's turn is from the bind pose, as a joint's `dq` is.
use super::*;

pub const PARTS: usize = 13;

/// The joint whose turn each part has.
const JOINT: [usize; PARTS] = [
    J_PELVIS, J_SPINE2, J_HEAD, J_L_UARM, J_L_FARM, J_R_UARM, J_R_FARM, J_L_THIGH, J_L_CALF, J_L_FOOT, J_R_THIGH, J_R_CALF, J_R_FOOT,
];

/// Where each part begins and ends in a bind pose, metres at `scale`.
pub fn figure(bind: &[[f32; 3]], scale: f32) -> ([Vec3; PARTS], [Vec3; PARTS]) {
    let at = |k: usize| Vec3::from(bind[k]) * scale;
    let mut joint = JOINT.map(at);
    // The trunk bends at the waist and the head at the neck.
    (joint[1], joint[2]) = (at(J_SPINE1), at(J_NECK));
    let beyond = |a: usize, b: usize, m: f32| at(b) + (at(b) - at(a)).normalize_or_zero() * m * scale;
    let end = [
        at(J_SPINE1),
        at(J_NECK),
        // From the head's joint, under the ears, to the crown.
        at(J_HEAD) + Vec3::Y * 0.19 * scale,
        at(J_L_FARM),
        beyond(J_L_FARM, J_L_HAND, 0.10),
        at(J_R_FARM),
        beyond(J_R_FARM, J_R_HAND, 0.10),
        at(J_L_CALF),
        at(J_L_FOOT),
        at(J_L_TOE) + Vec3::Z * 0.05 * scale,
        at(J_R_CALF),
        at(J_R_FOOT),
        at(J_R_TOE) + Vec3::Z * 0.05 * scale,
    ];
    (joint, end)
}

/// How a drawn pose holds the parts: the pelvis, metres at `scale`, and each part's turn.
pub fn stance(pose: &BipPose, scale: f32) -> (Vec3, [Quat; PARTS]) {
    (pose.pos[J_PELVIS] * scale, JOINT.map(|k| pose.dq[k]))
}

/// The pose that a figure at `root` (feet, turn, scale) is drawn in when its parts are at `pelvis`
/// with `turns`, both in the world. Hands, fingers and the face keep `live`'s hold and look, and
/// `live` itself takes over by `resumed`, 0 to 1.
pub fn pose(live: &BipPose, bind: &[[f32; 3]], root: (Vec3, Quat, f32), pelvis: Vec3, turns: &[Quat; PARTS], resumed: f32) -> BipPose {
    let back = root.1.inverse();
    let mut out = live.clone();
    out.pos[J_PELVIS] = back * (pelvis - root.0) / root.2;
    let part = turns.map(|t| (back * t).normalize());
    let mut set = [false; LIVE_POSE_JOINTS];
    for (k, turn) in JOINT.into_iter().zip(part) {
        (out.dq[k], set[k]) = (turn, true);
    }
    // The spine bends by thirds from the pelvis to the chest, the neck half as far as the head.
    for (k, turn) in [(J_SPINE, part[0].slerp(part[1], 1.0 / 3.0)), (J_SPINE1, part[0].slerp(part[1], 2.0 / 3.0)), (J_NECK, part[1].slerp(part[2], 0.5))] {
        (out.dq[k], set[k]) = (turn, true);
    }
    // A stride's toes would go on treading the air.
    for (toe, foot) in [(J_L_TOE, J_L_FOOT), (J_R_TOE, J_R_FOOT)] {
        (out.dq[toe], set[toe]) = (out.dq[foot], true);
    }
    for k in 0..LIVE_POSE_JOINTS {
        if let Some(on) = JOINT_PARENT[k].filter(|_| !set[k]) {
            out.dq[k] = (out.dq[on] * live.dq[on].inverse() * live.dq[k]).normalize();
        }
    }
    out.solve_fk(bind);
    out.blend_uniform(live, bind, resumed);
    out
}

/// The pose that `BipPose::write_skin_rows` wrote into a hero's slot.
pub fn read_skin_rows(rows: &[[f32; 4]], bind: &[[f32; 3]]) -> Option<BipPose> {
    let mut out = BipPose::bind(bind);
    for (k, b) in bind.iter().enumerate().take(LIVE_POSE_JOINTS) {
        let [r0, r1, r2] = *rows.get(k * 3..k * 3 + 3)? else { return None };
        let at = Vec3::from(*b).extend(1.0);
        out.pos[k] = Vec3::new(Vec4::from(r0).dot(at), Vec4::from(r1).dot(at), Vec4::from(r2).dot(at));
        let turn = Quat::from_mat3(&Mat3::from_cols_array_2d(&[[r0[0], r0[1], r0[2]], [r1[0], r1[1], r1[2]], [r2[0], r2[1], r2[2]]]).transpose());
        if turn.is_finite() {
            out.dq[k] = turn.normalize();
        }
    }
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Standing straight with the arms out to the sides, as rigs are bound.
    fn bind() -> Vec<[f32; 3]> {
        let mut b = vec![[0.0; 3]; LIVE_POSE_JOINTS];
        for (k, at) in [
            (J_PELVIS, [0.0, 0.97, 0.0]), (J_SPINE, [0.0, 1.05, 0.0]), (J_SPINE1, [0.0, 1.17, 0.0]), (J_SPINE2, [0.0, 1.30, 0.0]), (J_NECK, [0.0, 1.48, 0.0]),
            (J_HEAD, [0.0, 1.58, 0.0]), (J_JAW, [0.0, 1.56, 0.03]), (J_LEYE, [0.03, 1.66, 0.08]), (J_REYE, [-0.03, 1.66, 0.08]),
        ] {
            b[k] = at;
        }
        for (x, clavicle, finger, thigh) in [(1.0, J_L_CLAV, J_L_FINGER0, J_L_THIGH), (-1.0, J_R_CLAV, J_R_FINGER0, J_R_THIGH)] {
            for (k, out) in [(0, 0.03), (1, 0.18), (2, 0.46), (3, 0.72)] {
                b[clavicle + k] = [x * out, 1.42, 0.0];
            }
            for k in 0..15 {
                b[finger + k] = [x * (0.78 + 0.03 * (k % 3) as f32), 1.42, 0.02 * (k / 3) as f32 - 0.04];
            }
            for (k, at) in [(0, [0.09, 0.93, 0.0]), (1, [0.09, 0.50, 0.0]), (2, [0.09, 0.08, 0.0]), (3, [0.09, 0.02, 0.13])] {
                b[thigh + k] = [x * at[0], at[1], at[2]];
            }
        }
        b
    }

    fn walking(bind: &[[f32; 3]]) -> BipPose {
        let mut p = BipPose::bind(bind);
        p.rotate_subtree(J_L_UARM, Quat::from_rotation_z(-1.4));
        p.rotate_subtree(J_R_UARM, Quat::from_rotation_z(1.4));
        p.rotate_subtree(J_R_FARM, Quat::from_rotation_x(-1.2));
        p.rotate_subtree(J_R_HAND, Quat::from_rotation_x(-0.4));
        p.rotate_subtree(J_L_THIGH, Quat::from_rotation_x(-0.5));
        p.rotate_subtree(J_L_CALF, Quat::from_rotation_x(0.7));
        p.rotate_subtree(J_SPINE, Quat::from_rotation_y(0.05));
        p.rotate_subtree(J_SPINE1, Quat::from_rotation_y(0.05));
        p.rotate_subtree(J_SPINE2, Quat::from_rotation_y(0.05));
        p.rotate_subtree(J_NECK, Quat::from_rotation_y(-0.1));
        p.rotate_subtree(J_HEAD, Quat::from_rotation_y(-0.1));
        p
    }

    fn apart(a: &BipPose, b: &BipPose) -> f32 {
        (0..LIVE_POSE_JOINTS).fold(0.0f32, |m, k| m.max((a.pos[k] - b.pos[k]).length()).max(a.dq[k].angle_between(b.dq[k]) * 0.1))
    }

    /// Nothing moves when the parts take a person over, wherever and however they stand.
    #[test]
    fn struck_parts_draw_the_pose_that_they_were_taken_from() {
        let bind = bind();
        let live = walking(&bind);
        let mut rows = Vec::new();
        live.write_skin_rows(&bind, &mut rows);
        let live = {
            let read = read_skin_rows(&rows, &bind).unwrap();
            assert!(apart(&read, &live) < 1e-3, "{}", apart(&read, &live));
            read
        };
        let root = (Vec3::new(812.0, 31.5, -240.0), Quat::from_rotation_y(2.2) * Quat::from_rotation_x(0.3), 0.93);
        let (pelvis, turns) = stance(&live, root.2);
        let drawn = pose(&live, &bind, root, root.0 + root.1 * pelvis, &turns.map(|t| root.1 * t), 0.0);
        let off = apart(&drawn, &live);
        assert!(off < 0.012, "{off} m or a tenth of a radian");
    }

    /// Each part turns its own joints, bones keep their length, and the crowd's pose takes over.
    #[test]
    fn struck_parts_turn_against_each_other_and_give_way_to_the_live_pose() {
        let bind = bind();
        let live = walking(&bind);
        let root = (Vec3::new(5.0, 0.0, 2.0), Quat::from_rotation_y(-0.7), 1.0);
        let (pelvis, turns) = stance(&live, 1.0);
        let mut world = turns.map(|t| root.1 * t);
        // The left knee bends and the head turns: nothing else may.
        world[8] *= Quat::from_rotation_x(0.9);
        world[2] *= Quat::from_rotation_y(0.6);
        let drawn = pose(&live, &bind, root, root.0 + root.1 * pelvis, &world, 0.0);
        assert!((drawn.dq[J_L_CALF].angle_between(live.dq[J_L_CALF]) - 0.9).abs() < 1e-3);
        assert!((drawn.dq[J_JAW].angle_between(live.dq[J_JAW]) - 0.6).abs() < 1e-3, "the face goes with the head");
        assert!(drawn.dq[J_R_HAND].angle_between(live.dq[J_R_HAND]) < 1e-3 && drawn.dq[J_R_CALF].angle_between(live.dq[J_R_CALF]) < 1e-3);
        for k in 1..LIVE_POSE_JOINTS {
            let on = JOINT_PARENT[k].unwrap();
            let bone = |p: &BipPose| (p.pos[k] - p.pos[on]).length();
            assert!((bone(&drawn) - bone(&BipPose::bind(&bind))).abs() < 1e-4, "joint {k}");
        }
        let (half, all) = (pose(&live, &bind, root, pelvis, &world, 0.5), pose(&live, &bind, root, pelvis, &world, 1.0));
        assert!(apart(&all, &live) < 1e-3 && apart(&half, &live) > 0.01);
    }

    /// The parts of a figure bound with its arms out have the lengths of its bones.
    #[test]
    fn struck_parts_begin_where_the_joints_are() {
        let bind = bind();
        let (joint, end) = figure(&bind, 0.9);
        for part in 0..PARTS {
            assert!((end[part] - joint[part]).length() > 0.05, "part {part}");
        }
        assert!((joint[3] - Vec3::new(0.18, 1.42, 0.0) * 0.9).length() < 1e-5 && (end[8] - joint[9]).length() < 1e-5);
        assert!((end[2].y - 1.77 * 0.9).abs() < 1e-3, "the crown");
    }
}
