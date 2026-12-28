//! Bake the player's cycling poses into the street avatar's existing palette.
//! Targets are in metres relative to the commuter's saddle (see its Blender rig).
use crate::pose_edit::{self, Side};
use crate::skeleton::{BipSkeleton, Pose};
use glam::{Quat, Vec3};

pub(crate) const STEPS: u32 = 24;
pub(crate) const MOUNT_STEPS: u32 = 14;
fn grip(sign: f32) -> Vec3 {
    let rig = crate::bicycle::rig();
    Vec3::from(if sign > 0.0 {
        rig.grip_left
    } else {
        rig.grip_right
    }) - Vec3::from(rig.saddle)
}

fn pedal(sign: f32, phase: f32) -> Vec3 {
    let rig = crate::bicycle::rig();
    let axle = Vec3::from(rig.crank);
    let rest = Vec3::from(if sign > 0.0 {
        rig.pedal_left
    } else {
        rig.pedal_right
    });
    axle + Quat::from_rotation_x(phase) * (rest - axle) + Vec3::Y * 0.012 - Vec3::from(rig.saddle)
}

pub(crate) fn bake(sk: &BipSkeleton, seated: &Pose) -> Vec<Pose> {
    let mut riding = seated.clone();
    let spine = pose_edit::joint("Bip01 Spine");
    let pivot = riding.0[spine];
    let wrist_at = |sign| grip(sign) + Vec3::new(0.0, 0.018, -0.060);
    // Hinge at the waist until this rider can hold both grips with soft elbows.
    // The roster includes both short and long torsos and limb lengths.
    let sides = [(Side::Left, 1.0), (Side::Right, -1.0)];
    let tilt = (0..=24)
        .map(|i| 0.32 + i as f32 * 0.035)
        .find(|angle| {
            let lean = Quat::from_rotation_x(*angle);
            sides.iter().all(|&(side, sign)| {
                let shoulder = seated.0[side.j("UpperArm")];
                let elbow = seated.0[side.j("Forearm")];
                let hand = seated.0[side.j("Hand")];
                let reach = shoulder.distance(elbow) + elbow.distance(hand);
                (pivot + lean * (shoulder - pivot)).distance(wrist_at(sign)) <= reach * 0.95
            })
        })
        .unwrap_or(1.16);
    pose_edit::rotate(
        sk,
        &mut riding.0,
        &mut riding.1,
        spine,
        pivot,
        Quat::from_rotation_x(tilt),
    );
    let neck = pose_edit::joint("Bip01 Neck");
    let at = riding.0[neck];
    pose_edit::rotate(
        sk,
        &mut riding.0,
        &mut riding.1,
        neck,
        at,
        Quat::from_rotation_x(-tilt * 0.67),
    );
    for (side, sign) in [(Side::Left, 1.0), (Side::Right, -1.0)] {
        // Wrist slightly behind the bar so the curled fingers hang over the grip.
        let wrist = wrist_at(sign);
        pose_edit::reach(
            sk,
            &mut riding.0,
            &mut riding.1,
            side,
            wrist,
            Vec3::new(sign * 0.6, -0.8, 0.0),
        );
        pose_edit::orient_hand(sk, &mut riding.0, &mut riding.1, side, Vec3::Z, -Vec3::Y);
        for finger in 1..5 {
            pose_edit::curl(
                sk,
                &mut riding.0,
                &mut riding.1,
                side,
                finger,
                [40.0, 62.0, 40.0],
            );
        }
    }
    let mut frames = Vec::with_capacity(STEPS as usize + 1);
    for i in 0..STEPS {
        let angle = i as f32 * std::f32::consts::TAU / STEPS as f32;
        let mut pose = riding.clone();
        for (side, sign) in [(Side::Left, 1.0), (Side::Right, -1.0)] {
            pose_edit::plant_shoe(sk, &mut pose, side, pedal(sign, angle), sign);
        }
        frames.push(pose);
    }
    frames.push(frames[0].clone());
    frames
}

/// From the ground on either side, place the near shoe on its pedal and lift the far leg
/// outward and over the frame. The root moves between the feet and saddle in the app.
pub(crate) fn mount(sk: &BipSkeleton, standing: &Pose, pedal_zero: &Pose, side: f32) -> Vec<Pose> {
    let far_leg = if side > 0.0 { Side::Right } else { Side::Left };
    let mut frames = Vec::with_capacity(MOUNT_STEPS as usize + 1);
    for i in 0..=MOUNT_STEPS {
        let t = i as f32 / MOUNT_STEPS as f32;
        let across = crate::occupants::bicycle_mount_shift(t);
        let mut pose = pose_edit::blend(sk, standing, pedal_zero, across);
        // Take the near grip first, then reach across as the rider comes over
        // the frame. Both hands keep their final pose at the seated endpoint.
        if t > 0.0 && t < 1.0 {
            let saddle = Vec3::from(crate::bicycle::rig().saddle);
            let start_root = Vec3::new(side * 0.90, -saddle.y, 0.04);
            let root = start_root * (1.0 - across);
            let near = if side > 0.0 { Side::Left } else { Side::Right };
            let step = crate::occupants::smooth(0.21, 0.58, t);
            let ground = start_root + pose_edit::sole(sk, standing, near);
            let near_shoe = ground.lerp(pedal(side, 0.0), step) + Vec3::Y * (0.10 * 4.0 * step * (1.0 - step));
            pose_edit::plant_shoe(sk, &mut pose, near, near_shoe - root, side);
            for (arm, sign) in [(Side::Left, 1.0), (Side::Right, -1.0)] {
                let grasp = if sign == side {
                    crate::occupants::smooth(0.0, 0.36, t)
                } else {
                    crate::occupants::smooth(0.17, 0.64, t)
                };
                let hand = arm.j("Hand");
                let contact = pedal_zero.0[hand] - root;
                let target = pose.0[hand].lerp(contact, grasp);
                pose_edit::reach(
                    sk,
                    &mut pose.0,
                    &mut pose.1,
                    arm,
                    target,
                    Vec3::new(sign * 0.6, -0.8, 0.0),
                );
            }
        }
        // The trailing knee passes aft of the saddle before settling on the opposite pedal.
        let lift = (std::f32::consts::PI * across).sin();
        if lift > 0.001 {
            let f = far_leg.j("Foot");
            let toe = far_leg.j("Toe0");
            let contact = pose.0[f] + sk.pos[toe] - sk.pos[f] - Vec3::Y * sk.pos[toe].y.max(0.015);
            pose_edit::plant_shoe(
                sk,
                &mut pose,
                far_leg,
                contact + Vec3::new(side * 0.30, 0.54, -0.26) * lift,
                -side,
            );
        }
        frames.push(pose);
    }
    frames
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{motion, skeleton};
    use glam::Vec4;

    /// Exercise the GPU palette for both sets of chair and standing tracks.
    #[test]
    fn soles_follow_opposite_pedals_and_wrists_reach_their_grips() {
        let Some(clips) = motion::MotionRoots::from_env().clips else {
            eprintln!("no motion clips, skipping pedal palette check");
            return;
        };
        let motion_manifest = motion::Manifest::clips().unwrap();
        let bytes = motion_manifest.read(&clips, &motion::clip_file("f-idle-neutral-01")).unwrap();
        let glb = crate::packed_glb::Glb::parse(&bytes).unwrap();
        let source = BipSkeleton::from_motion_nodes(motion::rest_nodes(&glb)).unwrap();
        let sk = crate::humans::bind();
        for prefix in ["f", "m"] {
            let take = |name: &str| {
                motion::load_rb_clip(&clips, &motion_manifest, &format!("{prefix}-{name}")).unwrap()
            };
            let standing = take("idle-neutral-01");
            let seated = take("sit-chair-idle-neutral-01");
            let table = skeleton::bake_list_on_bind(
                &sk,
                Some(&source),
                &[skeleton::BakeSrc::Vehicle {
                    standing: &standing,
                    seated: &seated,
                }],
                None, false, false, false, false,
            )
            .unwrap();
            let at = |i: u32, j: usize| {
                let r = ((crate::occupants::PEDAL + i) as usize * sk.pos.len() + j) * 3;
                let p = sk.pos[j].extend(1.0);
                Vec3::new(
                    Vec4::from(table.rows[r]).dot(p),
                    Vec4::from(table.rows[r + 1]).dot(p),
                    Vec4::from(table.rows[r + 2]).dot(p),
                )
            };
            for i in 0..=STEPS {
                let theta = i as f32 * std::f32::consts::TAU / STEPS as f32;
                for (side, sign) in [(Side::Left, 1.0), (Side::Right, -1.0)] {
                    let toe = side.j("Toe0");
                    let sole = at(i, toe) - Vec3::Y * sk.pos[toe].y.max(0.015);
                    let wrist = at(i, side.j("Hand"));
                    let knuckle = at(i, side.j("Finger2"));
                    let hand = wrist.lerp(knuckle, 0.65);
                    assert!(
                        hand.distance(grip(sign)) < 0.043,
                        "{} phase {i}: grip offset {:?}, wrist offset {:?}",
                        prefix,
                        hand - grip(sign),
                        wrist - grip(sign)
                    );
                    assert!(
                        sole.distance(pedal(sign, theta)) < 0.025,
                        "{} phase {i}: pedal offset {:?}",
                        prefix,
                        sole - pedal(sign, theta)
                    );
                }
            }
        }
    }
}
