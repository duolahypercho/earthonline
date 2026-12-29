//! A reversible, station-relative mounting pose. Progress always runs from
//! the standing mark to the saddle. Dismount evaluates the same function
//! backwards at the crank angle where the bike stopped.
use super::*;
use crate::{
    HERO_MAX_JOINTS,
    occupants::{Posture, bicycle_mount_shift, smooth},
    pose_pool::sample_baked_slot,
};

#[derive(Clone, Copy, Debug)]
pub struct Transfer {
    /// Actual simulation foot mark and facing, in the same world as the bike.
    pub ground: Vec3,
    pub heading: Quat,
    /// Ground endpoint, including the approach heading before turning.
    pub stand: Vec3,
    pub standing_heading: Quat,
    /// 0 at the stand, 1 on the saddle. No clock or accumulated state.
    pub progress: f32,
}

impl Transfer {
    fn root(self, body: &GpuAgent, saddle: Vec3) -> Vec3 {
        // The sim already moves the person across the lane. Only the
        // remaining vertical and longitudinal saddle offset belongs here.
        self.ground + Quat::from_array(body.rot) * saddle * bicycle_mount_shift(self.progress)
    }
}

fn from_rows(bind: &[[f32;3]], rows: &[[f32;4]]) -> BipPose {
    let mut pose = BipPose::default();
    for (k, m) in rows.chunks_exact(3).take(LIVE_POSE_JOINTS).enumerate() {
        let matrix = Mat4::from_cols(Vec4::from(m[0]), Vec4::from(m[1]), Vec4::from(m[2]), Vec4::W).transpose();
        pose.pos[k] = matrix.transform_point3(bind[k].into());
        pose.dq[k] = Quat::from_mat4(&matrix).normalize();
    }
    pose
}

impl RiderFit<'_> {
    /// Input rows are the already fitted seated pose at the actual crank.
    /// Output is one replacement rider instance and one posed palette.
    pub fn transfer(
        &self, lib: &Library, body: &GpuAgent, rider: &mut GpuAgent, rows: &mut [[f32; 4]],
        ground: (Vec3, Quat), stand: (Vec3, Quat), progress: f32,
    ) -> Result<()> {
        let sample = Transfer {
            ground: ground.0, heading: ground.1, stand: stand.0, standing_heading: stand.1, progress,
        };
        let t = sample.progress;
        ensure!((0. ..=1.).contains(&t) && sample.ground.is_finite() && sample.stand.is_finite()
            && sample.heading.is_normalized() && sample.standing_heading.is_normalized(),
            "invalid transfer sample");
        ensure!(rider.model == self.model && rider.clip == RIDING_CLIP && rider.scale > 0.
            && body.model == self.bike.index && body.clip == VEHICLE_CLIP
            && rows.len() >= HERO_MAX_JOINTS * 3, "invalid seated input");
        let bike_origin = Vec3::from(body.pos);
        let bike_rotation = Quat::from_array(body.rot);
        let start = bike_rotation.inverse() * (sample.stand - bike_origin);
        ensure!((start.x.abs() - 0.90).abs() < 0.025 && start.z.abs() < 0.025
            && start.y.abs() < 0.015, "stand is not beside the bike");
        let side = start.x.signum();
        let saddle = Vec3::from(self.bike.anchors.saddle);
        if t == 1. {
            // Exactly the seated instance and palette used for the next ride.
            return Ok(());
        }
        let model = &lib.models[self.model as usize];
        let mut source = *rider;
        let mount = |progress: f32| -> Result<BipPose> {
            let mut a = source;
            ensure!(Posture::MountBicycle { progress, side }.apply(lib, &mut a), "missing mount clip");
            Ok(sample_baked_slot(lib, model.skeleton as usize, model.joints as usize, 3, a.clip_phase, self.bind))
        };
        let standing = mount(0.)?;
        let seated = from_rows(self.bind, rows);
        let mut pose = mount(t)?;
        let settle = smooth(0.63, 0.96, t);
        pose.blend_uniform(&seated, self.bind, settle);
        let root = sample.root(body, saddle);
        let scale = rider.scale;
        let from_station = |p: Vec3| sample.stand + sample.standing_heading * (p * scale);
        let from_seat = |p: Vec3| bike_origin + bike_rotation * (saddle + p * scale);
        let local = |p: Vec3| sample.heading.inverse() * (p - root) / scale;
        let bike_point = |p: Vec3| bike_origin + bike_rotation * p;
        let to_body = sample.heading.inverse() * bike_rotation;

        // Capture the two feet on their first ground positions. A rider
        // turning towards a bike must not rotate the supporting shoe in place.
        let mut soles = [Vec3::ZERO; 2];
        let mut turns = [Quat::IDENTITY; 2];
        for (i, foot) in [J_L_FOOT, J_R_FOOT].into_iter().enumerate() {
            let near = (i == 0) == (side > 0.);
            let leave = if near { smooth(0.05, 0.43, t) } else { smooth(0.27, 0.89, t) };
            let a = from_station(standing.pos[foot]);
            let b = from_seat(seated.pos[foot]);
            let mut ankle = a.lerp(b, leave);
            if near {
                // A step up onto the near pedal. The knee remains on the
                // outside of the frame until the rear shoe takes off.
                ankle += Vec3::Y * (0.105 * 4. * leave * (1. - leave));
            } else {
                // Bring the far foot aft and above the saddle, then down on
                // its side of the bike. The path is relative to the hardware
                // so the same pose works with either station orientation.
                let crest = bike_point(saddle + Vec3::new(side * 0.025, 0.18, -0.21));
                let approach = smooth(0.27, 0.60, t);
                let descend = smooth(0.60, 0.91, t);
                ankle = a.lerp(crest, approach).lerp(b, descend);
                ankle += bike_rotation * Vec3::new(-side * 0.23, 0.06, -0.10)
                    * (4. * descend * (1. - descend));
            }
            soles[i] = local(ankle);
            let start_rotation = sample.heading.inverse() * sample.standing_heading * standing.dq[foot];
            turns[i] = start_rotation.slerp(to_body * seated.dq[foot], leave);
        }
        // Keep the hip below the reach limit during the weight transfer.
        // The seated endpoint is already validated and requires no offset.
        let mut lower = 0_f32;
        for (i, foot) in [J_L_FOOT, J_R_FOOT].into_iter().enumerate() {
            let hip = foot - 2;
            let span = pose.pos[hip].distance(pose.pos[foot - 1])
                + pose.pos[foot - 1].distance(pose.pos[foot]);
            let d = pose.pos[hip] - soles[i];
            let max_y = ((span * 0.996).powi(2) - d.x*d.x - d.z*d.z).max(0.).sqrt();
            lower = lower.max(d.y - max_y);
        }
        for p in &mut pose.pos { p.y -= lower; }
        for (i, foot) in [J_L_FOOT, J_R_FOOT].into_iter().enumerate() {
            let sign = if i == 0 { 1. } else { -1. };
            let near = side == sign;
            let lift = if near { 0. } else { smooth(0.28, 0.52, t) * (1. - smooth(0.65, 0.92, t)) };
            let pole = Vec3::new(sign * 0.14 + side * 0.40 * lift, 0.75 * lift, 1. - 0.75 * lift);
            solve_two_bone_ik(&mut pose, foot - 2, foot - 1, foot, soles[i], to_body * pole);
            pose.rotate_subtree(foot, turns[i] * pose.dq[foot].inverse());
        }
        // Carry the authored reach into a fixed hand contact. Respect the
        // actual seated hand pose at the current crank, even when dismounting.
        for (i, hand) in [J_L_HAND, J_R_HAND].into_iter().enumerate() {
            let sign = if i == 0 { 1. } else { -1. };
            let grasp = if side == sign { smooth(0.06, 0.40, t) } else { smooth(0.22, 0.64, t) };
            let target = pose.pos[hand].lerp(local(from_seat(seated.pos[hand])), grasp);
            let orientation = pose.dq[hand].slerp(to_body * seated.dq[hand], grasp);
            solve_two_bone_ik(&mut pose, hand - 2, hand - 1, hand, target,
                to_body * Vec3::new(sign * 0.6, -0.8, 0.));
            pose.rotate_subtree(hand, orientation * pose.dq[hand].inverse());
        }
        // Use the standing sample exactly at the endpoint, independent of
        // the preceding animation or any pause in the simulation.
        if t == 0. { pose = standing; }
        let mut output = Vec::with_capacity(HERO_MAX_JOINTS * 3);
        pose.write_skin_rows(self.bind, &mut output);
        ensure!(output.iter().flatten().all(|v| v.is_finite()), "invalid mount palette");
        rows[..output.len()].copy_from_slice(&output);
        source.pos = root.to_array();
        source.rot = sample.heading.to_array();
        source.clip = 3;
        source.steer = 0.;
        source.anim = 0.;
        *rider = source;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn root_matches_stand_and_saddle_without_history() {
        let rotation = Quat::from_rotation_y(0.74);
        let body = GpuAgent { pos: [2., 0., -1.], rot: rotation.to_array(), ..Default::default() };
        let origin = Vec3::from(body.pos);
        let saddle = Vec3::from(super::super::super::rig().saddle);
        for side in [-1., 1.] {
            let stand = origin + rotation * Vec3::X * (side * 0.90);
            let sample = Transfer { stand, standing_heading: rotation, heading: rotation, ground: stand, progress: 0. };
            assert_eq!(sample.root(&body, saddle), stand);
            let end = Transfer { ground: origin, progress: 1., ..sample };
            assert_eq!(end.root(&body, saddle), origin + rotation * saddle);
            let stop = Transfer { ground: stand.lerp(origin, 0.39), progress: 0.43, ..sample };
            let paused = Transfer { heading: Quat::from_rotation_y(-0.52), ..stop };
            assert_eq!(stop.root(&body, saddle), paused.root(&body, saddle));
        }
    }
}
