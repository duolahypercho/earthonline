//! Follow one commuter through two turns, braking and a complete dismount.
use super::*;
use eo_agents::{GpuAgent, library::Library, pose_edit::Side, rig};
use eo_player::bicycle::Bicycle;
use glam::{DQuat, Quat};
use std::f64::consts::TAU;

pub(super) const FRAMES: usize = 435;
const MOUNT: usize = 1;
const PEDAL: usize = 62;
const LEFT: std::ops::Range<usize> = 116..170;
const RIGHT: std::ops::Range<usize> = 183..248;
const BRAKE: usize = 300;
const DISMOUNT: usize = 370;

pub(super) fn input(i: usize, enabled: bool) -> StepInput {
    StepInput {
        vehicle_toggle: enabled && matches!(i, MOUNT | DISMOUNT),
        keyboard_forward: (PEDAL..BRAKE).contains(&i),
        keyboard_reverse: (BRAKE..DISMOUNT).contains(&i),
        steer: if LEFT.contains(&i) {
            0.8
        } else if RIGHT.contains(&i) {
            -0.85
        } else {
            0.0
        },
        ..Default::default()
    }
}

pub(super) fn keyframe(i: usize) -> bool {
    matches!(i, 0 | 30 | 60 | 145 | 210 | 230 | 270 | 365 | 395 | 430)
}

/// Translate the camera with the frame, preserving a fixed world bearing so a turn is visible.
pub(super) fn camera(datum: DVec3, heading: DQuat, aspect: f32, far: f32) -> Camera {
    let at = datum + heading * DVec3::new(0.08, 0.87, 0.03);
    let eye = at + heading * DVec3::new(3.05, 0.56, 1.12);
    let forward = (at - eye).normalize();
    Camera {
        far,
        fov_y_deg: 42.0,
        ..Camera::new(
            eye.as_vec3(),
            forward.x.atan2(-forward.z) as f32,
            forward.y.asin() as f32,
            aspect,
        )
    }
}

#[derive(Default)]
pub(super) struct Ride {
    previous_crank: f64,
    previous_yaw: Option<f64>,
    crank_travel: f64,
    left_yaw: f64,
    right_yaw: f64,
    peak_speed: f64,
    contacts: usize,
    max_palm_gap: f32,
    max_sole_gap: f32,
}

impl Ride {
    pub(super) fn step(&mut self, i: usize, bike: &Bicycle) {
        self.crank_travel += (bike.crank_angle - self.previous_crank).rem_euclid(TAU);
        self.previous_crank = bike.crank_angle;
        let yaw_change = bike.yaw - self.previous_yaw.replace(bike.yaw).unwrap_or(bike.yaw);
        if LEFT.contains(&i) {
            self.left_yaw += yaw_change;
        }
        if RIGHT.contains(&i) {
            self.right_yaw += yaw_change;
        }
        self.peak_speed = self.peak_speed.max(bike.speed);
        if keyframe(i) {
            println!(
                "bicycle_ride frame {i}: {:.2} crank turns, {:.2} m/s, steer {:.1}°, lean {:.1}°",
                self.crank_travel / TAU,
                bike.speed,
                bike.steer.to_degrees(),
                bike.lean.to_degrees()
            );
        }
    }

    /// Sample the two instances that will be uploaded this frame, including their
    /// independent world transforms, crank, inclined headset and interpolated skin.
    pub(super) fn contacts(
        &mut self,
        lib: &Library,
        instances: &[GpuAgent],
    ) -> Result<()> {
        let model = lib
            .meta
            .bicycle
            .as_ref()
            .context("bicycle rig is missing")?;
        let frame = instances
            .iter()
            .find(|a| a.model == model.index)
            .context("bicycle mesh is missing")?;
        let id = lib.meta.player_model;
        let rider = instances
            .iter()
            .find(|a| a.model == id && a.flags & eo_agents::AGENT_PLAYER != 0)
            .context("rider mesh is missing")?;
        let world =
            |a: &GpuAgent, p: Vec3| Vec3::from(a.pos) + Quat::from_array(a.rot) * (a.scale * p);
        let anchors = &model.anchors;
        let saddle = Vec3::from(anchors.saddle);
        let headset = Vec3::from(anchors.steer_lower);
        let axis = (Vec3::from(anchors.steer_upper) - headset).normalize();
        let steer = |p: Vec3, angle| headset + Quat::from_axis_angle(axis, angle) * (p - headset);
        let contact = {
            let neutral = GpuAgent {
                pos: [0.0; 3],
                rot: Quat::IDENTITY.to_array(),
                scale: 1.0,
                ..*rider
            };
            let joint =
                |j| rig::joint_at(lib, &neutral, j).context("rider bind or baked pose is missing");
            let person = lib
                .meta
                .people_models
                .iter()
                .position(|&m| m == rider.model)
                .context("rider is outside the roster")?;
            let bind = &lib.meta.motion.group_bind[lib.meta.motion.person_group[person] as usize];
            let measure = |side: Side| -> Result<(Vec3, Vec3)> {
                let palm = joint(side.j("Hand"))?.lerp(joint(side.j("Finger2"))?, 0.65);
                let toe = side.j("Toe0");
                Ok((
                    steer(palm + saddle, rider.steer) - saddle,
                    joint(toe)? - Vec3::Y * bind[toe][1].max(0.015),
                ))
            };
            [measure(Side::Left)?, measure(Side::Right)?]
        };
        let crank = Vec3::from(anchors.crank);
        for ((palm, sole), grip, pedal) in [
            (contact[0], anchors.grip_left, anchors.pedal_left),
            (contact[1], anchors.grip_right, anchors.pedal_right),
        ] {
            self.max_palm_gap = self
                .max_palm_gap
                .max(world(rider, palm).distance(world(frame, steer(grip.into(), frame.steer))));
            let top = crank
                + Quat::from_rotation_x(frame.clip_phase) * (Vec3::from(pedal) - crank)
                + 0.012 * Vec3::Y;
            self.max_sole_gap = self
                .max_sole_gap
                .max(world(rider, sole).distance(world(frame, top)));
        }
        self.contacts += 1;
        Ok(())
    }

    pub(super) fn finish(&self, on_foot: bool, rendered: bool) -> Result<()> {
        println!(
            "bicycle_ride: {:.2} crank revolutions, left/right heading changes {:+.1}°/{:+.1}°, peak {:.2} m/s",
            self.crank_travel / TAU,
            self.left_yaw.to_degrees(),
            self.right_yaw.to_degrees(),
            self.peak_speed
        );
        anyhow::ensure!(
            self.crank_travel >= TAU && self.peak_speed > 1.0,
            "bicycle_ride did not complete one crank revolution in motion"
        );
        anyhow::ensure!(
            self.left_yaw > 0.15 && self.right_yaw < -0.15,
            "bicycle_ride must change heading in both directions"
        );
        anyhow::ensure!(on_foot, "bicycle_ride did not finish dismounting");
        if rendered {
            println!(
                "bicycle_ride: {} seated frames, max palm/grip {:.1} mm, sole/tread {:.1} mm",
                self.contacts,
                self.max_palm_gap * 1000.0,
                self.max_sole_gap * 1000.0
            );
            anyhow::ensure!(
                self.contacts > 200 && self.max_palm_gap < 0.045 && self.max_sole_gap < 0.027,
                "bicycle_ride lost hand or foot contact"
            );
        }
        Ok(())
    }
}
