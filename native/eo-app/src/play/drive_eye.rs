//! The driver's view (F5 in a car): the lens at the driver's eye over the body's own seat, looking
//! down the road, with a little give of the head under braking and in turns. Its numbers are the
//! live settings `car/cockpit` (eo-assets data/settings.json), for every body or one.

use eo_agents::library::Library;
use eo_assets::material_live::scoped_revision;
use eo_data::scoped::Here;
use eo_player::{CameraView, Mode, Player, camera::DriveCamera, world::CollisionWorld};
use glam::{DQuat, DVec3};

const RECORD: &str = "car/cockpit";

/// The record's numbers.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Numbers {
    pub fov_deg: f64,
    /// The eye over the seat's anchor, and behind it, in metres.
    pub eye_up_m: f64,
    pub eye_back_m: f64,
    pub pitch_down_deg: f64,
    pub near_m: f64,
    /// Metres the head gives per m/s^2 (0: the head is still).
    pub head_m_per_mps2: f64,
}

/// As the table ships them.
impl Default for Numbers {
    fn default() -> Self {
        Self { fov_deg: 65.0, eye_up_m: 0.635, eye_back_m: 0.02, pitch_down_deg: 4.0, near_m: 0.035, head_m_per_mps2: 0.004 }
    }
}

impl Numbers {
    fn read(body: &str) -> anyhow::Result<Self> {
        let s = crate::scoped_settings::store()?;
        let asset = format!("vehicle/{body}");
        let here = Here { asset: Some(&asset), ..crate::scoped_settings::in_city(&s) };
        let get = |field: &str, own: f64| s.resolve_number(&format!("{RECORD}.{field}"), &here, own);
        let d = Self::default();
        Ok(Self {
            fov_deg: get("fov_deg", d.fov_deg)?,
            eye_up_m: get("eye_up_m", d.eye_up_m)?,
            eye_back_m: get("eye_back_m", d.eye_back_m)?,
            pitch_down_deg: get("pitch_down_deg", d.pitch_down_deg)?,
            near_m: get("near_m", d.near_m)?,
            head_m_per_mps2: get("head_m_per_mps2", d.head_m_per_mps2)?,
        })
    }
}

/// The farthest the head gives, and its spring's rate (rad/s, about 1.5 Hz): estimates.
const HEAD_MAX_M: f64 = 0.03;
const HEAD_OMEGA: f64 = 9.4;

/// The head on its critically damped spring, in the body frame (x left, z ahead).
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct Head {
    at: DVec3,
    velocity: DVec3,
    /// Last frame's vehicle, speed and heading.
    last: Option<(usize, f64, f64)>,
}

impl Head {
    /// The head's offset after `dt`: forward under braking, to the outside of a turn.
    pub(super) fn step(&mut self, vehicle: usize, speed: f64, yaw: f64, gain: f64, dt: f64) -> DVec3 {
        let last = self.last.replace((vehicle, speed, yaw));
        let Some((_, was, from)) = last.filter(|l| l.0 == vehicle && dt > 1e-4 && dt < 0.25 && gain > 0.0) else {
            (self.at, self.velocity) = (DVec3::ZERO, DVec3::ZERO);
            return DVec3::ZERO;
        };
        let turned = (yaw - from).sin().atan2((yaw - from).cos());
        // one g and a half each way at most: a crash or a placed car must not throw the head
        let along = ((speed - was) / dt).clamp(-15.0, 15.0);
        let across = (speed * turned / dt).clamp(-15.0, 15.0);
        let target = (DVec3::new(-across, 0.0, -along) * gain).clamp_length_max(HEAD_MAX_M);
        // the exact step of a critically damped spring, stable at any frame time
        let x = self.at - target;
        let k = self.velocity + x * HEAD_OMEGA;
        let fade = (-HEAD_OMEGA * dt).exp();
        self.at = target + (x + k * dt) * fade;
        self.velocity = (self.velocity - k * HEAD_OMEGA * dt) * fade;
        self.at
    }
}

/// The seat's anchor in the body's own metres: the cooked seat, else from the body's size.
fn seat(lib: Option<&Library>, body: &str, width: f64, height: f64) -> DVec3 {
    lib.and_then(|lib| lib.meta.driver_cabins.get(&lib.model(body)?))
        .map_or_else(|| DVec3::new(0.19 * width, 0.34 * height, 0.0), |c| glam::Vec3::from_array(c.seat).as_dvec3())
}

/// The eye in the body frame.
pub(super) fn eye_in_body(seat: DVec3, n: &Numbers, scale: f64) -> DVec3 {
    (seat + DVec3::new(0.0, n.eye_up_m, -n.eye_back_m)) * scale
}

/// The look in the body frame's turn: the mouse's look about, then down.
fn look(n: &Numbers, orbit_yaw: f64, orbit_pitch: f64) -> DQuat {
    // a head turns about 150 degrees each way with the shoulders
    let yaw = orbit_yaw.clamp(-2.6, 2.6);
    let pitch = n.pitch_down_deg.to_radians() + orbit_pitch - DriveCamera::default().pitch;
    DQuat::from_rotation_y(yaw) * DQuat::from_rotation_x(pitch.clamp(-1.2, 1.2))
}

#[derive(Default)]
pub(super) struct DriveEye {
    head: Head,
    made: Option<(u64, String)>,
    numbers: Numbers,
}

impl DriveEye {
    /// Put `view` at the driver's eye. The near plane's distance, or None on foot.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn view(&mut self, view: &mut CameraView, player: &Player, cw: &CollisionWorld, lib: Option<&Library>, body: Option<&str>, dt: f64) -> Option<f32> {
        let Mode::Driving(i) = player.mode else {
            self.head = Head::default();
            return None;
        };
        let v = &player.vehicles[i];
        let body = body.unwrap_or(v.spec.config.model.body());
        let made = (scoped_revision(), body.to_owned());
        if self.made.as_ref() != Some(&made) {
            self.numbers = Numbers::read(body).inspect_err(|e| eprintln!("driver's view: {e:#}")).unwrap_or_default();
            self.made = Some(made);
            if let Ok(mut s) = crate::scoped_settings::store() {
                s.set_drawn(RECORD);
            }
        }
        let n = self.numbers;
        let (_, rotation) = player.drawn_vehicle_pose(i, cw);
        let ahead = rotation * DVec3::Z;
        let head = self.head.step(i, v.forward_speed(cw), ahead.x.atan2(ahead.z), n.head_m_per_mps2, dt);
        let scale = eo_data::groundscale::vehicles();
        let eye = eye_in_body(seat(lib, body, v.spec.width, v.spec.height), &n, scale) + head;
        view.eye = player.drawn_vehicle_datum(i, cw) + rotation * eye;
        view.forward = rotation * look(&n, player.drive_cam.orbit_yaw, player.drive_cam.pitch) * DVec3::Z;
        view.fov_deg = n.fov_deg;
        view.roll = 0.0;
        // the seated body is drawn: its arms on the wheel (the shader leaves out its head)
        view.body_visible = true;
        Some(n.near_m as f32)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_table_ships_the_numbers_the_code_falls_back_to() {
        assert_eq!(Numbers::read("sedan").unwrap(), Numbers::default());
    }

    #[test]
    fn the_eye_stands_over_the_seat_at_the_drivers_side() {
        // the box truck's own Eye_FL node: 0.65 m over and 0.02 m behind its Seat_FL
        let eye = eye_in_body(DVec3::new(0.5, 1.44, 2.66), &Numbers::default(), 1.0);
        assert!((eye - DVec3::new(0.5, 2.09, 2.64)).length() < 0.02, "{eye}");
    }

    #[test]
    fn braking_carries_the_head_forward_and_a_left_turn_to_the_right_and_no_further() {
        let gain = Numbers::default().head_m_per_mps2;
        let (mut head, mut speed, mut yaw) = (Head::default(), 30.0, 0.0);
        let mut at = DVec3::ZERO;
        for _ in 0..120 {
            speed -= 8.0 / 60.0;
            at = head.step(0, speed, yaw, gain, 1.0 / 60.0);
            assert!(at.length() <= HEAD_MAX_M + 1e-9);
        }
        assert!(at.z > 0.025 && at.x.abs() < 1e-9, "{at}");
        let mut head = Head::default();
        for _ in 0..120 {
            yaw += 0.3 / 60.0;
            at = head.step(0, 15.0, yaw, gain, 1.0 / 60.0);
        }
        assert!(at.x < -0.015, "{at}");
    }

    #[test]
    fn a_still_head_and_a_new_car_start_at_rest() {
        let mut head = Head::default();
        head.step(0, 30.0, 0.0, 0.004, 0.016);
        assert_eq!(head.step(0, 0.0, 0.0, 0.0, 0.016), DVec3::ZERO);
        assert_eq!(head.step(1, 30.0, 1.0, 0.004, 0.016), DVec3::ZERO);
    }
}
