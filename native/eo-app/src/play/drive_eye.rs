//! The driver's view (F5 in a car): the lens at the driver's eye over the body's own seat, looking
//! down the road, with a little give of the head under braking and in turns. Its numbers are the
//! live settings `car/cockpit` (eo-assets data/settings.json), for every body or one.

use eo_agents::library::Library;
use eo_assets::material_live::scoped_revision;
use eo_data::scoped::Here;
use eo_player::{CameraView, Mode, Player, camera::{DriveCamera, drive}, world::CollisionWorld};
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
    /// 1: the head rides the car, so the cabin holds still in the picture and the horizon
    /// tilts with the road; 0: the horizon stays level and the cabin rocks.
    pub roll_with_car: f64,
}

/// As the table ships them.
impl Default for Numbers {
    fn default() -> Self {
        Self { fov_deg: 55.0, eye_up_m: 0.635, eye_back_m: 0.12, pitch_down_deg: 3.0, near_m: 0.035, head_m_per_mps2: 0.004, roll_with_car: 1.0 }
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
            roll_with_car: get("roll_with_car", d.roll_with_car)?,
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
    /// Last frame's vehicle and heading.
    last: Option<(usize, f64)>,
    /// The speed and physics step it was last read at, and the acceleration between reads.
    read: (f64, u64),
    along: f64,
}

impl Head {
    /// The head's offset after `dt`: forward under braking, to the outside of a turn.
    /// The speed changes only with the physics' steps (`ticks`), so its change is taken over
    /// those, not over the frame's time: a picture faster than the steps would see it in jumps.
    pub(super) fn step(&mut self, vehicle: usize, speed: f64, ticks: u64, yaw: f64, gain: f64, dt: f64) -> DVec3 {
        let last = self.last.replace((vehicle, yaw));
        let Some((_, from)) = last.filter(|l| l.0 == vehicle && dt > 1e-4 && dt < 0.25 && gain > 0.0) else {
            (self.at, self.velocity) = (DVec3::ZERO, DVec3::ZERO);
            (self.read, self.along) = ((speed, ticks), 0.0);
            return DVec3::ZERO;
        };
        let turned = (yaw - from).sin().atan2((yaw - from).cos());
        // one g and a half each way at most: a crash or a placed car must not throw the head
        let steps = ticks.saturating_sub(self.read.1);
        if steps > 0 {
            self.along = ((speed - self.read.0) / (steps as f64 * eo_player::tuning::FIXED_STEP_S)).clamp(-15.0, 15.0);
            self.read = (speed, ticks);
        }
        let along = self.along;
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

/// A seat this high over the ground is an upright cab's (the box truck's is 1.44 m, a car's 0.5 m):
/// its driver sits over the hip rather than leaning back, and looks down the road from up there.
const UPRIGHT_SEAT_M: f64 = 1.0;
/// Its eye behind the anchor: the box truck file's own Eye_FL node.
const UPRIGHT_BACK_M: f64 = 0.02;
/// Its extra look down, degrees: estimate, so the dash's top stays in the picture.
const UPRIGHT_PITCH_DEG: f64 = 5.0;

/// The record's numbers for a body with its seat at `seat`.
fn for_seat(mut n: Numbers, seat: DVec3) -> Numbers {
    if seat.y > UPRIGHT_SEAT_M {
        n.eye_back_m = n.eye_back_m.min(UPRIGHT_BACK_M);
        n.pitch_down_deg += UPRIGHT_PITCH_DEG;
    }
    n
}

/// The eye in the body frame.
pub(super) fn eye_in_body(seat: DVec3, n: &Numbers, scale: f64) -> DVec3 {
    (seat + DVec3::new(0.0, n.eye_up_m, -n.eye_back_m)) * scale
}

/// The look in the body frame's turn: the mouse's look about, then down.
fn look(n: &Numbers, orbit_yaw: f64, orbit_pitch: f64) -> DQuat {
    let yaw = orbit_yaw.clamp(-drive::HEAD_YAW_MAX, drive::HEAD_YAW_MAX);
    let pitch = n.pitch_down_deg.to_radians() + orbit_pitch - DriveCamera::default().pitch;
    DQuat::from_rotation_y(yaw) * DQuat::from_rotation_x(pitch.clamp(-1.2, 1.2))
}

/// The camera's roll (radians, eo-render `Camera::roll`: positive, its right side down) that
/// puts the picture's up along `up` for a lens looking along `forward`.
pub(super) fn roll_of(forward: DVec3, up: DVec3) -> f64 {
    let f = forward.normalize_or(DVec3::Z);
    let yaw = f.x.atan2(-f.z);
    let right = DVec3::new(yaw.cos(), 0.0, yaw.sin());
    up.dot(right).atan2(up.dot(right.cross(f)))
}

#[derive(Default)]
pub(super) struct DriveEye {
    head: Head,
    made: Option<(u64, String)>,
    numbers: Numbers,
    seated: bool,
}

impl DriveEye {
    /// Whether this frame's picture cuts between the chase view and the driver's.
    pub(super) fn cut(&mut self, seated: bool) -> bool {
        std::mem::replace(&mut self.seated, seated) != seated
    }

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
        let seat = seat(lib, body, v.spec.width, v.spec.height);
        let n = for_seat(self.numbers, seat);
        let (_, rotation) = player.drawn_vehicle_pose(i, cw);
        let ahead = rotation * DVec3::Z;
        let head = self.head.step(i, v.forward_speed(cw), player.ticks, ahead.x.atan2(ahead.z), n.head_m_per_mps2, dt);
        let scale = eo_data::groundscale::vehicles();
        let eye = eye_in_body(seat, &n, scale) + head;
        view.eye = player.drawn_vehicle_datum(i, cw) + rotation * eye;
        let cam = player.drawn_drive_cam();
        let turn = rotation * look(&n, cam.orbit_yaw, cam.pitch);
        view.forward = turn * DVec3::Z;
        view.fov_deg = n.fov_deg;
        view.roll = roll_of(view.forward, turn * DVec3::Y) * n.roll_with_car.clamp(0.0, 1.0);
        // the seated body is drawn: its arms on the wheel (the shader leaves out its head)
        view.body_visible = true;
        Some(n.near_m as f32)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_the_change_of_view_is_a_cut() {
        let mut eye = DriveEye::default();
        assert_eq!([false, true, true, false, false].map(|seated| eye.cut(seated)), [false, true, false, true, false]);
    }

    #[test]
    fn the_table_ships_the_numbers_the_code_falls_back_to() {
        assert_eq!(Numbers::read("sedan").unwrap(), Numbers::default());
    }

    #[test]
    fn the_eye_stands_over_the_seat_at_the_drivers_side() {
        // the box truck's own Eye_FL node: 0.65 m over and 0.02 m behind its Seat_FL
        let seat = DVec3::new(0.5, 1.44, 2.66);
        let eye = eye_in_body(seat, &for_seat(Numbers::default(), seat), 1.0);
        assert!((eye - DVec3::new(0.5, 2.09, 2.64)).length() < 0.02, "{eye}");
    }

    #[test]
    fn a_car_seat_leans_back_and_an_upright_cab_does_not() {
        let d = Numbers::default();
        assert_eq!(for_seat(d, DVec3::new(0.37, 0.49, -0.1)), d);
        assert_eq!(for_seat(d, DVec3::new(0.5, 1.44, 2.66)).eye_back_m, UPRIGHT_BACK_M);
    }

    #[test]
    fn braking_carries_the_head_forward_and_a_left_turn_to_the_right_and_no_further() {
        let gain = Numbers::default().head_m_per_mps2;
        let (mut head, mut speed, mut yaw) = (Head::default(), 30.0, 0.0);
        let mut at = DVec3::ZERO;
        for tick in 0..120 {
            speed -= 8.0 / 60.0;
            at = head.step(0, speed, tick, yaw, gain, 1.0 / 60.0);
            assert!(at.length() <= HEAD_MAX_M + 1e-9);
        }
        assert!(at.z > 0.025 && at.x.abs() < 1e-9, "{at}");
        let mut head = Head::default();
        for tick in 0..120 {
            yaw += 0.3 / 60.0;
            at = head.step(0, 15.0, tick, yaw, gain, 1.0 / 60.0);
        }
        assert!(at.x < -0.015, "{at}");
    }

    #[test]
    fn a_still_head_and_a_new_car_start_at_rest() {
        let mut head = Head::default();
        head.step(0, 30.0, 0, 0.0, 0.004, 0.016);
        assert_eq!(head.step(0, 0.0, 1, 0.0, 0.0, 0.016), DVec3::ZERO);
        assert_eq!(head.step(1, 30.0, 2, 1.0, 0.004, 0.016), DVec3::ZERO);
    }

    #[test]
    fn braking_reads_alike_at_120_frames_a_second() {
        let gain = Numbers::default().head_m_per_mps2;
        let (mut head, mut speed, mut last, mut worst) = (Head::default(), 30.0, 0.0_f64, 0.0_f64);
        for frame in 0..240u64 {
            // two frames to a step: the speed holds on the odd ones
            if frame % 2 == 0 {
                speed -= 8.0 / 60.0;
            }
            let at = head.step(0, speed, frame / 2, 0.0, gain, 1.0 / 120.0).z;
            if frame > 180 {
                worst = worst.max((at - last).abs());
            }
            last = at;
        }
        // held at the 3 cm stop, with no ripple between steps
        assert!(worst < 1e-5 && last > 0.028, "{worst} {last}");
    }

    #[test]
    fn the_picture_rolls_with_the_car_and_the_cabin_holds_still() {
        let n = Numbers::default();
        // a cross slope, a steep street, and past a roll onto the roof
        for body in [DQuat::from_rotation_z(0.2), DQuat::from_rotation_y(2.0) * DQuat::from_rotation_x(-0.3) * DQuat::from_rotation_z(-0.1), DQuat::from_rotation_z(3.0)] {
            let turn = body * look(&n, 0.9, DriveCamera::default().pitch);
            let (f, up) = (turn * DVec3::Z, turn * DVec3::Y);
            let camera = eo_render::camera::Camera {
                roll: roll_of(f, up) as f32,
                ..eo_render::camera::Camera::new(glam::Vec3::ZERO, f.x.atan2(-f.z) as f32, f.y.asin() as f32, 1.0)
            };
            assert!((camera.up().as_dvec3() - up).length() < 1e-5, "{} {up}", camera.up());
        }
    }
}
