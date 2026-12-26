//! The driver's view (F5 in a car): the lens at the driver's eye over the body's own seat, looking
//! down the road, with a little give of the head under braking and in turns. Its numbers are the
//! live settings `car/cockpit` (eo-assets data/settings.json), for every body or one.

use eo_agents::{library::Library, occupants::{self, Posture}};
use eo_assets::material_live::scoped_revision;
use eo_data::scoped::Here;
use eo_player::{CameraView, Mode, Player, camera::{DriveCamera, drive, head::{self, HeadPose}}, world::CollisionWorld};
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
    /// (`--car-head-motion`) the moving head's numbers.
    pub head: head::Tune,
}

/// As the table ships them.
impl Default for Numbers {
    fn default() -> Self {
        Self { fov_deg: 55.0, eye_up_m: 0.635, eye_back_m: 0.12, pitch_down_deg: 3.0, near_m: 0.035, head_m_per_mps2: 0.004, roll_with_car: 1.0, head: head::Tune::default() }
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
            head: head::Tune {
                strength: get("head_strength", d.head.strength)?,
                give_m_per_mps2: get("head_m_per_mps2", d.head.give_m_per_mps2)?,
                look_deg_per_radps: get("head_look_deg_per_radps", d.head.look_deg_per_radps)?,
                nod_deg_per_g: get("head_nod_deg_per_g", d.head.nod_deg_per_g)?,
                lean_deg_per_g: get("head_lean_deg_per_g", d.head.lean_deg_per_g)?,
            },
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

/// The standing eye over the feet (the on foot view's).
const STAND_EYE_M: f64 = crate::bench::EYE_HEIGHT_M as f64;
/// The most the shown eye moves and turns in a sixtieth of a second while it is handed over.
const STEP_MAX_M: f64 = 0.048;
const STEP_MAX_RAD: f64 = 2.8 * std::f64::consts::PI / 180.0;
/// The look down at the handle and the seat on the way in and out, radians.
const DOOR_PITCH_RAD: f64 = 0.24;

/// A lens: where it is, how it is turned (+z forward), its angle.
#[derive(Clone, Copy, Debug)]
struct Lens {
    eye: DVec3,
    turn: DQuat,
    fov: f64,
}

impl Lens {
    fn of(view: &CameraView) -> Self {
        let f = view.forward.normalize_or(DVec3::Z);
        Self { eye: view.eye, turn: facing(f.x.atan2(f.z), -f.y.clamp(-1.0, 1.0).asin()), fov: view.fov_deg }
    }

    fn show(self, view: &mut CameraView, roll_share: f64) {
        view.eye = self.eye;
        view.forward = self.turn * DVec3::Z;
        view.fov_deg = self.fov;
        view.roll = roll_of(view.forward, self.turn * DVec3::Y) * roll_share;
    }

    /// `self` moved toward `to`, no further than a head moves in `dt`.
    fn toward(self, to: Self, dt: f64) -> Self {
        let share = (dt * 60.0).clamp(0.0, 3.0);
        let step = to.eye - self.eye;
        let angle = self.turn.angle_between(to.turn);
        let turn = if angle > STEP_MAX_RAD * share { self.turn.slerp(to.turn, STEP_MAX_RAD * share / angle) } else { to.turn };
        Self { eye: self.eye + step.clamp_length_max(STEP_MAX_M * share), turn, fov: self.fov + (to.fov - self.fov).clamp(-share, share) }
    }

    fn near(self, to: Self) -> bool {
        self.eye.distance(to.eye) < 0.002 && self.turn.angle_between(to.turn) < 0.003
    }
}

fn facing(yaw: f64, pitch_down: f64) -> DQuat {
    DQuat::from_rotation_y(yaw) * DQuat::from_rotation_x(pitch_down)
}

/// The walking body between the street and the seat (boarding.rs `Frame`).
#[derive(Clone, Copy, Debug)]
struct Body {
    feet: DVec3,
    turn: DQuat,
    /// The entry's phase, 0 outside to 1 seated; None while it walks to the door.
    phase: Option<f32>,
    entering: bool,
}

/// The lens of a transfer: the head on the walking body, down and in under the roof as it
/// sits, its look going from the player's to the body's and on to the road (and back out).
fn through(body: Body, seat_from_feet: DVec3, seated: Lens, street: Lens, age_s: f64) -> Lens {
    let p = body.phase.unwrap_or(0.0);
    let ease = |a: f32, b: f32| f64::from(occupants::smooth(a, b, p));
    // the head goes down ahead of the hips, so it passes under the roof's edge
    let down = ease(0.15, 0.70);
    let along = f64::from(occupants::settling(p));
    let stand = DVec3::Y * STAND_EYE_M;
    let offset = DVec3::new(stand.x + (seat_from_feet.x - stand.x) * along, stand.y + (seat_from_feet.y - stand.y) * down, stand.z + (seat_from_feet.z - stand.z) * along);
    let door = body.turn * DQuat::from_rotation_x(DOOR_PITCH_RAD * (1.0 - ease(0.45, 0.85)));
    let sat = ease(0.30, 0.97);
    let turn = if body.entering {
        street.turn.slerp(door, f64::from(occupants::smooth(0.0, 0.7, age_s as f32))).slerp(seated.turn, sat)
    } else {
        let out = f64::from(occupants::smooth(0.0, 0.30, 0.30 - p));
        door.slerp(seated.turn, sat).slerp(street.turn, out)
    };
    Lens { eye: body.feet + offset, turn, fov: street.fov + (seated.fov - street.fov) * sat }
}

#[derive(Default)]
pub(super) struct DriveEye {
    head: Head,
    made: Option<(u64, String)>,
    numbers: Numbers,
    /// The profile's own eye point for this body, over what the seat would give.
    own_eye: Option<DVec3>,
    seated: bool,
    /// The lens last shown, and whether it is still on its way to the seat or the street.
    shown: Option<Lens>,
    handing: bool,
    /// Seconds into the transfer under way, and whether it goes in.
    transfer: Option<(f64, bool)>,
}

impl DriveEye {
    /// Whether this frame's picture cuts between the chase view and the driver's.
    pub(super) fn cut(&mut self, seated: bool) -> bool {
        // (`--car-cabin-shadows`) from the seat the first shadow cascade is the cabin's
        eo_look::shadow::set_seat_view(seated);
        std::mem::replace(&mut self.seated, seated) != seated && !(head::flow() && (self.handing || self.transfer.is_some()))
    }

    fn read(&mut self, lib: Option<&Library>, body: &str) {
        let made = (scoped_revision() ^ eo_data::vehicle_profile::revision().rotate_left(32), body.to_owned());
        if self.made.as_ref() == Some(&made) {
            return;
        }
        self.numbers = Numbers::read(body).inspect_err(|e| eprintln!("driver's view: {e:#}")).unwrap_or_default();
        self.own_eye = lib.and_then(|lib| eo_agents::vehicle_rig::of(lib, body))
            .filter(|rig| rig.profile.points.eye.is_some())
            .and_then(|rig| rig.points.eye)
            .map(|eye| eye.as_dvec3());
        head::set_tune(self.numbers.head);
        self.made = Some(made);
        if let Ok(mut s) = crate::scoped_settings::store() {
            s.set_drawn(RECORD);
        }
    }

    /// The seat, the numbers for it, and the eye in the body's frame (metres, before give).
    fn seat_eye(&self, lib: Option<&Library>, v: &eo_player::vehicle::Vehicle, body: &str) -> (DVec3, Numbers, DVec3) {
        let seat = seat(lib, body, v.spec.width, v.spec.height);
        let n = for_seat(self.numbers, seat);
        let scale = eo_data::groundscale::vehicles();
        // the settings' up and back still tune a profile's own point
        let d = Numbers::default();
        let eye = self.own_eye.map_or_else(
            || eye_in_body(seat, &n, scale),
            |own| (own + DVec3::new(0.0, self.numbers.eye_up_m - d.eye_up_m, d.eye_back_m - self.numbers.eye_back_m)) * scale,
        );
        (seat * scale, n, eye)
    }

    /// Put `view` at the player's eye in or at a car. The near plane's distance, or None where
    /// the view is the on foot one.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn view(&mut self, view: &mut CameraView, player: &Player, cw: &CollisionWorld, lib: Option<&Library>, body: Option<&str>, boarding: Option<&crate::boarding::Frame>, dt: f64) -> Option<f32> {
        let car = match player.mode {
            Mode::Driving(i) => Some(i),
            _ => boarding.and_then(|_| player.nearby_vehicle(cw)),
        };
        let transfer = boarding.filter(|f| head::flow() && matches!(f.posture, None | Some(Posture::Entry(_) | Posture::HighEntry(_))));
        let Some(i) = car.filter(|_| boarding.is_none() || transfer.is_some()) else {
            self.head = Head::default();
            self.transfer = None;
            // on foot: the player's own view, reached without a jump after getting out
            let street = Lens::of(view);
            let lens = match self.shown.filter(|_| self.handing && head::flow() && player.mode == Mode::OnFoot) {
                Some(shown) => shown.toward(street, dt),
                None => street,
            };
            self.handing = !lens.near(street);
            self.shown = Some(lens);
            if !self.handing {
                return None;
            }
            lens.show(view, 1.0);
            view.body_visible = true;
            return Some(self.numbers.near_m as f32);
        };
        let v = &player.vehicles[i];
        let body = body.unwrap_or(v.spec.config.model.body());
        self.read(lib, body);
        let (seat, n, mut eye) = self.seat_eye(lib, v, body);
        let (_, rotation) = player.drawn_vehicle_pose(i, cw);
        let datum = player.drawn_vehicle_datum(i, cw);
        let cam = player.drawn_drive_cam();
        let moving = head::motion();
        let give = if moving {
            player.drawn_driver_head()
        } else {
            let ahead = rotation * DVec3::Z;
            let offset = if matches!(player.mode, Mode::Driving(_)) {
                self.head.step(i, v.forward_speed(cw), player.ticks, ahead.x.atan2(ahead.z), n.head_m_per_mps2, dt)
            } else {
                DVec3::ZERO
            };
            HeadPose { offset, ..Default::default() }
        };
        let yaw = if matches!(player.mode, Mode::Driving(_)) { cam.orbit_yaw } else { 0.0 };
        if moving {
            eye += look_back_lean(yaw);
        }
        let turn = rotation * DQuat::from_rotation_y(give.yaw) * look(&n, yaw, cam.pitch) * DQuat::from_rotation_x(give.pitch) * DQuat::from_rotation_z(give.roll);
        let mut lens = Lens { eye: datum + rotation * (eye + give.offset), turn, fov: n.fov_deg };
        if let Some(frame) = transfer {
            let entering = matches!(player.mode, Mode::OnFoot);
            let age = self.transfer.map_or(0.0, |(age, _)| age + dt);
            self.transfer = Some((age, entering));
            let phase = frame.posture.map(|p| match p {
                Posture::Entry(t) | Posture::HighEntry(t) => t,
                _ => 0.0,
            });
            let body = Body { feet: frame.position, turn: frame.orientation, phase, entering };
            let street = facing(player.yaw, player.pitch);
            let street = Lens { eye: lens.eye, turn: street, fov: self.shown.filter(|_| age == 0.0).map_or(view.fov_deg, |s| s.fov) };
            // the seat's eye from the feet of the seated body
            let from_feet = lens.eye - (datum + rotation * seat);
            let to = through(body, from_feet, lens, street, age);
            lens = self.shown.map_or(to, |shown| shown.toward(to, dt));
            self.handing = true;
        } else {
            self.transfer = None;
            if self.handing {
                match self.shown.filter(|_| head::flow()) {
                    Some(shown) => {
                        let step = shown.toward(lens, dt);
                        self.handing = !step.near(lens);
                        lens = step;
                    }
                    None => self.handing = false,
                }
            }
        }
        self.shown = Some(lens);
        lens.show(view, n.roll_with_car.clamp(0.0, 1.0));
        // the seated body is drawn: its arms on the wheel (the shader leaves out its head)
        view.body_visible = true;
        Some(n.near_m as f32)
    }
}

/// Where the head goes to look back: over the cabin side shoulder it comes away from the
/// headrest toward the middle, over the window's it leans forward past the pillar.
fn look_back_lean(yaw: f64) -> DVec3 {
    let share = f64::from(occupants::smooth(1.2, 2.5, yaw.abs() as f32));
    if yaw < 0.0 { DVec3::new(-0.13, 0.02, 0.03) * share } else { DVec3::new(0.04, 0.0, 0.11) * share }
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

    /// The sedan's entry and exit as boarding.rs times them, a sixtieth at a time: from the
    /// on foot eye at the door's station into the seat and out, nothing jumps.
    #[test]
    fn the_eye_goes_through_the_door_without_a_cut() {
        let (walk, sit_s) = (1.2 / 1.65, 1.57);
        let (station, at) = (DVec3::new(1.45, 0.0, -0.45), DVec3::new(0.37, 0.49, -0.1));
        let seated = Lens { eye: DVec3::new(0.37, 1.125, -0.22), turn: facing(0.0, 3.0_f64.to_radians()), fov: 55.0 };
        let street = Lens { eye: DVec3::new(2.4, STAND_EYE_M, -0.9), turn: facing(-0.6, 0.1), fov: 50.0 };
        for entering in [true, false] {
            let mut shown = if entering { street } else { seated };
            let total = if entering { walk + sit_s } else { 2.0 };
            let mut lowest: f64 = 9.0;
            for k in 0..((total * 60.0) as usize + 60) {
                let time = k as f64 / 60.0;
                let body = if entering && time < walk {
                    Body { feet: street.eye.with_y(0.0).lerp(station, time / walk), turn: DQuat::from_rotation_y(-1.9), phase: None, entering }
                } else {
                    let t = ((time - if entering { walk } else { 0.0 }) / if entering { sit_s } else { 2.0 }).clamp(0.0, 1.0) as f32;
                    let phase = if entering { t } else { 1.0 - t };
                    let sit = f64::from(occupants::settling(phase));
                    let feet = station.lerp(at, sit) + occupants::sill_offset(sit as f32).as_dvec3();
                    Body { feet, turn: DQuat::from_rotation_y(-std::f64::consts::FRAC_PI_2 * (1.0 - sit)), phase: Some(phase), entering }
                };
                let to = if time <= total { through(body, seated.eye - at, seated, Lens { eye: seated.eye, ..street }, time) } else if entering { seated } else { Lens { eye: station + DVec3::Y * STAND_EYE_M, ..street } };
                let next = shown.toward(to, 1.0 / 60.0);
                assert!(next.eye.distance(shown.eye) <= 0.05, "{entering} {k}");
                assert!(next.turn.angle_between(shown.turn).to_degrees() <= 3.0, "{entering} {k}");
                if body.phase.is_some_and(|p| (0.45..0.7).contains(&p)) {
                    lowest = lowest.min(next.eye.y);
                }
                shown = next;
            }
            // under the sedan's roof edge (about 1.38 m) while it passes it
            assert!(lowest < 1.3, "{lowest}");
            let end = if entering { seated.eye } else { station + DVec3::Y * STAND_EYE_M };
            assert!(shown.eye.distance(end) < 0.01, "{entering} {}", shown.eye);
        }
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
