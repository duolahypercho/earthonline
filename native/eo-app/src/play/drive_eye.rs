//! The driver's view (F5 in a car): the lens at the driver's eye over the body's own seat, looking
//! down the road, with a little give of the head under braking and in turns. Its numbers are the
//! live settings `car/cockpit` (eo-assets data/settings.json), for every body or one.

use eo_agents::{library::Library, npc_live_motion::pull_out, occupants::{self, Posture}};
use eo_assets::material_live::scoped_revision;
use eo_data::{scoped::Here, vehicle_profile::OpeningKind};
use eo_player::{CameraView, Mode, Player, camera::{DriveCamera, drive, head::{self, HeadPose}}, world::{CollisionWorld, layer}};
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

/// (`--car-eye-flow`) The view's angle from the seat where the player has not moved the seat view
/// slider off the table's 55: 46 degrees up and down, 74 across at 16:9, so the wheel is as large
/// in the picture as a driver sees it (38 % of the width against 31) and both mirrors stay in.
const SEAT_FOV_DEG: f64 = 46.0;

fn seat_fov(set: f64, flow: bool) -> f64 {
    if flow && set == Numbers::default().fov_deg { SEAT_FOV_DEG } else { set }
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

/// The eye on the drawn head: this far over and ahead of the head joint, in front of the face (the
/// renderer leaves out a head within 0.3 m of the lens, agents_draw.wgsl; mirrors and shadows keep
/// it).
const FACE_UP_M: f32 = 0.08;
const FACE_AHEAD_M: f32 = 0.13;
/// The eye follows that point in the body's own frame through this time constant: the walk and the
/// turn carry it, so nothing trails behind the head.
const FACE_TAU_S: f64 = 0.045;
/// The last of the transfer, when the eye eases into the seat's own point; the transfer's length
/// (boarding.rs `CAR_ENTRY_SECONDS`).
const SEAT_EASE_S: f64 = 0.34;
const ENTRY_S: f64 = crate::boarding::CAR_ENTRY_SECONDS;
/// The eye stays this near the head's point until the last of the way into the seat (m): farther
/// off, one saw one's own head beside the lens.
const HEAD_REACH_M: f64 = 0.12;
/// The look turns no faster than this while the body moves (rad/s): 200 degrees a second.
const TURN_MAX_RAD_S: f64 = 200.0 * std::f64::consts::PI / 180.0;
/// How far a look at what the hands do turns from the body's own way, and how fast it settles.
const GLANCE_SIDE_RAD: f64 = 1.2;
const GLANCE_DOWN_RAD: f64 = 0.85;
const GLANCE_UP_RAD: f64 = 0.3;
const WATCH_TAU_S: f64 = 0.12;

/// Where the eye is on the body as it is drawn, posed as `posture` with `live`'s changes (the lean
/// out for the door's pull among them) and turned `turn`: from its feet, in its frame (+z ahead).
/// Standing, and where there is no baked pose, at standing height in front of the face.
fn face_of(lib: Option<&Library>, posture: Option<Posture>, live: &occupants::transfer_pose::Live, turn: DQuat) -> DVec3 {
    let standing = DVec3::new(0.0, STAND_EYE_M, f64::from(FACE_AHEAD_M));
    lib.zip(posture).and_then(|(lib, posture)| occupants::transfer_pose::sample(lib, posture)).map_or(standing, |mut pose| {
        occupants::transfer_pose::change(&mut pose, turn.as_quat(), eo_data::groundscale::people() as f32, live);
        let head = eo_agents::pose_pool::J_HEAD;
        (pose.pos[head] + pose.dq[head] * glam::Vec3::new(0.0, FACE_UP_M, FACE_AHEAD_M)).as_dvec3()
    })
}

/// The share of the seat's own eye at the transfer's phase `p` (0 outside, 1 seated): none until
/// the last `SEAT_EASE_S`.
fn seat_share(p: f32) -> f64 {
    f64::from(occupants::smooth((1.0 - SEAT_EASE_S / ENTRY_S) as f32, 1.0, p))
}

/// The eye of a transfer: `last` (body frame) moved toward the head's point `face`, carried by the
/// body at `feet`, and eased into `seat_eye`. Returns the followed point and the eye.
fn head_eye(last: DVec3, face: DVec3, body: Body, seat_eye: DVec3, dt: f64) -> (DVec3, DVec3) {
    let local = last.lerp(face, 1.0 - (-dt / FACE_TAU_S).exp());
    let head = body.feet + body.turn * local;
    let p = body.phase.unwrap_or(0.0);
    let reach = HEAD_REACH_M + f64::from(occupants::smooth(0.88, 1.0, p));
    (local, head + ((seat_eye - head) * seat_share(p)).clamp_length_max(reach))
}

/// The look (in the body's frame) at a point `to` from the eye, as far as a neck goes.
fn glance(to: DVec3) -> DQuat {
    let down = (-to.y).atan2(to.x.hypot(to.z));
    facing(to.x.atan2(to.z).clamp(-GLANCE_SIDE_RAD, GLANCE_SIDE_RAD), down.clamp(-GLANCE_UP_RAD, GLANCE_DOWN_RAD))
}

/// The point looked at and its share of the look, one frame on toward what the hands reach for;
/// the look comes back as they let go.
fn watching((at, share): (DVec3, f64), reach: Option<pull_out::Reached>, dt: f64) -> (DVec3, f64) {
    let step = 1.0 - (-dt / WATCH_TAU_S).exp();
    let Some(reach) = reach.filter(|r| r.share > 0.0) else { return (at, share * (1.0 - step)) };
    let to = reach.at.as_dvec3();
    (if share < 0.01 { to } else { at.lerp(to, step) }, share + (f64::from(reach.share) - share) * step)
}

/// `from` turned toward `to`, no faster than `TURN_MAX_RAD_S`.
fn turned(from: DQuat, to: DQuat, dt: f64) -> DQuat {
    let angle = from.angle_between(to);
    let most = TURN_MAX_RAD_S * dt;
    if angle > most { from.slerp(to, most / angle) } else { to }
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
    /// The eye's followed point on the body during a transfer, in the body's frame.
    face: Option<DVec3>,
    /// (`--car-pull-out`) What the drawn hands go for, as last drawn, and what the eye makes of it:
    /// the point looked at (the body's frame) and how much of the look it has, 0 to 1.
    reach: Option<pull_out::Reached>,
    watch: (DVec3, f64),
    /// Seconds into the transfer under way, and whether it goes in.
    transfer: Option<(f64, bool)>,
    /// (the chase and walk views) how far the lens is lifted over a car, and the door's side
    /// view: its share of the picture and its last lens.
    lift: f64,
    /// (the same views) how much of the boom a van or a truck behind the car takes: 0 none.
    taken: f64,
    door: (f64, Option<(DVec3, DVec3)>),
    /// The car whose door the side view holds on, and the seconds since the transfer ended.
    held: Option<(usize, f64)>,
    /// How much of the player's own body is drawn: 1 whole, 0 none (the lens at it).
    body_share: Option<f64>,
}

impl DriveEye {
    /// Whether this frame's picture cuts between the chase view and the driver's.
    pub(super) fn cut(&mut self, seated: bool) -> bool {
        // (`--car-cabin-shadows`) from the seat the first shadow cascade is the cabin's
        eo_look::shadow::set_seat_view(seated);
        // (`--car-eye-flow`) and the eye exposes for the road, not the dark cabin
        eo_look::shadow::set_seat_meter(seated && head::flow());
        std::mem::replace(&mut self.seated, seated) != seated && !(head::flow() && (self.handing || self.transfer.is_some()))
    }

    fn read(&mut self, lib: Option<&Library>, body: &str) {
        let made = (scoped_revision() ^ eo_data::vehicle_profile::revision().rotate_left(32), body.to_owned());
        if self.made.as_ref() == Some(&made) {
            return;
        }
        self.numbers = Numbers::read(body).inspect_err(|e| eprintln!("driver's view: {e:#}")).unwrap_or_default();
        self.own_eye = lib.filter(|_| head::flow()).and_then(|lib| eo_agents::vehicle_rig::of(lib, body))
            .filter(|rig| rig.profile.points.eye.is_some())
            .and_then(|rig| rig.points.eye)
            .map(|eye| eye.as_dvec3());
        head::set_tune(self.numbers.head);
        self.made = Some(made);
        self.numbers.fov_deg = seat_fov(self.numbers.fov_deg, head::flow());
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

    /// (`--car-eye-flow`) The chase and walk views: a side view of the door while the player
    /// gets in or out, never inside a car or through an open leaf, and the player's own body
    /// left out when the lens is at it. Whether `view` changed.
    pub(super) fn chase(&mut self, view: &mut CameraView, player: &Player, cw: &CollisionWorld, boarding: Option<&crate::boarding::Frame>, dt: f64) -> bool {
        head::flow() && self.street(view, player, cw, boarding, dt)
    }

    fn street(&mut self, view: &mut CameraView, player: &Player, cw: &CollisionWorld, boarding: Option<&crate::boarding::Frame>, dt: f64) -> bool {
        let dt = dt.clamp(0.0, 0.1);
        let ease = |rate: f64| 1.0 - (-rate * dt).exp();
        // (a lid or a rear door is opened in the walk's own view: nobody gets in)
        let car = boarding.filter(|f| !f.part && matches!(f.posture, None | Some(Posture::Entry(_) | Posture::HighEntry(_))))
            .and_then(|f| match player.mode {
                Mode::Driving(i) => Some((f, i)),
                _ => player.nearby_vehicle(cw).map(|i| (f, i)),
            });
        if let Some((frame, i)) = car {
            let (_, turn) = player.drawn_vehicle_pose(i, cw);
            let datum = player.drawn_vehicle_datum(i, cw);
            // (the door's own side: the body slides across the seats to the far one)
            let at = if frame.side != 0.0 { frame.side } else { (turn.inverse() * (frame.position - datum)).x };
            let side = if at < 0.0 { -1.0 } else { 1.0 };
            let (eye, aim) = door_view(side);
            // the walking body whole, the door's handle and the seat
            let points = [frame.position, frame.position + DVec3::Y * 1.85, datum + turn * DVec3::new(0.9 * side, 0.9, 0.1), datum + turn * DVec3::new(0.37 * side, 1.1, -0.15)];
            let points = if frame.posture.is_none() { &points[..] } else { &points[2..] };
            self.door.1 = Some(fit(points, datum + turn * eye, datum + turn * aim, view.fov_deg, 16.0 / 9.0));
            self.held = Some((i, 0.0));
        }
        // the transfer over, the view waits for the hand to shut the door
        let holding = car.is_some() || self.held.is_some_and(|(i, held)| {
            player.vehicles.get(i).is_some_and(|v| holds(door_open(i), v.forward_speed(cw), held))
        });
        match (&mut self.held, car.is_some(), holding) {
            (Some((_, held)), false, true) => *held += dt,
            (_, false, false) => self.held = None,
            _ => {}
        }
        // a steady half second there and back, eased at both ends
        let step = dt / DOOR_BLEND_S;
        self.door.0 = (self.door.0 + if holding { step } else { -step }).clamp(0.0, 1.0);
        let weight = self.door.0 * self.door.0 * (3.0 - 2.0 * self.door.0);
        let mut aim = view.eye + view.forward.normalize_or(DVec3::Z) * 5.0;
        let mut eye = view.eye;
        let mut changed = false;
        match self.door.1 {
            Some((from, to)) if weight > 0.001 => {
                eye = eye.lerp(from, weight);
                aim = aim.lerp(to, weight);
                changed = true;
            }
            _ => self.door.1 = None,
        }
        let (bodies, leaves) = solids(player, cw, eye);
        let from = held_to(player, boarding, aim, weight);
        // (driving, a leaf only keeps the lens out of itself: a bonnet a crash threw up pulled the
        // view onto the windscreen as the player looked round the car)
        let hides: &[Solid] = if leaves_hide(player, weight) { &leaves } else { &[] };
        let share = hides.iter().chain(&people(cw, eye)).map(|s| s.clear(from, eye)).fold(1.0, f64::min);
        if share < 1.0 {
            eye = from.lerp(eye, (share - 0.05).max(0.3));
            changed = true;
        }
        // the traffic round a driven car or an open door; on foot the walk's own boom sees to it
        let traffic = if matches!(player.mode, Mode::Driving(_)) || changed { traffic(player, cw, eye) } else { vec![] };
        let (tall, low): (Vec<Solid>, Vec<Solid>) = traffic.into_iter().partition(|s| s.half.y * 2.0 > OVER_M);
        // before what is too tall to go over: in at once, out again slowly
        let pivot = match player.mode {
            Mode::Driving(i) if i < player.vehicles.len() => player.drawn_vehicle_datum(i, cw),
            _ => player.drawn_feet(),
        } + DVec3::Y * 1.4;
        let taken = 1.0 - tall.iter().map(|s| s.clear(pivot, eye)).fold(1.0, f64::min);
        self.taken = taken.max(self.taken + (taken - self.taken) * ease(3.0));
        if self.taken > 0.002 {
            eye = eye.lerp(pivot, self.taken.min(0.85));
            changed = true;
        }
        let bodies = [bodies, low].concat();
        // up and over at once, down again slowly; from a driven car well over, so that a parked
        // car's roof never fills the picture
        let over = if matches!(player.mode, Mode::Driving(_)) { ROOF_M } else { SKIN_M };
        let need = bodies.iter().chain(&leaves).map(|s| s.lift(eye, over)).fold(0.0, f64::max);
        self.lift += (need - self.lift) * ease(if need > self.lift { 14.0 } else { 3.0 });
        // never a frame inside bodywork, however fast the view came there (a turned look, a take)
        self.lift = self.lift.max(bodies.iter().chain(&leaves).map(|s| s.must_lift(eye)).fold(0.0, f64::max));
        if self.lift > 0.005 {
            eye.y += self.lift;
            changed = true;
        }
        if changed {
            view.eye = eye;
            view.forward = (aim - eye).normalize_or(view.forward);
        }
        let share = if player.mode == Mode::OnFoot { body_share(eye.distance(player.drawn_feet() + DVec3::Y * 1.2)) } else { 1.0 };
        self.body_share = Some(share);
        if share < 0.02 {
            view.body_visible = false;
            changed = true;
        }
        changed
    }

    /// How much of the player's own body the last `chase` view draws (the renderer's fade).
    #[allow(dead_code)] // (read by play.rs once it fades the body)
    pub(super) fn player_share(&self) -> f32 {
        self.body_share.unwrap_or(1.0) as f32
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
        self.reach = transfer.and_then(|_| pull_out::reached());
        if let Some(frame) = transfer.filter(|f| f.trying && player.mode == Mode::OnFoot) {
            self.at_a_door(view, player, lib, frame, dt).show(view, 1.0);
            view.body_visible = true;
            return Some(self.numbers.near_m as f32);
        }
        let Some(i) = car.filter(|_| boarding.is_none() || transfer.is_some()) else {
            self.head = Head::default();
            self.transfer = None;
            self.face = None;
            self.watch.1 = 0.0;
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
            let (body, street, age) = self.on_the_way(view, player, frame, lens.eye, dt);
            // the seat's eye from the feet of the seated body
            let from_feet = lens.eye - (datum + rotation * seat);
            let to = through(body, from_feet, lens, street, age);
            // the eye goes with the drawn head (through the door, down, into the seat)
            lens = self.on_the_head(lib, frame, body, to, lens.eye, dt);
        } else {
            self.transfer = None;
            self.face = None;
            self.watch.1 = 0.0;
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

    /// One frame on of the transfer under way: the body of `frame`, the player's own look with the
    /// eye at `eye`, and the seconds since it began.
    fn on_the_way(&mut self, view: &CameraView, player: &Player, frame: &crate::boarding::Frame, eye: DVec3, dt: f64) -> (Body, Lens, f64) {
        let entering = matches!(player.mode, Mode::OnFoot);
        let age = self.transfer.map_or(0.0, |(age, _)| age + dt);
        self.transfer = Some((age, entering));
        let phase = frame.posture.map(|p| match p {
            Posture::Entry(t) | Posture::HighEntry(t) => t,
            _ => 0.0,
        });
        let fov = self.shown.filter(|_| age == 0.0).map_or(view.fov_deg, |s| s.fov);
        (Body { feet: frame.position, turn: frame.orientation, phase, entering }, Lens { eye, turn: facing(player.yaw, player.pitch), fov }, age)
    }

    /// `to` with its eye on the head of `frame`'s drawn body, bent as it reaches in for a driver,
    /// and its look no faster than a neck.
    fn on_the_head(&mut self, lib: Option<&Library>, frame: &crate::boarding::Frame, body: Body, to: Lens, seat_eye: DVec3, dt: f64) -> Lens {
        let lean = self.reach.map_or(glam::Vec3::ZERO, |r| r.lean(glam::Vec3::new(0.0, FACE_UP_M, FACE_AHEAD_M)));
        let face = face_of(lib, frame.posture, &frame.live, frame.orientation) + lean.as_dvec3();
        let last = self.face.unwrap_or_else(|| {
            self.shown.map(|s| body.turn.inverse() * (s.eye - body.feet)).filter(|l| l.distance(face) < 0.6).unwrap_or(face)
        });
        let (local, eye) = head_eye(last, face, body, seat_eye, dt);
        self.face = Some(local);
        self.handing = true;
        self.watch = watching(self.watch, self.reach, dt);
        let (at, share) = self.watch;
        let turn = to.turn.slerp(body.turn * glance(at - local), share);
        Lens { eye, turn: self.shown.map_or(turn, |s| turned(s.turn, turn, dt)), ..to }
    }

    /// The eye at a door that is only tried (locked): on the player's own feet all the time.
    fn at_a_door(&mut self, view: &CameraView, player: &Player, lib: Option<&Library>, frame: &crate::boarding::Frame, dt: f64) -> Lens {
        let (body, street, age) = self.on_the_way(view, player, frame, frame.position + DVec3::Y * STAND_EYE_M, dt);
        let to = through(body, DVec3::Y * STAND_EYE_M, street, street, age);
        let lens = self.on_the_head(lib, frame, body, to, street.eye, dt);
        self.shown = Some(lens);
        lens
    }
}

/// A car's body or an open leaf, as the lens may not enter it: its middle, turn and half sizes.
#[derive(Clone, Copy, Debug)]
struct Solid {
    at: DVec3,
    turn: DQuat,
    half: DVec3,
}

/// The room kept round a solid: more than the near plane and the lens' own width.
const SKIN_M: f64 = 0.2;
/// How far out from a car's side the lens starts to rise over it.
const RISE_M: f64 = 0.7;
/// How far over a car's roof the view of a driven car passes.
const ROOF_M: f64 = 0.7;
/// Taller than this (a van, a truck, a bus) the lens stays before a body, as before a wall: the
/// boom passes over a car, and over a van it would look down on the roofs.
const OVER_M: f64 = 1.75;

impl Solid {
    /// A standing person about the middle `at`.
    fn person(at: DVec3) -> Self {
        Self { at, turn: DQuat::IDENTITY, half: DVec3::new(0.24, 0.9, 0.24) }
    }

    fn local(&self, p: DVec3) -> DVec3 {
        self.turn.inverse() * (p - self.at)
    }

    /// How far the lens at `eye` should rise for the top: all the way where it is inside, less
    /// the farther out from the sides (from `RISE_M`), so the lens is up before it arrives. `over`:
    /// how far above the top it goes, m.
    fn lift(&self, eye: DVec3, over: f64) -> f64 {
        let q = self.local(eye);
        let half = self.half + DVec3::new(SKIN_M, over, SKIN_M);
        if q.y.abs() >= half.y {
            return 0.0;
        }
        let out = (q.x.abs() - half.x).max(0.0).hypot((q.z.abs() - half.z).max(0.0));
        let near = (1.0 - out / RISE_M).max(0.0);
        (half.y - q.y) * near * near * (3.0 - 2.0 * near)
    }

    /// The rise the lens may not do without: it is inside now.
    fn must_lift(&self, eye: DVec3) -> f64 {
        let q = self.local(eye).abs();
        let half = self.half + DVec3::splat(SKIN_M);
        if q.x < half.x && q.y < half.y && q.z < half.z { half.y - self.local(eye).y } else { 0.0 }
    }

    /// The share of the way from `aim` to `eye` that is clear of it (1: all of it, and where
    /// `aim` itself is inside).
    fn clear(&self, aim: DVec3, eye: DVec3) -> f64 {
        let (from, to) = (self.local(aim), self.local(eye));
        let half = self.half + DVec3::splat(SKIN_M);
        let (mut near, mut far) = (0.0_f64, 1.0_f64);
        for k in 0..3 {
            let d = to[k] - from[k];
            if d.abs() < 1e-9 {
                if from[k].abs() >= half[k] {
                    return 1.0;
                }
                continue;
            }
            let (a, b) = ((-half[k] - from[k]) / d, (half[k] - from[k]) / d);
            near = near.max(a.min(b));
            far = far.min(a.max(b));
        }
        if near < far && near > 1e-3 { near } else { 1.0 }
    }
}

/// What the lens keeps in sight past open leaves and people: on foot the walker, whatever stands
/// open ahead of them (an open trunk pulled the lens over the car's roof), the door as the view
/// goes there, and in a car what lies ahead.
fn held_to(player: &Player, boarding: Option<&crate::boarding::Frame>, aim: DVec3, weight: f64) -> DVec3 {
    if player.mode != Mode::OnFoot {
        return aim;
    }
    (boarding.map_or(player.drawn_feet(), |f| f.position) + DVec3::Y * 1.4).lerp(aim, weight)
}

/// Whether an open leaf between the lens and what it looks at brings the lens before it: on foot,
/// and while somebody gets in or out.
fn leaves_hide(player: &Player, weight: f64) -> bool {
    player.mode == Mode::OnFoot || weight > 0.001
}

/// The cars near `eye` and their open leaves.
fn solids(player: &Player, cw: &CollisionWorld, eye: DVec3) -> (Vec<Solid>, Vec<Solid>) {
    let (mut bodies, mut leaves) = (vec![], vec![]);
    let open = occupants::openings::live();
    for (i, v) in player.vehicles.iter().enumerate() {
        let datum = player.drawn_vehicle_datum(i, cw);
        if datum.distance(eye) > 9.0 {
            continue;
        }
        let (_, turn) = player.drawn_vehicle_pose(i, cw);
        let half = DVec3::new(v.spec.width, v.spec.height, v.spec.length) * 0.5;
        bodies.push(Solid { at: datum + turn * DVec3::new(0.0, half.y, 0.0), turn, half });
        let scale = eo_data::groundscale::vehicles();
        for (part, state) in open.cars.get(&i).map_or(&[][..], |c| &c.parts) {
            if state.t < 0.05 || state.lying.is_some() {
                continue;
            }
            let moved = part.opening.transform(state.t);
            let (a, b) = part.shut;
            let (mut lo, mut hi) = (DVec3::MAX, DVec3::MIN);
            for k in 0..8 {
                let corner = glam::Vec3::new(if k & 1 == 0 { a.x } else { b.x }, if k & 2 == 0 { a.y } else { b.y }, if k & 4 == 0 { a.z } else { b.z });
                let q = moved.transform_point3(corner).as_dvec3() * scale;
                (lo, hi) = (lo.min(q), hi.max(q));
            }
            leaves.push(Solid { at: datum + turn * ((lo + hi) * 0.5), turn, half: (hi - lo) * 0.5 });
        }
    }
    (bodies, leaves)
}

/// The traffic near `eye`, by its colliders (a car close by has a body, one farther a box on its
/// route): the boom's one ray may pass over a bonnet or beside a corner that the lens is in.
fn traffic(player: &Player, cw: &CollisionWorld, eye: DVec3) -> Vec<Solid> {
    cw.physics.colliders.iter()
        .filter(|(_, c)| c.collision_groups().memberships.intersects(layer::VEHICLE))
        .filter(|(handle, _)| player.vehicles.iter().all(|v| v.collider != *handle))
        .filter_map(|(_, c)| {
            let (pose, bounds) = (c.position(), c.shape().compute_local_aabb());
            let turn = DQuat::from_array(pose.rotation.to_array().map(f64::from));
            let [middle, half] = [bounds.center(), bounds.half_extents()].map(|v| DVec3::new(f64::from(v.x), f64::from(v.y), f64::from(v.z)));
            let at = DVec3::new(f64::from(pose.translation.x), f64::from(pose.translation.y), f64::from(pose.translation.z)) + turn * middle;
            (at.distance(eye) < half.z + 5.0).then_some(Solid { at, turn, half })
        })
        .collect()
}

/// The people near `eye`, as the lens may not look through them (their colliders: walkers and
/// the bodies knocked down).
fn people(cw: &CollisionWorld, eye: DVec3) -> Vec<Solid> {
    let mask = layer::PEDESTRIAN | layer::WALKER;
    cw.physics.colliders.iter()
        .filter(|(_, c)| c.collision_groups().memberships.intersects(mask))
        .filter_map(|(_, c)| {
            let p = c.translation();
            let at = DVec3::new(f64::from(p.x), f64::from(p.y), f64::from(p.z));
            (at.distance(eye) < 7.0).then_some(Solid::person(at))
        })
        .collect()
}

/// How much of the player's body is drawn with the lens `distance` from its chest: all of it
/// from 0.9 m, none within 0.45 m, fading between.
fn body_share(distance: f64) -> f64 {
    let x = ((distance - 0.45) / 0.45).clamp(0.0, 1.0);
    x * x * (3.0 - 2.0 * x)
}

/// The seconds the outside view takes to the door's side and back again.
const DOOR_BLEND_S: f64 = 0.5;
/// The longest the view waits, after the transfer, for a door left open.
const DOOR_HOLD_S: f64 = 4.0;

/// Whether the view stays on the door after the transfer: it is still open (`open`, 0 shut),
/// the car stands (`speed` m/s), and it has not waited too long.
fn holds(open: f32, speed: f64, held_s: f64) -> bool {
    open > 0.02 && speed.abs() < 1.0 && held_s < DOOR_HOLD_S
}

/// The lens that has all of `points` in its frame, looking the way `eye` looked at `aim`: at
/// their middle, from no nearer than that, and as far back as the widest of them asks with a
/// margin. `fov` is up and down, degrees.
fn fit(points: &[DVec3], eye: DVec3, aim: DVec3, fov: f64, aspect: f64) -> (DVec3, DVec3) {
    let back = (eye - aim).normalize_or(DVec3::Z);
    let (lo, hi) = points.iter().fold((DVec3::MAX, DVec3::MIN), |(lo, hi), p| (lo.min(*p), hi.max(*p)));
    let middle = (lo + hi) * 0.5;
    let right = DVec3::Y.cross(back).normalize_or(DVec3::X);
    let up = back.cross(right);
    let tall = (fov.to_radians() * 0.5).tan() * 0.85;
    let wide = tall * aspect;
    // each point must be inside the cone at its own depth
    let distance = points.iter().fold((eye - aim).length(), |d, p| {
        let q = *p - middle;
        d.max(q.dot(back) + (q.dot(right).abs() / wide).max(q.dot(up).abs() / tall))
    });
    (middle + back * distance.min(12.0), middle)
}

/// How far the door of car `i` that is open the most stands open.
fn door_open(i: usize) -> f32 {
    occupants::openings::live().cars.get(&i).map_or(0.0, |car| {
        car.parts.iter()
            .filter(|(part, state)| state.lying.is_none() && !matches!(part.opening.kind, OpeningKind::Trunk | OpeningKind::Bonnet))
            .fold(0.0, |most, (_, state)| most.max(state.t))
    })
}

/// The view of a door while someone gets in or out by it, in the car's frame (`side` 1 the
/// left): the lens and what it looks at. Behind the leaf's sweep and well off the flank, so
/// the hand on the handle and the seat are both in the picture.
fn door_view(side: f64) -> (DVec3, DVec3) {
    (DVec3::new(3.0 * side, 1.65, -1.9), DVec3::new(0.65 * side, 0.95, 0.15))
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

    /// A head that walks, turns, ducks and sits: the eye stays in front of it (near enough that the
    /// renderer leaves it out), the look never turns faster than a neck, and it ends at the seat.
    #[test]
    fn the_eye_goes_with_the_drawn_head() {
        for dt in [1.0 / 30.0, 1.0 / 120.0] {
            let seat_eye = DVec3::new(0.34, 1.12, -0.2);
            let (mut last, mut turn, mut t) = (face_of(None, None, &Default::default(), DQuat::IDENTITY), DQuat::IDENTITY, 0.0);
            while t <= ENTRY_S + 1e-9 {
                let p = (t / ENTRY_S) as f32;
                let sit = f64::from(occupants::smooth(0.2, 0.8, p));
                // the head's joint: standing 1.55, ducked forward, then down in the seat
                let face = DVec3::new(0.0, STAND_EYE_M - 0.55 * sit, 0.13 + 0.25 * (sit * (1.0 - sit)) * 4.0);
                let body = Body { feet: DVec3::new(1.4 - sit, 0.0, 0.0), turn: DQuat::from_rotation_y(-1.5 * (1.0 - sit)), phase: Some(p), entering: true };
                let (local, eye) = head_eye(last, face, body, seat_eye, dt);
                last = local;
                let head = body.feet + body.turn * face;
                if p <= 0.88 {
                    let most = if seat_share(p) == 0.0 { 0.08 } else { HEAD_REACH_M + 0.08 };
                    assert!(eye.distance(head) < most, "at {t:.2} s the eye is {:.3} m off the head's point", eye.distance(head));
                }
                // a whip of the wanted look: the eye's turn is still a neck's
                let want = DQuat::from_rotation_y(if p < 0.5 { 0.0 } else { 2.5 });
                let next = turned(turn, want, dt);
                assert!(turn.angle_between(next) <= TURN_MAX_RAD_S * dt + 1e-9);
                turn = next;
                t += dt;
            }
            let body = Body { feet: DVec3::ZERO, turn: DQuat::IDENTITY, phase: Some(1.0), entering: true };
            assert!(head_eye(last, DVec3::new(0.0, 1.0, 0.2), body, seat_eye, dt).1.distance(seat_eye) < 1e-9);
        }
        assert_eq!((seat_share(0.0), seat_share(0.8), seat_share(1.0)), (0.0, 0.0, 1.0));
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
    fn the_lens_goes_over_a_van_alongside_and_its_own_roof_and_stops_before_an_open_door() {
        let van = Solid { at: DVec3::new(2.0, 1.25, 0.0), turn: DQuat::IDENTITY, half: DVec3::new(1.0, 1.25, 2.7) };
        // inside the van: lifted clear of its top
        let eye = DVec3::new(1.6, 1.7, 0.4);
        assert!(eye.y + van.lift(eye, SKIN_M) >= 2.5 + SKIN_M - 1e-9);
        assert_eq!(van.lift(DVec3::new(-1.0, 1.7, 0.0), SKIN_M), 0.0);
        // rising before it arrives, and no rise owed while still outside
        let beside = DVec3::new(0.5, 1.7, 0.4);
        assert!(van.lift(beside, SKIN_M) > 0.1 && van.lift(beside, SKIN_M) < van.lift(eye, SKIN_M) && van.must_lift(beside) == 0.0);
        assert!((van.must_lift(eye) - van.lift(eye, SKIN_M)).abs() < 1e-9);
        assert!(eye.y + van.lift(eye, ROOF_M) >= 2.5 + ROOF_M - 1e-9, "well over it from a driven car");
        // pulled in among the rear head rests of its own car
        let car = Solid { at: DVec3::new(0.0, 0.73, 0.0), turn: DQuat::from_rotation_y(0.7), half: DVec3::new(0.92, 0.73, 2.4) };
        let seat = car.at + car.turn * DVec3::new(0.3, 0.45, -0.9);
        assert!(seat.y + car.lift(seat, SKIN_M) >= 1.46 + SKIN_M - 1e-9);
        // a door open between the lens and the seat
        let leaf = Solid { at: DVec3::new(1.4, 0.8, 0.5), turn: DQuat::IDENTITY, half: DVec3::new(0.5, 0.6, 0.05) };
        let (aim, eye) = (DVec3::new(1.4, 0.9, 0.0), DVec3::new(1.4, 1.0, 3.0));
        let share = leaf.clear(aim, eye);
        assert!(share < 1.0 && aim.lerp(eye, share).z < 0.5 - SKIN_M, "{share}");
        assert_eq!(leaf.clear(aim, DVec3::new(1.4, 1.0, -3.0)), 1.0);
    }

    /// A trunk open before the walker: the lens behind them stays there (it was held to a point
    /// 5 m ahead, beyond the lid, and went over the car's roof).
    #[test]
    fn an_open_trunk_ahead_of_the_walker_leaves_the_lens_behind_them() {
        let player = Player::new(DVec3::ZERO, 0.0);
        let lid = Solid { at: DVec3::new(0.0, 1.45, 0.9), turn: DQuat::IDENTITY, half: DVec3::new(0.6, 0.35, 0.3) };
        let eye = DVec3::new(0.3, 1.9, -3.2);
        let ahead = eye + (DVec3::new(0.0, 1.4, 0.0) - eye).normalize() * 5.0;
        assert!(lid.clear(ahead, eye) < 1.0, "the lid is in the way of the point ahead");
        assert_eq!(lid.clear(held_to(&player, None, ahead, 0.0), eye), 1.0);
        // at a door the view is held to the door
        assert!(held_to(&player, None, ahead, 1.0).distance(ahead) < 1e-9);
        // driving, a bonnet thrown up by a crash leaves the view where the player turned it
        let mut driver = Player::new(DVec3::ZERO, 0.0);
        driver.mode = Mode::Driving(0);
        assert!(!leaves_hide(&driver, 0.0) && leaves_hide(&driver, 0.5) && leaves_hide(&player, 0.0));
    }

    /// A locked door tried from the eye: no car of the player's is there, and the view stays with
    /// the player, from the first frame of the walk to the last yank (it went out behind them).
    #[test]
    fn the_eye_stays_at_a_door_that_does_not_open() {
        use eo_player::world::BuildingSet;
        struct Flat;
        impl eo_player::world::GroundProvider for Flat {
            fn ground_y(&self, _: f64, _: f64) -> f64 { 0.0 }
            fn surface_tile(&self, _: eo_player::world::TileKey) -> Option<eo_player::world::SurfaceMesh> { None }
        }
        let mut world = CollisionWorld::new(std::sync::Arc::new(Flat), std::sync::Arc::new(BuildingSet::empty()), 1);
        world.load_blocking(DVec3::ZERO, 60.0);
        let mut player = Player::new(DVec3::new(0.0, 0.0, 0.0), 0.0);
        // the chase view, metres behind, is what play.rs hands over during a transfer
        let behind = player.camera(&world, 1.0 / 60.0, 16.0 / 9.0);
        let on_foot = Lens { eye: DVec3::Y * STAND_EYE_M, turn: facing(player.yaw, player.pitch), fov: behind.fov_deg };
        assert!(behind.eye.distance(on_foot.eye) > 1.0);
        let mut eye = DriveEye { shown: Some(on_foot), ..Default::default() };
        let mut last = on_foot;
        for k in 0..180 {
            let t = f64::from(k) / 60.0;
            let walk = (t / 0.6).min(1.0);
            let frame = crate::boarding::Frame {
                driver: None, position: DVec3::new(0.0, 0.0, walk), orientation: DQuat::from_rotation_y(-1.5 * walk),
                posture: (walk >= 1.0).then_some(Posture::Entry(0.15)), walk_metres: walk, walk_speed: 0.0, door: None, trying: true, part: false, side: 0.0, live: Default::default(),
            };
            // the hand goes for the handle, and lets go of it again
            let handle = glam::Vec3::new(0.15, 0.92, 0.55);
            eye.reach = (walk >= 1.0 && k < 140).then(|| pull_out::Reached::upright(handle, 1.0));
            let lens = eye.at_a_door(&behind, &player, None, &frame, 1.0 / 60.0);
            if k == 139 {
                let to = frame.position + frame.orientation * handle.as_dvec3() - lens.eye;
                let off = (lens.turn * DVec3::Z).angle_between(to).to_degrees();
                assert!(off < lens.fov * 0.5 - 5.0, "the handle is {off:.0} degrees off the middle of a {:.0} degree picture", lens.fov);
            }
            assert!(lens.eye.distance(frame.position + DVec3::Y * STAND_EYE_M) < 0.3, "frame {k}: the eye is at {}", lens.eye);
            assert!(lens.eye.distance(last.eye) < 0.08 && lens.turn.angle_between(last.turn) <= TURN_MAX_RAD_S / 60.0 + 1e-9, "frame {k}: a cut");
            last = lens;
        }
        // facing the door, and back to the street's view from there without a cut
        assert!((last.turn * DVec3::Z).dot(DQuat::from_rotation_y(-1.5) * DVec3::Z) > 0.95);
        assert!(eye.handing && eye.transfer.is_some());
    }

    /// A jam: a car or a bus stands `gap` behind the player's own, which waits.
    #[test]
    fn the_lens_stays_out_of_the_traffic_behind_a_waiting_car() {
        use eo_player::{traffic::{TrafficBodies, TrafficChassis, TrafficPose}, traffic_contact::{ContactTraffic, TrafficModel, TrafficTarget}, world::BuildingSet};
        use eo_player::vehicle::{VehicleConfig, VehicleModel};
        struct Flat;
        impl eo_player::world::GroundProvider for Flat {
            fn ground_y(&self, _: f64, _: f64) -> f64 { 0.0 }
            fn surface_tile(&self, _: eo_player::world::TileKey) -> Option<eo_player::world::SurfaceMesh> { None }
        }
        for (model, length, width, height) in [(TrafficModel::Road(VehicleModel::Sedan), 4.85, 1.84, 1.46), (TrafficModel::Road(VehicleModel::DeliveryVan), 5.5, 2.06, 2.45), (TrafficModel::BoxTruck, 7.5, 2.4, 3.2_f32)] {
            for (gap, beside) in [(0.4, 0.0), (0.4, 0.9), (1.2, 0.0), (1.2, -0.9), (2.2, 0.5), (1.2, 1.1), (1.2, -1.3), (1.2, 1.6)] {
                let mut world = CollisionWorld::new(std::sync::Arc::new(Flat), std::sync::Arc::new(BuildingSet::empty()), 1);
                world.load_blocking(DVec3::ZERO, 60.0);
                let mut player = Player::new(DVec3::new(-2.0, 0.0, 0.05), 0.0);
                let index = player.spawn_vehicle_with_config(&mut world, VehicleConfig { model: VehicleModel::Sedan, ..Default::default() }, DVec3::ZERO, 0.0);
                player.finish_entry(&mut world, index);
                assert_eq!(player.mode, Mode::Driving(index));
                let mut scripted = TrafficBodies::default();
                let z = -(player.vehicles[index].spec.length + length) * 0.5 - gap;
                let target = TrafficTarget { speed: 0.0, model, parked: false, pose: TrafficPose {
                    id: 7, datum: [beside as f32, 0.0, z as f32], yaw: 0.0, pitch: 0.0, chassis: TrafficChassis::Mesh {
                        min: glam::Vec3::new(-width as f32 * 0.5, 0.2, -length as f32 * 0.5), max: glam::Vec3::new(width as f32 * 0.5, height, length as f32 * 0.5),
                        wheels: [[0.8, 1.4], [-0.8, 1.4], [0.8, -1.4], [-0.8, -1.4]], wheel_radius: 0.34, cabin: None,
                    },
                } };
                let (mut eye, mut last, mut lowest) = (DriveEye::default(), None::<DVec3>, f64::INFINITY);
                for k in 0..150 {
                    let near = player.vehicles[index].datum(&world);
                    ContactTraffic::sync(&mut world, &mut scripted, near, 0.0, Default::default(), [target]);
                    player.fixed_step(&mut world, &eo_player::StepInput { handbrake: true, ..Default::default() });
                    let mut view = player.camera(&world, 1.0 / 60.0, 16.0 / 9.0);
                    eye.street(&mut view, &player, &world, None, 1.0 / 60.0);
                    let behind = traffic(&player, &world, view.eye);
                    assert!(k < 5 || behind.len() == 1, "{model:?} {gap}: {behind:?}");
                    for s in &behind {
                        // 12 cm of air to its paint at least
                        let bare = Solid { half: s.half - DVec3::splat(SKIN_M - 0.12), ..*s };
                        assert!(bare.must_lift(view.eye) == 0.0, "{model:?} {gap} m behind, {beside} beside, frame {k}: the lens is in it at {}", view.eye);
                    }
                    if k > 90 && let Some(last) = last { assert!(last.distance(view.eye) < 0.01, "{model:?} {gap} {beside}: the lens is not at rest"); }
                    last = Some(view.eye);
                    lowest = lowest.min(view.eye.y);
                }
                let at = last.unwrap();
                // over a car it stands clear of the roof, but never looks down from high up
                assert!(at.y < 1.5 + ROOF_M + 0.05 && lowest > 1.2, "{model:?} {gap}: {at}");
            }
        }
    }

    #[test]
    fn the_doors_view_stands_outside_the_car_and_behind_the_leaf_on_both_sides() {
        let body = Solid { at: DVec3::new(0.0, 0.73, 0.0), turn: DQuat::IDENTITY, half: DVec3::new(0.92, 0.73, 2.4) };
        for side in [1.0, -1.0] {
            let (eye, aim) = door_view(side);
            // the sedan's front leaf open 65 degrees from its hinge at x 0.88, z 0.96: its free
            // edge at x 1.8, z 0.54
            let leaf = Solid { at: DVec3::new(1.34 * side, 0.85, 0.75), turn: DQuat::IDENTITY, half: DVec3::new(0.46, 0.6, 0.21) };
            assert!(body.lift(eye, SKIN_M) == 0.0 && leaf.lift(eye, SKIN_M) == 0.0 && leaf.clear(aim, eye) == 1.0);
            assert!(eye.x * side > 2.5 && eye.z < aim.z);
        }
    }

    #[test]
    fn a_person_in_the_way_pulls_the_lens_in_and_the_players_body_fades_as_it_nears() {
        let person = Solid::person(DVec3::new(0.0, 0.9, -1.5));
        let (aim, eye) = (DVec3::new(0.0, 1.3, 0.5), DVec3::new(0.0, 1.6, -3.5));
        let share = person.clear(aim, eye);
        let at = aim.lerp(eye, share - 0.05);
        assert!(share < 1.0 && at.z > -1.5 + 0.24 + SKIN_M, "{at}");
        assert_eq!(person.clear(aim, DVec3::new(2.0, 1.6, -3.5)), 1.0, "beside the person");
        assert_eq!((body_share(0.3), body_share(0.45), body_share(0.9), body_share(3.0)), (0.0, 0.0, 1.0, 1.0));
        let mid: Vec<f64> = (0..=9).map(|k| body_share(0.45 + 0.05 * f64::from(k))).collect();
        assert!(mid.windows(2).all(|w| w[1] >= w[0] && w[1] - w[0] < 0.2), "{mid:?}");
    }

    #[test]
    fn the_seats_view_is_narrower_under_the_switch_until_the_player_sets_their_own() {
        assert_eq!((seat_fov(55.0, false), seat_fov(55.0, true), seat_fov(62.0, true)), (55.0, 46.0, 62.0));
        // across the picture at 16:9
        let across = 2.0 * ((SEAT_FOV_DEG.to_radians() / 2.0).tan() * 16.0 / 9.0).atan().to_degrees();
        assert!((70.0..=75.0).contains(&across), "{across}");
    }

    #[test]
    fn the_walk_to_the_door_is_whole_in_the_picture() {
        let car = DVec3::new(0.0, 0.0, 0.0);
        let (eye, aim) = door_view(1.0);
        for start in [DVec3::new(4.5, 0.0, -3.0), DVec3::new(3.0, 0.0, 4.0), DVec3::new(1.4, 0.0, 0.1), DVec3::new(-3.0, 0.0, -5.0)] {
            let points = [start, start + DVec3::Y * 1.85, car + DVec3::new(0.9, 0.9, 0.1), car + DVec3::new(0.37, 1.1, -0.15)];
            let (from, to) = fit(&points, eye, aim, 50.0, 16.0 / 9.0);
            let forward = (to - from).normalize();
            let right = forward.cross(DVec3::Y).normalize();
            let up = right.cross(forward);
            let tall = 25.0_f64.to_radians().tan();
            for p in points {
                let q = p - from;
                let depth = q.dot(forward);
                assert!(depth > 0.5 && (q.dot(up) / depth).abs() < tall && (q.dot(right) / depth).abs() < tall * 16.0 / 9.0, "{start} {p} {from}");
            }
        }
    }

    #[test]
    fn the_view_stays_out_until_the_door_is_shut() {
        assert!(holds(0.8, 0.0, 0.5) && holds(0.05, 0.2, 3.9));
        assert!(!holds(0.0, 0.0, 0.0) && !holds(0.8, 3.0, 0.0) && !holds(0.8, 0.0, DOOR_HOLD_S));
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
