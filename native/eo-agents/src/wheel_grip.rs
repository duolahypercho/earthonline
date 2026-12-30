//! The seated driver's hands on the body's own steering wheel: the rim is measured from the
//! cooked wheel's vertices, the hands sit at about 9 and 3 o'clock, close round the rim and
//! turn with it (the same turn `agents_common.wgsl` gives the wheel), and the arms reach by IK.

mod hand;
pub use hand::HandSkin;

use crate::library::Library;
use crate::pose_pool::{self as pp, BipPose};
use crate::{GpuAgent, NO_MESH};
use glam::{Quat, Vec3};

/// The wheel's turn at full road-wheel lock, as `agents_common.wgsl` draws it (rad).
pub const WHEEL_LOCK_RAD: f32 = 1.16;
pub const ROAD_LOCK_RAD: f32 = 0.34;
/// The wheel's turn at full lock with `--hand-over-hand`: past both hands' first re-grip, so
/// neither is left in the air with the wheel held there.
pub const LONG_LOCK_RAD: f32 = 3.75;
/// The hands sit this far above 9 and 3 o'clock (rad): the usual "9 and 3" grip rides a little high.
const GRIP_ABOVE_RAD: f32 = 0.2;
/// The palm's joints to its skin (m): where a hand is first put, before its skin is set on the rim.
pub const PALM_HALF_M: f32 = 0.016;
/// Where the rim lies along wrist to middle knuckle.
const PALM_ALONG: f32 = 0.75;
/// A hand follows a rim of this radius (m) all the way round; on a larger wheel it slides and
/// follows only in proportion, as a driver of a big wheel lets it.
const FOLLOWS_RADIUS_M: f32 = 0.19;
/// The seat back's angle from upright, the share of the arm's length the wheel is held at, how
/// far the seat comes forward for it (m), and the way the elbows hang (out, down, back).
const SEAT_BACK_RAD: f32 = 23.5 * std::f32::consts::PI / 180.0;
const ARM_EASE: f32 = 0.86;
const SEAT_TRAVEL_M: f32 = 0.24;
const HIP_TRAVEL_M: f32 = 0.14;
/// How far the thighs are turned in (rad): the one next to the car's middle clear of the console,
/// the one by the door clear of its card.
const KNEE_CLEAR_RAD: [f32; 2] = [0.11, 0.06];
/// The air a knee keeps from the car ahead of it (body m), and how far and in what steps a thigh
/// may turn about its hip-to-foot line to get it (rad).
const KNEE_AIR_M: f32 = 0.028;
const KNEE_TURN_RAD: (f32, i32) = (0.03, 16);
/// Where no turn gives the air, the thigh also swings aside at the hip, by these in order (rad).
const KNEE_SWING_RAD: [f32; 5] = [0.0, 0.04, -0.04, 0.08, -0.08];
/// A leg keeps this much more air from the wheel's rim than from the rest of the car (body m).
const RIM_MORE_M: f32 = 0.01;
/// What a knee can strike starts this far ahead of the seat's anchor, past the cushion (body m).
const AHEAD_OF_SEAT_M: f32 = 0.3;
/// How far a leg's skin lies from its joints at most (body m).
const LEG_FLESH_M: f32 = 0.15;
/// Where the driver's own seat lies, which carries the legs and is not to be turned from: half
/// its width, its top over the seat's place, and how far ahead of it the cushion ends (body m).
const SEAT_BOX_M: [f32; 3] = [0.236, 0.07, 0.46];
/// The body this much nearer the wheel than the eased arms ask: the back on the seat back, not in
/// it, the head clear of its restraint.
const TORSO_KEEP_M: f32 = 0.011;
const ELBOW_POLE: [f32; 3] = [0.1, -1.0, 0.1];
/// The share of the elbow's way taken toward where the forearm would run straight into the hand,
/// which turns the elbow and leaves the hand where it is.
const ELBOW_FOR_WRIST: f32 = 0.5;
/// How far the neck draws back, and the head turns forward again (rad).
const CHIN_BACK_RAD: f32 = 0.3;
/// The shoulders let down, as they hang on a driver at ease: the elbows with them (rad).
const SHOULDER_DROP_RAD: f32 = 0.1;
/// The hands lie this far under the profile's places on the rim (rad): at 9 and 3, not above.
const RIDE_LOWER_RAD: f32 = 0.055;
/// Upper arms and forearms, left then right: the bone and the joint it runs to.
const ARM_BONES: [(usize, usize); 4] = [(pp::J_L_UARM, pp::J_L_FARM), (pp::J_L_FARM, pp::J_L_HAND), (pp::J_R_UARM, pp::J_R_FARM), (pp::J_R_FARM, pp::J_R_HAND)];
/// A knit jacket's sleeve from its bone (m): about 0.11 across on the upper arm, 0.09 along the
/// forearm.
const UPPER_SLEEVE_M: f32 = 0.047;
const FORE_SLEEVE_M: f32 = 0.040;
/// The shoulder may reach this share of the arm before the back leans to help.
const REACH_SHARE: f32 = 0.95;

/// The turn of the drawn wheel about its axis for a road wheel angle (rad).
pub fn wheel_turn(steer: f32) -> f32 {
    -(steer / ROAD_LOCK_RAD).clamp(-1.0, 1.0) * lock_rad()
}

/// The drawn wheel's turn at full lock now.
pub fn lock_rad() -> f32 {
    if eo_data::drive_next::on("hand-over-hand") { LONG_LOCK_RAD } else { WHEEL_LOCK_RAD }
}

/// The joint rows with the drawn lock in each body's wheel axis (cockpit.rs `bones_with_table`,
/// agents_common.wgsl reads it). Unchanged at the usual lock, which the shader has itself.
pub fn with_lock(mut rows: Vec<[f32; 4]>) -> Vec<[f32; 4]> {
    let lock = lock_rad();
    if lock != WHEEL_LOCK_RAD && let Some(&[first, models, magic, _]) = rows.last() && magic == crate::cockpit::MAGIC {
        for model in 0..models as usize {
            rows[first as usize + 8 * model + 1][3] = lock;
        }
    }
    rows
}

/// The rim where one hand holds it: its radius to the tube's centre, the tube centre's
/// place along the axis, and the tube's radius.
#[derive(Clone, Copy, Debug)]
pub struct Grip {
    /// The hand's place on the wheel at rest, up from the hand's side (rad).
    pub at: f32,
    pub radius: f32,
    pub axial: f32,
    pub tube: f32,
}

/// A steering wheel: its hub, the axis away from the driver, and the left and right grips.
#[derive(Clone, Copy, Debug)]
pub struct Wheel {
    pub hub: Vec3,
    pub axis: Vec3,
    pub grips: [Grip; 2],
}

fn frame(axis: Vec3) -> (Vec3, Vec3) {
    let up = (Vec3::Y - axis * axis.y).normalize_or(Vec3::Y);
    (up.cross(axis), up)
}

impl Wheel {
    /// From the wheel's cooked vertices (body space, `hub` and `axis` from the cockpit table).
    pub fn measure(points: &[Vec3], hub: Vec3, axis: Vec3) -> Option<Self> {
        let axis = axis.normalize_or_zero();
        if axis == Vec3::ZERO {
            return None;
        }
        let (left, up) = frame(axis);
        let grip = |side: f32| {
            let want = left * side * GRIP_ABOVE_RAD.cos() + up * GRIP_ABOVE_RAD.sin();
            // a sector of 15 degrees each way round the hand
            let sector: Vec<(f32, f32)> = points.iter().filter_map(|&p| {
                let d = p - hub;
                let h = d.dot(axis);
                let flat = d - axis * h;
                let r = flat.length();
                (r > 1e-3 && (flat / r).dot(want) > 0.966).then_some((r, h))
            }).collect();
            let outer = sector.iter().map(|v| v.0).fold(0.0_f32, f32::max);
            if outer < 0.1 {
                return None;
            }
            // the outermost 22 mm is the rim alone, past any spoke
            let (mut lo, mut hi) = (f32::MAX, f32::MIN);
            for &(_, h) in sector.iter().filter(|v| v.0 > outer - 0.022) {
                lo = lo.min(h);
                hi = hi.max(h);
            }
            // a real rim is 28 to 40 mm across
            let tube = ((hi - lo) * 0.5).clamp(0.013, 0.022);
            Some(Grip { at: GRIP_ABOVE_RAD, radius: outer - tube, axial: (lo + hi) * 0.5, tube })
        };
        Some(Self { hub, axis, grips: [grip(1.0)?, grip(-1.0)?] })
    }

    /// The model's wheel in body space. The last one measured is kept: the driver's own car is
    /// asked for every frame and its mesh is large.
    pub fn of(lib: &Library, model: u32) -> Option<Self> {
        type Kept = ((usize, usize, u32), Option<Wheel>);
        static KEPT: std::sync::Mutex<Option<Kept>> = std::sync::Mutex::new(None);
        let key = (std::ptr::from_ref(lib) as usize, lib.vertices.len(), model);
        let mut kept = KEPT.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((k, wheel)) = *kept && k == key {
            return wheel;
        }
        let wheel = Self::read(lib, model);
        *kept = Some((key, wheel));
        wheel
    }

    /// From its finest mesh.
    fn read(lib: &Library, model: u32) -> Option<Self> {
        let rows = lib.meta.vehicle_cockpits.get(&model)?;
        let mesh_id = *lib.models.get(model as usize)?.meshes.iter().find(|&&m| m != NO_MESH)?;
        let mesh = lib.meshes.get(mesh_id as usize)?;
        let range = mesh.first_index as usize..(mesh.first_index + mesh.index_count) as usize;
        let points: Vec<Vec3> = lib.indices.get(range)?.iter()
            .filter_map(|&i| lib.vertices.get((i as i64 + i64::from(mesh.base_vertex)) as usize))
            .filter(|v| (v.tag >> 16) & 255 == crate::cockpit::PART_STEERING_WHEEL)
            .map(|v| Vec3::from(v.pos))
            .collect();
        Self::measure(&points, Vec3::from_slice(&rows[0]), Vec3::from_slice(&rows[1]))
    }

    /// The same wheel in the space of a person whose origin is `origin` (body space) and whose
    /// metre is `1 / scale` body metres.
    pub fn in_space(mut self, origin: Vec3, scale: f32) -> Self {
        self.hub = (self.hub - origin) * scale;
        for g in &mut self.grips {
            g.radius *= scale;
            g.axial *= scale;
            g.tube *= scale;
        }
        self
    }

    /// The tube's centre under hand `side` (0 left, 1 right) with the wheel turned by `turn`,
    /// and the direction out from the axis there.
    pub fn grip_at(&self, side: usize, turn: f32) -> (Vec3, Vec3) {
        let (left, up) = frame(self.axis);
        let g = self.grips[side];
        let sign = if side == 0 { 1.0 } else { -1.0 };
        let turn = turn * (FOLLOWS_RADIUS_M / g.radius).min(1.0).powi(4);
        let out = Quat::from_axis_angle(self.axis, turn) * (left * sign * g.at.cos() + up * g.at.sin());
        (self.hub + out * g.radius + self.axis * g.axial, out)
    }

    /// Distance from `p` to the circle through the rim's centre at hand `side`.
    pub fn from_rim(&self, side: usize, p: Vec3) -> f32 {
        p.distance(self.nearest(side, p))
    }

    fn nearest(&self, side: usize, p: Vec3) -> Vec3 {
        let g = self.grips[side];
        let d = p - self.hub;
        let flat = d - self.axis * d.dot(self.axis);
        self.hub + flat.normalize_or(Vec3::Y) * g.radius + self.axis * g.axial
    }
}

/// Where a hand ended up: its wrist and the middle of its palm's skin.
#[derive(Clone, Copy, Debug)]
pub struct Hand {
    pub wrist: Vec3,
    pub palm: Vec3,
}

/// The seated driver from frame to frame: which hand has re-gripped the wheel how often, the
/// right hand's trip to the shifter, and the body's give.
#[derive(Clone, Copy, Debug, Default)]
pub struct Motion {
    /// How much of the wheel's turn each hand (left, right) has let past it (rad).
    slip: [f32; 2],
    /// Where its last change of hold started from, about where it is now (rad), and how far it
    /// is through it (1: on the rim).
    jump: [f32; 2],
    moved: [f32; 2],
    /// Seconds into a shift; none while the hand stays on the wheel.
    shift: Option<f32>,
    reversing: bool,
    speed: f32,
    /// Seconds in the seat: breathing and the hands' own small changes.
    clock: f32,
    /// The wheel's turn the hands have followed (rad, counter-clockwise from the seat), and how
    /// far that is behind the wheel: a wheel spun faster than hands move slides through them.
    followed: f32,
    lag: f32,
    /// The turn at the last step, to tell a wheel going out from one swinging back.
    last: f32,
    /// Smoothed: side and forward acceleration (m/s^2) and the road wheel angle (rad).
    lateral: f32,
    braking: f32,
    steer: f32,
}

/// A hand's own range of the rim about its rest place, counter-clockwise as the driver sees it
/// (left, right). Down it goes with the wheel through any ordinary bend, to 100 degrees; up it
/// goes only 25, past which the rim slides through it, for a hand carried higher brings its arm
/// across the dials. The hand going down is the one that lets go and takes hold again, higher.
/// (No reference film shows these angles: judged, not measured.)
const HOLDS_DEG: [(f32, f32); 2] = [(-25.0, 100.0), (-100.0, 25.0)];
/// How far back round the rim a change of hold takes a hand.
const REGRIP_RAD: f32 = 125.0 * std::f32::consts::PI / 180.0;
/// How fast hands move round the rim (rad/s).
const HANDS_RAD_PER_S: f32 = 7.0;
/// One re-grip, and one trip to the shifter and back (s).
const REGRIP_S: f32 = 0.4;
const SHIFT_S: f32 = 1.1;
/// A car's wheelbase for the side pull the body gives to (m).
const WHEELBASE_M: f32 = 2.8;
/// No driver holds as a mirror: the left hand (0) rides a little higher than the right on the rim
/// (rad, as `wheel_turn` signs it).
const OWN_PLACE_RAD: [f32; 2] = [-0.06, -0.015];
/// Where round the tube the palm lies, from its outside toward the driver (rad).
const PALM_ROUND_RAD: [f32; 2] = [0.62, 0.52];
/// The rim lies across the palm, from the root of the index finger to the heel of the hand: the
/// fingers reach up the rim by this much (rad) from square to it.
const DIAGONAL_RAD: [f32; 2] = [0.40, 0.32];
/// The thumb's end: how far up the rim from its root (m), and where round the tube (rad).
const THUMB_AHEAD_M: [f32; 2] = [0.058, 0.044];
const THUMB_ROUND_RAD: [f32; 2] = [2.2, 1.95];
/// How far a hand may turn from that for its wrist to lie in line with the forearm (rad): round
/// the tube, and up the rim.
const ROUND_RANGE_RAD: [f32; 2] = [0.4, 0.75];
const UP_RANGE_RAD: [f32; 2] = [0.2, 0.62];
/// How far off the tube each finger's skin stays on a straight (m, index to little), and how far
/// all of them press into it, at rest and more in a corner or on the brakes.
const EASY_M: [f32; 4] = [0.0022, 0.0016, 0.0018, 0.0012];
const PRESS_M: [f32; 2] = [0.0006, 0.001];
/// Each hand eases its grip and settles again this often (s), for `REGRASP_S`.
const REGRASP_EVERY_S: [f32; 2] = [11.0, 17.0];
const REGRASP_S: f32 = 1.4;
/// Breaths a second at rest, and the chest's rock with each (degrees).
const BREATH_HZ: f32 = 0.24;
const BREATH_DEG: f32 = 0.35;

fn smooth(t: f32) -> f32 {
    let t = t.clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

impl Motion {
    /// The driver just seated: the right hand selects drive.
    pub fn boarded() -> Self {
        Self { moved: [1.0; 2], shift: Some(0.0), ..Self::default() }
    }

    /// `dt` seconds on, with the car's signed forward `speed` (m/s) and road wheel angle `steer`.
    pub fn step(&mut self, speed: f32, steer: f32, dt: f32) {
        let dt = dt.clamp(1e-4, 0.1);
        let ease = 1.0 - (-dt / 0.18).exp();
        let side = (speed * speed * steer.tan() / WHEELBASE_M).clamp(-6.0, 6.0);
        let decel = (-(speed.abs() - self.speed.abs()) / dt).clamp(-8.0, 8.0);
        self.speed = speed;
        self.clock += dt;
        self.lateral += (side - self.lateral) * ease;
        self.braking += (decel - self.braking) * ease;
        self.steer += (steer - self.steer) * ease;
        let reversing = if speed < -0.25 { true } else if speed > 0.25 { false } else { self.reversing };
        if reversing != self.reversing {
            self.reversing = reversing;
            self.shift.get_or_insert(0.0);
        }
        self.shift = self.shift.map(|t| t + dt).filter(|&t| t < SHIFT_S);
        // counter-clockwise as seen from the seat
        let turned = -wheel_turn(steer);
        self.followed += (turned - self.followed).clamp(-HANDS_RAD_PER_S * dt, HANDS_RAD_PER_S * dt);
        self.lag = self.followed - turned;
        self.regrip(self.followed, dt);
    }

    /// The hands' holds with the wheel turned `turned` (rad, counter-clockwise from the seat),
    /// `dt` seconds on. A hand keeps its place and turns with the wheel; past its range it lets go
    /// and takes hold again, one hand at a time (the other lets the rim slide meanwhile). While the
    /// wheel swings back neither lets go: the rim slides through the palms, home at centre.
    fn regrip(&mut self, turned: f32, dt: f32) {
        for m in &mut self.moved {
            *m = (*m + dt / REGRIP_S).min(1.0);
        }
        let back = turned.abs() < self.last.abs() - 1e-5 || turned * self.last < 0.0;
        if back {
            let share = (turned / self.last).clamp(0.0, 1.0);
            self.slip = self.slip.map(|s| s * share);
        }
        self.last = turned;
        for side in 0..2 {
            if side == 0 && self.shift.is_some() {
                continue;
            }
            let held = turned - self.slip[side];
            let (lo, hi) = (HOLDS_DEG[side].0.to_radians(), HOLDS_DEG[side].1.to_radians());
            let kept = held.clamp(lo, hi);
            if (held - kept).abs() < 0.01 {
                continue;
            }
            // the left hand's way down is counter-clockwise, the right's clockwise
            let down = if side == 0 { held > hi } else { held < lo };
            if down && !back && self.moved[0] >= 1.0 && self.moved[1] >= 1.0 {
                let step = REGRIP_RAD.copysign(held - kept);
                self.slip[side] += step;
                self.jump[side] = kept - (turned - self.slip[side]).clamp(lo, hi);
                self.moved[side] = 0.0;
            } else {
                self.slip[side] = turned - kept;
            }
        }
    }

    /// Hand `side`'s turn from its rest place (as `wheel_turn` signs it) with the wheel at `turn`,
    /// and how far off the rim it is (0 on it, 1 at the top of a re-grip).
    fn hand(&self, side: usize, turn: f32) -> (f32, f32) {
        let m = self.moved[side];
        let (lo, hi) = HOLDS_DEG[side];
        let kept = (self.lag - turn - self.slip[side]).clamp(lo.to_radians(), hi.to_radians());
        let held = kept + self.jump[side] * (1.0 - smooth(m));
        (-held, 4.0 * m * (1.0 - m))
    }

    /// Brought to rest with the wheel held at road angle `steer` (rad).
    pub fn settle(&mut self, steer: f32) {
        self.moved = [1.0; 2];
        for _ in 0..40 {
            self.step(0.0, steer, 0.1);
        }
    }

    /// How hard the hands hold: 0 on a straight, 1 in a hard corner or on the brakes.
    fn tight(&self) -> f32 {
        (self.lateral.abs() / 4.0 + self.braking.max(0.0) / 5.0).clamp(0.0, 1.0)
    }

    /// How far hand `side` has eased its grip to settle it again (0 to 1).
    fn regrasp(&self, side: usize) -> f32 {
        let since = (self.clock % REGRASP_EVERY_S[side]) / REGRASP_S;
        if self.clock < REGRASP_EVERY_S[side] || since >= 1.0 { 0.0 } else { (since * std::f32::consts::PI).sin().powi(2) }
    }

    /// How much of the right hand is at the shifter, and its push (m forward).
    fn shifting(&self) -> (f32, f32) {
        let Some(t) = self.shift else { return (0.0, 0.0) };
        let p = t / SHIFT_S;
        let there = smooth(p / 0.35) * smooth((1.0 - p) / 0.35);
        let push = smooth((p - 0.4) / 0.2) * if self.reversing { 0.03 } else { -0.03 };
        (there, push)
    }
}

/// Put both hands of the seated `pose` on the wheel turned by `turn`. `wheel` is in the pose's
/// space, `bind` the pose's own skeleton at rest.
pub fn grip(pose: &mut BipPose, bind: &[[f32; 3]], wheel: &Wheel, skin: &HandSkin, turn: f32) -> [Hand; 2] {
    grip_moving(pose, bind, wheel, skin, turn, &Motion { moved: [1.0; 2], ..Motion::default() }, None)
}

/// [`grip`] with the driver's own motion; `shifter` is the selector's knob in the pose's space.
pub fn grip_moving(pose: &mut BipPose, bind: &[[f32; 3]], wheel: &Wheel, skin: &HandSkin, turn: f32, motion: &Motion, shifter: Option<Vec3>) -> [Hand; 2] {
    grip_with_room(pose, bind, wheel, skin, turn, motion, shifter, false)
}

fn grip_with_room(pose: &mut BipPose, bind: &[[f32; 3]], wheel: &Wheel, skin: &HandSkin, turn: f32, motion: &Motion, shifter: Option<Vec3>, upright: bool) -> [Hand; 2] {
    let arms = [
        (pp::J_L_UARM, pp::J_L_FARM, pp::J_L_HAND, pp::J_L_FINGER2, pp::J_L_FINGER0, 1.0_f32),
        (pp::J_R_UARM, pp::J_R_FARM, pp::J_R_HAND, pp::J_R_FINGER2, pp::J_R_FINGER0, -1.0),
    ];
    // the palm on the outside of the rim and toward the driver, the fingers going forward over it
    // and a little up it
    // (`lie`: where round the tube the palm is, and how far up the rim the fingers reach)
    let place_as = |side: usize, turn: f32, lie: [f32; 2]| {
        let (centre, out) = wheel.grip_at(side, turn + OWN_PLACE_RAD[side]);
        let up = wheel.axis.cross(out) * arms[side].5;
        let (sin, cos) = lie[0].sin_cos();
        let round = out * cos - wheel.axis * sin;
        let over = out * sin + wheel.axis * cos;
        let mut fingers = (over * lie[1].cos() + up * lie[1].sin()).normalize_or(wheel.axis);
        // a bus's near-flat wheel: the fingers still reach forward, not down
        fingers.y = fingers.y.max(-0.1);
        let fingers = fingers.normalize();
        let palm = (-round - fingers * (-round).dot(fingers)).normalize_or(Vec3::NEG_X);
        let hand = arms[side].2;
        let length = Vec3::from(bind[arms[side].3]).distance(Vec3::from(bind[hand]));
        let wrist = centre + round * (wheel.grips[side].tube + PALM_HALF_M) - fingers * (length * PALM_ALONG);
        (fingers, palm, wrist, length)
    };
    let own = |side: usize| [PALM_ROUND_RAD[side], DIAGONAL_RAD[side]];
    let place = |side: usize, turn: f32| place_as(side, turn, own(side));
    // the body gives to the car: out of a bend, forward on the brakes, the head into the turn
    let roll = (motion.lateral * 0.5).clamp(-3.0, 3.0).to_radians();
    let pitch = (motion.braking * 0.4).clamp(-2.0, 3.0).to_radians();
    let yaw = (motion.steer / ROAD_LOCK_RAD * 10.0).clamp(-10.0, 10.0).to_radians();
    let breath = (motion.clock * BREATH_HZ * std::f32::consts::TAU).sin() * BREATH_DEG.to_radians();
    pose.rotate_subtree(pp::J_SPINE, Quat::from_rotation_z(roll) * Quat::from_rotation_x(pitch + breath));
    pose.rotate_subtree(pp::J_NECK, Quat::from_rotation_y(yaw) * Quat::from_rotation_z(-0.6 * roll));
    let turns = [0, 1].map(|side| {
        let (turn, lift) = motion.hand(side, turn);
        (turn + 0.05 * motion.regrasp(side), lift)
    });
    let frames = [0, 1].map(|side| place(side, turns[side].0));
    // the driver sits against the seat back at its own angle, head upright; where the arms would
    // be too straight the seat comes forward, not the chest
    let (hips, neck) = (pose.pos[pp::J_PELVIS], pose.pos[pp::J_NECK]);
    let back = (hips.z - neck.z).atan2(neck.y - hips.y) - SEAT_BACK_RAD;
    pose.rotate_subtree(pp::J_SPINE, Quat::from_rotation_x(back));
    pose.rotate_subtree(pp::J_NECK, Quat::from_rotation_x(-back));
    // square to the wheel: shoulders level with each other fore and aft, their middle behind the hub
    let (l, r) = (pose.pos[pp::J_L_UARM], pose.pos[pp::J_R_UARM]);
    let twist = (l.z - r.z).atan2(l.x - r.x);
    pose.rotate_subtree(pp::J_SPINE, Quat::from_rotation_y(twist));
    pose.rotate_subtree(pp::J_NECK, Quat::from_rotation_y(-twist));
    let aside = wheel.hub.x - (pose.pos[pp::J_L_UARM].x + pose.pos[pp::J_R_UARM].x) * 0.5;
    for p in &mut pose.pos {
        p.x += aside;
    }
    // the chin drawn back over the chest, the head still upright: the eyes back toward the seat
    pose.rotate_subtree(pp::J_NECK, Quat::from_rotation_x(-CHIN_BACK_RAD));
    pose.rotate_subtree(pp::J_HEAD, Quat::from_rotation_x(CHIN_BACK_RAD));
    pose.rotate_subtree(pp::J_L_CLAV, Quat::from_rotation_z(-SHOULDER_DROP_RAD));
    pose.rotate_subtree(pp::J_R_CLAV, Quat::from_rotation_z(SHOULDER_DROP_RAD));
    let need = |pose: &BipPose| arms.iter().zip(&frames).map(|(arm, f)| {
        let shoulder = pose.pos[arm.0];
        let reach = (pose.pos[arm.0].distance(pose.pos[arm.1]) + pose.pos[arm.1].distance(pose.pos[arm.2])) * ARM_EASE;
        let off = f.2 - shoulder;
        // how far the shoulder must come forward for the wrist to be in that reach
        off.z - (reach * reach - off.x * off.x - off.y * off.y).max(0.0).sqrt()
    }).fold(0.0_f32, f32::max);
    let mut slide = need(pose);
    // Keep the pelvis on the cushion. Beyond 14 cm of forward travel the
    // knees can run into the centre console. Sit more upright first, by at
    // most 12 degrees, keeping the head level and the same reach to the rim.
    for _ in 0..12 {
        if !upright || slide + TORSO_KEEP_M <= HIP_TRAVEL_M {
            break;
        }
        let lean = 1.0_f32.to_radians();
        pose.rotate_subtree(pp::J_SPINE, Quat::from_rotation_x(lean));
        pose.rotate_subtree(pp::J_NECK, Quat::from_rotation_x(-lean));
        slide = need(pose);
    }
    let slide = (slide + TORSO_KEEP_M).min(SEAT_TRAVEL_M);
    for p in &mut pose.pos {
        p.z += slide;
    }
    // lean the back to the wheel only as far as the farther hand needs
    let short = |pose: &BipPose| arms.iter().zip(&frames).any(|(arm, f)| {
        let reach = pose.pos[arm.0].distance(pose.pos[arm.1]) + pose.pos[arm.1].distance(pose.pos[arm.2]);
        pose.pos[arm.0].distance(f.2) > reach * REACH_SHARE
    });
    // as a driver does: the seat drawn up first, then the back off the backrest, then the seat again
    // (never far off the backrest: a chest over the wheel fills the view)
    for (slide, lean, steps) in [(0.01, 0.0, 12), (0.0, 0.025, 5), (0.01, 0.0, 6)] {
        for _ in 0..steps {
            if !short(pose) {
                break;
            }
            for p in &mut pose.pos {
                p.z += slide;
            }
            if lean > 0.0 {
                pose.rotate_subtree(pp::J_SPINE, Quat::from_rotation_x(lean));
                pose.rotate_subtree(pp::J_NECK, Quat::from_rotation_x(-0.7 * lean));
            }
        }
    }
    // a hand that would be drawn in against the shoulder (elbow past 145 degrees) slides back up the rim
    let frames = [0, 1].map(|side| {
        let (upper, fore, hand) = (arms[side].0, arms[side].1, arms[side].2);
        let reach = pose.pos[upper].distance(pose.pos[fore]) + pose.pos[fore].distance(pose.pos[hand]);
        let (turn, lift) = turns[side];
        let held = (0..=8).map(|k| turn * (1.0 - k as f32 * 0.1))
            .find(|&t| pose.pos[upper].distance(place(side, t).2) > reach * 0.32)
            .unwrap_or(0.0);
        let mut f = place(side, held);
        // a re-grip lifts over the rim, toward the driver
        f.2 += (wheel.grip_at(side, turn).1 - wheel.axis) * (0.035 * lift);
        (f, held)
    });
    let (at_shifter, push) = shifter.map_or((0.0, 0.0), |_| motion.shifting());
    let mut out = [Hand { wrist: Vec3::ZERO, palm: Vec3::ZERO }; 2];
    for side in 0..2 {
        let (upper, fore, hand, middle, _, sign) = arms[side];
        let ((mut fingers, mut palm, mut wrist, length), turn_here) = frames[side];
        // the hand turns on the rim toward the line of its forearm, as a wrist held straight does
        let low = Vec3::new(sign * ELBOW_POLE[0], ELBOW_POLE[1], ELBOW_POLE[2]).normalize();
        let shoulder = pose.pos[upper];
        let forearm = pose.pos[fore].distance(pose.pos[hand]);
        // (`solve_two_bone_ik`'s pole, turned toward the elbow that lines the forearm up)
        let pole_for = |wrist: Vec3, fingers: Vec3| {
            let to = (wrist - shoulder).normalize_or(Vec3::Z);
            let elbow = wrist - fingers * forearm - shoulder;
            let straight = (elbow - to * elbow.dot(to)).normalize_or(low);
            // never a raised elbow
            let straight = Vec3::new(straight.x, straight.y.min(-0.8), straight.z).normalize();
            low.lerp(straight, ELBOW_FOR_WRIST).normalize_or(low)
        };
        let lifted = wrist - place(side, turn_here).2;
        let mut lie = own(side);
        for _ in 0..4 {
            let mut trial = pose.clone();
            pp::solve_two_bone_ik(&mut trial, upper, fore, hand, wrist, pole_for(wrist, fingers));
            let fore_way = (wrist - trial.pos[fore]).normalize_or(fingers);
            let (_, out_way) = wheel.grip_at(side, turn_here + OWN_PLACE_RAD[side]);
            let up = wheel.axis.cross(out_way) * sign;
            let flat = fore_way - up * fore_way.dot(up);
            let round = flat.dot(out_way).atan2(flat.dot(wheel.axis)).clamp(ROUND_RANGE_RAD[0], ROUND_RANGE_RAD[1]);
            let rise = fore_way.dot(up).clamp(-1.0, 1.0).asin().clamp(UP_RANGE_RAD[0], UP_RANGE_RAD[1]);
            lie = [lie[0] + (round - lie[0]) * 0.6, lie[1] + (rise - lie[1]) * 0.6];
            let next = place_as(side, turn_here, lie);
            (fingers, palm, wrist) = (next.0, next.1, next.2 + lifted);
        }
        let away = if side == 1 { at_shifter } else { 0.0 };
        if let Some(knob) = shifter && away > 0.0 {
            // the palm over the knob, fingers forward and down, the elbow back
            let (ahead, down) = (Vec3::new(0.0, -0.35, 0.94), Vec3::new(0.0, -0.94, -0.35));
            let over = knob + Vec3::new(0.0, PALM_HALF_M + 0.015, push) - ahead * (length * PALM_ALONG);
            wrist = wrist.lerp(over, away) + Vec3::Y * (0.05 * 4.0 * away * (1.0 - away));
            fingers = fingers.lerp(ahead, away).normalize_or(ahead);
            palm = palm.lerp(down, away).normalize_or(down);
        }
        // off the rim the fingers open; at the shifter they lie loose over the knob
        let lift = turns[side].1;
        let mut around = *wheel;
        around.grips[side].tube += 0.03 * lift + 0.06 * away + 0.007 * motion.regrasp(side);
        let tight = motion.tight();
        let press = PRESS_M[0] + PRESS_M[1] * tight;
        // the arm reaches, the hand turns; then the palm's own skin is set on the rim
        for _ in 0..3 {
            // elbows down and out, clear of the lap
            pp::solve_two_bone_ik(pose, upper, fore, hand, wrist, pole_for(wrist, fingers));
            pp::reset_fingers_to_bind(pose, Some(bind), side == 1);
            pp::orient_hand_frame(pose, side == 1, fingers, palm);
            if away > 0.0 || lift > 0.0 {
                break;
            }
            let gap = skin.gap(pose, &around, side, hand);
            wrist += palm * (gap + press).clamp(-0.02, 0.02);
        }
        if away < 0.5 {
            for finger in 0..4 {
                hand::finger(skin, pose, &around, side, finger, palm, EASY_M[finger] * (1.0 - tight) - press);
            }
            hand::thumb(skin, pose, &around, side, THUMB_AHEAD_M[side], THUMB_ROUND_RAD[side], -press);
        } else {
            for finger in 0..4 {
                for (i, bend) in [22.0_f32, 30.0, 18.0].into_iter().enumerate() {
                    let joint = middle - 3 + finger * 3 + i;
                    let axis = (pose.pos[middle] - pose.pos[hand]).cross(palm).normalize_or_zero();
                    pose.rotate_subtree(joint, Quat::from_axis_angle(axis, bend.to_radians() * away));
                }
            }
        }
        let at = pose.pos[hand];
        let along = (pose.pos[middle] - at).normalize_or(fingers);
        let face = (palm - along * palm.dot(along)).normalize_or(palm);
        out[side] = Hand { wrist: at, palm: at + along * (length * PALM_ALONG) + face * PALM_HALF_M };
    }
    out
}

/// Takes hand `right` of `pose` to `target`, the palm's middle, fingers along `fingers` and the
/// palm facing `palm` (all in the pose's space), leaning from the waist by up to 40 degrees where
/// the arm alone falls short: the one reach for handles, sills, clothes and door edges. The share
/// of the way not reached is returned in metres (0: the palm is on the point).
pub fn reach(pose: &mut BipPose, right: bool, target: Vec3, fingers: Vec3, palm: Vec3) -> f32 {
    let (upper, fore, hand, middle) = if right { (pp::J_R_UARM, pp::J_R_FARM, pp::J_R_HAND, pp::J_R_FINGER2) } else { (pp::J_L_UARM, pp::J_L_FARM, pp::J_L_HAND, pp::J_L_FINGER2) };
    let (fingers, palm) = (fingers.normalize_or(Vec3::Z), palm.normalize_or(Vec3::NEG_Y));
    let length = pose.pos[hand].distance(pose.pos[middle]);
    let wrist = target - fingers * (length * PALM_ALONG) - palm * PALM_HALF_M;
    let arm = pose.pos[upper].distance(pose.pos[fore]) + pose.pos[fore].distance(pose.pos[hand]);
    for _ in 0..20 {
        let to = wrist - pose.pos[upper];
        if to.length() <= arm * REACH_SHARE {
            break;
        }
        // about the axis that brings the shoulder toward the target
        let from_waist = pose.pos[upper] - pose.pos[pp::J_SPINE];
        let axis = from_waist.cross(wrist - pose.pos[pp::J_SPINE]).normalize_or_zero();
        if axis == Vec3::ZERO {
            break;
        }
        pose.rotate_subtree(pp::J_SPINE, Quat::from_axis_angle(axis, 2.0_f32.to_radians()));
    }
    pp::solve_two_bone_ik(pose, upper, fore, hand, wrist, Vec3::new(if right { -0.45 } else { 0.45 }, -0.85, -0.25));
    pp::orient_hand_frame(pose, right, fingers, palm);
    pose.pos[hand].distance(wrist)
}

/// How far round each arm's sleeve reaches from its bone (model m): the upper arm and forearm
/// of the drawn body, left then right, over the middle of each bone.
fn sleeves(lib: &Library, model: u32, bind: &[[f32; 3]]) -> [f32; 4] {
    type Kept = ((usize, usize, u32), [f32; 4]);
    static KEPT: std::sync::Mutex<Option<Kept>> = std::sync::Mutex::new(None);
    let key = (std::ptr::from_ref(lib) as usize, lib.vertices.len(), model);
    let mut kept = KEPT.lock().unwrap_or_else(|e| e.into_inner());
    if let Some((k, reach)) = *kept && k == key {
        return reach;
    }
    let mesh = lib.models.get(model as usize).and_then(|m| m.meshes.iter().find(|&&m| m != NO_MESH)).and_then(|&m| lib.meshes.get(m as usize));
    let reach = ARM_BONES.map(|(joint, child)| {
        let (Some(mesh), Some(&from), Some(&to)) = (mesh, bind.get(joint), bind.get(child)) else { return 0.0 };
        let (from, along) = (Vec3::from(from), Vec3::from(to) - Vec3::from(from));
        let range = mesh.first_index as usize..(mesh.first_index + mesh.index_count) as usize;
        let mut out: Vec<f32> = lib.indices.get(range).into_iter().flatten()
            .filter_map(|&i| lib.vertices.get((i64::from(i) + i64::from(mesh.base_vertex)) as usize))
            .filter(|v| (0..4).max_by_key(|&k| v.weights[k]).is_some_and(|k| usize::from(v.joints[k]) == joint))
            .filter_map(|v| {
                let d = Vec3::from(v.pos) - from;
                let t = d.dot(along) / along.length_squared();
                (0.15..=0.85).contains(&t).then(|| (d - along * t).length())
            })
            .collect();
        out.sort_by(f32::total_cmp);
        out.get(out.len() * 9 / 10).copied().unwrap_or(0.0)
    });
    *kept = Some((key, reach));
    reach
}

/// Draw each sleeve in to a knit jacket's thickness, round its own bone: the rows are the skin's,
/// so hands, rim contact and the rest of the body are as they were. A thinner one is left alone.
fn slim(lib: &Library, model: u32, bind: &[[f32; 3]], rows: &mut [[f32; 4]]) {
    let reach = sleeves(lib, model, bind);
    let wanted = [UPPER_SLEEVE_M, FORE_SLEEVE_M, UPPER_SLEEVE_M, FORE_SLEEVE_M];
    for ((&(joint, child), reach), want) in ARM_BONES.iter().zip(reach).zip(wanted) {
        if reach <= want || rows.len() < joint * 3 + 3 {
            continue;
        }
        let (keep, from) = (want / reach, Vec3::from(bind[joint]));
        let along = (Vec3::from(bind[child]) - from).normalize_or_zero();
        // p' = from + along (along . (p - from)) + keep (the rest of p - from)
        let turn = |v: Vec3| v * keep + along * (along.dot(v) * (1.0 - keep));
        let shift = from - turn(from);
        for row in &mut rows[joint * 3..joint * 3 + 3] {
            let n = Vec3::new(row[0], row[1], row[2]);
            let drawn = turn(n);
            *row = [drawn.x, drawn.y, drawn.z, row[3] + n.dot(shift)];
        }
    }
}

/// How a thigh moves at the hip for its knee to clear the car (rad): about the leg's own line, then
/// aside.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct KneeTurn {
    about: f32,
    aside: f32,
}

impl KneeTurn {
    fn rotation(self, line: Vec3) -> Quat {
        Quat::from_rotation_y(self.aside) * Quat::from_axis_angle(line, self.about)
    }
}

/// What the last search for the knees' turns took (microseconds), for the check that holds it
/// short: it runs on the frame the driver sits down.
pub static KNEE_SEARCH_US: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

/// A box of body space cut into cubes of `side` m.
struct Cells {
    lo: Vec3,
    side: f32,
    n: [usize; 3],
}

impl Cells {
    fn new(lo: Vec3, hi: Vec3, side: f32) -> Self {
        let n = ((hi - lo) / side).floor().as_uvec3().to_array().map(|n| (n as usize + 1).min(256));
        Self { lo, side, n }
    }

    fn len(&self) -> usize {
        self.n[0] * self.n[1] * self.n[2]
    }

    fn at(&self, p: Vec3) -> [usize; 3] {
        let c = ((p - self.lo) / self.side).floor().to_array();
        [0, 1, 2].map(|i| (c[i].max(0.0) as usize).min(self.n[i] - 1))
    }

    fn index(&self, c: [usize; 3]) -> usize {
        (c[2] * self.n[1] + c[1]) * self.n[0] + c[0]
    }
}

/// What `pick` keeps of `items`, in their order, read on a few threads: a car's finest mesh is
/// too long for one inside the frame.
fn gather<I: Sync, T: Send>(items: &[I], threads: usize, pick: impl Fn(&I) -> Option<T> + Sync) -> Vec<T> {
    let pick = &pick;
    std::thread::scope(|scope| {
        let parts: Vec<_> = items.chunks(items.len().div_ceil(threads).max(1))
            .map(|part| scope.spawn(move || part.iter().filter_map(pick).collect::<Vec<T>>()))
            .collect();
        parts.into_iter().flat_map(|part| part.join().unwrap_or_default()).collect()
    })
}

/// How far each thigh (left, right) turns about its own hip-to-foot line for its knee to clear
/// what this car has ahead of it, the foot left on its pedal: the least turn either way that
/// gives the air, else with the thigh swung aside too, else the one that gives the most. Found once for a car and body from their
/// drawn meshes, so a new car needs nothing of its own.
fn knee_turns(lib: &Library, car: u32, model: u32, pose: &BipPose, bind: &[[f32; 3]], joints: usize, seat: Vec3, anchor: Vec3, scale: f32, wheel: &Wheel) -> ([KneeTurn; 2], f32) {
    // the finest mesh's vertices: they lie together from its base to the next mesh's, far
    // fewer than its indices
    let finest = |m: u32| -> &[crate::AgentVertex] {
        let mesh = lib.models.get(m as usize).and_then(|m| m.meshes.iter().find(|&&m| m != NO_MESH)).and_then(|&m| lib.meshes.get(m as usize));
        let Some(mesh) = mesh else { return &[] };
        let from = usize::try_from(mesh.base_vertex).unwrap_or(0).min(lib.vertices.len());
        let to = lib.meshes.iter().map(|m| usize::try_from(m.base_vertex).unwrap_or(0)).filter(|&b| b > from).min().unwrap_or(usize::MAX);
        &lib.vertices[from..to.min(lib.vertices.len())]
    };
    let body = |p: Vec3| p / scale + seat;
    let legs = [(pp::J_L_THIGH, pp::J_L_CALF, pp::J_L_FOOT), (pp::J_R_THIGH, pp::J_R_CALF, pp::J_R_FOOT)];
    let hips = legs.map(|l| body(pose.pos[l.0]));
    let lines = [0, 1].map(|s| (body(pose.pos[legs[s].2]) - hips[s]).normalize_or(Vec3::Z));
    // the box every turn of either leg stays in, from its joints and the flesh round them
    let (mut lo, mut hi) = (Vec3::MAX, Vec3::MIN);
    for side in 0..2 {
        for turn in [-1.0, 0.0, 1.0] {
            let q = Quat::from_axis_angle(lines[side], turn * KNEE_TURN_RAD.0 * KNEE_TURN_RAD.1 as f32);
            for joint in [legs[side].0, legs[side].1, legs[side].2] {
                let at = hips[side] + q * (body(pose.pos[joint]) - hips[side]);
                (lo, hi) = (lo.min(at), hi.max(at));
            }
        }
    }
    let round = LEG_FLESH_M + 0.1;
    let (lo, hi) = (lo - round, hi + round);
    // of the car, what is past the cushion (a seat drawn back takes the knees back with it)
    let car_lo = (lo - KNEE_AIR_M).max(Vec3::new(f32::MIN, anchor.y - 0.05, anchor.z.min(seat.z) + AHEAD_OF_SEAT_M));
    let car_hi = (hi + KNEE_AIR_M).max(car_lo);
    let grid = Cells::new(car_lo, car_hi, KNEE_AIR_M);
    // the car's points and the legs' are read at the same time
    let (leg, (first, points, near)) = std::thread::scope(|scope| {
        let of_car = scope.spawn(|| {
            let found = gather(finest(car), 8, |v| {
                let p = Vec3::from(v.pos);
                let own_seat = (p.x - anchor.x).abs() < SEAT_BOX_M[0] && p.y < seat.y + SEAT_BOX_M[1] && p.z < seat.z + SEAT_BOX_M[2];
                (p.cmpge(car_lo).all() && p.cmple(car_hi).all() && !own_seat).then_some(p)
            });
            // one point to each 6 mm, a list in each grid cube (its first point, each point's
            // next), and the cubes with any point within the air of them: most of a leg is in none
            let fine = Cells::new(car_lo, car_hi, 0.006);
            let mut filled = vec![0_u64; fine.len() / 64 + 1];
            let mut first = vec![u32::MAX; grid.len()];
            let mut near = vec![false; grid.len()];
            let mut points: Vec<(Vec3, u32)> = Vec::new();
            for p in found {
                let f = fine.index(fine.at(p));
                if filled[f / 64] & (1 << (f % 64)) != 0 {
                    continue;
                }
                filled[f / 64] |= 1 << (f % 64);
                let g = grid.index(grid.at(p));
                points.push((p, first[g]));
                first[g] = (points.len() - 1) as u32;
                let (from, to) = (grid.at(p - KNEE_AIR_M), grid.at(p + KNEE_AIR_M));
                for z in from[2]..=to[2] {
                    for y in from[1]..=to[1] {
                        near[grid.index([from[0], y, z])..=grid.index([to[0], y, z])].fill(true);
                    }
                }
            }
            (first, points, near)
        });
        // the legs' own points, skinned as drawn, one to each centimetre
        let mut rows = Vec::new();
        crate::hero_locomotion::write_skin_rows_exact(pose, bind, joints, &mut rows);
        let skinned = gather(finest(model), 4, |v| {
            let main = usize::from(v.joints[(0..4).max_by_key(|&k| v.weights[k]).unwrap_or(0)]);
            let side = legs.iter().position(|l| main == l.0 || main == l.1)?;
            let p = Vec3::from(v.pos).extend(1.0);
            let mut out = Vec3::ZERO;
            for (&j, w) in v.joints.iter().zip(v.weights) {
                if w > 0 {
                    let r = |k: usize| rows.get(usize::from(j) * 3 + k).map_or(0.0, |&r| glam::Vec4::from(r).dot(p));
                    out += Vec3::new(r(0), r(1), r(2)) * (f32::from(w) / 255.0);
                }
            }
            Some((side, body(out)))
        });
        let cube = Cells::new(lo, hi, 0.01);
        let mut taken = [vec![0_u64; cube.len() / 64 + 1], vec![0_u64; cube.len() / 64 + 1]];
        let mut leg: [Vec<Vec3>; 2] = [Vec::new(), Vec::new()];
        for (side, at) in skinned {
            let c = cube.index(cube.at(at));
            if taken[side][c / 64] & (1 << (c % 64)) == 0 {
                taken[side][c / 64] |= 1 << (c % 64);
                leg[side].push(at);
            }
        }
        (leg, of_car.join().unwrap_or_else(|_| (vec![u32::MAX; grid.len()], Vec::new(), vec![false; grid.len()])))
    });
    // from `k` to the car's nearest point not behind it, up to the air asked
    let air_at = |k: Vec3| {
        let mut least = KNEE_AIR_M * KNEE_AIR_M;
        if near[grid.index(grid.at(k))] {
            let (from, to) = (grid.at(k - KNEE_AIR_M), grid.at(k + KNEE_AIR_M));
            for z in from[2]..=to[2] {
                for y in from[1]..=to[1] {
                    for x in from[0]..=to[0] {
                        let mut next = first[grid.index([x, y, z])];
                        while let Some(&(p, after)) = points.get(next as usize) {
                            if p.z > k.z - 0.02 {
                                least = least.min(p.distance_squared(k));
                            }
                            next = after;
                        }
                    }
                }
            }
        }
        least.sqrt()
    };
    let search = |side: usize| {
        let (mut best, mut most) = (KneeTurn::default(), f32::MIN);
        // the point that last ruled a turn out is likely to rule out the next
        let mut tight = 0;
        let mut at_turn = |turn: KneeTurn, most: f32| {
            let q = turn.rotation(lines[side]);
            // the least air any point has at `turn`: forward of the hip and above the anchor
            // from the car, and all of them from the rim, which asks more
            let mut least = KNEE_AIR_M;
            for i in std::iter::once(tight).chain(0..leg[side].len()) {
                let Some(&k) = leg[side].get(i) else { continue };
                let at = hips[side] + q * (k - hips[side]);
                let mut air = (wheel.from_rim(0, (at - seat) * scale) - wheel.grips[0].tube) / scale - RIM_MORE_M;
                if at.z - seat.z > AHEAD_OF_SEAT_M && at.y > seat.y {
                    air = air.min(air_at(at));
                }
                if air < least {
                    (least, tight) = (air, i);
                    // no better than a turn already found
                    if least <= most {
                        break;
                    }
                }
            }
            least
        };
        for aside in KNEE_SWING_RAD {
            for n in 0..=KNEE_TURN_RAD.1 * 2 {
                // 0, then one step each way, then two
                let about = KNEE_TURN_RAD.0 * ((n + 1) / 2) as f32 * if n % 2 == 0 { -1.0 } else { 1.0 };
                let least = at_turn(KneeTurn { about, aside }, most);
                if least > most {
                    (best, most) = (KneeTurn { about, aside }, least);
                }
                if most >= KNEE_AIR_M {
                    return (best, most);
                }
            }
        }
        // with no step giving the whole air, halves and quarters of a step round the best
        for part in [0.5, 0.25] {
            let round = best;
            for (a, s) in [(-1.0, 0.0), (1.0, 0.0), (0.0, -1.0), (0.0, 1.0), (-1.0, -1.0), (-1.0, 1.0), (1.0, -1.0), (1.0, 1.0)] {
                let turn = KneeTurn { about: round.about + KNEE_TURN_RAD.0 * part * a, aside: round.aside + KNEE_SWING_RAD[1] * part * s };
                let least = at_turn(turn, most);
                if least > most {
                    (best, most) = (turn, least);
                }
            }
        }
        (best, most)
    };
    std::thread::scope(|scope| {
        let other = scope.spawn(|| search(1));
        let (left, a) = search(0);
        let (right, b) = other.join().unwrap_or_default();
        ([left, right], a.min(b))
    })
}

/// The foot of the leg `[thigh, calf, foot]` let down (or up) by `drop`, level as it was, the knee bent the
/// way it bends.
fn lower_foot(pose: &mut BipPose, [thigh, calf, foot]: [usize; 3], drop: f32) {
    let (hip, knee, ankle) = (pose.pos[thigh], pose.pos[calf], pose.pos[foot]);
    let (upper, lower) = (hip.distance(knee), knee.distance(ankle));
    let to = ankle - Vec3::Y * drop - hip;
    let (axis, dist) = (to.normalize_or(Vec3::NEG_Y), to.length().clamp((upper - lower).abs() + 0.001, (upper + lower) * 0.999));
    let along = (upper * upper + dist * dist - lower * lower) / (2.0 * dist);
    let bend = (knee - hip).reject_from_normalized(axis).normalize_or(Vec3::Z);
    let to_knee = axis * along + bend * (upper * upper - along * along).max(0.0).sqrt();
    let first = Quat::from_rotation_arc((knee - hip).normalize_or(Vec3::Z), to_knee.normalize_or(Vec3::Z));
    pose.rotate_subtree(thigh, first);
    let shin = pose.pos[foot] - pose.pos[calf];
    let second = Quat::from_rotation_arc(shin.normalize_or(Vec3::NEG_Y), (hip + axis * dist - pose.pos[calf]).normalize_or(Vec3::NEG_Y));
    pose.rotate_subtree(calf, second);
    pose.rotate_subtree(foot, (second * first).inverse());
}

/// The player's own seated body over `car`, posed live: rows for the live palette, and `person`
/// turned into the live rig's model. False (and `person` untouched) when this car or body has
/// nothing to hold or no live palette.
pub fn hold(lib: &Library, car: &GpuAgent, person: &mut GpuAgent, rows: &mut Vec<[f32; 4]>) -> bool {
    hold_moving(lib, car, person, rows, &Motion { moved: [1.0; 2], ..Motion::default() })
}

/// The body's own measured points (vehicle_rig.rs): the hands' places on the rim and the
/// selector's knob, body space.
fn measured(lib: &Library, model: u32) -> (Option<[Vec3; 2]>, Option<Vec3>, Option<Vec3>) {
    let body = lib.meta.vehicle_models.iter().find(|&(_, &m)| m == model).map(|(body, _)| body);
    let Some(rig) = body.and_then(|body| crate::vehicle_rig::of(lib, body)) else { return (None, None, None) };
    (rig.points.grips, rig.points.wheel.map(|w| w.center), rig.points.shifter)
}

/// [`hold`] with the driver's own motion.
pub fn hold_moving(lib: &Library, car: &GpuAgent, person: &mut GpuAgent, rows: &mut Vec<[f32; 4]>, motion: &Motion) -> bool {
    let Some((model, joints, bind)) = lib.hero_locomotion.as_ref().map(|h| (h.model, h.joints as usize, &h.bind))
        .or_else(|| lib.player_live_rig.as_ref().map(|r| (r.model, r.joints as usize, &r.bind))) else { return false };
    // the live palette is the player body's skeleton alone; a car with its door open is being left
    if person.model != lib.meta.player_model || car.clip_phase > 0.01 {
        return false;
    }
    let Some(cabin) = lib.meta.driver_cabins.get(&car.model) else { return false };
    let Some(wheel) = Wheel::of(lib, car.model) else { return false };
    // the seated pose with the wheel straight, as the street's drivers have it
    let straight = GpuAgent { steer: 0.0, ..*car };
    let Some(seated) = crate::occupants::seated(lib, &straight, person.model, person.scale) else { return false };
    let Some(mesh) = lib.models.get(person.model as usize).and_then(|m| lib.meshes.get(m.meshes[0] as usize)) else { return false };
    let mut pose = pp::sample_baked_slot(lib, mesh.pad[0] as usize, mesh.pad[1] as usize, seated.clip as usize, seated.clip_phase, bind);
    // the driver sits where the seat was drawn to (seat_slide.rs)
    let slid = Vec3::from(lib.meta.seat_slides.get(&car.model).copied().unwrap_or_default());
    let (mut wheel, seat, scale) = (wheel, Vec3::from(cabin.seat) + slid, car.scale / person.scale);
    let (grips, hub, shifter) = measured(lib, car.model);
    // the profile's clock places on the rim, right hand then left
    if let (Some(grips), Some(hub)) = (grips, hub) {
        let (left, up) = frame(wheel.axis);
        for (side, at) in [(0, grips[1]), (1, grips[0])] {
            let d = at - hub;
            wheel.grips[side].at = d.dot(up).atan2(d.dot(left).abs()) - RIDE_LOWER_RAD;
        }
    }
    let wheel = wheel.in_space(seat, scale);
    let shifter = shifter.map(|p| (p - seat) * scale);
    let skin = HandSkin::of(lib, model, bind);
    let sit = |pose: &mut BipPose, upright| {
        grip_with_room(pose, bind, &wheel, &skin, wheel_turn(car.steer), motion, shifter, upright);
        // the knee on the car's middle clear of the console (the seat is on the driver's side of it)
        let (middle, door) = if seat.x > 0.0 { (pp::J_R_THIGH, pp::J_L_THIGH) } else { (pp::J_L_THIGH, pp::J_R_THIGH) };
        pose.rotate_subtree(middle, Quat::from_rotation_y(KNEE_CLEAR_RAD[0] * seat.x.signum()));
        pose.rotate_subtree(door, Quat::from_rotation_y(-KNEE_CLEAR_RAD[1] * seat.x.signum()));
        // the shoes on this car's own floor: the seated pose has them where a saloon car's is
        let drop = lib.meta.floor_drops.get(&car.model).copied().unwrap_or(0.0) * scale;
        if drop != 0.0 {
            lower_foot(pose, [pp::J_L_THIGH, pp::J_L_CALF, pp::J_L_FOOT], drop);
            lower_foot(pose, [pp::J_R_THIGH, pp::J_R_CALF, pp::J_R_FOOT], drop);
        }
    };
    // First try the usual posture. Only when the legs cannot turn far
    // enough, try a more upright back and keep it if the knees gain space.
    // Cache the posture with the turns so it stays steady while steering.
    type Kept = ((usize, usize, u32, u32, u32), bool, [KneeTurn; 2]);
    static KEPT: std::sync::Mutex<Option<Kept>> = std::sync::Mutex::new(None);
    let key = (std::ptr::from_ref(lib) as usize, lib.vertices.len(), car.model, model, scale.to_bits());
    let mut kept = KEPT.lock().unwrap_or_else(|e| e.into_inner());
    let turns = if let Some((k, upright, turns)) = *kept && k == key {
        drop(kept);
        sit(&mut pose, upright);
        turns
    } else {
        let started = std::time::Instant::now();
        let fit = |pose: &BipPose| knee_turns(lib, car.model, model, pose, bind, joints, seat, Vec3::from(cabin.seat), scale, &wheel);
        let mut spare = pose.clone();
        sit(&mut pose, false);
        let (mut turns, air) = fit(&pose);
        let mut upright = false;
        if air < KNEE_AIR_M {
            sit(&mut spare, true);
            let (alternative, room) = fit(&spare);
            if room > air {
                (pose, turns, upright) = (spare, alternative, true);
            }
        }
        *kept = Some((key, upright, turns));
        KNEE_SEARCH_US.store(started.elapsed().as_micros() as u32, std::sync::atomic::Ordering::Relaxed);
        turns
    };
    for (turn, (thigh, foot)) in turns.into_iter().zip([(pp::J_L_THIGH, pp::J_L_FOOT), (pp::J_R_THIGH, pp::J_R_FOOT)]) {
        let line = (pose.pos[foot] - pose.pos[thigh]).normalize_or(Vec3::Z);
        pose.rotate_subtree(thigh, turn.rotation(line));
    }
    rows.clear();
    crate::hero_locomotion::write_skin_rows_exact(&pose, bind, joints, rows);
    slim(lib, model, bind, rows);
    person.model = model;
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A wheel's tube as points: radius `r` to the tube's centre, tube radius `t`.
    fn torus(hub: Vec3, axis: Vec3, r: f32, t: f32) -> Vec<Vec3> {
        let (left, up) = frame(axis);
        (0..180).flat_map(|i| {
            let a = i as f32 / 180.0 * std::f32::consts::TAU;
            let out = left * a.cos() + up * a.sin();
            (0..16).map(move |k| {
                let b = k as f32 / 16.0 * std::f32::consts::TAU;
                hub + out * (r + t * b.cos()) + axis * (t * b.sin())
            })
        }).collect()
    }

    /// Through bends both hands stay on; steering to lock the lower one changes hold, one at a
    /// time and never while the wheel swings back, and both are home with it straight.
    #[test]
    fn past_a_quarter_turn_the_hands_take_the_wheel_over_one_another_and_come_home() {
        let mut m = Motion { moved: [1.0; 2], ..Motion::default() };
        let mut most = 0.0_f32;
        for to in [1.6_f32 / LONG_LOCK_RAD, 0.0, 1.0, 0.0, -1.0, 0.0] {
            let from = if to == 0.0 { most } else { 0.0 };
            let mut changed = false;
            for k in 0..=360 {
                let turned = LONG_LOCK_RAD * (from + (to - from) * (k as f32 / 240.0).min(1.0));
                m.regrip(turned, 1.0 / 120.0);
                assert!(m.moved[0] >= 1.0 || m.moved[1] >= 1.0, "both off the rim at {turned}");
                changed |= m.moved != [1.0; 2];
                for side in 0..2 {
                    let (held, lift) = m.hand(side, -turned);
                    let (lo, hi) = HOLDS_DEG[side];
                    assert!(lift > 0.0 || ((-held).to_degrees() >= lo - 1.0 && (-held).to_degrees() <= hi + 1.0), "hand {side} at {held}, wheel {turned}");
                }
            }
            most = to;
            assert_eq!(changed, to.abs() == 1.0, "a change of hold on the way to {to}: only toward a lock");
            if to == 0.0 {
                assert!(m.slip.iter().all(|s| s.abs() < 1e-3), "not home: {:?}", m.slip);
            }
        }
    }

    #[test]
    fn the_right_hand_goes_to_the_shifter_for_reverse_and_drive_and_comes_back() {
        let mut m = Motion { moved: [1.0; 2], ..Motion::default() };
        for (speed, shifts) in [(3.0_f32, false), (-2.0, true), (3.0, true)] {
            let mut most = 0.0_f32;
            for _ in 0..180 {
                m.step(speed, 0.0, 1.0 / 120.0);
                most = most.max(m.shifting().0);
            }
            assert_eq!(m.shifting().0, 0.0, "back on the wheel");
            assert_eq!(most > 0.99, shifts, "{speed}: {most}");
        }
    }

    #[test]
    fn a_hand_eases_its_grip_now_and_then_and_the_two_never_as_one() {
        let at = |clock: f32| {
            let m = Motion { clock, ..Motion::default() };
            (m.regrasp(0), m.regrasp(1))
        };
        assert_eq!(at(0.0), (0.0, 0.0), "just seated");
        assert!(at(REGRASP_EVERY_S[0] + 0.5 * REGRASP_S).0 > 0.99 && at(REGRASP_EVERY_S[0] + 0.5 * REGRASP_S).1 == 0.0);
        assert!(at(REGRASP_EVERY_S[0] + 2.0 * REGRASP_S) == (0.0, 0.0));
    }

    #[test]
    fn the_rim_is_measured_and_turns_as_the_shader_turns_it() {
        let (hub, axis) = (Vec3::new(0.37, 0.84, 0.4), Quat::from_rotation_x(0.45) * Vec3::Z);
        let w = Wheel::measure(&torus(hub, axis, 0.175, 0.017), hub, axis).unwrap();
        for g in w.grips {
            assert!((g.radius - 0.175).abs() < 0.003 && (g.tube - 0.017).abs() < 0.001 && g.axial.abs() < 0.002, "{g:?}");
        }
        let (left, _) = w.grip_at(0, 0.0);
        let (right, _) = w.grip_at(1, 0.0);
        assert!(left.x > hub.x + 0.16 && right.x < hub.x - 0.16, "{left} {right}");
        // steering left (positive road angle) lifts the right hand
        assert!(w.grip_at(1, wheel_turn(0.34)).0.y > right.y + 0.1);
        let shader = include_str!("../../eo-render/src/agents_common.wgsl");
        assert!(shader.contains("-clamp(a.steer / 0.34, -1.0, 1.0) * select(1.16, ag_bones[row + 1u].w"));
    }
}
