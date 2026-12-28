//! Vehicle poses shared by the street avatars. The full-body transfer is baked once per
//! skeleton. Its first frame is relative to the feet, its seated end to the cushion.
mod car_entry;
pub mod climb;
pub mod door_clear;
pub mod openings;
pub mod transfer_pose;
pub use car_entry::sill_offset;
use crate::library::Library;
use crate::pose_edit::{self, Side};
use crate::rocketbox::{BipSkeleton, Pose};
use crate::GpuAgent;
use glam::{Quat, Vec3};

const ENTRY_END: u32 = 24;
const HELM: u32 = 25;
const FISHING_HELM: u32 = HELM + 1;
const SADDLE: u32 = FISHING_HELM + 1;
pub(crate) const PEDAL: u32 = SADDLE + 1;
const MOUNT_LEFT: u32 = PEDAL + crate::bicycle_pedaling::STEPS + 1;
const MOUNT_RIGHT: u32 = MOUNT_LEFT + crate::bicycle_pedaling::MOUNT_STEPS + 1;
const CLIMB: u32 = MOUNT_RIGHT + crate::bicycle_pedaling::MOUNT_STEPS + 1;
const CLIMB_STEPS: u32 = 20;
const HIGH_ENTRY: u32 = CLIMB + CLIMB_STEPS + 1;
const REACH_STEPS: u32 = 10;
const TAKE_HELM: u32 = HIGH_ENTRY + ENTRY_END + 1;
const TAKE_FISHING_HELM: u32 = TAKE_HELM + REACH_STEPS + 1;
const TAKE_SADDLE: u32 = TAKE_FISHING_HELM + REACH_STEPS + 1;
const TAKE_COCKPIT: u32 = TAKE_SADDLE + REACH_STEPS + 1;
const STEERING: u32 = TAKE_COCKPIT + REACH_STEPS + 1;
const STEERING_STEPS: u32 = 12;
pub(crate) const FRAMES: u32 = STEERING + STEERING_STEPS + 2;
/// Stand behind the exterior handle, beyond the arc swept by the opening door.
pub const HANDLE_STANDOFF: f32 = 0.46;
pub const HANDLE_SETBACK: f32 = 0.31;
pub const DRIVER_RADIUS_M: f32 = 32.0;
pub const MAX_NPC_DRIVERS: usize = 8;
/// A person in an enclosed car. The GPU uses one frozen palette frame, a cheaper mesh and no shadow lists.
pub const CABIN_CLIP: u32 = 0x103;

#[derive(Clone, Copy, Debug)]
pub enum Posture {
    Entry(f32),
    HighEntry(f32),
    TakeHelm { fishing: bool, progress: f32 },
    TakeSaddle(f32),
    TakeCockpit(f32),
    Steering(f32),
    Helm { fishing: bool },
    Climb(f32),
    Saddle,
    Pedal(f32),
    MountBicycle { progress: f32, side: f32 },
}

pub fn smooth(a: f32, b: f32, x: f32) -> f32 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Shift from the supporting foot to the saddle after reaching for the near grip.
pub fn bicycle_mount_shift(t: f32) -> f32 { smooth(0.085, 0.91, t) }

/// Fraction of the way from the sill to the cushion, also used to lower the pelvis.
pub fn settling(t: f32) -> f32 { smooth(0.32, 0.74, t) }

/// The one way in through a front door (run backwards, the way out), for the clip, the player, the
/// street's drivers and a pull-out: from the mark outside to the middle of the doorway, ahead of
/// the B-pillar and beside the front half of the seat, turning the back to the seat; then the hips
/// in and back; the legs last (car_entry.rs). `station`, `seat`: the car's frame, +x its left,
/// +z its nose; `side`: +1 the left door; `unit`: their length of a metre. The body's root there,
/// and its turn about up (0 faces the nose).
pub fn entry_path(station: Vec3, seat: Vec3, side: f32, unit: f32, t: f32) -> (Vec3, f32) {
    // in the V between the body and the open door: forward along it, then in (+z is the nose)
    let doorway = Vec3::new(seat.x + side * 0.55 * unit, station.y, seat.z + 0.34 * unit);
    let ahead = Vec3::new(station.x, station.y, doorway.z);
    let way = station.lerp(ahead, smooth(0.21, 0.43, t)).lerp(doorway, smooth(0.29, 0.42, t)).lerp(seat, smooth(0.40, 0.74, t));
    let sit = settling(t);
    let at = Vec3::new(way.x, station.y + (seat.y - station.y) * sit, way.z) + sill_offset(sit) * unit;
    let quarter = side * std::f32::consts::FRAC_PI_2;
    // facing the door, round past the nose to the back to the seat, then to the wheel
    let yaw = -quarter + 2.0 * quarter * smooth(0.18, 0.40, t) - quarter * smooth(0.55, 0.82, t)
        // one shoulder first past the door, as people turn sideways in a narrow gap
        + side * 0.96 * smooth(0.12, 0.22, t) * (1.0 - smooth(0.38, 0.52, t));
    (at, yaw)
}

pub fn door_fraction(t: f32) -> f32 {
    smooth(0.12, 0.37, t) * (1.0 - smooth(0.79, 0.975, t))
}

impl Posture {
    pub fn car_entry(t: f32, seat_height: f32) -> Self {
        if seat_height > 0.76 { Self::HighEntry(t) } else { Self::Entry(t) }
    }

    /// How far inside a car someone getting in or out is, for the cabin's light on them (eo-render
    /// agents_draw.wgsl `ag_within`). Under 1: from 1 up `steer` is a walk's blend.
    pub fn within(self) -> f32 {
        match self {
            Self::Entry(t) | Self::HighEntry(t) => 0.999 * settling(t),
            _ => 0.0,
        }
    }

    pub fn apply(self, lib: &Library, person: &mut GpuAgent) -> bool {
        let count = lib.meta.clip_frames[3];
        if !lib.meta.vehicle_poses || count < FRAMES { return false; }
        let frame = match self {
            Self::Entry(t) => t.clamp(0.0, 1.0) * ENTRY_END as f32,
            Self::HighEntry(t) => HIGH_ENTRY as f32 + t.clamp(0.0, 1.0) * ENTRY_END as f32,
            Self::TakeHelm { fishing, progress } => (if fishing { TAKE_FISHING_HELM } else { TAKE_HELM }) as f32
                + progress.clamp(0.0, 1.0) * REACH_STEPS as f32,
            Self::TakeSaddle(t) => TAKE_SADDLE as f32 + t.clamp(0.0, 1.0) * REACH_STEPS as f32,
            Self::Helm { fishing } => (if fishing { FISHING_HELM } else { HELM }) as f32,
            Self::TakeCockpit(t) => TAKE_COCKPIT as f32 + t.clamp(0.0, 1.0) * REACH_STEPS as f32,
            Self::Steering(t) => STEERING as f32 + (t.clamp(-1.0, 1.0) + 1.0) * (STEERING_STEPS as f32 * 0.5),
            Self::Saddle => SADDLE as f32,
            Self::Climb(t) => CLIMB as f32 + t.clamp(0.0, 1.0) * CLIMB_STEPS as f32,
            Self::Pedal(phase) => PEDAL as f32 + phase.rem_euclid(1.0) * crate::bicycle_pedaling::STEPS as f32,
            Self::MountBicycle { progress, side } => (if side >= 0.0 { MOUNT_LEFT } else { MOUNT_RIGHT }) as f32
                + progress.clamp(0.0, 1.0) * crate::bicycle_pedaling::MOUNT_STEPS as f32,
        };
        person.speed = 0.0;
        person.steer = self.within();
        person.clip = 3;
        person.clip_phase = ((count - FRAMES) as f32 + frame) / count as f32;
        true
    }
}

/// A frozen seated instance uses the driver's usual mesh, atlas and baked joint palette.
pub fn seated(lib: &Library, car: &GpuAgent, model: u32, scale: f32) -> Option<GpuAgent> {
    // where the seat is drawn: its anchor and the slide to the wheel
    let seat = Vec3::from_array(lib.meta.driver_cabins.get(&car.model)?.seat) + Vec3::from(lib.meta.seat_slides.get(&car.model).copied().unwrap_or_default());
    let at = Vec3::from_array(car.pos) + Quat::from_array(car.rot) * (seat * car.scale);
    let mut person = GpuAgent { pos: at.to_array(), model, rot: car.rot, scale, color: u32::MAX, ..Default::default() };
    let phase = 1.0 - 0.22 * car.clip_phase.clamp(0.0, 1.0);
    let pose = if phase >= 0.999 && car.steer.abs() > 0.006 {
        // Road wheel angle feeds the driver's limited 9-and-3 grip through the turn.
        Posture::Steering(car.steer / 0.34)
    } else { Posture::car_entry(phase, seat.y) };
    pose.apply(lib, &mut person).then_some(person)
}

fn hands(sk: &BipSkeleton, pose: &mut Pose, width: f32, height: f32, forward: f32) {
    let (p, q) = pose;
    let pelvis = p[0];
    for (side, x) in [(Side::Left, width), (Side::Right, -width)] {
        let at = pelvis + Vec3::new(x, height, forward);
        pose_edit::reach(sk, p, q, side, at, Vec3::new(x.signum() * 0.5, -0.8, 0.0));
    }
}

/// Wheel centres relative to each helmsman's mark in the Blender layout, with the
/// wrists behind the upper rim so the fingers wrap over it.
fn helm(sk: &BipSkeleton, standing: &Pose, centre: Vec3, grip: Vec3) -> Pose {
    let mut pose = standing.clone();
    for joint in &mut pose.0 { *joint += Vec3::new(centre.x, 0.0, 0.15); }
    let wrist = |side| centre + Vec3::new(side * grip.x, grip.y, grip.z);
    let spine = pose_edit::joint("Bip01 Spine");
    let pivot = pose.0[spine];
    let sides = [(Side::Left, 1.0), (Side::Right, -1.0)];
    let lean = (0..=28).map(|n| n as f32 * 0.035).find(|&angle| sides.iter().all(|&(side, sign)| {
        let arm = pose.0[side.j("UpperArm")];
        let elbow = pose.0[side.j("Forearm")];
        let length = arm.distance(elbow) + elbow.distance(pose.0[side.j("Hand")]);
        (pivot + Quat::from_rotation_x(angle) * (arm - pivot)).distance(wrist(sign)) <= length * 0.94
    })).unwrap_or(0.98);
    pose_edit::rotate(sk, &mut pose.0, &mut pose.1, spine, pivot, Quat::from_rotation_x(lean));
    let neck = pose_edit::joint("Bip01 Neck");
    let at = pose.0[neck];
    pose_edit::rotate(sk, &mut pose.0, &mut pose.1, neck, at, Quat::from_rotation_x(-0.75 * lean));
    for (side, sign) in sides {
        pose_edit::reach(sk, &mut pose.0, &mut pose.1, side, wrist(sign), Vec3::new(sign * 0.5, -0.8, 0.0));
        pose_edit::orient_hand(sk, &mut pose.0, &mut pose.1, side, Vec3::Z, -Vec3::Y);
        for finger in 1..5 { pose_edit::curl(sk, &mut pose.0, &mut pose.1, side, finger, [42.0, 52.0, 30.0]); }
    }
    pose
}

/// A seated car driver's pelvis joint over the seat anchor, m.
pub const CAR_HIP_M: f32 = 0.025;

pub(crate) fn bake(sk: &BipSkeleton, mut standing: Pose, mut seated: Pose) -> Vec<Pose> {
    let feet_center = standing.0[0] * Vec3::new(1.0, 0.0, 1.0);
    for p in &mut standing.0 { *p -= feet_center; }
    // The ischial contact lies below the pelvis joint.
    let cushion = seated.0[0] - Vec3::Y * 0.11;
    for p in &mut seated.0 { *p -= cushion; }
    hands(sk, &mut seated, 0.15, 0.37, 0.37);
    let cycling = crate::bicycle_pedaling::bake(sk, &seated);
    let mut saddle = seated.clone();
    hands(sk, &mut saddle, 0.32, 0.23, 0.51);
    for (side, sign) in [(Side::Left, 1.0), (Side::Right, -1.0)] {
        let i = side.j("Thigh");
        let hip = saddle.0[i];
        pose_edit::rotate(sk, &mut saddle.0, &mut saddle.1, i, hip, Quat::from_rotation_y(sign * 0.28));
    }
    // A car's seat anchor lies some 6 cm over the pressed cushion (measured on the sedan's and the
    // van's seat meshes), so the pelvis joint sits at the anchor, not 11 cm over it: the driver's
    // eyes then come to the cockpit's eye. Cycles and boats keep the pose taken above.
    for p in &mut seated.0 { p.y -= 0.11 - CAR_HIP_M; }
    // Recline against the seat back and plant each shoe in the front footwell.
    // The chair source has its ankles straight below the knees.
    let spine = pose_edit::joint("Bip01 Spine");
    let hip = seated.0[0];
    let head = pose_edit::joint("Bip01 Head");
    let crown = seated.0[head] + seated.1[head] * sk.rot[head].inverse() * (Vec3::Y * 0.245);
    let recline = (0..=22).map(|n| 0.22 + n as f32 * 0.025).find(|&a| {
        (hip + Quat::from_rotation_x(-a) * (crown - hip)).y <= 0.875 - (0.11 - CAR_HIP_M)
    }).unwrap_or(0.77);
    pose_edit::rotate(sk, &mut seated.0, &mut seated.1, spine, hip, Quat::from_rotation_x(-recline));
    let neck = pose_edit::joint("Bip01 Neck");
    let at = seated.0[neck];
    pose_edit::rotate(sk, &mut seated.0, &mut seated.1, neck, at, Quat::from_rotation_x(0.85 * recline)); // the head upright, off the restraint behind it
    // Reaching the wheel also rolls the shoulders forwards from the backrest.
    for (side, sign) in [(Side::Left, 1.0), (Side::Right, -1.0)] {
        let shoulder = side.j("Clavicle");
        let at = seated.0[shoulder];
        pose_edit::rotate(sk, &mut seated.0, &mut seated.1, shoulder, at, Quat::from_rotation_y(-sign * 0.86));
    }
    hands(sk, &mut seated, 0.15, 0.37, 0.34);
    for (side, sign, [aside, ahead]) in [(Side::Left, 1.0, crate::seat_slide::SHOES_M[0]), (Side::Right, -1.0, crate::seat_slide::SHOES_M[1])] {
        pose_edit::plant_shoe(sk, &mut seated, side, Vec3::new(aside, -crate::seat_slide::SOLE_M, ahead), sign);
        pose_edit::plant_shoe(sk, &mut saddle, side, Vec3::new(sign * 0.265, -0.32, 0.24), sign);
    }
    let mut frames = Vec::with_capacity(FRAMES as usize);
    let entry = |high| (0..=ENTRY_END).map(|index| car_entry::pose(sk, &standing, &seated, high, index as f32 / ENTRY_END as f32)).collect::<Vec<_>>();
    frames.extend(entry(false));
    let left = crate::bicycle_pedaling::mount(sk, &standing, &cycling[0], 1.0);
    let right = crate::bicycle_pedaling::mount(sk, &standing, &cycling[0], -1.0);
    let small_rim = Vec3::new(0.145, 0.085, -0.065);
    let yacht = helm(sk, &standing, Vec3::new(-0.04, 0.845, 0.590), small_rim);
    let fishing = helm(sk, &standing, Vec3::new(0.0, 1.015, 0.537), small_rim);
    let cockpit = helm(sk, &standing, Vec3::new(0.0, 0.842, 0.540), Vec3::new(0.34, 0.35, -0.065));
    frames.extend([yacht.clone(), fishing.clone(), saddle.clone()]);
    frames.extend(cycling);
    frames.extend(left);
    frames.extend(right);
    frames.extend((0..=CLIMB_STEPS).map(|i| climb::pose(sk, &standing, i as f32 / CLIMB_STEPS as f32)));
    frames.extend(entry(true));
    for end in [&yacht, &fishing, &saddle, &cockpit] {
        for index in 0..=REACH_STEPS {
            let t = smooth(0.0, 1.0, index as f32 / REACH_STEPS as f32);
            frames.push(pose_edit::blend(sk, &standing, end, t));
        }
    }
    let hub = (seated.0[Side::Left.j("Hand")] + seated.0[Side::Right.j("Hand")]) * 0.5;
    for index in 0..=STEERING_STEPS {
        let t = 2.0 * index as f32 / STEERING_STEPS as f32 - 1.0;
        let turn = Quat::from_axis_angle(Vec3::new(0.0, -0.32, 0.95).normalize(), -t * 1.16);
        let mut pose = seated.clone();
        for (side, sign) in [(Side::Left, 1.0), (Side::Right, -1.0)] {
            let wrist = side.j("Hand");
            let target = hub + turn * (seated.0[wrist] - hub);
            pose_edit::reach(sk, &mut pose.0, &mut pose.1, side, target, Vec3::new(sign * 0.5, -0.8, 0.0));
        }
        frames.push(pose);
    }
    frames.push(frames.last().unwrap().clone());
    frames
}
