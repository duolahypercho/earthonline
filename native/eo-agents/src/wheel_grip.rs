//! The seated driver's hands on the body's own steering wheel: the rim is measured from the
//! cooked wheel's vertices, the hands sit at about 9 and 3 o'clock, close round the rim and
//! turn with it (the same turn `agents_common.wgsl` gives the wheel), and the arms reach by IK.

use crate::library::Library;
use crate::pose_pool::{self as pp, BipPose};
use crate::{GpuAgent, NO_MESH};
use glam::{Quat, Vec3};

/// The wheel's turn at full road-wheel lock, as `agents_common.wgsl` draws it (rad).
pub const WHEEL_LOCK_RAD: f32 = 1.16;
pub const ROAD_LOCK_RAD: f32 = 0.34;
/// The hands sit this far above 9 and 3 o'clock (rad): the usual "9 and 3" grip rides a little high.
const GRIP_ABOVE_RAD: f32 = 0.2;
/// The palm's joints to its skin, and a finger joint to its skin (m), as the player body's mesh
/// measures them against the rim (tests/wheel_grip.rs).
pub const PALM_HALF_M: f32 = 0.025;
const FINGER_HALF_M: f32 = 0.012;
/// Where the rim lies along wrist to middle knuckle.
const PALM_ALONG: f32 = 0.75;
/// A hand follows a rim of this radius (m) all the way round; on a larger wheel it slides and
/// follows only in proportion, as a driver of a big wheel lets it.
const FOLLOWS_RADIUS_M: f32 = 0.19;
/// The shoulder may reach this share of the arm before the back leans to help.
const REACH_SHARE: f32 = 0.95;

/// The turn of the drawn wheel about its axis for a road wheel angle (rad).
pub fn wheel_turn(steer: f32) -> f32 {
    -(steer / ROAD_LOCK_RAD).clamp(-1.0, 1.0) * WHEEL_LOCK_RAD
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

/// Turn each joint of a finger toward the rim until the next joint touches it.
fn close_finger(pose: &mut BipPose, wheel: &Wheel, side: usize, base: usize, limits: [f32; 3]) {
    let touch = wheel.grips[side].tube + FINGER_HALF_M;
    for (i, max) in limits.into_iter().enumerate() {
        let joint = base + i;
        let step = 3.0_f32.to_radians();
        let mut opening = None;
        for _ in 0..(max / 3.0) as usize {
            let at = pose.pos[joint];
            let next = if i < 2 { pose.pos[joint + 1] } else { at + (at - pose.pos[joint - 1]) * 0.9 };
            let near = wheel.nearest(side, next);
            // a joint that starts inside the rim opens off it, one outside closes onto it
            let open = *opening.get_or_insert(next.distance(near) < touch);
            if open == (next.distance(near) >= touch) {
                break;
            }
            let axis = (next - at).cross(near - at).normalize_or_zero();
            if axis == Vec3::ZERO {
                break;
            }
            pose.rotate_subtree(joint, Quat::from_axis_angle(axis, if open { -step } else { step }));
        }
    }
}

/// Put both hands of the seated `pose` on the wheel turned by `turn`. `wheel` is in the pose's
/// space, `bind` the pose's own skeleton at rest.
pub fn grip(pose: &mut BipPose, bind: &[[f32; 3]], wheel: &Wheel, turn: f32) -> [Hand; 2] {
    let arms = [
        (pp::J_L_UARM, pp::J_L_FARM, pp::J_L_HAND, pp::J_L_FINGER2, pp::J_L_FINGER0, 1.0_f32),
        (pp::J_R_UARM, pp::J_R_FARM, pp::J_R_HAND, pp::J_R_FINGER2, pp::J_R_FINGER0, -1.0),
    ];
    // fingers away from the driver and a little up (the forearm comes from below), palm to the hub
    let place = |side: usize, turn: f32| {
        let (centre, out) = wheel.grip_at(side, turn);
        let mut fingers = (wheel.axis + Vec3::Y * 0.3).normalize();
        // a bus's near-flat wheel: the fingers still reach forward, not down
        fingers.y = fingers.y.max(-0.1);
        let fingers = fingers.normalize();
        let palm = (-out - fingers * (-out).dot(fingers)).normalize_or(Vec3::NEG_X);
        let hand = arms[side].2;
        let length = Vec3::from(bind[arms[side].3]).distance(Vec3::from(bind[hand]));
        let wrist = centre - palm * (wheel.grips[side].tube + PALM_HALF_M) - fingers * (length * PALM_ALONG);
        (fingers, palm, wrist, length)
    };
    let frames = [0, 1].map(|side| place(side, turn));
    // lean the back to the wheel only as far as the farther hand needs
    let short = |pose: &BipPose| arms.iter().zip(&frames).any(|(arm, f)| {
        let reach = pose.pos[arm.0].distance(pose.pos[arm.1]) + pose.pos[arm.1].distance(pose.pos[arm.2]);
        pose.pos[arm.0].distance(f.2) > reach * REACH_SHARE
    });
    // as a driver does: the seat drawn up first, then the back off the backrest, then the seat again
    for (slide, lean, steps) in [(0.01, 0.0, 12), (0.0, 0.025, 16), (0.01, 0.0, 14)] {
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
        (0..=8).map(|k| place(side, turn * (1.0 - k as f32 * 0.1)))
            .find(|f| pose.pos[upper].distance(f.2) > reach * 0.32)
            .unwrap_or_else(|| place(side, 0.0))
    });
    let mut out = [Hand { wrist: Vec3::ZERO, palm: Vec3::ZERO }; 2];
    for side in 0..2 {
        let (upper, fore, hand, middle, thumb, sign) = arms[side];
        let (fingers, palm, wrist, length) = frames[side];
        // elbows down and out, clear of the lap
        pp::solve_two_bone_ik(pose, upper, fore, hand, wrist, Vec3::new(sign * 0.45, -0.85, -0.25));
        pp::reset_fingers_to_bind(pose, Some(bind), side == 1);
        pp::orient_hand_frame(pose, side == 1, fingers, palm);
        for finger in 0..4 {
            close_finger(pose, wheel, side, middle - 3 + finger * 3, [75.0, 90.0, 65.0]);
        }
        close_finger(pose, wheel, side, thumb, [45.0, 60.0, 60.0]);
        let at = pose.pos[hand];
        let along = (pose.pos[middle] - at).normalize_or(fingers);
        let face = (palm - along * palm.dot(along)).normalize_or(palm);
        out[side] = Hand { wrist: at, palm: at + along * (length * PALM_ALONG) + face * PALM_HALF_M };
    }
    out
}

/// The player's own seated body over `car`, posed live: rows for the live palette, and `person`
/// turned into the live rig's model. False (and `person` untouched) when this car or body has
/// nothing to hold or no live palette.
pub fn hold(lib: &Library, car: &GpuAgent, person: &mut GpuAgent, rows: &mut Vec<[f32; 4]>) -> bool {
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
    let wheel = wheel.in_space(Vec3::from(cabin.seat), car.scale / person.scale);
    grip(&mut pose, bind, &wheel, wheel_turn(car.steer));
    rows.clear();
    crate::hero_locomotion::write_skin_rows_exact(&pose, bind, joints, rows);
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
        assert!(shader.contains("-clamp(a.steer / 0.34, -1.0, 1.0) * 1.16"));
    }
}
