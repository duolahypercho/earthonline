//! The driver's seat drawn up to the wheel, as a driver slides it: how far, from the car's own
//! wheel and seat back, once when its model is read. The cushion, back and head restraint (node
//! `Seat_FL` and what hangs on it) move; the rails and floor stay. A car whose seat is part of a
//! bigger mesh has no such node and keeps it.

use crate::vehicle_rig::Model;
use glam::Vec3;

/// From the middle of the rim back to the back of a seated driver's shoulder blades, hands at 9
/// and 3 and the arms eased, as measured on the person the game draws (m; wheel_grip.rs poses them,
/// tests/wheel_grip.rs holds the back to 3 cm of the seat back). Measure again for other bodies.
pub const BACK_TO_HUB_M: f32 = 0.77;
/// How far a seat with its own node also goes down: that person's eyes sit this much over the
/// profiles' eye point, and a tall driver lowers the seat (m).
pub const DROP_M: f32 = 0.06;
/// A real seat's travel back of the model's place for it (m).
pub const BACK_M: f32 = 0.14;
/// A real seat's travel forward of the model's place for it (m).
pub const TRAVEL_M: f32 = 0.20;
/// The band of the seat back read, over the seat's anchor, and its half width (m).
const BAND_M: (f32, f32) = (0.28, 0.38);
const HALF_M: f32 = 0.1;

/// Whether `node` of `model` is the driver's seat or hangs on it.
pub fn of_seat(model: &Model, node: usize) -> bool {
    under(model, node, "Seat_FL")
}

/// Whether `node` of `model` is the node called `name` or hangs on it.
fn under(model: &Model, mut node: usize, name: &str) -> bool {
    loop {
        if model.nodes[node].name == name {
            return true;
        }
        match model.nodes[node].parent {
            Some(parent) => node = parent,
            None => return false,
        }
    }
}

/// The middle of `points`' bounds and their upper corner.
fn mid(points: impl Iterator<Item = Vec3>) -> Option<(Vec3, Vec3)> {
    points.fold(None, |b: Option<(Vec3, Vec3)>, p| Some(b.map_or((p, p), |(lo, hi)| (lo.min(p), hi.max(p))))).map(|(lo, hi)| ((lo + hi) * 0.5, hi))
}

/// How the driver's seat of `model` moves from its place (m): down, and forward or back; nothing
/// where the file names no seat of its own or no wheel.
pub fn of(model: &Model) -> Vec3 {
    let Some(seat) = model.nodes.iter().position(|n| n.name == "Seat_FL") else { return Vec3::ZERO };
    let hub = mid(model.prims.iter()
        .filter(|p| ["SteeringWheel_Rim", "SteeringWheel_Hub", "SteeringWheel"].iter().any(|n| under(model, p.node, n)))
        .flat_map(|p| p.positions.iter().copied()));
    let Some((hub, _)) = hub else { return Vec3::ZERO };
    // the anchor as the cook takes it (vehicles.rs): the node's own place, else its mesh's top
    let mut anchor = model.nodes[seat].world.transform_point3(Vec3::ZERO);
    if anchor.length_squared() <= 1e-4 {
        let Some((middle, top)) = mid(model.prims.iter().filter(|p| p.node == seat).flat_map(|p| p.positions.iter().copied())) else { return Vec3::ZERO };
        anchor = Vec3::new(middle.x, top.y, middle.z);
    }
    let back = model.prims.iter().filter(|p| of_seat(model, p.node)).flat_map(|p| p.positions.iter())
        .filter(|p| (p.x - anchor.x).abs() < HALF_M && (BAND_M.0..BAND_M.1).contains(&(p.y - anchor.y)) && p.z < anchor.z)
        .map(|p| p.z)
        .fold(f32::MIN, f32::max);
    if back == f32::MIN {
        return Vec3::ZERO;
    }
    Vec3::new(0.0, -DROP_M, (hub.z - BACK_TO_HUB_M - back).clamp(-BACK_M, TRAVEL_M))
}
