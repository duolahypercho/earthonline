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
/// Rear extent of the seated head from the wheel centre, including its
/// movement over the measured range of rim heights and angles (m).
const HEAD_TO_HUB_M: f32 = 0.797;
/// How far a seat with its own node also goes down: that person's eyes sit this much over the
/// profiles' eye point, and a tall driver lowers the seat (m).
pub const DROP_M: f32 = 0.06;
/// How far back of the model's place for it a seat may go (m): the luxury sedan's stands 31 cm
/// ahead of where its wheel asks it, though the space behind is free. A van's bulkhead is not
/// minded yet: its seat goes 10 cm into it (tests/wheel_grip.rs).
pub const BACK_M: f32 = 0.36;
/// A real seat's travel forward of the model's place for it (m).
pub const TRAVEL_M: f32 = 0.20;
/// The band of the seat back read, over the seat's anchor, and its half width (m).
const BAND_M: (f32, f32) = (0.28, 0.38);
const HALF_M: f32 = 0.1;

/// Where a seated driver's shoes stand from the seat's place: aside (left, right) and ahead, and
/// how far down their soles are, as `occupants.rs` plants them (m). It is a saloon car's floor.
pub const SHOES_M: [[f32; 2]; 2] = [[0.12, 0.65], [-0.12, 0.78]];
pub const SOLE_M: f32 = 0.16;
/// A floor this near the soles is under them; one is looked for this far over them and this far down (m).
const LEVEL_M: f32 = 0.015;
const FLOOR_M: (f32, f32) = (0.03, 0.35);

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

/// The driver's seat's place as the cook takes it (vehicles.rs): the node's own, else its mesh's top.
fn anchor(model: &Model) -> Option<Vec3> {
    let seat = model.nodes.iter().position(|n| n.name == "Seat_FL")?;
    let own = model.nodes[seat].world.transform_point3(Vec3::ZERO);
    if own.length_squared() > 1e-4 {
        return Some(own);
    }
    let (middle, top) = mid(model.prims.iter().filter(|p| p.node == seat).flat_map(|p| p.positions.iter().copied()))?;
    Some(Vec3::new(middle.x, top.y, middle.z))
}

/// The height of `model`'s floor under the driver's shoes, the seat moved by `slide` (m): the
/// higher of the first surfaces under the two (one may be past the floor's end).
pub fn floor(model: &Model, slide: Vec3) -> Option<f32> {
    let seat = anchor(model)? + slide;
    let under_shoe = |[aside, ahead]: [f32; 2]| {
        let (x, z) = (seat.x + aside, seat.z + ahead);
        model.prims.iter().filter(|p| !of_seat(model, p.node))
            .flat_map(|p| p.indices.chunks_exact(3).map(|t| [0, 1, 2].map(|k| p.positions[t[k] as usize])))
            .filter_map(|[a, b, c]| {
                let d = (b.z - c.z) * (a.x - c.x) + (c.x - b.x) * (a.z - c.z);
                let u = ((b.z - c.z) * (x - c.x) + (c.x - b.x) * (z - c.z)) / d;
                let v = ((c.z - a.z) * (x - c.x) + (a.x - c.x) * (z - c.z)) / d;
                (d.abs() > 1e-12 && u >= 0.0 && v >= 0.0 && u + v <= 1.0).then(|| u * a.y + v * b.y + (1.0 - u - v) * c.y)
            })
            .filter(|&y| y < seat.y - SOLE_M + FLOOR_M.0)
            .fold(None, |top: Option<f32>, y| Some(top.map_or(y, |t| t.max(y))))
    };
    let [left, right] = SHOES_M.map(under_shoe);
    left.into_iter().chain(right).reduce(f32::max)
}

/// How far under the planted shoes `model`'s floor lies (m; less than 0: over their soles): a
/// van's driver sits high over it.
pub fn floor_drop(model: &Model, slide: Vec3) -> f32 {
    let Some((seat, floor)) = anchor(model).zip(floor(model, slide)) else { return 0.0 };
    let drop = seat.y + slide.y - SOLE_M - floor;
    if drop.abs() > LEVEL_M && drop < FLOOR_M.1 { drop } else { 0.0 }
}

/// How the driver's seat of `model` moves from its place (m): down, and forward or back; nothing
/// where the file names no seat of its own or no wheel.
pub fn of(model: &Model) -> Vec3 {
    let hub = mid(model.prims.iter()
        .filter(|p| ["SteeringWheel_Rim", "SteeringWheel_Hub", "SteeringWheel"].iter().any(|n| under(model, p.node, n)))
        .flat_map(|p| p.positions.iter().copied()));
    let Some((hub, _)) = hub else { return Vec3::ZERO };
    let Some(anchor) = anchor(model) else { return Vec3::ZERO };
    let back = model.prims.iter().filter(|p| of_seat(model, p.node)).flat_map(|p| p.positions.iter())
        .filter(|p| (p.x - anchor.x).abs() < HALF_M && (BAND_M.0..BAND_M.1).contains(&(p.y - anchor.y)) && p.z < anchor.z)
        .map(|p| p.z)
        .fold(f32::MIN, f32::max);
    if back == f32::MIN {
        return Vec3::ZERO;
    }
    let restraint = model.prims.iter().filter(|p| of_seat(model, p.node)).flat_map(|p| p.positions.iter())
        .filter(|p| (p.x - anchor.x).abs() < HALF_M && (0.55..0.80).contains(&(p.y - anchor.y)))
        .map(|p| p.z)
        .fold(f32::MIN, f32::max);
    let shoulder_limit = hub.z - BACK_TO_HUB_M - back;
    let head_limit = hub.z - HEAD_TO_HUB_M - restraint;
    Vec3::new(0.0, -DROP_M, shoulder_limit.min(head_limit).clamp(-BACK_M, TRAVEL_M))
}
