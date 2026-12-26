//! Contact between authoritative vehicles integrated in different streaming worlds.
use super::{Vehicle, body::parts, chassis_round_cuboid};
use crate::CollisionWorld;
use glam::{DQuat, DVec3};
use rapier3d::{
    parry::query::{ContactManifold, DefaultQueryDispatcher, PersistentQueryDispatcher},
    prelude::*,
};

fn inverse_mass_at(body: &RigidBody, at: Vector, axis: Vector) -> f32 {
    let m = body.mass_properties();
    let arm = (at - body.center_of_mass()).cross(axis);
    axis.dot(m.effective_inv_mass * axis) + arm.dot(m.effective_world_inv_inertia * arm)
}

/// Where two chassis meet: the normal from `a` to `b`, the centre of the points, the gap and the
/// points' width. Of bodies with a cabin, the two parts nearest each other.
fn contact(
    pa: &Pose,
    sa: &dyn Shape,
    pb: &Pose,
    sb: &dyn Shape,
    reach: f32,
) -> Option<(Vector, Vector, f32, f32)> {
    let (a, b) = (parts(sa), parts(sb));
    let at = |car: &Pose, part: Option<Pose>| part.map_or(*car, |p| *car * p);
    let pairs = a.iter().flat_map(|a| b.iter().map(move |b| (a, b)));
    pairs.filter_map(|(a, b)| part_contact(&at(pa, a.0), a.1, &at(pb, b.0), b.1, reach)).min_by(|x, y| x.2.total_cmp(&y.2))
}

/// The points where two chassis are nearer each other than `reach`, on each of them, with their
/// gaps, and the normal from `a` to `b`. Of bodies with a cabin, the two parts nearest each other.
#[allow(clippy::type_complexity)]
pub(crate) fn touches(pa: &Pose, sa: &dyn Shape, pb: &Pose, sb: &dyn Shape, reach: f32) -> Option<(Vector, Vec<(Vector, Vector, f32)>)> {
    let (a, b) = (parts(sa), parts(sb));
    let at = |car: &Pose, part: Option<Pose>| part.map_or(*car, |p| *car * p);
    let pairs = a.iter().flat_map(|a| b.iter().map(move |b| (a, b)));
    let gap = |t: &(Vector, Vec<(Vector, Vector, f32)>)| t.1.iter().map(|p| p.2).fold(f32::INFINITY, f32::min);
    pairs.filter_map(|(a, b)| part_touches(&at(pa, a.0), a.1, &at(pb, b.0), b.1, reach)).min_by(|x, y| gap(x).total_cmp(&gap(y)))
}

#[allow(clippy::type_complexity)]
fn part_touches(pa: &Pose, sa: &dyn Shape, pb: &Pose, sb: &dyn Shape, reach: f32) -> Option<(Vector, Vec<(Vector, Vector, f32)>)> {
    let mut contacts = ContactManifold::<(), ()>::new();
    DefaultQueryDispatcher
        .contact_manifold_convex_convex(&pa.inv_mul(pb), sa, sb, None, None, reach, &mut contacts)
        .ok()?;
    let near: Vec<_> = contacts.points.iter().filter(|c| c.dist <= reach).map(|c| (*pa * c.local_p1, *pb * c.local_p2, c.dist)).collect();
    (!near.is_empty()).then(|| (pa.rotation * contacts.local_n1, near))
}

fn part_contact(
    pa: &Pose,
    sa: &dyn Shape,
    pb: &Pose,
    sb: &dyn Shape,
    reach: f32,
) -> Option<(Vector, Vector, f32, f32)> {
    let (normal, near) = part_touches(pa, sa, pb, sb, reach)?;
    let mut pts = Vec::with_capacity(near.len());
    let mut gap = f32::INFINITY;
    for (p1, p2, dist) in near {
        let pt = (p1 + p2) * 0.5;
        gap = gap.min(dist);
        if pts.iter().all(|q: &Vector| (*q - pt).length_squared() > 1e-6) {
            pts.push(pt);
        }
    }
    let at = pts.iter().copied().fold(Vector::ZERO, |a, b| a + b) / pts.len() as f32;
    // The points' spread along the level line across the normal (the engaged width).
    let across = normal.cross(Vector::Y).try_normalize().unwrap_or(Vector::X);
    let (lo, hi) = pts.iter().fold((f32::INFINITY, f32::NEG_INFINITY), |(lo, hi), p| (lo.min(p.dot(across)), hi.max(p.dot(across))));
    Some((normal, at, gap, (hi - lo).max(0.0)))
}

/// Test the scripted body against a real chassis before spending a dynamic body on it.
pub(crate) fn approaching_traffic(
    car: &Vehicle,
    world: &CollisionWorld,
    centre: DVec3,
    rotation: DQuat,
    half: DVec3,
    velocity: DVec3,
) -> bool {
    let collider = &world.physics.colliders[car.collider];
    let body = &world.physics.bodies[car.body];
    let dt = crate::tuning::FIXED_STEP_S as f32;
    let velocity = Vector::from_array(velocity.as_vec3().to_array());
    let pose = Pose::from_parts(
        Vector::from_array(centre.as_vec3().to_array()),
        Rotation::from_array(rotation.as_quat().to_array()),
    );
    let bounds = chassis_round_cuboid(half);
    let reach = (body.linvel() - velocity).length() * dt + 0.004;
    contact(collider.position(), collider.shape(), &pose, &bounds, reach).is_some_and(|(normal, at, gap, _)| {
        let closing = (body.velocity_at_point(at) - velocity).dot(normal);
        closing > 0.01 && closing * dt >= gap
    })
}

/// Apply one pair of equal and opposite impulses about the centre of the
/// overlapping bumper/side faces. Isolated server worlds keep their own road
/// colliders and continue to integrate on the same fixed step.
pub fn resolve_peer_contact(
    a: &Vehicle,
    wa: &mut CollisionWorld,
    b: &Vehicle,
    wb: &mut CollisionWorld,
) -> bool {
    resolve_peer_contact_hit(a, wa, b, wb).is_some()
}

/// The impulse `resolve_peer_contact_hit` applied (the crash record's measure of it).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PeerHit {
    /// The contact's centre, world.
    pub at: Vector,
    /// From `a` to `b`: `a` is pushed along -normal, `b` along +normal.
    pub normal: Vector,
    /// The normal impulse, N s.
    pub magnitude: f32,
    /// The closing speed along the normal before it, m/s.
    pub closing: f32,
    /// The pair's inverse effective mass along the normal at `at`, 1/kg.
    pub normal_mass: f32,
    /// The contact points' spread across the normal, m.
    pub width_m: f32,
}

impl PeerHit {
    /// The kinetic energy the normal impulse took from the pair, J:
    /// `P u - k P^2 / 2` (`(1 - e^2) u^2 / 2k` for this one impulse).
    pub fn energy_j(&self) -> f64 {
        let (p, u, k) = (f64::from(self.magnitude), f64::from(self.closing), f64::from(self.normal_mass));
        (p * u - 0.5 * k * p * p).max(0.0)
    }
}

/// The faces' friction with `magnitude` N s along `normal` at `at`: the impulse on `a`, its
/// opposite on `b`.
pub(crate) fn rub([ca, cb]: [&Collider; 2], [ba, bb]: [&RigidBody; 2], at: Vector, normal: Vector, magnitude: f32) -> Vector {
    let relative = bb.velocity_at_point(at) - ba.velocity_at_point(at);
    let closing = -relative.dot(normal);
    let tangent = (relative + normal * closing).normalize_or_zero();
    let tangent_mass = inverse_mass_at(ba, at, tangent) + inverse_mass_at(bb, at, tangent);
    let friction = if tangent_mass > 0.0 {
        (relative.dot(tangent) / tangent_mass)
            .min(magnitude * (ca.friction() * cb.friction()).sqrt())
    } else {
        0.0
    };
    tangent * friction
}

/// `resolve_peer_contact`, returning the impulse it applied.
pub fn resolve_peer_contact_hit(
    a: &Vehicle,
    wa: &mut CollisionWorld,
    b: &Vehicle,
    wb: &mut CollisionWorld,
) -> Option<PeerHit> {
    let (ca, cb) = (
        &wa.physics.colliders[a.collider],
        &wb.physics.colliders[b.collider],
    );
    let (ba, bb) = (
        &mut wa.physics.bodies[a.body],
        &mut wb.physics.bodies[b.body],
    );
    if !ba.is_enabled() || !bb.is_enabled() {
        return None;
    }
    let dt = crate::tuning::FIXED_STEP_S as f32;
    let approach = (ba.linvel() - bb.linvel()).length() * dt + 0.004;
    let (normal, at, gap, width_m) = contact(ca.position(), ca.shape(), cb.position(), cb.shape(), approach)?;
    let relative = bb.velocity_at_point(at) - ba.velocity_at_point(at);
    let closing = -relative.dot(normal);
    // A resting overlap at a shared spawn cannot create kinetic energy.
    if closing <= 0.01 || closing * dt < gap {
        return None;
    }
    let normal_mass = inverse_mass_at(ba, at, normal) + inverse_mass_at(bb, at, normal);
    if normal_mass <= 0.0 {
        return None;
    }
    let magnitude = (1.0 + ca.restitution().min(cb.restitution())) * closing / normal_mass;
    let impulse = normal * magnitude - rub([ca, cb], [&*ba, &*bb], at, normal, magnitude);
    ba.apply_impulse_at_point(-impulse, at, true);
    bb.apply_impulse_at_point(impulse, at, true);
    Some(PeerHit { at, normal, magnitude, closing, normal_mass, width_m })
}
