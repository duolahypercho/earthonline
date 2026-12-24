//! What a car's body is made of to the physics: the lower body, a rounded box, and with
//! `--car-body-shape` the cabin on it, so the air over a bonnet or a pickup's bed is air. The
//! bonnet falls to the height of the car's front edge.
//! Without a [`Cabin`] the box goes up to the roof.
use super::{CHASSIS_BORDER_RADIUS_M, Vehicle, chassis_round_cuboid};
use crate::CollisionWorld;
use glam::DVec3;
use rapier3d::parry::shape::{RoundShape, SharedShape};
use rapier3d::prelude::*;
use std::sync::atomic::{AtomicBool, Ordering};

static SHAPES: AtomicBool = AtomicBool::new(false);

/// (`--car-body-shape`, `--no-car-body-shape`; off by default) Cars collide as their lower
/// body and cabin, measured on the drawn body. Set before the cars are made.
pub fn set_body_shapes(on: bool) {
    SHAPES.store(on, Ordering::Relaxed);
}

pub fn body_shapes() -> bool {
    SHAPES.load(Ordering::Relaxed)
}

/// The part of a body above the foot of its side glass, or a truck's box: a block that narrows
/// to the roof. In metres from the car's road datum, x to the left, y up, z ahead.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Cabin {
    pub foot_y: f32,
    pub roof_y: f32,
    /// Its ends (tail, nose) and half width, at the foot and at the roof.
    pub foot: [f32; 3],
    pub roof: [f32; 3],
    /// How high the front edge of the bonnet is; `foot_y` or more where there is no bonnet.
    pub nose_y: f32,
}

/// The lower body has to be this tall, and the cabin too, for a car to have both.
const LEAST_PART_M: f64 = 0.2;
/// A front edge this little under the foot of the glass is a flat front.
const LEAST_FALL_M: f64 = 0.03;

impl Cabin {
    /// Held inside the car's box (`centre` above the road datum, `half` its size). None where the
    /// box leaves no room for a lower body and a cabin.
    fn within(self, centre: DVec3, half: DVec3) -> Option<Self> {
        let (lo, hi) = (centre - half, centre + half);
        let finite = [self.foot_y, self.roof_y].iter().chain(&self.foot).chain(&self.roof).chain([&self.nose_y]).all(|v| v.is_finite());
        let (foot_y, roof_y) = (f64::from(self.foot_y), f64::from(self.roof_y).min(hi.y));
        if !finite || foot_y < lo.y + LEAST_PART_M || roof_y < foot_y + LEAST_PART_M {
            return None;
        }
        let hold = |[tail, nose, wide]: [f32; 3], [z0, z1, x]: [f64; 3]| {
            let [tail, nose, wide] = [f64::from(tail).max(z0), f64::from(nose).min(z1), f64::from(wide).min(x)];
            (nose > tail + LEAST_PART_M && wide > LEAST_PART_M).then_some([tail, nose, wide])
        };
        let foot = hold(self.foot, [lo.z, hi.z, half.x])?;
        let roof = hold(self.roof, foot)?;
        Some(Self { foot_y: foot_y as f32, roof_y: roof_y as f32, foot: foot.map(|v| v as f32), roof: roof.map(|v| v as f32), nose_y: self.nose_y.clamp((lo.y + LEAST_PART_M) as f32, foot_y as f32) })
    }

    /// The lower body, in the frame of the car's box: a rounded box, and where a bonnet falls to
    /// the front edge, one that ends at the windscreen and the bonnet before it.
    fn lower(&self, centre: DVec3, half: DVec3) -> Option<Vec<(Pose, SharedShape)>> {
        let (floor, foot_y, nose_y) = (centre.y - half.y, f64::from(self.foot_y), f64::from(self.nose_y));
        let tall = (foot_y - floor) / 2.0;
        let down = tall - half.y;
        let [tail, screen, front] = [-half.z, f64::from(self.foot[1]) - centre.z, half.z];
        if front - screen < LEAST_PART_M || foot_y - nose_y < LEAST_FALL_M {
            return Some(vec![(Pose::translation(0.0, down as f32, 0.0), SharedShape::new(chassis_round_cuboid(DVec3::new(half.x, tall, half.z))))]);
        }
        let rear = chassis_round_cuboid(DVec3::new(half.x, tall, (screen - tail) / 2.0));
        let border = CHASSIS_BORDER_RADIUS_M.min(0.25 * (nose_y - floor).min(front - screen));
        let mut corners = Vec::with_capacity(8);
        // It reaches a border into the box behind it, as the cabin into the lower body.
        for (z, top) in [(screen - border, foot_y), (front - border, nose_y)] {
            for y in [floor + border, top - border] {
                for x in [border - half.x, half.x - border] {
                    corners.push(Vector::new(x as f32, (y - centre.y) as f32, z as f32));
                }
            }
        }
        let bonnet = RoundShape { inner_shape: ConvexPolyhedron::from_convex_hull(&corners)?, border_radius: border as f32 };
        Some(vec![(Pose::translation(0.0, down as f32, ((tail + screen) / 2.0) as f32), SharedShape::new(rear)), (Pose::IDENTITY, SharedShape::new(bonnet))])
    }

    /// Its rounded block, in the frame of the car's box. Four corners a face: the contact
    /// solver reads no more.
    fn block(&self, centre: DVec3) -> Option<SharedShape> {
        let thin = self.roof[2].min(0.5 * (self.roof_y - self.foot_y)).min(0.5 * (self.roof[1] - self.roof[0]));
        let border = (CHASSIS_BORDER_RADIUS_M as f32).min(0.25 * thin);
        let at = centre.as_vec3();
        let mut corners = Vec::with_capacity(8);
        // The foot reaches a border into the lower body, which closes the seam between them.
        for (y, [tail, nose, wide]) in [(self.foot_y, self.foot), (self.roof_y - border, self.roof)] {
            for z in [tail + border, nose - border] {
                for x in [border - wide, wide - border] {
                    corners.push(Vector::new(x - at.x, y - at.y, z - at.z));
                }
            }
        }
        let inner_shape = ConvexPolyhedron::from_convex_hull(&corners)?;
        Some(SharedShape::new(RoundShape { inner_shape, border_radius: border }))
    }
}

/// The collision shape of a box (`centre` above the car's road datum, `half` its size), in the
/// box's frame: the whole box, or its lower part and the cabin.
pub(crate) fn chassis_shape(centre: DVec3, half: DVec3, cabin: Option<Cabin>) -> SharedShape {
    let parts = cabin.and_then(|c| c.within(centre, half)).and_then(|c| {
        let mut parts = c.lower(centre, half)?;
        parts.push((Pose::IDENTITY, c.block(centre)?));
        Some(parts)
    });
    parts.map_or_else(|| SharedShape::new(chassis_round_cuboid(half)), SharedShape::compound)
}

/// A chassis collider's outer box in its own frame: centre and half size.
pub fn outer_box(shape: &dyn Shape) -> Option<(Vector, Vector)> {
    if let Some(r) = shape.as_round_cuboid() {
        return Some((Vector::ZERO, r.inner_shape.half_extents + Vector::splat(r.border_radius)));
    }
    if let Some(c) = shape.as_cuboid() {
        return Some((Vector::ZERO, c.half_extents));
    }
    let b = shape.as_compound()?.local_aabb();
    Some((b.center(), b.half_extents()))
}

/// The convex parts of a chassis shape and where they are in it. A single shape has no pose.
pub(super) fn parts(shape: &dyn Shape) -> Vec<(Option<Pose>, &dyn Shape)> {
    match shape.as_compound() {
        Some(c) => c.shapes().iter().map(|(p, s)| (Some(*p), &**s)).collect(),
        None => vec![(None, shape)],
    }
}

impl Vehicle {
    /// Give the body the cabin of the drawn car. The box it was fitted to keeps its place; the
    /// mass and the wheels do not change. Whether the body has a cabin now.
    pub fn fit_cabin(&mut self, world: &mut CollisionWorld, cabin: Cabin) -> bool {
        let Some(collider) = world.physics.colliders.get_mut(self.collider) else { return false };
        let Some((at, half)) = outer_box(collider.shape()) else { return false };
        let offset = collider.position_wrt_parent().map_or(Vector::ZERO, |p| p.translation) + at;
        let wide = |v: Vector| DVec3::from(v.to_array().map(f64::from));
        let shape = chassis_shape(wide(offset) + DVec3::Y * (self.spec.height / 2.0), wide(half), Some(cabin));
        if shape.as_compound().is_none() {
            return false;
        }
        collider.set_shape(shape);
        collider.set_position_wrt_parent(Pose::translation(offset.x, offset.y, offset.z));
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const CENTRE: DVec3 = DVec3::new(0.0, 0.83, 0.05);
    const HALF: DVec3 = DVec3::new(0.94, 0.62, 2.42);
    const CABIN: Cabin = Cabin { foot_y: 0.95, roof_y: 1.45, foot: [-1.9, 1.0, 0.86], roof: [-1.0, 0.2, 0.6], nose_y: 0.72 };

    #[test]
    fn a_cabin_leaves_the_bonnet_free_and_the_box_as_large() {
        let whole = chassis_shape(CENTRE, HALF, None);
        let shape = chassis_shape(CENTRE, HALF, Some(CABIN));
        assert!(whole.as_round_cuboid().is_some());
        let inside = |s: &SharedShape, x: f64, y: f64, z: f64| {
            s.contains_local_point(Vector::from_array((DVec3::new(x, y, z) - CENTRE).as_vec3().to_array()))
        };
        for (x, y, z, cabin) in [
            (0.0, 1.2, 1.9, false),  // over the bonnet
            (0.0, 0.85, 2.3, false), // over its front edge
            (0.0, 0.8, 1.7, true),   // in the middle of it
            (0.9, 0.5, 1.05, true),  // where it meets the box behind it
            (0.0, 1.2, -2.2, false), // over the boot
            (0.0, 1.35, 0.9, false), // before the raked windscreen
            (0.85, 1.35, -0.4, false), // beside the roof, which is narrower than the doors
            (0.0, 1.4, -0.4, true),  // under the roof
            (0.0, 0.95, 0.0, true),  // where the parts meet
            (0.8, 0.6, 2.3, true),   // the bumper
            (0.0, 0.3, 0.0, true),
        ] {
            assert_eq!(inside(&shape, x, y, z), cabin, "{x} {y} {z}");
            assert!(inside(&whole, x, y, z), "{x} {y} {z}");
        }
        let (at, half) = outer_box(&*shape).unwrap();
        let (at, half) = (at.to_array().map(f64::from), half.to_array().map(f64::from));
        assert!((DVec3::from(at)).length() < 1e-5 && (DVec3::from(half) - HALF).length() < 1e-5, "{at:?} {half:?}");
    }

    #[test]
    fn a_cabin_that_does_not_fit_leaves_the_box() {
        for bad in [
            Cabin { foot_y: 0.3, ..CABIN },
            Cabin { roof_y: 1.0, ..CABIN },
            Cabin { foot: [0.0, 0.1, 0.8], ..CABIN },
            Cabin { roof: [-1.0, 0.2, f32::NAN], ..CABIN },
            Cabin { nose_y: f32::NAN, ..CABIN },
        ] {
            assert!(chassis_shape(CENTRE, HALF, Some(bad)).as_round_cuboid().is_some(), "{bad:?}");
        }
        // A van's flat front is the box it was.
        for flat in [Cabin { nose_y: 0.95, ..CABIN }, Cabin { nose_y: 1.2, ..CABIN }, Cabin { foot: [-1.9, 2.4, 0.86], ..CABIN }] {
            assert_eq!(parts(&*chassis_shape(CENTRE, HALF, Some(flat))).len(), 2, "{flat:?}");
        }
        // One wider or taller than the box is held inside it.
        let big = Cabin { roof_y: 1.6, foot: [-3.0, 1.0, 1.2], ..CABIN };
        let (_, half) = outer_box(&*chassis_shape(CENTRE, HALF, Some(big))).unwrap();
        assert!((half.y - HALF.y as f32).abs() < 1e-5 && (half.x - HALF.x as f32).abs() < 1e-5);
    }
}
