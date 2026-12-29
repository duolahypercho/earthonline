//! Install a recessed doorway on its surveyed frontage. The landing starts at
//! the first tread. The outer returns stay attached to the shell, while the
//! casing, hardware, hinge and colliders share the clear opening in metres.
use super::{DoorSpec, Point, porch};
use anyhow::{Result, ensure};
use eo_assets::{CookedModel, glb};
use glam::{DVec2, Vec3};
use serde::Deserialize;

#[derive(Deserialize)]
pub(super) struct Portal {
    bounds: [Point; 2],
    returns: [f64; 2],
    casing: [f64; 2],
    metres_per_unit: [f64; 2],
    landing_edge: f64,
    recess: f64,
    reveal: f64,
}

pub(super) struct Placement<'a> {
    plan: &'a Portal,
    centre: f64,
    scale: DVec2,
    recess: f64,
    leaf_front: f64,
}

impl Portal {
    pub fn place(&self, door: &DoorSpec, across: f64, back: f64) -> Result<Placement<'_>> {
        let centre = (door.bounds[0][0] + door.bounds[1][0]) * 0.5;
        let [left, right] = self.returns;
        let [a, b] = self.casing;
        let mut scale = DVec2::from(self.metres_per_unit) / DVec2::new(across, back);
        ensure!(
            scale.is_finite()
                && scale.min_element() > 0.
                && left < a
                && a < centre
                && centre < b
                && b < right
                && self.landing_edge < 0.
                && self.reveal > 0.
                && self.reveal < self.recess,
            "invalid portal placement"
        );
        // On a deliberately miniaturised test map the whole frontage can be
        // narrower than the casing. Never invert either return in that case.
        if centre + (a - centre) * scale.x <= left || centre + (b - centre) * scale.x >= right {
            scale.x = 1.;
        }
        let landing = (self.recess - self.landing_edge) * scale.y;
        let recess = self.recess.max(self.landing_edge + landing);
        Ok(Placement {
            plan: self,
            centre,
            scale,
            recess,
            leaf_front: door.bounds[0][2],
        })
    }
}

impl Placement<'_> {
    fn horizontal(&self, x: f64) -> (f64, f64) {
        let [left, right] = self.plan.returns;
        let [a, b] = self.plan.casing;
        let at = |x: f64| self.centre + (x - self.centre) * self.scale.x;
        if x <= left || x >= right {
            (x, 1.)
        } else if x < a {
            let slope = (at(a) - left) / (a - left);
            (left + (x - left) * slope, slope)
        } else if x > b {
            let slope = (right - at(b)) / (right - b);
            (right + (x - right) * slope, slope)
        } else {
            (at(x), self.scale.x)
        }
    }

    fn depth(&self, z: f64) -> (f64, f64) {
        let at = |z: f64| self.recess + (z - self.plan.recess) * self.scale.y;
        if z < self.plan.reveal {
            let slope = at(self.plan.reveal) / self.plan.reveal;
            (z * slope, slope)
        } else if z >= self.leaf_front {
            // The reveal between the outside plaster and the door belongs to
            // the wall. The leaf starts there and keeps its own thickness.
            let front = self.recess + self.leaf_front - self.plan.recess;
            (front + (z - self.leaf_front) * self.scale.y, self.scale.y)
        } else if z > self.plan.recess {
            (self.recess + z - self.plan.recess, 1.)
        } else {
            (at(z), self.scale.y)
        }
    }

    fn map(&self, point: Point) -> Option<(Point, Vec3)> {
        let [lo, hi] = self.plan.bounds;
        if !(0..3).all(|i| (lo[i]..=hi[i]).contains(&point[i])) {
            return None;
        }
        let (x, sx) = self.horizontal(point[0]);
        let (z, sz) = self.depth(point[2]);
        Some(([x, point[1], z], Vec3::new(sx as f32, 1., sz as f32)))
    }

    pub fn point(&self, p: Point) -> Point {
        self.map(p).map_or(p, |(q, _)| q)
    }

    pub fn install(
        &self,
        model: &mut CookedModel,
        door: &mut DoorSpec,
        boxes: &mut [[Point; 2]],
        lamp: Option<&mut porch::Lamp>,
    ) {
        door.hinge = self.point(door.hinge);
        door.bounds = door.bounds.map(|p| self.point(p));
        for bounds in boxes {
            *bounds = bounds.map(|p| self.point(p));
        }
        if let Some(lamp) = lamp {
            lamp.place(self);
        }
        for (pos, n) in model.positions.iter_mut().zip(&mut model.normals) {
            if let Some((p, scale)) = self.map(pos.map(f64::from)) {
                *pos = p.map(|x| x as f32);
                *n = glb::pack_normal_with_curv(
                    (glb::unpack_normal(*n) / scale).to_array(),
                    glb::unpack_normal_curv(*n),
                );
            }
        }
        let (mut min, mut max) = (Vec3::splat(f32::INFINITY), Vec3::splat(f32::NEG_INFINITY));
        for part in &mut model.parts {
            let start = part.first_index as usize;
            let indices = &model.indices[start..start + part.index_count as usize];
            if indices.is_empty() {
                continue;
            }
            let mut lo = Vec3::splat(f32::INFINITY);
            let mut hi = Vec3::splat(f32::NEG_INFINITY);
            for &i in indices {
                let p = Vec3::from(model.positions[i as usize]);
                lo = lo.min(p);
                hi = hi.max(p);
            }
            part.min = lo.to_array();
            part.max = hi.to_array();
            min = min.min(lo);
            max = max.max(hi);
        }
        model.min = min.to_array();
        model.max = max.to_array();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn measured_door_and_collider_follow_the_same_opening_as_the_lot_changes() {
        let plan = Portal {
            bounds: [[0., 0., 0.], [3., 3., 1.]],
            returns: [0.5, 2.5],
            casing: [1., 2.],
            metres_per_unit: [1.2, 1.25],
            landing_edge: -0.3,
            recess: 0.5,
            reveal: 0.2,
        };
        let initial = [[1.1, 0.01, 0.5], [1.9, 2.05, 0.54]];
        for (width, depth) in [(1., 0.9), (1.2, 1.25), (1.7, 1.6)] {
            let mut door = DoorSpec {
                hinge: [1.9, 0., 0.54],
                bounds: initial,
                materials: vec![],
            };
            let entry = plan.place(&door, width, depth).unwrap();
            let mut model = CookedModel {
                positions: initial.map(|p| p.map(|v| v as f32)).to_vec(),
                normals: vec![glb::pack_normal_with_curv([1., 0., 0.], 12); 2],
                indices: vec![0, 1, 0],
                parts: vec![glb::CookedPart {
                    first_index: 0,
                    index_count: 3,
                    material: 0,
                    min: [0.; 3],
                    max: [0.; 3],
                }],
                ..Default::default()
            };
            let mut boxes = [initial];
            entry.install(&mut model, &mut door, &mut boxes, None);
            let [a, b] = door.bounds;
            assert_eq!(door.bounds, boxes[0]);
            assert!(((b[0] - a[0]) * width - 0.96).abs() < 1e-9);
            assert!(((b[2] - a[2]) * depth - 0.05).abs() < 1e-9);
            assert!((a[2] - plan.landing_edge) * depth >= 1. - 1e-9);
            assert_eq!(door.hinge, [b[0], 0., b[2]]);
            assert_eq!(model.min, model.parts[0].min);
            assert_eq!(model.max, model.parts[0].max);
            for (pos, p) in model.positions.iter().zip(door.bounds) {
                assert!(Vec3::from(*pos).distance(Vec3::from(p.map(|v| v as f32))) < 1e-6);
            }
            assert_eq!(glb::unpack_normal_curv(model.normals[1]), 12);
            assert_eq!(entry.point([1., 4., 0.3]), [1., 4., 0.3]);
            assert_eq!(entry.horizontal(0.5).0, 0.5);
            assert_eq!(entry.horizontal(2.5).0, 2.5);
        }
    }
}
