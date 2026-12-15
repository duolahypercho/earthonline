//! Upper bounds on the city lists that can reach an interior volume.
//!
//! In the count emulation every unused slot costs a real indirect draw. A
//! street object can appear at most once in either street-near list, and
//! only if its box reaches an active room (cull.wgsl, near_volume). Count
//! candidates independently of LOD, camera, occlusion and read-back latency.

use crate::{
    VOLUME_MARGIN_M,
    authored::{F_STREET, GpuMaterial},
    interior_volumes::InteriorVolume,
    scene::{BLEND_BIT, GpuObject, ObjectKind},
};
use std::collections::{HashMap, HashSet};

pub(crate) const FIRST_NEAR: usize = 3 + (crate::NEAR_WORD - crate::CLASS_WORD) as usize;

#[derive(Clone, Copy)]
struct Bounds {
    min: [f32; 3],
    max: [f32; 3],
}

impl Bounds {
    fn rooms(self, rooms: &[InteriorVolume]) -> u64 {
        let lo = self.min.map(|x| x - VOLUME_MARGIN_M);
        let hi = self.max.map(|x| x + VOLUME_MARGIN_M);
        let mut mask = 0;
        for (i, room) in rooms.iter().enumerate() {
            let [floor, ceiling, _, fade] = room.y_bounds_flags;
            if hi[1] < floor - fade.max(0.05) - 0.5 || lo[1] > ceiling + 0.5 {
                continue;
            }
            // Project the box onto the same axes as near_volume. Allow for
            // fused arithmetic in the shader, including cancellation near a
            // rotated edge. A non-finite projection cannot rule a room out.
            let [ox, oz, width, depth] = room.origin_extent;
            let [a, b, c, d] = room.inv_basis;
            let outside = |x: f32, z: f32, extent: f32| {
                let center = x * (0.5 * (lo[0] + hi[0]) - ox) + z * (0.5 * (lo[2] + hi[2]) - oz);
                let radius = 0.5 * (x.abs() * (hi[0] - lo[0]) + z.abs() * (hi[2] - lo[2]));
                let scale = x.abs() * (lo[0].abs() + hi[0].abs() + ox.abs()) + z.abs() * (lo[2].abs() + hi[2].abs() + oz.abs()) + extent.abs();
                let pad = 0.5 + 32. * f32::EPSILON * scale;
                pad.is_finite() && center.is_finite() && radius.is_finite() && (center + radius < -pad || center - radius > extent + pad)
            };
            if !outside(a, b, width) && !outside(c, d, depth) {
                mask |= 1 << i;
            }
        }
        mask
    }
}

pub(crate) struct StreetLimits {
    street_material: Vec<bool>,
    streets: HashMap<usize, Bounds>,
    rooms: Vec<InteriorVolume>,
    // Only the small subset of street slots reaching at least one room.
    overlaps: HashMap<usize, u64>,
    unfenced: HashSet<usize>,
}

impl StreetLimits {
    pub fn new(objects: &[GpuObject], materials: &[GpuMaterial]) -> Self {
        let mut limits = Self {
            street_material: materials.iter().map(|m| m.flags & F_STREET != 0).collect(),
            streets: HashMap::new(),
            rooms: Vec::new(),
            overlaps: HashMap::new(),
            unfenced: HashSet::new(),
        };
        for (i, o) in objects.iter().enumerate() {
            if limits.candidate(o) {
                limits.streets.insert(i, Bounds { min: o.min, max: o.max });
            }
        }
        limits
    }

    // Superset of city_class == 1: include even the landmark decks.
    fn candidate(&self, o: &GpuObject) -> bool {
        let kind = o.kind & 255;
        o.kind & BLEND_BIT == 0
            && kind != ObjectKind::Kit as u32
            && (kind == ObjectKind::StreetPaint as u32
                || kind == ObjectKind::StructureDeck as u32
                || self.street_material.get(o.material as usize).copied().unwrap_or(true))
    }

    /// A staged bulk copy may be cancelled or land after a later direct
    /// write. Without a per-slot completion fence, keep these slots eligible
    /// for every room for the lifetime of this table. Normal streaming
    /// publishes its objects in direct finish writes, outside the bulk ring.
    pub fn stage(&mut self, offset: u64, bytes: usize) {
        if bytes == 0 {
            return;
        }
        let size = std::mem::size_of::<GpuObject>();
        let start = offset as usize;
        for i in start / size..(start + bytes).div_ceil(size) {
            self.unfenced.insert(i);
            self.streets.remove(&i);
            self.overlaps.remove(&i);
        }
    }

    /// Track the same full records as the GPU. A partial record (including
    /// a debug material swap) could now cover any room, so count that slot
    /// until its next complete write.
    pub fn write(&mut self, offset: u64, data: &[u8]) {
        let size = std::mem::size_of::<GpuObject>();
        let start = offset as usize;
        let end = start + data.len();
        for i in start / size..end.div_ceil(size) {
            if self.unfenced.contains(&i) {
                continue;
            }
            let bounds = if i * size < start || (i + 1) * size > end {
                Bounds {
                    min: [f32::NEG_INFINITY; 3],
                    max: [f32::INFINITY; 3],
                }
            } else {
                let at = i * size - start;
                let o = bytemuck::pod_read_unaligned(&data[at..at + size]);
                if !self.candidate(&o) {
                    if self.streets.remove(&i).is_some() {
                        self.overlaps.remove(&i);
                    }
                    continue;
                }
                Bounds { min: o.min, max: o.max }
            };
            self.streets.insert(i, bounds);
            let mask = bounds.rooms(&self.rooms);
            if mask == 0 {
                self.overlaps.remove(&i);
            } else {
                self.overlaps.insert(i, mask);
            }
        }
    }

    pub fn caps(&mut self, rooms: &[InteriorVolume], active: u64) -> [u32; 4] {
        if active == 0 {
            return [0; 4];
        }
        if self.rooms != rooms {
            self.rooms.clear();
            self.rooms.extend_from_slice(rooms);
            self.overlaps.clear();
            for (&slot, bounds) in &self.streets {
                let mask = bounds.rooms(rooms);
                if mask != 0 {
                    self.overlaps.insert(slot, mask);
                }
            }
        }
        let street = (self.unfenced.len() + self.overlaps.values().filter(|&&m| m & active != 0).count()) as u32;
        [u32::MAX, u32::MAX, street, street]
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use bytemuck::Zeroable;

    fn room(x: f64) -> InteriorVolume {
        InteriorVolume::from_basis([x, 0.], [1., 0.], [0., 1.], [6., 6.], 0., 5., 0).unwrap()
    }

    fn object(kind: ObjectKind, x: f32) -> GpuObject {
        GpuObject {
            min: [x, 1., 1.],
            max: [x + 1., 2., 2.],
            kind: kind as u32,
            index_count: 3,
            ..GpuObject::zeroed()
        }
    }

    #[test]
    fn overlapping_rooms_count_each_street_once_across_camera_changes() {
        let rooms = [room(0.), room(2.), room(100.)];
        let mut road = object(ObjectKind::Street, 1.);
        road.material = 1;
        let objects = [
            road,
            object(ObjectKind::StreetPaint, 4.),
            object(ObjectKind::StructureDeck, 103.),
            object(ObjectKind::Model, 3.),
            GpuObject {
                kind: road.kind | BLEND_BIT,
                ..road
            },
        ];
        let street = GpuMaterial {
            flags: F_STREET,
            ..GpuMaterial::zeroed()
        };
        let mut limits = StreetLimits::new(&objects, &[GpuMaterial::zeroed(), street]);
        assert_eq!(limits.caps(&rooms, 0), [0; 4]);
        assert_eq!(limits.caps(&rooms, 3), [u32::MAX, u32::MAX, 2, 2]);
        assert_eq!(limits.caps(&rooms, 4)[2..], [1, 1]);
        assert_eq!(limits.caps(&rooms, 7)[2..], [3, 3]);
        assert_eq!(limits.caps(&[room(50.)], 1)[2..], [0, 0]);
    }

    #[test]
    fn streamed_and_partial_object_writes_keep_the_street_ceiling_conservative() {
        let mut limits = StreetLimits::new(&[], &[GpuMaterial::zeroed()]);
        let rooms = [room(0.), room(100.)];
        let size = std::mem::size_of::<GpuObject>() as u64;
        let paint = object(ObjectKind::StreetPaint, 3.);
        let plain = object(ObjectKind::Building, 3.);
        assert_eq!(limits.caps(&rooms, 3)[2], 0);
        limits.write(7 * size, bytemuck::cast_slice(&[paint, paint, plain]));
        assert_eq!(limits.caps(&rooms, 1)[2], 2);
        limits.write(7 * size, bytemuck::bytes_of(&object(ObjectKind::StreetPaint, 103.)));
        assert_eq!(limits.caps(&rooms, 1)[2], 1);
        assert_eq!(limits.caps(&rooms, 2)[2], 1);
        limits.write(9 * size + 44, bytemuck::bytes_of(&1u32));
        assert_eq!(limits.caps(&rooms, 1)[2], 2);
        assert_eq!(limits.caps(&[room(500.)], 1)[2], 1);
        limits.write(7 * size, bytemuck::cast_slice(&[plain; 3]));
        assert_eq!(limits.caps(&rooms, 3)[2], 0);
    }

    #[test]
    fn late_or_cancelled_bulk_writes_cannot_hide_an_earlier_or_later_street() {
        let plain = object(ObjectKind::Model, 0.);
        let mut limits = StreetLimits::new(&[object(ObjectKind::StreetPaint, 3.), plain, plain], &[GpuMaterial::zeroed()]);
        let rooms = [room(0.), room(100.)];
        let size = std::mem::size_of::<GpuObject>() as u64;
        assert_eq!(limits.caps(&rooms, 1)[2], 1);
        // The existing street can survive a cancelled write, or a late
        // submission could replace either slot with a street in any room.
        limits.stage(size - 4, 8);
        limits.stage(size, size as usize);
        assert_eq!(limits.caps(&rooms, 1)[2], 2);
        limits.write(0, bytemuck::cast_slice(&[plain; 3]));
        assert_eq!(limits.caps(&rooms, 2)[2], 2);
        assert_eq!(limits.caps(&[room(500.)], 1)[2], 2);
    }

    #[test]
    fn rotated_rooms_include_the_entire_cull_margin() {
        let mut rooms = Vec::new();
        let mut streets = Vec::new();
        for i in 0..32 {
            let origin = (i as f64 - 16.) * 550.;
            let (s, c) = (0.31 * i as f64).sin_cos();
            let basis = ([c, s], [0.3 * c - s, 0.3 * s + c]);
            rooms.push(InteriorVolume::from_basis([origin, 0.], basis.0, basis.1, [5., 8.], 0., 5., 0).unwrap());
            // A corner lies exactly on the 0.35m wall allowance once the
            // cull expands this street's box by VOLUME_MARGIN_M.
            let x = (origin + basis.0[0] * 5.35 + basis.1[0] * 8.35) as f32 + VOLUME_MARGIN_M;
            let z = (basis.0[1] * 5.35 + basis.1[1] * 8.35) as f32 + VOLUME_MARGIN_M;
            let mut street = object(ObjectKind::StreetPaint, x);
            street.min[2] = z;
            street.max[2] = z + 1.;
            streets.push(street);
        }
        let mut limits = StreetLimits::new(&streets, &[GpuMaterial::zeroed()]);
        for i in 0..32 {
            assert_eq!(limits.caps(&rooms, 1 << i)[2], 1);
        }
    }
}
