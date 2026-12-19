//! Camera and attribute checks around the single-brick traversal. Inputs
//! are already transformed into the decoded brick's local voxel space.

use crate::cluster_geometry::nanite_pages::brick_raster;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Ray {
    pub origin: [f32; 3],
    /// Retain the input parameterization through the local transform.
    pub direction: [f32; 3],
    /// Before pixel offsets or deformation, in voxel units.
    pub base_direction: [f32; 3],
    /// Inclusive camera interval in the ray's original parameter.
    pub t_min: f32,
    pub t_max: f32,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Intersection {
    /// Verified local attribute index in the 4 × 4 × 4 layout.
    pub voxel: u32,
    /// Occupied-cell midpoint, before projection.
    pub time: f32,
}

fn valid_direction([x, y, z]: [f32; 3]) -> bool {
    let length_squared = x * x + y * y + z * z;
    length_squared.is_finite() && length_squared > 0.
}

impl Ray {
    /// Trace the original mask, then clip the returned midpoint. A clipped
    /// first hit is a miss. This does not restart traversal at the near plane.
    pub fn trace(&self, brick_max: [u32; 3], reverse_bits: [u32; 2]) -> Option<Intersection> {
        if !self.origin.iter().all(|x| x.is_finite())
            || !valid_direction(self.direction)
            || !valid_direction(self.base_direction)
            || !self.t_min.is_finite()
            || !self.t_max.is_finite()
            || self.t_min < 0.
            || self.t_min > self.t_max
            || !brick_max.iter().all(|d| (1..=4).contains(d))
        {
            return None;
        }
        let hit = brick_raster::trace(
            self.origin,
            self.direction,
            brick_max,
            reverse_bits,
            brick_raster::bias(self.base_direction),
        )?;
        if hit.voxel >= 64 || !(self.t_min..=self.t_max).contains(&hit.time) {
            return None;
        }

        // A biased first step can carry X=4 into the next row even if the
        // flat index is in range. Check the original continuous ray as well.
        // Internal faces are closed on both sides for simultaneous crossings.
        for (axis, &limit) in brick_max.iter().enumerate() {
            let cell = (hit.voxel >> (2 * axis)) & 3;
            let point = self.origin[axis] + self.direction[axis] * hit.time;
            // Recovering a point from the rounded crossing time loses
            // precision proportional to the ray's travel. Keep the allowance
            // below half a cell, and never enlarge the actual brick.
            let roundoff = (4.0 * f32::EPSILON * self.origin[axis].abs().max(4.0)).min(0.25);
            if cell >= limit
                || !(0.0..limit as f32).contains(&point)
                || point < cell as f32 - roundoff
                || point > (cell + 1) as f32 + roundoff
            {
                return None;
            }
        }
        Some(Intersection {
            voxel: hit.voxel,
            time: hit.time,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ray(origin: [f32; 3], direction: [f32; 3]) -> Ray {
        Ray {
            origin,
            direction,
            base_direction: direction,
            t_min: 0.,
            t_max: 10.,
        }
    }

    fn occupied(voxel: u32) -> [u32; 2] {
        let bits = 1u64 << (63 - voxel);
        [bits as u32, (bits >> 32) as u32]
    }

    #[test]
    fn rounded_entry_keeps_the_original_first_occupied_cell() {
        // At 180 m the two adjacent x cells are both occupied. The
        // independent multiply rounds to -740.8225 and x is exactly 1.
        let r = Ray {
            origin: [741.8225, -191.93146, 2007.6617],
            direction: [-4.112654, 1.066402, -11.134579],
            base_direction: [-4.1704936, 0.123799406, -11.159777],
            t_min: 0.5,
            t_max: 4200.,
        };
        let hit = r.trace([2, 1, 2], [0, 0xc000c000]).unwrap();
        assert_eq!(hit.voxel, 17);
        assert_eq!(hit.time.to_bits(), 0x433421e9);
        assert_eq!(r.origin[0] + r.direction[0] * hit.time, 1.);
        assert!(r.direction[0].mul_add(hit.time, r.origin[0]) < 1.);
    }

    #[test]
    fn clips_the_original_midpoint_without_rescaling_the_ray() {
        let mut r = ray([-1., 0.5, 0.5], [2., 0., 0.]);
        r.base_direction = [1., 0., 0.];
        let time = 0.77f32;
        let cast = |r: Ray| r.trace([1; 3], occupied(0));
        assert_eq!(cast(r), Some(Intersection { voxel: 0, time }));
        assert!(
            cast(Ray {
                t_min: time,
                t_max: time,
                ..r
            })
            .is_some()
        );
        assert!(
            cast(Ray {
                t_min: time.next_up(),
                ..r
            })
            .is_none()
        );
        assert!(
            cast(Ray {
                t_max: time.next_down(),
                ..r
            })
            .is_none()
        );
        assert!(
            cast(Ray {
                origin: [5., 0.5, 0.5],
                ..r
            })
            .is_none()
        );
        assert!(r.trace([4; 3], [0; 2]).is_none());
    }

    #[test]
    fn simultaneous_crossings_keep_the_source_axis_order() {
        let r = ray([-1.; 3], [1.; 3]);
        for voxel in [1, 5] {
            assert_eq!(
                r.trace([4; 3], occupied(voxel)),
                Some(Intersection { voxel, time: 2. })
            );
        }
        // The same crossing reprojects just below or just above 1.0.
        for speed in [0.21, 0.22] {
            let scaled = ray([-1.; 3], [speed; 3]);
            assert_eq!(scaled.trace([4; 3], occupied(1)).unwrap().voxel, 1);
        }
        assert!(r.trace([4; 3], occupied(4)).is_none());
        assert_eq!(r.trace([4; 3], occupied(63)).unwrap().time, 4.5);
        let narrow = ray([-1., 1.955, 0.5], [1., 1., 0.]);
        assert_eq!(
            narrow.trace([1, 3, 1], occupied(8)).unwrap().time.to_bits(),
            0x3f84_b0b0
        );
    }

    #[test]
    fn rejects_grazing_aliases_in_and_out_of_the_flat_index_range() {
        for (r, dims, bit, raw) in [
            (ray([-1., 1.99, 2.99], [1., 0., 1.]), [4; 3], 36, 68),
            (ray([2.99, -1., 0.5], [1., 1., 0.]), [4; 3], 4, 4),
            (ray([-0.01, -1., 0.5], [1., 1., 0.]), [1, 4, 4], 1, 1),
        ] {
            let bits = occupied(bit);
            let upstream = brick_raster::trace(
                r.origin,
                r.direction,
                dims,
                bits,
                brick_raster::bias(r.base_direction),
            )
            .unwrap();
            assert_eq!(upstream.voxel, raw);
            assert!(r.trace(dims, bits).is_none());
        }
    }

    #[test]
    fn rejects_invalid_ray_and_dimensions() {
        let r = ray([-1., 0.5, 0.5], [1., 0., 0.]);
        for bad in [
            Ray {
                origin: [f32::NAN; 3],
                ..r
            },
            Ray { t_min: -1., ..r },
            Ray {
                t_min: f32::NAN,
                ..r
            },
            Ray {
                t_min: 4.,
                t_max: 3.,
                ..r
            },
            Ray {
                t_max: f32::INFINITY,
                ..r
            },
        ] {
            assert!(bad.trace([4; 3], occupied(0)).is_none());
        }
        for v in [[0.; 3], [f32::INFINITY; 3], [f32::NAN; 3], [f32::MAX; 3]] {
            for bad in [
                Ray { direction: v, ..r },
                Ray {
                    base_direction: v,
                    ..r
                },
            ] {
                assert!(bad.trace([4; 3], occupied(0)).is_none());
            }
        }
        for dims in [[0, 1, 1], [4, 5, 4], [2, 2, u32::MAX]] {
            assert!(r.trace(dims, occupied(0)).is_none());
        }
    }
}
