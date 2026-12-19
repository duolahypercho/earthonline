// Copyright Epic Games, Inc. All Rights Reserved.
// Use of this file is governed by the Unreal Engine End User License Agreement
// in LICENSE.txt (https://www.unrealengine.com/eula), unless a custom license
// from Epic governs your use. Modified Code under that agreement.
//
// Adapted from https://github.com/UnrealEngine/UnrealEngine at
// 3eff67728f3af055923319b71972e86b39cc77bd (5.9.0-release).
// Engine/Shaders/Private/Nanite/Voxel/Voxel.ush:38–143,179–192
//   FRay, FDDA, InitDDA, StartDDA, NextTime, StepDDA, Intersect(center, extent)
//   SHA-256 d4df50a43b11dcaf9b19546567072cc26b912bbcbe8c0dd2d8b09671a1cb7c6a
// Engine/Shaders/Private/Nanite/NaniteRasterizer.usf:1221–1304,1567–1570,
//   1600–1604,1638 ProcessBrickPixel and ClusterTraceBricks
//   SHA-256 48b30117b61050f9bfc9ef3cce53880f1a1b4d6198770aaacca2dce153b4f0a5
// Engine/Shaders/Private/Nanite/NaniteDataDecode.ush:819–837 FBrick fields
//   SHA-256 c28e91a0d79ea0e57d72da67f90bcec709787aff16e7233347dda9b5fb27abff

//! One decoded brick and one local pixel ray. The caller supplies the
//! selected brick, ray transforms and projection. The returned time is the
//! input ray parameter, before camera clipping and depth conversion.

#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Hit {
    /// Raw DDA index x + 4*y + 16*z. Check the range and BrickMax before
    /// indexing attributes. On grazing rays the upstream entry bias can
    /// advance past the brick before the first two-word mask test.
    pub(crate) voxel: u32,
    /// Midpoint between entry into the occupied cell and its next crossing.
    pub(crate) time: f32,
}

/// ClusterTraceBricks computes this once in voxel units, before per-pixel
/// ray offsets or inverse skinning. The base direction must be nonzero.
pub(crate) fn bias([x, y, z]: [f32; 3]) -> f32 {
    0.04 / (x * x + y * y + z * z).sqrt()
}

/// ProcessBrickPixel for unit DDA cells. Subtract Brick.StartPos from the
/// voxel-space origin before calling. Pass FBrick.BrickMax (exclusive, 1..=4)
/// and ReverseBrickBits.xy in storage order. Keep the ray's original scale.
pub(crate) fn trace(
    origin: [f32; 3],
    direction: [f32; 3],
    brick_max: [u32; 3],
    reverse_bits: [u32; 2],
    bias: f32,
) -> Option<Hit> {
    // The active shader branch replaces even small negative values with +epsilon.
    let dir = direction.map(|d| if d.abs() < 1e-8 { 1e-8 } else { d });
    let inv = dir.map(f32::recip);
    let mut enter = f32::NEG_INFINITY;
    let mut exit = f32::INFINITY;
    for i in 0..3 {
        let half = brick_max[i] as f32 * 0.5;
        let center = (half - origin[i]) * inv[i];
        let extent = inv[i].abs() * half;
        enter = enter.max(center - extent);
        exit = exit.min(center + extent);
    }
    // Intersect(center, extent) replaces the initial [0, 1e24] interval.
    // Test before biasing, then always test the first cell.
    if enter >= exit {
        return None;
    }
    enter += bias;
    exit -= bias;
    let mut voxel = 0u32;
    let mut step = [1i32, 4, 16];
    let mut crossing = [0.0; 3];
    for i in 0..3 {
        let position = origin[i] + dir[i] * enter;
        let cell = position.floor();
        voxel = voxel.wrapping_add_signed((cell as i32).wrapping_mul(step[i]));
        let upper = if dir[i] >= 0.0 {
            1.0
        } else {
            step[i] = -step[i];
            0.0
        };
        crossing[i] = enter + (upper - (position - cell)) * inv[i];
    }
    // One initial cell and at most three internal planes on each axis.
    for _ in 0..10 {
        let next = crossing[0].min(crossing[1]).min(crossing[2]);
        let word = if voxel < 32 {
            reverse_bits[1]
        } else {
            reverse_bits[0]
        };
        if (word << (voxel & 31)) & 0x8000_0000 != 0 {
            return Some(Hit {
                voxel,
                time: 0.5 * (enter + next),
            });
        }
        enter = next;
        if enter >= exit {
            break;
        }
        // StepDDA advances exactly one axis, X before Y before Z on ties.
        let axis = if crossing[0] == next {
            0
        } else if crossing[1] == next {
            1
        } else {
            2
        };
        crossing[axis] += inv[axis].abs();
        voxel = voxel.wrapping_add_signed(step[axis]);
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    // x + 4*y + 16*z is counted from the top bit of ReverseBrickBits.y.
    fn occupied(voxel: u32) -> [u32; 2] {
        let bit = 1u64 << (63 - voxel);
        [bit as u32, (bit >> 32) as u32]
    }

    #[test]
    fn every_voxel_from_each_axis_in_both_directions() {
        for voxel in 0..64 {
            let center = [0, 2, 4].map(|shift| ((voxel >> shift) & 3u32) as f32 + 0.5);
            for axis in 0..3 {
                for sign in [-1.0, 1.0] {
                    let mut origin = center;
                    origin[axis] = if sign > 0.0 { -1.0 } else { 5.0 };
                    let mut dir = [0.0; 3];
                    dir[axis] = sign;
                    let hit = trace(origin, dir, [4; 3], occupied(voxel), bias(dir)).unwrap();
                    assert_eq!(hit.voxel, voxel);
                    let distance = (center[axis] - origin[axis]).abs();
                    // Only the first cell includes the entry bias in its midpoint.
                    let expected = if distance == 1.5 { 1.52 } else { distance };
                    assert_eq!(hit.time, expected);
                }
            }
        }
    }

    #[test]
    fn a_corner_crossing_visits_one_axis_at_a_time() {
        let dir = [1.0; 3];
        let cast = |voxel| trace([-1.0; 3], dir, [4; 3], occupied(voxel), bias(dir));
        // These two zero-width intervals at the same time are visited X, then Y.
        assert_eq!(
            cast(1),
            Some(Hit {
                voxel: 1,
                time: 2.0
            })
        );
        assert_eq!(
            cast(5),
            Some(Hit {
                voxel: 5,
                time: 2.0
            })
        );
        assert_eq!(cast(4), None);
        assert_eq!(cast(16), None);
        assert_eq!(
            cast(21),
            Some(Hit {
                voxel: 21,
                time: 2.5
            })
        );
        // Last cell needs all ten mask tests.
        assert_eq!(
            cast(63),
            Some(Hit {
                voxel: 63,
                time: 4.5
            })
        );
    }

    #[test]
    fn use_base_direction_for_bias_and_positive_epsilon_for_tiny_negative_axes() {
        let origin = [-1.0, 0.5, 0.5];
        let dir = [2.0, 0.0, 0.0];
        let base = [1.0, 0.0, 0.0];
        let first = trace(origin, dir, [4; 3], occupied(0), bias(base)).unwrap();
        assert_eq!(first.time, 0.77);
        let other = trace(origin, dir, [4; 3], occupied(0), bias(dir)).unwrap();
        assert_eq!(other.time, 0.76);
        let tiny = [1.0, 0.0, -1e-10];
        let grazing = trace([-0.25, 0.5, 0.0], tiny, [4; 3], occupied(0), bias(tiny));
        assert_eq!(
            grazing,
            Some(Hit {
                voxel: 0,
                time: 0.77
            })
        );
    }

    #[test]
    fn intersection_uses_brick_max_and_keeps_signed_time() {
        let dir = [1.0, 0.0, 0.0];
        let cast = |x, y, bits| trace([x, y, 0.5], dir, [1; 3], bits, bias(dir));
        assert_eq!(cast(-1.0, 0.5, occupied(0)).unwrap().time, 1.52);
        assert_eq!(cast(-1.0, 0.5, [0; 2]), None);
        assert_eq!(cast(-1.0, 1.5, occupied(0)), None);
        assert_eq!(cast(-1.0, 0.5, occupied(1)), None);
        assert!(cast(0.75, 0.5, occupied(0)).unwrap().time < 0.0);
        assert_eq!(cast(5.0, 0.5, occupied(0)).unwrap().time, -4.48);
    }

    #[test]
    fn upstream_tests_the_first_cell_even_when_bias_crosses_the_interval() {
        let dir = [1.0, 1.0, 0.0];
        let hit = trace([-1.0, 1.955, 0.5], dir, [1, 3, 1], occupied(8), bias(dir)).unwrap();
        // Golden output from the extracted ProcessBrickPixel two-word path.
        assert_eq!(hit.voxel, 8);
        assert_eq!(hit.time.to_bits(), 0x3f84_b0b0);
    }

    #[test]
    fn grazing_ray_can_alias_an_occupied_bit_outside_the_brick() {
        // The two-word HLSL path uses the first mask word for every index
        // >= 32 and shifts by the low five bits. The upstream depth pass
        // accepts this hit. Treat its raw index as invalid for attributes.
        let dir = [1.0, 0.0, 1.0];
        let hit = trace([-1.0, 1.99, 2.99], dir, [4; 3], occupied(36), bias(dir)).unwrap();
        assert_eq!(hit.voxel, 68);
        assert_eq!(hit.time.to_bits(), 0x3fc1_cf69);
        assert!(hit.voxel >= 64);
    }
}
