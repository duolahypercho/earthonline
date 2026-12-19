// Copyright Epic Games, Inc. All Rights Reserved.
// Use of this file is governed by the Unreal Engine End User License Agreement
// in LICENSE.txt (https://www.unrealengine.com/eula), unless a custom license
// from Epic governs your use. Modified Code under that agreement.
//
// Adapted from https://github.com/UnrealEngine/UnrealEngine at
// 3eff67728f3af055923319b71972e86b39cc77bd (5.9.0-release).
// Original source paths and SHA-256:
// Engine/Source/Developer/NaniteBuilder/Private/Encode/NaniteEncode.cpp:234–387
// 26c81ef5dc84a38cf8122c7c149f64a8fbc8737f5580517e6bcf80b7dfe34c96
// Engine/Source/Runtime/Core/Public/GenericPlatform/GenericPlatformMath.h:333–336
// d14d2f9d5e89e34bc0db5d7aec925ae699547ef33bd2d4e20f7d3d367ce30bbb
// Engine/Shaders/Shared/NaniteDefinitions.h:25–26,167,176–180
// b091c91a2e0012d019e230b52b825ebe0dfca24c1cb07029c27246b53e1811df
// Engine/Shaders/Private/Nanite/NaniteTranscode.usf:482,533–537
// 80cac1abe0548c74b41276ba04c36477948e28d9954d2d670e8c83af78280610
// Engine/Shaders/Private/Nanite/NaniteDataDecode.ush:514–523,1045–1072
// c28e91a0d79ea0e57d72da67f90bcec709787aff16e7233347dda9b5fb27abff

//! Rigid position stream from CalculateQuantizedPositionsUniformGrid.
//! Fit once over every block sharing a coordinate frame. The explicit UE
//! precision exponent is applied in Earth metres. All clusters round in
//! that frame before subtracting the per-cluster integer origin.
//!
//! A block stores UE's PosStart.xyz and the position fields of
//! ClusterData[1].w, then the runtime dword-aligned XYZ stream. Earth
//! uses the high byte of the fourth word for vertex count minus one.
//! Input vertex order and the original vertex buffer stay intact.

const MIN_PRECISION: i32 = -20;
const MAX_PRECISION: i32 = 43;
const MAX_BITS: u32 = 21;
const MAX_VERTICES: usize = 256;
const HEADER: usize = 4;
type Position = [f32; 3];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Grid(i32);

#[derive(Debug)]
pub(crate) struct Block {
    words: Vec<u32>,
    max_error_m: f32,
    exact: bool,
}

fn power_of_two(exponent: i32) -> f32 {
    f32::from_bits(((127 + exponent) as u32) << 23)
}

fn bounds(vertices: &[Position]) -> Option<[Position; 2]> {
    if vertices.is_empty() || vertices.len() > MAX_VERTICES {
        return None;
    }
    let mut lo = vertices[0];
    let mut hi = lo;
    for p in vertices {
        for a in 0..3 {
            if !p[a].is_finite() || p[a].abs() > 1e12 {
                return None;
            }
            lo[a] = lo[a].min(p[a]);
            hi[a] = hi[a].max(p[a]);
        }
    }
    Some([lo, hi])
}

impl Grid {
    pub(crate) fn new(precision: i32) -> Option<Self> {
        (MIN_PRECISION..=MAX_PRECISION)
            .contains(&precision)
            .then_some(Self(precision))
    }

    pub(crate) fn precision(self) -> i32 {
        self.0
    }

    pub(crate) fn step_m(self) -> f32 {
        power_of_two(-self.0)
    }

    /// Explicit-precision branch of CalculateQuantizedPositionsUniformGrid.
    /// Reduce the common exponent until all 21-bit spans and signed grid
    /// coordinates fit. Never change precision for an individual block.
    pub(crate) fn fit(requested: i32, blocks: &[&[Position]]) -> Option<Self> {
        if blocks.is_empty() {
            return None;
        }
        let mut grid = Self::new(requested)?;
        for &block in blocks {
            let range = bounds(block)?;
            while grid.layout(range).is_none() {
                grid = Self::new(grid.0 - 1)?;
            }
        }
        Some(grid)
    }

    fn quantize(self, position: Position) -> Option<[i32; 3]> {
        let mut q = [0; 3];
        for a in 0..3 {
            // FGenericPlatformMath::RoundToFloat rounds half toward +inf.
            // Keep the addition in f32, including its rounding at large x.
            let value = (position[a] * power_of_two(self.0) + 0.5).floor();
            if !(i32::MIN as f32..-(i32::MIN as f32)).contains(&value) {
                return None;
            }
            q[a] = value as i32;
        }
        Some(q)
    }

    fn layout(self, [lo, hi]: [Position; 2]) -> Option<([i32; 3], [u32; 3])> {
        let origin = self.quantize(lo)?;
        let end = self.quantize(hi)?;
        let mut widths = [0; 3];
        for a in 0..3 {
            // bit_width(span) == CeilLogTwo(span + 1), even on flat axes.
            let span = end[a].abs_diff(origin[a]);
            widths[a] = 32 - span.leading_zeros();
            if widths[a] > MAX_BITS {
                return None;
            }
        }
        Some((origin, widths))
    }

    /// Emit the GPU stream directly, bypassing the disk delta format.
    /// Failure leaves this block on the caller's original geometry.
    pub(crate) fn encode(self, vertices: &[Position]) -> Option<Block> {
        let (origin, widths) = self.layout(bounds(vertices)?)?;
        let [x, y, z] = widths;
        let count = vertices.len();
        let bits = (x + y + z) as usize * count;
        let mut words = vec![0; HEADER + bits.div_ceil(32)];
        words[..3].copy_from_slice(&origin.map(|q| q as u32));
        words[3] = ((count as u32 - 1) << 24)
            | (z << 19)
            | (y << 14)
            | (x << 9)
            | (((self.0 - MIN_PRECISION) as u32) << 3);
        let mut bit = 0usize;
        let mut exact = true;
        let mut max_squared = 0.0_f64;
        for &p in vertices {
            let q = self.quantize(p)?;
            let mut squared = 0.;
            for a in 0..3 {
                let snapped = q[a] as f32 * self.step_m();
                exact &= snapped.to_bits() == p[a].to_bits();
                let error = f64::from(snapped) - f64::from(p[a]);
                squared += error * error;
                let width = widths[a] as usize;
                if width == 0 {
                    continue;
                }
                let relative = (q[a] - origin[a]) as u32;
                let word = HEADER + bit / 32;
                let shift = bit % 32;
                words[word] |= relative << shift;
                if shift + width > 32 {
                    words[word + 1] |= relative >> (32 - shift);
                }
                bit += width;
            }
            max_squared = max_squared.max(squared);
        }
        // Outward round the observed displacement. At high magnitudes
        // the f32 addition in RoundToFloat can cost a full grid step.
        let max_error_m = if max_squared == 0. {
            0.
        } else {
            (max_squared.sqrt() as f32).next_up()
        };
        Some(Block {
            words,
            max_error_m,
            exact,
        })
    }
}

impl Block {
    pub(crate) fn words(&self) -> &[u32] {
        &self.words
    }

    pub(crate) fn len(&self) -> usize {
        (self.words[3] >> 24) as usize + 1
    }

    /// True only for an exact f32 bit match at every source vertex.
    pub(crate) fn is_exact(&self) -> bool {
        self.exact
    }

    /// Conservative upper bound on Euclidean displacement for this block.
    pub(crate) fn max_error_m(&self) -> f32 {
        self.max_error_m
    }

    /// GetClusterPosition and DecodePosition. Read a second word only
    /// for a crossing field, so no guard words are needed at packet end.
    pub(crate) fn decode(&self, vertex: usize) -> Option<Position> {
        if vertex >= self.len() {
            return None;
        }
        let fields = self.words[3];
        let widths = [9, 14, 19].map(|shift| ((fields >> shift) & 31u32) as usize);
        let scale = power_of_two(-(((fields >> 3) & 63) as i32 + MIN_PRECISION));
        let mut bit = vertex * widths.iter().sum::<usize>();
        let mut position = [0.; 3];
        for a in 0..3 {
            let width = widths[a];
            let mut relative = 0;
            if width != 0 {
                let word = HEADER + bit / 32;
                let shift = bit % 32;
                relative = self.words[word] >> shift;
                if shift + width > 32 {
                    relative |= self.words[word + 1] << (32 - shift);
                }
                relative &= (1 << width) - 1;
                bit += width;
            }
            position[a] = (self.words[a] as i32 + relative as i32) as f32 * scale;
        }
        Some(position)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nanite_positions_signed_midpoints_and_flat_axis() {
        let src = [[-0.75, -0.25, 2.5], [0.25, 0.75, 2.5], [2.25, -2.25, 2.5]];
        let grid = Grid::new(1).unwrap();
        let block = grid.encode(&src).unwrap();
        assert_eq!(grid.step_m(), 0.5);
        assert_eq!(block.len(), 3);
        assert_eq!(&block.words()[..3], &[(-1i32) as u32, (-4i32) as u32, 5]);
        assert_eq!(&block.words()[4..], &[27808]);
        assert_eq!(block.decode(0), Some([-0.5, 0., 2.5]));
        assert_eq!(block.decode(1), Some([0.5, 1., 2.5]));
        assert_eq!(block.decode(2), Some([2.5, -2., 2.5]));
        assert_eq!(block.decode(3), None);
        assert!(!block.is_exact());
        assert!(block.max_error_m() >= 0.25 * 2f32.sqrt());
        assert!(block.max_error_m() < 0.354);
    }

    #[test]
    fn nanite_positions_match_ue_full_width() {
        // Pinned CalculateQuantizedPositionsUniformGrid and DecodePosition
        // in C++ with a bit-at-a-time XYZ writer. All three fields use
        // 21 bits. Subsequent positions span three adjacent dwords.
        let src = [
            [-1., 0., 1.],
            [2097150., 2097151., 2097152.],
            [4., 27., 9521.],
            [-1., 1., 5.],
        ];
        let block = Grid::new(0).unwrap().encode(&src).unwrap();
        assert_eq!(
            &block.words()[4..],
            &[
                0,
                0x8000_0000,
                u32::MAX,
                0x7fff_ffff,
                14155777,
                2437120,
                262144,
                512
            ]
        );
        assert!(block.is_exact());
        assert_eq!(block.max_error_m(), 0.);
        for (i, &p) in src.iter().enumerate() {
            assert_eq!(block.decode(i), Some(p));
        }
    }

    #[test]
    fn nanite_positions_share_one_grid_across_mips() {
        let seam = [1.75, -1.125, 0.25];
        let left = [[-2048., 1., 3.], seam];
        let right = [seam, [3., 4., 5.]];
        let requested = Grid::new(16).unwrap();
        assert!(requested.encode(&left).is_none());
        assert!(requested.encode(&right).is_some());
        let grid = Grid::fit(16, &[&left, &right]).unwrap();
        assert_eq!(grid, Grid::fit(16, &[&right, &left]).unwrap());
        assert_eq!(grid.precision(), 9);
        let a = grid.encode(&left).unwrap();
        let b = grid.encode(&right).unwrap();
        assert_ne!(a.words()[0], b.words()[0]);
        assert_eq!(a.decode(1), b.decode(0));
        assert_eq!(a.decode(1), Some(seam));
    }

    #[test]
    fn nanite_positions_preserve_source_fidelity_decision() {
        let grid = Grid::new(0).unwrap();
        let constant = grid.encode(&[[1., -5., 0.]; 256]).unwrap();
        assert_eq!(constant.words().len(), HEADER);
        assert_eq!(constant.decode(255), Some([1., -5., 0.]));
        assert!(constant.is_exact());
        let zero = grid.encode(&[[-0., 0., 0.]]).unwrap();
        assert!(!zero.is_exact());
        assert_eq!(zero.max_error_m(), 0.);
        // At this magnitude f32 addition of 0.5 rounds up a full unit.
        let large = grid.encode(&[[8388609., 0., 0.]]).unwrap();
        assert_eq!(large.decode(0), Some([8388610., 0., 0.]));
        assert!(!large.is_exact());
        assert!(large.max_error_m() >= 1.);
    }

    #[test]
    fn nanite_positions_reject_bad_input_and_overflow() {
        assert!(Grid::new(-21).is_none());
        assert!(Grid::new(44).is_none());
        assert!(Grid::fit(0, &[]).is_none());
        let grid = Grid::new(0).unwrap();
        assert!(grid.encode(&[]).is_none());
        assert!(grid.encode(&[[0.; 3]; 257]).is_none());
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 1.1e12] {
            let vertices = [[0.; 3], [0., bad, 0.]];
            assert!(grid.encode(&vertices).is_none());
            assert!(Grid::fit(0, &[&vertices]).is_none());
        }
        assert!(grid.encode(&[[0.; 3], [2097152., 0., 0.]]).is_none());
        assert!(grid.encode(&[[2147483648., 0., 0.]]).is_none());
        assert!(grid.encode(&[[-2147483648., 0., 0.]]).is_some());
        let scene = [[-1e12, 0., 1e12], [1e12, 0., -1e12]];
        let coarse = Grid::fit(43, &[&scene]).unwrap();
        assert_eq!(coarse.precision(), MIN_PRECISION);
        assert!(coarse.encode(&scene).is_some());
    }
}
