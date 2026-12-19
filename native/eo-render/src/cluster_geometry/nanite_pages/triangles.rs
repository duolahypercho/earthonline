// Copyright Epic Games, Inc. All Rights Reserved.
// Use of this file is governed by the Unreal Engine End User License Agreement
// in LICENSE.txt (https://www.unrealengine.com/eula), unless a custom license
// from Epic governs your use. Modified Code under that agreement.
//
// Adapted from https://github.com/UnrealEngine/UnrealEngine at
// 3eff67728f3af055923319b71972e86b39cc77bd (5.9.0-release).
// Original paths and SHA-256:
// Engine/Source/Developer/NaniteBuilder/Private/Encode/NaniteEncodeConstrain.cpp
// 1ef3d251a9d53f4d1bd84c9ac9b625213a499d17dfe6f9adff622e12f95b514b
// Engine/Source/Developer/NaniteBuilder/Private/Encode/NaniteEncodeGeometryData.cpp
// ce0b39d8d5a15253c325b9e03ce3b861e114acddce80227688f564f76ad6b3d2
// Engine/Shaders/Shared/NaniteDefinitions.h
// b091c91a2e0012d019e230b52b825ebe0dfca24c1cb07029c27246b53e1811df
// Engine/Shaders/Private/Nanite/NaniteTranscode.usf
// 80cac1abe0548c74b41276ba04c36477948e28d9954d2d670e8c83af78280610
// Engine/Shaders/Private/Nanite/NaniteDataDecode.ush
// c28e91a0d79ea0e57d72da67f90bcec709787aff16e7233347dda9b5fb27abff

//! UE runtime triangle bitstream with an Earth packet wrapper. Each block
//! uses ConstrainClusterFIFO's single-material path. UE's default disk
//! stripifier and strip transcode are outside this in-memory format.
//!
//! Word 0 holds index count and packet length, word 1 a checksum. One
//! directory word per 128 triangles gives the block's word offset, index
//! width minus one and vertex count minus one. Each block holds the u32
//! local-to-Earth corner map, inverse triangle permutation and rotation,
//! then the dword-aligned Nanite bitstream. This restores exact source
//! order even at equal-depth edges and preserves the object's base vertex.
//! Disconnected faces can exhaust the 256 local vertex slots. In this case
//! the Earth wrapper retries with 64-face blocks and pairs of u16 vertex
//! offsets from a per-block base. The Nanite FIFO and bitstream stay intact.

use std::collections::HashMap;

const TRIANGLES: usize = 128;
const VERTICES: usize = 256;
const HEADER: usize = 2;
const HALF_BLOCK: u32 = 1 << 31;

// NaniteEncodeConstrain.cpp::CacheWeightTable, newest entry first.
const WEIGHTS: [u32; 32] = [
    577, 616, 641, 512, 614, 635, 478, 651, 65, 213, 719, 490, 213, 726, 863, 745, 172, 939, 805,
    885, 958, 1208, 1319, 1318, 1475, 1779, 2342, 159, 2307, 1998, 1211, 932,
];

#[derive(Default)]
struct Block {
    vertices: Vec<u32>,
    // FIFO order, with the source triangle number for each entry.
    faces: Vec<([u32; 3], usize)>,
}

// ConstrainClusterFIFO (lines 28–218). A u128 is the four triangle masks
// in increasing bit order. Equal scores pick the first touched triangle.
// A disconnected component restarts at the lowest remaining face.
fn constrain(indices: &[u32]) -> Option<Block> {
    let n = indices.len() / 3;
    let mut ids = HashMap::with_capacity(indices.len());
    let mut incident = [0u128; 3 * TRIANGLES];
    let mut src = Vec::with_capacity(n);
    for (i, face) in indices.chunks_exact(3).enumerate() {
        let mut corners = [0; 3];
        for (dst, &id) in corners.iter_mut().zip(face) {
            let next = ids.len();
            *dst = *ids.entry(id).or_insert(next);
            incident[*dst] |= 1u128 << i;
        }
        let [a, b, c] = corners;
        if a == b || a == c || b == c {
            return None;
        }
        src.push(corners);
    }
    let mut out = Block::default();
    let mut new_id = [None; 3 * TRIANGLES];
    let mut enabled = u128::MAX >> (TRIANGLES - n);
    let mut touched = 0;
    while enabled != 0 {
        let mut candidates = enabled & touched;
        let mut next = enabled.trailing_zeros() as usize;
        let mut best = 0;
        while candidates != 0 {
            let i = candidates.trailing_zeros() as usize;
            candidates &= candidates - 1;
            let score = src[i]
                .iter()
                .filter_map(|&v| new_id[v])
                .filter_map(|v| WEIGHTS.get(out.vertices.len() - 1 - v))
                .sum::<u32>();
            if score > best {
                best = score;
                next = i;
            }
        }
        enabled &= !(1u128 << next);
        let corners = src[next];
        // Invalidating a stale reference adds one duplicate and can evict
        // another corner. Retest from the first corner after each eviction.
        let mut end = out.vertices.len() + corners.iter().filter(|&&v| new_id[v].is_none()).count();
        while let Some(&v) = corners
            .iter()
            .find(|&&v| new_id[v].is_some_and(|id| end - id >= WEIGHTS.len()))
        {
            new_id[v] = None;
            end += 1;
        }
        // Leave the caller's original raw packet in place if this block
        // would require UE's separate over-capacity cluster split.
        if end > VERTICES {
            return None;
        }
        let mut local = [0; 3];
        for (j, v) in corners.into_iter().enumerate() {
            touched |= incident[v];
            let id = new_id[v].get_or_insert_with(|| {
                out.vertices.push(indices[next * 3 + j]);
                out.vertices.len() - 1
            });
            local[j] = *id as u32;
        }
        out.faces.push((local, next));
    }
    Some(out)
}

// NaniteEncodeGeometryData.cpp::CalculateEncodingInfo. A single triangle
// always starts at vertex zero after rotation, even with three vertices.
fn index_bits(vertices: usize, triangles: usize) -> usize {
    if triangles == 1 {
        1
    } else {
        (usize::BITS - (vertices - 1).leading_zeros()) as usize
    }
}

// NaniteTranscode.usf:451–462. Only cyclic permutations preserve winding.
fn pack_triangle(mut ids: [u32; 3], bits: usize) -> (u32, u32) {
    let [x, y, z] = ids;
    let rotation = if y < x.min(z) {
        1
    } else if z < x.min(y) {
        2
    } else {
        0
    };
    ids.rotate_left(rotation);
    let [base, a, b] = ids;
    debug_assert!(a - base < 32 && b - base < 32 && base < (1 << bits));
    (
        base | ((a - base) << bits) | ((b - base) << (bits + 5)),
        rotation as u32,
    )
}

// Three inverse entries per word, each with seven FIFO address bits and
// two rotation bits. The UE stream itself contains no Earth metadata.
fn append(words: &mut Vec<u32>, directory: usize, block: Block, compact: bool) -> Option<()> {
    let n = block.faces.len();
    let vertices = block.vertices.len();
    let bits = index_bits(vertices, n);
    let width = bits + 10;
    words[directory] = ((words.len() << 11) | ((bits - 1) << 8) | (vertices - 1)) as u32;
    if compact {
        let base = *block.vertices.iter().min()?;
        words[directory] |= HALF_BLOCK;
        words.push(base);
        for pair in block.vertices.chunks(2) {
            let lo = u16::try_from(pair[0] - base).ok()?;
            let hi = u16::try_from(*pair.get(1).unwrap_or(&base) - base).ok()?;
            words.push(u32::from(lo) | (u32::from(hi) << 16));
        }
    } else {
        words.extend(block.vertices);
    }
    let order = words.len();
    let stream = order + n.div_ceil(3);
    words.resize(stream + (n * width).div_ceil(32), 0);
    for (i, (ids, src)) in block.faces.into_iter().enumerate() {
        let (packed, rotation) = pack_triangle(ids, bits);
        words[order + src / 3] |= (i as u32 | rotation << 7) << (src % 3 * 9);
        let word = stream + i * width / 32;
        let shift = i * width % 32;
        words[word] |= packed << shift;
        if shift + width > 32 {
            words[word + 1] |= packed >> (32 - shift);
        }
    }
    Some(())
}

pub(crate) fn word_count(header: u32) -> usize {
    (header & 0xffff) as usize
}

fn checksum(payload: &[u32]) -> u32 {
    payload.iter().fold(0x811c_9dc5, |hash, &word| {
        (hash ^ word).wrapping_mul(0x0100_0193)
    })
}

/// Raw fallback for empty, invalid, over-capacity or unprofitable packets.
/// The result is a complete packet, including its directory and remaps.
pub(crate) fn encode(indices: &[u32]) -> Option<Vec<u32>> {
    encode_blocks(indices, false)
}

pub(crate) fn encode_for_page(indices: &[u32]) -> Option<Vec<u32>> {
    encode(indices).or_else(|| encode_blocks(indices, true))
}

fn encode_blocks(indices: &[u32], compact: bool) -> Option<Vec<u32>> {
    let count = u16::try_from(indices.len()).ok()?;
    if count == 0 || !count.is_multiple_of(3) {
        return None;
    }
    let blocks = indices.chunks(if compact { 64 * 3 } else { TRIANGLES * 3 });
    let mut words = vec![0; HEADER + blocks.len()];
    for (i, input) in blocks.enumerate() {
        append(&mut words, HEADER + i, constrain(input)?, compact)?;
    }
    if words.len() >= indices.len() {
        return None;
    }
    words[0] = (u32::from(count) << 16) | words.len() as u32;
    words[1] = checksum(&words[HEADER..]);
    Some(words)
}

// NaniteDataDecode.ush::DecodeTriangleIndices on a complete block. A
// read may cross a dword boundary, including the last face's high bits.
fn local_indices(stream: &[u32], face: usize, bits: usize) -> [usize; 3] {
    let start = face * (bits + 10);
    let word = start / 32;
    let shift = start % 32;
    let mut code = stream[word] >> shift;
    if shift + bits + 10 > 32 {
        code |= stream[word + 1] << (32 - shift);
    }
    let base = (code & ((1 << bits) - 1)) as usize;
    let delta0 = (code >> bits) & 31;
    let delta1 = (code >> (bits + 5)) & 31;
    [base, base + delta0 as usize, base + delta1 as usize]
}

/// Check the exact packet extent before publishing decoded indices.
/// The caller must still verify source vertex IDs against the owning mesh.
pub(crate) fn decode(words: &[u32], index_count: u32) -> Option<Vec<u32>> {
    let header = *words.first()?;
    if index_count != header >> 16
        || !index_count.is_multiple_of(3)
        || word_count(header) != words.len()
        || words.len() >= index_count as usize
        || *words.get(1)? != checksum(&words[HEADER..])
    {
        return None;
    }
    let total = index_count as usize / 3;
    let compact = words.get(HEADER)? & HALF_BLOCK != 0;
    let step = if compact { 64 } else { TRIANGLES };
    let blocks = total.div_ceil(step);
    let mut cursor = HEADER + blocks;
    let mut out = Vec::with_capacity(total * 3);
    for (i, &entry) in words.get(HEADER..cursor)?.iter().enumerate() {
        let n = (total - i * step).min(step);
        let vertices = (entry & 255) as usize + 1;
        let bits = ((entry >> 8) & 7) as usize + 1;
        if (entry & HALF_BLOCK != 0) != compact
            || ((entry & !HALF_BLOCK) >> 11) as usize != cursor
            || vertices < 3
            || vertices > 3 * n
            || bits != index_bits(vertices, n)
        {
            return None;
        }
        let len = if compact {
            1 + vertices.div_ceil(2)
        } else {
            vertices
        };
        let remap = words.get(cursor..cursor + len)?;
        let vertex = |v: usize| {
            if v >= vertices {
                return None;
            }
            if compact {
                let delta = (remap[1 + v / 2] >> (16 * (v & 1))) & 65535;
                remap[0].checked_add(delta)
            } else {
                Some(remap[v])
            }
        };
        cursor += len;
        let inverse = words.get(cursor..cursor + n.div_ceil(3))?;
        cursor += inverse.len();
        let stream = words.get(cursor..cursor + (n * (bits + 10)).div_ceil(32))?;
        cursor += stream.len();
        let mut seen = 0u128;
        for original in 0..n {
            let pair = inverse[original / 3] >> ((original % 3) * 9);
            let face = (pair & 127) as usize;
            let rotation = ((pair >> 7) & 3) as usize;
            if face >= n || rotation >= 3 || seen & (1 << face) != 0 {
                return None;
            }
            seen |= 1 << face;
            let [a, b, c] = local_indices(stream, face, bits);
            let mut ids = [vertex(a)?, vertex(b)?, vertex(c)?];
            if ids[0] == ids[1] || ids[0] == ids[2] || ids[1] == ids[2] {
                return None;
            }
            ids.rotate_right(rotation);
            out.extend(ids);
        }
    }
    (cursor == words.len()).then_some(out)
}

/// Shared native CPU/GPU fixtures. Includes both rotations, nonsequential
/// source IDs, dword crossings, and a final one-triangle block.
#[cfg(test)]
pub(crate) fn test_vectors() -> [Vec<u32>; 3] {
    let mut repeated = Vec::new();
    for i in 0..23 {
        let mut t = [37, 0xffff_fffe, 0x8000_0000];
        t.rotate_left(i % 3);
        repeated.extend(t);
    }
    let mut grid = Vec::new();
    for i in 0..64 {
        let j = (i * 23) % 64;
        let a = (j / 8) * 9 + (j % 8);
        grid.extend([a, a + 1, a + 9, a + 10, a + 9, a + 1]);
    }
    let mut multi = Vec::new();
    for i in 0..257u32 {
        let a = 10_000 + 3 * i;
        multi.extend([a + 3, 23, a]);
    }
    [repeated, grid, multi]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nanite_triangles_exact_source_order() {
        for src in test_vectors() {
            let words = encode(&src).unwrap();
            assert!(words.len() < src.len());
            assert_eq!(word_count(words[0]), words.len());
            assert_eq!(decode(&words, src.len() as u32).unwrap(), src);
        }
    }

    #[test]
    fn nanite_triangles_raw_fallback() {
        assert!(encode(&[]).is_none());
        assert!(encode(&[1, 2]).is_none());
        assert!(encode(&[4, 5, 6]).is_none());
        assert!(encode(&[0, 1, 1].repeat(64)).is_none());
        assert!(encode(&(0..3 * 128).collect::<Vec<_>>()).is_none());
        assert!(encode(&[0, 1, 2].repeat(21846)).is_none());
    }

    #[test]
    fn nanite_triangles_disconnected_corners_use_bounded_blocks() {
        for n in [39, 64, 65, 128, 197] {
            let src: Vec<_> = (0..n * 3).map(|i| u32::MAX - i * 317 % 64513).collect();
            let words = encode_for_page(&src).unwrap();
            assert_ne!(words[HEADER] & HALF_BLOCK, 0);
            assert!(words.len() < src.len());
            assert_eq!(decode(&words, src.len() as u32).unwrap(), src);
            let mut bad = words;
            let first = ((bad[HEADER] & !HALF_BLOCK) >> 11) as usize;
            bad[first] = u32::MAX;
            bad[1] = checksum(&bad[HEADER..]);
            assert!(decode(&bad, src.len() as u32).is_none());
        }
        let wide: Vec<_> = (0..384).map(|i| i * 65537).collect();
        assert!(encode_for_page(&wide).is_none());
    }

    #[test]
    fn nanite_triangles_bad_address_and_corruption() {
        let src = &test_vectors()[1];
        let count = src.len() as u32;
        let words = encode(src).unwrap();
        assert!(decode(&words, count + 3).is_none());
        for i in 0..words.len() {
            assert!(decode(&words[..i], count).is_none());
            let mut bad = words.clone();
            bad[i] ^= 1;
            assert!(decode(&bad, count).is_none());
        }
        let vertices = (words[HEADER] as usize & 255) + 1;
        let start = (words[HEADER] >> 11) as usize;
        let order = start + vertices;
        let stream = order + TRIANGLES.div_ceil(3);
        // Test structural validation separately from checksum rejection.
        let first_face = words[order] & 127;
        for (at, value) in [
            (HEADER, words[HEADER] ^ (1 << 11)), // bad directory
            (HEADER, words[HEADER] ^ (1 << 8)),  // bad index width
            (order, words[order] | (3 << 7)),    // illegal rotation
            (order, (words[order] & !(127 << 9)) | (first_face << 9)), // duplicate
            (stream, 0),                         // degenerate local corner
        ] {
            let mut bad = words.clone();
            bad[at] = value;
            bad[1] = checksum(&bad[HEADER..]);
            assert!(decode(&bad, count).is_none(), "word {at}");
        }
    }

    #[test]
    fn nanite_triangles_match_ue_fifo_and_transcode() {
        // Expected local-to-source IDs and stream words from the pinned
        // ConstrainClusterFIFO and NaniteTranscode.usf:451–462, executed
        // with a C++ array shim and an independent bit-at-a-time PutBits.
        let src = [
            0, 1, 2, 3, 4, 5, 6, 7, 8, 8, 7, 9, 1, 2, 10, 4, 5, 11, 10, 12, 2, 8, 9, 12, 9, 8, 10,
            10, 8, 2, 5, 13, 4, 3, 14, 4, 1, 6, 8, 7, 6, 1, 9, 10, 13, 3, 13, 14,
        ];
        let words = encode(&src).unwrap();
        let entry = words[HEADER];
        assert_eq!((entry & 255) + 1, 15);
        assert_eq!(((entry >> 8) & 7) + 1, 4);
        let offset = (entry >> 11) as usize;
        assert_eq!(
            &words[offset..offset + 15],
            &[0, 1, 2, 10, 12, 8, 9, 6, 7, 13, 5, 4, 3, 11, 14]
        );
        let stream = offset + 15 + 16usize.div_ceil(3);
        assert_eq!(
            &words[stream..],
            &[
                0x21044410, 0x33184841, 0x86110504, 0x4c7108d4, 0xa4663189, 0x8e822a08, 0x196461b0
            ]
        );
        assert_eq!(decode(&words, src.len() as u32).unwrap(), src);
    }

    #[test]
    fn nanite_triangles_fifo_window_and_dupes() {
        // The centre of a fan is referenced by every face but must still
        // be duplicated once its first local slot leaves the window.
        let src: Vec<_> = (0..128u32).flat_map(|i| [0, i + 1, i + 2]).collect();
        let block = constrain(&src).unwrap();
        assert!(block.vertices.len() > 130);
        let mut highest = 0;
        for (face, _) in block.faces {
            highest = highest.max(*face.iter().max().unwrap());
            assert!(face.iter().all(|&v| highest - v < 32));
        }
        let words = encode(&src).unwrap();
        assert_eq!(decode(&words, src.len() as u32).unwrap(), src);
    }
}
