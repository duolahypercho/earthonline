// Copyright Epic Games, Inc. All Rights Reserved.
// Use of this file is governed by the Unreal Engine End User License Agreement
// in LICENSE.txt (https://www.unrealengine.com/eula), unless a custom license
// from Epic governs your use. Modified Code under that agreement.
//
// Adapted from https://github.com/UnrealEngine/UnrealEngine at
// 3eff67728f3af055923319b71972e86b39cc77bd (5.9.0-release).
// Engine/Shaders/Shared/NaniteDefinitions.h:22–32
//   SHA-256 b091c91a2e0012d019e230b52b825ebe0dfca24c1cb07029c27246b53e1811df
// Engine/Shaders/Private/Nanite/NaniteDataDecode.ush:572–623 MaterialEncoding
//   SHA-256 c28e91a0d79ea0e57d72da67f90bcec709787aff16e7233347dda9b5fb27abff
// Engine/Shaders/Private/Nanite/NaniteAttributeDecode.ush:195–267
//   DecodeMaterialRange and GetRelativeMaterialIndex
//   SHA-256 c5685517b18528228b24f90d67cb1b8bedc54d474b023c093bdabff77d285da4
// Engine/Source/Developer/NaniteBuilder/Private/Cluster.cpp:2290–2378
//   FCluster::BuildMaterialRanges, triangle branch
//   SHA-256 4060bee34334e1fa29bb49aae147606f69f83748f22a407ae42977413e76695d
// Engine/Source/Developer/NaniteBuilder/Private/Encode/NaniteEncodeMaterial.cpp
//   15–74 PackMaterialTableRange, PackMaterialFastPath, PackMaterialSlowPath,
//   CalcMaterialTableSize and 112–181 PackMaterialInfo
//   SHA-256 93b765e5aa871ba504b57854ed2dbba2f1f63a21b141e3d82669b2134513aa53
// Engine/Source/Developer/NaniteBuilder/Private/Encode/NaniteEncode.cpp
//   644–645, 704, 779 page-relative material range offsets and alignment
//   SHA-256 26c81ef5dc84a38cf8122c7c149f64a8fbc8737f5580517e6bcf80b7dfe34c96

//! Rigid triangle material ranges. Only local slots are compressed. The
//! object retains its full-width material IDs and resolves the returned slot.

use std::cmp::Reverse;

const TRIANGLES: u32 = 128;
const SLOTS: usize = 64;
const TABLE: u32 = 0xfe00_0000;
const OFFSET_MASK: u32 = (1 << 19) - 1;

/// Homogeneous draw, identity triangle order and no table allocation.
pub(crate) fn single(slot: u32, num_triangles: u32) -> Option<u32> {
    if slot >= SLOTS as u32 || !(1..=TRIANGLES).contains(&num_triangles) {
        return None;
    }
    Some(slot | ((num_triangles - 1) << 18))
}

pub(crate) struct Materials {
    pub(crate) encoding: u32,
    /// Packed triangle -> source triangle in this block. Apply the same
    /// permutation to directed index triples and their original face IDs.
    pub(crate) source_triangles: Vec<u8>,
}

/// BuildMaterialRanges and PackMaterialInfo. Each input slot identifies one
/// source triangle. Append long runs to the page's material table, whose
/// first word lies at table_base_dwords from the page start. The page writer
/// pads the completed table once to a multiple of four words.
pub(crate) fn encode(
    slots: &[u32],
    table_base_dwords: u32,
    table: &mut Vec<u32>,
) -> Option<Materials> {
    if slots.is_empty() || slots.len() > TRIANGLES as usize {
        return None;
    }
    let mut counts = [0u32; SLOTS];
    let mut order = [0u32; SLOTS];
    let mut distinct = 0;
    for &slot in slots {
        let count = counts.get_mut(slot as usize)?;
        if *count == 0 {
            order[distinct] = slot;
            distinct += 1;
        }
        *count += 1;
    }
    let ranges = &mut order[..distinct];
    ranges.sort_unstable_by_key(|&s| (Reverse(counts[s as usize]), s));

    // A stable scatter into the sorted runs implements the third comparison
    // in BuildMaterialRanges (source triangle index ascending).
    let mut next = [0u32; SLOTS];
    let mut start = 0;
    for &slot in ranges.iter() {
        next[slot as usize] = start;
        start += counts[slot as usize];
    }

    let encoding = if distinct <= 3 {
        let mut word = single(ranges[0], counts[ranges[0] as usize])?;
        if let Some(&slot) = ranges.get(1) {
            word |= (slot << 6) | (counts[slot as usize] << 25);
        }
        if let Some(&slot) = ranges.get(2) {
            word |= slot << 12;
        }
        word
    } else {
        let offset = table_base_dwords.checked_add(u32::try_from(table.len()).ok()?)?;
        if offset > OFFSET_MASK {
            return None;
        }
        for &slot in ranges.iter() {
            let i = slot as usize;
            table.push(next[i] | (counts[i] << 8) | (slot << 16));
        }
        TABLE | ((distinct as u32 - 1) << 19) | offset
    };

    let mut source_triangles = vec![0; slots.len()];
    for (source, &slot) in slots.iter().enumerate() {
        let dst = &mut next[slot as usize];
        source_triangles[*dst as usize] = source as u8;
        *dst += 1;
    }
    Some(Materials {
        encoding,
        source_triangles,
    })
}

/// GetRelativeMaterialIndex for a packed local triangle. Pass the complete
/// page, including any prefix before its material range table. Inline
/// clusters need no page data. Invalid lookups yield None.
pub(crate) fn decode(
    encoding: u32,
    num_triangles: u32,
    triangle: u32,
    page_words: &[u32],
) -> Option<u32> {
    if num_triangles > TRIANGLES || triangle >= num_triangles {
        return None;
    }
    if encoding < TABLE {
        let first = ((encoding >> 18) & 127) + 1;
        let second = encoding >> 25;
        if second > first
            || first + second > num_triangles
            || num_triangles - first - second > second
        {
            return None;
        }
        let shift = if triangle < first {
            0
        } else if triangle < first + second {
            6
        } else {
            12
        };
        return Some((encoding >> shift) & 63);
    }
    let offset = (encoding & OFFSET_MASK) as usize;
    let entries = ((encoding >> 19) & 63) + 1;
    if !(4..=num_triangles).contains(&entries) {
        return None;
    }
    let ranges = page_words.get(offset..offset + entries as usize)?;
    for &word in ranges {
        let start = word & 255;
        let end = start + ((word >> 8) & 255);
        if (start..end).contains(&triangle) && end <= num_triangles {
            return Some((word >> 16) & 63);
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    // Golden words and triangle order from the pinned BuildMaterialRanges
    // triangle branch and PackMaterialInfo, with source-indexed triples.
    #[test]
    fn homogeneous_draw_keeps_face_order_and_full_slot_width() {
        assert_eq!(single(0, 1), Some(0));
        assert_eq!(single(63, 128), Some(0x01fc_003f));
        let mut table = Vec::new();
        let block = encode(&[63; 128], 0, &mut table).unwrap();
        assert_eq!(block.encoding, 0x01fc_003f);
        assert_eq!(block.source_triangles, (0..128).collect::<Vec<_>>());
        assert_eq!(decode(block.encoding, 128, 127, &[]), Some(63));
        assert!(table.is_empty());
    }

    #[test]
    fn inline_counts_cover_equal_halves_and_an_implicit_third_range() {
        let mut table = vec![42];
        let halves = encode(&[12, 5].repeat(64), 8, &mut table).unwrap();
        assert_eq!(halves.encoding, 0x80fc_0305);
        assert_eq!(decode(halves.encoding, 128, 63, &[]), Some(5));
        assert_eq!(decode(halves.encoding, 128, 64, &[]), Some(12));
        let slots = [8, 2, 8, 63, 2, 8, 2, 8];
        let block = encode(&slots, 8, &mut table).unwrap();
        assert_eq!(block.encoding, 0x060f_f088);
        assert_eq!(block.source_triangles, [0, 2, 5, 7, 1, 4, 6, 3]);
        for (triangle, &src) in block.source_triangles.iter().enumerate() {
            assert_eq!(
                decode(block.encoding, 8, triangle as u32, &[]),
                Some(slots[src as usize])
            );
        }
        assert_eq!(table, [42]);
    }

    #[test]
    fn page_offsets_include_the_prefix_and_previous_unpadded_runs() {
        let mut table = vec![0; 2];
        let first = encode(&[3, 63, 3, 1, 1, 61, 3, 0, 61, 1], 8, &mut table).unwrap();
        let second = encode(&[0, 63, 16, 32], 8, &mut table).unwrap();
        assert_eq!(first.encoding, 0xfe20_000a);
        assert_eq!(first.source_triangles, [3, 4, 9, 0, 2, 6, 5, 8, 7, 1]);
        assert_eq!(second.encoding, 0xfe18_000f);
        assert_eq!(second.source_triangles, [0, 2, 3, 1]);
        assert_eq!(
            &table[2..],
            &[
                0x0001_0300,
                0x0003_0303,
                0x003d_0206,
                0x0000_0108,
                0x003f_0109,
                0x0000_0100,
                0x0010_0101,
                0x0020_0102,
                0x003f_0103,
            ]
        );
        let mut page = vec![0; 8];
        page.extend(table);
        assert_eq!(decode(first.encoding, 10, 9, &page), Some(63));
        assert_eq!(decode(second.encoding, 4, 1, &page), Some(16));
        assert_eq!(decode(second.encoding, 4, 0, &page[..18]), None);
    }

    #[test]
    fn every_cluster_size_preserves_material_and_source_identity() {
        for n in 1..=TRIANGLES {
            for k in 1..=n.min(SLOTS as u32) {
                let slots: Vec<_> = (0..n).map(|i| 63 - i % k).collect();
                let mut page = Vec::new();
                let block = encode(&slots, 0, &mut page).unwrap();
                assert_eq!(page.len(), if k > 3 { k as usize } else { 0 });
                let mut seen = 0u128;
                for (tri, &src) in block.source_triangles.iter().enumerate() {
                    let slot = decode(block.encoding, n, tri as u32, &page).unwrap();
                    assert_eq!(slot, slots[src as usize]);
                    seen |= 1u128 << src;
                }
                assert_eq!(seen, u128::MAX >> (128 - n));
                assert_eq!(decode(block.encoding, n, n, &page), None);
            }
        }
    }

    #[test]
    fn invalid_inputs_leave_the_page_unchanged() {
        assert_eq!(single(64, 1), None);
        assert_eq!(single(0, 0), None);
        assert_eq!(single(0, 129), None);
        let mut table = vec![77];
        assert!(encode(&[], 0, &mut table).is_none());
        assert!(encode(&[0; 129], 0, &mut table).is_none());
        assert!(encode(&[3, 0, 1, 64], 0, &mut table).is_none());
        let slots = [3, 0, 1, 2];
        assert!(encode(&slots, OFFSET_MASK, &mut table).is_none());
        assert!(encode(&slots, u32::MAX, &mut table).is_none());
        assert_eq!(table, [77]);
        let edge = encode(&slots, OFFSET_MASK - 1, &mut table).unwrap();
        assert_eq!(edge.encoding, 0xfe1f_ffff);
        assert_eq!(decode(edge.encoding, 4, 0, &table), None);
        assert_eq!(decode(0, 2, 1, &[]), None);
        assert_eq!(decode(0, 129, 0, &[]), None);
        assert_eq!(decode(TABLE, 4, 0, &[0; 4]), None);
        assert_eq!(decode(0xfe18_0000, 4, 3, &[0; 4]), None);
    }
}
