// Copyright Epic Games, Inc. All Rights Reserved.
// Use of this file is governed by the Unreal Engine End User License Agreement
// in LICENSE.txt (https://www.unrealengine.com/eula), unless a custom license
// from Epic governs your use. This file contains Modified Code under that EULA.
//
// Adapted from https://github.com/UnrealEngine/UnrealEngine at
// 3eff67728f3af055923319b71972e86b39cc77bd (5.9.0-release).
// Engine/Source/Developer/NaniteBuilder/Private/Encode/NaniteEncodeHierarchy.cpp,
// BuildHierarchyRecursive, BVH_Cost, BVH_SortNodes, BuildHierarchyTopDown,
// BuildHierarchyLODRoots, Float32ToFloat16Floor, PackHierarchyNode, BuildHierarchy.
// Engine/Source/Runtime/Engine/Public/Rendering/NaniteResources.h, FPackedHierarchyNode.
// Engine/Shaders/Shared/NaniteDefinitions.h, hierarchy field widths.
// Engine/Source/Runtime/Core/Public/Math/{Bounds.h,Float16.h,Sphere.h,UnrealMathUtility.h},
// TBounds, FFloat16, TSphere::operator+= and tolerance constants.
// Engine/Source/Runtime/Core/Private/Math/Sphere.cpp, ConstructFromSpheres.
// Rigid, single-mesh adaptation. Earth supplies precomputed group parts, range
// keys and optional resolved child references instead of a streaming fixup pass.

use eo_farshore::half::f16;

pub const FANOUT: usize = 4;
pub const NODE_WORDS: usize = 60;

#[derive(Clone, Copy, Debug, Default)]
pub struct Leaf {
    pub min: [f32; 3],
    pub max: [f32; 3],
    pub lod_bounds: [f32; 4],
    pub min_error: f32,
    pub max_parent_error: f32,
    /// First cluster in a resident group part. MAX requests an unloaded slot.
    pub child_ref: u32,
    pub count: u32,
    /// Zero is legal for a root group. MAX is reserved for interior slices.
    pub range_key: u32,
    pub mip: u32,
}

pub struct Hierarchy {
    /// Root first. Interior references count nodes from this root.
    pub words: Vec<u32>,
    /// Flattened node * FANOUT + child, in the original leaf order.
    pub leaf_slots: Vec<u32>,
    /// Number of node reads on the longest path, including the root.
    pub depth: u32,
}

fn distance_squared(a: [f32; 4], b: [f32; 4]) -> f32 {
    let x = a[0] - b[0];
    let y = a[1] - b[1];
    let z = a[2] - b[2];
    x * x + y * y + z * z
}

fn include_sphere(mut a: [f32; 4], b: [f32; 4]) -> [f32; 4] {
    if a[3] == 0.0 {
        return b;
    }
    let d2 = distance_squared(a, b);
    let dr = a[3] - b[3];
    if dr * dr + 1.0e-4 >= d2 {
        return if a[3] < b[3] { b } else { a };
    }
    let d = d2.sqrt();
    let radius = (d + b[3] + a[3]) * 0.5;
    if d > 1.0e-8 {
        let t = (radius - a[3]) / d;
        for i in 0..3 {
            a[i] += (b[i] - a[i]) * t;
        }
    }
    a[3] = radius;
    a
}

// Start with the extremal sphere pair having the largest combined diameter,
// then grow in child order. This order affects the result.
pub(super) fn enclosing_sphere(parts: &[Leaf]) -> [f32; 4] {
    let first = parts[0].lod_bounds;
    let mut best = 0.0;
    let mut seed = first;
    for axis in 0..3 {
        let (mut lo, mut hi) = (first, first);
        for part in &parts[1..] {
            let s = part.lod_bounds;
            if s[axis] - s[3] < lo[axis] - lo[3] {
                lo = s;
            }
            if s[axis] + s[3] > hi[axis] + hi[3] {
                hi = s;
            }
        }
        let diameter = distance_squared(lo, hi).sqrt() + lo[3] + hi[3];
        if diameter > best {
            best = diameter;
            seed = include_sphere(lo, hi);
        }
    }
    parts
        .iter()
        .fold(seed, |s, part| include_sphere(s, part.lod_bounds))
}

fn include_box(a: &mut Leaf, b: &Leaf) {
    for i in 0..3 {
        a.min[i] = a.min[i].min(b.min[i]);
        a.max[i] = a.max[i].max(b.max[i]);
    }
}

fn cost(leaves: &[Leaf], ids: &[usize]) -> f32 {
    let mut bounds = leaves[ids[0]];
    for &id in &ids[1..] {
        include_box(&mut bounds, &leaves[id]);
    }
    let [x, y, z] = std::array::from_fn(|i| bounds.max[i] - bounds.min[i]);
    0.5 * (x * y + x * z + y * z)
}

// Try each axis for this binary split, retaining the earliest equal-cost
// axis. The original index resolves equal centers independently of sort order.
fn split(leaves: &[Leaf], ids: &mut [usize], at: usize) {
    let sort = |ids: &mut [usize], axis: usize| {
        let center = |id: usize| (leaves[id].max[axis] + leaves[id].min[axis]) * 0.5;
        ids.sort_unstable_by(|&a, &b| center(a).partial_cmp(&center(b)).unwrap().then(a.cmp(&b)));
    };
    let mut best = f32::MAX;
    let mut chosen = 0;
    for axis in 0..3 {
        sort(ids, axis);
        let c = cost(leaves, &ids[..at]) + cost(leaves, &ids[at..]);
        if c < best {
            best = c;
            chosen = axis;
        }
    }
    if chosen != 2 {
        sort(ids, chosen);
    }
}

struct Builder<'a> {
    leaves: &'a [Leaf],
    // IDs below leaves.len() refer to original leaves. Remaining IDs are
    // intermediate nodes, padded with usize::MAX in unused slots.
    branches: Vec<[usize; FANOUT]>,
}

impl Builder<'_> {
    fn branch(&mut self, ids: &[usize]) -> usize {
        let mut children = [usize::MAX; FANOUT];
        children[..ids.len()].copy_from_slice(ids);
        self.branches.push(children);
        self.leaves.len() + self.branches.len() - 1
    }

    fn top_down(&mut self, ids: &mut [usize], spatial: bool) -> usize {
        if ids.len() == 1 {
            return ids[0];
        }
        if ids.len() <= FANOUT {
            return self.branch(ids);
        }
        // Fill excess capacity from the last child backwards.
        let mut top = FANOUT;
        while top <= ids.len() / FANOUT {
            top *= FANOUT;
        }
        let mut excess = ids.len() - top;
        let mut sizes = [top / FANOUT; FANOUT];
        for size in sizes.iter_mut().rev() {
            let extra = excess.min(top - *size);
            *size += extra;
            excess -= extra;
        }
        if spatial {
            let mid = sizes[0] + sizes[1];
            split(self.leaves, ids, mid);
            split(self.leaves, &mut ids[..mid], sizes[0]);
            split(self.leaves, &mut ids[mid..], sizes[2]);
        }
        let mut start = 0;
        let children = sizes.map(|size| {
            let child = self.top_down(&mut ids[start..start + size], spatial);
            start += size;
            child
        });
        self.branch(&children)
    }

    fn root(&mut self) -> usize {
        let mut ids: Vec<_> = (0..self.leaves.len()).collect();
        if ids.len() < 2 {
            return self.branch(&ids);
        }
        ids.sort_by_key(|&i| self.leaves[i].mip);
        let mut roots = Vec::new();
        for mip in ids.chunk_by_mut(|a, b| self.leaves[*a].mip == self.leaves[*b].mip) {
            if mip.len() < FANOUT {
                // Flatten a partially occupied mip root.
                roots.extend_from_slice(mip);
            } else {
                roots.push(self.top_down(mip, true));
            }
        }
        if roots.len() <= FANOUT {
            return self.top_down(&mut roots, false);
        }
        // BuildHierarchyLODRoots(..., ChainLevels=1) promotes the last three.
        let i = roots.len() - 3;
        let rest = self.top_down(&mut roots[..i], false);
        self.branch(&[roots[i], roots[i + 1], roots[i + 2], rest])
    }

    fn emit(&self, id: usize, depth: u32, out: &mut Hierarchy) -> Result<Leaf, &'static str> {
        let offset = out.words.len();
        let node = (offset / NODE_WORDS) as u32;
        out.words.resize(offset + NODE_WORDS, 0);
        out.depth = out.depth.max(depth);
        let mut children = [Leaf::default(); FANOUT];
        let mut n = 0;
        for child in self.branches[id - self.leaves.len()] {
            if child == usize::MAX {
                break;
            }
            let part = if child < self.leaves.len() {
                out.leaf_slots[child] = node * FANOUT as u32 + n as u32;
                self.leaves[child]
            } else {
                self.emit(child, depth + 1, out)?
            };
            pack(&mut out.words[offset..offset + NODE_WORDS], n, part)?;
            children[n] = part;
            n += 1;
        }
        let mut parent = Leaf {
            range_key: u32::MAX,
            child_ref: node,
            ..Default::default()
        };
        if depth > 1 {
            parent.min = children[0].min;
            parent.max = children[0].max;
            parent.min_error = f32::MAX;
            parent.lod_bounds = enclosing_sphere(&children[..n]);
            for part in &children[..n] {
                include_box(&mut parent, part);
                parent.min_error = parent.min_error.min(part.min_error);
                parent.max_parent_error = parent.max_parent_error.max(part.max_parent_error);
            }
        }
        Ok(parent)
    }
}

// UE initializes the search by numerically converting the half bits back to
// half. For large errors this may already be below the input. Otherwise jump
// directly to the floor instead of iterating over intervening encodings.
fn floor_half(v: f32) -> u16 {
    if v == 0.0 {
        return 0;
    }
    let rounded = f16::from_f32(v);
    let bits = rounded.to_bits();
    let seed = f16::from_f32(bits as f32);
    if seed.to_f32() <= v {
        seed.to_bits()
    } else if rounded.to_f32() <= v {
        bits
    } else if v < 0.0 {
        bits + 1
    } else {
        bits - 1
    }
}

fn pack(words: &mut [u32], slot: usize, part: Leaf) -> Result<(), &'static str> {
    let a = slot * 4;
    let b = 16 + a;
    let c = 32 + a;
    let d = 48 + slot * 3;
    if !part.lod_bounds.iter().all(|v| v.is_finite()) {
        return Err("hierarchy sphere overflow");
    }
    words[a..a + 4].copy_from_slice(&part.lod_bounds.map(f32::to_bits));
    for i in 0..3 {
        let center = (part.max[i] + part.min[i]) * 0.5;
        let extent = (part.max[i] - part.min[i]) * 0.5;
        if !center.is_finite() || !extent.is_finite() {
            return Err("hierarchy bounds overflow");
        }
        words[b + i] = center.to_bits();
        words[c + i] = extent.to_bits();
    }
    words[b + 3] = (u32::from(floor_half(part.min_error)) << 16)
        | u32::from(f16::from_f32(part.max_parent_error).to_bits());
    words[c + 3] = part.child_ref;
    words[d] = part.range_key;
    words[d + 1] = (part.count << 16) | 0xffff; // no assembly transform
    // No bone indices. Unused children retain the zero-filled slice.
    Ok(())
}

pub fn build(leaves: &[Leaf]) -> Result<Hierarchy, &'static str> {
    // Each branch has at least two children except for a singleton/empty root.
    if leaves.len() > u32::MAX as usize / NODE_WORDS {
        return Err("hierarchy exceeds dword address space");
    }
    for l in leaves {
        if !(1..=511).contains(&l.count) || l.range_key == u32::MAX {
            return Err("invalid hierarchy group part");
        }
        if (0..3).any(|i| !l.min[i].is_finite() || !l.max[i].is_finite() || l.min[i] > l.max[i])
            || !l.lod_bounds.iter().all(|x| x.is_finite())
            || l.lod_bounds[3] < 0.0
        {
            return Err("invalid hierarchy bounds");
        }
        if !l.min_error.is_finite()
            || l.max_parent_error.is_nan()
            || l.max_parent_error < 0.0
            || l.max_parent_error < l.min_error
        {
            return Err("invalid hierarchy error interval");
        }
    }
    let mut builder = Builder {
        leaves,
        branches: Vec::new(),
    };
    let root = builder.root();
    let mut result = Hierarchy {
        words: Vec::with_capacity(builder.branches.len() * NODE_WORDS),
        leaf_slots: vec![u32::MAX; leaves.len()],
        depth: 0,
    };
    builder.emit(root, 1, &mut result)?;
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn part(i: u32) -> Leaf {
        let x = ((i * 137) % 37) as f32 * 0.75;
        let y = ((i * 53) % 17) as f32 * 0.25;
        let z = ((i * 23) % 13) as f32 * 0.5;
        Leaf {
            min: [x - 1.0, y - 0.5, z - 0.25],
            max: [x + 1.0, y + 0.5, z + 0.25],
            lod_bounds: [x, y, z, 1.0 + (i % 5) as f32 * 0.125],
            min_error: 1.0009,
            max_parent_error: 2.001,
            child_ref: u32::MAX,
            count: i % 511 + 1,
            range_key: i,
            mip: 0,
        }
    }

    #[test]
    fn empty_and_unloaded_slots_have_distinct_wire_encodings() {
        assert_eq!(build(&[]).unwrap().words, [0; NODE_WORDS]);
        let h = build(&[part(0)]).unwrap();
        assert_eq!(h.depth, 1);
        assert_eq!(h.leaf_slots, [0]);
        let mut expected = [0; NODE_WORDS];
        expected[3] = 1.0f32.to_bits();
        expected[19] = 0x3c00_4001; // min rounds down, max rounds to nearest
        expected[32..35].copy_from_slice(&[1.0f32, 0.5, 0.25].map(f32::to_bits));
        expected[35] = u32::MAX;
        expected[49] = 0x0001_ffff; // empty range, one cluster, no transform
        assert_eq!(h.words, expected);
    }

    #[test]
    fn half_bounds_follow_the_pinned_encoder_even_at_extremes() {
        let mut l = part(510);
        l.min_error = -f32::MIN_POSITIVE;
        l.max_parent_error = f32::MAX;
        l.child_ref = 1234;
        let h = build(&[l]).unwrap();
        assert_eq!(h.words[19], 0x8001_7c00);
        assert_eq!(h.words[35], 1234);
        assert_eq!(&h.words[48..51], &[510, 0x01ff_ffff, 0]);
        assert_eq!(floor_half(1.000_488_3), 0x3c00);
        assert_eq!(floor_half(0.000_000_057), 0);
        assert_eq!(floor_half(65504.0), f16::from_f32(31743.0).to_bits());
    }

    #[test]
    fn spatial_splits_match_the_ue_17_part_fixture() {
        let leaves = (0..17).map(part).collect::<Vec<_>>();
        let h = build(&leaves).unwrap();
        assert_eq!(h.words.len(), 6 * NODE_WORDS);
        assert_eq!(h.depth, 3);
        // Original BuildHierarchy + BuildHierarchyRecursive, fixed input order.
        assert_eq!(
            h.leaf_slots,
            [4, 16, 11, 6, 18, 13, 8, 21, 15, 10, 5, 17, 12, 7, 20, 14, 9]
        );
        for (i, slot) in h.leaf_slots.iter().enumerate() {
            let start = (*slot as usize / 4) * NODE_WORDS;
            let child = *slot as usize % 4;
            assert_eq!(h.words[start + 48 + child * 3], i as u32);
            assert_eq!(h.words[start + 49 + child * 3] >> 16, leaves[i].count);
        }
    }

    #[test]
    fn sparse_mips_promote_three_coarsest_and_bound_the_rest() {
        let leaves = [0, 3, 4, 7, 8, 10].map(|i| {
            let x = i as f32;
            Leaf {
                min: [x - 1.0, -1.0, -1.0],
                max: [x + 1.0, 1.0, 1.0],
                lod_bounds: [x, 0.0, 0.0, 1.0],
                min_error: x,
                max_parent_error: x + 1.0,
                child_ref: i,
                mip: i,
                ..part(i)
            }
        });
        let h = build(&leaves).unwrap();
        assert_eq!(h.leaf_slots, [4, 5, 6, 0, 1, 2]);
        assert_eq!(h.depth, 2);
        assert_eq!(&h.words[12..16], &[2.0f32, 0.0, 0.0, 3.0].map(f32::to_bits));
        assert_eq!(&h.words[28..31], &[2.0f32, 0.0, 0.0].map(f32::to_bits));
        assert_eq!(&h.words[44..47], &[3.0f32, 1.0, 1.0].map(f32::to_bits));
        assert_eq!(h.words[31], 0x0000_4500); // min 0, max 5
        assert_eq!(h.words[47], 1);
        assert_eq!(&h.words[57..60], &[u32::MAX, 0xffff, 0]);
    }

    #[test]
    fn invalid_parts_cannot_alias_empty_or_interior_slices() {
        let good = part(0);
        for bad in [
            Leaf { count: 0, ..good },
            Leaf { count: 512, ..good },
            Leaf {
                range_key: u32::MAX,
                ..good
            },
            Leaf {
                min: [2.0; 3],
                ..good
            },
            Leaf {
                max: [f32::MAX; 3],
                min: [f32::MAX; 3],
                ..good
            },
            Leaf {
                lod_bounds: [0.0, 0.0, 0.0, -1.0],
                ..good
            },
            Leaf {
                min_error: f32::NAN,
                ..good
            },
            Leaf {
                max_parent_error: 0.0,
                ..good
            },
        ] {
            assert!(build(&[bad]).is_err());
        }
    }
}
