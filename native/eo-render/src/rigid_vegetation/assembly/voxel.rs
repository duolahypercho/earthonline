// Copyright Epic Games, Inc. All Rights Reserved.
// Use of this file is governed by the Unreal Engine End User License Agreement in LICENSE.md
// (https://www.unrealengine.com/eula), unless a custom license from Epic governs your use.
// Modified for Earth Online. See UPSTREAM.json for upstream files, changes and licence details.

pub mod deformation;
#[cfg(test)]
mod fixture;
pub mod material;
pub mod sampling;
mod triangles;

pub use triangles::{Triangle, for_each_triangle};

use anyhow::{Result, ensure};

/// One 4×4×4 block in the local grid. Bit x + 4*y + 16*z addresses a cell.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Brick {
    pub origin: [i32; 3],
    pub occupied: u64,
    pub first: u16,
    pub bone: u16,
}

const COORD: u32 = (1 << 19) - 1;

impl Brick {
    /// Order is the five native word lanes expected by the GPU. The on-disk order is little endian.
    pub fn pack(self) -> Result<[u32; 5]> {
        let m = self.occupied;
        ensure!(m != 0, "empty voxel brick");
        ensure!(
            self.origin
                .into_iter()
                .all(|v| (-262144..=262143).contains(&v)),
            "voxel anchor outside signed 19 bits"
        );
        let [x, y, z] = self.origin.map(|v| (v as u32) & COORD);
        let mut remaining = m;
        let mut hi = [0u32; 3];
        while remaining != 0 {
            let i = remaining.trailing_zeros();
            for (axis, high) in hi.iter_mut().enumerate() {
                *high = (*high).max((i >> (2 * axis)) & 3);
            }
            remaining &= remaining - 1;
        }
        let rev = m.reverse_bits();
        Ok([
            rev as u32,
            (rev >> 32) as u32,
            hi[0] | hi[1] << 2 | hi[2] << 4 | x << 6 | (y & 127) << 25,
            (y >> 7) | (z << 12),
            u32::from(self.first) | u32::from(self.bone) << 16,
        ])
    }

    pub fn unpack(words: [u32; 5]) -> Result<Self> {
        let [a, b, c, d, e] = words;
        let signed = |v: u32| ((v << 13) as i32) >> 13;
        let brick = Self {
            origin: [
                signed(c >> 6),
                signed((c >> 25) | (d << 7)),
                signed(d >> 12),
            ],
            occupied: (u64::from(a) | u64::from(b) << 32).reverse_bits(),
            first: e as u16,
            bone: (e >> 16) as u16,
        };
        ensure!(
            brick.pack()? == words,
            "noncanonical voxel brick bounds or reserved bit"
        );
        Ok(brick)
    }

    /// Returns the attribute index within the parent cluster. The caller checks the stream length.
    pub fn vertex(self, cell: [i32; 3]) -> Option<usize> {
        let mut flat = 0u32;
        for (axis, c) in cell.into_iter().enumerate() {
            let d = c.checked_sub(self.origin[axis])? as u32;
            if d >= 4 {
                return None;
            }
            flat |= d << (axis * 2);
        }
        let b = 1u64 << flat;
        (self.occupied & b != 0)
            .then(|| usize::from(self.first) + (self.occupied & (b - 1)).count_ones() as usize)
    }
}

use std::collections::{BTreeMap, BTreeSet};

// A partition contains at most 128 bricks. The triangle vertex-reference
// bitmask does not apply to voxel vertices, which are stored for every cell.
const MAX_BRICKS: usize = 128;
const MAX_MATERIALS: u32 = 64;

fn pack_reference(origin: [i32; 3], occupied: u64, first: usize, bone: u32) -> Result<[u32; 5]> {
    Brick {
        origin,
        occupied,
        first: u16::try_from(first)?,
        bone: u16::try_from(bone)?,
    }
    .pack()
}

/// One occupied point, carried rigidly by one full-weight joint.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Cell {
    pub position: [i32; 3],
    pub material: u32,
    pub bone: u16,
}

#[derive(Debug, PartialEq, Eq)]
pub struct ClusterBricks {
    pub blocks: Vec<[u32; 5]>,
    pub materials: Vec<u32>,
    /// Attribute order in the blocks, expressed as indices in the input cell slice.
    pub sources: Vec<u16>,
}

fn at(anchor: [i32; 3], bit: u32) -> [i32; 3] {
    std::array::from_fn(|i| anchor[i] + ((bit >> (2 * i)) & 3) as i32)
}

/// Group one prepartitioned cluster. Order aligned candidates by material and
/// Z/Y/X, then shift each to the lower corner of its unclaimed cells. Shifting
/// can consume cells in a neighboring candidate, including all of its cells.
pub fn group(cells: &[Cell]) -> Result<ClusterBricks> {
    ensure!(
        !cells.is_empty() && cells.len() <= MAX_BRICKS * 64,
        "invalid voxel cluster size"
    );
    let mut pending = BTreeMap::new();
    let mut candidates = BTreeSet::new();
    for (i, c) in cells.iter().enumerate() {
        ensure!(
            c.position
                .into_iter()
                .all(|v| (-262144..=262146).contains(&v)),
            "unrepresentable voxel cell"
        );
        ensure!(c.material < MAX_MATERIALS, "unrepresentable voxel material");
        ensure!(
            pending.insert(c.position, i as u16).is_none(),
            "duplicate occupied voxel"
        );
        let [x, y, z] = c.position.map(|v| v & !3);
        candidates.insert((c.material, z, y, x));
    }
    let mut out = ClusterBricks {
        blocks: Vec::new(),
        materials: Vec::new(),
        sources: Vec::with_capacity(cells.len()),
    };
    for (material, z, y, x) in candidates {
        let mut anchor = [i32::MAX; 3];
        for b in 0..64 {
            let p = at([x, y, z], b);
            if pending
                .get(&p)
                .is_some_and(|&i| cells[i as usize].material == material)
            {
                for j in 0..3 {
                    anchor[j] = anchor[j].min(p[j]);
                }
            }
        }
        if anchor[0] == i32::MAX {
            continue;
        }
        ensure!(
            out.blocks.len() < MAX_BRICKS,
            "too many bricks for one cluster"
        );
        let first = out.sources.len();
        let mut occupied = 0u64;
        // Keep first occupancy order for equal-weight influences. Numeric
        // joint IDs and the order in which the caller submits cells can vary.
        let mut counts = Vec::<(u16, u32)>::new();
        for b in 0..64 {
            let p = at(anchor, b);
            let Some(&i) = pending.get(&p) else { continue };
            let sample = cells[i as usize];
            if sample.material != material {
                continue;
            }
            pending.remove(&p);
            occupied |= 1u64 << b;
            out.sources.push(i);
            if let Some((_, n)) = counts.iter_mut().find(|(bone, _)| *bone == sample.bone) {
                *n += 1;
            } else {
                counts.push((sample.bone, 1));
            }
        }
        let (bone, _) = counts.into_iter().fold(
            (0, 0),
            |best, next| if next.1 > best.1 { next } else { best },
        );
        out.blocks
            .push(pack_reference(anchor, occupied, first, u32::from(bone))?);
        out.materials.push(material);
    }
    ensure!(
        pending.is_empty() && out.sources.len() == cells.len(),
        "unassigned voxel"
    );
    Ok(out)
}

/// Split one caller-bounded input by material and rigid joint before packing.
/// Keep the original attribute addresses, even when the same four-cell cube
/// contains independently moving parts. A split can require a new partition.
pub fn motion_groups(cells: &[Cell]) -> Result<ClusterBricks> {
    ensure!(
        !cells.is_empty() && cells.len() <= MAX_BRICKS * 64,
        "invalid voxel cluster size"
    );
    let mut seen = BTreeSet::new();
    let mut buckets = BTreeMap::<(u32, u16), Vec<u16>>::new();
    for (i, c) in cells.iter().enumerate() {
        ensure!(seen.insert(c.position), "duplicate occupied voxel");
        buckets
            .entry((c.material, c.bone))
            .or_default()
            .push(i as u16);
    }
    let mut result = ClusterBricks {
        blocks: Vec::new(),
        materials: Vec::new(),
        sources: Vec::with_capacity(cells.len()),
    };
    for ((material, bone), ids) in buckets {
        let selected = ids
            .iter()
            .map(|&i| cells[usize::from(i)])
            .collect::<Vec<_>>();
        let packed = group(&selected)?;
        ensure!(
            result.blocks.len() + packed.blocks.len() <= MAX_BRICKS,
            "motion grouping exceeds partition capacity"
        );
        let offset = result.sources.len();
        for words in packed.blocks {
            let mut brick = Brick::unpack(words)?;
            ensure!(brick.bone == bone, "unexpected joint in rigid stream");
            brick.first = u16::try_from(offset + usize::from(brick.first))?;
            result.blocks.push(brick.pack()?);
            result.materials.push(material);
        }
        result
            .sources
            .extend(packed.sources.into_iter().map(|i| ids[usize::from(i)]));
    }
    Ok(result)
}

#[cfg(test)]
mod motion_tests {
    use super::*;

    #[test]
    fn single_owner_groups_keep_input_links_material_and_motion() -> Result<()> {
        let cells = [(5, 21), (3, 4), (5, 8), (5, 21)]
            .into_iter()
            .enumerate()
            .map(|(i, (material, bone))| Cell {
                position: [i as i32 - 4, -1, 1],
                material,
                bone,
            })
            .collect::<Vec<_>>();
        let standard = group(&cells)?;
        let packed = motion_groups(&cells)?;
        assert_eq!(standard.blocks.len(), 2);
        assert_eq!(packed.blocks.len(), 3);
        assert_eq!(packed.materials, [3, 5, 5]);
        let mut seen = BTreeSet::new();
        for (i, &words) in packed.blocks.iter().enumerate() {
            let brick = Brick::unpack(words)?;
            for bit in 0..64 {
                if brick.occupied & (1u64 << bit) == 0 {
                    continue;
                }
                let p = at(brick.origin, bit);
                let source = usize::from(packed.sources[brick.vertex(p).unwrap()]);
                assert!(seen.insert(source));
                assert_eq!(
                    cells[source],
                    Cell {
                        position: p,
                        material: packed.materials[i],
                        bone: brick.bone
                    }
                );
            }
        }
        assert_eq!(seen.len(), cells.len());
        assert!(motion_groups(&[]).is_err());
        let duplicate = [
            cells[0],
            Cell {
                bone: 8,
                ..cells[0]
            },
        ];
        assert!(motion_groups(&duplicate).is_err());
        let many = (0..=128)
            .map(|i| Cell {
                position: [i, 0, 0],
                bone: i as u16,
                material: 5,
            })
            .collect::<Vec<_>>();
        assert!(group(&many).is_ok());
        assert!(motion_groups(&many).is_err());
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn check(brick: Brick, words: [u32; 5]) {
        assert_eq!(brick.pack().unwrap(), words);
        let decoded = Brick::unpack(words).unwrap();
        assert_eq!(decoded, brick);
        let mut cursor = usize::from(brick.first);
        for z in 0..4 {
            for y in 0..4 {
                for x in 0..4 {
                    let bit = x + y * 4 + z * 16;
                    let cell = [
                        brick.origin[0] + x,
                        brick.origin[1] + y,
                        brick.origin[2] + z,
                    ];
                    let present = brick.occupied & (1_u64 << bit) != 0;
                    assert_eq!(decoded.vertex(cell), present.then_some(cursor));
                    cursor += usize::from(present);
                }
            }
        }
    }

    #[test]
    fn packed_coordinates_extents_and_rank_match_reference_lanes() {
        for (origin, occupied, first, bone, expected) in [
            ([0, 0, 0], 1, 0, 0, [0, 0x8000_0000, 0, 0, 0]),
            (
                [-262144, 262143, -32768],
                0x8000_0000_0000_0001,
                u16::MAX,
                636,
                [1, 0x8000_0000, 0xff00_003f, 0x7800_07ff, 0x027c_ffff],
            ),
            (
                [-17, -911, 57],
                0x2004_4202_0001_03f0,
                120,
                74,
                [
                    0x4042_2004,
                    0x0fc0_8000,
                    0xe3ff_fbff,
                    0x0003_9ff8,
                    0x004a_0078,
                ],
            ),
        ] {
            check(
                Brick {
                    origin,
                    occupied,
                    first,
                    bone,
                },
                expected,
            );
        }
    }

    #[test]
    fn invalid_bricks_and_outside_coordinates_are_rejected() {
        let b = Brick {
            origin: [1, -1, 0],
            occupied: u64::MAX,
            first: 0,
            bone: 0,
        };
        assert!(Brick { occupied: 0, ..b }.pack().is_err());
        for axis in 0..3 {
            for bad in [-262145, 262144] {
                let mut bad_origin = b;
                bad_origin.origin[axis] = bad;
                assert!(bad_origin.pack().is_err());
            }
            for value in [i32::MIN, b.origin[axis] - 1, b.origin[axis] + 4, i32::MAX] {
                let mut cell = b.origin;
                cell[axis] = value;
                assert_eq!(b.vertex(cell), None);
            }
        }
        for (word, mask) in [(3, 1 << 31), (2, 1), (2, 1 << 2), (2, 1 << 4)] {
            let mut bad = b.pack().unwrap();
            bad[word] ^= mask;
            assert!(Brick::unpack(bad).is_err());
        }
        assert!(Brick::unpack([0; 5]).is_err());
        assert!(pack_reference([0; 3], 1, 65536, 0).is_err());
        assert!(pack_reference([0; 3], 1, 0, 65536).is_err());
    }

    #[test]
    fn grouping_preserves_source_identity_across_signed_origins_and_materials() -> Result<()> {
        let cells = [
            [-5, -3, 2, 3],
            [-4, -3, 2, 3],
            [-3, -3, 2, 3],
            [-2, -3, 2, 3],
            [0, 0, 0, 3],
            [1, 0, -1, 3],
            [1, -1, 0, 2],
            [1, 1, 1, 2],
            [1, 1, 2, 2],
            [-1, -1, -1, 4],
            [-1, -2, -2, 4],
        ]
        .map(|[x, y, z, m]| Cell {
            position: [x, y, z],
            material: m as u32,
            bone: 40,
        });
        let sorted = group(&cells)?;
        assert_eq!(sorted.materials, [2, 3, 3, 3, 4]);
        assert_eq!(sorted.sources, [6, 7, 8, 5, 0, 1, 2, 3, 4, 10, 9]);
        let masks = [0x100_0100_0001, 1, 15, 1, 0x10_0001];
        assert_eq!(sorted.blocks.len(), masks.len());
        for ((&words, &material), mask) in sorted.blocks.iter().zip(&sorted.materials).zip(masks) {
            let b = Brick::unpack(words)?;
            assert_eq!(b.occupied, mask);
            assert_eq!(b.bone, 40);
            for bit in 0..64 {
                if let Some(k) = b.vertex(at(b.origin, bit)) {
                    let sample = cells[sorted.sources[k] as usize];
                    assert_eq!(sample.position, at(b.origin, bit));
                    assert_eq!(sample.material, material);
                }
            }
        }
        let mut backwards = cells;
        backwards.reverse();
        let other = group(&backwards)?;
        assert_eq!(other.blocks, sorted.blocks);
        assert_eq!(other.materials, sorted.materials);
        for (a, b) in sorted.sources.iter().zip(&other.sources) {
            assert_eq!(cells[*a as usize], backwards[*b as usize]);
        }
        Ok(())
    }

    #[test]
    fn dominant_joint_uses_first_occupied_cell_on_equal_weights() -> Result<()> {
        let sample = |x, bone| Cell {
            position: [x, 0, 0],
            material: 4,
            bone,
        };
        let tied = [sample(3, 1), sample(2, 9), sample(1, 1), sample(0, 9)];
        let g = group(&tied)?;
        assert_eq!(Brick::unpack(g.blocks[0])?.bone, 9);
        let g = group(&[tied[0], tied[2], tied[3]])?;
        assert_eq!(Brick::unpack(g.blocks[0])?.bone, 1);
        Ok(())
    }

    #[test]
    fn partition_limits_count_bricks_not_triangle_vertices() -> Result<()> {
        let base = Cell {
            position: [0; 3],
            material: 63,
            bone: 636,
        };
        assert!(group(&[]).is_err());
        assert!(group(&[base, base]).is_err());
        assert!(
            group(&[
                base,
                Cell {
                    material: 0,
                    ..base
                }
            ])
            .is_err()
        );
        assert!(
            group(&[Cell {
                material: 64,
                ..base
            }])
            .is_err()
        );
        let dense: Vec<_> = (0..8192)
            .map(|i| Cell {
                position: [i % 512, i / 512 % 4, i / 2048],
                ..base
            })
            .collect();
        let packed = group(&dense)?;
        assert_eq!(packed.blocks.len(), 128);
        assert_eq!(packed.sources.len(), 8192);
        assert_eq!(Brick::unpack(packed.blocks[127])?.first, 8128);
        let sparse: Vec<_> = (0..129)
            .map(|i| Cell {
                position: [4 * i, 0, 0],
                ..base
            })
            .collect();
        assert!(group(&sparse).is_err());
        let mut extra = dense;
        extra.push(Cell {
            position: [0, 0, 4],
            ..base
        });
        assert!(group(&extra).is_err());
        let edge = |x| Cell {
            position: [x, 0, 0],
            ..base
        };
        assert_eq!(
            Brick::unpack(group(&[edge(262143), edge(262146)])?.blocks[0])?.occupied,
            9
        );
        assert!(group(&[edge(262144)]).is_err());
        assert!(group(&[edge(262147)]).is_err());
        assert!(group(&[edge(-262145)]).is_err());
        Ok(())
    }

    #[test]
    #[ignore = "requires EO_VOXEL_BRICK_VECTORS from the pinned source comparison"]
    fn source_encoder_reference_words() -> Result<()> {
        use sha2::{Digest, Sha256};
        use std::fmt::Write;
        let text = std::fs::read_to_string(std::env::var("EO_VOXEL_BRICK_VECTORS")?)?;
        let mut hash = String::new();
        for x in Sha256::digest(text.as_bytes()) {
            write!(&mut hash, "{x:02x}")?;
        }
        assert_eq!(
            hash,
            "855e267a7133b69b1bcc885687b7d2d8b1b70ee115a4b07e584e8022f9a5413b"
        );
        assert_eq!(text.lines().count(), 4176);
        for line in text.lines() {
            let row = line.split_whitespace().collect::<Vec<_>>();
            assert_eq!(row.len(), 11);
            let b = Brick {
                occupied: row[0].parse()?,
                origin: [row[1].parse()?, row[2].parse()?, row[3].parse()?],
                first: row[4].parse()?,
                bone: row[5].parse()?,
            };
            check(b, std::array::from_fn(|i| row[i + 6].parse().unwrap()));
        }
        Ok(())
    }
}
