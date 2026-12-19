// Copyright Epic Games, Inc. All Rights Reserved.
// Use of this file is governed by the Unreal Engine End User License Agreement in ../LICENSE.md
// (https://www.unrealengine.com/eula), unless a custom license from Epic governs your use.
// Modified for Earth Online. See ../UPSTREAM.json for upstream files, changes and licence details.

//! Stream the verified tree in source order. Batch packing can sort leaves by
//! shape, so resolve the source blade IDs before assigning face IDs.

use crate::rigid_vegetation::{assembly::Packed, source::VerifiedFig};
use anyhow::{Context, Result, ensure};
use glam::{DMat3, DVec3, Vec3};

/// All positions are tree-local metres, Y up. Winding follows the GLB.
/// Vertex IDs address either the wood or the compact prototype streams. They
/// are enough to recover UVs, tangents and pigment given a hit barycentric.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Triangle {
    pub positions: [[f32; 3]; 3],
    pub normals: [[f32; 3]; 3],
    pub joints: [u16; 3],
    pub material: u32,
    pub vertices: [u32; 3],
    pub source_triangle: u32,
    pub prototype: Option<u32>,
    pub source_blade: Option<u32>,
}

const LEAF_INDICES: usize = 60;
const LEAF_VERTICES: usize = 17;
const LEAF_ROLE: u32 = 5;

fn remap(fig: &VerifiedFig, packed: &Packed) -> Result<Vec<usize>> {
    ensure!(
        packed.ids().len() == fig.instances.len(),
        "instance count changed during packing"
    );
    let mut slots = vec![usize::MAX; fig.instances.len()];
    for batch in packed.batches() {
        ensure!(
            batch.material_remap == [LEAF_ROLE]
                && fig.prototypes.get(batch.part_id as usize) == Some(&batch.source_id),
            "invalid blade material or source ID"
        );
        for slot in batch.instances.clone() {
            let source = *packed.ids().get(slot).context("missing packed leaf")? as usize;
            let candidate = fig
                .instances
                .get(source)
                .context("unexpected blade index")?;
            ensure!(
                slots[source] == usize::MAX
                    && candidate.source_blade as usize == source
                    && candidate.prototype == batch.part_id,
                "ambiguous leaf remap"
            );
            let influences = packed.influences(slot).context("missing attachment")?;
            ensure!(
                influences.len() == 1
                    && influences[0].weight == 255
                    && influences[0].joint == candidate.joint,
                "changed leaf attachment"
            );
            slots[source] = slot;
        }
    }
    ensure!(!slots.contains(&usize::MAX), "missing blade");
    Ok(slots)
}

/// Visit every indexed triangle once. The geometric source remains compact
/// and callers may stream the result directly to a cooker.
pub fn for_each_triangle(
    fig: &VerifiedFig,
    visit: impl FnMut(Triangle) -> Result<()>,
) -> Result<()> {
    let packed = fig.packed_leaves(LEAF_ROLE)?;
    for_each_packed(fig, &packed, visit)
}

fn for_each_packed(
    fig: &VerifiedFig,
    packed: &Packed,
    mut visit: impl FnMut(Triangle) -> Result<()>,
) -> Result<()> {
    let wood = fig.wood.model();
    let leaves = fig.leaves.model();
    ensure!(
        wood.positions.len() == fig.wood_joints.len()
            && fig.wood_streams.normals.len() == wood.positions.len()
            && fig.leaf_streams.normals.len() == leaves.positions.len(),
        "incomplete corner data"
    );
    let slots = remap(fig, packed)?;
    let mut source_triangle = 0;
    for block in &wood.parts {
        let offset = block.first_index as usize;
        let end = offset
            .checked_add(block.index_count as usize)
            .context("wood index overflow")?;
        let indices = wood
            .indices
            .get(offset..end)
            .context("invalid wood range")?;
        ensure!(
            offset / 3 == source_triangle as usize
                && indices.len() % 3 == 0
                && offset % 3 == 0
                && block.material < LEAF_ROLE,
            "invalid wood primitive"
        );
        for tri in indices.chunks_exact(3) {
            let vertices = [tri[0], tri[1], tri[2]];
            ensure!(
                vertices
                    .iter()
                    .all(|&v| (v as usize) < wood.positions.len()),
                "invalid wood vertex"
            );
            let joints = vertices.map(|v| fig.wood_joints[v as usize]);
            ensure!(
                joints.iter().all(|&j| usize::from(j) < fig.joints.len()),
                "invalid wood corner owner"
            );
            visit(Triangle {
                positions: vertices.map(|v| wood.positions[v as usize]),
                normals: vertices.map(|v| fig.wood_streams.normals[v as usize]),
                joints,
                material: block.material,
                vertices,
                source_triangle,
                prototype: None,
                source_blade: None,
            })?;
            source_triangle += 1;
        }
    }
    ensure!(
        source_triangle as usize * 3 == wood.indices.len(),
        "omitted wood faces"
    );
    for (blade, slot) in fig.instances.iter().zip(slots) {
        let matrix = packed.local(slot).context("missing part transform")?;
        let linear = DMat3::from_cols_array_2d(&matrix.map(|r| [r[0], r[1], r[2]])).transpose();
        let base = DVec3::from(matrix.map(|r| r[3]));
        ensure!(
            linear.is_finite() && base.is_finite() && linear.determinant() > 0.,
            "invalid part orientation"
        );
        // Match the rotation-only normal transform used by the source voxel trace.
        let rotate = DMat3::from_cols(
            linear.x_axis.normalize(),
            linear.y_axis.normalize(),
            linear.z_axis.normalize(),
        );
        let start = blade.prototype as usize * LEAF_VERTICES;
        let range = start..start + LEAF_VERTICES;
        ensure!(
            range.end <= leaves.positions.len() && (blade.joint as usize) < fig.joints.len(),
            "bad prototype range"
        );
        let world: [_; LEAF_VERTICES] = std::array::from_fn(|i| {
            let v = Vec3::from(leaves.positions[start + i]).as_dvec3();
            (linear * v + base).as_vec3().to_array()
        });
        let normals: [_; LEAF_VERTICES] = std::array::from_fn(|i| {
            (rotate * Vec3::from(fig.leaf_streams.normals[start + i]).as_dvec3())
                .as_vec3()
                .to_array()
        });
        let first = blade.prototype as usize * LEAF_INDICES;
        let indices = leaves
            .indices
            .get(first..first + LEAF_INDICES)
            .context("missing prototype faces")?;
        let joint = u16::try_from(blade.joint)?;
        for tri in indices.chunks_exact(3) {
            let vertices = [tri[0], tri[1], tri[2]];
            ensure!(
                vertices.iter().all(|&v| range.contains(&(v as usize))),
                "cross-prototype face"
            );
            visit(Triangle {
                positions: vertices.map(|v| world[v as usize - start]),
                normals: vertices.map(|v| normals[v as usize - start]),
                joints: [joint; 3],
                material: LEAF_ROLE,
                vertices,
                source_triangle,
                prototype: Some(blade.prototype),
                source_blade: Some(blade.source_blade),
            })?;
            source_triangle += 1;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "requires the verified optional vegetation set"]
    fn packed_fig_preserves_source_corner_winding_and_attachment() -> Result<()> {
        let fig = VerifiedFig::load()?.context("missing verified fig")?;
        let mut by_role = [0usize; 6];
        let mut mixed = 0;
        let mut visited = 0;
        let mut max_error = 0.0_f64;
        let wood = fig.wood.model();
        let leaves = fig.leaves.model();
        for_each_triangle(&fig, |t| {
            assert_eq!(t.source_triangle as usize, visited);
            by_role[t.material as usize] += 1;
            assert!(
                t.normals
                    .iter()
                    .all(|n| (Vec3::from(*n).length_squared() - 1.).abs() < 1e-5)
            );
            if t.joints.iter().any(|&j| j != t.joints[0]) {
                mixed += 1;
                assert!(t.material <= 1);
            }
            if let Some(blade) = t.source_blade {
                let i = (visited - wood.indices.len() / 3) / 20;
                assert_eq!(blade as usize, i);
                let leaf = fig.instances[i];
                assert_eq!(t.prototype, Some(leaf.prototype));
                assert_eq!(t.joints, [leaf.joint as u16; 3]);
                let k = leaf.prototype as usize * 60 + (visited - wood.indices.len() / 3) % 20 * 3;
                assert_eq!(&leaves.indices[k..k + 3], t.vertices);
                for (v, p) in t.vertices.into_iter().zip(t.positions) {
                    let [x, y, z] = leaves.positions[v as usize].map(f64::from);
                    let predicted = leaf.local.map(|r| r[0] * x + r[1] * y + r[2] * z + r[3]);
                    max_error = max_error
                        .max((DVec3::from(predicted) - DVec3::from(p.map(f64::from))).length());
                }
            } else {
                let k = visited * 3;
                assert_eq!(&wood.indices[k..k + 3], t.vertices);
                assert_eq!(t.positions, t.vertices.map(|v| wood.positions[v as usize]));
                assert_eq!(t.joints, t.vertices.map(|v| fig.wood_joints[v as usize]));
            }
            visited += 1;
            Ok(())
        })?;
        assert_eq!(visited, 640436);
        assert_eq!(by_role, [64, 982, 6480, 33507, 78183, 521220]);
        assert_eq!(mixed, 1046);
        assert!(max_error < 2e-6, "{max_error} m");
        Ok(())
    }
}
