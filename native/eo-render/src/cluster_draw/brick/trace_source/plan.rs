//! Partition the admitted bind mesh without reindexing its vertices. A
//! triangle belongs to a rigid BLAS only if all three corners follow one
//! joint. The trunk and branch retain per-corner skinning in the root BLAS.

use super::{BLADE, COLUMNS, CORNERS, JOINTS, LEAVES, PROTOTYPES, TraceSource, WOOD, WOOD_INDICES};
use anyhow::{Context, Result, ensure};

// The v1 skeleton has 97 trunk/branch joints and 540 terminal shoots.
const FIRST_SHOOT: u16 = 97;
const SHOOTS: usize = JOINTS as usize - FIRST_SHOOT as usize;
const ROOT_FACES: usize = 1_046;
const FACE_COUNT: usize = ((WOOD_INDICES + LEAVES * CORNERS) / 3) as usize;
const PARTS: usize = 2 + SHOOTS * 4;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct PartSpan {
    pub role: u32,
    /// Word offset within Plan::indices, using the full posed buffer's IDs.
    pub first_index: u32,
    pub index_count: u32,
}

#[derive(Debug)]
pub(crate) struct Group {
    /// None is the deforming root. Every other group is a rigid shoot.
    pub joint: Option<u16>,
    pub parts: Vec<PartSpan>,
}

pub(crate) struct Plan {
    pub indices: Vec<u32>,
    pub groups: Vec<Group>,
    /// At part.first_index / 3 + primitive_index, the original face ID in
    /// the verified wood-then-blades stream, before packing by prototype.
    pub source_triangles: Vec<u32>,
}

fn bucket(role: u32, joints: [u16; 3]) -> Result<usize> {
    let [a, b, c] = joints;
    if role < 2 {
        ensure!(
            joints.iter().all(|&j| j < FIRST_SHOOT) && (a != b || b != c),
            "unexpected root joint assignment"
        );
        return Ok(role as usize);
    }
    ensure!(
        role <= BLADE as u32 && a == b && b == c && (FIRST_SHOOT..JOINTS as u16).contains(&a),
        "non-rigid or unbound shoot triangle"
    );
    Ok(2 + usize::from(a - FIRST_SHOOT) * 4 + (role - 2) as usize)
}

fn visit(
    source: &TraceSource,
    mut triangle: impl FnMut(usize, u32, &[u32]) -> Result<()>,
) -> Result<()> {
    let mut next = 0u32;
    for (role, part) in source.parts.iter().enumerate() {
        ensure!(
            part.first_index == next && part.index_count > 0 && part.index_count % 3 == 0,
            "missing or overlapping part {role}"
        );
        next = next
            .checked_add(part.index_count)
            .context("source range overflow")?;
        let range = source
            .indices
            .get(part.first_index as usize..next as usize)
            .context("source part outside the index buffer")?;
        if role == 1 {
            ensure!(next as usize == ROOT_FACES * 3, "unexpected root size");
        }
        if role == BLADE {
            ensure!(part.first_index == WOOD_INDICES, "misplaced blade range");
        }
        for (primitive, ids) in range.chunks_exact(3).enumerate() {
            let primitive = primitive as u32;
            if role == BLADE {
                let start = WOOD + (primitive / (CORNERS / 3)) * COLUMNS;
                ensure!(
                    ids.iter().all(|&i| (start..start + COLUMNS).contains(&i)),
                    "blade triangle crosses placement boundary"
                );
            } else {
                ensure!(
                    ids.iter().all(|&i| i < WOOD),
                    "wood index outside vertex range"
                );
            }
            let face = source
                .face(role as u32, primitive)
                .context("missing vertex address")?;
            triangle(bucket(face.role, face.joints)?, face.source_triangle, ids)?;
        }
    }
    ensure!(
        next as usize == source.indices.len(),
        "unclaimed source indices"
    );
    Ok(())
}

fn claim(seen: &mut [u64], id: u32) -> Result<()> {
    let id = id as usize;
    ensure!(id < FACE_COUNT, "invalid source triangle");
    let word = &mut seen[id / 64];
    let bit = 1u64 << (id % 64);
    ensure!(*word & bit == 0, "duplicate source triangle {id}");
    *word |= bit;
    Ok(())
}

impl Plan {
    pub(crate) fn new(source: &TraceSource) -> Result<Self> {
        ensure!(
            source.indices.len() == FACE_COUNT * 3
                && source.wood_vertices == WOOD
                && source.wood_joints.len() == WOOD as usize
                && source.blade_columns == COLUMNS
                && source.joint_count == JOINTS
                && source.batch_width.checked_mul(source.batch_repeats) == Some(LEAVES)
                && source.vertex_count == WOOD + COLUMNS * LEAVES
                && source
                    .first_vertex
                    .checked_add(WOOD + source.batch_width * COLUMNS)
                    .is_some_and(|end| end <= u32::MAX / 8)
                && source.source_blades.len() == LEAVES as usize
                && source.source_blades.iter().all(|&i| i < LEAVES)
                && source.blades.len() == LEAVES as usize
                && source
                    .blades
                    .iter()
                    .all(|b| u32::from(b.prototype) < PROTOTYPES),
            "invalid fig source layout"
        );

        // A bit per original face and one counter per output part. No
        // triangle sort or per-face allocation; equal keys keep draw order.
        let mut cursor = vec![0u32; PARTS];
        let mut seen = vec![0u64; FACE_COUNT.div_ceil(64)];
        visit(source, |slot, id, _| {
            claim(&mut seen, id)?;
            cursor[slot] += 3;
            Ok(())
        })?;
        drop(seen);

        let mut groups = Vec::with_capacity(SHOOTS + 1);
        let mut next = 0u32;
        let mut spans = cursor.iter_mut();
        for group in 0..=SHOOTS {
            let (joint, roles) = if group == 0 {
                (None, 0..2)
            } else {
                (Some(FIRST_SHOOT + (group - 1) as u16), 2..6)
            };
            let mut parts = Vec::with_capacity(roles.len());
            for role in roles {
                let word = spans.next().context("missing part counter")?;
                let index_count = *word;
                ensure!(index_count > 0, "empty fig part {role} for joint {joint:?}");
                parts.push(PartSpan {
                    role,
                    first_index: next,
                    index_count,
                });
                *word = next;
                next += index_count;
            }
            groups.push(Group { joint, parts });
        }
        ensure!(
            next as usize == source.indices.len() && spans.next().is_none(),
            "fig partition misses source triangles"
        );

        let mut indices = vec![0; source.indices.len()];
        let mut source_triangles = vec![0; FACE_COUNT];
        visit(source, |slot, id, tri| {
            let at = cursor[slot] as usize;
            indices[at..at + 3].copy_from_slice(tri);
            source_triangles[at / 3] = id;
            cursor[slot] += 3;
            Ok(())
        })?;
        Ok(Self {
            indices,
            groups,
            source_triangles,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rigid_vegetation::source::{SURVEY_ROW, VerifiedFig};

    #[test]
    fn trace_plan_rejects_wrong_joint_owners_and_bad_source_ids() -> Result<()> {
        assert_eq!(bucket(0, [0, 1, 1])?, 0);
        assert_eq!(bucket(1, [4, 96, 4])?, 1);
        assert_eq!(bucket(2, [97; 3])?, 2);
        assert_eq!(bucket(5, [636; 3])?, 2161);
        for (role, ids) in [
            (0, [0; 3]),
            (1, [4, 5, 97]),
            (2, [96; 3]),
            (3, [97, 97, 98]),
            (4, [u16::MAX; 3]),
            (5, [637; 3]),
            (6, [97; 3]),
        ] {
            assert!(bucket(role, ids).is_err());
        }
        let mut seen = vec![0; FACE_COUNT.div_ceil(64)];
        for id in [0, 63, 64, 640_435] {
            claim(&mut seen, id)?;
            assert!(claim(&mut seen, id).is_err());
        }
        assert!(claim(&mut seen, 640_436).is_err());
        assert!(claim(&mut seen, u32::MAX).is_err());
        Ok(())
    }

    #[test]
    #[ignore = "requires the optional pinned vegetation set, CPU only"]
    fn trace_plan_preserves_every_source_face_and_joint() -> Result<()> {
        let fig = VerifiedFig::load()?.context("missing verified fig")?;
        let donor = crate::props_lib2::SURVEY_BASE as usize
            + eo_props::survey_models::index(SURVEY_ROW).context("missing survey donor")?;
        let mut lib = super::super::tests::library(donor);
        lib.admit_fig(
            &fig,
            &wgpu::Limits::default(),
            crate::props::INSTANCE_CAPACITY,
        )?;
        let mut source = TraceSource::new(&lib)?;
        drop(lib);
        let plan = Plan::new(&source)?;
        assert_eq!(plan.groups.len(), 541);
        assert_eq!(
            plan.groups.iter().map(|g| g.parts.len()).sum::<usize>(),
            2162
        );
        assert_eq!(plan.indices.len(), 640_436 * 3);
        assert_eq!(plan.source_triangles.len(), 640_436);

        // Independently recover the source geometry via the verified GLB
        // streams. Every original ID occurs once, every input corner stays
        // in winding order, and each part keeps its packed draw order.
        let wood = fig.wood.model();
        let leaves = fig.leaves.model();
        let mut seen = vec![false; 640_436];
        let mut next = 0;
        let mut root = 0;
        for (g, group) in plan.groups.iter().enumerate() {
            let roles = if g == 0 {
                assert!(group.joint.is_none());
                0..2
            } else {
                assert_eq!(group.joint, Some(96 + g as u16));
                2..6
            };
            assert!(group.parts.iter().map(|part| part.role).eq(roles));
            for part in &group.parts {
                assert_eq!(part.first_index as usize, next);
                assert!(part.index_count > 0 && part.index_count.is_multiple_of(3));
                let end = next + part.index_count as usize;
                let mut prior = None;
                for at in (next..end).step_by(3) {
                    let id = plan.source_triangles[at / 3] as usize;
                    assert!(
                        !std::mem::replace(&mut seen[id], true),
                        "duplicate face {id}"
                    );
                    let tri = &plan.indices[at..at + 3];
                    let draw_face = if part.role < 5 {
                        let src = &wood.parts[part.role as usize];
                        assert!(
                            (src.first_index..src.first_index + src.index_count)
                                .contains(&(id as u32 * 3))
                        );
                        assert_eq!(tri, &wood.indices[id * 3..id * 3 + 3]);
                        let joints = [0, 1, 2].map(|i| fig.wood_joints[tri[i] as usize]);
                        if let Some(joint) = group.joint {
                            assert_eq!(joints, [joint; 3]);
                        } else {
                            assert!(joints[0] != joints[1] || joints[1] != joints[2]);
                            root += 1;
                        }
                        id
                    } else {
                        let local = id - wood.indices.len() / 3;
                        let leaf = &fig.instances[local / 20];
                        assert_eq!(group.joint, Some(leaf.joint as u16));
                        let slot = (tri[0] as usize - wood.positions.len()) / 17;
                        assert_eq!(source.source_blades[slot], leaf.source_blade);
                        let first = leaf.prototype as usize * 60 + (local % 20) * 3;
                        let base = wood.positions.len() + slot * 17;
                        for j in 0..3 {
                            let v =
                                leaves.indices[first + j] as usize - leaf.prototype as usize * 17;
                            assert!(v < 17);
                            assert_eq!(tri[j] as usize, base + v);
                        }
                        wood.indices.len() / 3 + slot * 20 + local % 20
                    };
                    assert!(prior.is_none_or(|old| old < draw_face));
                    prior = Some(draw_face);
                }
                next = end;
            }
        }
        assert_eq!(next, plan.indices.len());
        assert!(seen.into_iter().all(|v| v));
        assert_eq!((root, next / 3 - root), (1046, 639_390));

        // Inject independent failures into the same admitted source.
        let old = std::mem::replace(&mut source.indices[0], u32::MAX);
        assert!(Plan::new(&source).is_err());
        source.indices[0] = old;
        source.parts[1].first_index += 3;
        assert!(Plan::new(&source).is_err());
        source.parts[1].first_index -= 3;
        let a = source.indices[source.parts[2].first_index as usize] as usize;
        let joint = source.wood_joints[a];
        source.wood_joints[a] = if joint == 97 { 98 } else { 97 };
        assert!(Plan::new(&source).is_err());
        source.wood_joints[a] = joint;
        source.source_blades[0] = source.source_blades[1];
        assert!(Plan::new(&source).is_err());
        Ok(())
    }
}
