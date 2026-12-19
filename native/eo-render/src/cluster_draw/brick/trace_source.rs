//! Immutable full-resolution topology for one admitted fig. Geometry-local
//! vertex IDs address a *posed* output buffer. The input address is a pair
//! (PropVertex, repeat) in the original draw. The existing pr_fig_vertex
//! reads its rest data and the current palette. No copied pose or animation.

pub(crate) mod plan;

use crate::{
    props_lib::{GpuPropMesh, P_CUT, P_GLB_MAPS, P_LEAF, P_TEX, PropLibrary, PropVertex},
    rigid_vegetation::draw::MESH,
};
use anyhow::{Context, Result, ensure};

// The verified v1 draw packet (rigid_vegetation/{source,draw}.rs). Limit
// expansion to this topology even if a damaged header asks for more.
const HEADER: usize = 16;
const WOOD: u32 = 169_910;
const WOOD_INDICES: u32 = 357_648;
const LEAVES: u32 = 26_061;
const COLUMNS: u32 = 17;
const CORNERS: u32 = 60;
const PROTOTYPES: u32 = 2_964;
const JOINTS: u32 = 637;
const BLADE: usize = 5;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Part {
    /// Local u32 index offsets, never byte addresses or global prop indices.
    pub first_index: u32,
    pub index_count: u32,
    /// The actual PropLibrary material, not a city material table index.
    pub material: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct VertexAddress {
    /// Absolute input vertex in PropLibrary::vertices. Supply repeat as
    /// pr_fig_vertex's ii when visibility lookup is unnecessary.
    pub prop_vertex: u32,
    pub repeat: u32,
    /// Wood stream index, or compact prototype stream index for a blade.
    pub source_vertex: u32,
    pub joint: u16,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Face {
    pub source_triangle: u32,
    pub role: u32,
    pub material: u32,
    pub vertices: [u32; 3],
    pub joints: [u16; 3],
    pub prototype: Option<u32>,
    pub source_blade: Option<u32>,
}

#[derive(Clone, Copy)]
struct Blade {
    joint: u16,
    prototype: u16,
}

pub(crate) struct TraceSource {
    pub model: u32,
    pub donor: u32,
    pub first_vertex: u32,
    pub wood_vertices: u32,
    pub blade_columns: u32,
    pub batch_width: u32,
    pub batch_repeats: u32,
    pub vertex_count: u32,
    pub joint_count: u32,
    pub parts: [Part; 6],
    pub indices: Vec<u32>,
    /// Packed instance -> original blade index, independent of prototype ID.
    pub source_blades: Vec<u32>,
    wood_joints: Vec<u16>,
    blades: Vec<Blade>,
}

impl TraceSource {
    pub(crate) fn new(lib: &PropLibrary) -> Result<Self> {
        let draw = lib.fig.as_ref().context("no admitted fig")?;
        let words = &draw.words;
        let h = words
            .first_chunk::<HEADER>()
            .context("truncated fig header")?;
        let [
            width,
            repeats,
            columns,
            count,
            prototypes,
            joints,
            pose,
            wood,
            proto,
            transform,
            attachment,
            part,
            leaf_material,
            wood_vertices,
            version,
            model,
        ] = *h;
        ensure!(
            version == 1
                && wood_vertices == WOOD
                && columns == COLUMNS
                && count == LEAVES
                && prototypes == PROTOTYPES
                && joints == JOINTS
                && width.checked_mul(repeats) == Some(LEAVES)
                && width * COLUMNS <= u16::MAX as u32,
            "unsupported fig topology"
        );
        ensure!(
            pose == HEADER as u32
                && wood == pose + 24 * JOINTS
                && proto == wood + 13 * WOOD
                && transform == proto + 15 * COLUMNS * PROTOTYPES
                && attachment == transform + 12 * LEAVES
                && part == attachment + LEAVES
                && words.len() == (part + LEAVES + 1) as usize
                && words.last().copied() == Some(part + LEAVES + 1),
            "inconsistent fig packet ranges"
        );
        let donor = draw.rest_proxy(model);
        let live = lib
            .models
            .get(model as usize)
            .context("missing fig model")?;
        let fallback = lib
            .models
            .get(donor as usize)
            .context("missing fig donor")?;
        ensure!(
            model != donor
                && live.meshes[..3] == fallback.meshes[..3]
                && live.meshes[3] != fallback.meshes[3]
                && live.meshes[..3]
                    .iter()
                    .all(|&i| (i as usize) < lib.meshes.len() && i != live.meshes[3]),
            "invalid fig fallback"
        );
        let mesh = lib
            .meshes
            .get(live.meshes[3] as usize)
            .context("missing fig close mesh")?;
        ensure!(
            mesh.pad == (MESH | repeats)
                && mesh.glass_count == 0
                && mesh.glass_slot == 0
                && mesh.count == WOOD_INDICES
                && mesh.cut_count == width * CORNERS
                && mesh.first.checked_add(mesh.count) == Some(mesh.cut_first),
            "inconsistent fig draw span"
        );
        let first_vertex = u32::try_from(mesh.base_vertex)?;
        let vertex_end = first_vertex
            .checked_add(WOOD + width * COLUMNS)
            .context("fig vertex overflow")?;
        // The skinning reader sees eight u32 words per source vertex.
        ensure!(
            vertex_end <= u32::MAX / 8,
            "unaddressable fig vertex buffer"
        );
        let vertices = lib
            .vertices
            .get(first_vertex as usize..vertex_end as usize)
            .context("truncated fig vertices")?;
        let first_material = leaf_material
            .checked_sub(BLADE as u32)
            .context("missing fig materials")?;
        let materials = lib
            .materials
            .get(first_material as usize..=leaf_material as usize)
            .context("unregistered fig materials")?;
        for (role, m) in materials.iter().enumerate() {
            let mapped = P_GLB_MAPS | P_TEX;
            ensure!(
                m.flags & (mapped | P_CUT) == mapped
                    && (m.flags & P_LEAF != 0) == (role == BLADE)
                    && (m.layer as usize) < lib.layers.len(),
                "invalid fig material for role {role}"
            );
        }

        let mut wood_joints = Vec::with_capacity(WOOD as usize);
        let (trunk, template) = vertices.split_at(WOOD as usize);
        let records = words[wood as usize..proto as usize].chunks_exact(13);
        for (i, (vertex, record)) in trunk.iter().zip(records).enumerate() {
            ensure!(
                vertex.pad == (0x5c00_0000 | i as u32)
                    && (first_material..leaf_material).contains(&vertex.material)
                    && vertex.pos.iter().all(|v| v.is_finite())
                    && record[0] < JOINTS
                    && finite(&record[1..]),
                "invalid fig wood vertex {i}"
            );
            wood_joints.push(record[0] as u16);
        }
        ensure!(
            template
                .iter()
                .enumerate()
                .all(|(i, v)| v.pad == (0x5d00_0000 | i as u32) && v.material == leaf_material),
            "invalid fig repeat template"
        );
        ensure!(
            finite(&words[proto as usize..attachment as usize]),
            "non-finite fig prototype or transform"
        );
        ensure!(
            draw.source_blades.len() == LEAVES as usize,
            "incomplete blade permutation"
        );
        let blades = blade_addresses(
            &draw.source_blades,
            &words[attachment as usize..part as usize],
            &words[part as usize..words.len() - 1],
        )?;
        let (indices, parts) = topology(mesh, &lib.indices, trunk, first_material, width, repeats)?;
        Ok(Self {
            model,
            donor,
            first_vertex,
            wood_vertices,
            blade_columns: columns,
            batch_width: width,
            batch_repeats: repeats,
            vertex_count: WOOD + LEAVES * COLUMNS,
            joint_count: joints,
            parts,
            indices,
            source_blades: draw.source_blades.clone(),
            wood_joints,
            blades,
        })
    }

    pub(crate) fn vertex(&self, index: u32) -> Option<VertexAddress> {
        if index >= self.vertex_count {
            return None;
        }
        if index < self.wood_vertices {
            return Some(VertexAddress {
                prop_vertex: self.first_vertex + index,
                repeat: 0,
                source_vertex: index,
                joint: self.wood_joints[index as usize],
            });
        }
        let i = index - self.wood_vertices;
        let columns = self.blade_columns;
        let blade = self.blades.get((i / columns) as usize)?;
        let span = self.batch_width * columns;
        Some(VertexAddress {
            prop_vertex: self.first_vertex + self.wood_vertices + i % span,
            repeat: i / span,
            source_vertex: u32::from(blade.prototype) * columns + i % columns,
            joint: blade.joint,
        })
    }

    /// Invert the BLAS geometry and primitive pair to the same source order
    /// as the brick baker. For wood, every corner may have a different joint.
    pub(crate) fn face(&self, role: u32, primitive: u32) -> Option<Face> {
        let part = self.parts.get(role as usize)?;
        if primitive >= part.index_count / 3 {
            return None;
        }
        let start = (part.first_index + 3 * primitive) as usize;
        let [a, b, c] = *self.indices.get(start..)?.first_chunk::<3>()?;
        let corners = [self.vertex(a)?, self.vertex(b)?, self.vertex(c)?];
        let (source_triangle, prototype, source_blade) = if role == BLADE as u32 {
            let per = CORNERS / 3;
            let slot = (primitive / per) as usize;
            let original = *self.source_blades.get(slot)?;
            (
                part.first_index / 3 + original * per + primitive % per,
                Some(u32::from(self.blades.get(slot)?.prototype)),
                Some(original),
            )
        } else {
            (start as u32 / 3, None, None)
        };
        Some(Face {
            source_triangle,
            role,
            material: part.material,
            vertices: corners.map(|c| c.source_vertex),
            joints: corners.map(|c| c.joint),
            prototype,
            source_blade,
        })
    }
}

fn finite(words: &[u32]) -> bool {
    words.iter().all(|&v| f32::from_bits(v).is_finite())
}

fn blade_addresses(ids: &[u32], attachments: &[u32], prototypes: &[u32]) -> Result<Vec<Blade>> {
    ensure!(
        ids.len() == attachments.len() && ids.len() == prototypes.len(),
        "mismatched fig blade streams"
    );
    let mut seen = vec![false; ids.len()];
    let mut blades = Vec::with_capacity(ids.len());
    for ((&id, &attachment), &prototype) in ids.iter().zip(attachments).zip(prototypes) {
        let joint = attachment & 0x00ff_ffff;
        ensure!(
            attachment >> 24 == 1 && joint < JOINTS && prototype < PROTOTYPES,
            "invalid fig prototype or attachment"
        );
        let used = seen
            .get_mut(id as usize)
            .context("out-of-range source blade")?;
        ensure!(!*used, "duplicate source blade");
        *used = true;
        blades.push(Blade {
            joint: joint as u16,
            prototype: prototype as u16,
        });
    }
    Ok(blades)
}

// Global index *buffer* spans, mesh-local index *values*. The draw submits
// a fixed template multiple times; the BLAS needs all repetitions once.
fn topology(
    mesh: &GpuPropMesh,
    input: &[u32],
    wood: &[PropVertex],
    first: u32,
    width: u32,
    repeats: u32,
) -> Result<(Vec<u32>, [Part; 6])> {
    let begin = mesh.first as usize;
    let split = mesh.cut_first as usize;
    let end = mesh
        .cut_first
        .checked_add(mesh.cut_count)
        .context("fig index overflow")? as usize;
    let source = input.get(begin..split).context("invalid wood range")?;
    let template = input.get(split..end).context("invalid blade range")?;
    let mut parts = std::array::from_fn::<_, 6, _>(|role| Part {
        first_index: 0,
        index_count: 0,
        material: first + role as u32,
    });
    let mut remaining = source;
    for part in &mut parts[..BLADE] {
        part.first_index = (source.len() - remaining.len()) as u32;
        while let Some(tri) = remaining.first_chunk::<3>() {
            if wood
                .get(tri[0] as usize)
                .context("bad wood index")?
                .material
                != part.material
            {
                break;
            }
            ensure!(
                tri[1..].iter().all(|&id| wood
                    .get(id as usize)
                    .is_some_and(|v| v.material == part.material)),
                "wood face crosses material boundary"
            );
            remaining = &remaining[3..];
            part.index_count += 3;
        }
        ensure!(part.index_count != 0, "missing or reordered wood geometry");
    }
    ensure!(remaining.is_empty(), "unassigned wood indices");
    let start = wood.len() as u32;
    let base = template
        .first_chunk::<{ CORNERS as usize }>()
        .context("missing blade template")?;
    ensure!(
        template.len() == (width * CORNERS) as usize
            && base
                .iter()
                .all(|&id| (start..start + COLUMNS).contains(&id)),
        "bad blade template"
    );
    for (i, row) in template.chunks_exact(CORNERS as usize).enumerate() {
        ensure!(
            row.iter()
                .zip(base)
                .all(|(&v, &origin)| v == origin + i as u32 * COLUMNS),
            "blade template changed winding or crossed a boundary"
        );
    }
    parts[BLADE].first_index = source.len() as u32;
    parts[BLADE].index_count = mesh.cut_count * repeats;
    let mut indices = Vec::with_capacity(source.len() + parts[BLADE].index_count as usize);
    indices.extend_from_slice(source);
    for batch in 0..repeats {
        let offset = batch * width * COLUMNS;
        indices.extend(template.iter().map(|&v| v + offset));
    }
    Ok((indices, parts))
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::{
        props_lib::{GpuPropModel, NONE, PropMaterial},
        rigid_vegetation::{
            assembly::voxel::for_each_triangle,
            source::{SURVEY_ROW, VerifiedFig},
        },
    };

    #[test]
    fn trace_blade_permutation_and_attachments_are_checked() -> Result<()> {
        let one = 1u32 << 24;
        let bind = [one + 123, one + 321];
        let ids = [1, 0];
        let blades = blade_addresses(&ids, &bind, &[15, 42])?;
        assert_eq!((blades[0].prototype, blades[1].joint), (15, 321));
        for broken in [[1, 1], [2, 0], [0, u32::MAX]] {
            assert!(blade_addresses(&broken, &bind, &[15, 42]).is_err());
        }
        for bad in [0, one + JOINTS, (2 << 24) + 123] {
            assert!(blade_addresses(&ids, &[bad, bind[1]], &[15, 42]).is_err());
        }
        assert!(blade_addresses(&ids, &bind, &[PROTOTYPES, 0]).is_err());
        assert!(blade_addresses(&ids, &bind, &[0]).is_err());
        Ok(())
    }

    #[test]
    fn trace_topology_keeps_winding_and_rejects_cross_part_indices() -> Result<()> {
        let wood: Vec<_> = (0..15)
            .map(|i| PropVertex {
                material: 70 + i / 3,
                ..Default::default()
            })
            .collect();
        let mesh = GpuPropMesh {
            first: 3,
            count: 15,
            cut_first: 18,
            cut_count: CORNERS * 2,
            ..Default::default()
        };
        let mut input = vec![99; 3];
        input.extend(0..15);
        for start in [15, 15 + COLUMNS] {
            for i in 0..CORNERS / 3 {
                input.extend([start, start + 2 + i % 15, start + 1 + i % 15]);
            }
        }
        let build = |ix: &[u32]| topology(&mesh, ix, &wood, 70, 2, 3);
        let (indices, parts) = build(&input)?;
        assert_eq!(parts.map(|p| p.first_index), [0, 3, 6, 9, 12, 15]);
        assert_eq!(parts[BLADE].index_count, 360);
        assert_eq!(&indices[15 + 5 * 60..18 + 5 * 60], &[100, 102, 101]);
        assert!(build(&input[..input.len() - 1]).is_err());
        for (at, bad) in [(3, u32::MAX), (4, 3), (18, 14), (78, 15)] {
            let mut invalid = input.clone();
            invalid[at] = bad;
            assert!(build(&invalid).is_err());
        }
        input.swap(79, 80);
        assert!(build(&input).is_err());
        Ok(())
    }

    // Give the admitted geometry nonzero vertex, index and material bases.
    // Only the donor is a stub. The close mesh, packet, textures and all
    // source IDs pass through the same admission used by the renderer.
    pub(crate) fn library(donor: usize) -> PropLibrary {
        let mut models = vec![GpuPropModel::default(); donor + 1];
        models[donor] = GpuPropModel {
            meshes: [0, 0, 0, NONE],
            radius: 8.,
            ..Default::default()
        };
        PropLibrary {
            vertices: vec![PropVertex::default(); 3],
            indices: vec![0, 1, 2],
            meshes: vec![GpuPropMesh {
                count: 3,
                ..Default::default()
            }],
            models,
            materials: vec![PropMaterial::default(); 11],
            layers: vec![],
            faces: vec![],
            lens: [[0.; 4]; 6],
            alpha_test: 0.5,
            sources: vec![],
            missing: vec![],
            big_layers: vec![],
            tree_species: vec![],
            tree_dims: vec![],
            face_count: 0,
            dome: [0.; 4],
            arbor: None,
            leaf_pbr: false,
            hero_pbr: vec![],
            hero_repo: None,
            hero_cache: None,
            fig: None,
        }
    }

    #[test]
    #[ignore = "requires the optional pinned vegetation set, CPU only"]
    fn trace_admitted_fig_matches_every_original_face_and_corner() -> Result<()> {
        let fig = VerifiedFig::load()?.context("missing verified fig")?;
        let donor = crate::props_lib2::SURVEY_BASE
            + eo_props::survey_models::index(SURVEY_ROW).context("missing donor row")? as u32;
        let mut lib = library(donor as usize);
        assert!(TraceSource::new(&lib).is_err());
        let selection = lib.admit_fig(
            &fig,
            &wgpu::Limits::default(),
            crate::props::INSTANCE_CAPACITY,
        )?;
        let plan = TraceSource::new(&lib)?;
        assert_eq!((plan.model, plan.donor), (selection.model(), donor));
        assert_eq!(
            (plan.vertex_count, plan.indices.len() / 3),
            (612_947, 640_436)
        );
        assert_eq!(plan.joint_count as usize, fig.joints.len());
        assert_eq!(plan.parts.map(|p| p.material), [11, 12, 13, 14, 15, 16]);
        assert_eq!(plan.first_vertex, 3);
        assert_eq!(plan.batch_width * plan.batch_repeats, LEAVES);
        assert!(plan.vertex(plan.vertex_count).is_none());
        assert!(plan.face(6, 0).is_none());
        for (role, part) in plan.parts.iter().enumerate() {
            assert!(plan.face(role as u32, part.index_count / 3).is_none());
        }

        let mut inverse = vec![u32::MAX; fig.instances.len()];
        for (packed, &original) in plan.source_blades.iter().enumerate() {
            inverse[original as usize] = packed as u32;
        }
        assert!(inverse.iter().enumerate().any(|(i, &s)| i != s as usize));
        let mut counts = [0u32; 6];
        for_each_triangle(&fig, |t| {
            let role = t.material as usize;
            let primitive = match t.source_blade {
                Some(id) => inverse[id as usize] * 20 + counts[role] % 20,
                None => counts[role],
            };
            let hit = plan
                .face(t.material, primitive)
                .context("missing source face")?;
            assert_eq!(
                hit,
                Face {
                    source_triangle: t.source_triangle,
                    role: t.material,
                    material: 11 + t.material,
                    vertices: t.vertices,
                    joints: t.joints,
                    prototype: t.prototype,
                    source_blade: t.source_blade,
                }
            );
            counts[role] += 1;
            Ok(())
        })?;
        assert_eq!(counts, plan.parts.map(|p| p.index_count / 3));

        // Follow the draw's vertex tag, batch and repeated instance back
        // to the original packed slot, including both sides of each wrap.
        for n in 0..plan.vertex_count {
            let a = plan.vertex(n).context("missing vertex")?;
            let input = lib.vertices[a.prop_vertex as usize];
            let tag = input.pad & 0x00ff_ffff;
            if n < WOOD {
                assert_eq!((tag, a.repeat, a.source_vertex), (n, 0, n));
                assert_eq!(input.pos, fig.wood.model().positions[n as usize]);
                assert_eq!(a.joint, fig.wood_joints[n as usize]);
            } else {
                let slot = a.repeat * plan.batch_width + tag / COLUMNS;
                assert_eq!(slot, (n - WOOD) / COLUMNS);
                let leaf = &fig.instances[plan.source_blades[slot as usize] as usize];
                assert_eq!(a.source_vertex, leaf.prototype * COLUMNS + tag % COLUMNS);
                assert_eq!(u32::from(a.joint), leaf.joint);
            }
        }
        lib.fig.as_mut().unwrap().words[8] = u32::MAX;
        assert!(TraceSource::new(&lib).is_err());
        Ok(())
    }
}
