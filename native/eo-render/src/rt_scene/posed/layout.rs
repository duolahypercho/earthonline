//! Offsets are in u32 words in binding 12, following all other reservations.
//! This region exists only for the paired, ray-matched assembly. No cap for
//! vehicles, pedestrians, buildings or other foliage is reduced.

use crate::cluster_draw::brick::trace_source::{TraceSource, plan::Plan};
use crate::rt_scene::{
    DYN_GEO_BASE_W, DYN_GEO_WORDS, DYN_IDX_BASE_W, DYN_INST_CAP, DYN_VERT_BASE_W, MAX_RT_AGENTS,
    MAX_RT_PEOPLE, MAX_RT_PROPS,
};
use anyhow::{Context, Result, ensure};
use std::ops::Range;

pub(super) const GROUPS: usize = 541;
const DESCRIPTORS: usize = 2 + 4 * (GROUPS - 1);
const VERTICES: usize = 612_947;
const TRIANGLES: usize = 640_436;
const VERTEX_WORDS: usize = 5;
const GEOMETRY: usize = crate::rt_match::SKIN_TOTAL_WORDS.next_multiple_of(DYN_GEO_WORDS);
pub(super) const VERTEX: usize =
    (GEOMETRY + DYN_GEO_WORDS * DESCRIPTORS).next_multiple_of(VERTEX_WORDS);
pub(super) const INDEX: usize = VERTEX + VERTICES * VERTEX_WORDS;
pub(super) const FACES: usize = INDEX + TRIANGLES * 3;
pub(crate) const TOTAL_WORDS: usize = FACES + TRIANGLES;
const _: () = assert!(TOTAL_WORDS * 4 <= 128 << 20);
const _: () = assert!(
    DYN_INST_CAP
        >= MAX_RT_AGENTS + MAX_RT_PEOPLE + MAX_RT_PROPS + crate::rt_match::SKIN_SLOTS + GROUPS
);
const _: () = assert!(DYN_VERT_BASE_W % VERTEX_WORDS == 0);

pub(super) struct Group {
    pub joint: Option<u16>,
    pub base: u32,
    pub parts: Range<usize>,
    pub triangles: u32,
}

pub(super) struct Part {
    pub first_vertex: u32,
    pub first_index: u32,
    pub size: wgpu::BlasTriangleGeometrySizeDescriptor,
    pub role: u32,
    pub material: u32,
}

pub(super) struct Layout {
    pub groups: Vec<Group>,
    pub parts: Vec<Part>,
    pub indices: Vec<u32>,
    pub source_triangles: Vec<u32>,
    pub vertex_order: Vec<u32>,
    pub first_vertex: u32,
    pub wood_vertices: u32,
    pub refresh: u32,
    pub model: u32,
    pub materials: [u32; 6],
}

impl Layout {
    pub(super) fn new(source: TraceSource) -> Result<Self> {
        let Plan {
            mut indices,
            source_triangles,
            groups,
        } = Plan::new(&source)?;
        ensure!(
            groups.len() == GROUPS
                && indices.len() == 3 * TRIANGLES
                && source.vertex_count as usize == VERTICES
                && source_triangles.len() == TRIANGLES,
            "unrecognized ray geometry layout"
        );
        let mut by_joint = Vec::with_capacity(GROUPS);
        let mut parts = Vec::with_capacity(DESCRIPTORS);
        let mut vertex_order = Vec::with_capacity(VERTICES);
        let mut inverse = vec![u32::MAX; VERTICES];
        let mut refresh = 0;
        for group in groups {
            let start = parts.len();
            let mut triangles = 0;
            for span in group.parts {
                let source_part = source
                    .parts
                    .get(span.role as usize)
                    .context("invalid role")?;
                let first = span.first_index as usize;
                let end = first
                    .checked_add(span.index_count as usize)
                    .context("index overflow")?;
                let before = vertex_order.len() as u32;
                // Bound each geometry by just the vertices it references.
                // Avoid a 612,947-vertex BLAS capacity for every small shoot.
                for v in indices.get_mut(first..end).context("bad index range")? {
                    let entry = inverse.get_mut(*v as usize).context("invalid corner")?;
                    if *entry == u32::MAX {
                        *entry = vertex_order.len() as u32;
                        vertex_order.push(*v);
                    }
                    *v = entry
                        .checked_sub(before)
                        .context("shared vertex across rigid groups")?;
                }
                let count = vertex_order.len() as u32 - before;
                ensure!(count > 0 && span.index_count > 0);
                parts.push(Part {
                    first_vertex: (VERTEX / VERTEX_WORDS) as u32 + before,
                    first_index: INDEX as u32 + span.first_index,
                    role: span.role,
                    material: source_part.material,
                    size: wgpu::BlasTriangleGeometrySizeDescriptor {
                        vertex_format: wgpu::VertexFormat::Float32x3,
                        vertex_count: count,
                        index_format: Some(wgpu::IndexFormat::Uint32),
                        index_count: Some(span.index_count),
                        flags: wgpu::AccelerationStructureGeometryFlags::OPAQUE,
                    },
                });
                triangles += span.index_count / 3;
            }
            if group.joint.is_none() {
                ensure!(start == 0, "deforming root must be first");
                refresh = vertex_order.len() as u32;
            }
            by_joint.push(Group {
                joint: group.joint,
                base: ((GEOMETRY - DYN_GEO_BASE_W) / DYN_GEO_WORDS + start) as u32,
                parts: start..parts.len(),
                triangles,
            });
        }
        ensure!(
            parts.len() == DESCRIPTORS && vertex_order.len() == VERTICES && refresh == 1_238,
            "unused vertex or unexpected joint partition"
        );
        Ok(Self {
            groups: by_joint,
            parts,
            indices,
            source_triangles,
            vertex_order,
            first_vertex: source.first_vertex,
            wood_vertices: source.wood_vertices,
            refresh,
            model: source.model,
            materials: source.parts.map(|p| p.material),
        })
    }

    pub(super) fn upload(&self, queue: &wgpu::Queue, buffer: &wgpu::Buffer) {
        let entries: Vec<[u32; 4]> = self
            .parts
            .iter()
            .map(|p| {
                [
                    p.first_vertex - (DYN_VERT_BASE_W / VERTEX_WORDS) as u32,
                    p.first_index - DYN_IDX_BASE_W as u32,
                    4 + p.role, // keep all six exact roles distinct from proxy, glass and mask flags
                    p.material,
                ]
            })
            .collect();
        queue.write_buffer(
            buffer,
            (GEOMETRY * 4) as u64,
            bytemuck::cast_slice(&entries),
        );
        queue.write_buffer(
            buffer,
            (INDEX * 4) as u64,
            bytemuck::cast_slice(&self.indices),
        );
        queue.write_buffer(
            buffer,
            (FACES * 4) as u64,
            bytemuck::cast_slice(&self.source_triangles),
        );
    }

    pub(super) fn params(&self, layers: u32, refresh: bool) -> [u32; 8] {
        [
            self.first_vertex,
            self.wood_vertices,
            VERTICES as u32,
            if refresh {
                self.refresh
            } else {
                VERTICES as u32
            },
            VERTEX as u32,
            u32::from(refresh),
            layers,
            0,
        ]
    }
}
