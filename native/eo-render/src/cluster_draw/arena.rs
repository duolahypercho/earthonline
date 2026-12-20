//! Bounded extensions of the existing camera buffers. Private draw ranges
//! let the cull keep its original list, pipeline and instance ordering.
use super::{Cooked, PAGE_INDICES, kit};
use crate::scene::Vertex;
use anyhow::{Result, ensure};
use wgpu::Buffer;

const VERTEX: u64 = size_of::<Vertex>() as u64;
pub(crate) const SLOTS: usize = 128;

#[derive(Clone, Copy)]
pub(crate) struct Plan {
    shared: bool,
    vertex: u32,
    detail: u32,
    output: u32,
    kit_output: u32,
    shading_delta: Option<u32>,
    pub vb_bytes: u64,
    pub ib_bytes: u64,
}

impl Plan {
    pub fn reserve(mesh: &Cooked, vb: u64, ib: u64, limits: &wgpu::Limits) -> Result<Option<Self>> {
        if !mesh.shared && mesh.packets.is_empty() {
            return Ok(None);
        }
        let banks = if mesh.stream_kit.is_some() {
            kit::BANKS
        } else {
            0
        };
        let (_, pages) = kit::capacity(true);
        let slots = SLOTS.min(mesh.pages.len() + banks * pages);
        let static_words: u64 = mesh
            .clusters
            .iter()
            .filter(|c| c.parent == 0)
            .map(|c| u64::from(c.original_count()))
            .sum();
        let output = ib.next_multiple_of(u64::from(limits.min_storage_buffer_offset_alignment));
        let kit_output = output / 4 + static_words;
        let mut end = kit_output + (banks * kit::WORDS) as u64;
        let camera = mesh.stream_kit.as_ref().is_some_and(|k| k.camera);
        let shade_words = if camera {
            end - output / 4
        } else {
            static_words
        };
        // Preserve the assembled triangles until the final visibility
        // export. A bounded second range holds only material draw indices.
        let shading_delta = if (mesh.page_report.nanite_groups
            || (camera && mesh.clusters.is_empty()))
            && mesh.shared
            && shade_words > 0
            && end + shade_words <= u32::MAX as u64
            && (end + shade_words) * 4
                <= limits
                    .max_buffer_size
                    .min(limits.max_storage_buffer_binding_size)
        {
            let delta = end - output / 4;
            end += shade_words;
            Some(delta as u32)
        } else {
            None
        };
        let (detail, vertices) = if mesh.shared {
            (vb / VERTEX, vb / VERTEX)
        } else {
            let first =
                vb / VERTEX + mesh.packets[0].vertices.len() as u64 + (banks * kit::WORDS) as u64;
            (first, first + (slots * PAGE_INDICES) as u64)
        };
        ensure!(
            vertices <= i32::MAX as u64
                && end <= u32::MAX as u64
                && end * 4 - (if mesh.shared { 0 } else { output })
                    <= u64::from(limits.max_storage_buffer_binding_size),
            "virtual geometry exceeds city address space"
        );
        Ok(Some(Self {
            shared: mesh.shared,
            vertex: (vb / VERTEX) as u32,
            detail: detail as u32,
            output: (output / 4) as u32,
            kit_output: kit_output as u32,
            shading_delta,
            vb_bytes: vertices * VERTEX,
            ib_bytes: end * 4,
        }))
    }

    pub fn bind(self, vertices: &Buffer, indices: &Buffer, commands: &Buffer) -> Arena {
        Arena {
            plan: self,
            vertices: vertices.clone(),
            indices: indices.clone(),
            commands: commands.clone(),
        }
    }
}

pub(crate) struct Arena {
    plan: Plan,
    vertices: Buffer,
    indices: Buffer,
    pub(super) commands: Buffer,
}

impl Arena {
    pub(super) fn shared(&self) -> bool {
        self.plan.shared
    }
    pub(super) fn output(&self) -> u32 {
        self.plan.output
    }
    pub(super) fn kit_output(&self, bank: usize) -> u32 {
        self.plan.kit_output + (bank * kit::WORDS) as u32
    }
    pub(super) fn shading(&self) -> Option<(&Buffer, u32)> {
        Some((&self.indices, self.plan.shading_delta?))
    }
    pub(super) fn binding(&self) -> wgpu::BindingResource<'_> {
        // Shared assembly reads the immutable source prefix and writes only
        // the disjoint camera tail through a single storage binding.
        if self.shared() {
            return self.indices.as_entire_binding();
        }
        wgpu::BindingResource::Buffer(wgpu::BufferBinding {
            buffer: &self.indices,
            offset: u64::from(self.output()) * 4,
            size: None,
        })
    }
    pub(super) fn vertex_bytes(&self) -> u64 {
        self.plan.vb_bytes - u64::from(self.plan.vertex) * VERTEX
    }
    pub(super) fn output_bytes(&self) -> u64 {
        self.plan.ib_bytes - u64::from(self.output()) * 4
    }
    pub(super) fn root(&self) -> u32 {
        self.plan.vertex
    }
    pub(super) fn bank(&self, bank: usize) -> u32 {
        self.plan.detail - ((kit::BANKS - bank) * kit::WORDS) as u32
    }
    pub(super) fn slot(&self, slot: u32) -> u32 {
        self.plan.detail + slot * PAGE_INDICES as u32
    }

    // Rebase only on admission. The GPU then copies a contiguous range of
    // ready-to-use absolute indices, independent of the source base vertex.
    pub(super) fn upload(
        &self,
        queue: &wgpu::Queue,
        dest: &Buffer,
        offset: u64,
        base: u32,
        vertices: &[Vertex],
        indices: &[u32],
    ) -> u64 {
        let data = bytemuck::cast_slice(vertices);
        queue.write_buffer(&self.vertices, u64::from(base) * VERTEX, data);
        let mut staging = queue
            .write_buffer_with(
                dest,
                offset,
                wgpu::BufferSize::new(size_of_val(indices) as u64).unwrap(),
            )
            .unwrap();
        for (i, &index) in indices.iter().enumerate() {
            let start = i * size_of::<u32>();
            staging
                .slice(start..start + size_of::<u32>())
                .copy_from_slice(&(base + index).to_ne_bytes());
        }
        data.len() as u64
    }
}
