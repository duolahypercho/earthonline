//! (`--posed-page-cull`) Each virtual sun page draws only the clump-grass tufts
//! that can reach it, not all the selection's casters (lawn_blades_reach.wgsl).
//! The picture is the same: a tuft left out has no vertex on the page, by
//! `gc_reach`, the sum of what `grass_pose` can add to the root. The vertex
//! stage is unchanged; a page draws its own list with its own two commands. The
//! ordinary and sward grasses have other poses and are not culled.

use std::sync::{Mutex, OnceLock};

/// Virtual page slots, each with the two selection streams.
const PAGES: u64 = 8;
const COMMAND_BYTES: u64 = PAGES * 2 * 20;
/// The selection's two caster commands (the counts before the cull).
const SOURCE_BYTES: u64 = 40;

/// What the cull reads besides the selection.
pub(crate) struct Inputs<'a> {
    pub frame: &'a wgpu::Buffer,
    pub sky: &'a wgpu::Buffer,
    pub tufts: &'a wgpu::Buffer,
    pub bend: &'a wgpu::Buffer,
    pub views: &'a wgpu::Buffer,
}

pub(crate) struct ReachCull {
    begin: wgpu::ComputePipeline,
    cull: wgpu::ComputePipeline,
    layouts: [wgpu::BindGroupLayout; 4],
    groups: OnceLock<[wgpu::BindGroup; 4]>,
    params: wgpu::Buffer,
    cmds: wgpu::Buffer,
    ids: wgpu::Buffer,
    capacity: u32,
    status: Mutex<Status>,
}

/// The read-back of a past frame: per page, tufts kept and left out.
struct Status {
    feedback: crate::bounds::Feedback<(u64, u32)>,
    frame: u64,
    pages: Vec<(u32, u32)>,
}

/// The shader: the draw module of the culled grass with the bound and kernel.
pub(super) fn source(draw: &str) -> String {
    format!("{draw}\n{}", crate::wgsl!("lawn_blades_reach.wgsl"))
}

impl ReachCull {
    /// `draw`: the caster's own module text. `cuts` and `source_ids` are the
    /// selection's commands and id streams of `capacity` tufts each.
    pub fn new(device: &wgpu::Device, draw: &str, capacity: u32) -> Self {
        use wgpu::BindingType as T;
        use wgpu::BufferBindingType as B;
        let slot = |binding, ty| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            count: None,
            ty: T::Buffer { ty, has_dynamic_offset: false, min_binding_size: None },
        };
        let read = B::Storage { read_only: true };
        let write = B::Storage { read_only: false };
        let layout = |entries: &[wgpu::BindGroupLayoutEntry]| device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some("grass page cull"), entries });
        let layouts = [
            layout(&[slot(0, B::Uniform)]),
            layout(&[slot(6, B::Uniform)]),
            layout(&[slot(0, read), slot(1, B::Uniform)]),
            layout(&[slot(10, B::Uniform), slot(11, read), slot(12, read), slot(13, B::Uniform), slot(14, write), slot(15, write)]),
        ];
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("grass page cull"),
            bind_group_layouts: &[Some(&layouts[0]), Some(&layouts[1]), Some(&layouts[2]), Some(&layouts[3])],
            immediate_size: 0,
        });
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("lawn_blades_reach.wgsl"), source: wgpu::ShaderSource::Wgsl(source(draw).into()) });
        let pipeline = |entry| device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor { label: Some("grass page cull"), layout: Some(&pipeline_layout), module: &module, entry_point: Some(entry), compilation_options: Default::default(), cache: None });
        use wgpu::BufferUsages as U;
        let buffer = |label, size, usage| device.create_buffer(&wgpu::BufferDescriptor { label: Some(label), size, usage, mapped_at_creation: false });
        Self {
            begin: pipeline("gc_begin"),
            cull: pipeline("gc_cull"),
            layouts,
            groups: OnceLock::new(),
            params: buffer("grass page cull params", 16, U::UNIFORM | U::COPY_DST),
            cmds: buffer("grass page commands", COMMAND_BYTES, U::STORAGE | U::INDIRECT | U::COPY_SRC),
            ids: buffer("grass page source IDs", PAGES * 2 * u64::from(capacity) * 4, U::STORAGE | U::VERTEX),
            capacity,
            status: Mutex::new(Status { feedback: crate::bounds::Feedback::new(device, COMMAND_BYTES + SOURCE_BYTES), frame: 0, pages: Vec::new() }),
        }
    }

    /// Make the lists of the pages in `pages` (bits by slot) from the selection.
    #[allow(clippy::too_many_arguments)]
    pub fn encode(&self, device: &wgpu::Device, queue: &wgpu::Queue, enc: &mut wgpu::CommandEncoder, at: &Inputs<'_>, source_ids: &wgpu::Buffer, cuts: &wgpu::Buffer, pages: u32) {
        let groups = self.groups.get_or_init(|| {
            let group = |k: usize, of: &[(u32, &wgpu::Buffer)]| {
                let entries: Vec<_> = of.iter().map(|&(binding, b)| wgpu::BindGroupEntry { binding, resource: b.as_entire_binding() }).collect();
                device.create_bind_group(&wgpu::BindGroupDescriptor { label: Some("grass page cull"), layout: &self.layouts[k], entries: &entries })
            };
            [
                group(0, &[(0, at.frame)]),
                group(1, &[(6, at.sky)]),
                group(2, &[(0, at.tufts), (1, at.bend)]),
                group(3, &[(10, &self.params), (11, source_ids), (12, cuts), (13, at.views), (14, &self.cmds), (15, &self.ids)]),
            ]
        });
        queue.write_buffer(&self.params, 0, bytemuck::bytes_of(&[pages, self.capacity, 0, 0]));
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("grass page cull"), timestamp_writes: crate::pass_stamps::stamp("grass page cull").compute() });
            for (k, g) in groups.iter().enumerate() {
                pass.set_bind_group(k as u32, g, &[]);
            }
            pass.set_pipeline(&self.begin);
            pass.dispatch_workgroups(1, 1, 1);
            pass.set_pipeline(&self.cull);
            pass.dispatch_workgroups((self.capacity * 2).div_ceil(64), 1, 1);
        }
        let mut s = self.status.lock().unwrap();
        let Status { feedback, frame, pages: last } = &mut *s;
        feedback.collect(|m| m.0, |(_, drawn), words| {
            if words.len() >= 90 {
                let source = words[81] + words[86];
                *last = (0..PAGES as usize)
                    .map(|p| {
                        if drawn & (1 << p) == 0 {
                            return (0, 0);
                        }
                        let kept = words[p * 10 + 1] + words[p * 10 + 6];
                        (kept, source.saturating_sub(kept))
                    })
                    .collect();
            }
        });
        *frame += 1;
        feedback.stamp(queue, *frame);
        feedback.record(enc, *frame, &[(&self.cmds, COMMAND_BYTES, 0), (cuts, SOURCE_BYTES, COMMAND_BYTES)], (*frame, pages));
    }

    /// The page's two draws of its own lists; the caster's pipeline, groups and
    /// index buffer are set.
    pub fn issue(&self, pass: &mut wgpu::RenderPass<'_>, slot: usize) {
        let stride = u64::from(self.capacity) * 4;
        for cut in 0..2 {
            let list = slot as u64 * 2 + cut;
            pass.set_vertex_buffer(0, self.ids.slice(list * stride..(list + 1) * stride));
            pass.draw_indexed_indirect(&self.cmds, list * 20);
        }
    }

    pub fn bytes(&self) -> u64 {
        self.cmds.size() + self.ids.size() + self.params.size()
    }

    /// The last read-back's counts: per page slot, tufts kept and left out.
    pub fn pages(&self) -> Vec<serde_json::Value> {
        self.status.lock().unwrap().pages.iter().map(|&(kept, left_out)| serde_json::json!({"kept": kept, "left_out": left_out})).collect()
    }
}

#[cfg(test)]
#[path = "lawn_blades_reach_tests.rs"]
mod tests;
