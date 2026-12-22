//! The split integrate pass of `--lumen-fallback-list`: the usual dispatch
//! lists refused receivers, an indirect one integrates them.
use super::speed::{self, Experiment};
use crate::rt_scene::RtScene;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use wgpu::util::DeviceExt;

const GROUP: u32 = 64;
const LIST: u32 = 22;
const GROUPS: u32 = 23;

pub(crate) struct FallbackList {
    pub experiment: Experiment,
    layouts: [wgpu::BindGroupLayout; 2],
    pipelines: [wgpu::ComputePipeline; 2],
    /// The last count read back, plus one. Zero until the first arrives.
    seen: Arc<AtomicU64>,
    reads: AtomicU64,
}

pub(crate) struct Targets {
    list: wgpu::Buffer,
    groups: wgpu::Buffer,
    reset: wgpu::Buffer,
    bind: [[wgpu::BindGroup; 2]; 2],
    readback: wgpu::Buffer,
    pending: Arc<AtomicBool>,
}

impl FallbackList {
    pub fn new(
        d: &wgpu::Device,
        experiment: Experiment,
        scene: &RtScene,
        frame: &wgpu::BindGroupLayout,
        outputs: &[wgpu::BindGroupLayoutEntry],
        cache: Option<&wgpu::BindGroupLayout>,
        source: &str,
    ) -> Self {
        let storage = |binding| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: false },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        // The indirect dispatch may not also bind its own arguments.
        let layouts = [&[LIST, GROUPS][..], &[LIST]].map(|buffers| {
            let mut entries = outputs.to_vec();
            entries.extend(buffers.iter().copied().map(storage));
            d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("Lumen fallback list"),
                entries: &entries,
            })
        });
        let sources = [
            ("rt_trace", speed::deferring_integrate(source.to_owned())),
            ("rt_fallback", speed::fallback_integrate(source.to_owned())),
        ];
        let pipelines = std::array::from_fn(|i| {
            let (entry, source) = &sources[i];
            let label = Some(*entry);
            let mut groups = vec![Some(scene.bind_group_layout()), Some(frame), Some(&layouts[i])];
            if cache.is_some() {
                groups.push(cache);
            }
            let layout = d.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label,
                bind_group_layouts: &groups,
                immediate_size: 0,
            });
            let module = d.create_shader_module(wgpu::ShaderModuleDescriptor {
                label,
                source: wgpu::ShaderSource::Wgsl(source.as_str().into()),
            });
            d.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label,
                layout: Some(&layout),
                module: &module,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            })
        });
        Self { experiment, layouts, pipelines, seen: Default::default(), reads: Default::default() }
    }

    /// Room for every one of `receivers`, or None where the worst case needs
    /// more groups than one indirect dispatch can start (the single dispatch
    /// then stays). `outputs` are the usual pass's entries per parity.
    pub fn targets(
        &self,
        d: &wgpu::Device,
        receivers: (u32, u32),
        outputs: &[Vec<wgpu::BindGroupEntry<'_>>; 2],
    ) -> Option<Targets> {
        let count = u64::from(receivers.0) * u64::from(receivers.1);
        let limit = u64::from(d.limits().max_compute_workgroups_per_dimension);
        if count.div_ceil(u64::from(GROUP)) > limit || receivers.0 > 0x10000 || receivers.1 > 0x10000 {
            return None;
        }
        use wgpu::BufferUsages as U;
        let buffer = |label, size, usage| {
            d.create_buffer(&wgpu::BufferDescriptor { label: Some(label), size, usage, mapped_at_creation: false })
        };
        let list = buffer("Lumen refused receivers", 4 + 4 * count, U::STORAGE | U::COPY_DST | U::COPY_SRC);
        let groups = buffer("Lumen refused groups", 12, U::STORAGE | U::INDIRECT | U::COPY_DST | U::COPY_SRC);
        let readback = buffer("Lumen refused count", 4, U::COPY_DST | U::MAP_READ);
        let reset = d.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Lumen refused groups reset"),
            contents: bytemuck::cast_slice(&[0u32, 1, 1]),
            usage: U::COPY_SRC,
        });
        let bind = [0, 1].map(|parity| {
            [0, 1].map(|stage| {
                let mut entries = outputs[parity].clone();
                entries.push(wgpu::BindGroupEntry { binding: LIST, resource: list.as_entire_binding() });
                if stage == 0 {
                    entries.push(wgpu::BindGroupEntry { binding: GROUPS, resource: groups.as_entire_binding() });
                }
                d.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("Lumen fallback list"),
                    layout: &self.layouts[stage],
                    entries: &entries,
                })
            })
        });
        Some(Targets { list, groups, reset, bind, readback, pending: Default::default() })
    }

    /// Empty the list. Encode before the pass of `dispatch`.
    pub fn reset(&self, enc: &mut wgpu::CommandEncoder, t: &Targets) {
        enc.copy_buffer_to_buffer(&t.reset, 0, &t.groups, 0, 12);
        enc.clear_buffer(&t.list, 0, Some(4));
    }

    /// Both dispatches, with the shared groups 0, 1 and 3 already set.
    pub fn dispatch(&self, pass: &mut wgpu::ComputePass<'_>, t: &Targets, parity: usize, groups: (u32, u32)) {
        pass.set_pipeline(&self.pipelines[0]);
        pass.set_bind_group(2, &t.bind[parity][0], &[]);
        pass.dispatch_workgroups(groups.0, groups.1, 1);
        pass.set_pipeline(&self.pipelines[1]);
        pass.set_bind_group(2, &t.bind[parity][1], &[]);
        pass.dispatch_workgroups_indirect(&t.groups, 0);
    }

    /// Read the list's length back without waiting, and log it now and then.
    /// Returns the last length that arrived.
    pub fn observe(&self, enc: &mut wgpu::CommandEncoder, t: &Targets, receivers: (u32, u32)) -> Option<u32> {
        if !t.pending.swap(true, Ordering::AcqRel) {
            enc.copy_buffer_to_buffer(&t.list, 0, &t.readback, 0, 4);
            let (buffer, pending, seen) = (t.readback.clone(), t.pending.clone(), self.seen.clone());
            enc.map_buffer_on_submit(&t.readback, wgpu::MapMode::Read, .., move |result| {
                if result.is_ok() {
                    if let Ok(bytes) = buffer.slice(..).get_mapped_range() {
                        let count = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
                        seen.store(u64::from(count) + 1, Ordering::Release);
                    }
                    buffer.unmap();
                }
                pending.store(false, Ordering::Release);
            });
            let last = self.seen.load(Ordering::Acquire);
            if self.reads.fetch_add(1, Ordering::Relaxed) % 128 == 1 && last > 0 {
                eprintln!("lumen fallback list: {} of {} half-resolution texels deferred",
                    last - 1, u64::from(receivers.0) * u64::from(receivers.1));
            }
        }
        self.seen.load(Ordering::Acquire).checked_sub(1).map(|n| n as u32)
    }
}

#[cfg(test)]
impl Targets {
    /// The indirect group count the first dispatch produced.
    pub(crate) fn group_count(&self, ctx: &crate::GpuContext) -> u32 {
        let buffer = ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: None, size: 12, mapped_at_creation: false,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        });
        let mut enc = ctx.device.create_command_encoder(&Default::default());
        enc.copy_buffer_to_buffer(&self.groups, 0, &buffer, 0, 12);
        ctx.queue.submit([enc.finish()]);
        let bytes = crate::read_mapped(ctx, &buffer).unwrap();
        u32::from_le_bytes(bytes[..4].try_into().unwrap())
    }
}
