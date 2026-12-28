//! Approximate back-to-front blending for the selected measured scalp.
//! The draw order is rebuilt from this frame's simulated world positions.
//! Neither the groom, root IDs, skinning history nor DOM order is changed.
use super::{STRAND_MAX_JOBS, STRAND_SIM_VERT_CAP};
use bytemuck::{Pod, Zeroable};
use glam::Vec3;

pub(super) const KNOTS: u32 = 16;
pub(super) const SECTIONS: u32 = 4;
const LANES: u32 = 256;
const BUCKETS: u32 = 128;
pub(super) const MAX_SECTIONS: u32 = STRAND_SIM_VERT_CAP / KNOTS * SECTIONS;
const fn scratch_words(sections: u32) -> u32 {
    let rows = sections.div_ceil(LANES);
    (rows + 1) * BUCKETS + rows * (LANES / 4)
}
#[cfg(test)]
const SCRATCH_WORDS: u32 = scratch_words(MAX_SECTIONS);
const _: () = assert!(STRAND_MAX_JOBS <= 256 && MAX_SECTIONS < 1 << 24);

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Params {
    batch: [u32; 4],
    origin: [f32; 4],
    forward: [f32; 4],
}

impl Params {
    fn new(base: u32, job: u32, count: u32, center: Vec3, scale: f32, forward: Vec3) -> Self {
        debug_assert!(
            job < STRAND_MAX_JOBS as u32
                && count <= STRAND_SIM_VERT_CAP.saturating_sub(base) / KNOTS
        );
        let sections = count * SECTIONS;
        Self {
            batch: [base, job, sections, sections.div_ceil(LANES)],
            origin: center.extend(0.0).to_array(),
            // A 32 cm head-centred span gives 2.5 mm bins at unit scale.
            // Outlying tips saturate to the nearest end bucket.
            forward: (forward / (0.32 * scale)).extend(0.0).to_array(),
        }
    }
}

pub(super) struct Order {
    params: wgpu::Buffer,
    pub(super) stream: wgpu::Buffer,
    bind: wgpu::BindGroup,
    stages: [wgpu::ComputePipeline; 3],
}

impl Order {
    pub(super) fn new(d: &wgpu::Device, live: &wgpu::Buffer) -> Self {
        use wgpu::{BufferBindingType as Ty, BufferUsages as U};
        let buffer = |name, words: u32, usage| {
            d.create_buffer(&wgpu::BufferDescriptor {
                label: Some(name),
                size: u64::from(words) * 4,
                usage,
                mapped_at_creation: false,
            })
        };
        let params = buffer(
            "groom-order-camera",
            size_of::<Params>() as u32 / 4,
            U::UNIFORM | U::COPY_DST,
        );
        let sections = ((live.size() / 32) as u32 / KNOTS * SECTIONS).clamp(SECTIONS, MAX_SECTIONS);
        let scratch = buffer("groom-order-prefix", scratch_words(sections), U::STORAGE);
        let stream = buffer(
            "groom-order-stream",
            sections,
            U::STORAGE | U::VERTEX | U::COPY_SRC,
        );
        let layout = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("groom-order"),
            entries: &[
                (0, Ty::Uniform),
                (1, Ty::Storage { read_only: true }),
                (2, Ty::Storage { read_only: false }),
                (3, Ty::Storage { read_only: false }),
            ]
            .map(|(binding, ty)| wgpu::BindGroupLayoutEntry {
                binding,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }),
        });
        let bind = d.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("groom-order"),
            layout: &layout,
            entries: &[(0, &params), (1, live), (2, &scratch), (3, &stream)].map(
                |(binding, buf)| wgpu::BindGroupEntry {
                    binding,
                    resource: buf.as_entire_binding(),
                },
            ),
        });
        let pipeline_layout = d.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("groom-order"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let module = d.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("people_strands/order.wgsl"),
            source: wgpu::ShaderSource::Wgsl(super::order_shader_source().into()),
        });
        let stages = ["count_sections", "prefix_sections", "scatter_sections"].map(|entry| {
            d.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry),
                layout: Some(&pipeline_layout),
                module: &module,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            })
        });
        Self {
            params,
            stream,
            bind,
            stages,
        }
    }

    pub(super) fn bytes(&self) -> u64 {
        self.stream.size() + self.params.size() + u64::from(scratch_words((self.stream.size() / 4) as u32)) * 4
    }

    pub(super) fn prepare(
        &self,
        q: &wgpu::Queue,
        job: u32,
        data: &super::StrandJobGpu,
        center: Vec3,
        scale: f32,
        forward: Vec3,
    ) {
        let params = Params::new(
            data.dst_vert_base,
            job,
            data.active_strands,
            center,
            scale,
            forward,
        );
        q.write_buffer(&self.params, 0, bytemuck::bytes_of(&params));
    }

    pub(super) fn encode(&self, enc: &mut wgpu::CommandEncoder, strands: u32) {
        let rows = (strands * SECTIONS).div_ceil(LANES);
        crate::frame_order::before(enc, crate::frame_order::GROOM_ORDER);
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("groom-order"),
                timestamp_writes: crate::pass_stamps::stamp("groom-order").compute(),
            });
            pass.set_bind_group(0, &self.bind, &[]);
            for (pipe, count) in self.stages.iter().zip([rows, 1, rows]) {
                pass.set_pipeline(pipe);
                pass.dispatch_workgroups(count, 1, 1);
            }
        }
        crate::frame_order::after(enc, crate::frame_order::GROOM_ORDER);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn strand_section_order_gpu_preserves_ties_and_partial_groups() {
        use crate::{GpuContext, GpuOptions, read_mapped};
        use wgpu::util::DeviceExt;

        let opt = GpuOptions::default();
        let ctx = match GpuContext::new(GpuContext::create_instance(&opt), None, opt) {
            Ok(ctx) => ctx,
            Err(e) if e.to_string().contains("no GPU adapter") => {
                eprintln!("SKIP strand order GPU test: {e}");
                return;
            }
            Err(e) => panic!("GPU context: {e}"),
        };
        let d = &ctx.device;
        let base = 17;
        let count = 257;
        let mut controls = vec![[0f32; 8]; (base + count * KNOTS) as usize];
        for (i, v) in controls[base as usize..].iter_mut().enumerate() {
            // Multiple identical keys, subcurve variation, and both limits.
            // Keep buckets away from floating-point rounding boundaries.
            let curve = i / 16;
            let segment = i % 16;
            let column = ((curve * 29 + segment / 4 * 8) % 150) as f32 - 74.75;
            v[2] = 0.0025 * column;
        }
        let live = d.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("order-test-controls"),
            contents: bytemuck::cast_slice(&controls),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let order = Order::new(d, &live);
        let stage = d.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: u64::from(count * SECTIONS) * 4,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        for (active, dir) in [
            (257, Vec3::Z),
            (1, -Vec3::Z),
            (256, Vec3::X),
            (129, -Vec3::Z),
        ] {
            let params = Params::new(base, 237, active, Vec3::ZERO, 1., dir);
            ctx.queue
                .write_buffer(&order.params, 0, bytemuck::bytes_of(&params));
            let mut encoder = d.create_command_encoder(&Default::default());
            order.encode(&mut encoder, active);
            encoder.copy_buffer_to_buffer(&order.stream, 0, &stage, 0, stage.size());
            ctx.queue.submit([encoder.finish()]);
            let result: Vec<u32> =
                bytemuck::pod_collect_to_vec(&read_mapped(&ctx, &stage).unwrap());
            let mut expected: Vec<_> = (0..active * SECTIONS).collect();
            expected.sort_by_key(|key| {
                let root = base + key / 4 * KNOTS;
                let seg = key % 4 * 4;
                let a = controls[(root + seg) as usize][2];
                let b = controls[(root + (seg + 4).min(15)) as usize][2];
                (64. - (a + b) * dir.z / 0.005).floor().clamp(0., 127.) as u32
            });
            for (&actual, key) in result.iter().zip(expected) {
                assert_eq!(actual, (237 << 24) | key);
            }
        }
    }

    #[test]
    fn measured_scalp_order_shader_validates() {
        let src = super::super::order_shader_source();
        let module = wgpu::naga::front::wgsl::parse_str(&src)
            .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&src)));
        wgpu::naga::valid::Validator::new(
            wgpu::naga::valid::ValidationFlags::all(),
            wgpu::naga::valid::Capabilities::all(),
        )
        .validate(&module)
        .unwrap();
        assert_eq!(size_of::<Params>(), 48);
        assert_eq!(module.entry_points.len(), 3);
    }

    #[test]
    fn measured_scalp_order_capacity_and_span() {
        for count in [1, 64, 65, 111_789, STRAND_SIM_VERT_CAP / KNOTS] {
            let center = Vec3::new(5., 2., -1.);
            let p = Params::new(0, 255, count, center, 1.25, -Vec3::Z);
            let [_, job, n, groups] = p.batch;
            assert_eq!(groups, (count * 4).div_ceil(256));
            assert!((groups + 1) * 128 + groups * 64 <= SCRATCH_WORDS);
            let key = (job << 24) | (n - 1);
            assert_eq!(key >> 24, 255);
            assert_eq!((key & 0xffffff) / SECTIONS, count - 1);
            assert!((p.forward[2] + 2.5).abs() < 1e-6);
        }
    }
}
