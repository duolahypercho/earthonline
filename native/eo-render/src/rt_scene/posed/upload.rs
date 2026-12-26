use super::layout::{Group, Layout, Part, TOTAL_WORDS};
use crate::{cluster_draw::brick::trace_source::TraceSource, props_lib::PropLibrary};
use anyhow::{Context, Result, ensure};
use wgpu::{BindGroupEntry, BindingResource, Buffer, Device, Queue, TextureView, util::DeviceExt};

pub(crate) struct Input {
    layout: Layout,
    lamps: Buffer,
    vertices: Buffer,
    materials: Buffer,
    maps: [TextureView; 2],
    layers: u32,
    sampler: wgpu::Sampler,
}

pub(super) struct Gpu {
    pub groups: Vec<Group>,
    pub parts: Vec<Part>,
    pub model: u32,
    pub materials: [u32; 6],
    pub blas: Vec<wgpu::Blas>,
    pipeline: wgpu::ComputePipeline,
    refresh: wgpu::BindGroup,
    count: u32,
}

fn source() -> String {
    [
        &crate::rigid_vegetation::draw::shader()
            .replace("@group(2) @binding(3)", "@group(0) @binding(0)"),
        "const PR_FIG: bool = true;",
        crate::wgsl!("../../rigid_vegetation/assembly/skin.wgsl"),
        crate::wgsl!("../../rigid_vegetation/draw.wgsl"),
        crate::wgsl!("../../cluster_draw/brick/trace.wgsl"),
    ]
    .join("\n")
}

impl Input {
    pub(crate) fn new(
        lib: &PropLibrary,
        lamps: &Buffer,
        vertices: &Buffer,
        materials: &Buffer,
        maps: &[TextureView; 3],
        layers: u32,
        sampler: &wgpu::Sampler,
    ) -> Result<Self> {
        let trace = TraceSource::new(lib)?;
        let vertex_end = u64::from(trace.first_vertex)
            + u64::from(trace.wood_vertices)
            + u64::from(trace.blade_columns) * u64::from(trace.batch_width);
        let fig = lib.fig.as_ref().context("missing posed prop")?;
        let words = u64::from(crate::props::LAMP_CAPACITY) + fig.words.len() as u64;
        ensure!(
            vertices.size()
                >= vertex_end * std::mem::size_of::<crate::props_lib::PropVertex>() as u64
                && materials.size() >= std::mem::size_of_val(lib.materials.as_slice()) as u64
                && lamps.size() >= 4 * words,
            "short posed geometry buffers"
        );
        ensure!(
            layers > 0
                && maps
                    .iter()
                    .all(|v| v.texture().depth_or_array_layers() >= layers),
            "incomplete hero layers"
        );
        for part in trace.parts {
            let m = lib
                .materials
                .get(part.material as usize)
                .context("missing prop material")?;
            let layer = -m.params[3];
            ensure!(
                layer >= 1. && layer <= layers as f32 && layer.fract() == 0.,
                "no registered hero texture for material {}",
                part.material
            );
        }
        Ok(Self {
            layout: Layout::new(trace)?,
            lamps: lamps.clone(),
            vertices: vertices.clone(),
            materials: materials.clone(),
            maps: [maps[0].clone(), maps[2].clone()],
            layers,
            sampler: sampler.clone(),
        })
    }

    /// Runs at prop attachment before the renderer publishes the library.
    /// This ordering makes the initial lamp upload the identity bind pose for
    /// all shoot vertices. Later passes update only the deforming prefix.
    pub(super) fn install(self, device: &Device, queue: &Queue, buffer: &Buffer) -> Result<Gpu> {
        let limits = device.limits();
        ensure!(
            buffer.size() >= (TOTAL_WORDS * 4) as u64
                && buffer.usage().contains(
                    wgpu::BufferUsages::STORAGE
                        | wgpu::BufferUsages::BLAS_INPUT
                        | wgpu::BufferUsages::COPY_DST
                )
                && limits.max_storage_buffers_per_shader_stage >= 5
                && limits.max_compute_invocations_per_workgroup >= 64
                && limits.max_compute_workgroup_size_x >= 64
                && self
                    .layout
                    .groups
                    .iter()
                    .all(|g| g.parts.len() <= limits.max_blas_geometry_count as usize
                        && g.triangles <= limits.max_blas_primitive_count)
                && self
                    .layout
                    .parts
                    .iter()
                    .all(|p| p.size.vertex_count <= limits.max_blas_primitive_count)
                && self.layout.vertex_order.len().div_ceil(64)
                    <= limits.max_compute_workgroups_per_dimension as usize,
            "insufficient trace capacity"
        );
        for b in [&self.lamps, &self.vertices, &self.materials, buffer] {
            ensure!(
                b.size() <= u64::from(limits.max_storage_buffer_binding_size),
                "oversized trace input"
            );
        }
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("posed prop trace vertices"),
            source: wgpu::ShaderSource::Wgsl(source().into()),
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("posed prop material and skin"),
            layout: None,
            module: &shader,
            entry_point: Some("prepare"),
            compilation_options: Default::default(),
            cache: None,
        });
        let order = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("posed prop inverse vertex order"),
            contents: bytemuck::cast_slice(&self.layout.vertex_order),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let bind = |refresh: bool| {
            let data = self.layout.params(self.layers, refresh);
            let params = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("posed prop input ranges"),
                contents: bytemuck::cast_slice(&data),
                usage: wgpu::BufferUsages::UNIFORM,
            });
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("posed prop trace inputs"),
                layout: &pipeline.get_bind_group_layout(0),
                entries: &[
                    BindGroupEntry {
                        binding: 0,
                        resource: self.lamps.as_entire_binding(),
                    },
                    BindGroupEntry {
                        binding: 1,
                        resource: self.vertices.as_entire_binding(),
                    },
                    BindGroupEntry {
                        binding: 2,
                        resource: buffer.as_entire_binding(),
                    },
                    BindGroupEntry {
                        binding: 3,
                        resource: params.as_entire_binding(),
                    },
                    BindGroupEntry {
                        binding: 4,
                        resource: self.materials.as_entire_binding(),
                    },
                    BindGroupEntry {
                        binding: 5,
                        resource: BindingResource::TextureView(&self.maps[0]),
                    },
                    BindGroupEntry {
                        binding: 6,
                        resource: BindingResource::TextureView(&self.maps[1]),
                    },
                    BindGroupEntry {
                        binding: 7,
                        resource: BindingResource::Sampler(&self.sampler),
                    },
                    BindGroupEntry {
                        binding: 8,
                        resource: order.as_entire_binding(),
                    },
                ],
            })
        };
        let refresh = bind(true);
        let initial = bind(false);
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("bind posed prop geometry"),
        });
        self.layout.upload(queue, buffer);
        dispatch(
            &mut encoder,
            &pipeline,
            &initial,
            self.layout.vertex_order.len() as u32,
        );
        queue.submit([encoder.finish()]);
        let blas = self
            .layout
            .groups
            .iter()
            .map(|g| {
                let hints = if g.joint.is_none() {
                    wgpu::AccelerationStructureFlags::PREFER_FAST_BUILD
                } else {
                    wgpu::AccelerationStructureFlags::PREFER_FAST_TRACE
                };
                let descriptors = self.layout.parts[g.parts.clone()]
                    .iter()
                    .map(|p| p.size.clone())
                    .collect();
                device.create_blas(
                    &wgpu::CreateBlasDescriptor {
                        label: Some("posed prop joint"),
                        flags: hints,
                        update_mode: wgpu::AccelerationStructureUpdateMode::Build,
                    },
                    wgpu::BlasGeometrySizeDescriptors::Triangles { descriptors },
                )
            })
            .collect();
        Ok(Gpu {
            groups: self.layout.groups,
            parts: self.layout.parts,
            model: self.layout.model,
            materials: self.layout.materials,
            blas,
            pipeline,
            refresh,
            count: self.layout.refresh,
        })
    }
}

fn dispatch(
    enc: &mut wgpu::CommandEncoder,
    pipeline: &wgpu::ComputePipeline,
    bind: &wgpu::BindGroup,
    count: u32,
) {
    let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
        label: Some("posed prop geometry"),
        timestamp_writes: crate::pass_stamps::stamp("posed prop geometry").compute(),
    });
    pass.set_pipeline(pipeline);
    pass.set_bind_group(0, bind, &[]);
    pass.dispatch_workgroups(count.div_ceil(64), 1, 1);
}

impl Gpu {
    pub(super) fn build(
        &self,
        enc: &mut wgpu::CommandEncoder,
        buffer: &Buffer,
        indices: impl Iterator<Item = usize>,
    ) {
        let entries: Vec<_> = indices
            .map(|i| {
                let group = &self.groups[i];
                let parts = self.parts[group.parts.clone()]
                    .iter()
                    .map(|part| wgpu::BlasTriangleGeometry {
                        size: &part.size,
                        vertex_buffer: buffer,
                        first_vertex: part.first_vertex,
                        vertex_stride: 20,
                        index_buffer: Some(buffer),
                        first_index: Some(part.first_index),
                        transform_buffer: None,
                        transform_buffer_offset: None,
                    })
                    .collect();
                wgpu::BlasBuildEntry {
                    blas: &self.blas[i],
                    geometry: wgpu::BlasGeometries::TriangleGeometries(parts),
                }
            })
            .collect();
        enc.build_acceleration_structures(entries.iter(), std::iter::empty());
    }

    pub(super) fn refresh(&self, enc: &mut wgpu::CommandEncoder) {
        dispatch(enc, &self.pipeline, &self.refresh, self.count);
    }
}

#[test]
fn posed_prop_shader_validates() {
    use wgpu::naga;
    let module = naga::front::wgsl::parse_str(&source()).unwrap();
    let _info = naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::all(),
    )
    .validate(&module)
    .unwrap();
    #[cfg(target_os = "macos")]
    {
        let opts = naga::back::msl::Options {
            lang_version: (2, 4),
            ..Default::default()
        };
        let (_, metal) =
            naga::back::msl::write_string(&module, &_info, &opts, &Default::default()).unwrap();
        let i = module
            .entry_points
            .iter()
            .position(|e| e.name == "prepare" && e.stage == naga::ShaderStage::Compute)
            .expect("missing prepare entry");
        metal.entry_point_names[i]
            .as_ref()
            .expect("Metal translation");
    }
}
