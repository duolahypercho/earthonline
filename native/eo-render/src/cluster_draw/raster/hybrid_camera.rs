//! Current-frame small triangle admission for the shared city camera.
//! The hardware pass still consumes the original vertices and indices.
//! Only its indirect command list changes for slots handled by compute.
use super::{Buffer, Raster, Usage, VisibilityView, raster_source};
use wgpu::util::DeviceExt;

#[cfg(test)]
mod tests;

#[derive(Clone, Copy)]
pub(super) struct Inputs<'a> {
    pub frame: &'a Buffer,
    pub look: &'a Buffer,
    pub objects: &'a Buffer,
    pub feedback: &'a Buffer,
    pub counter: u32,
    pub stabilized: bool,
}

pub(super) struct Hybrid {
    passes: Vec<(wgpu::ComputePipeline, wgpu::BindGroup)>,
    pub indirect: Buffer,
}

fn source(wide: bool, first: bool, stabilized: bool) -> String {
    let draw = crate::wgsl!("../../draw.wgsl");
    let structs =
        &draw[draw.find("struct Frame {").unwrap()..draw.find("// The regional kit").unwrap()];
    let look = crate::wgsl!("../../look_common.wgsl");
    let prefix = &look[look.find("struct Look {").unwrap()..];
    let prefix = &prefix[..prefix.find("view_proj_rel: mat4x4<f32>,").unwrap()
        + "view_proj_rel: mat4x4<f32>,".len()];
    let projection = &look[look.find("const ZSTAB_MAX_RANK:").unwrap()..];
    let projection =
        &projection[..projection.find("return clip;\n}").unwrap() + "return clip;\n}".len()];
    let write = match (wide, first) {
        (true, _) => "write_visibility(hit, primitive);",
        (false, true) => "write_z(hit);",
        (false, false) => "write_id(hit, primitive);",
    };
    let coverage = crate::wgsl!("hybrid.wgsl")
        .split_once("// PREPROJECTED FIXTURE")
        .unwrap()
        .0
        .replace(
            "// WRITE_WINNER",
            &format!("if (FIRST_PASS) {{ atomicAdd(&feedback[vis_size.w + 2u], 1u); }} {write}"),
        );
    let step_tag = crate::escalators::ESC_TAG_BYTE as u8;
    let mut code = raster_source(wide)
        .replace("@group(2)", "@group(0)")
        .replace("@fragment", "")
        .replace("@builtin(primitive_index) ", "");
    code.push_str(&format!(
        "\nconst SF_Z_STABILIZE: bool = {stabilized};\nconst FIRST_PASS: bool = {first};\n\
         const LANDMARK_STEP_TAG: u32 = {step_tag}u;\n\
         {structs}\n{prefix}\n}}\n{projection}\n{coverage}\n"
    ));
    code.push_str(crate::wgsl!("hybrid_camera.wgsl"));
    code
}

impl Hybrid {
    pub(super) fn new(
        d: &wgpu::Device,
        raster: &Raster,
        view: &VisibilityView,
        vb: &Buffer,
        ib: &Buffer,
        input: Inputs<'_>,
    ) -> Option<Self> {
        let limits = d.limits();
        let capacity = (raster.commands.size() - raster.first) / 20;
        let supported = |b: &Buffer| {
            b.usage().contains(Usage::STORAGE)
                && b.size()
                    <= limits
                        .max_storage_buffer_binding_size
                        .min(limits.max_buffer_size)
        };
        if capacity == 0
            || capacity > u64::from(limits.max_compute_workgroups_per_dimension)
            || limits.max_compute_invocations_per_workgroup < 128
            || limits.max_compute_workgroup_size_x < 128
            || limits.max_storage_buffers_per_shader_stage < 8
            || !(supported(vb) && supported(ib) && supported(input.objects))
            || view.width.max(view.height) > 16384
        {
            return None;
        }
        let dimensions = d.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Nanite camera projection and counter offsets"),
            contents: bytemuck::cast_slice(&[
                view.width,
                view.height,
                (raster.first / 4) as u32,
                input.counter,
            ]),
            usage: Usage::UNIFORM,
        });
        let indirect = d.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Nanite remaining hardware slots"),
            size: capacity * 20,
            usage: Usage::STORAGE | Usage::INDIRECT | Usage::COPY_SRC,
            mapped_at_creation: false,
        });
        let entries: Vec<_> = [
            &view.pixels,
            &dimensions,
            input.frame,
            input.look,
            vb,
            ib,
            &raster.commands,
            &raster.records,
            input.objects,
            &indirect,
            input.feedback,
        ]
        .into_iter()
        .enumerate()
        .map(|(binding, b)| wgpu::BindGroupEntry {
            binding: binding as u32,
            resource: b.as_entire_binding(),
        })
        .collect();
        let passes = (0..if raster.atomic64 { 1 } else { 2 })
            .map(|i| {
                let label = Some("Nanite camera tiny triangle visibility");
                let module = d.create_shader_module(wgpu::ShaderModuleDescriptor {
                    label,
                    source: wgpu::ShaderSource::Wgsl(
                        source(raster.atomic64, i == 0, input.stabilized).into(),
                    ),
                });
                let pipe = d.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label,
                    layout: None,
                    module: &module,
                    entry_point: Some("hybrid_slot"),
                    compilation_options: Default::default(),
                    cache: None,
                });
                let group = d.create_bind_group(&wgpu::BindGroupDescriptor {
                    label,
                    layout: &pipe.get_bind_group_layout(0),
                    entries: &entries,
                });
                (pipe, group)
            })
            .collect();
        Some(Self { passes, indirect })
    }

    pub(super) fn encode(&self, enc: &mut wgpu::CommandEncoder, pass: usize, slots: u32) {
        if slots == 0 {
            return;
        }
        let (pipeline, group) = &self.passes[pass];
        let mut p = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("Nanite tiny triangle visibility"),
            timestamp_writes: crate::pass_stamps::stamp("Nanite tiny triangle visibility").compute(),
        });
        p.set_pipeline(pipeline);
        p.set_bind_group(0, group, &[]);
        p.dispatch_workgroups(slots, 1, 1);
    }
}
