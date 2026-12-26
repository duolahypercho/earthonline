//! `EO_CHECK_INDIRECT` (vendor/wgpu-hal `indirect_check.rs`): it counts every indirect
//! draw and finds those wgpu's validation would have emptied.

use crate::{GpuContext, GpuOptions};
use wgpu::BufferUsages as U;
use wgpu::util::DeviceExt as _;
use wgpu_hal::metal::{indirect_check_counts, set_indirect_check};

const SHADER: &str = r#"
@vertex fn vs(@location(0) p: vec2<f32>, @location(1) o: vec4<f32>) -> @builtin(position) vec4<f32> {
    return vec4<f32>(p + o.xy, 0.0, 1.0);
}
@fragment fn fs() -> @location(0) vec4<f32> { return vec4<f32>(1.0); }
@compute @workgroup_size(1) fn cs() {}
"#;

#[test]
fn every_indirect_argument_is_checked_against_what_is_bound() {
    // The invalid ranges below still lie inside their whole buffers, past the bound slice.
    let options = GpuOptions { indirect_validation: false, ..Default::default() };
    let ctx = GpuContext::new(GpuContext::create_instance(&options), None, options).expect("a GPU");
    let d = &ctx.device;
    let upload = |label: &str, words: &[u32], usage| {
        d.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: Some(label), contents: bytemuck::cast_slice(words), usage })
    };
    let vertices = upload("icheck-vertices", &[0; 16], U::VERTEX);
    let instances = upload("icheck-instances", &[0; 32], U::VERTEX);
    let indices = upload("icheck-indices", &[0; 16], U::INDEX);
    // index_count, instances, first_index, base_vertex, first_instance
    let indexed = upload(
        "icheck-indexed",
        &[3, 1, 0, 0, 0, /* empty */ 0, 0, 0, 0, 0, /* to the last of each */ 3, 4, 3, 0, 0, /* past the indices */ 3, 1, 6, 0, 0, /* past the instances */ 3, 5, 0, 0, 0],
        U::INDIRECT,
    );
    // vertex_count, instances, first_vertex, first_instance
    let plain = upload("icheck-plain", &[3, 1, 0, 0, /* past the vertices */ 3, 1, 2, 0], U::INDIRECT);
    let groups = upload("icheck-groups", &[1, 1, 1, /* over the limit */ 70_000, 1, 1], U::INDIRECT);

    let module = d.create_shader_module(wgpu::ShaderModuleDescriptor { label: None, source: wgpu::ShaderSource::Wgsl(SHADER.into()) });
    let pipeline = d.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: None,
        layout: None,
        vertex: wgpu::VertexState {
            module: &module,
            entry_point: Some("vs"),
            compilation_options: Default::default(),
            buffers: &[
                Some(wgpu::VertexBufferLayout { array_stride: 8, step_mode: wgpu::VertexStepMode::Vertex, attributes: &wgpu::vertex_attr_array![0 => Float32x2] }),
                Some(wgpu::VertexBufferLayout { array_stride: 16, step_mode: wgpu::VertexStepMode::Instance, attributes: &wgpu::vertex_attr_array![1 => Float32x4] }),
            ],
        },
        primitive: Default::default(),
        depth_stencil: None,
        multisample: Default::default(),
        fragment: Some(wgpu::FragmentState { module: &module, entry_point: Some("fs"), compilation_options: Default::default(), targets: &[Some(wgpu::TextureFormat::Rgba8Unorm.into())] }),
        multiview_mask: None,
        cache: None,
    });
    let compute = d.create_compute_pipeline(&wgpu::ComputePipelineDescriptor { label: None, layout: None, module: &module, entry_point: Some("cs"), compilation_options: Default::default(), cache: None });
    let view = d
        .create_texture(&wgpu::TextureDescriptor { label: None, size: wgpu::Extent3d { width: 8, height: 8, depth_or_array_layers: 1 }, mip_level_count: 1, sample_count: 1, dimension: wgpu::TextureDimension::D2, format: wgpu::TextureFormat::Rgba8Unorm, usage: wgpu::TextureUsages::RENDER_ATTACHMENT, view_formats: &[] })
        .create_view(&Default::default());

    set_indirect_check(true);
    let mut enc = d.create_command_encoder(&Default::default());
    {
        let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("icheck-pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment { view: &view, depth_slice: None, resolve_target: None, ops: Default::default() })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        pass.set_pipeline(&pipeline);
        // 3 vertices and 4 instances bound, of buffers that hold 8 of each; 6 of 16 indices.
        pass.set_vertex_buffer(0, vertices.slice(..24));
        pass.set_vertex_buffer(1, instances.slice(..64));
        pass.set_index_buffer(indices.slice(..24), wgpu::IndexFormat::Uint32);
        pass.multi_draw_indexed_indirect(&indexed, 0, 5);
        pass.multi_draw_indirect(&plain, 0, 2);
    }
    {
        let mut pass = enc.begin_compute_pass(&Default::default());
        pass.set_pipeline(&compute);
        pass.dispatch_workgroups_indirect(&groups, 0);
        pass.dispatch_workgroups_indirect(&groups, 12);
    }
    ctx.queue.submit([enc.finish()]);
    d.poll(wgpu::PollType::wait_indefinitely()).expect("poll");
    set_indirect_check(false);

    let found = indirect_check_counts();
    let of = |label: &str| found.iter().find(|(l, _)| l == label).map(|(_, c)| *c).unwrap_or_else(|| panic!("{label} not seen in {found:?}"));
    let indexed = of("icheck-indexed");
    assert_eq!((indexed.draws, indexed.drawing, indexed.bad), (5, 4, 2), "{found:?}");
    let plain = of("icheck-plain");
    assert_eq!((plain.draws, plain.bad), (2, 1), "{found:?}");
    let groups = of("icheck-groups");
    assert_eq!((groups.dispatches, groups.bad), (2, 1), "{found:?}");
    println!("indirect check: 7 draws and 2 dispatches looked at, 3 bad draws and 1 bad dispatch found");
}
