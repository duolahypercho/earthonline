//! Numerical checks on the exact height trace compiled into the draw passes.
use wgpu::util::{DeviceExt, TextureDataOrder};

#[test]
fn material_parallax_gpu_intersections_and_fallbacks() {
    let options = crate::GpuOptions::default();
    let ctx = match crate::GpuContext::new(crate::GpuContext::create_instance(&options), None, options) {
        Ok(ctx) => ctx,
        Err(e) if e.to_string().contains("no GPU adapter") => {
            eprintln!("SKIP parallax GPU readback: {e}");
            return;
        }
        Err(e) => panic!("{e}"),
    };
    let d = &ctx.device;
    // Constant height planes in RHM blue and ORM alpha. Layer one is a step
    // halfway across the tile, casting a shadow onto the lower half.
    let tex = d.create_texture_with_data(
        &ctx.queue,
        &wgpu::TextureDescriptor {
            label: None,
            size: wgpu::Extent3d { width: 2, height: 1, depth_or_array_layers: 2 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        },
        TextureDataOrder::LayerMajor,
        &[0, 255, 85, 170, 0, 255, 85, 170, 0, 0, 0, 0, 255, 255, 255, 255],
    ).create_view(&Default::default());
    let sampler = d.create_sampler(&Default::default());
    let src = crate::wgsl!("parallax.wgsl").to_owned() + r#"
@group(0) @binding(0) var<storage, read_write> values: array<f32>;
@group(0) @binding(1) var heights: texture_2d_array<f32>;
@group(0) @binding(2) var smp: sampler;
@compute @workgroup_size(1)
fn probe(@builtin(global_invocation_id) id: vec3u) {
    let i = id.x;
    let u = select(.5, 0., i == 6u);
    let metres = select(select(.03, 0., i == 3u), .0001, i == 4u);
    let dx = vec2f(select(.001, -.001, i == 2u), 0.);
    let dy = vec2f(0., select(.001, 0., i == 5u));
    let v = vec3f(1.,0.,select(1.,.01,i == 7u));
    let sun = normalize(vec3f(3.,0.,1.));
    let q = pom_surface(heights, smp, select(0, 1, i == 8u), select(2u, 3u, i == 1u),
                        vec2f(select(u, .497, i == 8u),.5), dx, dy,
                        vec3f(.001,0.,0.), vec3f(0.,.001,0.), v, sun, metres, true);
    values[i] = q.x;
    values[i+9u] = pom_sun_visibility;
}
"#;
    let module = d.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: None, source: wgpu::ShaderSource::Wgsl(src.into()),
    });
    let pipeline = d.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: None,
        layout: None,
        module: &module,
        entry_point: Some("probe"),
        compilation_options: Default::default(),
        cache: None,
    });
    let size = 18 * 4;
    let buffer = |usage| d.create_buffer(&wgpu::BufferDescriptor {
        label: None, size, usage, mapped_at_creation: false,
    });
    let out = buffer(wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC);
    let read = buffer(wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST);
    let group = d.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &pipeline.get_bind_group_layout(0),
        entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: out.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&tex) },
            wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::Sampler(&sampler) },
        ],
    });
    let mut enc = d.create_command_encoder(&Default::default());
    {
        let mut pass = enc.begin_compute_pass(&Default::default());
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &group, &[]);
        pass.dispatch_workgroups(9, 1, 1);
    }
    enc.copy_buffer_to_buffer(&out, 0, &read, 0, size);
    ctx.queue.submit([enc.finish()]);
    let got: Vec<f32> = bytemuck::pod_collect_to_vec(&crate::read_mapped(&ctx, &read).unwrap());
    let expected = [0.48, 0.49, 0.52, 0.5, 0.5, 0.5, 0., 0.5, 0.467];
    for (i, u) in expected.into_iter().enumerate() {
        assert!((got[i] - u).abs() < 1e-4, "ray {i}: {got:?}");
        let visibility = if i == 8 { 0. } else { 1. };
        assert!((got[i + 9] - visibility).abs() < 1e-4, "sun ray {i}: {got:?}");
    }
}
