//! A second group starts at nonzero Metal slots. Each stage must see the
//! right slices of one buffer, the right array lengths and the right pairings
//! of textures and sampler states. No frame or timing assumptions.
use eo_render::{GpuContext, GpuOptions, read_mapped, wgpu};
use wgpu::util::{DeviceExt, TextureDataOrder};

#[test]
fn resource_order_offsets_and_sizes_reach_all_three_stages() {
    let opts = GpuOptions::default();
    let ctx = GpuContext::new(GpuContext::create_instance(&opts), None, opts).expect("a GPU adapter is required");
    let d = &ctx.device;
    let shader = d.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: None,
        source: wgpu::ShaderSource::Wgsl(r#"
@group(0) @binding(0) var<uniform> seed: vec4<u32>;
@group(0) @binding(1) var t0: texture_2d<f32>;
@group(0) @binding(2) var s0: sampler;
@group(1) @binding(0) var<storage, read> a: array<u32>;
@group(1) @binding(1) var t1: texture_2d<f32>;
@group(1) @binding(2) var s1: sampler;
@group(1) @binding(3) var t2: texture_2d<f32>;
@group(1) @binding(4) var s2: sampler;
@group(1) @binding(5) var<storage, read> b: array<u32>;
@group(1) @binding(6) var<storage, read_write> result: array<vec4<u32>>;

fn pick(t: texture_2d<f32>, s: sampler) -> u32 {
    return u32(round(textureSampleLevel(t, s, vec2(1.25, 0.5), 0.0).r * 255.0));
}
fn values() -> vec4<u32> {
    return vec4(seed.x + pick(t0, s0), a[1] + b[1] + arrayLength(&a) + arrayLength(&b),
                pick(t1, s1), pick(t2, s2));
}
struct VOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) @interpolate(flat) signal: vec4<u32>,
}
@vertex fn vs(@builtin(vertex_index) i: u32) -> VOut {
    let p = array(vec2(-1.0, -1.0), vec2(3.0, -1.0), vec2(-1.0, 3.0));
    return VOut(vec4(p[i], 0.0, 1.0), values());
}
@fragment fn fs(v: VOut) -> @location(0) vec4<u32> { return v.signal + values(); }
@compute @workgroup_size(1) fn cs() { result[arrayLength(&a) - 2u] = values(); }
"#.into()),
    });
    let format = wgpu::TextureFormat::Rgba8Uint;
    let render = d.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: None, layout: None,
        vertex: wgpu::VertexState { module: &shader, entry_point: Some("vs"), compilation_options: Default::default(), buffers: &[] },
        primitive: Default::default(), depth_stencil: None, multisample: Default::default(),
        fragment: Some(wgpu::FragmentState { module: &shader, entry_point: Some("fs"), compilation_options: Default::default(), targets: &[Some(format.into())] }),
        multiview_mask: None, cache: None,
    });
    let compute = d.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: None, layout: None, module: &shader, entry_point: Some("cs"), compilation_options: Default::default(), cache: None,
    });
    let mut numbers = [0u32; 132];
    numbers[0] = 7;
    numbers[64..66].copy_from_slice(&[17, 19]);
    numbers[128..131].copy_from_slice(&[23, 29, 31]);
    let data = d.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: None, contents: bytemuck::cast_slice(&numbers), usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::UNIFORM,
    });
    let result = d.create_buffer(&wgpu::BufferDescriptor {
        label: None, size: 32, usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC, mapped_at_creation: false,
    });
    let desc = wgpu::TextureDescriptor {
        label: None, size: wgpu::Extent3d { width: 2, height: 1, depth_or_array_layers: 1 }, mip_level_count: 1, sample_count: 1,
        dimension: wgpu::TextureDimension::D2, format: wgpu::TextureFormat::R8Unorm, usage: wgpu::TextureUsages::TEXTURE_BINDING, view_formats: &[],
    };
    let views = [[7, 11], [37, 41], [43, 47]].map(|bytes| {
        d.create_texture_with_data(&ctx.queue, &desc, TextureDataOrder::LayerMajor, &bytes).create_view(&Default::default())
    });
    let clamp = d.create_sampler(&Default::default());
    let repeat = d.create_sampler(&wgpu::SamplerDescriptor { address_mode_u: wgpu::AddressMode::Repeat, ..Default::default() });
    let groups = |g0, g1, writes, a_bytes| {
        use wgpu::{BindGroupEntry as Entry, BindingResource::{Buffer, Sampler, TextureView}, BufferBinding};
        let slice = |offset, size| Buffer(BufferBinding { buffer: &data, offset, size: wgpu::BufferSize::new(size) });
        let first = [
            Entry { binding: 0, resource: slice(0, 16) },
            Entry { binding: 1, resource: TextureView(&views[0]) },
            Entry { binding: 2, resource: Sampler(&clamp) },
        ];
        let second = [
            Entry { binding: 0, resource: slice(256, a_bytes) },
            Entry { binding: 1, resource: TextureView(&views[1]) },
            Entry { binding: 2, resource: Sampler(&repeat) },
            Entry { binding: 3, resource: TextureView(&views[2]) },
            Entry { binding: 4, resource: Sampler(&clamp) },
            Entry { binding: 5, resource: slice(512, 12) },
            Entry { binding: 6, resource: result.as_entire_binding() },
        ];
        (d.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout: &g0, entries: &first }),
         d.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout: &g1, entries: &second[..if writes { 7 } else { 6 }] }))
    };
    let (r0, r1) = groups(render.get_bind_group_layout(0), render.get_bind_group_layout(1), false, 8);
    let (c0, c1) = groups(compute.get_bind_group_layout(0), compute.get_bind_group_layout(1), true, 8);
    let (_, longer) = groups(compute.get_bind_group_layout(0), compute.get_bind_group_layout(1), true, 12);
    let dispatch = d.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: None, contents: bytemuck::cast_slice(&[1u32; 3]), usage: wgpu::BufferUsages::INDIRECT,
    });
    let target = d.create_texture(&wgpu::TextureDescriptor { format, usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC, ..desc });
    let view = target.create_view(&Default::default());
    // The native Metal blit uses the supplied row pitch directly. Give the
    // texture a full aligned row even when the target is just two pixels.
    let row = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
    let staging = |size| d.create_buffer(&wgpu::BufferDescriptor {
        label: None, size, usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false,
    });
    let read = staging(32);
    let pixels = staging(u64::from(row));
    let mut enc = d.create_command_encoder(&Default::default());
    {
        let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
            color_attachments: &[Some(wgpu::RenderPassColorAttachment { view: &view, depth_slice: None, resolve_target: None, ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::WHITE), store: wgpu::StoreOp::Store } })],
            ..Default::default()
        });
        pass.set_pipeline(&render);
        pass.set_bind_group(0, &r0, &[]);
        pass.set_bind_group(1, &r1, &[]);
        pass.draw(0..3, 0..1);
    }
    {
        let mut pass = enc.begin_compute_pass(&Default::default());
        pass.set_pipeline(&compute);
        pass.set_bind_group(0, &c0, &[]);
        pass.set_bind_group(1, &c1, &[]);
        pass.dispatch_workgroups(1, 1, 1);
        // Only the bound range changes. The very next indirect dispatch
        // must observe the new length and write to the second result.
        pass.set_bind_group(1, &longer, &[]);
        pass.dispatch_workgroups_indirect(&dispatch, 0);
    }
    enc.copy_buffer_to_buffer(&result, 0, &read, 0, 32);
    enc.copy_texture_to_buffer(target.as_image_copy(), wgpu::TexelCopyBufferInfo {
        buffer: &pixels, layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(row), rows_per_image: Some(1) }
    }, target.size());
    ctx.queue.submit([enc.finish()]);
    let bytes = read_mapped(&ctx, &read).unwrap();
    // Clamp samples the right texel and repeat samples the left. Each
    // stage reads the same word offsets and sees lengths two and three.
    let expected = [7 + 11, 19 + 29 + 2 + 3, 37, 47];
    assert_eq!(&bytes[..16], bytemuck::cast_slice::<u32, u8>(&expected));
    let second = [7 + 11, 19 + 29 + 3 + 3, 37, 47];
    assert_eq!(&bytes[16..32], bytemuck::cast_slice::<u32, u8>(&second));
    let rendered = read_mapped(&ctx, &pixels).unwrap();
    for pixel in rendered[..8].chunks_exact(4) {
        assert_eq!(pixel, expected.map(|v| (v * 2) as u8));
    }
}
