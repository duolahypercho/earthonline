use super::shader_source;
use crate::look::{ShaderFeatures, with_shader_features};

fn function(src: &str, name: &str) -> String {
    let start = src.find(&format!("fn {name}(")).unwrap();
    let end = src[start..].find("\n}").unwrap() + start + 2;
    src[start..end].to_string() + "\n"
}

#[test]
fn surf_drs_current_colour_excludes_padding_and_preserves_rollback_gpu() {
    let opts = crate::GpuOptions::default();
    let ctx = match crate::GpuContext::new(crate::GpuContext::create_instance(&opts), None, opts) {
        Ok(ctx) => ctx,
        Err(e) if e.to_string().contains("no GPU adapter") => {
            eprintln!("SKIP surf DRS receiver GPU: {e}");
            return;
        }
        Err(e) => panic!("{e}"),
    };
    for drs in [false, true] {
        test_samples(&ctx, drs);
    }
}

fn test_samples(ctx: &crate::GpuContext, drs: bool) {
    let d = &ctx.device;
    // Use the composed production DRS helpers and both current-colour
    // consumers. Compare the two launch specializations without process args.
    let production = with_shader_features(ShaderFeatures { drs, ..ShaderFeatures::ALL }, shader_source);
    assert_eq!(production.contains("fn drs_clamp_uv("), drs);
    let mut src = String::from(r#"
struct Sky { drs: vec4f }
var<private> skyu: Sky;
var<private> W_REPROJECT: bool;
@group(0) @binding(0) var<storage, read_write> probes: array<vec4f, 20>;
@group(0) @binding(1) var w_scene: texture_2d<f32>;
@group(0) @binding(2) var w_depth: texture_depth_2d;
@group(0) @binding(3) var w_clamp: sampler;
"#);
    if drs {
        src += &function(&production, "drs_clamp_uv");
    }
    for name in ["w_active_dims", "w_scene_uv", "sp_scene_colour", "sp_scene_mirror"] {
        src += &function(&production, name);
    }
    src += r#"
@compute @workgroup_size(1)
fn samples(@builtin(global_invocation_id) id: vec3u) {
    W_REPROJECT = id.x % 2u == 1u;
    skyu.drs = select(vec4f(3., 2., 0., 0.), vec4f(4., 4., 0., 0.), id.x >= 2u);
    let i = id.x * 5u;
    // Keep the actual depth binding visible in both entry points. In the
    // non-DRS specialization w_scene_uv needs no depth dimensions.
    let depth_width = f32(textureDimensions(w_depth).x) / 4.;
    probes[i] = vec4f(sp_scene_colour(vec2f(5. / 6., .75)), depth_width);
    probes[i + 1u] = vec4f(sp_scene_colour(vec2f(.99)), 1.);
    probes[i + 2u] = vec4f(sp_scene_colour(vec2f(.5)), 1.);
    probes[i + 3u] = vec4f(sp_scene_colour(vec2f(.01, -.3)), 1.);
    probes[i + 4u] = vec4f(sp_scene_mirror(vec2f(5. / 6., .75), .5), 1.);
}
"#;
    let shader = d.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("surf DRS current colour"),
        source: wgpu::ShaderSource::Wgsl(src.into()),
    });
    let pipeline = d.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: None, layout: None, module: &shader, entry_point: Some("samples"),
        compilation_options: Default::default(), cache: None,
    });
    let size = wgpu::Extent3d { width: 4, height: 4, depth_or_array_layers: 1 };
    let colour = d.create_texture(&wgpu::TextureDescriptor {
        label: None, size, mip_level_count: 1, sample_count: 1,
        dimension: wgpu::TextureDimension::D2, format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    let depth = d.create_texture(&wgpu::TextureDescriptor {
        label: None, size, mip_level_count: 1, sample_count: 1,
        dimension: wgpu::TextureDimension::D2, format: wgpu::TextureFormat::Depth32Float,
        usage: wgpu::TextureUsages::TEXTURE_BINDING, view_formats: &[],
    });
    // The 3x2 active rectangle has a two-dimensional gradient. Every texel
    // outside is pure blue, so even partial bilinear bleed is measurable.
    let mut pixels = Vec::new();
    for y in 0..4 {
        for x in 0..4 {
            pixels.extend_from_slice(&if x < 3 && y < 2 {
                [64 * x as u8, 128 * y as u8, 0, 255]
            } else {
                [0, 0, 255, 255]
            });
        }
    }
    ctx.queue.write_texture(colour.as_image_copy(), &pixels,
        wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(16), rows_per_image: Some(4) },
        size);
    let colour_view = colour.create_view(&Default::default());
    let depth_view = depth.create_view(&Default::default());
    let sampler = d.create_sampler(&wgpu::SamplerDescriptor {
        address_mode_u: wgpu::AddressMode::ClampToEdge,
        address_mode_v: wgpu::AddressMode::ClampToEdge,
        min_filter: wgpu::FilterMode::Linear, mag_filter: wgpu::FilterMode::Linear,
        ..Default::default()
    });
    let bytes = 20 * 16;
    let buffer = |usage| d.create_buffer(&wgpu::BufferDescriptor {
        label: None, size: bytes, usage, mapped_at_creation: false,
    });
    let out = buffer(wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC);
    let read = buffer(wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST);
    let group = d.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None, layout: &pipeline.get_bind_group_layout(0), entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: out.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&colour_view) },
            wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(&depth_view) },
            wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::Sampler(&sampler) },
        ],
    });
    let mut enc = d.create_command_encoder(&Default::default());
    {
        let mut pass = enc.begin_compute_pass(&Default::default());
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &group, &[]);
        pass.dispatch_workgroups(4, 1, 1);
    }
    enc.copy_buffer_to_buffer(&out, 0, &read, 0, bytes);
    ctx.queue.submit([enc.finish()]);
    let got: Vec<[f32; 4]> = bytemuck::pod_collect_to_vec(&crate::read_mapped(ctx, &read).unwrap());
    assert_eq!(got.len(), 20);
    if !drs {
        for i in 0..5 {
            for arm in 1..4 {
                for j in 0..4 {
                    assert!((got[i][j] - got[i + arm * 5][j]).abs() < 1e-6,
                        "DRS-off specialization changed tap {i} arm {arm}");
                }
            }
        }
        assert!(got[0][2] > 0.99 && got[4][2] > 0.3, "DRS-off control must hit padding");
        return;
    }
    let expected = [
        [128., 128., 0., 255.], [128., 128., 0., 255.],
        [64., 64., 0., 255.], [0., 0., 0., 255.],
        // Only the first two vertical taps see green: full and half.
        [128., 128. * (0.4 + 0.25 * 0.5), 0., 255.],
    ];
    for (i, want) in expected.iter().enumerate() {
        let on = got[i + 5];
        for j in 0..4 {
            assert!((on[j] - want[j] / 255.).abs() < 2. / 255., "active tap {i}: {on:?} vs {want:?}");
            // Rollback ignores the active rectangle.
            assert!((got[i][j] - got[i + 10][j]).abs() < 1e-6, "rollback tap {i}");
            // With the full allocation active, corrected and legacy output match.
            assert!((got[i + 10][j] - got[i + 15][j]).abs() < 1e-6, "full extent tap {i}");
        }
        assert!(on[2] < 1e-6, "padding reached the active tap {i}: {on:?}");
    }
    assert!(got[0][2] > 0.99 && got[1][2] > 0.99 && got[4][2] > 0.3,
        "legacy receiver and smear must distinguish the padding: {:?}", &got[..5]);
}
