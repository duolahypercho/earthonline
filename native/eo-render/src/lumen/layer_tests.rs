//! Optical-depth and HDR composition checks for the supported planar
//! thin-sheet path. Straight-through transmission excludes solid refraction.
use super::{ShaderFeatures, with_lumen_reflections};
use crate::rt_reflect::thin_sheet_unavailable;
use wgpu::{BlendState, CompareFunction, TextureFormat as F};

#[test]
fn lumen_reflections_layered_sheet_energy_depth_and_fallback_gpu() {
    let f = ShaderFeatures { glass_rt: true, rt_reflect: true, ..ShaderFeatures::NONE };
    with_lumen_reflections(false, || assert!(thin_sheet_unavailable(f, true, 1, false).is_some()));
    with_lumen_reflections(true, || {
        assert!(thin_sheet_unavailable(f, true, 1, false).is_none());
        for (ray, samples, debug) in [(false, 1, false), (true, 4, false), (true, 1, true)] {
            assert!(thin_sheet_unavailable(f, ray, samples, debug).is_some());
        }
        for disabled in [ShaderFeatures { glass_rt: false, ..f }, ShaderFeatures { rt_reflect: false, ..f },
                         ShaderFeatures { pt_specular: true, ..f }] {
            assert!(thin_sheet_unavailable(disabled, true, 1, false).is_some());
        }
    });
    // Use the active inline material's exact hardware-blend return. Isolate
    // direct and reflected light in separate channels from the backing mirror.
    let city = with_lumen_reflections(true, || crate::look::with_shader_features(f, || {
        crate::look::city_shader_source_blend_rt(&crate::rt_scene::blend_trace_wgsl(2))
    }));
    let begin = city.find("if (lr_sheet) { alpha =").unwrap();
    let end = city[begin..].find("thin_conserve && (m.flags & F_BLEND) != 0u);").unwrap();
    let blend = &city[begin..=begin + end + city[begin+end..].find(';').unwrap()];
    let legacy = &city[city.find("fn lk_thin_glass_alpha(").unwrap()..];
    let legacy = &legacy[..legacy.find("\n}").unwrap()+2];
    let source = [crate::wgsl!("reflection_thin.wgsl"), legacy, r#"
struct Layer { @builtin(position) p: vec4f, @location(0) @interpolate(flat) id: u32 }
@vertex fn vs(@builtin(vertex_index) v: u32, @builtin(instance_index) id: u32) -> Layer {
    let xy = array<vec2f,3>(vec2f(-1,-1), vec2f(3,-1), vec2f(-1,3));
    return Layer(vec4f(xy[v], array<f32,3>(0., .4, .8)[id], 1.), id);
}
struct Mirror { @builtin(frag_depth) z: f32, @location(0) rgb: vec4f }
@fragment fn backing(i: Layer) -> Mirror {
    return Mirror(array<f32,3>(.1,.5,.9)[u32(i.p.x) % 3u], vec4f(0,0,1,1));
}
struct Material { flags: u32, thin_absorption: f32 }
const F_BLEND = 1u;
@fragment fn pane(i: Layer) -> @location(0) vec4f {
    let near = i.id == 2u;
    let lr_sheet = u32(i.p.x) < 6u;
    let m = Material(F_BLEND, select(.25, .125, near));
    let f0 = vec3f(lr_sheet_f0(1.5));
    let n = vec3f(0,0,1);
    let v = select(vec3f(0,0,1), vec3f(sqrt(.75),0,.5), (u32(i.p.x)/3u)%2u==1u);
    let fv = mix(f0.r, 1., pow(1. - dot(n,v), 5.));
    let thin_conserve = true;
    let direct_s = select(vec3f(0,fv,0), vec3f(0), near);
    let indirect_s = select(vec3f(0), vec3f(fv,0,0), near);
    var alpha = lk_thin_glass_alpha(fv, fv, m.thin_absorption, thin_conserve);
    var lit = vec3f(0);
"#, blend, "return vec4f(lit, alpha); }"].join("\n");
    crate::cache_visibility_test::validate(&source);
    let options = crate::GpuOptions::default();
    let Ok(ctx) = crate::GpuContext::new(crate::GpuContext::create_instance(&options), None, options) else {
        eprintln!("no GPU adapter for layered glass");
        return;
    };
    let d = &ctx.device;
    let shader = d.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: None, source: wgpu::ShaderSource::Wgsl(source.into()),
    });
    let pipeline = |entry: &str, transparent: bool| d.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some(entry), layout: None,
        vertex: wgpu::VertexState { module: &shader, entry_point: Some("vs"), compilation_options: Default::default(), buffers: &[] },
        primitive: Default::default(), multisample: Default::default(), multiview_mask: None, cache: None,
        depth_stencil: Some(wgpu::DepthStencilState {
            format: F::Depth32Float, depth_write_enabled: Some(!transparent), depth_compare: Some(CompareFunction::GreaterEqual),
            stencil: Default::default(), bias: Default::default(),
        }),
        fragment: Some(wgpu::FragmentState {
            module: &shader, entry_point: Some(entry), compilation_options: Default::default(),
            targets: &[Some(wgpu::ColorTargetState { format: F::Rgba16Float, blend: transparent.then_some(BlendState::ALPHA_BLENDING),
                write_mask: wgpu::ColorWrites::ALL })],
        }),
    });
    let (backing, panes) = (pipeline("backing", false), pipeline("pane", true));
    let size = wgpu::Extent3d { width: 12, height: 1, depth_or_array_layers: 1 };
    let texture = |format| d.create_texture(&wgpu::TextureDescriptor {
        label: None, size, mip_level_count: 1, sample_count: 1, dimension: wgpu::TextureDimension::D2, format,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC, view_formats: &[],
    });
    let (color, depth) = (texture(F::Rgba16Float), texture(F::Depth32Float));
    let mut enc = d.create_command_encoder(&Default::default());
    {
        let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &color.create_view(&Default::default()), depth_slice: None, resolve_target: None,
                ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT), store: wgpu::StoreOp::Store },
            })],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: &depth.create_view(&Default::default()), stencil_ops: None,
                depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(0.), store: wgpu::StoreOp::Store }),
            }),
            ..Default::default()
        });
        pass.set_pipeline(&backing);
        pass.draw(0..3, 0..1);
        pass.set_pipeline(&panes);
        pass.draw(0..3, 1..3);
    }
    let read = d.create_buffer(&wgpu::BufferDescriptor {
        label: None, size: 512, usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ, mapped_at_creation: false,
    });
    for (tex, offset) in [(&color, 0), (&depth, 256)] {
        enc.copy_texture_to_buffer(tex.as_image_copy(), wgpu::TexelCopyBufferInfo {
            buffer: &read, layout: wgpu::TexelCopyBufferLayout { offset, bytes_per_row: Some(256), rows_per_image: None },
        }, size);
    }
    ctx.queue.submit([enc.finish()]);
    let bytes = crate::read_mapped(&ctx, &read).unwrap();
    let mut worst = 0f64;
    for x in 0..12 {
        let z = f32::from_le_bytes(bytes[256+x*4..260+x*4].try_into().unwrap());
        assert_eq!(z, [0.1, 0.5, 0.9][x%3], "glass wrote depth");
        let actual = bytemuck::pod_read_unaligned::<[u16;4]>(&bytes[8*x..8*x+8]).map(crate::scene_light::f16_to_f32);
        let cos: f64 = if (x / 3) % 2 == 0 { 1. } else { 0.5 };
        let fresnel = 0.04 + 0.96 * (1. - cos).powi(5);
        let trans = |keep: f64| if x < 6 { keep.powf(1./cos) * (1.-fresnel).powi(2) } else { keep * (1.-fresnel) };
        let expected = match x % 3 {
            0 => [fresnel, trans(0.875)*fresnel, trans(0.875)*trans(0.75)],
            1 => [fresnel, 0., trans(0.875)],
            _ => [0., 0., 1.],
        };
        assert!(actual[..3].iter().sum::<f32>() <= 1.001);
        for (a, b) in actual.into_iter().zip(expected) {
            let error = (f64::from(a) - b).abs();
            assert!(error < 0.002, "layer {x}: {actual:?} expected {expected:?}");
            worst = worst.max(error);
        }
    }
    eprintln!("12 depth, angle, sheet/fallback combinations, peak absolute HDR error {worst:.6}");
}
