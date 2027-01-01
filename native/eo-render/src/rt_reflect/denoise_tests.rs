//! Replay the production denoiser without ray sampling noise from a particular
//! adapter. Four strips of one plane receive the same known two-valued signal.

use super::{G_FORMAT, MOMENTS_FORMAT, RESULT_FORMAT, Z_FORMAT};
use wgpu::{BufferUsages as B, TextureUsages as T, util::DeviceExt};

const W: u32 = 64;
const H: u32 = 8;
const FRAMES: u32 = 18;
const ROUGH: [f32; 4] = [0.03125, 0.125, 0.25, 0.5];

fn kernels() -> String {
    use crate::look::{ShaderFeatures, with_shader_features};
    let features = ShaderFeatures {
        physical_materials: true, surface_lighting: true, stable_reflections: true, rt_refine: true,
        ..ShaderFeatures::NONE
    };
    let src = with_shader_features(features, || crate::look::sf_select(include_str!("../rt_reflect.wgsl")));
    // Bind the same stage textures to a single group. A stationary camera
    // reprojects the plane to its pixel centres. No room or scene edits.
    let bindings = &src[src.find("@group(2) @binding(0) var rr_in_a:").unwrap()..src.find("fn rr_pos(").unwrap()];
    let input = r#"
@group(0) @binding(9) var rr_gb_c: texture_2d<f32>;
@group(0) @binding(10) var rr_gb_n: texture_2d<f32>;
struct Params { size: vec4u, params: vec4f, fwd: vec4f, cam: vec4f, prev_cam: vec4f, prev_fwd: vec4f, prev_vp: mat4x4f }
struct Look { inv_view_proj: mat4x4f }
const x_axis = vec4f(1, 0, 0, 0);
const y_axis = vec4f(0, 1, 0, 0);
const z_axis = vec4f(0, 0, 1, 0);
const w_axis = vec4f(0, 0, 0, 1);
const look = Look(mat4x4f(x_axis, y_axis, z_axis, w_axis));
const rr = Params(vec4u(64, 8, 128, 16), 16. * w_axis, z_axis, vec4f(0), w_axis, z_axis,
                  mat4x4f(x_axis, y_axis, z_axis + w_axis, vec4f(0)));
fn rr_pos(px: vec2i) -> vec4f {
    let uv = (vec2f(px) + 0.5) / vec2f(rr.size.zw);
    return vec4f(vec3f(uv.x * 2. - 1., 1. - uv.y * 2., 1.) * textureLoad(rr_in_b, px / 2, 0).w, 1.);
}
fn lk_luma(v: vec3f) -> f32 { return dot(v, vec3f(0.2126, 0.7152, 0.0722)); }
fn rt_changed_near(p: vec3f, n: vec3f, d: f32) -> bool { return false; }
fn rt_has_lit_neighbor(p: vec2i, g: vec4f, a: texture_2d<f32>, b: texture_2d<f32>, c: texture_2d<f32>, r: f32) -> bool { return false; }
"#;
    let pool = &src[src.find("fn rr_pool_weight(").unwrap()..src.find("fn rr_vndf(").unwrap()];
    let passes = &src[src.find("fn rr_temporal(").unwrap()..];
    [bindings.replace("@group(2)", "@group(0)").as_str(), input, pool, "@compute @workgroup_size(8, 8)", passes].join("\n")
}

#[test]
fn reflection_denoiser_noise_lag_and_disocclusion_by_roughness_gpu() {
    measure(Sequence::Noise, false, false);
}

#[test]
fn lumen_reflection_denoiser_noise_lag_and_disocclusion_by_roughness_gpu() {
    measure(Sequence::Noise, true, false);
}

#[test]
fn lumen_denoiser_rejects_mirror_to_rough_at_unchanged_depth_gpu() {
    measure(Sequence::Replacement, false, false);
    measure(Sequence::Replacement, true, false);
}

#[test]
fn reflection_disocclusion_tags_only_complete_reveals_gpu() {
    measure(Sequence::Noise, false, true);
    measure(Sequence::Noise, true, true);
}

#[test]
fn lumen_reflection_crossing_discards_only_replaced_receivers_gpu() {
    measure(Sequence::Crossing, true, false);
    measure(Sequence::Crossing, true, true);
}

#[derive(Clone, Copy, PartialEq)]
enum Sequence { Noise, Replacement, Crossing }

// A person moves across a polished surface with a pane on the right.
// At the silhouette both depth and normal stay inside the donor gate.
fn receiver(frame: u32, x: u32) -> usize {
    let person = match frame {
        1 | 2 => (24..36).contains(&x),
        3 => (30..42).contains(&x),
        _ => false,
    };
    if person { 0 } else if x < 32 { 1 } else { 2 }
}

fn check_crossing(data: &[u8], moments: &[u8], bytes: usize) {
    for (frame, plane) in moments.chunks_exact(2 * bytes).enumerate() {
        for (i, pixel) in plane.chunks_exact(16).enumerate() {
            let f = frame as u32;
            let x = i as u32 % W;
            let kind = receiver(f, x);
            let age = (0..=f).rev().take_while(|&time| receiver(time, x) == kind).count();
            let [n, _, _, _] = bytemuck::pod_read_unaligned::<[f32; 4]>(pixel);
            assert_eq!(n, age as f32, "wrong reflection history at {frame}, pixel {i}");
            for stage in 0..2 {
                let start = (2 * frame + stage) * bytes + 8 * i;
                let color = bytemuck::pod_read_unaligned::<[u16; 4]>(&data[start..start+8])
                    .map(crate::scene_light::f16_to_f32);
                for (channel, value) in color[..3].iter().enumerate() {
                    let expected = if kind == channel { 1. } else { 0. };
                    assert!((value - expected).abs() < 0.002,
                        "receiver bleed at frame {frame}, pixel {i}, stage {stage}: {color:?}");
                }
            }
        }
    }
}

fn measure(sequence: Sequence, guarded: bool, capture: bool) {
    let replacement = sequence == Sequence::Replacement;
    let crossing = sequence == Sequence::Crossing;
    let source = if guarded {
        kernels().replace("// lr:opaque ", "")
    } else {
        kernels()
    };
    let source = super::with_reprojection_tags(source, capture);
    crate::cache_visibility_test::validate(&source);
    let options = crate::GpuOptions::default();
    let Ok(ctx) = crate::GpuContext::new(crate::GpuContext::create_instance(&options), None, options) else {
        eprintln!("no GPU adapter for reflection history");
        return;
    };
    let d = &ctx.device;
    let module = d.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: None, source: wgpu::ShaderSource::Wgsl(source.into()),
    });
    let pipe = |name: &str, bindings: &[u32]| {
        let entries: Vec<_> = bindings.iter().map(|&binding| {
            let ty = match binding {
                4..=6 => wgpu::BindingType::StorageTexture {
                    access: wgpu::StorageTextureAccess::WriteOnly, view_dimension: wgpu::TextureViewDimension::D2,
                    format: [RESULT_FORMAT, MOMENTS_FORMAT, Z_FORMAT][binding as usize - 4],
                },
                7 => wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None },
                _ => wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable: false },
                    view_dimension: wgpu::TextureViewDimension::D2, multisampled: false },
            };
            wgpu::BindGroupLayoutEntry { binding, visibility: wgpu::ShaderStages::COMPUTE, ty, count: None }
        }).collect();
        let group = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: None, entries: &entries });
        let layout = d.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: None, bind_group_layouts: &[Some(&group)], immediate_size: 0 });
        d.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: None, layout: Some(&layout), module: &module, entry_point: Some(name),
            compilation_options: Default::default(), cache: None,
        })
    };
    let temporal = pipe("rr_temporal", &[0, 1, 2, 3, 4, 5, 8, 9, 10]);
    let spatial = pipe("rr_atrous", &[0, 1, 2, 4, 6, 7, 9, 10]);
    let tex = |format, scale, pixels: Option<Vec<[f32; 4]>>| {
        let size = wgpu::Extent3d { width: W * scale, height: H * scale, depth_or_array_layers: 1 };
        let desc = wgpu::TextureDescriptor {
            label: None, size, mip_level_count: 1, sample_count: 1, dimension: wgpu::TextureDimension::D2, format,
            usage: T::TEXTURE_BINDING | T::STORAGE_BINDING | T::COPY_SRC, view_formats: &[],
        };
        if let Some(data) = pixels {
            d.create_texture_with_data(&ctx.queue, &desc, wgpu::util::TextureDataOrder::LayerMajor, bytemuck::cast_slice(&data))
        } else {
            d.create_texture(&desc)
        }.create_view(&Default::default())
    };
    let finish = tex(G_FORMAT, 2, Some((0..W*H*4).map(|i| {
        let rough = if crossing { 0.5 } else { ROUGH[((i % (2*W)) / 32) as usize] };
        [0., 0., 0., rough]
    }).collect()));
    let opaque = tex(G_FORMAT, 2, Some(vec![[0., 0., 1., 2./3.]; (W*H*4) as usize]));
    let replaced = replacement.then(|| tex(G_FORMAT, 2, Some(vec![[0.,0.,0.,0.5]; (W*H*4) as usize])));
    let geom = [-1., 4., 12.].map(|z| tex(G_FORMAT, 1, Some(vec![[0., 0., 1., z]; (W*H) as usize])));
    let history = [0, 1].map(|_| tex(RESULT_FORMAT, 1, None));
    let moments = [0, 1].map(|_| tex(MOMENTS_FORMAT, 1, None));
    let tmp = tex(RESULT_FORMAT, 1, None);
    let out = tex(RESULT_FORMAT, 1, None);
    let depth = tex(Z_FORMAT, 1, None);
    let steps = [[1u32, 0, 0, 0], [2, 1, 1, 0]].map(|s| d.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: None, usage: B::UNIFORM, contents: bytemuck::bytes_of(&s),
    }));
    let bytes = u64::from(W * H * 8);
    let images = bytes * u64::from(FRAMES) * 2;
    let tag_frames = if crossing { vec![0, 1, 2, 3, 4] } else { vec![0, 16, 17] };
    let extra = if capture || crossing { tag_frames.len() as u64 * 2 * bytes } else { 0 };
    let read = d.create_buffer(&wgpu::BufferDescriptor { label: None, size: images + extra,
        usage: B::COPY_DST | B::MAP_READ, mapped_at_creation: false });
    let mut enc = d.create_command_encoder(&Default::default());
    let frames = if replacement { 3 } else if crossing { tag_frames.len() as u32 } else { FRAMES };
    for frame in 0..frames {
        let moving = crossing.then(|| tex(G_FORMAT, 2, Some((0..W*H*4).map(|p| {
            let kind = receiver(frame, (p / 2) % W);
            [0., 0., 1., (kind + 1) as f32 / 3.]
        }).collect())));
        let normal = moving.as_ref().unwrap_or(&opaque);
        let finish = if frame == 1 { replaced.as_ref().unwrap_or(&finish) } else { &finish };
        // At 8 the light steps down under continuing noise. At 16 reveal a
        // red plane at triple the depth. At 17 switch it off without motion.
        let input = tex(G_FORMAT, 1, Some((0..W*H).map(|p| {
            if crossing {
                let mut c = [0., 0., 0., 1.];
                c[receiver(frame, p % W)] = 1.;
                return c;
            }
            let noise = if (p + p / W + frame) % 2 == 0 { 0.5 } else { -0.5 };
            match frame {
                16 => [4., 0., 0., 1.],
                17 => [0., 0., 0., 1.],
                _ => [0., 0., (if frame < 8 { 1. } else { 0.5 }) + noise, 1.],
            }
        }).collect()));
        let now = frame as usize % 2;
        let prev = 1 - now;
        let g = &geom[if frame < 16 { 1 } else { 2 }];
        let old = &geom[match frame { 0 => 0, 1..=16 => 1, _ => 2 }];
        let mut pass = |pipeline: &wgpu::ComputePipeline, entries: &[(u32, &wgpu::TextureView)], step: Option<&wgpu::Buffer>| {
            let mut entries: Vec<_> = entries.iter().map(|&(binding, t)| wgpu::BindGroupEntry {
                binding, resource: wgpu::BindingResource::TextureView(t),
            }).collect();
            if let Some(s) = step { entries.push(wgpu::BindGroupEntry { binding: 7, resource: s.as_entire_binding() }); }
            let bg = d.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout: &pipeline.get_bind_group_layout(0), entries: &entries });
            let mut p = enc.begin_compute_pass(&Default::default());
            p.set_pipeline(pipeline);
            p.set_bind_group(0, &bg, &[]);
            p.dispatch_workgroups(W / 8, H / 8, 1);
        };
        pass(&temporal, &[(0, &input), (1, g), (2, old), (3, &history[prev]), (4, &history[now]),
            (5, &moments[now]), (8, &moments[prev]), (9, finish), (10, normal)], None);
        for (i, (src, dst)) in [(&history[now], &tmp), (&tmp, &out)].into_iter().enumerate() {
            pass(&spatial, &[(0, src), (1, g), (2, &moments[now]), (4, dst), (6, &depth), (9, finish), (10, normal)], Some(&steps[i]));
        }
        let moment_offset = if replacement {
            Some(u64::from(frame) * 2 * bytes)
        } else if capture || crossing {
            tag_frames.iter().position(|&n| frame == n).map(|i| images + i as u64 * 2 * bytes)
        } else { None };
        if let Some(offset) = moment_offset {
            enc.copy_texture_to_buffer(moments[now].texture().as_image_copy(), wgpu::TexelCopyBufferInfo {
                buffer: &read, layout: wgpu::TexelCopyBufferLayout {
                    offset, bytes_per_row: Some(W * 16), rows_per_image: None,
                },
            }, moments[now].texture().size());
        }
        if replacement { continue; }
        for (stage, t) in [&history[now], &out].into_iter().enumerate() {
            enc.copy_texture_to_buffer(t.texture().as_image_copy(), wgpu::TexelCopyBufferInfo {
                buffer: &read, layout: wgpu::TexelCopyBufferLayout {
                    offset: (u64::from(frame) * 2 + stage as u64) * bytes, bytes_per_row: Some(W * 8), rows_per_image: None,
                },
            }, t.texture().size());
        }
    }
    ctx.queue.submit([enc.finish()]);
    let mapped = crate::read_mapped(&ctx, &read).unwrap();
    let (data, moments) = mapped.split_at(images as usize);
    if crossing {
        check_crossing(data, moments, bytes as usize);
        return;
    }
    for (frame, plane) in tag_frames.into_iter().zip(moments.chunks_exact((bytes * 2) as usize)) {
        for (i, pixel) in plane.chunks_exact(16).enumerate() {
            let [n, _, _, tag] = bytemuck::pod_read_unaligned::<[f32; 4]>(pixel);
            let (x, y) = (i as u32 % W, i as u32 / W);
            // Missing prior geometry, mirrors and clipped footprints have
            // no complete donor set. The next frame must see decoded history.
            let complete = x >= 16 && x + 1 < W && y + 1 < H;
            assert_eq!(tag <= -2., frame == 16 && complete, "frame {frame}, pixel {x},{y}");
            if frame == 16 && complete {
                assert_eq!(n, 1.);
                assert_eq!(tag, if guarded { -5. - ROUGH[(x / 16) as usize] } else { -2. });
            } else if frame == 17 && complete {
                assert_eq!(n, 2., "tag survived into the next history lookup at {x},{y}");
            }
        }
    }
    if replacement {
        let second = &data[(2*bytes) as usize..(4*bytes) as usize];
        for (i, pixel) in second.chunks_exact(16).enumerate() {
            let frames = f32::from_ne_bytes(pixel[..4].try_into().unwrap());
            let x = i % W as usize;
            if x < 16 {
                assert_eq!(frames, if guarded { 1. } else { 2. }, "mirror at {i}");
            } else if x >= 48 {
                assert_eq!(frames, 2., "stable rough surface at {i}");
            } else {
                assert_eq!(frames, if guarded { 1. } else { 2. }, "glossy to rough at {i}");
            }
        }
        let third = &data[(4*bytes) as usize..(6*bytes) as usize];
        for (i, pixel) in third.chunks_exact(16).enumerate() {
            let frames = f32::from_ne_bytes(pixel[..4].try_into().unwrap());
            match i % W as usize {
                0..16 => assert_eq!(frames, 1., "mirror restored at {i}"),
                16..48 => assert_eq!(frames, if guarded { 1. } else { 3. }, "rough to glossy at {i}"),
                _ => assert_eq!(frames, 3., "unchanged rough surface at {i}"),
            }
        }
        eprintln!("lumen finish round trip guarded={guarded}, 384 changed and 128 unchanged receivers");
        return;
    }
    for (band, rough) in ROUGH.iter().enumerate() {
        let mut lag = [0.; 8];
        let mut rms = 0f64;
        for (i, frame) in data.chunks_exact(bytes as usize).enumerate() {
            let mut mean = 0.;
            for (p, px) in frame.chunks_exact(8).enumerate() {
                let [r, g, b, _] = bytemuck::pod_read_unaligned::<[u16; 4]>(px).map(crate::scene_light::f16_to_f32);
                assert!([r, g, b].into_iter().all(|v| v.is_finite() && v >= 0.));
                if i >= 32 {
                    assert_eq!([g, b], [0., 0.], "stale channel stage {i} pixel {p}");
                    assert!((r - if i < 34 { 4. } else { 0. }).abs() < 0.01);
                }
                if p % W as usize / 16 != band || i % 2 == 0 { continue; }
                let weight = 1. / f64::from(W * H / 4);
                mean += f64::from(b) * weight;
                if (8..16).contains(&i) { rms += (f64::from(b) - 1.).powi(2) * weight / 4.; }
            }
            if (16..32).contains(&i) && i % 2 == 1 { lag[i / 2 - 8] = mean - 0.5; }
        }
        eprintln!("roughness {rough}, raw RMSE 0.5, filtered {:.5}, step lag {lag:.5?}, zero leak on reveal", rms.sqrt());
        if band == 0 {
            assert_eq!(rms, 0.25, "the mirror must preserve its individual rays");
        } else {
            assert!(rms.sqrt() < 0.5, "noise was not reduced");
        }
        assert!(lag[7].abs() < 0.25 && lag[7].abs() <= lag[0].abs() + 0.005);
    }
}
