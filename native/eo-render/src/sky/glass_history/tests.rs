use super::*;
use crate::{look, rt_reflect};

fn features() -> ShaderFeatures {
    ShaderFeatures {
        rt_reflect: true,
        glass_rt: true,
        glass_reproject: true,
        ..ShaderFeatures::NONE
    }
}

#[test]
fn lumen_glass_history_packed_rows_fit_or_disable_transparent_history() {
    let fit = counted_extent((4096, 2048), 4096);
    assert_eq!(
        (fit.width, fit.height, fit.depth_or_array_layers),
        (4096, 4096, 1)
    );
    for size in [(4097, 1), (1, 2049), (1, u32::MAX), (0, 1), (1, 0)] {
        let disabled = counted_extent(size, 4096);
        assert_eq!((disabled.width, disabled.height / 2), (1, 0));
    }
}

#[test]
fn lumen_glass_history_uses_current_opaque_or_counted_route() {
    let f = features();
    rt_reflect::with_lumen_reflections(false, || {
        assert_eq!(
            Mode::select(wgpu::Features::TEXTURE_ATOMIC, f),
            Mode::Legacy
        );
    });
    rt_reflect::with_lumen_reflections(true, || {
        look::with_shader_features(f, || {
            let city = crate::live_game::CityRecipe::blend_rt_source(f, true);
            let resolve = super::super::resolve_source(&look::look_common_source());
            for (device, route) in [
                (wgpu::Features::empty(), Mode::Unavailable),
                (wgpu::Features::TEXTURE_ATOMIC, Mode::Counted),
            ] {
                assert_eq!(Mode::select(device, f), route);
                assert_eq!(
                    Mode::select(
                        device,
                        ShaderFeatures {
                            glass_reproject: false,
                            ..f
                        }
                    ),
                    Mode::Legacy
                );
                let writer = route.writer(city.clone());
                for src in [
                    crate::glass_runs::source(&writer),
                    writer,
                    route.reader(resolve.clone()),
                ] {
                    let module = wgpu::naga::front::wgsl::parse_str(&src)
                        .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&src)));
                    wgpu::naga::valid::Validator::new(
                        wgpu::naga::valid::ValidationFlags::all(),
                        wgpu::naga::valid::Capabilities::all(),
                    )
                    .validate(&module)
                    .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&src)));
                }
            }
        })
    });
}

#[test]
#[ignore = "requires native Metal ray queries and R32Uint texture atomics"]
fn lumen_glass_history_absent_single_overlapping_and_reversed_gpu() {
    let ctx = rt_reflect::with_lumen_reflections(true, || {
        look::with_shader_features(features(), || {
            crate::rt_scene::test_context().expect("ray-query adapter")
        })
    });
    let d = &ctx.device;
    assert!(d.features().contains(wgpu::Features::TEXTURE_ATOMIC));
    let write = format!(
        "@group(0) @binding(0) var {WRITE_TYPE};
        @compute @workgroup_size(8) fn fill(@builtin(global_invocation_id) id:vec3u) {{
            let x = id.x / 2u;
            if (x == 0u || id.x == 3u) {{ return; }}
            let b_px = vec2i(i32(x),i32(id.y));
            let b_vd = 2. + f32(id.y);
            let b_img = select(1.125, 14.5, ((id.x & 1u) == 1u) != (x == 3u));
            {WRITE}
        }}"
    );
    let read = format!(
        "@group(0) @binding(0) var {READ_TYPE};
        @group(0) @binding(1) var<storage,read_write> out: array<f32>;
        fn sample_distance(p:vec2i) -> vec2f {{
            var dist = 0.;
            {SAMPLE}
            return vec2f(dist);
        }}
        @compute @workgroup_size(4) fn read_back(@builtin(global_invocation_id) id:vec3u) {{
            let i = id.y * 4u + id.x;
            out[i] = sample_distance(vec2i(id.xy)).x;
            // For the 4x2 full layered target, writer counts are in tile (0, 2).
            out[8u + i] = f32(textureLoad(rs_glass_hit, vec2i(id.xy) + vec2i(0, 4), 0).r);
        }}"
    );
    let pipe = |source: String| {
        let module = d.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: None,
            source: wgpu::ShaderSource::Wgsl(source.into()),
        });
        d.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: None,
            layout: None,
            module: &module,
            entry_point: None,
            compilation_options: Default::default(),
            cache: None,
        })
    };
    let store = pipe(write);
    let load = pipe(read);
    let tex = counted_target(d, (4, 2));
    assert_eq!(
        tex.texture().size(),
        counted_extent((4, 2), d.limits().max_texture_dimension_2d)
    );
    let buffer = |usage| {
        d.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: 64,
            usage,
            mapped_at_creation: false,
        })
    };
    use wgpu::BufferUsages as B;
    let out = buffer(B::STORAGE | B::COPY_SRC);
    let groups = |pipeline: &wgpu::ComputePipeline, reader: bool| {
        d.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&tex),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: out.as_entire_binding(),
                },
            ][..1 + usize::from(reader)],
        })
    };
    let writer = groups(&store, false);
    let reader = groups(&load, true);
    let mut values = [0f32; 16];
    let mut counts = [0f32; 16];
    for frame in 0..2 {
        // Match the game's submission boundary. Read this frame before
        // clearing the same atomic image for the next view.
        let cpu = buffer(B::MAP_READ | B::COPY_DST);
        let mut enc = d.create_command_encoder(&Default::default());
        drop(enc.begin_render_pass(&wgpu::RenderPassDescriptor {
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &tex,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                    store: wgpu::StoreOp::Store,
                },
            })],
            ..Default::default()
        }));
        for (p, bg) in [(&store, &writer), (&load, &reader)]
            .into_iter()
            .skip(frame)
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(p);
            pass.set_bind_group(0, bg, &[]);
            pass.dispatch_workgroups(1, 2, 1);
        }
        enc.copy_buffer_to_buffer(&out, 0, &cpu, 0, 64);
        ctx.queue.submit([enc.finish()]);
        let data = crate::read_mapped(&ctx, &cpu).unwrap();
        let sample = bytemuck::pod_read_unaligned::<[f32; 16]>(&data);
        eprintln!("frame {frame} mirror distances and writer counts {sample:?}");
        values[8 * frame..8 * (frame + 1)].copy_from_slice(&sample[..8]);
        counts[8 * frame..8 * (frame + 1)].copy_from_slice(&sample[8..]);
    }
    assert_eq!(&values[..4], &[0., 3.125, -1., -1.]);
    assert_eq!(&values[4..8], &[0., 4.125, -1., -1.]);
    assert_eq!(&values[8..], &[0.; 8]);
    assert_eq!(&counts[..8], &[0., 1., 2., 2., 0., 1., 2., 2.]);
    assert_eq!(&counts[8..], &[0.; 8]);
    eprintln!("pane history no pane, exact single, both orders, cleared frame {values:?}");
}

#[test]
fn lumen_glass_history_layered_volume_validates_material_and_resolve() {
    use crate::brdf::PbrFeatures;
    let f = ShaderFeatures {
        pbr: PbrFeatures(PbrFeatures::TRANSMISSION | PbrFeatures::SKIP_MAPS),
        drs: true,
        ..features()
    };
    rt_reflect::with_lumen_reflections(true, || {
        look::with_shader_features(f, || {
            let route = Mode::select(wgpu::Features::TEXTURE_ATOMIC, f);
            let writer = route.writer(crate::live_game::CityRecipe::blend_rt_source(f, true));
            let reader = route.reader(super::super::resolve_source(&look::look_common_source()));
            for src in [writer, reader] {
                let module = wgpu::naga::front::wgsl::parse_str(&src)
                    .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&src)));
                wgpu::naga::valid::Validator::new(
                    wgpu::naga::valid::ValidationFlags::all(),
                    wgpu::naga::valid::Capabilities::all(),
                )
                .validate(&module)
                .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&src)));
            }
        });
    });
    assert_eq!(
        counted_extent((8, 6), 24),
        wgpu::Extent3d {
            width: 24,
            height: 24,
            depth_or_array_layers: 1
        }
    );
    let limited = counted_extent((8, 6), 23);
    assert_eq!((limited.width, limited.height), (8, 12));
}

#[test]
#[ignore = "requires native Metal ray queries and R32Uint texture atomics"]
fn lumen_glass_history_layered_refraction_depth_energy_and_rejection_gpu() {
    let ctx = rt_reflect::with_lumen_reflections(true, || {
        look::with_shader_features(features(), || {
            crate::rt_scene::test_context().expect("ray-query adapter")
        })
    });
    let d = &ctx.device;
    assert!(d.features().contains(wgpu::Features::TEXTURE_ATOMIC));
    // One row for each submission order. Force the second writer to run
    // in a separate dispatch, and use actual depth, backdrop and tile views.
    let slab = crate::wgsl!("../../pbr_glass.wgsl")
        .split_once("// KHR_materials_dispersion")
        .unwrap()
        .0;
    let layers = crate::wgsl!("layers.wgsl");
    let resolve = crate::wgsl!("resolve.wgsl");
    let write = format!(
        r#"
        @group(0) @binding(0) var {WRITE_TYPE};
        @group(0) @binding(1) var lk_glass_depth: texture_depth_2d;
        @group(0) @binding(2) var op_backdrop: texture_2d<f32>;
        struct Look {{ inv_view_proj: mat4x4f, view_proj_rel: mat4x4f }}
        const look = Look(
            mat4x4f(vec4f(0.), vec4f(0.), vec4f(0.,0.,0.,1.), vec4f(0.,0.,-1.,0.)),
            mat4x4f(vec4f(1.,0.,0.,0.), vec4f(0.,1.,0.,0.), vec4f(0.), vec4f(0.)));
        {slab}
        {layers}
        fn pane(id: vec3u, step: u32) {{
            let rear = (id.y == 0u) != (step == 0u);
            let x = id.x;
            if (x == 0u || ((x == 1u || x == 12u) && rear) || (step == 2u && x != 8u)) {{ return; }}
            let b_px = vec2i(id.xy);
            let b_vd = select(2., 4., rear && x != 6u);
            let b_img = select(8., 40., rear);
            {WRITE}
            lr_pane_hit = vec2f(b_vd, b_vd + b_img);
            if (x == 7u && rear) {{ lr_pane_hit = vec2f(0.); }}
            let thickness = select(select(0.25, 0.5, rear), 0., x == 5u);
            lr_slab_path = pbr_slab(normalize(vec3f(1.,0.,1.)), vec3f(0.,0.,1.), thickness, 1.5).xyz;
            // At 11 the front path crosses 10 at the rear plane. At 14
            // it would reach backing 13, but crosses the missing rear at 12.
            if (x == 10u && rear) {{ lr_slab_path = vec3f(-0.25, 0., 0.); }}
            if (x == 11u) {{ lr_slab_path = vec3f(select(-0.5, 0., rear), 0., 0.); }}
            if (x == 14u) {{ lr_slab_path = vec3f(select(-1., 0., rear), 0., 0.); }}
            lr_pane_record(b_px, select(.25, .5, rear));
        }}
        @compute @workgroup_size(16) fn first(@builtin(global_invocation_id) id:vec3u) {{ pane(id, 0u); }}
        @compute @workgroup_size(16) fn second(@builtin(global_invocation_id) id:vec3u) {{ pane(id, 1u); }}
        @compute @workgroup_size(16) fn third(@builtin(global_invocation_id) id:vec3u) {{ pane(id, 2u); }}
    "#
    );
    let read = format!(
        r#"
        @group(0) @binding(0) var {READ_TYPE};
        @group(0) @binding(1) var<storage, read_write> out: array<vec4f>;
        {resolve}
        @compute @workgroup_size(16) fn inspect(@builtin(global_invocation_id) id:vec3u) {{
            let p = vec2i(id.xy);
            let size = vec2i(16, 2);
            let pair = lr_pane_pair(p, size);
            let index = 2u * (id.y * 16u + id.x);
            out[index] = vec4f(pair.depth, pair.mirror);
            let backing = select(vec3f(1., 0., 1.), vec3f(0., 1., 1.), (id.x & 1u) == 1u);
            let current = vec3f(0.625) + 0.375 * backing;
            out[index+1u] = vec4f(lr_refract_pair(p, size, size, current), lr_pane_mirror(pair));
        }}
    "#
    );
    let shader = |src: String| {
        d.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("two glass layers"),
            source: wgpu::ShaderSource::Wgsl(src.into()),
        })
    };
    let pipe = |module: &wgpu::ShaderModule, entry| {
        d.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: None,
            layout: None,
            module,
            entry_point: Some(entry),
            compilation_options: Default::default(),
            cache: None,
        })
    };
    let store = shader(write);
    let load = shader(read);
    let writers = ["first", "second", "third"].map(|entry| pipe(&store, entry));
    let reader = pipe(&load, "inspect");
    let tex = counted_target(d, (16, 2));
    let size = wgpu::Extent3d {
        width: 16,
        height: 2,
        depth_or_array_layers: 1,
    };
    let texture = |format, usage| {
        d.create_texture(&wgpu::TextureDescriptor {
            label: None,
            size,
            format,
            usage: TextureUsages::TEXTURE_BINDING | usage,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            view_formats: &[],
        })
    };
    let depth = texture(
        TextureFormat::Depth32Float,
        TextureUsages::RENDER_ATTACHMENT,
    )
    .create_view(&Default::default());
    let background = texture(TextureFormat::Rgba8Unorm, TextureUsages::COPY_DST);
    ctx.queue.write_texture(
        background.as_image_copy(),
        &[255, 0, 255, 255, 0, 255, 255, 255].repeat(16),
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(64),
            rows_per_image: Some(2),
        },
        size,
    );
    let backing = background.create_view(&Default::default());
    let buffer = |usage| {
        d.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: 1024,
            usage,
            mapped_at_creation: false,
        })
    };
    use wgpu::BufferUsages as B;
    let out = buffer(B::STORAGE | B::COPY_SRC);
    let cpu = buffer(B::MAP_READ | B::COPY_DST);
    let mut enc = d.create_command_encoder(&Default::default());
    drop(enc.begin_render_pass(&wgpu::RenderPassDescriptor {
        depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
            view: &depth,
            stencil_ops: None,
            depth_ops: Some(wgpu::Operations {
                load: wgpu::LoadOp::Clear(0.125),
                store: wgpu::StoreOp::Store,
            }),
        }),
        ..Default::default()
    }));
    for (i, pipeline) in writers.iter().chain([&reader]).enumerate() {
        let mut entries = vec![wgpu::BindGroupEntry {
            binding: 0,
            resource: wgpu::BindingResource::TextureView(&tex),
        }];
        if i < writers.len() {
            entries.push(wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::TextureView(&depth),
            });
            entries.push(wgpu::BindGroupEntry {
                binding: 2,
                resource: wgpu::BindingResource::TextureView(&backing),
            });
        } else {
            entries.push(wgpu::BindGroupEntry {
                binding: 1,
                resource: out.as_entire_binding(),
            });
        }
        let bg = d.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &pipeline.get_bind_group_layout(0),
            entries: &entries,
        });
        let mut pass = enc.begin_compute_pass(&Default::default());
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, &bg, &[]);
        pass.dispatch_workgroups(1, 2, 1);
    }
    enc.copy_buffer_to_buffer(&out, 0, &cpu, 0, 1024);
    ctx.queue.submit([enc.finish()]);
    let data = crate::read_mapped(&ctx, &cpu).unwrap();
    let rows = bytemuck::pod_read_unaligned::<[[f32; 8]; 32]>(&data);
    // Snell's law for 45-degree incidence at index 1.5. Projection is
    // eight pixels per unit at one metre, the backing is eight metres away.
    let sin_i = 0.5_f64.sqrt();
    let sin_t = sin_i / 1.5;
    let shift = (0.25 + 0.5) * sin_i * (1. - sin_t / (1. - sin_t * sin_t).sqrt());
    let delta = (0.375 * shift) as f32;
    for row in rows.chunks_exact(16) {
        assert_eq!(&row[4][..4], &[2., 4., 10., 44.]);
        assert_eq!(row[4][7], 44., "rear lobe dominates after transmission");
        assert!((row[4][4] - (1. - delta)).abs() < 0.0005);
        assert!((row[4][5] - (0.625 + delta)).abs() < 0.0005);
        assert_eq!(row[4][6], 1., "constant radiance must remain constant");
        // The displaced ray uses the rear offset at 10 (-0.25), not the
        // undeviated pixel at 11 (0). Total offset -0.75, throughput 0.375.
        assert_eq!(&row[11][4..7], &[0.90625, 0.71875, 1.]);
        assert_eq!(&row[14][4..7], &[1., 0.625, 1.], "missing rear crossing");
        for i in [0, 1, 6, 7, 8, 12] {
            assert_eq!(&row[i][..4], &[0.; 4], "invalid pair at {i}");
        }
        for i in [0, 1, 2, 5, 6, 7, 8, 9] {
            let expected = if i % 2 == 0 {
                [1., 0.625, 1.]
            } else {
                [0.625, 1., 1.]
            };
            assert_eq!(
                &row[i][4..7],
                &expected,
                "no usable offset or missing tap at {i}"
            );
        }
    }
    assert_eq!(&rows[..16], &rows[16..]);
    eprintln!(
        "glass registered two depths and mirror hits {:?}, transmitted colour {:?}, expected transfer {delta}",
        &rows[4][..4],
        &rows[4][4..7]
    );
}
