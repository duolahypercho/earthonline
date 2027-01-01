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
    check_pane_writers(false);
}

#[test]
#[ignore = "requires native Metal ray queries and R32Uint texture atomics"]
fn lumen_glass_history_rasterized_single_overlapping_and_reversed_gpu() {
    check_pane_writers(true);
}

fn check_pane_writers(raster: bool) {
    let ctx = rt_reflect::with_lumen_reflections(true, || {
        look::with_shader_features(features(), || {
            crate::rt_scene::test_context().expect("ray-query adapter")
        })
    });
    let d = &ctx.device;
    assert!(d.features().contains(wgpu::Features::TEXTURE_ATOMIC));
    let write = format!(
        "@group(0) @binding(0) var {WRITE_TYPE};
        struct Pane {{
            @builtin(position) pos: vec4f,
            @location(0) @interpolate(flat) rear: u32,
        }}
        @vertex fn vertex(@builtin(vertex_index) i: u32, @builtin(instance_index) pane: u32) -> Pane {{
            let uv = vec2f(f32((i << 1u) & 2u), f32(i & 2u));
            return Pane(vec4f(uv * 2. - 1., 0., 1.), pane);
        }}
        @fragment fn fill(pane: Pane) -> @location(0) vec4f {{
            let b_px = vec2i(floor(pane.pos.xy));
            if (b_px.x == 0 || (b_px.x == 1 && pane.rear == 1u)) {{ discard; }}
            let b_vd = 2. + f32(b_px.y);
            let b_img = select(1.125, 14.5, (pane.rear == 1u) != (b_px.x == 3));
            {WRITE}
            return vec4f(1.);
        }}"
    );
    let read = format!(
        "@group(0) @binding(0) var {READ_TYPE};
        @group(0) @binding(1) var<storage,read_write> out: array<vec4f, 8>;
        fn sample_distance(p:vec2i) -> vec2f {{
            var dist = 0.;
            {SAMPLE}
            return vec2f(dist);
        }}
        @compute @workgroup_size(4,2) fn read_back(@builtin(global_invocation_id) id:vec3u) {{
            let i = id.y * 4u + id.x;
            let p = vec2i(id.xy);
            // Read the two raw words beside the resolver result. The lane
            // identifies a dispatched pixel even when the frame is empty.
            out[i] = vec4f(sample_distance(p).x,
                f32(textureLoad(rs_glass_hit, p + vec2i(0, 4), 0).r),
                bitcast<f32>(textureLoad(rs_glass_hit, p, 0).r), f32(1u + i));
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
    enum Writer {
        Compute(wgpu::ComputePipeline),
        Fragment(wgpu::RenderPipeline, TextureView),
    }
    let writer = if raster {
        // Match the real blend pass: two independently rasterized interfaces
        // write the image, then the resolve reads it in the same submission.
        let shader = d.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("overlapping glass faces"),
            source: wgpu::ShaderSource::Wgsl(write.into()),
        });
        let format = TextureFormat::Rgba8Unorm;
        let colour = d
            .create_texture(&wgpu::TextureDescriptor {
                label: None,
                size: wgpu::Extent3d {
                    width: 4,
                    height: 2,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage: TextureUsages::RENDER_ATTACHMENT,
                view_formats: &[],
            })
            .create_view(&Default::default());
        let store = d.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: None,
            layout: None,
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vertex"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            primitive: Default::default(),
            depth_stencil: None,
            multisample: Default::default(),
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fill"),
                compilation_options: Default::default(),
                targets: &[Some(format.into())],
            }),
            multiview_mask: None,
            cache: None,
        });
        Writer::Fragment(store, colour)
    } else {
        Writer::Compute(pipe(format!(
            "@group(0) @binding(0) var {WRITE_TYPE};
        @compute @workgroup_size(8,2) fn fill(@builtin(global_invocation_id) id:vec3u) {{
            let x = id.x / 2u;
            if (x == 0u || id.x == 3u) {{ return; }}
            let b_px = vec2i(i32(x),i32(id.y));
            let b_vd = 2. + f32(id.y);
            let b_img = select(1.125, 14.5, ((id.x & 1u) == 1u) != (x == 3u));
            {WRITE}
        }}"
        )))
    };
    let load = pipe(read);
    let tex = counted_target(d, (4, 2));
    assert_eq!(
        tex.texture().size(),
        counted_extent((4, 2), d.limits().max_texture_dimension_2d)
    );
    let buffer = |usage| {
        d.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: 128,
            usage,
            mapped_at_creation: false,
        })
    };
    use wgpu::BufferUsages as B;
    let out = buffer(B::STORAGE | B::COPY_SRC);
    let groups = |layout: &wgpu::BindGroupLayout, reader: bool| {
        d.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout,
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
    let layout = match &writer {
        Writer::Compute(p) => p.get_bind_group_layout(0),
        Writer::Fragment(p, _) => p.get_bind_group_layout(0),
    };
    let writer_group = groups(&layout, false);
    let reader = groups(&load.get_bind_group_layout(0), true);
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
        if frame == 0 {
            match &writer {
                Writer::Compute(store) => {
                    let mut pass = enc.begin_compute_pass(&Default::default());
                    pass.set_pipeline(store);
                    pass.set_bind_group(0, &writer_group, &[]);
                    pass.dispatch_workgroups(1, 1, 1);
                }
                Writer::Fragment(store, colour) => {
                    let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                            view: colour,
                            depth_slice: None,
                            resolve_target: None,
                            ops: wgpu::Operations {
                                load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                                store: wgpu::StoreOp::Store,
                            },
                        })],
                        ..Default::default()
                    });
                    pass.set_pipeline(store);
                    pass.set_bind_group(0, &writer_group, &[]);
                    pass.draw(0..3, 0..2);
                }
            }
        }
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(&load);
            pass.set_bind_group(0, &reader, &[]);
            pass.dispatch_workgroups(1, 1, 1);
        }
        enc.copy_buffer_to_buffer(&out, 0, &cpu, 0, cpu.size());
        ctx.queue.submit([enc.finish()]);
        let data = crate::read_mapped(&ctx, &cpu).unwrap();
        let sample = bytemuck::pod_read_unaligned::<[[f32; 4]; 8]>(&data);
        let word = history_words(&ctx, &tex);
        let raw: [[f32; 2]; 8] = std::array::from_fn(|i| {
            let [x, y] = [i as u32 % 4, i as u32 / 4];
            [word(x, y + 4) as f32, f32::from_bits(word(x, y))]
        });
        eprintln!("frame {frame} mirror, writers, max, lane {sample:?}, texture {raw:?}");
        for (i, [distance, n, max, lane]) in sample.into_iter().enumerate() {
            assert_eq!(lane, (i + 1) as f32);
            assert_eq!([n, max], raw[i]);
            let expected_max = if frame != 0 || i % 4 == 0 {
                0.
            } else if i % 4 == 1 {
                3.125 + (i / 4) as f32
            } else {
                16.5 + (i / 4) as f32
            };
            assert_eq!(max, expected_max);
            values[8 * frame + i] = distance;
            counts[8 * frame + i] = n;
        }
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
    let closed = counted_extent((8, 6), 32);
    assert_eq!((closed.width, closed.height), (32, 24));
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

// Read the whole R32Uint image in one row-aligned transfer. Individual
// four-byte copies into adjacent slots lost tags on the Metal test device.
fn history_words(ctx: &crate::GpuContext, view: &TextureView) -> impl Fn(u32, u32) -> u32 {
    let t = view.texture();
    let pitch = (t.width() * 4).next_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT);
    let cpu = ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("glass history words"),
        size: u64::from(pitch) * u64::from(t.height()),
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut enc = ctx.device.create_command_encoder(&Default::default());
    enc.copy_texture_to_buffer(
        t.as_image_copy(),
        wgpu::TexelCopyBufferInfo {
            buffer: &cpu,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(pitch),
                rows_per_image: None,
            },
        },
        t.size(),
    );
    ctx.queue.submit([enc.finish()]);
    let data = crate::read_mapped(ctx, &cpu).unwrap();
    move |x, y| {
        let i = (y * pitch + x * 4) as usize;
        u32::from_le_bytes(data[i..i + 4].try_into().unwrap())
    }
}

fn camera_words(ctx: &crate::GpuContext, renderer: &crate::Renderer, p: [u32; 2]) -> [[u32; 3]; 4] {
    let hit = renderer.glass_hit.lock().unwrap();
    let g = hit.as_ref().expect("missing inline glass target");
    let word = history_words(ctx, &g.view);
    std::array::from_fn(|row| {
        std::array::from_fn(|col| word(p[0] + col as u32 * g.size.0, p[1] + row as u32 * g.size.1))
    })
}

#[test]
#[ignore = "requires hardware ray queries and R32Uint image atomics"]
fn lumen_glass_history_native_overlapping_slabs_gpu() {
    check_native_slabs(false, false);
}

#[test]
#[ignore = "requires hardware ray queries and R32Uint image atomics"]
fn lumen_glass_history_native_registered_panel_refracts_only_on_entry_gpu() {
    check_native_slabs(true, false);
}

#[test]
#[ignore = "requires hardware ray queries and R32Uint image atomics"]
fn lumen_glass_history_native_two_closed_slabs_and_mixed_rejection_gpu() {
    check_native_slabs(true, true);
}

fn check_native_slabs(registered: bool, double: bool) {
    use crate::authored::{GpuMaterial, MaterialTable};
    use crate::brdf::PbrFeatures;
    use crate::camera::Camera;
    use crate::city_bins::gpu_tests::{City, SIZE, frame_colour, read};
    use crate::look::{LightingOptions, LookOptions};
    use crate::scene::{BLEND_BIT, ObjectKind};
    use crate::scene_light::f16_to_f32;
    use crate::{Renderer, RendererInit};
    use glam::Vec3;

    // Look obliquely through two parallel slabs. The optical axis meets
    // the red/green seam on the backing wall at (30, 1.6, 17).
    let mut city = City::default();
    let mut materials = MaterialTable::new();
    materials.gltf_materials = true;
    materials.gltf_transmission = true;
    materials.gltf_factors_only = true;
    for (x, colour) in [(20., [4., 0., 0., 0.]), (30., [0., 4., 0., 0.])] {
        let wall = materials.named(
            &format!("wall-{x}"),
            GpuMaterial {
                emissive: colour,
                ..GpuMaterial::vertex_colour()
            },
        );
        city.add(
            ObjectKind::Building,
            wall,
            &[([x, -2., 16.], [x + 10., 6., 17.], 0xff20_2020)],
        );
    }
    let blend_first_object = city.objects.len() as u32;
    let thin = if registered {
        // No glTF asset in this branch. All optical data comes from
        // the registered provider and its two marked faces.
        let mut glass = eo_landmarks::set::plain_material(0.05, 0., "facade-glass");
        glass.draw = Some(crate::landmarks::DRAW_GLASS_PANE.into());
        glass.surface_options = Some(serde_json::json!({"opacity": 0.46}));
        let sheet = materials.named(
            "pane-sheet",
            crate::landmarks::material(&glass, [0.; 2], false),
        );
        glass.surface_options.as_mut().unwrap()["slabThicknessM"] = serde_json::json!(0.022);
        let solid = materials.named(
            "pane-solid",
            crate::landmarks::material(&glass, [0.; 2], false),
        );
        let first = city.vertices.len();
        let pane = city.add(
            ObjectKind::LandmarkNoShadow,
            solid,
            &[([21., 0., 25.978], [34., 4., 26.], 0xff90_8060)],
        );
        pane.kind |= BLEND_BIT;
        for v in &mut city.vertices[first + 16..first + 24] {
            v.normal |= 127 << 24;
        }
        if double {
            let first = city.vertices.len();
            let pane = city.add(
                ObjectKind::LandmarkNoShadow,
                solid,
                &[([21., 0., 21.978], [34., 4., 22.], 0xff90_8060)],
            );
            pane.kind |= BLEND_BIT;
            for v in &mut city.vertices[first + 16..first + 24] {
                v.normal |= 127 << 24;
            }
        }
        sheet
    } else {
        let gltf_slab = |thickness| {
            let m = eo_assets::CookedMaterial {
                name: format!("slab-{thickness}"),
                base_color: [1., 1., 1., 0.1],
                metallic: 0.,
                roughness: 0.06,
                emissive: [0.; 3],
                emissive_strength: 1.,
                alpha_mode: eo_assets::glb::AlphaMode::Blend,
                alpha_cutoff: 0.5,
                double_sided: false,
                extension_maps: vec![],
                extensions: eo_assets::material_extensions::MaterialExtensions {
                    optics: [1.5, 0.9, thickness, 0.],
                    ..Default::default()
                },
            };
            materials.gltf(
                &m.name,
                GpuMaterial {
                    flags: 0,
                    base: m.base_color,
                    params: [m.roughness, 0., 0., 0.],
                    ..GpuMaterial::vertex_colour()
                },
                &m,
            )
        };
        let [front, rear, thin] = [0.65, 1.25, 0.].map(gltf_slab);
        for (z, material) in [(22., rear), (26., front)] {
            let pane = city.add(
                ObjectKind::Model,
                material,
                &[([21., 0., z - 0.01], [34., 4., z], 0xffff_ffff)],
            );
            // Only the +Z face. The authored volume supplies the exit interface.
            pane.first_index += 30;
            pane.index_count = 6;
            pane.kind |= BLEND_BIT;
        }
        thin
    };
    let (w, h) = SIZE;
    let cam = Camera::new(
        Vec3::new(25., 1.6, 32.),
        (1.0_f32 / 3.).atan(),
        0.,
        w as f32 / h as f32,
    );
    let p = [w / 2 + 1, h / 2];
    let options = LookOptions {
        lighting: LightingOptions {
            rt_reflect: true,
            ..LightingOptions::OFF
        },
        glass_rt: true,
        ao: false,
        pbr: PbrFeatures(PbrFeatures::TRANSMISSION | PbrFeatures::SKIP_MAPS),
        // Run the normal resolve with no temporal mixing or fog.
        sky: crate::sky::SkyOptions {
            bloom: true,
            ..crate::sky::SkyOptions::off()
        },
        ..LookOptions::default()
    };
    let features = ShaderFeatures {
        glass_reproject: true,
        ..ShaderFeatures::of(&options, false, false, false)
    };
    rt_reflect::with_lumen_reflections(true, || {
        look::with_shader_features(features, || {
            let ctx = crate::rt_scene::test_context().expect("ray-query adapter");
            assert!(
                ctx.device
                    .features()
                    .contains(wgpu::Features::TEXTURE_ATOMIC)
            );
            let mut r = Renderer::from_init(
                &ctx,
                &RendererInit {
                    vertices: &city.vertices,
                    indices: &city.indices,
                    objects: &city.objects,
                    extra_vertices: 0,
                    extra_indices: 0,
                    materials: &materials.gpu,
                    groups: &[],
                    hlod_enter_m: 0.,
                    hlod_exit_m: 0.,
                    kit_layers: 1,
                    kit_res: 1,
                    color_format: TextureFormat::Rgba8UnormSrgb,
                    sample_count: 1,
                    multiplier: 1,
                    debug_ids: false,
                    blend_first_object,
                },
            )
            .unwrap();
            r.look.set_options(&ctx.device, options);
            r.look.set_time_of_day(15.);
            let rgb = |view: TextureView| {
                let (image, stride) = read(&ctx, view.texture(), wgpu::TextureAspect::All);
                assert_eq!(stride, 8);
                let first = (p[1] * w + p[0]) as usize * stride;
                let words = bytemuck::pod_read_unaligned::<[u16; 4]>(&image[first..first + stride]);
                [words[0], words[1], words[2]].map(f16_to_f32)
            };
            if double {
                frame_colour(&ctx, &r, &cam, 4);
                let observed = observations::report(&ctx, &r, None).unwrap();
                eprintln!("two closed glass panels {observed}");
                assert_eq!(r.glass_history_status()["double_slab_target"], true);
                let words = camera_words(&ctx, &r, p);
                assert_eq!(words[2][0], 4);
                assert!(observed["double_changed"].as_u64().unwrap() > 0);
                let hit = &observed["double_changed_sample"];
                let depths = |name: &str| [0usize, 1].map(|i| hit[name][i].as_f64().unwrap());
                let [a, c] = depths("depth_m");
                let [b, d] = depths("exit_depth_m");
                for (actual, expected) in
                    [(b / a, 6.022 / 6.), (c / a, 10. / 6.), (d / a, 10.022 / 6.)]
                {
                    assert!(
                        (actual - expected).abs() < 0.002 * expected,
                        "unexpected pane interval {hit}"
                    );
                }
                // The sample is the first changed pixel scheduled, so it can
                // lie on either side of the optical axis. Parallel slabs of
                // equal thickness must advance the ray in the same direction.
                let [fx, fy] = depths("front_shift_px");
                let [rx, ry] = depths("rear_shift_px");
                assert!(fx * rx + fy * ry > 0., "inconsistent slab paths {hit}");
                let product = hit["face_through"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|t| t.as_f64().unwrap())
                    .product::<f64>();
                assert!(product > 0. && product < 1.);
                assert!((product - hit["combined_through"].as_f64().unwrap()).abs() < 1e-6);

                // A pair of unregistered rear sheet fragments behind the
                // first solid cannot impersonate a closed second volume.
                r.debug_set_object_material(&ctx.queue, blend_first_object + 1, thin);
                frame_colour(&ctx, &r, &cam, 4);
                let mixed = observations::report(&ctx, &r, None).unwrap();
                assert_eq!(camera_words(&ctx, &r, p)[2][0], 4);
                assert_eq!(mixed["closed_slabs"], 0);
                assert!(mixed["more_than_two"].as_u64().unwrap() > 0);
                assert!(mixed["double_changed_sample"].is_null());
                assert_eq!(
                    rgb(r.look.hdr_target(w, h)),
                    rgb(r.look.resolved_view().unwrap())
                );
                return;
            }
            let capture = || {
                frame_colour(&ctx, &r, &cam, 4);
                assert_eq!(r.glass_history_status()["layered_target"], true);
                let words = camera_words(&ctx, &r, p);
                let raw = rgb(r.look.hdr_target(w, h));
                let resolved = rgb(r.look.resolved_view().expect("native glass resolve"));
                eprintln!(
                    "glass camera {p:?} words {words:x?}, before {raw:?}, resolved {resolved:?}"
                );
                assert_eq!(words[2][0], 2, "two traced visible surfaces");
                assert_ne!(words[3][0], u32::MAX, "invalid opaque backing");
                let depth = [words[0][1] ^ 0xffff0000, words[0][2], words[3][0]]
                    .map(|v| f16_to_f32((v >> 16) as u16));
                let crossings = if registered {
                    [6., 6.022, 15.]
                } else {
                    [6., 10., 15.]
                };
                for (distance, dz) in depth.into_iter().zip(crossings) {
                    let expected = dz / -cam.forward().z;
                    assert!((distance - expected).abs() < 0.01 * expected, "{depth:?}");
                }
                for row in &words[1..] {
                    for col in 1..=2 {
                        assert_eq!(
                            row[col] >> 16,
                            words[0][col] >> 16,
                            "inconsistent pane depth tag"
                        );
                    }
                }
                let low = |v| f16_to_f32(v as u16);
                let transmission = low(words[1][1]) * low(words[1][2]);
                assert!(transmission > 0. && transmission < 1.);
                (raw, resolved, [low(words[2][1]), low(words[2][2])])
            };
            let (raw, resolved, shifts) = capture();
            let observed = observations::report(&ctx, &r, None).unwrap();
            assert_eq!(observed["state"], "measured");
            assert!(observed["mirror_selected"].as_u64().unwrap() > 0);
            assert!(observed["changed_backing"].as_u64().unwrap() > 0);
            assert!(
                observed["changed_sample"]["combined_through"]
                    .as_f64()
                    .unwrap()
                    > 0.
            );
            eprintln!("layered glass coverage {observed}");
            if registered {
                assert!(
                    shifts[0] < 0.,
                    "entering face should offset the ray {shifts:?}"
                );
                assert_eq!(shifts[1], 0., "a single slab cannot displace the ray twice");
            } else {
                assert!(shifts[1] < shifts[0] && shifts[0] < 0., "{shifts:?}");
                assert!(raw[1] > raw[0], "original ray should see green");
                assert!(
                    resolved[0] > raw[0] && resolved[1] < raw[1],
                    "displaced ray should see red"
                );
            }
            // Keep both visible surfaces but remove the physical travel distance.
            let count = if registered { 1 } else { 2 };
            for id in blend_first_object..blend_first_object + count {
                r.debug_set_object_material(&ctx.queue, id, thin);
            }
            let (raw, resolved, shifts) = capture();
            let thin = observations::report(&ctx, &r, None).unwrap();
            assert!(thin["ordered"].as_u64().unwrap() > 0);
            assert_eq!(thin["nonzero_slab_shift"], 0);
            assert_eq!(thin["changed_backing"], 0);
            assert!(thin["changed_sample"].is_null());
            assert_eq!(shifts, [0.; 2]);
            assert_eq!(
                raw, resolved,
                "a zero-thickness pair must transmit straight through"
            );
        })
    });
}
