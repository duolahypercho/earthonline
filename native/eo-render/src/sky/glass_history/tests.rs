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
            out[id.y * 4u + id.x] = sample_distance(vec2i(id.xy)).x;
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
    assert_eq!(tex.texture().size(), counted_extent((4, 2), 4));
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
    let cpu = buffer(B::MAP_READ | B::COPY_DST);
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
    let mut enc = d.create_command_encoder(&Default::default());
    for frame in 0..2 {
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
        enc.copy_buffer_to_buffer(&out, 0, &cpu, (frame as u64) * 32, 32);
    }
    ctx.queue.submit([enc.finish()]);
    let data = crate::read_mapped(&ctx, &cpu).unwrap();
    let values = bytemuck::pod_read_unaligned::<[f32; 16]>(&data);
    assert_eq!(&values[..4], &[0., 3.125, -1., -1.]);
    assert_eq!(&values[4..8], &[0., 4.125, -1., -1.]);
    assert_eq!(&values[8..], &[0.; 8]);
    eprintln!("pane history no pane, exact single, both orders, cleared frame {values:?}");
}
