use super::*;
use crate::rt_gi;
use wgpu::{util::DeviceExt, BufferUsages as B, TextureUsages as T};

#[test]
fn lumen_hair_screen_and_hardware_probe_sources_validate() {
    use crate::look::{with_shader_features, ShaderFeatures};
    let features = ShaderFeatures {
        rt_gi: true,
        rt_refine: true,
        surface_lighting: true,
        ..ShaderFeatures::NONE
    };
    with_shader_features(features, || {
        rt_gi::with_lumen_screen_probes(true, || {
            for screen in [false, true] {
                rt_gi::with_rt_screen_trace(screen, || {
                    rt_gi::with_lumen_screen_trace(screen, || {
                        let validate = || {
                            let normal = rt_gi::lumen_source(true, false);
                            let source = if normal.contains("fn lp_hair_transmission") {
                                normal
                            } else {
                                inject(normal)
                            };
                            crate::cache_visibility_test::validate(&source);
                        };
                        validate();
                        rt_gi::with_lumen_surface_cache(true, || {
                            crate::rt_scene::lumen_evidence::far::observing(validate);
                        });
                    })
                });
            }
        })
    });
}

#[test]
fn lumen_hair_motion_backlight_and_hit_distance_gpu() {
    use crate::rt_scene::lumen_evidence::groom;
    let source = format!(
        "{}\n{}\n{}",
        crate::wgsl!("../hair.wgsl"),
        groom::shader(),
        r#"
@group(0) @binding(0) var<storage,read_write> result: array<f32>;
struct TestAtlas {counts: array<atomic<u32>,152>, settings: vec4u,}
@group(0) @binding(1) var<storage,read_write> lc: TestAtlas;
fn lc_observe(i: u32) { atomicAdd(&lc.counts[i], 1u); }
@compute @workgroup_size(1)
fn measure() {
    let z = vec3f(0.,0.,1.);
    let x = vec3f(1.,0.,0.);
    let p = vec3f(-.09, 0., .27);
    result[0] = lp_hair_transmission(-z * .8, z, 2.);
    result[1] = lp_hair_transmission(-z * 3., z, 5.);
    result[2] = lp_hair_transmission(-z * 12., z, 14.);
    result[3] = lp_hair_transmission(z * 3., -z, 5.);
    result[4] = lp_hair_transmission(-z, z, 1.24);
    result[5] = lp_hair_transmission(-z, z, 1.2725);
    result[6] = lp_hair_transmission(p, x, .18);
    result[7] = lp_hair_transmission(p + x * .18, -x, .18);
    result[8] = lp_hair_transmission(2. * x, z, 1.);
    lp_observe_groom(LP_GROOM_SCREEN, result[0], vec3f(1.), vec3f(result[0]));
    lp_observe_groom(LP_GROOM_TRACED, result[3], vec3f(0.), vec3f(0.));
}"#
    );
    crate::cache_visibility_test::validate(&source);
    let opts = crate::GpuOptions::default();
    let Ok(ctx) = crate::GpuContext::new(crate::GpuContext::create_instance(&opts), None, opts)
    else {
        eprintln!("no GPU adapter for hair probe transport");
        return;
    };
    let d = &ctx.device;
    let texture = |format| rt_gi::target(d, "test groom", (8, 8), format, T::RENDER_ATTACHMENT);
    let depth = texture(wgpu::TextureFormat::Depth32Float);
    let slab = texture(wgpu::TextureFormat::Rgba16Float);
    let shader = d.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: None,
        source: wgpu::ShaderSource::Wgsl(source.into()),
    });
    let pipeline = d.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: None,
        layout: None,
        module: &shader,
        entry_point: Some("measure"),
        compilation_options: Default::default(),
        cache: None,
    });
    let buffer = |size, usage| {
        d.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size,
            usage,
            mapped_at_creation: false,
        })
    };
    let out = buffer(36, B::STORAGE | B::COPY_SRC);
    let read = buffer(108, B::MAP_READ | B::COPY_DST);
    let atlas_bytes = rt_gi::lumen::scene::COUNTER_BYTES;
    let atlas = buffer(atlas_bytes + 16, B::STORAGE | B::COPY_SRC | B::COPY_DST);
    ctx.queue
        .write_buffer(&atlas, atlas_bytes + 4, bytemuck::bytes_of(&1u32));
    let probe_size = (4 * groom::WORDS) as u64;
    let probes = buffer(probe_size * 3, B::MAP_READ | B::COPY_DST);
    let results = d.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &pipeline.get_bind_group_layout(0),
        entries: &[
            BindGroupEntry {
                binding: 0,
                resource: out.as_entire_binding(),
            },
            BindGroupEntry {
                binding: 1,
                resource: atlas.as_entire_binding(),
            },
        ],
    });
    let mut enc = d.create_command_encoder(&Default::default());
    drop(enc.begin_render_pass(&wgpu::RenderPassDescriptor {
        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
            view: &slab,
            depth_slice: None,
            resolve_target: None,
            ops: wgpu::Operations {
                load: wgpu::LoadOp::Clear(wgpu::Color {
                    r: 0.125,
                    g: 0.125,
                    b: 0.125,
                    a: 0.125,
                }),
                store: wgpu::StoreOp::Store,
            },
        })],
        depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
            view: &depth,
            depth_ops: Some(wgpu::Operations {
                load: wgpu::LoadOp::Clear(0.25),
                store: wgpu::StoreOp::Store,
            }),
            stencil_ops: None,
        }),
        ..Default::default()
    }));
    let empty = Hair::new(d);
    for frame in 0..3 {
        let uniform = HeroStrandDomUniform {
            light_vp: glam::Mat4::from_translation(glam::Vec3::X * (2.0 * frame as f32))
                .to_cols_array_2d(),
            params: [1., 1.35, 1., 0.],
            ..Default::default()
        };
        let params = d.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: None,
            usage: B::UNIFORM,
            contents: bytemuck::bytes_of(&uniform),
        });
        let views = if frame == 2 {
            empty.views(None)
        } else {
            (&depth, &slab, &params)
        };
        let g = d.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &pipeline.get_bind_group_layout(1),
            entries: &entries(views),
        });
        enc.clear_buffer(&atlas, 0, Some(atlas_bytes));
        let mut pass = enc.begin_compute_pass(&Default::default());
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &results, &[]);
        pass.set_bind_group(1, &g, &[]);
        pass.dispatch_workgroups(1, 1, 1);
        drop(pass);
        enc.copy_buffer_to_buffer(&out, 0, &read, frame * 36, 36);
        enc.copy_buffer_to_buffer(
            &atlas,
            (groom::START * 4) as u64,
            &probes,
            frame * probe_size,
            probe_size,
        );
    }
    ctx.queue.submit([enc.finish()]);
    let bytes = crate::read_mapped(&ctx, &read).unwrap();
    let optical_depth = [0.5f32, 0.5, 0.5, 0.5, 0., 0.0625, 0.5, 0.5, 0.];
    for (i, b) in bytes.chunks_exact(4).enumerate() {
        let actual = f32::from_ne_bytes(b.try_into().unwrap());
        let expected = (-1.35 * optical_depth.get(i).copied().unwrap_or(0.)).exp();
        assert!(
            (actual - expected).abs() < 2e-5,
            "case {i}: actual {actual} vs expected {expected}"
        );
    }
    let observations = crate::read_mapped(&ctx, &probes).unwrap();
    for (i, data) in observations.chunks_exact(probe_size as usize).enumerate() {
        let report = groom::report(data);
        for lane in ["screen", "traced"] {
            assert_eq!(report[lane]["queries"], u32::from(i < 2));
            assert_eq!(report[lane]["attenuated"], u32::from(i == 0));
            assert_eq!(
                report[lane]["radiance_changed"],
                u32::from(i == 0 && lane == "screen")
            );
            if i == 0 {
                let loss = 1.0 - (-1.35_f64 * 0.5).exp();
                assert!((report[lane]["max_loss"].as_f64().unwrap() - loss).abs() < 2e-5);
            }
        }
    }
    eprintln!("groom probe transmission verified for 27 hit, motion and fallback cases");
}
