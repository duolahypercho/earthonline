use super::{MASK, apart};
use crate::look::{ShaderFeatures, with_shader_features};
use crate::radiance_cache::{RcUniform, shader_source_for, with_lumen_radiance_cache};
use crate::rt_gi::lumen::speed::gpu::waves::read_buffer;
use crate::rt_gi::{lumen::scene, with_lumen_radiosity, with_lumen_surface_cache};
use crate::rt_scene::exact_tests::{Mesh, tlas, wall};
use crate::rt_scene::lumen_evidence::far;
use wgpu::BufferUsages as U;
use wgpu::util::DeviceExt;

fn program(lighting: bool) -> String {
    let f = ShaderFeatures {
        rt_gi: true,
        radiance_cache: true,
        light_field: lighting,
        surface_lighting: lighting,
        dynamic_lighting: lighting,
        enclosed_light: lighting,
        underwater_gi_atten: lighting,
        ..ShaderFeatures::NONE
    };
    with_shader_features(f, || {
        with_lumen_radiance_cache(true, || apart(shader_source_for(true)))
    })
}

#[test]
fn lumen_far_field_native_gather_validates_with_sky_and_medium() {
    for lighting in [false, true] {
        crate::cache_visibility_test::validate(&program(lighting));
    }
}

#[test]
fn lumen_far_field_instruments_only_atlas_bound_draws() {
    let reflection = |gi| {
        let features = ShaderFeatures {
            rt_gi: gi,
            rt_reflect: true,
            unified_reflect: true,
            glass_rt: true,
            ..ShaderFeatures::NONE
        };
        with_shader_features(features, || {
            apart(crate::rt_scene::module_source(&super::compiled(
                crate::wgsl!("../rt_reflect.wgsl").to_string(),
                false,
            )))
        })
    };
    let validate = |text: String, observed: bool| {
        // Check the resource contract as well as WGSL and Metal translation.
        assert_eq!(text.contains("@group(0) @binding(21)"), observed);
        crate::cache_visibility_test::validate(&text);
    };
    with_lumen_surface_cache(true, || {
        validate(reflection(true), false);
        far::observing(|| {
            validate(reflection(true), true);
            validate(reflection(false), false);
            validate(program(true), true);
        });
    });
    with_lumen_surface_cache(false, || {
        far::observing(|| {
            validate(program(true), false);
            validate(reflection(true), false);
        })
    });
}

#[test]
fn lumen_far_field_detail_wins_and_distant_walls_replace_sky_gpu() {
    let Some(ctx) = crate::rt_scene::test_context() else {
        return;
    };
    let slab = |left, right, depth: f32, mask| Mesh {
        verts: wall(left, right, -1., 1., -depth),
        opaque: true,
        custom: 0,
        mask,
    };
    let acc = tlas(
        &ctx,
        &[
            slab(-1., 1., 4., 1),
            slab(-1., 3., 500., MASK),
            slab(-1., 3., 700., MASK),
            slab(5., 7., 1700., MASK),
            slab(7., 9., 250., MASK),
        ],
    );
    let mut source = with_lumen_surface_cache(true, || {
        with_lumen_radiosity(false, || far::observing(|| program(false)))
    });
    source.push_str(r#"
@group(1) @binding(27) var<storage,read_write> result: array<vec4f>;
@compute @workgroup_size(1)
fn inspect(@builtin(global_invocation_id) id: vec3u) {
    let o = vec3f(f32(id.x * 2u), 0., 0.);
    let d = vec3f(0., 0., -1.);
    var rq: ray_query;
    rayQueryInitialize(&rq, rt_acc, RayDesc(RAY_FLAG_FORCE_OPAQUE, RT_MASK_SCENE, 0., 440., o, d));
    while (rayQueryProceed(&rq)) {}
    let near = rayQueryGetCommittedIntersection(&rq);
    if (near.kind == RAY_QUERY_INTERSECTION_TRIANGLE) {
        result[id.x] = vec4f(near.t, 0., 0., 0.);
        return;
    }
    let range = bitcast<vec2f>(vec2i(rc.scroll_offset[0].w,rc.scroll_offset[1].w));
    let far = fc_far_query(o, d, rc.frame_rot.xyz, range, look.lx[15].zw);
    let radiance = fc_environment(o, d, vec3f(1.));
    result[id.x] = vec4f(0., select(0., far.t, far.kind == RAY_QUERY_INTERSECTION_TRIANGLE), radiance.xy);
}
"#);
    let d = &ctx.device;
    let module = d.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: None,
        source: wgpu::ShaderSource::Wgsl(source.into()),
    });
    let pipe = d.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: None,
        layout: None,
        module: &module,
        entry_point: Some("inspect"),
        compilation_options: Default::default(),
        cache: None,
    });
    let buffer = |contents: &[u8], usage| {
        d.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: None,
            contents,
            usage,
        })
    };
    let look = buffer(
        &vec![0; crate::look::LOOK_UNIFORM_BYTES as usize],
        U::UNIFORM,
    );
    let verts = [
        [0f32, 0., 0., 0., 0.],
        [1., 0., 0., 0., 0.],
        [0., 1., 0., 0., 0.],
    ];
    let vertices = buffer(bytemuck::cast_slice(&verts), U::STORAGE);
    let indices = buffer(bytemuck::cast_slice(&[0u32, 1, 2, 0, 1, 2]), U::STORAGE);
    let geos = buffer(bytemuck::cast_slice(&[0u32, 0, 0, 1 << 8]), U::STORAGE);
    let out = buffer(&[0; 5 * 16], U::STORAGE | U::COPY_SRC);
    let bind = |index, entries: &[wgpu::BindGroupEntry]| {
        d.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &pipe.get_bind_group_layout(index),
            entries,
        })
    };
    // The test scene supplies the same slot and enough space for the card
    // header and runtime array. Production uses the real scene bind group.
    let mut atlas = vec![0u32; 16 * 1024];
    let observed = buffer(
        bytemuck::cast_slice(&atlas),
        U::STORAGE | U::COPY_SRC | U::COPY_DST,
    );
    let scene = bind(
        0,
        &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: look.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: acc.as_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: vertices.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: indices.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 4,
                resource: geos.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: scene::BINDING,
                resource: observed.as_entire_binding(),
            },
        ],
    );
    for (enabled, observe) in [(false, true), (true, true), (true, false)] {
        let end = scene::COUNTER_BYTES as usize / 4;
        atlas[end + 1] = u32::from(observe);
        ctx.queue
            .write_buffer(&observed, 0, bytemuck::cast_slice(&atlas[..end + 4]));
        let mut rc = RcUniform::default();
        if enabled {
            rc.scroll_offset[0][3] = 404f32.to_bits() as i32;
            rc.scroll_offset[1][3] = super::FAR_M.to_bits() as i32;
        }
        let uniform = buffer(bytemuck::bytes_of(&rc), U::UNIFORM);
        let view = bind(
            1,
            &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: uniform.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 27,
                    resource: out.as_entire_binding(),
                },
            ],
        );
        let mut enc = d.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(&pipe);
            pass.set_bind_group(0, &scene, &[]);
            pass.set_bind_group(1, &view, &[]);
            pass.dispatch_workgroups(5, 1, 1);
        }
        ctx.queue.submit([enc.finish()]);
        let rows = bytemuck::pod_collect_to_vec::<u8, [f32; 4]>(&read_buffer(&ctx, &out));
        assert_eq!(rows[0], [4., 0., 0., 0.], "detail owns the overlap");
        let sky = [0., 0., 1., 1.];
        if enabled {
            assert_eq!(&rows[1][..2], &[0., 500.], "nearest far layer");
            let haze = 1. - (-500f32 / 3600.).exp();
            assert!(rows[1][2..].iter().all(|v| (v - haze).abs() < 1e-4));
        } else {
            assert_eq!(rows[1], sky);
        }
        assert_eq!(rows[2..], [sky; 3], "clear, too far, and too close");
        let data = read_buffer(&ctx, &observed);
        let words: [u32; far::WORDS] = bytemuck::pod_read_unaligned(&data[far::START * 4..end * 4]);
        // The fixture explicitly checks distance, then asks the native
        // probe for radiance. Only the latter uses the far wall lighting.
        let expected = if enabled && observe {
            [8, 2, 1, 1, 0, 0, 0, 0]
        } else {
            [0; far::WORDS]
        };
        assert_eq!(words, expected);
    }
}
