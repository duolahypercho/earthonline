//! Run the production visible-face emitter and its exact camera lookup.
//! Keep the vertex stream, material buffer and visibility layout native.
use super::*;
use crate::{GpuContext, GpuOptions};

#[test]
fn nanite_model_factor_limits_and_shader_variants() {
    use wgpu::naga::{
        front::wgsl,
        valid::{Capabilities, ValidationFlags, Validator},
    };
    for enabled in [false, true] {
        let src = material_kernel(enabled);
        let m = wgsl::parse_str(&src).unwrap_or_else(|e| panic!("{}", e.emit_to_string(&src)));
        let info = Validator::new(ValidationFlags::all(), Capabilities::all())
            .validate(&m)
            .unwrap();
        let entry = m
            .entry_points
            .iter()
            .position(|e| e.name == "emit_faces")
            .unwrap();
        let usage = info.get_entry_point(entry);
        let bindings = m
            .global_variables
            .iter()
            .filter(|(id, v)| {
                !usage[*id].is_empty()
                    && matches!(v.space, wgpu::naga::AddressSpace::Storage { .. })
            })
            .count();
        assert_eq!(bindings, if enabled { 12 } else { 10 });
    }
}

#[test]
fn nanite_model_factor_paths_reach_the_actual_camera() {
    use crate::agents::by_kind::tests::reached;
    use crate::city_bins::traced_near::tests::{list_source, play};
    use crate::cluster_draw::raster::ownership;
    use crate::look;
    look::with_shader_features(play(), || {
        let camera = crate::rt_composite::ensure_rt_gbuf_wgsl(
            look::city_shader_source_class(look::CITY_GENERAL),
            true,
            true,
            true,
        );
        let bins = ownership::bin_source(list_source(look::CITY_GENERAL, true));
        for s in [ownership::camera_source(camera.clone()), bins] {
            let calls = reached(&s, "fs_rtg");
            assert!(calls.contains("nanite_flat"));
            assert!(calls.contains("flat_factor_curvature"));
            assert!(calls.contains("factor_surface"));
        }
        let ordinary = reached(&camera, "fs_rtg");
        assert!(!ordinary.contains("nanite_flat"));
        assert!(!ordinary.contains("flat_factor_curvature"));
    });
}

#[test]
fn nanite_model_factor_consumption_and_fallback_gpu() {
    let opts = GpuOptions::default();
    let ctx = match GpuContext::new(GpuContext::create_instance(&opts), None, opts) {
        Ok(ctx) => ctx,
        Err(e) if e.to_string().contains("no GPU adapter") => {
            eprintln!("SKIP Nanite model factors: {e}");
            return;
        }
        Err(e) => panic!("{e}"),
    };
    let d = &ctx.device;
    let Some(owner) = Ownership::new(d, 1, 131, 1).filter(|o| o.factors) else {
        eprintln!("SKIP Nanite model factors: insufficient storage");
        return;
    };
    // Reuse a read-only array binding in the second dispatch. The first
    // dispatch uses the normal writable ownership binding of emit_faces.
    let reader = crate::wgsl!("../ownership.wgsl")
        .split_once("// BEGIN FLAT READ")
        .unwrap()
        .1
        .replace("nanite_owners", "hardware");
    let probe = r#"
var<private> nanite_paint_key: u32;
@compute @workgroup_size(1)
fn read_factor() {
    nanite_paint_key = 256u;
    let m = factor_materials[0];
    let n = unpack4x8snorm(0x4040u).xyz;
    let s = nanite_flat(0u, 0u, m, n, 0.);
    atomicStore(&feedback[0], bitcast<u32>(s.alpha));
    atomicStore(&feedback[1], bitcast<u32>(s.rough));
    atomicStore(&feedback[2], bitcast<u32>(s.metal));
    atomicStore(&feedback[3], bitcast<u32>(s.n.x));
    atomicStore(&feedback[4], bitcast<u32>(s.albedo.g));
    atomicStore(&feedback[5], bitcast<u32>(nanite_flat(1u, 0u, m, n, 0.).alpha));
    atomicStore(&feedback[6], bitcast<u32>(nanite_flat(0u, 1u, m, n, 0.).alpha));
    atomicStore(&feedback[7], bitcast<u32>(nanite_flat(0u, 0u, m, -n, 0.).alpha));
    var other = m;
    other.base.g = 0.9;
    atomicStore(&feedback[8], bitcast<u32>(nanite_flat(0u, 0u, other, n, 0.).alpha));
    // A sibling can share the same flat XYZ without sharing its tags.
    let tags = array<f32, 6>(24., 25., 26., 63., -119., -41.25);
    for (var i = 0u; i < 6u; i++) {
        let surface = nanite_flat(0u, 0u, m, n, tags[i] / 127.);
        atomicStore(&feedback[10u + i], bitcast<u32>(surface.alpha));
    }
    nanite_paint_key = 0u;
    atomicStore(&feedback[9], bitcast<u32>(nanite_flat(0u, 0u, m, n, 0.).alpha));
}
"#;
    let src = material_kernel(true) + &reader + probe;
    let module = d.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: None,
        source: wgpu::ShaderSource::Wgsl(src.into()),
    });
    let pipeline = |entry| {
        d.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: None,
            layout: None,
            module: &module,
            entry_point: Some(entry),
            compilation_options: Default::default(),
            cache: None,
        })
    };
    let emit = pipeline("emit_faces");
    let read = pipeline("read_factor");
    let buffer = |words: &[u32], usage| {
        d.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: None,
            contents: bytemuck::cast_slice(words),
            usage,
        })
    };
    let store = |words: &[u32]| buffer(words, Usage::STORAGE);
    let table = super::super::material_table(&[[0, 0, 0, 0]], |_| [1, 1]).unwrap();
    let group = |pipeline: &wgpu::ComputePipeline, resources: &[(u32, &Buffer)]| {
        d.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &pipeline.get_bind_group_layout(0),
            entries: &resources
                .iter()
                .map(|&(binding, buf)| wgpu::BindGroupEntry {
                    binding,
                    resource: buf.as_entire_binding(),
                })
                .collect::<Vec<_>>(),
        })
    };
    let stage = d.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: 64,
        usage: Usage::MAP_READ | Usage::COPY_DST,
        mapped_at_creation: false,
    });
    let good = crate::GpuMaterial {
        base: [0.25, 0.5, 0.75, 1.],
        params: [0.3, 0.6, 0., 0.],
        layer: -1,
        flags: 0,
        emissive: [0.; 4],
        ..crate::GpuMaterial::vertex_colour()
    };
    let mut textured = good;
    textured.flags = crate::authored::F_TEXTURED;
    let mut extension = good;
    extension.emissive[3] = -1.;
    let mut glass = good;
    glass.flags = crate::authored::F_GLASS;
    let mut masked = good;
    masked.flags = crate::authored::F_ALPHA_MASK;
    let curve = |tag: i8| (tag as u8 as u32) << 24 | 0x4040;
    for (material, corner, winning, valid) in [
        (good, 0x4040, 1, true),
        (good, curve(-118), 1, true),
        (good, curve(-119), 1, false),
        (good, curve(23), 1, true),
        (good, curve(24), 1, false),
        (good, curve(25), 1, false),
        (good, curve(26), 1, false),
        (good, curve(27), 1, true),
        (good, curve(62), 1, true),
        (good, curve(63), 1, false),
        (good, curve(-23) ^ 1, 1, false),
        (textured, 0x4040, 1, false),
        (good, 0x4041, 1, false),
        (extension, 0x4040, 1, false),
        (glass, 0x4040, 1, false),
        (masked, 0x4040, 1, false),
        (good, 0x4040, 1, true),
        (good, 0x4040, 0, false),
    ] {
        let mut info = [0u32; 24];
        info[20] = 1;
        info[21] = 3;
        let mut vertices = [0u32; 15];
        vertices[3] = 0x4040;
        vertices[8] = 0x4040;
        vertices[13] = corner;
        let result = buffer(&[0; 16], Usage::STORAGE | Usage::COPY_SRC);
        let mats = store(bytemuck::cast_slice(&[material]));
        let writer = group(
            &emit,
            &[
                (0, &buffer(&info, Usage::UNIFORM)),
                (2, &store(&[winning, 0, 0, 0, 0])),
                (3, &store(&table)),
                (4, &store(&[3, 1, 0, 0, 0])),
                (5, &store(&[2])),
                (6, &store(&[0, 4, 3, 0])),
                (7, &store(&[0, 1, 3, 0, 0])),
                (8, &store(&[0, 1, 2, 0, 0, 0])),
                (9, &result),
                (10, &store(&[0; 5])),
                (11, &owner.data),
                (12, &store(&vertices)),
                (16, &mats),
            ],
        );
        let reader = group(&read, &[(9, &result), (14, &owner.data), (16, &mats)]);
        let mut enc = d.create_command_encoder(&Default::default());
        owner.clear(&mut enc);
        for (pipe, bg) in [(&emit, &writer), (&read, &reader)] {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(pipe);
            pass.set_bind_group(0, bg, &[]);
            pass.dispatch_workgroups(1, 1, 1);
        }
        enc.copy_buffer_to_buffer(&result, 0, &stage, 0, stage.size());
        ctx.queue.submit([enc.finish()]);
        let out = crate::read_mapped(&ctx, &stage).unwrap();
        let w: &[f32] = bytemuck::cast_slice(&out);
        if valid {
            assert_eq!(&w[..3], &[1., 0.3, 0.6]);
            assert!((w[3] - std::f32::consts::FRAC_1_SQRT_2).abs() < 1e-6);
            assert_eq!(w[4], 0.5);
        } else {
            assert_eq!(w[0], 0.);
        }
        assert_eq!(&w[5..10], &[0.; 5]);
        assert_eq!(&w[10..15], &[0.; 5]);
        assert_eq!(w[15], w[0], "interpolated signed curvature");
    }
}
