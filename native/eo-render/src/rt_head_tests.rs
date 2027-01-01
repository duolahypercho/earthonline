//! Real visibility rays for lifted luminaires. Change only the input frame
//! records and their count. Production selection, optics and ray queries run
//! unchanged against small independent blockers in parallel lanes.

use crate::look::{ShaderFeatures, with_shader_features};
use crate::{GpuContext, GpuOptions, read_mapped, rt_scene};
use wgpu::util::DeviceExt;

const LANES: usize = 22;
const PROBE: &str = r#"
var<private> fixture_lamps: array<RtLocalLight, 2>;
@group(1) @binding(0) var<storage, read_write> result: array<vec4f>;

@compute @workgroup_size(1)
fn head_probe(@builtin(global_invocation_id) id: vec3u) {
    let i = id.x;
    let z = 4. * f32(i);
    let x = select(0., 2., i >= 3u && i <= 5u);
    let pos = vec3f(0., 6.28, z);
    let size = select(2.28, 0., i == 6u || i == 9u);
    let kind = select(3u, 0u, i == 7u);
    let reach = select(12., 5., i == 11u);
    let cd = select(64., 0., i == 8u);
    // Both dominant slots must use the same visibility convention.
    fixture_lamps[0] = RtLocalLight(pos, cd, vec3f(1.,0.,0.), reach, vec3f(0.,-1.,0.), 0., 0.5, kind, size, 0.);
    fixture_lamps[1] = RtLocalLight(pos, cd * 0.5, vec3f(0.,0.,1.), reach, vec3f(0.,-1.,0.), 0., 0.5, kind, size, 0.);
    let n = vec3f(0.,1.,0.);
    if (i >= 18u) {
        // A spot at each of the primary DI near-field probe distances.
        // No aperture lift or occluder changes the point source response.
        let height = array(.1, .2, .25, .5)[i - 18u];
        let origin = vec3f(0., height, z);
        fixture_lamps[0] = RtLocalLight(origin, 2., vec3f(1.,0.,0.), 20., -n, 0., .25, 3u, 0., 0.);
        fixture_lamps[1] = RtLocalLight(origin, 1., vec3f(0.,0.,1.), 20., -n, 0., .25, 3u, 0., 0.);
    } else if (i >= 12u) {
        // Two colours through one measured 6.6 m² bay, then the same
        // intensity on a storey-limited tube at and below the cutoff.
        let origin = vec3f(select(0., 1.5, i == 14u), 2., z);
        var axis = select(-n, n, i == 13u);
        if (i == 14u) { axis = vec3f(-1., 0., 0.); }
        let outer = select(0., -0.3, i >= 16u);
        let pad = select(0., select(-1000., -999., i == 17u), i >= 16u);
        fixture_lamps[0] = RtLocalLight(origin, 66., vec3f(1.,0.,0.), 20., axis, outer, 1., 4u, 6.6, pad);
        fixture_lamps[1] = RtLocalLight(origin, 33., vec3f(0.,0.,1.), 20., axis, outer, 1., 4u, 6.6, pad);
    }
    var spec = vec3f(0.);
    result[i] = rt_eval_local_lights(vec3f(x,0.,z), n, RtHit(), n, &spec);
}
"#;

fn probe(source: bool, dynamic: bool, gi: bool) -> String {
    let f = ShaderFeatures {
        source_lighting: source,
        dynamic_lighting: dynamic,
        radiance_cache: dynamic,
        rt_reflect: true,
        rt_refine: true,
        ..ShaderFeatures::NONE
    };
    let mut src = with_shader_features(f, || rt_scene::module_source(&format!("const RT_PASS_GI: bool = {gi};\n{PROBE}")));
    for (before, after) in [
        ("return rt_local_lights[i];", "return fixture_lamps[i];"),
        ("let max_l = min(u32(rt_water.lights.z + 0.5), 1024u);", "let max_l = 2u;"),
    ] {
        assert_eq!(src.matches(before).count(), 1, "fixture binding drift: {before}");
        src = src.replace(before, after);
    }
    src
}

#[test]
fn lifted_lamp_permutations_validate() {
    for source in [false, true] {
        for dynamic in [false, true] {
            for gi in [false, true] {
                let src = probe(source, dynamic, gi);
                let m = wgpu::naga::front::wgsl::parse_str(&src).unwrap_or_else(|e| panic!("{}", e.emit_to_string(&src)));
                wgpu::naga::valid::Validator::new(wgpu::naga::valid::ValidationFlags::all(), wgpu::naga::valid::Capabilities::all())
                    .validate(&m).unwrap_or_else(|e| panic!("source={source} dynamic={dynamic} gi={gi}: {e:#}"));
            }
        }
    }
}

fn probe_context() -> anyhow::Result<GpuContext> {
    static INIT: std::sync::Mutex<()> = std::sync::Mutex::new(());
    let _guard = INIT.lock().unwrap();
    let options = GpuOptions::default();
    let wanted = rt_scene::wanted();
    rt_scene::set_wanted(true);
    let gpu = GpuContext::new(GpuContext::create_instance(&options), None, options);
    rt_scene::set_wanted(wanted);
    gpu
}

#[test]
fn lifted_lamp_gpu_rejects_a_shutter_but_keeps_light_under_its_vault() {
    let ctx = probe_context().expect("a GPU adapter is required");
    if !ctx.ray_query {
        eprintln!("SKIP: {} has no inline ray queries", ctx.info.name);
        return;
    }
    let d = &ctx.device;
    // Receiver at y=0, lens at y=4, virtual optical source at y=6.28.
    // At y=2 the off-axis paths cross x=1 and x=1.36 respectively.
    let mut verts: Vec<[f32; 3]> = Vec::new();
    for (lane, x, y) in [
        (1, 0., 4.2), (2, 0., 3.8), (4, 1., 2.), (5, 1.36, 2.),
        (6, 0., 4.2), (7, 0., 4.2), (9, 0., 6.08), (10, 0., 4.), (15, 0., 1.),
    ] {
        let z = 4. * lane as f32;
        // Single triangle. The accepted segment lands strictly in its interior.
        verts.extend([[x - 0.20, y, z - 0.5], [x + 0.20, y, z - 0.5], [x, y, z + 0.5]]);
    }
    let vb = d.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("lamp blockers"), contents: bytemuck::cast_slice(&verts), usage: wgpu::BufferUsages::BLAS_INPUT,
    });
    let size = wgpu::BlasTriangleGeometrySizeDescriptor {
        vertex_format: wgpu::VertexFormat::Float32x3, vertex_count: verts.len() as u32,
        index_format: None, index_count: None, flags: wgpu::AccelerationStructureGeometryFlags::OPAQUE,
    };
    let flags = wgpu::AccelerationStructureFlags::PREFER_FAST_TRACE;
    let update_mode = wgpu::AccelerationStructureUpdateMode::Build;
    let blas = d.create_blas(
        &wgpu::CreateBlasDescriptor { label: None, flags, update_mode },
        wgpu::BlasGeometrySizeDescriptors::Triangles { descriptors: vec![size.clone()] },
    );
    let mut tlas = d.create_tlas(&wgpu::CreateTlasDescriptor { label: None, max_instances: 1, flags, update_mode });
    tlas[0] = Some(wgpu::TlasInstance::new(&blas, [1.,0.,0.,0., 0.,1.,0.,0., 0.,0.,1.,0.], 0, 0xff));
    let entry = wgpu::BlasBuildEntry {
        blas: &blas,
        geometry: wgpu::BlasGeometries::TriangleGeometries(vec![wgpu::BlasTriangleGeometry {
            size: &size, vertex_buffer: &vb, first_vertex: 0, vertex_stride: 12,
            index_buffer: None, first_index: None, transform_buffer: None, transform_buffer_offset: None,
        }]),
    };
    let mut enc = d.create_command_encoder(&Default::default());
    enc.build_acceleration_structures(std::iter::once(&entry), std::iter::once(&tlas));
    ctx.queue.submit([enc.finish()]);

    let buffer = |usage| d.create_buffer(&wgpu::BufferDescriptor {
        label: None, size: 16 * LANES as u64, usage, mapped_at_creation: false,
    });
    let count = d.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("fixture light count"), contents: bytemuck::bytes_of(&2u32), usage: wgpu::BufferUsages::STORAGE,
    });
    // (all zero: every lamp counts, `sources.x` 0)
    let look = d.create_buffer(&wgpu::BufferDescriptor {
        label: Some("fixture look"), size: crate::look::LOOK_UNIFORM_BYTES as u64, usage: wgpu::BufferUsages::UNIFORM, mapped_at_creation: false,
    });
    let result = buffer(wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC);
    let staging = buffer(wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST);
    for (source, dynamic, gi) in [
        (false, false, false), (true, false, false), (false, true, false),
        (false, true, true), (true, true, true),
    ] {
        let module = d.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("lifted lamp"), source: wgpu::ShaderSource::Wgsl(probe(source, dynamic, gi).into()),
        });
        let pipe = d.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: None, layout: None, module: &module, entry_point: Some("head_probe"),
            compilation_options: Default::default(), cache: None,
        });
        let bind = |index, binding, resource| d.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None, layout: &pipe.get_bind_group_layout(index), entries: &[wgpu::BindGroupEntry { binding, resource }],
        });
        let scene = d.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None, layout: &pipe.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: look.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: tlas.as_binding() },
                wgpu::BindGroupEntry { binding: 17, resource: count.as_entire_binding() },
            ],
        });
        let output = bind(1, 0, result.as_entire_binding());
        let mut enc = d.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(&pipe);
            pass.set_bind_group(0, &scene, &[]);
            pass.set_bind_group(1, &output, &[]);
            pass.dispatch_workgroups(LANES as u32, 1, 1);
        }
        enc.copy_buffer_to_buffer(&result, 0, &staging, 0, result.size());
        ctx.queue.submit([enc.finish()]);
        let got = bytemuck::pod_read_unaligned::<[[f32; 4]; LANES]>(&read_mapped(&ctx, &staging).unwrap());
        // Analytic inverse square, cosine and range window from the virtual
        // point. Only visibility uses the physical lens. Legacy shadows leave 8%.
        let blocked = if source || dynamic { 0. } else { 0.08 };
        let above = if source || dynamic { 1. } else { blocked };
        let narrow = if source || dynamic { 0. } else { 1. };
        let near_spot = if source { 0. } else { 1. };
        let visibility = [1., above, blocked, 1., narrow, above, blocked, blocked, 0., near_spot, above, 0.];
        let near_heights = [0.1_f64, 0.2, 0.25, 0.5];
        assert_eq!(got.len(), visibility.len() + 6 + near_heights.len());
        for (i, sample) in got[..visibility.len()].iter().enumerate() {
            let x: f32 = if (3..=5).contains(&i) { 2. } else { 0. };
            let d2 = 6.28f32.powi(2) + x*x;
            let expected = 64. * (1. - (d2 / 144.).powi(2)).powi(2) / d2 * (6.28 / d2.sqrt()) * visibility[i];
            for (actual, target) in sample.iter().zip([expected, 0., expected * 0.5, if i == 8 || i == 11 { 0. } else { 2. }]) {
                assert!((actual - target).abs() < 0.0005, "source={source} dynamic={dynamic} gi={gi} lane={i}: {sample:?} expected {target}");
            }
        }
        for (i, sample) in got[..18].iter().enumerate().skip(visibility.len()) {
            let d = if i == 14 { 2.5f64 } else { 2. };
            let ca = if i == 14 { 0.6f64 } else { 1. };
            let supported = i != 13 && i != 17 && (source || i < 16);
            let angular = if i >= 16 {
                1. / d.powi(2)
            } else if source {
                ca / (d.powi(2) + 6.6 / std::f64::consts::PI)
            } else {
                let t = ((ca - 0.18) / (0.96 - 0.18)).clamp(0., 1.);
                0.55 * t*t * (3. - 2.*t) / (d.powi(2) + 1.15 * 6.6 + 1.5)
            };
            let visible = if i == 15 { f64::from(blocked) } else { 1. };
            let red = if supported { 66. * angular * (2. / d) * (1. - (d / 20.).powi(4)).powi(2) * visible } else { 0. };
            for (actual, expected) in sample.iter().zip([red, 0., red * 0.5, if supported { 2. } else { 0. }]) {
                assert!((f64::from(*actual) - expected).abs() < 0.0005,
                    "bay source={source} dynamic={dynamic} gi={gi} lane={i}: {sample:?} expected {expected}");
            }
        }
        for (sample, d) in got[18..].iter().zip(near_heights) {
            // The legacy route clamps the distance before normalizing.
            let d2 = d * d;
            let area = d2.max(if source { 0.04 } else { 0.08 });
            let distance = if source { d } else { area.sqrt() };
            let red = 2. * (d / distance) * eo_sky::cine_lamps::pool_window(distance, 20.) / area;
            for (actual, expected) in sample.iter().zip([red, 0., red * 0.5, 2.]) {
                assert!((f64::from(*actual) - expected).abs() < 0.0005,
                    "near source={source} dynamic={dynamic} gi={gi} d={d}: {sample:?} expected {expected}");
            }
        }
        eprintln!("source={source} dynamic={dynamic} gi={gi} red={:?}", got.map(|v| v[0]));
    }
}

/// Check the real GPU merge against a linear scan of that same frame. The
/// atomic append order is device-dependent, but the lookup must preserve it.
#[test]
fn merged_light_candidates_cover_every_reachable_slot_in_order() {
    use crate::rt_dynamic_lights::{RtDynamicLight, RtDynamicLightsGpu};
    const CHECK: &str = r#"
@group(1) @binding(0) var<storage, read_write> result: array<vec4u>;
@compute @workgroup_size(64)
fn check(@builtin(global_invocation_id) gid: vec3u) {
    let count = min(rt_local_count[0], 1024u);
    let p = vec3f(f32(gid.x % 32u) * 16. - 256., 0., f32(gid.x / 32u) * 16. - 256.);
    var cursor = rt_candidates(p, count);
    var slot = rt_next_light(&cursor, 0u);
    var visited = 0u;
    var missed = 0u;
    var hits = 0u;
    for (var i = 0u; i < count; i++) {
        let l = rt_fetch_local_light(i);
        let v = l.pos - p;
        let reach = l.range * 1.42;
        if (dot(v,v) < reach * reach) {
            hits++;
            if (slot != i) { missed++; }
        }
        if (slot == i) {
            visited++;
            slot = rt_next_light(&cursor, i + 1u);
        }
    }
    result[gid.x] = vec4u(missed + u32(slot < count), visited, hits, count);
}
"#;
    let ctx = match probe_context() {
        Err(e) if e.to_string().contains("no GPU adapter") => {
            eprintln!("SKIP: {e}");
            return;
        }
        other => other.unwrap(),
    };
    if !ctx.ray_query {
        eprintln!("SKIP: {} has no inline ray queries", ctx.info.name);
        return;
    }
    let d = &ctx.device;
    let f = ShaderFeatures { rt_reflect: true, ..ShaderFeatures::NONE };
    let src = with_shader_features(f, || rt_scene::module_source(CHECK));
    let module = d.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("frame light lookup"), source: wgpu::ShaderSource::Wgsl(src.into()),
    });
    let pipe = d.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: None, layout: None, module: &module, entry_point: Some("check"),
        compilation_options: Default::default(), cache: None,
    });
    let buffer = |size, usage| d.create_buffer(&wgpu::BufferDescriptor {
        label: None, size, usage, mapped_at_creation: false,
    });
    let input = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST;
    let lights = buffer(1024 * 64, input);
    let count = buffer(4, input);
    let gpu = RtDynamicLightsGpu::new(d, &lights, &count);
    let result = buffer(1024 * 16, wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC);
    let staging = buffer(result.size(), wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST);
    let scene = d.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None, layout: &pipe.get_bind_group_layout(0),
        entries: &[
            wgpu::BindGroupEntry { binding: 16, resource: gpu.merged_lights.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 17, resource: gpu.merged_count.as_entire_binding() },
        ],
    });
    let out = d.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None, layout: &pipe.get_bind_group_layout(1),
        entries: &[wgpu::BindGroupEntry { binding: 0, resource: result.as_entire_binding() }],
    });
    for (n, dx) in [(1016u32, -0.001), (65, 256.001), (65, -256.0), (0, 0.)] {
        let lamp = |i: u32| RtDynamicLight {
            pos: [(i % 32) as f32 * 16. - 256. + dx, 1., (i / 32) as f32 * 16. - 256.],
            range: if i == 0 { 2200. } else { (i % 43 + 1) as f32 },
            ..Default::default()
        };
        let frame: Vec<_> = (0..n).map(lamp).collect();
        let cars: Vec<_> = (264..272).map(|i| RtDynamicLight { kind: 1, ..lamp(i) }).collect();
        if n > 0 { ctx.queue.write_buffer(&lights, 0, bytemuck::cast_slice(&frame)); }
        ctx.queue.write_buffer(&count, 0, bytemuck::bytes_of(&n));
        let mut enc = d.create_command_encoder(&Default::default());
        gpu.encode(&ctx.queue, &mut enc, &cars, None);
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(&pipe);
            pass.set_bind_group(0, &scene, &[]);
            pass.set_bind_group(1, &out, &[]);
            pass.dispatch_workgroups(16, 1, 1);
        }
        enc.copy_buffer_to_buffer(&result, 0, &staging, 0, result.size());
        ctx.queue.submit([enc.finish()]);
        let data = read_mapped(&ctx, &staging).unwrap();
        for &[errors, visits, hits, total] in bytemuck::cast_slice::<u8, [u32; 4]>(&data) {
            assert_eq!(total, n + 8);
            assert_eq!(errors, 0, "count={total} shift={dx}");
            assert!(visits >= hits && visits <= total);
            if n > 0 {
                assert!(hits > 0 && visits < total);
            } else {
                assert_eq!(visits, total);
            }
        }
    }
}
