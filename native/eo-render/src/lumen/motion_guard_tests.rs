//! `--radiance-motion-moving-only`: the verdict over moving instances alone is
//! the whole trace's, no ray asks for the moving bit alone, and the switch is
//! off until named.
use super::*;
use crate::look::{self, ShaderFeatures};
use crate::rt_scene::exact_tests::visibility::{Scene, scene_of};
use std::path::Path;
use wgpu::util::DeviceExt;

/// Every ray query of the engine's shaders asks for a mask with a bit other
/// than `MOVING`, so taking that bit from the statics changes no other hit.
#[test]
fn radiance_motion_no_query_asks_for_the_moving_bit_alone() {
    fn walk(dir: &Path, out: &mut Vec<(String, String)>) {
        for entry in std::fs::read_dir(dir).unwrap() {
            let path = entry.unwrap().path();
            if path.is_dir() {
                walk(&path, out);
            } else if path.extension().is_some_and(|e| e == "wgsl" || e == "rs") {
                out.push((path.display().to_string(), std::fs::read_to_string(&path).unwrap()));
            }
        }
    }
    let mut files = vec![];
    walk(&Path::new(env!("CARGO_MANIFEST_DIR")).join("src"), &mut files);
    let mut queries = 0;
    for (path, text) in &files {
        if path.ends_with("motion_guard.rs") || path.ends_with("motion_guard_tests.rs") { continue; }
        for (at, _) in text.match_indices("RayDesc(") {
            let mask = text[at + "RayDesc(".len()..].split(',').nth(1).unwrap_or("").trim();
            // Source tests quote the call without its arguments.
            if mask.is_empty() || mask.contains('"') { continue; }
            queries += 1;
            assert!(["RT_MASK_SCENE", "RT_MASK_SCENE | RT_MASK_LEAF_CARDS", "RT_MASK_LEAF_CARDS", "0xff", "0xFFu", "0xffu", "mask"]
                .contains(&mask), "{path}: a query with mask `{mask}`");
        }
    }
    assert!(queries > 20, "{queries} queries found");
    for mask in [0x7fu8, 0x80, 0xff] {
        assert!(mask & static_mask(true) != 0 && (mask & static_mask(true) != 0) == (mask & static_mask(false) != 0));
    }
    // The moving instances keep the bit; the leaf cards never had it.
    assert_eq!(static_mask(true) & MOVING, 0);
    assert!(crate::rt_scene::RT_MASK_SCENE as u8 & MOVING != 0);
    assert_eq!(crate::rt_scene::RT_MASK_LEAF_CARDS as u8 & MOVING, 0);
}

/// Play's features: glass through rays, physical materials, settled reflections.
fn features() -> ShaderFeatures {
    ShaderFeatures { glass_rt: true, physical_materials: true, stable_reflections: true,
        ..crate::rt_gi::lumen::speed::gpu::waves::play_features() }
}

fn native_as<R>(features: ShaderFeatures, body: impl FnOnce(&str) -> R) -> R {
    look::with_shader_features(features, || crate::radiance_cache::with_lumen_radiance_cache(true, || {
        body(&crate::radiance_cache::shader_source())
    }))
}

fn native<R>(body: impl FnOnce(&str) -> R) -> R {
    native_as(features(), body)
}

#[test]
fn radiance_motion_guard_source_validates_and_is_off_until_named() {
    use wgpu::naga;
    assert!(!crate::rt_gi::lumen::speed::Experiment::motion_guard().build() || crate::lab::enabled());
    assert_eq!(static_mask(false), 0xff);
    let plain = ShaderFeatures { rt_gi: true, radiance_cache: true, surface_lighting: true, ..ShaderFeatures::NONE };
    for set in [plain, features(), ShaderFeatures { glass_detail: true, ..features() }] {
        native_as(set, |text| {
            let (query, _) = traced(text).expect("the guard's trace");
            let moved = source(text);
            assert!(traced(&moved).is_none() && moved.contains("lrc_guard_seen(origin,lrc_ray(i),old,reach)"));
            assert!(moved.contains(&format!("var h = {query}(origin, d, 0., reach, false, reach + 1.);")));
            let module = naga::front::wgsl::parse_str(&moved).unwrap_or_else(|e| panic!("{}", e.emit_to_string(&moved)));
            naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
                .validate(&module).unwrap_or_else(|e| panic!("{e:?}"));
            assert!(module.entry_points.iter().any(|e| e.name == "lrc_revalidate"));
            // A text it does not know stays as it is.
            let unknown = text.replace("let h=rt_", "let other=rt_");
            assert!(source(&unknown) == unknown);
        });
    }
}

/// Probes on a grid through the test's walls, 64 directions each.
const PROBES: u32 = 16 * 4 * 6;

/// Both verdicts for every direction, with the guard's own functions: `rows`
/// holds what the frame before stored (depth, whether its hit moved), and takes
/// the whole trace's verdict (z) and the moving instances' (w).
fn kernels(text: &str) -> String {
    let moved = source(text);
    let (_, whole) = traced(text).expect("the guard's trace");
    format!("{moved}
@group(2) @binding(41) var<storage, read_write> lg_rows: array<vec4f>;
fn lg_origin(p: u32) -> vec3f {{
    return vec3f(-9.3 + 1.31 * f32(p % 16u), .37 + .93 * f32((p / 16u) % 4u), -3.7 + 1.73 * f32(p / 64u));
}}
fn lg_whole(origin: vec3f, i: u32, old: f32, reach: f32) -> LrcSeen {{
{whole}    return LrcSeen(h.hit, h.lrc_dynamic, now);
}}
@compute @workgroup_size(64)
fn lg_store(@builtin(global_invocation_id) id: vec3u) {{
    if (id.x >= arrayLength(&lg_rows)) {{ return; }}
    let i = id.x % 64u;
    rt_query_mask = 127u;
    let h = rt_hit_ex(lg_origin(id.x / 64u), lrc_ray(i), 0., 760., false, 761.);
    // As the trace's blend codes it: a back face is negative.
    let back = h.hit && (h.flags & RT_HF_BACKFACE) != 0u;
    let t = select(h.t, max(h.t, 1e-4), back);
    let depth = select(65504., unpack2x16float(pack2x16float(vec2f(t, 0.))).x, h.hit);
    lg_rows[id.x] = vec4f(select(depth, -depth, back), f32(h.hit && h.lrc_dynamic), 0., 0.);
}}
@compute @workgroup_size(64)
fn lg_decide(@builtin(global_invocation_id) id: vec3u) {{
    if (id.x >= arrayLength(&lg_rows)) {{ return; }}
    let i = id.x % 64u;
    let origin = lg_origin(id.x / 64u);
    let old = lg_rows[id.x].x;
    let moving = lg_rows[id.x].y > .5;
    let a = lg_whole(origin, i, old, 760.);
    let b = lrc_guard_seen(origin, lrc_ray(i), old, 760.);
    lg_rows[id.x].z = f32(moving || a.lrc_dynamic || a.now != abs(old));
    lg_rows[id.x].w = f32(moving || b.lrc_dynamic || b.now != abs(old));
}}
")
}

/// The walls with their two moving bodies here or there, the statics without
/// the moving bit.
fn world(moved: bool) -> Option<Scene> {
    let vp = crate::camera::Camera::new(glam::Vec3::new(1., 2., 4.), 0., 0., 1.6).view_proj_rel();
    let ctx = crate::rt_scene::test_context()?;
    let uniform = crate::rt_gi::lumen::speed::gpu::waves::look_uniform(vp);
    Some(crate::rt_scene::exact_tests::visibility::with_static_mask(0x7f & static_mask(true), || {
        scene_of(ctx, &[[0.; 16]], &uniform, moved, true, 0.)
    }))
}

#[test]
#[ignore = "requires a hardware ray-query adapter"]
fn radiance_motion_guard_over_moving_instances_gives_the_whole_verdicts_gpu() {
    native(|text| {
        let (Some(here), Some(there)) = (world(false), world(true)) else {
            eprintln!("SKIP: no ray-query adapter");
            return;
        };
        let code = kernels(text);
        // What a frame stored in one world, judged in another: the bodies arrive,
        // leave, and stay.
        let (mut stale, mut kept, mut left) = (0, 0, 0);
        for (name, stored, judged) in [("arrive", &here, &there), ("leave", &there, &here), ("stay", &here, &here),
            ("stay away", &there, &there)] {
            let rows = verdicts(&code, stored, judged);
            for (i, row) in rows.iter().enumerate() {
                assert_eq!(row[2], row[3], "{name}: probe {} direction {}: stored {} moving {}", i / 64, i % 64, row[0], row[1]);
                if row[2] > 0.5 { stale += 1; } else { kept += 1; }
                if row[1] > 0.5 { left += 1; }
            }
            eprintln!("radiance motion guard {name}: {} of {} directions revoke their probe",
                rows.iter().filter(|r| r[2] > 0.5).count(), rows.len());
        }
        assert!(stale > 0 && kept > 0 && left > 0, "{stale} {kept} {left}");
    });
}

/// `lg_store` over one world, then `lg_decide` over another.
fn verdicts(code: &str, stored: &Scene, judged: &Scene) -> Vec<[f32; 4]> {
    let run = |scene: &Scene, entry: &str, input: Vec<[f32; 4]>| {
        let d = &scene.ctx.device;
        let size = input.len() as u64 * 16;
        let rows = d.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: None, contents: bytemuck::cast_slice(&input),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        });
        let read = d.create_buffer(&wgpu::BufferDescriptor {
            label: None, size, mapped_at_creation: false,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        });
        let empty = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: None, entries: &[] });
        let own = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: None,
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 41,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: false },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });
        let layout = d.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: None,
            bind_group_layouts: &[Some(scene.scene.bind_group_layout()), Some(&empty), Some(&own)],
            immediate_size: 0,
        });
        let module = d.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: None, source: wgpu::ShaderSource::Wgsl(code.into()),
        });
        let pipeline = d.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: None, layout: Some(&layout), module: &module, entry_point: Some(entry),
            compilation_options: Default::default(), cache: None,
        });
        let nothing = d.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout: &empty, entries: &[] });
        let group = d.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None, layout: &own,
            entries: &[wgpu::BindGroupEntry { binding: 41, resource: rows.as_entire_binding() }],
        });
        let mut enc = d.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &scene.bg, &[]);
            pass.set_bind_group(1, &nothing, &[]);
            pass.set_bind_group(2, &group, &[]);
            pass.dispatch_workgroups(PROBES, 1, 1);
        }
        enc.copy_buffer_to_buffer(&rows, 0, &read, 0, size);
        scene.ctx.queue.submit([enc.finish()]);
        bytemuck::pod_collect_to_vec::<u8, [f32; 4]>(&crate::read_mapped(&scene.ctx, &read).unwrap())
    };
    let first = run(stored, "lg_store", vec![[0.; 4]; PROBES as usize * 64]);
    run(judged, "lg_decide", first)
}
