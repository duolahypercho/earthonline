//! Yes-or-no visibility and shared card lighting against the former queries,
//! over one scene with every kind of candidate the traversal can meet.

use super::{Mesh, Rand, former, tlas_at, wall};
use crate::look::{ShaderFeatures, with_shader_features};
use crate::rt_scene::{
    RT_DYN_BIT, RtScene, RtSceneInit, RtWaterParams, module_source, share_card_lighting, test_context,
};
use crate::{GpuContext, read_mapped};
use wgpu::util::DeviceExt;

pub(super) const RAYS: usize = 4096;

// rt_scene.wgsl's dynamic pool offsets, in words.
const DYN_GEO: usize = 24576;
const DYN_VERT: usize = 40960;
const DYN_IDX: usize = 6594560;

pub(crate) struct Scene {
    pub(crate) ctx: GpuContext,
    pub(crate) scene: RtScene,
    pub(crate) bg: wgpu::BindGroup,
}

/// Six faces, back to front apart in z: an opaque wall, an alpha-tested wall,
/// a non-opaque wall that takes the foliage lace, a foliage proxy with a wall
/// behind it, a grove figure, and a wall that only the leaf-card mask sees.
pub(super) fn scene(ctx: GpuContext, lights: &[[f32; 16]], look_word: f32) -> Scene {
    scene_at(ctx, lights, look_word, false)
}

/// `scene`, with the two moving bodies turned, scaled unevenly and shifted.
pub(super) fn scene_at(ctx: GpuContext, lights: &[[f32; 16]], look_word: f32, moved: bool) -> Scene {
    let look = vec![look_word; crate::look::LOOK_UNIFORM_BYTES / 4];
    scene_lit(ctx, lights, &look, moved)
}

/// `scene_at` under a whole look uniform.
pub(crate) fn scene_lit(ctx: GpuContext, lights: &[[f32; 16]], look_uniform: &[f32], moved: bool) -> Scene {
    scene_by_sea(ctx, lights, look_uniform, moved, true)
}

/// `scene_lit`, with or without the sea.
pub(crate) fn scene_by_sea(ctx: GpuContext, lights: &[[f32; 16]], look_uniform: &[f32], moved: bool, sea: bool) -> Scene {
    scene_of(ctx, lights, look_uniform, moved, sea, 0.)
}

thread_local! { static STATIC_MASK: std::cell::Cell<u8> = const { std::cell::Cell::new(0x7f) }; }

/// Scenes made inside `body` give their walls this instance mask.
pub(crate) fn with_static_mask<R>(mask: u8, body: impl FnOnce() -> R) -> R {
    struct Restore(u8);
    impl Drop for Restore {
        fn drop(&mut self) { STATIC_MASK.with(|s| s.set(self.0)); }
    }
    let _restore = Restore(STATIC_MASK.with(|s| s.replace(mask)));
    body()
}

/// `scene_by_sea` with walls of some metalness.
pub(crate) fn scene_of(ctx: GpuContext, lights: &[[f32; 16]], look_uniform: &[f32], moved: bool, sea: bool, metal: f32) -> Scene {
    editable_light_scene(ctx, lights, look_uniform, moved, sea, metal).0
}

/// Retain the writable source and count already bound to the traced scene.
pub(crate) fn editable_light_scene(
    ctx: GpuContext, lights: &[[f32; 16]], look_uniform: &[f32], moved: bool, sea: bool, metal: f32,
) -> (Scene, wgpu::Buffer, wgpu::Buffer) {
    let (d, q) = (&ctx.device, &ctx.queue);
    let init = |contents: &[u8], usage| d.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: None, contents, usage });
    let storage = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST;

    let statics = [
        wall(-8., -4., 0., 4., -1.),
        wall(-4., 0., 0., 4., 0.),
        wall(0., 4., 0., 4., 1.),
        wall(4., 6., 0., 4., -3.),
    ];
    // Position, packed normal, then UV0 as two halves (0..4 across a wall).
    let mut words = Vec::<u32>::new();
    let mut geos = Vec::<[u32; 4]>::new();
    for (g, verts) in statics.iter().enumerate() {
        let base = (words.len() / 5) as u32;
        let uv = [[0u32, 0], [0x4400, 0], [0x4400, 0x4400], [0, 0], [0x4400, 0x4400], [0, 0x4400]];
        for (v, t) in verts.iter().zip(uv) {
            words.extend(v.map(f32::to_bits));
            words.extend([0, t[0] | (t[1] << 16)]);
        }
        let cutout = if g == 1 { 1 << 31 } else { 0 };
        geos.push([base, 0, u32::from(g == 1), 1 | cutout]);
    }
    let indices: Vec<u32> = (0..6).collect();
    let vertex_buf = init(bytemuck::cast_slice(&words), storage);
    let index_buf = init(bytemuck::cast_slice(&indices), storage);
    let geo_buf = init(bytemuck::cast_slice(&geos), storage);
    // base (cutoff in w), emissive, params, layer, flags, flatten, absorption.
    let material = |layer: i32| -> [u32; 16] {
        let mut m = [0u32; 16];
        for (i, v) in [0.6f32, 0.5, 0.4, 0.5].into_iter().enumerate() {
            m[i] = v.to_bits();
        }
        m[8] = 0.8f32.to_bits();
        m[9] = metal.to_bits();
        m[12] = layer as u32;
        m
    };
    let material_buf = init(bytemuck::cast_slice(&[material(-1), material(0)]), storage);
    let look = init(bytemuck::cast_slice(look_uniform), wgpu::BufferUsages::UNIFORM);

    let foliage = wall(4., 8., 0., 4., 0.);
    let figure = wall(8., 10., 0., 4., -2.);
    let mut dynamic = vec![0u32; DYN_IDX + 64];
    for (slot, (verts, kind, part)) in [(&foliage, 1u32, 2u32), (&figure, 4, 0)].into_iter().enumerate() {
        dynamic[slot * 12 + 4] = slot as u32;
        dynamic[slot * 12 + 5] = kind;
        let first = 6 * slot;
        dynamic[DYN_GEO + slot * 4..DYN_GEO + slot * 4 + 3].copy_from_slice(&[first as u32, first as u32, part]);
        for (i, v) in verts.iter().enumerate() {
            let at = DYN_VERT + (first + i) * 5;
            dynamic[at..at + 3].copy_from_slice(&v.map(f32::to_bits));
            dynamic[DYN_IDX + first + i] = i as u32;
        }
    }
    let dyn_buf = init(bytemuck::cast_slice(&dynamic), storage);

    let mesh = |verts: &[[f32; 3]], opaque, custom, mask| Mesh { verts: verts.to_vec(), opaque, custom, mask };
    let turned = |a: f32, sx: f32, sy: f32, t: [f32; 3]| {
        let (s, c) = a.sin_cos();
        [c * sx, 0., s, t[0], 0., sy, 0., t[1], -s * sx, 0., c, t[2]]
    };
    let moves = [(4usize, turned(0.21, 1.3, 0.8, [-1.1, 0.4, 0.3])), (5, turned(-0.37, 0.7, 1.4, [2.6, -0.3, -0.2]))];
    let still = STATIC_MASK.with(std::cell::Cell::get);
    let acc = tlas_at(&ctx, &[
        mesh(&statics[0], true, 0, still),
        mesh(&statics[1], false, 1, still),
        mesh(&statics[2], false, 2, still),
        mesh(&statics[3], true, 3, still),
        mesh(&foliage, false, RT_DYN_BIT, 0x7f),
        mesh(&figure, false, RT_DYN_BIT | 1, 0x7f),
        mesh(&wall(-12., 12., 0., 4., 3.), true, 0, 0x80),
    ], if moved { &moves } else { &[] });

    // A 4x4 checker alpha on a repeating sampler.
    let texels: Vec<u8> = (0..16).flat_map(|i| [200, 180, 160, if (i + i / 4) % 2 == 0 { 255 } else { 0 }]).collect();
    let albedo = d.create_texture_with_data(
        q,
        &wgpu::TextureDescriptor {
            label: None,
            size: wgpu::Extent3d { width: 4, height: 4, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8UnormSrgb,
            usage: wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        },
        wgpu::util::TextureDataOrder::LayerMajor,
        &texels,
    );
    let albedo = albedo.create_view(&wgpu::TextureViewDescriptor { dimension: Some(wgpu::TextureViewDimension::D2Array), ..Default::default() });
    // Land west of x = 0, sea east of it.
    let shore: Vec<u16> = [-120., -120., 240., 240.]
        .into_iter()
        .flat_map(|m| [eo_water::field::to_half_three(m), 0])
        .collect();
    let shore = d.create_texture_with_data(
        q,
        &wgpu::TextureDescriptor {
            label: None,
            size: wgpu::Extent3d { width: 4, height: 1, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rg16Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        },
        wgpu::util::TextureDataOrder::LayerMajor,
        bytemuck::cast_slice(&shore),
    );
    let shore = shore.create_view(&Default::default());
    let water = RtWaterParams { field: [-20., -20., 40., 40.], sea: [0.5, f32::from(u8::from(sea)), 0., 0.1], lights: [1., 1., 1024., 0.], changes: Default::default(), lamps: [1., 0., 0., 0.], openings_n: [0.; 4], openings: Default::default() };
    let water = init(bytemuck::bytes_of(&water), wgpu::BufferUsages::UNIFORM);
    let lamp_buf = init(bytemuck::cast_slice(lights), storage);
    let count_buf = init(bytemuck::bytes_of(&(lights.len() as u32)), storage);

    let scene = RtScene::new(d, q, RtSceneInit {
        vertex_buf: &vertex_buf, index_buf: &index_buf, material_buf: &material_buf, look_buf: &look,
        kit_albedo_view: None, kit_orm_view: None, kit_normal_view: None, kit_layers: 2,
    });
    let bg = RtScene::make_bg(
        d, &scene.bgl, &look, &acc, &vertex_buf, &index_buf, &geo_buf, &material_buf, &scene.layer_mean_buf,
        scene.interior_bufs.as_ref(), &albedo, scene.kit_finish_views.as_ref(), &scene.albedo_samp,
        &scene.cloud_refl_view, &dyn_buf, &shore, &scene.water_samp, &water, &lamp_buf, &count_buf,
        scene.interior_volumes_buf.as_ref(), scene.surface_cache.as_ref(),
    );
    (Scene { ctx, scene, bg }, lamp_buf, count_buf)
}

/// `[origin, tmin]`, `[direction, tmax]`: random rays, then rays that end or
/// start exactly on a face or on the sea, and one float either side.
fn rays() -> Vec<[f32; 4]> {
    let mut r = Rand(0x2b91_74d3);
    let mut out = Vec::with_capacity(RAYS * 2);
    let near = |t: f32, k: usize| f32::from_bits((t.to_bits() as i64 + (k % 3) as i64 - 1) as u32);
    for i in 0..RAYS {
        let (o, d, tmin, tmax) = if i % 4 == 0 {
            // Head-on from z = 5: the faces are at t = 4..8.
            let x = r.span(-9., 11.);
            let t = [6., 5., 4., 8., 5., 7.][i / 4 % 6];
            let (tmin, tmax) = if i % 8 == 0 { (0.001, near(t, i / 8)) } else { (near(t, i / 8), 20.) };
            ([x, r.span(0.6, 3.9), 5.], [0., 0., -1.], tmin, tmax)
        } else if i % 16 == 1 {
            // Straight down on the sea: t = 3.
            let (tmin, tmax) = if i % 32 == 1 { (0.001, near(3., i / 32)) } else { (near(3., i / 32), 20.) };
            ([r.span(-10., 10.), 3.5, r.span(4., 9.)], [0., -1., 0.], tmin, tmax)
        } else {
            let o = [r.span(-10., 12.), r.span(0.05, 6.), r.span(-6., 6.)];
            let to = glam::Vec3::new(r.span(-9., 11.), r.span(-1., 4.), r.span(-3.5, 3.5));
            let delta = to - glam::Vec3::from(o);
            let d = delta.normalize_or(glam::Vec3::X).to_array();
            let tmin = [0., 1e-5, 0.02, 0.5][i / 4 % 4];
            (o, d, tmin, if i % 3 == 0 { delta.length() * r.span(0.3, 2.) } else { 40. })
        };
        out.push([o[0], o[1], o[2], tmin]);
        out.push([d[0], d[1], d[2], tmax]);
    }
    out
}

pub(super) const IO: &str = r#"
@group(1) @binding(0) var<storage, read> probe_in: array<vec4f>;
@group(1) @binding(1) var<storage, read_write> probe_out: array<vec4u>;
"#;

impl Scene {
    /// Runs `entries` in turn over the rays, each a dispatch of its own, with the
    /// hit records and matrices of the first at bindings 2 and 3, and returns the
    /// output.
    pub(super) fn run_two(&self, source: String, entries: [&str; 2]) -> Vec<[u32; 4]> {
        let d = &self.ctx.device;
        let module = d.create_shader_module(wgpu::ShaderModuleDescriptor { label: None, source: wgpu::ShaderSource::Wgsl(source.into()) });
        let buffer = |binding, read_only| wgpu::BindGroupLayoutEntry {
            binding, visibility: wgpu::ShaderStages::COMPUTE, count: None,
            ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only }, has_dynamic_offset: false, min_binding_size: None },
        };
        let io = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: None, entries: &[buffer(0, true), buffer(1, false), buffer(2, false), buffer(3, false)],
        });
        let layout = d.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: None, bind_group_layouts: &[Some(self.scene.bind_group_layout()), Some(&io)], immediate_size: 0,
        });
        let pipes = entries.map(|entry| d.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some(entry), layout: Some(&layout), module: &module, entry_point: Some(entry),
            compilation_options: Default::default(), cache: None,
        }));
        let input = d.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: None, contents: bytemuck::cast_slice(&rays()), usage: wgpu::BufferUsages::STORAGE,
        });
        let make = |size, usage| d.create_buffer(&wgpu::BufferDescriptor { label: None, size, usage, mapped_at_creation: false });
        let output = make(16 * RAYS as u64, wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC);
        let held = make(crate::rt_waves::RECORD_BYTES * RAYS as u64, wgpu::BufferUsages::STORAGE);
        let turned = make(crate::rt_waves::MATRIX_BYTES * RAYS as u64, wgpu::BufferUsages::STORAGE);
        let staging = make(16 * RAYS as u64, wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST);
        let group = d.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None, layout: &io, entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: input.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: output.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: held.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: turned.as_entire_binding() },
            ],
        });
        let mut enc = d.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_bind_group(0, &self.bg, &[]);
            pass.set_bind_group(1, &group, &[]);
            for pipe in &pipes {
                pass.set_pipeline(pipe);
                pass.dispatch_workgroups(RAYS as u32 / 64, 1, 1);
            }
        }
        enc.copy_buffer_to_buffer(&output, 0, &staging, 0, output.size());
        self.ctx.queue.submit([enc.finish()]);
        bytemuck::cast_slice(&read_mapped(&self.ctx, &staging).unwrap()).to_vec()
    }
}

/// Runs `entry` over the rays and returns one `uvec4` per ray.
pub(super) fn run(s: &Scene, source: String, entry: &str) -> Vec<[u32; 4]> {
    let d = &s.ctx.device;
    let module = d.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some(entry), source: wgpu::ShaderSource::Wgsl(source.into()) });
    let buffer = |read_only: bool| wgpu::BindGroupLayoutEntry {
        binding: u32::from(!read_only), visibility: wgpu::ShaderStages::COMPUTE, count: None,
        ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only }, has_dynamic_offset: false, min_binding_size: None },
    };
    let io = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: None, entries: &[buffer(true), buffer(false)] });
    let layout = d.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: None, bind_group_layouts: &[Some(s.scene.bind_group_layout()), Some(&io)], immediate_size: 0,
    });
    let pipe = d.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some(entry), layout: Some(&layout), module: &module, entry_point: Some(entry),
        compilation_options: Default::default(), cache: None,
    });
    let input = d.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: None, contents: bytemuck::cast_slice(&rays()), usage: wgpu::BufferUsages::STORAGE,
    });
    let make = |usage| d.create_buffer(&wgpu::BufferDescriptor { label: None, size: 16 * RAYS as u64, usage, mapped_at_creation: false });
    let output = make(wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC);
    let staging = make(wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST);
    let group = d.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None, layout: &io, entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: input.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 1, resource: output.as_entire_binding() },
        ],
    });
    let mut enc = d.create_command_encoder(&Default::default());
    {
        let mut pass = enc.begin_compute_pass(&Default::default());
        pass.set_pipeline(&pipe);
        pass.set_bind_group(0, &s.bg, &[]);
        pass.set_bind_group(1, &group, &[]);
        pass.dispatch_workgroups(RAYS as u32 / 64, 1, 1);
    }
    enc.copy_buffer_to_buffer(&output, 0, &staging, 0, output.size());
    s.ctx.queue.submit([enc.finish()]);
    bytemuck::cast_slice(&read_mapped(&s.ctx, &staging).unwrap()).to_vec()
}

const BLOCKED_PROBE: &str = r#"
@compute @workgroup_size(64)
fn blocked_probe(@builtin(global_invocation_id) id: vec3u) {
    let o = probe_in[2u * id.x];
    let d = probe_in[2u * id.x + 1u];
    let was = rt_hit_ex(o.xyz, d.xyz, o.w, d.w, false, d.w + 1.).hit;
    let now = rt_blocked(o.xyz, d.xyz, o.w, d.w);
    // Every face accepted, to show some rays pass a rejected candidate.
    var rq: ray_query;
    rayQueryInitialize(&rq, rt_acc, RayDesc(RAY_FLAG_FORCE_OPAQUE, RT_MASK_SCENE, o.w, d.w, o.xyz, d.xyz));
    while (rayQueryProceed(&rq)) {}
    let solid = rayQueryGetCommittedIntersection(&rq).kind == RAY_QUERY_INTERSECTION_TRIANGLE;
    probe_out[id.x] = vec4u(u32(was), u32(now), u32(solid), 0u);
}
"#;

#[test]
fn blocked_query_agrees_with_the_nearest_hit_query() {
    let Some(ctx) = test_context() else { return };
    let variants = [
        ("foliage lace", ShaderFeatures::NONE),
        ("alpha cutouts", ShaderFeatures { trace_authored: true, park_aaa: true, ..ShaderFeatures::NONE }),
        ("photoreal gaps", ShaderFeatures { photoreal: true, ..ShaderFeatures::NONE }),
    ];
    let mut ctx = Some(ctx);
    let mut s: Option<Scene> = None;
    for (name, f) in variants {
        with_shader_features(f, || {
            let made = s.get_or_insert_with(|| scene(ctx.take().unwrap(), &[[0.; 16]], 0.));
            let out = run(made, module_source(&format!("{IO}{BLOCKED_PROBE}")), "blocked_probe");
            let (mut hits, mut passed) = (0, 0);
            for (i, o) in out.iter().enumerate() {
                assert_eq!(o[0], o[1], "{name}: ray {i} {:?}", &rays()[2 * i..2 * i + 2]);
                hits += o[0];
                passed += u32::from(o[2] == 1 && o[0] == 0);
            }
            eprintln!("{name}: {hits} of {RAYS} blocked, {passed} passed a rejected face");
            assert!(hits > 500 && hits < RAYS as u32 - 500);
            assert!(passed > 20, "{name}: no candidate was rejected");
        });
    }
}

const SUN_PROBE: &str = r#"
@compute @workgroup_size(64)
fn sun_probe(@builtin(global_invocation_id) id: vec3u) {
    let o = probe_in[2u * id.x];
    let d = probe_in[2u * id.x + 1u];
    let was = former_sun(o.xyz, d.xyz, d.w);
    let now = rt_sun_visible(o.xyz, d.xyz, d.w);
    probe_out[id.x] = vec4u(bitcast<u32>(was), bitcast<u32>(now), 0u, 0u);
}
"#;

#[test]
fn sun_pre_test_keeps_visibility_bits() {
    let Some(ctx) = test_context() else { return };
    let variants = [
        ("leaf proxies", ShaderFeatures { source_lighting: true, ..ShaderFeatures::NONE }),
        ("leaf proxies and cutouts", ShaderFeatures {
            source_lighting: true, trace_authored: true, park_aaa: true, rt_refine: true, ..ShaderFeatures::NONE
        }),
    ];
    let mut ctx = Some(ctx);
    let mut s: Option<Scene> = None;
    for (name, f) in variants {
        with_shader_features(f, || {
            let made = s.get_or_insert_with(|| scene(ctx.take().unwrap(), &[[0.; 16]], 0.));
            let mut source = module_source(&format!("{IO}{SUN_PROBE}"));
            // The former function is the current one without its pre-test.
            let body = former(&source, "rt_sun_visible", "former_sun", &[]);
            let start = body.find("    // sun:any-hit").expect("pre-test start");
            let end = body.find("    // sun:any-hit-end\n").expect("pre-test end");
            source.push_str(&format!("{}{}", &body[..start], &body[end..]));
            let out = run(made, source, "sun_probe");
            let (mut lit, mut dark, mut partial) = (0, 0, 0);
            for (i, o) in out.iter().enumerate() {
                assert_eq!(o[0], o[1], "{name}: ray {i} {:?}", &rays()[2 * i..2 * i + 2]);
                match f32::from_bits(o[0]) {
                    v if v == 1. => lit += 1,
                    v if v == 0. => dark += 1,
                    _ => partial += 1,
                }
            }
            eprintln!("{name}: {lit} lit, {dark} dark, {partial} through leaves");
            assert!(lit > 500 && dark > 500 && partial > 50);
        });
    }
}

const CARD_PROBE: &str = r#"
const RT_PASS_GI: bool = true;
@compute @workgroup_size(64)
fn card_probe(@builtin(global_invocation_id) id: vec3u) {
    let o = probe_in[2u * id.x];
    let d = probe_in[2u * id.x + 1u];
    var h = rt_hit(o.xyz, d.xyz, o.w, d.w);
    // Hits of every shading class, traced or not.
    let flags = array<u32, 8>(0u, RT_HF_FOLIAGE, RT_HF_STREET, RT_HF_FACADE, RT_F_GLASS, RT_HF_CAR_PAINT,
        RT_HF_NEON_SIGN, RT_HF_PERSON);
    h.flags = flags[id.x % 8u];
    h.metal = select(0., 0.8, (id.x % 5u) == 0u);
    h.rough = 0.4;
    h.emissive = select(vec3f(0.), vec3f(1.5, 1., 0.5), (id.x % 7u) == 0u);
    if (!h.hit) {
        h.t = 1. + f32(id.x % 9u);
        h.n = normalize(vec3f(f32(id.x % 3u) - 1., 1., f32(id.x % 4u) - 2.));
        h.albedo = vec3f(0.5, 0.4, 0.3);
    }
    let closed = rt_hit_light(h, o.xyz, d.xyz, 0., 100., 1.);
    let open = rt_hit_light(h, o.xyz, d.xyz, 1., 100., 1.);
    probe_out[2u * 0u + id.x] = vec4u(u32(any(bitcast<vec3u>(closed) != bitcast<vec3u>(open))),
        u32(any(bitcast<vec3u>(open - closed) != vec3u(0u))), u32(any(closed > vec3f(0.))), u32(h.hit));
}
"#;

/// With radiosity the cards keep only direct light, so the sky share is zero
/// and the second light evaluation can go.
#[test]
fn radiosity_cards_get_the_same_light_with_and_without_sky() {
    let Some(ctx) = test_context() else { return };
    let f = ShaderFeatures {
        rt_gi: true, source_lighting: true, surface_lighting: true, rt_refine: true, dynamic_lighting: true,
        radiance_cache: true, interior_pbr: true, supermarket: true, ..ShaderFeatures::NONE
    };
    // Lamps between the faces: position, candela, colour, range, down, cone, kind.
    let lamps: Vec<[f32; 16]> = (0..12)
        .map(|i| {
            let x = -9. + 1.8 * i as f32;
            [x, 3., 2., 40., 1., 0.8, 0.6, 9., 0., -1., 0., -1., 0.5, f32::from_bits(0), 0.2, 0.]
        })
        .collect();
    with_shader_features(f, || {
        let s = scene(ctx, &lamps, 0.5);
        let full = module_source(&format!("{IO}{CARD_PROBE}"));
        let direct = crate::rt_gi::lumen::scene::radiosity::direct(full.clone());
        assert_ne!(direct, full, "the radiosity lines did not apply");
        // Without radiosity the sky must show, or the inputs prove nothing.
        let sky = run(&s, full, "card_probe").iter().filter(|o| o[0] == 1).count();
        let out = run(&s, direct.clone(), "card_probe");
        let lit = out.iter().filter(|o| o[2] == 1).count();
        for (i, o) in out.iter().enumerate() {
            assert_eq!((o[0], o[1]), (0, 0), "ray {i}: the sky changed a radiosity card");
        }
        eprintln!("cards: sky shows in {sky} without radiosity, {lit} lit with it");
        assert!(sky > 1000 && lit > 1000);

        // The capture pass is rewritten only for that scene.
        let pass = crate::look::sf_select(crate::wgsl!("../../lumen/scene_capture.wgsl"));
        assert_eq!(share_card_lighting(pass.clone(), &full_scene(false)), pass);
        let shared = share_card_lighting(pass.clone(), &full_scene(true));
        assert_eq!(shared.matches("lc_lighting(h,o,d,1.)").count(), 0);
        assert!(shared.contains("value.sky = base - base;"));
    });
}

fn full_scene(radiosity: bool) -> String {
    let scene = crate::rt_scene::selected_scene();
    if radiosity { crate::rt_gi::lumen::scene::radiosity::direct(scene) } else { scene }
}
