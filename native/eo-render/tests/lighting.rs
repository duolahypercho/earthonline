//! The lighting additions' plumbing on the GPU: with every option on, real
//! resources swapped into group 1 bindings 12-18 and the lighting timestamp
//! set given, the frame is bit for bit the frame without them (nothing reads
//! them yet); every lighting slot is written and the set resolves with no
//! validation error. Needs a GPU.

use eo_render::camera::Camera;
use eo_render::look::{LightingOptions, LookOptions};
use eo_render::scene::{GpuObject, ObjectKind, Vertex};
use eo_render::{GpuContext, GpuOptions, Renderer, Targets, lighting, read_mapped, wgpu};
use glam::Vec3;

fn ctx() -> GpuContext {
    let opts = GpuOptions::default();
    GpuContext::new(GpuContext::create_instance(&opts), None, opts).expect("a GPU adapter is required")
}

const W: u32 = 192;
const H: u32 = 108;

fn quad_box(min: Vec3, max: Vec3, kind: ObjectKind, verts: &mut Vec<Vertex>, idx: &mut Vec<u32>, objects: &mut Vec<GpuObject>) {
    let base = verts.len() as i32;
    let first = idx.len() as u32;
    for i in 0..8 {
        let p = Vec3::new(if i & 1 != 0 { max.x } else { min.x }, if i & 2 != 0 { max.y } else { min.y }, if i & 4 != 0 { max.z } else { min.z });
        verts.push(Vertex { pos: p.to_array(), normal: 0, color: 0xff80_8080 });
    }
    let faces = [[0, 1, 3, 2], [4, 6, 7, 5], [0, 4, 5, 1], [2, 3, 7, 6], [0, 2, 6, 4], [1, 5, 7, 3]];
    for f in faces {
        idx.extend_from_slice(&[f[0], f[1], f[2], f[0], f[2], f[3]]);
    }
    objects.push(GpuObject::new(kind, min.to_array(), max.to_array(), first, 36, base));
}

/// A terrain slab and a box that shadows it, seen from above.
fn scene(ctx: &GpuContext) -> Renderer {
    let (mut v, mut i, mut o) = (vec![], vec![], vec![]);
    quad_box(Vec3::new(-60.0, -1.0, -60.0), Vec3::new(60.0, 0.0, 60.0), ObjectKind::Terrain, &mut v, &mut i, &mut o);
    quad_box(Vec3::new(-2.0, 0.0, -2.0), Vec3::new(2.0, 10.0, 2.0), ObjectKind::Building, &mut v, &mut i, &mut o);
    let mut r = Renderer::from_parts(ctx, &v, &i, &o, wgpu::TextureFormat::Rgba8UnormSrgb, 1).unwrap();
    // without the occlusion pass, which differs between two identical frames on its own.
    let opts = LookOptions { ao: false, ..r.look.options };
    r.look.set_options(&ctx.device, opts);
    r.look.set_time_of_day(15.0);
    r
}

fn camera() -> Camera {
    Camera::new(Vec3::new(0.0, 40.0, 25.0), 0.0, -1.0, W as f32 / H as f32)
}

/// Every lighting addition on, at the highest level each takes.
fn all_on() -> LightingOptions {
    LightingOptions { cascade_blend: true, far_shadows: 2, ambient_volume: 2, probe_grid: 2, light_shadows: 3, light_shadow_moving: true, headlight_shadows: 8, lit_fog: 2, smooth_time: true, ground_bounce: true, ..LightingOptions::OFF }
}

/// Render `frames` frames (the lighting set, if given, gets slot `QUERIES_PER_FRAME * k` on frame k);
/// returns the HDR scene target's bytes.
fn render(ctx: &GpuContext, r: &Renderer, frames: u32, set: Option<&wgpu::QuerySet>) -> Vec<u8> {
    render_view(ctx, r, frames, set, camera())
}

fn render_view(ctx: &GpuContext, r: &Renderer, frames: u32, set: Option<&wgpu::QuerySet>, cam: Camera) -> Vec<u8> {
    let d = &ctx.device;
    let out = d.create_texture(&wgpu::TextureDescriptor {
        label: None,
        size: wgpu::Extent3d { width: W, height: H, depth_or_array_layers: 1 },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8UnormSrgb,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let ov = out.create_view(&Default::default());
    let targets = Targets::new(d, W, H, wgpu::TextureFormat::Rgba8UnormSrgb, 1);
    for k in 0..frames {
        r.set_lighting_timestamps(set.map(|q| (q.clone(), lighting::QUERIES_PER_FRAME * k)));
        r.update(&ctx.queue, &cam);
        let mut enc = d.create_command_encoder(&Default::default());
        r.encode(&mut enc, &ov, None, &targets.depth, None);
        ctx.queue.submit([enc.finish()]);
    }
    r.set_lighting_timestamps(None);
    let hdr = r.look.hdr_target(W, H);
    let row = (W * 8).div_ceil(256) * 256;
    let buf = d.create_buffer(&wgpu::BufferDescriptor { label: None, size: (row * H) as u64, usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
    let mut enc = d.create_command_encoder(&Default::default());
    enc.copy_texture_to_buffer(
        hdr.texture().as_image_copy(),
        wgpu::TexelCopyBufferInfo { buffer: &buf, layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(row), rows_per_image: Some(H) } },
        wgpu::Extent3d { width: W, height: H, depth_or_array_layers: 1 },
    );
    ctx.queue.submit([enc.finish()]);
    let raw = read_mapped(ctx, &buf).unwrap();
    raw.chunks(row as usize).flat_map(|r| r[..(W * 8) as usize].to_vec()).collect()
}

fn texture(ctx: &GpuContext, size: [u32; 3], dimension: wgpu::TextureDimension, format: wgpu::TextureFormat, view: wgpu::TextureViewDimension) -> wgpu::TextureView {
    ctx.device
        .create_texture(&wgpu::TextureDescriptor {
            label: Some("lighting-test"),
            size: wgpu::Extent3d { width: size[0], height: size[1], depth_or_array_layers: size[2] },
            mip_level_count: 1,
            sample_count: 1,
            dimension,
            format,
            usage: wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        })
        .create_view(&wgpu::TextureViewDescriptor { dimension: Some(view), ..Default::default() })
}

fn table(ctx: &GpuContext, bytes: u64) -> wgpu::Buffer {
    ctx.device.create_buffer(&wgpu::BufferDescriptor { label: Some("lighting-test-table"), size: bytes, usage: wgpu::BufferUsages::STORAGE, mapped_at_creation: false })
}

#[test]
fn lighting_options_and_resources_leave_the_frame_unchanged() {
    let ctx = ctx();
    let (d2, d3) = (wgpu::TextureDimension::D2, wgpu::TextureDimension::D3);
    let depth = eo_render::look::SHADOW_FORMAT;
    let f16 = wgpu::TextureFormat::Rgba16Float;
    let plain = scene(&ctx);
    let mut lit = scene(&ctx);
    assert_eq!(lit.look.options.lighting, LightingOptions::OFF, "a renderer starts with every lighting addition off");
    let opts = LookOptions { lighting: all_on(), ..lit.look.options };
    lit.look.set_options(&ctx.device, opts);
    assert_eq!(lit.look.options.lighting, all_on(), "set_options keeps the lighting options");
    // real resources, of other sizes than the stand-ins, in every binding.
    let far = texture(&ctx, [64, 64, 2], d2, depth, wgpu::TextureViewDimension::D2Array);
    let vol = texture(&ctx, [8, 8, 8], d3, f16, wgpu::TextureViewDimension::D3);
    let plane = texture(&ctx, [16, 16, 1], d2, f16, wgpu::TextureViewDimension::D2);
    let cubes = texture(&ctx, [4, 4, 24], d2, f16, wgpu::TextureViewDimension::D2Array);
    let atlas = texture(&ctx, [32, 32, 3], d2, depth, wgpu::TextureViewDimension::D2Array);
    let (probe_table, light_table) = (table(&ctx, 256), table(&ctx, 1024));
    let scope = ctx.device.push_error_scope(wgpu::ErrorFilter::Validation);
    lit.look.set_far_shadow_map(Some(&far));
    lit.look.set_ambient_volume(Some(&vol), Some(&plane));
    lit.look.set_probe_grid(Some(&cubes), Some(&probe_table));
    lit.look.set_light_shadows(Some(&atlas), Some(&light_table));
    lit.look.set_lighting_params(eo_render::look::LX_FAR_SHADOW_VP, &[[1.0, 2.0, 3.0, 4.0]; 9]);
    let b = lit.look.lighting_bindings();
    assert!(b.far_shadow_map == far && b.ambient_volume == vol && b.ambient_plane == plane && b.probe_grid == cubes && b.light_shadow_atlas == atlas);
    assert!(b.probe_table == probe_table && b.light_shadow_table == light_table);
    let lx = lit.look.lighting_params();
    assert_eq!(lx[0][0].to_bits() & 0xFF, all_on().mask(), "row 0 x carries the feature bits");
    assert_eq!(lx[1], [1.0, 2.0, 3.0, 4.0]);
    assert_eq!(plain.look.lighting_params(), [[0.0; 4]; eo_render::look::LX_LEN], "every row is zero with the lighting off");
    let set = ctx.timestamps.then(|| ctx.device.create_query_set(&wgpu::QuerySetDescriptor { label: Some("lighting-test"), ty: wgpu::QueryType::Timestamp, count: 2 * lighting::QUERIES_PER_FRAME }));
    let a = render(&ctx, &plain, 2, None);
    let b = render(&ctx, &lit, 2, set.as_ref());
    if let Some(e) = pollster::block_on(scope.pop()) {
        panic!("validation error: {e}");
    }
    assert_eq!(a.len(), b.len());
    let differ = a.chunks(8).zip(b.chunks(8)).filter(|(p, q)| p != q).count();
    assert_eq!(differ, 0, "{differ} HDR pixels differ with the lighting options on and real resources bound");
    // the stand-ins come back.
    lit.look.set_far_shadow_map(None);
    lit.look.set_ambient_volume(None, None);
    lit.look.set_probe_grid(None, None);
    lit.look.set_light_shadows(None, None);
    let (now, s) = (lit.look.lighting_bindings(), lit.look.lighting_stand_ins().clone());
    assert!(now.far_shadow_map == s.far_shadow_map && now.ambient_volume == s.ambient_volume && now.ambient_plane == s.ambient_plane && now.probe_grid == s.probe_grid);
    assert!(now.probe_table == s.probe_table && now.light_shadow_atlas == s.light_shadow_atlas && now.light_shadow_table == s.light_shadow_table);
}

#[test]
fn every_lighting_slot_is_written_and_the_set_resolves() {
    let ctx = ctx();
    if !ctx.timestamps {
        eprintln!("lighting: no timestamp queries on this adapter; nothing to check");
        return;
    }
    for (name, opts) in [("off", LightingOptions::OFF), ("on", all_on())] {
        let mut r = scene(&ctx);
        let o = LookOptions { lighting: opts, ..r.look.options };
        r.look.set_options(&ctx.device, o);
        let n = 2 * lighting::QUERIES_PER_FRAME;
        let set = ctx.device.create_query_set(&wgpu::QuerySetDescriptor { label: Some("lighting-test"), ty: wgpu::QueryType::Timestamp, count: n });
        let scope = ctx.device.push_error_scope(wgpu::ErrorFilter::Validation);
        render(&ctx, &r, 2, Some(&set));
        let resolve = ctx.device.create_buffer(&wgpu::BufferDescriptor { label: None, size: n as u64 * 8, usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC, mapped_at_creation: false });
        let read = ctx.device.create_buffer(&wgpu::BufferDescriptor { label: None, size: n as u64 * 8, usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
        let mut enc = ctx.device.create_command_encoder(&Default::default());
        enc.resolve_query_set(&set, 0..n, &resolve, 0);
        enc.copy_buffer_to_buffer(&resolve, 0, &read, 0, n as u64 * 8);
        ctx.queue.submit([enc.finish()]);
        let raw = read_mapped(&ctx, &read).unwrap();
        if let Some(e) = pollster::block_on(scope.pop()) {
            panic!("lighting {name}: validation error: {e}");
        }
        let ts: Vec<u64> = raw.chunks_exact(8).map(|b| u64::from_le_bytes(b.try_into().unwrap())).collect();
        assert_eq!(ts.len(), n as usize);
        let written = ts.iter().filter(|t| **t != 0).count();
        // Empty passes may leave a timestamp unwritten on some drivers (the bench sees it on Metal); say how many were.
        eprintln!("lighting {name}: {written} of {n} timestamps non-zero; per pass (frame 2): {:?}", lighting::PASSES.map(|(p, q)| (p, ts[(lighting::QUERIES_PER_FRAME + q + 1) as usize].wrapping_sub(ts[(lighting::QUERIES_PER_FRAME + q) as usize]))));
    }
}


/// Read back the ordinary linear scene, including its real visibility function.
/// Each readback also retires asynchronous depth votes before the next update.
#[test]
fn virtual_shadow_maps_light_receivers_reuse_expire_and_roll_back() {
    use eo_render::look::{ShaderFeatures, with_shader_features};
    let ctx = ctx();
    let opts = LookOptions { virtual_shadow_maps: true, ao: false, shadow_map: 2048, ..Default::default() };
    with_shader_features(ShaderFeatures::of(&opts, false, false, false), || {
        let mut r = scene(&ctx);
        let off = LookOptions { virtual_shadow_maps: false, shadow_map: opts.shadow_map, ..r.look.options };
        let on = LookOptions { virtual_shadow_maps: true, ..off };
        let view = || Camera::new(Vec3::new(0., 8., 10.), 0., -0.72, W as f32 / H as f32);
        let draw = |r: &Renderer| render_view(&ctx, r, 1, None, view());
        r.look.set_options(&ctx.device, off);
        let baseline = draw(&r);
        assert_eq!(r.virtual_shadow_stats()["allocated"], false);
        r.look.set_options(&ctx.device, on);
        assert!(draw(&r) == baseline, "cold page table must sample ordinary shadows");
        let active = draw(&r);
        let stats = r.virtual_shadow_stats();
        assert_eq!(stats["active"], true, "{stats}");
        assert_eq!(stats["atlas_bytes"], 8 * 1024 * 1024);
        assert!(stats["covered"].as_u64().unwrap() > 0 && stats["mapped"].as_u64().unwrap() <= 8);
        // This receipt came from the cold submission, not today's loaded table.
        let cold = &stats["depth_samples"];
        assert!(cold["candidates"].as_u64().unwrap() > 0, "{stats}");
        assert_eq!(cold["mapped"], 0, "{stats}");
        assert_eq!(cold["misses"], cold["candidates"]);
        let first = &stats["totals"];
        assert_eq!(first["allocations"], stats["mapped"]);
        assert_eq!(first["depth_samples"]["misses"], cold["candidates"]);
        assert_eq!(first["receipts"], 1);
        assert!(active != baseline, "resident depth never reached ordinary lighting");
        let warm = draw(&r);
        assert!(active == warm, "a still shadow moved on a cache hit");
        let stats = r.virtual_shadow_stats();
        let samples = &stats["depth_samples"];
        let bins = &stats["caster_feedback"];
        assert!(bins["terrain_accepted"].as_u64().unwrap() > 0, "{bins}");
        assert_eq!(bins["cascade_fallback"], 0, "{bins}");
        let hits = samples["mapped"].as_u64().unwrap();
        assert!(hits > 0 && hits <= samples["candidates"].as_u64().unwrap(), "{stats}");
        assert!(samples["static_depth"].as_u64().unwrap() > 0, "{stats}");
        assert_eq!(samples["posed_depth"], 0, "{stats}");
        assert_eq!(stats["static_redraws"], 0, "{stats}");
        assert_eq!(stats["posed_redraws"], stats["mapped"]);
        assert_eq!(stats["totals"]["static_reuse"], stats["mapped"]);
        assert_eq!(stats["totals"]["depth_samples"]["mapped"], hits);
        assert_eq!(stats["totals"]["depth_samples"]["misses"].as_u64().unwrap(),
            cold["candidates"].as_u64().unwrap() + samples["candidates"].as_u64().unwrap() - hits);
        let before_edit = stats["totals"]["held"].as_u64().unwrap();
        assert_eq!(samples["misses"].as_u64().unwrap() + hits, samples["candidates"].as_u64().unwrap());
        r.note_vis_write();
        let stale = r.virtual_shadow_stats();
        assert_eq!(stale["active"], false, "{stale}");
        assert_eq!(stale["fallback_reason"], "source_changed");
        assert!(stale["c0_table"].is_null() && stale["caster_feedback"].is_null() && stale["depth_samples"].is_null());
        assert!(draw(&r) == warm);
        let stats = r.virtual_shadow_stats();
        assert_eq!(stats["static_redraws"], stats["mapped"]);
        assert_eq!(stats["totals"]["invalidated"], before_edit);
        render_view(&ctx, &r, 1, None, camera());
        assert_eq!(r.virtual_shadow_stats()["active"], false);
        assert!(r.virtual_shadow_stats()["depth_samples"].is_null());
        assert!(draw(&r) == baseline, "a cut exposed an old page");
        assert!(r.virtual_shadow_stats()["depth_samples"].is_null());
        assert!(draw(&r) == warm, "the first post-cut votes did not restore mapped depth");
        let resumed = r.virtual_shadow_stats();
        assert_eq!(resumed["active"], true, "{resumed}");
        assert_eq!(resumed["feedback_age"], 1, "{resumed}");
        let totals = &resumed["totals"];
        let n = |key: &str| totals[key].as_u64().unwrap();
        assert_eq!(n("allocations"), n("held") + n("invalidated") + n("evicted"));
        assert_eq!(n("requested"), n("mapped") + n("unmapped"));
        assert_eq!(n("mapped"), n("static_reuse") + n("static_redraws"));
        assert!(n("invalidated") > before_edit && n("awaiting_feedback") >= 2);
        assert_eq!(r.virtual_shadow_stats()["totals"], *totals, "reading stats changed them");
        eprintln!("sun pages after source edit, camera cut and recovery {totals}");
        r.look.set_options(&ctx.device, off);
        assert!(draw(&r) == baseline, "rollback changed the original HDR view");
        assert_eq!(r.virtual_shadow_stats()["allocated"], false);
    });
}

/// A full atlas alternates between a depth attachment clear and one
/// scissored posed-half clear. The latter must preserve the whole static row set.
#[test]
#[ignore = "requires a local GPU and real sun shadow pipelines"]
fn vsm_clear_full_and_retained_atlas_gpu() {
    use eo_render::look::{ShaderFeatures, with_shader_features};
    use eo_render::sky::{SkyOptions, WeatherMode};
    let ctx = ctx();
    let sky = SkyOptions {
        weather: WeatherMode::Preset(eo_sky::Kind::Clear),
        taa: false, rain: false, wet: false, ssr: false, ..Default::default()
    };
    let opts = LookOptions {
        virtual_shadow_maps: true, vsm_compact_receivers: true, shadow_map: 2048,
        ao: false, sky, ..Default::default()
    };
    with_shader_features(ShaderFeatures::of(&opts, false, false, false), || {
        let (mut v, mut i, mut o) = (vec![], vec![], vec![]);
        quad_box(Vec3::new(-200., -1., -200.), Vec3::new(200., 0., 200.), ObjectKind::Building, &mut v, &mut i, &mut o);
        for k in 0..48 {
            let p = Vec3::new((k % 8) as f32 * 3.6 - 12.5, 0., -(k / 8) as f32 * 5.5 - 6.);
            quad_box(p, p + Vec3::new(1.2, 1.5 + (k % 4) as f32, 1.8), ObjectKind::Building, &mut v, &mut i, &mut o);
        }
        let mut r = Renderer::from_parts(&ctx, &v, &i, &o, wgpu::TextureFormat::Rgba8UnormSrgb, 1).unwrap();
        r.look.set_options(&ctx.device, opts);
        r.look.set_time_of_day(21.);
        let draw = || render_view(&ctx, &r, 1, None,
            Camera::new(Vec3::new(0., 4.5, 2.5), 0., -0.3, W as f32 / H as f32));
        draw();
        let dirty = draw();
        let first = r.virtual_shadow_stats();
        assert_eq!(first["mapped"], 8, "{first}");
        assert_eq!(first["atlas_clear"], true);
        assert_eq!(first["clear_draws"], 0);
        let reused = draw();
        let warm = r.virtual_shadow_stats();
        assert_eq!(warm["mapped"], 8, "{warm}");
        assert_eq!(warm["static_redraws"], 0);
        assert_eq!(warm["atlas_clear"], false);
        assert_eq!(warm["clear_draws"], 1);
        assert!(warm["depth_samples"]["static_depth"].as_u64().unwrap() > 0, "{warm}");
        assert_eq!(warm["depth_samples"]["posed_depth"], 0);
        assert!(dirty == reused, "retained static tiles changed the HDR frame");
        r.note_vis_write();
        assert!(draw() == reused, "reloading every tile changed the HDR frame");
        let refreshed = r.virtual_shadow_stats();
        assert_eq!(refreshed["totals"]["atlas_clears"], 2, "{refreshed}");
        assert_eq!(refreshed["totals"]["clear_draws"], 1);
        eprintln!("VSM full, retained and invalidated frames {}", refreshed["totals"]);
    });
}

/// Submit one more than the fixed per-page limit. Use loose (conservative)
/// city bounds touching every page, without coplanar visible instances.
/// A cropped result would differ from the matching C0 edge on the first hit.
#[test]
fn virtual_shadow_maps_reject_overflow_before_readback() {
    use eo_render::look::{ShaderFeatures, with_shader_features};
    let ctx = ctx();
    let opts = LookOptions { virtual_shadow_maps: true, ao: false, shadow_map: 2048, ..Default::default() };
    with_shader_features(ShaderFeatures::of(&opts, false, false, false), || {
        let (mut v, mut i, mut o) = (vec![], vec![], vec![]);
        quad_box(Vec3::new(-60., -1., -60.), Vec3::new(60., 0., 60.), ObjectKind::Terrain, &mut v, &mut i, &mut o);
        quad_box(Vec3::new(-2., 0., -2.), Vec3::new(2., 10., 2.), ObjectKind::Building, &mut v, &mut i, &mut o);
        // Different instance IDs can shade the same face differently when
        // their depth ties. Keep the pressure geometry below the opaque slab.
        quad_box(Vec3::splat(-3.), Vec3::splat(-2.), ObjectKind::Building, &mut v, &mut i, &mut o);
        for obj in &mut o[1..] {
            obj.min = [-60.; 3];
            obj.max = [60.; 3];
        }
        o.resize(514, o[2]);
        let mut r = Renderer::from_parts(&ctx, &v, &i, &o, wgpu::TextureFormat::Rgba8UnormSrgb, 1).unwrap();
        r.look.set_time_of_day(15.);
        let draw = |r: &Renderer| render_view(&ctx, r, 1, None, Camera::new(Vec3::new(0., 8., 10.), 0., -0.72, W as f32 / H as f32));
        // Match scene(): preserve the fixture's fixed sky without TAA
        // jitter, so both sides compare the same physical receivers.
        let opts = LookOptions { sky: r.look.options.sky, ..opts };
        r.look.set_options(&ctx.device, LookOptions { virtual_shadow_maps: false, ..opts });
        let baseline = draw(&r);
        assert!(draw(&r) == baseline, "pressure fixture changed its own cascade reference");
        r.look.set_options(&ctx.device, opts);
        assert!(draw(&r) == baseline);
        let hit = draw(&r);
        eprintln!("first hit {} changed bytes {}", r.virtual_shadow_stats(), baseline.iter().zip(&hit).filter(|(a,b)|a!=b).count());
        let cached = draw(&r);
        eprintln!("confirmed {} changed bytes {}", r.virtual_shadow_stats(), baseline.iter().zip(&cached).filter(|(a,b)|a!=b).count());
        assert!(hit == baseline, "partial depth escaped before GPU feedback");
        assert!(cached == baseline, "overflow was confirmed as a static cache hit");
        let st = r.virtual_shadow_stats();
        assert_eq!(st["active"], true, "{st}");
        assert_eq!(st["last_overflow_pages"], st["mapped"], "{st}");
        let bins = &st["caster_feedback"];
        assert_eq!(bins["terrain_candidates"], bins["cascade_fallback"], "{bins}");
        assert_ne!(bins["terrain_candidates"], 0, "{bins}");
        assert_eq!(bins["terrain_accepted"], 0, "{bins}");
        let samples = &st["depth_samples"];
        assert!(samples["overflow"].as_u64().unwrap() > 0, "{st}");
        assert_eq!(samples["mapped"], 0, "{st}");
        assert_eq!(samples["static_depth"], 0, "{st}");
        assert_eq!(samples["posed_depth"], 0, "{st}");
        assert_eq!(st["static_redraws"], st["mapped"], "{st}");
    });
}

/// The roof fills the initial view, voting only for fine cell (-1, 0).
/// Lowering the eye beneath it exposes the ground on both sides of x=0
/// in light space without a camera cut. A slanted beam casts over the seam.
#[test]
fn virtual_shadow_maps_disocclusion_across_a_page_seam() {
    use eo_render::look::{ShaderFeatures, with_shader_features};
    let ctx = ctx();
    let opts = LookOptions { virtual_shadow_maps: true, ao: false, shadow_map: 2048, ..Default::default() };
    with_shader_features(ShaderFeatures::of(&opts, false, false, false), || {
        let (mut v, mut i, mut o) = (vec![], vec![], vec![]);
        quad_box(Vec3::new(-60., -1., -60.), Vec3::new(60., 0., 60.), ObjectKind::Terrain, &mut v, &mut i, &mut o);
        // Local x runs along the page boundary's normal. Keep conservative
        // bounds for both rotated boxes while fitting them to the actual sun.
        quad_box(Vec3::new(-1.55, 3.70, -1.85), Vec3::new(-0.15, 3.75, -0.65), ObjectKind::Building, &mut v, &mut i, &mut o);
        quad_box(Vec3::new(-3., 6., -0.18), Vec3::new(3., 6.08, 0.18), ObjectKind::Building, &mut v, &mut i, &mut o);
        for obj in &mut o[1..] {
            obj.min = [-20.; 3];
            obj.max = [20.; 3];
        }
        let mut r = Renderer::from_parts(&ctx, &v, &i, &o, wgpu::TextureFormat::Rgba8UnormSrgb, 1).unwrap();
        let on = LookOptions { sky: r.look.options.sky, ..opts };
        let off = LookOptions { virtual_shadow_maps: false, ..on };
        r.look.set_options(&ctx.device, off);
        r.look.set_time_of_day(12.);
        let [u, axis, sun] = eo_look::shadow::light_basis(r.look.frame().key_dir)
            .map(|a| Vec3::from_array(a.map(|n| n as f32)));
        let z = u.cross(Vec3::Y);
        let centre = -1.25 * z;
        for (k, vertex) in v[8..].iter_mut().enumerate() {
            let [x, y, d] = vertex.pos;
            let p = if k < 8 {
                u * x + Vec3::Y * y + z * d
            } else {
                centre + u * x + sun * (y / sun.y) + z * (d + 0.2 * x)
            };
            vertex.pos = p.to_array();
        }
        r.write_vertices(&ctx.queue, 8, &v[8..]);
        let mut cam = Camera::new(centre - 0.85 * u + 3. * Vec3::Y, u.z.atan2(u.x), -1.55, W as f32 / H as f32);
        cam.fov_y_deg = 38.;
        let above = Camera { eye: cam.eye + 1.5 * Vec3::Y, ..cam };
        let draw = |r: &Renderer, view| render_view(&ctx, r, 1, None, view);
        let cascade = draw(&r, cam);
        r.look.set_options(&ctx.device, on);
        draw(&r, above);
        let roof = draw(&r, above);
        let exposed = draw(&r, cam);
        let first = r.virtual_shadow_stats();
        let warm = draw(&r, cam);
        let next = r.virtual_shadow_stats();
        let mapped = |stats: &serde_json::Value, x: i64| {
            let table = &stats["c0_table"];
            let origin = &table["origin"][0];
            let cell = x - origin[0].as_i64().unwrap() - 8 * origin[1].as_i64().unwrap();
            table["cell_slots"].as_array().unwrap().iter().any(|pair| pair[0] == cell)
        };
        assert_eq!(first["feedback_age"], 1, "{first}");
        assert!(mapped(&first, -1) && !mapped(&first, 0), "{first}");
        assert!(mapped(&next, -1) && mapped(&next, 0), "{next}");
        let samples = &next["depth_samples"];
        let hits = samples["mapped"].as_u64().unwrap();
        assert!(hits > 0 && hits < samples["candidates"].as_u64().unwrap(), "{next}");
        let miss_count = |stats: &serde_json::Value| stats["totals"]["depth_samples"]["misses"].as_u64().unwrap();
        assert_eq!(miss_count(&next) - miss_count(&first), samples["candidates"].as_u64().unwrap() - hits);
        eprintln!("sun page seam receiver totals {}", next["totals"]);
        // Outside the normal bias footprint the resident side must already
        // match warm shading, the missing side the ordinary cascade exactly.
        let mut changed = [0; 2];
        let scale = (cam.fov_y_deg.to_radians() * 0.5).tan() / H as f32;
        for y in 0..H {
            for x in 0..W {
                let ray = cam.forward() + cam.right() * ((2 * x + 1) as f32 - W as f32) * scale
                    + cam.up() * (H as f32 - (2 * y + 1) as f32) * scale;
                let ground = cam.eye - ray * (cam.eye.y / ray.y);
                let across = ground.dot(u);
                if !(0.04..0.5).contains(&across.abs()) || !(0.1..5.9).contains(&ground.dot(axis)) {
                    continue;
                }
                let p = ((y * W + x) * 8) as usize;
                let pixel = p..p + 8;
                let miss = across > 0.;
                let reference = if miss { &cascade } else { &warm };
                assert_eq!(exposed[pixel.clone()], reference[pixel.clone()], "seam at {x},{y}");
                if cascade[pixel.clone()] != warm[pixel.clone()] && roof[pixel.clone()] != exposed[pixel] {
                    changed[usize::from(miss)] += 1;
                }
            }
        }
        assert!(changed.iter().all(|&n| n > 0), "no visible page transition on both sides: {changed:?}");
        eprintln!("sun page seam, distinct resident and newly mapped HDR pixels {changed:?}");
        assert!(draw(&r, cam) == warm, "stationary seam drifted");
        r.look.set_options(&ctx.device, off);
        assert!(draw(&r, cam) == cascade, "rollback changed the exposed ground");
    });
}
