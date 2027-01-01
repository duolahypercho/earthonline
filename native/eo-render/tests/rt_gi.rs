//! (`--rt-gi`, `--rt-reflect`) The ray-traced passes on the GPU, on a small
//! scene: a ground slab with a canopy over part of it and a wall, at 15 h.
//! With the option compiled in and a device with ray queries, the pass runs
//! with no validation error, its result is finite, the open share it traces
//! under the canopy is well below the open ground's, and the frame differs
//! from the frame without it; with the option off the renderer makes no pass
//! and the device asks for no ray queries. Skipped, with a line, on a device
//! without ray queries (every backend but Metal). Needs a GPU.

use eo_render::camera::Camera;
use eo_render::look::{LookOptions, ShaderFeatures};
use eo_render::scene::{GpuObject, ObjectKind, Vertex};
use eo_render::{GpuContext, GpuOptions, Renderer, Targets, read_mapped, wgpu};
use glam::Vec3;

const W: u32 = 480;
const H: u32 = 270;

fn quad_box(min: Vec3, max: Vec3, kind: ObjectKind, colour: u32, verts: &mut Vec<Vertex>, idx: &mut Vec<u32>, objects: &mut Vec<GpuObject>) {
    let base = verts.len() as i32;
    let first = idx.len() as u32;
    for i in 0..8 {
        let p = Vec3::new(if i & 1 != 0 { max.x } else { min.x }, if i & 2 != 0 { max.y } else { min.y }, if i & 4 != 0 { max.z } else { min.z });
        verts.push(Vertex { pos: p.to_array(), normal: 0, color: colour });
    }
    let faces = [[0, 1, 3, 2], [4, 6, 7, 5], [0, 4, 5, 1], [2, 3, 7, 6], [0, 2, 6, 4], [1, 5, 7, 3]];
    for f in faces {
        idx.extend_from_slice(&[f[0], f[1], f[2], f[0], f[2], f[3]]);
    }
    objects.push(GpuObject::new(kind, min.to_array(), max.to_array(), first, 36, base));
}

fn scene(ctx: &GpuContext) -> Renderer {
    let (mut v, mut i, mut o) = (vec![], vec![], vec![]);
    let grey = 0xff80_8080;
    quad_box(Vec3::new(-100.0, -1.0, -100.0), Vec3::new(100.0, 0.0, 100.0), ObjectKind::Terrain, grey, &mut v, &mut i, &mut o);
    // a canopy 3 m over x 10..40, and a wall behind it.
    quad_box(Vec3::new(10.0, 3.0, -15.0), Vec3::new(40.0, 3.5, 15.0), ObjectKind::Building, grey, &mut v, &mut i, &mut o);
    quad_box(Vec3::new(45.0, 0.0, -30.0), Vec3::new(47.0, 25.0, 30.0), ObjectKind::Building, 0xffc0_c0c0, &mut v, &mut i, &mut o);
    let mut r = Renderer::from_parts(ctx, &v, &i, &o, wgpu::TextureFormat::Rgba8UnormSrgb, 1).unwrap();
    let opts = LookOptions { ao: false, ..r.look.options };
    r.look.set_options(&ctx.device, opts);
    r.look.set_time_of_day(15.0);
    r
}

/// 1.6 m up under the canopy, looking along -z and down at the ground under
/// it (the open ground past its edge at the top of the frame).
fn camera() -> Camera {
    Camera::new(Vec3::new(25.0, 1.6, 12.0), 0.0, -0.4, W as f32 / H as f32)
}

fn readback(ctx: &GpuContext, tex: &wgpu::Texture) -> Vec<u8> {
    let texel = tex.format().block_copy_size(None).expect("copyable render target");
    let (w, h) = (tex.width(), tex.height());
    let row = (w * texel).div_ceil(256) * 256;
    let buf = ctx.device.create_buffer(&wgpu::BufferDescriptor { label: None, size: (row * h) as u64, usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
    let mut enc = ctx.device.create_command_encoder(&Default::default());
    enc.copy_texture_to_buffer(tex.as_image_copy(), wgpu::TexelCopyBufferInfo { buffer: &buf, layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(row), rows_per_image: Some(h) } }, wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 });
    ctx.queue.submit([enc.finish()]);
    let raw = read_mapped(ctx, &buf).unwrap();
    raw.chunks(row as usize).flat_map(|r| r[..(w * texel) as usize].to_vec()).collect()
}

// Directional GI adds a second channel for the angular ratio. Both it
// and the single-channel reflection target store view depth in red.
fn read_depth(ctx: &GpuContext, tex: &wgpu::Texture) -> Vec<f32> {
    let stride = match tex.format() {
        wgpu::TextureFormat::R32Float => 4,
        wgpu::TextureFormat::Rg32Float => 8,
        format => panic!("unexpected traced depth format {format:?}"),
    };
    readback(ctx, tex)
        .chunks_exact(stride)
        .map(|pixel| f32::from_le_bytes(pixel[..4].try_into().unwrap()))
        .collect()
}

/// Draw `frames` frames; the HDR target's bytes.
fn render(ctx: &GpuContext, r: &Renderer, frames: u32) -> Vec<u8> {
    render_from(ctx, r, frames, camera())
}

fn render_from(ctx: &GpuContext, r: &Renderer, frames: u32, cam: Camera) -> Vec<u8> {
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
    for _ in 0..frames {
        r.update(&ctx.queue, &cam);
        let mut enc = d.create_command_encoder(&Default::default());
        r.encode(&mut enc, &ov, None, &targets.depth, None);
        ctx.queue.submit([enc.finish()]);
    }
    readback(ctx, r.look.hdr_target(W, H).texture())
}

fn f16(b: &[u8]) -> f32 {
    half_to_f32(u16::from_le_bytes([b[0], b[1]]))
}

fn half_to_f32(h: u16) -> f32 {
    let s = if h & 0x8000 != 0 { -1.0 } else { 1.0 };
    let e = ((h >> 10) & 0x1f) as i32;
    let m = (h & 0x3ff) as f32;
    match e {
        0 => s * m * 2f32.powi(-24),
        31 => if m == 0.0 { s * f32::INFINITY } else { f32::NAN },
        _ => s * (1.0 + m / 1024.0) * 2f32.powi(e - 15),
    }
}

fn sample_luma(f: &[u8], p: Vec3) -> f32 {
    let cam = camera();
    let c = cam.view_proj() * p.extend(1.0);
    let (x, y) = (((c.x / c.w * 0.5 + 0.5) * W as f32) as i32, ((0.5 - c.y / c.w * 0.5) * H as f32) as i32);
    let mut sum = 0.0;
    for dy in -2..=2 {
        for dx in -2..=2 {
            let k = ((y + dy).clamp(0, H as i32 - 1) * W as i32 + (x + dx).clamp(0, W as i32 - 1)) as usize * 8;
            let c: Vec<f32> = (0..3).map(|i| f16(&f[k + i * 2..])).collect();
            sum += 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2];
        }
    }
    sum / 25.0
}

static RT_WANTED_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

// The option's device request (`rt_scene::set_wanted`) is process-wide, so
// tests serialize `set_wanted` + `GpuContext::new` via `RT_WANTED_LOCK`.
#[test]
fn traced_light_runs_and_sees_the_canopy() {
    let opts = GpuOptions::default();
    let (plain_ctx, ctx) = {
        let _lock = RT_WANTED_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        eo_render::rt_scene::set_wanted(false);
        let plain_ctx = GpuContext::new(GpuContext::create_instance(&opts), None, opts).expect("a GPU adapter is required");
        assert!(!plain_ctx.ray_query, "no ray queries unless asked for");
        eo_render::rt_scene::set_wanted(true);
        let ctx = GpuContext::new(GpuContext::create_instance(&opts), None, opts).expect("a GPU adapter is required");
        (plain_ctx, ctx)
    };
    let plain = eo_render::look::with_shader_features(ShaderFeatures::ALL, || render(&plain_ctx, &scene(&plain_ctx), 30));
    if !ctx.ray_query {
        println!("SKIP: {} ({:?}) offers no inline ray queries (the pass is Metal only)", ctx.info.name, ctx.info.backend);
        return;
    }
    let scope = ctx.device.push_error_scope(wgpu::ErrorFilter::Validation);
    let off = eo_render::look::with_shader_features(ShaderFeatures::ALL, || {
        let r = scene(&ctx);
        assert!(!r.rt_scene_live() && r.rt_gi().is_none(), "no pass without the option compiled in");
        render(&ctx, &r, 30)
    });
    assert!(off == plain, "without the option the frame is bit for bit the frame of a device that never asked for ray queries");
    let rt = eo_render::look::with_shader_features(ShaderFeatures { rt_gi: true, ..ShaderFeatures::ALL }, || {
        let r = scene(&ctx);
        assert!(r.rt_scene_live() && r.rt_gi().is_some(), "the pass with the option and ray queries");
        let frame = render(&ctx, &r, 30);
        (r, frame)
    });
    let (r, lit) = rt;
    let err = pollster::block_on(scope.pop());
    assert!(err.is_none(), "validation: {err:?}");
    let g = r.rt_gi().unwrap();
    let s = g.stats();
    let sc = r.rt_scene().unwrap().stats();
    assert!(sc.instances >= 1 && s.traced_frames >= 29, "{s:?} {sc:?}");
    let (gi, z) = g.result_views().expect("the targets exist after a traced frame");
    let (gw, gh) = (gi.texture().width(), gi.texture().height());
    assert_eq!((gw, gh), (W / 2, H / 2));
    let gb = readback(&ctx, gi.texture());
    let depths = read_depth(&ctx, z.texture());
    let mut valid = 0;
    for k in 0..(gw * gh) as usize {
        let zv = depths[k];
        let px: Vec<f32> = (0..4).map(|c| f16(&gb[k * 8 + c * 2..])).collect();
        assert!(px.iter().all(|v| v.is_finite() && *v >= 0.0), "texel {k}: {px:?}");
        if zv >= 0.0 {
            valid += 1;
        }
    }
    assert!(valid > (gw * gh) as usize / 4, "the ground in view has a result ({valid} texels)");
    // the open share at a point under the canopy and in the open.
    let cam = camera();
    let at = |p: Vec3| -> (f32, f32) {
        let c = cam.view_proj() * p.extend(1.0);
        let (u, v) = (c.x / c.w * 0.5 + 0.5, 0.5 - c.y / c.w * 0.5);
        assert!((0.0..1.0).contains(&u) && (0.0..1.0).contains(&v), "{p} in view ({u}, {v})");
        let (x, y) = ((u * gw as f32) as usize, (v * gh as f32) as usize);
        let k = y.min(gh as usize - 1) * gw as usize + x.min(gw as usize - 1);
        (f16(&gb[k * 8 + 6..]), depths[k])
    };
    let (open, zo) = at(Vec3::new(25.0, 0.0, -40.0));
    let (under, zu) = at(Vec3::new(25.0, 0.0, 9.0));
    println!("open share: open ground {open:.3} (view depth {zo:.1}), under the canopy {under:.3} (view depth {zu:.1}); stats {s:?}");
    assert!(zo > 0.0 && zu > 0.0, "both points have a result");
    assert!(open > 0.6, "open ground sees the sky ({open})");
    assert!(under < 0.2, "the canopy hides the sky ({under})");
    assert!(lit.chunks(2).all(|h| half_to_f32(u16::from_le_bytes([h[0], h[1]])).is_finite()), "the lit frame is finite");
    // the ground under the canopy is darker with the traced light (the rig gives it the open sky).
    let luma = |f: &[u8], p: Vec3| -> f32 {
        let c = cam.view_proj() * p.extend(1.0);
        let (x, y) = (((c.x / c.w * 0.5 + 0.5) * W as f32) as i32, ((0.5 - c.y / c.w * 0.5) * H as f32) as i32);
        let mut sum = 0.0;
        for dy in -2..=2 {
            for dx in -2..=2 {
                let k = ((y + dy).clamp(0, H as i32 - 1) * W as i32 + (x + dx).clamp(0, W as i32 - 1)) as usize * 8;
                let c: Vec<f32> = (0..3).map(|i| f16(&f[k + i * 2..])).collect();
                sum += 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2];
            }
        }
        sum / 25.0
    };
    let (a, b) = (luma(&off, Vec3::new(25.0, 0.0, 9.0)), luma(&lit, Vec3::new(25.0, 0.0, 9.0)));
    println!("under the canopy: {a:.4} without, {b:.4} with the traced light");
    assert!(b < a * 0.9, "the canopy's shade deepens ({b} vs {a})");
    // Compare the two diffuse paths on the same device. Use linear HDR from
    // identical points so the display transform cannot deepen the shade.
    let mut shade = [0.0; 2];
    for surface_lighting in [false, true] {
        let scope = ctx.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let features = ShaderFeatures { path_trace: true, rt_reflect: true, surface_lighting, ..ShaderFeatures::ALL };
        let frame = eo_render::look::with_shader_features(features, || {
            let r = scene(&ctx);
            let frame = render(&ctx, &r, 30);
            let pt = r.rt_path_trace().expect("path tracing with ray queries");
            assert_eq!(pt.config.max_bounces, 2);
            assert!(pt.stats().traced_frames >= 29, "{:?}", pt.stats());
            frame
        });
        let err = pollster::block_on(scope.pop());
        assert!(err.is_none(), "path tracer validation: {err:?}");
        assert!(frame.chunks_exact(2).all(|h| f16(h).is_finite()));
        let sheltered = sample_luma(&frame, Vec3::new(25.0, 0.0, 9.0));
        let exposed = sample_luma(&frame, Vec3::new(25.0, 0.0, -40.0));
        println!("two bounces, surface lighting {surface_lighting}: sheltered {sheltered:.5}, exposed {exposed:.5}");
        assert!(sheltered >= 0.0 && sheltered < exposed, "sheltered {sheltered}, exposed {exposed}");
        shade[usize::from(surface_lighting)] = sheltered;
    }
    assert!(shade[1] < shade[0], "blocked outgoing rays should reduce the sky term under the canopy: {shade:?}");

    // (`--rt-reflect`, stage R3) the reflections, alone and with the diffuse
    // light: no validation error, a finite frame and a finite result.
    for gi in [false, true] {
        let scope = ctx.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let (r, frame) = eo_render::look::with_shader_features(ShaderFeatures { rt_gi: gi, rt_reflect: true, ..ShaderFeatures::ALL }, || {
            let r = scene(&ctx);
            assert!(r.rt_reflect().is_some() && r.rt_gi().is_some() == gi, "the passes the options ask for");
            let frame = render(&ctx, &r, 20);
            (r, frame)
        });
        let err = pollster::block_on(scope.pop());
        assert!(err.is_none(), "validation (with the diffuse light: {gi}): {err:?}");
        assert!(frame.chunks(2).all(|h| half_to_f32(u16::from_le_bytes([h[0], h[1]])).is_finite()), "the frame is finite");
        let p = r.rt_reflect().unwrap();
        assert!(p.stats().traced_frames >= 19, "{:?}", p.stats());
        let (out, z) = p.result_views().expect("the targets exist after a traced frame");
        let ob = readback(&ctx, out.texture());
        let depths = read_depth(&ctx, z.texture());
        let mut traced = 0;
        for k in 0..(out.texture().width() * out.texture().height()) as usize {
            let px: Vec<f32> = (0..4).map(|c| f16(&ob[k * 8 + c * 2..])).collect();
            assert!(px.iter().all(|v| v.is_finite() && *v >= 0.0), "texel {k}: {px:?}");
            traced += (depths[k] >= 0.0) as usize;
        }
        println!("reflections (with the diffuse light: {gi}): {traced} texels traced; {:?}", p.stats());
    }
}

/// (`--realtime-pt` & `--pt-reference`) Full NVIDIA-style real-time path tracing stack
/// on hardware Metal ray queries: SHaRC world-space hash cache + ReSTIR DI + ReSTIR GI +
/// unified multi-bounce GGX specular PT + hardware RT shadows.
#[test]
fn realtime_pt_and_reference_run_on_gpu() {
    let opts = GpuOptions::default();
    let ctx = {
        let _lock = RT_WANTED_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        eo_render::rt_scene::set_wanted(true);
        GpuContext::new(GpuContext::create_instance(&opts), None, opts).expect("a GPU adapter is required")
    };
    if !ctx.ray_query {
        println!("SKIP: {} ({:?}) offers no inline ray queries (the pass is Metal only)", ctx.info.name, ctx.info.backend);
        return;
    }
    for pt_reference in [false, true] {
        let scope = ctx.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let features = ShaderFeatures {
            path_trace: true,
            pt_restir_di: true,
            sharc: !pt_reference,
            restir_gi: !pt_reference,
            pt_specular: true,
            pt_reference,
            rt_shadows: true,
            rt_refine: true,
            ..ShaderFeatures::ALL
        };
        let frame = eo_render::look::with_shader_features(features, || {
            let r = scene(&ctx);
            assert!(r.rt_path_trace().is_some(), "rt_path_trace active");
            assert!(r.rt_restir_di().is_some(), "rt_restir_di active");
            assert_eq!(r.rt_sharc().is_some(), !pt_reference, "rt_sharc matches !pt_reference");
            assert!(r.rt_reflect().is_none(), "pt_specular replaces half-res rt_reflect");
            let pt = r.rt_path_trace().unwrap();
            pt.begin_fixed_shot();
            render(&ctx, &r, 11);
            let before = pt.stats().traced_frames;
            let frame = render(&ctx, &r, 1);
            let history = pt.shot_history(&ctx, before).unwrap().expect("saved path draw");
            assert_eq!(history["trace"], before + 1);
            assert_eq!(history["reference"], pt_reference);
            assert!(history["diffuse"]["reused"].as_u64().unwrap() > 0, "{history}");
            assert!(pt.shot_history(&ctx, before + 1).unwrap().is_none(), "a skipped draw cannot reuse a receipt");
            assert!(pt.shot_history(&ctx, before - 1).is_err(), "a missed frame cannot be relabelled");
            assert!(pt.stats().traced_frames >= 11, "pt stats: {:?}", pt.stats());
            assert!(pt.stats().spec_frames >= 11, "pt spec stats: {:?}", pt.stats());
            let report = || eo_render::rt_path_trace::reference_status(Some(pt), &r.look);
            assert_eq!(report()["active"], pt_reference);
            if pt_reference {
                assert!(pt.stats().reference_frames > 1, "stable view: {:?}", pt.stats());
                assert_eq!(history["reference_run"], report()["stationary_run"]);
                assert!(history["specular"]["reused"].as_u64().unwrap() > 0, "{history}");
                let mut translated = camera();
                translated.eye.x += 0.5;
                let before = pt.stats().traced_frames;
                render_from(&ctx, &r, 1, translated);
                let reset = pt.shot_history(&ctx, before).unwrap().expect("new view");
                for lane in ["diffuse", "specular"] {
                    assert_eq!(reset[lane]["max"].as_f64(), Some(1.), "{reset}");
                    assert_eq!(reset[lane]["reused"], 0);
                }
                assert_eq!(report()["stationary_run"], 1);
                assert_eq!(report()["reset"], "camera changed");
                render_from(&ctx, &r, 1, translated);
                assert_eq!(report()["stationary_run"], 2);
                r.look.set_time_of_day(8.);
                render_from(&ctx, &r, 1, translated);
                assert_eq!(report()["stationary_run"], 1);
                assert_eq!(report()["reset"], "lighting changed");
                let before = pt.stats().traced_frames;
                pt.begin_fixed_shot();
                assert_eq!(report()["active"], false);
                render_from(&ctx, &r, 1, translated);
                let next = pt.shot_history(&ctx, before).unwrap().expect("next still");
                assert_eq!(next["reference_run"], 1);
                assert_eq!(next["diffuse"]["reused"], 0);
                assert_eq!(next["specular"]["reused"], 0);
            } else {
                assert_eq!(pt.stats().reference_frames, 0);
            }
            let di = r.rt_restir_di().unwrap();
            assert!(di.stats().traced_frames >= 11, "di stats: {:?}", di.stats());
            if let Some(sh) = r.rt_sharc() {
                assert!(sh.stats().updated_frames >= 11, "sharc stats: {:?}", sh.stats());
            }
            frame
        });
        let err = pollster::block_on(scope.pop());
        assert!(err.is_none(), "realtime-pt validation (ref={pt_reference}): {err:?}");
        assert!(frame.chunks_exact(2).all(|h| f16(h).is_finite()), "realtime-pt frame finite (ref={pt_reference})");
        let sheltered = sample_luma(&frame, Vec3::new(25.0, 0.0, 9.0));
        let exposed = sample_luma(&frame, Vec3::new(25.0, 0.0, -40.0));
        println!("realtime-pt (reference={pt_reference}): sheltered {sheltered:.5}, exposed {exposed:.5}");
        assert!(sheltered >= 0.0 && sheltered < exposed, "sheltered {sheltered} < exposed {exposed}");
    }
}

/// Compare existing estimators before considering another path sampler. Use
/// stationary diffuse paths only, holding material, geometry and sky fixed.
/// Timings include draw submission, synchronization and the final HDR copy.
#[test]
#[ignore = "requires hardware ray queries through the stationary path accumulation limits"]
fn path_reference_convergence_and_cost_gpu() {
    let options = GpuOptions::default();
    let ctx = {
        let _lock = RT_WANTED_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let saved = eo_render::rt_scene::wanted();
        eo_render::rt_scene::set_wanted(true);
        let result = GpuContext::new(GpuContext::create_instance(&options), None, options);
        eo_render::rt_scene::set_wanted(saved);
        result.expect("a GPU adapter is required")
    };
    assert!(ctx.ray_query, "reference comparison requires hardware ray queries");
    // Relative L2 error over RGB on the lower half of the frame. Exclude
    // sky and alpha so unchanged bright background cannot hide ground noise.
    let relative = |a: &[u8], b: &[u8]| {
        assert_eq!(a.len(), (W * H * 8) as usize);
        assert_eq!(a.len(), b.len());
        let (mut delta, mut energy) = (0., 0.);
        for (x, y) in a.chunks_exact(8).zip(b.chunks_exact(8)).skip((W * H / 2) as usize) {
            for c in [0, 2, 4] {
                let (x, y) = (f64::from(f16(&x[c..])), f64::from(f16(&y[c..])));
                delta += (x - y).powi(2);
                energy += y * y;
            }
        }
        assert!(energy > 0. && energy.is_finite() && delta.is_finite());
        (delta / energy).sqrt()
    };
    let pair = [false, true].map(|reference| {
        let lighting = eo_render::look::LightingOptions {
            path_trace: true, pt_reference: reference, ..eo_render::look::LightingOptions::OFF
        };
        let options = LookOptions { ao: false, lighting, ..LookOptions::default() };
        let sf = ShaderFeatures::of(&options, false, false, false);
        eo_render::look::with_shader_features(sf, || {
            let start = std::time::Instant::now();
            let r = scene(&ctx);
            let pt = r.rt_path_trace().expect("active multi-bounce pass");
            assert_eq!(pt.config.pt_reference, reference);
            assert!(!pt.config.sharc && !pt.config.restir_gi && !pt.config.pt_specular);
            assert!(pt.config.max_bounces >= if reference { 4 } else { 2 });
            let cap = pt.config.max_frames_stationary as u32;
            assert_eq!(cap, if reference { 1024 } else { 256 });
            render(&ctx, &r, 4);
            let setup = start.elapsed().as_secs_f64();
            // GPU scene initialization can leave the first frame untraced.
            // Count accumulated samples, not submitted draws, at each step.
            let warm = u32::try_from(pt.stats().traced_frames).unwrap();
            assert!((3..=4).contains(&warm));
            let mut elapsed = std::time::Duration::ZERO;
            let mut previous: Option<Vec<u8>> = None;
            let mut matched = None;
            let mut late = f64::INFINITY;
            for target in [32, 64, 128, 256, 512, 1024] {
                let before = u32::try_from(pt.stats().traced_frames).unwrap();
                let timer = std::time::Instant::now();
                let frame = render(&ctx, &r, target - before);
                elapsed += timer.elapsed();
                let stats = pt.stats();
                assert_eq!(stats.traced_frames, u64::from(target), "{stats:?}");
                if reference {
                    assert_eq!(stats.reference_frames, u64::from(target), "reference history broke: {stats:?}");
                }
                assert!(stats.stationary_frames >= stats.traced_frames - 1, "{stats:?}");
                if let Some(last) = &previous {
                    late = relative(last, &frame);
                    eprintln!("reference={reference} RGB relative step {}-{target} {late:.6}", target / 2);
                }
                if target == 128 || target == cap {
                    let shade = sample_luma(&frame, Vec3::new(25., 0., 9.));
                    let open = sample_luma(&frame, Vec3::new(25., 0., -40.));
                    eprintln!("reference={reference} samples={target} canopy {shade:.6}, open {open:.6}");
                    assert!(shade >= 0. && shade < open && open.is_finite());
                }
                if target == 256 { matched = Some(frame.clone()); }
                previous = Some(frame);
                if target == cap { break; }
            }
            let ms = elapsed.as_secs_f64() * 1000. / f64::from(cap - warm);
            eprintln!("reference={reference} bounces={} cap={cap} setup and warmup {setup:.3}s, {ms:.4} ms/frame including synchronized readbacks", pt.config.max_bounces);
            (previous.unwrap(), matched.unwrap(), ms, late)
        })
    });
    let [(short, _, time, short_step), (reference, matched, cost, ref_step)] = pair;
    let same = relative(&short, &matched);
    let error = relative(&short, &reference);
    eprintln!("Two-bounce relative RGB error {same:.6} vs matched 256-sample reference, {error:.6} vs 1024-sample reference. Reference wall cost {:.3}x/frame", cost / time);
    assert!(same > 0. && error > 0., "both configurations yielded identical receiver pixels");
    assert!(short_step < 0.05 && ref_step < 0.05,
        "stationary estimates have not settled: 128-256 {short_step}, reference 512-1024 {ref_step}");
}
