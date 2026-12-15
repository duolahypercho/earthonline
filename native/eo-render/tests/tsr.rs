//! Pure-WGSL Temporal Super Resolution (`--tsr` / `--no-tsr`), edge-aware depth upsampling,
//! and zero-allocation DRS target/sub-rect plumbing tests.

use eo_agents::library::Library;
use eo_agents::people::Atlas;
use eo_agents::{AgentMaterial, AgentVertex, CLASS_VEHICLE, GpuAgent, GpuMesh, GpuModel, M_PAINT};
use eo_render::camera::Camera;
use eo_render::look::{self, LightingOptions, LookOptions, ShaderFeatures};
use eo_render::scene::{GpuObject, ObjectKind, Vertex};
use eo_render::sky::SkyOptions;
use eo_render::{GpuContext, GpuOptions, Renderer, Targets, read_mapped, wgpu};
use glam::{Quat, Vec3, Vec4};
use wgpu::naga;

const W: u32 = 192;
const H: u32 = 108;

fn ctx() -> GpuContext {
    let opts = GpuOptions::default();
    GpuContext::new(GpuContext::create_instance(&opts), None, opts).expect("a GPU adapter is required")
}

fn validate_wgsl_msl(label: &str, src: &str) {
    let m = naga::front::wgsl::parse_str(src).unwrap_or_else(|e| panic!("{label}: {}", e.emit_to_string(src)));
    let info = naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
        .validate(&m)
        .unwrap_or_else(|e| panic!("{label}: {}", e.emit_to_string(src)));
    #[cfg(target_os = "macos")]
    {
        let mut opts = naga::back::msl::Options::default();
        opts.lang_version = (2, 3);
        let _ = naga::back::msl::write_string(&m, &info, &opts, &naga::back::msl::PipelineOptions::default())
            .unwrap_or_else(|e| panic!("{label} MSL translation failed: {e:?}"));
    }
    #[cfg(not(target_os = "macos"))]
    let _ = info;
}

fn quad_box(min: Vec3, max: Vec3, kind: ObjectKind, color: u32, verts: &mut Vec<Vertex>, idx: &mut Vec<u32>, objects: &mut Vec<GpuObject>) {
    let base = verts.len() as i32;
    let first = idx.len() as u32;
    for i in 0..8 {
        let p = Vec3::new(if i & 1 != 0 { max.x } else { min.x }, if i & 2 != 0 { max.y } else { min.y }, if i & 4 != 0 { max.z } else { min.z });
        verts.push(Vertex { pos: p.to_array(), normal: 0, color });
    }
    let faces = [[0, 1, 3, 2], [4, 6, 7, 5], [0, 4, 5, 1], [2, 3, 7, 6], [0, 2, 6, 4], [1, 5, 7, 3]];
    for f in faces {
        idx.extend_from_slice(&[f[0], f[1], f[2], f[0], f[2], f[3]]);
    }
    objects.push(GpuObject::new(kind, min.to_array(), max.to_array(), first, 36, base));
}

fn build_scene(ctx: &GpuContext, features: ShaderFeatures, opts: LookOptions) -> Renderer {
    look::with_shader_features(features, || {
        let (mut v, mut i, mut o) = (vec![], vec![], vec![]);
        quad_box(Vec3::new(-80.0, -1.0, -80.0), Vec3::new(80.0, 0.0, 80.0), ObjectKind::Terrain, 0xff70_7872, &mut v, &mut i, &mut o);
        quad_box(Vec3::new(-6.0, 0.0, -4.0), Vec3::new(-1.0, 14.0, 2.0), ObjectKind::Building, 0xffd8_d0c4, &mut v, &mut i, &mut o);
        quad_box(Vec3::new(2.0, 0.0, -6.0), Vec3::new(3.2, 16.0, -4.8), ObjectKind::Building, 0xff28_2c34, &mut v, &mut i, &mut o);
        quad_box(Vec3::new(4.5, 0.0, -5.0), Vec3::new(5.3, 12.0, -4.2), ObjectKind::Building, 0xffe4_e0d8, &mut v, &mut i, &mut o);
        let mut r = Renderer::from_parts(ctx, &v, &i, &o, wgpu::TextureFormat::Rgba8UnormSrgb, 1).unwrap();
        r.look.set_options(&ctx.device, opts);
        r.look.set_time_of_day(14.5);
        r
    })
}

fn read_texture_bytes(ctx: &GpuContext, tex: &wgpu::Texture, bpp: u32) -> Vec<u8> {
    let w = tex.width();
    let h = tex.height();
    let row = (w * bpp).div_ceil(256) * 256;
    let buf = ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("tsr-test-readback"),
        size: (row * h) as u64,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let mut enc = ctx.device.create_command_encoder(&Default::default());
    enc.copy_texture_to_buffer(
        tex.as_image_copy(),
        wgpu::TexelCopyBufferInfo {
            buffer: &buf,
            layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(row), rows_per_image: Some(h) },
        },
        wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
    );
    ctx.queue.submit([enc.finish()]);
    let raw = read_mapped(ctx, &buf).unwrap();
    raw.chunks(row as usize).flat_map(|r| r[..(w * bpp) as usize].to_vec()).collect()
}

fn make_out_target(d: &wgpu::Device) -> (wgpu::Texture, wgpu::TextureView) {
    let out = d.create_texture(&wgpu::TextureDescriptor {
        label: Some("tsr-test-out"),
        size: wgpu::Extent3d { width: W, height: H, depth_or_array_layers: 1 },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8UnormSrgb,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let view = out.create_view(&Default::default());
    (out, view)
}

#[test]
fn tsr_and_drs_default_off_and_medium_shader_text_unchanged() {
    let sky_def = SkyOptions::default();
    assert!(!sky_def.tsr, "TSR must default off so medium stays unchanged");
    assert_eq!(sky_def.drs_target_fps, 0.0, "DRS must default off everywhere");
    assert!((sky_def.drs_min_scale - 0.50).abs() < 1e-6);

    assert!(!ShaderFeatures::ALL.tsr && !ShaderFeatures::ALL.drs);
    assert!(!ShaderFeatures::NONE.tsr && !ShaderFeatures::NONE.drs);

    let med = ShaderFeatures::of(&LookOptions::default(), false, false, false);
    assert!(!med.tsr && !med.drs && !med.taau && !med.taa_polish);

    let tsr_on = ShaderFeatures::of(
        &LookOptions { sky: SkyOptions { tsr: true, ..SkyOptions::default() }, ..LookOptions::default() },
        false,
        false,
        false,
    );
    // TSR pre-compiles `drs` so toggling Dynamic Resolution live in Settings works without restart
    // (`drs_active()` remains false with 0 ms overhead while `drs_target_fps == 0.0`).
    assert!(tsr_on.tsr && tsr_on.taau && tsr_on.drs);

    let tsr_no_taa = ShaderFeatures::of(
        &LookOptions { sky: SkyOptions { tsr: true, taa: false, ..SkyOptions::default() }, ..LookOptions::default() },
        false,
        false,
        false,
    );
    assert!(!tsr_no_taa.tsr, "TSR requires TAA");

    let drs_on = ShaderFeatures::of(
        &LookOptions { sky: SkyOptions { drs_target_fps: 60.0, ..SkyOptions::default() }, ..LookOptions::default() },
        false,
        false,
        false,
    );
    assert!(drs_on.drs && drs_on.taau && !drs_on.tsr);

    // Medium (`NONE`) shader text omits all TSR/DRS/MIP_BIAS helpers.
    look::with_shader_features(ShaderFeatures::NONE, || {
        let common = look::look_common_source();
        assert!(!common.contains("fn taau_grad_scale("), "medium common must omit taau_grad_scale");
        assert!(!common.contains("fn drs_active_dims("), "medium common must omit drs_active_dims");
        assert!(!common.contains("drs: vec4<f32>"), "medium common must omit Sky.drs");
        assert!(common.contains("const SF_TSR: bool = false;"));
        assert!(common.contains("const SF_DRS: bool = false;"));
    });

    // City + AO + props shaders validate cleanly in Naga & MSL with TSR and DRS compiled in.
    for (tsr, drs) in [(true, false), (false, true), (true, true)] {
        let f = ShaderFeatures { tsr, drs, taau: true, taa_polish: tsr, motion_vectors: tsr, screen_gi: true, ..ShaderFeatures::NONE };
        look::with_shader_features(f, || {
            let common = look::look_common_source();
            assert!(common.contains("fn taau_grad_scale("));
            assert_eq!(common.contains("fn drs_active_dims("), drs);
            assert_eq!(common.contains("drs: vec4<f32>"), drs);
            validate_wgsl_msl(&format!("city(tsr={tsr},drs={drs})"), &look::city_shader_source());
            validate_wgsl_msl(&format!("ao(tsr={tsr},drs={drs})"), &look::ao_shader_source());
            validate_wgsl_msl(&format!("ao_gi_filter(tsr={tsr},drs={drs})"), &look::ao_gi_filter_source());
        });
    }
}

// A clear sunrise seen through a narrow lens. The centre of the disc and the
// adjacent sky share the same elevation, exposure and atmospheric scattering.
#[test]
fn tsr_keeps_the_sun_above_its_surrounding_sky_after_history_settles() {
    let ctx = ctx();
    let d = &ctx.device;
    let opts = LookOptions {
        ao: false,
        lighting: LightingOptions::OFF,
        sky: SkyOptions {
            tsr: true,
            motion_vectors: true,
            cinematic: true,
            cine_camera: true,
            clouds: false,
            bloom: false,
            adaptation: false,
            meter: false,
            ..SkyOptions::default()
        },
        photo_tonemap: true,
        ..LookOptions::default()
    };
    let features = ShaderFeatures::of(&opts, false, false, false);
    assert!(features.tsr);
    let renderer = build_scene(&ctx, features, opts);
    let hour = 7.1; // The 13-waterfront shot at 07:06.
    renderer.look.set_time_of_day(hour);
    let sun = eo_look::sun::sun_direction(hour);
    let pitch = eo_render::sky::sun_glint(hour, 1.0)[3].asin();
    let mut camera = Camera::new(Vec3::new(0.0, 3.0, 22.0), sun.azimuth_deg.to_radians() as f32, pitch, W as f32 / H as f32);
    camera.fov_y_deg = 6.0;
    look::with_shader_features(features, || {
        let (out, view) = make_out_target(d);
        let targets = Targets::new(d, W, H, wgpu::TextureFormat::Rgba8UnormSrgb, 1);
        let draw = |frames| {
            for _ in 0..frames {
                renderer.update(&ctx.queue, &camera);
                let mut enc = d.create_command_encoder(&Default::default());
                renderer.encode(&mut enc, &view, None, &targets.depth, None);
                ctx.queue.submit([enc.finish()]);
            }
            let pixels = read_texture_bytes(&ctx, &out, 4);
            let rgb_sum = |x| {
                let i = ((H / 2 * W + x) * 4) as usize;
                pixels[i..i + 3].iter().map(|&c| f32::from(c)).sum::<f32>()
            };
            let disc = rgb_sum(W / 2);
            let sky = (rgb_sum(W / 2 - 14) + rgb_sum(W / 2 + 14)) * 0.5;
            // Check the HDR signal too. Pure white on output can hide a loss
            // of light in the history used for reflections and lens effects.
            let resolved = renderer.look.resolved_view().unwrap();
            let hdr = read_texture_bytes(&ctx, resolved.texture(), 8);
            let red = |x| {
                let i = ((H / 2 * W + x) * 8) as usize;
                eo_render::scene_light::f16_to_f32(u16::from_le_bytes([hdr[i], hdr[i + 1]]))
            };
            let peak = red(W / 2);
            let surround = (red(W / 2 - 14) + red(W / 2 + 14)) * 0.5;
            (disc - sky, peak - surround)
        };
        let (first, initial_hdr) = draw(1);
        let (settled, final_hdr) = draw(12);
        assert!(initial_hdr > 0.0 && final_hdr > 0.75 * initial_hdr, "HDR sun contrast on cut {initial_hdr}, after settling {final_hdr}");
        assert!(first > 20.0 && settled > 0.75 * first, "sun contrast on cut {first}, after settling {settled}");
    });
}

#[test]
fn tsr_gpu_renders_cleanly_converges_confidence_resets_on_cut_and_keeps_medium_parity() {
    let ctx = ctx();
    let d = &ctx.device;

    // 1. Medium default: ALL vs NONE stays 0-pixel identical and allocates zero TSR confidence targets.
    {
        let scope = d.push_error_scope(wgpu::ErrorFilter::Validation);
        let opts = LookOptions { ao: false, lighting: LightingOptions::OFF, ..LookOptions::default() };
        let full = build_scene(&ctx, ShaderFeatures::ALL, opts);
        let lean = build_scene(&ctx, ShaderFeatures::NONE, opts);
        let run = |r: &Renderer, f: ShaderFeatures| -> Vec<u8> {
            look::with_shader_features(f, || {
                let (_out, ov) = make_out_target(d);
                let targets = Targets::new(d, W, H, wgpu::TextureFormat::Rgba8UnormSrgb, 1);
                let cam = Camera::new(Vec3::new(0.0, 12.0, 22.0), 0.0, -0.35, W as f32 / H as f32);
                for _ in 0..2 {
                    r.update(&ctx.queue, &cam);
                    let mut enc = d.create_command_encoder(&Default::default());
                    r.encode(&mut enc, &ov, None, &targets.depth, None);
                    ctx.queue.submit([enc.finish()]);
                }
                let hdr = r.look.hdr_target(W, H);
                read_texture_bytes(&ctx, hdr.texture(), 8)
            })
        };
        let a = run(&full, ShaderFeatures::ALL);
        let b = run(&lean, ShaderFeatures::NONE);
        if let Some(e) = pollster::block_on(scope.pop()) {
            panic!("medium parity validation error: {e}");
        }
        assert_eq!(a, b, "medium default frame must stay bit-identical");
        assert!(lean.look.sky.tsr_conf_view(0).is_none(), "medium must allocate 0 TSR confidence targets");
        assert!(lean.look.sky.tsr_conf_view(1).is_none(), "medium must allocate 0 TSR confidence targets");
    }

    // 2. TSR at both native (render_scale = 1.0) and upscaled (render_scale = 0.67):
    //    zero validation errors, non-black output, confidence converges > 0.5 after 8 static frames,
    //    resets cleanly to 0.0 on camera cut, and `--no-tsr` runtime toggle restores prior path cleanly.
    {
        let scope = d.push_error_scope(wgpu::ErrorFilter::Validation);
        let mut opts = LookOptions {
            ao: false,
            lighting: LightingOptions::OFF,
            sky: SkyOptions {
                tsr: true,
                taa: true,
                taa_polish: true,
                motion_vectors: true,
                render_scale: 1.0,
                ..SkyOptions::default()
            },
            ..LookOptions::default()
        };
        let f = ShaderFeatures::of(&opts, false, false, false);
        assert!(f.tsr && f.taau);
        let mut r = build_scene(&ctx, f, opts);

        look::with_shader_features(f, || {
            let (out, ov) = make_out_target(d);
            let targets = Targets::new(d, W, H, wgpu::TextureFormat::Rgba8UnormSrgb, 1);
            let cam_static = Camera::new(Vec3::new(0.0, 12.0, 22.0), 0.0, -0.35, W as f32 / H as f32);
            let mean_conf = |raw: &[u8]| -> (f32, f32) {
                let n = (raw.len() / 2).max(1) as f32;
                let sum_r: f32 = raw.chunks_exact(2).map(|p| p[0] as f32 / 255.0).sum();
                let max_g: f32 = raw.chunks_exact(2).map(|p| p[1] as f32 / 255.0).fold(0.0, f32::max);
                (sum_r / n, max_g)
            };

            for (label, render_scale) in [("tsr-native-1.0", 1.0_f32), ("tsr-upscale-0.67", 0.67_f32)] {
                opts.sky.tsr = true;
                opts.sky.render_scale = render_scale;
                r.look.set_options(d, opts);

                // Render 10 static frames (frame 0 is initial cut, frames 1..=9 accumulate 9 static frames).
                for _ in 0..10 {
                    r.update(&ctx.queue, &cam_static);
                    let mut enc = d.create_command_encoder(&Default::default());
                    r.encode(&mut enc, &ov, None, &targets.depth, None);
                    ctx.queue.submit([enc.finish()]);
                }

                let rgba = read_texture_bytes(&ctx, &out, 4);
                assert!(rgba.chunks(4).any(|p| p[0] > 4 || p[1] > 4 || p[2] > 4), "{label}: output frame must be non-black");

                let c0 = read_texture_bytes(&ctx, r.look.sky.tsr_conf_view(0).expect("tsr_conf[0]").texture(), 2);
                let c1 = read_texture_bytes(&ctx, r.look.sky.tsr_conf_view(1).expect("tsr_conf[1]").texture(), 2);
                let (m0, g0) = mean_conf(&c0);
                let (m1, g1) = mean_conf(&c1);
                let converged_conf = m0.max(m1);
                let peak_lock = g0.max(g1);
                assert!(
                    converged_conf > 0.5,
                    "{label}: TSR confidence must converge > 0.5 after static frames (got p0={m0:.3}, p1={m1:.3})"
                );
                assert!(peak_lock > 0.05, "{label}: high-contrast scene should engage thin-detail lock (got peak_lock={peak_lock:.3})");

                // Camera cut (teleport > 25 m): confidence & lock must reset cleanly to 0 on the cut frame.
                let cam_cut = Camera::new(Vec3::new(60.0, 14.0, -35.0), 1.4, -0.30, W as f32 / H as f32);
                r.update(&ctx.queue, &cam_cut);
                let mut enc = d.create_command_encoder(&Default::default());
                r.encode(&mut enc, &ov, None, &targets.depth, None);
                ctx.queue.submit([enc.finish()]);

                let cut0 = read_texture_bytes(&ctx, r.look.sky.tsr_conf_view(0).unwrap().texture(), 2);
                let cut1 = read_texture_bytes(&ctx, r.look.sky.tsr_conf_view(1).unwrap().texture(), 2);
                let min_mean_after_cut = mean_conf(&cut0).0.min(mean_conf(&cut1).0);
                assert!(
                    min_mean_after_cut < 0.02,
                    "{label}: camera cut must reset written TSR confidence target to 0 (got p0={:.3}, p1={:.3})",
                    mean_conf(&cut0).0,
                    mean_conf(&cut1).0
                );
            }

            // Runtime `--no-tsr` toggle on the same TSR-compiled renderer must work cleanly.
            opts.sky.tsr = false;
            r.look.set_options(d, opts);
            let cam_off = Camera::new(Vec3::new(60.0, 14.0, -35.0), 1.4, -0.30, W as f32 / H as f32);
            for _ in 0..2 {
                r.update(&ctx.queue, &cam_off);
                let mut enc = d.create_command_encoder(&Default::default());
                r.encode(&mut enc, &ov, None, &targets.depth, None);
                ctx.queue.submit([enc.finish()]);
            }
            let rgba_off = read_texture_bytes(&ctx, &out, 4);
            assert!(rgba_off.chunks(4).any(|p| p[0] > 4 || p[1] > 4 || p[2] > 4), "--no-tsr runtime toggle must render cleanly");
        });

        if let Some(e) = pollster::block_on(scope.pop()) {
            panic!("TSR GPU validation error: {e}");
        }
    }

    // 3. Zero-allocation DRS target plumbing: stepping active sub-rect produces zero validation errors
    //    and zero target reallocations / bind-group creations after initial warmup.
    {
        let scope = d.push_error_scope(wgpu::ErrorFilter::Validation);
        let opts = LookOptions {
            ao: true,
            lighting: LightingOptions::OFF,
            sky: SkyOptions {
                tsr: true,
                taa: true,
                drs_target_fps: 60.0,
                drs_min_scale: 0.50,
                ..SkyOptions::default()
            },
            ..LookOptions::default()
        };
        let f = ShaderFeatures::of(&opts, false, false, false);
        assert!(f.drs && f.tsr && f.taau);
        let r = build_scene(&ctx, f, opts);

        look::with_shader_features(f, || {
            let (out, ov) = make_out_target(d);
            let targets = Targets::new(d, W, H, wgpu::TextureFormat::Rgba8UnormSrgb, 1);
            let cam = Camera::new(Vec3::new(0.0, 12.0, 22.0), 0.0, -0.35, W as f32 / H as f32);

            // Warmup 2 frames so all lazy targets and bind groups are initialized.
            for _ in 0..2 {
                r.look.sky.set_active_render_size((W, H));
                r.look.set_drs_active_size((W, H), (0, 0));
                r.update(&ctx.queue, &cam);
                let mut enc = d.create_command_encoder(&Default::default());
                r.encode(&mut enc, &ov, None, &targets.depth, None);
                ctx.queue.submit([enc.finish()]);
            }

            // Clear hitch counters and step DRS active sub-rect across multiple scales.
            let _ = eo_render::hitch::take();
            for scale in [0.75_f32, 0.50, 0.85, 1.0] {
                let aw = (((W as f32 * scale).round() as u32) & !1).clamp(64, W);
                let ah = (((H as f32 * scale).round() as u32) & !1).clamp(64, H);
                r.look.sky.set_active_render_size((aw, ah));
                r.look.set_drs_active_size((aw, ah), (0, 0));
                r.update(&ctx.queue, &cam);
                let mut enc = d.create_command_encoder(&Default::default());
                r.encode(&mut enc, &ov, None, &targets.depth, None);
                ctx.queue.submit([enc.finish()]);
            }
            let snap = eo_render::hitch::take();
            assert_eq!(
                snap.marks[eo_render::hitch::Mark::BindGroupCreated as usize],
                0,
                "DRS scale stepping must allocate 0 bind groups after warmup"
            );
            let rgba = read_texture_bytes(&ctx, &out, 4);
            assert!(rgba.chunks(4).any(|p| p[0] > 4 || p[1] > 4 || p[2] > 4), "DRS frame must be non-black");
        });

        if let Some(e) = pollster::block_on(scope.pop()) {
            panic!("DRS sub-rect validation error: {e}");
        }
    }
}

fn synthetic_vehicle_library() -> Library {
    let mut lib = Library::default();
    let mut atlas = Atlas { res: 4, ..Default::default() };
    for k in 0..3 {
        let px = match k {
            0 => [220u8, 220, 224, 255],
            1 => [128u8, 128, 255, 255],
            _ => [255u8, 128, 0, 255],
        };
        atlas.maps[k] = px.repeat(16);
    }
    lib.atlases.push(atlas);
    lib.meta.atlas_res = 4;
    lib.meta.clip_frames = [1, 1, 1, 1];
    lib.meta.clip_base = [0, 1, 2, 3];
    lib.materials.push(AgentMaterial {
        base: [0.88, 0.90, 0.92, 1.0],
        params: [0.28, 0.15, 1.0, 0.0],
        flags: M_PAINT,
        ..Default::default()
    });
    for _ in 0..8 {
        lib.bones.push([1.0, 0.0, 0.0, 0.0]);
        lib.bones.push([0.0, 1.0, 0.0, 0.0]);
        lib.bones.push([0.0, 0.0, 1.0, 0.0]);
    }
    // Solid vehicle box [-2.0, 0.0, -1.0]..[2.0, 2.2, 1.0] with outward face normals.
    let (mn, mx) = ([-2.0f32, 0.0, -1.0], [2.0f32, 2.2, 1.0]);
    let faces: [([[f32; 3]; 4], [i8; 4]); 6] = [
        ([[mn[0], mn[1], mx[2]], [mx[0], mn[1], mx[2]], [mx[0], mx[1], mx[2]], [mn[0], mx[1], mx[2]]], [0, 0, 127, 0]),
        ([[mx[0], mn[1], mn[2]], [mn[0], mn[1], mn[2]], [mn[0], mx[1], mn[2]], [mx[0], mx[1], mn[2]]], [0, 0, -127, 0]),
        ([[mn[0], mx[1], mx[2]], [mx[0], mx[1], mx[2]], [mx[0], mx[1], mn[2]], [mn[0], mx[1], mn[2]]], [0, 127, 0, 0]),
        ([[mn[0], mn[1], mn[2]], [mx[0], mn[1], mn[2]], [mx[0], mn[1], mx[2]], [mn[0], mn[1], mx[2]]], [0, -127, 0, 0]),
        ([[mx[0], mn[1], mx[2]], [mx[0], mn[1], mn[2]], [mx[0], mx[1], mn[2]], [mx[0], mx[1], mx[2]]], [127, 0, 0, 0]),
        ([[mn[0], mn[1], mn[2]], [mn[0], mn[1], mx[2]], [mn[0], mx[1], mx[2]], [mn[0], mx[1], mn[2]]], [-127, 0, 0, 0]),
    ];
    for (quad, nrm) in faces {
        let b = lib.vertices.len() as u32;
        for pos in quad {
            lib.vertices.push(AgentVertex { pos, normal: nrm, uv: [0, 0], joints: [0; 4], weights: [0; 4], tag: 0 });
        }
        lib.indices.extend_from_slice(&[b, b + 1, b + 2, b, b + 2, b + 3]);
    }
    lib.meshes.push(GpuMesh {
        first_index: 0,
        index_count: lib.indices.len() as u32,
        glass_first: lib.indices.len() as u32,
        glass_count: 0,
        base_vertex: 0,
        pad: [0, 0, 0],
    });
    lib.models.push(GpuModel {
        meshes: [0, 0, 0, 0],
        center: [0.0, 1.1, 0.0],
        radius: 2.5,
        class: CLASS_VEHICLE,
        ..Default::default()
    });
    lib
}

fn project_box_px(cam: &Camera, center: Vec3, half: Vec3) -> (u32, u32, u32, u32) {
    let vp = cam.view_proj();
    let (mut x0, mut y0, mut x1, mut y1) = (W as f32, H as f32, 0.0f32, 0.0f32);
    for i in 0..8 {
        let p = Vec3::new(
            center.x + if i & 1 != 0 { half.x } else { -half.x },
            center.y + if i & 2 != 0 { half.y } else { -half.y },
            center.z + if i & 4 != 0 { half.z } else { -half.z },
        );
        let c: Vec4 = vp * p.extend(1.0);
        if c.w > 1e-4 {
            let sx = (c.x / c.w * 0.5 + 0.5) * W as f32;
            let sy = (0.5 - c.y / c.w * 0.5) * H as f32;
            x0 = x0.min(sx);
            x1 = x1.max(sx);
            y0 = y0.min(sy);
            y1 = y1.max(sy);
        }
    }
    let px0 = (x0.ceil() as i32).clamp(0, W as i32 - 1) as u32;
    let py0 = (y0.ceil() as i32).clamp(0, H as i32 - 1) as u32;
    let px1 = (x1.floor() as i32).clamp(px0 as i32, W as i32 - 1) as u32;
    let py1 = (y1.floor() as i32).clamp(py0 as i32, H as i32 - 1) as u32;
    (px0, py0, px1, py1)
}

fn mean_conf_rect(raw: &[u8], x0: u32, y0: u32, x1: u32, y1: u32) -> f32 {
    let mut sum = 0.0f32;
    let mut count = 0u32;
    for y in y0..=y1 {
        for x in x0..=x1 {
            let idx = ((y * W + x) * 2) as usize;
            sum += raw[idx] as f32 / 255.0;
            count += 1;
        }
    }
    sum / count.max(1) as f32
}

/// Regression test for camera-relative motion (`v - cam_v`), geometric-only disocclusion,
/// and gentle camera-walk confidence decay in Pure-WGSL TSR:
/// - A parked vehicle (`rs_vel` contains camera-only motion `v == cam_v`) during a smooth
///   camera walk (~2 px/frame) must retain high temporal confidence (`> 0.60`), at both
///   native (`1.0`) and upscaled (`0.67`) render scales.
/// - A genuinely driving vehicle (`obj_v = v - cam_v >> 0.75 px/frame`) during the same
///   camera walk must still drop temporal confidence cleanly to prevent ghosting.
#[test]
fn tsr_camera_walk_retains_confidence_on_parked_agent_and_adapts_on_moving_agent() {
    let ctx = ctx();
    let d = &ctx.device;
    let scope = d.push_error_scope(wgpu::ErrorFilter::Validation);

    let mut opts = LookOptions {
        ao: false,
        lighting: LightingOptions::OFF,
        sky: SkyOptions {
            tsr: true,
            taa: true,
            taa_polish: true,
            motion_vectors: true,
            render_scale: 1.0,
            ..SkyOptions::default()
        },
        ..LookOptions::default()
    };
    let f = ShaderFeatures::of(&opts, false, false, false);
    let mut r = build_scene(&ctx, f, opts);
    let lib = synthetic_vehicle_library();
    r.attach_agents(&ctx, &lib).expect("attach synthetic vehicle library");

    look::with_shader_features(f, || {
        let (_out, ov) = make_out_target(d);
        let targets = Targets::new(d, W, H, wgpu::TextureFormat::Rgba8UnormSrgb, 1);

        for (label, render_scale) in [("walk-1.0", 1.0_f32), ("walk-0.67", 0.67_f32)] {
            opts.sky.render_scale = render_scale;
            r.look.set_options(d, opts);

            // Reset history with a camera cut far away before each walk sequence.
            let reset_cam = Camera::new(Vec3::new(80.0, 12.0, 80.0), 0.0, -0.2, W as f32 / H as f32);
            r.look.sky.set_clock(10.0, 1.0 / 60.0);
            r.update(&ctx.queue, &reset_cam);
            {
                let mut enc = d.create_command_encoder(&Default::default());
                r.encode(&mut enc, &ov, None, &targets.depth, None);
                ctx.queue.submit([enc.finish()]);
            }

            // 1. Parked vehicle (`speed = 0.0`, fixed world position) under smooth lateral camera walk (~2 px/frame).
            let parked_pos = Vec3::new(0.0, 0.0, 2.0);
            let parked_agent = GpuAgent {
                pos: parked_pos.to_array(),
                model: 0,
                rot: Quat::IDENTITY.to_array(),
                color: 0xffe8e8ec,
                scale: 1.0,
                speed: 0.0,
                ..Default::default()
            };
            let mut last_cam = reset_cam;
            for step in 0..14u32 {
                r.look.sky.set_clock(20.0 + step as f64 / 60.0, 1.0 / 60.0);
                r.agents.get().unwrap().upload(&ctx.queue, &[parked_agent]);
                let cam = Camera::new(Vec3::new(-1.3 + step as f32 * 0.20, 1.6, 11.5), 0.0, -0.05, W as f32 / H as f32);
                r.update(&ctx.queue, &cam);
                let mut enc = d.create_command_encoder(&Default::default());
                r.encode(&mut enc, &ov, None, &targets.depth, None);
                ctx.queue.submit([enc.finish()]);
                last_cam = cam;
            }
            let (px0, py0, px1, py1) = project_box_px(&last_cam, parked_pos + Vec3::new(0.0, 1.1, 0.0), Vec3::new(1.5, 0.75, 0.6));
            assert!(px1 > px0 + 8 && py1 > py0 + 6, "{label}: parked car must project to a sizeable screen rect ({px0},{py0})..({px1},{py1})");
            let c0 = read_texture_bytes(&ctx, r.look.sky.tsr_conf_view(0).unwrap().texture(), 2);
            let c1 = read_texture_bytes(&ctx, r.look.sky.tsr_conf_view(1).unwrap().texture(), 2);
            let parked_conf = mean_conf_rect(&c0, px0, py0, px1, py1).max(mean_conf_rect(&c1, px0, py0, px1, py1));
            assert!(
                parked_conf > 0.60,
                "{label}: parked vehicle under camera walk must retain high TSR confidence > 0.60 (got {parked_conf:.3})"
            );

            // Reset history before driving-vehicle pass.
            r.look.sky.set_clock(40.0, 1.0 / 60.0);
            r.update(&ctx.queue, &reset_cam);
            {
                let mut enc = d.create_command_encoder(&Default::default());
                r.encode(&mut enc, &ov, None, &targets.depth, None);
                ctx.queue.submit([enc.finish()]);
            }

            // 2. Genuinely driving vehicle (`obj_v >> 0.75 px/frame`) under the same camera walk.
            let mut last_drive_pos = Vec3::ZERO;
            for step in 0..14u32 {
                r.look.sky.set_clock(50.0 + step as f64 / 60.0, 1.0 / 60.0);
                let drive_pos = Vec3::new(-3.2 + step as f32 * 0.45, 0.0, 2.0);
                let driving_agent = GpuAgent {
                    pos: drive_pos.to_array(),
                    model: 0,
                    rot: Quat::from_rotation_y(std::f32::consts::FRAC_PI_2).to_array(),
                    color: 0xffe8e8ec,
                    scale: 1.0,
                    speed: 27.0,
                    ..Default::default()
                };
                r.agents.get().unwrap().upload(&ctx.queue, &[driving_agent]);
                let cam = Camera::new(Vec3::new(-1.3 + step as f32 * 0.20, 1.6, 11.5), 0.0, -0.05, W as f32 / H as f32);
                r.update(&ctx.queue, &cam);
                let mut enc = d.create_command_encoder(&Default::default());
                r.encode(&mut enc, &ov, None, &targets.depth, None);
                ctx.queue.submit([enc.finish()]);
                last_cam = cam;
                last_drive_pos = drive_pos;
            }
            let (dx0, dy0, dx1, dy1) = project_box_px(&last_cam, last_drive_pos + Vec3::new(0.0, 1.1, 0.0), Vec3::new(0.6, 0.75, 1.5));
            assert!(dx1 > dx0 + 4 && dy1 > dy0 + 6, "{label}: driving car must project to a valid screen rect ({dx0},{dy0})..({dx1},{dy1})");
            let d0 = read_texture_bytes(&ctx, r.look.sky.tsr_conf_view(0).unwrap().texture(), 2);
            let d1 = read_texture_bytes(&ctx, r.look.sky.tsr_conf_view(1).unwrap().texture(), 2);
            let driving_conf = mean_conf_rect(&d0, dx0, dy0, dx1, dy1).min(mean_conf_rect(&d1, dx0, dy0, dx1, dy1));
            assert!(
                driving_conf < parked_conf - 0.15,
                "{label}: genuinely driving vehicle must decay TSR confidence below parked vehicle (driving={driving_conf:.3}, parked={parked_conf:.3})"
            );
        }
    });

    if let Some(e) = pollster::block_on(scope.pop()) {
        panic!("TSR camera walk validation error: {e}");
    }
}
