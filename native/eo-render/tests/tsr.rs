//! Pure-WGSL Temporal Super Resolution (`--tsr` / `--no-tsr`), edge-aware depth upsampling,
//! and zero-allocation DRS target/sub-rect plumbing tests.

use eo_render::camera::Camera;
use eo_render::look::{self, LightingOptions, LookOptions, ShaderFeatures};
use eo_render::scene::{GpuObject, ObjectKind, Vertex};
use eo_render::sky::SkyOptions;
use eo_render::{GpuContext, GpuOptions, Renderer, Targets, read_mapped, wgpu};
use glam::Vec3;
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
    let mut opts = naga::back::msl::Options::default();
    opts.lang_version = (2, 3);
    let _ = naga::back::msl::write_string(&m, &info, &opts, &naga::back::msl::PipelineOptions::default())
        .unwrap_or_else(|e| panic!("{label} MSL translation failed: {e:?}"));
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
    assert!(tsr_on.tsr && tsr_on.taau && !tsr_on.drs);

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
