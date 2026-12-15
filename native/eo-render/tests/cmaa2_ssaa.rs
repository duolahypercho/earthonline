//! Pure-WGSL CMAA2 compute spatial anti-aliasing (`--cmaa2`) and Gameplay SSAA
//! (`--render-scale 1.0..=2.0` / `--ssaa`) contract, Naga/MSL, and live GPU tests.

use eo_render::camera::Camera;
use eo_render::look::cmaa2::{self, Cmaa2Params, Cmaa2Pass};
use eo_render::look::{
    self, LightingOptions, LookOptions, RENDER_SCALE_MAX, RENDER_SCALE_MIN, ShaderFeatures, scaled_render_size,
    scaled_render_size_clamped,
};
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

/// Minimal IEEE-754 binary32 -> binary16 encoder for synthetic `Rgba16Float` test textures.
fn f32_to_f16(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let mant = bits & 0x7f_ffff;
    if exp == 255 {
        return sign | 0x7c00 | if mant != 0 { 0x0200 } else { 0 };
    }
    let e = exp - 127 + 15;
    if e >= 31 {
        return sign | 0x7c00;
    }
    if e <= 0 {
        if e < -10 {
            return sign;
        }
        let m = (mant | 0x80_0000) >> (14 - e);
        return sign | (m as u16);
    }
    sign | ((e as u16) << 10) | ((mant >> 13) as u16)
}

/// Minimal IEEE-754 binary16 -> binary32 decoder for `Rgba16Float` readbacks.
fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h & 0x8000) as u32) << 16;
    let exp = ((h >> 10) & 0x1f) as u32;
    let mant = (h & 0x03ff) as u32;
    let bits = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            let mut m = mant;
            let mut e = 127 - 14;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            sign | (e << 23) | ((m & 0x03ff) << 13)
        }
    } else if exp == 31 {
        sign | 0x7f80_0000 | (mant << 13)
    } else {
        sign | ((exp + (127 - 15)) << 23) | (mant << 13)
    };
    f32::from_bits(bits)
}

fn read_texture_bytes(ctx: &GpuContext, tex: &wgpu::Texture, bpp: u32) -> Vec<u8> {
    let w = tex.width();
    let h = tex.height();
    let row = (w * bpp).div_ceil(256) * 256;
    let buf = ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("cmaa2-ssaa-readback"),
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

fn read_rgba16f(ctx: &GpuContext, tex: &wgpu::Texture) -> Vec<[f32; 4]> {
    let raw = read_texture_bytes(ctx, tex, 8);
    raw.chunks_exact(8)
        .map(|p| {
            [
                f16_to_f32(u16::from_le_bytes([p[0], p[1]])),
                f16_to_f32(u16::from_le_bytes([p[2], p[3]])),
                f16_to_f32(u16::from_le_bytes([p[4], p[5]])),
                f16_to_f32(u16::from_le_bytes([p[6], p[7]])),
            ]
        })
        .collect()
}

fn quad_box(min: Vec3, max: Vec3, kind: ObjectKind, color: u32, verts: &mut Vec<Vertex>, idx: &mut Vec<u32>, objects: &mut Vec<GpuObject>) {
    let base = verts.len() as i32;
    let first = idx.len() as u32;
    for i in 0..8 {
        let p = Vec3::new(
            if i & 1 != 0 { max.x } else { min.x },
            if i & 2 != 0 { max.y } else { min.y },
            if i & 4 != 0 { max.z } else { min.z },
        );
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

fn make_out_target(d: &wgpu::Device) -> (wgpu::Texture, wgpu::TextureView) {
    let out = d.create_texture(&wgpu::TextureDescriptor {
        label: Some("cmaa2-ssaa-out"),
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
fn cmaa2_and_ssaa_wgsl_msl_and_defaults_contract() {
    assert_eq!(RENDER_SCALE_MIN, 0.5);
    assert_eq!(RENDER_SCALE_MAX, 2.0);
    assert_eq!(scaled_render_size((1920, 1080), 1.0), (1920, 1080));
    assert_eq!(scaled_render_size((1920, 1080), 1.5), (2880, 1620));
    assert_eq!(scaled_render_size((1920, 1080), 2.0), (3840, 2160));
    assert_eq!(scaled_render_size_clamped((5120, 2880), 2.0, 8192), (8192, 4608));

    let sky_def = SkyOptions::default();
    let look_def = LookOptions::default();
    assert!(!sky_def.cmaa2 && (sky_def.render_scale - 1.0).abs() < 1e-6);
    assert!(!look_def.aniso_16x && !look_def.procedural_aa);
    assert!(!ShaderFeatures::ALL.ssaa && !ShaderFeatures::NONE.ssaa);
    assert!(!ShaderFeatures::ALL.aniso_16x && !ShaderFeatures::NONE.aniso_16x);
    assert!(!ShaderFeatures::ALL.procedural_aa && !ShaderFeatures::NONE.procedural_aa);

    validate_wgsl_msl("cmaa2.wgsl", &cmaa2::shader_source());
    look::with_shader_features(ShaderFeatures { ssaa: true, ..ShaderFeatures::NONE }, || {
        let common = look::look_common_source();
        assert!(common.contains("const SF_SSAA: bool = true;"));
        validate_wgsl_msl("city(ssaa)", &look::city_shader_source());
    });
}

#[test]
fn gpu_cmaa2_smooths_diagonals_preserves_flat_1px_strokes_and_alpha() {
    let ctx = ctx();
    let d = &ctx.device;
    let scope = d.push_error_scope(wgpu::ErrorFilter::Validation);

    const TW: u32 = 64;
    const TH: u32 = 64;
    let bg = [0.05_f32, 0.05, 0.05];
    let hi = [2.0_f32, 2.0, 2.0];
    let flat = [0.40_f32, 0.50, 0.60];

    let mut pixels = vec![[bg[0], bg[1], bg[2], 42.25_f32]; (TW * TH) as usize];
    let idx = |x: u32, y: u32| (y * TW + x) as usize;

    // 1. Flat patch (x in 4..20, y in 4..20) with unique alpha = 123.5.
    for y in 4..20 {
        for x in 4..20 {
            pixels[idx(x, y)] = [flat[0], flat[1], flat[2], 123.5];
        }
    }
    // 2. Crisp 1-px vertical stroke (x = 26, y in 4..24) and 1-px horizontal stroke (y = 28, x in 4..24).
    for y in 4..24 {
        pixels[idx(26, y)] = [hi[0], hi[1], hi[2], 77.0];
    }
    for x in 4..24 {
        pixels[idx(x, 28)] = [hi[0], hi[1], hi[2], 88.0];
    }
    // 3. 90-deg rectangle (x in 4..16, y in 36..52) — U-shape preservation keeps interior sharp.
    for y in 36..52 {
        for x in 4..16 {
            pixels[idx(x, y)] = [hi[0], hi[1], hi[2], 99.0];
        }
    }
    // 4. Shallow diagonal staircase (slope ~ 1/4, x in 34..62, y in 4..26).
    for y in 4..26 {
        for x in 34..62 {
            let y_edge = 10 + (x - 34) / 4;
            if y >= y_edge {
                pixels[idx(x, y)] = [hi[0], hi[1], hi[2], 42.25];
            }
        }
    }
    // 5. 45-degree diagonal staircase (x in 34..60, y in 34..60).
    for y in 34..60 {
        for x in 34..60 {
            if (x - 34) + (y - 34) >= 26 {
                pixels[idx(x, y)] = [hi[0], hi[1], hi[2], 42.25];
            }
        }
    }

    let src_tex = d.create_texture(&wgpu::TextureDescriptor {
        label: Some("cmaa2-test-src"),
        size: wgpu::Extent3d { width: TW, height: TH, depth_or_array_layers: 1 },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba16Float,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let mut raw_f16 = Vec::with_capacity((TW * TH * 8) as usize);
    for p in &pixels {
        for &ch in p {
            raw_f16.extend_from_slice(&f32_to_f16(ch).to_le_bytes());
        }
    }
    ctx.queue.write_texture(
        src_tex.as_image_copy(),
        &raw_f16,
        wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(TW * 8), rows_per_image: Some(TH) },
        wgpu::Extent3d { width: TW, height: TH, depth_or_array_layers: 1 },
    );
    let src_view = src_tex.create_view(&Default::default());
    let src_roundtrip = read_rgba16f(&ctx, &src_tex);

    let pass = Cmaa2Pass::new(d);
    assert_eq!(pass.bytes(), 32, "before first encode only uniform buffer is allocated");

    let qs = d.features().contains(wgpu::Features::TIMESTAMP_QUERY).then(|| {
        d.create_query_set(&wgpu::QuerySetDescriptor {
            label: Some("cmaa2-test-ts"),
            ty: wgpu::QueryType::Timestamp,
            count: 2,
        })
    });

    // Disabled path returns None cleanly (and writes empty timestamp span when queried).
    pass.update(&ctx.queue, (TW, TH), Cmaa2Params { enabled: false, ..Default::default() });
    {
        let mut enc = d.create_command_encoder(&Default::default());
        assert!(pass.encode(&mut enc, &src_view, (TW, TH), qs.as_ref().map(|q| (q, 0))).is_none());
        ctx.queue.submit([enc.finish()]);
    }

    // Enabled path: run twice to verify steady-state zero bind-group allocation.
    pass.update(&ctx.queue, (TW, TH), Cmaa2Params { enabled: true, exposure: 1.0, ..Default::default() });
    let out_view = {
        let mut enc = d.create_command_encoder(&Default::default());
        let v = pass
            .encode(&mut enc, &src_view, (TW, TH), qs.as_ref().map(|q| (q, 0)))
            .expect("CMAA2 enabled must produce output texture");
        ctx.queue.submit([enc.finish()]);
        v
    };
    let _ = eo_render::hitch::take();
    {
        let mut enc = d.create_command_encoder(&Default::default());
        let _ = pass
            .encode(&mut enc, &src_view, (TW, TH), qs.as_ref().map(|q| (q, 0)))
            .expect("second CMAA2 encode");
        ctx.queue.submit([enc.finish()]);
    }
    let snap = eo_render::hitch::take();
    assert_eq!(snap.marks[eo_render::hitch::Mark::BindGroupCreated as usize], 0, "steady-state CMAA2 must allocate 0 bind groups");
    assert!(pass.bytes() >= (TW * TH * 12) as u64);

    let out = read_rgba16f(&ctx, out_view.texture());
    assert_eq!(out.len(), src_roundtrip.len());

    // Zero NaN/Inf/negative pixels and 100% verbatim `.a` preservation everywhere.
    for (i, (s, o)) in src_roundtrip.iter().zip(out.iter()).enumerate() {
        for c in 0..3 {
            assert!(o[c].is_finite() && o[c] >= 0.0, "pixel {i} channel {c} invalid: {}", o[c]);
        }
        assert_eq!(o[3].to_bits(), s[3].to_bits(), "pixel {i} alpha must be preserved verbatim");
    }

    // Flat interior patch must stay bit-exact.
    for y in 6..18 {
        for x in 6..18 {
            let i = idx(x, y);
            assert_eq!(out[i], src_roundtrip[i], "flat interior ({x},{y}) must stay bit-exact");
        }
    }

    // 1-px vertical and horizontal strokes must stay bit-exact (zero smearing of fine lines/text).
    for y in 6..22 {
        let i = idx(26, y);
        assert_eq!(out[i], src_roundtrip[i], "1-px vertical stroke (26,{y}) must stay bit-exact");
    }
    for x in 6..22 {
        let i = idx(x, 28);
        assert_eq!(out[i], src_roundtrip[i], "1-px horizontal stroke ({x},28) must stay bit-exact");
    }

    // 90-deg rectangle interior and corners must stay sharp (U-shape protection).
    for y in 36..52 {
        for x in 4..16 {
            let i = idx(x, y);
            assert_eq!(out[i], src_roundtrip[i], "90-deg box ({x},{y}) must stay bit-exact");
        }
    }

    // Shallow 1/4 diagonal staircase must have smooth intermediate blended pixels strictly inside (bg, hi).
    let mut shallow_blended = 0usize;
    for y in 8..20 {
        for x in 36..58 {
            let r = out[idx(x, y)][0];
            if r > 0.07 && r < 1.90 {
                shallow_blended += 1;
            }
        }
    }
    assert!(shallow_blended >= 10, "shallow 1/4 diagonal staircase must be smoothly anti-aliased (got {shallow_blended} blended px)");

    // 45-degree diagonal staircase must also smooth cleanly without over-blurring.
    let mut diag45_blended = 0usize;
    for y in 36..58 {
        for x in 36..58 {
            let r = out[idx(x, y)][0];
            if r > 0.07 && r < 1.90 {
                diag45_blended += 1;
            }
        }
    }
    assert!(diag45_blended >= 12, "45-deg diagonal staircase must be smoothly anti-aliased (got {diag45_blended} blended px)");

    if let Some(e) = pollster::block_on(scope.pop()) {
        panic!("CMAA2 GPU validation error: {e}");
    }
}

#[test]
fn gpu_ssaa_renders_1_5x_and_2_0x_across_tsr_taa_and_off_cleanly() {
    let ctx = ctx();
    let d = &ctx.device;
    let scope = d.push_error_scope(wgpu::ErrorFilter::Validation);

    // 1. Medium default (`render_scale == 1.0`, `ShaderFeatures::NONE` vs `ALL`): bit-identical, zero scaled depth.
    {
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
                assert!(r.look.scaled_depth_view().is_none(), "medium 1.0x must not allocate scaled depth");
                let hdr = r.look.hdr_target(W, H);
                assert_eq!((hdr.texture().width(), hdr.texture().height()), (W, H));
                read_texture_bytes(&ctx, hdr.texture(), 8)
            })
        };
        assert_eq!(run(&full, ShaderFeatures::ALL), run(&lean, ShaderFeatures::NONE), "medium 1.0x must remain bit-identical");
    }

    // 2. Gameplay SSAA 1.5x (288x162) and 2.0x (384x216) across TSR, TAA, and Off+CMAA2.
    {
        let mut opts = LookOptions {
            ao: false,
            lighting: LightingOptions::OFF,
            sky: SkyOptions {
                tsr: true,
                taa: true,
                taa_polish: true,
                motion_vectors: true,
                render_scale: 1.5,
                ..SkyOptions::default()
            },
            ..LookOptions::default()
        };
        let f = ShaderFeatures::of(&opts, false, false, false);
        assert!(f.ssaa && f.tsr && f.taau);
        let mut r = build_scene(&ctx, f, opts);
        let cmaa2 = Cmaa2Pass::new(d);

        look::with_shader_features(f, || {
            let (out, ov) = make_out_target(d);
            let targets = Targets::new(d, W, H, wgpu::TextureFormat::Rgba8UnormSrgb, 1);
            let cam = Camera::new(Vec3::new(0.0, 12.0, 22.0), 0.0, -0.35, W as f32 / H as f32);

            let cases = [
                ("ssaa-1.5x-tsr", 1.5_f32, true, true, false, (288_u32, 162_u32)),
                ("ssaa-1.5x-taa", 1.5_f32, true, false, false, (288_u32, 162_u32)),
                ("ssaa-1.5x-cmaa2-off-taa", 1.5_f32, false, false, true, (288_u32, 162_u32)),
                ("ssaa-2.0x-tsr", 2.0_f32, true, true, false, (384_u32, 216_u32)),
                ("ssaa-2.0x-off-taa", 2.0_f32, false, false, false, (384_u32, 216_u32)),
            ];

            for (label, scale, taa, tsr, use_cmaa2, expected_render) in cases {
                opts.sky.render_scale = scale;
                opts.sky.taa = taa;
                opts.sky.tsr = tsr;
                opts.sky.cmaa2 = use_cmaa2;
                r.look.set_options(d, opts);

                for _ in 0..3 {
                    r.update(&ctx.queue, &cam);
                    let mut enc = d.create_command_encoder(&Default::default());
                    r.encode(&mut enc, &ov, None, &targets.depth, None);
                    ctx.queue.submit([enc.finish()]);
                }

                assert_eq!(r.look.render_size(), expected_render, "{label}: render_size mismatch");
                let sd = r.look.scaled_depth_view().expect("SSAA must allocate scaled depth");
                assert_eq!((sd.texture().width(), sd.texture().height()), expected_render, "{label}: scaled depth dims");

                let rgba = read_texture_bytes(&ctx, &out, 4);
                assert!(rgba.chunks(4).any(|p| p[0] > 4 || p[1] > 4 || p[2] > 4), "{label}: output must be non-black");

                // Resolved HDR target is at native output resolution with zero NaN/Inf.
                let resolved = r.look.resolved_view().expect("SSAA resolve must populate resolved_view");
                assert_eq!((resolved.texture().width(), resolved.texture().height()), (W, H), "{label}: resolved dims");
                let hdr_px = read_rgba16f(&ctx, resolved.texture());
                assert!(
                    hdr_px.iter().all(|p| p[0].is_finite() && p[1].is_finite() && p[2].is_finite() && p[0] >= 0.0 && p[1] >= 0.0 && p[2] >= 0.0),
                    "{label}: resolved HDR must contain zero NaN/Inf/negative pixels"
                );

                // Exercise CMAA2 directly on top of the SSAA 1.5x non-TAA resolved HDR frame.
                if use_cmaa2 {
                    cmaa2.update(&ctx.queue, (W, H), Cmaa2Params { enabled: true, exposure: r.look.current_exposure(), ..Default::default() });
                    let mut enc = d.create_command_encoder(&Default::default());
                    let cmaa_out = cmaa2.encode(&mut enc, &resolved, (W, H), None).expect("CMAA2 on SSAA resolved HDR");
                    ctx.queue.submit([enc.finish()]);
                    let cmaa_px = read_rgba16f(&ctx, cmaa_out.texture());
                    assert!(
                        cmaa_px.iter().all(|p| p[0].is_finite() && p[1].is_finite() && p[2].is_finite()),
                        "{label}: CMAA2 over SSAA must contain zero NaN/Inf"
                    );
                }
            }
        });
    }

    if let Some(e) = pollster::block_on(scope.pop()) {
        panic!("SSAA GPU validation error: {e}");
    }
}
