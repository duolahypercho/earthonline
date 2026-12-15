//! Native Apple MetalFX Temporal Scaler (`--metalfx`) WGSL/MSL validation and live GPU tests.

use eo_render::look::{self, ShaderFeatures};
use eo_render::metalfx::{self, MetalFxParams};
use eo_render::wgpu;
use wgpu::naga;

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

#[test]
fn metalfx_prep_wgsl_validates_for_none_and_all_features() {
    for (label, sf) in [("NONE", ShaderFeatures::NONE), ("ALL", ShaderFeatures::ALL)] {
        let src = look::with_shader_features(sf, metalfx::shader_source);
        validate_wgsl_msl(&format!("metalfx_prep.wgsl ({label})"), &src);
    }
}

#[test]
fn metalfx_jitter_and_drs_math() {
    // Camera projection adds +jitter.x*w in clip X (+right) and +jitter.y*w in clip Y (+up -> -down in Metal).
    let j = metalfx::jitter_offset_px([2.0 / 1920.0 * 0.375, 2.0 / 1080.0 * 0.25], (1920, 1080));
    assert!((j[0] - 0.375).abs() < 1e-5, "jitter x mismatch: {}", j[0]);
    assert!((j[1] + 0.25).abs() < 1e-5, "jitter y mismatch: {}", j[1]);

    let (lo, hi) = metalfx::drs_scale_bounds(0.50, 1.0, 3.0);
    assert!((lo - 1.0).abs() < 1e-6);
    assert!(hi >= 2.05 && hi <= 3.0);
    assert_eq!(metalfx::clamp_content_size((960, 540), (1920, 1080), (1920, 1080), lo, hi), (960, 540));

    let def = MetalFxParams::default();
    assert!(def.reset);
    assert!(!def.drs_enabled);
}

#[cfg(target_vendor = "apple")]
mod gpu {
    use eo_render::camera::Camera;
    use eo_render::look::LOOK_UNIFORM_BYTES;
    use eo_render::metalfx::{self, MetalFxParams, MetalFxPass};
    use eo_render::{GpuContext, GpuOptions, read_mapped, wgpu};
    use glam::Vec3;

    fn ctx() -> GpuContext {
        let opts = GpuOptions::default();
        GpuContext::new(GpuContext::create_instance(&opts), None, opts).expect("a GPU adapter is required")
    }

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

    fn halton(mut i: u32, b: u32) -> f32 {
        let mut f = 1.0f32;
        let mut r = 0.0f32;
        while i > 0 {
            f /= b as f32;
            r += f * (i % b) as f32;
            i /= b;
        }
        r
    }

    fn make_tex(d: &wgpu::Device, label: &str, size: (u32, u32), format: wgpu::TextureFormat, usage: wgpu::TextureUsages) -> (wgpu::Texture, wgpu::TextureView) {
        let tex = d.create_texture(&wgpu::TextureDescriptor {
            label: Some(label),
            size: wgpu::Extent3d { width: size.0, height: size.1, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage,
            view_formats: &[],
        });
        let view = tex.create_view(&Default::default());
        (tex, view)
    }

    fn make_depth_tex(d: &wgpu::Device, label: &str, size: (u32, u32)) -> (wgpu::Texture, wgpu::TextureView) {
        make_tex(
            d,
            label,
            size,
            wgpu::TextureFormat::Depth32Float,
            wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
        )
    }

    /// Tiny depth-only writer so tests populate `Depth32Float` cleanly via a RenderPass
    /// (WebGPU forbids `Queue::write_texture` onto depth formats).
    struct DepthWriter {
        pipe: wgpu::RenderPipeline,
        buf: wgpu::Buffer,
        bg: wgpu::BindGroup,
    }

    impl DepthWriter {
        fn new(d: &wgpu::Device) -> Self {
            let bgl = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("mfx-depth-writer-bgl"),
                entries: &[wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                }],
            });
            let src = r#"
                @group(0) @binding(0) var<uniform> z_val: vec4<f32>;
                @vertex fn vs(@builtin(vertex_index) vi: u32) -> @builtin(position) vec4<f32> {
                    let x = f32(i32(vi & 1u) * 4 - 1);
                    let y = f32(i32(vi >> 1u) * 4 - 1);
                    return vec4<f32>(x, y, z_val.x, 1.0);
                }
            "#;
            let module = d.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("mfx-depth-writer"),
                source: wgpu::ShaderSource::Wgsl(src.into()),
            });
            let pl = d.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("mfx-depth-writer-pl"),
                bind_group_layouts: &[Some(&bgl)],
                immediate_size: 0,
            });
            let pipe = d.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("mfx-depth-writer"),
                layout: Some(&pl),
                vertex: wgpu::VertexState {
                    module: &module,
                    entry_point: Some("vs"),
                    compilation_options: Default::default(),
                    buffers: &[],
                },
                fragment: None,
                primitive: wgpu::PrimitiveState::default(),
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: wgpu::TextureFormat::Depth32Float,
                    depth_write_enabled: Some(true),
                    depth_compare: Some(wgpu::CompareFunction::Always),
                    stencil: wgpu::StencilState::default(),
                    bias: wgpu::DepthBiasState::default(),
                }),
                multisample: wgpu::MultisampleState::default(),
                multiview_mask: None,
                cache: None,
            });
            let buf = d.create_buffer(&wgpu::BufferDescriptor {
                label: Some("mfx-depth-writer-u"),
                size: 16,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let bg = d.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("mfx-depth-writer-bg"),
                layout: &bgl,
                entries: &[wgpu::BindGroupEntry { binding: 0, resource: buf.as_entire_binding() }],
            });
            Self { pipe, buf, bg }
        }

        fn fill(&self, enc: &mut wgpu::CommandEncoder, q: &wgpu::Queue, view: &wgpu::TextureView, bg_depth: f32, fg_rect: Option<(u32, u32, u32, u32, f32)>) {
            if let Some((_, _, _, _, fg_z)) = fg_rect {
                q.write_buffer(&self.buf, 0, bytemuck::bytes_of(&[fg_z, 0.0f32, 0.0, 0.0]));
            }
            let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("mfx-test-depth-fill"),
                color_attachments: &[],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view,
                    depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(bg_depth), store: wgpu::StoreOp::Store }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            if let Some((x, y, w, h, _)) = fg_rect {
                pass.set_pipeline(&self.pipe);
                pass.set_bind_group(0, &self.bg, &[]);
                pass.set_scissor_rect(x, y, w, h);
                pass.draw(0..3, 0..1);
            }
        }
    }

    fn upload_tex(q: &wgpu::Queue, tex: &wgpu::Texture, data: &[u8], bpp: u32) {
        let w = tex.width();
        let h = tex.height();
        q.write_texture(
            tex.as_image_copy(),
            data,
            wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(w * bpp), rows_per_image: Some(h) },
            wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
        );
    }

    fn write_rgba16f(q: &wgpu::Queue, tex: &wgpu::Texture, pixels: &[[f32; 4]]) {
        let mut raw = Vec::with_capacity(pixels.len() * 8);
        for p in pixels {
            for &c in p {
                raw.extend_from_slice(&f32_to_f16(c).to_le_bytes());
            }
        }
        upload_tex(q, tex, &raw, 8);
    }

    fn write_rg16f(q: &wgpu::Queue, tex: &wgpu::Texture, pixels: &[[f32; 2]]) {
        let mut raw = Vec::with_capacity(pixels.len() * 4);
        for p in pixels {
            raw.extend_from_slice(&f32_to_f16(p[0]).to_le_bytes());
            raw.extend_from_slice(&f32_to_f16(p[1]).to_le_bytes());
        }
        upload_tex(q, tex, &raw, 4);
    }

    fn write_r8unorm(q: &wgpu::Queue, tex: &wgpu::Texture, vals: &[u8]) {
        upload_tex(q, tex, vals, 1);
    }

    fn read_rgba16f(ctx: &GpuContext, tex: &wgpu::Texture) -> Vec<[f32; 4]> {
        let w = tex.width();
        let h = tex.height();
        let row = (w * 8).div_ceil(256) * 256;
        let buf = ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("metalfx-readback"),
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
        let mut out = Vec::with_capacity((w * h) as usize);
        for y in 0..h as usize {
            let line = &raw[y * row as usize..y * row as usize + (w * 8) as usize];
            for px in line.chunks_exact(8) {
                out.push([
                    f16_to_f32(u16::from_le_bytes([px[0], px[1]])),
                    f16_to_f32(u16::from_le_bytes([px[2], px[3]])),
                    f16_to_f32(u16::from_le_bytes([px[4], px[5]])),
                    f16_to_f32(u16::from_le_bytes([px[6], px[7]])),
                ]);
            }
        }
        out
    }

    /// Build minimal `Look` and `Sky` uniform buffers matching `look_common.wgsl` + `sky_common.wgsl`
    /// so `metalfx_prep.wgsl` can be exercised end-to-end with exact camera matrices.
    fn make_look_sky_bufs(d: &wgpu::Device) -> (wgpu::Buffer, wgpu::Buffer) {
        let look_buf = d.create_buffer(&wgpu::BufferDescriptor {
            label: Some("mfx-test-look"),
            size: LOOK_UNIFORM_BYTES.max(4096) as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let sky_buf = d.create_buffer(&wgpu::BufferDescriptor {
            label: Some("mfx-test-sky"),
            size: 1024,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        (look_buf, sky_buf)
    }

    fn write_look_sky(q: &wgpu::Queue, look_buf: &wgpu::Buffer, sky_buf: &wgpu::Buffer, cam: &Camera, prev_cam: &Camera) {
        let mut look_raw = vec![0u8; LOOK_UNIFORM_BYTES.max(4096)];
        let fwd = cam.forward();
        let rot = glam::camera::rh::view::look_to_mat4(Vec3::ZERO, fwd, Vec3::Y);
        let inv = (cam.proj() * rot).inverse();
        // `Look.cam_pos` @ 304, `Look.cam_fwd` @ 320, `Look.inv_view_proj` @ 336 (verified in look_common.wgsl).
        look_raw[304..320].copy_from_slice(bytemuck::bytes_of(&[cam.eye.x, cam.eye.y, cam.eye.z, 1.0f32]));
        look_raw[320..336].copy_from_slice(bytemuck::bytes_of(&[fwd.x, fwd.y, fwd.z, 0.0f32]));
        look_raw[336..400].copy_from_slice(bytemuck::bytes_of(&inv.to_cols_array_2d()));
        q.write_buffer(look_buf, 0, &look_raw);

        let mut unj_cur = *cam;
        unj_cur.jitter = [0.0, 0.0];
        let mut unj_prev = *prev_cam;
        unj_prev.jitter = [0.0, 0.0];
        let vp = unj_cur.view_proj();
        let prev_vp = unj_prev.view_proj();
        let mut sky_raw = vec![0u8; 1024];
        // `Sky.vp` @ 0, `Sky.prev_vp` @ 64, `Sky.eye` @ 128 (verified in sky_common.wgsl).
        sky_raw[0..64].copy_from_slice(bytemuck::bytes_of(&vp.to_cols_array_2d()));
        sky_raw[64..128].copy_from_slice(bytemuck::bytes_of(&prev_vp.to_cols_array_2d()));
        sky_raw[128..144].copy_from_slice(bytemuck::bytes_of(&[cam.eye.x, cam.eye.y, cam.eye.z, 0.0f32]));
        q.write_buffer(sky_buf, 0, &sky_raw);
    }

    #[test]
    fn metalfx_gpu_resolutions_1080p_native_67_and_4k_67() {
        let ctx = ctx();
        if !metalfx::supports_device(&ctx.device) {
            eprintln!("skipping: adapter does not support MTLFXTemporalScaler");
            return;
        }

        let scope = ctx.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let pass = MetalFxPass::new(&ctx.device);
        let dw = DepthWriter::new(&ctx.device);
        let has_ts = ctx.device.features().contains(wgpu::Features::TIMESTAMP_QUERY);
        let ts_qs = has_ts.then(|| {
            ctx.device.create_query_set(&wgpu::QuerySetDescriptor {
                label: Some("metalfx-test-ts"),
                ty: wgpu::QueryType::Timestamp,
                count: 6,
            })
        });
        let ts_resolve = has_ts.then(|| {
            ctx.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("metalfx-test-ts-resolve"),
                size: 48,
                usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            })
        });
        let ts_read = has_ts.then(|| {
            ctx.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("metalfx-test-ts-read"),
                size: 48,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        });

        let cases = [
            ("1080p-native", (1920u32, 1080u32), (1920u32, 1080u32)),
            ("1080p-67pct", (1286u32, 724u32), (1920u32, 1080u32)),
            ("4k-67pct", (2560u32, 1440u32), (3840u32, 2160u32)),
        ];

        for (label, in_sz, out_sz) in cases {
            let in_u = wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST;
            let out_u = wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::STORAGE_BINDING
                | wgpu::TextureUsages::RENDER_ATTACHMENT
                | wgpu::TextureUsages::COPY_SRC;
            let (col_t, col_v) = make_tex(&ctx.device, "mfx-col", in_sz, wgpu::TextureFormat::Rgba16Float, in_u);
            let (_dep_t, dep_v) = make_depth_tex(&ctx.device, "mfx-dep", in_sz);
            let (mot_t, mot_v) = make_tex(&ctx.device, "mfx-mot", in_sz, wgpu::TextureFormat::Rg16Float, in_u);
            let (rea_t, rea_v) = make_tex(&ctx.device, "mfx-rea", in_sz, wgpu::TextureFormat::R8Unorm, in_u);
            let (out_t, out_v) = make_tex(&ctx.device, "mfx-out", out_sz, wgpu::TextureFormat::Rgba16Float, out_u);

            let n = (in_sz.0 * in_sz.1) as usize;
            let mut color = vec![[0.25f32, 0.35, 0.45, 1.0]; n];
            // Place a bright HDR patch (> 1.0) in the center to prove linear HDR range preservation.
            for y in (in_sz.1 / 3)..(in_sz.1 * 2 / 3) {
                for x in (in_sz.0 / 3)..(in_sz.0 * 2 / 3) {
                    color[(y * in_sz.0 + x) as usize] = [2.4, 1.8, 1.2, 1.0];
                }
            }
            let motion = vec![[0.0f32, 0.0]; n];
            let reactive = vec![0u8; n];
            write_rgba16f(&ctx.queue, &col_t, &color);
            write_rg16f(&ctx.queue, &mot_t, &motion);
            write_r8unorm(&ctx.queue, &rea_t, &reactive);

            for frame in 0..3u32 {
                let mut enc = ctx.device.create_command_encoder(&Default::default());
                if frame == 0 {
                    dw.fill(&mut enc, &ctx.queue, &dep_v, 0.35, None);
                }
                let params = MetalFxParams {
                    active_size: in_sz,
                    out_size: out_sz,
                    jitter_ndc: [0.0, 0.0],
                    reset: frame == 0,
                    drs_enabled: false,
                    drs_min_scale: 0.5,
                };
                let ts = ts_qs.as_ref().map(|q| (q, frame * 2));
                assert!(pass.encode_raw(&mut enc, &ctx.queue, &col_v, &dep_v, &mot_v, Some(&rea_v), &out_v, params, ts), "{label}: encode_raw failed on frame {frame}");
                ctx.queue.submit([enc.finish()]);
            }

            let out_px = read_rgba16f(&ctx, &out_t);

            let gpu_ms = if let (Some(q), Some(res), Some(rd)) = (&ts_qs, &ts_resolve, &ts_read) {
                let mut ts_enc = ctx.device.create_command_encoder(&Default::default());
                ts_enc.resolve_query_set(q, 0..6, res, 0);
                ts_enc.copy_buffer_to_buffer(res, 0, rd, 0, 48);
                ctx.queue.submit([ts_enc.finish()]);
                let raw = read_mapped(&ctx, rd).unwrap();
                let period = ctx.queue.get_timestamp_period() as f64;
                let mut last_ms = 0.0;
                for f in 0..3usize {
                    let t0 = u64::from_le_bytes(raw[f * 16..f * 16 + 8].try_into().unwrap());
                    let t1 = u64::from_le_bytes(raw[f * 16 + 8..f * 16 + 16].try_into().unwrap());
                    let dt_ms = (t1 as i64 - t0 as i64) as f64 * period * 1e-6;
                    eprintln!("  {label} frame {f}: t0={t0} t1={t1} dt={dt_ms:.4}ms");
                    assert!(t0 > 0 && t1 > t0, "{label} frame {f}: invalid GPU timestamps t0={t0} t1={t1}");
                    last_ms = dt_ms;
                }
                last_ms
            } else {
                0.0
            };
            let mut non_finite = 0usize;
            let mut max_r = 0.0f32;
            let mut sum_luma = 0.0f64;
            for px in &out_px {
                if !px[0].is_finite() || !px[1].is_finite() || !px[2].is_finite() {
                    non_finite += 1;
                } else {
                    max_r = max_r.max(px[0]);
                    sum_luma += (0.2126 * px[0] + 0.7152 * px[1] + 0.0722 * px[2]) as f64;
                }
            }
            let mean_luma = sum_luma / out_px.len() as f64;
            assert_eq!(non_finite, 0, "{label}: found {non_finite} NaN/Inf pixels");
            assert!(mean_luma > 0.35 && mean_luma < 1.2, "{label}: unexpected mean luma {mean_luma:.4} (black or blown out)");
            assert!(max_r > 1.8, "{label}: HDR highlight > 1.0 was clipped/lost (max_r = {max_r:.3})");
            eprintln!("metalfx {label}: mean_luma={mean_luma:.4}, max_r={max_r:.3}, non_finite=0, gpu={gpu_ms:.3}ms");
        }

        assert_eq!(pass.cmd_errors(), 0, "unexpected Metal command buffer error during resolution test");
        let err = pollster::block_on(scope.pop());
        assert!(err.is_none(), "wgpu validation error during resolution test: {err:?}");
    }

    #[test]
    fn metalfx_gpu_motion_vector_sign_and_prep_reduces_ghosting() {
        let ctx = ctx();
        if !metalfx::supports_device(&ctx.device) {
            eprintln!("skipping: adapter does not support MTLFXTemporalScaler");
            return;
        }
        let scope = ctx.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let dw = DepthWriter::new(&ctx.device);

        let in_sz = (320u32, 180u32);
        let out_sz = (480u32, 270u32);
        let frames = 8u32;
        let vel_px = 6.0f32; // bar moves +6 input pixels right each frame
        let bar_w = 12.0f32;
        let bg_rgb = [0.05f32, 0.06, 0.08];
        let bar_rgb = [3.0f32, 2.6, 2.2];

        // 1) Direct `encode_raw` check: exact `prev_px - cur_px = (-vel_px, 0)` vs inverted `(+vel_px, 0)`.
        let run_raw = |sign: f32| -> (f64, f64) {
            let pass = MetalFxPass::new(&ctx.device);
            let in_u = wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST;
            let out_u = wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::STORAGE_BINDING
                | wgpu::TextureUsages::RENDER_ATTACHMENT
                | wgpu::TextureUsages::COPY_SRC;
            let (col_t, col_v) = make_tex(&ctx.device, "mv-col", in_sz, wgpu::TextureFormat::Rgba16Float, in_u);
            let (_dep_t, dep_v) = make_depth_tex(&ctx.device, "mv-dep", in_sz);
            let (mot_t, mot_v) = make_tex(&ctx.device, "mv-mot", in_sz, wgpu::TextureFormat::Rg16Float, in_u);
            let (out_t, out_v) = make_tex(&ctx.device, "mv-out", out_sz, wgpu::TextureFormat::Rgba16Float, out_u);

            let n = (in_sz.0 * in_sz.1) as usize;
            let mut color = vec![[0.0f32; 4]; n];
            let mut motion = vec![[0.0f32; 2]; n];

            for f in 0..frames {
                let x0 = 60.0 + f as f32 * vel_px;
                let x1 = x0 + bar_w;
                for y in 0..in_sz.1 {
                    for x in 0..in_sz.0 {
                        let i = (y * in_sz.0 + x) as usize;
                        let cx = x as f32 + 0.5;
                        let on_bar = cx >= x0 && cx < x1 && y >= 30 && y < 150;
                        if on_bar {
                            color[i] = [bar_rgb[0], bar_rgb[1], bar_rgb[2], 1.0];
                            motion[i] = [sign * (-vel_px), 0.0];
                        } else {
                            color[i] = [bg_rgb[0], bg_rgb[1], bg_rgb[2], 1.0];
                            motion[i] = [0.0, 0.0];
                        }
                    }
                }
                write_rgba16f(&ctx.queue, &col_t, &color);
                write_rg16f(&ctx.queue, &mot_t, &motion);

                let mut enc = ctx.device.create_command_encoder(&Default::default());
                // Reverse-Z: foreground moving bar depth `0.50` > background `0.05`.
                dw.fill(&mut enc, &ctx.queue, &dep_v, 0.05, Some((x0 as u32, 30, bar_w as u32, 120, 0.50)));
                let params = MetalFxParams {
                    active_size: in_sz,
                    out_size: out_sz,
                    jitter_ndc: [0.0, 0.0],
                    reset: f == 0,
                    drs_enabled: false,
                    drs_min_scale: 0.5,
                };
                assert!(pass.encode_raw(&mut enc, &ctx.queue, &col_v, &dep_v, &mot_v, None, &out_v, params, None));
                ctx.queue.submit([enc.finish()]);
            }

            let out = read_rgba16f(&ctx, &out_t);
            let scale_x = out_sz.0 as f32 / in_sz.0 as f32;
            let last_x0 = (60.0 + (frames - 1) as f32 * vel_px) * scale_x;
            let last_x1 = last_x0 + bar_w * scale_x;
            let mut sq_all = 0.0f64;
            let mut cnt_all = 0usize;
            let mut sq_wake = 0.0f64;
            let mut cnt_wake = 0usize;
            for y in 60..210u32 {
                for x in 80..320u32 {
                    let px = out[(y * out_sz.0 + x) as usize];
                    assert!(px[0].is_finite() && px[1].is_finite() && px[2].is_finite());
                    let cx = x as f32 + 0.5;
                    let gt = if cx >= last_x0 && cx < last_x1 { bar_rgb[0] } else { bg_rgb[0] };
                    let diff = (px[0] - gt) as f64;
                    sq_all += diff * diff;
                    cnt_all += 1;
                    // Trailing wake: 2..28 output px strictly behind the bar's left edge.
                    if cx >= last_x0 - 28.0 && cx < last_x0 - 2.0 {
                        sq_wake += diff * diff;
                        cnt_wake += 1;
                    }
                }
            }
            assert_eq!(pass.cmd_errors(), 0, "unexpected Metal command buffer error during raw MV test");
            ((sq_all / cnt_all as f64).sqrt(), (sq_wake / cnt_wake as f64).sqrt())
        };

        let (rms_exact, wake_exact) = run_raw(1.0);
        let (rms_invert, wake_invert) = run_raw(-1.0);
        eprintln!(
            "metalfx MV sign (raw): exact rms={rms_exact:.4} wake={wake_exact:.4} vs inverted rms={rms_invert:.4} wake={wake_invert:.4}"
        );
        assert!(
            rms_exact < rms_invert * 0.85,
            "exact MVs must beat inverted MVs: exact_rms={rms_exact:.4} vs inverted_rms={rms_invert:.4}"
        );
        assert!(
            wake_exact < wake_invert * 0.5,
            "exact MVs must reduce trailing ghosting wake: exact_wake={wake_exact:.4} vs inverted_wake={wake_invert:.4}"
        );

        // 2) End-to-end `MetalFxPass::encode` via `metalfx_prep.wgsl` with Earth Online's `sky-velocity`
        //    encoding (`cur_uv - prev_uv` for dynamic bar, `VEL_NONE = 65000` for static background,
        //    `2000 + reactive * 1000` for reactive band) + real `Look`/`Sky` uniform buffers.
        let run_prep = |sign: f32| -> (f64, f64) {
            let pass = MetalFxPass::new(&ctx.device);
            let (look_buf, sky_buf) = make_look_sky_bufs(&ctx.device);
            let cam = Camera::new(Vec3::new(0.0, 20.0, 0.0), 0.0, 0.0, in_sz.0 as f32 / in_sz.1 as f32);
            write_look_sky(&ctx.queue, &look_buf, &sky_buf, &cam, &cam);

            let in_u = wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST;
            let out_u = wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::STORAGE_BINDING
                | wgpu::TextureUsages::RENDER_ATTACHMENT
                | wgpu::TextureUsages::COPY_SRC;
            let (col_t, col_v) = make_tex(&ctx.device, "prep-col", in_sz, wgpu::TextureFormat::Rgba16Float, in_u);
            let (_dep_t, dep_v) = make_depth_tex(&ctx.device, "prep-dep", in_sz);
            let (vel_t, vel_v) = make_tex(&ctx.device, "prep-vel", in_sz, wgpu::TextureFormat::Rg16Float, in_u);
            let (out_t, out_v) = make_tex(&ctx.device, "prep-out", out_sz, wgpu::TextureFormat::Rgba16Float, out_u);

            let n = (in_sz.0 * in_sz.1) as usize;
            let mut color = vec![[0.0f32; 4]; n];
            let mut vel = vec![[65000.0f32, 0.0]; n]; // VEL_NONE

            for f in 0..frames {
                let x0 = 60.0 + f as f32 * vel_px;
                let x1 = x0 + bar_w;
                for y in 0..in_sz.1 {
                    for x in 0..in_sz.0 {
                        let i = (y * in_sz.0 + x) as usize;
                        let cx = x as f32 + 0.5;
                        let on_bar = cx >= x0 && cx < x1 && y >= 30 && y < 150;
                        if on_bar {
                            color[i] = [bar_rgb[0], bar_rgb[1], bar_rgb[2], 1.0];
                            // Earth Online `sky-velocity`: `cur_uv - prev_uv` = `(+vel_px / W, 0)`.
                            vel[i] = [sign * (vel_px / in_sz.0 as f32), 0.0];
                        } else if y < 16 {
                            // Water/rain reactive sentinel (`2000 + reactive * 1000`, reactive = 0.75).
                            color[i] = [0.2, 0.3, 0.4, 1.0];
                            vel[i] = [2750.0, 0.0];
                        } else {
                            color[i] = [bg_rgb[0], bg_rgb[1], bg_rgb[2], 1.0];
                            vel[i] = [65000.0, 0.0];
                        }
                    }
                }
                write_rgba16f(&ctx.queue, &col_t, &color);
                write_rg16f(&ctx.queue, &vel_t, &vel);

                let mut enc = ctx.device.create_command_encoder(&Default::default());
                dw.fill(&mut enc, &ctx.queue, &dep_v, 0.05, Some((x0 as u32, 30, bar_w as u32, 120, 0.50)));
                let params = MetalFxParams {
                    active_size: in_sz,
                    out_size: out_sz,
                    jitter_ndc: [0.0, 0.0],
                    reset: f == 0,
                    drs_enabled: false,
                    drs_min_scale: 0.5,
                };
                assert!(pass.encode(&mut enc, &ctx.queue, &col_v, &dep_v, &vel_v, &out_v, &look_buf, &sky_buf, params, None));
                ctx.queue.submit([enc.finish()]);
            }

            let out = read_rgba16f(&ctx, &out_t);
            let scale_x = out_sz.0 as f32 / in_sz.0 as f32;
            let last_x0 = (60.0 + (frames - 1) as f32 * vel_px) * scale_x;
            let last_x1 = last_x0 + bar_w * scale_x;
            let mut sq_all = 0.0f64;
            let mut cnt_all = 0usize;
            let mut sq_wake = 0.0f64;
            let mut cnt_wake = 0usize;
            for y in 60..210u32 {
                for x in 80..320u32 {
                    let px = out[(y * out_sz.0 + x) as usize];
                    assert!(px[0].is_finite() && px[1].is_finite() && px[2].is_finite());
                    let cx = x as f32 + 0.5;
                    let gt = if cx >= last_x0 && cx < last_x1 { bar_rgb[0] } else { bg_rgb[0] };
                    let diff = (px[0] - gt) as f64;
                    sq_all += diff * diff;
                    cnt_all += 1;
                    if cx >= last_x0 - 28.0 && cx < last_x0 - 2.0 {
                        sq_wake += diff * diff;
                        cnt_wake += 1;
                    }
                }
            }
            assert_eq!(pass.cmd_errors(), 0, "unexpected Metal command buffer error during raw MV test");
            ((sq_all / cnt_all as f64).sqrt(), (sq_wake / cnt_wake as f64).sqrt())
        };

        let (prep_rms_exact, prep_wake_exact) = run_prep(1.0);
        let (prep_rms_invert, prep_wake_invert) = run_prep(-1.0);
        eprintln!(
            "metalfx MV sign (prep): exact rms={prep_rms_exact:.4} wake={prep_wake_exact:.4} vs inverted rms={prep_rms_invert:.4} wake={prep_wake_invert:.4}"
        );
        assert!(
            prep_rms_exact < prep_rms_invert * 0.85,
            "metalfx_prep exact MVs must beat inverted MVs: exact={prep_rms_exact:.4} vs inverted={prep_rms_invert:.4}"
        );
        assert!(
            prep_wake_exact < prep_wake_invert * 0.5,
            "metalfx_prep exact MVs must cut trailing ghosting wake: exact={prep_wake_exact:.4} vs inverted={prep_wake_invert:.4}"
        );

        let err = pollster::block_on(scope.pop());
        assert!(err.is_none(), "wgpu validation error during MV sign test: {err:?}");
    }

    #[test]
    fn metalfx_gpu_subpixel_jitter_sign_and_convergence() {
        let ctx = ctx();
        if !metalfx::supports_device(&ctx.device) {
            eprintln!("skipping: adapter does not support MTLFXTemporalScaler");
            return;
        }
        let scope = ctx.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let dw = DepthWriter::new(&ctx.device);

        let in_sz = (160u32, 90u32);
        let out_sz = (320u32, 180u32);
        let frames = 16u32;

        // Slightly tilted high-contrast diagonal edge (and a thin tilted bright wire) in normalized UV.
        let sample_scene = |u: f32, v: f32| -> f32 {
            let d_edge = (u - 0.5) * 0.94 + (v - 0.5) * 0.34;
            let on_half = d_edge > 0.0;
            let d_stripe = ((u - 0.28) * 0.88 - (v - 0.5) * 0.47).abs();
            let on_stripe = d_stripe < 0.004;
            if on_half || on_stripe { 1.6 } else { 0.08 }
        };

        // 8x8 supersampled analytical ground truth at `out_sz`.
        let mut gt = vec![0.0f32; (out_sz.0 * out_sz.1) as usize];
        for y in 0..out_sz.1 {
            for x in 0..out_sz.0 {
                let mut acc = 0.0f32;
                for sy in 0..8 {
                    for sx in 0..8 {
                        let u = (x as f32 + (sx as f32 + 0.5) / 8.0) / out_sz.0 as f32;
                        let v = (y as f32 + (sy as f32 + 0.5) / 8.0) / out_sz.1 as f32;
                        acc += sample_scene(u, v);
                    }
                }
                gt[(y * out_sz.0 + x) as usize] = acc / 64.0;
            }
        }

        // Baseline: raw unjittered nearest upsample (zero AA).
        let mut raw_sq = 0.0f64;
        let mut raw_cnt = 0usize;
        for y in 16..(out_sz.1 - 16) {
            for x in 16..(out_sz.0 - 16) {
                let ix = x / 2;
                let iy = y / 2;
                let u = (ix as f32 + 0.5) / in_sz.0 as f32;
                let v = (iy as f32 + 0.5) / in_sz.1 as f32;
                let d = (sample_scene(u, v) - gt[(y * out_sz.0 + x) as usize]) as f64;
                raw_sq += d * d;
                raw_cnt += 1;
            }
        }
        let rms_raw = (raw_sq / raw_cnt as f64).sqrt();

        let run_jitter = |sign: f32| -> f64 {
            let pass = MetalFxPass::new(&ctx.device);
            let in_u = wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST;
            let out_u = wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::STORAGE_BINDING
                | wgpu::TextureUsages::RENDER_ATTACHMENT
                | wgpu::TextureUsages::COPY_SRC;
            let (col_t, col_v) = make_tex(&ctx.device, "jit-col", in_sz, wgpu::TextureFormat::Rgba16Float, in_u);
            let (_dep_t, dep_v) = make_depth_tex(&ctx.device, "jit-dep", in_sz);
            let (mot_t, mot_v) = make_tex(&ctx.device, "jit-mot", in_sz, wgpu::TextureFormat::Rg16Float, in_u);
            let (out_t, out_v) = make_tex(&ctx.device, "jit-out", out_sz, wgpu::TextureFormat::Rgba16Float, out_u);

            let n = (in_sz.0 * in_sz.1) as usize;
            let motion = vec![[0.0f32, 0.0]; n];
            write_rg16f(&ctx.queue, &mot_t, &motion);

            let mut color = vec![[0.0f32; 4]; n];
            for f in 0..frames {
                let hx = halton(f + 1, 2) - 0.5;
                let hy = halton(f + 1, 3) - 0.5;
                let jitter_ndc = [2.0 * hx / in_sz.0 as f32, 2.0 * hy / in_sz.1 as f32];
                let dx_px = jitter_ndc[0] * 0.5 * in_sz.0 as f32;
                let dy_px = -jitter_ndc[1] * 0.5 * in_sz.1 as f32;

                for y in 0..in_sz.1 {
                    for x in 0..in_sz.0 {
                        let u = (x as f32 + 0.5 - dx_px) / in_sz.0 as f32;
                        let v = (y as f32 + 0.5 - dy_px) / in_sz.1 as f32;
                        let val = sample_scene(u, v);
                        color[(y * in_sz.0 + x) as usize] = [val, val, val, 1.0];
                    }
                }
                write_rgba16f(&ctx.queue, &col_t, &color);

                let mut enc = ctx.device.create_command_encoder(&Default::default());
                if f == 0 {
                    dw.fill(&mut enc, &ctx.queue, &dep_v, 0.40, None);
                }
                let params = MetalFxParams {
                    active_size: in_sz,
                    out_size: out_sz,
                    jitter_ndc: [sign * jitter_ndc[0], sign * jitter_ndc[1]],
                    reset: f == 0,
                    drs_enabled: false,
                    drs_min_scale: 0.5,
                };
                assert!(pass.encode_raw(&mut enc, &ctx.queue, &col_v, &dep_v, &mot_v, None, &out_v, params, None));
                ctx.queue.submit([enc.finish()]);
            }

            let out = read_rgba16f(&ctx, &out_t);
            let mut sq = 0.0f64;
            let mut cnt = 0usize;
            for y in 16..(out_sz.1 - 16) {
                for x in 16..(out_sz.0 - 16) {
                    let px = out[(y * out_sz.0 + x) as usize];
                    assert!(px[0].is_finite());
                    let d = (px[0] - gt[(y * out_sz.0 + x) as usize]) as f64;
                    sq += d * d;
                    cnt += 1;
                }
            }
            assert_eq!(pass.cmd_errors(), 0, "unexpected Metal command buffer error during jitter test");
            (sq / cnt as f64).sqrt()
        };

        let rms_exact = run_jitter(1.0);
        let rms_invert = run_jitter(-1.0);
        eprintln!("metalfx jitter convergence: raw={rms_raw:.4}, exact={rms_exact:.4}, inverted={rms_invert:.4}");
        assert!(
            rms_exact < rms_raw * 0.5,
            "exact jittered MetalFX must converge cleaner than raw un-antialiased input: exact={rms_exact:.4} vs raw={rms_raw:.4}"
        );
        assert!(
            rms_exact < rms_invert * 0.5,
            "exact jitter sign must beat inverted jitter sign: exact={rms_exact:.4} vs inverted={rms_invert:.4}"
        );

        let err = pollster::block_on(scope.pop());
        assert!(err.is_none(), "wgpu validation error during jitter test: {err:?}");
    }

    #[test]
    fn metalfx_gpu_drs_dynamic_content_size_zero_reallocation() {
        let ctx = ctx();
        if !metalfx::supports_device(&ctx.device) {
            eprintln!("skipping: adapter does not support MTLFXTemporalScaler");
            return;
        }
        let scope = ctx.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let dw = DepthWriter::new(&ctx.device);

        let alloc = (1280u32, 720u32);
        let pass = MetalFxPass::new(&ctx.device);
        let (look_buf, sky_buf) = make_look_sky_bufs(&ctx.device);
        let cam = Camera::new(Vec3::new(0.0, 20.0, 0.0), 0.0, 0.0, alloc.0 as f32 / alloc.1 as f32);
        write_look_sky(&ctx.queue, &look_buf, &sky_buf, &cam, &cam);

        let in_u = wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST;
        let out_u = wgpu::TextureUsages::TEXTURE_BINDING
            | wgpu::TextureUsages::STORAGE_BINDING
            | wgpu::TextureUsages::RENDER_ATTACHMENT
            | wgpu::TextureUsages::COPY_SRC;
        let (col_t, col_v) = make_tex(&ctx.device, "drs-col", alloc, wgpu::TextureFormat::Rgba16Float, in_u);
        let (_dep_t, dep_v) = make_depth_tex(&ctx.device, "drs-dep", alloc);
        let (vel_t, vel_v) = make_tex(&ctx.device, "drs-vel", alloc, wgpu::TextureFormat::Rg16Float, in_u);
        let (out_t, out_v) = make_tex(&ctx.device, "drs-out", alloc, wgpu::TextureFormat::Rgba16Float, out_u);

        let n = (alloc.0 * alloc.1) as usize;
        write_rgba16f(&ctx.queue, &col_t, &vec![[0.6f32, 0.8, 1.1, 1.0]; n]);
        write_rg16f(&ctx.queue, &vel_t, &vec![[65000.0f32, 0.0]; n]);

        let steps = [
            (1280u32, 720u32),
            (1088, 612),
            (960, 540),
            (854, 480),
            (640, 360),
            (800, 450),
            (1024, 576),
            (1280, 720),
        ];

        // Also exercises `encode_buffered` (single `queue.submit` per frame for `--split-finish` parity).
        for (idx, &active) in steps.iter().enumerate() {
            let mut enc = ctx.device.create_command_encoder(&Default::default());
            if idx == 0 {
                dw.fill(&mut enc, &ctx.queue, &dep_v, 0.40, None);
            }
            let params = MetalFxParams {
                active_size: active,
                out_size: alloc,
                jitter_ndc: [0.0, 0.0],
                reset: idx == 0,
                drs_enabled: true,
                drs_min_scale: 0.50,
            };
            let mut cbs = Vec::with_capacity(3);
            assert!(
                pass.encode_buffered(&mut enc, &ctx.queue, &col_v, &dep_v, &vel_v, &out_v, &look_buf, &sky_buf, params, None, &mut cbs),
                "DRS encode_buffered failed at step {idx} ({active:?})"
            );
            cbs.push(enc.finish());
            ctx.queue.submit(cbs);
            assert_eq!(pass.scaler_creations(), 1, "DRS step {idx} ({active:?}) reallocated MTLFXTemporalScaler!");
            assert_eq!(pass.prep_allocations(), 1, "DRS step {idx} ({active:?}) reallocated prep textures!");
        }

        let expected_bytes = 48 + (alloc.0 as u64) * (alloc.1 as u64) * 5;
        assert_eq!(pass.bytes(), expected_bytes, "steady-state prep bytes mismatch");

        let out_px = read_rgba16f(&ctx, &out_t);
        assert!(out_px.iter().all(|p| p[0].is_finite() && p[1].is_finite() && p[2].is_finite()));
        let mean_r: f64 = out_px.iter().map(|p| p[0] as f64).sum::<f64>() / out_px.len() as f64;
        assert!(mean_r > 0.4 && mean_r < 0.9, "unexpected DRS output mean_r={mean_r:.4}");

        assert_eq!(pass.cmd_errors(), 0, "unexpected Metal command buffer error during DRS test");
        let err = pollster::block_on(scope.pop());
        assert!(err.is_none(), "wgpu validation error during DRS test: {err:?}");
    }

    #[test]
    fn metalfx_gpu_lazy_vram_and_ssaa_guard() {
        let ctx = ctx();
        let scope = ctx.device.push_error_scope(wgpu::ErrorFilter::Validation);

        let pass = MetalFxPass::new(&ctx.device);
        assert_eq!(pass.scaler_creations(), 0);
        assert_eq!(pass.prep_allocations(), 0);
        assert_eq!(pass.bytes(), 48, "fresh MetalFxPass must allocate zero prep textures before first encode");

        // SSAA (`input > output`) must cleanly return false without creating a scaler or validation error.
        let in_u = wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST;
        let out_u = wgpu::TextureUsages::TEXTURE_BINDING
            | wgpu::TextureUsages::STORAGE_BINDING
            | wgpu::TextureUsages::RENDER_ATTACHMENT;
        let (_col_t, col_v) = make_tex(&ctx.device, "ssaa-col", (640, 360), wgpu::TextureFormat::Rgba16Float, in_u);
        let (_dep_t, dep_v) = make_depth_tex(&ctx.device, "ssaa-dep", (640, 360));
        let (_mot_t, mot_v) = make_tex(&ctx.device, "ssaa-mot", (640, 360), wgpu::TextureFormat::Rg16Float, in_u);
        let (_out_t, out_v) = make_tex(&ctx.device, "ssaa-out", (320, 180), wgpu::TextureFormat::Rgba16Float, out_u);

        let mut enc = ctx.device.create_command_encoder(&Default::default());
        let params = MetalFxParams {
            active_size: (640, 360),
            out_size: (320, 180),
            jitter_ndc: [0.0, 0.0],
            reset: true,
            drs_enabled: false,
            drs_min_scale: 0.5,
        };
        assert!(!pass.encode_raw(&mut enc, &ctx.queue, &col_v, &dep_v, &mot_v, None, &out_v, params, None));
        ctx.queue.submit([enc.finish()]);
        assert_eq!(pass.scaler_creations(), 0);

        let err = pollster::block_on(scope.pop());
        assert!(err.is_none(), "wgpu validation error during SSAA guard test: {err:?}");
    }

    #[test]
    fn metalfx_gpu_150_frame_burst_4k67_and_drs() {
        let ctx = ctx();
        if !metalfx::supports_device(&ctx.device) {
            eprintln!("skipping: adapter does not support MTLFXTemporalScaler");
            return;
        }
        let scope = ctx.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let dw = DepthWriter::new(&ctx.device);

        // Regression test for defect #123: sustained >= 150-frame unpaced bursts across 1080p
        // native, 1080p DRS (via `encode_buffered`), and 4K 67% (`2572x1448 -> 3840x2160`)
        // exceeding Apple Silicon's 128-slot ANE ring with zero `(0,0,0,0)` frames and zero
        // `ANERegion.mm` / `MTLCommandBufferStatusError` faults.
        for &(label, alloc, out_sz, drs, buffered) in &[
            ("1080p-native-160", (1920u32, 1080u32), (1920u32, 1080u32), false, false),
            ("1080p-drs-buffered-160", (1920u32, 1080u32), (1920u32, 1080u32), true, true),
            ("4k67-unpaced-160", (2572u32, 1448u32), (3840u32, 2160u32), false, false),
        ] {
            let pass = MetalFxPass::new(&ctx.device);
            let (look_buf, sky_buf) = make_look_sky_bufs(&ctx.device);
            let cam = Camera::new(Vec3::new(0.0, 20.0, 0.0), 0.0, 0.0, out_sz.0 as f32 / out_sz.1 as f32);
            write_look_sky(&ctx.queue, &look_buf, &sky_buf, &cam, &cam);

            let in_u = wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST;
            let out_u = wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::STORAGE_BINDING
                | wgpu::TextureUsages::RENDER_ATTACHMENT
                | wgpu::TextureUsages::COPY_SRC;
            let (col_t, col_v) = make_tex(&ctx.device, "b-col", alloc, wgpu::TextureFormat::Rgba16Float, in_u);
            let (_dep_t, dep_v) = make_depth_tex(&ctx.device, "b-dep", alloc);
            let (vel_t, vel_v) = make_tex(&ctx.device, "b-vel", alloc, wgpu::TextureFormat::Rg16Float, in_u);
            let (out_t, out_v) = make_tex(&ctx.device, "b-out", out_sz, wgpu::TextureFormat::Rgba16Float, out_u);

            let n = (alloc.0 * alloc.1) as usize;
            write_rgba16f(&ctx.queue, &col_t, &vec![[0.5f32, 0.6, 0.7, 1.0]; n]);
            write_rg16f(&ctx.queue, &vel_t, &vec![[65000.0f32, 0.0]; n]);

            for f in 0..160u32 {
                let mut cbs = Vec::with_capacity(3);
                if buffered && f == 0 {
                    // Exercise non-empty `out_cbs` (like `--split-finish` prior CBs) draining in order.
                    let mut pre_split = ctx.device.create_command_encoder(&Default::default());
                    dw.fill(&mut pre_split, &ctx.queue, &dep_v, 0.40, None);
                    cbs.push(pre_split.finish());
                }
                let mut enc = ctx.device.create_command_encoder(&Default::default());
                if !buffered && f == 0 {
                    dw.fill(&mut enc, &ctx.queue, &dep_v, 0.40, None);
                }
                let active = if drs {
                    let s = 0.65 + 0.35 * ((f % 10) as f32 / 9.0);
                    (((alloc.0 as f32 * s) as u32) & !1, ((alloc.1 as f32 * s) as u32) & !1)
                } else {
                    alloc
                };
                let params = MetalFxParams {
                    active_size: active,
                    out_size: out_sz,
                    jitter_ndc: [0.0, 0.0],
                    reset: f == 0 || (f % 48 == 0 && !drs),
                    drs_enabled: drs,
                    drs_min_scale: 0.50,
                };
                if buffered {
                    assert!(
                        pass.encode_buffered(&mut enc, &ctx.queue, &col_v, &dep_v, &vel_v, &out_v, &look_buf, &sky_buf, params, None, &mut cbs),
                        "{label}: encode_buffered returned false on frame {f}"
                    );
                    cbs.push(enc.finish());
                    ctx.queue.submit(cbs);
                } else {
                    assert!(
                        pass.encode(&mut enc, &ctx.queue, &col_v, &dep_v, &vel_v, &out_v, &look_buf, &sky_buf, params, None),
                        "{label}: encode returned false on frame {f}"
                    );
                    ctx.queue.submit([enc.finish()]);
                }
                if f == 0 || f == 47 || f == 95 || f == 135 || f == 159 {
                    let out_px = read_rgba16f(&ctx, &out_t);
                    let c = out_px[(out_sz.1 as usize / 2) * out_sz.0 as usize + (out_sz.0 as usize / 2)];
                    assert!(
                        c[0] > 0.3 && c[1] > 0.3 && c[2] > 0.3 && c[3] > 0.5 && c.iter().all(|v| v.is_finite()),
                        "{label} frame {f}: black/alpha-zero/non-finite center pixel {c:?}"
                    );
                    eprintln!("  {label} frame {f}: center={c:?} scalers={} errs={}", pass.scaler_creations(), pass.cmd_errors());
                }
            }
            assert_eq!(pass.scaler_creations(), 1, "{label}: scaler unexpectedly reallocated");
            assert_eq!(pass.cmd_errors(), 0, "{label}: observed Metal command buffer errors");
        }

        let err = pollster::block_on(scope.pop());
        assert!(err.is_none(), "wgpu validation error during 150-frame burst test: {err:?}");
    }
}
