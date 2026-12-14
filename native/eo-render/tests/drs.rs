//! Dynamic Resolution Scaling (`DrsController`), global negative MIP bias (`// sf:MIP_BIAS+`),
//! and zero-allocation DRS viewport sub-rect clamping (`// sf:DRS+`) integration tests.
//!
//! Registered in `tests/integration.rs` by Phase 2 integration (`mod drs;`).

use eo_render::camera::Camera;
use eo_render::drs::{DrsConfig, DrsController};
use eo_render::hitch;
use eo_render::look::{self, LightingOptions, LookOptions, ShaderFeatures};
use eo_render::perf_log::LiveGpuTimer;
use eo_render::scene::{GpuObject, ObjectKind, Vertex};
use eo_render::sky::SkyOptions;
use eo_render::{GpuContext, GpuOptions, Renderer, Targets, wgpu};
use glam::Vec3;
use wgpu::naga;

fn validate_wgsl_and_msl(label: &str, src: &str) {
    let module = naga::front::wgsl::parse_str(src)
        .unwrap_or_else(|e| panic!("{label}: WGSL parse error:\n{}", e.emit_to_string(src)));
    let info = naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::all(),
    )
    .validate(&module)
    .unwrap_or_else(|e| panic!("{label}: WGSL validation error:\n{}", e.emit_to_string(src)));
    #[cfg(target_os = "macos")]
    {
        let opts = naga::back::msl::Options {
            lang_version: (2, 4),
            ..Default::default()
        };
        naga::back::msl::write_string(&module, &info, &opts, &naga::back::msl::PipelineOptions::default())
            .unwrap_or_else(|e| panic!("{label}: MSL 2.4 translation failed: {e}"));
    }
    let _ = info;
}

#[test]
fn drs_controller_hysteresis_cooldowns_clamps_and_stability() {
    // Disabled by default (Owner Rule R36).
    let mut ctrl = DrsController::new(DrsConfig::default());
    assert!(!ctrl.enabled());
    assert_eq!(ctrl.current_scale(), 1.0);
    assert_eq!(ctrl.active_dims((1920, 1080)), (1920, 1080));
    assert_eq!(ctrl.observe_gpu_ms(30.0), None);

    // Enable 60 fps target (budget = 16.667 * 0.88 = 14.667 ms).
    ctrl.set_config(DrsConfig {
        target_fps: 60.0,
        min_scale: 0.50,
        max_scale: 1.0,
        headroom_frac: 0.88,
        telemetry: false,
    });
    assert!(ctrl.enabled());
    let budget = ctrl.stats().budget_ms;
    assert!((budget - (1000.0 / 60.0) * 0.88).abs() < 1e-6);

    // Sustained over-budget drops cleanly down to min_scale with 4-frame cooldown and <= 0.08 step.
    let mut prev = ctrl.current_scale();
    let mut last_drop_frame: Option<usize> = None;
    for f in 0usize..80 {
        if let Some(next) = ctrl.observe_gpu_ms(budget * 1.45) {
            assert!(next < prev);
            assert!(prev - next <= 0.08 + 1e-4, "down step exceeded 0.08");
            if let Some(lf) = last_drop_frame {
                assert!(f - lf >= 4, "down cooldown violated: {lf} -> {f}");
            }
            last_drop_frame = Some(f);
            prev = next;
        }
        let (aw, ah) = ctrl.active_dims((1920, 1080));
        assert_eq!(aw % 2, 0);
        assert_eq!(ah % 2, 0);
        assert!((64..=1920).contains(&aw) && (64..=1080).contains(&ah));
    }
    assert!((ctrl.current_scale() - 0.50).abs() < 1e-4);

    // Isolated single-frame spike while in headroom does not drop scale.
    for _ in 0..10 {
        ctrl.observe_gpu_ms(budget * 0.60);
    }
    let scale_before_spike = ctrl.current_scale();
    assert_eq!(ctrl.observe_gpu_ms(95.0), None);
    assert_eq!(ctrl.current_scale(), scale_before_spike);

    // Sustained headroom climbs back up to 1.0 with 24-frame cooldown and <= 0.03 step.
    let mut prev_up = ctrl.current_scale();
    let mut last_up_frame: Option<usize> = None;
    for f in 0usize..600 {
        if let Some(next) = ctrl.observe_gpu_ms(budget * 0.45) {
            assert!(next > prev_up);
            assert!(next - prev_up <= 0.03 + 1e-4, "up step exceeded 0.03");
            if let Some(lf) = last_up_frame {
                assert!(f - lf >= 24, "up cooldown violated: {lf} -> {f}");
            }
            last_up_frame = Some(f);
            prev_up = next;
        }
    }
    assert!((ctrl.current_scale() - 1.0).abs() < 1e-4);
    assert!(ctrl.stats().changes > 0);
}

#[test]
fn medium_tier_omits_mip_bias_and_drs_shader_code() {
    assert!(!ShaderFeatures::NONE.tsr && !ShaderFeatures::NONE.drs);
    assert!(!ShaderFeatures::ALL.tsr && !ShaderFeatures::ALL.drs);

    let forbidden = ["taau_grad_scale(", "drs_active_dims(", "drs_ao_dims(", "drs_clamp_uv(", "skyu.drs"];
    look::with_shader_features(ShaderFeatures::NONE, || {
        let sources = [
            ("city-none", look::city_shader_source()),
            ("ao-none", look::ao_shader_source()),
            ("ao-gi-filter-none", look::ao_gi_filter_source()),
            ("motion-blur-none", eo_render::motion_blur::shader_source()),
            ("tree-impostors-none", eo_render::tree_impostors::shader_source(false, false)),
        ];
        for (label, src) in &sources {
            for tok in forbidden {
                assert!(
                    !src.contains(tok),
                    "{label}: medium/NONE shader must not contain `{tok}`"
                );
            }
            validate_wgsl_and_msl(label, src);
        }
        let hlod = eo_render::hlod::draw_wgsl();
        for tok in forbidden {
            assert!(!hlod.contains(tok), "hlod-none: must not contain `{tok}`");
        }
    });
}

#[test]
fn mip_bias_and_drs_shaders_validate_in_wgsl_and_msl() {
    let combos = [
        (
            "tsr-only",
            ShaderFeatures { tsr: true, ..ShaderFeatures::NONE },
            true,
            false,
        ),
        (
            "taau-drs-min",
            ShaderFeatures { taau: true, drs: true, motion_blur: true, ..ShaderFeatures::NONE },
            true,
            true,
        ),
        (
            "tsr-drs-full",
            ShaderFeatures {
                tsr: true,
                taau: true,
                drs: true,
                screen_gi: true,
                screen_reflect: true,
                motion_blur: true,
                taa_polish: true,
                ..ShaderFeatures::ALL
            },
            true,
            true,
        ),
    ];

    for (tag, features, expect_mip, expect_drs) in combos {
        look::with_shader_features(features, || {
            let city = look::city_shader_source();
            assert_eq!(city.contains("taau_grad_scale("), expect_mip, "{tag}: city MIP bias");
            assert_eq!(city.contains("drs_ao_dims("), expect_drs, "{tag}: city DRS AO dims");
            validate_wgsl_and_msl(&format!("city-{tag}"), &city);

            let ao = look::ao_shader_source();
            assert_eq!(ao.contains("drs_active_dims"), expect_drs, "{tag}: ao DRS dims");
            validate_wgsl_and_msl(&format!("ao-{tag}"), &ao);

            let ao_filter = look::ao_gi_filter_source();
            assert_eq!(ao_filter.contains("drs_active_dims"), expect_drs, "{tag}: ao_gi_filter DRS dims");
            validate_wgsl_and_msl(&format!("ao-filter-{tag}"), &ao_filter);

            let mb = eo_render::motion_blur::shader_source();
            assert_eq!(mb.contains("skyu.drs"), expect_drs, "{tag}: motion_blur DRS");
            validate_wgsl_and_msl(&format!("motion-blur-{tag}"), &mb);

            let ti = eo_render::tree_impostors::shader_source(false, false);
            assert_eq!(ti.contains("look.cam_fwd.w"), expect_mip, "{tag}: tree_impostors MIP bias");
            validate_wgsl_and_msl(&format!("tree-impostors-{tag}"), &ti);

            let hlod = eo_render::hlod::draw_wgsl();
            assert_eq!(hlod.contains("taau_grad_scale("), expect_mip, "{tag}: hlod MIP bias");
        });
    }
}

fn quad_box(min: Vec3, max: Vec3, kind: ObjectKind, verts: &mut Vec<Vertex>, idx: &mut Vec<u32>, objects: &mut Vec<GpuObject>) {
    let base = verts.len() as i32;
    let first = idx.len() as u32;
    for i in 0..8 {
        let p = Vec3::new(
            if i & 1 != 0 { max.x } else { min.x },
            if i & 2 != 0 { max.y } else { min.y },
            if i & 4 != 0 { max.z } else { min.z },
        );
        verts.push(Vertex { pos: p.to_array(), normal: 0, color: 0xff80_8080 });
    }
    let faces = [[0, 1, 3, 2], [4, 6, 7, 5], [0, 4, 5, 1], [2, 3, 7, 6], [0, 2, 6, 4], [1, 5, 7, 3]];
    for f in faces {
        idx.extend_from_slice(&[f[0], f[1], f[2], f[0], f[2], f[3]]);
    }
    objects.push(GpuObject::new(kind, min.to_array(), max.to_array(), first, 36, base));
}

#[test]
fn gpu_drs_scale_steps_allocate_zero_bind_groups_and_render_cleanly() {
    let gpu_opts = GpuOptions::default();
    let ctx = GpuContext::new(GpuContext::create_instance(&gpu_opts), None, gpu_opts)
        .expect("a GPU adapter is required");
    const W: u32 = 256;
    const H: u32 = 144;

    let look_opts = LookOptions {
        ao: true,
        sky: SkyOptions {
            taa: true,
            tsr: true,
            drs_target_fps: 60.0,
            drs_min_scale: 0.50,
            ..SkyOptions::default()
        },
        lighting: LightingOptions::OFF,
        ..LookOptions::default()
    };
    let features = ShaderFeatures::of(&look_opts, false, false, false);
    assert!(features.drs && features.tsr);

    let scope = ctx.device.push_error_scope(wgpu::ErrorFilter::Validation);
    look::with_shader_features(features, || {
        let (mut v, mut i, mut o) = (vec![], vec![], vec![]);
        quad_box(Vec3::new(-60.0, -1.0, -60.0), Vec3::new(60.0, 0.0, 60.0), ObjectKind::Terrain, &mut v, &mut i, &mut o);
        quad_box(Vec3::new(-3.0, 0.0, -3.0), Vec3::new(3.0, 12.0, 3.0), ObjectKind::Building, &mut v, &mut i, &mut o);
        let mut r = Renderer::from_parts(&ctx, &v, &i, &o, wgpu::TextureFormat::Rgba8UnormSrgb, 1).unwrap();
        r.look.set_options(&ctx.device, look_opts);
        r.look.set_time_of_day(15.0);

        let out = ctx.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("drs-test-out"),
            size: wgpu::Extent3d { width: W, height: H, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8UnormSrgb,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let ov = out.create_view(&Default::default());
        let targets = Targets::new(&ctx.device, W, H, wgpu::TextureFormat::Rgba8UnormSrgb, 1);
        let cam = Camera::new(Vec3::new(0.0, 30.0, 28.0), 0.0, -0.7, W as f32 / H as f32);

        // Warmup frames so every lazy target & bind group is created once at full output size.
        for _ in 0..4 {
            r.update(&ctx.queue, &cam);
            let mut enc = ctx.device.create_command_encoder(&Default::default());
            r.encode(&mut enc, &ov, None, &targets.depth, None);
            ctx.queue.submit([enc.finish()]);
        }
        let _ = hitch::take();

        // Step DRS through 1.0 -> 0.75 -> 0.50 -> 0.85 -> 1.0 with zero bind-group allocations.
        for &scale in &[1.0_f32, 0.75, 0.50, 0.85, 1.0] {
            r.set_drs_config(DrsConfig {
                target_fps: 60.0,
                min_scale: scale,
                max_scale: scale,
                headroom_frac: 0.88,
                telemetry: false,
            });
            assert!(
                (r.drs_scale() - scale).abs() < 1e-4,
                "expected drs_scale={scale}, got {}",
                r.drs_scale()
            );
            for _ in 0..2 {
                r.update(&ctx.queue, &cam);
                let mut enc = ctx.device.create_command_encoder(&Default::default());
                r.encode(&mut enc, &ov, None, &targets.depth, None);
                ctx.queue.submit([enc.finish()]);
            }
            let trace = hitch::take();
            let bg_created = trace.marks[hitch::Mark::BindGroupCreated as usize];
            assert_eq!(
                bg_created, 0,
                "DRS scale step to {scale} created {bg_created} bind groups (must be 0)"
            );
        }

        // Also verify closed-loop GPU frame-time observation drives the scale down.
        r.set_drs_config(DrsConfig {
            target_fps: 60.0,
            min_scale: 0.50,
            max_scale: 1.0,
            headroom_frac: 0.88,
            telemetry: false,
        });
        let mut dropped = false;
        for _ in 0..10 {
            if r.observe_drs_gpu_ms(24.0).is_some() {
                dropped = true;
            }
        }
        assert!(dropped && r.drs_scale() < 1.0, "expected observe_drs_gpu_ms to reduce scale");
        assert!(r.drs_stats().changes > 0);
    });

    if let Some(err) = pollster::block_on(scope.pop()) {
        panic!("wgpu validation error during DRS scale stepping: {err}");
    }
}

#[test]
fn gpu_live_timer_decodes_nonzero_samples_and_drives_zero_alloc_drs() {
    let gpu_opts = GpuOptions::default();
    let ctx = match GpuContext::new(GpuContext::create_instance(&gpu_opts), None, gpu_opts) {
        Ok(ctx) => ctx,
        Err(e) if e.to_string().contains("no GPU adapter") => {
            eprintln!("SKIP live GPU timer DRS regression: {e}");
            return;
        }
        Err(e) => panic!("{e}"),
    };
    if !ctx.timestamps {
        eprintln!("SKIP live GPU timer DRS regression: adapter lacks TIMESTAMP_QUERY");
        return;
    }

    const W: u32 = 256;
    const H: u32 = 144;
    // Use an aggressive target (1000 fps -> 0.88 ms budget) so real GPU frame
    // durations on Metal (~1.1–3.0 ms for this scene) drive live DRS scale drops.
    let look_opts = LookOptions {
        ao: true,
        sky: SkyOptions {
            taa: true,
            tsr: true,
            drs_target_fps: 1000.0,
            drs_min_scale: 0.50,
            ..SkyOptions::default()
        },
        lighting: LightingOptions::OFF,
        ..LookOptions::default()
    };
    let features = ShaderFeatures::of(&look_opts, false, false, false);
    assert!(features.drs && features.tsr);

    let scope = ctx.device.push_error_scope(wgpu::ErrorFilter::Validation);
    look::with_shader_features(features, || {
        let (mut v, mut i, mut o) = (vec![], vec![], vec![]);
        quad_box(Vec3::new(-60.0, -1.0, -60.0), Vec3::new(60.0, 0.0, 60.0), ObjectKind::Terrain, &mut v, &mut i, &mut o);
        quad_box(Vec3::new(-3.0, 0.0, -3.0), Vec3::new(3.0, 12.0, 3.0), ObjectKind::Building, &mut v, &mut i, &mut o);
        let mut r = Renderer::from_parts(&ctx, &v, &i, &o, wgpu::TextureFormat::Rgba8UnormSrgb, 1).unwrap();
        r.look.set_options(&ctx.device, look_opts);
        r.look.set_time_of_day(15.0);
        r.set_drs_config(DrsConfig {
            target_fps: 1000.0,
            min_scale: 0.50,
            max_scale: 1.0,
            headroom_frac: 0.88,
            telemetry: false,
        });

        let out = ctx.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("drs-live-timer-out"),
            size: wgpu::Extent3d { width: W, height: H, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8UnormSrgb,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let ov = out.create_view(&Default::default());
        let targets = Targets::new(&ctx.device, W, H, wgpu::TextureFormat::Rgba8UnormSrgb, 1);
        let cam = Camera::new(Vec3::new(0.0, 30.0, 28.0), 0.0, -0.7, W as f32 / H as f32);

        // Warmup frames so every lazy target & bind group is allocated once up front.
        for _ in 0..4 {
            r.update(&ctx.queue, &cam);
            let mut enc = ctx.device.create_command_encoder(&Default::default());
            r.encode(&mut enc, &ov, None, &targets.depth, None);
            ctx.queue.submit([enc.finish()]);
        }
        ctx.device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
        let _ = hitch::take();

        let mut timer = LiveGpuTimer::new(&ctx.device, &ctx.queue, ctx.timestamps)
            .expect("LiveGpuTimer::new must succeed when TIMESTAMP_QUERY is supported");
        let mut subs: Vec<wgpu::SubmissionIndex> = Vec::with_capacity(24);
        let mut decoded = Vec::new();
        let mut total_bg_created = 0u64;

        // Run 24 frames (3 full wraparounds of the 8-slot ring) with 2 frames in flight,
        // matching clip.rs / live window submission pacing.
        for frame in 0u64..24 {
            if frame >= 2 {
                ctx.device
                    .poll(wgpu::PollType::Wait {
                        submission_index: Some(subs[(frame - 2) as usize].clone()),
                        timeout: None,
                    })
                    .unwrap();
            }
            for sample in timer.poll(&ctx.device) {
                assert!(
                    sample.total_ms.is_finite() && sample.total_ms > 0.0 && sample.total_ms < 5_000.0,
                    "invalid live total_ms on frame {}: {:?}",
                    sample.frame_id,
                    sample.total_ms
                );
                assert!(
                    sample.serial_sum_ms.is_finite()
                        && sample.serial_sum_ms > 0.0
                        && sample.serial_sum_ms < 5_000.0,
                    "invalid live serial_sum_ms on frame {}: {:?}",
                    sample.frame_id,
                    sample.serial_sum_ms
                );
                assert!(
                    sample.post_ms() > 0.0,
                    "post pass timestamp missing/stale on frame {}: {:?}",
                    sample.frame_id,
                    sample.direct_ms
                );
                r.observe_drs_gpu_ms(sample.serial_sum_ms);
                decoded.push(sample);
            }
            let _ = hitch::take();

            r.update(&ctx.queue, &cam);
            let mut enc = ctx.device.create_command_encoder(&Default::default());
            {
                let ts = timer.begin_frame(&r, frame + 1);
                assert!(ts.is_some(), "ring slot unexpectedly exhausted at frame {frame}");
                r.encode(&mut enc, &ov, None, &targets.depth, ts);
            }
            timer.resolve_into(&mut enc, &r);
            subs.push(ctx.queue.submit([enc.finish()]));
            timer.after_submit();

            let trace = hitch::take();
            total_bg_created += trace.marks[hitch::Mark::BindGroupCreated as usize];
        }

        ctx.device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
        for sample in timer.poll(&ctx.device) {
            assert!(sample.total_ms > 0.0 && sample.serial_sum_ms > 0.0 && sample.post_ms() > 0.0);
            r.observe_drs_gpu_ms(sample.serial_sum_ms);
            decoded.push(sample);
        }

        assert_eq!(timer.skipped_frames, 0, "no frames should skip a timestamp slot");
        assert!(
            decoded.len() >= 18,
            "expected at least 18 decoded frames out of 24 with deferred resolve, got {}",
            decoded.len()
        );
        let st = r.drs_stats();
        assert!(st.ema_gpu_ms > 0.0, "expected live GPU EMA > 0.0, got {}", st.ema_gpu_ms);
        assert!(
            st.changes > 0 && r.drs_scale() < 1.0,
            "expected live GPU timings ({:.2} ms vs {:.2} ms budget) to drive DRS scale below 1.0 (got scale={}, changes={})",
            st.ema_gpu_ms,
            st.budget_ms,
            r.drs_scale(),
            st.changes
        );
        assert_eq!(
            total_bg_created, 0,
            "live DRS scale transitions allocated {total_bg_created} bind groups (must be 0)"
        );
    });

    if let Some(err) = pollster::block_on(scope.pop()) {
        panic!("wgpu validation error during live GPU timer + DRS run: {err}");
    }
}
