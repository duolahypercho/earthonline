//! Feed measured luminances into the real camera build, adaptation and blur passes.
use super::*;
use crate::{
    ambient_bake::f16_bits,
    sky::{PortalMeter, SkyUniform},
};
use bytemuck::Zeroable;
use wgpu::util::{DeviceExt, TextureDataOrder};

#[derive(Debug, PartialEq)]
struct Reading {
    sunlit_share: f32,
    effective: f32,
    mean: f32,
    low_ev: f32,
    held: f32,
}

#[test]
fn portal_meter_matches_daylight_without_losing_dark_adaptation() {
    run_portal_camera(PortalCase::Adaptation);
}

#[test]
fn portal_meter_photo_road_recovers_before_shadow_compression() {
    run_portal_camera(PortalCase::PhotoRoad);
}

const PROBE_BYTES: u64 = 32;

// Use the actual post shader, including its sampled bilateral exposure grid.
// The extra entry point reads one uniform patch away from the bright opening.
fn portal_probe_source(features: crate::look::ShaderFeatures) -> String {
    crate::look::with_shader_features(features, shader_source) + r#"
@group(0) @binding(12) var<storage, read_write> portal_result: array<vec4f, 2>;
@compute @workgroup_size(1)
fn portal_patch() {
    let pixel = vec2i(16, 16);
    let lx = log2(textureLoad(hdr, pixel, 0).r * look.key.w);
    let raw_ev = lx + log2(cam_state.gain) - log2(0.18);
    let recovery = cam_recovery(skyu.bloom_w2.x, cam_state.held, cam_state.outdoor_held,
                                raw_ev, cine.grade.w);
    let local = cam_local(vec2f(pixel) + 0.5, vec2f(textureDimensions(hdr, 0)), lx);
    portal_result[0] = vec4f(raw_ev, recovery, log2(local), cam_state.outdoor_held);
    portal_result[1] = vec4f(skyu.bloom_w2.x, cam_state.k_shadow, cam_state.held, cam_state.lo);
}
"#
}

#[test]
fn camera_local_probe_validates() {
    let src = portal_probe_source(crate::look::ShaderFeatures {
        cinematic: true, camera: true, photo_tonemap: true,
        camera_bits: CAM_BIT_TONE | CAM_BIT_METER | CAM_BIT_SUNLIT | CAM_BIT_SHADE_BAL,
        ..crate::look::ShaderFeatures::NONE
    });
    let m = wgpu::naga::front::wgsl::parse_str(&src).unwrap_or_else(|e| panic!("{}", e.emit_to_string(&src)));
    let info = wgpu::naga::valid::Validator::new(
        wgpu::naga::valid::ValidationFlags::all(), wgpu::naga::valid::Capabilities::all(),
    ).validate(&m).unwrap_or_else(|e| panic!("{}", e.emit_to_string(&src)));
    let entry = m.entry_points.iter().position(|e| e.name == "portal_patch").unwrap();
    let mut used: Vec<_> = m.global_variables.iter().filter_map(|(i, var)| {
        let binding = var.binding.as_ref()?;
        (!info.get_entry_point(entry)[i].is_empty()).then_some(binding.binding)
    }).collect();
    used.sort_unstable();
    assert_eq!(used, [0, 1, 2, 4, 8, 9, 10, 12]);
}

fn portal_probe(d: &wgpu::Device, features: crate::look::ShaderFeatures) -> wgpu::ComputePipeline {
    let src = portal_probe_source(features);
    let module = d.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("portal-local"),
        source: wgpu::ShaderSource::Wgsl(src.into()),
    });
    d.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("portal-local"),
        layout: None,
        module: &module,
        entry_point: Some("portal_patch"),
        compilation_options: Default::default(),
        cache: None,
    })
}

#[test]
fn portal_meter_half_lift_applies_photo_recovery_once() {
    run_portal_camera(PortalCase::HalfLift);
}

#[test]
fn portal_meter_photo_exit_keeps_outdoor_shade_through_retirement() {
    run_portal_camera(PortalCase::PhotoExit);
}

enum PortalCase {
    Adaptation,
    PhotoRoad,
    HalfLift,
    PhotoExit,
}

#[derive(Clone, Copy, Debug)]
struct ExitPatch {
    raw: f32,
    recovery: f32,
    local: f32,
    outdoor: f32,
    tag: f32,
    k: f32,
    held: f32,
    reset_local: f32,
}

fn check_photo_exit(floor: f32, samples: &[ExitPatch]) {
    let first = samples[0];
    let last = samples.last().unwrap();
    let at = samples.iter().position(|s| s.tag == -1.).expect("no portal retirement");
    assert!((first.tag + 1.5).abs() < 1e-5 && at > 1 && at + 1 < samples.len());
    assert!(samples[..at].windows(2).all(|w| w[0].tag < w[1].tag && w[1].tag < -1.));
    assert!(samples[at + 1..].iter().all(|s| s.tag >= 0.));
    let (before, exit, street) = (samples[at - 1], samples[at], samples[at + 1]);
    let step = |value: fn(ExitPatch) -> f32| {
        samples.windows(2).map(|w| (value(w[1]) - value(w[0])).abs()).fold(0_f32, f32::max)
    };
    // The pixel's EV relative to middle grey, after the global meter and
    // the real bilateral local gain, before tone mapping.
    let image = |s: ExitPatch| s.raw + s.local;
    let global_step = step(|s| s.raw);
    let local_step = step(|s| s.local);
    let image_step = step(image);
    let outdoor_step = step(|s| s.outdoor);
    let handoff = image(exit) - image(before);
    let reset = exit.raw + exit.reset_local - image(before);
    eprintln!(
        "photo exit floor={floor} retirement={at} max global={global_step} local={local_step} image={image_step} outdoor={outdoor_step} handoff={handoff} reset={reset} k={}..{}\nbefore={before:?}\nexit={exit:?}\nstreet={street:?}",
        first.k, last.k,
    );
    assert!(samples.iter().all(|s| {
        [s.raw, s.recovery, s.local, s.reset_local, s.outdoor, s.k].iter().all(|x| x.is_finite())
            && s.outdoor > 0.25
    }));
    assert!(before.held > 0.25 && exit.held == 0. && street.held > 0.);
    // The 60 Hz input changes by under one adaptation deadband per frame.
    // Allow one more for local filtering and grid quantization.
    let limit = 2. * CAM_ADAPT_DEADBAND_EV as f32;
    assert!(global_step < limit && local_step < limit && image_step < limit);
    assert!(outdoor_step < limit && (exit.recovery - before.recovery).abs() < limit);
    if floor < 0.01 {
        // Deep shade starts compressed. The meter must not retain that
        // compression once the ordinary street hold takes over.
        assert!(first.k < 0.90 && last.k > first.k + 0.07);
    } else {
        // At street-shade luminance, resetting outdoor history on this
        // exact frame would visibly darken the patch even with fixed gain.
        assert!(exit.recovery > 0.10 && reset < -0.10);
    }
}

const OUTDOOR: f32 = 0.364667;
const OPENING: f32 = 0.3722;

// A half-stop prior puts both smoothstep weights at exactly 1/2. The meter
// sees a histogram percentile, while the image sees the actual patch EV.
fn check_half_lift(side: u32, cine: &CineUniform, st: &[f32], patch: [f32; 4]) {
    use eo_look::math::smoothstep;
    let [raw, recovery, local, outdoor] = patch;
    let (lo, held, k) = (st[7], st[10], st[5]);
    let [start, end] = CAM_SUNLIT_SHADE_EV;
    let shade = |ev: f32| 1. - smoothstep(start, end, ev.into()) as f32;
    let give_back = |ev: f32| {
        let x = f64::from(ev);
        let lit = smoothstep(-7., -4., x) * (1. - smoothstep(-4., 0., x));
        let street = outdoor * shade(ev) * 0.45 * smoothstep(-4.4, -2., x) as f32;
        0.5 * (street + lit as f32 * (held / 3.).clamp(0., 1.))
    };
    let compress = |ev: f32| (cine.cam3[0] / (-ev).max(1e-3)).clamp(cine.cam0[0], 1.);
    let recovered = lo + give_back(lo);
    let expected = compress(recovered);
    // Negative control: blending again with untapered outdoor recovery
    // overcompresses a small opening and undercompresses a large one.
    let twice_target = lo + 0.5 * (outdoor * shade(lo) + give_back(lo));
    let target_error = recovered - twice_target;
    let twice = compress(twice_target);
    let bias_ev = (twice - expected) * recovered;
    eprintln!(
        "half-lift side={side} lo={lo} raw={raw} held={held} outdoor={outdoor} recovery={recovery} local={local} k={k} expected={expected} twice={twice} target_error={target_error} bias_ev={bias_ev}"
    );
    let bin = (CAM_HIST_EV[1] - CAM_HIST_EV[0]) as f32 / CAM_HIST_BINS as f32;
    assert!((raw - lo).abs() < bin && local.is_finite());
    assert!((recovery - give_back(raw)).abs() < 0.0005, "image recovery at {side}");
    match side {
        24 => assert!(outdoor.abs() < 1e-5 && bias_ev > 0.04),
        88 => {
            // Of 51,944 histogram weight units, 29,304 are bright. The
            // 35th..90th percentile window retains just 15.61% dark pixels.
            // The 0.88 contrast floor limits the output error, not the
            // discrepancy in the pre-compression target.
            let dark = ((1. - 29304. / 51944.) - 0.35) / (0.90 - 0.35);
            let centre = |y: f32| {
                let low = CAM_HIST_EV[0] as f32;
                low + (((y.log2() - low) / bin).floor() + 0.5) * bin
            };
            let prior = OUTDOOR * std::f32::consts::SQRT_2;
            let mean = dark * centre(prior * 0.007) + (1. - dark) * centre(prior * OPENING);
            assert!((st[2] - mean).abs() < 0.001, "wide opening histogram");
            assert!(outdoor > 0.25 && target_error < -0.30);
            assert!((target_error + 0.3617763).abs() < 0.001);
            assert!((k - 0.88).abs() < 0.0005 && twice > k);
            assert!((bias_ev + 0.0617125).abs() < 0.001);
        }
        _ => unreachable!(),
    }
    assert!((k - expected).abs() < 0.0005, "meter recovery at {side}: {k} vs {expected}");
}

fn run_portal_camera(case: PortalCase) {
    let photo = !matches!(case, PortalCase::Adaptation);
    let mixed = matches!(case, PortalCase::HalfLift);
    let motion = matches!(case, PortalCase::PhotoExit);
    let opts = crate::GpuOptions::default();
    let ctx = match crate::GpuContext::new(crate::GpuContext::create_instance(&opts), None, opts) {
        Ok(ctx) => ctx,
        Err(e) if e.to_string().contains("no GPU adapter") => {
            eprintln!("SKIP portal camera GPU readback: {e}");
            return;
        }
        Err(e) => panic!("{e}"),
    };
    let d = &ctx.device;
    let bits = CAM_BIT_TONE | CAM_BIT_METER | CAM_BIT_SUNLIT | CAM_BIT_SHADE_BAL;
    let features = crate::look::ShaderFeatures {
        cinematic: true,
        camera: true,
        camera_bits: bits,
        photo_tonemap: photo,
        ..crate::look::ShaderFeatures::NONE
    };
    let camera = crate::look::with_shader_features(features, || CameraGpu::new(d));
    let sampler = d.create_sampler(&wgpu::SamplerDescriptor {
        mag_filter: wgpu::FilterMode::Linear,
        min_filter: wgpu::FilterMode::Linear,
        ..Default::default()
    });
    let uniform = |contents: &[u8]| {
        d.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: None,
            contents,
            usage: wgpu::BufferUsages::UNIFORM,
        })
    };
    let probe = photo.then(|| {
        let output = d.create_buffer(&wgpu::BufferDescriptor {
            label: Some("portal-patch-values"),
            size: PROBE_BYTES,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        (portal_probe(d, features), output)
    });
    // Negative control for the exit only. Evaluate the same cam_local on
    // the same grid, with just the outdoor correction cleared in a copy.
    let reset = motion.then(|| {
        d.create_buffer(&wgpu::BufferDescriptor {
            label: Some("portal-reset-outdoor-hold"),
            size: CAM_STATE_BYTES,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        })
    });
    let exit_patch = std::cell::Cell::new(None::<ExitPatch>);
    let local_ev = std::cell::Cell::new(0.0_f32);
    let probe_offset = CAM_STATE_BYTES + CAM_SUNLIT_SLOTS * 4;
    let read = d.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: probe_offset + PROBE_BYTES * (u64::from(photo) + u64::from(motion)),
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });

    // Stockton, daylight. With the old bore prior the pavement classified
    // as sunlit (+1.77 EV) while the opening was too bright (+6.20 EV).
    const BORE: f32 = 35.50037;
    const PAVEMENT: f32 = 0.0173;
    const W: u32 = 128;
    let frame = |prior: f32,
                 enabled: bool,
                 v2: bool,
                 altitude: f64,
                 side: u32,
                 floor: f32,
                 dt: Option<f32>,
                 depth: Option<f64>,
                 portal: &mut PortalMeter| {
        let mut look = vec![0f32; crate::look::LOOK_UNIFORM_BYTES / 4];
        look[7] = prior; // key.w, immediately after key_dir
        let mut sky = SkyUniform::zeroed();
        if let Some(dt) = dt {
            sky.set_camera_history(dt);
        }
        if enabled {
            portal.update(
                &mut sky,
                depth.is_some(),
                prior.into(),
                OUTDOOR.into(),
                OUTDOOR.into(),
                altitude,
            );
        }
        let mut cine = CineUniform::with_camera_v2(altitude, bits, v2, depth, false);
        if photo {
            photo_tonemap_terms(&mut cine, 52., 0.);
            // The same sunny, clear conditions in the local image pass.
            look[41 * 4 + 1] = 52_f32.to_radians().sin(); // Look.sun.y
        }
        // Fix the day key even under an EO_CAM_METER_EV sweep.
        if altitude > 0.0 {
            cine.cam1[2] = CAM_PHOTO_METER_EV as f32;
        }
        let pixels: Vec<_> = (0..W * W)
            .map(|i| {
                // Align to the meter's 4x4 blocks. Centering a single block at
                // (64, 64) splits it across four blocks, each too dim to register.
                let start = (W - side) / 8 * 4;
                let inside = |v| (start..start + side).contains(&v);
                let y = if inside(i % W) && inside(i / W) {
                    OPENING
                } else {
                    floor
                };
                [y, y, y, 12.0].map(f16_bits) // resolved surfaces at ten metres
            })
            .collect();
        let src = d
            .create_texture_with_data(
                &ctx.queue,
                &wgpu::TextureDescriptor {
                    label: None,
                    size: wgpu::Extent3d {
                        width: W,
                        height: W,
                        depth_or_array_layers: 1,
                    },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format: wgpu::TextureFormat::Rgba16Float,
                    usage: wgpu::TextureUsages::TEXTURE_BINDING,
                    view_formats: &[],
                },
                TextureDataOrder::LayerMajor,
                bytemuck::cast_slice(&pixels),
            )
            .create_view(&Default::default());
        let look_buf = uniform(bytemuck::cast_slice(&look));
        let sky_buf = uniform(bytemuck::bytes_of(&sky));
        let cine_buf = uniform(bytemuck::bytes_of(&cine));
        let grid = camera.ensure(
            d, (W, W), &look_buf, [&src; 3], &sky_buf, &sampler, &cine_buf,
        );
        let mut enc = d.create_command_encoder(&Default::default());
        if dt.is_none() {
            enc.clear_buffer(&camera.state, 0, None);
        }
        {
            let guard = camera.sized.lock().unwrap();
            let view = guard.as_ref().unwrap();
            camera.dispatch_with(&mut enc, &view.binds[0], view.columns, None);
        }
        if let Some((pipe, output)) = &probe {
            let bind = |state: &wgpu::Buffer| d.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("portal-patch"),
                layout: &pipe.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: look_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&src) },
                    wgpu::BindGroupEntry { binding: 2, resource: sky_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::Sampler(&sampler) },
                    wgpu::BindGroupEntry { binding: 8, resource: cine_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 9, resource: state.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 10, resource: wgpu::BindingResource::TextureView(&grid) },
                    wgpu::BindGroupEntry { binding: 12, resource: output.as_entire_binding() },
                ],
            });
            for (i, state) in std::iter::once(&camera.state).chain(reset.iter()).enumerate() {
                if i == 1 {
                    enc.copy_buffer_to_buffer(&camera.state, 0, state, 0, CAM_STATE_BYTES);
                    enc.clear_buffer(state, 16 * 4, Some(4)); // CamState::outdoor_held
                }
                let bg = bind(state);
                {
                    let mut pass = enc.begin_compute_pass(&Default::default());
                    pass.set_pipeline(pipe);
                    pass.set_bind_group(0, &bg, &[]);
                    pass.dispatch_workgroups(1, 1, 1);
                }
                let offset = probe_offset + i as u64 * PROBE_BYTES;
                enc.copy_buffer_to_buffer(output, 0, &read, offset, PROBE_BYTES);
            }
        }
        enc.copy_buffer_to_buffer(&camera.state, 0, &read, 0, CAM_STATE_BYTES);
        let slot = u64::from(2 * CAM_HIST_BINS + 4);
        enc.copy_buffer_to_buffer(
            &camera.hist,
            slot * 4,
            &read,
            CAM_STATE_BYTES,
            CAM_SUNLIT_SLOTS * 4,
        );
        ctx.queue.submit([enc.finish()]);
        let bytes = crate::read_mapped(&ctx, &read).unwrap();
        let (meter_bytes, probes) = bytes.split_at(probe_offset as usize);
        let patch = if photo { &probes[..16] } else { &[] };
        let (state, hist) = meter_bytes.split_at(CAM_STATE_BYTES as usize);
        let st: Vec<f32> = bytemuck::pod_collect_to_vec(state);
        let h: Vec<u32> = bytemuck::pod_collect_to_vec(hist);
        assert!(h[0] > 0 && h[1] <= h[0]);
        assert_eq!(st[4], 1.0, "GPU camera never adapted");
        let effective = prior * st[1];
        assert!((effective.log2() - st[0]).abs() < 0.001);
        if motion {
            let (live, reset) = probes.split_at(PROBE_BYTES as usize);
            let [raw, recovery, local, outdoor, tag, k, held, lo] =
                bytemuck::pod_read_unaligned::<[f32; 8]>(live);
            let control = bytemuck::pod_read_unaligned::<[f32; 8]>(reset);
            assert_eq!([k, held, lo, outdoor], [st[5], st[10], st[7], st[16]]);
            assert_eq!(control[0], raw);
            assert_eq!(control[3], 0.);
            assert_eq!(control[4..], [tag, k, held, lo]);
            exit_patch.set(Some(ExitPatch {
                raw, recovery, local, outdoor, tag, k, held, reset_local: control[2],
            }));
        } else if mixed {
            check_half_lift(side, &cine, &st, bytemuck::pod_read_unaligned(patch));
        } else if photo {
            let [raw, recovery, local, outdoor] = bytemuck::pod_read_unaligned::<[f32; 4]>(patch);
            let bin = (CAM_HIST_EV[1] - CAM_HIST_EV[0]) as f32 / CAM_HIST_BINS as f32;
            let old_k = (cine.cam3[0] / -st[7]).clamp(cine.cam0[0], 1.);
            eprintln!(
                "photo road prior={prior} gain={effective} lo={} raw={raw} held={} outdoor={outdoor} recovery={recovery} local={local} k_shadow={} unrecovered={old_k}",
                st[7], st[10], st[5],
            );
            assert!((raw + 5.).abs() < 0.02 && (st[7] - raw).abs() < bin);
            assert!(outdoor.abs() < 1e-5, "indoor hold leaked into outdoor recovery");
            // At -5 EV, the lit-shadow ramp from -7 to -4 gives 20/27 EV.
            assert!((recovery - 20. / 27.).abs() < 0.02);
            assert!(old_k < 0.92, "this patch must trigger compression without recovery");
            assert!((st[5] - 1.).abs() < 1e-5, "road compressed twice");
            // The photographic shade adjustment may contribute up to 0.42
            // EV after recovery. Allow a small bilateral-grid interpolation error.
            assert!((recovery - 0.04..=recovery + 0.46).contains(&local));
            local_ev.set(local);
        }
        Reading {
            sunlit_share: h[1] as f32 / h[0] as f32,
            effective,
            mean: st[2],
            low_ev: st[7],
            held: st[10],
        }
    };

    let meter = |prior, enabled, v2, altitude, side, floor| {
        frame(
            prior,
            enabled,
            v2,
            altitude,
            side,
            floor,
            None,
            Some(80.0),
            &mut PortalMeter::default(),
        )
    };

    if motion {
        // Hold the visible scene fixed through the boundary. The only
        // changing input is the real CPU adaptation from half a stop up.
        let day = f64::from(OUTDOOR);
        let dt = 1. / 60.;
        for floor in [0.007, 0.035] {
            let mut cpu = eo_sky::night::Adaptation::default();
            let mut portal = PortalMeter::default();
            let mut samples = Vec::new();
            let mut previous = 0.5;
            for i in 0..=72 {
                let target = if i == 0 { day * std::f64::consts::SQRT_2 } else { day };
                let prior = cpu.step_v2(target, 12., dt, i == 0);
                let lift = (prior / day).log2();
                assert!((lift - previous).abs() < CAM_ADAPT_DEADBAND_EV);
                previous = lift;
                frame(
                    prior as f32, true, true, 52., 88, floor,
                    (i > 0).then_some(dt as f32), (i == 0).then_some(0.), &mut portal,
                );
                samples.push(exit_patch.take().unwrap());
            }
            check_photo_exit(floor, &samples);
        }
        return;
    }

    if mixed {
        let prior = OUTDOOR * std::f32::consts::SQRT_2;
        let small = meter(prior, true, true, 52., 24, 0.005);
        let large = meter(prior, true, true, 52., 88, 0.007);
        assert!(small.sunlit_share < 0.10 && large.sunlit_share > 0.34);
        return;
    }

    if photo {
        const ROAD: f32 = 0.00822;
        let target = 0.18 * (CAM_PHOTO_METER_EV as f32).exp2() / OPENING;
        let full = meter(BORE, true, true, 52., 24, ROAD);
        let full_local = local_ev.get();
        let quarter = meter(BORE / 4., true, true, 52., 24, ROAD);
        for reading in [&full, &quarter] {
            assert!((reading.effective / target).log2().abs() < 1. / 64., "{reading:?}");
            assert!((0.032..0.10).contains(&reading.sunlit_share));
        }
        assert_eq!(full.sunlit_share, quarter.sunlit_share);
        assert!((full.effective / quarter.effective).log2().abs() < 1. / 64.);
        assert!((full_local - local_ev.get()).abs() < 0.04, "prior-dependent local recovery");
        return;
    }

    // A 24 x 24 opening is below the outdoor street meter's 10% onset.
    // Its weighted area and final key should agree across different CPU priors.
    let outdoor = meter(OUTDOOR, false, true, 52., 24, PAVEMENT);
    assert!((0.032..0.10).contains(&outdoor.sunlit_share), "{outdoor:?}");
    assert_eq!(outdoor, meter(OUTDOOR, true, true, 52., 24, PAVEMENT));
    let target = 0.18 * (CAM_PHOTO_METER_EV as f32).exp2() / OPENING;
    for v2 in [false, true] {
        let off = meter(BORE, false, v2, 52., 24, PAVEMENT);
        let on = meter(BORE, true, v2, 52., 24, PAVEMENT);
        eprintln!("portal v2={v2} off={off:?} on={on:?} analytic={target}");
        assert!(off.sunlit_share > 0.90);
        assert_eq!(on.sunlit_share, outdoor.sunlit_share);
        assert_eq!(
            on.mean, off.mean,
            "the global histogram must stay in the CPU exposure's units"
        );
        assert!(on.held > 1.0 && on.effective < off.effective * 0.5);
        // The fixed point sunlit sum rounds to 1/64 EV.
        assert!((on.effective / target).log2().abs() < 1. / 64.);
        // The dark end used by local compression must agree with cam_local:
        // it cannot give the portal hold back to this pavement. Allow one histogram bin.
        let pavement_ev = (PAVEMENT * on.effective / 0.18).log2();
        let bin = (CAM_HIST_EV[1] - CAM_HIST_EV[0]) as f32 / CAM_HIST_BINS as f32;
        assert!((on.low_ev - pavement_ev).abs() < bin);
        let partial = meter(BORE / 4., true, v2, 52., 24, PAVEMENT);
        assert_eq!(partial.sunlit_share, on.sunlit_share);
        assert!((partial.effective / target).log2().abs() < 1. / 64.);

        // The last sunlit patch disappears between frames. An immediate return to
        // the ordinary cut bound would jump several stops before adaptation runs.
        let dark = meter(BORE, true, v2, 52., 0, 0.0004);
        let before = meter(BORE, true, v2, 52., 24, PAVEMENT);
        let dt = 1. / 60.;
        let after = frame(
            BORE,
            true,
            v2,
            52.,
            0,
            0.0004,
            Some(dt),
            Some(80.0),
            &mut PortalMeter::default(),
        );
        let (rate, deadband) = if v2 {
            (CAM_ADAPT_RATE_RISE, CAM_ADAPT_DEADBAND_EV)
        } else {
            (CAM_ADAPT_RATE, 0.)
        };
        let delta_ev = (dark.effective / before.effective).log2() - deadband as f32;
        let expected = delta_ev * (1. - (-dt * rate as f32).exp());
        let rise = (after.effective / before.effective).log2();
        assert!(
            rise > 0. && (rise - expected).abs() < 0.002,
            "v2={v2} rise={rise} expected={expected}"
        );
    }
    // Drive through the last 20 m at 12 m/s and out into a mixed street.
    // The lamp threshold is constant for these last metres. The CPU adapts
    // towards daylight over BORE_ADAPT_M, then the bore disappears entirely.
    for v2 in [false, true] {
        let mut cpu = eo_sky::night::Adaptation::default();
        let mut portal = PortalMeter::default();
        let mut previous: Option<(f32, f32)> = None;
        let mut max_step = 0f32;
        let mut max_low_step = 0f32;
        let mut released = false;
        let dt = 1.0 / 30.0;
        let deep = f64::from(BORE) / crate::structures::threshold_over_interior();
        let day = f64::from(OUTDOOR);
        for i in 0..120 {
            let distance = crate::structures::BORE_ADAPT_M - i as f64 * 12.0 * dt;
            let depth = (distance > 0.0).then_some(distance);
            let t = eo_look::math::smoothstep(0.0, crate::structures::BORE_ADAPT_M, distance);
            let goal = day + (deep - day) * t;
            let prior = if v2 {
                cpu.step_v2(goal, 12., dt, i == 0)
            } else {
                cpu.step(goal, 12., dt)
            };
            let side = 24 + 8 * (i / 10).min(5);
            let current = frame(
                prior as f32,
                true,
                v2,
                52.,
                side,
                PAVEMENT,
                (i > 0).then_some(dt as f32),
                depth,
                &mut portal,
            );
            if i == 50 {
                assert!(depth.is_none() && prior > 1.8 * day);
                assert!((0.30..0.35).contains(&current.sunlit_share));
                let actual = (PAVEMENT * current.effective / 0.18).log2();
                let bin = (CAM_HIST_EV[1] - CAM_HIST_EV[0]) as f32 / CAM_HIST_BINS as f32;
                assert!(
                    (current.low_ev - actual).abs() < bin,
                    "stale shade lift: {current:?}"
                );
                eprintln!("exit v2={v2} prior={prior:.4} {current:?}");
            }
            if let Some((effective, low_ev)) = previous {
                if i >= 50 {
                    max_step = max_step.max((current.effective / effective).log2().abs());
                    max_low_step = max_low_step.max((current.low_ev - low_ev).abs());
                    released |= current.held == 0.;
                }
            }
            previous = Some((current.effective, current.low_ev));
            if i == 119 {
                assert!(
                    released && current.held > 0.5,
                    "outdoor shade must recover: {current:?}"
                );
            }
        }
        eprintln!(
            "exit v2={v2} largest frame changes {max_step:.4} EV exposure, {max_low_step:.4} EV dark end"
        );
        // One histogram bin for exposure, and one more for quantization
        // of the pavement's dark-end bin as the input exposure changes.
        let bin = (CAM_HIST_EV[1] - CAM_HIST_EV[0]) as f32 / CAM_HIST_BINS as f32;
        assert!(max_step < bin && max_low_step < 2.0 * bin);
    }
    let dark = meter(BORE, true, true, 52., 0, 0.0004);
    assert_eq!(dark, meter(BORE, false, true, 52., 0, 0.0004));
    assert!(dark.effective > BORE && dark.held == 0.);
    let point = meter(BORE, true, true, 52., 4, 0.0004);
    assert!(point.sunlit_share > 0. && point.held == 0. && point.effective > BORE);
    assert!(point.sunlit_share < 1. / 128., "{point:?}");
    assert_eq!(
        meter(BORE, false, true, -20., 24, PAVEMENT),
        meter(BORE, true, true, -20., 24, PAVEMENT)
    );
}
