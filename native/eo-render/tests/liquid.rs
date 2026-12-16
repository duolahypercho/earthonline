//! Real GPU compute-dispatch + texture-readback verification suite for `LiquidGpu`
//! (Cascade 0 coastal MUSCL-Audusse SWE, inland MUSCL linear-Riemann wave solver,
//! 4-channel phase memory, toroidal bed strip uploads, Cascade 1 micro-ripples,
//! and GPU timestamp instrumentation).

use eo_render::camera::Camera;
use eo_render::liquid::{CELL_M, GRID, LiquidGpu, LiquidImpulse, MICRO_GRID};
use eo_render::{GpuContext, GpuOptions, read_mapped, wgpu};
use glam::Vec3;
use std::sync::Arc;

const SEA_Y: f32 = -0.55;

fn ctx() -> GpuContext {
    let opts = GpuOptions::default();
    GpuContext::new(GpuContext::create_instance(&opts), None, opts).expect("a GPU adapter is required")
}

fn cam_at(x: f32, y: f32, z: f32) -> Camera {
    Camera::new(Vec3::new(x, y, z), 0.0, -0.2, 16.0 / 9.0)
}

/// Exact IEEE-754 binary16 -> binary32 conversion (preserving NaN / Inf / subnormals).
fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h >> 15) as u32) << 31;
    let exp = ((h >> 10) & 0x1F) as u32;
    let frac = (h & 0x03FF) as u32;
    if exp == 0 {
        if frac == 0 {
            return f32::from_bits(sign);
        }
        let mut e = 127u32 - 14;
        let mut m = frac;
        while (m & 0x0400) == 0 {
            m <<= 1;
            e -= 1;
        }
        m &= 0x03FF;
        return f32::from_bits(sign | (e << 23) | (m << 13));
    }
    if exp == 31 {
        return f32::from_bits(sign | (0xFF << 23) | (frac << 13));
    }
    f32::from_bits(sign | ((exp + 112) << 23) | (frac << 13))
}

/// Read back a `256 x 256` `Rgba16Float` GPU texture into `Vec<[f32; 4]>`.
fn read_rgba16f(ctx: &GpuContext, tex: &wgpu::Texture, w: u32, h: u32) -> Vec<[f32; 4]> {
    let row_bytes = (w * 8).div_ceil(256) * 256;
    let buf = ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("liquid-test-readback"),
        size: row_bytes as u64 * h as u64,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let mut enc = ctx.device.create_command_encoder(&Default::default());
    enc.copy_texture_to_buffer(
        tex.as_image_copy(),
        wgpu::TexelCopyBufferInfo {
            buffer: &buf,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(row_bytes),
                rows_per_image: Some(h),
            },
        },
        wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
    );
    ctx.queue.submit([enc.finish()]);
    let raw = read_mapped(ctx, &buf).expect("map readback buffer");
    let mut out = Vec::with_capacity((w * h) as usize);
    for r in 0..h as usize {
        let row = &raw[r * row_bytes as usize..r * row_bytes as usize + (w as usize * 8)];
        for px in row.chunks_exact(8) {
            let h0 = u16::from_le_bytes([px[0], px[1]]);
            let h1 = u16::from_le_bytes([px[2], px[3]]);
            let h2 = u16::from_le_bytes([px[4], px[5]]);
            let h3 = u16::from_le_bytes([px[6], px[7]]);
            out.push([f16_to_f32(h0), f16_to_f32(h1), f16_to_f32(h2), f16_to_f32(h3)]);
        }
    }
    out
}

fn step_gpu(
    ctx: &GpuContext,
    lq: &LiquidGpu,
    cam: &Camera,
    clock: f64,
    storm: f32,
    rain: f32,
    wind: [f32; 2],
    swell_hs: f32,
    impulses: &[LiquidImpulse],
) -> [[f32; 4]; 2] {
    let rows = lq.update(&ctx.queue, cam, true, clock, storm, rain, wind, swell_hs, impulses);
    let mut enc = ctx.device.create_command_encoder(&Default::default());
    lq.encode_compute(&mut enc, None);
    ctx.queue.submit([enc.finish()]);
    rows
}

fn idx(x: usize, z: usize) -> usize {
    z * GRID as usize + x
}

/// Measure discrete Laplacian-to-gradient ratio on an interior window (checkerboard detector).
fn checkerboard_ratio(field: &[[f32; 4]], mask: impl Fn(usize, usize) -> bool) -> (f32, f32) {
    let n = GRID as usize;
    let mut lap_sq = 0.0_f64;
    let mut grad_sq = 0.0_f64;
    let mut cnt = 0usize;
    for z in 16..(n - 16) {
        for x in 16..(n - 16) {
            if !mask(x, z) {
                continue;
            }
            let c = field[idx(x, z)][0] as f64;
            let l = field[idx(x - 1, z)][0] as f64;
            let r = field[idx(x + 1, z)][0] as f64;
            let d = field[idx(x, z - 1)][0] as f64;
            let u = field[idx(x, z + 1)][0] as f64;
            let lap = l + r + d + u - 4.0 * c;
            let gx = 0.5 * (r - l);
            let gz = 0.5 * (u - d);
            lap_sq += lap * lap;
            grad_sq += gx * gx + gz * gz;
            cnt += 1;
        }
    }
    let lap_rms = (lap_sq / cnt.max(1) as f64).sqrt() as f32;
    let grad_rms = (grad_sq / cnt.max(1) as f64).sqrt() as f32;
    (lap_rms, lap_rms / grad_rms.max(1e-4))
}

/// (a) GPU Lake-at-Rest: sloped beach + vertical seawall + solid circular obstacle SDF.
/// Dispatch 120+ substeps on the GPU and assert `max |u| < 1e-4` and zero elevation drift.
#[test]
fn gpu_lake_at_rest_sloped_beach_seawall_and_obstacle() {
    let ctx = ctx();
    let lq = LiquidGpu::new(&ctx.device);

    // Combined coastal bathymetry:
    //  - North seawall cliff (`wz > 24 m`): vertical drop from +2.0 m pier deck to -4.5 m water
    //  - East sloped beach (`wx > -20 m`): smooth 1:16 slope rising from -2.5 m across shoreline
    //    at `wx = +12 m` to +2.5 m dry sand (`beach = 1.0`)
    //  - Solid circular obstacle rock/pile at `(-14.0, -4.0)` of radius `4.0 m` in open water
    let bed = Arc::new(|wx: f64, wz: f64| -> [f32; 4] {
        let mut bed_y = if wz > 24.0 {
            2.0_f64 // vertical seawall
        } else if wx < -20.0 {
            -4.55_f64 // deep channel beside seawall
        } else {
            // Sloped beach crossing SEA_Y (-0.55) at wx = 12.0
            SEA_Y as f64 + (wx - 12.0) * 0.0625
        };
        if wz > 24.0 && wx > 12.0 {
            bed_y = bed_y.max(SEA_Y as f64 + (wx - 12.0) * 0.0625);
        }
        let shore_s = (12.0 - wx).min(24.0 - wz).clamp(-40.0, 80.0);
        let beach = if wz <= 22.0 && wx > -24.0 { 1.0 } else { 0.0 };
        let obs_sdf = ((wx + 14.0).hypot(wz + 4.0) - 4.0).clamp(-8.0, 20.0);
        [bed_y as f32, shore_s as f32, beach as f32, obs_sdf as f32]
    });
    lq.set_bed_sampler(SEA_Y, true, bed.clone());

    let cam = cam_at(0.0, 8.0, 0.0);
    // 60 frames x 2 substeps (+ 6 initial warmup) = 124 substeps at 60 Hz, zero swell/wind/rain.
    for k in 0..60 {
        step_gpu(&ctx, &lq, &cam, (k as f64 + 1.0) / 60.0, 0.0, 0.0, [0.0, 0.0], 0.0, &[]);
    }

    let state = read_rgba16f(&ctx, lq.state_texture(), GRID, GRID);
    let ox = (cam.eye.x / CELL_M).floor() as i32 - (GRID / 2) as i32;
    let oz = (cam.eye.z / CELL_M).floor() as i32 - (GRID / 2) as i32;

    let mut max_u = 0.0_f32;
    let mut max_eta_drift = 0.0_f32;
    let mut wet_cells = 0usize;
    let mut dry_cells = 0usize;
    for iz in 0..GRID as usize {
        for ix in 0..GRID as usize {
            let s = state[idx(ix, iz)];
            for c in s {
                assert!(c.is_finite(), "non-finite state at ({ix},{iz}): {s:?}");
            }
            let u_mag = s[1].hypot(s[2]);
            if u_mag > max_u {
                max_u = u_mag;
            }
            let wx = (ox + ix as i32) as f64 * CELL_M as f64 + 0.5 * CELL_M as f64;
            let wz = (oz + iz as i32) as f64 * CELL_M as f64 + 0.5 * CELL_M as f64;
            let b = bed(wx, wz);
            if b[0] < SEA_Y - 0.02 && b[3] > 0.6 {
                wet_cells += 1;
                max_eta_drift = max_eta_drift.max(s[0].abs());
            } else if b[0] > SEA_Y + 0.05 {
                dry_cells += 1;
            }
        }
    }
    assert!(wet_cells > 10_000 && dry_cells > 10_000, "test domain must span both wet ({wet_cells}) and dry ({dry_cells}) cells");
    assert!(max_u < 1e-4, "lake-at-rest violated: max |u| = {max_u} m/s (must be < 1e-4)");
    assert!(max_eta_drift < 1e-3, "lake-at-rest elevation drifted: max |eta_rel| = {max_eta_drift} m");
}

/// (b) 600-Substep Stress & Finiteness:
///  - Coastal: `h = 8 m` deep seawall + obstacle pile + storm surf + gale wind + 32 impulses
///  - Inland: heavy rain + solid obstacle wall + 32 impulses
/// Asserts zero NaN/Inf across state/phase/micro, bounded energy, and bounded checkerboard metric.
#[test]
fn gpu_600_substep_stress_deep_seawall_storm_and_impulses() {
    let ctx = ctx();

    // --- Part 1: Coastal h = 8 m deep seawall + storm + 32 active impulses ---
    let lq_coast = LiquidGpu::new(&ctx.device);
    let deep_bed = Arc::new(|wx: f64, wz: f64| -> [f32; 4] {
        // 8 m deep channel west of seawall at wx = +24 m, plus solid pier pile at (-8, 0)
        let bed_y = if wx >= 24.0 { 2.5 } else { SEA_Y as f64 - 8.0 };
        let shore_s = (24.0 - wx).clamp(-40.0, 90.0);
        let obs_sdf = ((wx + 8.0).hypot(wz) - 3.0).clamp(-8.0, 20.0);
        [bed_y as f32, shore_s as f32, 0.25, obs_sdf as f32]
    });
    lq_coast.set_bed_sampler(SEA_Y, true, deep_bed);

    let cam = cam_at(-6000.0, 6.0, 0.0);
    // Align bed around camera X = -6000 (Pacific surf zone!)
    let deep_pacific = Arc::new(|wx: f64, wz: f64| -> [f32; 4] {
        let lx = wx + 6000.0;
        let bed_y = if lx >= 24.0 { 2.5 } else { SEA_Y as f64 - 8.0 };
        let shore_s = (24.0 - lx).clamp(-40.0, 90.0);
        let obs_sdf = ((lx + 8.0).hypot(wz) - 3.0).clamp(-8.0, 20.0);
        [bed_y as f32, shore_s as f32, 0.3, obs_sdf as f32]
    });
    lq_coast.set_bed_sampler(SEA_Y, true, deep_pacific);

    // 300 frames x >=2 substeps = 600+ substeps!
    for k in 0..300 {
        let t = (k as f64 + 1.0) / 60.0;
        let mut imps = Vec::with_capacity(32);
        for i in 0..32 {
            let ang = t as f32 * 0.9 + i as f32 * 0.196;
            let px = -6000.0 + (i as f32 - 16.0) * 1.1 + ang.cos() * 3.0;
            let pz = ((i % 8) as f32 - 3.5) * 3.2 + ang.sin() * 3.0;
            imps.push(LiquidImpulse::new([px, SEA_Y, pz], 0.55, [ang.sin() * 3.0, -1.8, ang.cos() * 3.0], 1.2));
        }
        step_gpu(&ctx, &lq_coast, &cam, t, 1.0, 1.0, [18.0, -7.0], 3.2, &imps);
    }

    let st_c = read_rgba16f(&ctx, lq_coast.state_texture(), GRID, GRID);
    let ph_c = read_rgba16f(&ctx, lq_coast.phase_texture(), GRID, GRID);
    let mi_c = read_rgba16f(&ctx, lq_coast.micro_texture(), MICRO_GRID, MICRO_GRID);

    let mut max_eta = 0.0_f32;
    let mut max_u = 0.0_f32;
    for (i, s) in st_c.iter().enumerate() {
        for c in *s {
            assert!(c.is_finite(), "coastal stress NaN/Inf in state at idx {i}: {s:?}");
        }
        max_eta = max_eta.max(s[0].abs());
        max_u = max_u.max(s[1].hypot(s[2]));
        assert!(s[3] >= -1e-4 && s[3] <= 1.01, "coastal turb out of bounds at {i}: {}", s[3]);
    }
    for (i, p) in ph_c.iter().enumerate() {
        for c in *p {
            assert!(c.is_finite() && (-1e-4..=1.01).contains(&c), "coastal phase invalid at {i}: {p:?}");
        }
    }
    for (i, m) in mi_c.iter().enumerate() {
        for c in *m {
            assert!(c.is_finite(), "coastal micro NaN/Inf at {i}: {m:?}");
        }
        assert!(m[0].abs() <= 0.08, "coastal micro height blew up at {i}: {}", m[0]);
    }
    assert!(max_eta < 6.0, "deep 8 m coastal stress height blew up: {max_eta}");
    assert!(max_u <= 4.6, "deep 8 m coastal stress velocity blew up: {max_u}");
    let (lap_c, cb_c) = checkerboard_ratio(&st_c, |x, _| x < 140);
    assert!(lap_c < 0.8 && cb_c < 4.5, "coastal checkerboard blowup: lap_rms={lap_c}, ratio={cb_c}");

    // --- Part 2: Inland heavy rain + solid wall + 32 active impulses (600 substeps) ---
    let lq_in = LiquidGpu::new(&ctx.device);
    let inland_bed = Arc::new(|wx: f64, _wz: f64| -> [f32; 4] {
        let obs_sdf = (18.0 - wx).clamp(-8.0, 20.0);
        [12.0, -400.0, 0.0, obs_sdf as f32]
    });
    lq_in.set_bed_sampler(SEA_Y, false, inland_bed);
    let cam_in = cam_at(0.0, 14.0, 0.0);
    for k in 0..300 {
        let t = (k as f64 + 1.0) / 60.0;
        let mut imps = Vec::with_capacity(32);
        for i in 0..32 {
            let ang = t as f32 * 1.1 + i as f32 * 0.25;
            let px = ((i % 8) as f32 - 4.0) * 2.2 + ang.cos() * 1.5;
            let pz = ((i / 8) as f32 - 2.0) * 3.0 + ang.sin() * 1.5;
            imps.push(LiquidImpulse::new([px, 12.0, pz], 0.45, [ang.sin() * 2.5, -1.5, ang.cos() * 2.5], 1.0));
        }
        step_gpu(&ctx, &lq_in, &cam_in, t, 1.0, 1.0, [12.0, 5.0], 0.0, &imps);
    }
    let st_in = read_rgba16f(&ctx, lq_in.state_texture(), GRID, GRID);
    let mi_in = read_rgba16f(&ctx, lq_in.micro_texture(), MICRO_GRID, MICRO_GRID);
    for (i, s) in st_in.iter().enumerate() {
        for c in *s {
            assert!(c.is_finite(), "inland stress NaN/Inf at {i}: {s:?}");
        }
        assert!(s[0].abs() <= 0.19, "inland height out of bounds at {i}: {}", s[0]);
        assert!(s[1].hypot(s[2]) <= 3.6, "inland velocity out of bounds at {i}: {:?}", s);
    }
    for (i, m) in mi_in.iter().enumerate() {
        for c in *m {
            assert!(c.is_finite(), "inland micro NaN/Inf at {i}: {m:?}");
        }
        assert!(m[0].abs() <= 0.07, "inland micro height blew up at {i}: {}", m[0]);
    }
    let (lap_in, cb_in) = checkerboard_ratio(&st_in, |x, _| x < 145);
    assert!(lap_in < 0.06 && cb_in < 3.5, "inland checkerboard blowup: lap_rms={lap_in}, ratio={cb_in}");
}

/// (c) Impulse Propagation, Directional Wake Asymmetry, Obstacle Wall Reflection,
/// Cascade 1 Micro-Ripple Propagation + Kill Switch, and Zero Solid-Blob Saturation.
#[test]
fn gpu_impulse_propagation_wake_reflection_and_no_solid_blob() {
    let ctx = ctx();
    let cam = cam_at(0.0, 10.0, 0.0);
    let open_bed = Arc::new(|_wx: f64, _wz: f64| -> [f32; 4] { [0.0, -400.0, 0.0, 20.0] });

    // --- C1: Stationary stomp -> radial ring expansion + zero solid-blob saturation + Cascade 1 micro ---
    let lq = LiquidGpu::new(&ctx.device);
    lq.set_bed_sampler(SEA_Y, false, open_bed.clone());
    let stomp = [LiquidImpulse::new([0.0, 0.0, 0.0], 1.25, [0.0, -3.0, 0.0], 1.6)];
    for k in 0..4 {
        step_gpu(&ctx, &lq, &cam, (k as f64 + 1.0) / 60.0, 0.0, 0.0, [0.0, 0.0], 0.0, &stomp);
    }
    let early = read_rgba16f(&ctx, lq.state_texture(), GRID, GRID);
    let early_micro = read_rgba16f(&ctx, lq.micro_texture(), MICRO_GRID, MICRO_GRID);

    // Release impulse and let ring propagate outward for 56 frames (~0.93 s, wave travels ~1.46 m)
    // Pass a tiny far-away dummy impulse (strength 1e-6 at 85 m) so inland fast-skip doesn't pause the solver.
    let keepalive = [LiquidImpulse::new([85.0, 0.0, 85.0], 0.3, [0.0, 0.0, 0.0], 1e-6)];
    for k in 4..60 {
        step_gpu(&ctx, &lq, &cam, (k as f64 + 1.0) / 60.0, 0.0, 0.0, [0.0, 0.0], 0.0, &keepalive);
    }
    let late = read_rgba16f(&ctx, lq.state_texture(), GRID, GRID);
    let late_micro = read_rgba16f(&ctx, lq.micro_texture(), MICRO_GRID, MICRO_GRID);

    let mean_radius = |field: &[[f32; 4]], cell_m: f32| -> (f32, f32) {
        let mut r_sum = 0.0_f64;
        let mut w_sum = 0.0_f64;
        for iz in 96..160 {
            for ix in 96..160 {
                let dx = (ix as f32 - 127.5) * cell_m;
                let dz = (iz as f32 - 127.5) * cell_m;
                let r = dx.hypot(dz);
                let e = (field[idx(ix, iz)][0] as f64).powi(2);
                r_sum += r as f64 * e;
                w_sum += e;
            }
        }
        ((r_sum / w_sum.max(1e-12)) as f32, w_sum as f32)
    };
    let (r_early, e_early) = mean_radius(&early, CELL_M);
    let (r_late, e_late) = mean_radius(&late, CELL_M);
    assert!(e_early > 1e-4 && e_late > 1e-6, "impulse wave energy missing: early={e_early}, late={e_late}");
    assert!(r_late > r_early + 0.5, "impulse ring failed to expand radially: r_early={r_early:.3} m -> r_late={r_late:.3} m");

    // Verify Cascade 1 micro-ripples also expand radially with crisp precomputed gradients
    let (rm_early, em_early) = mean_radius(&early_micro, eo_render::liquid::MICRO_CELL_M);
    let (rm_late, em_late) = mean_radius(&late_micro, eo_render::liquid::MICRO_CELL_M);
    let micro_grad_peak = early_micro.iter().chain(late_micro.iter()).map(|m| m[1].hypot(m[2])).fold(0.0_f32, f32::max);
    assert!(em_early > 1e-6 && em_late > 1e-7 && micro_grad_peak > 0.01, "Cascade 1 micro-ripple missing: em=({em_early},{em_late}), grad={micro_grad_peak}");
    assert!(rm_late > rm_early + 0.25, "Cascade 1 micro-ripple failed to expand: rm_early={rm_early:.3} -> rm_late={rm_late:.3}");
    // Verify `--no-liquid-micro` (`set_micro_enabled(false)`) restores Cascade 0 alone (`lx[1][3] == 1.0`)
    lq.set_micro_enabled(false);
    let rows_no_micro = step_gpu(&ctx, &lq, &cam, 30.0 / 60.0, 0.0, 0.0, [0.0, 0.0], 0.0, &keepalive);
    assert!((rows_no_micro[1][3] - 1.0).abs() < 1e-5, "disabling liquid_micro must set active flag to 1.0 (Cascade 0 alone), got {}", rows_no_micro[1][3]);

    // Zero solid-blob saturation: center `turb` must never saturate to an opaque white dot!
    let center_turb = early[idx(128, 128)][3];
    let max_turb = early.iter().map(|s| s[3]).fold(0.0_f32, f32::max);
    assert!(center_turb < 0.15, "center of stomp must NOT paint a solid white turb blob: center_turb={center_turb}");
    assert!(max_turb < 0.46, "inland stomp turb must stay localized and below opaque saturation: max_turb={max_turb}");

    // --- C2: Moving actor wake asymmetry ---
    let lq_wake = LiquidGpu::new(&ctx.device);
    lq_wake.set_bed_sampler(SEA_Y, false, open_bed.clone());
    for k in 0..24 {
        let t = (k as f64 + 1.0) / 60.0;
        let px = -6.0 + k as f32 * (4.5 / 60.0);
        let imp = [LiquidImpulse::new([px, 0.0, 0.0], 1.1, [4.5, 0.0, 0.0], 1.3)];
        step_gpu(&ctx, &lq_wake, &cam, t, 0.0, 0.0, [0.0, 0.0], 0.0, &imp);
    }
    let wake = read_rgba16f(&ctx, lq_wake.state_texture(), GRID, GRID);
    // Final mover position is at px ~ -4.3 m (cell ix ~ 122).
    // Compare trailing wake behind mover (ix = 112..120) vs undisturbed ahead (ix = 136..144).
    let band_energy = |x0: usize, x1: usize| -> f32 {
        let mut s = 0.0_f32;
        for iz in 120..136 {
            for ix in x0..x1 {
                let c = wake[idx(ix, iz)];
                s += c[0] * c[0] + 0.05 * (c[1] * c[1] + c[2] * c[2]);
            }
        }
        s
    };
    let behind = band_energy(110, 120);
    let ahead = band_energy(138, 148);
    assert!(behind > ahead * 5.0 && behind > 1e-3, "moving wake lacks directional asymmetry: behind={behind}, ahead={ahead}");

    // --- C3: Solid obstacle wall reflection (`obs_sdf <= 0` at `wx >= 3.0 m`) ---
    let wall_bed = Arc::new(|wx: f64, _wz: f64| -> [f32; 4] {
        let obs_sdf = (3.0 - wx).clamp(-8.0, 20.0);
        [0.0, -400.0, 0.0, obs_sdf as f32]
    });
    let lq_open = LiquidGpu::new(&ctx.device);
    lq_open.set_bed_sampler(SEA_Y, false, open_bed);
    let lq_wall = LiquidGpu::new(&ctx.device);
    lq_wall.set_bed_sampler(SEA_Y, false, wall_bed);

    let src = [LiquidImpulse::new([0.0, 0.0, 0.0], 0.85, [0.0, -2.5, 0.0], 1.4)];
    for k in 0..36 {
        let t = (k as f64 + 1.0) / 60.0;
        let imps = if k < 5 { &src[..] } else { &keepalive[..] };
        step_gpu(&ctx, &lq_open, &cam, t, 0.0, 0.0, [0.0, 0.0], 0.0, imps);
        step_gpu(&ctx, &lq_wall, &cam, t, 0.0, 0.0, [0.0, 0.0], 0.0, imps);
    }
    let f_open = read_rgba16f(&ctx, lq_open.state_texture(), GRID, GRID);
    let f_wall = read_rgba16f(&ctx, lq_wall.state_texture(), GRID, GRID);

    // Zero leakage inside solid wall (`wx >= 4.5 m` -> `ix >= 134`)
    let mut wall_leak = 0.0_f32;
    for iz in 118..138 {
        for ix in 134..150 {
            let s = f_wall[idx(ix, iz)];
            wall_leak = wall_leak.max(s[0].abs()).max(s[1].hypot(s[2]));
        }
    }
    assert!(wall_leak < 1e-6, "wave leaked through solid obs_sdf <= 0 wall: max={wall_leak}");

    // Reflected wave in front of wall (`ix = 128..131`, `wx = 0..2.6 m`) must differ significantly from open water
    let mut refl_diff = 0.0_f32;
    for iz in 122..134 {
        for ix in 128..132 {
            let dh = (f_wall[idx(ix, iz)][0] - f_open[idx(ix, iz)][0]).abs();
            let du = (f_wall[idx(ix, iz)][1] - f_open[idx(ix, iz)][1]).abs();
            refl_diff = refl_diff.max(dh).max(du * 0.1);
        }
    }
    assert!(refl_diff > 1e-3, "wave did not reflect off solid wall: max_diff={refl_diff}");
}

/// (d) Sliding-Window Shift Continuity + Toroidal Ring-Buffer Upload Efficiency:
/// Shifts camera origin by 1, 2, 3, and 6 cells across consecutive frames, asserting
/// tiny incremental strip upload bytes (`<= 4 KB` for 1-cell shift vs 512 KB full rebuild)
/// and zero edge spike / interior wave continuity across the shift.
#[test]
fn gpu_sliding_window_shift_continuity_and_toroidal_bandwidth() {
    let ctx = ctx();
    let lq = LiquidGpu::new(&ctx.device);

    // Gentle coastal sloped beach with moderate surf
    let beach = Arc::new(|wx: f64, _wz: f64| -> [f32; 4] {
        let bed_y = SEA_Y as f64 + (wx - 15.0) * 0.04;
        let shore_s = (15.0 - wx).clamp(-45.0, 90.0);
        [bed_y as f32, shore_s as f32, 1.0, 20.0]
    });
    lq.set_bed_sampler(SEA_Y, true, beach);

    let mut cx_m = 0.0_f32;
    let mut cz_m = 0.0_f32;
    let mut clock = 0.0_f64;

    // Settle for 12 frames at origin (0, 0)
    for _ in 0..12 {
        clock += 1.0 / 60.0;
        step_gpu(&ctx, &lq, &cam_at(cx_m, 6.0, cz_m), clock, 0.2, 0.0, [4.0, 0.0], 1.4, &[]);
    }
    assert_eq!(lq.last_bed_upload_bytes(), 0, "stationary camera must upload 0 bed bytes");

    for &(dx_cells, dz_cells) in &[(1_i32, 0_i32), (0, 1), (1, 1), (2, -1), (3, 2), (6, -3)] {
        let before = read_rgba16f(&ctx, lq.state_texture(), GRID, GRID);
        cx_m += dx_cells as f32 * CELL_M;
        cz_m += dz_cells as f32 * CELL_M;
        clock += 1.0 / 60.0;
        step_gpu(&ctx, &lq, &cam_at(cx_m, 6.0, cz_m), clock, 0.2, 0.0, [4.0, 0.0], 1.4, &[]);

        let uploaded = lq.last_bed_upload_bytes();
        let expected_max = ((dx_cells.unsigned_abs() + dz_cells.unsigned_abs()) as usize) * GRID as usize * 8;
        assert!(
            uploaded > 0 && uploaded <= expected_max,
            "toroidal shift ({dx_cells},{dz_cells}) uploaded {uploaded} B (expected <= {expected_max} B, full=524288 B)"
        );
        if dx_cells.abs() == 1 && dz_cells == 0 {
            assert_eq!(uploaded, GRID as usize * 8, "1-cell shift must upload exactly 1 strip (2048 B)");
        }

        let after = read_rgba16f(&ctx, lq.state_texture(), GRID, GRID);
        // Check finiteness & absence of any edge spike across the newly exposed strip
        let mut max_edge_jump = 0.0_f32;
        let mut max_interior_diff = 0.0_f32;
        for iz in 1..GRID as usize - 1 {
            for ix in 1..GRID as usize - 1 {
                let s = after[idx(ix, iz)];
                assert!(s.iter().all(|c| c.is_finite()), "NaN/Inf after shift ({dx_cells},{dz_cells}) at ({ix},{iz})");
                // Neighbor jump along boundary strip
                if ix <= 8 || ix >= GRID as usize - 9 || iz <= 8 || iz >= GRID as usize - 9 {
                    let jx = (s[0] - after[idx(ix - 1, iz)][0]).abs();
                    let jz = (s[0] - after[idx(ix, iz - 1)][0]).abs();
                    max_edge_jump = max_edge_jump.max(jx).max(jz);
                }
                // Interior world-matched overlap continuity
                let old_x = ix as i32 + dx_cells;
                let old_z = iz as i32 + dz_cells;
                if (20..236).contains(&old_x) && (20..236).contains(&old_z) {
                    let prev = before[idx(old_x as usize, old_z as usize)];
                    max_interior_diff = max_interior_diff.max((s[0] - prev[0]).abs());
                }
            }
        }
        assert!(max_edge_jump < 0.25, "edge spike after shift ({dx_cells},{dz_cells}): max_edge_jump={max_edge_jump}");
        assert!(max_interior_diff < 0.20, "interior continuity jump after shift ({dx_cells},{dz_cells}): max_diff={max_interior_diff}");
    }
}

/// (e) Phase-Memory Dynamics (`wet`, `film`, `foam`, `strand`):
///  - Saturation of `wet` & `film` on inundation
///  - Faster `film` gravity drainage on steeper beach slopes vs gentler slopes
///  - Retreat-only `strand` deposition (zero deposition during uprush, positive on retreat)
///  - Semi-Lagrangian `foam` advection along velocity + wind drift
#[test]
fn gpu_phase_memory_saturation_advection_drainage_and_retreat_strandline() {
    let ctx = ctx();

    // --- E1: Two-slope Pacific beach (gentle z < 0 vs steep z > 0) for saturation, drainage & retreat-only strandline ---
    let lq = LiquidGpu::new(&ctx.device);
    let cam_pac = cam_at(-6000.0, 6.0, 0.0);
    let two_slope = Arc::new(|wx: f64, wz: f64| -> [f32; 4] {
        // Smooth continuous bathymetry: gentle 1:24 foreshore (`wz < 0`) vs steep 1:8 (`wz >= 0`),
        // smoothly deepening offshore (`lx < 0`) at 1:10 so waves shoal cleanly without reflecting off a cliff.
        let lx = wx + 6000.0;
        let bed_y = if lx < 0.0 {
            (SEA_Y as f64 + lx * 0.10).max(SEA_Y as f64 - 3.5)
        } else {
            let slope = if wz < 0.0 { 1.0 / 24.0 } else { 1.0 / 8.0 };
            SEA_Y as f64 + lx * slope
        };
        let shore_s = (-lx).clamp(-45.0, 90.0);
        [bed_y as f32, shore_s as f32, 1.0, 20.0]
    });
    lq.set_bed_sampler(SEA_Y, true, two_slope.clone());

    // 1) Start settled at exact still sea level (`swell_hs = 0`) so dry supratidal sand starts at phase = 0
    let mut clock = 0.0_f64;
    for _ in 0..4 {
        clock += 1.0 / 60.0;
        step_gpu(&ctx, &lq, &cam_pac, clock, 0.0, 0.0, [0.0, 0.0], 0.0, &[]);
    }

    // 2) Drive real Pacific surf uprush (`swell_hs = 2.8, storm = 0.7`) for 10 s (> 1 full 9.2 s swell period)
    //    so wave crests reliably shoal and flood supratidal sand (`ix >= 128`) on both gentle and steep beaches.
    let mut peak_uprush_wet_g = 0.0_f32;
    let mut peak_uprush_film_g = 0.0_f32;
    let mut peak_uprush_wet_s = 0.0_f32;
    let mut peak_uprush_film_s = 0.0_f32;
    let mut first_flood_checked = 0usize;
    let mut first_flood_strand_max = 0.0_f32;
    let mut ever_flooded = vec![false; (GRID * GRID) as usize];

    for frame_k in 0..600 {
        clock += 1.0 / 60.0;
        step_gpu(&ctx, &lq, &cam_pac, clock, 0.7, 0.0, [8.0, 0.0], 2.8, &[]);
        if frame_k % 6 != 0 {
            continue;
        }
        let ph = read_rgba16f(&ctx, lq.phase_texture(), GRID, GRID);
        for iz in 96..122 {
            for ix in 128..136 {
                let id = idx(ix, iz);
                let p = ph[id];
                if !ever_flooded[id] && p[0] > 0.85 {
                    ever_flooded[id] = true;
                    first_flood_checked += 1;
                    first_flood_strand_max = first_flood_strand_max.max(p[3]);
                }
                peak_uprush_wet_g = peak_uprush_wet_g.max(p[0]);
                peak_uprush_film_g = peak_uprush_film_g.max(p[1]);
            }
        }
        for iz in 134..160 {
            for ix in 128..134 {
                let id = idx(ix, iz);
                let p = ph[id];
                if !ever_flooded[id] && p[0] > 0.85 {
                    ever_flooded[id] = true;
                    first_flood_checked += 1;
                    first_flood_strand_max = first_flood_strand_max.max(p[3]);
                }
                peak_uprush_wet_s = peak_uprush_wet_s.max(p[0]);
                peak_uprush_film_s = peak_uprush_film_s.max(p[1]);
            }
        }
    }
    if peak_uprush_wet_g <= 0.85 || peak_uprush_wet_s <= 0.85 {
        let st = read_rgba16f(&ctx, lq.state_texture(), GRID, GRID);
        let ph = read_rgba16f(&ctx, lq.phase_texture(), GRID, GRID);
        let row_g: Vec<_> = (122..134).map(|ix| (ix, st[idx(ix, 112)][0], ph[idx(ix, 112)][0])).collect();
        let row_s: Vec<_> = (122..134).map(|ix| (ix, st[idx(ix, 144)][0], ph[idx(ix, 144)][0])).collect();
        panic!("uprush debug: gentle={row_g:?}\nsteep={row_s:?}\npeaks=({peak_uprush_wet_g:.3},{peak_uprush_film_g:.3},{peak_uprush_wet_s:.3},{peak_uprush_film_s:.3})");
    }
    assert!(
        peak_uprush_wet_g > 0.85 && peak_uprush_film_g > 0.85 && peak_uprush_wet_s > 0.85 && peak_uprush_film_s > 0.85,
        "uprush must saturate wet & film on both gentle ({peak_uprush_wet_g:.3}, {peak_uprush_film_g:.3}) and steep ({peak_uprush_wet_s:.3}, {peak_uprush_film_s:.3}) beaches"
    );
    assert!(
        first_flood_checked > 0 && first_flood_strand_max < 0.02,
        "pure uprush inundation must NOT deposit strandline (checked={first_flood_checked}, max_strand={first_flood_strand_max:.4})"
    );

    // 3) Drop forcing to calm (`swell_hs = 0`) and let swash retreat & drain for 600 frames (10.0 s)
    let mut retreat_strand_peak = 0.0_f32;
    for frame_k in 0..600 {
        clock += 1.0 / 60.0;
        step_gpu(&ctx, &lq, &cam_pac, clock, 0.0, 0.0, [0.0, 0.0], 0.0, &[]);
        if frame_k % 20 == 0 || frame_k == 599 {
            let ph = read_rgba16f(&ctx, lq.phase_texture(), GRID, GRID);
            for iz in 96..160 {
                for ix in 125..165 {
                    retreat_strand_peak = retreat_strand_peak.max(ph[idx(ix, iz)][3]);
                }
            }
        }
    }
    let after_retreat = read_rgba16f(&ctx, lq.phase_texture(), GRID, GRID);
    assert!(
        retreat_strand_peak > 0.06,
        "retreating swash must deposit visible strandline bubble lace (peak={retreat_strand_peak:.4}, uprush={first_flood_strand_max:.4})"
    );

    // Compare drained `film` on exposed supratidal sand: steep slope (iz 136..158) vs gentle slope (iz 98..120).
    // Filter strictly to truly exposed dry cells (`h < 4.5 mm`, `0.25 < wet < 0.99`) that saturated during uprush.
    let st_retreat = read_rgba16f(&ctx, lq.state_texture(), GRID, GRID);
    let ox_p = (cam_pac.eye.x / CELL_M).floor() as i32 - (GRID / 2) as i32;
    let oz_p = (cam_pac.eye.z / CELL_M).floor() as i32 - (GRID / 2) as i32;
    let avg_exposed = |z0: usize, z1: usize, x0: usize, x1: usize| -> (f32, f32, f32, usize) {
        let mut f_sum = 0.0_f32;
        let mut w_sum = 0.0_f32;
        let mut ratio_sum = 0.0_f32;
        let mut cnt = 0usize;
        for iz in z0..z1 {
            let wz = (oz_p + iz as i32) as f64 * CELL_M as f64 + 0.5 * CELL_M as f64;
            for ix in x0..x1 {
                let wx = (ox_p + ix as i32) as f64 * CELL_M as f64 + 0.5 * CELL_M as f64;
                let bed_y = two_slope(wx, wz)[0];
                let h_now = (SEA_Y + st_retreat[idx(ix, iz)][0]) - bed_y;
                let p = after_retreat[idx(ix, iz)];
                if h_now < 0.0045 && p[0] > 0.25 && p[0] < 0.99 && p[1] > 0.005 && p[1] < 0.98 {
                    f_sum += p[1];
                    w_sum += p[0];
                    ratio_sum += (-p[1].ln()) / (-p[0].ln()).max(1e-4);
                    cnt += 1;
                }
            }
        }
        let d = cnt.max(1) as f32;
        (f_sum / d, w_sum / d, ratio_sum / d, cnt)
    };
    let (film_gentle, wet_gentle, ratio_gentle, cnt_g) = avg_exposed(98, 120, 128, 165);
    let (film_steep, wet_steep, ratio_steep, cnt_s) = avg_exposed(136, 158, 128, 155);
    assert!(cnt_g > 0 && cnt_s > 0, "both slopes must have draining exposed cells: gentle={cnt_g}, steep={cnt_s}");
    assert!(
        wet_gentle > film_gentle && wet_steep > film_steep,
        "film must drain faster than porous wetness dries: gentle=({wet_gentle:.4},{film_gentle:.4}), steep=({wet_steep:.4},{film_steep:.4})"
    );
    assert!(
        ratio_steep > ratio_gentle * 1.15,
        "steeper slope must drain mirror film faster than gentle slope: steep ratio={ratio_steep:.2} (film={film_steep:.4}, wet={wet_steep:.4}, n={cnt_s}) vs gentle ratio={ratio_gentle:.2} (film={film_gentle:.4}, wet={wet_gentle:.4}, n={cnt_g})"
    );

    // --- E2: Foam advection along water velocity + wind drift ---
    let cam = cam_at(0.0, 6.0, 0.0);
    let lq_adv = LiquidGpu::new(&ctx.device);
    let flat_water = Arc::new(|_wx: f64, _wz: f64| -> [f32; 4] { [SEA_Y - 1.5, 25.0, 0.5, 20.0] });
    lq_adv.set_bed_sampler(SEA_Y, true, flat_water);
    let mut t = 0.0_f64;
    // Inject splash foam at x = -4 m, z = 0 m with strong +X velocity and wind
    let splash = [LiquidImpulse::new([-4.0, SEA_Y, 0.0], 1.8, [3.8, -2.0, 0.0], 1.8)];
    for _ in 0..12 {
        t += 1.0 / 60.0;
        step_gpu(&ctx, &lq_adv, &cam, t, 0.0, 0.0, [16.0, 0.0], 0.0, &splash);
    }
    let ph0 = read_rgba16f(&ctx, lq_adv.phase_texture(), GRID, GRID);
    for _ in 0..80 {
        t += 1.0 / 60.0;
        step_gpu(&ctx, &lq_adv, &cam, t, 0.0, 0.0, [16.0, 0.0], 0.0, &[]);
    }
    let ph1 = read_rgba16f(&ctx, lq_adv.phase_texture(), GRID, GRID);

    let foam_centroid_x = |ph: &[[f32; 4]]| -> (f32, f32) {
        let mut xw = 0.0_f64;
        let mut w = 0.0_f64;
        for iz in 108..148 {
            for ix in 100..160 {
                let f = ph[idx(ix, iz)][2] as f64;
                if f > 1e-4 {
                    xw += ix as f64 * f;
                    w += f;
                }
            }
        }
        ((xw / w.max(1e-12)) as f32, w as f32)
    };
    let (cx0, fw0) = foam_centroid_x(&ph0);
    let (cx1, fw1) = foam_centroid_x(&ph1);
    assert!(fw0 > 0.05 && fw1 > 0.01, "foam patch must spawn and persist: fw0={fw0}, fw1={fw1}");
    assert!(cx1 > cx0 + 0.5, "foam must advect downstream in +X with current & wind: cx0={cx0:.2} -> cx1={cx1:.2}");
}

/// (f) Verify `Q_LIQUID_SIM` GPU timestamps resolve cleanly when active and idle,
/// and print actual dual-cascade compute GPU time on this adapter.
#[test]
fn gpu_liquid_sim_timestamps_resolve_and_stay_fast() {
    let ctx = ctx();
    if !ctx.timestamps {
        eprintln!("liquid timestamp test: skipped (adapter lacks TIMESTAMP_QUERY)");
        return;
    }
    let lq = LiquidGpu::new(&ctx.device);
    let bed = Arc::new(|wx: f64, _wz: f64| -> [f32; 4] {
        [SEA_Y + (wx as f32 - 10.0) * 0.05, (10.0 - wx as f32).clamp(-45.0, 80.0), 1.0, 20.0]
    });
    lq.set_bed_sampler(SEA_Y, true, bed);

    let cam = cam_at(0.0, 8.0, 0.0);
    // Warm up past init 6-substep frame
    for k in 0..4 {
        step_gpu(&ctx, &lq, &cam, (k as f64 + 1.0) / 60.0, 0.3, 0.5, [6.0, 2.0], 1.6, &[]);
    }

    const ACTIVE_FRAMES: u32 = 8;
    let total_q = (ACTIVE_FRAMES + 1) * 2;
    let qs = ctx.device.create_query_set(&wgpu::QuerySetDescriptor {
        label: Some("liquid-ts-test"),
        ty: wgpu::QueryType::Timestamp,
        count: total_q,
    });
    let resolve = ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: 256,
        usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let read = ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: 256,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });

    let scope = ctx.device.push_error_scope(wgpu::ErrorFilter::Validation);
    // Active frames: 2 Cascade 0 + 2 Cascade 1 substeps per frame, submitted cleanly per frame
    for i in 0..ACTIVE_FRAMES {
        lq.update(&ctx.queue, &cam, true, (5 + i) as f64 / 60.0, 0.3, 0.5, [6.0, 2.0], 1.6, &[]);
        let mut enc = ctx.device.create_command_encoder(&Default::default());
        lq.encode_compute(&mut enc, Some((&qs, i * 2)));
        ctx.queue.submit([enc.finish()]);
    }
    // Final slot: idle frame (disabled -> empty timestamp pass)
    lq.update(&ctx.queue, &cam, false, (5 + ACTIVE_FRAMES) as f64 / 60.0, 0.0, 0.0, [0.0, 0.0], 0.0, &[]);
    let mut enc_idle = ctx.device.create_command_encoder(&Default::default());
    lq.encode_compute(&mut enc_idle, Some((&qs, ACTIVE_FRAMES * 2)));
    ctx.queue.submit([enc_idle.finish()]);

    let mut enc_res = ctx.device.create_command_encoder(&Default::default());
    enc_res.resolve_query_set(&qs, 0..total_q, &resolve, 0);
    enc_res.copy_buffer_to_buffer(&resolve, 0, &read, 0, total_q as u64 * 8);
    ctx.queue.submit([enc_res.finish()]);
    let bytes = read_mapped(&ctx, &read).unwrap();
    if let Some(e) = pollster::block_on(scope.pop()) {
        panic!("liquid_sim timestamp validation error: {e}");
    }

    let ts: Vec<u64> = bytes[..(total_q as usize * 8)].chunks_exact(8).map(|c| u64::from_le_bytes(c.try_into().unwrap())).collect();
    let period_ns = ctx.queue.get_timestamp_period() as f64;
    let mut active_samples: Vec<f64> = (0..ACTIVE_FRAMES as usize)
        .filter_map(|i| {
            let (a, b) = (ts[i * 2], ts[i * 2 + 1]);
            (a != 0 && b > a).then(|| (b - a) as f64 * period_ns / 1e6)
        })
        .collect();
    active_samples.sort_by(|a, b| a.total_cmp(b));
    let idle_a = ts[ACTIVE_FRAMES as usize * 2];
    let idle_b = ts[ACTIVE_FRAMES as usize * 2 + 1];
    let idle_ms = if idle_b >= idle_a { (idle_b - idle_a) as f64 * period_ns / 1e6 } else { 0.0 };
    assert!(!active_samples.is_empty(), "active liquid_sim timestamp pairs must resolve: {ts:?}");
    let med_ms = active_samples[active_samples.len() / 2];
    eprintln!(
        "liquid_sim GPU timestamps ({}/{} resolved): median active (C0+C1) = {med_ms:.3} ms, samples = {:?}, idle = {idle_ms:.3} ms",
        active_samples.len(),
        ACTIVE_FRAMES,
        active_samples.iter().map(|v| format!("{v:.3}")).collect::<Vec<_>>()
    );
    assert!(idle_ms < 0.05, "idle liquid_sim pass must stay ~0 ms: {idle_ms:.3} ms");
    assert!(med_ms < 0.5, "dual-cascade liquid_sim compute exceeded 0.5 ms target: median={med_ms:.3} ms");
}

/// Compare the same rain sequence with the surveyed inlet present and absent.
/// The centre of the fine cascade is the cell containing the opening.
#[test]
fn gpu_inlet_lowers_the_local_water_surface() {
    use eo_street::{BuildingIndex, StreetCity, StreetOptions, StreetWorld, Terrain};
    let opts = GpuOptions::default();
    let ctx = match GpuContext::new(GpuContext::create_instance(&opts), None, opts) {
        Ok(c) => c,
        Err(e) if e.to_string().contains("no GPU adapter") => {
            eprintln!("SKIP inlet GPU readback: {e}");
            return;
        }
        Err(e) => panic!("{e}"),
    };
    let f = eo_data::Frame::sf();
    let [x,z] = eo_data::groundscale::plan([
        (-122.4055704 - f.center_lon) * f.m_per_deg_lon,
        (f.center_lat - 37.7907902) * f.m_per_deg_lat,
    ]);
    let mut city = StreetCity::load().unwrap();
    city.segments.retain(|s| s.points.iter().any(|q| (q[0]-x).hypot(q[1]-z) < 150.));
    let mut o = StreetOptions::load().unwrap();
    o.streetscape = false;
    let paths = eo_data::DataPaths::discover().unwrap();
    let terrain = Terrain {
        grid: Arc::new(eo_data::ElevationGrid::load(&paths).unwrap()),
        carpet_lift: o.open_ground_lift,
    };
    let streets = Arc::new(StreetWorld::build(o, StreetCity { segments: city.segments, ..Default::default() },
        terrain, BuildingIndex::new(vec![])));
    let inlet = streets.inlets_near(eo_street::tile_key(x,z)).into_iter()
        .min_by(|a,b| {
            let d = |p: [f64;2]| (p[0]-x).hypot(p[1]-z);
            d(a.opening).total_cmp(&d(b.opening))
        }).unwrap();
    let cam = cam_at(inlet.opening[0] as f32, inlet.elevation as f32 + 1.0, inlet.opening[1] as f32);
    let sample = |active, fill| {
        let gpu = LiquidGpu::new(&ctx.device);
        gpu.configure_micro(true, fill);
        gpu.set_bed_sampler(SEA_Y, false, Arc::new(move |_,_| [inlet.elevation as f32, -400., 0., 20.]));
        if active { gpu.set_inlet_source(streets.clone()); }
        for i in 1..=12 {
            let rows = step_gpu(&ctx, &gpu, &cam, i as f64 / 60., 0., 0.75, [0.;2], 0., &[]);
            assert_eq!(rows[1][3], 2.0);
        }
        read_rgba16f(&ctx, gpu.micro_texture(), MICRO_GRID, MICRO_GRID)
    };
    let base = sample(false, None);
    let wet = sample(true, None);
    let empty = sample(true, Some(0.0));
    let thin = sample(true, Some(0.1));
    let pooled = sample(true, Some(0.72));
    let c = MICRO_GRID as usize / 2;
    let difference = |x,z| wet[idx(x,z)][0] - base[idx(x,z)][0];
    let drop = -difference(c,c);
    eprintln!("measured inlet drawdown {:.2} mm", drop * 1000.);
    assert!(drop > 0.001 && drop < 0.020);
    assert!(difference(c+40,c).abs() < 0.0001);
    let center = idx(c, c);
    let drawdown = |h: f32| base[center][0] - h;
    assert_eq!(drawdown(empty[center][0]), 0.0);
    let low = drawdown(thin[center][0]);
    let high = drawdown(pooled[center][0]);
    eprintln!("inlet drawdown at 10% / 72% fill {:.3} / {:.3} mm", low * 1000., high * 1000.);
    assert!(low > 0. && low < high && high < drop);
}
