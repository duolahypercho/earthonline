//! the sea on the GPU. A planted scene: a seabed slab, a land block
//! standing out of the sea along x < -100 m, and the flat sea quad.
//!
//! - `fft_matches_the_cpu_sum`: the two-dispatch transform (water_fft.wgsl)
//!   writes, per cascade, the height eo-water's CPU sum over the same
//!   spectrum gives at the layer's texels (half-float precision). waves: the
//!   spectrum is the sea state's, built on the GPU (water_spectrum.wgsl); the
//!   CPU sum runs over eo-water's twin of it (`waves::build`), and the GPU's
//!   h0 matches that twin.
//! - `whitecaps_form_on_the_gpu` (waves): after a capture's warm-up the FFT's
//!   foam layers cover about the fraction the plan aims for in the
//!   afternoon westerly (within a factor of three), and none on a calm morning.
//! - `a_new_sea_plan_eases_in`: in play (not a still) a new sea plan's
//!   spectrum is drawn a share of the way each frame, 1 - exp(-dt / 3 s),
//!   and outright after 15 s; the first plan and `--no-sea-ease` draw it at
//!   once, as before.
//! - `water_draws_where_the_field_says_water`: with the water pass on, the
//!   flat sea quad stands down, patches over the water are drawn, the water
//!   changes the frame over the sea and leaves the land block alone; a view
//!   of the sky draws no patch; `--no-water` (off) draws the quad as before.

use eo_render::camera::Camera;
use eo_render::scene::{GpuObject, ObjectKind, Vertex};
use eo_render::{GpuContext, GpuOptions, Renderer, Targets, read_mapped, wgpu};
use eo_water::field::{ShoreField, to_half_three};
use glam::Vec3;

const W: u32 = 320;
const H: u32 = 180;

fn ctx() -> GpuContext {
    let opts = GpuOptions::default();
    GpuContext::new(GpuContext::create_instance(&opts), None, opts).expect("a GPU adapter is required")
}

fn boxed(verts: &mut Vec<Vertex>, idx: &mut Vec<u32>, objects: &mut Vec<GpuObject>, kind: ObjectKind, min: Vec3, max: Vec3, color: u32) {
    let base = verts.len() as i32;
    let first = idx.len() as u32;
    for i in 0..8 {
        let p = Vec3::new(if i & 1 != 0 { max.x } else { min.x }, if i & 2 != 0 { max.y } else { min.y }, if i & 4 != 0 { max.z } else { min.z });
        verts.push(Vertex { pos: p.to_array(), normal: 0, color });
    }
    for f in [[0, 1, 3, 2], [4, 6, 7, 5], [0, 4, 5, 1], [2, 3, 7, 6], [0, 2, 6, 4], [1, 5, 7, 3]] {
        idx.extend_from_slice(&[f[0], f[1], f[2], f[0], f[2], f[3]]);
    }
    objects.push(GpuObject::new(kind, min.to_array(), max.to_array(), first, 36, base));
}

/// Water east of x = -100 m: signed distance x + 100, capped.
fn test_field() -> ShoreField {
    let (w, h) = (65usize, 65usize);
    let (origin, size) = ([-512.0, -512.0], [1024.0, 1024.0]);
    let mut half = vec![0u16; w * h * 2];
    for r in 0..h {
        for c in 0..w {
            let x = origin[0] + size[0] * c as f64 / (w - 1) as f64;
            half[(r * w + c) * 2] = to_half_three((x + 100.0).clamp(-400.0, 400.0));
            half[(r * w + c) * 2 + 1] = to_half_three(0.0);
        }
    }
    ShoreField { origin, size, width: w, height: h, half, range: [-400.0, 400.0], beach_texels: 0, bake_ms: 0.0 }
}

fn setup(ctx: &GpuContext, water_optics: bool) -> (Renderer, eo_water::WaterData) {
    setup_profiles(ctx, water_optics, false)
}

fn setup_profiles(ctx: &GpuContext, water_optics: bool, water_profiles: bool) -> (Renderer, eo_water::WaterData) {
    setup_view(ctx, water_optics, water_profiles, false)
}

fn setup_view(ctx: &GpuContext, water_optics: bool, water_profiles: bool, clear_water: bool) -> (Renderer, eo_water::WaterData) {
    setup_detail(ctx, water_optics, water_profiles, clear_water, false)
}

fn setup_detail(ctx: &GpuContext, water_optics: bool, water_profiles: bool, clear_water: bool, wave_optics: bool) -> (Renderer, eo_water::WaterData) {
    setup_surface(ctx, water_optics, water_profiles, clear_water, wave_optics, false)
}

fn setup_surface(ctx: &GpuContext, water_optics: bool, water_profiles: bool, clear_water: bool, wave_optics: bool, bubbles: bool) -> (Renderer, eo_water::WaterData) {
    let (mut v, mut i, mut o) = (vec![], vec![], vec![]);
    let sand = 0xff60_7080;
    boxed(&mut v, &mut i, &mut o, ObjectKind::Terrain, Vec3::new(-400.0, -8.0, -400.0), Vec3::new(400.0, -6.0, 400.0), sand);
    boxed(&mut v, &mut i, &mut o, ObjectKind::Building, Vec3::new(-400.0, -6.0, -400.0), Vec3::new(-100.0, 3.0, 400.0), 0xff40_8040);
    // The flat sea quad, as scene.rs builds it.
    let base = v.len() as i32;
    let first = i.len() as u32;
    let sea = -0.55f32;
    for (x, z) in [(-400.0f32, -400.0f32), (400.0, -400.0), (-400.0, 400.0), (400.0, 400.0)] {
        v.push(Vertex { pos: [x, sea, z], normal: 0, color: 0xff60_4a2e });
    }
    i.extend_from_slice(&[0, 2, 1, 1, 2, 3]);
    o.push(GpuObject::new(ObjectKind::Sea, [-400.0, sea, -400.0], [400.0, sea, 400.0], first, 6, base));
    let mut r = Renderer::from_parts(ctx, &v, &i, &o, wgpu::TextureFormat::Rgba8UnormSrgb, 1).unwrap();
    // No screen-space occlusion pass: it reads the HDR the water changes.
    r.look.set_options(&ctx.device, eo_render::look::LookOptions {
        ao: false,
        water_optics,
        water_profiles,
        clear_water,
        wave_optics,
        water_features: r.look.options.water_features | if bubbles { eo_render::water::FEAT_BUBBLES } else { 0 },
        ..r.look.options
    });
    let data = eo_water::WaterData { field: test_field(), field_from_cache: false, ms: 0.0 };
    r.attach_water(ctx, &eo_render::water::WaterInit { data: &data, extent: [-400.0, -400.0, 400.0, 400.0] });
    (r, data)
}

fn frame(ctx: &GpuContext, r: &Renderer, cam: &Camera, frames: usize) -> (Vec<u8>, [u32; 4]) {
    let color = ctx.device.create_texture(&wgpu::TextureDescriptor {
        label: Some("water-test"),
        size: wgpu::Extent3d { width: W, height: H, depth_or_array_layers: 1 },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8UnormSrgb,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let view = color.create_view(&Default::default());
    let targets = Targets::new(&ctx.device, W, H, wgpu::TextureFormat::Rgba8UnormSrgb, 1);
    let row = (W * 4).div_ceil(256) * 256;
    let buf = ctx.device.create_buffer(&wgpu::BufferDescriptor { label: None, size: row as u64 * H as u64, usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
    let counts = ctx.device.create_buffer(&wgpu::BufferDescriptor { label: None, size: 16, usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
    for k in 0..frames {
        r.update(&ctx.queue, cam);
        let mut enc = ctx.device.create_command_encoder(&Default::default());
        r.encode(&mut enc, &view, None, &targets.depth, None);
        if k + 1 == frames {
            enc.copy_texture_to_buffer(
                color.as_image_copy(),
                wgpu::TexelCopyBufferInfo { buffer: &buf, layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(row), rows_per_image: Some(H) } },
                wgpu::Extent3d { width: W, height: H, depth_or_array_layers: 1 },
            );
            if let Some(w) = r.water.get().filter(|_| r.water_active()) {
                enc.copy_buffer_to_buffer(w.counter_buffer(), 0, &counts, 0, 16);
            }
        }
        ctx.queue.submit([enc.finish()]);
        ctx.device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
    }
    let bytes = read_mapped(ctx, &buf).unwrap();
    let mut rgba = vec![];
    for y in 0..H as usize {
        rgba.extend_from_slice(&bytes[y * row as usize..y * row as usize + W as usize * 4]);
    }
    let c: [u32; 4] = if r.water_active() { bytemuck::pod_read_unaligned(&read_mapped(ctx, &counts).unwrap()[..16]) } else { [0; 4] };
    (rgba, c)
}

#[test]
fn fft_matches_the_cpu_sum() {
    let ctx = ctx();
    let (r, data) = setup(&ctx, false);
    let w = r.water.get().expect("water attached");
    w.set_always(true);
    // a fixed sea (the clear afternoon: swell, the Pacific's and the bay's wind seas).
    let state = eo_water::waves::sea_state(16.0, [0.0, 0.0], 0.0);
    w.set_sea(Some(eo_render::water::SeaInput::Fixed(state)));
    let t = 3.5;
    w.set_time(t);
    let cam = Camera::new(Vec3::new(0.0, 30.0, 200.0), 0.0, -0.4, W as f32 / H as f32);
    frame(&ctx, &r, &cam, 1);
    // The displacement layers: (dx, height, dz, foam) as half floats.
    let n = eo_water::spectrum::N as u32;
    let tex = w.displacement_texture();
    let row = n * 8;
    let buf = ctx.device.create_buffer(&wgpu::BufferDescriptor { label: None, size: (row * n * 4) as u64, usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
    let mut enc = ctx.device.create_command_encoder(&Default::default());
    enc.copy_texture_to_buffer(
        tex.as_image_copy(),
        wgpu::TexelCopyBufferInfo { buffer: &buf, layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(row), rows_per_image: Some(n) } },
        wgpu::Extent3d { width: n, height: n, depth_or_array_layers: 4 },
    );
    ctx.queue.submit([enc.finish()]);
    let b = read_mapped(&ctx, &buf).unwrap();
    let height = |c: u32, x: u32, z: u32| {
        let at = ((c * n * n + z * n + x) * 8 + 2) as usize;
        eo_water::field::half_to_f32(u16::from_le_bytes([b[at], b[at + 1]])) as f64
    };
    let _ = &data;
    let plan = w.plan().expect("waves: a plan");
    let sp = &eo_water::waves::build(&plan, &eo_water::waves::gaussians());
    // the GPU's h0 is the CPU twin's (f32 against f64).
    {
        let h0b = w.h0_buffer();
        let rb = ctx.device.create_buffer(&wgpu::BufferDescriptor { label: None, size: h0b.size(), usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
        let mut enc = ctx.device.create_command_encoder(&Default::default());
        enc.copy_buffer_to_buffer(h0b, 0, &rb, 0, h0b.size());
        ctx.queue.submit([enc.finish()]);
        let raw = read_mapped(&ctx, &rb).unwrap();
        let gpu: Vec<[f32; 4]> = bytemuck::pod_collect_to_vec(&raw[..sp.h0.len() * 16]);
        let peak = sp.h0.iter().flat_map(|t| t.iter()).fold(0f32, |m, v| m.max(v.abs())) as f64;
        let mut worst_h0 = 0f64;
        for (g, c) in gpu.iter().zip(sp.h0.iter()) {
            for k in 0..4 {
                let e = (g[k] as f64 - c[k] as f64).abs() / (c[k].abs() as f64 * 1e-3 + peak * 1e-6);
                worst_h0 = worst_h0.max(e);
            }
        }
        eprintln!("waves: GPU h0 against the CPU twin, worst error over (1e-3 |h0| + 1e-6 peak): {worst_h0:.3}");
        assert!(worst_h0 <= 1.0, "the GPU's spectrum is not the CPU twin's ({worst_h0})");
    }
    let mut worst = [0f64; 4];
    let mut scale = [0f64; 4];
    for c in 0..4u32 {
        let size = sp.sizes[c as usize];
        for k in 0..24u32 {
            let (x, z) = ((k * 37 + 5) % n, (k * 91 + 11) % n);
            let cpu = sp.cascade_height_at(c as usize, x as f64 * size / n as f64, z as f64 * size / n as f64, t);
            let gpu = height(c, x, z);
            worst[c as usize] = worst[c as usize].max((cpu - gpu).abs());
            scale[c as usize] = scale[c as usize].max(cpu.abs());
        }
    }
    eprintln!("fft: worst |GPU - CPU| per cascade {worst:?} (largest |h| {scale:?})");
    for c in 0..4 {
        // f16 keeps 11 bits: 1e-3 of the field's scale, plus f32 summation.
        assert!(worst[c] <= 2e-3 * scale[c].max(0.01) + 2e-4, "cascade {c}: GPU height off the CPU sum by {} m", worst[c]);
    }
}

/// The surface the GPU's cascades 0-2 draw over a world point: their
/// displacement layers read as the vertex shader reads them (bilinear, the
/// tile wrapping, `w_casc_uv`) times each place's amplitude, the field point
/// whose displaced position lands on (x, z) found by brute force (a 2 cm
/// lattice, then Newton), its height. `layers[c][texel] = (dx, h, dz)`.
fn gpu_surface(layers: &[Vec<[f64; 3]>], amp: [f64; 3], x: f64, z: f64, reach: f64) -> f64 {
    let n = eo_water::spectrum::N;
    let read = |qx: f64, qz: f64| -> [f64; 3] {
        let mut o = [0.0; 3];
        for c in 0..3 {
            let s = eo_water::waves::SIZES[c];
            let (u, v) = (qx / s * n as f64, qz / s * n as f64);
            let (fu, fv) = (u.floor(), v.floor());
            let (tu, tv) = (u - fu, v - fv);
            let wrap = |i: f64| (i as i64).rem_euclid(n as i64) as usize;
            let (i0, j0) = (wrap(fu), wrap(fv));
            let (i1, j1) = ((i0 + 1) % n, (j0 + 1) % n);
            let l = &layers[c];
            for q in 0..3 {
                let a = l[j0 * n + i0][q] * (1.0 - tu) + l[j0 * n + i1][q] * tu;
                let b = l[j1 * n + i0][q] * (1.0 - tu) + l[j1 * n + i1][q] * tu;
                o[q] += amp[c] * (a * (1.0 - tv) + b * tv);
            }
        }
        o
    };
    let miss = |qx: f64, qz: f64| {
        let d = read(qx, qz);
        (qx + d[0] - x, qz + d[2] - z)
    };
    let step = 0.02;
    let k = (reach / step).ceil() as i64;
    let mut best = (f64::MAX, x, z);
    for j in -k..=k {
        for i in -k..=k {
            let (qx, qz) = (x + i as f64 * step, z + j as f64 * step);
            let (a, b) = miss(qx, qz);
            if a.hypot(b) < best.0 {
                best = (a.hypot(b), qx, qz);
            }
        }
    }
    let (mut qx, mut qz) = (best.1, best.2);
    for _ in 0..60 {
        let (ex, ez) = miss(qx, qz);
        if ex.hypot(ez) < 1e-9 {
            break;
        }
        let d = 1e-4;
        let (ax, az) = miss(qx + d, qz);
        let (bx, bz) = miss(qx - d, qz);
        let (cx, cz) = miss(qx, qz + d);
        let (dx, dz) = miss(qx, qz - d);
        let (j11, j21, j12, j22) = ((ax - bx) / (2.0 * d), (az - bz) / (2.0 * d), (cx - dx) / (2.0 * d), (cz - dz) / (2.0 * d));
        let det = j11 * j22 - j12 * j21;
        if det.abs() < 1e-9 {
            break;
        }
        let (sx, sz) = ((j22 * ex - j12 * ez) / det, (-j21 * ex + j11 * ez) / det);
        let r = (0.05 / sx.hypot(sz)).min(1.0);
        qx -= sx * r;
        qz -= sz * r;
    }
    read(qx, qz)[1]
}

/// The physics' height over a point (eo-water `sea::SeaGrid::sample`, the
/// exact inverse of the horizontal displacement) is the height of the
/// surface the GPU draws there: the GPU's displacement layers are the CPU
/// grid's fields (the choppiness's sign and size included), and over world
/// points on a storm sea the CPU's exact reading lands on the GPU's surface
/// (found by brute force on the GPU's own layers) within the layers' half-float
/// precision, where the first-order reading misses it by centimetres.
#[test]
fn the_physics_height_is_the_drawn_surface() {
    let ctx = ctx();
    let (r, _data) = setup(&ctx, false);
    let w = r.water.get().expect("water attached");
    w.set_always(true);
    let state = eo_water::waves::sea_state(15.0, [11.5, 4.2], 4.0);
    w.set_sea(Some(eo_render::water::SeaInput::Fixed(state)));
    let t = 41.3;
    w.set_time(t);
    let cam = Camera::new(Vec3::new(0.0, 30.0, 200.0), 0.0, -0.4, W as f32 / H as f32);
    frame(&ctx, &r, &cam, 1);
    let n = eo_water::spectrum::N as u32;
    let tex = w.displacement_texture();
    let row = n * 8;
    let buf = ctx.device.create_buffer(&wgpu::BufferDescriptor { label: None, size: (row * n * 4) as u64, usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
    let mut enc = ctx.device.create_command_encoder(&Default::default());
    enc.copy_texture_to_buffer(
        tex.as_image_copy(),
        wgpu::TexelCopyBufferInfo { buffer: &buf, layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(row), rows_per_image: Some(n) } },
        wgpu::Extent3d { width: n, height: n, depth_or_array_layers: 4 },
    );
    ctx.queue.submit([enc.finish()]);
    let b = read_mapped(&ctx, &buf).unwrap();
    let half = |at: usize| eo_water::field::half_to_f32(u16::from_le_bytes([b[at], b[at + 1]])) as f64;
    let layers: Vec<Vec<[f64; 3]>> = (0..3u32).map(|c| (0..n * n).map(|i| {
        let at = ((c * n * n + i) * 8) as usize;
        [half(at), half(at + 2), half(at + 4)]
    }).collect()).collect();
    let plan = w.plan().expect("waves: a plan");
    let sp = eo_water::waves::build(&plan, &eo_water::waves::gaussians());
    let field = eo_water::sea::SeaField::from_spectrum(&plan, &sp, eo_water::sea::Places::with(&plan, None, None));
    let g = field.grid(t);
    // the layers are the CPU grid's fields: height and the two displacements (the choppiness in them)
    let mut worst = [0f64; 3];
    let mut scale = [0f64; 3];
    for c in 0..3usize {
        for k in 0..64usize {
            let (i, j) = ((k * 37 + 5) % n as usize, (k * 91 + 11) % n as usize);
            let (gpu, cpu) = (layers[c][j * n as usize + i], g.cell(c, i, j));
            for (q, cq) in [(0, 3), (1, 0), (2, 4)] {
                worst[q] = worst[q].max((gpu[q] - cpu[cq]).abs());
                scale[q] = scale[q].max(cpu[cq].abs());
            }
        }
    }
    eprintln!("sea: GPU layers against the CPU grid, worst |dx|, |h|, |dz| {worst:.4?} m (largest {scale:.3?} m)");
    for q in 0..3 {
        assert!(worst[q] <= 2e-3 * scale[q].max(0.01) + 3e-4, "the GPU's displacement layer {q} is not the CPU grid's ({} m)", worst[q]);
    }
    let open = eo_water::sea::Shore { signed_m: 1000.0, beach: 0.0 };
    for (place, x0, z0) in [("storm, open Pacific", -14_000.0, -3_000.0), ("storm, the bay", 150.0, -120.0)] {
        let amp = eo_water::sea::Places::with(&plan, None, None).amp(x0, z0);
        let amp = [amp[0], amp[1], amp[2]];
        let mut reach = 0f64;
        for k in 0..400 {
            let s = g.sample_field_point(x0 + (k % 20) as f64 * 9.1, z0 + (k / 20) as f64 * 8.3, open);
            reach = reach.max(s.shift[0].hypot(s.shift[1]));
        }
        let (mut e_first, mut e_exact, mut rms) = (vec![], vec![], 0f64);
        for k in 0..24 {
            let (x, z) = (x0 + (k * 37 % 97) as f64 * 1.93, z0 + (k * 53 % 89) as f64 * 1.71);
            let drawn = gpu_surface(&layers, amp, x, z, reach + 0.1);
            rms += drawn * drawn;
            e_first.push((g.sample_with(x, z, open, eo_water::sea::Inverse::FirstOrder).height - drawn).abs());
            e_exact.push((g.sample_with(x, z, open, eo_water::sea::Inverse::Steps(eo_water::sea::INVERSE_STEPS)).height - drawn).abs());
        }
        let stat = |v: &[f64]| ((v.iter().map(|e| e * e).sum::<f64>() / v.len() as f64).sqrt(), v.iter().fold(0f64, |m, e| m.max(*e)));
        let (f, e) = (stat(&e_first), stat(&e_exact));
        eprintln!(
            "sea: {place}: drawn surface rms {:.3} m, displacement up to {reach:.2} m; |physics - GPU surface| first order rms {:.1} mm (max {:.1}), exact ({} steps) rms {:.1} mm (max {:.1})",
            (rms / 24.0).sqrt(), f.0 * 1e3, f.1 * 1e3, eo_water::sea::INVERSE_STEPS, e.0 * 1e3, e.1 * 1e3
        );
        // the half floats keep 11 bits: a few millimetres on metre-scale layers
        assert!(e.1 < 0.006 + 2e-3 * reach, "{place}: the exact height misses the GPU's surface by {} m", e.1);
        assert!(e.0 < 0.5 * f.0, "{place}: the exact height ({} m rms) is not closer than the first order ({} m)", e.0, f.0);
    }
}

/// the fraction of cascade c's texels whose foam (z Pacific, w bay) is over 0.3.
fn foam_cover(ctx: &GpuContext, tex: &wgpu::Texture, c: u32, ch: usize) -> f64 {
    let n = eo_water::spectrum::N as u32;
    let row = n * 8;
    let buf = ctx.device.create_buffer(&wgpu::BufferDescriptor { label: None, size: (row * n) as u64, usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
    let mut enc = ctx.device.create_command_encoder(&Default::default());
    enc.copy_texture_to_buffer(
        wgpu::TexelCopyTextureInfo { texture: tex, mip_level: 0, origin: wgpu::Origin3d { x: 0, y: 0, z: c }, aspect: wgpu::TextureAspect::All },
        wgpu::TexelCopyBufferInfo { buffer: &buf, layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(row), rows_per_image: Some(n) } },
        wgpu::Extent3d { width: n, height: n, depth_or_array_layers: 1 },
    );
    ctx.queue.submit([enc.finish()]);
    let b = read_mapped(ctx, &buf).unwrap();
    let mut on = 0usize;
    for t in 0..(n * n) as usize {
        let at = t * 8 + ch * 2;
        if eo_water::field::half_to_f32(u16::from_le_bytes([b[at], b[at + 1]])) > 0.3 {
            on += 1;
        }
    }
    on as f64 / (n * n) as f64
}

#[test]
fn whitecaps_form_on_the_gpu() {
    let ctx = ctx();
    let (r, _data) = setup(&ctx, false);
    let w = r.water.get().expect("water attached");
    w.set_always(true);
    w.set_time(20.0);
    let cam = Camera::new(Vec3::new(0.0, 30.0, 200.0), 0.0, -0.4, W as f32 / H as f32);
    let mut got = vec![];
    for (name, hour) in [("afternoon", 16.0), ("morning", 7.5)] {
        w.set_sea(Some(eo_render::water::SeaInput::Fixed(eo_water::waves::sea_state(hour, [0.0, 0.0], 0.0))));
        frame(&ctx, &r, &cam, 2);
        let plan = w.plan().unwrap();
        let tex = w.derivative_texture();
        let per: Vec<f64> = (0..3).map(|c| foam_cover(&ctx, &tex, c, 3)).collect();
        let cover = 1.0 - per.iter().map(|v| 1.0 - v).product::<f64>();
        eprintln!("waves: GPU bay foam, {name}: cover {cover:.4} (aim {:.4}), per cascade {per:.4?}; thresholds {:.3?}", plan.cover[1], plan.thr[1]);
        got.push((cover, plan.cover[1]));
    }
    assert!(got[0].0 > got[0].1 / 3.0 && got[0].0 < got[0].1 * 3.0, "afternoon foam cover {:?}", got[0]);
    assert!(got[1].0 < 1e-3, "foam on a calm morning {:?}", got[1]);
}

fn save_foam_views(images: &[(&str, &[u8])]) {
    let Some(dir) = std::env::var_os("EO_BUBBLE_FIXTURE_OUT") else { return };
    for &(name, bytes) in images {
        let path = std::path::Path::new(&dir).join(format!("{name}.png"));
        let mut enc = png::Encoder::new(std::fs::File::create(path).unwrap(), W, H);
        enc.set_color(png::ColorType::Rgba);
        enc.set_depth(png::BitDepth::Eight);
        enc.write_header().unwrap().write_image_data(bytes).unwrap();
    }
}

#[test]
fn bubble_caps_open_nearby_foam_and_leave_distant_water_alone() {
    let ctx = ctx();
    let render = |bubbles| {
        let (r, _) = setup_surface(&ctx, true, false, false, true, bubbles);
        let water = r.water.get().unwrap();
        water.set_always(true);
        water.set_time(20.0);
        water.set_sea(Some(eo_render::water::SeaInput::Fixed(eo_water::waves::sea_state(16., [16., 0.], 4.))));
        let view = |eye, fov| {
            let mut cam = Camera::new(eye, 0., -1.4, W as f32 / H as f32);
            cam.fov_y_deg = fov;
            let (image, counts) = frame(&ctx, &r, &cam, 3);
            assert!(counts[0] > 0);
            image
        };
        // A small field of view can fall between strands. Sample the
        // centre and the foreground of this same breaker at the same time.
        let eye = Vec3::new(0.0, 2.0, 0.0);
        [
            view(eye, 52.0),
            view(Vec3::new(0.0, 90.0, 0.0), 52.0),
            view(eye, 4.0),
            view(eye + Vec3::new(0.6, 0.0, 1.0), 4.0),
        ]
    };
    let [before, far, macro_before, front_before] = render(false);
    let [after, far_after, macro_after, front_after] = render(true);
    save_foam_views(&[
        ("off", &before), ("on", &after), ("macro-off", &macro_before), ("macro-on", &macro_after),
        ("front-off", &front_before), ("front-on", &front_after),
    ]);
    // Gaps in white foam expose darker water underneath. Don't count
    // single-level rounding differences from different GPU pipelines.
    let openings = |old: &[u8], new: &[u8]| {
        old.chunks_exact(4).zip(new.chunks_exact(4)).filter(|(a, b)| a[0].saturating_sub(b[0]) > 8).count()
    };
    let opened = openings(&before, &after);
    let changed_far = far.iter().zip(&far_after).filter(|(a, b)| a.abs_diff(**b) > 2).count();
    eprintln!("caps opened {opened} pixels, distant channels changed {changed_far}");
    assert!(opened > 50, "no near foam opened");
    assert!(changed_far < 10, "changed distant water");
    assert!(openings(&macro_before, &macro_after) > 50, "no close-up foam opened");
    let rims = [&macro_after, &front_after].into_iter()
        .flat_map(|view| view.chunks_exact(4)).filter(|pixel| pixel[0] > 190).count();
    assert!(rims > 50, "lost the highlights in both close-ups ({rims})");
}

#[test]
fn a_breaking_crest_has_open_water_and_bright_foam_at_swimming_height() {
    // Play uses the regular wave path. A view across the surface averages
    // many small bubbles into each pixel, unlike the overhead macro shot.
    let ctx = ctx();
    let render = |bubbles| {
        let (r, _) = setup_surface(&ctx, true, false, false, false, bubbles);
        let water = r.water.get().unwrap();
        water.set_always(true);
        water.set_time(20.0);
        water.set_sea(Some(eo_render::water::SeaInput::Fixed(eo_water::waves::sea_state(16., [16., 0.], 4.))));
        let mut cam = Camera::new(Vec3::new(0., 1.5, 0.), 0., -0.22, W as f32 / H as f32);
        cam.fov_y_deg = 15.;
        frame(&ctx, &r, &cam, 3).0
    };
    let before = render(false);
    let after = render(true);
    save_foam_views(&[("crest-off", &before), ("crest-on", &after)]);
    // Within the original bright cap, retain highlights as well as gaps.
    // Erasing the breaker or dimming it uniformly should both fail.
    let mut openings = 0;
    let mut bright = 0;
    for (old, new) in before.chunks_exact(4).zip(after.chunks_exact(4)) {
        if old[0] > 210 {
            openings += usize::from(new[0] < 160);
            bright += usize::from(new[0] > 210);
        }
    }
    eprintln!("grazing crest: {openings} openings, {bright} highlights");
    assert!(openings > 50 && bright > 50, "gaps {openings}, highlights {bright}");
}

#[test]
fn profiles_change_the_water_only() {
    let ctx = ctx();
    let render = |enabled| {
        let (r, _) = setup_profiles(&ctx, false, enabled);
        let water = r.water.get().unwrap();
        water.set_always(true);
        water.set_time(2.0);
        // Look down across the waterline, with the test block to the left.
        let cam = Camera::new(Vec3::new(-100.0, 25.0, 0.0), 0.0, -1.25, W as f32 / H as f32);
        let (image, counts) = frame(&ctx, &r, &cam, 3);
        assert!(counts[0] > 0);
        image
    };
    let old = render(false);
    let new = render(true);
    let delta = |x: u32| {
        let mut total = 0;
        for y in H / 4..3 * H / 4 {
            for xx in x..x + W / 4 {
                let i = ((y * W + xx) * 4) as usize;
                total += (0..3).map(|k| old[i + k].abs_diff(new[i + k]) as u32).sum::<u32>();
            }
        }
        total as f64 / (W * H / 8 * 3) as f64
    };
    let land = delta(W / 8);
    let sea = delta(5 * W / 8);
    assert!(land < 1.0, "dry land changed by {land}");
    assert!(sea > 1.0, "missed the water profile, mean difference {sea}");

    // High particle scattering must not extinguish Snell's window as if the
    // entire sky were a narrow beam. Look up inside and outside the cone.
    let (r, _) = setup_profiles(&ctx, true, true);
    let sky = submerged_light(&ctx, &r, 0.8, 1.2);
    let reflected = submerged_light(&ctx, &r, 0.8, 0.18);
    assert!(sky > reflected + 5.0, "sky {sky}, reflected water {reflected}");
}

fn submerged_light(ctx: &GpuContext, r: &Renderer, depth: f32, pitch: f32) -> f32 {
    let eye = Vec3::new(-70.0, eo_water::SEA_LEVEL_Y as f32 - depth, 0.0);
    let cam = Camera::new(eye, 0.0, pitch, W as f32 / H as f32);
    let (image, _) = frame(ctx, r, &cam, 2);
    let mut sum = 0u32;
    for y in H / 2 - 4..H / 2 + 4 {
        for x in W / 2 - 4..W / 2 + 4 {
            let i = ((y * W + x) * 4) as usize;
            sum += image[i..i + 3].iter().map(|&v| v as u32).sum::<u32>();
        }
    }
    sum as f32 / (64.0 * 3.0)
}

// Recovering forward-scattered light near the camera must still respect
// the critical angle and the loss of daylight with increasing depth.
#[test]
fn clear_water_preserves_snells_window_and_attenuation() {
    let ctx = ctx();
    for optics in [false, true] {
        let (r, _) = setup_view(&ctx, optics, true, true);
        let shallow = submerged_light(&ctx, &r, 0.35, 1.2);
        let deep = submerged_light(&ctx, &r, 2.0, 1.2);
        let grazing = submerged_light(&ctx, &r, 0.35, 0.18);
        assert!(shallow > deep + 5.0, "optics {optics}, shallow {shallow}, deep {deep}");
        assert!(shallow > grazing + 5.0, "optics {optics}, sky {shallow}, reflected {grazing}");
    }
}

#[test]
fn wave_optics_filters_submerged_optics() {
    let ctx = ctx();
    // A level water surface has a circular window whose rim makes this
    // angle above the horizon. A finite pixel must preserve the two sides
    // of that rim, even when the eye lies deep enough to lose fine waves.
    let rim = (1.0 / eo_water::optics::IOR).acos() as f32;
    for optics in [false, true] {
        let (r, _) = setup_detail(&ctx, optics, true, true, true);
        let water = r.water.get().unwrap();
        water.set_time(2.0);
        let sky = submerged_light(&ctx, &r, 0.35, rim + 0.30);
        let reflected = submerged_light(&ctx, &r, 0.35, rim - 0.30);
        let deep = submerged_light(&ctx, &r, 2.0, rim + 0.30);
        assert!(sky > reflected + 5.0, "optics {optics}, sky {sky}, reflected {reflected}");
        assert!(sky > deep + 5.0, "optics {optics}, shallow {sky}, deep {deep}");
        // Well inside the window, no single black or blown-out pinholes
        // should interrupt an otherwise smooth patch of sky.
        let eye = Vec3::new(-70.0, eo_water::SEA_LEVEL_Y as f32 - 0.35, 0.0);
        let cam = Camera::new(eye, 0.0, 1.30, W as f32 / H as f32);
        let (image, _) = frame(&ctx, &r, &cam, 2);
        let luma = |x: u32, y: u32| {
            let i = ((y * W + x) * 4) as usize;
            (image[i] as i32 + 2 * image[i + 1] as i32 + image[i + 2] as i32) / 4
        };
        for y in H / 3..2 * H / 3 {
            for x in W / 3..2 * W / 3 {
                let mid = luma(x, y);
                let sides = [luma(x - 1, y), luma(x + 1, y), luma(x, y - 1), luma(x, y + 1)];
                let low = *sides.iter().min().unwrap();
                let high = *sides.iter().max().unwrap();
                assert!(
                    (low - 64..=high + 64).contains(&mid),
                    "optics {optics}, isolated outlier at ({x}, {y}): {mid} against {sides:?}"
                );
            }
        }
    }
}

#[test]
fn water_draws_where_the_field_says_water() {
    let ctx = ctx();
    let (r, _data) = setup(&ctx, false);
    let w = r.water.get().expect("water attached");
    w.set_always(true);
    w.set_time(2.0);
    let cam = Camera::new(Vec3::new(0.0, 30.0, 200.0), 0.0, -0.3, W as f32 / H as f32);
    let (on, counts) = frame(&ctx, &r, &cam, 3);
    w.set_on(false);
    let (off, _) = frame(&ctx, &r, &cam, 3);
    w.set_on(true);
    eprintln!("water: patches drawn {}, in the frustum {}, land {}, occluded {}", counts[0], counts[1], counts[2], counts[3]);
    assert!(counts[0] > 0, "no water patch drawn over the sea");
    assert!(counts[2] > 0, "no patch culled as land");
    // Project two world points: one over the sea, one on the land block's top.
    let vp = cam.view_proj();
    let px = |p: Vec3| {
        let c = vp * p.extend(1.0);
        let (x, y) = (c.x / c.w * 0.5 + 0.5, 0.5 - c.y / c.w * 0.5);
        ((x * W as f32) as usize, (y * H as f32) as usize)
    };
    let at = |img: &Vec<u8>, (x, y): (usize, usize)| -> [i32; 3] {
        let i = (y * W as usize + x) * 4;
        [img[i] as i32, img[i + 1] as i32, img[i + 2] as i32]
    };
    let sea_px = px(Vec3::new(80.0, -0.55, 60.0));
    let land_px = px(Vec3::new(-160.0, 3.0, 60.0));
    let (s_on, s_off) = (at(&on, sea_px), at(&off, sea_px));
    let (l_on, l_off) = (at(&on, land_px), at(&off, land_px));
    eprintln!("sea pixel {sea_px:?}: water {s_on:?}, flat sea {s_off:?}; land pixel {land_px:?}: {l_on:?} / {l_off:?}");
    let diff = |a: [i32; 3], b: [i32; 3]| (0..3).map(|k| (a[k] - b[k]).abs()).max().unwrap();
    assert!(diff(s_on, s_off) > 4, "the water pass did not change the sea");
    assert!(diff(l_on, l_off) <= 3, "the water pass changed the land block");
    // Looking at the sky: no patch in the frustum.
    let up = Camera::new(Vec3::new(0.0, 30.0, 200.0), 0.0, 1.2, W as f32 / H as f32);
    let (_, c_up) = frame(&ctx, &r, &up, 2);
    assert_eq!(c_up[0], 0, "a patch drawn while looking at the sky");
    check_horizon_occlusion(&ctx, &r);
}

// The narrow view looks along -Z from the field's dry corner. Only the
// horizon skirt survives the land mask. Its vertices lie past the camera's
// far plane and take the same 1e-9 / view depth form as distant terrain.
fn check_horizon_occlusion(ctx: &GpuContext, r: &Renderer) {
    let mut cam = Camera::new(Vec3::new(-3200., 30., -2200.), 0., 0., 1.);
    cam.fov_y_deg = 12.;
    cam.far = 1000.;
    let water = r.water.get().unwrap();
    let targets = Targets::new(&ctx.device, 64, 64, wgpu::TextureFormat::Rgba8UnormSrgb, 1);
    let counts = ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: None, size: 16, usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false,
    });
    let cull = |depth: f32| -> [u32; 4] {
        water.update(&ctx.queue, &cam, None, true, 1e7);
        let mut enc = ctx.device.create_command_encoder(&Default::default());
        drop(enc.begin_render_pass(&wgpu::RenderPassDescriptor {
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: &targets.depth,
                depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(depth), store: wgpu::StoreOp::Store }),
                stencil_ops: None,
            }),
            ..Default::default()
        }));
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            r.occlusion.build(&mut pass, &targets.depth, |pass, hzb| water.cull_hzb(pass, hzb));
        }
        enc.copy_buffer_to_buffer(water.counter_buffer(), 0, &counts, 0, 16);
        ctx.queue.submit([enc.finish()]);
        bytemuck::pod_read_unaligned(&read_mapped(ctx, &counts).unwrap()[..16])
    };
    let sky = cull(0.);
    let beyond = cull(1e-9 / 65000.);
    let wall = cull(0.1);
    assert!(sky[0] > 0, "the horizon must reach beyond the far plane");
    assert_eq!(beyond[0], sky[0], "farther terrain must leave the sea visible");
    assert_eq!(wall[0], 0, "a near opaque wall hides the entire horizon");
    assert_eq!(wall[3], sky[0], "the hidden patches should all be culled by depth");
}

/// (dry hulls) A floating hull given to the water pass keeps the sea out of
/// its waterplane below its deck line: the frame changes only over the hull's
/// footprint (the seabed slab shows where the sea was), and no hull, or
/// `--no-dry-hulls`, draws the sea there as before.
#[test]
fn a_hull_keeps_the_sea_out() {
    let ctx = ctx();
    let (r, _data) = setup(&ctx, false);
    let w = r.water.get().expect("water attached");
    w.set_always(true);
    w.set_time(2.0);
    let cam = Camera::new(Vec3::new(0.0, 30.0, 200.0), 0.0, -0.4, W as f32 / H as f32);
    let (sea, _) = frame(&ctx, &r, &cam, 3);
    // a 20 m x 8 m waterplane turned 30 degrees, its middle 120 m ahead on the still sea, a 1 m deck line
    let (centre, yaw) = (Vec3::new(10.0, -0.55, 90.0), 0.5f32);
    let q = glam::Quat::from_rotation_y(yaw);
    let hull = eo_render::water::GpuHull {
        pos: [centre.x, centre.y, centre.z, 1.0],
        rot: q.to_array(),
        ends: [-10.0, 10.0, 2.0, 12.0],
        beam: [[4.0; 4], [4.0; 4], [4.0, 0.0, 0.0, 0.0]],
    };
    w.set_hulls(&ctx.queue, &[hull]);
    let (dry, _) = frame(&ctx, &r, &cam, 3);
    w.set_hulls(&ctx.queue, &[]);
    let (again, _) = frame(&ctx, &r, &cam, 3);
    // where the frame changed, and the hull's footprint on the screen (its waterplane's box at the deck line and the keel)
    let vp = cam.view_proj();
    let (mut lo, mut hi) = ([f32::MAX; 2], [f32::MIN; 2]);
    for (x, y, z) in [(-4.0, 1.0, -10.0), (4.0, 1.0, -10.0), (-4.0, 1.0, 10.0), (4.0, 1.0, 10.0), (-4.0, -2.0, -10.0), (4.0, -2.0, -10.0), (-4.0, -2.0, 10.0), (4.0, -2.0, 10.0)] {
        let p = centre + q * Vec3::new(x, y, z);
        let c = vp * p.extend(1.0);
        let s = [(c.x / c.w * 0.5 + 0.5) * W as f32, (0.5 - c.y / c.w * 0.5) * H as f32];
        for k in 0..2 {
            lo[k] = lo[k].min(s[k]);
            hi[k] = hi[k].max(s[k]);
        }
    }
    let (mut inside, mut outside, mut max_out) = (0usize, 0usize, 0i32);
    for y in 0..H as usize {
        for x in 0..W as usize {
            let i = (y * W as usize + x) * 4;
            let d = (0..3).map(|k| (sea[i + k] as i32 - dry[i + k] as i32).abs()).max().unwrap();
            let within = x as f32 >= lo[0] - 2.0 && x as f32 <= hi[0] + 2.0 && y as f32 >= lo[1] - 2.0 && y as f32 <= hi[1] + 2.0;
            if d > 6 {
                if within { inside += 1 } else { outside += 1 }
            }
            if !within {
                max_out = max_out.max(d);
            }
        }
    }
    let back = sea.iter().zip(&again).map(|(a, b)| (*a as i32 - *b as i32).abs()).max().unwrap();
    eprintln!("dry hulls: {inside} pixels changed over the hull's footprint (box {lo:?} to {hi:?}), {outside} outside it (largest change there {max_out}); without the hull again the frame is back within {back}");
    assert!(inside > 50, "the hull kept no sea out ({inside} pixels)");
    assert!(outside < 20, "the sea changed away from the hull ({outside} pixels)");
    assert!(back <= 2, "with no hull the sea is not drawn as before ({back})");
}

#[test]
fn submerged_camera_obeys_depth_critical_angle_and_shore() {
    let ctx = ctx();
    let (on, _) = setup(&ctx, true);
    let (off, _) = setup(&ctx, false);
    // At x = -70 m the nearshore ramp gives a flat surface. A steep
    // sightline is inside Snell's window and a grazing one outside.
    let view = |x, depth, pitch| {
        Camera::new(Vec3::new(x, eo_water::SEA_LEVEL_Y as f32 - depth, 0.0), 0.0, pitch, W as f32 / H as f32)
    };
    let center = |r: &Renderer, cam: Camera| {
        let (img, _) = frame(&ctx, r, &cam, 2);
        let mut sum = 0u32;
        for y in H / 2 - 4..H / 2 + 4 {
            for x in W / 2 - 4..W / 2 + 4 {
                let i = ((y * W + x) * 4) as usize;
                sum += img[i..i + 3].iter().map(|&v| v as u32).sum::<u32>();
            }
        }
        sum as f32 / (64.0 * 3.0)
    };
    let shallow = center(&on, view(-70.0, 0.35, 1.2));
    let deep = center(&on, view(-70.0, 2.0, 1.2));
    let grazing = center(&on, view(-70.0, 0.35, 0.18));
    assert!(shallow > deep + 5.0, "shallow {shallow}, deep {deep}");
    assert!(shallow > grazing + 5.0, "inside the window {shallow}, outside {grazing}");
    let dry = view(-180.0, 0.5, 1.4);
    assert!((center(&on, dry) - center(&off, dry)).abs() < 2.0, "submerged optics on dry land");
}

// (iteration 3) The water shader's constants that mirror eo-water's: the swell
// period the bathymetry's arrival time is counted in, and the clear-day swell
// height the obstacle foam reads (water_common.wgsl `WB_PERIOD_S`, `WB_HS_CLEAR`).
#[test]
fn the_bathymetry_constants_match_eo_water() {
    let src = include_str!("../src/water_common.wgsl");
    let read = |name: &str| -> f64 {
        let line = src.lines().find(|l| l.starts_with(&format!("const {name}: f32 = "))).unwrap_or_else(|| panic!("{name} not in water_common.wgsl"));
        line.split('=').nth(1).unwrap().trim().trim_end_matches(';').parse().unwrap()
    };
    assert_eq!(read("WB_PERIOD_S"), eo_water::bathymetry::PERIOD_S);
    assert_eq!(read("WB_HS_CLEAR"), eo_water::waves::SWELL_HS[0]);
    // the switch bits the shader tests (water.wgsl, water_surf.wgsl) are eo-water's
    let shader = [include_str!("../src/water.wgsl"), include_str!("../src/water_surf.wgsl"), include_str!("../src/water_common.wgsl")].concat();
    for (bit, name) in [(eo_water::switches::BATHYMETRY, "256u"), (eo_water::switches::SURF_BREAK, "512u"), (eo_water::switches::SWASH_FOAM, "1024u"), (eo_water::switches::OBSTACLE_FOAM, "2048u"), (eo_water::switches::BODY2, "4096u")] {
        assert_eq!(format!("{bit}u"), name);
        assert!(shader.contains(&format!("wg_gg3({name})")), "{name}");
    }
}

// (iteration 3, obstacle foam) the extra field's layout and the wake's flood
// heading as the shader reads them (water_common.wgsl `wb_layer` halves the
// texture into two layers; water.wgsl picks the flood or the ebb wake by the
// current's sign along the same heading eo-water extra.rs cooks it on).
#[test]
fn the_obstacle_layer_matches_eo_water() {
    assert_eq!(eo_water::extra::LAYERS, 2);
    let common = include_str!("../src/water_common.wgsl");
    assert!(common.contains("let v = clamp(uv.y * 0.5, hh, 0.5 - hh) + 0.5 * layer;"));
    let water = include_str!("../src/water.wgsl");
    let [fx, fz] = eo_water::extra::WAKE_FLOW;
    assert!(water.contains(&format!("let flow = vec2<f32>({fx}, {fz}) * sign(cur);")), "the shader's flood heading is not ({fx}, {fz})");
}

// The physics' sea (eo-water sea.rs `Places`, `shore_gain`) mirrors how the
// drawn sea sets each place's waves: the shore's ramp, the exposure's swell
// share, wind ratio and fetch factor, the measured bed's share over them, the
// plan's table between its nodes and the blend to the Pacific's. A change to
// one of these lines changes the drawn sea under the boats: the twin follows.
#[test]
fn the_physics_sea_mirrors_the_drawn_place_shares() {
    let water = include_str!("../src/water.wgsl");
    let common = include_str!("../src/water_common.wgsl");
    let rust = include_str!("../src/water.rs");
    for line in [
        "return wg_smooth(50.0, 220.0, f.x) * (1.0 - 0.6 * f.y) + 0.25 * f.y * wg_smooth(0.0, 60.0, f.x);",
        "let w = wg_band(spacing) * wg_cascade_amp(base.x);",
        "let on_e = wu.wv_gg2.z > 0.5 && wg_gg2(1u);",
        "wg_ex = vec4<f32>(e.x, e.y * 2.0, e.z, 1.0);",
        "wg_ex.x = mix(wg_ex.x, clamp(wb.kr, 0.0, 1.0), wb.on);",
    ] {
        assert!(water.contains(line), "water.wgsl no longer has `{line}`: update eo-water sea.rs");
    }
    for line in [
        "return mix(wg_bay_amp(), wu.wv_pac, wg_ocean(x));",
        "return wg_ex.x;",
        "return wg_smooth(WO_GATE_X.x, WO_GATE_X.y - 2200.0, x);",
        "let g = wg_node(wg_ex.y, wu.wv_gn[0], wu.wv_gn[1]);",
        "let b = wg_node(wg_ex.z, wu.wv_xn[0], wu.wv_xn[1]);",
        "let lo = mix(wu.wv_xa[i], wu.wv_xa[i + 1u], b.y);",
        "let hi = mix(wu.wv_xa[i + 8u], wu.wv_xa[i + 9u], b.y);",
        "return vec2<f32>(f32(i), clamp((x - n[i]) / max(n[i + 1u] - n[i], 1e-6), 0.0, 1.0));",
        "wb = WbAt(wg_smooth(0.0, 200.0, edge), e.x, e.y, e.z, e.w);",
    ] {
        assert!(common.contains(line), "water_common.wgsl no longer has `{line}`: update eo-water sea.rs");
    }
    assert!(rust.contains("xa: std::array::from_fn(|i| f4(plan.expo_amp[i / 8][i % 8])),"), "the bay's table is uploaded as eo-water sea.rs reads it");
    assert!(rust.contains("let gg2 = eo_water::switches::on() & !look.options.water_parts_off;"));
    assert_eq!(eo_water::switches::EXPOSURE, 1, "the exposure's bit is wg_gg2(1u)");
}

/// Read the irradiance calculated by the same WGSL function used by the
/// surface and submerged passes. A wave can focus only the collimated share.
#[test]
fn cove_bed_daylight_keeps_the_measured_vertical_loss_across_the_waterline() {
    let ctx = ctx();
    let d = &ctx.device;
    let code = format!(
        "{}\nconst KD: f32 = {};\n{}",
        include_str!("../src/cove_daylight.wgsl"),
        eo_water::optics::COVE_DAYLIGHT_KD,
        r#"
        @group(0) @binding(0) var<storage,read_write> light: array<vec4<f32>, 4>;
        @compute @workgroup_size(1)
        fn check() {
            let neutral = vec3<f32>(1.2);
            light[0] = vec4<f32>(wo_daylight_bed(0., neutral, 0.75, 0.7, 1., KD), 0.);
            light[1] = vec4<f32>(wo_daylight_bed(3.5, neutral, 0.75, 0.7, 1., KD), 0.);
            light[2] = vec4<f32>(wo_daylight_bed(3.5, neutral, 0.75, 0.7, 2., KD), 0.);
            light[3] = vec4<f32>(wo_daylight_bed(1., vec3<f32>(1.28,1.13,1.29), 0.8, 0.0, 1., KD), 0.);
        }"#
    );
    let module = d.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("cove daylight measurement"),
        source: wgpu::ShaderSource::Wgsl(code.into()),
    });
    let pipeline = d.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: None,
        layout: None,
        module: &module,
        entry_point: Some("check"),
        compilation_options: Default::default(),
        cache: None,
    });
    let buffer = |usage| {
        d.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: 64,
            usage,
            mapped_at_creation: false,
        })
    };
    let out = buffer(wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC);
    let read = buffer(wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST);
    let bg = d.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &pipeline.get_bind_group_layout(0),
        entries: &[wgpu::BindGroupEntry {
            binding: 0,
            resource: out.as_entire_binding(),
        }],
    });
    let mut enc = d.create_command_encoder(&Default::default());
    {
        let mut pass = enc.begin_compute_pass(&Default::default());
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &bg, &[]);
        pass.dispatch_workgroups(1, 1, 1);
    }
    enc.copy_buffer_to_buffer(&out, 0, &read, 0, 64);
    ctx.queue.submit([enc.finish()]);
    let bytes = read_mapped(&ctx, &read).unwrap();
    let value = |i: usize| f32::from_le_bytes(bytes[4 * i..4 * i + 4].try_into().unwrap());
    let near = (-(eo_water::optics::COVE_DAYLIGHT_KD)).exp();
    let deep = (-3.5 * eo_water::optics::COVE_DAYLIGHT_KD).exp();
    assert!((value(0) - 1.).abs() < 1e-5);
    assert!((value(4) - deep).abs() < 1e-5);
    assert!((value(8) - deep - 0.7 * (-1.2_f32 * 3.5 / 0.75).exp()).abs() < 1e-5);
    assert!(value(12) < near && value(13) > near && value(14) < near);
}

/// the drawn spectrum (h0 per texel) as the GPU holds it.
fn drawn_h0(ctx: &GpuContext, w: &eo_render::water::WaterGpu, texels: usize) -> Vec<[f32; 4]> {
    let h0b = w.h0_buffer();
    let rb = ctx.device.create_buffer(&wgpu::BufferDescriptor { label: None, size: h0b.size(), usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
    let mut enc = ctx.device.create_command_encoder(&Default::default());
    enc.copy_buffer_to_buffer(h0b, 0, &rb, 0, h0b.size());
    ctx.queue.submit([enc.finish()]);
    bytemuck::pod_collect_to_vec(&read_mapped(ctx, &rb).unwrap()[..texels * 16])
}

#[test]
fn a_new_sea_plan_eases_in() {
    use eo_render::water::SeaInput;
    use eo_water::waves::{self, Plan, sea_state};
    let ctx = ctx();
    let (r, _data) = setup(&ctx, false);
    let w = r.water.get().expect("water attached");
    w.set_always(false); // as play runs it (a still takes a new plan outright)
    let cam = Camera::new(Vec3::new(0.0, 30.0, 200.0), 0.0, -0.4, W as f32 / H as f32);
    let g = waves::gaussians();
    // a clear afternoon, then rain's wind (the CPU twins of the GPU's spectra)
    let (a, b) = (sea_state(16.0, [0.0, 0.0], 0.0), sea_state(16.0, [9.0, 3.0], 3.0));
    let (ha, hb) = (waves::build(&Plan::new(&a), &g).h0, waves::build(&Plan::new(&b), &g).h0);
    // where the drawn spectrum is between `from` (1) and `to` (0): its distance from `to` over theirs
    let dist = |h: &[[f32; 4]], from: &[[f32; 4]], to: &[[f32; 4]]| {
        let (mut num, mut den) = (0f64, 0f64);
        for ((h, f), t) in h.iter().zip(from).zip(to) {
            for k in 0..4 {
                num += (h[k] as f64 - t[k] as f64).powi(2);
                den += (f[k] as f64 - t[k] as f64).powi(2);
            }
        }
        (num / den).sqrt()
    };
    let mut t = 10.0;
    let mut step = |n: usize| {
        for _ in 0..n {
            t += 0.1;
            w.set_time(t);
            frame(&ctx, &r, &cam, 1);
        }
    };
    w.set_sea(Some(SeaInput::Fixed(a)));
    step(2);
    let d0 = dist(&drawn_h0(&ctx, w, ha.len()), &hb, &ha);
    assert!(d0 < 1e-3, "the first plan is drawn outright ({d0})");
    w.set_sea(Some(SeaInput::Fixed(b)));
    step(1);
    let d1 = dist(&drawn_h0(&ctx, w, ha.len()), &ha, &hb);
    let want1 = (-0.1f64 / 3.0).exp();
    step(29);
    let d30 = dist(&drawn_h0(&ctx, w, ha.len()), &ha, &hb);
    let want30 = (-3.0f64 / 3.0).exp();
    step(125);
    let d_end = dist(&drawn_h0(&ctx, w, ha.len()), &ha, &hb);
    eprintln!("sea ease: from the old spectrum to the new, left after 0.1 s {d1:.4} (want {want1:.4}), 3 s {d30:.4} (want {want30:.4}), 15.5 s {d_end:.6}");
    assert!((d1 - want1).abs() < 0.01, "after one frame of 0.1 s: {d1}, want {want1}");
    assert!((d30 - want30).abs() < 0.02, "after 3 s: {d30}, want {want30}");
    assert!(d_end < 1e-3, "after the 15 s span the new plan's spectrum is drawn outright ({d_end})");
    // `--no-sea-ease`: a new plan drawn from its first frame, as before
    eo_render::water::set_sea_ease(false);
    w.set_sea(Some(SeaInput::Fixed(a)));
    step(1);
    let d_off = dist(&drawn_h0(&ctx, w, ha.len()), &hb, &ha);
    eo_render::water::set_sea_ease(true);
    assert!(d_off < 1e-3, "--no-sea-ease draws the new plan at once ({d_off})");
}

#[test]
fn a_sediment_plume_attenuates_light_at_the_lens() {
    use eo_water::{near_water::Window, transport::{Band, SEDIMENT}};
    let ctx = ctx();
    let mut window = Window::default();
    let centre = [-70., 0.];
    window.prepare(centre, Band::default(), 0., SEDIMENT, |_, _| 3.);
    for _ in 0..360 {
        window.displace(centre, [4., 0.], 2., 1./60., SEDIMENT);
        window.step(1./60., SEDIMENT);
    }
    let eye = Vec3::new(-70., eo_water::SEA_LEVEL_Y as f32 - 2., 0.);
    let cam = Camera::new(eye, 0., 1.2, W as f32 / H as f32);
    let render = |patch: Option<&Window>| {
        let (r, _) = setup_view(&ctx, true, true, true);
        let water = r.water.get().unwrap();
        water.set_always(true);
        water.set_time(2.);
        water.set_transport(patch, eye);
        frame(&ctx, &r, &cam, 3).0
    };
    let clear = render(None);
    let cloudy = render(Some(&window));
    if let Some(dir) = std::env::var_os("EO_TRANSPORT_FIXTURE_OUT") {
        for (name, bytes) in [("clear", &clear), ("plume", &cloudy)] {
            let path = std::path::Path::new(&dir).join(format!("{name}.png"));
            let mut enc = png::Encoder::new(std::fs::File::create(path).unwrap(), W, H);
            enc.set_color(png::ColorType::Rgba);
            enc.set_depth(png::BitDepth::Eight);
            enc.write_header().unwrap().write_image_data(bytes).unwrap();
        }
    }
    let light = |image: &[u8]| {
        let i = ((H / 2 * W + W / 2) * 4) as usize;
        image[i..i + 3].iter().map(|&v| u32::from(v)).sum::<u32>()
    };
    assert!(light(&cloudy) < light(&clear), "cloudy {}, clear {}", light(&cloudy), light(&clear));
}
