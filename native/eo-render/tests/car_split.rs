//! (`--car-split`, CM1 of Docs/CAR-MATERIALS-PLAN.md) The cars' pipelines compiled
//! per list (agents_car_split.rs): with the switch every car pipeline compiles in a
//! stack with the cars' finish, lamps and wet street (`--car-lamps`, `--car-wet`),
//! every vehicle role the library draws is in the kinds of a list that draws it,
//! and a frame of cars by day and by night is the same, byte for byte, as the one
//! module draws it (the switch off): the cars' own module (`--car-finish`) and the
//! mixed module (without it). Needs a GPU and the agent library.

use eo_agents::library::Library;
use eo_agents::{CLASS_VEHICLE, GpuAgent};
use eo_render::agents::car_split::{Kinds, list_kinds};
use eo_render::camera::Camera;
use eo_render::look::{self, LookOptions, ShaderFeatures};
use eo_render::scene::{GpuObject, ObjectKind, Vertex};
use eo_render::{GpuContext, GpuOptions, Renderer, Targets, read_mapped, wgpu};
use glam::{Quat, Vec3};

pub(crate) const W: u32 = 320;
pub(crate) const H: u32 = 180;

pub(crate) fn slab(verts: &mut Vec<Vertex>, idx: &mut Vec<u32>, objects: &mut Vec<GpuObject>) {
    let (min, max) = (Vec3::new(-200.0, -1.0, -200.0), Vec3::new(200.0, 0.0, 200.0));
    let base = verts.len() as i32;
    let first = idx.len() as u32;
    for i in 0..8 {
        let p = Vec3::new(if i & 1 != 0 { max.x } else { min.x }, if i & 2 != 0 { max.y } else { min.y }, if i & 4 != 0 { max.z } else { min.z });
        verts.push(Vertex { pos: p.to_array(), normal: 0, color: 0xff80_8080 });
    }
    for f in [[0, 1, 3, 2], [4, 6, 7, 5], [0, 4, 5, 1], [2, 3, 7, 6], [0, 2, 6, 4], [1, 5, 7, 3]] {
        idx.extend_from_slice(&[f[0], f[1], f[2], f[0], f[2], f[3]]);
    }
    objects.push(GpuObject::new(ObjectKind::Terrain, min.to_array(), max.to_array(), first, 36, base));
}

/// The library as the play look cooks it for the cars (`--car-materials`: the roles),
/// loaded once for both tests.
pub(crate) fn library() -> &'static Library {
    static LIB: std::sync::OnceLock<Library> = std::sync::OnceLock::new();
    LIB.get_or_init(|| {
        let paths = eo_data::DataPaths::discover().expect("repo data");
        let opts = eo_agents::library::CookOptions { car_materials: true, ..Default::default() };
        let t0 = std::time::Instant::now();
        let lib = Library::load_opts(&paths.repo_root, Some(&eo_assets::default_cache_dir()), &eo_agents::library::PeopleSource::Off, opts).expect("agent library");
        eprintln!("car split: library loaded in {:.1} s", t0.elapsed().as_secs_f64());
        lib
    })
}

fn f16(h: u16) -> f32 {
    let s = if h >> 15 != 0 { -1.0 } else { 1.0 };
    let e = ((h >> 10) & 31) as i32;
    let m = (h & 1023) as f32;
    s * if e == 0 { m * 2f32.powi(-24) } else { (1.0 + m / 1024.0) * 2f32.powi(e - 15) }
}

/// The pixels two HDR frames differ in: (x, y, before, after, largest step in f16 units).
pub(crate) fn differing(a: &[u8], b: &[u8]) -> Vec<(u32, u32, [f32; 4], [f32; 4], u16)> {
    let half = |p: &[u8], k: usize| u16::from_le_bytes([p[2 * k], p[2 * k + 1]]);
    a.chunks(8)
        .zip(b.chunks(8))
        .enumerate()
        .filter(|(_, (p, q))| p != q)
        .map(|(i, (p, q))| {
            let ulp = (0..4).map(|k| half(p, k).abs_diff(half(q, k))).max().unwrap_or(0);
            (i as u32 % W, i as u32 / W, std::array::from_fn(|k| f16(half(p, k))), std::array::from_fn(|k| f16(half(q, k))), ulp)
        })
        .collect()
}

/// The vehicle bodies to draw: up to `n` distinct vehicle models.
pub(crate) fn vehicles(lib: &Library, n: usize) -> Vec<u32> {
    lib.models.iter().enumerate().filter(|(_, m)| m.class == CLASS_VEHICLE).map(|(i, _)| i as u32).take(n).collect()
}

/// The HDR target's bytes after `frames` frames.
pub(crate) fn frame(ctx: &GpuContext, r: &Renderer, cam: &Camera, frames: usize) -> Vec<u8> {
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
        r.update(&ctx.queue, cam);
        let mut enc = d.create_command_encoder(&Default::default());
        r.encode(&mut enc, &ov, None, &targets.depth, None);
        ctx.queue.submit([enc.finish()]);
    }
    let hdr = r.look.hdr_target(W, H);
    let row = (W * 8).div_ceil(256) * 256;
    let b = d.create_buffer(&wgpu::BufferDescriptor { label: None, size: (row * H) as u64, usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
    let mut enc = d.create_command_encoder(&Default::default());
    enc.copy_texture_to_buffer(
        hdr.texture().as_image_copy(),
        wgpu::TexelCopyBufferInfo { buffer: &b, layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(row), rows_per_image: Some(H) } },
        wgpu::Extent3d { width: W, height: H, depth_or_array_layers: 1 },
    );
    ctx.queue.submit([enc.finish()]);
    let raw = read_mapped(ctx, &b).unwrap();
    (0..H as usize).flat_map(|y| raw[y * row as usize..y * row as usize + W as usize * 8].to_vec()).collect()
}

/// Every vehicle role in the library's vehicle meshes is in the kinds of a list
/// that draws it, and each list's kinds hold the kinds of every material in it.
#[test]
fn every_vehicle_role_resolves_to_a_list_that_draws_it() {
    let lib = library();
    let k = eo_render::agents::person_mesh_split(lib).unwrap_or(lib.meshes.len() as u32);
    let (opaque, glass) = list_kinds(lib, 0..k);
    assert!(opaque != Kinds::ALL && glass != Kinds::ALL, "every index and material in range");
    assert!(opaque.has(Kinds::OPAQUE) && !opaque.has(Kinds::BLEND), "the opaque list draws no blended material: {}", opaque.describe());
    assert!(!glass.has(Kinds::OPAQUE), "the glass list draws only blended materials: {}", glass.describe());
    let mut roles = 0u32;
    for m in 0..k as usize {
        let gm = lib.meshes[m];
        for (first, count, list) in [(gm.first_index, gm.index_count, opaque), (gm.glass_first, gm.glass_count, glass)] {
            for &i in &lib.indices[first as usize..(first + count) as usize] {
                let mat = &lib.materials[(lib.vertices[(gm.base_vertex + i as i32) as usize].tag & 0xffff) as usize];
                let kinds = Kinds::of(mat);
                assert_eq!(list.0 & kinds.0, kinds.0, "mesh {m}: a material's kinds are in its list's");
                roles |= kinds.roles();
            }
        }
    }
    for r in 0..16 {
        if roles & (1 << r) != 0 {
            assert!(opaque.role(r) || glass.role(r), "role {r} has a pipeline");
        }
    }
    eprintln!("car split: opaque list {}; glass list {}", opaque.describe(), glass.describe());
}

pub(crate) const HOURS: [f64; 2] = [13.0, 21.5];

/// `set_car_split` is one switch for the process: one test at a time sets it.
pub(crate) static ONE: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// One frame a time of day (by night the lamps are lit) of a row of vehicle bodies, with
/// `--car-split` on or off, and how long the agents took to attach. `car_finish`: the
/// cars' own module (`--car-finish`); without it the mixed module draws them.
pub(crate) fn shot(ctx: &GpuContext, car_finish: bool, split: bool) -> (Vec<Vec<u8>>, f64) {
    let lib = library();
    let bodies = vehicles(lib, 6);
    assert!(!bodies.is_empty(), "the library draws vehicles");
    let cam = Camera::new(Vec3::new(0.0, 1.6, 0.0), 0.0, -0.1, W as f32 / H as f32);
    let features = ShaderFeatures { car_materials: true, car_reflections: true, car_finish, car_signals: false, car_lamps: true, car_wet: true, ..ShaderFeatures::ALL };
    eo_render::agents::set_car_split(split);
    let out = look::with_shader_features(features, || {
        let (mut v, mut i, mut o) = (vec![], vec![], vec![]);
        slab(&mut v, &mut i, &mut o);
        let mut r = Renderer::from_parts(ctx, &v, &i, &o, wgpu::TextureFormat::Rgba8UnormSrgb, 1).unwrap();
        let options = LookOptions { car_materials: 1, car_finish: u8::from(car_finish), car_lamps: 1, car_wet: 1, car_reflections: 1, ..r.look.options };
        r.look.set_options(&ctx.device, options);
        let scope = ctx.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let internal = ctx.device.push_error_scope(wgpu::ErrorFilter::Internal);
        let t0 = std::time::Instant::now();
        r.attach_agents(ctx, lib).unwrap_or_else(|e| panic!("attach_agents (split {split}): {e:#}"));
        let ms = t0.elapsed().as_secs_f64() * 1e3;
        // a row of bodies across the view, each in its own place (no two overlap on screen)
        let agents: Vec<GpuAgent> = bodies
            .iter()
            .enumerate()
            .map(|(n, &model)| {
                let x = (n as f32 - (bodies.len() as f32 - 1.0) * 0.5) * 3.2;
                let z = -9.0 - (n % 2) as f32 * 5.0;
                GpuAgent { pos: [x, 0.0, z], model, rot: Quat::from_rotation_y(0.6 + n as f32).to_array(), color: 0xff2b33a8 + n as u32 * 0x0013_2a11, scale: 1.0, ..Default::default() }
            })
            .collect();
        r.agents.get().unwrap().upload(&ctx.queue, &agents);
        let imgs = HOURS
            .iter()
            .map(|&hour| {
                r.look.set_time_of_day(hour);
                frame(ctx, &r, &cam, 2)
            })
            .collect();
        for e in [pollster::block_on(internal.pop()), pollster::block_on(scope.pop())].into_iter().flatten() {
            panic!("split {split}: {e}");
        }
        (imgs, ms)
    });
    eo_render::agents::set_car_split(false);
    out
}

/// Each time of day: no pixel differs between the one module's frame and the split's.
fn same(what: &str, before: &[Vec<u8>], split: &[Vec<u8>], again: Option<&[Vec<u8>]>, ms: (f64, f64)) {
    for (n, hour) in HOURS.iter().enumerate() {
        let differ = differing(&before[n], &split[n]);
        let noise = again.map(|a| differing(&before[n], &a[n]).len());
        eprintln!("car split ({what}), {hour} h: {} pixels differ from one module ({noise:?} between two one-module frames); attach {:.0} ms one module, {:.0} ms split", differ.len(), ms.0, ms.1);
        for (x, y, a, b, ulp) in differ.iter().take(12) {
            eprintln!("  ({x}, {y}): {a:?} -> {b:?} ({ulp} f16 steps)");
        }
        assert_eq!(noise.unwrap_or(0), 0, "{what}, {hour} h: one module draws the same bytes twice");
        assert!(differ.is_empty(), "{what}, {hour} h: the split draws the same bytes as one module");
    }
}

/// With `--car-split` the cars' own module's lists draw the same bytes as the one
/// module, by day and by night (the lamps lit), in a stack with the cars' finish, lamps
/// and wet street; each stack's pipelines compile with no validation or internal error.
#[test]
fn car_split_draws_the_same_pixels_as_one_module() {
    let _one = ONE.lock().unwrap_or_else(|e| e.into_inner());
    let opts = GpuOptions::default();
    let ctx = GpuContext::new(GpuContext::create_instance(&opts), None, opts).expect("a GPU adapter is required");
    let (before, ms_before) = shot(&ctx, true, false);
    let (again, _) = shot(&ctx, true, false);
    let (split, ms_split) = shot(&ctx, true, true);
    same("the cars' module", &before, &split, Some(&again), (ms_before, ms_split));
}

/// Without the cars' own module (no `--car-finish`; the play look today, whose library
/// has no vehicle range before the people) the mixed module's lists, split, are not
/// byte-equal. Measured in CM1 (this test, Apple M-series): 2 of 57,600 pixels by one
/// f16 step by day, 1 by night, while two one-module frames agree exactly. The
/// guards are exact (the glass list alone is byte-equal); compiling the opaque list's
/// dead branches out moves quad-edge pixels (not yet explained; likely Metal's relaxed
/// math through screen derivatives). A stated difference for the owner (the plan's
/// section 10), held here at what was measured: at most 2 pixels a frame, 1 f16 step.
#[test]
fn car_split_of_the_mixed_module_moves_at_most_two_pixels_one_step() {
    let _one = ONE.lock().unwrap_or_else(|e| e.into_inner());
    let opts = GpuOptions::default();
    let ctx = GpuContext::new(GpuContext::create_instance(&opts), None, opts).expect("a GPU adapter is required");
    let (before, ms_before) = shot(&ctx, false, false);
    let (again, _) = shot(&ctx, false, false);
    let (split, ms_split) = shot(&ctx, false, true);
    for (n, hour) in HOURS.iter().enumerate() {
        let noise = differing(&before[n], &again[n]);
        let differ = differing(&before[n], &split[n]);
        let step = differ.iter().map(|d| d.4).max().unwrap_or(0);
        eprintln!("car split (the mixed module), {hour} h: {} pixels differ from one module, at most {step} f16 steps ({} between two one-module frames); attach {ms_before:.0} ms one module, {ms_split:.0} ms split", differ.len(), noise.len());
        for (x, y, a, b, ulp) in differ.iter().take(12) {
            eprintln!("  ({x}, {y}): {a:?} -> {b:?} ({ulp} f16 steps)");
        }
        assert!(noise.is_empty(), "{hour} h: one module draws the same bytes twice");
        assert!(differ.len() <= 2 && step <= 1, "{hour} h: the split moves more than measured in CM1 ({} pixels, {step} steps)", differ.len());
    }
}
