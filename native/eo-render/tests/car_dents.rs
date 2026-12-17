//! (`--car-damage`, CM11's drawing of Docs/CAR-MATERIALS-PLAN.md; agents_dents.rs) The dented
//! cars' vertex stages. With the library's dent weights and no car dented, and with every car
//! given a block of offsets that are all zero, a frame of cars by day and by night is the same,
//! byte for byte, as the library without them draws it: the cars' own module (`--car-finish`)
//! and the mixed module. A car dented at its front corner draws the dent: the frame differs,
//! every pixel is a number and no pixel is left empty (`EO_CAR_DENTS_SAVE=DIR` writes the
//! pictures; `EO_CAR_DENTS_JSON=FILE` draws each body's dents from a file of cage offsets, as
//! CM11's sheet writes them). Needs a GPU, the agent library and the vehicle cages.

use eo_agents::GpuAgent;
use eo_agents::automotive::dent_stream::{DentModel, draw_block};
use eo_agents::library::{CookOptions, Library, PeopleSource};
use eo_render::agents_dents::DentDraw;
use eo_render::camera::Camera;
use eo_render::look::{self, LookOptions, ShaderFeatures};
use eo_render::scene::{GpuObject, ObjectKind, Vertex};
use eo_render::{GpuContext, GpuOptions, Renderer, Targets, read_mapped, wgpu};
use glam::{Quat, Vec3};

const HOURS: [f64; 2] = [13.0, 21.5];

pub(crate) fn slab(verts: &mut Vec<Vertex>, idx: &mut Vec<u32>, objects: &mut Vec<GpuObject>) {
    let (min, max) = (Vec3::new(-200.0, -1.0, -200.0), Vec3::new(200.0, 0.0, 200.0));
    for i in 0..8 {
        let p = Vec3::new(if i & 1 != 0 { max.x } else { min.x }, if i & 2 != 0 { max.y } else { min.y }, if i & 4 != 0 { max.z } else { min.z });
        verts.push(Vertex { pos: p.to_array(), normal: 0, color: 0xff80_8080 });
    }
    for f in [[0, 1, 3, 2], [4, 6, 7, 5], [0, 4, 5, 1], [2, 3, 7, 6], [0, 2, 6, 4], [1, 5, 7, 3]] {
        idx.extend_from_slice(&[f[0], f[1], f[2], f[0], f[2], f[3]]);
    }
    objects.push(GpuObject::new(ObjectKind::Terrain, min.to_array(), max.to_array(), 0, 36, 0));
}

/// The library as the play look cooks its cars (the studio cars and fleet v4, their panels and
/// materials), with `--car-damage`'s dent weights or without; loaded once each.
pub(crate) fn library(damage: bool) -> &'static Library {
    static LIBS: [std::sync::OnceLock<Library>; 2] = [std::sync::OnceLock::new(), std::sync::OnceLock::new()];
    LIBS[damage as usize].get_or_init(|| {
        let paths = eo_data::DataPaths::discover().expect("repo data");
        let opts = CookOptions { gltf_materials: true, car_materials: true, car_panels: true, fleet_v4: true, studio_cars: true, vehicle_materials: Some(Default::default()), car_damage: damage, ..Default::default() };
        let t0 = std::time::Instant::now();
        let lib = Library::load_opts(&paths.repo_root, Some(&eo_assets::default_cache_dir()), &PeopleSource::Off, opts).expect("agent library");
        eprintln!("car dents: library (dents {damage}) loaded in {:.1} s", t0.elapsed().as_secs_f64());
        lib
    })
}

/// The HDR target's bytes and the picture (sRGB) after `frames` frames.
pub(crate) fn frame(ctx: &GpuContext, r: &Renderer, cam: &Camera, (w, h): (u32, u32), frames: usize) -> (Vec<u8>, Vec<u8>) {
    let d = &ctx.device;
    let out = d.create_texture(&wgpu::TextureDescriptor {
        label: None,
        size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8UnormSrgb,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let ov = out.create_view(&Default::default());
    let targets = Targets::new(d, w, h, wgpu::TextureFormat::Rgba8UnormSrgb, 1);
    for _ in 0..frames {
        r.update(&ctx.queue, cam);
        let mut enc = d.create_command_encoder(&Default::default());
        r.encode(&mut enc, &ov, None, &targets.depth, None);
        ctx.queue.submit([enc.finish()]);
    }
    let read = |tex: &wgpu::Texture, px: u32| {
        let row = (w * px).div_ceil(256) * 256;
        let b = d.create_buffer(&wgpu::BufferDescriptor { label: None, size: (row * h) as u64, usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
        let mut enc = d.create_command_encoder(&Default::default());
        enc.copy_texture_to_buffer(
            tex.as_image_copy(),
            wgpu::TexelCopyBufferInfo { buffer: &b, layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(row), rows_per_image: Some(h) } },
            wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
        );
        ctx.queue.submit([enc.finish()]);
        let raw = read_mapped(ctx, &b).unwrap();
        (0..h as usize).flat_map(|y| raw[y * row as usize..y * row as usize + (w * px) as usize].to_vec()).collect::<Vec<u8>>()
    };
    let hdr = r.look.hdr_target(w, h);
    (read(hdr.texture(), 8), read(&out, 4))
}

/// The pixels two HDR frames differ in, and the largest step in f16 units.
pub(crate) fn differing(a: &[u8], b: &[u8]) -> (usize, u16) {
    let half = |p: &[u8], k: usize| u16::from_le_bytes([p[2 * k], p[2 * k + 1]]);
    let steps: Vec<u16> = a.chunks(8).zip(b.chunks(8)).filter(|(p, q)| p != q).map(|(p, q)| (0..4).map(|k| half(p, k).abs_diff(half(q, k))).max().unwrap_or(0)).collect();
    (steps.len(), steps.iter().copied().max().unwrap_or(0))
}

/// Test values, not data: the cage's offsets for a hit at the body's front left corner, as
/// eo-player `crash_marks::cage_offsets` presses a zone (CM11's sheet: a quarter metre in from
/// the side, 0.46 m up, straight back, 0.5 m wide).
fn corner_offsets(points: &[[f32; 3]], depth: f32) -> Vec<[f32; 3]> {
    let left = points.iter().map(|p| p[0]).fold(f32::MIN, f32::max);
    let front = points.iter().map(|p| p[2]).fold(f32::MIN, f32::max);
    let (point, n, radius, zone) = (Vec3::new(left - 0.25, 0.46, front), Vec3::NEG_Z, 0.53f32, 0.74f32.max(depth));
    let geo: Vec<(f32, f32)> = points
        .iter()
        .map(|p| {
            let rel = Vec3::from(*p) - point;
            let along = rel.dot(n);
            (along, (rel - n * along).length())
        })
        .collect();
    let face = geo.iter().filter(|g| g.1 < radius).map(|g| g.0).fold(f32::MAX, f32::min);
    geo.iter()
        .map(|&(along, across)| {
            let behind = along - face;
            let t = across / radius;
            let fall = if t < 1.0 { (1.0 - t * t).powi(2) } else { 0.0 };
            let target = if behind < zone { depth * fall * (1.0 - behind.max(0.0) / zone) } else { 0.0 };
            (n * target).to_array()
        })
        .collect()
}

/// What each drawn car's block holds: nothing set, all zero, or a corner dent `depth` deep.
#[derive(Clone, Copy)]
enum Dents {
    None,
    Zero,
    Corner(f32),
}

/// The caged bodies to draw: up to `n` distinct ones.
fn caged(lib: &Library, n: usize) -> Vec<&DentModel> {
    lib.dents.as_ref().map(|d| d.models.iter().take(n).collect()).unwrap_or_default()
}

/// One frame a time of day of a row of six caged bodies, drawn from `lib`.
fn row(ctx: &GpuContext, lib: &Library, models: &[u32], car_finish: bool, dents: Dents) -> Vec<Vec<u8>> {
    let cam = Camera::new(Vec3::new(0.0, 1.6, 0.0), 0.0, -0.1, 320.0 / 180.0);
    let features = ShaderFeatures { car_materials: true, car_reflections: true, car_finish, car_signals: false, car_lamps: true, car_wet: true, ..ShaderFeatures::ALL };
    look::with_shader_features(features, || {
        let (mut v, mut i, mut o) = (vec![], vec![], vec![]);
        slab(&mut v, &mut i, &mut o);
        let mut r = Renderer::from_parts(ctx, &v, &i, &o, wgpu::TextureFormat::Rgba8UnormSrgb, 1).unwrap();
        let options = LookOptions { car_materials: 1, car_finish: u8::from(car_finish), car_lamps: 1, car_wet: 1, car_reflections: 1, ..r.look.options };
        r.look.set_options(&ctx.device, options);
        let scopes = (ctx.device.push_error_scope(wgpu::ErrorFilter::Validation), ctx.device.push_error_scope(wgpu::ErrorFilter::Internal));
        r.attach_agents(ctx, lib).unwrap_or_else(|e| panic!("attach_agents: {e:#}"));
        let agents: Vec<GpuAgent> = models
            .iter()
            .enumerate()
            .map(|(n, &model)| {
                let x = (n as f32 - (models.len() as f32 - 1.0) * 0.5) * 3.2;
                let z = -9.0 - (n % 2) as f32 * 5.0;
                GpuAgent { pos: [x, 0.0, z], model, rot: Quat::from_rotation_y(0.6 + n as f32).to_array(), color: 0xff2b33a8 + n as u32 * 0x0013_2a11, scale: 1.0, ..Default::default() }
            })
            .collect();
        let g = r.agents.get().unwrap();
        g.upload(&ctx.queue, &agents);
        let blocks: Vec<Vec<[u32; 4]>> = match dents {
            Dents::None => vec![],
            Dents::Zero | Dents::Corner(_) => models
                .iter()
                .map(|&m| {
                    let dm = lib.dents.as_ref().and_then(|d| d.model(m)).expect("a caged body");
                    let mut offsets = match dents {
                        Dents::Corner(depth) => corner_offsets(&dm.points, depth),
                        _ => vec![[0.0; 3]; dm.points.len()],
                    };
                    draw_block(dm, &mut offsets, &[]).0
                })
                .collect(),
        };
        let draws: Vec<DentDraw> = blocks.iter().enumerate().map(|(n, b)| DentDraw { agent: n as u32, key: n as u64, rev: 0, block: b }).collect();
        g.set_dents(&ctx.queue, &draws);
        let imgs = HOURS
            .iter()
            .map(|&hour| {
                r.look.set_time_of_day(hour);
                frame(ctx, &r, &cam, (320, 180), 2).0
            })
            .collect();
        for e in [pollster::block_on(scopes.1.pop()), pollster::block_on(scopes.0.pop())].into_iter().flatten() {
            panic!("{e}");
        }
        imgs
    })
}

fn same(what: &str, base: &[Vec<u8>], other: &[Vec<u8>]) {
    for (n, hour) in HOURS.iter().enumerate() {
        let (pixels, step) = differing(&base[n], &other[n]);
        eprintln!("car dents ({what}), {hour} h: {pixels} pixels differ, at most {step} f16 steps");
        assert_eq!(pixels, 0, "{what}, {hour} h: the same bytes as the library without dent weights");
    }
}

/// (CM11's second known fault) A panel next to a tyre that a dent pushes into it is slid along
/// the tyre's nearest face rather than stopped: it stays no deeper in the tyre than at rest and
/// keeps its move along the face (the old scaling clamp shortened the whole move to a third).
/// Needs no GPU.
#[test]
fn car_dents_slide_panels_along_a_tyre_and_keep_the_dent() {
    use eo_agents::automotive::dent_stream::{WheelSolid, clamp_to_wheels, wheel_depth};
    let wheel = WheelSolid { centre: [0.0, 0.0, 0.0], radius: 0.3, half_width: 0.1 };
    let wheels = [wheel, WheelSolid::default(), WheelSolid::default(), WheelSolid::default()];
    let rest = [[0.2f32, 0.0, 0.0]];
    let mut offsets = [[-0.15f32, 0.0, 0.05]];
    assert_eq!(clamp_to_wheels(&rest, &mut offsets, &wheels, 0.02, 0.0), 1);
    assert!((offsets[0][0] + 0.08).abs() < 1e-3, "held at the tyre's side wall: {:?}", offsets[0]);
    assert!((offsets[0][2] - 0.05).abs() < 1e-5, "the dent along the tyre is kept: {:?}", offsets[0]);
    let moved = Vec3::from(rest[0]) + Vec3::from(offsets[0]);
    assert!(wheel_depth(&wheel, moved, 0.02) < 1e-5, "no deeper in the tyre than at rest");
    // A move that stays clear of the tyre is unchanged to the bit.
    let mut clear = [[-0.02f32, 0.0, 0.0]];
    assert_eq!(clamp_to_wheels(&rest, &mut clear, &wheels, 0.02, 0.0), 0);
    assert_eq!(clear[0][0], -0.02);
}

/// The library's dent weights, no car dented and every car's offsets zero: the same bytes as
/// without them, by day and by night, in the cars' own module and in the mixed one.
#[test]
fn car_dents_undented_draw_the_same_bytes() {
    let opts = GpuOptions::default();
    let ctx = GpuContext::new(GpuContext::create_instance(&opts), None, opts).expect("a GPU adapter is required");
    let (off, on) = (library(false), library(true));
    assert!(off.dents.is_none(), "without --car-damage the library holds no dent weights");
    let models: Vec<u32> = caged(on, 6).iter().map(|m| m.model).collect();
    if models.is_empty() {
        eprintln!("car dents: the vehicle cages are not fetched; skipped");
        return;
    }
    for car_finish in [true, false] {
        let what = if car_finish { "the cars' module" } else { "the mixed module" };
        let base = row(&ctx, off, &models, car_finish, Dents::None);
        let again = row(&ctx, off, &models, car_finish, Dents::None);
        same(&format!("{what}, drawn twice"), &base, &again);
        same(&format!("{what}, weights and no car dented"), &base, &row(&ctx, on, &models, car_finish, Dents::None));
        same(&format!("{what}, every car's offsets zero"), &base, &row(&ctx, on, &models, car_finish, Dents::Zero));
    }
}

/// A dent at the front corner of each of a row of cars changes the frame (by day and night),
/// every pixel a number and none left empty.
#[test]
fn car_dents_draw_a_front_corner_dent() {
    let opts = GpuOptions::default();
    let ctx = GpuContext::new(GpuContext::create_instance(&opts), None, opts).expect("a GPU adapter is required");
    let lib = library(true);
    let models: Vec<u32> = caged(lib, 6).iter().map(|m| m.model).collect();
    if models.is_empty() {
        eprintln!("car dents: the vehicle cages are not fetched; skipped");
        return;
    }
    let base = row(&ctx, lib, &models, true, Dents::None);
    let dented = row(&ctx, lib, &models, true, Dents::Corner(0.2));
    for (n, hour) in HOURS.iter().enumerate() {
        let (pixels, step) = differing(&base[n], &dented[n]);
        let bad = dented[n].chunks(8).filter(|p| (0..4).any(|k| (u16::from_le_bytes([p[2 * k], p[2 * k + 1]]) & 0x7c00) == 0x7c00)).count();
        let empty = dented[n].chunks(8).filter(|p| p[6..8] == [0, 0]).count();
        eprintln!("car dents (a 0.2 m corner dent on six cars), {hour} h: {pixels} pixels differ (at most {step} f16 steps); {bad} not numbers, {empty} empty");
        assert!(pixels > 200, "{hour} h: the dents are drawn");
        assert_eq!(bad, 0, "{hour} h: every pixel a number");
        assert_eq!(empty, 0, "{hour} h: no pixel left empty");
    }
}

/// (evidence) Each body's dents drawn from `EO_CAR_DENTS_JSON` (CM11's sheet's shape: body, km/h,
/// a cage point's offset each), three-quarter and from above, by day, into `EO_CAR_DENTS_SAVE`.
/// Nothing without both.
#[test]
fn car_dents_sheet_pictures() {
    let (Ok(json), Ok(dir)) = (std::env::var("EO_CAR_DENTS_JSON"), std::env::var("EO_CAR_DENTS_SAVE")) else {
        eprintln!("car dents: EO_CAR_DENTS_JSON and EO_CAR_DENTS_SAVE not set; no pictures");
        return;
    };
    let rows: Vec<serde_json::Value> = serde_json::from_slice(&std::fs::read(&json).expect("the dents file")).expect("json");
    let only = std::env::var("EO_CAR_DENTS_ONLY").ok();
    let opts = GpuOptions::default();
    let ctx = GpuContext::new(GpuContext::create_instance(&opts), None, opts).expect("a GPU adapter is required");
    let lib = library(true);
    let dents = lib.dents.as_ref().expect("dent weights");
    let (w, h) = (960u32, 540u32);
    let features = ShaderFeatures { car_materials: true, car_reflections: true, car_finish: true, car_signals: false, car_lamps: true, car_wet: true, ..ShaderFeatures::ALL };
    look::with_shader_features(features, || {
        let (mut v, mut i, mut o) = (vec![], vec![], vec![]);
        slab(&mut v, &mut i, &mut o);
        let mut r = Renderer::from_parts(&ctx, &v, &i, &o, wgpu::TextureFormat::Rgba8UnormSrgb, 1).unwrap();
        let options = LookOptions { car_materials: 1, car_finish: 1, car_lamps: 1, car_wet: 1, car_reflections: 1, ..r.look.options };
        r.look.set_options(&ctx.device, options);
        r.attach_agents(&ctx, lib).unwrap_or_else(|e| panic!("attach_agents: {e:#}"));
        r.look.set_time_of_day(15.5);
        let g = r.agents.get().unwrap();
        for row in &rows {
            let body = row["body"].as_str().unwrap();
            let kmh = row["kmh"].as_f64().unwrap();
            let id = body.rsplit('/').next().unwrap();
            if only.as_deref().is_some_and(|o| !body.contains(o)) {
                continue;
            }
            // the studio cars' rows draw the library's body of that id (the play's High set)
            let studio_row = rows.iter().any(|r| r["body"].as_str() == Some(&format!("studio/{id}")));
            if studio_row && !body.starts_with("studio/") {
                continue;
            }
            let Some(&model) = lib.meta.vehicle_models.get(id) else { continue };
            let Some(dm) = dents.model(model) else { continue };
            let mut offsets: Vec<[f32; 3]> = row["offsets"].as_array().unwrap().iter().map(|o| std::array::from_fn(|k| o[k].as_f64().unwrap() as f32)).collect();
            assert_eq!(offsets.len(), dm.points.len(), "{body}: one offset a cage point");
            // (`EO_CAR_DENTS_RAW`: the offsets as the file has them, not held off the tyres)
            let (block, held) = if std::env::var("EO_CAR_DENTS_RAW").is_ok() {
                let grads = eo_agents::automotive::dent_stream::gradients(&dm.points, &offsets);
                (eo_agents::automotive::dent_stream::car_block(&offsets, &grads, &Default::default(), &[]), 0)
            } else {
                draw_block(dm, &mut offsets, &[])
            };
            let car = GpuAgent { pos: [0.0, 0.0, -6.0], model, rot: [0.0, 0.0, 0.0, 1.0], color: 0xff8a8f96, scale: 1.0, ..Default::default() };
            g.upload(&ctx.queue, &[car]);
            g.set_dents(&ctx.queue, &[DentDraw { agent: 0, key: model as u64, rev: (kmh * 10.0) as u64, block: &block }]);
            let front = dm.points.iter().map(|p| p[2]).fold(f32::MIN, f32::max);
            let left = dm.points.iter().map(|p| p[0]).fold(f32::MIN, f32::max);
            let corner = Vec3::new(left - 0.25, 0.5, front - 6.0);
            for (view, eye) in [("three-quarter", corner + Vec3::new(1.5, 0.7, 1.9)), ("top", corner + Vec3::new(0.3, 2.6, 0.9)), ("close", corner + Vec3::new(0.9, 0.35, 1.0))] {
                let d = corner - eye;
                let cam = Camera::new(eye, d.x.atan2(-d.z), (d.y / d.length()).asin(), w as f32 / h as f32);
                let (_, ldr) = frame(&ctx, &r, &cam, (w, h), 8);
                let path = std::path::Path::new(&dir).join(format!("{}-{:02}-{view}.png", body.replace('/', "-"), kmh as u32));
                let file = std::io::BufWriter::new(std::fs::File::create(&path).unwrap());
                let mut enc = png::Encoder::new(file, w, h);
                enc.set_color(png::ColorType::Rgba);
                enc.set_depth(png::BitDepth::Eight);
                enc.write_header().unwrap().write_image_data(&ldr).unwrap();
            }
            eprintln!("car dents: {body} {kmh} km/h drawn ({held} cage points held off the tyres)");
        }
    });
}
