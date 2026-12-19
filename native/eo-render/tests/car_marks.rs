//! (`--car-damage`, CM11's marks of Docs/CAR-MATERIALS-PLAN.md 11.4; agents_marks.wgsl) What a
//! hit leaves on a car besides its dent: scuffs and the other car's paint, crazed paint, broken
//! lamps, a cracked windscreen and fallen side glass, drawn by the colour stage from the car's
//! block. With the switch on, a car no hit marked draws the same bytes as with it off: no car
//! marked, another car marked out of view, and every car given an empty block; by day and by
//! night, in the cars' own module and the mixed one, with CM3's, CM5's and CM6's layers on.
//! Marks on six caged bodies change the frame (every pixel a number, none empty), in the
//! modules and the traced cars. `EO_CAR_MARKS_BLOCKS=FILE` (eo-app `marks_fixture_blocks`)
//! and `EO_CAR_MARKS_SAVE=DIR` draw eo-player's crash fixture on the studio sedan, on and off,
//! from 4, 15 and 50 m. Needs a GPU, the agent library and the vehicle cages.

use super::car_dents::{differing, frame, library, slab};
use eo_agents::GpuAgent;
use eo_agents::automotive::dent_stream::{car_block, draw_block, held_tyres};
use eo_agents::feed::{DamageMark, MARK_DENT, MARK_SCUFF, mark_paint};
use eo_agents::library::Library;
use eo_render::agents_dents::DentDraw;
use eo_render::camera::Camera;
use eo_render::look::{self, LookOptions, ShaderFeatures};
use eo_render::{GpuContext, Renderer, wgpu};
use glam::{Quat, Vec3};

const HOURS: [f64; 2] = [13.0, 21.5];

/// How the cars are drawn: their own module (`--car-finish`) or the mixed one, traced
/// (`--car-rt`), and with CM3's, CM5's and CM6's layers (`--car-wear`, `--car-glass-master`,
/// `--car-lamp-master`), which the marks draw through.
#[derive(Clone, Copy)]
struct Look {
    car_finish: bool,
    traced: bool,
    layers: bool,
}

/// Sets each of `cars` (each with its block, or none) on the GPU: the agents, the layers'
/// textures (the first time) and the blocks, keyed `key + n` (a block is written again only
/// under a new key).
fn set_cars(ctx: &GpuContext, r: &Renderer, look: Look, cars: &[(GpuAgent, Option<Vec<[u32; 4]>>)], key: u64) {
    let g = r.agents.get().unwrap();
    let agents: Vec<GpuAgent> = cars.iter().map(|c| c.0).collect();
    g.upload(&ctx.queue, &agents);
    if look.layers {
        // CM8's masks and CM3's textures on the GPU before the first frame (car_age.rs)
        let failed = g.car_wear_preload(&ctx.queue);
        assert!(failed.is_empty(), "the masks load: {failed:?}");
        let _ = g.car_age_preload(&ctx.queue);
    }
    let draws: Vec<DentDraw> = cars.iter().enumerate().filter_map(|(n, c)| c.1.as_ref().map(|b| DentDraw { agent: n as u32, key: key + n as u64, rev: 1, block: b })).collect();
    if g.dents_on() {
        g.set_dents(&ctx.queue, &draws);
    }
}

/// The frame (HDR, displayed) at `hour` seen by `cam`.
fn shoot(ctx: &GpuContext, r: &mut Renderer, look: Look, cam: &Camera, size: (u32, u32), hour: f64, frames: usize) -> (Vec<u8>, Vec<u8>) {
    r.look.set_time_of_day(hour);
    if look.traced {
        r.update(&ctx.queue, cam);
        let _ = (0..60).any(|_| r.rt_prepare());
    }
    frame(ctx, r, cam, size, if look.traced { 6 } else { frames })
}

/// The frames (HDR, displayed) at `hours` of `cars` (each with its block, or none) seen by `cam`.
fn draw(ctx: &GpuContext, lib: &Library, look: Look, cars: &[(GpuAgent, Option<Vec<[u32; 4]>>)], cam: &Camera, size: (u32, u32), hours: &[f64], frames: usize) -> Vec<(Vec<u8>, Vec<u8>)> {
    studio(ctx, lib, look, &mut |r| {
        set_cars(ctx, r, look, cars, 0);
        hours.iter().map(|&hour| shoot(ctx, r, look, cam, size, hour, frames)).collect()
    })
}

/// `f` with a renderer of the slab and `lib`'s cars drawn by `look` (the switches set for it
/// and put back after), and no validation or internal error.
fn studio<T>(ctx: &GpuContext, lib: &Library, look: Look, f: &mut dyn FnMut(&mut Renderer) -> T) -> T {
    let _one = super::car_split::ONE.lock().unwrap_or_else(|e| e.into_inner());
    eo_render::agents::set_car_glass_master(look.layers);
    eo_render::car_wear::set_car_wear(look.layers);
    eo_render::rt_scene::set_wanted(look.traced);
    eo_render::agents::set_car_rt(look.traced);
    eo_render::agents::set_car_rt_maps(look.traced);
    let features = ShaderFeatures { car_materials: true, car_reflections: true, car_finish: look.car_finish, car_signals: false, car_lamps: true, car_wet: true, car_rt: look.traced, ..ShaderFeatures::ALL };
    let out = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        eo_render::car_lamp_master::with_car_lamp_master(look.layers, || {
            look::with_shader_features(features, || {
                let (mut v, mut i, mut o) = (vec![], vec![], vec![]);
                slab(&mut v, &mut i, &mut o);
                let mut r = Renderer::from_parts(ctx, &v, &i, &o, wgpu::TextureFormat::Rgba8UnormSrgb, 1).unwrap();
                let options = LookOptions { car_materials: 1, car_finish: u8::from(look.car_finish), car_lamps: 1, car_wet: 1, car_reflections: 1, ..r.look.options };
                r.look.set_options(&ctx.device, options);
                let scopes = (ctx.device.push_error_scope(wgpu::ErrorFilter::Validation), ctx.device.push_error_scope(wgpu::ErrorFilter::Internal));
                r.attach_agents(ctx, lib).unwrap_or_else(|e| panic!("attach_agents: {e:#}"));
                if look.traced {
                    assert!(ctx.ray_query && r.agents.get().unwrap().car_rt_ready(), "the cars' traced pipelines are made");
                }
                let out = f(&mut r);
                for e in [pollster::block_on(scopes.1.pop()), pollster::block_on(scopes.0.pop())].into_iter().flatten() {
                    panic!("{e}");
                }
                out
            })
        })
    }));
    eo_render::agents::set_car_glass_master(false);
    eo_render::car_wear::set_car_wear(false);
    eo_render::rt_scene::set_wanted(false);
    eo_render::agents::set_car_rt(false);
    eo_render::agents::set_car_rt_maps(false);
    out.unwrap_or_else(|e| std::panic::resume_unwind(e))
}

/// The row of six caged bodies (car_dents.rs' row: the library with dent weights names them;
/// both libraries number their models alike), each with `block` of it.
fn row(block: impl Fn(u32) -> Option<Vec<[u32; 4]>>) -> Vec<(GpuAgent, Option<Vec<[u32; 4]>>)> {
    let models: Vec<u32> = library(true).dents.as_ref().map(|d| d.models.iter().take(6).map(|m| m.model).collect()).unwrap_or_default();
    models
        .iter()
        .enumerate()
        .map(|(n, &model)| {
            let x = (n as f32 - (models.len() as f32 - 1.0) * 0.5) * 3.2;
            let z = -9.0 - (n % 2) as f32 * 5.0;
            (GpuAgent { pos: [x, 0.0, z], model, rot: Quat::from_rotation_y(0.6 + n as f32).to_array(), color: 0xff2b33a8 + n as u32 * 0x0013_2a11, scale: 1.0, ..Default::default() }, block(model))
        })
        .collect()
}

fn row_camera() -> Camera {
    Camera::new(Vec3::new(0.0, 1.6, 0.0), 0.0, -0.1, 320.0 / 180.0)
}

/// Test values, not data: a 15 km/h-like scuff at the body's front left corner (a 0.3 m slide
/// across, a red car's paint) and a 0.2 m dent there, pushing it straight back.
fn corner_marks(lib: &Library, model: u32) -> Vec<DamageMark> {
    let dm = lib.dents.as_ref().and_then(|d| d.model(model)).expect("a caged body");
    let left = dm.points.iter().map(|p| p[0]).fold(f32::MIN, f32::max);
    let front = dm.points.iter().map(|p| p[2]).fold(f32::MIN, f32::max);
    let point = [left - 0.25, 0.5, front];
    let dir = [0.0, 0.0, -1.0];
    vec![
        DamageMark { kind: MARK_SCUFF, point, dir, energy_j: 6645.0, slide: [-0.3, 0.0, 0.0], paint: mark_paint(0xff2020b0), ..Default::default() },
        DamageMark { kind: MARK_DENT, point, dir, depth_m: 0.2, radius_m: 0.8, energy_j: 30000.0, zone_m: 0.7, ..Default::default() },
    ]
}

/// A block of `marks` alone (no cage points: the vertex stage leaves the body; the colour
/// stage draws the marks).
fn marks_only(lib: &Library, model: u32, marks: &[DamageMark]) -> Vec<[u32; 4]> {
    let dm = lib.dents.as_ref().and_then(|d| d.model(model)).expect("a caged body");
    car_block(&[], &[], &held_tyres(&dm.wheels), marks)
}

fn same(what: &str, base: &[(Vec<u8>, Vec<u8>)], other: &[(Vec<u8>, Vec<u8>)]) {
    for (n, hour) in HOURS.iter().enumerate() {
        let (pixels, step) = differing(&base[n].0, &other[n].0);
        eprintln!("car marks ({what}), {hour} h: {pixels} pixels differ, at most {step} f16 steps");
        assert_eq!(pixels, 0, "{what}, {hour} h: the same bytes as with the switch off");
    }
}

/// On, a car no hit marked: the same bytes as off (the library without dent weights), with no
/// car marked, with a marked car out of view (the colour stage reads its word), and with every
/// car given an empty block.
fn undamaged_draw_the_same_bytes(car_finish: bool) {
    let opts = eo_render::GpuOptions::default();
    let ctx = GpuContext::new(GpuContext::create_instance(&opts), None, opts).expect("a GPU adapter is required");
    let (off, on) = (library(false), library(true));
    if on.dents.is_none() {
        eprintln!("car marks: the vehicle cages are not fetched; skipped");
        return;
    }
    let look = Look { car_finish, traced: false, layers: true };
    let cam = row_camera();
    let size = (320, 180);
    let base = draw(&ctx, off, look, &row(|_| None), &cam, size, &HOURS, 2);
    same("no car marked", &base, &draw(&ctx, on, look, &row(|_| None), &cam, size, &HOURS, 2));
    // a seventh car, marked, 60 m behind the camera
    let mut behind = row(|_| None);
    let model = behind[0].0.model;
    behind.push((GpuAgent { pos: [0.0, 0.0, 60.0], ..behind[0].0 }, Some(marks_only(on, model, &corner_marks(on, model)))));
    same("a marked car out of view", &base, &draw(&ctx, on, look, &behind, &cam, size, &HOURS, 2));
    same("every car an empty block", &base, &draw(&ctx, on, look, &row(|m| Some(marks_only(on, m, &[]))), &cam, size, &HOURS, 2));
}

#[test]
fn car_marks_undamaged_draw_the_same_bytes_in_the_cars_module() {
    undamaged_draw_the_same_bytes(true);
}

#[test]
fn car_marks_undamaged_draw_the_same_bytes_in_the_mixed_module() {
    undamaged_draw_the_same_bytes(false);
}

/// Marks at the front left corner of each of the row of cars change the frame by day and by
/// night, every pixel a number and none left empty: the cars' own module, the mixed one and the
/// traced cars (binding 16 seen by the colour stage too, under Metal's buffer limit).
#[test]
fn car_marks_draw_on_the_cars() {
    let ctx = super::car_wear_frames::gpu();
    let lib = library(true);
    if lib.dents.is_none() {
        eprintln!("car marks: the vehicle cages are not fetched; skipped");
        return;
    }
    let cam = row_camera();
    for (what, look) in [("the cars' module", Look { car_finish: true, traced: false, layers: true }), ("the mixed module", Look { car_finish: false, traced: false, layers: true }), ("the traced cars", Look { car_finish: true, traced: true, layers: true })] {
        if look.traced && !ctx.ray_query {
            eprintln!("car marks: no ray queries; the traced cars skipped");
            continue;
        }
        let base = draw(&ctx, lib, look, &row(|_| None), &cam, (320, 180), &HOURS, 2);
        let marked = draw(&ctx, lib, look, &row(|m| Some(marks_only(lib, m, &corner_marks(lib, m)))), &cam, (320, 180), &HOURS, 2);
        for (n, hour) in HOURS.iter().enumerate() {
            let (pixels, step) = differing(&base[n].0, &marked[n].0);
            let bad = marked[n].0.chunks(8).filter(|p| (0..4).any(|k| (u16::from_le_bytes([p[2 * k], p[2 * k + 1]]) & 0x7c00) == 0x7c00)).count();
            let empty = marked[n].0.chunks(8).filter(|p| p[6..8] == [0, 0]).count();
            eprintln!("car marks ({what}), {hour} h: {pixels} pixels differ (at most {step} f16 steps); {bad} not numbers, {empty} empty");
            assert!(pixels > 100, "{what}, {hour} h: the marks are drawn");
            assert_eq!(bad, 0, "{what}, {hour} h: every pixel a number");
            assert_eq!(empty, 0, "{what}, {hour} h: no pixel left empty");
        }
    }
}

/// The fixture's cars' paints: the striker white, the parked car a dark blue (`GpuAgent::color`).
const STRIKER_PAINT: u32 = 0xffe2_e4e6;
const PARKED_PAINT: u32 = 0xff5c_3a22;

/// The middle of a windscreen's web on the model (agents_marks.wgsl `ag_mk_glass`: over the
/// crush at `hit_x`, 0.3 m below the glass's top), on its glass ahead of the B-pillar.
fn screen_point(lib: &Library, model: u32, hit_x: f32) -> Vec3 {
    use eo_agents::automotive::glass;
    let fr = glass::frames(lib, glass::FrameRules::from_records().unwrap())[model as usize];
    let (x, y) = ((hit_x * 0.6).clamp(-0.45, 0.45), fr[1] - 0.3);
    let m = &lib.models[model as usize];
    let mesh = &lib.meshes[m.meshes[0] as usize];
    let tris = &lib.indices[mesh.glass_first as usize..(mesh.glass_first + mesh.glass_count) as usize];
    let near: Vec<f32> = tris.iter().map(|&i| lib.vertices[(mesh.base_vertex + i as i32) as usize].pos).filter(|p| p[2] > fr[0] && (p[1] - y).abs() < 0.12 && (p[0] - x).abs() < 0.45).map(|p| p[2]).collect();
    let z = if near.is_empty() { fr[0] + 0.9 } else { near.iter().sum::<f32>() / near.len() as f32 };
    Vec3::new(x, y, z)
}

/// (evidence) eo-player's crash fixture as eo-app draws it (`EO_CAR_MARKS_BLOCKS`): each car's
/// marks and dents on the studio sedan, on and off, from 4, 15 and 50 m (a three-quarter view
/// of the hit), by day, and from 4 m by night, and a cracked windscreen from 4 m by day and by
/// night, into `EO_CAR_MARKS_SAVE`. Nothing without both.
#[test]
fn car_marks_fixture_pictures() {
    let (Ok(json), Ok(dir)) = (std::env::var("EO_CAR_MARKS_BLOCKS"), std::env::var("EO_CAR_MARKS_SAVE")) else {
        eprintln!("car marks: EO_CAR_MARKS_BLOCKS and EO_CAR_MARKS_SAVE not set; no pictures");
        return;
    };
    let rows: Vec<serde_json::Value> = serde_json::from_slice(&std::fs::read(&json).expect("the blocks file")).expect("json");
    let only = std::env::var("EO_CAR_MARKS_ONLY").ok();
    let opts = eo_render::GpuOptions::default();
    let ctx = GpuContext::new(GpuContext::create_instance(&opts), None, opts).expect("a GPU adapter is required");
    let lib = library(true);
    let dents = lib.dents.as_ref().expect("dent weights");
    let model = *lib.meta.vehicle_models.get("sedan").expect("the sedan");
    let dm = dents.model(model).expect("the sedan's cage");
    let look = Look { car_finish: true, traced: false, layers: true };
    let (w, h) = (960u32, 540u32);
    std::fs::create_dir_all(&dir).unwrap();
    let save = |name: &str, ldr: &[u8]| {
        let file = std::io::BufWriter::new(std::fs::File::create(std::path::Path::new(&dir).join(name)).unwrap());
        let mut enc = png::Encoder::new(file, w, h);
        enc.set_color(png::ColorType::Rgba);
        enc.set_depth(png::BitDepth::Eight);
        enc.write_header().unwrap().write_image_data(ldr).unwrap();
    };
    for row in &rows {
        let (place, kmh, car) = (row["place"].as_str().unwrap(), row["kmh"].as_f64().unwrap(), row["car"].as_str().unwrap());
        // (`EO_CAR_MARKS_ONLY`: the rows whose name holds one of its comma-separated parts)
        let name = format!("{place}-{:02}-{car}", kmh as u32);
        if only.as_ref().is_some_and(|o| !o.split(',').any(|part| name.contains(part))) {
            continue;
        }
        let offsets: Vec<[f32; 3]> = row["offsets"].as_array().unwrap().iter().map(|o| std::array::from_fn(|k| o[k].as_f64().unwrap() as f32)).collect();
        assert_eq!(offsets.len(), dm.points.len(), "the studio sedan's cage");
        let words: Vec<[u32; 4]> = row["marks"].as_array().unwrap().iter().map(|r| std::array::from_fn(|k| r[k].as_u64().unwrap() as u32)).collect();
        let (own, other) = if car == "striker" { (STRIKER_PAINT, PARKED_PAINT) } else { (PARKED_PAINT, STRIKER_PAINT) };
        let marks: Vec<DamageMark> = words
            .chunks(4)
            .map(|c| {
                let mut m: DamageMark = bytemuck::cast([c[0], c[1], c[2], c[3]]);
                if m.kind == MARK_SCUFF {
                    m.paint = mark_paint(other);
                }
                m
            })
            .collect();
        let Some(hit) = marks.first().copied() else {
            eprintln!("car marks: {place} {kmh} km/h, {car}: no mark (under the bumper threshold)");
            continue;
        };
        let dented = offsets.iter().any(|o| *o != [0.0; 3]);
        // off (no block: the same bytes as the switch off), the dent alone (the cage's offsets,
        // no marks: before CM11's marks) and the dent with its marks
        let block = |marks: &[DamageMark]| if dented { draw_block(dm, &mut offsets.clone(), marks).0 } else { car_block(&[], &[], &held_tyres(&dm.wheels), marks) };
        let states = [("off", None), ("dent", dented.then(|| block(&[]))), ("marks", Some(block(&marks)))];
        let agent = GpuAgent { pos: [0.0, 0.0, 0.0], model, rot: [0.0, 0.0, 0.0, 1.0], color: own, scale: 1.0, ..Default::default() };
        // the hit, seen from outside it and 35 degrees round, a little above
        let at = Vec3::from(hit.point);
        let out = -Vec3::from(hit.dir).with_y(0.0).normalize_or(Vec3::Z);
        let round = Quat::from_rotation_y(35f32.to_radians()) * out;
        // a front crush that cracks the windscreen (`AG_MK_SCREEN_J`'s least, pushed back): its
        // web seen from 4 m ahead, to one side and above, by day and by night
        let screen = marks.iter().find(|m| m.kind == MARK_DENT && m.energy_j >= 15_000.0 && -Vec3::from(m.dir).normalize_or_zero().z > 0.5).map(|m| screen_point(lib, model, m.point[0]));
        let mut drawn = 0;
        for (state, b) in states {
            if state == "dent" && b.is_none() {
                continue;
            }
            // (a renderer of its own each: the same frames' jitter and history for each state)
            studio(&ctx, lib, look, &mut |r| {
                set_cars(&ctx, r, look, &[(agent, b.clone())], 0);
                let mut views: Vec<(String, Vec3, Vec3, f64)> = [("4m", 4.0f32, 0.6f32, 15.5f64), ("15m", 15.0, 2.5, 15.5), ("50m", 50.0, 6.0, 15.5), ("4m-night", 4.0, 0.6, 21.5)]
                    .into_iter()
                    .map(|(view, dist, up, hour)| (view.to_owned(), at, at + round * dist + Vec3::Y * up, hour))
                    .collect();
                if let Some(p) = screen {
                    let eye = p + Vec3::new(0.35, 0.55, 1.0).normalize() * 4.0;
                    views.push(("screen-4m".to_owned(), p, eye, 15.5));
                    views.push(("screen-4m-night".to_owned(), p, eye, 21.5));
                }
                for (view, look_at, eye, hour) in views {
                    let d = look_at - eye;
                    let cam = Camera::new(eye, d.x.atan2(-d.z), (d.y / d.length()).asin(), w as f32 / h as f32);
                    let shot = shoot(&ctx, r, look, &cam, (w, h), hour, 8);
                    save(&format!("{name}-{view}-{state}.png"), &shot.1);
                    drawn += 1;
                }
            });
        }
        eprintln!("car marks: {place} {kmh} km/h, {car}: {} mark(s), dented {dented}; {drawn} pictures", marks.len());
    }
}
