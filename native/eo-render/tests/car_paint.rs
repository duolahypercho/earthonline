//! (`--car-paint-master`, CM4 of Docs/CAR-MATERIALS-PLAN.md) The layered paint on the
//! GPU: CM1's frame of six vehicle bodies (car_split.rs `shot`: HDR target, 13 h and
//! 21.5 h, the lamps lit by night), through the cars' own module and the mixed one.
//! With the switch every car pipeline compiles (no validation or internal error) and
//! the paint's code reaches the frame; without it the frames are the bytes drawn before
//! (the WGSL is the same text: car-materials-evidence/cm4/tools/car_paint_sf.py), and
//! `EO_CAR_PAINT_FRAMES_SAVE=<dir>` / `EO_CAR_PAINT_FRAMES_BEFORE=<dir>` save and compare
//! them with another build's. `EO_CAR_PAINT_SPARKLE_SAVE=<dir>` writes the flakes'
//! sparkle evidence (two metallic fleet sedans, 1 to 15 m, sun and street lamp, off and
//! on) for car-materials-evidence/cm4/tools/sparkle_measure.py. Needs a GPU and the
//! agent library.

use super::car_split::{HOURS, ONE, differing, shot};
use eo_agents::GpuAgent;
use eo_render::camera::Camera;
use eo_render::{GpuContext, GpuOptions, Renderer, Targets, read_mapped, wgpu};
use eo_sky::lights::{LampKind, LampLight};
use glam::{Quat, Vec3};

fn gpu() -> GpuContext {
    let opts = GpuOptions::default();
    GpuContext::new(GpuContext::create_instance(&opts), None, opts).expect("a GPU adapter is required")
}

fn module(car_finish: bool) -> &'static str {
    if car_finish { "cars-module" } else { "mixed-module" }
}

/// The frames with the switch `on` (set for the pipelines' build, then put back).
fn painted(ctx: &GpuContext, car_finish: bool, on: bool) -> (Vec<Vec<u8>>, f64) {
    eo_render::agents::set_car_paint_master(on);
    let out = shot(ctx, car_finish, false);
    eo_render::agents::set_car_paint_master(false);
    out
}

fn f16(b: [u8; 2]) -> f32 {
    let h = u16::from_le_bytes(b);
    let s = if h >> 15 != 0 { -1.0 } else { 1.0 };
    let e = ((h >> 10) & 31) as i32;
    let m = (h & 1023) as f32;
    if e == 31 {
        return f32::NAN;
    }
    s * if e == 0 { m * 2f32.powi(-24) } else { (1.0 + m / 1024.0) * 2f32.powi(e - 15) }
}

/// The mean of each channel over the frame (f16 HDR), for the report.
fn mean(frame: &[u8]) -> [f32; 3] {
    let mut s = [0.0f64; 3];
    let n = frame.len() / 8;
    for p in frame.chunks(8) {
        for (k, v) in s.iter_mut().enumerate() {
            *v += f64::from(f16([p[2 * k], p[2 * k + 1]]));
        }
    }
    s.map(|v| (v / n as f64) as f32)
}

/// The cars' own module (`--car-finish`, the play look's).
#[test]
fn car_paint_master_in_the_cars_module() {
    compiles_and_reaches_the_frame_off_keeps_it(true);
}

/// The mixed module (the cars and the people in one, without `--car-finish`).
#[test]
fn car_paint_master_in_the_mixed_module() {
    compiles_and_reaches_the_frame_off_keeps_it(false);
}

/// Off: given saved frames, the saved bytes (one build drawing the same bytes twice is
/// car_records.rs's). On: the cars' pipelines compile and the paint moves pixels,
/// every one finite.
fn compiles_and_reaches_the_frame_off_keeps_it(car_finish: bool) {
    let _one = ONE.lock().unwrap_or_else(|e| e.into_inner());
    let ctx = gpu();
    {
        let (off, ms_off) = painted(&ctx, car_finish, false);
        let (on, ms_on) = painted(&ctx, car_finish, true);
        for (n, hour) in HOURS.iter().enumerate() {
            let name = format!("{}-{hour}h.hdr", module(car_finish));
            if let Ok(dir) = std::env::var("EO_CAR_PAINT_FRAMES_SAVE") {
                std::fs::create_dir_all(&dir).unwrap();
                std::fs::write(std::path::Path::new(&dir).join(&name), &off[n]).unwrap();
                std::fs::write(std::path::Path::new(&dir).join(format!("on-{name}")), &on[n]).unwrap();
            }
            if let Ok(dir) = std::env::var("EO_CAR_PAINT_FRAMES_BEFORE") {
                let before = std::fs::read(std::path::Path::new(&dir).join(&name)).unwrap_or_else(|e| panic!("{dir}/{name}: {e}"));
                let differ = differing(&before, &off[n]);
                eprintln!("car paint off, {name}: {} of {} pixels differ from the saved frame", differ.len(), off[n].len() / 8);
                assert!(differ.is_empty(), "{name}: without the switch the bytes drawn before");
            }
            let moved = differing(&off[n], &on[n]);
            let finite = on[n].chunks(2).all(|h| f16([h[0], h[1]]).is_finite());
            eprintln!(
                "car paint, {name}: the switch moves {} of {} pixels; frame mean {:?} off, {:?} on; attach {ms_off:.0} ms off, {ms_on:.0} ms on",
                moved.len(),
                on[n].len() / 8,
                mean(&off[n]),
                mean(&on[n])
            );
            assert!(finite, "{name}: every pixel finite with the switch");
            assert!(!moved.is_empty(), "{name}: the paint's code reaches the frame");
        }
    }
}

/// agents-js.json's "silver" (#a6abaf) and "red" (#8a2b26), as `GpuAgent::color` packs them.
const SILVER: u32 = 0xffaf_aba6;
const RED: u32 = 0xff26_2b8a;

/// draw.wgsl `st_hash`.
fn st_hash(p: [f32; 2]) -> f32 {
    let fr = |v: f32| v - v.floor();
    let q = [fr(p[0] * 0.1031), fr(p[1] * 0.1030)];
    let d = q[0] * (q[1] + 33.33) + q[1] * (q[0] + 33.33);
    let r = [q[0] + d, q[1] + d];
    fr((r[0] + r[1]) * r[0])
}

/// A colour within one step of `c` whose body draws with flakes: agents_draw.wgsl gives a
/// coloured fleet body its flakes when its hash (of the colour and the model) is under 0.5.
fn metallic(c: u32, model: u32) -> u32 {
    (0..64u32)
        .map(|k| (c & 0xffff_ff00) | ((c & 0xff) ^ k))
        .find(|&c| {
            let hs = [(c & 0xfff) as f32, model as f32 + ((c >> 12) & 0xfff) as f32 * 0.37];
            st_hash([hs[0] + 11.7, hs[1] + 4.3]) < 0.35
        })
        .expect("a metallic draw")
}

/// One evidence view: the body it looks at, the camera's distance from the hood's middle
/// (m, along the ground) and the hour (13 h the sun; 21.5 h night under one street lamp).
struct SparkleView {
    name: String,
    car: usize,
    distance: f32,
    hour: f64,
}

/// The cars' hood (the body's frame): the point the views look at, and where a lamp
/// stands from it at night.
const HOOD: Vec3 = Vec3::new(0.0, 0.9, 1.3);

/// The frames of `views` (HDR f16 and displayed sRGB) of two fleet sedans, silver and red,
/// noses to the north, the hood between the camera and the sun (or the lamp): the eye
/// 1.6 m up, north of the hood. The paint switch is read when the pipelines are built.
fn sparkle_frames(ctx: &GpuContext, (w, h): (u32, u32), views: &[SparkleView], frames: usize) -> Vec<(Vec<u8>, Vec<u8>, Camera)> {
    use eo_render::look::{self, LookOptions, ShaderFeatures};
    let lib = super::car_wear_frames::library();
    let sedan = *lib.meta.vehicle_models.get("sedan").expect("the library draws the fleet sedan");
    let cars = [(Vec3::ZERO, SILVER), (Vec3::new(12.0, 0.0, 0.0), metallic(RED, sedan))];
    let rot = Quat::from_rotation_y(std::f32::consts::PI);
    let agents: Vec<GpuAgent> = cars.iter().map(|(p, c)| GpuAgent { pos: p.to_array(), model: sedan, rot: rot.to_array(), color: *c, scale: 1.0, ..Default::default() }).collect();
    eo_look::sun::set_day_of_year(265.0);
    let features = ShaderFeatures { car_materials: true, car_reflections: true, car_finish: true, car_signals: false, car_lamps: true, car_wet: true, ..ShaderFeatures::ALL };
    look::with_shader_features(features, || {
        let (mut v, mut i, mut o) = (vec![], vec![], vec![]);
        super::car_split::slab(&mut v, &mut i, &mut o);
        let mut r = Renderer::from_parts(ctx, &v, &i, &o, wgpu::TextureFormat::Rgba8UnormSrgb, 1).unwrap();
        // the sky's stages as the game runs them (its lamps gathered, the exposure, the
        // temporal resolve), the weather clear
        let sky = eo_render::sky::SkyOptions::default();
        let options = LookOptions { car_materials: 1, car_finish: 1, car_lamps: 1, car_wet: 1, car_reflections: 1, sky, ..r.look.options };
        r.look.set_options(&ctx.device, options);
        let scope = ctx.device.push_error_scope(wgpu::ErrorFilter::Validation);
        r.attach_agents(ctx, lib).unwrap_or_else(|e| panic!("attach_agents: {e:#}"));
        r.agents.get().unwrap().upload(&ctx.queue, &agents);
        let out = ctx.device.create_texture(&wgpu::TextureDescriptor {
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
        let targets = Targets::new(&ctx.device, w, h, wgpu::TextureFormat::Rgba8UnormSrgb, 1);
        let read = |tex: &wgpu::Texture, px: u32| {
            let row = (w * px).div_ceil(256) * 256;
            let b = ctx.device.create_buffer(&wgpu::BufferDescriptor { label: None, size: (row * h) as u64, usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
            let mut enc = ctx.device.create_command_encoder(&Default::default());
            enc.copy_texture_to_buffer(
                tex.as_image_copy(),
                wgpu::TexelCopyBufferInfo { buffer: &b, layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(row), rows_per_image: Some(h) } },
                wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
            );
            ctx.queue.submit([enc.finish()]);
            let raw = read_mapped(ctx, &b).unwrap();
            (0..h as usize).flat_map(|y| raw[y * row as usize..y * row as usize + (w * px) as usize].to_vec()).collect::<Vec<u8>>()
        };
        let shots = views
            .iter()
            .map(|view| {
                let (at_car, _) = cars[view.car];
                let hood = at_car + rot * HOOD;
                r.look.set_time_of_day(view.hour);
                // a full-cutoff street luminaire 8 m up, 6 m past the hood (as the sun stands
                // beyond it by day), about 30 lux at its foot, in the street lamp role's colour
                let lamp = LampLight {
                    pos: [hood.x as f64, 8.0, (hood.z + 6.0) as f64],
                    candela: 30.0 * 64.0,
                    color: eo_sky::lights::street_lamp_color(),
                    range: 8.0 * 2.6,
                    dir: [0.0, -1.0, 0.0],
                    cos_outer: 75f64.to_radians().cos(),
                    cos_inner: 60f64.to_radians().cos(),
                    kind: LampKind::Street,
                };
                r.look.sky.set_lamps(&ctx.queue, if view.hour > 18.0 { std::slice::from_ref(&lamp) } else { &[] });
                let eye = Vec3::new(hood.x, 1.6, hood.z - view.distance);
                let to = hood - eye;
                let cam = Camera::new(eye, to.x.atan2(-to.z), (to.y / Vec3::new(to.x, 0.0, to.z).length()).atan(), w as f32 / h as f32);
                for _ in 0..frames {
                    r.update(&ctx.queue, &cam);
                    let mut enc = ctx.device.create_command_encoder(&Default::default());
                    r.encode(&mut enc, &ov, None, &targets.depth, None);
                    ctx.queue.submit([enc.finish()]);
                }
                let hdr = r.look.hdr_target(w, h);
                (read(hdr.texture(), 8), read(&out, 4), cam)
            })
            .collect();
        if let Some(e) = pollster::block_on(scope.pop()) {
            panic!("car paint sparkle: {e}");
        }
        shots
    })
}

/// Evidence (`EO_CAR_PAINT_SPARKLE_SAVE=<dir>`, `EO_CAR_PAINT_SPARKLE_SIZE=WxH`, default
/// 1920x1080): a silver metallic fleet sedan and a red metallic one, 1, 2, 5 and 15 m from
/// the hood, in the sun (13 h, day 265, clear) and at night under one street lamp, with
/// the paint off and on. Writes each view's displayed frame (PNG), its HDR luminance
/// (f32, little-endian, row by row) and `views.json` (the camera, the hood's pixel and
/// the pixel's footprint at the hood, m). For the sparkle measurements against photographs.
#[test]
fn car_paint_sparkle_evidence() {
    let Ok(dir) = std::env::var("EO_CAR_PAINT_SPARKLE_SAVE") else {
        eprintln!("car paint sparkle: EO_CAR_PAINT_SPARKLE_SAVE not set; no frames written");
        return;
    };
    let size = std::env::var("EO_CAR_PAINT_SPARKLE_SIZE")
        .ok()
        .and_then(|s| s.split_once('x').and_then(|(a, b)| Some((a.parse().ok()?, b.parse().ok()?))))
        .unwrap_or((1920u32, 1080u32));
    let _one = ONE.lock().unwrap_or_else(|e| e.into_inner());
    let ctx = super::car_wear_frames::gpu();
    let mut views = vec![];
    for (car, what) in [(0, "silver"), (1, "red")] {
        for (hour, light) in [(13.0, "sun"), (21.5, "lamp")] {
            for distance in [1.0f32, 2.0, 5.0, 15.0] {
                views.push(SparkleView { name: format!("{what}-{light}-{distance:02}m"), car, distance, hour });
            }
        }
    }
    if let Ok(only) = std::env::var("EO_CAR_PAINT_SPARKLE_ONLY") {
        views.retain(|v| only.split(',').any(|o| v.name.contains(o)));
    }
    std::fs::create_dir_all(&dir).unwrap();
    let mut list = vec![];
    for on in [false, true] {
        eo_render::agents::set_car_paint_master(on);
        let shots = sparkle_frames(&ctx, size, &views, 24);
        eo_render::agents::set_car_paint_master(false);
        let side = if on { "on" } else { "off" };
        for (view, (hdr, srgb, cam)) in views.iter().zip(shots) {
            let stem = format!("{}-{side}", view.name);
            let path = std::path::Path::new(&dir).join(format!("{stem}.png"));
            let mut e = png::Encoder::new(std::io::BufWriter::new(std::fs::File::create(&path).unwrap()), size.0, size.1);
            e.set_color(png::ColorType::Rgba);
            e.set_depth(png::BitDepth::Eight);
            e.write_header().unwrap().write_image_data(&srgb).unwrap();
            let lum: Vec<u8> = hdr
                .chunks(8)
                .flat_map(|p| {
                    let c = [0, 1, 2].map(|k| f16([p[2 * k], p[2 * k + 1]]));
                    (0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]).to_le_bytes()
                })
                .collect();
            std::fs::write(std::path::Path::new(&dir).join(format!("{stem}.lum")), lum).unwrap();
            let rot = Quat::from_rotation_y(std::f32::consts::PI);
            let hood = [Vec3::ZERO, Vec3::new(12.0, 0.0, 0.0)][view.car] + rot * HOOD;
            let c = cam.view_proj() * hood.extend(1.0);
            let pixel = [(c.x / c.w * 0.5 + 0.5) * size.0 as f32, (0.5 - c.y / c.w * 0.5) * size.1 as f32];
            let range = (hood - cam.eye).length();
            let footprint = 2.0 * range * (cam.fov_y_deg.to_radians() * 0.5).tan() / size.1 as f32;
            list.push(serde_json::json!({"name": stem, "view": view.name, "paint": on, "distance_m": view.distance, "hour": view.hour,
                "eye": cam.eye.to_array(), "hood": hood.to_array(), "hood_pixel": pixel, "range_m": range, "pixel_m": footprint, "size": [size.0, size.1]}));
        }
    }
    std::fs::write(std::path::Path::new(&dir).join("views.json"), serde_json::to_string_pretty(&list).unwrap()).unwrap();
    eprintln!("car paint sparkle: {} frames in {dir}", list.len());
}
