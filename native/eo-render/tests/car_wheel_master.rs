//! (`--car-wheel-master`, CM7 of Docs/CAR-MATERIALS-PLAN.md section 7.2) The wheels from
//! their records and the tyres' maps. CM1's frame (car_split.rs `shot`) sees its cars from
//! 9 to 14 m at an angle, so this file draws its own: parked bodies side on, a camera 5 m
//! from a front wheel (a long lens, the wheel filling the frame) and a row 15 m off, HDR
//! target, 13 h and 21.5 h: CM1's library in the cars' own module and the mixed one, the
//! play look's library (its vehicle materials, fleet-v4 and studio bodies, and the
//! wheels' finish, rotor and caliper textures, so the brakes' paths draw), and the cars
//! without `--car-materials`. Needs a GPU and the agent library.
//!
//! - Off, the frames are the frames drawn before the switch, byte for byte:
//!   `EO_CAR_WHEEL_FRAMES_BEFORE=<dir>` compares with frames a build without the switch
//!   saved (`EO_CAR_WHEEL_FRAMES_SAVE=<dir>`); without it, two draws agree. The agents'
//!   GPU bytes grow by the tyres' maps with materials (bound for the lab) and not without.
//! - On, the wheels' pixels move, the frames are the same bytes twice, and nothing fails
//!   validation; without materials nothing moves.
//! - With `EO_CAR_WHEEL_CLOSE_UPS=<dir>`, close-ups for the eye (PNG, the tone-mapped
//!   output, off and on): each body's front wheel from the side and from the front quarter
//!   at 5 m, and from the side at 15 m, the sun low and high.
//! - The tyre table's measured radii are the cooked bodies' wheels (the same frame and scale).

use super::car_split::{H, HOURS, ONE, W, differing, frame, slab};
use eo_agents::GpuAgent;
use eo_agents::library::{CookOptions, Library, PeopleSource};
use eo_render::camera::Camera;
use eo_render::car_wheel_master::with_car_wheel_master;
use eo_render::look::{self, LookOptions, ShaderFeatures};
use eo_render::{GpuContext, GpuOptions, Renderer, Targets, read_mapped, wgpu};
use glam::{Quat, Vec3};

fn gpu() -> GpuContext {
    let opts = GpuOptions::default();
    let ctx = GpuContext::new(GpuContext::create_instance(&opts), None, opts).expect("a GPU adapter is required");
    // group 2 grows with each car step's textures: the device's own cap a stage (the adapter's)
    eprintln!("car wheel master: the device samples {} textures a shader stage", ctx.device.limits().max_sampled_textures_per_shader_stage);
    ctx
}

/// CM1's library (`play` false: car_split.rs's) or the play look's (its vehicle materials,
/// fleet-v4 and studio bodies, as agent_solid.rs cooks it), each loaded once.
fn library(play: bool) -> &'static Library {
    if !play {
        return super::car_split::library();
    }
    static PLAY: std::sync::OnceLock<Library> = std::sync::OnceLock::new();
    PLAY.get_or_init(|| {
        let paths = eo_data::DataPaths::discover().expect("repo data");
        let cook = CookOptions { gltf_materials: true, car_materials: true, car_panels: true, fleet_v4: true, studio_cars: true, vehicle_materials: Some(Default::default()), ..Default::default() };
        Library::load_opts(&paths.repo_root, Some(&eo_assets::default_cache_dir()), &PeopleSource::Off, cook).expect("agent library")
    })
}

/// One stack drawn.
#[derive(Clone, Copy)]
struct Stack {
    name: &'static str,
    /// `--car-finish` (the cars' own module)
    car_finish: bool,
    /// the play look's library
    play: bool,
    /// `--car-materials`: without, the tyres' maps are not bound and the switch draws nothing
    materials: bool,
}

const STACKS: [Stack; 4] = [
    Stack { name: "cars-module", car_finish: true, play: false, materials: true },
    Stack { name: "mixed-module", car_finish: false, play: false, materials: true },
    Stack { name: "play-library", car_finish: true, play: true, materials: true },
    Stack { name: "no-materials", car_finish: false, play: false, materials: false },
];

/// The play look's stack (the close-ups').
const PLAY: Stack = STACKS[2];

/// The bodies the byte tests draw, by catalogue id: a midsize sedan (a sidewall map, a
/// floating caliper), a box truck (dual rear tyres, tread maps) and a sports coupe (a
/// fixed front caliper).
const TESTED: [&str; 3] = ["sedan", "boxTruck", "coupe"];

/// The bodies of the close-ups: those and a pickup (light-truck tyres) and a bus.
const CLOSE: [&str; 5] = ["sedan", "coupe", "pickup", "boxTruck", "cityBus"];

/// Where each body is parked: side on at (0, 0, -5), its left side to the camera's side.
fn parked_rot() -> Quat {
    Quat::from_rotation_y(-std::f32::consts::FRAC_PI_2)
}

fn parked(model: u32, at: Vec3, n: u32) -> GpuAgent {
    GpuAgent { pos: at.to_array(), model, rot: parked_rot().to_array(), color: 0xff6b6b6b + n * 0x0011_0f0d, speed: 0.0, scale: 1.0, ..Default::default() }
}

/// A camera at `eye` looking at `target` with a vertical field of `fov` degrees.
fn aim(eye: Vec3, target: Vec3, aspect: f32, fov: f32) -> Camera {
    let d = target - eye;
    let mut c = Camera::new(eye, d.x.atan2(-d.z), d.y.atan2(d.x.hypot(d.z)), aspect);
    c.fov_y_deg = fov;
    c
}

/// The shots of `ids` (those the library has): (name, camera, agents). `quarter` adds the
/// front-quarter view; `far` the side view from 15 m (one body), else one row of them all.
fn shots(lib: &Library, ids: &[&str], aspect: f32, quarter: bool, far: bool) -> Vec<(String, Camera, Vec<GpuAgent>)> {
    let found: Vec<(&str, u32)> = ids.iter().filter_map(|id| lib.meta.vehicle_models.get(*id).map(|&m| (*id, m))).collect();
    assert_eq!(found.len(), ids.len(), "the library draws the measured bodies: {found:?}");
    let mut out = vec![];
    let at = Vec3::new(0.0, 0.0, -5.0);
    for (n, (id, m)) in found.iter().enumerate() {
        let car = parked(*m, at, n as u32);
        // the front left wheel's centre in the world
        let w = lib.models[*m as usize].wheel[0];
        let hub = at + parked_rot() * Vec3::new(w[0], w[1], w[2]);
        let r = lib.models[*m as usize].wheel_radius;
        let side = Vec3::new(0.0, 0.3, 1.0).normalize();
        out.push((format!("{id}-side-5m"), aim(hub + side * 5.0, hub, aspect, 9.0 * r / 0.34), vec![car]));
        if quarter {
            // from ahead of the car (world -x) and to its side, a little above the hub
            let q = Vec3::new(-0.62, 0.32, 0.72).normalize();
            out.push((format!("{id}-quarter-5m"), aim(hub + q * 5.0, hub, aspect, 9.0 * r / 0.34), vec![car]));
        }
        if far {
            out.push((format!("{id}-side-15m"), aim(hub + side * 15.0, hub, aspect, 3.5 * r / 0.34), vec![car]));
        }
    }
    if !far {
        let row: Vec<GpuAgent> = found.iter().enumerate().map(|(n, (_, m))| parked(*m, Vec3::new((n as f32 - (found.len() as f32 - 1.0) * 0.5) * 7.0, 0.0, -15.0), n as u32)).collect();
        out.push(("row-15m".into(), aim(Vec3::new(0.0, 1.2, 0.0), Vec3::new(0.0, 0.6, -15.0), aspect, 45.0), row));
    }
    out
}

/// A renderer with the agents attached, in the play look's car stack (its wheel finish,
/// rotor and caliper textures, `--rotor-pbr` and `--caliper-pbr`, included).
fn renderer(ctx: &GpuContext, s: Stack) -> Renderer {
    let (mut v, mut i, mut o) = (vec![], vec![], vec![]);
    slab(&mut v, &mut i, &mut o);
    let mut r = Renderer::from_parts(ctx, &v, &i, &o, wgpu::TextureFormat::Rgba8UnormSrgb, 1).unwrap();
    let options = LookOptions { car_materials: u8::from(s.materials), car_finish: u8::from(s.car_finish), car_signals: false, car_lamps: 0, car_wet: 0, car_reflections: u8::from(s.materials), wheel_finish: true, rotor_pbr: true, caliper_pbr: true, ..r.look.options };
    r.look.set_options(&ctx.device, options);
    r.attach_agents(ctx, library(s.play)).unwrap_or_else(|e| panic!("attach_agents: {e:#}"));
    r
}

fn features(s: Stack) -> ShaderFeatures {
    ShaderFeatures { car_materials: s.materials, car_reflections: s.materials, car_finish: s.car_finish, car_signals: false, car_lamps: false, car_wet: false, ..ShaderFeatures::ALL }
}

/// Every byte-test shot at each time of day (HDR bytes), with the switch as the caller
/// scoped it, and the agents' GPU bytes.
fn wheels(ctx: &GpuContext, s: Stack) -> (Vec<(String, Vec<u8>)>, u64) {
    look::with_shader_features(features(s), || {
        let scope = ctx.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let mut r = renderer(ctx, s);
        let bytes = r.agents.get().unwrap().bytes;
        let mut out = vec![];
        for (name, cam, agents) in shots(library(s.play), &TESTED, W as f32 / H as f32, false, false) {
            r.agents.get().unwrap().upload(&ctx.queue, &agents);
            for &hour in &HOURS {
                r.look.set_time_of_day(hour);
                out.push((format!("{name}-{hour}h"), frame(ctx, &r, &cam, 2)));
            }
        }
        if let Some(e) = pollster::block_on(scope.pop()) {
            panic!("{e}");
        }
        (out, bytes)
    })
}

/// Off: each stack's frames are the same bytes twice and, given saved frames, the saved
/// bytes. The agents' GPU bytes are the saved ones plus the tyres' maps where the cars draw
/// with materials, and the saved ones without (the off cost, printed).
#[test]
fn car_wheel_master_off_draws_the_frames_drawn_before_it() {
    let _one = ONE.lock().unwrap_or_else(|e| e.into_inner());
    let ctx = gpu();
    for s in STACKS {
        let stack = s.name;
        let (now, bytes) = with_car_wheel_master(false, || wheels(&ctx, s));
        // the repeat once (the cars' module): the scene's own draws are deterministic
        let again = if s.car_finish && !s.play { Some(with_car_wheel_master(false, || wheels(&ctx, s)).0) } else { None };
        let bytes_name = format!("{stack}-agent-bytes.txt");
        if let Ok(dir) = std::env::var("EO_CAR_WHEEL_FRAMES_SAVE") {
            std::fs::create_dir_all(&dir).unwrap();
            std::fs::write(std::path::Path::new(&dir).join(&bytes_name), bytes.to_string()).unwrap();
        }
        if let Ok(dir) = std::env::var("EO_CAR_WHEEL_FRAMES_BEFORE") {
            // a saved set from before the byte count was saved has none: no check
            if let Ok(before) = std::fs::read_to_string(std::path::Path::new(&dir).join(&bytes_name)) {
                let before: u64 = before.trim().parse().unwrap();
                let more = bytes as i64 - before as i64;
                eprintln!("car wheel master off, {stack}: the agents' GPU bytes {before} before, {bytes} now ({more:+} bytes, {:+.2} MB)", more as f64 / 1048576.0);
                if s.materials {
                    assert!(more > 0, "{stack}: the tyres' maps are bound with materials");
                } else {
                    assert_eq!(more, 0, "{stack}: nothing more bound without materials");
                }
            }
        }
        for (n, (shot, a)) in now.iter().enumerate() {
            let name = format!("{stack}-{shot}.hdr");
            if let Some(again) = &again {
                assert!(differing(a, &again[n].1).is_empty(), "{name}: one build draws the same bytes twice");
            }
            if let Ok(dir) = std::env::var("EO_CAR_WHEEL_FRAMES_SAVE") {
                std::fs::create_dir_all(&dir).unwrap();
                std::fs::write(std::path::Path::new(&dir).join(&name), a).unwrap();
            }
            if let Ok(dir) = std::env::var("EO_CAR_WHEEL_FRAMES_BEFORE") {
                let before = std::fs::read(std::path::Path::new(&dir).join(&name)).unwrap_or_else(|e| panic!("{dir}/{name}: {e}"));
                let differ = differing(&before, a);
                eprintln!("car wheel master off, {name}: {} of {} pixels differ from the saved frame", differ.len(), a.len() / 8);
                assert!(differ.is_empty(), "{name}: the switch off draws the bytes drawn before it");
            }
        }
        eprintln!("car wheel master off, {stack}: {} frames", now.len());
    }
}

/// On: the wheels' pixels move, the frames are the same bytes twice, nothing fails
/// validation; without materials the switch draws nothing.
#[test]
fn car_wheel_master_on_moves_the_wheels() {
    let _one = ONE.lock().unwrap_or_else(|e| e.into_inner());
    let ctx = gpu();
    for s in STACKS {
        let stack = s.name;
        let (off, off_bytes) = with_car_wheel_master(false, || wheels(&ctx, s));
        let (on, on_bytes) = with_car_wheel_master(true, || wheels(&ctx, s));
        assert_eq!(off_bytes, on_bytes, "{stack}: the switch binds nothing of its own");
        // the repeat once (the cars' module): the switch's own draws are deterministic
        let on2 = if s.car_finish && !s.play { Some(with_car_wheel_master(true, || wheels(&ctx, s)).0) } else { None };
        let mut moved_day = 0;
        for (n, ((shot, a), (_, b))) in off.iter().zip(&on).enumerate() {
            let name = format!("{stack}-{shot}");
            if let Some(again) = &on2 {
                assert!(differing(b, &again[n].1).is_empty(), "{name}: on draws the same bytes twice");
            }
            let moved = differing(a, b);
            eprintln!("car wheel master, {name}: {} of {} pixels moved", moved.len(), a.len() / 8);
            if shot.ends_with("13h") {
                moved_day += moved.len();
            }
        }
        if s.materials {
            assert!(moved_day > 0, "{stack}: the switch reaches the wheels by day");
        } else {
            assert_eq!(moved_day, 0, "{stack}: without materials the switch draws nothing");
        }
    }
}

/// The tone-mapped output (RGBA8, sRGB) of `w` x `h` after `frames` frames.
fn ldr(ctx: &GpuContext, r: &Renderer, cam: &Camera, w: u32, h: u32, frames: usize) -> Vec<u8> {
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
    let row = (w * 4).div_ceil(256) * 256;
    let b = d.create_buffer(&wgpu::BufferDescriptor { label: None, size: (row * h) as u64, usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
    let mut enc = d.create_command_encoder(&Default::default());
    enc.copy_texture_to_buffer(
        out.as_image_copy(),
        wgpu::TexelCopyBufferInfo { buffer: &b, layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(row), rows_per_image: Some(h) } },
        wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
    );
    ctx.queue.submit([enc.finish()]);
    let raw = read_mapped(ctx, &b).unwrap();
    (0..h as usize).flat_map(|y| raw[y * row as usize..y * row as usize + w as usize * 4].to_vec()).collect()
}

/// Close-ups for the eye (not a pass or fail), with `EO_CAR_WHEEL_CLOSE_UPS=<dir>`.
#[test]
fn car_wheel_master_close_ups() {
    let Ok(dir) = std::env::var("EO_CAR_WHEEL_CLOSE_UPS") else {
        eprintln!("car wheel master close-ups: set EO_CAR_WHEEL_CLOSE_UPS to write them");
        return;
    };
    let _one = ONE.lock().unwrap_or_else(|e| e.into_inner());
    let ctx = gpu();
    let (w, h) = (720u32, 540u32);
    let hours: Vec<f64> = std::env::var("EO_CAR_WHEEL_CLOSE_UP_HOURS").map(|s| s.split(',').filter_map(|v| v.parse().ok()).collect()).unwrap_or(vec![8.0, 13.0]);
    let ids: Vec<String> = std::env::var("EO_CAR_WHEEL_CLOSE_UP_BODIES").map(|s| s.split(',').map(str::to_owned).collect()).unwrap_or(CLOSE.iter().map(|s| s.to_string()).collect());
    let ids: Vec<&str> = ids.iter().map(String::as_str).collect();
    std::fs::create_dir_all(&dir).unwrap();
    for on in [false, true] {
        with_car_wheel_master(on, || {
            look::with_shader_features(features(PLAY), || {
                let mut r = renderer(&ctx, PLAY);
                for (name, cam, agents) in shots(library(true), &ids, w as f32 / h as f32, true, true) {
                    r.agents.get().unwrap().upload(&ctx.queue, &agents);
                    for &hour in &hours {
                        r.look.set_time_of_day(hour);
                        let px = ldr(&ctx, &r, &cam, w, h, 3);
                        let path = std::path::Path::new(&dir).join(format!("{name}-{hour}h-{}.png", if on { "on" } else { "off" }));
                        let f = std::io::BufWriter::new(std::fs::File::create(&path).unwrap());
                        let mut e = png::Encoder::new(f, w, h);
                        e.set_color(png::ColorType::Rgba);
                        e.set_depth(png::BitDepth::Eight);
                        e.write_header().unwrap().write_image_data(&px).unwrap();
                    }
                }
            })
        });
    }
}

/// The tyre table's outer radii are the cooked bodies' wheel radii (the measurements and
/// the shader's wheel frame agree in scale), and the switch's table holds every measured
/// body the library draws.
#[test]
fn car_wheel_master_table_matches_the_cooked_wheels() {
    let lib = library(true);
    let list = eo_agents::automotive::treads::Treads::compiled().unwrap();
    let t = eo_render::car_wheel_master::table(lib, &list, [true; 3]).unwrap();
    assert!(t.bodies >= 20 && t.tyres > 0, "{} bodies, {} tyres", t.bodies, t.tyres);
    let texel = |i: usize| t.texels[i];
    let mut checked = 0;
    for (id, &m) in &lib.meta.vehicle_models {
        let model = &lib.models[m as usize];
        let base = m as usize * eo_render::car_wheel_master::MODEL_TEXELS;
        for wi in 0..4 {
            let slot = texel(base + wi / 2);
            let (first, count) = (slot[(wi & 1) * 2] as usize, slot[(wi & 1) * 2 + 1] as usize);
            for k in 0..count {
                let at = first + k * eo_render::car_wheel_master::TYRE_TEXELS;
                let outer = texel(at + 2)[0] / 1000.0;
                let axial = texel(at + 1);
                // a staggered body's rear tyres are larger than the one wheel radius it cooks
                let limit = if wi < 2 { 0.02 } else { 0.08 } * model.wheel_radius.max(0.2);
                assert!((outer - model.wheel_radius).abs() < limit, "{id} wheel {wi}: measured outer {outer} m against the cooked {} m", model.wheel_radius);
                assert!(axial[0] < axial[1], "{id} wheel {wi}: axial span");
                checked += 1;
            }
        }
    }
    eprintln!("car wheel master table: {} bodies, {} tyres; {checked} checked against the cooked wheels", t.bodies, t.tyres);
    assert!(checked > 0, "some tyre checked");
}
