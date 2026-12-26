//! (`--car-wear`, CM8's shader half of Docs/CAR-MATERIALS-PLAN.md) A row of the masked
//! fleet bodies (fleet-v4 with the studio cars, as the play look cooks them) by day and
//! by night, through the cars' own module, the mixed one, and the play look's traced cars
//! (`--car-rt`, `--car-rt-maps`). car_wear.rs draws it with the switch on and off.
//!
//! This file uses only what the renderer had before the switch (e5aa11465), so the build
//! before it can draw the same frames: `EO_CAR_WEAR_FRAMES_SAVE=<dir>` writes the off
//! frames, `EO_CAR_WEAR_FRAMES_BEFORE=<dir>` compares them byte for byte with a saved set.
//! Needs a GPU and the agent library.

use super::car_split::{HOURS, ONE, differing};
use eo_agents::GpuAgent;
use eo_agents::library::{CookOptions, Library, PeopleSource};
use eo_render::agents::AgentsGpu;
use eo_render::camera::Camera;
use eo_render::look::{self, LookOptions, ShaderFeatures};
use eo_render::scene::{GpuObject, ObjectKind, Vertex};
use eo_render::{GpuContext, GpuOptions, Renderer, Targets, read_mapped, wgpu};
use glam::{Quat, Vec3};

/// The device, with ray queries where the adapter has them (`Cars::Traced`).
pub(crate) fn gpu() -> GpuContext {
    let opts = GpuOptions::default();
    eo_render::rt_scene::set_wanted(true);
    let ctx = GpuContext::new(GpuContext::create_instance(&opts), None, opts).expect("a GPU adapter is required");
    eo_render::rt_scene::set_wanted(false);
    ctx
}

/// The row: one body of each kind, the studio coupe among them; sedanSport is the fleet-v3 sedan without `--fleet-v5`.
pub(crate) const BODIES: [&str; 6] = ["sedan", "coupe", "compactSuv", "deliveryVan", "patrolSuv", "sedanSport"];

/// The library as the play look cooks its fleet: fleet-v4 and the studio cars, with
/// `--car-materials`' roles; loaded once.
pub(crate) fn library() -> &'static Library {
    static LIB: std::sync::OnceLock<Library> = std::sync::OnceLock::new();
    LIB.get_or_init(|| {
        let paths = eo_data::DataPaths::discover().expect("repo data");
        let opts = CookOptions { car_materials: true, fleet_v4: true, studio_cars: true, ..Default::default() };
        let t0 = std::time::Instant::now();
        let lib = Library::load_opts(&paths.repo_root, Some(&eo_assets::default_cache_dir()), &PeopleSource::Off, opts).expect("agent library");
        eprintln!("car wear: library loaded in {:.1} s; notes {:?}", t0.elapsed().as_secs_f64(), lib.meta.vehicle_notes);
        lib
    })
}

fn ground(verts: &mut Vec<Vertex>, idx: &mut Vec<u32>, objects: &mut Vec<GpuObject>) {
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

/// A frame's HDR target (f16 RGBA) and its displayed picture (sRGB RGBA8), after `frames`.
fn frame(ctx: &GpuContext, r: &Renderer, cam: &Camera, frames: usize, (w, h): (u32, u32)) -> (Vec<u8>, Vec<u8>) {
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

/// Where the camera stands.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Pose {
    /// 1.6 m up at the origin, the row across the view 9 to 14 m away.
    Row,
    /// 1.3 m up, 3.9 m from the row's first body, looking at it.
    Close,
}

/// Where a frame set's time went, said when it ends.
struct Timing(std::time::Instant, f64, f64);

impl Drop for Timing {
    fn drop(&mut self) {
        eprintln!("car wear frames: renderer {:.1} s, agents {:.1} s, frames {:.1} s", self.1, self.2 - self.1, self.0.elapsed().as_secs_f64() - self.2);
    }
}

/// How the cars are drawn.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Cars {
    /// The mixed module (no `--car-finish`).
    Mixed,
    /// The cars' own module (`--car-finish`).
    Own,
    /// Their own module traced (`--car-rt`, `--car-rt-maps`: group 2 is the maps'
    /// layout), with the traced scene.
    Traced,
    /// The play look's path for the cars: traced, with the traced glass on (`--glass-rt`),
    /// so the traced composite runs and the G-buffer receiver (rt_composite.rs `fs_rtg`)
    /// draws the cars' opaque surfaces. (The rest of the play look's set compiles the city's
    /// whole cinematic shader, over a minute a frame set here.)
    Play,
}

/// The row's frames at `HOURS`: (HDR, displayed) each. `ready` runs once the cars are
/// uploaded, before the first frame.
pub(crate) fn draw(ctx: &GpuContext, cars: Cars, size: (u32, u32), pose: Pose, ready: &dyn Fn(&AgentsGpu, &wgpu::Queue)) -> Vec<(Vec<u8>, Vec<u8>)> {
    let lib = library();
    let bodies: Vec<u32> = BODIES.iter().map(|id| *lib.meta.vehicle_models.get(*id).unwrap_or_else(|| panic!("the library draws {id}"))).collect();
    // the row across the view, each body in its own place, turned to show a different side
    let agents: Vec<GpuAgent> = bodies
        .iter()
        .enumerate()
        .map(|(n, &model)| {
            let x = (n as f32 - (bodies.len() as f32 - 1.0) * 0.5) * 3.2;
            let z = -9.0 - (n % 2) as f32 * 5.0;
            GpuAgent { pos: [x, 0.0, z], model, rot: Quat::from_rotation_y(0.6 + n as f32).to_array(), color: 0xff2b33a8 + n as u32 * 0x0013_2a11, scale: 1.0, ..Default::default() }
        })
        .collect();
    let scene = match pose {
        Pose::Row => Scene { eye: Vec3::new(0.0, 1.6, 0.0), yaw: 0.0, pitch: -0.1, agents, hours: &HOURS },
        Pose::Close => Scene { eye: Vec3::new(-6.0, 1.3, -5.6), yaw: -0.53, pitch: -0.15, agents, hours: &HOURS },
    };
    draw_scene(ctx, cars, size, &scene, ready)
}

/// A camera (eye, yaw and pitch as `Camera::new` takes them: yaw 0 looks down -z) on the
/// ground, the cars on it, and the times of day of its frames.
pub(crate) struct Scene {
    pub(crate) eye: Vec3,
    pub(crate) yaw: f32,
    pub(crate) pitch: f32,
    pub(crate) agents: Vec<GpuAgent>,
    pub(crate) hours: &'static [f64],
}

/// The scene's frames at its hours: (HDR, displayed) each. `ready` runs once the cars are
/// uploaded, before the first frame.
pub(crate) fn draw_scene(ctx: &GpuContext, cars: Cars, size: (u32, u32), scene: &Scene, ready: &dyn Fn(&AgentsGpu, &wgpu::Queue)) -> Vec<(Vec<u8>, Vec<u8>)> {
    let traced = matches!(cars, Cars::Traced | Cars::Play);
    eo_render::rt_scene::set_wanted(traced);
    eo_render::agents::set_car_rt(traced);
    eo_render::agents::set_car_rt_maps(traced);
    let frames = draw_with(ctx, cars, size, scene, ready);
    eo_render::rt_scene::set_wanted(false);
    eo_render::agents::set_car_rt(false);
    eo_render::agents::set_car_rt_maps(false);
    frames
}

fn draw_with(ctx: &GpuContext, cars: Cars, size: (u32, u32), scene: &Scene, ready: &dyn Fn(&AgentsGpu, &wgpu::Queue)) -> Vec<(Vec<u8>, Vec<u8>)> {
    let (car_finish, traced) = (cars != Cars::Mixed, matches!(cars, Cars::Traced | Cars::Play));
    let lib = library();
    let aspect = size.0 as f32 / size.1 as f32;
    let cam = Camera::new(scene.eye, scene.yaw, scene.pitch, aspect);
    let glass_rt = cars == Cars::Play;
    let features = ShaderFeatures { car_materials: true, car_reflections: true, car_finish, car_signals: false, car_lamps: true, car_wet: true, car_rt: traced, glass_rt, ..ShaderFeatures::ALL };
    look::with_shader_features(features, || {
        let t0 = std::time::Instant::now();
        let (mut v, mut i, mut o) = (vec![], vec![], vec![]);
        ground(&mut v, &mut i, &mut o);
        let mut r = Renderer::from_parts(ctx, &v, &i, &o, wgpu::TextureFormat::Rgba8UnormSrgb, 1).unwrap();
        let options = LookOptions { car_materials: 1, car_finish: u8::from(car_finish), car_lamps: 1, car_wet: 1, car_reflections: 1, glass_rt, ..r.look.options };
        r.look.set_options(&ctx.device, options);
        let t_city = t0.elapsed().as_secs_f64();
        let scope = ctx.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let internal = ctx.device.push_error_scope(wgpu::ErrorFilter::Internal);
        r.attach_agents(ctx, lib).unwrap_or_else(|e| panic!("attach_agents: {e:#}"));
        let t_agents = t0.elapsed().as_secs_f64();
        let _timing = Timing(t0, t_city, t_agents);
        if traced {
            assert!(ctx.ray_query, "the adapter has ray queries");
            assert!(r.agents.get().unwrap().car_rt_ready(), "the cars' traced pipelines are made");
            assert!(r.rt_scene_live(), "the traced scene is made");
        }
        let a = r.agents.get().unwrap();
        a.upload(&ctx.queue, &scene.agents);
        ready(a, &ctx.queue);
        let frames = scene
            .hours
            .iter()
            .map(|&hour| {
                r.look.set_time_of_day(hour);
                if traced {
                    r.update(&ctx.queue, &cam);
                    let whole = (0..60).any(|_| r.rt_prepare());
                    eprintln!("car wear frames: the traced scene {} (live {})", if whole { "is whole" } else { "is not whole after 60 rounds" }, r.rt_scene().is_some_and(|s| s.live()));
                }
                // (traced) the traced scene builds over the first frames: the cars trace once it is live
                frame(ctx, &r, &cam, if traced { 6 } else { 2 }, size)
            })
            .collect();
        for e in [pollster::block_on(internal.pop()), pollster::block_on(scope.pop())].into_iter().flatten() {
            panic!("car wear frames: {e}");
        }
        frames
    })
}

pub(crate) fn module(cars: Cars) -> &'static str {
    match cars {
        Cars::Own => "cars-module",
        Cars::Mixed => "mixed-module",
        Cars::Traced => "traced-cars",
        Cars::Play => "play-look",
    }
}

/// The off frames (the switch's default) against a saved set from another build: the
/// same bytes. Without a set, the same bytes twice.
fn off_frames_match_a_saved_set(cars: Cars) {
    let _one = ONE.lock().unwrap_or_else(|e| e.into_inner());
    let ctx = gpu();
    {
        let now = draw(&ctx, cars, (320, 180), Pose::Row, &|_, _| {});
        let again = draw(&ctx, cars, (320, 180), Pose::Row, &|_, _| {});
        for (n, hour) in HOURS.iter().enumerate() {
            let name = format!("{}-{hour}h.hdr", module(cars));
            assert!(differing(&now[n].0, &again[n].0).is_empty(), "{name}: one build draws the same bytes twice");
            if let Ok(dir) = std::env::var("EO_CAR_WEAR_FRAMES_SAVE") {
                std::fs::create_dir_all(&dir).unwrap();
                std::fs::write(std::path::Path::new(&dir).join(&name), &now[n].0).unwrap();
            }
            match std::env::var("EO_CAR_WEAR_FRAMES_BEFORE") {
                Ok(dir) => {
                    let before = std::fs::read(std::path::Path::new(&dir).join(&name)).unwrap_or_else(|e| panic!("{dir}/{name}: {e}"));
                    let differ = differing(&before, &now[n].0);
                    eprintln!("car wear, {name}: {} of {} pixels differ from the saved frame", differ.len(), now[n].0.len() / 8);
                    assert!(differ.is_empty(), "{name}: the off path draws the bytes drawn before the switch");
                }
                Err(_) => eprintln!("car wear, {name}: drawn twice the same; no saved frames to compare (EO_CAR_WEAR_FRAMES_BEFORE)"),
            }
        }
    }
}

#[test]
fn car_wear_off_frames_of_the_cars_own_module() {
    off_frames_match_a_saved_set(Cars::Own);
}

#[test]
fn car_wear_off_frames_of_the_mixed_module() {
    off_frames_match_a_saved_set(Cars::Mixed);
}

#[test]
fn car_wear_off_frames_of_the_traced_cars() {
    off_frames_match_a_saved_set(Cars::Traced);
}

#[test]
fn car_wear_off_frames_of_the_play_look() {
    off_frames_match_a_saved_set(Cars::Play);
}
