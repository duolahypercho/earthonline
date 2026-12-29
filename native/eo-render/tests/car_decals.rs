//! (`--car-decals`, CM9's shader pass of Docs/CAR-MATERIALS-PLAN.md) The cars' stickers and
//! liveries in the car shader. Needs a GPU, the agent library and the sticker atlas
//! fetched (`external/car-decals/`); without the atlas the frames are skipped.
//!
//! The off path against the build before the switch: car_wear_frames.rs (its frames are
//! the switch's default). Evidence: `EO_CAR_DECALS_SAVE=<dir>` writes this file's frames as
//! PNGs, and `car_decals_evidence` the near, middle and far shots.

use super::car_split::{ONE, differing};
use super::car_wear_frames::{BODIES, Cars, Scene, draw_scene, gpu, library};
use eo_agents::GpuAgent;
use eo_agents::automotive::decals;
use glam::{Quat, Vec3};

const DAY: [f64; 1] = [13.0];

/// The scene's frames with the switch on (`all`: every sticker a body has room for) or
/// off; with it on, the atlas on the GPU before the first frame. Also why the atlas is
/// not drawn (not fetched), if not, and the stickers' GPU bytes.
fn shot(ctx: &eo_render::GpuContext, on: bool, all: bool, cars: Cars, size: (u32, u32), scene: &Scene) -> (Vec<(Vec<u8>, Vec<u8>)>, Option<String>, u64) {
    use eo_render::car_decals::{set_car_decals, set_show_all};
    set_car_decals(on);
    set_show_all(all);
    let out = std::cell::RefCell::new((None, 0));
    let frames = draw_scene(ctx, cars, size, scene, &|a, queue| {
        let t0 = std::time::Instant::now();
        let note = if on { a.car_decals_preload(queue) } else { None };
        if on {
            eprintln!("car decals: the atlas on the GPU {:.2} s after the agents", t0.elapsed().as_secs_f64());
        }
        *out.borrow_mut() = (note, a.car_decals_loaded().0);
    });
    set_car_decals(false);
    set_show_all(false);
    let (note, bytes) = out.into_inner();
    (frames, note, bytes)
}

fn save(name: &str, rgba: &[u8], (w, h): (u32, u32)) {
    let Ok(dir) = std::env::var("EO_CAR_DECALS_SAVE") else { return };
    std::fs::create_dir_all(&dir).unwrap();
    let path = std::path::Path::new(&dir).join(format!("{name}.png"));
    let mut e = png::Encoder::new(std::io::BufWriter::new(std::fs::File::create(&path).unwrap()), w, h);
    e.set_color(png::ColorType::Rgba);
    e.set_depth(png::BitDepth::Eight);
    e.write_header().unwrap().write_image_data(rgba).unwrap();
    eprintln!("car decals: wrote {}", path.display());
}

/// A car of body `id` at `pos`, turned `yaw` about up (0: its front toward +z).
fn car(id: &str, pos: Vec3, yaw: f32, color: u32) -> GpuAgent {
    let model = *library().meta.vehicle_models.get(id).unwrap_or_else(|| panic!("the library draws {id}"));
    GpuAgent { pos: pos.to_array(), model, rot: Quat::from_rotation_y(yaw).to_array(), color, scale: 1.0, ..Default::default() }
}

/// The row of car_wear_frames.rs (`Pose::Row`) by day.
fn row() -> Scene {
    let agents = BODIES
        .iter()
        .enumerate()
        .map(|(n, id)| {
            let x = (n as f32 - (BODIES.len() as f32 - 1.0) * 0.5) * 3.2;
            let z = -9.0 - (n % 2) as f32 * 5.0;
            car(id, Vec3::new(x, 0.0, z), 0.6 + n as f32, 0xff2b33a8 + n as u32 * 0x0013_2a11)
        })
        .collect();
    Scene { eye: Vec3::new(0.0, 1.6, 0.0), yaw: 0.0, pitch: -0.1, agents, hours: &DAY }
}

/// The play look's bodies find their frames (data/car-decal-frames.json) by their finest
/// mesh's bounds; those that do not carry the plate's stickers alone, said here.
#[test]
fn car_decals_bodies_find_their_frames() {
    let lib = library();
    let (texels, rows, notes) = eo_render::car_decals::table(lib).unwrap();
    let width = texels.len() / rows as usize;
    let framed: Vec<&String> = lib.meta.vehicle_models.iter().filter(|(_, m)| texels[(**m as usize + 1) * width][0] != 0).map(|(id, _)| id).collect();
    eprintln!("car decals: {} of {} bodies have slots: {framed:?}", framed.len(), lib.meta.vehicle_models.len());
    for n in &notes {
        eprintln!("car decals: {n}");
    }
    for id in ["sedan", "deliveryVan", "compactSuv", "patrolSuv"] {
        assert!(framed.iter().any(|f| f.as_str() == id), "{id} has its frames");
    }
    let model = |id: &str| *lib.meta.vehicle_models.get(id).unwrap_or_else(|| panic!("the library draws {id}"));
    let row = |id: &str| (model(id) as usize + 1) * width;
    let f = |at: usize| -> [f32; 4] { std::array::from_fn(|k| f32::from_bits(texels[at][k])) };
    let frames = decals::frames().unwrap();
    // The taxi's words keep their frame's centre on the quarter and condense along it,
    // instead of sliding off the panel to reach the body's end.
    let taxi = frame_body(&frames, "/fleet-v3/taxi-lod0.glb");
    let words = &taxi.frames["rear_quarter_left"];
    let at = row("taxi") + 1 + 4 * 9;
    let t0 = f(at);
    let t1 = f(at + 1);
    assert_eq!((t0[0].to_bits(), t0[1].to_bits(), t0[2].to_bits()), (words.origin[0].to_bits(), words.origin[1].to_bits(), words.origin[2].to_bits()));
    assert!(texels[at][3] & 8 != 0, "the taxi words are condensed");
    let across = Vec3::new(t1[0], t1[1], t1[2]);
    assert!(across.length() > 1.5, "condensed along the panel: {}", across.length());
    assert!((across.normalize() - Vec3::from(words.across).normalize()).length() < 1e-5);
    // A straight side livery's frame is untouched.
    let van = frame_body(&frames, "/studio-cars/deliveryVan-lod0.glb");
    let side = &van.frames["side_left"];
    let at = row("deliveryVan") + 1 + 4 * 18;
    let t0 = f(at);
    let t1 = f(at + 1);
    assert_eq!((t0[0].to_bits(), t0[1].to_bits(), t0[2].to_bits()), (side.origin[0].to_bits(), side.origin[1].to_bits(), side.origin[2].to_bits()));
    assert_eq!(texels[at][3] & 8, 0, "the straight frame is not condensed");
    assert!((Vec3::new(t1[0], t1[1], t1[2]).length() - 1.0).abs() < 2e-3);
    // The parcel brands' lettering (2.41 m of its 2.5 m art) is as long on the van's sides as on
    // real parcel vans in street photos: 36 to 49 % of the van.
    let long = van.bounds[1][2] - van.bounds[0][2];
    for slot in [20, 21] {
        let share = 2.41 * f(row("deliveryVan") + 1 + 4 * slot + 3)[3] / long;
        assert!((0.36..=0.49).contains(&share), "slot {slot}: the brand's lettering is {:.0} % of the van", 100.0 * share);
    }
    // Rear-window permits: the newly found rear panes, and bumper permits on the bodies
    // with no rear pane (vans, box truck, the mid-engine coupe).
    assert!(texels[row("patrolSedan")][0] & 1 != 0, "patrolSedan rear window permit");
    assert!(texels[row("deliveryVan")][0] & 2 != 0, "deliveryVan bumper permit");
    assert!(texels[row("boxTruck")][0] & 2 != 0, "boxTruck bumper permit");
    assert!(texels[row("exoticCoupe")][0] & 2 != 0, "exoticCoupe bumper permit");
    for (id, m) in &lib.meta.vehicle_models {
        if texels[(*m as usize + 1) * width][0] != 0 {
            assert!(texels[(*m as usize + 1) * width][0] & 3 != 0, "{id}: a framed body offers a permit place");
        }
    }
}

/// The frames of the body whose finest GLB URL ends in `stem`.
fn frame_body<'a>(frames: &'a decals::Frames, stem: &str) -> &'a decals::BodyFrames {
    frames.bodies.iter().find(|(url, _)| url.ends_with(stem)).unwrap_or_else(|| panic!("frames for {stem}")).1
}

/// The stickers drawn on the row through one path: some pixels move, only on the cars,
/// and the atlas is on the GPU.
fn reach(cars: Cars, name: &str) {
    let _one = ONE.lock().unwrap_or_else(|e| e.into_inner());
    let ctx = gpu();
    let limits = ctx.device.limits();
    eprintln!("car decals: the device's sampled textures a stage: {}, samplers {}", limits.max_sampled_textures_per_shader_stage, limits.max_samplers_per_shader_stage);
    let size = (640, 360);
    let (on, note, bytes) = shot(&ctx, true, true, cars, size, &row());
    if let Some(note) = note {
        eprintln!("car decals: skipped: {note}");
        return;
    }
    let (off, _, off_bytes) = shot(&ctx, false, false, cars, size, &row());
    assert_eq!(off_bytes, 0, "off: nothing on the GPU but the stand-ins");
    let moved = differing(&off[0].0, &on[0].0);
    eprintln!("car decals, {name}: {} of {} pixels moved; {:.1} MB on the GPU", moved.len(), size.0 * size.1, bytes as f64 / 1e6);
    assert!(!moved.is_empty(), "{name}: the stickers reach the frame");
    save(&format!("{name}-row-on"), &on[0].1, size);
    save(&format!("{name}-row-off"), &off[0].1, size);
}

#[test]
fn car_decals_reach_the_cars_own_module() {
    reach(Cars::Own, "cars-module");
}

#[test]
fn car_decals_reach_the_mixed_module() {
    reach(Cars::Mixed, "mixed-module");
}

#[test]
fn car_decals_reach_the_traced_cars() {
    reach(Cars::Traced, "traced-cars");
}

#[test]
fn car_decals_reach_the_play_look() {
    reach(Cars::Play, "play-look");
}

/// Where a frame of body `id` lies in the world for a car at `pos` turned `yaw`.
fn at(id: &str, frame: &str, pos: Vec3, yaw: f32) -> Vec3 {
    let frames = decals::frames().unwrap();
    let body = ["fleet-v4", "fleet-v3"]
        .iter()
        .find_map(|set| frames.bodies.get(&format!("/assets/vehicles/{set}/{id}-lod0.glb")))
        .unwrap_or_else(|| panic!("{id} has frames"));
    let f = body.frames.get(frame).unwrap_or_else(|| panic!("{id} has a {frame} frame"));
    pos + Quat::from_rotation_y(yaw) * Vec3::from(f.origin)
}

/// A camera `d` m from `target` along `dir`, looking at it.
fn looking(target: Vec3, dir: Vec3, d: f32, agents: Vec<GpuAgent>) -> Scene {
    let eye = target + dir.normalize() * d;
    let f = (target - eye).normalize();
    Scene { eye, yaw: f.x.atan2(-f.z), pitch: f.y.asin(), agents, hours: &DAY }
}

/// (car/livery/parcel-brands) The paint picks the brand: a blue, a brown and a white van in a
/// row each carry their lettering on both sides and on the left rear door.
#[test]
fn car_decals_parcel_brands_follow_the_paint() {
    let _one = ONE.lock().unwrap_or_else(|e| e.into_inner());
    let ctx = gpu();
    let size = (1440, 810);
    let pi = std::f32::consts::PI;
    // jungle sloth, Whoops, Fed Up: the commercial list's blue, brown and white (red in the low byte)
    let paints = [0xff68_4a2f, 0xff37_465a, 0xffe6_eae9];
    let row = |step: Vec3, yaw: f32| -> Vec<GpuAgent> { paints.iter().enumerate().map(|(k, c)| car("deliveryVan", step * (k as f32 - 1.0), yaw, *c)).collect() };
    let mid = Vec3::new(0.0, 1.3, 0.0);
    let views = [
        ("left", looking(mid, Vec3::new(1.0, 0.06, 0.0), 13.0, row(Vec3::Z * -6.2, 0.0))),
        ("right", looking(mid, Vec3::new(1.0, 0.06, 0.0), 13.0, row(Vec3::Z * -6.2, pi))),
        ("rear", looking(mid, Vec3::new(0.0, 0.06, 1.0), 9.0, row(Vec3::X * 3.4, pi))),
    ];
    for (name, scene) in &views {
        let (on, note, _) = shot(&ctx, true, true, Cars::Play, size, scene);
        if let Some(note) = note {
            eprintln!("car decals: skipped: {note}");
            return;
        }
        let (off, _, _) = shot(&ctx, false, false, Cars::Play, size, scene);
        save(&format!("brands-{name}-on"), &on[0].1, size);
        save(&format!("brands-{name}-off"), &off[0].1, size);
        // one van a third of the frame
        let mut moved = [0u32; 3];
        for (i, (a, b)) in off[0].1.chunks_exact(4).zip(on[0].1.chunks_exact(4)).enumerate() {
            let d = a.iter().zip(b).map(|(x, y)| x.abs_diff(*y)).max().unwrap();
            moved[(i as u32 % size.0 * 3 / size.0) as usize] += u32::from(d > 24);
        }
        eprintln!("car decals, brands {name}: pixels clearly changed on each van {moved:?}");
        assert!(moved.iter().all(|&n| n > 300), "{name}: every van carries its brand: {moved:?}");
    }
}

/// (evidence, `EO_CAR_DECALS_SAVE=<dir>`) Every sticker at 1, 5 and 15 m in the play look's
/// path, by day, with its off frame: the sedan's rear (plate stickers, a permit on the rear
/// window, a bumper sticker, clean-air decals), its windscreen from the front (toll tag and
/// reminder, inside the glass), the delivery van's side (a trade livery), and a taxi's
/// side where the library draws one.
#[test]
fn car_decals_evidence() {
    if std::env::var("EO_CAR_DECALS_SAVE").is_err() {
        eprintln!("car decals: evidence only with EO_CAR_DECALS_SAVE");
        return;
    }
    let _one = ONE.lock().unwrap_or_else(|e| e.into_inner());
    let ctx = gpu();
    let size = (960, 540);
    let pi = std::f32::consts::PI;
    let silver = 0xff9c9a96;
    let mut shots: Vec<(String, Scene)> = vec![];
    for d in [1.0, 5.0, 15.0] {
        // the sedan going away from the camera: its rear toward +z, its left toward -x
        let (p, yaw) = (Vec3::new(0.0, 0.0, -3.0), pi);
        let plate = at("sedan", "rear_plate", p, yaw);
        let bumper = at("sedan", "rear_bumper_left", p, yaw);
        let target = if d < 2.0 { plate.lerp(bumper, 0.5) } else { at("sedan", "rear_window_left", p, yaw).lerp(plate, 0.5) };
        shots.push((format!("sedan-rear-{d}m"), looking(target, Vec3::new(-0.35, 0.3, 1.0), d, vec![car("sedan", p, yaw, silver)])));
        // its front toward +z: the windscreen's stickers seen through the glass
        let (p, yaw) = (Vec3::new(0.0, 0.0, -3.0), 0.0);
        let top = at("sedan", "windscreen_top", p, yaw);
        shots.push((format!("sedan-windscreen-{d}m"), looking(top, Vec3::new(0.15, 0.35, 1.0), d, vec![car("sedan", p, yaw, silver)])));
        // the van's left side toward +x
        let (p, yaw) = (Vec3::new(-2.0, 0.0, -3.0), 0.0);
        let side = at("deliveryVan", "side_left", p, yaw);
        shots.push((format!("van-side-{d}m"), looking(side, Vec3::new(1.0, 0.15, 0.25), d, vec![car("deliveryVan", p, yaw, 0xffe6e6e2)])));
        if library().meta.vehicle_models.contains_key("taxi") {
            let door = at("taxi", "door_left", p, yaw);
            shots.push((format!("taxi-side-{d}m"), looking(door, Vec3::new(1.0, 0.15, 0.1), d, vec![car("taxi", p, yaw, 0xff2fc8f0)])));
        }
    }
    for (name, scene) in &shots {
        let (on, note, _) = shot(&ctx, true, true, Cars::Play, size, scene);
        if let Some(note) = note {
            eprintln!("car decals: skipped: {note}");
            return;
        }
        let (off, _, _) = shot(&ctx, false, false, Cars::Play, size, scene);
        eprintln!("car decals, {name}: {} pixels moved", differing(&off[0].0, &on[0].0).len());
        save(&format!("{name}-on"), &on[0].1, size);
        save(&format!("{name}-off"), &off[0].1, size);
    }
}
