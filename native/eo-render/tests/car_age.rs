//! (`--car-wear`, CM3's shader stage of Docs/CAR-MATERIALS-PLAN.md section 6.5) Each car's
//! age and dirt in the car shader. Needs a GPU, the agent library and the imperfection
//! textures fetched (`build_wear.py --fetch`); without them the layer draws each tell's mean.
//!
//! The off path: car_wear_frames.rs (the switch's default draws the bytes of before); the
//! layer reaching the frame: car_wear.rs `car_wear_age_reaches_*`. Evidence:
//! `EO_CAR_AGE_SAVE=<dir>` writes `car_age_evidence`'s frames as PNGs.

use super::car_split::{ONE, differing};
use super::car_wear_frames::{Cars, Scene, draw_scene, gpu, library};
use eo_agents::GpuAgent;
use eo_agents::automotive::wear::{CarState, PaintClass, RainCalendar, Wear, WearData};
use glam::{Quat, Vec3};

const DAY: [f64; 1] = [13.0];

/// The scene's frames: `wear` the switch, `age` CM3's layer with it (off: CM8's masks alone).
fn shot(ctx: &eo_render::GpuContext, wear: bool, age: bool, size: (u32, u32), scene: &Scene) -> Vec<(Vec<u8>, Vec<u8>)> {
    eo_render::car_wear::set_car_wear(wear);
    eo_render::car_age::set_layer(age);
    let frames = draw_scene(ctx, Cars::Play, size, scene, &|a, queue| {
        if wear {
            let failed = a.car_wear_preload(queue);
            assert!(failed.is_empty(), "the masks load: {failed:?}");
            if let Some(note) = a.car_age_preload(queue) {
                eprintln!("car age: {note}");
            }
        }
    });
    eo_render::car_wear::set_car_wear(false);
    eo_render::car_age::set_layer(true);
    frames
}

fn save(name: &str, rgba: &[u8], (w, h): (u32, u32)) {
    let Ok(dir) = std::env::var("EO_CAR_AGE_SAVE") else { return };
    std::fs::create_dir_all(&dir).unwrap();
    let path = std::path::Path::new(&dir).join(format!("{name}.png"));
    let mut e = png::Encoder::new(std::io::BufWriter::new(std::fs::File::create(&path).unwrap()), w, h);
    e.set_color(png::ColorType::Rgba);
    e.set_depth(png::BitDepth::Eight);
    e.write_header().unwrap().write_image_data(rgba).unwrap();
    eprintln!("car age: wrote {}", path.display());
}

/// A car of body `id` at `pos`, turned `yaw` about up (0: its front toward +z).
fn car(id: &str, pos: Vec3, yaw: f32, color: u32) -> GpuAgent {
    let model = *library().meta.vehicle_models.get(id).unwrap_or_else(|| panic!("the library draws {id}"));
    GpuAgent { pos: pos.to_array(), model, rot: Quat::from_rotation_y(yaw).to_array(), color, scale: 1.0, ..Default::default() }
}

/// A camera `d` m from `target` along `dir`, looking at it.
fn looking(target: Vec3, dir: Vec3, d: f32, agents: Vec<GpuAgent>) -> Scene {
    let eye = target + dir.normalize() * d;
    let f = (target - eye).normalize();
    Scene { eye, yaw: f.x.atan2(-f.z), pitch: f.y.asin(), agents, hours: &DAY }
}

/// A maroon (sRGB about 90, 26, 35; the look target's colour) whose key holds an old,
/// long-unwashed car (`old`) or a young, recently washed one: the paint code's low bits
/// varied by a step or two of red, which the eye does not see.
fn maroon(model: u32, old: bool, d: &WearData) -> (u32, CarState, Wear) {
    let day = eo_render::car_age::game_day(d);
    let rain = RainCalendar::new(day, d);
    let score = |s: &CarState, w: &Wear| f64::from(w.dust_side + w.film + w.clearcoat) + f64::from(s.age_years) / 20.0;
    (0..24u32)
        .map(|r| {
            let color = 0xff23_1a00 | (0x50 + r);
            let s = CarState::from_id(eo_render::car_age::key(color, model), d);
            let w = Wear::of(&s.inputs(day, &rain, 0.0, PaintClass::Dark), d);
            (color, s, w)
        })
        .max_by(|a, b| {
            let (x, y) = (score(&a.1, &a.2), score(&b.1, &b.2));
            if old { x.total_cmp(&y) } else { y.total_cmp(&x) }
        })
        .unwrap()
}

/// (evidence, `EO_CAR_AGE_SAVE=<dir>`) An old maroon sedan at 5, 15 and 40 m from the
/// front-right quarter, by day in the play look's path: the switch off, CM8's masks alone,
/// and the masks with this layer; then an old and a young one side by side at 15 m.
#[test]
fn car_age_evidence() {
    if std::env::var("EO_CAR_AGE_SAVE").is_err() {
        eprintln!("car age: evidence only with EO_CAR_AGE_SAVE");
        return;
    }
    let _one = ONE.lock().unwrap_or_else(|e| e.into_inner());
    let ctx = gpu();
    if !ctx.device.features().contains(eo_render::car_wear::FEATURES) {
        return;
    }
    let d = WearData::compiled().unwrap();
    let model = *library().meta.vehicle_models.get("sedan").unwrap();
    let (old, s, w) = maroon(model, true, &d);
    let (young, ys, yw) = maroon(model, false, &d);
    let day = eo_render::car_age::game_day(&d);
    for (what, color, s, w) in [("old", old, &s, &w), ("young", young, &ys, &yw)] {
        eprintln!(
            "car age, {what}: colour {color:08x}, key {}, model year {}, {:.1} years, {:.0} days since the wash; {w:?}",
            eo_render::car_age::key(color, model),
            s.model_year,
            s.age_years,
            s.days_since_wash(day),
        );
    }
    let size = (960, 540);
    let p = Vec3::new(0.0, 0.0, -3.0);
    let target = p + Vec3::new(0.0, 0.7, 0.0);
    let dir = Vec3::new(0.8, 0.35, 1.0);
    if let Ok(v) = std::env::var("EO_CAR_AGE_VIEW") {
        // the layer's channels on the old car at 5 m (car_age.rs `set_view`)
        eo_render::car_age::set_view(v.parse().unwrap());
        let on = shot(&ctx, true, true, size, &looking(target, dir, 5.0, vec![car("sedan", p, 0.0, old)]));
        eo_render::car_age::set_view(0);
        save(&format!("old-5m-view{v}"), &on[0].1, size);
        return;
    }
    let mut shots: Vec<(String, Scene)> = [5.0, 15.0, 40.0].iter().map(|&m| (format!("old-{m}m"), looking(target, dir, m, vec![car("sedan", p, 0.0, old)]))).collect();
    let pair = vec![car("sedan", p + Vec3::new(-1.3, 0.0, 0.0), 0.0, old), car("sedan", p + Vec3::new(1.3, 0.0, 0.0), 0.0, young)];
    shots.push(("pair-old-left-15m".into(), looking(target, Vec3::new(0.25, 0.3, 1.0), 15.0, pair)));
    for (name, scene) in &shots {
        let off = shot(&ctx, false, false, size, scene);
        let masks = shot(&ctx, true, false, size, scene);
        let on = shot(&ctx, true, true, size, scene);
        let moved = differing(&masks[0].0, &on[0].0);
        let lighter = moved.iter().filter(|(_, _, a, b, _)| b[0] + b[1] + b[2] > a[0] + a[1] + a[2]).count();
        eprintln!("car age, {name}: the layer moves {} pixels ({lighter} lighter) past the masks alone; the masks {} past off", moved.len(), differing(&off[0].0, &masks[0].0).len());
        save(&format!("{name}-off"), &off[0].1, size);
        save(&format!("{name}-masks"), &masks[0].1, size);
        save(&format!("{name}-on"), &on[0].1, size);
    }
}
