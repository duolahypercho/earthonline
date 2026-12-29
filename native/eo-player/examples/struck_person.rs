//! A person struck by a car, drawn from the side as a strip of pictures (`--struck-joints`).
//!
//!   cargo run --release -p eo-player --example struck_person -- OUT_FOLDER [name]
//!
//! Writes one SVG per scene (all, or those whose name contains the word) and prints how far, how
//! high and how fast the person went.
use eo_player::people_contact::{WalkerTarget, WalkingBodies};
use eo_player::people_joints::{Figure, JointedPose, PARTS};
use eo_player::vehicle::{Cabin, VehicleConfig, VehicleModel};
use eo_player::{BuildingSet, CollisionWorld, GroundProvider, Player, StepInput};
use glam::{DVec3, Vec3};
use rapier3d::prelude::Vector;
use std::fmt::Write;
use std::sync::Arc;

struct Flat;
impl GroundProvider for Flat {
    fn ground_y(&self, _: f64, _: f64) -> f64 {
        0.0
    }
}

struct Scene {
    name: &'static str,
    kmh: f32,
    model: VehicleModel,
    /// Which way the person faces, rad: the car comes along +z.
    heading: f32,
    off_middle: f32,
    /// The driver brakes hard once they are struck, or keeps this much throttle.
    throttle: Option<f64>,
    kerb: bool,
}

const FRAME_S: [f32; 16] = [0.0, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.7, 0.9, 1.2, 1.6, 2.2, 3.0, 4.0, 5.0];
const PX: f32 = 62.0;
const PANEL: [f32; 2] = [3.6, 2.7];

/// (The physics has a glam of its own.)
fn seen(p: Vector) -> Vec3 {
    p.to_array().into()
}

fn main() -> anyhow::Result<()> {
    let mut args = std::env::args().skip(1);
    let out = std::path::PathBuf::from(args.next().unwrap_or_else(|| ".".into()));
    let word = args.next().unwrap_or_default();
    std::fs::create_dir_all(&out)?;
    let front = std::f32::consts::PI;
    let scene = |name, kmh, heading| Scene { name, kmh, model: VehicleModel::Sedan, heading, off_middle: 0.0, throttle: None, kerb: false };
    let scenes = [
        scene("sedan-20-front", 20.0, front),
        scene("sedan-30-front", 30.0, front),
        scene("sedan-40-front", 40.0, front),
        scene("sedan-50-front", 50.0, front),
        scene("sedan-60-front", 60.0, front),
        scene("sedan-20-side", 20.0, 0.5 * front),
        scene("sedan-40-side", 40.0, 0.5 * front),
        scene("sedan-60-side", 60.0, 0.5 * front),
        scene("sedan-40-behind", 40.0, 0.0),
        Scene { off_middle: 0.6, ..scene("sedan-40-corner", 40.0, 0.5 * front) },
        Scene { kerb: true, ..scene("sedan-40-kerb", 40.0, 0.5 * front) },
        Scene { model: VehicleModel::DeliveryVan, ..scene("van-40-side", 40.0, 0.5 * front) },
        Scene { throttle: Some(0.3), ..scene("sedan-20-drives-on", 20.0, 0.5 * front) },
    ];
    for s in scenes.iter().filter(|s| s.name.contains(&word)) {
        run(s, &out)?;
    }
    Ok(())
}

fn run(scene: &Scene, out: &std::path::Path) -> anyhow::Result<()> {
    let mut world = CollisionWorld::new(Arc::new(Flat), Arc::new(BuildingSet::empty()), 1);
    world.load_blocking(DVec3::ZERO, 90.0);
    world.walking_bodies.joints = Some(true);
    let mut player = Player::new(DVec3::new(-5.0, 0.0, 0.0), 0.0);
    let config = VehicleConfig { model: scene.model, ..Default::default() };
    let car = player.spawn_vehicle_with_config(&mut world, config, DVec3::ZERO, 0.0);
    player.enter_vehicle(car);
    let van = scene.model == VehicleModel::DeliveryVan;
    if !van {
        // The fleet's sedan as eo-agents measures it on its body.
        player.vehicles[car].fit_cabin(&mut world, Cabin { foot_y: 1.0, roof_y: 1.44, foot: [-2.1, 0.95, 0.815], roof: [-1.0, 0.44, 0.625], nose_y: 0.72 });
    }
    if scene.kerb {
        use rapier3d::prelude::*;
        let kerb = ColliderBuilder::cuboid(8.0, 0.15, 10.0).translation(Vector::new(0.0, 0.0, 18.5));
        let on = InteractionGroups::new(eo_player::world::layer::STREET, Group::ALL, InteractionTestMode::And);
        world.physics.insert_collider(kerb.friction(0.85).collision_groups(on), None);
    }
    for _ in 0..60 {
        player.fixed_step(&mut world, &StepInput::default());
    }
    let body = player.vehicles[car].body;
    world.physics.bodies[body].set_linvel(Vector::Z * scene.kmh / 3.6, true);
    let at = [scene.off_middle, 0.0, 6.0];
    let target = WalkerTarget { id: 7, model: 1, feet: at, drawn: at, scale: 1.0, heading: scene.heading, phase: 0.0, stride_m: 1.2, speed: 0.0 };
    let figure = Figure::of_height(1.78);
    let (mut shots, mut struck_at) = (Vec::new(), None);
    let (mut top, mut far, mut fastest, mut up_after) = (0.0f32, 0.0f32, 0.0f32, None);
    let mut last: Option<JointedPose> = None;
    let mut cost = [vec![], vec![]];
    for step in 0..60 * 14 {
        let (brake, throttle) = match scene.throttle {
            _ if struck_at.is_none() => (0.0, 0.0),
            Some(throttle) => (0.0, throttle),
            None => (1.0, 0.0),
        };
        WalkingBodies::sync(&mut world, [target]);
        let from = std::time::Instant::now();
        player.fixed_step(&mut world, &StepInput { brake, throttle, ..Default::default() });
        let ms = from.elapsed().as_secs_f32() * 1000.0;
        let pose = world.walking_bodies.jointed(&world.physics).next().map(|(_, p)| p);
        let car_at = (player.vehicles[car].datum(&world).as_vec3(), player.vehicles[car].pose(&world).1.as_quat());
        cost[usize::from(pose.is_some_and(|p| p.resumed == 0.0))].push(ms);
        if let Some(pose) = pose {
            let since = step - *struck_at.get_or_insert(step);
            let places = figure.places(&pose.stance);
            top = top.max(places[0].y);
            far = far.max(places[0].z - 6.0);
            if let Some(last) = last {
                let before = figure.places(&last.stance);
                fastest = (0..PARTS).fold(fastest, |f, k| f.max((places[k] - before[k]).length() * 60.0));
            }
            shots.push((since as f32 / 60.0, pose, car_at));
        } else if let (Some(at), None) = (struck_at, up_after) {
            up_after = Some((step - at) as f32 / 60.0);
        }
        last = pose;
    }
    let [without, with] = cost.map(|mut c| {
        c.sort_by(f32::total_cmp);
        c.get(c.len() / 2).copied().unwrap_or_default()
    });
    println!("{}: pelvis up to {top:.2} m, {far:.1} m along, fastest joint {fastest:.1} m/s, walking again after {} s, a step takes {with:.3} ms with them down and {without:.3} ms without", scene.name, up_after.map_or("never".into(), |s| format!("{s:.1}")));
    let end = shots.last().map_or(0.0, |s| s.0);
    let times = FRAME_S.into_iter().chain((1..=8).map(|k| end - 0.35 * (8 - k) as f32).filter(|t| *t > 5.0));
    let mut svg = String::new();
    let columns = 8usize;
    let mut count = 0usize;
    for t in times {
        let Some((at, pose, (car_at, car_turn))) = shots.iter().min_by(|a, b| (a.0 - t).abs().total_cmp(&(b.0 - t).abs())) else { continue };
        let (w, h) = (PANEL[0] * PX, PANEL[1] * PX);
        let (x0, y0) = ((count % columns) as f32 * (w + 4.0), (count / columns) as f32 * (h + 4.0));
        count += 1;
        let places = figure.places(&pose.stance);
        let middle = places[0].z;
        let px = |p: Vec3| [x0 + (p.z - middle + 0.5 * PANEL[0]) * PX, y0 + (PANEL[1] - 0.35 - p.y) * PX];
        write!(svg, "<clipPath id='c{count}'><rect x='{x0}' y='{y0}' width='{w}' height='{h}'/></clipPath><g clip-path='url(#c{count})'><rect x='{x0}' y='{y0}' width='{w}' height='{h}' fill='#eef1f4'/>")?;
        let ground = px(Vec3::new(0.0, 0.0, middle));
        write!(svg, "<rect x='{x0}' y='{}' width='{w}' height='99' fill='#b9b4aa'/>", ground[1])?;
        if scene.kerb {
            let a = px(Vec3::new(0.0, 0.15, 8.5));
            write!(svg, "<rect x='{}' y='{}' width='1200' height='99' fill='#9c978e'/>", a[0], a[1])?;
        }
        let spec = &player.vehicles[car].spec;
        let half = spec.length as f32 * 0.5;
        let sill = spec.sill_y as f32;
        let outline: Vec<Vec3> = if van {
            [(half, sill), (half, spec.height as f32), (-half, spec.height as f32), (-half, sill)].map(|(z, y)| Vec3::new(0.0, y, z)).to_vec()
        } else {
            [(half, sill), (half, 0.72), (0.95, 1.0), (0.44, 1.44), (-1.0, 1.44), (-2.1, 1.0), (-half, 0.9), (-half, sill)].map(|(z, y)| Vec3::new(0.0, y, z)).to_vec()
        };
        let points: Vec<String> = outline.iter().map(|p| px(*car_at + *car_turn * *p)).map(|[x, y]| format!("{x:.1},{y:.1}")).collect();
        write!(svg, "<polygon points='{}' fill='#7c93ad' fill-opacity='.55' stroke='#33475e'/>", points.join(" "))?;
        let mut order: Vec<usize> = (0..PARTS).collect();
        order.sort_by(|a, b| places[*a].x.total_cmp(&places[*b].x));
        for part in order {
            let (a, b, r) = figure.capsule(part);
            let turn = pose.stance.turns[part];
            let (a, b) = (px(seen(places[part] + turn * a)), px(seen(places[part] + turn * b)));
            let colour = ["#3b4a6b", "#8a3d2f", "#d9a67c", "#c9684f", "#d9a67c", "#a34a35", "#c08e66", "#4a5d86", "#5a6f9d", "#222222", "#36466a", "#44557b", "#222222"][part];
            write!(svg, "<line x1='{:.1}' y1='{:.1}' x2='{:.1}' y2='{:.1}' stroke='{colour}' stroke-width='{:.1}' stroke-linecap='round'/>", a[0], a[1], b[0] + 0.01, b[1], 2.0 * r * PX)?;
        }
        write!(svg, "<text x='{}' y='{}' font-family='Helvetica' font-size='13'>{at:.2} s  {:.1} m</text></g>", x0 + 6.0, y0 + 16.0, middle - 6.0)?;
    }
    let size = [columns as f32 * (PANEL[0] * PX + 4.0), count.div_ceil(columns) as f32 * (PANEL[1] * PX + 4.0)];
    let svg = format!("<svg xmlns='http://www.w3.org/2000/svg' width='{0}' height='{1}' viewBox='0 0 {0} {1}'>{svg}</svg>", size[0], size[1]);
    std::fs::write(out.join(format!("{}.svg", scene.name)), svg)?;
    Ok(())
}
