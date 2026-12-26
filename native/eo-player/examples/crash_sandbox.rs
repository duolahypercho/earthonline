//! A crash with nothing round it: flat ground, one car and what it hits, through the game's own
//! step (`Player::fixed_step`). No graphics card, no city.
//!
//!   cargo run --release -p eo-player --example crash_sandbox -- SCENES.json OUT.js [--watch]
//!
//! SCENES.json is `{"set": {"vehicle/sedan": {"curb_lb": 3300}}, "scenes": [{"name": "wall 40", "hit": "wall", "kmh": 40}]}`.
//! `set` edits the cars' settings (data/vehicles.json) for this run. A scene: `hit` (wall, house,
//! pole, kerb, car, side, rear, person, none; a house is a wall of triangles, as the city's are), `kmh`, and as wanted `off` (m to the left), `turned`
//! (degrees: the thing hit), `brake`, `throttle`, `steer`, `after` (the pedals only count after
//! the hit), `thick` (m: a wall's), `behind` (m: a wall behind the person; `mesh`: of triangles),
//! `other_kmh` (the other car's), `seconds`, `nose` (m: how high the bonnet's front edge is), `wait` (s at rest first: the same hit at
//! another moment folds another way), `repeat` (times: the scene runs as often and prints each step's
//! least time, before, at and after the hit; it is the same crash each time, so the least is the step's own work).
//! OUT.js gets the way of every body and what is measured, for crash_sandbox.html beside it.
//! `--watch` runs again whenever SCENES.json is saved: a setting shows at once, nothing is compiled.
use eo_data::material_record::Value as Set;
use eo_player::crash_marks::folded_offsets;
use eo_player::damage::DamageMode;
use eo_player::people_contact::{WalkerTarget, WalkingBodies};
use eo_player::vehicle::{Cabin, VehicleConfig, VehicleModel, settings};
use eo_player::world::layer;
use eo_player::{BuildingSet, CollisionWorld, GroundProvider, Player, StepInput};
use glam::{DQuat, DVec3};
use rapier3d::prelude::*;
use serde_json::{Value, json};
use std::sync::Arc;
use std::time::Instant;

struct Flat;

impl GroundProvider for Flat {
    fn ground_y(&self, _: f64, _: f64) -> f64 {
        0.0
    }
}

/// The fleet's sedan, m from its road datum: its body, and its cabin and bonnet as measured
/// (eo-agents cabin.rs).
const BODY: [[f32; 3]; 2] = [[-0.92, 0.2, -2.42], [0.92, 1.45, 2.43]];
const CABIN: Cabin = Cabin { foot_y: 1.0, roof_y: 1.44, foot: [-2.1, 0.95, 0.815], roof: [-1.0, 0.44, 0.625], nose_y: 0.72 };
/// From the car's nose to what it hits.
const GAP_M: f64 = 3.0;
const HZ: f64 = 60.0;

fn wall_groups() -> InteractionGroups {
    InteractionGroups::new(layer::WORLD, Group::ALL, InteractionTestMode::And)
}

fn run(scene: &Value) -> Value {
    let number = |k: &str, or: f64| scene.get(k).and_then(Value::as_f64).unwrap_or(or);
    let hit = scene["hit"].as_str().unwrap_or("wall");
    let (kmh, off, turned) = (number("kmh", 40.0), number("off", 0.0), number("turned", 0.0).to_radians());
    let mut world = CollisionWorld::new(Arc::new(Flat), Arc::new(BuildingSet::empty()), 1);
    world.load_blocking(DVec3::ZERO, 90.0);
    world.damage.set_mode(DamageMode::Record);
    let mut player = Player::new(DVec3::new(-6.0, 0.0, 0.0), 0.0);
    let sedan = VehicleConfig { model: VehicleModel::Sedan, ..Default::default() };
    let nose = f64::from(BODY[1][2]);
    let face = nose + GAP_M;
    let place = |player: &mut Player, world: &mut CollisionWorld, at: DVec3, yaw: f64| {
        let i = player.spawn_vehicle_with_config(world, sedan, at, yaw);
        let car = &mut player.vehicles[i];
        assert!(car.fit_chassis_bounds(world, BODY[0].into(), BODY[1].into()));
        let cabin = Cabin { nose_y: number("nose", f64::from(CABIN.nose_y)) as f32, ..CABIN };
        assert!(car.fit_cabin(world, cabin), "the cabin fits the sedan");
        i
    };
    place(&mut player, &mut world, DVec3::ZERO, 0.0);
    let mut solid = None;
    // A wall, solid or of triangles, its near face at `z` on the car's line.
    let wall = |world: &mut CollisionWorld, mesh: bool, half: [f64; 3], pose: Pose| {
        let half = half.map(|v| v as f32);
        let shape = if mesh {
            let (points, faces) = Cuboid::new(Vector::from_array(half)).to_trimesh();
            ColliderBuilder::trimesh(points, faces).expect("a box has faces")
        } else {
            ColliderBuilder::cuboid(half[0], half[1], half[2])
        };
        world.physics.insert_collider(shape.position(pose).friction(0.6).collision_groups(wall_groups()), None);
    };
    match hit {
        "wall" | "house" | "pole" | "kerb" => {
            let (shape, half) = match hit {
                "house" => (None, [6.0, 1.5, number("thick", 6.0) / 2.0]),
                "wall" => (None, [6.0, 1.5, number("thick", 1.0) / 2.0]),
                "pole" => (Some(ColliderBuilder::cylinder(3.0, 0.15)), [0.15, 3.0, 0.15]),
                _ => (None, [6.0, 0.075, 3.0]),
            };
            // Its face crosses the car's line at `face`, or as far on as its near side needs.
            let on = if hit == "pole" { 0.0 } else { 0.92 * turned.tan().abs() };
            let deep = half[2];
            let at = [off + deep * turned.sin(), half[1], face + on + deep * turned.cos()];
            let pose = Pose::from_parts(Vector::from_array(at.map(|v| v as f32)), Rotation::from_rotation_y(turned as f32));
            match shape {
                Some(shape) => { world.physics.insert_collider(shape.position(pose).friction(0.6).collision_groups(wall_groups()), None); }
                None => wall(&mut world, hit == "house", half, pose),
            }
            solid = Some(json!({"half": half, "at": at, "turned": turned, "round": hit == "pole"}));
        }
        "car" => { place(&mut player, &mut world, DVec3::new(off, 0.0, face + nose), std::f64::consts::PI + turned); }
        "side" => { place(&mut player, &mut world, DVec3::new(0.0, 0.0, face + 0.92 ), std::f64::consts::FRAC_PI_2 + turned); }
        "person" if scene.get("behind").is_some() => {
            // The person has a thin wall `behind` them, of triangles with `mesh`.
            let (deep, z) = (number("thick", 0.1) / 2.0, face + number("behind", 2.0));
            wall(&mut world, scene["mesh"].as_bool().unwrap_or(false), [6.0, 1.5, deep], Pose::from_translation(Vector::new(0.0, 1.5, (z + deep) as f32)));
            solid = Some(json!({"half": [6.0, 1.5, deep], "at": [0.0, 1.5, z + deep], "turned": 0.0, "round": false}));
        }
        "rear" => { place(&mut player, &mut world, DVec3::new(off, 0.0, face - f64::from(BODY[0][2])), turned); }
        _ => {}
    }
    player.enter_vehicle(0);
    for _ in 0..90 + (number("wait", 0.0) * HZ) as usize {
        player.fixed_step(&mut world, &StepInput::default());
    }
    let go = |world: &mut CollisionWorld, body: RigidBodyHandle, mps: f64| {
        let b = &mut world.physics.bodies[body];
        let ahead = *b.rotation() * Vector::Z * mps as f32;
        b.set_linvel(ahead, true);
    };
    go(&mut world, player.vehicles[0].body, kmh / 3.6);
    if let Some(other) = player.vehicles.get(1) {
        go(&mut world, other.body, number("other_kmh", 0.0) / 3.6);
    }
    let walker = [off as f32, 0.0, face as f32];
    let target = WalkerTarget { id: 7, model: 1, feet: walker, drawn: walker, scale: 1.0, heading: 1.57, phase: 0.0, stride_m: 1.2, speed: 0.0 };

    let bodies: Vec<RigidBodyHandle> = player.vehicles.iter().map(|v| v.body).collect();
    let vel = |world: &CollisionWorld, b: RigidBodyHandle| DVec3::from(world.physics.bodies[b].linvel().to_array().map(f64::from));
    let start: Vec<DVec3> = player.vehicles.iter().map(|v| v.datum(&world)).collect();
    let (after, mut touched) = (scene["after"].as_bool().unwrap_or(false), None::<usize>);
    let mut track: Vec<Vec<Value>> = vec![Vec::new(); bodies.len() + 1];
    let mut speeds: Vec<Vec<DVec3>> = vec![Vec::new(); bodies.len()];
    let mut dented: Vec<Vec<Value>> = vec![Vec::new(); bodies.len()];
    let [mut rise, mut lean, mut into, mut person_top, mut person_far] = [0.0f64; 5];
    let mut hardest = 0.0f64;
    let mut step_ms = Vec::new();
    for step in 0..(number("seconds", 4.0) * HZ) as usize {
        if hit == "person" {
            WalkingBodies::sync(&mut world, [target]);
        }
        let feet = !after || touched.is_some();
        let input = StepInput { brake: if feet { number("brake", 0.0) } else { 0.0 }, throttle: if feet { number("throttle", 0.0) } else { 0.0 }, steer: number("steer", 0.0), analog_steer: true, ..Default::default() };
        let was = vel(&world, bodies[0]);
        let clock = Instant::now();
        player.fixed_step(&mut world, &input);
        step_ms.push(clock.elapsed().as_secs_f64() * 1e3);
        let change = (vel(&world, bodies[0]) - was).length() * HZ / 9.81;
        hardest = hardest.max(change);
        if touched.is_none() && (change > 1.5 || world.walking_bodies.vehicle_impacts > 0) {
            touched = Some(step);
        }
        for (k, v) in player.vehicles.iter().enumerate() {
            let (p, q) = v.pose(&world);
            let up = (q * DVec3::Y).y.clamp(-1.0, 1.0).acos().to_degrees();
            rise = rise.max(v.datum(&world).y - start[k].y);
            lean = lean.max(up);
            if k == 0 && matches!(hit, "wall" | "house") && turned == 0.0 {
                into = into.max(v.datum(&world).z + nose - face);
            }
            speeds[k].push(vel(&world, v.body));
            let now = dents(&world, k);
            if now != dented[k].last().map_or(json!([]), |d: &Value| d[1].clone()) {
                let skin = skin(&world, k);
                dented[k].push(json!([step, now, skin]));
            }
            track[k].push(row(p, q));
        }
        if let Some((_, pose)) = world.walking_bodies.poses(&world.physics).next() {
            let (at, turn) = (DVec3::from(pose.feet.map(f64::from)), DQuat::from_array(pose.rotation.map(f64::from)));
            person_top = person_top.max((at + turn * DVec3::Y * eo_player::tuning::capsule::CENTER_FROM_FEET_M).y);
            person_far = person_far.max(at.z - f64::from(walker[2]));
            track[bodies.len()].push(row(at, turn));
        }
    }
    let far: Vec<f64> = player.vehicles.iter().zip(&start).map(|(v, s)| (v.datum(&world) - *s).length()).collect();
    let turned_by: Vec<f64> = player.vehicles.iter().map(|v| v.yaw(&world).to_degrees()).collect();
    // The speed along the push just before the hit and a fifth of a second after it.
    let bounce = touched.map(|t| {
        let (a, b) = (t.saturating_sub(1), (t + 12).min(speeds[0].len() - 1));
        let still = DVec3::ZERO;
        let other = |i: usize| speeds.get(1).map_or(still, |s| s[i]);
        let (before, later) = ((speeds[0][a] - other(a)).z, (speeds[0][b] - other(b)).z);
        json!({"at_s": t as f64 / HZ, "closing_kmh": before * 3.6, "leaving_kmh": -later * 3.6, "given_back": -later / before, "own_change_kmh": (speeds[0][b] - speeds[0][a]).length() * 3.6})
    });
    json!({
        "scene": scene, "step_ms": step_ms, "touched": touched, "solid": solid, "cars": bodies.len(), "track": track, "dented": dented, "height": player.vehicles[0].spec.height,
        "cabin": {"foot_y": CABIN.foot_y, "roof_y": CABIN.roof_y, "foot": CABIN.foot, "roof": CABIN.roof, "nose_y": number("nose", f64::from(CABIN.nose_y))},
        "measured": {"hit": bounce, "hardest_step_g": hardest, "rise_m": rise, "lean_deg": lean, "nose_past_the_wall_m": into, "went_m": far, "faces_deg": turned_by,
            "dents": (0..bodies.len()).map(|k| dents(&world, k)).collect::<Vec<_>>(), "person_top_m": person_top, "person_thrown_m": person_far},
    })
}

/// The dents of the player's car `k` now.
fn dents(world: &CollisionWorld, k: usize) -> Value {
    let record = world.damage.book.get(eo_player::damage::PLAYER_KEY | k as u64);
    record.map_or(json!([]), |r| r.dents.iter().map(|d| json!({"depth_m": d.depth_m, "radius_m": d.radius_m, "point": d.point.to_array(), "inward": d.inward.to_array()})).collect())
}

/// The points of the body's skin that OUT.js holds: across, up and along, m.
fn skin_grid() -> [Vec<f64>; 3] {
    let [lo, hi] = BODY.map(|p| p.map(f64::from));
    let along = |s: f64| lo[2] + s * (hi[2] - lo[2]);
    let across = (0..=16).map(|k| lo[0] + f64::from(k) / 16.0 * (hi[0] - lo[0])).collect();
    [across, vec![lo[1], 0.95], (0..=20).map(|k| along(f64::from(k) / 20.0)).collect()]
}

/// How far each of them has moved, by the dents as the game folds them, in the order of
/// [`skin_grid`]. The depth is the crash's: the game draws less of a deep one (`drawn_depth`).
fn skin(world: &CollisionWorld, k: usize) -> Value {
    let Some(record) = world.damage.book.get(eo_player::damage::PLAYER_KEY | k as u64) else { return json!([]) };
    let [xs, ys, zs] = skin_grid();
    let mut rest = vec![];
    for x in &xs {
        for y in &ys {
            rest.extend(zs.iter().map(|z| [*x as f32, *y as f32, *z as f32]));
        }
    }
    let r = |v: f32| (f64::from(v) * 1e3).round() / 1e3;
    folded_offsets(&rest, &record.dents, &settings::crash_uneven()).iter().map(|o| json!([r(o[0]), r(o[1]), r(o[2])])).collect()
}

fn row(p: DVec3, q: DQuat) -> Value {
    let r = |v: f64| (v * 1e4).round() / 1e4;
    json!([r(p.x), r(p.y), r(p.z), r(q.x), r(q.y), r(q.z), r(q.w)])
}

fn number_set(v: &Value) -> Set {
    match v {
        Value::Array(a) => Set::Vector(a.iter().filter_map(Value::as_f64).collect()),
        v => Set::Number(v.as_f64().expect("a setting is a number or a list")),
    }
}

fn all(path: &str, out: &str) -> anyhow::Result<()> {
    let file: Value = serde_json::from_str(&std::fs::read_to_string(path)?)?;
    let ids: Vec<&str> = settings::CARS.iter().map(|c| c.1).chain([settings::ALL]).collect();
    if let Some(k) = file["set"].as_object().into_iter().flatten().map(|(k, _)| k.as_str()).find(|k| !ids.contains(k)) {
        anyhow::bail!("\"set\": no cars are called {k:?}; there are {ids:?}");
    }
    for id in ids {
        let edits = file["set"].get(id).and_then(Value::as_object);
        settings::replace(id, &edits.into_iter().flatten().map(|(k, v)| (k.clone(), number_set(v))).collect())?;
    }
    let mut done = Vec::new();
    for scene in file["scenes"].as_array().into_iter().flatten() {
        let mut r = run(scene);
        if let Some(times) = scene["repeat"].as_u64() {
            let read = |r: &Value| r["step_ms"].as_array().into_iter().flatten().filter_map(Value::as_f64).collect::<Vec<_>>();
            let mut least = read(&r);
            for _ in 1..times {
                let again = run(scene);
                assert_eq!(again["track"], r["track"], "the same crash each time");
                least.iter_mut().zip(read(&again)).for_each(|(a, b)| *a = a.min(b));
            }
            print_times(&least, r["touched"].as_u64());
            r["step_ms"] = json!(least);
        }
        let m = &r["measured"];
        let f = |v: &Value| v.as_f64().map_or("-".into(), |v| format!("{v:.2}"));
        println!("{:28} hit at {:>6} km/h, gives back {:>5}, hardest {:>6} g, rises {:>5} m, leans {:>6} deg, past the wall {:>5} m, went {:>6} m, dents {}, person's middle up to {} thrown {}",
            scene["name"].as_str().unwrap_or("?"), f(&m["hit"]["closing_kmh"]), f(&m["hit"]["given_back"]), f(&m["hardest_step_g"]), f(&m["rise_m"]), f(&m["lean_deg"]), f(&m["nose_past_the_wall_m"]), f(&m["went_m"][0]),
            m["dents"][0].as_array().into_iter().flatten().map(|d| f(&d["depth_m"])).collect::<Vec<_>>().join("+"), f(&m["person_top_m"]), f(&m["person_thrown_m"]));
        done.push(r);
    }
    let whole = json!({"run": std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH)?.as_millis() as u64, "grid": skin_grid(), "results": done});
    std::fs::write(out, format!("window.CRASH = {whole};\n"))?;
    Ok(())
}

/// The steps' times, ms: median and most, before the hit, in the fifth of a second from it, and later.
fn print_times(ms: &[f64], touched: Option<u64>) {
    let hit = touched.map_or(ms.len(), |t| t as usize);
    let end = (hit + 12).min(ms.len());
    for (name, part) in [("before", &ms[..hit]), ("the hit", &ms[hit..end]), ("after", &ms[end..])] {
        let mut sorted = part.to_vec();
        sorted.sort_by(f64::total_cmp);
        if let Some(most) = sorted.last() {
            print!("{name}: {:.3} / {most:.3} ms in {} steps   ", sorted[sorted.len() / 2], sorted.len());
        }
    }
    println!();
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [path, out, rest @ ..] = &args[..] else { panic!("SCENES.json OUT.js [--watch]") };
    let stamp = || std::fs::metadata(path).and_then(|m| m.modified()).ok();
    loop {
        let seen = stamp();
        if let Err(e) = all(path, out) {
            println!("{path}: {e:#}");
        }
        if !rest.iter().any(|a| a == "--watch") {
            return;
        }
        while stamp() == seen {
            std::thread::sleep(std::time::Duration::from_millis(150));
        }
        println!("---");
    }
}
