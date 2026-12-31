//! Drives a clip's `player_car` over the city's own street surface without a graphics card, and
//! finds where the streets throw a car. A tool, not a check: run it by name with
//! `FILM_DRIVES=job.json ... film_drives -- --ignored --nocapture`.
//!
//! The job: `{"search": {"streets": [name, ...], "speed_kmh": 90, "keep": 5}}` and/or
//! `{"drives": [{"name", "seconds", "player_car": {...}}]}` with the clip's own car fields
//! (`at`, `heading`, `speed_kmh`, `path`, `path_kmh`, `drive`, `obstacles`). A drive may give
//! `"cameras": [[x, z], ...]`: how near either car comes to each is printed.
use eo_player::damage::{DamageMode, PLAYER_KEY};
use eo_player::routes::DrivePilot;
use eo_player::street_ground::StreetGround;
use eo_player::vehicle::VehicleModel;
use eo_player::world;
use eo_player::{BuildingSet, CollisionWorld, Player, StepInput};
use glam::{DVec2, DVec3};
use serde_json::Value;
use std::sync::Arc;

struct City {
    data: eo_data::City,
    streets: Arc<StreetGround>,
    buildings: Arc<BuildingSet>,
}

fn point(v: &Value) -> [f64; 2] {
    [v[0].as_f64().unwrap(), v[1].as_f64().unwrap()]
}

fn yaw_of(compass_deg: f64) -> f64 {
    std::f64::consts::PI - compass_deg.to_radians()
}

/// Metres from `p` to the polyline.
fn off(path: &[[f64; 2]], p: DVec2) -> f64 {
    path.windows(2)
        .map(|w| {
            let (a, b) = (DVec2::from(w[0]), DVec2::from(w[1]));
            let t = ((p - a).dot(b - a) / (b - a).length_squared().max(1e-9)).clamp(0.0, 1.0);
            p.distance(a.lerp(b, t))
        })
        .fold(f64::INFINITY, f64::min)
}

#[derive(Default)]
struct Run {
    /// (start s, duration s, metres flown, highest wheel clearance m, speed km/h) of each time all
    /// four wheels were off the road.
    air: Vec<(f64, f64, f64, f64, f64)>,
    /// Steps with fewer than four wheels down, as seconds.
    light_s: f64,
    worst_tilt_deg: f64,
    worst_off_m: f64,
    end_kmh: f64,
    travelled: f64,
    records: usize,
    struck_moved_m: f64,
    hit_at_s: Option<f64>,
    /// The driven car's place at the hit and its speed just before, and every car's place at the end.
    at_hit: Option<([f64; 2], f64)>,
    ends: Vec<[f64; 2]>,
    /// The nearest any car's middle comes to each given camera.
    near: Vec<f64>,
    /// When the first damage record appears, and the driven car's speed then.
    damage_at: Option<(f64, f64)>,
    /// Each car's deepest dent at each 1/60 s, m.
    dents: Vec<Vec<f64>>,
    /// Each 1/60 s: every car's datum and turn (the driven car first).
    frames: Vec<Vec<[f64; 7]>>,
}

/// The listed inputs in force at `t`, as a clip holds them.
fn listed(drive: &Value, t: f64) -> StepInput {
    let n = |s: &Value, k: &str| s[k].as_f64().unwrap_or(0.0);
    let Some(s) = drive.as_array().and_then(|a| a.iter().rev().find(|s| n(s, "t") <= t + 1e-9)) else { return StepInput::default() };
    StepInput { throttle: n(s, "throttle"), brake: n(s, "brake"), steer: n(s, "steer"), handbrake: s["handbrake"].as_bool().unwrap_or(false), analog_steer: true, ..Default::default() }
}

fn drive(city: &City, car: &Value, seconds: f64, cameras: &[[f64; 2]]) -> Run {
    let at = point(&car["at"]);
    let yaw = yaw_of(car["heading"].as_f64().unwrap());
    let path: Vec<[f64; 2]> = car["path"].as_array().map(|a| a.iter().map(point).collect()).unwrap_or_default();
    let mut w = CollisionWorld::new(city.streets.clone(), city.buildings.clone(), 4);
    w.lockstep = true;
    w.damage.set_mode(DamageMode::Record);
    let y = city.streets.world.surface_at(at[0], at[1], None);
    let start = DVec3::new(at[0], y, at[1]);
    w.load_blocking(start, world::LOAD_RADIUS_M);
    let mut player = Player::new(start, yaw);
    player.spawn_config.model = VehicleModel::Sedan;
    let me = player.spawn_vehicle_below(&mut w, start + DVec3::Y * 0.5, yaw);
    let mut parked = vec![];
    for o in car["obstacles"].as_array().map(Vec::as_slice).unwrap_or(&[]) {
        let p = point(&o["at"]);
        let y = city.streets.world.surface_at(p[0], p[1], None);
        w.load_blocking(DVec3::new(p[0], y, p[1]), 96.0);
        parked.push(player.spawn_vehicle_with_config(&mut w, player.spawn_config, DVec3::new(p[0], y, p[1]), yaw_of(o["heading"].as_f64().unwrap())));
    }
    player.enter_vehicle(me);
    for _ in 0..60 {
        w.ensure_step_tiles(player.position(&w));
        player.fixed_step(&mut w, &StepInput { handbrake: true, ..Default::default() });
    }
    let stood: Vec<DVec3> = parked.iter().map(|&i| player.vehicles[i].datum(&w)).collect();
    let speed = car["speed_kmh"].as_f64().unwrap_or(0.0);
    if speed > 0.0 {
        player.vehicles[me].launch(&mut w, speed / 3.6);
    }
    let mut pilot = DrivePilot::new(path.clone(), car["path_kmh"].as_f64().unwrap_or(50.0) / 3.6);
    let mut run = Run { near: vec![f64::INFINITY; cameras.len()], ..Default::default() };
    let (mut air, mut last): (Option<(f64, DVec3, f64, f64)>, DVec3) = (None, player.vehicles[me].datum(&w));
    let mut recent = vec![speed];
    for i in 0..(seconds * 60.0).round() as usize {
        let t = i as f64 / 60.0;
        w.ensure_step_tiles(player.position(&w));
        let input = if path.is_empty() { listed(&car["drive"], t) } else { pilot.input(&player, &w) };
        player.fixed_step(&mut w, &input);
        let v = &player.vehicles[me];
        let p = v.datum(&w);
        let (_, q) = v.pose(&w);
        run.travelled += p.distance(last);
        last = p;
        run.worst_tilt_deg = run.worst_tilt_deg.max((q * DVec3::Y).y.clamp(-1.0, 1.0).acos().to_degrees());
        if path.len() > 1 {
            run.worst_off_m = run.worst_off_m.max(off(&path, DVec2::new(p.x, p.z)));
        }
        let wheels = v.wheels_in_contact();
        if wheels < 4 {
            run.light_s += 1.0 / 60.0;
        }
        let kmh = v.forward_speed(&w).abs() * 3.6;
        run.end_kmh = kmh;
        recent.push(kmh);
        let clear = p.y - w.surface_below(p.x, p.z, p.y + 0.6);
        match (&mut air, wheels == 0) {
            (None, true) => air = Some((t, p, clear, kmh)),
            (Some(a), true) => a.2 = a.2.max(clear),
            (Some(a), false) => {
                if t - a.0 >= 0.08 {
                    run.air.push((a.0, t - a.0, p.distance(a.1), a.2, a.3));
                }
                air = None;
            }
            (None, false) => {}
        }
        if run.hit_at_s.is_none() && parked.iter().zip(&stood).any(|(&k, s)| player.vehicles[k].datum(&w).distance(*s) > 0.25) {
            run.hit_at_s = Some(t);
            run.at_hit = Some(([p.x, p.z], recent[recent.len().saturating_sub(8)]));
        }
        if run.damage_at.is_none() && std::iter::once(me).chain(parked.iter().copied()).any(|k| w.damage.book.get(PLAYER_KEY | k as u64).is_some()) {
            run.damage_at = Some((t, recent[recent.len().saturating_sub(4)]));
        }
        run.dents.resize(1 + parked.len(), Vec::new());
        for (n, k) in std::iter::once(me).chain(parked.iter().copied()).enumerate() {
            let deepest = w.damage.book.get(PLAYER_KEY | k as u64).map_or(0.0, |r| r.dents.iter().map(|d| d.depth_m).fold(0.0, f64::max));
            run.dents[n].push(deepest);
        }
        run.frames.push(
            std::iter::once(me)
                .chain(parked.iter().copied())
                .map(|k| {
                    let (_, q) = player.vehicles[k].pose(&w);
                    let p = player.vehicles[k].datum(&w);
                    [p.x, p.y, p.z, q.x as f64, q.y as f64, q.z as f64, q.w as f64]
                })
                .collect(),
        );
        for &k in std::iter::once(&me).chain(&parked) {
            let q = player.vehicles[k].datum(&w);
            for (n, c) in run.near.iter_mut().zip(cameras) {
                *n = n.min(DVec2::new(q.x, q.z).distance(DVec2::from(*c)));
            }
        }
    }
    run.ends = std::iter::once(me).chain(parked.iter().copied()).map(|i| player.vehicles[i].datum(&w)).map(|p| [p.x.round(), p.z.round()]).collect();
    run.struck_moved_m = parked.iter().zip(&stood).map(|(&k, s)| player.vehicles[k].datum(&w).distance(*s)).fold(0.0, f64::max);
    run.records = std::iter::once(me).chain(parked.iter().copied()).filter(|&i| w.damage.book.get(PLAYER_KEY | i as u64).is_some()).count();
    run
}

/// A straight piece of street with a crest at `top`: the grade's fall across it.
struct Crest {
    street: String,
    top: DVec2,
    ahead: DVec2,
    fall: f64,
    up_grade: f64,
    down_grade: f64,
}

fn compass(d: DVec2) -> f64 {
    d.x.atan2(-d.y).to_degrees().rem_euclid(360.0)
}

fn crests(city: &City, streets: &[&str]) -> Vec<Crest> {
    let sw = &city.streets.world;
    let h = |p: DVec2| sw.surface_at(p.x, p.y, None);
    let paved = |p: DVec2| sw.paved_at(p.x, p.y).is_some();
    let mut found: Vec<Crest> = vec![];
    for r in city.data.roads.iter().filter(|r| streets.iter().any(|s| r.name == *s)) {
        let pts: Vec<DVec2> = r.points.iter().map(|p| DVec2::new(p[0] as f64, p[1] as f64)).collect();
        for w in pts.windows(2) {
            let len = w[0].distance(w[1]);
            if len < 4.0 {
                continue;
            }
            let along = (w[1] - w[0]) / len;
            let mut s = 0.0;
            while s < len {
                for ahead in [along, -along] {
                    let top = w[0] + along * s;
                    let before = (h(top - ahead) - h(top - ahead * 13.0)) / 12.0;
                    let after = (h(top + ahead * 13.0) - h(top + ahead)) / 12.0;
                    let fall = before - after;
                    // a jump: the road drops away, and it is road and straight both sides
                    if fall > 0.09 && after < -0.05 && (-110..=90).step_by(5).all(|k| paved(top + ahead * k as f64)) {
                        found.push(Crest { street: r.name.clone(), top, ahead, fall, up_grade: before, down_grade: after });
                    }
                }
                s += 3.0;
            }
        }
    }
    found.sort_by(|a, b| b.fall.total_cmp(&a.fall));
    let mut kept: Vec<Crest> = vec![];
    for c in found {
        if kept.iter().all(|k| k.top.distance(c.top) > 50.0 || k.ahead.dot(c.ahead) < 0.0) {
            kept.push(c);
        }
    }
    kept
}

/// The clip's car fields for a run over `c`: 100 m of run-up at `kmh`, on down the far side.
fn over(c: &Crest, kmh: f64) -> Value {
    let p = |k: f64| {
        let q = c.top + c.ahead * k;
        [(q.x * 10.0).round() / 10.0, (q.y * 10.0).round() / 10.0]
    };
    serde_json::json!({ "at": p(-90.0), "heading": (compass(c.ahead) * 10.0).round() / 10.0, "speed_kmh": kmh,
        "path": [p(-90.0), p(-40.0), p(0.0), p(45.0), p(90.0), p(140.0)], "path_kmh": kmh })
}

fn report(name: &str, run: &Run) {
    let air = run.air.iter().map(|a| format!("t {:.2} s: {:.2} s in the air over {:.1} m, {:.2} m up, at {:.0} km/h", a.0, a.1, a.2, a.3, a.4)).collect::<Vec<_>>().join("; ");
    println!(
        "DRIVE {name}: travelled {:.0} m, ends {:.0} km/h, a wheel light {:.2} s, tilt {:.0} deg, off the line {:.1} m, records {}, struck moved {:.1} m, hit {:?}; air [{air}]",
        run.travelled, run.end_kmh, run.light_s, run.worst_tilt_deg, run.worst_off_m, run.records, run.struck_moved_m, run.hit_at_s
    );
    if run.hit_at_s.is_some() || !run.near.is_empty() {
        println!("DRIVE {name}: at the hit {:?} (place, km/h); cars end at {:?}; nearest to each camera {:?} m", run.at_hit, run.ends, run.near.iter().map(|n| (n * 10.0).round() / 10.0).collect::<Vec<_>>());
    }
}

#[test]
#[ignore = "a tool: FILM_DRIVES=job.json"]
fn film_drives() {
    let job: Value = serde_json::from_slice(&std::fs::read(std::env::var("FILM_DRIVES").expect("FILM_DRIVES")).unwrap()).unwrap();
    let paths = eo_data::DataPaths::discover().unwrap();
    let data = eo_data::City::load(&paths).unwrap();
    let grid = Arc::new(eo_data::ElevationGrid::load(&paths).unwrap());
    let streets = Arc::new(StreetGround::build(&data, grid).unwrap());
    let lift: Value = serde_json::from_slice(&std::fs::read("../eo-assets/data/authored-placement.json").unwrap()).unwrap();
    let buildings = Arc::new(BuildingSet::from_city(&data, lift["constructionLiftM"].as_f64().unwrap()));
    let city = City { data, streets, buildings };
    // `--crash-crumple`, as the lab draws the clips
    eo_player::vehicle::settings::set_crash_crumple(job["crumple"].as_bool().unwrap_or(false));
    if let Some(s) = job.get("search") {
        let names: Vec<&str> = s["streets"].as_array().unwrap().iter().filter_map(Value::as_str).collect();
        let kmh = s["speed_kmh"].as_f64().unwrap_or(90.0);
        let all = crests(&city, &names);
        println!("SEARCH {} crests; driving the {} sharpest at {kmh} km/h", all.len(), all.len().min(40));
        let mut tried: Vec<(f64, usize, Run)> = all
            .iter()
            .take(40)
            .enumerate()
            .map(|(i, c)| {
                let run = drive(&city, &over(c, kmh), 5.5, &[]);
                let flown = run.air.iter().map(|a| a.1).fold(0.0, f64::max);
                // clean: stays on the road, upright, and goes on
                let clean = run.worst_off_m < 2.5 && run.worst_tilt_deg < 25.0 && run.end_kmh > kmh * 0.4;
                (if clean { flown } else { -1.0 }, i, run)
            })
            .collect();
        tried.sort_by(|a, b| b.0.total_cmp(&a.0));
        for (_, i, run) in tried.iter().take(s["keep"].as_u64().unwrap_or(5) as usize) {
            let c = &all[*i];
            println!(
                "CREST {} at ({:.0}, {:.0}) heading {:.0}: up {:+.0} % then {:+.0} % (break {:.0} %), top {:.1} m; car {}",
                c.street, c.top.x, c.top.y, compass(c.ahead), c.up_grade * 100.0, c.down_grade * 100.0, c.fall * 100.0, city.streets.world.surface_at(c.top.x, c.top.y, None), over(c, kmh)
            );
            report(&c.street, run);
        }
    }
    for d in job["drives"].as_array().map(Vec::as_slice).unwrap_or(&[]) {
        let name = d["name"].as_str().unwrap();
        let cameras: Vec<[f64; 2]> = d["cameras"].as_array().map(|a| a.iter().map(point).collect()).unwrap_or_default();
        let run = drive(&city, &d["player_car"], d["seconds"].as_f64().unwrap(), &cameras);
        report(name, &run);
        println!("DRIVE {name}: first damage {:?} (s, km/h)", run.damage_at);
        // each car's deepest dent, at every step where it changed
        for (car, depths) in run.dents.iter().enumerate() {
            let changes: Vec<(f64, f64)> = depths.windows(2).enumerate().filter(|(_, w)| w[1] != w[0]).map(|(i, w)| (((i + 1) as f64 / 60.0 * 1000.0).round() / 1000.0, (w[1] * 1000.0).round() / 1000.0)).collect();
            println!("DRIVE {name}: car {car} dent depth (s, m) {changes:?}");
        }
        if let Some(out) = d["record"].as_str() {
            std::fs::write(out, serde_json::to_vec(&run.frames).unwrap()).unwrap();
        }
        for p in d["probe"].as_array().map(Vec::as_slice).unwrap_or(&[]) {
            let q = point(p);
            println!("PROBE {name}: {q:?} surface {:.2}", city.streets.world.surface_at(q[0], q[1], None));
        }
        let car = &d["player_car"];
        if let Some(path) = car["path"].as_array() {
            let heights: Vec<String> = path.iter().map(|p| format!("{:.1}", city.streets.world.surface_at(point(p)[0], point(p)[1], None))).collect();
            println!("ROAD {name}: heights along the path {}", heights.join(" "));
        }
    }
}
