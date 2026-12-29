//! What each car does on a flat dry road, stepped as play steps it (`Player::advance`), at
//! 30, 60 and 120 drawn frames a second, and how evenly it is drawn between the fixed steps.
//! Run: `cargo test --release -p eo-player --test vehicle_settings performance -- --nocapture`.
use super::*;
use eo_player::tuning::FIXED_STEP_S;

const MPH: f64 = 0.44704;

pub const NEW_CARS: [(&str, TrafficModel); 8] = [
    ("sedan", TrafficModel::Road(VehicleModel::Sedan)),
    ("sedanLuxe", TrafficModel::Road(VehicleModel::EmeraldLuxe)),
    ("wagon", TrafficModel::Wagon),
    ("deliveryVan", TrafficModel::Road(VehicleModel::DeliveryVan)),
    ("pickup", TrafficModel::Pickup),
    ("compactSuv", TrafficModel::CompactSuv),
    ("patrolSedan", TrafficModel::PatrolSedan),
    ("cityBus", TrafficModel::CityBus),
];

/// On a street: `Flat` alone is bare ground to the tyres.
fn settled(model: TrafficModel) -> (CollisionWorld, Player) {
    settled_spec(model.reference())
}

fn settled_spec(spec: VehicleSpec) -> (CollisionWorld, Player) {
    let mut world = CollisionWorld::new(Arc::new(Paved), Arc::new(BuildingSet::empty()), 1);
    let start = DVec3::new(8.0, 0.0, 0.0);
    world.load_blocking(start, 600.0);
    let mut player = Player::new(start, 0.0);
    player.step_blend = true;
    let car = Vehicle::spawn(&mut world, spec, start, 0.0);
    player.vehicles.push(car);
    player.enter_vehicle(0);
    for _ in 0..90 {
        player.fixed_step(&mut world, &StepInput { brake: 0.4, ..Default::default() });
    }
    (world, player)
}

/// Keep the car over the loaded ground: move it back along z, as `flat_out` does.
fn wrap(world: &mut CollisionWorld, player: &mut Player) {
    let body = &mut world.physics.bodies[player.vehicles[0].body];
    if body.translation().z > 200.0 {
        let back = body.translation() - rapier3d::prelude::Vector::Z * 200.0;
        body.set_translation(back, true);
    }
}

fn speed(world: &CollisionWorld, p: &Player) -> f64 {
    p.vehicles[0].forward_speed(world)
}

/// Seconds to 60 mph and the speed after 90 s, mph.
fn sprint(model: TrafficModel, fps: f64) -> (f64, f64) {
    let (mut world, mut p) = settled(model);
    let (mut t, mut sixty) = (0.0, f64::INFINITY);
    let go = StepInput { throttle: 1.0, ..Default::default() };
    while t < 90.0 {
        let steps = p.advance(&mut world, &go, 1.0 / fps);
        t += steps as f64 * FIXED_STEP_S;
        if sixty.is_infinite() && speed(&world, &p) >= 60.0 * MPH {
            sixty = t;
        }
        wrap(&mut world, &mut p);
    }
    (sixty, speed(&world, &p) / MPH)
}

/// Feet from 60 mph to rest under a full pedal.
fn braking_ft(model: TrafficModel, fps: f64) -> f64 {
    let (mut world, mut p) = settled(model);
    let v = 60.0 * MPH;
    world.physics.bodies[p.vehicles[0].body].set_linvel([0.0, 0.0, v as f32].into(), true);
    let from = p.vehicles[0].datum(&world);
    let stop = StepInput { brake: 1.0, ..Default::default() };
    for _ in 0..(20.0 * fps) as usize {
        p.advance(&mut world, &stop, 1.0 / fps);
        if speed(&world, &p) < 0.1 {
            break;
        }
    }
    (p.vehicles[0].datum(&world) - from).z / 0.3048
}

/// Curb to curb: the circle the outer front tyre draws at walking pace on full lock, feet.
fn turning_ft(model: TrafficModel, fps: f64) -> f64 {
    turning_of(model.reference(), fps)
}

fn turning_of(spec: VehicleSpec, fps: f64) -> f64 {
    let (mut world, mut p) = settled_spec(spec);
    let car = p.vehicles[0].spec;
    let (mut lo, mut hi) = (DVec3::splat(f64::MAX), DVec3::splat(f64::MIN));
    let mut turned = 0.0;
    let mut last = p.vehicles[0].yaw(&world);
    let mut t = 0.0;
    while turned < std::f64::consts::TAU * 1.6 && t < 240.0 {
        let throttle = if speed(&world, &p) < 2.0 { 0.35 } else { 0.0 };
        let steps = p.advance(&mut world, &StepInput { throttle, steer: 1.0, analog_steer: true, ..Default::default() }, 1.0 / fps);
        t += steps as f64 * FIXED_STEP_S;
        let yaw = p.vehicles[0].yaw(&world);
        turned += (yaw - last).sin().atan2((yaw - last).cos()).abs();
        last = yaw;
        if turned > std::f64::consts::TAU * 0.4 {
            let (_, r) = p.vehicles[0].pose(&world);
            let datum = p.vehicles[0].datum(&world);
            // turning left, the right front tyre is outside
            let at = datum + r * DVec3::new(-car.track_front / 2.0, 0.0, car.front_axle_z);
            lo = lo.min(at);
            hi = hi.max(at);
        }
    }
    let across = 0.5 * ((hi.x - lo.x) + (hi.z - lo.z));
    (across + p.vehicles[0].car_width_tyre_m()) / 0.3048
}

/// Exercise the same handling with shared or individual engines.
const SETUPS: [bool; 2] = [false, true];

fn table(own_drive: bool) {
    settings::set_own_drive(own_drive);
    let jobs: Vec<_> = std::thread::scope(|s| {
        let jobs: Vec<_> = NEW_CARS
            .iter()
            .map(|&(name, model)| {
                s.spawn(move || {
                    let rows = [30.0, 60.0, 120.0].map(|fps| {
                        let (sixty, top) = sprint(model, fps);
                        [sixty, top, braking_ft(model, fps), turning_ft(model, fps)]
                    });
                    let car = model.reference().car();
                    let s = settings::of(car);
                    (name, s.power_hp, model.reference().mass_kg, rows)
                })
            })
            .collect();
        jobs.into_iter().map(|j| j.join().unwrap()).collect()
    });
    while settings::undo().unwrap().is_some() {}
    println!("{:<12} {:>4} {:>6} {:>5} {:>7} {:>9} {:>11} {:>9}", "car", "hp", "kg", "fps", "0-60 s", "top mph", "60-0 ft", "circle ft");
    for (name, hp, kg, rows) in jobs {
        for (fps, [sixty, top, stop, circle]) in [30, 60, 120].into_iter().zip(rows) {
            println!("{name:<12} {hp:>4} {kg:>6.0} {fps:>5} {sixty:>7.2} {top:>9.1} {stop:>11.1} {circle:>9.1}");
        }
        // The same car at every frame rate: the physics runs on its own clock.
        for i in 0..4 {
            let (lo, hi) = rows.iter().fold((f64::MAX, f64::MIN), |(lo, hi), r| (lo.min(r[i]), hi.max(r[i])));
            assert!(hi.is_infinite() && lo.is_infinite() || hi - lo <= 0.02 * hi.abs() + 0.05, "{name} value {i}: {lo} to {hi} across frame rates");
        }
    }
}

/// Nose dive under a full brake from 50 km/h (deg), body roll (deg) and side acceleration (g)
/// a held key gets at 50 km/h, the time for the yaw rate to reach 63 % of that (s), the speed
/// it creeps to with both pedals up (km/h), and the yaw rate a full stick gives at 100 km/h (deg/s).
fn character(model: TrafficModel) -> [f64; 6] {
    let pitch = |w: &CollisionWorld, p: &Player| (p.vehicles[0].pose(w).1 * DVec3::Z).y.asin().to_degrees();
    let roll = |w: &CollisionWorld, p: &Player| (p.vehicles[0].pose(w).1 * DVec3::X).y.asin().to_degrees();
    let at_speed = |v: f32| {
        let (mut w, mut p) = settled(model);
        for _ in 0..120 {
            p.fixed_step(&mut w, &StepInput::default());
        }
        w.physics.bodies[p.vehicles[0].body].set_linvel([0.0, 0.0, v].into(), true);
        for _ in 0..30 {
            p.fixed_step(&mut w, &StepInput { throttle: 0.2, ..Default::default() });
        }
        (w, p)
    };
    let (mut w, mut p) = at_speed(13.9);
    let level = pitch(&w, &p);
    let mut dive: f64 = 0.0;
    for _ in 0..90 {
        p.fixed_step(&mut w, &StepInput { brake: 1.0, ..Default::default() });
        dive = dive.max((pitch(&w, &p) - level).abs());
    }
    let (mut w, mut p) = at_speed(13.9);
    let level = roll(&w, &p);
    let mut yaws = Vec::new();
    for _ in 0..150 {
        let hold = if speed(&w, &p) < 13.9 { 0.6 } else { 0.0 };
        p.fixed_step(&mut w, &StepInput { steer: 1.0, throttle: hold, ..Default::default() });
        yaws.push(f64::from(w.physics.bodies[p.vehicles[0].body].angvel().y));
    }
    let lean = (roll(&w, &p) - level).abs();
    let steady: f64 = yaws[120..].iter().sum::<f64>() / 30.0;
    let rise = yaws.iter().position(|y| *y >= 0.63 * steady).map_or(f64::INFINITY, |i| (i + 1) as f64 * FIXED_STEP_S);
    let side = steady * speed(&w, &p) / 9.81;
    let (mut w, mut p) = settled(model);
    for _ in 0..600 {
        p.fixed_step(&mut w, &StepInput::default());
    }
    let creep = speed(&w, &p) * 3.6;
    let (mut w, mut p) = at_speed(27.8);
    for _ in 0..60 {
        p.fixed_step(&mut w, &StepInput { steer: 0.999, gamepad: true, analog_steer: true, ..Default::default() });
    }
    let stick = f64::from(w.physics.bodies[p.vehicles[0].body].angvel().y).to_degrees();
    [dive, lean, side, rise, creep, stick]
}

#[test]
fn performance_cars_answer_differently() {
    let _lock = settings_lock();
    for on in SETUPS {
        settings::set_own_drive(on);
        println!("{:<12} {:>7} {:>7} {:>7} {:>7} {:>9} {:>9}", "car", "dive", "roll", "side g", "rise s", "creep", "stick100");
        for (name, model) in NEW_CARS {
            let [dive, lean, side, rise, creep, stick] = character(model);
            println!("{name:<12} {dive:>7.2} {lean:>7.2} {side:>7.2} {rise:>7.3} {creep:>9.1} {stick:>9.1}");
        }
        while settings::undo().unwrap().is_some() {}
    }
}

/// A 40 ft bus on its drawn wheels (7.2 m between the axles, 2.2 m track) turns the published
/// circle. The reference van geometry would make the turn too wide.
#[test]
fn performance_a_long_bus_turns_its_published_circle() {
    use eo_player::traffic::TrafficChassis;
    let _lock = settings_lock();
    let wheels = [[1.1, 4.0], [-1.1, 4.0], [1.0, -3.2], [-1.0, -3.2]];
    let mesh = TrafficChassis::Mesh { min: glam::Vec3::new(-1.3, 0.3, -6.1), max: glam::Vec3::new(1.3, 3.2, 6.1), wheels, wheel_radius: 0.48, cabin: None };
    settings::set_own_drive(true);
    let reference = TrafficModel::CityBus.reference();
    let spec = TrafficModel::CityBus.on_body(reference, mesh);
    let own = turning_of(spec, 30.0);
    let mut van_rack = spec;
    van_rack.max_steer_rad = reference.max_steer_rad;
    let kept = turning_of(van_rack, 30.0);
    assert!((own / 78.0 - 1.0).abs() < 0.06 && kept > own + 5.0, "{kept:.1} {own:.1}");
}

#[test]
fn performance_table_is_the_same_at_every_frame_rate() {
    let _lock = settings_lock();
    SETUPS.into_iter().for_each(table);
}

/// The drawn car's deviation from an even path, frame to frame: the second difference of the
/// drawn position along the road (mm) at a steady 20 m/s, and the frames from a key press to
/// the first change of the pedal, the rack, and the drawn heading.
#[test]
fn performance_drawn_car_moves_evenly_and_answers_at_once() {
    let _lock = settings_lock();
    println!("{:>5} {:>6} {:>14} {:>14}", "fps", "blend", "along max mm", "up max mm");
    let mut blended = Vec::new();
    for fps in [30.0, 60.0, 120.0, 144.0, 90.0] {
        for blend in [false, true] {
            let (mut world, mut p) = settled(TrafficModel::Road(VehicleModel::Sedan));
            p.step_blend = blend;
            world.physics.bodies[p.vehicles[0].body].set_linvel([0.0, 0.0, 20.0].into(), true);
            let hold = StepInput { throttle: 0.25, ..Default::default() };
            let mut at = Vec::new();
            for frame in 0..(3.0 * fps) as usize {
                p.advance(&mut world, &hold, 1.0 / fps);
                if frame as f64 > fps {
                    at.push(p.drawn_vehicle_datum(0, &world));
                }
            }
            let (mut along, mut up): (f64, f64) = (0.0, 0.0);
            for w in at.windows(3) {
                let d2 = w[2] - w[1] * 2.0 + w[0];
                along = along.max(d2.z.abs() * 1000.0);
                up = up.max(d2.y.abs() * 1000.0);
            }
            println!("{fps:>5} {blend:>6} {along:>14.2} {up:>14.2}");
            if blend {
                blended.push((fps, along));
            }
        }
    }
    println!("{:>5} {:>8} {:>6} {:>13}", "fps", "throttle", "rack", "drawn heading");
    for fps in [30.0, 60.0, 120.0] {
        let (mut world, mut p) = settled(TrafficModel::Road(VehicleModel::Sedan));
        world.physics.bodies[p.vehicles[0].body].set_linvel([0.0, 0.0, 10.0].into(), true);
        for _ in 0..30 {
            p.advance(&mut world, &StepInput::default(), 1.0 / fps);
        }
        let yaw = |p: &Player, w: &CollisionWorld| {
            let f = p.drawn_vehicle_pose(0, w).1 * DVec3::Z;
            f.x.atan2(f.z)
        };
        let before = yaw(&p, &world);
        let press = StepInput { keyboard_forward: true, steer: 1.0, ..Default::default() };
        let mut first = [None::<usize>; 3];
        for frame in 1..=20 {
            p.advance(&mut world, &press, 1.0 / fps);
            let car = &p.vehicles[0];
            for (slot, changed) in first.iter_mut().zip([
                car.controls.throttle > 0.0,
                car.controls.steer > 0.0,
                (yaw(&p, &world) - before).abs() > 1e-5,
            ]) {
                if changed {
                    slot.get_or_insert(frame);
                }
            }
        }
        println!("{fps:>5} {:>8?} {:>6?} {:>13?}", first[0], first[1], first[2]);
        assert!(first[0].is_some_and(|f| f <= 2) && first[1].is_some_and(|f| f <= 2), "{fps} fps: {first:?}");
    }
    // Drawn between the steps, a car at a steady speed moves evenly on any display.
    assert!(blended.iter().all(|&(_, mm)| mm < 5.0), "{blended:?}");
}

/// The engine as heard and read, full throttle from rest for 40 s: it climbs as the car pulls
/// away (not held at one figure), changes gear over a few tenths of a second, and a diesel stays
/// under its red line.
#[test]
fn performance_engine_speed_climbs_changes_softly_and_keeps_under_the_red_line() {
    let _lock = settings_lock();
    settings::set_own_drive(true);
    for (name, model, red) in [("sedan", TrafficModel::Road(VehicleModel::Sedan), 6400.0), ("deliveryVan", TrafficModel::Road(VehicleModel::DeliveryVan), 4200.0), ("cityBus", TrafficModel::CityBus, 2350.0)] {
        let (mut world, mut p) = settled(model);
        let idle = p.vehicles[0].telemetry(&world).engine_rpm;
        let (mut last, mut most, mut step, mut early, mut flat) = (idle, 0.0f64, 0.0f64, Vec::new(), 0);
        for tick in 0..2400 {
            p.fixed_step(&mut world, &StepInput { throttle: 1.0, ..Default::default() });
            wrap(&mut world, &mut p);
            let t = p.vehicles[0].telemetry(&world);
            most = most.max(t.engine_rpm);
            step = step.max((t.engine_rpm - last).abs());
            if tick > 30 && tick < 150 {
                flat += usize::from((t.engine_rpm - last).abs() < 0.5);
            }
            if tick % 20 == 0 && tick <= 100 {
                early.push(t.engine_rpm.round());
            }
            last = t.engine_rpm;
        }
        let top = p.vehicles[0].forward_speed(&world) / MPH;
        println!("{name}: idle {idle:.0}, pulling away {early:?}, most {most:.0} (red {red:.0}), biggest change in a step {step:.0}, flat steps {flat}, {top:.1} mph after 40 s");
        assert!(most < red && idle < 850.0 && step < 260.0 && flat < 20, "{name}: idle {idle:.0}, most {most:.0}, step {step:.0}, flat {flat}");
    }
    while settings::undo().unwrap().is_some() {}
}

/// The `sedan` against what a test track measures: `board/REFERENCES.md`. Step steer at 50 km/h
/// (the stick held where it gives about 0.4 g), 0 to 100 km/h, 100 to 0, coasting down from
/// 100 km/h, and one circle on full lock.
#[test]
fn performance_sedan_at_the_track() {
    let _lock = settings_lock();
    settings::set_own_drive(true);
    let model = TrafficModel::Road(VehicleModel::Sedan);
    let moving = |v: f32| {
        let (mut w, mut p) = settled(model);
        w.physics.bodies[p.vehicles[0].body].set_linvel([0.0, 0.0, v].into(), true);
        for _ in 0..60 {
            p.fixed_step(&mut w, &StepInput { throttle: 0.12, ..Default::default() });
        }
        (w, p)
    };
    for stick in [0.35, 0.6] {
        let (mut w, mut p) = moving(13.9);
        let level = (p.vehicles[0].pose(&w).1 * DVec3::X).y.asin();
        let mut yaws = Vec::new();
        for _ in 0..180 {
            let throttle = if speed(&w, &p) < 13.9 { 0.4 } else { 0.0 };
            p.fixed_step(&mut w, &StepInput { steer: stick, gamepad: true, analog_steer: true, throttle, ..Default::default() });
            yaws.push(f64::from(w.physics.bodies[p.vehicles[0].body].angvel().y));
        }
        let steady = yaws[150..].iter().sum::<f64>() / 30.0;
        let at = |share: f64| yaws.iter().position(|y| *y >= share * steady).map_or(f64::NAN, |i| (i + 1) as f64 * FIXED_STEP_S);
        let most = yaws.iter().copied().fold(0.0, f64::max);
        let g = steady * speed(&w, &p) / 9.81;
        let roll = ((p.vehicles[0].pose(&w).1 * DVec3::X).y.asin() - level).abs().to_degrees();
        println!("step steer {stick} at 50 km/h: {:.1} deg/s, {g:.2} g, roll {roll:.2} deg ({:.1} deg/g), first move {:.3} s, 90 % at {:.3} s, overshoot {:.0} %",
            steady.to_degrees(), roll / g.max(0.01), at(0.02), at(0.9), (most / steady - 1.0) * 100.0);
    }
    let (mut w, mut p) = settled(model);
    let mut t = 0.0;
    while speed(&w, &p) < 100.0 / 3.6 && t < 40.0 {
        p.fixed_step(&mut w, &StepInput { throttle: 1.0, ..Default::default() });
        t += FIXED_STEP_S;
        wrap(&mut w, &mut p);
    }
    println!("0 to 100 km/h {t:.2} s");
    let (mut w, mut p) = settled(model);
    w.physics.bodies[p.vehicles[0].body].set_linvel([0.0, 0.0, 100.0 / 3.6].into(), true);
    let from = p.vehicles[0].datum(&w).z;
    while speed(&w, &p) > 0.1 {
        p.fixed_step(&mut w, &StepInput { brake: 1.0, ..Default::default() });
    }
    println!("100 to 0 km/h {:.1} m", p.vehicles[0].datum(&w).z - from);
    let (mut w, mut p) = settled(model);
    w.physics.bodies[p.vehicles[0].body].set_linvel([0.0, 0.0, 100.0 / 3.6].into(), true);
    for _ in 0..60 {
        p.fixed_step(&mut w, &StepInput::default());
        wrap(&mut w, &mut p);
    }
    for kmh in [90.0, 50.0] {
        let v0 = speed(&w, &p);
        for _ in 0..180 {
            p.fixed_step(&mut w, &StepInput::default());
            wrap(&mut w, &mut p);
        }
        println!("coasting from {:.0} km/h: {:.2} m/s2", v0 * 3.6, (v0 - speed(&w, &p)) / 3.0);
        while speed(&w, &p) > kmh / 3.6 - 10.0 && kmh > 60.0 {
            p.fixed_step(&mut w, &StepInput::default());
            wrap(&mut w, &mut p);
        }
    }
    println!("full lock circle {:.2} m across", turning_ft(model, 60.0) * 0.3048);
    while settings::undo().unwrap().is_some() {}
}

/// Ground that rises toward +z.
struct Hill(f64);
impl eo_player::GroundProvider for Hill {
    fn ground_y(&self, _: f64, z: f64) -> f64 {
        z * self.0
    }
}

/// A pad's brake trigger held at rest reverses, as in other games; the triggers then change
/// places; the other one held at rest goes forward again. On the level and on a 10 % slope
/// facing up and down it.
#[test]
fn performance_a_pad_brake_held_at_rest_reverses_and_back() {
    let _lock = settings_lock();
    let _play = crate::boxed::Play::on();
    for slope in [0.0, 0.1, -0.1] {
        let mut world = CollisionWorld::new(Arc::new(Hill(slope)), Arc::new(BuildingSet::empty()), 1);
        world.load_blocking(DVec3::ZERO, 200.0);
        let mut p = Player::new(DVec3::ZERO, 0.0);
        p.vehicles.push(Vehicle::spawn(&mut world, TrafficModel::Road(VehicleModel::Sedan).reference(), DVec3::ZERO, 0.0));
        p.enter_vehicle(0);
        let mut run = |p: &mut Player, throttle: f64, brake: f64, seconds: f64| {
            for _ in 0..(seconds * 60.0) as usize {
                p.fixed_step(&mut world, &StepInput { gamepad: true, throttle, brake, ..Default::default() });
            }
            (p.vehicles[0].forward_speed(&world), p.vehicles[0].reverse_selected())
        };
        run(&mut p, 0.0, 1.0, 0.2);
        let (_, r) = run(&mut p, 1.0, 0.0, 3.0);
        assert!(!r, "{slope}: the throttle trigger drives forward");
        // braking from speed: stops, waits a moment, then backs
        let (v, r) = run(&mut p, 0.0, 1.0, 7.0);
        assert!(r && v < -1.0, "{slope}: the brake held at rest reverses: {v} m/s, reverse {r}");
        // the other trigger now brakes: stops it, and held at rest drives forward again
        let (v, r) = run(&mut p, 1.0, 0.0, 7.0);
        assert!(!r && v > 1.0, "{slope}: and back: {v} m/s, reverse {r}");
        println!("pad on a {slope} slope: reverses and comes forward again");
    }
}

/// Reverse chosen by the pad's brake, then the car is shoved forward to 50 km/h (or rolls down a
/// hill): the same trigger brakes it, in the road a car in drive takes.
#[test]
fn performance_a_pad_brake_still_brakes_a_car_rolling_forward_in_reverse() {
    let _lock = settings_lock();
    let _play = crate::boxed::Play::on();
    let mut stops = Vec::new();
    for held in [0.4, 1.0] {
        use eo_player::input::{ActionMap, GamepadState, RawInput, gamepad};
        let (mut w, mut p) = settled(TrafficModel::Road(VehicleModel::Sedan));
        let mut pad = GamepadState::default();
        pad.buttons.resize(gamepad::LT as usize + 1, 0.0);
        pad.buttons[gamepad::LT as usize] = held;
        let mut raw = RawInput { gamepad: Some(pad), ..Default::default() };
        let mut map = ActionMap::default();
        for _ in 0..30 {
            let input = StepInput::from_frame(&map.resolve(&mut raw, FIXED_STEP_S, false));
            p.fixed_step(&mut w, &input);
        }
        assert_eq!(p.vehicles[0].reverse_selected(), held > 0.5);
        let car = p.vehicles[0].body;
        w.physics.bodies[car].set_linvel(rapier3d::prelude::Vector::new(0.0, 0.0, 50.0 / 3.6), true);
        let from = p.vehicles[0].datum(&w).z;
        let mut steps = 0;
        while p.vehicles[0].forward_speed(&w) > 0.1 && steps < 1200 {
            p.fixed_step(&mut w, &StepInput { gamepad: true, brake: 1.0, ..Default::default() });
            steps += 1;
        }
        stops.push(p.vehicles[0].datum(&w).z - from);
    }
    println!("50 km/h to rest on a pad's brake: {:.1} m in drive, {:.1} m with reverse chosen before", stops[0], stops[1]);
    assert!((stops[0] - stops[1]).abs() < 1.0 && stops[1] < 16.0, "{stops:?}");
}

/// The sedan's nose: up under full throttle from rest, down under full brake (a real saloon: about
/// 1 to 1.5 and 1.5 to 2.5 degrees). Printed, so that what the chase camera hides is known.
#[test]
fn performance_sedan_squats_and_dives() {
    let _lock = settings_lock();
    let _play = crate::boxed::Play::on();
    let (mut w, mut p) = settled(TrafficModel::Road(VehicleModel::Sedan));
    let pitch = |w: &CollisionWorld, p: &Player| (p.vehicles[0].pose(w).1 * DVec3::Z).y.asin().to_degrees();
    let level = pitch(&w, &p);
    let mut squat = 0.0_f64;
    for _ in 0..90 {
        p.fixed_step(&mut w, &StepInput { throttle: 1.0, ..Default::default() });
        squat = squat.max(pitch(&w, &p) - level);
    }
    w.physics.bodies[p.vehicles[0].body].set_linvel([0.0, 0.0, 100.0 / 3.6].into(), true);
    let mut dive = 0.0_f64;
    for _ in 0..180 {
        p.fixed_step(&mut w, &StepInput { brake: 1.0, ..Default::default() });
        dive = dive.max(level - pitch(&w, &p));
        wrap(&mut w, &mut p);
    }
    println!("sedan squat {squat:.2} deg, dive {dive:.2} deg");
    assert!(squat > 0.0 && dive > 0.0, "{squat} {dive}");
}
