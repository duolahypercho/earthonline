//! Compare the normal vehicle model against the per-car handling recorded at
//! 5eab7b9b8 with the driving preset on and the same tire rounding on every
//! platform. Wire model 0 uses the sedan's reference.
use eo_data::material_live::Fields;
use eo_data::material_record::Value;
use eo_player::traffic_contact::TrafficModel;
use eo_player::vehicle::settings;
use eo_player::vehicle::{Vehicle, VehicleConfig, VehicleModel, VehicleSpec};
use eo_player::{BuildingSet, CollisionWorld, GroundProvider, Player, StepInput, SurfaceMesh, TileKey, WeatherPhysics};
use glam::DVec3;
use std::sync::{Arc, Mutex, MutexGuard};

#[path = "vehicle_settings/boxed.rs"]
mod boxed;
#[path = "vehicle_settings/contact.rs"]
mod contact;
#[path = "vehicle_settings/marks.rs"]
mod marks;
#[path = "vehicle_settings/stuck.rs"]
mod stuck;
#[path = "vehicle_settings/performance.rs"]
mod performance;

/// The settings are the process's: a test that edits them, or reads what one edits, waits
/// here, and leaves them as the table has them, also when it fails.
struct Settings(#[allow(dead_code)] MutexGuard<'static, ()>);

impl Drop for Settings {
    fn drop(&mut self) {
        while settings::undo().expect("undo").is_some() {}
    }
}

fn settings_lock() -> Settings {
    static LOCK: Mutex<()> = Mutex::new(());
    Settings(LOCK.lock().unwrap_or_else(|e| e.into_inner()))
}

/// FNV-1a over the bits of a list of numbers.
fn hash(values: impl IntoIterator<Item = f64>) -> u64 {
    values.into_iter().fold(0xcbf2_9ce4_8422_2325, |h, v| {
        v.to_bits().to_le_bytes().iter().fold(h, |h, b| (h ^ u64::from(*b)).wrapping_mul(0x0100_0000_01b3))
    })
}

fn spec_values(s: &VehicleSpec) -> Vec<f64> {
    let mut out = vec![
        s.com_offset_z, s.length, s.width, s.height, s.wheelbase, s.track_front, s.track_rear, s.wheel_radius,
        s.front_axle_z, s.rear_axle_z, s.sill_y, s.mass_kg, s.curb_mass_kg, s.com_offset_y, s.yaw_inertia,
        s.pitch_inertia, s.roll_inertia, s.rolling_resistance_n, s.aero_factor, s.engine_brake_force_n,
        s.engine_power_w, s.service_brake_decel_mps2, s.tyre_friction, s.suspension_stiffness,
        s.suspension_compression, s.suspension_relaxation, s.max_suspension_force, s.max_suspension_travel,
        s.max_steer_rad,
    ];
    for i in 0..60 {
        let v = f64::from(i) * 0.9;
        out.extend([s.tractive_force(v, false), s.tractive_force(v, true), s.resistance_force(v, 0.0)]);
    }
    out
}

const PLAYABLE: [VehicleModel; 7] = [
    VehicleModel::CatalogueSedan,
    VehicleModel::Sedan,
    VehicleModel::Hatchback,
    VehicleModel::DeliveryVan,
    VehicleModel::EmeraldLuxe,
    VehicleModel::MetroSport,
    VehicleModel::LocalCoupe,
];
struct Grade;
impl GroundProvider for Grade {
    fn ground_y(&self, _: f64, z: f64) -> f64 {
        0.03 * z
    }
}

/// Twelve seconds that use the engine, the gearbox, the rack, the brakes, the parking brake,
/// a wet road and the reverse range: the body's state after every step.
fn drive(model: VehicleModel) -> Vec<f64> {
    let mut world = CollisionWorld::new(Arc::new(Grade), Arc::new(BuildingSet::empty()), 1);
    let start = DVec3::new(8.0, 0.03 * 120.0, 120.0);
    world.load_blocking(start, 260.0);
    let mut player = Player::new(start, 0.0);
    player.spawn_config = VehicleConfig { model, occupants_kg: 0, cargo_kg: 0 };
    let i = player.spawn_vehicle(&mut world, start.x, start.z, 0.0);
    player.enter_vehicle(i);
    let mut out = vec![];
    for tick in 0..720 {
        let mut input = StepInput { gamepad: true, ..Default::default() };
        match tick {
            0..60 => input.handbrake = true,
            60..260 => input.throttle = 1.0,
            260..340 => {
                input.throttle = 0.4;
                input.steer = 1.0;
            }
            340..400 => {
                input.brake = 0.8;
                input.steer = -1.0;
            }
            400..430 => input.steer = -1.0,
            430..470 => {
                input.handbrake = true;
                input.steer = 1.0;
            }
            470..600 => input.brake = 1.0,
            _ => input.keyboard_reverse = true,
        }
        if tick == 300 {
            player.weather = WeatherPhysics { wetness: 1.0, puddle_fill: 0.5, ..Default::default() };
        }
        player.fixed_step(&mut world, &input);
        let s = player.vehicles[0].state(&world);
        out.extend(s.translation.iter().chain(&s.rotation).chain(&s.linvel).chain(&s.angvel).map(|v| f64::from(*v)));
        out.extend([f64::from(s.transmission.gear), f64::from(s.transmission.shift_left)]);
    }
    let v = player.vehicles[0].forward_speed(&world);
    assert!((-12.0..-0.5).contains(&v), "{model:?} ends backing up, at {v} m/s");
    out
}

#[test]
fn stock_vehicle_settings_match_the_driving_preset_bit_for_bit() {
    let _lock = settings_lock();
    let mut got = vec![];
    for model in PLAYABLE {
        for (occupants_kg, cargo_kg) in [(0, 0), (75, 80), (80, 300)] {
            got.push(hash(spec_values(&VehicleConfig { model, occupants_kg, cargo_kg }.spec())));
        }
    }
    assert_eq!(got, SPECS, "{got:#x?}");
}

#[test]
fn stock_vehicles_drive_like_the_driving_preset_bit_for_bit() {
    let _lock = settings_lock();
    // Replay the original calibration. The road tests check the production
    // anti-roll bars and steering return times independently.
    settings::edit("vehicle/sedan", &Fields::from([
        ("own_steer_s".into(), Value::Vector(vec![0.1, 0.14, 0.04])),
        ("own_anti_roll".into(), Value::Vector(vec![0.65, 0.25, 0.6, 0.85])),
    ])).unwrap();
    let got = PLAYABLE.map(|m| hash(drive(m)));
    assert_eq!(got, DRIVES, "{got:#x?}");
}

/// Each traffic car keeps the recorded handling, mass and axle shares, including
/// cars that use the same engine but different suspension or steering.
#[test]
fn stock_traffic_cars_keep_their_masses_axles_and_drive() {
    let _lock = settings_lock();
    use TrafficModel::*;
    settings::set_own_drive(true);
    let vehicles = [
        (Wagon, 3770., 0.5),
        (Coupe, 2815., 0.0),
        (MidEngineCoupe, 3199., 0.0),
        (CompactSuv, 3542., 1.0),
        (FullSizeSuv, 5534., 0.0),
        (Minivan, 3457., 1.0),
        (Pickup, 4465., 0.0),
        (Taxi, 3668., 1.0),
        (PatrolSedan, 4371., 0.5),
        (PatrolSuv, 4672., 0.5),
        (BoxTruck, 8800., 0.0),
        (CityBus, 27730., 0.0),
    ];
    for ((model, curb_lb, front_torque), expected) in vehicles.into_iter().zip(TRAFFIC) {
        let car = model.reference();
        let set = settings::of(model.car());
        assert_eq!(hash(spec_values(&car)), expected, "{model:?}");
        assert_eq!(car.curb_mass_kg, curb_lb * 0.453_592_37, "{model:?}");
        assert!((car.com_offset_z - (car.rear_axle_z + set.front_share * car.wheelbase)).abs() < 1e-12, "{model:?}");
        assert_eq!(set.front_torque_share, front_torque, "{model:?}");
    }
    let share = |m: TrafficModel| settings::of(m.car()).front_share;
    assert_eq!([share(Coupe), share(MidEngineCoupe)], [0.53, 0.44]);
    assert!((share(Pickup) - 2588. / 4465.).abs() < 1e-12 && (share(CityBus) - 8750. / 27730.).abs() < 1e-12);
}

fn number(name: &str, v: f64) -> Fields {
    Fields::from([(name.to_owned(), Value::Number(v))])
}

#[test]
fn shared_tyre_readout_distinguishes_a_single_vehicle_override() {
    let _settings = settings_lock();
    let car = settings::Car::Sedan;
    settings::edit(settings::ALL, &number("tyre_slip", 0.0)).unwrap();
    settings::edit(car.record(), &number("tyre_slip", 1.0)).unwrap();
    assert!(settings::of(car).tyre_slip);
    assert!(!settings::tyre_slip());
    settings::edit(settings::ALL, &number("tyre_slip", 1.0)).unwrap();
    assert!(settings::tyre_slip());
    settings::undo().unwrap();
    assert!(!settings::tyre_slip());
    assert!(settings::of(car).tyre_slip);
}

/// The live editor sends `vehicle.all` whole, with only what someone changed in it: one switch
/// turned on in a running game must not take back what the game was started with.
#[test]
fn an_edit_of_every_car_keeps_the_launch_lines_switches() {
    let _settings = settings_lock();
    let now = || settings::of(settings::Car::Sedan);
    // (the launch line is remembered for the whole run: another test may have asked for folding cars)
    settings::set_crash_crumple(false);
    settings::set_own_drive(true);
    settings::replace(settings::ALL, &number("crash_crumple", 1.0)).unwrap();
    assert!(now().crash_crumple && now().own_drive);
    settings::replace(settings::ALL, &Fields::new()).unwrap();
    assert!(!now().crash_crumple && now().own_drive, "null: as the game was started");
    settings::replace(settings::ALL, &number("own_drive", 0.0)).unwrap();
    assert!(!now().own_drive, "an edit goes over the launch line");
    settings::set_own_drive(false);
}

/// An edit reaches a car that is already moving: it keeps its place, speed and gear, and
/// drives by the new numbers from the next step. Undone, it is the car it was.
#[test]
fn an_edit_changes_a_moving_car_and_undo_gives_it_back() {
    let _lock = settings_lock();
    let mut world = CollisionWorld::new(Arc::new(Grade), Arc::new(BuildingSet::empty()), 1);
    let start = DVec3::new(8.0, 0.03 * 120.0, 120.0);
    world.load_blocking(start, 260.0);
    let stock = TrafficModel::Minivan.reference();
    let mut car = Vehicle::spawn(&mut world, stock, start, 0.0);
    let step = |car: &mut Vehicle, world: &mut CollisionWorld, throttle: f64| {
        let before = car.forward_speed(world);
        car.pre_step(world, 0.0, throttle, 0.0, false, true);
        world.step_physics();
        (car.forward_speed(world) - before) * 60.0
    };
    for _ in 0..240 {
        step(&mut car, &mut world, 1.0);
    }
    let (before, gear) = (car.state(&world), car.state(&world).transmission.gear);
    let slow = step(&mut car, &mut world, 1.0);

    // Three times the engine, twice the mass and a stiffer spring.
    let id = settings::Car::Minivan.record();
    let mut fields = number("curb_lb", 2.0 * 3457.0);
    fields.extend(number("torque_lb_ft", 3.0 * 2.0 * 175.0));
    fields.extend(number("power_hp", 3.0 * 2.0 * 175.0));
    fields.extend(number("spring", 60.0));
    assert!(settings::edit(id, &fields).unwrap());
    step(&mut car, &mut world, 1.0);
    assert!((car.spec.curb_mass_kg - 2.0 * stock.curb_mass_kg).abs() < 1e-6);
    assert!((f64::from(world.physics.bodies[car.body].mass()) - car.spec.mass_kg).abs() < 0.1, "the body has the new mass");
    let spring = car.controller.wheels()[0].suspension_stiffness;
    let after = car.state(&world);
    assert!((after.linvel[2] - before.linvel[2]).abs() < 1.0 && after.transmission.gear == gear, "no jump");
    // The new springs settle, then it pulls as hard as its front tyres hold.
    for _ in 0..40 {
        step(&mut car, &mut world, 0.0);
    }
    let quick = (0..20).map(|_| step(&mut car, &mut world, 1.0)).sum::<f64>() / 20.0;
    assert!(quick > 1.3 * slow, "{slow} m/s2, then {quick}");

    assert!(settings::undo().unwrap().is_some());
    step(&mut car, &mut world, 1.0);
    assert_eq!(hash(spec_values(&car.spec)), hash(spec_values(&stock)));
    assert!(car.controller.wheels()[0].suspension_stiffness < 0.5 * spring);
    assert!((f64::from(world.physics.bodies[car.body].mass()) - stock.mass_kg).abs() < 0.1);
}

/// What the table cannot hold is refused, and no car changes.
#[test]
fn a_bad_edit_is_refused_and_changes_nothing() {
    let _lock = settings_lock();
    let id = settings::Car::Minivan.record();
    let (before, at) = (settings::of(settings::Car::Minivan), settings::revision());
    let list = |name: &str, v: &[f64]| Fields::from([(name.to_owned(), Value::Vector(v.to_vec()))]);
    for (edit, says) in [
        (number("curb_lb", 5.0), "curb_lb"),
        (number("wings", 2.0), "wings"),
        (list("gears", &[1.0, 2.0]), "gears fall"),
        (list("gears", &[]), "gears"),
        (list("torque_curve", &[1000.0, 0.5, 900.0, 1.0]), "rises"),
        (list("torque_curve", &[1000.0, 0.5, 2000.0]), "pairs"),
        (number("automatic", 0.5), "0 or 1"),
        (number("torque_rpm", 9000.0), "below rated_rpm"),
    ] {
        let e = format!("{:#}", settings::edit(id, &edit).unwrap_err());
        assert!(e.contains(says), "{edit:?}: {e}");
    }
    assert!(settings::of(settings::Car::Minivan) == before && settings::revision() == at);
}

struct Flat;
impl GroundProvider for Flat {
    fn ground_y(&self, _: f64, _: f64) -> f64 {
        0.0
    }
}

/// The same with a street over it.
struct Paved;
impl GroundProvider for Paved {
    fn ground_y(&self, _: f64, _: f64) -> f64 {
        -0.05
    }
    fn surface_tile(&self, key: TileKey) -> Option<SurfaceMesh> {
        let (x0, z0) = key.origin();
        let (x1, z1) = TileKey { x: key.x + 1, z: key.z + 1 }.origin();
        let at = |x: f64, z: f64| [x, 0.0, z];
        Some(SurfaceMesh { street: vec![[at(x0, z0), at(x0, z1), at(x1, z1)], [at(x0, z0), at(x1, z1), at(x1, z0)]], barrier: vec![] })
    }
}

/// A minivan on a flat road with `edits`, moving at `speed`.
fn on_the_flat(edits: &[(&str, f64)], speed: f64) -> (CollisionWorld, Vehicle) {
    on_ground(Arc::new(Flat), edits, speed)
}

fn on_ground(ground: Arc<dyn GroundProvider>, edits: &[(&str, f64)], speed: f64) -> (CollisionWorld, Vehicle) {
    let fields: Fields = edits.iter().map(|&(k, v)| (k.to_owned(), Value::Number(v))).collect();
    settings::replace(settings::Car::Minivan.record(), &fields).unwrap();
    let mut world = CollisionWorld::new(ground, Arc::new(BuildingSet::empty()), 1);
    let start = DVec3::new(8.0, 0.0, 120.0);
    world.load_blocking(start, 260.0);
    let mut car = Vehicle::spawn(&mut world, TrafficModel::Minivan.reference(), start, 0.0);
    for _ in 0..60 {
        car.pre_step(&mut world, 0.0, 0.0, 1.0, false, true);
        world.step_physics();
    }
    world.physics.bodies[car.body].set_linvel([0.0, 0.0, speed as f32].into(), true);
    (world, car)
}

/// Brake hard from 25 m/s with the rack at `steer`: metres to a stop, metres aside, and the
/// furthest a front wheel got from rolling.
fn stop(edits: &[(&str, f64)], steer: f64) -> (f64, f64, f64) {
    stop_from(on_ground(Arc::new(Paved), edits, 25.0), steer)
}

fn stop_from((mut world, mut car): (CollisionWorld, Vehicle), steer: f64) -> (f64, f64, f64) {
    let from = car.datum(&world);
    let mut slip: f64 = 0.0;
    for _ in 0..600 {
        car.pre_step(&mut world, steer, 0.0, 1.0, false, true);
        world.step_physics();
        slip = slip.min(car.telemetry(&world).wheels[0].slip_mps);
        if car.forward_speed(&world).abs() < 0.1 {
            break;
        }
    }
    let to = car.datum(&world) - from;
    (to.z, to.x.abs(), slip)
}

/// A tyre on bare ground grips by `bare_ground`, one on a street does not; as the table ships
/// the two are alike.
#[test]
fn bare_ground_holds_a_car_less_than_the_street() {
    let _lock = settings_lock();
    let stops = || [Arc::new(Flat) as Arc<dyn GroundProvider>, Arc::new(Paved)].map(|g| stop_from(on_ground(g, &[], 25.0), 0.0).0);
    let [ground, street] = stops();
    settings::edit("vehicle/all", &Fields::from([("bare_ground".to_owned(), Value::Vector(vec![0.5, 4.0]))])).unwrap();
    let [soft, still] = stops();
    eprintln!("stop from 25 m/s: street {street:.1} m then {still:.1} m, bare ground {ground:.1} m then {soft:.1} m");
    assert!((ground / street - 1.0).abs() < 0.03 && (still - street).abs() < 0.01, "{ground} {street} {still}");
    assert!((soft / ground - 2.0).abs() < 0.3, "half the grip, twice as far: {soft} m, {ground} m");
}

#[test]
fn lateral_slide_telemetry_tracks_the_road_even_when_the_wheels_roll() {
    let _lock = settings_lock();
    let (mut world, mut car) = on_ground(Arc::new(Paved), &[("tyre_slip", 1.0)], 15.0);
    for across in [0.0f32, 10.0, -10.0, 0.0] {
        world.physics.bodies[car.body].set_linvel([across, 0.0, 15.0].into(), true);
        car.pre_step(&mut world, 0.0, 0.0, 0.0, false, true);
        let t = car.telemetry(&world);
        assert!(t.wheels.iter().all(|w| w.on_ground && w.slip_mps == 0.0));
        for w in t.wheels {
            assert!((w.lateral_slide_mps.abs() - f64::from(across.abs())).abs() < 0.1, "{across}: {w:?}");
        }
    }
}

/// Antilock brakes hold the tyres at their peak, so the sliding tyre changes little with them.
/// Without them the wheels lock, the car goes further, and it does not steer.
#[test]
fn locked_wheels_stop_longer_and_do_not_steer() {
    let _lock = settings_lock();
    let (off, _, none) = stop(&[], 0.0);
    let (held, _, rolling) = stop(&[("tyre_slip", 1.0)], 0.0);
    let locked_car = [("tyre_slip", 1.0), ("abs", 0.0), ("brake_mps2", 14.0)];
    let (locked, _, slip) = stop(&locked_car, 0.0);
    eprintln!("stop from 25 m/s: {off:.1} m, sliding tyre {held:.1} m, wheels locked {locked:.1} m");
    assert_eq!((none, rolling), (0.0, 0.0));
    assert!((held / off - 1.0).abs() < 0.1, "{held} m, was {off} m");
    assert!(slip < -20.0 && locked > 1.1 * held, "{locked} m locked at {slip} m/s, {held} m held");
    let ((_, steered, _), (_, straight, _)) = (stop(&[("tyre_slip", 1.0)], 0.25), stop(&locked_car, 0.25));
    assert!(steered > 4.0 && straight < 0.35 * steered, "{steered} m aside, locked {straight} m");
}

/// Power past the tyres' grip spins the driven wheels and the engine with them, and gets the
/// car away slower than traction control does. The parking brake locks the rear wheels.
#[test]
fn power_spins_the_driven_wheels_and_the_parking_brake_locks_the_rear() {
    let _lock = settings_lock();
    let launch = |edits: &[(&str, f64)]| {
        let (mut world, mut car) = on_the_flat(edits, 0.0);
        let (mut most, mut rpm): (f64, f64) = (0.0, 0.0);
        for _ in 0..150 {
            car.pre_step(&mut world, 0.0, 1.0, 0.0, false, true);
            world.step_physics();
            let t = car.telemetry(&world);
            assert!(t.wheels[0].slip_mps == 0.0, "the front wheels are not driven");
            most = most.max(t.wheels[2].slip_mps);
            rpm = rpm.max(t.engine_rpm);
        }
        (car.forward_speed(&world), most, rpm)
    };
    let strong = [("tyre_slip", 1.0), ("power_hp", 600.0), ("torque_lb_ft", 600.0), ("front_torque_share", 0.0)];
    let (held, rolling, _) = launch(&strong);
    let (spun, slip, rpm) = launch(&[&strong[..], &[("traction_control", 0.0)]].concat());
    eprintln!("2.5 s at full power: {held:.1} m/s with traction control, {spun:.1} m/s spinning {slip:.1} m/s at {rpm:.0} rpm");
    assert_eq!(rolling, 0.0);
    assert!(slip > 3.0 && spun < 0.95 * held && rpm > 4000.0);

    let (mut world, mut car) = on_the_flat(&[("tyre_slip", 1.0)], 15.0);
    for _ in 0..30 {
        car.pre_step(&mut world, 0.0, 0.0, 0.0, true, true);
        world.step_physics();
    }
    let t = car.telemetry(&world);
    assert!((t.wheels[2].slip_mps + t.speed_mps).abs() < 0.5 && t.wheels[0].slip_mps == 0.0, "{t:?}");
}

/// The air presses the car on the road by its areas, and the wheels carry it.
#[test]
fn downforce_loads_the_wheels() {
    let _lock = settings_lock();
    let load = |areas: [f64; 2]| {
        let (mut world, mut car) = on_the_flat(&[], 0.0);
        settings::edit(settings::Car::Minivan.record(), &Fields::from([("downforce_area_m2".to_owned(), Value::Vector(areas.to_vec()))])).unwrap();
        for _ in 0..90 {
            let fall = world.physics.bodies[car.body].linvel().y;
            world.physics.bodies[car.body].set_linvel([0.0, fall, 40.0].into(), true);
            car.pre_step(&mut world, 0.0, 0.0, 0.0, false, true);
            world.step_physics();
        }
        let w = car.telemetry(&world).wheels;
        [w[0].load_n + w[1].load_n, w[2].load_n + w[3].load_n]
    };
    let (plain, pressed) = (load([0.0, 0.0]), load([1.0, 2.0]));
    let one = 0.5 * 1.225 * 40.0 * 40.0;
    for (i, want) in [one, 2.0 * one].into_iter().enumerate() {
        let got = pressed[i] - plain[i];
        assert!((got / want - 1.0).abs() < 0.12, "axle {i}: {got} N more, not {want}");
    }
}

/// Full throttle on the flat for `seconds`, 75 kg in the cabin: seconds to 60 mph, and the speed
/// at the end (mph). The car is set back 100 m at a time, as the street under it is short.
fn flat_out(car: settings::Car, seconds: usize) -> (Option<f64>, f64) {
    let mut world = CollisionWorld::new(Arc::new(Flat), Arc::new(BuildingSet::empty()), 1);
    let start = DVec3::new(8.0, 0.0, 0.0);
    world.load_blocking(start, 260.0);
    let mut car = Vehicle::spawn(&mut world, VehicleSpec::of(car, VehicleConfig { occupants_kg: 75, ..Default::default() }), start, 0.0);
    for _ in 0..90 {
        car.pre_step(&mut world, 0.0, 0.0, 1.0, false, true);
        world.step_physics();
    }
    let mph = |car: &Vehicle, world: &CollisionWorld| car.forward_speed(world) / 0.44704;
    let mut sixty = None;
    for tick in 1..=60 * seconds {
        car.pre_step(&mut world, 0.0, 1.0, 0.0, false, true);
        world.step_physics();
        if mph(&car, &world) >= 60.0 {
            sixty.get_or_insert(tick as f64 / 60.0);
        }
        let body = &mut world.physics.bodies[car.body];
        if body.translation().z > 100.0 {
            let back = body.translation() - rapier3d::prelude::Vector::Z * 100.0;
            body.set_translation(back, true);
        }
    }
    (sixty, mph(&car, &world))
}

/// The limiter holds a car just under its speed and leaves it alone well below.
#[test]
fn a_speed_limiter_holds_a_car_at_its_speed() {
    let _lock = settings_lock();
    let car = settings::Car::Minivan;
    let (free, top) = flat_out(car, 40);
    settings::edit(car.record(), &number("governed_mph", 62.0)).unwrap();
    let (held, limited) = flat_out(car, 40);
    assert!(top > 80.0 && (61.0..62.0).contains(&limited), "{top:.1} mph free, {limited:.1} with a limiter of 62");
    assert_eq!(free, held, "nothing changes on the way to 60 mph");
    let s = settings::of(car);
    assert_eq!(s.wheel_force(20.0, 0.34, false), VehicleSpec::of(car, Default::default()).tractive_force(20.0, false));
    assert!(s.wheel_force(30.0, 0.34, false) == 0.0 && s.wheel_force(5.0, 0.34, true) > 0.0, "none past it, and all of it in reverse");
}

/// `own_drive` off, a car that uses another's record has that one's engine and an edit of its own
/// still counts; on, each has its own. A body the player takes brings its own wheels.
#[test]
fn own_drive_gives_each_car_its_own_engine_and_wheels() {
    use eo_player::traffic::TrafficChassis;
    let _lock = settings_lock();
    let hp = |car| settings::of(car).power_hp;
    let (bus, van) = (settings::Car::CityBus, settings::Car::Van);
    let stock = hash(spec_values(&TrafficModel::CityBus.reference()));
    assert_eq!((hp(bus), settings::of(bus).governed_mph, settings::own_drive()), (hp(van), 0.0, false));
    settings::edit(van.record(), &number("power_hp", 300.0)).unwrap();
    assert_eq!(hp(bus), 300.0, "it has the van's");
    settings::edit(bus.record(), &number("power_hp", 500.0)).unwrap();
    assert_eq!((hp(bus), hp(van)), (500.0, 300.0), "but for its own edit");
    settings::undo().unwrap();
    settings::set_own_drive(true);
    let own = settings::of(bus);
    assert!(own.power_hp != 300.0 && own.governed_mph > 0.0 && own.gears.len() != settings::of(van).gears.len(), "{own:?}");
    while settings::undo().unwrap().is_some() {}
    assert_eq!(hash(spec_values(&TrafficModel::CityBus.reference())), stock, "off again: as before");

    let wheels = [[1.05, 4.0], [-1.05, 4.0], [0.95, -2.8], [-0.95, -2.8]];
    let mesh = TrafficChassis::Mesh { min: glam::Vec3::new(-1.27, 0.3, -6.2), max: glam::Vec3::new(1.27, 3.2, 6.2), wheels, wheel_radius: 0.48, cabin: None };
    let s = TrafficModel::CityBus.on_body(TrafficModel::CityBus.reference(), mesh);
    assert!((s.wheelbase - 6.8).abs() < 1e-5 && (s.wheel_radius - 0.48).abs() < 1e-6 && (s.length - 12.4).abs() < 1e-5, "{s:?}");
}

/// Each car with its own engine: the seconds to 60 mph and the top speed (mph) published for it or
/// for the nearest version of it; 0 where none was found. Sources: vehicles.json and Docs/VEHICLE-PHYSICS.md.
const PUBLISHED: [(settings::Car, f64, f64); 18] = {
    use settings::Car::*;
    [
        (Sedan, 8.9, 122.0),
        (SedanLuxe, 6.8, 124.0),
        (Hatchback, 10.1, 0.0),
        (HatchbackSport, 6.8, 143.0),
        (Van, 0.0, 97.0),
        (WorkshopCoupe, 0.0, 0.0),
        (Wagon, 5.3, 130.0),
        (Coupe, 5.4, 140.0),
        (MidEngineCoupe, 3.7, 188.0),
        (CompactSuv, 0.0, 114.0),
        (FullSizeSuv, 0.0, 115.0),
        (Minivan, 9.0, 0.0),
        (Pickup, 7.6, 103.0),
        (Taxi, 9.1, 105.0),
        (PatrolSedan, 5.7, 149.0),
        (PatrolSuv, 7.8, 133.0),
        (BoxTruck, 0.0, 75.0),
        (CityBus, 0.0, 65.0),
    ]
};

#[test]
fn own_drive_reaches_each_cars_published_speeds() {
    let _lock = settings_lock();
    settings::set_own_drive(true);
    let runs: Vec<_> = std::thread::scope(|s| {
        let jobs: Vec<_> = PUBLISHED.iter().map(|&p| s.spawn(move || (p, settings::of(p.0).power_hp, flat_out(p.0, 150)))).collect();
        jobs.into_iter().map(|j| j.join().unwrap()).collect()
    });
    while settings::undo().unwrap().is_some() {}
    println!("{:<16} {:>5} {:>8} {:>10} {:>8} {:>10}", "car", "hp", "0-60 s", "published", "top mph", "published");
    let mut far = Vec::new();
    for ((car, sixty, top), hp, (took, reached)) in runs {
        let took = took.unwrap_or(f64::INFINITY);
        println!("{:<16} {hp:>5} {took:>8.1} {sixty:>10} {reached:>8.1} {top:>10}", format!("{car:?}"));
        // The cars all have the sedan's tyres and shift times but for a few, so this is wide.
        if sixty > 0.0 && !(0.75..1.3).contains(&(took / sixty)) {
            far.push(format!("{car:?} {took:.1} s to 60 mph, published {sixty}"));
        }
        if top > 0.0 && (reached / top - 1.0).abs() > 0.03 {
            far.push(format!("{car:?} {reached:.1} mph, published {top}"));
        }
    }
    assert!(far.is_empty(), "{far:?}");
}

/// A gearbox and a torque curve of another length, and a rack that gives less at speed.
#[test]
fn a_new_gearbox_torque_curve_and_steering_curve_take_effect() {
    let _lock = settings_lock();
    let id = settings::Car::Wagon.record();
    let list = |name: &str, v: &[f64]| Fields::from([(name.to_owned(), Value::Vector(v.to_vec()))]);
    let mut fields = list("gears", &[4.0, 2.0]);
    fields.extend(list("torque_curve", &[0.0, 0.5, 2000.0, 1.0, 5000.0, 1.0, 6000.0, 0.8]));
    fields.extend(list("steering_curve", &[10.0, 1.0, 30.0, 0.25]));
    settings::edit(id, &fields).unwrap();
    let s = settings::of(settings::Car::Wagon);
    settings::undo().unwrap();
    let peak = 175.0 * 1.35581795;
    for (rpm, share) in [(0.0, 0.5), (1000.0, 0.75), (3000.0, 1.0), (5500.0, 0.9), (6350.0, 0.0)] {
        assert!((s.torque_nm(rpm) / peak - share).abs() < 1e-9, "{rpm} rpm: {}", s.torque_nm(rpm) / peak);
    }
    assert_eq!((s.gears.len(), s.steering_curve.at(5.0), s.steering_curve.at(20.0), s.steering_curve.at(50.0)), (2, 1.0, 0.625, 0.25));
    assert_eq!(settings::of(settings::Car::Wagon).gears.len(), 6);
}

const SPECS: [u64; 21] = [
    0x40c108cf6027e944, 0x56516fa722459038, 0x5fa8411eb35ac0f9, 0x40c108cf6027e944,
    0x56516fa722459038, 0x5fa8411eb35ac0f9, 0xd0250df6b6454da8, 0xa3472ba2f5e37cbd,
    0x1ffc7e43ca03f75a, 0xa9fa3421fc40a658, 0xea31e8a50659d226, 0xee1468a88e16598d,
    0xf377ae5fec2f1930, 0x9a06c7c57ec8741d, 0xcdc24b59b7ecca07, 0xd0250df6b6454da8,
    0xa3472ba2f5e37cbd, 0x1ffc7e43ca03f75a, 0xcaed4d32294b1900, 0x8be4bff0a946d88a,
    0xd3ff527f9f53c9eb,
];
const DRIVES: [u64; 7] = [
    0x1348fed4da68fb88, 0x1348fed4da68fb88, 0x62f2b49350180543, 0xf7eed1405475e670,
    0xf74f180c72a9b7cc, 0x62f2b49350180543, 0x1928be5ab02307b3,
];
// Traffic uses its own engines in play. Recorded at 5eab7b9b8 with the play switches.
const TRAFFIC: [u64; 12] = [
    0xddd066cd4df7affc, 0xf04a8c7d020a2efe, 0xadd8b1c4f567f2e9, 0xb6ed23d7c9bad4a0,
    0x80b534bad2911bb3, 0xd41739072ca6c3a6, 0x72277c0184f9b20e, 0x258ac37c9facb73a,
    0xd8f32a73064a9dd4, 0xedf6c3f6701addf0, 0x25628d567c256c21, 0xd4d76380d0f861ce,
];
