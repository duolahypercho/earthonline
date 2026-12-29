//! (`Player::camera_feel`, eo-app `--camera-feel`, `--no-camera-shake`) The drive camera's
//! heading lag, anchor spring and look-ahead, and trauma shake fed by the steps' hard landings
//! and vehicle impacts (camera.rs `feel`). Off, the cameras are the port's, bit for bit.
use eo_player::camera::{self, DriveCameraVehicle, feel::FeelSwitches};
use eo_player::player::WorldProbe;
use eo_player::world::layer;
use eo_player::{BuildingSet, CameraView, CollisionWorld, GroundProvider, Mode, Player, StepInput};
use glam::DVec3;
use std::sync::Arc;

struct Flat;
impl GroundProvider for Flat {
    fn ground_y(&self, _: f64, _: f64) -> f64 {
        0.0
    }
}

const OFF: FeelSwitches = FeelSwitches { on: false, no_shake: false };
const ON: FeelSwitches = FeelSwitches { on: true, no_shake: false };
const NO_SHAKE: FeelSwitches = FeelSwitches { on: true, no_shake: true };
const ASPECT: f64 = 16.0 / 9.0;
/// Frame times like the hyper play look's (ms), cycled (as tests/step_blend.rs).
const FRAMES_MS: [f64; 16] = [13.9, 13.2, 14.6, 9.0, 18.6, 13.9, 12.8, 15.1, 13.9, 23.0, 11.4, 13.7, 16.7, 8.3, 14.2, 13.9];

fn flat_world(at: DVec3, radius: f64) -> CollisionWorld {
    let mut world = CollisionWorld::new(Arc::new(Flat), Arc::new(BuildingSet::empty()), 1);
    world.load_blocking(at, radius);
    world
}

fn bits(v: &CameraView) -> [u64; 9] {
    [v.eye.x, v.eye.y, v.eye.z, v.forward.x, v.forward.y, v.forward.z, v.fov_deg, v.roll, f64::from(u8::from(v.body_visible))].map(f64::to_bits)
}

/// The drive camera the port draws (camera.rs `DriveCamera::pose`, then the collision ray), for
/// the frame about to be drawn: what `--camera-feel` off must give.
fn legacy_drive_view(player: &Player, world: &CollisionWorld, i: usize) -> CameraView {
    let (_, rot) = player.drawn_vehicle_pose(i, world);
    let datum = player.drawn_vehicle_datum(i, world);
    let v = &player.vehicles[i];
    let cv = DriveCameraVehicle { length_m: v.spec.length, width_m: v.spec.width, height_m: v.spec.height, datum, rotation: rot };
    let dir = rot * DVec3::Z;
    let pose = player.drive_cam.clone().pose(datum, dir.x.atan2(dir.z), v.forward_speed(world), Some(&cv), ASPECT);
    let mut probe = WorldProbe { world, exclude: Some(v.body), filter: layer::WORLD | layer::STREET | layer::BOAT | layer::VEHICLE };
    let lens = camera::resolve_camera_collision(&mut probe, pose.pivot, pose.position, camera::drive::MIN_STANDOFF, true);
    CameraView { eye: lens.position, forward: pose.look_dir, fov_deg: pose.fov_deg, body_visible: true, roll: 0.0 }
}

/// A car at the origin heading +Z, entered and settled; with `parked_ahead`, a second car parked
/// that far up the road in its path.
fn car_player(feel: FeelSwitches, parked_ahead: Option<f64>) -> (Player, CollisionWorld) {
    let mut world = flat_world(DVec3::new(0.0, 0.0, 60.0), 260.0);
    let mut player = Player::new(DVec3::new(3.0, 0.0, 0.0), 0.0);
    player.step_blend = true;
    player.camera_feel = feel;
    let car = player.spawn_vehicle(&mut world, 0.0, 0.0, 0.0);
    if let Some(z) = parked_ahead {
        player.spawn_vehicle(&mut world, 0.0, z, 0.0);
    }
    player.enter_vehicle(car);
    for _ in 0..120 {
        player.fixed_step(&mut world, &StepInput { handbrake: true, ..Default::default() });
    }
    (player, world)
}

/// The scripted drive: off the line, a long left bend, a right flick, then braking.
fn drive_input(t: f64) -> StepInput {
    match t {
        t if t < 2.0 => StepInput { throttle: 0.7, ..Default::default() },
        t if t < 4.5 => StepInput { throttle: 0.35, steer: 0.8, ..Default::default() },
        t if t < 5.5 => StepInput { throttle: 0.2, steer: -0.6, ..Default::default() },
        _ => StepInput { brake: 0.8, ..Default::default() },
    }
}

/// `--camera-feel` off: the drive camera of every drawn frame of a scripted drive (uneven frame
/// times, the drawn car between steps) is the port's pose and collision ray, bit for bit. On,
/// the same drive draws a different camera: the boom trails the bend, the aim leads.
#[test]
fn camera_feel_off_drive_camera_is_the_legacy_camera_bit_for_bit() {
    let (mut off, mut off_world) = car_player(OFF, None);
    let (mut on, mut on_world) = car_player(ON, None);
    let (mut t, mut frames, mut most_apart, mut most_lag) = (0.0, 0, 0.0f64, 0.0f64);
    while t < 6.5 {
        let dt = FRAMES_MS[frames % FRAMES_MS.len()] / 1e3;
        t += dt;
        let input = drive_input(t);
        off.advance(&mut off_world, &input, dt);
        on.advance(&mut on_world, &input, dt);
        let want = legacy_drive_view(&off, &off_world, 0);
        let got = off.camera(&off_world, dt, ASPECT);
        assert_eq!(bits(&got), bits(&want), "frame {frames} at {t:.3} s: --camera-feel off left the port's camera");
        let plain = legacy_drive_view(&on, &on_world, 0);
        let felt = on.camera(&on_world, dt, ASPECT);
        assert_eq!(off.vehicles[0].datum(&off_world), on.vehicles[0].datum(&on_world), "the camera never touches the physics");
        most_apart = most_apart.max(felt.eye.distance(plain.eye));
        let car = on.drawn_vehicle_datum(0, &on_world);
        let yaw = on.vehicles[0].yaw(&on_world);
        let boom = (car.x - felt.eye.x).atan2(car.z - felt.eye.z);
        most_lag = most_lag.max(((yaw - boom).sin().atan2((yaw - boom).cos())).abs());
        frames += 1;
    }
    eprintln!("{frames} frames: off = the port's camera bit for bit; on: lens up to {most_apart:.2} m from it, boom up to {:.1} deg behind the car's heading", most_lag.to_degrees());
    assert!(most_apart > 0.5 && most_lag.to_degrees() > 5.0, "--camera-feel on changes the drive camera: {most_apart} m, {} deg", most_lag.to_degrees());
}

/// One body dropped from `drop_m` on flat ground, its camera drawn every frame (and a standing
/// jump first): the views and the shake's trauma per frame.
fn landing(feel: FeelSwitches, drop_m: f64) -> (Vec<CameraView>, Vec<f64>) {
    let mut world = flat_world(DVec3::ZERO, 60.0);
    let mut player = Player::new(DVec3::ZERO, 0.4);
    player.step_blend = true;
    player.camera_feel = feel;
    for _ in 0..30 {
        player.fixed_step(&mut world, &StepInput::default());
    }
    let (mut views, mut trauma) = (vec![], vec![]);
    for f in 0..300 {
        let dt = FRAMES_MS[f % FRAMES_MS.len()] / 1e3;
        let input = StepInput { jump: f == 5, ..Default::default() };
        if f == 90 {
            player.character.stand_at(DVec3::new(0.0, drop_m, 0.0));
        }
        player.advance(&mut world, &input, dt);
        views.push(player.camera(&world, dt, ASPECT));
        trauma.push(player.camera_trauma());
    }
    (views, trauma)
}

/// (`--camera-feel`) A hard landing on foot shakes the camera, the shake decays to nothing within
/// 0.8 s and leaves the camera exactly as it would be without it; a standing jump never shakes;
/// `--no-camera-shake` (and the switch off) give no shake at all, bit for bit.
#[test]
fn camera_feel_hard_landing_shakes_then_decays_and_no_camera_shake_stops_it() {
    let drop = 5.0;
    let (off, off_trauma) = landing(OFF, drop);
    let (on, on_trauma) = landing(ON, drop);
    let (calm, calm_trauma) = landing(NO_SHAKE, drop);
    assert!(off_trauma.iter().chain(&calm_trauma).all(|&t| t == 0.0), "no trauma is measured with the shake off");
    for (f, (a, b)) in off.iter().zip(&calm).enumerate() {
        assert_eq!(bits(a), bits(b), "frame {f}: --no-camera-shake gives the camera without shake, bit for bit");
    }
    // the jump at frame 5 lands well before the drop at frame 90: no trauma, the same camera
    assert!(on_trauma[..90].iter().all(|&t| t == 0.0), "a standing jump never shakes: {:?}", &on_trauma[..90]);
    for f in 0..90 {
        assert_eq!(bits(&on[f]), bits(&off[f]), "frame {f}: no trauma, no shake");
    }
    let landed = on_trauma.iter().position(|&t| t > 0.0).expect("the drop adds trauma");
    let peak = on_trauma[landed];
    // the floor met at about sqrt(2 g h): a 5 m drop is (5 - 1) / (6.1 - 1) of full trauma
    let want = camera::feel::landing_trauma((2.0 * eo_player::tuning::GRAVITY_MPS2 * drop).sqrt());
    eprintln!("5 m drop: lands at frame {landed}, trauma {peak:.3} (sqrt(2 g h) gives {want:.3})");
    assert!((peak - want).abs() < 0.06, "trauma {peak} for a 5 m drop, want about {want}");
    let shaken: Vec<usize> = (landed..landed + 20).filter(|&f| bits(&on[f]) != bits(&off[f])).collect();
    assert!(shaken.len() >= 18, "the frames after the landing shake: {shaken:?}");
    let most_roll = (landed..landed + 30).map(|f| on[f].roll.abs()).fold(0.0f64, f64::max);
    assert!(most_roll > 0.002 && most_roll <= camera::feel::MAX_ROLL_RAD, "rolls up to {most_roll} rad");
    // trauma falls to zero in 1 / 1.25 = 0.8 s, about 57 frames of ~14 ms; then exactly the calm camera
    let gone = on_trauma[landed..].iter().position(|&t| t == 0.0).map(|n| n + landed).expect("the trauma decays to zero");
    eprintln!("trauma gone at frame {gone} ({} frames after landing)", gone - landed);
    assert!(gone - landed <= 62, "gone {} frames after landing", gone - landed);
    for f in gone + 1..on.len() {
        assert_eq!(bits(&on[f]), bits(&off[f]), "frame {f}: the decayed shake leaves the camera as it was");
    }
}

/// (`--camera-feel`) A car driven into a parked car: the impact adds trauma (no trauma while it
/// launches at full throttle before), the trauma decays to zero, and then the camera is the
/// `--no-camera-shake` one, bit for bit; `--no-camera-shake` measures and shakes nothing.
#[test]
fn camera_feel_vehicle_impact_adds_trauma_that_decays_to_zero() {
    let run = |feel: FeelSwitches| {
        let (mut player, mut world) = car_player(feel, Some(32.0));
        let (mut views, mut trauma, mut speed) = (vec![], vec![], vec![]);
        // The geared sedan reaches the parked car around frame 232. Record
        // at least another second to check decay and the subsequent calm view.
        for f in 0..330 {
            let dt = 1.0 / 60.0;
            player.advance(&mut world, &StepInput { throttle: if f < 150 { 1.0 } else { 0.0 }, ..Default::default() }, dt);
            views.push(player.camera(&world, dt, ASPECT));
            trauma.push(player.camera_trauma());
            speed.push(player.vehicles[0].forward_speed(&world));
        }
        assert_eq!(player.mode, Mode::Driving(0));
        (views, trauma, speed)
    };
    let (on, on_trauma, speed) = run(ON);
    let (calm, calm_trauma, _) = run(NO_SHAKE);
    assert!(calm_trauma.iter().all(|&t| t == 0.0));
    let hit = on_trauma.iter().position(|&t| t > 0.0).expect("the impact adds trauma");
    let before = speed[hit - 1];
    eprintln!("impact at frame {hit}: {before:.1} m/s -> {:.1} m/s, trauma {:.3}", speed[hit], on_trauma[hit]);
    assert!(before > 8.0, "it hit at speed ({before} m/s), launching at full throttle without trauma");
    assert!(on_trauma[hit] > 0.25, "trauma {} from a {before:.1} m/s impact", on_trauma[hit]);
    assert!((hit..hit + 10).any(|f| bits(&on[f]) != bits(&calm[f])), "the impact shakes the camera");
    let gone = on_trauma[hit..].iter().position(|&t| t == 0.0).map(|n| n + hit).expect("the trauma decays to zero");
    assert!(gone - hit <= 60, "gone {} frames after the impact", gone - hit);
    for f in gone + 1..on.len() {
        if on_trauma[f] == 0.0 {
            assert_eq!(bits(&on[f]), bits(&calm[f]), "frame {f}: no trauma left, no shake left");
        }
    }
}

/// (`--camera-feel`) The trauma allowance holds against everything a car does on its own: full
/// throttle from rest, full braking from speed and a handbrake turn add no trauma.
#[test]
fn camera_feel_launch_braking_and_handbrake_add_no_trauma() {
    let (mut player, mut world) = car_player(ON, None);
    let body = player.vehicles[0].body;
    let vel = |world: &CollisionWorld| DVec3::from_array(world.physics.bodies[body].linvel().to_array().map(f64::from));
    let (mut most_dv, mut top, mut most_strike) = (0.0f64, 0.0f64, 0.0f64);
    let mut last = vel(&world);
    let mut last_wheels = wheel_lengths(&player);
    // Give the geared sedan six seconds to build speed before the brake test.
    for step in 0..1020 {
        let input = match step {
            s if s < 360 => StepInput { throttle: 1.0, ..Default::default() },
            s if s < 520 => StepInput { brake: 1.0, ..Default::default() },
            s if s < 580 => StepInput { throttle: 1.0, ..Default::default() },
            s if s < 760 => StepInput { handbrake: true, steer: 1.0, throttle: 0.4, ..Default::default() },
            s if s < 880 => StepInput { throttle: 1.0, steer: -1.0, ..Default::default() },
            _ => StepInput { brake: 1.0, steer: 1.0, ..Default::default() },
        };
        player.fixed_step(&mut world, &input);
        let v = vel(&world);
        let wheels = wheel_lengths(&player);
        let step_m = wheels.iter().zip(&last_wheels).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max);
        let strike = camera::feel::wheel_strike_speed(step_m, player.vehicles[0].spec.wheel_radius, player.vehicles[0].forward_speed(&world), 1.0 / 60.0);
        most_strike = most_strike.max(strike);
        most_dv = most_dv.max((v - last).with_y(0.0).length());
        top = top.max(v.length());
        last = v;
        last_wheels = wheels;
        assert_eq!(player.camera_trauma(), 0.0, "step {step}: {input:?} at {:.1} m/s added trauma", v.length());
    }
    let allowance = camera::feel::TYRE_ALLOWANCE_G * eo_player::tuning::GRAVITY_MPS2 / 60.0;
    eprintln!(
        "launch, braking, handbrake, full-lock turns up to {top:.1} m/s: largest speed change in a step {most_dv:.3} m/s (allowance {allowance:.3}); fastest wheel against the body {most_strike:.3} m/s (free below {})",
        camera::feel::WHEEL_FREE_MPS
    );
    assert!(top > 20.0 && most_dv > 0.05 && most_dv < allowance);
    assert!(most_strike < camera::feel::WHEEL_FREE_MPS);
}

/// The driven car's suspension lengths (all four wheels on the ground in these tests).
fn wheel_lengths(player: &Player) -> Vec<f64> {
    player.vehicles[0].controller.wheels().iter().map(|w| f64::from(w.raycast_info().suspension_length)).collect()
}

/// A carriageway at y = 0 for x < 10 and a walk a standard SF kerb higher beyond it, the kerb
/// face at x = 10 (as tests/smooth_curb_step.rs builds its street).
struct KerbStreet {
    kerb_m: f64,
}

impl GroundProvider for KerbStreet {
    fn ground_y(&self, _: f64, _: f64) -> f64 {
        -0.05
    }
    fn surface_tile(&self, key: eo_player::TileKey) -> Option<eo_player::SurfaceMesh> {
        if key.x != 0 || key.z != 0 {
            return None;
        }
        let q = |a: [f64; 3], b: [f64; 3], c: [f64; 3], d: [f64; 3]| [[a, b, c], [a, c, d]];
        let h = self.kerb_m;
        let mut s = eo_player::SurfaceMesh::default();
        for i in 0..16 {
            let (za, zb) = (-24.0 + 3.0 * i as f64, -21.0 + 3.0 * i as f64);
            s.street.extend(q([-80.0, 0.0, za], [-80.0, 0.0, zb], [10.0, 0.0, zb], [10.0, 0.0, za]));
            s.street.extend(q([10.0, h, za], [10.0, h, zb], [80.0, h, zb], [80.0, h, za]));
            s.barrier.extend(q([10.0, 0.0, za], [10.0, 0.0, zb], [10.0, h, zb], [10.0, h, za]));
        }
        Some(s)
    }
}

/// (`--camera-feel`) Mounting a kerb at town speed is a small jolt: a little trauma, far below a
/// crash's, so the view gives a short small shake.
#[test]
fn camera_feel_kerb_strike_adds_a_small_trauma() {
    let paths = eo_data::DataPaths::discover().expect("data paths");
    let kerb_m = eo_data::CaStandards::load(&paths).expect("CA standards").metric("curb-height-sf-standard").expect("curb height");
    let mut world = CollisionWorld::new(Arc::new(KerbStreet { kerb_m }), Arc::new(BuildingSet::empty()), 1);
    world.load_blocking(DVec3::new(0.0, 0.0, 0.0), 120.0);
    let yaw = std::f64::consts::FRAC_PI_2; // along +X, square to the kerb
    let mut player = Player::new(DVec3::new(-40.0, 0.0, 3.0), yaw);
    player.camera_feel = ON;
    let car = player.spawn_vehicle(&mut world, -40.0, 0.0, yaw);
    player.enter_vehicle(car);
    for _ in 0..120 {
        player.fixed_step(&mut world, &StepInput { handbrake: true, ..Default::default() });
    }
    let (mut struck, mut most) = (None, 0.0f64);
    let body = player.vehicles[0].body;
    let vel = |world: &CollisionWorld| DVec3::from_array(world.physics.bodies[body].linvel().to_array().map(f64::from));
    let (mut last, mut most_dvy, mut most_dvh, mut last_x, mut top_y, mut most_strike) = (vel(&world), 0.0f64, 0.0f64, 0.0, f64::MIN, 0.0f64);
    let mut last_wheels = wheel_lengths(&player);
    for step in 0..600 {
        let speed = player.vehicles[0].forward_speed(&world);
        let input = StepInput { throttle: if speed < 7.0 { 0.6 } else { 0.0 }, brake: if speed > 8.0 { 0.3 } else { 0.0 }, ..Default::default() };
        player.fixed_step(&mut world, &input);
        let d = player.vehicles[0].datum(&world);
        let v = vel(&world);
        let wheels = wheel_lengths(&player);
        if (5.0..16.0).contains(&d.x) {
            most_dvy = most_dvy.max((v.y - last.y).abs());
            most_dvh = most_dvh.max((v - last).with_y(0.0).length());
            top_y = top_y.max(d.y);
            let step_m = wheels.iter().zip(&last_wheels).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max);
            most_strike = most_strike.max(camera::feel::wheel_strike_speed(step_m, player.vehicles[0].spec.wheel_radius, speed, 1.0 / 60.0));
        }
        last = v;
        last_wheels = wheels;
        last_x = d.x;
        if struck.is_none() && player.camera_trauma() > 0.0 {
            struck = Some((step, d.x, speed));
        }
        most = most.max(player.camera_trauma());
        if d.x > 16.0 {
            break;
        }
    }
    eprintln!("kerb {kerb_m:.3} m: first trauma {struck:?} (step, datum x, speed m/s), most {most:.3}; at the kerb the largest step change: vertical {most_dvy:.3} m/s, horizontal {most_dvh:.3} m/s, a wheel against the body {most_strike:.2} m/s; datum up to y {top_y:.3}, ended at x {last_x:.1}");
    let (_, x, speed) = struck.expect("the kerb adds trauma");
    assert!((7.0..13.0).contains(&x) && speed > 5.0, "at the kerb (x {x:.2} m) at town speed ({speed:.1} m/s)");
    assert!(most < 0.35, "a kerb is a small jolt: trauma {most:.3}");
}

/// The same drive with a crash at its end, drawn at 30, 60 and 144 fps (inputs held per 1/6 s,
/// so every rate steps the same physics): at each 1/6 s the camera (lag, lead, anchor and shake)
/// is the same within a few millimetres and a tenth of a degree.
#[test]
fn camera_feel_play_camera_is_frame_rate_independent() {
    let run = |fps: f64| -> (Vec<CameraView>, f64) {
        let (mut player, mut world) = car_player(ON, None);
        let mut out = vec![];
        let frames = (6.0 * fps).round() as usize;
        let per_sample = (fps / 6.0).round() as usize;
        // the camera stands behind the car before it moves off (a first frame later would begin
        // from a speed already gained, more of it at 30 fps)
        player.camera(&world, 1.0 / fps, ASPECT);
        let mut most_trauma = 0.0f64;
        for f in 1..=frames {
            let t = f as f64 / fps;
            // the input of the 1/6 s the frame ends in, so a step's input never depends on the rate
            let segment = ((t - 1e-9) * 6.0).floor() / 6.0;
            let input = match segment {
                s if s < 2.0 => StepInput { throttle: 0.8, ..Default::default() },
                s if s < 3.0 => StepInput { throttle: 0.4, steer: 0.5, ..Default::default() },
                s if s < 4.0 => StepInput { throttle: 0.6, steer: -0.5, ..Default::default() },
                _ => StepInput { throttle: 0.6, ..Default::default() },
            };
            player.advance(&mut world, &input, 1.0 / fps);
            if f == (4.0 * fps).round() as usize {
                // a car parked 22 m up the road the car now heads along (the same at every rate:
                // a whole number of steps has run)
                let at = player.vehicles[0].datum(&world);
                let yaw = player.vehicles[0].yaw(&world);
                player.spawn_vehicle(&mut world, at.x + 22.0 * yaw.sin(), at.z + 22.0 * yaw.cos(), yaw);
            }
            let view = player.camera(&world, 1.0 / fps, ASPECT);
            most_trauma = most_trauma.max(player.camera_trauma());
            if f % per_sample == 0 {
                out.push(view);
            }
        }
        (out, most_trauma)
    };
    let ((a, ta), (b, tb), (c, tc)) = (run(30.0), run(60.0), run(144.0));
    assert_eq!((a.len(), b.len(), c.len()), (36, 36, 36));
    // (read at each frame's end: at 30 fps a frame holds two steps, so a crash on its first step
    // shows one step of decay)
    eprintln!("most trauma at 30/60/144 fps: {ta:.3} / {tb:.3} / {tc:.3}");
    assert!(ta > 0.5 && tb > 0.5 && tc > 0.5, "the crash shakes at every rate");
    let (mut worst_m, mut worst_deg, mut worst_roll) = (0.0f64, 0.0f64, 0.0f64);
    for i in 0..b.len() {
        for (other, fps) in [(&a, 30), (&c, 144)] {
            let d = other[i].eye.distance(b[i].eye);
            let ang = other[i].forward.angle_between(b[i].forward).to_degrees();
            let roll = (other[i].roll - b[i].roll).abs().to_degrees();
            worst_m = worst_m.max(d);
            worst_deg = worst_deg.max(ang);
            worst_roll = worst_roll.max(roll);
            assert!(d < 0.03 && ang < 0.3 && roll < 0.05, "{} s at {fps} fps: lens {d:.4} m, aim {ang:.3} deg, roll {roll:.4} deg from 60 fps", (i + 1) as f64 / 6.0);
        }
    }
    eprintln!("30/144 fps vs 60 fps over 6 s: lens within {worst_m:.4} m, aim within {worst_deg:.4} deg, roll within {worst_roll:.5} deg");
}
