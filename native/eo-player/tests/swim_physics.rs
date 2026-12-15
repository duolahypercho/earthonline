//! The swimmer's switches (eo-player swim.rs): `--swim-entry` keeps swimming
//! with hysteresis and blends the camera, `--swim-waves` floats the body on
//! the drawn sea without jitter, `--swim-current` lets the Golden Gate's tide
//! carry it, `--swim-surge` lets a surf push it; with none on, the swim is
//! the one before them, step for step.

use eo_player::harbour::{self, Sea};
use eo_player::swim::{RockField, SurfAt, Surge, SwimOptions};
use eo_player::world::{BuildingSet, CollisionWorld, GroundProvider};
use eo_player::{Player, StepInput};
use eo_water::field::{ShoreField, to_half_three};
use eo_water::waves;
use glam::DVec3;
use std::sync::Arc;

const SEA: f64 = eo_water::SEA_LEVEL_Y;

/// A beach along x: dry above z = 0, the bed falling 1 m in 20 (z south, seaward) to 12 m.
struct Beach {
    origin: [f64; 2],
}
impl Beach {
    fn floor(&self, x: f64, z: f64) -> f64 {
        let _ = x;
        SEA + 0.5 - ((z - self.origin[1]) / 20.0).clamp(0.0, 12.5)
    }
}
impl GroundProvider for Beach {
    fn ground_y(&self, x: f64, z: f64) -> f64 {
        self.floor(x, z)
    }
    fn water_column(&self, x: f64, z: f64) -> Option<(f64, f64)> {
        let f = self.floor(x, z);
        (f < SEA).then_some((f, SEA))
    }
}

/// Deep water everywhere (the channel): 90 m.
struct Deep;
impl GroundProvider for Deep {
    fn ground_y(&self, _: f64, _: f64) -> f64 {
        SEA - 90.0
    }
    fn water_column(&self, _: f64, _: f64) -> Option<(f64, f64)> {
        Some((SEA - 90.0, SEA))
    }
}

fn world(g: impl GroundProvider + 'static, at: DVec3) -> CollisionWorld {
    let mut w = CollisionWorld::new(Arc::new(g), Arc::new(BuildingSet::empty()), 1);
    w.lockstep = true;
    w.load_blocking(at, 64.0);
    w
}

/// Open water: the shore field's signed distance is 1 km everywhere (the sea's full waves).
fn open_sea() -> Arc<Sea> {
    let (w, h) = (9usize, 9usize);
    let half = (0..w * h).flat_map(|_| [to_half_three(1000.0), to_half_three(0.0)]).collect();
    let field = Arc::new(ShoreField { origin: [-20000.0, -20000.0], size: [40000.0, 40000.0], width: w, height: h, half, range: [0.0, 1000.0], beach_texels: 0, bake_ms: 0.0 });
    // the afternoon westerly: Hs about 0.6 m on the bay, the Pacific's swell outside
    let plan = waves::Plan::new(&waves::sea_state(16.0, [0.0, 0.0], 0.0));
    Sea::new(Arc::new(eo_water::sea::SeaField::new(&plan)), field as Arc<dyn harbour::ShoreLookup>)
}

fn step(p: &mut Player, w: &mut CollisionWorld, input: StepInput, n: usize) -> Vec<DVec3> {
    (0..n)
        .map(|_| {
            w.ensure_step_tiles(p.character.feet());
            p.fixed_step(w, &input);
            p.character.feet()
        })
        .collect()
}

fn forward() -> StepInput {
    StepInput { move_y: 1.0, ..Default::default() }
}

#[test]
fn drift_does_not_start_a_stroke_and_a_swimmer_glides_after_a_pull() {
    let k = eo_water::ground_scale();
    let at = DVec3::new(-5310.3664 * k, SEA - 1.1, -4556.6784 * k);
    let mut w = world(Deep, at);
    let mut p = Player::new(at, 0.0);
    p.swim_options = SwimOptions::local_play();
    p.tide_mps = 1.2;
    step(&mut p, &mut w, StepInput::default(), 180);
    assert!(p.swim.active && p.character.feet().x > at.x + 1.0);
    assert_eq!(p.swim.effort, 0.0);
    assert_eq!(p.swim.stroke, DVec3::ZERO);
    p.tide_mps = 0.0;
    step(&mut p, &mut w, forward(), 1);
    let first = p.swim.stroke.length();
    step(&mut p, &mut w, forward(), 240);
    let speed = p.swim.stroke.length();
    assert!(first > 0.0 && first < 0.2 && speed > 1.0 && speed < 1.7);
    let release = p.character.feet();
    step(&mut p, &mut w, StepInput::default(), 30);
    assert!((p.character.feet() - release).length() > 0.1);
    assert!(p.swim.stroke.length() < speed);
    step(&mut p, &mut w, StepInput::default(), 600);
    assert!(p.swim.stroke.length() < 0.1);
}

#[test]
fn a_floating_car_drifts_in_both_directions_before_it_floods() {
    use eo_player::vehicle::VehicleModel;
    let k = eo_water::ground_scale();
    let at = DVec3::new(-5310.3664 * k, SEA, -4556.6784 * k);
    for tide in [1.2, -1.2] {
        let mut w = world(Deep, at);
        let mut p = Player::new(at, 0.0);
        p.swim_options = SwimOptions::local_play();
        p.tide_mps = tide;
        p.spawn_config.model = VehicleModel::Sedan;
        let i = p.spawn_vehicle(&mut w, at.x, at.z, 0.0);
        p.enter_vehicle(i);
        let body = p.vehicles[i].body;
        w.physics.bodies[body].set_translation(at.as_vec3().to_array().into(), true);
        for _ in 0..240 {
            p.fixed_step(&mut w, &StepInput::default());
        }
        let delta = p.position(&w) - at;
        assert!(delta.x * tide.signum() > 0.4 && delta.y > -2.0, "{tide}: {delta:?}");
    }
}

#[test]
fn without_a_switch_the_swim_is_as_before() {
    // the same inputs with the options all off and with a sea and a tide set: the same feet
    let start = DVec3::new(0.0, SEA - 4.0, 120.0);
    let run = |extra: bool| {
        let mut w = world(Beach { origin: [0.0, 0.0] }, start);
        let mut p = Player::new(start, std::f64::consts::PI);
        if extra {
            p.set_swim_water(open_sea(), 100.0);
            p.tide_mps = 1.5;
        }
        let mut out = step(&mut p, &mut w, StepInput { jump: true, ..Default::default() }, 200);
        out.extend(step(&mut p, &mut w, forward(), 1500));
        out
    };
    assert_eq!(run(false), run(true));
}

#[test]
fn a_wader_does_not_flip_between_swimming_and_walking() {
    // walk seaward down the beach into the water, then swim back to the sand
    let start = DVec3::new(0.0, SEA + 0.5, -4.0);
    let flips = |options: SwimOptions| {
        let mut w = world(Beach { origin: [0.0, 0.0] }, start);
        let mut p = Player::new(start, 0.0); // facing +z, seaward
        p.swim_options = options;
        let (mut changes, mut last, mut swam) = (0, false, false);
        let mut go = |p: &mut Player, w: &mut CollisionWorld, yaw: f64, n: usize| {
            p.yaw = yaw;
            for _ in 0..n {
                w.ensure_step_tiles(p.character.feet());
                p.fixed_step(w, &forward());
                let s = p.is_swimming(w);
                changes += usize::from(s != last);
                swam |= s;
                last = s;
            }
        };
        go(&mut p, &mut w, 0.0, 40 * 60);
        go(&mut p, &mut w, std::f64::consts::PI, 60 * 60);
        assert!(swam && !p.is_swimming(&w), "the route swims and walks out");
        changes
    };
    // in, out: two changes with the entry fix (and no more than a few without it)
    assert_eq!(flips(SwimOptions { entry: true, ..Default::default() }), 2);
}

#[test]
fn a_swimmer_who_starts_swimming_floats_up_smoothly() {
    // a wader at the threshold: the body rises to the float's level, never more than a stroke a step
    let start = DVec3::new(0.0, SEA + 0.5, -4.0);
    let mut w = world(Beach { origin: [0.0, 0.0] }, start);
    let mut p = Player::new(start, 0.0);
    p.swim_options = SwimOptions { entry: true, ..Default::default() };
    let mut entered = None;
    for i in 0..(30 * 60) {
        w.ensure_step_tiles(p.character.feet());
        let before = p.character.feet();
        p.fixed_step(&mut w, &StepInput { move_y: if entered.is_none() { 1.0 } else { 0.0 }, ..Default::default() });
        let after = p.character.feet();
        assert!((after.y - before.y).abs() < 0.05, "step {i}: {:.3} m", after.y - before.y);
        if entered.is_none() && p.is_swimming(&w) {
            entered = Some(i);
        }
    }
    assert!(entered.is_some());
    let feet = p.character.feet().y;
    assert!((feet - (SEA - eo_player::swim::DRAFT_M)).abs() < 0.02, "floats at the draft: {feet}");
}

#[test]
fn the_camera_blends_into_and_out_of_the_water() {
    let start = DVec3::new(0.0, SEA + 0.5, -4.0);
    let largest = |entry: bool| {
        let mut w = world(Beach { origin: [0.0, 0.0] }, start);
        let mut p = Player::new(start, 0.0);
        p.swim_options = SwimOptions { entry, ..Default::default() };
        let mut last = p.camera(&w, 1.0 / 60.0, 1.6).eye;
        let mut largest = 0.0f64;
        for (yaw, n) in [(0.0, 40 * 60), (std::f64::consts::PI, 60 * 60)] {
            p.yaw = yaw;
            for _ in 0..n {
                w.ensure_step_tiles(p.character.feet());
                p.fixed_step(&mut w, &forward());
                let eye = p.camera(&w, 1.0 / 60.0, 1.6).eye;
                largest = largest.max(eye.distance(last));
                last = eye;
            }
        }
        largest
    };
    let (cut, blended) = (largest(false), largest(true));
    // before: the first-person eye and the walk's boom cut a metre or more; blended: a walk's step
    assert!(cut > 1.0, "{cut}");
    assert!(blended < 0.25, "{blended}");
}

#[test]
fn a_floating_swimmer_rides_the_drawn_sea_and_stays_with_its_water() {
    let start = DVec3::new(0.0, SEA - eo_player::swim::DRAFT_M, 0.0);
    let mut w = world(Deep, start);
    let sea = open_sea();
    let mut p = Player::new(start, 0.0);
    p.swim_options = SwimOptions { waves: true, entry: true, ..Default::default() };
    p.set_swim_water(sea.clone(), 300.0);
    p.swim.active = true;
    p.swim.floating = true;
    // settle, then idle for a minute
    step(&mut p, &mut w, StepInput::default(), 10 * 60);
    let t0 = p.swim_water.as_ref().unwrap().time;
    let feet = step(&mut p, &mut w, StepInput::default(), 60 * 60);
    // the body follows the drawn height under it: the eye stays over the water
    let (mut worst, mut range) = (0.0f64, (f64::MAX, f64::MIN));
    for (i, f) in feet.iter().enumerate() {
        let h = sea.sample(f.x, f.z, t0 + i as f64 / 60.0).height;
        let eye_over = f.y + eo_player::swim::EYE_M - (SEA + h);
        worst = worst.max((eye_over - (eo_player::swim::EYE_M - eo_player::swim::DRAFT_M)).abs());
        range = (range.0.min(f.y), range.1.max(f.y));
    }
    eprintln!("heave range {:.3} m, eye off its height over the water by {worst:.3} m at most", range.1 - range.0);
    assert!(range.1 - range.0 > 0.2, "it heaves: {range:?}");
    assert!(worst < 0.25, "the eye keeps within 0.25 m of its height over the water: {worst}");
    // no jitter: the vertical acceleration of a 2 s float on a sea of 2-10 s waves, never a step's kick
    let acc = feet.windows(3).map(|v| (v[2].y - 2.0 * v[1].y + v[0].y) * 3600.0).fold(0.0f64, |a, b| a.max(b.abs()));
    eprintln!("largest vertical acceleration {acc:.3} m/s2");
    assert!(acc < 3.0, "vertical acceleration {acc} m/s2");
    // it rides the orbital motion and stays with its water: no drift over the minute
    let (a, b) = (feet[0], feet[feet.len() - 1]);
    eprintln!("moved {:.3} m over the minute", (b - a).length());
    assert!((b - a).length() < 2.5, "{a} -> {b}");
    assert!(p.swim.tilt[0].abs() <= eo_player::swim::TILT_MAX_RAD && p.swim.tilt[1].abs() <= eo_player::swim::TILT_MAX_RAD);
}

#[test]
fn two_runs_of_a_float_are_the_same() {
    let run = || {
        let start = DVec3::new(0.0, SEA - 3.0, 0.0);
        let mut w = world(Deep, start);
        let mut p = Player::new(start, 0.3);
        p.swim_options = SwimOptions { waves: true, current: true, entry: true, ..Default::default() };
        p.set_swim_water(open_sea(), 50.0);
        p.tide_mps = -0.8;
        let mut out = step(&mut p, &mut w, StepInput { jump: true, ..Default::default() }, 300);
        out.extend(step(&mut p, &mut w, forward(), 600));
        out
    };
    assert_eq!(run(), run());
}

#[test]
fn the_tide_carries_a_swimmer_in_the_gate_and_one_can_swim_against_a_weak_one() {
    // the channel dive site, under the bridge's jet: 90 m of water
    let scale = eo_water::ground_scale();
    let site = DVec3::new(-5310.3664 * scale, SEA - eo_player::swim::DRAFT_M, -4556.6784 * scale);
    let flood = eo_water::current::flood_dir();
    let drifted = |tide: f64, stroke: f64| {
        let mut w = world(Deep, site);
        let mut p = Player::new(site, (-flood[0]).atan2(-flood[1])); // facing against the flood
        p.swim_options = SwimOptions { current: true, entry: true, ..Default::default() };
        p.tide_mps = tide;
        p.swim.active = true;
        p.swim.floating = true;
        let feet = step(&mut p, &mut w, StepInput { move_y: stroke, ..Default::default() }, 30 * 60);
        let d = feet[feet.len() - 1] - site;
        (d.x * flood[0] + d.z * flood[1]) / 30.0 // m/s along the flood
    };
    // idle: carried at the station's speed (the upper water column)
    assert!((drifted(1.2, 0.0) - 1.2).abs() < 0.02);
    assert!((drifted(-1.0, 0.0) + 1.0).abs() < 0.02);
    // against a weak flood (0.4 m/s) the stroke (1.35 m/s) makes way; against a strong one it loses
    assert!(drifted(0.4, 1.0) < -0.9);
    assert!(drifted(1.5, 1.0) > 0.1);
    // off the strait (Aquatic Park) nothing carries it
    let cove = DVec3::new(-390.0, SEA - eo_player::swim::DRAFT_M, -4139.0);
    let mut w = world(Deep, cove);
    let mut p = Player::new(cove, 0.0);
    p.swim_options = SwimOptions { current: true, entry: true, ..Default::default() };
    p.tide_mps = 1.5;
    p.swim.active = true;
    p.swim.floating = true;
    let f = step(&mut p, &mut w, StepInput::default(), 600);
    assert!((f[f.len() - 1] - cove).length() < 0.01);
}

/// A surf where the bore runs shoreward (-z) at 1.5 m/s for the first 1.5 s of every 11 s, and lifts the water 0.5 m meanwhile.
struct TestSurf;
impl Surge for TestSurf {
    fn at(&self, _x: f64, z: f64, t: f64, _storm: f64) -> Option<SurfAt> {
        (z > 20.0).then(|| {
            let on = t.rem_euclid(11.0) < 1.5;
            SurfAt { height: if on { 0.5 } else { 0.0 }, push: [0.0, if on { -1.5 } else { 0.0 }] }
        })
    }
}

#[test]
fn the_surf_pushes_a_floating_swimmer_toward_the_beach() {
    let start = DVec3::new(0.0, SEA - eo_player::swim::DRAFT_M, 160.0);
    let run = |surge: bool| {
        let mut w = world(Beach { origin: [0.0, 0.0] }, start);
        let mut p = Player::new(start, 0.0);
        p.swim_options = SwimOptions { surge, entry: true, ..Default::default() };
        p.set_swim_water(open_sea(), 0.0);
        p.swim_surge = Some(Arc::new(TestSurf));
        p.swim.active = true;
        p.swim.floating = true;
        let f = step(&mut p, &mut w, StepInput::default(), 44 * 60);
        f[f.len() - 1].z
    };
    let (still, pushed) = (run(false), run(true));
    assert!((still - 160.0).abs() < 0.01);
    // four bores of 1.5 s at 1.5 m/s: 9 m toward the beach
    assert!((pushed - (160.0 - 9.0)).abs() < 0.3, "{pushed}");
}

/// One boulder 2 m across, its middle 1.5 m over a 6 m deep bed, 12 m ahead (+z) of the swimmer.
struct OneRock;
impl RockField for OneRock {
    fn tile_m(&self) -> f64 {
        6.0
    }
    fn tile(&self, x: i32, z: i32) -> Vec<eo_player::swim::Rock> {
        if (x, z) == (0, 2) {
            vec![eo_player::swim::Rock { centre: DVec3::new(1.0, SEA - 4.5, 13.0), half: DVec3::new(1.5, 1.2, 1.0), yaw: 0.4 }]
        } else {
            vec![]
        }
    }
}

struct Bed6;
impl GroundProvider for Bed6 {
    fn ground_y(&self, _: f64, _: f64) -> f64 {
        SEA - 6.0
    }
    fn water_column(&self, _: f64, _: f64) -> Option<(f64, f64)> {
        Some((SEA - 6.0, SEA))
    }
}

#[test]
fn a_drawn_stone_stops_the_swimmer_when_it_is_solid() {
    let start = DVec3::new(1.0, SEA - 5.2, 0.0);
    let run = |rocks: bool| {
        let mut w = world(Bed6, start);
        let mut p = Player::new(start, 0.0); // facing +z, toward the stone
        p.swim_options = SwimOptions { rocks, entry: true, ..Default::default() };
        p.swim_rocks = Some(eo_player::swim::SwimRocks::new(Arc::new(OneRock)));
        p.swim.active = true;
        let f = step(&mut p, &mut w, forward(), 20 * 60);
        let rock = OneRock.tile(0, 2)[0];
        let closest = f.iter().map(|q| rock.radius_of(*q + DVec3::Y * 0.9)).fold(f64::MAX, f64::min);
        (f[f.len() - 1].z, closest, p.swim_rocks.as_ref().unwrap().colliders())
    };
    let (through, inside, none) = run(false);
    let (stopped, clear, held) = run(true);
    assert!(through > 20.0 && inside < 1.0 && none == 0, "{through} {inside} {none}");
    assert_eq!(held, 1);
    // the capsule (0.35 m) keeps the body's middle off the stone's hull: it slides round the stone
    assert!(clear > 1.0, "{stopped} {clear}");
}

#[test]
fn a_swimmer_starting_deep_hangs_where_it_is() {
    // a dive site's start, 6 m down: the entry fix floats a wader up, not a diver
    let start = DVec3::new(0.0, SEA - 7.0, 0.0);
    let mut w = world(Deep, start);
    let mut p = Player::new(start, 0.0);
    p.swim_options = SwimOptions { entry: true, waves: true, ..Default::default() };
    p.set_swim_water(open_sea(), 10.0);
    let f = step(&mut p, &mut w, StepInput::default(), 240);
    assert!(p.is_swimming(&w) && !p.swim.floating);
    assert!((f[f.len() - 1].y - start.y).abs() < 1e-9, "{}", f[f.len() - 1].y);
}

#[test]
fn local_divers_move_with_swell_but_a_deeper_diver_feels_less_of_it() {
    let ocean = open_sea();
    let travel = |depth: f64| {
        let start = DVec3::new(-14000., SEA - depth, 0.);
        let mut w = world(Deep, start);
        let mut p = Player::new(start, 0.);
        p.swim_options = SwimOptions::local_play();
        p.set_swim_water(ocean.clone(), 10.);
        let poses = step(&mut p, &mut w, StepInput::default(), 90);
        assert!(p.swim.active && !p.swim.floating);
        poses.windows(2).map(|v| v[1].distance(v[0])).sum::<f64>()
    };
    let shallow = travel(5.);
    let deep = travel(55.);
    assert!(shallow > 0.01 && deep < 0.5 * shallow, "shallow {shallow}, deep {deep}");
}

#[test]
fn a_passing_car_pushes_a_resting_swimmer_without_input() {
    let start = DVec3::new(0., SEA - 1.1, 0.);
    let mut w = world(Deep, start);
    let mut p = Player::new(start, 0.);
    p.swim_options = SwimOptions::local_play();
    let i = p.spawn_vehicle(&mut w, -4., -5., 0.);
    let body = p.vehicles[i].body;
    let rb = &mut w.physics.bodies[body];
    rb.set_translation([-4., SEA as f32, -5.].into(), true);
    rb.set_linvel([0., 0., 6.].into(), true);
    let poses = step(&mut p, &mut w, StepInput::default(), 150);
    assert!(p.swim.active && p.swim.floating);
    assert_eq!(p.swim.stroke, DVec3::ZERO);
    let travel = poses.iter().map(|pos| (*pos - start).with_y(0.).length()).fold(0., f64::max);
    assert!(travel > 0.001 && travel < 0.5, "wake displacement {travel}");
}

#[test]
fn arm_pulls_leave_a_wake_in_the_water_behind_the_swimmer() {
    let start = DVec3::new(0., SEA - 1.1, 0.);
    let mut w = world(Deep, start);
    let mut p = Player::new(start, 0.);
    p.swim_options = SwimOptions::local_play();
    step(&mut p, &mut w, forward(), 150);
    let field = w.water_motion.as_ref().unwrap().window.as_ref().unwrap();
    let wake = field.read([0., 0.], 0.);
    assert!(wake.turbulence > 0. && wake.velocity[1].abs() > 1e-6);
}

/// A renderer can visit other columns first. That must never change the
/// trajectory seen by a swimmer sharing the sea with a car and a boat.
#[test]
fn mixed_water_traffic_is_independent_of_column_access_order() {
    use harbour::{Fleet, Hull, Moored};
    let scale = eo_water::ground_scale();
    let at = DVec3::new(-5310.3664 * scale, SEA - 1.1, -4556.6784 * scale);
    let run = |other_reader: bool| {
        let sea = open_sea();
        let mut w = world(Deep, at);
        let fleet = Fleet {
            boats: vec![Moored {
                hull: Hull { loa: 3.37, beam: 1.27, mass_kg: 378. },
                pos: [at.x + 6., at.z], heading: 0., motor: None,
            }],
            sea_y: SEA,
            ..Default::default()
        };
        w.set_harbour(Arc::new(fleet), sea.clone(), 0.);
        w.stream_harbour(at);
        let mut player = Player::new(at, 0.);
        player.swim_options = SwimOptions::local_play();
        player.set_swim_water(sea.clone(), 0.);
        player.tide_mps = -0.6;
        let i = player.spawn_vehicle(&mut w, at.x - 6., at.z - 3., 0.);
        let car = player.vehicles[i].body;
        let start = DVec3::new(at.x - 6., SEA, at.z - 3.);
        w.physics.bodies[car].set_translation(start.as_vec3().to_array().into(), true);
        w.physics.bodies[car].set_linvel([0., 0., 3.].into(), true);
        let mut poses = Vec::new();
        let mut ms = Vec::new();
        for tick in 0..600 {
            if other_reader {
                let t = player.swim_water.as_ref().unwrap().time;
                let _ = sea.sample(at.x + (tick % 17) as f64, at.z, t);
            }
            let before = std::time::Instant::now();
            player.fixed_step(&mut w, &forward());
            ms.push(before.elapsed().as_secs_f64() * 1000.);
            let boats = w.harbour.as_ref().unwrap().poses(&w.physics);
            assert!(player.swim.active && w.water_motion.as_ref().unwrap().window.is_some());
            assert_eq!(boats.len(), 1);
            poses.push((player.character.feet(), boats[0].1, w.physics.bodies[car].translation().to_array()));
        }
        ms.sort_by(f64::total_cmp);
        eprintln!("mixed water steps (other reader {other_reader}): median {:.4} p95 {:.4} max {:.4} ms", ms[300], ms[570], ms[599]);
        poses
    };
    let cold = run(false);
    let warm = run(true);
    for (one, two) in cold.iter().zip(&warm) { assert_eq!(one, two); }
}
