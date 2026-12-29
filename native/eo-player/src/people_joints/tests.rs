use super::*;
use crate::people_contact::WalkingBodies;
use crate::vehicle::{Cabin, VehicleConfig, VehicleModel};
use crate::{BuildingSet, GroundProvider, Player, StepInput};
use glam::DVec3;

mod over_the_bonnet;

struct Flat;
impl GroundProvider for Flat {
    fn ground_y(&self, _: f64, _: f64) -> f64 {
        0.0
    }
}

const FRONT: f32 = std::f32::consts::PI;
const SIDE: f32 = 0.5 * std::f32::consts::PI;
/// Where they stand, m along the road.
const STANDS: f32 = 6.0;

struct Scene {
    world: CollisionWorld,
    player: Player,
    people: Vec<WalkerTarget>,
}

/// One step of one struck person.
struct Seen {
    /// Seconds since the blow.
    at: f32,
    stance: Stance,
    /// On joints (else getting up).
    limp: bool,
    by_car: bool,
    /// J, of all parts, with their height.
    energy: f32,
    /// How far past its range each joint is, degrees.
    past: [f32; PARTS],
    /// How deep each part is inside the car, m.
    inside: [f32; PARTS],
    lowest: f32,
    /// The fastest any part's middle goes, m/s.
    fastest: f32,
    middle: Vector,
    /// How fast their middle goes the car's way, m/s.
    goes: f32,
    car: Vector,
}

fn person(id: u64, at: [f32; 3], heading: f32) -> WalkerTarget {
    WalkerTarget { id, model: 1, feet: at, drawn: at, scale: 1.0, heading, phase: 0.0, stride_m: 1.2, speed: 0.0 }
}

impl Scene {
    fn new(model: VehicleModel, heading: f32, off_middle: f32) -> Self {
        let mut world = CollisionWorld::new(Arc::new(Flat), Arc::new(BuildingSet::empty()), 1);
        world.load_blocking(DVec3::ZERO, 90.0);
        world.walking_bodies.joints = Some(true);
        let mut player = Player::new(DVec3::new(-5.0, 0.0, 0.0), 0.0);
        let car = player.spawn_vehicle_with_config(&mut world, VehicleConfig { model, ..Default::default() }, DVec3::ZERO, 0.0);
        player.enter_vehicle(car);
        if model == VehicleModel::Sedan {
            // The fleet's sedan as eo-agents `the_fleets_cabins_are_measured_on_their_bodies` has it.
            let sedan = Cabin { foot_y: 1.0, roof_y: 1.44, foot: [-2.1, 0.95, 0.815], roof: [-1.0, 0.44, 0.625], nose_y: 0.72 };
            assert!(player.vehicles[car].fit_cabin(&mut world, sedan));
        }
        for _ in 0..60 {
            player.fixed_step(&mut world, &StepInput::default());
        }
        Self { world, player, people: vec![person(7, [off_middle, 0.0, STANDS], heading)] }
    }

    fn body(&mut self) -> &mut RigidBody {
        &mut self.world.physics.bodies[self.player.vehicles[0].body]
    }

    fn block(&mut self, half: [f32; 3], at: [f32; 3], is: Group) {
        let shape = ColliderBuilder::cuboid(half[0], half[1], half[2]).translation(Vector::from_array(at)).friction(0.85);
        self.world.physics.insert_collider(shape.collision_groups(InteractionGroups::new(is, Group::ALL, InteractionTestMode::And)), None);
    }

    fn step(&mut self, pedals: (f64, f64)) {
        WalkingBodies::sync(&mut self.world, self.people.iter().copied());
        self.player.fixed_step(&mut self.world, &StepInput { brake: pedals.0, throttle: pedals.1, ..Default::default() });
    }

    /// Drive at `kmh`; `pedals` (brake, throttle) from the blow on. What the first person does for `seconds` after it.
    fn strike(&mut self, kmh: f32, pedals: (f64, f64), seconds: f32) -> Vec<Seen> {
        self.body().set_linvel(Vector::Z * kmh / 3.6, true);
        let mut seen: Vec<Seen> = Vec::new();
        let mut since = None;
        for step in 0.. {
            assert!(since.is_some() || step < 600, "the car does not reach them");
            self.step(if since.is_some() { pedals } else { (0.0, 0.0) });
            if since.is_none() && self.world.walking_bodies.jointed(&self.world.physics).next().is_some() {
                since = Some(step);
            }
            let Some(from) = since else { continue };
            let at = (step - from) as f32 / 60.0;
            if at > seconds {
                break;
            }
            seen.extend(self.see(at));
        }
        seen
    }

    fn see(&self, at: f32) -> Option<Seen> {
        let physics = &self.world.physics;
        let (_, JointedPose { stance, .. }) = self.world.walking_bodies.jointed(physics).find(|(id, _)| *id == self.people[0].id)?;
        let car = physics.bodies[self.player.vehicles[0].body].translation();
        let figure = Figure::of_height(1.78);
        let mut seen = Seen { at, stance, limp: false, by_car: false, energy: 0.0, past: [0.0; PARTS], inside: [0.0; PARTS], lowest: figure.lowest(&stance), fastest: 0.0, middle: stance.pelvis, goes: 0.0, car };
        if let Some(limp) = self.world.walking_bodies.limp(self.people[0].id) {
            seen.limp = true;
            seen.by_car = limp.touched(physics).by_car;
            seen.past = limp.past_range(physics).map(f32::to_degrees);
            seen.inside = limp.inside_a_car(physics);
            seen.middle = limp.middle(physics).0;
            seen.goes = limp.middle(physics).1.z;
            for part in limp.parts {
                let body = &physics.bodies[part];
                seen.fastest = seen.fastest.max(body.linvel().length());
                seen.energy += body.kinetic_energy() + body.mass() * 9.80665 * body.center_of_mass().y;
            }
        }
        Some(seen)
    }
}

/// The widest any two neighbouring parts turned against each other from where they began, degrees.
fn bent(seen: &[Seen]) -> f32 {
    let between = |s: &Stance, part: usize| s.turns[PARENT[part]].inverse() * s.turns[part];
    (1..PARTS).fold(0.0f32, |most, part| seen.iter().fold(most, |m, s| m.max(between(&seen[0].stance, part).angle_between(between(&s.stance, part)).to_degrees())))
}

struct Fall {
    case: String,
    top: f32,
    far: f32,
    bent: f32,
    /// Degrees, of which part, when.
    past: (f32, usize, f32),
    /// The longest that any one joint is more than 8 degrees past its range, s.
    over: f32,
    /// The same for the depth in the car, m, and for how long any part is deeper than 0.1 m, s.
    inside: (f32, usize, f32),
    stuck: f32,
    lowest: f32,
    fastest: f32,
    /// The fastest their middle goes the car's way, m/s.
    goes: f32,
    /// The most that a step adds to their energy with no car at them, J, and that all steps add.
    gains: [f32; 2],
    /// When they begin to get up and when they walk again, s after the blow.
    up: [Option<f32>; 2],
    /// The farthest any joint of theirs goes in a step of getting up, m.
    snap: f32,
}

fn fall(case: String, seen: &[Seen], from: f32, seconds: f32) -> Fall {
    let figure = Figure::of_height(1.78);
    let limp: Vec<&Seen> = seen.iter().filter(|s| s.limp).collect();
    let mut f = Fall { case, top: 0.0, far: 0.0, bent: bent(seen), past: (0.0, 0, 0.0), over: 0.0, inside: (0.0, 0, 0.0), stuck: 0.0, lowest: 0.0, fastest: 0.0, goes: 0.0, gains: [0.0; 2], up: [None; 2], snap: 0.0 };
    let mut over = [0.0f32; PARTS];
    for s in &limp {
        for (over, past) in over.iter_mut().zip(s.past) {
            *over = if past > 8.0 { *over + 1.0 / 60.0 } else { 0.0 };
            f.over = f.over.max(*over);
        }
        f.top = f.top.max(s.middle.y);
        f.far = f.far.max(s.middle.z - from);
        for (most, now) in [(&mut f.past, s.past), (&mut f.inside, s.inside)] {
            for (part, now) in now.into_iter().enumerate() {
                if now > most.0 {
                    *most = (now, part, s.at);
                }
            }
        }
        f.stuck += f32::from(s.inside.into_iter().any(|d| d > 0.1)) / 60.0;
        f.lowest = f.lowest.min(s.lowest);
        f.fastest = f.fastest.max(s.fastest);
        f.goes = f.goes.max(s.goes);
    }
    for w in limp.windows(2) {
        if !w[0].by_car && !w[1].by_car {
            let gain = (w[1].energy - w[0].energy).max(0.0);
            f.gains = [f.gains[0].max(gain), f.gains[1] + gain];
        }
    }
    f.up[0] = seen.iter().find(|s| !s.limp).map(|s| s.at);
    f.up[1] = seen.last().filter(|s| !s.limp && s.at < seconds - 0.05).map(|s| s.at);
    for w in seen.windows(2).filter(|w| !w[1].limp) {
        let (a, b) = (figure.places(&w[0].stance), figure.places(&w[1].stance));
        f.snap = (0..PARTS).fold(f.snap, |m, k| m.max((a[k] - b[k]).length()));
    }
    println!(
        "{}: up to {:.2} m, {:.1} m along, bends {:.0} deg, {:.1} deg past a range (part {} at {:.2} s, {:.2} s past 8), {:.3} m inside the car (part {} at {:.2} s; {:.2} s past 0.1 m), {:.3} m under the ground, a part at {:.1} m/s, their middle at {:.1}, energy +{:.1} J a step and +{:.0} J in all of {:.0} J, gets up after {:?} and walks after {:?}, {:.3} m a step meanwhile",
        f.case,
        f.top,
        f.far,
        f.bent,
        f.past.0,
        f.past.1,
        f.past.2,
        f.over,
        f.inside.0,
        f.inside.1,
        f.inside.2,
        f.stuck,
        -f.lowest,
        f.fastest,
        f.goes,
        f.gains[0],
        f.gains[1],
        limp.iter().fold(0.0f32, |m, s| m.max(s.energy)),
        f.up[0],
        f.up[1],
        f.snap
    );
    f
}

/// The farthest anyone who leaves at the car's own speed comes, m: Searle (1983), v^2 (1 + mu^2) /
/// (2 mu g), at the friction that a person has on the road here.
fn searle(kmh: f32) -> f32 {
    let mu = (FRICTION + 0.85) * 0.5;
    (kmh / 3.6).powi(2) * (1.0 + mu * mu) / (2.0 * mu * 9.80665)
}

/// A blow can drive a joint past its range for a few steps, as it strains a real one: no farther
/// than this, degrees, and more than 8 degrees for no longer than this, s.
const PEAK: f32 = 35.0;
const STAYS: f32 = 0.1;

impl Fall {
    /// What holds for everyone a car strikes at `kmh`.
    fn wrong(&self, kmh: f32) -> Vec<String> {
        let mut wrong = Vec::new();
        let mut must = |ok: bool, what: &str| {
            if !ok {
                wrong.push(format!("{}: {what}", self.case));
            }
        };
        must(self.bent > 40.0, "stiff");
        must(self.past.0 < PEAK && self.over < STAYS, "a joint stays past its range");
        must(self.far < searle(kmh) + 0.3, "thrown farther than any angle throws them");
        must(self.lowest > -0.05, "in the ground");
        // A bumper throws a leg faster than the car goes; nothing goes twice as fast but for a fall.
        must(self.fastest < 2.0 * kmh / 3.6 + 4.0, "a part is too fast");
        must(self.goes < 1.1 * kmh / 3.6, "their middle outruns the car");
        must(self.gains[0] < 12.0, "energy from nowhere");
        must(self.up[0].is_some() && self.up[1].is_some(), "stays down");
        must(self.snap < 0.08, "snaps up");
        wrong
    }
}

/// Thrown as far as published: Toor and Araszewski (2003), wrap throws, 15th to 85th percentile, as
/// Docs/VEHICLE-PHYSICS.md has them for 20 to 50 km/h; 60 km/h is the same fit carried on, v = 9.76
/// d^0.573 +- 5.8 km/h.
#[test]
fn struck_joints_throw_as_far_as_published() {
    let mut wrong = Vec::new();
    for (kmh, throw) in [(20.0, [1.9, 5.4]), (30.0, [4.8, 9.6]), (40.0, [8.9, 14.9]), (50.0, [14.0, 21.0]), (60.0, [19.9, 27.9])] {
        for (facing, heading) in [("from ahead", FRONT), ("from the side", SIDE)] {
            let seen = Scene::new(VehicleModel::Sedan, heading, 0.0).strike(kmh, (1.0, 0.0), 14.0);
            let f = fall(format!("{kmh} km/h {facing}"), &seen, STANDS, 14.0);
            wrong.extend(f.wrong(kmh));
            if !(throw[0]..=throw[1]).contains(&f.far) {
                wrong.push(format!("{}: thrown {:.1} m, published {throw:?}", f.case, f.far));
            }
        }
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
}

/// Struck by a corner of the car, at a kerb, and by a van's flat front.
#[test]
fn struck_joints_hold_at_a_corner_a_kerb_and_a_van() {
    let mut wrong = Vec::new();
    for kmh in [20.0, 40.0, 60.0] {
        for case in ["corner", "kerb", "van"] {
            let model = if case == "van" { VehicleModel::DeliveryVan } else { VehicleModel::Sedan };
            let mut scene = Scene::new(model, SIDE, if case == "corner" { 0.65 } else { 0.0 });
            if case == "kerb" {
                scene.block([8.0, 0.15, 15.0], [0.0, 0.0, STANDS + 17.0], layer::STREET);
            }
            let seen = scene.strike(kmh, (1.0, 0.0), 14.0);
            wrong.extend(fall(format!("{case} {kmh} km/h"), &seen, STANDS, 14.0).wrong(kmh));
        }
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
}

/// From all sides and off the middle, until they lie: no joint stays past its range, and no part
/// goes into the car.
#[test]
fn struck_joints_keep_their_range_from_all_sides() {
    check_angles(0.0);
}

/// Small changes in heading can reverse the order of ground and arm contact.
/// Hold each set of 72 strikes to the same limits, including the worst landing.
#[test]
fn struck_joints_keep_their_range_between_compass_points() {
    for radians in [1e-6, 1e-5, 0.001, 0.01, 0.05] {
        check_angles(radians);
        check_angles(-radians);
    }
}

fn check_angles(delta: f32) {
    let mut worst = Vec::new();
    for kmh in [20.0, 40.0, 60.0] {
        for eighth in 0..8 {
            for off in [-0.5, 0.0, 0.5] {
                let heading = eighth as f32 * std::f32::consts::FRAC_PI_4 + delta;
                let seen = Scene::new(VehicleModel::Sedan, heading, off).strike(kmh, (1.0, 0.0), 2.5);
                let f = fall(format!("{kmh} km/h, facing {:.0} deg, {off} m off", heading.to_degrees()), &seen, STANDS, 2.5);
                worst.push([f.past.0, f.over, f.inside.0]);
            }
        }
    }
    // Of all strikes: half, nine in ten, every one.
    let [past, over, inside] = [0, 1, 2].map(|k| {
        let mut all: Vec<f32> = worst.iter().map(|w| w[k]).collect();
        all.sort_by(f32::total_cmp);
        [all[all.len() / 2], all[all.len() * 9 / 10], all[all.len() - 1]]
    });
    println!("{} strikes at offset {delta} rad: past a range by {past:.1?} deg, by more than 8 for {over:.3?} s, inside the car {inside:.3?} m", worst.len());
    assert!(past[0] < 8.0 && past[1] < 20.0 && past[2] < PEAK && over[2] < STAYS && inside[1] < 0.05 && inside[2] < 0.12);
}

/// A car that drives on pushes them or goes over them, and throws neither them nor itself up.
#[test]
fn struck_joints_under_a_car_that_drives_on() {
    let mut wrong = Vec::new();
    for kmh in [10.0, 20.0, 30.0] {
        for throttle in [0.1, 0.4] {
            let mut scene = Scene::new(VehicleModel::Sedan, SIDE, 0.0);
            let rest = scene.body().translation().y;
            scene.body().set_linvel(Vector::Z * kmh / 3.6, true);
            let (mut top, mut rise, mut lean, mut steps, mut past) = (0.0f32, 0.0f32, 1.0f32, 0, false);
            for _ in 0..900 {
                scene.step((0.0, throttle));
                let car = scene.body();
                (rise, lean) = (rise.max(car.translation().y - rest), lean.min((*car.rotation() * Vector::Y).y));
                if let Some(s) = scene.see(0.0) {
                    top = top.max(s.middle.y);
                    steps += 1;
                    past = s.middle.z < s.car.z - 2.4;
                }
            }
            let case = format!("{kmh} km/h, throttle {throttle}: they get {top:.2} m up, the car {rise:.2} m, leaning {:.1} deg, down for {:.1} s, behind the car {past}", lean.acos().to_degrees(), steps as f32 / 60.0);
            println!("{case}");
            if steps == 0 || top > 1.7 || rise > 0.35 || lean < 0.95 {
                wrong.push(case);
            }
        }
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
}

/// Nobody goes through a thin wall, thrown at it or pressed against it.
#[test]
fn struck_joints_stay_before_a_thin_wall() {
    let mut wrong = Vec::new();
    for thick in [0.02, 0.1] {
        for kmh in [30.0, 50.0, 100.0] {
            let mut scene = Scene::new(VehicleModel::Sedan, SIDE, 0.0);
            let wall = STANDS + 1.5;
            scene.block([8.0, 1.5, thick * 0.5], [0.0, 1.5, wall + thick * 0.5], layer::WORLD);
            let seen = scene.strike(kmh, (1.0, 0.0), 6.0);
            let figure = Figure::of_height(1.78);
            let through = seen.iter().fold(f32::MIN, |far, s| figure.places(&s.stance).into_iter().fold(far, |f, p| f.max(p.z - wall)));
            // In the end every joint is before it; on the way a hand or a foot dips in for a step.
            let ends = figure.places(&seen.last().unwrap().stance).into_iter().fold(f32::MIN, |f, p| f.max(p.z - wall));
            let case = format!("wall {thick} m, {kmh} km/h: a joint {through:.2} m past its face, in the end {ends:.2} m");
            println!("{case}");
            if through > 0.25 || ends > 0.02 {
                wrong.push(case);
            }
        }
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
}

/// The car loses the speed that they take, once: what the capsule took goes back to it.
#[test]
fn struck_joints_cost_the_car_its_speed_once() {
    for kmh in [20.0, 40.0] {
        let lost = |joints: bool| {
            let mut scene = Scene::new(VehicleModel::Sedan, SIDE, 0.0);
            scene.world.walking_bodies.joints = Some(joints);
            scene.body().set_linvel(Vector::Z * kmh / 3.6, true);
            let mut speeds = Vec::new();
            for _ in 0..80 {
                scene.step((0.0, 0.0));
                speeds.push(scene.body().linvel().z);
            }
            let end = speeds.iter().rposition(|v| *v > speeds[0] - 0.12).unwrap();
            (speeds[end] - speeds[(end + 20).min(79)], scene.body().mass())
        };
        let ((stiff, mass), (jointed, _)) = (lost(false), lost(true));
        // All of a person's 75 kg at the car's speed.
        let most = kmh / 3.6 * 75.0 / mass;
        println!("{kmh} km/h: the car loses {stiff:.2} m/s to a stiff body, {jointed:.2} m/s to one with joints, {most:.2} m/s at one speed");
        assert!(jointed < most * 1.6 + 0.1 && jointed > most * 0.2, "{jointed:.2} m/s of {most:.2} m/s");
    }
}

/// From the pose they are drawn in, whichever pose the figure was bound in; and struck again on
/// their way up they fall from there.
#[test]
fn struck_joints_start_and_go_on_from_the_drawn_pose() {
    let stands = |arms_out: bool| {
        let mut figure = Figure::of_height(1.78);
        let mut stance = figure.standing();
        // One knee and one elbow bent.
        stance.turns[LEG[0]] = Rotation::from_rotation_x(-0.6);
        stance.turns[LEG[0] + 1] = Rotation::from_rotation_x(0.3);
        stance.turns[LEG[0] + 2] = Rotation::from_rotation_x(0.1);
        stance.turns[ARM[0] + 1] = Rotation::from_rotation_x(-1.4);
        if arms_out {
            for (side, turn) in [(ARM[0], 1.0f32), (ARM[1], -1.0)] {
                let out = Rotation::from_rotation_z(turn * 1.3);
                let from = figure.joint[side];
                for part in [side, side + 1] {
                    figure.joint[part] = from + out * (figure.joint[part] - from);
                    figure.end[part] = from + out * (figure.end[part] - from);
                    stance.turns[part] *= out.inverse();
                }
            }
        }
        (figure, stance)
    };
    let ends = [false, true].map(|arms_out| {
        let (figure, stance) = stands(arms_out);
        let mut scene = Scene::new(VehicleModel::Sedan, SIDE, 0.0);
        scene.world.walking_bodies.drawn = Some(Arc::new(move |_| Some((figure, stance))));
        let seen = scene.strike(30.0, (1.0, 0.0), 1.0);
        let root = Rotation::from_rotation_y(SIDE);
        let drawn = figure.places(&Stance { pelvis: Vector::new(0.0, 0.0, STANDS) + root * stance.pelvis, turns: stance.turns.map(|t| root * t) });
        let first = figure.places(&seen[0].stance);
        // Two steps on: the one with the blow and the first on joints.
        let gone = first[PELVIS] - drawn[PELVIS];
        let bent = (0..PARTS).fold(0.0f32, |m, k| m.max((first[k] - drawn[k] - gone).length()));
        println!("arms out {arms_out}: two steps after the drawn pose the pelvis is {:.3} m on and a joint {bent:.3} m elsewhere about it", gone.length());
        assert!(gone.length() < 2.0 * 30.0 / 3.6 / 60.0 + 0.03 && bent < 0.2, "{gone:?} {bent:.3} m at 8.3 m/s");
        // (Later the least difference grows, as every fall does.)
        let later = figure.places(&seen.iter().find(|s| s.at >= 0.25).unwrap().stance);
        let past = seen.iter().flat_map(|s| s.past.into_iter().zip(0..).map(|(past, part)| (past, part, s.at))).max_by(|a, b| a.0.total_cmp(&b.0)).unwrap();
        (later, past)
    });
    let apart = (0..PARTS).fold(0.0f32, |m, k| m.max((ends[0].0[k] - ends[1].0[k]).length()));
    println!("after 0.25 s the two bind poses are {apart:.3} m apart; past a range (deg, part, s): {:.2?} and {:.2?}", ends[0].1, ends[1].1);
    assert!(apart < 0.15 && ends[0].1.0 < PEAK && ends[1].1.0 < PEAK);
    // Struck again on the way up.
    let mut scene = Scene::new(VehicleModel::Sedan, SIDE, 0.0);
    let seen = scene.strike(20.0, (1.0, 0.0), 14.0);
    let rises = seen.iter().find(|s| !s.limp).unwrap().at;
    let mut scene = Scene::new(VehicleModel::Sedan, SIDE, 0.0);
    let mut seen = scene.strike(20.0, (1.0, 0.0), rises + 1.3);
    let before = seen.pop().unwrap();
    assert!(!before.limp);
    scene.body().set_linvel(Vector::Z * 8.0, true);
    let mut last = before;
    let mut again = false;
    for _ in 0..240 {
        scene.step((0.0, 0.2));
        let Some(now) = scene.see(0.0) else { break };
        if now.limp && !last.limp {
            again = true;
            let figure = Figure::of_height(1.78);
            let (a, b) = (figure.places(&last.stance), figure.places(&now.stance));
            let jump = (0..PARTS).fold(0.0f32, |m, k| m.max((a[k] - b[k]).length()));
            println!("struck again on the way up: {jump:.3} m in that step");
            assert!(jump < 0.3);
        }
        last = now;
    }
    assert!(again, "nobody was struck on their way up");
}

/// Three cars abreast, each before three people.
fn crowd() -> Scene {
    let mut scene = Scene::new(VehicleModel::Sedan, SIDE, 0.0);
    for x in [-4.0, 4.0] {
        scene.player.spawn_vehicle_with_config(&mut scene.world, VehicleConfig { model: VehicleModel::Sedan, ..Default::default() }, DVec3::new(x, 0.0, 0.0), 0.0);
    }
    for _ in 0..60 {
        scene.step((0.0, 0.0));
    }
    scene.people = (0..9).map(|k| person(20 + k, [4.0 * (k / 3) as f32 - 4.0 + 0.62 * (k % 3) as f32 - 0.62, 0.0, STANDS], SIDE)).collect();
    for car in 0..3 {
        let body = scene.player.vehicles[car].body;
        scene.world.physics.bodies[body].set_linvel(Vector::Z * 10.0, true);
    }
    scene
}

/// Only so many are on joints, the others fall in one piece, and all get up once no car stands
/// over them.
#[test]
fn struck_joints_are_few_and_everyone_gets_up() {
    let mut scene = crowd();
    let (mut most, mut stiff) = (0, 0);
    let tilted = |scene: &Scene| scene.world.walking_bodies.poses(&scene.world.physics).filter(|(_, p)| (Rotation::from_array(p.rotation) * Vector::Y).y < 0.7).count();
    for step in 0..1800 {
        scene.step(if step < 40 { (0.0, 0.5) } else { (1.0, 0.0) });
        if step == 1200 {
            println!("after 20 s {} are down", scene.world.walking_bodies.jointed(&scene.world.physics).count());
            for car in 0..3 {
                let body = &mut scene.world.physics.bodies[scene.player.vehicles[car].body];
                body.set_translation(body.translation() + Vector::Z * 60.0, true);
            }
        }
        let limp = scene.people.iter().filter(|p| scene.world.walking_bodies.limp(p.id).is_some()).count();
        most = most.max(limp);
        if limp == MOST_JOINTED {
            stiff = stiff.max(tilted(&scene).saturating_sub(scene.world.walking_bodies.jointed(&scene.world.physics).count()));
        }
    }
    let (down, still) = (scene.world.walking_bodies.jointed(&scene.world.physics).count(), tilted(&scene));
    println!("{} blows, {most} on joints at once, {stiff} more in one piece, after 30 s {still} still lie and {down} still get up", scene.world.walking_bodies.vehicle_impacts);
    assert!(most == MOST_JOINTED && stiff > 0 && still == 0 && down == 0);
}

/// Off: nobody is ever on joints and a walker's capsule is as it was. On: the same until the blow.
#[test]
fn struck_joints_off_changes_nothing() {
    let poses = |joints: bool| {
        let mut scene = Scene::new(VehicleModel::Sedan, SIDE, 0.2);
        scene.world.walking_bodies.joints = Some(joints);
        scene.people[0].speed = 1.2;
        scene.body().set_linvel(Vector::Z * 9.0, true);
        let mut out = Vec::new();
        for _ in 0..240 {
            scene.step((0.0, 0.0));
            let down = scene.world.walking_bodies.jointed(&scene.world.physics).count();
            let car = scene.body().linvel().to_array().map(f32::to_bits);
            out.push((down, car, scene.world.walking_bodies.poses(&scene.world.physics).map(|(_, p)| (p.feet.map(f32::to_bits), p.rotation.map(f32::to_bits), p.phase.to_bits())).next()));
        }
        if !joints {
            let handle = scene.world.walking_bodies.body_handle(7).unwrap();
            let own = scene.world.physics.bodies[handle].colliders()[0];
            assert_eq!(scene.world.physics.colliders[own].collision_groups().memberships, layer::PEDESTRIAN);
        }
        out
    };
    assert!(!struck_joints(), "off unless the game turns it on");
    let (off, on) = (poses(false), poses(true));
    assert!(off.iter().all(|s| s.0 == 0));
    let blow = on.iter().position(|s| s.0 > 0).expect("they are struck");
    // The step that puts them on joints is the one after the blow.
    assert!(blow > 5 && off[..blow - 1] == on[..blow - 1], "the same until step {blow}");
    // In a step in which the capsule takes the blow the car is the same, and they are drawn where
    // they stood before it.
    let (before, now) = (on[blow - 2].2.unwrap(), on[blow - 1].2.unwrap());
    assert!(off[blow - 1] == on[blow - 1] || off[blow - 1].1 == on[blow - 1].1 && now.0 == before.0 && now.1 == before.1);
}

/// What a step costs with nobody on joints, and with as many as there are at a time.
#[test]
fn struck_joints_cost() {
    let mut times = vec![Vec::new(); MOST_JOINTED + 1];
    for _ in 0..5 {
        let mut scene = crowd();
        for step in 0..150 {
            WalkingBodies::sync(&mut scene.world, scene.people.iter().copied());
            let from = std::time::Instant::now();
            scene.player.fixed_step(&mut scene.world, &StepInput { brake: if step > 40 { 1.0 } else { 0.0 }, ..Default::default() });
            let limp = scene.people.iter().filter(|p| scene.world.walking_bodies.limp(p.id).is_some()).count();
            times[limp].push(from.elapsed().as_secs_f32() * 1000.0);
        }
    }
    let mut most = 0.0;
    for (limp, times) in times.iter_mut().enumerate().filter(|(_, t)| !t.is_empty()) {
        times.sort_by(f32::total_cmp);
        most = times[times.len() / 2];
        println!("{limp} on joints: a step takes {most:.3} ms, 95 of 100 under {:.3} ms ({} steps)", times[times.len() * 95 / 100], times.len());
    }
    assert!(!times[MOST_JOINTED].is_empty() && most < 5.0, "{most:.3} ms a step");
}
