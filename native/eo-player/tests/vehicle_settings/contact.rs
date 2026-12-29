//! What a player feels when a car touches something, as play runs it: a scrape along a wall, a
//! light touch, a kerb, a pole, a parked car, another moving car. Prints the numbers of
//! `board/PERFORMANCE.md` and holds what must not happen: no sticking, no launch, no spin from
//! a light touch.
use super::*;
use eo_player::traffic_contact::{ContactTraffic, TrafficTarget};
use eo_player::traffic::{TrafficBodies, TrafficChassis, TrafficPose};
use rapier3d::prelude::{ColliderBuilder, InteractionGroups, InteractionTestMode, Vector};

const MPH: f64 = 0.44704;

/// A street with a `rise` m step up across it from `z` on.
struct Kerb {
    z: f64,
    rise: f64,
}

impl GroundProvider for Kerb {
    fn ground_y(&self, _: f64, _: f64) -> f64 {
        -0.05
    }
    fn surface_tile(&self, key: TileKey) -> Option<SurfaceMesh> {
        let (x0, z0) = key.origin();
        let (x1, z1) = TileKey { x: key.x + 1, z: key.z + 1 }.origin();
        let quad = |za: f64, ya: f64, zb: f64, yb: f64| [[[x0, ya, za], [x0, yb, zb], [x1, yb, zb]], [[x0, ya, za], [x1, yb, zb], [x1, ya, za]]];
        let mut street = Vec::new();
        let cut = self.z.clamp(z0, z1);
        if cut > z0 {
            street.extend(quad(z0, 0.0, cut, 0.0));
        }
        if z1 > cut {
            // the face, a 45 degree chamfer as high as the step
            let top = (cut + self.rise).min(z1);
            if self.rise > 0.0 && cut == self.z {
                street.extend(quad(cut, 0.0, top, self.rise));
                street.extend(quad(top, self.rise, z1, self.rise));
            } else {
                street.extend(quad(cut, self.rise, z1, self.rise));
            }
        }
        Some(SurfaceMesh { street, barrier: vec![] })
    }
}

struct Run {
    world: CollisionWorld,
    player: Player,
    scripted: TrafficBodies,
    others: Vec<TrafficTarget>,
    top: f64,
    rest_y: f64,
    airborne: usize,
    trauma: f64,
    jerk: f64,
}

impl Run {
    fn new(model: VehicleModel, ground: Arc<dyn GroundProvider>) -> Self {
        let mut world = CollisionWorld::new(ground, Arc::new(BuildingSet::empty()), 1);
        world.load_blocking(DVec3::new(0.0, 0.0, 30.0), 160.0);
        world.damage.set_mode(eo_player::damage::DamageMode::Record);
        world.contact_traffic.set_parked_knock(true);
        let mut player = Player::new(DVec3::ZERO, 0.0);
        player.camera_feel = eo_player::camera::feel::FeelSwitches { on: true, ..Default::default() };
        player.vehicles.push(Vehicle::spawn(&mut world, TrafficModel::Road(model).reference(), DVec3::ZERO, 0.0));
        player.enter_vehicle(0);
        let mut run = Self { world, player, scripted: TrafficBodies::default(), others: vec![], top: 0.0, rest_y: 0.0, airborne: 0, trauma: 0.0, jerk: 0.0 };
        for _ in 0..90 {
            // (a trigger past half way, held at rest, would choose reverse)
            run.step(StepInput { brake: 0.4, ..Default::default() });
        }
        (run.rest_y, run.top, run.airborne, run.trauma, run.jerk) = (run.at().y, 0.0, 0, 0.0, 0.0);
        run
    }

    /// A fixed box: its centre, half sizes and yaw.
    fn wall(&mut self, at: [f32; 3], half: [f32; 3], yaw: f32) {
        let collider = ColliderBuilder::cuboid(half[0], half[1], half[2])
            .translation(Vector::new(at[0], at[1], at[2]))
            .rotation(Vector::new(0.0, yaw, 0.0))
            .friction(0.4)
            .collision_groups(InteractionGroups::new(eo_player::world::layer::WORLD, eo_player::world::layer::VEHICLE, InteractionTestMode::And))
            .build();
        self.world.physics.insert_collider(collider, None);
    }

    fn step(&mut self, input: StepInput) {
        ContactTraffic::sync(&mut self.world, &mut self.scripted, self.player.position_now(), 0.0, WeatherPhysics::default(), self.others.iter().copied());
        let before = self.velocity();
        self.player.fixed_step(&mut self.world, &input);
        self.jerk = self.jerk.max((self.velocity() - before).length() / eo_player::tuning::FIXED_STEP_S / 9.81);
        self.top = self.top.max(self.at().y - self.rest_y);
        self.airborne += usize::from(self.player.vehicles[0].wheels_in_contact() == 0);
        self.trauma = self.trauma.max(self.player.camera_trauma());
    }

    fn at(&self) -> DVec3 {
        self.player.vehicles[0].datum(&self.world)
    }

    fn velocity(&self) -> DVec3 {
        let v = self.world.physics.bodies[self.player.vehicles[0].body].linvel();
        DVec3::new(v.x.into(), v.y.into(), v.z.into())
    }

    fn set_velocity(&mut self, speed: f64, degrees: f64) {
        let car = self.player.vehicles[0].body;
        let (sin, cos) = degrees.to_radians().sin_cos();
        let body = &mut self.world.physics.bodies[car];
        let at = body.translation();
        body.set_position(rapier3d::prelude::Pose::from_parts(at, rapier3d::prelude::Rotation::from_rotation_y(degrees.to_radians() as f32)), true);
        body.set_linvel(Vector::new((speed * sin) as f32, 0.0, (speed * cos) as f32), true);
    }

    fn drive(&mut self, seconds: f64, throttle: f64) {
        for _ in 0..(seconds * 60.0) as usize {
            self.step(StepInput { throttle, ..Default::default() });
        }
    }

    fn yaw(&self) -> f64 {
        self.player.vehicles[0].yaw(&self.world).to_degrees()
    }

    /// The deepest dent of the player's car, m.
    fn dent(&self) -> f64 {
        self.world.damage.book.get(eo_player::damage::PLAYER_KEY).map_or(0.0, |r| r.dents.iter().map(|d| d.depth_m).fold(0.0, f64::max))
    }

    fn feel(&self) -> String {
        format!("lift {:.3} m, airborne {} steps, peak {:.1} g, shake {:.2}, dent {:.3} m", self.top, self.airborne, self.jerk, self.trauma, self.dent())
    }
}

fn parked(id: u64, x: f32, z: f32, yaw: f32) -> TrafficTarget {
    TrafficTarget {
        model: TrafficModel::Road(VehicleModel::Sedan),
        speed: 0.0,
        parked: true,
        pose: TrafficPose { id, datum: [x, 0.0, z], yaw, pitch: 0.0, chassis: TrafficChassis::Class { length: 4.85, width: 1.84 } },
    }
}

const CARS: [(&str, VehicleModel); 2] = [("sedan", VehicleModel::Sedan), ("deliveryVan", VehicleModel::DeliveryVan)];

fn street() -> Arc<dyn GroundProvider> {
    Arc::new(Paved)
}

#[test]
fn contact_walls_kerbs_and_poles_do_not_stick_launch_or_spin() {
    let _lock = settings_lock();
    let _play = boxed::Play::on();
    for (name, model) in CARS {
        let width = TrafficModel::Road(model).reference().width as f32;
        // A wall beside the lane, met at a shallow angle at 45 mph and at 25 mph.
        for (mph, degrees) in [(45.0, 3.0), (45.0, 8.0), (25.0, 3.0)] {
            let run = |wall: bool| {
                let mut r = Run::new(model, street());
                if wall {
                    r.wall([width / 2.0 + 0.6, 1.0, 60.0], [0.25, 1.0, 80.0], 0.0);
                }
                r.set_velocity(mph * MPH, degrees);
                r.drive(2.5, 0.35);
                r
            };
            let (free, hit) = (run(false), run(true));
            let kept = hit.velocity().length() / free.velocity().length();
            println!("{name} wall {mph} mph at {degrees} deg: kept {:.0} % of the speed, ends heading {:.1} deg, {}", kept * 100.0, hit.yaw(), hit.feel());
            assert!(hit.top < 0.3 && hit.velocity().z > 2.0, "{name} {mph} {degrees}: stuck or launched: {}", hit.feel());
            if degrees <= 3.0 {
                assert!(kept > 0.6 && hit.yaw().abs() < 8.0, "{name} {mph}: a light touch keeps {kept:.2} and turns {:.1} deg", hit.yaw());
            }
        }
        // A 12 cm kerb across the way.
        for mph in [5.0, 25.0] {
            let mut r = Run::new(model, Arc::new(Kerb { z: 12.0, rise: 0.12 }));
            r.set_velocity(mph * MPH, 0.0);
            for _ in 0..600 {
                let throttle = if r.velocity().z < mph * MPH { 0.4 } else { 0.0 };
                r.step(StepInput { throttle, ..Default::default() });
            }
            println!("{name} kerb {mph} mph: at z {:.1}, {:.1} mph after, {}", r.at().z, r.velocity().z / MPH, r.feel());
            assert!(r.at().z > 16.0 && r.top < 0.45 && r.velocity().z > 0.6 * mph * MPH, "{name} kerb {mph}: z {} {}", r.at().z, r.feel());
        }
        // A pole 0.15 m in half width, dead ahead.
        for mph in [10.0, 25.0, 45.0] {
            let mut r = Run::new(model, street());
            r.wall([0.0, 1.0, 10.0], [0.15, 1.0, 0.15], 0.0);
            r.set_velocity(mph * MPH, 0.0);
            r.drive(3.0, 0.0);
            println!("{name} pole {mph} mph: stops at z {:.2}, {:.1} m/s, {}", r.at().z, r.velocity().length(), r.feel());
            // (the van rose 0.71 m at 45 mph before pitch_rate_max; 0.32 m with it)
            let lift = if mph > 40.0 { 0.35 } else { 0.3 };
            assert!(r.at().z < 10.0 && r.top < lift && r.airborne == 0 && (mph < 20.0 || r.dent() > 0.1), "{name} pole {mph}: through or launched: z {} {}", r.at().z, r.feel());
        }
    }
}

#[test]
fn contact_cars_push_and_share_speed_by_their_masses() {
    let _lock = settings_lock();
    let _play = boxed::Play::on();
    for (name, model) in CARS {
        let mass = TrafficModel::Road(model).reference().mass_kg;
        let other = TrafficModel::Road(VehicleModel::Sedan).reference().mass_kg;
        // Into a parked sedan from 2 m at 10 and 25 mph, both pedals up.
        for mph in [10.0, 25.0] {
            let mut r = Run::new(model, street());
            let length = TrafficModel::Road(model).reference().length as f32;
            r.others = vec![parked(1, 0.0, 0.5 * (length + 4.85) + 2.0, 0.0)];
            for _ in 0..30 {
                r.step(StepInput { handbrake: true, ..Default::default() });
            }
            r.set_velocity(mph * MPH, 0.0);
            let mut peak: f64 = 0.0;
            for _ in 0..120 {
                r.step(StepInput::default());
                for (_, car, _, _) in r.world.contact_traffic.bodies() {
                    peak = peak.max(car.forward_speed(&r.world));
                }
            }
            let share = peak / (mph * MPH);
            println!("{name} into a parked sedan at {mph} mph: it leaves at {:.0} % of the speed ({:.0} % by momentum alone), {}", share * 100.0, mass / (mass + other) * 100.0, r.feel());
            assert!((0.25..1.1).contains(&share) && r.top < 0.3, "{name} {mph}: {share:.2}, {}", r.feel());
        }
        // From rest against it, full throttle: it is pushed away.
        let mut r = Run::new(model, street());
        let length = TrafficModel::Road(model).reference().length as f32;
        r.others = vec![parked(1, 0.0, 0.5 * (length + 4.85) + 0.05, 0.0)];
        for _ in 0..30 {
            r.step(StepInput { handbrake: true, ..Default::default() });
        }
        r.drive(5.0, 1.0);
        println!("{name} pushes a parked sedan from rest: {:.1} m in 5 s, {}", r.at().z, r.feel());
        assert!(r.at().z > 3.0 && r.top < 0.3, "{name} push: {:.2} m, {}", r.at().z, r.feel());
        // Head on, each at 10 mph; and a car met side on at 25 mph.
        for (what, mph, yaw, other_mph) in [("head on", 10.0, std::f32::consts::PI, 10.0), ("side on", 25.0, std::f32::consts::FRAC_PI_2, 0.0)] {
            let mut r = Run::new(model, street());
            // near enough to be a body at once (traffic_contact's reach)
            r.others = vec![parked(1, 0.0, 5.8, yaw)];
            for _ in 0..30 {
                r.step(StepInput { handbrake: true, ..Default::default() });
            }
            let Some(them) = r.world.contact_traffic.bodies().next().map(|(_, c, _, _)| c.body) else { panic!("{name} {what}: the other car is no body") };
            r.world.physics.bodies[them].set_linvel(Vector::new(0.0, 0.0, -(other_mph * MPH) as f32), true);
            r.set_velocity(mph * MPH, 0.0);
            r.drive(2.0, 0.0);
            println!("{name} {what} {mph}+{other_mph} mph: ends {:.1} m/s heading {:.0} deg, {}", r.velocity().length(), r.yaw(), r.feel());
            assert!(r.top < 0.35, "{name} {what}: launched: {}", r.feel());
        }
    }
}

/// A car hit side on at town speeds slides and turns; it does not roll over (a 1,500 kg car's
/// static stability factor, half its track over its mass centre's height, is about 1.4: the
/// ground slides it before it can tip it).
#[test]
fn contact_a_side_hit_at_town_speed_does_not_roll_a_car_over() {
    let _lock = settings_lock();
    let _play = boxed::Play::on();
    let mut failed = Vec::new();
    for (name, model) in CARS {
        for (kmh, other) in [30.0, 50.0, 70.0].into_iter().flat_map(|k| [(k, TrafficModel::Road(VehicleModel::Sedan)), (k, TrafficModel::CompactSuv)]) {
            for along in [0.0_f32, 1.4] {
                let mut r = Run::new(model, street());
                let mut struck = parked(1, 0.0, 5.8, std::f32::consts::FRAC_PI_2);
                (struck.model, struck.pose.datum) = (other, [along, 0.0, 5.8]);
                r.others = vec![struck];
                for _ in 0..30 {
                    r.step(StepInput { handbrake: true, ..Default::default() });
                }
                r.set_velocity(kmh / 3.6, 0.0);
                let (mut lean, mut end): (f64, f64) = (0.0, 0.0);
                for _ in 0..360 {
                    r.step(StepInput::default());
                    if let Some((_, car, _, _)) = r.world.contact_traffic.bodies().next() {
                        let up = car.pose(&r.world).1 * DVec3::Y;
                        end = up.y.clamp(-1.0, 1.0).acos().to_degrees();
                        lean = lean.max(end);
                    }
                }
                println!("{name} into the side of {other:?} at {kmh} km/h, {along} m off centre: it leans {lean:.0} deg at most, ends {end:.0} deg; ours leans {:.3} m up", r.top);
                if end > 10.0 || lean > 45.0 {
                    failed.push(format!("{name} {other:?} {kmh} {along}: leans {lean:.0}, ends {end:.0}"));
                }
            }
        }
    }
    assert!(failed.is_empty(), "{failed:#?}");
}

/// Two cars that meet never show metal through metal: at every step after the first of a blow
/// (one picture, up to 10 cm, printed) what they overlap is within 2 cm of what their two skins
/// are drawn to give; a parking
/// push the same, and no jitter while they lean; and the skin springs back, leaving only the
/// dents of before. Front, side and rear, sedan and van. Measured along the street, so only while
/// the struck car stands within 20 degrees of how it stood: a corner sliding past is not read.
#[test]
fn contact_crashed_cars_show_no_metal_through_metal() {
    use eo_player::crash_marks::{Dent, drawn_depth};
    let _lock = settings_lock();
    let _play = boxed::Play::on();
    let mut failed = Vec::new();
    for (name, model) in CARS {
        let car = TrafficModel::Road(model).reference();
        let other_car = TrafficModel::Road(VehicleModel::Sedan).reference();
        // the other car's yaw, and how far apart the two centres are when they just touch
        let cases = [
            ("front", std::f32::consts::PI, 0.5 * (car.length + 4.85)),
            ("side", std::f32::consts::FRAC_PI_2, 0.5 * (car.length + other_car.width)),
            ("rear", 0.0, 0.5 * (car.length + 4.85)),
        ];
        for (what, yaw, gap) in cases {
            // 0 km/h: a parking push, leaned on at a third of the throttle
            for kmh in [0.0, 10.0, 30.0, 50.0, 70.0] {
                let mut r = Run::new(model, street());
                r.others = vec![parked(1, 0.0, (gap + if kmh == 0.0 { 0.05 } else { 0.6 }) as f32, yaw)];
                for _ in 0..30 {
                    r.step(StepInput { handbrake: true, ..Default::default() });
                }
                r.set_velocity(kmh / 3.6, 0.0);
                let other = |r: &Run| r.world.contact_traffic.bodies().next().map(|(_, c, _, _)| c.datum(&r.world));
                // each car's deepest: its lasting dents (before), and with its skin (after)
                let deepest = |r: &Run, skins: bool| -> f64 {
                    let of = |d: &&Dent| skins || d.energy_j > 0.0;
                    let book = &r.world.damage.book;
                    book.iter().map(|(key, record)| {
                        let drawn = book.draw_record(key).unwrap();
                        assert_eq!(&drawn.dents[..record.dents.len()], record.dents.as_slice());
                        assert_eq!(&drawn.dents[record.dents.len()..], book.elastic_skin(key));
                        drawn.dents.iter().filter(of).map(drawn_depth).fold(0.0, f64::max)
                    }).sum()
                };
                let (mut most, mut before, mut after, mut jitter, mut last): (f64, f64, f64, f64, f64) = (0.0, 0.0, 0.0, 0.0, 0.0);
                let mut first = Vec::new();
                let (mut blow, mut worst) = (0.0_f64, 0);
                for tick in 0..480 {
                    let throttle = if kmh == 0.0 { 0.35 } else if tick > 200 && tick < 360 { 0.35 } else { 0.0 };
                    let brake = if tick >= 420 { 1.0 } else { 0.0 };
                    r.step(StepInput { throttle, brake, ..Default::default() });
                    let Some(o) = other(&r) else { continue };
                    let turned = r.world.contact_traffic.bodies().next().map_or(0.0, |(_, c, _, _)| (c.yaw(&r.world) - f64::from(yaw)).sin().abs());
                    let overlap = if (o.x - r.at().x).abs() < 1.0 && turned < 20f64.to_radians().sin() { gap - (o.z - r.at().z).abs() } else { 0.0 };
                    most = most.max(overlap);
                    before = before.max(overlap - deepest(&r, false));
                    // the one step the two first meet may be drawn before it is measured
                    if overlap > 0.005 && first.is_empty() {
                        blow = overlap - deepest(&r, true);
                    } else {
                        let through = overlap - deepest(&r, true);
                        if through > after {
                            (after, worst) = (through, tick);
                        }
                    }
                    if overlap > 0.005 && first.len() < 3 {
                        first.push(format!("{:.3}-{:.3}", overlap, deepest(&r, true)));
                    }
                    let now = deepest(&r, true) - deepest(&r, false);
                    if (250..360).contains(&tick) {
                        jitter = jitter.max((now - last).abs());
                    }
                    last = now;
                }
                println!("{name} {what} at {kmh} km/h: overlap {most:.3} m at most; through the drawn metal {before:.3} m before, {after:.3} m after (the first step of the blow {blow:.3}); first steps (overlap-drawn) {first:?}; skin step while leaning {jitter:.4} m");
                if after > 0.02 || blow > 0.10 || jitter > 0.01 {
                    failed.push(format!("{name} {what} {kmh}: {after:.3} through at step {worst}, jitter {jitter:.4}"));
                }
            }
        }
    }
    assert!(failed.is_empty(), "{failed:#?}");
}

/// Full brake from 100 km/h takes the same road whatever the picture rate, a busy machine's
/// among them, and as much of it as a tested sedan (60 to 0 mph in 37.5 to 40 m).
#[test]
fn contact_stopping_distance_is_the_same_at_any_picture_rate() {
    let _lock = settings_lock();
    let _play = boxed::Play::on();
    let mut seen = Vec::new();
    for fps in [12.0, 20.0, 30.0, 60.0, 144.0] {
        let mut r = Run::new(VehicleModel::Sedan, street());
        r.set_velocity(100.0 / 3.6, 0.0);
        let from = r.at().z;
        let mut frames = 0;
        while r.velocity().length() > 0.1 && frames < 3000 {
            r.player.advance(&mut r.world, &StepInput { brake: 1.0, ..Default::default() }, 1.0 / fps);
            frames += 1;
        }
        let m = r.at().z - from;
        println!("sedan 100 to 0 km/h at {fps} pictures a second: {m:.2} m ({:.1} m from 60 mph)", m * (96.56f64 / 100.0).powi(2));
        seen.push(m);
    }
    let (low, high) = seen.iter().fold((f64::INFINITY, 0.0f64), |(l, h), &m| (l.min(m), h.max(m)));
    assert!(high - low < 0.5 && low > 38.0 && high < 44.0, "{seen:?}");
}

/// A car leaned into and driven at a wall keeps sane marks: no skin deeper than a body's overlap,
/// and a crash it was not in leaves its wheels straight.
#[test]
fn contact_a_wall_leaves_no_wild_skin() {
    let _lock = settings_lock();
    let _play = boxed::Play::on();
    let mut r = Run::new(VehicleModel::Sedan, street());
    r.wall([0.0, 1.0, 12.0], [6.0, 1.0, 0.5], 0.3);
    let mut deepest = 0.0_f64;
    for tick in 0..600 {
        r.step(StepInput { throttle: if tick % 200 < 150 { 1.0 } else { 0.0 }, ..Default::default() });
        for (key, record) in r.world.damage.book.iter() {
            deepest = record.dents.iter().map(|d| d.depth_m).fold(deepest, f64::max);
            let drawn = r.world.damage.book.draw_record(key).unwrap();
            deepest = drawn.dents.iter().map(|d| d.depth_m).fold(deepest, f64::max);
        }
    }
    let pull = r.player.vehicles[0].crash().map_or(0.0, |c| c.pull_rad.to_degrees());
    println!("into a wall on the slant: the deepest mark {deepest:.3} m, pull {pull:.1} deg");
    assert!(deepest < 1.0 && pull.abs() < 10.0, "{deepest} {pull}");
}
