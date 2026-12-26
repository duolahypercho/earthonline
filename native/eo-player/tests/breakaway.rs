//! Street furniture that gives way (breakaway.rs, `--breakaway-props`): what a sedan loses to a
//! bin, a hydrant, a sign post and a rigid pole, the momentum of the pair, and the bounds. The
//! boxes are the props' own sizes; their masses and strengths come from `data/breakaway.json`.

use eo_player::breakaway::{HOLD_M, MAX_LIVE, RESTORE_M, table};
use eo_player::solids::{SolidBox, SolidSource, TileSolids};
use eo_player::vehicle::{Vehicle, VehicleSpec};
use eo_player::world::{BuildingSet, CollisionWorld, GroundProvider, TileKey, layer};
use eo_player::{Mode, Player, StepInput};
use glam::DVec3;
use rapier3d::prelude::*;
use std::sync::Arc;
use std::time::Instant;

struct Flat;

impl GroundProvider for Flat {
    fn ground_y(&self, _x: f64, _z: f64) -> f64 {
        0.0
    }
}

/// A prop as a block: its kind, place, and size (width, height, depth).
#[derive(Clone)]
struct Prop(&'static str, [f64; 2], [f64; 3]);

const BIN: [f64; 3] = [0.6, 1.05, 0.6];
const HYDRANT: [f64; 3] = [0.5, 0.78, 0.44];
const POST: [f64; 3] = [0.06, 3.0, 0.06];

/// Props as a source, breakable where the table says so.
struct Props(Vec<Prop>);

impl SolidSource for Props {
    fn tile(&self, key: TileKey, _: &[u32]) -> TileSolids {
        let mut out = TileSolids::default();
        for (index, Prop(kind, [x, z], size)) in self.0.iter().enumerate().filter(|(_, p)| TileKey::of(p.1[0], p.1[1]) == key) {
            let block = |x: f64, z: f64, top: f64| SolidBox { center: [x, 0.5 * top, z], half: [0.5 * size[0], 0.5 * top, 0.5 * size[2]], yaw: 0.0, support: false };
            out.add_object(kind, index as u32, [*x, 0.0, *z], 0.0, [block(*x, *z, size[1].min(1.8))], || vec![block(0.0, 0.0, size[1])]);
        }
        out
    }
}

fn world(props: Vec<Prop>, on: bool) -> CollisionWorld {
    let buildings = BuildingSet::empty().with_solids(vec![Arc::new(Props(props))]);
    let mut world = CollisionWorld::new(Arc::new(Flat), Arc::new(buildings), 1);
    world.breakaway.set_on(on);
    world.load_blocking(DVec3::ZERO, 150.0);
    world
}

/// A sedan standing at the origin, settled, then sent along +z at `speed`, out of gear.
fn sedan(world: &mut CollisionWorld, spec: VehicleSpec, speed: f64) -> Vehicle {
    let mut car = Vehicle::spawn(world, spec, DVec3::ZERO, 0.0);
    for _ in 0..60 {
        car.pre_step(world, 0.0, 0.0, 0.0, false, false);
        world.step_physics();
    }
    world.physics.bodies[car.body].set_linvel(Vector::new(0.0, 0.0, speed as f32), true);
    car
}

fn momentum(world: &CollisionWorld, body: RigidBodyHandle) -> f64 {
    let b = &world.physics.bodies[body];
    f64::from(b.mass()) * f64::from(b.linvel().z)
}

struct Outcome {
    before: f64,
    /// The car's speed once it and the prop have parted.
    after: f64,
    broke: usize,
    /// Momentum along the road that the car, the prop, the ground's impulse and the wheels' drag
    /// do not account for, over the car's own.
    unbalanced: f64,
}

/// Send a sedan at `speed` into one prop, 0.4 s ahead of its bumper.
fn hit(kind: &'static str, size: [f64; 3], speed: f64) -> (Outcome, CollisionWorld, Vehicle) {
    let spec = VehicleSpec::sedan();
    let z = 0.5 * (spec.length + size[2]) + 0.4 * speed;
    let mut w = world(vec![Prop(kind, [0.0, z], size)], true);
    let mut car = sedan(&mut w, spec, speed);
    let mut out = Outcome { before: speed, after: speed, broke: 0, unbalanced: 0.0 };
    for step in 0..240 {
        let last = momentum(&w, car.body);
        car.pre_step(&mut w, 0.0, 0.0, 0.0, false, false);
        // the engine's drag on the wheels
        let mut drag = last - momentum(&w, car.body);
        w.step_physics();
        for e in w.breakaway.take_events() {
            out.before = last / f64::from(w.physics.bodies[car.body].mass());
            out.broke += 1;
            println!("{kind} at {speed} m/s: closing {:.2} m/s, {:.0} N s, {:.0} of them to the ground", e.closing_mps, e.impulse_ns, e.ground_ns);
            // they meet in one of the next steps, and part in it
            for _ in 0..3 {
                let rolling = momentum(&w, car.body);
                car.pre_step(&mut w, 0.0, 0.0, 0.0, false, false);
                drag += rolling - momentum(&w, car.body);
                w.step_physics();
            }
            let prop = w.breakaway.loose()[0].body();
            // (what is left is the prop's own scrape along the ground)
            out.unbalanced = (momentum(&w, car.body) + momentum(&w, prop) + e.ground_ns + drag - last) / last;
            out.after = momentum(&w, car.body) / f64::from(w.physics.bodies[car.body].mass());
        }
        if out.broke > 0 || (step > 60 && car.forward_speed(&w).abs() < 0.05) {
            break;
        }
    }
    if out.broke == 0 {
        out.after = car.forward_speed(&w);
    }
    println!("{kind} at {speed} m/s: {:.2} -> {:.2} m/s, broke {}, momentum off by {:.2} %", out.before, out.after, out.broke, 100.0 * out.unbalanced);
    (out, w, car)
}

#[test]
fn a_sedan_goes_through_a_bin_and_a_hydrant_and_stops_at_a_pole() {
    let (bin, mut w, mut car) = hit("wasteBin", BIN, 14.0);
    let (hydrant, ..) = hit("hydrant", HYDRANT, 14.0);
    let (post, ..) = hit("signPole", POST, 14.0);
    let (pole, ..) = hit("lampCobra", [0.25, 9.0, 0.25], 14.0);
    for o in [&bin, &hydrant, &post] {
        assert_eq!(o.broke, 1);
        assert!(o.unbalanced.abs() < 0.02, "momentum off by {:.2} %", 100.0 * o.unbalanced);
    }
    let lost = |o: &Outcome| o.before - o.after;
    assert!(lost(&bin) > 0.2 && lost(&bin) < 1.5, "a bin takes little: {:.2} m/s", lost(&bin));
    assert!(lost(&hydrant) > 0.3 && lost(&hydrant) < 2.5, "a hydrant takes some: {:.2} m/s", lost(&hydrant));
    assert!(lost(&post) > 0.0 && lost(&post) < lost(&hydrant), "a sign post least: {:.2} m/s", lost(&post));
    assert_eq!(pole.broke, 0);
    assert!(pole.after.abs() < 1.0, "a lamp post stops the car: {:.2} m/s", pole.after);

    // the bin flies clear of the place it stood in, and settles on the ground
    let home = DVec3::from(w.breakaway.loose()[0].home);
    for _ in 0..60 * 15 {
        car.pre_step(&mut w, 0.0, 0.0, 1.0, false, false);
        w.step_physics();
    }
    let l = &w.breakaway.loose()[0];
    let (at, _) = l.pose(None);
    let body = &w.physics.bodies[l.body()];
    println!("the bin lies {:.1} m from its place, {:.2} m up, asleep: {}", at.distance(home), at.y, body.is_sleeping());
    assert!(at.distance(home) > 3.0, "it went {:.2} m", at.distance(home));
    assert!(body.is_sleeping() && !l.is_moving(), "it has not settled");
    assert!((-0.1..1.0).contains(&at.y), "it lies at {:.2} m", at.y);
}

#[test]
fn a_parking_bump_breaks_nothing() {
    for (kind, size) in [("wasteBin", BIN), ("hydrant", HYDRANT), ("signPole", POST), ("newsBox", BIN)] {
        let (o, w, _) = hit(kind, size, 1.5);
        assert!(o.broke == 0 && w.breakaway.loose().is_empty(), "{kind} broke at 1.5 m/s");
        assert!(o.after < 0.3, "{kind} did not stop the car: {:.2} m/s", o.after);
    }
}

#[test]
fn a_walker_cannot_break_a_prop() {
    let mut w = world(vec![Prop("newsBox", [5.0, 0.0], BIN), Prop("wasteBin", [5.0, 3.0], BIN)], true);
    for z in [0.0, 3.0] {
        let mut player = Player::new(DVec3::new(0.0, 0.0, z), std::f64::consts::FRAC_PI_2);
        for _ in 0..60 * 6 {
            player.fixed_step(&mut w, &StepInput { move_y: 1.0, sprint: true, ..Default::default() });
        }
        assert!(player.character.feet().x < 5.0 - 0.3, "walked through it");
    }
    assert!(w.breakaway.loose().is_empty() && w.breakaway.take_events().is_empty());
}

/// FHWA's rule for small sign supports (letter SS-36, after NCHRP 350): an 820 kg car at 35 and
/// at 100 km/h loses no more than 5 m/s.
#[test]
fn a_sign_post_meets_the_breakaway_rule() {
    let post = table().kinds.iter().find(|k| k.name == "signPole").and_then(|k| k.gives).unwrap();
    for kmh in [35.0, 100.0] {
        let (u, m) = (kmh / 3.6, 820.0);
        let ground = eo_player::breakaway::breaking_impulse(&post, table().crush_stiffness_per_kg, m, 1.0 / m, u).expect("it breaks");
        let left = u - ground / m;
        let lost = u - left + (1.0 + table().restitution) * left * post.mass_kg / (m + post.mass_kg);
        println!("an 820 kg car at {kmh} km/h loses {lost:.2} m/s to a sign post");
        assert!(lost < 5.0);
    }
}

/// Why the test comes before the step: the solver has stopped the car by the time its contacts
/// can be read.
#[test]
fn a_contact_read_after_the_step_is_too_late() {
    let spec = VehicleSpec::sedan();
    let z = 0.5 * spec.length + 6.0;
    let mut w = world(vec![Prop("hydrant", [0.0, z], HYDRANT)], false);
    let mut car = sedan(&mut w, spec, 14.0);
    for _ in 0..120 {
        car.pre_step(&mut w, 0.0, 0.0, 0.0, false, false);
        let before = car.forward_speed(&w);
        w.step_physics();
        let pushed = w.physics.narrow_phase.contact_pairs_with(car.collider).any(|p| {
            p.solver_manifolds().iter().any(|m| m.data.normal.y.abs() < 0.5 && m.points.iter().any(|p| p.data.impulse > 0.0))
        });
        if pushed {
            let after = car.forward_speed(&w);
            println!("the first step with a contact impulse: {before:.2} -> {after:.2} m/s");
            assert!(after < 0.5 * before, "{before:.2} -> {after:.2} m/s");
            return;
        }
    }
    panic!("the car never met the hydrant");
}

/// Every number of the bodies, as bits, over a drive into a hydrant.
fn drive(props: bool, on: bool) -> Vec<u32> {
    let mut w = world(if props { vec![Prop("hydrant", [0.0, 20.0], HYDRANT)] } else { vec![] }, on);
    let mut player = Player::new(DVec3::new(0.0, 0.0, -3.0), 0.0);
    player.spawn_vehicle(&mut w, 0.0, 0.0, 0.0);
    for _ in 0..60 {
        player.fixed_step(&mut w, &StepInput::default());
    }
    player.fixed_step(&mut w, &StepInput { vehicle_toggle: true, ..Default::default() });
    assert_eq!(player.mode, Mode::Driving(0));
    let mut bits = vec![];
    for i in 0..60 * 5 {
        player.fixed_step(&mut w, &StepInput { throttle: 0.6, steer: if i % 2 == 0 { 0.05 } else { -0.05 }, ..Default::default() });
        w.pump(player.vehicles[0].datum(&w));
        for (_, b) in w.physics.rigid_bodies() {
            let p = b.position();
            bits.extend(p.translation.to_array().iter().chain(&p.rotation.to_array()).chain(&b.linvel().to_array()).chain(&b.angvel().to_array()).map(|v| v.to_bits()));
        }
    }
    bits
}

/// Off, a source that names its breakable props gives the world it gave without them; on, a drive
/// that meets none is the same as well.
#[test]
fn off_is_the_same_bit_for_bit() {
    /// The same boxes, with nothing said about what gives way.
    struct Boxes(Props);
    impl SolidSource for Boxes {
        fn tile(&self, key: TileKey, ids: &[u32]) -> TileSolids {
            TileSolids { breakables: vec![], ..self.0.tile(key, ids) }
        }
    }
    let run = |named: bool| {
        let props = Props(vec![Prop("hydrant", [0.0, 12.0], HYDRANT), Prop("wasteBin", [1.0, 40.0], BIN)]);
        let source: Arc<dyn SolidSource> = if named { Arc::new(props) } else { Arc::new(Boxes(props)) };
        let mut w = CollisionWorld::new(Arc::new(Flat), Arc::new(BuildingSet::empty().with_solids(vec![source])), 1);
        w.load_blocking(DVec3::ZERO, 150.0);
        let mut car = sedan(&mut w, VehicleSpec::sedan(), 14.0);
        let mut bits = vec![];
        for _ in 0..200 {
            car.pre_step(&mut w, 0.0, 0.5, 0.0, false, false);
            w.step_physics();
            let b = &w.physics.bodies[car.body];
            bits.extend(b.position().translation.to_array().iter().chain(&b.position().rotation.to_array()).chain(&b.linvel().to_array()).map(|v| v.to_bits()));
        }
        assert!(w.breakaway.loose().is_empty());
        bits
    };
    assert!(run(true) == run(false), "off, naming the props changed the world");
    assert!(drive(false, true) == drive(false, false), "on, with no prop, the world changed");
    assert!(drive(true, true) != drive(true, false), "on, the hydrant gives way");
}

/// Whether a body standing at the prop's place would meet it.
fn stands(w: &mut CollisionWorld, x: f64, z: f64) -> bool {
    w.physics.detect_collisions(&(), &());
    let from = DVec3::new(x, 0.4, z - 3.0);
    w.raycast(from, DVec3::Z, 4.0, layer::WORLD, None).is_some_and(|h| (h.point.z - z).abs() < 0.6 && w.physics.colliders[h.collider].parent().is_none())
}

#[test]
fn a_tile_that_comes_back_leaves_the_broken_prop_out_until_both_are_far() {
    let spec = VehicleSpec::sedan();
    let z = 0.5 * spec.length + 6.0;
    let mut w = world(vec![Prop("hydrant", [0.0, z], HYDRANT), Prop("hydrant", [6.0, z], HYDRANT)], true);
    assert!(stands(&mut w, 0.0, z) && stands(&mut w, 6.0, z));
    let mut car = sedan(&mut w, spec, 14.0);
    for _ in 0..60 * 8 {
        car.pre_step(&mut w, 0.0, 0.0, 1.0, false, false);
        w.step_physics();
    }
    assert_eq!(w.breakaway.loose().len(), 1);
    assert!(!stands(&mut w, 0.0, z) && stands(&mut w, 6.0, z), "only the one that was struck is gone");
    let lies = w.breakaway.loose()[0].pose(None).0;
    // the car is not what this is about
    w.physics.remove_body(car.body);

    let away = |w: &mut CollisionWorld, x: f64| {
        for _ in 0..400 {
            w.pump(DVec3::new(x, 0.0, 0.0));
            w.step_physics();
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
    };
    // past the tiles' drop radius, short of the restore distance: the tile goes and comes back
    // (its tile runs from x = 0 to 128)
    away(&mut w, -300.0);
    assert!(!w.is_resident(0.0, z), "the tile is still in");
    assert!(w.breakaway.loose()[0].is_held(), "held once {HOLD_M} m away");
    away(&mut w, 0.0);
    assert!(w.is_resident(0.0, z) && w.is_resident(6.0, z));
    assert_eq!(w.breakaway.loose().len(), 1);
    assert!(!stands(&mut w, 0.0, z) && stands(&mut w, 6.0, z), "the tile brought the hydrant back beside its loose body");
    assert!(w.breakaway.loose()[0].pose(None).0.distance(lies) < 0.05, "the loose one moved while its ground was away");
    // farther than that it is put back
    away(&mut w, -RESTORE_M - 40.0);
    assert!(w.breakaway.loose().is_empty());
    away(&mut w, 0.0);
    assert!(stands(&mut w, 0.0, z) && stands(&mut w, 6.0, z), "it stands again");
}

/// `n` props in the car's lane.
fn row(kind: &'static str, n: usize, from: f64, gap: f64, size: [f64; 3]) -> Vec<Prop> {
    (0..n).map(|i| Prop(kind, [0.0, from + gap * i as f64], size)).collect()
}

/// Drive a sedan down the lane at a steady `speed` until `until` props are loose.
fn mow(w: &mut CollisionWorld, speed: f64, until: usize) -> Vehicle {
    let mut car = sedan(w, VehicleSpec::sedan(), speed);
    for _ in 0..60 * 30 {
        car.pre_step(w, 0.0, 0.0, 0.0, false, false);
        let b = &mut w.physics.bodies[car.body];
        // held on its line: only the props are under test
        b.set_linvel(Vector::new(0.0, b.linvel().y, speed as f32), true);
        b.set_angvel(Vector::ZERO, true);
        w.step_physics();
        assert!(w.breakaway.live() <= MAX_LIVE, "{} live", w.breakaway.live());
        if w.breakaway.loose().len() >= until {
            break;
        }
    }
    car
}

#[test]
fn no_more_than_the_cap_are_live() {
    let n = MAX_LIVE + 16;
    let mut w = world(row("signPole", n, 6.0, 1.2, POST), true);
    mow(&mut w, 14.0, n);
    let loose = w.breakaway.loose();
    let held = loose.iter().filter(|l| l.is_held()).count();
    println!("{} loose, {} live, {held} held", loose.len(), w.breakaway.live());
    assert_eq!(loose.len(), n, "every post came loose");
    assert_eq!(w.breakaway.live(), MAX_LIVE);
    assert!(loose.iter().filter(|l| l.is_held()).all(|l| w.physics.bodies[l.body()].is_fixed()));
}

/// A row that stands close together goes over together: the one the car has knocked loose does not
/// pin it against the next.
#[test]
fn a_loose_prop_does_not_shield_the_next() {
    for (kind, size, gap) in [("newsBox", [0.5, 1.2, 0.45], 0.5), ("wasteBin", BIN, 1.5)] {
        let mut w = world(row(kind, 4, 6.0, gap, size), true);
        let mut car = sedan(&mut w, VehicleSpec::sedan(), 14.0);
        for _ in 0..60 {
            car.pre_step(&mut w, 0.0, 0.0, 0.0, false, false);
            w.step_physics();
        }
        println!("four of {kind}, {gap} m apart: {} loose, the car still at {:.2} m/s", w.breakaway.loose().len(), car.forward_speed(&w));
        assert_eq!(w.breakaway.loose().len(), 4);
        assert!(car.forward_speed(&w) > 6.0);
    }
}

/// The table's word for each kind: one that `stands` slides and stays upright after a slow hit;
/// a post or a hydrant falls.
#[test]
fn what_stands_stays_upright_and_a_post_falls() {
    for (kind, size, stands) in [("planter", [1.0, 0.8, 1.0], true), ("wasteCarts", [1.4, 1.1, 0.8], true), ("signPole", POST, false), ("hydrant", HYDRANT, false)] {
        let named = table().kinds.iter().find(|k| k.name == kind).and_then(|k| k.gives).unwrap();
        assert_eq!(named.stands, stands, "{kind}");
        let (o, mut w, mut car) = hit(kind, size, if stands { 3.0 } else { 6.0 });
        assert_eq!(o.broke, 1, "{kind} came loose");
        for _ in 0..60 * 6 {
            car.pre_step(&mut w, 0.0, 0.0, 1.0, false, false);
            w.step_physics();
        }
        let up = (w.breakaway.loose()[0].pose(None).1 * DVec3::Y).y;
        println!("{kind}: up {up:.2}");
        assert_eq!(up > 0.9, stands, "{kind}: up {up:.2}");
    }
}

/// A boat's hull adrift (harbour.rs): not a car, and in no car's layer.
#[test]
fn a_boat_adrift_breaks_what_it_strikes() {
    let mut w = world(vec![Prop("wasteBin", [0.0, 6.0], BIN), Prop("bollard", [0.0, 9.0], [0.25, 0.9, 0.25])], true);
    let groups = InteractionGroups::new(layer::BOAT_HULL, layer::WORLD | layer::STREET, InteractionTestMode::And);
    let hull = w.physics.insert_body(RigidBodyBuilder::dynamic().translation(Vector::new(0.0, 0.7, 0.0)).gravity_scale(0.0).linvel(Vector::new(0.0, 0.0, 6.0)).additional_mass(2500.0));
    w.physics.insert_collider(ColliderBuilder::cuboid(1.2, 0.6, 3.0).density(0.0).collision_groups(groups), Some(hull));
    for _ in 0..120 {
        w.step_physics();
    }
    let broke: Vec<_> = w.breakaway.take_events().iter().map(|e| e.kind).collect();
    assert_eq!(broke, ["wasteBin"]);
    assert!(w.physics.bodies[hull].translation().z < 6.5, "the bollard holds it");
}

#[test]
fn an_edit_of_the_table_reaches_the_next_break() {
    use eo_data::material_record::Value;
    // a kind no other test here strikes
    let strength = |force: f64| [("force_n".to_owned(), Value::Number(force))].into();
    let (first, ..) = hit("mailbox", [0.5, 1.2, 0.5], 14.0);
    let before = eo_player::breakaway::table_revision();
    assert!(eo_player::breakaway::replace("prop/mailbox", &strength(900_000.0)).unwrap());
    assert!(eo_player::breakaway::table_revision() > before);
    let (held, ..) = hit("mailbox", [0.5, 1.2, 0.5], 14.0);
    assert!(eo_player::breakaway::replace("prop/mailbox", &Default::default()).unwrap());
    let (again, ..) = hit("mailbox", [0.5, 1.2, 0.5], 14.0);
    assert_eq!((first.broke, held.broke, again.broke), (1, 0, 1));
    assert_eq!(first.after.to_bits(), again.after.to_bits());
    assert!(eo_player::breakaway::replace("prop/mailbox", &strength(-1.0)).is_err(), "under the bound");
}

#[test]
fn a_loose_pose_is_drawn_between_two_steps() {
    let (_, w, _) = hit("wasteBin", BIN, 14.0);
    let l = &w.breakaway.loose()[0];
    assert!(l.is_moving());
    let ((a, qa), (b, qb), (m, qm)) = (l.pose(Some(0.0)), l.pose(None), l.pose(Some(0.5)));
    assert!(a.distance(b) > 0.05 && m.distance((a + b) * 0.5) < 1e-9);
    assert!(qm.angle_between(qa) <= qb.angle_between(qa) + 1e-9 && qm.is_normalized());
}

/// What it costs (`cargo test --release ... breakaway_cost -- --ignored --nocapture`): the whole
/// physics step with 0, 20 and 64 loose bodies, and the step that breaks one in a full tile.
#[test]
#[ignore = "a measurement, not a check"]
fn breakaway_cost() {
    let quiet = |w: &mut CollisionWorld, car: &mut Vehicle, n: usize| {
        let mut us: Vec<f64> = (0..n)
            .map(|_| {
                car.pre_step(w, 0.0, 0.0, 0.0, false, false);
                let t = Instant::now();
                w.step_physics();
                t.elapsed().as_secs_f64() * 1e6
            })
            .collect();
        us.sort_by(f64::total_cmp);
        (us[n / 2], us[n * 95 / 100])
    };
    // a street's worth of props beside the lane, 400 to a tile
    let street = |lane: Vec<Prop>| {
        let mut all = lane;
        all.extend((0..400).map(|i| Prop("signPole", [10.0 + 2.0 * f64::from(i % 20), 2.0 + 6.0 * f64::from(i / 20)], POST)));
        all
    };
    for on in [false, true] {
        let mut w = world(street(vec![]), on);
        let mut car = sedan(&mut w, VehicleSpec::sedan(), 14.0);
        let (p50, p95) = quiet(&mut w, &mut car, 300);
        println!("nothing loose, switch {}: median {p50:.1} us, p95 {p95:.1} us", if on { "on" } else { "off" });
    }
    // (a car climbs over a pile of more bins than that)
    for (n, lane) in [(20, row("wasteBin", 20, 6.0, 1.5, BIN)), (MAX_LIVE, row("signPole", MAX_LIVE, 6.0, 1.2, POST))] {
        let mut w = world(street(lane), true);
        let mut car = mow(&mut w, 14.0, n);
        let (p50, p95) = quiet(&mut w, &mut car, 60);
        println!("{} loose and moving: median {p50:.1} us, p95 {p95:.1} us", w.breakaway.live());
        for _ in 0..60 * 12 {
            car.pre_step(&mut w, 0.0, 0.0, 1.0, false, false);
            w.step_physics();
        }
        let asleep = w.breakaway.loose().iter().filter(|l| w.physics.bodies[l.body()].is_sleeping()).count();
        let (p50, p95) = quiet(&mut w, &mut car, 60);
        println!("{} loose, {asleep} asleep: median {p50:.1} us, p95 {p95:.1} us", w.breakaway.live());
    }
    let mut w = world(street(row("signPole", 30, 6.0, 3.0, POST)), true);
    let mut car = sedan(&mut w, VehicleSpec::sedan(), 14.0);
    let mut breaks = vec![];
    for _ in 0..400 {
        car.pre_step(&mut w, 0.0, 0.0, 0.0, false, false);
        let b = &mut w.physics.bodies[car.body];
        b.set_linvel(Vector::new(0.0, b.linvel().y, 14.0), true);
        b.set_angvel(Vector::ZERO, true);
        let t = Instant::now();
        w.step_physics();
        let us = t.elapsed().as_secs_f64() * 1e6;
        if !w.breakaway.take_events().is_empty() {
            breaks.push(us);
        }
    }
    breaks.sort_by(f64::total_cmp);
    println!("a step that breaks one in a tile of 430: median {:.1} us, worst {:.1} us of {}", breaks[breaks.len() / 2], breaks[breaks.len() - 1], breaks.len());
}
