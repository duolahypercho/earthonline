//! The crash record's fixture (Docs/CAR-MATERIALS-PLAN.md 11.4): the player's sedan driven
//! into a parked sedan through the game's own contact path (`Player::fixed_step`,
//! `ContactTraffic::sync`), each hit's measured loss against the analytic one.
use super::*;
use crate::traffic::{TrafficBodies, TrafficChassis, TrafficPose};
use crate::traffic_contact::{ContactTraffic, TrafficTarget};
use crate::vehicle::{Crash, VehicleConfig, VehicleModel, VehicleSpec};
use crate::world::MovableBox;
use crate::{BuildingSet, CollisionWorld, GroundProvider, Player, StepInput, WeatherPhysics};
use std::f64::consts::{FRAC_PI_2, PI};
use std::sync::Arc;

struct LevelRoad;

#[test]
fn car_damage_counts_partial_compression_but_ignores_excess_solver_rebound() {
    let surface = |e| ColliderBuilder::ball(1.0).restitution(e).build();
    let bumper = surface(0.0);
    let sprung = surface(1.0);
    // At 4 m/s with 2 kg effective mass, 16 J is available. A partial
    // impulse of 4 N s leaves the pair closing at 2 m/s, so 4 J remains.
    let lost = |p, a, b| lost_energy(p, 4.0, 0.5, a, b);
    assert_eq!(lost(4.0, &bumper, &bumper), 12.0);
    assert_eq!(lost(8.0, &bumper, &bumper), 16.0);
    assert_eq!(lost(10.0, &bumper, &bumper), 16.0);
    // The two surfaces average to half restitution. The 2 m/s rebound
    // returns 4 J even if a later positional correction pushes harder.
    assert_eq!(lost(12.0, &bumper, &sprung), 12.0);
    assert_eq!(lost(14.0, &bumper, &sprung), 12.0);
    assert_eq!(lost(16.0, &sprung, &sprung), 0.0);
    assert_eq!(lost_energy(10.0, PRESS_SPEED_MPS, 0.5, &bumper, &bumper), 0.0);
}

impl GroundProvider for LevelRoad {
    fn ground_y(&self, _: f64, _: f64) -> f64 {
        0.0
    }
}

const PARKED: u64 = 17;
const STRIKER: u64 = PLAYER_KEY;
const SEDAN: TrafficModel = TrafficModel::Road(VehicleModel::Sedan);
/// The parked car's place on the striker's line, its front face 5 cm ahead of the striker's.
const GAP_M: f64 = 0.05;
/// How far into the parked car's width the corner hit overlaps, m.
const CORNER_OVERLAP_M: f64 = 0.5;

#[derive(Clone, Copy, Debug, PartialEq)]
enum Place {
    /// Head-on into the parked car's front.
    Front,
    /// Front corner to front corner, `CORNER_OVERLAP_M` overlapping.
    Corner,
    /// Into the middle of the parked car's side.
    Side,
    /// No parked car on the striker's line.
    Away,
}

struct Scene {
    world: CollisionWorld,
    player: Player,
    scripted: TrafficBodies,
    target: TrafficTarget,
}

/// GLB-frame bounds of a drawn sedan (the catalogue's `physical_chassis`), for the frame test.
const MESH_MIN: [f32; 3] = [-0.92, 0.2, -2.42];
const MESH_MAX: [f32; 3] = [0.92, 1.45, 2.43];

fn scene(place: Place, mode: DamageMode, mesh: bool) -> Scene {
    let mut world = CollisionWorld::new(Arc::new(LevelRoad), Arc::new(BuildingSet::empty()), 1);
    world.load_blocking(DVec3::ZERO, 78.0);
    world.damage.set_mode(mode);
    let mut player = Player::new(DVec3::new(-3.0, 0.0, 0.0), 0.0);
    player.spawn_config = VehicleConfig { model: VehicleModel::Sedan, ..Default::default() };
    let car = player.spawn_vehicle(&mut world, 0.0, 0.0, 0.0);
    player.enter_vehicle(car);
    let (length, width) = (player.vehicles[car].spec.length, player.vehicles[car].spec.width);
    let (front, rear) = if mesh { (f64::from(MESH_MAX[2]), f64::from(-MESH_MIN[2])) } else { (length / 2.0, length / 2.0) };
    let reach = length / 2.0 + GAP_M;
    let (datum, yaw) = match place {
        Place::Front => ([0.0, 0.0, reach + front], PI),
        Place::Corner => ([width - CORNER_OVERLAP_M, 0.0, reach + front], PI),
        Place::Side => ([0.0, 0.0, reach + width / 2.0], FRAC_PI_2),
        // Parked in the next street: out of reach, never physical.
        Place::Away => ([40.0, 0.0, 0.0], 0.0),
    };
    let _ = rear;
    let chassis = if mesh {
        TrafficChassis::Mesh {
            min: glam::Vec3::from_array(MESH_MIN),
            max: glam::Vec3::from_array(MESH_MAX),
            wheels: [[0.79, 1.46], [-0.79, 1.46], [0.79, -1.37], [-0.79, -1.37]],
            wheel_radius: 0.33,
            cabin: None,
        }
    } else {
        TrafficChassis::Class { length: length as f32, width: width as f32 }
    };
    let target = TrafficTarget {
        model: SEDAN,
        speed: 0.0,
        parked: true,
        pose: TrafficPose { id: PARKED, datum: datum.map(|v| v as f32), yaw: yaw as f32, pitch: 0.0, chassis },
    };
    let mut s = Scene { world, player, scripted: TrafficBodies::default(), target };
    for _ in 0..60 {
        s.step(StepInput::default());
    }
    assert_eq!(s.world.contact_traffic.body(PARKED).is_some(), place != Place::Away, "the parked car is physical when near");
    assert!(s.world.damage.book.is_empty() && !s.world.damage.book.gathering(), "settling touches nothing");
    s
}

impl Scene {
    fn step(&mut self, input: StepInput) {
        let car = &self.player.vehicles[0];
        let near = car.datum(&self.world);
        let speed = car.forward_speed(&self.world);
        ContactTraffic::sync(&mut self.world, &mut self.scripted, near, speed, WeatherPhysics::default(), [self.target]);
        self.player.fixed_step(&mut self.world, &input);
    }

    fn linvel(&self, body: RigidBodyHandle) -> DVec3 {
        DVec3::from(self.world.physics.bodies[body].linvel().to_array().map(f64::from))
    }

    /// Drive the striker at `kmh` along +z into the parked car; the closing velocity at the
    /// step of first contact, and the first window's measured loss once it has closed.
    fn strike(&mut self, kmh: f64, steps: usize) -> Strike {
        self.strike_across(kmh, 0.0, steps)
    }

    /// `strike`, the striker's velocity turned `across` radians toward +x (it crabs: the body
    /// keeps its heading).
    fn strike_across(&mut self, kmh: f64, across: f64, steps: usize) -> Strike {
        let body = self.player.vehicles[0].body;
        let v = self.linvel(body);
        let go = DVec3::new(across.sin() * kmh / 3.6, v.y, across.cos() * kmh / 3.6);
        self.world.physics.bodies[body].set_linvel(go.as_vec3().to_array().into(), true);
        let mut out = Strike { closing: None, energy_j: 0.0, at: [DVec3::ZERO; 2], dir: [DVec3::ZERO; 2] };
        let pair = (PARKED, STRIKER);
        let mut first = None;
        for _ in 0..steps {
            let parked = self.world.contact_traffic.body(PARKED).map_or(DVec3::ZERO, |b| self.linvel(b));
            let rel = self.linvel(body) - parked;
            self.step(StepInput::default());
            if let Some(e) = self.world.damage.book.open.get(&pair) {
                if first.is_none() {
                    first = Some(e.first);
                    out.closing = Some(rel);
                }
                if Some(e.first) == first && e.energy_j > 0.0 {
                    out.energy_j = e.energy_j;
                    // The pair is keyed low first: the parked car, then the striker.
                    out.at = [e.weighted_point[1] / e.energy_j, e.weighted_point[0] / e.energy_j];
                    out.dir = [e.weighted_inward[1].normalize(), e.weighted_inward[0].normalize()];
                }
            }
        }
        out
    }
}

struct Strike {
    /// Striker minus parked velocity, the step before first contact.
    closing: Option<DVec3>,
    /// The first window's loss, J.
    energy_j: f64,
    /// Its centre and push in each car's own frame (striker, parked).
    at: [DVec3; 2],
    dir: [DVec3; 2],
}

/// The inverse effective mass of `body` along `dir` at `point` (both in the car's own frame).
fn inverse_mass(body: &RigidBody, half_height: f64, point: DVec3, dir: DVec3) -> f64 {
    let m = &body.mass_properties().local_mprops;
    let com = model_point(DVec3::from(m.local_com.to_array().map(f64::from)), half_height);
    let arm = (point - com).cross(dir.normalize());
    let frame = DQuat::from_array(m.principal_inertia_local_frame.to_array().map(f64::from));
    let a = frame.inverse() * arm;
    let inv = DVec3::from(m.inv_principal_inertia.to_array().map(f64::from));
    f64::from(m.inv_mass) + a.x * a.x * inv.x + a.y * a.y * inv.y + a.z * a.z * inv.z
}

fn loss(mu: f64, v: f64) -> f64 {
    0.5 * mu * v * v * (1.0 - CHASSIS_RESTITUTION * CHASSIS_RESTITUTION)
}

#[test]
fn car_damage_sedan_into_parked_sedan_writes_one_entry_per_car_over_the_bumper_threshold() {
    println!("place   km/h  closing m/s  measured J  central J  at-point J  meas/pt  striker  parked  dents (striker, parked) m");
    for kmh in [4.0, 15.0, 50.0] {
        for place in [Place::Front, Place::Corner, Place::Side] {
            let mut s = scene(place, DamageMode::Record, false);
            // Long enough for the cars to come to rest and the last window to close.
            let strike = s.strike(kmh, 360);
            let closing = strike.closing.expect("the cars met").z;
            let book = &s.world.damage.book;
            let (striker, parked) = (book.get(STRIKER), book.get(PARKED));
            let body = |key| if key == STRIKER { s.player.vehicles[0].body } else { s.world.contact_traffic.body(PARKED).unwrap() };
            let (ms, mp) = (f64::from(s.world.physics.bodies[body(STRIKER)].mass()), f64::from(s.world.physics.bodies[body(PARKED)].mass()));
            let central = loss(ms * mp / (ms + mp), closing);
            let h = s.player.vehicles[0].spec.height / 2.0;
            // The analytic loss at the measured point: each car's effective mass there along the push.
            let k = inverse_mass(&s.world.physics.bodies[body(STRIKER)], h, strike.at[0], strike.dir[0])
                + inverse_mass(&s.world.physics.bodies[body(PARKED)], h, strike.at[1], strike.dir[1]);
            let at_point = loss(1.0 / k, closing);
            let depth = |r: Option<&DamageRecord>| r.and_then(|r| r.dents.first()).map_or(0.0, |d| d.depth_m);
            println!(
                "{place:<7?} {kmh:>4.0}  {closing:>11.3}  {:>10.1}  {central:>9.1}  {at_point:>10.1}  {:>7.4}  {:>7}  {:>6}  ({:.3}, {:.3})",
                strike.energy_j,
                strike.energy_j / at_point,
                striker.map_or(0, |r| r.hits.len()),
                parked.map_or(0, |r| r.hits.len()),
                depth(striker),
                depth(parked),
            );
            // The window closed: nothing gathers, and the measured loss matches the analytic one.
            assert!(!book.gathering(), "{place:?} {kmh}: a window is still open");
            assert!((closing - kmh / 3.6).abs() < 0.02 * kmh / 3.6, "{place:?} {kmh}: closing {closing}");
            // The measured loss sits a little under the analytic one, never over it by more than
            // 2 %: the solver's position correction separates the cars a little faster than the
            // chassis' restitution 0.05 (the 4 km/h front impulse, 1000 N s, gives about 0.19), and an off-centre hit
            // also loses to friction and to its contact moving as the cars turn (corners: 8 %).
            let low = match place { Place::Corner => 0.90, _ => 0.94 };
            let ratio = strike.energy_j / at_point;
            assert!(ratio > low && ratio < 1.02, "{place:?} {kmh}: {} J against {at_point} J", strike.energy_j);
            // Each car over its zone's threshold holds one entry of one hit; under it, none.
            let expect = |zone: Zone, mass: f64, other: f64| strike.energy_j > threshold_j(zone, mass, other);
            let (zone_striker, zone_parked) = match place {
                Place::Front => (Zone::Front, Zone::Front),
                Place::Corner => (Zone::Corner, Zone::Corner),
                Place::Side => (Zone::Front, Zone::Side),
                Place::Away => unreachable!(),
            };
            for (key, record, zone, mass, other) in [(STRIKER, striker, zone_striker, ms, mp), (PARKED, parked, zone_parked, mp, ms)] {
                if expect(zone, mass, other) {
                    let r = record.unwrap_or_else(|| panic!("{place:?} {kmh}: no record for {key:#x}"));
                    assert_eq!(r.hits.len(), 1, "{place:?} {kmh}: {r:?}");
                    let hit = r.hits[0];
                    assert_eq!(hit.hits, 1);
                    assert_eq!(hit.energy_j, strike.energy_j as f32);
                    assert_eq!(Zone::of(DVec3::from(hit.point.map(f64::from)), DVec3::from(hit.dir.map(f64::from)), DVec3::splat(-9.0), DVec3::splat(9.0)) != Zone::Side, zone != Zone::Side);
                    assert!((r.mass_kg - mass as f32).abs() < 1.0);
                } else {
                    assert!(record.is_none_or(|r| r.hits.is_empty()), "{place:?} {kmh}: {key:#x} under its threshold wrote {record:?}");
                }
            }
            // 4 km/h is 2.49 mph: under the face threshold, over the corner's.
            let entry = |r: Option<&DamageRecord>| r.is_some_and(|r| !r.hits.is_empty());
            if kmh == 4.0 {
                assert_eq!((entry(striker), entry(parked)), match place {
                    Place::Front => (false, false),
                    Place::Corner => (true, true),
                    Place::Side => (false, true),
                    Place::Away => unreachable!(),
                });
            } else {
                assert!(entry(striker) && entry(parked), "{place:?} {kmh}");
            }
        }
    }
}

/// (CM11's marks) Each entry knows whom it was with and how far the other surface slid across
/// the car: a head-on push slides only up the face (the bumpers' dive, a few centimetres), a
/// glancing corner hit across it too. (Measured: the cars part within a few steps, so a hit's
/// slide is centimetres; a long scrape needs a contact held while the cars pass.)
#[test]
fn car_damage_records_the_slide_and_whom_it_was_with() {
    let slide = |h: &DamageHit| DVec3::from(h.slide.map(f64::from));
    let mut s = scene(Place::Front, DamageMode::Record, false);
    s.strike(15.0, 360);
    let book = &s.world.damage.book;
    let (parked, striker) = (book.get(PARKED).unwrap().hits[0], book.get(STRIKER).unwrap().hits[0]);
    assert_eq!((parked.other, striker.other), (Some(STRIKER), Some(PARKED)));
    let head_on = slide(&parked).length().max(slide(&striker).length());
    let head_on_across = f64::from(parked.slide[0].abs().max(striker.slide[0].abs()));
    let mut s = scene(Place::Corner, DamageMode::Record, false);
    s.strike_across(15.0, 25f64.to_radians(), 360);
    let book = &s.world.damage.book;
    let (parked, striker) = (book.get(PARKED).unwrap().hits[0], book.get(STRIKER).unwrap().hits[0]);
    let (sp, ss) = (slide(&parked), slide(&striker));
    println!("head-on at 15 km/h: slid {head_on:.3} m ({head_on_across:.4} across); a corner hit 25 degrees across: the parked car {sp:.3?} m ({:.3}), the striker {ss:.3?} m ({:.3})", sp.length(), ss.length());
    assert!(head_on < 0.05 && head_on_across < 0.01, "a straight push slides little, and not across: {head_on} m");
    assert!(sp.x.abs() > 0.02 && sp.x.abs() > 4.0 * head_on_across, "the glancing hit slides across the parked car's face: {sp:?}");
    let s = into_the_world(2.0, 15.0).0;
    let wall = s.world.damage.book.get(STRIKER).unwrap().hits[0];
    assert_eq!(wall.other, Some(WORLD_KEY), "a wall's hit is the world's");
}

/// (evidence, CM11's marks) The fixture's records with the drawn model's chassis, both cars', at
/// 4, 15 and 50 km/h at the front, a corner and the side, into `EO_CAR_MARKS_RECORDS` (JSON:
/// eo-app's `marks_fixture_blocks` makes the cars' blocks of them). Nothing without it.
#[test]
fn car_damage_marks_fixture_records() {
    let Ok(path) = std::env::var("EO_CAR_MARKS_RECORDS") else {
        eprintln!("car damage: EO_CAR_MARKS_RECORDS not set; no records written");
        return;
    };
    let v3 = |v: [f32; 3]| serde_json::json!(v);
    let d3 = |v: DVec3| serde_json::json!(v.to_array());
    let mut rows = vec![];
    for kmh in [4.0, 15.0, 50.0] {
        for place in [Place::Front, Place::Corner, Place::Side] {
            let mut s = scene(place, DamageMode::Record, true);
            s.strike(kmh, 360);
            for (car, key, other) in [("striker", STRIKER, "parked"), ("parked", PARKED, "striker")] {
                let Some(r) = s.world.damage.book.get(key) else { continue };
                let hits: Vec<_> = r
                    .hits
                    .iter()
                    .map(|h| serde_json::json!({ "point": v3(h.point), "dir": v3(h.dir), "energy_j": h.energy_j, "closing_mps": h.closing_mps, "other_kg": h.other_kg, "tick": h.tick, "hits": h.hits, "slide": v3(h.slide) }))
                    .collect();
                let dents: Vec<_> = r
                    .dents
                    .iter()
                    .map(|d| serde_json::json!({ "time_s": d.time_s, "point": d3(d.point), "inward": d3(d.inward), "energy_j": d.energy_j, "width_m": d.width_m, "depth_m": d.depth_m, "radius_m": d.radius_m, "zone_m": d.zone_m }))
                    .collect();
                println!("{place:?} {kmh} km/h, {car}: {} entr(ies), {} dent(s)", hits.len(), dents.len());
                rows.push(serde_json::json!({ "place": format!("{place:?}"), "kmh": kmh, "car": car, "other": other, "mass_kg": r.mass_kg, "hits": hits, "dents": dents }));
            }
        }
    }
    std::fs::write(&path, serde_json::to_vec_pretty(&rows).unwrap()).unwrap();
}

#[test]
fn car_damage_measures_each_step_and_counts_no_pressing() {
    // Measuring only (a server's worlds): each step's contact comes out for the owner. The
    // impact is one step; the coasting striker then presses on the braked car, steps whose
    // closing speed is a tyre impulse's (under `PRESS_SPEED_MPS`) and which count nothing.
    let mut s = scene(Place::Front, DamageMode::Measure, false);
    let body = s.player.vehicles[0].body;
    let v = s.linvel(body);
    s.world.physics.bodies[body].set_linvel([0.0, v.y as f32, 15.0 / 3.6].into(), true);
    let mut steps = vec![];
    for i in 0..120 {
        s.step(StepInput::default());
        steps.extend(s.world.damage.take_steps().into_iter().map(|st| (i, st)));
    }
    for (i, st) in steps.iter().take(6) {
        println!("step {i}: closing {:.3} m/s, impulse {:.1} N s, lost {:.1} J over {:.2} m", st.closing_mps, st.impulse_ns, st.energy_j, st.width_m);
    }
    assert!(s.world.damage.book.is_empty(), "measuring keeps nothing");
    let (strikes, pressing): (Vec<_>, Vec<_>) = steps.iter().partition(|(_, st)| st.closing_mps > PRESS_SPEED_MPS);
    println!("{} striking step(s), {} pressing; the most a pressing step closed at: {:.3} m/s", strikes.len(), pressing.len(), pressing.iter().map(|(_, st)| st.closing_mps).fold(0.0, f64::max));
    assert_eq!(strikes.len(), 1);
    assert!(strikes[0].1.energy_j > 6000.0);
    assert!(!pressing.is_empty() && pressing.iter().all(|(_, st)| st.energy_j == 0.0 && st.closing_mps < 0.5 * PRESS_SPEED_MPS));
    assert_eq!([strikes[0].1.cars[0].key, strikes[0].1.cars[1].key], [STRIKER, PARKED], "Rapier's own pair order");
}

#[test]
fn car_damage_under_the_bumper_threshold_writes_nothing() {
    // 1.5 mph is 2.41 km/h at a corner, 2.5 mph is 4.02 km/h head-on.
    for (place, kmh) in [(Place::Corner, 2.0), (Place::Front, 3.5), (Place::Side, 2.0)] {
        let mut s = scene(place, DamageMode::Record, false);
        let strike = s.strike(kmh, 120);
        assert!(strike.closing.is_some() && strike.energy_j > 0.0, "{place:?} {kmh}: the cars met");
        println!("{place:?} at {kmh} km/h: {:.1} J lost, nothing written", strike.energy_j);
        assert!(s.world.damage.book.is_empty(), "{place:?} {kmh}: {:?}", s.world.damage.book.iter().collect::<Vec<_>>());
        assert!(!s.world.damage.book.gathering());
    }
}

#[test]
fn car_damage_kerb_strikes_nudges_and_pushes_never_write() {
    // Kerb strikes: a 15 cm kerb across the striker's lane, run into ten times at 15 km/h.
    let mut s = scene(Place::Away, DamageMode::Record, false);
    let start = s.player.vehicles[0].state(&s.world);
    let kerb = MovableBox::new(&mut s.world, DVec3::new(2.0, 0.075, 0.15), DVec3::new(0.0, 0.075, 3.6), 0.0);
    let rest_y = s.player.vehicles[0].pose(&s.world).0.y;
    let mut rise = 0.0_f64;
    for _ in 0..10 {
        s.player.vehicles[0].set_state(&mut s.world, &start);
        let body = s.player.vehicles[0].body;
        s.world.physics.bodies[body].set_linvel([0.0, 0.0, 15.0 / 3.6].into(), true);
        for _ in 0..45 {
            s.step(StepInput::default());
            rise = rise.max(s.player.vehicles[0].pose(&s.world).0.y - rest_y);
        }
    }
    kerb.remove(&mut s.world);
    println!("ten kerb strikes at 15 km/h: the chassis rose {rise:.3} m, nothing written");
    // The suspension takes most of the 15 cm: the chassis itself rises a couple of centimetres.
    assert!(rise > 0.015, "the striker met the kerb: rose {rise} m");
    assert!(s.world.damage.book.is_empty(), "kerb strikes wrote {:?}", s.world.damage.book.iter().collect::<Vec<_>>());

    // Nudges: twenty 1.5 km/h taps on the parked car's front (each its own window), then a
    // push of four seconds.
    let mut s = scene(Place::Front, DamageMode::Record, false);
    let mut met = 0.0;
    for _ in 0..20 {
        met += s.strike(1.5, 70).energy_j;
    }
    let push = StepInput { throttle: 0.35, ..Default::default() };
    for _ in 0..240 {
        s.step(push);
    }
    for _ in 0..90 {
        s.step(StepInput::default());
    }
    println!("20 nudges lost {met:.1} J between them, then a 4 s push: nothing written");
    assert!(met > 0.0, "the nudges met the parked car");
    assert!(s.world.damage.book.is_empty(), "{:?}", s.world.damage.book.iter().collect::<Vec<_>>());
}

#[test]
fn car_damage_record_survives_the_return_to_the_route_and_back() {
    let mut s = scene(Place::Front, DamageMode::Record, false);
    s.strike(15.0, 90);
    let first = s.world.damage.book.get(PARKED).cloned().expect("the hit wrote the parked car's record");
    let first_body = s.world.contact_traffic.body(PARKED).unwrap();
    // The striker drives off: the parked car is released to its scripted pose, its body freed.
    let away = s.player.vehicles[0].state(&s.world);
    let mut gone = away;
    gone.translation[2] -= 40.0;
    (gone.linvel, gone.angvel) = ([0.0; 3], [0.0; 3]);
    s.player.vehicles[0].set_state(&mut s.world, &gone);
    let mut released = false;
    for _ in 0..240 {
        s.step(StepInput::default());
        if s.world.contact_traffic.body(PARKED).is_none() {
            released = true;
            break;
        }
    }
    assert!(released, "the parked car went back to the route");
    assert!(s.world.physics.bodies.get(first_body).is_none());
    assert_eq!(s.world.damage.book.get(PARKED), Some(&first), "the record outlives the body");
    // It comes back (a new body) and is hit again in the same place: one entry, two hits.
    s.player.vehicles[0].set_state(&mut s.world, &away);
    for _ in 0..60 {
        s.step(StepInput::default());
    }
    let again = s.world.contact_traffic.body(PARKED).expect("promoted again");
    assert_ne!(again, first_body);
    assert_eq!(s.world.damage.book.get(PARKED), Some(&first), "promotion keeps the record");
    let body = s.player.vehicles[0].body;
    let v = s.linvel(body);
    s.world.physics.bodies[body].set_linvel([0.0, v.y as f32, 15.0 / 3.6].into(), true);
    for _ in 0..120 {
        s.step(StepInput::default());
    }
    let second = s.world.damage.book.get(PARKED).unwrap();
    println!("parked record before: {first:?}\nafter the second hit: {second:?}");
    assert_ne!(second.rev, first.rev);
    assert_eq!(second.hits.len(), 1, "the second hit landed on the first: {second:?}");
    assert_eq!(second.hits[0].hits, 2);
    assert!(second.hits[0].energy_j > first.hits[0].energy_j);
}

#[test]
fn car_damage_off_measures_nothing_and_measuring_moves_nothing() {
    let run = |mode| {
        let mut s = scene(Place::Corner, mode, false);
        s.strike(50.0, 120);
        let parked = s.world.contact_traffic.body(PARKED).unwrap();
        let pose = |b: RigidBodyHandle| {
            let b = &s.world.physics.bodies[b];
            (b.translation().to_array(), b.rotation().to_array(), b.linvel().to_array(), b.angvel().to_array())
        };
        (pose(s.player.vehicles[0].body), pose(parked), s.world.damage.book.len(), s.world.damage.named.len(), s.world.damage.clock)
    };
    let (on_striker, on_parked, on_cars, _, on_clock) = run(DamageMode::Record);
    let (off_striker, off_parked, off_cars, off_named, off_clock) = run(DamageMode::Off);
    assert_eq!(on_cars, 2);
    assert_eq!((off_cars, off_named, off_clock), (0, 0, 0), "off: no record, no names, no clock");
    assert!(on_clock > 0);
    // Reading the impulses after the step changes nothing in the solve.
    assert_eq!(on_striker, off_striker);
    assert_eq!(on_parked, off_parked);
}

#[test]
fn car_damage_points_are_in_the_drawn_models_frame() {
    // A parked car with a drawn model's chassis (GLB bounds): the head-on hit lands on its
    // front face, in that model's own frame (the frame `crash_marks::Contact::point` takes).
    let mut s = scene(Place::Front, DamageMode::Record, true);
    s.strike(15.0, 90);
    let r = s.world.damage.book.get(PARKED).unwrap();
    let hit = r.hits[0];
    let p = DVec3::from(hit.point.map(f64::from));
    let (min, max) = (DVec3::from(MESH_MIN.map(f64::from)), DVec3::from(MESH_MAX.map(f64::from)));
    println!("parked hit at {p:?} pushing {:?}; model bounds {min:?}..{max:?}; dent {:?}", hit.dir, r.dents.first());
    assert!((p.z - max.z).abs() < 0.05, "on the front face: {p:?}");
    assert!(p.x.abs() < 0.3 && p.y > min.y && p.y < max.y, "{p:?}");
    assert!(hit.dir[2] < -0.95, "pushed back: {:?}", hit.dir);
    let dent = r.dents.first().expect("15 km/h head-on dents");
    assert!((dent.point - p).length() < 0.05 && dent.inward.z < -0.95, "{dent:?}");
    // The drawn pose (`ContactTraffic::poses`) puts the point back where the cars met.
    let (_, datum, rot, _) = s.world.contact_traffic.poses(&s.world).next().unwrap();
    let world = DVec3::from(datum.map(f64::from)) + DQuat::from_array(rot.map(f64::from)) * p;
    let striker_nose = s.player.vehicles[0].datum(&s.world).z + s.player.vehicles[0].spec.length / 2.0;
    println!("the point in the world {world:?}; the striker's nose at z {striker_nose:.3}");
    assert!((world.z - striker_nose).abs() < 0.1, "{world:?} against {striker_nose}");
}

#[test]
fn car_damage_dents_match_the_crush_anchor() {
    // Two equal sedans meeting head-on at 30 km/h each take what a 15 km/h barrier hit gives
    // one (half the loss each): about 0.1 m of crush across the full width (crash_marks' anchor).
    let mut s = scene(Place::Front, DamageMode::Record, false);
    let strike = s.strike(30.0, 100);
    let book = &s.world.damage.book;
    let crush = Crush::for_model(SEDAN);
    for key in [STRIKER, PARKED] {
        let d = *book.get(key).unwrap().dents.first().expect("30 km/h head-on dents");
        let expect = crush.depth_m(0.5 * strike.energy_j, d.width_m);
        println!("{key:#x}: dent {:.3} m over {:.2} m from {:.0} J (half the pair's {:.0} J); the maths gives {expect:.3} m", d.depth_m, d.width_m, d.energy_j, strike.energy_j);
        assert!((d.energy_j / (0.5 * strike.energy_j) - 1.0).abs() < 1e-6);
        assert!((d.depth_m - expect).abs() < 1e-9);
        assert!(d.depth_m > 0.075 && d.depth_m < 0.125, "{d:?}");
    }
}

/// The striker at `kmh` into a fixed box (`MovableBox`: the world's layer, on no body) 2.4 m
/// tall and `half_x` wide each side of its line, its face `GAP_M` ahead. Returns the scene once
/// the window has closed and the striker's mass.
fn into_the_world(half_x: f64, kmh: f64) -> (Scene, f64) {
    let mut s = scene(Place::Away, DamageMode::Record, false);
    let car = &s.player.vehicles[0];
    let face = car.datum(&s.world).z + car.spec.length / 2.0 + GAP_M;
    let half_z = half_x.min(0.25);
    let _wall = MovableBox::new(&mut s.world, DVec3::new(half_x, 1.2, half_z), DVec3::new(0.0, 1.2, face + half_z), 0.0);
    let body = s.player.vehicles[0].body;
    let mass = f64::from(s.world.physics.bodies[body].mass());
    let v = s.linvel(body);
    s.world.physics.bodies[body].set_linvel([0.0, v.y as f32, (kmh / 3.6) as f32].into(), true);
    for _ in 0..240 {
        s.step(StepInput::default());
    }
    assert!(!s.world.damage.book.gathering(), "the window closed");
    (s, mass)
}

#[test]
fn car_damage_a_wall_hit_writes_one_entry_and_dents_as_the_barrier_anchor() {
    // The fixed world is the crush table's barrier: the car takes the whole loss, `mu` is its
    // own mass, and 15 km/h full width dents about 0.1 m (crash_marks' anchor).
    let crush = Crush::for_model(SEDAN);
    let mut depths = vec![];
    for (what, half_x) in [("wall", 2.0), ("pole, 0.254 m", 0.127)] {
        let (s, mass) = into_the_world(half_x, 15.0);
        let book = &s.world.damage.book;
        assert_eq!(book.len(), 1, "{what}: only the car keeps a record");
        let r = book.get(STRIKER).expect("the car's record");
        assert_eq!(r.hits.len(), 1, "{what}: one entry: {r:?}");
        let (hit, dent) = (r.hits[0], *r.dents.first().expect("15 km/h into the world dents"));
        let central = loss(mass, 15.0 / 3.6);
        println!(
            "{what}: {:.0} J lost at {:.2} m/s ({:.3} of the central {central:.0} J); dent {:.3} m over {:.2} m (the maths: {:.3} m); hit at {:?} pushing {:?}",
            hit.energy_j,
            hit.closing_mps,
            f64::from(hit.energy_j) / central,
            dent.depth_m,
            dent.width_m,
            crush.depth_m(dent.energy_j, dent.width_m),
            hit.point,
            hit.dir
        );
        assert!((f64::from(hit.closing_mps) - 15.0 / 3.6).abs() < 0.05, "{what}: closing {}", hit.closing_mps);
        assert!(f64::from(hit.energy_j) / central > 0.9 && f64::from(hit.energy_j) / central < 1.02, "{what}");
        assert!(hit.point[2] > 2.0 && hit.dir[2] < -0.95, "{what}: on the front, pushed back: {hit:?}");
        assert!((dent.energy_j - f64::from(hit.energy_j)).abs() < 1e-3 * dent.energy_j, "{what}: the car takes it all");
        depths.push(dent.depth_m);
    }
    assert!(depths[0] > 0.075 && depths[0] < 0.125, "the wall: about the 0.1 m anchor: {}", depths[0]);
    assert!(depths[1] > depths[0], "a narrow pole dents deeper than a wall: {depths:?}");
}

#[test]
fn car_damage_reused_keys_cannot_resurrect_retired_crash_records() {
    let ambient = 13;
    let player = PLAYER_KEY | 1;
    let parked = (1u64 << 62) | 17;
    let car = |key| CarRef {
        key, mass_kg: 1575.0, min: DVec3::new(-0.9, 0.2, -2.4),
        max: DVec3::new(0.9, 1.5, 2.4), crush: crush_for(SEDAN),
    };
    let hit = PairStep {
        cars: [car(player), car(ambient)],
        point: [DVec3::new(0.0, 0.5, 2.4), DVec3::new(0.0, 0.5, -2.4)],
        inward: [DVec3::NEG_Z, DVec3::Z],
        width_m: 1.4, impulse_ns: 10_000.0, closing_mps: 12.0, energy_j: 50_000.0,
        slide: [DVec3::ZERO; 2],
    };
    let mut book = DamageBook::default();
    book.feed(0, &hit);
    book.settle(SETTLE_STEPS + 1);
    assert!(book.get(ambient).is_some());
    let before = book.get(player).unwrap().clone();
    assert_eq!(before.hits[0].other, Some(ambient));
    assert!(!before.dents.is_empty());
    let mut parked_record = before.clone();
    parked_record.hits[0].other = Some(WORLD_KEY);
    book.put(parked, parked_record.clone());

    // In a parallel handoff, the peer in a settled scuff and in an open window
    // follows the adopted car. A later cut cannot erase or steal its identity.
    let adopted = PLAYER_KEY | 2;
    let mut handoff = book.clone();
    handoff.feed(SETTLE_STEPS + 2, &hit);
    handoff.rekey(ambient, adopted);
    let peer = handoff.get(player).unwrap();
    assert_eq!(peer.hits[0].other, Some(adopted));
    assert_ne!(peer.rev, before.rev);
    handoff.retire_vehicles(|key| key == ambient);
    handoff.settle(2 * SETTLE_STEPS + 3);
    assert_eq!(handoff.get(player).unwrap().hits[0].other, Some(adopted));
    assert_eq!(handoff.get(adopted).unwrap().hits[0].hits, 2);
    assert!(handoff.get(ambient).is_none());

    // Cut in the middle of another hit. Its surviving participant still receives damage.
    book.feed(SETTLE_STEPS + 2, &hit);
    book.retire_vehicles(|key| key == ambient);
    assert!(book.get(ambient).is_none());
    let after = book.get(player).unwrap();
    assert_eq!(after.hits[0].hits, before.hits[0].hits + 1);
    assert_eq!(after.hits[0].other, None);
    assert_eq!(after.dents, before.dents);
    assert_eq!(book.get(parked), Some(&parked_record));

    book.settle(2 * SETTLE_STEPS + 3);
    assert!(book.get(ambient).is_none(), "the old open hit and dent cannot attach to a replacement car");
    let energy = |r: &DamageRecord| r.dents.iter().map(|d| d.energy_j).sum::<f64>();
    assert!(energy(book.get(player).unwrap()) > energy(&before));
    assert!(!book.gathering());
}

#[test]
fn car_damage_a_taken_over_car_keeps_its_record() {
    // Dent the parked car, then take it over (`TrafficBodies::handoff`, as eo-app's takeover
    // does): its record, dents and all, is the player's new car's.
    let mut s = scene(Place::Front, DamageMode::Record, false);
    s.strike(30.0, 240);
    let before = s.world.damage.book.get(PARKED).cloned().expect("the parked car's record");
    assert!(!before.dents.is_empty() && !before.hits.is_empty());
    let (datum, yaw) = s.world.contact_traffic.cars().find(|&(k, _, _)| k == PARKED).map(|(_, car, _)| (car.datum(&s.world), car.yaw(&s.world))).unwrap();
    let player = &mut s.player;
    let taken = s.scripted.handoff(&mut s.world, PARKED, |cw| Some(player.spawn_vehicle(cw, datum.x, datum.z, yaw)));
    assert!(taken);
    let key = PLAYER_KEY | 1;
    let book = &s.world.damage.book;
    assert!(book.get(PARKED).is_none(), "nothing left under the traffic id");
    assert_eq!(book.get(key), Some(&before), "the player's car 1 holds the record");
    assert_eq!(s.world.damage.adopted.get(&key), Some(&SEDAN), "and keeps its traffic class's crush");
    // The record stays with the car as the player's world steps on.
    for _ in 0..30 {
        s.player.fixed_step(&mut s.world, &StepInput::default());
    }
    assert_eq!(s.world.damage.book.get(key), Some(&before));
    println!("taken over: {} entr(ies), {} dent(s) now under {key:#x}", before.hits.len(), before.dents.len());
}

/// A dent `depth` m deep, pushed `inward` at `point`, over a hit `width` m wide.
fn dent(model: TrafficModel, point: [f64; 3], inward: DVec3, depth: f64, width: f64) -> Dent {
    let crush = Crush::for_model(model);
    Dent { time_s: 0.0, point: DVec3::from(point), inward, energy_j: crush.energy_j(depth, width), width_m: width, depth_m: depth, radius_m: crush.radius_m(width), zone_m: crush.max_crush_m }
}

/// The sedan's settings with `--crash-drive`, without touching the other tests' table.
fn crash_drive(car: &mut Vehicle) {
    car.spec.settings.crash_drive = true;
}

#[test]
fn crash_drive_takes_power_from_the_engine_end_and_pulls_to_the_hit_side() {
    let spec = scene(Place::Away, DamageMode::Off, false).player.vehicles[0].spec;
    let front = spec.length / 2.0;
    let wreck = crate::vehicle::wreck_crush_m(SEDAN);
    let crash = |d: Dent| Crash::of(&[d], SEDAN, &spec);
    let nose = |depth: f64| crash(dent(SEDAN, [0.0, 0.5, front], DVec3::NEG_Z, depth, 1.4));
    assert_eq!(Crash::of(&[], SEDAN, &spec), None);
    assert_eq!(nose(0.1 * wreck).map_or(1.0, |c| c.power), 1.0, "a parking knock");
    let half = nose(0.75 * wreck).expect("a hard hit").power;
    assert!((half - 0.5).abs() < 1e-9, "{half}");
    assert_eq!(nose(wreck).expect("the barrier test").power, 0.0);
    assert!(nose(wreck).expect("the barrier test").pull_rad.abs() < 1e-6, "both wheels go back alike");
    // Behind the sedan there is no engine; behind the mid-engine coupe there is.
    let rear = |model: TrafficModel, spec: &VehicleSpec| Crash::of(&[dent(model, [0.0, 0.5, -front], DVec3::Z, 0.9, 1.4)], model, spec);
    assert_eq!(rear(SEDAN, &spec), None);
    let mut mid = spec;
    mid.settings.car = crate::vehicle::settings::Car::MidEngineCoupe;
    assert_eq!(rear(TrafficModel::MidEngineCoupe, &mid).expect("into the engine").power, 0.0);
    // The front left corner (+x) crushed: the car pulls left, and right for the other side.
    let corner = |x: f64| crash(dent(SEDAN, [x, 0.5, front], DVec3::NEG_Z, wreck, 0.4)).expect("bent").pull_rad;
    let (left, right) = (corner(0.7), corner(-0.7));
    println!("a {wreck:.2} m deep corner pulls {:.1} degrees", left.to_degrees());
    assert!(left > 0.005 && left < 0.35 && (left + right).abs() < 1e-6, "{left} {right}");
}

#[test]
fn crash_drive_a_barrier_hit_ends_the_drive_and_a_soft_one_does_not() {
    let gas = StepInput { throttle: 1.0, ..Default::default() };
    let drive_after = |kmh: f64, on: bool| {
        let (mut s, _) = into_the_world(2.0, kmh);
        // Clear of the wall, which the car rests against.
        let car = &mut s.player.vehicles[0];
        car.recover_to(&mut s.world, DVec3::new(0.0, 0.0, -30.0), PI);
        if on {
            crash_drive(car);
        }
        for _ in 0..180 {
            s.step(gas);
        }
        (s.player.vehicles[0].forward_speed(&s.world), s.player.vehicles[0].crash())
    };
    let (whole, none) = drive_after(56.0, false);
    assert!(whole > 4.0 && none.is_none(), "off, the crash changes nothing: {whole} {none:?}");
    let (wreck, crash) = drive_after(56.0, true);
    println!("after 56 km/h into a wall: {crash:?}, {wreck:.2} m/s against {whole:.2} m/s");
    assert!(crash.is_some_and(|c| c.power == 0.0) && wreck.abs() < 0.3, "{wreck} {crash:?}");
    let (soft, crash) = drive_after(12.0, true);
    assert!(crash.is_none_or(|c| c.power == 1.0) && (soft - whole).abs() < 0.2, "{soft} {crash:?}");
}

#[test]
fn crash_drive_a_wrecked_car_stops_in_the_road() {
    let run = |on: bool| {
        let mut world = CollisionWorld::new(Arc::new(LevelRoad), Arc::new(BuildingSet::empty()), 1);
        world.load_blocking(DVec3::ZERO, 78.0);
        world.damage.book.put(PARKED, DamageRecord { mass_kg: 1500.0, dents: vec![dent(SEDAN, [0.0, 0.5, 2.4], DVec3::NEG_Z, 0.7, 1.4)], rev: 1, ..Default::default() });
        let mut scripted = TrafficBodies::default();
        let mut target = TrafficTarget {
            model: SEDAN,
            speed: 8.0,
            parked: false,
            pose: TrafficPose { id: PARKED, datum: [0.0; 3], yaw: 0.0, pitch: 0.0, chassis: TrafficChassis::Class { length: 4.8, width: 1.85 } },
        };
        for step in 0..240 {
            // The route goes on without it.
            target.pose.datum[2] = (step as f32 * 8.0 / 60.0).min(16.0);
            if step > 120 { target.speed = 0.0 }
            ContactTraffic::sync(&mut world, &mut scripted, DVec3::Z * 6.0, 8.0, WeatherPhysics::default(), [target]);
            world.contact_traffic.set_crash_drive(on);
            world.step_physics();
        }
        let body = world.contact_traffic.body(PARKED).expect("still on the road");
        (f64::from(world.physics.bodies[body].translation().z), world.contact_traffic.wrecks().collect::<Vec<_>>())
    };
    let (gone, none) = run(false);
    let (stopped, wrecks) = run(true);
    println!("off: {gone:.1} m along, on: {stopped:.1} m");
    assert!(gone > 13.0 && none.is_empty());
    assert!(stopped < 7.0 && wrecks == [PARKED], "{stopped} {wrecks:?}");
}

/// A repair takes one car's record, its gathering dents and its half of an open contact; the car
/// it hit keeps its own, and a wreck drives on.
#[test]
fn a_repaired_car_is_whole_and_drives_again() {
    let mut world = CollisionWorld::new(Arc::new(LevelRoad), Arc::new(BuildingSet::empty()), 1);
    world.load_blocking(DVec3::ZERO, 78.0);
    let crushed = || DamageRecord { mass_kg: 1500.0, dents: vec![dent(SEDAN, [0.0, 0.5, 2.4], DVec3::NEG_Z, 0.7, 1.4)], rev: 1, ..Default::default() };
    world.damage.book.put(PARKED, crushed());
    world.damage.book.put(PARKED + 1, crushed());
    let mut scripted = TrafficBodies::default();
    let mut drive = |world: &mut CollisionWorld, steps: usize| {
        for _ in 0..steps {
            let ahead = world.contact_traffic.body(PARKED).map_or(0.0, |b| world.physics.bodies[b].translation().z);
            let pose = TrafficPose { id: PARKED, datum: [0.0, 0.0, ahead], yaw: 0.0, pitch: 0.0, chassis: TrafficChassis::Class { length: 4.8, width: 1.85 } };
            ContactTraffic::sync(world, &mut scripted, DVec3::Z * 6.0, 8.0, WeatherPhysics::default(), [TrafficTarget { model: SEDAN, speed: 8.0, parked: false, pose }]);
            world.contact_traffic.set_crash_drive(true);
            world.step_physics();
        }
        let car = world.contact_traffic.cars().next().expect("on the road").1;
        (car.wrecked(), car.forward_speed(world))
    };
    let (wrecked, held) = drive(&mut world, 120);
    assert!(wrecked && held.abs() < 0.3, "{held}");
    assert_eq!(world.damage.book.repair(PARKED), Some(crushed()));
    assert_eq!(world.damage.book.repair(PARKED), None, "nothing left to repair");
    assert_eq!(world.damage.book.get(PARKED + 1), Some(&crushed()), "the other car keeps its dents");
    let (wrecked, speed) = drive(&mut world, 180);
    assert!(!wrecked && speed > 5.0, "{speed:.1} m/s after the repair");

    // Repaired in the middle of a contact: the other car's half of it still counts.
    let car = |key| CarRef { key, mass_kg: 1500.0, min: DVec3::new(-0.9, 0.0, -2.4), max: DVec3::new(0.9, 1.4, 2.4), crush: crush_for(SEDAN) };
    let step = PairStep {
        cars: [car(7), car(8)],
        point: [DVec3::new(0.0, 0.5, 2.4), DVec3::new(0.0, 0.5, -2.4)],
        inward: [DVec3::NEG_Z, DVec3::Z],
        slide: [DVec3::ZERO; 2],
        energy_j: 60_000.0,
        closing_mps: 12.0,
        width_m: 1.4,
        impulse_ns: 9000.0,
    };
    let mut book = DamageBook::default();
    book.feed(1, &step);
    assert_eq!(book.repair(7), None, "no record yet");
    book.settle(SETTLE_STEPS + 2);
    assert!(book.get(7).is_none() && book.get(8).is_some_and(|r| !r.hits.is_empty() && !r.dents.is_empty()));
}

/// (`--crash-crumple`) The dent is in the record within two frames of the touch and grows while
/// the metal folds; the hit's own entry still waits for its window and counts the whole of it.
#[test]
fn car_damage_dents_show_from_the_touch_when_cars_fold() {
    let mut s = scene(Place::Front, DamageMode::Record, false);
    s.world.damage.crumple.force = Some(true);
    let body = s.player.vehicles[0].body;
    let y = s.linvel(body).y;
    s.world.physics.bodies[body].set_linvel(DVec3::new(0.0, y, 50.0 / 3.6).as_vec3().to_array().into(), true);
    let (mut touch, mut dent, mut entry, mut depths) = (None, None, None, vec![]);
    for step in 0..SETTLE_STEPS + 30 {
        s.step(StepInput::default());
        let book = &s.world.damage.book;
        if touch.is_none() && book.gathering() {
            touch = Some(step);
        }
        let record = book.get(PARKED);
        let depth = record.map_or(0.0, |r| r.dents.iter().map(|d| d.depth_m).fold(0.0, f64::max));
        if depth > 0.0 {
            dent.get_or_insert(step);
        }
        if record.is_some_and(|r| !r.hits.is_empty()) {
            entry.get_or_insert(step);
        }
        depths.push(depth);
    }
    let (touch, dent, entry) = (touch.expect("a touch"), dent.expect("a dent"), entry.expect("an entry"));
    assert!(dent - touch <= 2, "dent {dent} touch {touch}");
    assert!(entry - touch >= SETTLE_STEPS, "the entry closes with the window: {entry} {touch}");
    let last = *depths.last().unwrap();
    assert!(depths[touch as usize..].windows(2).all(|w| w[1] >= w[0] - 1e-9), "the dent only deepens");
    assert!(depths[(touch + 12) as usize] > 0.9 * last, "folded by 0.2 s: {} of {last}", depths[(touch + 12) as usize]);
}

#[test]
fn car_damage_elastic_overlap_follows_the_drawn_car_and_leaves_no_crush() {
    let mut book = DamageBook::default();
    let permanent = dent(SEDAN, [0.0, 0.5, 2.4], DVec3::NEG_Z, 0.18, 1.4);
    let skin = Dent { energy_j: 0.0, depth_m: 0.23, ..permanent };
    book.put(PARKED, DamageRecord { dents: vec![permanent], ..Default::default() });
    book.skin(BTreeMap::from([(PARKED, vec![skin])]), 1);
    let shown = book.get(PARKED).unwrap().rev;
    assert_eq!(book.settled(PARKED), &[permanent]);
    assert_eq!(book.elastic_skin(PARKED), &[skin]);
    assert_eq!(book.draw_record(PARKED).unwrap().dents, [permanent, skin]);
    assert_eq!(book.get(PARKED).unwrap().dents, [permanent]);
    book.rekey(PARKED, PLAYER_KEY);
    assert!(book.draw_record(PARKED).is_none());
    assert_eq!(book.draw_record(PLAYER_KEY).unwrap().dents, [permanent, skin]);
    assert!(book.elastic_skin(PARKED).is_empty());
    assert_eq!(book.elastic_skin(PLAYER_KEY), &[skin]);
    book.skin(BTreeMap::from([(PLAYER_KEY, vec![Dent { depth_m: 0.12, ..skin }])]), 2);
    assert_eq!(book.elastic_skin(PLAYER_KEY)[0].depth_m, skin.depth_m - SKIN_BACK_M);
    let releasing = book.get(PLAYER_KEY).unwrap().rev;
    assert_ne!(releasing, shown);
    book.skin(BTreeMap::new(), 3);
    assert_ne!(book.get(PLAYER_KEY).unwrap().rev, releasing);
    assert!(book.elastic_skin(PLAYER_KEY).is_empty());
    assert_eq!(book.draw_record(PLAYER_KEY).unwrap().dents, [permanent]);
    assert_eq!(book.get(PLAYER_KEY).unwrap().dents, [permanent]);
    book.skin(BTreeMap::from([(PLAYER_KEY, vec![skin])]), 4);
    assert_eq!(book.repair(PLAYER_KEY).unwrap().dents, [permanent]);
    assert!(book.elastic_skin(PLAYER_KEY).is_empty());
}
