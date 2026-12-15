use eo_player::harbour::{BoatInterior, DeckPose, Fleet, Hull, Moored, Motor, Sea, ShoreLookup};
use eo_player::input::{ActionMap, RawInput};
use eo_player::tuning::FIXED_STEP_S;
use eo_player::world::layer;
use eo_player::{BuildingSet, CollisionWorld, GroundProvider, Mode, Player, StepInput};
use eo_water::sea::{Places, SeaField, Shore};
use eo_water::waves;
use glam::DVec3;
use rapier3d::prelude::*;
use serde::Deserialize;
use std::collections::BTreeMap;
use std::path::Path;
use std::sync::Arc;

struct Basin;

impl GroundProvider for Basin {
    fn ground_y(&self, _: f64, _: f64) -> f64 {
        -8.0
    }

    fn water_column(&self, _: f64, _: f64) -> Option<(f64, f64)> {
        Some((-8.0, 0.0))
    }
}

impl ShoreLookup for Basin {
    fn shore(&self, _: f64, _: f64) -> Shore {
        Shore::default()
    }
}

const HULL: Hull = Hull { loa: 3.37, beam: 1.27, mass_kg: 378.0 };

fn basin(motor: Option<Motor>) -> CollisionWorld {
    basin_with(HULL, motor, None)
}

fn basin_with(hull: Hull, motor: Option<Motor>, interior: Option<Arc<BoatInterior>>) -> CollisionWorld {
    basin_at(hull, motor, interior, DVec3::ZERO)
}

fn basin_at(hull: Hull, motor: Option<Motor>, interior: Option<Arc<BoatInterior>>, at: DVec3) -> CollisionWorld {
    let mut world = CollisionWorld::new(Arc::new(Basin), Arc::new(BuildingSet::empty()), 1);
    world.load_blocking(at, 80.0);
    let plan = waves::Plan::new(&waves::sea_state(12.0, [0.0, 0.0], 0.0));
    let spectrum = waves::build(&plan, &waves::gaussians());
    let sea = Sea::new(
        Arc::new(SeaField::from_spectrum(&plan, &spectrum, Places::drawn(&plan).basin(false))),
        Arc::new(Basin),
    );
    let fleet = Fleet {
        boats: vec![Moored { hull, pos: [at.x, at.z], heading: std::f64::consts::FRAC_PI_2, motor }],
        sea_y: 0.0,
        interiors: interior.map(|layout| (0, layout)).into_iter().collect(),
    };
    world.set_harbour(Arc::new(fleet), sea, 0.0);
    world.stream_harbour(at);
    world.step_physics();
    world
}

fn press(p: &mut Player, w: &mut CollisionWorld, map: &mut ActionMap, keys: &[&str], ticks: usize) {
    let mut raw = RawInput::default();
    raw.held.extend(keys.iter().map(|key| key.to_string()));
    for _ in 0..ticks {
        let frame = map.resolve(&mut raw, FIXED_STEP_S, false);
        p.fixed_step(w, &StepInput::from_frame(&frame));
    }
}

#[test]
fn an_unpowered_drift_reverses_with_the_tide_after_casting_off() {
    let k = eo_water::ground_scale();
    let at = DVec3::new(-5310.3664 * k, HULL.freeboard(), -4556.6784 * k);
    for tide in [1.2, -1.2] {
        let mut w = basin_at(HULL, Some(Motor::Jet), None, at);
        let mut p = Player::new(at, 0.0);
        p.swim_options = eo_player::swim::SwimOptions::local_play();
        p.tide_mps = tide;
        let mut map = ActionMap::default();
        press(&mut p, &mut w, &mut map, &["KeyF"], 1);
        assert_eq!(p.mode, Mode::Boating(0));
        press(&mut p, &mut w, &mut map, &[], 480);
        let delta = p.position(&w) - at;
        assert!(delta.x * tide.signum() > 0.5, "{tide}: {delta:?}");
    }
}

#[test]
fn keyboard_casts_off_steers_and_disembarks_to_swim_after_slowing() {
    let mut w = basin(Some(Motor::Jet));
    let mut p = Player::new(DVec3::new(0.0, HULL.freeboard(), 0.0), 0.0);
    let mut map = ActionMap::default();
    let start = p.position(&w);
    assert_eq!(p.nearby_boat(&w), Some(0));
    let mut raw = RawInput::default();
    raw.held.insert("KeyF".to_owned());
    let frame = map.resolve(&mut raw, 0.4 * FIXED_STEP_S, false);
    assert_eq!(p.advance(&mut w, &StepInput::from_frame(&frame), 0.4 * FIXED_STEP_S), 0);
    assert_eq!(p.mode, Mode::OnFoot);
    raw.held.clear();
    let frame = map.resolve(&mut raw, 2.7 * FIXED_STEP_S, false);
    assert_eq!(p.advance(&mut w, &StepInput::from_frame(&frame), 2.7 * FIXED_STEP_S), 3);
    assert_eq!(p.mode, Mode::Boating(0));
    assert_eq!(p.state(&w).driving, None);

    press(&mut p, &mut w, &mut map, &["KeyW", "KeyA"], 120);
    let boat = p.piloted_boat(&w).unwrap();
    assert!(boat.forward_speed() > 2.0, "speed {}", boat.forward_speed());
    assert!((boat.position - start).with_y(0.0).length() > 3.0);
    assert!((boat.rotation * DVec3::Z).x > 0.15, "boat must steer towards port");
    let deck = boat.position + boat.rotation * DVec3::Y * HULL.freeboard();
    assert!(p.character.feet().distance(deck) < 1e-6);
    assert!(!p.is_swimming(&w));
    let view = p.camera(&w, FIXED_STEP_S, 16.0 / 9.0);
    assert!(!view.body_visible && view.eye.y > boat.position.y);
    assert!((view.eye - deck).length() > 1.0);

    press(&mut p, &mut w, &mut map, &["KeyF"], 1);
    assert_eq!(p.mode, Mode::Boating(0), "do not jump out at speed");
    for _ in 0..180 {
        if p.piloted_boat(&w).unwrap().velocity.with_y(0.0).length() < 1.0 {
            break;
        }
        press(&mut p, &mut w, &mut map, &["KeyS"], 1);
    }
    press(&mut p, &mut w, &mut map, &["KeyF"], 1);
    assert_eq!(p.mode, Mode::OnFoot);
    assert!(p.is_swimming(&w), "feet {:?}", p.character.feet());
    assert!(p.piloted_boat(&w).is_none());
    assert!(w.harbour.as_ref().unwrap().is_unmoored(0));
}

fn fixed_box(w: &mut CollisionWorld, center: [f32; 3], extent: [f32; 3], group: Group) {
    w.physics.insert_collider(
        ColliderBuilder::cuboid(extent[0], extent[1], extent[2])
            .translation(center.into())
            .collision_groups(InteractionGroups::new(group, Group::ALL, InteractionTestMode::And))
            .build(),
        None,
    );
    w.physics.detect_collisions(&(), &());
}

#[test]
fn the_player_exits_to_the_dock_and_a_wall_blocks_reboarding() {
    let mut w = basin(Some(Motor::Jet));
    fixed_box(&mut w, [2.0, 0.15, 0.0], [0.9, 0.5, 3.0], layer::STREET);
    let mut p = Player::new(DVec3::new(1.6, 0.65, 0.0), 0.0);
    assert!(p.try_board_boat_id(&mut w, 0));
    p.fixed_step(&mut w, &StepInput { vehicle_toggle: true, ..Default::default() });
    assert_eq!(p.mode, Mode::OnFoot);
    let feet = p.character.feet();
    assert!(feet.x > 1.1 && (feet.y - 0.65).abs() < 0.05, "feet {feet:?}");
    assert!(!p.is_swimming(&w));

    fixed_box(&mut w, [0.91, 0.8, 0.0], [0.08, 1.5, 2.0], layer::WORLD);
    assert!(p.nearby_boat(&w).is_none());
    assert!(!p.try_board_boat_id(&mut w, 0));
}

#[test]
fn a_sailboat_without_a_motor_stays_moored() {
    let mut w = basin(None);
    let mut p = Player::new(DVec3::new(0.0, HULL.freeboard(), 0.0), 0.0);
    p.fixed_step(&mut w, &StepInput { vehicle_toggle: true, ..Default::default() });
    assert_eq!(p.mode, Mode::OnFoot);
    assert!(p.piloted_boat(&w).is_none());
    assert!(!w.harbour.as_ref().unwrap().is_unmoored(0));
}

#[test]
fn a_swimmer_climbs_over_a_low_ledge_but_respects_a_blocked_climb() {
    let deck = [[-0.85, 0.85, -1.55], [-0.85, 0.85, 1.55], [0.85, 0.85, 1.55], [0.85, 0.85, -1.55]];
    let mark = [0.45, 0.85, 0.0];
    let interior = BoatInterior::new(vec![[deck[0], deck[1], deck[2]], [deck[0], deck[2], deck[3]]], vec![mark], None).unwrap();
    let mut w = basin_with(HULL, None, Some(Arc::new(interior)));
    // The diagonal approach meets a pier lip. Climbing vertically beside it
    // and crossing above it keeps the player's approach clear.
    fixed_box(&mut w, [1.08, 0.55, 0.0], [0.10, 0.45, 0.35], layer::WORLD);
    let swimmer = DVec3::new(1.65, -1.14, 0.0);
    let mut p = Player::new(swimmer, 0.0);
    assert!(p.is_swimming(&w));
    assert_eq!(p.nearby_boat(&w), Some(0));
    p.fixed_step(&mut w, &StepInput { vehicle_toggle: true, ..Default::default() });
    assert_eq!(p.aboard_boat(&w), Some(0));
    assert!(!p.is_swimming(&w));

    fixed_box(&mut w, [1.65, 1.40, 0.0], [0.30, 0.10, 0.35], layer::WORLD);
    let mut blocked = Player::new(swimmer, 0.0);
    assert_eq!(blocked.nearby_boat(&w), None);
    assert!(!blocked.try_board_boat(&mut w));
}

#[derive(Deserialize)]
struct LayoutFile {
    bodies: BTreeMap<String, LayoutRecord>,
}

#[derive(Deserialize)]
struct LayoutRecord {
    layout: AuthoredLayout,
}

#[derive(Deserialize)]
struct AuthoredLayout {
    triangles: Vec<[[f64; 3]; 3]>,
    boarding: Vec<[f64; 3]>,
    helm: Option<[f64; 3]>,
    routes: BTreeMap<String, Vec<[f64; 3]>>,
}

#[derive(Deserialize)]
struct BoatDimensions {
    bodies: BTreeMap<String, HullRecord>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct HullRecord {
    dimensions_m: HullDimensions,
    canoe_body_displacement_kg: f64,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct HullDimensions {
    loa_overall: f64,
    beam_hull: f64,
}

fn authored_boats() -> Vec<(String, Hull, Option<Motor>, AuthoredLayout)> {
    let assets = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../public/assets/boats");
    // Allow a partial Blender build to run the same walking checks before export to the asset directory.
    let source = std::env::var_os("EO_TEST_BOAT_LAYOUT");
    let models = source.as_ref().map_or_else(|| assets.join("boat-interiors.provenance.json"), |path| path.into());
    let layouts: LayoutFile = serde_json::from_slice(&std::fs::read(&models)
        .unwrap_or_else(|err| panic!("{}: {err}", models.display()))).unwrap();
    let dimensions: BoatDimensions =
        serde_json::from_slice(&std::fs::read(assets.join("boats-v1.provenance.json")).unwrap()).unwrap();
    if source.is_none() {
        assert!(dimensions.bodies.keys().eq(layouts.bodies.keys()), "every shipped hull needs its own layout");
    }
    layouts.bodies.into_iter().map(|(name, record)| {
        let data = &dimensions.bodies[&name];
        let motor = match name.split_once('-').unwrap().0 {
            "fishingBoat" => Some(Motor::Fishing),
            "motorYacht" => Some(Motor::Yacht),
            "jetSki" => Some(Motor::Jet),
            "sailYacht" => Some(Motor::Auxiliary),
            craft => panic!("unknown boat type: {craft}"),
        };
        let hull = Hull {
            loa: data.dimensions_m.loa_overall,
            beam: data.dimensions_m.beam_hull,
            mass_kg: data.canoe_body_displacement_kg,
        };
        (name, hull, motor, record.layout)
    }).collect()
}

impl AuthoredLayout {
    fn collision(&self) -> Arc<BoatInterior> {
        Arc::new(BoatInterior::new(self.triangles.clone(), self.boarding.clone(), self.helm).unwrap())
    }
}

fn pose(w: &CollisionWorld) -> DeckPose {
    w.harbour.as_ref().unwrap().deck_boat(&w.physics, 0).unwrap()
}

fn local_feet(p: &Player, boat: &DeckPose) -> DVec3 {
    boat.rotation.inverse() * (p.character.feet() - boat.position)
}

fn traverse(p: &mut Player, w: &mut CollisionWorld, marker: DVec3, crouch: bool) -> Result<(), DVec3> {
    for _ in 0..360 {
        let boat = pose(w);
        let local = local_feet(p, &boat);
        let delta = boat.point(marker) - p.character.feet();
        if delta.x.hypot(delta.z) < 0.15 && (local.y - marker.y).abs() < 0.30 && p.aboard_boat(w) == Some(0) {
            return Ok(());
        }
        let movement = (delta.with_y(0.0) * 4.0).clamp_length_max(0.70);
        p.yaw = 0.0;
        p.fixed_step(w, &StepInput { move_x: -movement.x, move_y: movement.z, crouch, ..Default::default() });
    }
    Err(local_feet(p, &pose(w)))
}

#[test]
fn a_character_can_walk_the_authored_routes() {
    let mut failures = Vec::new();
    for (name, hull, motor, layout) in authored_boats() {
        assert!(!layout.routes.is_empty(), "{name} needs a documented route");
        if motor == Some(Motor::Jet) {
            // The stern step is the access point for direct straddle-seat entry.
            continue;
        }
        let mut w = basin_with(hull, motor, Some(layout.collision()));
        for (route, markers) in layout.routes {
            let crouch = route.starts_with("Crouched");
            assert!(markers.len() >= 2, "{name}, {route}");
            let first = DVec3::from_array(markers[0]);
            let mut p = Player::new(pose(&w).point(first) + DVec3::Y * 0.02, 0.0);
            let trip = markers.iter().chain(markers.iter().rev().skip(1));
            for (i, &marker) in trip.enumerate() {
                let marker = DVec3::from_array(marker);
                if let Err(feet) = traverse(&mut p, &mut w, marker, crouch) {
                    failures.push(format!("{name}, {route}, waypoint {i}: expected {marker:.3}, reached {feet:.3}"));
                    break;
                }
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

#[test]
fn authored_boats_keep_boarding_and_helm_actions_distinct() {
    let mut failures = Vec::new();
    for (name, hull, motor, layout) in authored_boats() {
        assert_eq!(layout.helm.is_some(), motor.is_some(), "{name}: authored powered helm");
        let mut w = basin_with(hull, motor, Some(layout.collision()));
        let toggle = StepInput { vehicle_toggle: true, ..Default::default() };
        for (i, &marker) in layout.boarding.iter().enumerate() {
            let boat = pose(&w);
            let marker = DVec3::from_array(marker);
            let direction = if marker.x.abs() > hull.beam * 0.2 {
                DVec3::X * marker.x.signum()
            } else {
                DVec3::Z * marker.z.signum()
            };
            let start = boat.point(marker + direction * 1.20);
            let mut p = Player::new(start.with_y(-0.4), 0.0);
            p.fixed_step(&mut w, &toggle);
            if motor == Some(Motor::Jet) {
                if p.mode != Mode::Boating(0) {
                    failures.push(format!("{name}, boarding point {i}: stern boarding should take the straddle seat"));
                    continue;
                }
                p.fixed_step(&mut w, &toggle);
                if p.mode != Mode::OnFoot || p.aboard_boat(&w).is_some() {
                    failures.push(format!("{name}, boarding point {i}: disembarking should leave the watercraft"));
                }
            } else if p.mode != Mode::OnFoot || p.aboard_boat(&w) != Some(0) {
                failures.push(format!("{name}, boarding point {i}: expected to stand on deck, feet {:.3}", p.character.feet()));
            }
        }

        if let Some(helm) = layout.helm.filter(|_| motor != Some(Motor::Jet)) {
            // The route test covers physical travel. Establish the separate action at the helm.
            let mut p = Player::new(pose(&w).point(DVec3::from_array(helm)) + DVec3::Y * 0.02, 0.0);
            p.fixed_step(&mut w, &StepInput::default());
            p.fixed_step(&mut w, &toggle);
            if p.mode != Mode::Boating(0) {
                failures.push(format!("{name}: the separate helm action should start piloting"));
                continue;
            }
            p.fixed_step(&mut w, &toggle);
            if p.mode != Mode::OnFoot || p.aboard_boat(&w) != Some(0) {
                failures.push(format!("{name}: leaving the helm should stand back on deck"));
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

#[test]
fn both_sailboat_helms_drive_the_auxiliary_forward_and_astern() {
    for (name, hull, motor, layout) in authored_boats().into_iter().filter(|b| b.2 == Some(Motor::Auxiliary)) {
        let mut w = basin_with(hull, motor, Some(layout.collision()));
        let helm = DVec3::from_array(layout.helm.unwrap());
        let mut p = Player::new(pose(&w).point(helm) + DVec3::Y * 0.02, 0.0);
        p.fixed_step(&mut w, &StepInput::default());
        p.fixed_step(&mut w, &StepInput { vehicle_toggle: true, ..Default::default() });
        assert_eq!(p.mode, Mode::Boating(0), "{name}: take its cockpit wheel");
        for _ in 0..720 { p.fixed_step(&mut w, &StepInput { keyboard_forward: true, ..Default::default() }); }
        let speed = p.piloted_boat(&w).unwrap().forward_speed();
        assert!((2.2..3.8).contains(&speed), "{name}: full auxiliary speed {speed} m/s");
        for _ in 0..720 { p.fixed_step(&mut w, &StepInput { keyboard_reverse: true, ..Default::default() }); }
        let speed = p.piloted_boat(&w).unwrap().forward_speed();
        assert!((-1.3..-0.5).contains(&speed), "{name}: astern speed {speed} m/s");
    }
}

#[test]
fn the_helm_can_be_released_and_retaken_while_the_motor_yacht_coasts() {
    let Some((_, hull, motor, layout)) = authored_boats().into_iter().find(|(name, _, _, _)| name == "motorYacht-a") else {
        // A scratch layout may contain only the edited hulls.
        assert!(std::env::var_os("EO_TEST_BOAT_LAYOUT").is_some());
        return;
    };
    let mut w = basin_with(hull, motor, Some(layout.collision()));
    let helm = DVec3::from_array(layout.helm.unwrap());
    let mut p = Player::new(pose(&w).point(helm) + DVec3::Y * 0.03, 0.0);
    let idle = StepInput::default();
    let helm_button = StepInput { vehicle_toggle: true, ..idle };
    let forward = StepInput { keyboard_forward: true, ..idle };
    for _ in 0..12 {
        p.fixed_step(&mut w, &idle);
    }
    assert_eq!(p.aboard_boat(&w), Some(0));
    p.fixed_step(&mut w, &helm_button);
    assert_eq!(p.mode, Mode::Boating(0));
    for _ in 0..180 {
        p.fixed_step(&mut w, &forward);
    }
    let underway = p.piloted_boat(&w).unwrap();
    assert!(underway.forward_speed() > 3.0, "speed {:.2}", underway.forward_speed());

    p.fixed_step(&mut w, &helm_button);
    assert_eq!(p.mode, Mode::OnFoot);
    assert_eq!(p.aboard_boat(&w), Some(0));
    let local = local_feet(&p, &pose(&w));
    for _ in 0..45 {
        p.fixed_step(&mut w, &idle);
        assert_eq!(p.aboard_boat(&w), Some(0));
    }
    let coasting = pose(&w);
    let coast_speed = coasting.velocity.dot(coasting.rotation * DVec3::Z);
    assert!(coasting.position.distance(underway.position) > 1.0);
    assert!(coast_speed > 1.5 && coast_speed < underway.forward_speed(), "coasting speed {coast_speed:.2}");
    let drift = local_feet(&p, &coasting) - local;
    assert!(drift.length() < 0.12, "deck-relative drift {drift:.3}");

    p.fixed_step(&mut w, &helm_button);
    assert_eq!(p.mode, Mode::Boating(0));
    assert!(p.piloted_boat(&w).unwrap().forward_speed() > 1.5);
}

#[test]
fn an_accelerating_boat_leaves_a_propagating_wake() {
    let mut w = basin(Some(Motor::Jet));
    let mut p = Player::new(DVec3::new(0., HULL.freeboard(), 0.), 0.);
    p.swim_options = eo_player::swim::SwimOptions::local_play();
    let mut map = ActionMap::default();
    press(&mut p, &mut w, &mut map, &["KeyF"], 1);
    assert_eq!(p.mode, Mode::Boating(0));
    press(&mut p, &mut w, &mut map, &["KeyW"], 90);
    let field = w.water_motion.as_ref().unwrap().window.as_ref().unwrap();
    let wake = field.read([2., 0.], 0.);
    assert!(wake.height.abs() > 1e-5 && wake.velocity[0].abs() > 1e-5, "wake {}", wake.height);
}
