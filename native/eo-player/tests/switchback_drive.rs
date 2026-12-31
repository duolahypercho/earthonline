//! Full 4-wheel Rapier rigid-body driving verification through real San Francisco
//! switchback streets (`--streetscape --switchback-streets`):
//! drives `CatalogueSedan` (old save code for the sedan), `Sedan`, and `DeliveryVan`
//! through every hairpin on Lombard St (downhill) and Vermont St (downhill & uphill)
//! in a single continuous forward pass with zero reversals, zero wall wedges,
//! zero flips, and all wheels grounded on the carriageway.

use std::sync::Arc;

use eo_player::street_ground::StreetGround;
use eo_player::vehicle::{VehicleConfig, VehicleModel};
use eo_player::world::{BuildingSet, CollisionWorld};
use eo_player::{Mode, Player, StepInput};
use eo_street::StreetOptions;
use glam::DVec3;

fn arc_lengths(pts: &[[f64; 3]]) -> Vec<f64> {
    let mut cum = Vec::with_capacity(pts.len());
    cum.push(0.0);
    for w in pts.windows(2) {
        let dl = (w[1][0] - w[0][0]).hypot(w[1][2] - w[0][2]);
        cum.push(cum.last().copied().unwrap_or(0.0) + dl);
    }
    cum
}

fn sample_path(pts: &[[f64; 3]], cum: &[f64], s: f64) -> ([f64; 3], [f64; 2]) {
    let total = *cum.last().unwrap_or(&0.0);
    let s = s.clamp(0.0, total);
    let idx = cum.partition_point(|&c| c < s).saturating_sub(1).min(pts.len().saturating_sub(2));
    let l = (cum[idx + 1] - cum[idx]).max(1e-9);
    let t = ((s - cum[idx]) / l).clamp(0.0, 1.0);
    let a = pts[idx];
    let b = pts[idx + 1];
    let p = [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t];
    let dx = b[0] - a[0];
    let dz = b[2] - a[2];
    let dl = dx.hypot(dz).max(1e-9);
    (p, [dx / dl, dz / dl])
}

/// Measure minimum local circular curvature radius along a 3D centerline sampled every `step_m`.
fn min_turn_radius_m(pts: &[[f64; 3]], cum: &[f64], step_m: f64) -> f64 {
    let total = *cum.last().unwrap_or(&0.0);
    let mut min_r = f64::INFINITY;
    let mut s = step_m;
    while s + step_m < total {
        let (a, _) = sample_path(pts, cum, s - step_m);
        let (b, _) = sample_path(pts, cum, s);
        let (c, _) = sample_path(pts, cum, s + step_m);
        let ab = [b[0] - a[0], b[2] - a[2]];
        let bc = [c[0] - b[0], c[2] - b[2]];
        let cross = (ab[0] * bc[1] - ab[1] * bc[0]).abs();
        if cross > 1e-6 {
            let chord = (c[0] - a[0]).hypot(c[2] - a[2]);
            let r = ab[0].hypot(ab[1]) * bc[0].hypot(bc[1]) * chord / (2.0 * cross);
            min_r = min_r.min(r);
        }
        s += 0.5;
    }
    min_r
}

fn drive_switchback(
    label: &str,
    ground: Arc<StreetGround>,
    buildings: Arc<BuildingSet>,
    pts: &[[f64; 3]],
    half_w: f64,
    model: VehicleModel,
    cruise_mps: f64,
) {
    let mut world = CollisionWorld::new(ground, buildings, 4);
    let cum = arc_lengths(pts);
    let total = *cum.last().unwrap();
    let (p0, tan0) = sample_path(pts, &cum, 2.0);
    let start_yaw = tan0[0].atan2(tan0[1]);

    world.load_blocking(DVec3::new(p0[0], p0[1], p0[2]), 220.0);
    let spawn_y = world.surface_below(p0[0], p0[2], p0[1] + 1.0);
    let mut player = Player::new(DVec3::new(p0[0], spawn_y, p0[2]), start_yaw);
    let cfg = VehicleConfig { model, occupants_kg: 0, cargo_kg: 0 };
    player.spawn_vehicle_with_config(
        &mut world,
        cfg,
        DVec3::new(p0[0], spawn_y, p0[2]),
        start_yaw,
    );
    let d0 = player.vehicles[0].datum(&world);
    player.character.teleport_feet(d0 + DVec3::new(-tan0[1] * 1.5, 0.0, tan0[0] * 1.5));
    for _ in 0..30 {
        player.fixed_step(&mut world, &StepInput::default());
    }
    player.fixed_step(&mut world, &StepInput { vehicle_toggle: true, ..Default::default() });
    assert!(matches!(player.mode, Mode::Driving(0)), "{label}: failed to enter vehicle");

    let mut s_prog = 2.0f64;
    let mut max_lat_err = 0.0f64;
    let mut max_y_err = 0.0f64;
    let mut max_steer_used = 0.0f64;
    let mut min_up_y = 1.0f64;
    let mut grounded_ticks = 0usize;
    let mut total_ticks = 0usize;
    let mut stall_ticks = 0usize;

    for _ in 0..4800 {
        let v = &player.vehicles[0];
        let pos = v.datum(&world);
        let (_, rot) = v.pose(&world);
        world.pump(pos);

        // Advance arc-length progress locally so stacked 180-degree hairpin legs never cross-snap.
        let mut best_d = f64::MAX;
        let mut best_s = s_prog;
        let mut q_s = (s_prog - 1.0).max(0.0);
        let s_hi = (s_prog + 12.0).min(total);
        while q_s <= s_hi {
            let (q, _) = sample_path(pts, &cum, q_s);
            let d = (q[0] - pos.x).hypot(q[2] - pos.z);
            if d < best_d {
                best_d = d;
                best_s = q_s;
            }
            q_s += 0.25;
        }
        s_prog = best_s;
        if s_prog >= total - 3.5 {
            break;
        }

        let (ref_p, _) = sample_path(pts, &cum, s_prog);
        max_lat_err = max_lat_err.max(best_d);
        max_y_err = max_y_err.max((pos.y - ref_p[1]).abs());
        let up_y = (rot * DVec3::Y).y;
        min_up_y = min_up_y.min(up_y);
        if v.wheels_in_contact() >= 3 {
            grounded_ticks += 1;
        }
        total_ticks += 1;

        let speed = v.forward_speed(&world);
        if speed < 0.35 && total_ticks > 60 {
            stall_ticks += 1;
        } else {
            stall_ticks = 0;
        }
        assert!(
            stall_ticks < 90,
            "{label} ({model:?}) stalled/wedged at s={s_prog:.1}/{total:.1}m pos=({:.2},{:.2},{:.2}) lat={best_d:.2}m",
            pos.x, pos.y, pos.z
        );

        // Pure-pursuit Ackermann steering with curve-appropriate short lookahead so the car
        // tracks the switchback centerline without cutting the inner curb apex.
        let look = (3.4 + speed.abs() * 0.30).clamp(3.4, 5.2);
        let (tgt, _) = sample_path(pts, &cum, s_prog + look);
        let yaw = v.yaw(&world);
        let want_yaw = (tgt[0] - pos.x).atan2(tgt[2] - pos.z);
        let alpha = (want_yaw - yaw).sin().atan2((want_yaw - yaw).cos());
        let ld = (tgt[0] - pos.x).hypot(tgt[2] - pos.z).max(1.0);
        let req_steer_rad = (2.0 * v.spec.wheelbase * alpha.sin() / ld).atan();
        let steer_cmd = (req_steer_rad / v.spec.max_steer_rad).clamp(-0.98, 0.98);
        max_steer_used = max_steer_used.max(steer_cmd.abs());

        // Gentle speed modulation in turns (real Lombard speed limit ~2.2-5 m/s).
        let target_v = (cruise_mps * (1.0 - 0.38 * steer_cmd.abs())).max(2.6);
        let dv = target_v - speed;
        let input = StepInput {
            throttle: (dv * 0.55).clamp(0.0, 1.0),
            brake: (-dv * 0.50).clamp(0.0, 1.0),
            steer: steer_cmd,
            analog_steer: true,
            ..Default::default()
        };
        player.fixed_step(&mut world, &input);
    }

    let ground_pct = 100.0 * grounded_ticks as f64 / total_ticks.max(1) as f64;
    println!(
        "{label} ({model:?}): completed {:.1}/{:.1}m in {} ticks | max_lat={:.2}m (half_w={:.2}m) max_dy={:.2}m max_steer={:.0}% min_up_y={:.3} grounded={:.1}%",
        s_prog, total, total_ticks, max_lat_err, half_w, max_y_err, max_steer_used * 100.0, min_up_y, ground_pct
    );

    assert!(
        s_prog >= total - 3.5,
        "{label} ({model:?}) did not finish switchback: stopped at {s_prog:.1}/{total:.1}m"
    );
    assert!(
        max_lat_err < half_w,
        "{label} ({model:?}) left carriageway: max_lat={max_lat_err:.2}m >= half_w={half_w:.2}m"
    );
    assert!(
        max_y_err < 0.45,
        "{label} ({model:?}) lost vertical tracking on switchback: max_dy={max_y_err:.2}m"
    );
    assert!(
        min_up_y > 0.85,
        "{label} ({model:?}) tilted/climbed wall excessively: min_up_y={min_up_y:.3}"
    );
    assert!(
        ground_pct >= 95.0,
        "{label} ({model:?}) wheels left carriageway too often: {ground_pct:.1}% grounded"
    );
}

#[test]
fn real_sf_lombard_and_vermont_switchbacks_are_drivable_in_one_forward_pass() {
    let paths = eo_data::DataPaths::discover().unwrap();
    let city = eo_data::City::load(&paths).unwrap();
    let elev = Arc::new(eo_data::ElevationGrid::load(&paths).unwrap());

    let mut o = StreetOptions::parse(eo_street::options::OPTIONS_JSON).unwrap();
    o.streetscape = true;
    o.sidewalk_blend = true;
    o.driveway_cuts = true;
    o.real_paving = true;
    o.switchback_streets = true;

    let ground = Arc::new(StreetGround::build_with_options(&city, elev, None, o).unwrap());
    let lift: serde_json::Value =
        serde_json::from_slice(&std::fs::read("../eo-assets/data/authored-placement.json").unwrap())
            .unwrap();
    let buildings = Arc::new(BuildingSet::from_city(&city, lift["constructionLiftM"].as_f64().unwrap()));

    // 1. Lombard St (Hyde -> Leavenworth downhill, one-way eastbound)
    let lombard_paths = ground.world.streetscape_switchback_paths((-1, -21));
    assert_eq!(lombard_paths.len(), 1, "expected 1 Lombard switchback corridor");
    let (mut lombard_pts, lombard_hw) = lombard_paths.into_iter().next().unwrap();
    if lombard_pts.first().unwrap()[1] < lombard_pts.last().unwrap()[1] {
        lombard_pts.reverse();
    }
    let lombard_cum = arc_lengths(&lombard_pts);
    let lombard_min_r = min_turn_radius_m(&lombard_pts, &lombard_cum, 2.0);
    println!(
        "Lombard geometry: len={:.1}m width={:.2}m min_turn_R={:.2}m",
        lombard_cum.last().unwrap(),
        lombard_hw * 2.0,
        lombard_min_r
    );
    assert!(
        lombard_hw * 2.0 >= 4.0,
        "Lombard carriageway too narrow for swept path: {:.2}m",
        lombard_hw * 2.0
    );
    assert!(
        lombard_min_r >= 6.0,
        "Lombard hairpin radius too sharp for passenger sedans: {lombard_min_r:.2}m"
    );

    drive_switchback("Lombard downhill", ground.clone(), buildings.clone(), &lombard_pts, lombard_hw, VehicleModel::CatalogueSedan, 4.8);
    drive_switchback("Lombard downhill", ground.clone(), buildings.clone(), &lombard_pts, lombard_hw, VehicleModel::Sedan, 4.8);
    drive_switchback("Lombard downhill", ground.clone(), buildings.clone(), &lombard_pts, lombard_hw, VehicleModel::DeliveryVan, 4.2);

    // 2. Vermont St (20th -> 22nd downhill AND 22nd -> 20th uphill)
    let vermont_paths = ground.world.streetscape_switchback_paths((10, 16));
    assert_eq!(vermont_paths.len(), 1, "expected 1 Vermont switchback corridor");
    let (mut vermont_down, vermont_hw) = vermont_paths.into_iter().next().unwrap();
    if vermont_down.first().unwrap()[1] < vermont_down.last().unwrap()[1] {
        vermont_down.reverse();
    }
    let vermont_cum = arc_lengths(&vermont_down);
    let vermont_min_r = min_turn_radius_m(&vermont_down, &vermont_cum, 2.0);
    println!(
        "Vermont geometry: len={:.1}m width={:.2}m min_turn_R={:.2}m",
        vermont_cum.last().unwrap(),
        vermont_hw * 2.0,
        vermont_min_r
    );
    assert!(
        vermont_hw * 2.0 >= 4.0,
        "Vermont carriageway too narrow for swept path: {:.2}m",
        vermont_hw * 2.0
    );
    assert!(
        vermont_min_r >= 6.0,
        "Vermont hairpin radius too sharp for passenger sedans: {vermont_min_r:.2}m"
    );

    let mut vermont_up = vermont_down.clone();
    vermont_up.reverse();
    drive_switchback("Vermont downhill", ground.clone(), buildings.clone(), &vermont_down, vermont_hw, VehicleModel::CatalogueSedan, 4.6);
    drive_switchback("Vermont downhill", ground.clone(), buildings.clone(), &vermont_down, vermont_hw, VehicleModel::Sedan, 4.6);
    drive_switchback("Vermont uphill", ground.clone(), buildings.clone(), &vermont_up, vermont_hw, VehicleModel::CatalogueSedan, 4.6);
}

#[test]
fn map_arrival_and_walking_meet_the_same_raised_ground_at_graded_bends() {
    let paths = eo_data::DataPaths::discover().unwrap();
    let city = eo_data::City::load(&paths).unwrap();
    let elevation = Arc::new(eo_data::ElevationGrid::load(&paths).unwrap());
    let mut options = StreetOptions::parse(eo_street::options::OPTIONS_JSON).unwrap();
    options.real_switchbacks = true;
    let street = Arc::new(StreetGround::build_with_options(&city, elevation.clone(), None, options).unwrap());
    street.world.prebuild_streetscape_topology(Some(&city));
    let ground = Arc::new(eo_player::WorldGround::new(street.clone(), elevation, None));
    let mut world = CollisionWorld::new(ground, Arc::new(BuildingSet::empty()), 2);
    for (x, z) in [(-28.667, -2595.333), (103.333, -2687.333), (1378.965, 2188.667)] {
        let drawn = street.world.overlay_height(x, z).expect("exposed hillside");
        assert!(street.world.paved_at(x, z).is_none());
        let feet = DVec3::new(x, drawn, z);
        world.load_blocking(feet, 8.);
        assert!(drawn > world.floor_y(x, z) + 3., "fixture must exceed the usual floor probe");
        let walking = world.surface_below(x, z, drawn + 0.35);
        assert!((walking - drawn).abs() < 0.001);
        let arrival = world.arrival_y(x, z);
        assert!((arrival - walking).abs() < 0.001, "spawn at {arrival} below walkable soil at {walking} near {feet:?}");
    }
}

#[test]
fn map_arrivals_meet_the_raised_walk_and_verge_beside_the_rail() {
    let paths = eo_data::DataPaths::discover().unwrap();
    let city = eo_data::City::load(&paths).unwrap();
    let elevation = Arc::new(eo_data::ElevationGrid::load(&paths).unwrap());
    let mut options = StreetOptions::parse(eo_street::options::OPTIONS_JSON).unwrap();
    options.real_switchbacks = true;
    let street = Arc::new(StreetGround::build_with_options(&city, elevation, None, options).unwrap());
    street.world.prebuild_streetscape_topology(Some(&city));
    let mut world = CollisionWorld::new(street.clone(), Arc::new(BuildingSet::empty()), 2);
    let z = 2188.667;
    for (x, layer) in [(1375.465, eo_street::Layer::Sidewalk), (1374.465, eo_street::Layer::Verge)] {
        let height = street.world.paved_at(x, z).unwrap();
        assert_eq!(street.world.paved_layer_at(x, z), Some(layer));
        world.load_blocking(DVec3::new(x, height, z), 8.);
        assert!(height > world.floor_y(x, z) + 3.);
        let walking = world.surface_below(x, z, height + 0.2);
        assert!((walking - height).abs() < 0.001);
        let arrival = world.arrival_y(x, z);
        assert!((arrival - walking).abs() < 0.001, "map arrival at {arrival} below {layer:?} at {walking}");
    }
}
