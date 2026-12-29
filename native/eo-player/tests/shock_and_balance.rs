//! Regression tests for shock-absorber damping, progressive bump stops,
//! anti-roll bar balance, coupled 4-wheel PGS lateral stability (no 30 Hz chatter),
//! steering-preserving ABS, grazing-slope protection, and high-speed keyboard
//! steering authority.

use eo_player::tuning::{FIXED_STEP_S, GRAVITY_MPS2};
use eo_player::vehicle::{VehicleConfig, VehicleModel};
use eo_player::world::{SurfaceMesh, TILE_SIZE_M, TileKey};
use eo_player::{BuildingSet, CollisionWorld, GroundProvider, Player, StepInput};
use glam::DVec3;
use std::sync::Arc;

struct FlatRoad;
impl GroundProvider for FlatRoad {
    fn ground_y(&self, _: f64, _: f64) -> f64 {
        0.0
    }
}

/// Flat carriageway for `x >= 0`, raised `height` step for `x < 0` on `z in [128, 134]`
/// so only the right-side wheels strike an asymmetric bump and step back down.
struct OneWheelBumpRoad {
    height: f64,
    z0: f64,
    z1: f64,
}
impl GroundProvider for OneWheelBumpRoad {
    fn ground_y(&self, _: f64, _: f64) -> f64 {
        0.0
    }
    fn surface_tile(&self, key: TileKey) -> Option<SurfaceMesh> {
        let (x0, z0) = key.origin();
        let z1 = z0 + TILE_SIZE_M;
        if z1 < self.z0 || z0 > self.z1 || x0 > 10.0 || x0 + TILE_SIZE_M < -10.0 {
            return None;
        }
        let h = self.height;
        let q = |a: [f64; 3], b: [f64; 3], c: [f64; 3], d: [f64; 3]| [[a, b, c], [a, c, d]];
        let mut s = SurfaceMesh::default();
        // Smooth 0.4 m entry/exit ramps on x in [-6, 0] so right wheels climb and drop cleanly.
        let r = 0.4;
        s.street.extend(q([-6.0, 0.0, self.z0 - r], [-6.0, h, self.z0], [0.0, h, self.z0], [0.0, 0.0, self.z0 - r]));
        s.street.extend(q([-6.0, h, self.z0], [-6.0, h, self.z1], [0.0, h, self.z1], [0.0, h, self.z0]));
        s.street.extend(q([-6.0, h, self.z1], [-6.0, 0.0, self.z1 + r], [0.0, 0.0, self.z1 + r], [0.0, h, self.z1]));
        Some(s)
    }
}

/// Flat road with a near-vertical 85-degree chamfered lip along `x = -0.78`
/// to exercise Rapier's `contact_normal.dot(chassis_up) < 0.15` grazing slope path.
struct GrazingLipRoad;
impl GroundProvider for GrazingLipRoad {
    fn ground_y(&self, _: f64, _: f64) -> f64 {
        0.0
    }
    fn surface_tile(&self, key: TileKey) -> Option<SurfaceMesh> {
        if key != (TileKey { x: 0, z: 0 }) && key != (TileKey { x: 0, z: 1 }) {
            return None;
        }
        let q = |a: [f64; 3], b: [f64; 3], c: [f64; 3], d: [f64; 3]| [[a, b, c], [a, c, d]];
        let mut s = SurfaceMesh::default();
        // Steep 85 deg face (cos ~ 0.087 < 0.1) in STREET layer so the wheel ray hits it.
        s.street.extend(q([7.18, 0.0, 125.0], [7.18, 0.0, 145.0], [7.15, 0.34, 145.0], [7.15, 0.34, 125.0]));
        Some(s)
    }
}

fn settled_car(
    ground: Arc<dyn GroundProvider>,
    model: VehicleModel,
    cargo_kg: u16,
    start: DVec3,
) -> (Player, CollisionWorld) {
    let mut world = CollisionWorld::new(ground, Arc::new(BuildingSet::empty()), 1);
    world.load_blocking(start, 180.0);
    let mut player = Player::new(start, 0.0);
    player.spawn_config = VehicleConfig {
        model,
        occupants_kg: 0,
        cargo_kg,
    }
    .validated()
    .unwrap();
    let i = player.spawn_vehicle(&mut world, start.x, start.z, 0.0);
    player.enter_vehicle(i);
    for _ in 0..240 {
        player.fixed_step(
            &mut world,
            &StepInput {
                handbrake: true,
                ..Default::default()
            },
        );
    }
    (player, world)
}

#[test]
fn shock_absorbers_settle_after_two_meter_drop_without_excessive_rebound() {
    for (model, cargo_kg) in [
        (VehicleModel::Hatchback, 0),
        (VehicleModel::Sedan, 0),
        (VehicleModel::DeliveryVan, 0),
        (VehicleModel::DeliveryVan, 600),
        (VehicleModel::DeliveryVan, 1500),
    ] {
        let (mut p, mut w) = settled_car(
            Arc::new(FlatRoad),
            model,
            cargo_kg,
            DVec3::new(8.0, 0.0, 120.0),
        );
        let eq_y = p.vehicles[0].datum(&w).y;
        let h = p.vehicles[0].body;
        let pos = w.physics.bodies[h].translation();
        w.physics.bodies[h].set_translation(pos + rapier3d::prelude::Vector::Y * 2.0, true);
        w.physics.bodies[h].set_linvel([0.0, 0.0, 5.0].into(), true);

        let mut touchdown_tick = None;
        let mut grounded_streak = 0usize;
        let mut bounced_air_ticks = 0usize;
        let mut lowest = f64::INFINITY;
        let mut max_rebound = 0.0_f64;
        let mut last_unsettled_tick = 0usize;

        for tick in 0..240 {
            p.fixed_step(&mut w, &StepInput::default());
            let car = &p.vehicles[0];
            let y = car.datum(&w).y;
            let vy = f64::from(w.physics.bodies[h].linvel().y);
            let contacts = car.wheels_in_contact();
            if touchdown_tick.is_none() && contacts > 0 {
                touchdown_tick = Some(tick);
            }
            if let Some(t0) = touchdown_tick {
                lowest = lowest.min(y);
                if contacts == 4 {
                    grounded_streak += 1;
                } else if grounded_streak >= 5 && contacts == 0 {
                    bounced_air_ticks += 1;
                }
                if tick > t0 + 5 {
                    max_rebound = max_rebound.max(y - eq_y);
                }
                if (y - eq_y).abs() > 0.015 || vy.abs() > 0.08 {
                    last_unsettled_tick = tick - t0;
                }
            }
        }
        let t0 = touchdown_tick.expect("vehicle must touch down");
        let final_err = (p.vehicles[0].datum(&w).y - eq_y).abs();
        eprintln!(
            "2m drop {model:?} +{cargo_kg}kg: touchdown@{t0}, lowest={lowest:.3}m (eq={eq_y:.3}m), \
             max_rebound={max_rebound:.3}m, bounce_air={bounced_air_ticks}, settle_ticks={last_unsettled_tick}, \
             final_err={final_err:.4}m"
        );
        assert_eq!(p.vehicles[0].wheels_in_contact(), 4);
        assert_eq!(
            bounced_air_ticks, 0,
            "{model:?} +{cargo_kg}kg bounced back airborne for {bounced_air_ticks} ticks"
        );
        assert!(
            max_rebound < 0.10,
            "{model:?} +{cargo_kg}kg excessive rebound {max_rebound:.3} m"
        );
        assert!(
            last_unsettled_tick < 110,
            "{model:?} +{cargo_kg}kg took {last_unsettled_tick} ticks to settle"
        );
        assert!(
            final_err < 0.015,
            "{model:?} +{cargo_kg}kg did not settle near equilibrium ({final_err:.4} m)"
        );
    }
}

#[test]
fn steady_cornering_body_roll_is_composed_for_sedan_and_loaded_van() {
    let radius = 150.0 * 0.3048;
    for (model, cargo_kg, target_g, max_roll_deg) in [
        (VehicleModel::Sedan, 0, 0.70, 3.5),
        (VehicleModel::DeliveryVan, 0, 0.40, 3.5),
        (VehicleModel::DeliveryVan, 600, 0.40, 5.0),
        (VehicleModel::DeliveryVan, 1500, 0.40, 5.5),
    ] {
        let (mut p, mut w) = settled_car(
            Arc::new(FlatRoad),
            model,
            cargo_kg,
            DVec3::new(8.0, 0.0, 120.0),
        );
        let start = p.position(&w);
        let centre = start + DVec3::X * radius;
        let v_ref = (target_g * GRAVITY_MPS2 * radius).sqrt();
        let body = p.vehicles[0].body;
        w.physics.bodies[body].set_linvel([0.0, 0.0, v_ref as f32].into(), true);

        let mut peak_roll_deg = 0.0_f64;
        let mut roll_sum = 0.0_f64;
        let mut lat_accel_sum = 0.0_f64;
        let mut samples = 0usize;
        let mut all_four_ticks = 0usize;

        for tick in 0..900 {
            let car = &p.vehicles[0];
            let at = car.datum(&w);
            let radial = at - centre;
            let angle = radial.z.atan2(-radial.x);
            let ahead = angle + 0.28;
            let goal = centre + DVec3::new(-ahead.cos(), 0.0, ahead.sin()) * radius;
            let delta = goal - at;
            let yaw = car.yaw(&w);
            let error = delta.x.atan2(delta.z) - yaw;
            let rack = (2.0 * car.spec.wheelbase * error.sin() / delta.x.hypot(delta.z)).atan();
            let speed = car.forward_speed(&w);
            let before = w.physics.bodies[body].linvel();
            let input = StepInput {
                steer: (rack / car.spec.max_steer_rad).clamp(-1.0, 1.0),
                analog_steer: true,
                throttle: (0.17 + (v_ref - speed) * 0.5).clamp(0.0, 1.0),
                ..Default::default()
            };
            p.fixed_step(&mut w, &input);
            let contacts = p.vehicles[0].wheels_in_contact();
            assert!(
                contacts >= 3,
                "{model:?} +{cargo_kg}kg lost wheel contact ({contacts}) at tick {tick}"
            );
            if contacts == 4 {
                all_four_ticks += 1;
            }
            if tick >= 300 {
                let after = w.physics.bodies[body].linvel();
                let side_delta = f64::from(before.z) * f64::from(after.x - before.x)
                    - f64::from(before.x) * f64::from(after.z - before.z);
                lat_accel_sum +=
                    side_delta / (f64::from(before.x.hypot(before.z)) * FIXED_STEP_S);
                let (_, rot) = p.vehicles[0].pose(&w);
                let roll_deg = (rot * DVec3::X).y.clamp(-1.0, 1.0).asin().abs().to_degrees();
                peak_roll_deg = peak_roll_deg.max(roll_deg);
                roll_sum += roll_deg;
                samples += 1;
            }
        }
        assert!(
            all_four_ticks >= 890,
            "{model:?} +{cargo_kg}kg had all 4 wheels grounded only {all_four_ticks}/900 ticks"
        );
        let mean_roll_deg = roll_sum / samples as f64;
        let measured_g = lat_accel_sum / (samples as f64 * GRAVITY_MPS2);
        eprintln!(
            "cornering roll {model:?} +{cargo_kg}kg @ {target_g:.2}g: measured {measured_g:.3}g, \
             mean roll {mean_roll_deg:.2} deg, peak roll {peak_roll_deg:.2} deg"
        );
        assert!(
            (measured_g - target_g).abs() < 0.06,
            "{model:?} +{cargo_kg}kg did not hold target cornering g: {measured_g:.3}g"
        );
        assert!(
            peak_roll_deg < max_roll_deg,
            "{model:?} +{cargo_kg}kg rolled {peak_roll_deg:.2} deg (limit {max_roll_deg:.1} deg)"
        );
    }
}

#[test]
fn no_30hz_lateral_or_roll_chatter_after_asymmetric_bump_and_landing() {
    for (model, cargo_kg) in [
        (VehicleModel::Sedan, 0),
        (VehicleModel::DeliveryVan, 600),
        (VehicleModel::DeliveryVan, 1500),
    ] {
        // Case A: Tilted drop landing with lateral + forward velocity.
        {
            let (mut p, mut w) = settled_car(
                Arc::new(FlatRoad),
                model,
                cargo_kg,
                DVec3::new(8.0, 0.0, 120.0),
            );
            let h = p.vehicles[0].body;
            let pos = w.physics.bodies[h].translation();
            let tilt = glam::Quat::from_rotation_z(4.0_f32.to_radians());
            w.physics.bodies[h].set_translation(pos + rapier3d::prelude::Vector::Y * 1.2, true);
            w.physics.bodies[h].set_rotation(
                rapier3d::prelude::Rotation::from_array(tilt.to_array()),
                true,
            );
            w.physics.bodies[h].set_linvel([0.6, 0.0, 8.0].into(), true);

            let mut prev_vlat = 0.0_f64;
            let mut vlat_streak = 0usize;
            let mut max_vlat_streak = 0usize;
            let mut prev_wroll = 0.0_f64;
            let mut wroll_streak = 0usize;
            let mut max_wroll_streak = 0usize;
            for _ in 0..240 {
                p.fixed_step(&mut w, &StepInput::default());
                let car = &p.vehicles[0];
                if car.wheels_in_contact() == 0 {
                    continue;
                }
                let (_, rot) = car.pose(&w);
                let body = &w.physics.bodies[h];
                let lin = DVec3::from_array(body.linvel().to_array().map(f64::from));
                let ang = DVec3::from_array(body.angvel().to_array().map(f64::from));
                let v_lat = lin.dot(rot * DVec3::X);
                let w_roll = ang.dot(rot * DVec3::Z);
                if prev_vlat.abs() > 0.005 && v_lat.abs() > 0.005 && v_lat * prev_vlat < 0.0 {
                    vlat_streak += 1;
                    max_vlat_streak = max_vlat_streak.max(vlat_streak);
                } else {
                    vlat_streak = 0;
                }
                if prev_wroll.abs() > 0.02 && w_roll.abs() > 0.02 && w_roll * prev_wroll < 0.0 {
                    wroll_streak += 1;
                    max_wroll_streak = max_wroll_streak.max(wroll_streak);
                } else {
                    wroll_streak = 0;
                }
                prev_vlat = v_lat;
                prev_wroll = w_roll;
            }
            eprintln!(
                "tilted landing {model:?} +{cargo_kg}kg: max consecutive sign flips v_lat={max_vlat_streak}, w_roll={max_wroll_streak}, final v_lat={prev_vlat:.4}"
            );
            assert!(
                max_vlat_streak <= 2,
                "{model:?} +{cargo_kg}kg exhibited 30 Hz lateral chatter (streak {max_vlat_streak})"
            );
            assert!(
                max_wroll_streak <= 2,
                "{model:?} +{cargo_kg}kg exhibited 30 Hz roll chatter (streak {max_wroll_streak})"
            );
            assert!(prev_vlat.abs() < 0.05);
        }

        // Case B: One-side bump traversal at city speed (right wheels climb 12 cm step).
        {
            let bump = Arc::new(OneWheelBumpRoad {
                height: 0.12,
                z0: 128.0,
                z1: 134.0,
            });
            let (mut p, mut w) = settled_car(bump, model, cargo_kg, DVec3::new(0.0, 0.0, 118.0));
            let h = p.vehicles[0].body;
            w.physics.bodies[h].set_linvel([0.0, 0.0, 10.0].into(), true);

            let mut prev_vlat = 0.0_f64;
            let mut vlat_streak = 0usize;
            let mut max_vlat_streak = 0usize;
            for _ in 0..180 {
                p.fixed_step(
                    &mut w,
                    &StepInput {
                        throttle: 0.15,
                        ..Default::default()
                    },
                );
                let car = &p.vehicles[0];
                let (_, rot) = car.pose(&w);
                let lin = DVec3::from_array(w.physics.bodies[h].linvel().to_array().map(f64::from));
                let v_lat = lin.dot(rot * DVec3::X);
                if prev_vlat.abs() > 0.005 && v_lat.abs() > 0.005 && v_lat * prev_vlat < 0.0 {
                    vlat_streak += 1;
                    max_vlat_streak = max_vlat_streak.max(vlat_streak);
                } else {
                    vlat_streak = 0;
                }
                prev_vlat = v_lat;
            }
            assert!(p.vehicles[0].datum(&w).z > 136.0, "must clear the one-side bump");
            eprintln!(
                "one-wheel bump {model:?} +{cargo_kg}kg: max consecutive v_lat sign flips={max_vlat_streak}"
            );
            assert!(
                max_vlat_streak <= 2,
                "{model:?} +{cargo_kg}kg exhibited 30 Hz lateral chatter on bump (streak {max_vlat_streak})"
            );
        }
    }
}

#[test]
fn high_speed_keyboard_steering_is_calm_and_preserves_analog_range() {
    // Exercise the production steering rack for a 100 ms key press, at the
    // same speed throughout. Also check that a half stick gives half the turn.
    let steer = |speed: f32, input: f64, analog: bool| {
        let (mut p, mut w) = settled_car(Arc::new(FlatRoad), VehicleModel::Sedan, 0, DVec3::new(8.0, 0.0, 120.0));
        let body = p.vehicles[0].body;
        for _ in 0..6 {
            w.physics.bodies[body].set_linvel([0.0, 0.0, speed].into(), true);
            p.fixed_step(&mut w, &StepInput { steer: input, gamepad: analog, analog_steer: analog, ..Default::default() });
        }
        p.vehicles[0].controls.steer
    };
    let [park, slow, city, tap] = [0.0, 12.0, 20.0, 30.0].map(|speed| steer(speed, 1.0, false));
    assert!((park - 1.0).abs() < 1e-6);
    assert!(tap < city && city < slow && slow < park);
    // At 30 m/s the sedan's 8 m/s² steering limit applies by the sixth tick.
    let spec = VehicleConfig::default().spec();
    let expected = (8.0 * spec.wheelbase).atan2(30.0_f64.powi(2)) / spec.max_steer_rad;
    assert!((tap - expected).abs() < 1e-6 && tap <= 0.08);
    let stick = steer(30.0, 1.0, true);
    assert!(stick > tap && stick < 0.08);
    assert!((steer(30.0, 0.5, true) - stick * 0.5).abs() < 1e-6);

    // Full physics test at 30 m/s: sustained keyboard steer stays composed and bounded.
    let (mut p, mut w) = settled_car(
        Arc::new(FlatRoad),
        VehicleModel::Sedan,
        0,
        DVec3::new(8.0, 0.0, 120.0),
    );
    let h = p.vehicles[0].body;
    w.physics.bodies[h].set_linvel([0.0, 0.0, 30.0].into(), true);
    let mut peak_lat_g = 0.0_f64;
    let mut peak_roll_deg = 0.0_f64;
    let mut peak_slip_deg = 0.0_f64;
    for _ in 0..120 {
        let before = w.physics.bodies[h].linvel();
        p.fixed_step(
            &mut w,
            &StepInput {
                throttle: 0.35,
                steer: 1.0,
                analog_steer: false,
                ..Default::default()
            },
        );
        let car = &p.vehicles[0];
        assert_eq!(car.wheels_in_contact(), 4);
        let after = w.physics.bodies[h].linvel();
        let speed_h = f64::from(before.x.hypot(before.z)).max(1.0);
        let side_delta = f64::from(before.z) * f64::from(after.x - before.x)
            - f64::from(before.x) * f64::from(after.z - before.z);
        peak_lat_g = peak_lat_g.max((side_delta / (speed_h * FIXED_STEP_S * GRAVITY_MPS2)).abs());
        let (_, rot) = car.pose(&w);
        peak_roll_deg = peak_roll_deg.max((rot * DVec3::X).y.clamp(-1.0, 1.0).asin().abs().to_degrees());
        let lin = DVec3::from_array(after.to_array().map(f64::from));
        let v_fwd = lin.dot(rot * DVec3::Z).abs().max(1.0);
        let v_lat = lin.dot(rot * DVec3::X).abs();
        peak_slip_deg = peak_slip_deg.max(v_lat.atan2(v_fwd).to_degrees());
    }
    eprintln!(
        "30 m/s full keyboard hold (Sedan): peak lat={peak_lat_g:.3}g, peak roll={peak_roll_deg:.2} deg, peak slip={peak_slip_deg:.2} deg"
    );
    assert!(peak_lat_g > 0.40 && peak_lat_g < 1.05, "peak lat {peak_lat_g:.3}g");
    assert!(peak_roll_deg < 3.8, "peak roll {peak_roll_deg:.2} deg");
    assert!(peak_slip_deg < 15.0, "chassis spun out: slip {peak_slip_deg:.2} deg");

    // The full stick reaches the speed-limited rack immediately.
    let (mut p_an, mut w_an) = settled_car(
        Arc::new(FlatRoad),
        VehicleModel::Sedan,
        0,
        DVec3::new(8.0, 0.0, 120.0),
    );
    let h_an = p_an.vehicles[0].body;
    w_an.physics.bodies[h_an].set_linvel([0.0, 0.0, 30.0].into(), true);
    p_an.fixed_step(
        &mut w_an,
        &StepInput {
            steer: 1.0,
            gamepad: true,
            analog_steer: true,
            ..Default::default()
        },
    );
    assert!((p_an.vehicles[0].controls.steer - stick).abs() < 1e-6);
    // A route follower already requests an exact rack angle.
    w_an.physics.bodies[h_an].set_linvel([0.0, 0.0, 30.0].into(), true);
    p_an.fixed_step(&mut w_an, &StepInput { steer: 1.0, analog_steer: true, ..Default::default() });
    assert_eq!(p_an.vehicles[0].controls.steer, 1.0);
}

#[test]
fn steering_preserving_abs_maintains_turn_authority_under_full_braking() {
    let (mut p, mut w) = settled_car(
        Arc::new(FlatRoad),
        VehicleModel::Sedan,
        0,
        DVec3::new(8.0, 0.0, 120.0),
    );
    let h = p.vehicles[0].body;
    w.physics.bodies[h].set_linvel([0.0, 0.0, 22.0].into(), true);
    let start_x = p.vehicles[0].datum(&w).x;
    for _ in 0..90 {
        p.fixed_step(
            &mut w,
            &StepInput {
                brake: 1.0,
                steer: 0.45,
                analog_steer: true,
                ..Default::default()
            },
        );
    }
    let speed = p.vehicles[0].forward_speed(&w);
    let yaw = p.vehicles[0].yaw(&w);
    let dx = p.vehicles[0].datum(&w).x - start_x;
    eprintln!("ABS brake+steer from 22 m/s: end speed={speed:.2} m/s, yaw={yaw:.3} rad, dx={dx:.2} m");
    assert!(speed < 12.0, "braking under ABS was too weak: {speed:.2} m/s");
    assert!(yaw > 0.25 && dx > 2.5, "lost steering authority under full braking: yaw={yaw:.3}, dx={dx:.2}");
}

#[test]
fn grazing_near_vertical_lip_does_not_kick_the_chassis() {
    let (mut p, mut w) = settled_car(
        Arc::new(GrazingLipRoad),
        VehicleModel::Sedan,
        0,
        DVec3::new(8.0, 0.0, 120.0),
    );
    let h = p.vehicles[0].body;
    w.physics.bodies[h].set_linvel([0.0, 0.0, 10.0].into(), true);
    let mut max_vy = 0.0_f64;
    let mut min_up = 1.0_f64;
    for _ in 0..180 {
        p.fixed_step(
            &mut w,
            &StepInput {
                throttle: 0.15,
                ..Default::default()
            },
        );
        let vy = f64::from(w.physics.bodies[h].linvel().y);
        max_vy = max_vy.max(vy);
        let (_, rot) = p.vehicles[0].pose(&w);
        min_up = min_up.min((rot * DVec3::Y).y);
    }
    eprintln!("grazing 85-deg lip: max upward vy={max_vy:.3} m/s, min up.y={min_up:.4}");
    assert!(max_vy < 1.2, "grazing lip launched car upward: vy={max_vy:.3} m/s");
    assert!(min_up > 0.90, "grazing lip rolled chassis: up.y={min_up:.4}");
}
