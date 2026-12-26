//! Four contact patches. Positive forward is +z, and every force applied at
//! the road has a moment arm about the actual loaded centre of mass.
use super::{Controls, Vehicle, WheelTelemetry, slip};
use crate::world::{CollisionWorld, layer};
use crate::{WeatherPhysics, tuning};
use rapier3d::control::Wheel;
use rapier3d::prelude::*;

/// Minimum cosine between contact normal and chassis up before Rapier's
/// `1 / cos` slope projection is treated as a grazing lip/kerb face.
const GRAZING_MIN_COS: f32 = 0.60;
/// A torque converter's multiplication at stall (passenger cars: about 1.8 to 2.2).
const STALL_TORQUE: f64 = 1.9;
/// The most a traction-controlled car's tread runs ahead of the road while it is held, m/s.
const STALL_SLIP_MPS: f64 = 4.0;

#[derive(Clone, Copy)]
struct BrakePatch {
    point: Vector,
    ground: Option<RigidBodyHandle>,
    forward: Vector,
    side: Vector,
    grip: [f32; 2],
    drive_impulse: f32,
    brake_limit: f32,
    side_limit: f32,
    effective_mass: [f32; 2],
}

impl BrakePatch {
    fn effective_mass(
        body: &RigidBody,
        ground: Option<&RigidBody>,
        at: Vector,
        direction: Vector,
    ) -> f32 {
        let inverse = |body: &RigidBody| {
            let props = body.mass_properties();
            let arm = (at - body.center_of_mass()).cross(direction);
            direction.dot(props.effective_inv_mass * direction)
                + arm.dot(props.effective_world_inv_inertia * arm)
        };
        let inverse_mass = inverse(body) + ground.map_or(0.0, inverse);
        // A degenerate contact tangent cannot transmit an impulse.
        if inverse_mass > 0.0 { inverse_mass.recip() } else { 0.0 }
    }

    fn solve(
        &self,
        wheel: &mut Wheel,
        bodies: &mut RigidBodySet,
        chassis: RigidBodyHandle,
        gravity: Vector,
    ) {
        let ground_velocity = self
            .ground
            .map_or(Vector::ZERO, |h| bodies[h].velocity_at_point(self.point));
        let relative = bodies[chassis].velocity_at_point(self.point) + gravity - ground_velocity;
        let brake_x = (wheel.forward_impulse - self.drive_impulse
            - relative.dot(self.forward) * self.effective_mass[0])
            .clamp(-self.brake_limit, self.brake_limit);
        let x = self.drive_impulse + brake_x;
        let y = (wheel.side_impulse - relative.dot(self.side) * self.effective_mass[1])
            .clamp(-self.side_limit, self.side_limit);
        let ellipse = (x / self.grip[0]).hypot(y / self.grip[1]).max(1.0);
        let (x, y) = (x / ellipse, y / ellipse);
        let change =
            self.forward * (x - wheel.forward_impulse) + self.side * (y - wheel.side_impulse);
        self.apply_impulse(bodies, chassis, change);
        wheel.forward_impulse = x;
        wheel.side_impulse = y;
    }

    fn apply_impulse(&self, bodies: &mut RigidBodySet, chassis: RigidBodyHandle, change: Vector) {
        bodies[chassis].apply_impulse_at_point(change, self.point, false);
        if let Some(h) = self.ground
            && bodies[h].is_dynamic()
        {
            bodies[h].apply_impulse_at_point(-change, self.point, true);
        }
    }
}

// The tyre impulse acts at the beginning of the tick. Use the mean velocity
// over the semi-implicit substeps to predict the contact patch displacement.
fn mean_gravity_velocity(physics: &PhysicsWorld) -> Vector {
    let steps = physics.integration_parameters.num_solver_iterations as f32;
    physics.gravity * (physics.integration_parameters.dt * (steps + 1.0) / (2.0 * steps))
}

// Water moves with the supporting surface. A sideways skid displaces it,
// whereas compression along the contact normal does not.
fn wet_contact(
    weather: &WeatherPhysics,
    depth: f64,
    relative: Vector,
    normal: Vector,
) -> ((f64, f64), Vector) {
    if depth == 0.0 {
        return (weather.tyre_grip_at_depth(0.0, depth), Vector::ZERO);
    }
    let tangent = relative - normal * relative.dot(normal);
    let speed = f64::from(tangent.length());
    let drag = weather.wheel_puddle_drag_n(speed, depth);
    let force = if drag > 0.0 {
        -tangent * (drag / speed) as f32
    } else {
        Vector::ZERO
    };
    (weather.tyre_grip_at_depth(speed, depth), force)
}

impl Vehicle {
    pub(super) fn road_step(
        &mut self,
        world: &mut CollisionWorld,
        c: Controls,
        weather: &WeatherPhysics,
        speed: f64,
    ) {
        let dt = tuning::FIXED_STEP_S as f32;
        let s = &self.spec;
        let drive = s.settings.as_ref().expect("road vehicle has settings");
        let chassis = &mut world.physics.bodies[self.body];
        // The solver must integrate every commanded impulse, including a held
        // service brake. Letting the chassis go to sleep between those impulses
        // makes the stop depend on the island's pre-checkpoint sleep timer.
        if c.throttle != 0.0 || c.steer != 0.0 || c.brake != 0.0 || !weather.is_dry_calm() {
            chassis.wake_up(true);
        } else if chassis.is_sleeping() {
            return;
        }
        let wind = weather.effective_wind();
        let air = chassis.linvel() - Vector::new(wind[0] as f32, 0.0, wind[1] as f32);
        chassis.apply_impulse(-air * (air.length() * s.aero_factor as f32 * dt), false);
        if drive.downforce_area_m2 != [0.0; 2] {
            // Along the car, so a side wind or a slide does not press it down.
            let rotation = *chassis.rotation();
            let ahead = f64::from(air.dot(rotation * Vector::Z));
            let pressure = 0.5 * drive.air_density * ahead * ahead;
            for (area, z) in drive.downforce_area_m2.into_iter().zip([s.front_axle_z, s.rear_axle_z]) {
                let at = chassis.translation() + rotation * Vector::new(0.0, 0.0, z as f32);
                chassis.apply_impulse_at_point(rotation * Vector::NEG_Y * ((pressure * area) as f32 * dt), at, false);
            }
        }

        // A crash bends the front end (wreck.rs); the lock still limits the wheels.
        // (`drive_feel`) a crash's stop under the mass centre tips the nose down; a real car's
        // suspension and crush take most of that, which this body has not got.
        if drive.drive_feel {
            let right = *chassis.rotation() * Vector::X;
            let spin = chassis.angvel();
            let pitch = spin.dot(right);
            let most = drive.pitch_rate_max as f32;
            if pitch.abs() > most {
                chassis.set_angvel(spin - right * (pitch - pitch.clamp(-most, most)), false);
            }
        }

        let crash = self.crash.crash;
        let rack = (c.steer * s.max_steer_rad + crash.map_or(0.0, |c| c.pull_rad)).clamp(-s.max_steer_rad, s.max_steer_rad);
        for (i, w) in self.controller.wheels_mut().iter_mut().enumerate() {
            // The inside front wheel steers farther than the outside one.
            w.steering = if i < 2 && rack.abs() > 1e-6 {
                let side = if i == 0 { 0.5 } else { -0.5 };
                (s.wheelbase / (s.wheelbase / rack.tan() - side * s.track_front)).atan() as f32
            } else {
                0.0
            };
            w.engine_force = 0.0;
            w.brake = 0.0;
            w.side_friction_stiffness = 0.0;
        }
        let p = &mut world.physics;
        let f = QueryFilter::default()
            .predicate(&crate::world::wheel_supports_contact)
            .groups(InteractionGroups::new(
                layer::VEHICLE,
                layer::WORLD | layer::STREET | layer::BOAT,
                InteractionTestMode::And,
            ))
            .exclude_rigid_body(self.body);
        let queries = p.broad_phase.as_query_pipeline_mut(
            p.narrow_phase.query_dispatcher(),
            &mut p.bodies,
            &mut p.colliders,
            f,
        );
        self.controller.update_vehicle(dt, queries);
        let power = crash.map_or(1.0, |c| c.power);
        let throttle = if c.handbrake || power <= 0.0 { 0.0 } else { c.throttle };
        let driven_slip = self.driven_slip();
        let mut wheel_force = drive.step_force(
            speed + driven_slip,
            s.wheel_radius,
            self.transmission.reverse_selected,
            throttle.abs(),
            &mut self.transmission,
        );
        if throttle < 0.0 {
            let forward = p.bodies[self.body].rotation() * Vector::Z;
            // Leave room for the force needed to back uphill.
            let uphill = f64::from(p.gravity.dot(forward)).max(0.0);
            let [fade, gone] = drive.reverse_speed_mps;
            let taper = ((gone + speed) / (gone - fade)).clamp(0.0, 1.0);
            wheel_force = wheel_force.min(s.mass_kg * (drive.reverse_accel_mps2 + uphill)) * taper;
        }
        let mut force = throttle * wheel_force * power;
        // (`drive_feel`) held at full throttle against something for half a second, the car gives
        // what a stalled torque converter does and lets the driven wheels spin: it shoves or
        // smokes, it never just sits. A launch is past this speed long before.
        let held = drive.drive_feel && throttle.abs() > 0.9 && speed.abs() < 0.5;
        self.stalled = if held { self.stalled.saturating_add(1) } else { 0 };
        let mut tyres = *drive;
        if self.stalled > 30 {
            if drive.automatic {
                force *= STALL_TORQUE;
            }
            tyres.traction_control = false;
            // what is light enough to push, it pushes (breakaway.rs)
            let way = *p.bodies[self.body].rotation() * Vector::Z * throttle.signum() as f32;
            world.breakaway.shove(self.body, way, force.abs().min(0.6 * s.mass_kg * tuning::GRAVITY_MPS2));
        }
        // (`drive_feel`) an automatic in gear with both pedals up creeps, and holds on a gentle slope.
        if drive.drive_feel && drive.automatic && c.throttle == 0.0 && c.brake == 0.0 && !c.handbrake && power > 0.0 {
            let [creep_mps, creep_mps2] = drive.creep;
            let direction = if self.transmission.reverse_selected { -1.0 } else { 1.0 };
            let short = (1.0 - direction * speed / creep_mps.max(0.1)).clamp(0.0, 1.0);
            force += direction * s.mass_kg * creep_mps2 * short * power;
        }
        self.traction_w = force.abs() * speed.abs().max(2.);

        let chassis_mass = p.bodies[self.body].mass();
        let mut grounded = [false; 4];
        let mut grazing = [false; 4];
        let mut loads = [0.0_f32; 4];
        let mut others = [None; 4];
        let mut footing = [[1.0_f64; 2]; 4];

        let [stop_start, stop_spring, stop_damp, stop_share] = drive.bump_stop.map(|v| v as f32);
        // 1. Grazing-slope guard & progressive hydraulic bump stops.
        for (i, w) in self.controller.wheels_mut().iter_mut().enumerate() {
            let hit = *w.raycast_info();
            let Some(collider) = hit.ground_object else {
                continue;
            };
            grounded[i] = true;
            let other = p.colliders[collider].parent();
            others[i] = other;
            if other.is_none() && !p.colliders[collider].collision_groups().memberships.contains(layer::STREET) {
                // (`drive_feel` with the sliding tyre) grass and loose ground feel different.
                footing[i] = if drive.drive_feel && drive.tyre_slip { drive.loose_ground } else { drive.bare_ground };
            }
            let at = hit.contact_point_ws;
            let n = hit.contact_normal_ws;
            let cos_tilt = n.dot(-w.suspension()).max(0.0);
            let applied = w.wheel_suspension_force.min(w.max_suspension_force);

            // Rapier multiplies spring force by `1 / max(cos_tilt, 0.1)` and zeroes
            // damper velocity below 0.1, causing a 10x undamped kick on near-vertical
            // kerb/ramp faces. Smoothly neutralize the excess impulse below GRAZING_MIN_COS.
            if cos_tilt < GRAZING_MIN_COS {
                grazing[i] = true;
                let rapier_inv = 1.0 / cos_tilt.max(0.1);
                let desired_inv = cos_tilt / (GRAZING_MIN_COS * GRAZING_MIN_COS);
                let sane = applied * (desired_inv / rapier_inv);
                if (sane - applied).abs() > 1e-5 {
                    p.bodies[self.body].apply_impulse_at_point(n * ((sane - applied) * dt), at, false);
                }
                w.wheel_suspension_force = sane;
                loads[i] = sane;
                continue;
            }
            loads[i] = applied;

            // Stateless progressive hydraulic bump stop at the end of the travel.
            let true_len = (at - hit.hard_point_ws).length() - w.radius;
            let true_comp = (w.suspension_rest_length - true_len).max(0.0);
            let bump_start = stop_start * w.max_suspension_travel;
            if true_comp > bump_start {
                let bump_span = (w.max_suspension_travel - bump_start).max(1e-3);
                let u = ((true_comp - bump_start) / bump_span).min(1.5);
                let k_wheel = w.suspension_stiffness * chassis_mass;
                let c_comp = w.damping_compression * chassis_mass;
                let f_spring = stop_spring * k_wheel * bump_span * u * u;
                let ground_vel = other.map_or(Vector::ZERO, |h| p.bodies[h].velocity_at_point(at));
                let v_rel_n = (p.bodies[self.body].velocity_at_point(at) - ground_vel).dot(n);
                let v_compress = (-v_rel_n).max(0.0);
                let m_eff_n = BrakePatch::effective_mass(
                    &p.bodies[self.body],
                    other.map(|h| &p.bodies[h]),
                    at,
                    n,
                );
                let max_damp_f =
                    (stop_share * (0.25 * chassis_mass).min(m_eff_n) * v_compress)
                        / dt;
                let f_damp = (stop_damp * c_comp * u.min(1.0) * v_compress).min(max_damp_f);
                let f_bump = (f_spring + f_damp).min(2.5 * w.max_suspension_force);
                if f_bump > 0.0 {
                    p.bodies[self.body].apply_impulse_at_point(n * (f_bump * dt), at, false);
                    loads[i] += f_bump;
                }
            }
        }

        // 2. Stateless front & rear anti-roll bars (zero effect when both axle wheels airborne).
        // More at the front keeps a car planted, and lets the axles twist on steep driveways.
        let [bar_stiffness, bar_damping, bar_front, bar_unload] = drive.anti_roll.map(|v| v as f32);
        let base_k_arb = (s.suspension_stiffness * s.curb_mass_kg) as f32 * bar_stiffness;
        let base_c_arb = (0.5 * (s.suspension_compression + s.suspension_relaxation) * s.curb_mass_kg)
            as f32
            * bar_damping;
        let wheels = self.controller.wheels();
        for (l, r, share) in [(0usize, 1usize, bar_front), (2, 3, 1.0 - bar_front)] {
            let l_ok = grounded[l] && !grazing[l];
            let r_ok = grounded[r] && !grazing[r];
            if !l_ok && !r_ok {
                continue;
            }
            let k_arb = share * base_k_arb;
            let c_arb = share * base_c_arb;
            let wheel_comp = |idx: usize| {
                let w = &wheels[idx];
                (w.suspension_rest_length - w.raycast_info().suspension_length).max(0.0)
            };
            let wheel_vel_n = |idx: usize, bodies: &RigidBodySet| {
                let hit = wheels[idx].raycast_info();
                let at = hit.contact_point_ws;
                let gvel = others[idx].map_or(Vector::ZERO, |h| bodies[h].velocity_at_point(at));
                (bodies[self.body].velocity_at_point(at) - gvel).dot(hit.contact_normal_ws)
            };
            if l_ok && r_ok {
                let comp_diff = wheel_comp(l) - wheel_comp(r);
                let vel_diff = wheel_vel_n(l, &p.bodies) - wheel_vel_n(r, &p.bodies);
                let raw = k_arb * comp_diff - c_arb * vel_diff;
                let f_arb = raw.clamp(
                    -bar_unload * loads[l],
                    bar_unload * loads[r],
                );
                if f_arb.abs() > 1e-4 {
                    let hit_l = wheels[l].raycast_info();
                    let hit_r = wheels[r].raycast_info();
                    p.bodies[self.body].apply_impulse_at_point(
                        hit_l.contact_normal_ws * (f_arb * dt),
                        hit_l.contact_point_ws,
                        false,
                    );
                    p.bodies[self.body].apply_impulse_at_point(
                        hit_r.contact_normal_ws * (-f_arb * dt),
                        hit_r.contact_point_ws,
                        false,
                    );
                    loads[l] += f_arb;
                    loads[r] -= f_arb;
                }
            } else {
                let g = if l_ok { l } else { r };
                let v_n = wheel_vel_n(g, &p.bodies);
                let raw = k_arb * wheel_comp(g) + c_arb * (-v_n).max(0.0);
                let f_single = raw.clamp(0.0, 0.5 * loads[g]);
                if f_single > 1e-4 {
                    let hit = wheels[g].raycast_info();
                    p.bodies[self.body].apply_impulse_at_point(
                        hit.contact_normal_ws * (f_single * dt),
                        hit.contact_point_ws,
                        false,
                    );
                    loads[g] += f_single;
                }
            }
        }

        // 3. Apply equal-and-opposite total vertical spring reactions to dynamic ground bodies.
        for (i, w) in self.controller.wheels().iter().enumerate() {
            if let Some(h) = others[i]
                && loads[i] > 0.0
                && p.bodies[h].is_dynamic()
            {
                let hit = w.raycast_info();
                p.bodies[h].apply_impulse_at_point(
                    -hit.contact_normal_ws * (loads[i] * dt),
                    hit.contact_point_ws,
                    true,
                );
            }
        }

        // 4. Coupled 4-wheel PGS tire solve with true rotational effective mass,
        // smooth progressive slip curve, smooth engine-brake coast ramp, and
        // steering-preserving ABS modulation.
        let gravity_step = mean_gravity_velocity(p);
        let mut patches = [None; 4];
        let mut splash = [Vector::ZERO; 4];
        for (i, w) in self.controller.wheels_mut().iter_mut().enumerate() {
            w.forward_impulse = 0.0;
            w.side_impulse = 0.0;
            w.brake = 0.0;
            let hit = *w.raycast_info();
            let now = &mut self.wheels[i];
            *now = WheelTelemetry {
                on_ground: grounded[i],
                load_n: loads[i].into(),
                steer_rad: w.steering.into(),
                slip_angle_rad: 0.0,
                slip_mps: now.slip_mps,
                spring_m: (w.suspension_rest_length - hit.suspension_length).max(0.0).into(),
            };
            if !grounded[i] || loads[i] <= 0.0 {
                // Nothing holds a wheel in the air: it is back at the road's speed soon after.
                now.slip_mps *= 0.9;
                continue;
            }
            let other = others[i];
            let at = hit.contact_point_ws;
            let n = hit.contact_normal_ws;
            let side = (w.axle() - n * w.axle().dot(n)).normalize_or_zero();
            let forward = n.cross(side).normalize_or_zero();
            let ground_body = other.map(|h| &p.bodies[h]);
            let chassis_body = &p.bodies[self.body];
            let ground_velocity =
                ground_body.map_or(Vector::ZERO, |b| b.velocity_at_point(at));
            let patch_vel = chassis_body.velocity_at_point(at) - ground_velocity;
            let relative = patch_vel + gravity_step;
            let longitudinal = relative.dot(forward);
            let lateral = relative.dot(side);
            let load = loads[i];
            let depth = weather.puddle_depth_at(at.x.into(), at.z.into());
            let ((mu_x, mu_y), drag) = wet_contact(weather, depth, patch_vel, n);
            splash[i] = drag * dt;
            let friction = if drive.tyre_slip {
                s.tyre_friction * slip::load_factor(drive, load.into(), s.rest_load_n(i < 2))
            } else {
                s.tyre_friction
            };
            let [grip, rolling] = footing[i];
            let friction = friction * grip;
            let grip_x = (friction as f32 * load * mu_x as f32 * dt).max(1e-7);
            let grip_y = (friction as f32 * load * mu_y as f32 * dt).max(1e-7);
            let supported_mass = load / tuning::GRAVITY_MPS2 as f32;
            let axle_share = if i < 2 { s.front_torque_share } else { 1.0 - s.front_torque_share };
            let wheel_share = 0.5 * axle_share;
            let mut retarding =
                (drive.rolling_resistance * rolling) as f32 * load + c.brake as f32 * s.service_brake_decel_mps2 as f32 * supported_mass;
            // Smooth engine-braking ramp near zero throttle (avoids step jerk at lift-off).
            let coast = (1.0 - c.throttle.abs() / 0.08).clamp(0.0, 1.0);
            if coast > 0.0 {
                // (`drive_feel`) below its creeping speed an automatic's converter pushes, not brakes.
                let held = if drive.drive_feel && drive.automatic { drive.creep[0] } else { 0.5 };
                let speed_ramp = ((speed.abs() - held) / 3.0).clamp(0.0, 1.0);
                retarding +=
                    (s.engine_brake_force_n * wheel_share * coast * speed_ramp) as f32;
            }
            let mut brake_imp = retarding * dt;
            // Steering-preserving ABS: under simultaneous service braking and steering
            // at speed, hold longitudinal brake demand just shy of peak grip so lateral
            // steering authority survives inside the friction ellipse. Straight-line
            // emergency braking keeps 100% peak grip.
            if c.brake > 0.0 && !c.handbrake && c.steer.abs() > 1e-3 && speed.abs() > 1.5 {
                let steer_frac = (c.steer.abs() as f32).clamp(0.0, 1.0);
                let speed_blend = ((speed.abs() as f32 - 1.5) / 2.5).clamp(0.0, 1.0);
                let abs_cap = grip_x * (1.0 - drive.abs_corner_share as f32 * steer_frac * speed_blend);
                brake_imp = brake_imp.min(abs_cap);
            }
            let mut parking = 0.0;
            if c.handbrake {
                // An electronic parking brake also requests modest front braking
                // while moving. Rear lock still allows a handbrake turn.
                if i >= 2 {
                    // Enough to hold the wheel, and to lock it where a wheel can lock.
                    if drive.tyre_slip { parking = 1.5 * grip_x } else { brake_imp += grip_x }
                } else {
                    brake_imp = brake_imp.max(drive.handbrake_front_share as f32 * grip_x);
                }
            }
            let drive_j = force as f32 * dt * wheel_share as f32;
            let slip_angle = lateral.atan2(longitudinal.abs().max(0.1));
            now.slip_angle_rad = slip_angle.into();
            let mut side_cap = if (c.brake > 0.0 || c.handbrake) && patch_vel.length_squared() < 1.0 {
                grip_y
            } else {
                // The rear's is the higher: calm in a straight line and at speed.
                let cornering_stiffness = drive.cornering_stiffness[i / 2] as f32;
                let mu_eff_y = (friction * mu_y).max(1e-4) as f32;
                grip_y * (cornering_stiffness * slip_angle.abs() / mu_eff_y).tanh()
            };
            let (mut drive_j, mut grip) = (drive_j, [grip_x, grip_y]);
            if drive.tyre_slip {
                let share = if throttle == 0.0 { 0.0 } else { wheel_share };
                let demand = slip::Demand {
                    drive: drive_j,
                    service: brake_imp,
                    parking,
                    grip,
                    side: side_cap * slip::side_share(drive, slip_angle.into()) as f32,
                    speed: [longitudinal, lateral],
                    turning_kg: drive.turning_kg(s.wheel_radius, self.transmission, share) as f32,
                };
                let mut over = now.slip_mps as f32;
                let answer = slip::step(&mut over, &demand, &tyres);
                now.slip_mps = over.into();
                (drive_j, brake_imp, side_cap, grip) = (answer.drive, answer.brake, answer.side, answer.grip);
                // a car with traction control still breaks its wheels loose here, but not away
                if self.stalled > 30 && drive.traction_control {
                    now.slip_mps = now.slip_mps.clamp(-STALL_SLIP_MPS, STALL_SLIP_MPS);
                }
            }
            w.brake = brake_imp;
            patches[i] = Some(BrakePatch {
                point: at,
                ground: other,
                forward,
                side,
                grip,
                drive_impulse: drive_j,
                brake_limit: brake_imp,
                side_limit: side_cap,
                effective_mass: [forward, side]
                    .map(|dir| BrakePatch::effective_mass(chassis_body, ground_body, at, dir)),
            });
        }
        if patches.iter().any(Option::is_some) {
            // Water drag is independent of the tyre friction budget. Sample
            // all four contacts before applying it so wheel order cannot bias yaw.
            for (patch, impulse) in patches.iter().zip(splash) {
                if impulse != Vector::ZERO
                    && let Some(patch) = patch
                {
                    patch.apply_impulse(&mut p.bodies, self.body, impulse);
                }
            }
            let iterations = p.integration_parameters.num_solver_iterations.max(8);
            for _ in 0..iterations {
                for (wheel, patch) in self.controller.wheels_mut().iter_mut().zip(&patches) {
                    if let Some(patch) = patch {
                        patch.solve(wheel, &mut p.bodies, self.body, gravity_step);
                    }
                }
            }
        }
    }

    pub(super) fn hold_brakes(
        &mut self,
        world: &mut CollisionWorld,
        c: Controls,
        weather: &WeatherPhysics,
    ) {
        if c.brake == 0.0 && !c.handbrake {
            return;
        }
        let p = &mut world.physics;
        let chassis = &p.bodies[self.body];
        let gravity_step = mean_gravity_velocity(p);
        let mut patches = [None; 4];
        for (patch, wheel) in patches.iter_mut().zip(self.controller.wheels()) {
            let hit = wheel.raycast_info();
            let Some(collider) = hit.ground_object else {
                continue;
            };
            let ground = p.colliders[collider].parent();
            let body = ground.map(|h| &p.bodies[h]);
            let at = hit.contact_point_ws;
            let relative = chassis.velocity_at_point(at)
                - body.map_or(Vector::ZERO, |b| b.velocity_at_point(at));
            if relative.length_squared() >= 1.0 {
                continue;
            }
            let load = wheel.wheel_suspension_force.min(wheel.max_suspension_force);
            if load <= 0.0 {
                continue;
            }
            let n = hit.contact_normal_ws;
            let side = (wheel.axle() - n * wheel.axle().dot(n)).normalize_or_zero();
            let forward = n.cross(side).normalize_or_zero();
            let (mu_x, mu_y) =
                weather.tyre_grip_scale(at.x.into(), at.z.into(), relative.length().into());
            let grip = self.spec.tyre_friction as f32 * load * p.integration_parameters.dt;
            *patch = Some(BrakePatch {
                point: at,
                ground,
                forward,
                side,
                grip: [
                    (grip * mu_x as f32).max(1e-7),
                    (grip * mu_y as f32).max(1e-7),
                ],
                drive_impulse: 0.0,
                brake_limit: wheel.brake,
                side_limit: f32::INFINITY,
                effective_mass: [forward, side]
                    .map(|dir| BrakePatch::effective_mass(chassis, body, at, dir)),
            });
        }
        if patches.iter().all(Option::is_none) {
            return;
        }
        // A locked wheel resists motion at its contact point. An impulse under
        // one axle also pitches the other, so solve the four patches together.
        for _ in 0..p.integration_parameters.num_solver_iterations {
            for (wheel, patch) in self.controller.wheels_mut().iter_mut().zip(&patches) {
                if let Some(patch) = patch {
                    patch.solve(wheel, &mut p.bodies, self.body, gravity_step);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wet_contact_opposes_motion_in_the_road_plane_only() {
        let weather = WeatherPhysics {
            wetness: 1.0,
            puddle_fill: 1.0,
            ..Default::default()
        };
        let normal = Vector::new(0.0, 0.6, 0.8);
        let film = weather.tyre_grip_at_depth(0.0, 0.0);
        let contact = |v| wet_contact(&weather, 1.0, v, normal);
        assert_eq!(contact(normal * 32.0), (film, Vector::ZERO));
        let (grip, drag) = contact(Vector::X * 20.0 + normal * 5.0);
        assert!(grip.0 < film.0 && grip.1 < film.1);
        assert!((drag + Vector::X * 343.2).length() < 1e-4);
        assert_eq!(contact(Vector::NEG_X * 20.0), (grip, -drag));
        let along = Vector::new(0.0, 0.8, -0.6);
        let (grip_along, drag_along) = contact(along * 20.0);
        assert_eq!(grip_along, grip);
        assert!((drag_along + along * 343.2).length() < 1e-4);
        assert_eq!(
            wet_contact(&weather, 0.0, along * 30.0, normal),
            (film, Vector::ZERO)
        );
    }
}
