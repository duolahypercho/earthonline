//! Acceleration, braking, planted turns and the collision response. The
//! private integrator lives only until the caller has its updated motion.
use super::abi::*;

/// `LOCOMOTION_MOMENTUM`.
pub mod c {
    pub const ACCEL_MPS2: f64 = 11.0;
    pub const BRAKE_MPS2: f64 = 20.0;
    pub const TURN_MPS2: f64 = 24.0;
    pub const PIVOT_SPEED_MPS: f64 = 0.35;
    pub const REVERSE_RAD: f64 = 2.4;
    pub const REVERSE_BRAKE_MPS2: f64 = 26.0;
    pub const COMBAT_ACCEL_MPS2: f64 = 18.0;
    pub const COMBAT_BRAKE_MPS2: f64 = 26.0;
    pub const COMBAT_TURN_MPS2: f64 = 30.0;
    pub const TELEPORT_M: f64 = 0.75;
}

#[derive(Default)]
struct Integrator {
    vx: f64,
    vz: f64,
    ax: f64,
    az: f64,
    last: Option<(f64, f64)>,
    /// A planted reversal's new heading (the facing turns onto it while braking).
    plant_yaw: Option<f64>,
}

pub fn motion(input: &MotionInput) -> MotionOutput {
    let state = input.motion;
    let mut body = Integrator {
        vx: state.velocity[0],
        vz: state.velocity[1],
        ax: state.acceleration[0],
        az: state.acceleration[1],
        last: state.has_last.then_some((state.last[0], state.last[1])),
        plant_yaw: state.has_plant.then_some(state.plant_yaw),
    };
    let [x, z] = input.position;
    let [dx, dz] = input.desired_or_moved;
    let displacement = if input.settle {
        body.settle(dx, dz, input.dt, x, z);
        [0.0; 2]
    } else {
        let (dx, dz) = body.step(dx, dz, input.dt, input.combat, x, z);
        [dx, dz]
    };
    MotionOutput {
        motion: Motion {
            velocity: [body.vx, body.vz],
            acceleration: [body.ax, body.az],
            last: body.last.map_or([0.0; 2], |(x, z)| [x, z]),
            plant_yaw: body.plant_yaw.unwrap_or_default(),
            has_last: body.last.is_some(),
            has_plant: body.plant_yaw.is_some(),
        },
        displacement,
    }
}

fn approach(current: f64, target: f64, max_step: f64) -> f64 {
    let diff = target - current;
    if diff.abs() <= max_step {
        return target;
    }
    current + diff.signum() * max_step
}

impl Integrator {
    fn reset(&mut self) {
        *self = Integrator::default();
    }

    /// One step toward `desired` (m/s, world xz); returns the displacement to
    /// request from the character controller.
    fn step(&mut self, desired_x: f64, desired_z: f64, dt: f64, combat: bool, x: f64, z: f64) -> (f64, f64) {
        if let Some((lx, lz)) = self.last {
            if (x - lx).hypot(z - lz) > c::TELEPORT_M {
                self.reset();
            }
        }
        if dt <= 0.0 {
            return (0.0, 0.0);
        }
        let accel = if combat { c::COMBAT_ACCEL_MPS2 } else { c::ACCEL_MPS2 };
        let brake = if combat { c::COMBAT_BRAKE_MPS2 } else { c::BRAKE_MPS2 };
        let turn = if combat { c::COMBAT_TURN_MPS2 } else { c::TURN_MPS2 };
        let (vx0, vz0) = (self.vx, self.vz);
        let speed = vx0.hypot(vz0);
        let want = desired_x.hypot(desired_z);
        let mut heading = if speed > 1e-4 { vx0.atan2(vz0) } else { desired_x.atan2(desired_z) };
        let next_speed;
        self.plant_yaw = None;
        if speed < c::PIVOT_SPEED_MPS {
            if want > 0.0 {
                heading = desired_x.atan2(desired_z);
            }
            next_speed = approach(speed, want, if want > speed { accel } else { brake } * dt);
        } else {
            let want_heading = if want > 0.0 { desired_x.atan2(desired_z) } else { heading };
            let error = (want_heading - heading).sin().atan2((want_heading - heading).cos());
            if want > 0.0 && error.abs() > c::REVERSE_RAD {
                next_speed = approach(speed, 0.0, if combat { brake } else { brake.max(c::REVERSE_BRAKE_MPS2) } * dt);
                if !combat {
                    self.plant_yaw = Some(want_heading);
                }
            } else {
                let omega = turn / speed.max(1.0);
                heading += error.signum() * error.abs().min(omega * dt);
                next_speed = approach(speed, want, if want > speed { accel } else { brake } * dt);
            }
        }
        let mut vx = heading.sin() * next_speed;
        let mut vz = heading.cos() * next_speed;
        if vx.hypot(vz) < 1e-3 && desired_x.hypot(desired_z) < 1e-6 {
            vx = 0.0;
            vz = 0.0;
        }
        self.ax = (vx - vx0) / dt;
        self.az = (vz - vz0) / dt;
        self.vx = vx;
        self.vz = vz;
        (vx * dt, vz * dt)
    }

    /// Feed back what the controller achieved: a wall that stopped the body
    /// also stops the momentum (slides along it survive).
    fn settle(&mut self, moved_x: f64, moved_z: f64, dt: f64, x: f64, z: f64) {
        if dt > 0.0 {
            let (ax, az) = (moved_x / dt, moved_z / dt);
            let achieved = ax.hypot(az);
            let commanded = self.vx.hypot(self.vz);
            let (rx, rz) = (self.vx, self.vz);
            let reference = rx.hypot(rz);
            if commanded > 1e-4 && reference > 1e-4 && achieved < reference - 0.05 {
                let scale = ((ax * rx + az * rz) / (reference * reference)).max(0.0);
                self.vx *= scale.min(1.0);
                self.vz *= scale.min(1.0);
            }
        }
        self.last = Some((x, z));
    }
}
