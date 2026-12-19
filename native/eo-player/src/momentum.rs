//! On-foot momentum: port of `stepLocomotionMomentum` / `settleLocomotionMomentum`
//! (src/player/locomotion-momentum.js), and the nine-way stick resolver and
//! facing solve of src/player/nine-way-locomotion.js. Pure, f64, step for step
//! the JS arithmetic (compared with node-run traces in tests/js_oracle.rs).

pub mod abi;
#[cfg(not(eo_resident_host))]
mod physics;

#[cfg(eo_resident_host)]
use abi::MotionOutput;
use abi::{Motion, MotionInput};
#[cfg(not(eo_resident_host))]
use physics::motion;

pub mod c {
    #[cfg(not(eo_resident_host))]
    pub use super::physics::c::*;
    pub const PLANT_TURN_RAD_PER_S: f64 = 14.0;
}

#[cfg(eo_resident_host)]
thread_local! {
    static INTEGRATOR: std::cell::Cell<Option<fn(&MotionInput) -> MotionOutput>> =
        const { std::cell::Cell::new(None) };
}

/// Register the host's permanent dispatcher on the play thread. No player
/// retains a pointer into a library that might be unloaded between frames.
#[cfg(eo_resident_host)]
pub fn install_integrator(f: fn(&MotionInput) -> MotionOutput) {
    INTEGRATOR.set(Some(f));
}

#[cfg(eo_resident_host)]
fn motion(input: &MotionInput) -> MotionOutput {
    let integrate = INTEGRATOR.get().expect("resident motion must start on the play thread");
    integrate(input)
}

#[derive(Clone, Debug, Default)]
pub struct Momentum {
    pub vx: f64,
    pub vz: f64,
    pub ax: f64,
    pub az: f64,
    pub last: Option<(f64, f64)>,
    /// A planted reversal's new heading (the facing turns onto it while braking).
    pub plant_yaw: Option<f64>,
}

impl Momentum {
    pub fn reset(&mut self) {
        *self = Momentum::default();
    }

    fn integrate(&mut self, delta: [f64; 2], dt: f64, combat: bool, position: [f64; 2], settle: bool) -> [f64; 2] {
        let result = motion(&MotionInput {
            motion: Motion {
                velocity: [self.vx, self.vz],
                acceleration: [self.ax, self.az],
                last: self.last.map_or([0.0; 2], |(x, z)| [x, z]),
                plant_yaw: self.plant_yaw.unwrap_or_default(),
                has_last: self.last.is_some(),
                has_plant: self.plant_yaw.is_some(),
            },
            desired_or_moved: delta,
            position,
            dt,
            combat,
            settle,
        });
        let state = result.motion;
        [self.vx, self.vz] = state.velocity;
        [self.ax, self.az] = state.acceleration;
        self.last = state.has_last.then_some((state.last[0], state.last[1]));
        self.plant_yaw = state.has_plant.then_some(state.plant_yaw);
        result.displacement
    }

    /// One step toward `desired` (m/s, world xz). Returns the displacement to
    /// request from the character controller.
    pub fn step(&mut self, desired_x: f64, desired_z: f64, dt: f64, combat: bool, x: f64, z: f64) -> (f64, f64) {
        let [dx, dz] = self.integrate([desired_x, desired_z], dt, combat, [x, z], false);
        (dx, dz)
    }

    /// Feed the displacement achieved by the collision controller back into momentum.
    pub fn settle(&mut self, moved_x: f64, moved_z: f64, dt: f64, x: f64, z: f64) {
        self.integrate([moved_x, moved_z], dt, false, [x, z], true);
    }
}

/// `resolveNineWayLocomotion`: the stick in world space for a camera yaw.
/// Returns (x, z); (0, 0) at idle.
pub fn nine_way(forward: bool, backward: bool, left: bool, right: bool, camera_yaw: f64) -> (f64, f64) {
    let forward_axis = forward as i32 as f64 - backward as i32 as f64;
    let strafe_axis = right as i32 as f64 - left as i32 as f64;
    if forward_axis == 0.0 && strafe_axis == 0.0 {
        return (0.0, 0.0);
    }
    let diagonal = forward_axis != 0.0 && strafe_axis != 0.0;
    let k = if diagonal { std::f64::consts::FRAC_1_SQRT_2 } else { 1.0 };
    let (f, s) = (forward_axis * k, strafe_axis * k);
    (camera_yaw.sin() * f - camera_yaw.cos() * s, camera_yaw.cos() * f + camera_yaw.sin() * s)
}

/// Analog stick (x right, y forward, magnitude <= 1) in world space.
pub fn stick_world(x: f64, y: f64, camera_yaw: f64) -> (f64, f64) {
    (camera_yaw.sin() * y - camera_yaw.cos() * x, camera_yaw.cos() * y + camera_yaw.sin() * x)
}

/// `dampLocomotionYaw`.
pub fn damp_yaw(current: f64, target: f64, dt: f64, responsiveness: f64) -> f64 {
    let d = (target - current).sin().atan2((target - current).cos());
    current + d * (1.0 - (-responsiveness.max(0.0) * dt.max(0.0)).exp())
}

/// `resolvePlayerFacingYaw` with `idleFollowsCamera: false` (as main.js calls it).
pub fn facing_yaw(current: f64, camera: f64, travel: Option<f64>, aiming: bool, dt: f64, max_rate: f64) -> f64 {
    let target = if aiming {
        camera
    } else if let Some(t) = travel {
        t
    } else {
        current
    };
    let next = damp_yaw(current, target, dt, if aiming { 18.0 } else { 12.0 });
    if max_rate.is_finite() {
        let max = max_rate * dt.max(0.0);
        let d = (next - current).sin().atan2((next - current).cos());
        if d.abs() > max {
            return current + d.signum() * max;
        }
    }
    next
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(not(eo_resident_host))]
    #[test]
    fn braking_plants_the_turn_and_a_wall_stops_the_body() {
        let mut body = Momentum::default();
        let (dx, dz) = body.step(0.0, 4.0, 0.1, false, 0.0, 0.0);
        assert_eq!((dx, dz), (0.0, 1.1 * 0.1));
        body.settle(dx, dz, 0.1, dx, dz);
        assert_eq!(body.last, Some((dx, dz)));
        let (_, next) = body.step(0.0, -4.0, 0.01, false, dx, dz);
        assert!(next > 0.0 && next < 1.1 * 0.01);
        assert_eq!(body.plant_yaw, Some(std::f64::consts::PI));
        body.settle(0.0, 0.0, 0.01, dx, dz);
        assert_eq!((body.vx, body.vz), (0.0, 0.0));
        assert_eq!(body.plant_yaw, Some(std::f64::consts::PI));
        // A teleport clears even a planted turn before the next positive dt.
        body.step(0.0, 0.0, 0.0, false, 10.0, dz);
        assert_eq!(body.last, None);
        assert_eq!(body.plant_yaw, None);
        assert_eq!((body.ax, body.az), (0.0, 0.0));
    }

    #[cfg(eo_resident_host)]
    #[test]
    fn both_motion_phases_see_the_current_player_state() {
        install_integrator(|input| {
            assert!(!input.settle && input.combat);
            assert_eq!(input.desired_or_moved, [0.0, 4.0]);
            assert_eq!(input.position, [1.0, 2.0]);
            assert_eq!(input.motion.velocity, [0.0, 3.0]);
            assert!(input.motion.has_last && input.motion.has_plant);
            assert_eq!(input.motion.last, [1.0, 1.95]);
            assert_eq!(input.motion.plant_yaw, 0.0);
            MotionOutput {
                motion: Motion {
                    velocity: [0.0, 3.2],
                    acceleration: [0.0, 12.0],
                    has_plant: false,
                    ..input.motion
                },
                displacement: [0.0, 3.2 * input.dt],
            }
        });
        let mut body = Momentum {
            vz: 3.0,
            last: Some((1.0, 1.95)),
            plant_yaw: Some(0.0),
            ..Default::default()
        };
        let dt = 1.0 / 60.0;
        let delta = body.step(0.0, 4.0, dt, true, 1.0, 2.0);
        assert_eq!(delta, (0.0, 3.2 * dt));
        assert_eq!(body.plant_yaw, None);
        install_integrator(|input| {
            assert!(input.settle);
            assert_eq!(input.desired_or_moved, [0.0, 0.0]);
            assert_eq!(input.motion.velocity, [0.0, 3.2]);
            assert_eq!(input.motion.acceleration, [0.0, 12.0]);
            assert!(!input.motion.has_plant);
            MotionOutput::default()
        });
        body.settle(0.0, 0.0, dt, 1.0, 2.0);
        assert_eq!((body.vx, body.vz, body.last), (0.0, 0.0, None));
    }
}
