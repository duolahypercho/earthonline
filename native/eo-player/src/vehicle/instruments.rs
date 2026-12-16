//! Instruments for the private offline vehicle. Updated on the physics clock.
//! Tank capacity, idle consumption, thermal mass and radiator response are game
//! tuning values. Consumption uses delivered tractive work and converter slip.
use super::{Vehicle, VehicleModel};
use crate::{tuning::FIXED_STEP_S, world::CollisionWorld};

#[derive(Debug, Clone, Copy)]
pub struct Instruments {
    pub fuel_l: f64,
    pub coolant_c: f64,
    pub rpm: f64,
}

impl Default for Instruments {
    fn default() -> Self {
        Self {
            fuel_l: Self::CAPACITY_L * 0.68,
            coolant_c: 20.,
            rpm: 0.,
        }
    }
}

impl Instruments {
    pub const CAPACITY_L: f64 = 75.;

    pub(super) fn step(&mut self, rpm: f64, speed: f64, power_w: f64) {
        self.rpm = rpm;
        let running = rpm > 0.;
        let load_kw = power_w.abs() * 0.001;
        // 32 MJ/litre at 26% effective efficiency, plus idle and accessory demand.
        let litres_s = if running {
            (0.8 + 0.00018 * rpm) / 3600. + load_kw / 8320.
        } else {
            0.
        };
        self.fuel_l = (self.fuel_l - litres_s * FIXED_STEP_S).max(0.);
        let heat_kw = if running { 4.0 + 0.57 * load_kw } else { 0. };
        let thermostat = ((self.coolant_c - 85.) / 12.).clamp(0., 1.);
        let cooling_kw =
            (self.coolant_c - 20.) * (0.031 + thermostat * (0.38 + 0.027 * speed.abs()));
        // The closed thermostat isolates the radiator during warm-up.
        // Model the coolant and jacket as 60 kJ/K, with another 25 in the open loop.
        let thermal_mass = 60. + 25. * thermostat;
        self.coolant_c += (heat_kw - cooling_kw) * FIXED_STEP_S / thermal_mass;
    }

    pub fn fractions(&self, speed_mps: f64) -> [f32; 4] {
        [
            speed_mps.abs() / (120. * 0.44704),
            self.rpm / 8000.,
            self.fuel_l / Self::CAPACITY_L,
            // Put normal operating temperature at the centre of the C–H dial.
            if self.coolant_c < 90. { (self.coolant_c - 20.) / 140. }
            else { 0.5 + (self.coolant_c - 90.) / 80. },
        ]
        .map(|f| f.clamp(0., 1.) as f32)
    }
}

impl Vehicle {
    /// Align the raycast tyres to the local workshop body's four measured hubs.
    pub fn fit_workshop_wheels(&mut self, hubs: [[f32; 4]; 4], radius: f32) {
        if self.spec.config.model != VehicleModel::LocalCoupe
            || !(0.15..=0.8).contains(&radius)
            || hubs[0][2] - hubs[2][2] < 1.0
            || hubs
                .iter()
                .any(|p| p[..3].iter().any(|v| !v.is_finite() || v.abs() > 6.))
        {
            return;
        }
        let s = &mut self.spec;
        let old_gap = s.design_gap();
        s.wheel_radius = radius as f64;
        s.front_axle_z = hubs[0][2] as f64;
        s.rear_axle_z = hubs[2][2] as f64;
        s.track_front = (hubs[0][0] - hubs[1][0]).abs() as f64;
        s.track_rear = (hubs[2][0] - hubs[3][0]).abs() as f64;
        s.wheelbase = s.front_axle_z - s.rear_axle_z;
        self.shaper.wheelbase = s.wheelbase;
        for (wheel, hub) in self.controller.wheels_mut().iter_mut().zip(hubs) {
            wheel.radius = radius;
            wheel.chassis_connection_point_cs.x = hub[0];
            wheel.chassis_connection_point_cs.y = s.wheel_connection_height() as f32;
            wheel.chassis_connection_point_cs.z = hub[2];
            wheel.suspension_rest_length += (s.design_gap() - old_gap) as f32;
        }
    }

    pub(crate) fn drive_instruments(&mut self, world: &CollisionWorld) {
        if self.spec.config.model != VehicleModel::LocalCoupe {
            return;
        }
        let v = self.forward_speed(world);
        let Some(engine) = self.spec.powertrain else {
            return;
        };
        if self.is_flooded() {
            self.instruments.step(0., v, 0.);
            return;
        }
        let demand = if self.controls.handbrake {
            0.
        } else {
            self.controls.throttle.abs()
        };
        let rpm = engine
            .engaged_rpm(v, self.spec.wheel_radius, self.transmission)
            .max(780. + 1020. * demand);
        self.instruments.step(rpm, v, self.traction_w);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn workshop_instruments_consume_warm_and_cool_on_fixed_steps() {
        let mut idle = Instruments::default();
        let mut driven = idle;
        for _ in 0..7200 {
            idle.step(780., 0., 0.);
            driven.step(3000., 22., 24000.);
        }
        assert!(driven.fuel_l < idle.fuel_l && idle.fuel_l < Instruments::default().fuel_l);
        assert!(driven.coolant_c > idle.coolant_c && driven.coolant_c > 50.);
        assert_eq!(driven.fractions(-26.8224)[0], 0.5);
        let off = driven;
        for _ in 0..600 {
            driven.step(0., 0., 0.);
        }
        assert_eq!(off.fuel_l, driven.fuel_l);
        assert!(driven.coolant_c < off.coolant_c && driven.rpm == 0.);
    }
}
