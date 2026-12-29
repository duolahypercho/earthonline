//! The playable models, the bodies they are drawn with, and the driveline that turns a car's
//! settings into force at the wheels. The settings are `settings.rs`; their references and
//! the modelling assumptions are in Docs/VEHICLE-PHYSICS.md.
//! Wheel centres and radii are in the shipped vehicle bodies' local coordinates.
use super::VehicleSpec;
use super::settings::{Car, Settings};
use anyhow::{Result, ensure};
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default, Serialize, Deserialize)]
#[repr(u8)]
pub enum VehicleModel {
    /// Wire code 0 in older saves. Uses the same settings as the sedan.
    CatalogueSedan,
    #[default]
    Sedan,
    Hatchback,
    DeliveryVan,
    // Wire code 4 is reserved as invalid in the checkpoint reader.
    EmeraldLuxe = 5,
    MetroSport = 6,
    // Offline only. Deliberately absent from from_code and the network CLI.
    LocalCoupe = 255,
}

impl VehicleModel {
    pub fn from_code(code: u8) -> Option<Self> {
        match code {
            0 => Some(Self::CatalogueSedan),
            1 => Some(Self::Sedan),
            2 => Some(Self::Hatchback),
            3 => Some(Self::DeliveryVan),
            5 => Some(Self::EmeraldLuxe),
            6 => Some(Self::MetroSport),
            _ => None,
        }
    }

    pub fn body(self) -> &'static str {
        match self {
            Self::CatalogueSedan | Self::Sedan => "sedan",
            Self::Hatchback => "compactHatch",
            Self::DeliveryVan => "deliveryVan",
            Self::EmeraldLuxe => "sedanLuxe",
            Self::MetroSport => "compactHatchSport",
            Self::LocalCoupe => "localCoupe",
        }
    }

    pub fn parse(name: &str) -> Result<Self> {
        match name {
            "sedan" => Ok(Self::Sedan),
            "hatchback" => Ok(Self::Hatchback),
            "van" => Ok(Self::DeliveryVan),
            "emerald-luxe" | "sedanLuxe" => Ok(Self::EmeraldLuxe),
            "metro-sport" | "compactHatchSport" => Ok(Self::MetroSport),
            _ => anyhow::bail!("vehicle must be sedan, emerald-luxe, hatchback, metro-sport, or van"),
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct VehicleConfig {
    pub model: VehicleModel,
    pub occupants_kg: u16,
    pub cargo_kg: u16,
}

impl VehicleConfig {
    pub fn validated(self) -> Result<Self> {
        let limit = match self.model {
            VehicleModel::Hatchback | VehicleModel::MetroSport => 400,
            VehicleModel::CatalogueSedan | VehicleModel::Sedan | VehicleModel::EmeraldLuxe => 450,
            VehicleModel::LocalCoupe => 400,
            VehicleModel::DeliveryVan => 1500,
        };
        ensure!(
            u32::from(self.occupants_kg) + u32::from(self.cargo_kg) <= limit,
            "combined occupant and cargo mass exceeds the configured {limit} kg payload"
        );
        Ok(self)
    }

    pub fn spec(self) -> VehicleSpec {
        VehicleSpec::of(self.model.car(), self)
    }
}

impl VehicleModel {
    pub fn car(self) -> Car {
        match self {
            Self::CatalogueSedan | Self::Sedan => Car::Sedan,
            Self::EmeraldLuxe => Car::SedanLuxe,
            Self::Hatchback => Car::Hatchback,
            Self::MetroSport => Car::HatchbackSport,
            Self::DeliveryVan => Car::Van,
            Self::LocalCoupe => Car::WorkshopCoupe,
        }
    }
}

/// Reference dimensions, for a car whose drawn body has not been measured.
pub(super) struct Body {
    /// Length, width, height.
    pub(super) size_m: [f64; 3],
    /// Tyre radius, front and rear axle z, front and rear track.
    pub(super) wheels_m: [f64; 5],
    pub(super) clearance_m: f64,
}

/// The Luxe rig shares the sedan's axle centres, tracks and tyre radius.
const SEDAN: Body = Body { size_m: [4.85, 1.84, 1.45], wheels_m: [0.34, 1.465, -1.355, 1.58, 1.57], clearance_m: 0.205 };
const HATCH: Body = Body { size_m: [4.06, 1.75, 1.48], wheels_m: [0.315, 1.17, -1.39, 1.53, 1.52], clearance_m: 0.18 };
const VAN: Body = Body { size_m: [5.53, 2.06, 2.55], wheels_m: [0.375, 1.765, -1.535, 1.74, 1.72], clearance_m: 0.24 };
/// Axles and tyres measured on the 4.5 m Blender export.
const WORKSHOP_COUPE: Body = Body { size_m: [4.5, 1.86, 1.435], wheels_m: [0.3650, 1.2573, -1.30005, 1.593, 1.6155], clearance_m: 0.17 };

impl Car {
    pub(super) fn body(self) -> &'static Body {
        match self {
            Self::Hatchback | Self::HatchbackSport => &HATCH,
            Self::Van | Self::Pickup | Self::FullSizeSuv | Self::BoxTruck | Self::CityBus => &VAN,
            Self::WorkshopCoupe => &WORKSHOP_COUPE,
            _ => &SEDAN,
        }
    }
}

impl VehicleSpec {
    /// `car` as its settings are now, carrying `config`'s load, on its reference body.
    pub fn of(car: Car, config: VehicleConfig) -> Self {
        Self::from_settings(super::settings::of(car), car.body(), config)
    }

    /// A car of the settings `set` on `body`: an old fleet car's, or a profile's (profiled.rs).
    pub(super) fn from_settings(set: Settings, body: &Body, config: VehicleConfig) -> Self {
        let r = &set;
        let [length, width, height] = body.size_m;
        let [wheel_radius, front_axle_z, rear_axle_z, track_front, track_rear] = body.wheels_m;
        let wheelbase = front_axle_z - rear_axle_z;
        let curb_mass = r.curb_lb * 0.453_592_37;
        let cargo_mass = f64::from(config.cargo_kg);
        let occupants = f64::from(config.occupants_kg);
        let mass_kg = curb_mass + cargo_mass + occupants;
        let curb_z = rear_axle_z + r.front_share * wheelbase;
        // Occupants sit in the cabin. Cargo is centred inside the rear axle.
        let seat_z = 0.20 * wheelbase;
        let cargo_z = 0.85 * rear_axle_z;
        let cargo_y = r.cargo_height_m;
        let seat_y = 0.85;
        let com_y =
            (curb_mass * r.cg_height_m + cargo_mass * cargo_y + occupants * seat_y) / mass_kg;
        let com_offset_z = (curb_mass * curb_z + cargo_mass * cargo_z + occupants * seat_z) / mass_kg;
        // Principal inertias of a uniform sprung envelope, translated to the
        // loaded centre with the parallel-axis theorem (loads on the centreline).
        let pitch0 = curb_mass * (length.powi(2) + height.powi(2)) / 12.0;
        let yaw0 = curb_mass * (length.powi(2) + width.powi(2)) / 12.0;
        let roll0 = curb_mass * (width.powi(2) + height.powi(2)) / 12.0;
        let mut dy2 = 0.0;
        let mut dz2 = 0.0;
        for (m, y, z) in [
            (curb_mass, r.cg_height_m, curb_z),
            (occupants, seat_y, seat_z),
            (cargo_mass, cargo_y, cargo_z),
        ] {
            dy2 += m * (y - com_y).powi(2);
            dz2 += m * (z - com_offset_z).powi(2);
        }
        let [pitch, yaw, roll] = r.inertia_scale;
        Self {
            config, settings: set, mass_follows_body: false,
            length, width, height, wheelbase, wheel_radius, front_axle_z, rear_axle_z, track_front, track_rear,
            sill_y: body.clearance_m,
            mass_kg, curb_mass_kg: curb_mass, curb_front_share: r.front_share, front_torque_share: r.front_torque_share,
            com_offset_y: com_y - height / 2.0, com_offset_z,
            pitch_inertia: pitch0 * pitch + dy2 + dz2,
            yaw_inertia: yaw0 * yaw + dz2,
            roll_inertia: roll0 * roll + dy2,
            rolling_resistance_n: r.rolling_resistance * mass_kg * crate::tuning::GRAVITY_MPS2,
            aero_factor: 0.5 * r.air_density * r.drag_area_m2,
            engine_brake_force_n: r.engine_brake_mps2 * curb_mass,
            engine_power_w: r.power_hp * 745.699872,
            tyre_friction: r.tyre_grip,
            suspension_stiffness: r.spring,
            suspension_compression: r.damping[0],
            suspension_relaxation: r.damping[1],
            max_suspension_travel: r.travel_m,
            max_suspension_force: 4.5 * curb_mass * crate::tuning::GRAVITY_MPS2 / 4.0,
            service_brake_decel_mps2: r.brake_mps2,
            max_steer_rad: full_lock(r, wheelbase, track_front),
        }
    }

    /// The same car on the same drawn body, by its settings as they are now.
    pub(super) fn retuned(&self) -> Self {
        let set = &self.settings;
        let mut s = match set.profile.map(|name| super::profiled::spec(name, self.config)) {
            // a profile that has gone or no longer reads: the car stays as it is
            Some(Err(_)) => return *self,
            Some(Ok(s)) => s,
            None => Self::of(set.car, self.config),
        };
        s.take_body(self);
        s
    }

    /// Take `fitted`'s dimensions, which are its drawn body's, and move the mass with them.
    pub(crate) fn take_body(&mut self, fitted: &Self) {
        self.com_offset_y *= fitted.height / self.height;
        self.length = fitted.length;
        self.width = fitted.width;
        self.height = fitted.height;
        self.sill_y = fitted.sill_y;
        self.wheelbase = fitted.wheelbase;
        self.track_front = fitted.track_front;
        self.track_rear = fitted.track_rear;
        self.wheel_radius = fitted.wheel_radius;
        self.front_axle_z = fitted.front_axle_z;
        self.rear_axle_z = fitted.rear_axle_z;
        self.mass_follows_body = fitted.mass_follows_body;
        // Keep the published turning circle when the drawn axles differ from the reference.
        self.max_steer_rad = full_lock(&self.settings, self.wheelbase, self.track_front);
        if self.mass_follows_body {
            // The longitudinal centre belongs between the drawn axles, even when
            // their midpoint differs from the drivetrain reference's midpoint.
            self.com_offset_z = self.rear_axle_z + self.wheelbase * self.curb_front_share;
            let (mass, length, width, height) = (self.mass_kg, self.length, self.width, self.height);
            let [pitch, yaw, roll] = self.settings.inertia_scale;
            self.pitch_inertia = mass * (length * length + height * height) / 12.0 * pitch;
            self.yaw_inertia = mass * (length * length + width * width) / 12.0 * yaw;
            self.roll_inertia = mass * (width * width + height * height) / 12.0 * roll;
        }
    }
}

/// The road wheels' angle that turns the car's curb-to-curb circle. The circle follows the outer
/// front tyre: remove its section width and use the Ackermann radius at the rear axle centre.
/// An edit may ask for a circle the wheelbase cannot turn in: 60 degrees is the most.
fn full_lock(set: &Settings, wheelbase: f64, track_front: f64) -> f64 {
    let outer_radius = (set.turning_circle_ft * 0.3048 - set.front_tyre_width_m) / 2.0;
    let rear_radius = (outer_radius.powi(2) - wheelbase.powi(2)).max(0.0).sqrt() - track_front / 2.0;
    if rear_radius <= 0.0 { return 60_f64.to_radians(); }
    // System atan2 differs by a bit between ARM and x86. The rack angle
    // is part of the deterministic driving preset. Euler's arctangent
    // series, on the smaller ratio, has successive factors below 1/2.
    // After 60 terms the remainder is below 2^-59 of the leading term.
    let t = wheelbase.min(rear_radius) / wheelbase.max(rear_radius);
    let k = t * t / (1.0 + t * t);
    let series = (1..60).rev().fold(1.0, |sum, i| {
        1.0 + (f64::from(2 * i) / f64::from(2 * i + 1)) * k * sum
    });
    let angle = (t / (1.0 + t * t)) * series;
    let lock = if wheelbase > rear_radius { std::f64::consts::FRAC_PI_2 - angle } else { angle };
    lock.min(60_f64.to_radians())
}

#[cfg(test)]
#[test]
fn full_lock_matches_the_turning_circle_through_the_rack_range() {
    let mut set = super::settings::of(Car::Sedan);
    for i in 100..=1200 {
        set.turning_circle_ft = f64::from(i) / 10.0;
        let radius = (set.turning_circle_ft * 0.3048 - set.front_tyre_width_m) * 0.5;
        let rear = (radius * radius - 2.82_f64.powi(2)).max(0.0).sqrt() - 0.79;
        let reference = 2.82_f64.atan2(rear).min(60_f64.to_radians());
        assert!((full_lock(&set, 2.82, 1.58) - reference).abs() <= 4.0 * f64::EPSILON);
    }
}

/// The engine, the gearbox and the final drive.
impl Settings {
    /// Full-demand wheel force at this speed. Engine speed follows wheel speed
    /// and gear ratio above the launch RPM.
    pub fn wheel_force(&self, speed: f64, radius: f64, reverse: bool) -> f64 {
        let rpm = self.axle_rpm(speed, radius);
        let gear = self.select_gear(rpm, 0, self.rated_rpm, self.rated_rpm * self.downshift_share[0]);
        self.force_in_gear(rpm, radius, gear, reverse) * self.governor(speed, reverse)
    }

    /// The share of the engine's pull the speed limiter leaves: it falls to none over the last
    /// mile an hour before `governed_mph`.
    fn governor(&self, speed: f64, reverse: bool) -> f64 {
        if reverse || self.governed_mph <= 0.0 { 1.0 } else { (self.governed_mph - speed.abs() / 0.44704).clamp(0.0, 1.0) }
    }

    /// The engine's speed with the clutch or converter locked.
    pub(super) fn engaged_rpm(&self, speed: f64, radius: f64, transmission: Transmission) -> f64 {
        self.axle_rpm(speed, radius) * self.ratio(transmission)
    }

    fn ratio(&self, transmission: Transmission) -> f64 {
        if transmission.reverse_selected { self.reverse_gear } else {
            self.gears[usize::from(transmission.gear).min(self.gears.len()-1)]
        }
    }

    /// What one wheel turns with, as a mass moving with its tread, kg. `drive_share`: its
    /// share of the engine's torque, 0 while nothing drives it.
    pub(super) fn turning_kg(&self, radius: f64, transmission: Transmission, drive_share: f64) -> f64 {
        let engine = if transmission.shift_left > 0 { 0.0 } else { self.engine_inertia_kgm2 * (self.ratio(transmission) * self.final_drive).powi(2) };
        (self.wheel_inertia_kgm2 + engine * drive_share) / (radius * radius)
    }

    fn axle_rpm(&self, speed: f64, radius: f64) -> f64 {
        speed.abs() / radius * (60.0 / std::f64::consts::TAU) * self.final_drive
    }

    fn select_gear(&self, rpm: f64, current: u8, upshift_rpm: f64, downshift_rpm: f64) -> usize {
        let i = usize::from(current).min(self.gears.len() - 1);
        if rpm * self.gears[i] < upshift_rpm
            && (i == 0 || rpm * self.gears[i - 1] >= downshift_rpm)
        {
            return i;
        }
        self.gears
            .iter()
            .position(|g| rpm * g < upshift_rpm)
            .unwrap_or(self.gears.len() - 1)
    }

    pub(super) fn step_force(
        &self,
        speed: f64,
        radius: f64,
        reverse: bool,
        throttle: f64,
        state: &mut Transmission,
    ) -> f64 {
        let rpm = self.axle_rpm(speed, radius);
        // Finish engaging the destination gear before considering another shift.
        if !reverse && state.shift_left == 0 {
            // A keyboard lift is a coast command. Keep the full-throttle
            // upshift threshold so tapping the accelerator cannot hunt gears.
            let (up, down) = (self.upshift_share, self.downshift_share);
            let (upshift_rpm, downshift_ratio) = if self.automatic && throttle > 0.0 {
                (self.rated_rpm * (up[0] + up[1] * throttle), down[0] + down[1] * throttle)
            } else {
                (self.rated_rpm, down[0])
            };
            let gear = self.select_gear(rpm, state.gear, upshift_rpm, upshift_rpm * downshift_ratio) as u8;
            if gear != state.gear {
                state.gear = gear;
                state.shift_left = self.shift_ticks;
            }
        }
        let gear = usize::from(state.gear).min(self.gears.len() - 1);
        let engagement = if state.shift_left == 0 {
            1.0
        } else {
            state.shift_left = state.shift_left.min(self.shift_ticks) - 1;
            let progress = 1.0 - f64::from(state.shift_left) / f64::from(self.shift_ticks);
            if self.automatic || reverse || gear == 0 {
                progress * progress * (3.0 - 2.0 * progress)
            } else {
                ((progress - 0.65) / 0.35).clamp(0.0, 1.0)
            }
        };
        engagement * self.force_in_gear(rpm, radius, gear, reverse) * self.governor(speed, reverse)
    }

    /// Full-throttle torque at the crank, N m: the car's curve where it has one, else
    /// straight lines through the published torque and power points.
    pub fn torque_nm(&self, rpm: f64) -> f64 {
        let peak = self.torque_lb_ft * 1.35581795;
        let limiter = (1.0 - (rpm - self.rated_rpm).max(0.0) / self.limiter_rpm).max(0.0);
        if self.torque_curve.len() > 1 {
            return peak * self.torque_curve.at(rpm) * limiter;
        }
        let rated = self.power_hp * 745.699872 / (self.rated_rpm * std::f64::consts::TAU / 60.0);
        if rpm < self.torque_rpm {
            peak * (self.low_torque_share[0] + self.low_torque_share[1] * rpm / self.torque_rpm)
        } else {
            let t = ((rpm - self.torque_rpm) / (self.rated_rpm - self.torque_rpm)).min(1.0);
            (peak + t * (rated - peak)) * limiter
        }
    }

    fn force_in_gear(&self, axle_rpm: f64, radius: f64, gear: usize, reverse: bool) -> f64 {
        let gear = if reverse {
            self.reverse_gear
        } else {
            self.gears[gear]
        };
        let torque = self.torque_nm((axle_rpm * gear).max(self.launch_rpm));
        torque * gear * self.final_drive * self.driveline_efficiency / radius
    }
}

/// Selected range, zero-based forward gear and remaining shift time at 60 Hz.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Transmission {
    /// An automatic stays out of gear on entry until the driver touches a pedal or selects a range.
    pub engaged: bool,
    pub reverse_selected: bool,
    pub gear: u8,
    pub shift_left: u8,
}
