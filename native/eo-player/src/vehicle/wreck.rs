//! (`vehicle/all` `crash_drive`, `--crash-drive`; off by default) What a crash takes from a
//! car's driving. It reads the crash record `--car-damage` keeps, so without that nothing
//! happens, and changes nothing until a hit has dented the car.
//!
//! - **Power.** The engine loses power as the face it sits behind is crushed. The scale is the
//!   car class's own: the crush of its NHTSA 56 km/h barrier tests (`data/crush-stiffness.json`;
//!   the lower tenth of the tests, after which no car drives away). `crash_power_crush` holds
//!   the shares of it where power starts to fall and where the car is a wreck.
//! - **Pull.** Bodywork pushed back against a front tyre moves that wheel. With one wheel `d`
//!   further back than the other the axle's line turns by `atan(d / track)`, and the car runs
//!   that way with the wheel held straight: toward the side that was hit. How far the tyre
//!   goes back is the drawn dent's own depth there (`crash_marks::folded_offsets`).

use super::settings::{self, Car};
use super::{Vehicle, VehicleSpec};
use crate::crash_marks::{Dent, crush_class, crush_table, folded_offsets};
use crate::damage::DamageRecord;
use crate::traffic_contact::TrafficModel;

/// What is left of a crashed car's driving.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Crash {
    /// The engine's power left, 1 to 0. At 0 the car is a wreck.
    pub power: f64,
    /// How far the front wheels point off with the steering straight, rad; above 0 to the left.
    pub pull_rad: f64,
}

/// The crash record and the settings `Crash` was worked out from.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(super) struct Read {
    at: Option<(u16, u64)>,
    pub(super) crash: Option<Crash>,
}

/// The crush after which a car of the class is a wreck, m.
pub fn wreck_crush_m(model: TrafficModel) -> f64 {
    let row = &crush_table().classes[crush_class(model)];
    row.max_crush_p10_p90_m.map_or(row.max_crush_m, |p| p[0])
}

impl Crash {
    /// None: the dents leave the driving alone.
    pub fn of(dents: &[Dent], model: TrafficModel, spec: &VehicleSpec) -> Option<Self> {
        let set = spec.settings.as_ref()?;
        let behind = matches!(set.car, Car::MidEngineCoupe | Car::CityBus);
        let into_engine = |d: &&Dent| d.energy_j > 0.0 && d.inward.z.abs() > d.inward.x.abs() && (d.inward.z > 0.0) == behind;
        let crush = dents.iter().filter(into_engine).map(|d| d.depth_m).fold(0.0, f64::max);
        let [from, to] = set.crash_power_crush.map(|share| share * wreck_crush_m(model));
        let power = 1.0 - ((crush - from) / (to - from)).clamp(0.0, 1.0);

        // Each front tyre's leading face, and each dent's own centre: the body's face there.
        let tyre = |side: f64| [(side * spec.track_front / 2.0) as f32, spec.wheel_radius as f32, (spec.front_axle_z + spec.wheel_radius) as f32];
        let rest: Vec<[f32; 3]> = [tyre(1.0), tyre(-1.0)].into_iter().chain(dents.iter().map(|d| d.point.as_vec3().to_array())).collect();
        let moved = folded_offsets(&rest, dents, &set.uneven());
        let pull_rad = f64::from(moved[1][2] - moved[0][2]).atan2(spec.track_front);
        let c = Self { power, pull_rad };
        (c != Self { power: 1.0, pull_rad: 0.0 }).then_some(c)
    }
}

impl Vehicle {
    /// Drive by what the car's crash record says, if it or the settings changed.
    pub(crate) fn follow_crash(&mut self, record: Option<&DamageRecord>, model: TrafficModel) {
        let on = self.spec.settings.is_some_and(|s| s.crash_drive);
        let at = record.filter(|_| on).map(|r| (r.rev, settings::revision()));
        if at != self.crash.at {
            // (a skin of the moment, which has no energy, is no damage)
            let crash = at.and(record).and_then(|r| Crash::of(&r.dents.iter().filter(|d| d.energy_j > 0.0).copied().collect::<Vec<_>>(), model, &self.spec));
            if crash != self.crash.crash {
                eprintln!("crash: {model:?} drives with {crash:?}");
            }
            self.crash = Read { at, crash };
        }
    }

    /// What a crash took from this car, None for nothing.
    pub fn crash(&self) -> Option<Crash> {
        self.crash.crash
    }

    /// A crash took all of its power.
    pub fn wrecked(&self) -> bool {
        self.crash().is_some_and(|c| c.power <= 0.0)
    }
}
