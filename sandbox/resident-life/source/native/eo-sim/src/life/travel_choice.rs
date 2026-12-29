//! Compare the current departure's verified routes without changing a claim,
//! spending a route search or advancing a resident's schedule. Estimates are
//! door to door in free flow. Traffic and crossings can change actual times.

pub mod departure;

use crate::bikes::BICYCLE_PROFILE;
use serde::Serialize;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Mode {
    Walk,
    Bike,
    Car,
}

/// Stable affinity for each mode, from zero to one. Equal values are neutral.
/// This is a small convenience preference, never a feasibility override.
#[derive(Clone, Copy, Debug)]
pub struct Preference {
    pub walk: f32,
    pub bike: f32,
    pub car: f32,
}

impl Default for Preference {
    fn default() -> Self {
        Self { walk: 0.5, bike: 0.5, car: 0.5 }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Context {
    pub walk_mps: f64,
    pub energy: f32,
    pub rain: f32,
    /// Seconds to the requested arrival, already adjusted for the day.
    /// Negative means overdue. None means no arrival deadline.
    pub due_in_s: Option<f64>,
    /// An item that cannot be stowed for either vehicle under current rules.
    pub carrying: bool,
    pub preference: Preference,
}

/// Only a complete route checked for this resident, origin and destination
/// can be Verified. A candidate, unfinished search or stale check is a Proposal.
#[derive(Clone, Copy, Debug)]
pub enum Offer<T> {
    Verified(T),
    Proposal(&'static str),
    Rejected(&'static str),
}

#[derive(Clone, Copy, Debug)]
pub struct Bicycle {
    pub ride_m: f64,
    /// Both verified walks between the doors and the bicycle stands.
    pub access_m: f64,
}

#[derive(Clone, Copy, Debug)]
pub struct Car {
    pub drive_m: f64,
    /// LaneRoute::estimated_time_s excluding parking and access walks.
    pub drive_s: f64,
    pub access_m: f64,
}

#[derive(Clone, Copy, Debug)]
pub struct Options {
    /// Full walk to the destination, including any threshold links.
    pub walk: Offer<f64>,
    pub bike: Offer<Bicycle>,
    pub car: Offer<Car>,
}

#[derive(Clone, Copy, Debug, Serialize)]
pub struct Estimate {
    pub distance_m: f64,
    pub walking_s: f64,
    pub moving_vehicle_s: f64,
    pub transfers_s: f64,
    pub eta_s: f64,
    /// The following costs are expressed in equivalent seconds, not elapsed time.
    pub fatigue_s: f64,
    pub rain_s: f64,
    pub preference_s: f64,
    pub lateness_s: f64,
    pub cost_s: f64,
}

#[derive(Clone, Copy, Debug, Serialize)]
pub struct Assessment {
    pub status: &'static str,
    pub reason: &'static str,
    pub estimate: Option<Estimate>,
}

#[derive(Clone, Copy, Debug, Serialize)]
pub struct Decision {
    /// None leaves the original handling of unavailable routes to the caller.
    pub mode: Option<Mode>,
    pub reason: &'static str,
    pub walk: Assessment,
    pub bike: Assessment,
    pub car: Assessment,
}

fn unavailable(status: &'static str, reason: &'static str) -> Assessment {
    Assessment { status, reason, estimate: None }
}

/// Accelerate from rest, cruise if the lane is long enough, then brake to rest.
/// The cycle controller caps approach speed by the remaining 2.5 m/s² stop.
fn ride_time(metres: f64) -> f64 {
    let bike = BICYCLE_PROFILE;
    let ramp = 1.0 / bike.accel_mps2 + 1.0 / 2.5;
    let peak = (2.0 * metres / ramp).sqrt().min(bike.cruise_mps);
    metres / peak + 0.5 * peak * ramp
}

impl Context {
    fn assess<T>(
        self,
        offer: Offer<T>,
        mode: Mode,
        measure: impl FnOnce(T) -> (f64, f64, f64),
    ) -> Assessment {
        let data = match offer {
            Offer::Proposal(reason) => return unavailable("proposal", reason),
            Offer::Rejected(reason) => return unavailable("rejected", reason),
            Offer::Verified(data) => data,
        };
        if self.carrying && mode != Mode::Walk {
            return unavailable("rejected", "no_secure_cargo");
        }
        let affinity = match mode {
            Mode::Walk => self.preference.walk,
            Mode::Bike => self.preference.bike,
            Mode::Car => self.preference.car,
        };
        if !(self.walk_mps > 0.0 && self.walk_mps.is_finite())
            || self.due_in_s.is_some_and(|s| !s.is_finite())
            || [self.energy, self.rain, affinity].iter().any(|v| !(0.0..=1.0).contains(v))
        {
            return unavailable("rejected", "invalid_resident_inputs");
        }
        let (walking_m, vehicle_m, moving_vehicle_s) = measure(data);
        if !walking_m.is_finite() || walking_m < 0.0
            || !vehicle_m.is_finite() || !moving_vehicle_s.is_finite()
            || (mode == Mode::Walk && walking_m == 0.0)
            || (mode != Mode::Walk && (vehicle_m <= 0.0 || moving_vehicle_s <= 0.0))
        {
            return unavailable("rejected", "invalid_route_measurement");
        }
        let walking_s = walking_m / self.walk_mps;
        let transfers_s = match mode {
            Mode::Walk => 0.0,
            Mode::Bike => 2.0 * 1.2, // Mount and dismount.
            // Unlock, enter, pull out, park, exit, lock.
            Mode::Car => 0.7 + 2.4 + 1.8 + 2.2 + 2.4 + 0.6,
        };
        let eta_s = walking_s + moving_vehicle_s + transfers_s;
        // These weights express a resident's tradeoffs. They do not alter
        // movement speeds, spend energy or imply a guaranteed arrival.
        let pedalling_s = if mode == Mode::Bike { moving_vehicle_s } else { 0.0 };
        let fatigue_s = (1.0 - f64::from(self.energy)) * (0.6 * walking_s + 0.35 * pedalling_s);
        let exposed_s = if mode == Mode::Car { walking_s } else { eta_s };
        let rain_s = f64::from(self.rain) * 0.5 * exposed_s;
        let preference_s = 12.0 * (1.0 - f64::from(affinity));
        let lateness_s = self.due_in_s.map_or(0.0, |due| (eta_s - due).max(0.0));
        let cost_s = eta_s + fatigue_s + rain_s + preference_s + 2.0 * lateness_s;
        let distance_m = walking_m + vehicle_m;
        if !cost_s.is_finite() || !distance_m.is_finite() {
            return unavailable("rejected", "invalid_route_measurement");
        }
        Assessment {
            status: "verified",
            reason: "eligible",
            estimate: Some(Estimate {
                distance_m, walking_s, moving_vehicle_s, transfers_s, eta_s, fatigue_s,
                rain_s, preference_s, lateness_s, cost_s,
            }),
        }
    }
}

/// Deterministic, allocation-free comparison. Exact ties favor fewer transfers.
pub fn choose(context: Context, options: Options) -> Decision {
    let mut walk = context.assess(options.walk, Mode::Walk, |m| (m, 0.0, 0.0));
    let mut bike = context.assess(options.bike, Mode::Bike, |b| (b.access_m, b.ride_m, ride_time(b.ride_m)));
    let mut car = context.assess(options.car, Mode::Car, |c| (c.access_m, c.drive_m, c.drive_s));
    let mut mode = None;
    let mut best = f64::INFINITY;
    let mut count = 0;
    for (candidate, assessment) in [(Mode::Walk, walk), (Mode::Bike, bike), (Mode::Car, car)] {
        if let Some(estimate) = assessment.estimate {
            count += 1;
            if estimate.cost_s < best {
                mode = Some(candidate);
                best = estimate.cost_s;
            }
        }
    }
    let reason = match count {
        0 => "no_verified_route",
        1 => "only_verified_route",
        _ => "lowest_adjusted_cost",
    };
    for (candidate, assessment) in [(Mode::Walk, &mut walk), (Mode::Bike, &mut bike), (Mode::Car, &mut car)] {
        if let Some(estimate) = assessment.estimate {
            assessment.reason = if Some(candidate) == mode {
                reason
            } else if estimate.cost_s == best {
                "tie_fewer_transfers"
            } else {
                "higher_adjusted_cost"
            };
        }
    }
    Decision { mode, reason, walk, bike, car }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn resident() -> Context {
        Context {
            walk_mps: 1.5, energy: 1.0, rain: 0.0, carrying: false,
            due_in_s: None, preference: Preference::default(),
        }
    }

    fn routes() -> Options {
        Options {
            walk: Offer::Verified(150.0),
            bike: Offer::Verified(Bicycle { ride_m: 150.0, access_m: 9.0 }),
            car: Offer::Verified(Car { drive_m: 230.0, drive_s: 21.0, access_m: 18.0 }),
        }
    }

    #[test]
    fn compares_complete_routes_including_walks_and_transfers() {
        let decision = choose(resident(), routes());
        assert_eq!(decision.mode, Some(Mode::Bike));
        let bike = decision.bike.estimate.unwrap();
        assert_eq!(bike.walking_s, 6.0);
        assert!(bike.moving_vehicle_s > 150.0 / BICYCLE_PROFILE.cruise_mps);
        assert_eq!(bike.transfers_s, 2.4);
        let car = decision.car.estimate.unwrap();
        assert!((car.eta_s - 43.1).abs() < 1e-9);
        assert_eq!(decision.walk.estimate.unwrap().eta_s, 100.0);
        assert_eq!(decision.car.reason, "higher_adjusted_cost");
        let mut near = routes();
        near.walk = Offer::Verified(12.0);
        assert_eq!(choose(resident(), near).mode, Some(Mode::Walk));
        near.bike = Offer::Rejected("bike_not_here");
        near.walk = Offer::Verified(150.0);
        assert_eq!(choose(resident(), near).mode, Some(Mode::Car));
    }

    #[test]
    fn preference_weather_fatigue_and_deadline_change_cost_not_eta() {
        let dry = choose(resident(), routes());
        let wet = choose(Context { rain: 1.0, ..resident() }, routes());
        assert_eq!(wet.mode, Some(Mode::Car));
        assert_eq!(dry.bike.estimate.unwrap().eta_s, wet.bike.estimate.unwrap().eta_s);
        let tired = choose(Context { energy: 0.0, ..resident() }, routes());
        assert!(tired.walk.estimate.unwrap().fatigue_s > tired.car.estimate.unwrap().fatigue_s);
        let preference = Preference { walk: 0.5, bike: 0.0, car: 1.0 };
        let relaxed = Context { preference, ..resident() };
        assert_eq!(choose(relaxed, routes()).mode, Some(Mode::Car));
        let urgent = Context { due_in_s: Some(39.0), ..relaxed };
        let choice = choose(urgent, routes());
        assert_eq!(choice.mode, Some(Mode::Bike));
        assert!(choice.car.estimate.unwrap().lateness_s > 0.0);
        assert_eq!(choice.bike.estimate.unwrap().lateness_s, 0.0);
    }

    #[test]
    fn only_verified_options_can_win_and_carrying_precludes_vehicle_transfer() {
        let mut options = routes();
        options.car = Offer::Proposal("awaiting_parking_check");
        options.bike = Offer::Rejected("wrong_station");
        let decision = choose(resident(), options);
        assert_eq!(decision.mode, Some(Mode::Walk));
        assert_eq!(decision.car.status, "proposal");
        assert_eq!(decision.bike.reason, "wrong_station");
        options.walk = Offer::Rejected("no_walk_route");
        assert_eq!(choose(resident(), options).mode, None);
        let carrying = Context { carrying: true, ..resident() };
        let loaded = choose(carrying, routes());
        assert_eq!(loaded.mode, Some(Mode::Walk));
        assert_eq!(loaded.bike.reason, "no_secure_cargo");
        assert_eq!(loaded.car.reason, "no_secure_cargo");
    }

    #[test]
    fn malformed_routes_and_nonfinite_inputs_do_not_create_choices() {
        let options = Options {
            walk: Offer::Verified(f64::NAN),
            bike: Offer::Verified(Bicycle { ride_m: -1.0, access_m: 3.0 }),
            car: Offer::Verified(Car { drive_m: 20.0, drive_s: 0.0, access_m: 2.0 }),
        };
        assert_eq!(choose(resident(), options).mode, None);
        assert_eq!(choose(Context { walk_mps: 0.0, ..resident() }, routes()).mode, None);
        assert_eq!(choose(Context { energy: f32::NAN, ..resident() }, routes()).mode, None);
        let overdue = choose(Context { due_in_s: Some(-60.0), ..resident() }, routes());
        assert_eq!(overdue.mode, Some(Mode::Bike));
        assert_eq!(overdue.walk.estimate.unwrap().lateness_s, 160.0);
    }
}
