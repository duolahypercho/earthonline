//! Tyres past their grip (`vehicle/all` `tyre_slip`, `--car-tyre-slip`): a heavily loaded tyre
//! grips less for its load, a sliding one less than a rolling one, a hard brake can lock a
//! wheel and power can spin one. A car with antilock brakes and traction control keeps the
//! wheels at their peak instead, which is all the model does with this off.
//!
//! The one thing a wheel remembers is its slip: how much faster than the road its tread moves.
//! At zero it rolls, and the solve in `tires.rs` is the same as with this off.
use super::settings::Settings;

/// One wheel for one step. The impulses are in N s, at the road.
#[derive(Clone, Copy)]
pub(super) struct Demand {
    /// Forward from the engine.
    pub drive: f32,
    /// Against the wheel's turning, from the brake pedal, and from the parking brake.
    pub service: f32,
    pub parking: f32,
    /// What the tyre can hold at its peak, forward and sideways.
    pub grip: [f32; 2],
    /// The side force its slip angle builds while it rolls.
    pub side: f32,
    /// The car's speed over the road at this wheel, along and across it, m/s.
    pub speed: [f32; 2],
    /// What turns with the wheel, as a mass moving with its tread, kg.
    pub turning_kg: f32,
}

/// What the tyre solve may use.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Answer {
    pub drive: f32,
    pub brake: f32,
    pub side: f32,
    pub grip: [f32; 2],
}

/// Grip for the load, over what it is at `rest`, the wheel's load standing.
pub(super) fn load_factor(s: &Settings, load: f64, rest: f64) -> f64 {
    (1.0 - s.load_sensitivity * (load / rest.max(1.0) - 1.0)).clamp(0.5, 1.2)
}

/// Side grip left past the slip angle where it peaks.
pub(super) fn side_share(s: &Settings, slip_angle: f64) -> f64 {
    let [peak, gone] = s.slide_angle_deg.map(f64::to_radians);
    let t = ((slip_angle.abs() - peak) / (gone - peak)).clamp(0.0, 1.0);
    1.0 - (1.0 - s.slide_grip_share) * t * t * (3.0 - 2.0 * t)
}

/// The road impulse that slows a spinning wheel is only the longitudinal
/// component of sliding friction. Solve for the tread speed at the end of
/// the step so that the wheel and the chassis exchange the same impulse.
fn sliding_speed(free: f32, across: f32, loss: f32) -> f32 {
    let speed = free.abs();
    if across == 0.0 || speed == 0.0 {
        return (speed - loss).max(0.0).copysign(free);
    }
    // x + loss * x / hypot(x, across) increases strictly. The root is
    // between losing the full impulse and losing none. Only sliding wheels
    // need this solve. Sixteen halvings bound error to 1/65536 of that span.
    let (mut lo, mut hi) = ((speed - loss).max(0.0), speed);
    for _ in 0..16 {
        let x = (lo + hi) * 0.5;
        if (speed - x) * (x * x + across * across).sqrt() > loss * x {
            lo = x;
        } else {
            hi = x;
        }
    }
    ((lo + hi) * 0.5).copysign(free)
}

/// Turn the wheel for a step and say what it can do for the car.
pub(super) fn step(slip: &mut f32, d: &Demand, s: &Settings) -> Answer {
    let peak = d.grip[0];
    let drive = if s.traction_control { d.drive.clamp(-peak, peak) } else { d.drive };
    let service = if s.abs { d.service.min(peak) } else { d.service };
    let brake = service + d.parking;
    let rolls = Answer { drive, brake, side: d.side, grip: d.grip };
    let along = d.speed[0];
    let tread = along + *slip;
    let turning = if tread.abs() > 0.05 { tread.signum() } else { along.signum() };
    let push = drive - brake * turning;
    // Cornering uses some of the grip. The assists give way to it (the solve's ellipse);
    // without them the wheel breaks loose sooner in a bend.
    let assisted = d.parking == 0.0 && if drive.abs() > brake { s.traction_control } else { s.abs };
    let used = (d.side / d.grip[1]).min(1.0);
    let holds = assisted || push.abs() <= peak * (1.0 - used * used).sqrt().max(0.25);
    if *slip == 0.0 && holds {
        return rolls;
    }
    let slide = s.slide_grip_share as f32;
    let free = *slip + push / d.turning_kg;
    let loss = slide * peak / d.turning_kg;
    // Once the requested forces fit again, capture rolling without
    // overshooting through zero on release of a brake or throttle.
    if holds && free * slip.signum() <= loss {
        *slip = 0.0;
        return rolls;
    }
    let across = d.speed[1].abs();
    let next = sliding_speed(free, across, loss);
    let grip = d.grip.map(|g| g * slide);
    // A brake stops a wheel. It does not turn it backwards.
    if brake >= drive.abs() && (along + next) * turning <= 0.0 {
        *slip = -along;
        return Answer { drive: 0.0, brake: f32::MAX, side: f32::MAX, grip };
    }
    *slip = next;
    // The tread slides over the road this way, and the friction is against it.
    let sliding = next.hypot(across).max(1e-3);
    Answer { drive: grip[0] * next / sliding, brake: 0.0, side: grip[1] * across / sliding, grip }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vehicle::settings::{self, Car};

    const GRIP: f32 = 60.0;

    fn wheel(drive: f32, service: f32, along: f32) -> Demand {
        Demand { drive, service, parking: 0.0, grip: [GRIP; 2], side: 0.0, speed: [along, 0.0], turning_kg: 20.0 }
    }

    fn car(abs: bool, traction_control: bool) -> Settings {
        Settings { abs, traction_control, slide_grip_share: 0.75, ..settings::of(Car::Sedan) }
    }

    #[test]
    fn within_its_grip_a_wheel_rolls_and_nothing_changes() {
        for s in [car(true, true), car(false, false)] {
            let mut slip = 0.0;
            for d in [wheel(50.0, 0.0, 10.0), wheel(0.0, 50.0, 10.0), wheel(-50.0, 0.0, -3.0)] {
                assert_eq!(step(&mut slip, &d, &s), Answer { drive: d.drive, brake: d.service, side: 0.0, grip: d.grip });
                assert_eq!(slip, 0.0);
            }
        }
    }

    #[test]
    fn a_hard_stop_locks_the_wheel_without_abs_and_letting_go_frees_it() {
        let (mut slip, s) = (0.0, car(false, true));
        let mut answer = step(&mut slip, &wheel(0.0, 100.0, 20.0), &s);
        assert!(slip < 0.0 && slip > -20.0 && answer.drive < 0.0, "slowing: {slip} {answer:?}");
        for _ in 0..30 {
            answer = step(&mut slip, &wheel(0.0, 100.0, 20.0), &s);
        }
        assert_eq!((slip, answer.grip), (-20.0, [0.75 * GRIP; 2]), "locked, and holding less than it would rolling");
        for _ in 0..30 {
            step(&mut slip, &wheel(0.0, 10.0, 20.0), &s);
        }
        assert_eq!(slip, 0.0, "rolls again");

        let answer = step(&mut slip, &wheel(0.0, 100.0, 20.0), &car(true, true));
        assert_eq!((slip, answer.brake, answer.grip), (0.0, GRIP, [GRIP; 2]), "with ABS it stays at its peak");
    }

    #[test]
    fn power_spins_the_wheel_without_traction_control() {
        let (mut slip, s) = (0.0, car(true, false));
        for _ in 0..10 {
            step(&mut slip, &wheel(120.0, 0.0, 2.0), &s);
        }
        assert!((slip - 10.0 * (120.0 - 45.0) / 20.0).abs() < 1e-3, "{slip}");
        let mut turning = wheel(120.0, 0.0, 2.0);
        turning.speed[1] = -slip;
        let a = step(&mut slip, &turning, &s);
        assert!(a.drive < 0.8 * 0.75 * GRIP && a.side > 0.6 * 0.75 * GRIP, "it shares its grip with the slide: {a:?}");
        let a = step(&mut 0.0, &wheel(120.0, 0.0, 2.0), &car(true, true));
        assert_eq!((a.drive, a.grip), (GRIP, [GRIP; 2]));
    }

    #[test]
    fn a_slide_shares_the_road_impulse_between_cornering_and_wheel_spin() {
        let s = car(false, false);
        // The engine alone could not spin this wheel on a straight. In
        // a hard corner even this much torque breaks it loose.
        for dir in [-1.0, 1.0] {
            let mut d = wheel(dir * 36.0, 0.0, dir * 12.0);
            d.side = 0.95 * GRIP;
            d.speed[1] = 5.0;
            let mut slip = 0.0;
            let a = step(&mut slip, &d, &s);
            assert!(dir * slip > 0.0 && dir * a.drive > 0.0 && a.side > 0.0);
            assert!((a.drive + slip * d.turning_kg - d.drive).abs() < 0.002);
            assert!((a.drive.hypot(a.side) - GRIP * 0.75).abs() < 0.002);
            d.drive = 0.0;
            d.side = 0.0;
            d.speed[1] = 0.0;
            step(&mut slip, &d, &s);
            assert_eq!(slip, 0.0);
        }
    }

    #[test]
    fn the_parking_brake_locks_a_wheel_abs_or_not() {
        let mut slip = 0.0;
        for _ in 0..30 {
            step(&mut slip, &Demand { parking: 1.5 * GRIP, ..wheel(0.0, 0.0, 15.0) }, &car(true, true));
        }
        assert_eq!(slip, -15.0);
    }

    #[test]
    fn grip_falls_with_load_and_past_the_peak_angle() {
        let s = Settings { load_sensitivity: 0.1, ..car(true, true) };
        assert_eq!(load_factor(&s, 4000.0, 4000.0), 1.0);
        assert!((load_factor(&s, 8000.0, 4000.0) - 0.9).abs() < 1e-12 && load_factor(&s, 2000.0, 4000.0) > 1.0);
        assert_eq!(side_share(&s, 0.05), 1.0);
        assert!((side_share(&s, -1.5) - 0.75).abs() < 1e-12);
    }
}
