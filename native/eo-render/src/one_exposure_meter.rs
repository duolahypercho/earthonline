//! `--one-exposure-meter`: while the camera's own meter runs, the picture alone sets the exposure.
//!
//! The sky module also estimates a view's brightness from fifteen directions of the open sky and
//! brings the exposure down before the frame is drawn (eo-sky `night::meter_with`, at most to
//! `METER_FLOOR`, 1.5 EV). It cannot see buildings: a street between houses counts as open sky.
//! The camera's meter (cine_camera.wgsl) then reads the drawn picture, but its reach counts from
//! that lowered start, so a shaded front ends up to 1.5 EV darker than the reach was set for.
//! With this switch the estimate is left out there, and the reach counts from the hour's exposure.
//!
//! Stations, tunnel bores, lift cars, a landmark deck's rooms and the photographed house keep their
//! own rules, and at night the estimate was 1 already.
use std::sync::OnceLock;

pub const SWITCHES: [&str; 2] = ["--one-exposure-meter", "--no-one-exposure-meter"];

pub fn accepts(arg: &str) -> bool {
    SWITCHES.contains(&arg)
}

fn requested<S: AsRef<str>>(args: impl Iterator<Item = S>) -> bool {
    args.filter(|a| accepts(a.as_ref())).last().is_some_and(|a| a.as_ref() == SWITCHES[0])
}

/// Whether the command line asks for it (off).
fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| requested(std::env::args()))
}

/// The switch, or the lab's toggle `one_exposure_meter` in a running engine.
fn wanted() -> bool {
    crate::lab::toggle_bool("one_exposure_meter", on())
}

/// Whether the picture alone meters this frame: the camera's meter runs, and the eye is in no
/// place with a rule of its own.
pub(crate) fn picture_meters(camera_meter: bool, own_rule: bool) -> bool {
    decide(wanted(), camera_meter, own_rule)
}

fn decide(wanted: bool, camera_meter: bool, own_rule: bool) -> bool {
    wanted && camera_meter && !own_rule
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn one_exposure_meter_is_off_and_follows_the_last_switch() {
        assert!(!requested(std::iter::empty::<&str>()));
        assert!(requested(["--no-one-exposure-meter", "--one-exposure-meter"].into_iter()));
        assert!(!requested(["--one-exposure-meter", "--no-one-exposure-meter"].into_iter()));
    }

    #[test]
    fn the_estimate_stays_without_a_camera_meter_and_where_a_place_has_its_own_rule() {
        for (camera, own) in [(false, false), (false, true), (true, false), (true, true)] {
            assert!(!decide(false, camera, own), "off: today's estimate everywhere");
            assert_eq!(decide(true, camera, own), camera && !own);
        }
    }

    /// Deep in a bore, in a station and at night nothing depends on the estimate, so none of them
    /// changes; at a bore's mouth the exposure starts from the street's, whichever that is.
    #[test]
    fn bores_stations_and_nights_do_not_read_the_estimate() {
        use eo_sky::{Conditions, Kind, weather};
        let frame = |hour: f64| {
            let mut f = eo_look::LookFrame::new(hour);
            let t = eo_sky::apply(&mut f, &Conditions { hour, weather: weather::preset(Kind::Clear), moon_day: 0.0 });
            (f, t)
        };
        let deep = crate::structures::BORE_ADAPT_M;
        for hour in [10.5, 16.5, 23.5] {
            let (f, t) = frame(hour);
            let bore = |meter: f64, depth: f64| crate::structures::bore_exposure_in_zone(&f, &t, meter, depth, 1.0);
            assert!((bore(eo_sky::night::METER_FLOOR, deep) - bore(1.0, deep)).abs() < 1e-9, "{hour}: deep in the bore");
            for meter in [eo_sky::night::METER_FLOOR, 1.0] {
                assert!((bore(meter, 0.0) - meter).abs() < 1e-12, "{hour}: the mouth");
            }
        }
        let zone = crate::sky::StationZone { min: [0.0, 0.0], max: [200.0, 30.0], datum_y: 2.4, exposure: 0.8 };
        let below = glam::Vec3::new(100.0, -6.0, 15.0);
        assert!(zone.weight(below) >= 1.0);
        assert!((zone.target(below, 0.2) - zone.target(below, 0.6)).abs() < 1e-9, "in the station");
        // the night solve meters the unlit street: the estimate is 1 for any view
        let (f, _) = frame(23.5);
        let w = weather::preset(Kind::Clear);
        for d in [[0.0, 1.0, 0.0], [0.0, 0.1, 1.0], [0.0, -1.0, 0.0]] {
            assert_eq!(eo_sky::night::meter(&f, &w, &[(d, 1.0)]), 1.0);
        }
        // and by day it only ever takes light away
        let (f, _) = frame(16.5);
        for d in [[0.0, 1.0, 0.0], [0.0, 0.1, 1.0], [0.0, -1.0, 0.0]] {
            assert!(eo_sky::night::meter(&f, &w, &[(d, 1.0)]) <= 1.0);
        }
    }
}
