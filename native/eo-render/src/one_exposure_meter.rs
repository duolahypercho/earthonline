//! `--one-exposure-meter`: while the camera's own meter runs, the picture alone sets the exposure.
//!
//! The sky module also estimates a view's brightness from fifteen directions of the open sky and
//! brings the exposure down before the frame is drawn (eo-sky `night::meter_with`, at most to
//! `METER_FLOOR`, 1.5 EV). It cannot see buildings: a street between houses counts as open sky.
//! The camera's meter (cine_camera.wgsl) then reads the drawn picture, but its reach counts from
//! that lowered start, so a shaded front ends up to 1.5 EV darker than the reach was set for.
//! With this switch the estimate is left out there, and the reach counts from the hour's exposure.
//!
//! Stations, tunnel bores, lift cars, a landmark deck's rooms and the photographed house (within its
//! meters' 35 m) keep their own rules, and at night the estimate was 1 already.
use crate::interior_meter::{ExteriorCamera, InteriorMeter};
use glam::Vec3;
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

/// How far a place with an exposure rule of its own holds the eye: 1 in a landmark deck's room and
/// at the photographed house, falling to 0 over that house's approach. The house is in every city,
/// so what counts is where the eye is, not whether its meters exist.
pub(crate) fn own_rule(eye: Vec3, deck_room: bool, house: Option<&InteriorMeter>, site: Option<&ExteriorCamera>) -> f64 {
    if deck_room {
        return 1.0;
    }
    house.map_or(0.0, |m| m.reach(eye)).max(site.map_or(0.0, |c| c.reach(eye)))
}

/// The sky module's estimate of this view, as far as it still counts: whole without the switch,
/// without the camera's meter and where a place's own rule holds; 1 where the picture alone meters.
pub(crate) fn estimate(sky: f64, camera_meter: bool, own_rule: f64) -> f64 {
    kept(wanted(), sky, camera_meter, own_rule)
}

fn kept(wanted: bool, sky: f64, camera_meter: bool, own_rule: f64) -> f64 {
    if !wanted || !camera_meter || own_rule >= 1.0 { sky } else { sky.powf(own_rule) }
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
        let sky = 0.357_f64;
        for (camera, own) in [(false, 0.0), (false, 1.0), (true, 0.0), (true, 0.5), (true, 1.0)] {
            assert_eq!(kept(false, sky, camera, own).to_bits(), sky.to_bits(), "off: today's estimate to the bit");
        }
        assert_eq!(kept(true, sky, false, 0.0), sky);
        assert_eq!(kept(true, sky, true, 1.0), sky);
        assert_eq!(kept(true, sky, true, 0.0), 1.0);
        assert!((kept(true, sky, true, 0.5) - sky.sqrt()).abs() < 1e-12, "half way in stops");
    }

    /// The photographed house stands in every city: its meters exist wherever the eye is, and hold
    /// the estimate only near it, without a step on the way out.
    #[test]
    fn the_photographed_house_keeps_its_rule_only_where_it_reaches() {
        use glam::Mat4;
        let world = Mat4::from_translation(Vec3::new(900.0, 30.0, -400.0)) * Mat4::from_rotation_y(0.4);
        let (low, high) = (Vec3::ZERO, Vec3::new(7.0, 9.0, 13.0));
        let house = InteriorMeter::new(world, low, high, 3.0, std::iter::empty());
        let mut site = ExteriorCamera::new(world, low, high, 0.65);
        site.set_porch(Vec3::new(1e6, 0.0, 0.0), 2.0);
        // `away` metres before the front, at eye height
        let own = |away: f32, h: bool, s: bool| own_rule(world.transform_point3(Vec3::new(3.0, 1.6, -away)), false, h.then_some(&house), s.then_some(&site));
        for (h, s) in [(true, false), (false, true), (true, true)] {
            assert_eq!(own(200.0, h, s), 0.0, "200 m away the house has no say");
            assert_eq!(kept(true, 0.357, true, own(200.0, h, s)), 1.0, "and the picture meters");
            assert_eq!(own(-4.0, h, s), 1.0, "in its rooms");
            assert_eq!(own(10.0, h, s), 1.0, "at its front");
            let mut last = own(15.0, h, s);
            for step in 1..=250 {
                let now = own(15.0 + step as f32 * 0.1, h, s);
                assert!(now <= last && last - now < 0.01, "a step at {} m", 15.0 + step as f32 * 0.1);
                last = now;
            }
            assert_eq!(last, 0.0);
        }
        assert_eq!(own(5.0, false, false), 0.0, "no house, no rule");
        assert_eq!(own_rule(Vec3::ZERO, true, None, None), 1.0, "a deck's room");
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
