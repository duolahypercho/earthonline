//! The real sun from a UTC instant (plan step LI1, `--real-sun`, opt-in).
//!
//! The solar coordinates are Meeus, *Astronomical Algorithms* (2nd ed. 1998),
//! chapter 25 (the sun's apparent longitude to 0.01 deg, with the aberration
//! and nutation of chapter 22's short series), chapter 12 (apparent sidereal
//! time) and chapter 13 (the horizontal frame). Refraction is Saemundsson's
//! formula (Meeus eq. 16.4) for 1010 mbar and 10 C, the standard atmosphere
//! JPL Horizons' REFRACTED output also uses. Delta T (TT - UT) is the
//! Espenak and Meeus 2006 polynomial for 2005-2050
//! (<https://eclipse.gsfc.nasa.gov/SEhelp/deltatpoly2004.html>); its few
//! seconds of error move the sun under 0.0001 deg.
//!
//! The test truth is JPL Horizons (`data/sun-horizons-2026.json`, its
//! NOTICE): 264 rows at three sites. Above 5 deg of elevation the
//! algorithm stays within `TOLERANCE_DEG` of it on the sky
//! (`tests::matches_jpl_horizons`).
//!
//! Nothing here knows a place: the site and its time-zone rule are data
//! (`data/sun-site.json`, plan law 3), read once.

use std::sync::OnceLock;

const D: f64 = std::f64::consts::PI / 180.0;

/// The largest angle on the sky (deg) between this sun and JPL Horizons'
/// above 5 deg of elevation, over the 264 test rows. The plan's proposal is
/// 0.01 deg (LI1.7); measured worst 0.0067 deg.
pub const TOLERANCE_DEG: f64 = 0.01;

/// A UTC instant as a Julian day (UT).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Instant {
    pub jd_ut: f64,
}

impl Instant {
    /// Gregorian calendar date and UTC hours (Meeus eq. 7.1).
    pub fn from_utc(year: i32, month: u32, day: u32, hours: f64) -> Self {
        let (mut y, mut m) = (year as f64, month as f64);
        if month <= 2 {
            y -= 1.0;
            m += 12.0;
        }
        let a = (y / 100.0).floor();
        let b = 2.0 - a + (a / 4.0).floor();
        let jd = (365.25 * (y + 4716.0)).floor() + (30.6001 * (m + 1.0)).floor() + day as f64 + b - 1524.5 + hours / 24.0;
        Self { jd_ut: jd }
    }

    /// A day of the year (1 = 1 January, fractional days allowed) of `year`
    /// at UTC hours.
    pub fn from_day_of_year(year: i32, day_of_year: f64, hours_utc: f64) -> Self {
        let j0 = Self::from_utc(year, 1, 1, 0.0).jd_ut;
        Self { jd_ut: j0 + (day_of_year - 1.0) + hours_utc / 24.0 }
    }

    /// The decimal year (for Delta T).
    fn year(&self) -> f64 {
        2000.0 + (self.jd_ut - 2451545.0) / 365.25
    }
}

/// Whether `year` is a Gregorian leap year.
pub fn is_leap(year: i32) -> bool {
    (year % 4 == 0 && year % 100 != 0) || year % 400 == 0
}

/// TT - UT, seconds (Espenak and Meeus 2006, 2005-2050 polynomial).
pub fn delta_t_s(year: f64) -> f64 {
    let t = year - 2000.0;
    62.92 + 0.32217 * t + 0.005589 * t * t
}

/// The sun seen from a site at an instant.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SolarPosition {
    /// Clockwise from north, deg.
    pub azimuth_deg: f64,
    /// Topocentric elevation, deg, with refraction when asked for.
    pub elevation_deg: f64,
    /// Earth-Sun distance, au.
    pub distance_au: f64,
    /// Local hour angle, deg (west positive).
    pub hour_angle_deg: f64,
    /// Apparent declination, deg.
    pub declination_deg: f64,
}

/// The sun at `t` from geodetic `lat_deg`, east longitude `lon_deg`;
/// `refract` adds the standard atmosphere's refraction (the visible disc).
pub fn solar_position(t: Instant, lat_deg: f64, lon_deg: f64, refract: bool) -> SolarPosition {
    let jde = t.jd_ut + delta_t_s(t.year()) / 86400.0;
    let tc = (jde - 2451545.0) / 36525.0;
    // Meeus 25.2-25.5: geometric mean longitude, mean anomaly, eccentricity, centre.
    let l0 = 280.46646 + 36000.76983 * tc + 0.0003032 * tc * tc;
    let m = 357.52911 + 35999.05029 * tc - 0.0001537 * tc * tc;
    let e = 0.016708634 - 0.000042037 * tc - 0.0000001267 * tc * tc;
    let c = (1.914602 - 0.004817 * tc - 0.000014 * tc * tc) * (m * D).sin()
        + (0.019993 - 0.000101 * tc) * (2.0 * m * D).sin()
        + 0.000289 * (3.0 * m * D).sin();
    let true_long = l0 + c;
    let nu = m + c;
    let r = 1.000001018 * (1.0 - e * e) / (1.0 + e * (nu * D).cos());
    // Meeus ch. 22 short nutation series (0.5" in longitude, 0.1" in obliquity).
    let om = 125.04452 - 1934.136261 * tc;
    let lm = 280.4665 + 36000.7698 * tc;
    let lmp = 218.3165 + 481267.8813 * tc;
    let dpsi = (-17.20 * (om * D).sin() - 1.32 * (2.0 * lm * D).sin() - 0.23 * (2.0 * lmp * D).sin() + 0.21 * (2.0 * om * D).sin()) / 3600.0;
    let deps = (9.20 * (om * D).cos() + 0.57 * (2.0 * lm * D).cos() + 0.10 * (2.0 * lmp * D).cos() - 0.09 * (2.0 * om * D).cos()) / 3600.0;
    // Apparent longitude: nutation and annual aberration (20.4898" / R, Meeus 25.10).
    let lambda = true_long + dpsi - 20.4898 / 3600.0 / r;
    // Meeus 22.2: mean obliquity; true obliquity with nutation.
    let eps0 = 23.0 + 26.0 / 60.0 + 21.448 / 3600.0 - (46.8150 * tc + 0.00059 * tc * tc - 0.001813 * tc * tc * tc) / 3600.0;
    let eps = (eps0 + deps) * D;
    let alpha = (eps.cos() * (lambda * D).sin()).atan2((lambda * D).cos());
    let delta = (eps.sin() * (lambda * D).sin()).asin();
    // Meeus 12.4 (UT): mean sidereal time at Greenwich; apparent with the equation of the equinoxes.
    let tu = (t.jd_ut - 2451545.0) / 36525.0;
    let theta = 280.46061837 + 360.98564736629 * (t.jd_ut - 2451545.0) + 0.000387933 * tu * tu - tu * tu * tu / 38710000.0 + dpsi * eps.cos();
    let h = (theta + lon_deg) * D - alpha;
    let phi = lat_deg * D;
    let el = (phi.sin() * delta.sin() + phi.cos() * delta.cos() * h.cos()).clamp(-1.0, 1.0).asin();
    let az = (h.sin().atan2(h.cos() * phi.sin() - delta.tan() * phi.cos()) / D + 180.0).rem_euclid(360.0);
    // The sun's horizontal parallax (8.794" / R) seen from the surface.
    let mut el_deg = el / D - 8.794 / 3600.0 / r * el.cos();
    if refract {
        el_deg += refraction_deg(el_deg);
    }
    SolarPosition {
        azimuth_deg: az,
        elevation_deg: el_deg,
        distance_au: r,
        hour_angle_deg: (h / D).rem_euclid(360.0),
        declination_deg: delta / D,
    }
}

/// Refraction (deg) for a true (airless) elevation, Saemundsson (Meeus 16.4)
/// at 1010 mbar and 10 C; none far below the horizon.
pub fn refraction_deg(true_el_deg: f64) -> f64 {
    if true_el_deg < -1.9 {
        return 0.0;
    }
    let h = true_el_deg.max(-1.9);
    1.02 / ((h + 10.3 / (h + 5.11)) * D).tan() / 60.0
}

/// The sun's place and the site's clock rule (`data/sun-site.json`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Site {
    pub latitude_deg: f64,
    pub longitude_deg: f64,
    pub height_m: f64,
    pub standard_offset_h: f64,
    pub daylight_offset_h: f64,
    /// (month, nth Sunday, local hour) daylight time starts / ends.
    pub daylight_start: (u32, u32, f64),
    pub daylight_end: (u32, u32, f64),
}

fn parse_site(text: &str) -> Site {
    let v: serde_json::Value = serde_json::from_str(text).expect("sun-site.json");
    let f = |p: &str| v.pointer(p).and_then(|x| x.as_f64()).unwrap_or_else(|| panic!("sun-site.json {p}"));
    let rule = |k: &str| (f(&format!("/time_zone/{k}/month")) as u32, f(&format!("/time_zone/{k}/sunday_of_month")) as u32, f(&format!("/time_zone/{k}/local_hour")));
    Site {
        latitude_deg: f("/site/latitude_deg"),
        longitude_deg: f("/site/longitude_deg"),
        height_m: f("/site/height_m"),
        standard_offset_h: f("/time_zone/standard_offset_h"),
        daylight_offset_h: f("/time_zone/daylight_offset_h"),
        daylight_start: rule("daylight_start"),
        daylight_end: rule("daylight_end"),
    }
}

/// The site the game's sun is computed for (place data, read once).
pub fn site() -> Site {
    static S: OnceLock<Site> = OnceLock::new();
    *S.get_or_init(|| parse_site(include_str!("../data/sun-site.json")))
}

/// Day of the week of a date, 0 = Sunday.
fn weekday(year: i32, month: u32, day: u32) -> u32 {
    ((Instant::from_utc(year, month, day, 0.0).jd_ut + 1.5).floor() as i64).rem_euclid(7) as u32
}

/// Day of the month of the nth Sunday.
fn nth_sunday(year: i32, month: u32, n: u32) -> u32 {
    let first = weekday(year, month, 1);
    1 + (7 - first) % 7 + 7 * (n - 1)
}

/// Day of the year of a calendar date.
pub fn day_of_year_of(year: i32, month: u32, day: u32) -> f64 {
    Instant::from_utc(year, month, day, 0.0).jd_ut - Instant::from_utc(year, 1, 1, 0.0).jd_ut + 1.0
}

impl Site {
    /// The UTC offset (h) in force at a local day of the year and hour (the
    /// site's daylight rule; the repeated hour in autumn reads as standard).
    pub fn utc_offset_h(&self, year: i32, day_of_year: f64, local_hour: f64) -> f64 {
        let (sm, sn, sh) = self.daylight_start;
        let (em, en, eh) = self.daylight_end;
        let start = day_of_year_of(year, sm, nth_sunday(year, sm, sn)) + sh / 24.0;
        let end = day_of_year_of(year, em, nth_sunday(year, em, en)) + (eh - 1.0) / 24.0;
        let t = day_of_year.floor() + local_hour / 24.0;
        if t >= start && t < end { self.daylight_offset_h } else { self.standard_offset_h }
    }

    /// The instant of a local (civil) day of the year and hour.
    pub fn instant(&self, year: i32, day_of_year: f64, local_hour: f64) -> Instant {
        let off = self.utc_offset_h(year, day_of_year, local_hour);
        Instant::from_day_of_year(year, day_of_year, local_hour - off)
    }

    /// The sun's visible disc (refracted) from this site at an instant.
    pub fn sun(&self, t: Instant) -> SolarPosition {
        solar_position(t, self.latitude_deg, self.longitude_deg, true)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rows() -> Vec<(Instant, f64, f64, bool, f64, f64, f64)> {
        let v: serde_json::Value = serde_json::from_str(include_str!("../data/sun-horizons-2026.json")).unwrap();
        let mon = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];
        v["rows"]
            .as_array()
            .unwrap()
            .iter()
            .map(|r| {
                let utc = r[0].as_str().unwrap(); // "2026-Jan-21 14:00"
                let y: i32 = utc[0..4].parse().unwrap();
                let m = mon.iter().position(|x| *x == &utc[5..8]).unwrap() as u32 + 1;
                let d: u32 = utc[9..11].parse().unwrap();
                let hh: f64 = utc[12..14].parse().unwrap();
                let mm: f64 = utc[15..17].parse().unwrap();
                let t = Instant::from_utc(y, m, d, hh + mm / 60.0);
                (t, r[1].as_f64().unwrap(), r[2].as_f64().unwrap(), r[3].as_str().unwrap() == "R", r[4].as_f64().unwrap(), r[5].as_f64().unwrap(), r[6].as_f64().unwrap())
            })
            .collect()
    }

    /// The angle on the sky between two (az, el) pairs, deg.
    fn sep(az0: f64, el0: f64, az1: f64, el1: f64) -> f64 {
        let v = |az: f64, el: f64| [(az * D).sin() * (el * D).cos(), (el * D).sin(), (az * D).cos() * (el * D).cos()];
        let (a, b) = (v(az0, el0), v(az1, el1));
        (a[0] * b[0] + a[1] * b[1] + a[2] * b[2]).clamp(-1.0, 1.0).acos() / D
    }

    #[test]
    fn matches_jpl_horizons() {
        let mut worst = 0.0f64;
        let (mut n, mut n_dist) = (0, 0.0f64);
        for (t, lat, lon, refr, az, el, au) in rows() {
            let p = solar_position(t, lat, lon, refr);
            n_dist = n_dist.max((p.distance_au - au).abs());
            if el < 5.0 {
                continue;
            }
            let s = sep(p.azimuth_deg, p.elevation_deg, az, el);
            assert!(s < TOLERANCE_DEG, "{t:?} {lat} {lon} refracted {refr}: ours {:.4} {:.4} Horizons {az:.4} {el:.4}, {s:.4} deg", p.azimuth_deg, p.elevation_deg);
            worst = worst.max(s);
            n += 1;
        }
        assert!(n >= 180, "{n} rows above 5 deg");
        assert!(n_dist < 1e-4, "distance off by {n_dist} au");
        println!("ephemeris: {n} rows above 5 deg, worst {worst:.4} deg on the sky, distance within {n_dist:.2e} au");
    }

    /// The old NOAA series (sun.rs `sun_at`) on the same rows, for the record:
    /// how far the sun the game drew was from the real one.
    #[test]
    fn the_old_series_is_further_off() {
        let mut worst_new = 0.0f64;
        let mut worst_old = 0.0f64;
        for (t, lat, lon, refr, az, el, _) in rows() {
            if refr || el < 5.0 || (lat - 37.7955).abs() > 0.01 {
                continue;
            }
            let p = solar_position(t, lat, lon, false);
            worst_new = worst_new.max(sep(p.azimuth_deg, p.elevation_deg, az, el));
            let old = crate::sun::noaa_at(t, lat, lon);
            worst_old = worst_old.max(sep(old.azimuth_deg, old.altitude_deg, az, el));
        }
        println!("San Francisco, airless: worst {worst_new:.4} deg (Meeus 25) against {worst_old:.4} deg (NOAA series)");
        assert!(worst_old > worst_new);
    }

    #[test]
    fn refraction_is_the_standard_value() {
        // Meeus 16: about 34.5' at the horizon, 1' at 45 deg (Saemundsson, true altitude).
        assert!((refraction_deg(0.0) * 60.0 - 29.0).abs() < 1.0, "{}", refraction_deg(0.0) * 60.0);
        assert!((refraction_deg(45.0) * 60.0 - 1.0).abs() < 0.05);
        assert_eq!(refraction_deg(-5.0), 0.0);
    }

    #[test]
    fn the_site_clock_follows_its_rule() {
        let s = site();
        // 2026: daylight time from Sunday 8 March to Sunday 1 November (15 U.S.C. 260a).
        assert_eq!(nth_sunday(2026, 3, 2), 8);
        assert_eq!(nth_sunday(2026, 11, 1), 1);
        let doy = |m, d| day_of_year_of(2026, m, d);
        assert_eq!(s.utc_offset_h(2026, doy(3, 8), 1.9), -8.0);
        assert_eq!(s.utc_offset_h(2026, doy(3, 8), 3.0), -7.0);
        assert_eq!(s.utc_offset_h(2026, doy(9, 22), 12.0), -7.0);
        assert_eq!(s.utc_offset_h(2026, doy(11, 1), 0.5), -7.0);
        assert_eq!(s.utc_offset_h(2026, doy(11, 1), 2.5), -8.0);
        assert_eq!(s.utc_offset_h(2026, doy(12, 21), 12.0), -8.0);
        assert!(is_leap(2028) && !is_leap(2100) && is_leap(2000));
        assert_eq!(day_of_year_of(2028, 3, 1), 61.0);
        assert_eq!(day_of_year_of(2026, 9, 22), 265.0);
    }

    #[test]
    fn a_dated_photograph_has_its_sun() {
        // Commons "Looking down Mission Street from 3rd Street, San Francisco, 2011"
        // (street-colour-check SOURCES.md, photo A): 2011-08-01 12:06:46 PDT at
        // 37.786333, -122.401923. JPL Horizons, refracted, at that instant
        // (TLIST 2011-08-01 19:06:46 UT, fetched 2026-12-09): azimuth
        // 137.888897599, elevation 65.057813949.
        let t = Instant::from_utc(2011, 8, 1, 19.0 + 6.0 / 60.0 + 46.0 / 3600.0);
        let p = solar_position(t, 37.786333, -122.401923, true);
        assert!(sep(p.azimuth_deg, p.elevation_deg, 137.888897599, 65.057813949) < TOLERANCE_DEG, "{p:?}");
        // the same instant through the site's clock rule (PDT, UTC-7)
        let s = Site { latitude_deg: 37.786333, longitude_deg: -122.401923, ..site() };
        let q = s.sun(s.instant(2011, day_of_year_of(2011, 8, 1), 12.0 + 6.0 / 60.0 + 46.0 / 3600.0));
        assert!(sep(q.azimuth_deg, q.elevation_deg, 137.888897599, 65.057813949) < TOLERANCE_DEG, "{q:?}");
    }
}
