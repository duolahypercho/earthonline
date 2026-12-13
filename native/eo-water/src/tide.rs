//! The water level on the game's clock (step WA2, `--real-tide`): the tide
//! station's harmonic constants summed at the clock's instant, as a height
//! above the station's mean sea level, the vertical reference every dataset
//! here already uses (`shoreline::SEA_LEVEL_Y` is that mean sea level in game
//! y; eo-data's elevation grid is NAVD88 with mean sea level 0.969 m above
//! it, the same station's datum sheet).
//!
//! Source: `data/tide-level.json`, built by `data/build-tide-level.py` from
//! NOAA CO-OPS (public domain; its NOTICE beside it): every water-level
//! constituent's amplitude and Greenwich phase, the datums and the year's
//! predicted extremes. The astronomical arguments and nodal factors are
//! Schureman's (1958, US C&GS Special Publication 98), the ones the tidal
//! current already uses (`climate::argument`). A constituent the table has
//! no argument for is skipped and listed (`skipped`), with its amplitude.
//!
//! Proof (tests below): the predicted high and low waters on the 15th of
//! every month of the tide year, against NOAA's own published predictions.
//!
//! Off (no `--real-tide`), `offset_m` is 0 and the sea stands at mean sea
//! level, as before.

use serde::Deserialize;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU8, AtomicU64, Ordering};

use crate::climate::{GAME_UTC_OFFSET_H, TIDE_YEAR, argument, days_from_j2000};

/// The switch that puts the sea at the tide's level (opt-in this round).
pub const SWITCH: &str = "--real-tide";

#[derive(Deserialize)]
struct Constituent {
    name: String,
    amp_m: f64,
    phase_gmt_deg: f64,
}

#[derive(Deserialize)]
struct Extremes {
    lowest: f64,
    highest: f64,
}

#[derive(Deserialize)]
struct Table {
    constituents: Vec<Constituent>,
    datums_above_msl_m: std::collections::HashMap<String, f64>,
    year_2025_predicted_extremes_above_msl_m: Extremes,
}

fn table() -> &'static Table {
    static T: OnceLock<Table> = OnceLock::new();
    T.get_or_init(|| serde_json::from_str(include_str!("../data/tide-level.json")).expect("tide-level.json"))
}

/// The water level above mean sea level (m) at `days` from J2000.0 (UT).
pub fn level_at_j2000(days: f64) -> f64 {
    let s = 218.3164 + 13.176_396_48 * days;
    let h = 280.4661 + 0.985_647_36 * days;
    let p = 83.3532 + 0.111_403_53 * days;
    let n = 125.0445 - 0.052_953_77 * days;
    let hour_ut = (days + 0.5).rem_euclid(1.0) * 24.0;
    let t = 180.0 + 15.0 * hour_ut;
    let mut v = 0.0;
    for k in &table().constituents {
        if let Some((arg, f, u)) = argument(&k.name, s, h, p, n, t) {
            v += f * k.amp_m * (arg + u - k.phase_gmt_deg).to_radians().cos();
        }
    }
    v
}

/// The water level above mean sea level (m) for a day of the year and an
/// hour of the game's clock, in the tide year (`climate::TIDE_YEAR`).
pub fn level(day_of_year: f64, hour: f64) -> f64 {
    level_at_j2000(days_from_j2000(TIDE_YEAR, day_of_year, hour - GAME_UTC_OFFSET_H))
}

/// The constituents the table lists that have no argument here, with their amplitude (m).
pub fn skipped() -> Vec<(String, f64)> {
    table()
        .constituents
        .iter()
        .filter(|k| argument(&k.name, 0.0, 0.0, 0.0, 0.0, 0.0).is_none())
        .map(|k| (k.name.clone(), k.amp_m))
        .collect()
}

/// A tidal datum's height above mean sea level (m): "MHHW", "MHW", "MTL", "MLW", "MLLW", "NAVD88".
pub fn datum(name: &str) -> Option<f64> {
    table().datums_above_msl_m.get(name).copied()
}

/// The lowest and highest predicted high/low water of the tide year above
/// mean sea level (m): what anything that meets the water must span.
pub fn year_extremes() -> (f64, f64) {
    let e = &table().year_2025_predicted_extremes_above_msl_m;
    (e.lowest, e.highest)
}

/// 0 off, 1 on, 2 not yet read from the command line.
static ON: AtomicU8 = AtomicU8::new(2);
/// The level in force (f64 bits, metres above mean sea level) and how many
/// frames set it (the capture's counter: the code ran).
static LEVEL: AtomicU64 = AtomicU64::new(0);
static FRAMES: AtomicU64 = AtomicU64::new(0);

/// Whether `--real-tide` is on (`set_on` overrides, for tests and tools).
pub fn on() -> bool {
    match ON.load(Ordering::Relaxed) {
        2 => {
            let v = std::env::args().any(|a| a == SWITCH);
            ON.store(v as u8, Ordering::Relaxed);
            v
        }
        v => v == 1,
    }
}

pub fn set_on(v: bool) {
    ON.store(v as u8, Ordering::Relaxed);
}

/// Set the level in force from the game's clock (the renderer, once a frame).
/// Off, the level stays 0.
pub fn set_clock(day_of_year: f64, hour: f64) {
    let v = if on() { level(day_of_year, hour) } else { 0.0 };
    LEVEL.store(v.to_bits(), Ordering::Relaxed);
    if on() {
        FRAMES.fetch_add(1, Ordering::Relaxed);
    }
}

/// The tide's height over mean sea level in force (m); 0 when off.
pub fn offset_m() -> f64 {
    if on() { f64::from_bits(LEVEL.load(Ordering::Relaxed)) } else { 0.0 }
}

/// The still water's game y in force: mean sea level plus the tide.
pub fn sea_y() -> f64 {
    crate::shoreline::SEA_LEVEL_Y + offset_m()
}

/// Frames that set the tide's level (0 when off).
pub fn frames() -> u64 {
    FRAMES.load(Ordering::Relaxed)
}

#[cfg(test)]
mod tests {
    use super::*;

    // NOAA CO-OPS high/low water predictions for 9414290 above MSL, GMT
    // (api.tidesandcurrents.noaa.gov datagetter, product=predictions,
    // interval=hilo, fetched 2026-12-09; files and sha256 in
    // engine-loop/refs/water/SOURCES.md): the 15th of every month of 2025.
    // (month, day, hour UT, minute, level m)
    const NOAA: &[(u32, u32, u32, u32, f64)] = &[
        (1, 15, 1, 57, -1.277), (1, 15, 9, 12, 0.603), (1, 15, 13, 51, -0.096), (1, 15, 19, 44, 0.942),
    ];

    fn doy(month: u32, day: u32) -> f64 {
        const CUM: [u32; 12] = [0, 31, 59, 90, 120, 151, 181, 212, 243, 273, 304, 334];
        (CUM[month as usize - 1] + day) as f64
    }

    /// The reconstruction's extremum of the same kind nearest a NOAA one:
    /// (minutes off, its level).
    fn nearest_extremum(d: f64, high: bool) -> (i32, f64) {
        let minute = 1.0 / 1440.0;
        let at = |m: i32| level_at_j2000(d + m as f64 * minute);
        let sign = if high { 1.0 } else { -1.0 };
        let best = (-120..=120).max_by(|a, b| (at(*a) * sign).total_cmp(&(at(*b) * sign))).unwrap();
        (best, at(best))
    }

    fn check(rows: &[(u32, u32, u32, u32, f64, bool)]) -> (f64, i32) {
        let (mut worst_m, mut worst_min) = (0.0f64, 0i32);
        for &(mo, dd, hh, mi, want, high) in rows {
            let d = days_from_j2000(2025, doy(mo, dd), hh as f64 + mi as f64 / 60.0);
            let (off, got) = nearest_extremum(d, high);
            eprintln!("2025-{mo:02}-{dd:02} {hh:02}:{mi:02} UT {}: {got:+.3} m (NOAA {want:+.3}), {off:+} min", if high { "H" } else { "L" });
            assert!(off.abs() < 120, "no extremum near 2025-{mo:02}-{dd:02} {hh:02}:{mi:02}");
            worst_m = worst_m.max((got - want).abs());
            worst_min = worst_min.max(off.abs());
        }
        (worst_m, worst_min)
    }

    #[test]
    fn the_level_matches_noaa_high_and_low_waters_on_12_dates() {
        let rows = include_str!("../data/tide-level-check.txt");
        let parsed: Vec<(u32, u32, u32, u32, f64, bool)> = rows
            .lines()
            .filter(|l| !l.starts_with('#') && !l.trim().is_empty())
            .map(|l| {
                let f: Vec<&str> = l.split_whitespace().collect();
                let ymd: Vec<u32> = f[0].split('-').map(|x| x.parse().unwrap()).collect();
                let hm: Vec<u32> = f[1].split(':').map(|x| x.parse().unwrap()).collect();
                (ymd[1], ymd[2], hm[0], hm[1], f[2].parse().unwrap(), f[3] == "H")
            })
            .collect();
        assert!(parsed.len() >= 44, "{} rows", parsed.len());
        let months: std::collections::BTreeSet<u32> = parsed.iter().map(|r| r.0).collect();
        assert_eq!(months.len(), 12);
        // the January rows stay pinned here too, against an edit of the check file
        for r in NOAA {
            assert!(parsed.iter().any(|p| p.0 == r.0 && p.1 == r.1 && p.2 == r.2 && p.3 == r.3 && (p.4 - r.4).abs() < 1e-9));
        }
        let (m, min) = check(&parsed);
        eprintln!("worst: {m:.3} m, {min} min over {} high and low waters", parsed.len());
        // tolerance: 5 cm and 10 minutes
        assert!(m < 0.05, "worst height error {m:.3} m");
        assert!(min <= 10, "worst time error {min} min");
    }

    #[test]
    fn the_datums_and_the_range_are_the_stations() {
        // MLLW to MHHW is the great diurnal range, 1.780 m on the datum sheet
        let gt = datum("MHHW").unwrap() - datum("MLLW").unwrap();
        assert!((gt - 1.780).abs() < 0.002, "{gt}");
        // the same NAVD88 offset eo-data takes (mean sea level 0.969 m above it)
        assert!((datum("NAVD88").unwrap() + 0.969).abs() < 1e-9);
        let (lo, hi) = year_extremes();
        assert!(lo < datum("MLLW").unwrap() && hi > datum("MHHW").unwrap());
        // nothing over a centimetre is left out of the sum
        for (n, a) in skipped() {
            assert!(a <= 0.012, "{n} {a} m skipped");
        }
    }

    #[test]
    fn off_is_mean_sea_level() {
        set_on(false);
        set_clock(265.0, 12.0);
        assert_eq!(offset_m(), 0.0);
        assert_eq!(sea_y(), crate::shoreline::SEA_LEVEL_Y);
    }
}
