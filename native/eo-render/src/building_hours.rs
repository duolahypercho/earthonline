//! Who is where and which lamps are on, hour by hour, from published time-use and schedule data:
//! the one set of tables behind the people in the rooms (`--room-people`) and the windows' lamps,
//! screens and coverings (`--window-habits`), so that a lit window and the person in it agree.
//!
//! Each table's entry `h` is the mean of the hour from `h` to `h + 1`; [`at`] reads between them.

/// Shares of the population aged 15 and over, average day of 2025.
/// Source: U.S. Bureau of Labor Statistics, American Time Use Survey, Table A-3
/// (<https://www.bls.gov/tus/tables/a3-2025.htm>), "percent of the population engaging in
/// selected activities by time of day", all days.
pub const SLEEPING: [f64; 24] = [
    0.868, 0.924, 0.944, 0.949, 0.914, 0.843, 0.659, 0.425, 0.250, 0.136, 0.072, 0.046, 0.035, 0.040, 0.048, 0.045, 0.044, 0.034, 0.029, 0.035, 0.076, 0.211, 0.471, 0.728,
];
/// (the same table) Cooking, cleaning, laundry and other work at home.
pub const HOUSEHOLD: [f64; 24] = [
    0.005, 0.005, 0.005, 0.004, 0.015, 0.026, 0.053, 0.105, 0.119, 0.144, 0.154, 0.153, 0.154, 0.141, 0.126, 0.127, 0.145, 0.163, 0.168, 0.127, 0.079, 0.052, 0.029, 0.014,
];
/// (the same table) Watching television.
pub const TELEVISION: [f64; 24] = [
    0.034, 0.016, 0.010, 0.006, 0.007, 0.009, 0.018, 0.036, 0.046, 0.061, 0.076, 0.080, 0.085, 0.099, 0.115, 0.125, 0.136, 0.148, 0.184, 0.247, 0.326, 0.311, 0.194, 0.087,
];
/// (the same table) Leisure and sports, television included: mostly seated.
pub const LEISURE: [f64; 24] = [
    0.071, 0.035, 0.021, 0.016, 0.013, 0.026, 0.055, 0.084, 0.117, 0.149, 0.188, 0.204, 0.208, 0.242, 0.278, 0.302, 0.319, 0.339, 0.376, 0.451, 0.524, 0.485, 0.318, 0.162,
];
/// (the same table) Eating and drinking.
pub const EATING: [f64; 24] = [
    0.007, 0.002, 0.004, 0.002, 0.004, 0.011, 0.025, 0.050, 0.076, 0.067, 0.058, 0.069, 0.144, 0.099, 0.053, 0.047, 0.054, 0.093, 0.153, 0.139, 0.091, 0.049, 0.026, 0.007,
];

/// The ANSI/ASHRAE/IES 90.1 prototype buildings' schedules (U.S. Department of Energy; as kept in
/// NREL's openstudio-standards, `ashrae_90_1.schedules.json`). Residents at home, of all of them
/// (`ApartmentMidRise OCC_APT_SCH`).
pub const APARTMENT_PEOPLE: [f64; 24] =
    [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.85, 0.39, 0.25, 0.25, 0.25, 0.25, 0.25, 0.25, 0.25, 0.30, 0.52, 0.87, 0.87, 0.87, 1.0, 1.0, 1.0];
/// (the same) An office's people on a weekday, of its design number (`OfficeMedium BLDG_OCC_SCH`).
pub const OFFICE_PEOPLE: [f64; 24] =
    [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.1, 0.2, 0.95, 0.95, 0.95, 0.95, 0.5, 0.95, 0.95, 0.95, 0.95, 0.3, 0.1, 0.1, 0.1, 0.1, 0.05, 0.05];
/// (the same) An office's lamps on a weekday, of all of them (`OfficeMedium BLDG_LIGHT_SCH_2004`).
pub const OFFICE_LAMPS: [f64; 24] =
    [0.05, 0.05, 0.05, 0.05, 0.05, 0.1, 0.1, 0.3, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.5, 0.3, 0.3, 0.2, 0.2, 0.1, 0.05];
/// The lamps of that schedule that never go out: an office's exit and night lighting.
pub const OFFICE_NIGHT_LAMPS: f64 = 0.05;
/// (the same) A shop's people on a weekday (`RetailStandalone BLDG_OCC_SCH`).
pub const SHOP_PEOPLE: [f64; 24] =
    [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.1, 0.2, 0.5, 0.5, 0.7, 0.7, 0.7, 0.7, 0.8, 0.7, 0.5, 0.5, 0.3, 0.3, 0.0, 0.0, 0.0];
/// (the same) A shop's lamps on a weekday (`RetailStandalone BLDG_LIGHT_SCH`).
pub const SHOP_LAMPS: [f64; 24] =
    [0.05, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05, 0.2, 0.4, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.5, 0.5, 0.5, 0.2, 0.05, 0.05];

/// Desks taken on an average day, of those the schedule fills: badge counts put U.S. offices at
/// 54 % of their 2019 numbers in January 2025 (Kastle Systems' ten-city barometer).
pub const OFFICE_ATTENDANCE: f64 = 0.55;

/// The table's value at `hour`: each entry stands at the middle of its hour, straight lines between.
pub fn at(table: &[f64; 24], hour: f64) -> f64 {
    let q = (hour - 0.5).rem_euclid(24.0);
    let (i, f) = (q as usize % 24, q.fract());
    table[i] + (table[(i + 1) % 24] - table[i]) * f
}

/// The share of residents at home and awake. Those at home (the apartment schedule) less those
/// asleep, and never fewer than are doing housework or watching television, which are done at home.
pub fn awake_at_home(hour: f64) -> f64 {
    (at(&APARTMENT_PEOPLE, hour) - at(&SLEEPING, hour)).max(at(&HOUSEHOLD, hour) + at(&TELEVISION, hour)).clamp(0.0, 1.0)
}

/// Of people awake at home, the share sitting: leisure against housework and meals.
/// estimate: all leisure is taken as seated and at home (television is most of it in the evening).
pub fn sitting_share(hour: f64) -> f64 {
    let l = at(&LEISURE, hour);
    l / (l + at(&HOUSEHOLD, hour) + at(&EATING, hour))
}

/// What the shaders of both switches read the tables and a room's own rolls with (nothing without either).
pub fn wgsl() -> &'static str {
    if crate::room_people::on() || crate::window_habits::on() { DRAWS_WGSL } else { "" }
}

pub(crate) const DRAWS_WGSL: &str = "// sf:HYBRID_ROOMS&ROOM_PEOPLE|HYBRID_ROOMS&WINDOW_HABITS+
// (building_hours.rs) a room's own draws, whole numbers so that every shader agrees
fn bh_key(key: u32, salt: u32) -> u32 {
    var h = (key * 0x9E3779B9u) ^ (salt * 0x85EBCA6Bu);
    h = (h ^ (h >> 16u)) * 0x7FEB352Du;
    h = (h ^ (h >> 15u)) * 0x846CA68Bu;
    return h ^ (h >> 16u);
}

fn bh_r(key: u32, salt: u32) -> f32 {
    return f32(bh_key(key, salt) >> 8u) / 16777216.0;
}

// this hour's place in a table: the entry before, the one after, how far between (an entry stands
// at the middle of its hour); the clock is rooms.rs `drive_look`'s
fn bh_hour() -> vec3<f32> {
    let q = look.rooms_work.w / 3600.0 + 23.5;
    return vec3<f32>(floor(q) % 24.0, (floor(q) + 1.0) % 24.0, fract(q));
}
// sf:end
";

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_tables_are_shares_and_peak_when_their_sources_do() {
        for t in [&SLEEPING, &HOUSEHOLD, &TELEVISION, &LEISURE, &EATING, &APARTMENT_PEOPLE, &OFFICE_PEOPLE, &OFFICE_LAMPS, &SHOP_PEOPLE, &SHOP_LAMPS] {
            assert!(t.iter().all(|v| (0.0..=1.0).contains(v)));
        }
        let peak = |t: &[f64; 24]| (0..24).max_by(|&a, &b| t[a].total_cmp(&t[b])).unwrap();
        assert_eq!([peak(&SLEEPING), peak(&TELEVISION), peak(&EATING)], [3, 20, 18]);
        for h in 0..24 {
            assert!(LEISURE[h] >= TELEVISION[h], "television is part of leisure at {h}");
            assert!(LEISURE[h] + SLEEPING[h] + HOUSEHOLD[h] + EATING[h] <= 1.0);
        }
    }

    #[test]
    fn a_table_reads_through_its_middles_and_round_midnight() {
        let t: [f64; 24] = std::array::from_fn(|h| h as f64);
        assert_eq!([at(&t, 7.5), at(&t, 8.0), at(&t, 23.5)], [7.0, 7.5, 23.0]);
        assert_eq!([at(&t, 0.0), at(&t, 24.0)], [11.5, 11.5], "half way from the last to the first");
    }

    #[test]
    fn evenings_are_awake_and_nights_are_not() {
        let a = awake_at_home;
        assert!((0.75..0.90).contains(&a(18.5)) && (0.75..0.90).contains(&a(20.5)));
        assert!(a(3.5) < 0.06 && a(23.5) < 0.30 && (0.18..0.30).contains(&a(12.0)));
        assert!(sitting_share(20.5) > 0.7 && sitting_share(12.5) < 0.5);
    }
}
