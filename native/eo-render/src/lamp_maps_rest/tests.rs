use super::*;

/// The park by day, as recorded: no scale but the bores' pool and the interiors' own.
fn day() -> Sources {
    Sources { bores: 0.034, agents: true, eye: [1216.0, 90.0, -2676.0], interior: [0.062, 0.0, 0.0], interior_reach: 160.0, ..Sources::default() }
}

/// A station's platform lamp: below ground, far from the park.
const PLATFORM: Practical = ([1967.0, -6.0, -1629.0], 1.0);

#[test]
fn idle_lamp_maps_rest_is_off_until_named() {
    assert!(!requested(["eo-app"].into_iter()));
    assert!(requested(["--idle-lamp-maps-rest"].into_iter()));
    assert!(!requested(["--idle-lamp-maps-rest", "--no-idle-lamp-maps-rest"].into_iter()));
}

#[test]
fn a_street_by_day_asks_for_no_map() {
    assert_eq!(maps_possible(&day(), false, &[PLATFORM]), [false, false]);
    // no interior light at all, and an unlit one in reach
    assert_eq!(maps_possible(&day(), false, &[]), [false, false]);
    assert_eq!(maps_possible(&day(), false, &[([1216.0, 91.0, -2670.0], 0.0)]), [false, false]);
}

#[test]
fn the_first_frame_of_dusk_draws() {
    assert_eq!(maps_possible(&Sources { lamps: 1e-30, ..day() }, false, &[]), [true, false]);
    assert_eq!(maps_possible(&Sources { props: 1e-30, ..day() }, false, &[]), [true, false]);
    // a bore's lamp is lit by day, once a tile holding one is resident
    assert_eq!(maps_possible(&day(), true, &[]), [true, false]);
}

#[test]
fn a_headlight_switched_on_draws() {
    assert_eq!(maps_possible(&Sources { headlights: 1e-30, ..day() }, false, &[]), [false, true]);
    assert_eq!(maps_possible(&Sources { headlights: 1.0, agents: false, ..day() }, false, &[]), [false, false]);
}

#[test]
fn walking_down_into_the_station_draws() {
    let at = |eye: [f32; 3]| maps_possible(&Sources { eye, ..day() }, false, &[PLATFORM])[0];
    // high above it, then at street level over it, on the stairs, and on the platform far along
    assert!(!at([1967.0, 20.0, -1629.0]));
    assert!(at([1967.0, 2.0, -1629.0]));
    assert!(at([1967.0, -1.0, -1629.0]));
    assert!(at([1967.0, -5.0, -1300.0]));
    // at street level, past the 48 m the gather keeps
    assert!(!at([2030.0, 2.0, -1629.0]));
    // an above-ground practical keeps the whole reach
    let market: Practical = ([1800.0, 4.0, -900.0], 1.0);
    let near = |d: f32| maps_possible(&Sources { eye: [1800.0 + d, 4.0, -900.0], ..day() }, false, &[market])[0];
    assert!(near(159.0) && !near(162.0));
}

#[test]
fn a_refused_rest_names_its_source() {
    assert_eq!(why(&day(), false, &[PLATFORM]), [REST, REST]);
    assert_eq!(why(&day(), true, &[]), ["bore-lamps", REST]);
    assert_eq!(why(&Sources { lamps: 1.0, headlights: 1.0, ..day() }, false, &[]), ["street-lamps", "headlights"]);
    assert_eq!(why(&Sources { eye: [1967.0, -5.0, -1629.0], ..day() }, false, &[PLATFORM]), ["practical", REST]);
}
