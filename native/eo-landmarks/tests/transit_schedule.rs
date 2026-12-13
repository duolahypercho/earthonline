//! The F line's vehicles at the clock's instant, from the operator's feed
//! (transit_schedule.rs), against the feed's own stops and the corridor's
//! drawn rails (tram.rs). Skipped when no feed is under the feeds folder.

use eo_landmarks::ferry_building as fb;
use eo_landmarks::transit_schedule as sch;
use eo_landmarks::{tram, transit_stops as ts};

/// A weekday inside the feed's calendar (Wednesday 2026-12-09) and the day
/// after Christmas's holiday swap (2026-12-25 runs the Saturday service).
const WEEKDAY: u32 = 20261209;
const CHRISTMAS: u32 = 20261225;

fn muni() -> Option<std::path::PathBuf> {
    let root = eo_data::DataPaths::discover().unwrap().repo_root;
    let z = ts::feed_zips(&ts::feeds_root(&root)).into_iter().find(|z| z.to_string_lossy().contains("muni"));
    if z.is_none() {
        eprintln!("SKIP: no Muni feed under {}", ts::feeds_root(&root).display());
    }
    z
}

#[test]
fn dates_and_times_read_as_the_reference_says() {
    assert_eq!(sch::weekday(19700101), 3, "1970-01-01 was a Thursday");
    assert_eq!(sch::weekday(WEEKDAY), 2, "2026-12-09 is a Wednesday");
    assert_eq!(sch::date_of(sch::days(20270101) - 1), 20261231);
    assert_eq!(sch::date_of(sch::days(20240301) - 1), 20240229);
    assert_eq!(sch::parse_time("25:03:07"), Some(25 * 3600 + 187));
}

#[test]
fn the_f_line_runs_its_weekday_service_and_the_holiday_swap() {
    let Some(z) = muni() else { return };
    let s = sch::Schedule::load(&z, "F").unwrap();
    let wd: std::collections::HashSet<&str> = s.trips_on(WEEKDAY).map(|t| t.service_id.as_str()).collect();
    assert_eq!(wd, ["M11"].into_iter().collect(), "a plain weekday runs the weekday service only");
    let xmas: std::collections::HashSet<&str> = s.trips_on(CHRISTMAS).map(|t| t.service_id.as_str()).collect();
    assert!(!xmas.contains("M11"), "calendar_dates removes the weekday service on 2026-12-25: {xmas:?}");
    assert!(s.trips_on(WEEKDAY).count() > 50, "a weekday has the F's day of trips");
}

#[test]
fn a_vehicle_is_at_its_stop_at_the_feeds_time() {
    let Some(z) = muni() else { return };
    let s = sch::Schedule::load(&z, "F").unwrap();
    let (mut calls, mut worst, mut sum) = (0usize, 0.0f64, 0.0f64);
    for t in s.trips_on(WEEKDAY) {
        for c in &t.calls {
            let r = s.place(t, c.arrival).expect("running at its own call");
            assert_eq!(r.at_stop.as_deref(), Some(c.stop_id.as_str()), "trip {} at {}", t.trip_id, c.arrival);
            let stop = s.stops[&c.stop_id];
            let d = sch::metres(stop, (r.lat, r.lon));
            worst = worst.max(d);
            sum += d;
            calls += 1;
        }
    }
    eprintln!("F weekday: {calls} calls; vehicle-to-stop offset at the call's time: mean {:.1} m, worst {worst:.1} m", sum / calls as f64);
    // the stop's point stands at its pole on the kerb or island, the shape on the track's
    // centre: the offset is the stop's lateral place, inside the island match tolerance.
    assert!(worst <= ts::MATCH_M, "a call's place on the shape is {worst:.1} m from its stop");
}

#[test]
fn the_corridors_f_cars_run_on_the_drawn_rails() {
    let Some(z) = muni() else { return };
    let s = sch::Schedule::load(&z, "F").unwrap();
    let root = eo_data::DataPaths::discover().unwrap().repo_root;
    let centre = fb::spec().tower.centre_surveyed;
    let runs = tram::load_corridor_runs(&root, centre, true).unwrap();
    let (frame, _) = ts::platforms().unwrap();
    let k = eo_data::groundscale::scale();
    // a car standing at a stop (a timepoint hold: the F holds at Don Chee Way /
    // Steuart, stop 4727) stands where the feed's shape point is, which there is the
    // stop's kerb point; it is counted apart from the cars between stops.
    let (mut at_noon, mut standing, mut standing_worst) = (0usize, 0usize, 0.0f64);
    let mut ds: Vec<(f64, f64, f64)> = vec![];
    // every minute from 07:00 to 22:00 of the weekday
    for m in (7 * 60)..(22 * 60) {
        for r in s.running(WEEKDAY, m * 60) {
            let p = frame.plan(r.lat, r.lon);
            if (p[0] - centre[0]).hypot(p[1] - centre[1]) > tram::CORRIDOR_M * 0.95 {
                continue;
            }
            let d = sch::distance_to_lines([p[0] * k, p[1] * k], &runs);
            at_noon += usize::from(m == 12 * 60);
            if r.at_stop.is_some() {
                standing += 1;
                standing_worst = standing_worst.max(d);
            } else {
                ds.push((d, r.lat, r.lon));
            }
        }
    }
    ds.sort_by(|a, b| a.0.total_cmp(&b.0));
    let q = |f: f64| ds[((ds.len() - 1) as f64 * f) as usize].0;
    let worst = ds.last().unwrap();
    eprintln!(
        "F weekday 07:00-22:00, each minute: {} car-minutes between stops in the corridor and {standing} standing at a stop; {at_noon} cars there at 12:00; between stops, distance to a drawn rail: median {:.2} m, p95 {:.2} m, worst {:.2} m at {:.6},{:.6}; standing, worst {standing_worst:.2} m",
        ds.len(), q(0.5), q(0.95), worst.0, worst.1, worst.2
    );
    assert!(at_noon >= 1, "the F runs in the corridor at noon on a weekday");
    // the feed's shape and the map's track centreline are two surveys of one track:
    // the bound is the stop match tolerance the islands already use.
    assert!(worst.0 <= ts::MATCH_M, "an F car runs {:.2} m from every drawn rail", worst.0);
    assert!(standing_worst <= ts::MATCH_M, "an F car stands {standing_worst:.2} m from every drawn rail");
}

#[test]
fn a_routes_sign_reads_its_names_and_both_headsigns_from_the_feed() {
    let Some(z) = muni() else { return };
    let s = sch::route_sign(&z, "49").unwrap();
    assert_eq!(s.short, "49");
    assert!(!s.long.is_empty(), "routes.txt gives the 49 a long name");
    assert!(s.headsigns.iter().all(|h| !h.is_empty()), "both directions carry a headsign: {s:?}");
    assert_ne!(s.headsigns[0], s.headsigns[1], "the two directions go to different ends: {s:?}");
    assert!(sch::route_sign(&z, "no-such-route").is_err());
}
