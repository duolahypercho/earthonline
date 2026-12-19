//! Optional published rail timetables. Read external feeds once, align
//! against directed running rails, then dispatch trains into free slots.
//! Weather and rendering never advance this clock.
use super::Line;
use anyhow::{Context, Result, ensure};
use eo_landmarks::{
    trains::Route,
    transit_schedule::{self as gtfs, RailTrip},
    transit_stops,
};
use eo_sim::rail::{Run, State, TimedStop};
use std::collections::{HashMap, HashSet};

pub(super) fn install(lines: &mut [Line]) {
    for line in lines.iter_mut() {
        let half = line.cars.iter().sum::<f64>() * 0.5;
        line.service
            .set_approaches(half, line.path.d.last().unwrap() - half);
    }
    let args = std::env::args().collect::<Vec<_>>();
    let Some(i) = args
        .iter()
        .rposition(|arg| arg == "--rail-schedule" || arg == "--no-rail-schedule")
    else {
        return;
    };
    if args[i] == "--no-rail-schedule" {
        return;
    }
    let spec = args.get(i + 1).map(String::as_str).unwrap_or_default();
    match install_at(lines, spec) {
        Ok(n) => eprintln!(
            "rail schedule: {spec} Pacific time, {n}/{} directed lines on published service. Others use game intervals.",
            lines.len()
        ),
        Err(e) => eprintln!("rail schedule: {e:#}. Using the repeating game timetable."),
    }
}

/// A trip held for a passenger remains at its actual terminal. Exclude
/// its non-boarding movement so its cab cannot appear twice on the line.
pub(super) fn movements(
    line: &Line,
    time: f64,
    retained: Option<i64>,
) -> impl Iterator<Item = (i64, State)> + '_ {
    let parked = retained
        .filter(|&id| line.service.trip(time, id).is_none())
        .map(|id| (id, line.sample_or_terminus(time, id)));
    line.service.movements(time, retained).chain(parked)
}

/// The operator archives use Pacific time. GTFS anchors a date at local
/// noon minus twelve hours. Since 2007 California observes daylight time
/// from the second Sunday in March until the first Sunday in November.
fn daylight(date: u32) -> (u32, u32) {
    let first_sunday = |month: u32| {
        let first = date / 10000 * 10000 + month * 100 + 1;
        first + (6 - gtfs::weekday(first) as u32)
    };
    (first_sunday(3) + 7, first_sunday(11))
}

fn midnight(date: u32) -> i64 {
    let (spring, autumn) = daylight(date);
    let west = if (spring..autumn).contains(&date) {
        7
    } else {
        8
    };
    gtfs::days(date) * 86400 + west * 3600
}

fn epoch(spec: &str) -> Result<(u32, i64)> {
    let (date, clock) = spec.split_once('@').context("expected YYYYMMDD@HH:MM")?;
    ensure!(
        date.len() == 8
            && date.bytes().all(|b| b.is_ascii_digit())
            && clock.len() == 5
            && clock.as_bytes()[2] == b':'
            && clock
                .bytes()
                .enumerate()
                .all(|(i, b)| i == 2 || b.is_ascii_digit()),
        "expected YYYYMMDD@HH:MM"
    );
    let date = date.parse::<u32>()?;
    let seconds = gtfs::parse_time(&format!("{clock}:00")).context("invalid Pacific time")?;
    ensure!(
        seconds < 86400 && date >= 20070101 && gtfs::date_of(gtfs::days(date)) == date,
        "invalid Pacific date or time"
    );
    let (spring, autumn) = daylight(date);
    ensure!(
        date != spring || !(7200..10800).contains(&seconds),
        "Pacific spring clock skips 02:00 through 02:59"
    );
    // Resolve an ambiguous November 01:xx to the first occurrence.
    let shift = if date == spring && seconds < 7200 {
        3600
    } else if date == autumn && seconds < 7200 {
        -3600
    } else {
        0
    };
    Ok((date, midnight(date) + i64::from(seconds) + shift))
}

/// Match GTFS stops to the route centres in travel order. In particular
/// the physical direction of T, BART and Caltrain cannot be inferred from
/// the integer direction_id. Two poles at one terminus form a single call.
fn aligned(path: &Route, trip: &RailTrip) -> Option<(f64, Vec<TimedStop>)> {
    // Capture radius in the *unscaled* source frame. A stop point can
    // refer to a long platform's far end, or to a street corner. The
    // measured maximum discrepancies for the principal patterns in the
    // local snapshots are 24 m, 212 m and 142 m respectively.
    let max = match path.line.as_str() {
        "BART" => 100.,
        "Caltrain" => 250.,
        _ => 160.,
    };
    let mut matched = Vec::<TimedStop>::new();
    let mut error = 0.;
    let mut outside = false;
    for call in &trip.stops {
        let (stop, d) = path
            .stops
            .iter()
            .enumerate()
            .map(|(index, s)| {
                let [x, z] = path.points[s.index];
                (index, (x - call.xz[0]).hypot(z - call.xz[1]))
            })
            .min_by(|a, b| a.1.total_cmp(&b.1))?;
        if d > max {
            // Cropping a regional train at the city boundary is fine.
            // Never join separated portions of a route across a gap.
            outside |= !matched.is_empty();
            continue;
        }
        if outside {
            return None;
        }
        if let Some(prev) = matched.last_mut() {
            if prev.stop > stop {
                return None;
            }
            if prev.stop == stop {
                prev.departure = prev.departure.max(call.departure as f64);
                continue;
            }
        }
        matched.push(TimedStop {
            stop,
            arrival: call.arrival as f64,
            departure: call.departure as f64,
        });
        error += d;
    }
    (matched.len() >= 2).then_some((error, matched))
}

struct Departure {
    line: usize,
    run: Run,
    order: f64,
}

/// Coincident mapped ways are shared by multiple Muni services. A point
/// is reserved from the front of a train entering to the tail clearing.
/// Rail families on different vertical levels cannot block one another.
#[derive(Clone, Copy, Eq, PartialEq, Hash)]
struct Block(usize, i32, i32);

fn sections(line: &Line) -> Vec<(Block, f64)> {
    let mut out = vec![];
    for (i, pair) in line.r.points.windows(2).enumerate() {
        let a = line.path.d[i];
        let b = line.path.d[i + 1];
        let n = ((b - a) / 24.).ceil().max(1.) as usize;
        for j in 0..n {
            let q = j as f64 / n as f64;
            let coordinate = |axis: usize| {
                ((pair[0][axis] + (pair[1][axis] - pair[0][axis]) * q) * 100.).round() as i32
            };
            out.push((
                Block(line.tier(), coordinate(0), coordinate(1)),
                a + (b - a) * q,
            ));
        }
    }
    out
}

/// Request all conflicting intervals together before leaving the first
/// station. A late train cannot overlap an earlier reservation. Waiting
/// shifts the entire trip, including every passenger and platform event.
fn reserve(book: &mut HashMap<Block, Vec<(f64, f64)>>, windows: &[(Block, f64, f64)]) -> f64 {
    let mut delay = 0.;
    loop {
        let old = delay;
        for &(key, a, b) in windows {
            let Some(slots) = book.get(&key) else {
                continue;
            };
            let i = slots.partition_point(|&(_, end)| end <= a + delay);
            if let Some(&(start, end)) = slots.get(i)
                && start < b + delay
            {
                delay = end - a + 0.001;
            }
        }
        if delay == old {
            break;
        }
    }
    for &(key, a, b) in windows {
        let slots = book.entry(key).or_default();
        let i = slots.partition_point(|&(start, _)| start <= a + delay);
        slots.insert(i, (a + delay, b + delay));
    }
    delay
}

fn dispatch(lines: &mut [Line], mut pending: Vec<Departure>) -> usize {
    pending.sort_by(|a, b| {
        a.order
            .total_cmp(&b.order)
            .then_with(|| a.run.id.cmp(&b.run.id))
    });
    let markers = lines.iter().map(sections).collect::<Vec<_>>();
    let mut book = HashMap::new();
    let mut runs = lines.iter().map(|_| vec![]).collect::<Vec<_>>();
    let mut windows = vec![];
    for mut d in pending {
        let line = &lines[d.line];
        // Add a half-section at either end, covering the gap between
        // adjacent markers even if the two trains have different lengths.
        let margin = line.cars.iter().sum::<f64>() * 0.5 + 12.;
        windows.clear();
        windows.extend(markers[d.line].iter().filter_map(|&(key, s)| {
            let (a, b) = d.run.occupation(s, margin)?;
            Some((key, a, b))
        }));
        let delay = reserve(&mut book, &windows);
        d.run.delay(delay);
        runs[d.line].push(d.run);
    }
    let mut installed = 0;
    for (line, runs) in lines.iter_mut().zip(runs) {
        if runs.is_empty() {
            continue;
        }
        installed += 1;
        eprintln!(
            "rail schedule: {} [{}] {} trips",
            line.r.line,
            line.r.direction,
            runs.len()
        );
        line.service.install(runs);
    }
    installed
}

pub(super) fn install_at(lines: &mut [Line], spec: &str) -> Result<usize> {
    let (date, zero) = epoch(spec)?;
    let paths = eo_data::DataPaths::discover()?;
    let feeds = transit_stops::feed_zips(&transit_stops::feeds_root(&paths.repo_root));
    ensure!(
        !feeds.is_empty(),
        "no feeds in external/gtfs or EO_GTFS_ROOT"
    );
    let (frame, _) = transit_stops::platforms()?;
    let mut pending = Vec::new();
    let mut seen = HashSet::new();
    let mut valid = HashSet::new();
    for zip in feeds {
        let (calendar, trips) = match gtfs::rail_calls(&zip, frame) {
            Ok(data) => data,
            Err(e) => {
                eprintln!("rail schedule: {} skipped: {e:#}", zip.display());
                continue;
            }
        };
        // Resolve the preceding service day as well as the following
        // midnight. Do not invent repeats outside the published window.
        let mut dates = HashMap::new();
        for trip in &trips {
            let Some((index, _, matched)) = lines
                .iter()
                .enumerate()
                .filter(|(_, line)| line.r.line == trip.line)
                .filter_map(|(i, line)| aligned(line.r, trip).map(|(err, calls)| (i, err, calls)))
                .max_by(|a, b| a.2.len().cmp(&b.2.len()).then_with(|| b.1.total_cmp(&a.1)))
            else {
                continue;
            };
            let line = &lines[index];
            let days = dates.entry(trip.service.as_str()).or_insert_with(|| {
                (-1..=1)
                    .map(|d| gtfs::date_of(gtfs::days(date) + d))
                    .filter(|&day| calendar.runs_on(&trip.service, day))
                    .collect::<Vec<_>>()
            });
            let market = line.r.stops.iter().position(|s| s.name == "Embarcadero");
            for &day in days.iter() {
                let start = (midnight(day) - zero) as f64;
                let id = format!("{}/{day}/{}", trip.line, trip.id);
                if seen.contains(&id) {
                    continue;
                }
                let stops = matched
                    .iter()
                    .map(|s| TimedStop {
                        stop: s.stop,
                        arrival: start + s.arrival,
                        departure: start + s.departure,
                    })
                    .collect::<Vec<_>>();
                let Some(run) = line.service.plan(id.clone(), trip.headsign.clone(), &stops) else {
                    continue;
                };
                if day == date {
                    valid.insert(index);
                }
                seen.insert(id);
                let order = market
                    .and_then(|stop| run.call(stop))
                    .map_or(run.start(), |(t, _)| t);
                pending.push(Departure {
                    line: index,
                    run,
                    order,
                });
            }
        }
    }
    pending.retain(|d| valid.contains(&d.line));
    ensure!(!pending.is_empty(), "no matched rail service on {date}");
    Ok(dispatch(lines, pending))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::trains::{Datum, Ground, Library, Network, rail, routes};

    #[test]
    fn train_timetable_calendar_midnight_and_pacific_clock() {
        assert_eq!(epoch("20261202@00:00").unwrap().1, midnight(20261202));
        assert_eq!(
            epoch("20260308@03:00").unwrap().1 - epoch("20260308@01:59").unwrap().1,
            60
        );
        assert_eq!(
            epoch("20261101@02:00").unwrap().1 - epoch("20261101@01:59").unwrap().1,
            3660
        );
        assert!(epoch("20260308@02:00").is_err());
        assert!(epoch("20260300@09:00").is_err());
        assert!(epoch("20260301@09:60").is_err());
        assert!(epoch("20260301@+9:15").is_err());
    }

    #[test]
    fn train_timetable_holds_until_both_sections_clear() {
        let mut ledger = HashMap::new();
        let a = Block(1, 0, 0);
        let b = Block(1, 1, 0);
        assert_eq!(reserve(&mut ledger, &[(a, 0., 4.), (b, 4., 8.)]), 0.);
        assert_eq!(reserve(&mut ledger, &[(a, 10., 14.), (b, 14., 18.)]), 0.);
        let wait = reserve(&mut ledger, &[(a, 3., 8.), (b, 5., 11.)]);
        assert!(wait >= 13.);
        for slots in ledger.values() {
            assert!(slots.windows(2).all(|w| w[0].1 <= w[1].0));
        }
    }

    fn rail_network() -> (Library, Network) {
        let root = eo_data::DataPaths::discover().unwrap().repo_root;
        let mut lib = Library::default();
        let models = rail::install(&mut lib, &root, None, true).unwrap();
        let deck = eo_landmarks::subway_deck::build_on_terrain(
            eo_landmarks::subway::station("Embarcadero").unwrap(),
            eo_landmarks::subway::dimensions().unwrap(),
            &|_, _| 0.,
        )
        .unwrap();
        let network = Network::from_routes(
            &mut lib,
            Ground::Flat,
            models,
            routes().unwrap(),
            &Datum::from_deck(&deck),
            None,
            true,
        )
        .unwrap();
        (lib, network)
    }

    #[test]
    fn train_timetable_track_ends_stream_and_only_one_consist_is_retained() {
        let (_, mut network) = rail_network();
        let mut approaches = 0;
        let mut calls = 0;
        for route in 0..network.lines.len() {
            let line = &network.lines[route];
            let service = &line.service;
            let half = line.cars.iter().sum::<f64>() * 0.5;
            let last = line.path.d.last().unwrap() - half;
            let (start, end) = service.trip_bounds(0).unwrap();
            for (t, edge, sign) in [(start, half, -1.), (end, last, 1.)] {
                let station = service.trip(t, 0).unwrap();
                let span = (edge - station.distance).abs();
                if span < 1. {
                    continue;
                }
                let sample = |now| {
                    movements(line, now, None)
                        .find(|&(id, _)| id == 0)
                        .map(|(_, s)| s)
                };
                let mut previous = station;
                let mut ticks = 0;
                while let Some(state) = sample(t + sign * (ticks + 1) as f64 / 20.) {
                    assert_eq!(state.doors, 0.);
                    assert_eq!(state.stop, station.stop);
                    assert!((half - 1e-6..=last + 1e-6).contains(&state.distance));
                    let step = (state.distance - previous.distance) * sign;
                    assert!((-1e-6..=27. / 20. + 1e-6).contains(&step));
                    previous = state;
                    ticks += 1;
                    assert!(ticks < 20 * 600);
                }
                assert!((previous.distance - edge).abs() < 0.01);
                let mut held = movements(line, t + sign, Some(0)).filter(|&(id, _)| id == 0);
                let (_, car) = held.next().unwrap();
                assert_eq!(
                    (car.distance, car.speed, car.doors),
                    (station.distance, 0., 1.)
                );
                assert!(held.next().is_none());
                approaches += 1;
            }
            let name = line.r.line.clone();
            let dir = line.r.direction;
            let mut selected = Some(0);
            for stop in 0..network.lines[route].service.calls.len() {
                let line = &network.lines[route];
                let (arrival, departure) = line.service.call_times(0, stop).unwrap();
                let time = (arrival + departure) / 2.;
                let on_board = line.service.trip(time, 0).unwrap();
                let expected = line.car(on_board, 0);
                let p = expected.pos;
                // Leave the render cells while the clock advances. Coming back
                // must give the same car pose as a rider who stayed onboard.
                let mut draw = Vec::new();
                network.append([30_000., 30_000., 0.], time - 30., &mut draw, None);
                assert!(draw.is_empty());
                network.append([p[0] as f64, p[2] as f64, 0.], time, &mut draw, None);
                assert_eq!(
                    draw.iter()
                        .filter(|a| a.pos == p
                            && a.model == expected.model
                            && a.rot == expected.rot)
                        .count(),
                    1
                );
                let eye = network
                    .follow(&name, dir, time, 0, &mut selected)
                    .unwrap()
                    .0;
                assert_eq!(selected, Some(0));
                assert!(eye.distance(p.into()) <= 4.3);
                calls += 1;
            }
        }
        assert_eq!(approaches, 30);
        assert_eq!(calls, 321);
    }

    #[test]
    fn train_timetable_published_calls_match_directed_tracks() {
        let root = eo_data::DataPaths::discover().unwrap().repo_root;
        let feeds = transit_stops::feed_zips(&transit_stops::feeds_root(&root));
        if !["bart", "muni", "caltrain"].iter().all(|op| {
            feeds.iter().any(|p| {
                p.parent()
                    .and_then(|p| p.file_name())
                    .is_some_and(|n| n == *op)
            })
        }) {
            eprintln!(
                "skipped: install optional BART, Muni and Caltrain GTFS archives to exercise published service"
            );
            return;
        }
        let (mut lib, mut network) = rail_network();
        assert_eq!(
            install_at(&mut network.lines, "20261202@09:00").unwrap(),
            16
        );
        super::super::signs::scheduled_labels(
            &mut network.lines,
            &mut lib.materials,
            &mut super::super::signs::Print::new(None, false),
            true,
        )
        .unwrap();
        let mut bart_departures = 0;
        for line in &network.lines {
            let s = &line.service;
            assert!(s.scheduled());
            let mut count = 0;
            let covered = (0..s.calls.len())
                .filter(|&i| s.next_arrival(0., i).is_some())
                .count();
            eprintln!(
                "{} {} served platforms {covered}/{}",
                line.r.line,
                line.r.direction,
                s.calls.len()
            );
            for (id, _) in s.trips(0.) {
                let (start, end) = s.trip_bounds(id).unwrap();
                let dest = line.readouts.destination(id, line.destination);
                assert_ne!(dest, line.destination);
                let lcd = |address: u32| lib.materials[(address & 0xffffff) as usize].params[3];
                assert_eq!(lcd(dest), lcd(line.destination));
                if line.r.line == "BART" {
                    bart_departures += 1;
                }
                assert!(start <= 0. && end >= 0.);
                for i in 0..s.calls.len() {
                    let Some((a, b)) = s.call_times(id, i) else {
                        continue;
                    };
                    let t = (a + b) * 0.5;
                    let state = s.trip(t, id).unwrap();
                    assert_eq!(state.stop, i);
                    assert_eq!(state.distance, s.calls[i].distance);
                    assert_eq!((state.speed, state.doors), (0., 1.));
                    assert_eq!(s.arrival_minutes(t, i), 0);
                    if line.mission_service.is_some()
                        && rail::mission_index(&line.r.stops[i].name).is_some()
                    {
                        let mut board = eo_agents::GpuAgent {
                            speed: i as f32,
                            ..Default::default()
                        };
                        line.readouts.update_board(&mut board, s, t);
                        assert_eq!(board.speed, 0.);
                        assert_eq!(board.steer, -((dest & 0xffffff) as f32 + 1.));
                    }
                }
                count += 1;
            }
            eprintln!(
                "{} {}: {} trips, {} active",
                line.r.line,
                line.r.direction,
                s.scheduled_count(),
                count
            );
            assert!(s.scheduled_count() > 2);
        }
        assert!(bart_departures > 0);
    }
}
