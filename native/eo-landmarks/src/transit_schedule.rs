//! Where a line's vehicles are at the clock's instant, from the operator's
//! timetable feed (VH6's truth step: no vehicle is drawn from it yet).
//!
//! What (cited, GTFS reference, gtfs.org/schedule/reference):
//! * A trip runs on a date when its `service_id`'s `calendar.txt` row covers
//!   the weekday and the date range, less `calendar_dates.txt` exception 2 and
//!   plus exception 1. Times may pass 24:00:00 (a trip of the service day
//!   before), so a clock instant also reads the day before at +24 h.
//! * A trip's vehicle stands at a stop from `arrival_time` to
//!   `departure_time`, and between two stops it is placed by time along the
//!   trip's shape, between the two calls' `shape_dist_traveled`. The feed
//!   gives no speed profile between timepoints, so the place between stops is
//!   the timetable's own linear reading; at a stop it is exact.
//!
//! The feed is read at run time from the transit feeds folder
//! (`transit_stops::feeds_root`), never copied into a tracked file: one
//! operator's licence is revocable and cannot be sublicensed.

use crate::transit_stops::{csv, csv_fields, Zip};
use anyhow::{Context, Result};
use std::collections::{HashMap, HashSet};
use std::path::Path;

/// One call of a trip at a stop.
#[derive(Clone, Debug, PartialEq)]
pub struct Call {
    pub stop_id: String,
    /// Seconds after the service day's noon minus 12 h (GTFS time), may pass 86 400.
    pub arrival: u32,
    pub departure: u32,
    /// Along the trip's shape, in the feed's own unit.
    pub dist: f64,
}

/// One trip of the line.
#[derive(Clone, Debug, PartialEq)]
pub struct Trip {
    pub trip_id: String,
    pub service_id: String,
    pub direction: u8,
    pub shape_id: String,
    pub headsign: String,
    pub calls: Vec<Call>,
}

/// One point of a shape: latitude, longitude, distance along it (the feed's unit).
pub type ShapePoint = (f64, f64, f64);

/// A vehicle of the line at an instant.
#[derive(Clone, Debug, PartialEq)]
pub struct Running {
    pub trip_id: String,
    pub direction: u8,
    pub headsign: String,
    pub lat: f64,
    pub lon: f64,
    /// Compass heading of travel, degrees (0 north, 90 east).
    pub heading: f64,
    /// The stop it stands at, if it is between its arrival and departure there.
    pub at_stop: Option<String>,
}

/// One route's timetable.
#[derive(Clone, Debug, Default)]
pub struct Schedule {
    pub route: String,
    pub trips: Vec<Trip>,
    pub shapes: HashMap<String, Vec<ShapePoint>>,
    /// The route's stops: id to (lat, lon).
    pub stops: HashMap<String, (f64, f64)>,
    /// service_id to (Monday..Sunday, start yyyymmdd, end yyyymmdd).
    calendar: HashMap<String, ([bool; 7], u32, u32)>,
    /// (service_id, yyyymmdd) to 1 added, 2 removed.
    exceptions: HashMap<(String, u32), u8>,
}

/// GTFS time "H:MM:SS" (hours may pass 23) to seconds.
pub fn parse_time(s: &str) -> Option<u32> {
    let mut it = s.trim().split(':');
    let h: u32 = it.next()?.trim().parse().ok()?;
    let m: u32 = it.next()?.parse().ok()?;
    let sec: u32 = it.next()?.parse().ok()?;
    if m >= 60 || sec >= 60 || it.next().is_some() { return None; }
    h.checked_mul(3600)?.checked_add(m * 60 + sec)
}

/// Days since 1970-01-01 of a yyyymmdd date (proleptic Gregorian).
pub fn days(date: u32) -> i64 {
    let (y, m, d) = ((date / 10000) as i64, ((date / 100) % 100) as i64, (date % 100) as i64);
    let y = if m <= 2 { y - 1 } else { y };
    let era = y.div_euclid(400);
    let yoe = y - era * 400;
    let mp = (m + 9) % 12;
    let doy = (153 * mp + 2) / 5 + d - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146_097 + doe - 719_468
}

/// The yyyymmdd date of a day count since 1970-01-01.
pub fn date_of(days: i64) -> u32 {
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = yoe + era * 400 + i64::from(m <= 2);
    (y * 10000 + m * 100 + d) as u32
}

/// Monday 0 .. Sunday 6 of a yyyymmdd date (1970-01-01 was a Thursday).
pub fn weekday(date: u32) -> usize {
    (days(date) + 3).rem_euclid(7) as usize
}

/// Great-circle-free local distance, m, between two nearby points (equirectangular; the
/// shapes' points are metres apart).
pub fn metres(a: (f64, f64), b: (f64, f64)) -> f64 {
    let k = std::f64::consts::PI / 180.0;
    let r = 6_371_008.8;
    let x = (b.1 - a.1) * k * ((a.0 + b.0) * 0.5 * k).cos();
    let y = (b.0 - a.0) * k;
    r * x.hypot(y)
}

impl Schedule {
    /// The route whose `route_short_name` is `short` in the feed `zip`.
    pub fn load(zip: &Path, short: &str) -> Result<Self> {
        let z = Zip::open(zip)?;
        let name = zip.display().to_string();
        let col = |idx: &HashMap<String, usize>, k: &str| idx.get(k).copied().with_context(|| format!("{name}: no column {k}"));
        let routes_txt = z.text("routes.txt")?;
        let (ri, rows) = csv(&routes_txt);
        let (r_id, r_short) = (col(&ri, "route_id")?, col(&ri, "route_short_name")?);
        let route_ids: HashSet<String> = rows.filter(|r| r.get(r_short).map(|s| s.trim()) == Some(short)).map(|r| r[r_id].trim().to_string()).collect();
        anyhow::ensure!(!route_ids.is_empty(), "{name}: no route {short}");
        let trips_txt = z.text("trips.txt")?;
        let (ti, rows) = csv(&trips_txt);
        let (t_route, t_service, t_trip, t_dir, t_shape) = (col(&ti, "route_id")?, col(&ti, "service_id")?, col(&ti, "trip_id")?, col(&ti, "direction_id")?, col(&ti, "shape_id")?);
        let t_head = ti.get("trip_headsign").copied();
        let mut trips: Vec<Trip> = rows
            .filter(|r| route_ids.contains(r[t_route].trim()))
            .map(|r| Trip {
                trip_id: r[t_trip].trim().to_string(),
                service_id: r[t_service].trim().to_string(),
                direction: r[t_dir].trim().parse().unwrap_or(0),
                shape_id: r[t_shape].trim().to_string(),
                headsign: t_head.and_then(|h| r.get(h)).map(|h| h.trim().to_string()).unwrap_or_default(),
                calls: vec![],
            })
            .collect();
        let index: HashMap<String, usize> = trips.iter().enumerate().map(|(i, t)| (t.trip_id.clone(), i)).collect();
        let st_txt = z.text("stop_times.txt")?;
        let mut lines = st_txt.lines();
        let head = csv_fields(lines.next().unwrap_or_default().trim_start_matches('\u{feff}'));
        let at = |k: &str| head.iter().position(|h| h.trim() == k).with_context(|| format!("{name}: stop_times.txt has no {k}"));
        let (s_trip, s_arr, s_dep, s_stop, s_seq, s_dist) = (at("trip_id")?, at("arrival_time")?, at("departure_time")?, at("stop_id")?, at("stop_sequence")?, at("shape_dist_traveled")?);
        let mut seqs: HashMap<usize, Vec<(u32, Call)>> = HashMap::new();
        for l in lines {
            // stop_times rows carry no quoted commas in these columns; split plainly for speed.
            let f: Vec<&str> = l.split(',').collect();
            let Some(&i) = f.get(s_trip).and_then(|t| index.get(t.trim())) else { continue };
            let get = |c: usize| f.get(c).map(|s| s.trim()).unwrap_or("");
            let (Some(arr), Some(dep)) = (parse_time(get(s_arr)), parse_time(get(s_dep))) else {
                anyhow::bail!("{name}: trip {} has a call with no time (untimed calls are not read)", trips[i].trip_id)
            };
            let dist: f64 = get(s_dist).parse().with_context(|| format!("{name}: trip {} has a call with no shape_dist_traveled", trips[i].trip_id))?;
            seqs.entry(i).or_default().push((get(s_seq).parse().unwrap_or(0), Call { stop_id: get(s_stop).to_string(), arrival: arr, departure: dep, dist }));
        }
        for (i, mut v) in seqs {
            v.sort_by_key(|c| c.0);
            trips[i].calls = v.into_iter().map(|c| c.1).collect();
        }
        trips.retain(|t| t.calls.len() >= 2);
        let shape_ids: HashSet<&str> = trips.iter().map(|t| t.shape_id.as_str()).collect();
        let sh_txt = z.text("shapes.txt")?;
        let (hi, rows) = csv(&sh_txt);
        let (h_id, h_lat, h_lon, h_seq, h_dist) = (col(&hi, "shape_id")?, col(&hi, "shape_pt_lat")?, col(&hi, "shape_pt_lon")?, col(&hi, "shape_pt_sequence")?, col(&hi, "shape_dist_traveled")?);
        let mut raw: HashMap<String, Vec<(u32, ShapePoint)>> = HashMap::new();
        for r in rows {
            if !shape_ids.contains(r[h_id].trim()) {
                continue;
            }
            let p = (r[h_lat].trim().parse()?, r[h_lon].trim().parse()?, r[h_dist].trim().parse().with_context(|| format!("{name}: shape {} has a point with no shape_dist_traveled", r[h_id]))?);
            raw.entry(r[h_id].trim().to_string()).or_default().push((r[h_seq].trim().parse()?, p));
        }
        let shapes: HashMap<String, Vec<ShapePoint>> = raw
            .into_iter()
            .map(|(k, mut v)| {
                v.sort_by_key(|p| p.0);
                (k, v.into_iter().map(|p| p.1).collect())
            })
            .collect();
        let called: HashSet<&str> = trips.iter().flat_map(|t| t.calls.iter().map(|c| c.stop_id.as_str())).collect();
        let stops_txt = z.text("stops.txt")?;
        let (si, rows) = csv(&stops_txt);
        let (s_id, s_lat, s_lon) = (col(&si, "stop_id")?, col(&si, "stop_lat")?, col(&si, "stop_lon")?);
        let stops = rows.filter(|r| called.contains(r[s_id].trim())).filter_map(|r| Some((r[s_id].trim().to_string(), (r[s_lat].trim().parse().ok()?, r[s_lon].trim().parse().ok()?)))).collect();
        Ok(Schedule { route: short.to_string(), trips, shapes, stops, ..Self::calendar_from(&z, &name)? })
    }

    fn calendar_from(z: &Zip, name: &str) -> Result<Self> {
        let col = |idx: &HashMap<String, usize>, k: &str| idx.get(k).copied().with_context(|| format!("{name}: no column {k}"));
        let cal_txt = z.text("calendar.txt").unwrap_or_default();
        let (ci, rows) = csv(&cal_txt);
        let mut calendar = HashMap::new();
        if !cal_txt.is_empty() {
            let days_cols = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"].iter().map(|d| col(&ci, d)).collect::<Result<Vec<usize>>>()?;
            let (c_id, c_start, c_end) = (col(&ci, "service_id")?, col(&ci, "start_date")?, col(&ci, "end_date")?);
            for r in rows {
                let mut on = [false; 7];
                for (k, c) in days_cols.iter().enumerate() {
                    on[k] = r.get(*c).map(|v| v.trim()) == Some("1");
                }
                let id = r.get(c_id).context("missing calendar service")?.trim();
                let start = r.get(c_start).context("missing calendar start")?.trim().parse()?;
                let end = r.get(c_end).context("missing calendar end")?.trim().parse()?;
                calendar.insert(id.to_string(), (on, start, end));
            }
        }
        let cd_txt = z.text("calendar_dates.txt").unwrap_or_default();
        let mut exceptions = HashMap::new();
        if !cd_txt.is_empty() {
            let (di, rows) = csv(&cd_txt);
            let (d_id, d_date, d_type) = (col(&di, "service_id")?, col(&di, "date")?, col(&di, "exception_type")?);
            for r in rows {
                let id = r.get(d_id).context("missing calendar exception service")?.trim();
                let date = r.get(d_date).context("missing calendar exception date")?.trim().parse()?;
                let kind = r.get(d_type).context("missing calendar exception")?.trim().parse()?;
                exceptions.insert((id.to_string(), date), kind);
            }
        }
        Ok(Schedule { calendar, exceptions, ..Default::default() })
    }

    /// Whether the service runs on the yyyymmdd date.
    pub fn runs_on(&self, service_id: &str, date: u32) -> bool {
        match self.exceptions.get(&(service_id.to_string(), date)) {
            Some(1) => return true,
            Some(2) => return false,
            _ => {}
        }
        self.calendar.get(service_id).is_some_and(|(on, a, b)| (*a..=*b).contains(&date) && on[weekday(date)])
    }

    /// The trips of the service day `date`.
    pub fn trips_on(&self, date: u32) -> impl Iterator<Item = &Trip> {
        self.trips.iter().filter(move |t| self.runs_on(&t.service_id, date))
    }

    /// The point and compass heading `dist` along a shape (clamped to its ends).
    pub fn along(&self, shape_id: &str, dist: f64) -> Option<(f64, f64, f64)> {
        let s = self.shapes.get(shape_id)?;
        let heading = |a: &ShapePoint, b: &ShapePoint| {
            let k = std::f64::consts::PI / 180.0;
            let x = (b.1 - a.1) * ((a.0 + b.0) * 0.5 * k).cos();
            x.atan2(b.0 - a.0).to_degrees().rem_euclid(360.0)
        };
        let i = s.windows(2).position(|w| dist <= w[1].2).unwrap_or(s.len().saturating_sub(2));
        let (a, b) = (s.get(i)?, s.get(i + 1)?);
        let t = if b.2 > a.2 { ((dist - a.2) / (b.2 - a.2)).clamp(0.0, 1.0) } else { 0.0 };
        Some((a.0 + (b.0 - a.0) * t, a.1 + (b.1 - a.1) * t, heading(a, b)))
    }

    /// Where a trip's vehicle is `secs` into its service day, if it is running.
    pub fn place(&self, trip: &Trip, secs: u32) -> Option<Running> {
        let (first, last) = (trip.calls.first()?, trip.calls.last()?);
        if secs < first.arrival || secs > last.departure {
            return None;
        }
        let (dist, at_stop) = match trip.calls.iter().find(|c| (c.arrival..=c.departure).contains(&secs)) {
            Some(c) => (c.dist, Some(c.stop_id.clone())),
            None => {
                let w = trip.calls.windows(2).find(|w| w[0].departure < secs && secs < w[1].arrival)?;
                let t = (secs - w[0].departure) as f64 / (w[1].arrival - w[0].departure) as f64;
                (w[0].dist + (w[1].dist - w[0].dist) * t, None)
            }
        };
        let (lat, lon, heading) = self.along(&trip.shape_id, dist)?;
        Some(Running { trip_id: trip.trip_id.clone(), direction: trip.direction, headsign: trip.headsign.clone(), lat, lon, heading, at_stop })
    }

    /// Every vehicle of the line running at the local clock instant `secs`
    /// (0..86 400) of the yyyymmdd date: that day's trips, and the day
    /// before's trips that run past midnight.
    pub fn running(&self, date: u32, secs: u32) -> Vec<Running> {
        let before = date_of(days(date) - 1);
        let mut out: Vec<Running> = self.trips_on(date).filter_map(|t| self.place(t, secs)).collect();
        out.extend(self.trips_on(before).filter_map(|t| self.place(t, secs + 86_400)));
        out.sort_by(|a, b| a.trip_id.cmp(&b.trip_id));
        out
    }
}

/// Operator calls in the city's horizontal frame. Unlike a road transit
/// shape, these never position the vehicle between stops. The game's
/// directional running rails own that path. The BART archive, for example,
/// omits all stop shape distances.
pub struct RailTrip {
    pub id: String,
    pub service: String,
    pub line: String,
    pub headsign: String,
    pub stops: Vec<RailCall>,
}

#[derive(Clone, Copy, Debug)]
pub struct RailCall {
    pub xz: [f64; 2],
    pub arrival: u32,
    pub departure: u32,
}

/// Load all three local rail families in one pass per archive and always
/// leave the original GTFS zip in its external data directory.
pub fn rail_calls(
    zip: &Path,
    frame: crate::transit_stops::Frame,
) -> Result<(Schedule, Vec<RailTrip>)> {
    let name = zip.display().to_string();
    let z = Zip::open(zip)?;
    let calendar = Schedule::calendar_from(&z, &name)?;
    let col = |idx: &HashMap<String, usize>, k: &str| {
        idx.get(k)
            .copied()
            .with_context(|| format!("{name}: no column {k}"))
    };
    let routes = z.text("routes.txt")?;
    let (cols, rows) = csv(&routes);
    let id = col(&cols, "route_id")?;
    let kind = col(&cols, "route_type")?;
    let short = col(&cols, "route_short_name")?;
    let mut routes_by_id = HashMap::new();
    for row in rows {
        let line = match row.get(kind).map(|s| s.trim()) {
            Some("0") => row.get(short).context("missing route name")?.trim(),
            Some("1") => "BART",
            Some("2") => "Caltrain",
            _ => continue,
        };
        routes_by_id.insert(
            row.get(id).context("missing route id")?.trim().to_owned(),
            line.to_owned(),
        );
    }
    let trips = z.text("trips.txt")?;
    let (cols, rows) = csv(&trips);
    let route = col(&cols, "route_id")?;
    let trip = col(&cols, "trip_id")?;
    let service = col(&cols, "service_id")?;
    let head = cols.get("trip_headsign");
    let mut indexes = HashMap::new();
    let mut schedules = vec![];
    for row in rows {
        let Some(line) = row.get(route).and_then(|r| routes_by_id.get(r.trim())) else {
            continue;
        };
        let id = row.get(trip).context("missing trip id")?.trim().to_owned();
        let service = row
            .get(service)
            .context("missing service id")?
            .trim()
            .to_owned();
        let headsign = head
            .and_then(|i| row.get(*i))
            .map(|v| v.trim().to_owned())
            .unwrap_or_default();
        anyhow::ensure!(
            indexes.insert(id.clone(), schedules.len()).is_none(),
            "duplicate trip id {id}"
        );
        schedules.push(RailTrip {
            id,
            service,
            line: line.clone(),
            headsign,
            stops: Vec::new(),
        });
    }

    let stops = z.text("stops.txt")?;
    let (cols, rows) = csv(&stops);
    let id = col(&cols, "stop_id")?;
    let lat = col(&cols, "stop_lat")?;
    let lon = col(&cols, "stop_lon")?;
    let coords: HashMap<String, [f64; 2]> = rows
        .filter_map(|row| {
            let xy = frame.plan(
                row.get(lat)?.trim().parse().ok()?,
                row.get(lon)?.trim().parse().ok()?,
            );
            xy.into_iter()
                .all(f64::is_finite)
                .then_some((row.get(id)?.trim().to_string(), xy))
        })
        .collect();

    let times = z.text("stop_times.txt")?;
    let (cols, _) = csv(&times);
    let trip = col(&cols, "trip_id")?;
    let stop = col(&cols, "stop_id")?;
    let seq = col(&cols, "stop_sequence")?;
    let arr = col(&cols, "arrival_time")?;
    let dep = col(&cols, "departure_time")?;
    let mut calls = vec![Vec::new(); schedules.len()];
    for line in times.lines().skip(1) {
        // Muni's file is predominantly bus calls. Avoid allocating their
        // fields. Handle quoting with the same CSV reader as the other tables.
        let row;
        let simple = line.split(',');
        let quoted = line.contains('"');
        let get = if quoted {
            row = csv_fields(line);
            Some(row.as_slice())
        } else {
            None
        };
        let field = |i: usize| match get {
            Some(rows) => rows.get(i).map(|s| s.trim()),
            None => simple.clone().nth(i).map(str::trim),
        };
        let Some(&index) = field(trip).and_then(|id| indexes.get(id)) else {
            continue;
        };
        let sequence = field(seq)
            .and_then(|v| v.parse::<u32>().ok())
            .context("bad rail stop sequence")?;
        let xz = *field(stop)
            .and_then(|id| coords.get(id))
            .context("no rail stop position")?;
        let arrival = field(arr)
            .and_then(parse_time)
            .context("bad rail arrival time")?;
        let departure = field(dep)
            .and_then(parse_time)
            .context("bad rail departure time")?;
        calls[index].push((
            sequence,
            RailCall {
                xz,
                arrival,
                departure,
            },
        ));
    }
    for (trip, mut seqs) in schedules.iter_mut().zip(calls) {
        seqs.sort_unstable_by_key(|&(seq, _)| seq);
        trip.stops = seqs.into_iter().map(|(_, call)| call).collect();
    }
    schedules.retain(|trip| trip.stops.len() >= 2);
    Ok((calendar, schedules))
}

/// What a route's vehicles show on their destination sign, from the feed
/// (`--bus-sign`): the route's `route_short_name` and `route_long_name`, and
/// per `direction_id` (0, 1) the `trip_headsign` most of its trips carry.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct RouteSign {
    pub short: String,
    pub long: String,
    pub headsigns: [String; 2],
}

/// The destination sign of the route whose `route_short_name` is `short` in
/// the feed `zip` (routes.txt and trips.txt only).
pub fn route_sign(zip: &Path, short: &str) -> Result<RouteSign> {
    let z = Zip::open(zip)?;
    let name = zip.display().to_string();
    let col = |idx: &HashMap<String, usize>, k: &str| idx.get(k).copied().with_context(|| format!("{name}: no column {k}"));
    let routes_txt = z.text("routes.txt")?;
    let (ri, rows) = csv(&routes_txt);
    let (r_id, r_short, r_long) = (col(&ri, "route_id")?, col(&ri, "route_short_name")?, col(&ri, "route_long_name")?);
    let mut long = String::new();
    let mut ids = HashSet::new();
    for r in rows.filter(|r| r.get(r_short).map(|s| s.trim()) == Some(short)) {
        ids.insert(r[r_id].trim().to_string());
        if long.is_empty() {
            long = r.get(r_long).map(|s| s.trim().to_string()).unwrap_or_default();
        }
    }
    anyhow::ensure!(!ids.is_empty(), "{name}: no route {short}");
    let trips_txt = z.text("trips.txt")?;
    let (ti, rows) = csv(&trips_txt);
    let (t_route, t_dir, t_head) = (col(&ti, "route_id")?, col(&ti, "direction_id")?, col(&ti, "trip_headsign")?);
    let mut counts: [HashMap<String, usize>; 2] = [HashMap::new(), HashMap::new()];
    for r in rows.filter(|r| ids.contains(r[t_route].trim())) {
        let d = usize::from(r[t_dir].trim() == "1");
        *counts[d].entry(r[t_head].trim().to_string()).or_default() += 1;
    }
    // the most trips; a tie goes to the name first in order, so the choice is the same every run.
    let pick = |m: &HashMap<String, usize>| m.iter().max_by(|a, b| a.1.cmp(b.1).then(b.0.cmp(a.0))).map(|(k, _)| k.clone()).unwrap_or_default();
    Ok(RouteSign { short: short.to_string(), long, headsigns: [pick(&counts[0]), pick(&counts[1])] })
}

/// The nearest distance, m, from a plan point to a set of plan polylines.
pub fn distance_to_lines(p: [f64; 2], lines: &[(u64, Vec<[f64; 2]>)]) -> f64 {
    let mut best = f64::INFINITY;
    for (_, l) in lines {
        for w in l.windows(2) {
            let (a, b) = (w[0], w[1]);
            let (dx, dz) = (b[0] - a[0], b[1] - a[1]);
            let len2 = dx * dx + dz * dz;
            let t = if len2 > 0.0 { (((p[0] - a[0]) * dx + (p[1] - a[1]) * dz) / len2).clamp(0.0, 1.0) } else { 0.0 };
            best = best.min((p[0] - a[0] - dx * t).hypot(p[1] - a[1] - dz * t));
        }
    }
    best
}
