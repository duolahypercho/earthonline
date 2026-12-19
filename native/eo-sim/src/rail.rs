//! Train positioning from one absolute simulation time. The immutable calendar
//! contains only times, route indices and kinematic coefficients. Seeking and
//! streaming query the same path without an update loop or a second clock.
use std::sync::Arc;

#[derive(Debug, Clone)]
pub struct Service {
    /// Canonical all-stops pattern. Also used to place platforms and doors.
    pub calls: Vec<Call>,
    pub interval: f64,
    pub offset: f64,
    limit: f64,
    dwell: f64,
    acceleration: f64,
    approaches: [Motion; 2],
    consist_length: f64,
    timetable: Option<Arc<Timetable>>,
}

#[derive(Debug, Clone)]
pub struct Call {
    pub distance: f64,
    pub arrival: f64,
    departure: f64,
    stop: usize,
    onward: Motion,
}

/// A station-to-station movement, also used for empty running between
/// a platform and the end of its mapped track. Distance and its inverse
/// must agree so dispatch reserves exactly the path the player sees.
#[derive(Debug, Clone, Copy, Default)]
struct Motion {
    length: f64,
    seconds: f64,
    ramp: f64,
    acceleration: f64,
}

impl Motion {
    fn new(length: f64, acceleration: f64, limit: f64, available: f64) -> Self {
        if length <= 0. {
            return Self::default();
        }
        let fastest = (length / acceleration).sqrt().min(limit / acceleration);
        let minimum = fastest + length / (acceleration * fastest);
        let seconds = available.max(minimum);
        let ramp = if seconds == minimum {
            fastest
        } else {
            // Solve length = a * ramp * (seconds - ramp). Use the smaller
            // root, rationalised to avoid cancellation for a long coast.
            2. * length
                / acceleration
                / (seconds
                    + (seconds * seconds - 4. * length / acceleration)
                        .max(0.)
                        .sqrt())
        };
        Self {
            length,
            seconds,
            ramp,
            acceleration,
        }
    }

    fn sample(self, t: f64) -> (f64, f64) {
        let remaining = (self.seconds - t).max(0.);
        let speed = self.acceleration * t.max(0.).min(self.ramp).min(remaining);
        let distance = if t < self.ramp {
            0.5 * speed * t
        } else if remaining < self.ramp {
            self.length - 0.5 * speed * remaining
        } else {
            speed * (t - 0.5 * self.ramp)
        };
        (distance, speed)
    }

    fn crossing(self, distance: f64) -> f64 {
        if distance <= 0. {
            return 0.;
        }
        if distance >= self.length {
            return self.seconds;
        }
        let ramp_length = 0.5 * self.acceleration * self.ramp * self.ramp;
        let remaining = self.length - distance;
        if distance <= ramp_length {
            (2. * distance / self.acceleration).sqrt()
        } else if remaining <= ramp_length {
            self.seconds - (2. * remaining / self.acceleration).sqrt()
        } else {
            0.5 * self.ramp + distance / (self.acceleration * self.ramp)
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct State {
    pub distance: f64,
    pub speed: f64,
    pub doors: f64,
    pub stop: usize,
}

/// A platform on the aligned route, times relative to simulation zero.
#[derive(Clone, Copy, Debug)]
pub struct TimedStop {
    pub stop: usize,
    pub arrival: f64,
    pub departure: f64,
}

/// A single directed trip. The ID includes the operator and service date.
#[derive(Debug)]
pub struct Run {
    pub id: String,
    pub headsign: String,
    calls: Vec<Call>,
    approaches: [Motion; 2],
}

impl Run {
    pub fn start(&self) -> f64 {
        self.calls[0].arrival
    }

    pub fn end(&self) -> f64 {
        self.calls.last().unwrap().departure
    }

    pub fn delay(&mut self, delay: f64) {
        assert!(delay.is_finite() && delay >= 0.);
        for call in &mut self.calls {
            call.arrival += delay;
            call.departure += delay;
        }
    }

    pub fn call(&self, stop: usize) -> Option<(f64, f64)> {
        let i = self.calls.binary_search_by_key(&stop, |c| c.stop).ok()?;
        Some((self.calls[i].arrival, self.calls[i].departure))
    }

    /// [start, end] of occupancy for a train that extends 'margin' in each
    /// direction from the sampled centre. Used while dispatching, never per frame.
    pub fn occupation(&self, distance: f64, margin: f64) -> Option<(f64, f64)> {
        let [inbound, outbound] = self.approaches;
        let begin = self.calls.first()?.distance;
        let end = self.calls.last()?.distance;
        if distance + margin < begin - inbound.length || distance - margin > end + outbound.length {
            return None;
        }
        let crossing = |d: f64, leaving: bool| {
            let i = self
                .calls
                .partition_point(|c| c.distance < d || (leaving && c.distance == d));
            if i == 0 {
                return self.start() - inbound.crossing(begin - d);
            }
            if i == self.calls.len() {
                return self.end() + outbound.crossing(d - end);
            }
            let c = &self.calls[i - 1];
            c.departure + c.onward.crossing(d - c.distance)
        };
        Some((
            crossing(distance - margin, false),
            crossing(distance + margin, true),
        ))
    }
}

#[derive(Debug)]
struct Timetable {
    runs: Vec<Run>,
    longest: f64,
    /// By platform, ordered by actual arrival, skips omitted.
    arrivals: Vec<Vec<(f64, i64)>>,
}

impl Service {
    /// The slots on the shared Market St tracks are phased at Embarcadero.
    /// Short hops have a triangular velocity profile. Longer runs coast
    /// between equal constant-acceleration launch and braking ramps.
    pub fn new(line: &str, reverse: bool, distances: &[f64], reference: usize) -> Self {
        let (interval, dwell, limit, acceleration, slot): (f64, f64, f64, f64, f64) = match line {
            "BART" => (180., 20., 23., 1.10, 0.),
            "Caltrain" => (360., 28., 27., 0.82, 0.),
            "T" => (300., 16., 13., 1.0, 0.),
            _ => (
                450.,
                16.,
                13.,
                1.0,
                match line {
                    "N" => 0.,
                    "J" => 90.,
                    "K" => 180.,
                    "L" => 270.,
                    _ => 360.,
                },
            ),
        };
        let mut arrival = 0.;
        let mut calls = Vec::with_capacity(distances.len());
        for (i, &distance) in distances.iter().enumerate() {
            let length = distances.get(i + 1).copied().unwrap_or(distance) - distance;
            let onward = Motion::new(length, acceleration, limit, 0.);
            let departure = arrival + dwell;
            calls.push(Call {
                stop: i,
                distance,
                arrival,
                departure,
                onward,
            });
            arrival = departure + onward.seconds;
        }
        let offset = calls[reference].arrival - slot - if reverse { interval * 0.5 } else { 0. };
        Self {
            calls,
            interval,
            offset,
            limit,
            dwell,
            acceleration,
            approaches: [Motion::default(); 2],
            consist_length: 0.,
            timetable: None,
        }
    }

    /// Set the extreme train centre positions allowed by the route, after
    /// allowing space for the leading and trailing half of the consist.
    /// Configure before aligning published runs and reserving the track.
    pub fn set_approaches(&mut self, first: f64, last: f64) {
        let approach = |d| Motion::new(d, self.acceleration, self.limit, 0.);
        self.consist_length = 2. * first;
        self.approaches = [
            approach(self.calls[0].distance - first),
            approach(last - self.calls.last().unwrap().distance),
        ];
    }

    pub fn duration(&self) -> f64 {
        self.calls.last().unwrap().departure
    }

    /// Fit an acceleration, coast and brake profile for each pair of
    /// served platforms. GTFS times can be rounded to a minute. A zero
    /// dwell at a passenger call still requires a full boarding cycle.
    /// An infeasible window propagates lateness, never extra speed.
    pub fn plan(&self, id: String, headsign: String, stops: &[TimedStop]) -> Option<Run> {
        if stops.len() < 2 {
            return None;
        }
        let mut calls = Vec::with_capacity(stops.len());
        let mut reached = f64::NEG_INFINITY;
        for (i, s) in stops.iter().enumerate() {
            let c = self.calls.get(s.stop)?;
            if !s.arrival.is_finite() || !s.departure.is_finite() || s.departure < s.arrival {
                return None;
            }
            let arrival = s.arrival.max(reached);
            let departure = arrival + (s.departure - s.arrival).max(self.dwell);
            let mut onward = Motion::default();
            if let Some(next) = stops.get(i + 1) {
                let length = self.calls.get(next.stop)?.distance - c.distance;
                if next.stop <= s.stop || next.arrival < s.departure || length <= 0. {
                    return None;
                }
                onward = Motion::new(
                    length,
                    self.acceleration,
                    self.limit,
                    next.arrival - departure,
                );
                reached = departure + onward.seconds;
            }
            calls.push(Call {
                distance: c.distance,
                arrival,
                departure,
                stop: s.stop,
                onward,
            });
        }
        // Short turns must never run through other platforms as if they
        // were the track ends. An express can still use both approaches.
        let mut approaches = self.approaches;
        if calls.first()?.stop != 0 {
            approaches[0] = Motion::default();
        }
        if calls.last()?.stop + 1 != self.calls.len() {
            approaches[1] = Motion::default();
        }
        Some(Run {
            id,
            headsign,
            calls,
            approaches,
        })
    }

    /// Finish dispatch before enabling the feed. The trip number indexes
    /// the same departure for the entire immutable session.
    pub fn install(&mut self, mut runs: Vec<Run>) {
        runs.sort_by(|a, b| {
            a.start()
                .total_cmp(&b.start())
                .then_with(|| a.id.cmp(&b.id))
        });
        let mut longest = 0_f64;
        let mut arrivals = vec![Vec::new(); self.calls.len()];
        for (i, r) in runs.iter().enumerate() {
            longest = longest.max(r.end() - r.start());
            for c in &r.calls {
                arrivals[c.stop].push((c.arrival, i as i64));
            }
        }
        for seq in &mut arrivals {
            seq.sort_by(|a, b| a.0.total_cmp(&b.0));
        }
        self.timetable = Some(Arc::new(Timetable {
            runs,
            longest,
            arrivals,
        }));
    }

    pub fn scheduled(&self) -> bool {
        self.timetable.is_some()
    }

    pub fn scheduled_count(&self) -> usize {
        self.timetable.as_ref().map_or(0, |t| t.runs.len())
    }

    /// Call that drives onboard braking, glances and departure poses.
    /// Up to four seconds after departure the car is still launching.
    pub fn passenger_cue(&self, now: f64, trip: i64) -> Option<(usize, f64, f64, bool, bool)> {
        let (calls, origin) = if let Some(table) = &self.timetable {
            (table.runs.get(trip as usize)?.calls.as_slice(), 0.)
        } else {
            (
                self.calls.as_slice(),
                trip as f64 * self.interval - self.offset,
            )
        };
        let i = calls.partition_point(|c| c.departure + 4. < now - origin);
        let c = calls.get(i)?;
        Some((
            c.stop,
            c.arrival + origin,
            c.departure + origin,
            i > 0,
            i + 1 < calls.len(),
        ))
    }

    pub fn trip_name(&self, trip: i64) -> Option<&str> {
        Some(&self.timetable.as_ref()?.runs.get(trip as usize)?.headsign)
    }

    pub fn trip_id(&self, trip: i64) -> Option<&str> {
        Some(&self.timetable.as_ref()?.runs.get(trip as usize)?.id)
    }

    pub fn trip_bounds(&self, trip: i64) -> Option<(f64, f64)> {
        if let Some(t) = &self.timetable {
            let r = t.runs.get(trip as usize)?;
            return Some((r.start(), r.end()));
        }
        let a = trip as f64 * self.interval - self.offset;
        Some((a, a + self.duration()))
    }

    pub fn call_times(&self, trip: i64, stop: usize) -> Option<(f64, f64)> {
        if let Some(t) = &self.timetable {
            return t.runs.get(trip as usize)?.call(stop);
        }
        let c = self.calls.get(stop)?;
        let a = trip as f64 * self.interval - self.offset;
        Some((a + c.arrival, a + c.departure))
    }

    /// The most recent and following arrivals. Outside the service
    /// window there is no previous or subsequent train to animate.
    pub fn stop_clock(&self, now: f64, stop: usize) -> Option<(i64, f64, f64)> {
        if let Some(t) = &self.timetable {
            let events = t.arrivals.get(stop)?;
            let next = events.partition_point(|&(at, _)| at <= now);
            let &(arrival, trip) = events.get(next.checked_sub(1)?)?;
            let interval = events
                .get(next)
                .map_or(f64::INFINITY, |&(at, _)| at - arrival);
            return Some((trip, now - arrival, interval));
        }
        let x = now + self.offset - self.calls.get(stop)?.arrival;
        Some((
            (x / self.interval).floor() as i64,
            x.rem_euclid(self.interval),
            self.interval,
        ))
    }

    /// Identity and wait in minutes for the next actual call, or zero
    /// minutes while dwelling. A passing express does not change the sign.
    pub fn next_arrival(&self, now: f64, stop: usize) -> Option<(i64, u32)> {
        if let Some(t) = &self.timetable {
            let events = t.arrivals.get(stop)?;
            let next = events.partition_point(|&(at, _)| at <= now);
            if next > 0 {
                let (_, id) = events[next - 1];
                let (_, departure) = self.call_times(id, stop)?;
                if now <= departure {
                    return Some((id, 0));
                }
            }
            let &(at, id) = events.get(next)?;
            return Some((id, ((at - now) / 60.).ceil() as u32));
        }
        let (id, elapsed, gap) = self.stop_clock(now, stop)?;
        Some(if elapsed <= self.dwell {
            (id, 0)
        } else {
            (id + 1, ((gap - elapsed) / 60.).ceil() as u32)
        })
    }

    /// u32::MAX marks a station with no more scheduled arrivals.
    pub fn arrival_minutes(&self, now: f64, stop: usize) -> u32 {
        self.next_arrival(now, stop)
            .map_or(u32::MAX, |(_, wait)| wait)
    }

    /// Direct lookup for a passenger attached to a particular train.
    pub fn trip(&self, now: f64, trip: i64) -> Option<State> {
        let (start, end) = self.trip_bounds(trip)?;
        if now < start || now > end || !now.is_finite() {
            return None;
        }
        Some(match &self.timetable {
            Some(t) => Self::sample(&t.runs[trip as usize].calls, now),
            None => self.at(now - start),
        })
    }

    /// All active trips. Restrict the search to at most one running
    /// duration before now, independent of the size of the feed.
    pub fn trips(&self, now: f64) -> impl Iterator<Item = (i64, State)> + '_ {
        self.in_window(now, now)
            .filter_map(move |trip| Some((trip, self.trip(now, trip)?)))
    }

    /// Include non-boarding movements on the mapped portions of track
    /// outside the first and last platforms. A retained trip keeps its
    /// terminal position instead and is drawn by its passenger's owner.
    pub fn movements(
        &self,
        now: f64,
        retained: Option<i64>,
    ) -> impl Iterator<Item = (i64, State)> + '_ {
        let from = now - self.approaches[1].seconds;
        let until = now + self.approaches[0].seconds;
        let window = self.in_window(from, until);
        let mut first = *window.start();
        let mut last = *window.end();
        let mut hold = None;
        if let Some(id) = retained
            && let Some((_, end)) = self.trip_bounds(id)
            && now > end
            && self.consist_length > 0.
            && let Some(terminal) = self.trip(end, id)
        {
            // An occupied terminal queues later trains until the observation
            // ends. Include even the trips that would normally have finished
            // by now. Bound the queue by the usable track length.
            let separation = self.consist_length + 10.;
            let available = terminal.distance - self.calls[0].distance;
            // Each queue position needs room for its full braking zone
            // downstream of the first platform. Hold new dispatches back
            // at origin once there are no more protected positions.
            let slots = (available / (2. * separation)).floor() as i64;
            first = first.min(id + 1);
            last = last.min(id + slots);
            hold = Some((id, terminal.distance, separation));
        }
        (first..=last).filter_map(move |trip| {
            if let Some((id, terminal, separation)) = hold
                && trip > id
            {
                let (_, end) = self.trip_bounds(trip)?;
                let gap = (trip - id) as f64 * separation;
                if let Some(mut state) = self.trip(now.min(end), trip) {
                    let remaining = (terminal - state.distance).max(0.);
                    if remaining < 2. * gap {
                        // Ease the final two gaps of travel into one. The
                        // derivative is one entering the braking zone and
                        // zero at the protected position, even on a seek.
                        let scale = remaining / (2. * gap);
                        state.distance = terminal - gap - 0.5 * remaining * scale;
                        state.speed *= scale;
                        state.doors = 0.;
                        return Some((trip, state));
                    }
                }
            }
            if let Some(state) = self.trip(now, trip) {
                return Some((trip, state));
            }
            if retained == Some(trip) {
                return None;
            }
            let (start, end) = self.trip_bounds(trip)?;
            let (calls, approaches) = if let Some(table) = &self.timetable {
                let run = &table.runs[trip as usize];
                (run.calls.as_slice(), run.approaches)
            } else {
                (self.calls.as_slice(), self.approaches)
            };
            let (call, motion, elapsed, sign) = if now < start {
                (calls.first()?, approaches[0], start - now, -1.)
            } else {
                (calls.last()?, approaches[1], now - end, 1.)
            };
            if elapsed > motion.seconds || !elapsed.is_finite() {
                return None;
            }
            let (travelled, speed) = motion.sample(elapsed);
            Some((
                trip,
                State {
                    distance: call.distance + sign * travelled,
                    speed,
                    doors: 0.,
                    stop: call.stop,
                },
            ))
        })
    }

    fn in_window(&self, from: f64, until: f64) -> std::ops::RangeInclusive<i64> {
        let (first, last) = if let Some(t) = &self.timetable {
            let a = t
                .runs
                .partition_point(|r| r.start() < from - t.longest - 1e-8);
            let b = t.runs.partition_point(|r| r.start() <= until);
            (a as i64, b as i64 - 1)
        } else {
            // Include boundaries rounded a few ulps outward by the
            // offset. The final sample always checks exact trip bounds.
            (
                ((from + self.offset - self.duration() - 1e-8) / self.interval).ceil() as i64,
                ((until + self.offset + 1e-8) / self.interval).floor() as i64,
            )
        };
        first..=last
    }

    /// The canonical platform pose for static geometry assembly.
    pub fn at(&self, elapsed: f64) -> State {
        Self::sample(&self.calls, elapsed)
    }

    fn sample(calls: &[Call], elapsed: f64) -> State {
        let i = calls
            .partition_point(|c| c.arrival <= elapsed)
            .saturating_sub(1);
        let c = &calls[i];
        let t = elapsed - c.departure;
        if t <= 0. || i + 1 == calls.len() {
            // Unlock after the wheels stop and latch before departure.
            let u = ((-t).min(elapsed - c.arrival) - 0.7).clamp(0., 1.4) / 1.4;
            return State {
                distance: c.distance,
                speed: 0.,
                doors: u * u * (3. - 2. * u),
                stop: c.stop,
            };
        }
        let (travelled, speed) = c.onward.sample(t);
        State {
            distance: c.distance + travelled,
            speed,
            doors: 0.,
            stop: c.stop,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn stop(i: usize, t: f64) -> TimedStop {
        TimedStop {
            stop: i,
            arrival: t,
            departure: t,
        }
    }

    #[test]
    fn rail_identity_platform_clock_and_motion_survive_time_jumps() {
        let mut s = Service::new("BART", false, &[0., 650., 995., 2000.], 0);
        let mut run = s
            .plan(
                "D/1".into(),
                "test".into(),
                &[stop(0, 10.), stop(2, 100.), stop(3, 125.)],
            )
            .unwrap();
        // The final call is infeasible after serving the preceding station.
        assert!(run.end() > 150.);
        assert_eq!(run.call(1), None);
        let (enter, leave) = run.occupation(995., 65.).unwrap();
        assert!(enter < 100. && leave > 120.);
        run.delay(5.);
        let delayed_end = run.end();
        s.install(vec![
            run,
            s.plan(
                "D/2".into(),
                "return".into(),
                &[stop(0, 200.), stop(1, 280.)],
            )
            .unwrap(),
        ]);
        assert!(s.trip(0., 0).is_none());
        assert!(s.trip(0., -1).is_none());
        assert_eq!(s.trip_bounds(0), Some((15., delayed_end)));
        assert_eq!(s.trip_id(0), Some("D/1"));
        assert_eq!(s.scheduled_count(), 2);
        assert_eq!(s.arrival_minutes(5., 2), 2);
        assert_eq!(s.arrival_minutes(115., 2), 0);
        assert_eq!(s.arrival_minutes(130., 2), u32::MAX);
        assert_eq!(s.arrival_minutes(100., 1), 3);
        assert_eq!(s.next_arrival(100., 1), Some((1, 3)));
        assert_eq!(s.next_arrival(105., 2), Some((0, 0)));
        assert_eq!(s.next_arrival(130., 2), None);
        assert_eq!(s.passenger_cue(101., 0), Some((2, 105., 125., true, true)));
        assert_eq!(s.passenger_cue(129.1, 0).unwrap().0, 3);
        assert_eq!(s.trip(110., 0).unwrap().doors, 1.);
        assert_eq!(s.stop_clock(205., 0), Some((1, 5., f64::INFINITY)));
        assert!((s.trip(enter + 5., 0).unwrap().distance - 930.).abs() < 1e-6);
        assert!((s.trip(leave + 5., 0).unwrap().distance - 1060.).abs() < 1e-6);
        let mut previous = 0.;
        for i in 15 * 60..=(delayed_end * 60.) as i32 {
            let now = i as f64 / 60.;
            let sample = s.trip(now, 0).unwrap();
            let (_, drawn) = s.trips(now).find(|(id, _)| *id == 0).unwrap();
            assert_eq!(sample.distance, drawn.distance);
            assert!(
                sample.distance >= previous - 1e-7
                    && sample.distance - previous <= 23. / 60. + 1e-7
            );
            assert!(sample.speed <= 23. + 1e-7 && (sample.speed == 0. || sample.doors == 0.));
            assert_ne!(sample.stop, 1);
            previous = sample.distance;
        }
        assert!(s.trip(delayed_end + 0.001, 0).is_none());
        assert_eq!(s.trip(110., 0).unwrap().distance, 995.);
    }

    #[test]
    fn rail_approaches_match_dispatch_and_do_not_change_boarding() {
        let mut s = Service::new("BART", false, &[2000., 2600., 3600.], 0);
        s.set_approaches(64., 5300.);
        let run = s
            .plan("A".into(), "express".into(), &[stop(0, 0.), stop(2, 140.)])
            .unwrap();
        let (enter, _) = run.occupation(1000., 64.).unwrap();
        let (_, exit) = run.occupation(4500., 64.).unwrap();
        let short = s
            .plan("B".into(), "turn".into(), &[stop(0, 240.), stop(1, 330.)])
            .unwrap();
        assert!(short.occupation(2800., 64.).is_none());
        assert!(run.occupation(5365., 64.).is_none());
        assert!(enter < run.start() && exit > run.end());
        s.install(vec![run, short]);
        let moving = |time| s.movements(time, None).find(|(id, _)| *id == 0).unwrap().1;
        assert!((moving(enter).distance - 936.).abs() < 1e-6);
        assert!((moving(exit).distance - 4564.).abs() < 1e-6);
        assert!(s.trip(enter, 0).is_none() && s.trip(exit, 0).is_none());
        assert!(!s.movements(exit, Some(0)).any(|(id, _)| id == 0));
        let mut last = moving(enter);
        for tick in (enter * 60.).ceil() as i64..=(exit * 60.).floor() as i64 {
            let now = tick as f64 / 60.;
            let state = moving(now);
            assert!((0.0..=23.000001).contains(&state.speed));
            assert!(state.speed == 0. || state.doors == 0.);
            assert!(
                state.distance >= last.distance
                    && state.distance - last.distance <= 23. / 60. + 1e-6
            );
            if let Some(onboard) = s.trip(now, 0) {
                assert_eq!(state.distance, onboard.distance);
                assert_eq!(state.doors, onboard.doors);
            } else {
                assert_eq!(state.doors, 0.);
            }
            last = state;
        }
        assert!(!s.movements(355., None).any(|(id, _)| id == 1));
    }

    #[test]
    fn rail_held_terminal_keeps_followers_visible_and_stops_them_clear() {
        let mut s = Service::new("BART", false, &[400., 2400., 4000.], 0);
        s.set_approaches(64., 5400.);
        let (_, end) = s.trip_bounds(0).unwrap();
        let mut previous = None;
        let mut second = None;
        // Stay in the terminal past two headways. The next train must
        // remain in view even after its own scheduled departure has passed.
        for tick in 0..=60 * 390 {
            let now = end + tick as f64 / 60.;
            let mut draw = s.movements(now, Some(0));
            let follower = draw.find(|(id, _)| *id == 1).unwrap().1;
            assert!(follower.distance <= 4000. - 138. + 1e-6);
            if let Some(prev) = previous {
                let prev: State = prev;
                let step = follower.distance - prev.distance;
                assert!((-1e-6..=23. / 60. + 1e-6).contains(&step));
                assert!((prev.speed - follower.speed).abs() < 0.08);
            }
            if now >= end + s.interval {
                assert_eq!(
                    (follower.distance, follower.speed, follower.doors),
                    (3862., 0., 0.)
                );
            }
            if let Some((_, next)) = draw.find(|(id, _)| *id == 2) {
                assert!(next.distance + 138. <= follower.distance + 1e-6);
                second = Some(next.distance);
            }
            previous = Some(follower);
        }
        assert_eq!(second, Some(3724.));
        let at = end + 2. * s.interval - 10.;
        // Seeking from far away reconstructs the queue exactly, and the
        // nominal service is untouched for a viewer with no held train.
        let queued = s.movements(at, Some(0)).find(|(id, _)| *id == 2).unwrap().1;
        let scheduled = s.movements(at, None).find(|(id, _)| *id == 2).unwrap().1;
        assert_eq!((queued.distance, queued.doors), (3724., 0.));
        assert_eq!((scheduled.distance, scheduled.doors), (4000., 1.));
    }

    #[test]
    fn rail_run_rejects_reversed_distances_and_bad_times() {
        let s = Service::new("BART", false, &[0., 1000.], 0);
        for stops in [
            [stop(1, 10.), stop(0, 20.)],
            [stop(0, 19.), stop(1, 5.)],
            [stop(0, 5.), stop(1, f64::NAN)],
        ] {
            assert!(s.plan("x".into(), "test".into(), &stops).is_none());
        }
    }

    #[test]
    fn rail_platform_time_matches_each_direction_dwell_and_rollover() {
        for reverse in [true, false] {
            let service = Service::new("BART", reverse, &[50., 1300., 2700.], 1);
            for (i, call) in service.calls.iter().enumerate() {
                for trip in -2..=3 {
                    let t = call.arrival - service.offset + service.interval * trip as f64;
                    for (offset, minutes) in
                        [(-0.5, 1), (1., 0), (19.5, 0), (21., 3), (76., 2), (121., 1)]
                    {
                        assert_eq!(service.arrival_minutes(t + offset, i), minutes);
                    }
                    assert!(
                        service
                            .trips(t + 5.)
                            .any(|(_, s)| s.stop == i && s.doors == 1.)
                    );
                }
            }
        }
    }

    #[test]
    fn rail_brakes_at_each_platform_and_never_moves_with_doors_open() {
        let s = Service::new("N", false, &[12., 48., 802., 1430.], 1);
        assert_eq!(s.trips(5.).next().unwrap().1.distance, 48.);
        let mut last = 12.;
        for i in 0..=(s.duration() * 60.) as usize {
            let p = s.at(i as f64 / 60.);
            assert!(p.distance >= last && p.distance <= last + 13. / 60. + 1e-7);
            assert!(p.speed >= 0. && p.speed <= 13.);
            if p.doors > 0. {
                assert_eq!(p.speed, 0.);
                assert_eq!(p.distance, s.calls[p.stop].distance);
            }
            last = p.distance;
        }
        for c in &s.calls {
            assert_eq!(s.at(c.arrival).doors, 0.);
            assert_eq!(s.at(c.arrival + 4.).doors, 1.);
            assert_eq!(s.at(c.departure).doors, 0.);
        }
    }
}
