//! Distance along a directed railway at the world's simulation time. A timetable
//! is a pure function of time, so a streamed-in train needs no catch-up steps.
//! Service intervals and dwell times are a game timetable, not a live feed.

#[derive(Debug)]
pub struct Service {
    pub calls: Vec<Call>,
    pub interval: f64,
    pub offset: f64,
}

#[derive(Debug)]
pub struct Call {
    pub distance: f64,
    pub arrival: f64,
    departure: f64,
    ramp: f64,
    acceleration: f64,
}

#[derive(Debug, Clone, Copy)]
pub struct State {
    pub distance: f64,
    pub speed: f64,
    pub doors: f64,
    pub stop: usize,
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
            let ramp = (length / acceleration).sqrt().min(limit / acceleration);
            let departure = arrival + dwell;
            calls.push(Call {
                distance,
                arrival,
                departure,
                ramp,
                acceleration,
            });
            if ramp > 0. {
                arrival = departure + ramp + length / (acceleration * ramp);
            }
        }
        let offset = calls[reference].arrival - slot - if reverse { interval * 0.5 } else { 0. };
        Self {
            calls,
            interval,
            offset,
        }
    }

    pub fn duration(&self) -> f64 {
        self.calls.last().unwrap().departure
    }

    /// Platform indication for the next scheduled service. Zero means
    /// that a train is dwelling here, including its door interlock time.
    pub fn arrival_minutes(&self, now: f64, stop: usize) -> u32 {
        let call = &self.calls[stop];
        let elapsed = (now + self.offset - call.arrival).rem_euclid(self.interval);
        if elapsed <= call.departure - call.arrival {
            0
        } else {
            ((self.interval - elapsed) / 60.).ceil() as u32
        }
    }

    /// All active trips; the signed number stays attached to one departure.
    pub fn trips(&self, now: f64) -> impl Iterator<Item = (i64, State)> + '_ {
        let phase = now + self.offset;
        let first = ((phase - self.duration()) / self.interval).ceil() as i64;
        let last = (phase / self.interval).floor() as i64;
        (first..=last).map(move |trip| (trip, self.at(phase - trip as f64 * self.interval)))
    }

    pub fn at(&self, elapsed: f64) -> State {
        let i = self
            .calls
            .partition_point(|c| c.arrival <= elapsed)
            .saturating_sub(1);
        let c = &self.calls[i];
        let t = elapsed - c.departure;
        if t <= 0. || i + 1 == self.calls.len() {
            // Unlock after the wheels stop and latch before departure.
            let u = ((-t).min(elapsed - c.arrival) - 0.7).clamp(0., 1.4) / 1.4;
            return State {
                distance: c.distance,
                speed: 0.,
                doors: u * u * (3. - 2. * u),
                stop: i,
            };
        }
        let next = &self.calls[i + 1];
        let remaining = next.arrival - elapsed;
        let speed = c.acceleration * t.min(c.ramp).min(remaining);
        let distance = if t < c.ramp {
            c.distance + 0.5 * speed * t
        } else if remaining < c.ramp {
            next.distance - 0.5 * speed * remaining
        } else {
            c.distance + speed * (t - 0.5 * c.ramp)
        };
        State {
            distance,
            speed,
            doors: 0.,
            stop: i,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rail_platform_time_matches_each_direction_dwell_and_rollover() {
        for reverse in [true, false] {
            let service = Service::new("BART", reverse, &[50., 1300., 2700.], 1);
            for (i, call) in service.calls.iter().enumerate() {
                for trip in -2..=3 {
                    let t = call.arrival - service.offset + service.interval * trip as f64;
                    for (offset, minutes) in [(-0.5, 1), (1., 0), (19.5, 0), (21., 3), (76., 2), (121., 1)] {
                        assert_eq!(service.arrival_minutes(t+offset,i), minutes);
                    }
                    assert!(service.trips(t+5.).any(|(_,s)|s.stop == i && s.doors == 1.));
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
