//! The same trip and clock drive the HUD, the car, and the door interlock.
use super::{Line, Network, Service, passenger::Journey};

fn countdown(seconds: f64) -> String {
    let n = seconds.ceil().max(0.) as u64;
    format!("{}:{:02}", n / 60, n % 60)
}

// A limited-stop service can pass several mapped platforms without opening.
fn next_call(service: &Service, trip: i64, after: usize) -> Option<(usize, f64)> {
    (after + 1..service.calls.len()).find_map(|stop| {
        let (arrival, _) = service.call_times(trip, stop)?;
        Some((stop, arrival))
    })
}

impl Line {
    fn rider_info(&self, now: f64, trip: i64) -> String {
        let state = self.sample_or_terminus(now, trip);
        let here = &self.r.stops[state.stop];
        let Some((stop, arrival)) = next_call(&self.service, trip, state.stop) else {
            return format!("{} · Last stop", here.name);
        };
        if state.speed == 0. && state.doors > 0. {
            if matches!(here.side.as_str(), "left" | "right") {
                return format!("{} · Doors on {}", here.name, here.side);
            }
            return here.name.clone();
        }
        format!(
            "Next {} · {}",
            self.r.stops[stop].name,
            countdown(arrival - now)
        )
    }

    fn platform_info(&self, now: f64, stop: usize) -> String {
        let name = &self.r.stops[stop].name;
        let Some((trip, _)) = self.service.next_arrival(now, stop) else {
            return format!("{name} · No scheduled arrivals");
        };
        let Some((next, _)) = next_call(&self.service, trip, stop) else {
            return format!("{name} · Last stop");
        };
        let dest = self
            .service
            .trip_name(trip)
            .filter(|s| !s.is_empty())
            .unwrap_or(&self.r.stops[next].name);
        let (arrival, _) = self.service.call_times(trip, stop).expect("listed arrival");
        if arrival <= now {
            format!("To {dest} · At platform")
        } else {
            format!("To {dest} · {}", countdown(arrival - now))
        }
    }
}

impl Network {
    pub(crate) fn journey_prompt(&self, journey: &Journey) -> Option<(String, String)> {
        let action = journey.hint.strip_prefix("E  ");
        let action_only = || action.map(|s| ("E".into(), s.into()));
        let Some(now) = journey.sample_time() else {
            // At a street stop the character uses the normal ground controller.
            return action_only();
        };
        let (line, info) = if let Some(id) = journey.ticket() {
            let line = &self.lines[id.route];
            if !line.passenger_info {
                return action_only();
            }
            (line, line.rider_info(now, id.trip))
        } else {
            if action.is_some() {
                return action_only();
            }
            let (route, stop) = journey.platform_stop()?;
            let line = &self.lines[route];
            if !line.passenger_info {
                return None;
            }
            let info = if self.held_platform(now) == Some((route, stop)) {
                format!("{} · Last stop", line.r.stops[stop].name)
            } else {
                line.platform_info(now, stop)
            };
            (line, info)
        };
        Some(match action {
            Some(action) => ("E".into(), format!("{action} · {info}")),
            None => (line.r.line.clone(), info),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use eo_sim::rail::TimedStop;

    #[test]
    fn train_information_skips_unserved_platforms_and_stops_at_terminus() {
        let net = super::super::passenger::tests::network();
        let mut line = net.lines.into_iter().find(|l| l.r.line == "BART").unwrap();
        let call = |stop, arrival| TimedStop {
            stop,
            arrival,
            departure: arrival + 25.,
        };
        let run = line
            .service
            .plan(
                "A".into(),
                "Test express".into(),
                &[call(0, 10.), call(2, 280.)],
            )
            .unwrap();
        line.service.install(vec![run]);
        let (arrival, departure) = line.service.call_times(0, 2).unwrap();
        assert!(line.platform_info(0., 0).contains("Test express"));
        assert!(line.platform_info(0., 1).contains("No scheduled arrivals"));
        assert!(line.rider_info(16., 0).contains(&line.r.stops[0].name));
        assert_eq!(
            line.rider_info(arrival - 61.2, 0),
            format!("Next {} · 1:02", line.r.stops[2].name)
        );
        assert_eq!(
            line.rider_info(departure + 600., 0),
            format!("{} · Last stop", line.r.stops[2].name)
        );
    }
}
