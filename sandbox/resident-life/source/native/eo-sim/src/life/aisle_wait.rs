//! A surveyed exit is already a collision-tested route through furniture.
//! An unexpected pedestrian may remove the remaining space. Spend only the
//! usable distance, keep the route and restart once there is space again.
use super::*;

const COMFORT: f64 = 0.16;
const BREATH: f64 = 0.05;
const LOOKAHEAD: f64 = 1.35;
const REST: f64 = 0.0002;
const START: f64 = 2.5;
const DECEL: f64 = 1.7;

#[derive(Clone, Copy)]
pub(super) struct Passage {
    walker: u32,
    room: VenueId,
    observed: f64,
    pub(super) since: Option<f64>,
    clear: Option<f64>,
    asked: bool,
}

#[derive(Clone, Copy)]
pub(super) struct Pace {
    pub distance: f64,
    pub waiting: bool,
}

fn remaining(from: P2, path: &[[f64; 3]], obstacle: P2, gap: f64) -> Option<f64> {
    let mut at = from;
    let mut available = 0.;
    for &[x, _, z] in path {
        let (dx, dz) = (x - at[0], z - at[1]);
        let d = dx.hypot(dz);
        if d < 1e-6 {
            continue;
        }
        let (ux, uz) = (dx / d, dz / d);
        let (px, pz) = (obstacle[0] - at[0], obstacle[1] - at[1]);
        let forward = px * ux + pz * uz;
        let lateral = px * uz - pz * ux;
        // An actor already inside the envelope can still separate.
        if forward > 0. && lateral.abs() < gap {
            let hit = forward - (gap * gap - lateral * lateral).sqrt();
            if hit <= d {
                let distance = available + hit.max(0.);
                return (distance < LOOKAHEAD).then_some(distance);
            }
        }
        available += d;
        if available >= LOOKAHEAD {
            break;
        }
        at = [x, z];
    }
    None
}

#[allow(clippy::too_many_arguments)]
pub(super) fn pace(
    holds: &mut HashMap<CitizenId, Passage>,
    c: &Citizen,
    room: VenueId,
    route: &[[f64; 3]],
    player: Option<[f64; 3]>,
    traffic: &[PedObstacle],
    floor: f64,
    cap: f64,
    now: f64,
    dt: f64,
) -> Option<Pace> {
    if !(dt > 0. && dt <= 0.25 && now.is_finite()) {
        return None;
    }
    let obstacle = player
        .filter(|p| p.iter().all(|n| n.is_finite()) && (p[1] - floor).abs() <= 0.30)
        .and_then(|p| {
            traffic
                .iter()
                .find(|o| o.is_player && o.pos == [p[0], p[2]])
        });
    let brake = obstacle.and_then(|p| {
        let gap = 0.34 + p.radius + COMFORT + BREATH;
        (p.radius.is_finite()
            && p.radius > 0.
            && geom::hypot(c.pos[0] - p.pos[0], c.pos[1] - p.pos[1]) <= LOOKAHEAD + gap)
            .then(|| remaining(c.pos, route, p.pos, gap))
            .flatten()
    });
    let mut state = holds.remove(&c.id).filter(|h| {
        h.walker == c.walker_id && h.room == room && (0. ..=dt * 1.51).contains(&(now - h.observed))
    });
    let speed = c.speed.max(0.);
    let desired = cap.min(speed + START * dt);
    let mut h = match (brake, state.take()) {
        (None, None) => return None,
        (Some(_), None) => Passage {
            walker: c.walker_id,
            room,
            observed: now,
            since: None,
            clear: None,
            asked: false,
        },
        (_, Some(h)) => h,
    };
    h.observed = now;
    let distance = if let Some(left) = brake {
        h.clear = None;
        // Integrate a braking envelope in metres. A late player movement can
        // shorten the final step, but never pull a resident backwards.
        let half = 0.5 * DECEL * dt;
        let safe = ((2. * DECEL * left + half * half).sqrt() - half).max(0.);
        if left <= REST {
            0.
        } else {
            (dt * desired.min(safe)).min(left)
        }
    } else {
        let cleared = *h.clear.get_or_insert(now);
        if h.since.is_some() && now - cleared < 0.18 {
            0.
        } else if speed >= cap - 1e-5 {
            return None;
        } else {
            desired * dt
        }
    };
    let waiting = distance <= 1e-7;
    if waiting {
        h.since.get_or_insert(now);
    } else {
        h.since = None;
    }
    holds.insert(c.id, h);
    Some(Pace { distance, waiting })
}

impl LifeSim {
    /// Seconds waiting on a physical visitor. The turn, destination and clock
    /// remain owned by the normal venue controller.
    pub fn waiting_for_player(&self, id: CitizenId) -> Option<f64> {
        let h = self.aisle_waits.get(&id)?;
        (h.observed == self.service_clock.1).then_some(h.observed - h.since?)
    }

    pub(crate) fn passage_gaze(&self, c: &Citizen) -> Option<[f64; 3]> {
        let held = self.waiting_for_player(c.id)?;
        let [x, y, z] = self.player_pos?;
        let dx = x - c.pos[0];
        let dz = z - c.pos[1];
        let d = dx.hypot(dz);
        // Let attention return to the exit instead of staring indefinitely.
        if held > 3.6
            || !(0.08..2.15).contains(&d)
            || dx * c.yaw.sin() + dz * c.yaw.cos() < -0.1 * d
            || !matches!(
                c.leg,
                CitizenLeg::InVenue {
                    stage: VenueStage::ExitVenue,
                    ..
                }
            )
        {
            return None;
        }
        Some([x, y + 1.60, z])
    }

    pub(super) fn update_passages(&mut self, time: f64) {
        if self.aisle_waits.is_empty() {
            return;
        }
        self.aisle_waits.retain(|_, h| h.observed == time);
        if !self.enable_behavior || self.aisle_waits.is_empty() {
            return;
        }
        let Some(p) = self.player_pos else { return };
        // Resolve simultaneous requests in resident order, independently of
        // hash iteration. A crowded doorway should not produce a chorus.
        let first = self.citizens.iter().find(|c| {
            let Some(h) = self.aisle_waits.get(&c.id) else {
                return false;
            };
            let Some(at) = h.since else { return false };
            let wait = time - at;
            c.materialized
                && !h.asked
                && h.clear.is_none()
                && wait >= 0.65 + f64::from(c.personality.patience) * 0.95
                && wait <= 3.1
                && self.passage_gaze(c).is_some()
                && !self.resident_interrupted(c.id)
                && c.last_social.state == SocialState::None
                && !self.cafe_speaking(c.id)
                && self
                    .venues
                    .get(h.room)
                    .is_some_and(|v| v.route_clear(c.pos, [p[0], p[2]]))
        });
        if let Some(c) = first {
            let input = self.dialogue_actor_input(c, time);
            if self.dialogue.ask_for_space(&input, p, time) {
                self.aisle_waits.get_mut(&c.id).unwrap().asked = true;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn surveyed_exit_retains_its_lane_across_a_new_appointment_and_restarts() {
        for hz in [30, 60, 120] {
            let (net, mut life, _, frame) = crate::cafe::tests::town(9.);
            life.enable_cafe_life = true;
            let mut room = crate::cafe::tests::record();
            room.fit_entry(1., 0.2).unwrap();
            let [left, right, front, back, h] = room.solid[0];
            room.counter_geometry = crate::interaction::CounterGeometry::measure(
                &room,
                frame.mirrored,
                [[[left, h, front], [right, h, front], [left, h, back]]],
            );
            room.service_floor = vec![
                [0.7955, 1.2641, 3.345, 3.755, 0.94],
                [-1.4414, -0.9586, 3.9771, 4.4628, 0.75],
                [-2.16, 1.81, 4.506, 5.256, 1.06],
            ];
            let mut layout = room.layout("aisle", "Coffee", &frame);
            layout.fit_service().unwrap();
            let venue = life.venues.register(layout);
            let v = life.venues.get(venue).unwrap();
            let route = vec![v.entrance_inside, v.door_center, v.entrance_outside];
            assert!(v.surveyed_exit(&route));
            let player = v.entrance_outside;
            let blocker = PedObstacle {
                id: PLAYER_ACTOR_ID,
                pos: [player[0], player[2]],
                vel: [0.; 2],
                radius: 0.42,
                is_player: true,
            };
            let c = &mut life.citizens[0];
            c.pos = [route[0][0], route[0][2]];
            c.y = v.floor_y;
            c.yaw = (player[0] - c.pos[0]).atan2(player[2] - c.pos[1]);
            c.speed = 0.;
            c.cruise_speed = 1.2;
            c.held_prop = HeldPropKind::None;
            c.leg = CitizenLeg::InVenue {
                venue_id: venue,
                place_id: 0,
                stage: VenueStage::ExitVenue,
                nav_path: route.clone(),
                nav_idx: 1,
                slot_id: None,
                dwell_s: 0.,
                shelves_left: 0,
                checkout_lane: None,
            };
            let id = c.id;
            let dt = 1. / hz as f64;
            let mut wait = None;
            let mut outside = false;
            let mut crossed = false;
            for k in 0..10 * hz {
                life.service_clock = (9., k as f64 * dt);
                let blocked = k < 5 * hz;
                life.player_pos = blocked.then_some(player);
                if k == 4 * hz {
                    assert!(wait.is_some(), "no stop at {hz} Hz");
                    assert!(!life.after_exit.contains_key(&id));
                    life.begin_trip_to(&net, 0, 41, PlaceKind::Workplace, [20., 14.]);
                    assert_eq!(life.after_exit.get(&id).unwrap().0, 41);
                }
                let c = &mut life.citizens[0];
                let last = c.pos;
                let before = c.speed;
                let CitizenLeg::InVenue {
                    nav_path,
                    nav_idx,
                    stage,
                    ..
                } = std::mem::replace(
                    &mut c.leg,
                    CitizenLeg::InsidePortal {
                        place_id: 0,
                        place_kind: PlaceKind::Cafe,
                        macro_dest: None,
                        macro_progress: 0.,
                    },
                )
                else {
                    panic!("lost the route")
                };
                assert_eq!(stage, VenueStage::ExitVenue);
                assert_eq!(nav_path, route);
                let traffic = if blocked {
                    std::slice::from_ref(&blocker)
                } else {
                    &[]
                };
                life.step_in_venue(
                    &net, traffic, 0, dt, venue, 0, stage, nav_path, nav_idx, None, 0., 0, None,
                );
                let c = &life.citizens[0];
                let stride = geom::hypot(c.pos[0] - last[0], c.pos[1] - last[1]);
                assert!(stride <= 1.02 * dt + 1e-7);
                assert!(
                    (c.speed - before).abs() <= (3.5 * dt).max(0.07) + 1e-6,
                    "velocity impulse at {hz}Hz tick {k}: {before} to {}",
                    c.speed
                );
                if blocked {
                    assert!(geom::hypot(c.pos[0] - player[0], c.pos[1] - player[2]) >= 0.97 - 1e-6);
                    if life.waiting_for_player(id).is_some() {
                        assert_eq!(*wait.get_or_insert(c.pos), c.pos);
                        assert_eq!(c.speed, 0.);
                    }
                }
                if !matches!(c.leg, CitizenLeg::InVenue { .. }) {
                    assert!(!blocked);
                    assert_eq!(c.pos, blocker.pos);
                    assert!(!life.after_exit.contains_key(&id));
                    outside = true;
                    break;
                }
                assert!((stride / dt - c.speed).abs() < 1e-5);
                if (c.pos[1] - route[1][2]) * (last[1] - route[1][2]) <= 0. {
                    crossed = true;
                    assert!(c.speed > 0.4, "hesitation on the centreline");
                }
            }
            assert!(
                outside && crossed,
                "did not walk through the opening at {hz} Hz"
            );
        }
    }

    #[test]
    fn stop_distance_looks_past_a_bend_and_allows_escape() {
        let path = [[0., 0., 0.1], [1., 0., 0.1], [2., 0., 0.1]];
        let d = remaining([0., 0.], &path, [1.25, 0.1], 0.97).unwrap();
        assert!((d - 0.38).abs() < 1e-8);
        assert_eq!(remaining([0., 0.], &path, [-0.9, 0.], 0.97), None);
        assert_eq!(remaining([0., 0.], &path, [4., 0.1], 0.97), None);
        assert_eq!(remaining([0., 0.], &path, [0.5, 1.08], 0.97), None);
        assert_eq!(remaining([0., 0.], &path, [0., 0.35], 0.97), Some(0.));
    }
    #[test]
    fn player_blocks_a_measured_exit_without_walking_in_place_then_clears() {
        for hz in [30., 60., 120.] {
            let dt = 1. / hz;
            let (_, mut l, _, _) = crate::cafe::tests::town_seed(9., 5);
            let c = &mut l.citizens[0];
            c.pos = [0., 0.];
            c.speed = 1.10;
            let player = PedObstacle {
                id: PLAYER_ACTOR_ID,
                pos: [0., 2.],
                vel: [0., 0.],
                radius: 0.42,
                is_player: true,
            };
            let traffic = [player];
            let path = [[0., 0., 0.99], [0., 0., 3.]];
            let mut holds = HashMap::new();
            let mut time = 0.;
            while time < 4. {
                let leg = &path[usize::from(c.pos[1] >= 0.99)..];
                let step = pace(
                    &mut holds,
                    c,
                    1,
                    leg,
                    Some([0., 0., 2.]),
                    &traffic,
                    0.,
                    1.10,
                    time,
                    dt,
                )
                .unwrap();
                let speed = step.distance / dt;
                assert!(speed <= 1.10 + 1e-5 && speed >= c.speed - DECEL * dt - 0.071);
                c.pos[1] += step.distance;
                c.speed = speed;
                assert!(c.pos[1] <= 1.030001);
                if time > 2. {
                    assert!(step.waiting && speed == 0.);
                }
                time += dt;
            }
            let held = c.pos;
            for _ in 0..(hz as u32) {
                let step = pace(&mut holds, c, 1, &path[1..], None, &[], 0., 1.1, time, dt);
                let speed = step.map_or(1.1, |p| p.distance / dt);
                assert!((speed - c.speed).abs() <= START * dt + 1e-6);
                c.pos[1] += speed * dt;
                c.speed = speed;
                time += dt;
            }
            assert!(c.pos[1] > held[1] + 0.55 && holds.is_empty());
            assert!(
                pace(
                    &mut holds,
                    c,
                    1,
                    &path[1..],
                    Some([0., 4., 2.]),
                    &traffic,
                    0.,
                    1.10,
                    time,
                    dt
                )
                .is_none()
            );
        }
    }
}

#[cfg(test)]
mod tests29;
