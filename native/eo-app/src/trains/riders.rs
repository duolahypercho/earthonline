//! A trip owns its occupants. A visible section of platform owns its
//! waiting area. Both sample the same display time as the train doors.
use super::{Cell, GpuAgent, Library, Line, PlatformFit, Quat, Vec3, geo};
use super::{State, passenger::Ticket};
use crate::subway_life;
use eo_agents::{CLIP_IDLE, feed::person_held_phone_instance, motion::Family};
use eo_player::rail::Seat;
use glam::DVec3;
use std::f32::consts::{FRAC_PI_2, PI};

// AG_PERSON uses positive steer for explicit motion blends. The negative
// values select cabin or underground platform lighting in agents_draw.
const CABIN: f32 = -3.;
const STATION: f32 = -4.;
const RANGE: f32 = 52.;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Activity {
    Wait,
    Browse,
    Talk,
    Sit,
    SitPhone,
    Call,
    Text,
    Listen,
    Idle,
}
use Activity::*;

const POSES: [Family; 9] = [
    Family::Wait,
    Family::PhoneBrowse,
    Family::Talk,
    Family::SitBench,
    Family::SitBenchPhone,
    Family::Call,
    Family::Text,
    Family::Listen,
    Family::Idle,
];

struct Actor {
    model: u32,
    scale: f32,
    style: usize,
    stride: f64,
    loops: [Option<(usize, usize)>; POSES.len()],
    rise: Option<(usize, usize)>,
}

#[derive(Clone, Copy)]
struct Place {
    pos: Vec3,
    rot: Quat,
    light: f32,
    key: u32,
    action: Activity,
    // Half the clear walking distance along the local platform axis.
    walk: f32,
}

pub(super) struct Roster {
    cast: Vec<Actor>,
    bart: Option<BartBay>,
    phones: bool,
    embarcadero: Vec<Place>,
    nearby: Vec<Place>,
    exchanges: Vec<Exchange>,
    gestures: bool,
    services: Vec<StopTimes>,
}

// Read the scheduled calls once. Looking up the current stop from absolute
// display time keeps reactions identical on a seek, a still or a camera cut.
struct StopTimes {
    service: eo_sim::rail::Service,
    sides: Vec<f32>,
}

#[derive(Default, Clone, Copy)]
struct Ride {
    since: f32,
    until: f32,
    side: f32,
    travel: f32,
    arriving: bool,
    departing: bool,
}

impl StopTimes {
    fn new(service: &eo_sim::rail::Service, side: impl Fn(usize) -> f32) -> Self {
        Self {
            service: service.clone(),
            sides: (0..service.calls.len()).map(side).collect(),
        }
    }

    fn ride(&self, time: f64, trip: i64, travel: f32) -> Ride {
        let Some((i, arrival, departure, arriving, departing)) =
            self.service.passenger_cue(time, trip)
        else {
            return Ride::default();
        };
        Ride {
            since: (time - arrival) as f32,
            until: (departure - time) as f32,
            side: self.sides[i] * travel,
            travel,
            arriving,
            departing,
        }
    }
}

fn pulse(t: f32, rise: f32, hold: f32, fall: f32) -> f32 {
    smooth(t / rise) * (1. - smooth((t - rise - hold) / fall))
}

impl Ride {
    // In the car's coordinate system, a forward sway on the final brake
    // application and the opposite as traction comes on. The rear cab
    // faces the other way. Keep the shoe roots stationary on the deck.
    fn balance(self, delay: f32) -> f32 {
        let brake = if self.arriving {
            pulse(self.since + 2.35 - delay, 1.45, 0.59, 1.12)
        } else {
            0.
        };
        let launch = if self.departing {
            pulse(-self.until - delay, 0.61, 0.52, 1.81)
        } else {
            0.
        };
        self.travel * (brake - launch)
    }

    fn glance(self, delay: f32) -> f32 {
        let stop = pulse(self.since + 1.5 - delay, 1.21, 2.7, 1.82);
        let chime = pulse(3.4 - self.until - delay, 0.82, 0.9, 1.19);
        self.side * stop.max(chime)
    }
}

// The first frame of StandUp is the neutral frame of SitBench. Use only
// the early, seated weight transfer and reverse it before the hips lift.
// Return to the loop at that same neutral frame, without blending limbs
// between unrelated poses or replacing the hand holding a phone.
fn seated_cycle(key: u32, cycles: f64, phase: f64) -> (f64, Option<f64>) {
    let seed = mix(key ^ 0x1035);
    let loops = 1. + f64::from(seed % 3);
    let pause = 0.32 + 0.19 * f64::from(seed >> 24) / 255.;
    let period = loops + pause;
    let t = (cycles + phase * period).rem_euclid(period);
    if t < loops {
        (t, None)
    } else {
        let u = ((t - loops) / pause) as f32;
        let weight = pulse(u, 0.30, 0.23, 0.47);
        (0., Some(f64::from(weight) * 0.135))
    }
}

fn mix(mut x: u32) -> u32 {
    x ^= x >> 16;
    x = x.wrapping_mul(0x7feb352d);
    x ^= x >> 15;
    x = x.wrapping_mul(0x846ca68b);
    x ^ (x >> 16)
}

fn key_at(p: Vec3) -> u32 {
    let [x, y, z] = p.to_array().map(|v| (v * 10.).round() as i32 as u32);
    mix(x ^ z.rotate_left(13) ^ y.rotate_left(23))
}

fn phone_task(key: u32) -> Activity {
    match mix(key ^ 0xfbe7) % 5 {
        0 => Call,
        1 | 2 => Text,
        _ => Browse,
    }
}

// Leave the moving queue and its handoff to the carriage alone. The
// free-standing commuters have room to make calls or send a message.
fn waiting_action(action: Activity, key: u32) -> Activity {
    match action {
        Browse => phone_task(key),
        Wait => match mix(key ^ 0x8311) % 6 {
            0 => phone_task(key),
            1 | 2 => Idle,
            _ => Wait,
        },
        _ => action,
    }
}

/// Keep a single rider slot occupied through every applicable stop. When
/// a train leaves, its old occupant is waiting on the platform and its
/// new one travels with the car. Keys use the trip number and the number
/// of completed transfers, so both actors survive camera cuts and seeks.
#[derive(Clone, Copy)]
pub(super) struct Exchange {
    route: usize,
    origin: Vec3,
    rot: Quat,
    start: Vec3,
    side: f32,
    edge: f32,
    stop: usize,
    key: u32,
    arrival: f64,
    interval: f64,
    approach: f32,
    // Verified walking room beyond the waiting point on either side.
    runout: [f32; 2],
}

const EXCHANGE_END: f32 = 13.4;
const SETBACK: f32 = 1.12;

fn smooth(x: f32) -> f32 {
    let u = x.clamp(0., 1.);
    u * u * (3. - 2. * u)
}

// Integrate the acceleration and braking ramps in metres along the path.
// The gait cycle uses exactly this distance, including the corner.
fn advance(time: f32, length: f32, pace: f32) -> (f32, f32, f32) {
    let ramp = 0.48_f32.min(length / pace);
    let end = length / pace + ramp;
    let t = time.clamp(0., end);
    let dt = t.min(end - t).min(ramp);
    let speed = pace * dt / ramp;
    let distance = if t < ramp {
        0.5 * speed * t
    } else if t > end - ramp {
        length - 0.5 * speed * (end - t)
    } else {
        pace * (t - 0.5 * ramp)
    };
    (distance, speed, end)
}

fn turn(from: f32, to: f32, weight: f32) -> f32 {
    from + ((to - from + PI).rem_euclid(2. * PI) - PI) * smooth(weight)
}

impl Exchange {
    /// One handoff between the walker pair and the traveller attached to
    /// the moving floor. Use the same event for collision and rendering.
    fn current(
        bays: &[Self],
        services: &[StopTimes],
        stop: usize,
        time: f64,
        trip: i64,
    ) -> (usize, Option<(Self, f32)>) {
        let n = bays.partition_point(|b| b.stop <= stop);
        if n > 0 && bays[n - 1].stop == stop {
            let lane = bays[n - 1];
            let elapsed = if let Some(service) = lane.scheduled(services) {
                service
                    .call_times(trip, stop)
                    .map_or(f32::INFINITY, |(at, _)| (time - at) as f32)
            } else {
                lane.elapsed(time, trip)
            };
            if elapsed < EXCHANGE_END {
                return (n, Some((lane, elapsed)));
            }
        }
        (n, None)
    }

    fn elapsed(self, time: f64, trip: i64) -> f32 {
        (time - (self.arrival + trip as f64 * self.interval)) as f32
    }

    fn scheduled(self, services: &[StopTimes]) -> Option<&eo_sim::rail::Service> {
        services
            .get(self.route)
            .map(|s| &s.service)
            .filter(|s| s.scheduled())
    }

    fn clock(self, time: f64, services: &[StopTimes]) -> Option<(i64, f32, f64)> {
        if let Some(service) = self.scheduled(services) {
            let (trip, elapsed, gap) = service.stop_clock(time, self.stop)?;
            return Some((trip, elapsed as f32, gap));
        }
        let trip = ((time - self.arrival) / self.interval).floor() as i64;
        Some((trip, self.elapsed(time, trip), self.interval))
    }

    fn blocks(self, p: Place) -> bool {
        let d = self.rot.inverse() * (p.pos - self.origin);
        d.y.abs() < 1.
            && d.z.abs() < 2.04 + self.runout[usize::from(d.z > 0.)] + p.walk
            && (d.x * self.side - self.edge - SETBACK).abs() < 1.
    }

    fn walk(self, trip: i64, t: f32, boarding: bool) -> (Place, (f32, f64)) {
        let key = self
            .key
            .wrapping_sub(trip as u32)
            .wrapping_add(u32::from(boarding));
        let queue = if key & 1 == 0 { 1. } else { -1. };
        let seed = mix(key);
        let pace = 1.08 + 0.3 * ((seed >> 8) & 255) as f32 / 255.;
        // Doors finish unlocking at 2.1 seconds. Vary the time taken to
        // notice the open door, keeping the outbound stream first.
        let delay = (seed >> 24) as f32 / 255.;
        let begin = if boarding {
            6.32 + 1.65 * (1. - delay).powi(2)
        } else {
            2.28 + 1.65 * delay * delay
        };
        let aisle = self.start.x * self.side;
        let straight = self.edge - aisle;
        let corner = SETBACK * FRAC_PI_2;
        let walk_out = self.runout[usize::from(queue > 0.)];
        let length = straight + corner + if boarding { 0. } else { walk_out };
        let (distance, mut speed, duration) = advance(t - begin, length, pace);
        let progress = if boarding {
            length - distance
        } else {
            distance
        };
        // A quarter-circle after the threshold joins both straight legs
        // tangentially. No sudden heading change when reaching the platform.
        let theta = ((progress - straight) / SETBACK).clamp(0., FRAC_PI_2);
        let x = aisle + progress.min(straight) + SETBACK * theta.sin();
        let mut z = SETBACK * (1. - theta.cos()) + (progress - straight - corner).max(0.);
        let yaw = self.side * FRAC_PI_2;
        let tangent = if boarding { -yaw } else { yaw } - self.side * queue * theta;
        let wait = -yaw + self.side * queue * (0.33 + 0.32 * delay);
        let settle = if boarding { 0. } else { wait };
        let start = if boarding { -yaw } else { 0. };
        let mut heading = turn(start, tangent, (t - begin + 0.92) / 0.94);
        heading = turn(heading, settle, (t - begin - duration + 0.13) / 1.14);
        let mut walked = distance;
        if !boarding && t > begin + duration {
            // Walk down the platform rather than turning in the door.
            // Approach the boarding point again as the next train arrives.
            let until = self.interval as f32 - t;
            if walk_out > 0. {
                let back = walk_out / pace + 0.48;
                let (returning, rate, _) = advance(back + 2.2 - until, walk_out, pace);
                z -= returning;
                speed = rate;
                walked += returning;
                let facing = -yaw - self.side * queue * FRAC_PI_2;
                heading = turn(heading, facing, (back + 3.48 - until) / 1.32);
                heading = turn(heading, -yaw, (2.31 - until) / 1.06);
            } else {
                heading = turn(heading, -yaw, (5.1 - until) / 2.3);
            }
        }
        let place = Place {
            pos: self.origin + self.rot * Vec3::new(self.side * x, 0., queue * z),
            rot: self.rot * Quat::from_rotation_y(heading),
            light: if x < self.edge { CABIN } else { STATION },
            key,
            action: Wait,
            walk: 0.,
        };
        (place, (speed, f64::from(walked)))
    }
}

impl Roster {
    /// A single wide door per participating car. Stagger the shared
    /// Market Street lines so their queues never occupy the same patch.
    /// Low-platform Caltrain and street step entries need a stair gait.
    pub(super) fn assign(&mut self, lines: &mut [Line]) {
        self.assign_with(lines, subway_life::rail_lane_clear);
    }

    fn assign_with(&mut self, lines: &mut [Line], clear: impl Fn(i32, &[Vec3]) -> bool) {
        if self.gestures || lines.iter().any(|l| l.service.scheduled()) {
            self.services = lines
                .iter()
                .map(|line| StopTimes::new(&line.service, |i| line.boarding(i)))
                .collect();
        }
        let mut lanes = vec![];
        for (route, line) in lines.iter_mut().enumerate() {
            let bart = line.tier() == 0;
            let [edge, y, width] = geo::platform(bart, false);
            line.exchanges = (0..line.cars.len())
                .map(|index| {
                    let z = match line.r.line.as_str() {
                        "BART" => 7.202,
                        "K" | "L" => 2.256,
                        "M" if index == 0 => return vec![],
                        "N" if index == 1 => return vec![],
                        "Caltrain" => return vec![],
                        _ => -2.256,
                    };
                    let mut bays = vec![];
                    let offset = line.cars.iter().sum::<f64>() * 0.5
                        - line.cars[..index].iter().sum::<f64>()
                        - line.cars[index] * 0.5;
                    for (stop, call) in line.service.calls.iter().enumerate() {
                        if offset.abs() + 10. > line.span(stop)
                            || ![offset - 9., offset, offset + 9.]
                                .iter()
                                .all(|d| line.path.underground(call.distance + d))
                            || line.platform_fits[stop].position(edge + width - 1.55)
                                < edge + SETBACK + 0.52
                        {
                            continue;
                        }
                        let car = line.car(line.service.at(call.arrival), index);
                        let side = line.boarding(stop) * car.steer;
                        let rot = Quat::from_array(car.rot);
                        // Keep the centre aisle clear between exchanges. The
                        // offset also clears the tripod behind the BART door.
                        let start = Vec3::new(0.58, y, z);
                        let origin = Vec3::from(car.pos) + rot * Vec3::new(0., y, z);
                        let track = line
                            .point(call.distance + offset + f64::from(z * car.steer))
                            .as_vec3();
                        if (track + Vec3::Y * y).distance(origin) > 0.05 {
                            continue;
                        }
                        let wait = origin + rot * Vec3::X * (side * (edge + SETBACK));
                        if line.r.stops[stop].name == "Embarcadero"
                            && !clear(
                                if bart { -3 } else { -2 },
                                &[-1.12, -0.56, 0., 0.56, 1.12].map(|v| wait + rot * Vec3::Z * v),
                            )
                        {
                            continue;
                        }
                        if lanes.iter().any(|p: &Vec3| p.distance(wait) < 3.15) {
                            continue;
                        }
                        lanes.push(wait);
                        bays.push(Exchange {
                            route,
                            origin,
                            rot,
                            start,
                            side,
                            edge,
                            stop,
                            key: mix((route * 16 + index) as u32 ^ 0xb9138)
                                .wrapping_add(bays.len() as u32),
                            arrival: call.arrival - line.service.offset,
                            interval: line.service.interval,
                            approach: -line.boarding(stop),
                            runout: [0.; 2],
                        });
                    }
                    bays
                })
                .collect();
        }
        // Reserve exits after placing all doorways, so a shared platform
        // has room for the next service's queue as well. Check the route
        // and the actual Embarcadero fixtures along the entire extension.
        for line in lines {
            let mut exchanges = std::mem::take(&mut line.exchanges);
            for (index, bays) in exchanges.iter_mut().enumerate() {
                let flip = if index > 0 && index + 1 == line.cars.len() {
                    -1.
                } else {
                    1.
                };
                let offset = line.cars.iter().sum::<f64>() * 0.5
                    - line.cars[..index].iter().sum::<f64>()
                    - line.cars[index] * 0.5;
                for bay in bays {
                    let wait = bay.origin + bay.rot * Vec3::X * (bay.side * (bay.edge + SETBACK));
                    let max_run = lanes
                        .iter()
                        .map(|p| p.distance(wait))
                        .filter(|&d| d > 0.01)
                        .fold(12., f32::min)
                        * 0.5
                        - 0.49;
                    let at = line.service.calls[bay.stop].distance;
                    let emb = line.r.stops[bay.stop].name == "Embarcadero";
                    let level = if line.tier() == 0 { -3 } else { -2 };
                    let mut runout = [0.; 2];
                    for (i, dir) in [-1., 1.].into_iter().enumerate() {
                        for n in 1..=8 {
                            let run = n as f32 * 0.46;
                            let dz = dir * (SETBACK + run);
                            let delta = offset + flip * f64::from(bay.start.z + dz);
                            if dz.abs() > max_run
                                || delta.abs() + 0.68 > line.span(bay.stop)
                                || !line.path.underground(at + delta)
                            {
                                break;
                            }
                            let tangent = bay.rot * Vec3::Z * dz;
                            let on_track = line.point(at + delta).as_vec3() + Vec3::Y * bay.start.y;
                            if on_track.distance(bay.origin + tangent) > 0.075
                                || (emb && !clear(level, &[wait + tangent]))
                            {
                                break;
                            }
                            runout[i] = run;
                        }
                    }
                    bay.runout = runout;
                }
            }
            line.exchanges = exchanges;
        }
    }

    pub(super) fn reserve(&mut self, c: Cell, lines: &[Line]) {
        self.exchanges.clear();
        self.exchanges.extend(
            lines
                .iter()
                .flat_map(|l| l.exchanges.iter().flatten())
                .filter(|e| {
                    let (x, z) = super::cell(e.origin.x as f64, e.origin.z as f64);
                    (x - c.0).abs() <= 1 && (z - c.1).abs() <= 1
                })
                .copied(),
        );
        let free = |p: &Place| !self.exchanges.iter().any(|e| e.blocks(*p));
        self.nearby.retain(free);
        self.embarcadero.retain(free);
    }
    pub(super) fn new(lib: &Library) -> Option<Self> {
        if !super::riders_enabled() || lib.meta.people_models.is_empty() {
            return None;
        }
        let mut roster = Self::cast(lib)?;
        for (pos, yaw) in subway_life::rail_waiters().unwrap_or_default() {
            let key = key_at(pos);
            roster.embarcadero.push(Place {
                pos,
                rot: Quat::from_rotation_y(yaw),
                light: STATION,
                key,
                action: if key % 3 == 0 { Browse } else { Wait },
                walk: 0.,
            });
        }
        Some(roster)
    }

    fn cast(lib: &Library) -> Option<Self> {
        let reserve = commuters_enabled() || super::interior_option("rail-jacket");
        Self::cast_for(lib, reserve && lib.generator.is_none())
    }

    fn cast_for(lib: &Library, reserve_player: bool) -> Option<Self> {
        let mo = &lib.meta.motion;
        let gestures = gestures_enabled();
        // Resolve the available styles and loop slots once per avatar.
        let mut cast: Vec<_> = subway_life::commuter_pool(lib)
            .into_iter()
            .filter(|(i, _)| !lib.meta.child_pools.contains(i))
            .map(|(i, model)| {
                let key = format!("rail-{model}");
                let scale = subway_life::npc_adult_scale(lib, i, i);
                let style = mo.pick_free_hands_style(i, 1.22, scale, &key).unwrap_or(0);
                let stride = f64::from(mo.walk_of(i, style)[0].max(0.6) * scale);
                let loops = POSES.map(|pose| mo.pick_loop(pose, &key));
                Actor {
                    model,
                    scale,
                    style,
                    stride,
                    loops,
                    rise: mo.pick_loop(Family::StandUp, &key),
                }
            })
            .collect();
        // Reserve the player's outfit in the scripted cast. The resident
        // feed keeps its own identities and a one-avatar install still works.
        if reserve_player && cast.len() > 1 {
            cast.retain(|actor| actor.model != lib.meta.player_model);
        }
        (!cast.is_empty()).then_some(Self {
            cast,
            bart: commuters_enabled().then(BartBay::new),
            phones: lib.phone_prop_model().is_some(),
            embarcadero: vec![],
            nearby: vec![],
            exchanges: vec![],
            gestures,
            services: vec![],
        })
    }

    pub(super) fn clear_platforms(&mut self) {
        self.nearby.clear();
    }

    pub(super) fn platform(
        &mut self,
        module: GpuAgent,
        fit: PlatformFit,
        tier: usize,
        post_z: Option<f32>,
    ) {
        let [edge, h, width] = geo::platform(tier == 0, tier == 2);
        let back = edge + width;
        let pos = Vec3::from(module.pos);
        let rot = Quat::from_array(module.rot);
        let key = key_at(pos);
        let light = if module.anim > 0. { STATION } else { 0. };
        let half = geo::LENGTH * 0.5 * module.steer;
        // End planes move on bends. Reserve shoulder clearance beyond
        // that displacement and never populate tiny infill sections.
        let space =
            half - 0.68 - fit.position(back) * module.speed.abs().max(module.clip_phase.abs());
        if space < 1.5 || key % 7 == 0 {
            return;
        }
        let gestures = self.gestures;
        let mut place = |x, z, yaw, action, walk, key| {
            self.nearby.push(Place {
                pos: pos + rot * Vec3::new(x, h, z),
                rot: rot * Quat::from_rotation_y(yaw),
                light,
                key,
                action,
                walk,
            });
        };
        let min_x = edge + geo::WARNING + 0.43;
        let obstacle = if module.anim == 0. {
            back - 1.65
        } else {
            back - 1.55
        };
        let max_x = fit.position(obstacle) - 0.48;
        let spread = (key >> 24) as f32 / 255.;
        let x = min_x + spread * (max_x - min_x).clamp(0., 0.92);
        if max_x < min_x {
            // Narrow island. Stand between the bench end and the post,
            // out of the walk lane and clear of the rear guardrail.
            let gap = 1.94 * module.steer;
            if fit.position(back - 0.14) >= x + 0.43 && gap < space && module.steer > 0.8 {
                for z in [-gap, gap] {
                    // Allow for both posts on the same board, even where
                    // its centre falls just outside this track section.
                    if post_z.is_none_or(|m| ((z - m).abs() - 1.08).abs() > 0.5) {
                        place(x, z, -FRAC_PI_2, Wait, 0., key);
                        break;
                    }
                }
            }
            return;
        }
        match key % 8 {
            0 | 1 if space > 2.2 => place(x, 0., 0., Wait, space.min(3.4), key),
            2 if max_x - min_x > 0.65 => {
                // Two people facing each other, slightly open to the train.
                place(x, -0.64, -0.35, Talk, 0., key);
                place(
                    (x + 0.12).min(max_x),
                    0.64,
                    -PI + 0.28,
                    if gestures { Listen } else { Wait },
                    0.,
                    key.wrapping_add(1),
                );
            }
            _ => {
                let z = (spread - 0.5) * space;
                place(
                    x,
                    z,
                    -FRAC_PI_2 + spread - 0.5,
                    if key & 1 == 0 { Browse } else { Wait },
                    0.,
                    key,
                );
            }
        }
        if key % 3 == 1 && fit.bits() == 0 && module.steer > 0.92 {
            place(
                back - 1.11,
                0.,
                -FRAC_PI_2,
                SitPhone,
                0.,
                key.wrapping_add(2),
            );
        }
    }

    pub(super) fn frame<'a>(&'a self, lib: &'a Library, focus: [f64; 3], time: f64) -> Frame<'a> {
        Frame {
            anchors: None,
            roster: self,
            lib,
            focus: [focus[0] as f32, focus[1] as f32],
            time,
        }
    }
}

pub(super) struct Frame<'a> {
    pub(super) anchors: Option<&'a std::cell::RefCell<Vec<RiderPose>>>,
    roster: &'a Roster,
    lib: &'a Library,
    focus: [f32; 2],
    time: f64,
}

/// The simulation owns identity and the logical activity. Keep the exact display
/// sample next to the attachment so a delayed resident still follows this door,
/// step and animation frame. No avatar, outfit or visibility is copied here.
pub(crate) struct RiderPose {
    pub(crate) anchor: eo_sim::activities::Attachment,
    family: Family,
    clip: u32,
    clip_phase: f32,
    walked: f64,
}

impl RiderPose {
    fn apply(
        &self,
        lib: &Library,
        slot: &eo_agents::feed::WalkerSlot,
        body: &mut GpuAgent,
        time: f64,
    ) -> Option<GpuAgent> {
        let key = self.anchor.key as u32;
        let phase = f64::from(mix(key) >> 8) / 16777216.;
        body.pos = self.anchor.feet.map(|x| x as f32);
        body.rot = self.anchor.rotation;
        body.steer = self.anchor.lighting;
        body.speed = self.anchor.speed;
        body.clip = self.clip;
        body.clip_phase = self.clip_phase;
        body.anim = if body.speed > 0. {
            let stride = f64::from(slot.stride_m.max(0.6));
            lib.meta.motion.walk_anim(slot.style, self.walked / stride + phase)
        } else {
            0.
        };
        let phone = pose_rider(lib, body, self.family, key, time);
        if phone.is_none() && self.family.holds_phone() && gestures_enabled() {
            // The resident's rig, unlike the scheduled stand-in, may lack hand sockets.
            let family = if self.family == Family::SitBenchPhone { Family::SitBench } else { Family::Wait };
            let variant = eo_agents::motion::walker_key(slot.id as u32);
            if lib.apply_motion_loop(body, family, &variant, time, phase) {
                resting_pose(lib, body, family, key, time, commuters_enabled());
            }
        }
        phone
    }
}

pub(crate) fn pose_resident(
    poses: &[RiderPose],
    slot: &eo_agents::feed::WalkerSlot,
    body: &mut GpuAgent,
    lib: &Library,
    time: f64,
) -> Option<GpuAgent> {
    let key = slot.action?.moving?;
    let Ok(i) = poses.binary_search_by_key(&key, |p| p.anchor.key) else {
        // The feed can hold this slot for another tick after the trip is gone.
        body.scale = 0.;
        return None;
    };
    poses[i].apply(lib, slot, body, time)
}

// Walk to the next waiting spot, turn to face the tracks and pause.
// Integrate a trapezoidal speed profile for distance-based foot phases.
fn stroll(time: f64, phase: f64, half: f32) -> (f32, f32, f32, f64) {
    let travel = 2. * half / (1.08 + 0.32 * phase as f32) + 0.5;
    let period = f64::from(travel) + 4. + 7. * phase;
    let cycle = time / period + 2. * phase;
    let t = (cycle.rem_euclid(1.) * period) as f32;
    let sign = if cycle.rem_euclid(2.) < 1. { 1. } else { -1. };
    let rate = 2. * half / (travel - 0.5);
    let elapsed = t.min(travel);
    let ramp = elapsed.min(travel - elapsed).min(0.5);
    let dist = if t < 0.5 {
        t * t * rate
    } else if t > travel - 0.5 {
        2. * half - ramp * ramp * rate
    } else {
        (t - 0.25) * rate
    };
    let pivot = 0.98 + 0.36 * phase as f32;
    let yaw = -FRAC_PI_2
        + sign
            * FRAC_PI_2
            * (1.
                - smooth((t - travel + 0.12) / pivot)
                - smooth((t - period as f32 + pivot) / pivot));
    (
        sign * (dist - half),
        yaw,
        2. * ramp * rate,
        cycle.floor() * 2. * f64::from(half) + f64::from(dist),
    )
}

impl Frame<'_> {
    fn near(&self, p: Vec3, range: f32) -> bool {
        (p.x - self.focus[0]).powi(2) + (p.z - self.focus[1]).powi(2) < range * range
    }

    fn person(&self, place: Place, out: &mut Vec<GpuAgent>) {
        self.perform(place, None, out);
    }

    fn perform(&self, place: Place, step: Option<(f32, f64)>, out: &mut Vec<GpuAgent>) {
        if !self.near(place.pos, RANGE) {
            return;
        }
        let key = place.key;
        let actor = &self.roster.cast[key as usize % self.roster.cast.len()];
        let phase = f64::from(mix(key) >> 8) / 16777216.;
        let mo = &self.lib.meta.motion;
        let available = |a: Activity| {
            actor.loops[a as usize].is_some()
                && (!POSES[a as usize].holds_phone() || self.lib.phone_prop_model().is_some())
        };
        let action = match place.action {
            a if available(a) => a,
            SitPhone | Sit => Sit,
            Text | Call if available(Browse) => Browse,
            _ => Wait,
        };
        let pose = POSES[action as usize];
        let (clip, clip_phase) = if let Some((slot, lp)) = actor.loops[action as usize] {
            // Keep breaths, hand gestures and changes of weight from
            // repeating on the exact same beat in adjacent seats.
            let cadence = 0.935 + 0.13 * f64::from(mix(key ^ 0xc4da) >> 24) / 255.;
            let cycles = self.time * cadence / mo.loop_seconds(slot, lp).max(0.1);
            if self.roster.gestures
                && action == Sit
                && let Some((rise, id)) = actor.rise
            {
                let (lap, lean) = seated_cycle(key, cycles, phase);
                match lean {
                    Some(u) => (rise as u32, mo.clip_phase_clamped(rise, id, u)),
                    None => (slot as u32, mo.clip_phase(slot, lp, lap)),
                }
            } else {
                (slot as u32, mo.clip_phase(slot, lp, cycles + phase))
            }
        } else if matches!(action, Sit | SitPhone) {
            // Without a seated motion, leave the chair free.
            return;
        } else {
            (
                CLIP_IDLE,
                mo.clip_phase(CLIP_IDLE as usize, 0, self.time / 5. + phase),
            )
        };
        let mut person = GpuAgent {
            pos: place.pos.to_array(),
            rot: place.rot.to_array(),
            model: actor.model,
            scale: actor.scale,
            steer: place.light,
            clip,
            clip_phase,
            color: self
                .lib
                .generator
                .map_or(u32::MAX, |g| g.subway(key as usize)),
            ..Default::default()
        };
        let walked = if let Some((speed, distance)) = step {
            person.speed = speed;
            Some(distance)
        } else if place.walk > 0. {
            let (z, yaw, speed, distance) = stroll(self.time, phase, place.walk);
            person.pos = (place.pos + place.rot * Vec3::Z * z).to_array();
            person.rot = (place.rot * Quat::from_rotation_y(yaw)).to_array();
            person.speed = speed;
            Some(distance)
        } else {
            None
        };
        if let Some(anchors) = self.anchors {
            use eo_sim::activities::{Attachment, Pose};
            anchors.borrow_mut().push(RiderPose {
                anchor: Attachment {
                    key: u64::from(key),
                    feet: person.pos.map(f64::from),
                    rotation: person.rot,
                    lighting: person.steer,
                    speed: person.speed,
                    pose: if person.speed > 0.05 {
                        Pose::Walk
                    } else {
                        crate::dolores_visitors::pose(pose)
                    },
                },
                family: pose,
                clip,
                clip_phase,
                walked: walked.unwrap_or_default(),
            });
            return;
        }
        if let Some(distance) = walked {
            person.anim = mo.walk_anim(actor.style, distance / actor.stride + phase);
        }
        let phone = pose_rider(self.lib, &mut person, pose, key, self.time);
        if self.roster.gestures && pose.holds_phone() && phone.is_none() {
            // Some optional avatars lack the hand sockets. Do not mime
            // scrolling or holding a receiver in an empty hand.
            let action = if action == SitPhone { Sit } else { Wait };
            return self.perform(Place { action, ..place }, step, out);
        }
        out.push(person);
        if let Some(phone) = phone {
            out.push(phone);
        }
    }

    pub(super) fn platforms(&self, out: &mut Vec<GpuAgent>) {
        for &spot in self.roster.nearby.iter().chain(&self.roster.embarcadero) {
            let mut place = spot;
            if !self.near(place.pos, RANGE) {
                continue;
            }
            if self.roster.gestures && place.walk == 0. {
                place.action = waiting_action(place.action, place.key);
                if matches!(place.action, Talk | Listen) {
                    // A conversation has a shared beat. One companion
                    // turns towards the track, the other follows later.
                    let listening = place.action == Listen;
                    let key = place.key.wrapping_sub(u32::from(listening));
                    let time = (self.time + f64::from(mix(key) >> 24) * 0.1).rem_euclid(14.3);
                    let weight = pulse(
                        time as f32 - if listening { 0.8 } else { 0. },
                        0.79,
                        1.32,
                        1.06,
                    );
                    place.rot *=
                        Quat::from_rotation_y(if listening { 0.22 } else { -0.16 } * weight);
                }
            }
            if (matches!(place.action, Wait)
                || self.roster.gestures && matches!(place.action, Idle | Browse | Text | Call))
                && place.walk == 0.
            {
                // Look down the platform towards a braking train and
                // follow it to a stop. Use a short envelope continuous
                // across the service's arrival time and the camera cut.
                let mut attention = 0_f32;
                for lane in &self.roster.exchanges {
                    let d = place.pos - lane.origin;
                    if d.y.abs() > 0.3 || d.length_squared() > 14. * 14. {
                        continue;
                    }
                    let to_track = place.rot.inverse() * (lane.rot * Vec3::NEG_X * lane.side);
                    if to_track.z < 0.72 {
                        continue;
                    }
                    let Some((_, elapsed, gap)) = lane.clock(self.time, &self.roster.services)
                    else {
                        continue;
                    };
                    let t = if elapsed > 10. {
                        elapsed - gap as f32
                    } else {
                        elapsed
                    };
                    let delay = 0.9 * f32::from((place.key & 255) as u8) / 255.;
                    let gaze =
                        smooth((t + 6.2 - delay) / 2.35) * (1. - smooth((t + 1.8 - delay) / 3.1));
                    let x = lane.rot.inverse() * d;
                    if x.x * lane.side < lane.edge {
                        continue;
                    }
                    let amount = match place.action {
                        Browse | Text => 0.115,
                        Call => 0.28,
                        _ => 0.42,
                    };
                    let look = lane.approach * amount * gaze;
                    if look.abs() > attention.abs() {
                        attention = look
                    }
                }
                place.rot *= Quat::from_rotation_y(attention);
            }
            self.person(place, out);
        }
        for &lane in &self.roster.exchanges {
            if self.near(lane.origin, RANGE + 6.) {
                let Some((trip, t, gap)) = lane.clock(self.time, &self.roster.services) else {
                    continue;
                };
                let lane = Exchange {
                    interval: gap,
                    ..lane
                };
                let (exit, step) = lane.walk(trip, t, false);
                self.perform(exit, Some(step), out);
                if t < EXCHANGE_END {
                    let (board, step) = lane.walk(trip, t, true);
                    self.perform(board, Some(step), out);
                }
            }
        }
    }

    pub(super) fn in_transit(
        &self,
        car: GpuAgent,
        bays: &[Exchange],
        stop: usize,
        trip: i64,
        out: &mut Vec<GpuAgent>,
    ) {
        let Some(first) = bays.first() else { return };
        let origin = Vec3::from(car.pos);
        if !self.near(origin, RANGE + 9.) {
            return;
        }
        let (n, exchange) = Exchange::current(bays, &self.roster.services, stop, self.time, trip);
        if exchange.is_some() {
            // Both actors are attached to this platform during the exchange.
            return;
        }
        let key = first.key.wrapping_add(n as u32).wrapping_sub(trip as u32);
        let rot = Quat::from_array(car.rot);
        self.person(
            Place {
                pos: origin + rot * first.start,
                rot,
                light: CABIN,
                key,
                action: Wait,
                walk: 0.,
            },
            out,
        );
    }

    pub(super) fn onboard(
        &self,
        car: GpuAgent,
        tier: usize,
        route: usize,
        trip: i64,
        index: usize,
        out: &mut Vec<GpuAgent>,
    ) {
        let origin = Vec3::from(car.pos);
        if !self.near(origin, RANGE + 14.) {
            return;
        }
        let rot = Quat::from_array(car.rot);
        let key = cabin_key(route, trip, index);
        let gestures = self.roster.gestures;
        let ride = self
            .roster
            .services
            .get(route)
            .map(|s| s.ride(self.time, trip, car.steer))
            .unwrap_or_default();
        places(
            self.roster,
            tier,
            key,
            |id: u32, x, y, z, yaw: f32, action| {
                let actor = key.wrapping_add(id);
                let seed = mix(actor);
                let random = (seed >> 24) as f32 / 255. - 0.5;
                // Feet stay planted at each seat. Riders looking up angle
                // slightly toward the opening doors, phone users keep reading.
                let glance = match action {
                    Sit => 0.105 * car.clip_phase * yaw.cos(),
                    Wait => 0.29 * car.clip_phase,
                    _ => 0.,
                };
                let mut heading = yaw + random * 0.135 + glance;
                let mut pitch = 0.;
                if gestures {
                    let delay = 0.48 * (seed & 255) as f32 / 255.;
                    let seated = matches!(action, Sit | SitPhone);
                    let response = 0.74 + ((seed >> 8) & 255) as f32 * 0.001;
                    pitch = ride.balance(delay) * response * if seated { 0.012 } else { 0.033 };
                    // Turn toward the platform as the car stops and when the
                    // doors are about to close. A reader stays on their screen.
                    let look = ride.glance(delay);
                    heading = yaw
                        + random * 0.135
                        + match action {
                            // Wall seats face across the car. Those passengers turn
                            // a little down the aisle to see the nearest open door.
                            Sit if self.roster.bart.is_some()
                                && tier == 0
                                && yaw.sin().abs() > 0.9 =>
                            {
                                let nearest = if z.abs() < 3.601 { 1. } else { -1. };
                                let bias = ((seed >> 8) & 255) as f32 / 255. - 0.5;
                                0.17 * bias + 0.10 * nearest * look.abs()
                            }
                            Sit => 0.087 * look * yaw.cos(),
                            Call | Idle | Wait => 0.25 * look * yaw.cos(),
                            _ => 0.,
                        };
                }
                let turn = Quat::from_rotation_y(heading);
                self.person(
                    Place {
                        pos: origin + rot * Vec3::new(x, y, z),
                        rot: if pitch == 0. {
                            rot * turn
                        } else {
                            rot * Quat::from_rotation_x(pitch) * turn
                        },
                        light: CABIN,
                        // Consecutive slots from a trip-specific offset give
                        // everyone in a car a distinct face when available.
                        key: actor,
                        action,
                        walk: 0.,
                    },
                    out,
                );
            },
        );
    }
}

fn gestures_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| super::switch("rail-gestures"))
}

fn commuters_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| super::interior_option("rail-commuters"))
}

// Choose a sustained forward rest for alternate groups of four reservations.
// The two riders spanning a long bench are four slots apart. The key stays
// with a reservation when the camera cuts or the game replaces the stand-in
// with a resident. A missing rich loop leaves the original sit intact.
fn resting_pose(
    lib: &Library,
    body: &mut GpuAgent,
    family: Family,
    key: u32,
    time: f64,
    enabled: bool,
) {
    if !enabled || family != Family::SitBench || body.steer != CABIN || key & 4 == 0 {
        return;
    }
    let mo = &lib.meta.motion;
    let slot = body.clip as usize;
    let Some(loops) = mo.loops.get(slot) else {
        return;
    };
    let Some(rest) = loops
        .iter()
        .rposition(|lp| lp.family == Family::SitBenchRest)
    else {
        return;
    };
    let phase = f64::from(mix(key) >> 8) / 16777216.;
    let cycles = time / mo.loop_seconds(slot, rest).max(0.1);
    body.clip_phase = mo.clip_phase(slot, rest, cycles + phase);
}

// Both the resident feed and the direct cast call this after applying the
// car transform, before resolving the prop against the final skinned hands.
fn pose_rider(
    lib: &Library,
    body: &mut GpuAgent,
    family: Family,
    key: u32,
    time: f64,
) -> Option<GpuAgent> {
    let seated = body.steer == CABIN
        && matches!(family, Family::SitBench | Family::SitBenchPhone)
        && commuters_enabled();
    if seated {
        // The bench solve has an absolute seat height and flat soles.
        // Stretching the standing avatar to its target stature also raises
        // its hips off the pan. Keep the baked height on taller commuters.
        body.scale = body.scale.min(eo_data::groundscale::people() as f32);
        resting_pose(lib, body, family, key, time, gestures_enabled());
    }
    person_held_phone_instance(lib, body, family)
}

fn cabin_key(route: usize, trip: i64, index: usize) -> u32 {
    mix((trip as u32).rotate_left(12) ^ (route as u32 * 16 + index as u32) ^ 0x40581)
}

impl Roster {
    fn exchange_feet(
        &self,
        line: &Line,
        id: Ticket,
        state: State,
        time: f64,
    ) -> [Option<DVec3>; 2] {
        let Some(bays) = line.exchanges.get(id.car) else {
            return [None; 2];
        };
        let Some(first) = bays.first() else {
            return [None; 2];
        };
        let (_, exchange) = Exchange::current(bays, &self.services, state.stop, time, id.trip);
        let Some((lane, elapsed)) = exchange else {
            return [Some(first.start.as_dvec3()), None];
        };
        [false, true].map(|boarding| {
            let (place, _) = lane.walk(id.trip, elapsed, boarding);
            // origin is on the aisle at the door, not at the car's pivot.
            let delta = lane.rot.inverse() * (place.pos - lane.origin);
            Some((delta + lane.start.with_x(0.)).as_dvec3())
        })
    }

    /// Reserve the player's boarding step only if no passenger will
    /// cross the sill before the player has cleared it.
    pub(super) fn door_clear(
        &self,
        line: &Line,
        id: Ticket,
        state: State,
        time: f64,
        feet: DVec3,
    ) -> bool {
        let inside = eo_player::rail::Layout::for_car(
            line.tier(),
            id.car == 0 || id.car + 1 == line.cars.len(),
        )
        .board(feet.x.signum(), feet.z)
        .feet()
        .x
        .abs();
        [0., 0.375, 0.75].into_iter().all(|dt| {
            self.exchange_feet(line, id, state, time + dt)
                .into_iter()
                .flatten()
                .all(|p| {
                    let x = p.x * feet.x.signum();
                    (p.z - feet.z).abs() >= 0.40 || x <= inside - 0.40 || x >= feet.x.abs() + 0.40
                })
        })
    }

    /// Reuse the cabin's scratch space across frames. A missing sitting
    /// motion omits that actor in perform(), so the seat remains usable.
    pub(super) fn occupied(
        &self,
        line: &Line,
        id: Ticket,
        state: State,
        time: f64,
        out: &mut Vec<DVec3>,
    ) {
        out.clear();
        let key = cabin_key(id.route, id.trip, id.car);
        places(self, line.tier(), key, |slot, x, y, z, _, action| {
            let actor = &self.cast[key.wrapping_add(slot) as usize % self.cast.len()];
            if !matches!(action, Sit | SitPhone)
                || actor.loops[Sit as usize].is_some()
                || (action == SitPhone && self.phones && actor.loops[SitPhone as usize].is_some())
            {
                out.push(Vec3::new(x, y, z).as_dvec3());
            }
        });
        out.extend(
            self.exchange_feet(line, id, state, time)
                .into_iter()
                .flatten(),
        );
    }
}

// There is a wheelchair bay behind the centre door. The other end
// starts with two reversed priority chairs, so the seating plans are
// neither symmetric nor interchangeable between the two halves.
#[derive(Default)]
struct Rows {
    bench: Vec<Seat>,
    aisle: Vec<Seat>,
    window: Vec<Seat>,
}

#[derive(Default)]
struct BartBay {
    halves: [Rows; 2],
}

impl BartBay {
    fn new() -> Self {
        let layout = eo_player::rail::Layout::BartCab;
        let mut bay = Self::default();
        for &seat in layout.seats() {
            if seat.feet.z.abs() >= layout.doors()[2] {
                continue;
            }
            let rows = &mut bay.halves[usize::from(seat.feet.z < 0.)];
            if seat.facing.x != 0. {
                rows.bench.push(seat);
            } else if seat.feet.x.abs() < 1. {
                rows.aisle.push(seat);
            } else {
                rows.window.push(seat);
            }
        }
        for rows in &mut bay.halves {
            for row in [&mut rows.bench, &mut rows.aisle, &mut rows.window] {
                row.sort_by(|a, b| a.feet.z.abs().total_cmp(&b.feet.z.abs()));
            }
        }
        bay
    }

    fn commuters(
        &self,
        roster: &Roster,
        key: u32,
        mut passenger: impl FnMut(u32, f32, f32, f32, f32, Activity),
    ) {
        // One person by the vestibule tripod, off the walking line and
        // outside the lane used for boarding and alighting at the next stop.
        // Face obliquely toward a side door. The broad idle gestures
        // reach into the aisle, so keep the arms down while listening.
        let yaw = if key & (1 << 16) == 0 { 2.02 } else { -1.30 };
        let action = if roster.gestures {
            match waiting_action(Wait, key) {
                Idle => Listen,
                other => other,
            }
        } else {
            Wait
        };
        passenger(
            0,
            0.05,
            eo_player::rail::Layout::BartCab.floor() as f32,
            5.94,
            yaw,
            action,
        );

        let mut id = 1;
        for (half, rows) in self.halves.iter().enumerate() {
            let bits = key >> (8 * half);
            let bit = |n| ((bits >> n) & 1u32) as usize;
            let mut sit = |row: &[Seat], index: usize, action| {
                let Some(chair) = row.get(index) else { return };
                if id as usize >= roster.cast.len() {
                    return;
                }
                let p = chair.feet.as_vec3();
                let yaw = chair.facing.x.atan2(chair.facing.z) as f32;
                passenger(id, p.x, p.y, p.z, yaw, action);
                id += 1;
            };
            // Keep the nearest accessible wall seat free. Spread the
            // reader and resting passenger across different window bays.
            let (near, far) = if bit(6) == 0 {
                (SitPhone, Sit)
            } else {
                (Sit, SitPhone)
            };
            sit(&rows.bench, 1 + bit(0), near);
            // Give both bays a rider by the door before seating a third
            // passenger on the long bench, centred in its largest gap.
            if half == 1 {
                let long = &self.halves[0].bench;
                let lo = 1 + (key & 1) as usize;
                let hi = 6 + ((key >> 1) & 1) as usize;
                let seat = if hi - lo >= 5 {
                    (lo + hi) / 2
                } else {
                    9 + ((key >> 5) & 1) as usize
                };
                sit(long, seat, Sit);
            }
            sit(&rows.bench, 6 + bit(1) - half, far);
            // Retain the reversed priority pair nearest the door for
            // boarding. A window seat beyond it sees past the aisle row.
            let (front, back) = if bit(4) == 1 {
                (&rows.window, &rows.aisle)
            } else {
                (&rows.aisle, &rows.window)
            };
            sit(back, 2 + bit(3), if bit(2) == 1 { far } else { near });
            sit(front, 1, if bit(2) == 1 { near } else { far });
        }
    }
}

// Player seat claims and NPC poses must use the same trip-specific inventory.
fn places(
    roster: &Roster,
    tier: usize,
    key: u32,
    mut passenger: impl FnMut(u32, f32, f32, f32, f32, Activity),
) {
    if tier == 0
        && let Some(bay) = &roster.bart
    {
        return bay.commuters(roster, key, passenger);
    }
    let gestures = roster.gestures;
    // Local coordinates from build_trains.py::seats, saloon and
    // assemble. The bench clip puts the hip 0.11 m behind the root.
    // Leave the centre aisle at the ride camera and all doors open.
    match tier {
        0 => {
            let y = 0.9906;
            for (i, s) in [(0, 1.), (3, -1.)] {
                passenger(
                    i,
                    -1.105 * s,
                    y,
                    s * (3.601 + 1.872),
                    s * FRAC_PI_2,
                    SitPhone,
                );
                let seat = if key & (1 << i) != 0 { 0.936 } else { 1.404 };
                let action = if gestures && ((key >> 12) & 1 == i / 3) {
                    SitPhone
                } else {
                    Sit
                };
                passenger(
                    i + 1,
                    -1.105 * s,
                    y,
                    s * (3.601 - seat),
                    s * FRAC_PI_2,
                    action,
                );
                let row = if key & (2 << i) == 0 { 0.926 } else { -0.926 };
                passenger(
                    i + 2,
                    1.261 * s,
                    y,
                    s * (3.601 + row - 0.11),
                    if s > 0. { PI } else { 0. },
                    Sit,
                );
                // A staggered second row leaves sight lines along
                // the aisle, with one or two seats between groups.
                if key & (4 << i) != 0 {
                    passenger(
                        7 + i,
                        1.261 * s,
                        y,
                        s * (3.601 - 2. * row - 0.11),
                        if s > 0. { PI } else { 0. },
                        SitPhone,
                    );
                }
                if key & (32 << i) != 0 {
                    passenger(8 + i, -1.105 * s, y, s * 3.601, s * FRAC_PI_2, Sit);
                }
            }
            // Stand beside the vestibule tripod (z=6.60), facing the
            // aisle, clear of the through path across the door at 7.202.
            if gestures {
                passenger(6, 0.05, y, 5.94, 2.85, phone_task(key));
            } else {
                passenger(
                    6,
                    0.05,
                    y,
                    5.94,
                    -0.53,
                    if key & 1 == 0 { Browse } else { Wait },
                );
            }
        }
        1 => {
            let y = 0.8636;
            for (i, s) in [(0, 1.), (2, -1.)] {
                let mid = s * 5.658;
                passenger(i, -0.866 * s, y, mid + s * 0.702, s * FRAC_PI_2, Sit);
                if key & (1 << i) != 0 {
                    passenger(
                        i + 1,
                        0.866 * s,
                        y,
                        mid - s * 1.17,
                        -s * FRAC_PI_2,
                        SitPhone,
                    );
                }
                passenger(5 + i, 0.866 * s, y, mid + s * 1.17, -s * FRAC_PI_2, Sit);
                if key & (2 << i) != 0 {
                    passenger(
                        6 + i,
                        -0.866 * s,
                        y,
                        mid - s * 0.702,
                        s * FRAC_PI_2,
                        SitPhone,
                    );
                }
            }
            if gestures {
                // Window positions on the two transverse pairs on
                // either side of the articulation, facing outwards.
                let x = 2.65 / 2. - 0.558 + 0.228;
                passenger(9, x, y, 1.097, 0., SitPhone);
                if key & 16 != 0 {
                    passenger(10, -x, y, -1.097, PI, Sit);
                }
            }
            passenger(
                4,
                -0.425,
                y,
                -3.52,
                1.27,
                if gestures { phone_task(key) } else { Browse },
            );
        }
        _ => {
            // Fifteen transverse rows upstairs. Nine lower rows
            // occupy the 8.842 m bay between the two boarding wells.
            for (i, s) in [(0, 1.), (3, -1.)] {
                let yaw = if s > 0. { PI } else { 0. };
                passenger(
                    i,
                    s * 1.1215,
                    2.70,
                    s * (3. * 15.04 / 15. - 0.11),
                    yaw,
                    SitPhone,
                );
                passenger(
                    i + 1,
                    -s * 1.1215,
                    0.55,
                    -1.025 + s * (3. * 8.842 / 9. - 0.11),
                    yaw,
                    Sit,
                );
                if key & (1 << i) != 0 {
                    passenger(
                        i + 2,
                        -s * 0.6395,
                        2.70,
                        s * (5. * 15.04 / 15. - 0.11),
                        yaw,
                        Sit,
                    );
                }
            }
            // Even without gestures the lower aisle is too narrow to
            // stand beside another person. Use the free window seat.
            passenger(6, -1.1215, 0.55, -1.025 - 8.842 / 9. + 0.11, 0., Sit);
            if gestures {
                passenger(9, 0.6395, 2.70, 2. * 15.04 / 15. - 0.11, PI, SitPhone);
            }
            // Use the opposing window seat on the upper deck and a
            // lower window spot well clear of the stair enclosure.
            passenger(7, -1.1215, 2.70, 2. * 15.04 / 15. - 0.11, PI, Sit);
            passenger(
                8,
                1.1215,
                0.55,
                -1.025 + 2. * 8.842 / 9. - 0.11,
                PI,
                SitPhone,
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use eo_agents::motion::LoopMeta;

    fn library() -> Library {
        let mut lib = Library::default();
        lib.meta.people_models.extend(0..12);
        lib.meta.family_heights = vec![1.75; 12];
        let mo = &mut lib.meta.motion;
        mo.slot_frames[1] = (POSES.len() as u32 + 1) * 11;
        for (i, family) in POSES.into_iter().chain([Family::StandUp]).enumerate() {
            mo.loops[1].push(LoopMeta {
                family,
                first: i as u32 * 11,
                frames: 10,
                seconds: 5.,
                ..Default::default()
            });
        }
        lib
    }

    #[test]
    fn train_gestures_balance_in_the_direction_of_travel_on_each_trip() {
        for line in ["BART", "N", "Caltrain"] {
            let service = eo_sim::rail::Service::new(line, true, &[0., 580., 1070.], 1);
            let stops = StopTimes::new(&service, |_| 1.);
            for trip in [-1, 0, 2] {
                let epoch = trip as f64 * service.interval - service.offset;
                let arrival = service.calls[1].arrival + epoch;
                let departure = service.call_times(trip, 1).unwrap().1;
                for facing in [-1., 1.] {
                    let ride = |t| stops.ride(t, trip, facing);
                    assert!(ride(arrival - 0.4).balance(0.15) * facing > 0.9);
                    assert!(ride(departure + 1.).balance(0.15) * facing < -0.9);
                    assert!(ride(arrival + 1.).glance(0.3) * facing > 0.9);
                    assert!(ride(departure - 2.).glance(0.3) * facing > 0.9);
                    assert_eq!(ride(arrival + 7.).balance(0.), 0.);
                    assert_eq!(ride(epoch).balance(0.), 0.);
                    assert_eq!(ride(epoch + service.duration() + 1.).balance(0.), 0.);
                }
            }
        }
    }

    #[test]
    fn train_seated_weight_transfer_returns_to_rest_without_standing() {
        let mut last = 0.;
        let mut moved = false;
        for tick in 0..=1800 {
            let cycle = tick as f64 / 360.;
            let (lap, lean) = seated_cycle(417, cycle, 0.);
            let progress = lean.unwrap_or_default();
            assert!((0.0..=0.135).contains(&progress));
            assert!((progress - last).abs() < 0.007);
            if lean.is_some() {
                assert_eq!(lap, 0.);
            }
            last = progress;
            moved |= progress > 0.13;
        }
        assert!(moved);
    }

    fn phone_library() -> Library {
        use eo_agents::{GpuMesh, GpuModel, rocketbox::JOINTS};
        let mut lib = library();
        lib.meta.people_models.truncate(2);
        lib.meta.child_pools.push(1);
        lib.meta.phone_model = Some(76);
        lib.meta.motion.person_group.push(0);
        lib.meta.clip_frames = [1; 4];
        lib.meta.clip_base = [0; 4];
        let n = JOINTS.len();
        lib.models.push(GpuModel {
            class: eo_agents::CLASS_PERSON,
            ..Default::default()
        });
        lib.meshes.push(GpuMesh {
            pad: [0, n as u32, 0],
            ..Default::default()
        });
        for _ in 0..n {
            lib.bones
                .extend([[1., 0., 0., 0.], [0., 1., 0., 0.], [0., 0., 1., 0.]]);
        }
        lib
    }

    #[test]
    fn train_phone_tasks_need_a_hand_socket_and_an_adult_pose() {
        use eo_agents::{pose_edit::Side, rocketbox::JOINTS};
        let mut lib = phone_library();
        let n = JOINTS.len();
        let mut roster = Roster::cast(&lib).unwrap();
        roster.gestures = true;
        assert_eq!(roster.cast.len(), 1);
        let sample = |lib: &Library, action| {
            let mut out = vec![];
            roster.frame(lib, [0.; 3], 1.).person(
                Place {
                    pos: Vec3::ZERO,
                    rot: Quat::IDENTITY,
                    light: CABIN,
                    key: 1,
                    action,
                    walk: 0.,
                },
                &mut out,
            );
            out
        };
        assert_eq!(sample(&lib, SitPhone), sample(&lib, Sit));
        assert_eq!(sample(&lib, Call), sample(&lib, Wait));
        let mut bind = vec![[0.; 3]; n];
        let hand = Side::Right;
        bind[hand.j("Hand")] = [0., 1., 0.3];
        bind[hand.j("Finger1")] = [-0.03, 1.05, 0.37];
        bind[hand.j("Finger2")] = [0., 1.06, 0.38];
        bind[hand.j("Finger4")] = [0.03, 1.05, 0.37];
        lib.meta.motion.group_bind.push(bind);
        for task in [SitPhone, Browse, Call, Text] {
            let actors = sample(&lib, task);
            assert_eq!(actors.len(), 2);
            assert_eq!((actors[0].model, actors[1].model), (0, 76));
            let wrist = eo_agents::rig::right_hand(&lib, &actors[0]).unwrap().0;
            assert!(wrist.distance(Vec3::from(actors[1].pos)) < 0.13);
        }
    }

    #[test]
    fn train_gestures_clear_the_vestibules_and_each_other() {
        let lib = library();
        let mut roster = Roster::cast(&lib).unwrap();
        roster.gestures = true;
        for tier in 0..3 {
            for trip in -12..=12 {
                let mut out = vec![];
                let car = GpuAgent {
                    rot: Quat::IDENTITY.to_array(),
                    steer: 1.,
                    ..Default::default()
                };
                roster
                    .frame(&lib, [0.; 3], 4.)
                    .onboard(car, tier, tier, trip, 0, &mut out);
                for (i, rider) in out.iter().enumerate() {
                    let p = Vec3::from(rider.pos);
                    assert!(out[..i].iter().all(|a| Vec3::from(a.pos).distance(p) > 0.7));
                    match tier {
                        0 => {
                            assert!((p.z.abs() - 7.202).abs() > 1.);
                            if p.x.abs() < 0.3 {
                                assert!((p.z.abs() - 6.6).abs() > 0.6);
                            }
                        }
                        1 => assert!((p.z.abs() - 2.256).abs() > 1.),
                        _ => assert!(p.x.abs() > 0.6),
                    }
                }
            }
        }
    }

    #[test]
    fn train_passengers_cross_only_fully_open_doors_and_keep_their_identity() {
        let lib = library();
        let mut roster = Roster::cast(&lib).unwrap();
        for (line, side, z) in [("BART", 1., 7.202), ("N", -1., -2.256), ("K", 1., 2.256)] {
            let service = eo_sim::rail::Service::new(line, false, &[2., 500.], 0);
            let rot = Quat::from_rotation_y(2.35);
            let [edge, y, _] = geo::platform(line == "BART", false);
            let start = Vec3::new(if line == "K" { 0.58 } else { 0. }, y, z);
            let lane = Exchange {
                route: 0,
                origin: rot * Vec3::new(0., y, z),
                rot,
                start,
                side,
                edge,
                stop: 0,
                key: 721,
                arrival: 0.,
                interval: service.interval,
                approach: -side,
                runout: [0.; 2],
            };
            roster.exchanges = vec![lane];
            let car = GpuAgent {
                rot: rot.to_array(),
                ..Default::default()
            };
            let sample = |time| {
                let mut out = vec![];
                let frame = roster.frame(&lib, [0.; 3], time);
                frame.platforms(&mut out);
                frame.in_transit(car, &[lane], 0, 0, &mut out);
                out
            };
            let first = sample(0.);
            assert_eq!(first.len(), 2);
            let mut prev = first.clone();
            for tick in 1..=900 {
                let time = tick as f64 / 60.;
                let actors = sample(time);
                assert_eq!(actors.len(), 2);
                assert!(Vec3::from(actors[0].pos).distance(Vec3::from(actors[1].pos)) > 0.8);
                for (i, actor) in actors.iter().enumerate() {
                    let p = Vec3::from(actor.pos);
                    assert!(p.distance(Vec3::from(prev[i].pos)) < 0.05);
                    assert_eq!(actor.model, first[i].model);
                    if actor.speed > 0. {
                        assert_eq!(service.at(time).doors, 1.)
                    }
                    let local = rot.inverse() * (p - lane.origin);
                    assert!(local.y.abs() < 1e-5);
                    if (local.x * side - edge).abs() < 0.35 {
                        assert_eq!(service.at(time).doors, 1.);
                        assert!(local.z.abs() < 0.13);
                    }
                }
                prev = actors;
            }
            assert_eq!((first[0].steer, first[1].steer), (CABIN, STATION));
            assert_eq!((prev[0].steer, prev[1].steer), (STATION, CABIN));
            let (waiting, _) = lane.walk(1, 0., true);
            assert!(Vec3::from(prev[0].pos).distance(waiting.pos) < 1e-5);
            assert_eq!(waiting.key, lane.key);
            assert_eq!(sample(5.), sample(5.));
        }
    }

    #[test]
    fn train_platform_departures_keep_their_stride_and_rejoin_the_next_queue() {
        // Exercise both bends, both door sides, and a negative trip at
        // 60 Hz. The same distance drives position and the gait phase.
        for side in [-1., 1.] {
            let lane = Exchange {
                route: 0,
                origin: Vec3::ZERO,
                rot: Quat::from_rotation_y(0.64),
                start: Vec3::new(0., 0.9906, 7.202),
                side,
                edge: geo::platform(true, false)[0],
                stop: 0,
                key: 920,
                arrival: 0.,
                interval: 180.,
                approach: -side,
                runout: [3.22, 2.3],
            };
            for trip in [-1, 0] {
                let (mut prev, (_, mut phase)) = lane.walk(trip, 0., false);
                let mut far = 0_f32;
                for i in 1..=10800 {
                    let t = i as f32 / 60.;
                    let (p, (speed, distance)) = lane.walk(trip, t, false);
                    let delta = p.pos - prev.pos;
                    assert!((distance - phase - f64::from(delta.length())).abs() < 0.0001);
                    if speed > 0.45 {
                        assert!(delta.normalize().dot(p.rot * Vec3::Z) > 0.98);
                    }
                    assert!(prev.rot.dot(p.rot).abs() > 0.998);
                    let local = lane.rot.inverse() * p.pos;
                    if t > 8. {
                        assert!(local.x * side >= lane.edge + geo::WARNING + 0.4);
                    }
                    far = far.max(local.z.abs());
                    phase = distance;
                    prev = p;
                }
                assert!(far > 3.3);
                let next = lane.walk(trip + 1, 0., true).0;
                assert_eq!(prev.key, next.key);
                assert!(prev.pos.distance(next.pos) < 1e-5);
                assert!(prev.rot.dot(next.rot).abs() > 0.99999);
            }
        }
    }

    #[test]
    fn train_exchange_lanes_use_real_platforms_and_avoid_the_other_routes() {
        let mut lib = library();
        let root = eo_data::DataPaths::discover().unwrap().repo_root;
        let models = eo_agents::rail::install(&mut lib, &root, None, true).unwrap();
        let dims = eo_landmarks::subway::dimensions().unwrap();
        let deck = eo_landmarks::subway_deck::build_on_terrain(
            eo_landmarks::subway::station("Embarcadero").unwrap(),
            dims,
            &|_, _| 0.,
        )
        .unwrap();
        let emb = subway_life::build_roster_from_station(&deck, dims);
        let mut network = super::super::Network::from_routes(
            &mut lib,
            eo_agents::feed::Ground::Flat,
            models,
            eo_landmarks::trains::routes().unwrap(),
            &eo_landmarks::trains::Datum::from_deck(&deck),
            None,
            true,
        )
        .unwrap();
        let mut roster = Roster::cast(&lib).unwrap();
        roster.assign_with(&mut network.lines, |level, p| emb.lane_clear(level, p));
        let mut waiting = vec![];
        let mut services = std::collections::HashSet::new();
        for line in &network.lines {
            for lane in line.exchanges.iter().flatten() {
                let station = &line.r.stops[lane.stop].name;
                services.insert((line.r.line.as_str(), station.as_str()));
                for trip in [0, 1] {
                    let (p, _) = lane.walk(trip, 0., true);
                    assert!(waiting.iter().all(|q: &Vec3| q.distance(p.pos) > 0.8));
                    waiting.push(p.pos);
                    if station == "Embarcadero" {
                        let level = if line.tier() == 0 { -3 } else { -2 };
                        assert!(
                            deck.component(level, p.pos.x as f64, p.pos.z as f64)
                                .is_some()
                        );
                    }
                }
            }
        }
        for pair in [
            ("BART", "Embarcadero"),
            ("N", "Embarcadero"),
            ("T", "Chinatown-Rose Pak"),
        ] {
            assert!(services.contains(&pair), "missing {pair:?} in {services:?}");
        }
    }

    #[test]
    fn train_cell_crossings_match_a_fresh_view_with_riders_and_live_signs() {
        let mut lib = library();
        let root = eo_data::DataPaths::discover().unwrap().repo_root;
        let models = eo_agents::rail::install(&mut lib, &root, None, true).unwrap();
        let deck = eo_landmarks::subway_deck::build_on_terrain(
            eo_landmarks::subway::station("Embarcadero").unwrap(),
            eo_landmarks::subway::dimensions().unwrap(),
            &|_, _| 0.,
        )
        .unwrap();
        let mut network = super::super::Network::from_routes(
            &mut lib,
            eo_agents::feed::Ground::Flat,
            models,
            eo_landmarks::trains::routes().unwrap(),
            &eo_landmarks::trains::Datum::from_deck(&deck),
            None,
            true,
        )
        .unwrap();
        let mut roster = Roster::cast(&lib).unwrap();
        roster.assign_with(&mut network.lines, |_, _| true);
        network.riders = Some(roster);

        for name in ["16th Street Mission", "San Francisco 4th & King Street"] {
            let [x, z] = network
                .lines
                .iter()
                .find_map(|line| {
                    let stop = line.r.stops.iter().find(|s| s.name == name)?;
                    Some(line.path.xz[stop.index])
                })
                .unwrap();
            let mut draw = |focus, time| {
                let mut agents = vec![];
                network.append(focus, time, &mut agents, Some(&lib));
                (agents, network.riders.as_ref().unwrap().nearby.len())
            };
            for dx in [-super::super::TILE, super::super::TILE] {
                draw([x + dx, z, 0.], 5.);
                let crossing = draw([x, z, 0.], 137.);
                assert!(crossing.1 > 0, "no waiting places at {name}");
                // A cut away from all lines leaves no local geometry to reuse.
                assert!(draw([50000., 50000., 0.], 137.).0.is_empty());
                assert_eq!(crossing, draw([x, z, 0.], 137.), "{name} from {dx}");
            }
        }
    }

    #[test]
    fn daily_walk_train_publishes_riders_once_and_never_draws_a_second_cast() {
        let lib = library();
        let roster = Roster::cast(&lib).unwrap();
        let sample = |x| {
            let seats = std::cell::RefCell::new(vec![]);
            let mut frame = roster.frame(&lib, [0.; 3], 5.);
            frame.anchors = Some(&seats);
            let mut out = vec![];
            let car = GpuAgent {
                pos: [x, -18., 2.],
                rot: Quat::IDENTITY.to_array(),
                ..Default::default()
            };
            frame.onboard(car, 0, 3, -2, 0, &mut out);
            assert!(out.is_empty());
            seats.into_inner().into_iter().map(|p| p.anchor).collect::<Vec<_>>()
        };
        let first = sample(0.);
        let moved = sample(4.);
        assert!(first.len() >= 3);
        assert_eq!(first.len(), moved.len());
        let mut seen = std::collections::HashSet::new();
        for (a, b) in first.iter().zip(&moved) {
            assert!(seen.insert(a.key));
            assert_eq!(a.key, b.key);
            assert!((b.feet[0] - a.feet[0] - 4.).abs() < 1e-5);
        }
    }

    #[test]
    fn daily_walk_train_retimes_a_held_resident_through_the_door_and_into_a_seat() {
        use eo_sim::activities::{Performance, Pose};
        let lib = library();
        let mut roster = Roster::cast(&lib).unwrap();
        roster.gestures = true;
        let key = 19u32;
        let actor = &roster.cast[key as usize % roster.cast.len()];
        // One held feed entry, out of date throughout the whole test.
        let slot = eo_agents::feed::WalkerSlot {
            action: Some(Performance {
                moving: Some(u64::from(key)),
                pose: Pose::Browse,
                ..Default::default()
            }),
            id: 173,
            index: 0,
            feet: [2., 0., 1.],
            style: actor.style,
            phase: 0.,
            stride_m: actor.stride as f32,
        };
        let stale = GpuAgent {
            model: 7,
            scale: 0.94,
            color: 0xa04b3215,
            pos: slot.feet,
            speed: 0.73,
            clip: CLIP_IDLE,
            clip_phase: 0.31,
            ..Default::default()
        };
        let render = |time, action, step| {
            let mut frame = roster.frame(&lib, [0.; 3], time);
            let p = Place {
                key,
                pos: Vec3::new(1.4, -12., time as f32),
                rot: Quat::from_rotation_y(1.34) * Quat::from_rotation_x(-0.08),
                light: CABIN,
                action,
                walk: 0.,
            };
            let mut direct = vec![];
            frame.perform(p, step, &mut direct);
            assert_eq!(direct.len(), 1);
            let captures = std::cell::RefCell::new(vec![]);
            frame.anchors = Some(&captures);
            let mut extra = vec![];
            frame.perform(p, step, &mut extra);
            assert!(extra.is_empty());
            let mut body = stale;
            assert!(pose_resident(&captures.borrow(), &slot, &mut body, &lib, time).is_none());
            assert_eq!((body.model, body.color), (stale.model, stale.color));
            assert_eq!((body.pos, body.rot, body.steer), (direct[0].pos, direct[0].rot, CABIN));
            assert_eq!((body.speed, body.clip, body.clip_phase), (direct[0].speed, direct[0].clip, direct[0].clip_phase));
            assert!((body.anim - direct[0].anim).abs() < 1e-5);
            body
        };
        let a = render(3.0, Wait, Some((1.2, 0.8)));
        let b = render(3.1, Wait, Some((1.2, 0.92)));
        assert_ne!(a.anim, b.anim);
        let seated = render(5.0, Sit, None);
        assert_eq!(seated.speed, 0.);
        assert_ne!(seated.clip_phase, render(5.25, Sit, None).clip_phase);
        let mut gone = stale;
        assert!(pose_resident(&[], &slot, &mut gone, &lib, 9.).is_none());
        assert_eq!(gone.scale, 0.);
    }

    #[test]
    fn train_riders_follow_each_car_and_leave_its_doorways_clear() {
        let lib = library();
        let roster = Roster::cast(&lib).unwrap();
        let origin = Vec3::new(-14., -18., 9.);
        let rotation = Quat::from_rotation_y(2.1) * Quat::from_rotation_x(-0.11);
        let car = GpuAgent {
            pos: origin.to_array(),
            rot: rotation.to_array(),
            ..Default::default()
        };
        let doors: [&[f32]; 3] = [
            &[-7.202, 0., 7.202],
            &[-8.72, -2.256, 2.256, 8.72],
            &[-6.16, 4.11],
        ];
        for (tier, stops) in doors.iter().enumerate() {
            let sample = |time, c, focus| {
                let mut out = vec![];
                roster
                    .frame(&lib, focus, time)
                    .onboard(c, tier, 3, -2, 0, &mut out);
                out
            };
            let now = sample(5., car, [0.; 3]);
            assert!(now.len() >= 3);
            let models: std::collections::HashSet<_> = now.iter().map(|a| a.model).collect();
            assert_eq!(now.len(), models.len());
            assert_eq!(now, sample(5., car, [0.; 3]));
            assert!(sample(5., car, [500., 500., 0.]).is_empty());
            let later = sample(
                6.,
                GpuAgent {
                    rot: Quat::IDENTITY.to_array(),
                    ..Default::default()
                },
                [0.; 3],
            );
            assert_eq!(now.len(), later.len());
            for (a, b) in now.iter().zip(later) {
                let p = rotation.inverse() * (Vec3::from(a.pos) - origin);
                assert!(p.distance(Vec3::from(b.pos)) < 0.0001);
                assert_eq!(a.model, b.model);
                assert_ne!(a.clip_phase, b.clip_phase);
                assert_eq!(a.steer, CABIN);
                assert!(p.x.abs() < [1.45, 1.20, 1.32][tier]);
                let y = if tier == 2 && p.y > 2. {
                    2.70
                } else {
                    [0.9906, 0.8636, 0.55][tier]
                };
                assert!((p.y - y).abs() < 0.0001);
                if p.y < 2. {
                    assert!(stops.iter().all(|d| (d - p.z).abs() > 1.));
                }
            }
        }
    }

    #[test]
    fn train_platform_walkers_turn_and_wait_behind_the_warning_strip() {
        let lib = library();
        let mut roster = Roster::cast(&lib).unwrap();
        let module = GpuAgent {
            rot: Quat::IDENTITY.to_array(),
            steer: 1.,
            anim: 2.,
            ..Default::default()
        };
        let [edge, floor, width] = geo::platform(false, false);
        for i in 0..36 {
            roster.platform(
                GpuAgent {
                    pos: [0., 0., (i - 18) as f32 * geo::LENGTH],
                    ..module
                },
                PlatformFit {
                    hinge: edge + geo::WARNING,
                    scale: 1.,
                },
                1,
                None,
            );
        }
        let mut walking = false;
        let mut waiting = false;
        for k in 0..50 {
            let mut out = vec![];
            roster
                .frame(&lib, [0.; 3], 0.5 * k as f64)
                .platforms(&mut out);
            for a in out {
                assert!((a.pos[1] - floor).abs() < 0.001);
                assert!(a.pos[0] > edge + geo::WARNING + 0.4 && a.pos[0] < edge + width);
                assert!(a.pos[2].abs() < RANGE + geo::LENGTH * 0.5);
                assert_eq!(a.steer, STATION);
                walking |= a.speed > 0.6;
                waiting |= a.speed == 0.;
            }
        }
        assert!(walking && waiting);
        assert!(roster.nearby.iter().any(|p| matches!(p.action, SitPhone)));
        roster.clear_platforms();
        for i in 0..24 {
            roster.platform(
                GpuAgent {
                    pos: [0., 0., i as f32 * geo::LENGTH],
                    ..module
                },
                PlatformFit {
                    hinge: edge + geo::WARNING,
                    scale: 0.08,
                },
                1,
                None,
            );
        }
        assert!(roster.nearby.is_empty());
        // At a narrow surface stop the first choice is occupied by
        // the near signpost, leaving the other end of the bench free.
        roster.platform(
            GpuAgent {
                pos: [0., 0., 8.],
                anim: 0.,
                ..module
            },
            PlatformFit {
                hinge: edge + geo::WARNING,
                scale: 0.26,
            },
            1,
            Some(-0.86),
        );
        assert_eq!(roster.nearby.len(), 1);
        assert!(roster.nearby[0].pos.z > 8. + 1.5);
    }

    #[test]
    fn train_cabin_contacts_match_rendered_actors_through_door_exchange() {
        let lib = library();
        let mut net = crate::trains::passenger::tests::network();
        let mut roster = Roster::cast(&lib).unwrap();
        roster.assign_with(&mut net.lines, |_, _| true);
        let mut occupied = Vec::new();
        for tier in [0, 1] {
            let (route, line) = net
                .lines
                .iter()
                .enumerate()
                .find(|(_, l)| l.tier() == tier && l.exchanges.iter().any(|b| !b.is_empty()))
                .unwrap();
            let car = line.exchanges.iter().position(|b| !b.is_empty()).unwrap();
            let bays = &line.exchanges[car];
            let lane = bays[0];
            roster.exchanges = vec![lane];
            let id = Ticket {
                route,
                trip: 0,
                car,
            };
            let mut busy = false;
            let mut clear = false;
            for t in [
                0., 2.5, 3., 3.5, 4., 4.5, 5., 6., 7., 8., 9., 10., 11., 12., 14.,
            ] {
                let time = lane.arrival + t;
                let state = line.service.trip(time, id.trip).unwrap();
                let train = line.car(state, car);
                let origin = Vec3::from(train.pos);
                let rotation = Quat::from_array(train.rot);
                let frame = roster.frame(&lib, origin.to_array().map(f64::from), time);
                let mut drawn = vec![];
                frame.onboard(train, tier, route, id.trip, car, &mut drawn);
                frame.in_transit(train, bays, state.stop, id.trip, &mut drawn);
                frame.platforms(&mut drawn);
                roster.occupied(line, id, state, time, &mut occupied);
                for a in drawn.iter().filter(|a| a.steer == CABIN) {
                    let local = (rotation.inverse() * (Vec3::from(a.pos) - origin)).as_dvec3();
                    assert!(
                        occupied.iter().any(|p| p.distance(local) < 0.005),
                        "{tier} {t} {local:?}"
                    );
                }
                let sill = lane.start.with_x(lane.side * (lane.edge + 0.32)).as_dvec3();
                if roster.door_clear(line, id, state, time, sill) {
                    clear = true;
                } else {
                    busy = true;
                }
            }
            assert!(busy && clear);
        }
    }

    #[test]
    fn train_commuters_leave_a_walk_sit_and_exit_route_in_every_bart_bay() {
        use eo_player::rail::Layout::{BartCab, BartCoach};

        let lib = library();
        let mut roster = Roster::cast(&lib).unwrap();
        roster.bart = Some(BartBay::new());
        // Exercise every seating pattern at both ends, with the opposite
        // bay in a different configuration and a passenger at the far door.
        for pattern in 0..=255 {
            let key = pattern | ((255 - pattern) << 8);
            let mut people = vec![DVec3::new(0.58, BartCab.floor(), 7.202)];
            let mut roles = [[0; 2]; 2];
            let mut long_bench = vec![];
            places(&roster, 0, key, |_, x, y, z, yaw, action| {
                let p = Vec3::new(x, y, z).as_dvec3();
                assert!(people.iter().all(|q| q.distance(p) > 0.70));
                people.push(p);
                if matches!(action, Sit | SitPhone) {
                    let facing = (Quat::from_rotation_y(yaw) * Vec3::Z).as_dvec3();
                    for layout in [BartCab, BartCoach] {
                        assert!(layout.seats().iter().any(|seat| {
                            seat.feet.distance(p) < 0.001 && seat.facing.dot(facing) > 0.999
                        }));
                    }
                    if z > 0. && x < 0. {
                        long_bench.push(z);
                    }
                    roles[usize::from(z < 0.)][usize::from(x < 0.)] |=
                        if action == Sit { 1 } else { 2 };
                }
            });
            // Both sides have someone resting and someone using a phone.
            assert_eq!(roles, [[3; 2]; 2]);
            // No stretch of more than three empty seats between passengers.
            long_bench.sort_by(f32::total_cmp);
            assert_eq!(long_bench.len(), 3);
            assert!(long_bench.windows(2).all(|pair| pair[1] - pair[0] < 1.88));
            for (car, side) in [(BartCab, 1.), (BartCoach, -1.)] {
                let mut player = car.board(-side, 0.);
                let dx = player.feet().x;
                player.step(1., -dx * DVec3::X, 0., false, &people);
                player.step(1., side * DVec3::Z * 2.24, 0., false, &people);
                let aisle = player.feet();
                assert!((aisle.z - side * 2.24).abs() < 0.001);
                player.look(-side * DVec3::X);
                player.step(3., DVec3::ZERO, 0., true, &people);
                assert!(player.is_seated());
                assert!(people.iter().all(|p| p.distance(player.feet()) >= 0.40));
                player.step(3., DVec3::ZERO, 0., true, &people);
                assert_eq!(player.feet(), aisle);
                player.step(1., -side * DVec3::X * 0.48, 0., false, &people);
                player.step(1., side * DVec3::Z * (7.202 - 2.24), 0., false, &people);
                assert!((player.feet().z - side * 7.202).abs() < 0.001);
                assert!(player.step(1., -side * DVec3::X * 1.5, -side, false, &people));
            }
        }
    }

    #[test]
    fn train_commuters_hold_the_screen_between_both_hands_on_a_grade() {
        use eo_agents::{pose_edit::Side, rocketbox::JOINTS};
        // Run the same hand lookup as the platform and onboard renderer.
        for (right, eye) in [
            (Vec3::new(-0.062, 0.955, 0.142), Vec3::new(0., 1.30, -0.03)),
            (Vec3::new(-0.062, 0.93, 0.162), Vec3::new(0., 1.20, -0.055)),
            (Vec3::new(-0.062, 0.804, 0.198), Vec3::new(0., 1.18, -0.01)),
            (Vec3::new(-0.062, 0.833, 0.215), Vec3::new(0., 1.28, 0.01)),
        ] {
            let left = right + Vec3::new(0.124, -0.028, -0.020);
            let car = Quat::from_rotation_y(1.68) * Quat::from_rotation_x(-0.10);
            let origin = Vec3::new(63., -14., 209.);
            let body = GpuAgent {
                scale: 1.,
                pos: origin.to_array(),
                rot: car.to_array(),
                ..Default::default()
            };
            let mut lib = phone_library();
            let mut bind = vec![[0.; 3]; JOINTS.len()];
            let hand = Side::Right;
            bind[hand.j("Hand")] = right.to_array();
            bind[hand.j("Finger1")] = (right + Vec3::new(-0.03, 0.05, 0.07)).to_array();
            bind[hand.j("Finger2")] = (right + Vec3::new(0., 0.06, 0.08)).to_array();
            bind[hand.j("Finger4")] = (right + Vec3::new(0.03, 0.05, 0.07)).to_array();
            bind[Side::Left.j("Hand")] = left.to_array();
            lib.meta.motion.group_bind.push(bind);
            let phone = person_held_phone_instance(&lib, &body, Family::SitBenchPhone).unwrap();
            let frame = car.inverse() * Quat::from_array(phone.rot);
            let center = car.inverse() * (Vec3::from(phone.pos) - origin);
            let screen = frame * Vec3::Z;
            let up = frame * Vec3::Y;
            assert!(screen.dot((eye - center).normalize()) > 0.9);
            assert!(up.y > 0.8 && center.x.abs() < 0.015);
            let lower = center - up * (eo_agents::rig::PHONE_M[1] * 0.5);
            assert!(lower.distance(right) < 0.07 && lower.distance(left) < 0.08);
        }
    }

    #[test]
    fn train_commuters_rest_only_in_an_enabled_cabin_with_the_extra_loop() {
        let mut lib = library();
        let original = GpuAgent {
            clip: 1,
            clip_phase: 0.281,
            steer: CABIN,
            ..Default::default()
        };
        let render = |lib: &Library, mut body: GpuAgent, family, key, time, enabled| {
            resting_pose(lib, &mut body, family, key, time, enabled);
            body
        };
        let sample =
            |lib: &Library, enabled| render(lib, original, Family::SitBench, 4, 1., enabled);
        assert_eq!(sample(&lib, true), original);
        let mo = &mut lib.meta.motion;
        let first = mo.slot_frames[1];
        mo.loops[1].push(LoopMeta {
            family: Family::SitBenchRest,
            first,
            frames: 60,
            seconds: 7.5,
            ..Default::default()
        });
        mo.slot_frames[1] += 61;
        assert_eq!(sample(&lib, false), original);
        assert_eq!(
            render(&lib, original, Family::SitBench, 0, 1., true),
            original
        );
        assert_eq!(
            render(&lib, original, Family::SitBenchPhone, 4, 1., true),
            original
        );
        let platform = GpuAgent {
            steer: STATION,
            ..original
        };
        assert_eq!(
            render(&lib, platform, Family::SitBench, 4, 1., true),
            platform
        );
        let resting = sample(&lib, true);
        assert_ne!(resting.clip_phase, original.clip_phase);
        assert_eq!(
            render(&lib, original, Family::SitBench, 4, 8.5, true),
            resting
        );
        assert_eq!(
            GpuAgent {
                clip_phase: original.clip_phase,
                ..resting
            },
            original
        );
    }

    #[test]
    fn train_commuters_reserve_the_players_outfit_when_alternatives_exist() {
        let mut lib = library();
        lib.meta.people_models.truncate(3);
        lib.meta.model_names = vec![
            "business-female-01".into(),
            super::super::JACKET_AVATAR.into(),
            "business-male-02".into(),
        ];
        lib.meta.player_model = 1;
        let models = |lib: &Library, reserve| {
            Roster::cast_for(lib, reserve)
                .unwrap()
                .cast
                .into_iter()
                .map(|a| a.model)
                .collect::<Vec<_>>()
        };
        assert!(models(&lib, false).contains(&1));
        assert_eq!(models(&lib, true), [0, 2]);
        lib.meta.people_models = vec![1];
        assert_eq!(models(&lib, true), [1]);
    }

    #[test]
    fn train_commuters_never_duplicate_a_short_cast_to_fill_chairs() {
        let mut lib = library();
        lib.meta.player_model = u32::MAX;
        lib.meta.people_models.truncate(4);
        let mut roster = Roster::cast(&lib).unwrap();
        roster.bart = Some(BartBay::new());
        let car = GpuAgent {
            rot: Quat::IDENTITY.to_array(),
            ..Default::default()
        };
        let mut out = vec![];
        roster
            .frame(&lib, [0.; 3], 8.)
            .onboard(car, 0, 0, 0, 0, &mut out);
        let unique: std::collections::HashSet<_> = out.iter().map(|p| p.model).collect();
        assert_eq!(out.len(), unique.len());
        assert_eq!(unique.len(), 4);
    }

    #[test]
    fn train_missing_motions_do_not_put_standing_people_in_chairs() {
        let mut lib = Library::default();
        assert!(Roster::cast(&lib).is_none());
        lib.meta.people_models.push(0);
        let roster = Roster::cast(&lib).unwrap();
        let mut out = vec![];
        let car = GpuAgent {
            rot: Quat::IDENTITY.to_array(),
            ..Default::default()
        };
        roster
            .frame(&lib, [0.; 3], 5.)
            .onboard(car, 0, 0, 0, 0, &mut out);
        assert_eq!(out.len(), 1);
        assert!(out[0].pos[0].abs() < 0.1);
    }
}
