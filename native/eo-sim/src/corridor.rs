//! Corridor flow: the through traffic of the long roads that run out of the
//! local simulation's window (the Golden Gate Bridge and its approaches, the
//! state routes through the Presidio, Marina Boulevard), and the walkers on
//! the bridge's walk, stepped on the world's one clock (`World::step`).
//!
//! The local simulation (`region`) moves 42 cars about a focus inside its
//! 240 m window; nothing it does reaches the far deck of a bridge seen from a
//! headland. This layer is separate from that pool and much simpler:
//!
//!   * each corridor way is a 3-D centreline in travel order with parallel
//!     lanes at fixed offsets (the caller lays them on the drawn deck or road);
//!   * vehicles arrive at the way's start at the way's hourly flow (seeded
//!     exponential gaps, so a run replays), follow their leader by the
//!     intelligent driver model (Treiber, Hennecke and Helbing 2000, Phys. Rev.
//!     E 62, 1805: `a [1 - (v/v0)^4 - (s*/s)^2]`, `s* = s0 + v T + v dv / 2
//!     sqrt(a b)`) with the driving model's own acceleration, comfortable
//!     deceleration and bumper gap (`consts::ACCEL`, `FOLLOW_DECEL`,
//!     `MIN_BUMPER_GAP`) and the time gap the standards table gives, change
//!     lane when the next lane lets them go faster and its follower keeps a
//!     safe gap (the incentive and safety tests of MOBIL, Kesting, Treiber and
//!     Helbing 2007, Transp. Res. Rec. 1999, 86-94), and leave at its end;
//!   * at the start, and when the clock jumps by more than `REFILL_JUMP_H`
//!     between two steps, every lane is filled at the hour's equilibrium
//!     spacing, so a still taken a second after a jump has the road's traffic
//!     on it and not a front advancing from the start; a clock that runs on
//!     (or moves by less) only changes the arrival rate;
//!   * the player's cars and the player on foot (`set_obstacles`) are vehicles ahead like any
//!     other: a mover brakes for one in its lane, stops the minimum gap short of it, and does not
//!     change into a lane where one stands beside it;
//!   * a way may continue onto another (`WaySpec::next`, a road whose count
//!     changes at a junction): at its end a mover goes on along the next way
//!     at the share of the flow the next way carries on from it (the rest
//!     leave by the junction's other branch), and the next way's own arrivals
//!     are what its flow adds to that.
//!
//! Output: one `CorridorInstance` per vehicle or walker, in world metres
//! with its height (the caller's centreline carries it), heading and pitch.
//! Ways marked `handover` (streets the local simulation also drives) leave
//! out the vehicles inside the local window round the focus, so the two
//! layers never draw two cars on one lane; ways the local simulation does
//! not drive (the caller removes them from its network) draw everywhere.

use crate::vehicles::TrafficObstacle;
use crate::consts::{ACCEL, DRIVER_PACE_MIN, DRIVER_PACE_SPAN, FOLLOW_DECEL, LOCAL_RECYCLE_RADIUS, MIN_BUMPER_GAP, PED_CRUISE_MAX, PED_CRUISE_MIN, PRESENTED_LENGTH, TRAFFIC_KIND_MIX};
use crate::output::{CorridorInstance, FLAG_BRAKING, KIND_WALKER_BASE};
use crate::pedestrians::cadence_for_speed;
use crate::consts::{WALKER_LEN_M, WALKER_SLOW_GAP_M};
use crate::rng::Mulberry32;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

/// What travels a way.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Travel {
    Vehicles,
    Walkers,
}

/// One directed way: its centreline in travel order, its lanes, its speed and its flow.
#[derive(Clone, Debug)]
pub struct WaySpec {
    pub name: String,
    /// Centreline (x, y, z), world metres, in travel order.
    pub points: Vec<[f64; 3]>,
    /// Lane centres, metres to the right of the centreline (facing travel).
    pub lanes: Vec<f64>,
    /// Desired speed before the driver's pace: the posted limit (survey), or
    /// a walker's cruise (the crowd's draw).
    pub speed_mps: f64,
    /// Arrivals per hour, hour 0..23 (local time): the hour's centre is h + 0.5.
    pub flow_vph: [f64; 24],
    /// Vehicle kinds (`TRAFFIC_KIND_MIX` order: sedan, taxi, truck, bus).
    pub mix: [f64; 4],
    pub travel: Travel,
    /// Per point: the stretch from it to the next draws nothing (a tunnel).
    pub hidden: Vec<bool>,
    /// The local simulation also drives this way: inside its window the local cars are drawn instead.
    pub handover: bool,
    /// The way (an index into the specs given to `Corridors::new`) whose start
    /// is this way's end: movers go on along it (see the module notes).
    pub next: Option<usize>,
}

/// A clock jump (hours, either way, across midnight too) between two steps
/// that refills the lanes. INFERRED: a quarter of the hourly flow's step, so
/// a set clock (a shot's hour, a time picked in the menu) refills and a
/// running one never does.
pub const REFILL_JUMP_H: f64 = 0.25;
/// Share of a vehicle's following gap used to fill a walk, and the clear
/// length needed to enter it (inferred).
const WALKER_FILL_GAP_SHARE: f64 = 0.3;
const WALKER_ENTRY_CLEAR_M: f64 = 0.5;
/// The clear length a vehicle needs at a way's start to enter: half its
/// equilibrium following gap (INFERRED, a merge that brakes its follower a little).
const VEHICLE_ENTRY_GAP_SHARE: f64 = 0.5;

/// The car-following parameters.
#[derive(Clone, Copy, Debug)]
pub struct Params {
    /// IDM desired time gap, s (the standards table's following time gap).
    pub time_gap_s: f64,
    pub accel: f64,
    pub decel: f64,
    pub min_gap_m: f64,
    /// MOBIL's incentive threshold and safe braking, m/s2.
    pub change_threshold: f64,
    pub safe_decel: f64,
    /// Seconds a lane change takes across one lane.
    pub change_s: f64,
}

impl Params {
    /// The driving model's own accelerations and gap with the table's time gap.
    /// The lane change's incentive (0.2 m/s2), safe braking (4 m/s2) and duration
    /// (the MOBIL paper's defaults: threshold 0.1-0.2, b_safe 4) are INFERRED;
    /// the 3 s a change takes is INFERRED from a lateral move of one lane at
    /// about 1.2 m/s.
    pub fn with_time_gap(time_gap_s: f64) -> Self {
        Params { time_gap_s, accel: ACCEL, decel: FOLLOW_DECEL, min_gap_m: MIN_BUMPER_GAP, change_threshold: 0.2, safe_decel: 4.0, change_s: 3.0 }
    }
}

#[derive(Clone, Copy, Debug)]
struct Mover {
    id: u32,
    s: f64,
    v: f64,
    v0: f64,
    len: f64,
    lane: u16,
    /// Lateral offset now and where a change started from, and its progress 0..1 (1: settled).
    lat_from: f64,
    change_t: f64,
    kind: u16,
    travelled: f64,
    gait: f64,
    braking: bool,
    change_clock: f64,
}

/// Something in the road that is not of this layer, as last told: its speed is found from where
/// it was before.
#[derive(Clone, Copy, Debug)]
struct Obstacle {
    body: TrafficObstacle,
    /// Its height (m), when its teller knows it.
    y: Option<f64>,
    vel: [f64; 2],
    /// Where it was and when its speed was last taken.
    from: ([f64; 2], f64),
}

/// An obstacle on a way: the arc of its middle, metres right of the centreline, its half length
/// along and half width across, and its speed along.
#[derive(Clone, Copy, Debug)]
struct OnWay {
    s: f64,
    lat: f64,
    along: f64,
    across: f64,
    v: f64,
}

/// Half a car's width, for what of a lane an obstacle takes (m).
const HALF_WIDTH_M: f64 = 0.95;
/// The hardest a mover brakes for what has come out in front of it (m/s2).
const HARD_BRAKE_MPS2: f64 = 9.0;

struct Way {
    spec: WaySpec,
    cum: Vec<f64>,
    /// Mitred right normals per point (x, z).
    normal: Vec<[f64; 2]>,
    len: f64,
    movers: Vec<Mover>,
    next_arrival_s: f64,
    /// The way movers go on along (an index into `Corridors::ways`), and the ways that feed this one.
    next: Option<usize>,
    fed_by: Vec<usize>,
}

/// The corridor layer.
pub struct Corridors {
    ways: Vec<Way>,
    params: Params,
    seed: u32,
    rng: Mulberry32,
    next_id: u32,
    /// The hour the lanes were last filled at (NaN: never).
    filled_hour: f64,
    /// The hour the last step ran at (NaN: none yet).
    last_hour: f64,
    /// The hour to run at, written by the caller from any thread (f64 bits).
    hour: Arc<AtomicU64>,
    pub out: Vec<CorridorInstance>,
    time: f64,
    obstacles: Vec<Obstacle>,
}

fn lerp(a: f64, b: f64, t: f64) -> f64 {
    a + (b - a) * t
}

impl Way {
    fn new(spec: WaySpec) -> Option<Self> {
        if spec.points.len() < 2 || spec.lanes.is_empty() {
            return None;
        }
        let mut cum = vec![0.0];
        for w in spec.points.windows(2) {
            let d = (w[1][0] - w[0][0]).hypot(w[1][2] - w[0][2]);
            cum.push(cum.last().unwrap() + d);
        }
        let len = *cum.last().unwrap();
        if len < 1.0 {
            return None;
        }
        let n = spec.points.len();
        let seg_normal = |i: usize| {
            let (a, b) = (spec.points[i], spec.points[i + 1]);
            let (dx, dz) = (b[0] - a[0], b[2] - a[2]);
            let l = dx.hypot(dz).max(1e-9);
            // right of travel: (-dz, dx) with x east and z south.
            [-dz / l, dx / l]
        };
        let mut normal = Vec::with_capacity(n);
        for i in 0..n {
            let nn = if i == 0 {
                seg_normal(0)
            } else if i == n - 1 {
                seg_normal(n - 2)
            } else {
                let (p, q) = (seg_normal(i - 1), seg_normal(i));
                let m = [p[0] + q[0], p[1] + q[1]];
                let l = m[0].hypot(m[1]);
                if l < 1e-6 {
                    q
                } else {
                    // mitre: the offset keeps its width through the bend (capped at 2x).
                    let cos_half = ((m[0] * q[0] + m[1] * q[1]) / l).max(0.5);
                    [m[0] / l / cos_half, m[1] / l / cos_half]
                }
            };
            normal.push(nn);
        }
        let mut hidden = spec.hidden.clone();
        hidden.resize(n, false);
        let spec = WaySpec { hidden, ..spec };
        Some(Way { spec, cum, normal, len, movers: vec![], next_arrival_s: 0.0, next: None, fed_by: vec![] })
    }

    /// (segment, t) at arc `s`.
    fn locate(&self, s: f64) -> (usize, f64) {
        let s = s.clamp(0.0, self.len);
        let i = match self.cum.binary_search_by(|c| c.total_cmp(&s)) {
            Ok(i) => i.min(self.cum.len() - 2),
            Err(i) => i.saturating_sub(1).min(self.cum.len() - 2),
        };
        let span = (self.cum[i + 1] - self.cum[i]).max(1e-9);
        (i, ((s - self.cum[i]) / span).clamp(0.0, 1.0))
    }

    /// The point `lat` metres right of the centreline at arc `s`, its heading and pitch.
    fn pose(&self, s: f64, lat: f64) -> ([f64; 3], f64, f64, bool) {
        let (i, t) = self.locate(s);
        let (a, b) = (self.spec.points[i], self.spec.points[i + 1]);
        let (na, nb) = (self.normal[i], self.normal[i + 1]);
        let n = [lerp(na[0], nb[0], t), lerp(na[1], nb[1], t)];
        let p = [lerp(a[0], b[0], t) + n[0] * lat, lerp(a[1], b[1], t), lerp(a[2], b[2], t) + n[1] * lat];
        let (dx, dy, dz) = (b[0] - a[0], b[1] - a[1], b[2] - a[2]);
        let heading = dx.atan2(dz);
        let pitch = dy.atan2(dx.hypot(dz).max(1e-6));
        (p, heading, pitch, self.spec.hidden[i])
    }

    /// A mover's lateral offset now.
    fn lat_of(&self, m: &Mover) -> f64 {
        let t = m.change_t * m.change_t * (3.0 - 2.0 * m.change_t);
        lerp(m.lat_from, self.spec.lanes[m.lane as usize], t)
    }

    /// The obstacles that stand on or near this way.
    fn on_way(&self, obstacles: &[Obstacle]) -> Vec<OnWay> {
        let widest = self.spec.lanes.iter().fold(0.0f64, |w, l| w.max(l.abs())) + 6.0;
        obstacles
            .iter()
            .filter_map(|o| {
                let [x, z] = o.body.pos;
                // the nearest stretch: (distance, arc, right of it, its direction, height)
                let mut best: Option<(f64, f64, f64, [f64; 2], f64)> = None;
                for (i, w) in self.spec.points.windows(2).enumerate() {
                    let (dx, dz) = (w[1][0] - w[0][0], w[1][2] - w[0][2]);
                    let len = dx.hypot(dz);
                    if len < 1e-9 {
                        continue;
                    }
                    let dir = [dx / len, dz / len];
                    let along = (x - w[0][0]) * dir[0] + (z - w[0][2]) * dir[1];
                    let t = along.clamp(0.0, len);
                    let away = (x - w[0][0] - dir[0] * t).hypot(z - w[0][2] - dir[1] * t);
                    if away < widest && best.is_none_or(|b| away < b.0) {
                        let right = (x - w[0][0]) * -dir[1] + (z - w[0][2]) * dir[0];
                        best = Some((away, self.cum[i] + t, right, dir, lerp(w[0][1], w[1][1], t / len)));
                    }
                }
                let (_, s, lat, dir, y) = best?;
                // on a deck above, or a road below
                if o.y.is_some_and(|at| (at - y).abs() > 3.0) {
                    return None;
                }
                let (sn, cs) = o.body.yaw.sin_cos();
                let (cos, sin) = ((sn * dir[0] + cs * dir[1]).abs(), (sn * dir[1] - cs * dir[0]).abs());
                Some(OnWay {
                    s,
                    lat,
                    along: 0.5 * (cos * o.body.length + sin * o.body.width),
                    across: 0.5 * (sin * o.body.length + cos * o.body.width),
                    v: (o.vel[0] * dir[0] + o.vel[1] * dir[1]).max(0.0),
                })
            })
            .collect()
    }

    /// The nearest obstacle ahead of `m` in its way through offsets `lat` and `to`: (bumper gap,
    /// its speed). One at the mover's own place is the mover's own body, as physics sees it.
    fn ahead_of(&self, on_way: &[OnWay], m: &Mover, lat: f64, to: f64) -> Option<(f64, f64)> {
        on_way
            .iter()
            .filter(|o| o.s - m.s > 2.0 || o.s > m.s && (o.lat - lat).abs() > 1.0)
            .filter(|o| (o.lat - lat).abs() < o.across + HALF_WIDTH_M || (o.lat - to).abs() < o.across + HALF_WIDTH_M)
            .map(|o| (o.s - o.along - (m.s + m.len * 0.5), o.v))
            .min_by(|a, b| a.0.total_cmp(&b.0))
    }

    fn flow_at(&self, hour: f64) -> f64 {
        // walkers: the hour's own value (the walk opens and closes on the
        // hour; between hours it would leak past the gate's times).
        if self.spec.travel == Travel::Walkers {
            return self.spec.flow_vph[(hour.rem_euclid(24.0).floor() as usize) % 24].max(0.0);
        }
        // vehicles: hourly values at the hours' centres, linear between them.
        let h = (hour - 0.5).rem_euclid(24.0);
        let (i, t) = (h.floor() as usize % 24, h - h.floor());
        lerp(self.spec.flow_vph[i], self.spec.flow_vph[(i + 1) % 24], t).max(0.0)
    }
}

/// The IDM acceleration of a follower at speed `v` (desired `v0`) behind a gap `gap` closing at `dv`.
pub fn idm_accel(p: &Params, v: f64, v0: f64, gap: Option<(f64, f64)>) -> f64 {
    let free = 1.0 - (v / v0.max(0.1)).powi(4);
    let inter = match gap {
        Some((g, dv)) => {
            let s_star = p.min_gap_m + (v * p.time_gap_s + v * dv / (2.0 * (p.accel * p.decel).sqrt())).max(0.0);
            (s_star / g.max(0.1)).powi(2)
        }
        None => 0.0,
    };
    p.accel * (free - inter)
}

/// The equilibrium bumper gap at speed `v` (IDM, free term ignored).
fn equilibrium_gap(p: &Params, v: f64) -> f64 {
    p.min_gap_m + v * p.time_gap_s
}

impl Corridors {
    pub fn new(specs: Vec<WaySpec>, params: Params, seed: u32) -> Self {
        // the specs' indices to the kept ways' (a way too short to drive is left out).
        let mut index = vec![None; specs.len()];
        let mut ways: Vec<Way> = vec![];
        let mut nexts = vec![];
        for (i, spec) in specs.into_iter().enumerate() {
            let next = spec.next;
            if let Some(w) = Way::new(spec) {
                index[i] = Some(ways.len());
                nexts.push(next);
                ways.push(w);
            }
        }
        for (wi, next) in nexts.into_iter().enumerate() {
            let to = next.and_then(|j| index.get(j).copied().flatten()).filter(|&j| j != wi && ways[j].spec.travel == ways[wi].spec.travel);
            ways[wi].next = to;
            if let Some(j) = to {
                ways[j].fed_by.push(wi);
            }
        }
        Corridors { ways, params, seed, rng: Mulberry32::new(seed.wrapping_add(0x5eed)), next_id: 1, filled_hour: f64::NAN, last_hour: f64::NAN, hour: Arc::new(AtomicU64::new(12f64.to_bits())), out: vec![], time: 0.0, obstacles: vec![] }
    }

    /// What is in the road besides this layer's own, each with its height when known.
    pub fn set_obstacles(&mut self, bodies: impl IntoIterator<Item = (TrafficObstacle, Option<f64>)>) {
        let time = self.time;
        let was = std::mem::take(&mut self.obstacles);
        self.obstacles = bodies
            .into_iter()
            .map(|(body, y)| {
                let near = |o: &&Obstacle| (o.body.pos[0] - body.pos[0]).hypot(o.body.pos[1] - body.pos[1]);
                let last = was.iter().filter(|o| near(o) < 4.0 && (o.body.length - body.length).abs() < 0.1).min_by(|a, b| near(a).total_cmp(&near(b)));
                let (mut vel, mut from) = last.map_or(([0.0; 2], (body.pos, time)), |o| (o.vel, o.from));
                let dt = time - from.1;
                if dt >= 0.1 {
                    vel = [(body.pos[0] - from.0[0]) / dt, (body.pos[1] - from.0[1]) / dt];
                    from = (body.pos, time);
                }
                Obstacle { body, y, vel, from }
            })
            .collect();
    }

    /// A stopped through-car handed to the local player no longer follows its way.
    pub(crate) fn take_vehicle(&mut self, id: u32) {
        for way in &mut self.ways {
            if let Some(i) = way.movers.iter().position(|car| car.id == id) {
                way.movers.remove(i);
                break;
            }
        }
        self.out.retain(|car| car.id != id);
    }

    /// Seconds stepped since the layer was built (its own clock: the walkers' clip phase).
    pub fn time(&self) -> f64 {
        self.time
    }

    /// The share of way `wi`'s movers that go on along its next way at `hour`
    /// (the next way's flow over this one's, at most all of them).
    fn carry_share(&self, wi: usize, hour: f64) -> f64 {
        let w = &self.ways[wi];
        match w.next {
            Some(j) => {
                let (q, qn) = (w.flow_at(hour), self.ways[j].flow_at(hour));
                if q > 0.0 { (qn / q).min(1.0) } else { 0.0 }
            }
            None => 0.0,
        }
    }

    /// Way `wi`'s own arrivals per hour at its start: its flow less what its feeding ways carry onto it.
    fn own_arrivals(&self, wi: usize, hour: f64) -> f64 {
        let fed: f64 = self.ways[wi].fed_by.iter().map(|&k| self.ways[k].flow_at(hour) * self.carry_share(k, hour)).sum();
        (self.ways[wi].flow_at(hour) - fed).max(0.0)
    }

    /// The handle the caller writes the hour through (local time, hours).
    pub fn hour_handle(&self) -> Arc<AtomicU64> {
        self.hour.clone()
    }

    pub fn ways(&self) -> usize {
        self.ways.len()
    }

    pub fn movers(&self) -> usize {
        self.ways.iter().map(|w| w.movers.len()).sum()
    }

    /// Per way: its name, its movers and its length, m.
    pub fn way_movers(&self) -> Vec<(String, usize, f64)> {
        self.ways.iter().map(|w| (w.spec.name.clone(), w.movers.len(), w.len)).collect()
    }

    fn hour(&self) -> f64 {
        f64::from_bits(self.hour.load(Ordering::Relaxed))
    }

    fn new_mover(&mut self, travel: Travel, mix: &[f64; 4], speed: f64, lane: u16, lat: f64, s: f64) -> Mover {
        let id = self.next_id;
        self.next_id = self.next_id.wrapping_add(1).max(1);
        let (kind, len, v0) = match travel {
            Travel::Vehicles => {
                let total: f64 = mix.iter().sum::<f64>().max(1e-9);
                let mut d = self.rng.next_f64() * total;
                let mut kind = 0u16;
                for (k, m) in mix.iter().enumerate() {
                    if d < *m {
                        kind = k as u16;
                        break;
                    }
                    d -= m;
                }
                let pace = DRIVER_PACE_MIN + DRIVER_PACE_SPAN * self.rng.next_f64();
                (kind, PRESENTED_LENGTH[kind as usize] as f64, speed * pace)
            }
            Travel::Walkers => {
                // the crowd's cruise range (`PED_CRUISE_MIN`..`MAX`).
                let v = PED_CRUISE_MIN + (PED_CRUISE_MAX - PED_CRUISE_MIN) * self.rng.next_f64();
                (KIND_WALKER_BASE, WALKER_LEN_M, v)
            }
        };
        let gait = self.rng.next_f64() * std::f64::consts::TAU;
        Mover { id, s, v: v0, v0, len, lane, lat_from: lat, change_t: 1.0, kind, travelled: self.rng.next_f64() * 1000.0, gait, braking: false, change_clock: self.rng.next_f64() }
    }

    /// Fill every lane at the hour's equilibrium spacing (seeded by the hour, so a still replays).
    fn fill(&mut self, hour: f64) {
        self.rng = Mulberry32::new(self.seed.wrapping_add((hour * 60.0).round() as u32).wrapping_add(0x5eed));
        let p = self.params;
        for wi in 0..self.ways.len() {
            let (flow, lanes, len, speed, travel, mix) = {
                let w = &self.ways[wi];
                (w.flow_at(hour), w.spec.lanes.clone(), w.len, w.spec.speed_mps, w.spec.travel, w.spec.mix)
            };
            let mut movers = vec![];
            let per_lane = flow / lanes.len() as f64; // vehicles per hour per lane
            if per_lane > 0.0 {
                for (k, &lat) in lanes.iter().enumerate() {
                    // headways: a shifted exponential (the following gap at the
                    // desired speed, then a random part), its mean the lane's
                    // flow, so the lane holds its flow up to the gap's capacity.
                    let mean_h = 3600.0 / per_lane;
                    let mut s = self.rng.next_f64() * mean_h * speed;
                    while s < len {
                        let m = self.new_mover(travel, &mix, speed, k as u16, lat, s);
                        let min_space = m.len + equilibrium_gap(&p, m.v0) * if travel == Travel::Walkers { WALKER_FILL_GAP_SHARE } else { 1.0 };
                        let min_h = min_space / m.v0.max(0.1);
                        movers.push(m);
                        let h = min_h + -(1.0 - self.rng.next_f64()).ln() * (mean_h - min_h).max(0.0);
                        s += h * m.v0;
                    }
                }
            }
            let w = &mut self.ways[wi];
            w.movers = movers;
            w.next_arrival_s = self.time;
        }
        self.filled_hour = hour;
    }

    /// The lane of way `wi` whose last mover has cleared `need` metres at its start, from `k0` on.
    fn clear_lane(&self, wi: usize, k0: usize, need: f64) -> Option<usize> {
        let w = &self.ways[wi];
        let nl = w.spec.lanes.len();
        let clear = |k: usize| w.movers.iter().filter(|o| o.lane == k as u16).map(|o| o.s - o.len).fold(f64::INFINITY, f64::min) >= need;
        (0..nl).map(|j| (k0 + j) % nl).find(|&k| clear(k))
    }

    /// The clear length a mover needs at a way's start.
    fn entry_need(&self, m: &Mover) -> f64 {
        m.len + if m.kind >= KIND_WALKER_BASE { WALKER_ENTRY_CLEAR_M } else { equilibrium_gap(&self.params, m.v0) * VEHICLE_ENTRY_GAP_SHARE }
    }

    /// Movers past their way's end: on along the next way (at its carry
    /// share, into the lane nearest where they are, easing across from
    /// there), else they leave.
    fn hand_on(&mut self, hour: f64) {
        for wi in 0..self.ways.len() {
            let len = self.ways[wi].len;
            if !self.ways[wi].movers.iter().any(|m| m.s >= len) {
                continue;
            }
            let (done, keep): (Vec<Mover>, Vec<Mover>) = std::mem::take(&mut self.ways[wi].movers).into_iter().partition(|m| m.s >= len);
            self.ways[wi].movers = keep;
            let Some(j) = self.ways[wi].next else { continue };
            let share = self.carry_share(wi, hour);
            for mut m in done {
                if self.rng.next_f64() >= share {
                    continue;
                }
                // where it is (the end of this way) across the next way's start.
                let lat_end = self.lane_at(wi, &m);
                let (p, _, _, _) = self.ways[wi].pose(len, lat_end);
                let nw = &self.ways[j];
                let (a, n) = (nw.spec.points[0], nw.normal[0]);
                let lat = (p[0] - a[0]) * n[0] + (p[2] - a[2]) * n[1];
                let nearest = (0..nw.spec.lanes.len()).min_by(|&x, &y| (nw.spec.lanes[x] - lat).abs().total_cmp(&(nw.spec.lanes[y] - lat).abs())).unwrap_or(0);
                let need = self.entry_need(&m);
                let Some(k) = self.clear_lane(j, nearest, need) else { continue };
                m.s -= len;
                m.lane = k as u16;
                m.lat_from = lat;
                m.change_t = 0.0;
                self.ways[j].movers.push(m);
            }
        }
    }

    /// A mover's lateral offset now (across a lane change).
    fn lane_at(&self, wi: usize, m: &Mover) -> f64 {
        let to = self.ways[wi].spec.lanes[m.lane as usize];
        let t = m.change_t * m.change_t * (3.0 - 2.0 * m.change_t);
        lerp(m.lat_from, to, t)
    }

    /// One fixed step. `focus`: the local simulation's focus (x, z), for the hand-over.
    pub fn step(&mut self, dt: f64, focus: Option<[f64; 2]>) {
        self.time += dt;
        let hour = self.hour();
        // a jump of the clock refills (wrapped across midnight); a running clock only moves the rates.
        let jump = ((hour - self.last_hour + 12.0).rem_euclid(24.0) - 12.0).abs();
        if !self.filled_hour.is_finite() || !(jump <= REFILL_JUMP_H) {
            self.fill(hour);
        }
        self.last_hour = hour;
        let p = self.params;
        for wi in 0..self.ways.len() {
            // arrivals at the start, exponential gaps at the hour's own flow.
            let flow = self.own_arrivals(wi, hour);
            if flow > 0.0 {
                while self.ways[wi].next_arrival_s <= self.time {
                    let (lanes, speed, travel, mix) = {
                        let w = &self.ways[wi];
                        (w.spec.lanes.clone(), w.spec.speed_mps, w.spec.travel, w.spec.mix)
                    };
                    let k0 = ((self.rng.next_f64() * lanes.len() as f64) as usize).min(lanes.len() - 1);
                    let mut m = self.new_mover(travel, &mix, speed, k0 as u16, lanes[k0], 0.0);
                    // the drawn lane, else the next lane whose last mover has cleared the entry.
                    let free = self.clear_lane(wi, k0, self.entry_need(&m));
                    let w = &mut self.ways[wi];
                    if let Some(k) = free {
                        m.lane = k as u16;
                        m.lat_from = lanes[k];
                        let k = k as u16;
                        if let Some(lead) = w.movers.iter().filter(|o| o.lane == k).min_by(|a, b| a.s.total_cmp(&b.s)) {
                            m.v = m.v.min(lead.v);
                        }
                        w.movers.push(m);
                    }
                    let gap = -(1.0 - self.rng.next_f64()).ln() * 3600.0 / flow;
                    self.ways[wi].next_arrival_s += gap.max(0.05);
                }
            } else {
                self.ways[wi].next_arrival_s = self.time;
            }
            let w = &mut self.ways[wi];
            let nl = w.spec.lanes.len();
            let on_way = if w.spec.travel == Travel::Vehicles { w.on_way(&self.obstacles) } else { vec![] };
            // leaders: per lane, sorted by arc.
            w.movers.sort_by(|a, b| a.lane.cmp(&b.lane).then(b.s.total_cmp(&a.s)));
            let n = w.movers.len();
            let mut acc = vec![0.0; n];
            for i in 0..n {
                let m = w.movers[i];
                let lead = if i > 0 && w.movers[i - 1].lane == m.lane { Some(&w.movers[i - 1]) } else { None };
                let gap = lead.map(|l| (l.s - l.len * 0.5 - (m.s + m.len * 0.5), m.v - l.v));
                acc[i] = if w.spec.travel == Travel::Walkers {
                    // walkers keep their cruise and slow behind a slower one.
                    match gap {
                        Some((g, _)) if g < WALKER_SLOW_GAP_M => -1.0,
                        _ => (m.v0 - m.v).clamp(-1.0, 1.0),
                    }
                } else {
                    let lat = w.lat_of(&m);
                    let behind_one = w.ahead_of(&on_way, &m, lat, w.spec.lanes[m.lane as usize]).map(|(g, v)| idm_accel(&p, m.v, m.v0, Some((g, m.v - v))));
                    idm_accel(&p, m.v, m.v0, gap).min(behind_one.unwrap_or(f64::INFINITY))
                };
            }
            // lane changes (vehicles), each mover deciding about once a second.
            if w.spec.travel == Travel::Vehicles && nl > 1 {
                for i in 0..n {
                    let m = w.movers[i];
                    let clock = m.change_clock + dt;
                    w.movers[i].change_clock = clock.fract();
                    if clock < 1.0 || m.change_t < 1.0 {
                        continue;
                    }
                    let mut best: Option<(u16, f64)> = None;
                    for dl in [-1i32, 1] {
                        let to = m.lane as i32 + dl;
                        if to < 0 || to >= nl as i32 {
                            continue;
                        }
                        let to = to as u16;
                        let ahead = w.movers.iter().filter(|o| o.lane == to && o.s > m.s).min_by(|a, b| a.s.total_cmp(&b.s));
                        let behind = w.movers.iter().filter(|o| o.lane == to && o.s <= m.s).max_by(|a, b| a.s.total_cmp(&b.s));
                        let gap_a = ahead.map(|l| (l.s - l.len * 0.5 - (m.s + m.len * 0.5), m.v - l.v));
                        if gap_a.is_some_and(|(g, _)| g < p.min_gap_m) {
                            continue;
                        }
                        if let Some(f) = behind {
                            let g = m.s - m.len * 0.5 - (f.s + f.len * 0.5);
                            if g < p.min_gap_m || idm_accel(&p, f.v, f.v0, Some((g, f.v - m.v))) < -p.safe_decel {
                                continue;
                            }
                        }
                        // nor into the side or the path of what is in that lane
                        let lane = w.spec.lanes[to as usize];
                        let in_it = |o: &&OnWay| (o.lat - lane).abs() < o.across + HALF_WIDTH_M;
                        let shut = on_way.iter().filter(in_it).any(|o| {
                            let g = m.s - m.len * 0.5 - (o.s + o.along);
                            let beside = (o.s - m.s).abs() < o.along + m.len * 0.5 + p.min_gap_m;
                            beside || o.s < m.s && idm_accel(&p, o.v, o.v.max(m.v0), Some((g, o.v - m.v))) < -p.safe_decel
                        });
                        if shut {
                            continue;
                        }
                        let theirs = w.ahead_of(&on_way, &m, lane, lane).map(|(g, v)| (g, m.v - v));
                        let gap_a = match (gap_a, theirs) {
                            (Some(a), Some(b)) => Some(if a.0 < b.0 { a } else { b }),
                            (a, b) => a.or(b),
                        };
                        let gain = idm_accel(&p, m.v, m.v0, gap_a) - acc[i];
                        // keep right: a small bias toward the outer lane (CVC 21650 / 21654, slower traffic right).
                        let bias = if (dl > 0) == (w.spec.lanes[to as usize] > w.spec.lanes[m.lane as usize]) { 0.05 } else { 0.0 };
                        if gain + bias > p.change_threshold && best.is_none_or(|(_, g)| gain > g) {
                            best = Some((to, gain));
                        }
                    }
                    if let Some((to, _)) = best {
                        let lat_now = lerp(m.lat_from, w.spec.lanes[m.lane as usize], m.change_t);
                        let mm = &mut w.movers[i];
                        mm.lat_from = lat_now;
                        mm.lane = to;
                        mm.change_t = 0.0;
                    }
                }
            }
            for i in 0..n {
                let m = &mut w.movers[i];
                let a = acc[i].max(-HARD_BRAKE_MPS2);
                let v = (m.v + a * dt).max(0.0);
                let ds = (m.v + v) * 0.5 * dt;
                m.braking = a < -0.5;
                m.v = v;
                m.s += ds;
                m.travelled += ds;
                if m.kind >= KIND_WALKER_BASE {
                    m.gait += std::f64::consts::PI * cadence_for_speed(m.v) * dt;
                }
                if m.change_t < 1.0 {
                    m.change_t = (m.change_t + dt / p.change_s).min(1.0);
                }
            }
        }
        self.hand_on(hour);
        self.write_out(focus);
    }

    fn write_out(&mut self, focus: Option<[f64; 2]>) {
        self.out.clear();
        for w in &self.ways {
            for m in &w.movers {
                let to = w.spec.lanes[m.lane as usize];
                // smoothstep across the lane change.
                let t = m.change_t * m.change_t * (3.0 - 2.0 * m.change_t);
                let lat = lerp(m.lat_from, to, t);
                let (p, heading, pitch, hidden) = w.pose(m.s, lat);
                if hidden {
                    continue;
                }
                if w.spec.handover {
                    if let Some(f) = focus {
                        if (p[0] - f[0]).hypot(p[2] - f[1]) < LOCAL_RECYCLE_RADIUS {
                            continue;
                        }
                    }
                }
                // turning into the change shows as a small yaw.
                let yaw_change = if m.change_t < 1.0 && m.v > 1.0 { ((to - m.lat_from) / (m.v * self.params.change_s)).atan() * 1.5 * (std::f64::consts::PI * m.change_t).sin() } else { 0.0 };
                let walker = m.kind >= KIND_WALKER_BASE;
                self.out.push(
                    CorridorInstance {
                        pos: [p[0] as f32, p[1] as f32, p[2] as f32],
                        heading: (heading - yaw_change) as f32,
                        pitch: pitch as f32,
                        speed: m.v as f32,
                        anim: if walker { (m.gait % std::f64::consts::TAU) as f32 } else { (m.travelled % 10_000.0) as f32 },
                        kind: m.kind,
                        flags: if m.braking { FLAG_BRAKING } else { 0 },
                        id: m.id,
                    },
                );
            }
        }
    }
}

/// The vehicle mix of a corridor: heavy vehicles at the counted share (the
/// count's 2-axle trucks drawn as buses, 3 or more axles as trucks; INFERRED:
/// the count station's 2-axle class on this bridge is mostly the transit
/// district's coaches), the rest as the driving model's mix of cars and taxis.
pub fn mix_with_heavy(two_axle_share: f64, multi_axle_share: f64) -> [f64; 4] {
    let cars = (1.0 - two_axle_share - multi_axle_share).max(0.0);
    let (sedan, taxi) = (TRAFFIC_KIND_MIX[0], TRAFFIC_KIND_MIX[1]);
    let light = sedan + taxi;
    [cars * sedan / light, cars * taxi / light, multi_axle_share, two_axle_share]
}

/// An hourly flow profile for one direction from a count's 24-hour volume and
/// its AM and PM peak-hour volumes.
///
/// Shape (INFERRED, an urban weekday commute profile, not a count): the AM
/// peak at 07-09 h, the PM peak at 16-18 h, the night (22-05 h) at a tenth of
/// the larger peak, linear shoulders 05-07 h and 18-22 h, and a midday plateau
/// (09-16 h) whose level is solved so the day sums to the 24-hour volume
/// (clamped between the night level and the larger peak: a count's peak hour
/// is the two-way peak, and the other direction's share of it can be under
/// its own midday, as on US-101 at Broderick Street).
pub fn hourly_profile(day_volume: f64, am_peak: f64, pm_peak: f64) -> [f64; 24] {
    let night = 0.1 * am_peak.max(pm_peak);
    let mut q = [0.0f64; 24];
    let build = |plateau: f64, q: &mut [f64; 24]| {
        for (h, v) in q.iter_mut().enumerate() {
            *v = match h {
                0..=4 | 22..=23 => night,
                5 => lerp(night, am_peak, 1.0 / 3.0),
                6 => lerp(night, am_peak, 2.0 / 3.0),
                7 | 8 => am_peak,
                9..=15 => plateau,
                16 | 17 => pm_peak,
                18 => lerp(pm_peak, night, 0.25),
                19 => lerp(pm_peak, night, 0.5),
                20 => lerp(pm_peak, night, 0.75),
                _ => night,
            };
        }
    };
    build(0.0, &mut q);
    let rest: f64 = q.iter().sum();
    let plateau = ((day_volume - rest) / 7.0).clamp(night, am_peak.max(pm_peak).max(night));
    build(plateau, &mut q);
    q
}

#[cfg(test)]
mod tests {
    use super::*;

    fn straight(len: f64, lanes: usize, flow: f64) -> WaySpec {
        WaySpec {
            name: "test".into(),
            points: vec![[0.0, 10.0, 0.0], [0.0, 10.0, -len]],
            lanes: (0..lanes).map(|k| 1.8 + 3.6 * k as f64).collect(),
            speed_mps: 20.0,
            flow_vph: [flow; 24],
            mix: [0.9, 0.02, 0.06, 0.02],
            travel: Travel::Vehicles,
            hidden: vec![],
            handover: false,
            next: None,
        }
    }

    #[test]
    fn a_taken_car_leaves_corridor_output_and_motion() {
        let mut c = Corridors::new(vec![straight(3000.0, 3, 3000.0)], Params::with_time_gap(3.0), 1);
        c.step(1.0 / 60.0, None);
        let before = c.movers();
        let id = c.out[0].id;
        c.take_vehicle(id);
        assert_eq!(c.movers(), before - 1);
        assert!(c.out.iter().all(|v| v.id != id));
        c.step(1.0 / 60.0, None);
        assert!(c.out.iter().all(|v| v.id != id));
    }

    #[test]
    fn a_way_fills_at_its_flow_and_keeps_it() {
        let mut c = Corridors::new(vec![straight(3000.0, 3, 3000.0)], Params::with_time_gap(3.0), 1);
        c.step(1.0 / 60.0, None);
        let filled = c.movers();
        // 1000 vph per lane at about 20 m/s, each car at least its 3 s gap
        // behind the next (about 1060 vph a lane at most): 30-50 a lane in 3 km.
        assert!((80..=160).contains(&filled), "filled {filled}");
        for _ in 0..(60 * 120) {
            c.step(1.0 / 60.0, None);
        }
        let later = c.movers();
        assert!((later as f64 - filled as f64).abs() < 0.35 * filled as f64, "filled {filled}, later {later}");
        // nobody overlaps its leader.
        for w in &c.ways {
            for a in &w.movers {
                for b in &w.movers {
                    if a.id != b.id && a.lane == b.lane && a.change_t >= 1.0 && b.change_t >= 1.0 {
                        assert!((a.s - b.s).abs() > 0.5 * (a.len + b.len) - 0.5, "overlap {} {}", a.s, b.s);
                    }
                }
            }
        }
    }

    #[test]
    fn instances_ride_the_centreline_height_and_lanes() {
        let mut c = Corridors::new(vec![straight(1000.0, 2, 2000.0)], Params::with_time_gap(3.0), 7);
        c.step(1.0 / 60.0, None);
        assert!(!c.out.is_empty());
        for o in &c.out {
            assert!((o.pos[1] - 10.0).abs() < 1e-4);
            // facing north (-z): right of travel is +x.
            assert!(o.pos[0] > 1.0 && o.pos[0] < 6.0, "x {}", o.pos[0]);
            assert!((o.heading.abs() - std::f32::consts::PI).abs() < 0.05);
        }
    }

    #[test]
    fn the_same_seed_replays() {
        let run = || {
            let mut c = Corridors::new(vec![straight(2000.0, 3, 2500.0)], Params::with_time_gap(3.0), 3);
            for _ in 0..600 {
                c.step(1.0 / 60.0, None);
            }
            c.out.clone()
        };
        assert_eq!(run(), run());
    }

    #[test]
    fn handover_ways_leave_the_local_window_to_the_local_cars() {
        let mut spec = straight(2000.0, 1, 3000.0);
        spec.handover = true;
        let mut c = Corridors::new(vec![spec], Params::with_time_gap(3.0), 5);
        c.step(1.0 / 60.0, Some([0.0, -1000.0]));
        assert!(!c.out.is_empty());
        for o in &c.out {
            assert!((o.pos[0] as f64).hypot(o.pos[2] as f64 + 1000.0) >= LOCAL_RECYCLE_RADIUS);
        }
    }

    #[test]
    fn hidden_stretches_draw_nothing() {
        let mut spec = straight(1000.0, 1, 3000.0);
        spec.points = vec![[0.0, 0.0, 0.0], [0.0, 0.0, -500.0], [0.0, 0.0, -1000.0]];
        spec.hidden = vec![true, false, false];
        let mut c = Corridors::new(vec![spec], Params::with_time_gap(3.0), 5);
        c.step(1.0 / 60.0, None);
        assert!(!c.out.is_empty());
        assert!(c.out.iter().all(|o| o.pos[2] <= -500.0));
    }

    fn ids(c: &Corridors) -> Vec<u32> {
        let mut v: Vec<u32> = c.out.iter().map(|o| o.id).collect();
        v.sort();
        v
    }

    #[test]
    fn a_running_clock_keeps_its_traffic_and_a_jump_refills() {
        let mut c = Corridors::new(vec![straight(3000.0, 3, 3000.0)], Params::with_time_gap(3.0), 1);
        let set = |c: &Corridors, h: f64| c.hour_handle().store(h.to_bits(), Ordering::Relaxed);
        set(&c, 16.0);
        c.step(1.0 / 60.0, None);
        let first = ids(&c);
        // the clock runs on by a minute a step (much faster than the game's): nobody is replaced.
        for k in 1..=10 {
            set(&c, 16.0 + k as f64 / 60.0);
            c.step(1.0 / 60.0, None);
        }
        let kept = ids(&c).iter().filter(|i| first.binary_search(i).is_ok()).count();
        assert!(kept + 5 >= first.len(), "kept {kept} of {}", first.len());
        // across midnight is not a jump either.
        set(&c, 23.99);
        c.step(1.0 / 60.0, None);
        let before = ids(&c);
        set(&c, 0.01);
        c.step(1.0 / 60.0, None);
        assert!(ids(&c).iter().filter(|i| before.binary_search(i).is_ok()).count() + 5 >= before.len());
        // a jump of an hour refills every lane (new movers).
        let before = ids(&c);
        set(&c, 1.01);
        c.step(1.0 / 60.0, None);
        assert_eq!(ids(&c).iter().filter(|i| before.binary_search(i).is_ok()).count(), 0);
    }

    #[test]
    fn a_way_runs_on_into_its_next() {
        // a 1 km way north, then a 1 km way on from its end carrying half its flow.
        let mut a = straight(1000.0, 2, 2000.0);
        a.next = Some(1);
        let mut b = straight(1000.0, 2, 1000.0);
        b.points = vec![[0.0, 10.0, -1000.0], [0.0, 10.0, -2000.0]];
        let mut c = Corridors::new(vec![a, b], Params::with_time_gap(3.0), 9);
        c.step(1.0 / 60.0, None);
        assert!((c.carry_share(0, 12.0) - 0.5).abs() < 1e-9);
        assert_eq!(c.own_arrivals(1, 12.0), 0.0);
        let on_a: Vec<u32> = c.ways[0].movers.iter().map(|m| m.id).collect();
        for _ in 0..(60 * 40) {
            c.step(1.0 / 60.0, None);
        }
        // movers that started on the first way are now on the second (about half of those that reached its end).
        let carried = c.ways[1].movers.iter().filter(|m| on_a.contains(&m.id)).count();
        assert!(carried > 5, "carried {carried}");
        for _ in 0..(60 * 80) {
            c.step(1.0 / 60.0, None);
        }
        // and the second way holds about its own flow (half the first's), fed only from the first.
        let (na, nb) = (c.ways[0].movers.len() as f64, c.ways[1].movers.len() as f64);
        assert!(nb > 0.3 * na && nb < 0.75 * na, "first {na}, second {nb}");
        // nobody jumps sideways at the joint: every instance is on a lane or easing between lanes.
        for o in &c.out {
            assert!(o.pos[0] > 0.5 && o.pos[0] < 6.0, "x {}", o.pos[0]);
        }
    }

    #[test]
    fn the_profile_keeps_the_day_and_the_peaks() {
        let q = hourly_profile(46_500.0, 3000.0, 3750.0);
        let sum: f64 = q.iter().sum();
        assert!((sum - 46_500.0).abs() < 1.0, "sum {sum}");
        assert_eq!(q[8], 3000.0);
        assert_eq!(q[17], 3750.0);
        assert!(q[3] < q[12] && q[12] <= 3000.0);
    }

    #[test]
    fn the_mix_keeps_the_heavy_shares() {
        let m = mix_with_heavy(0.01, 0.003);
        assert!((m.iter().sum::<f64>() - 1.0).abs() < 1e-12);
        assert_eq!(m[3], 0.01);
        assert_eq!(m[2], 0.003);
    }

    fn car(pos: [f64; 2], yaw: f64) -> TrafficObstacle {
        TrafficObstacle { pos, yaw, length: 4.85, width: 1.84, level: 0 }
    }

    /// One lane, its flow none, one through car put at `s` at `v`.
    fn one(s: f64, v: f64) -> Corridors {
        let mut c = Corridors::new(vec![straight(2000.0, 1, 0.0)], Params::with_time_gap(1.5), 7);
        c.step(1.0 / 60.0, None);
        let m = c.new_mover(Travel::Vehicles, &[1.0, 0.0, 0.0, 0.0], v, 0, c.ways[0].spec.lanes[0], s);
        c.ways[0].movers = vec![Mover { v, v0: v, ..m }];
        c
    }

    /// A through car at 50 km/h behind the player's standing car stops with a gap and never
    /// touches it.
    #[test]
    fn a_through_car_stops_behind_the_players_standing_car() {
        let mut c = one(100.0, 50.0 / 3.6);
        let (at, ..) = c.ways[0].pose(250.0, c.ways[0].spec.lanes[0]);
        let (a, b) = (c.ways[0].spec.points[0], c.ways[0].spec.points[1]);
        let yaw = (b[0] - a[0]).atan2(b[2] - a[2]);
        let mut least = f64::INFINITY;
        let mut hardest = 0.0_f64;
        for _ in 0..3000 {
            c.set_obstacles([(car([at[0], at[2]], yaw), None)]);
            let was = c.ways[0].movers[0].v;
            c.step(1.0 / 60.0, None);
            let m = c.ways[0].movers[0];
            hardest = hardest.max((was - m.v) * 60.0);
            least = least.min(250.0 - 4.85 / 2.0 - (m.s + m.len * 0.5));
        }
        let m = c.ways[0].movers[0];
        println!("stops {least:.2} m behind, braking {hardest:.2} m/s2 at most, {:.2} m/s at the end", m.v);
        assert!(m.v < 0.05 && (1.0..4.0).contains(&least) && hardest < 5.0, "{least} {hardest} {}", m.v);
    }

    /// The player's car pulled out 1.5 s ahead of a through car, at a walk: it brakes hard and
    /// does not pass through.
    #[test]
    fn a_through_car_brakes_hard_for_a_car_pulled_out_in_front() {
        let v = 50.0 / 3.6;
        let mut c = one(100.0, v);
        let (a, b) = (c.ways[0].spec.points[0], c.ways[0].spec.points[1]);
        let yaw = (b[0] - a[0]).atan2(b[2] - a[2]);
        let lane = c.ways[0].spec.lanes[0];
        let (mut theirs, mut least, mut hardest) = (100.0 + 1.5 * v + 4.85, f64::INFINITY, 0.0_f64);
        for _ in 0..900 {
            theirs += 2.0 / 60.0;
            let (at, ..) = c.ways[0].pose(theirs, lane);
            c.set_obstacles([(car([at[0], at[2]], yaw), None)]);
            let was = c.ways[0].movers[0].v;
            c.step(1.0 / 60.0, None);
            let m = c.ways[0].movers[0];
            hardest = hardest.max((was - m.v) * 60.0);
            least = least.min(theirs - 4.85 / 2.0 - (m.s + m.len * 0.5));
        }
        println!("cut in at 1.5 s: braking {hardest:.2} m/s2, closest {least:.2} m");
        assert!(hardest > 3.0 && least > 0.3, "{hardest} {least}");
    }
}
