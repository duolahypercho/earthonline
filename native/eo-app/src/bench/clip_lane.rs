//! (`drive`) Where a driver goes: the right-hand lane of the traffic's own lane graph along a
//! drive's points, with the lines it must stop at (lights and stop signs) on the way.

use anyhow::{Result, ensure};
use eo_sim::geom::LaneRole;
use eo_sim::network::{ControlKind, Network};

/// A light's green, as `SignalJunction::aspect_at` says it (0 red, 1 amber, 2 green).
const AMBER: u8 = 1;
const GREEN: u8 = 2;
/// How far from the drive's line a lane of its street may run, m.
const STREET_M: f64 = 16.0;

/// What a line across the lane asks of the driver.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum Line {
    Signal { junction: u32, axis: u8 },
    Stop,
}

pub(super) struct LaneRoute {
    pub path: Vec<[f64; 2]>,
    /// (metres along `path`, what is there), in order.
    pub lines: Vec<(f64, Line)>,
    net: Network,
}

fn unit(a: [f64; 2], b: [f64; 2]) -> [f64; 2] {
    let (dx, dz) = (b[0] - a[0], b[1] - a[1]);
    let l = dx.hypot(dz).max(1e-9);
    [dx / l, dz / l]
}

/// The point of `line` nearest `p`: (distance, metres along, way there, signed metres right of it).
fn nearest(line: &[[f64; 2]], p: [f64; 2]) -> (f64, f64, [f64; 2], f64) {
    let mut best = (f64::INFINITY, 0.0, [1.0, 0.0], 0.0);
    let mut run = 0.0;
    for w in line.windows(2) {
        let (dx, dz) = (w[1][0] - w[0][0], w[1][1] - w[0][1]);
        let len = dx.hypot(dz);
        if len < 1e-6 {
            continue;
        }
        let u = (((p[0] - w[0][0]) * dx + (p[1] - w[0][1]) * dz) / (len * len)).clamp(0.0, 1.0);
        let (ox, oz) = (p[0] - w[0][0] - u * dx, p[1] - w[0][1] - u * dz);
        let d = ox.hypot(oz);
        if d < best.0 {
            let way = [dx / len, dz / len];
            // right of a heading (x east, z south) is (-z, x)
            best = (d, run + u * len, way, -way[1] * ox + way[0] * oz);
        }
        run += len;
    }
    best
}

/// `line` no longer than `length` metres.
fn cut_at(line: &mut Vec<[f64; 2]>, length: f64) {
    let mut run = 0.0;
    for k in 1..line.len() {
        let (a, b) = (line[k - 1], line[k]);
        let len = (b[0] - a[0]).hypot(b[1] - a[1]);
        if run + len >= length {
            let u = (length - run) / len.max(1e-9);
            line.truncate(k);
            line.push([a[0] + (b[0] - a[0]) * u, a[1] + (b[1] - a[1]) * u]);
            return;
        }
        run += len;
    }
}

/// `line` from `station` metres along it on.
fn from_station(line: &[[f64; 2]], station: f64) -> Vec<[f64; 2]> {
    if station <= 0.0 {
        return line.to_vec();
    }
    let mut run = 0.0;
    for (k, w) in line.windows(2).enumerate() {
        let len = (w[1][0] - w[0][0]).hypot(w[1][1] - w[0][1]);
        if run + len > station {
            let u = (station - run) / len.max(1e-9);
            let cut = [w[0][0] + (w[1][0] - w[0][0]) * u, w[0][1] + (w[1][1] - w[0][1]) * u];
            return std::iter::once(cut).chain(line[k + 1..].iter().copied()).collect();
        }
        run += len;
    }
    line.last().copied().into_iter().collect()
}

fn drivable(role: LaneRole) -> bool {
    !matches!(role, LaneRole::BikeOnly | LaneRole::TramOnly | LaneRole::BusOnly | LaneRole::TwoWayLeftTurn)
}

/// The route along `intent` in `net`.
pub(super) fn route(net: Network, intent: &[[f64; 2]]) -> Result<LaneRoute> {
    ensure!(intent.len() >= 2, "drive: two points or more");
    let length: f64 = intent.windows(2).map(|w| (w[1][0] - w[0][0]).hypot(w[1][1] - w[0][1])).sum();
    // the right-most lane at the start that goes the drive's way
    let way = unit(intent[0], intent[1]);
    // the lanes at the start that go the drive's way, the right-most first
    let mut starts: Vec<(usize, f64)> = net
        .lanes
        .iter()
        .enumerate()
        .filter(|(_, l)| l.alive && drivable(l.role) && !matches!(l.role, LaneRole::LeftTurn | LaneRole::RightTurn) && l.pts.len() >= 2 && l.level == 0)
        .filter_map(|(i, l)| {
            let (d, at, dir, _) = nearest(&l.pts, intent[0]);
            let (.., right) = nearest(intent, l.pts[l.pts.len() / 2]);
            (d < STREET_M && dir[0] * way[0] + dir[1] * way[1] > 0.85 && at < l.length - 1.0).then_some((i, right))
        })
        .collect();
    starts.sort_by(|a, b| b.1.total_cmp(&a.1));
    ensure!(!starts.is_empty(), "drive: no lane of the traffic goes this way from {:?}", intent[0]);
    // the first of them that goes on to the drive's end (a kerb lane may only turn off at the
    // next corner), else the one that goes on farthest
    let mut lanes: Vec<usize> = vec![];
    let mut best = 0.0;
    for (lane, _) in starts {
        let from = nearest(&net.lanes[lane].pts, intent[0]).1;
        let (chain, run) = onward(&net, intent, lane, net.lanes[lane].length - from, length);
        if run > best + 0.5 {
            (lanes, best) = (chain, run);
        }
        if best >= length {
            break;
        }
    }
    let mut path: Vec<[f64; 2]> = vec![];
    let mut lines = vec![];
    let mut run = 0.0;
    // (the first lane from the drive's start on)
    let mut from = nearest(&net.lanes[lanes[0]].pts, intent[0]).1;
    for lane in lanes {
        let l = &net.lanes[lane];
        for p in from_station(&l.pts, from) {
            let gap = path.last().map_or(0.0, |q: &[f64; 2]| (p[0] - q[0]).hypot(p[1] - q[1]));
            if path.is_empty() || gap > 0.5 {
                run += gap;
                path.push(p);
            }
        }
        from = 0.0;
        let line = match l.control {
            ControlKind::Signal { junction, axis, stop_offset_m, .. } => Some((stop_offset_m, Line::Signal { junction, axis })),
            ControlKind::Stop { enforced: true, .. } => Some((1.0, Line::Stop)),
            ControlKind::MappedStop { stop_offset_m, .. } => Some((stop_offset_m, Line::Stop)),
            _ => None,
        };
        if let Some((back, what)) = line {
            lines.push((run - back, what));
        }
        if run >= length {
            break;
        }
    }
    ensure!(run >= length.min(30.0), "drive: the lanes end {run:.0} m along a {length:.0} m drive");
    // the drive ends where its points do, not where the lane's last block does
    cut_at(&mut path, length);
    Ok(LaneRoute { path, lines, net })
}

/// The lanes on from `lane` along `intent` till `length` metres are run (`run` of them to the
/// end of `lane`), and how far they get: at each end the lane that keeps to the drive's line,
/// the right-most of those alike, and the next best where that one does not go on.
fn onward(net: &Network, intent: &[[f64; 2]], lane: usize, run: f64, length: f64) -> (Vec<usize>, f64) {
    const MOST_LANES: usize = 2000;
    let mut best = (vec![lane], run);
    let mut open = vec![(vec![lane], run)];
    let mut met = std::collections::HashSet::from([lane]);
    while let Some((chain, run)) = open.pop() {
        if run > best.1 {
            best = (chain.clone(), run);
        }
        if run >= length || met.len() > MOST_LANES {
            break;
        }
        let mut next: Vec<(usize, f64)> = net.lanes[*chain.last().unwrap()]
            .links
            .iter()
            .filter(|k| k.drivable && k.legal)
            .filter_map(|k| {
                let n = &net.lanes[k.to as usize];
                if !n.alive || !drivable(n.role) || n.pts.len() < 2 {
                    return None;
                }
                // (judged by where it starts: a long block runs on past the drive's end)
                let (off, _, dir, _) = nearest(intent, n.pts[0]);
                let go = unit(n.pts[0], n.pts[n.pts.len() - 1]);
                let right = nearest(intent, n.pts[n.pts.len() / 2]).3;
                // (never off the drive's way: a turn only where the drive's own line turns)
                let along = go[0] * dir[0] + go[1] * dir[1];
                (off < STREET_M * 2.0 && along > 0.7).then_some((k.to as usize, along * 100.0 + right.clamp(-8.0, 8.0)))
            })
            .collect();
        // (the best is taken first: last on the stack)
        next.sort_by(|a, b| a.1.total_cmp(&b.1));
        for (to, _) in next {
            if met.insert(to) {
                let mut on = chain.clone();
                on.push(to);
                open.push((on, run + net.lanes[to].length));
            }
        }
    }
    best
}

impl LaneRoute {
    /// The room ahead for a car whose middle is `at` metres along the path, `length` long, at
    /// `speed` m/s, at the simulation's `time`: to the next line it must stop at, less the half
    /// of the car in front of its middle. `waited`: seconds it has stood at a stop sign.
    pub(super) fn room(&self, at: f64, length: f64, speed: f64, time: f64, waited: &mut (usize, f64), dt: f64) -> Option<f64> {
        for (k, &(line, what)) in self.lines.iter().enumerate() {
            let room = line - at - length * 0.5;
            if room < -1.0 {
                continue;
            }
            match what {
                Line::Stop => {
                    if waited.0 == k && waited.1 >= 1.5 {
                        continue;
                    }
                    if room < 2.0 && speed < 0.3 {
                        *waited = (k, if waited.0 == k { waited.1 + dt } else { dt });
                    }
                    return Some(room);
                }
                Line::Signal { junction, axis } => {
                    let light = self.net.junctions[junction as usize].aspect_at(usize::from(axis), time);
                    // too near to stop gently for amber: through it
                    if light == GREEN || light == AMBER && speed * speed / 7.0 > room.max(0.0) {
                        continue;
                    }
                    return Some(room);
                }
            }
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn f4_a_lane_is_taken_from_the_drives_start() {
        let line = [[0.0, 0.0], [100.0, 0.0]];
        assert_eq!(from_station(&line, 40.0), vec![[40.0, 0.0], [100.0, 0.0]]);
        assert_eq!(from_station(&line, 0.0), line.to_vec());
        let mut cut = vec![[0.0, 0.0], [30.0, 0.0], [100.0, 0.0]];
        cut_at(&mut cut, 50.0);
        assert_eq!(cut, vec![[0.0, 0.0], [30.0, 0.0], [50.0, 0.0]]);
        // right of a car heading east is south (+z)
        assert!(nearest(&line, [10.0, 2.0]).3 > 1.9 && nearest(&line, [10.0, -2.0]).3 < -1.9);
    }
}
