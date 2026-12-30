//! (`--car-hud`) The way to a marked place, on the city's own roads: one-way ways are driven the
//! way the traffic drives them (the pinned OSM table the simulation reads), mapped turn
//! restrictions are obeyed, and a car turns round only at a dead end. The graph's nodes are the
//! junctions, its edges the road between two of them in one direction, searched edge to edge
//! (A*) so a restriction can ask which way the car came.

use eo_data::City;
use eo_data::sim_source::{Oneway, TrafficTurn};
use eo_data::way_traffic::WayTraffic;
use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashMap};

/// The fastest the estimate to the goal assumes, m/s.
const TOP_MPS: f32 = 29.0;
const CELL_M: f32 = 100.0;
/// Extra seconds for setting off against the way the car points.
const AGAINST_S: f32 = 60.0;

/// One way as the builder reads it.
pub struct Way<'a> {
    pub id: &'a str,
    pub name: &'a str,
    pub highway: &'a str,
    pub dir: Oneway,
    pub points: &'a [[f32; 2]],
}

struct Edge {
    from: u32,
    to: u32,
    points: Vec<[f32; 2]>,
    len: f32,
    speed: f32,
    name: u32,
    way: u32,
    /// The same road the other way, when it may be driven both ways.
    twin: Option<u32>,
}

pub struct RoadGraph {
    nodes: Vec<[f32; 2]>,
    edges: Vec<Edge>,
    out: Vec<Vec<u32>>,
    names: Vec<String>,
    /// (from way, to way, only) at a node.
    turns: HashMap<u32, Vec<(u32, u32, bool)>>,
    cells: HashMap<(i32, i32), Vec<u32>>,
}

/// A way found: its line in city metres and where each road of it ends.
#[derive(Clone, Debug, Default)]
pub struct Route {
    pub points: Vec<[f32; 2]>,
    /// Indices into `points` where one graph edge ends and the next starts.
    pub joints: Vec<usize>,
    /// The street of each segment `points[i]..points[i + 1]`.
    pub streets: Vec<String>,
    pub length_m: f32,
    /// The directed edges taken, for the tests.
    pub edges: Vec<u32>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Turn {
    Left,
    Right,
    Back,
    Arrive,
}

fn speed_of(highway: &str) -> f32 {
    match crate::map::road_class(highway) {
        5 => TOP_MPS,
        4 => 14.0,
        3 => 12.0,
        1 => 4.0,
        _ => 9.0,
    }
}

fn dist(a: [f32; 2], b: [f32; 2]) -> f32 {
    (a[0] - b[0]).hypot(a[1] - b[1])
}

/// Closest point of segment `a` `b` to `p`: (share along, distance).
fn project(p: [f32; 2], a: [f32; 2], b: [f32; 2]) -> (f32, f32) {
    let e = [b[0] - a[0], b[1] - a[1]];
    let t = (((p[0] - a[0]) * e[0] + (p[1] - a[1]) * e[1]) / (e[0] * e[0] + e[1] * e[1]).max(1e-6)).clamp(0.0, 1.0);
    (t, dist(p, [a[0] + t * e[0], a[1] + t * e[1]]))
}

fn key(p: [f32; 2]) -> (i32, i32) {
    ((p[0] * 4.0).round() as i32, (p[1] * 4.0).round() as i32)
}

#[derive(PartialEq)]
struct Open(f32, u32);
impl Eq for Open {}
impl Ord for Open {
    fn cmp(&self, other: &Self) -> Ordering {
        other.0.total_cmp(&self.0).then(other.1.cmp(&self.1))
    }
}
impl PartialOrd for Open {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

/// A place on an edge: segment, share along it, metres from the edge's start.
#[derive(Clone, Copy)]
struct On {
    edge: u32,
    seg: usize,
    t: f32,
    at_m: f32,
}

impl RoadGraph {
    pub fn of_city(city: &City) -> RoadGraph {
        let table = WayTraffic::embedded().ok();
        let turns = TrafficTurn::load().unwrap_or_default();
        Self::build(
            city.roads.iter().map(|r| Way {
                id: &r.id,
                name: &r.name,
                highway: &r.highway,
                dir: table.and_then(|t| t.way(&r.id)).map_or(Oneway::Both, |w| w.oneway()),
                points: &r.points,
            }),
            &turns,
        )
    }

    pub fn build<'a>(ways: impl Iterator<Item = Way<'a>>, turns: &[TrafficTurn]) -> RoadGraph {
        let ways: Vec<Way> = ways.filter(|w| crate::map::road_class(w.highway) >= 1 && w.points.len() >= 2).collect();
        let mut uses: HashMap<(i32, i32), u32> = HashMap::new();
        for w in &ways {
            for (i, p) in w.points.iter().enumerate() {
                // a way's end counts twice, so it is always a node
                *uses.entry(key(*p)).or_default() += if i == 0 || i + 1 == w.points.len() { 2 } else { 1 };
            }
        }
        let mut g = RoadGraph { nodes: vec![], edges: vec![], out: vec![], names: vec![String::new()], turns: HashMap::new(), cells: HashMap::new() };
        let mut node_at: HashMap<(i32, i32), u32> = HashMap::new();
        let mut name_at: HashMap<&str, u32> = HashMap::new();
        let mut way_at: HashMap<&str, u32> = HashMap::new();
        for (wi, w) in ways.iter().enumerate() {
            way_at.insert(w.id, wi as u32);
            let name = w.name.trim();
            let name = if name.starts_with("SF Rd") { "" } else { name };
            let name = if name.is_empty() {
                0
            } else {
                *name_at.entry(name).or_insert_with(|| {
                    g.names.push(name.to_string());
                    g.names.len() as u32 - 1
                })
            };
            let mut start = 0;
            for i in 1..w.points.len() {
                if uses[&key(w.points[i])] < 2 && i + 1 != w.points.len() {
                    continue;
                }
                let line = &w.points[start..=i];
                start = i;
                let mut node = |p: [f32; 2], g: &mut RoadGraph| {
                    *node_at.entry(key(p)).or_insert_with(|| {
                        g.nodes.push(p);
                        g.out.push(vec![]);
                        g.nodes.len() as u32 - 1
                    })
                };
                let (a, b) = (node(line[0], &mut g), node(line[line.len() - 1], &mut g));
                let len: f32 = line.windows(2).map(|s| dist(s[0], s[1])).sum();
                let mut add = |from: u32, to: u32, points: Vec<[f32; 2]>, g: &mut RoadGraph| {
                    let id = g.edges.len() as u32;
                    g.edges.push(Edge { from, to, points, len, speed: speed_of(w.highway), name, way: wi as u32, twin: None });
                    g.out[from as usize].push(id);
                    id
                };
                let along = (w.dir != Oneway::Reverse).then(|| add(a, b, line.to_vec(), &mut g));
                let against = (w.dir != Oneway::Forward).then(|| add(b, a, line.iter().rev().copied().collect(), &mut g));
                if let (Some(x), Some(y)) = (along, against) {
                    g.edges[x as usize].twin = Some(y);
                    g.edges[y as usize].twin = Some(x);
                }
            }
        }
        for t in turns {
            let (Some(&from), Some(&to)) = (way_at.get(t.from_way.as_str()), way_at.get(t.to_way.as_str())) else { continue };
            let at = [t.position[0] as f32, t.position[1] as f32];
            let node = (-4..=4).flat_map(|dx| (-4..=4).map(move |dz| (dx, dz))).filter_map(|(dx, dz)| {
                let k = key(at);
                node_at.get(&(k.0 + dx, k.1 + dz)).copied()
            });
            if let Some(n) = node.min_by(|a, b| dist(g.nodes[*a as usize], at).total_cmp(&dist(g.nodes[*b as usize], at))) {
                g.turns.entry(n).or_default().push((from, to, t.only));
            }
        }
        for (i, e) in g.edges.iter().enumerate() {
            // one direction of each road is enough to find it
            if e.twin.is_some_and(|t| (t as usize) < i) {
                continue;
            }
            let mut touched = vec![];
            for s in e.points.windows(2) {
                let cell = |v: f32| (v / CELL_M).floor() as i32;
                for x in cell(s[0][0].min(s[1][0]))..=cell(s[0][0].max(s[1][0])) {
                    for z in cell(s[0][1].min(s[1][1]))..=cell(s[0][1].max(s[1][1])) {
                        touched.push((x, z));
                    }
                }
            }
            touched.sort_unstable();
            touched.dedup();
            for c in touched {
                g.cells.entry(c).or_default().push(i as u32);
            }
        }
        g
    }

    /// The nearest place on a road, one for each way it may be driven. Service lanes only
    /// when no street is near.
    fn snap(&self, p: [f32; 2]) -> Vec<On> {
        let cell = |v: f32| (v / CELL_M).floor() as i32;
        let mut best: Option<(f32, On)> = None;
        for reach in 1..=6 {
            for x in cell(p[0]) - reach..=cell(p[0]) + reach {
                for z in cell(p[1]) - reach..=cell(p[1]) + reach {
                    for &e in self.cells.get(&(x, z)).into_iter().flatten() {
                        let edge = &self.edges[e as usize];
                        let lane = if edge.speed < 5.0 { 15.0 } else { 0.0 };
                        let mut at_m = 0.0;
                        for (seg, s) in edge.points.windows(2).enumerate() {
                            let (t, d) = project(p, s[0], s[1]);
                            let l = dist(s[0], s[1]);
                            if best.as_ref().is_none_or(|b| d + lane < b.0) {
                                best = Some((d + lane, On { edge: e, seg, t, at_m: at_m + t * l }));
                            }
                            at_m += l;
                        }
                    }
                }
            }
            if best.as_ref().is_some_and(|b| b.0 < reach as f32 * CELL_M) {
                break;
            }
        }
        let Some((_, on)) = best else { return vec![] };
        let edge = &self.edges[on.edge as usize];
        let mut found = vec![on];
        if let Some(t) = edge.twin {
            found.push(On { edge: t, seg: edge.points.len() - 2 - on.seg, t: 1.0 - on.t, at_m: edge.len - on.at_m });
        }
        found
    }

    fn may_turn(&self, from: u32, to: u32) -> bool {
        let (a, b) = (&self.edges[from as usize], &self.edges[to as usize]);
        if a.twin == Some(to) && self.out[a.to as usize].len() > 1 {
            return false;
        }
        let Some(rules) = self.turns.get(&a.to) else { return true };
        let mut only = rules.iter().filter(|r| r.0 == a.way && r.2).peekable();
        if only.peek().is_some() {
            return only.any(|r| r.1 == b.way);
        }
        !rules.iter().any(|r| r.0 == a.way && !r.2 && r.1 == b.way)
    }

    /// The quickest legal way from `from`, a car pointing along `heading` (0 north, positive
    /// east), to the road nearest `to`.
    pub fn route(&self, from: [f32; 2], heading: f32, to: [f32; 2]) -> Option<Route> {
        let starts = self.snap(from);
        let goals = self.snap(to);
        let goal_at = |e: u32| goals.iter().find(|g| g.edge == e).copied();
        let ahead = [heading.sin(), -heading.cos()];
        let h = |e: &Edge| dist(self.nodes[e.to as usize], to) / TOP_MPS;
        const NONE: u32 = u32::MAX;
        let done = self.edges.len() as u32;
        // the cost to the end of each edge, and the edge before it
        let mut cost = vec![f32::INFINITY; self.edges.len()];
        let mut before = vec![NONE; self.edges.len()];
        let mut open = BinaryHeap::new();
        // the best whole way so far: (cost, last edge before the goal's, goal, start)
        let mut best: Option<(f32, u32, On, Option<On>)> = None;
        for s in &starts {
            let e = &self.edges[s.edge as usize];
            let (a, b) = (e.points[s.seg], e.points[s.seg + 1]);
            let against = if (b[0] - a[0]) * ahead[0] + (b[1] - a[1]) * ahead[1] < 0.0 { AGAINST_S } else { 0.0 };
            if let Some(g) = goal_at(s.edge).filter(|g| g.at_m >= s.at_m) {
                let c = against + (g.at_m - s.at_m) / e.speed;
                if best.as_ref().is_none_or(|b| c < b.0) {
                    best = Some((c, NONE, g, Some(*s)));
                }
            }
            let c = against + (e.len - s.at_m) / e.speed;
            cost[s.edge as usize] = c;
            open.push(Open(c + h(e), s.edge));
        }
        while let Some(Open(f, at)) = open.pop() {
            if best.as_ref().is_some_and(|b| f >= b.0) || at == done {
                break;
            }
            let e = &self.edges[at as usize];
            if f > cost[at as usize] + h(e) + 1e-3 {
                continue;
            }
            for &next in &self.out[e.to as usize] {
                if !self.may_turn(at, next) {
                    continue;
                }
                let n = &self.edges[next as usize];
                if let Some(g) = goal_at(next) {
                    let c = cost[at as usize] + g.at_m / n.speed;
                    if best.as_ref().is_none_or(|b| c < b.0) {
                        best = Some((c, at, g, None));
                    }
                }
                let c = cost[at as usize] + n.len / n.speed;
                if c < cost[next as usize] {
                    cost[next as usize] = c;
                    before[next as usize] = at;
                    open.push(Open(c + h(n), next));
                }
            }
        }
        let (_, last, goal, direct) = best?;
        let mut path = vec![];
        let mut at = last;
        while at != NONE {
            path.push(at);
            at = before[at as usize];
        }
        path.reverse();
        let start = direct.or_else(|| starts.iter().find(|s| Some(&s.edge) == path.first()).copied())?;
        if direct.is_none() {
            path.push(goal.edge);
        } else {
            path = vec![goal.edge];
        }
        Some(self.line(&path, start, goal))
    }

    fn line(&self, path: &[u32], start: On, goal: On) -> Route {
        let mut r = Route { edges: path.to_vec(), ..Route::default() };
        let lerp = |a: [f32; 2], b: [f32; 2], t: f32| [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t];
        for (i, &id) in path.iter().enumerate() {
            let e = &self.edges[id as usize];
            let first = if i == 0 { start.seg } else { 0 };
            let last = if i + 1 == path.len() { goal.seg } else { e.points.len() - 2 };
            if i == 0 {
                r.points.push(lerp(e.points[start.seg], e.points[start.seg + 1], start.t));
            } else {
                r.joints.push(r.points.len() - 1);
            }
            for seg in first..=last {
                let p = if i + 1 == path.len() && seg == last { lerp(e.points[seg], e.points[seg + 1], goal.t) } else { e.points[seg + 1] };
                r.streets.push(self.names[e.name as usize].clone());
                r.length_m += dist(*r.points.last().unwrap_or(&p), p);
                r.points.push(p);
            }
        }
        r
    }
}

impl Route {
    /// The segment nearest `p` and how far off it is.
    pub fn nearest(&self, p: [f32; 2]) -> (usize, f32) {
        self.points
            .windows(2)
            .enumerate()
            .map(|(i, s)| (i, project(p, s[0], s[1]).1))
            .min_by(|a, b| a.1.total_cmp(&b.1))
            .unwrap_or((0, f32::INFINITY))
    }

    /// Metres left to drive from `p`.
    pub fn left_m(&self, p: [f32; 2]) -> f32 {
        let (i, _) = self.nearest(p);
        if self.points.len() < 2 {
            return 0.0;
        }
        let t = project(p, self.points[i], self.points[i + 1]).0;
        dist(self.points[i], self.points[i + 1]) * (1.0 - t) + self.points[i + 1..].windows(2).map(|s| dist(s[0], s[1])).sum::<f32>()
    }

    /// The point `m` metres along the line from `points[i]` (backwards when negative).
    fn along(&self, i: usize, m: f32) -> [f32; 2] {
        let mut left = m.abs();
        let mut at = i;
        loop {
            let next = if m >= 0.0 { (at + 1 < self.points.len()).then(|| at + 1) } else { at.checked_sub(1) };
            let Some(next) = next else { return self.points[at] };
            let l = dist(self.points[at], self.points[next]);
            if l >= left {
                let t = left / l.max(1e-6);
                let (a, b) = (self.points[at], self.points[next]);
                return [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t];
            }
            left -= l;
            at = next;
        }
    }

    /// The next thing to do from `p`: the turn, the metres to it and the street it goes into.
    pub fn next_turn(&self, p: [f32; 2]) -> (Turn, f32, &str) {
        let left = self.left_m(p);
        if self.points.len() < 2 {
            return (Turn::Arrive, left, "");
        }
        let (here, _) = self.nearest(p);
        let t = project(p, self.points[here], self.points[here + 1]).0;
        let mut ahead = -dist(self.points[here], self.points[here + 1]) * t;
        let mut i = here;
        for &j in self.joints.iter().filter(|&&j| j > here) {
            ahead += self.points[i..=j].windows(2).map(|s| dist(s[0], s[1])).sum::<f32>();
            i = j;
            let (a, b, c) = (self.along(j, -14.0), self.points[j], self.along(j, 14.0));
            let (u, v) = ([b[0] - a[0], b[1] - a[1]], [c[0] - b[0], c[1] - b[1]]);
            // x east, z south: a positive cross turns to the right
            let angle = (u[0] * v[1] - u[1] * v[0]).atan2(u[0] * v[0] + u[1] * v[1]).to_degrees();
            let renamed = self.streets.get(j) != self.streets.get(j.saturating_sub(1));
            if angle.abs() > 40.0 || (renamed && angle.abs() > 25.0) {
                let turn = if angle.abs() > 150.0 { Turn::Back } else if angle > 0.0 { Turn::Right } else { Turn::Left };
                return (turn, ahead.max(0.0), self.streets.get(j).map_or("", String::as_str));
            }
        }
        (Turn::Arrive, left, self.streets.last().map_or("", String::as_str))
    }
}

/// A distance as a road sign's reader says it: (number, unit).
pub fn say(m: f32, mph: bool) -> (f32, &'static str) {
    if mph {
        let ft = m * 3.28084;
        if ft < 1000.0 { ((ft / 50.0).round().max(1.0) * 50.0, "ft") } else { ((m / 1609.344 * 10.0).round() / 10.0, "mi") }
    } else if m < 1000.0 {
        ((m / 10.0).round().max(1.0) * 10.0, "m")
    } else {
        ((m / 100.0).round() / 10.0, "km")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A square block, 100 m a side: north side one way eastwards.
    ///   (0,-100) ->- (100,-100)
    ///      |              |
    ///   (0,0) ------- (100,0)
    fn block(turns: &[TrafficTurn]) -> RoadGraph {
        let way = |id, name, dir, points| Way { id, name, highway: "residential", dir, points };
        RoadGraph::build(
            [
                way("1", "North St", Oneway::Forward, &[[0.0, -100.0], [100.0, -100.0]][..]),
                way("2", "East St", Oneway::Both, &[[100.0, -100.0], [100.0, 0.0]][..]),
                way("3", "South St", Oneway::Both, &[[100.0, 0.0], [0.0, 0.0]][..]),
                way("4", "West St", Oneway::Both, &[[0.0, 0.0], [0.0, -100.0]][..]),
            ]
            .into_iter(),
            turns,
        )
    }

    #[test]
    fn a_one_way_street_is_not_driven_backwards() {
        let g = block(&[]);
        // from just east of the north-east corner's street to the west on North St: round the block
        let r = g.route([80.0, -100.0], -std::f32::consts::FRAC_PI_2, [20.0, -100.0]).unwrap();
        assert!(r.length_m > 300.0, "{}", r.length_m);
        let east = g.route([20.0, -100.0], std::f32::consts::FRAC_PI_2, [80.0, -100.0]).unwrap();
        assert!((east.length_m - 60.0).abs() < 0.1, "{}", east.length_m);
        for r in [&r, &east] {
            assert!(r.edges.windows(2).all(|w| g.edges[w[0] as usize].to == g.edges[w[1] as usize].from), "connected");
        }
    }

    #[test]
    fn a_forbidden_turn_is_not_taken_and_the_turns_are_named() {
        let g = block(&[]);
        let r = g.route([50.0, 0.0], -std::f32::consts::FRAC_PI_2, [50.0, -100.0]).unwrap();
        let (turn, m, street) = r.next_turn([50.0, 0.0]);
        assert_eq!((turn, street), (Turn::Right, "West St"));
        assert!((m - 50.0).abs() < 0.5, "{m}");
        let no = TrafficTurn { relation: 1, via: 1, from_way: "3".into(), position: [0.0, 0.0], to_way: "4".into(), only: false };
        let g = block(&[no]);
        assert!(g.route([50.0, 0.0], -std::f32::consts::FRAC_PI_2, [50.0, -100.0]).is_none_or(|r| r.length_m > 150.0 && r.streets[0] == "South St" && r.points[1][0] > 50.0));
    }

    #[test]
    fn distances_read_as_on_the_road() {
        assert_eq!(say(90.0, true), (300.0, "ft"));
        assert_eq!(say(1609.344, true), (1.0, "mi"));
        assert_eq!(say(454.0, false), (450.0, "m"));
    }

    /// The real city: connected, legal and quick across town.
    #[test]
    fn a_trip_across_the_city_is_connected_legal_and_under_10_ms() {
        let city = City::load(&eo_data::DataPaths::discover().unwrap()).unwrap();
        let g = RoadGraph::of_city(&city);
        // two residential ends far apart
        let mut ends: Vec<[f32; 2]> = city.roads.iter().filter(|r| r.highway == "residential").map(|r| r.points[0]).collect();
        ends.sort_by(|a, b| (a[0] + a[1]).total_cmp(&(b[0] + b[1])));
        let (from, to) = (ends[ends.len() / 20], ends[ends.len() - ends.len() / 20]);
        let mut fastest = std::time::Duration::MAX;
        let mut found = None;
        for _ in 0..5 {
            let t = std::time::Instant::now();
            found = g.route(from, 0.0, to);
            fastest = fastest.min(t.elapsed());
        }
        let r = found.expect("a way across");
        println!("{} m, {} edges, {fastest:?}, {} nodes", r.length_m, r.edges.len(), g.nodes.len());
        assert!(r.length_m > dist(from, to) && r.length_m > 3000.0, "{}", r.length_m);
        for w in r.edges.windows(2) {
            assert_eq!(g.edges[w[0] as usize].to, g.edges[w[1] as usize].from, "connected");
            assert!(g.may_turn(w[0], w[1]), "legal");
        }
        assert!(fastest.as_millis() < 10, "{fastest:?}");
        // off the route: a new one from where the car is
        let off = [from[0] + 300.0, from[1] + 300.0];
        assert!(r.nearest(off).1 > 35.0);
        let again = g.route(off, 0.0, to).unwrap();
        assert!(again.nearest(off).1 < 60.0);
    }
}
