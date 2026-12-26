//! Fit traffic movements to the finished carriageway without touching its mesh.
//! Lane assignments, movement IDs and phase associations remain authoritative.
use super::{DrivableLane, StreetContract, StripKind, TurnArc, TurnMovement, add_turn_conflicts};
use crate::geom2d::{P2, add, bbox, cross, dist, intersect_segments, normalize, scale, sub};
use crate::ingest::SourceOneway;
use crate::mesh::MeshWorld;
use crate::network::CleanedNetwork;
use crate::{SurfaceKind, sem_flags};
use std::cmp::Reverse;
use std::collections::{BTreeSet, BinaryHeap, HashMap};

type Cell = (i32, i32);
const UNIT: f64 = 2.;
// Same 50 μm edge allowance used by the exported triangle audit.
const EPS: f64 = 0.00005;

fn cells(points: &[P2]) -> impl Iterator<Item = Cell> {
    let (lo, hi) = bbox(points);
    let cell = |x: f64| (x / UNIT).floor() as i32;
    (cell(lo[0] - EPS)..=cell(hi[0] + EPS))
        .flat_map(move |x| (cell(lo[1] - EPS)..=cell(hi[1] + EPS)).map(move |z| (x, z)))
}

fn xy(p: [f64; 3]) -> P2 {
    [p[0], p[2]]
}

struct Face {
    triangle: [P2; 3],
    y: [f64; 3],
    road: bool,
}

impl Face {
    fn new(points: [[f64; 3]; 3], road: bool) -> Option<Self> {
        let triangle = points.map(xy);
        if cross(sub(triangle[1], triangle[0]), sub(triangle[2], triangle[0])).abs() < 1e-10 {
            return None;
        }
        Some(Self {
            triangle,
            y: points.map(|q| q[1]),
            road,
        })
    }
    fn interval(&self, a: P2, b: P2) -> Option<[f64; 2]> {
        let [p, q, r] = self.triangle;
        let sign = cross(sub(q, p), sub(r, p)).signum();
        let (mut lo, mut hi) = (0_f64, 1_f64);
        for (u, v) in [(p, q), (q, r), (r, p)] {
            let edge = sub(v, u);
            let offset = if self.road { EPS } else { -EPS };
            let side = |x: P2| sign * cross(edge, sub(x, u)) + offset * dist(u, v);
            let (s, t) = (side(a), side(b));
            if s < 0. && t < 0. {
                return None;
            }
            if s < 0. {
                lo = lo.max(s / (s - t));
            }
            if t < 0. {
                hi = hi.min(s / (s - t));
            }
            if hi < lo {
                return None;
            }
        }
        Some([lo, hi])
    }
    fn height(&self, p: P2) -> f64 {
        let [a, b, c] = self.triangle;
        let d = cross(sub(b, a), sub(c, a));
        let u = cross(sub(p, a), sub(c, a)) / d;
        let v = cross(sub(b, a), sub(p, a)) / d;
        self.y[0] * (1. - u - v) + self.y[1] * u + self.y[2] * v
    }
}

#[derive(Default)]
struct Ground {
    faces: Vec<Face>,
    cells: HashMap<Cell, Vec<usize>>,
}

impl Ground {
    fn from_mesh(mesh: &MeshWorld) -> Self {
        let mut g = Self::default();
        for tile in mesh.tiles.values() {
            for (&kind, tri) in tile.surface_kinds.iter().zip(tile.indices.chunks_exact(3)) {
                if matches!(
                    kind,
                    SurfaceKind::Marking
                        | SurfaceKind::Rail
                        | SurfaceKind::Handrail
                        | SurfaceKind::CurbFace
                        | SurfaceKind::RetainingWall
                ) || tile.semantics[tri[0] as usize].flags
                    & (sem_flags::ELEVATED | sem_flags::UNDERGROUND)
                    != 0
                {
                    continue;
                }
                let road = matches!(
                    kind,
                    SurfaceKind::Asphalt
                        | SurfaceKind::JunctionPad
                        | SurfaceKind::Gutter
                        | SurfaceKind::BikeLane
                        | SurfaceKind::ParkingLot
                        | SurfaceKind::DrivewayApron
                );
                let points =
                    std::array::from_fn(|i| tile.positions[tri[i] as usize].map(f64::from));
                if let Some(face) = Face::new(points, road) {
                    g.insert(face);
                }
            }
        }
        g
    }
    fn insert(&mut self, face: Face) {
        for cell in cells(&face.triangle) {
            self.cells.entry(cell).or_default().push(self.faces.len());
        }
        self.faces.push(face);
    }
    fn at(&self, p: P2) -> Option<f64> {
        let key = ((p[0] / UNIT).floor() as i32, (p[1] / UNIT).floor() as i32);
        let mut top: Option<f64> = None;
        for &i in self.cells.get(&key)? {
            let face = &self.faces[i];
            if face.interval(p, p).is_none() {
                continue;
            }
            if !face.road {
                return None;
            }
            let height = face.height(p);
            top = Some(top.map_or(height, |z| z.max(height)));
        }
        top
    }
    // Contract points are f64 while the emitted mesh is world-space f32.
    // An endpoint may round outside a face by a fraction of one millimetre.
    // Move only the turn contact into that face, within the join tolerance.
    fn contact(&self, point: P2) -> Option<P2> {
        if self.at(point).is_some() {
            return Some(point);
        }
        for radius in [0.0001, 0.00025, 0.0005] {
            for i in 0..16 {
                let angle = i as f64 * std::f64::consts::TAU / 16.;
                let next = add(point, scale([angle.cos(), angle.sin()], radius));
                if self.at(next).is_some() {
                    return Some(next);
                }
            }
        }
        None
    }
    fn covered(&self, a: P2, b: P2) -> bool {
        let mut hits = Vec::new();
        for cell in cells(&[a, b]) {
            let Some(list) = self.cells.get(&cell) else {
                continue;
            };
            for &i in list {
                let face = &self.faces[i];
                let Some([lo, hi]) = face.interval(a, b) else {
                    continue;
                };
                if hi - lo <= 1e-9 {
                    continue;
                }
                if !face.road {
                    return false;
                }
                hits.push([lo, hi]);
            }
        }
        hits.sort_by(|a, b| a[0].total_cmp(&b[0]));
        let mut end = 0_f64;
        for [lo, hi] in hits {
            if lo > end + 1e-7 {
                return false;
            }
            end = end.max(hi);
        }
        end >= 1. - 1e-7
    }
    // The distance between disjoint 2-D segments occurs at an endpoint
    // of one of them. Check the actual kerb triangles, including corners
    // that fall between wheel samples, before invoking the fitter.
    fn near_obstacle(&self, points: &[P2], radius: f64) -> bool {
        use crate::geom2d::project_point_to_segment;
        points.windows(2).any(|edge| {
            let (a, b) = (edge[0], edge[1]);
            let (lo, hi) = bbox(edge);
            let range = [
                [lo[0] - radius, lo[1] - radius],
                [hi[0] + radius, hi[1] + radius],
            ];
            cells(&range).any(|cell| {
                let Some(faces) = self.cells.get(&cell) else {
                    return false;
                };
                faces.iter().any(|&index| {
                    let face = &self.faces[index];
                    if face.road {
                        return false;
                    }
                    let [p, q, r] = face.triangle;
                    [(p, q), (q, r), (r, p)].iter().any(|&(u, v)| {
                        project_point_to_segment(a, u, v).2 < radius
                            || project_point_to_segment(b, u, v).2 < radius
                            || project_point_to_segment(u, a, b).2 < radius
                    })
                })
            })
        })
    }
    fn clear(&self, p: P2, r: f64) -> bool {
        if self.at(p).is_none() {
            return false;
        }
        if r <= 0. {
            return true;
        }
        let diagonal = std::f64::consts::FRAC_1_SQRT_2;
        for v in [
            [1., 0.],
            [-1., 0.],
            [0., 1.],
            [0., -1.],
            [diagonal, diagonal],
            [-diagonal, diagonal],
            [diagonal, -diagonal],
            [-diagonal, -diagonal],
        ] {
            if self.at(add(p, scale(v, r))).is_none() {
                return false;
            }
        }
        true
    }
    fn supported(&self, points: &[P2], radius: f64) -> bool {
        points.windows(2).all(|edge| {
            if !self.covered(edge[0], edge[1]) {
                return false;
            }
            if radius <= 0. {
                return true;
            }
            let count = (dist(edge[0], edge[1]) / 0.4).ceil().max(1.) as usize;
            (0..=count).all(|i| self.clear(lerp(edge[0], edge[1], i as f64 / count as f64), radius))
        })
    }
}

fn lerp(a: P2, b: P2, t: f64) -> P2 {
    add(a, scale(sub(b, a), t))
}

// Two circular arcs with a common tangent can reach a skew junction more
// gently than a single cubic. Reject wraps rather than inventing a loop.
fn tangent_path(a: P2, b: P2, dir_a: P2, dir_b: P2, radius: f64) -> Option<Vec<P2>> {
    use crate::geom2d::{dot, right_normal};
    let turn = cross(dir_a, dir_b).signum();
    let c0 = add(a, scale(right_normal(dir_a), radius * turn));
    let c1 = add(b, scale(right_normal(dir_b), radius * turn));
    if dist(c0, c1) < 0.1 {
        return None;
    }
    let heading = normalize(sub(c1, c0));
    let angle = |p: P2, q: P2| cross(p, q).atan2(dot(p, q));
    let first = angle(dir_a, heading);
    let last = angle(heading, dir_b);
    if first * turn < 0. || last * turn < 0. || first.abs() + last.abs() > std::f64::consts::PI {
        return None;
    }
    let mut points = vec![a];
    for (center, start, sweep) in [(c0, dir_a, first), (c1, heading, last)] {
        let origin = scale(right_normal(start), -radius * turn);
        let count = (radius * sweep.abs() / 0.3).ceil().max(1.) as usize;
        for k in 0..=count {
            let angle = sweep * k as f64 / count as f64;
            let p = add(
                center,
                [
                    origin[0] * angle.cos() - origin[1] * angle.sin(),
                    origin[0] * angle.sin() + origin[1] * angle.cos(),
                ],
            );
            if dist(p, *points.last().unwrap()) > 1e-6 {
                points.push(p);
            }
        }
    }
    *points.last_mut().unwrap() = b;
    Some(points)
}

fn candidate(a: P2, b: P2, dir_a: P2, dir_b: P2, handles: [f64; 2]) -> Vec<P2> {
    let p = add(a, scale(dir_a, handles[0]));
    let q = sub(b, scale(dir_b, handles[1]));
    (0..=32)
        .map(|i| {
            let t = i as f64 / 32.;
            lerp(
                lerp(lerp(a, p, t), lerp(p, q, t), t),
                lerp(lerp(p, q, t), lerp(q, b, t), t),
                t,
            )
        })
        .collect()
}

// Circumradius of successive samples, including the approach/departure
// tangents. A tangent discontinuity may be worse than the bend itself.
fn min_radius(path: &[P2], dir_a: P2, dir_b: P2) -> f64 {
    let a = sub(path[0], dir_a);
    let b = add(*path.last().unwrap(), dir_b);
    let chain = std::iter::once(a)
        .chain(path.iter().copied())
        .chain(std::iter::once(b))
        .collect::<Vec<_>>();
    chain
        .windows(3)
        .map(|v| {
            let u = sub(v[1], v[0]);
            let w = sub(v[2], v[1]);
            let area2 = cross(u, w).abs();
            if area2 < 1e-10 {
                return if u[0] * w[0] + u[1] * w[1] < 0. {
                    0.
                } else {
                    f64::INFINITY
                };
            }
            dist(v[0], v[1]) * dist(v[1], v[2]) * dist(v[0], v[2]) / (2. * area2)
        })
        .fold(f64::INFINITY, f64::min)
}

fn search(ground: &Ground, a: P2, b: P2, radius: f64, step: f64) -> Option<Vec<P2>> {
    let extent = dist(a, b).max(5.);
    let inside = |p: P2| dist(p, a) + dist(p, b) <= 1.35 * extent + 5.;
    let point = |(x, z): Cell| add(a, [x as f64 * step, z as f64 * step]);
    let start = (0, 0);
    let mut frontier = BinaryHeap::new();
    frontier.push(Reverse((0u64, start)));
    let mut reached = HashMap::new();
    reached.insert(start, (0., start));
    let mut visited = BTreeSet::new();
    while let Some(Reverse((_, key))) = frontier.pop() {
        if !visited.insert(key) {
            continue;
        }
        if visited.len() > 25000 {
            break;
        }
        let p = point(key);
        if dist(p, b) < step * 1.5 && ground.covered(p, b) {
            let mut path = vec![b];
            let mut cursor = key;
            while cursor != start {
                path.push(point(cursor));
                cursor = reached[&cursor].1;
            }
            path.push(a);
            path.reverse();
            return Some(path);
        }
        let (cost, parent) = reached[&key];
        for (dx, dz) in [
            (1, 0),
            (0, 1),
            (-1, 0),
            (0, -1),
            (1, 1),
            (1, -1),
            (-1, 1),
            (-1, -1),
        ] {
            let next = (key.0 + dx, key.1 + dz);
            if visited.contains(&next) {
                continue;
            }
            let q = point(next);
            let penalty = if key == start || (key.0 - parent.0, key.1 - parent.1) == (dx, dz) {
                0.
            } else {
                step * 0.25
            };
            let trial = cost + dist(p, q) + penalty;
            if reached.get(&next).is_some_and(|v| v.0 <= trial) || !inside(q) {
                continue;
            }
            // An approach fixed to the edge of a lane cannot gain its full
            // width until after the first few metres. Preserve the endpoints.
            let clearance = radius.min(dist(q, a)).min(dist(q, b));
            if !ground.clear(q, clearance) || !ground.covered(p, q) {
                continue;
            }
            reached.insert(next, (trial, key));
            let priority = ((trial + dist(q, b)) * 10000.).round() as u64;
            frontier.push(Reverse((priority, next)));
        }
    }
    None
}

// Shorten the lattice route without cutting corners off the carriageway.
// Keep the incoming and outgoing tangents when a short lead-in fits.
fn smooth(ground: &Ground, path: Vec<P2>, radius: f64) -> Vec<P2> {
    let mut keep = vec![path[0]];
    let mut index = 0;
    while index + 1 < path.len() {
        let mut next = index + 1;
        for j in (index + 2..path.len()).rev() {
            if ground.supported(&[path[index], path[j]], radius) {
                next = j;
                break;
            }
        }
        keep.push(path[next]);
        index = next;
    }
    for _ in 0..3 {
        let mut rounded = vec![keep[0]];
        for seg in keep.windows(2) {
            rounded.extend([lerp(seg[0], seg[1], 0.25), lerp(seg[0], seg[1], 0.75)]);
        }
        rounded.push(*keep.last().unwrap());
        if !ground.supported(&rounded, radius) {
            break;
        }
        keep = rounded;
    }
    keep
}

fn fit(ground: &Ground, a: P2, b: P2, dir_a: P2, dir_b: P2, desired: f64) -> Option<Vec<P2>> {
    let a = ground.contact(a)?;
    let b = ground.contact(b)?;
    let length = dist(a, b);
    if length < 0.05 {
        return None;
    }
    for radius in [desired, desired.min(0.85), desired.min(0.25), 0.] {
        let mut best = None;
        // Independent handles allow a skew junction to turn late on one
        // side without forcing early steering on the other side.
        let handles = [0.08, 0.15, 0.25, 0.35, 0.4, 0.45, 0.55, 0.65, 0.75];
        for m in handles {
            for n in handles {
                let points = candidate(a, b, dir_a, dir_b, [m * length, n * length]);
                let bend = min_radius(&points, dir_a, dir_b);
                if best.as_ref().is_some_and(|(score, _)| bend <= *score) {
                    continue;
                }
                if ground.supported(&points, radius)
                    && (radius == 0. || !ground.near_obstacle(&points, radius))
                {
                    best = Some((bend, points));
                }
            }
        }
        if radius > 0.3 && best.as_ref().is_none_or(|(bend, _)| *bend < 5.2) {
            for turn in [7., 6., 5.5, 5.2] {
                let Some(points) = tangent_path(a, b, dir_a, dir_b, turn) else {
                    continue;
                };
                if ground.supported(&points, radius) && !ground.near_obstacle(&points, radius) {
                    best = Some((turn, points));
                    break;
                }
            }
        }
        // A skew mouth can leave the only usable corridor to one side of
        // the direct cubic. A quartic offset with zero value and derivative
        // at both ends shifts the middle while preserving both tangents.
        if radius > 0.3 && best.as_ref().is_none_or(|(bend, _)| *bend < 5.) {
            let normal = crate::geom2d::right_normal(normalize(sub(b, a)));
            for m in [0.08, 0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75] {
                for n in [0.08, 0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75] {
                    let direct = candidate(a, b, dir_a, dir_b, [m * length, n * length]);
                    for offset in [-2.5, -1.75, -1., -0.5, 0.5, 1., 1.75, 2.5] {
                        let mut points = direct.clone();
                        for (i, p) in points.iter_mut().enumerate() {
                            let t = i as f64 / 32.;
                            let gain = 16. * (t * (1. - t)).powi(2);
                            *p = add(*p, scale(normal, gain * offset));
                        }
                        let bend = min_radius(&points, dir_a, dir_b);
                        if best.as_ref().is_some_and(|(score, _)| bend <= *score) {
                            continue;
                        }
                        if ground.supported(&points, radius)
                            && !ground.near_obstacle(&points, radius)
                        {
                            best = Some((bend, points));
                        }
                    }
                }
            }
        }
        if let Some((_, points)) = best {
            return Some(points);
        }
        let step = if radius > 0.3 { 0.45 } else { 0.25 };
        let lead_in = add(a, scale(dir_a, 0.5));
        let lead_out = sub(b, scale(dir_b, 0.5));
        let mut start = a;
        let mut end = b;
        if ground.covered(a, lead_in) {
            start = lead_in;
        }
        if ground.covered(lead_out, b) {
            end = lead_out;
        }
        let route =
            search(ground, start, end, radius, step).or_else(|| search(ground, a, b, radius, step));
        if let Some(mut path) = route {
            if path[0] != a {
                path.insert(0, a);
            }
            if *path.last().unwrap() != b {
                path.push(b);
            }
            let path = smooth(ground, path, radius);
            if ground.supported(&path, 0.) {
                return Some(path);
            }
        }
    }
    None
}

fn lift(ground: &Ground, points: &[P2], start: [f64; 3], end: [f64; 3]) -> Vec<[f64; 3]> {
    let ss = crate::geom2d::arc_lengths(points);
    let len = ss.last().copied().unwrap_or(0.).max(0.001);
    let z0 = ground.at(xy(start)).unwrap_or(start[1]);
    let z1 = ground.at(xy(end)).unwrap_or(end[1]);
    let mut result = Vec::with_capacity(points.len());
    for (&p, &s) in points.iter().zip(&ss) {
        let f = s / len;
        let z = ground.at(p).unwrap_or(z0 * (1. - f) + z1 * f);
        let offset = (start[1] - z0) * (1. - f) + (end[1] - z1) * f;
        result.push([p[0], z + offset, p[1]]);
    }
    result[0] = [points[0][0], start[1], points[0][1]];
    let last = points.last().unwrap();
    *result.last_mut().unwrap() = [last[0], end[1], last[1]];
    result
}

// This is a geometric classification only. Restrictions, lane permissions,
// signal phases and legal status are all established by the contract builder.
fn paired_reversal(names: [&str; 2], one_way: [SourceOneway; 2], headings: [P2; 2]) -> bool {
    !names[0].trim().is_empty()
        && names[0].trim().eq_ignore_ascii_case(names[1].trim())
        && !one_way.contains(&SourceOneway::Both)
        && crate::geom2d::dot(headings[0], headings[1]) < -0.75
}

pub(super) fn classify_reversals(
    net: &CleanedNetwork,
    lanes: &[DrivableLane],
    arcs: &mut [TurnArc],
) {
    let lanes: HashMap<_, _> = lanes.iter().map(|l| (l.id, l)).collect();
    let corridors: HashMap<_, _> = net.corridors.iter().map(|c| (c.id, c)).collect();
    for arc in arcs {
        if !matches!(arc.movement, TurnMovement::Left | TurnMovement::Right) {
            continue;
        }
        let (Some(from), Some(to)) = (lanes.get(&arc.from_lane_id), lanes.get(&arc.to_lane_id))
        else {
            continue;
        };
        if from.kind == StripKind::BikeOnly || from.kind == StripKind::Tramway {
            continue;
        }
        let (Some(a), Some(b)) = (
            corridors.get(&from.corridor_id),
            corridors.get(&to.corridor_id),
        ) else {
            continue;
        };
        let n = from.centerline_3d.len();
        if a.roundabout || b.roundabout || a.id == b.id || n < 2 || to.centerline_3d.len() < 2 {
            continue;
        }
        let inbound = normalize(sub(
            xy(from.centerline_3d[n - 1]),
            xy(from.centerline_3d[n - 2]),
        ));
        let outbound = normalize(sub(xy(to.centerline_3d[1]), xy(to.centerline_3d[0])));
        if paired_reversal(
            [&a.name, &b.name],
            [a.oneway, b.oneway],
            [inbound, outbound],
        ) {
            arc.movement = TurnMovement::UTurn;
        }
    }
}

pub(crate) fn constrain(contract: &mut StreetContract, mesh: &MeshWorld) {
    let graph = &mut contract.traffic_graph;
    if graph.turn_arcs.is_empty() {
        return;
    }
    let ground = Ground::from_mesh(mesh);
    let lookup: HashMap<_, _> = graph.lanes.iter().map(|l| (l.id, l)).collect();
    let mut changed = BTreeSet::new();
    let mut ids = BTreeSet::new();
    for arc in &mut graph.turn_arcs {
        if !arc.legal || arc.points_3d.len() < 2 {
            continue;
        }
        let (Some(a), Some(b)) = (lookup.get(&arc.from_lane_id), lookup.get(&arc.to_lane_id))
        else {
            continue;
        };
        if a.level_id != 0
            || b.level_id != 0
            || a.centerline_3d.len() < 2
            || b.centerline_3d.len() < 2
        {
            continue;
        }
        let points = arc.points_3d.iter().copied().map(xy).collect::<Vec<_>>();
        let supported = ground.supported(&points, 0.);
        if supported && (a.kind == StripKind::BikeOnly || !ground.near_obstacle(&points, 1.)) {
            continue;
        }
        let n = a.centerline_3d.len();
        let start = a.centerline_3d[n - 1];
        let end = b.centerline_3d[0];
        let d0 = normalize(sub(xy(start), xy(a.centerline_3d[n - 2])));
        let d1 = normalize(sub(xy(b.centerline_3d[1]), xy(end)));
        let radius = if a.kind == StripKind::BikeOnly {
            0.30
        } else {
            1.00
        };
        // Avoid an expensive search when a fixed endpoint is itself too
        // close to an obstruction to attain the requested side clearance.
        if supported && (!ground.clear(xy(start), radius) || !ground.clear(xy(end), radius)) {
            continue;
        }
        let Some(new) = fit(&ground, xy(start), xy(end), d0, d1, radius) else {
            continue;
        };
        if supported && (!ground.supported(&new, radius) || ground.near_obstacle(&new, radius)) {
            continue;
        }
        arc.points_3d = lift(&ground, &new, start, end);
        changed.insert(arc.junction_id);
        ids.insert(arc.id);
        let crosses = |line: [P2; 2]| {
            new.windows(2)
                .any(|pair| intersect_segments(pair[0], pair[1], line[0], line[1], 0.01).is_some())
        };
        for crossing in &contract.pedestrian_graph.crosswalks {
            if crossing.cluster_id == arc.junction_id
                && crosses(crossing.center_line)
                && !arc.yields_to_crosswalks.contains(&crossing.id)
            {
                arc.yields_to_crosswalks.push(crossing.id);
            }
        }
        if a.kind != StripKind::BikeOnly {
            for crossing in &contract.pedestrian_graph.crossbikes {
                if crossing.cluster_id == arc.junction_id
                    && crosses(crossing.center_line)
                    && !arc.yields_to_crossbikes.contains(&crossing.id)
                {
                    arc.yields_to_crossbikes.push(crossing.id);
                }
            }
        }
    }
    if ids.is_empty() {
        return;
    }
    // Re-evaluate the spatial conflicts of changed movements only. Preserve
    // the previous conflict order and all unrelated control associations.
    graph
        .conflicts
        .retain(|c| !ids.contains(&c.arc_a) && !ids.contains(&c.arc_b));
    for junction in changed {
        let turns = graph
            .turn_arcs
            .iter()
            .filter(|arc| arc.junction_id == junction)
            .cloned()
            .collect::<Vec<TurnArc>>();
        let mut conflicts = Vec::new();
        add_turn_conflicts(&turns, &mut conflicts);
        graph.conflicts.extend(
            conflicts
                .into_iter()
                .filter(|c| ids.contains(&c.arc_a) || ids.contains(&c.arc_b)),
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rectangle(g: &mut Ground, lo: P2, hi: P2, road: bool) {
        let p = [lo[0], 0., lo[1]];
        let q = [hi[0], 0., lo[1]];
        let r = [hi[0], 0., hi[1]];
        let s = [lo[0], 0., hi[1]];
        for tri in [[p, q, r], [p, r, s]] {
            g.insert(Face::new(tri, road).unwrap());
        }
    }

    #[test]
    fn paired_carriageways_classify_only_opposing_named_one_way_legs() {
        use SourceOneway::{Both, Forward, Reverse};
        let headings = [[1., 0.], [-1., 0.]];
        let pair = ["Avenue", "Avenue"];
        assert!(paired_reversal(pair, [Forward, Reverse], headings));
        assert!(paired_reversal(pair, [Forward, Forward], headings));
        assert!(!paired_reversal(pair, [Forward, Both], headings));
        assert!(!paired_reversal(["", ""], [Forward, Forward], headings));
        assert!(!paired_reversal(
            ["Avenue", "Street"],
            [Forward, Forward],
            headings
        ));
        assert!(!paired_reversal(
            pair,
            [Forward, Forward],
            [[1., 0.], [0., 1.]]
        ));
    }

    #[test]
    fn exact_support_rejects_a_thin_median_even_between_samples() {
        let mut g = Ground::default();
        rectangle(&mut g, [-2., -3.], [12., 3.], true);
        rectangle(&mut g, [4.001, -0.8], [4.019, 0.8], false);
        let a = [0., 0.];
        let b = [10., 0.];
        assert!(!g.covered(a, b));
        let path = fit(&g, a, b, [1., 0.], [1., 0.], 0.20).unwrap();
        assert!(g.supported(&path, 0.));
        assert_eq!(path.first(), Some(&a));
        assert_eq!(path.last(), Some(&b));
        assert!(path.iter().any(|p| p[1].abs() > 0.8));
    }

    #[test]
    fn skew_turn_keeps_both_approach_tangents_and_wheel_space() {
        let mut g = Ground::default();
        rectangle(&mut g, [-2., -12.], [14., 2.], true);
        rectangle(&mut g, [6., -12.], [14., -6.], false);
        let a = [0., 0.];
        let b = [12., -4.];
        let u = [0., -1.];
        let v = [1., 0.];
        let path = fit(&g, a, b, u, v, 0.85).unwrap();
        assert!(g.supported(&path, 0.85));
        assert!(min_radius(&path, u, v) > 1.5);
        assert_eq!(path.first(), Some(&a));
        assert_eq!(path.last(), Some(&b));
    }

    #[test]
    fn common_tangent_keeps_approach_axes_without_a_loop() {
        let a = [0., 0.];
        let b = [12., 12.];
        let u = [1., 0.];
        let v = [0., 1.];
        let path = tangent_path(a, b, u, v, 5.2).unwrap();
        assert_eq!(path[0], a);
        assert_eq!(*path.last().unwrap(), b);
        assert!(min_radius(&path, u, v) > 5.19);
        assert!(tangent_path(a, [12., -4.], u, v, 5.2).is_none());
    }

    #[test]
    fn bus_turn_can_clear_a_curb_that_the_center_just_misses() {
        let mut g = Ground::default();
        rectangle(&mut g, [-2., -4.], [14., 4.], true);
        rectangle(&mut g, [5., -3.], [7., -0.005], false);
        let a = [0., 0.];
        let b = [12., 0.];
        let u = [1., 0.];
        assert!(g.supported(&[a, b], 0.));
        assert!(!g.supported(&[a, b], 1.));
        assert!(g.near_obstacle(&[a, b], 1.));
        let path = fit(&g, a, b, u, u, 1.).unwrap();
        assert!(g.supported(&path, 1.));
        assert!(!g.near_obstacle(&path, 1.));
        assert_eq!((path[0], *path.last().unwrap()), (a, b));
    }

    #[test]
    fn contact_recovers_world_rounding_without_relocating_the_lane() {
        let mut g = Ground::default();
        rectangle(&mut g, [0., -2.], [6., 2.], true);
        let a = [-0.0001, 0.];
        let path = fit(&g, a, [4., 0.], [1., 0.], [1., 0.], 0.30).unwrap();
        assert!(dist(path[0], a) < 0.001);
        assert!(g.supported(&path, 0.));
        assert!(g.contact([-0.002, 0.]).is_none());
    }

    #[test]
    fn no_curve_bridges_a_complete_gap() {
        let mut g = Ground::default();
        rectangle(&mut g, [-1., -1.], [2., 1.], true);
        rectangle(&mut g, [4., -1.], [6., 1.], true);
        assert!(fit(&g, [0., 0.], [5., 0.], [1., 0.], [1., 0.], 0.3).is_none());
    }
}
