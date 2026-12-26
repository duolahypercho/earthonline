//! Local visibility routing for the streamed footway graph and short walks to a door.
//! Obstacles come from the map in world metres. Each convex footprint may be
//! registered in either winding. A crossing is legal only on its original link.
use crate::geom::{self, P2};
use std::{collections::HashMap, sync::Arc};

fn sub(a: P2, b: P2) -> P2 {
    [a[0] - b[0], a[1] - b[1]]
}
fn dot(a: P2, b: P2) -> f64 {
    a[0] * b[0] + a[1] * b[1]
}
fn length(v: P2) -> f64 {
    v[0].hypot(v[1])
}
fn offset(a: P2, v: P2, s: f64) -> P2 {
    [a[0] + s * v[0], a[1] + s * v[1]]
}

struct Barrier {
    planes: Vec<(P2, P2)>,
    corners: Vec<P2>,
    min: P2,
    max: P2,
}

impl Barrier {
    fn new(ring: &[P2], radius: f64) -> Option<Self> {
        if ring.len() < 3 || !ring.iter().flatten().all(|x| x.is_finite()) {
            return None;
        }
        let centre = ring
            .iter()
            .fold([0.; 2], |p, &q| offset(p, q, 1.0 / ring.len() as f64));
        let mut planes = Vec::new();
        for (&a, &b) in ring.iter().zip(ring.iter().cycle().skip(1)) {
            let d = sub(b, a);
            let len = length(d);
            if len < 1e-6 {
                continue;
            }
            let mut n = [d[1] / len, -d[0] / len];
            if dot(sub(centre, a), n) > 0.0 {
                n = [-n[0], -n[1]];
            }
            planes.push((offset(a, n, radius), n));
        }
        if planes.len() < 3 {
            return None;
        }
        let mut corners = Vec::new();
        let mut min = [f64::INFINITY; 2];
        let mut max = [f64::NEG_INFINITY; 2];
        for (i, &(p, n)) in planes.iter().enumerate() {
            let prev = planes[(i + planes.len() - 1) % planes.len()].1;
            let denom = 1.0 + dot(n, prev);
            if denom < 1e-6 {
                continue;
            }
            let bisector = offset(n, prev, 1.0);
            let corner = offset(offset(p, n, -radius), bisector, (radius + 0.08) / denom);
            for j in 0..2 {
                min[j] = min[j].min(corner[j]);
                max[j] = max[j].max(corner[j]);
            }
            corners.push(corner);
        }
        (corners.len() >= 3).then_some(Self {
            planes,
            corners,
            min,
            max,
        })
    }

    // Clip a whole swept segment against the expanded half planes, including
    // the case where both feet are clear but the step cuts through a corner.
    fn intersects(&self, a: P2, b: P2) -> bool {
        let (mut lo, mut hi) = (0.0_f64, 1.0_f64);
        for &(p, n) in &self.planes {
            let u = dot(sub(a, p), n);
            let v = dot(sub(b, p), n);
            if u >= 0.0 && v >= 0.0 {
                return false;
            }
            if u >= 0.0 {
                lo = lo.max(u / (u - v));
            }
            if v >= 0.0 {
                hi = hi.min(u / (u - v));
            }
            if lo > hi {
                return false;
            }
        }
        true
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Action {
    Transit,
    Shop,
    Cafe,
    Park,
}

#[derive(Clone, Copy, Debug)]
pub struct Stop {
    pub at: P2,
    pub action: Action,
    pub hours: [f32; 2],
}

#[derive(Clone, Copy, Debug)]
pub struct Visit {
    pub stop: Stop,
    pub arc: f64,
}

#[derive(Default)]
pub struct WalkMap {
    pub activities: crate::activities::Catalog,
    pub elevation: Option<Arc<dyn Fn(P2) -> f64 + Send + Sync>>,
    /// Outdoor floor for social awareness, independent of streamed meshes.
    pub social_level: Option<Arc<dyn Fn(P2) -> f64 + Send + Sync>>,
    pub terrain: Option<Arc<dyn Fn(P2) -> f64 + Send + Sync>>,
    /// Can the apron of a public entrance extend onto this surface?
    pub pavement: Option<Arc<dyn Fn(P2) -> bool + Send + Sync>>,
    barriers: Vec<Barrier>,
    stops: HashMap<(i32, i32), Vec<Stop>>,
    pub places: Option<Arc<eo_data::places::PlaceIndex>>,
    pub blocked: Option<Arc<dyn Fn(P2) -> bool + Send + Sync>>,
}

fn cell(p: P2) -> (i32, i32) {
    ((p[0] / 32.).floor() as i32, (p[1] / 32.).floor() as i32)
}

/// Allow turning room for two shoulders outside an open well and its rail.
pub const WELL_APPROACH_CLEARANCE: f64 = 0.95;

impl WalkMap {
    pub(crate) fn social_height(&self, at: P2) -> f64 {
        self.social_level.as_ref().or(self.elevation.as_ref()).map_or(0., |h| h(at))
    }

    pub fn add_opening(&mut self, ring: &[P2]) {
        self.add_barrier(ring, WELL_APPROACH_CLEARANCE);
        // A stair has an open end. A closed four-corner shaft is an obstacle only.
        if ring.len() > 4 {
            let mouth = [0, 1].map(|j| (ring[0][j] + ring[ring.len() - 1][j]) * 0.5);
            self.add_stop(Stop {
                at: self.outside(mouth),
                action: Action::Transit,
                hours: [0., 24.],
            });
        }
    }
    pub fn add_barrier(&mut self, ring: &[P2], clearance: f64) {
        if let Some(barrier) = Barrier::new(ring, clearance) {
            self.barriers.push(barrier);
        }
    }
    pub fn add_stop(&mut self, stop: Stop) {
        self.stops.entry(cell(stop.at)).or_default().push(stop);
    }
    pub fn clear(&self, a: P2, b: P2) -> bool {
        !self.barriers.iter().any(|o| {
            (0..2).all(|j| a[j].min(b[j]) <= o.max[j] && a[j].max(b[j]) >= o.min[j])
                && o.intersects(a, b)
        })
    }

    pub fn open_destination(
        &self,
        kind: eo_data::places::PlaceKind,
        from: P2,
        hour: f64,
    ) -> Option<eo_data::places::PlaceId> {
        let index = self.places.as_ref()?;
        let nearest = index.nearest_open_of_kind(kind, from[0], from[1], hour, 1500.)?;
        let door = index.get(nearest)?.door.pos;
        if self.clear(door, door) {
            return Some(nearest);
        }
        index
            .places_in_radius(from[0], from[1], 1500.)
            .into_iter()
            .find(|&id| {
                index.get(id).is_some_and(|p| {
                    p.kind == kind && p.is_open(hour) && self.clear(p.door.pos, p.door.pos)
                })
            })
    }

    pub fn visits(&self, path: &[P2], cum: &[f64]) -> Vec<Visit> {
        use eo_data::places::PlaceKind;
        let mut visits = Vec::new();
        let mut try_stop = |stop: Stop| {
            let (arc, _) = geom::project_arc(path, cum, stop.at);
            let (x, z, _, _, _) = geom::at_arc(path, cum, arc);
            let d = length(sub(stop.at, [x, z]));
            if d > if stop.action == Action::Transit {
                5.0
            } else {
                9.0
            } {
                return;
            }
            if self.clear([x, z], stop.at) {
                visits.push(Visit { stop, arc });
            }
        };
        let half = cum.last().copied().unwrap_or(0.0) * 0.5;
        let (mx, mz, _, _, _) = geom::at_arc(path, cum, half);
        let mid = [mx, mz];
        let reach = half + 10.0;
        let (x0, z0) = cell(offset(mid, [-1., -1.], reach));
        let (x1, z1) = cell(offset(mid, [1., 1.], reach));
        for x in x0..=x1 {
            for z in z0..=z1 {
                if let Some(stops) = self.stops.get(&(x, z)) {
                    for &stop in stops {
                        try_stop(stop);
                    }
                }
            }
        }
        if let Some(index) = &self.places {
            for id in index.places_in_radius(mid[0], mid[1], reach) {
                let Some(place) = index.get(id) else { continue };
                let action = match place.kind {
                    PlaceKind::Supermarket | PlaceKind::Convenience => Action::Shop,
                    PlaceKind::Cafe | PlaceKind::Restaurant | PlaceKind::Bar => Action::Cafe,
                    PlaceKind::ParkPlaza | PlaceKind::Landmark => Action::Park,
                    _ => continue,
                };
                try_stop(Stop {
                    at: place.door.pos,
                    action,
                    hours: place.open_hours,
                });
            }
        }
        visits
    }

    pub fn outside(&self, mut p: P2) -> P2 {
        for o in &self.barriers {
            if (0..2).any(|j| p[j] < o.min[j] || p[j] > o.max[j]) || !o.intersects(p, p) {
                continue;
            }
            if let Some(q) = o
                .planes
                .iter()
                .map(|&(a, n)| offset(p, n, dot(sub(a, p), n) + 0.05))
                .filter(|&q| {
                    self.clear(q, q) && !self.blocked.as_ref().is_some_and(|blocked| blocked(q))
                })
                .min_by(|&a, &b| length(sub(a, p)).total_cmp(&length(sub(b, p))))
            {
                p = q;
            }
        }
        p
    }

    pub fn steer(&self, from: P2, goal: P2) -> P2 {
        if self.clear(from, goal) {
            return goal;
        }
        if !self.clear(from, from) {
            return self.outside(from);
        }
        self.detour(from, self.outside(goal))
            .and_then(|p| p.first().copied())
            .unwrap_or(from)
    }

    pub fn constrain(&self, from: P2, goal: P2, budget: f64) -> P2 {
        let aim = self.steer(from, goal);
        let d = sub(aim, from);
        let step = offset(from, d, (budget / length(d).max(1e-8)).min(1.0));
        if self.clear(from, step) || !self.clear(from, from) {
            step
        } else {
            from
        }
    }

    pub fn detour(&self, a: P2, b: P2) -> Option<Vec<P2>> {
        let mut nodes = vec![a, b];
        for o in &self.barriers {
            if (0..2).any(|j| a[j].min(b[j]) > o.max[j] + 6.0 || a[j].max(b[j]) < o.min[j] - 6.0) {
                continue;
            }
            nodes.extend(
                o.corners
                    .iter()
                    .copied()
                    .filter(|&p| self.clear(p, p) && !self.blocked.as_ref().is_some_and(|f| f(p))),
            );
        }
        let mut cost = vec![f64::INFINITY; nodes.len()];
        let mut prev = vec![0; nodes.len()];
        let mut done = vec![false; nodes.len()];
        cost[0] = 0.0;
        loop {
            let i = (0..nodes.len())
                .filter(|&k| !done[k] && cost[k].is_finite())
                .min_by(|&i, &j| cost[i].total_cmp(&cost[j]))?;
            if i == 1 {
                break;
            }
            done[i] = true;
            for j in 1..nodes.len() {
                if done[j] {
                    continue;
                }
                let d = sub(nodes[j], nodes[i]);
                let len = length(d);
                if cost[i] + len >= cost[j] || !self.clear(nodes[i], nodes[j]) {
                    continue;
                }
                if let Some(blocked) = &self.blocked {
                    let steps = (len / 0.5).ceil() as usize;
                    if (1..steps).any(|k| blocked(offset(nodes[i], d, k as f64 / steps as f64))) {
                        continue;
                    }
                }
                cost[j] = cost[i] + len;
                prev[j] = i;
            }
        }
        let mut path = vec![b];
        let mut i = 1;
        while prev[i] != 0 {
            i = prev[i];
            path.push(nodes[i]);
        }
        path.reverse();
        Some(path)
    }

    /// Preserve surveyed bends. Skip samples in a newly opened hole and
    /// reconnect their two banks using the shortest visible corner chain.
    pub fn route(&self, points: &[P2]) -> Option<Vec<P2>> {
        let mut result = vec![self.outside(*points.first()?)];
        for (i, &point) in points.iter().enumerate().skip(1) {
            if i + 1 < points.len() && !self.clear(point, point) {
                continue;
            }
            let next = self.outside(point);
            let from = *result.last()?;
            if length(sub(from, next)) < 1e-6 {
                continue;
            }
            if self.clear(from, next) {
                result.push(next);
            } else {
                result.extend(self.detour(from, next)?);
            }
        }
        (result.len() >= 2).then_some(result)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn daily_walk_takes_the_open_side_for_both_windings() {
        let mut ring = [[-2., -1.], [2., -1.], [2., 1.], [-2., 1.]];
        for _ in 0..2 {
            let mut map = WalkMap::default();
            map.add_barrier(&ring, 0.95);
            map.blocked = Some(Arc::new(|p| p[1] < -1.0));
            let (a, b) = ([-8., 0.], [8., 0.]);
            let path = map.route(&[a, [0., 0.], b]).unwrap();
            assert!(path.len() >= 4);
            assert!(path.iter().all(|p| p[1] >= 0.));
            assert!(path.windows(2).all(|p| map.clear(p[0], p[1])));
            let mut pos = a;
            for _ in 0..500 {
                let next = map.constrain(pos, b, 0.04);
                assert!(map.clear(pos, next) && length(sub(next, pos)) <= 0.040001);
                pos = next;
            }
            assert!(length(sub(pos, b)) < 1e-5);
            ring.reverse();
        }
    }

    #[test]
    fn daily_walk_never_shortcuts_through_a_second_hole_or_closed_corridor() {
        let mut map = WalkMap::default();
        for x in [-2., 2.] {
            map.add_barrier(
                &[[x - 1., -1.], [x + 1., -1.], [x + 1., 1.], [x - 1., 1.]],
                0.5,
            );
        }
        let points = [[-6., 0.], [6., 0.]];
        let route = map.route(&points).unwrap();
        assert!(route.windows(2).all(|p| map.clear(p[0], p[1])));
        map.blocked = Some(Arc::new(|p| p[1].abs() > 1.));
        assert!(map.route(&points).is_none());
        assert_eq!(map.constrain(points[0], points[1], 0.05), points[0]);
    }

    #[test]
    fn daily_walk_chooses_an_open_shop_with_a_clear_door() {
        use eo_data::places::{DoorAnchor, Place, PlaceIndex, PlaceKind};
        let kind = PlaceKind::Supermarket;
        let shops = [
            ([1., 0.], [6., 10.]),
            ([4., 0.], [6., 20.]),
            ([8., 0.], [8., 22.]),
        ]
        .into_iter()
        .enumerate()
        .map(|(i, (pos, open_hours))| Place {
            id: i as u32,
            building_id: format!("store-{i}"),
            name: String::new(),
            kind,
            door: DoorAnchor {
                pos,
                normal: [0., 1.],
            },
            centroid: pos,
            residential_units: 0,
            storeys: 1,
            open_hours,
        })
        .collect();
        let mut map = WalkMap::default();
        map.places = Some(Arc::new(PlaceIndex::from_places(shops)));
        map.add_barrier(&[[3., -1.], [5., -1.], [5., 1.], [3., 1.]], 0.3);
        assert_eq!(map.open_destination(kind, [0., 0.], 8.), Some(0));
        assert_eq!(map.open_destination(kind, [0., 0.], 12.), Some(2));
        assert_eq!(map.open_destination(kind, [0., 0.], 23.), None);
    }

    #[test]
    fn daily_walk_queries_actual_nearby_stops() {
        let mut map = WalkMap::default();
        let path = [[-8., 0.], [8., 0.]];
        for at in [[-2., 1.], [0., 2.], [32., 0.]] {
            map.add_stop(Stop {
                at,
                action: Action::Transit,
                hours: [0., 24.],
            });
        }
        map.add_barrier(&[[-0.5, 0.8], [0.5, 0.8], [0.5, 1.6], [-0.5, 1.6]], 0.1);
        let visits = map.visits(&path, &geom::cumulative(&path));
        assert_eq!(visits.len(), 1);
        assert_eq!(visits[0].arc, 6.);
    }
}
