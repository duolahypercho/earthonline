//! Reuse identical route queries only on an explicitly stationary delivery.
//! Dynamic avoidance, queue occupancy and retry timing stay in LifeSim.
use super::*;
use crate::navigation::WalkMap;
use std::sync::{Arc, Mutex};

#[derive(Clone, Copy, PartialEq)]
struct Request {
    from: P2,
    cursor: Option<(FootwayId, f64)>,
    goal: P2,
}

#[derive(Default)]
struct History {
    requests: u64,
    repeated: u64,
    reused: u64,
    expanded: u64,
    last: HashMap<u32, (Request, Option<FootRoute>)>,
}

pub(crate) struct Snapshot {
    map: Arc<WalkMap>,
    reuse: bool,
    frontage: HashMap<[u64; 2], P2>,
    passages: std::collections::HashSet<[u64; 2]>,
    history: Mutex<History>,
}

impl Network {
    /// Start a new stationary batch after loading the network and surveying
    /// the last walk. The caller must keep all map callbacks, signal timing
    /// and directly edited graph fields fixed for the batch. Streaming and
    /// surface surveys drop this history. With reuse off, measure only.
    pub fn begin_stationary_walks(&mut self, reuse: bool) {
        self.walk_snapshot = self
            .walk_map
            .as_ref()
            .filter(|_| self.surveyed_kerbs.is_some())
            .map(|map| Snapshot {
                map: Arc::clone(map),
                reuse,
                frontage: HashMap::new(),
                passages: Default::default(),
                history: Mutex::default(),
            });
    }

    /// Register the exact portals in this stationary survey before walking.
    /// Never remap a goal to the door of a neighbouring building.
    pub fn survey_frontages(&mut self, doors: impl IntoIterator<Item = (P2, P2)>) {
        if let Some(s) = &mut self.walk_snapshot {
            s.passages.clear();
            s.frontage = doors
                .into_iter()
                .filter_map(|(door, n)| {
                    let len = n[0].hypot(n[1]);
                    (len.is_finite() && len > 1e-6 && door.iter().all(|x| x.is_finite()))
                        .then(|| (door.map(f64::to_bits), n.map(|x| x / len)))
                })
                .collect();
            s.history = Mutex::default();
        }
    }

    /// Enable a right-hand passage only on an installed, surveyed walk.
    /// The strips span the body and turn onto the landing at the door.
    pub fn survey_side_entry(&mut self, goal: P2, run: f64) -> bool {
        let Some(s) = &mut self.walk_snapshot else {
            return false;
        };
        let key = goal.map(f64::to_bits);
        let Some(&n) = s.frontage.get(&key) else {
            return false;
        };
        s.history = Mutex::default();
        s.passages.remove(&key);
        let at = |d: f64, t: f64| [goal[0] + n[0] * d + n[1] * t, goal[1] + n[1] * d - n[0] * t];
        if !(2.0..=6.).contains(&run)
            || ![0.16, 0.34, 0.52, 0.70, 0.88, 1.06, 1.24]
                .into_iter()
                .all(|d| s.map.entrance_link(at(d, 0.), at(d, run)))
            || ![-0.4, 0., 0.4]
                .into_iter()
                .all(|t| s.map.entrance_link(at(0.70, t), at(0.02, t)))
        {
            return false;
        }
        s.passages.insert(key)
    }

    pub(crate) fn side_entry(&self, goal: P2) -> bool {
        self.walk_snapshot.as_ref().is_some_and(|s| {
            !s.passages.is_empty()
                && self
                    .walk_map
                    .as_ref()
                    .is_some_and(|map| Arc::ptr_eq(&s.map, map))
                && s.passages.contains(&goal.map(f64::to_bits))
        })
    }

    pub fn end_stationary_walks(&mut self) {
        // Dissociate old weak tokens before reusing a removed footway ID.
        // No allocation when no route observation is outstanding.
        let _ = Arc::make_mut(&mut self.walk_delivery);
        self.walk_snapshot = None;
    }

    /// Requests, identical consecutive requests, avoided searches, expanded nodes.
    pub fn stationary_walk_counts(&self) -> [u64; 4] {
        let Some(s) = &self.walk_snapshot else {
            return [0; 4];
        };
        let h = s.history.lock().unwrap();
        [h.requests, h.repeated, h.reused, h.expanded]
    }

    pub(super) fn count_expanded(&self, n: usize) {
        if let Some(s) = &self.walk_snapshot {
            s.history.lock().unwrap().expanded += n as u64;
        }
    }

    pub(crate) fn resident_search(
        &self,
        id: u32,
        from: P2,
        cursor: Option<(FootwayId, f64)>,
        goal: P2,
    ) -> Option<FootRoute> {
        let solve = || match cursor {
            Some((way, arc)) => continue_resident_route(self, way, arc, goal, 512),
            None => resident_footway_route(self, from, goal, 512),
        };
        let Some(s) = self.walk_snapshot.as_ref().filter(|s| {
            self.walk_map
                .as_ref()
                .is_some_and(|map| Arc::ptr_eq(map, &s.map))
        }) else {
            return solve();
        };
        let request = Request { from, cursor, goal };
        {
            let mut h = s.history.lock().unwrap();
            h.requests += 1;
            if h.last.get(&id).is_some_and(|(prior, _)| *prior == request) {
                h.repeated += 1;
                if s.reuse {
                    h.reused += 1;
                    return h.last[&id].1.clone();
                }
            }
        }
        // Drop the lock during pathfinding. Each resident retains only
        // the most recent raw result, including an unreachable destination.
        let result = solve().and_then(|route| match s.frontage.get(&goal.map(f64::to_bits)) {
            Some(&normal) => self.guard_frontage(&s.map, route, goal, normal),
            None => Some(route),
        });
        let mut h = s.history.lock().unwrap();
        if h.last.len() >= 4096 && !h.last.contains_key(&id) {
            h.last.clear();
        }
        h.last.insert(id, (request, result.clone()));
        result
    }

    /// A line drawn along a facade can be supported to the millimetre
    /// and still leave no space for a body to turn in front of the door.
    /// In that case brake on the same surveyed way, retaining daily intent.
    fn guard_frontage(
        &self,
        map: &WalkMap,
        mut route: FootRoute,
        goal: P2,
        n: P2,
    ) -> Option<FootRoute> {
        let last = route.steps.last_mut()?;
        if last.exit_end != 2 {
            return Some(route);
        }
        let f = self.footways.get(last.footway as usize)?;
        let at = |arc| {
            let (x, z, ..) = geom::at_arc(&f.pts, &f.cum, arc);
            [x, z]
        };
        let [x, z] = at(last.exit_arc);
        let depth = (x - goal[0]) * n[0] + (z - goal[1]) * n[1];
        let tangent = (x - goal[0]) * n[1] - (z - goal[1]) * n[0];
        if self.side_entry(goal) {
            // Join the passage at its center, never on the original
            // nearest-point line which can skim the facade itself.
            let (_, _, dx, dz, _) = geom::at_arc(&f.pts, &f.cum, last.exit_arc);
            let dot = dx * n[0] + dz * n[1];
            if dot.abs() < 0.8 || tangent < 0. {
                return None;
            }
            let arc = last.exit_arc + (0.70 - depth) / dot;
            let (lo, hi) = surveyed_range(self, last.footway);
            if !(lo..=hi).contains(&arc) || !self.walk_span_open(last.footway, last.enter_arc, arc)
            {
                return None;
            }
            let start = at(arc);
            let pivot = [goal[0] + 0.70 * n[0], goal[1] + 0.70 * n[1]];
            if (start[0] - goal[0]).hypot(start[1] - goal[1]) > 5.98
                || ![-0.52, 0., 0.52].into_iter().all(|d| {
                    let shift = |a: P2| [a[0] + d * n[0], a[1] + d * n[1]];
                    map.entrance_link(shift(start), shift(pivot))
                })
            {
                return None;
            }
            route.total_length_m +=
                (arc - last.enter_arc).abs() - (last.exit_arc - last.enter_arc).abs();
            last.exit_arc = arc;
            last.dir = if arc >= last.enter_arc { 1 } else { -1 };
            return Some(route);
        }
        const BODY: f64 = 0.36;
        if tangent.abs() < 2. * BODY
            || depth.abs() >= BODY
            || map.exterior_threshold(goal, n).is_some()
        {
            return Some(route);
        }
        // Keep the entire final braking interval clear. The controller
        // comes to rest 35 cm before a partial endpoint in either direction.
        let (lo, hi) = surveyed_range(self, last.footway);
        let (_, _, dx, dz, _) = geom::at_arc(&f.pts, &f.cum, last.exit_arc);
        let dot = dx * n[0] + dz * n[1];
        if dot.abs() < 0.8 {
            return None;
        }
        let exit = last.exit_arc + (0.78 - depth) / dot;
        let dir = f64::from(last.dir);
        let travel = (exit - last.enter_arc) * dir;
        if !(lo..=hi).contains(&exit)
            || travel <= 0.35
            || !self.walk_span_open(last.footway, last.enter_arc, exit)
        {
            return None;
        }
        let Some(walk) = map.sidewalk.as_ref() else {
            return None;
        };
        // Preserve the walking lane as well as the building setback.
        // Stay on the sidewalk opposite the facade, never on the kerb.
        let side = if f.road_side < 0 { -1. } else { 1. };
        let len = f.normal[0].hypot(f.normal[1]);
        if !len.is_finite() || len < 1e-6 {
            return None;
        }
        let offset = f.normal.map(|x| -FRONTAGE_OFFSET * side * x / len);
        let supported = |shift: P2| {
            (0..=7).all(|i| {
                let center = at(exit - dir * 0.05 * f64::from(i));
                let base = [center[0] + shift[0], center[1] + shift[1]];
                map.entrance_link(center, base)
                    && (0..16).all(|j| {
                        let (s, c) = (std::f64::consts::TAU * f64::from(j) / 16.).sin_cos();
                        let p = [base[0] + BODY * c, base[1] + BODY * s];
                        walk(p) && map.street_support(p) && map.entrance_link(base, p)
                    })
            })
        };
        // A narrow sidewalk can still support a wait. Do not cancel a
        // worker's entire commute because there is no room to step aside.
        last.exit_end = if supported(offset) {
            FRONTAGE_WAIT
        } else if supported([0., 0.]) {
            PARTIAL_STOP
        } else {
            return None;
        };
        route.total_length_m += travel - (last.exit_arc - last.enter_arc).abs();
        last.exit_arc = exit;
        Some(route)
    }

    fn surveyed_frontage(&self, goal: P2) -> Option<(&WalkMap, P2)> {
        let s = self.walk_snapshot.as_ref()?;
        let map = self.walk_map.as_ref()?;
        Arc::ptr_eq(map, &s.map).then_some(())?;
        Some((map, *s.frontage.get(&goal.map(f64::to_bits))?))
    }

    /// Give a projecting facade room before the shoulder reaches it.
    /// The street controller still owns speed, avoidance and collision.
    pub(crate) fn clear_facade(&self, goal: P2, center: P2, ahead: P2, wall: P2) -> Option<P2> {
        let (map, _) = self.surveyed_frontage(goal)?;
        let blocked = map.blocked.as_ref()?;
        let at = |t: f64, d: f64| {
            std::array::from_fn(|i| center[i] + t * (ahead[i] - center[i]) + d * wall[i])
        };
        if !(0..=10).any(|j| blocked(at(f64::from(j) * 0.1, 0.42))) {
            return None;
        }
        for shift in [-0.28, -0.42, -0.56] {
            if [-0.36, 0., 0.36]
                .into_iter()
                .all(|d| map.entrance_link(at(0., shift + d), at(1., shift + d)))
            {
                return Some(at(1., shift));
            }
        }
        None
    }

    /// On a shallow approach, aim just outside the threshold before
    /// walking the last part head on. Require both halves to be open.
    pub(crate) fn face_portal(&self, goal: P2, cur: P2, d: f64) -> Option<P2> {
        let (map, n) = self.surveyed_frontage(goal)?;
        let depth = (cur[0] - goal[0]) * n[0] + (cur[1] - goal[1]) * n[1];
        if self.side_entry(goal) {
            let along = (cur[0] - goal[0]) * n[1] - (cur[1] - goal[1]) * n[0];
            if along > 0.12 {
                let out = 0.70 - 0.85 * (0.50 - along).max(0.);
                return Some([goal[0] + out * n[0], goal[1] + out * n[1]]);
            }
            return None;
        }
        if d <= 0.55 || depth <= 0. || depth >= 0.72 * d {
            return None;
        }
        let at = |k: f64| [goal[0] + k * n[0], goal[1] + k * n[1]];
        let aim = at(0.55);
        (map.entrance_link(cur, aim) && map.entrance_link(aim, at(0.02))).then_some(aim)
    }
}
