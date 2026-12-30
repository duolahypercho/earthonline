// SPDX-License-Identifier: Apache-2.0
//! Bounded sidewalk checks for an errand candidate. The graph selects the
//! route. This survey tests translated marks on the delivered walking surface.
use crate::{Network, geom::P2, navigation::WalkMap};
use std::{
    sync::{Arc, Weak},
    task::Poll,
};

const RADIUS: f64 = 0.36;
const SPACING: f64 = 0.08;
const STATIONS: usize = 24;

/// Translate the whole path by one of these vectors. The signed direction
/// comes from the footway, independent of the direction of travel.
pub(super) fn offsets(net: &Network, way: u32) -> Vec<[f64; 2]> {
    let Some(footway) = net
        .footways
        .get(way as usize)
        .filter(|f| f.alive && f.routable)
    else {
        return Vec::new();
    };
    let [x, z] = footway.normal;
    let length = x.hypot(z);
    if !length.is_finite() || length == 0. {
        return vec![[0., 0.]];
    }
    [0., 0.2, -0.2, 0.4, -0.4, 0.6, -0.6]
        .map(|d| [d * (x / length), d * (z / length)])
        .to_vec()
}

struct Surface<'a> {
    map: &'a WalkMap,
    floor: &'a dyn Fn(P2) -> f64,
    pavement: &'a dyn Fn(P2) -> bool,
    sidewalk: &'a dyn Fn(P2) -> bool,
    blocked: &'a dyn Fn(P2) -> bool,
}

impl<'a> Surface<'a> {
    fn new(map: &'a WalkMap) -> Option<Self> {
        Some(Self {
            map,
            floor: map.elevation.as_deref()?,
            pavement: map.pavement.as_deref()?,
            sidewalk: map.sidewalk.as_deref()?,
            blocked: map.blocked.as_deref()?,
        })
    }

    fn height(&self, p: P2) -> Option<f64> {
        if !p.into_iter().all(f64::is_finite)
            || !(self.sidewalk)(p)
            || !(self.pavement)(p)
            || (self.blocked)(p)
            || !self.map.clear(p, p)
        {
            return None;
        }
        let y = (self.floor)(p);
        y.is_finite().then_some(y)
    }

    // Point queries cover the center and eight perimeter positions. Sweep
    // each corresponding segment against the registered barrier geometry.
    fn clear(&self, a: [f64; 3], b: [f64; 3]) -> bool {
        const D: f64 = std::f64::consts::FRAC_1_SQRT_2;
        const PROBES: [P2; 9] = [
            [0., 0.],
            [1., 0.],
            [0., 1.],
            [-1., 0.],
            [0., -1.],
            [D, D],
            [D, -D],
            [-D, D],
            [-D, -D],
        ];
        (b[1] - a[1]).abs() <= 0.06
            && PROBES.into_iter().all(|[dx, dz]| {
                let from = [a[0] + RADIUS * dx, a[2] + RADIUS * dz];
                let to = [b[0] + RADIUS * dx, b[2] + RADIUS * dz];
                self.map.clear(from, to) && self.height(to).is_some()
            })
    }
}

struct Leg {
    from: P2,
    goal: P2,
    parts: usize,
}

/// Store only the original map identity and translated marks. Retain the
/// previous 3D point so no gap opens between successive batches.
pub(super) struct Sweep {
    map: Weak<WalkMap>,
    legs: Vec<Leg>,
    index: usize,
    sample: usize,
    previous: [f64; 3],
    failed: bool,
}

impl Sweep {
    pub(super) fn new(
        net: &Network,
        start: [f64; 2],
        goals: &[[f64; 2]],
        offset: [f64; 2],
    ) -> Option<Self> {
        let map = net.walk_map.as_ref()?;
        let surface = Surface::new(map)?;
        let translate = |p: P2| [p[0] + offset[0], p[1] + offset[1]];
        let start = translate(start);
        let previous = [start[0], surface.height(start)?, start[1]];
        if goals.is_empty() || !surface.clear(previous, previous) {
            return None;
        }
        let mut legs = Vec::with_capacity(goals.len());
        let mut from = start;
        for &point in goals {
            let goal = translate(point);
            let length = (goal[0] - from[0]).hypot(goal[1] - from[1]);
            let parts = (length / SPACING).ceil();
            if !parts.is_finite() || parts <= 0. || parts >= usize::MAX as f64 {
                return None;
            }
            legs.push(Leg {
                from,
                goal,
                parts: parts as usize,
            });
            from = goal;
        }
        Some(Self {
            map: Arc::downgrade(map),
            legs,
            index: 0,
            sample: 0,
            previous,
            failed: false,
        })
    }

    pub(super) fn advance(&mut self, net: &Network) -> Poll<bool> {
        if self.failed {
            return Poll::Ready(false);
        }
        let Some(map) = net
            .walk_map
            .as_ref()
            .filter(|m| self.map.as_ptr() == Arc::as_ptr(m))
        else {
            self.failed = true;
            return Poll::Ready(false);
        };
        let Some(surface) = Surface::new(map) else {
            self.failed = true;
            return Poll::Ready(false);
        };
        for _ in 0..STATIONS {
            let Some(leg) = self.legs.get(self.index) else {
                break;
            };
            self.sample += 1;
            let p = if self.sample == leg.parts {
                leg.goal
            } else {
                let t = self.sample as f64 / leg.parts as f64;
                std::array::from_fn(|j| leg.from[j] + (leg.goal[j] - leg.from[j]) * t)
            };
            let Some(y) = surface.height(p) else {
                self.failed = true;
                return Poll::Ready(false);
            };
            let next = [p[0], y, p[1]];
            if !surface.clear(self.previous, next) {
                self.failed = true;
                return Poll::Ready(false);
            }
            self.previous = next;
            if self.sample == leg.parts {
                self.index += 1;
                self.sample = 0;
            }
        }
        if self.index == self.legs.len() {
            Poll::Ready(true)
        } else {
            Poll::Pending
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn map() -> WalkMap {
        let mut map = WalkMap::default();
        map.elevation = Some(Arc::new(|_| 0.));
        map.pavement = Some(Arc::new(|_| true));
        map.sidewalk = Some(Arc::new(|_| true));
        map.blocked = Some(Arc::new(|_| false));
        map
    }

    fn network(map: WalkMap) -> Network {
        let (mut net, _, _, _) = crate::cafe::tests::town_seed(9., 5);
        net.walk_map = Some(Arc::new(map));
        net
    }

    #[test]
    fn offset_applies_to_start_bends_and_final_mark_across_batches() {
        let mut surface = map();
        surface.sidewalk = Some(Arc::new(|[_, z]| (z - 0.4).abs() <= 0.37));
        let net = network(surface);
        let goals = [[0.64, 0.], [3.84, 0.]];
        assert!(Sweep::new(&net, [0., 0.], &goals, [0., 0.]).is_none());
        let mut sweep = Sweep::new(&net, [0., 0.], &goals, [0., 0.4]).unwrap();
        assert_eq!(sweep.advance(&net), Poll::Pending);
        assert!((sweep.previous[0] - 1.92).abs() < 1e-12);
        assert_eq!(sweep.advance(&net), Poll::Ready(true));
        assert_eq!(sweep.previous, [3.84, 0., 0.4]);
    }

    #[test]
    fn a_perimeter_barrier_between_batches_cannot_be_skipped() {
        let mut surface = map();
        surface.add_barrier(
            &[[1.95, 0.34], [1.97, 0.34], [1.97, 0.38], [1.95, 0.38]],
            0.,
        );
        let net = network(surface);
        let mut sweep = Sweep::new(&net, [0., 0.], &[[3.84, 0.]], [0., 0.]).unwrap();
        assert_eq!(sweep.advance(&net), Poll::Pending);
        assert_eq!(sweep.advance(&net), Poll::Ready(false));
        assert_eq!(sweep.advance(&net), Poll::Ready(false));
    }

    #[test]
    fn a_replaced_map_invalidates_even_an_identical_survey() {
        let mut net = network(map());
        let original = Arc::clone(net.walk_map.as_ref().unwrap());
        let mut sweep = Sweep::new(&net, [0., 0.], &[[3.84, 0.]], [0., 0.]).unwrap();
        assert_eq!(sweep.advance(&net), Poll::Pending);
        net.walk_map = Some(Arc::new(map()));
        assert_eq!(sweep.advance(&net), Poll::Ready(false));
        net.walk_map = Some(original);
        assert_eq!(sweep.advance(&net), Poll::Ready(false));
    }

    #[test]
    fn invalid_geometry_and_missing_support_fail_closed() {
        let mut net = network(map());
        let start = [0., 0.];
        let goals = [[1., 0.]];
        assert!(Sweep::new(&net, start, &[], start).is_none());
        assert!(Sweep::new(&net, start, &[start], start).is_none());
        assert!(Sweep::new(&net, start, &[[f64::NAN, 0.]], start).is_none());
        assert!(Sweep::new(&net, start, &goals, [0., f64::INFINITY]).is_none());
        let mut surface = map();
        surface.sidewalk = None;
        net.walk_map = Some(Arc::new(surface));
        assert!(Sweep::new(&net, start, &goals, start).is_none());
        let mut surface = map();
        surface.elevation = Some(Arc::new(|[x, _]| if x >= 0.5 { 0.07 } else { 0. }));
        net.walk_map = Some(Arc::new(surface));
        let mut sweep = Sweep::new(&net, start, &goals, start).unwrap();
        assert_eq!(sweep.advance(&net), Poll::Ready(false));
        let mut surface = map();
        surface.blocked = Some(Arc::new(|[x, z]| x == 1. && z == 0.));
        net.walk_map = Some(Arc::new(surface));
        let mut sweep = Sweep::new(&net, start, &goals, start).unwrap();
        assert_eq!(sweep.advance(&net), Poll::Ready(false));
    }
}
