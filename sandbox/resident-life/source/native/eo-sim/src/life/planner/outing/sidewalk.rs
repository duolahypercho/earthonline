//! Walking-only itineraries for GoalWalker. The network chooses the route,
//! then the delivered pavement must support every leg of the proposed walk.
use super::distance;
use crate::{
    Network,
    geom::{self, P2},
    navigation::WalkMap,
    routing::{FootTransition, FootwayPoint, find_footway_route, nearest_footway, offer_footway},
};
use std::{sync::Weak, task::Poll};

const MIN_LEG: f64 = 0.20;
const MAX_GOALS: usize = 16;
const MAX_DEVIATION: f64 = 0.05;

#[derive(Clone, Debug, PartialEq)]
pub struct Path {
    /// Ordered walking targets, excluding the supplied start.
    pub goals: Vec<P2>,
    /// Traversed network footways in route order.
    pub ways: Vec<u32>,
    /// Length of the actual target polyline, including any rejoin.
    pub meters: f64,
}

/// Project to the nearest routable footway, including its surveyed kerb trim.
/// The returned point is a graph anchor, not permission to cross to it.
pub fn anchor(net: &Network, door: P2, limit: f64) -> Option<P2> {
    project(net, door, limit, nearest_footway)
}

/// Custom towns may have no tile index. Bound even that fallback.
pub(super) fn local_anchor(net: &Network, door: P2, limit: f64) -> Option<P2> {
    if net.tiles.is_empty() && net.footways.len() >= 512 {
        return None;
    }
    project(net, door, limit, offer_footway)
}

fn project(
    net: &Network,
    door: P2,
    limit: f64,
    nearest: fn(&Network, P2, f64) -> Option<FootwayPoint>,
) -> Option<P2> {
    if !door.into_iter().all(f64::is_finite) || !limit.is_finite() || limit < 0. {
        return None;
    }
    let point = nearest(net, door, limit)?;
    (distance(door, point.pos) <= limit).then_some(point.pos)
}

// Remove only samples whose replacement chord stays close to every
// intervening vertex. Never truncate the tail to fit the goal budget.
fn targets(points: &[P2], limit: f64) -> Option<(Vec<P2>, Vec<[P2; 2]>)> {
    let mut meters = 0.;
    let mut shortcuts = Vec::new();
    let mut goals = Vec::new();
    let mut pending = vec![(0, points.len() - 1)];
    while let Some((first, last)) = pending.pop() {
        let chord = [points[first], points[last]];
        let bend = (first + 1..last)
            .map(|i| {
                (
                    i,
                    geom::dist_to_polyline(&chord, points[i][0], points[i][1]),
                )
            })
            .max_by(|a, b| a.1.total_cmp(&b.1));
        if let Some((i, deviation)) = bend
            && deviation > MAX_DEVIATION
        {
            if pending.len() + goals.len() + 2 > MAX_GOALS {
                return None;
            }
            pending.push((i, last));
            pending.push((first, i));
        } else {
            let length = distance(chord[0], chord[1]);
            meters += length;
            if length < MIN_LEG || meters > limit {
                return None;
            }
            if last > first + 1 {
                shortcuts.push(chord);
            }
            goals.push(chord[1]);
        }
    }
    // Only survey a chord twice when the geometry actually differs.
    // The walker's direct chord and the source contour must both be safe.
    let mut spans: Vec<_> = points.windows(2).map(|p| [p[0], p[1]]).collect();
    spans.extend(shortcuts);
    Some((goals, spans))
}

/// Both ends are projected sidewalk marks. A moving resident may rejoin
/// from within one metre, but the first leg always starts at their real feet.
pub fn route(net: &Network, start: P2, end: P2) -> Option<Path> {
    bounded(net, start, end, f64::INFINITY)
}

/// Check length and geometry before the expensive positive pavement scan.
pub(super) fn bounded(net: &Network, start: P2, end: P2, limit: f64) -> Option<Path> {
    let mut probe = Probe::prepare(net, start, end, limit, nearest_footway)?;
    loop {
        if let Poll::Ready(result) = probe.advance(net) {
            return result;
        }
    }
}

/// An owned route draft. No network borrow or surface tile crosses a tick.
/// The caller invalidates the job when the footway delivery changes.
pub(super) struct Probe {
    map: Weak<WalkMap>,
    path: Option<Path>,
    spans: Vec<[P2; 2]>,
    span: usize,
    part: usize,
    last: P2,
}

impl Probe {
    pub(super) fn new(net: &Network, start: P2, end: P2, limit: f64) -> Option<Self> {
        if (net.tiles.is_empty() && net.footways.len() >= 512) || !limit.is_finite() || limit < 0. {
            return None;
        }
        Self::prepare(net, start, end, limit, offer_footway)
    }

    fn prepare(
        net: &Network,
        start: P2,
        end: P2,
        limit: f64,
        nearest: fn(&Network, P2, f64) -> Option<FootwayPoint>,
    ) -> Option<Self> {
        let map = net.walk_map.as_ref()?;
        map.pavement.as_ref()?;
        map.sidewalk.as_ref()?;
        map.elevation.as_ref()?;
        let (path, spans) = geometry(net, start, end, limit, nearest)?;
        Some(Self {
            map: std::sync::Arc::downgrade(map),
            path: Some(path),
            spans,
            span: 0,
            part: 0,
            last: start,
        })
    }

    /// Check at most one 5 m interval, preserving the original subdivision
    /// and the exact endpoint shared by consecutive intervals.
    pub(super) fn advance(&mut self, net: &Network) -> Poll<Option<Path>> {
        let Some(map) = net
            .walk_map
            .as_ref()
            .filter(|map| self.path.is_some() && self.map.ptr_eq(&std::sync::Arc::downgrade(map)))
        else {
            self.path = None;
            return Poll::Ready(None);
        };
        let [from, to] = self.spans[self.span];
        let parts = (distance(from, to) / 5.).ceil().max(1.) as usize;
        self.part += 1;
        let next = if self.part == parts {
            to
        } else {
            let t = self.part as f64 / parts as f64;
            std::array::from_fn(|k| from[k] + t * (to[k] - from[k]))
        };
        if !map.entrance_link(self.last, next) {
            self.path = None;
            return Poll::Ready(None);
        }
        self.last = next;
        if self.part == parts {
            self.span += 1;
            self.part = 0;
            if self.span == self.spans.len() {
                return Poll::Ready(self.path.take());
            }
            self.last = self.spans[self.span][0];
        }
        Poll::Pending
    }
}

fn geometry(
    net: &Network,
    start: P2,
    end: P2,
    limit: f64,
    nearest: fn(&Network, P2, f64) -> Option<FootwayPoint>,
) -> Option<(Path, Vec<[P2; 2]>)> {
    if !start.into_iter().chain(end).all(f64::is_finite) || distance(start, end) > limit + 1e-8 {
        return None;
    }
    let a = nearest(net, start, 1.)?;
    let b = nearest(net, end, 0.001)?;
    let path = find_footway_route(net, a.footway, a.arc, b.footway, b.arc, 512)?;
    if path.steps.last()?.exit_end != 2 || path.steps.first()?.transition != FootTransition::Start {
        return None;
    }
    let mut points = vec![start];
    let mut ways = Vec::new();
    for (index, step) in path.steps.iter().enumerate() {
        let way = net.footways.get(step.footway as usize)?;
        if index > 0 {
            let prev = path.steps[index - 1];
            let prior = &net.footways[prev.footway as usize];
            if step.transition != FootTransition::Corner
                || prior.cross.get(prev.exit_end as usize)? == &step.footway
                || way.cross.get(step.enter_end as usize)? == &prev.footway
            {
                return None;
            }
        }
        let at = |arc| {
            let (x, z, ..) = geom::at_arc(&way.pts, &way.cum, arc);
            [x, z]
        };
        let enter = at(step.enter_arc);
        if index > 0 && distance(*points.last()?, enter) > 6. {
            return None;
        }
        points.push(enter);
        let lo = step.enter_arc.min(step.exit_arc);
        let hi = step.enter_arc.max(step.exit_arc);
        let first = way.cum.partition_point(|&s| s <= lo);
        let last = way.cum.partition_point(|&s| s < hi);
        let inside = way.pts.get(first..last.max(first))?.iter().copied();
        if step.dir > 0 {
            points.extend(inside);
        } else {
            points.extend(inside.rev());
        }
        points.push(at(step.exit_arc));
        ways.push(step.footway);
    }
    points.push(end);
    points.dedup_by(|a, b| distance(*a, *b) < 1e-8);
    if points.len() < 2 {
        return None;
    }
    *points.last_mut()? = end;
    let (goals, spans) = targets(&points, limit)?;
    let meters = std::iter::once(start)
        .chain(goals.iter().copied())
        .zip(&goals)
        .map(|(from, &to)| distance(from, to))
        .sum();
    Some((
        Path {
            goals,
            ways,
            meters,
        },
        spans,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::network::{FootEndBuild, FootwayBuild, NetworkBuild};
    use std::sync::Arc;

    fn way(points: Vec<P2>, keys: [&str; 2]) -> FootwayBuild {
        let end = FootEndBuild {
            kerb_trim: 0.,
            crossing_arc: 0.,
            no_crossing: true,
            zebra_only: true,
        };
        FootwayBuild {
            points,
            highway: "residential".into(),
            segment: keys[0].into(),
            road_side: 1,
            node_keys: Some(keys.map(str::to_owned)),
            normal: [0., 1.],
            cross_index: [None; 2],
            original_arc_start: None,
            ends: [end.clone(), end],
            tile: None,
        }
    }

    fn fixture(footways: Vec<FootwayBuild>) -> Network {
        let (mut net, _, _, _) = crate::cafe::tests::town_seed(9., 5);
        let mut map = WalkMap::default();
        map.elevation = Some(Arc::new(|_| 0.));
        map.pavement = Some(Arc::new(|_| true));
        map.sidewalk = Some(Arc::new(|_| true));
        map.blocked = Some(Arc::new(|_| false));
        net.walk_map = Some(Arc::new(map));
        net.add(NetworkBuild {
            footways,
            ..Default::default()
        });
        net
    }

    #[test]
    fn clipped_bends_and_corner_connectors_are_reversible() {
        let net = fixture(vec![
            way(vec![[0., 0.], [1., 0.], [4., 0.], [4., 4.]], ["a", "b"]),
            way(vec![[5., 4.], [5., 8.]], ["b", "c"]),
        ]);
        let a = [2., 0.];
        let b = [5., 7.];
        let path = route(&net, a, b).unwrap();
        assert_eq!(path.ways, [0, 1]);
        assert_eq!(path.goals, [[4., 0.], [4., 4.], [5., 4.], b]);
        assert_eq!(path.meters, 10.);
        let back = route(&net, b, a).unwrap();
        assert_eq!(back.ways, [1, 0]);
        assert_eq!(back.goals, [[5., 4.], [4., 4.], [4., 0.], a]);
        assert_eq!(back.meters, path.meters);
    }

    #[test]
    fn rejoining_counts_the_connector_and_never_moves_the_start() {
        let net = fixture(vec![way(vec![[0., 0.], [12., 0.]], ["a", "b"])]);
        assert_eq!(anchor(&net, [1., 0.7], 0.7), Some([1., 0.]));
        assert_eq!(anchor(&net, [1., 0.7], 0.69), None);
        let path = route(&net, [1., 0.7], [10., 0.]).unwrap();
        assert_eq!(path.goals, [[1., 0.], [10., 0.]]);
        assert!((path.meters - 9.7).abs() < 1e-8);
        assert!(route(&net, [1., 1.01], [10., 0.]).is_none());
        assert!(route(&net, [1., 0.], [10., 0.1]).is_none());
        assert!(route(&net, [1., 0.], [1.1, 0.]).is_none());
    }

    #[test]
    fn check_both_sides_of_a_small_bend_and_reject_overlength_before_scan() {
        let points = vec![[0., 0.], [5., 0.04], [10., 0.]];
        let mut net = fixture(vec![way(points.clone(), ["a", "b"])]);
        let mut map = WalkMap::default();
        map.elevation = Some(Arc::new(|_| 0.));
        map.pavement = Some(Arc::new(|_| true));
        map.sidewalk = Some(Arc::new(|_| panic!("overlength survey")));
        net.walk_map = Some(Arc::new(map));
        assert!(bounded(&net, points[0], points[2], 9.).is_none());
        let map = Arc::get_mut(net.walk_map.as_mut().unwrap()).unwrap();
        map.sidewalk = Some(Arc::new(|[x, z]| (x - 5.).abs() > 0.1 || z > 0.02));
        assert!(bounded(&net, points[0], points[2], 10.).is_none());
        let map = Arc::get_mut(net.walk_map.as_mut().unwrap()).unwrap();
        map.sidewalk = Some(Arc::new(|[x, z]| (x - 5.).abs() > 0.1 || z < 0.02));
        assert!(bounded(&net, points[0], points[2], 10.).is_none());
        let map = Arc::get_mut(net.walk_map.as_mut().unwrap()).unwrap();
        map.sidewalk = Some(Arc::new(|_| true));
        assert_eq!(
            bounded(&net, points[0], points[2], 10.).unwrap().goals,
            vec![points[2]]
        );
    }

    #[test]
    fn live_probe_checks_one_interval_per_tick_and_publishes_once() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        let mut net = fixture(vec![way(vec![[0., 0.], [12., 0.]], ["a", "b"])]);
        let start = [0., 0.];
        let end = [12., 0.];
        let expected = route(&net, start, end).unwrap();
        let count = Arc::new(AtomicUsize::new(0));
        let calls = count.clone();
        Arc::get_mut(net.walk_map.as_mut().unwrap())
            .unwrap()
            .sidewalk = Some(Arc::new(move |_| {
            calls.fetch_add(1, Ordering::Relaxed);
            true
        }));
        let mut probe = Probe::new(&net, start, end, 12.).unwrap();
        assert_eq!(count.load(Ordering::Relaxed), 0);
        for tick in 1..=3 {
            let result = probe.advance(&net);
            assert_eq!(count.load(Ordering::Relaxed), 81 * tick);
            if tick == 3 {
                assert_eq!(result, Poll::Ready(Some(expected.clone())));
            } else {
                assert_eq!(result, Poll::Pending);
            }
        }
        assert_eq!(probe.advance(&net), Poll::Ready(None));
    }

    #[test]
    fn a_changed_map_or_a_blocked_second_interval_invalidates_the_draft() {
        let mut net = fixture(vec![way(vec![[0., 0.], [10., 0.]], ["a", "b"])]);
        let start = [0., 0.];
        let end = [10., 0.];
        let mut probe = Probe::new(&net, start, end, 10.).unwrap();
        assert_eq!(probe.advance(&net), Poll::Pending);
        let mut replacement = WalkMap::default();
        replacement.elevation = Some(Arc::new(|_| 0.));
        replacement.pavement = Some(Arc::new(|_| true));
        replacement.sidewalk = Some(Arc::new(|[x, _]| !(5.01..5.11).contains(&x)));
        net.walk_map = Some(Arc::new(replacement));
        assert_eq!(probe.advance(&net), Poll::Ready(None));
        let mut probe = Probe::new(&net, start, end, 10.).unwrap();
        assert_eq!(probe.advance(&net), Poll::Pending);
        assert_eq!(probe.advance(&net), Poll::Ready(None));
        assert_eq!(probe.advance(&net), Poll::Ready(None));
    }

    #[test]
    fn only_small_unindexed_graphs_can_use_the_live_fallback() {
        let mut net = fixture(vec![way(vec![[0., 0.], [10., 0.]], ["a", "b"])]);
        net.tiles.clear();
        let start = [0., 0.];
        let end = [10., 0.];
        assert!(Probe::new(&net, start, end, 10.).is_some());
        assert_eq!(local_anchor(&net, end, 1.), Some(end));
        net.footways.resize(512, net.footways[0].clone());
        assert!(Probe::new(&net, start, end, 10.).is_none());
        assert_eq!(local_anchor(&net, end, 1.), None);
        assert!(route(&net, start, end).is_some());
    }

    #[test]
    fn a_missing_strip_or_height_break_blocks_a_long_leg() {
        let mut net = fixture(vec![way(vec![[0., 0.], [20., 0.]], ["a", "b"])]);
        let query = |net: &Network| route(net, [0., 0.], [20., 0.]);
        assert!(query(&net).is_some());
        let map = Arc::get_mut(net.walk_map.as_mut().unwrap()).unwrap();
        map.sidewalk = Some(Arc::new(|[x, _]| !(8.1..8.3).contains(&x)));
        assert!(query(&net).is_none());
        let map = Arc::get_mut(net.walk_map.as_mut().unwrap()).unwrap();
        map.sidewalk = Some(Arc::new(|_| true));
        map.elevation = Some(Arc::new(|[x, _]| if x < 10. { 0. } else { 0.13 }));
        assert!(query(&net).is_none());
    }

    #[test]
    fn a_crossing_is_not_an_ordinary_corner_even_with_pavement() {
        let mut a = way(vec![[0., 0.], [10., 0.]], ["a", "b"]);
        let mut b = way(vec![[0., 4.], [10., 4.]], ["c", "b"]);
        a.cross_index[1] = Some(1);
        b.cross_index[1] = Some(0);
        a.ends[1].no_crossing = false;
        b.ends[1].no_crossing = false;
        let net = fixture(vec![a, b, way(vec![[10., 0.], [15., 0.]], ["b", "d"])]);
        assert!(find_footway_route(&net, 0, 1., 1, 1., 512).is_some());
        assert!(route(&net, [1., 0.], [1., 4.]).is_none());
    }

    #[test]
    fn nearby_endpoint_can_belong_to_the_next_midpoint_tile() {
        let mut edge = way(vec![[148., 1.], [374., 1.]], ["near", "far"]);
        edge.tile = Some(crate::network::TileKey::of(261., 1.));
        let net = fixture(vec![edge]);
        let end = [153., 1.];
        assert!(
            net.tiles_near(end[0], end[1], 69.)
                .all(|t| t.footways.is_empty())
        );
        assert_eq!(local_anchor(&net, [153., 4.], 5.), Some(end));
        assert!(local_anchor(&net, [153., 7.], 5.).is_none());
        assert!(Probe::new(&net, [180., 1.], end, 80.).is_some());
    }

    #[test]
    fn removing_owner_clears_remote_end_and_recycled_id() {
        let mut net = fixture(vec![way(vec![[-325., 1.], [378., 1.]], ["a", "b"])]);
        assert_eq!(local_anchor(&net, [-319., 2.], 1.), Some([-319., 1.]));
        assert!(local_anchor(&net, [-15., 2.], 1.).is_some());
        let owner = net.footways[0].tile;
        net.remove_tile(owner);
        assert!(local_anchor(&net, [-319., 2.], 1.).is_none());
        net.add(NetworkBuild {
            footways: vec![way(vec![[608., 1.], [635., 1.]], ["c", "d"])],
            ..Default::default()
        });
        let mut stale = Vec::new();
        net.across_tile_footways([-319., 2.], 1., 64., |id| stale.push(id));
        assert!(stale.is_empty());
        assert_eq!(local_anchor(&net, [620., 2.], 1.), Some([620., 1.]));
    }

    #[test]
    fn too_many_bends_cannot_silently_drop_the_destination() {
        let points = (0..=17).map(|i| [f64::from(i), f64::from(i % 2)]).collect();
        let net = fixture(vec![way(points, ["a", "b"])]);
        assert!(route(&net, [0., 0.], [17., 1.]).is_none());
        assert!(route(&net, [0., 0.], [16., 0.]).is_some());
    }
}
