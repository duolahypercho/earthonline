//! Directed, surveyed walking graph in absolute world metres. Proximity
//! never creates an edge. Each supplied arc must already have a clear body
//! sweep, including any corners beside a diagonal.
use anyhow::{Result, ensure};
use std::{
    cmp::Ordering,
    collections::{BinaryHeap, HashMap},
    sync::Arc,
};

pub type Point = [f64; 3];
const MAX_EDGE: f64 = 1.5;
const MAX_RISE: f64 = 0.32;
const GRID: f64 = 1.5;

fn meters(a: Point, b: Point) -> f64 {
    (a[0] - b[0]).hypot(a[1] - b[1]).hypot(a[2] - b[2])
}

fn cell(p: Point) -> [i64; 3] {
    p.map(|v| (v / GRID).floor() as i64)
}

#[derive(Clone, Debug)]
struct Edge {
    to: u32,
    length: f64,
}

#[derive(Debug)]
pub struct Mesh {
    points: Vec<Point>,
    zones: Vec<u32>,
    offsets: Vec<usize>,
    edges: Vec<Edge>,
    cells: HashMap<[i64; 3], Vec<u32>>,
    identity: Arc<()>,
}

impl Mesh {
    pub fn new(points: Vec<Point>, zones: Vec<u32>, mut arcs: Vec<[u32; 2]>) -> Result<Self> {
        ensure!(
            !points.is_empty() && points.len() == zones.len() && points.len() <= u32::MAX as usize,
            "invalid point or zone count"
        );
        ensure!(
            points
                .iter()
                .flatten()
                .all(|v| v.is_finite() && v.abs() < 1e12),
            "invalid surveyed point"
        );
        ensure!(
            zones.iter().all(|&zone| zone != u32::MAX),
            "missing surveyed zone"
        );
        arcs.sort_unstable();
        ensure!(
            !arcs.windows(2).any(|w| w[0] == w[1]),
            "duplicate directed arc"
        );
        let mut offsets = vec![0; points.len() + 1];
        let mut edges = Vec::with_capacity(arcs.len());
        for [from, to] in arcs {
            ensure!(
                (from as usize) < points.len() && (to as usize) < points.len(),
                "arc references an absent vertex"
            );
            let (a, b) = (points[from as usize], points[to as usize]);
            let length = meters(a, b);
            ensure!(
                (a[0] - b[0]).hypot(a[2] - b[2]) > 1e-6
                    && length <= MAX_EDGE
                    && (a[1] - b[1]).abs() <= MAX_RISE,
                "invalid surveyed arc {from} -> {to}"
            );
            edges.push(Edge { to, length });
            offsets[from as usize + 1] += 1;
        }
        for i in 1..offsets.len() {
            offsets[i] += offsets[i - 1];
        }
        let mut cells = HashMap::<_, Vec<u32>>::new();
        for (id, &p) in points.iter().enumerate() {
            cells.entry(cell(p)).or_default().push(id as u32);
        }
        Ok(Self {
            points,
            zones,
            offsets,
            edges,
            cells,
            identity: Arc::new(()),
        })
    }

    pub fn len(&self) -> usize {
        self.points.len()
    }
    pub fn is_empty(&self) -> bool {
        self.points.is_empty()
    }
    pub fn point(&self, id: u32) -> Point {
        self.points[id as usize]
    }
    pub fn zone(&self, id: u32) -> u32 {
        self.zones[id as usize]
    }
    pub(super) fn has_exit(&self, id: u32) -> bool {
        !self.outgoing(id).is_empty()
    }

    /// Append one surveyed exterior point. Existing IDs and directed edges
    /// retain their order. Copy the sorted edge ranges once, without sorting
    /// the entire district or rebuilding its spatial index.
    fn exterior_edges(&self, feet: Point, links: &[u32]) -> Result<(Vec<usize>, Vec<Edge>)> {
        let id = u32::try_from(self.len())?;
        ensure!(
            id < u32::MAX
                && !links.is_empty()
                && feet.into_iter().all(|v| v.is_finite() && v.abs() < 1e12)
                && links.windows(2).all(|pair| pair[0] < pair[1]),
            "invalid exterior attachment"
        );
        let mut incoming = Vec::with_capacity(links.len());
        for &to in links {
            ensure!(
                to < id && self.zone(to) == 0,
                "unknown or private exterior link"
            );
            let p = self.point(to);
            let length = meters(feet, p);
            ensure!(
                (feet[0] - p[0]).hypot(feet[2] - p[2]) > 1e-6
                    && length <= MAX_EDGE
                    && (feet[1] - p[1]).abs() <= MAX_RISE,
                "invalid exterior arc"
            );
            incoming.push(Edge { to, length });
        }
        let mut offsets = Vec::with_capacity(self.len() + 2);
        let mut edges = Vec::with_capacity(self.edges.len() + links.len() * 2);
        let mut next = 0;
        for from in 0..id {
            offsets.push(edges.len());
            edges.extend_from_slice(self.outgoing(from));
            if let Some(e) = incoming.get(next)
                && e.to == from
            {
                edges.push(Edge {
                    to: id,
                    length: e.length,
                });
                next += 1;
            }
        }
        offsets.push(edges.len());
        edges.extend(incoming);
        offsets.push(edges.len());
        Ok((offsets, edges))
    }

    pub(super) fn append_exterior(&mut self, feet: Point, links: &[u32]) -> Result<u32> {
        let (offsets, edges) = self.exterior_edges(feet, links)?;
        let id = self.len() as u32;
        self.points.push(feet);
        self.zones.push(0);
        self.cells.entry(cell(feet)).or_default().push(id);
        self.edges = edges;
        self.offsets = offsets;
        self.identity = Arc::new(());
        Ok(id)
    }

    pub(super) fn with_exterior(&self, feet: Point, links: &[u32]) -> Result<Self> {
        let (offsets, edges) = if links.is_empty() {
            (self.offsets.clone(), self.edges.clone())
        } else {
            self.exterior_edges(feet, links)?
        };
        let mut result = Self {
            points: self.points.clone(),
            zones: self.zones.clone(),
            offsets,
            edges,
            cells: self.cells.clone(),
            identity: Arc::new(()),
        };
        if !links.is_empty() {
            let id = self.len() as u32;
            result.points.push(feet);
            result.zones.push(0);
            result.cells.entry(cell(feet)).or_default().push(id);
        }
        Ok(result)
    }

    /// Use the nearest admitted vertex in full XYZ, with ID as a stable
    /// tie-break. An empty search volume never falls back to a farther floor.
    pub fn nearest(&self, target: Point, max_m: f64, allow: impl Fn(u32) -> bool) -> Option<u32> {
        if !target.iter().all(|v| v.is_finite()) || !max_m.is_finite() || max_m < 0. {
            return None;
        }
        let mut best = None;
        let mut test = |id: u32| {
            let d = meters(target, self.point(id));
            if d <= max_m && best.is_none_or(|prior| (d, id) < prior) && allow(id) {
                best = Some((d, id));
            }
        };
        // Large requested volumes cannot cause an unbounded empty-cell scan.
        if max_m > 4. * GRID {
            for id in 0..self.len() {
                test(id as u32);
            }
        } else {
            let lo = cell(target.map(|v| v - max_m));
            let hi = cell(target.map(|v| v + max_m));
            for x in lo[0]..=hi[0] {
                for y in lo[1]..=hi[1] {
                    for z in lo[2]..=hi[2] {
                        if let Some(ids) = self.cells.get(&[x, y, z]) {
                            for &id in ids {
                                test(id);
                            }
                        }
                    }
                }
            }
        }
        best.map(|(_, id)| id)
    }

    fn outgoing(&self, id: u32) -> &[Edge] {
        &self.edges[self.offsets[id as usize]..self.offsets[id as usize + 1]]
    }

    fn edge(&self, a: u32, b: u32) -> Option<&Edge> {
        if a as usize >= self.len() {
            return None;
        }
        let edges = self.outgoing(a);
        edges
            .binary_search_by_key(&b, |edge| edge.to)
            .ok()
            .map(|i| &edges[i])
    }

    /// Only an actual directed route has a length. A stationary route has
    /// one valid vertex and length zero.
    pub fn length(&self, path: &[u32]) -> Option<f64> {
        if *path.first()? as usize >= self.len() {
            return None;
        }
        path.windows(2)
            .try_fold(0., |sum, w| Some(sum + self.edge(w[0], w[1])?.length))
    }

    /// Recheck a delivered route if permissions can change between polls.
    pub fn path_allowed(&self, path: &[u32], allow: impl Fn(u32, u32) -> bool) -> bool {
        let Some(&start) = path.first() else {
            return false;
        };
        (start as usize) < self.len()
            && allow(start, start)
            && path
                .windows(2)
                .all(|w| self.edge(w[0], w[1]).is_some() && allow(w[0], w[1]) && allow(w[1], w[1]))
    }

    pub fn begin(&self, from: u32, to: u32) -> Result<Search> {
        ensure!(
            (from as usize) < self.len() && (to as usize) < self.len(),
            "absent search endpoint"
        );
        let mut search = Search {
            identity: self.identity.clone(),
            from,
            to,
            epoch: 0,
            labels: HashMap::new(),
            queue: BinaryHeap::new(),
            cursor: None,
            route: None,
            reverse_at: None,
            done: false,
        };
        search.restart(self);
        Ok(search)
    }
}

#[derive(Debug, PartialEq, Eq)]
pub enum Progress {
    Pending,
    NoPath,
    Found(Vec<u32>),
}

#[derive(Clone, Copy, Debug)]
struct Candidate {
    id: u32,
    epoch: u64,
    cost: f64,
    score: f64,
}

impl Ord for Candidate {
    fn cmp(&self, other: &Self) -> Ordering {
        other
            .score
            .total_cmp(&self.score)
            .then_with(|| other.id.cmp(&self.id))
            .then_with(|| other.cost.total_cmp(&self.cost))
            .then_with(|| self.epoch.cmp(&other.epoch))
    }
}

impl PartialOrd for Candidate {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl PartialEq for Candidate {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}
impl Eq for Candidate {}

#[derive(Debug)]
struct Label {
    epoch: u64,
    cost: f64,
    parent: u32,
}

#[derive(Debug)]
pub struct Search {
    identity: Arc<()>,
    from: u32,
    to: u32,
    epoch: u64,
    labels: HashMap<u32, Label>,
    queue: BinaryHeap<Candidate>,
    cursor: Option<(Candidate, usize)>,
    route: Option<Vec<u32>>,
    reverse_at: Option<usize>,
    done: bool,
}

impl Search {
    fn restart(&mut self, mesh: &Mesh) {
        // Old queue entries are ignored one at a time, so invalidation
        // doesn't force an unbudgeted scan of a whole district.
        self.epoch += 1;
        self.cursor = None;
        self.route = None;
        self.reverse_at = None;
        self.labels.insert(
            self.from,
            Label {
                epoch: self.epoch,
                cost: 0.,
                parent: self.from,
            },
        );
        self.queue.push(Candidate {
            id: self.from,
            epoch: self.epoch,
            cost: 0.,
            score: meters(mesh.point(self.from), mesh.point(self.to)),
        });
    }

    /// One budget unit visits one heap item, one outgoing arc or one route
    /// predecessor or one pair of route entries. The callback receives
    /// (v,v) for vertex permission and
    /// (a,b) for a directed sweep. When access changes during a search the
    /// candidate is checked again. Callers with changing policy should also
    /// check each leg against live access before committing movement.
    pub fn advance(
        &mut self,
        mesh: &Mesh,
        budget: usize,
        allow: impl Fn(u32, u32) -> bool,
    ) -> Progress {
        if self.done || !Arc::ptr_eq(&self.identity, &mesh.identity) {
            self.done = true;
            return Progress::NoPath;
        }
        for _ in 0..budget {
            if let Some(route) = &mut self.route {
                if let Some(i) = self.reverse_at {
                    let last = route.len() - 1 - i;
                    if i < last {
                        route.swap(i, last);
                        self.reverse_at = Some(i + 1);
                        continue;
                    }
                    self.done = true;
                    return Progress::Found(self.route.take().unwrap());
                }
                let id = *route.last().unwrap();
                let parent = self.labels[&id].parent;
                if !allow(id, id) || (id != self.from && !allow(parent, id)) {
                    self.restart(mesh);
                } else if id == self.from {
                    self.reverse_at = Some(0);
                } else {
                    route.push(parent);
                }
                continue;
            }
            if let Some((node, index)) = self.cursor.take() {
                let edges = mesh.outgoing(node.id);
                let edge = &edges[index];
                if index + 1 < edges.len() {
                    self.cursor = Some((node, index + 1));
                }
                let cost = node.cost + edge.length;
                if self
                    .labels
                    .get(&edge.to)
                    .is_some_and(|l| l.epoch == self.epoch && l.cost <= cost)
                    || !allow(node.id, node.id)
                    || !allow(edge.to, edge.to)
                    || !allow(node.id, edge.to)
                {
                    continue;
                }
                self.labels.insert(
                    edge.to,
                    Label {
                        epoch: self.epoch,
                        cost,
                        parent: node.id,
                    },
                );
                self.queue.push(Candidate {
                    id: edge.to,
                    epoch: self.epoch,
                    cost,
                    score: cost + meters(mesh.point(edge.to), mesh.point(self.to)),
                });
                continue;
            }
            let Some(node) = self.queue.pop() else {
                self.done = true;
                return Progress::NoPath;
            };
            if node.epoch != self.epoch
                || self.labels[&node.id].cost != node.cost
                || !allow(node.id, node.id)
            {
                continue;
            }
            if node.id == self.to {
                self.route = Some(vec![node.id]);
            } else if !mesh.outgoing(node.id).is_empty() {
                self.cursor = Some((node, 0));
            }
        }
        Progress::Pending
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::Cell;

    fn route(
        mesh: &Mesh,
        from: u32,
        to: u32,
        budget: usize,
        allow: impl Fn(u32, u32) -> bool,
    ) -> Progress {
        let mut search = mesh.begin(from, to).unwrap();
        for _ in 0..1000 {
            match search.advance(mesh, budget, &allow) {
                Progress::Pending => (),
                result => return result,
            }
        }
        panic!("search did not finish");
    }

    #[test]
    fn same_xz_on_two_floors_needs_an_explicit_directed_stair() {
        let vertical = vec![[0., 0., 0.], [0., 0.3, 0.]];
        assert!(Mesh::new(vertical, vec![0, 1], vec![[0, 1]]).is_err());
        let points = vec![[0., 0., 0.], [0.4, 0.3, 0.], [0.8, 0.6, 0.], [0., 3., 0.]];
        let mesh = Mesh::new(points, vec![0, 1, 1, 2], vec![[1, 2], [0, 1]]).unwrap();
        assert_eq!(mesh.nearest([0., 3., 0.], 0.01, |_| true), Some(3));
        assert_eq!(
            mesh.nearest([0., 3., 0.], 0.5, |id| mesh.zone(id) == 1),
            None
        );
        assert_eq!(mesh.nearest([0., 0.15, 0.], 0.2, |_| true), Some(0));
        assert_eq!(mesh.nearest([0.2, 0.15, 0.], 0.26, |id| id != 0), Some(1));
        assert_eq!(
            route(&mesh, 0, 2, 1, |_, _| true),
            Progress::Found(vec![0, 1, 2])
        );
        assert_eq!(route(&mesh, 2, 0, 1, |_, _| true), Progress::NoPath);
        assert_eq!(route(&mesh, 0, 3, 1, |_, _| true), Progress::NoPath);
        assert_eq!(route(&mesh, 1, 1, 1, |_, _| true), Progress::Found(vec![1]));
        assert_eq!(route(&mesh, 1, 1, 1, |_, _| false), Progress::NoPath);
        assert_eq!(mesh.length(&[0, 1, 2]), Some(1.0));
        assert_eq!(mesh.length(&[0, 2]), None);
        assert_eq!(mesh.length(&[3, 4]), None);
    }

    #[test]
    fn three_dimensional_distance_beats_a_shorter_plan_view_and_ties_are_stable() {
        let points = vec![
            [0., 0., 0.],
            [0.5, 0.32, 0.],
            [0.5, 0., 0.2],
            [0.5, 0., -0.2],
            [1., 0., 0.],
        ];
        let arcs = vec![[0, 1], [1, 4], [0, 3], [3, 4], [0, 2], [2, 4]];
        for ordered in [arcs.clone(), arcs.into_iter().rev().collect()] {
            let mesh = Mesh::new(points.clone(), vec![0; 5], ordered).unwrap();
            for budget in [1, 2, 25] {
                assert_eq!(
                    route(&mesh, 0, 4, budget, |_, _| true),
                    Progress::Found(vec![0, 2, 4])
                );
                assert_eq!(
                    route(&mesh, 0, 4, budget, |a, b| a != 2 && b != 2),
                    Progress::Found(vec![0, 3, 4])
                );
            }
            assert!(mesh.length(&[0, 1, 4]) > mesh.length(&[0, 2, 4]));
        }
    }

    #[test]
    fn a_blocked_diagonal_has_no_inferred_shortcut_and_live_denial_replans() {
        let mesh = Mesh::new(
            vec![[0., 0., 0.], [1., 0., 0.], [0., 0., 1.], [1., 0., 1.]],
            vec![0, 0, 0, 1],
            vec![[0, 1], [1, 3], [0, 2], [2, 3], [0, 3]],
        )
        .unwrap();
        let clear = |a, b| (a, b) != (0, 3);
        assert_eq!(route(&mesh, 0, 3, 4, clear), Progress::Found(vec![0, 1, 3]));
        let mut search = mesh.begin(0, 3).unwrap();
        assert_eq!(search.advance(&mesh, 5, |_, _| true), Progress::Pending);
        assert_eq!(
            search.advance(&mesh, 50, clear),
            Progress::Found(vec![0, 1, 3])
        );
        assert!(!mesh.path_allowed(&[0, 3], clear));
        assert!(!mesh.path_allowed(&[0, 1, 3], |a, b| a != 1 || b != 1));
        assert_eq!(
            route(&mesh, 0, 3, 1, |_, b| mesh.zone(b) == 0),
            Progress::NoPath
        );
    }

    #[test]
    fn a_hub_does_not_consume_an_entire_adjacency_list_in_one_poll() {
        let mut points = vec![[0., 0., 0.]];
        points.extend((1..100).map(|i| [i as f64 / 100., 0., 0.]));
        let mesh = Mesh::new(points, vec![0; 100], (1..100).map(|i| [0, i]).collect()).unwrap();
        let mut search = mesh.begin(0, 99).unwrap();
        let calls = Cell::new(0);
        let allow = |_: u32, _: u32| {
            calls.set(calls.get() + 1);
            true
        };
        assert_eq!(search.advance(&mesh, 0, allow), Progress::Pending);
        assert_eq!(calls.get(), 0);
        assert_eq!(search.advance(&mesh, 3, allow), Progress::Pending);
        assert!(calls.get() <= 7);
        assert_eq!(
            search.advance(&mesh, 500, allow),
            Progress::Found(vec![0, 99])
        );
        let mut stale = mesh.begin(0, 99).unwrap();
        let replacement = Mesh::new(vec![[0.; 3]], vec![0], vec![]).unwrap();
        assert_eq!(stale.advance(&replacement, 1, allow), Progress::NoPath);
    }

    #[test]
    fn malformed_surveys_do_not_produce_a_partial_graph() {
        let points = vec![[0.; 3], [1., 0., 0.]];
        for arcs in [vec![[0, 0]], vec![[1, 2]], vec![[0, 1], [0, 1]]] {
            assert!(Mesh::new(points.clone(), vec![0, 0], arcs).is_err());
        }
        for end in [
            [0., 0.321, 0.],
            [1.501, 0., 0.],
            [0., f64::NAN, 0.],
            [0., 0., 0.],
        ] {
            assert!(Mesh::new(vec![[0.; 3], end], vec![0, 1], vec![[0, 1]]).is_err());
        }
        assert!(Mesh::new(points.clone(), vec![0], vec![]).is_err());
        let mesh = Mesh::new(points, vec![0, 1], vec![]).unwrap();
        assert!(mesh.begin(0, 2).is_err());
        assert_eq!(mesh.nearest([0.; 3], -1., |_| true), None);
        assert_eq!(mesh.nearest([0.; 3], f64::NAN, |_| true), None);
    }
}
