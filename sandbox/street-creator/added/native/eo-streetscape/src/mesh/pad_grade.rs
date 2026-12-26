//! Fair only discontinuous at-grade pad seams on short approach links.
//!
//! The native mesh owns all three materials and their overlays here. Collect
//! every duplicate at the same physical corner, then solve for height only.
//! Coarse edges and their subdivided counterparts share interpolation
//! constraints, so neither surface can pull away from the other.
use super::{MeshWorld, TILE_M};
use crate::{SurfaceKind, junction::JunctionLayout};
use glam::{DVec2, Quat, Vec3};
use std::collections::{BTreeMap, BTreeSet};

type Tile = (i32, i32);
type Vertex = (Tile, usize);
type Key = [i64; 3];
type Edge = (usize, usize);

const MAX_LINK: f64 = 9.0;
const REACH: f64 = 5.5;
const PLAN_EPS: f64 = 0.0002;
const MAX_SPLIT: f64 = 0.08;

fn road(tag: SurfaceKind) -> bool {
    matches!(
        tag,
        SurfaceKind::Asphalt | SurfaceKind::JunctionPad | SurfaceKind::Gutter
    )
}

fn marking(tag: SurfaceKind) -> bool {
    tag == SurfaceKind::Marking
}

fn key(p: [f32; 3]) -> Key {
    p.map(|v| (v as f64 * 10000.).round() as i64)
}

fn xy(p: [f32; 3]) -> DVec2 {
    DVec2::new(p[0] as f64, p[2] as f64)
}

fn edge(a: usize, b: usize) -> Edge {
    (a.min(b), a.max(b))
}

fn near_link(p: DVec2, links: &[Vec<DVec2>]) -> bool {
    links.iter().any(|line| {
        line.windows(2).any(|q| {
            let d = q[1] - q[0];
            let t = ((p - q[0]).dot(d) / d.length_squared().max(1e-12)).clamp(0., 1.);
            p.distance(q[0] + t * d) <= 4.5
        })
    })
}

#[derive(Clone, Copy)]
struct Face {
    tag: SurfaceKind,
    nodes: [usize; 3],
    vertex: [Vertex; 3],
    grad: [DVec2; 3],
}

impl Face {
    fn slope(&self, z: &[f64]) -> DVec2 {
        self.grad
            .iter()
            .zip(self.nodes)
            .map(|(g, i)| *g * z[i])
            .sum()
    }
}

struct Patch {
    point: Vec<DVec2>,
    z: Vec<f64>,
    faces: Vec<Face>,
    edges: BTreeMap<Edge, Vec<usize>>,
    blocked: BTreeSet<usize>,
    duplicates: Vec<Edge>,
}

impl Patch {
    fn read(street: &MeshWorld, center: DVec2) -> Option<Self> {
        let mut patch = Self {
            point: Vec::new(),
            z: Vec::new(),
            faces: Vec::new(),
            edges: BTreeMap::new(),
            blocked: BTreeSet::new(),
            duplicates: Vec::new(),
        };
        let mut keys = BTreeMap::new();
        let mut banks = BTreeSet::new();
        let mut by_plan = BTreeMap::<[i64; 2], BTreeSet<usize>>::new();
        for (&tile, bucket) in &street.tiles {
            for (&tag, tri) in bucket
                .surface_kinds
                .iter()
                .zip(bucket.indices.chunks_exact(3))
            {
                if marking(tag) {
                    continue;
                }
                let vertex = [tri[0], tri[1], tri[2]].map(|v| (tile, v as usize));
                let pos = vertex.map(|v| bucket.positions[v.1]);
                if !pos.iter().any(|p| xy(*p).distance(center) < REACH + 0.05) {
                    continue;
                }
                if !road(tag) {
                    banks.extend(pos.map(key));
                    continue;
                }
                let [a, b, c] = pos.map(xy);
                let cross = (b - a).perp_dot(c - a);
                if cross.abs() < 1e-8 {
                    continue;
                }
                let nodes = pos.map(|p| {
                    let k = key(p);
                    *keys.entry(k).or_insert_with(|| {
                        let i = patch.z.len();
                        patch.z.push(p[1] as f64);
                        patch.point.push(xy(p));
                        by_plan.entry([k[0], k[2]]).or_default().insert(i);
                        i
                    })
                });
                let grad = [c - b, a - c, b - a].map(|d| d.perp() / cross);
                let index = patch.faces.len();
                for j in 0..3 {
                    patch
                        .edges
                        .entry(edge(nodes[j], nodes[(j + 1) % 3]))
                        .or_default()
                        .push(index);
                }
                patch.faces.push(Face {
                    tag,
                    nodes,
                    vertex,
                    grad,
                });
            }
        }
        for (k, i) in keys {
            if banks.contains(&k) || patch.point[i].distance(center) >= REACH {
                patch.blocked.insert(i);
            }
        }
        for group in by_plan.values() {
            if group.len() < 2 {
                continue;
            }
            let pair: Vec<_> = group.iter().copied().collect();
            if pair.len() != 2 || (patch.z[pair[0]] - patch.z[pair[1]]).abs() > 0.08 {
                patch.blocked.extend(pair);
                continue;
            }
            patch.duplicates.push(edge(pair[0], pair[1]));
        }
        Some(patch)
    }

    fn seams(&self) -> Option<(BTreeSet<usize>, Vec<Vec<(usize, f64)>>)> {
        let boundary: BTreeSet<_> = self
            .edges
            .iter()
            .filter_map(|(&e, f)| (f.len() == 1).then_some(e))
            .collect();
        let mut claims = BTreeSet::new();
        let mut seams = Vec::new();
        for &(a, b) in &boundary {
            let d = self.point[b] - self.point[a];
            if d.length() < 0.1 {
                continue;
            }
            for c in 0..self.point.len() {
                if c == a || c == b {
                    continue;
                }
                let t = (self.point[c] - self.point[a]).dot(d) / d.length_squared();
                if !(0.001..0.999).contains(&t)
                    || (self.point[a] + d * t).distance(self.point[c]) > PLAN_EPS
                {
                    continue;
                }
                if (self.z[a] * (1. - t) + self.z[b] * t - self.z[c]).abs() > 0.08 {
                    continue;
                }
                // A short side may use the other height copy of a corner.
                // Follow the shared plan position through the duplicate pair.
                let mut sub = vec![edge(a, c), edge(b, c)];
                for &(x, y) in &self.duplicates {
                    for (u, v) in [(x, y), (y, x)] {
                        if a == u || b == u {
                            sub.push(edge(v, c));
                        }
                    }
                }
                if !sub.iter().any(|k| boundary.contains(k)) {
                    continue;
                }
                claims.insert(edge(a, b));
                claims.extend(sub.iter().filter(|k| boundary.contains(*k)).copied());
                seams.push((a, b, c, t));
            }
        }
        let mut locks = self.blocked.clone();
        for (&(a, b), faces) in &self.edges {
            if faces.len() != 2 && !claims.contains(&edge(a, b)) {
                locks.extend([a, b]);
            }
        }
        // Only the linked chain of the split corner may move. A nearby
        // unrelated open boundary still fixes all of its incident heights.
        let mut linked = BTreeSet::new();
        for &(a, b) in &self.duplicates {
            linked.extend([a, b]);
        }
        let mut rows = Vec::new();
        for &(a, b) in &self.duplicates {
            if locks.contains(&a) || locks.contains(&b) {
                return None;
            }
            rows.push(vec![(a, 1.), (b, -1.)]);
        }
        let mut pending = seams;
        loop {
            let before = pending.len();
            pending.retain(|&(a, b, c, t)| {
                if ![a, b, c].iter().any(|i| linked.contains(i)) {
                    return true;
                }
                linked.extend([a, b, c]);
                rows.push(vec![(a, 1. - t), (b, t), (c, -1.)]);
                false
            });
            if pending.len() == before {
                break;
            }
        }
        for (a, b, c, _) in pending {
            locks.extend([a, b, c]);
        }
        if linked.iter().any(|v| self.blocked.contains(v)) {
            return None;
        }
        // A corner at a split edge must connect by a full matching chain.
        if rows.len() <= self.duplicates.len() {
            return None;
        }
        Some((locks, rows))
    }

    fn solution(&self) -> Option<Vec<f64>> {
        let (locks, constraints) = self.seams()?;
        let active: Vec<_> = (0..self.z.len()).filter(|p| !locks.contains(p)).collect();
        if active.is_empty() || active.len() > 160 {
            return None;
        }
        let local: BTreeMap<_, _> = active.iter().enumerate().map(|(i, &v)| (v, i)).collect();
        let n = active.len();
        let size = n + constraints.len();
        let mut matrix = vec![vec![0.; size + 1]; size];
        for i in 0..n {
            matrix[i][i] = 1.;
        }
        // Penalize the change in grade across each shared edge. Downweight
        // gutter transitions to retain their existing cross-sectional fall.
        let mut grade_break: f64 = 0.;
        for (&(a, b), incident) in &self.edges {
            let &[i, j] = incident.as_slice() else {
                continue;
            };
            let first = self.faces[i];
            let second = self.faces[j];
            let diff = first.slope(&self.z) - second.slope(&self.z);
            let mut coefficients = BTreeMap::<usize, DVec2>::new();
            for (f, sign) in [(first, 1.), (second, -1.)] {
                for k in 0..3 {
                    if let Some(&id) = local.get(&f.nodes[k]) {
                        *coefficients.entry(id).or_default() += sign * f.grad[k];
                    }
                }
            }
            if coefficients.is_empty() {
                continue;
            }
            grade_break = grade_break.max(diff.length());
            let gutter = first.tag == SurfaceKind::Gutter || second.tag == SurfaceKind::Gutter;
            let w = self.point[a].distance(self.point[b]).min(1.) * if gutter { 0.15 } else { 1. };
            for (&i, &v) in &coefficients {
                matrix[i][size] -= w * w * v.dot(diff);
                for (&j, &u) in &coefficients {
                    matrix[i][j] += w * w * v.dot(u);
                }
            }
        }
        if grade_break < 0.12 {
            return None;
        }
        for (k, row) in constraints.iter().enumerate() {
            let i = n + k;
            for &(vertex, weight) in row {
                // A fixed boundary vertex still contributes its original
                // elevation to this equation. Its displacement is zero.
                if let Some(&j) = local.get(&vertex) {
                    matrix[i][j] = weight;
                    matrix[j][i] = weight;
                }
                matrix[i][size] -= weight * self.z[vertex];
            }
        }
        // Bound the correction by what the seam actually disagrees about.
        // A short, distorted gutter lip can be deeper than the duplicate
        // height difference. Use its own measured relief in that case.
        let seam_nodes: BTreeSet<_> = constraints
            .iter()
            .flat_map(|row| row.iter().map(|(node, _)| *node))
            .collect();
        let split = constraints
            .iter()
            .map(|row| row.iter().map(|&(i, w)| self.z[i] * w).sum::<f64>().abs())
            .fold(0., f64::max);
        let lip = self
            .edges
            .iter()
            .filter_map(|(&(a, b), faces)| {
                if !seam_nodes.contains(&a)
                    || !seam_nodes.contains(&b)
                    || self.point[a].distance(self.point[b]) > 0.30
                    || !faces
                        .iter()
                        .any(|&i| self.faces[i].tag == SurfaceKind::Gutter)
                {
                    return None;
                }
                Some((self.z[a] - self.z[b]).abs())
            })
            .fold(0., f64::max);
        let limit = split.max(lip).min(MAX_SPLIT);
        let change = bounded_eliminate(matrix, n, limit)?;
        let mut z = self.z.clone();
        for (&i, &v) in active.iter().zip(&change) {
            if !v.is_finite() || v.abs() > limit {
                return None;
            }
            z[i] += v;
        }
        for row in &constraints {
            if row.iter().map(|&(i, w)| z[i] * w).sum::<f64>().abs() > 1e-7 {
                return None;
            }
        }
        let mut old: f64 = 0.;
        let mut new: f64 = 0.;
        for f in &self.faces {
            if !f.nodes.iter().any(|i| local.contains_key(i)) {
                continue;
            }
            old = old.max(f.slope(&self.z).length());
            new = new.max(f.slope(&z).length());
        }
        if new >= old || new > 0.20 {
            return None;
        }
        // Do not introduce a new isolated low point in an existing drain.
        let mut outlet = vec![false; self.z.len()];
        let mut revised = outlet.clone();
        for &(a, b) in self.edges.keys() {
            for (u, v) in [(a, b), (b, a)] {
                outlet[u] |= self.z[v] < self.z[u] - 0.0001;
                revised[u] |= z[v] < z[u] - 0.0001;
            }
        }
        if active.iter().any(|&i| outlet[i] && !revised[i]) {
            return None;
        }
        Some(z)
    }

    fn support(&self, p: DVec2, z: &[f64]) -> Option<f64> {
        let mut top: Option<f64> = None;
        for f in &self.faces {
            let [a, b, c] = f.nodes.map(|k| self.point[k]);
            if p.x < a.x.min(b.x).min(c.x) - PLAN_EPS
                || p.x > a.x.max(b.x).max(c.x) + PLAN_EPS
                || p.y < a.y.min(b.y).min(c.y) - PLAN_EPS
                || p.y > a.y.max(b.y).max(c.y) + PLAN_EPS
            {
                continue;
            }
            let q = p - a;
            let u = f.grad[1].dot(q);
            let v = f.grad[2].dot(q);
            let weights = [1. - u - v, u, v];
            if weights
                .iter()
                .zip(f.grad)
                .any(|(w, g)| *w < -PLAN_EPS * g.length())
            {
                continue;
            }
            let height = weights
                .iter()
                .zip(f.nodes)
                .map(|(w, i)| *w * z[i])
                .sum::<f64>();
            top = Some(top.map_or(height, |h| h.max(height)));
        }
        top
    }

    fn overlay(
        &self,
        street: &MeshWorld,
        center: DVec2,
        z: &[f64],
    ) -> Option<Vec<([Vertex; 3], [f32; 3])>> {
        let mut moves = Vec::new();
        for (&tile, bucket) in &street.tiles {
            for (&tag, tri) in bucket
                .surface_kinds
                .iter()
                .zip(bucket.indices.chunks_exact(3))
            {
                if !marking(tag) {
                    continue;
                }
                let ids = [tri[0], tri[1], tri[2]].map(|v| (tile, v as usize));
                let p = ids.map(|v| bucket.positions[v.1]);
                if !p.iter().any(|x| xy(*x).distance(center) < REACH + 0.5) {
                    continue;
                }
                let mut heights = p.map(|q| q[1]);
                let mut changed = false;
                for i in 0..3 {
                    let v = xy(p[i]);
                    let Some(old) = self.support(v, &self.z) else {
                        continue;
                    };
                    let new = self.support(v, z)?;
                    if (old - new).abs() < 1e-7 {
                        continue;
                    }
                    let margin = p[i][1] as f64 - old;
                    if !(-0.002..=0.035).contains(&margin) {
                        return None;
                    }
                    heights[i] = (new + margin) as f32;
                    changed = true;
                }
                if !changed {
                    continue;
                }
                for weight in [[0.5, 0.5, 0.], [0.5, 0., 0.5], [0., 0.5, 0.5], [1. / 3.; 3]] {
                    let u = (0..3).map(|i| xy(p[i]) * weight[i]).sum();
                    let Some(base) = self.support(u, z) else {
                        continue;
                    };
                    let mark = (0..3).map(|i| heights[i] as f64 * weight[i]).sum::<f64>();
                    if !(0.002..=0.035).contains(&(mark - base)) {
                        return None;
                    }
                }
                moves.push((ids, heights));
            }
        }
        Some(moves)
    }
}

/// Keep the measured displacement bound and the seam equations together.
/// At a saturated vertex, fixing its displacement replaces its stationarity
/// row. Every other vertex can still adjust to maintain the shared edge.
fn bounded_eliminate(mut matrix: Vec<Vec<f64>>, n: usize, limit: f64) -> Option<Vec<f64>> {
    let mut fixed = BTreeSet::new();
    loop {
        let solution = eliminate(matrix.clone())?;
        let (index, &value) = solution[..n]
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.abs().total_cmp(&b.1.abs()))?;
        if value.abs() <= limit {
            return Some(solution);
        }
        if !fixed.insert(index) {
            return None;
        }
        let rhs = matrix.len();
        let row = &mut matrix[index];
        row.fill(0.);
        row[index] = 1.;
        // Stay inside the bound despite elimination roundoff.
        row[rhs] = value.signum() * (limit - 1e-9).max(0.);
    }
}

fn eliminate(mut a: Vec<Vec<f64>>) -> Option<Vec<f64>> {
    let n = a.len();
    for i in 0..n {
        let pivot = (i..n).max_by(|&u, &v| a[u][i].abs().total_cmp(&a[v][i].abs()))?;
        a.swap(i, pivot);
        let divisor = a[i][i];
        if divisor.abs() < 1e-10 {
            return None;
        }
        for j in i..=n {
            a[i][j] /= divisor;
        }
        let row = a[i].clone();
        for (j, v) in a.iter_mut().enumerate() {
            if j == i {
                continue;
            }
            let k = v[i];
            for l in i..=n {
                v[l] -= k * row[l];
            }
        }
    }
    Some(a.into_iter().map(|r| r[n]).collect())
}

fn normal(g: DVec2) -> Vec3 {
    Vec3::new(-g.x as f32, 1., -g.y as f32).normalize()
}

fn write_patch(mesh: &mut MeshWorld, center: DVec2) -> Option<usize> {
    let trace = std::env::var_os("EO_PAD_GRADE_TRACE").is_some();
    let patch = Patch::read(mesh, center)?;
    if trace {
        eprintln!(
            "pad_grade {:?}: {} vertices, {} faces, {} duplicate pairs",
            center,
            patch.z.len(),
            patch.faces.len(),
            patch.duplicates.len()
        );
    }
    let z = patch.solution().or_else(|| {
        if trace {
            eprintln!("pad_grade: rejected seam continuity or slope constraints");
        }
        None
    })?;
    let marks = patch.overlay(mesh, center, &z).or_else(|| {
        if trace {
            eprintln!("pad_grade: rejected overlay anchors");
        }
        None
    })?;
    if trace {
        eprintln!("pad_grade: applying {} overlays", marks.len());
    }
    let mut edits = BTreeMap::<Vertex, f32>::new();
    let mut tilt = BTreeMap::<Vertex, (Vec3, Vec3)>::new();
    for face in &patch.faces {
        if face.nodes.iter().all(|&i| z[i] == patch.z[i]) {
            continue;
        }
        let old = normal(face.slope(&patch.z));
        let new = normal(face.slope(&z));
        for (&id, &node) in face.vertex.iter().zip(&face.nodes) {
            edits.insert(id, z[node] as f32);
            let pair = tilt.entry(id).or_default();
            pair.0 += old;
            pair.1 += new;
        }
    }
    for (ids, heights) in marks {
        let p = ids.map(|(tile, i)| Vec3::from_array(mesh.tiles[&tile].positions[i]));
        let mut q = p;
        for i in 0..3 {
            q[i].y = heights[i];
        }
        let slope = |tri: [Vec3; 3]| (tri[1] - tri[0]).cross(tri[2] - tri[0]).normalize_or_zero();
        for i in 0..3 {
            edits.insert(ids[i], heights[i]);
            let pair = tilt.entry(ids[i]).or_default();
            pair.0 += slope(p);
            pair.1 += slope(q);
        }
    }
    for ((tile, i), height) in &edits {
        let bucket = mesh.tiles.get_mut(tile)?;
        bucket.positions[*i][1] = *height;
        let (a, b) = tilt[&(*tile, *i)];
        if a.length_squared() > 1e-8 && b.length_squared() > 1e-8 {
            let rotation = Quat::from_rotation_arc(a.normalize(), b.normalize());
            let old = Vec3::from_array(bucket.normals[*i]);
            bucket.normals[*i] = (rotation * old).normalize_or_zero().to_array();
        }
    }
    Some(edits.len())
}

/// Reconcile matching, split junction seams before the mesh becomes the
/// source for collision, playback, the final export and terrain queries.
pub(super) fn fair(mesh: &mut MeshWorld, layout: &JunctionLayout) -> usize {
    let links: Vec<_> = layout
        .trimmed_corridors
        .iter()
        .filter(|c| c.level_id == 0 && c.centerline.len() >= 2)
        .filter_map(|c| {
            let line: Vec<_> = c
                .centerline
                .iter()
                .copied()
                .map(DVec2::from_array)
                .collect();
            let length: f64 = line.windows(2).map(|p| p[0].distance(p[1])).sum();
            (length > 1. && length <= MAX_LINK).then_some(line)
        })
        .collect();
    if links.is_empty() {
        return 0;
    }
    let mut samples = BTreeMap::<[i64; 2], (DVec2, f64, f64)>::new();
    for tile in mesh.tiles.values() {
        for (&tag, tri) in tile.surface_kinds.iter().zip(tile.indices.chunks_exact(3)) {
            if tag != SurfaceKind::JunctionPad {
                continue;
            }
            for &i in tri {
                let p = tile.positions[i as usize];
                let k = key(p);
                let entry =
                    samples
                        .entry([k[0], k[2]])
                        .or_insert((xy(p), p[1] as f64, p[1] as f64));
                entry.1 = entry.1.min(p[1] as f64);
                entry.2 = entry.2.max(p[1] as f64);
            }
        }
    }
    let mut count = 0;
    for (p, lo, hi) in samples.into_values() {
        if !(0.012..=0.080).contains(&(hi - lo)) || !near_link(p, &links) {
            continue;
        }
        // A patch clipped by a tile boundary cannot be proved complete when
        // the caller requests an individual tile. Keep its existing weld.
        let tile = |v: DVec2| (v / TILE_M).floor();
        if tile(p - DVec2::splat(REACH + 0.5)) != tile(p + DVec2::splat(REACH + 0.5)) {
            continue;
        }
        let changed = write_patch(mesh, p).unwrap_or(0);
        if std::env::var_os("EO_PAD_GRADE_TRACE").is_some() {
            eprintln!("pad_grade: {changed} output vertices");
        }
        count += changed;
    }
    count
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mesh::StreetscapeTileMesh;

    fn patch() -> MeshWorld {
        // A broad pad meets a pair of short gutter faces. The left side
        // continues into a surrounding apron so only the real perimeter
        // is fixed. A pair of material copies differs by 4 cm at one end.
        let mut tile = StreetscapeTileMesh::default();
        let spec = [
            [2., 0.00, 2.],    // 0: inner edge
            [3., 0.04, 2.],    // 1: high end
            [3., 0.08, 2.],    // 2: coincident corner
            [2.5, 0.02, 2.],   // 3: middle T vertex
            [2., 0.04, 2.5],   // 4: second T
            [2., 0.08, 3.],    // 5
            [3., 0.12, 3.],    // 6
            [2., -0.02, 1.],   // 7
            [3., 0.02, 1.],    // 8
            [1., -0.06, 1.],   // 9
            [1., -0.02, 2.],   // 10
            [1., 0.02, 3.],    // 11
            [4., 0.12, 2.],    // 12
            [4., 0.16, 3.],    // 13
            [4., 0.08, 1.],    // 14
            [2.5, 0.04, 2.1],  // 15: overlaid paint
            [2.6, 0.044, 2.1], // 16
            [2.5, 0.044, 2.2], // 17
            [3.5, 0.10, 2.],   // 18: second side of split seam
        ];
        tile.positions = spec.to_vec();
        tile.normals = vec![Vec3::Y.to_array(); spec.len()];
        let mut emit = |tag, ids: [u32; 3]| {
            tile.surface_kinds.push(tag);
            tile.indices.extend(ids);
        };
        for f in [
            [0, 1, 7],
            [1, 8, 7],
            [0, 7, 10],
            [7, 9, 10],
            [1, 12, 8],
            [8, 12, 14],
            [0, 10, 4],
            [10, 11, 4],
            [4, 11, 5],
            [2, 6, 18],
            [18, 6, 12],
            [6, 13, 12],
            [2, 3, 6],
            [3, 5, 6],
            [0, 3, 5],
        ] {
            emit(SurfaceKind::JunctionPad, f);
        }
        emit(SurfaceKind::Marking, [15, 16, 17]);
        MeshWorld {
            tiles: BTreeMap::from([((0, 0), tile)]),
        }
    }

    #[test]
    fn split_edge_height_is_a_linear_constraint() {
        let source = patch();
        let center = DVec2::new(3., 2.);
        let p = Patch::read(&source, center).unwrap();
        let (fixed, rows) = p.seams().unwrap();
        assert!(rows.len() >= 2);
        let (a, b) = p.duplicates[0];
        assert!(!fixed.contains(&a) && !fixed.contains(&b));
        assert!(rows.iter().any(|row| row.len() == 3));
        let result = eliminate(vec![vec![2., 1., 3.], vec![1., 0., 0.04]]).unwrap();
        assert!((result[0] - 0.04).abs() < 1e-10);
        assert!((result[1] - 2.92).abs() < 1e-10);
    }

    #[test]
    fn bounded_fit_preserves_the_split_edge_equation() {
        // A 42 mm mismatch and an existing 59.5 mm lip permit a feasible
        // weld even though the unrestricted fit asks for 66 mm at one end.
        let matrix = vec![
            vec![1., 0., 1., 0.09],
            vec![0., 1., -1., 0.],
            vec![1., -1., 0., 0.042],
        ];
        let limit = 0.0595;
        assert!(eliminate(matrix.clone()).unwrap()[0] > limit);
        let change = bounded_eliminate(matrix, 2, limit).unwrap();
        assert!(change[..2].iter().all(|x| x.abs() <= limit));
        assert!((change[0] - limit).abs() < 1e-8);
        assert!((change[0] - change[1] - 0.042).abs() < 1e-10);
    }

    #[test]
    fn blocked_or_unmatched_seams_are_never_raised() {
        let mut source = patch();
        let p = DVec2::new(3., 2.);
        let tile = source.tiles.get_mut(&(0, 0)).unwrap();
        tile.indices.extend([2, 12, 6]);
        tile.surface_kinds.push(SurfaceKind::CurbTop);
        let before = tile.positions.clone();
        assert!(write_patch(&mut source, p).is_none());
        assert_eq!(source.tiles[&(0, 0)].positions, before);
    }
}
