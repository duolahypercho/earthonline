//! Join a sloping curb cut to the public walk without a step. Grade only
//! the sidewalk side of each edge. A median cut-through keeps its walls.
use super::TileBuilder;
use crate::geom2d::{P2, dist, dot, normalize, sub};
use crate::{SurfaceKind, VertexSemantics};
use std::collections::{BTreeMap, BTreeSet};

type Cell = (i32, i32);
type Face = (Cell, usize);
type Point = [f64; 3];

#[derive(Debug, Clone, Copy)]
struct Wing {
    lip: P2,
    along: P2,
    side: P2,
    length: f64,
    floor: f64,
    running: f64,
    rise: f64,
    slope: f64,
}

impl Wing {
    fn coordinates(self, p: Point) -> (f64, f64) {
        let q = sub([p[0], p[2]], self.lip);
        (dot(q, self.side), dot(q, self.along))
    }
    // In the edge direction match both the gutter lip and depressed
    // landing. Perpendicular to the ramp take the local design slope.
    fn planes(self, p: Point) -> [f64; 3] {
        let (u, v) = self.coordinates(p);
        let base = p[1] - self.floor - u * self.slope;
        // The curb can turn back into the corner. Continue the same grade
        // across its top before meeting the opposite slope. At the heel
        // meet the surrounding landing even on a steep approach.
        let ramp = base - v * self.running;
        let return_grade = self.rise / self.length;
        [
            ramp,
            ramp + (v + 2. * self.rise) * (self.running + self.slope).max(self.slope),
            ramp + (self.length - v) * return_grade,
        ]
    }
    fn excess(self, p: Point) -> f64 {
        self.planes(p).into_iter().fold(f64::INFINITY, f64::min)
    }
    // This is a search window, not the shape of the wing. The intersection
    // between the original triangles and the plane defines the true outline.
    fn near(self, p: Point) -> bool {
        let (u, v) = self.coordinates(p);
        let run = self.rise / self.slope;
        u >= -0.001
            && u <= 4. * run
            && v >= -run
            && v <= self.length + run
            && self.excess(p) > 0.0005
            && self.excess(p) < 2. * self.rise
    }
}

#[derive(Default)]
pub(super) struct Wings {
    cells: BTreeMap<Cell, Vec<usize>>,
    list: Vec<Wing>,
}

#[derive(Clone, Copy)]
struct Corner {
    p: Point,
    sem: VertexSemantics,
}

impl Corner {
    fn between(self, b: Self, t: f64) -> Self {
        let mut v = self;
        for i in 0..3 {
            v.p[i] += (b.p[i] - self.p[i]) * t;
        }
        for i in 0..2 {
            v.sem.uv[i] += (b.sem.uv[i] - v.sem.uv[i]) * t as f32;
        }
        v.sem.gutter_dist_m += (b.sem.gutter_dist_m - v.sem.gutter_dist_m) * t as f32;
        v
    }
}

// Intersect only planes whose endpoints really straddle the cut. Retain
// all fields used by the sidewalk and painted curb shaders at each split.
fn clip(poly: &[Corner], height: impl Fn(Point) -> f64) -> Vec<Corner> {
    let mut out = Vec::with_capacity(poly.len() + 1);
    for i in 0..poly.len() {
        let a = poly[i];
        let b = poly[(i + 1) % poly.len()];
        let snap = |p| {
            let h = height(p);
            if h.abs() < 1e-8 { 0. } else { h }
        };
        let u = snap(a.p);
        let v = snap(b.p);
        if u >= 0. {
            out.push(a);
        }
        if u * v < 0. {
            out.push(a.between(b, u / (u - v)));
        }
    }
    out
}

// Short interior diagonals keep paint fragments compact at the crease.
// Each piece is convex and planar before and after grading.
fn triangulate(mut p: Vec<Corner>, out: &mut Vec<[Corner; 3]>) {
    while p.len() > 3 {
        let n = p.len();
        let score = |i: usize| {
            glam::DVec3::from(p[(i + n - 1) % n].p)
                .distance_squared(glam::DVec3::from(p[(i + 1) % n].p))
        };
        let k = (0..n)
            .min_by(|&a, &b| score(a).total_cmp(&score(b)))
            .unwrap();
        out.push([p[(k + n - 1) % n], p[k], p[(k + 1) % n]]);
        p.remove(k);
    }
    if p.len() == 3 {
        out.push([p[0], p[1], p[2]]);
    }
}

fn cut(face: Vec<Corner>, wing: Wing, wall: bool, out: &mut Vec<Vec<Corner>>) {
    let mut keep = face.clone();
    let mut outer = Vec::new();
    for i in 0..3 {
        let lower = |p| {
            let drop = wing.planes(p)[i];
            if drop.abs() <= 0.0005 { 0. } else { drop }
        };
        if keep.iter().all(|c| lower(c.p) <= 1e-8) {
            out.push(face);
            return;
        }
        if keep.iter().any(|c| lower(c.p) < 0.) {
            outer.push(clip(&keep, |p| -lower(p)));
            keep = clip(&keep, lower);
        }
    }
    if keep.len() < 3 {
        out.push(face);
        return;
    }
    out.extend(outer);
    if wall {
        return;
    }
    for i in 0..3 {
        let mut piece = keep.clone();
        for j in 0..3 {
            if i != j {
                piece = clip(&piece, |p| {
                    let d = wing.planes(p);
                    d[j] - d[i]
                });
            }
        }
        for c in &mut piece {
            c.p[1] -= wing.planes(c.p)[i].max(0.);
        }
        if piece.len() >= 3 {
            out.push(piece);
        }
    }
}

// Each wing only introduces real grade boundaries. Triangulating between
// cuts would allow a subsequent wing to intersect a temporary diagonal,
// creating small, steep triangles away from any actual ramp seam.
fn clipped_polygons(
    source: [Corner; 3],
    wings: impl IntoIterator<Item = Wing>,
    wall: bool,
) -> Vec<Vec<Corner>> {
    let mut current = vec![source.to_vec()];
    let mut next = Vec::new();
    for wing in wings {
        for polygon in current.drain(..) {
            cut(polygon, wing, wall, &mut next);
        }
        std::mem::swap(&mut current, &mut next);
    }
    current
}

#[cfg(test)]
fn split(face: [Corner; 3], wing: Wing, wall: bool, out: &mut Vec<[Corner; 3]>) {
    for polygon in clipped_polygons(face, [wing], wall) {
        triangulate(polygon, out);
    }
}

impl Wings {
    fn cell(p: P2) -> Cell {
        ((p[0] / 4.).floor() as i32, (p[1] / 4.).floor() as i32)
    }

    pub(super) fn add(&mut self, lip: Point, upper: f64, heel: Point, inside: P2, slope: f64) {
        let origin = [lip[0], lip[2]];
        let back = [heel[0], heel[2]];
        let length = dist(origin, back);
        let rise = upper - lip[1];
        if length <= 0.001 || rise <= 0.005 || !slope.is_finite() || slope <= 0. {
            return;
        }
        let along = normalize(sub(back, origin));
        let mut side = [along[1], -along[0]];
        if dot(side, sub(inside, origin)) > 0. {
            side = [-side[0], -side[1]];
        }
        let wing = Wing {
            lip: origin,
            along,
            side,
            length,
            floor: lip[1],
            running: (heel[1] - lip[1]) / length,
            rise,
            slope,
        };
        let run = rise / slope;
        let range = (5. * run).hypot(length + 1.25 * run);
        let (x0, z0) = Self::cell([origin[0] - range, origin[1] - range]);
        let (x1, z1) = Self::cell([origin[0] + range, origin[1] + range]);
        for x in x0..=x1 {
            for z in z0..=z1 {
                self.cells.entry((x, z)).or_default().push(self.list.len());
            }
        }
        self.list.push(wing);
    }

    // A flare intersects the pavement along a crease. If that crease
    // runs just past a corner or another crease, clipping can introduce a
    // sliver with a visible step over a very short span. Move the crease
    // outwards by fitting a shallower wing. The lip, heel, existing road
    // and tile coordinates are fixed. A pre-existing slope is not a cut.
    fn split_is_short(
        tiles: &BTreeMap<Cell, TileBuilder>,
        faces: &BTreeSet<Face>,
        available: &BTreeSet<Face>,
        prior: &BTreeMap<Face, Vec<Wing>>,
        wing: Wing,
    ) -> bool {
        let mut edge = Vec::new();
        for &(key, index) in faces {
            let tile = &tiles[&key];
            if tile.surface_kinds[index] == SurfaceKind::CurbFace {
                continue;
            }
            let source = std::array::from_fn(|i| {
                let id = tile.indices[3 * index + i] as usize;
                Corner {
                    p: tile.positions[id].map(f64::from),
                    sem: tile.semantics[id],
                }
            });
            let wings = prior
                .get(&(key, index))
                .into_iter()
                .flatten()
                .copied()
                .chain([wing]);
            let clipped = clipped_polygons(source, wings, false);
            for c in clipped.iter().flatten() {
                let p = c.p.map(|x| x as f32);
                let moved = !source.iter().any(|q| q.p.map(|x| x as f32) == p);
                edge.push((p, moved));
            }
        }
        // A cut made on two neighbouring triangles may land near the
        // same vertex even if the tessellator gave them no common edge.
        if !edge.iter().any(|v| v.1) {
            return false;
        }
        let mut lo = [f32::INFINITY; 2];
        let mut hi = [f32::NEG_INFINITY; 2];
        for &(p, true_move) in &edge {
            if !true_move {
                continue;
            }
            lo[0] = lo[0].min(p[0] - 0.025);
            lo[1] = lo[1].min(p[2] - 0.025);
            hi[0] = hi[0].max(p[0] + 0.025);
            hi[1] = hi[1].max(p[2] + 0.025);
        }
        for &(key, index) in available.difference(faces) {
            let tile = &tiles[&key];
            if !matches!(
                tile.surface_kinds[index],
                SurfaceKind::CurbTop | SurfaceKind::Sidewalk
            ) {
                continue;
            }
            for &i in &tile.indices[3 * index..3 * index + 3] {
                let p = tile.positions[i as usize];
                if p[0] >= lo[0] && p[0] <= hi[0] && p[2] >= lo[1] && p[2] <= hi[1] {
                    edge.push((p, false));
                }
            }
        }
        edge.sort_unstable_by(|a, b| {
            a.0[0]
                .total_cmp(&b.0[0])
                .then(a.0[2].total_cmp(&b.0[2]))
                .then(a.0[1].total_cmp(&b.0[1]))
        });
        edge.dedup();
        for (i, &(a, moved)) in edge.iter().enumerate() {
            for &(b, changed) in &edge[i + 1..] {
                if b[0] - a[0] > 0.025 {
                    break;
                }
                if (changed || moved)
                    && (b[1] - a[1]).abs() >= 0.002
                    && (b[0] - a[0]).hypot(b[2] - a[2]) <= 0.025
                {
                    return true;
                }
            }
        }
        false
    }

    fn fit(
        &self,
        id: usize,
        tiles: &BTreeMap<Cell, TileBuilder>,
        initial: BTreeSet<Face>,
        available: &BTreeSet<Face>,
        prior: &BTreeMap<Face, Vec<Wing>>,
    ) -> (Wing, BTreeSet<Face>) {
        let initial_wing = self.list[id];
        if !Self::split_is_short(tiles, &initial, available, prior, initial_wing) {
            return (initial_wing, initial);
        }
        // Only consider a wider flare where the same safety and receiving
        // walk conditions hold for its entire enlarged footprint.
        let mut nearby = Vec::new();
        for &(key, fi) in available {
            let tile = &tiles[&key];
            let tag = tile.surface_kinds[fi];
            let paved = matches!(
                tag,
                SurfaceKind::CurbTop | SurfaceKind::Sidewalk | SurfaceKind::CurbFace
            );
            let corners: [Point; 3] = std::array::from_fn(|i| {
                tile.positions[tile.indices[3 * fi + i] as usize].map(f64::from)
            });
            nearby.push(((key, fi), paved, corners));
        }
        'trial: for n in 1..=20 {
            let wing = Wing {
                slope: initial_wing.slope * (1. - n as f64 / 100.),
                ..initial_wing
            };
            let mut picked = BTreeSet::new();
            for &(key, paved, corners) in &nearby {
                if !corners.iter().any(|&p| wing.near(p)) {
                    continue;
                }
                if !paved
                    || corners
                        .iter()
                        .any(|&p| wing.excess(p) > 0.0005 && !wing.near(p))
                {
                    continue 'trial;
                }
                picked.insert(key);
            }
            if picked.is_superset(&initial)
                && !Self::split_is_short(tiles, &picked, available, prior, wing)
            {
                return (wing, picked);
            }
        }

        (initial_wing, initial)
    }

    pub(super) fn apply(&self, tiles: &mut BTreeMap<Cell, TileBuilder>) {
        if self.list.is_empty() {
            return;
        }
        let mut candidates = vec![BTreeSet::<Face>::new(); self.list.len()];
        let mut blocked = BTreeSet::new();
        let mut available = vec![BTreeSet::<Face>::new(); self.list.len()];
        for (&key, tile) in tiles.iter() {
            for (fi, tri) in tile.indices.chunks_exact(3).enumerate() {
                let tag = tile.surface_kinds[fi];
                let paved = matches!(
                    tag,
                    SurfaceKind::CurbTop | SurfaceKind::Sidewalk | SurfaceKind::CurbFace
                );
                if !paved && !matches!(tag, SurfaceKind::CurbRamp | SurfaceKind::DrivewayApron) {
                    continue;
                }
                let corners =
                    [tri[0], tri[1], tri[2]].map(|id| tile.positions[id as usize].map(f64::from));
                for p in corners {
                    let Some(ids) = self.cells.get(&Self::cell([p[0], p[2]])) else {
                        continue;
                    };
                    for &id in ids {
                        available[id].insert((key, fi));
                        let wing = self.list[id];
                        if !wing.near(p) {
                            continue;
                        }
                        // If the plane runs into another cut or fails to
                        // return to the original surface, retain the
                        // protected return instead of creating a new edge.
                        if !paved
                            || corners
                                .iter()
                                .any(|&q| wing.excess(q) > 0.0005 && !wing.near(q))
                        {
                            blocked.insert(id);
                        } else {
                            candidates[id].insert((key, fi));
                        }
                    }
                }
            }
        }
        let mut changes = BTreeMap::<Face, Vec<Wing>>::new();
        for (id, faces) in candidates.into_iter().enumerate() {
            if blocked.contains(&id)
                || !faces
                    .iter()
                    .any(|&(k, i)| tiles[&k].surface_kinds[i] == SurfaceKind::Sidewalk)
            {
                continue;
            }
            let (wing, faces) = self.fit(id, tiles, faces, &available[id], &changes);
            for face in faces {
                changes.entry(face).or_default().push(wing);
            }
        }
        let mut faces = Vec::new();
        for (&key, tile) in tiles.iter_mut() {
            if changes.range((key, 0)..=(key, usize::MAX)).next().is_none() {
                continue;
            }
            let indices = std::mem::take(&mut tile.indices);
            let kinds = std::mem::take(&mut tile.surface_kinds);
            for (fi, tri) in indices.chunks_exact(3).enumerate() {
                let kind = kinds[fi];
                let Some(wings) = changes.get(&(key, fi)) else {
                    tile.surface_kinds.push(kind);
                    tile.indices.extend_from_slice(tri);
                    continue;
                };
                let face = [tri[0], tri[1], tri[2]].map(|id| Corner {
                    p: tile.positions[id as usize].map(f64::from),
                    sem: tile.semantics[id as usize],
                });
                let rgba = tile.colors[tri[0] as usize];
                let parts =
                    clipped_polygons(face, wings.iter().copied(), kind == SurfaceKind::CurbFace);
                for part in parts {
                    triangulate(part, &mut faces);
                }
                for f in faces.drain(..) {
                    tile.push_tri(f.map(|c| c.p), rgba, kind, f.map(|c| c.sem));
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geom2d::signed_area;

    fn face(q: [[f64; 2]; 3], height: f64) -> [Corner; 3] {
        q.map(|[u, v]| Corner {
            p: [u, height, v],
            sem: VertexSemantics {
                uv: [u as f32, v as f32],
                surface_kind: SurfaceKind::Sidewalk as u8,
                ..Default::default()
            },
        })
    }

    #[test]
    fn flare_reaches_curb_and_heel_without_overlays_or_exposed_steps() {
        let mut wings = Wings::default();
        let rise = 0.15;
        let length = 2.;
        let slope = 0.09;
        wings.add([0., 0., 0.], rise, [0., rise, length], [-1., 1.], slope);
        let wing = wings.list[0];
        let mut out = Vec::new();
        for t in [
            [[0., 0.], [3., 0.], [3., 2.]],
            [[0., 0.], [3., 2.], [0., 2.]],
        ] {
            split(face(t, rise), wing, false, &mut out);
        }
        let mut area = 0.;
        let mut graded_area = 0.;
        for tri in out {
            let area_here = signed_area(&tri.map(|c| [c.p[0], c.p[2]]));
            assert!(area_here > 0.);
            area += area_here;
            let [a, b, c] = tri.map(|c| glam::DVec3::from(c.p));
            let normal = (b - a).cross(c - a);
            let across = -normal.x / normal.y;
            if across.abs() > 1e-6 {
                assert!((across - slope).abs() < 1e-6);
                graded_area += area_here;
            }
            for x in tri {
                let [u, y, v] = x.p;
                assert!((y - rise.min(u * slope + v * rise / length)).abs() < 1e-6);
                assert!((u - x.sem.uv[0] as f64).abs() < 1e-6);
                assert!((v - x.sem.uv[1] as f64).abs() < 1e-6);
            }
        }
        assert!((area - 6.).abs() < 1e-6);
        assert!((graded_area - 0.5 * length * rise / slope).abs() < 1e-6);
    }

    #[test]
    fn facing_and_remaining_walk_determine_which_side_can_slope() {
        let mut wings = Wings::default();
        for sign in [-1., 1.] {
            wings.add([3., 2., 4.], 2.15, [5., 2.15, 4.], [4., 4. - sign], 0.09);
            let wing = *wings.list.last().unwrap();
            assert!(wing.near([3.1, 2.15, 4. + sign]));
            assert!(!wing.near([3.1, 2.15, 4. - sign]));
            assert!(!wing.near([3.1, 2.15, 4. + sign * 2.]));
        }
    }
}
