//! `--model-lods`: coarser index ranges over a Model mesh's own vertices.
//!
//! meshoptimizer's quadric simplification (`meshopt` 0.7, the crate
//! `auto_lod.rs` uses), one run a target from the full mesh, on one thread a
//! mesh: the same bytes every time. Border edges are locked, so parts of one
//! object that share an edge still meet whatever level each takes. Copies of a
//! mesh placed elsewhere or turned are built once. Each level carries the distance measured
//! between its surface and the full one (not the simplifier's own estimate),
//! and the renderer chooses a level by that number.
//!
//! A mesh with walls (a bottle, a jar: an inner and an outer surface) gets no
//! level whose error could let the two cross: with every level surface within
//! `e` of the full one, walls `t` apart stay apart while `2e < t`.

use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::path::Path;

/// The simplifier's error budget for each level, metres.
pub const TARGETS_M: [f32; LEVELS] = [0.0013, 0.0026, 0.0086, 0.029];
pub const LEVELS: usize = 4;
const VERSION: &[u8] = b"model-lods 2, meshopt 0.7.0";
/// Two meshes of one shape: no vertex farther from its partner than this.
const SAME_M: f32 = 0.001;
/// A level's error as a share of the thinnest wall, at most. Under a half, so
/// two walls that both move toward each other still do not meet.
const WALL_SHARE: f32 = 0.45;

pub struct Mesh {
    /// Metres, about an origin of the mesh's own.
    pub positions: Vec<[f32; 3]>,
    /// `weights.len()` numbers a vertex, the first three its unit normal.
    pub attrs: Vec<f32>,
    pub weights: Vec<f32>,
    pub indices: Vec<u32>,
    /// Border vertices stay (off only to measure what that costs).
    pub lock_borders: bool,
    /// Both faces are seen (glass): the walls must not cross, and no level
    /// opens the surface.
    pub walls: bool,
}

/// A level; empty indices: this mesh has none here.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Level {
    pub error_m: f32,
    pub indices: Vec<u32>,
}

pub type Levels = [Level; LEVELS];

/// The vertex's place, so that vertices split for their normals count as one.
fn place(p: [f32; 3]) -> [i32; 3] {
    p.map(|v| (v * 100_000.0).round() as i32)
}

/// The least distance between two surfaces of `mesh` that face away from each
/// other (their normals more than 120 degrees apart) and share no corner:
/// a wall's thickness, or the gap between two shells. Infinite for a mesh
/// without such a pair.
pub fn wall_m(mesh: &Mesh) -> f32 {
    struct Face {
        v: [[f32; 3]; 3],
        at: [[i32; 3]; 3],
        n: [f32; 3],
        lo: [f32; 3],
        hi: [f32; 3],
    }
    let faces: Vec<Face> = mesh
        .indices
        .chunks_exact(3)
        .filter_map(|t| {
            let v: [[f32; 3]; 3] = std::array::from_fn(|k| mesh.positions[t[k] as usize]);
            let (a, b) = (sub(v[1], v[0]), sub(v[2], v[0]));
            let n = [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
            let l = dot(n, n).sqrt();
            (l > 1e-12).then(|| Face {
                v,
                at: v.map(place),
                n: n.map(|x| x / l),
                lo: std::array::from_fn(|k| v[0][k].min(v[1][k]).min(v[2][k])),
                hi: std::array::from_fn(|k| v[0][k].max(v[1][k]).max(v[2][k])),
            })
        })
        .collect();
    let mut best = f32::INFINITY;
    for a in &faces {
        let mix = |u: f32, v: f32, w: f32| -> [f32; 3] { std::array::from_fn(|k| a.v[0][k] * u + a.v[1][k] * v + a.v[2][k] * w) };
        let t = 1.0 / 3.0;
        let samples = [mix(t, t, t), mix(0.5, 0.5, 0.0), mix(0.0, 0.5, 0.5), mix(0.5, 0.0, 0.5)];
        for b in &faces {
            if dot(a.n, b.n) > -0.5 || a.at.iter().any(|p| b.at.contains(p)) {
                continue;
            }
            for p in samples {
                let out: f32 = (0..3).map(|k| (b.lo[k] - p[k]).max(p[k] - b.hi[k]).max(0.0).powi(2)).sum();
                if out < best {
                    best = best.min(point_triangle2(p, b.v));
                }
            }
        }
    }
    best.sqrt()
}

/// The edges only one triangle of `indices` has, by their corners' places.
fn open_edges(positions: &[[f32; 3]], indices: &[u32]) -> std::collections::HashSet<[[i32; 3]; 2]> {
    let mut seen: HashMap<[[i32; 3]; 2], u32> = HashMap::new();
    for t in indices.chunks_exact(3) {
        for k in 0..3 {
            let mut e = [t[k], t[(k + 1) % 3]].map(|i| place(positions[i as usize]));
            e.sort_unstable();
            if e[0] != e[1] {
                *seen.entry(e).or_insert(0) += 1;
            }
        }
    }
    seen.into_iter().filter(|&(_, n)| n == 1).map(|(e, _)| e).collect()
}

pub fn build(mesh: &Mesh) -> Levels {
    let mut out = Levels::default();
    let (mut kept, mut error) = (mesh.indices.len(), 0.0f32);
    let stride = mesh.weights.len() * 4;
    let free = vec![false; mesh.positions.len()];
    let full = Grid::new(&mesh.positions, &mesh.indices);
    let limit = if mesh.walls { WALL_SHARE * wall_m(mesh) } else { f32::INFINITY };
    let open = mesh.walls.then(|| open_edges(&mesh.positions, &mesh.indices));
    for (level, &target) in out.iter_mut().zip(&TARGETS_M) {
        let target = target.min(limit);
        if target <= 0.0 {
            break;
        }
        let indices = meshopt::simplify_with_attributes_and_locks_decoder(
            &mesh.indices,
            &mesh.positions,
            &mesh.attrs,
            &mesh.weights,
            stride,
            &free,
            0,
            target,
            if mesh.lock_borders { meshopt::SimplifyOptions::ErrorAbsolute | meshopt::SimplifyOptions::LockBorder } else { meshopt::SimplifyOptions::ErrorAbsolute },
            None,
        );
        // A level has to be worth its indices.
        if indices.is_empty() || indices.len() * 10 >= kept * 9 {
            continue;
        }
        let coarse = Grid::new(&mesh.positions, &indices);
        let measured = coarse.farthest(&mesh.positions, &mesh.indices).max(full.farthest(&mesh.positions, &indices));
        if measured.max(error) > limit || open.as_ref().is_some_and(|o| !open_edges(&mesh.positions, &indices).is_subset(o)) {
            continue;
        }
        error = error.max(measured);
        kept = indices.len();
        *level = Level { error_m: error, indices };
    }
    out
}

/// Triangles by the cell of a grid, for nearest-surface distances.
struct Grid<'a> {
    positions: &'a [[f32; 3]],
    indices: &'a [u32],
    lo: [f32; 3],
    cell: f32,
    n: [i32; 3],
    cells: Vec<Vec<u32>>,
}

impl<'a> Grid<'a> {
    fn new(positions: &'a [[f32; 3]], indices: &'a [u32]) -> Self {
        let (mut lo, mut hi) = ([f32::INFINITY; 3], [f32::NEG_INFINITY; 3]);
        for &i in indices {
            for a in 0..3 {
                lo[a] = lo[a].min(positions[i as usize][a]);
                hi[a] = hi[a].max(positions[i as usize][a]);
            }
        }
        let size = (0..3).map(|a| hi[a] - lo[a]).fold(1e-4f32, f32::max);
        // Coarse enough that a search a few centimetres out stays short.
        let side = (((indices.len() / 3) as f32).cbrt() * 1.5).clamp(1.0, 24.0);
        let cell = size / side;
        let n: [i32; 3] = std::array::from_fn(|a| (((hi[a] - lo[a]) / cell) as i32 + 1).clamp(1, 25));
        let mut g = Grid { positions, indices, lo, cell, n, cells: vec![Vec::new(); (n[0] * n[1] * n[2]) as usize] };
        for (t, tri) in indices.chunks_exact(3).enumerate() {
            let p = tri.iter().map(|&i| positions[i as usize]);
            let a = g.cell_of(p.clone().fold([f32::INFINITY; 3], |m, v| std::array::from_fn(|k| m[k].min(v[k]))));
            let b = g.cell_of(p.fold([f32::NEG_INFINITY; 3], |m, v| std::array::from_fn(|k| m[k].max(v[k]))));
            for z in a[2]..=b[2] {
                for y in a[1]..=b[1] {
                    for x in a[0]..=b[0] {
                        let at = g.at([x, y, z]);
                        g.cells[at].push(t as u32);
                    }
                }
            }
        }
        g
    }

    fn cell_of(&self, p: [f32; 3]) -> [i32; 3] {
        std::array::from_fn(|a| (((p[a] - self.lo[a]) / self.cell) as i32).clamp(0, self.n[a] - 1))
    }

    fn at(&self, c: [i32; 3]) -> usize {
        ((c[2] * self.n[1] + c[1]) * self.n[0] + c[0]) as usize
    }

    /// The squared distance from `p` to the surface, or any value at most
    /// `enough` once one is found.
    fn distance2(&self, p: [f32; 3], enough: f32) -> f32 {
        let c = self.cell_of(p);
        let mut best = f32::INFINITY;
        for r in 0..self.n.iter().copied().max().unwrap_or(1) {
            for z in (c[2] - r).max(0)..=(c[2] + r).min(self.n[2] - 1) {
                for y in (c[1] - r).max(0)..=(c[1] + r).min(self.n[1] - 1) {
                    let shell = (z - c[2]).abs() == r || (y - c[1]).abs() == r;
                    let step = if shell || r == 0 { 1 } else { 2 * r };
                    let mut x = c[0] - r;
                    while x <= c[0] + r {
                        if x >= 0 && x < self.n[0] {
                            for &t in &self.cells[self.at([x, y, z])] {
                                let v: [[f32; 3]; 3] = std::array::from_fn(|k| self.positions[self.indices[t as usize * 3 + k] as usize]);
                                best = best.min(point_triangle2(p, v));
                                if best <= enough {
                                    return best;
                                }
                            }
                        }
                        x += step;
                    }
                }
            }
            let reached = r as f32 * self.cell;
            if best <= reached * reached {
                break;
            }
        }
        best
    }

    /// The farthest that a corner, an edge midpoint or a centre of `indices`'
    /// triangles lies from this surface.
    fn farthest(&self, positions: &[[f32; 3]], indices: &[u32]) -> f32 {
        let mut worst = 0.0f32;
        for tri in indices.chunks_exact(3) {
            let [a, b, c]: [[f32; 3]; 3] = std::array::from_fn(|k| positions[tri[k] as usize]);
            let mix = |u: f32, v: f32, w: f32| -> [f32; 3] { std::array::from_fn(|k| a[k] * u + b[k] * v + c[k] * w) };
            let t = 1.0 / 3.0;
            for p in [a, b, c, mix(0.5, 0.5, 0.0), mix(0.0, 0.5, 0.5), mix(0.5, 0.0, 0.5), mix(t, t, t)] {
                // A sample that cannot raise the maximum stops at once.
                let d = self.distance2(p, worst);
                worst = worst.max(d);
            }
        }
        worst.sqrt()
    }
}

fn sub(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn dot(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// Squared distance from `p` to a triangle (Ericson's closest point).
fn point_triangle2(p: [f32; 3], [a, b, c]: [[f32; 3]; 3]) -> f32 {
    let (ab, ac, ap) = (sub(b, a), sub(c, a), sub(p, a));
    let near = |v: f32, w: f32| {
        let d: [f32; 3] = std::array::from_fn(|k| ap[k] - ab[k] * v - ac[k] * w);
        dot(d, d)
    };
    let (d1, d2) = (dot(ab, ap), dot(ac, ap));
    if d1 <= 0.0 && d2 <= 0.0 {
        return near(0.0, 0.0);
    }
    let bp = sub(p, b);
    let (d3, d4) = (dot(ab, bp), dot(ac, bp));
    if d3 >= 0.0 && d4 <= d3 {
        return near(1.0, 0.0);
    }
    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        return near(d1 / (d1 - d3).max(1e-30), 0.0);
    }
    let cp = sub(p, c);
    let (d5, d6) = (dot(ab, cp), dot(ac, cp));
    if d6 >= 0.0 && d5 <= d6 {
        return near(0.0, 1.0);
    }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        return near(0.0, d2 / (d2 - d6).max(1e-30));
    }
    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && d4 >= d3 && d5 >= d6 {
        let w = (d4 - d3) / ((d4 - d3) + (d5 - d6)).max(1e-30);
        return near(1.0 - w, w);
    }
    let all = va + vb + vc;
    if all.abs() < 1e-30 {
        return near(0.0, 0.0);
    }
    near(vb / all, vc / all)
}

fn key(mesh: &Mesh) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(VERSION);
    for t in TARGETS_M {
        h.update(t.to_le_bytes());
    }
    for part in [mesh.positions.len(), mesh.weights.len(), mesh.indices.len(), usize::from(mesh.lock_borders)] {
        h.update((part as u64).to_le_bytes());
    }
    if mesh.walls {
        h.update(b"walls");
    }
    for v in mesh.positions.iter().flatten().chain(&mesh.attrs).chain(&mesh.weights) {
        h.update(v.to_bits().to_le_bytes());
    }
    for i in &mesh.indices {
        h.update(i.to_le_bytes());
    }
    h.finalize().into()
}

fn encode(all: &[Levels]) -> Vec<u8> {
    let mut out = Vec::new();
    for level in all.iter().flatten() {
        out.extend(level.error_m.to_bits().to_le_bytes());
        out.extend((level.indices.len() as u32).to_le_bytes());
        for i in &level.indices {
            out.extend(i.to_le_bytes());
        }
    }
    let sum: [u8; 32] = Sha256::digest(&out).into();
    out.extend(sum);
    out
}

fn decode(data: &[u8], count: usize) -> Option<Vec<Levels>> {
    let (body, sum) = data.split_at_checked(data.len().checked_sub(32)?)?;
    let now: [u8; 32] = Sha256::digest(body).into();
    if now != sum {
        return None;
    }
    let mut words = body.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]));
    let mut out = vec![Levels::default(); count];
    for level in out.iter_mut().flatten() {
        level.error_m = f32::from_bits(words.next()?);
        let n = words.next()? as usize;
        level.indices = words.by_ref().take(n).collect();
        if level.indices.len() != n {
            return None;
        }
    }
    words.next().is_none().then_some(out)
}

/// A right-handed frame at a mesh's first vertex, its axes toward the vertices
/// `i` and `j`; none where those three are in a line.
fn frame(mesh: &Mesh, i: usize, j: usize) -> Option<[[f32; 3]; 3]> {
    let o = mesh.positions[0];
    let unit = |v: [f32; 3]| {
        let l = dot(v, v).sqrt();
        (l > 1e-5).then(|| v.map(|x| x / l))
    };
    let x = unit(sub(mesh.positions[i], o))?;
    let v = sub(mesh.positions[j], o);
    let along = dot(v, x);
    let y = unit(std::array::from_fn(|k| v[k] - x[k] * along))?;
    let z = [x[1] * y[2] - x[2] * y[1], x[2] * y[0] - x[0] * y[2], x[0] * y[1] - x[1] * y[0]];
    Some([x, y, z])
}

fn in_frame(f: &[[f32; 3]; 3], v: [f32; 3]) -> [f32; 3] {
    std::array::from_fn(|k| dot(f[k], v))
}

/// What copies of one shape have to agree on to the bit: the triangles and
/// whatever a turn does not change.
fn shape_key(mesh: &Mesh) -> [u8; 32] {
    let mut h = Sha256::new();
    for part in [mesh.positions.len(), mesh.weights.len(), mesh.indices.len(), usize::from(mesh.lock_borders)] {
        h.update((part as u64).to_le_bytes());
    }
    for i in &mesh.indices {
        h.update(i.to_le_bytes());
    }
    if mesh.walls {
        h.update(b"walls");
    }
    let stride = mesh.weights.len().max(1);
    for v in mesh.attrs.chunks(stride).flat_map(|v| v.get(3..).unwrap_or_default()) {
        h.update(v.to_bits().to_le_bytes());
    }
    h.finalize().into()
}

/// A mesh to build, with what a copy of it is compared against.
struct Shape {
    mesh: usize,
    axes: Option<(usize, usize, [[f32; 3]; 3])>,
}

impl Shape {
    fn new(meshes: &[Mesh], mesh: usize) -> Self {
        let m = &meshes[mesh];
        let o = m.positions[0];
        let far = |score: &dyn Fn([f32; 3]) -> f32| {
            (0..m.positions.len()).max_by(|&a, &b| score(sub(m.positions[a], o)).total_cmp(&score(sub(m.positions[b], o)))).unwrap_or(0)
        };
        let i = far(&|v| dot(v, v));
        let e = sub(m.positions[i], o);
        let j = far(&|v| dot(v, v) - dot(v, e) * dot(v, e) / dot(e, e).max(1e-12));
        Shape { mesh, axes: frame(m, i, j).map(|f| (i, j, f)) }
    }

    /// How far `copy` is from this shape moved onto it, or none if it is another.
    fn apart(&self, meshes: &[Mesh], copy: &Mesh) -> Option<f32> {
        let m = &meshes[self.mesh];
        if m.positions == copy.positions && m.attrs == copy.attrs {
            return Some(0.0);
        }
        let (i, j, ours) = self.axes.as_ref()?;
        let theirs = frame(copy, *i, *j)?;
        let stride = m.weights.len().max(1);
        let mut worst = 0.0f32;
        for (v, (&a, &b)) in m.positions.iter().zip(&copy.positions).enumerate() {
            let d = sub(in_frame(ours, sub(a, m.positions[0])), in_frame(&theirs, sub(b, copy.positions[0])));
            worst = worst.max(dot(d, d));
            if worst > SAME_M * SAME_M {
                return None;
            }
            if stride >= 3 {
                let n = |mesh: &Mesh| std::array::from_fn(|k| mesh.attrs[v * stride + k]);
                let d = sub(in_frame(ours, n(m)), in_frame(&theirs, n(copy)));
                if dot(d, d) > 0.05 * 0.05 {
                    return None;
                }
            }
        }
        Some(worst.sqrt())
    }
}

/// The levels of every mesh, in order. Copies of one shape are built once (a
/// copy's errors have its distance from the built one added); with a
/// directory the set is read from, or written to, one file named by the
/// meshes' contents.
pub fn all(meshes: &[Mesh], dir: Option<&Path>) -> (Vec<Levels>, usize) {
    let mut alike: HashMap<[u8; 32], Vec<usize>> = HashMap::new();
    let (mut shapes, mut slot) = (Vec::<Shape>::new(), Vec::with_capacity(meshes.len()));
    for (i, m) in meshes.iter().enumerate() {
        let same = alike.entry(shape_key(m)).or_default();
        let found = same.iter().find_map(|&s| shapes[s].apart(meshes, m).map(|d| (s, d)));
        slot.push(found.unwrap_or_else(|| {
            same.push(shapes.len());
            shapes.push(Shape::new(meshes, i));
            (shapes.len() - 1, 0.0)
        }));
    }
    let unique: Vec<usize> = shapes.iter().map(|s| s.mesh).collect();
    let file = dir.map(|d| {
        let mut h = Sha256::new();
        for &i in &unique {
            h.update(key(&meshes[i]));
        }
        let name: String = h.finalize()[..16].iter().map(|b| format!("{b:02x}")).collect();
        d.join(format!("model-lods-{name}.bin"))
    });
    let built = file
        .as_ref()
        .and_then(|f| std::fs::read(f).ok())
        .and_then(|d| decode(&d, unique.len()))
        .unwrap_or_else(|| {
            let threads = std::thread::available_parallelism().map_or(1, |n| n.get());
            let mut built = vec![Levels::default(); unique.len()];
            let chunk = unique.len().div_ceil(threads * 8).max(1);
            let work = std::sync::Mutex::new(built.chunks_mut(chunk).zip(unique.chunks(chunk)));
            std::thread::scope(|s| {
                for _ in 0..threads {
                    s.spawn(|| {
                        loop {
                            let Some((out, at)) = work.lock().unwrap().next() else { break };
                            for (o, &i) in out.iter_mut().zip(at) {
                                *o = build(&meshes[i]);
                            }
                        }
                    });
                }
            });
            drop(work);
            if let Some(f) = &file {
                let write = || -> std::io::Result<()> {
                    std::fs::create_dir_all(f.parent().unwrap_or(Path::new(".")))?;
                    let part = f.with_extension(format!("part-{}", std::process::id()));
                    std::fs::write(&part, encode(&built))?;
                    std::fs::rename(&part, f)
                };
                if let Err(e) = write() {
                    eprintln!("model lods: not cached: {e}");
                }
            }
            built
        });
    // (a copy's distance from the built shape counts against its walls too)
    let mut limits: HashMap<usize, f32> = HashMap::new();
    let levels = slot
        .into_iter()
        .map(|(s, apart)| {
            let mut levels = built[s].clone();
            levels.iter_mut().filter(|l| !l.indices.is_empty()).for_each(|l| l.error_m += apart);
            let shape = &meshes[unique[s]];
            if shape.walls && apart > 0.0 {
                let limit = *limits.entry(s).or_insert_with(|| WALL_SHARE * wall_m(shape));
                levels.iter_mut().filter(|l| l.error_m > limit).for_each(|l| *l = Level::default());
            }
            levels
        })
        .collect();
    (levels, unique.len())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A closed ball of radius `r` metres.
    fn ball(r: f32, rings: u32, segs: u32) -> Mesh {
        let mut positions = vec![[0.0, r, 0.0]];
        for i in 1..rings {
            let phi = i as f32 / rings as f32 * std::f32::consts::PI;
            for s in 0..segs {
                let t = s as f32 / segs as f32 * std::f32::consts::TAU;
                positions.push([r * phi.sin() * t.cos(), r * phi.cos(), r * phi.sin() * t.sin()]);
            }
        }
        positions.push([0.0, -r, 0.0]);
        let (last, at) = (positions.len() as u32 - 1, |i: u32, s: u32| 1 + (i - 1) * segs + s % segs);
        let mut indices = Vec::new();
        for s in 0..segs {
            indices.extend([0, at(1, s + 1), at(1, s)]);
            indices.extend([last, at(rings - 1, s), at(rings - 1, s + 1)]);
            for i in 1..rings - 1 {
                indices.extend([at(i, s), at(i, s + 1), at(i + 1, s), at(i, s + 1), at(i + 1, s + 1), at(i + 1, s)]);
            }
        }
        let attrs = positions.iter().flat_map(|p| p.map(|v| v / r)).collect();
        Mesh { positions, attrs, weights: vec![0.05 * r; 3], indices, lock_borders: true, walls: false }
    }

    /// A closed glass shell of radius `r` with a wall `t` thick: two balls,
    /// the inner one wound inward.
    fn shell(r: f32, t: f32) -> Mesh {
        let (mut outer, inner) = (ball(r, 24, 36), ball(r - t, 24, 36));
        let base = outer.positions.len() as u32;
        outer.positions.extend(&inner.positions);
        outer.attrs.extend(inner.attrs.iter().map(|v| -v));
        outer.indices.extend(inner.indices.chunks_exact(3).flat_map(|t| [base + t[0], base + t[2], base + t[1]]));
        outer.walls = true;
        outer
    }

    #[test]
    fn model_lods_walls_stay_apart_and_shells_closed() {
        // thick enough for levels, thinner than the coarse targets
        let mesh = shell(0.1, 0.012);
        let t = wall_m(&mesh);
        assert!((t - 0.012).abs() < 0.002, "{t}");
        let levels = build(&mesh);
        let made: Vec<&Level> = levels.iter().filter(|l| !l.indices.is_empty()).collect();
        println!("wall {t}: {:?}", made.iter().map(|l| (l.indices.len() / 3, l.error_m)).collect::<Vec<_>>());
        assert!(!made.is_empty());
        for l in made {
            assert!(l.error_m <= WALL_SHARE * t, "{} of {t}", l.error_m);
            assert!(open_edges(&mesh.positions, &l.indices).is_empty());
            // no vertex of one wall reaches the other's side of the gap
            let split = mesh.positions.len() / 2;
            let radius = |i: u32| dot(mesh.positions[i as usize], mesh.positions[i as usize]).sqrt();
            assert!(l.indices.chunks_exact(3).all(|tri| tri.iter().all(|&i| (i as usize) < split) || tri.iter().all(|&i| i as usize >= split)));
            assert!(l.indices.iter().all(|&i| if (i as usize) < split { radius(i) > 0.1 - 0.5 * t } else { radius(i) < 0.1 - 0.5 * t }));
        }
        // walls a fiftieth of a millimetre apart leave nothing to simplify
        assert!(build(&shell(0.1, 0.000_02)).iter().all(|l| l.indices.is_empty()));
        // a single ball's only "wall" is across it: more than its radius
        assert!(wall_m(&ball(0.1, 16, 24)) > 0.1);
    }

    /// The edges only one triangle has, by the two corners' places.
    fn border(positions: &[[f32; 3]], indices: &[u32]) -> std::collections::BTreeSet<[[u32; 3]; 2]> {
        let mut seen = std::collections::BTreeMap::new();
        for t in indices.chunks_exact(3) {
            for k in 0..3 {
                let mut e = [t[k], t[(k + 1) % 3]].map(|i| positions[i as usize].map(f32::to_bits));
                e.sort();
                *seen.entry(e).or_insert(0) += 1;
            }
        }
        seen.into_iter().filter(|&(_, n)| n == 1).map(|(e, _)| e).collect()
    }

    #[test]
    fn model_lods_two_parts_of_one_ball_keep_their_shared_edge() {
        // the upper and the lower half as two meshes, as two materials split an object
        let whole = ball(0.15, 32, 48);
        for upper in [true, false] {
            let indices = whole.indices.chunks_exact(3).filter(|t| (t.iter().map(|&i| whole.positions[i as usize][1]).sum::<f32>() > 0.0) == upper).flatten().copied().collect();
            let part = Mesh { positions: whole.positions.clone(), attrs: whole.attrs.clone(), weights: whole.weights.clone(), indices, lock_borders: true, walls: false };
            let full = border(&part.positions, &part.indices);
            assert!(!full.is_empty());
            let levels = build(&part);
            assert!(levels.iter().any(|l| !l.indices.is_empty()));
            for l in levels.iter().filter(|l| !l.indices.is_empty()) {
                assert_eq!(border(&part.positions, &l.indices), full);
            }
        }
    }

    #[test]
    fn model_lods_moved_and_turned_copies_are_built_once() {
        let a = ball(0.1, 16, 24);
        let turn = |p: [f32; 3]| [p[2] * 0.6 + p[0] * 0.8, p[1], p[2] * 0.8 - p[0] * 0.6];
        let mut b = ball(0.1, 16, 24);
        b.positions = b.positions.iter().map(|&p| turn(p).map(|v| (v + 2000.0) - 2000.0)).collect();
        b.attrs = b.attrs.chunks(3).flat_map(|n| turn([n[0], n[1], n[2]])).collect();
        let apart = Shape::new(std::slice::from_ref(&a), 0).apart(std::slice::from_ref(&a), &b).expect("one shape");
        assert!(apart < 0.0005, "{apart}");
        let (both, built) = all(&[a, b, ball(0.11, 16, 24)], None);
        assert_eq!(built, 2);
        for k in 0..LEVELS {
            assert_eq!(both[0][k].indices, both[1][k].indices);
            assert!(both[0][k].indices.is_empty() || both[1][k].error_m >= both[0][k].error_m);
        }
        assert!(Shape::new(&[ball(0.1, 16, 24)], 0).apart(&[ball(0.1, 16, 24)], &ball(0.11, 16, 24)).is_none());
    }

    #[test]
    fn model_lods_levels_shrink_measure_their_error_and_repeat() {
        let mesh = ball(0.15, 32, 48);
        let start = std::time::Instant::now();
        let levels = build(&mesh);
        println!("{} triangles in {:?}: {:?}", mesh.indices.len() / 3, start.elapsed(), levels.each_ref().map(|l| (l.indices.len() / 3, l.error_m)));
        assert_eq!(levels, build(&mesh), "the same bytes");
        let mut kept = mesh.indices.len();
        let mut error = 0.0;
        let mut count = 0;
        for l in levels.iter().filter(|l| !l.indices.is_empty()) {
            assert!(l.indices.len() < kept && l.indices.len() % 3 == 0);
            assert!(l.indices.iter().all(|&i| (i as usize) < mesh.positions.len()));
            // no vertex of the full ball is farther than the stated error
            let grid = Grid::new(&mesh.positions, &l.indices);
            let brute = mesh.positions.iter().fold(0.0f32, |m, &p| {
                m.max(l.indices.chunks_exact(3).fold(f32::INFINITY, |n, t| {
                    n.min(point_triangle2(p, std::array::from_fn(|k| mesh.positions[t[k] as usize])))
                }))
            });
            assert!(brute.sqrt() <= l.error_m + 1e-6, "{} > {}", brute.sqrt(), l.error_m);
            assert!(grid.farthest(&mesh.positions, &mesh.indices) <= l.error_m + 1e-6);
            assert!(l.error_m >= error && l.error_m < 0.15);
            (kept, error, count) = (l.indices.len(), l.error_m, count + 1);
        }
        assert!(count >= 2, "a fine ball has levels: {count}");
    }

    #[test]
    fn model_lods_cache_reads_back_and_refuses_damage() {
        let dir = std::env::temp_dir().join(format!("eo-model-lods-{}", std::process::id()));
        let meshes = [ball(0.1, 16, 24), ball(0.1, 16, 24), ball(0.2, 16, 24)];
        let cold = all(&meshes, Some(&dir)).0;
        assert_eq!(cold[0], cold[1]);
        assert_eq!(cold, all(&meshes, None).0);
        let file = std::fs::read_dir(&dir).unwrap().next().unwrap().unwrap().path();
        let data = std::fs::read(&file).unwrap();
        assert_eq!(decode(&data, 2).unwrap()[0], cold[0]);
        assert_eq!(all(&meshes, Some(&dir)).0, cold);
        let mut bad = data.clone();
        bad[4] ^= 1;
        assert!(decode(&bad, 2).is_none());
        std::fs::write(&file, &bad).unwrap();
        assert_eq!(all(&meshes, Some(&dir)).0, cold, "damage is rebuilt");
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
