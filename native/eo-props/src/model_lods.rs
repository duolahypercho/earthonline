//! `--model-lods`: coarser index ranges over a Model mesh's own vertices.
//!
//! meshoptimizer's quadric simplification (`meshopt` 0.7, the crate
//! `auto_lod.rs` uses), one run a target from the full mesh, on one thread a
//! mesh: the same bytes every time. Each level carries the distance measured
//! between its surface and the full one (not the simplifier's own estimate),
//! and the renderer chooses a level by that number.

use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::path::Path;

/// The simplifier's error budget for each level, metres.
pub const TARGETS_M: [f32; 3] = [0.0026, 0.0086, 0.029];
const VERSION: &[u8] = b"model-lods 1, meshopt 0.7.0";

pub struct Mesh {
    /// Metres, about an origin of the mesh's own.
    pub positions: Vec<[f32; 3]>,
    /// `weights.len()` numbers a vertex.
    pub attrs: Vec<f32>,
    pub weights: Vec<f32>,
    pub indices: Vec<u32>,
}

/// A level; empty indices: this mesh has none here.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Level {
    pub error_m: f32,
    pub indices: Vec<u32>,
}

pub type Levels = [Level; 3];

pub fn build(mesh: &Mesh) -> Levels {
    let mut out = Levels::default();
    let (mut kept, mut error) = (mesh.indices.len(), 0.0f32);
    let stride = mesh.weights.len() * 4;
    let free = vec![false; mesh.positions.len()];
    let full = Grid::new(&mesh.positions, &mesh.indices);
    for (level, &target) in out.iter_mut().zip(&TARGETS_M) {
        let indices = meshopt::simplify_with_attributes_and_locks_decoder(
            &mesh.indices,
            &mesh.positions,
            &mesh.attrs,
            &mesh.weights,
            stride,
            &free,
            0,
            target,
            meshopt::SimplifyOptions::ErrorAbsolute,
            None,
        );
        // A level has to be worth its indices.
        if indices.is_empty() || indices.len() * 10 >= kept * 9 {
            continue;
        }
        let coarse = Grid::new(&mesh.positions, &indices);
        error = error.max(coarse.farthest(&mesh.positions, &mesh.indices)).max(full.farthest(&mesh.positions, &indices));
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
    for part in [mesh.positions.len(), mesh.weights.len(), mesh.indices.len()] {
        h.update((part as u64).to_le_bytes());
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

/// The levels of every mesh, in order. Equal meshes are built once; with a
/// directory the set is read from, or written to, one file named by the
/// meshes' contents.
pub fn all(meshes: &[Mesh], dir: Option<&Path>) -> Vec<Levels> {
    let keys: Vec<[u8; 32]> = meshes.iter().map(key).collect();
    let mut first: HashMap<[u8; 32], usize> = HashMap::new();
    let mut unique = Vec::new();
    let slot: Vec<usize> = keys
        .iter()
        .enumerate()
        .map(|(i, k)| {
            *first.entry(*k).or_insert_with(|| {
                unique.push(i);
                unique.len() - 1
            })
        })
        .collect();
    let file = dir.map(|d| {
        let mut h = Sha256::new();
        for &i in &unique {
            h.update(keys[i]);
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
    slot.into_iter().map(|s| built[s].clone()).collect()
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
        Mesh { positions, attrs, weights: vec![0.05 * r; 3], indices }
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
        let cold = all(&meshes, Some(&dir));
        assert_eq!(cold[0], cold[1]);
        assert_eq!(cold, all(&meshes, None));
        let file = std::fs::read_dir(&dir).unwrap().next().unwrap().unwrap().path();
        let data = std::fs::read(&file).unwrap();
        assert_eq!(decode(&data, 2).unwrap()[0], cold[0]);
        assert_eq!(all(&meshes, Some(&dir)), cold);
        let mut bad = data.clone();
        bad[4] ^= 1;
        assert!(decode(&bad, 2).is_none());
        std::fs::write(&file, &bad).unwrap();
        assert_eq!(all(&meshes, Some(&dir)), cold, "damage is rebuilt");
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
