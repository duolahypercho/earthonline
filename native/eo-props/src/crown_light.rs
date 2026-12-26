//! (`--leaf-light`) How much of the sky and of the ground a leaf inside a crown still sees.
//!
//! One rule for every tree and shrub, whatever made its mesh: the one-sided leaf area of the
//! mesh is laid into a grid as a leaf area density, and light falls off through it as
//! `exp(-G * area met)` (Beer-Lambert through a canopy, Monsi and Saeki 1953; G = 0.5 is the
//! projection of leaves that face every way: the spherical leaf angle distribution of Campbell and
//! Norman 1998, An Introduction to Environmental Biophysics, chapter 15). Nothing here is
//! light or colour: it is a property of where the leaves are, the shader multiplies the sky it
//! really has by it.
//!
//! The grid is made once per tree, from its closest level, and read by all of its levels and by
//! its distant picture. So a leaf's share of the sky cannot jump where one level takes over from
//! another.
//!
//! Not in it: light passed on from leaf to leaf (the shader has the leaf's colour and does that
//! per channel, [`scattered`]), and clumping finer than a cell, which lets a little more light
//! through real crowns than this.

use crate::eztree::EzMesh;
use std::sync::atomic::{AtomicBool, Ordering};

static ENABLED: AtomicBool = AtomicBool::new(false);

/// (`--leaf-light`, off by default) Set with the command line, before the trees are cooked.
pub fn set_enabled(on: bool) {
    ENABLED.store(on, Ordering::Relaxed);
}

pub fn enabled() -> bool {
    ENABLED.load(Ordering::Relaxed)
}

/// Leaves facing every way: half of their area across any ray.
pub const G: f32 = 0.5;
/// The grid's cell, m: about a leafy shoot, so gaps between shoots stay gaps.
const CELL: f32 = 0.30;
/// Rays over each hemisphere, cosine-weighted.
const RAYS: usize = 24;
/// Cells a side of [`Table`].
pub const TABLE_N: usize = 8;

type V = [f32; 3];

/// A tree's leaf area density and, at each of its nodes, the share of the sky and of the ground seen.
#[derive(Clone, Debug)]
pub struct CrownLight {
    origin: V,
    n: [usize; 3],
    cell: f32,
    /// m^2 of leaf (one side) per m^3, a value per cell.
    lad: Vec<f32>,
    /// Sky and ground, 0 to 1, a pair per cell.
    seen: Vec<[f32; 2]>,
    /// The leaves' box.
    lo: V,
    hi: V,
    /// The leaf area laid in, m^2.
    pub leaf_m2: f32,
}

/// The same light for a tree seen from afar, on [`TABLE_N`]^3 cells over the leaves' box: what its
/// distant picture reads (eo-render tree_impostors.wgsl `TiLight`, the same layout).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Table {
    /// The box's low corner; w the leaves' optical depth a metre, `G` times the area density over
    /// the ellipsoid in the box.
    pub lo: [f32; 4],
    /// The box's size (x 0: no table); w free.
    pub size: [f32; 4],
    /// Sky then ground, 0 to 255, x fastest.
    pub cells: [[u8; 2]; TABLE_N * TABLE_N * TABLE_N],
}

/// A mean share seen through a crown whose leaves pass on `omega` (reflected plus transmitted) of
/// what falls on them: the depth counts less by `sqrt(1 - omega)` (Goudriaan 1977; Campbell and
/// Norman 1998, chapter 15). The shader does the same per channel.
pub fn scattered(seen: f32, omega: f32) -> f32 {
    seen.max(1e-4).powf((1.0 - omega.clamp(0.0, 1.0)).sqrt())
}

impl Table {
    /// A tree without a table: its distant picture is lit as before.
    pub const NONE: Table = Table { lo: [0.0; 4], size: [0.0; 4], cells: [[0; 2]; TABLE_N * TABLE_N * TABLE_N] };
    pub const BYTES: usize = 32 + 2 * TABLE_N * TABLE_N * TABLE_N;

    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out: Vec<u8> = self.lo.iter().chain(&self.size).flat_map(|v| v.to_le_bytes()).collect();
        out.extend(self.cells.iter().flatten());
        out
    }

    pub fn from_bytes(b: &[u8]) -> Option<Self> {
        (b.len() == Self::BYTES).then(|| {
            let f = |k: usize| f32::from_le_bytes([b[4 * k], b[4 * k + 1], b[4 * k + 2], b[4 * k + 3]]);
            Table { lo: std::array::from_fn(f), size: std::array::from_fn(|k| f(k + 4)), cells: std::array::from_fn(|i| [b[32 + 2 * i], b[33 + 2 * i]]) }
        })
    }

    /// What the shader reads at `p` (tree_impostors.wgsl `ti_seen`).
    pub fn seen(&self, p: V) -> [f32; 2] {
        let f: V = std::array::from_fn(|k| ((p[k] - self.lo[k]) / self.size[k] * TABLE_N as f32 - 0.5).clamp(0.0, TABLE_N as f32 - 1.0));
        let b = f.map(|v| (v as usize).min(TABLE_N - 2));
        let mut out = [0.0; 2];
        for c in 0..8 {
            let (mut w, mut i) = (1.0, 0);
            for k in (0..3).rev() {
                let up = c >> k & 1;
                w *= if up == 1 { f[k] - b[k] as f32 } else { 1.0 - (f[k] - b[k] as f32) };
                i = i * TABLE_N + b[k] + up;
            }
            for j in 0..2 {
                out[j] += w * self.cells[i][j] as f32 / 255.0;
            }
        }
        out
    }
}

/// A survey tree's, from its closest level: the one all its levels and its distant picture read.
/// It holds the species' measured leaf area where that is what is drawn (`--measured-leaves`).
pub fn of_survey(row: usize, closest: &EzMesh) -> Option<CrownLight> {
    match crate::survey_models::leaf_area(row) {
        Some(m2) => CrownLight::of_area(closest, m2),
        None => CrownLight::new(closest, 1.0),
    }
}

/// The one-sided area of the mesh's leaf triangles, m^2.
pub fn leaf_area(mesh: &EzMesh) -> f32 {
    let one = |t: &[u32]| {
        let p: [V; 3] = std::array::from_fn(|k| mesh.positions[t[k] as usize]);
        half_cross(p)
    };
    mesh.indices.chunks_exact(3).filter(|t| t.iter().all(|&i| mesh.part.get(i as usize) == Some(&1))).map(one).sum()
}

fn half_cross(p: [V; 3]) -> f32 {
    let e: [V; 2] = std::array::from_fn(|j| std::array::from_fn(|k| p[j + 1][k] - p[0][k]));
    let c = [e[0][1] * e[1][2] - e[0][2] * e[1][1], e[0][2] * e[1][0] - e[0][0] * e[1][2], e[0][0] * e[1][1] - e[0][1] * e[1][0]];
    0.5 * c.iter().map(|x| x * x).sum::<f32>().sqrt()
}

impl CrownLight {
    /// From the leaves of `mesh`, whose one-sided area is known (`m2`): the triangles say where it
    /// is, whatever share of each a cut-out leaves standing.
    pub fn of_area(mesh: &EzMesh, m2: f32) -> Option<Self> {
        let drawn = leaf_area(mesh);
        (drawn > 0.0).then(|| Self::new(mesh, m2 / drawn)).flatten()
    }

    /// From the leaves of `mesh` (`part` 1), `cover` the share of a leaf triangle that is leaf (1
    /// for modelled blades, the picture's covered share for a cut-out card). None without leaves.
    pub fn new(mesh: &EzMesh, cover: f32) -> Option<Self> {
        Self::with_cell(mesh, cover, CELL)
    }

    fn with_cell(mesh: &EzMesh, cover: f32, cell: f32) -> Option<Self> {
        let leaf = |t: &&[u32]| t.iter().all(|&i| mesh.part.get(i as usize) == Some(&1));
        let (mut lo, mut hi) = ([f32::MAX; 3], [f32::MIN; 3]);
        for t in mesh.indices.chunks_exact(3).filter(leaf) {
            for &i in t {
                for k in 0..3 {
                    lo[k] = lo[k].min(mesh.positions[i as usize][k]);
                    hi[k] = hi[k].max(mesh.positions[i as usize][k]);
                }
            }
        }
        if lo[0] > hi[0] {
            return None;
        }
        let origin = lo.map(|v| v - 1.5 * cell);
        let n: [usize; 3] = std::array::from_fn(|k| ((hi[k] - lo[k]) / cell).ceil() as usize + 3);
        let mut out = Self { origin, n, cell, lad: vec![0.0; n[0] * n[1] * n[2]], seen: Vec::new(), lo, hi, leaf_m2: 0.0 };
        for t in mesh.indices.chunks_exact(3).filter(leaf) {
            let p: [V; 3] = std::array::from_fn(|k| mesh.positions[t[k] as usize]);
            out.lay(p, cover);
        }
        let per_m3 = (cell * cell * cell).recip();
        out.lad.iter_mut().for_each(|a| *a *= per_m3);
        out.seen = out.look();
        Some(out)
    }

    /// A triangle's area over the cells it crosses, split until its parts are smaller than one.
    fn lay(&mut self, p: [V; 3], cover: f32) {
        let mid = |a: V, b: V| -> V { std::array::from_fn(|k| 0.5 * (a[k] + b[k])) };
        let d = |a: V, b: V| (0..3).map(|k| (a[k] - b[k]).powi(2)).sum::<f32>();
        if d(p[0], p[1]).max(d(p[1], p[2])).max(d(p[2], p[0])) > (0.7 * self.cell).powi(2) {
            let m = [mid(p[0], p[1]), mid(p[1], p[2]), mid(p[2], p[0])];
            for q in [[p[0], m[0], m[2]], [m[0], p[1], m[1]], [m[2], m[1], p[2]], m] {
                self.lay(q, cover);
            }
            return;
        }
        let area = half_cross(p) * cover;
        self.leaf_m2 += area;
        let g: V = std::array::from_fn(|k| (p[0][k] + p[1][k] + p[2][k]) / 3.0);
        for (i, w) in self.around(g) {
            self.lad[i] += area * w;
        }
    }

    /// The eight cells whose middles surround `p`, and each one's weight.
    fn around(&self, p: V) -> [(usize, f32); 8] {
        let f: V = std::array::from_fn(|k| ((p[k] - self.origin[k]) / self.cell - 0.5).clamp(0.0, (self.n[k] - 1) as f32 - 1e-3));
        let b = f.map(|v| v as usize);
        std::array::from_fn(|c| {
            let (mut i, mut w) = ([0usize; 3], 1.0);
            for k in 0..3 {
                let up = c >> k & 1;
                i[k] = b[k] + up;
                w *= if up == 1 { f[k] - b[k] as f32 } else { 1.0 - (f[k] - b[k] as f32) };
            }
            (i[0] + self.n[0] * (i[1] + self.n[1] * i[2]), w)
        })
    }

    fn density(&self, p: V) -> f32 {
        let i: [f32; 3] = std::array::from_fn(|k| (p[k] - self.origin[k]) / self.cell);
        if (0..3).any(|k| i[k] < 0.0 || i[k] >= self.n[k] as f32) {
            return 0.0;
        }
        self.lad[i[0] as usize + self.n[0] * (i[1] as usize + self.n[1] * i[2] as usize)]
    }

    /// The leaf area met from `p` along `d` to the crown's edge, m^2 of leaf per m^2 of beam cross
    /// section (times [`G`]).
    pub fn depth(&self, p: V, d: V) -> f32 {
        let step = 0.5 * self.cell;
        let far = self.cell * (self.n.iter().map(|&n| (n * n) as f32).sum::<f32>()).sqrt();
        let (mut s, mut tau) = (0.5 * step, 0.0);
        while s < far && tau < 9.0 {
            let q: V = std::array::from_fn(|k| p[k] + d[k] * s);
            if (0..3).any(|k| {
                let i = (q[k] - self.origin[k]) / self.cell;
                (i < 0.0 && d[k] <= 0.0) || (i >= self.n[k] as f32 && d[k] >= 0.0)
            }) {
                break;
            }
            tau += G * self.density(q) * step;
            s += step;
        }
        tau
    }

    fn look(&self) -> Vec<[f32; 2]> {
        // a Fibonacci spiral, cosine-weighted about the vertical
        let rays: Vec<V> = (0..RAYS).map(|i| {
            let u = (i as f32 + 0.5) / RAYS as f32;
            let (s, c) = (i as f32 * 2.399_963_2).sin_cos();
            [u.sqrt() * c, (1.0 - u).sqrt(), u.sqrt() * s]
        }).collect();
        let mut out = vec![[0.0f32; 2]; self.lad.len()];
        let threads = std::thread::available_parallelism().map_or(4, |p| p.get()).clamp(1, 8);
        let part = self.lad.len().div_ceil(threads);
        std::thread::scope(|s| {
            for (t, cells) in out.chunks_mut(part).enumerate() {
                let rays = &rays;
                s.spawn(move || {
                    for (j, cell) in cells.iter_mut().enumerate() {
                        let i = t * part + j;
                        let at = [i % self.n[0], i / self.n[0] % self.n[1], i / self.n[0] / self.n[1]];
                        let p: V = std::array::from_fn(|k| self.origin[k] + (at[k] as f32 + 0.5) * self.cell);
                        *cell = [1.0f32, -1.0].map(|up| rays.iter().map(|d| (-self.depth(p, [d[0], up * d[1], d[2]])).exp()).sum::<f32>() / RAYS as f32);
                    }
                });
            }
        });
        out
    }

    /// The share of the sky and of the ground seen at `p`, without the light leaves pass on.
    pub fn seen(&self, p: V) -> [f32; 2] {
        self.around(p).iter().fold([0.0; 2], |a, &(i, w)| [a[0] + w * self.seen[i][0], a[1] + w * self.seen[i][1]])
    }

    /// This light on the coarse cells a distant picture reads, each the mean of eight points in it.
    pub fn table(&self) -> Table {
        let size: V = std::array::from_fn(|k| (self.hi[k] - self.lo[k]).max(1e-3));
        let ellipsoid = std::f32::consts::PI / 6.0 * size[0] * size[1] * size[2];
        let mut t = Table { lo: [self.lo[0], self.lo[1], self.lo[2], G * self.leaf_m2 / ellipsoid], size: [size[0], size[1], size[2], 0.0], cells: [[0; 2]; TABLE_N * TABLE_N * TABLE_N] };
        for (i, c) in t.cells.iter_mut().enumerate() {
            let at = [i % TABLE_N, i / TABLE_N % TABLE_N, i / TABLE_N / TABLE_N];
            let mut sum = [0.0f32; 2];
            for s in 0..8 {
                let p: V = std::array::from_fn(|k| self.lo[k] + size[k] * (at[k] as f32 + 0.25 + 0.5 * (s >> k & 1) as f32) / TABLE_N as f32);
                let v = self.seen(p);
                sum = [sum[0] + v[0] / 8.0, sum[1] + v[1] / 8.0];
            }
            *c = sum.map(|v| (v.clamp(0.0, 1.0) * 255.0).round() as u8);
        }
        t
    }

    /// `seen` as the vertex carries it: 1 to 127 (0 is a vertex with no such value).
    pub fn packed(&self, p: V) -> [u8; 2] {
        self.seen(p).map(|v| (v.clamp(0.0, 1.0) * 126.0).round() as u8 + 1)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Level leaves of 5 cm in a box, `lai` m^2 of leaf over each m^2 of ground.
    fn hedge(size: V, lai: f32) -> EzMesh {
        let mut m = EzMesh::default();
        let (s, mut h) = (0.05f32, 0x9e37_79b9u32);
        let mut rand = || {
            h ^= h << 13;
            h ^= h >> 17;
            h ^= h << 5;
            h as f32 / u32::MAX as f32
        };
        for _ in 0..(lai * size[0] * size[2] / (s * s)) as usize {
            let p = [rand() * size[0], rand() * size[1], rand() * size[2]];
            let k = m.positions.len() as u32;
            for (x, z) in [(0., 0.), (s, 0.), (s, s), (0., s)] {
                m.positions.push([p[0] + x, p[1], p[2] + z]);
                m.part.push(1);
            }
            m.indices.extend([k, k + 1, k + 2, k, k + 2, k + 3]);
        }
        m
    }

    /// 2 E3(x): what is left of an even sky under a flat layer of optical depth x.
    fn under_layer(x: f32) -> f32 {
        let n = 20_000;
        (0..n).map(|i| {
            let mu = (i as f32 + 0.5) / n as f32;
            2.0 * mu * (-x / mu).exp() / n as f32
        }).sum()
    }

    #[test]
    fn light_falls_as_the_published_law_through_an_even_layer() {
        let (size, lai) = ([14.0, 2.0, 14.0], 3.0);
        let c = CrownLight::new(&hedge(size, lai), 1.0).unwrap();
        assert!((c.leaf_m2 / (lai * size[0] * size[2]) - 1.0).abs() < 0.02, "leaf area kept: {}", c.leaf_m2);
        for depth in [0.5f32, 1.0, 1.5] {
            let above = depth / size[1] * lai;
            let (want, got) = (under_layer(G * above), c.seen([7.0, size[1] - depth, 7.0])[0]);
            assert!((got - want).abs() < 0.03, "{depth} m down: {got} seen, {want} by the law");
        }
    }

    #[test]
    fn the_middle_is_dark_the_shell_is_light_and_cards_count_by_their_cover() {
        let m = hedge([4.0, 4.0, 4.0], 6.0);
        let c = CrownLight::new(&m, 1.0).unwrap();
        let (top, mid, low) = (c.seen([2.0, 4.0 + CELL, 2.0]), c.seen([2.0, 2.0, 2.0]), c.seen([2.0, -CELL, 2.0]));
        assert!(top[0] > 0.9 && mid[0] < 0.3 && low[0] < 0.3, "{top:?} {mid:?} {low:?}");
        assert!(low[1] > 0.9 && top[1] < 0.35, "the ground is seen from below: {low:?} {top:?}");
        let half = CrownLight::new(&m, 0.5).unwrap();
        assert!((half.leaf_m2 * 2.0 / c.leaf_m2 - 1.0).abs() < 1e-3 && half.seen([2.0; 3])[0] > mid[0] + 0.1);
        let other = CrownLight::with_cell(&m, 1.0, 0.4).unwrap();
        assert!((other.seen([2.0; 3])[0] - mid[0]).abs() < 0.06, "the cell size does not decide the light");
        assert!(CrownLight::new(&EzMesh::default(), 1.0).is_none());
        assert_eq!(c.packed([2.0, 40.0, 2.0])[0], c.packed([2.0, 40.0, 2.0])[0].clamp(1, 127));
    }

    #[test]
    fn the_distant_table_agrees_with_the_grid_and_survives_its_bytes() {
        let m = hedge([6.0, 5.0, 6.0], 4.0);
        let c = CrownLight::of_area(&m, 100.0).unwrap();
        assert!((c.leaf_m2 - 100.0).abs() < 0.1, "the known leaf area is the grid's: {}", c.leaf_m2);
        let t = c.table();
        for p in [[3.0, 4.5, 3.0], [3.0, 2.5, 3.0], [1.0, 1.0, 5.0], [5.5, 3.0, 0.8]] {
            let (a, b) = (t.seen(p), c.seen(p));
            assert!((0..2).all(|k| (a[k] - b[k]).abs() < 0.08), "{p:?}: {a:?} from the table, {b:?} from the grid");
        }
        assert!((t.lo[3] * std::f32::consts::PI / 6.0 * t.size[0] * t.size[1] * t.size[2] / (G * c.leaf_m2) - 1.0).abs() < 1e-3);
        assert_eq!(t.to_bytes().len(), Table::BYTES);
        assert_eq!(Table::from_bytes(&t.to_bytes()), Some(t));
    }

    #[test]
    fn pale_leaves_pass_more_light_on() {
        assert_eq!(scattered(0.2, 0.0), 0.2);
        assert!(scattered(0.2, 0.3) > 0.2 && scattered(0.2, 1.0) == 1.0);
    }
}
