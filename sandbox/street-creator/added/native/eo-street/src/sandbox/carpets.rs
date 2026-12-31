//! Optional exported terrain for a sandbox without city terrain tiles.
//! Match the near ground overlay's vertex attributes and tile ownership.

use crate::{Layer, TileMesh, tile_key};
use anyhow::{Result, ensure};
use eo_streetscape::{
    SurfaceKind, VertexSemantics,
    geom2d::{P2, cross, intersect_segments, sub},
};
use std::collections::{BTreeMap, HashMap};

pub struct Ground {
    pub positions: Vec<[f32; 3]>,
    pub uv: Vec<[f32; 2]>,
    pub indices: Vec<u32>,
}

type Tile = (i32, i32);
type Triangle = [[f64; 3]; 3];
type PointKey = [u32; 3];

fn xz(p: [f64; 3]) -> P2 {
    [p[0], p[2]]
}

fn height(t: Triangle, p: P2) -> Option<f64> {
    let a = sub(xz(t[1]), xz(t[0]));
    let b = sub(xz(t[2]), xz(t[0]));
    let d = sub(p, xz(t[0]));
    let det = cross(a, b);
    if det.abs() < 1e-10 {
        return None;
    }
    let u = cross(d, b) / det;
    let v = cross(a, d) / det;
    (u >= -1e-9 && v >= -1e-9 && u + v <= 1.0 + 1e-9)
        .then(|| t[0][1] + (t[1][1] - t[0][1]) * u + (t[2][1] - t[0][1]) * v)
}

// The difference of two planar heights is affine. Its maximum over the
// intersection of the two triangles is at an included corner or edge crossing.
fn excess(ground: Triangle, paving: Triangle) -> f64 {
    let mut result = f64::NEG_INFINITY;
    for p in ground {
        if let Some(y) = height(paving, xz(p)) {
            result = result.max(p[1] - y);
        }
    }
    for p in paving {
        if let Some(y) = height(ground, xz(p)) {
            result = result.max(y - p[1]);
        }
    }
    for i in 0..3 {
        let (a, b) = (ground[i], ground[(i + 1) % 3]);
        for j in 0..3 {
            let (c, d) = (paving[j], paving[(j + 1) % 3]);
            if let Some((_, u, v)) = intersect_segments(xz(a), xz(b), xz(c), xz(d), 1e-9) {
                let gy = a[1] + (b[1] - a[1]) * u;
                let py = c[1] + (d[1] - c[1]) * v;
                result = result.max(gy - py);
            }
        }
    }
    result
}

fn cells(t: Triangle) -> impl Iterator<Item = Tile> {
    let span = |axis: usize| {
        let p = t.map(|v| (v[axis] / crate::ground::FINE_STEP_M).floor() as i32);
        *p.iter().min().unwrap()..=*p.iter().max().unwrap()
    };
    let z = span(2);
    span(0).flat_map(move |x| z.clone().map(move |y| (x, y)))
}

#[derive(Default)]
pub(super) struct Paving {
    bins: HashMap<Tile, Vec<Triangle>>,
}

impl Paving {
    pub fn record(&mut self, mesh: &TileMesh) {
        for (tri, layer) in mesh.indices.chunks_exact(3).zip(&mesh.layers) {
            if !layer.is_hard_paving() || *layer == Layer::CurbFace {
                continue;
            }
            let t = [0, 1, 2].map(|i| mesh.positions[tri[i] as usize].map(f64::from));
            for key in cells(t) {
                self.bins.entry(key).or_default().push(t);
            }
        }
    }

    fn maximum(&self, t: Triangle) -> f64 {
        cells(t)
            .filter_map(|key| self.bins.get(&key))
            .flatten()
            .map(|&paving| excess(t, paving))
            .fold(f64::NEG_INFINITY, f64::max)
    }

    pub fn fit(&self, origin: [f64; 3], mut ground: Ground) -> Result<BTreeMap<Tile, TileMesh>> {
        let n = ground.positions.len();
        ensure!(
            n > 0 && n == ground.uv.len(),
            "empty terrain or missing UV0"
        );
        ensure!(
            ground.indices.len() % 3 == 0 && !ground.indices.is_empty(),
            "invalid terrain indices"
        );
        ensure!(
            ground.indices.iter().all(|&i| (i as usize) < n),
            "terrain index outside positions"
        );
        ensure!(
            ground.uv.iter().flatten().all(|v| v.is_finite()),
            "invalid terrain UV"
        );
        for p in &mut ground.positions {
            ensure!(
                p.iter().all(|v| v.is_finite() && v.abs() < 2048.0),
                "invalid patch terrain coordinate"
            );
            for k in 0..3 {
                p[k] = (origin[k] + f64::from(p[k])) as f32;
            }
        }
        let mut drops: HashMap<PointKey, f32> = HashMap::new();
        let mut checked = 0;
        for tri in ground.indices.chunks_exact(3) {
            let points = [0, 1, 2].map(|i| ground.positions[tri[i] as usize]);
            let above = self.maximum(points.map(|p| p.map(f64::from)));
            if !above.is_finite() {
                continue;
            }
            checked += 1;
            if above >= -0.001 {
                // Apply the largest required drop to every copy of the
                // corner. The GLB has separate vertices along face boundaries.
                for point in points {
                    let d = drops.entry(point.map(f32::to_bits)).or_default();
                    *d = d.max(above as f32 + 0.002);
                }
            }
        }
        ensure!(checked > 0, "terrain has no overlap with native paving");
        let largest = drops.values().copied().fold(0.0, f32::max);
        for point in &mut ground.positions {
            if let Some(d) = drops.get(&point.map(f32::to_bits)) {
                point[1] -= d;
            }
        }
        let mut tiles = BTreeMap::<Tile, TileMesh>::new();
        let mut highest = f64::NEG_INFINITY;
        let mut collapsed = 0;
        for tri in ground.indices.chunks_exact(3) {
            let points = [0, 1, 2].map(|i| ground.positions[tri[i] as usize]);
            let t = points.map(|p| p.map(f64::from));
            highest = highest.max(self.maximum(t));
            let key = tile_key(
                t.iter().map(|p| p[0]).sum::<f64>() / 3.0,
                t.iter().map(|p| p[2]).sum::<f64>() / 3.0,
            );
            let a = std::array::from_fn::<_, 3, _>(|k| t[1][k] - t[0][k]);
            let b = std::array::from_fn::<_, 3, _>(|k| t[2][k] - t[0][k]);
            let normal = [
                a[1] * b[2] - a[2] * b[1],
                a[2] * b[0] - a[0] * b[2],
                a[0] * b[1] - a[1] * b[0],
            ];
            let len = normal.iter().map(|v| v * v).sum::<f64>().sqrt();
            if len < 1e-12 {
                collapsed += 1;
                continue;
            }
            let seed =
                eo_streetscape::stable_id("ground-tile", &format!("{}:{}", key.0, key.1)) as u32;
            let out = tiles.entry(key).or_default();
            out.layers.push(Layer::Ground);
            for &i in tri {
                let p = ground.positions[i as usize];
                out.indices.push(out.positions.len() as u32);
                out.positions.push(p);
                out.normals.push(normal.map(|v| (v / len) as f32));
                out.colors.push(crate::mesh::rgba([134, 132, 126]));
                out.kerb.push(-1.0);
                out.semantics.push(VertexSemantics {
                    surface_kind: SurfaceKind::Grass as u8,
                    material_id: SurfaceKind::Grass as u8,
                    uv: ground.uv[i as usize],
                    wear_seed: seed,
                    ..Default::default()
                });
            }
        }
        ensure!(highest < 0.0, "terrain protrudes by {highest:.6} m");
        println!(
            "terrain: {checked} intersecting triangles, {} adjusted corners, max drop {largest:.4} m, min paving clearance {:.5} m, {collapsed} zero-area faces omitted",
            drops.len(),
            -highest
        );
        Ok(tiles)
    }
}
