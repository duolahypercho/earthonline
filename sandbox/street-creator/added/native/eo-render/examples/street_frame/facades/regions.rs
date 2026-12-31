//! Exact horizontal cuts for the small residuals left by the projection pass.
//! Triangulate irregular footprints with the same earcut crate used by the kit.
use super::{
    Patch, entry_height, game_xz,
    openings::{Plane, subtract},
};
use anyhow::Result;
use eo_kit::{archetypes::stucco_row::PEDESTRIAN_HEADROOM_M, pipeline::LoadedRecord};
use eo_render::scene::Vertex;
use eo_street::{StreetOptions, options::OPTIONS_JSON};
use glam::{Vec2, Vec3};

struct Prism<const N: usize> {
    owner: Option<usize>,
    min: Vec3,
    max: Vec3,
    planes: [Plane; N],
}

fn horizontal(p: Vec2) -> Vec3 {
    Vec3::new(p.x, 0.0, p.y)
}

fn prism<const N: usize>(
    owner: Option<usize>,
    polygon: [Vec2; N],
    low: f32,
    high: f32,
) -> Prism<N> {
    let mut min = Vec2::splat(f32::INFINITY);
    let mut max = Vec2::splat(f32::NEG_INFINITY);
    let mut area = 0.0;
    for i in 0..N {
        min = min.min(polygon[i]);
        max = max.max(polygon[i]);
        area += (polygon[i] - polygon[0]).perp_dot(polygon[(i + 1) % N] - polygon[0]);
    }
    let sides = std::array::from_fn(|i| {
        let a = polygon[i];
        let b = polygon[(i + 1) % N];
        let normal = (b - a).perp().normalize_or_zero() * area.signum();
        Plane {
            origin: horizontal(a - normal * 0.002),
            normal: horizontal(normal),
        }
    });
    Prism {
        owner,
        min: horizontal(min) + Vec3::Y * low,
        max: horizontal(max) + Vec3::Y * high,
        planes: sides,
    }
}

pub(super) struct Regions {
    lots: Vec<Prism<3>>,
    paths: Vec<Prism<4>>,
}

impl Regions {
    pub(super) fn new(patch: &Patch, records: &[LoadedRecord]) -> Result<Self> {
        let mut lots = Vec::new();
        let mut ear = earcut::Earcut::<f64>::new();
        let rows = patch.footprints["buildings"].as_array().unwrap();
        for (i, rec) in records.iter().enumerate() {
            let ring = &rec.polygon;
            let mut tris = Vec::new();
            ear.earcut(ring.iter().map(|p| [p.x, p.z]), &[] as &[u32], &mut tris);
            let low = (patch.origin[1] + rows[i]["base_z_m"].as_f64().unwrap()) as f32;
            let high = low + rows[i]["height_m"].as_f64().unwrap() as f32;
            for tri in tris.chunks_exact(3) {
                let points = [tri[0], tri[1], tri[2]].map(|idx| {
                    let p = ring[idx as usize];
                    Vec2::new(p.x as f32, p.z as f32)
                });
                if (points[1] - points[0])
                    .perp_dot(points[2] - points[0])
                    .abs()
                    > 1e-5
                {
                    lots.push(prism(Some(i), points, low, high));
                }
            }
        }
        let mut paths = Vec::new();
        let half_width = StreetOptions::parse(OPTIONS_JSON)?.sidewalk_clear_path_min as f32 * 0.5;
        for entry in patch.frontage.entrances.values().flatten() {
            if entry.kind == "garage" {
                continue;
            }
            let Some(grade) = entry_height(patch, entry.at, entry.out) else {
                continue;
            };
            for (i, pair) in entry.axis.windows(2).enumerate() {
                let floor = |p| {
                    (patch.origin[1]
                        + super::walk_height(&patch.frontage.triangles, p).unwrap_or(grade))
                        as f32
                };
                let y = floor(pair[0]);
                let other = floor(pair[1]);
                let point = |p| Vec2::from_array(game_xz(patch.origin, p).map(|v| v as f32));
                let mut a = point(pair[0]);
                let mut b = point(pair[1]);
                let dir = (b - a).normalize_or_zero();
                if i == 0 {
                    a += dir * 0.025;
                } else {
                    a -= dir * half_width;
                }
                if i + 2 < entry.axis.len() {
                    b += dir * half_width;
                }
                if (b - a).dot(dir) <= 0.0 {
                    continue;
                }
                let side = dir.perp() * (half_width + 0.005);
                paths.push(prism(
                    None,
                    [a - side, b - side, b + side, a + side],
                    y.min(other) + 0.05,
                    y.max(other) + PEDESTRIAN_HEADROOM_M as f32 + 0.2,
                ));
            }
        }
        Ok(Self { lots, paths })
    }

    pub(super) fn clip(&self, owner: usize, vertices: &mut Vec<Vertex>, indices: &mut Vec<u32>) {
        let mut min = Vec3::splat(f32::INFINITY);
        let mut max = Vec3::splat(f32::NEG_INFINITY);
        for v in vertices.iter() {
            let p = Vec3::from_array(v.pos);
            min = min.min(p);
            max = max.max(p);
        }
        let intersects = |a: Vec3, b: Vec3| min.cmple(b).all() && max.cmpge(a).all();
        for p in &self.lots {
            if p.owner == Some(owner) || !intersects(p.min, p.max) {
                continue;
            }
            subtract(
                [
                    p.planes[0],
                    p.planes[1],
                    p.planes[2],
                    Plane {
                        origin: p.min,
                        normal: Vec3::Y,
                    },
                    Plane {
                        origin: p.max,
                        normal: -Vec3::Y,
                    },
                ],
                vertices,
                indices,
            );
        }
        for p in &self.paths {
            if !intersects(p.min, p.max) {
                continue;
            }
            subtract(
                [
                    p.planes[0],
                    p.planes[1],
                    p.planes[2],
                    p.planes[3],
                    Plane {
                        origin: p.min,
                        normal: Vec3::Y,
                    },
                    Plane {
                        origin: p.max,
                        normal: -Vec3::Y,
                    },
                ],
                vertices,
                indices,
            );
        }
    }
}
