//! A surveyed retaining structure occupies only its bank. Preserve the
//! original heights of both paved rims, even when they differ by metres.
use super::{
    MeshWorld, StreetscapeTileMesh, SurfaceKind, TileBuilder, VertexSemantics, color_for_surface,
    material_id_for, sem_flags, tile_key,
};
use crate::geom2d::{P2, bbox, bboxes_overlap, poly_difference, triangulate_polygon};
use glam::Vec3;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

type Point = [f64; 3];
type Face = [Point; 3];

/// Measured bank, in the local east/north/up system of the entry approaches.
/// Keep the observation provenance on the patch as well as in the source cook.
#[derive(Clone, Debug, Serialize, Deserialize, Default)]
pub struct RetainedBank {
    pub triangles: Vec<Face>,
    pub returns: Vec<Face>,
    pub replace_polygons: Vec<Vec<P2>>,
    pub source: BTreeMap<String, String>,
}

fn world(origin: Point, [x, y, h]: Point) -> Point {
    [origin[0] + x, origin[1] + h, origin[2] - y]
}

fn plan(v: Point) -> P2 {
    [v[0], v[2]]
}

fn height(t: Face, p: P2) -> Option<f64> {
    let [a, b, c] = t;
    let u = [b[0] - a[0], b[2] - a[2]];
    let v = [c[0] - a[0], c[2] - a[2]];
    let q = [p[0] - a[0], p[1] - a[2]];
    let cross = |l: P2, r: P2| l[0] * r[1] - l[1] * r[0];
    let det = cross(u, v);
    if det.abs() < 1e-12 {
        return None;
    }
    Some(a[1] + ((b[1] - a[1]) * cross(q, v) + (c[1] - a[1]) * cross(u, q)) / det)
}

fn clip_verge(slab: &mut StreetscapeTileMesh, clips: &[Vec<P2>], bounds: (P2, P2)) {
    let mut count = 0;
    let mut added = Vec::new();
    for i in 0..slab.surface_kinds.len() {
        let kind = slab.surface_kinds[i];
        let ids = [0, 1, 2].map(|k| slab.indices[i * 3 + k] as usize);
        let sem = slab.semantics[ids[0]];
        if kind == SurfaceKind::Verge
            && sem.flags & (sem_flags::ELEVATED | sem_flags::UNDERGROUND) == 0
        {
            let t = ids.map(|k| slab.positions[k].map(f64::from));
            let pts = t.map(plan);
            if bboxes_overlap(bbox(&pts), bounds, 0.) && height(t, pts[0]).is_some() {
                let kept = poly_difference(&pts, clips);
                let intact = kept.len() == 1
                    && kept[0].holes.is_empty()
                    && kept[0].outer.len() == 3
                    && pts.iter().all(|p| {
                        kept[0]
                            .outer
                            .iter()
                            .any(|q| crate::geom2d::dist(*p, *q) < 1e-5)
                    });
                if !intact {
                    for shape in kept {
                        let (verts, faces) = triangulate_polygon(&shape.outer, &shape.holes);
                        for face in faces {
                            let tri = face.map(|j| {
                                let p = verts[j];
                                [p[0], height(t, p).unwrap(), p[1]]
                            });
                            added.push((tri, sem, slab.colors[ids[0]]));
                        }
                    }
                    continue;
                }
            }
        }
        slab.indices.copy_within(i * 3..i * 3 + 3, count * 3);
        slab.surface_kinds[count] = kind;
        count += 1;
    }
    slab.surface_kinds.truncate(count);
    slab.indices.truncate(count * 3);
    let mut builder = TileBuilder::new(slab.key);
    for (tri, sem, color) in added {
        let attrs = tri.map(|p| VertexSemantics {
            uv: [p[0] as f32, p[2] as f32],
            ..sem
        });
        builder.push_tri(tri, color, SurfaceKind::Verge, attrs);
    }
    if !builder.indices.is_empty() {
        append(slab, builder.finish());
    }
}

fn append(slab: &mut StreetscapeTileMesh, mut extra: StreetscapeTileMesh) {
    let offset = slab.positions.len() as u32;
    slab.positions.append(&mut extra.positions);
    slab.colors.append(&mut extra.colors);
    slab.semantics.append(&mut extra.semantics);
    slab.normals.append(&mut extra.normals);
    slab.indices
        .extend(extra.indices.into_iter().map(|i| offset + i));
    slab.surface_kinds.append(&mut extra.surface_kinds);
}

impl MeshWorld {
    pub fn fit_retained_banks(&mut self, banks: &[RetainedBank], origin: Point) {
        for bank in banks {
            let clips: Vec<Vec<P2>> = bank
                .replace_polygons
                .iter()
                .filter(|p| p.len() >= 3)
                .map(|ring| {
                    ring.iter()
                        .map(|&[x, y]| {
                            // Use the same world-coordinate precision as the bordering
                            // sidewalks before doing the polygon operation.
                            plan(world(origin, [x, y, 0.]).map(|v| (v as f32) as f64))
                        })
                        .collect()
                })
                .collect();
            if clips.is_empty() || bank.triangles.is_empty() || bank.returns.is_empty() {
                continue;
            }
            let bounds = bbox(&clips.iter().flatten().copied().collect::<Vec<_>>());
            for slab in self.tiles.values_mut() {
                clip_verge(slab, &clips, bounds);
            }
            // Split normals and UV charts at the cap and outside corners.
            // The back, front, ends, top and graded soil each weld separately.
            let mut builders: BTreeMap<((i32, i32), u8), TileBuilder> = BTreeMap::new();
            for (faces, kind) in [
                (&bank.triangles, SurfaceKind::RetainingWall),
                (&bank.returns, SurfaceKind::Verge),
            ] {
                for &face in faces {
                    let t = face.map(|p| world(origin, p));
                    let [a, b, c] = t.map(|p| Vec3::from_array(p.map(|v| v as f32)));
                    let normal = (b - a).cross(c - a);
                    let mid = (a + b + c) / 3.;
                    let key = tile_key(mid.x as f64, mid.z as f64);
                    let chart = if kind == SurfaceKind::Verge {
                        0
                    } else {
                        let mag = normal.abs();
                        let axis = if mag.y >= mag.x.max(mag.z) {
                            1
                        } else if mag.x > mag.z {
                            0
                        } else {
                            2
                        };
                        1 + 2 * (axis as u8) + u8::from(normal[axis] < 0.)
                    };
                    let builder = builders
                        .entry((key, chart))
                        .or_insert_with(|| TileBuilder::new(key));
                    let attrs = t.map(|[x, y, z]| {
                        let uv = match chart {
                            1 | 2 => [z, y],
                            5 | 6 => [x, y],
                            _ => [x, z],
                        };
                        VertexSemantics {
                            surface_kind: kind as u8,
                            material_id: material_id_for(kind),
                            uv: uv.map(|v| v as f32),
                            flags: sem_flags::NO_PARK_ZONE,
                            wheel_path_coord: -2.,
                            gutter_dist_m: -1.,
                            ..Default::default()
                        }
                    });
                    builder.push_tri(t, color_for_surface(kind), kind, attrs);
                }
            }
            for ((key, _), builder) in builders {
                let slab = self
                    .tiles
                    .entry(key)
                    .or_insert_with(|| StreetscapeTileMesh {
                        key,
                        ..Default::default()
                    });
                append(slab, builder.finish());
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn grade_between_walks_replaces_only_the_bank_and_keeps_metric_uvs() {
        let mut world = MeshWorld::default();
        let mut tile = TileBuilder::new((0, 0));
        let soil = SurfaceKind::Verge;
        for pts in [
            [[0., 0., 0.], [0., 0., 1.], [2., 1., 1.]],
            [[0., 0., 0.], [2., 1., 1.], [2., 1., 0.]],
        ] {
            let emit = |k: SurfaceKind| {
                [VertexSemantics {
                    surface_kind: k as u8,
                    ..Default::default()
                }; 3]
            };
            tile.push_tri(pts, 0, soil, emit(soil));
            tile.push_tri(pts, 1, SurfaceKind::Sidewalk, emit(SurfaceKind::Sidewalk));
        }
        world.tiles.insert((0, 0), tile.finish());
        let wall = RetainedBank {
            triangles: vec![[[1., 0., 0.], [1., -1., 0.], [1., 0., 1.]]],
            returns: vec![[[0.5, 0., 0.25], [1., -1., 0.], [1., 0., 0.]]],
            replace_polygons: vec![vec![[0.5, 0.], [1.5, 0.], [1.5, -1.], [0.5, -1.]]],
            ..Default::default()
        };
        world.fit_retained_banks(&[wall], [0.; 3]);
        let mut measured = 0.;
        let mut wall_faces = 0;
        let mut walks = 0;
        for t in world.tiles.values() {
            for (f, kind) in t.indices.chunks_exact(3).zip(&t.surface_kinds) {
                let pts = [0, 1, 2].map(|k| Vec3::from_array(t.positions[f[k] as usize]));
                let [a, b, c] = pts;
                match *kind {
                    SurfaceKind::Verge => {
                        if (a + b + c).x / 3. < 0.5 || (a + b + c).x / 3. > 1.5 {
                            for p in pts {
                                assert!((p.y - p.x * 0.5).abs() < 1e-5);
                            }
                        }
                        measured += (b - a).cross(c - a).y * 0.5;
                    }
                    SurfaceKind::RetainingWall => {
                        wall_faces += 1;
                        let [u, v, w] = [0, 1, 2]
                            .map(|i| glam::Vec2::from_array(t.semantics[f[i] as usize].uv));
                        assert!(((v - u).perp_dot(w - u).abs() - 1.).abs() < 1e-6);
                        for &id in f {
                            assert!(
                                (Vec3::from_array(t.normals[id as usize]).length() - 1.).abs()
                                    < 1e-6
                            );
                        }
                    }
                    SurfaceKind::Sidewalk => walks += 1,
                    _ => unreachable!(),
                }
            }
        }
        assert_eq!((walks, wall_faces), (2, 1));
        assert!((measured - 1.25).abs() < 1e-5, "area {measured}");
    }
}
