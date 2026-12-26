//! Replace a ground footway under an explicitly fitted landing or stair.
//! Cut the real triangles, preserving the old plane and UVs at each seam.
//! Only the recorded ground band is eligible, never decks or carriageways.
use super::*;
use crate::geom2d::{bbox, bboxes_overlap, cross, poly_difference, signed_area};
use anyhow::{Result, ensure};

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct WalkCut {
    /// Local east, north, up coordinates, without a repeated final point.
    pub outer: Vec<P2>,
    pub grade_range_m: [f64; 2],
    /// Plan area taken from the original public sidewalk, excluding private
    /// approach aprons, which have already been cut in the frontage cook.
    pub public_overlap_m2: f64,
}

impl WalkCut {
    fn validate(&self) -> Result<()> {
        let [a, b] = self.grade_range_m;
        ensure!(
            self.outer.len() >= 3
                && self.outer.len() <= 4096
                && self.outer.iter().flatten().all(|v| v.is_finite())
                && a.is_finite()
                && b.is_finite()
                && a < b
                && self.public_overlap_m2 >= 0.
                && signed_area(&self.outer).abs() + 0.001 >= self.public_overlap_m2,
            "invalid pedestrian replacement"
        );
        Ok(())
    }
}

pub(super) fn weights([a, b, c]: [P2; 3], p: P2) -> [f64; 3] {
    let den = cross(sub(b, a), sub(c, a));
    let u = cross(sub(p, a), sub(c, a)) / den;
    let v = cross(sub(b, a), sub(p, a)) / den;
    [1. - u - v, u, v]
}

fn append_vertex(slab: &mut StreetscapeTileMesh, original: [usize; 3], w: [f64; 3]) -> u32 {
    let interpolate = |f: &dyn Fn(usize) -> f32| -> f32 {
        (w[0] * f(original[0]) as f64 + w[1] * f(original[1]) as f64 + w[2] * f(original[2]) as f64)
            as f32
    };
    let mut s = slab.semantics[original[0]];
    let p = [0, 1, 2].map(|k| interpolate(&|i| slab.positions[i][k]));
    let n = [0, 1, 2].map(|k| interpolate(&|i| slab.normals[i][k]));
    s.uv = [0, 1].map(|k| interpolate(&|i| slab.semantics[i].uv[k]));
    s.wheel_path_coord = interpolate(&|i| slab.semantics[i].wheel_path_coord);
    s.stop_line_dist_m = interpolate(&|i| slab.semantics[i].stop_line_dist_m);
    s.gutter_dist_m = interpolate(&|i| slab.semantics[i].gutter_dist_m);
    let color = [0, 8, 16, 24].map(|k| {
        (interpolate(&|i| ((slab.colors[i] >> k) & 255u32) as f32)
            .round()
            .clamp(0., 255.) as u32)
            << k
    });
    let id = slab.positions.len() as u32;
    slab.positions.push(p);
    slab.normals.push(
        Vec3::from_array(n)
            .try_normalize()
            .unwrap_or(Vec3::Y)
            .to_array(),
    );
    slab.colors.push(color.into_iter().fold(0u32, |a, b| a | b));
    slab.semantics.push(s);
    id
}

impl MeshWorld {
    /// Apply the same source-bounded ground cuts for GLB export and native
    /// replay. The exporter fits the terrain to the resulting faces later.
    pub fn replace_walk_ground(&mut self, cuts: &[WalkCut], origin: [f64; 3]) -> Result<()> {
        for cut in cuts {
            cut.validate()?;
            let bounds = bbox(&cut.outer);
            let mut removed = 0.;
            for slab in self.tiles.values_mut() {
                let mut touched = Vec::new();
                for (i, &kind) in slab.surface_kinds.iter().enumerate() {
                    if kind != SurfaceKind::Sidewalk {
                        continue;
                    }
                    let ids = [0, 1, 2].map(|k| slab.indices[3 * i + k] as usize);
                    let skip = sem_flags::ELEVATED
                        | sem_flags::UNDERGROUND
                        | sem_flags::STAIR_TREAD
                        | sem_flags::STAIR_LANDING;
                    if ids.iter().any(|&k| slab.semantics[k].flags & skip != 0) {
                        continue;
                    }
                    let tri = ids.map(|k| slab.positions[k]);
                    let [lo, hi] = cut.grade_range_m;
                    if tri.iter().all(|p| p[1] as f64 - origin[1] < lo)
                        || tri.iter().all(|p| p[1] as f64 - origin[1] > hi)
                    {
                        continue;
                    }
                    let xy = tri.map(|[x, _, z]| [x as f64 - origin[0], origin[2] - z as f64]);
                    if !bboxes_overlap(bbox(&xy), bounds, 0.) {
                        continue;
                    }
                    let area = signed_area(&xy);
                    if area.abs() < 1e-5 {
                        continue;
                    }
                    let mut pieces = Vec::new();
                    let mut remaining = 0.;
                    for shape in poly_difference(&xy, std::slice::from_ref(&cut.outer)) {
                        let (points, tris) = triangulate_polygon(&shape.outer, &shape.holes);
                        for t in tris {
                            let mut v = t.map(|k| points[k]);
                            let a = signed_area(&v);
                            if a.abs() < 1e-8 {
                                continue;
                            }
                            remaining += a.abs();
                            if a.signum() != area.signum() {
                                v.swap(1, 2);
                            }
                            pieces.push(v.map(|p| weights(xy, p)));
                        }
                    }
                    if remaining + 1e-7 >= area.abs() {
                        continue;
                    }
                    removed += area.abs() - remaining;
                    touched.push((i, ids, pieces));
                }
                if touched.is_empty() {
                    continue;
                }
                let mut next = touched.into_iter().peekable();
                let mut indices = Vec::with_capacity(slab.indices.len());
                let mut kinds = Vec::with_capacity(slab.surface_kinds.len());
                for i in 0..slab.surface_kinds.len() {
                    if let Some((_, ids, pieces)) = next.next_if(|(t, _, _)| *t == i) {
                        for weights in pieces {
                            let tri = weights.map(|w| append_vertex(slab, ids, w));
                            let xy = tri.map(|k| {
                                let p = slab.positions[k as usize];
                                [p[0] as f64, p[2] as f64]
                            });
                            if signed_area(&xy).abs() < 1e-8 {
                                continue;
                            }
                            indices.extend(tri);
                            kinds.push(SurfaceKind::Sidewalk);
                        }
                    } else {
                        indices.extend_from_slice(&slab.indices[i * 3..i * 3 + 3]);
                        kinds.push(slab.surface_kinds[i]);
                    }
                }
                slab.indices = indices;
                slab.surface_kinds = kinds;
            }
            ensure!(
                (removed - cut.public_overlap_m2).abs() <= 0.003,
                "pedestrian cut changed from {:.6} to {:.6} m2",
                cut.public_overlap_m2,
                removed
            );
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn landing_replaces_only_the_recorded_ground_and_preserves_grade() {
        let mut builder = TileBuilder::new((0, 0));
        let kinds = [
            (SurfaceKind::Sidewalk, 0, 0.),
            (SurfaceKind::Asphalt, 0, 0.),
            (SurfaceKind::Sidewalk, sem_flags::ELEVATED, 0.),
            (SurfaceKind::Sidewalk, sem_flags::UNDERGROUND, 0.),
            (SurfaceKind::Sidewalk, 0, 5.),
        ];
        for (i, (kind, flags, up)) in kinds.into_iter().enumerate() {
            let p = [[0., up, 0.], [4., up + 0.2, 0.], [0., up, -4.]];
            builder.push_tri(
                p,
                0xffffffff,
                kind,
                p.map(|[x, _, z]| VertexSemantics {
                    uv: [x as f32, -z as f32],
                    surface_kind: kind as u8,
                    material_id: i as u8,
                    flags,
                    ..Default::default()
                }),
            );
        }
        let mut m = MeshWorld::default();
        m.tiles.insert((0, 0), builder.finish());
        let cut = WalkCut {
            outer: vec![[0., 0.], [1., 0.], [1., 1.], [0., 1.]],
            grade_range_m: [-0.1, 0.5],
            public_overlap_m2: 1.,
        };
        m.replace_walk_ground(std::slice::from_ref(&cut), [0.; 3])
            .unwrap();
        let slab = &m.tiles[&(0, 0)];
        let mut areas = [0.; 5];
        for ids in slab.indices.chunks_exact(3) {
            let xy = [0, 1, 2].map(|k| {
                let id = ids[k] as usize;
                let [x, y, z] = slab.positions[id];
                let sem = slab.semantics[id];
                assert_eq!(sem.uv, [x, -z]);
                if sem.material_id == 0 {
                    assert!((y - x * 0.05).abs() < 1e-5);
                }
                [x as f64, -z as f64]
            });
            areas[slab.semantics[ids[0] as usize].material_id as usize] += signed_area(&xy).abs();
        }
        assert_eq!(areas, [7., 8., 8., 8., 8.]);
        assert!(m.replace_walk_ground(&[cut], [0.; 3]).is_err());
    }
}
