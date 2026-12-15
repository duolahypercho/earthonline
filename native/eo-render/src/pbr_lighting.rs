//! Local light transport for static and streamed material-bearing meshes.
//! The raster path uses four nearby transmitting triangles and four emitters.
//! A fixed neighbourhood bounds frame work independently of city size.
use crate::{
    authored::{F_BLEND, F_GLASS, GpuMaterial},
    scene::{GpuObject, Vertex},
};
use glam::Vec3;
use std::collections::HashMap;

const CELL: f32 = 16.;
const SLOTS: usize = 4;
const PER_CELL: usize = 48;
type Rows = [[f32; 4]; crate::look::LX_LEN];

#[derive(Clone, Copy)]
struct Source {
    centre: Vec3,
    rgb: Vec3,
    area: f32,
    triangle: Option<[Vec3; 3]>,
}

#[derive(Default)]
pub(crate) struct Sources {
    materials: HashMap<u32, (Vec3, Vec3)>,
    cells: HashMap<(i32, i32, bool), Vec<Source>>,
}

fn cell(p: Vec3) -> (i32, i32) {
    ((p.x / CELL).floor() as i32, (p.z / CELL).floor() as i32)
}

impl Sources {
    pub fn register(&mut self, materials: &[GpuMaterial]) {
        for (id, m) in materials.iter().enumerate() {
            // Factor and sampler records share the material stride. Only
            // geometry references are admitted in ingest().
            let mut filter = Vec3::ONE;
            let mut emission = Vec3::from_slice(&m.emissive).max(Vec3::ZERO);
            if m.flags & (F_GLASS | F_BLEND) == (F_GLASS | F_BLEND) {
                let tint = Vec3::from_slice(&m.base).clamp(Vec3::ZERO, Vec3::ONE);
                let mut transmission = 1. - m.base[3].clamp(0., 1.);
                let mut absorption = Vec3::ONE;
                if m.emissive[3] < 0. {
                    if let Some(volume) = materials.get((-m.emissive[3]) as usize) {
                        if volume.emissive[1] > 0. {
                            transmission = volume.emissive[1];
                        }
                        if volume.base[3] > 0. && volume.emissive[2] > 0. {
                            absorption = Vec3::from_slice(&volume.base)
                                .clamp(Vec3::ZERO, Vec3::ONE)
                                .powf(volume.emissive[2] / volume.base[3]);
                        }
                    }
                }
                if transmission > 0. {
                    filter = tint * absorption * transmission;
                }
            }
            if !emission.is_finite() {
                emission = Vec3::ZERO;
            }
            if filter != Vec3::ONE || emission.max_element() > 0. {
                self.materials.insert(id as u32, (filter, emission));
            }
        }
    }

    fn add(&mut self, s: Source) {
        let (x, z) = cell(s.centre);
        let bucket = self.cells.entry((x, z, s.triangle.is_some())).or_default();
        let score = |v: &Source| v.area * v.rgb.max_element();
        if bucket.len() < PER_CELL {
            bucket.push(s);
        } else if let Some(low) = bucket
            .iter_mut()
            .min_by(|a, b| score(a).total_cmp(&score(b)))
        {
            if score(&s) > score(low) {
                *low = s;
            }
        }
    }

    pub fn ingest(
        &mut self,
        objects: &[GpuObject],
        verts: &[Vertex],
        indices: &[u32],
        vertex_at: u32,
        index_at: u32,
    ) {
        for o in objects {
            let Some(&(filter, emission)) = self.materials.get(&o.material) else {
                continue;
            };
            let Some(start) = o.first_index.checked_sub(index_at) else {
                continue;
            };
            let Some(idx) = indices.get(start as usize..start as usize + o.index_count as usize)
            else {
                continue;
            };
            let pos = |i: u32| {
                let at = i as i64 + o.base_vertex as i64 - vertex_at as i64;
                verts.get(at as usize).map(|v| Vec3::from(v.pos))
            };
            for tri in idx.chunks_exact(3) {
                let (Some(a), Some(b), Some(c)) = (pos(tri[0]), pos(tri[1]), pos(tri[2])) else {
                    continue;
                };
                let area = 0.5 * (b - a).cross(c - a).length();
                if !area.is_finite() || area < 1e-6 {
                    continue;
                }
                let centre = (a + b + c) / 3.;
                if filter != Vec3::ONE {
                    self.add(Source {
                        centre,
                        rgb: Vec3::ONE - filter,
                        area,
                        triangle: Some([a, b, c]),
                    });
                }
                if emission.max_element() > 0. {
                    self.add(Source {
                        centre,
                        rgb: emission,
                        area,
                        triangle: None,
                    });
                }
            }
        }
    }

    pub fn write(&self, eye: Vec3, sun: Vec3, rows: &mut Rows) {
        let (x, z) = cell(eye);
        rows[28] = [0.; 4];
        for panes in [false, true] {
            let mut best = [(0., None); SLOTS];
            for dx in -1..=1 {
                for dz in -1..=1 {
                    let Some(entries) = self.cells.get(&(x + dx, z + dz, panes)) else {
                        continue;
                    };
                    for &s in entries {
                        let d2 = eye.distance_squared(s.centre);
                        if d2 >= CELL * CELL {
                            continue;
                        }
                        let weight = ((CELL - d2.sqrt()) / 4.).min(1.);
                        let score = s.area * s.rgb.max_element() * weight / (1. + d2);
                        if score <= best[SLOTS - 1].0 {
                            continue;
                        }
                        let i = best.partition_point(|(rank, _)| *rank >= score);
                        best[i..].rotate_right(1);
                        best[i] = (score, Some((s, weight)));
                    }
                }
            }
            let mut count = 0;
            for (_, entry) in best {
                let Some((s, w)) = entry else { break };
                if let Some([a, b, c]) = s.triangle {
                    // Invert [edge1,edge2,-sun] once for all receivers.
                    let basis = glam::Mat3::from_cols(b - a, c - a, -sun);
                    if basis.determinant().abs() < 1e-5 {
                        continue;
                    }
                    let inv = basis.inverse().transpose();
                    let i = 29 + count * 4;
                    rows[i] = a.extend(0.).to_array();
                    for (k, v) in [inv.x_axis, inv.y_axis, inv.z_axis].into_iter().enumerate() {
                        rows[i + 1 + k] = v.extend(s.rgb[k] * w).to_array();
                    }
                } else {
                    let i = 45 + count * 2;
                    rows[i] = s.centre.extend(s.area).to_array();
                    rows[i + 1] = (s.rgb * w).extend(0.).to_array();
                }
                count += 1;
            }
            rows[28][usize::from(panes)] = count as f32;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn pbr_lighting_streamed_triangle_transmits_only_inside_and_behind() {
        let mut sources = Sources::default();
        let m = GpuMaterial {
            base: [0.25, 0.5, 1., 0.2],
            flags: F_GLASS | F_BLEND,
            emissive: [2., 0., 0., 0.],
            ..GpuMaterial::vertex_colour()
        };
        sources.register(&[m]);
        let verts = [Vec3::Y, Vec3::Y + Vec3::X, Vec3::Y + Vec3::Z].map(|p| Vertex {
            pos: p.into(),
            normal: 0,
            color: 0,
        });
        let o = GpuObject::new(crate::scene::ObjectKind::Model, [0.; 3], [1.; 3], 17, 3, 9);
        sources.ingest(&[o], &verts, &[0, 1, 2], 9, 17);
        let mut rows = [[0.; 4]; crate::look::LX_LEN];
        sources.write(Vec3::ZERO, Vec3::Y, &mut rows);
        assert_eq!(rows[28], [1., 1., 0., 0.]);
        let project = |p: Vec3| {
            [30, 31, 32].map(|i| Vec3::from_slice(&rows[i]).dot(p - Vec3::from_slice(&rows[29])))
        };
        assert_eq!(project(Vec3::new(0.25, 0., 0.5)), [0.25, 0.5, 1.]);
        assert!(project(Vec3::Y * 2.)[2] < 0.);
        assert!(project(Vec3::X * 2.)[0] > 1.);
        assert!(rows[30][3] > rows[32][3]);
        assert_eq!(rows[46][0], 2.);
        sources.write(Vec3::X * 100., Vec3::Y, &mut rows);
        assert_eq!(rows[28], [0.; 4]);
    }
}
