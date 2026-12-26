//! Keep low kit projections clear of the actual resident public walking surface.
//! Ground triangles retain their native positions and grades. Nothing here
//! depends on a camera route, a particular building, or a material name.
use super::{Geometry, clearance::Segment};
use eo_kit::{
    archetypes::stucco_row::PEDESTRIAN_HEADROOM_M,
    frame::{P2, point_in_polygon},
};
use eo_render::{scene::ObjectKind, street::sem_kind as sk};
use glam::{DVec2, DVec3, Vec3Swizzles};
use std::collections::HashMap;

const CELL_M: f64 = 2.;
type Cell = (i32, i32);

pub(crate) struct Lot {
    pub object: usize,
    pub ring: Vec<P2>,
}

fn cells(tri: [DVec3; 3]) -> impl Iterator<Item = Cell> {
    let lo = tri[0].min(tri[1]).min(tri[2]);
    let hi = tri[0].max(tri[1]).max(tri[2]);
    let cell = |v: f64| (v / CELL_M).floor() as i32;
    (cell(lo.x)..=cell(hi.x)).flat_map(move |x| (cell(lo.z)..=cell(hi.z)).map(move |z| (x, z)))
}

struct Floor {
    tri: [DVec3; 3],
    normal: DVec3,
    min: DVec3,
    max: DVec3,
}

impl Floor {
    fn new(tri: [DVec3; 3]) -> Option<Self> {
        let normal = (tri[1] - tri[0]).cross(tri[2] - tri[0]);
        if normal.y.abs() < 1e-10 || normal.y.abs() < normal.xz().length() {
            return None;
        }
        Some(Self {
            tri,
            normal: normal / normal.y,
            min: tri[0].min(tri[1]).min(tri[2]),
            max: tri[0].max(tri[1]).max(tri[2]),
        })
    }

    // Clip the projecting face against the true grade and footprint of a
    // walk triangle. A long canopy can cover a ramp with both ends outside it.
    fn overlaps(&self, face: [DVec3; 3]) -> bool {
        let lo = face[0].min(face[1]).min(face[2]);
        let hi = face[0].max(face[1]).max(face[2]);
        if !lo.xz().cmple(self.max.xz()).all()
            || !hi.xz().cmpge(self.min.xz()).all()
            || lo.y > self.max.y + PEDESTRIAN_HEADROOM_M
            || hi.y <= self.min.y + 0.055
        {
            return false;
        }
        let mut polygon = [DVec3::ZERO; 8];
        polygon[..3].copy_from_slice(&face);
        let mut len = 3;
        for k in 0..5 {
            let points = polygon;
            let old = len;
            len = 0;
            let distance = |p: DVec3| {
                if k < 3 {
                    let a = self.tri[k].xz();
                    let b = self.tri[(k + 1) % 3].xz();
                    let c = self.tri[(k + 2) % 3].xz();
                    let sign = (b - a).perp_dot(c - a).signum();
                    sign * (b - a).perp_dot(p.xz() - a)
                } else {
                    let height = (p - self.tri[0]).dot(self.normal);
                    if k == 3 {
                        height - 0.055
                    } else {
                        PEDESTRIAN_HEADROOM_M - height
                    }
                }
            };
            for i in 0..old {
                let a = points[i];
                let b = points[(i + 1) % old];
                let da = distance(a);
                let db = distance(b);
                if da >= 0. {
                    polygon[len] = a;
                    len += 1;
                }
                if (da >= 0.) != (db >= 0.) {
                    polygon[len] = a.lerp(b, da / (da - db));
                    len += 1;
                }
            }
            if len < 3 {
                return false;
            }
        }
        // Tangencies along an existing street boundary need no adjustment.
        (2..len).any(|i| {
            (polygon[i - 1] - polygon[0])
                .cross(polygon[i] - polygon[0])
                .length_squared()
                > 1e-10
        })
    }
}

#[derive(Default)]
struct Ground {
    floors: Vec<Floor>,
    cells: HashMap<Cell, Vec<usize>>,
}

impl Ground {
    fn new(geo: &Geometry) -> Self {
        let mut ground = Self::default();
        for obj in geo.playable_objects() {
            if obj.kind != ObjectKind::Street as u32 {
                continue;
            }
            let start = obj.first_index as usize;
            let end = start + obj.index_count as usize;
            for face in geo.indices[start..end].chunks_exact(3) {
                let indices = [0, 1, 2].map(|k| face[k] as usize + obj.base_vertex as usize);
                let kind = geo.semantics[indices[0]].surface_kind;
                if !matches!(
                    kind,
                    sk::SIDEWALK | sk::CURB_RAMP | sk::DRIVEWAY_APRON | sk::PLAZA | sk::MEDIAN
                ) {
                    continue;
                }
                let points = indices.map(|i| DVec3::from_array(geo.vertices[i].pos.map(f64::from)));
                let Some(floor) = Floor::new(points) else {
                    continue;
                };
                let id = ground.floors.len();
                ground.floors.push(floor);
                for key in cells(points) {
                    ground.cells.entry(key).or_default().push(id);
                }
            }
        }
        ground
    }

    fn conflicts(&self, face: [DVec3; 3]) -> bool {
        cells(face)
            .filter_map(|key| self.cells.get(&key))
            .flatten()
            .any(|i| self.floors[*i].overlaps(face))
    }
}

pub(crate) fn adjust(geo: &mut Geometry, lots: Vec<Lot>) {
    if lots.is_empty() {
        return;
    }
    let ground = Ground::new(geo);
    let mut moved = 0;
    for lot in lots {
        let obj = &geo.objects[lot.object];
        let base = obj.base_vertex as usize;
        let start = obj.first_index as usize;
        let end = start + obj.index_count as usize;
        let indices = &geo.indices[start..end];
        let walls = lot
            .ring
            .iter()
            .zip(lot.ring.iter().cycle().skip(1))
            .map(|(a, b)| Segment::new(DVec2::new(a.x, a.z), DVec2::new(b.x, b.z)))
            .collect::<Vec<_>>();
        let mut targets = HashMap::new();
        for face in indices.chunks_exact(3) {
            let ids = [0, 1, 2].map(|k| base + face[k] as usize);
            let xyz = ids.map(|i| DVec3::from_array(geo.vertices[i].pos.map(f64::from)));
            if !ground.conflicts(xyz) {
                continue;
            }
            for i in ids {
                let at = geo.vertices[i].pos;
                let p = DVec2::new(at[0].into(), at[2].into());
                if point_in_polygon(p.x, p.y, &lot.ring) {
                    continue;
                }
                let Some(edge) = walls
                    .iter()
                    .map(|seg| seg.nearest(p))
                    .min_by(|a, b| a.distance_squared(p).total_cmp(&b.distance_squared(p)))
                else {
                    continue;
                };
                if edge.distance_squared(p) > 0.015 * 0.015 {
                    targets.insert(i, edge);
                }
            }
        }
        moved += targets.len();
        for (i, p) in targets {
            geo.vertices[i].pos[0] = p.x as f32;
            geo.vertices[i].pos[2] = p.y as f32;
        }
    }
    if moved == 0 {
        return;
    }
    // Repack only indices. Existing mesh bases, material slots, vertex order
    // and all non-kit triangle streams remain unchanged.
    let mut dst = 0;
    for obj in &mut geo.objects {
        let begin = obj.first_index as usize;
        let end = begin + obj.index_count as usize;
        let base = obj.base_vertex as usize;
        let first = dst;
        for i in (begin..end).step_by(3) {
            let ids = [geo.indices[i], geo.indices[i + 1], geo.indices[i + 2]];
            if obj.kind == ObjectKind::Kit as u32 {
                let [a, b, c] = ids
                    .map(|j| DVec3::from_array(geo.vertices[base + j as usize].pos.map(f64::from)));
                if (b - a).cross(c - a).length_squared() <= 1e-12 {
                    continue;
                }
            }
            geo.indices[dst..dst + 3].copy_from_slice(&ids);
            dst += 3;
        }
        obj.first_index = first as u32;
        obj.index_count = (dst - first) as u32;
    }
    geo.indices.truncate(dst);
    println!("public walk clearance: {moved} projected kit vertices");
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sloping_ramp_detects_low_spans_but_not_a_high_canopy() {
        let floor = Floor::new([
            DVec3::new(0., 0., 0.),
            DVec3::new(1., 0.1, 0.),
            DVec3::new(0., 0., 1.),
        ])
        .unwrap();
        let low = [
            DVec3::new(-1., 1.2, 0.5),
            DVec3::new(2., 1.2, 0.5),
            DVec3::new(0.5, 1.2, -1.),
        ];
        assert!(floor.overlaps(low));
        assert!(!floor.overlaps(low.map(|v| v + DVec3::Y * 1.3)));
        assert!(!floor.overlaps(low.map(|v| v - DVec3::Y * 1.2)));
        assert!(!floor.overlaps(low.map(|v| v + DVec3::Z * 3.)));
    }
}
