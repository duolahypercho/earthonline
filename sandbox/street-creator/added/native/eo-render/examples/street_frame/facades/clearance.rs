//! The normal kit limits projections against its plan bounds. An irregular
//! patch can put a neighboring lot or a mapped approach inside those bounds.
use super::{Patch, entry_height, game_xz};
use anyhow::Result;
use eo_kit::{
    archetypes::stucco_row::PEDESTRIAN_HEADROOM_M,
    frame::{P2, point_in_polygon},
    pipeline::LoadedRecord,
};
use eo_render::scene::Vertex;
use eo_street::{BuildingIndex, StreetOptions, options::OPTIONS_JSON};
use glam::{DVec2, Vec3};

#[derive(Clone, Copy)]
pub(super) struct Segment {
    start: DVec2,
    span: DVec2,
}

impl Segment {
    pub(super) fn new(start: DVec2, end: DVec2) -> Self {
        Self {
            start,
            span: end - start,
        }
    }

    pub(super) fn nearest(self, at: DVec2) -> DVec2 {
        let t = (at - self.start).dot(self.span) / self.span.length_squared().max(1e-12);
        self.start + self.span * t.clamp(0.0, 1.0)
    }
}

struct Walk {
    axis: Segment,
    radius: f64,
    floor: f64,
}

pub(super) struct Clearance {
    lots: BuildingIndex,
    walks: Vec<Walk>,
}

impl Clearance {
    pub(super) fn new(patch: &Patch, records: &[LoadedRecord]) -> Result<Self> {
        let lots = BuildingIndex::new(
            records
                .iter()
                .map(|rec| rec.polygon.iter().map(|p| [p.x, p.z]).collect())
                .collect(),
        );
        let width = StreetOptions::parse(OPTIONS_JSON)?.sidewalk_clear_path_min;
        let mut walks = Vec::new();
        for entry in patch.frontage.entrances.values().flatten() {
            let Some(y) = entry_height(patch, entry.at, entry.out) else {
                continue;
            };
            let radius = entry.width.max(width) * 0.5;
            for pair in entry.axis.windows(2) {
                let point = |p| DVec2::from_array(game_xz(patch.origin, p));
                walks.push(Walk {
                    axis: Segment::new(point(pair[0]), point(pair[1])),
                    radius,
                    floor: patch.origin[1] + y,
                });
            }
        }
        Ok(Self { lots, walks })
    }

    pub(super) fn trim(
        &self,
        owner: u32,
        ring: &[P2],
        vertices: &mut [Vertex],
        indices: &mut Vec<u32>,
    ) {
        let walls = ring
            .iter()
            .zip(ring.iter().cycle().skip(1))
            .map(|(a, b)| Segment::new(DVec2::new(a.x, a.z), DVec2::new(b.x, b.z)))
            .collect::<Vec<_>>();
        let mut changed = false;
        let mut protected = vec![false; vertices.len()];
        // Include the entire incident face. A long wall band can span an
        // entrance even when its end vertices miss the protected width.
        for face in indices.chunks_exact(3) {
            let p = [face[0], face[1], face[2]].map(|i| vertices[i as usize].pos.map(f64::from));
            let xy = p.map(|[x, _, z]| DVec2::new(x, z));
            let min = xy[0].min(xy[1]).min(xy[2]);
            let max = xy[0].max(xy[1]).max(xy[2]);
            let y = p[0][1].min(p[1][1]).min(p[2][1]);
            let touches_path = self.walks.iter().any(|walk| {
                if y > walk.floor + PEDESTRIAN_HEADROOM_M {
                    return false;
                }
                let a = walk.axis.start;
                let b = a + walk.axis.span;
                let padding = DVec2::splat(walk.radius);
                (min - padding).cmple(a.max(b)).all() && (max + padding).cmpge(a.min(b)).all()
            });
            let touches_lot = !touches_path
                && (0..3).any(|i| {
                    let at = xy[i];
                    let end = xy[(i + 1) % 3];
                    if at.distance_squared(end) < 0.04 {
                        return false;
                    }
                    [0.25, 0.5, 0.75].into_iter().any(|t| {
                        let sample = at.lerp(end, t);
                        self.lots
                            .at(sample.x, sample.y)
                            .is_some_and(|slot| slot != owner)
                    })
                });
            if touches_path || touches_lot {
                for &i in face {
                    protected[i as usize] = true;
                }
            }
        }
        for (vertex, touches_path) in vertices.iter_mut().zip(protected) {
            let [x, _, z] = vertex.pos.map(f64::from);
            if point_in_polygon(x, z, ring) {
                continue;
            }
            let at = DVec2::new(x, z);
            if !touches_path && !self.lots.contains(x, z) {
                let nearby = self.lots.rings_in_aabb(x - 1.2, x + 1.2, z - 1.2, z + 1.2);
                if nearby.len() < 2 {
                    continue;
                }
            }
            let Some(point) = walls
                .iter()
                .map(|wall| wall.nearest(at))
                .min_by(|a, b| a.distance_squared(at).total_cmp(&b.distance_squared(at)))
            else {
                continue;
            };
            vertex.pos[0] = point.x as f32;
            vertex.pos[2] = point.y as f32;
            changed = true;
        }
        if changed {
            // A projected cap can become flat against a wall. Do not upload
            // its collapsed triangles or change the kit's material IDs.
            let mut kept = 0;
            for start in (0..indices.len()).step_by(3) {
                let [a, b, c] = [indices[start], indices[start + 1], indices[start + 2]]
                    .map(|idx| Vec3::from_array(vertices[idx as usize].pos));
                if (b - a).cross(c - a).length_squared() > 1e-12 {
                    indices.copy_within(start..start + 3, kept);
                    kept += 3;
                }
            }
            indices.truncate(kept);
        }
    }
}
