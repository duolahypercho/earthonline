//! The material coordinates of a solved sidewalk, from the curb to the wall.
//! The local paving plan owns the surface and scoring (e.g. SF Better Streets
//! sidewalk paving and HALS CA-164 for Market Street). Clipping a frontage at
//! a tile edge must not restart the slab grid or change its wear seed.

use super::material_id_for;
use crate::blocks::{CityBlock, ExteriorWalkStrip};
use crate::geom2d::{
    P2, bbox, bboxes_overlap, dist, distance_to_ring_boundary, dot, len, normalize,
    project_point_to_segment, sub,
};
use crate::junction::JunctionLayout;
use crate::paving_material::{
    ResolutionTier, ResolvedPaving, ResolvedPavingPlan, apply_to_semantics, with_block_variation,
};
use crate::{StreetscapeWorld, SurfaceKind, VertexSemantics, sem_flags};

type Bounds = (P2, P2);
type Road<'a> = (Bounds, &'a [P2]);

pub(super) fn corridor_bounds(layout: &JunctionLayout) -> Vec<Bounds> {
    layout
        .trimmed_corridors
        .iter()
        .map(|tc| {
            let mut mn = [f64::INFINITY, f64::INFINITY];
            let mut mx = [f64::NEG_INFINITY, f64::NEG_INFINITY];
            for poly in tc.all_carriageway_polygons() {
                let (a, b) = bbox(poly);
                mn[0] = mn[0].min(a[0]);
                mn[1] = mn[1].min(a[1]);
                mx[0] = mx[0].max(b[0]);
                mx[1] = mx[1].max(b[1]);
            }
            (mn, mx)
        })
        .collect()
}

/// Prepare once for the local network. Both S9 and later frontage fills
/// use the same set of road boundaries, including disconnected pieces.
pub struct SidewalkSurfaces<'a> {
    layout: &'a JunctionLayout,
    paving: Option<&'a ResolvedPavingPlan>,
    pub(super) corridor_bounds: Vec<Bounds>,
    pub(super) ground_roads: Vec<Road<'a>>,
    pub(super) slope_cap_m: f64,
}

impl<'a> SidewalkSurfaces<'a> {
    pub fn new(world: &'a StreetscapeWorld) -> Self {
        Self::from_layout(
            &world.junctions,
            world.paving_plan.as_ref(),
            corridor_bounds(&world.junctions),
            world.blocks.walk_slope_cap_m(world.heights.curb_height_m),
        )
    }

    pub(super) fn from_layout(
        layout: &'a JunctionLayout,
        paving: Option<&'a ResolvedPavingPlan>,
        corridor_bounds: Vec<Bounds>,
        slope_cap_m: f64,
    ) -> Self {
        let ground_roads = layout
            .trimmed_corridors
            .iter()
            .filter(|tc| tc.level_id == 0)
            .flat_map(|tc| tc.all_carriageway_polygons())
            .chain(
                layout
                    .junctions
                    .iter()
                    .filter(|j| j.level_id == 0 && j.polygon.len() >= 3)
                    .map(|j| &j.polygon),
            )
            .map(|p| (bbox(p), p.as_slice()))
            .collect();
        Self {
            layout,
            paving,
            corridor_bounds,
            ground_roads,
            slope_cap_m,
        }
    }

    pub(super) fn roads_near(&self, bounds: Bounds) -> Vec<Road<'a>> {
        self.ground_roads
            .iter()
            .filter(|(rbb, _)| bboxes_overlap(bounds, *rbb, self.slope_cap_m + 2.0))
            .copied()
            .collect()
    }

    fn frame(
        &self,
        owner: u64,
        bounds: Bounds,
        kerb: Kerb<'a>,
        roads: Vec<Road<'a>>,
    ) -> SidewalkFrame<'a> {
        let corridors = if self.paving.is_some() {
            self.layout
                .trimmed_corridors
                .iter()
                .enumerate()
                .filter(|&(ci, tc)| {
                    tc.level_id == 0 && bboxes_overlap(bounds, self.corridor_bounds[ci], 8.0)
                })
                .map(|(ci, _)| ci)
                .collect()
        } else {
            Vec::new()
        };
        SidewalkFrame {
            owner,
            kerb,
            roads,
            corridors,
            layout: self.layout,
            paving: self.paving,
        }
    }

    pub fn block(&self, block: &'a CityBlock) -> SidewalkFrame<'a> {
        let bounds = bbox(&block.kerb_loop);
        self.frame(
            block.id,
            bounds,
            Kerb::Block(&block.kerb_loop),
            self.roads_near(bounds),
        )
    }

    pub fn exterior(&self, strip: &ExteriorWalkStrip) -> SidewalkFrame<'a> {
        let bounds = bbox(&strip.polygon);
        let roads = self.roads_near(bounds);
        let mut segments = Vec::new();
        for ring in std::iter::once(&strip.polygon).chain(&strip.holes) {
            for (i, &a) in ring.iter().enumerate() {
                let b = ring[(i + 1) % ring.len()];
                if dist(a, b) < 0.05 {
                    continue;
                }
                let mid = [(a[0] + b[0]) * 0.5, (a[1] + b[1]) * 0.5];
                if roads.iter().any(|&(bb, road)| {
                    bboxes_overlap((mid, mid), bb, 0.35)
                        && distance_to_ring_boundary(mid, road) <= 0.30
                }) {
                    segments.push([a, b]);
                }
            }
        }
        // Keep a single tangent even where the encoded gutter distance saturates.
        let corridor = strip.corridor_idx;
        let centerline = &self.layout.trimmed_corridors[corridor].centerline;
        let tangent = segments
            .iter()
            .max_by(|a, b| dist(a[0], a[1]).total_cmp(&dist(b[0], b[1])))
            .map(|&[a, b]| normalize(sub(b, a)))
            .filter(|&t| len(t) > 0.5)
            .unwrap_or_else(|| {
                if centerline.len() >= 2 {
                    normalize(sub(*centerline.last().unwrap(), centerline[0]))
                } else {
                    [1.0, 0.0]
                }
            });
        self.frame(
            strip.id,
            bounds,
            Kerb::Exterior {
                segments,
                tangent,
                corridor,
            },
            roads,
        )
    }
}

enum Kerb<'a> {
    Block(&'a [P2]),
    Exterior {
        segments: Vec<[P2; 2]>,
        tangent: P2,
        corridor: usize,
    },
}

/// Stable sidewalk ownership and metric coordinates for a block or open strip.
pub struct SidewalkFrame<'a> {
    owner: u64,
    kerb: Kerb<'a>,
    pub(super) roads: Vec<Road<'a>>,
    pub(super) corridors: Vec<usize>,
    layout: &'a JunctionLayout,
    paving: Option<&'a ResolvedPavingPlan>,
}

impl SidewalkFrame<'_> {
    pub(super) fn exterior_edges(&self) -> &[[P2; 2]] {
        match &self.kerb {
            Kerb::Exterior { segments, .. } => segments,
            Kerb::Block(_) => &[],
        }
    }

    /// Resolve once per face at its walk-side anchor. Prefer explicit survey
    /// and overlay assignments around corners, then the local rulebook.
    pub fn paving_at(&self, pt: P2) -> Option<ResolvedPaving> {
        let plan = self.paving?;
        let mut best: Option<(f64, usize)> = None;
        for &ci in &self.corridors {
            let tc = &self.layout.trimmed_corridors[ci];
            let mut d = f64::INFINITY;
            for edge in [&tc.left_kerb_edge, &tc.right_kerb_edge] {
                for seg in edge.windows(2) {
                    d = d.min(project_point_to_segment(pt, seg[0], seg[1]).2);
                }
            }
            if !d.is_finite() {
                continue;
            }
            let Some(&rp) = plan.corridors.get(ci) else {
                continue;
            };
            let bonus = if d <= 5.0
                && (rp.sidewalk_tier != ResolutionTier::RulebookDefault
                    || rp.curb_tier != ResolutionTier::RulebookDefault)
            {
                0.8
            } else {
                0.0
            };
            let score = d - bonus;
            if best.is_none_or(|b| score < b.0 - 1e-4) {
                best = Some((score, ci));
            }
        }
        let fallback = match &self.kerb {
            Kerb::Exterior { corridor, .. } => Some(*corridor),
            Kerb::Block(_) => None,
        };
        if let Some(ci) = best.map(|(_, ci)| ci).or(fallback) {
            if let Some(&rp) = plan.corridors.get(ci) {
                let face_id = self.owner
                    ^ self.layout.trimmed_corridors[ci]
                        .corridor_id
                        .rotate_left(17);
                return Some(with_block_variation(rp, face_id));
            }
        }
        // Isolated pedestrian island touching only junctions.
        let mut best_j: Option<(f64, usize)> = None;
        for (ji, j) in self.layout.junctions.iter().enumerate() {
            if j.level_id != 0 {
                continue;
            }
            let d = dist(pt, j.center);
            if best_j.is_none_or(|b| d < b.0) {
                best_j = Some((d, ji));
            }
        }
        best_j
            .and_then(|(_, ji)| plan.junctions.get(ji).copied())
            .map(|rp| with_block_variation(rp, self.owner))
    }

    pub fn vertex(&self, p: P2, paving: Option<ResolvedPaving>) -> VertexSemantics {
        let (uv, gutter) = match &self.kerb {
            Kerb::Block(ring) => (p, distance_to_ring_boundary(p, ring)),
            Kerb::Exterior {
                segments, tangent, ..
            } => {
                let uv = [dot(p, *tangent), dot(p, [-tangent[1], tangent[0]])];
                let d = segments
                    .iter()
                    .map(|&[a, b]| project_point_to_segment(p, a, b).2)
                    .reduce(f64::min)
                    .unwrap_or(0.5);
                (uv, d)
            }
        };
        let mut sem = VertexSemantics {
            surface_kind: SurfaceKind::Sidewalk as u8,
            material_id: material_id_for(SurfaceKind::Sidewalk),
            lane_id: 0,
            uv: uv.map(|c| c as f32),
            wheel_path_coord: -2.0,
            stop_line_dist_m: -1.0,
            gutter_dist_m: gutter.clamp(0.0, 6.0) as f32,
            wear_seed: self.owner as u32,
            flags: sem_flags::NO_PARK_ZONE,
        };
        if let Some(rp) = paving {
            apply_to_semantics(&mut sem, SurfaceKind::Sidewalk, rp);
        }
        sem
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::heights::FlatElevation;
    use crate::ingest::build_world_hardset_network;
    use crate::paving_material::{PavingMaterial, unpack_material_id};
    use eo_data::standards::Rulebook;

    #[test]
    fn surveyed_frontages_keep_block_paving_and_metric_coordinates_across_rulebooks() {
        for case in ["tokyo-shinjuku-lht-arterial", "amsterdam-rht-star-bikeway"] {
            let mut source = build_world_hardset_network(case).unwrap();
            for way in &mut source.ways {
                way.sidewalk_surface = Some("brick:herringbone".into());
            }
            let rb = Rulebook::bundled(&source.rulebook_id).unwrap();
            let world = StreetscapeWorld::build_with_build_options(
                &source,
                &rb,
                &FlatElevation(0.0),
                crate::StreetscapeBuildOptions {
                    real_paving: true,
                    surveyed_frontages: true,
                    ..Default::default()
                },
            )
            .unwrap();
            let surfaces = SidewalkSurfaces::new(&world);
            let mut checked = 0;
            for block in &world.blocks.blocks {
                let Some(ring) = &block.sidewalk_inner_loop else {
                    continue;
                };
                let frame = surfaces.block(block);
                for &point in ring {
                    let paving = frame.paving_at(point).unwrap();
                    let sem = frame.vertex(point, Some(paving));
                    assert_eq!(
                        unpack_material_id(sem.material_id).unwrap().0,
                        PavingMaterial::BrickHerringbone
                    );
                    assert_eq!(sem.wear_seed >> 16, (block.id as u32) >> 16);
                    assert_eq!(sem.wear_seed as u16, paving.block_variation.seed as u16);
                    assert_eq!(sem.uv, point.map(|v| v as f32));
                    let d = distance_to_ring_boundary(point, &block.kerb_loop);
                    assert_eq!(sem.gutter_dist_m, d.min(6.0) as f32);
                    checked += 1;
                }
            }
            assert!(checked > 0, "{case} did not exercise an enclosed sidewalk");
        }
    }
}
