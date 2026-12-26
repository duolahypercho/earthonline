//! Keep the physical sidewalk surface category for walk and collision tests.
//! The export sidecar records only explicitly tagged pedestrian paving.
use eo_streetscape::{
    StreetscapeWorld,
    geom2d::{P2, bbox, point_in_polygon},
    paving_material::{PavingMaterial, ResolutionTier, ResolvedPaving, unpack_material_id},
};
use std::collections::BTreeMap;

struct Footprint<'a> {
    ring: &'a [P2],
    bounds: (P2, P2),
    material: PavingMaterial,
}

#[derive(Default)]
pub(super) struct TrailSurfaces<'a> {
    footprints: Vec<Footprint<'a>>,
    pub triangles: BTreeMap<&'static str, BTreeMap<&'static str, Vec<usize>>>,
}

impl<'a> TrailSurfaces<'a> {
    pub fn from_world(world: &'a StreetscapeWorld) -> Self {
        let mut out = Self::default();
        let Some(plan) = &world.paving_plan else { return out };
        let pedestrian = |ci: usize| {
            let c = &world.network.corridors[ci];
            c.is_pedestrian_only() && !c.stairway && c.level_id == 0
        };
        for corridor in &world.junctions.trimmed_corridors {
            let ci = corridor.corridor_idx;
            if pedestrian(ci) {
                for ring in corridor.all_carriageway_polygons() {
                    out.add(ring, plan.corridors[ci]);
                }
            }
        }
        for (j, paving) in world.junctions.junctions.iter().zip(&plan.junctions) {
            if !j.leg_mouths.is_empty() && j.leg_mouths.iter().all(|m| pedestrian(m.corridor_idx)) {
                out.add(&j.polygon, *paving);
            }
        }
        out
    }

    fn add(&mut self, ring: &'a [P2], paving: ResolvedPaving) {
        if ring.len() >= 3 && paving.sidewalk_tier == ResolutionTier::OsmTag
            && !paving.sidewalk.is_scored_concrete()
        {
            self.footprints.push(Footprint { ring, bounds: bbox(ring), material: paving.sidewalk });
        }
    }

    pub fn record(&mut self, core: bool, index: usize, material_id: u8, vertices: [[f32; 3]; 3]) {
        let Some((material, _)) = unpack_material_id(material_id) else { return };
        if material.is_scored_concrete() { return; }
        let center = [0, 2].map(|axis| vertices.iter().map(|p| p[axis] as f64).sum::<f64>() / 3.);
        let tagged = self.footprints.iter().any(|f| {
            f.material == material && (0..2).all(|i| f.bounds.0[i] <= center[i] && center[i] <= f.bounds.1[i])
                && point_in_polygon(center, f.ring)
        });
        if tagged {
            let node = if core { "street_sidewalk" } else { "halo_sidewalk" };
            self.triangles.entry(node).or_default().entry(material.as_token()).or_default().push(index);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use eo_streetscape::paving_material::{CurbMaterial, pack_material_id};

    #[test]
    fn only_tagged_path_triangles_are_assigned_to_the_correct_mesh() {
        let ring = [[0., 0.], [2., 0.], [2., 2.], [0., 2.]];
        let material = PavingMaterial::Compacted;
        let id = pack_material_id(material, CurbMaterial::ConcreteCurb);
        let triangle = [[0., 1., 0.], [1., 1., 0.], [1., 1., 1.]];
        let mut surfaces = TrailSurfaces::default();
        surfaces.record(true, 0, id, triangle);
        assert!(surfaces.triangles.is_empty());
        surfaces.footprints.push(Footprint { ring: &ring, bounds: bbox(&ring), material });
        surfaces.record(true, 2, id, triangle);
        surfaces.record(false, 4, id, triangle);
        surfaces.record(false, 5, 0, triangle);
        surfaces.record(true, 8, id, triangle.map(|[x, y, z]| [x + 10., y, z]));
        assert_eq!(surfaces.triangles["street_sidewalk"]["compacted"], [2]);
        assert_eq!(surfaces.triangles["halo_sidewalk"]["compacted"], [4]);
    }
}
