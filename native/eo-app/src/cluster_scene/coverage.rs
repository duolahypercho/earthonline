//! Diagnostic static selection and object namespaces.
use super::{cell_center, opaque_candidate, rank_candidates};
use crate::World;
use eo_render::{Renderer, scene::GpuObject};
use glam::Vec3;
use serde_json::{Value, json};

pub(crate) struct Startup {
    pub(super) eye: [f32; 2],
    pub(super) shortlist: Vec<u32>,
    pub(super) material_filter_applied: bool,
    pub(super) post_filter: Vec<u32>,
    pub(super) cooked_parents: Vec<u32>,
}

impl Startup {
    fn report(&self, objects: &[GpuObject]) -> Value {
        json!({
            "eye_xz_m": self.eye,
            "cell_center_xz_m": cell_center(self.eye),
            "source_shortlist": describe(objects, &self.shortlist),
            "material_filter_applied": self.material_filter_applied,
            "post_filter": describe(objects, &self.post_filter),
            "cooked_parents": describe(objects, &self.cooked_parents),
        })
    }
}

/// Exclusive end offsets in the renderer input object array. Empty arenas
/// have equal start and end, including when the default arena stores base 0.
pub(crate) struct Coverage {
    startup: Option<Startup>,
    ends: [usize; 5],
}

impl Coverage {
    pub(crate) fn new(startup: Option<Startup>, ends: [usize; 5], world: &World) -> Self {
        let coverage = Self { startup, ends };
        eprintln!(
            "city coverage startup: {}",
            json!({
                "namespace": "sf",
                "static_source_objects": world.scene.objects.len(),
                "static_material_rows": world.authored.materials.gpu.len(),
                "arena_ranges_half_open": coverage.ranges(),
                "static_selection": coverage.startup.as_ref().map(|s| s.report(&world.scene.objects)),
            })
        );
        coverage
    }

    fn ranges(&self) -> Value {
        let [source, models, kit, street, structures] = self.ends;
        json!({
            "static_source": [0, source],
            "models": [source, models],
            "kit": [models, kit],
            "street": [kit, street],
            "structures": [street, structures],
            "renderer_input_objects": structures,
        })
    }

    pub(crate) fn frame(&self, world: &World, renderer: &Renderer, eye: Vec3, frame_id: u64) {
        if let Some(scene) = renderer.planet_scene() {
            let local = eye.as_dvec3().to_array();
            eprintln!(
                "city coverage frame: {}",
                json!({
                    "frame_id": frame_id,
                    "namespace": "regional",
                    "sf_early_probe": "skipped_regional_namespace",
                    "eye_local_m": local,
                    "eye_ecef_m": scene.frame.world(local).0,
                    "origin_ecef_m": scene.frame.world([0.; 3]).0,
                    "registered_objects": scene.objects.len(),
                    "building_draw_objects": scene.buildings.objects.len(),
                    "registered_building_primitives": scene.buildings.primitives.len(),
                    "triangles": scene.triangles(),
                    "geometry_bytes": scene.bytes(),
                })
            );
            return;
        }
        let objects = &world.scene.objects;
        let xz = [eye.x, eye.z];
        // A diagnostic shortlist only. Never offer it back to the renderer.
        let around_eye = xz.iter().all(|v| v.is_finite()).then(|| {
            // This is only a bounds/kind/parent estimate. Ranking still
            // applies the real parent and index budgets before opacity.
            let mut nearby = std::collections::BTreeMap::<u32, [u64; 4]>::new();
            let shortlist = rank_candidates(objects, xz, |o| {
                let bin = nearby.entry(o.object_kind()).or_default();
                let n = u64::from(o.index_count / 3);
                bin[0] += 1;
                bin[1] += n;
                if opaque_candidate(o, &world.authored.materials.gpu) {
                    bin[2] += 1;
                    bin[3] += n;
                }
            });
            let opaque: Vec<_> = shortlist
                .iter()
                .copied()
                .filter(|&id| {
                    opaque_candidate(&objects[id as usize], &world.authored.materials.gpu)
                })
                .collect();
            let installed = self
                .startup
                .as_ref()
                .map(|s| s.cooked_parents.as_slice())
                .unwrap_or_default();
            let overlap: Vec<_> = opaque
                .iter()
                .copied()
                .filter(|id| installed.contains(id))
                .collect();
            json!({
                "cell_center_xz_m": cell_center(xz),
                "before_ranking_by_kind": nearby,
                "before_ranking_columns": ["parents","triangles","opaque_parents","opaque_triangles"],
                "parent_limit": super::MAX_PARENTS,
                "index_limit": super::MAX_INDICES,
                "source_shortlist": describe(objects, &shortlist),
                "opaque_pre_vertex_eligibility": describe(objects, &opaque),
                "opaque_already_cooked": describe(objects, &overlap),
            })
        });
        let cluster = super::stats(renderer).map(|mut stats| {
            // Retain serial-associated state without the optional visible samples.
            if let Some(map) = stats.as_object_mut() {
                map.remove("visible_samples");
            }
            stats
        });
        eprintln!(
            "city coverage frame: {}",
            json!({
                "frame_id": frame_id,
                "namespace": "sf",
                "eye_m": eye.to_array(),
                "sf_early_probe": "requires_same_frame_renderer_receipt",
                "static_material_rows": world.authored.materials.gpu.len(),
                "static_source_objects": objects.len(),
                "arena_ranges_half_open": self.ranges(),
                "static_selection": self.startup.as_ref().map(|s| s.report(objects)),
                "camera_shortlist": around_eye,
                "cluster_feedback_previous_submissions": cluster,
            })
        );
    }
}

/// Lists are bounded by the static selection cap. IDs are scene-array indices,
/// materials are parent GPU rows, triangles are complete source index triples
/// before vertex validation, hierarchy or visibility.
fn describe(objects: &[GpuObject], ids: &[u32]) -> Value {
    let mut indices = 0u64;
    let mut triangles = 0u64;
    let mut by_id = Vec::with_capacity(ids.len());
    for &id in ids {
        let Some(object) = objects.get(id as usize) else {
            return json!({"invalid_object_id": id});
        };
        indices += u64::from(object.index_count);
        triangles += u64::from(object.index_count / 3);
        by_id.push([
            id,
            object.material,
            object.kind,
            object.lod_role,
            object.index_count,
        ]);
    }
    json!({
        "objects": ids.len(),
        "source_indices": indices,
        "source_complete_triangles": triangles,
        "row_fields": ["object_id", "material_id", "kind_bits", "lod_role", "source_indices"],
        "rows": by_id,
    })
}

#[cfg(test)]
mod tests {
    use super::super::candidates;
    use super::*;
    use eo_render::{
        authored::{F_ALPHA_MASK, GpuMaterial},
        scene::{self, ObjectKind},
    };

    #[test]
    fn cells_follow_negative_and_exact_boundaries() {
        assert_eq!(cell_center([-0.1, -256.]), [-128., -128.]);
        assert_eq!(cell_center([-256.1, 0.]), [-384., 128.]);
        assert_eq!(cell_center([256., 255.9]), [384., 128.]);
    }

    #[test]
    fn shortlist_includes_distance_boundary_and_excludes_beyond() {
        let edge = GpuObject::new(
            ObjectKind::Landmark,
            [640., 0., 0.],
            [641., 2., 2.],
            0,
            12,
            0,
        );
        let beyond = GpuObject::new(
            ObjectKind::Landmark,
            [640.25, 0., 0.],
            [641., 2., 2.],
            0,
            12,
            0,
        );
        assert_eq!(candidates(&[edge, beyond], [0., 0.]), vec![0]);
    }

    #[test]
    fn source_census_observes_eligible_overflow_without_changing_selection() {
        let edge = GpuObject::new(ObjectKind::Landmark, [0.; 3], [1.; 3], 0, 12, 0);
        let objects = vec![edge; super::super::MAX_PARENTS + 5];
        let mut n = 0;
        let picked = rank_candidates(&objects, [0., 0.], |_| n += 1);
        assert_eq!(n, objects.len());
        assert_eq!(picked.len(), super::super::MAX_PARENTS);
        assert_eq!(picked, candidates(&objects, [0., 0.]));
    }

    #[test]
    fn parent_opaque_filter_matches_production() {
        let material = GpuMaterial::vertex_colour();
        let mut masked = material;
        masked.flags |= F_ALPHA_MASK;
        let mut partial = material;
        partial.base[3] = 0.5;
        let rows = [material, masked, partial];
        let mut object = GpuObject::new(ObjectKind::Landmark, [0.; 3], [1.; 3], 0, 12, 0);
        object.material = 0;
        assert!(opaque_candidate(&object, &rows));
        for id in [1, 2, 3] {
            object.material = id;
            assert!(!opaque_candidate(&object, &rows));
        }
        object.material = 0;
        object.kind |= scene::BLEND_BIT;
        assert!(!opaque_candidate(&object, &rows));
    }

    #[test]
    fn source_summary_keeps_ids_and_counts_complete_triples() {
        let a = GpuObject::new(ObjectKind::Landmark, [0.; 3], [1.; 3], 0, 14, 0);
        let b = GpuObject::new(ObjectKind::Building, [0.; 3], [1.; 3], 0, 8, 0);
        let report = describe(&[a, b], &[1, 0]);
        assert_eq!(report["source_indices"], 22);
        assert_eq!(report["source_complete_triangles"], 6);
        assert_eq!(report["rows"][0][0], 1);
        assert_eq!(report["rows"][1][0], 0);
        assert_eq!(describe(&[a], &[1])["invalid_object_id"], 1);
    }
}
