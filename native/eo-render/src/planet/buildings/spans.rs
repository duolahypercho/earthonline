//! Exact source spans for a bounded regional camera cut. All opaque kit
//! objects keep their original indices and signed base vertices. Any missing
//! or unsupported opaque owner leaves the entire cut on the ordinary draw.

use super::Buildings;
use crate::{
    cluster_draw::regional::NATIVE_CAP,
    cluster_geometry::{CLUSTER_TRIANGLES, Cluster, MISSING, submission},
    kit::is_glass_part,
    scene::{LOD_ALWAYS, ObjectKind},
};

const LEAF_INDICES: usize = 3 * CLUSTER_TRIANGLES;

#[derive(Debug)]
pub(crate) struct Plan {
    pub(crate) leaves: Vec<Cluster>,
    pub(crate) routes: Vec<u32>,
}

impl Plan {
    pub(crate) fn from_batch(buildings: &Buildings, batch: &submission::Batch<'_>) -> Option<Self> {
        let objects = &buildings.objects;
        if objects.len() > NATIVE_CAP
            || batch.object_ids.is_empty()
            || batch.object_ids.len() > objects.len()
            || !batch.uv0_objects.is_empty()
        {
            return None;
        }

        // The admission batch retains producer order; the GPU table uses
        // scene IDs. Mark each accepted source once, then walk the original
        // object table so the emitted leaf ordering is stable.
        let mut routes = vec![0; objects.len()];
        for &id in &batch.object_ids {
            let object = objects.get(id as usize)?;
            let route = routes.get_mut(id as usize)?;
            if *route != 0 || is_glass_part(object) || batch.lookup(id).is_none() {
                return None;
            }
            *route = 2;
        }

        // Require exact non-glass coverage and size the plan before visiting
        // index ranges. A partial plan would leave unowned opaque geometry.
        let mut leaf_count = 0usize;
        for (object, &route) in objects.iter().zip(&routes) {
            if object.kind != ObjectKind::Kit as u32 || object.lod_role != LOD_ALWAYS || object.copy != 0 {
                return None;
            }
            if is_glass_part(object) {
                continue;
            }
            if route != 2 || object.index_count == 0 || object.index_count % 3 != 0 {
                return None;
            }
            leaf_count = leaf_count.checked_add((object.index_count as usize).div_ceil(LEAF_INDICES))?;
            if leaf_count > NATIVE_CAP {
                return None;
            }
        }

        let mut leaves = Vec::with_capacity(leaf_count);
        for (object_id, (object, &route)) in objects.iter().zip(&routes).enumerate() {
            if route == 0 {
                continue;
            }
            if (0..3).any(|axis| {
                !object.min[axis].is_finite()
                    || !object.max[axis].is_finite()
                    || object.min[axis] > object.max[axis]
            }) {
                return None;
            }
            let end = object.first_index.checked_add(object.index_count)?;
            let indices = buildings.indices.get(object.first_index as usize..end as usize)?;
            let mut first = object.first_index;
            for chunk in indices.chunks(LEAF_INDICES) {
                let mut min = [f32::INFINITY; 3];
                let mut max = [f32::NEG_INFINITY; 3];
                for &index in chunk {
                    let vertex = buildings.vertices.get(index.checked_add_signed(object.base_vertex)? as usize)?;
                    for axis in 0..3 {
                        let x = vertex.pos[axis];
                        if !x.is_finite() || !(object.min[axis]..=object.max[axis]).contains(&x) {
                            return None;
                        }
                        min[axis] = min[axis].min(x);
                        max[axis] = max[axis].max(x);
                    }
                }
                let count = chunk.len() as u32;
                leaves.push(Cluster {
                    min,
                    object_id: object_id as u32,
                    max,
                    error_m: 0.,
                    coarse_first: first,
                    coarse_count: count,
                    fine_first: 0,
                    fine_count: 0,
                    page: MISSING,
                    parent: 0,
                    children: 0,
                    source_or_cone: 0,
                });
                first = first.checked_add(count)?;
            }
        }
        debug_assert_eq!(leaves.len(), leaf_count);
        Some(Self { leaves, routes })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        authored::{F_GLASS, GpuMaterial, MaterialTable},
        cluster_geometry::submission::{Key, Primitive},
        kit::GLASS_PART_MARK,
        scene::{GpuObject, Vertex},
    };

    fn fixture() -> (Buildings, MaterialTable) {
        let mut table = MaterialTable::new();
        let glass = table.named("regional-test-glass", GpuMaterial {
            flags: F_GLASS,
            ..GpuMaterial::vertex_colour()
        });
        let vertices = [
            [99., 99., 99.], // never referenced by either admitted object
            [0., 0., 0.], [1., 0., 0.], [0., 1., 0.],
            [10., 2., 3.], [11., 2., 3.], [10., 3., 3.],
            [20., 0., -2.], [21., 0., -2.], [20., 1., -2.],
        ].map(|pos| Vertex { pos, normal: 0, color: 0 });
        let mut indices = vec![u32::MAX; 3];
        for _ in 0..CLUSTER_TRIANGLES {
            indices.extend([0, 1, 2]);
        }
        indices.extend([3, 4, 5, 5, 4, 3]);
        let a = GpuObject::new(ObjectKind::Kit, [0., 0., 0.], [11., 3., 3.],
            3, (LEAF_INDICES + 6) as u32, 1);
        let g = GpuObject {
            material: glass,
            far_index_count: GLASS_PART_MARK,
            ..GpuObject::new(ObjectKind::Kit, [0., 0., 0.], [1., 1., 0.],
                indices.len() as u32, 3, 1)
        };
        indices.extend([0, 1, 2]);
        let b = GpuObject::new(ObjectKind::Kit, [20., 0., -2.], [21., 1., -2.],
            indices.len() as u32, 12, -7);
        for _ in 0..4 {
            indices.extend([14, 15, 16]);
        }
        let mut buildings = Buildings {
            vertices: vertices.to_vec(),
            indices,
            objects: vec![a, g, b],
            ..Default::default()
        };
        // Intentionally admit in a different order from the scene table.
        for scene_id in [2, 1, 0] {
            let material = buildings.objects[scene_id as usize].material;
            buildings.primitives.push(Primitive {
                key: Key { source: "region-test".into(), object: 13, part: scene_id },
                revision: [scene_id as u8; 32],
                scene_id,
                original_material: material,
                resolved_material: material,
                rigid: true,
            });
        }
        (buildings, table)
    }

    #[test]
    fn regional_spans_preserve_scene_order_and_exact_signed_ranges() {
        let (buildings, table) = fixture();
        let batch = submission::validate(&buildings.vertices, &buildings.indices,
            &buildings.objects, &table, &buildings.primitives).unwrap();
        assert_eq!(batch.object_ids, [2, 0]);
        let plan = Plan::from_batch(&buildings, &batch).unwrap();
        assert_eq!(plan.routes, [2, 0, 2]);
        let expected = [
            (0, 3, LEAF_INDICES as u32, [0., 0., 0.], [1., 1., 0.]),
            (0, 3 + LEAF_INDICES as u32, 6, [10., 2., 3.], [11., 3., 3.]),
            (2, buildings.objects[2].first_index, 12, [20., 0., -2.], [21., 1., -2.]),
        ];
        assert_eq!(plan.leaves.len(), expected.len());
        for (leaf, (object_id, first, count, min, max)) in plan.leaves.iter().zip(expected) {
            assert_eq!((leaf.object_id, leaf.coarse_first, leaf.coarse_count), (object_id, first, count));
            assert_eq!((leaf.min, leaf.max), (min, max));
            assert_eq!(leaf.error_m, 0.);
            assert_eq!(leaf.page, MISSING);
            assert_eq!([leaf.parent, leaf.children, leaf.source_or_cone, leaf.fine_first, leaf.fine_count], [0; 5]);
        }
    }

    #[test]
    fn regional_spans_reject_a_partial_or_ambiguous_opaque_batch() {
        let (mut buildings, table) = fixture();
        let mut batch = submission::validate(&buildings.vertices, &buildings.indices,
            &buildings.objects, &table, &buildings.primitives).unwrap();
        batch.object_ids.push(2);
        assert!(Plan::from_batch(&buildings, &batch).is_none());
        batch.object_ids = vec![2, 1, 0];
        assert!(Plan::from_batch(&buildings, &batch).is_none());
        drop(batch);

        // An ordinary (non-rigid) opaque primitive does not enter the batch.
        buildings.primitives[0].rigid = false;
        let batch = submission::validate(&buildings.vertices, &buildings.indices,
            &buildings.objects, &table, &buildings.primitives).unwrap();
        assert_eq!(batch.object_ids, [0]);
        assert!(Plan::from_batch(&buildings, &batch).is_none());
    }

    #[test]
    fn regional_spans_reject_invalid_source_ranges_and_bounds() {
        let (mut buildings, table) = fixture();
        let batch = submission::validate(&buildings.vertices, &buildings.indices,
            &buildings.objects, &table, &buildings.primitives).unwrap();
        // A stale admission cannot cause a malformed or partial replay.
        let a = buildings.objects[0];
        buildings.objects[0].index_count = 13;
        assert!(Plan::from_batch(&buildings, &batch).is_none());
        buildings.objects[0] = a;
        buildings.objects[0].first_index = u32::MAX - 2;
        assert!(Plan::from_batch(&buildings, &batch).is_none());
        buildings.objects[0] = a;
        buildings.indices[a.first_index as usize] = u32::MAX;
        assert!(Plan::from_batch(&buildings, &batch).is_none());
        buildings.indices[a.first_index as usize] = 0;
        let b = buildings.objects[2];
        buildings.indices[b.first_index as usize] = 0; // underflow at signed base -7
        assert!(Plan::from_batch(&buildings, &batch).is_none());
        buildings.indices[b.first_index as usize] = 14;
        buildings.vertices[1].pos[0] = f32::NAN;
        assert!(Plan::from_batch(&buildings, &batch).is_none());
        buildings.vertices[1].pos[0] = -1.;
        assert!(Plan::from_batch(&buildings, &batch).is_none());
    }

    #[test]
    fn regional_spans_bound_both_tables_before_source_walk() {
        let (mut buildings, table) = fixture();
        let batch = submission::validate(&buildings.vertices, &buildings.indices,
            &buildings.objects, &table, &buildings.primitives).unwrap();
        let a = buildings.objects[0];
        buildings.objects[0].index_count = ((NATIVE_CAP + 1) * LEAF_INDICES) as u32;
        assert!(Plan::from_batch(&buildings, &batch).is_none());
        buildings.objects[0] = a;
        buildings.objects.resize(NATIVE_CAP + 1, a);
        assert!(Plan::from_batch(&buildings, &batch).is_none());
    }
}
