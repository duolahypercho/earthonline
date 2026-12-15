//! Bounded selection of initial static building meshes. Dynamic model and
//! street arenas retain their existing streaming and never share index pages.
use crate::{Args, World};
use eo_render::{
    cluster_geometry::{self, Cooked},
    scene::{self, ObjectKind},
};
use serde_json::{Value, json};

const MAX_PARENTS: usize = 128;
const MAX_INDICES: usize = 1_200_000;
const CELL_M: f32 = 256.0;

fn candidates(objects: &[scene::GpuObject], eye: [f32; 2]) -> Vec<u32> {
    let center = eye.map(|v| ((v / CELL_M).floor() + 0.5) * CELL_M);
    let mut ranked = std::collections::BinaryHeap::new();
    for (id, o) in objects.iter().enumerate() {
        if o.copy != 0
            || o.kind & scene::BLEND_BIT != 0
            || o.index_count < 12
            || o.index_count as usize > MAX_INDICES
            || !matches!(
                o.lod_role,
                scene::LOD_ALWAYS | scene::LOD_NEAR | scene::LOD_LANDMARK_NEAR
            )
        {
            continue;
        }
        let kind = o.object_kind();
        let detailed = kind == ObjectKind::Landmark as u32 || kind == ObjectKind::Model as u32;
        if !detailed && kind != ObjectKind::Building as u32 {
            continue;
        }
        let axis = |i: usize, x: f32| (o.min[i] - x).max(x - o.max[i]).max(0.0);
        let distance = axis(0, center[0]).max(axis(2, center[1]));
        if distance > CELL_M * 2.0 || !distance.is_finite() {
            continue;
        }
        // Prefer detailed static geometry. Reuse one cook throughout a cell.
        ranked.push((
            !detailed,
            distance.to_bits(),
            std::cmp::Reverse(o.index_count),
            id as u32,
        ));
        if ranked.len() > MAX_PARENTS {
            ranked.pop();
        }
    }
    let mut left = MAX_INDICES;
    ranked
        .into_sorted_vec()
        .into_iter()
        .filter_map(|(_, _, size, id)| {
            left = left.checked_sub(size.0 as usize)?;
            Some(id)
        })
        .collect()
}

pub fn prepare(world: &World, args: &Args) -> anyhow::Result<Option<Cooked>> {
    let cg = crate::last_switch("cluster-geometry");
    if cg == Some(false) || (cg != Some(true) && !eo_render::pbr_pipeline::cluster_hzb()) {
        return Ok(None);
    }
    let start = std::time::Instant::now();
    let eye = crate::bench::shots::first_camera(world, args, 1.0)?
        .map_or_else(crate::bench::spawn, |c| [c.eye.x, c.eye.z]);
    let s = &world.scene;
    let ids = candidates(&s.objects, eye);
    let dir = crate::cache_dir(args)
        .filter(|_| crate::last_switch("cluster-cache") != Some(false))
        .map(|p| p.join("geometry"));
    let mut cooked =
        cluster_geometry::cook_cached(&s.vertices, &s.indices, &s.objects, &ids, dir.as_deref())?;
    eprintln!(
        "startup: cluster geometry {:.2} ms, cache hit {}, {} objects, {} clusters, {} pages, eye {:?}",
        start.elapsed().as_secs_f64() * 1e3,
        cooked.cache_hit,
        cooked.object_ids.len(),
        cooked.clusters.len(),
        cooked.pages.len(),
        eye
    );
    cooked.stream_kit = Some(cluster_geometry::KitConfig {
        cache_dir: dir.map(|p| p.join("kit")),
    });
    Ok(Some(cooked))
}

pub fn stats(r: &eo_render::Renderer) -> Option<Value> {
    let c = r.cluster_draw.as_ref()?;
    let s = c.stats();
    let mut result = json!({
        "submitted_serial":s.submitted_serial, "consumed_serial":s.consumed_serial,
        "missed_copies":s.missed_copies,
        "objects":s.objects, "clusters":s.clusters, "pages":s.pages, "slots":s.slots,
        "resident_pages":s.resident_pages, "peak_resident_pages":s.peak_resident_pages,
        "pinned_index_bytes":s.pinned_index_bytes, "gpu_buffer_bytes":s.buffer_bytes, "requested_pages":s.requested_pages,
        "missing_pages":s.missing_pages, "uploaded_pages":s.uploaded_pages,
        "bytes_streamed":s.uploaded_bytes, "slot_bytes":cluster_geometry::PAGE_INDICES * 4,
        "visible":s.visible, "fine":s.fine, "coarse":s.coarse, "fallback":s.fallback,
        "triangles":s.triangles, "max_error_px":s.max_error_millipx as f64 * 0.001,
        "cache_hit":s.cache_hit,
        "kit_objects":s.kit_objects, "kit_tiles":s.kit_tiles, "kit_switches":s.kit_switches,
        "kit_visible":s.kit_visible, "kit_fine":s.kit_fine, "kit_triangles":s.kit_triangles,
        "kit_parent_triangles":s.kit_parent_triangles,
        "kit_source_triangles":s.kit_source_triangles, "kit_coarse_bytes":s.kit_coarse_bytes,
        "kit_cache_hits":s.kit_cache_hits, "evicted_pages":s.evicted_pages,
    });
    result["roster"] = c.roster();
    let samples = c.snapshot();
    if !samples.is_empty() {
        result["visible_samples"] = Value::Array(
            samples
                .iter()
                .map(|s| {
                    json!({
                        "id": s.cluster_id, "object": s.object_id, "min": s.min, "max": s.max,
                        "level": s.selected, "error_px": s.error_px,
                    })
                })
                .collect(),
        );
    }
    Some(result)
}

#[cfg(test)]
mod tests {
    use super::*;
    use scene::GpuObject;

    #[test]
    fn cluster_candidates_stay_on_static_near_geometry_and_ignore_blends() {
        let object = GpuObject::new(ObjectKind::Landmark, [0.; 3], [8.; 3], 0, 600, 0);
        let mut blend = object;
        blend.kind |= scene::BLEND_BIT;
        let mut distant = object;
        distant.min[0] = 5000.;
        distant.max[0] = 5010.;
        let mut far = object;
        far.lod_role = scene::LOD_LANDMARK_FAR;
        let entries = [object, blend, distant, far];
        assert_eq!(candidates(&entries, [8., 9.]), vec![0]);
        assert_eq!(candidates(&entries, [5000., 9.]), vec![2]);
        assert_eq!(
            candidates(&[object; MAX_PARENTS * 2], [0.; 2]).len(),
            MAX_PARENTS
        );
    }
}
