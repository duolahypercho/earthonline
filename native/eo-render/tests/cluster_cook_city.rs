//! Offline cache and geometric error check over the same tracked buildings as the GPU test.
use super::cluster_gameplay::landmark;
use eo_render::{
    cluster_geometry::{Cooked, MISSING, PAGE_INDICES, cook_cached},
    scene::{BLEND_BIT, LOD_LANDMARK_NEAR},
};
use glam::DVec3;
use sha2::{Digest, Sha256};
use std::{
    collections::BTreeSet,
    time::{Instant, SystemTime},
};

fn payload(mesh: &Cooked) -> [u8; 32] {
    let mut hash = Sha256::new();
    let mut add = |bytes: &[u8]| {
        hash.update(bytes.len().to_le_bytes());
        hash.update(bytes);
    };
    add(bytemuck::cast_slice(&mesh.object_ids));
    add(bytemuck::cast_slice(&mesh.clusters));
    add(bytemuck::cast_slice(&mesh.coarse_indices));
    for page in &mesh.pages {
        add(bytemuck::cast_slice(page));
    }
    hash.finalize().into()
}

// Independent of the cooker's edge collapses. Project inside the triangle
// when possible, otherwise find the closest point on its three segments.
// Degenerate source faces reduce naturally to segments or points.
fn distance2(p: DVec3, [a, b, c]: [DVec3; 3]) -> f64 {
    let n = (b - a).cross(c - a);
    let mut inside = n.length_squared() > 0.0;
    let mut edge_min = f64::INFINITY;
    for (u, v) in [(a, b), (b, c), (c, a)] {
        let d = v - u;
        let w = p - u;
        inside &= d.cross(w).dot(n) >= 0.;
        let t = if d == DVec3::ZERO {
            0.
        } else {
            w.dot(d) / d.length_squared()
        };
        edge_min = edge_min.min((w - d * t.clamp(0., 1.)).length_squared());
    }
    if inside {
        (p - a).dot(n).powi(2) / n.length_squared()
    } else {
        edge_min
    }
}

fn sampled_error(from: &[[DVec3; 3]], to: &[[DVec3; 3]]) -> f64 {
    let mut worst = 0_f64;
    for &[a, b, c] in from {
        for p in [a, b, c, (a + b + c) / 3.] {
            let nearest = to
                .iter()
                .map(|t| distance2(p, *t))
                .fold(f64::INFINITY, f64::min);
            worst = worst.max(nearest);
        }
    }
    worst.sqrt()
}

#[test]
fn cluster_cook_city_real_meshes_keep_materials_and_bound_error() {
    let nonce = SystemTime::now()
        .duration_since(SystemTime::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!("eo-cluster-city-{}-{nonce}", std::process::id()));
    std::fs::create_dir(&dir).unwrap();
    let mut materials = BTreeSet::new();
    for name in ["coit-tower", "city-hall"] {
        let (scene, table, _, reference) = landmark(name);
        let ids: Vec<_> = scene
            .objects
            .iter()
            .enumerate()
            .filter(|(_, o)| {
                o.lod_role == LOD_LANDMARK_NEAR && o.kind & BLEND_BIT == 0 && o.index_count >= 12
            })
            .map(|(i, _)| i as u32)
            .collect();
        let timed = || {
            let t = Instant::now();
            let mesh = cook_cached(
                &scene.vertices,
                &scene.indices,
                &scene.objects,
                &ids,
                Some(&dir),
            )
            .unwrap();
            (mesh, t.elapsed())
        };
        let (cold, cold_time) = timed();
        let (warm, warm_time) = timed();
        assert!(!cold.cache_hit && warm.cache_hit, "{name}");
        let hash = payload(&reference);
        assert_eq!(hash, payload(&cold));
        assert_eq!(hash, payload(&warm));
        assert_eq!(warm.object_ids, ids);
        assert!(warm.pages.iter().all(|p| p.len() <= PAGE_INDICES));

        // Compare oriented local index triples with multiplicity, keyed by
        // owner. This also checks the material and base-vertex assignment.
        let mut source = Vec::new();
        let mut restored = Vec::new();
        let mut used = BTreeSet::new();
        for &id in &ids {
            let o = &scene.objects[id as usize];
            let material = table.names[o.material as usize].clone();
            used.insert(material);
            let start = o.first_index as usize;
            source.extend(
                scene.indices[start..start + o.index_count as usize]
                    .chunks_exact(3)
                    .map(|t| (id, [t[0], t[1], t[2]])),
            );
        }
        let mut reduced = 0;
        let mut max_error = 0_f64;
        let mut max_bound = 0_f32;
        for patch in &warm.clusters {
            let id = patch.object_id;
            let base = scene.objects[id as usize].base_vertex;
            let lo = patch.coarse_first as usize;
            let pinned = &warm.coarse_indices[lo..lo + patch.coarse_count as usize];
            assert!(!pinned.is_empty());
            let original = if patch.page == MISSING {
                assert_eq!(patch.error_m, 0.);
                pinned
            } else {
                let begin = patch.fine_first as usize;
                let fine =
                    &warm.pages[patch.page as usize][begin..begin + patch.fine_count as usize];
                assert!(fine.len() > pinned.len() && patch.error_m > 0.);
                let faces = |indices: &[u32]| {
                    indices
                        .chunks_exact(3)
                        .map(|t| {
                            [t[0], t[1], t[2]].map(|i| {
                                let index = i.checked_add_signed(base).unwrap();
                                DVec3::from(scene.vertices[index as usize].pos.map(f64::from))
                            })
                        })
                        .collect::<Vec<_>>()
                };
                let (a, b) = (faces(fine), faces(pinned));
                // Both directions, within this patch only. Nearby unrelated
                // geometry must never hide an out-of-bounds simplification.
                let error = sampled_error(&a, &b).max(sampled_error(&b, &a));
                assert!(
                    error <= f64::from(patch.error_m),
                    "{name} object {id} error {error} m > {} m",
                    patch.error_m
                );
                max_error = max_error.max(error);
                max_bound = max_bound.max(patch.error_m);
                reduced += 1;
                fine
            };
            restored.extend(original.chunks_exact(3).map(|t| (id, [t[0], t[1], t[2]])));
        }
        source.sort_unstable();
        restored.sort_unstable();
        assert_eq!(source.len(), restored.len());
        assert!(source == restored, "{name} material or triangle mismatch");
        assert!(reduced > 0, "{name} has no reduced patches");
        let digest: String = hash.iter().map(|b| format!("{b:02x}")).collect();
        eprintln!(
            "{name} cold {cold_time:?} warm {warm_time:?} SHA256 {digest}, {} draws, {} materials, {} triangles -> {} pinned, {reduced}/{} reduced patches, {} pages, sampled max {max_error:.6} m, largest bound {max_bound:.6} m",
            ids.len(),
            used.len(),
            source.len(),
            warm.coarse_indices.len() / 3,
            warm.clusters.len(),
            warm.pages.len()
        );
        materials.extend(used);
    }
    std::fs::remove_dir_all(dir).unwrap();
    assert!(
        materials.len() > 2,
        "expected more than one material per building on average"
    );
}
