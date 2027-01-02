//! A world-projected scan is not a UV0 chart. Preserve its source coordinates,
//! tile repetition, colour breaks and normals. Only displace graph surfaces
//! whose shape remains single-valued in the shader's XZ projection.
use super::{GpuMaterial, Vertex, boundary_edges, chart_packets, subdivide};
use crate::{
    authored::{F_VERTEX_COLOUR, MaterialTable},
    landmarks::{Chunk, detail_surface_tag},
    park_pbr4k::{
        COBBLE_DEPTH_M, COBBLE_HIGH, COBBLE_LOW, GEOMETRIC_HEIGHT, LAYER_BRIDGE_COBBLE,
        LAYER_SIZE_M, PLANAR_Y,
    },
};
use eo_assets::{
    glb::unpack_normal,
    park_textures_4k::{self, HeightField},
};
use glam::Vec3;
use std::sync::OnceLock;

fn supported(m: &GpuMaterial) -> bool {
    m.flags & F_VERTEX_COLOUR != 0
        && m.emissive[3] >= 0.
        && m.base[3] == 1.
        && Some(m.rough_flatten) == detail_surface_tag(Some("park-bridge-cobble"), None)
}

/// Both possible output bindings of the projected chart cook.
pub(crate) fn source_binding(m: &GpuMaterial) -> bool {
    matches!(m.layer, -1 | GEOMETRIC_HEIGHT) && supported(m)
}

pub(crate) fn owns(m: &GpuMaterial) -> bool {
    m.layer == GEOMETRIC_HEIGHT && supported(m)
}

fn depth(field: &HeightField, [x, _, z]: [f32; 3]) -> f32 {
    let inv = LAYER_SIZE_M[LAYER_BRIDGE_COBBLE as usize].recip();
    let raw = field.repeat([x * inv, z * inv]);
    let h = ((raw - COBBLE_LOW) / (COBBLE_HIGH - COBBLE_LOW)).clamp(0., 1.);
    COBBLE_DEPTH_M * (1. - h)
}

fn dice_cell(source: &Chunk, levels: u32, field: &HeightField) -> Option<(Chunk, bool)> {
    if source.shader_motion || source.idx.is_empty() || !source.idx.len().is_multiple_of(3) {
        return None;
    }
    let mut verts = source.verts.clone();
    let mut idx = source.idx.clone();
    for _ in 0..levels {
        idx = subdivide(&idx, |a, b| {
            let a = *verts.get(a as usize)?;
            let b = *verts.get(b as usize)?;
            // Never interpolate a discrete tag or introduce a new basis.
            if a.color != b.color || a.normal != b.normal || a.normal >> 24 != 0 {
                return None;
            }
            let id = u32::try_from(verts.len()).ok()?;
            let pos = ((Vec3::from(a.pos) + Vec3::from(b.pos)) * 0.5).to_array();
            verts.push(Vertex { pos, ..a });
            Some(id)
        })?;
    }
    // Hard edges use duplicated indices, including at a cell boundary.
    // Keep those edges on the authored envelope. Using a common subdivision
    // level also keeps their new vertices coincident on both sides.
    let mut pinned = vec![false; verts.len()];
    for [a, b] in boundary_edges(&idx)? {
        pinned[a as usize] = true;
        pinned[b as usize] = true;
    }
    let mut moved = false;
    let mut lo = Vec3::INFINITY;
    let mut hi = Vec3::NEG_INFINITY;
    for (v, locked) in verts.iter_mut().zip(pinned) {
        let normal = unpack_normal(v.normal).try_normalize()?;
        if !locked && normal.y >= PLANAR_Y {
            let y = v.pos[1];
            v.pos[1] -= depth(field, v.pos);
            moved |= y != v.pos[1];
        }
        let p = Vec3::from(v.pos);
        if !p.is_finite() {
            return None;
        }
        lo = lo.min(p);
        hi = hi.max(p);
    }
    // The same check protects every camera cut from inverted faces.
    chart_packets(&idx, &verts, 0)?;
    Some((
        Chunk {
            shader_motion: false,
            verts,
            idx,
            min: lo.to_array(),
            max: hi.to_array(),
        },
        moved,
    ))
}

/// One verified source per landmark append. Stage every cell before publishing
/// any changed geometry or turning off parallax on the corresponding row.
#[derive(Default)]
pub(crate) struct Scans {
    cobble: OnceLock<Option<HeightField>>,
}

impl Scans {
    pub(crate) fn project(
        &self,
        materials: &mut MaterialTable,
        row: u32,
        chunks: &[Chunk],
    ) -> Option<(u32, Vec<Chunk>)> {
        let m = materials.gpu.get(row as usize)?;
        if m.layer != -1
            || !supported(m)
            || !crate::cluster_geometry::submission::opaque_material(&materials.gpu, row as usize)
                .ok()?
        {
            return None;
        }
        let source_material = *m;
        let result = self.cook(materials, row, chunks);
        if let Some(sources) = materials.projected_sources.as_mut() {
            let (selected, output) = result.as_ref()
                .map_or((row, chunks), |(id, output)| (*id, output.as_slice()));
            sources.record(row, source_material, chunks, selected, output);
        }
        result
    }

    fn cook(&self, materials: &mut MaterialTable, row: u32, chunks: &[Chunk]) -> Option<(u32, Vec<Chunk>)> {
        let budget = materials.projected_budget()?;
        let mut count = chunks.iter().try_fold(0u32, |total, c| {
            total.checked_add(u32::try_from(c.idx.len() / 3).ok()?)
        })?;
        if count == 0 || count > budget / 4 {
            return None;
        }
        let mut levels = 0;
        while count <= budget / 4 && (1u32 << levels) < park_textures_4k::TEX_RES {
            count *= 4;
            levels += 1;
        }
        let Some(field) = self.cobble.get_or_init(|| {
            let root = park_textures_4k::root()?;
            HeightField::load(&root, LAYER_BRIDGE_COBBLE).ok()
        }) else {
            materials.projected_missing();
            return None;
        };
        let mut any = false;
        let mut output = Vec::with_capacity(chunks.len());
        for source in chunks {
            let (cell, moved) = dice_cell(source, levels, field)?;
            any |= moved;
            output.push(cell);
        }
        if !any {
            return None;
        }
        Some((materials.register_projected(row, count), output))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        cluster_geometry::{Cooked, cook_camera_scene, shared::views},
        landmarks,
        scene::Scene,
    };
    use eo_landmarks::park::{BRIDGE_WAYS, BridgeCollision, BridgeSite};
    use std::collections::HashMap;

    fn draw(set: &eo_landmarks::LandmarkSet, budget: u32) -> (Scene, MaterialTable) {
        let mut materials = MaterialTable::new();
        materials.enable_displacement_evidence();
        if budget > 0 {
            materials.enable_height_charts(budget, 2 * budget);
            materials.enable_projected_height();
        }
        let mut scene = Scene {
            vertices: vec![],
            indices: vec![],
            objects: vec![],
            stats: Default::default(),
            world_min: [f32::MAX; 3],
            world_max: [f32::MIN; 3],
        };
        let lm = landmarks::append(&mut scene, set, &mut materials, 0);
        assert_eq!(lm.always_triangles, scene.indices.len() / 3);
        assert!(
            scene
                .objects
                .iter()
                .enumerate()
                .all(|(id, _)| lm.rigid_row(id))
        );
        (scene, materials)
    }

    #[test]
    fn nanite_displacement_missing_scan_keeps_the_ordinary_material() {
        // The loader provides an actual material role even with no optional assets.
        let mut materials = MaterialTable::new();
        materials.enable_height_charts(3125, 6250);
        materials.enable_projected_height();
        let mut row = GpuMaterial::vertex_colour();
        row.rough_flatten = detail_surface_tag(Some("park-bridge-cobble"), None).unwrap();
        let id = materials.named("cobble", row);
        let scans = Scans {
            cobble: OnceLock::from(None),
        };
        let cell = Chunk {
            shader_motion: false,
            verts: vec![],
            idx: vec![0; 6],
            min: [0.; 3],
            max: [0.; 3],
        };
        assert!(scans.project(&mut materials, id, &[cell]).is_none());
        assert_eq!(materials.gpu[id as usize], row);
        let s = materials.displacement_stats(&[], &[]);
        assert_eq!((s.projected_charts, s.projected_missing), (0, 1));
    }

    #[test]
    #[ignore = "requires installed park-textures-4k"]
    fn nanite_displacement_installed_scans_use_authored_projection_and_keep_borders() {
        let root = park_textures_4k::root().expect("installed park textures");
        let field = HeightField::load(&root, LAYER_BRIDGE_COBBLE).unwrap();
        let streets = eo_street::StreetCity::load().unwrap();
        let elevation =
            eo_data::ElevationGrid::load(&eo_data::DataPaths::discover().unwrap()).unwrap();
        let mut set = eo_landmarks::LandmarkSet::default();
        for (id, name) in BRIDGE_WAYS {
            let way = streets
                .segments
                .iter()
                .find(|w| w.street_id.as_deref() == Some(id))
                .unwrap();
            let site = BridgeSite {
                name,
                ends: [way.points[0], *way.points.last().unwrap()],
                clear_width: way.width,
            };
            let parts = site.build(
                &|x, z| elevation.ground(x, z),
                None,
                &mut BridgeCollision::default(),
            );
            set.structures.extend(
                parts
                    .into_iter()
                    .filter(|s| s.material.surface.as_deref() == Some("park-bridge-cobble")),
            );
        }
        assert_eq!(set.structures.len(), 2);
        let (old, old_materials) = draw(&set, 0);
        let (small, limited) = draw(&set, 1);
        assert_eq!(small.vertices, old.vertices);
        assert_eq!(small.indices, old.indices);
        assert_eq!(
            limited
                .displacement_stats(&small.objects, &[])
                .projected_charts,
            0
        );
        let (scene, materials) = draw(&set, 3125);
        assert_eq!(scene.objects.len(), old.objects.len());
        let ids: Vec<_> = (0..scene.objects.len() as u32).collect();
        let report = materials.displacement_stats(&scene.objects, &ids);
        assert_eq!(report.projected_charts, 2);
        assert_eq!(report.projected_missing, 0);
        assert!(scene.indices.len() > old.indices.len() && scene.indices.len() <= 2 * 3125 * 3);
        let mut moved = 0;
        let mut borders = 0;
        let mut steep = 0;
        for (before, after) in old.objects.iter().zip(&scene.objects) {
            assert!(owns(&materials.gpu[after.material as usize]));
            let triangles =
                &old.indices[before.first_index as usize..][..before.index_count as usize];
            let actual = &scene.indices[after.first_index as usize..][..after.index_count as usize];
            let mut expected = triangles.to_vec();
            let nv = 1 + *triangles.iter().max().unwrap() as usize;
            let mut positions: Vec<_> = old.vertices[before.base_vertex as usize..][..nv]
                .iter()
                .map(|v| Vec3::from(v.pos))
                .collect();
            while expected.len() < actual.len() {
                expected = subdivide(&expected, |a, b| {
                    let pos = (positions[a as usize] + positions[b as usize]) * 0.5;
                    let id = positions.len() as u32;
                    positions.push(pos);
                    Some(id)
                })
                .unwrap();
            }
            assert_eq!(
                expected, actual,
                "the projection cannot reroute any source face"
            );
            let mut boundary = std::collections::HashSet::new();
            for f in actual.chunks_exact(3) {
                for k in 0..3 {
                    let (a, b) = (f[k], f[(k + 1) % 3]);
                    if !boundary.remove(&(b, a)) {
                        assert!(boundary.insert((a, b)));
                    }
                }
            }
            let pinned: std::collections::HashSet<_> =
                boundary.into_iter().flat_map(|(a, b)| [a, b]).collect();
            for (i, p) in positions.into_iter().enumerate() {
                let v = scene.vertices[after.base_vertex as usize + i];
                assert_eq!([p.x, p.z], [v.pos[0], v.pos[2]]);
                let up = unpack_normal(v.normal).normalize().y >= PLANAR_Y;
                if pinned.contains(&(i as u32)) || !up {
                    assert_eq!(v.pos[1], p.y);
                    borders += usize::from(pinned.contains(&(i as u32)));
                    steep += usize::from(!up);
                } else {
                    // Original material contract, independent of the generated shader constants.
                    let raw = field.repeat([p.x * 0.5, p.z * 0.5]);
                    let h = ((raw - 0.25) / (0.64 - 0.25)).clamp(0., 1.);
                    assert_eq!(v.pos[1], p.y - 0.020 * (1. - h));
                    moved += usize::from(v.pos[1] < p.y);
                }
            }
        }
        assert!(moved > 0 && borders > 0 && steep > 0);
        let cook = || {
            cook_camera_scene(
                &scene.vertices,
                &scene.indices,
                &scene.objects,
                &ids,
                None,
                &[],
                true,
                &materials,
                true,
            )
            .unwrap()
        };
        let mut mesh = cook();
        assert_eq!(mesh.object_ids.len(), ids.len());
        let original = old_materials.displacement_evidence(&old, &Cooked::default()).unwrap();
        let selected = materials.displacement_evidence(&scene, &mesh).unwrap();
        for report in [&original, &selected] {
            assert_eq!(report["objects"].as_array().unwrap().len(), scene.objects.len());
        }
        for i in 0..scene.objects.len() {
            let (a, b) = (&original["objects"][i], &selected["objects"][i]);
            for key in ["source_sha256", "source_material_sha256", "source_name", "source_triangles"] {
                assert_eq!(a[key], b[key], "{i} {key}");
            }
            assert_eq!(a["geometric_height"], false);
            assert_eq!(a["binding_matches"], true);
            assert_ne!(a["selected_sha256"], b["selected_sha256"]);
            for key in ["clustered", "adaptive_candidate", "geometric_height", "binding_matches",
                        "bounds_cover_source", "border_matches"] {
                assert_eq!(b[key], true, "{i} {key}");
            }
        }
        let mut all = Vec::new();
        let mut rays = crate::rt_scene::nanite::Sources::default();
        let mut seen = Vec::new();
        let secondary = views::collect(&mesh, &scene.objects, true, |id, o, leaves| {
            rays.add(id, o, leaves, &scene.indices, &[], &mut seen)
                .expect("displaced chart must export the full ray source");
            for (_, faces) in leaves {
                let views::Faces::Offsets(offsets) = *faces else {
                    panic!("expected source offsets")
                };
                all.extend(offsets.iter().map(|i| o.first_index + *i));
            }
        })
        .expect("multi-leaf shadow and probe ranges");
        for (id, o) in scene.objects.iter().enumerate() {
            let [begin, count, first, len] = secondary[id + 1];
            if count == 0 {
                assert!(o.index_count <= 128 * 3);
                continue;
            }
            assert_eq!((first, len), (o.first_index, o.index_count));
            let mut offset = 0;
            for span in secondary[begin as usize..][..2 * count as usize].chunks_exact(2) {
                assert_eq!(span[0][3], offset);
                let end = span[1][3];
                // The C0 cull feeding virtual pages must see the displaced
                // troughs too, even when camera patches use a coarser cut.
                let lo = Vec3::from_array(std::array::from_fn(|k| f32::from_bits(span[0][k])));
                let hi = Vec3::from_array(std::array::from_fn(|k| f32::from_bits(span[1][k])));
                for &i in &scene.indices[(first + offset) as usize..(first + end) as usize] {
                    let vertex = scene.vertices[o.base_vertex as usize + i as usize];
                    let p = Vec3::from(vertex.pos);
                    assert!(p.cmpge(lo).all() && p.cmple(hi).all());
                }
                offset = end;
            }
            assert_eq!(offset, len);
        }
        all.sort_unstable();
        assert!(
            all.into_iter()
                .eq((0..scene.indices.len() as u32).step_by(3))
        );
        let install = |mesh: &mut Cooked| {
            super::super::install_camera(
                mesh,
                &scene.vertices,
                &scene.indices,
                &scene.objects,
                &materials.gpu,
            );
            assert_eq!(mesh.displacement.adaptive_charts, ids.len() as u32);
        };
        install(&mut mesh);
        let (near, far, _) = check_cuts(&scene, &mesh);

        // Follow the original export through the game's static ray cell
        // registration after camera packets have replaced the leaf words.
        let mut geoms: Vec<_> = crate::rt_scene::static_cells_ranges_export(
            &scene.objects, &scene.indices, scene.vertices.len() as u32, &[], false, Some(&rays),
        )
        .into_iter()
        .flat_map(|(_, geoms, _, _)| geoms)
        .collect();
        geoms.sort_unstable_by_key(|g| g.first_index);
        assert_eq!(geoms.len(), scene.objects.len());
        for (g, o) in geoms.iter().zip(&scene.objects) {
            assert_eq!((g.first_index, g.index_count), (o.first_index, o.index_count));
            assert_eq!((g.base_vertex, g.material), (o.base_vertex as u32, o.material));
            let source = &scene.indices[g.first_index as usize..][..g.index_count as usize];
            assert_eq!(g.vertex_count, 1 + source.iter().copied().max().unwrap());
        }

        // Each authored quad owns four distinct vertices. With two dicing
        // steps four complete quads fill a 128-face draw. Also exercise a
        // leaf break *inside* the last quad, without changing the original
        // draw above or any source, order, midpoint, or material.
        let mut split = cook();
        let slot = split
            .clusters
            .iter()
            .position(|c| c.coarse_count == 128 * 3)
            .unwrap();
        let mut last = split.clusters[slot];
        split.clusters[slot].coarse_count = 124 * 3;
        last.coarse_first += 124;
        last.coarse_count = 4 * 3;
        split.clusters.insert(slot + 1, last);
        install(&mut split);
        assert_eq!(split.coarse_indices, mesh.coarse_indices);
        let (split_near, split_far, indexed) = check_cuts(&scene, &split);
        assert!(indexed > 0, "no shared interior patch crossed a draw");
        assert_eq!((split_near, split_far), (near, far));
        eprintln!(
            "verified cobble scan: {} charts, {} adaptive patches, {moved} displaced vertices, {borders} border vertices, {steep} steep or downward vertices",
            report.projected_charts, mesh.displacement.adaptive_patches
        );
    }

    fn check_cuts(scene: &Scene, mesh: &Cooked) -> (usize, usize, usize) {
        // Walk the installed camera packets, including shared edges split
        // across leaf draws. At one pixel tolerance both sides must use
        // the same midpoint and transition threshold for every projection.
        let mut paired_leaves = 0usize;
        let mut hard_seams = HashMap::new();
        let mut near = 0usize;
        let mut far = 0usize;
        for (id, o) in scene.objects.iter().enumerate() {
            let source = &scene.indices[o.first_index as usize..][..o.index_count as usize];
            let mut edges = HashMap::new();
            for c in mesh.clusters.iter().filter(|c| c.object_id as usize == id) {
                let base = c.coarse_first as usize;
                let records = &mesh.coarse_indices[base..][..c.coarse_count as usize / 3];
                for record in records.chunks_exact(4) {
                    let f = &source[record[0] as usize..][..12];
                    near += 1;
                    far += 1;
                    for (k, (u, v, mid)) in
                        [(f[0], f[4], f[1]), (f[4], f[8], f[5]), (f[8], f[0], f[2])]
                            .into_iter()
                            .enumerate()
                    {
                        let bits = record[1 + k];
                        let error = f32::from_bits(bits);
                        assert!(error.is_finite());
                        near += usize::from(error < 0. || error * (720. / 4.) >= 1.);
                        far += usize::from(error < 0. || error * (720. / 700.) >= 1.);
                        if let Some((other, threshold, leaf)) = edges.remove(&(v, u)) {
                            assert_eq!((mid, bits), (other, threshold));
                            assert!(error > 0.);
                            paired_leaves += usize::from(leaf != base);
                        } else {
                            assert!(edges.insert((u, v), (mid, bits, base)).is_none());
                        }
                    }
                }
            }
            assert!(
                edges
                    .values()
                    .all(|&(_, bits, _)| f32::from_bits(bits) < 0.)
            );

            // Hard normals, colour breaks and cell borders have separate
            // indices. All incidents must retain the exact same locked
            // midpoint. Only count opposite windings on different draws.
            let position = |i: u32| {
                scene.vertices[o.base_vertex as usize + i as usize]
                    .pos
                    .map(f32::to_bits)
            };
            for ((u, v), (mid, bits, leaf)) in edges {
                let (a, b) = (position(u), position(v));
                assert_ne!(a, b);
                hard_seams
                    .entry((a.min(b), a.max(b)))
                    .or_insert_with(Vec::new)
                    .push((a < b, leaf, position(mid), bits));
            }
        }
        let indexed = paired_leaves;
        for incidents in hard_seams.values() {
            let (_, _, mid, bits) = incidents[0];
            for &(_, _, p, threshold) in incidents {
                assert_eq!((p, threshold), (mid, bits), "cracked hard seam");
            }
            if incidents
                .iter()
                .any(|a| incidents.iter().any(|b| a.0 != b.0 && a.1 != b.1))
            {
                paired_leaves += 1;
            }
        }
        eprintln!(
            "adaptive cuts at 180 and 1.03 pixels/metre: {near} and {far}, {paired_leaves} shared edges across draws ({indexed} indexed)"
        );
        assert!(
            near > far,
            "installed scan did not coarsen: {near} vs {far}"
        );
        assert!(
            paired_leaves > indexed,
            "no matching hard seams across draws"
        );
        assert!(paired_leaves > 0 && near > far);
        assert!(near <= scene.indices.len() / 3);
        (near, far, indexed)
    }
}
