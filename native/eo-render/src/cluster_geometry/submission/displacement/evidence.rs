//! Optional projected height chart provenance. Keep the original binding
//! and mesh digest before the landmark append consumes its temporary chunks.
use super::{Cooked, GpuMaterial, Vertex, boundary_edges, projected};
use crate::{authored::MaterialTable, landmarks::Chunk, park_pbr4k as binding, scene::{ObjectKind, Scene}};
use eo_assets::park_textures_4k::Park4kManifest;
use glam::Vec3;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::collections::HashMap;

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

// Match the static boundary audit's object-relative index and vertex stream.
// Unlike scene offsets this stays stable when an earlier chart is subdivided.
fn geometry(vertices: &[Vertex], indices: &[u32]) -> Option<String> {
    if indices.is_empty() || !indices.len().is_multiple_of(3) { return None; }
    let mut hash = Sha256::new();
    hash.update(bytemuck::cast_slice::<u32, u8>(indices));
    for &i in indices {
        hash.update(bytemuck::bytes_of(vertices.get(i as usize)?));
    }
    Some(hex(&hash.finalize()))
}

// Compare exact open segments, allowing only the uniform midpoint splits
// of the original border. No height resampling or interior subdivision.
fn border(cell: &Chunk, target_faces: usize) -> Option<Vec<[[u32; 3]; 2]>> {
    let vertex = |i: u32| cell.verts.get(i as usize).map(|v| Vec3::from(v.pos));
    let mut edges = boundary_edges(&cell.idx)?.map(|[a, b]| Some([vertex(a)?, vertex(b)?]))
        .collect::<Option<Vec<_>>>()?;
    let mut faces = cell.idx.len() / 3;
    if faces == 0 { return None; }
    while faces < target_faces {
        faces = faces.checked_mul(4)?;
        edges = edges.into_iter().flat_map(|[a, b]| {
            let m = (a + b) * 0.5;
            [[a, m], [m, b]]
        }).collect();
    }
    if faces != target_faces { return None; }
    let mut bits: Vec<_> = edges.into_iter().map(|edge| {
        let mut points = edge.map(|p| p.to_array().map(f32::to_bits));
        points.sort_unstable();
        points
    }).collect();
    bits.sort_unstable();
    Some(bits)
}

struct Entry {
    source_material: u32,
    original: GpuMaterial,
    selected_hash: String,
    source_hash: String,
    source_triangles: usize,
    border_edges: Option<usize>,
    border_matches: Option<bool>,
}

#[derive(Default)]
pub(crate) struct Sources {
    by_material: HashMap<u32, Vec<Entry>>,
}

impl Sources {
    pub(super) fn record(&mut self, row: u32, original: GpuMaterial, source: &[Chunk], selected: u32, output: &[Chunk]) {
        for (before, after) in source.iter().zip(output) {
            let Some(source_hash) = geometry(&before.verts, &before.idx) else { continue };
            let faces = after.idx.len() / 3;
            let selected_hash = if row == selected { source_hash.clone() } else {
                let Some(hash) = geometry(&after.verts, &after.idx) else { continue };
                hash
            };
            let edges = border(after, faces);
            let comparable = if row == selected { edges.as_ref().map(|_| true) } else {
                border(before, faces).zip(edges.as_ref()).map(|(a,b)| &a == b)
            };
            self.by_material.entry(selected).or_default().push(Entry {
                source_material: row, original, selected_hash, source_hash,
                source_triangles: before.idx.len() / 3,
                border_edges: edges.map(|e| e.len()), border_matches: comparable,
            });
        }
    }
}

impl MaterialTable {
    /// Also retain the pre-dice identity on launches that keep the original mesh.
    pub fn enable_displacement_evidence(&mut self) {
        self.projected_sources = Some(Sources::default());
    }

    /// Immutable static scene ranges used by secondary views before the
    /// camera replaces its own packets. This does not establish view hits.
    pub fn displacement_evidence(&self, scene: &Scene, cook: &Cooked) -> Option<Value> {
        let sources = &self.projected_sources.as_ref()?.by_material;
        if sources.is_empty() { return None; }
        let mut rows = Vec::new();
        for (id, o) in scene.objects.iter().enumerate() {
            if o.copy != 0 || o.kind != ObjectKind::Landmark as u32 { continue; }
            let Some(entries) = sources.get(&o.material) else { continue };
            let material = self.gpu.get(o.material as usize)?;
            let indices = scene.indices.get(o.first_index as usize..)?.get(..o.index_count as usize)?;
            let vertices = scene.vertices.get(usize::try_from(o.base_vertex).ok()?..)?;
            let digest = geometry(vertices, indices)?;
            let mut matched = entries.iter().filter(|e| e.selected_hash == digest);
            let source = matched.next()?;
            if matched.next().is_some() { return None; }
            let diced = source.source_material != o.material;
            let mut expected = source.original;
            if diced { expected.layer = binding::GEOMETRIC_HEIGHT; }
            let contains = indices.iter().all(|&i| {
                let p = Vec3::from(vertices[i as usize].pos);
                p.cmpge(Vec3::from(o.min)).all() && p.cmple(Vec3::from(o.max)).all()
            });
            rows.push(json!({
                "object":id, "material":o.material, "source_material":source.source_material,
                "source_name":self.names.get(source.source_material as usize)?,
                "source_material_sha256":hex(&Sha256::digest(bytemuck::bytes_of(&source.original))),
                "source_sha256":source.source_hash, "selected_sha256":digest,
                "source_triangles":source.source_triangles, "base_vertex":o.base_vertex,
                "first_index":o.first_index, "index_count":o.index_count,
                "min":o.min, "max":o.max, "bounds_cover_source":contains,
                "border_edges":source.border_edges, "border_matches":source.border_matches,
                "material_layer":material.layer,
                "binding_matches":*material == expected && projected::owns(material) == diced,
                "geometric_height":projected::owns(material),
                "clustered":cook.object_ids.contains(&(id as u32)),
                "adaptive_candidate":cook.height_objects.contains(&(id as u32)),
            }));
        }
        let layer = binding::LAYER_BRIDGE_COBBLE;
        let asset = Park4kManifest::get().by_layer(layer)?;
        Some(json!({
            "projection":"world_xz", "scan_id":asset.id, "scan_layer":layer,
            "height_sha256":asset.file("height")?.sha256,
            "size_m":binding::LAYER_SIZE_M[layer as usize], "depth_m":binding::COBBLE_DEPTH_M,
            "height_range":[binding::COBBLE_LOW, binding::COBBLE_HIGH], "planar_y":binding::PLANAR_Y,
            "recorded_cells":sources.values().map(Vec::len).sum::<usize>(), "objects":rows,
        }))
    }
}

impl crate::Renderer {
    /// Report the actual array allocation after upload. This says nothing
    /// about which pixel, if any, sampled a particular layer.
    pub fn projected_height_binding(&self) -> Value {
        let uploaded = self.park_pbr4k.as_ref().is_some_and(|p| p.is_uploaded());
        let bytes = self.park_pbr4k.as_ref().map_or(0, |p| p.bytes());
        let state = if self.park_pbr4k.is_none() { "unavailable" }
            else if !uploaded { "placeholder" }
            else if bytes == 3 * binding::array_bytes(binding::TEX_RES, binding::LAYER_COUNT) { "uploaded_4k" }
            else { "other_resolution" };
        json!({"state":state, "bytes":bytes, "material_parallax":crate::pbr_pipeline::material_parallax()})
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::landmarks::{detail_surface_tag, push_chunks};

    fn triangle() -> Chunk {
        Chunk {
            shader_motion: false, idx: vec![0, 1, 2], min: [0.; 3], max: [1., 0., 1.],
            verts: [Vec3::ZERO, Vec3::Z, Vec3::X].map(|v| Vertex {
                pos: v.to_array(), normal: 127 << 8, color: u32::MAX,
            }).to_vec(),
        }
    }

    #[test]
    fn nanite_displacement_evidence_matches_the_original_only_while_bindings_and_geometry_agree() {
        let mut table = MaterialTable::new();
        table.enable_displacement_evidence();
        let mut material = GpuMaterial::vertex_colour();
        material.rough_flatten = detail_surface_tag(Some("park-bridge-cobble"), None).unwrap();
        let id = table.named("test surface", material);
        let cells = vec![triangle()];
        // No height cook requested. This must record the original without reading optional assets.
        assert!(projected::Scans::default().project(&mut table, id, &cells).is_none());
        let mut scene = Scene {
            vertices: vec![], indices: vec![], objects: vec![], stats: Default::default(),
            world_min: [f32::MAX; 3], world_max: [f32::MIN; 3],
        };
        push_chunks(&mut scene, cells, ObjectKind::Landmark, 0, 0, id);
        let cook = Cooked::default();
        let report = |table: &MaterialTable, scene: &Scene| table.displacement_evidence(scene, &cook);
        let evidence = report(&table, &scene).unwrap();
        let row = &evidence["objects"][0];
        assert_eq!(row["source_sha256"], row["selected_sha256"]);
        assert_eq!(row["source_sha256"].as_str().unwrap().len(), 64);
        assert_eq!(row["binding_matches"], true);
        assert_eq!(row["geometric_height"], false);
        assert_eq!(row["border_edges"], 3);
        assert_eq!(row["bounds_cover_source"], true);
        table.gpu[id as usize].params[0] *= 0.5;
        assert_eq!(report(&table, &scene).unwrap()["objects"][0]["binding_matches"], false);
        scene.objects[0].max[0] = 0.5;
        assert_eq!(report(&table, &scene).unwrap()["objects"][0]["bounds_cover_source"], false);
        scene.vertices[0].color = 0;
        assert!(report(&table, &scene).is_none());
    }

    #[test]
    fn nanite_displacement_evidence_detects_a_shifted_split_border() {
        let original = triangle();
        let mut split = triangle();
        split.idx = super::super::subdivide(&original.idx, |a, b| {
            let pos = (Vec3::from(original.verts[a as usize].pos) + Vec3::from(original.verts[b as usize].pos)) * 0.5;
            split.verts.push(Vertex { pos: pos.to_array(), ..original.verts[0] });
            Some(split.verts.len() as u32 - 1)
        }).unwrap();
        let expected = border(&original, 4).unwrap();
        assert_eq!(expected.len(), 6);
        assert_eq!(border(&split, 4).unwrap(), expected);
        split.verts[3].pos[1] += 0.001;
        assert_ne!(border(&split, 4).unwrap(), expected);
    }
}
