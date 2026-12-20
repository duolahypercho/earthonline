//! Verified, rigid vegetation geometry for offline geometry cooks. The model stays
//! in its native Y-up metre frame. This module never registers or submits a draw.

pub mod assembly;
pub mod models;
pub mod grove;
pub(crate) mod population;
pub(crate) mod caster;

static FOLIAGE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Launch-only. The prop library, lawn topology and shader variants must agree.
pub fn set_foliage_enabled(on: bool) {
    FOLIAGE.store(on, std::sync::atomic::Ordering::Relaxed);
}

pub fn foliage_enabled() -> bool {
    FOLIAGE.load(std::sync::atomic::Ordering::Relaxed)
}
pub mod brick_adapter;
pub mod draw;
pub mod motion;
pub mod skeleton;
pub mod source;
pub mod wind_load;

use crate::scene::{GpuObject, ObjectKind, Vertex};
use anyhow::{Context, Result, ensure};
use eo_assets::{AssetRef, CookedModel, glb};
use gltf::{Semantic, mesh::Mode};

/// A digest-checked, single-mesh GLB with one cooked part per source primitive.
/// Keep the model alongside any geometry cook for its original UVs and materials.
pub struct RigidSource {
    model: CookedModel,
    ranges: Vec<Range>,
}

/// A prefix of the original model, ready for the static geometry cook. The
/// material IDs are local to the model until mapped by a scene material table.
pub struct RigidGeometry<'a> {
    pub vertices: Vec<Vertex>,
    pub indices: &'a [u32],
    pub objects: Vec<GpuObject>,
    pub object_ids: Vec<u32>,
}

struct Range {
    material: u32,
    vertices: u32,
    indices: u32,
}

impl RigidSource {
    pub fn from_glb(bytes: &[u8], pin: &AssetRef) -> Result<Self> {
        ensure!(pin.bytes > 0, "missing source length");
        glb::verify_bytes(bytes, pin)?;
        // The ordinary cook flattens nodes, sorts by material and merges equal
        // materials. Reject any input where that would change part identity.
        let ranges = source_ranges(bytes)?;
        let model = glb::cook_glb(bytes)?;
        validate(&model, &ranges)?;
        Ok(Self { model, ranges })
    }

    pub fn model(&self) -> &CookedModel {
        &self.model
    }

    /// Select leading primitives without renumbering the original parts, vertex
    /// or index ranges. Selecting a prefix keeps the input compact and gap-free.
    ///
    /// Geometry only. Vertex colours are white and material IDs are model-local.
    /// Register source colours and UVs, then remap materials with the scene's
    /// material table before using these objects for shading or ray tracing.
    pub fn prefix(&self, count: usize) -> Result<RigidGeometry<'_>> {
        ensure!(
            (1..=self.ranges.len()).contains(&count),
            "invalid primitive count"
        );
        let model = &self.model;
        let mut objects = Vec::with_capacity(count);
        let mut nv = 0;
        let mut ni = 0;
        for (part, range) in model.parts.iter().zip(&self.ranges[..count]) {
            // The asset cook already adds the primitive's vertex start to every
            // index. A second offset here would select the following branch.
            let mut object = GpuObject::new(
                ObjectKind::Model,
                part.min,
                part.max,
                part.first_index,
                part.index_count,
                0,
            );
            object.material = part.material;
            objects.push(object);
            nv += range.vertices as usize;
            ni += range.indices as usize;
        }
        let vertices = model.positions[..nv]
            .iter()
            .zip(&model.normals[..nv])
            .map(|(&pos, &normal)| Vertex {
                pos,
                normal,
                color: u32::MAX,
            })
            .collect();
        Ok(RigidGeometry {
            vertices,
            indices: &model.indices[..ni],
            objects,
            object_ids: (0..u32::try_from(count)?).collect(),
        })
    }
}

fn source_ranges(bytes: &[u8]) -> Result<Vec<Range>> {
    // Borrow only the header. The asset loader owns binary decoding and PBR.
    let glb = gltf::binary::Glb::from_slice(bytes)?;
    // Optional extensions can be ignored by ordinary glTF decoders. Check the
    // authored declarations and payloads before the decoder drops either.
    let header: serde_json::Value = serde_json::from_slice(&glb.json)?;
    for key in ["EXT_mesh_gpu_instancing", "MSFT_lod"] {
        let declared = ["extensionsUsed", "extensionsRequired"]
            .iter()
            .any(|field| {
                header[*field]
                    .as_array()
                    .is_some_and(|names| names.iter().any(|name| name == key))
            });
        let attached = ["nodes", "materials", "meshes"].iter().any(|field| {
            header[*field].as_array().is_some_and(|rows| {
                rows.iter()
                    .any(|item| item["extensions"].get(key).is_some())
            })
        });
        ensure!(
            !declared && !attached,
            "unsupported rigid-source extension {key}"
        );
    }
    let doc = gltf::Document::from_json(serde_json::from_value(header)?)?;
    ensure!(
        doc.scenes().len() == 1 && doc.meshes().len() == 1 && doc.nodes().len() == 1,
        "expected a single rigid mesh"
    );
    ensure!(
        doc.skins().len() == 0 && doc.animations().len() == 0,
        "animated rigid source"
    );
    let scene = doc.scenes().next().context("missing scene")?;
    let mut roots = scene.nodes();
    let node = roots.next().context("missing root mesh")?;
    ensure!(
        roots.next().is_none() && node.index() == 0,
        "expected exactly one scene root"
    );
    ensure!(
        node.skin().is_none()
            && node.weights().is_none()
            && node.children().len() == 0
            && node.transform().matrix() == glam::Mat4::IDENTITY.to_cols_array_2d(),
        "rigid source must retain its authored frame"
    );
    let mesh = node.mesh().context("missing rigid mesh")?;
    ensure!(
        mesh.index() == 0,
        "scene root does not reference the sole mesh"
    );
    let mut ranges = Vec::<Range>::new();
    for p in mesh.primitives() {
        ensure!(
            p.mode() == Mode::Triangles
                && p.morph_targets().len() == 0
                && !p
                    .attributes()
                    .any(|(k, _)| matches!(k, Semantic::Joints(_) | Semantic::Weights(_))),
            "expected unskinned rigid triangles"
        );
        let material = u32::try_from(p.material().index().context("missing material ID")?)?;
        ensure!(
            p.material().alpha_mode() == gltf::material::AlphaMode::Opaque,
            "non-opaque rigid primitive"
        );
        ensure!(
            ranges.last().is_none_or(|prev| prev.material < material),
            "source primitives would be merged or reordered"
        );
        let vertices = u32::try_from(
            p.get(&Semantic::Positions)
                .context("missing positions")?
                .count(),
        )?;
        let indices = u32::try_from(p.indices().context("missing index range")?.count())?;
        ensure!(
            vertices > 0 && indices > 0 && indices.is_multiple_of(3),
            "invalid triangle range"
        );
        ranges.push(Range {
            material,
            vertices,
            indices,
        });
    }
    ensure!(!ranges.is_empty(), "empty mesh");
    Ok(ranges)
}

fn validate(model: &CookedModel, ranges: &[Range]) -> Result<()> {
    ensure!(
        ranges.len() == model.parts.len()
            && model.primitives as usize == ranges.len()
            && model.normals.len() == model.positions.len(),
        "stale primitive or vertex count"
    );
    let mut lo = [f32::INFINITY; 3];
    let mut hi = [f32::NEG_INFINITY; 3];
    for p in &model.positions {
        for k in 0..3 {
            ensure!(p[k].is_finite(), "non-finite position");
            lo[k] = lo[k].min(p[k]);
            hi[k] = hi[k].max(p[k]);
        }
    }
    ensure!(model.min == lo && model.max == hi, "invalid model bounds");
    let (mut base, mut first) = (0u32, 0u32);
    for (part, source) in model.parts.iter().zip(ranges) {
        let end = base
            .checked_add(source.vertices)
            .context("vertex range overflow")?;
        let next = first
            .checked_add(source.indices)
            .context("index range overflow")?;
        ensure!(
            part.material == source.material
                && part.first_index == first
                && part.index_count == source.indices,
            "cooked primitive changed identity"
        );
        let material = model
            .materials
            .get(part.material as usize)
            .context("invalid material ID")?;
        ensure!(
            material.alpha_mode == glb::AlphaMode::Opaque,
            "non-opaque cooked material"
        );
        let indices = model
            .indices
            .get(first as usize..next as usize)
            .context("missing indices")?;
        let mut lo = [f32::INFINITY; 3];
        let mut hi = [f32::NEG_INFINITY; 3];
        for &i in indices {
            ensure!((base..end).contains(&i), "index crosses primitive boundary");
            let p = model
                .positions
                .get(i as usize)
                .context("missing position")?;
            for k in 0..3 {
                lo[k] = lo[k].min(p[k]);
                hi[k] = hi[k].max(p[k]);
            }
        }
        ensure!(part.min == lo && part.max == hi, "invalid primitive bounds");
        (base, first) = (end, next);
    }
    ensure!(
        first as usize == model.indices.len() && base as usize == model.positions.len(),
        "stale model range"
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scene::{LOD_ALWAYS, NO_GROUP};
    use serde_json::{Value, json};

    fn fixture(change: impl FnOnce(&mut Value)) -> (Vec<u8>, AssetRef) {
        let p = |material| json!({"attributes":{"POSITION":0},"indices":1,"material":material});
        let mut doc = json!({
            "asset":{"version":"2.0"}, "scene":0, "scenes":[{"nodes":[0]}], "nodes":[{"mesh":0}],
            "meshes":[{"primitives":[p(0),p(2)]}], "materials":[{},{},{}],
            "buffers":[{"byteLength":48}],
            "bufferViews":[{"buffer":0,"byteLength":36},{"buffer":0,"byteOffset":36,"byteLength":12}],
            "accessors":[
                {"bufferView":0,"componentType":5126,"count":3,"type":"VEC3","min":[0,0,0],"max":[1,2,0]},
                {"bufferView":1,"componentType":5125,"count":3,"type":"SCALAR"}
            ]
        });
        change(&mut doc);
        let mut header = serde_json::to_vec(&doc).unwrap();
        header.resize(header.len().next_multiple_of(4), b' ');
        let mut bytes = [
            0x46546c67,
            2,
            28 + header.len() as u32 + 48,
            header.len() as u32,
            0x4e4f534a,
        ]
        .into_iter()
        .flat_map(u32::to_le_bytes)
        .collect::<Vec<_>>();
        bytes.extend(header);
        bytes.extend([48u32, 0x004e4942].into_iter().flat_map(u32::to_le_bytes));
        bytes.extend(
            [0., 0., 0., 1., 0., 0., 0., 2., 0.]
                .into_iter()
                .flat_map(f32::to_le_bytes),
        );
        bytes.extend([1, 2, 0].into_iter().flat_map(u32::to_le_bytes));
        let pin = AssetRef {
            url: "pair.glb".into(),
            bytes: bytes.len() as u64,
            sha256: glb::sha256_hex(&bytes),
            storey: None,
        };
        (bytes, pin)
    }

    #[test]
    fn rigid_prefix_preserves_native_addresses_and_sparse_materials() {
        let (bytes, pin) = fixture(|_| {});
        let src = RigidSource::from_glb(&bytes, &pin).unwrap();
        assert!(src.prefix(0).is_err() && src.prefix(3).is_err());
        assert_eq!(src.prefix(1).unwrap().indices, &[1, 2, 0]);
        let data = src.prefix(2).unwrap();
        assert_eq!(data.indices, &[1, 2, 0, 4, 5, 3]);
        assert_eq!(data.object_ids, [0, 1]);
        assert_eq!(data.vertices[5].pos, [0., 2., 0.]);
        assert_eq!(
            data.objects[1],
            GpuObject {
                material: 2,
                first_index: 3,
                index_count: 3,
                base_vertex: 0,
                min: [0.; 3],
                max: [1., 2., 0.],
                kind: ObjectKind::Model as u32,
                copy: 0,
                lod_group: NO_GROUP,
                lod_role: LOD_ALWAYS,
                far_first_index: 0,
                far_index_count: 0
            }
        );
    }

    #[test]
    fn rigid_source_rejects_stale_or_nonrigid_inputs() {
        let (mut bytes, mut pin) = fixture(|_| {});
        pin.bytes += 1;
        assert!(RigidSource::from_glb(&bytes, &pin).is_err());
        pin.bytes -= 1;
        *bytes.last_mut().unwrap() ^= 1;
        assert!(RigidSource::from_glb(&bytes, &pin).is_err());
        let rejected = |update: fn(&mut Value)| {
            let (bytes, pin) = fixture(update);
            assert!(RigidSource::from_glb(&bytes, &pin).is_err());
        };
        rejected(|v| v["scenes"][0]["nodes"] = json!([]));
        rejected(|v| v["scenes"][0]["nodes"] = json!([0, 0]));
        rejected(|v| v["scenes"][0]["nodes"] = json!([1]));
        rejected(|v| v["nodes"][0] = json!({}));
        rejected(|v| {
            v["nodes"][0]["extensions"] =
                json!({"EXT_mesh_gpu_instancing":{"attributes":{"TRANSLATION":0}}})
        });
        rejected(|v| v["nodes"][0]["extensions"] = json!({"MSFT_lod":{"ids":[0]}}));
        rejected(|v| v["extensionsUsed"] = json!(["EXT_mesh_gpu_instancing"]));
        rejected(|v| v["materials"][2]["alphaMode"] = json!("MASK"));
        rejected(|v| v["materials"][0]["alphaMode"] = json!("BLEND"));
        rejected(|v| v["meshes"][0]["primitives"][1]["material"] = json!(0));
        rejected(|v| v["nodes"][0]["scale"] = json!([1, 0, 1]));
        rejected(|v| {
            v["skins"] = json!([{"joints":[0]}]);
            v["nodes"][0]["skin"] = json!(0);
        });
        rejected(|v| v["meshes"][0]["primitives"][0]["targets"] = json!([{"POSITION":0}]));
    }

    #[test]
    fn rigid_ranges_reject_drift_overflow_and_invalid_bounds() {
        let (bytes, pin) = fixture(|_| {});
        let src = RigidSource::from_glb(&bytes, &pin).unwrap();
        let reject = |update: fn(&mut CookedModel)| {
            let mut m = src.model.clone();
            update(&mut m);
            assert!(validate(&m, &src.ranges).is_err());
        };
        reject(|m| m.indices[3] = 0);
        reject(|m| m.parts[1].first_index = 0);
        reject(|m| m.parts[1].max[1] = f32::INFINITY);
        reject(|m| m.parts[0].min[0] = -1.);
        reject(|m| m.positions[4][0] = f32::NAN);
        reject(|m| m.max[2] = 0.25);
        reject(|m| m.materials[0].alpha_mode = glb::AlphaMode::Blend);
        let mut ranges = src.ranges;
        ranges[1].vertices = u32::MAX;
        assert!(validate(&src.model, &ranges).is_err());
        ranges[1].vertices = 3;
        ranges[1].indices = u32::MAX;
        assert!(validate(&src.model, &ranges).is_err());
    }

    #[test]
    #[ignore = "requires EO_RIGID_VEGETATION_GLB pointing to the pinned opaque export"]
    fn pinned_ficus_wood_preserves_all_three_primitive_ranges() -> Result<()> {
        let file = std::env::var_os("EO_RIGID_VEGETATION_GLB").context("missing fixture path")?;
        let pin = AssetRef {
            url: "Ficus_microcarpa_opaque.glb".into(),
            storey: None,
            bytes: 104751204,
            sha256: "2f2e45e3974058fcc1e636ed9c53733c7c81a8146d7c8974e3aa925bc3804e21".into(),
        };
        let source = RigidSource::from_glb(&std::fs::read(file)?, &pin)?;
        let data = source.prefix(3)?;
        assert_eq!((data.vertices.len(), data.indices.len()), (6098, 22578));
        assert_eq!(data.indices, &source.model().indices[..22578]);
        let uv = &source.model().uv0[..data.vertices.len()];
        for (v, pair) in data.vertices.iter().zip(uv) {
            let n = glb::unpack_normal(v.normal);
            // Three independently rounded signed bytes, each within 0.5/127.
            assert!(n.is_finite() && (n.length() - 1.).abs() <= 3f32.sqrt() * 0.5 / 127.);
            assert!(pair.iter().all(|x| x.is_finite()));
        }
        for tri in data.indices.chunks_exact(3) {
            let [a, b, c]: [glam::Vec2; 3] = std::array::from_fn(|i| uv[tri[i] as usize].into());
            let area = (b - a).perp_dot(c - a);
            assert!(area.is_finite() && area != 0., "degenerate UV0 on {tri:?}");
        }
        assert_eq!(data.object_ids, [0, 1, 2]);
        for (i, (start, n, name)) in [
            (0, 192, "Trunk"),
            (192, 2946, "Branch"),
            (3138, 19440, "Twig"),
        ]
        .into_iter()
        .enumerate()
        {
            let o = data.objects[i];
            assert_eq!(
                (o.first_index, o.index_count, o.base_vertex, o.material),
                (start, n, 0, i as u32)
            );
            assert_eq!(
                source.model().materials[i].name,
                format!("Ficus_microcarpa.{name}:wood")
            );
        }
        Ok(())
    }
}
