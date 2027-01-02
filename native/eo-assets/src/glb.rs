//! GLB loading: digest check, then parse with the `gltf` crate and flatten the
//! scene into one indexed mesh per building, grouped by material.
//!
//! What is kept: every mesh primitive reachable from the default scene, with
//! its node transform (translation * rotation * scale, parents first), the
//! POSITION and NORMAL attributes and the indices; every material's name and
//! its PBR factors (base colour, metallic, roughness, emissive, alpha mode).
//! Most building GLBs use the kit's procedural maps, chosen by material name.
//! Materials keep the UV sets used by their glTF texture maps.
//!
//! Nodes named `shadow-proxy*` are shadow-only casters and are excluded.

use anyhow::{Context, Result, anyhow, bail};
use glam::{Mat3, Mat4, Vec3};
use sha2::{Digest, Sha256};
use std::path::Path;

use crate::manifest::AssetRef;
use crate::material_extensions::{self, ExtensionMap, ExternalImage, MapReader, MapSource};

/// Lower-case hex SHA-256.
pub fn sha256_hex(bytes: &[u8]) -> String {
    let d = Sha256::digest(bytes);
    let mut s = String::with_capacity(64);
    for b in d.iter() {
        s.push_str(&format!("{b:02x}"));
    }
    s
}

/// Read a GLB and refuse it unless its length and SHA-256 are the manifest's,
/// as `loadVerified` in blender/runtime.js does.
pub fn read_verified(path: &Path, asset: &AssetRef) -> Result<Vec<u8>> {
    let bytes = std::fs::read(path).with_context(|| format!("reading {}", path.display()))?;
    verify_bytes(&bytes, asset)?;
    Ok(bytes)
}

pub fn verify_bytes(bytes: &[u8], asset: &AssetRef) -> Result<()> {
    if asset.bytes != 0 && bytes.len() as u64 != asset.bytes {
        bail!("{}: byte length mismatch ({} on disk, {} in the manifest); refused", asset.url, bytes.len(), asset.bytes);
    }
    let hash = sha256_hex(bytes);
    if !hash.eq_ignore_ascii_case(&asset.sha256) {
        bail!("{}: SHA-256 mismatch ({hash} on disk, {} in the manifest); refused", asset.url, asset.sha256);
    }
    Ok(())
}

/// Opaque material finish lane shared by the city and moving model cooks.
/// Negative codes cannot be mistaken for glass transmission.
pub const BRUSHED_FINISH: f32 = -256.;

/// A brushed finish is an explicit manufacturing process. A metal name alone
/// does not imply a direction, nor does a folder or an atlas containing steel.
pub fn is_brushed(name: &str) -> bool {
    let key = name.split('|').next().unwrap_or_default();
    let leaf = key.rsplit('/').next().unwrap_or_default();
    let base = leaf.split(['@', '*', '~']).next().unwrap_or_default();
    let tag = base.rsplit(':').next().unwrap_or_default().trim();
    ["brushed-stainless", "brushed-steel", "brushed-metal", "brushed-aluminium", "brushed-aluminum"]
        .iter()
        .any(|kind| tag.eq_ignore_ascii_case(kind))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum AlphaMode {
    Opaque = 0,
    Mask = 1,
    Blend = 2,
}

#[derive(Clone, Debug, PartialEq)]
pub struct CookedMaterial {
    pub extensions: crate::material_extensions::MaterialExtensions,
    pub extension_maps: Vec<ExtensionMap>,
    pub name: String,
    pub base_color: [f32; 4],
    pub metallic: f32,
    pub roughness: f32,
    pub emissive: [f32; 3],
    pub emissive_strength: f32,
    pub alpha_mode: AlphaMode,
    pub alpha_cutoff: f32,
    pub double_sided: bool,
}

impl CookedMaterial {
    fn default_material() -> Self {
        Self {
            extensions: Default::default(),
            extension_maps: Vec::new(),
            name: String::new(),
            base_color: [1.0; 4],
            metallic: 1.0,
            roughness: 1.0,
            emissive: [0.0; 3],
            emissive_strength: 1.0,
            alpha_mode: AlphaMode::Opaque,
            alpha_cutoff: 0.5,
            double_sided: false,
        }
    }
}

/// A run of indices that uses one material.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CookedPart {
    pub material: u32,
    pub first_index: u32,
    pub index_count: u32,
    pub min: [f32; 3],
    pub max: [f32; 3],
}

/// One building's model in its GLB frame (the footprint frame: +X along the
/// front edge, +Z out of it, y up from the building's base).
#[derive(Clone, Debug, PartialEq, Default)]
pub struct CookedModel {
    pub positions: Vec<[f32; 3]>,
    /// Indexed by vertex. Each UV set is empty unless a drawn material uses it.
    pub uv0: Vec<[f32; 2]>,
    pub uv1: Vec<[f32; 2]>,
    /// Unit normals packed as snorm8 x 3 (w = 0).
    pub normals: Vec<u32>,
    pub indices: Vec<u32>,
    pub parts: Vec<CookedPart>,
    /// Sorted material batches with indexed vertices changed by an authored
    /// default morph. An empty list is the original rigid representation.
    pub posed_parts: Vec<u32>,
    pub materials: Vec<CookedMaterial>,
    pub min: [f32; 3],
    pub max: [f32; 3],
    /// Mesh primitive instances drawn (after dropping shadow proxies).
    pub primitives: u32,
    /// Nodes dropped as shadow-only proxies, and their triangles.
    pub dropped_shadow_nodes: u32,
    pub dropped_shadow_triangles: u32,
}

impl CookedModel {
    pub fn triangles(&self) -> u64 {
        self.indices.len() as u64 / 3
    }

    /// Priority 8: run the cook-time AAA asset quality validator (finite positions,
    /// unit normals, physical PBR albedo/roughness bounds) on this cooked GLB model.
    pub fn validate_quality(&self) -> crate::validate::AssetValidationReport {
        crate::validate::validate_cooked_model(self)
    }
}

use std::sync::atomic::{AtomicBool, Ordering};

static WEIGHTED_NORMALS: AtomicBool = AtomicBool::new(false);

/// (`--edge-bevel` / `--no-edge-bevel`) Enable face-area-weighted vertex normals
/// with crease-angle preservation during GLB cooking for all current & future assets.
pub fn set_weighted_normals(on: bool) {
    WEIGHTED_NORMALS.store(on, Ordering::Relaxed);
}

/// Whether cook-time face-area-weighted vertex normals are enabled.
pub fn weighted_normals_enabled() -> bool {
    WEIGHTED_NORMALS.load(Ordering::Relaxed)
}

/// Recompute face-area-weighted vertex normals with crease-angle preservation
/// (`crease_cos = cos(max_angle)`, e.g. `0.615` for 52 degrees).
///
/// Adjacent faces sharing a vertex position (within 0.5 mm, bridging UV seams)
/// contribute their unnormalized cross-product (`2 * area * n`) when their angle
/// is within the crease threshold, so large planar faces dominate adjacent micro-bevels
/// (eliminating shading pillowing) while faceted curved surfaces smooth cleanly.
pub fn compute_area_weighted_normals(
    positions: &[[f32; 3]],
    indices: &[u32],
    existing: &[u32],
    crease_cos: f32,
) -> Vec<u32> {
    let n_verts = positions.len();
    let mut tri_data: Vec<(Vec3, Vec3)> = Vec::with_capacity(indices.len() / 3);
    let mut pos_tris: std::collections::HashMap<[i64; 3], Vec<usize>> = std::collections::HashMap::new();
    let quant = |p: [f32; 3]| -> [i64; 3] {
        [(p[0] * 2000.0).round() as i64, (p[1] * 2000.0).round() as i64, (p[2] * 2000.0).round() as i64]
    };
    let mut vert_tri: Vec<usize> = vec![usize::MAX; n_verts];
    for (ti, tri) in indices.chunks_exact(3).enumerate() {
        let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
        if i0 >= n_verts || i1 >= n_verts || i2 >= n_verts {
            tri_data.push((Vec3::ZERO, Vec3::ZERO));
            continue;
        }
        let p0 = Vec3::from(positions[i0]);
        let p1 = Vec3::from(positions[i1]);
        let p2 = Vec3::from(positions[i2]);
        let area_n = (p1 - p0).cross(p2 - p0);
        let unit_n = area_n.normalize_or_zero();
        tri_data.push((area_n, unit_n));
        if unit_n.length_squared() > 0.5 {
            for &vi in &[i0, i1, i2] {
                if vert_tri[vi] == usize::MAX {
                    vert_tri[vi] = ti;
                }
                pos_tris.entry(quant(positions[vi])).or_default().push(ti);
            }
        }
    }
    let mut out = existing.to_vec();
    out.resize(n_verts, 0);
    for vi in 0..n_verts {
        let base_ti = vert_tri[vi];
        if base_ti == usize::MAX {
            continue;
        }
        let (_, base_u) = tri_data[base_ti];
        if base_u.length_squared() < 0.5 {
            continue;
        }
        let ref_n = if out[vi] != 0 {
            let un = unpack_normal(out[vi]).normalize_or_zero();
            if un.dot(base_u) > 0.2 { un } else { base_u }
        } else {
            base_u
        };
        let mut acc = Vec3::ZERO;
        if let Some(tris) = pos_tris.get(&quant(positions[vi])) {
            for &ti in tris {
                let (aw, u) = tri_data[ti];
                if u.dot(ref_n) >= crease_cos {
                    acc += aw;
                }
            }
        }
        if acc.length_squared() > 1e-12 {
            out[vi] = pack_normal(acc.normalize());
        } else if out[vi] == 0 {
            out[vi] = pack_normal(base_u);
        }
    }
    out
}

pub fn pack_normal(n: Vec3) -> u32 {
    let n = n.normalize_or(Vec3::Y);
    let q = |v: f32| ((v.clamp(-1.0, 1.0) * 127.0).round() as i32 as i8) as u8 as u32;
    q(n.x) | (q(n.y) << 8) | (q(n.z) << 16)
}

pub fn unpack_normal(p: u32) -> Vec3 {
    let c = |s: u32| (((p >> s) & 255) as u8 as i8) as f32 / 127.0;
    Vec3::new(c(0), c(8), c(16))
}

/// Pack a unit normal `(x, y, z)` and signed curvature `curv` (`-127..=+127`)
/// into `snorm8x4` (`[nx, ny, nz, curv]`), matching [`pack_normal`] when `curv == 0`.
pub fn pack_normal_with_curv(n: [f32; 3], curv: i8) -> u32 {
    let base = pack_normal(Vec3::from(n));
    let c = curv.clamp(-127, 127) as u8 as u32;
    (base & 0x00ff_ffff) | (c << 24)
}

/// Extract the signed curvature byte (`-127..=+127`) stored in `normal[3]`.
pub fn unpack_normal_curv(p: u32) -> i8 {
    ((p >> 24) & 0xff) as u8 as i8
}

/// Subdivide smooth curved triangles in `model` 1->4 using Vlachos Curved
/// PN-Triangles while preserving material parts, watertight seams, flat
/// architectural planes, and sharp creases (`dot <= crease_cos`).
///
/// Returns the number of curved triangles subdivided.
pub fn polish_cooked_model_subdivide(model: &mut CookedModel, crease_cos: f32) -> usize {
    polish_cooked_model_subdivide_with_uv(model, None, crease_cos)
}

/// Like [`polish_cooked_model_subdivide`], also linearly interpolating `uvs`
/// onto newly created curved edge midpoints when provided.
pub fn polish_cooked_model_subdivide_with_uv(
    model: &mut CookedModel,
    uvs: Option<&mut Vec<[f32; 2]>>,
    crease_cos: f32,
) -> usize {
    if model.positions.is_empty() || model.indices.len() < 3 {
        return 0;
    }
    let old_v = model.positions.len();
    let normals_f32: Vec<[f32; 3]> = model
        .normals
        .iter()
        .map(|&p| if p & 0x00ff_ffff == 0 { [0.0, 0.0, 0.0] } else { unpack_normal(p).to_array() })
        .collect();
    let uv_slice: &[[f32; 2]] = uvs.as_deref().map(Vec::as_slice).unwrap_or(&[]);
    let part_ranges: Vec<(u32, u32)> = model
        .parts
        .iter()
        .map(|p| (p.first_index, p.index_count))
        .collect();
    let (sub, new_ranges) = crate::mesh_polish::subdivide_curved_triangles_by_parts(
        &model.positions,
        &normals_f32,
        uv_slice,
        &model.indices,
        &part_ranges,
        crease_cos,
    );
    if sub.curved_triangles == 0 {
        return 0;
    }
    let mut packed_normals = Vec::with_capacity(sub.normals.len());
    packed_normals.extend_from_slice(&model.normals[..old_v.min(model.normals.len())]);
    for &n in &sub.normals[packed_normals.len()..] {
        let v = Vec3::from(n);
        packed_normals.push(if v.length_squared() < 1e-6 { 0 } else { pack_normal(v) });
    }
    model.positions = sub.positions;
    model.normals = packed_normals;
    model.indices = sub.indices;
    for (part, (first, count)) in model.parts.iter_mut().zip(new_ranges) {
        part.first_index = first;
        part.index_count = count;
        let (mut mn, mut mx) = ([f32::MAX; 3], [f32::MIN; 3]);
        let start = first as usize;
        let end = (first + count) as usize;
        for &i in &model.indices[start..end] {
            let v = model.positions[i as usize];
            for k in 0..3 {
                mn[k] = mn[k].min(v[k]);
                mx[k] = mx[k].max(v[k]);
            }
        }
        if count > 0 {
            part.min = mn;
            part.max = mx;
        }
    }
    let (mut mn, mut mx) = ([f32::MAX; 3], [f32::MIN; 3]);
    for v in &model.positions {
        for k in 0..3 {
            mn[k] = mn[k].min(v[k]);
            mx[k] = mx[k].max(v[k]);
        }
    }
    if !model.positions.is_empty() {
        model.min = mn;
        model.max = mx;
    }
    if let Some(uv_vec) = uvs {
        *uv_vec = sub.uvs;
    }
    sub.curved_triangles
}

fn is_shadow_proxy(name: Option<&str>) -> bool {
    name.map(|n| n.starts_with("shadow-proxy")).unwrap_or(false)
}

fn materials_of(doc: &gltf::Document) -> Vec<CookedMaterial> {
    doc.materials()
        .map(|m| {
            let pbr = m.pbr_metallic_roughness();
            let mut name = m.name().unwrap_or_default().to_string();
            let mut base_color = pbr.base_color_factor();
            let mut roughness = pbr.roughness_factor();
            let mut metallic = pbr.metallic_factor();
            let mut alpha_mode = match m.alpha_mode() {
                gltf::material::AlphaMode::Opaque => AlphaMode::Opaque,
                gltf::material::AlphaMode::Mask => AlphaMode::Mask,
                gltf::material::AlphaMode::Blend => AlphaMode::Blend,
            };
            // Exterior Blender buildings carry an unshadowed `int-plaster` hollow shell
            // behind window openings (some facades omit `glass-clear`, leaving punched holes
            // open onto raw `int-plaster`, e.g. `sf-building-262689159` +X wall, while its
            // `glazing` node uses opaque dark `painted-white@26221f`/`@1c1e22`). Verified
            // absent from all playable `beaver-terrace` GLBs. Re-map to `glass-shell` so
            // missing-glass punched openings receive glossy Fresnel reflections + 3D parallax
            // `rm_atlas` interiors, while glazed facades still draw `glass-clear` in front.
            if ((name == "int-plaster" || name.starts_with("int-plaster@")) && roughness >= 0.85)
                || name == "painted-white@26221f"
                || name == "painted-white@1c1e22"
            {
                name = "glass-shell".to_string();
                base_color = [0.22, 0.26, 0.30, 1.0];
                roughness = 0.08;
                metallic = 0.02;
                alpha_mode = AlphaMode::Opaque;
            }
            // `sf-building-262716139`'s 4 ground-floor Beaux-Arts arched storefront bays
            // (`painted-white@d8cca8`, unique to this GLB across all 345 models) were
            // exported as opaque beige quads behind iron mullions (`painted-steel@141516`).
            // Re-map to `glass-storefront` so the 4 arched bays read as glazed retail/lobby
            // windows with 3D `rm_atlas` interiors and sky/street reflections.
            if name == "painted-white@d8cca8" {
                name = "glass-storefront".to_string();
                base_color = [0.60, 0.65, 0.68, 0.86];
                roughness = 0.05;
                metallic = 0.0;
                alpha_mode = AlphaMode::Blend;
            }
            // Three exterior Blender GLB plinth retaining walls (`sf-building-262689168`,
            // `1469656012`, `262716134`) inherited garden-hedge green on their rigid 1.4 m
            // sidewalk retaining walls (`painted-stucco@4a6a3c` / `@48683c`), reading as
            // smooth green boxes. Re-skin to weathered hillside ashlar stone masonry.
            if name == "painted-stucco@4a6a3c" || name == "painted-stucco@48683c" {
                name = "limestone-ashlar@8a8478".to_string();
                base_color = [0.25, 0.235, 0.205, 1.0];
                roughness = 0.90;
                metallic = 0.0;
            }
            CookedMaterial {
                extensions: crate::material_extensions::MaterialExtensions::read(&m),
                extension_maps: Vec::new(),
                name,
                base_color,
                metallic,
                roughness,
                emissive: m.emissive_factor(),
                emissive_strength: m.emissive_strength().unwrap_or(1.0),
                alpha_mode,
                alpha_cutoff: m.alpha_cutoff().unwrap_or(0.5),
                double_sided: m.double_sided(),
            }
        })
        .collect()
}

struct PrimOut {
    posed: bool,
    material: u32,
    indices: Vec<u32>,
}

// Static import only. Animated scenes and skin palettes have their own
// ownership. Node weights override the mesh defaults, including all-zero.
fn baked_weights<'a>(eligible: bool, node: Option<&'a [f32]>, mesh: Option<&'a [f32]>) -> Option<&'a [f32]> {
    node.or(mesh).filter(|w| eligible && w.iter().any(|&x| x != 0.))
}

#[derive(Default, Clone)]
struct Morph {
    position: Vec3,
    normal: Vec3,
    changed: bool,
}

fn morph_deltas(
    p: &gltf::Primitive<'_>, blob: Option<&[u8]>, count: usize, weights: &[f32],
) -> Result<Vec<Morph>> {
    use gltf::accessor::{DataType, Dimensions, Iter};
    anyhow::ensure!(weights.len() == p.morph_targets().len(), "morph weight count mismatch");
    let mut deltas = vec![Morph::default(); count];
    for (target, &weight) in p.morph_targets().zip(weights) {
        anyhow::ensure!(weight.is_finite(), "non-finite morph weight");
        if weight == 0. { continue; }
        // Native tangents come from the final triangles and their UVs.
        for (normal, input) in [(false, target.positions()), (true, target.normals())] {
            let Some(a) = input else { continue };
            anyhow::ensure!(!normal || p.get(&gltf::Semantic::Normals).is_some(), "morph without base NORMAL");
            anyhow::ensure!(a.count() == count && a.data_type() == DataType::F32
                && a.dimensions() == Dimensions::Vec3, "invalid morph delta format or count");
            check_stride(&a)?;
            let values = Iter::<[f32; 3]>::new(a, |b| match b.source() {
                gltf::buffer::Source::Bin => blob,
                gltf::buffer::Source::Uri(_) => None,
            }).context("unreadable morph delta")?;
            for (d, v) in deltas.iter_mut().zip(values) {
                let lane = if normal { &mut d.normal } else { &mut d.position };
                *lane += Vec3::from(v) * weight;
                anyhow::ensure!(lane.is_finite(), "non-finite morph delta");
            }
        }
    }
    Ok(deltas)
}

// The glTF reader selects typed iterators directly from the accessor format.
// Check their shapes and counts before reading or joining material batches.
fn triangle_layout(p: &gltf::Primitive<'_>) -> Result<(u32, u32)> {
    use gltf::Semantic;
    use gltf::accessor::{DataType::*, Dimensions::*};

    if p.mode() != gltf::mesh::Mode::Triangles {
        bail!("primitive mode {:?} is not supported (triangles only)", p.mode());
    }
    let vertices = p.get(&Semantic::Positions).context("primitive without POSITION")?.count();
    anyhow::ensure!(vertices > 0, "empty POSITION");
    for (semantic, accessor) in p.attributes() {
        anyhow::ensure!(accessor.count() == vertices, "{semantic:?} count differs from POSITION");
        let format = (accessor.data_type(), accessor.dimensions());
        let valid = match semantic {
            Semantic::Positions | Semantic::Normals => format == (F32, Vec3),
            Semantic::TexCoords(_) => matches!(format, (U8 | U16 | F32, Vec2)),
            Semantic::Colors(_) => matches!(format, (U8 | U16 | F32, Vec3 | Vec4)),
            _ => true,
        };
        anyhow::ensure!(valid, "unsupported {semantic:?} format {format:?}");
        check_stride(&accessor)?;
    }
    let count = if let Some(ix) = p.indices() {
        anyhow::ensure!(ix.dimensions() == Scalar && matches!(ix.data_type(), U8 | U16 | U32), "invalid index format");
        check_stride(&ix)?;
        ix.count()
    } else {
        vertices
    };
    anyhow::ensure!(count > 0 && count % 3 == 0, "{count} indices do not form complete triangles");
    Ok((u32::try_from(vertices)?, u32::try_from(count)?))
}

fn check_stride(accessor: &gltf::Accessor<'_>) -> Result<()> {
    if let Some(stride) = accessor.view().and_then(|v| v.stride()) {
        anyhow::ensure!(stride >= accessor.size(), "accessor {} has overlapping elements", accessor.index());
    }
    if let Some(sparse) = accessor.sparse() {
        anyhow::ensure!((1..=accessor.count()).contains(&sparse.count()), "invalid sparse accessor count");
    }
    Ok(())
}

/// Parse a (verified) GLB and flatten it. In-memory inputs must be self-contained.
pub fn cook_glb(bytes: &[u8]) -> Result<CookedModel> {
    cook_mesh_colored(bytes, None, None, None, None, None, None, MapSource::All)
}

/// For a custom material pipeline that already resolves the five core textures.
pub fn cook_glb_extensions_only(bytes: &[u8]) -> Result<CookedModel> {
    cook_mesh(bytes, None, None, None, None, None)
}

pub(crate) fn cook_file(bytes: &[u8], directory: &Path, images: &mut Vec<ExternalImage>) -> Result<CookedModel> {
    cook_mesh_colored(bytes, None, None, None, None, None, None, MapSource::Verified(directory, images))
}

/// Return the first texture coordinates in the same vertex order as the cooked mesh.
pub fn cook_glb_with_uv0(bytes: &[u8]) -> Result<(CookedModel, Vec<[f32; 2]>)> {
    let mut uv = Vec::new();
    let model = cook_mesh(bytes, Some(&mut uv), None, None, None, None)?;
    Ok((model, uv))
}

/// Preserve the light coordinates and optional near-field visibility in TEXCOORD_1.x.
/// Older primitives without baked visibility receive a fully exposed ambient term.
pub fn cook_glb_with_visibility(bytes: &[u8], placements: &std::collections::HashMap<String, Mat4>) -> Result<(CookedModel, Vec<[f32; 2]>, Vec<f32>)> {
    let mut uv = Vec::new();
    let mut visibility = Vec::new();
    let model = cook_mesh(bytes, Some(&mut uv), Some(&mut visibility), None, Some(placements), None)?;
    Ok((model, uv, visibility))
}

/// Additional UV data stays sparse. Most of a furnished building has no cut-fabric pattern.
pub type CutPattern = std::collections::HashMap<u32, [u8; 2]>;

pub fn cook_glb_with_cut_pattern(
    bytes: &[u8], placements: &std::collections::HashMap<String, Mat4>,
) -> Result<(CookedModel, Vec<[f32; 2]>, Vec<f32>, CutPattern)> {
    cook_furnished_glb(bytes, placements, true, None)
}

/// Cook selected architectural meshes before material batching. Placement and
/// lighting attributes use the same vertex order as the surviving primitives.
pub fn cook_furnished_glb(
    bytes: &[u8],
    placements: &std::collections::HashMap<String, Mat4>,
    read_pattern: bool,
    omit_mesh: Option<fn(&str) -> bool>,
) -> Result<(CookedModel, Vec<[f32; 2]>, Vec<f32>, CutPattern)> {
    let filter = omit_mesh.as_ref().map(|f| f as &dyn Fn(&str) -> bool);
    cook_furnished_glb_filtered(bytes, placements, read_pattern, filter)
}

/// Apply a selection from the installed asset manifest before any shared material batching.
pub fn cook_furnished_glb_filtered(
    bytes: &[u8],
    placements: &std::collections::HashMap<String, Mat4>,
    read_pattern: bool,
    omit_mesh: Option<&dyn Fn(&str) -> bool>,
) -> Result<(CookedModel, Vec<[f32; 2]>, Vec<f32>, CutPattern)> {
    let mut light = Vec::new();
    let mut contact = Vec::new();
    let mut cut = CutPattern::new();
    let model = cook_mesh(bytes, Some(&mut light), Some(&mut contact), read_pattern.then_some(&mut cut), Some(placements), omit_mesh)?;
    Ok((model, light, contact, cut))
}

fn cook_mesh(bytes: &[u8], uv: Option<&mut Vec<[f32; 2]>>, visibility: Option<&mut Vec<f32>>, cut: Option<&mut CutPattern>, placements: Option<&std::collections::HashMap<String, Mat4>>, omit_mesh: Option<&dyn Fn(&str) -> bool>) -> Result<CookedModel> {
    cook_mesh_colored(bytes, uv, visibility, cut, placements, omit_mesh, None, MapSource::ExtensionsOnly)
}

/// Return each vertex's first colour (COLOR_0, linear RGB) in the same vertex order as the cooked mesh: a baked
/// light per vertex (the Embarcadero station's Cycles bake). A primitive without COLOR_0 is refused.
pub fn cook_glb_with_colors(bytes: &[u8]) -> Result<(CookedModel, Vec<[f32; 3]>)> {
    let mut colors = Vec::new();
    let model = cook_mesh_colored(bytes, None, None, None, None, None, Some(&mut colors), MapSource::ExtensionsOnly)?;
    Ok((model, colors))
}

/// Cook mapped geometry with authored vertex colours and stable vertex indices.
/// The colour stream requires the original topology, including when curved
/// subdivision is enabled for ordinary unrigged assets.
pub fn cook_glb_with_colors_and_maps(bytes: &[u8]) -> Result<(CookedModel, Vec<[f32; 3]>)> {
    let mut colors = Vec::new();
    let model = cook_mesh_colored(bytes, None, None, None, None, None, Some(&mut colors), MapSource::All)?;
    anyhow::ensure!(colors.len() == model.positions.len(), "COLOR_0 count mismatch");
    Ok((model, colors))
}

#[allow(clippy::too_many_arguments)]
fn cook_mesh_colored(bytes: &[u8], mut uv: Option<&mut Vec<[f32; 2]>>, mut visibility: Option<&mut Vec<f32>>, mut cut: Option<&mut CutPattern>, placements: Option<&std::collections::HashMap<String, Mat4>>, omit_mesh: Option<&dyn Fn(&str) -> bool>, mut colors: Option<&mut Vec<[f32; 3]>>, source: MapSource<'_>) -> Result<CookedModel> {
    let gltf = material_extensions::parse_glb(bytes).map_err(|e| anyhow!("glTF parse: {e}"))?;
    let blob = gltf.blob.as_deref();
    let doc = &gltf.document;
    let mut model = CookedModel::default();
    let mut materials = materials_of(doc);
    if doc.textures().len() != 0 || material_extensions::has_maps(doc) {
        let mut images = MapReader::with_source(doc, blob.unwrap_or_default(), source);
        for (material, input) in materials.iter_mut().zip(doc.materials()) {
            material.extension_maps = images.read(&input)?;
        }
    }
    let default_material = materials.len() as u32;
    let mut used_default = false;
    let mut prims: Vec<PrimOut> = Vec::new();
    let mut total_indices = 0u32;
    let scene = match doc.default_scene().or_else(|| doc.scenes().next()) {
        Some(s) => s,
        None => {
            // An empty GLB (no scene, no meshes) is a valid build: nothing to draw.
            model.materials = materials;
            return Ok(model);
        }
    };
    let mut stack: Vec<_> = scene.nodes().map(|n| (n, Mat4::IDENTITY, false)).collect();
    while let Some((node, parent, parent_reflected)) = stack.pop() {
        let local = Mat4::from_cols_array_2d(&node.transform().matrix());
        // Only glTF nodes set the source winding. An external assembly
        // placement has its own coordinate convention, even when mirrored.
        let reflected = parent_reflected ^ (Mat3::from_mat4(local).as_dmat3().determinant() < 0.);
        let mut world = parent * local;
        // World-space placement on the assembly root is inherited by every mesh and normal.
        if let Some(m) = placements.and_then(|p| p.get(node.name().unwrap_or_default())) {
            world = *m * world;
        }
        for child in node.children() {
            stack.push((child, world, reflected));
        }
        let Some(mesh) = node.mesh() else { continue };
        if omit_mesh.is_some_and(|omit| omit(node.name().unwrap_or_default())) {
            continue;
        }
        if is_shadow_proxy(node.name()) {
            model.dropped_shadow_nodes += 1;
            for p in mesh.primitives() {
                if let Some(acc) = p.indices() {
                    model.dropped_shadow_triangles += acc.count() as u32 / 3;
                }
            }
            continue;
        }
        let weights = baked_weights(node.skin().is_none() && doc.animations().len() == 0,
            node.weights(), mesh.weights());
        for p in mesh.primitives() {
            let (vertex_count, index_count) = triangle_layout(&p)
                .with_context(|| format!("mesh {} primitive {}", mesh.index(), p.index()))?;
            let base = u32::try_from(model.positions.len())?;
            let end = base.checked_add(vertex_count).context("GLB vertex count exceeds u32")?;
            total_indices = total_indices.checked_add(index_count).context("GLB index count exceeds u32")?;
            let reader = p.reader(|b| match b.source() {
                gltf::buffer::Source::Bin => blob,
                gltf::buffer::Source::Uri(_) => None,
            });
            let positions = reader.read_positions().context("unreadable POSITION")?;
            model.positions.reserve(positions.len());
            let mut morph = weights.map(|w| morph_deltas(&p, blob, vertex_count as usize, w)).transpose()?;
            for (i, position) in positions.enumerate() {
                let local = Vec3::from(position);
                let wp = if let Some(d) = morph.as_mut() {
                    let posed = world.transform_point3(local + d[i].position);
                    d[i].changed = posed != world.transform_point3(local);
                    posed
                } else {
                    world.transform_point3(local)
                };
                anyhow::ensure!(wp.is_finite(), "non-finite transformed POSITION");
                model.positions.push(wp.to_array());
            }
            if p.get(&gltf::Semantic::Normals).is_some() {
                let normals = reader.read_normals().context("unreadable NORMAL")?;
                let linear = Mat3::from_mat4(world);
                anyhow::ensure!(linear.determinant() != 0., "singular transform for NORMAL");
                let normal_m = linear.inverse().transpose();
                model.normals.reserve(normals.len());
                for (i, normal) in normals.enumerate() {
                    let local = Vec3::from(normal);
                    let n = if let Some(d) = morph.as_mut() {
                        let posed = normal_m * (local + d[i].normal);
                        d[i].changed |= pack_normal(posed) != pack_normal(normal_m * local);
                        posed
                    } else {
                        normal_m * local
                    };
                    anyhow::ensure!(n.is_finite(), "non-finite transformed NORMAL");
                    model.normals.push(pack_normal(n));
                }
            } else {
                // A missing normal stays zero: the shader then takes the face normal.
                model.normals.resize(end as usize, 0);
            }
            if let Some(colors) = colors.as_deref_mut() {
                for rgba in reader.read_colors(0).context("primitive without readable COLOR_0")?.into_rgba_f32() {
                    anyhow::ensure!(rgba.iter().all(|c| c.is_finite()), "non-finite COLOR_0");
                    colors.push([rgba[0], rgba[1], rgba[2]]);
                }
            }
            let maps = p.material().index().map(|i| materials[i].extension_maps.as_slice()).unwrap_or_default();
            for (set, output) in [(0, &mut model.uv0), (1, &mut model.uv1)] {
                // A custom UV0 bake may coexist with a glTF extension on UV1.
                // Preserve both in the shared record used by the draw path.
                let mapped = maps.iter().any(|m| m.uv_set == set)
                    || (set == 0 && uv.is_some() && maps.iter().any(|m| m.uv_set == 1));
                if !mapped && !(set == 0 && uv.is_some()) { continue; }
                let allow_auto_uv = set == 0 && !mapped && crate::mesh_polish::auto_uv_enabled()
                    && visibility.is_none() && cut.is_none();
                if allow_auto_uv && p.get(&gltf::Semantic::TexCoords(0)).is_none() {
                    if let Some(out) = uv.as_deref_mut() { out.resize(end as usize, [0.; 2]); }
                    continue;
                }
                if mapped { output.resize(base as usize, [0.; 2]); }
                let coords = reader.read_tex_coords(set).with_context(|| format!("primitive without readable TEXCOORD_{set}"))?;
                for coord in coords.into_f32() {
                    anyhow::ensure!(allow_auto_uv || coord.iter().all(|v| v.is_finite()), "non-finite TEXCOORD_{set}");
                    if mapped { output.push(coord); }
                    if set == 0 && let Some(out) = uv.as_deref_mut() { out.push(coord); }
                }
            }
            if let Some(values) = visibility.as_deref_mut() {
                if p.get(&gltf::Semantic::TexCoords(1)).is_some() {
                    for [value, _] in reader.read_tex_coords(1).context("unreadable TEXCOORD_1")?.into_f32() {
                        anyhow::ensure!((0.0..=1.0).contains(&value), "invalid near-field visibility");
                        values.push(value);
                    }
                } else {
                    values.resize(end as usize, 1.0);
                }
            }
            if let Some(pattern) = cut.as_deref_mut()
                && p.get(&gltf::Semantic::TexCoords(2)).is_some()
            {
                let coords = reader.read_tex_coords(2).context("unreadable TEXCOORD_2")?.into_f32();
                for (i, uv) in coords.enumerate() {
                    anyhow::ensure!(uv.iter().all(|c| (0.0..=1.0).contains(c)), "cut pattern outside fabric");
                    pattern.insert(base + i as u32, uv.map(|v| (v * 255.).round() as u8));
                }
            }
            // A bad local index can still land inside the next primitive once
            // batches share a vertex buffer. Check before adding the base.
            let mut indices = if p.indices().is_some() {
                let ix = reader.read_indices().context("unreadable indices")?.into_u32();
                let mut indices = Vec::with_capacity(ix.len());
                for i in ix {
                    anyhow::ensure!(i < vertex_count, "mesh {} primitive {} index {i} outside {vertex_count} vertices", mesh.index(), p.index());
                    indices.push(base + i);
                }
                indices
            } else {
                (base..end).collect()
            };
            if reflected {
                // Preserve vertex IDs, UV gradients and the inverse-transpose
                // normal. The face normal must agree for missing normals too.
                for face in indices.chunks_exact_mut(3) {
                    face.swap(1, 2);
                }
            }
            let material = match p.material().index() {
                Some(i) => i as u32,
                None => {
                    used_default = true;
                    default_material
                }
            };
            model.primitives += 1;
            let posed = morph.is_some_and(|d| indices.iter().any(|&i| d[(i - base) as usize].changed));
            prims.push(PrimOut { material, indices, posed });
        }
    }
    for coords in [&mut model.uv0, &mut model.uv1] {
        if !coords.is_empty() { coords.resize(model.positions.len(), [0.; 2]); }
    }
    if used_default {
        materials.push(CookedMaterial::default_material());
    }
    // Group by material, in material order: one part per material.
    model.indices.reserve(total_indices as usize);
    let mut order: Vec<u32> = prims.iter().map(|p| p.material).collect();
    order.sort_unstable();
    order.dedup();
    for m in order {
        let first = model.indices.len() as u32;
        let (mut mn, mut mx) = ([f32::MAX; 3], [f32::MIN; 3]);
        let mut posed = false;
        for p in prims.iter().filter(|p| p.material == m) {
            posed |= p.posed;
            for &i in &p.indices {
                let v = model.positions[i as usize];
                for k in 0..3 {
                    mn[k] = mn[k].min(v[k]);
                    mx[k] = mx[k].max(v[k]);
                }
            }
            model.indices.extend_from_slice(&p.indices);
        }
        let count = model.indices.len() as u32 - first;
        if count > 0 {
            if posed { model.posed_parts.push(model.parts.len() as u32); }
            model.parts.push(CookedPart { material: m, first_index: first, index_count: count, min: mn, max: mx });
        }
    }
    let (mut mn, mut mx) = ([f32::MAX; 3], [f32::MIN; 3]);
    for v in &model.positions {
        for k in 0..3 {
            mn[k] = mn[k].min(v[k]);
            mx[k] = mx[k].max(v[k]);
        }
    }
    if model.positions.is_empty() {
        mn = [0.0; 3];
        mx = [0.0; 3];
    }
    model.min = mn;
    model.max = mx;
    model.materials = materials;
    if weighted_normals_enabled() && !model.positions.is_empty() && !model.indices.is_empty() {
        model.normals = compute_area_weighted_normals(&model.positions, &model.indices, &model.normals, 0.615);
    }
    if crate::mesh_polish::subdivide_curved_enabled()
        && visibility.is_none()
        && cut.is_none()
        && colors.is_none()
        && !model.positions.is_empty()
        && model.positions.len() <= 250_000
        && !model.indices.is_empty()
    {
        polish_cooked_model_subdivide_with_uv(
            &mut model,
            uv.as_deref_mut(),
            crate::mesh_polish::DEFAULT_CREASE_COS,
        );
    }
    if crate::mesh_polish::auto_uv_enabled()
        && visibility.is_none()
        && cut.is_none()
        && let Some(uv) = uv.as_deref_mut()
        && !model.positions.is_empty()
        && !model.indices.is_empty()
    {
        let normals_f32: Vec<[f32; 3]> = model
            .normals
            .iter()
            .map(|&p| if p & 0x00ff_ffff == 0 { [0.0, 0.0, 0.0] } else { unpack_normal(p).to_array() })
            .collect();
        crate::mesh_polish::auto_unwrap_missing_uvs(&model.positions, &normals_f32, &model.indices, uv);
    }
    if crate::mesh_polish::bake_curvature_enabled()
        && !model.positions.is_empty()
        && !model.indices.is_empty()
    {
        let normals_f32: Vec<[f32; 3]> = model
            .normals
            .iter()
            .map(|&p| if p & 0x00ff_ffff == 0 { [0.0, 0.0, 0.0] } else { unpack_normal(p).to_array() })
            .collect();
        let curv = crate::mesh_polish::bake_vertex_curvature_ao(&model.positions, &normals_f32, &model.indices);
        for (packed, c) in model.normals.iter_mut().zip(curv) {
            let c_byte = c.clamp(-127, 127) as u8 as u32;
            *packed = (*packed & 0x00ff_ffff) | (c_byte << 24);
        }
    }
    Ok(model)
}

/// Vertex, index and primitive counts a GLB's JSON header declares (no
/// buffer reads, no digest check): enough to reserve GPU space before the
/// model itself is loaded.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GlbCounts {
    pub vertices: u32,
    pub indices: u32,
    pub primitives: u32,
    /// Materials the GLB declares (plus the default one if a primitive has none).
    pub materials: u32,
    /// A GLB with effective default weights needs a pose-aware cache key.
    pub default_morph: bool,
    /// Distinct materials the drawn primitives use = parts after cooking.
    pub parts: u32,
}

/// What a GLB's JSON chunk says, without reading or checking its binary chunk.
pub struct GlbHeader {
    pub counts: GlbCounts,
    /// The renderer can request the verified model before resolving textured materials.
    pub has_extension_maps: bool,
    /// Material factors in cooked order. Image bytes require a verified load.
    pub materials: Vec<CookedMaterial>,
}

pub fn peek_counts(path: &Path) -> Result<GlbCounts> {
    Ok(peek_header(path)?.counts)
}

fn read_header(path: &Path) -> Result<gltf::json::Root> {
    use std::io::Read;
    let mut f = std::fs::File::open(path).with_context(|| format!("opening {}", path.display()))?;
    let mut head = [0u8; 20];
    f.read_exact(&mut head)?;
    if &head[0..4] != b"glTF" || &head[16..20] != b"JSON" {
        bail!("{}: not a GLB", path.display());
    }
    let len = u32::from_le_bytes(head[12..16].try_into().unwrap()) as usize;
    anyhow::ensure!(len as u64 <= f.metadata()?.len().saturating_sub(20), "truncated GLB header");
    let mut json = vec![0u8; len];
    f.read_exact(&mut json)?;
    gltf::json::deserialize::from_slice(&json).map_err(|e| anyhow!("{}: {e}", path.display()))
}

// A cache-key check alone must not walk an unverified hierarchy or
// dereference unchecked accessor indices.
fn default_morph(root: &gltf::json::Root) -> bool {
    root.animations.is_empty() && root.nodes.iter().any(|node| {
        let Some(mesh) = node.mesh.and_then(|m| root.meshes.get(m.value())) else { return false };
        baked_weights(node.skin.is_none(), node.weights.as_deref(), mesh.weights.as_deref()).is_some()
    })
}

pub(crate) fn peek_default_morph(path: &Path) -> Result<bool> {
    Ok(default_morph(&read_header(path)?))
}

/// Read only the JSON chunk of a GLB and total what its default scene draws
/// (shadow-proxy nodes excluded, as `cook_glb` excludes them). Enough to
/// reserve GPU space and resolve materials before the model is loaded.
pub fn peek_header(path: &Path) -> Result<GlbHeader> {
    let root = read_header(path)?;
    let mut c = GlbCounts { materials: root.materials.len() as u32, default_morph: default_morph(&root),
        ..Default::default() };
    let mut used: Vec<u32> = Vec::new();
    let scene = root.scene.map(|s| s.value()).unwrap_or(0);
    let mut any_default = false;
    if let Some(scene) = root.scenes.get(scene) {
        let mut stack: Vec<usize> = scene.nodes.iter().map(|n| n.value()).collect();
        while let Some(ni) = stack.pop() {
            let node = &root.nodes[ni];
            if let Some(ch) = &node.children {
                stack.extend(ch.iter().map(|n| n.value()));
            }
            let Some(mi) = node.mesh else { continue };
            if is_shadow_proxy(node.name.as_deref()) {
                continue;
            }
            for p in &root.meshes[mi.value()].primitives {
                let pos = p.attributes.get(&gltf::json::validation::Checked::Valid(gltf::Semantic::Positions));
                let nv = pos.map(|a| root.accessors[a.value()].count.0 as u32).unwrap_or(0);
                c.vertices += nv;
                c.indices += p.indices.map(|a| root.accessors[a.value()].count.0 as u32).unwrap_or(nv);
                c.primitives += 1;
                match p.material {
                    Some(m) => used.push(m.value() as u32),
                    None => {
                        any_default = true;
                        used.push(u32::MAX);
                    }
                }
            }
        }
    }
    used.sort_unstable();
    used.dedup();
    c.parts = used.len() as u32;
    let doc = gltf::Document::from_json_without_validation(root);
    let mut materials = materials_of(&doc);
    if any_default {
        c.materials += 1;
        materials.push(CookedMaterial::default_material());
    }
    let has_extension_maps = material_extensions::has_maps(&doc);
    Ok(GlbHeader { counts: c, materials, has_extension_maps })
}

#[cfg(test)]
mod geometry_tests {
    use super::*;
    use serde_json::{Value, json};

    // Two primitives sharing a material. The second starts at vertex 3
    // after batching, where a stray index in the first can appear valid.
    fn fixture(change: impl FnOnce(&mut Value, &mut Vec<u8>)) -> Vec<u8> {
        let mut bin = Vec::new();
        for f in [
            0.0_f32, 0., 0., 1., 0., 0., 0., 1., 0., // positions
            0., 0., 1., 0., 0., 1., 0., 0., 1.,     // normals
            -1., 0., 2., 0., 0., 1.,                 // tiling UVs
        ] {
            bin.extend(f.to_le_bytes());
        }
        bin.extend([0, 1, 2, 0]);
        let mut doc = json!({
            "asset":{"version":"2.0"}, "scenes":[{"nodes":[0]}], "nodes":[{"mesh":0}],
            "buffers":[{"byteLength":bin.len()}],
            "bufferViews":[{"buffer":0,"byteLength":bin.len()}],
            "accessors":[
                {"bufferView":0,"componentType":5126,"count":3,"type":"VEC3","min":[0,0,0],"max":[1,1,0]},
                {"bufferView":0,"byteOffset":36,"componentType":5126,"count":3,"type":"VEC3"},
                {"bufferView":0,"byteOffset":72,"componentType":5126,"count":3,"type":"VEC2"},
                {"bufferView":0,"byteOffset":96,"componentType":5121,"count":3,"type":"SCALAR"}
            ],
            "meshes":[{"primitives":[
                {"attributes":{"POSITION":0,"NORMAL":1,"TEXCOORD_0":2},"indices":3},
                {"attributes":{"POSITION":0,"TEXCOORD_0":2}}
            ]}]
        });
        change(&mut doc, &mut bin);
        gltf::binary::Glb {
            header: gltf::binary::Header { magic: *b"glTF", version: 2, length: 0 },
            json: serde_json::to_vec(&doc).unwrap().into(),
            bin: Some(bin.into()),
        }.to_vec().unwrap()
    }

    fn morph_fixture(edit: impl FnOnce(&mut Value)) -> Vec<u8> {
        fixture(|doc, bin| {
            // The middle vertex of the first mesh moves out of the plane.
            // A second material uses the same weights and a zero target.
            for z in [0f32, 1., 0., 0., 0., 0.] {
                bin.extend([0., 0., z].into_iter().flat_map(f32::to_le_bytes));
            }
            doc["buffers"][0]["byteLength"] = json!(bin.len());
            doc["bufferViews"][0]["byteLength"] = json!(bin.len());
            doc["materials"] = json!([{}, {}]);
            doc["meshes"][0]["weights"] = json!([0.25]);
            for i in 0usize..2 {
                doc["accessors"].as_array_mut().unwrap().push(json!({
                    "bufferView":0, "byteOffset":100 + i * 36, "componentType":5126,
                    "count":3, "type":"VEC3", "min":[0,0,0], "max":[0,0,1-i]
                }));
                let p = &mut doc["meshes"][0]["primitives"][i];
                p["material"] = json!(i);
                p["targets"] = json!([{"POSITION":4 + i}]);
            }
            doc["meshes"][0]["primitives"][0]["targets"][0]["NORMAL"] = json!(0);
            edit(doc);
        })
    }

    #[test]
    fn glb_default_morph_obeys_node_weights_and_keeps_unchanged_parts_rigid() {
        let _lock = crate::mesh_polish::POLISH_SWITCH_TEST_LOCK.lock().unwrap();
        let base = cook_glb(&morph_fixture(|_| {})).unwrap();
        assert_eq!(base.posed_parts, [0]);
        assert_eq!(base.positions[1], [1., 0., 0.25]);
        assert_eq!(base.parts[0].max[2], 0.25);
        assert_eq!(base.parts[1].max[2], 0.);
        assert_eq!(base.parts.iter().map(|p| p.material).collect::<Vec<_>>(), [0, 1]);
        let posed = cook_glb(&morph_fixture(|doc| {
            doc["nodes"][0]["scale"] = json!([2,1,3]);
            doc["nodes"][0]["weights"] = json!([0.5]);
        })).unwrap();
        assert_eq!(posed.positions[1], [2., 0., 1.5]);
        assert!(unpack_normal(posed.normals[1]).x > 0.);
        let zero = cook_glb(&morph_fixture(|doc| doc["nodes"][0]["weights"] = json!([0]))).unwrap();
        assert!(zero.posed_parts.is_empty());
        assert_eq!(zero.positions[1], [1., 0., 0.]);
        assert!(cook_glb(&morph_fixture(|doc| doc["accessors"][4]["count"] = json!(2))).is_err());
        assert!(cook_glb(&morph_fixture(|doc| doc["nodes"][0]["weights"] = json!([1,1]))).is_err());
    }

    #[test]
    fn glb_default_morph_skips_legacy_bind_cache_and_reopens_exact_batches() {
        use crate::cache::{self, LoadSource};
        let _lock = crate::mesh_polish::POLISH_SWITCH_TEST_LOCK.lock().unwrap();
        let bytes = morph_fixture(|_| {});
        let asset = AssetRef { url: "posed.glb".into(), sha256: sha256_hex(&bytes),
            bytes: bytes.len() as u64, storey: None };
        let root = std::env::temp_dir().join(format!("eo-glb-morph-{}", std::process::id()));
        let dir = root.join("cache");
        std::fs::create_dir_all(root.join("public")).unwrap();
        std::fs::write(asset.path(&root), &bytes).unwrap();
        let counts = peek_counts(&asset.path(&root)).unwrap();
        assert!(counts.default_morph);
        let old = cook_glb(&morph_fixture(|doc| doc["nodes"][0]["weights"] = json!([0]))).unwrap();
        let path = cache::model_path(&dir, &asset.sha256);
        cache::write(&path, &old, &asset.sha256).unwrap();
        let (posed, source) = cache::load_model_with_counts(&root, Some(&dir), &asset, Some(counts)).unwrap();
        assert_eq!(source, LoadSource::Cooked);
        assert_eq!(posed.posed_parts, [0]);
        let (warm, source) = cache::load_model(&root, Some(&dir), &asset).unwrap();
        assert_eq!(source, LoadSource::Cache);
        assert_eq!(warm, posed);
        assert_eq!(cache::read(&path, &asset.sha256).unwrap(), old);
        let mut payload = cache::encode(&posed);
        let n = payload.len();
        payload[n-4..].copy_from_slice(&(posed.parts.len() as u32).to_le_bytes());
        assert!(cache::decode(&payload).is_err());
        std::fs::remove_dir_all(root).unwrap();
    }

    fn map_png() -> Vec<u8> {
        let mut bytes = Vec::new();
        let mut png = png::Encoder::new(&mut bytes, 2, 1);
        png.set_color(png::ColorType::Rgba);
        png.set_depth(png::BitDepth::Eight);
        png.write_header().unwrap().write_image_data(&[128, 16, 200, 96, 255, 255, 90, 128]).unwrap();
        bytes
    }

    fn mapped_triangle(modify: impl FnOnce(&mut Value)) -> Vec<u8> {
        fixture(|doc, bin| {
            let offset = bin.len();
            bin.extend(map_png());
            doc["bufferViews"].as_array_mut().unwrap().push(json!({"buffer":0,"byteOffset":offset,"byteLength":bin.len()-offset}));
            doc["buffers"][0]["byteLength"] = json!(bin.len());
            doc["images"] = json!([{"bufferView":1,"mimeType":"image/png"}]);
            doc["samplers"] = json!([{"wrapS":33071,"wrapT":33648}]);
            doc["textures"] = json!([{"sampler":0,"source":0}]);
            let extensions = json!(["KHR_materials_specular", "KHR_texture_transform"]);
            doc["extensionsUsed"] = extensions.clone();
            doc["extensionsRequired"] = extensions;
            doc["materials"] = json!([{"extensions":{"KHR_materials_specular":{
                "specularTexture":{"index":0},
                "specularColorTexture":{"index":0,"texCoord":1,"extensions":{
                    "KHR_texture_transform":{"texCoord":0, "scale":[2.,0.5], "offset":[0.25,0.5],
                                             "rotation":std::f32::consts::FRAC_PI_2}
                }}
            }}}]);
            let primitives = &mut doc["meshes"][0]["primitives"];
            primitives[0]["attributes"].as_object_mut().unwrap().remove("TEXCOORD_0");
            primitives[1]["material"] = json!(0);
            modify(doc);
        })
    }

    #[test]
    fn advanced_pbr_maps_keep_their_channels_uvs_and_shared_image_through_cache() {
        use crate::material_extensions::MapKind;
        let model = cook_glb(&mapped_triangle(|_| {})).unwrap();
        assert_eq!(&model.uv0[..3], &[[0.; 2]; 3]);
        assert_eq!(&model.uv0[3..], &[[-1., 0.], [2., 0.], [0., 1.]]);
        let encoded = crate::cache::encode(&model);
        let cached = crate::cache::decode(&encoded).unwrap();
        assert_eq!(model, cached);
        assert!(crate::cache::decode(&encoded[..encoded.len()-1]).is_err());
        for m in [model, cached] {
            let maps = &m.materials[0].extension_maps;
            assert_eq!(maps.len(), 2);
            let strength = maps.iter().find(|t| t.kind == MapKind::Specular).unwrap();
            let tint = maps.iter().find(|t| t.kind == MapKind::SpecularColor).unwrap();
            assert!(std::sync::Arc::ptr_eq(&strength.rgba, &tint.rgba));
            assert_eq!(strength.wrap, [1, 2]);
            let sample = strength.sample([-1., 0.5]);
            assert!((sample[0] - 128./255.).abs() < 1e-6);
            assert!((sample[3] - 96./255.).abs() < 1e-6);
            let colour = tint.sample([0., 0.]);
            assert!((colour[0] - 0.21586).abs() < 1e-5);
            assert!((colour[3] - sample[3]).abs() < 1e-6);
            // Rotation maps -V to +U. Filter the two neighbouring samples in linear space.
            assert!((tint.sample([0., -0.5])[0] - (1. + colour[0]) * 0.5).abs() < 1e-5);
        }
    }

    #[test]
    fn advanced_pbr_refuses_unsupported_or_incomplete_extension_inputs() {
        let unsupported = mapped_triangle(|doc| doc["extensionsRequired"] = json!(["UNKNOWN_extension"]));
        assert!(cook_glb(&unsupported).is_err());
        let no_uv = mapped_triangle(|doc| {
            doc["meshes"][0]["primitives"][1]["attributes"].as_object_mut().unwrap().remove("TEXCOORD_0");
        });
        assert!(cook_glb(&no_uv).is_err());
        let external = mapped_triangle(|doc| doc["images"][0] = json!({"uri":"outside.png"}));
        assert!(cook_glb(&external).is_err());
        let missing = mapped_triangle(|doc| {
            doc["materials"][0]["extensions"]["KHR_materials_specular"]["specularTexture"]["index"] = json!(1);
        });
        assert!(cook_glb(&missing).is_err());
    }

    #[test]
    fn advanced_pbr_core_and_scatter_maps_use_both_uv_sets_and_keep_alpha_modes() {
        use crate::material_extensions::MapKind;
        let bytes = mapped_triangle(|doc| {
            doc["accessors"].as_array_mut().unwrap().push(json!({
                "bufferView":0,"byteOffset":36,"componentType":5126,"count":3,"type":"VEC2"
            }));
            doc["meshes"][0]["primitives"][1]["attributes"]["TEXCOORD_1"] = json!(4);
            doc["extensionsRequired"] = json!(["KHR_materials_scatter", "KHR_texture_transform"]);
            doc["extensionsUsed"] = doc["extensionsRequired"].clone();
            doc["materials"][0] = json!({
                "alphaMode":"MASK","alphaCutoff":0.375,
                "pbrMetallicRoughness":{
                    "baseColorTexture":{"index":0,"extensions":{"KHR_texture_transform":{"texCoord":1,"offset":[0.25,0.5]}}},
                    "metallicRoughnessTexture":{"index":0}
                },
                "normalTexture":{"index":0,"scale":0.5},
                "occlusionTexture":{"index":0,"texCoord":1,"strength":0.75},
                "emissiveTexture":{"index":0},
                "extensions":{"KHR_materials_scatter":{
                    "multiscatterColorFactor":[0.5,0.25,0.125],"scatterStrengthFactor":0.3,"scatterAnisotropy":-0.6,
                    "scatterStrengthTexture":{"index":0,"texCoord":1},"multiscatterColorTexture":{"index":0}
                }}
            });
        });
        let cooked = cook_glb(&bytes).unwrap();
        let model = crate::cache::decode(&crate::cache::encode(&cooked)).unwrap();
        assert_eq!(model, cooked);
        assert_eq!(&model.uv1[3..], &[[0., 0.], [1., 0.], [0., 1.]]);
        assert_eq!(&model.uv0[3..], &[[-1., 0.], [2., 0.], [0., 1.]]);
        let material = &model.materials[0];
        let volume = material.extensions.scatter_row().unwrap();
        assert_eq!(volume.a, [0.5, 0.25, 0.125, 0.3]);
        assert_eq!(volume.b, [-0.6, 0., 0., 21.]);
        assert!(model.materials[1].extensions.scatter_row().is_none());
        let maps = &material.extension_maps;
        let find = |kind| maps.iter().find(|m| m.kind == kind).unwrap();
        assert_eq!(maps.len(), 7);
        assert_eq!(find(MapKind::Normal).normal_scale, 0.5);
        assert_eq!(find(MapKind::Occlusion).normal_scale, 0.75);
        assert_eq!(find(MapKind::ScatterStrength).uv_set, 1);
        assert_eq!(find(MapKind::MetallicRoughness).uv_set, 0);
        assert!(find(MapKind::Emissive).kind.is_srgb() && find(MapKind::MultiscatterColor).kind.is_srgb());
        let mut atlas = crate::extension_atlas::Atlas::default();
        for (map, descriptor) in maps.iter().zip(atlas.descriptors(maps)) {
            let base = map.kind == MapKind::BaseColor;
            if base { assert_eq!((map.uv_set, map.offset), (1, [0.25, 0.5])); }
            assert_eq!(descriptor.extra[0], if base { 0.375 } else { 0. });
            assert_eq!(descriptor.c[3], map.uv_set as f32);
        }
        assert_eq!(atlas.images.len(), 2);
    }

    fn image_uri_triangle(image: Value, mode: &str, set: u32) -> Vec<u8> {
        mapped_triangle(|doc| {
            doc["images"][0] = image;
            let attributes = &mut doc["meshes"][0]["primitives"][1]["attributes"];
            attributes.as_object_mut().unwrap().remove("TEXCOORD_0");
            attributes["TEXCOORD_1"] = json!(2);
            doc["materials"][0] = json!({"alphaMode":mode, "pbrMetallicRoughness":{
                "baseColorTexture":{"index":0, "texCoord":set}
            }});
        })
    }

    #[test]
    fn advanced_pbr_data_uri_supports_uv1_without_uv0() {
        let png = map_png();
        let mut data = String::from("data:image/png;base64,");
        const ALPHABET: &[u8] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        for block in png.chunks(3) {
            let bits = block.iter().fold(0u32, |bits, &x| bits * 256 + u32::from(x)) << ((3 - block.len()) * 8);
            for i in 0..4 {
                let index = (bits >> (6 * (3 - i))) & 63;
                data.push(if i <= block.len() { ALPHABET[index as usize] as char } else { '=' });
            }
        }
        let image = json!({"uri":data});
        for (mode, expected) in [("OPAQUE", -2.), ("BLEND", -1.), ("MASK", 0.5)] {
            let bytes = image_uri_triangle(image.clone(), mode, 1);
            let model = cook_glb(&bytes).unwrap();
            assert!(model.uv0.is_empty());
            assert_eq!(&model.uv1[3..], &[[-1., 0.], [2., 0.], [0., 1.]]);
            let map = &model.materials[0].extension_maps[0];
            assert_eq!(map.alpha_cutoff, expected);
            assert_eq!(&map.rgba[..4], &[128, 16, 200, 96]);
        }
        assert!(cook_glb(&image_uri_triangle(image.clone(), "OPAQUE", 0)).is_err());
        assert!(cook_glb(&image_uri_triangle(image, "OPAQUE", 2)).is_err());
        let malformed = image_uri_triangle(json!({"uri":"data:image/png;base64,?!"}), "OPAQUE", 1);
        assert!(cook_glb(&malformed).is_err());
        assert!(cook_glb_extensions_only(&malformed).unwrap().materials[0].extension_maps.is_empty());
    }

    #[test]
    fn advanced_pbr_external_images_recheck_verified_pins_on_cache_hits() {
        use crate::cache::{load_model, LoadSource};
        use std::fs;
        // The mesh switches are part of the cache key on both reads.
        let _lock = crate::mesh_polish::POLISH_SWITCH_TEST_LOCK.lock().unwrap();
        let root = std::env::temp_dir().join(format!("eo-map-test-{}", std::process::id()));
        let directory = root.join("public/models");
        let cache = root.join("cache");
        fs::create_dir_all(directory.join("textures")).unwrap();
        let png = map_png();
        let pin = sha256_hex(&png);
        let external = directory.join("textures/tint colour.png");
        let outside = root.join("public/other.png");
        fs::write(&external, &png).unwrap();
        fs::write(&outside, &png).unwrap();
        let load = |image: Value| {
            let bytes = image_uri_triangle(image, "OPAQUE", 1);
            assert!(cook_glb(&bytes).is_err(), "a byte-only GLB has no authorized external directory");
            let asset = AssetRef {
                url: "models/material.glb".into(), sha256: sha256_hex(&bytes),
                bytes: bytes.len() as u64, storey: None,
            };
            fs::write(asset.path(&root), bytes).unwrap();
            load_model(&root, Some(&cache), &asset)
        };
        let uri = "textures/tint%20colour.png";
        let image = json!({"uri":uri,"extras":{"sha256":pin}});
        let bytes = image_uri_triangle(image.clone(), "OPAQUE", 1);
        let gltf = material_extensions::parse_glb(&bytes).unwrap();
        let mut files = Vec::new();
        let mut reader = MapReader::new(&gltf.document, gltf.blob.as_deref().unwrap()).verified(&directory, &mut files);
        assert_eq!(reader.read(&gltf.materials().next().unwrap()).unwrap().len(), 1);
        assert_eq!(files[0].read(&directory).unwrap(), png);
        let (cold, source) = load(image.clone()).unwrap();
        assert_eq!(source, LoadSource::Cooked);
        let (warm, source) = load(image.clone()).unwrap();
        assert_eq!(source, LoadSource::Cache);
        assert_eq!(cold, warm);
        fs::write(&external, [png.as_slice(), &[0]].concat()).unwrap();
        assert!(load(image.clone()).is_err(), "stale cache accepted changed texture");
        fs::write(&external, &png).unwrap();
        assert!(load(json!({"uri":uri})).is_err());
        assert!(load(json!({"uri":"%2e%2e/other.png","extras":{"sha256":pin}})).is_err());
        #[cfg(unix)]
        {
            fs::remove_file(&external).unwrap();
            std::os::unix::fs::symlink(outside, external).unwrap();
            assert!(load(image).is_err(), "symlink accepted through warm cache");
        }
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn preserves_tiling_uvs_and_missing_normal_fallback() {
        let _lock = crate::mesh_polish::POLISH_SWITCH_TEST_LOCK.lock().unwrap();
        let bytes = fixture(|_, _| {});
        let (model, uv) = cook_glb_with_uv0(&bytes).unwrap();
        assert_eq!(model.indices, [0, 1, 2, 3, 4, 5]);
        assert_eq!(&model.normals[..3], &[pack_normal(Vec3::Z); 3]);
        assert_eq!(&model.normals[3..], &[0; 3]);
        assert_eq!(uv, [[-1., 0.], [2., 0.], [0., 1.]].repeat(2));
        assert_eq!(model, cook_glb(&bytes).unwrap());
    }

    #[test]
    fn glb_node_winding_preserves_normals_and_uv_handedness_per_instance() {
        use glam::Vec2;
        let _lock = crate::mesh_polish::POLISH_SWITCH_TEST_LOCK.lock().unwrap();
        let bytes = fixture(|doc, _| {
            doc["materials"] = json!([{"name":"indexed"}, {"name":"unindexed"}]);
            for i in 0..2 {
                doc["meshes"][0]["primitives"][i]["material"] = json!(i);
            }
            doc["nodes"] = json!([
                {"name":"assembly", "children":[1,2,5]},
                {"mesh":0},
                {"scale":[-2,3,1], "children":[3,4]},
                {"mesh":0, "translation":[-3,0,0]},
                {"mesh":0, "translation":[-6,0,0], "scale":[1,-1,1]},
                {"mesh":0, "matrix":[1,0,0,0, 0,1,0,0, 0,0,-1,0, 18,0,0,1]}
            ]);
        });
        let (model, uv) = cook_glb_with_uv0(&bytes).unwrap();
        assert_eq!(model, cook_glb(&bytes).unwrap());
        assert_eq!(model.parts.len(), 2);
        assert_eq!(uv, [[-1., 0.], [2., 0.], [0., 1.]].repeat(8));
        for (i, part) in model.parts.iter().enumerate() {
            assert_eq!(part.material, i as u32);
            assert_eq!(part.index_count, 12);
            let first = part.first_index as usize;
            let mut seen = [false; 4];
            for face in model.indices[first..first + 12].chunks_exact(3) {
                let [a, b, c] = [face[0], face[1], face[2]].map(|k| k as usize);
                let [p, q, r] = [a, b, c].map(|k| Vec3::from(model.positions[k]));
                let instance = (p.x / 6.) as usize;
                assert_eq!(p.x, 6. * instance as f32);
                assert!(!std::mem::replace(&mut seen[instance], true));
                let normal = if instance == 3 { -Vec3::Z } else { Vec3::Z };
                assert!((q - p).cross(r - p).dot(normal) > 0.);
                for k in [a, b, c] {
                    assert_eq!(model.normals[k], if i == 0 { pack_normal(normal) } else { 0 });
                }
                // The native shader derives tangent handedness from the UV
                // gradients. One reflection changes the sign, two cancel.
                let [s, t, u] = [a, b, c].map(|k| Vec2::from(uv[k]));
                assert_eq!((t - s).perp_dot(u - s) < 0., matches!(instance, 1 | 3));
            }
            assert!(seen.into_iter().all(|v| v));
        }
        let mirror = Mat4::from_scale(Vec3::new(-1., 1., 1.));
        let placements = std::collections::HashMap::from([("assembly".to_owned(), mirror)]);
        let (placed, coords, _) = cook_glb_with_visibility(&bytes, &placements).unwrap();
        assert_eq!(placed.indices, model.indices);
        assert_eq!(placed.normals, model.normals);
        assert_eq!(coords, uv);
        for (p, [x, y, z]) in placed.positions.iter().zip(model.positions) {
            assert_eq!(*p, [-x, y, z]);
        }
    }

    #[test]
    fn glb_node_winding_invalidates_flattened_pre_fix_cache_once() {
        use crate::cache::{self, LoadSource};
        use std::fs;
        let _lock = crate::mesh_polish::POLISH_SWITCH_TEST_LOCK.lock().unwrap();
        let bytes = fixture(|doc, _| doc["nodes"][0]["scale"] = json!([-1, 1, 1]));
        let asset = AssetRef {
            url: "mirror.glb".into(), sha256: sha256_hex(&bytes),
            bytes: bytes.len() as u64, storey: None,
        };
        let root = std::env::temp_dir().join(format!("eo-glb-mirror-{}", std::process::id()));
        let dir = root.join("cache");
        fs::create_dir_all(root.join("public")).unwrap();
        fs::write(asset.path(&root), &bytes).unwrap();
        let path = cache::model_path(&dir, &asset.sha256);
        // A v9 entry can pass both source and payload digest checks while
        // its triangles still face backwards.
        let mut old = cook_glb(&bytes).unwrap();
        old.indices = vec![0, 1, 2, 3, 4, 5];
        cache::write(&path, &old, &asset.sha256).unwrap();
        let mut stale = fs::read(&path).unwrap();
        stale[4..8].copy_from_slice(&9u32.to_le_bytes());
        fs::write(&path, stale).unwrap();
        let (current, source) = cache::load_model(&root, Some(&dir), &asset).unwrap();
        assert_eq!(source, LoadSource::Cooked);
        assert_eq!(current.indices, [0, 2, 1, 3, 5, 4]);
        let (warm, source) = cache::load_model(&root, Some(&dir), &asset).unwrap();
        assert_eq!(source, LoadSource::Cache);
        assert_eq!(warm, current);
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn rejects_cross_primitive_indices_and_partial_triangles() {
        let cross = fixture(|_, b| b[98] = 3);
        assert!(cook_glb(&cross).is_err());
        let short = fixture(|doc, _| doc["accessors"][3]["count"] = json!(2));
        assert!(cook_glb(&short).is_err());
        let unreadable = fixture(|doc, _| doc["accessors"][3]["byteOffset"] = json!(100));
        assert!(cook_glb(&unreadable).is_err());
    }

    #[test]
    fn rejects_malformed_or_nonfinite_attributes() {
        let _lock = crate::mesh_polish::POLISH_SWITCH_TEST_LOCK.lock().unwrap();
        for attr in [1, 2] {
            let bytes = fixture(|doc, _| doc["accessors"][attr]["count"] = json!(2));
            assert!(cook_glb_with_uv0(&bytes).is_err());
        }
        for offset in [0, 36, 72] {
            let bytes = fixture(|_, b| b[offset..offset + 4].copy_from_slice(&f32::NAN.to_le_bytes()));
            assert!(cook_glb_with_uv0(&bytes).is_err());
        }
        let unreadable = fixture(|doc, _| doc["accessors"][1]["byteOffset"] = json!(100));
        assert!(cook_glb(&unreadable).is_err());
    }

    #[test]
    fn compute_area_weighted_normals_keeps_large_faces_flat_and_preserves_hard_creases() {
        let positions = vec![
            [0.0, 0.0, 0.0],
            [2.0, 0.0, 0.0],
            [2.0, 0.0, 2.0],
            [0.0, 0.0, 2.0],
            [0.0, -0.01, -0.02],
            [2.0, -0.01, -0.02],
            [0.0, -1.0, 0.0],
            [0.0, -1.0, 2.0],
        ];
        let indices = vec![
            0, 2, 1, 0, 3, 2, // large +Y face (area = 4.0)
            0, 1, 5, 0, 5, 4, // tiny 26.6 deg bevel strip (dot with +Y = 0.894 >= 0.615)
            0, 6, 7, 0, 7, 3, // hard -X wall (dot with +Y = 0.0 < 0.615)
        ];
        let existing = vec![0u32; positions.len()];
        let wn = compute_area_weighted_normals(&positions, &indices, &existing, 0.615);
        let n0 = unpack_normal(wn[0]);
        assert!(n0.y > 0.99, "large face must dominate shared bevel vertex, got {n0:?}");
        let n6 = unpack_normal(wn[6]);
        assert!(n6.x < -0.95 && n6.y.abs() < 0.05, "hard 90-deg crease must stay crisp, got {n6:?}");
    }

    struct PolishSwitchReset<'a> {
        _guard: std::sync::MutexGuard<'a, ()>,
    }

    impl<'a> PolishSwitchReset<'a> {
        fn lock() -> Self {
            let guard = crate::mesh_polish::POLISH_SWITCH_TEST_LOCK.lock().unwrap();
            crate::mesh_polish::set_subdivide_curved(false);
            crate::mesh_polish::set_auto_uv(false);
            crate::mesh_polish::set_bake_curvature(false);
            Self { _guard: guard }
        }
    }

    impl Drop for PolishSwitchReset<'_> {
        fn drop(&mut self) {
            crate::mesh_polish::set_subdivide_curved(false);
            crate::mesh_polish::set_auto_uv(false);
            crate::mesh_polish::set_bake_curvature(false);
        }
    }

    fn build_glb(positions: &[[f32; 3]], normals: &[[f32; 3]], uvs: Option<&[[f32; 2]]>, indices: &[u32]) -> Vec<u8> {
        let mut bin = Vec::new();
        let pos_off = bin.len();
        for p in positions {
            for f in p {
                bin.extend(f.to_le_bytes());
            }
        }
        let nrm_off = bin.len();
        for n in normals {
            for f in n {
                bin.extend(f.to_le_bytes());
            }
        }
        let uv_off = bin.len();
        if let Some(uvs) = uvs {
            for uv in uvs {
                for f in uv {
                    bin.extend(f.to_le_bytes());
                }
            }
        }
        let idx_off = bin.len();
        for &i in indices {
            bin.extend(i.to_le_bytes());
        }
        while bin.len() % 4 != 0 {
            bin.push(0);
        }

        let (mut mn, mut mx) = ([f32::MAX; 3], [f32::MIN; 3]);
        for p in positions {
            for k in 0..3 {
                mn[k] = mn[k].min(p[k]);
                mx[k] = mx[k].max(p[k]);
            }
        }
        let mut accessors = vec![
            json!({"bufferView":0,"byteOffset":pos_off,"componentType":5126,"count":positions.len(),"type":"VEC3","min":mn,"max":mx}),
            json!({"bufferView":0,"byteOffset":nrm_off,"componentType":5126,"count":normals.len(),"type":"VEC3"}),
        ];
        let mut attrs = json!({"POSITION": 0, "NORMAL": 1});
        if let Some(uvs) = uvs {
            let uv_acc = accessors.len();
            accessors.push(json!({"bufferView":0,"byteOffset":uv_off,"componentType":5126,"count":uvs.len(),"type":"VEC2"}));
            attrs["TEXCOORD_0"] = json!(uv_acc);
        }
        let idx_acc = accessors.len();
        accessors.push(json!({"bufferView":0,"byteOffset":idx_off,"componentType":5125,"count":indices.len(),"type":"SCALAR"}));

        let doc = json!({
            "asset": {"version": "2.0"},
            "scenes": [{"nodes": [0]}],
            "nodes": [{"mesh": 0}],
            "buffers": [{"byteLength": bin.len()}],
            "bufferViews": [{"buffer": 0, "byteLength": bin.len()}],
            "accessors": accessors,
            "meshes": [{"primitives": [{"attributes": attrs, "indices": idx_acc}]}]
        });
        gltf::binary::Glb {
            header: gltf::binary::Header { magic: *b"glTF", version: 2, length: 0 },
            json: serde_json::to_vec(&doc).unwrap().into(),
            bin: Some(bin.into()),
        }.to_vec().unwrap()
    }

    fn make_cube_and_cylinder_glbs() -> (Vec<u8>, Vec<u8>) {
        // Hard-split 90-deg unit cube with all-zero UVs.
        let faces: [([[f32; 3]; 4], [f32; 3]); 6] = [
            ([[1., 0., 1.], [1., 0., 0.], [1., 1., 0.], [1., 1., 1.]], [1., 0., 0.]),
            ([[0., 0., 0.], [0., 0., 1.], [0., 1., 1.], [0., 1., 0.]], [-1., 0., 0.]),
            ([[0., 1., 1.], [1., 1., 1.], [1., 1., 0.], [0., 1., 0.]], [0., 1., 0.]),
            ([[0., 0., 0.], [1., 0., 0.], [1., 0., 1.], [0., 0., 1.]], [0., -1., 0.]),
            ([[0., 0., 1.], [1., 0., 1.], [1., 1., 1.], [0., 1., 1.]], [0., 0., 1.]),
            ([[1., 0., 0.], [0., 0., 0.], [0., 1., 0.], [1., 1., 0.]], [0., 0., -1.]),
        ];
        let mut cpos = Vec::new();
        let mut cnrm = Vec::new();
        let mut cidx = Vec::new();
        for (quad, n) in faces {
            let base = cpos.len() as u32;
            for p in quad {
                cpos.push(p);
                cnrm.push(n);
            }
            cidx.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
        }
        let cuvs = vec![[0.0, 0.0]; cpos.len()];
        let cube_glb = build_glb(&cpos, &cnrm, Some(&cuvs), &cidx);

        // 8-sided cylinder side wall with smooth radial normals and all-zero UVs.
        let segs = 8usize;
        let mut ypos = Vec::new();
        let mut ynrm = Vec::new();
        let mut yidx = Vec::new();
        for i in 0..segs {
            let a = (i as f32 / segs as f32) * std::f32::consts::TAU;
            let (ca, sa) = (a.cos(), a.sin());
            ypos.push([ca, 0.0, sa]);
            ynrm.push([ca, 0.0, sa]);
            ypos.push([ca, 2.0, sa]);
            ynrm.push([ca, 0.0, sa]);
        }
        for i in 0..segs {
            let j = (i + 1) % segs;
            let b0 = (i * 2) as u32;
            let t0 = b0 + 1;
            let b1 = (j * 2) as u32;
            let t1 = b1 + 1;
            yidx.extend_from_slice(&[b0, t0, t1, b0, t1, b1]);
        }
        let yuvs = vec![[0.0, 0.0]; ypos.len()];
        let cyl_glb = build_glb(&ypos, &ynrm, Some(&yuvs), &yidx);

        (cube_glb, cyl_glb)
    }

    #[test]
    fn pack_normal_with_curv_preserves_xyz_and_roundtrips_signed_curvature() {
        let n = [0.0, 1.0, 0.0];
        assert_eq!(pack_normal_with_curv(n, 0), pack_normal(Vec3::from(n)));
        for c in [-127i8, -64, -1, 0, 1, 64, 127] {
            let p = pack_normal_with_curv([0.3, 0.6, -0.74], c);
            assert_eq!(unpack_normal_curv(p), c);
            assert_eq!(p & 0x00ff_ffff, pack_normal(Vec3::new(0.3, 0.6, -0.74)));
        }
        assert_eq!(unpack_normal_curv(pack_normal_with_curv(n, i8::MIN)), -127);
    }

    #[test]
    fn mapped_vertex_colors_lock_the_authored_topology_under_bevel() {
        let _reset = PolishSwitchReset::lock();
        let (_, cylinder) = make_cube_and_cylinder_glbs();
        let mut glb = gltf::binary::Glb::from_slice(&cylinder).unwrap();
        let mut doc: Value = serde_json::from_slice(&glb.json).unwrap();
        let bin = glb.bin.as_mut().unwrap().to_mut();
        let n = doc["accessors"][0]["count"].as_u64().unwrap() as usize;
        let colors: Vec<_> = (0..n).map(|i| [i as f32 / n as f32, 0.25, 0.5]).collect();
        let offset = bin.len();
        bin.extend(colors.iter().flatten().flat_map(|x| x.to_le_bytes()));
        let attr = doc["accessors"].as_array().unwrap().len();
        doc["accessors"].as_array_mut().unwrap().push(json!({
            "bufferView":0,"byteOffset":offset,"componentType":5126,"count":n,"type":"VEC3"
        }));
        doc["meshes"][0]["primitives"][0]["attributes"]["COLOR_0"] = json!(attr);
        doc["meshes"][0]["primitives"][0]["material"] = json!(0);
        let texture = map_png();
        doc["bufferViews"][0]["byteLength"] = json!(bin.len());
        doc["bufferViews"].as_array_mut().unwrap().push(json!({
            "buffer":0,"byteOffset":bin.len(),"byteLength":texture.len()
        }));
        bin.extend(texture);
        doc["buffers"][0]["byteLength"] = json!(bin.len());
        doc["images"] = json!([{"bufferView":1,"mimeType":"image/png"}]);
        doc["textures"] = json!([{"source":0}]);
        doc["materials"] = json!([{"pbrMetallicRoughness":{"baseColorTexture":{"index":0}}}]);
        glb.json = serde_json::to_vec(&doc).unwrap().into();
        let bytes = glb.to_vec().unwrap();
        let authored = cook_glb(&bytes).unwrap();
        crate::mesh_polish::set_subdivide_curved(true);
        let ordinary = cook_glb(&bytes).unwrap();
        assert!(ordinary.indices.len() > authored.indices.len());
        let (rigged, actual) = cook_glb_with_colors_and_maps(&bytes).unwrap();
        assert_eq!(actual, colors);
        assert_eq!(rigged.positions, authored.positions);
        assert_eq!(rigged.indices, authored.indices);
        assert_eq!(rigged.uv0.len(), n);
        assert_eq!(rigged.uv0, authored.uv0);
        assert_eq!(rigged.parts[0].index_count as usize, authored.indices.len());
        let maps = &rigged.materials[0].extension_maps;
        assert_eq!(maps.len(), 1);
        assert_eq!(&maps[0].rgba[..4], &[128, 16, 200, 96]);
        assert!(cook_glb_with_colors_and_maps(&cylinder).is_err());
    }

    #[test]
    fn default_cook_glb_with_polish_off_is_identical_and_zero_w() {
        let _reset = PolishSwitchReset::lock();
        assert!(!crate::mesh_polish::subdivide_curved_enabled());
        assert!(!crate::mesh_polish::auto_uv_enabled());
        assert!(!crate::mesh_polish::bake_curvature_enabled());

        let (cube_glb, cyl_glb) = make_cube_and_cylinder_glbs();
        let (cube1, cuv1) = cook_glb_with_uv0(&cube_glb).unwrap();
        let cube2 = cook_glb(&cube_glb).unwrap();
        assert_eq!(cube1, cube2);
        assert!(cube1.normals.iter().all(|&n| unpack_normal_curv(n) == 0));
        assert!(cuv1.iter().all(|&uv| uv == [0.0, 0.0]));

        let cyl1 = cook_glb(&cyl_glb).unwrap();
        let cyl2 = cook_glb(&cyl_glb).unwrap();
        assert_eq!(cyl1, cyl2);
        assert_eq!(cyl1.indices.len(), 16 * 3);
        assert!(cyl1.normals.iter().all(|&n| unpack_normal_curv(n) == 0));

        let p = crate::cache::model_path(Path::new("/tmp/c"), "abcdef");
        assert!(p.ends_with("models/abcdef.eomc"), "unexpected baseline cache path: {}", p.display());
    }

    #[test]
    fn cook_glb_opt_in_polish_hooks_and_cache_keys_work_cleanly() {
        let _reset = PolishSwitchReset::lock();
        let (cube_glb, cyl_glb) = make_cube_and_cylinder_glbs();
        let cube_base = cook_glb(&cube_glb).unwrap();
        let cyl_base = cook_glb(&cyl_glb).unwrap();

        // 1. Auto-UV repairs all zero UVs into finite, non-collapsed metric UVs.
        crate::mesh_polish::set_auto_uv(true);
        let (cube_uv_model, cube_uvs) = cook_glb_with_uv0(&cube_glb).unwrap();
        assert_eq!(cube_uv_model, cube_base, "auto_uv must not alter CookedModel geometry");
        for tri in cube_uv_model.indices.chunks_exact(3) {
            let a = cube_uvs[tri[0] as usize];
            let b = cube_uvs[tri[1] as usize];
            let c = cube_uvs[tri[2] as usize];
            let area = 0.5 * ((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])).abs();
            assert!(area > 0.4, "expected metric 0.5 UV area on cube triangle, got {area}");
        }
        let p_uv = crate::cache::model_path(Path::new("/tmp/c"), "abcdef");
        assert!(p_uv.ends_with("models/abcdef-uv.eomc"), "got {}", p_uv.display());
        crate::mesh_polish::set_auto_uv(false);

        // 2. Curvature bake populates signed curvature in normal[3] without altering xyz.
        crate::mesh_polish::set_bake_curvature(true);
        let cube_curv = cook_glb(&cube_glb).unwrap();
        assert_eq!(cube_curv.positions, cube_base.positions);
        assert_eq!(cube_curv.indices, cube_base.indices);
        for (&p_new, &p_old) in cube_curv.normals.iter().zip(&cube_base.normals) {
            assert_eq!(p_new & 0x00ff_ffff, p_old & 0x00ff_ffff, "xyz normal must stay bit-identical");
            assert!(unpack_normal_curv(p_new) > 20, "convex cube corner expected > +20, got {}", unpack_normal_curv(p_new));
        }
        let p_cv = crate::cache::model_path(Path::new("/tmp/c"), "abcdef");
        assert!(p_cv.ends_with("models/abcdef-cv.eomc"), "got {}", p_cv.display());
        crate::mesh_polish::set_bake_curvature(false);

        // 3. Curved subdivision rounds the 8-sided cylinder GLB while leaving cube bit-identical.
        crate::mesh_polish::set_subdivide_curved(true);
        let cube_sub = cook_glb(&cube_glb).unwrap();
        assert_eq!(cube_sub, cube_base, "90-deg cube GLB must stay bit-identical under curved subdivision");
        let cyl_sub = cook_glb(&cyl_glb).unwrap();
        assert_eq!(cyl_sub.indices.len(), cyl_base.indices.len() * 4);
        assert_eq!(cyl_sub.parts[0].index_count as usize, cyl_sub.indices.len());
        let p_sc = crate::cache::model_path(Path::new("/tmp/c"), "abcdef");
        assert!(p_sc.ends_with("models/abcdef-sc.eomc"), "got {}", p_sc.display());

        // Also test polish_cooked_model_subdivide directly on a baseline model.
        let mut manual = cyl_base.clone();
        let subdivided = polish_cooked_model_subdivide(&mut manual, crate::mesh_polish::DEFAULT_CREASE_COS);
        assert_eq!(subdivided, 16);
        assert_eq!(manual, cyl_sub);

        // 4. All three polish flags together produce distinct cache suffix & consistent cook_glb/uv0.
        crate::mesh_polish::set_auto_uv(true);
        crate::mesh_polish::set_bake_curvature(true);
        let p_all = crate::cache::model_path(Path::new("/tmp/c"), "abcdef");
        assert!(p_all.ends_with("models/abcdef-sc-uv-cv.eomc"), "got {}", p_all.display());
        let (cyl_all_uv_model, cyl_all_uvs) = cook_glb_with_uv0(&cyl_glb).unwrap();
        let cyl_all_model = cook_glb(&cyl_glb).unwrap();
        assert_eq!(cyl_all_uv_model, cyl_all_model);
        assert_eq!(cyl_all_uvs.len(), cyl_all_uv_model.positions.len());
        assert!(cyl_all_model.normals.iter().all(|&n| unpack_normal_curv(n) > 0));

        // 5. Primitive completely omitting TEXCOORD_0: fails when auto_uv is OFF, succeeds with metric UVs when ON.
        let no_uv_glb = build_glb(
            &[[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 3.0, 0.0]],
            &[[0.0, 0.0, 1.0]; 3],
            None,
            &[0, 1, 2],
        );
        crate::mesh_polish::set_subdivide_curved(false);
        crate::mesh_polish::set_bake_curvature(false);
        crate::mesh_polish::set_auto_uv(false);
        assert!(cook_glb_with_uv0(&no_uv_glb).is_err());
        crate::mesh_polish::set_auto_uv(true);
        let (_, auto_uvs) = cook_glb_with_uv0(&no_uv_glb).unwrap();
        assert_eq!(auto_uvs, vec![[0.0, 0.0], [2.0, 0.0], [0.0, 3.0]]);
    }
}

#[cfg(test)]
mod advanced_pbr {
    use super::*;

    #[test]
    fn material_factors_survive_the_model_cache() {
        let gltf = gltf::Gltf::from_slice(br#"{"asset":{"version":"2.0"},"materials":[{},{"extensions":{
            "KHR_materials_specular":{"specularColorFactor":[1.7,0.8,0.6],"specularFactor":0.7},
            "KHR_materials_clearcoat":{"clearcoatFactor":1,"clearcoatRoughnessFactor":0.08},
            "KHR_materials_ior":{"ior":1.52},
            "KHR_materials_anisotropy":{"anisotropyStrength":0.8,"anisotropyRotation":-1.57},
            "KHR_materials_sheen":{"sheenColorFactor":[1,0,0],"sheenRoughnessFactor":0.4},
            "KHR_materials_iridescence":{"iridescenceFactor":0.4},
            "KHR_materials_volume":{"thicknessFactor":0.01,"attenuationColor":[0.5,0.6,0.7],"attenuationDistance":0.1},
            "KHR_materials_transmission":{"transmissionFactor":0.95},
            "KHR_materials_dispersion":{"dispersion":0.1},
            "KHR_materials_diffuse_transmission":{"diffuseTransmissionFactor":0.2}
        }}]}"#).unwrap();
        let model = CookedModel { materials: materials_of(&gltf.document), ..Default::default() };
        let cached = crate::cache::decode(&crate::cache::encode(&model)).unwrap();
        assert_eq!(cached, model);
        assert_eq!(cached.materials[0].extensions, Default::default());
        let p = cached.materials[1].extensions;
        assert_eq!(p.specular, [1.7, 0.8, 0.6, 0.7]);
        assert_eq!(p.finish, [1., 0.08, 0.8, -1.57]);
        assert_eq!(p.sheen, [1., 0., 0., 0.4]);
        assert_eq!(p.optics, [1.52, 0.95, 0.01, 0.1]);
        assert_eq!(p.attenuation, [0.5, 0.6, 0.7, 0.1]);
        assert_eq!(p.film, [0.4, 1.3, 100., 400.]);
        assert_eq!(p.diffuse, [1., 1., 1., 0.2]);
    }
}
