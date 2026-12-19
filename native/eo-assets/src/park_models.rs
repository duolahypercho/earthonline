//! Optional CC0 1.0 Poly Haven 2K scanned botanical & park micro-clutter models
//! (`external/park-models/`, manifest `native/assets/park-models-manifest.json`),
//! plus a shared textured glTF/GLB loader used by both `public/assets/park-heroes/`
//! (embedded-texture `.glb` files) and `external/park-models/` (external `.gltf` +
//! `.bin` + 2K baseline JPEG/PNG textures).
//!
//! * **Provenance**: `native/assets/park-models-manifest.json` (written by
//!   `native/tools/fetch-park-models.mjs`) pins every file by Poly Haven URL,
//!   exact byte length, and SHA-256, along with measured Y-up dimensions,
//!   bottom-center pivot offsets, triangle counts, and per-node breakdowns.
//! * **Discovery**: `<repo>/external/park-models` (git-ignored, filled by
//!   `python3 scripts/setup-assets.py --only park-models`) unless
//!   `EO_PARK_MODELS_ROOT` names another folder (honouring `--no-external`).
//!   Missing downloads report cleanly via [`available`] / [`asset_available`] so
//!   the renderer falls back gracefully to procedural geometry.
//! * **Shared GLB/glTF cooking**: [`load_glb_bytes`], [`load_glb_verified`],
//!   [`load_park_model`], [`load_park_model_recommended`], [`load_park_model_node`],
//!   and [`load_park_model_filtered`] all return [`ParkAssetMesh`] with flattened
//!   world-space positions/normals/UV0, per-material sub-mesh parts, material
//!   [`AlphaMode`] / `alpha_cutoff` / `double_sided`, and decoded RGBA8 albedo,
//!   tangent-space OpenGL (+Y) normal, and ORM (`[R=AO, G=roughness, B=metalness]`)
//!   textures.

use anyhow::{Context, Result, anyhow, bail};
use glam::{Mat3, Mat4, Vec3};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use crate::glb::{AlphaMode, sha256_hex};

/// The repository's tracked provenance manifest for Poly Haven park models.
pub const MANIFEST_JSON: &str = include_str!("../../assets/park-models-manifest.json");

/// External asset set descriptor (`EO_PARK_MODELS_ROOT` / `<repo>/external/park-models`).
pub const EXTERNAL_SET: eo_data::external::Set = eo_data::external::Set {
    env: "EO_PARK_MODELS_ROOT",
    dir: "park-models",
};

#[derive(Clone, Debug)]
pub struct ParkModelFile {
    pub role: String,
    pub material: Option<String>,
    pub path: String,
    pub resolution: String,
    pub url: String,
    pub bytes: u64,
    pub sha256: String,
}

#[derive(Clone, Debug)]
pub struct ParkModelNode {
    pub name: String,
    pub triangles: u64,
    pub vertices: u64,
    pub dimensions_m: [f32; 3],
    pub bounds_min_m: [f32; 3],
    pub bounds_max_m: [f32; 3],
    pub pivot_offset_m: [f32; 3],
    pub materials: Vec<String>,
}

#[derive(Clone, Debug)]
pub struct ParkModelAsset {
    pub source: String,
    pub id: String,
    pub slot: String,
    pub name: String,
    pub category: String,
    pub use_: String,
    pub page: String,
    pub authors: Vec<String>,
    pub licence: String,
    pub url: String,
    pub path: String,
    pub bytes: u64,
    pub sha256: String,
    pub triangles: u64,
    pub vertices: u64,
    pub dimensions_m: [f32; 3],
    pub bounds_min_m: [f32; 3],
    pub bounds_max_m: [f32; 3],
    pub pivot_offset_m: [f32; 3],
    pub multi_node: bool,
    pub recommended_nodes: Vec<String>,
    pub nodes: Vec<ParkModelNode>,
    pub files: Vec<ParkModelFile>,
}

impl ParkModelAsset {
    /// Primary `.gltf` manifest entry.
    pub fn gltf_file(&self) -> Option<&ParkModelFile> {
        self.files.iter().find(|f| f.role == "gltf")
    }

    /// Separate 2K PNG alpha mask file for a named material, if pinned.
    pub fn alpha_file_for(&self, material_name: &str) -> Option<&ParkModelFile> {
        self.files
            .iter()
            .find(|f| f.role == "alpha" && f.material.as_deref() == Some(material_name))
    }

    /// Look up a pinned file by its relative URI inside the asset's directory
    /// (e.g. `textures/fern_02_diff_2k.jpg` or `fern_02.bin`).
    pub fn file_by_uri(&self, uri: &str) -> Option<&ParkModelFile> {
        let norm = uri.trim_start_matches("./");
        let want = format!("{}/{norm}", self.id);
        self.files.iter().find(|f| f.path == want)
    }

    /// Look up a measured node report by exact glTF node name.
    pub fn node(&self, name: &str) -> Option<&ParkModelNode> {
        self.nodes.iter().find(|n| n.name == name)
    }
}

pub struct ParkModelManifest {
    pub assets: Vec<ParkModelAsset>,
    pub downloaded_bytes: u64,
}

fn parse_vec3(v: &serde_json::Value) -> [f32; 3] {
    let a = v.as_array();
    let at = |i: usize| a.and_then(|x| x.get(i)).and_then(|n| n.as_f64()).unwrap_or(0.0) as f32;
    [at(0), at(1), at(2)]
}

impl ParkModelManifest {
    pub fn get() -> &'static ParkModelManifest {
        static M: OnceLock<ParkModelManifest> = OnceLock::new();
        M.get_or_init(|| Self::parse(MANIFEST_JSON).expect("native/assets/park-models-manifest.json"))
    }

    pub fn parse(text: &str) -> Result<Self> {
        let v: serde_json::Value = serde_json::from_str(text)?;
        let s = |x: &serde_json::Value| x.as_str().unwrap_or_default().to_string();
        let mut assets = Vec::new();
        for a in v["assets"].as_array().ok_or_else(|| anyhow!("park-models manifest: no assets"))? {
            let files = a["files"]
                .as_array()
                .ok_or_else(|| anyhow!("park-models manifest: asset without files"))?
                .iter()
                .map(|f| ParkModelFile {
                    role: s(&f["role"]),
                    material: f["material"].as_str().map(|m| m.to_string()),
                    path: s(&f["path"]),
                    resolution: s(&f["resolution"]),
                    url: s(&f["url"]),
                    bytes: f["bytes"].as_u64().unwrap_or(0),
                    sha256: s(&f["sha256"]),
                })
                .collect();
            let nodes = a["nodes"]
                .as_array()
                .map(|arr| {
                    arr.iter()
                        .map(|n| ParkModelNode {
                            name: s(&n["name"]),
                            triangles: n["triangles"].as_u64().unwrap_or(0),
                            vertices: n["vertices"].as_u64().unwrap_or(0),
                            dimensions_m: parse_vec3(&n["dimensions_m"]),
                            bounds_min_m: parse_vec3(&n["bounds_min_m"]),
                            bounds_max_m: parse_vec3(&n["bounds_max_m"]),
                            pivot_offset_m: parse_vec3(&n["pivot_offset_m"]),
                            materials: n["materials"]
                                .as_array()
                                .map(|m| m.iter().map(s).collect())
                                .unwrap_or_default(),
                        })
                        .collect()
                })
                .unwrap_or_default();
            let recommended_nodes = a["recommended_nodes"]
                .as_array()
                .map(|arr| arr.iter().map(s).collect())
                .unwrap_or_default();
            assets.push(ParkModelAsset {
                source: s(&a["source"]),
                id: s(&a["id"]),
                slot: s(&a["slot"]),
                name: s(&a["name"]),
                category: s(&a["category"]),
                use_: s(&a["use"]),
                page: s(&a["page"]),
                authors: a["authors"].as_array().map(|x| x.iter().map(s).collect()).unwrap_or_default(),
                licence: s(&a["licence"]),
                url: s(&a["url"]),
                path: s(&a["path"]),
                bytes: a["bytes"].as_u64().unwrap_or(0),
                sha256: s(&a["sha256"]),
                triangles: a["triangles"].as_u64().unwrap_or(0),
                vertices: a["vertices"].as_u64().unwrap_or(0),
                dimensions_m: parse_vec3(&a["dimensions_m"]),
                bounds_min_m: parse_vec3(&a["bounds_min_m"]),
                bounds_max_m: parse_vec3(&a["bounds_max_m"]),
                pivot_offset_m: parse_vec3(&a["pivot_offset_m"]),
                multi_node: a["multi_node"].as_bool().unwrap_or(false),
                recommended_nodes,
                nodes,
                files,
            });
        }
        Ok(Self {
            assets,
            downloaded_bytes: v["downloadedBytes"].as_u64().unwrap_or(0),
        })
    }

    /// Look up an asset by Poly Haven `id` OR semantic `slot`.
    pub fn asset(&self, id_or_slot: &str) -> Option<&ParkModelAsset> {
        self.assets.iter().find(|a| a.id == id_or_slot || a.slot == id_or_slot)
    }

    /// Look up an asset strictly by semantic `slot`.
    pub fn by_slot(&self, slot: &str) -> Option<&ParkModelAsset> {
        self.assets.iter().find(|a| a.slot == slot)
    }
}

/// The park models folder this run: `EO_PARK_MODELS_ROOT` when set and non-empty,
/// else `<repo>/external/park-models`; `None` if neither is known (or `--no-external`).
pub fn root() -> Option<PathBuf> {
    EXTERNAL_SET.root()
}

/// Check that every file of every manifest asset is present under `root` with
/// its exact manifest byte length (fast startup gate, mirroring `cc0::available`).
pub fn available(root: &Path) -> Result<()> {
    if !root.is_dir() {
        bail!("{} does not exist", root.display());
    }
    let man = ParkModelManifest::get();
    for a in &man.assets {
        check_asset_sizes(root, a)?;
    }
    Ok(())
}

/// Check whether a single manifest asset (by `id` or `slot`) is present on disk
/// with exact manifest byte sizes, enabling per-slot graceful fallback.
pub fn asset_available(root: &Path, id_or_slot: &str) -> bool {
    let Some(a) = ParkModelManifest::get().asset(id_or_slot) else {
        return false;
    };
    check_asset_sizes(root, a).is_ok()
}

fn check_asset_sizes(root: &Path, a: &ParkModelAsset) -> Result<()> {
    for f in &a.files {
        let p = root.join(&f.path);
        let meta = std::fs::metadata(&p).with_context(|| format!("missing {}", p.display()))?;
        if meta.len() != f.bytes {
            bail!("{}: size {} (manifest says {})", p.display(), meta.len(), f.bytes);
        }
    }
    Ok(())
}

fn read_verified_file(path: &Path, expected_bytes: u64, expected_sha256: &str) -> Result<Vec<u8>> {
    let bytes = std::fs::read(path).with_context(|| format!("reading {}", path.display()))?;
    if expected_bytes != 0 && bytes.len() as u64 != expected_bytes {
        bail!(
            "{}: byte length mismatch ({} on disk, {} in manifest); refused",
            path.display(),
            bytes.len(),
            expected_bytes
        );
    }
    let got = sha256_hex(&bytes);
    if !got.eq_ignore_ascii_case(expected_sha256) {
        bail!(
            "{}: SHA-256 mismatch ({got} on disk, {expected_sha256} in manifest); refused",
            path.display()
        );
    }
    Ok(bytes)
}

// ---------------------------------------------------------------- decoded images

/// Decoded RGBA8 image (`width * height * 4` bytes, top-left origin).
#[derive(Clone, Debug)]
pub struct DecodedImage {
    pub width: u32,
    pub height: u32,
    pub rgba: Vec<u8>,
}

impl DecodedImage {
    /// Box-filtered downsample/resample to `target x target` RGBA8 (matches `props_lib.rs`).
    pub fn resize_rgba(&self, target: u32) -> DecodedImage {
        if self.width == target && self.height == target {
            return self.clone();
        }
        let (w, h) = (self.width as usize, self.height as usize);
        let r = target as usize;
        let mut out = vec![0u8; r * r * 4];
        let (sx, sy) = (w as f32 / r as f32, h as f32 / r as f32);
        for y in 0..r {
            let y0 = (y as f32 * sy) as usize;
            let y1 = (((y + 1) as f32 * sy) as usize).max(y0 + 1).min(h);
            for x in 0..r {
                let x0 = (x as f32 * sx) as usize;
                let x1 = (((x + 1) as f32 * sx) as usize).max(x0 + 1).min(w);
                let mut acc = [0u32; 4];
                let mut n = 0u32;
                for yy in y0..y1 {
                    for xx in x0..x1 {
                        let o = (yy * w + xx) * 4;
                        for c in 0..4 {
                            acc[c] += self.rgba[o + c] as u32;
                        }
                        n += 1;
                    }
                }
                let o = (y * r + x) * 4;
                let n = n.max(1);
                for c in 0..4 {
                    out[o + c] = (acc[c] / n) as u8;
                }
            }
        }
        DecodedImage { width: target, height: target, rgba: out }
    }

    /// Vector-averaging downsample for tangent-space normal maps (renormalised per texel).
    pub fn resize_normal(&self, target: u32) -> DecodedImage {
        if self.width == target && self.height == target {
            return self.clone();
        }
        let (w, h) = (self.width as usize, self.height as usize);
        let r = target as usize;
        let mut out = vec![0u8; r * r * 4];
        let (sx, sy) = (w as f32 / r as f32, h as f32 / r as f32);
        for y in 0..r {
            let y0 = (y as f32 * sy) as usize;
            let y1 = (((y + 1) as f32 * sy) as usize).max(y0 + 1).min(h);
            for x in 0..r {
                let x0 = (x as f32 * sx) as usize;
                let x1 = (((x + 1) as f32 * sx) as usize).max(x0 + 1).min(w);
                let mut acc = Vec3::ZERO;
                for yy in y0..y1 {
                    for xx in x0..x1 {
                        let o = (yy * w + xx) * 4;
                        acc.x += self.rgba[o] as f32 / 127.5 - 1.0;
                        acc.y += self.rgba[o + 1] as f32 / 127.5 - 1.0;
                        acc.z += self.rgba[o + 2] as f32 / 127.5 - 1.0;
                    }
                }
                let n = acc.normalize_or(Vec3::Z);
                let o = (y * r + x) * 4;
                out[o] = ((n.x * 0.5 + 0.5) * 255.0).round().clamp(0.0, 255.0) as u8;
                out[o + 1] = ((n.y * 0.5 + 0.5) * 255.0).round().clamp(0.0, 255.0) as u8;
                out[o + 2] = ((n.z * 0.5 + 0.5) * 255.0).round().clamp(0.0, 255.0) as u8;
                out[o + 3] = 255;
            }
        }
        DecodedImage { width: target, height: target, rgba: out }
    }

    /// Dilate opaque RGB colour into transparent texels (`alpha < 128`) so
    /// downsampling and mipmaps on alpha-masked foliage never bleed dark fringes.
    pub fn dilate_alpha_rgb(&mut self, passes: usize) {
        let (w, h) = (self.width as usize, self.height as usize);
        let n = w * h;
        let mut filled: Vec<bool> = (0..n).map(|i| self.rgba[i * 4 + 3] >= 128).collect();
        let (mut sum, mut cnt) = ([0u64; 3], 0u64);
        for i in 0..n {
            if filled[i] {
                for c in 0..3 {
                    sum[c] += self.rgba[i * 4 + c] as u64;
                }
                cnt += 1;
            }
        }
        for _ in 0..passes {
            let mut next = filled.clone();
            let mut any = false;
            for y in 0..h {
                for x in 0..w {
                    let i = y * w + x;
                    if filled[i] {
                        continue;
                    }
                    let (mut acc, mut k) = ([0u32; 3], 0u32);
                    for (dx, dy) in [(-1i32, 0i32), (1, 0), (0, -1), (0, 1)] {
                        let (nx, ny) = (x as i32 + dx, y as i32 + dy);
                        if nx < 0 || ny < 0 || nx >= w as i32 || ny >= h as i32 {
                            continue;
                        }
                        let j = ny as usize * w + nx as usize;
                        if filled[j] {
                            for c in 0..3 {
                                acc[c] += self.rgba[j * 4 + c] as u32;
                            }
                            k += 1;
                        }
                    }
                    if k > 0 {
                        for c in 0..3 {
                            self.rgba[i * 4 + c] = (acc[c] / k) as u8;
                        }
                        next[i] = true;
                        any = true;
                    }
                }
            }
            filled = next;
            if !any {
                break;
            }
        }
        if cnt > 0 {
            for i in 0..n {
                if !filled[i] {
                    for c in 0..3 {
                        self.rgba[i * 4 + c] = (sum[c] / cnt) as u8;
                    }
                }
            }
        }
    }
}

fn decode_png_rgba(bytes: &[u8]) -> Result<DecodedImage> {
    let mut dec = png::Decoder::new(std::io::Cursor::new(bytes));
    dec.set_transformations(png::Transformations::EXPAND | png::Transformations::STRIP_16);
    let mut r = dec.read_info()?;
    let mut buf = vec![0u8; r.output_buffer_size().ok_or_else(|| anyhow!("png too large"))?];
    let info = r.next_frame(&mut buf)?;
    let px = (info.width * info.height) as usize;
    let rgba = match info.color_type {
        png::ColorType::Rgba => buf[..px * 4].to_vec(),
        png::ColorType::Rgb => buf[..px * 3]
            .chunks_exact(3)
            .flat_map(|c| [c[0], c[1], c[2], 255])
            .collect(),
        png::ColorType::GrayscaleAlpha => buf[..px * 2]
            .chunks_exact(2)
            .flat_map(|c| [c[0], c[0], c[0], c[1]])
            .collect(),
        png::ColorType::Grayscale => buf[..px].iter().flat_map(|&g| [g, g, g, 255]).collect(),
        other => bail!("unsupported png colour type {other:?}"),
    };
    Ok(DecodedImage { width: info.width, height: info.height, rgba })
}

pub fn decode_image_bytes(bytes: &[u8]) -> Result<DecodedImage> {
    if bytes.len() >= 8 && &bytes[..8] == b"\x89PNG\r\n\x1a\n" {
        return decode_png_rgba(bytes);
    }
    if bytes.len() >= 2 && bytes[0] == 0xFF && bytes[1] == 0xD8 {
        let (w, h, rgb) = crate::jpeg::decode_rgb(bytes)?;
        let mut rgba = Vec::with_capacity(w * h * 4);
        for c in rgb.chunks_exact(3) {
            rgba.extend_from_slice(&[c[0], c[1], c[2], 255]);
        }
        return Ok(DecodedImage { width: w as u32, height: h as u32, rgba });
    }
    bail!("unsupported image format (expected PNG or baseline JPEG)")
}

// ---------------------------------------------------------------- cooked mesh & material

/// One material of a textured park GLB/glTF asset.
#[derive(Clone, Debug)]
pub struct ParkAssetMaterial {
    pub name: String,
    pub base_color: [f32; 4],
    pub metallic: f32,
    pub roughness: f32,
    pub emissive: [f32; 3],
    pub emissive_strength: f32,
    pub alpha_mode: AlphaMode,
    pub alpha_cutoff: f32,
    pub double_sided: bool,
    /// Decoded RGBA8 sRGB albedo (with Poly Haven alpha mask composited into `.a`
    /// and RGB dilated into transparent texels when present).
    pub albedo: Option<DecodedImage>,
    /// Decoded RGBA8 tangent-space OpenGL (+Y up) normal map.
    pub normal: Option<DecodedImage>,
    /// Decoded RGBA8 ORM (`[R=AO, G=roughness, B=metalness, A=declared height or 255]`).
    /// glTF `roughnessFactor` and `metallicFactor` are folded into G/B so
    /// shaders reading `orm.g` / `orm.b` directly (like `draw.wgsl` `F_UV0_MAPS`)
    /// stay physically accurate for both dielectric and metallic assets.
    pub orm: Option<DecodedImage>,
}

impl ParkAssetMaterial {
    fn default_material() -> Self {
        Self {
            name: String::new(),
            base_color: [1.0; 4],
            metallic: 0.0,
            roughness: 1.0,
            emissive: [0.0; 3],
            emissive_strength: 1.0,
            alpha_mode: AlphaMode::Opaque,
            alpha_cutoff: 0.5,
            double_sided: false,
            albedo: None,
            normal: None,
            orm: None,
        }
    }
}

/// One contiguous index range sharing a single [`ParkAssetMaterial`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ParkAssetPart {
    pub material: u32,
    pub first_index: u32,
    pub index_count: u32,
    pub min: [f32; 3],
    pub max: [f32; 3],
}

/// Flattened, world-transformed, textured mesh cooked from either an embedded
/// `.glb` (`public/assets/park-heroes/`) or a hash-verified Poly Haven `.gltf`
/// (`external/park-models/`).
#[derive(Clone, Debug, Default)]
pub struct ParkAssetMesh {
    pub positions: Vec<[f32; 3]>,
    pub normals: Vec<[f32; 3]>,
    pub uvs: Vec<[f32; 2]>,
    pub indices: Vec<u32>,
    pub parts: Vec<ParkAssetPart>,
    pub materials: Vec<ParkAssetMaterial>,
    pub min: [f32; 3],
    pub max: [f32; 3],
    /// Count of cooked primitives that omitted `TEXCOORD_0` and fell back to `[0.0, 0.0]`.
    pub missing_uv_primitives: u32,
}

impl ParkAssetMesh {
    pub fn triangles(&self) -> u64 {
        self.indices.len() as u64 / 3
    }

    /// True when every primitive carried `TEXCOORD_0` and all UV0 coordinates are
    /// finite and representable as IEEE-754 f16 (matching `F_UV0_MAPS` packing).
    pub fn has_valid_uvs(&self) -> bool {
        self.missing_uv_primitives == 0
            && self.uvs.len() == self.positions.len()
            && self.uvs.iter().all(|[u, v]| {
                u.is_finite() && v.is_finite() && u.abs() < 65504.0 && v.abs() < 65504.0
            })
    }

    pub fn dimensions(&self) -> [f32; 3] {
        [
            self.max[0] - self.min[0],
            self.max[1] - self.min[1],
            self.max[2] - self.min[2],
        ]
    }

    /// Translate the mesh so its XZ bounding-box centre is at `(0, 0)` and its
    /// lowest vertex rests at `y = 0` (millimetre-exact ground seating).
    pub fn recenter_bottom(&mut self) {
        if self.positions.is_empty() {
            return;
        }
        let off = [
            -(self.min[0] + self.max[0]) * 0.5,
            -self.min[1],
            -(self.min[2] + self.max[2]) * 0.5,
        ];
        for p in &mut self.positions {
            p[0] += off[0];
            p[1] += off[1];
            p[2] += off[2];
        }
        for k in 0..3 {
            self.min[k] += off[k];
            self.max[k] += off[k];
        }
        for part in &mut self.parts {
            for k in 0..3 {
                part.min[k] += off[k];
                part.max[k] += off[k];
            }
        }
    }
}

// ---------------------------------------------------------------- shared loader

enum AssetSource<'a> {
    Embedded {
        blob: &'a [u8],
    },
    External {
        root: &'a Path,
        asset: &'a ParkModelAsset,
        buffers: Vec<Vec<u8>>,
    },
}

impl<'a> AssetSource<'a> {
    fn buffer(&self, b: gltf::Buffer<'_>) -> Option<&[u8]> {
        match (self, b.source()) {
            (AssetSource::Embedded { blob }, gltf::buffer::Source::Bin) => Some(blob),
            (AssetSource::External { buffers, .. }, gltf::buffer::Source::Uri(_)) => {
                buffers.get(b.index()).map(|v| v.as_slice())
            }
            _ => None,
        }
    }

    fn decode_image(&self, img: gltf::Image<'_>, cache: &mut HashMap<usize, DecodedImage>) -> Result<DecodedImage> {
        if let Some(hit) = cache.get(&img.index()) {
            return Ok(hit.clone());
        }
        let decoded = match (self, img.source()) {
            (AssetSource::Embedded { blob }, gltf::image::Source::View { view, .. }) => {
                let s = view.offset();
                let data = blob
                    .get(s..s + view.length())
                    .ok_or_else(|| anyhow!("glTF image view out of bounds"))?;
                decode_image_bytes(data).with_context(|| format!("embedded image #{}", img.index()))?
            }
            (AssetSource::Embedded { .. }, gltf::image::Source::Uri { uri, .. }) => {
                bail!("embedded GLB refused external image URI '{uri}'")
            }
            (AssetSource::External { root, asset, .. }, gltf::image::Source::Uri { uri, .. }) => {
                let file = asset
                    .file_by_uri(uri)
                    .ok_or_else(|| anyhow!("{}: unpinned image URI '{uri}' refused", asset.id))?;
                let bytes = read_verified_file(&root.join(&file.path), file.bytes, &file.sha256)?;
                decode_image_bytes(&bytes).with_context(|| format!("{}: decoding {}", asset.id, file.path))?
            }
            (AssetSource::External { .. }, gltf::image::Source::View { .. }) => {
                bail!("external glTF unexpectedly used embedded image view")
            }
        };
        cache.insert(img.index(), decoded.clone());
        Ok(decoded)
    }

    fn image_uri(&self, img: gltf::Image<'_>) -> Option<String> {
        match img.source() {
            gltf::image::Source::Uri { uri, .. } => Some(uri.to_string()),
            gltf::image::Source::View { .. } => img.name().map(|s| s.to_string()),
        }
    }

    fn alpha_overlay(&self, material_name: &str) -> Result<Option<DecodedImage>> {
        match self {
            AssetSource::Embedded { .. } => Ok(None),
            AssetSource::External { root, asset, .. } => {
                let Some(f) = asset.alpha_file_for(material_name) else {
                    return Ok(None);
                };
                let bytes = read_verified_file(&root.join(&f.path), f.bytes, &f.sha256)?;
                let img = decode_image_bytes(&bytes)
                    .with_context(|| format!("{}: decoding alpha {}", asset.id, f.path))?;
                Ok(Some(img))
            }
        }
    }
}

fn cook_document(
    doc: &gltf::Document,
    src: &AssetSource<'_>,
    keep_node: Option<&dyn Fn(&str) -> bool>,
    recenter_bottom: bool,
    mut shared_materials: Option<&mut HashMap<usize, ParkAssetMaterial>>,
) -> Result<ParkAssetMesh> {
    let mut mesh_out = ParkAssetMesh::default();
    let Some(scene) = doc.default_scene().or_else(|| doc.scenes().next()) else {
        return Ok(mesh_out);
    };

    struct PrimChunk {
        material: Option<usize>,
        indices: Vec<u32>,
    }

    let mut chunks: Vec<PrimChunk> = Vec::new();
    let mut stack: Vec<(gltf::Node<'_>, Mat4)> = scene.nodes().map(|n| (n, Mat4::IDENTITY)).collect();
    while let Some((node, parent)) = stack.pop() {
        let world = parent * Mat4::from_cols_array_2d(&node.transform().matrix());
        for child in node.children() {
            stack.push((child, world));
        }
        let name = node.name().unwrap_or_default();
        if name.starts_with("shadow-proxy") {
            continue;
        }
        if let Some(keep) = keep_node {
            if !keep(name) {
                continue;
            }
        }
        let Some(mesh) = node.mesh() else { continue };
        let linear = Mat3::from_mat4(world);
        let normal_m = if linear.determinant().abs() > 1e-12 {
            linear.inverse().transpose()
        } else {
            Mat3::IDENTITY
        };
        for prim in mesh.primitives() {
            if prim.mode() != gltf::mesh::Mode::Triangles {
                bail!("primitive mode {:?} is not supported (triangles only)", prim.mode());
            }
            let reader = prim.reader(|b| src.buffer(b));
            let pos: Vec<[f32; 3]> = reader
                .read_positions()
                .ok_or_else(|| anyhow!("primitive without POSITION"))?
                .collect();
            let n_verts = pos.len();
            let base = mesh_out.positions.len() as u32;
            for p in &pos {
                mesh_out.positions.push(world.transform_point3(Vec3::from(*p)).to_array());
            }
            let indices: Vec<u32> = match reader.read_indices() {
                Some(ix) => ix.into_u32().map(|i| base + i).collect(),
                None => (0..n_verts as u32).map(|i| base + i).collect(),
            };
            match reader.read_normals() {
                Some(it) => {
                    for q in it {
                        mesh_out.normals.push((normal_m * Vec3::from(q)).normalize_or(Vec3::Y).to_array());
                    }
                }
                None => {
                    // Compute smooth area-weighted vertex normals if the GLB omitted NORMAL.
                    let mut acc = vec![Vec3::ZERO; n_verts];
                    for tri in indices.chunks_exact(3) {
                        let (i0, i1, i2) = ((tri[0] - base) as usize, (tri[1] - base) as usize, (tri[2] - base) as usize);
                        let p0 = Vec3::from(mesh_out.positions[tri[0] as usize]);
                        let p1 = Vec3::from(mesh_out.positions[tri[1] as usize]);
                        let p2 = Vec3::from(mesh_out.positions[tri[2] as usize]);
                        let fnrm = (p1 - p0).cross(p2 - p0);
                        acc[i0] += fnrm;
                        acc[i1] += fnrm;
                        acc[i2] += fnrm;
                    }
                    for v in acc {
                        mesh_out.normals.push(v.normalize_or(Vec3::Y).to_array());
                    }
                }
            }
            match reader.read_tex_coords(0) {
                Some(t) => mesh_out.uvs.extend(t.into_f32()),
                None => {
                    mesh_out.missing_uv_primitives += 1;
                    mesh_out.uvs.extend(std::iter::repeat_n([0.0, 0.0], n_verts));
                }
            }
            chunks.push(PrimChunk {
                material: prim.material().index(),
                indices,
            });
        }
    }

    // Compact materials to only those actually referenced by surviving primitives.
    let mut used_mats: Vec<Option<usize>> = chunks.iter().map(|c| c.material).collect();
    used_mats.sort_unstable();
    used_mats.dedup();

    let doc_mats: Vec<gltf::Material<'_>> = doc.materials().collect();
    let mut img_cache: HashMap<usize, DecodedImage> = HashMap::new();

    for (new_idx, orig_mat) in used_mats.iter().enumerate() {
        let mat_cooked = match orig_mat {
            Some(mi) => {
                if let Some(material) = shared_materials.as_ref().and_then(|cache| cache.get(mi)) {
                    material.clone()
                } else {
                    let material = cook_material(&doc_mats[*mi], src, &mut img_cache)?;
                    if let Some(cache) = shared_materials.as_mut() {
                        cache.insert(*mi, material.clone());
                    }
                    material
                }
            }
            None => ParkAssetMaterial::default_material(),
        };
        mesh_out.materials.push(mat_cooked);

        let first = mesh_out.indices.len() as u32;
        let (mut mn, mut mx) = ([f32::MAX; 3], [f32::MIN; 3]);
        for c in chunks.iter().filter(|c| c.material == *orig_mat) {
            for &vi in &c.indices {
                let p = mesh_out.positions[vi as usize];
                for k in 0..3 {
                    mn[k] = mn[k].min(p[k]);
                    mx[k] = mx[k].max(p[k]);
                }
            }
            mesh_out.indices.extend_from_slice(&c.indices);
        }
        let count = mesh_out.indices.len() as u32 - first;
        if count > 0 {
            mesh_out.parts.push(ParkAssetPart {
                material: new_idx as u32,
                first_index: first,
                index_count: count,
                min: mn,
                max: mx,
            });
        }
    }

    if mesh_out.positions.is_empty() {
        mesh_out.min = [0.0; 3];
        mesh_out.max = [0.0; 3];
    } else {
        let (mut mn, mut mx) = ([f32::MAX; 3], [f32::MIN; 3]);
        for p in &mesh_out.positions {
            for k in 0..3 {
                mn[k] = mn[k].min(p[k]);
                mx[k] = mx[k].max(p[k]);
            }
        }
        mesh_out.min = mn;
        mesh_out.max = mx;
    }

    if recenter_bottom {
        mesh_out.recenter_bottom();
    }
    Ok(mesh_out)
}

fn cook_material(
    m: &gltf::Material<'_>,
    src: &AssetSource<'_>,
    img_cache: &mut HashMap<usize, DecodedImage>,
) -> Result<ParkAssetMaterial> {
    let pbr = m.pbr_metallic_roughness();
    let name = m.name().unwrap_or_default().to_string();
    let base_color = pbr.base_color_factor();
    let metallic = pbr.metallic_factor();
    let roughness = pbr.roughness_factor();
    let alpha_mode = match m.alpha_mode() {
        gltf::material::AlphaMode::Opaque => AlphaMode::Opaque,
        gltf::material::AlphaMode::Mask => AlphaMode::Mask,
        gltf::material::AlphaMode::Blend => AlphaMode::Blend,
    };
    let alpha_cutoff = m.alpha_cutoff().unwrap_or(0.5);
    let double_sided = m.double_sided();

    let mut albedo = match pbr.base_color_texture() {
        Some(info) => Some(src.decode_image(info.texture().source(), img_cache)?),
        None => None,
    };

    // Composite verified Poly Haven 2K PNG alpha mask into RGBA albedo for MASK foliage.
    if let (Some(alb), Some(mask)) = (albedo.as_mut(), src.alpha_overlay(&name)?) {
        let mask_matched = if mask.width == alb.width && mask.height == alb.height {
            mask
        } else if alb.width == alb.height {
            mask.resize_rgba(alb.width)
        } else {
            bail!("alpha mask size {}x{} != albedo {}x{}", mask.width, mask.height, alb.width, alb.height);
        };
        let px = (alb.width * alb.height) as usize;
        for i in 0..px {
            alb.rgba[i * 4 + 3] = mask_matched.rgba[i * 4];
        }
        alb.dilate_alpha_rgb(4);
    } else if alpha_mode == AlphaMode::Mask {
        if let Some(alb) = albedo.as_mut() {
            if alb.rgba.chunks_exact(4).any(|p| p[3] < 128) {
                alb.dilate_alpha_rgb(4);
            }
        }
    }

    let normal = match m.normal_texture() {
        Some(info) => Some(src.decode_image(info.texture().source(), img_cache)?),
        None => None,
    };

    // Build ORM [R=AO, G=roughness, B=metalness, A=declared height or 255], applying glTF factors so
    // shaders reading orm.g / orm.b directly match glTF 2.0 semantics.
    let orm = match pbr.metallic_roughness_texture() {
        Some(mr_info) => {
            let mr_src = mr_info.texture().source();
            let mut img = src.decode_image(mr_src.clone(), img_cache)?;
            let mr_uri = src.image_uri(mr_src);
            let occ_src = m.occlusion_texture().map(|o| o.texture().source());
            let separate_occ = match &occ_src {
                Some(o) if o.index() != mr_info.texture().source().index() => {
                    Some(src.decode_image(o.clone(), img_cache)?)
                }
                _ => None,
            };
            let is_rough_only = occ_src.is_none()
                && mr_uri.as_deref().is_some_and(|u| {
                    let l = u.to_ascii_lowercase();
                    l.contains("_rough") && !l.contains("_arm") && !l.contains("_orm")
                });
            let height = alpha_mode == AlphaMode::Opaque && crate::material_tags::height_depth_m(&name) > 0.;
            let px = (img.width * img.height) as usize;
            let occ_matched = separate_occ.map(|o| {
                if o.width == img.width && o.height == img.height {
                    o
                } else {
                    o.resize_rgba(img.width)
                }
            });
            for i in 0..px {
                let o = i * 4;
                if let Some(ref occ) = occ_matched {
                    img.rgba[o] = occ.rgba[o];
                } else if is_rough_only {
                    img.rgba[o] = 255;
                }
                img.rgba[o + 1] = ((img.rgba[o + 1] as f32) * roughness).round().clamp(0.0, 255.0) as u8;
                img.rgba[o + 2] = ((img.rgba[o + 2] as f32) * metallic).round().clamp(0.0, 255.0) as u8;
                if !height {
                    img.rgba[o + 3] = 255;
                }
            }
            Some(img)
        }
        None => None,
    };

    Ok(ParkAssetMaterial {
        name,
        base_color,
        metallic,
        roughness,
        emissive: m.emissive_factor(),
        emissive_strength: m.emissive_strength().unwrap_or(1.0),
        alpha_mode,
        alpha_cutoff,
        double_sided,
        albedo,
        normal,
        orm,
    })
}

/// Cook an embedded-texture `.glb` (such as `public/assets/park-heroes/*.glb`)
/// into a [`ParkAssetMesh`] with decoded RGBA8 albedo, normal, and ORM maps.
pub fn load_glb_bytes(bytes: &[u8]) -> Result<ParkAssetMesh> {
    let gltf = gltf::Gltf::from_slice(bytes).map_err(|e| anyhow!("glTF parse: {e}"))?;
    let blob = gltf.blob.as_deref().ok_or_else(|| anyhow!("GLB missing binary chunk"))?;
    let src = AssetSource::Embedded { blob };
    cook_document(&gltf.document, &src, None, false, None)
}

/// Read, SHA-256 verify, and cook an embedded-texture `.glb` from disk.
pub fn load_glb_verified(path: &Path, expected_bytes: u64, expected_sha256: &str) -> Result<ParkAssetMesh> {
    let bytes = read_verified_file(path, expected_bytes, expected_sha256)?;
    load_glb_bytes(&bytes).with_context(|| format!("cooking {}", path.display()))
}

/// Read, SHA-256 verify (`.gltf`, `.bin`, and all referenced textures + alpha PNG),
/// and cook a Poly Haven CC0 model from `root` (`EO_PARK_MODELS_ROOT` / `external/park-models`).
pub fn load_park_model(root: &Path, id_or_slot: &str) -> Result<ParkAssetMesh> {
    load_park_model_filtered(root, id_or_slot, |_| true, false)
}

/// Load a Poly Haven park model using its manifest's `recommended_nodes` (if set,
/// e.g. omitting high-poly soil pebbles on `potted_plant_02`), otherwise all nodes.
pub fn load_park_model_recommended(
    root: &Path,
    id_or_slot: &str,
    recenter_bottom: bool,
) -> Result<ParkAssetMesh> {
    let asset = ParkModelManifest::get()
        .asset(id_or_slot)
        .ok_or_else(|| anyhow!("unknown park model '{id_or_slot}'"))?;
    if asset.recommended_nodes.is_empty() {
        load_park_model_filtered(root, id_or_slot, |_| true, recenter_bottom)
    } else {
        let keep: Vec<String> = asset.recommended_nodes.clone();
        load_park_model_filtered(root, id_or_slot, move |n| keep.iter().any(|k| k == n), recenter_bottom)
    }
}

/// Extract a single named node from a multi-variant Poly Haven set (e.g.
/// `rock_moss_set_02_rock08`, `calathea_orbifolia_01_a`, `fern_02_b`), optionally
/// recentering its bottom-center to `(0, 0, 0)`.
pub fn load_park_model_node(
    root: &Path,
    id_or_slot: &str,
    node_name: &str,
    recenter_bottom: bool,
) -> Result<ParkAssetMesh> {
    let mesh = load_park_model_filtered(root, id_or_slot, |n| n == node_name, recenter_bottom)?;
    if mesh.positions.is_empty() {
        bail!("park model '{id_or_slot}' contains no mesh node named '{node_name}'");
    }
    Ok(mesh)
}

/// General verified loader for Poly Haven park models with custom node filter
/// and optional bottom-center grounding.
pub fn load_park_model_filtered(
    root: &Path,
    id_or_slot: &str,
    keep_node: impl Fn(&str) -> bool,
    recenter_bottom: bool,
) -> Result<ParkAssetMesh> {
    let (doc, src) = open_park_document(root, id_or_slot)?;
    cook_document(&doc, &src, Some(&keep_node), recenter_bottom, None)
}

/// Extract variants in request order, grounding each independently. Limit reuse
/// to one verified document: glTF material indices are local to that document.
/// A bad node yields its own error without discarding the remaining variants.
pub fn load_park_model_nodes<'a>(
    root: &'a Path,
    id_or_slot: &'a str,
    nodes: &'a [&'a str],
    recenter_bottom: bool,
) -> Result<impl Iterator<Item = Result<ParkAssetMesh>> + 'a> {
    let (doc, src) = open_park_document(root, id_or_slot)?;
    let mut materials = HashMap::new();
    Ok(nodes.iter().map(move |&name| {
        let mesh = cook_document(&doc, &src, Some(&|n| n == name), recenter_bottom, Some(&mut materials))?;
        if mesh.positions.is_empty() {
            bail!("park model '{id_or_slot}' contains no mesh node named '{name}'");
        }
        Ok(mesh)
    }))
}

fn open_park_document<'a>(root: &'a Path, id_or_slot: &str) -> Result<(gltf::Document, AssetSource<'a>)> {
    let asset = ParkModelManifest::get()
        .asset(id_or_slot)
        .ok_or_else(|| anyhow!("unknown park model '{id_or_slot}'"))?;
    let gltf_file = asset
        .gltf_file()
        .ok_or_else(|| anyhow!("{}: manifest has no gltf entry", asset.id))?;
    let gltf_bytes = read_verified_file(&root.join(&gltf_file.path), gltf_file.bytes, &gltf_file.sha256)?;
    let gltf = gltf::Gltf::from_slice(&gltf_bytes)
        .map_err(|e| anyhow!("{}: glTF parse: {e}", gltf_file.path))?;

    let mut buffers = Vec::new();
    for b in gltf.buffers() {
        match b.source() {
            gltf::buffer::Source::Uri(uri) => {
                let bf = asset
                    .file_by_uri(uri)
                    .ok_or_else(|| anyhow!("{}: unpinned buffer URI '{uri}' refused", asset.id))?;
                let bytes = read_verified_file(&root.join(&bf.path), bf.bytes, &bf.sha256)?;
                buffers.push(bytes);
            }
            gltf::buffer::Source::Bin => {
                buffers.push(gltf.blob.clone().unwrap_or_default());
            }
        }
    }

    let src = AssetSource::External { root, asset, buffers };
    Ok((gltf.document, src))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn root_defaults_to_external() {
        let repo = eo_data::DataPaths::discover().expect("the repository").repo_root;
        match std::env::var_os(EXTERNAL_SET.env).filter(|v| !v.is_empty()) {
            Some(v) => assert_eq!(root(), Some(PathBuf::from(v))),
            None => assert_eq!(root(), Some(repo.join("external").join("park-models"))),
        }
    }

    #[test]
    fn manifest_names_every_asset_with_cc0_licence_and_digests() {
        let man = ParkModelManifest::get();
        assert!(man.assets.len() >= 15, "expected curated catalog, got {}", man.assets.len());
        let mut seen_ids = std::collections::HashSet::new();
        let mut seen_slots = std::collections::HashSet::new();
        for a in &man.assets {
            assert!(seen_ids.insert(a.id.as_str()), "duplicate id {}", a.id);
            assert!(seen_slots.insert(a.slot.as_str()), "duplicate slot {}", a.slot);
            assert_eq!(a.licence, "CC0-1.0", "{}", a.id);
            assert!(a.page.starts_with("https://polyhaven.com/a/"), "{}", a.page);
            assert!(!a.authors.is_empty(), "{}", a.id);
            assert!(a.url.starts_with("https://dl.polyhaven.org/"), "{}", a.url);
            assert_eq!(a.sha256.len(), 64, "{}", a.id);
            assert!(a.bytes > 0 && a.triangles > 0, "{}", a.id);
            assert!(a.dimensions_m.iter().all(|&d| d > 0.0 && d.is_finite()), "{}", a.id);
            assert!(a.gltf_file().is_some(), "{} missing gltf file", a.id);
            assert!(!a.nodes.is_empty(), "{} missing nodes", a.id);
            for f in &a.files {
                assert_eq!(f.sha256.len(), 64, "{} {}", a.id, f.path);
                assert!(f.bytes > 0, "{} {}", a.id, f.path);
                assert!(f.url.starts_with("https://dl.polyhaven.org/"), "{} {}", a.id, f.url);
                assert!(!f.path.contains("..") && !f.path.starts_with('/'), "{}", f.path);
            }
        }
        assert!(man.downloaded_bytes > 0 && man.downloaded_bytes < 500_000_000);
    }

    #[test]
    fn missing_root_reports_unavailable_cleanly() {
        let missing = Path::new("/nonexistent/eo-park-models-missing-dir");
        assert!(available(missing).is_err());
        assert!(!asset_available(missing, "potted_succulent"));
        assert!(load_park_model(missing, "potted_succulent").is_err());
    }

    #[test]
    fn setup_assets_registers_park_models() {
        let repo = eo_data::DataPaths::discover().expect("the repository").repo_root;
        let script = std::fs::read_to_string(repo.join("scripts/setup-assets.py")).expect("setup-assets.py");
        assert!(script.contains("('park-models', 'EO_PARK_MODELS_ROOT', 'native/assets/park-models-manifest.json')"));
        assert!(script.contains("'park-models': plan_cc0"));
    }

    #[test]
    fn load_verified_models_when_present_on_disk() {
        let Some(r) = root() else { return };
        if available(&r).is_err() {
            // Optional external assets not downloaded in this checkout; skip gracefully.
            return;
        }
        // 1. Opaque single-material potted succulent
        let succ = load_park_model(&r, "potted_succulent").expect("load potted_succulent");
        assert!(succ.triangles() > 5_000 && succ.triangles() < 15_000);
        assert_eq!(succ.materials.len(), 1);
        assert!(succ.materials[0].albedo.is_some());
        assert!(succ.materials[0].normal.is_some());
        assert!(succ.materials[0].orm.is_some());

        // 2. Alpha-masked multi-node foliage (single fern extracted & grounded)
        let fern = load_park_model_node(&r, "woodland_fern_cluster", "fern_02_b", true).expect("load fern_02_b");
        assert!(fern.triangles() > 1_000 && fern.triangles() < 5_000);
        assert!(fern.min[1].abs() < 1e-4, "expected grounded min_y=0, got {}", fern.min[1]);
        assert_eq!(fern.materials[0].alpha_mode, AlphaMode::Mask);
        let alb = fern.materials[0].albedo.as_ref().expect("fern albedo");
        assert!(alb.rgba.chunks_exact(4).any(|p| p[3] < 128), "alpha PNG must cut transparent pixels");
        assert!(alb.rgba.chunks_exact(4).any(|p| p[3] >= 200), "alpha PNG must keep opaque leaf pixels");

        // 3. Mossy boulder (rough-only texture must produce dielectric B=0 & neutral AO R=255)
        let rock = load_park_model_node(&r, "mossy_boulder_set", "rock_moss_set_02_rock08", true).expect("load mossy rock");
        assert!(rock.triangles() > 5_000 && rock.triangles() < 12_000);
        let orm = rock.materials[0].orm.as_ref().expect("rock orm");
        assert_eq!(orm.rgba[0], 255, "rough-only texture must keep neutral AO R=255");
        assert_eq!(orm.rgba[2], 0, "dielectric metallicFactor=0 must zero ORM B channel");

        // 4. Recommended-nodes filter on potted_plant_02 drops 54k-tri dirt pebbles
        let pot2 = load_park_model_recommended(&r, "potted_tropical_large", true).expect("load potted_plant_02 recommended");
        assert!(pot2.triangles() > 10_000 && pot2.triangles() < 20_000, "got {} tris", pot2.triangles());
        assert_eq!(pot2.materials.len(), 2);

        // 5. Resize helpers produce exact 512x512 RGBA8
        let small = alb.resize_rgba(512);
        assert_eq!((small.width, small.height, small.rgba.len()), (512, 512, 512 * 512 * 4));
    }

    #[test]
    fn park_variants_refuse_a_same_size_unverified_document() {
        let slot = "woodland_fern_cluster";
        let file = ParkModelManifest::get().asset(slot).unwrap().gltf_file().unwrap();
        let root = std::env::temp_dir().join(format!("eo-park-batch-{}", std::process::id()));
        let path = root.join(&file.path);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(&path, vec![0; file.bytes as usize]).unwrap();
        let error = load_park_model_nodes(&root, slot, &["fern_02_a"], true).err().unwrap();
        std::fs::remove_dir_all(&root).unwrap();
        assert!(error.to_string().contains("SHA-256"), "{error}");
    }

    #[test]
    fn park_variants_keep_node_order_local_grounding_and_verified_maps() {
        let slot = "woodland_fern_cluster";
        let Some(root) = root().filter(|r| asset_available(r, slot)) else {
            eprintln!("skipped: optional park-models fern set unavailable");
            return;
        };
        let names = ["fern_02_c", "missing", "fern_02_a", "fern_02_b"];
        let mut batch = load_park_model_nodes(&root, slot, &names, true).unwrap();
        for name in names {
            let next = batch.next().unwrap();
            if name == "missing" {
                assert!(next.is_err());
                continue;
            }
            let got = next.unwrap();
            let single = load_park_model_node(&root, slot, name, true).unwrap();
            assert!(got.positions == single.positions && got.normals == single.normals && got.uvs == single.uvs);
            assert!(got.indices == single.indices && got.parts == single.parts);
            assert_eq!((got.min, got.max), (single.min, single.max));
            assert_eq!(got.materials.len(), single.materials.len());
            for (a, b) in got.materials.iter().zip(&single.materials) {
                assert_eq!((&a.name, a.alpha_mode), (&b.name, b.alpha_mode));
                for (actual, expected) in [(&a.albedo, &b.albedo), (&a.normal, &b.normal), (&a.orm, &b.orm)] {
                    let a = actual.as_ref().unwrap();
                    let b = expected.as_ref().unwrap();
                    assert_eq!((a.width, a.height), (b.width, b.height));
                    assert!(a.rgba == b.rgba, "{name} texture changed");
                }
            }
        }
        assert!(batch.next().is_none());
    }

    fn encode_test_png(w: u32, h: u32, rgba: &[u8]) -> Vec<u8> {
        let mut out = Vec::new();
        {
            let mut enc = png::Encoder::new(&mut out, w, h);
            enc.set_color(png::ColorType::Rgba);
            enc.set_depth(png::BitDepth::Eight);
            let mut writer = enc.write_header().expect("png header");
            writer.write_image_data(rgba).expect("png data");
        }
        out
    }

    #[test]
    fn load_glb_bytes_decodes_embedded_png_maps_and_alpha_mask() {
        // Build a minimal valid GLB with 1 triangle + embedded PNG albedo/normal/ORM.
        let mut bin = Vec::<u8>::new();
        let push_aligned = |buf: &mut Vec<u8>, data: &[u8]| -> (usize, usize) {
            while buf.len() % 4 != 0 {
                buf.push(0);
            }
            let off = buf.len();
            buf.extend_from_slice(data);
            (off, data.len())
        };
        let pos: [[f32; 3]; 3] = [[0.0, 0.5, 0.0], [1.0, 0.5, 0.0], [0.0, 1.5, 0.0]];
        let nrm: [[f32; 3]; 3] = [[0.0, 0.0, 1.0]; 3];
        let uv: [[f32; 2]; 3] = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]];
        let idx: [u16; 3] = [0, 1, 2];

        let (pos_off, pos_len) = push_aligned(&mut bin, bytemuck::cast_slice(&pos));
        let (nrm_off, nrm_len) = push_aligned(&mut bin, bytemuck::cast_slice(&nrm));
        let (uv_off, uv_len) = push_aligned(&mut bin, bytemuck::cast_slice(&uv));
        let (idx_off, idx_len) = push_aligned(&mut bin, bytemuck::cast_slice(&idx));

        let alb_png = encode_test_png(2, 2, &[
            40, 160, 60, 255,   0, 0, 0, 0,
            40, 160, 60, 255,  40, 160, 60, 255,
        ]);
        let nor_png = encode_test_png(2, 2, &[128, 128, 255, 255].repeat(4));
        let orm_png = encode_test_png(2, 2, &[220, 150, 100, 255].repeat(4));

        let (alb_off, alb_len) = push_aligned(&mut bin, &alb_png);
        let (nor_off, nor_len) = push_aligned(&mut bin, &nor_png);
        let (orm_off, orm_len) = push_aligned(&mut bin, &orm_png);
        while bin.len() % 4 != 0 {
            bin.push(0);
        }

        let json = serde_json::json!({
            "asset": { "version": "2.0" },
            "scene": 0,
            "scenes": [{ "nodes": [0] }],
            "nodes": [{ "name": "hero_leaf", "mesh": 0 }],
            "meshes": [{
                "primitives": [{
                    "attributes": { "POSITION": 0, "NORMAL": 1, "TEXCOORD_0": 2 },
                    "indices": 3,
                    "material": 0
                }]
            }],
            "materials": [{
                "name": "body",
                "alphaMode": "MASK",
                "alphaCutoff": 0.45,
                "doubleSided": true,
                "pbrMetallicRoughness": {
                    "baseColorTexture": { "index": 0 },
                    "metallicRoughnessTexture": { "index": 2 },
                    "metallicFactor": 1.0,
                    "roughnessFactor": 1.0
                },
                "normalTexture": { "index": 1 }
            }],
            "textures": [{ "source": 0 }, { "source": 1 }, { "source": 2 }],
            "images": [
                { "bufferView": 4, "mimeType": "image/png" },
                { "bufferView": 5, "mimeType": "image/png" },
                { "bufferView": 6, "mimeType": "image/png" }
            ],
            "buffers": [{ "byteLength": bin.len() }],
            "bufferViews": [
                { "buffer": 0, "byteOffset": pos_off, "byteLength": pos_len },
                { "buffer": 0, "byteOffset": nrm_off, "byteLength": nrm_len },
                { "buffer": 0, "byteOffset": uv_off, "byteLength": uv_len },
                { "buffer": 0, "byteOffset": idx_off, "byteLength": idx_len },
                { "buffer": 0, "byteOffset": alb_off, "byteLength": alb_len },
                { "buffer": 0, "byteOffset": nor_off, "byteLength": nor_len },
                { "buffer": 0, "byteOffset": orm_off, "byteLength": orm_len }
            ],
            "accessors": [
                { "bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3", "min": [0.0, 0.5, 0.0], "max": [1.0, 1.5, 0.0] },
                { "bufferView": 1, "componentType": 5126, "count": 3, "type": "VEC3" },
                { "bufferView": 2, "componentType": 5126, "count": 3, "type": "VEC2" },
                { "bufferView": 3, "componentType": 5123, "count": 3, "type": "SCALAR" }
            ]
        });
        let mut json_bytes = serde_json::to_vec(&json).unwrap();
        while json_bytes.len() % 4 != 0 {
            json_bytes.push(b' ');
        }
        let total_len = 12 + 8 + json_bytes.len() + 8 + bin.len();
        let mut glb = Vec::with_capacity(total_len);
        glb.extend_from_slice(b"glTF");
        glb.extend_from_slice(&2u32.to_le_bytes());
        glb.extend_from_slice(&(total_len as u32).to_le_bytes());
        glb.extend_from_slice(&(json_bytes.len() as u32).to_le_bytes());
        glb.extend_from_slice(b"JSON");
        glb.extend_from_slice(&json_bytes);
        glb.extend_from_slice(&(bin.len() as u32).to_le_bytes());
        glb.extend_from_slice(b"BIN\0");
        glb.extend_from_slice(&bin);

        let mut cooked = load_glb_bytes(&glb).expect("cook embedded GLB");
        assert_eq!(cooked.triangles(), 1);
        assert_eq!(cooked.missing_uv_primitives, 0);
        assert!(cooked.has_valid_uvs(), "authored TEXCOORD_0 must pass UV validation");
        assert_eq!(cooked.parts.len(), 1);
        assert_eq!(cooked.materials.len(), 1);
        let m = &cooked.materials[0];
        assert_eq!(m.name, "body");
        assert_eq!(m.alpha_mode, AlphaMode::Mask);
        assert!((m.alpha_cutoff - 0.45).abs() < 1e-5);
        assert!(m.double_sided);
        let alb = m.albedo.as_ref().expect("albedo");
        assert_eq!((alb.width, alb.height), (2, 2));
        // Transparent pixel at (1, 0) keeps alpha=0 while inheriting dilated leaf RGB (40, 160, 60).
        assert_eq!(&alb.rgba[4..8], &[40, 160, 60, 0]);
        let orm = m.orm.as_ref().expect("orm");
        assert_eq!(&orm.rgba[0..4], &[220, 150, 100, 255]);
        let nor = m.normal.as_ref().expect("normal");
        assert_eq!(nor.resize_normal(1).rgba, vec![128, 128, 255, 255]);

        cooked.recenter_bottom();
        assert!(cooked.min[1].abs() < 1e-5);
        assert!((cooked.max[1] - 1.0).abs() < 1e-5);
        assert!((cooked.min[0] + cooked.max[0]).abs() < 1e-5);
    }

    #[test]
    fn missing_texcoord0_records_missing_uv_primitive_and_fails_uv_check() {
        let mut bin = Vec::<u8>::new();
        let pos: [[f32; 3]; 3] = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
        let idx: [u16; 3] = [0, 1, 2];
        bin.extend_from_slice(bytemuck::cast_slice(&pos));
        let idx_off = bin.len();
        bin.extend_from_slice(bytemuck::cast_slice(&idx));
        while bin.len() % 4 != 0 {
            bin.push(0);
        }
        let json = serde_json::json!({
            "asset": { "version": "2.0" },
            "scene": 0,
            "scenes": [{ "nodes": [0] }],
            "nodes": [{ "name": "no_uv", "mesh": 0 }],
            "meshes": [{
                "primitives": [{
                    "attributes": { "POSITION": 0 },
                    "indices": 1,
                    "material": 0
                }]
            }],
            "materials": [{ "name": "flat" }],
            "buffers": [{ "byteLength": bin.len() }],
            "bufferViews": [
                { "buffer": 0, "byteOffset": 0, "byteLength": 36 },
                { "buffer": 0, "byteOffset": idx_off, "byteLength": 6 }
            ],
            "accessors": [
                { "bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3", "min": [0.0, 0.0, 0.0], "max": [1.0, 1.0, 0.0] },
                { "bufferView": 1, "componentType": 5123, "count": 3, "type": "SCALAR" }
            ]
        });
        let mut json_bytes = serde_json::to_vec(&json).unwrap();
        while json_bytes.len() % 4 != 0 {
            json_bytes.push(b' ');
        }
        let total_len = 12 + 8 + json_bytes.len() + 8 + bin.len();
        let mut glb = Vec::with_capacity(total_len);
        glb.extend_from_slice(b"glTF");
        glb.extend_from_slice(&2u32.to_le_bytes());
        glb.extend_from_slice(&(total_len as u32).to_le_bytes());
        glb.extend_from_slice(&(json_bytes.len() as u32).to_le_bytes());
        glb.extend_from_slice(b"JSON");
        glb.extend_from_slice(&json_bytes);
        glb.extend_from_slice(&(bin.len() as u32).to_le_bytes());
        glb.extend_from_slice(b"BIN\0");
        glb.extend_from_slice(&bin);

        let cooked = load_glb_bytes(&glb).expect("cook GLB without UV0");
        assert_eq!(cooked.missing_uv_primitives, 1);
        assert!(!cooked.has_valid_uvs());
        assert_eq!(cooked.uvs.len(), cooked.positions.len());
    }
}
