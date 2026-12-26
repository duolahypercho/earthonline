//! Stage 2 Hybrid Interiors asset loader & dual BC7 atlas cooker.
//!
//! Loads and SHA-256 verifies the shipped hybrid interior assets described by
//! `public/assets/interiors/hybrid-rooms-v1.provenance.json`:
//!
//! 1. **Tier B Multi-Layer Room Atlas (`load_atlas_cached`)**:
//!    - 24 rooms × 2 layers = 48 layers × 512×512 (`rm_atlas` sRGB color + `rm_atlas_nrd` linear normal/roughness/data).
//!    - Each 512×512 layer is packed as four independent 256×256 quadrants:
//!      - `c0` (`2*r + 0`, sRGB): Q00 Back, Q10 Left, Q01 Right, Q11 Ceiling (`RGB=albedo*AO`, `A=emit`).
//!      - `c1` (`2*r + 1`, sRGB): Q00 Floor (`RGB=albedo*AO`, `A=emit`), Q10/Q01/Q11 Cards 0/1/2 (`RGB=albedo*AO`, `A=alpha`).
//!      - `n0` (`2*r + 0`, linear): Q00..Q11 walls (`RG=tangent normal xy*0.5+0.5`, `B=rough`, `A=night_lm`).
//!      - `n1` (`2*r + 1`, linear): Q00 Floor (`RG=normal`, `B=rough`, `A=night_lm`), Q10/Q01/Q11 Cards 0/1/2 (`RG=normal`, `B=rough`, `A=card_emit`).
//!    - **Per-quadrant mipmap chain** (`512 -> 256 -> 128 -> 64 -> 32 -> 16 -> 8`, 7 levels):
//!      each 256×256 quadrant is downsampled strictly inside its own bounds down to 4×4
//!      (one BC7 block per quadrant), with alpha-weighted linear RGB premultiplication on
//!      card color quadrants and alpha-weighted 3D normal renormalization + roughness/emit
//!      weighting on card NRD quadrants. Zero cross-quadrant bleed and zero dark halos.
//!    - Cooked BC7 bytes are cached in `<cache_dir>/rooms/hybrid-atlas-v1.bin` keyed by
//!      manifest SHA-256 and checked with a trailing payload SHA-256.
//!
//! 2. **Tier A Instanced 3D Furniture Kits (`load_furniture_kits`)**:
//!    - 8 SHA-256 verified GLB kits (`0..8`: cafe_dining, retail_boutique, bar_lounge,
//!      tower_lobby, victorian_parlor, sf_apartment, fidi_office, market_deli).
//!    - Decodes embedded baseline JPEG / PNG PBR maps (`baseColor`, `normal`, `ORM`,
//!      and optional `emissive`) into GPU-ready RGBA8 `HybridKitTexture` buffers.
//!
//! When `hybrid-rooms-v1.provenance.json` is not present on disk, loaders return
//! `Ok(None)` cleanly so the renderer falls back to the procedural room atlas.

use anyhow::{Context, Result, anyhow, bail};
use glam::{Mat3, Mat4, Vec3};
use serde::Deserialize;
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::path::{Component, Path, PathBuf};
use std::sync::OnceLock;

/// Provenance manifest path relative to the repository root.
pub const PROVENANCE_REL: &str = "public/assets/interiors/hybrid-rooms-v1.provenance.json";
/// Bump whenever the cooked atlas layout, mip filter, or BC7 encoding changes.
pub const COOK_VERSION: u32 = 1;
/// Number of authored Tier B room themes in the atlas bank.
pub const HYBRID_ATLAS_ROOMS: u32 = 24;
/// Total 2D texture array layers (`2` per room: `c0/c1` and `n0/n1`).
pub const HYBRID_ATLAS_LAYERS: u32 = HYBRID_ATLAS_ROOMS * 2;
/// Full layer resolution in pixels (`512 x 512`, packed 2x2 quadrants of `256 x 256`).
pub const HYBRID_ATLAS_RES: u32 = 512;
/// Quadrant resolution in pixels (`256 x 256`).
pub const HYBRID_ATLAS_QUAD: u32 = 256;
/// Mip levels (`512, 256, 128, 64, 32, 16, 8`): stops at `4x4` per quadrant (1 BC7 block)
/// so neither mip downsampling nor BC7 compression ever blends across quadrant seams.
pub const HYBRID_ATLAS_MIPS: u32 = 7;
/// Number of Tier A instanced 3D furniture kit archetypes (`0..8`).
pub const HYBRID_KIT_COUNT: usize = 8;
/// Default normalized mid-room card depths (`0..1` along room depth).
pub const DEFAULT_CARD_DEPTHS: [f32; 3] = [0.14, 0.42, 0.72];

const CACHE_MAGIC: &[u8; 8] = b"EOHR0001";

fn default_card_depths() -> [f32; 3] {
    DEFAULT_CARD_DEPTHS
}

// ---------------------------------------------------------------------------
// Provenance manifest schema
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, Deserialize)]
pub struct HybridRoomsManifest {
    pub version: u32,
    #[serde(default)]
    pub generator: String,
    #[serde(default, rename = "scriptSha256")]
    pub script_sha256: String,
    #[serde(default)]
    pub blender: String,
    #[serde(default)]
    pub license: String,
    pub atlas: HybridAtlasMeta,
    #[serde(default)]
    pub kits: Vec<HybridKitEntry>,
    #[serde(default)]
    pub atlas_files: Vec<HybridAtlasFileEntry>,
}

#[derive(Clone, Debug, Deserialize)]
pub struct HybridAtlasMeta {
    pub rooms: u32,
    pub layer_size: u32,
    pub quadrant_size: u32,
    #[serde(default = "default_card_depths")]
    pub card_depths: [f32; 3],
    #[serde(default)]
    pub room_themes: Vec<HybridRoomTheme>,
}

#[derive(Clone, Debug, Deserialize)]
pub struct HybridRoomTheme {
    pub room: u32,
    pub name: String,
    #[serde(default)]
    pub category: String,
    #[serde(default)]
    pub kit_archetype: u8,
}

#[derive(Clone, Copy, Debug, Default, Deserialize, PartialEq)]
pub struct HybridKitBounds {
    pub min: [f32; 3],
    pub max: [f32; 3],
}

#[derive(Clone, Debug, Deserialize)]
pub struct HybridKitEntry {
    pub archetype: u8,
    pub name: String,
    pub path: String,
    #[serde(default)]
    pub bytes: u64,
    pub sha256: String,
    #[serde(default)]
    pub triangles: u32,
    #[serde(default)]
    pub bounds: HybridKitBounds,
    #[serde(default)]
    pub atlas_px: u32,
    #[serde(default)]
    pub tier_b_rooms: Vec<u8>,
}

#[derive(Clone, Debug, Deserialize)]
pub struct HybridAtlasFileEntry {
    pub room: u32,
    pub slot: String,
    #[serde(default)]
    pub color_space: String,
    pub path: String,
    #[serde(default)]
    pub bytes: u64,
    pub sha256: String,
}

// ---------------------------------------------------------------------------
// Public runtime asset types
// ---------------------------------------------------------------------------

/// Cooked Tier B dual-atlas texture arrays (`rm_atlas` sRGB + `rm_atlas_nrd` linear).
#[derive(Clone, Debug)]
pub struct HybridRoomAtlas {
    pub rooms: u32,
    pub layers: u32,
    pub res: u32,
    pub mips: u32,
    pub bc7: bool,
    pub card_depths: [f32; 3],
    /// `[layer][mip]` compressed BC7 (when `bc7`) or RGBA8 bytes for `rm_atlas` (sRGB).
    pub color_layers: Vec<Vec<Vec<u8>>>,
    /// `[layer][mip]` compressed BC7 (when `bc7`) or RGBA8 bytes for `rm_atlas_nrd` (linear).
    pub nrd_layers: Vec<Vec<Vec<u8>>>,
    pub from_cache: bool,
    pub ms: f64,
    pub manifest_sha256: String,
}

impl HybridRoomAtlas {
    pub fn total_bytes(&self) -> usize {
        self.color_layers
            .iter()
            .chain(self.nrd_layers.iter())
            .flat_map(|layer| layer.iter())
            .map(Vec::len)
            .sum()
    }
}

/// Decoded RGBA8 embedded texture from a Tier A furniture kit GLB.
#[derive(Clone, Debug)]
pub struct HybridKitTexture {
    pub width: u32,
    pub height: u32,
    pub rgba: Vec<u8>,
    pub srgb: bool,
}

/// PBR material definition of a Tier A furniture kit GLB.
#[derive(Clone, Debug)]
pub struct HybridKitMaterial {
    pub name: String,
    pub base_color: [f32; 4],
    pub roughness: f32,
    pub metallic: f32,
    pub emissive: [f32; 3],
    pub emissive_strength: f32,
    pub base_color_tex: Option<u32>,
    pub normal_tex: Option<u32>,
    pub orm_tex: Option<u32>,
    pub emissive_tex: Option<u32>,
}

/// Indexed primitive run grouped by material inside a `HybridKitMesh`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HybridKitPart {
    pub material: u32,
    pub first_index: u32,
    pub index_count: u32,
}

/// One loaded & verified Tier A instanced 3D furniture kit mesh.
#[derive(Clone, Debug)]
pub struct HybridKitMesh {
    pub archetype: u8,
    pub name: String,
    pub positions: Vec<[f32; 3]>,
    pub normals: Vec<[f32; 3]>,
    pub uvs: Vec<[f32; 2]>,
    pub colors: Vec<[u8; 4]>,
    pub indices: Vec<u32>,
    pub parts: Vec<HybridKitPart>,
    pub materials: Vec<HybridKitMaterial>,
    pub textures: Vec<HybridKitTexture>,
    pub min: [f32; 3],
    pub max: [f32; 3],
}

impl HybridKitMesh {
    /// Primary material (the first drawn part's material, or material 0).
    pub fn primary_material(&self) -> Option<&HybridKitMaterial> {
        let idx = self.parts.first().map(|p| p.material as usize).unwrap_or(0);
        self.materials.get(idx).or_else(|| self.materials.first())
    }

    /// `[base_color, normal, orm]` embedded textures for the primary material.
    pub fn primary_pbr_maps(&self) -> [Option<&HybridKitTexture>; 3] {
        let Some(m) = self.primary_material() else {
            return [None, None, None];
        };
        let get = |i: Option<u32>| i.and_then(|idx| self.textures.get(idx as usize));
        [get(m.base_color_tex), get(m.normal_tex), get(m.orm_tex)]
    }

    /// Optional sRGB emissive texture for glowing lamps/monitors/cases on the primary material.
    pub fn emissive_map(&self) -> Option<&HybridKitTexture> {
        let m = self.primary_material()?;
        m.emissive_tex.and_then(|idx| self.textures.get(idx as usize))
    }

    pub fn triangles(&self) -> usize {
        self.indices.len() / 3
    }
}

// ---------------------------------------------------------------------------
// Manifest discovery & SHA-256 verification
// ---------------------------------------------------------------------------

/// Path to `public/assets/interiors/hybrid-rooms-v1.provenance.json` under `repo_root`.
pub fn manifest_path(repo_root: &Path) -> PathBuf {
    repo_root.join(PROVENANCE_REL)
}

/// Whether the hybrid interiors provenance manifest is present under `repo_root`.
pub fn available(repo_root: &Path) -> bool {
    manifest_path(repo_root).is_file()
}

/// Parse `hybrid-rooms-v1.provenance.json`, or return `Ok(None)` if not present yet.
pub fn load_manifest(repo_root: &Path) -> Result<Option<HybridRoomsManifest>> {
    let p = manifest_path(repo_root);
    if !p.is_file() {
        return Ok(None);
    }
    let bytes = std::fs::read(&p).with_context(|| format!("reading {}", p.display()))?;
    let man: HybridRoomsManifest =
        serde_json::from_slice(&bytes).with_context(|| format!("parsing {}", p.display()))?;
    Ok(Some(man))
}

fn load_manifest_with_digest(repo_root: &Path) -> Result<Option<(HybridRoomsManifest, [u8; 32], String)>> {
    let p = manifest_path(repo_root);
    if !p.is_file() {
        return Ok(None);
    }
    let bytes = std::fs::read(&p).with_context(|| format!("reading {}", p.display()))?;
    let digest_arr: [u8; 32] = Sha256::digest(&bytes).into();
    let digest_hex = hex_lower(&digest_arr);
    let man: HybridRoomsManifest =
        serde_json::from_slice(&bytes).with_context(|| format!("parsing {}", p.display()))?;
    Ok(Some((man, digest_arr, digest_hex)))
}

pub(crate) fn hex_lower(bytes: &[u8]) -> String {
    let mut s = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        s.push_str(&format!("{b:02x}"));
    }
    s
}

fn resolve_manifest_path(repo_root: &Path, rel: &str) -> Result<PathBuf> {
    if rel.is_empty() {
        bail!("hybrid interiors manifest: empty asset path");
    }
    let p = Path::new(rel);
    if p.is_absolute() {
        bail!("hybrid interiors manifest: absolute asset path refused: {rel}");
    }
    for comp in p.components() {
        match comp {
            Component::Normal(_) | Component::CurDir => {}
            Component::ParentDir | Component::RootDir | Component::Prefix(_) => {
                bail!("hybrid interiors manifest: invalid relative path refused: {rel}");
            }
        }
    }
    Ok(repo_root.join(p))
}

fn validate_sha256_str(sha: &str, label: &str) -> Result<()> {
    if sha.len() != 64 || !sha.bytes().all(|b| b.is_ascii_hexdigit()) {
        bail!("{label}: invalid SHA-256 digest in manifest ({sha:?}); refused");
    }
    Ok(())
}

fn read_verified_file(repo_root: &Path, rel: &str, expected_bytes: u64, expected_sha256: &str) -> Result<Vec<u8>> {
    validate_sha256_str(expected_sha256, rel)?;
    let full = resolve_manifest_path(repo_root, rel)?;
    let bytes = std::fs::read(&full).with_context(|| format!("reading {}", full.display()))?;
    if expected_bytes > 0 && bytes.len() as u64 != expected_bytes {
        bail!(
            "{rel}: byte length mismatch ({} on disk, {expected_bytes} in manifest); refused",
            bytes.len()
        );
    }
    let got = crate::glb::sha256_hex(&bytes);
    if !got.eq_ignore_ascii_case(expected_sha256) {
        bail!("{rel}: SHA-256 mismatch ({got} on disk, {expected_sha256} in manifest); refused");
    }
    Ok(bytes)
}

// ---------------------------------------------------------------------------
// Image decoding (PNG RGBA8 + baseline JPEG)
// ---------------------------------------------------------------------------

pub(crate) fn decode_png_rgba(bytes: &[u8]) -> Result<(usize, usize, Vec<u8>)> {
    let mut dec = png::Decoder::new(std::io::Cursor::new(bytes));
    dec.set_transformations(png::Transformations::EXPAND | png::Transformations::STRIP_16);
    let mut reader = dec.read_info().context("png: header decode")?;
    let buf_len = reader.output_buffer_size().ok_or_else(|| anyhow!("png: unknown output buffer size"))?;
    let mut buf = vec![0u8; buf_len];
    let info = reader.next_frame(&mut buf).context("png: frame decode")?;
    let (w, h) = (info.width as usize, info.height as usize);
    if info.bit_depth != png::BitDepth::Eight {
        bail!("png: {:?} bit depth not supported", info.bit_depth);
    }
    let rgba = match info.color_type {
        png::ColorType::Rgba => buf[..w * h * 4].to_vec(),
        png::ColorType::Rgb => buf[..w * h * 3]
            .chunks_exact(3)
            .flat_map(|p| [p[0], p[1], p[2], 255])
            .collect(),
        png::ColorType::Grayscale => buf[..w * h].iter().flat_map(|&g| [g, g, g, 255]).collect(),
        png::ColorType::GrayscaleAlpha => buf[..w * h * 2]
            .chunks_exact(2)
            .flat_map(|p| [p[0], p[0], p[0], p[1]])
            .collect(),
        t => bail!("png: colour type {t:?} not supported"),
    };
    Ok((w, h, rgba))
}

pub(crate) fn decode_embedded_image_rgba(bytes: &[u8], mime_type: &str) -> Result<(u32, u32, Vec<u8>)> {
    let is_png = mime_type.eq_ignore_ascii_case("image/png") || bytes.starts_with(b"\x89PNG\r\n\x1a\n");
    let is_jpeg = mime_type.eq_ignore_ascii_case("image/jpeg")
        || mime_type.eq_ignore_ascii_case("image/jpg")
        || (bytes.len() >= 2 && bytes[0] == 0xFF && bytes[1] == 0xD8);
    if is_png {
        let (w, h, rgba) = decode_png_rgba(bytes)?;
        return Ok((w as u32, h as u32, rgba));
    }
    if is_jpeg {
        let (w, h, rgb) = crate::jpeg::decode_rgb(bytes)?;
        let mut rgba = Vec::with_capacity(w * h * 4);
        for p in rgb.chunks_exact(3) {
            rgba.extend_from_slice(&[p[0], p[1], p[2], 255]);
        }
        return Ok((w as u32, h as u32, rgba));
    }
    bail!("glb: unsupported embedded image mime={mime_type:?}");
}

// ---------------------------------------------------------------------------
// Per-quadrant mipmap generation & BC7 cooking (Tier B dual atlas)
// ---------------------------------------------------------------------------

pub(crate) fn srgb_to_linear_lut() -> &'static [f32; 256] {
    static LUT: OnceLock<[f32; 256]> = OnceLock::new();
    LUT.get_or_init(|| {
        let mut t = [0.0f32; 256];
        for (i, slot) in t.iter_mut().enumerate() {
            let c = i as f32 / 255.0;
            *slot = if c <= 0.04045 { c / 12.92 } else { ((c + 0.055) / 1.055).powf(2.4) };
        }
        t
    })
}

#[inline]
fn linear_to_srgb_u8(c: f32) -> u8 {
    let c = c.clamp(0.0, 1.0);
    let s = if c <= 0.0031308 { c * 12.92 } else { 1.055 * c.powf(1.0 / 2.4) - 0.055 };
    (s.clamp(0.0, 1.0) * 255.0).round() as u8
}

#[inline]
fn f32_to_u8(v: f32) -> u8 {
    (v.clamp(0.0, 1.0) * 255.0).round() as u8
}

fn extract_quadrant(layer_rgba: &[u8], res: usize, qx: usize, qy: usize) -> Vec<u8> {
    let q = res / 2;
    let ox = qx * q;
    let oy = qy * q;
    let mut out = vec![0u8; q * q * 4];
    for y in 0..q {
        let src_row = ((oy + y) * res + ox) * 4;
        let dst_row = y * q * 4;
        out[dst_row..dst_row + q * 4].copy_from_slice(&layer_rgba[src_row..src_row + q * 4]);
    }
    out
}

fn blit_quadrant(dst: &mut [u8], dst_res: usize, qx: usize, qy: usize, quad: &[u8], q: usize) {
    let ox = qx * q;
    let oy = qy * q;
    for y in 0..q {
        let src_row = y * q * 4;
        let dst_row = ((oy + y) * dst_res + ox) * 4;
        dst[dst_row..dst_row + q * 4].copy_from_slice(&quad[src_row..src_row + q * 4]);
    }
}

/// Build an independent mip chain for a single sRGB color quadrant (`q x q`, downsampled `mips - 1` times).
///
/// When `alpha_weighted` is true (card quadrants), RGB is averaged in linear light weighted by
/// child alpha (`sum(rgb_lin * a) / sum(a)` when `sum(a) > 1e-4`, falling back to unweighted dilated
/// RGB when all 4 children are transparent). This eliminates dark fringe halos around thin furniture
/// and curtain silhouettes while keeping straight (unpremultiplied) RGB for GPU bilinear filtering.
pub(crate) fn build_color_quad_mips(quad_rgba: &[u8], q: usize, mips: usize, alpha_weighted: bool) -> (Vec<Vec<u8>>, Vec<Vec<f32>>) {
    let lut = srgb_to_linear_lut();
    let mut rgba_chain = Vec::with_capacity(mips);
    let mut alpha_chain = Vec::with_capacity(mips);

    // Mip 0 stays bit-exact with the source PNG quadrant.
    rgba_chain.push(quad_rgba.to_vec());
    let mut cur_f = Vec::with_capacity(q * q);
    let mut cur_a = Vec::with_capacity(q * q);
    for px in quad_rgba.chunks_exact(4) {
        let a = px[3] as f32 / 255.0;
        cur_f.push([lut[px[0] as usize], lut[px[1] as usize], lut[px[2] as usize], a]);
        cur_a.push(a);
    }
    alpha_chain.push(cur_a);

    let mut cur_q = q;
    for _ in 1..mips {
        let next_q = cur_q / 2;
        let mut next_f = Vec::with_capacity(next_q * next_q);
        let mut next_a = Vec::with_capacity(next_q * next_q);
        let mut next_u8 = Vec::with_capacity(next_q * next_q * 4);
        for y in 0..next_q {
            for x in 0..next_q {
                let p00 = cur_f[(2 * y) * cur_q + (2 * x)];
                let p10 = cur_f[(2 * y) * cur_q + (2 * x + 1)];
                let p01 = cur_f[(2 * y + 1) * cur_q + (2 * x)];
                let p11 = cur_f[(2 * y + 1) * cur_q + (2 * x + 1)];
                let a_sum = p00[3] + p10[3] + p01[3] + p11[3];
                let a_out = a_sum * 0.25;
                let rgb = if alpha_weighted && a_sum > 1e-4 {
                    let inv = 1.0 / a_sum;
                    [
                        (p00[0] * p00[3] + p10[0] * p10[3] + p01[0] * p01[3] + p11[0] * p11[3]) * inv,
                        (p00[1] * p00[3] + p10[1] * p10[3] + p01[1] * p01[3] + p11[1] * p11[3]) * inv,
                        (p00[2] * p00[3] + p10[2] * p10[3] + p01[2] * p01[3] + p11[2] * p11[3]) * inv,
                    ]
                } else {
                    [
                        (p00[0] + p10[0] + p01[0] + p11[0]) * 0.25,
                        (p00[1] + p10[1] + p01[1] + p11[1]) * 0.25,
                        (p00[2] + p10[2] + p01[2] + p11[2]) * 0.25,
                    ]
                };
                next_f.push([rgb[0], rgb[1], rgb[2], a_out]);
                next_a.push(a_out);
                next_u8.extend_from_slice(&[
                    linear_to_srgb_u8(rgb[0]),
                    linear_to_srgb_u8(rgb[1]),
                    linear_to_srgb_u8(rgb[2]),
                    f32_to_u8(a_out),
                ]);
            }
        }
        rgba_chain.push(next_u8);
        alpha_chain.push(next_a);
        cur_f = next_f;
        cur_q = next_q;
    }

    (rgba_chain, alpha_chain)
}

#[inline]
fn normalize_tangent_normal(nx: f32, ny: f32, nz: f32) -> [f32; 3] {
    let nz = nz.max(0.0);
    let len = (nx * nx + ny * ny + nz * nz).sqrt();
    if len > 1e-6 {
        [nx / len, ny / len, nz / len]
    } else {
        [0.0, 0.0, 1.0]
    }
}

/// Build an independent mip chain for a single linear NRD quadrant (`RG=normal xy`, `B=roughness`, `A=night_lm/card_emit`).
///
/// Reconstructs 3D unit normals `(nx, ny, nz)` before averaging and renormalizing at each mip.
/// For card quadrants (`card_alpha_chain = Some(...)`), weights normal, roughness, and card emission
/// by the corresponding `c1` card alpha so transparent border pixels never corrupt silhouette shading.
pub(crate) fn build_nrd_quad_mips(quad_rgba: &[u8], q: usize, mips: usize, card_alpha_chain: Option<&[Vec<f32>]>) -> Vec<Vec<u8>> {
    let mut rgba_chain = Vec::with_capacity(mips);
    rgba_chain.push(quad_rgba.to_vec());

    // Float state: [nx, ny, nz, rough, a_chan]
    let mut cur_f = Vec::with_capacity(q * q);
    for px in quad_rgba.chunks_exact(4) {
        let nx = (px[0] as f32 / 255.0) * 2.0 - 1.0;
        let ny = (px[1] as f32 / 255.0) * 2.0 - 1.0;
        let nz = (1.0 - nx * nx - ny * ny).max(0.0).sqrt();
        let n = normalize_tangent_normal(nx, ny, nz);
        cur_f.push([n[0], n[1], n[2], px[2] as f32 / 255.0, px[3] as f32 / 255.0]);
    }

    let mut cur_q = q;
    for level in 1..mips {
        let next_q = cur_q / 2;
        let prev_alpha = card_alpha_chain.map(|c| &c[level - 1]);
        let mut next_f = Vec::with_capacity(next_q * next_q);
        let mut next_u8 = Vec::with_capacity(next_q * next_q * 4);
        for y in 0..next_q {
            for x in 0..next_q {
                let i00 = (2 * y) * cur_q + (2 * x);
                let i10 = (2 * y) * cur_q + (2 * x + 1);
                let i01 = (2 * y + 1) * cur_q + (2 * x);
                let i11 = (2 * y + 1) * cur_q + (2 * x + 1);
                let p00 = cur_f[i00];
                let p10 = cur_f[i10];
                let p01 = cur_f[i01];
                let p11 = cur_f[i11];
                let weights = prev_alpha.map(|a| [a[i00], a[i10], a[i01], a[i11]]);
                let w_sum = weights.map(|w| w[0] + w[1] + w[2] + w[3]).unwrap_or(0.0);
                let (n, rough, a_out) = if let (Some(w), true) = (weights, w_sum > 1e-4) {
                    let inv = 1.0 / w_sum;
                    let nx = p00[0] * w[0] + p10[0] * w[1] + p01[0] * w[2] + p11[0] * w[3];
                    let ny = p00[1] * w[0] + p10[1] * w[1] + p01[1] * w[2] + p11[1] * w[3];
                    let nz = p00[2] * w[0] + p10[2] * w[1] + p01[2] * w[2] + p11[2] * w[3];
                    let r = (p00[3] * w[0] + p10[3] * w[1] + p01[3] * w[2] + p11[3] * w[3]) * inv;
                    let a = (p00[4] * w[0] + p10[4] * w[1] + p01[4] * w[2] + p11[4] * w[3]) * inv;
                    (normalize_tangent_normal(nx, ny, nz), r, a)
                } else {
                    let nx = p00[0] + p10[0] + p01[0] + p11[0];
                    let ny = p00[1] + p10[1] + p01[1] + p11[1];
                    let nz = p00[2] + p10[2] + p01[2] + p11[2];
                    let r = (p00[3] + p10[3] + p01[3] + p11[3]) * 0.25;
                    let a = (p00[4] + p10[4] + p01[4] + p11[4]) * 0.25;
                    (normalize_tangent_normal(nx, ny, nz), r, a)
                };
                next_f.push([n[0], n[1], n[2], rough, a_out]);
                next_u8.extend_from_slice(&[
                    f32_to_u8(n[0] * 0.5 + 0.5),
                    f32_to_u8(n[1] * 0.5 + 0.5),
                    f32_to_u8(rough),
                    f32_to_u8(a_out),
                ]);
            }
        }
        rgba_chain.push(next_u8);
        cur_f = next_f;
        cur_q = next_q;
    }

    rgba_chain
}

/// Assemble 4 independently-mipped quadrants back into `mips` full layers (`res >> m`), optionally BC7-encoding each mip.
fn assemble_quadrant_layers(quads: [&[Vec<u8>]; 4], res: usize, mips: usize, bc7: bool) -> Vec<Vec<u8>> {
    let mut out = Vec::with_capacity(mips);
    let coords = [(0usize, 0usize), (1, 0), (0, 1), (1, 1)];
    for m in 0..mips {
        let mr = res >> m;
        let mq = mr / 2;
        let mut rgba = vec![0u8; mr * mr * 4];
        for (qi, &(qx, qy)) in coords.iter().enumerate() {
            blit_quadrant(&mut rgba, mr, qx, qy, &quads[qi][m], mq);
        }
        if bc7 {
            out.push(crate::bc::bc7_rgba(&rgba, mr as u32, mr as u32));
        } else {
            out.push(rgba);
        }
    }
    out
}

/// Build strictly per-quadrant mip chains for one room's four `512x512` RGBA8 sheets (`c0, c1, n0, n1`).
///
/// Quadrant order is `[Q00=(0,0), Q10=(1,0), Q01=(0,1), Q11=(1,1)]`:
/// - `c0`/`n0`: Back, Left, Right, Ceiling (all opaque walls).
/// - `c1`/`n1`: Floor (opaque), Card 0, Card 1, Card 2 (alpha-weighted).
pub fn cook_room_layers(
    c0_rgba: &[u8],
    c1_rgba: &[u8],
    n0_rgba: &[u8],
    n1_rgba: &[u8],
    res: u32,
    mips: u32,
    bc7: bool,
) -> Result<([Vec<Vec<u8>>; 2], [Vec<Vec<u8>>; 2])> {
    let res_u = res as usize;
    let mips_u = mips as usize;
    let expected = res_u * res_u * 4;
    if c0_rgba.len() != expected || c1_rgba.len() != expected || n0_rgba.len() != expected || n1_rgba.len() != expected {
        bail!("cook_room_layers: expected {expected} RGBA8 bytes per {res}x{res} layer");
    }
    if res_u < 8 || !res_u.is_power_of_two() || mips_u == 0 || (res_u >> (mips_u - 1)) < 8 {
        bail!("cook_room_layers: invalid res={res} / mips={mips} (min quadrant size must be >= 4x4)");
    }
    let q = res_u / 2;
    let coords = [(0usize, 0usize), (1, 0), (0, 1), (1, 1)];

    // c0: 4 opaque wall quadrants (back, left, right, ceiling)
    let mut c0_q: [Vec<Vec<u8>>; 4] = [vec![], vec![], vec![], vec![]];
    for (qi, &(qx, qy)) in coords.iter().enumerate() {
        let quad = extract_quadrant(c0_rgba, res_u, qx, qy);
        let (mc, _) = build_color_quad_mips(&quad, q, mips_u, false);
        c0_q[qi] = mc;
    }

    // c1: Q00 floor (opaque) + Q10/Q01/Q11 cards 0/1/2 (alpha-weighted)
    let mut c1_q: [Vec<Vec<u8>>; 4] = [vec![], vec![], vec![], vec![]];
    let mut c1_alphas: [Vec<Vec<f32>>; 4] = [vec![], vec![], vec![], vec![]];
    for (qi, &(qx, qy)) in coords.iter().enumerate() {
        let quad = extract_quadrant(c1_rgba, res_u, qx, qy);
        let alpha_weighted = qi > 0;
        let (mc, ma) = build_color_quad_mips(&quad, q, mips_u, alpha_weighted);
        c1_q[qi] = mc;
        c1_alphas[qi] = ma;
    }

    // n0: 4 opaque wall normal/rough/night_lm quadrants
    let mut n0_q: [Vec<Vec<u8>>; 4] = [vec![], vec![], vec![], vec![]];
    for (qi, &(qx, qy)) in coords.iter().enumerate() {
        let quad = extract_quadrant(n0_rgba, res_u, qx, qy);
        n0_q[qi] = build_nrd_quad_mips(&quad, q, mips_u, None);
    }

    // n1: Q00 floor (opaque) + Q10/Q01/Q11 cards 0/1/2 (alpha-weighted by matching c1 card alpha)
    let mut n1_q: [Vec<Vec<u8>>; 4] = [vec![], vec![], vec![], vec![]];
    for (qi, &(qx, qy)) in coords.iter().enumerate() {
        let quad = extract_quadrant(n1_rgba, res_u, qx, qy);
        let alpha_ref = if qi > 0 { Some(c1_alphas[qi].as_slice()) } else { None };
        n1_q[qi] = build_nrd_quad_mips(&quad, q, mips_u, alpha_ref);
    }

    let c0_mips = assemble_quadrant_layers([&c0_q[0], &c0_q[1], &c0_q[2], &c0_q[3]], res_u, mips_u, bc7);
    let c1_mips = assemble_quadrant_layers([&c1_q[0], &c1_q[1], &c1_q[2], &c1_q[3]], res_u, mips_u, bc7);
    let n0_mips = assemble_quadrant_layers([&n0_q[0], &n0_q[1], &n0_q[2], &n0_q[3]], res_u, mips_u, bc7);
    let n1_mips = assemble_quadrant_layers([&n1_q[0], &n1_q[1], &n1_q[2], &n1_q[3]], res_u, mips_u, bc7);

    Ok(([c0_mips, c1_mips], [n0_mips, n1_mips]))
}

// ---------------------------------------------------------------------------
// Binary atlas cache (`native/cache/rooms/hybrid-atlas-v1.bin`)
// ---------------------------------------------------------------------------

pub(crate) fn expected_mip_bytes(res: u32, mip: u32, bc7: bool) -> usize {
    let r = res >> mip;
    if bc7 {
        crate::bc::bc7_bytes(r, r)
    } else {
        (r as usize) * (r as usize) * 4
    }
}

fn encode_atlas_cache(atlas: &HybridRoomAtlas, manifest_digest: &[u8; 32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(128 + atlas.total_bytes() + 32);
    out.extend_from_slice(CACHE_MAGIC);
    out.extend_from_slice(&COOK_VERSION.to_le_bytes());
    out.extend_from_slice(&atlas.rooms.to_le_bytes());
    out.extend_from_slice(&atlas.res.to_le_bytes());
    out.extend_from_slice(&atlas.mips.to_le_bytes());
    out.extend_from_slice(&(u32::from(atlas.bc7)).to_le_bytes());
    out.extend_from_slice(manifest_digest);
    for d in atlas.card_depths {
        out.extend_from_slice(&d.to_le_bytes());
    }
    for bank in [&atlas.color_layers, &atlas.nrd_layers] {
        for layer in bank {
            for mip in layer {
                out.extend_from_slice(&(mip.len() as u32).to_le_bytes());
                out.extend_from_slice(mip);
            }
        }
    }
    let digest = Sha256::digest(&out);
    out.extend_from_slice(&digest);
    out
}

fn decode_atlas_cache(
    bytes: &[u8],
    expected_rooms: u32,
    expected_res: u32,
    expected_mips: u32,
    expected_bc7: bool,
    expected_manifest_digest: &[u8; 32],
    expected_card_depths: [f32; 3],
    manifest_sha256: String,
) -> Option<HybridRoomAtlas> {
    let header_len = 8 + 5 * 4 + 32 + 3 * 4;
    if bytes.len() < header_len + 32 || &bytes[..8] != CACHE_MAGIC {
        return None;
    }
    let (body, digest) = bytes.split_at(bytes.len() - 32);
    if Sha256::digest(body).as_slice() != digest {
        return None;
    }
    let mut at = 8usize;
    let read_u32 = |at: &mut usize| -> Option<u32> {
        let v = u32::from_le_bytes(body.get(*at..*at + 4)?.try_into().ok()?);
        *at += 4;
        Some(v)
    };
    let ver = read_u32(&mut at)?;
    let rooms = read_u32(&mut at)?;
    let res = read_u32(&mut at)?;
    let mips = read_u32(&mut at)?;
    let bc7_flag = read_u32(&mut at)?;
    if ver != COOK_VERSION
        || rooms != expected_rooms
        || res != expected_res
        || mips != expected_mips
        || bc7_flag != u32::from(expected_bc7)
    {
        return None;
    }
    if body.get(at..at + 32)? != expected_manifest_digest {
        return None;
    }
    at += 32;
    let mut card_depths = [0.0f32; 3];
    for d in &mut card_depths {
        *d = f32::from_le_bytes(body.get(at..at + 4)?.try_into().ok()?);
        at += 4;
    }
    if card_depths != expected_card_depths {
        return None;
    }

    let layers = rooms * 2;
    let mut banks: [Vec<Vec<Vec<u8>>>; 2] = [Vec::with_capacity(layers as usize), Vec::with_capacity(layers as usize)];
    for bank in &mut banks {
        for _ in 0..layers {
            let mut layer = Vec::with_capacity(mips as usize);
            for m in 0..mips {
                let len = read_u32(&mut at)? as usize;
                if len != expected_mip_bytes(res, m, expected_bc7) {
                    return None;
                }
                layer.push(body.get(at..at + len)?.to_vec());
                at += len;
            }
            bank.push(layer);
        }
    }
    if at != body.len() {
        return None;
    }
    let [color_layers, nrd_layers] = banks;
    Some(HybridRoomAtlas {
        rooms,
        layers,
        res,
        mips,
        bc7: expected_bc7,
        card_depths,
        color_layers,
        nrd_layers,
        from_cache: true,
        ms: 0.0,
        manifest_sha256,
    })
}

fn collect_room_atlas_entries<'a>(man: &'a HybridRoomsManifest, layer_size: u32) -> Result<Vec<[&'a HybridAtlasFileEntry; 4]>> {
    let quadrant_size = layer_size / 2;
    if man.version != 1 {
        bail!("hybrid rooms manifest: unsupported version {} (expected 1)", man.version);
    }
    if man.atlas.rooms != HYBRID_ATLAS_ROOMS {
        bail!(
            "hybrid rooms manifest: atlas.rooms={} (expected {HYBRID_ATLAS_ROOMS})",
            man.atlas.rooms
        );
    }
    if man.atlas.layer_size != layer_size || man.atlas.quadrant_size != quadrant_size {
        bail!(
            "hybrid rooms manifest: atlas size {} / quadrant {} (expected {layer_size} / {quadrant_size})",
            man.atlas.layer_size,
            man.atlas.quadrant_size
        );
    }
    let rooms = man.atlas.rooms as usize;
    let mut slots: Vec<[Option<&HybridAtlasFileEntry>; 4]> = vec![[None; 4]; rooms];
    for entry in &man.atlas_files {
        let r = entry.room as usize;
        if r >= rooms {
            bail!("hybrid rooms manifest: atlas file room {} out of range 0..{rooms}", entry.room);
        }
        let si = match entry.slot.as_str() {
            "c0" => 0,
            "c1" => 1,
            "n0" => 2,
            "n1" => 3,
            other => bail!("hybrid rooms manifest: unknown atlas slot {other:?} for room {r}"),
        };
        if slots[r][si].is_some() {
            bail!("hybrid rooms manifest: duplicate atlas slot {} for room {r}", entry.slot);
        }
        slots[r][si] = Some(entry);
    }
    let mut out = Vec::with_capacity(rooms);
    let names = ["c0", "c1", "n0", "n1"];
    for (r, row) in slots.into_iter().enumerate() {
        let mut arr = Vec::with_capacity(4);
        for (si, item) in row.into_iter().enumerate() {
            let e = item.ok_or_else(|| anyhow!("hybrid rooms manifest: missing atlas slot {} for room {r}", names[si]))?;
            arr.push(e);
        }
        out.push([arr[0], arr[1], arr[2], arr[3]]);
    }
    Ok(out)
}

fn verify_all_atlas_files(repo_root: &Path, entries: &[[&HybridAtlasFileEntry; 4]]) -> Result<()> {
    let flat: Vec<&HybridAtlasFileEntry> = entries.iter().flat_map(|row| row.iter().copied()).collect();
    let workers = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .min(flat.len().max(1));
    let chunk_size = flat.len().div_ceil(workers);
    std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(workers);
        for chunk in flat.chunks(chunk_size) {
            handles.push(scope.spawn(move || -> Result<()> {
                for e in chunk {
                    let _ = read_verified_file(repo_root, &e.path, e.bytes, &e.sha256)?;
                }
                Ok(())
            }));
        }
        for h in handles {
            h.join().map_err(|_| anyhow!("hybrid atlas verification worker panicked"))??;
        }
        Ok(())
    })
}

fn cache_file_path(cache_dir: &Path, bc7: bool) -> PathBuf {
    let name = if bc7 {
        "hybrid-atlas-v1.bin"
    } else {
        "hybrid-atlas-v1-rgba8.bin"
    };
    cache_dir.join("rooms").join(name)
}

pub(crate) fn write_cache_atomic(path: &Path, bytes: &[u8]) {
    let Some(parent) = path.parent() else { return };
    if std::fs::create_dir_all(parent).is_err() {
        return;
    }
    let pid = std::process::id();
    let nonce = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let tmp = parent.join(format!(
        ".{}.{pid}.{nonce}.tmp",
        path.file_name().and_then(|s| s.to_str()).unwrap_or("hybrid-atlas")
    ));
    if std::fs::write(&tmp, bytes).is_ok() {
        if std::fs::rename(&tmp, path).is_err() {
            let _ = std::fs::remove_file(&tmp);
        }
    }
}

/// Load and SHA-256 verify the Tier B dual room atlas (`rm_atlas` + `rm_atlas_nrd`),
/// cooking per-quadrant mips and BC7 blocks (when `bc7 == true`) into `<cache_dir>/rooms/hybrid-atlas-v1.bin`.
///
/// Returns `Ok(None)` cleanly if `public/assets/interiors/hybrid-rooms-v1.provenance.json` does not exist.
/// Returns `Err` if the manifest exists but any referenced PNG is missing, wrong-sized, or SHA-256 mismatched.
pub fn load_atlas_cached(
    repo_root: &Path,
    cache_dir: Option<&Path>,
    bc7: bool,
) -> Result<Option<HybridRoomAtlas>> {
    let Some((man, manifest_digest, manifest_sha256)) = load_manifest_with_digest(repo_root)? else {
        return Ok(None);
    };
    load_atlas_set(repo_root, &man, (manifest_digest, manifest_sha256), HYBRID_ATLAS_RES, cache_dir.map(|d| cache_file_path(d, bc7)), bc7).map(Some)
}

/// The rooms of a parsed manifest (`digest`: its SHA-256), `res` pixels a layer, their files under `repo_root`.
pub(crate) fn load_atlas_set(
    repo_root: &Path,
    man: &HybridRoomsManifest,
    digest: ([u8; 32], String),
    res: u32,
    cache_path: Option<PathBuf>,
    bc7: bool,
) -> Result<HybridRoomAtlas> {
    let t = std::time::Instant::now();
    let (manifest_digest, manifest_sha256) = digest;
    let entries = collect_room_atlas_entries(man, res)?;
    let rooms = man.atlas.rooms;
    let mips = res.ilog2() - 2; // down to 8 px, a block to each quadrant
    let card_depths = man.atlas.card_depths;

    if let Some(cp) = &cache_path {
        if let Ok(raw) = std::fs::read(cp) {
            if let Some(mut cached) = decode_atlas_cache(
                &raw,
                rooms,
                res,
                mips,
                bc7,
                &manifest_digest,
                card_depths,
                manifest_sha256.clone(),
            ) {
                // Still verify every source PNG digest so drifted/corrupted shipped files are refused.
                verify_all_atlas_files(repo_root, &entries)?;
                cached.ms = t.elapsed().as_secs_f64() * 1e3;
                return Ok(cached);
            }
        }
    }

    // Cold cook across available CPU threads.
    let workers = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .min(entries.len().max(1));
    let chunk_size = entries.len().div_ceil(workers);
    type RoomCooked = (usize, [Vec<Vec<u8>>; 2], [Vec<Vec<u8>>; 2]);
    let mut cooked_rooms: Vec<Option<([Vec<Vec<u8>>; 2], [Vec<Vec<u8>>; 2])>> = (0..entries.len()).map(|_| None).collect();

    std::thread::scope(|scope| -> Result<()> {
        let mut handles = Vec::with_capacity(workers);
        for (chunk_idx, chunk) in entries.chunks(chunk_size).enumerate() {
            let start_room = chunk_idx * chunk_size;
            handles.push(scope.spawn(move || -> Result<Vec<RoomCooked>> {
                let mut local = Vec::with_capacity(chunk.len());
                for (offset, row) in chunk.iter().enumerate() {
                    let room_idx = start_room + offset;
                    let decode_slot = |entry: &HybridAtlasFileEntry| -> Result<Vec<u8>> {
                        let png_bytes = read_verified_file(repo_root, &entry.path, entry.bytes, &entry.sha256)?;
                        let (w, h, rgba) = decode_png_rgba(&png_bytes)
                            .with_context(|| format!("decoding {}", entry.path))?;
                        if w != res as usize || h != res as usize {
                            bail!(
                                "{}: dimensions {w}x{h} do not match manifest {res}x{res}",
                                entry.path
                            );
                        }
                        Ok(rgba)
                    };
                    let c0 = decode_slot(row[0])?;
                    let c1 = decode_slot(row[1])?;
                    let n0 = decode_slot(row[2])?;
                    let n1 = decode_slot(row[3])?;
                    let (colors, nrds) = cook_room_layers(&c0, &c1, &n0, &n1, res, mips, bc7)?;
                    local.push((room_idx, colors, nrds));
                }
                Ok(local)
            }));
        }
        for h in handles {
            let batch = h.join().map_err(|_| anyhow!("hybrid atlas cook worker panicked"))??;
            for (room_idx, colors, nrds) in batch {
                cooked_rooms[room_idx] = Some((colors, nrds));
            }
        }
        Ok(())
    })?;

    let layers = rooms * 2;
    let mut color_layers = Vec::with_capacity(layers as usize);
    let mut nrd_layers = Vec::with_capacity(layers as usize);
    for slot in cooked_rooms {
        let ([c0, c1], [n0, n1]) = slot.ok_or_else(|| anyhow!("hybrid atlas cook missing room output"))?;
        color_layers.push(c0);
        color_layers.push(c1);
        nrd_layers.push(n0);
        nrd_layers.push(n1);
    }

    let atlas = HybridRoomAtlas {
        rooms,
        layers,
        res,
        mips,
        bc7,
        card_depths,
        color_layers,
        nrd_layers,
        from_cache: false,
        ms: t.elapsed().as_secs_f64() * 1e3,
        manifest_sha256,
    };
    if let Some(cp) = &cache_path {
        write_cache_atomic(cp, &encode_atlas_cache(&atlas, &manifest_digest));
    }
    Ok(atlas)
}

// ---------------------------------------------------------------------------
// Tier A 8 Furniture Kit GLB Loader
// ---------------------------------------------------------------------------

/// Decode one verified Tier A furniture kit GLB into GPU-ready geometry + decoded embedded RGBA8 textures.
pub fn decode_kit_glb(bytes: &[u8], archetype: u8, name: &str) -> Result<HybridKitMesh> {
    let gltf = gltf::Gltf::from_slice(bytes).with_context(|| format!("parsing kit glb {name}"))?;
    let blob = gltf.blob.as_deref();
    let doc = &gltf.document;

    // Decode embedded images on demand, deduplicating by (image_index, srgb).
    let mut image_slot: HashMap<(usize, bool), u32> = HashMap::new();
    let mut textures: Vec<HybridKitTexture> = Vec::new();
    let mut load_tex = |tex: gltf::Texture<'_>, srgb: bool| -> Result<u32> {
        let img = tex.source();
        let key = (img.index(), srgb);
        if let Some(&existing) = image_slot.get(&key) {
            return Ok(existing);
        }
        let raw = match img.source() {
            gltf::image::Source::View { view, mime_type } => {
                if !matches!(view.buffer().source(), gltf::buffer::Source::Bin) {
                    bail!("kit {name}: external buffer image refused");
                }
                let bin = blob.ok_or_else(|| anyhow!("kit {name}: missing GLB binary chunk"))?;
                let start = view.offset();
                let end = start.checked_add(view.length()).ok_or_else(|| anyhow!("kit {name}: image view overflow"))?;
                let slice = bin
                    .get(start..end)
                    .ok_or_else(|| anyhow!("kit {name}: image bufferView out of range"))?;
                decode_embedded_image_rgba(slice, mime_type)?
            }
            gltf::image::Source::Uri { uri, .. } => {
                bail!("kit {name}: external URI image {uri:?} refused (must be embedded in GLB)");
            }
        };
        let idx = textures.len() as u32;
        textures.push(HybridKitTexture {
            width: raw.0,
            height: raw.1,
            rgba: raw.2,
            srgb,
        });
        image_slot.insert(key, idx);
        Ok(idx)
    };

    let mut materials: Vec<HybridKitMaterial> = Vec::new();
    for m in doc.materials() {
        let pbr = m.pbr_metallic_roughness();
        let base_color_tex = match pbr.base_color_texture() {
            Some(info) => Some(load_tex(info.texture(), true)?),
            None => None,
        };
        let normal_tex = match m.normal_texture() {
            Some(info) => Some(load_tex(info.texture(), false)?),
            None => None,
        };
        let orm_tex = match pbr.metallic_roughness_texture() {
            Some(info) => Some(load_tex(info.texture(), false)?),
            None => match m.occlusion_texture() {
                Some(info) => Some(load_tex(info.texture(), false)?),
                None => None,
            },
        };
        let emissive_tex = match m.emissive_texture() {
            Some(info) => Some(load_tex(info.texture(), true)?),
            None => None,
        };
        materials.push(HybridKitMaterial {
            name: m.name().unwrap_or_default().to_string(),
            base_color: pbr.base_color_factor(),
            roughness: pbr.roughness_factor(),
            metallic: pbr.metallic_factor(),
            emissive: m.emissive_factor(),
            emissive_strength: m.emissive_strength().unwrap_or(1.0),
            base_color_tex,
            normal_tex,
            orm_tex,
            emissive_tex,
        });
    }

    let default_mat_idx = materials.len() as u32;
    let mut used_default = false;
    let mut positions: Vec<[f32; 3]> = Vec::new();
    let mut normals: Vec<[f32; 3]> = Vec::new();
    let mut uvs: Vec<[f32; 2]> = Vec::new();
    let mut colors: Vec<[u8; 4]> = Vec::new();
    let mut prim_runs: Vec<(u32, Vec<u32>)> = Vec::new();

    if let Some(scene) = doc.default_scene().or_else(|| doc.scenes().next()) {
        let mut stack: Vec<(gltf::Node<'_>, Mat4)> = scene.nodes().map(|n| (n, Mat4::IDENTITY)).collect();
        while let Some((node, parent)) = stack.pop() {
            let world = parent * Mat4::from_cols_array_2d(&node.transform().matrix());
            for child in node.children() {
                stack.push((child, world));
            }
            if node.name().is_some_and(|n| n.starts_with("shadow-proxy")) {
                continue;
            }
            let Some(mesh) = node.mesh() else { continue };
            let m3 = Mat3::from_mat4(world);
            let det = m3.determinant();
            let normal_m = if det.abs() > 1e-12 {
                m3.inverse().transpose()
            } else {
                Mat3::IDENTITY
            };
            let flip_winding = det < 0.0;

            for p in mesh.primitives() {
                if p.mode() != gltf::mesh::Mode::Triangles {
                    bail!("kit {name}: unsupported primitive mode {:?} (triangles only)", p.mode());
                }
                let reader = p.reader(|b| match b.source() {
                    gltf::buffer::Source::Bin => blob,
                    gltf::buffer::Source::Uri(_) => None,
                });
                let pos: Vec<[f32; 3]> = reader
                    .read_positions()
                    .ok_or_else(|| anyhow!("kit {name}: primitive missing POSITION"))?
                    .collect();
                let nrm: Option<Vec<[f32; 3]>> = reader.read_normals().map(|it| it.collect());
                let tc0: Option<Vec<[f32; 2]>> = reader.read_tex_coords(0).map(|it| it.into_f32().collect());
                let col0: Option<Vec<[u8; 4]>> = reader.read_colors(0).map(|it| it.into_rgba_u8().collect());
                let base = positions.len() as u32;

                for i in 0..pos.len() {
                    let wp = world.transform_point3(Vec3::from(pos[i]));
                    positions.push(wp.to_array());
                    let wn = nrm
                        .as_ref()
                        .and_then(|v| v.get(i))
                        .map(|n| (normal_m * Vec3::from(*n)).normalize_or(Vec3::Y))
                        .unwrap_or(Vec3::Y);
                    normals.push(wn.to_array());
                    uvs.push(tc0.as_ref().and_then(|v| v.get(i).copied()).unwrap_or([0.0, 0.0]));
                    colors.push(col0.as_ref().and_then(|v| v.get(i).copied()).unwrap_or([255, 255, 255, 255]));
                }

                let mut idx: Vec<u32> = match reader.read_indices() {
                    Some(ix) => ix.into_u32().map(|i| i + base).collect(),
                    None => (0..pos.len() as u32).map(|i| i + base).collect(),
                };
                if flip_winding {
                    for tri in idx.chunks_exact_mut(3) {
                        tri.swap(1, 2);
                    }
                }
                if nrm.is_none() {
                    // Synthesize smooth area-weighted vertex normals if the mesh omitted NORMAL.
                    let mut acc = vec![Vec3::ZERO; pos.len()];
                    for tri in idx.chunks_exact(3) {
                        let a = Vec3::from(positions[tri[0] as usize]);
                        let b = Vec3::from(positions[tri[1] as usize]);
                        let c = Vec3::from(positions[tri[2] as usize]);
                        let fnrm = (b - a).cross(c - a);
                        for &vi in tri {
                            acc[(vi - base) as usize] += fnrm;
                        }
                    }
                    for (i, n) in acc.into_iter().enumerate() {
                        normals[base as usize + i] = n.normalize_or(Vec3::Y).to_array();
                    }
                }

                let mat_idx = match p.material().index() {
                    Some(mi) => mi as u32,
                    None => {
                        used_default = true;
                        default_mat_idx
                    }
                };
                prim_runs.push((mat_idx, idx));
            }
        }
    }

    if used_default {
        materials.push(HybridKitMaterial {
            name: String::new(),
            base_color: [1.0; 4],
            roughness: 0.75,
            metallic: 0.0,
            emissive: [0.0; 3],
            emissive_strength: 1.0,
            base_color_tex: None,
            normal_tex: None,
            orm_tex: None,
            emissive_tex: None,
        });
    }

    // Group indices cleanly by material into contiguous HybridKitPart runs.
    let mut mat_order: Vec<u32> = prim_runs.iter().map(|(m, _)| *m).collect();
    mat_order.sort_unstable();
    mat_order.dedup();
    let mut indices = Vec::new();
    let mut parts = Vec::new();
    for m in mat_order {
        let first_index = indices.len() as u32;
        for (pm, run) in &prim_runs {
            if *pm == m {
                indices.extend_from_slice(run);
            }
        }
        let index_count = indices.len() as u32 - first_index;
        if index_count > 0 {
            parts.push(HybridKitPart {
                material: m,
                first_index,
                index_count,
            });
        }
    }

    let (mut mn, mut mx) = ([f32::MAX; 3], [f32::MIN; 3]);
    for p in &positions {
        for k in 0..3 {
            mn[k] = mn[k].min(p[k]);
            mx[k] = mx[k].max(p[k]);
        }
    }
    if positions.is_empty() {
        mn = [0.0; 3];
        mx = [0.0; 3];
    }

    Ok(HybridKitMesh {
        archetype,
        name: name.to_string(),
        positions,
        normals,
        uvs,
        colors,
        indices,
        parts,
        materials,
        textures,
        min: mn,
        max: mx,
    })
}

/// Load and SHA-256 verify all 8 Tier A furniture kit GLBs (`0..8`), ordered by `archetype`.
///
/// Returns `Ok(None)` cleanly if `public/assets/interiors/hybrid-rooms-v1.provenance.json` does not exist.
/// Returns `Err` if any kit GLB is missing, wrong-sized, or SHA-256 mismatched.
pub fn load_furniture_kits(repo_root: &Path) -> Result<Option<Vec<HybridKitMesh>>> {
    let Some(man) = load_manifest(repo_root)? else {
        return Ok(None);
    };
    if man.version != 1 {
        bail!("hybrid rooms manifest: unsupported version {} (expected 1)", man.version);
    }
    if man.kits.len() != HYBRID_KIT_COUNT {
        bail!(
            "hybrid rooms manifest: expected {HYBRID_KIT_COUNT} furniture kits, found {}",
            man.kits.len()
        );
    }
    let mut by_arch: Vec<Option<&HybridKitEntry>> = vec![None; HYBRID_KIT_COUNT];
    for entry in &man.kits {
        let a = entry.archetype as usize;
        if a >= HYBRID_KIT_COUNT {
            bail!("hybrid rooms manifest: kit archetype {} out of range 0..{HYBRID_KIT_COUNT}", entry.archetype);
        }
        if by_arch[a].is_some() {
            bail!("hybrid rooms manifest: duplicate kit archetype {}", entry.archetype);
        }
        by_arch[a] = Some(entry);
    }

    let mut out = Vec::with_capacity(HYBRID_KIT_COUNT);
    for (a, slot) in by_arch.into_iter().enumerate() {
        let entry = slot.ok_or_else(|| anyhow!("hybrid rooms manifest: missing kit archetype {a}"))?;
        let bytes = read_verified_file(repo_root, &entry.path, entry.bytes, &entry.sha256)?;
        let mesh = decode_kit_glb(&bytes, entry.archetype, &entry.name)?;
        if mesh.indices.is_empty() {
            bail!("hybrid kit {}: GLB decoded with zero triangles", entry.name);
        }
        out.push(mesh);
    }
    Ok(Some(out))
}

// ---------------------------------------------------------------------------
// Unit tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn encode_png_rgba(w: u32, h: u32, rgba: &[u8]) -> Vec<u8> {
        let mut buf = Vec::new();
        {
            let mut enc = png::Encoder::new(&mut buf, w, h);
            enc.set_color(png::ColorType::Rgba);
            enc.set_depth(png::BitDepth::Eight);
            let mut writer = enc.write_header().expect("png header");
            writer.write_image_data(rgba).expect("png data");
        }
        buf
    }

    /// Build a minimal valid self-contained GLB (1 triangle, 1 PBR material, 1 embedded PNG baseColor + 1 PNG emissive).
    fn build_synthetic_glb(png_base: &[u8], png_emit: &[u8]) -> Vec<u8> {
        let positions: [[f32; 3]; 3] = [[-0.5, 0.0, -1.0], [0.5, 0.0, -1.0], [0.0, 1.0, -1.0]];
        let normals: [[f32; 3]; 3] = [[0.0, 0.0, 1.0]; 3];
        let uvs: [[f32; 2]; 3] = [[0.0, 0.0], [1.0, 0.0], [0.5, 1.0]];
        let indices: [u16; 3] = [0, 1, 2];

        let mut bin = Vec::new();
        let append_aligned = |bin: &mut Vec<u8>, data: &[u8]| -> (usize, usize) {
            while bin.len() % 4 != 0 {
                bin.push(0);
            }
            let off = bin.len();
            bin.extend_from_slice(data);
            (off, data.len())
        };

        let (p_off, p_len) = append_aligned(&mut bin, bytemuck::cast_slice(&positions));
        let (n_off, n_len) = append_aligned(&mut bin, bytemuck::cast_slice(&normals));
        let (u_off, u_len) = append_aligned(&mut bin, bytemuck::cast_slice(&uvs));
        let (i_off, i_len) = append_aligned(&mut bin, bytemuck::cast_slice(&indices));
        let (b_off, b_len) = append_aligned(&mut bin, png_base);
        let (e_off, e_len) = append_aligned(&mut bin, png_emit);
        while bin.len() % 4 != 0 {
            bin.push(0);
        }

        let json_val = serde_json::json!({
            "asset": { "version": "2.0" },
            "scene": 0,
            "scenes": [{ "nodes": [0] }],
            "nodes": [{ "mesh": 0, "name": "kit_root" }],
            "meshes": [{
                "primitives": [{
                    "attributes": { "POSITION": 0, "NORMAL": 1, "TEXCOORD_0": 2 },
                    "indices": 3,
                    "material": 0
                }]
            }],
            "materials": [{
                "name": "furniture_pbr",
                "pbrMetallicRoughness": {
                    "baseColorFactor": [1.0, 1.0, 1.0, 1.0],
                    "metallicFactor": 0.1,
                    "roughnessFactor": 0.65,
                    "baseColorTexture": { "index": 0 }
                },
                "emissiveFactor": [1.0, 0.9, 0.7],
                "emissiveTexture": { "index": 1 }
            }],
            "textures": [
                { "source": 0 },
                { "source": 1 }
            ],
            "images": [
                { "bufferView": 4, "mimeType": "image/png" },
                { "bufferView": 5, "mimeType": "image/png" }
            ],
            "buffers": [{ "byteLength": bin.len() }],
            "bufferViews": [
                { "buffer": 0, "byteOffset": p_off, "byteLength": p_len },
                { "buffer": 0, "byteOffset": n_off, "byteLength": n_len },
                { "buffer": 0, "byteOffset": u_off, "byteLength": u_len },
                { "buffer": 0, "byteOffset": i_off, "byteLength": i_len },
                { "buffer": 0, "byteOffset": b_off, "byteLength": b_len },
                { "buffer": 0, "byteOffset": e_off, "byteLength": e_len }
            ],
            "accessors": [
                { "bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3", "min": [-0.5, 0.0, -1.0], "max": [0.5, 1.0, -1.0] },
                { "bufferView": 1, "componentType": 5126, "count": 3, "type": "VEC3" },
                { "bufferView": 2, "componentType": 5126, "count": 3, "type": "VEC2" },
                { "bufferView": 3, "componentType": 5123, "count": 3, "type": "SCALAR" }
            ]
        });
        let mut json_bytes = serde_json::to_vec(&json_val).expect("json");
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
        glb
    }

    fn temp_test_dir(tag: &str) -> PathBuf {
        let nonce = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("eo-assets-interiors-{tag}-{}-{nonce}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("mkdir temp");
        dir
    }

    #[test]
    fn quadrant_mips_have_zero_cross_bleed_and_zero_dark_card_halo() {
        let res = HYBRID_ATLAS_RES as usize;
        let q = res / 2;
        let mut c0 = vec![0u8; res * res * 4];
        let mut c1 = vec![0u8; res * res * 4];
        let mut n0 = vec![0u8; res * res * 4];
        let mut n1 = vec![0u8; res * res * 4];

        // Fill the 4 quadrants of c0 with 4 completely distinct saturated colors.
        let q_colors = [
            [255u8, 0, 0, 10],   // Q00 Back: pure red
            [0, 255, 0, 20],     // Q10 Left: pure green
            [0, 0, 255, 30],     // Q01 Right: pure blue
            [255, 255, 0, 40],   // Q11 Ceiling: pure yellow
        ];
        // Fill c1: Q00 solid cyan floor; Q10/Q01/Q11 cards with bright white (255,255,255,a=255)
        // pixels on even columns and transparent black (0,0,0,a=0) pixels on odd columns!
        // Naive box filtering would darken RGB to ~186 (dark fringe halo); alpha-weighted filtering
        // must keep RGB = 255 at every mip level!
        for y in 0..res {
            for x in 0..res {
                let qi = usize::from(y >= q) * 2 + usize::from(x >= q);
                let i = (y * res + x) * 4;
                c0[i..i + 4].copy_from_slice(&q_colors[qi]);
                n0[i..i + 4].copy_from_slice(&[128, 128, 200, 50]);
                if qi == 0 {
                    c1[i..i + 4].copy_from_slice(&[0, 255, 255, 0]);
                    n1[i..i + 4].copy_from_slice(&[128, 128, 180, 60]);
                } else if x % 2 == 0 {
                    c1[i..i + 4].copy_from_slice(&[255, 240, 220, 255]);
                    // Tilted valid normal + rough=200 + emit=240 on opaque card pixel
                    n1[i..i + 4].copy_from_slice(&[200, 128, 200, 240]);
                } else {
                    c1[i..i + 4].copy_from_slice(&[0, 0, 0, 0]);
                    // Garbage normal + rough=0 + emit=0 on transparent pixel (must get zero weight!)
                    n1[i..i + 4].copy_from_slice(&[20, 20, 0, 0]);
                }
            }
        }

        let ([c0_mips, c1_mips], [_n0_mips, n1_mips]) =
            cook_room_layers(&c0, &c1, &n0, &n1, HYBRID_ATLAS_RES, HYBRID_ATLAS_MIPS, false).expect("cook rgba8");
        assert_eq!(c0_mips.len(), HYBRID_ATLAS_MIPS as usize);

        // Check EVERY mip down to mip 6 (8x8 layer, 4x4 per quadrant): ZERO bleed across quadrants!
        for m in 0..HYBRID_ATLAS_MIPS as usize {
            let mr = res >> m;
            let mq = mr / 2;
            assert!(mq >= 4);
            for y in 0..mr {
                for x in 0..mr {
                    let qi = usize::from(y >= mq) * 2 + usize::from(x >= mq);
                    let i = (y * mr + x) * 4;
                    assert_eq!(
                        &c0_mips[m][i..i + 4],
                        &q_colors[qi],
                        "cross-quadrant bleed in c0 mip {m} at ({x},{y}) q={qi}"
                    );
                    if qi == 0 {
                        assert_eq!(&c1_mips[m][i..i + 4], &[0, 255, 255, 0]);
                    } else if m >= 1 {
                        // Alpha-weighted card mip must preserve bright RGB [255,240,220] with ~128 alpha!
                        let px = &c1_mips[m][i..i + 4];
                        assert!(px[0] >= 254 && (px[1] as i32 - 240).abs() <= 1 && (px[2] as i32 - 220).abs() <= 1,
                            "dark fringe halo in card mip {m}: {px:?}");
                        assert!((px[3] as i32 - 128).abs() <= 1, "card alpha mismatch in mip {m}: {px:?}");
                        // Card NRD mip must ignore the transparent pixel's garbage normal/rough/emit!
                        let np = &n1_mips[m][i..i + 4];
                        assert!((np[0] as i32 - 200).abs() <= 2 && (np[2] as i32 - 200).abs() <= 1 && (np[3] as i32 - 240).abs() <= 1,
                            "transparent pixel polluted card NRD mip {m}: {np:?}");
                    }
                }
            }
        }

        // Also verify BC7 mode produces exact block-aligned byte lengths on all 7 mips.
        let ([c0_bc7, _], [n0_bc7, _]) =
            cook_room_layers(&c0, &c1, &n0, &n1, HYBRID_ATLAS_RES, HYBRID_ATLAS_MIPS, true).expect("cook bc7");
        for m in 0..HYBRID_ATLAS_MIPS {
            let r = HYBRID_ATLAS_RES >> m;
            assert_eq!(c0_bc7[m as usize].len(), crate::bc::bc7_bytes(r, r));
            assert_eq!(n0_bc7[m as usize].len(), crate::bc::bc7_bytes(r, r));
        }
    }

    #[test]
    fn missing_manifest_returns_none_gracefully() {
        let dir = temp_test_dir("missing");
        assert!(!available(&dir));
        assert!(load_manifest(&dir).unwrap().is_none());
        assert!(load_atlas_cached(&dir, Some(&dir.join("cache")), true).unwrap().is_none());
        assert!(load_furniture_kits(&dir).unwrap().is_none());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn manifest_sha256_verification_cache_roundtrip_and_kit_glb_decode() {
        let dir = temp_test_dir("roundtrip");
        let atlas_dir = dir.join("public/assets/interiors/atlas");
        let kits_dir = dir.join("public/assets/interiors/kits");
        let cache_dir = dir.join("cache");
        std::fs::create_dir_all(&atlas_dir).unwrap();
        std::fs::create_dir_all(&kits_dir).unwrap();

        // Write one small valid 512x512 solid PNG (highly compressible, ~1 KB each) for all 96 slots.
        let solid_c0 = encode_png_rgba(HYBRID_ATLAS_RES, HYBRID_ATLAS_RES, &vec![180u8; (HYBRID_ATLAS_RES * HYBRID_ATLAS_RES * 4) as usize]);
        let solid_n0 = encode_png_rgba(HYBRID_ATLAS_RES, HYBRID_ATLAS_RES, &{
            let mut v = Vec::with_capacity((HYBRID_ATLAS_RES * HYBRID_ATLAS_RES * 4) as usize);
            for _ in 0..(HYBRID_ATLAS_RES * HYBRID_ATLAS_RES) {
                v.extend_from_slice(&[128, 128, 192, 64]);
            }
            v
        });
        let c0_sha = crate::glb::sha256_hex(&solid_c0);
        let n0_sha = crate::glb::sha256_hex(&solid_n0);

        let mut atlas_files = Vec::new();
        for r in 0..HYBRID_ATLAS_ROOMS {
            for (slot, cs, data, sha) in [
                ("c0", "srgb", &solid_c0, &c0_sha),
                ("c1", "srgb", &solid_c0, &c0_sha),
                ("n0", "linear", &solid_n0, &n0_sha),
                ("n1", "linear", &solid_n0, &n0_sha),
            ] {
                let rel = format!("public/assets/interiors/atlas/room_{r:02}_{slot}.png");
                std::fs::write(dir.join(&rel), data).unwrap();
                atlas_files.push(serde_json::json!({
                    "room": r,
                    "slot": slot,
                    "color_space": cs,
                    "path": rel,
                    "bytes": data.len(),
                    "sha256": sha
                }));
            }
        }

        // Write 8 synthetic GLBs with embedded baseColor + emissive PNG textures.
        let tiny_base = encode_png_rgba(4, 4, &vec![200u8; 4 * 4 * 4]);
        let tiny_emit = encode_png_rgba(4, 4, &vec![255u8; 4 * 4 * 4]);
        let glb_bytes = build_synthetic_glb(&tiny_base, &tiny_emit);
        let glb_sha = crate::glb::sha256_hex(&glb_bytes);
        let kit_names = [
            "cafe_dining", "retail_boutique", "bar_lounge", "tower_lobby",
            "victorian_parlor", "sf_apartment", "fidi_office", "market_deli",
        ];
        let mut kits_json = Vec::new();
        for (a, name) in kit_names.iter().enumerate() {
            let rel = format!("public/assets/interiors/kits/{name}.glb");
            std::fs::write(dir.join(&rel), &glb_bytes).unwrap();
            kits_json.push(serde_json::json!({
                "archetype": a,
                "name": name,
                "path": rel,
                "bytes": glb_bytes.len(),
                "sha256": glb_sha,
                "triangles": 1,
                "bounds": { "min": [-0.5, 0.0, -1.0], "max": [0.5, 1.0, -1.0] },
                "atlas_px": 4,
                "tier_b_rooms": [0]
            }));
        }

        let manifest = serde_json::json!({
            "version": 1,
            "generator": "test",
            "scriptSha256": c0_sha,
            "blender": "5.3.0",
            "license": "CC0-1.0",
            "atlas": {
                "rooms": HYBRID_ATLAS_ROOMS,
                "layer_size": HYBRID_ATLAS_RES,
                "quadrant_size": HYBRID_ATLAS_QUAD,
                "card_depths": [0.14, 0.42, 0.72],
                "room_themes": []
            },
            "kits": kits_json,
            "atlas_files": atlas_files
        });
        std::fs::write(manifest_path(&dir), serde_json::to_vec_pretty(&manifest).unwrap()).unwrap();

        // 1. Cold cook into BC7 cache
        let cooked = load_atlas_cached(&dir, Some(&cache_dir), true).unwrap().expect("atlas");
        assert!(!cooked.from_cache);
        assert_eq!(cooked.layers, HYBRID_ATLAS_LAYERS);
        assert_eq!(cooked.mips, HYBRID_ATLAS_MIPS);
        assert!(cache_file_path(&cache_dir, true).is_file());

        // 2. Warm cache hit
        let warm = load_atlas_cached(&dir, Some(&cache_dir), true).unwrap().expect("cached atlas");
        assert!(warm.from_cache);
        assert_eq!(warm.color_layers, cooked.color_layers);
        assert_eq!(warm.nrd_layers, cooked.nrd_layers);

        // 3. Corrupted cache file is automatically rejected & re-cooked
        let cp = cache_file_path(&cache_dir, true);
        let mut bad_cache = std::fs::read(&cp).unwrap();
        let mid = bad_cache.len() / 2;
        bad_cache[mid] ^= 0xFF;
        std::fs::write(&cp, &bad_cache).unwrap();
        let recooked = load_atlas_cached(&dir, Some(&cache_dir), true).unwrap().expect("recooked");
        assert!(!recooked.from_cache);

        // 4. Load 8 verified furniture kits + check embedded baseColor & emissive maps
        let kits = load_furniture_kits(&dir).unwrap().expect("kits");
        assert_eq!(kits.len(), HYBRID_KIT_COUNT);
        assert_eq!(kits[0].name, "cafe_dining");
        assert_eq!(kits[0].triangles(), 1);
        let [base, normal, orm] = kits[0].primary_pbr_maps();
        assert!(base.is_some() && base.unwrap().srgb && base.unwrap().width == 4);
        assert!(normal.is_none() && orm.is_none());
        let emit = kits[0].emissive_map().expect("emissive_map");
        assert!(emit.srgb && emit.width == 4 && emit.rgba[0] == 255);

        // 5. Tampering with 1 byte of a kit GLB MUST be refused (SHA-256 check)
        let mut tampered_glb = glb_bytes.clone();
        let last = tampered_glb.len() - 1;
        tampered_glb[last] ^= 0x01;
        std::fs::write(dir.join("public/assets/interiors/kits/cafe_dining.glb"), &tampered_glb).unwrap();
        assert!(load_furniture_kits(&dir).is_err(), "tampered GLB must be refused");

        // 6. Tampering with 1 byte of an atlas PNG MUST be refused EVEN with warm cache!
        let mut tampered_png = solid_c0.clone();
        let last_p = tampered_png.len() - 1;
        tampered_png[last_p] ^= 0x01;
        std::fs::write(dir.join("public/assets/interiors/atlas/room_00_c0.png"), &tampered_png).unwrap();
        assert!(load_atlas_cached(&dir, Some(&cache_dir), true).is_err(), "tampered PNG must be refused");

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn real_repo_hybrid_assets_verify_if_present() {
        let Ok(paths) = eo_data::DataPaths::discover() else { return };
        if !available(&paths.repo_root) {
            return;
        }
        let kits = load_furniture_kits(&paths.repo_root).expect("load real hybrid furniture kits").expect("kits");
        assert_eq!(kits.len(), HYBRID_KIT_COUNT);
        for (i, k) in kits.iter().enumerate() {
            assert_eq!(k.archetype as usize, i);
            assert!(k.triangles() > 0, "kit {} has no triangles", k.name);
            let [base, normal, orm] = k.primary_pbr_maps();
            assert!(base.is_some() && normal.is_some() && orm.is_some(), "kit {} missing PBR maps", k.name);
        }
        let atlas = load_atlas_cached(&paths.repo_root, Some(&crate::default_cache_dir()), true)
            .expect("load real hybrid atlas")
            .expect("atlas");
        assert_eq!(atlas.rooms, HYBRID_ATLAS_ROOMS);
        assert_eq!(atlas.layers, HYBRID_ATLAS_LAYERS);
        assert_eq!([atlas.res, atlas.mips], [HYBRID_ATLAS_RES, HYBRID_ATLAS_MIPS]);
    }
}
