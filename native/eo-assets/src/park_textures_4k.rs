//! True 4K (`4096 x 4096`) CC0 1.0 Poly Haven photogrammetry PBR texture sets
//! for Golden Gate Park bridges, cobbles, rockwork, timber, concrete, and
//! landmarks (`external/park-textures-4k/`, manifest
//! `native/assets/park-textures-4k-manifest.json`).
//!
//! * **Provenance**: `native/assets/park-textures-4k-manifest.json` (written by
//!   `native/tools/fetch-park-textures-4k.mjs`) pins all 10 layers (40 files:
//!   4K Diffuse, OpenGL `+Y` Normal, ARM `[AO, Rough, Metal]`, and scanned
//!   Displacement/Height) by Poly Haven URL, exact byte size, and SHA-256.
//!   Downloaded into git-ignored `<repo>/external/park-textures-4k/` via
//!   `python3 scripts/setup-assets.py --only park-textures-4k`, or overridden
//!   with `EO_PARK_TEXTURES_4K_ROOT` (honouring `--no-external`).
//! * **Cook**: each 4K set is SHA-256 verified, decoded, mipmapped from 4096 px
//!   down to 4 px (`11` mip levels), and block-compressed in parallel strips:
//!   - `maps[0]`: BC7 sRGB albedo (`Bc7RgbaUnormSrgb`, opaque fast settings)
//!   - `maps[1]`: BC5 tangent-space OpenGL `+Y` normal (`Bc5RgUnorm`, renormalised mips)
//!   - `maps[2]`: BC7 RHM (`Bc7RgbaUnorm`: `R=roughness`, `G=AO`, `B=scanned height`, `A=metalness`)
//!   Cooked sets are cached under `native/cache/park-textures-4k/` (or
//!   `EO_PARK_TEXTURES_4K_CACHE`) with trailing SHA-256 verification so
//!   subsequent launches load straight from disk in milliseconds.

use anyhow::{Context, Result, anyhow, bail};
use sha2::{Digest, Sha256};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

/// Tracked provenance manifest for the 10-layer true 4K Golden Gate Park PBR pack.
pub const MANIFEST_JSON: &str = include_str!("../../assets/park-textures-4k-manifest.json");

/// External asset set descriptor (`EO_PARK_TEXTURES_4K_ROOT` / `<repo>/external/park-textures-4k`).
pub const EXTERNAL_SET: eo_data::external::Set = eo_data::external::Set {
    env: "EO_PARK_TEXTURES_4K_ROOT",
    dir: "park-textures-4k",
};

/// Bump whenever the cooked channel layout or encoder settings change.
pub const COOK_VERSION: &str = "eo-park-4k-cook-v1";
/// Base texture resolution (pixels, square).
pub const TEX_RES: u32 = 4096;
/// Smallest mip kept (one 4x4 BC block).
pub const MIN_MIP: u32 = 4;
/// Number of layers in the 4K park PBR texture arrays.
pub const LAYER_COUNT: usize = 10;

// Fixed layer indices (0..9), mirrored 1:1 in `eo-render/src/park_pbr4k.rs` and WGSL.
pub const L_BRIDGE_RUSTIC_STONE: u32 = 0;
pub const L_BRIDGE_ROMAN_ASHLAR: u32 = 1;
pub const L_BRIDGE_COBBLE_DECK: u32 = 2;
pub const L_BRIDGE_BRICK_ARCH: u32 = 3;
pub const L_PARK_MOSSY_ROCK: u32 = 4;
pub const L_PARK_WEATHERED_TIMBER: u32 = 5;
pub const L_PARK_AGED_CONCRETE: u32 = 6;
pub const L_PARK_HERRINGBONE_4K: u32 = 7;
pub const L_PARK_WOODLAND_FLOOR_4K: u32 = 8;
pub const L_PARK_CARVED_LIMESTONE_4K: u32 = 9;

#[derive(Clone, Copy, Debug)]
pub struct Park4kSetDef {
    pub layer: u32,
    pub slot: &'static str,
    pub id: &'static str,
    pub rough_default: f32,
}

/// Texture array layer order (`0..9`).
pub const SETS: [Park4kSetDef; LAYER_COUNT] = [
    Park4kSetDef { layer: L_BRIDGE_RUSTIC_STONE, slot: "bridge_rustic_stone", id: "rock_wall_15", rough_default: 0.88 },
    Park4kSetDef { layer: L_BRIDGE_ROMAN_ASHLAR, slot: "bridge_roman_ashlar", id: "old_stone_wall_02", rough_default: 0.85 },
    Park4kSetDef { layer: L_BRIDGE_COBBLE_DECK, slot: "bridge_cobble_deck", id: "mossy_cobblestone", rough_default: 0.84 },
    Park4kSetDef { layer: L_BRIDGE_BRICK_ARCH, slot: "bridge_brick_arch", id: "medieval_red_brick", rough_default: 0.88 },
    Park4kSetDef { layer: L_PARK_MOSSY_ROCK, slot: "park_mossy_rock", id: "mossy_rock", rough_default: 0.86 },
    Park4kSetDef { layer: L_PARK_WEATHERED_TIMBER, slot: "park_weathered_timber", id: "rough_wood", rough_default: 0.82 },
    Park4kSetDef { layer: L_PARK_AGED_CONCRETE, slot: "park_aged_concrete", id: "concrete_wall_008", rough_default: 0.86 },
    Park4kSetDef { layer: L_PARK_HERRINGBONE_4K, slot: "park_herringbone_4k", id: "herringbone_pavement", rough_default: 0.82 },
    Park4kSetDef { layer: L_PARK_WOODLAND_FLOOR_4K, slot: "park_woodland_floor_4k", id: "brown_mud_leaves_01", rough_default: 0.90 },
    Park4kSetDef { layer: L_PARK_CARVED_LIMESTONE_4K, slot: "park_carved_limestone_4k", id: "white_sandstone_blocks_02", rough_default: 0.84 },
];

#[derive(Clone, Debug)]
pub struct Park4kFile {
    pub role: String,
    pub path: String,
    pub resolution: String,
    pub url: String,
    pub bytes: u64,
    pub sha256: String,
    pub width: u32,
    pub height: u32,
}

#[derive(Clone, Debug)]
pub struct Park4kAsset {
    pub layer: u32,
    pub slot: String,
    pub source: String,
    pub id: String,
    pub name: String,
    pub page: String,
    pub authors: Vec<String>,
    pub licence: String,
    pub size_m: [f32; 2],
    pub use_: String,
    pub files: Vec<Park4kFile>,
}

impl Park4kAsset {
    pub fn file(&self, role: &str) -> Option<&Park4kFile> {
        self.files.iter().find(|f| f.role == role)
    }
}

pub struct Park4kManifest {
    pub assets: Vec<Park4kAsset>,
    pub downloaded_bytes: u64,
}

impl Park4kManifest {
    pub fn get() -> &'static Park4kManifest {
        static M: OnceLock<Park4kManifest> = OnceLock::new();
        M.get_or_init(|| Self::parse(MANIFEST_JSON).expect("native/assets/park-textures-4k-manifest.json"))
    }

    pub fn parse(text: &str) -> Result<Self> {
        let v: serde_json::Value = serde_json::from_str(text)?;
        let s = |x: &serde_json::Value| x.as_str().unwrap_or_default().to_string();
        let mut assets = Vec::new();
        for a in v["assets"].as_array().ok_or_else(|| anyhow!("park-textures-4k manifest: no assets"))? {
            let files = a["files"]
                .as_array()
                .ok_or_else(|| anyhow!("park-textures-4k manifest: asset without files"))?
                .iter()
                .map(|f| Park4kFile {
                    role: s(&f["role"]),
                    path: s(&f["path"]),
                    resolution: s(&f["resolution"]),
                    url: s(&f["url"]),
                    bytes: f["bytes"].as_u64().unwrap_or(0),
                    sha256: s(&f["sha256"]),
                    width: f["width"].as_u64().unwrap_or(0) as u32,
                    height: f["height"].as_u64().unwrap_or(0) as u32,
                })
                .collect();
            let sz = a["size_m"].as_array();
            let size_m = [
                sz.and_then(|x| x.first()).and_then(|n| n.as_f64()).unwrap_or(2.0) as f32,
                sz.and_then(|x| x.get(1)).and_then(|n| n.as_f64()).unwrap_or(2.0) as f32,
            ];
            assets.push(Park4kAsset {
                layer: a["layer"].as_u64().unwrap_or(0) as u32,
                slot: s(&a["slot"]),
                source: s(&a["source"]),
                id: s(&a["id"]),
                name: s(&a["name"]),
                page: s(&a["page"]),
                authors: a["authors"].as_array().map(|x| x.iter().map(s).collect()).unwrap_or_default(),
                licence: s(&a["licence"]),
                size_m,
                use_: s(&a["use"]),
                files,
            });
        }
        Ok(Self {
            assets,
            downloaded_bytes: v["downloadedBytes"].as_u64().unwrap_or(0),
        })
    }

    pub fn asset(&self, id_or_slot: &str) -> Option<&Park4kAsset> {
        self.assets.iter().find(|a| a.id == id_or_slot || a.slot == id_or_slot)
    }

    pub fn by_layer(&self, layer: u32) -> Option<&Park4kAsset> {
        self.assets.iter().find(|a| a.layer == layer)
    }
}

/// The 4K park textures folder this run: `EO_PARK_TEXTURES_4K_ROOT` when set and
/// non-empty, else `<repo>/external/park-textures-4k`; `None` if neither is known
/// (or `--no-external`).
pub fn root() -> Option<PathBuf> {
    EXTERNAL_SET.root()
}

/// Where cooked 4K BC7/BC5 sets are cached: `EO_PARK_TEXTURES_4K_CACHE`, else
/// `park-textures-4k/` under `native_cache`.
pub fn cache_root(native_cache: Option<&Path>) -> Option<PathBuf> {
    if let Ok(p) = std::env::var("EO_PARK_TEXTURES_4K_CACHE") {
        if !p.is_empty() {
            return Some(PathBuf::from(p));
        }
    }
    native_cache.map(|c| c.join("park-textures-4k"))
}

/// Mip count from `res` down to [`MIN_MIP`] (`4096 -> 11`).
pub fn mip_count(res: u32) -> u32 {
    res.ilog2() - MIN_MIP.ilog2() + 1
}

/// One cooked 4K PBR layer: BC blocks per mip (mip 0 = `4096`) and measured means.
#[derive(Clone, Debug)]
pub struct CookedPark4kSet {
    pub layer: u32,
    pub slot: String,
    pub id: String,
    pub res: u32,
    /// `[0]` BC7 sRGB albedo, `[1]` BC5 OpenGL `+Y` normal, `[2]` BC7 RHM `[rough, ao, height, metal]`; `[map][mip]`.
    pub maps: [Vec<Vec<u8>>; 3],
    /// Linear mean albedo.
    pub mean_rgb: [f32; 3],
    pub mean_rough: f32,
    pub mean_ao: f32,
    pub mean_height: f32,
    /// Real-world repeat size, metres (`u x v`).
    pub size_m: [f32; 2],
    pub from_cache: bool,
    pub ms: f64,
}

impl CookedPark4kSet {
    pub fn bytes(&self) -> u64 {
        self.maps.iter().flatten().map(|v| v.len() as u64).sum()
    }
}

fn check_asset_sizes(root: &Path, a: &Park4kAsset) -> Result<()> {
    for f in &a.files {
        let p = root.join(&f.path);
        let len = std::fs::metadata(&p)
            .with_context(|| format!("missing {}", p.display()))?
            .len();
        if len != f.bytes {
            bail!("{} is {len} B, manifest records {}", p.display(), f.bytes);
        }
    }
    Ok(())
}

/// Check that every source file of all 10 4K sets is present under `root` with
/// its exact manifest byte length (fast startup gate, mirroring `cc0::available`).
pub fn available(root: &Path) -> Result<()> {
    if !root.is_dir() {
        bail!("{} does not exist", root.display());
    }
    let man = Park4kManifest::get();
    for def in &SETS {
        let a = man
            .asset(def.id)
            .ok_or_else(|| anyhow!("{} is not in the park-textures-4k manifest", def.id))?;
        check_asset_sizes(root, a)?;
    }
    Ok(())
}

fn read_verified(root: &Path, f: &Park4kFile) -> Result<Vec<u8>> {
    let p = root.join(&f.path);
    let bytes = std::fs::read(&p).with_context(|| format!("reading {}", p.display()))?;
    if bytes.len() as u64 != f.bytes {
        bail!("{} is {} B, manifest records {}", p.display(), bytes.len(), f.bytes);
    }
    let got: String = Sha256::digest(&bytes).iter().map(|b| format!("{b:02x}")).collect();
    if got != f.sha256 {
        bail!("{} has SHA-256 {got}, manifest records {}", p.display(), f.sha256);
    }
    Ok(bytes)
}

fn srgb_to_linear(c: f32) -> f32 {
    if c <= 0.04045 { c / 12.92 } else { ((c + 0.055) / 1.055).powf(2.4) }
}

fn linear_to_srgb(c: f32) -> f32 {
    if c <= 0.0031308 { c * 12.92 } else { 1.055 * c.powf(1.0 / 2.4) - 0.055 }
}

struct RawRgb {
    w: usize,
    h: usize,
    rgb: Vec<u8>,
}

fn decode_rgb_image(bytes: &[u8]) -> Result<RawRgb> {
    if bytes.len() >= 2 && bytes[0] == 0xFF && bytes[1] == 0xD8 {
        let (w, h, rgb) = crate::jpeg::decode_rgb(bytes)?;
        return Ok(RawRgb { w, h, rgb });
    }
    if bytes.len() >= 8 && &bytes[..8] == b"\x89PNG\r\n\x1a\n" {
        let mut dec = png::Decoder::new(std::io::Cursor::new(bytes));
        dec.set_transformations(png::Transformations::EXPAND | png::Transformations::STRIP_16);
        let mut r = dec.read_info()?;
        let mut buf = vec![0u8; r.output_buffer_size().ok_or_else(|| anyhow!("png too large"))?];
        let info = r.next_frame(&mut buf)?;
        let px = (info.width * info.height) as usize;
        let rgb = match info.color_type {
            png::ColorType::Rgb => buf[..px * 3].to_vec(),
            png::ColorType::Rgba => buf[..px * 4]
                .chunks_exact(4)
                .flat_map(|c| [c[0], c[1], c[2]])
                .collect(),
            png::ColorType::Grayscale => buf[..px].iter().flat_map(|&g| [g, g, g]).collect(),
            png::ColorType::GrayscaleAlpha => buf[..px * 2]
                .chunks_exact(2)
                .flat_map(|c| [c[0], c[0], c[0]])
                .collect(),
            other => bail!("unsupported png colour type {other:?}"),
        };
        return Ok(RawRgb { w: info.width as usize, h: info.height as usize, rgb });
    }
    bail!("unsupported texture format (expected baseline JPEG or PNG)")
}

/// The same verified linear height source used to build RHM blue. Keep
/// geometry sampling independent of BC support and of the GPU mip cache.
pub struct HeightField {
    side: usize,
    values: Vec<u8>,
}

impl HeightField {
    pub fn load(root: &Path, layer: u32) -> Result<Self> {
        available(root)?;
        let asset = Park4kManifest::get()
            .by_layer(layer)
            .ok_or_else(|| anyhow!("unknown park texture layer {layer}"))?;
        let file = asset
            .file("height")
            .ok_or_else(|| anyhow!("{}: no height", asset.id))?;
        let image = decode_rgb_image(&read_verified(root, file)?)?;
        let side = TEX_RES as usize;
        if image.w != side || image.h != side || image.rgb.len() != side * side * 3 {
            bail!("{}: incompatible height dimensions", asset.id);
        }
        Ok(Self {
            side,
            values: image.rgb.chunks_exact(3).map(|p| p[0]).collect(),
        })
    }

    /// Mip zero, repeat addressing and a half-texel offset, like the surface sampler.
    pub fn repeat(&self, uv: [f32; 2]) -> f32 {
        let n = self.side;
        let [x, y] = uv.map(|v| (v - v.floor()) * n as f32 - 0.5);
        let address = |v: f32| (v.floor() as i32).rem_euclid(n as i32) as usize;
        let row = |j: usize| {
            let get = |i: usize| f32::from(self.values[j * n + i]) / 255.;
            let a = get(address(x));
            a + (get(address(x + 1.)) - a) * (x - x.floor())
        };
        let a = row(address(y));
        a + (row(address(y + 1.)) - a) * (y - y.floor())
    }
}

fn mips_rgba(base: Vec<[f32; 4]>, res: usize, renorm_normal: bool) -> Vec<Vec<[f32; 4]>> {
    let mut chain = vec![base];
    let mut r = res;
    while r > MIN_MIP as usize {
        let h = r / 2;
        let prev = chain.last().unwrap();
        let mut next = vec![[0f32; 4]; h * h];
        for y in 0..h {
            for x in 0..h {
                let mut s = [0f32; 4];
                for (dx, dy) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
                    let p = prev[(2 * y + dy) * r + 2 * x + dx];
                    for c in 0..4 {
                        s[c] += p[c];
                    }
                }
                let mut v = s.map(|a| a * 0.25);
                if renorm_normal {
                    let (nx, ny) = (v[0] * 2.0 - 1.0, v[1] * 2.0 - 1.0);
                    let nz = (1.0 - nx * nx - ny * ny).max(0.0).sqrt();
                    let len = (nx * nx + ny * ny + nz * nz).sqrt().max(1e-6);
                    v[0] = nx / len * 0.5 + 0.5;
                    v[1] = ny / len * 0.5 + 0.5;
                }
                next[y * h + x] = v;
            }
        }
        chain.push(next);
        r = h;
    }
    chain
}

fn to_bytes4(level: &[[f32; 4]], srgb_rgb: bool) -> Vec<u8> {
    let mut out = Vec::with_capacity(level.len() * 4);
    for p in level {
        for c in 0..4 {
            let v = if srgb_rgb && c < 3 {
                linear_to_srgb(p[c].clamp(0.0, 1.0))
            } else {
                p[c]
            };
            out.push((v.clamp(0.0, 1.0) * 255.0).round() as u8);
        }
    }
    out
}

fn parallel_strip_count(r: u32) -> usize {
    if r < 256 {
        return 1;
    }
    let cpus = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4);
    cpus.clamp(1, 8).min((r / 64) as usize).max(1)
}

fn bc7_parallel(level: &[u8], r: u32, alpha: bool) -> Vec<u8> {
    let settings = if alpha {
        intel_tex_2::bc7::alpha_fast_settings()
    } else {
        intel_tex_2::bc7::opaque_fast_settings()
    };
    let strips = parallel_strip_count(r);
    if strips <= 1 {
        let s = intel_tex_2::RgbaSurface { data: level, width: r, height: r, stride: r * 4 };
        return intel_tex_2::bc7::compress_blocks(&settings, &s);
    }
    let blocks_h = (r / 4) as usize;
    let chunk_blocks = blocks_h.div_ceil(strips);
    let mut ranges = Vec::with_capacity(strips);
    let mut y_blk = 0usize;
    while y_blk < blocks_h {
        let end_blk = (y_blk + chunk_blocks).min(blocks_h);
        ranges.push((y_blk * 4, (end_blk - y_blk) * 4));
        y_blk = end_blk;
    }
    let parts: Vec<Vec<u8>> = std::thread::scope(|sc| {
        let handles: Vec<_> = ranges
            .into_iter()
            .map(|(y0, h)| {
                sc.spawn(move || {
                    let row_bytes = r as usize * 4;
                    let slice = &level[y0 * row_bytes..(y0 + h) * row_bytes];
                    let surf = intel_tex_2::RgbaSurface { data: slice, width: r, height: h as u32, stride: r * 4 };
                    intel_tex_2::bc7::compress_blocks(&settings, &surf)
                })
            })
            .collect();
        handles.into_iter().map(|h| h.join().expect("bc7 strip thread")).collect()
    });
    let total: usize = parts.iter().map(|p| p.len()).sum();
    let mut out = Vec::with_capacity(total);
    for p in parts {
        out.extend_from_slice(&p);
    }
    out
}

fn bc5_parallel(level: &[[f32; 4]], r: u32) -> Vec<u8> {
    let rg: Vec<u8> = level
        .iter()
        .flat_map(|p| [
            (p[0].clamp(0.0, 1.0) * 255.0).round() as u8,
            (p[1].clamp(0.0, 1.0) * 255.0).round() as u8,
        ])
        .collect();
    let strips = parallel_strip_count(r);
    if strips <= 1 {
        let s = intel_tex_2::RgSurface { data: &rg, width: r, height: r, stride: r * 2 };
        return intel_tex_2::bc5::compress_blocks(&s);
    }
    let blocks_h = (r / 4) as usize;
    let chunk_blocks = blocks_h.div_ceil(strips);
    let mut ranges = Vec::with_capacity(strips);
    let mut y_blk = 0usize;
    while y_blk < blocks_h {
        let end_blk = (y_blk + chunk_blocks).min(blocks_h);
        ranges.push((y_blk * 4, (end_blk - y_blk) * 4));
        y_blk = end_blk;
    }
    let parts: Vec<Vec<u8>> = std::thread::scope(|sc| {
        let handles: Vec<_> = ranges
            .into_iter()
            .map(|(y0, h)| {
                let rg_ref = &rg;
                sc.spawn(move || {
                    let row_bytes = r as usize * 2;
                    let slice = &rg_ref[y0 * row_bytes..(y0 + h) * row_bytes];
                    let surf = intel_tex_2::RgSurface { data: slice, width: r, height: h as u32, stride: r * 2 };
                    intel_tex_2::bc5::compress_blocks(&surf)
                })
            })
            .collect();
        handles.into_iter().map(|h| h.join().expect("bc5 strip thread")).collect()
    });
    let total: usize = parts.iter().map(|p| p.len()).sum();
    let mut out = Vec::with_capacity(total);
    for p in parts {
        out.extend_from_slice(&p);
    }
    out
}

fn cache_key(def: &Park4kSetDef, a: &Park4kAsset) -> String {
    let mut h = Sha256::new();
    h.update(COOK_VERSION.as_bytes());
    h.update(TEX_RES.to_le_bytes());
    h.update(def.layer.to_le_bytes());
    h.update(def.id.as_bytes());
    if crate::cc0::rough_mips() {
        h.update(b"toksvig-v1");
    }
    for f in &a.files {
        h.update(f.role.as_bytes());
        h.update(f.sha256.as_bytes());
    }
    h.finalize().iter().take(10).map(|b| format!("{b:02x}")).collect()
}

/// SHA-256 verify, decode all four 4K maps in parallel, build 11-level mip
/// chains, and block-compress to BC7 sRGB / BC5 Normal / BC7 RHM.
pub fn cook(root: &Path, def: &Park4kSetDef) -> Result<CookedPark4kSet> {
    let t = std::time::Instant::now();
    let man = Park4kManifest::get();
    let a = man
        .asset(def.id)
        .ok_or_else(|| anyhow!("{} is not in the park-textures-4k manifest", def.id))?;
    let f_alb = a.file("albedo").ok_or_else(|| anyhow!("{}: no albedo", a.id))?;
    let f_nor = a.file("normal").ok_or_else(|| anyhow!("{}: no normal", a.id))?;
    let f_arm = a.file("arm").ok_or_else(|| anyhow!("{}: no arm", a.id))?;
    let f_hgt = a.file("height").ok_or_else(|| anyhow!("{}: no height", a.id))?;

    // Verify SHA-256 and decode all 4 maps concurrently.
    let (alb_img, nor_img, arm_img, hgt_img) = std::thread::scope(|sc| {
        let t_alb = sc.spawn(|| read_verified(root, f_alb).and_then(|b| decode_rgb_image(&b)));
        let t_nor = sc.spawn(|| read_verified(root, f_nor).and_then(|b| decode_rgb_image(&b)));
        let t_arm = sc.spawn(|| read_verified(root, f_arm).and_then(|b| decode_rgb_image(&b)));
        let t_hgt = sc.spawn(|| read_verified(root, f_hgt).and_then(|b| decode_rgb_image(&b)));
        (
            t_alb.join().expect("albedo decode thread"),
            t_nor.join().expect("normal decode thread"),
            t_arm.join().expect("arm decode thread"),
            t_hgt.join().expect("height decode thread"),
        )
    });
    let alb_img = alb_img.with_context(|| format!("{}: albedo", a.id))?;
    let nor_img = nor_img.with_context(|| format!("{}: normal", a.id))?;
    let arm_img = arm_img.with_context(|| format!("{}: arm", a.id))?;
    let hgt_img = hgt_img.with_context(|| format!("{}: height", a.id))?;

    let res = TEX_RES as usize;
    for (name, img) in [("albedo", &alb_img), ("normal", &nor_img), ("arm", &arm_img), ("height", &hgt_img)] {
        if img.w != res || img.h != res {
            bail!("{}: {name} is {}x{}, expected {res}x{res}", a.id, img.w, img.h);
        }
    }

    let n = res * res;
    let lut: [f32; 256] = std::array::from_fn(|i| srgb_to_linear(i as f32 / 255.0));
    let mut alb = vec![[0f32; 4]; n];
    let mut nrm = vec![[0f32; 4]; n];
    let mut rhm = vec![[0f32; 4]; n];
    let (mut sum, mut sr, mut sa, mut sh) = ([0f64; 3], 0f64, 0f64, 0f64);
    for i in 0..n {
        let o = i * 3;
        let c = [lut[alb_img.rgb[o] as usize], lut[alb_img.rgb[o + 1] as usize], lut[alb_img.rgb[o + 2] as usize]];
        alb[i] = [c[0], c[1], c[2], 1.0];
        sum[0] += c[0] as f64;
        sum[1] += c[1] as f64;
        sum[2] += c[2] as f64;

        nrm[i] = [nor_img.rgb[o] as f32 / 255.0, nor_img.rgb[o + 1] as f32 / 255.0, 0.0, 1.0];

        // Poly Haven ARM: R = AO, G = Roughness, B = Metalness.
        // RHM layout (matching cc0.rs): R = Roughness, G = AO, B = Height, A = Metalness.
        let ao = arm_img.rgb[o] as f32 / 255.0;
        let rough = arm_img.rgb[o + 1] as f32 / 255.0;
        let metal = arm_img.rgb[o + 2] as f32 / 255.0;
        let h = hgt_img.rgb[o] as f32 / 255.0;
        rhm[i] = [rough, ao, h, metal];
        sr += rough as f64;
        sa += ao as f64;
        sh += h as f64;
    }
    drop(alb_img);
    drop(nor_img);
    drop(arm_img);
    drop(hgt_img);

    let inv_n = 1.0 / n as f64;
    let mean_rgb = [(sum[0] * inv_n) as f32, (sum[1] * inv_n) as f32, (sum[2] * inv_n) as f32];
    let mean_rough = (sr * inv_n) as f32;
    let mean_ao = (sa * inv_n) as f32;
    let mean_height = (sh * inv_n) as f32;

    let ca = mips_rgba(alb, res, false);
    let (cn, cr) = crate::cc0::mips_normal_and_rough(nrm, rhm, res, crate::cc0::rough_mips());

    let mut maps: [Vec<Vec<u8>>; 3] = [
        Vec::with_capacity(ca.len()),
        Vec::with_capacity(cn.len()),
        Vec::with_capacity(cr.len()),
    ];
    for (k, level) in ca.iter().enumerate() {
        let r = (res >> k) as u32;
        maps[0].push(bc7_parallel(&to_bytes4(level, true), r, false));
    }
    for (k, level) in cn.iter().enumerate() {
        maps[1].push(bc5_parallel(level, (res >> k) as u32));
    }
    for (k, level) in cr.iter().enumerate() {
        maps[2].push(bc7_parallel(&to_bytes4(level, false), (res >> k) as u32, true));
    }

    Ok(CookedPark4kSet {
        layer: def.layer,
        slot: def.slot.to_string(),
        id: a.id.clone(),
        res: TEX_RES,
        maps,
        mean_rgb,
        mean_rough,
        mean_ao,
        mean_height,
        size_m: a.size_m,
        from_cache: false,
        ms: t.elapsed().as_secs_f64() * 1e3,
    })
}

fn encode_cache(s: &CookedPark4kSet) -> Vec<u8> {
    let mut out = b"EOP4K001".to_vec();
    out.extend_from_slice(&s.res.to_le_bytes());
    out.extend_from_slice(&s.layer.to_le_bytes());
    for v in [
        s.mean_rgb[0],
        s.mean_rgb[1],
        s.mean_rgb[2],
        s.mean_rough,
        s.mean_ao,
        s.mean_height,
        s.size_m[0],
        s.size_m[1],
    ] {
        out.extend_from_slice(&v.to_le_bytes());
    }
    for map in &s.maps {
        out.extend_from_slice(&(map.len() as u32).to_le_bytes());
        for lvl in map {
            out.extend_from_slice(&(lvl.len() as u32).to_le_bytes());
            out.extend_from_slice(lvl);
        }
    }
    let d = Sha256::digest(&out);
    out.extend_from_slice(&d);
    out
}

fn decode_cache(bytes: &[u8], def: &Park4kSetDef) -> Option<CookedPark4kSet> {
    if bytes.len() < 8 + 8 + 32 + 32 || &bytes[..8] != b"EOP4K001" {
        return None;
    }
    let (body, digest) = bytes.split_at(bytes.len() - 32);
    if Sha256::digest(body).as_slice() != digest {
        return None;
    }
    let mut at = 8;
    let u32_at = |at: &mut usize| -> Option<u32> {
        let v = u32::from_le_bytes(body.get(*at..*at + 4)?.try_into().ok()?);
        *at += 4;
        Some(v)
    };
    let res = u32_at(&mut at)?;
    let layer = u32_at(&mut at)?;
    if res != TEX_RES || layer != def.layer {
        return None;
    }
    let mut f = [0f32; 8];
    for v in f.iter_mut() {
        *v = f32::from_le_bytes(body.get(at..at + 4)?.try_into().ok()?);
        at += 4;
    }
    let mut maps: [Vec<Vec<u8>>; 3] = [vec![], vec![], vec![]];
    for map in maps.iter_mut() {
        let levels = u32_at(&mut at)?;
        if levels != mip_count(res) {
            return None;
        }
        for _ in 0..levels {
            let len = u32_at(&mut at)? as usize;
            map.push(body.get(at..at + len)?.to_vec());
            at += len;
        }
    }
    (at == body.len()).then(|| CookedPark4kSet {
        layer: def.layer,
        slot: def.slot.to_string(),
        id: def.id.to_string(),
        res,
        maps,
        mean_rgb: [f[0], f[1], f[2]],
        mean_rough: f[3],
        mean_ao: f[4],
        mean_height: f[5],
        size_m: [f[6], f[7]],
        from_cache: true,
        ms: 0.0,
    })
}

/// [`cook`] through the binary cache (`EO_PARK_TEXTURES_4K_CACHE`, else
/// `cache_dir/park-textures-4k/`). Always verifies source file presence & sizes
/// under `root` before accepting a cache hit so missing downloads fall back
/// cleanly.
pub fn load_cached(root: &Path, def: &Park4kSetDef, cache_dir: Option<&Path>) -> Result<CookedPark4kSet> {
    let t = std::time::Instant::now();
    let man = Park4kManifest::get();
    let a = man
        .asset(def.id)
        .ok_or_else(|| anyhow!("{} is not in the park-textures-4k manifest", def.id))?;
    check_asset_sizes(root, a)?;
    let file = cache_root(cache_dir)
        .map(|c| c.join(format!("{:02}-{}-{}.eop4k", def.layer, def.id, cache_key(def, a))));
    if let Some(f) = &file {
        if let Ok(bytes) = std::fs::read(f) {
            if let Some(mut s) = decode_cache(&bytes, def) {
                s.ms = t.elapsed().as_secs_f64() * 1e3;
                return Ok(s);
            }
        }
    }
    let s = cook(root, def)?;
    if let Some(f) = &file {
        let _ = std::fs::create_dir_all(f.parent().unwrap());
        let tmp = f.with_extension("tmp");
        if std::fs::write(&tmp, encode_cache(&s)).is_ok() {
            let _ = std::fs::rename(&tmp, f);
        }
    }
    Ok(s)
}

/// Load (or cook and cache) all 10 true-4K park layers in exact `0..9` order.
pub fn load_all_cached(root: &Path, cache_dir: Option<&Path>) -> Result<Vec<CookedPark4kSet>> {
    available(root)?;
    let mut out = Vec::with_capacity(SETS.len());
    for def in &SETS {
        out.push(load_cached(root, def, cache_dir)?);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn root_defaults_to_external() {
        let repo = eo_data::DataPaths::discover().expect("the repository").repo_root;
        match std::env::var_os(EXTERNAL_SET.env).filter(|v| !v.is_empty()) {
            Some(v) => assert_eq!(root(), Some(PathBuf::from(v))),
            None => assert_eq!(root(), Some(repo.join("external").join("park-textures-4k"))),
        }
    }

    #[test]
    fn manifest_names_all_10_4k_sets_with_cc0_licence_and_digests() {
        let man = Park4kManifest::get();
        assert_eq!(man.assets.len(), LAYER_COUNT);
        for (i, def) in SETS.iter().enumerate() {
            assert_eq!(def.layer as usize, i);
            let a = man.by_layer(def.layer).unwrap_or_else(|| panic!("layer {} missing", def.layer));
            assert_eq!(a.id, def.id);
            assert_eq!(a.slot, def.slot);
            assert_eq!(a.licence, "CC0-1.0", "{}", a.id);
            assert!(a.page.starts_with("https://polyhaven.com/a/"), "{}", a.page);
            assert!(!a.authors.is_empty(), "{}", a.id);
            assert!(a.size_m[0] > 0.0 && a.size_m[1] > 0.0, "{}", a.id);
            for role in ["albedo", "normal", "arm", "height"] {
                let f = a.file(role).unwrap_or_else(|| panic!("{} missing {role}", a.id));
                assert_eq!(f.resolution, "4k", "{} {role}", a.id);
                assert_eq!((f.width, f.height), (TEX_RES, TEX_RES), "{} {role}", a.id);
                assert_eq!(f.sha256.len(), 64, "{} {role}", a.id);
                assert!(f.bytes > 0, "{} {role}", a.id);
                assert!(f.url.starts_with("https://dl.polyhaven.org/"), "{} {role}", a.id);
                assert!(!f.path.contains("..") && !f.path.starts_with('/'), "{}", f.path);
            }
        }
        assert!(man.downloaded_bytes > 100_000_000 && man.downloaded_bytes < 1_000_000_000);
    }

    #[test]
    fn mip_chain_4096_stops_at_one_block() {
        assert_eq!(mip_count(4096), 11);
        assert_eq!(mip_count(2048), 10);
    }

    #[test]
    fn missing_root_reports_unavailable_cleanly() {
        let missing = Path::new("/nonexistent/eo-park-textures-4k-missing");
        assert!(available(missing).is_err());
        assert!(load_cached(missing, &SETS[0], None).is_err());
        assert!(load_all_cached(missing, None).is_err());
    }

    #[test]
    fn setup_assets_registers_park_textures_4k() {
        let repo = eo_data::DataPaths::discover().expect("the repository").repo_root;
        let script = std::fs::read_to_string(repo.join("scripts/setup-assets.py")).expect("setup-assets.py");
        assert!(script.contains("('park-textures-4k', 'EO_PARK_TEXTURES_4K_ROOT', 'native/assets/park-textures-4k-manifest.json')"));
        assert!(script.contains("'park-textures-4k': plan_cc0"));
    }

    #[test]
    fn cache_roundtrip_and_corruption_rejection() {
        let def = &SETS[0];
        let mut maps: [Vec<Vec<u8>>; 3] = [vec![], vec![], vec![]];
        for m in 0..3 {
            for k in 0..mip_count(TEX_RES) {
                maps[m].push(vec![m as u8 + k as u8; 16]);
            }
        }
        let sample = CookedPark4kSet {
            layer: def.layer,
            slot: def.slot.to_string(),
            id: def.id.to_string(),
            res: TEX_RES,
            maps,
            mean_rgb: [0.3, 0.25, 0.2],
            mean_rough: 0.85,
            mean_ao: 0.78,
            mean_height: 0.51,
            size_m: [1.85, 1.85],
            from_cache: false,
            ms: 1.0,
        };
        let mut encoded = encode_cache(&sample);
        let decoded = decode_cache(&encoded, def).expect("valid cache decode");
        assert!(decoded.from_cache);
        assert_eq!(decoded.layer, 0);
        assert_eq!(decoded.res, 4096);
        assert_eq!(decoded.size_m, [1.85, 1.85]);
        assert_eq!(decoded.maps[0].len(), 11);

        // Flip one payload byte -> trailing SHA-256 must reject.
        encoded[16] ^= 0xFF;
        assert!(decode_cache(&encoded, def).is_none());
    }

    /// Live cook & cache-warm verification across all 10 true-4K sets (run in `--release -- --ignored --nocapture`).
    #[test]
    #[ignore]
    fn cook_and_warm_all_10_4k_sets_into_cache() {
        let r = root().expect("park-textures-4k root");
        available(&r).expect("park-textures-4k downloads present");
        let default_cache = crate::default_cache_dir();
        let sets = load_all_cached(&r, Some(&default_cache)).expect("cook all 10 4K sets");
        assert_eq!(sets.len(), LAYER_COUNT);
        let mut total_bytes = 0u64;
        for (i, s) in sets.iter().enumerate() {
            assert_eq!(s.layer as usize, i);
            assert_eq!(s.res, TEX_RES);
            assert_eq!(s.maps[0].len(), 11);
            assert_eq!(s.maps[1].len(), 11);
            assert_eq!(s.maps[2].len(), 11);
            // Mip 0 at 4096x4096: 1024x1024 BC blocks x 16 bytes = 16,777,216 bytes each.
            assert_eq!(s.maps[0][0].len(), 16_777_216);
            assert_eq!(s.maps[1][0].len(), 16_777_216);
            assert_eq!(s.maps[2][0].len(), 16_777_216);
            assert!(s.mean_rgb.iter().all(|&c| c > 0.005 && c < 0.99));
            assert!(s.mean_rough > 0.05 && s.mean_rough <= 1.0);
            assert!(s.mean_ao > 0.1 && s.mean_ao <= 1.0);
            assert!(s.mean_height > 0.05 && s.mean_height < 0.98);
            total_bytes += s.bytes();
            eprintln!(
                "L{:02} {:<26} ({:<25}) {:.1} MB | size={:.3}x{:.3}m | mean_rgb=[{:.3},{:.3},{:.3}] rough={:.3} ao={:.3} h={:.3} | {} in {:.0} ms",
                s.layer,
                s.slot,
                s.id,
                s.bytes() as f64 / 1e6,
                s.size_m[0],
                s.size_m[1],
                s.mean_rgb[0],
                s.mean_rgb[1],
                s.mean_rgb[2],
                s.mean_rough,
                s.mean_ao,
                s.mean_height,
                if s.from_cache { "cache" } else { "cooked" },
                s.ms
            );
        }
        eprintln!("Total 4K BC7/BC5 payload: {:.1} MB across {} layers", total_bytes as f64 / 1e6, sets.len());
        // Second pass must hit the warm binary cache on all 10 layers.
        let cached = load_all_cached(&r, Some(&default_cache)).expect("reload all 10 from cache");
        assert!(cached.iter().all(|s| s.from_cache));
    }
}
