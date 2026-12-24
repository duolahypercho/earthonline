//! the CC0 texture sets (Poly Haven, ambientCG) the renderer reads from a
//! folder Git does not track, verified, decoded and block-compressed once.
//!
//! * **Provenance**: `native/assets/cc0-manifest.json` (written by
//!   `native/tools/fetch-cc0.mjs`) lists every downloaded file with its source,
//!   asset page, authors as the site lists them, licence, resolution,
//!   download URL, size and SHA-256. Files are read from
//!   `<repo>/external/cc0` (git-ignored, filled by `scripts/setup-assets.py`),
//!   or from the folder `EO_CC0_ROOT` names instead. A file is decoded only
//!   after its SHA-256 equals the manifest's; nothing is tracked by Git.
//!   Without the downloads `available()` is false and the renderer keeps its
//!   own materials.
//! * **Cook**: each set becomes three square maps of `res` px with a mip
//!   chain down to 4 x 4: albedo (BC7, sRGB; decals carry their opacity in
//!   alpha), tangent normal (BC5, OpenGL +y up), and RHM (BC7: R roughness,
//!   G ambient occlusion, B height, A metalness). Mips are averaged in linear
//!   light (albedo), renormalised (normals) or as stored (the rest). The
//!   result is cached under `cache/cc0/` (key: cook version + the set's file
//!   digests; payload SHA-256 at the end, a damaged file is re-cooked); a
//!   cache hit reads no source file but still requires every source file to
//!   be present with the manifest's size.
//! * **Layers**: `MATERIAL_SETS` (4096 px by default; 2048 px with
//!   `--no-cc0-4k` / `--cc0-res 2048`) and `DECAL_SETS` (1024 px) fix the
//!   texture array layer of every set; eo-render maps the game's material
//!   classes onto them.

use anyhow::{Context, Result, anyhow, bail};
use sha2::{Digest, Sha256};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};

/// The repository's provenance manifest (small JSON, tracked).
pub const MANIFEST_JSON: &str = include_str!("../../assets/cc0-manifest.json");
/// Bump when the cooked layout or the encoder settings change.
pub const COOK_VERSION: &str = "eo-cc0-cook-v1";
pub const MATERIAL_RES_2K: u32 = 2048;
pub const MATERIAL_RES_4K: u32 = 4096;
pub const MATERIAL_RES: u32 = MATERIAL_RES_4K;
pub const DECAL_RES: u32 = 1024;
/// Smallest mip kept (one BC block).
pub const MIN_MIP: u32 = 4;

static RUNTIME_MATERIAL_RES: AtomicU32 = AtomicU32::new(MATERIAL_RES);
/// (`--rough-mips` / `--no-rough-mips`, SU9) Fold normal-map mip variance into
/// roughness mips at cook time (Toksvig 2005 / GGX slope-variance filtering).
static ROUGH_MIPS: AtomicBool = AtomicBool::new(false);

/// Whether Toksvig normal-variance → roughness mip folding is enabled (`--rough-mips`).
pub fn rough_mips() -> bool {
    ROUGH_MIPS.load(Ordering::Relaxed)
}

/// Enable or disable Toksvig normal-variance → roughness mip folding (`--rough-mips` / `--no-rough-mips`).
pub fn set_rough_mips(on: bool) {
    ROUGH_MIPS.store(on, Ordering::Relaxed);
}

/// Active CC0 material texture resolution (4096 by default; 2048 with `--no-cc0-4k` / `--cc0-res 2048`).
pub fn material_res() -> u32 {
    RUNTIME_MATERIAL_RES.load(Ordering::Relaxed)
}

/// Set the active CC0 material texture resolution (`MATERIAL_RES_2K` or `MATERIAL_RES_4K`).
pub fn set_material_res(res: u32) -> Result<()> {
    match res {
        MATERIAL_RES_2K | MATERIAL_RES_4K => {
            RUNTIME_MATERIAL_RES.store(res, Ordering::Relaxed);
            Ok(())
        }
        _ => bail!("CC0 material resolution must be {MATERIAL_RES_2K} or {MATERIAL_RES_4K}, got {res}"),
    }
}

#[derive(Clone, Debug)]
pub struct Cc0File {
    pub role: String,
    pub path: String,
    pub bytes: u64,
    pub sha256: String,
    pub resolution: String,
    pub url: Option<String>,
    pub archive: Option<String>,
}

/// Whether a manifest file resolution string is at least 4K (`4k`, `4K-JPG`, `4K-PNG`, `8k`, ...).
pub fn is_4k_resolution(res: &str) -> bool {
    let lower = res.to_ascii_lowercase();
    lower == "4k" || lower.starts_with("4k-") || lower == "8k" || lower.starts_with("8k-")
}

#[derive(Clone, Debug)]
pub struct Cc0Asset {
    pub source: String,
    pub id: String,
    pub page: String,
    pub authors: Vec<String>,
    pub licence: String,
    /// Real-world size of one repeat (Poly Haven's `dimensions`), metres; empty when the site gives none.
    pub size_m: Vec<f64>,
    pub use_: String,
    pub files: Vec<Cc0File>,
}

impl Cc0Asset {
    pub fn file(&self, role: &str) -> Option<&Cc0File> {
        self.files.iter().find(|f| f.role == role)
    }
}

pub struct Cc0Manifest {
    pub assets: Vec<Cc0Asset>,
    pub downloaded_bytes: u64,
}

impl Cc0Manifest {
    pub fn get() -> &'static Cc0Manifest {
        static M: OnceLock<Cc0Manifest> = OnceLock::new();
        M.get_or_init(|| Self::parse(MANIFEST_JSON).expect("native/assets/cc0-manifest.json"))
    }

    pub fn parse(text: &str) -> Result<Self> {
        let v: serde_json::Value = serde_json::from_str(text)?;
        let s = |x: &serde_json::Value| x.as_str().unwrap_or_default().to_string();
        let mut assets = vec![];
        for a in v["assets"].as_array().ok_or_else(|| anyhow!("cc0 manifest: no assets"))? {
            let files = a["files"]
                .as_array()
                .ok_or_else(|| anyhow!("cc0 manifest: asset without files"))?
                .iter()
                .map(|f| Cc0File {
                    role: s(&f["role"]),
                    path: s(&f["path"]),
                    bytes: f["bytes"].as_u64().unwrap_or(0),
                    sha256: s(&f["sha256"]),
                    resolution: s(&f["resolution"]),
                    url: f["url"].as_str().map(|u| u.to_string()),
                    archive: f["archive"].as_str().map(|u| u.to_string()),
                })
                .collect();
            assets.push(Cc0Asset {
                source: s(&a["source"]),
                id: s(&a["id"]),
                page: s(&a["page"]),
                authors: a["authors"].as_array().map(|x| x.iter().map(s).collect()).unwrap_or_default(),
                licence: s(&a["licence"]),
                size_m: a["size_m"].as_array().map(|x| x.iter().filter_map(|v| v.as_f64()).collect()).unwrap_or_default(),
                use_: s(&a["use"]),
                files,
            });
        }
        Ok(Self { assets, downloaded_bytes: v["downloadedBytes"].as_u64().unwrap_or(0) })
    }

    pub fn asset(&self, id: &str) -> Option<&Cc0Asset> {
        self.assets.iter().find(|a| a.id == id)
    }
}

/// The sets' folder this run: the one `EO_CC0_ROOT` names, else
/// `<repo>/external/cc0`; None when neither is known (the sets are then not used).
pub fn root() -> Option<PathBuf> {
    eo_data::external::CC0.root()
}

/// Where cooked sets are cached: `EO_CC0_CACHE`, else `cc0/` under the
/// native cache folder given (none: no cache).
pub fn cache_root(native_cache: Option<&Path>) -> Option<PathBuf> {
    if let Ok(p) = std::env::var("EO_CC0_CACHE") {
        return Some(PathBuf::from(p));
    }
    native_cache.map(|c| c.join("cc0"))
}

/// What one set is drawn as.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SetKind {
    Material,
    Decal,
}

/// How a set's repeat size is found: the site's measured size, or (sets the
/// site gives no size for) the dominant period of its height map along v
/// equal to `metres` (a clapboard's exposure, a shingle course).
#[derive(Clone, Copy, Debug)]
pub enum Scale {
    Site,
    PeriodV(f32),
    Metres([f32; 2]),
}

#[derive(Clone, Copy, Debug)]
pub struct SetDef {
    pub id: &'static str,
    pub kind: SetKind,
    pub scale: Scale,
    /// Roughness when the set has no roughness map.
    pub rough_default: f32,
}

const fn m(id: &'static str) -> SetDef {
    SetDef { id, kind: SetKind::Material, scale: Scale::Site, rough_default: 0.8 }
}
const fn mp(id: &'static str, period: f32, rough: f32) -> SetDef {
    SetDef { id, kind: SetKind::Material, scale: Scale::PeriodV(period), rough_default: rough }
}
const fn d(id: &'static str, size: [f32; 2]) -> SetDef {
    SetDef { id, kind: SetKind::Decal, scale: Scale::Metres(size), rough_default: 0.7 }
}

/// Texture array layer order of the material sets (eo-render names them CC0_L_*).
/// The kit's clapboard board is 0.15 m and its shingle course 0.14 m
/// (kit-material-specs.json `painted-clapboard` / `cedar-shingle`).
pub const MATERIAL_SETS: [SetDef; 36] = [
    m("white_stucco"),
    mp("WoodSiding009", 0.15, 0.62),
    mp("Planks010", 0.15, 0.75),
    mp("WoodSiding011", 0.14, 0.78),
    m("red_bricks_04"),
    m("brick_wall_006"),
    m("yellow_bricks"),
    m("white_sandstone_blocks_02"),
    m("concrete_wall_008"),
    m("wood_textured_concrete"),
    m("corrugated_iron_02"),
    m("box_profile_metal_sheet"),
    m("rectangular_facade_tiles"),
    m("concrete_block_wall"),
    m("painted_metal_shutter"),
    m("tarred_gravel"),
    m("clay_roof_tiles_02"),
    m("worn_asphalt"),
    m("road_damaged"),
    m("clean_asphalt"),
    m("dirty_concrete"),
    m("concrete_floor_worn_001"),
    m("herringbone_pavement"),
    m("patterned_concrete_pavers"),
    m("cobblestone_floor_08"),
    m("leafy_grass"),
    m("withered_grass"),
    m("park_dirt"),
    m("gravel_floor_03"),
    m("forest_floor"),
    m("coast_sand_04"),
    m("damp_beach_sand"),
    // ambientCG gives no size; a lawn scan of about 1.6 m (blade length against the frame).
    SetDef { id: "Grass004", kind: SetKind::Material, scale: Scale::Metres([1.6, 1.6]), rough_default: 0.9 },
    // Poly Haven granite block wall (fetched & verified in cc0-manifest.json; granite towers, plinths, shore armour).
    m("granite_wall"),
    // Poly Haven painted metal plate (Golden Gate Bridge, Bay Bridge, landmark & architectural steel in MODE_PAINTED).
    m("blue_metal_plate"),
    // ambientCG photovoltaic panel (the fuel station's roof array, `--gas-station`; no existing set draws one).
    m("SolarPanel001"),
];

/// Decal layers: the size one decal (or one repeat of a tiling mask) covers on
/// the ground or wall (metres, u x v). These are the sizes of the scanned
/// pieces (a cast-iron cover with its frame, a gum scatter, a stain field),
/// not street geometry: where a placement needs a street dimension it reads
/// the California standards table (cc0_decals.rs).
pub const DECAL_SETS: [SetDef; 14] = [
    d("AsphaltDamage001", [3.2, 3.2]),
    d("ManholeCover001", [0.9, 0.9]),
    d("ManholeCover003", [0.9, 0.9]),
    d("ChewingGum001", [1.2, 1.2]),
    d("Leaking001", [1.6, 0.8]),
    d("Leaking003", [1.6, 0.8]),
    // cc0 v2: street and wall wear.
    d("ManholeCover006", [0.9, 0.9]),
    d("ChewingGum002", [1.2, 1.2]),
    // ambientCG gives 180 x 45 cm (excavator tracks in sand): a tread mask, compressed across a tyre.
    d("TireTracks001", [1.8, 0.45]),
    // Tiling masks: stain blotches (oil), mottled dirt (inside slabs), rising grime, worn paint.
    d("SurfaceImperfections002", [2.5, 2.5]),
    d("SurfaceImperfections008", [1.5, 1.5]),
    // (1024 x 256 px: a 4:1 strip.)
    d("Leaking008", [3.2, 0.8]),
    d("Grate002", [0.9, 0.9]),
    d("RoadLines004", [0.6, 0.6]),
];

/// (`--detail-layer`, Priority 3 / SU3) 8 substrate-matched 1024×1024 high-pass micro-detail
/// normal/roughness/cavity sets derived directly from verified CC0-1.0 4K scans in the manifest.
/// Slot order: 0 concrete, 1 asphalt, 2 stucco/plaster, 3 stone/granite, 4 brick, 5 wood, 6 metal, 7 organic.
pub const DETAIL_LAYER_COUNT: usize = 8;
pub const DETAIL_SOURCES: [&str; DETAIL_LAYER_COUNT] = [
    "concrete_floor_worn_001",
    "worn_asphalt",
    "white_stucco",
    "granite_wall",
    "red_bricks_04",
    "Planks010",
    "blue_metal_plate",
    "park_dirt",
];

/// Opt-in 4K station material sets (`--subway-art`; loaded by `eo-render` only
/// when station textures are enabled, after set A's loaded sets). Each entry
/// uses `SetKind::Material` so it cooks at 4096 px by default and switches
/// cleanly to 2048 px with `--no-cc0-4k` / `--cc0-res 2048`.
pub const STATION_SETS: [SetDef; 6] = [
    SetDef { id: "Marble012", kind: SetKind::Material, scale: Scale::Metres([1.0, 1.0]), rough_default: 0.3 },
    m("plastered_wall_02"),
    SetDef { id: "Metal009", kind: SetKind::Material, scale: Scale::Metres([1.0, 1.0]), rough_default: 0.32 },
    // 6 x 6 grid of 0.30 m (12 in) yellow ADA truncated-dome warning tiles (5 x 5 domes per tile).
    SetDef { id: "TactilePaving003", kind: SetKind::Material, scale: Scale::Metres([1.8, 1.8]), rough_default: 0.55 },
    // Seamless monolithic raw architectural cast concrete (William Mitchell reliefs & platform coping).
    SetDef { id: "Concrete042A", kind: SetKind::Material, scale: Scale::Metres([2.0, 2.0]), rough_default: 0.85 },
    // Seamless honed speckled crystalline granite (Embarcadero Carnelian granite floors, walls, piers & fascia beams).
    SetDef { id: "Granite001B", kind: SetKind::Material, scale: Scale::Metres([1.0, 1.0]), rough_default: 0.66 },
];

/// One cooked set: BC blocks per mip (mip 0 = `res`), and the measures the
/// shaders normalise by.
#[derive(Clone, Debug)]
pub struct CookedSet {
    pub id: String,
    pub kind: SetKind,
    pub res: u32,
    /// BC7 sRGB albedo (+ opacity), BC5 normal, BC7 RHM; [map][mip].
    pub maps: [Vec<Vec<u8>>; 3],
    /// Linear mean albedo (opacity-weighted for decals).
    pub mean_rgb: [f32; 3],
    pub mean_rough: f32,
    pub mean_ao: f32,
    pub mean_height: f32,
    /// One repeat (or one decal), metres, u x v.
    pub size_m: [f32; 2],
    pub from_cache: bool,
    pub ms: f64,
}

impl CookedSet {
    /// The largest height any texel of any level can decode to (RHM's blue), 0 to 1.
    pub fn height_max(&self) -> f32 {
        self.maps[2].iter().map(|level| crate::bc7::blocks_blue_max(level)).max().map_or(1.0, |m| f32::from(m) / 255.0)
    }

    pub fn bytes(&self) -> u64 {
        self.maps.iter().flatten().map(|v| v.len() as u64).sum()
    }
}

/// Mip count from `res` down to `MIN_MIP`.
pub fn mip_count(res: u32) -> u32 {
    res.ilog2() - MIN_MIP.ilog2() + 1
}

/// Every source file of every set present with the manifest's size (no hash: that is checked when cooking).
pub fn available(root: &Path) -> Result<()> {
    if !root.is_dir() {
        bail!("{} is not there", root.display());
    }
    let man = Cc0Manifest::get();
    for def in MATERIAL_SETS.iter().chain(DECAL_SETS.iter()) {
        let a = man.asset(def.id).ok_or_else(|| anyhow!("{} is not in the manifest", def.id))?;
        for f in a.files.iter().filter(|f| f.role != "archive") {
            let p = root.join(&f.path);
            let len = std::fs::metadata(&p).with_context(|| format!("{} missing", p.display()))?.len();
            if len != f.bytes {
                bail!("{} is {len} B, the manifest records {}", p.display(), f.bytes);
            }
        }
    }
    Ok(())
}

fn read_verified(root: &Path, f: &Cc0File) -> Result<Vec<u8>> {
    let p = root.join(&f.path);
    let bytes = std::fs::read(&p).with_context(|| format!("reading {}", p.display()))?;
    let got: String = Sha256::digest(&bytes).iter().map(|b| format!("{b:02x}")).collect();
    if got != f.sha256 {
        bail!("{} has SHA-256 {got}, the manifest records {}", p.display(), f.sha256);
    }
    Ok(bytes)
}

fn srgb_to_linear(c: f32) -> f32 {
    if c <= 0.04045 { c / 12.92 } else { ((c + 0.055) / 1.055).powf(2.4) }
}
fn linear_to_srgb(c: f32) -> f32 {
    if c <= 0.0031308 { c * 12.92 } else { 1.055 * c.powf(1.0 / 2.4) - 0.055 }
}

/// A decoded image as float channels.
struct Img {
    w: usize,
    h: usize,
    c: usize,
    px: Vec<f32>,
}

impl Img {
    fn decode(bytes: &[u8], channels: usize) -> Result<Self> {
        if bytes.starts_with(b"\x89PNG\r\n\x1a\n") {
            let mut dec = png::Decoder::new(std::io::Cursor::new(bytes));
            dec.set_transformations(png::Transformations::EXPAND | png::Transformations::STRIP_16);
            let mut reader = dec.read_info()?;
            let mut buf = vec![0u8; reader.output_buffer_size().ok_or_else(|| anyhow!("png: unknown buffer size"))?];
            let info = reader.next_frame(&mut buf)?;
            let data = &buf[..info.buffer_size()];
            let (w, h) = (info.width as usize, info.height as usize);
            let c = channels.min(3);
            let px = match (info.color_type, c) {
                (png::ColorType::Grayscale, 1) => data.iter().map(|&v| v as f32 / 255.0).collect(),
                (png::ColorType::Grayscale, _) => data.iter().flat_map(|&v| { let f = v as f32 / 255.0; [f, f, f] }).collect(),
                (png::ColorType::GrayscaleAlpha, 1) => data.chunks_exact(2).map(|p| p[0] as f32 / 255.0).collect(),
                (png::ColorType::GrayscaleAlpha, _) => data.chunks_exact(2).flat_map(|p| { let f = p[0] as f32 / 255.0; [f, f, f] }).collect(),
                (png::ColorType::Rgb, 1) => data.chunks_exact(3).map(|p| p[0] as f32 / 255.0).collect(),
                (png::ColorType::Rgb, _) => data.iter().map(|&v| v as f32 / 255.0).collect(),
                (png::ColorType::Rgba, 1) => data.chunks_exact(4).map(|p| p[0] as f32 / 255.0).collect(),
                (png::ColorType::Rgba, _) => data.chunks_exact(4).flat_map(|p| [p[0] as f32 / 255.0, p[1] as f32 / 255.0, p[2] as f32 / 255.0]).collect(),
                (other, _) => bail!("png: unsupported color type {other:?}"),
            };
            return Ok(Self { w, h, c, px });
        }
        let (w, h, rgb) = crate::jpeg::decode_rgb(bytes)?;
        let px = match channels {
            1 => rgb.chunks(3).map(|p| p[0] as f32 / 255.0).collect(),
            _ => rgb.iter().map(|&b| b as f32 / 255.0).collect(),
        };
        Ok(Self { w, h, c: channels.min(3), px })
    }

    /// Box / bilinear resample to `res` x `res` (area average when shrinking).
    fn resample(&self, res: usize) -> Img {
        if self.w == res && self.h == res {
            return Img { w: res, h: res, c: self.c, px: self.px.clone() };
        }
        let mut out = vec![0f32; res * res * self.c];
        let (fx, fy) = (self.w as f32 / res as f32, self.h as f32 / res as f32);
        for y in 0..res {
            for x in 0..res {
                let (x0, x1) = (x as f32 * fx, (x + 1) as f32 * fx);
                let (y0, y1) = (y as f32 * fy, (y + 1) as f32 * fy);
                if fx <= 1.0 && fy <= 1.0 {
                    // Upsampling: bilinear at the texel centre (wrapping: the sets tile).
                    let sx = (x as f32 + 0.5) * fx - 0.5;
                    let sy = (y as f32 + 0.5) * fy - 0.5;
                    let (ix, iy) = (sx.floor(), sy.floor());
                    let (tx, ty) = (sx - ix, sy - iy);
                    let wrap = |v: i64, n: usize| v.rem_euclid(n as i64) as usize;
                    for c in 0..self.c {
                        let g = |xx: i64, yy: i64| self.px[(wrap(yy, self.h) * self.w + wrap(xx, self.w)) * self.c + c];
                        let (ix, iy) = (ix as i64, iy as i64);
                        let a = g(ix, iy) * (1.0 - tx) + g(ix + 1, iy) * tx;
                        let b = g(ix, iy + 1) * (1.0 - tx) + g(ix + 1, iy + 1) * tx;
                        out[(y * res + x) * self.c + c] = a * (1.0 - ty) + b * ty;
                    }
                } else {
                    let (sx0, sx1) = (x0.floor() as usize, (x1.ceil() as usize).min(self.w));
                    let (sy0, sy1) = (y0.floor() as usize, (y1.ceil() as usize).min(self.h));
                    let mut acc = [0f32; 3];
                    let mut n = 0f32;
                    for sy in sy0..sy1.max(sy0 + 1) {
                        for sx in sx0..sx1.max(sx0 + 1) {
                            for c in 0..self.c {
                                acc[c] += self.px[(sy.min(self.h - 1) * self.w + sx.min(self.w - 1)) * self.c + c];
                            }
                            n += 1.0;
                        }
                    }
                    for c in 0..self.c {
                        out[(y * res + x) * self.c + c] = acc[c] / n;
                    }
                }
            }
        }
        Img { w: res, h: res, c: self.c, px: out }
    }
}

/// The dominant period (in rows) of a height map's row means: the first
/// strong peak of the autocorrelation (clapboard exposure, shingle course).
fn dominant_period_rows(h: &Img) -> Option<f32> {
    let rows: Vec<f32> = (0..h.h).map(|y| (0..h.w).map(|x| h.px[(y * h.w + x) * h.c]).sum::<f32>() / h.w as f32).collect();
    let mean = rows.iter().sum::<f32>() / rows.len() as f32;
    let d: Vec<f32> = rows.iter().map(|r| r - mean).collect();
    let n = d.len();
    let var: f32 = d.iter().map(|v| v * v).sum::<f32>();
    if var <= 1e-9 {
        return None;
    }
    let ac = |lag: usize| (0..n).map(|i| d[i] * d[(i + lag) % n]).sum::<f32>() / var;
    let lags: Vec<(usize, f32)> = (n / 64..n / 2).map(|l| (l, ac(l))).collect();
    let best = lags.iter().map(|x| x.1).fold(f32::MIN, f32::max);
    if best < 0.2 {
        return None;
    }
    for k in 1..lags.len() - 1 {
        let (l, v) = lags[k];
        if v >= lags[k - 1].1 && v >= lags[k + 1].1 && v > 0.6 * best {
            // Parabolic refinement of the peak.
            let (a, b, c) = (lags[k - 1].1, v, lags[k + 1].1);
            let den = a - 2.0 * b + c;
            let off = if den.abs() > 1e-9 { 0.5 * (a - c) / den } else { 0.0 };
            return Some(l as f32 + off.clamp(-0.5, 0.5));
        }
    }
    None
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
                let mut v = s.map(|a| a / 4.0);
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

/// Build normal and RHM mip chains together.
///
/// When `toksvig` is `false`, preserves the baseline independent box-average +
/// normal renormalisation. When `toksvig` is `true` (`--rough-mips`, SU9),
/// carries the un-normalised average 3D normal vector across mip levels and
/// folds the lost normal-distribution variance (`2 * (1 - |N_avg|) / |N_avg|`)
/// into the GGX variance (`r^4`) of each RHM roughness mip (`RHM.r`), eliminating
/// distant specular shimmer and false glossy falloff at zero runtime GPU cost.
pub fn mips_normal_and_rough(
    base_nrm: Vec<[f32; 4]>,
    base_rhm: Vec<[f32; 4]>,
    res: usize,
    toksvig: bool,
) -> (Vec<Vec<[f32; 4]>>, Vec<Vec<[f32; 4]>>) {
    if !toksvig {
        return (mips_rgba(base_nrm, res, true), mips_rgba(base_rhm, res, false));
    }
    let mut avg_n: Vec<[f32; 3]> = base_nrm
        .iter()
        .map(|p| {
            let nx = p[0] * 2.0 - 1.0;
            let ny = p[1] * 2.0 - 1.0;
            let nz = (1.0 - nx * nx - ny * ny).max(0.0).sqrt();
            let len = (nx * nx + ny * ny + nz * nz).sqrt().max(1e-6);
            [nx / len, ny / len, nz / len]
        })
        .collect();
    let mut avg_a2: Vec<f32> = base_rhm
        .iter()
        .map(|p| {
            let r = p[0].clamp(0.0, 1.0);
            let a = r * r;
            a * a
        })
        .collect();
    let mut nrm_chain = vec![base_nrm];
    let mut rhm_chain = vec![base_rhm];
    let mut r = res;
    while r > MIN_MIP as usize {
        let h = r / 2;
        let prev_rhm = rhm_chain.last().unwrap();
        let mut next_avg_n = vec![[0f32; 3]; h * h];
        let mut next_avg_a2 = vec![0f32; h * h];
        let mut next_nrm = vec![[0f32; 4]; h * h];
        let mut next_rhm = vec![[0f32; 4]; h * h];
        for y in 0..h {
            for x in 0..h {
                let mut sn = [0f32; 3];
                let mut sa2 = 0f32;
                let mut srhm = [0f32; 4];
                for (dx, dy) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
                    let idx = (2 * y + dy) * r + 2 * x + dx;
                    let nv = avg_n[idx];
                    sn[0] += nv[0];
                    sn[1] += nv[1];
                    sn[2] += nv[2];
                    sa2 += avg_a2[idx];
                    let pr = prev_rhm[idx];
                    for c in 0..4 {
                        srhm[c] += pr[c];
                    }
                }
                let an = [sn[0] * 0.25, sn[1] * 0.25, sn[2] * 0.25];
                let len = (an[0] * an[0] + an[1] * an[1] + an[2] * an[2]).sqrt();
                let inv_len = 1.0 / len.max(1e-6);
                let ux = (an[0] * inv_len).clamp(-1.0, 1.0);
                let uy = (an[1] * inv_len).clamp(-1.0, 1.0);
                let base_a2 = sa2 * 0.25;
                let r_len = len.clamp(0.05, 1.0);
                let toksvig_a2 = if r_len >= 0.99999 { 0.0 } else { 2.0 * (1.0 - r_len) / r_len };
                let combined_a2 = (base_a2 + toksvig_a2).clamp(0.0, 1.0);
                let rough_out = combined_a2.powf(0.25).clamp(0.0, 1.0);

                let dst = y * h + x;
                next_avg_n[dst] = an;
                next_avg_a2[dst] = base_a2;
                next_nrm[dst] = [ux * 0.5 + 0.5, uy * 0.5 + 0.5, 0.0, 1.0];
                next_rhm[dst] = [rough_out, srhm[1] * 0.25, srhm[2] * 0.25, srhm[3] * 0.25];
            }
        }
        avg_n = next_avg_n;
        avg_a2 = next_avg_a2;
        nrm_chain.push(next_nrm);
        rhm_chain.push(next_rhm);
        r = h;
    }
    (nrm_chain, rhm_chain)
}

fn to_bytes4(level: &[[f32; 4]], srgb_rgb: bool) -> Vec<u8> {
    let mut out = Vec::with_capacity(level.len() * 4);
    for p in level {
        for c in 0..4 {
            let v = if srgb_rgb && c < 3 { linear_to_srgb(p[c].clamp(0.0, 1.0)) } else { p[c] };
            out.push((v.clamp(0.0, 1.0) * 255.0).round() as u8);
        }
    }
    out
}

fn bc7(level: &[u8], r: u32, alpha: bool) -> Vec<u8> {
    let s = intel_tex_2::RgbaSurface { data: level, width: r, height: r, stride: r * 4 };
    let settings = if alpha { intel_tex_2::bc7::alpha_fast_settings() } else { intel_tex_2::bc7::opaque_fast_settings() };
    intel_tex_2::bc7::compress_blocks(&settings, &s)
}

fn bc5(level: &[[f32; 4]], r: u32) -> Vec<u8> {
    let rg: Vec<u8> = level.iter().flat_map(|p| [(p[0].clamp(0.0, 1.0) * 255.0).round() as u8, (p[1].clamp(0.0, 1.0) * 255.0).round() as u8]).collect();
    let s = intel_tex_2::RgSurface { data: &rg, width: r, height: r, stride: r * 2 };
    intel_tex_2::bc5::compress_blocks(&s)
}

fn set_res(def: &SetDef) -> u32 {
    if def.kind == SetKind::Decal { DECAL_RES } else { material_res() }
}

/// Cache key of one set: cook version, resolution, the set's definition and its files' digests.
fn cache_key(def: &SetDef, a: &Cc0Asset) -> String {
    let mut h = Sha256::new();
    h.update(COOK_VERSION.as_bytes());
    h.update(set_res(def).to_le_bytes());
    if rough_mips() {
        h.update(b"toksvig-v1");
    }
    h.update(format!("{def:?}").as_bytes());
    for f in &a.files {
        h.update(f.role.as_bytes());
        h.update(f.sha256.as_bytes());
    }
    h.finalize().iter().take(10).map(|b| format!("{b:02x}")).collect()
}

/// Decode, resample, build the maps and their mips, block-compress.
pub fn cook(root: &Path, def: &SetDef) -> Result<CookedSet> {
    cook_replacing(root, def, &Default::default())
}

/// `cook` with some files read from elsewhere: `replaced` maps a file's manifest path to the
/// file read in its place, unverified (the A/B of an edited scan, eo-app `bench/lab/assets.rs`).
/// Never cached.
pub fn cook_replacing(root: &Path, def: &SetDef, replaced: &std::collections::BTreeMap<String, PathBuf>) -> Result<CookedSet> {
    let t = std::time::Instant::now();
    let man = Cc0Manifest::get();
    let a = man.asset(def.id).ok_or_else(|| anyhow!("{} is not in the manifest", def.id))?;
    let res = set_res(def) as usize;
    let read = |f: &Cc0File| -> Result<Vec<u8>> {
        match replaced.get(&f.path) {
            Some(p) => std::fs::read(p).with_context(|| format!("reading {}", p.display())),
            None => read_verified(root, f),
        }
    };
    let load = |role: &str, ch: usize| -> Result<Option<Img>> {
        match a.file(role) {
            Some(f) => Ok(Some(Img::decode(&read(f)?, ch).with_context(|| format!("{}: decoding {role}", a.id))?)),
            None => Ok(None),
        }
    };
    let albedo = load("albedo", 3)?.ok_or_else(|| anyhow!("{}: no albedo", a.id))?;
    let normal = load("normal", 3)?.ok_or_else(|| anyhow!("{}: no normal", a.id))?;
    let height = load("height", 1)?;
    // Poly Haven packs AO, roughness, metalness in `arm`; ambientCG ships them apart.
    let arm = load("arm", 3)?;
    let rough = load("roughness", 1)?;
    let ao = load("ao", 1)?;
    let metal = load("metalness", 1)?;
    let opacity = load("opacity", 1)?;
    let (src_w, src_h) = (albedo.w as f32, albedo.h as f32);
    let size_m = match def.scale {
        Scale::Metres(s) => s,
        Scale::Site => {
            let s = &a.size_m;
            if s.len() >= 2 && s[0] > 0.0 && s[1] > 0.0 { [s[0] as f32, s[1] as f32] } else { [2.0, 2.0 * src_h / src_w] }
        }
        Scale::PeriodV(metres) => {
            let hm = height.as_ref().ok_or_else(|| anyhow!("{}: a period scale needs a height map", a.id))?;
            let p = dominant_period_rows(hm).ok_or_else(|| anyhow!("{}: no dominant period in the height map", a.id))?;
            let courses = hm.h as f32 / p;
            let v = courses * metres;
            [v * src_w / src_h, v]
        }
    };
    let albedo = albedo.resample(res);
    let normal = normal.resample(res);
    let height = height.map(|i| i.resample(res));
    let arm = arm.map(|i| i.resample(res));
    let rough = rough.map(|i| i.resample(res));
    let ao = ao.map(|i| i.resample(res));
    let metal = metal.map(|i| i.resample(res));
    let opacity = opacity.map(|i| i.resample(res));
    let n = res * res;
    let lut: Vec<f32> = (0..256).map(|i| srgb_to_linear(i as f32 / 255.0)).collect();
    let lin = |v: f32| lut[(v * 255.0).round().clamp(0.0, 255.0) as usize];
    let mut alb = vec![[0f32; 4]; n];
    let mut nrm = vec![[0f32; 4]; n];
    let mut rhm = vec![[0f32; 4]; n];
    let (mut sum, mut wsum) = ([0f64; 3], 0f64);
    let (mut sr, mut sa, mut sh) = (0f64, 0f64, 0f64);
    for i in 0..n {
        let op = opacity.as_ref().map(|o| o.px[i]).unwrap_or(1.0);
        let c = [lin(albedo.px[i * 3]), lin(albedo.px[i * 3 + 1]), lin(albedo.px[i * 3 + 2])];
        alb[i] = [c[0], c[1], c[2], op];
        for k in 0..3 {
            sum[k] += (c[k] * op) as f64;
        }
        wsum += op as f64;
        nrm[i] = [normal.px[i * 3], normal.px[i * 3 + 1], 0.0, 1.0];
        let r = match (&arm, &rough) {
            (Some(m), _) => m.px[i * 3 + 1],
            (None, Some(r)) => r.px[i],
            _ => def.rough_default,
        };
        let o = match (&arm, &ao) {
            (Some(m), _) => m.px[i * 3],
            (None, Some(a)) => a.px[i],
            _ => 1.0,
        };
        let me = match (&arm, &metal) {
            (Some(m), _) => m.px[i * 3 + 2],
            (None, Some(m)) => m.px[i],
            _ => 0.0,
        };
        let h = height.as_ref().map(|h| h.px[i]).unwrap_or(0.5);
        rhm[i] = [r, o, h, me];
        sr += (r * op) as f64;
        sa += (o * op) as f64;
        sh += (h * op) as f64;
    }
    let w = wsum.max(1e-6);
    let mean_rgb = [(sum[0] / w) as f32, (sum[1] / w) as f32, (sum[2] / w) as f32];
    let decal = def.kind == SetKind::Decal;
    let ca = mips_rgba(alb, res, false);
    let (cn, cr) = mips_normal_and_rough(nrm, rhm, res, rough_mips());
    let mut maps: [Vec<Vec<u8>>; 3] = [vec![], vec![], vec![]];
    for (k, level) in ca.iter().enumerate() {
        let r = (res >> k) as u32;
        maps[0].push(bc7(&to_bytes4(level, true), r, decal));
    }
    for (k, level) in cn.iter().enumerate() {
        maps[1].push(bc5(level, (res >> k) as u32));
    }
    for (k, level) in cr.iter().enumerate() {
        maps[2].push(bc7(&to_bytes4(level, false), (res >> k) as u32, true));
    }
    Ok(CookedSet {
        id: a.id.clone(),
        kind: def.kind,
        res: res as u32,
        maps,
        mean_rgb,
        mean_rough: (sr / w) as f32,
        mean_ao: (sa / w) as f32,
        mean_height: (sh / w) as f32,
        size_m,
        from_cache: false,
        ms: t.elapsed().as_secs_f64() * 1e3,
    })
}

fn encode_cache(s: &CookedSet) -> Vec<u8> {
    let mut out = b"EOCC0001".to_vec();
    out.extend_from_slice(&s.res.to_le_bytes());
    for v in [s.mean_rgb[0], s.mean_rgb[1], s.mean_rgb[2], s.mean_rough, s.mean_ao, s.mean_height, s.size_m[0], s.size_m[1]] {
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

fn decode_cache(bytes: &[u8], def: &SetDef) -> Option<CookedSet> {
    if bytes.len() < 8 + 4 + 32 + 32 || &bytes[..8] != b"EOCC0001" {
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
    if res != set_res(def) {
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
    (at == body.len()).then(|| CookedSet {
        id: def.id.to_string(),
        kind: def.kind,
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

/// `cook` through the cache (`cache_root`: `EO_CC0_CACHE`, else `cache_dir/cc0/`).
pub fn load_cached(root: &Path, def: &SetDef, cache_dir: Option<&Path>) -> Result<CookedSet> {
    let t = std::time::Instant::now();
    let man = Cc0Manifest::get();
    let a = man.asset(def.id).ok_or_else(|| anyhow!("{} is not in the manifest", def.id))?;
    let file = cache_root(cache_dir).map(|c| c.join(format!("{}-{}.eocc", def.id, cache_key(def, a))));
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

/// Extract a seamless zero-mean high-pass micro-detail patch (separable periodic box blur
/// of radius `rad`) so close-range detail normals and roughness deltas carry pure tactile
/// micro-frequency pores/grit with zero macro lighting bias or seam jumps.
pub fn extract_highpass_detail(src_xyr: &[[f32; 3]], res: usize, rad: usize) -> Vec<[f32; 3]> {
    let n = res * res;
    if n == 0 || rad == 0 {
        return src_xyr.to_vec();
    }
    let w = (2 * rad + 1) as f32;
    let mut tmp = vec![[0f32; 3]; n];
    // Horizontal periodic box pass.
    for y in 0..res {
        let row = y * res;
        let mut acc = [0f32; 3];
        for dx in 0..=(2 * rad) {
            let x = (dx + res - rad) % res;
            let p = src_xyr[row + x];
            acc[0] += p[0];
            acc[1] += p[1];
            acc[2] += p[2];
        }
        for x in 0..res {
            tmp[row + x] = [acc[0] / w, acc[1] / w, acc[2] / w];
            let x_old = (x + res - rad) % res;
            let x_new = (x + rad + 1) % res;
            let p_old = src_xyr[row + x_old];
            let p_new = src_xyr[row + x_new];
            for c in 0..3 {
                acc[c] += p_new[c] - p_old[c];
            }
        }
    }
    // Vertical periodic box pass + high-pass subtraction.
    let mut out = vec![[0f32; 3]; n];
    for x in 0..res {
        let mut acc = [0f32; 3];
        for dy in 0..=(2 * rad) {
            let y = (dy + res - rad) % res;
            let p = tmp[y * res + x];
            acc[0] += p[0];
            acc[1] += p[1];
            acc[2] += p[2];
        }
        for y in 0..res {
            let idx = y * res + x;
            let lp = [acc[0] / w, acc[1] / w, acc[2] / w];
            let s = src_xyr[idx];
            out[idx] = [
                (s[0] - lp[0]).clamp(-0.95, 0.95),
                (s[1] - lp[1]).clamp(-0.95, 0.95),
                (s[2] - lp[2]).clamp(-0.5, 0.5),
            ];
            let y_old = (y + res - rad) % res;
            let y_new = (y + rad + 1) % res;
            let p_old = tmp[y_old * res + x];
            let p_new = tmp[y_new * res + x];
            for c in 0..3 {
                acc[c] += p_new[c] - p_old[c];
            }
        }
    }
    out
}

const DETAIL_RADIUS: usize = 16;
const DETAIL_OVERLAP: usize = 32;

fn periodic_road_source(id: &str, enabled: bool) -> bool {
    enabled && id == "worn_asphalt"
}

/// Which detail tiles are cooked seamless: the road's alone, or (`--seamless-detail`) every one.
fn periodic_source(id: &str, roads: bool, every: bool) -> bool {
    every || periodic_road_source(id, roads)
}

fn detail_cache_key(a: &Cc0Asset, periodic: bool, rough_mips: bool) -> String {
    let mut h = Sha256::new();
    h.update(COOK_VERSION.as_bytes());
    let version: &[u8] = if periodic { b"detail-v2-seam" } else { b"detail-v1" };
    h.update(version);
    h.update(DECAL_RES.to_le_bytes());
    if rough_mips {
        h.update(b"toksvig-v1");
    }
    for f in &a.files {
        h.update(f.role.as_bytes());
        h.update(f.sha256.as_bytes());
    }
    h.finalize().iter().take(10).map(|b| format!("{b:02x}")).collect()
}

// At the first texel use the scan just past the opposite edge. Blend back to
// the center crop over the overlap. Unit-length weights preserve the variance
// of the two high-pass signals, including where the two strips intersect.
fn overlap_detail(base: [f32; 3], extension: [f32; 3], distance: usize) -> [f32; 3] {
    let t = distance as f32 / DETAIL_OVERLAP as f32;
    let w = t * t * (3.0 - 2.0 * t);
    let v = 1.0 - w;
    let norm = (w * w + v * v).sqrt();
    std::array::from_fn(|i| (base[i] * w + extension[i] * v) / norm)
}

fn periodic_detail_at(hp: &[[f32; 3]], res: usize, x: usize, y: usize) -> [f32; 3] {
    let pitch = res + DETAIL_OVERLAP + 2 * DETAIL_RADIUS;
    let row = |sy: usize| {
        let i = (sy + DETAIL_RADIUS) * pitch + x + DETAIL_RADIUS;
        if x < DETAIL_OVERLAP { overlap_detail(hp[i], hp[i + res], x) } else { hp[i] }
    };
    if y < DETAIL_OVERLAP { overlap_detail(row(y), row(y + res), y) } else { row(y) }
}

/// Cook a detail map with the original border fade.
pub fn cook_detail_cached(root: &Path, slot: usize, cache_dir: Option<&Path>) -> Result<CookedSet> {
    cook_detail_cached_with_options(root, slot, cache_dir, false, false)
}

/// The periodic cook changes only the worn asphalt detail source, or with `every` all of them. The
/// same verified maps, crop origin, texel pitch, compression and mip chain apply.
///
/// The original cook fades a tile's grain out over its border. Flat grain has no cavities, so the
/// border is lighter than the middle (white stucco: 7 % more ambient light), and each repeat draws
/// a light line: on stucco a grid of 0.40 m, turned 37 degrees like the lookup in cc0.wgsl.
pub fn cook_detail_cached_with_options(
    root: &Path,
    slot: usize,
    cache_dir: Option<&Path>,
    periodic_roads: bool,
    every: bool,
) -> Result<CookedSet> {
    let t = std::time::Instant::now();
    let id = *DETAIL_SOURCES.get(slot).ok_or_else(|| anyhow!("detail slot {slot} out of range"))?;
    let man = Cc0Manifest::get();
    let a = man.asset(id).ok_or_else(|| anyhow!("detail source {id} is not in the manifest"))?;
    let res = DECAL_RES as usize;
    let periodic = periodic_source(id, periodic_roads, every);
    let use_rough_mips = rough_mips();
    let key = detail_cache_key(a, periodic, use_rough_mips);
    let file = cache_root(cache_dir).map(|c| c.join(format!("detail-{id}-{key}.eocc")));
    let dummy_def = SetDef { id, kind: SetKind::Decal, scale: Scale::Metres([0.4, 0.4]), rough_default: 0.5 };
    if let Some(f) = &file {
        if let Ok(bytes) = std::fs::read(f) {
            if let Some(mut s) = decode_cache(&bytes, &dummy_def) {
                s.ms = t.elapsed().as_secs_f64() * 1e3;
                return Ok(s);
            }
        }
    }
    let load = |role: &str, ch: usize| -> Result<Option<Img>> {
        match a.file(role) {
            Some(f) => Ok(Some(Img::decode(&read_verified(root, f)?, ch).with_context(|| format!("detail {id}: decoding {role}"))?)),
            None => Ok(None),
        }
    };
    let normal = load("normal", 3)?.ok_or_else(|| anyhow!("detail {id}: no normal"))?;
    let arm = load("arm", 3)?;
    let rough = load("roughness", 1)?;
    // Crop a native 1024x1024 tile from the center of the 4K scan so high-frequency micro-pores survive 1:1.
    // Keep a blur radius outside the overlap so the filter sees real neighbors.
    let pad = if periodic { DETAIL_RADIUS } else { 0 };
    let pitch = if periodic { res + DETAIL_OVERLAP + 2 * pad } else { res };
    let mut src_xyr = vec![[0f32; 3]; pitch * pitch];
    let ox = normal.w.saturating_sub(res) / 2 + normal.w - pad % normal.w;
    let oy = normal.h.saturating_sub(res) / 2 + normal.h - pad % normal.h;
    for y in 0..pitch {
        let sy = (oy + y) % normal.h;
        for x in 0..pitch {
            let sx = (ox + x) % normal.w;
            let ni = (sy * normal.w + sx) * 3;
            let nx = normal.px[ni] * 2.0 - 1.0;
            let ny = normal.px[ni + 1] * 2.0 - 1.0;
            let r_val = match (&arm, &rough) {
                (Some(m), _) => {
                    let mi = ((sy * m.h / normal.h) * m.w + (sx * m.w / normal.w)) * 3 + 1;
                    m.px[mi]
                }
                (None, Some(r)) => {
                    let ri = (sy * r.h / normal.h) * r.w + (sx * r.w / normal.w);
                    r.px[ri]
                }
                _ => 0.5,
            };
            src_xyr[y * pitch + x] = [nx, ny, r_val];
        }
    }
    let hp = extract_highpass_detail(&src_xyr, pitch, DETAIL_RADIUS);
    let mut s = pack_detail_tile(id, &hp, periodic, use_rough_mips);
    s.ms = t.elapsed().as_secs_f64() * 1e3;
    if let Some(f) = &file {
        let _ = std::fs::create_dir_all(f.parent().unwrap());
        let tmp = f.with_extension(format!("{}.{}.{:?}.tmp", std::process::id(), slot, std::thread::current().id()));
        if std::fs::write(&tmp, encode_cache(&s)).and_then(|_| std::fs::rename(&tmp, f)).is_err() {
            let _ = std::fs::remove_file(tmp);
        }
    }
    Ok(s)
}

/// One texel of a detail tile: the normal's slopes, the roughness step and the cavity light.
fn detail_texel(hp: &[[f32; 3]], res: usize, x: usize, y: usize, periodic: bool) -> [f32; 4] {
    let border = DETAIL_OVERLAP as f32;
    let wx = ((x as f32).min((res - 1 - x) as f32) / border).clamp(0.0, 1.0);
    let wy = ((y as f32).min((res - 1 - y) as f32) / border).clamp(0.0, 1.0);
    let (d, fade) = if periodic {
        (periodic_detail_at(hp, res, x, y), 1.0)
    } else {
        (hp[y * res + x], wx * wy)
    };
    let dx = (d[0] * 1.35 * fade).clamp(-0.92, 0.92);
    let dy = (d[1] * 1.35 * fade).clamp(-0.92, 0.92);
    let dr = (d[2] * 1.50 * fade).clamp(-0.48, 0.48);
    let cavity = (1.0 - (dx * dx + dy * dy).sqrt() * 0.45).clamp(0.55, 1.0);
    [dx, dy, dr, cavity]
}

fn pack_detail_tile(id: &str, hp: &[[f32; 3]], periodic: bool, use_rough_mips: bool) -> CookedSet {
    let res = DECAL_RES as usize;
    let mut alb = vec![[0.5f32, 0.5, 0.5, 1.0]; res * res];
    let mut nrm = vec![[0.5f32, 0.5, 0.0, 1.0]; res * res];
    let mut rhm = vec![[0.5f32, 1.0, 0.5, 0.0]; res * res];
    for y in 0..res {
        for x in 0..res {
            let idx = y * res + x;
            let [dx, dy, dr, cavity] = detail_texel(hp, res, x, y, periodic);
            nrm[idx] = [dx * 0.5 + 0.5, dy * 0.5 + 0.5, 0.0, 1.0];
            rhm[idx] = [dr + 0.5, cavity, 0.5 + dr * 0.5, 0.0];
            let lum = (0.5 + dr * 0.25).clamp(0.25, 0.75);
            alb[idx] = [lum, lum, lum, 1.0];
        }
    }
    let ca = mips_rgba(alb, res, false);
    let (cn, cr) = mips_normal_and_rough(nrm, rhm, res, use_rough_mips);
    let mut maps: [Vec<Vec<u8>>; 3] = [vec![], vec![], vec![]];
    for (k, level) in ca.iter().enumerate() {
        maps[0].push(bc7(&to_bytes4(level, true), (res >> k) as u32, false));
    }
    for (k, level) in cn.iter().enumerate() {
        maps[1].push(bc5(level, (res >> k) as u32));
    }
    for (k, level) in cr.iter().enumerate() {
        maps[2].push(bc7(&to_bytes4(level, false), (res >> k) as u32, true));
    }
    CookedSet {
        id: format!("detail-{id}"),
        kind: SetKind::Decal,
        res: res as u32,
        maps,
        mean_rgb: [0.5, 0.5, 0.5],
        mean_rough: 0.5,
        mean_ao: 0.95,
        mean_height: 0.5,
        size_m: [0.4, 0.4],
        from_cache: false,
        ms: 0.0,
    }
}

fn uv4k_rhm(px: &[u8], with_height: bool) -> [f32; 4] {
    let height = if with_height { px[3] as f32 / 255. } else { 0.5 };
    [px[1] as f32 / 255., px[0] as f32 / 255., height, px[2] as f32 / 255.]
}

#[test]
fn material_parallax_orm_alpha_is_independent_of_roughness_ao_and_metal() {
    let texel = [51, 102, 153, 204];
    assert_eq!(uv4k_rhm(&texel, true), [0.4, 0.2, 0.8, 0.6]);
    assert_eq!(uv4k_rhm(&texel, false), [0.4, 0.2, 0.5, 0.6]);
}

/// Cook an arbitrary RGBA8 PBR texture triplet (e.g., 4K `--gas-station` UV0 assets)
/// into BC7 sRGB albedo, BC5 OpenGL +Y normal, and BC7 RHM (R=rough, G=AO, B=height, A=metal)
/// mip chains at `material_res()` (4096 by default; 2048 with `--no-cc0-4k`), cached under
/// `cache/cc0/` by `digest_tag` so subsequent runs load in milliseconds without re-decoding.
pub fn cook_uv4k_cached<F>(
    id: &str,
    digest_tag: &str,
    has_alpha: bool,
    height_in_orm: bool,
    cache_dir: Option<&Path>,
    load_rgba: F,
) -> Result<CookedSet>
where
    F: FnOnce() -> Result<(usize, Vec<u8>, Vec<u8>, Vec<u8>)>,
{
    let t = std::time::Instant::now();
    let target_res = material_res() as usize;
    let mut h = Sha256::new();
    h.update(COOK_VERSION.as_bytes());
    let with_height = height_in_orm && !has_alpha;
    h.update(b"uv4k-v1");
    if with_height {
        h.update(b"orm-height-v1");
    }
    h.update((target_res as u32).to_le_bytes());
    if rough_mips() {
        h.update(b"toksvig-v1");
    }
    h.update([u8::from(has_alpha)]);
    h.update(digest_tag.as_bytes());
    let key: String = h.finalize().iter().take(10).map(|b| format!("{b:02x}")).collect();
    let safe_id: String = id.chars().map(|c| if c.is_ascii_alphanumeric() || c == '-' || c == '_' { c } else { '_' }).collect();
    let file = cache_root(cache_dir).map(|c| c.join(format!("uv4k-{safe_id}-{key}.eocc")));
    let dummy_def = SetDef { id: "uv4k", kind: SetKind::Material, scale: Scale::Metres([1.0, 1.0]), rough_default: 0.5 };
    if let Some(f) = &file {
        if let Ok(bytes) = std::fs::read(f) {
            if let Some(mut s) = decode_cache(&bytes, &dummy_def) {
                s.id = id.to_string();
                s.ms = t.elapsed().as_secs_f64() * 1e3;
                return Ok(s);
            }
        }
    }

    let (src_res, alb_rgba, nrm_rgba, orm_rgba) = load_rgba()?;
    if src_res == 0 || alb_rgba.len() != src_res * src_res * 4 || nrm_rgba.len() != src_res * src_res * 4 || orm_rgba.len() != src_res * src_res * 4 {
        bail!("uv4k {id}: unexpected RGBA buffer size for {src_res}x{src_res}");
    }
    let lut: Vec<f32> = (0..256).map(|i| srgb_to_linear(i as f32 / 255.0)).collect();
    let to_f32_rgba = |bytes: &[u8], srgb_rgb: bool, remap_orm: bool| -> Vec<[f32; 4]> {
        let mut out = vec![[0f32; 4]; src_res * src_res];
        for (i, px) in bytes.chunks_exact(4).enumerate() {
            if remap_orm {
                // Input ORM is (R=AO, G=Roughness, B=Metalness); CC0 RHM is (R=Rough, G=AO, B=Height, A=Metal).
                out[i] = uv4k_rhm(px, with_height);
            } else if srgb_rgb {
                out[i] = [lut[px[0] as usize], lut[px[1] as usize], lut[px[2] as usize], px[3] as f32 / 255.0];
            } else {
                out[i] = [px[0] as f32 / 255.0, px[1] as f32 / 255.0, px[2] as f32 / 255.0, 1.0];
            }
        }
        out
    };
    let resize_f32 = |mut data: Vec<[f32; 4]>, renorm: bool| -> Vec<[f32; 4]> {
        let mut cur = src_res;
        while cur > target_res && cur % 2 == 0 {
            let next_r = cur / 2;
            let mut next = vec![[0f32; 4]; next_r * next_r];
            for y in 0..next_r {
                for x in 0..next_r {
                    let mut s = [0f32; 4];
                    for (dx, dy) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
                        let p = data[(2 * y + dy) * cur + 2 * x + dx];
                        for c in 0..4 {
                            s[c] += p[c];
                        }
                    }
                    let mut v = s.map(|a| a * 0.25);
                    if renorm {
                        let (nx, ny) = (v[0] * 2.0 - 1.0, v[1] * 2.0 - 1.0);
                        let nz = (1.0 - nx * nx - ny * ny).max(0.0).sqrt();
                        let len = (nx * nx + ny * ny + nz * nz).sqrt().max(1e-6);
                        v[0] = nx / len * 0.5 + 0.5;
                        v[1] = ny / len * 0.5 + 0.5;
                    }
                    next[y * next_r + x] = v;
                }
            }
            data = next;
            cur = next_r;
        }
        if cur != target_res {
            let mut out = vec![[0f32; 4]; target_res * target_res];
            let scale = cur as f32 / target_res as f32;
            let max_i = (cur - 1) as f32;
            for y in 0..target_res {
                let fy_full = ((y as f32 + 0.5) * scale - 0.5).clamp(0.0, max_i);
                let y0 = fy_full.floor() as usize;
                let y1 = (y0 + 1).min(cur - 1);
                let wy = fy_full - y0 as f32;
                for x in 0..target_res {
                    let fx_full = ((x as f32 + 0.5) * scale - 0.5).clamp(0.0, max_i);
                    let x0 = fx_full.floor() as usize;
                    let x1 = (x0 + 1).min(cur - 1);
                    let wx = fx_full - x0 as f32;
                    let p00 = data[y0 * cur + x0];
                    let p10 = data[y0 * cur + x1];
                    let p01 = data[y1 * cur + x0];
                    let p11 = data[y1 * cur + x1];
                    let w00 = (1.0 - wx) * (1.0 - wy);
                    let w10 = wx * (1.0 - wy);
                    let w01 = (1.0 - wx) * wy;
                    let w11 = wx * wy;
                    let mut v = [0f32; 4];
                    for c in 0..4 {
                        v[c] = p00[c] * w00 + p10[c] * w10 + p01[c] * w01 + p11[c] * w11;
                    }
                    if renorm {
                        let (nx, ny) = (v[0] * 2.0 - 1.0, v[1] * 2.0 - 1.0);
                        let nz = (1.0 - nx * nx - ny * ny).max(0.0).sqrt();
                        let len = (nx * nx + ny * ny + nz * nz).sqrt().max(1e-6);
                        v[0] = nx / len * 0.5 + 0.5;
                        v[1] = ny / len * 0.5 + 0.5;
                        v[2] = nz / len * 0.5 + 0.5;
                        v[3] = 1.0;
                    }
                    out[y * target_res + x] = v;
                }
            }
            return out;
        }
        data
    };

    let alb = resize_f32(to_f32_rgba(&alb_rgba, true, false), false);
    let nrm = resize_f32(to_f32_rgba(&nrm_rgba, false, false), true);
    let rhm = resize_f32(to_f32_rgba(&orm_rgba, false, true), false);

    let (mut sum, mut wsum, mut sr, mut sa) = ([0f64; 3], 0f64, 0f64, 0f64);
    let mut sh = 0f64;
    for (p, r) in alb.iter().zip(&rhm) {
        let a = p[3] as f64;
        for k in 0..3 {
            sum[k] += p[k] as f64 * a;
        }
        sr += r[0] as f64 * a;
        sa += r[1] as f64 * a;
        sh += r[2] as f64 * a;
        wsum += a;
    }
    let w = wsum.max(1e-6);
    let ca = mips_rgba(alb, target_res, false);
    let (cn, cr) = mips_normal_and_rough(nrm, rhm, target_res, rough_mips());
    let mut maps: [Vec<Vec<u8>>; 3] = [vec![], vec![], vec![]];
    for (k, level) in ca.iter().enumerate() {
        maps[0].push(bc7(&to_bytes4(level, true), (target_res >> k) as u32, has_alpha));
    }
    for (k, level) in cn.iter().enumerate() {
        maps[1].push(bc5(level, (target_res >> k) as u32));
    }
    for (k, level) in cr.iter().enumerate() {
        maps[2].push(bc7(&to_bytes4(level, false), (target_res >> k) as u32, true));
    }
    let s = CookedSet {
        id: id.to_string(),
        kind: SetKind::Material,
        res: target_res as u32,
        maps,
        mean_rgb: [(sum[0] / w) as f32, (sum[1] / w) as f32, (sum[2] / w) as f32],
        mean_rough: (sr / w) as f32,
        mean_ao: (sa / w) as f32,
        mean_height: (sh / w) as f32,
        size_m: [1.0, 1.0],
        from_cache: false,
        ms: t.elapsed().as_secs_f64() * 1e3,
    };
    if let Some(f) = &file {
        let _ = std::fs::create_dir_all(f.parent().unwrap());
        let tmp = f.with_extension("tmp");
        if std::fs::write(&tmp, encode_cache(&s)).is_ok() {
            let _ = std::fs::rename(&tmp, f);
        }
    }
    Ok(s)
}

/// The set definitions in load order: (kind, layer, def).
pub fn all_sets() -> Vec<(SetKind, u32, SetDef)> {
    let mut v: Vec<(SetKind, u32, SetDef)> = MATERIAL_SETS.iter().enumerate().map(|(i, d)| (SetKind::Material, i as u32, *d)).collect();
    v.extend(DECAL_SETS.iter().enumerate().map(|(i, d)| (SetKind::Decal, i as u32, *d)));
    v
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A file read in another's place changes the cooked set, unverified; the others stay the manifest's.
    #[test]
    fn a_replaced_file_is_cooked_in_its_place() {
        let Some(root) = root().filter(|r| r.join("ambientcg/ManholeCover003").is_dir()) else {
            return eprintln!("SKIP: no CC0 downloads");
        };
        let def = DECAL_SETS[1];
        let own = cook(&root, &def).unwrap();
        let other = root.join("ambientcg/ManholeCover003/x/ManholeCover003_1K-JPG_Color.jpg");
        let swap = [("ambientcg/ManholeCover001/x/ManholeCover001_1K-JPG_Color.jpg".to_string(), other)].into();
        let new = cook_replacing(&root, &def, &swap).unwrap();
        assert_ne!(own.maps[0], new.maps[0]);
        assert_ne!(own.mean_rgb, new.mean_rgb);
        assert_eq!(own.maps[1], new.maps[1], "the normal map is the manifest's");
        let missing = [("ambientcg/ManholeCover001/x/ManholeCover001_1K-JPG_Color.jpg".to_string(), root.join("nothing.jpg"))].into();
        assert!(cook_replacing(&root, &def, &missing).is_err());
    }

    /// The sets' folder is `<repo>/external/cc0` unless EO_CC0_ROOT names another.
    #[test]
    fn root_defaults_to_external() {
        let repo = eo_data::DataPaths::discover().expect("the repository").repo_root;
        match std::env::var_os("EO_CC0_ROOT").filter(|v| !v.is_empty()) {
            Some(v) => assert_eq!(root(), Some(PathBuf::from(v))),
            None => assert_eq!(root(), Some(repo.join("external").join("cc0"))),
        }
    }

    #[test]
    fn manifest_names_every_set_with_cc0_licence_and_digests() {
        let man = Cc0Manifest::get();
        for (_, _, def) in all_sets() {
            let a = man.asset(def.id).unwrap_or_else(|| panic!("{} not in the manifest", def.id));
            assert_eq!(a.licence, "CC0-1.0", "{}", a.id);
            assert!(a.page.starts_with("https://polyhaven.com/a/") || a.page.starts_with("https://ambientcg.com/a/"), "{}", a.page);
            assert!(!a.authors.is_empty(), "{}", a.id);
            assert!(a.file("albedo").is_some() && a.file("normal").is_some(), "{}", a.id);
            for f in &a.files {
                assert_eq!(f.sha256.len(), 64, "{} {}", a.id, f.path);
                assert!(f.bytes > 0);
                assert!(!f.path.contains(".."), "{}", f.path);
                if def.kind == SetKind::Material {
                    assert!(is_4k_resolution(&f.resolution), "{} {} is {}, must be >= 4K", a.id, f.path, f.resolution);
                }
            }
        }
        assert!(man.downloaded_bytes > 0 && man.downloaded_bytes < 4_000_000_000);
    }

    #[test]
    fn mip_chain_stops_at_one_block() {
        assert_eq!(mip_count(4096), 11);
        assert_eq!(mip_count(2048), 10);
        assert_eq!(mip_count(1024), 9);
    }

    #[test]
    fn material_res_defaults_to_4k_and_switches_cleanly() {
        assert_eq!(MATERIAL_RES_2K, 2048);
        assert_eq!(MATERIAL_RES_4K, 4096);
        assert_eq!(MATERIAL_RES, 4096);
        assert_eq!(material_res(), MATERIAL_RES_4K);
        assert!(set_material_res(1024).is_err());
        assert!(set_material_res(8192).is_err());
        set_material_res(MATERIAL_RES_2K).unwrap();
        assert_eq!(material_res(), MATERIAL_RES_2K);
        assert_eq!(set_res(&MATERIAL_SETS[0]), MATERIAL_RES_2K);
        for def in &STATION_SETS {
            assert_eq!(set_res(def), MATERIAL_RES_2K, "{}", def.id);
        }
        assert_eq!(set_res(&DECAL_SETS[0]), DECAL_RES);
        set_material_res(MATERIAL_RES_4K).unwrap();
        assert_eq!(material_res(), MATERIAL_RES_4K);
        assert_eq!(set_res(&MATERIAL_SETS[0]), MATERIAL_RES_4K);
        for def in &STATION_SETS {
            assert_eq!(set_res(def), MATERIAL_RES_4K, "{}", def.id);
        }
    }

    #[test]
    fn station_sets_are_4k_cc0_verified() {
        let man = Cc0Manifest::get();
        for def in &STATION_SETS {
            assert_eq!(def.kind, SetKind::Material, "{}", def.id);
            let a = man.asset(def.id).unwrap_or_else(|| panic!("{} not in the manifest", def.id));
            assert_eq!(a.licence, "CC0-1.0", "{}", a.id);
            assert!(a.page.starts_with("https://polyhaven.com/a/") || a.page.starts_with("https://ambientcg.com/a/"), "{}", a.page);
            assert!(!a.authors.is_empty(), "{}", a.id);
            assert!(a.file("albedo").is_some() && a.file("normal").is_some(), "{}", a.id);
            for f in &a.files {
                assert_eq!(f.sha256.len(), 64, "{} {}", a.id, f.path);
                assert!(f.bytes > 0, "{} {}", a.id, f.path);
                assert!(!f.path.contains(".."), "{}", f.path);
                assert!(is_4k_resolution(&f.resolution), "{} {} is {}, must be >= 4K", a.id, f.path, f.resolution);
            }
        }
        let tactile = man.asset("TactilePaving003").expect("TactilePaving003");
        assert!(tactile.file("roughness").is_some() && tactile.file("height").is_some());
        let concrete = man.asset("Concrete042A").expect("Concrete042A");
        assert!(concrete.file("roughness").is_some() && concrete.file("ao").is_some() && concrete.file("height").is_some());
        let granite = man.asset("Granite001B").expect("Granite001B");
        assert!(granite.file("roughness").is_some() && granite.file("height").is_some());
    }

    #[test]
    fn decode_handles_png_rgb_and_gray() {
        let mut buf = Vec::new();
        {
            let mut enc = png::Encoder::new(&mut buf, 2, 2);
            enc.set_color(png::ColorType::Rgb);
            enc.set_depth(png::BitDepth::Eight);
            let mut w = enc.write_header().unwrap();
            w.write_image_data(&[255, 0, 0, 0, 255, 0, 0, 0, 255, 128, 128, 128]).unwrap();
        }
        let rgb = Img::decode(&buf, 3).unwrap();
        assert_eq!((rgb.w, rgb.h, rgb.c), (2, 2, 3));
        assert!((rgb.px[0] - 1.0).abs() < 1e-6 && rgb.px[1].abs() < 1e-6);
        let gray = Img::decode(&buf, 1).unwrap();
        assert_eq!((gray.w, gray.h, gray.c), (2, 2, 1));
        assert!((gray.px[0] - 1.0).abs() < 1e-6 && gray.px[1].abs() < 1e-6);
    }

    #[test]
    #[ignore = "cooks 4K BC7/BC5 textures from EO_CC0_ROOT / external/cc0"]
    fn cook_new_station_sets_4k_from_disk() {
        let r = root().expect("CC0 root");
        for id in ["TactilePaving003", "Concrete042A", "Granite001B"] {
            let def = STATION_SETS.iter().find(|d| d.id == id).unwrap();
            let cooked = cook(&r, def).unwrap_or_else(|e| panic!("cooking {id}: {e:#}"));
            eprintln!(
                "cooked {id} @ {}px: mean_rgb={:?} rough={:.3} ao={:.3} height={:.3} ({:.1} MB, {:.0} ms)",
                cooked.res,
                cooked.mean_rgb,
                cooked.mean_rough,
                cooked.mean_ao,
                cooked.mean_height,
                cooked.bytes() as f64 / 1e6,
                cooked.ms
            );
            assert_eq!(cooked.res, MATERIAL_RES_4K);
            assert_eq!(cooked.maps[0].len(), mip_count(MATERIAL_RES_4K) as usize);
            assert!(cooked.mean_rgb.iter().all(|v| v.is_finite() && *v >= 0.0));
            assert!(cooked.mean_rgb.iter().copied().sum::<f32>() > 0.05);
            assert!(cooked.mean_rough.is_finite() && (0.05..=1.0).contains(&cooked.mean_rough));
        }
    }

    #[test]
    fn period_of_a_striped_height_map() {
        let (w, h) = (64usize, 256usize);
        let px: Vec<f32> = (0..w * h).map(|i| ((i / w) as f32 * std::f32::consts::TAU / 32.0).sin() * 0.5 + 0.5).collect();
        let img = Img { w, h, c: 1, px };
        let p = dominant_period_rows(&img).unwrap();
        assert!((p - 32.0).abs() < 0.6, "{p}");
    }

    #[test]
    fn toksvig_flat_normals_preserve_roughness_and_bumpy_normals_widen_it() {
        let res = 16usize;
        let n = res * res;
        // 1. Flat normals: roughness stays identical across all mips.
        let flat_n = vec![[0.5, 0.5, 0.0, 1.0]; n];
        let base_r = vec![[0.25, 0.9, 0.5, 0.0]; n];
        let (cn_flat, cr_flat) = mips_normal_and_rough(flat_n.clone(), base_r.clone(), res, true);
        assert_eq!(cn_flat.len(), 3); // 16 -> 8 -> 4
        for lvl in &cr_flat {
            for px in lvl {
                assert!((px[0] - 0.25).abs() < 1e-4, "flat normal altered roughness: {}", px[0]);
                assert!((px[1] - 0.9).abs() < 1e-4);
            }
        }
        // 2. High-frequency bumpy checkerboard normals (±35 deg in x): roughness widens monotonically across mips.
        let tilt = 35.0_f32.to_radians().sin();
        let bumpy_n: Vec<[f32; 4]> = (0..n)
            .map(|i| {
                let s = if ((i % res) + (i / res)) % 2 == 0 { tilt } else { -tilt };
                [s * 0.5 + 0.5, 0.5, 0.0, 1.0]
            })
            .collect();
        let (_, cr_off) = mips_normal_and_rough(bumpy_n.clone(), base_r.clone(), res, false);
        let (_, cr_on) = mips_normal_and_rough(bumpy_n, base_r, res, true);
        assert!((cr_off[1][0][0] - 0.25).abs() < 1e-4, "baseline off must stay unchanged");
        assert!(cr_on[1][0][0] > 0.65, "Toksvig mip 1 should widen roughness significantly, got {}", cr_on[1][0][0]);
        assert!(cr_on[2][0][0] >= cr_on[1][0][0] - 1e-4, "roughness must not shrink on coarser mip");
    }

    #[test]
    fn rough_mips_flag_branches_cache_key() {
        let man = Cc0Manifest::get();
        let def = &MATERIAL_SETS[0];
        let a = man.asset(def.id).unwrap();
        let prev = rough_mips();
        set_rough_mips(false);
        let k_off = cache_key(def, a);
        set_rough_mips(true);
        let k_on = cache_key(def, a);
        set_rough_mips(prev);
        assert_ne!(k_off, k_on, "--rough-mips must separate cooked cache keys");
    }

    #[test]
    fn periodic_road_detail_separates_only_asphalt_caches() {
        let man = Cc0Manifest::get();
        for id in DETAIL_SOURCES {
            let asset = man.asset(id).unwrap();
            assert!(!periodic_road_source(id, false));
            for rough in [false, true] {
                let legacy = detail_cache_key(asset, false, rough);
                let periodic = detail_cache_key(asset, periodic_road_source(id, true), rough);
                assert_eq!(legacy != periodic, id == "worn_asphalt", "{id}");
                assert_ne!(periodic, detail_cache_key(asset, periodic_road_source(id, true), !rough));
            }
        }
    }

    #[test]
    fn seamless_detail_covers_every_source_and_keeps_the_roads_entry() {
        for id in DETAIL_SOURCES {
            assert!(periodic_source(id, false, true), "{id}");
            assert_eq!(periodic_source(id, true, false), id == "worn_asphalt", "{id}");
            assert!(!periodic_source(id, false, false), "{id}");
            // the road's seamless tile is one and the same whichever switch asks for it
            assert_eq!(detail_cache_key(Cc0Manifest::get().asset(id).unwrap(), true, true),
                detail_cache_key(Cc0Manifest::get().asset(id).unwrap(), periodic_source(id, true, true), true));
        }
    }

    #[test]
    fn a_seamless_detail_tile_has_no_lighter_border() {
        let res = 256;
        let pitch = res + DETAIL_OVERLAP + 2 * DETAIL_RADIUS;
        let mut seed = 40961_u32;
        let mut sample = || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            (seed >> 8) as f32 / 16777216.0 - 0.5
        };
        let src: Vec<_> = (0..pitch * pitch).map(|_| [sample(), sample(), sample()]).collect();
        let wide = extract_highpass_detail(&src, pitch, DETAIL_RADIUS);
        let square: Vec<_> = (0..res * res).map(|i| wide[(i / res + DETAIL_RADIUS) * pitch + i % res + DETAIL_RADIUS]).collect();
        // the cavity light of the outer 8 texels against the tile's middle
        let border_over_middle = |hp: &[[f32; 3]], periodic: bool| {
            let (mut sum, mut count) = ([0f64; 2], [0f64; 2]);
            for y in 0..res {
                for x in 0..res {
                    let edge = x.min(y).min(res - 1 - x).min(res - 1 - y);
                    let k = if edge < 8 { 0 } else if edge >= DETAIL_OVERLAP { 1 } else { continue };
                    sum[k] += detail_texel(hp, res, x, y, periodic)[3] as f64;
                    count[k] += 1.0;
                }
            }
            (sum[0] / count[0]) / (sum[1] / count[1])
        };
        let faded = border_over_middle(&square, false);
        let seamless = border_over_middle(&wide, true);
        assert!(faded > 1.05, "the fade no longer lightens the border: {faded}");
        assert!((0.99..1.01).contains(&seamless), "the seamless border differs from the middle: {seamless}");
    }

    #[test]
    fn periodic_road_detail_wraps_through_real_neighbor_samples() {
        let res = 128;
        let pitch = res + DETAIL_OVERLAP + 2 * DETAIL_RADIUS;
        let mut seed = 1729_u32;
        let mut sample = || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            (seed >> 8) as f32 / 16777216.0 - 0.5
        };
        let src: Vec<_> = (0..pitch * pitch).map(|_| [sample(), sample(), sample()]).collect();
        let hp = extract_highpass_detail(&src, pitch, DETAIL_RADIUS);
        let scan = |x: usize, y: usize| hp[(y + DETAIL_RADIUS) * pitch + x + DETAIL_RADIUS];
        let tile = |x, y| periodic_detail_at(&hp, res, x, y);
        for i in DETAIL_OVERLAP..res {
            assert_eq!(tile(0, i), scan(res, i));
            assert_eq!(tile(i, 0), scan(i, res));
            assert_eq!(tile(res - 1, i), scan(res - 1, i));
            assert_eq!(tile(i, res - 1), scan(i, res - 1));
        }
        assert_eq!(tile(0, 0), scan(res, res));
        // Average squared high-pass amplitude should hold through both overlaps.
        for channel in 0..3 {
            let mut energy = [0.0; 2];
            let mut count = [0; 2];
            for y in 0..res {
                for x in 0..res {
                    let ring = usize::from(x < DETAIL_OVERLAP || y < DETAIL_OVERLAP);
                    energy[ring] += tile(x, y)[channel].powi(2);
                    count[ring] += 1;
                }
            }
            let ratio = (energy[1] / count[1] as f32) / (energy[0] / count[0] as f32);
            assert!((0.90..1.10).contains(&ratio), "channel {channel} energy ratio {ratio}");
        }
    }

    #[test]
    fn periodic_road_detail_preserves_packed_detail_through_cache_round_trip() {
        let res = DECAL_RES as usize;
        let def = SetDef { id: "worn_asphalt", kind: SetKind::Decal, scale: Scale::Metres([0.4, 0.4]), rough_default: 0.5 };
        let cook = |periodic| {
            let pitch = if periodic { res + DETAIL_OVERLAP + 2 * DETAIL_RADIUS } else { res };
            let hp: Vec<_> = (0..pitch * pitch).map(|i| {
                let sign = if (i / pitch + i % pitch) % 2 == 0 { 1.0 } else { -1.0 };
                [sign * 0.35, sign * 0.15, sign * 0.1]
            }).collect();
            let tile = pack_detail_tile(def.id, &hp, periodic, true);
            let decoded = decode_cache(&encode_cache(&tile), &def).unwrap();
            assert_eq!(decoded.maps, tile.maps);
            assert_eq!(decoded.size_m, [0.4, 0.4]);
            decoded
        };
        let legacy = cook(false);
        let periodic = cook(true);
        assert_eq!(legacy.bytes(), periodic.bytes());
        let center = ((res / 8) * (res / 4) + res / 8) * 16;
        for (before, after) in legacy.maps.iter().zip(&periodic.maps) {
            assert_eq!(&before[0][center..center + 16], &after[0][center..center + 16]);
            assert_ne!(&before[0][..16], &after[0][..16]);
        }
        // BC5 stores the red-channel endpoints in the first two bytes of each block.
        let contrast = |map: &[u8]| map[0].abs_diff(map[1]);
        assert!(contrast(&legacy.maps[1][0]) < 20);
        assert!(contrast(&periodic.maps[1][0]) > 100);
    }

    #[test]
    fn detail_highpass_is_zero_mean_and_preserves_fine_grain() {
        let res = 64usize;
        let mut src = vec![[0f32; 3]; res * res];
        for y in 0..res {
            for x in 0..res {
                // Macro ramp + fine high-frequency grain.
                let macro_bias = 0.25 + 0.15 * ((x as f32 / res as f32) * std::f32::consts::TAU).sin();
                let fine = if (x + y) % 2 == 0 { 0.20 } else { -0.20 };
                src[y * res + x] = [macro_bias + fine, -macro_bias + fine * 0.5, 0.6 + fine * 0.25];
            }
        }
        let hp = extract_highpass_detail(&src, res, 8);
        let mean_x = hp.iter().map(|p| p[0]).sum::<f32>() / (res * res) as f32;
        let mean_r = hp.iter().map(|p| p[2]).sum::<f32>() / (res * res) as f32;
        assert!(mean_x.abs() < 1e-3, "high-pass normal x must be zero-mean, got {mean_x}");
        assert!(mean_r.abs() < 1e-3, "high-pass roughness must be zero-mean, got {mean_r}");
        let peak_x = hp.iter().map(|p| p[0].abs()).fold(0.0_f32, f32::max);
        assert!(peak_x > 0.15, "fine grain must survive high-pass, got peak {peak_x}");
    }
}
