//! the CC0 scanned sets at run time. Whether they can be used (the
//! downloads present with the manifest's sizes, and BC compression on the
//! adapter), the cook threads (eo-assets `cc0::load_cached`: the cache under
//! `native/cache/cc0/`, or verify + decode + BC7/BC5 once), their uploads
//! through the budgeted queue (two sets queued at a time, so at most a few of
//! them are held in memory), and the tables once every layer is on the GPU:
//! only then does the renderer switch the sets on (`RUN_ON`), so a frame never
//! samples a half-written array.

use anyhow::{Context, Result, ensure};
use eo_assets::AssetRef;
use eo_assets::cc0 as ac;
use eo_render::authored::MaterialTable;
use eo_render::cc0 as rc;
use eo_render::upload::{Job, UploadQueue};
use eo_render::{GpuContext, Renderer, wgpu};
use serde::Deserialize;
use std::collections::HashSet;
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::mpsc::Receiver;
use std::time::Instant;

/// Generalized opt-in 4K (4096x4096) PBR texture triplet specification cooked to BC7/BC5
/// and uploaded onto the CC0 4K GPU texture arrays (`gas-station-uv/...`, `fillmore-geary-uv/...`).
type FileUv4kSpec = crate::gas_station::GasUv4kSpec;

/// Tracked provenance manifest for the Fillmore St / Geary Expressway 4K PBR sets.
pub const FILLMORE_GEARY_PBR4K_PROVENANCE: &str =
    "public/assets/landmarks/fillmore-geary/fillmore-geary-pbr4k.provenance.json";

#[derive(Debug, Deserialize)]
struct FillmoreGearyProvenance {
    sets: Vec<FillmoreGearySet>,
}

#[derive(Debug, Deserialize)]
struct FillmoreGearySet {
    material_key: String,
    #[serde(default = "default_rough_u8")]
    fallback_rough_u8: u8,
    #[serde(default)]
    fallback_metal_u8: u8,
    albedo: AssetRef,
    normal: AssetRef,
    orm: AssetRef,
}

fn default_rough_u8() -> u8 {
    180
}

/// Decode and SHA-256-verify an 8-bit square (512..4096) baseline JPEG or RGB/RGBA PNG asset.
fn decode_uv4k_rgba(root: &Path, asset: &AssetRef) -> Result<(usize, Vec<u8>)> {
    let path = asset.path(root);
    let bytes = std::fs::read(&path).with_context(|| format!("reading {}", path.display()))?;
    eo_assets::glb::verify_bytes(&bytes, asset)
        .with_context(|| format!("verifying SHA-256 for {}", asset.url))?;
    if bytes.len() >= 2 && bytes[0] == 0xFF && bytes[1] == 0xD8 {
        let (w, h, rgb) = eo_assets::jpeg::decode_rgb(&bytes)
            .with_context(|| format!("decoding baseline JPEG {}", asset.url))?;
        ensure!(
            w == h && matches!(w, 512 | 1024 | 2048 | 4096),
            "uv4k JPEG {} must be square 512..4096 (got {}x{})",
            asset.url,
            w,
            h
        );
        let mut rgba = Vec::with_capacity(w * h * 4);
        for px in rgb.chunks_exact(3) {
            rgba.extend_from_slice(&[px[0], px[1], px[2], 255]);
        }
        return Ok((w, rgba));
    }
    crate::gas_station::decode_rgba_asset(root, asset)
}

/// Load and hash-verify the 4K PBR `uv4k` specs for Fillmore St / Geary Expressway
/// (`geary-concrete`, `geary-asphalt`, `fillmore-blue-glass`, `geary-aged-sign`).
/// Every texture's SHA-256 and byte length are verified against
/// `fillmore-geary-pbr4k.provenance.json` via `eo_assets::glb::verify_bytes`.
pub fn fillmore_geary_uv4k_specs(repo_root: &Path) -> Result<Vec<FileUv4kSpec>> {
    let prov_path = repo_root.join(FILLMORE_GEARY_PBR4K_PROVENANCE);
    let raw = std::fs::read(&prov_path)
        .with_context(|| format!("reading {}", prov_path.display()))?;
    let prov: FillmoreGearyProvenance = serde_json::from_slice(&raw)
        .with_context(|| format!("parsing {}", prov_path.display()))?;
    ensure!(
        !prov.sets.is_empty(),
        "{} defines no 4K PBR sets",
        prov_path.display()
    );
    let mut specs = Vec::with_capacity(prov.sets.len());
    for set in prov.sets {
        for asset in [&set.albedo, &set.normal, &set.orm] {
            let p = asset.path(repo_root);
            let bytes = std::fs::read(&p)
                .with_context(|| format!("reading {} for {}", p.display(), set.material_key))?;
            eo_assets::glb::verify_bytes(&bytes, asset)
                .with_context(|| format!("verifying {} for {}", asset.url, set.material_key))?;
        }
        specs.push(FileUv4kSpec {
            material_key: set.material_key,
            root: repo_root.to_path_buf(),
            albedo: set.albedo,
            normal: Some(set.normal),
            orm: Some(set.orm),
            fallback_rough_u8: set.fallback_rough_u8,
            fallback_metal_u8: set.fallback_metal_u8,
            has_alpha: false,
        });
    }
    Ok(specs)
}

/// Upload job tag (below the other streams' bits 58-62).
pub const TAG_CC0: u64 = 1 << 57;

/// Can the sets be used: the adapter samples BC, and every source file is present.
pub fn availability(ctx: &GpuContext) -> Result<(), String> {
    if !ctx.bc {
        return Err("the adapter has no BC texture compression".into());
    }
    let root = ac::root().ok_or_else(|| eo_data::external::CC0.looked_in())?;
    if eo_render::virtual_texture::enabled() && eo_render::pbr_pipeline::vt_city() {
        if !root.is_dir() {
            return Err(format!("{} is not there", root.display()));
        }
        for def in ac::MATERIAL_SETS.iter().chain(ac::DECAL_SETS.iter()) {
            if eo_render::virtual_texture::city_source(def.id) { continue; }
            let asset = ac::Cc0Manifest::get().asset(def.id)
                .ok_or_else(|| format!("{} is not in the manifest", def.id))?;
            for f in asset.files.iter().filter(|f| f.role != "archive") {
                let path = root.join(&f.path);
                let len = std::fs::metadata(&path).map_err(|e| format!("{}: {e}", path.display()))?.len();
                if len != f.bytes {
                    return Err(format!("{} is {len} B, the manifest records {}", path.display(), f.bytes));
                }
            }
        }
        Ok(())
    } else {
        ac::available(&root).map_err(|e| format!("{} ({e:#})", root.display()))
    }
}

/// Said once per process.
pub fn say_unavailable(e: &str) {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        eo_render::devlog_msg!(eo_render::devlog::Channel::Assets, eo_render::devlog::Level::Warn, "cc0 unavailable: {e}");
        eprintln!("cc0: the CC0 texture sets are not used: {e}. The renderer keeps its own materials (fetch them with `python3 scripts/setup-assets.py --only cc0`, or point EO_CC0_ROOT at a copy).")
    });
}

fn srgb_byte_to_linear(b: u8) -> f32 {
    let c = b as f32 / 255.0;
    if c <= 0.04045 { c / 12.92 } else { ((c + 0.055) / 1.055).powf(2.4) }
}

/// The kit map layers' mean linear albedo (each layer's last mip, averaged in linear light when it was made).
pub fn kit_means(maps: &eo_render::KitUpload) -> Vec<[f32; 3]> {
    maps.layers
        .iter()
        .map(|l| match l[0].last() {
            Some(px) if px.len() >= 3 => [srgb_byte_to_linear(px[0]), srgb_byte_to_linear(px[1]), srgb_byte_to_linear(px[2])],
            _ => [0.5; 3],
        })
        .collect()
}

/// (`--hex-weight-skip`) Read the pack's heights on the loading thread.
fn measured(mut pack: eo_assets::virtual_texture::Pack) -> eo_assets::virtual_texture::Pack {
    if eo_render::hex_skip::asked() {
        pack.measure_height();
    }
    pack
}

#[derive(Clone, Debug, Default)]
pub struct Cc0Stats {
    pub sets: usize,
    pub from_cache: usize,
    pub cooked: usize,
    pub neutral_scans: Vec<&'static str>,
    pub neutral_detail: Vec<&'static str>,
    pub pinned_only_scans: Vec<&'static str>,
    pub unregistered_uv4k: Vec<String>,
    pub unqueued_uv4k_layers: usize,
    pub longest_set_ms: f64,
    pub first_set_at_ms: Option<f64>,
    pub all_received_at_ms: Option<f64>,
    pub ready_at_ms: Option<f64>,
    pub failed: Vec<String>,
    pub gpu_block_bytes: u64,
    pub materials_mapped: usize,
    /// (SU2 audit) `eo_render::cc0::Coverage::json` once the table is written.
    pub coverage: Option<serde_json::Value>,
    /// (`--texture-stream`, Priority 5) Mip-tail + bounded 4K pool VRAM savings telemetry.
    pub stream_on: bool,
    pub stream_pool_slots: usize,
    pub stream_resident_4k: usize,
    pub stream_monolithic_bytes: u64,
}

enum Payload {
    Full(ac::CookedSet),
    // Decoded from three verified 4096² maps, or a cache with exactly that contract.
    SurveyedPlate(usize, ac::CookedSet),
    Virtual(&'static str, eo_assets::virtual_texture::Pack),
    NeutralDetail(&'static str, ac::CookedSet),
}

impl Cc0Stats {
    /// Routing to a material slot is independent of the payload it received.
    fn received(&mut self, item: &Payload) -> &'static str {
        match item {
            Payload::Virtual(id, pack) if pack.fallback => self.neutral_scans.push(id),
            Payload::NeutralDetail(id, _) => self.neutral_detail.push(id),
            Payload::Virtual(id, pack) => {
                if !pack.pageable() {
                    self.pinned_only_scans.push(id);
                }
                return self.loaded(pack.cached);
            }
            Payload::Full(set) | Payload::SurveyedPlate(_, set) => return self.loaded(set.from_cache),
        }
        "neutral"
    }

    fn loaded(&mut self, cached: bool) -> &'static str {
        if cached {
            self.from_cache += 1;
            "cached"
        } else {
            self.cooked += 1;
            "cooked"
        }
    }
}
type Arrival = (ac::SetKind, u32, Result<Payload, String>);

/// Material-layer receipts for the one CC0 startup publication. At most two
/// full uploads can be outstanding alongside the immediate tail writes.
struct MaterialUploads {
    surveyed: [Option<u32>; 2],
    layers: Vec<rc::LayerStatus>,
    pending: Vec<(u32, u32)>, // logical layer, cooked resolution
}

impl MaterialUploads {
    fn new(layers: usize) -> Self {
        Self {
            surveyed: [None; 2],
            layers: vec![rc::LayerStatus::default(); layers],
            pending: Vec::with_capacity(2),
        }
    }

    fn complete(&mut self, tag: u64) {
        let Some(index) = self.pending.iter().position(|&(layer, _)| tag == (TAG_CC0 | layer as u64)) else {
            return;
        };
        let (layer, resolution) = self.pending.swap_remove(index);
        self.layers[layer as usize] = rc::LayerStatus::full(resolution);
    }

    fn take_published(&mut self, residency: Option<&rc::StreamResidency>) -> Vec<rc::LayerStatus> {
        let mut layers = std::mem::take(&mut self.layers);
        if let Some(residency) = residency {
            // The queue may finish an upload after the pool has already
            // assigned that slice to a different layer. Only the final table
            // determines which completed full uploads are sampled.
            for (layer, status) in layers.iter_mut().enumerate() {
                if status.source == rc::LayerSource::Full && residency.slot_of[layer].is_none() {
                    *status = rc::LayerStatus::stream_tail(status.resolution.unwrap());
                }
            }
        }
        layers
    }
}

pub struct Cc0Runtime {
    rx: Receiver<Arrival>,
    first: Option<Receiver<Arrival>>,
    total: usize,
    received: usize,
    uploaded: usize,
    in_queue: usize,
    mats: Vec<rc::LayerInfo>,
    /// (`--hex-weight-skip`) each loaded scan's largest height, by layer, in the order they came
    height_max: Vec<(u32, f32)>,
    decals: Vec<rc::LayerInfo>,
    residency: Option<rc::StreamResidency>,
    material_uploads: MaterialUploads,
    #[cfg(test)]
    deferred_backing: Option<Vec<rc::LayerStatus>>,
    finished: bool,
    failed: bool,
    started: Instant,
    pub stats: Cc0Stats,
}

/// Load the three verified 4K (4096x4096) patchy-sward PBR sets (`clump-sward/lush`,
/// `clump-sward/worn`, `clump-sward/mulch`) from `public/assets/ground/clump-sward/`
/// using its SHA-256 provenance manifest. Returns an empty list if absent.
pub fn clump_sward_uv4k_specs(repo_root: &std::path::Path) -> Vec<crate::gas_station::GasUv4kSpec> {
    let prov_path = repo_root.join("public/assets/ground/clump-sward/clump-sward-4k.provenance.json");
    let Ok(text) = std::fs::read_to_string(&prov_path) else {
        return Vec::new();
    };
    let Ok(v) = serde_json::from_str::<serde_json::Value>(&text) else {
        eprintln!("clump-sward: failed to parse {}", prov_path.display());
        return Vec::new();
    };
    let Some(outputs) = v.get("outputs").and_then(|o| o.as_object()) else {
        return Vec::new();
    };
    let asset_ref = |key: &str| -> Option<eo_assets::AssetRef> {
        let row = outputs.get(key)?;
        Some(eo_assets::AssetRef {
            url: format!("/assets/ground/clump-sward/{}", row.get("path")?.as_str()?),
            sha256: row.get("sha256")?.as_str()?.to_string(),
            bytes: row.get("bytes")?.as_u64()?,
            storey: None,
        })
    };
    let mut specs = Vec::new();
    for (tag, fallback_rough) in [("lush", 218u8), ("worn", 228u8), ("mulch", 226u8)] {
        let Some(albedo) = asset_ref(&format!("{tag}_albedo")) else { continue };
        let normal = asset_ref(&format!("{tag}_normal"));
        let orm = asset_ref(&format!("{tag}_orm"));
        specs.push(crate::gas_station::GasUv4kSpec {
            material_key: format!("clump-sward/{tag}"),
            root: repo_root.to_path_buf(),
            albedo,
            normal,
            orm,
            fallback_rough_u8: fallback_rough,
            fallback_metal_u8: 0,
            has_alpha: false,
        });
    }
    specs
}

/// Opt-in 4K BC7/BC5 UV0 PBR texture set sourced directly from a verified `.glb`'s embedded
/// full-resolution maps (e.g. Sunset stucco house hero furniture/architecture GLBs), cooked via
/// `eo_assets::cc0::cook_uv4k_cached` and uploaded onto the CC0 4K GPU texture arrays.
#[derive(Clone, Debug)]
pub struct GlbUv4kSpec {
    /// Exact `MaterialTable` key (`sunset-interior/<asset>/<idx>/<mat_name>`).
    pub material_key: String,
    /// Verified `.glb` file path on disk.
    pub glb_path: std::path::PathBuf,
    /// Expected byte length from the provenance manifest.
    pub glb_bytes: u64,
    /// Expected SHA-256 hex digest from the provenance manifest.
    pub glb_sha256: String,
    /// Material slot index inside the GLB (`mesh.materials[material_index]`).
    pub material_index: usize,
    /// Deduplicated content digest shared across identical PBR triplets within the same GLB
    /// (e.g. `:brass`, `:stainless`, `:chrome` sharing one embedded metallic atlas).
    pub content_digest: String,
    /// Short stable cache stem for the `.eocc` disk cache filename.
    pub cache_id: String,
    /// True when `AlphaMode::Mask` or `AlphaMode::Blend`.
    pub has_alpha: bool,
}

/// The private field ties a candidate to the clump-sward manifest loader.
/// A general asset with the same material name cannot attest a grass plate.
#[derive(Clone, Debug)]
pub struct SurveyPlate(FileUv4kSpec);

// Treat the two plates as a pair. A valid length/hash within a single
// plate does not exclude a role swap or reuse of the other plate's maps.
fn survey_sources(specs: &[FileUv4kSpec]) -> bool {
    let mut found = [false; 2];
    let mut digests = HashSet::new();
    for spec in specs {
        let Some(slot) = survey_plate(&spec.material_key) else { continue };
        if found[slot] || surveyed_digest(spec).is_none() {
            return false;
        }
        let tag = ["lush", "worn"][slot];
        for (role, asset) in [
            ("albedo", Some(&spec.albedo)),
            ("normal", spec.normal.as_ref()),
            ("orm", spec.orm.as_ref()),
        ] {
            let Some(asset) = asset else { return false };
            if asset.url != format!("/assets/ground/clump-sward/clump-sward-{tag}_{role}.jpg")
                || !digests.insert(asset.sha256.to_ascii_lowercase())
            {
                return false;
            }
        }
        found[slot] = true;
    }
    found == [true; 2]
}

pub(crate) fn sward_inputs(root: &Path, surveyed: bool) -> impl Iterator<Item = Uv4kSpec> {
    let specs = clump_sward_uv4k_specs(root);
    let surveyed = surveyed && survey_sources(&specs);
    specs.into_iter().map(move |spec| {
        if surveyed && survey_plate(&spec.material_key).is_some() {
            Uv4kSpec::Surveyed(SurveyPlate(spec))
        } else {
            Uv4kSpec::Asset(spec)
        }
    })
}

/// Up to four GLB texture sets cooked as one layer, a quarter each (`authored::quarter_uv`).
#[derive(Clone, Debug)]
pub struct PackUv4kSpec {
    pub material_key: String,
    pub quarters: [Option<GlbUv4kSpec>; 4],
}

impl PackUv4kSpec {
    fn digest(&self) -> String {
        let quarter = |q: &Option<GlbUv4kSpec>| q.as_ref().map_or("-".into(), |s| format!("{}#{}", s.content_digest, s.material_index));
        format!("pack-v1|{}", self.quarters.each_ref().map(quarter).join("|"))
    }
}

fn decode_pack_uv4k_rgba(spec: &PackUv4kSpec) -> anyhow::Result<(usize, Vec<u8>, Vec<u8>, Vec<u8>)> {
    const SIDE: usize = 4096;
    let flat = |texel: [u8; 4]| texel.repeat(SIDE * SIDE);
    let (mut albedo, mut normal, mut orm) = (flat([255; 4]), flat([128, 128, 255, 255]), flat([255, 128, 0, 255]));
    for (q, set) in spec.quarters.iter().enumerate() {
        let Some(set) = set else { continue };
        let (side, a, n, o) = decode_glb_uv4k_rgba(set)?;
        eo_render::authored::quarter_image(&mut albedo, SIDE, q, &a, side);
        eo_render::authored::quarter_image(&mut normal, SIDE, q, &n, side);
        eo_render::authored::quarter_image(&mut orm, SIDE, q, &o, side);
    }
    Ok((SIDE, albedo, normal, orm))
}

/// Source descriptor for an opt-in 4K BC7/BC5 UV0 layer uploaded into `cc0_albedo/normal/rhm`.
#[derive(Clone, Debug)]
pub enum Uv4kSpec {
    Asset(crate::gas_station::GasUv4kSpec),
    Surveyed(SurveyPlate),
    Glb(GlbUv4kSpec),
    Pack(PackUv4kSpec),
}

impl Uv4kSpec {
    pub fn material_key(&self) -> &str {
        match self {
            Self::Asset(s) | Self::Surveyed(SurveyPlate(s)) => &s.material_key,
            Self::Glb(s) => &s.material_key,
            Self::Pack(s) => &s.material_key,
        }
    }
}

/// Decode a verified `.glb`'s embedded full-resolution albedo/normal/ORM RGBA8 maps for one
/// material slot, preserving `AlphaMode::Mask` dilation and scalar fallbacks identically to
/// `Uv0HeroLibrary::register_material`.
pub fn decode_glb_uv4k_rgba(spec: &GlbUv4kSpec) -> anyhow::Result<(usize, Vec<u8>, Vec<u8>, Vec<u8>)> {
    let mut mesh = eo_assets::park_models::load_glb_verified(&spec.glb_path, spec.glb_bytes, &spec.glb_sha256)?;
    eo_render::indoor_finish::finish_paint(&mut mesh, spec.material_index);
    let mat = mesh
        .materials
        .get(spec.material_index)
        .ok_or_else(|| anyhow::anyhow!("{} material index {} out of range ({})", spec.material_key, spec.material_index, mesh.materials.len()))?;
    let src_res = [&mat.albedo, &mat.normal, &mat.orm]
        .into_iter()
        .flatten()
        .map(|img| img.width.max(img.height))
        .max()
        .unwrap_or(eo_assets::kit::HIGH_RES as u32)
        .max(1);
    let alb = match &mat.albedo {
        Some(img) => {
            let mut resized = if img.width == src_res && img.height == src_res {
                img.clone()
            } else {
                img.resize_rgba(src_res)
            };
            if mat.alpha_mode == eo_assets::glb::AlphaMode::Mask && resized.rgba.chunks_exact(4).any(|p| p[3] < 128) {
                resized.dilate_alpha_rgb(4);
            }
            resized.rgba
        }
        None => vec![255u8; (src_res as usize) * (src_res as usize) * 4],
    };
    let nrm = match &mat.normal {
        Some(img) => {
            if img.width == src_res && img.height == src_res {
                img.rgba.clone()
            } else {
                img.resize_normal(src_res).rgba
            }
        }
        None => crate::gas_station::flat_normal_map_of(src_res as usize),
    };
    let orm = match &mat.orm {
        Some(img) => {
            if img.width == src_res && img.height == src_res {
                img.rgba.clone()
            } else {
                img.resize_rgba(src_res).rgba
            }
        }
        None => {
            let lower = mat.name.to_ascii_lowercase();
            let bare_metal = [
                ":brass", ":chrome", ":copper", ":steel", ":iron", ":metallic", ":stainless", ":gold", ":nickel",
                ":silver",
            ]
            .iter()
            .any(|tag| lower.ends_with(tag) || lower.contains(tag));
            let metallic = if bare_metal && mat.metallic < 0.5 { 0.85 } else { mat.metallic.clamp(0.0, 1.0) };
            let r = (mat.roughness.clamp(0.04, 1.0) * 255.0).round() as u8;
            let m = (metallic * 255.0).round() as u8;
            crate::gas_station::scalar_orm_map_of(src_res as usize, r, m)
        }
    };
    Ok((src_res as usize, alb, nrm, orm))
}

fn survey_plate(key: &str) -> Option<usize> {
    ["clump-sward/lush", "clump-sward/worn"].iter().position(|&k| k == key)
}

fn surveyed_digest(spec: &crate::gas_station::GasUv4kSpec) -> Option<String> {
    survey_plate(&spec.material_key)?;
    if spec.has_alpha { return None; }
    let maps = [&spec.albedo, spec.normal.as_ref()?, spec.orm.as_ref()?];
    for (i, map) in maps.iter().enumerate() {
        if map.bytes == 0 || map.sha256.len() != 64 || !map.sha256.bytes().all(|b| b.is_ascii_hexdigit())
            || maps[..i].iter().any(|m| m.sha256.eq_ignore_ascii_case(&map.sha256)) {
            return None;
        }
    }
    // Legacy UV4K caches also accept upsampled inputs and generated maps.
    // Validate the source size, independently of a 2048 output rollback.
    Some(format!("survey-4096x3-v1|{}|{}|{}|{}", maps[0].bytes, maps[1].bytes, maps[2].bytes, spec.digest_tag()))
}

fn check_survey_map_size(side: usize) -> Result<()> {
    ensure!(side == 4096, "surveyed clump-sward needs 4096-square source maps, got {side}");
    Ok(())
}

impl Cc0Runtime {
    pub fn start(
        cache: Option<std::path::PathBuf>,
        started: Instant,
        uv4k_specs: Vec<Uv4kSpec>,
        ground: Option<[u32; 2]>,
    ) -> Self {
        enum CookItem {
            Cc0(ac::SetKind, u32, ac::SetDef),
            Detail(u32, usize),
            Uv4kAsset(u32, crate::gas_station::GasUv4kSpec, bool),
            /// One or more `uv4k` layers sharing the exact same embedded GLB PBR atlas
            /// (`content_digest`), cooked once and uploaded to every bound layer without
            /// duplicate BC7/BC5 work or `.eocc` temp-file races.
            Uv4kGlbGroup {
                layers: Vec<u32>,
                spec: GlbUv4kSpec,
            },
            Uv4kPack(u32, PackUv4kSpec),
        }
        let mut sets = rc::all_sets();
        // The same jobs and worker limit. Hand the first two results directly
        // to the pump, so a faster unrelated worker cannot take either slot.
        let priority = ground.filter(|pair| pair.iter().all(|l| {
            sets.iter().any(|(k, layer, _)| *k == ac::SetKind::Material && layer == l)
        }));
        if let Some(pair) = priority {
            sets.sort_by_key(|(k, layer, _)| *k != ac::SetKind::Material || !pair.contains(layer));
        }
        let (front, first) = std::sync::mpsc::sync_channel::<Arrival>(0);
        let mut items: Vec<CookItem> = sets.into_iter()
            .map(|(k, l, d)| CookItem::Cc0(k, l, d))
            .collect();
        if eo_render::pbr_pipeline::detail_layer() {
            let base = ac::DECAL_SETS.len() as u32;
            for slot in 0..ac::DETAIL_LAYER_COUNT {
                items.push(CookItem::Detail(base + slot as u32, slot));
            }
        }
        let mut glb_groups: std::collections::HashMap<String, usize> = std::collections::HashMap::new();
        let base_payloads = items.len();
        let mut total = base_payloads;
        let mut unregistered_uv4k = Vec::new();
        let mut seen_keys = HashSet::new();
        for spec in uv4k_specs {
            if !seen_keys.insert(spec.material_key().to_owned()) { continue; }
            let Some(layer) = rc::uv4k_layer_of(spec.material_key()) else {
                unregistered_uv4k.push(spec.material_key().to_owned());
                continue;
            };
            let surveyed = matches!(&spec, Uv4kSpec::Surveyed(_));
            match spec {
                Uv4kSpec::Asset(s) | Uv4kSpec::Surveyed(SurveyPlate(s)) => {
                    items.push(CookItem::Uv4kAsset(layer, s, surveyed));
                    total += 1;
                }
                Uv4kSpec::Pack(s) => {
                    items.push(CookItem::Uv4kPack(layer, s));
                    total += 1;
                }
                Uv4kSpec::Glb(s) => {
                    // A packed height map and an ordinary ORM atlas may share RGB.
                    let mut s = s;
                    if eo_assets::material_tags::height_depth_m(&s.material_key) > 0. {
                        s.content_digest.push_str("|height");
                    }
                    if let Some(&idx) = glb_groups.get(&s.content_digest) {
                        if let CookItem::Uv4kGlbGroup { layers, .. } = &mut items[idx] {
                            if !layers.contains(&layer) {
                                layers.push(layer);
                                total += 1;
                            }
                        }
                    } else {
                        let idx = items.len();
                        glb_groups.insert(s.content_digest.clone(), idx);
                        items.push(CookItem::Uv4kGlbGroup { layers: vec![layer], spec: s });
                        total += 1;
                    }
                }
            }
        }
        // If any Fillmore/Geary 4K PBR keys were registered via `eo_render::cc0::set_uv4k_materials`
        // or `append_uv4k_materials` without being explicitly passed in `uv4k_specs`, load and
        // SHA-256-verify them automatically so the GPU arrays never wait on an unqueued layer.
        let need_fg = rc::FILLMORE_GEARY_UV4K_KEYS
            .iter()
            .any(|k| rc::uv4k_layer_of(k).is_some() && !seen_keys.contains(*k));
        if need_fg {
            if let Ok(paths) = eo_data::DataPaths::discover() {
                match fillmore_geary_uv4k_specs(&paths.repo_root) {
                    Ok(fg_specs) => {
                        for spec in fg_specs {
                            if let Some(layer) = rc::uv4k_layer_of(&spec.material_key) {
                                if seen_keys.insert(spec.material_key.clone()) {
                                    items.push(CookItem::Uv4kAsset(layer, spec, false));
                                    total += 1;
                                }
                            }
                        }
                    }
                    Err(e) => {
                        eprintln!("cc0: fillmore-geary 4K PBR unavailable ({e:#})");
                    }
                }
            }
        }
        let items = Arc::new(items);
        let (tx, rx) = std::sync::mpsc::sync_channel::<Arrival>(2);
        let next = Arc::new(AtomicUsize::new(0));
        let root = ac::root().unwrap_or_default();
        let rebuild = eo_render::pbr_pipeline::rebuild_vt();
        let periodic = eo_render::pbr_pipeline::periodic_road_detail();
        let seamless = eo_render::seamless_detail::on();
        // A few threads: from the cache a set is a read and a digest (0.1-0.2 s), and
        // only two are queued at a time; more only crowded the boot (a 20 ms pump
        // was measured with twelve) without bringing the sets in sooner. (A first cook,
        // without the cache, takes a few minutes on six.)
        let threads = (std::thread::available_parallelism().map(|p| p.get()).unwrap_or(4) / 4).clamp(2, 6);
        for _ in 0..threads {
            let mut front = priority.map(|_| front.clone());
            let (tx, next, items, root, cache) = (tx.clone(), next.clone(), items.clone(), root.clone(), cache.clone());
            std::thread::Builder::new()
                .name("eo-cc0-cook".into())
                .spawn(move || {
                    eo_render::hitch::worker_started(); // below the render thread
                    loop {
                        let i = next.fetch_add(1, Ordering::SeqCst);
                        // The increasing index gives us no more priority work.
                        // Do not keep that receiver connected if an earlier
                        // worker exits before delivering its scan.
                        if i >= 2 {
                            front = None;
                        }
                        let Some(item) = items.get(i) else { break };
                        match item {
                            CookItem::Cc0(kind, layer, def) => {
                                let r = if *kind == ac::SetKind::Material && eo_render::virtual_texture::index(*layer).is_some() {
                                    if eo_render::pbr_pipeline::vt_city() {
                                        let pack = eo_assets::virtual_texture::load_city_scan(&root, def, cache.as_deref(), rebuild).map(measured)
                                            .unwrap_or_else(|err| {
                                                eprintln!("vt: {} unavailable, using neutral pinned fallback: {err:#}", def.id);
                                                eo_assets::virtual_texture::unavailable_scan(def)
                                            });
                                        Ok(Payload::Virtual(def.id, pack))
                                    } else {
                                        eo_assets::virtual_texture::load_scan(&root, def, cache.as_deref(), rebuild).map(measured).map(|p| Payload::Virtual(def.id, p))
                                    }
                                } else {
                                    ac::load_cached(&root, def, cache.as_deref()).map(Payload::Full)
                                }.map_err(|e| format!("{}: {e:#}", def.id));
                                let sender = front.as_ref().unwrap_or(&tx);
                                if sender.send((*kind, *layer, r)).is_err() {
                                    break;
                                }
                            }
                            CookItem::Detail(layer, slot) => {
                                let r = ac::cook_detail_cached_with_options(&root, *slot, cache.as_deref(), periodic, seamless)
                                    .map(Payload::Full)
                                    .or_else(|err| {
                                        if eo_render::virtual_texture::city_source(ac::DETAIL_SOURCES[*slot]) {
                                            eprintln!("vt: detail-{} unavailable, using neutral detail fallback: {err:#}", slot);
                                            Ok(Payload::NeutralDetail(ac::DETAIL_SOURCES[*slot], eo_assets::virtual_texture::unavailable_detail(*slot)))
                                        } else { Err(err) }
                                    })
                                    .map_err(|e| format!("detail-{slot}: {e:#}"));
                                if tx.send((ac::SetKind::Decal, *layer, r)).is_err() { break; }
                            }
                            CookItem::Uv4kAsset(layer, spec, surveyed) => {
                                let cook = |digest: &str, strict: bool| ac::cook_uv4k_cached(
                                    &spec.material_key,
                                    digest,
                                    spec.has_alpha,
                                    eo_assets::material_tags::height_depth_m(&spec.material_key) > 0.,
                                    cache.as_deref(),
                                    || {
                                        let (ar, alb) = decode_uv4k_rgba(&spec.root, &spec.albedo)?;
                                        let nrm = match &spec.normal {
                                            Some(a) => {
                                                let (nr, data) = decode_uv4k_rgba(&spec.root, a)?;
                                                anyhow::ensure!(nr == ar, "uv4k normal res {nr} != albedo res {ar}");
                                                data
                                            }
                                            None => crate::gas_station::flat_normal_map_of(ar),
                                        };
                                        let orm = match &spec.orm {
                                            Some(a) => {
                                                let (or_, data) = decode_uv4k_rgba(&spec.root, a)?;
                                                anyhow::ensure!(or_ == ar, "uv4k ORM res {or_} != albedo res {ar}");
                                                data
                                            }
                                            None => crate::gas_station::scalar_orm_map_of(ar, spec.fallback_rough_u8, spec.fallback_metal_u8),
                                        };
                                        // Equal-size checks above cover the normal and ORM.
                                        if strict { check_survey_map_size(ar)?; }
                                        Ok((ar, alb, nrm, orm))
                                    },
                                );
                                let ordinary = || cook(&spec.digest_tag(), false).map(Payload::Full);
                                let res = if let Some(slot) = survey_plate(&spec.material_key).filter(|_| *surveyed) {
                                    match surveyed_digest(spec) {
                                        Some(digest) => cook(&digest, true).map(|s| Payload::SurveyedPlate(slot, s)),
                                        None => Err(anyhow::anyhow!("missing or aliased PBR source descriptors")),
                                    }.or_else(|err| {
                                        // Leave the ordinary city fallback intact, but it cannot
                                        // attest this layer for regional raster, rays or blades.
                                        eprintln!("{}: survey plate unavailable: {err:#}", spec.material_key);
                                        ordinary()
                                    })
                                } else {
                                    ordinary()
                                }.map_err(|e| format!("{}: {e:#}", spec.material_key));
                                if tx.send((ac::SetKind::Material, *layer, res)).is_err() {
                                    break;
                                }
                            }
                            CookItem::Uv4kPack(layer, spec) => {
                                let res = ac::cook_uv4k_cached(&spec.material_key, &spec.digest(), false, false, cache.as_deref(), || decode_pack_uv4k_rgba(spec))
                                    .map(Payload::Full)
                                    .map_err(|e| format!("{}: {e:#}", spec.material_key));
                                if tx.send((ac::SetKind::Material, *layer, res)).is_err() {
                                    break;
                                }
                            }
                            CookItem::Uv4kGlbGroup { layers, spec } => {
                                let cooked = ac::cook_uv4k_cached(
                                    &spec.cache_id,
                                    &spec.content_digest,
                                    spec.has_alpha,
                                    eo_assets::material_tags::height_depth_m(&spec.material_key) > 0.,
                                    cache.as_deref(),
                                    || decode_glb_uv4k_rgba(spec),
                                )
                                .map_err(|e| format!("{}: {e:#}", spec.material_key));
                                match cooked {
                                    Ok(set) => {
                                        let mut set = Some(set);
                                        let last_pos = layers.len().saturating_sub(1);
                                        for (pos, &layer) in layers.iter().enumerate() {
                                            let payload = if pos == last_pos {
                                                set.take().expect("last uv4k layer consumes cooked set")
                                            } else {
                                                set.as_ref().expect("cooked set available").clone()
                                            };
                                            if tx.send((ac::SetKind::Material, layer, Ok(Payload::Full(payload)))).is_err() {
                                                return;
                                            }
                                        }
                                    }
                                    Err(err) => {
                                        for &layer in layers {
                                            if tx.send((ac::SetKind::Material, layer, Err(err.clone()))).is_err() {
                                                return;
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                })
                .expect("spawn cc0 cook thread");
        }
        let stream_on = eo_render::pbr_pipeline::texture_stream();
        let residency = stream_on.then(|| {
            rc::StreamResidency::new(rc::material_layers(), rc::stream_tail_slices(), rc::stream_pool_slots())
        });
        let monolithic_bytes = 3 * rc::array_bytes(ac::material_res(), rc::material_layers());
        Self {
            rx,
            first: priority.map(|_| first),
            total,
            received: 0,
            uploaded: 0,
            in_queue: 0,
            mats: vec![Default::default(); rc::material_layers()],
            height_max: vec![],
            decals: vec![Default::default(); rc::decal_layers()],
            residency,
            material_uploads: MaterialUploads::new(rc::material_layers()),
            #[cfg(test)]
            deferred_backing: None,
            finished: false,
            failed: false,
            started,
            stats: Cc0Stats {
                sets: total,
                unqueued_uv4k_layers: (rc::material_layers() - rc::uv4k_base_layer())
                    .saturating_sub(total - base_payloads),
                unregistered_uv4k,
                stream_on,
                stream_pool_slots: rc::stream_pool_slots(),
                stream_monolithic_bytes: monolithic_bytes,
                ..Default::default()
            },
        }
    }

    fn at_ms(&self) -> f64 {
        self.started.elapsed().as_secs_f64() * 1e3
    }

    fn stop_cooks(&mut self, renderer: &Renderer, error: String) {
        // Workers can be parked in either bounded send. The failed runtime
        // remains attached for its report, so release both receivers now.
        self.first = None;
        self.rx = std::sync::mpsc::channel().1;
        renderer.cancel_early_ground();
        eprintln!("cc0: {error}; the CC0 sets stay off and the renderer keeps its own materials");
        self.stats.failed.push(error);
        self.failed = true;
    }

    /// Queue arrived sets (two in the queue at most); write the tables once all are on the GPU.
    pub fn pump(&mut self, renderer: &Renderer, queue: &wgpu::Queue, uploads: &mut UploadQueue, materials: &MaterialTable, kit_means: Option<&[[f32; 3]]>) {
        if self.finished || self.failed {
            return;
        }
        while self.in_queue < 2 && self.received < self.total {
            let ground = self.first.is_some();
            let rx = self.first.as_ref().unwrap_or(&self.rx);
            let (kind, layer, r) = match rx.try_recv() {
                Ok(arrival) => arrival,
                Err(std::sync::mpsc::TryRecvError::Empty) => break,
                Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                    self.stop_cooks(renderer, "CC0 workers closed before all scans arrived".into());
                    return;
                }
            };
            self.received += 1;
            if self.received == 2 {
                self.first = None;
            }
            if self.stats.first_set_at_ms.is_none() {
                self.stats.first_set_at_ms = Some(self.at_ms());
            }
            if self.received == self.total {
                self.stats.all_received_at_ms = Some(self.at_ms());
            }
            if let Ok(Payload::NeutralDetail(id, _)) = &r {
                renderer.cc0.note_virtual_detail_fallback(id);
            }
            if let Ok(Payload::SurveyedPlate(slot, _)) = &r {
                self.material_uploads.surveyed[*slot] = Some(layer);
            }
            let origin = r.as_ref().map(|payload| self.stats.received(payload)).unwrap_or("error");
            match r {
                Ok(Payload::Virtual(id, pack)) => {
                    self.stats.longest_set_ms = self.stats.longest_set_ms.max(pack.ms);
                    self.stats.gpu_block_bytes += pack.tail.iter().map(|p| p.len() as u64).sum::<u64>();
                    let [r,g,b,mean_rough,mean_ao,mean_height,u,v] = pack.means;
                    self.mats[layer as usize] = rc::LayerInfo {
                        mean_rgb: [r,g,b], mean_rough, mean_ao, mean_height, size_m: [u,v],
                    };
                    self.height_max.extend(pack.height_max.map(|h| (layer, h)));
                    eprintln!("startup: virtual texture {layer} {origin} {:.2} ms ({id})", pack.ms);
                    self.material_uploads.layers[layer as usize] = rc::LayerStatus::virtual_pack(&pack);
                    renderer.cc0.install_virtual(eo_render::virtual_texture::index(layer).unwrap(), pack);
                    self.uploaded += 1;
                }
                Ok(Payload::Full(mut set) | Payload::SurveyedPlate(_, mut set) | Payload::NeutralDetail(_, mut set)) => {
                    self.stats.longest_set_ms = self.stats.longest_set_ms.max(set.ms);
                    self.stats.gpu_block_bytes += set.bytes();
                    let info = rc::LayerInfo::from_set(&set);
                    if kind == ac::SetKind::Material && eo_render::hex_skip::asked() {
                        self.height_max.push((layer, set.height_max()));
                    }
                    match kind {
                        ac::SetKind::Material => self.mats[layer as usize] = info,
                        ac::SetKind::Decal => self.decals[layer as usize] = info,
                    }
                    let idx = match kind {
                        ac::SetKind::Material => layer as u64,
                        ac::SetKind::Decal => 512 + layer as u64,
                    };
                    let destination = if let (ac::SetKind::Material, Some(res)) = (kind, self.residency.as_mut()) {
                        // Always write the 512 px..4 px mip tail into the resident 8x8 tail atlas slice.
                        renderer.cc0_write_stream_tail(queue, layer as usize, &set);
                        self.material_uploads.layers[layer as usize] = rc::LayerStatus::stream_tail(set.res);
                        let prio = rc::stream_layer_priority(layer as usize);
                        res.request(layer as usize, prio).map(|slice| slice as u32)
                    } else {
                        Some(layer)
                    };
                    if let Some(gpu_layer) = destination {
                        if kind == ac::SetKind::Material {
                            self.material_uploads.pending.push((layer, set.res));
                        }
                        let writes = rc::set_writes(kind, gpu_layer, &mut set);
                        if ground {
                            uploads.push_ground_scan(TAG_CC0 | idx, writes);
                        } else {
                            uploads.push(Job::new(TAG_CC0 | idx, writes, vec![]));
                        }
                        self.in_queue += 1;
                    } else {
                        // Tail-only layer: already resident in slice `layer / 64`, no 4K upload needed.
                        self.uploaded += 1;
                    }
                }
                Err(e) => {
                    self.stop_cooks(renderer, e);
                    return;
                }
            }
        }
        renderer.publish_early_ground(queue, &self.mats, &self.material_uploads.layers);
        if self.uploaded == self.total && self.material_uploads.pending.is_empty() && renderer.cc0.virtual_ready() {
            if let Some(km) = kit_means {
                let (mats, mapped) = rc::material_table(materials, km, &self.mats);
                let layers = rc::layer_table_with_residency(&self.mats, &self.decals, self.residency.as_ref());
                if let Some(res) = &self.residency {
                    self.stats.stream_resident_4k = res.resident_4k_count();
                    let pool_bytes = 3 * rc::array_bytes(ac::material_res(), rc::gpu_material_slices());
                    let saved_mb = self.stats.stream_monolithic_bytes.saturating_sub(pool_bytes) as f64 / 1e6;
                    eprintln!(
                        "cc0 stream: {} 4K pool slots + {} tail slice(s) ({:.1} MB vs {:.1} MB monolithic; saved {:.1} MB VRAM)",
                        self.stats.stream_resident_4k,
                        rc::stream_tail_slices(),
                        pool_bytes as f64 / 1e6,
                        self.stats.stream_monolithic_bytes as f64 / 1e6,
                        saved_mb
                    );
                }
                renderer.cc0_finish(queue, &mats, &layers);
                renderer.cc0_height_max(queue, &self.height_max); // (`--hex-weight-skip`)
                let published = self.material_uploads.take_published(self.residency.as_ref());
                self.publish_backing(renderer, published);
                self.stats.materials_mapped = mapped;
                // (SU2 audit) which materials draw no scan, and why
                let cov = rc::coverage(materials, &mats);
                eprintln!(
                    "cc0 coverage: {} of {} materials draw a scan, {} glass, {} without one (kit bakes {}, vertex colour by design {}, vertex colour with no class {}, own UV0 maps {}, flat {}); kit without a scan: {:?}",
                    cov.mapped,
                    cov.total,
                    cov.glass,
                    cov.unmapped(),
                    cov.kit_no_scan.values().sum::<usize>(),
                    cov.vertex_excluded,
                    cov.vertex_no_scan.values().sum::<usize>(),
                    cov.uv0_own_maps,
                    cov.flat.values().sum::<usize>(),
                    cov.kit_no_scan
                );
                eprintln!("cc0 coverage json: {}", cov.json());
                self.stats.coverage = Some(cov.json());
                self.stats.ready_at_ms = Some(self.at_ms());
                self.finished = true;
                eo_render::devlog_msg!(
                    eo_render::devlog::Channel::Assets,
                    eo_render::devlog::Level::Info,
                    "cc0 ready sets={} cached={} cooked={} vram={:.1}MB mapped_mats={} at={:.0}ms",
                    self.total,
                    self.stats.from_cache,
                    self.stats.cooked,
                    self.stats.gpu_block_bytes as f64 / 1e6,
                    mapped,
                    self.at_ms(),
                );
                eprintln!(
                    "cc0: {} sets at {} px on the GPU ({} from the cache, {} cooked; {:.1} MB of BC blocks), {mapped} material routes, {} neutral scans, {} neutral detail layers, ready {:.0} ms after process start",
                    self.total,
                    ac::material_res(),
                    self.stats.from_cache,
                    self.stats.cooked,
                    self.stats.gpu_block_bytes as f64 / 1e6,
                    self.stats.neutral_scans.len(),
                    self.stats.neutral_detail.len(),
                    self.at_ms()
                );
            }
        }
    }

    fn publish_backing(&mut self, renderer: &Renderer, published: Vec<rc::LayerStatus>) {
        #[cfg(test)]
        if let Some(delayed) = &mut self.deferred_backing {
            assert!(delayed.is_empty());
            *delayed = published;
            return;
        }
        renderer.publish_trace_finish_means(&self.mats, &published, self.material_uploads.surveyed);
        renderer.cc0.publish_material_layer_status(published);
    }

    // Exercise an intervening draw with actual uploads but no published
    // backing receipts. Keep the cache, regional cut and survey intact.
    #[cfg(test)]
    pub(crate) fn hold_backing(&mut self) {
        assert!(self.deferred_backing.is_none() && !self.settled());
        self.deferred_backing = Some(Vec::new());
    }

    #[cfg(test)]
    pub(crate) fn release_backing(&mut self, renderer: &Renderer) {
        let published = self.deferred_backing.take().unwrap();
        assert!(self.finished && !published.is_empty());
        self.publish_backing(renderer, published);
    }

    pub fn after_pump(&mut self, done: &[u64]) {
        for &t in done {
            if t & TAG_CC0 != 0 && t >> 58 == 0 {
                self.material_uploads.complete(t);
                self.uploaded += 1;
                self.in_queue = self.in_queue.saturating_sub(1);
            }
        }
    }

    /// Every set on the GPU and the tables written (or given up).
    pub fn settled(&self) -> bool {
        self.finished || self.failed
    }

    /// Source provenance of the cooked pair. Publication and current backing
    /// are separate renderer checks, including on a warm disk-cache hit.
    pub(crate) fn surveyed_sward_sources_verified(&self) -> bool {
        self.finished && matches!(self.material_uploads.surveyed, [Some(a), Some(b)] if a != b)
    }

    pub fn report(&self) -> serde_json::Value {
        let s = &self.stats;
        serde_json::json!({
            "sets": s.sets, "material_res": ac::material_res(), "from_cache": s.from_cache, "cooked": s.cooked, "longest_set_ms": s.longest_set_ms,
            "process_start_to_first_set_ms": s.first_set_at_ms, "process_start_to_all_sets_ms": s.all_received_at_ms,
            "process_start_to_on_ms": s.ready_at_ms, "failed": s.failed, "gpu_block_bytes": s.gpu_block_bytes,
            "materials_mapped": s.materials_mapped, "coverage": s.coverage, "on": self.finished,
            "neutral_scans":s.neutral_scans, "neutral_detail":s.neutral_detail,
            "pinned_only_scans": s.pinned_only_scans, "unregistered_uv4k": s.unregistered_uv4k,
            "unqueued_uv4k_layers": s.unqueued_uv4k_layers,
            "surveyed_sward_layers": self.material_uploads.surveyed,
            "surveyed_sward_sources_verified": self.surveyed_sward_sources_verified(),
            "all_sources_loaded": self.finished && s.neutral_scans.is_empty() && s.neutral_detail.is_empty()
                && s.pinned_only_scans.is_empty() && s.unregistered_uv4k.is_empty()
                && s.unqueued_uv4k_layers == 0 && s.failed.is_empty(),
            "texture_stream": s.stream_on, "stream_pool_slots": s.stream_pool_slots,
            "stream_resident_4k": s.stream_resident_4k, "stream_monolithic_bytes": s.stream_monolithic_bytes,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn material_upload_status_requires_the_matching_completion() {
        let mut uploads = MaterialUploads::new(3);
        uploads.pending.push((1, 2048));
        uploads.complete(TAG_CC0 | 512); // decal completion
        uploads.complete(TAG_CC0 | 2); // different material
        assert_eq!(uploads.layers, vec![rc::LayerStatus::default(); 3]);
        uploads.complete(TAG_CC0 | 1);
        assert!(uploads.pending.is_empty());
        let layers = uploads.take_published(None);
        assert_eq!(layers[1], rc::LayerStatus::full(2048));
        assert!(!layers[0].ready() && !layers[2].ready());
    }

    #[test]
    fn material_upload_status_downgrades_evicted_full_uploads() {
        let mut uploads = MaterialUploads::new(3);
        let mut residency = rc::StreamResidency::new(3, 1, 1);
        let slot = residency.request(0, 40).unwrap();
        uploads.layers[0] = rc::LayerStatus::stream_tail(4096);
        uploads.pending.push((0, 4096));
        assert_eq!(residency.request(1, u32::MAX), Some(slot));
        uploads.layers[1] = rc::LayerStatus::stream_tail(4096);
        uploads.pending.push((1, 4096));

        // The first completion arrives after its slot has been reassigned.
        uploads.complete(TAG_CC0);
        uploads.complete(TAG_CC0 | 1);
        let layers = uploads.take_published(Some(&residency));
        assert_eq!(layers[0], rc::LayerStatus::stream_tail(4096));
        assert_eq!(layers[1], rc::LayerStatus::full(4096));
        assert!(!layers[2].ready());
    }

    #[test]
    fn neutral_materials_are_not_counted_as_cooked_or_cached_scans() {
        use eo_assets::virtual_texture::{unavailable_detail, unavailable_scan};
        let mut stats = Cc0Stats::default();
        let def = &ac::MATERIAL_SETS[0];
        let item = Payload::Virtual(def.id, unavailable_scan(def));
        assert_eq!(stats.received(&item), "neutral");
        let detail = Payload::NeutralDetail(ac::DETAIL_SOURCES[0], unavailable_detail(0));
        assert_eq!(stats.received(&detail), "neutral");
        assert_eq!((stats.cooked, stats.from_cache), (0, 0));
        assert_eq!(stats.neutral_scans, [def.id]);
        assert_eq!(stats.neutral_detail, [ac::DETAIL_SOURCES[0]]);
    }

    #[test]
    fn clump_sward_survey_rejects_partial_aliased_and_upsampled_sources() {
        let asset = |n: u8| AssetRef {
            url: format!("/assets/{n}"), bytes: 13,
            sha256: format!("{n:02x}").repeat(32), storey: None,
        };
        let spec = crate::gas_station::GasUv4kSpec {
            material_key: "clump-sward/lush".into(), root: Default::default(),
            albedo: asset(1), normal: Some(asset(2)), orm: Some(asset(3)),
            has_alpha: false, fallback_rough_u8: 218, fallback_metal_u8: 0,
        };
        assert_ne!(surveyed_digest(&spec).unwrap(), spec.digest_tag());
        for bad in [
            crate::gas_station::GasUv4kSpec { has_alpha: true, ..spec.clone() },
            crate::gas_station::GasUv4kSpec { normal: None, ..spec.clone() },
            crate::gas_station::GasUv4kSpec { orm: None, ..spec.clone() },
            crate::gas_station::GasUv4kSpec { orm: Some(asset(1)), ..spec.clone() },
            crate::gas_station::GasUv4kSpec { material_key: "clump-sward/mulch".into(), ..spec.clone() },
            crate::gas_station::GasUv4kSpec { albedo: AssetRef { bytes: 0, ..asset(1) }, ..spec.clone() },
            crate::gas_station::GasUv4kSpec { albedo: AssetRef { sha256: "g".repeat(64), ..asset(1) }, ..spec.clone() },
        ] {
            assert!(surveyed_digest(&bad).is_none());
        }
        assert_eq!(survey_plate("clump-sward/worn"), Some(1));
        assert_eq!(survey_plate("station/paint"), None);
        assert!(check_survey_map_size(4096).is_ok());
        assert!(check_survey_map_size(2048).is_err());
    }

    #[test]
    fn clump_sward_requires_distinct_complete_roles_across_both_plates() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap().parent().unwrap();
        let pair = clump_sward_uv4k_specs(root);
        assert!(survey_sources(&pair));
        assert!(!survey_sources(&pair[..1]));
        let mut duplicate = pair.clone();
        duplicate.push(pair[0].clone());
        assert!(!survey_sources(&duplicate));
        let mut alias = pair.clone();
        alias[1].normal.as_mut().unwrap().sha256 = pair[0].albedo.sha256.to_ascii_uppercase();
        assert!(surveyed_digest(&alias[1]).is_some());
        assert!(!survey_sources(&alias));
        let mut swapped = pair.clone();
        let worn = &mut swapped[1];
        std::mem::swap(&mut worn.normal, &mut worn.orm);
        assert!(surveyed_digest(worn).is_some());
        assert!(!survey_sources(&swapped));
    }

    #[test]
    fn clump_sward_uv4k_specs_loads_and_verifies_4k_provenance() {
        let root = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .and_then(|p| p.parent())
            .expect("repo root")
            .to_path_buf();
        let specs = clump_sward_uv4k_specs(&root);
        let off = sward_inputs(&root, false).collect::<Vec<_>>();
        assert_eq!(off.len(), 3);
        assert!(off.iter().all(|s| matches!(s, Uv4kSpec::Asset(_))));
        let admitted = sward_inputs(&root, true)
            .filter(|s| matches!(s, Uv4kSpec::Surveyed(_)))
            .map(|s| s.material_key().to_owned()).collect::<Vec<_>>();
        assert_eq!(admitted, ["clump-sward/lush", "clump-sward/worn"]);
        let keys: Vec<&str> = specs.iter().map(|s| s.material_key.as_str()).collect();
        assert_eq!(keys, ["clump-sward/lush", "clump-sward/worn", "clump-sward/mulch"]);
        for spec in &specs {
            assert!(!spec.has_alpha, "{} must be opaque", spec.material_key);
            assert_eq!(surveyed_digest(spec).is_some(), spec.material_key != "clump-sward/mulch");
            let normal = spec.normal.as_ref().expect("normal map");
            let orm = spec.orm.as_ref().expect("orm map");
            for asset in [&spec.albedo, normal, orm] {
                let bytes = eo_assets::glb::read_verified(&asset.path(&spec.root), asset)
                    .unwrap_or_else(|e| panic!("verify {} failed: {e:#}", asset.url));
                assert!(bytes.len() >= 2 && bytes[0] == 0xFF && bytes[1] == 0xD8, "{} must be JPEG", asset.url);
            }
        }
    }

    #[test]
    fn fillmore_geary_uv4k_specs_verify_sha256_and_decode_4k() {
        let paths = eo_data::DataPaths::discover().expect("repo data paths");
        let specs = fillmore_geary_uv4k_specs(&paths.repo_root).expect("load & verify fillmore-geary specs");
        assert_eq!(specs.len(), rc::FILLMORE_GEARY_UV4K_KEYS.len());
        let keys: Vec<&str> = specs.iter().map(|s| s.material_key.as_str()).collect();
        for want in rc::FILLMORE_GEARY_UV4K_KEYS {
            assert!(keys.contains(&want), "missing uv4k spec {want}");
        }
        // Verify baseline JPEG decoding at full 4096x4096 for the first set's albedo/normal/orm.
        let s0 = &specs[0];
        let (ar, alb) = decode_uv4k_rgba(&s0.root, &s0.albedo).expect("decode albedo");
        let (nr, nrm) = decode_uv4k_rgba(&s0.root, s0.normal.as_ref().unwrap()).expect("decode normal");
        let (or_, orm) = decode_uv4k_rgba(&s0.root, s0.orm.as_ref().unwrap()).expect("decode orm");
        assert_eq!((ar, nr, or_), (4096, 4096, 4096));
        assert_eq!(alb.len(), 4096 * 4096 * 4);
        assert_eq!(nrm.len(), 4096 * 4096 * 4);
        assert_eq!(orm.len(), 4096 * 4096 * 4);
    }
}
