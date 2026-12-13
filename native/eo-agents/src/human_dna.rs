//! Unified Digital-Human DNA pipeline (`Player == Every NPC`).
//!
//! Loads deterministic headless Blender 5.3 + MPFB2 outputs from
//! `external/human-dna/generated/manifest.json` (canonical high-poly `Bip01`
//! base LOD0–3 GLBs with 67 ARKit/viseme morphs + DNA identity morphs, 4K
//! projected photographic skin texture sets, modular thickened tailored
//! wardrobe GLBs with cloth-sway weights, and `.eohair` GPU 3D strand grooms),
//! cooks them into a dedicated `HUM1` cache separate from Rocketbox's default
//! `COOK_VERSION = 8` `.eoal` cache, and resolves deterministic `CitizenDna`
//! phenotypes identically for the playable character and every street NPC.

use crate::morphs::{CookedMorphs, extract_primitive_morphs, finalize_morphs};
use crate::packed_glb::{Glb, decode_png_rgba};
use crate::people::{Atlas, CookedTier, HdHeadLayer};
use crate::rocketbox::{
    ATLAS_LEVELS, ATLAS_RES, BipSkeleton, Frame, JOINTS, compress_hd_chain,
    compute_mikkt_tangents, frame_of, head_eye_metrics, joint_map, skeleton_of,
};
use crate::{
    AgentVertex, EOHAIR_KIND_BEARD, EOHAIR_KIND_EYEBROW, EOHAIR_KIND_EYELASH, EOHAIR_KIND_SCALP,
    EOHAIR_KIND_STUBBLE, EoHairStrand, HERO_ATTR_HAS_HD_UV, HERO_ATTR_IS_CORNEA,
    HERO_ATTR_IS_HD_BODY, HERO_ATTR_MICRO_GROOM, HERO_GROOM_DNA_CARD_LOD, HeroMorphDelta,
    HeroStrandGroom, HeroVertexExtra, LODS, M_ROLE_BODY_SKIN, M_ROLE_CLOTH, M_ROLE_CORNEA_IRIS,
    M_ROLE_FACE_SKIN, M_ROLE_HAIR, M_ROLE_LIPS, M_ROLE_SCLERA, M_ROLE_TEETH, srgb_to_linear,
    tag_with_role,
};
use anyhow::{Context, Result, anyhow, bail};
use glam::{Mat3, Vec3};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};

/// Bump when the Unified Digital-Human DNA cook layout or `HUM1` binary format changes.
/// 2: Prim 3 (dna_sclera inner eyeball) tagged M_ROLE_CORNEA_IRIS opaque for iris+pupil+sclera,
///    position-welded cross-primitive smooth skin normals, watertight head asymmetry, quadrant UV inset.
/// 3: Phase 2 city-wide scaling: `sex_hint` on outfits/grooms, `default_iris_idx` on identity records,
///    sex-aware archetype planner & crowd mixing, and decoupled `(skin_layer, body_layer)` `hd_heads`.
pub const HUMAN_DNA_COOK_VERSION: u32 = 3;
/// Sex-compatibility tag for modular outfits and `.eohair` strand grooms (`0=unisex, 1=female, 2=male`).
pub const SEX_UNISEX: u8 = 0;
pub const SEX_FEMALE: u8 = 1;
pub const SEX_MALE: u8 = 2;

/// Pack decoupled `(skin_layer, body_layer)` into `HeroInstanceData::rig_info[2]` (`hd_layer`).
/// When `body_layer == skin_layer`, high 16 bits stay `0` (100% backward-compatible with Rocketbox & Phase 1);
/// otherwise high 16 bits store `body_layer + 1` so `people_skin_morph.wgsl` selects `body_layer` for
/// `HERO_VFLAG_HD_BODY` garment vertices and `skin_layer` for head/body skin vertices without duplicating 4K skins!
#[inline]
pub const fn pack_hd_layer(skin_layer: u32, body_layer: u32) -> u32 {
    if skin_layer == u32::MAX {
        u32::MAX
    } else if body_layer == skin_layer {
        skin_layer & 0xffff
    } else {
        (skin_layer & 0xffff) | (((body_layer + 1) & 0xffff) << 16)
    }
}

/// Unpack `HeroInstanceData::rig_info[2]` back into `(skin_layer, body_layer)`.
#[inline]
pub const fn unpack_hd_layer(packed: u32) -> (u32, u32) {
    if packed == u32::MAX {
        (u32::MAX, u32::MAX)
    } else {
        let skin = packed & 0xffff;
        let hi = (packed >> 16) & 0xffff;
        let body = if hi > 0 { hi - 1 } else { skin };
        (skin, body)
    }
}

/// Parse or conservatively infer a `SEX_*` compatibility hint from optional manifest text and asset id.
pub fn sex_hint_from_str(hint: Option<&str>, id: &str) -> u8 {
    if let Some(s) = hint {
        let low = s.trim().to_ascii_lowercase();
        if matches!(low.as_str(), "female" | "f" | "woman" | "women") {
            return SEX_FEMALE;
        }
        if matches!(low.as_str(), "male" | "m" | "man" | "men") {
            return SEX_MALE;
        }
        if matches!(low.as_str(), "unisex" | "any" | "both" | "neutral") {
            return SEX_UNISEX;
        }
    }
    let low = id.to_ascii_lowercase();
    if low.contains("female")
        || low.contains("_f_")
        || low.starts_with("f_")
        || low.contains("ponytail")
        || low.contains("wavy_bob")
        || low.contains("_bob")
        || low.contains("chignon")
        || low.contains("updo")
        || low.contains("bun")
        || low.contains("long_waves")
        || low.contains("long_straight")
        || low.contains("pixie")
        || low.contains("_lob")
        || low.contains("blouse")
        || low.contains("cardigan")
        || low.contains("skirt")
        || low.contains("dress")
    {
        return SEX_FEMALE;
    }
    if low.contains("male")
        || low.contains("_m_")
        || low.starts_with("m_")
        || low.contains("beard")
        || low.contains("stubble")
        || low.contains("mustache")
        || low.contains("goatee")
        || low.contains("buzz")
        || low.contains("fade")
        || low.contains("crew_cut")
        || low.contains("pompadour")
        || low.contains("combover")
    {
        return SEX_MALE;
    }
    SEX_UNISEX
}

/// True when an outfit or groom with `hint` can naturally pair with an identity of sex `is_male`.
#[inline]
pub const fn sex_compatible(hint: u8, is_male: bool) -> bool {
    hint == SEX_UNISEX || (is_male && hint == SEX_MALE) || (!is_male && hint == SEX_FEMALE)
}
/// Dedicated cache magic for Unified Digital-Human DNA libraries (separate from Rocketbox `EOAL`).
pub const HUM1_MAGIC: &[u8; 4] = b"HUM1";
/// `.eohair` binary header magic (`#207` locked binary spec).
pub const EOHAIR_MAGIC: &[u8; 4] = b"EOHR";
pub const EOHAIR_VERSION: u32 = 1;
const EOHAIR_HEADER_BYTES: usize = 64;
const EOHAIR_MAX_STRANDS: usize = 250_000;
const EOHAIR_MAX_VERTS_PER_STRAND: usize = 32;

/// Locate `<human-dna>/generated` when `manifest.json` exists on disk.
pub fn generated_root() -> Option<PathBuf> {
    eo_data::external::HUMAN_DNA
        .root()
        .map(|r| r.join("generated"))
        .filter(|g| g.join("manifest.json").is_file())
}

// ------------------------------------------------------------------ Manifest schema (#207)

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct HumanDnaManifest {
    pub version: u32,
    pub phase: u32,
    pub generator: String,
    pub rig: ManifestRig,
    pub canonical: ManifestCanonical,
    pub skins: Vec<ManifestSkin>,
    pub wardrobe: ManifestWardrobe,
    pub grooms: Vec<ManifestGroom>,
    pub sha256: BTreeMap<String, String>,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct ManifestRig {
    pub joints: u32,
    pub hip_height_m: f32,
    pub up_axis: String,
    pub forward_axis: String,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct ManifestCanonical {
    pub lods: Vec<String>,
    pub face_prim_index: u32,
    pub face_tri_count: u32,
    pub expression_morph_count: u32,
    pub identities: Vec<ManifestIdentity>,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct ManifestIdentity {
    pub id: String,
    pub morph_name: String,
    pub sex: String,
    pub age: u32,
    pub height_m: f32,
    pub default_skin: String,
    pub default_groom: String,
    pub default_eyebrow: Option<String>,
    pub default_eyelash: Option<String>,
    pub default_beard: Option<String>,
    pub default_outfit: String,
    pub default_iris_idx: Option<u8>,
    pub eye_left: [f32; 4],
    pub eye_right: [f32; 4],
    pub head_center: [f32; 4],
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct ManifestSkin {
    pub id: String,
    pub res: u32,
    pub melanin: u8,
    pub age_tier: u8,
    pub sex_hint: String,
    pub has_freckles: bool,
    pub default_iris_idx: u8,
    pub albedo: String,
    pub normal: String,
    pub roughness_cavity_sss: String,
    pub wrinkle_normal: String,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct ManifestWardrobe {
    pub pieces: Vec<ManifestGarmentPiece>,
    pub outfits: Vec<ManifestOutfit>,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct ManifestGarmentPiece {
    pub id: String,
    pub slot: String,
    pub glb: String,
    pub cloth_kind: u8,
    pub default_dye_rgb: [f32; 3],
    pub has_dna_morphs: bool,
    pub sex_hint: Option<String>,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct ManifestOutfit {
    pub id: String,
    pub upper: String,
    pub lower: String,
    pub footwear: String,
    pub sex_hint: Option<String>,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct ManifestGroom {
    pub id: String,
    pub kind: String,
    pub eohair: String,
    pub cards_glb: Option<String>,
    pub strand_count: u32,
    pub verts_per_strand: u32,
    pub default_color_lin: [f32; 3],
    pub sex_hint: Option<String>,
}

impl HumanDnaManifest {
    pub fn load(gen_root: &Path) -> Result<(Self, String)> {
        let p = gen_root.join("manifest.json");
        let raw = std::fs::read(&p).with_context(|| format!("reading {}", p.display()))?;
        let digest = eo_assets::glb::sha256_hex(&raw);
        let manifest: Self =
            serde_json::from_slice(&raw).with_context(|| format!("parsing {}", p.display()))?;
        if manifest.version != 1 {
            bail!("unsupported human-dna manifest version {}", manifest.version);
        }
        if manifest.canonical.lods.is_empty() || manifest.canonical.identities.is_empty() {
            bail!("human-dna manifest lacks canonical LODs or identities");
        }
        Ok((manifest, digest))
    }

    pub fn read_verified(&self, gen_root: &Path, rel: &str) -> Result<Vec<u8>> {
        let p = gen_root.join(rel);
        let bytes = std::fs::read(&p).with_context(|| format!("reading {}", p.display()))?;
        if let Some(want) = self.sha256.get(rel) {
            let got = eo_assets::glb::sha256_hex(&bytes);
            if !got.eq_ignore_ascii_case(want) {
                bail!("human-dna {rel}: SHA-256 mismatch (got {got}, manifest {want})");
            }
        }
        Ok(bytes)
    }
}

pub fn groom_kind_from_str(s: &str) -> u32 {
    match s {
        "scalp_hair" | "scalp" | "hair" => EOHAIR_KIND_SCALP,
        "eyebrow" | "brow" => EOHAIR_KIND_EYEBROW,
        "eyelash" | "lash" => EOHAIR_KIND_EYELASH,
        "facial_stubble" | "stubble" => EOHAIR_KIND_STUBBLE,
        "facial_beard" | "beard" => EOHAIR_KIND_BEARD,
        _ => EOHAIR_KIND_SCALP,
    }
}

// ------------------------------------------------------------------ .eohair binary parser/writer (#207)

#[inline]
fn rd_u32(b: &[u8], off: usize) -> u32 {
    u32::from_le_bytes(b[off..off + 4].try_into().unwrap())
}

#[inline]
fn rd_f32(b: &[u8], off: usize) -> f32 {
    f32::from_le_bytes(b[off..off + 4].try_into().unwrap())
}

/// Parse a binary `.eohair` strand groom blob (`#207` locked little-endian 16-byte-aligned spec).
pub fn parse_eohair(bytes: &[u8], id: String) -> Result<HeroStrandGroom> {
    if bytes.len() < EOHAIR_HEADER_BYTES {
        bail!("eohair {id}: truncated header ({} bytes)", bytes.len());
    }
    if &bytes[0..4] != EOHAIR_MAGIC {
        bail!("eohair {id}: bad magic {:?}", &bytes[0..4]);
    }
    let version = rd_u32(bytes, 4);
    if version != EOHAIR_VERSION {
        bail!("eohair {id}: unsupported version {version}");
    }
    let kind = rd_u32(bytes, 8);
    if kind > EOHAIR_KIND_BEARD {
        bail!("eohair {id}: invalid kind {kind}");
    }
    let flags = rd_u32(bytes, 12);
    let strand_count = rd_u32(bytes, 16) as usize;
    let verts_per_strand = rd_u32(bytes, 20) as usize;
    let attach_prim_idx = rd_u32(bytes, 24);
    let attach_tri_count = rd_u32(bytes, 28);
    let aabb_min = [rd_f32(bytes, 32), rd_f32(bytes, 36), rd_f32(bytes, 40)];
    let aabb_max = [rd_f32(bytes, 44), rd_f32(bytes, 48), rd_f32(bytes, 52)];
    let default_color_lin = [rd_f32(bytes, 56), rd_f32(bytes, 60), 0.0];
    // Note: header layout from #207:
    //   0..4 magic, 4..8 version, 8..12 kind, 12..16 flags,
    //   16..20 strand_count, 20..24 verts_per_strand, 24..28 attach_prim_idx, 28..32 attach_tri_count,
    //   32..44 aabb_min[3], 44..56 aabb_max[3], 56..68? Wait: 56 + 12 + 4 = 72 if default_color_lin[3] + pad!
    // Check header byte size carefully:
    //   8 x u32 = 32 B
    //   aabb_min [f32; 3] = 12 B (off 32..44)
    //   aabb_max [f32; 3] = 12 B (off 44..56)
    //   remaining in 64 B header = 8 B (or 72 B if full 3 floats + pad): detect exact stride cleanly!
    if strand_count == 0 || strand_count > EOHAIR_MAX_STRANDS {
        bail!("eohair {id}: invalid strand_count {strand_count}");
    }
    if !(2..=EOHAIR_MAX_VERTS_PER_STRAND).contains(&verts_per_strand) {
        bail!("eohair {id}: invalid verts_per_strand {verts_per_strand}");
    }
    let strand_bytes = strand_count * 32;
    let vert_bytes = strand_count * verts_per_strand * 16;
    let body_bytes = strand_bytes + vert_bytes;

    // Accept exact 64-byte, 72-byte (3x f32 default_color_lin + pad), or 80-byte (16-byte aligned)
    // header cleanly by exact payload size!
    let (header_len, color_lin) = if bytes.len() == 64 + body_bytes {
        let r = rd_f32(bytes, 56);
        let g = rd_f32(bytes, 60);
        let c = if r.is_finite() && g.is_finite() && (0.0..=2.0).contains(&r) && (0.0..=2.0).contains(&g) {
            [r, g, (g * 0.72).clamp(0.0, 1.0)]
        } else {
            let p = rd_u32(bytes, 56);
            [
                srgb_to_linear((p & 0xff) as f32 / 255.0),
                srgb_to_linear(((p >> 8) & 0xff) as f32 / 255.0),
                srgb_to_linear(((p >> 16) & 0xff) as f32 / 255.0),
            ]
        };
        (64usize, c)
    } else if bytes.len() == 72 + body_bytes || bytes.len() == 80 + body_bytes {
        let hlen = bytes.len() - body_bytes;
        let c = [rd_f32(bytes, 56), rd_f32(bytes, 60), rd_f32(bytes, 64)];
        let c = if c.iter().all(|v| v.is_finite() && *v >= 0.0 && *v <= 4.0) {
            c
        } else {
            default_color_lin
        };
        (hlen, c)
    } else {
        bail!(
            "eohair {id}: payload truncated (got {} bytes, need {} for {} strands x {} verts)",
            bytes.len(),
            64 + body_bytes,
            strand_count,
            verts_per_strand
        );
    };

    let strand_slice = &bytes[header_len..header_len + strand_bytes];
    let mut strands: Vec<EoHairStrand> = bytemuck::pod_collect_to_vec(strand_slice);
    let vert_slice = &bytes[header_len + strand_bytes..header_len + body_bytes];
    let mut control_verts: Vec<[f32; 4]> = bytemuck::pod_collect_to_vec(vert_slice);

    for (si, s) in strands.iter_mut().enumerate() {
        if attach_tri_count > 0 && s.tri_idx >= attach_tri_count {
            bail!("eohair {id}: strand {si} tri_idx {} >= attach_tri_count {attach_tri_count}", s.tri_idx);
        }
        if !s.bary_u.is_finite() || !s.bary_v.is_finite() || !s.root_radius.is_finite() || !s.tip_radius.is_finite() {
            bail!("eohair {id}: strand {si} has non-finite attribute");
        }
        s.bary_u = s.bary_u.clamp(0.0, 1.0);
        s.bary_v = s.bary_v.clamp(0.0, 1.0 - s.bary_u);
        s.root_radius = s.root_radius.clamp(5e-6, 0.01);
        s.tip_radius = s.tip_radius.clamp(2e-6, s.root_radius);
        s.stiffness = s.stiffness.clamp(0.0, 1.0);
        if !s.lod_priority.is_finite() {
            s.lod_priority = si as f32 / strand_count.max(1) as f32;
        }
    }
    for (vi, v) in control_verts.iter().enumerate() {
        if !v.iter().all(|c| c.is_finite()) {
            bail!("eohair {id}: control vertex {vi} non-finite");
        }
    }

    // Ensure strands are sorted ascending by `lod_priority` so GPU LOD thinning is a prefix slice.
    let is_sorted = strands.windows(2).all(|w| w[0].lod_priority <= w[1].lod_priority);
    if !is_sorted {
        let mut order: Vec<usize> = (0..strand_count).collect();
        order.sort_by(|&a, &b| strands[a].lod_priority.total_cmp(&strands[b].lod_priority));
        let mut sorted_strands = Vec::with_capacity(strand_count);
        let mut sorted_verts = Vec::with_capacity(control_verts.len());
        for idx in order {
            sorted_strands.push(strands[idx]);
            let base = idx * verts_per_strand;
            sorted_verts.extend_from_slice(&control_verts[base..base + verts_per_strand]);
        }
        strands = sorted_strands;
        control_verts = sorted_verts;
    }

    Ok(HeroStrandGroom {
        id,
        kind,
        flags: flags | 1,
        strand_count: strand_count as u32,
        verts_per_strand: verts_per_strand as u32,
        attach_prim_idx,
        attach_tri_count,
        aabb_min,
        aabb_max,
        default_color_lin: color_lin,
        strands,
        control_verts,
    })
}

/// Serialize a `HeroStrandGroom` into `.eohair` binary format (72-byte full-RGB header + 32 B strands + 16 B verts).
pub fn write_eohair(g: &HeroStrandGroom) -> Vec<u8> {
    let mut out = Vec::with_capacity(72 + g.strands.len() * 32 + g.control_verts.len() * 16);
    out.extend_from_slice(EOHAIR_MAGIC);
    out.extend_from_slice(&EOHAIR_VERSION.to_le_bytes());
    out.extend_from_slice(&g.kind.to_le_bytes());
    out.extend_from_slice(&(g.flags | 1).to_le_bytes());
    out.extend_from_slice(&g.strand_count.to_le_bytes());
    out.extend_from_slice(&g.verts_per_strand.to_le_bytes());
    out.extend_from_slice(&g.attach_prim_idx.to_le_bytes());
    out.extend_from_slice(&g.attach_tri_count.to_le_bytes());
    for v in g.aabb_min {
        out.extend_from_slice(&v.to_le_bytes());
    }
    for v in g.aabb_max {
        out.extend_from_slice(&v.to_le_bytes());
    }
    for v in g.default_color_lin {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(bytemuck::cast_slice(&g.strands));
    out.extend_from_slice(bytemuck::cast_slice(&g.control_verts));
    out
}

// ------------------------------------------------------------------ Unified CitizenDna & Catalog

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct DnaIdentityRecord {
    pub id: String,
    pub is_male: bool,
    pub age: u32,
    pub height_m: f32,
    pub default_skin_idx: usize,
    pub default_outfit_idx: usize,
    /// `[scalp_hair, eyebrow, eyelash, facial_hair]` indices into `Library::strand_grooms` (`u32::MAX` = none).
    pub default_grooms: [u32; 4],
    pub default_iris_idx: Option<u8>,
    pub eye_left: [f32; 4],
    pub eye_right: [f32; 4],
    pub head_center: [f32; 4],
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct DnaSkinRecord {
    pub id: String,
    pub res: u32,
    pub melanin: u8,
    pub age_tier: u8,
    pub is_male: bool,
    pub has_freckles: bool,
    pub default_iris_idx: u8,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct DnaOutfitRecord {
    pub id: String,
    pub cloth_kind: u8,
    pub default_dye_rgb: [f32; 3],
    pub upper_id: String,
    pub lower_id: String,
    pub footwear_id: String,
    pub sex_hint: u8,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct DnaGroomRecord {
    pub id: String,
    pub kind: u32,
    pub strand_groom_idx: u32,
    pub default_color_lin: [f32; 3],
    pub strand_count: u32,
    pub verts_per_strand: u32,
    pub sex_hint: u8,
}

/// One cooked `(identity, outfit)` archetype entry backed by a `Library::models` index.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct DnaArchetypeRecord {
    pub identity_idx: usize,
    pub outfit_idx: usize,
    pub skin_idx: usize,
    pub model: u32,
    pub hd_head_layer: u32,
    pub face_first_index: u32,
    pub face_tri_count: u32,
}

/// Runtime catalog stored in `Library::human_dna` (persisted in `HUM1` cache; `None` on Rocketbox/`medium`).
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct HumanDnaCatalog {
    pub phase: u32,
    pub manifest_digest: String,
    pub identities: Vec<DnaIdentityRecord>,
    pub skins: Vec<DnaSkinRecord>,
    pub outfits: Vec<DnaOutfitRecord>,
    pub grooms: Vec<DnaGroomRecord>,
    pub archetypes: Vec<DnaArchetypeRecord>,
}

/// Deterministic unified phenotype for ANY citizen in San Francisco — playable character and every NPC alike.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CitizenDna {
    pub seed: u64,
    pub identity_idx: usize,
    pub archetype_idx: usize,
    pub model: u32,
    pub skin_idx: usize,
    pub hd_head_layer: u32,
    pub outfit_idx: usize,
    pub cloth_kind: u8,
    /// `[scalp_hair, eyebrow, eyelash, facial_hair]` indices into `Library::strand_grooms` (`u32::MAX` = none).
    pub grooms: [u32; 4],
    /// Linear RGB hair/brow/lash/beard color (`xyz`) + root-to-tip melanin gradient (`w`, `0..1`).
    pub hair_color_grad: [f32; 4],
    /// Linear RGB garment tint.
    pub garment_dye_rgb: [f32; 3],
    pub skin_melanin: u8,
    pub age_wrinkle: u8,
    pub is_male: bool,
    pub has_freckles: bool,
    pub iris_color_idx: u8,
    pub height_scale: f32,
    /// Subtle deterministic 1–2 mm natural facial asymmetry coefficients (`[-1..+1]`).
    pub asymmetry: [f32; 4],
}

#[inline]
pub(crate) fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

#[inline]
fn dna_unit(seed: u64, salt: u64) -> f32 {
    let h = splitmix64(seed ^ salt.wrapping_mul(0x517c_c1b7_2722_0a95));
    ((h >> 40) as f32) / ((1u32 << 24) as f32)
}

/// Deterministic natural human hair colors (linear RGB) paired with root-to-tip gradient.
const NATURAL_HAIR_COLORS: [([f32; 3], f32); 8] = [
    ([0.016, 0.014, 0.012], 0.14), // jet black
    ([0.032, 0.022, 0.016], 0.22), // deep espresso
    ([0.068, 0.042, 0.026], 0.28), // dark chestnut brown
    ([0.135, 0.078, 0.042], 0.34), // warm medium brown
    ([0.215, 0.105, 0.046], 0.36), // auburn
    ([0.340, 0.220, 0.105], 0.42), // golden blonde
    ([0.245, 0.185, 0.115], 0.35), // ash blonde
    ([0.360, 0.345, 0.330], 0.20), // silver / mature salt-and-pepper
];

impl HumanDnaCatalog {
    pub fn is_empty(&self) -> bool {
        self.archetypes.is_empty() || self.identities.is_empty()
    }

    /// Resolve an exact curated identity preset (`0..identities.len()`).
    pub fn resolve_preset(&self, index: usize) -> Option<CitizenDna> {
        if self.is_empty() {
            return None;
        }
        let id_idx = index % self.identities.len();
        let ident = &self.identities[id_idx];
        let arch_idx = self
            .archetypes
            .iter()
            .position(|a| a.identity_idx == id_idx && a.outfit_idx == ident.default_outfit_idx)
            .or_else(|| self.archetypes.iter().position(|a| a.identity_idx == id_idx))
            .unwrap_or(0);
        let arch = &self.archetypes[arch_idx];
        let skin = self.skins.get(arch.skin_idx).or_else(|| self.skins.first())?;
        let outfit = self.outfits.get(arch.outfit_idx).or_else(|| self.outfits.first());
        let hair_rgb = ident.default_grooms[0]
            .ne(&u32::MAX)
            .then(|| self.grooms.iter().find(|g| g.strand_groom_idx == ident.default_grooms[0]).map(|g| g.default_color_lin))
            .flatten()
            .unwrap_or([0.032, 0.022, 0.016]);
        let grad = if ident.age >= 50 { 0.18 } else { 0.28 };
        let seed = splitmix64((id_idx as u64).wrapping_add(0x444e_4131));
        Some(CitizenDna {
            seed,
            identity_idx: id_idx,
            archetype_idx: arch_idx,
            model: arch.model,
            skin_idx: arch.skin_idx,
            hd_head_layer: arch.hd_head_layer,
            outfit_idx: arch.outfit_idx,
            cloth_kind: outfit.map_or(0, |o| o.cloth_kind),
            grooms: ident.default_grooms,
            hair_color_grad: [hair_rgb[0], hair_rgb[1], hair_rgb[2], grad],
            garment_dye_rgb: outfit.map_or([1.0; 3], |o| o.default_dye_rgb),
            skin_melanin: skin.melanin,
            age_wrinkle: skin.age_tier,
            is_male: ident.is_male,
            has_freckles: skin.has_freckles,
            iris_color_idx: ident.default_iris_idx.unwrap_or(skin.default_iris_idx),
            height_scale: 1.0,
            asymmetry: [
                (dna_unit(seed, 1) - 0.5) * 2.0,
                (dna_unit(seed, 2) - 0.5) * 2.0,
                (dna_unit(seed, 3) - 0.5) * 2.0,
                (dna_unit(seed, 4) - 0.5) * 2.0,
            ],
        })
    }

    /// Resolve a curated archetype slot (`0..archetypes.len()`):
    /// - `0..identities.len()`: exact curated identity preset (`resolve_preset`)
    /// - `identities.len()..archetypes.len()`: exact extra `(identity, outfit)` archetype paired
    ///   deterministically with a distinct sex-compatible Phase 2 scalp hairstyle!
    pub fn resolve_archetype(&self, index: usize) -> Option<CitizenDna> {
        if self.is_empty() {
            return None;
        }
        let arch_idx = index % self.archetypes.len();
        if arch_idx < self.identities.len() {
            return self.resolve_preset(arch_idx);
        }
        let arch = &self.archetypes[arch_idx];
        let ident = &self.identities[arch.identity_idx];
        let skin = self.skins.get(arch.skin_idx).or_else(|| self.skins.first())?;
        let outfit = self.outfits.get(arch.outfit_idx).or_else(|| self.outfits.first());
        let mut grooms = ident.default_grooms;
        let matching_scalps: Vec<u32> = self
            .grooms
            .iter()
            .filter(|g| g.kind == EOHAIR_KIND_SCALP && sex_compatible(g.sex_hint, ident.is_male))
            .map(|g| g.strand_groom_idx)
            .collect();
        if matching_scalps.len() > 1 {
            let alt: Vec<u32> = matching_scalps
                .iter()
                .copied()
                .filter(|&gi| gi != ident.default_grooms[0])
                .collect();
            let pool = if !alt.is_empty() { &alt } else { &matching_scalps };
            grooms[0] = pool[(arch_idx - self.identities.len()) % pool.len()];
        }
        let hair_rgb = grooms[0]
            .ne(&u32::MAX)
            .then(|| self.grooms.iter().find(|g| g.strand_groom_idx == grooms[0]).map(|g| g.default_color_lin))
            .flatten()
            .unwrap_or([0.032, 0.022, 0.016]);
        let grad = if ident.age >= 50 { 0.18 } else { 0.28 };
        let seed = splitmix64((arch_idx as u64).wrapping_add(0x444e_4132));
        Some(CitizenDna {
            seed,
            identity_idx: arch.identity_idx,
            archetype_idx: arch_idx,
            model: arch.model,
            skin_idx: arch.skin_idx,
            hd_head_layer: arch.hd_head_layer,
            outfit_idx: arch.outfit_idx,
            cloth_kind: outfit.map_or(0, |o| o.cloth_kind),
            grooms,
            hair_color_grad: [hair_rgb[0], hair_rgb[1], hair_rgb[2], grad],
            garment_dye_rgb: outfit.map_or([1.0; 3], |o| o.default_dye_rgb),
            skin_melanin: skin.melanin,
            age_wrinkle: skin.age_tier,
            is_male: ident.is_male,
            has_freckles: skin.has_freckles,
            iris_color_idx: ident.default_iris_idx.unwrap_or(skin.default_iris_idx),
            height_scale: 1.0,
            asymmetry: [
                (dna_unit(seed, 1) - 0.5) * 2.0,
                (dna_unit(seed, 2) - 0.5) * 2.0,
                (dna_unit(seed, 3) - 0.5) * 2.0,
                (dna_unit(seed, 4) - 0.5) * 2.0,
            ],
        })
    }

    /// Shared sex-aware seeded DNA mixer powering BOTH `resolve_seed` (Player `--player-dna <seed>`)
    /// and `resolve_for_model` (every street NPC), guaranteeing identical variety & visual parity.
    fn mix_seeded_dna(&self, arch_idx: usize, seed: u64) -> Option<CitizenDna> {
        let arch = self.archetypes.get(arch_idx)?;
        let ident = self.identities.get(arch.identity_idx)?;
        let skin = self.skins.get(arch.skin_idx).or_else(|| self.skins.first())?;
        let outfit = self.outfits.get(arch.outfit_idx).or_else(|| self.outfits.first());

        // Start from the identity's natural groom bundle, varying strictly within sex-compatible
        // scalp/eyebrow/facial-hair pools across all Phase 2 grooms.
        let mut grooms = ident.default_grooms;
        let scalp_pool: Vec<u32> = self
            .grooms
            .iter()
            .filter(|g| g.kind == EOHAIR_KIND_SCALP && sex_compatible(g.sex_hint, ident.is_male))
            .map(|g| g.strand_groom_idx)
            .collect();
        if scalp_pool.len() > 1 && dna_unit(seed, 17) < 0.65 {
            grooms[0] = scalp_pool[(splitmix64(seed ^ 0x2002) as usize) % scalp_pool.len()];
        }
        let brow_pool: Vec<u32> = self
            .grooms
            .iter()
            .filter(|g| g.kind == EOHAIR_KIND_EYEBROW && sex_compatible(g.sex_hint, ident.is_male))
            .map(|g| g.strand_groom_idx)
            .collect();
        if brow_pool.len() > 1 && dna_unit(seed, 19) < 0.30 {
            grooms[1] = brow_pool[(splitmix64(seed ^ 0x2103) as usize) % brow_pool.len()];
        }
        if ident.is_male {
            let beard_pool: Vec<u32> = self
                .grooms
                .iter()
                .filter(|g| g.kind == EOHAIR_KIND_STUBBLE || g.kind == EOHAIR_KIND_BEARD)
                .map(|g| g.strand_groom_idx)
                .collect();
            if !beard_pool.is_empty() {
                let r = dna_unit(seed, 23);
                if r < 0.28 {
                    grooms[3] = u32::MAX; // clean-shaven
                } else if r < 0.64 {
                    grooms[3] = ident.default_grooms[3];
                } else {
                    grooms[3] = beard_pool[(splitmix64(seed ^ 0x3003) as usize) % beard_pool.len()];
                }
            }
        } else {
            grooms[3] = u32::MAX;
        }

        // Hair color: keep authored natural tone 55% of the time, else natural palette pick
        // honoring age/melanin realism.
        let base_hair = grooms[0]
            .ne(&u32::MAX)
            .then(|| self.grooms.iter().find(|g| g.strand_groom_idx == grooms[0]).map(|g| g.default_color_lin))
            .flatten()
            .unwrap_or([0.032, 0.022, 0.016]);
        let (hair_rgb, hair_grad) = if dna_unit(seed, 31) < 0.55 {
            let v = 0.88 + dna_unit(seed, 32) * 0.24;
            ([base_hair[0] * v, base_hair[1] * v, base_hair[2] * v], if ident.age >= 50 { 0.18 } else { 0.28 })
        } else if ident.age >= 52 {
            NATURAL_HAIR_COLORS[7]
        } else if skin.melanin >= 140 {
            NATURAL_HAIR_COLORS[(splitmix64(seed ^ 0x4004) as usize) % 3]
        } else {
            NATURAL_HAIR_COLORS[(splitmix64(seed ^ 0x4004) as usize) % 7]
        };

        // Subtle natural melanin jitter (+/- 10) and height variation (0.96..1.04) around identity stature.
        let mel_delta = ((dna_unit(seed, 41) - 0.5) * 20.0).round() as i32;
        let skin_melanin = (skin.melanin as i32 + mel_delta).clamp(12, 235) as u8;
        let height_scale = 0.96 + dna_unit(seed, 43) * 0.08;
        let base_dye = outfit.map_or([0.45, 0.45, 0.45], |o| o.default_dye_rgb);
        let dye_v = 0.88 + dna_unit(seed, 47) * 0.24;
        let garment_dye_rgb = [
            (base_dye[0] * dye_v).clamp(0.02, 0.95),
            (base_dye[1] * dye_v).clamp(0.02, 0.95),
            (base_dye[2] * dye_v).clamp(0.02, 0.95),
        ];

        // Natural iris diversity matching skin melanin distribution.
        let base_iris = ident.default_iris_idx.unwrap_or(skin.default_iris_idx);
        let iris_color_idx = if dna_unit(seed, 53) < 0.68 || skin.melanin >= 135 {
            base_iris
        } else {
            match (splitmix64(seed ^ 0x5005) % 5) as u8 {
                0 => 0, // brown
                1 => 1, // hazel
                2 => 2, // blue
                3 => 3, // green
                _ => 7, // warm chestnut
            }
        };

        Some(CitizenDna {
            seed,
            identity_idx: arch.identity_idx,
            archetype_idx: arch_idx,
            model: arch.model,
            skin_idx: arch.skin_idx,
            hd_head_layer: arch.hd_head_layer,
            outfit_idx: arch.outfit_idx,
            cloth_kind: outfit.map_or(0, |o| o.cloth_kind),
            grooms,
            hair_color_grad: [hair_rgb[0], hair_rgb[1], hair_rgb[2], hair_grad],
            garment_dye_rgb,
            skin_melanin,
            age_wrinkle: skin.age_tier,
            is_male: ident.is_male,
            has_freckles: skin.has_freckles && dna_unit(seed, 59) < 0.75,
            iris_color_idx,
            height_scale,
            asymmetry: [
                (dna_unit(seed, 61) - 0.5) * 2.0,
                (dna_unit(seed, 62) - 0.5) * 2.0,
                (dna_unit(seed, 63) - 0.5) * 2.0,
                (dna_unit(seed, 64) - 0.5) * 2.0,
            ],
        })
    }

    /// Deterministically mix a full `CitizenDna` from an arbitrary 64-bit citizen/player seed.
    /// Player and every street NPC call this exact function (ZERO player-vs-NPC split!).
    pub fn resolve_seed(&self, seed: u64) -> Option<CitizenDna> {
        if self.is_empty() {
            return None;
        }
        let h0 = splitmix64(seed ^ 0x1001);
        let arch_idx = (h0 as usize) % self.archetypes.len();
        self.mix_seeded_dna(arch_idx, seed)
    }

    /// Resolve a CLI `--player-dna <preset|seed>` specifier identically through the unified DNA pool:
    /// - Exact identity id (e.g. `"sf_f_young_east_asian"`) -> curated identity preset
    /// - `"arch:<n>"` -> exact curated archetype slot `n` (`0..archetypes.len()`)
    /// - Small integer `0..identities.len()` -> curated identity preset
    /// - Larger decimal or `0x...` hex seed -> `resolve_seed(seed)`
    /// - Arbitrary string name -> deterministic SHA-256 64-bit seed -> `resolve_seed(seed)`
    pub fn resolve_spec(&self, spec: &str) -> Option<CitizenDna> {
        let s = spec.trim();
        if s.is_empty() || s.eq_ignore_ascii_case("default") {
            return self.resolve_preset(0);
        }
        if let Some(rest) = s.strip_prefix("arch:").or_else(|| s.strip_prefix("ARCH:")) {
            if let Ok(n) = rest.trim().parse::<usize>() {
                return self.resolve_archetype(n);
            }
        }
        if let Some(idx) = self.identities.iter().position(|id| id.id.eq_ignore_ascii_case(s)) {
            return self.resolve_preset(idx);
        }
        if let Some(hex) = s.strip_prefix("0x").or_else(|| s.strip_prefix("0X")) {
            if let Ok(seed) = u64::from_str_radix(hex, 16) {
                return self.resolve_seed(seed);
            }
        }
        if let Ok(n) = s.parse::<u64>() {
            if (n as usize) < self.identities.len() {
                return self.resolve_preset(n as usize);
            }
            return self.resolve_seed(n);
        }
        let hash = Sha256::digest(s.as_bytes());
        let seed = u64::from_le_bytes(hash[0..8].try_into().unwrap());
        self.resolve_seed(seed)
    }

    /// Look up the archetype corresponding to a cooked `Library::models` index.
    pub fn archetype_for_model(&self, model: u32) -> Option<&DnaArchetypeRecord> {
        self.archetypes.iter().find(|a| a.model == model)
    }

    /// Resolve `CitizenDna` constrained to a specific already-assigned model (keeping visual
    /// continuity for a walker while giving each citizen full sex-compatible hairstyle, beard,
    /// iris, garment dye, and melanin diversity identical to `resolve_seed`).
    pub fn resolve_for_model(&self, model: u32, seed: u64) -> Option<CitizenDna> {
        let arch_idx = self.archetypes.iter().position(|a| a.model == model)?;
        self.mix_seeded_dna(arch_idx, seed)
    }
}

// ------------------------------------------------------------------ Image & BC helpers

fn resample_rgba_linear(src_w: u32, src_h: u32, rgba: &[u8], dst_res: u32, srgb: bool) -> Vec<[f32; 4]> {
    let (sw, sh, d) = (src_w as usize, src_h as usize, dst_res as usize);
    let mut lut = [0.0f32; 256];
    for (i, slot) in lut.iter_mut().enumerate() {
        let x = i as f32 / 255.0;
        *slot = if srgb { srgb_to_linear(x) } else { x };
    }
    if sw == d && sh == d {
        return rgba
            .chunks_exact(4)
            .map(|c| [lut[c[0] as usize], lut[c[1] as usize], lut[c[2] as usize], c[3] as f32 / 255.0])
            .collect();
    }
    let sx = sw as f32 / d as f32;
    let sy = sh as f32 / d as f32;
    let mut out = vec![[0.0f32; 4]; d * d];
    for oy in 0..d {
        let y0 = ((oy as f32) * sy).floor() as usize;
        let y1 = (((oy + 1) as f32) * sy).ceil().min(sh as f32) as usize;
        let y1 = y1.max(y0 + 1).min(sh);
        for ox in 0..d {
            let x0 = ((ox as f32) * sx).floor() as usize;
            let x1 = (((ox + 1) as f32) * sx).ceil().min(sw as f32) as usize;
            let x1 = x1.max(x0 + 1).min(sw);
            let mut acc = [0.0f32; 4];
            let mut cnt = 0.0f32;
            for yy in y0..y1 {
                let row = yy * sw;
                for xx in x0..x1 {
                    let i = (row + xx) * 4;
                    acc[0] += lut[rgba[i] as usize];
                    acc[1] += lut[rgba[i + 1] as usize];
                    acc[2] += lut[rgba[i + 2] as usize];
                    acc[3] += rgba[i + 3] as f32 / 255.0;
                    cnt += 1.0;
                }
            }
            let inv = 1.0 / cnt.max(1.0);
            out[oy * d + ox] = [acc[0] * inv, acc[1] * inv, acc[2] * inv, acc[3] * inv];
        }
    }
    out
}

fn load_png_linear(gen_root: &Path, manifest: &HumanDnaManifest, rel: &str, res: u32, srgb: bool) -> Result<Vec<[f32; 4]>> {
    let bytes = manifest.read_verified(gen_root, rel)?;
    let (w, h, rgba) = decode_png_rgba(&bytes).with_context(|| format!("decoding {rel}"))?;
    Ok(resample_rgba_linear(w, h, &rgba, res, srgb))
}

fn solid_pixels(res: u32, val: [f32; 4]) -> Vec<[f32; 4]> {
    vec![val; (res as usize) * (res as usize)]
}

fn blit_quadrant(dst: &mut [[f32; 4]], dst_res: usize, qx: usize, qy: usize, src: &[[f32; 4]], src_res: usize) {
    let half = dst_res / 2;
    let ox = qx * half;
    let oy = qy * half;
    for y in 0..half {
        let sy = (y * src_res / half).min(src_res.saturating_sub(1));
        for x in 0..half {
            let sx = (x * src_res / half).min(src_res.saturating_sub(1));
            dst[(oy + y) * dst_res + (ox + x)] = src[sy * src_res + sx];
        }
    }
}

/// Extract embedded baseColor & normal texture (or material fallback) from a wardrobe/hair-card GLB.
fn extract_glb_pbr_maps(
    g: &Glb,
    res: u32,
    fallback_rgb_lin: [f32; 3],
    force_alpha: Option<f32>,
) -> (Vec<[f32; 4]>, Vec<[f32; 4]>) {
    let mut base_tex: Option<usize> = None;
    let mut norm_tex: Option<usize> = None;
    let mut factor = [fallback_rgb_lin[0], fallback_rgb_lin[1], fallback_rgb_lin[2], 1.0];
    if let Some(mat) = g.materials().first() {
        if let Some(pbr) = mat.get("pbrMetallicRoughness") {
            if let Some(arr) = pbr.get("baseColorFactor").and_then(|v| v.as_array()) {
                if arr.len() >= 3 {
                    factor = [
                        arr[0].as_f64().unwrap_or(fallback_rgb_lin[0] as f64) as f32,
                        arr[1].as_f64().unwrap_or(fallback_rgb_lin[1] as f64) as f32,
                        arr[2].as_f64().unwrap_or(fallback_rgb_lin[2] as f64) as f32,
                        arr.get(3).and_then(|v| v.as_f64()).unwrap_or(1.0) as f32,
                    ];
                }
            }
            if let Some(ti) = pbr
                .get("baseColorTexture")
                .and_then(|t| t.get("index"))
                .and_then(|i| i.as_u64())
            {
                base_tex = Some(ti as usize);
            }
        }
        if let Some(ti) = mat
            .get("normalTexture")
            .and_then(|t| t.get("index"))
            .and_then(|i| i.as_u64())
        {
            norm_tex = Some(ti as usize);
        }
    }
    let mut alb = base_tex
        .and_then(|ti| g.texture_rgba(ti).ok())
        .map(|(w, h, px)| {
            let mut lin = resample_rgba_linear(w, h, &px, res, true);
            for p in &mut lin {
                p[0] *= factor[0];
                p[1] *= factor[1];
                p[2] *= factor[2];
                p[3] *= factor[3];
            }
            lin
        })
        .unwrap_or_else(|| solid_pixels(res, factor));
    if let Some(a) = force_alpha {
        for p in &mut alb {
            p[3] = a;
        }
    }
    let nrm = norm_tex
        .and_then(|ti| g.texture_rgba(ti).ok())
        .map(|(w, h, px)| {
            let mut lin = resample_rgba_linear(w, h, &px, res, false);
            for p in &mut lin {
                let v = Vec3::new(p[0] * 2.0 - 1.0, p[1] * 2.0 - 1.0, (p[2] * 2.0 - 1.0).max(0.05)).normalize_or(Vec3::Z);
                p[0] = v.x * 0.5 + 0.5;
                p[1] = v.y * 0.5 + 0.5;
                p[2] = v.z * 0.5 + 0.5;
                p[3] = 1.0;
            }
            lin
        })
        .unwrap_or_else(|| solid_pixels(res, [0.5, 0.5, 1.0, 1.0]));
    (alb, nrm)
}

fn build_mid_far_atlas(
    skin_alb: &[[f32; 4]],
    skin_nrm: &[[f32; 4]],
    skin_aux: &[[f32; 4]],
    skin_res: usize,
    body_alb: &[[f32; 4]],
    body_nrm: &[[f32; 4]],
    body_res: usize,
    hair_alb: &[[f32; 4]],
    hair_res: usize,
) -> Atlas {
    let side = ATLAS_RES as usize;
    let half = side / 2;
    let mut alb = vec![[0.5f32, 0.5, 0.5, 1.0]; side * side];
    let mut nrm = vec![[0.5f32, 0.5, 1.0, 1.0]; side * side];
    let mut orm = vec![[1.0f32, 0.65, 0.0, 1.0]; side * side];

    // Left half (`u in [0..0.5], v in [0..1]`): unified canonical skin.
    for y in 0..side {
        let sy = (y * skin_res / side).min(skin_res.saturating_sub(1));
        for x in 0..half {
            let sx = (x * skin_res / half).min(skin_res.saturating_sub(1));
            let d = y * side + x;
            let s = sy * skin_res + sx;
            alb[d] = [skin_alb[s][0], skin_alb[s][1], skin_alb[s][2], 1.0];
            nrm[d] = skin_nrm[s];
            let aux = skin_aux[s];
            orm[d] = [aux[1].clamp(0.2, 1.0), aux[0].clamp(0.25, 0.95), 0.0, 1.0];
        }
    }
    // Top-right quadrant (`u in [0.5..1], v in [0..0.5]`): wardrobe 2x2 fabric atlas.
    for y in 0..half {
        let sy = (y * body_res / half).min(body_res.saturating_sub(1));
        for x in 0..half {
            let sx = (x * body_res / half).min(body_res.saturating_sub(1));
            let d = y * side + (half + x);
            let s = sy * body_res + sx;
            alb[d] = [body_alb[s][0], body_alb[s][1], body_alb[s][2], 1.0];
            nrm[d] = body_nrm[s];
            orm[d] = [0.95, 0.85, 0.0, 1.0];
        }
    }
    // Bottom-right quadrant (`u in [0.5..1], v in [0.5..1]`): far-LOD hair cards.
    for y in 0..half {
        let sy = (y * hair_res / half).min(hair_res.saturating_sub(1));
        for x in 0..half {
            let sx = (x * hair_res / half).min(hair_res.saturating_sub(1));
            let d = (half + y) * side + (half + x);
            let s = sy * hair_res + sx;
            alb[d] = hair_alb[s];
            nrm[d] = [0.5, 0.5, 1.0, 1.0];
            orm[d] = [0.90, 0.55, 0.0, 1.0];
        }
    }

    let bc0 = compress_hd_chain(alb, ATLAS_RES, texpresso::Format::Bc3, true, false, false);
    let bc1 = compress_hd_chain(nrm, ATLAS_RES, texpresso::Format::Bc5, false, false, true);
    let bc2 = compress_hd_chain(orm, ATLAS_RES, texpresso::Format::Bc1, false, false, false);
    Atlas {
        res: ATLAS_RES,
        maps: [vec![], vec![], vec![]],
        bc: [bc0, bc1, bc2],
        bc_levels: ATLAS_LEVELS,
    }
}

// ------------------------------------------------------------------ GLB mesh + DNA morph reader

/// Cooked tier for one Unified DNA archetype LOD (`0..=3`).
pub(crate) struct DnaCookedTier {
    pub tier: CookedTier,
    pub hero_extra: Vec<HeroVertexExtra>,
    pub morphs: Option<CookedMorphs>,
    pub face_tri_count: u32,
}

/// Cooked Unified DNA archetype ready to append to `Library`.
pub(crate) struct DnaCookedArchetype {
    pub identity_idx: usize,
    pub outfit_idx: usize,
    pub skin_idx: usize,
    pub id: String,
    pub is_male: bool,
    pub height: f32,
    pub skeleton: BipSkeleton,
    pub atlas: Atlas,
    pub tiers: [DnaCookedTier; LODS],
    pub cloth_kind: u8,
    pub age_wrinkle: u8,
    pub has_stubble: bool,
    pub has_freckles: bool,
    pub hair_rgb: [f32; 3],
    pub skin_melanin: u8,
    pub iris_color_idx: u8,
    pub eye_left: [f32; 4],
    pub eye_right: [f32; 4],
    pub head_center: [f32; 4],
    pub default_grooms: [u32; 4],
}

fn find_morph_target_index(mesh_json: &serde_json::Value, name: &str) -> Option<usize> {
    if name.is_empty() {
        return None;
    }
    let names = mesh_json
        .get("extras")
        .and_then(|e| e.get("targetNames"))
        .and_then(|a| a.as_array())?;
    names.iter().position(|v| v.as_str() == Some(name))
}

fn read_indices_u32(g: &Glb, prim: &serde_json::Value, nv: usize) -> Result<Vec<u32>> {
    if let Some(acc) = prim.get("indices").and_then(|x| x.as_u64()).map(|x| x as usize) {
        Ok(g.uints(acc)?.into_iter().map(|v| v[0]).collect())
    } else {
        Ok((0..nv as u32).collect())
    }
}

fn pack_skin_weights(raw_j: [u32; 4], raw_w: [f32; 4], f: &Frame, jmap: &[Option<u8>]) -> ([u8; 4], [u8; 4]) {
    let mut acc = [0.0f32; 55];
    for c in 0..4 {
        let w = raw_w[c];
        if !(w > 1e-6) {
            continue;
        }
        let Some(&node) = f.joints.get(raw_j[c] as usize) else { continue };
        if let Some(j) = jmap.get(node).copied().flatten() {
            acc[j as usize] += w;
        }
    }
    let mut top: Vec<(u8, f32)> = acc
        .iter()
        .enumerate()
        .filter(|&(_, &w)| w > 1e-6)
        .map(|(j, &w)| (j as u8, w))
        .collect();
    top.sort_by(|a, b| b.1.total_cmp(&a.1));
    top.truncate(4);
    if top.is_empty() {
        return ([0, 0, 0, 0], [255, 0, 0, 0]);
    }
    let sum: f32 = top.iter().map(|(_, w)| *w).sum();
    let mut jj = [0u8; 4];
    let mut ww = [0u8; 4];
    let mut total = 0u16;
    for (k, (j, w)) in top.iter().enumerate() {
        jj[k] = *j;
        let q = ((w / sum.max(1e-6)) * 255.0).round().clamp(0.0, 255.0) as u8;
        ww[k] = q;
        total += q as u16;
    }
    if total != 255 {
        let diff = 255i32 - total as i32;
        ww[0] = (ww[0] as i32 + diff).clamp(0, 255) as u8;
    }
    (jj, ww)
}

#[inline]
fn u16_uv(u: f32, v: f32) -> [u16; 2] {
    [
        (u.clamp(0.0, 1.0) * 65535.0).round() as u16,
        (v.clamp(0.0, 1.0) * 65535.0).round() as u16,
    ]
}

#[inline]
fn pos_weld_key(p: Vec3) -> [i32; 3] {
    [
        (p.x * 20_000.0).round() as i32,
        (p.y * 20_000.0).round() as i32,
        (p.z * 20_000.0).round() as i32,
    ]
}

/// Position-welded area-weighted smooth normals so UV seam splits NEVER introduce sharp creases.
fn recompute_welded_smooth_normals(pos: &[Vec3], indices: &[u32]) -> Vec<Vec3> {
    let mut bucket: HashMap<[i32; 3], Vec3> = HashMap::with_capacity(pos.len());
    for t in indices.chunks_exact(3) {
        let (a, b, c) = (t[0] as usize, t[1] as usize, t[2] as usize);
        if a >= pos.len() || b >= pos.len() || c >= pos.len() {
            continue;
        }
        let n = (pos[b] - pos[a]).cross(pos[c] - pos[a]);
        if !n.is_finite() {
            continue;
        }
        for &vi in &[a, b, c] {
            *bucket.entry(pos_weld_key(pos[vi])).or_insert(Vec3::ZERO) += n;
        }
    }
    pos.iter()
        .map(|&p| bucket.get(&pos_weld_key(p)).copied().unwrap_or(Vec3::Z).normalize_or(Vec3::Z))
        .collect()
}

/// Weld smooth normals across contiguous canonical skin primitives (`dna_face_skin` + `dna_lips` +
/// `dna_body_skin`) so face-to-lip and neck-to-body boundaries are 100% lighting-seam-free,
/// re-orthogonalizing `HeroVertexExtra::tangent` against each updated normal.
fn weld_skin_boundary_normals(
    verts: &mut [AgentVertex],
    indices: &[u32],
    extra: &mut [HeroVertexExtra],
    skin_vert_end: usize,
    skin_idx_end: usize,
) {
    if skin_vert_end == 0 || skin_idx_end < 3 {
        return;
    }
    let mut bucket: HashMap<[i32; 3], Vec3> = HashMap::with_capacity(skin_vert_end);
    for t in indices[..skin_idx_end].chunks_exact(3) {
        let (a, b, c) = (t[0] as usize, t[1] as usize, t[2] as usize);
        if a >= skin_vert_end || b >= skin_vert_end || c >= skin_vert_end {
            continue;
        }
        let pa = Vec3::from(verts[a].pos);
        let pb = Vec3::from(verts[b].pos);
        let pc = Vec3::from(verts[c].pos);
        let n = (pb - pa).cross(pc - pa);
        if !n.is_finite() {
            continue;
        }
        for &p in &[pa, pb, pc] {
            *bucket.entry(pos_weld_key(p)).or_insert(Vec3::ZERO) += n;
        }
    }
    for i in 0..skin_vert_end {
        let key = pos_weld_key(Vec3::from(verts[i].pos));
        if let Some(&acc) = bucket.get(&key) {
            let n = acc.normalize_or(Vec3::Z);
            verts[i].normal = crate::vehicles::pack_normal(n);
            if let Some(ex) = extra.get_mut(i) {
                let t_raw = Vec3::new(
                    ex.tangent[0] as f32 / 127.0,
                    ex.tangent[1] as f32 / 127.0,
                    ex.tangent[2] as f32 / 127.0,
                );
                let t_ortho = (t_raw - n * t_raw.dot(n)).normalize_or(Vec3::X);
                ex.tangent[0] = (t_ortho.x * 127.0).round().clamp(-127.0, 127.0) as i8;
                ex.tangent[1] = (t_ortho.y * 127.0).round().clamp(-127.0, 127.0) as i8;
                ex.tangent[2] = (t_ortho.z * 127.0).round().clamp(-127.0, 127.0) as i8;
            }
        }
    }
}

/// Apply subtle deterministic 1–2 mm organic left/right facial asymmetry consistently across head
/// primitives (real human faces are never 100% mirror-symmetric), smoothly fading to `0.0`
/// around eye sockets (preserving spherical eyeball alignment) and below the jaw/neck line.
fn apply_subtle_asymmetry(positions: &mut [Vec3], eye_left: [f32; 4], eye_right: [f32; 4], seed: u64) {
    let eye_mid_y = 0.5 * (eye_left[1] + eye_right[1]);
    let el = Vec3::new(eye_left[0], eye_left[1], eye_left[2]);
    let er = Vec3::new(eye_right[0], eye_right[1], eye_right[2]);
    let ax_cheek = (dna_unit(seed, 901) - 0.5) * 0.0020; // +/- 1.0 mm cheek/jaw width asymmetry
    let ay_brow = (dna_unit(seed, 902) - 0.5) * 0.0020;  // +/- 1.0 mm brow arch height asymmetry
    let ax_nose = (dna_unit(seed, 903) - 0.5) * 0.0014;  // +/- 0.7 mm subtle nasal bridge cant
    for p in positions.iter_mut() {
        let dy = p.y - eye_mid_y;
        if dy < -0.095 || dy > 0.11 {
            continue;
        }
        // Keep eye sockets & orbital margins locked to spherical eyeballs (zero sclera gap).
        let d_eye = p.distance(el).min(p.distance(er));
        let eye_safe = ((d_eye - 0.018) / 0.012).clamp(0.0, 1.0);
        let eye_safe = eye_safe * eye_safe * (3.0 - 2.0 * eye_safe);
        // Smooth jaw-to-neck fade so collar & neck skin stay 100% watertight.
        let lower_fade = ((dy + 0.095) / 0.025).clamp(0.0, 1.0);
        let mask = eye_safe * lower_fade;
        if mask <= 1e-4 {
            continue;
        }
        let side = (p.x / 0.04).clamp(-1.0, 1.0);
        let brow_w = (-((dy - 0.028) / 0.020).powi(2)).exp() * side.abs();
        p.y += ay_brow * side * brow_w * mask;
        let cheek_w = (-((dy + 0.045) / 0.030).powi(2)).exp();
        p.x += ax_cheek * cheek_w * mask;
        let nose_w = (-((dy + 0.015) / 0.020).powi(2)).exp() * (-(p.x / 0.022).powi(2)).exp();
        p.x += ax_nose * nose_w * mask;
    }
}

/// Append one primitive from a canonical/wardrobe/hair-card GLB into a `DnaCookedTier` accumulator.
#[allow(clippy::too_many_arguments)]
fn append_glb_primitive(
    g: &Glb,
    f: &Frame,
    jmap: &[Option<u8>],
    mesh_json: &serde_json::Value,
    prim: &serde_json::Value,
    role: u32,
    is_cornea: bool,
    is_wardrobe: bool,
    is_dna_hair_card_lod0: bool,
    dna_morph_name: &str,
    extract_expression_morphs: bool,
    apply_face_asym: Option<([f32; 4], [f32; 4], u64)>,
    hd_uv_rect: [f32; 4],    // [u0, v0, u_scale, v_scale]
    atlas_uv_rect: [f32; 4], // [u0, v0, u_scale, v_scale]
    out_verts: &mut Vec<AgentVertex>,
    out_indices: &mut Vec<u32>,
    out_extra: &mut Vec<HeroVertexExtra>,
    out_morphs: &mut Vec<Vec<HeroMorphDelta>>,
) -> Result<u32> {
    let attrs = prim
        .get("attributes")
        .ok_or_else(|| anyhow!("primitive lacks attributes"))?;
    let pos_acc = attrs
        .get("POSITION")
        .and_then(|x| x.as_u64())
        .ok_or_else(|| anyhow!("primitive lacks POSITION"))? as usize;
    let raw_pos = g.floats(pos_acc)?;
    let nv = raw_pos.len();
    if nv == 0 {
        return Ok(0);
    }
    let indices = read_indices_u32(g, prim, nv)?;
    let raw_nrm = attrs
        .get("NORMAL")
        .and_then(|x| x.as_u64())
        .map(|a| g.floats(a as usize))
        .transpose()?;
    let raw_tan = attrs
        .get("TANGENT")
        .and_then(|x| x.as_u64())
        .map(|a| g.floats(a as usize))
        .transpose()?;
    let raw_uv = attrs
        .get("TEXCOORD_0")
        .and_then(|x| x.as_u64())
        .map(|a| g.floats(a as usize))
        .transpose()?;
    let raw_col = attrs
        .get("COLOR_0")
        .and_then(|x| x.as_u64())
        .map(|a| g.floats(a as usize))
        .transpose()?;
    let raw_j = attrs
        .get("JOINTS_0")
        .and_then(|x| x.as_u64())
        .map(|a| g.uints(a as usize))
        .transpose()?;
    let raw_w = attrs
        .get("WEIGHTS_0")
        .and_then(|x| x.as_u64())
        .map(|a| g.floats(a as usize))
        .transpose()?;

    let dequant_lin = Mat3::from_mat4(f.dequant);
    let nrm_mat = dequant_lin.inverse().transpose();
    let mut positions: Vec<Vec3> = raw_pos
        .iter()
        .map(|p| f.face * f.dequant.transform_point3(Vec3::new(p[0], p[1], p[2])))
        .collect();

    // Apply DNA identity morph target (`DNA_ID_<id>`) when present on this primitive.
    let mut morphed = false;
    if let Some(ti) = find_morph_target_index(mesh_json, dna_morph_name) {
        if let Some(targets) = prim.get("targets").and_then(|t| t.as_array()) {
            if let Some(t_acc) = targets.get(ti).and_then(|t| t.get("POSITION")).and_then(|x| x.as_u64()) {
                let dp = g.floats(t_acc as usize)?;
                if dp.len() == nv {
                    for i in 0..nv {
                        let d = f.face * (dequant_lin * Vec3::new(dp[i][0], dp[i][1], dp[i][2]));
                        positions[i] += d;
                    }
                    morphed = true;
                }
            }
        }
    }
    if let Some((eye_l, eye_r, seed)) = apply_face_asym {
        apply_subtle_asymmetry(&mut positions, eye_l, eye_r, seed);
        morphed = true;
    }

    let normals: Vec<Vec3> = if morphed || raw_nrm.is_none() {
        recompute_welded_smooth_normals(&positions, &indices)
    } else {
        raw_nrm
            .as_ref()
            .unwrap()
            .iter()
            .map(|n| (f.face * (nrm_mat * Vec3::new(n[0], n[1], n[2]))).normalize_or(Vec3::Z))
            .collect()
    };

    let uvs: Vec<[f32; 2]> = match &raw_uv {
        Some(u) if u.len() == nv => u.iter().map(|v| [v[0], v[1]]).collect(),
        _ => vec![[0.5, 0.5]; nv],
    };

    let tangents: Vec<[i8; 4]> = match &raw_tan {
        Some(ts) if !morphed && ts.len() == nv => ts
            .iter()
            .map(|t| {
                let tv = (f.face * (dequant_lin * Vec3::new(t[0], t[1], t[2]))).normalize_or(Vec3::X);
                [
                    (tv.x * 127.0).round().clamp(-127.0, 127.0) as i8,
                    (tv.y * 127.0).round().clamp(-127.0, 127.0) as i8,
                    (tv.z * 127.0).round().clamp(-127.0, 127.0) as i8,
                    if t[3] < 0.0 { -127 } else { 127 },
                ]
            })
            .collect(),
        _ => compute_mikkt_tangents(&positions, &normals, &uvs, &indices),
    };

    let mut prim_morphs = vec![Vec::new(); nv];
    if extract_expression_morphs {
        extract_primitive_morphs(g, mesh_json, prim, f.face, dequant_lin, &positions, &indices, &mut prim_morphs)?;
    }

    let base_v = out_verts.len() as u32;
    let to_u8 = |x: f32| (x.clamp(0.0, 1.0) * 255.0).round() as u8;
    let default_col = if is_wardrobe {
        [0.06, 0.75, 0.90, 1.0]
    } else {
        [0.85, 0.50, 0.92, 1.0]
    };
    for i in 0..nv {
        let col = raw_col
            .as_ref()
            .and_then(|c| c.get(i).copied())
            .unwrap_or(default_col);
        let (joints, weights) = match (&raw_j, &raw_w) {
            (Some(js), Some(ws)) if js.len() == nv && ws.len() == nv => pack_skin_weights(js[i], ws[i], f, jmap),
            _ => ([5, 0, 0, 0], [255, 0, 0, 0]),
        };

        let hu = hd_uv_rect[0] + uvs[i][0].clamp(0.0, 1.0) * hd_uv_rect[2];
        let hv = hd_uv_rect[1] + uvs[i][1].clamp(0.0, 1.0) * hd_uv_rect[3];
        let au = atlas_uv_rect[0] + uvs[i][0].clamp(0.0, 1.0) * atlas_uv_rect[2];
        let av = atlas_uv_rect[1] + uvs[i][1].clamp(0.0, 1.0) * atlas_uv_rect[3];

        // Pack HeroVertexExtra::attrs per locked #207 / #208 GPU contract:
        // - M_ROLE_CLOTH (wardrobe): attrs[0]=stiffness(G), attrs[1]=cloth_sway_flex(R), attrs[2]=crease_ao(B)
        // - Eye prims (sclera/cornea): attrs[0]=255 (linear 2D iris signal #172), attrs[1]=ix(G), attrs[2]=iy(B)
        // - Hair card LOD0 fallback: attrs[0]=HERO_GROOM_DNA_CARD_LOD(7), attrs[1]=root_to_tip, attrs[2]=strand_id
        // - Canonical skin/lips/teeth: attrs[0]=thickness(R), attrs[1]=oiliness(G), attrs[2]=cavity_ao(B)
        let (a0, a1, a2, a3) = if is_wardrobe {
            (
                to_u8(col[1]),
                to_u8(col[0]),
                to_u8(col[2]),
                (role as u8 & 0x0f) | HERO_ATTR_HAS_HD_UV | HERO_ATTR_IS_HD_BODY,
            )
        } else if is_dna_hair_card_lod0 {
            let strand_id = (((uvs[i][0] * 64.0).floor() as u32).wrapping_mul(2654435761) >> 24) as u8;
            (
                HERO_GROOM_DNA_CARD_LOD,
                to_u8(uvs[i][1]),
                strand_id,
                (M_ROLE_HAIR as u8 & 0x0f) | HERO_ATTR_HAS_HD_UV | HERO_ATTR_MICRO_GROOM,
            )
        } else if role == M_ROLE_CORNEA_IRIS || role == M_ROLE_SCLERA {
            let mut flags = (role as u8 & 0x0f) | HERO_ATTR_HAS_HD_UV;
            if is_cornea {
                flags |= HERO_ATTR_IS_CORNEA;
            }
            (255u8, to_u8(col[1]), to_u8(col[2]), flags)
        } else if role == M_ROLE_HAIR {
            let strand_id = (((uvs[i][0] * 64.0).floor() as u32).wrapping_mul(2654435761) >> 24) as u8;
            (200u8, to_u8(uvs[i][1]), strand_id, (M_ROLE_HAIR as u8 & 0x0f) | HERO_ATTR_HAS_HD_UV)
        } else {
            (
                to_u8(col[0]),
                to_u8(col[1]),
                to_u8(col[2]),
                (role as u8 & 0x0f) | HERO_ATTR_HAS_HD_UV,
            )
        };

        out_verts.push(AgentVertex {
            pos: positions[i].to_array(),
            normal: crate::vehicles::pack_normal(normals[i]),
            uv: u16_uv(au, av),
            joints,
            weights,
            tag: tag_with_role(0, 0, role),
        });
        out_extra.push(HeroVertexExtra {
            tangent: tangents[i],
            attrs: [a0, a1, a2, a3],
            hd_uv: u16_uv(hu, hv),
            morph_vertex: u32::MAX,
        });
    }
    out_morphs.extend(prim_morphs);
    for &idx in &indices {
        out_indices.push(base_v + idx);
    }
    Ok((indices.len() / 3) as u32)
}

/// Pre-loaded skin buffers (shared across archetypes referencing the same skin set).
struct LoadedSkinMaps {
    res: u32,
    albedo_lin: Vec<[f32; 4]>,
    normal_lin: Vec<[f32; 4]>,
    aux_lin: Vec<[f32; 4]>,
    albedo_bc3: Vec<u8>,
    normal_bc5: Vec<u8>,
    aux_bc3: Vec<u8>,
    wrinkle_bc5: Vec<u8>,
}

/// Parallel chunked map over a slice using up to `max_workers` OS threads (preserving input order
/// while bounding peak working-set RAM during 2K/4K texture & archetype cooking).
fn par_try_map<T: Sync, U: Send, F: Fn(usize, &T) -> Result<U> + Sync>(
    items: &[T],
    max_workers: usize,
    f: F,
) -> Result<Vec<U>> {
    if items.is_empty() {
        return Ok(Vec::new());
    }
    let workers = max_workers.clamp(1, items.len());
    if workers == 1 {
        return items.iter().enumerate().map(|(i, x)| f(i, x)).collect();
    }
    let chunk_size = items.len().div_ceil(workers);
    let mut out = Vec::with_capacity(items.len());
    std::thread::scope(|s| -> Result<()> {
        let mut handles = Vec::with_capacity(workers);
        for (ci, chunk) in items.chunks(chunk_size).enumerate() {
            let base = ci * chunk_size;
            let f_ref = &f;
            handles.push(s.spawn(move || -> Result<Vec<U>> {
                let mut local = Vec::with_capacity(chunk.len());
                for (j, item) in chunk.iter().enumerate() {
                    local.push(f_ref(base + j, item)?);
                }
                Ok(local)
            }));
        }
        for h in handles {
            out.extend(h.join().expect("human_dna worker thread")?);
        }
        Ok(())
    })?;
    Ok(out)
}

/// Cook the full Unified Digital-Human DNA pack from `gen_root/manifest.json`.
/// Returns `(catalog, strand_grooms, deduplicated_hd_heads, cooked_archetypes)`.
pub(crate) fn cook_human_dna_pack(
    gen_root: &Path,
    hd_head_2k: bool,
    max_archetypes: usize,
) -> Result<(HumanDnaCatalog, Vec<HeroStrandGroom>, Vec<HdHeadLayer>, Vec<DnaCookedArchetype>)> {
    let (manifest, manifest_digest) = HumanDnaManifest::load(gen_root)?;
    let n_workers = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4).min(8);

    // 1. Load canonical LOD0..3 GLBs and validate the Bip01 skeleton.
    let mut lod_glbs: Vec<Glb> = Vec::with_capacity(LODS);
    for lod_idx in 0..LODS {
        let rel = manifest
            .canonical
            .lods
            .get(lod_idx)
            .or_else(|| manifest.canonical.lods.last())
            .ok_or_else(|| anyhow!("manifest lacks canonical LOD {lod_idx}"))?;
        let bytes = manifest.read_verified(gen_root, rel)?;
        lod_glbs.push(Glb::parse(&bytes).with_context(|| format!("parsing {rel}"))?);
    }
    let lod_frames: Vec<Frame> = lod_glbs
        .iter()
        .enumerate()
        .map(|(k, g)| frame_of(g, None).with_context(|| format!("canonical LOD {k} Bip01 frame")))
        .collect::<Result<_>>()?;
    let lod_jmaps: Vec<Vec<Option<u8>>> = lod_frames.iter().map(joint_map).collect();
    let base_skeleton = skeleton_of(&lod_frames[0]).context("canonical LOD0 Bip01 skeleton")?;

    // 2. Parse all `.eohair` strand grooms in parallel.
    let strand_grooms: Vec<HeroStrandGroom> = par_try_map(&manifest.grooms, n_workers, |_, gm| {
        let bytes = manifest.read_verified(gen_root, &gm.eohair)?;
        let mut parsed = parse_eohair(&bytes, gm.id.clone())?;
        if gm.default_color_lin[0] + gm.default_color_lin[1] + gm.default_color_lin[2] > 1e-4 {
            parsed.default_color_lin = gm.default_color_lin;
        }
        Ok(parsed)
    })?;
    let groom_idx_by_id: HashMap<&str, u32> = strand_grooms
        .iter()
        .enumerate()
        .map(|(i, g)| (g.id.as_str(), i as u32))
        .collect();

    // 3. Load & BC-compress all unique photographic skin sets in parallel (once per skin!).
    // Use 2048px on `high` (crisp non-repeating DSLR pores) and promote to 4096px
    // when `hd_head_2k` (`hyper`) is on and the manifest provides 4K skins.
    let max_skin_res = manifest.skins.iter().map(|s| s.res).max().unwrap_or(2048);
    let skin_res: u32 = if hd_head_2k && max_skin_res >= 4096 { 4096 } else { 2048.min(max_skin_res.max(512)) };
    let skin_res = skin_res.next_power_of_two().clamp(512, 4096);
    let skin_bc_levels = skin_res.trailing_zeros().saturating_sub(1).max(1);
    let body_res: u32 = skin_res.min(2048);

    let loaded_skins: Vec<LoadedSkinMaps> = par_try_map(&manifest.skins, n_workers.min(6), |_, sk| {
        let albedo_lin = load_png_linear(gen_root, &manifest, &sk.albedo, skin_res, true)?;
        let normal_lin = load_png_linear(gen_root, &manifest, &sk.normal, skin_res, false)?;
        let aux_lin = load_png_linear(gen_root, &manifest, &sk.roughness_cavity_sss, skin_res, false)?;
        let wrinkle_lin = load_png_linear(gen_root, &manifest, &sk.wrinkle_normal, skin_res, false)?;
        let albedo_bc3 = compress_hd_chain(albedo_lin.clone(), skin_res, texpresso::Format::Bc3, true, false, false);
        let normal_bc5 = compress_hd_chain(normal_lin.clone(), skin_res, texpresso::Format::Bc5, false, false, true);
        let aux_bc3 = compress_hd_chain(aux_lin.clone(), skin_res, texpresso::Format::Bc3, false, false, false);
        let wrinkle_bc5 = compress_hd_chain(wrinkle_lin, skin_res, texpresso::Format::Bc5, false, false, true);
        Ok(LoadedSkinMaps {
            res: skin_res,
            albedo_lin,
            normal_lin,
            aux_lin,
            albedo_bc3,
            normal_bc5,
            aux_bc3,
            wrinkle_bc5,
        })
    })?;
    let skin_idx_by_id: HashMap<&str, usize> = manifest
        .skins
        .iter()
        .enumerate()
        .map(|(i, s)| (s.id.as_str(), i))
        .collect();

    // 4. Load modular wardrobe piece GLBs & far-LOD hair-card GLBs in parallel (once per asset).
    let piece_tex_res = (body_res / 2).max(256);
    let base_face = lod_frames[0].face;
    let piece_loaded = par_try_map(&manifest.wardrobe.pieces, n_workers, |_, p| {
        let bytes = manifest.read_verified(gen_root, &p.glb)?;
        let g = Glb::parse(&bytes).with_context(|| format!("parsing garment {}", p.glb))?;
        let f = frame_of(&g, Some(base_face)).with_context(|| format!("garment {} Bip01 frame", p.glb))?;
        let jm = joint_map(&f);
        let (alb, nrm) = extract_glb_pbr_maps(&g, piece_tex_res, p.default_dye_rgb, Some(0.0));
        Ok((p.id.clone(), (p.clone(), g, f, jm, alb, nrm)))
    })?;
    let piece_glbs: HashMap<String, (ManifestGarmentPiece, Glb, Frame, Vec<Option<u8>>, Vec<[f32; 4]>, Vec<[f32; 4]>)> =
        piece_loaded.into_iter().collect();
    let outfit_idx_by_id: HashMap<&str, usize> = manifest
        .wardrobe
        .outfits
        .iter()
        .enumerate()
        .map(|(i, o)| (o.id.as_str(), i))
        .collect();

    let hair_card_res = body_res.min(1024);
    let card_loaded = par_try_map(&manifest.grooms, n_workers, |_, gm| {
        if let Some(ref rel) = gm.cards_glb {
            if !rel.is_empty() && gen_root.join(rel).is_file() {
                let bytes = manifest.read_verified(gen_root, rel)?;
                let g = Glb::parse(&bytes).with_context(|| format!("parsing hair cards {rel}"))?;
                let f = frame_of(&g, Some(base_face)).with_context(|| format!("hair cards {rel} frame"))?;
                let jm = joint_map(&f);
                let (alb, _) = extract_glb_pbr_maps(&g, hair_card_res, gm.default_color_lin, None);
                let aux = alb.iter().map(|p| [p[3], 0.5, 0.85, 0.5]).collect::<Vec<_>>();
                let alb_bc3 = compress_hd_chain(alb.clone(), hair_card_res, texpresso::Format::Bc3, true, true, false);
                let aux_bc3 = compress_hd_chain(aux, hair_card_res, texpresso::Format::Bc3, false, false, false);
                return Ok(Some((gm.id.clone(), (g, f, jm, alb, alb_bc3, aux_bc3))));
            }
        }
        Ok(None)
    })?;
    let card_glbs: HashMap<String, (Glb, Frame, Vec<Option<u8>>, Vec<[f32; 4]>, Vec<u8>, Vec<u8>)> =
        card_loaded.into_iter().flatten().collect();

    // Compute sex-compatibility hints for outfits and grooms (honoring explicit manifest `sex_hint`,
    // then upper-piece `sex_hint`, then ID keywords, then referencing identity defaults).
    let identity_is_male: Vec<bool> = manifest
        .canonical
        .identities
        .iter()
        .map(|ident| !ident.sex.eq_ignore_ascii_case("female"))
        .collect();
    let outfit_sex_hints: Vec<u8> = manifest
        .wardrobe
        .outfits
        .iter()
        .map(|o| {
            let mut h = sex_hint_from_str(o.sex_hint.as_deref(), &o.id);
            if h == SEX_UNISEX {
                if let Some((up, _, _, _, _, _)) = piece_glbs.get(&o.upper) {
                    h = sex_hint_from_str(up.sex_hint.as_deref(), &up.id);
                }
            }
            if h == SEX_UNISEX {
                let mut seen_f = false;
                let mut seen_m = false;
                for (id_i, ident) in manifest.canonical.identities.iter().enumerate() {
                    if ident.default_outfit == o.id {
                        if identity_is_male[id_i] { seen_m = true; } else { seen_f = true; }
                    }
                }
                if seen_f && !seen_m { h = SEX_FEMALE; }
                else if seen_m && !seen_f { h = SEX_MALE; }
            }
            h
        })
        .collect();
    let groom_sex_hints: Vec<u8> = manifest
        .grooms
        .iter()
        .map(|gm| {
            let mut h = sex_hint_from_str(gm.sex_hint.as_deref(), &gm.id);
            if h == SEX_UNISEX {
                let k = groom_kind_from_str(&gm.kind);
                if k == EOHAIR_KIND_STUBBLE || k == EOHAIR_KIND_BEARD {
                    h = SEX_MALE;
                } else if k == EOHAIR_KIND_SCALP {
                    let mut seen_f = false;
                    let mut seen_m = false;
                    for (id_i, ident) in manifest.canonical.identities.iter().enumerate() {
                        if ident.default_groom == gm.id {
                            if identity_is_male[id_i] { seen_m = true; } else { seen_f = true; }
                        }
                    }
                    if seen_f && !seen_m { h = SEX_FEMALE; }
                    else if seen_m && !seen_f { h = SEX_MALE; }
                }
            }
            h
        })
        .collect();

    // 5. Build sex-aware archetype combinations:
    //    (a) Every curated identity `0..identities.len()` with its exact default outfit & skin
    //        (preserving Phase 1 indices `0..5` bit-for-bit!).
    //    (b) Every remaining outfit in `manifest.wardrobe.outfits` paired round-robin with a
    //        sex-compatible identity (covering all 25+ Phase 2 outfits!).
    //    (c) Any skin in `manifest.skins` not yet referenced by `plan` paired with a sex-compatible identity.
    let mut plan: Vec<(usize, usize, usize)> = Vec::new();
    let mut covered_outfits = vec![false; manifest.wardrobe.outfits.len()];
    let mut covered_skins = vec![false; manifest.skins.len()];
    for (id_i, ident) in manifest.canonical.identities.iter().enumerate() {
        let sk_i = skin_idx_by_id.get(ident.default_skin.as_str()).copied().unwrap_or(0);
        let out_i = outfit_idx_by_id.get(ident.default_outfit.as_str()).copied().unwrap_or(0);
        plan.push((id_i, out_i, sk_i));
        if let Some(c) = covered_outfits.get_mut(out_i) { *c = true; }
        if let Some(c) = covered_skins.get_mut(sk_i) { *c = true; }
    }
    let female_ids: Vec<usize> = identity_is_male.iter().enumerate().filter(|&(_, &m)| !m).map(|(i, _)| i).collect();
    let male_ids: Vec<usize> = identity_is_male.iter().enumerate().filter(|&(_, &m)| m).map(|(i, _)| i).collect();
    let all_ids: Vec<usize> = (0..manifest.canonical.identities.len()).collect();
    let mut rr_f = 0usize;
    let mut rr_m = 0usize;
    let mut rr_u = 0usize;
    for out_i in 0..manifest.wardrobe.outfits.len() {
        if plan.len() >= max_archetypes {
            break;
        }
        if covered_outfits[out_i] {
            continue;
        }
        let hint = outfit_sex_hints[out_i];
        let id_i = match hint {
            SEX_FEMALE if !female_ids.is_empty() => {
                let pick = female_ids[rr_f % female_ids.len()];
                rr_f += 1;
                pick
            }
            SEX_MALE if !male_ids.is_empty() => {
                let pick = male_ids[rr_m % male_ids.len()];
                rr_m += 1;
                pick
            }
            _ => {
                let pick = all_ids[rr_u % all_ids.len()];
                rr_u += 1;
                pick
            }
        };
        let sk_i = skin_idx_by_id
            .get(manifest.canonical.identities[id_i].default_skin.as_str())
            .copied()
            .unwrap_or(0);
        if !plan.iter().any(|&(a, b, _)| a == id_i && b == out_i) {
            plan.push((id_i, out_i, sk_i));
            covered_outfits[out_i] = true;
            if let Some(c) = covered_skins.get_mut(sk_i) { *c = true; }
        }
    }
    for sk_i in 0..manifest.skins.len() {
        if plan.len() >= max_archetypes {
            break;
        }
        if covered_skins[sk_i] {
            continue;
        }
        let sk_male = !manifest.skins[sk_i].sex_hint.eq_ignore_ascii_case("female");
        let pool = if sk_male && !male_ids.is_empty() {
            &male_ids
        } else if !sk_male && !female_ids.is_empty() {
            &female_ids
        } else {
            &all_ids
        };
        let id_i = pool[sk_i % pool.len()];
        let out_i = outfit_idx_by_id
            .get(manifest.canonical.identities[id_i].default_outfit.as_str())
            .copied()
            .unwrap_or(0);
        plan.push((id_i, out_i, sk_i));
        covered_skins[sk_i] = true;
    }
    plan.truncate(max_archetypes.max(1));

    // Pre-build combined 2K wardrobe atlas (2x2 quadrants: upper, lower, footwear) once per unique outfit in parallel.
    let outfit_atlases: Vec<(Vec<[f32; 4]>, Vec<[f32; 4]>, Vec<u8>, Vec<u8>, u8, [f32; 3])> =
        par_try_map(&manifest.wardrobe.outfits, n_workers, |_, outfit| {
            let mut alb_grid = solid_pixels(body_res, [0.35, 0.35, 0.38, 0.0]);
            let mut nrm_grid = solid_pixels(body_res, [0.5, 0.5, 1.0, 1.0]);
            let mut cloth_kind = 0u8;
            let mut default_dye = [0.45f32, 0.45, 0.45];
            for (slot_id, qx, qy) in [(&outfit.upper, 0, 0), (&outfit.lower, 1, 0), (&outfit.footwear, 0, 1)] {
                if let Some((p, _, _, _, palb, pnrm)) = piece_glbs.get(slot_id) {
                    if qx == 0 && qy == 0 {
                        cloth_kind = p.cloth_kind;
                        default_dye = p.default_dye_rgb;
                    }
                    blit_quadrant(&mut alb_grid, body_res as usize, qx, qy, palb, piece_tex_res as usize);
                    blit_quadrant(&mut nrm_grid, body_res as usize, qx, qy, pnrm, piece_tex_res as usize);
                }
            }
            let body_albedo_bc3 = compress_hd_chain(alb_grid.clone(), body_res, texpresso::Format::Bc3, true, false, false);
            let body_normal_bc5 = compress_hd_chain(nrm_grid.clone(), body_res, texpresso::Format::Bc5, false, false, true);
            Ok((alb_grid, nrm_grid, body_albedo_bc3, body_normal_bc5, cloth_kind, default_dye))
        })?;

    // 6. Cook all archetypes across LOD0..3 in parallel (preserving exact `plan` index order!).
    // Prim 3 (`dna_sclera`) is the opaque inner eyeball carrying exact linear 2D `(ix, iy)` iris
    // coords in `COLOR_0.gb` — tag as opaque `M_ROLE_CORNEA_IRIS` (`is_cornea = false`) so
    // `people_hero_eye.wgsl` draws sclera + radial 512px caustic iris + dilated velvet pupil,
    // while Prim 4 (`dna_cornea_iris`) stays outer wet transparent Fresnel cornea (`is_cornea = true`).
    let prim_roles: [(u32, bool); 6] = [
        (M_ROLE_FACE_SKIN, false),
        (M_ROLE_LIPS, false),
        (M_ROLE_BODY_SKIN, false),
        (M_ROLE_CORNEA_IRIS, false),
        (M_ROLE_CORNEA_IRIS, true),
        (M_ROLE_TEETH, false),
    ];
    let (sk_eye_l, sk_eye_r, sk_hc) = head_eye_metrics(&base_skeleton);

    let cooked_archetypes: Vec<DnaCookedArchetype> = par_try_map(&plan, n_workers, |arch_i, &(id_i, out_i, sk_i)| {
        let ident = &manifest.canonical.identities[id_i];
        let sk_meta = &manifest.skins[sk_i];
        let sk_maps = &loaded_skins[sk_i];
        let outfit = manifest.wardrobe.outfits.get(out_i);
        let is_male = !ident.sex.eq_ignore_ascii_case("female");
        let default_grooms = [
            groom_idx_by_id.get(ident.default_groom.as_str()).copied().unwrap_or(u32::MAX),
            ident.default_eyebrow.as_deref().and_then(|s| groom_idx_by_id.get(s).copied()).unwrap_or(u32::MAX),
            ident.default_eyelash.as_deref().and_then(|s| groom_idx_by_id.get(s).copied()).unwrap_or(u32::MAX),
            ident.default_beard.as_deref().and_then(|s| groom_idx_by_id.get(s).copied()).unwrap_or(u32::MAX),
        ];
        let hair_rgb = default_grooms[0]
            .ne(&u32::MAX)
            .then(|| strand_grooms.get(default_grooms[0] as usize).map(|g| g.default_color_lin))
            .flatten()
            .unwrap_or([0.032, 0.022, 0.016]);
        let eye_left = if ident.eye_left[3] > 0.004 { ident.eye_left } else { sk_eye_l };
        let eye_right = if ident.eye_right[3] > 0.004 { ident.eye_right } else { sk_eye_r };
        let head_center = if ident.head_center[3] > 0.05 { ident.head_center } else { sk_hc };
        let asym_seed = splitmix64((id_i as u64).wrapping_add(0x444e_4131));

        let mut tiers_vec: Vec<DnaCookedTier> = Vec::with_capacity(LODS);
        for lod_k in 0..LODS {
            let g = &lod_glbs[lod_k];
            let f = &lod_frames[lod_k];
            let jm = &lod_jmaps[lod_k];
            let mesh_json = g.meshes().first().ok_or_else(|| anyhow!("canonical LOD {lod_k} has no mesh"))?;
            let prims = mesh_json
                .get("primitives")
                .and_then(|p| p.as_array())
                .ok_or_else(|| anyhow!("canonical LOD {lod_k} has no primitives"))?;

            let mut verts = Vec::new();
            let mut indices = Vec::new();
            let mut extra = Vec::new();
            let mut morph_lists = Vec::new();
            let mut face_tri_count = 0u32;
            let mut skin_vert_end = 0usize;
            let mut skin_idx_end = 0usize;

            // Canonical primitives 0..6 in STRICT order so prim 0 (`dna_face_skin`) starts at
            // `index = 0` and `local_vertex = 0` for 1:1 `.eohair` strand root attachment!
            for (pi, prim) in prims.iter().enumerate() {
                let (role, is_cornea) = prim_roles.get(pi).copied().unwrap_or((M_ROLE_BODY_SKIN, false));
                let apply_asym = matches!(pi, 0 | 1 | 2 | 5).then_some((eye_left, eye_right, asym_seed));
                let tris = append_glb_primitive(
                    g,
                    f,
                    jm,
                    mesh_json,
                    prim,
                    role,
                    is_cornea,
                    false,
                    false,
                    &ident.morph_name,
                    lod_k == 0 && (pi == 0 || pi == 1 || pi == 5),
                    apply_asym,
                    [0.0, 0.0, 1.0, 1.0],
                    [0.0, 0.0, 0.5, 1.0],
                    &mut verts,
                    &mut indices,
                    &mut extra,
                    &mut morph_lists,
                )?;
                if pi == 0 {
                    face_tri_count = tris;
                }
                if pi <= 2 {
                    skin_vert_end = verts.len();
                    skin_idx_end = indices.len();
                }
            }
            // Weld smooth normals across `dna_face_skin` + `dna_lips` + `dna_body_skin` so
            // UV seams, lip margins, and neck joins have 100% continuous lighting normals.
            weld_skin_boundary_normals(&mut verts, &indices, &mut extra, skin_vert_end, skin_idx_end);

            // Modular thickened wardrobe pieces (`upper`, `lower`, `footwear`), deformed with the
            // EXACT same `DNA_ID_<id>` identity morph target so collars/lapels/trousers never clip!
            // Inset each 2x2 quadrant by 1 texel so bilinear/aniso filtering never bleeds across pieces.
            if let Some(o) = outfit {
                let e_hd = 1.0 / (body_res.max(64) as f32);
                let e_at = 1.0 / (ATLAS_RES as f32);
                let q_hd = |u0: f32, v0: f32| [u0 + e_hd, v0 + e_hd, 0.5 - 2.0 * e_hd, 0.5 - 2.0 * e_hd];
                let q_at = |u0: f32, v0: f32| [u0 + e_at, v0 + e_at, 0.25 - 2.0 * e_at, 0.25 - 2.0 * e_at];
                for (piece_id, hd_rect, atlas_rect) in [
                    (&o.upper, q_hd(0.0, 0.0), q_at(0.5, 0.0)),
                    (&o.lower, q_hd(0.5, 0.0), q_at(0.75, 0.0)),
                    (&o.footwear, q_hd(0.0, 0.5), q_at(0.5, 0.25)),
                ] {
                    if let Some((_, pg, pf, pjm, _, _)) = piece_glbs.get(piece_id) {
                        for pmesh in pg.meshes() {
                            for pprim in pmesh.get("primitives").and_then(|p| p.as_array()).into_iter().flatten() {
                                let _ = append_glb_primitive(
                                    pg,
                                    pf,
                                    pjm,
                                    pmesh,
                                    pprim,
                                    M_ROLE_CLOTH,
                                    false,
                                    true,
                                    false,
                                    &ident.morph_name,
                                    false,
                                    None,
                                    hd_rect,
                                    atlas_rect,
                                    &mut verts,
                                    &mut indices,
                                    &mut extra,
                                    &mut morph_lists,
                                )?;
                            }
                        }
                    }
                }
            }

            // Baked hair-card proxy (`cards_glb`): on LOD0 tagged `HERO_GROOM_DNA_CARD_LOD (7)` so
            // `--strand-hair` hides cards `< 15.5 m` and `--no-strand-hair` renders them cleanly;
            // on LOD1..3 drawn as normal far-LOD hair cards!
            if let Some((cg, cf, cjm, _, _, _)) = card_glbs.get(&ident.default_groom) {
                for cmesh in cg.meshes() {
                    for cprim in cmesh.get("primitives").and_then(|p| p.as_array()).into_iter().flatten() {
                        let _ = append_glb_primitive(
                            cg,
                            cf,
                            cjm,
                            cmesh,
                            cprim,
                            M_ROLE_HAIR,
                            false,
                            false,
                            lod_k == 0,
                            &ident.morph_name,
                            false,
                            None,
                            [0.0, 0.0, 1.0, 1.0],
                            [0.5, 0.5, 0.5, 0.5],
                            &mut verts,
                            &mut indices,
                            &mut extra,
                            &mut morph_lists,
                        )?;
                    }
                }
            }

            // Finalize sparse expression morphs on LOD0.
            let cooked_morphs = if lod_k == 0 {
                let cm = finalize_morphs(morph_lists);
                for (vi, &hdr) in cm.vertex_header.iter().enumerate() {
                    if vi < extra.len() {
                        extra[vi].morph_vertex = hdr;
                    }
                }
                (!cm.deltas.is_empty()).then_some(cm)
            } else {
                None
            };

            let (mut mn, mut mx) = ([f32::MAX; 3], [f32::MIN; 3]);
            for v in &verts {
                for a in 0..3 {
                    mn[a] = mn[a].min(v.pos[a]);
                    mx[a] = mx[a].max(v.pos[a]);
                }
            }
            tiers_vec.push(DnaCookedTier {
                tier: CookedTier { vertices: verts, indices, min: mn, max: mx },
                hero_extra: if lod_k == 0 { extra } else { Vec::new() },
                morphs: cooked_morphs,
                face_tri_count,
            });
        }

        let (body_alb_lin, body_nrm_lin, cloth_kind) =
            if let Some((ba, bn, _, _, ck, _)) = outfit_atlases.get(out_i) {
                (ba.as_slice(), bn.as_slice(), *ck)
            } else {
                (&[][..], &[][..], 0u8)
            };
        let hair_alb_lin = if let Some((_, _, _, hal, _, _)) = card_glbs.get(&ident.default_groom) {
            hal.as_slice()
        } else {
            &[][..]
        };

        let fallback_body_alb;
        let fallback_body_nrm;
        let (ba_ref, bn_ref, b_res) = if body_alb_lin.is_empty() {
            fallback_body_alb = solid_pixels(16, [0.35, 0.35, 0.38, 0.0]);
            fallback_body_nrm = solid_pixels(16, [0.5, 0.5, 1.0, 1.0]);
            (fallback_body_alb.as_slice(), fallback_body_nrm.as_slice(), 16usize)
        } else {
            (body_alb_lin, body_nrm_lin, body_res as usize)
        };
        let fallback_hair_alb;
        let (ha_ref, h_res) = if hair_alb_lin.is_empty() {
            fallback_hair_alb = solid_pixels(16, [hair_rgb[0], hair_rgb[1], hair_rgb[2], 1.0]);
            (fallback_hair_alb.as_slice(), 16usize)
        } else {
            (hair_alb_lin, hair_card_res as usize)
        };

        let atlas = build_mid_far_atlas(
            &sk_maps.albedo_lin,
            &sk_maps.normal_lin,
            &sk_maps.aux_lin,
            sk_maps.res as usize,
            ba_ref,
            bn_ref,
            b_res,
            ha_ref,
            h_res,
        );

        let height = if ident.height_m > 1.0 {
            ident.height_m
        } else {
            (tiers_vec[0].tier.max[1] - tiers_vec[0].tier.min[1]).clamp(1.45, 2.05)
        };

        let tiers_arr: [DnaCookedTier; LODS] = tiers_vec
            .try_into()
            .map_err(|_| anyhow!("expected {LODS} LOD tiers"))?;

        Ok(DnaCookedArchetype {
            identity_idx: id_i,
            outfit_idx: out_i,
            skin_idx: sk_i,
            id: if arch_i < manifest.canonical.identities.len() {
                format!("dna:{}", ident.id)
            } else {
                format!("dna:{}:o{out_i}", ident.id)
            },
            is_male,
            height,
            skeleton: base_skeleton.clone(),
            atlas,
            tiers: tiers_arr,
            cloth_kind,
            age_wrinkle: sk_meta.age_tier,
            has_stubble: default_grooms[3] != u32::MAX,
            has_freckles: sk_meta.has_freckles,
            hair_rgb,
            skin_melanin: sk_meta.melanin,
            iris_color_idx: ident.default_iris_idx.unwrap_or(sk_meta.default_iris_idx),
            eye_left,
            eye_right,
            head_center,
            default_grooms,
        })
    })?;

    // 7. Build runtime `HumanDnaCatalog` and deduplicated `HdHeadLayer` array (`N = max(skins, outfits)`):
    //    - Layers `0..skins.len()` store the unique 2K/4K skin maps & <=1K hair-card fallback maps.
    //    - Layers `0..outfits.len()` store the unique 2K modular wardrobe maps.
    //    - Layers beyond `skins.len()` leave skin maps empty -> ZERO duplicate 4K skin bytes on disk/GPU!
    let identities = manifest
        .canonical
        .identities
        .iter()
        .map(|ident| DnaIdentityRecord {
            id: ident.id.clone(),
            is_male: !ident.sex.eq_ignore_ascii_case("female"),
            age: ident.age,
            height_m: if ident.height_m > 1.0 { ident.height_m } else { 1.72 },
            default_skin_idx: skin_idx_by_id.get(ident.default_skin.as_str()).copied().unwrap_or(0),
            default_outfit_idx: outfit_idx_by_id.get(ident.default_outfit.as_str()).copied().unwrap_or(0),
            default_grooms: [
                groom_idx_by_id.get(ident.default_groom.as_str()).copied().unwrap_or(u32::MAX),
                ident.default_eyebrow.as_deref().and_then(|s| groom_idx_by_id.get(s).copied()).unwrap_or(u32::MAX),
                ident.default_eyelash.as_deref().and_then(|s| groom_idx_by_id.get(s).copied()).unwrap_or(u32::MAX),
                ident.default_beard.as_deref().and_then(|s| groom_idx_by_id.get(s).copied()).unwrap_or(u32::MAX),
            ],
            default_iris_idx: ident.default_iris_idx,
            eye_left: if ident.eye_left[3] > 0.004 { ident.eye_left } else { sk_eye_l },
            eye_right: if ident.eye_right[3] > 0.004 { ident.eye_right } else { sk_eye_r },
            head_center: if ident.head_center[3] > 0.05 { ident.head_center } else { sk_hc },
        })
        .collect();
    let skins = manifest
        .skins
        .iter()
        .map(|sk| DnaSkinRecord {
            id: sk.id.clone(),
            res: skin_res,
            melanin: sk.melanin,
            age_tier: sk.age_tier,
            is_male: !sk.sex_hint.eq_ignore_ascii_case("female"),
            has_freckles: sk.has_freckles,
            default_iris_idx: sk.default_iris_idx,
        })
        .collect();
    let outfits = manifest
        .wardrobe
        .outfits
        .iter()
        .enumerate()
        .map(|(oi, o)| DnaOutfitRecord {
            id: o.id.clone(),
            cloth_kind: outfit_atlases.get(oi).map_or(0, |x| x.4),
            default_dye_rgb: outfit_atlases.get(oi).map_or([0.45; 3], |x| x.5),
            upper_id: o.upper.clone(),
            lower_id: o.lower.clone(),
            footwear_id: o.footwear.clone(),
            sex_hint: outfit_sex_hints.get(oi).copied().unwrap_or(SEX_UNISEX),
        })
        .collect();
    let grooms = strand_grooms
        .iter()
        .enumerate()
        .map(|(i, g)| DnaGroomRecord {
            id: g.id.clone(),
            kind: g.kind,
            strand_groom_idx: i as u32,
            default_color_lin: g.default_color_lin,
            strand_count: g.strand_count,
            verts_per_strand: g.verts_per_strand,
            sex_hint: groom_sex_hints.get(i).copied().unwrap_or(SEX_UNISEX),
        })
        .collect();

    let fallback_card = card_glbs.values().next().map(|v| (v.4.clone(), v.5.clone()));
    let skin_hair_cards: Vec<(Vec<u8>, Vec<u8>)> = (0..loaded_skins.len())
        .map(|sk_i| {
            let groom_id = manifest
                .canonical
                .identities
                .iter()
                .find(|ident| skin_idx_by_id.get(ident.default_skin.as_str()).copied() == Some(sk_i))
                .map(|ident| ident.default_groom.as_str());
            groom_id
                .and_then(|gid| card_glbs.get(gid))
                .map(|v| (v.4.clone(), v.5.clone()))
                .or_else(|| fallback_card.clone())
                .unwrap_or_default()
        })
        .collect();

    let n_hd = loaded_skins.len().max(outfit_atlases.len()).max(1);
    let mut skins_iter = loaded_skins.into_iter();
    let mut cards_iter = skin_hair_cards.into_iter();
    let mut outfits_iter = outfit_atlases.into_iter();
    let mut hd_heads = Vec::with_capacity(n_hd);
    for _ in 0..n_hd {
        let (head_albedo_bc3, head_normal_bc5, skin_aux_bc3, wrinkle_normal_bc5) =
            if let Some(sk) = skins_iter.next() {
                (sk.albedo_bc3, sk.normal_bc5, sk.aux_bc3, sk.wrinkle_bc5)
            } else {
                (Vec::new(), Vec::new(), Vec::new(), Vec::new())
            };
        let (hair_albedo_bc3, hair_aux_bc3) = cards_iter.next().unwrap_or_default();
        let (body_albedo_bc3, body_normal_bc5) = if let Some((_, _, bbc, nbc, _, _)) = outfits_iter.next() {
            (bbc, nbc)
        } else {
            (Vec::new(), Vec::new())
        };
        hd_heads.push(HdHeadLayer {
            res: skin_res,
            bc_levels: skin_bc_levels,
            head_albedo_bc3,
            head_normal_bc5,
            hair_albedo_bc3,
            hair_aux_bc3,
            body_albedo_bc3,
            body_normal_bc5,
            skin_aux_bc3,
            wrinkle_normal_bc5,
            body_res,
        });
    }

    let catalog = HumanDnaCatalog {
        phase: manifest.phase.max(1),
        manifest_digest,
        identities,
        skins,
        outfits,
        grooms,
        archetypes: Vec::with_capacity(cooked_archetypes.len()),
    };

    Ok((catalog, strand_grooms, hd_heads, cooked_archetypes))
}

/// Load and validate only the canonical LOD0 `Bip01` skeleton from `gen_root/manifest.json`.
pub fn load_canonical_skeleton(gen_root: &Path) -> Result<BipSkeleton> {
    let (manifest, _) = HumanDnaManifest::load(gen_root)?;
    let lod0_rel = manifest
        .canonical
        .lods
        .first()
        .ok_or_else(|| anyhow!("manifest lacks canonical LOD0"))?;
    let bytes = manifest.read_verified(gen_root, lod0_rel)?;
    let g = Glb::parse(&bytes).with_context(|| format!("parsing {lod0_rel}"))?;
    let f = frame_of(&g, None).with_context(|| format!("canonical LOD0 Bip01 frame"))?;
    skeleton_of(&f)
}

/// Numerical compatibility audit comparing a canonical `BipSkeleton` against a Rocketbox `BipSkeleton`
/// (foot ground datum, hip height, pelvis seat clearance, and hand socket frames).
#[derive(Clone, Copy, Debug)]
pub struct SkeletonCompatReport {
    pub joint_count: usize,
    pub present_joints: usize,
    pub foot_y_delta_m: f32,
    pub hip_y_delta_m: f32,
    pub hand_span_delta_m: f32,
    pub compatible: bool,
}

pub fn audit_skeleton_compatibility(dna: &BipSkeleton, rocketbox: &BipSkeleton) -> SkeletonCompatReport {
    let present = dna.present.iter().filter(|&&b| b).count();
    let dna_foot_y = dna.pos[49].y.min(dna.pos[53].y);
    let rb_foot_y = rocketbox.pos[49].y.min(rocketbox.pos[53].y);
    let foot_y_delta_m = (dna_foot_y - rb_foot_y).abs();
    let hip_y_delta_m = (dna.pos[0].y - rocketbox.pos[0].y).abs();
    let dna_hand_span = (dna.pos[12] - dna.pos[31]).length();
    let rb_hand_span = (rocketbox.pos[12] - rocketbox.pos[31]).length();
    let hand_span_delta_m = (dna_hand_span - rb_hand_span).abs();
    let compatible = dna.pos.len() == JOINTS.len()
        && present >= 20
        && foot_y_delta_m < 0.08
        && hip_y_delta_m < 0.20
        && dna.pos[47].x > dna.pos[51].x;
    SkeletonCompatReport {
        joint_count: dna.pos.len(),
        present_joints: present,
        foot_y_delta_m,
        hip_y_delta_m,
        hand_span_delta_m,
        compatible,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn synthetic_catalog() -> HumanDnaCatalog {
        HumanDnaCatalog {
            phase: 1,
            manifest_digest: "test-digest".into(),
            identities: vec![
                DnaIdentityRecord {
                    id: "sf_f_young_east_asian".into(),
                    is_male: false,
                    age: 24,
                    height_m: 1.65,
                    default_skin_idx: 0,
                    default_outfit_idx: 0,
                    default_grooms: [0, 2, 3, u32::MAX],
                    default_iris_idx: Some(0),
                    eye_left: [0.031, 1.56, 0.082, 0.0125],
                    eye_right: [-0.031, 1.56, 0.082, 0.0125],
                    head_center: [0.0, 1.54, 0.015, 0.22],
                },
                DnaIdentityRecord {
                    id: "sf_m_mature_black".into(),
                    is_male: true,
                    age: 48,
                    height_m: 1.81,
                    default_skin_idx: 1,
                    default_outfit_idx: 1,
                    default_grooms: [1, 2, 3, 4],
                    default_iris_idx: Some(4),
                    eye_left: [0.033, 1.68, 0.086, 0.0125],
                    eye_right: [-0.033, 1.68, 0.086, 0.0125],
                    head_center: [0.0, 1.66, 0.015, 0.23],
                },
            ],
            skins: vec![
                DnaSkinRecord { id: "skin_fair".into(), res: 2048, melanin: 55, age_tier: 0, is_male: false, has_freckles: true, default_iris_idx: 0 },
                DnaSkinRecord { id: "skin_deep".into(), res: 2048, melanin: 196, age_tier: 2, is_male: true, has_freckles: false, default_iris_idx: 4 },
            ],
            outfits: vec![
                DnaOutfitRecord { id: "outfit_trench".into(), cloth_kind: 3, default_dye_rgb: [0.42, 0.35, 0.27], upper_id: "u0".into(), lower_id: "l0".into(), footwear_id: "f0".into(), sex_hint: SEX_FEMALE },
                DnaOutfitRecord { id: "outfit_jacket".into(), cloth_kind: 2, default_dye_rgb: [0.16, 0.22, 0.30], upper_id: "u1".into(), lower_id: "l1".into(), footwear_id: "f1".into(), sex_hint: SEX_MALE },
            ],
            grooms: vec![
                DnaGroomRecord { id: "hair_ponytail".into(), kind: EOHAIR_KIND_SCALP, strand_groom_idx: 0, default_color_lin: [0.025, 0.018, 0.014], strand_count: 24000, verts_per_strand: 10, sex_hint: SEX_FEMALE },
                DnaGroomRecord { id: "hair_fade".into(), kind: EOHAIR_KIND_SCALP, strand_groom_idx: 1, default_color_lin: [0.018, 0.015, 0.013], strand_count: 20000, verts_per_strand: 8, sex_hint: SEX_MALE },
                DnaGroomRecord { id: "brow_nat".into(), kind: EOHAIR_KIND_EYEBROW, strand_groom_idx: 2, default_color_lin: [0.03, 0.02, 0.016], strand_count: 800, verts_per_strand: 5, sex_hint: SEX_UNISEX },
                DnaGroomRecord { id: "lash_nat".into(), kind: EOHAIR_KIND_EYELASH, strand_groom_idx: 3, default_color_lin: [0.015, 0.012, 0.010], strand_count: 240, verts_per_strand: 4, sex_hint: SEX_UNISEX },
                DnaGroomRecord { id: "beard_trim".into(), kind: EOHAIR_KIND_BEARD, strand_groom_idx: 4, default_color_lin: [0.02, 0.016, 0.014], strand_count: 6000, verts_per_strand: 6, sex_hint: SEX_MALE },
            ],
            archetypes: vec![
                DnaArchetypeRecord { identity_idx: 0, outfit_idx: 0, skin_idx: 0, model: 10, hd_head_layer: 0, face_first_index: 0, face_tri_count: 8000 },
                DnaArchetypeRecord { identity_idx: 1, outfit_idx: 1, skin_idx: 1, model: 11, hd_head_layer: 1, face_first_index: 24000, face_tri_count: 8000 },
            ],
        }
    }

    #[test]
    fn eohair_binary_roundtrip_sorts_lod_priority_and_validates() {
        let g = HeroStrandGroom {
            id: "test_scalp".into(),
            kind: EOHAIR_KIND_SCALP,
            flags: 0,
            strand_count: 3,
            verts_per_strand: 4,
            attach_prim_idx: 0,
            attach_tri_count: 100,
            aabb_min: [-0.12, 1.50, -0.14],
            aabb_max: [0.12, 1.82, 0.12],
            default_color_lin: [0.04, 0.025, 0.018],
            strands: vec![
                EoHairStrand { tri_idx: 12, bary_u: 0.3, bary_v: 0.4, root_radius: 4.5e-5, tip_radius: 1.2e-5, stiffness: 0.25, clump_seed_mel: 128 << 24, lod_priority: 0.8 },
                EoHairStrand { tri_idx: 4, bary_u: 0.2, bary_v: 0.2, root_radius: 4.2e-5, tip_radius: 1.0e-5, stiffness: 0.30, clump_seed_mel: 128 << 24, lod_priority: 0.1 },
                EoHairStrand { tri_idx: 99, bary_u: 0.5, bary_v: 0.4, root_radius: 4.0e-5, tip_radius: 1.1e-5, stiffness: 0.20, clump_seed_mel: 128 << 24, lod_priority: 0.5 },
            ],
            control_verts: vec![
                [0.0, 0.0, 0.0, 0.0], [0.0, -0.02, 0.01, 0.33], [0.0, -0.04, 0.01, 0.67], [0.0, -0.06, 0.01, 1.0],
                [0.0, 0.0, 0.0, 0.0], [0.0, -0.01, 0.02, 0.33], [0.0, -0.02, 0.03, 0.67], [0.0, -0.03, 0.04, 1.0],
                [0.0, 0.0, 0.0, 0.0], [0.01, -0.02, 0.0, 0.33], [0.02, -0.04, 0.0, 0.67], [0.03, -0.06, 0.0, 1.0],
            ],
        };
        let bytes = write_eohair(&g);
        let parsed = parse_eohair(&bytes, "test_scalp".into()).expect("valid eohair parses");
        assert_eq!(parsed.strand_count, 3);
        assert_eq!(parsed.verts_per_strand, 4);
        // Must auto-sort ascending by lod_priority (0.1 -> tri 4, 0.5 -> tri 99, 0.8 -> tri 12).
        assert_eq!(parsed.strands[0].tri_idx, 4);
        assert_eq!(parsed.strands[1].tri_idx, 99);
        assert_eq!(parsed.strands[2].tri_idx, 12);
        assert!((parsed.control_verts[3][2] - 0.04).abs() < 1e-6, "control verts reordered with strands");
        assert!((parsed.default_color_lin[0] - 0.04).abs() < 1e-6);

        // Corrupt magic rejected.
        let mut bad = bytes.clone();
        bad[0] = b'X';
        assert!(parse_eohair(&bad, "bad".into()).is_err());
        // Out-of-bounds tri_idx rejected.
        let mut bad_tri = g.clone();
        bad_tri.strands[0].tri_idx = 100;
        assert!(parse_eohair(&write_eohair(&bad_tri), "bad_tri".into()).is_err());
    }

    #[test]
    fn citizen_dna_deterministic_resolution_and_player_npc_parity() {
        let cat = synthetic_catalog();
        // Named preset, numeric preset, hex seed, and string seed all resolve deterministically.
        let by_name = cat.resolve_spec("sf_f_young_east_asian").unwrap();
        let by_idx = cat.resolve_spec("0").unwrap();
        assert_eq!(by_name, by_idx, "preset name and index must produce identical CitizenDna");
        assert!(!by_name.is_male);
        assert_eq!(by_name.grooms[3], u32::MAX, "female preset never gets facial beard");

        let seed_a = cat.resolve_spec("424242").unwrap();
        let seed_b = cat.resolve_seed(424242).unwrap();
        assert_eq!(seed_a, seed_b, "Player --player-dna <seed> and NPC resolve_seed(seed) must be bit-identical");

        let by_str1 = cat.resolve_spec("mission-local").unwrap();
        let by_str2 = cat.resolve_spec("mission-local").unwrap();
        assert_eq!(by_str1, by_str2);
        assert!((0.95..=1.05).contains(&by_str1.height_scale));
    }

    #[test]
    fn phase2_city_wide_variety_sex_matching_and_decoupled_hd_layers() {
        // 1. Decoupled (skin_layer, body_layer) packing round-trip & P1/Rocketbox backward-compat.
        assert_eq!(pack_hd_layer(3, 3), 3, "equal skin/body layer must leave hi16 == 0");
        assert_eq!(unpack_hd_layer(3), (3, 3));
        let packed = pack_hd_layer(5, 21);
        assert_ne!(packed >> 16, 0);
        assert_eq!(unpack_hd_layer(packed), (5, 21));
        assert_eq!(pack_hd_layer(u32::MAX, 0), u32::MAX);
        assert_eq!(unpack_hd_layer(u32::MAX), (u32::MAX, u32::MAX));

        // 2. Full Phase 2 scale catalog: 16 identities (8F/8M), 12 skins, 26 outfits, 38 grooms, 26 archetypes.
        let mut identities = Vec::new();
        for i in 0..16usize {
            let is_male = (i & 1) == 1;
            identities.push(DnaIdentityRecord {
                id: format!("sf_{}_{i:02}", if is_male { "m" } else { "f" }),
                is_male,
                age: 22 + (i as u32) * 3,
                height_m: if is_male { 1.78 } else { 1.66 },
                default_skin_idx: i % 12,
                default_outfit_idx: i,
                default_grooms: [i as u32, 26 + (i % 4) as u32, 30 + (i % 2) as u32, if is_male { 32 + (i % 6) as u32 } else { u32::MAX }],
                default_iris_idx: Some((i % 4) as u8),
                eye_left: [0.032, 1.60, 0.085, 0.0125],
                eye_right: [-0.032, 1.60, 0.085, 0.0125],
                head_center: [0.0, 1.58, 0.015, 0.22],
            });
        }
        let skins: Vec<DnaSkinRecord> = (0..12usize)
            .map(|i| DnaSkinRecord {
                id: format!("skin_{i:02}"),
                res: 4096,
                melanin: (35 + i * 16) as u8,
                age_tier: (i % 3) as u8,
                is_male: (i & 1) == 1,
                has_freckles: i < 4,
                default_iris_idx: (i % 4) as u8,
            })
            .collect();
        let outfits: Vec<DnaOutfitRecord> = (0..26usize)
            .map(|i| DnaOutfitRecord {
                id: format!("outfit_{i:02}"),
                cloth_kind: (i % 4) as u8,
                default_dye_rgb: [0.2 + (i as f32) * 0.02, 0.3, 0.4],
                upper_id: format!("u{i}"),
                lower_id: format!("l{i}"),
                footwear_id: format!("f{i}"),
                sex_hint: if i % 3 == 0 { SEX_UNISEX } else if (i & 1) == 0 { SEX_FEMALE } else { SEX_MALE },
            })
            .collect();
        let mut grooms = Vec::new();
        for i in 0..26u32 {
            grooms.push(DnaGroomRecord {
                id: format!("scalp_{i:02}"),
                kind: EOHAIR_KIND_SCALP,
                strand_groom_idx: i,
                default_color_lin: [0.04, 0.03, 0.02],
                strand_count: 18000,
                verts_per_strand: 10,
                sex_hint: if (i & 1) == 0 { SEX_FEMALE } else { SEX_MALE },
            });
        }
        for i in 0..4u32 {
            grooms.push(DnaGroomRecord {
                id: format!("brow_{i}"),
                kind: EOHAIR_KIND_EYEBROW,
                strand_groom_idx: 26 + i,
                default_color_lin: [0.03, 0.02, 0.015],
                strand_count: 1800,
                verts_per_strand: 5,
                sex_hint: SEX_UNISEX,
            });
        }
        for i in 0..2u32 {
            grooms.push(DnaGroomRecord {
                id: format!("lash_{i}"),
                kind: EOHAIR_KIND_EYELASH,
                strand_groom_idx: 30 + i,
                default_color_lin: [0.015, 0.012, 0.01],
                strand_count: 300,
                verts_per_strand: 4,
                sex_hint: SEX_UNISEX,
            });
        }
        for i in 0..6u32 {
            grooms.push(DnaGroomRecord {
                id: format!("beard_{i}"),
                kind: if i < 2 { EOHAIR_KIND_STUBBLE } else { EOHAIR_KIND_BEARD },
                strand_groom_idx: 32 + i,
                default_color_lin: [0.03, 0.02, 0.015],
                strand_count: 5000,
                verts_per_strand: 6,
                sex_hint: SEX_MALE,
            });
        }
        let mut archetypes = Vec::new();
        for i in 0..26usize {
            let id_i = if i < 16 { i } else if outfits[i].sex_hint == SEX_MALE { 1 + ((i - 16) * 2) % 16 } else { ((i - 16) * 2) % 16 };
            let sk_i = identities[id_i].default_skin_idx;
            archetypes.push(DnaArchetypeRecord {
                identity_idx: id_i,
                outfit_idx: i,
                skin_idx: sk_i,
                model: 100 + i as u32,
                hd_head_layer: pack_hd_layer(sk_i as u32, i as u32),
                face_first_index: 0,
                face_tri_count: 8000,
            });
        }
        let cat = HumanDnaCatalog { phase: 2, manifest_digest: "p2".into(), identities, skins, outfits, grooms, archetypes };

        // Verify resolve_archetype covers all 26 outfits & picks distinct sex-compatible scalps on 16..26.
        for a in 0..26 {
            let dna = cat.resolve_archetype(a).unwrap();
            assert_eq!(dna.outfit_idx, a);
            assert_eq!(unpack_hd_layer(dna.hd_head_layer), (dna.skin_idx as u32, a as u32));
            let g = &cat.grooms[dna.grooms[0] as usize];
            assert!(sex_compatible(g.sex_hint, dna.is_male), "archetype {a} scalp sex mismatch");
            if a >= 16 {
                assert_ne!(dna.grooms[0], cat.identities[dna.identity_idx].default_grooms[0]);
            }
        }
        assert_eq!(cat.resolve_spec("arch:20"), cat.resolve_archetype(20));

        // Verify 512 random seeds cover all 16 identities, 12 skins, 26 outfits, >= 22 distinct scalps,
        // zero cross-sex scalp/beard violations, and exact parity with `resolve_for_model`.
        let mut seen_ids = std::collections::HashSet::new();
        let mut seen_skins = std::collections::HashSet::new();
        let mut seen_outfits = std::collections::HashSet::new();
        let mut seen_scalps = std::collections::HashSet::new();
        for seed in 1u64..=512 {
            let dna = cat.resolve_seed(seed).unwrap();
            assert_eq!(cat.resolve_for_model(dna.model, seed).unwrap(), dna, "resolve_seed == resolve_for_model parity");
            let g = &cat.grooms[dna.grooms[0] as usize];
            assert!(sex_compatible(g.sex_hint, dna.is_male), "seed {seed} scalp sex mismatch");
            if !dna.is_male {
                assert_eq!(dna.grooms[3], u32::MAX, "seed {seed} female must never receive beard");
            }
            seen_ids.insert(dna.identity_idx);
            seen_skins.insert(dna.skin_idx);
            seen_outfits.insert(dna.outfit_idx);
            seen_scalps.insert(dna.grooms[0]);
        }
        assert_eq!(seen_ids.len(), 16, "all 16 Phase 2 identities exercised");
        assert_eq!(seen_skins.len(), 12, "all 12 Phase 2 skins exercised");
        assert_eq!(seen_outfits.len(), 26, "all 26 Phase 2 outfits exercised");
        assert!(seen_scalps.len() >= 22, "expected >= 22 distinct Phase 2 scalp grooms, got {}", seen_scalps.len());
    }
}
