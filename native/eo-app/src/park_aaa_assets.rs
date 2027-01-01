//! Opt-in Golden Gate Park AAA textured GLB/glTF asset loader & world placement
//! (`--park-aaa-assets` / `--no-park-aaa-assets`, included in `--golden-gate-park-all`).
//!
//! Combines two verified asset sources through one unified `F_UV0_MAPS` static
//! `Scene` (`ObjectKind::Landmark`, `LOD_ALWAYS`, `512x512` albedo + normal + ORM)
//! rendering path — delivering crisp normal-mapped PBR materials, `AlphaMode::Mask`
//! foliage cutout (`F_ALPHA_MASK`), automatic CSM + live Apple Metal RT shadows and
//! `rt_uv0_albedo` reflections, and zero `props2` instance-arena churn:
//!
//! 1. **Committed Blender Cycles-baked hero `.glb`s** (`public/assets/park-heroes/`,
//!    SHA-256 verified against `park-heroes-v1.provenance.json`):
//!    giant *Victoria amazonica* lily pads & flowers, Dutch/Murphy Windmill crown
//!    gearwheel & forged-iron shaft collars, Victorian benches, lived-in Conservatory
//!    watering clutter, terraced terracotta orchids, and highland cloud-forest ferns.
//! 2. **Optional git-ignored Poly Haven CC0 2K models** (`EO_PARK_MODELS_ROOT` or
//!    `<repo>/external/park-models/`, SHA-256 verified against
//!    `native/assets/park-models-manifest.json` via `eo_assets::park_models`):
//!    potted succulents, large tropicals, Calathea/Anthurium/Fern clusters, clay pots,
//!    planter boxes, seedling trays, watering cans, trowels, spades, wooden buckets,
//!    oak barrels, mossy boulders, fallen woodland branches, and rustic benches.
//!
//! **Graceful fallback & zero double geometry:** Only slots whose replacement GLB
//! actually loaded from disk contribute bits to [`ParkAaaAssets::suppression_mask`].
//! When `EO_PARK_MODELS_ROOT` points to a missing folder, external CC0 slots keep
//! their procedural stand-ins intact while committed `public/assets/park-heroes/`
//! heroes continue to load and render cleanly.

pub(crate) mod motion;

use std::collections::HashMap;
use std::path::Path;

use eo_assets::glb::{AlphaMode, pack_normal, sha256_hex};
use eo_assets::kit::{BakedMaps, HIGH_RES};
use eo_assets::park_models::{
    self, ParkAssetMaterial, ParkAssetMesh,
};
use eo_landmarks::park_aaa::{
    self as slots, ConservatoryAnchors, PlacementAnchor, WindmillAnchor,
};
use eo_render::authored::{
    F_ALPHA_MASK, F_BLEND, F_GLASS, F_UV0_MAPS, GpuMaterial, MaterialTable,
    is_bare_metallic_tag, is_glass_material_name,
};
use eo_render::scene::{BLEND_BIT, GpuObject, ObjectKind, Scene, Vertex};
use glam::{Mat3, Vec3};

use crate::park::OutdoorAaaAnchors;

const HERO_PROVENANCE_REL: &str = "public/assets/park-heroes/park-heroes-v1.provenance.json";
const MATERIAL_PREFIX: &str = "park-aaa-uv/";

#[derive(Clone, Debug)]
struct LoadedAsset {
    mesh: ParkAssetMesh,
    materials: Vec<u32>,
    double_sided: Vec<bool>,
    plant: Option<String>,
}

#[derive(Debug, Default)]
pub struct AppendStats {
    plants: Vec<motion::Candidate>,
    pub instances: usize,
    pub triangles: usize,
    pub hero_slots: usize,
    pub cc0_slots: usize,
}

impl AppendStats {
    pub(crate) fn plants(self, scene: &mut Scene, materials: &MaterialTable) -> std::sync::Arc<[motion::Plant]> {
        motion::register(scene, materials, self.plants)
    }
}

#[derive(Debug, serde::Deserialize)]
struct HeroProvenance {
    assets: HashMap<String, HeroAssetEntry>,
}

#[derive(Debug, serde::Deserialize)]
struct HeroAssetEntry {
    path: String,
    sha256: String,
    bytes: u64,
}

/// Loaded Golden Gate Park AAA textured GLB/glTF asset library ready to bind into
/// `kit_textures` and append into `Scene`.
pub struct ParkAaaAssets {
    // Committed Blender Cycles-baked heroes (`public/assets/park-heroes/`)
    victoria_pad: Option<LoadedAsset>,
    victoria_flower: Option<LoadedAsset>,
    windmill_gear: Option<LoadedAsset>,
    windmill_collar: Option<LoadedAsset>,
    victorian_bench: Option<LoadedAsset>,
    watering_clutter: Option<LoadedAsset>,
    orchid_hero: Option<LoadedAsset>,
    highland_fern: Option<LoadedAsset>,

    // Optional Poly Haven CC0 models (`external/park-models/`)
    potted_succulent: Option<LoadedAsset>,
    potted_tropical_large: Option<LoadedAsset>,
    calathea: Vec<LoadedAsset>,
    anthurium: Vec<LoadedAsset>,
    ferns: Vec<LoadedAsset>,
    terracotta_pot: Option<LoadedAsset>,
    planter_box: Option<LoadedAsset>,
    seedling_tray: Option<LoadedAsset>,
    watering_can: Option<LoadedAsset>,
    trowel: Option<LoadedAsset>,
    spade: Option<LoadedAsset>,
    wooden_bucket: Option<LoadedAsset>,
    oak_barrel: Option<LoadedAsset>,
    mossy_boulders: Vec<LoadedAsset>,
    fallen_branches: Vec<LoadedAsset>,
    rustic_bench: Option<LoadedAsset>,

    texture_maps: Vec<BakedMaps>,
    hero_slots: usize,
    cc0_slots: usize,
    suppression_mask: u32,
}

struct MaterialCooker<'a> {
    table: &'a mut MaterialTable,
    texture_maps: Vec<BakedMaps>,
    layer_cache: HashMap<String, usize>,
}

impl<'a> MaterialCooker<'a> {
    fn new(table: &'a mut MaterialTable) -> Self {
        Self {
            table,
            texture_maps: Vec::new(),
            layer_cache: HashMap::new(),
        }
    }

    fn cook_mesh(&mut self, tag: &str, mut mesh: ParkAssetMesh, thin_sheet: bool) -> LoadedAsset {
        let mut materials = Vec::with_capacity(mesh.materials.len());
        let mut double_sided = Vec::with_capacity(mesh.materials.len());
        let mut uses_uv0 = false;
        for (idx, mat) in mesh.materials.iter().enumerate() {
            let mat_id = self.register_material(tag, idx, mat);
            if self.table.gpu.get(mat_id as usize).is_some_and(|g| g.flags & F_UV0_MAPS != 0) {
                uses_uv0 = true;
            }
            materials.push(mat_id);
            // Alpha-cutout foliage and open botanical/pot sheets duplicate reversed backfaces;
            // closed solid meshes (rocks, barrels, benches, ironwork, solid pots) stay single-sided
            // so we avoid 2x vertex/BLAS inflation on Poly Haven's `doubleSided: true` exports.
            double_sided.push(mat.alpha_mode == AlphaMode::Mask || (thin_sheet && mat.double_sided));
        }
        if uses_uv0 && mesh.missing_uv_primitives > 0 {
            eprintln!(
                "park-aaa: asset '{tag}' has {} primitive(s) missing TEXCOORD_0; UV-mapped PBR textures will sample [0, 0]",
                mesh.missing_uv_primitives
            );
        }
        // The registered layers and material IDs now own everything the renderer
        // needs. Don't retain the full decoded source images on every variant.
        mesh.materials.clear();
        LoadedAsset {
            mesh,
            materials,
            double_sided,
            plant: None,
        }
    }

    fn register_material(&mut self, tag: &str, idx: usize, mat: &ParkAssetMaterial) -> u32 {
        let has_any_map = mat.albedo.is_some() || mat.normal.is_some() || mat.orm.is_some();
        let s = mat.emissive_strength;
        let emissive = [
            mat.emissive[0] * s,
            mat.emissive[1] * s,
            mat.emissive[2] * s,
            0.0,
        ];
        let glass_like = is_glass_material_name(&mat.name, mat.alpha_mode);
        let metallic = if mat.orm.is_none() && is_bare_metallic_tag(&mat.name) && mat.metallic < 0.5 {
            0.85
        } else {
            mat.metallic.clamp(0.0, 1.0)
        };
        if !has_any_map {
            let blend = mat.alpha_mode == AlphaMode::Blend;
            let mut flags = if blend { F_BLEND } else { 0 };
            if glass_like {
                flags |= F_GLASS;
            }
            let gpu = GpuMaterial {
                base: [
                    mat.base_color[0],
                    mat.base_color[1],
                    mat.base_color[2],
                    if blend { mat.base_color[3] } else { 1.0 },
                ],
                emissive,
                params: [mat.roughness.clamp(0.04, 1.0), metallic, 0.0, 0.0],
                layer: -1,
                flags,
                rough_flatten: 0.0,
                thin_absorption: if glass_like && blend { 0.06 } else { 0.0 },
            };
            let key = format!("park-aaa-flat/{tag}/{idx}/{}", mat.name);
            return self.table.named(&key, gpu);
        }

        let res = HIGH_RES as u32;
        let albedo = match &mat.albedo {
            Some(img) => {
                let mut resized = img.resize_rgba(res);
                if mat.alpha_mode == AlphaMode::Mask
                    && resized.rgba.chunks_exact(4).any(|p| p[3] < 128)
                {
                    resized.dilate_alpha_rgb(4);
                }
                resized.rgba
            }
            None => flat_rgba([255, 255, 255, 255], HIGH_RES),
        };
        let has_normal = mat.normal.is_some();
        let normal = match &mat.normal {
            Some(img) => img.resize_normal(res).rgba,
            None => flat_rgba([128, 128, 255, 255], HIGH_RES),
        };
        let orm = match &mat.orm {
            Some(img) => img.resize_rgba(res).rgba,
            None => {
                let r = (mat.roughness.clamp(0.04, 1.0) * 255.0).round() as u8;
                let m = (metallic * 255.0).round() as u8;
                flat_rgba([255, r, m, 255], HIGH_RES)
            }
        };

        // Content-address 512x512 RGBA8 triplets so multi-node Poly Haven sets (e.g. all 7 mossy
        // boulders, 5 Calatheas, 4 Ferns) share a single GPU texture array layer.
        let digest = {
            let mut key_bytes = Vec::with_capacity(64 * 3);
            key_bytes.extend_from_slice(sha256_hex(&albedo).as_bytes());
            key_bytes.extend_from_slice(sha256_hex(&normal).as_bytes());
            key_bytes.extend_from_slice(sha256_hex(&orm).as_bytes());
            String::from_utf8(key_bytes).unwrap_or_default()
        };
        let rel_layer = if let Some(&existing) = self.layer_cache.get(&digest) {
            existing
        } else {
            let layer_idx = self.texture_maps.len();
            self.texture_maps.push(BakedMaps {
                res: HIGH_RES,
                metres_per_tile: 1.0,
                albedo,
                normal,
                orm,
            });
            self.layer_cache.insert(digest, layer_idx);
            layer_idx
        };

        let (flags, base_a) = match mat.alpha_mode {
            AlphaMode::Opaque => (F_UV0_MAPS | if glass_like { F_GLASS } else { 0 }, 1.0),
            AlphaMode::Mask => (F_UV0_MAPS | F_ALPHA_MASK, mat.alpha_cutoff.clamp(0.05, 0.95)),
            AlphaMode::Blend => (
                F_UV0_MAPS | F_BLEND | if glass_like { F_GLASS } else { 0 },
                mat.base_color[3].clamp(0.0, 1.0),
            ),
        };
        let gpu = GpuMaterial {
            base: [mat.base_color[0], mat.base_color[1], mat.base_color[2], base_a],
            emissive,
            params: [
                mat.roughness.clamp(0.04, 1.0),
                metallic,
                if has_normal { 1.0 } else { 0.0 },
                1.0,
            ],
            layer: rel_layer as i32,
            flags,
            rough_flatten: 0.0,
            thin_absorption: if glass_like && mat.alpha_mode == AlphaMode::Blend { 0.06 } else { 0.0 },
        };
        let key = format!("{MATERIAL_PREFIX}{tag}/{idx}/{}", mat.name);
        self.table.named(&key, gpu)
    }
}

fn flat_rgba(px: [u8; 4], res: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(res * res * 4);
    for _ in 0..(res * res) {
        out.extend_from_slice(&px);
    }
    out
}

fn pack_uv0_f16(uv: [f32; 2]) -> u32 {
    let u = u32::from(eo_farshore::half::f16::from_f32(uv[0].clamp(-65000.0, 65000.0)).to_bits());
    let v = u32::from(eo_farshore::half::f16::from_f32(uv[1].clamp(-65000.0, 65000.0)).to_bits());
    u | (v << 16)
}

fn load_hero_provenance(repo_root: &Path) -> Option<HeroProvenance> {
    let path = repo_root.join(HERO_PROVENANCE_REL);
    let bytes = match std::fs::read(&path) {
        Ok(b) => b,
        Err(e) => {
            eprintln!("park aaa assets: hero provenance {} not found ({e}); keeping procedural hero stand-ins", path.display());
            return None;
        }
    };
    match serde_json::from_slice::<HeroProvenance>(&bytes) {
        Ok(p) => Some(p),
        Err(e) => {
            eprintln!("park aaa assets: failed to parse {} ({e}); keeping procedural hero stand-ins", path.display());
            None
        }
    }
}

fn load_hero_slot(
    repo_root: &Path,
    prov: Option<&HeroProvenance>,
    key: &str,
    thin_sheet: bool,
    cooker: &mut MaterialCooker<'_>,
) -> Option<LoadedAsset> {
    let entry = prov?.assets.get(key)?;
    let path = repo_root.join(&entry.path);
    match park_models::load_glb_verified(&path, entry.bytes, &entry.sha256) {
        Ok(mesh) if !mesh.positions.is_empty() => {
            Some(cooker.cook_mesh(&format!("hero/{key}"), mesh, thin_sheet))
        }
        Ok(_) => {
            eprintln!("park aaa assets: hero '{key}' is empty; keeping procedural stand-in");
            None
        }
        Err(e) => {
            eprintln!("park aaa assets: hero '{key}' not loaded ({e:#}); keeping procedural stand-in");
            None
        }
    }
}

fn load_cc0_recommended(
    cc0_root: Option<&Path>,
    slot: &str,
    thin_sheet: bool,
    cooker: &mut MaterialCooker<'_>,
) -> Option<LoadedAsset> {
    let root = cc0_root?;
    if !park_models::asset_available(root, slot) {
        return None;
    }
    match park_models::load_park_model_recommended(root, slot, true) {
        Ok(mesh) if !mesh.positions.is_empty() => {
            Some(cooker.cook_mesh(&format!("cc0/{slot}"), mesh, thin_sheet))
        }
        Ok(_) => None,
        Err(e) => {
            eprintln!("park aaa assets: CC0 slot '{slot}' failed ({e:#}); falling back to procedural");
            None
        }
    }
}

fn load_cc0_filtered(
    cc0_root: Option<&Path>,
    slot: &str,
    keep_node: impl Fn(&str) -> bool,
    thin_sheet: bool,
    cooker: &mut MaterialCooker<'_>,
) -> Option<LoadedAsset> {
    let root = cc0_root?;
    if !park_models::asset_available(root, slot) {
        return None;
    }
    match park_models::load_park_model_filtered(root, slot, keep_node, true) {
        Ok(mesh) if !mesh.positions.is_empty() => {
            Some(cooker.cook_mesh(&format!("cc0/{slot}"), mesh, thin_sheet))
        }
        Ok(_) => None,
        Err(e) => {
            eprintln!("park aaa assets: CC0 slot '{slot}' failed ({e:#}); falling back to procedural");
            None
        }
    }
}

fn load_cc0_nodes(
    cc0_root: Option<&Path>,
    slot: &str,
    nodes: &[&str],
    thin_sheet: bool,
    cooker: &mut MaterialCooker<'_>,
) -> Vec<LoadedAsset> {
    let Some(root) = cc0_root else {
        return Vec::new();
    };
    if !park_models::asset_available(root, slot) {
        return Vec::new();
    }
    let variants = match park_models::load_park_model_nodes(root, slot, nodes, true) {
        Ok(variants) => variants,
        Err(e) => {
            eprintln!("park aaa assets: CC0 slot '{slot}' failed ({e:#}); falling back to procedural");
            return Vec::new();
        }
    };
    let mut out = Vec::with_capacity(nodes.len());
    for (&node, variant) in nodes.iter().zip(variants) {
        match variant {
            Ok(mesh) if !mesh.positions.is_empty() => {
                // These separately rooted botanical nodes have no planter
                // geometry. Never give a mixed or incomplete import a writer.
                let leaves = mesh.missing_uv_primitives == 0 && mesh.parts.iter().all(|p| {
                    mesh.materials.get(p.material as usize)
                        .is_some_and(|m| m.alpha_mode == AlphaMode::Mask && m.albedo.is_some())
                });
                let mut cooked = cooker.cook_mesh(&format!("cc0/{slot}/{node}"), mesh, thin_sheet);
                cooked.plant = leaves.then(|| format!("{}{slot}/{node}", motion::PREFIX));
                out.push(cooked);
            }
            Ok(_) => {}
            Err(e) => {
                eprintln!("park aaa assets: CC0 node '{slot}/{node}' failed ({e:#})");
            }
        }
    }
    out
}

impl ParkAaaAssets {
    /// Load committed Blender heroes (`public/assets/park-heroes/`) and optional
    /// Poly Haven CC0 models (`EO_PARK_MODELS_ROOT` / `external/park-models/`).
    /// Never fails on missing external downloads; any missing slot stays unsuppressed
    /// so its procedural stand-in renders seamlessly.
    pub fn load(
        repo_root: &Path,
        conservatory: bool,
        materials: &mut MaterialTable,
    ) -> Self {
        let cc0_root = park_models::root();
        Self::load_with_cc0_root(repo_root, cc0_root.as_deref(), conservatory, materials)
    }

    pub fn load_with_cc0_root(
        repo_root: &Path,
        cc0_root: Option<&Path>,
        conservatory: bool,
        materials: &mut MaterialTable,
    ) -> Self {
        let prov = load_hero_provenance(repo_root);
        let mut cooker = MaterialCooker::new(materials);

        // Windmill heroes are always active whenever Golden Gate Park is built.
        let windmill_gear =
            load_hero_slot(repo_root, prov.as_ref(), "windmill_crown_gear", false, &mut cooker);
        let windmill_collar =
            load_hero_slot(repo_root, prov.as_ref(), "windmill_iron_collar", false, &mut cooker);

        // Conservatory heroes only load when `--park-conservatory` is active.
        let (
            victoria_pad,
            victoria_flower,
            victorian_bench,
            watering_clutter,
            orchid_hero,
            highland_fern,
        ) = if conservatory {
            (
                load_hero_slot(repo_root, prov.as_ref(), "victoria_lily_pad", true, &mut cooker),
                load_hero_slot(repo_root, prov.as_ref(), "victoria_lily_flower", true, &mut cooker),
                load_hero_slot(
                    repo_root,
                    prov.as_ref(),
                    "conservatory_victorian_bench",
                    false,
                    &mut cooker,
                ),
                load_hero_slot(
                    repo_root,
                    prov.as_ref(),
                    "conservatory_watering_clutter",
                    false,
                    &mut cooker,
                ),
                load_hero_slot(repo_root, prov.as_ref(), "orchid_terracotta_hero", true, &mut cooker),
                load_hero_slot(repo_root, prov.as_ref(), "highland_fern_cluster", true, &mut cooker),
            )
        } else {
            (None, None, None, None, None, None)
        };

        // Optional external Poly Haven CC0 models (`EO_PARK_MODELS_ROOT` / `external/park-models/`).
        let cc0_dir = cc0_root.filter(|p| p.is_dir());
        if cc0_dir.is_none() {
            eprintln!("park aaa assets: external park-models not present; keeping procedural fallbacks for external CC0 slots");
        }
        let mossy_boulders = load_cc0_nodes(
            cc0_dir,
            "mossy_boulder_set",
            &[
                "rock_moss_set_02_rock07",
                "rock_moss_set_02_rock08",
                "rock_moss_set_02_rock09",
                "rock_moss_set_02_rock11",
                "rock_moss_set_02_rock12",
            ],
            false,
            &mut cooker,
        );
        let fallen_branches = load_cc0_nodes(
            cc0_dir,
            "fallen_woodland_branch_set",
            &[
                "dry_branches_medium_01_a",
                "dry_branches_medium_01_b",
                "dry_branches_medium_01_c",
            ],
            false,
            &mut cooker,
        );
        let rustic_bench = load_cc0_recommended(cc0_dir, "rustic_garden_bench", false, &mut cooker);
        let wooden_bucket = load_cc0_recommended(cc0_dir, "wooden_garden_bucket", false, &mut cooker);
        let oak_barrel = load_cc0_recommended(cc0_dir, "oak_garden_barrel", false, &mut cooker);
        let spade = load_cc0_recommended(cc0_dir, "garden_spade", false, &mut cooker);

        let (
            potted_succulent,
            potted_tropical_large,
            calathea,
            anthurium,
            ferns,
            terracotta_pot,
            planter_box,
            seedling_tray,
            watering_can,
            trowel,
        ) = if conservatory {
            (
                load_cc0_recommended(cc0_dir, "potted_succulent", false, &mut cooker),
                // Skip `potted_plant_02_dirt` (53,930 tris of hidden soil) while keeping pot + bushy leaves (15,876 tris).
                load_cc0_filtered(
                    cc0_dir,
                    "potted_tropical_large",
                    |n| n != "potted_plant_02_dirt",
                    false,
                    &mut cooker,
                ),
                // Use full lush specimens (0.28..0.42 m tall) so leaves rise proudly over clay pot rims.
                load_cc0_nodes(
                    cc0_dir,
                    "calathea_tropical_cluster",
                    &[
                        "calathea_orbifolia_01_a",
                        "calathea_orbifolia_01_b",
                        "calathea_orbifolia_01_c",
                    ],
                    false,
                    &mut cooker,
                ),
                load_cc0_nodes(
                    cc0_dir,
                    "anthurium_tropical_cluster",
                    &[
                        "anthurium_botany_01_b",
                        "anthurium_botany_01_c",
                        "anthurium_botany_04_d",
                    ],
                    false,
                    &mut cooker,
                ),
                load_cc0_nodes(
                    cc0_dir,
                    "woodland_fern_cluster",
                    &["fern_02_a", "fern_02_b", "fern_02_c"],
                    false,
                    &mut cooker,
                ),
                load_cc0_recommended(cc0_dir, "terracotta_pot_weathered", true, &mut cooker),
                load_cc0_recommended(cc0_dir, "wooden_planter_box", false, &mut cooker),
                load_cc0_recommended(cc0_dir, "seedling_tray", false, &mut cooker),
                load_cc0_recommended(cc0_dir, "watering_can_metal", false, &mut cooker),
                load_cc0_recommended(cc0_dir, "garden_trowel", false, &mut cooker),
            )
        } else {
            (
                None,
                None,
                Vec::new(),
                Vec::new(),
                Vec::new(),
                None,
                None,
                None,
                None,
                None,
            )
        };

        let hero_slots = [
            victoria_pad.is_some(),
            victoria_flower.is_some(),
            windmill_gear.is_some(),
            windmill_collar.is_some(),
            victorian_bench.is_some(),
            watering_clutter.is_some(),
            orchid_hero.is_some(),
            highland_fern.is_some(),
        ]
        .into_iter()
        .filter(|&b| b)
        .count();

        let cc0_slots = [
            potted_succulent.is_some(),
            potted_tropical_large.is_some(),
            !calathea.is_empty(),
            !anthurium.is_empty(),
            !ferns.is_empty(),
            terracotta_pot.is_some(),
            planter_box.is_some(),
            seedling_tray.is_some(),
            watering_can.is_some(),
            trowel.is_some(),
            spade.is_some(),
            wooden_bucket.is_some(),
            oak_barrel.is_some(),
            !mossy_boulders.is_empty(),
            !fallen_branches.is_empty(),
            rustic_bench.is_some(),
        ]
        .into_iter()
        .filter(|&b| b)
        .count();

        // Compute exact procedural suppression mask STRICTLY from assets that loaded!
        let mut mask = 0u32;
        if victoria_pad.is_some() {
            mask |= slots::SUPPRESS_VICTORIA_PADS | slots::SUPPRESS_BASIN_PADS;
        }
        if victoria_flower.is_some() {
            mask |= slots::SUPPRESS_LILY_FLOWERS;
        }
        if orchid_hero.is_some() {
            mask |= slots::SUPPRESS_EAST_ORCHID_POTS;
        }
        if terracotta_pot.is_some()
            && potted_succulent.is_some()
            && (!calathea.is_empty() || !ferns.is_empty() || !anthurium.is_empty())
        {
            mask |= slots::SUPPRESS_EAST_CC0_POTS;
        }
        if victorian_bench.is_some() {
            mask |= slots::SUPPRESS_VICTORIAN_BENCHES;
        }
        if watering_clutter.is_some() {
            mask |= slots::SUPPRESS_WATERING_CLUTTER;
        }
        if highland_fern.is_some() || !ferns.is_empty() {
            mask |= slots::SUPPRESS_WEST_FERNS;
        }
        if !mossy_boulders.is_empty() {
            mask |= slots::SUPPRESS_WEST_ROCKERY_FRONT;
        }
        if potted_tropical_large.is_some() {
            mask |= slots::SUPPRESS_VESTIBULE_PLANTERS;
        }
        if windmill_gear.is_some() {
            mask |= slots::SUPPRESS_WINDMILL_GEAR;
        }
        if windmill_collar.is_some() {
            mask |= slots::SUPPRESS_WINDMILL_COLLARS;
        }

        Self {
            victoria_pad,
            victoria_flower,
            windmill_gear,
            windmill_collar,
            victorian_bench,
            watering_clutter,
            orchid_hero,
            highland_fern,
            potted_succulent,
            potted_tropical_large,
            calathea,
            anthurium,
            ferns,
            terracotta_pot,
            planter_box,
            seedling_tray,
            watering_can,
            trowel,
            spade,
            wooden_bucket,
            oak_barrel,
            mossy_boulders,
            fallen_branches,
            rustic_bench,
            texture_maps: cooker.texture_maps,
            hero_slots,
            cc0_slots,
            suppression_mask: mask,
        }
    }

    pub fn is_empty(&self) -> bool {
        self.hero_slots == 0 && self.cc0_slots == 0
    }

    pub fn suppression_mask(&self) -> u32 {
        self.suppression_mask
    }

    pub fn take_texture_maps(&mut self) -> Vec<BakedMaps> {
        std::mem::take(&mut self.texture_maps)
    }

    /// Rebase park AAA UV0 PBR materials onto their slot in the kit texture array
    /// (sitting right after the kit bake, optional shore rock, and optional Bay Market maps,
    /// before 21 Beaver Street house maps so end-of-array house indices stay exact).
    pub fn bind_texture_layers(table: &mut MaterialTable, first_layer: usize) {
        let offset = first_layer as i32;
        for (name, material) in table.names.iter().zip(&mut table.gpu) {
            if name.starts_with(MATERIAL_PREFIX) && material.layer >= 0 {
                material.layer += offset;
            }
        }
    }

    /// Append every placed Golden Gate Park AAA GLB/glTF instance into `scene` as
    /// `ObjectKind::Landmark` (`LOD_ALWAYS`), matching exact Conservatory, Windmill,
    /// and outdoor park terrain anchors.
    pub fn append(
        &self,
        scene: &mut Scene,
        materials: &MaterialTable,
        conservatory: Option<&ConservatoryAnchors>,
        windmills: &[WindmillAnchor],
        outdoor: Option<&OutdoorAaaAnchors>,
    ) -> AppendStats {
        let mut stats = AppendStats {
            instances: 0,
            triangles: 0,
            hero_slots: self.hero_slots,
            cc0_slots: self.cc0_slots,
            plants: Vec::new(),
        };

        // 1. Conservatory of Flowers interior hero & CC0 botanical placements
        if let Some(cons) = conservatory {
            let start = scene.objects.len();
            self.append_conservatory(scene, materials, cons, &mut stats);
            for o in &mut scene.objects[start..] {
                let ext = Vec3::from(o.max) - Vec3::from(o.min);
                let alpha = materials
                    .gpu
                    .get(o.material as usize)
                    .is_some_and(|m| (m.flags & F_ALPHA_MASK) != 0);
                o.lod_role = eo_render::scene::LOD_PARK_AAA;
                // 68 m covers every interior view across Palm Dome + both wings while culling
                // interior botanical GLBs when standing across the park or exterior lawns.
                o.far_first_index = 68;
                // Hero opaque benches, planters & boulders cast cascade-0 + RT shadows;
                // tiny pads/pots and alpha-cutout leaf cards skip shadow-map & RT BVH bloat.
                o.far_index_count = u32::from(!alpha && ext.max_element() >= 0.72);
            }
        }

        // 2. Dutch & Murphy Windmill ground-chamber interiors
        for wm in windmills {
            let start = scene.objects.len();
            self.append_windmill(scene, materials, wm, &mut stats);
            for o in &mut scene.objects[start..] {
                let ext = Vec3::from(o.max) - Vec3::from(o.min);
                o.lod_role = eo_render::scene::LOD_PARK_AAA;
                o.far_first_index = 38;
                o.far_index_count = u32::from(ext.max_element() >= 0.45);
            }
        }

        // 3. Outdoor Golden Gate Park boulders, fallen woodland branches & rustic benches
        if let Some(out) = outdoor {
            let start = scene.objects.len();
            self.append_outdoor(scene, materials, out, &mut stats);
            for o in &mut scene.objects[start..] {
                let ext = Vec3::from(o.max) - Vec3::from(o.min);
                o.lod_role = eo_render::scene::LOD_PARK_AAA;
                o.far_first_index = 140;
                o.far_index_count = u32::from(ext.y >= 0.35);
            }
        }

        stats
    }

    /// Append committed Blender Cycles-baked botanical hero `.glb`s (`highland_fern_cluster-v1.glb`
    /// and `orchid_terracotta_hero-v1.glb`) along the Filbert Street Steps corridor using the
    /// already-loaded hero slots and texture layers (zero extra texture layers, culled past 95 m,
    /// skipped completely when `--no-filbert-steps` is set).
    pub fn append_filbert_steps(
        &self,
        scene: &mut Scene,
        materials: &MaterialTable,
        anchors: &[eo_landmarks::filbert_steps::HeroBotanicalPlacement],
    ) -> AppendStats {
        use eo_landmarks::filbert_steps::FilbertHeroKind;
        let mut stats = AppendStats {
            instances: 0,
            triangles: 0,
            hero_slots: self.hero_slots,
            cc0_slots: self.cc0_slots,
            plants: Vec::new(),
        };
        if anchors.is_empty() {
            return stats;
        }
        let start = scene.objects.len();
        for a in anchors {
            match a.kind {
                FilbertHeroKind::HighlandFern => {
                    if let Some(hf) = &self.highland_fern {
                        append_instance(scene, materials, hf, a.pos, a.yaw, a.scale, &mut stats);
                    }
                }
                FilbertHeroKind::TerracottaOrchid => {
                    if let Some(orch) = &self.orchid_hero {
                        append_instance(scene, materials, orch, a.pos, a.yaw, a.scale, &mut stats);
                    }
                }
            }
        }
        for o in &mut scene.objects[start..] {
            o.lod_role = eo_render::scene::LOD_PARK_AAA;
            o.far_first_index = 95;
            o.far_index_count = 0;
        }
        stats
    }

    fn append_conservatory(
        &self,
        scene: &mut Scene,
        materials: &MaterialTable,
        cons: &ConservatoryAnchors,
        stats: &mut AppendStats,
    ) {
        // Giant Victoria amazonica platters (West Wing pool) & Central Palm Dome basin pads
        if let Some(pad) = &self.victoria_pad {
            for a in &cons.west_victoria_pads {
                // Hero pad native diameter is ~1.03 m; scale directly to anchor diameter & rim height.
                let sx = a.scale[0] / 1.03;
                let sy = a.scale[1];
                let sz = a.scale[2] / 1.03;
                append_instance(scene, materials, pad, a.pos, a.yaw, [sx, sy, sz], stats);
            }
            for a in &cons.basin_pads {
                let sx = a.scale[0] / 1.03;
                let sy = a.scale[1];
                let sz = a.scale[2] / 1.03;
                append_instance(scene, materials, pad, a.pos, a.yaw, [sx, sy, sz], stats);
            }
        }

        // Floating multi-petal tropical water-lily blossoms (West Wing pool & Palm Dome basin)
        if let Some(flower) = &self.victoria_flower {
            for a in &cons.lily_flowers {
                append_instance(scene, materials, flower, a.pos, a.yaw, a.scale, stats);
            }
        }

        // Victorian cast-iron & slatted-redwood visitor benches (Vestibule & East Wing alcoves)
        if let Some(bench) = &self.victorian_bench {
            for a in &cons.benches {
                append_instance(scene, materials, bench, a.pos, a.yaw, a.scale, stats);
            }
        }

        // Lived-in brass watering standpipes, coiled hoses, copper cans, grates & plaques
        if let Some(clutter) = &self.watering_clutter {
            for a in &cons.watering_clutter {
                append_instance(scene, materials, clutter, a.pos, a.yaw, a.scale, stats);
            }
        }

        // East Wing staging benches: Cycles-baked terracotta orchids (`seed % 4 == 2`)
        if let Some(orchid) = &self.orchid_hero {
            for a in &cons.east_orchid_pots {
                let s = [a.scale[0] * 0.90, a.scale[1] * 0.92, a.scale[2] * 0.90];
                append_instance(scene, materials, orchid, a.pos, a.yaw, s, stats);
            }
        }

        // East Wing staging benches: Poly Haven CC0 potted plants, clay pots, trays & gardener tools
        if (self.suppression_mask & slots::SUPPRESS_EAST_CC0_POTS) != 0 {
            self.append_east_cc0_pots(scene, materials, &cons.east_cc0_pots, stats);
        }

        // West Wing foreground volcanic rockery: scanned mossy boulders (`rock_moss_set_02`)
        if !self.mossy_boulders.is_empty() {
            for (idx, a) in cons.west_boulders.iter().enumerate() {
                let rock = &self.mossy_boulders[idx % self.mossy_boulders.len()];
                let dim = rock.mesh.dimensions();
                let sx = (a.scale[0] / dim[0].max(0.2) as f64).clamp(0.28, 0.56);
                let sy = (a.scale[1] / dim[1].max(0.2) as f64).clamp(0.32, 0.65);
                let sz = (a.scale[2] / dim[2].max(0.2) as f64).clamp(0.28, 0.56);
                append_instance(scene, materials, rock, a.pos, a.yaw, [sx, sy, sz], stats);
            }
        }

        // West Wing cloud-forest foreground fern clusters (Blender highland ferns + Poly Haven `fern_02`)
        for (idx, a) in cons.west_ferns.iter().enumerate() {
            if !self.ferns.is_empty() && (idx % 2 == 1 || self.highland_fern.is_none()) {
                let fern = &self.ferns[idx % self.ferns.len()];
                let sc = a.scale[0] * 0.85;
                append_instance(scene, materials, fern, a.pos, a.yaw, [sc, sc, sc], stats);
            } else if let Some(hero_fern) = &self.highland_fern {
                let sc = a.scale[0] * 0.68;
                append_instance(scene, materials, hero_fern, a.pos, a.yaw, [sc, sc, sc], stats);
            }
        }

        // South Entry Vestibule symmetrical foreground planters
        if let Some(large_plant) = &self.potted_tropical_large {
            for (idx, a) in cons.vestibule_planters.iter().enumerate() {
                if idx % 2 == 0 || self.planter_box.is_none() || self.calathea.is_empty() {
                    append_instance(scene, materials, large_plant, a.pos, a.yaw, [0.92, 0.92, 0.92], stats);
                } else if let Some(pbox) = &self.planter_box {
                    append_instance(scene, materials, pbox, a.pos, a.yaw, [0.85, 0.85, 0.85], stats);
                    let cal = &self.calathea[idx % self.calathea.len()];
                    let plant_pos = [a.pos[0], a.pos[1] + 0.30, a.pos[2]];
                    append_instance(scene, materials, cal, plant_pos, a.yaw + 0.4, [1.05, 1.05, 1.05], stats);
                }
            }
        }

        // Central Palm Dome foreground planter bed accents behind stone curbs
        for (idx, a) in cons.dome_planter_accents.iter().enumerate() {
            match idx % 4 {
                0 if !self.anthurium.is_empty() => {
                    let p = &self.anthurium[idx % self.anthurium.len()];
                    append_instance(scene, materials, p, a.pos, a.yaw, [1.28, 1.32, 1.28], stats);
                }
                1 if !self.calathea.is_empty() => {
                    let p = &self.calathea[idx % self.calathea.len()];
                    append_instance(scene, materials, p, a.pos, a.yaw, [1.32, 1.36, 1.32], stats);
                }
                2 if !self.ferns.is_empty() => {
                    let p = &self.ferns[idx % self.ferns.len()];
                    append_instance(scene, materials, p, a.pos, a.yaw, [1.25, 1.28, 1.25], stats);
                }
                _ => {
                    if let Some(hf) = &self.highland_fern {
                        append_instance(scene, materials, hf, a.pos, a.yaw, [1.08, 1.10, 1.08], stats);
                    }
                }
            }
        }
    }

    fn append_east_cc0_pots(
        &self,
        scene: &mut Scene,
        materials: &MaterialTable,
        anchors: &[PlacementAnchor],
        stats: &mut AppendStats,
    ) {
        let Some(pot) = &self.terracotta_pot else {
            return;
        };
        let Some(succulent) = &self.potted_succulent else {
            return;
        };

        for (idx, a) in anchors.iter().enumerate() {
            // Sprinkle 3 authentic lived-in conservatory watering/propagation props across the benches
            if idx == 4 {
                if let Some(can) = &self.watering_can {
                    append_instance(scene, materials, can, a.pos, a.yaw, [1.0, 1.0, 1.0], stats);
                    continue;
                }
            } else if idx == 19 {
                if let Some(tr) = &self.trowel {
                    append_instance(scene, materials, tr, a.pos, a.yaw, [1.15, 1.15, 1.15], stats);
                    continue;
                }
            } else if idx == 33 {
                if let Some(tray) = &self.seedling_tray {
                    append_instance(scene, materials, tray, a.pos, a.yaw, [1.25, 1.25, 1.25], stats);
                    continue;
                }
            }

            // Trim Victorian clay pot scale (~17..21 cm tall) so it matches `orchid_hero`
            // and never overwhelms the potted specimen; seat foliage right at the upper soil line
            // (0.188 / 0.222 m rim height) with tall, lush canopies rising 25..42 cm above the rim.
            let pot_sc = [
                (a.scale[0] * 0.84).clamp(0.74, 0.92),
                (a.scale[1] * 0.82).clamp(0.72, 0.88),
                (a.scale[2] * 0.84).clamp(0.74, 0.92),
            ];
            let soil_pos = [a.pos[0], a.pos[1] + 0.188 * pot_sc[1], a.pos[2]];

            match a.variant {
                // Variant 0: lacy cascading ferns in weathered clay pots (+ occasional propagation tray)
                0 => {
                    if idx % 9 == 0
                        && let Some(tray) = &self.seedling_tray
                    {
                        append_instance(scene, materials, tray, a.pos, a.yaw, [1.20, 1.20, 1.20], stats);
                    } else if idx % 4 == 2
                        && let Some(hf) = &self.highland_fern
                    {
                        append_instance(scene, materials, pot, a.pos, a.yaw, pot_sc, stats);
                        let dim = hf.mesh.dimensions();
                        let sc = (0.38 * pot_sc[1] / dim[1].max(0.22) as f64).clamp(0.42, 0.72);
                        append_instance(scene, materials, hf, soil_pos, a.yaw + 0.4, [sc, sc * 1.08, sc], stats);
                    } else {
                        append_instance(scene, materials, pot, a.pos, a.yaw, pot_sc, stats);
                        if !self.ferns.is_empty() {
                            let fern = &self.ferns[idx % self.ferns.len()];
                            let dim = fern.mesh.dimensions();
                            let target_h = 0.36 * pot_sc[1];
                            let sc = (target_h / dim[1].max(0.20) as f64).clamp(0.78, 1.28);
                            append_instance(scene, materials, fern, soil_pos, a.yaw + 0.6, [sc * 0.88, sc * 1.12, sc * 0.88], stats);
                        }
                    }
                }
                // Variant 1: potted white-glazed Aloe/succulent OR lush Calathea in weathered clay pot
                1 => {
                    if idx % 3 == 0 || self.calathea.is_empty() {
                        let s = 1.48 * a.scale[0].clamp(0.84, 1.16);
                        append_instance(scene, materials, succulent, a.pos, a.yaw, [s, s, s], stats);
                    } else {
                        append_instance(scene, materials, pot, a.pos, a.yaw, pot_sc, stats);
                        let cal = &self.calathea[idx % self.calathea.len()];
                        let dim = cal.mesh.dimensions();
                        let target_h = 0.40 * pot_sc[1];
                        let sc = (target_h / dim[1].max(0.22) as f64).clamp(0.95, 1.45);
                        append_instance(scene, materials, cal, soil_pos, a.yaw + 0.3, [sc * 0.92, sc * 1.08, sc * 0.92], stats);
                    }
                }
                // Variant 3 (and fallback): bushy tropical shrub, Anthurium, or Calathea showcase pots
                _ => {
                    if idx % 5 == 2
                        && let Some(big) = &self.potted_tropical_large
                    {
                        let s = (0.58 * a.scale[0]).clamp(0.54, 0.68);
                        append_instance(scene, materials, big, a.pos, a.yaw, [s, s, s], stats);
                    } else if !self.anthurium.is_empty() && (idx % 2 == 0 || self.calathea.is_empty()) {
                        append_instance(scene, materials, pot, a.pos, a.yaw, pot_sc, stats);
                        let anth = &self.anthurium[idx % self.anthurium.len()];
                        let dim = anth.mesh.dimensions();
                        let target_h = 0.42 * pot_sc[1];
                        let sc = (target_h / dim[1].max(0.24) as f64).clamp(0.85, 1.38);
                        append_instance(scene, materials, anth, soil_pos, a.yaw + 0.5, [sc * 0.85, sc * 1.10, sc * 0.85], stats);
                    } else if !self.calathea.is_empty() {
                        append_instance(scene, materials, pot, a.pos, a.yaw, pot_sc, stats);
                        let cal = &self.calathea[idx % self.calathea.len()];
                        let dim = cal.mesh.dimensions();
                        let target_h = 0.42 * pot_sc[1];
                        let sc = (target_h / dim[1].max(0.22) as f64).clamp(0.95, 1.45);
                        append_instance(scene, materials, cal, soil_pos, a.yaw + 0.8, [sc * 0.92, sc * 1.08, sc * 0.92], stats);
                    } else {
                        let s = 1.44 * a.scale[0].clamp(0.84, 1.16);
                        append_instance(scene, materials, succulent, a.pos, a.yaw, [s, s, s], stats);
                    }
                }
            }
        }
    }

    fn append_windmill(
        &self,
        scene: &mut Scene,
        materials: &MaterialTable,
        wm: &WindmillAnchor,
        stats: &mut AppendStats,
    ) {
        if let Some(gear) = &self.windmill_gear {
            // Hero gear is authored to exact Dutch `r_gear = 1.24 m`; Murphy scales XZ by `1.10 / 1.24`.
            let xz = wm.gear_radius_m / 1.24;
            append_instance(scene, materials, gear, wm.gear_pos, wm.door_yaw, [xz, 1.0, xz], stats);
        }
        if let Some(collar) = &self.windmill_collar {
            for (k, &pos) in wm.collar_positions.iter().enumerate() {
                let yaw = wm.door_yaw + k as f64 * std::f64::consts::FRAC_PI_4;
                append_instance(scene, materials, collar, pos, yaw, [1.0, 1.0, 1.0], stats);
            }
        }
        // Lived-in historic millwright floor props tucked neatly against west masonry wall
        for a in &wm.floor_props {
            match a.variant {
                0 => {
                    if let Some(barrel) = &self.oak_barrel {
                        append_instance(scene, materials, barrel, a.pos, a.yaw, [0.92, 0.92, 0.92], stats);
                    }
                    if let Some(spade) = &self.spade {
                        let (sn, cs) = wm.door_yaw.sin_cos();
                        let sp_pos = [a.pos[0] + cs * 0.48 - sn * 0.12, a.pos[1], a.pos[2] - sn * 0.48 + cs * 0.12];
                        append_instance(scene, materials, spade, sp_pos, wm.door_yaw + 0.35, [0.95, 0.95, 0.95], stats);
                    }
                }
                _ => {
                    if let Some(bucket) = &self.wooden_bucket {
                        append_instance(scene, materials, bucket, a.pos, a.yaw, [0.95, 0.95, 0.95], stats);
                    }
                }
            }
        }
    }

    fn append_outdoor(
        &self,
        scene: &mut Scene,
        materials: &MaterialTable,
        out: &OutdoorAaaAnchors,
        stats: &mut AppendStats,
    ) {
        if !self.mossy_boulders.is_empty() {
            for a in &out.boulders {
                let rock = &self.mossy_boulders[a.variant as usize % self.mossy_boulders.len()];
                append_instance(scene, materials, rock, a.pos, a.yaw, a.scale, stats);
            }
        }
        if !self.fallen_branches.is_empty() {
            for a in &out.branches {
                let br = &self.fallen_branches[a.variant as usize % self.fallen_branches.len()];
                append_instance(scene, materials, br, a.pos, a.yaw, a.scale, stats);
            }
        }
        if let Some(bench) = &self.rustic_bench {
            for a in &out.benches {
                append_instance(scene, materials, bench, a.pos, a.yaw, a.scale, stats);
            }
        }
    }
}

fn append_instance(
    scene: &mut Scene,
    materials: &MaterialTable,
    asset: &LoadedAsset,
    pos: [f64; 3],
    yaw: f64,
    scale: [f64; 3],
    stats: &mut AppendStats,
) {
    let mesh = &asset.mesh;
    if mesh.positions.is_empty() || mesh.parts.is_empty() {
        return;
    }

    let (sn, cs) = (yaw.sin() as f32, yaw.cos() as f32);
    let (sx, sy, sz) = (scale[0] as f32, scale[1] as f32, scale[2] as f32);
    // Right-handed Y-up rotation R_y(yaw) * diag(sx, sy, sz) matching Conservatory `Site` & `WindmillFrame`.
    let lin = Mat3::from_cols(
        Vec3::new(cs * sx, 0.0, -sn * sx),
        Vec3::new(0.0, sy, 0.0),
        Vec3::new(sn * sz, 0.0, cs * sz),
    );
    let nmat = lin.inverse().transpose();
    let tx = pos[0] as f32;
    let ty = pos[1] as f32;
    let tz = pos[2] as f32;

    let first_object = scene.objects.len();
    let base_vertex = scene.vertices.len();
    let n_verts = mesh.positions.len();

    // Mark vertices belonging to F_UV0_MAPS parts so only they pack f16x2 UV0 into Vertex.color.
    let mut uv_mask = vec![false; n_verts];
    for part in &mesh.parts {
        let mat_idx = asset.materials[part.material as usize] as usize;
        if materials.gpu[mat_idx].flags & F_UV0_MAPS != 0 {
            let start = part.first_index as usize;
            let end = start + part.index_count as usize;
            for &vi in &mesh.indices[start..end] {
                if let Some(slot) = uv_mask.get_mut(vi as usize) {
                    *slot = true;
                }
            }
        }
    }

    let mut world_pos = Vec::with_capacity(n_verts);
    let mut world_nrm = Vec::with_capacity(n_verts);
    let mut colors = Vec::with_capacity(n_verts);
    for vi in 0..n_verts {
        let lp = Vec3::from(mesh.positions[vi]);
        let wp = lin * lp + Vec3::new(tx, ty, tz);
        let wn = (nmat * Vec3::from(mesh.normals[vi])).normalize_or(Vec3::Y);
        let col = if uv_mask[vi] {
            pack_uv0_f16(mesh.uvs[vi])
        } else {
            0xffff_ffff
        };
        world_pos.push(wp);
        world_nrm.push(wn);
        colors.push(col);
        scene.vertices.push(Vertex {
            pos: wp.to_array(),
            color: col,
            normal: pack_normal(wn),
        });
    }

    // If any part is double-sided (e.g. alpha-cutout fern/calathea/anthurium cards),
    // append inverted-normal back-face vertices once so hardware backface culling renders both sides.
    let any_double = mesh
        .parts
        .iter()
        .any(|p| asset.double_sided[p.material as usize]);
    let back_offset = if any_double {
        let off = n_verts as u32;
        for vi in 0..n_verts {
            scene.vertices.push(Vertex {
                pos: world_pos[vi].to_array(),
                color: colors[vi],
                normal: pack_normal(-world_nrm[vi]),
            });
        }
        Some(off)
    } else {
        None
    };

    for part in &mesh.parts {
        let first_index = scene.indices.len() as u32;
        let start = part.first_index as usize;
        let end = start + part.index_count as usize;
        let slice = &mesh.indices[start..end];
        let mut lo = Vec3::splat(f32::INFINITY);
        let mut hi = -lo;
        for &vi in slice {
            let p = world_pos[vi as usize];
            lo = lo.min(p);
            hi = hi.max(p);
        }
        scene.indices.extend_from_slice(slice);

        let double_sided = asset.double_sided[part.material as usize];
        if double_sided && let Some(off) = back_offset {
            for tri in slice.chunks_exact(3) {
                scene.indices.push(tri[0] + off);
                scene.indices.push(tri[2] + off);
                scene.indices.push(tri[1] + off);
            }
        }

        let index_count = scene.indices.len() as u32 - first_index;
        let mat_idx = asset.materials[part.material as usize];
        let mut obj = GpuObject::new(
            ObjectKind::Landmark,
            lo.to_array(),
            hi.to_array(),
            first_index,
            index_count,
            base_vertex as i32,
        );
        obj.material = mat_idx;
        if materials.gpu[mat_idx as usize].is_blend() {
            obj.kind |= BLEND_BIT;
        }
        scene.objects.push(obj);
        stats.triangles += index_count as usize / 3;
    }
    if let Some(asset) = &asset.plant {
        stats.plants.push(motion::Candidate {
            asset: asset.clone(), root: Vec3::new(tx, ty, tz),
            rows: first_object..scene.objects.len(), vertices: base_vertex..scene.vertices.len(),
        });
    }
    stats.instances += 1;
}

#[cfg(test)]
mod tests {
    use super::*;
    use eo_assets::park_models::DecodedImage;

    fn synthetic_asset(alpha_mode: AlphaMode, double_sided: bool) -> ParkAssetMesh {
        let mut mat = ParkAssetMaterial {
            name: "leaf".into(),
            base_color: [1.0, 1.0, 1.0, 1.0],
            metallic: 0.0,
            roughness: 0.45,
            emissive: [0.0; 3],
            emissive_strength: 1.0,
            alpha_mode,
            alpha_cutoff: 0.5,
            double_sided,
            albedo: Some(DecodedImage {
                width: 4,
                height: 4,
                rgba: flat_rgba([90, 160, 70, 255], 4),
            }),
            normal: Some(DecodedImage {
                width: 4,
                height: 4,
                rgba: flat_rgba([128, 128, 255, 255], 4),
            }),
            orm: Some(DecodedImage {
                width: 4,
                height: 4,
                rgba: flat_rgba([255, 115, 0, 255], 4),
            }),
        };
        if alpha_mode == AlphaMode::Mask {
            if let Some(alb) = mat.albedo.as_mut() {
                alb.rgba[3] = 0; // 1 transparent pixel to exercise dilation
            }
        }
        ParkAssetMesh {
            positions: vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            normals: vec![[0.0, 0.0, 1.0]; 3],
            uvs: vec![[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]],
            indices: vec![0, 1, 2],
            parts: vec![park_models::ParkAssetPart {
                material: 0,
                first_index: 0,
                index_count: 3,
                min: [0.0, 0.0, 0.0],
                max: [1.0, 1.0, 0.0],
            }],
            materials: vec![mat],
            min: [0.0, 0.0, 0.0],
            max: [1.0, 1.0, 0.0],
            missing_uv_primitives: 0,
        }
    }

    #[test]
    fn park_aaa_glass_and_metallic_tags_bind_global_shader_flags() {
        let mut table = MaterialTable::new();
        let mut cooker = MaterialCooker::new(&mut table);

        let mut glass_mesh = synthetic_asset(AlphaMode::Blend, false);
        glass_mesh.materials[0].name = "conservatory_pane:glass".into();
        glass_mesh.materials[0].base_color[3] = 0.28;
        glass_mesh.materials[0].roughness = 0.06;
        let glass_asset = cooker.cook_mesh("test/glass", glass_mesh, false);

        let mut metal_mesh = synthetic_asset(AlphaMode::Opaque, false);
        metal_mesh.materials[0].name = "finial:metallic".into();
        metal_mesh.materials[0].metallic = 0.0;
        metal_mesh.materials[0].orm = None;
        let metal_asset = cooker.cook_mesh("test/metal", metal_mesh, false);
        drop(cooker);

        let g = table.gpu[glass_asset.materials[0] as usize];
        assert_eq!(g.flags, F_UV0_MAPS | F_BLEND | F_GLASS);
        assert!((g.thin_absorption - 0.06).abs() < 1e-6);

        let m = table.gpu[metal_asset.materials[0] as usize];
        assert!(m.params[1] >= 0.85, ":metallic tag binds bare-metal reflectance when ORM is absent");
    }

    #[test]
    fn double_sided_mask_material_sets_alpha_mask_flag_and_emits_both_windings() {
        let mut table = MaterialTable::new();
        let mut cooker = MaterialCooker::new(&mut table);
        let asset = cooker.cook_mesh("test/fern", synthetic_asset(AlphaMode::Mask, true), false);
        assert_eq!(cooker.texture_maps.len(), 1);
        // Closed opaque solid mesh with Poly Haven `doubleSided: true` stays single-sided when thin_sheet=false.
        let solid = cooker.cook_mesh("test/rock", synthetic_asset(AlphaMode::Opaque, true), false);
        assert!(!solid.double_sided[0], "solid closed opaque mesh avoids 2x triangle duplication");

        let mat_id = asset.materials[0] as usize;
        assert_eq!(table.gpu[mat_id].flags, F_UV0_MAPS | F_ALPHA_MASK);
        assert!((table.gpu[mat_id].base[3] - 0.5).abs() < 1e-6);

        let mut scene = Scene {
            vertices: Vec::new(),
            indices: Vec::new(),
            objects: Vec::new(),
            stats: Default::default(),
            world_min: [0.0; 3],
            world_max: [0.0; 3],
        };
        let mut stats = AppendStats::default();
        append_instance(&mut scene, &table, &asset, [10.0, 2.0, -5.0], 0.0, [1.0, 1.0, 1.0], &mut stats);
        assert_eq!(stats.instances, 1);
        assert_eq!(stats.triangles, 2, "alpha-mask foliage triangle duplicates with reversed winding");
        assert_eq!(scene.vertices.len(), 6);
        assert_eq!(scene.objects.len(), 1);
        assert_eq!(scene.objects[0].kind, ObjectKind::Landmark as u32);
    }

    #[test]
    fn layer_binding_rebases_only_park_aaa_materials_and_deduplicates_textures() {
        let mut table = MaterialTable::new();
        let mut cooker = MaterialCooker::new(&mut table);
        let a = cooker.cook_mesh("test/a", synthetic_asset(AlphaMode::Opaque, false), false);
        let b = cooker.cook_mesh("test/b", synthetic_asset(AlphaMode::Opaque, false), false);
        assert_eq!(cooker.texture_maps.len(), 1, "identical 512px textures deduplicate into 1 layer");
        assert_eq!(table.gpu[a.materials[0] as usize].layer, 0);
        assert_eq!(table.gpu[b.materials[0] as usize].layer, 0);

        ParkAaaAssets::bind_texture_layers(&mut table, 42);
        assert_eq!(table.gpu[a.materials[0] as usize].layer, 42);
        assert_eq!(table.gpu[b.materials[0] as usize].layer, 42);
        assert_eq!(table.gpu[0].layer, -1, "vertex-colour material stays untouched");
    }

    #[test]
    fn nonexistent_cc0_root_loads_committed_heroes_and_preserves_cc0_procedural_fallbacks() {
        let paths = eo_data::DataPaths::discover().expect("repo");
        let mut table = MaterialTable::new();
        let loaded = ParkAaaAssets::load_with_cc0_root(
            &paths.repo_root,
            Some(Path::new("/nonexistent/park-models-missing")),
            true,
            &mut table,
        );
        assert_eq!(loaded.hero_slots, 8, "all 8 committed Blender heroes load when CC0 is missing");
        assert_eq!(loaded.cc0_slots, 0, "no CC0 slots load from nonexistent root");

        let mask = loaded.suppression_mask();
        assert_ne!(mask & slots::SUPPRESS_VICTORIA_PADS, 0);
        assert_ne!(mask & slots::SUPPRESS_LILY_FLOWERS, 0);
        assert_ne!(mask & slots::SUPPRESS_EAST_ORCHID_POTS, 0);
        assert_ne!(mask & slots::SUPPRESS_VICTORIAN_BENCHES, 0);
        assert_ne!(mask & slots::SUPPRESS_WATERING_CLUTTER, 0);
        assert_ne!(mask & slots::SUPPRESS_WINDMILL_GEAR, 0);
        assert_ne!(mask & slots::SUPPRESS_WINDMILL_COLLARS, 0);
        // External CC0 procedural slots MUST stay unsuppressed for clean fallback!
        assert_eq!(mask & slots::SUPPRESS_EAST_CC0_POTS, 0);
        assert_eq!(mask & slots::SUPPRESS_WEST_ROCKERY_FRONT, 0);
        assert_eq!(mask & slots::SUPPRESS_VESTIBULE_PLANTERS, 0);
    }

    #[test]
    #[ignore = "requires the installed park-models pack"]
    fn nanite_cutout_installed_fern_keeps_both_faces_texture_and_all_source_indices() {
        use eo_render::{cluster_geometry as geometry, landmarks::LandmarkStatic};

        let paths = eo_data::DataPaths::discover().expect("repo");
        let root = park_models::root().expect("installed park-models pack");
        assert!(park_models::asset_available(&root, "woodland_fern_cluster"));
        let mut table = MaterialTable::new();
        let mut assets = ParkAaaAssets::load_with_cc0_root(
            &paths.repo_root, Some(&root), true, &mut table,
        );
        assert!(!assets.ferns.is_empty());
        let maps = assets.take_texture_maps();
        ParkAaaAssets::bind_texture_layers(&mut table, 7);
        let mut scene = Scene {
            vertices: Vec::new(), indices: Vec::new(), objects: Vec::new(),
            stats: Default::default(), world_min: [0.; 3], world_max: [256.; 3],
        };
        // The west wing alternates the committed hero with a scanned variant.
        let mut anchors = ConservatoryAnchors::default();
        for x in [127., 129.] {
            anchors.west_ferns.push(PlacementAnchor {
                pos: [x, 2., 128.], yaw: 0., scale: [1.; 3], variant: 0,
            });
        }
        let placements = assets.append(&mut scene, &table, Some(&anchors), &[], None);
        let mut registered = LandmarkStatic::default();
        registered.register_rigid_prefix(0..scene.objects.len());
        let select = |s: &Scene, enabled, limit, placements, moving: &[std::ops::Range<u32>]| {
            let mut features = eo_render::look::shader_features();
            features.park_aaa = enabled;
            eo_render::look::with_shader_features(features, || {
                crate::cluster_scene::static_candidates(
                    s, [128.; 2], limit, Some(&table.gpu), placements, moving,
                )
            })
        };
        let limit = Some(scene.indices.len());
        let ids = select(&scene, true, limit, Some(&registered), &[]);
        assert!(!ids.is_empty(), "installed fern never reached camera selection");
        assert!(select(&scene, false, limit, Some(&registered), &[]).is_empty());
        assert!(select(&scene, true, None, Some(&registered), &[]).is_empty());
        assert!(select(&scene, true, limit, None, &[]).is_empty());
        assert!(select(&scene, true, Some(1), Some(&registered), &[]).is_empty());
        let mut features = eo_render::look::shader_features();
        features.park_aaa = true;
        let distant = eo_render::look::with_shader_features(features, || {
            crate::cluster_scene::static_candidates(
                &scene, [228., 128.], limit, Some(&table.gpu), Some(&registered), &[],
            )
        });
        assert!(distant.is_empty());
        let cook = |s: &Scene, mapped: &[u32]| geometry::cook_camera_scene(
            &s.vertices, &s.indices, &s.objects, &ids, None, mapped, true, &table, true,
        ).unwrap();
        let mesh = cook(&scene, &ids);
        assert_eq!(mesh.object_ids, ids);
        assert!(mesh.page_report.nanite_lod);
        assert!(mesh.pages.is_empty());
        assert!(cook(&scene, &[]).object_ids.is_empty());
        for &id in &ids {
            let o = scene.objects[id as usize];
            assert_eq!(o.lod_role, eo_render::scene::LOD_PARK_AAA);
            let material = table.gpu[o.material as usize];
            assert_eq!(material.flags, F_UV0_MAPS | F_ALPHA_MASK);
            let map = &maps[(material.layer - 7) as usize];
            let opaque = |rgba: &[u8]| rgba[3] as f32 / 255. >= material.base[3];
            assert!(map.albedo.chunks_exact(4).any(opaque));
            assert!(map.albedo.chunks_exact(4).any(|rgba| !opaque(rgba)));
            let first = o.first_index as usize;
            let source = &scene.indices[first..first + o.index_count as usize];
            assert!(source.len() > 3 * geometry::CLUSTER_TRIANGLES);
            let mut replay = Vec::new();
            for leaf in mesh.clusters.iter().filter(|leaf| leaf.object_id == id) {
                assert_eq!(leaf.page, geometry::MISSING);
                assert_eq!((leaf.parent, leaf.children, leaf.fine_count), (0, 0, 0));
                let words = leaf.coarse_count as usize / 3;
                assert!((1..=geometry::CLUSTER_TRIANGLES).contains(&words));
                for &offset in &mesh.coarse_indices[leaf.coarse_first as usize..][..words] {
                    assert_eq!(offset as usize, replay.len());
                    replay.extend_from_slice(&source[offset as usize..][..3]);
                }
            }
            assert_eq!(replay, source);
            let (front, back) = source.split_at(source.len() / 2);
            for (a, b) in front.chunks_exact(3).zip(back.chunks_exact(3)) {
                let corner = |v: u32| scene.vertices[v.checked_add_signed(o.base_vertex).unwrap() as usize];
                for (i, j) in [(0, 0), (1, 2), (2, 1)] {
                    let (v, w) = (corner(a[i]), corner(b[j]));
                    assert_eq!((v.pos, v.color), (w.pos, w.color));
                }
            }
            eprintln!("registered fern object {id} material {} layer {} triangles {}",
                o.material, material.layer, source.len() / 3);
        }
        // The installed importer must retain the same masked geometry
        // when the editor may enable motion after the initial cook.
        let plants = placements.plants(&mut scene, &table);
        assert!(!plants.is_empty(), "no editable masked leaf spans");
        let writes = plants.iter().map(|p| p.range()).collect::<Vec<_>>();
        let mut live = geometry::submission::animated::Cutouts::default();
        live.hinges.extend(plants.iter().map(|p| p.hinge()));
        let selected = eo_render::look::with_shader_features(features, || {
            crate::cluster_scene::camera_candidates(&scene, [128.; 2], limit,
                Some(&table.gpu), Some(&registered), &writes, &mut live)
        });
        assert_eq!(selected.len(), ids.len());
        assert!(ids.iter().all(|id| selected.contains(id) && live.owns(*id)));
        let mut posed = cook(&scene, &ids);
        assert!(live.install(&mut posed));
        for p in plants.iter() {
            let hinge = p.hinge();
            for row in p.rows.clone() {
                let leaves = posed.clusters.iter().filter(|leaf| leaf.object_id == row as u32);
                let (min, max) = hinge.root_bounds().unwrap();
                assert!(leaves.clone().count() > 1);
                assert!(leaves.into_iter().all(|leaf| leaf.min == min && leaf.max == max));
            }
        }
        let first = scene.objects[ids[0] as usize];
        let v = scene.indices[first.first_index as usize].checked_add_signed(first.base_vertex).unwrap();
        assert!(!select(&scene, true, limit, Some(&registered), &[v..v + 1]).contains(&ids[0]));
        scene.vertices[v as usize].color = 0x7c00;
        assert!(!select(&scene, true, limit, Some(&registered), &[]).contains(&ids[0]));
        assert!(!cook(&scene, &ids).object_ids.contains(&ids[0]));
    }

    #[test]
    fn real_cc0_models_when_present_load_and_suppress_all_slots_cleanly() {
        let paths = eo_data::DataPaths::discover().expect("repo");
        let Some(cc0_root) = park_models::root().filter(|p| p.is_dir()) else {
            return; // Optional git-ignored external/park-models not present in this checkout.
        };
        if park_models::available(&cc0_root).is_err() {
            return;
        }
        let mut table = MaterialTable::new();
        let mut loaded = ParkAaaAssets::load_with_cc0_root(
            &paths.repo_root,
            Some(&cc0_root),
            true,
            &mut table,
        );
        assert_eq!(loaded.hero_slots, 8, "all 8 committed Blender heroes loaded");
        assert_eq!(loaded.cc0_slots, 16, "all 16 wired Poly Haven CC0 slots loaded");
        let maps = loaded.take_texture_maps();
        assert!(maps.len() >= 20 && maps.len() <= 35, "deduplicated 512px layer count: {}", maps.len());

        let mask = loaded.suppression_mask();
        for bit in [
            slots::SUPPRESS_VICTORIA_PADS,
            slots::SUPPRESS_LILY_FLOWERS,
            slots::SUPPRESS_BASIN_PADS,
            slots::SUPPRESS_EAST_ORCHID_POTS,
            slots::SUPPRESS_EAST_CC0_POTS,
            slots::SUPPRESS_VICTORIAN_BENCHES,
            slots::SUPPRESS_WATERING_CLUTTER,
            slots::SUPPRESS_WEST_FERNS,
            slots::SUPPRESS_WEST_ROCKERY_FRONT,
            slots::SUPPRESS_WINDMILL_GEAR,
            slots::SUPPRESS_WINDMILL_COLLARS,
            slots::SUPPRESS_VESTIBULE_PLANTERS,
        ] {
            assert_ne!(mask & bit, 0, "expected suppression bit {bit:#x} active when all assets loaded");
        }
    }
}
