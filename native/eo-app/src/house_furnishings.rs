//! (`--enterable-houses` + `--house-interior-detail`) Photoreal architectural interior finish
//! shell, crystal-clear transparent exterior windows with interior casings & flax Roman blinds,
//! 4K CC0 PBR-textured shipped Blender furnishings, motivated warm practical lighting, residential
//! bounce volume, and walkable furniture collision for fitted enterable houses (starting with the
//! Sunset stucco-row house on 37th Avenue).
//!
//! Architecture & furnishings render via `ObjectKind::Model` + global 4K CC0 PBR materials
//! (`structure:stucco-house:*`: `Planks010`, `Fabric030`, `plastered_wall_02`, `concrete_floor_worn_001`,
//! `concrete_wall_008`, `leafy_grass`, `blue_metal_plate`, plus verified Blender assemblies from
//! `public/assets/buildings/beaver-terrace/finishes/patina/furniture/photo/terrace.glb` and
//! `fitted-dining/window-linen.glb`), sharing global RT shadows, contact shadows, multi-bounce GI,
//! hybrid floor reflections, and the single display grade.

use std::collections::{HashMap, HashSet};
use std::path::Path;

use anyhow::{Context, Result};
use eo_assets::{AssetRef, CookedMaterial, CookedModel, KitLibrary};
use eo_player::solids::SolidBox;
use eo_render::authored::{
    F_BLEND, F_GLASS, F_THIN_GLASS, F_UV0_MAPS, GpuMaterial, MaterialTable, Uv0HeroLibrary, Uv0HeroPlacement, Uv0HeroStats,
};
use eo_render::enterable::{BasisBox, CeilingFixture, FloorMaterial, KitEntry, PlanDoor, PlanFlight, PlanRoom};
use eo_render::interior_volumes::{
    IV_MICRO_AO, IV_PARALLAX_PROBE, IV_PORTAL_BACK, IV_PORTAL_FRONT, IV_SEAL_SKY, InteriorVolume,
};
use eo_render::probe_grid::{InteriorProbe, MAX_SLOTS, SPARE_SLOTS};
use eo_render::scene::{BLEND_BIT, GpuObject, ObjectKind, Scene, Vertex};
use eo_render::shop_lights::{GpuShopLight, INTERIOR_TUBE_Y_KIND, interior_practical};
use glam::{Mat3, Mat4, Vec3};
use serde::Deserialize;

const FURNITURE_DIR: &str = "public/assets/buildings/beaver-terrace/finishes/patina/furniture/photo";
const BLIND_DIR: &str = "public/assets/buildings/beaver-terrace/finishes/patina/furniture/photo/fitted-dining";
const VEHICLE_DIR: &str = "public/assets/vehicles/fleet-v4";
pub const SUNSET_HEROES_PROVENANCE_REL: &str = "public/assets/houses/sunset-interior/sunset-interior.provenance.json";
pub const SUNSET_HEROES_MATERIAL_PREFIX: &str = "sunset-interior/";

#[derive(Deserialize)]
struct ProvenanceManifest {
    #[serde(flatten)]
    asset: AssetRef,
}

#[derive(Deserialize)]
struct FleetProvenance {
    bodies: HashMap<String, FleetBodyProv>,
}

#[derive(Deserialize)]
struct FleetBodyProv {
    lods: Vec<FleetLodProv>,
}

#[derive(Deserialize)]
struct FleetLodProv {
    file: String,
    sha256: String,
    bytes: u64,
}

/// One extracted furniture or drapery assembly in local metres (origin at XZ centre,
/// `min_y == 0` for floor pieces, `max_y == 0` for ceiling/header-hung pieces).
struct PieceMesh {
    model: CookedModel,
    size: [f32; 3],
    pivot: Vec3,
}

struct PlacedPiece {
    piece_key: &'static str,
    world_pos: Vec3,
    yaw: f32,
    scale: Vec3,
}

/// Resolved `MaterialTable` slots for the house's 4K CC0 PBR interior architecture & furnishings.
#[derive(Clone, Copy)]
struct ShellMaterials {
    oak: u32,
    furniture_oak: u32,
    upholstery: u32,
    rug: u32,
    plaster: u32,
    trim: u32,
    tile: u32,
    garage_floor: u32,
    garage_wall: u32,
    ceramic: u32,
    foliage: u32,
    concrete: u32,
    brass: u32,
    dark_metal: u32,
    lamp: u32,
    lamp_shade: u32,
    glass: u32,
    led_amber: u32,
    led_green: u32,
    led_undercab: u32,
    flame_outer: u32,
    flame_core: u32,
}

/// Contiguous vertex range in the static scene owned by an interactive house element,
/// rewritten in-place on the GPU via `renderer.write_vertices`.
#[derive(Clone, Debug)]
pub struct DynamicVertSpan {
    pub vertex_at: u32,
    pub rest: Vec<Vertex>,
}

/// Hinged interior room door built closed inside its frame.
#[derive(Clone, Debug)]
pub struct DynamicInteriorDoor {
    pub id: String,
    pub label: String,
    pub storey: usize,
    pub from: String,
    pub to: String,
    pub hinge: [f64; 3],
    pub closed_centre: [f64; 3],
    pub half: [f64; 3],
    pub closed_yaw: f64,
    pub swing_rad: f64,
    pub handle_world: [f64; 3],
    pub along_s: bool,
    pub width: f64,
    pub spans: Vec<DynamicVertSpan>,
}

/// Warm-white 2-panel interior door liner + brass lever synced to `KitDoors`'s exterior front door.
#[derive(Clone, Debug)]
pub struct DynamicFrontDoorLiner {
    pub hinge: [f64; 3],
    pub handle_world: [f64; 3],
    pub pick_min: [f64; 3],
    pub pick_max: [f64; 3],
    pub spans: Vec<DynamicVertSpan>,
}

/// Articulated 4-panel sectional steel garage door (closed vertically at rest) with top frosted lites,
/// overhead opener trolley, curved L-track kinematics, and closed Rapier barrier metadata.
#[derive(Clone, Debug)]
pub struct DynamicGarageDoor {
    pub basis: eo_kit::frame::Basis,
    pub s0: f64,
    pub s1: f64,
    pub floor_y: f64,
    pub header_y: f64,
    pub track_y: f64,
    pub curve_r: f64,
    pub w_closed: f64,
    pub panel_h: f64,
    pub travel: f64,
    pub panels: [Vec<DynamicVertSpan>; 4],
    pub trolley_spans: Vec<DynamicVertSpan>,
    pub trolley_w0: f64,
    pub barrier_centre: [f64; 3],
    pub barrier_half: [f64; 3],
    pub barrier_yaw: f64,
    pub pick_min: [f64; 3],
    pub pick_max: [f64; 3],
}

/// Physical LiftMaster-style garage wall button console (clickable / `E`) on the interior garage wall.
#[derive(Clone, Debug)]
pub struct DynamicWallButton {
    pub world_pos: [f64; 3],
    /// Unit normal pointing from the wall INTO the garage interior.
    pub out_normal: [f64; 3],
    /// Clear floor standing spot & yaw facing the button for scripted walkthroughs.
    pub stand_pos: [f64; 3],
    pub face_yaw: f64,
    pub pick_min: [f64; 3],
    pub pick_max: [f64; 3],
    pub pad_spans: Vec<DynamicVertSpan>,
    pub led_amber_span: Option<DynamicVertSpan>,
    pub led_green_span: Option<DynamicVertSpan>,
    pub led_pivot: [f32; 3],
}

/// Wall-mounted rocker light switch toggling a room's ceiling practicals and bulb glow.
#[derive(Clone, Debug)]
pub struct DynamicLightSwitch {
    pub room_id: String,
    pub label: String,
    pub world_pos: [f64; 3],
    pub pivot: [f64; 3],
    pub tilt_axis: [f64; 3],
    pub pick_min: [f64; 3],
    pub pick_max: [f64; 3],
    pub paddle_spans: Vec<DynamicVertSpan>,
    pub bulb_spans: Vec<DynamicVertSpan>,
    pub bulb_pivots: Vec<[f32; 3]>,
    pub light_indices: Vec<usize>,
}

/// Interactive credenza table lamp toggle.
#[derive(Clone, Debug)]
pub struct DynamicLamp {
    pub label: String,
    pub world_pos: [f64; 3],
    pub pick_min: [f64; 3],
    pub pick_max: [f64; 3],
    pub light_index: usize,
}

/// Interactive 1940s Sunset fireplace hearth with flickering animated flames & warm 2100K firelight.
#[derive(Clone, Debug)]
pub struct DynamicFireplace {
    pub world_pos: [f64; 3],
    pub fire_origin: [f32; 3],
    pub pick_min: [f64; 3],
    pub pick_max: [f64; 3],
    pub flame_spans: Vec<DynamicVertSpan>,
    pub ember_spans: Vec<DynamicVertSpan>,
    pub light_index: usize,
}

/// Interactive seat anchor (bouclé sofa, accent chair, dining chairs).
#[derive(Clone, Debug)]
pub struct InteractiveSeat {
    pub label: String,
    pub seat_feet: [f64; 3],
    pub stand_feet: [f64; 3],
    pub yaw: f64,
    pub pick_min: [f64; 3],
    pub pick_max: [f64; 3],
}

/// (`--doelger-blueprint`) Interactive street-facing wrought-iron entry gate (Sunset tunnel arch).
#[derive(Clone, Debug)]
pub struct DynamicEntryGate {
    pub hinge: [f64; 3],
    pub closed_centre: [f64; 3],
    pub half: [f64; 3],
    pub closed_yaw: f64,
    pub swing_rad: f64,
    pub handle_world: [f64; 3],
    pub spans: Vec<DynamicVertSpan>,
}

/// Dynamic vertex spans and interactive prop descriptors emitted by `StuccoHouseInterior::append`.
#[derive(Clone, Debug, Default)]
pub struct StuccoHouseDynamic {
    pub building: u32,
    pub front_door: Option<DynamicFrontDoorLiner>,
    pub entry_gate: Option<DynamicEntryGate>,
    pub interior_doors: Vec<DynamicInteriorDoor>,
    pub garage_door: Option<DynamicGarageDoor>,
    pub wall_button: Option<DynamicWallButton>,
    pub light_switches: Vec<DynamicLightSwitch>,
    pub lamps: Vec<DynamicLamp>,
    pub fireplace: Option<DynamicFireplace>,
    pub seats: Vec<InteractiveSeat>,
    pub garage_work_light_index: Option<usize>,
    pub base_lights: Vec<GpuShopLight>,
}

impl StuccoHouseDynamic {
    /// The same contiguous spans rewritten by HouseInteraction::upload.
    /// Static furniture can share a mesh allocation with an animated part.
    pub(crate) fn extend_motion_ranges(&self, out: &mut Vec<std::ops::Range<u32>>) {
        let mut add = |spans: &[DynamicVertSpan]| {
            for span in spans.iter().filter(|s| !s.rest.is_empty()) {
                let len = u32::try_from(span.rest.len()).unwrap_or(u32::MAX);
                out.push(span.vertex_at..span.vertex_at.saturating_add(len));
            }
        };
        if let Some(d) = &self.front_door { add(&d.spans); }
        if let Some(g) = &self.entry_gate { add(&g.spans); }
        for d in &self.interior_doors { add(&d.spans); }
        if let Some(g) = &self.garage_door {
            for panel in &g.panels { add(panel); }
            add(&g.trolley_spans);
        }
        if let Some(b) = &self.wall_button {
            add(&b.pad_spans);
            add(b.led_amber_span.as_slice());
            add(b.led_green_span.as_slice());
        }
        for s in &self.light_switches {
            add(&s.paddle_spans);
            add(&s.bulb_spans);
        }
        if let Some(f) = &self.fireplace {
            add(&f.flame_spans);
            add(&f.ember_spans);
        }
    }
}

#[derive(Clone, Debug)]
struct FireplaceMeta {
    /// Hearth firebox floor center in basis `(s, y, w)`.
    s: f64,
    y: f64,
    w: f64,
    /// Unit direction pointing out of the firebox into the living room (`ds, dw`).
    ds: f64,
    dw: f64,
    light_index: usize,
}

#[derive(Clone, Debug, Default)]
struct InteractiveMeta {
    fireplace: Option<FireplaceMeta>,
    lamps: Vec<DynamicLamp>,
    seats: Vec<InteractiveSeat>,
    garage_work_light_index: Option<usize>,
    /// Maps each index into `entry.interior.fixtures` -> its index inside `StuccoHouseInterior::lights`.
    fixture_light_indices: Vec<usize>,
    /// Placed garage occupied rectangles `[s0, s1, w0, w1]` so the wall button stays 100% clear.
    garage_occupied: Vec<[f64; 4]>,
    /// Warm 2800K architectural under-cabinet & under-shelf linear LED strips (kitchen + wet bar).
    undercab_strips: Vec<BasisBox>,
}

/// Furnished interior state for one opened enterable house.
pub struct StuccoHouseInterior {
    pub building: u32,
    entry: KitEntry,
    shell_mats: ShellMaterials,
    pieces: HashMap<&'static str, PieceMesh>,
    placed: Vec<PlacedPiece>,
    /// Sculpted Cycles-baked `F_UV0_MAPS` Blender hero furniture/architecture instances.
    hero_placements: Vec<(&'static str, Uv0HeroPlacement)>,
    /// Per piece, per GLB material index: `(resolved_material_id, srgb_vertex_color, is_blend)`.
    resolved_mats: HashMap<&'static str, Vec<(u32, u32, bool)>>,
    pub lights: Vec<GpuShopLight>,
    pub volume: Option<InteriorVolume>,
    /// Box-parallax local interior reflection probes across the house's major hero rooms.
    pub interior_probes: Vec<InteriorProbe>,
    /// Native 4K BC7/BC5 `uv4k` specs for every textured Sunset interior hero GLB material.
    uv4k_specs: Vec<crate::cc0_runtime::GlbUv4kSpec>,
    pub colliders: Vec<SolidBox>,
    interactive_meta: InteractiveMeta,
}

fn decoded_img_eq(
    a: Option<&eo_assets::park_models::DecodedImage>,
    b: Option<&eo_assets::park_models::DecodedImage>,
) -> bool {
    match (a, b) {
        (None, None) => true,
        (Some(x), Some(y)) => x.width == y.width && x.height == y.height && x.rgba == y.rgba,
        _ => false,
    }
}

/// Build native 4K BC7/BC5 `uv4k` specs for every textured (`F_UV0_MAPS`) material across all
/// verified Sunset interior hero GLBs, deduplicating identical embedded atlases within each GLB
/// (e.g. `:brass`, `:stainless`, `:chrome` sharing one metallic atlas).
pub fn sunset_hero_uv4k_specs(
    repo_root: &Path,
    hero_lib: &Uv0HeroLibrary,
    materials: &MaterialTable,
) -> Vec<crate::cc0_runtime::GlbUv4kSpec> {
    hero_uv4k_specs(repo_root, SUNSET_HEROES_PROVENANCE_REL, "sunset", hero_lib, materials)
}

/// The same for any library loaded from `provenance_rel`; `stem` names its cache files.
pub fn hero_uv4k_specs(
    repo_root: &Path,
    provenance_rel: &str,
    stem: &str,
    hero_lib: &Uv0HeroLibrary,
    materials: &MaterialTable,
) -> Vec<crate::cc0_runtime::GlbUv4kSpec> {
    let prov_path = repo_root.join(provenance_rel);
    let Ok(bytes) = std::fs::read(&prov_path) else {
        return Vec::new();
    };
    let Ok(parsed) = serde_json::from_slice::<serde_json::Value>(&bytes) else {
        return Vec::new();
    };
    let Some(entries) = parsed.get("assets").and_then(|v| v.as_object()) else {
        return Vec::new();
    };
    let mut keys: Vec<&String> = entries.keys().collect();
    keys.sort();
    let mut specs = Vec::new();
    for key in keys {
        let Some(asset) = hero_lib.get(key) else {
            continue;
        };
        let entry = &entries[key];
        let Some(rel) = entry.get("path").and_then(|v| v.as_str()) else { continue };
        let Some(sha) = entry.get("sha256").and_then(|v| v.as_str()) else { continue };
        let Some(len) = entry.get("bytes").and_then(|v| v.as_u64()) else { continue };
        let Some(glb_path) = eo_data::external::HOUSEHOLD_ITEMS.file(repo_root, rel) else { continue };
        let mats = &asset.mesh.materials;
        for (idx, (mat, &mat_id)) in mats.iter().zip(&asset.materials).enumerate() {
            let Some(gpu) = materials.gpu.get(mat_id as usize) else { continue };
            // (a part file may leave the pictures to the file it shares the material with)
            if gpu.flags & F_UV0_MAPS == 0 || (mat.albedo.is_none() && mat.normal.is_none() && mat.orm.is_none()) {
                continue;
            }
            let material_key = materials
                .names
                .get(mat_id as usize)
                .cloned()
                .unwrap_or_else(|| format!("{stem}/{key}/{idx}/{}", mat.name));
            let has_alpha = mat.alpha_mode != eo_assets::glb::AlphaMode::Opaque;
            let mat_r = (mat.roughness.clamp(0.04, 1.0) * 255.0).round() as u8;
            let mat_m = (mat.metallic.clamp(0.0, 1.0) * 255.0).round() as u8;
            let canon_idx = (0..idx)
                .find(|&prev| {
                    let pm = &mats[prev];
                    let prev_has_map = pm.albedo.is_some() || pm.normal.is_some() || pm.orm.is_some();
                    if !prev_has_map || pm.alpha_mode != mat.alpha_mode {
                        return false;
                    }
                    let same_maps = decoded_img_eq(pm.albedo.as_ref(), mat.albedo.as_ref())
                        && decoded_img_eq(pm.normal.as_ref(), mat.normal.as_ref())
                        && decoded_img_eq(pm.orm.as_ref(), mat.orm.as_ref());
                    if !same_maps {
                        return false;
                    }
                    if mat.orm.is_none() {
                        let pr = (pm.roughness.clamp(0.04, 1.0) * 255.0).round() as u8;
                        let pmet = (pm.metallic.clamp(0.0, 1.0) * 255.0).round() as u8;
                        pr == mat_r && pmet == mat_m
                    } else {
                        true
                    }
                })
                .unwrap_or(idx);
            specs.push(crate::cc0_runtime::GlbUv4kSpec {
                material_key,
                glb_path: glb_path.clone(),
                glb_bytes: len,
                glb_sha256: sha.to_string(),
                material_index: idx,
                content_digest: format!("{sha}|slot{canon_idx}|a{}{}", u8::from(has_alpha), eo_render::indoor_finish::paint_recipe(mat)),
                cache_id: format!("{stem}-{key}-s{canon_idx}"),
                has_alpha,
            });
        }
    }
    specs
}

const PIECE_KEYS: &[&str] = &[
    "upholstered-sofa",
    "sitting-room-rug",
    "coffee-table",
    "clothbound-book",
    "sitting-room-coffee-cup",
    "stocked-bookcase",
    "living-plant",
    "framed-coastal-print",
    "oak-dining-table",
    "painted-fruit-bowl",
    "dining-chair",
    "oak-sideboard",
    "dining-pendant",
    "oven-range",
    "range-hood",
    "enamel-refrigerator",
    "double-bed",
    "bedside-table",
    "bedside-lamp",
    "workroom-desk",
    "workroom-chair",
    "bathtub",
    "washstand",
    "potted-plant",
    "kitchen-plant",
];

fn pack_srgb(rgb: u32) -> u32 {
    let r = (rgb >> 16) & 255;
    let g = (rgb >> 8) & 255;
    let b = rgb & 255;
    r | (g << 8) | (b << 16) | 0xff00_0000
}

fn linear_to_packed_srgb(rgba: [f32; 4]) -> u32 {
    let ch = |v: f32| (v.clamp(0.0, 1.0).powf(1.0 / 2.2) * 255.0).round().clamp(0.0, 255.0) as u32;
    ch(rgba[0]) | (ch(rgba[1]) << 8) | (ch(rgba[2]) << 16) | 0xff00_0000
}

fn shell_material(
    materials: &mut MaterialTable,
    key: &str,
    roughness: f32,
    metallic: f32,
    emissive: [f32; 3],
) -> u32 {
    let mut gm = GpuMaterial::vertex_colour();
    gm.params = [roughness, metallic, 0.9, 1.0];
    gm.emissive = [emissive[0], emissive[1], emissive[2], 0.0];
    materials.named(key, gm)
}

fn glass_material(materials: &mut MaterialTable) -> u32 {
    let gm = GpuMaterial {
        base: [0.88, 0.94, 0.97, 0.06],
        emissive: [0.0, 0.0, 0.0, 0.45], // subtle architectural glass clearcoat Fresnel
        params: [0.02, 0.0, 0.0, 1.0],
        layer: -1,
        flags: F_GLASS | F_THIN_GLASS | F_BLEND,
        rough_flatten: 0.0,
        thin_absorption: 0.02,
    };
    materials.named("stucco-house/clear-window-glass", gm)
}

/// Map a GLB furniture/drapery material onto a real 4K CC0 PBR `structure:stucco-house:*` material
/// while preserving its exact authored linear color via sRGB vertex color (zero flat plastic!).
fn resolve_furniture_material(
    piece_key: &str,
    m: &CookedMaterial,
    sm: ShellMaterials,
    kit: &KitLibrary,
    materials: &mut MaterialTable,
) -> (u32, u32, bool) {
    let base = m.name.split('@').next().unwrap_or(&m.name);
    let col = linear_to_packed_srgb(m.base_color);

    // Hand-built Blender fleet-v4 garage car materials (metallic clearcoat paint, tinted car glass, chrome, tyres).
    if piece_key == "garage-coupe" {
        if matches!(base, "VehicleGlass" | "VehicleGlassTint" | "VehicleHeadlampLens" | "VehicleTaillampLens") {
            let gm = GpuMaterial {
                base: [m.base_color[0], m.base_color[1], m.base_color[2], m.base_color[3].clamp(0.12, 0.42)],
                emissive: [0.0, 0.0, 0.0, 0.65],
                params: [m.roughness.clamp(0.015, 0.08), 0.0, 0.0, 1.0],
                layer: -1,
                flags: F_GLASS | F_THIN_GLASS | F_BLEND,
                rough_flatten: 0.0,
                thin_absorption: 0.15,
            };
            let id = materials.named(&format!("stucco-house/car-glass/{base}"), gm);
            return (id, 0xffff_ffff, true);
        }
        if base == "VehiclePaint" {
            let gm = GpuMaterial {
                base: [0.016, 0.078, 0.118, 1.0], // deep Pacific ocean-teal metallic coupe paint
                emissive: [0.0, 0.0, 0.0, 0.85],
                params: [0.14, 0.24, 0.0, 1.0],
                layer: -1,
                flags: 0,
                rough_flatten: 0.0,
                thin_absorption: 0.0,
            };
            let id = materials.named("stucco-house/car-paint", gm);
            return (id, 0xffff_ffff, false);
        }
        return (materials.resolve(kit, m), 0xffff_ffff, false);
    }

    // Special hero overrides first:
    if base == "woven-carpet" {
        return (sm.rug, pack_srgb(0xcbb697), false); // warm tactile oatmeal-sand woven wool rug
    }
    if piece_key == "bedside-lamp" && base == "canvas-plain" {
        return (sm.lamp_shade, pack_srgb(0xf6e6ca), false); // glowing warm woven linen lamp shade
    }
    if piece_key == "dining-pendant" && base == "opal-lamp-glass" {
        return (sm.lamp, pack_srgb(0xfff3dc), false); // glowing opal diffuser globe
    }
    // Preserve crisp authored print illustration inks on framed coastal art, upgrading only the walnut frame.
    if piece_key == "framed-coastal-print" && base != "furniture-oak" && base != "oiled-oak" && base != "oil-rubbed-wood" {
        return (materials.resolve(kit, m), 0xffff_ffff, false);
    }

    let (id, vc) = match base {
        "furniture-oak" | "oiled-oak" | "oil-rubbed-wood" | "rush-seat" | "houseplant-bark" | "street-tree-bark" | "vine-bark"
            if !base.is_empty() =>
        {
            (sm.furniture_oak, col)
        }
        b if b.starts_with("dining-board-") => (sm.furniture_oak, col),
        "canvas-plain"
        | "flax-linen"
        | "curtain-linen"
        | "cotton-binding"
        | "cotton-coverlet"
        | "cotton-ribbon"
        | "cotton-turnback"
        | "tea-towel-cotton"
        | "tea-towel-stripe"
        | "woven-indigo"
        | "Sun-filtering plainweave flax"
        | "Dark woven cotton lift tape"
        | "Unbleached lift cord" => (sm.upholstery, col),
        "porcelain"
        | "stoneware-glaze"
        | "stoneware-foot"
        | "celadon-stoneware"
        | "fired-clay"
        | "ivory-enamel"
        | "eggshell-paint"
        | "cabinet-enamel"
        | "milk-paint"
        | "enamel-primer"
        | "smoked-enamel" => (sm.ceramic, col),
        "leaf" | "new-leaf" | "leaf-vein" | "vine-leaf" | "agave-leaf" | "bougainvillea-bract" => (sm.foliage, col),
        "brushed-brass" | "front-door-brass" | "Rubbed brass lift rings" => (sm.brass, col),
        "cast-iron"
        | "pendant-enamel"
        | "bronze-hardware"
        | "blackened-bronze"
        | "wrought-iron"
        | "appliance-steel"
        | "satin-nickel"
        | "seasoned-iron"
        | "exposed-steel"
        | "aged-copper" => (sm.dark_metal, col),
        "bookcloth" | "book-paper" | "book-leaves" | "potting-earth" | "uncoated-paper" | "rag-paper" => (sm.plaster, col),
        _ => (materials.resolve(kit, m), 0xffff_ffff),
    };
    (id, vc, false)
}

fn extract_piece(raw_glb: &[u8], key: &str, ceiling_hung: bool) -> Result<Option<PieceMesh>> {
    let mut placements = HashMap::new();
    placements.insert(key.to_string(), Mat4::IDENTITY);
    let prefix = format!("{key} - ");
    let omit = |name: &str| !(name == key || name.starts_with(&prefix));
    let (model, _, _, _) = eo_assets::glb::cook_furnished_glb_filtered(raw_glb, &placements, false, Some(&omit))?;
    if model.positions.is_empty() || model.indices.is_empty() {
        return Ok(None);
    }
    let mut mn = Vec3::splat(f32::INFINITY);
    let mut mx = Vec3::splat(f32::NEG_INFINITY);
    for &p in &model.positions {
        let v = Vec3::from_array(p);
        mn = mn.min(v);
        mx = mx.max(v);
    }
    let size = (mx - mn).to_array();
    let cx = (mn.x + mx.x) * 0.5;
    let cz = (mn.z + mx.z) * 0.5;
    let py = if ceiling_hung { mx.y } else { mn.y };
    Ok(Some(PieceMesh { model, size, pivot: Vec3::new(cx, py, cz) }))
}

fn load_whole_glb_piece(dir: &Path, stem: &str, top_pivot: bool) -> Result<Option<PieceMesh>> {
    let prov_path = dir.join(format!("{stem}.provenance.json"));
    if !prov_path.exists() {
        return Ok(None);
    }
    let manifest: ProvenanceManifest = serde_json::from_slice(
        &std::fs::read(&prov_path).with_context(|| format!("reading {}", prov_path.display()))?,
    )
    .with_context(|| format!("parsing {}", prov_path.display()))?;
    let raw = eo_assets::glb::read_verified(&dir.join(format!("{stem}.glb")), &manifest.asset)?;
    let model = eo_assets::glb::cook_glb(&raw)?;
    if model.positions.is_empty() || model.indices.is_empty() {
        return Ok(None);
    }
    let mut mn = Vec3::splat(f32::INFINITY);
    let mut mx = Vec3::splat(f32::NEG_INFINITY);
    for &p in &model.positions {
        let v = Vec3::from_array(p);
        mn = mn.min(v);
        mx = mx.max(v);
    }
    let size = (mx - mn).to_array();
    let cx = (mn.x + mx.x) * 0.5;
    let cz = (mn.z + mx.z) * 0.5;
    let py = if top_pivot { mx.y } else { mn.y };
    Ok(Some(PieceMesh { model, size, pivot: Vec3::new(cx, py, cz) }))
}

fn load_fleet_coupe(dir: &Path) -> Result<Option<PieceMesh>> {
    let prov_path = dir.join("fleet-v4.provenance.json");
    if !prov_path.exists() {
        return Ok(None);
    }
    let prov: FleetProvenance = serde_json::from_slice(
        &std::fs::read(&prov_path).with_context(|| format!("reading {}", prov_path.display()))?,
    )
    .with_context(|| format!("parsing {}", prov_path.display()))?;
    let Some(body) = prov.bodies.get("coupe") else { return Ok(None) };
    let Some(lod0) = body.lods.first() else { return Ok(None) };
    let asset_ref = AssetRef {
        url: format!("/assets/vehicles/fleet-v4/{}", lod0.file),
        sha256: lod0.sha256.clone(),
        bytes: lod0.bytes,
        storey: None,
    };
    let raw = eo_assets::glb::read_verified(&dir.join(&lod0.file), &asset_ref)?;
    let model = eo_assets::glb::cook_glb(&raw)?;
    if model.positions.is_empty() || model.indices.is_empty() {
        return Ok(None);
    }
    let mut mn = Vec3::splat(f32::INFINITY);
    let mut mx = Vec3::splat(f32::NEG_INFINITY);
    for &p in &model.positions {
        let v = Vec3::from_array(p);
        mn = mn.min(v);
        mx = mx.max(v);
    }
    let size = (mx - mn).to_array();
    let cx = (mn.x + mx.x) * 0.5;
    let cz = (mn.z + mx.z) * 0.5;
    Ok(Some(PieceMesh { model, size, pivot: Vec3::new(cx, mn.y, cz) }))
}

fn world_yaw_for_local_x(dir_xz: [f64; 2]) -> f32 {
    let len = dir_xz[0].hypot(dir_xz[1]).max(1e-9);
    let (dx, dz) = (dir_xz[0] / len, dir_xz[1] / len);
    (-dz).atan2(dx) as f32
}

/// Yaw (`Mat3::from_rotation_y`) that maps local `+Z` `(0, 0, 1)` onto unit world XZ `dir_xz`.
fn world_yaw_for_local_z(dir_xz: [f64; 2]) -> f32 {
    let len = dir_xz[0].hypot(dir_xz[1]).max(1e-9);
    let (dx, dz) = (dir_xz[0] / len, dir_xz[1] / len);
    dx.atan2(dz) as f32
}

fn basis_vec(bs: &eo_kit::frame::Basis, ds: f64, dw: f64) -> [f64; 2] {
    [bs.u[0] * ds + bs.n[0] * dw, bs.u[1] * ds + bs.n[1] * dw]
}

/// True when the active house plan is a 1940s SF Henry Doelger / Outer Sunset master blueprint
/// and `--doelger-blueprint` is enabled (`--no-doelger-blueprint` restores `sunset-classic` 1:1).
fn is_doelger_plan(entry: &KitEntry) -> bool {
    eo_kit::house_plans::doelger_active()
        && entry
            .interior
            .template
            .is_some_and(|t| t.starts_with("sunset-doelger") || t.starts_with("sunset-terrazzo"))
}

/// True whenever `--doelger-blueprint` is active and the building facade carries a Doelger
/// arched wrought-iron tunnel entry gate (`EntryGate`), independent of which interior floor
/// plan template fitted (so a stripped static kit gate in `eo-render/src/kit.rs` can NEVER
/// leave an empty tunnel arch on a fallback template).
fn has_doelger_portal(entry: &KitEntry) -> bool {
    eo_kit::house_plans::doelger_active() && entry.entry_gate.is_some()
}

/// Combined `[s0, s1, w0, w1]` bounding rect across all `garage` room parts (`tandem_garage` +
/// `tandem_garage_wing_1`) plus floor/ceiling heights and storey.
fn doelger_garage_bounds(entry: &KitEntry) -> Option<([f64; 4], f64, f64, usize)> {
    let mut lo_s = f64::INFINITY;
    let mut hi_s = f64::NEG_INFINITY;
    let mut lo_w = f64::INFINITY;
    let mut hi_w = f64::NEG_INFINITY;
    let mut floor_y = 0.0;
    let mut ceil_y = 0.0;
    let mut storey = 0usize;
    let mut found = false;
    for r in entry.interior.rooms.iter().filter(|r| r.kind == "garage") {
        lo_s = lo_s.min(r.rect[0]);
        hi_s = hi_s.max(r.rect[1]);
        lo_w = lo_w.min(r.rect[2]);
        hi_w = hi_w.max(r.rect[3]);
        if !found {
            floor_y = r.floor_y;
            ceil_y = r.ceiling_y;
            storey = r.storey;
            found = true;
        }
    }
    found.then_some(([lo_s, hi_s, lo_w, hi_w], floor_y, ceil_y, storey))
}

#[inline]
fn safe_clamp(v: f64, lo: f64, hi: f64) -> f64 {
    if lo <= hi { v.clamp(lo, hi) } else { (lo + hi) * 0.5 }
}

/// Compute the deterministic basis `(s, w)` positions of the 3 structural `6"×6"` Douglas fir
/// garage posts on concrete pedestals inside the tandem garage (matching `1576 27th Ave` /
/// blueprint Sheet A-02), guaranteed clear of the front garage door lane and parked coupe.
fn doelger_garage_post_positions(entry: &KitEntry) -> Vec<(f64, f64)> {
    let Some((r, _floor_y, _ceil_y, storey)) = doelger_garage_bounds(entry) else {
        return Vec::new();
    };
    let span_s = r[1] - r[0];
    let span_w = r[3] - r[2];
    if span_s < 4.2 || span_w < 5.0 {
        return Vec::new();
    }
    let door_mid_s = entry
        .interior
        .garage_opening
        .as_ref()
        .map_or((r[0] + r[1]) * 0.5, |g| (g.s0 + g.s1) * 0.5);
    // Place the structural column line on the wider side of the garage door lane (~4.06 m clear from outer wall)
    let post_s = if (r[1] - door_mid_s) >= (door_mid_s - r[0]) {
        safe_clamp(r[0] + 4.06, door_mid_s + 1.52, r[1] - 0.95)
    } else {
        safe_clamp(r[1] - 4.06, r[0] + 0.95, door_mid_s - 1.52)
    };
    // Avoid blocking any interior garage doorway along the column line
    let mut out = Vec::new();
    for depth_from_front in [3.20_f64, 6.20_f64, 9.20_f64] {
        let pw = r[3] - depth_from_front;
        if pw <= r[2] + 0.55 || pw >= r[3] - 1.20 {
            continue;
        }
        let blocks_door = entry.interior.doors.iter().any(|d| {
            d.storey == storey && (d.at[0] - post_s).abs() < 0.75 && (d.at[1] - pw).abs() < 0.75
        });
        if !blocks_door {
            out.push((post_s, pw));
        }
    }
    out
}

fn rect_clear(
    rect: [f64; 4],
    room: [f64; 4],
    storey: usize,
    doors: &[PlanDoor],
    flights: &[PlanFlight],
    occupied: &[[f64; 4]],
    margin: f64,
    door_reach: f64,
) -> bool {
    if rect[0] < room[0] + margin
        || rect[1] > room[1] - margin
        || rect[2] < room[2] + margin
        || rect[3] > room[3] - margin
    {
        return false;
    }
    let overlaps = |a: [f64; 4], b: [f64; 4]| a[1] > b[0] && a[0] < b[1] && a[3] > b[2] && a[2] < b[3];
    for d in doors.iter().filter(|d| d.storey == storey) {
        let half = (d.width * 0.5 + 0.22).max(0.56);
        let clear_box = if d.along_s {
            [d.at[0] - door_reach, d.at[0] + door_reach, d.at[1] - half, d.at[1] + half]
        } else {
            [d.at[0] - half, d.at[0] + half, d.at[1] - door_reach, d.at[1] + door_reach]
        };
        if overlaps(rect, clear_box) {
            return false;
        }
    }
    for f in flights {
        if f.lo == storey {
            let b = [f.foot[0] - 0.85, f.foot[0] + 0.85, f.foot[1] - 0.85, f.foot[1] + 0.85];
            if overlaps(rect, b) {
                return false;
            }
        }
        if f.hi == storey {
            let b = [f.head[0] - 0.85, f.head[0] + 0.85, f.head[1] - 0.85, f.head[1] + 0.85];
            if overlaps(rect, b) {
                return false;
            }
        }
    }
    for &o in occupied {
        if overlaps(rect, [o[0] - 0.08, o[1] + 0.08, o[2] - 0.08, o[3] + 0.08]) {
            return false;
        }
    }
    true
}

fn free_walls(room: &PlanRoom, doors: &[PlanDoor]) -> [bool; 4] {
    let r = room.rect;
    let mut free = [true; 4];
    for d in doors.iter().filter(|d| d.storey == room.storey && (d.from == room.id || d.to == room.id)) {
        if (d.at[0] - r[0]).abs() < 0.35 {
            free[0] = false;
        }
        if (d.at[0] - r[1]).abs() < 0.35 {
            free[1] = false;
        }
        if (d.at[1] - r[2]).abs() < 0.35 {
            free[2] = false;
        }
        if (d.at[1] - r[3]).abs() < 0.35 {
            free[3] = false;
        }
    }
    free
}

/// Deterministic hash for subtle per-board hardwood and tile tonal variation.
fn board_hash(a: i32, b: i32) -> f32 {
    let mut x = (a.wrapping_mul(374_761_393) ^ b.wrapping_mul(668_265_263)) as u32;
    x = (x ^ (x >> 13)).wrapping_mul(1_274_126_177);
    ((x ^ (x >> 16)) & 0xffff) as f32 / 65535.0
}

fn shift_rgb(rgb: u32, mul: f32) -> u32 {
    let ch = |shift: u32| ((((rgb >> shift) & 255) as f32 * mul).clamp(0.0, 255.0).round() as u32) << shift;
    ch(16) | ch(8) | ch(0)
}

impl StuccoHouseInterior {
    /// Load verified Blender furniture & drapery meshes (including Cycles-baked `F_UV0_MAPS`
    /// Sunset interior heroes) and fit a complete, 1:1 human-scale photoreal 4K CC0 PBR interior
    /// shell, open transparent windows with casings & full-height linen drapery, motivated warm
    /// practical lighting, residential bounce volume, local reflection probes, and walkable collision.
    pub fn build_for_entry(
        repo_root: &Path,
        entry: &KitEntry,
        kit: &KitLibrary,
        materials: &mut MaterialTable,
    ) -> Result<(Self, Option<Uv0HeroLibrary>)> {
        eo_render::enterable::set_furnished_building(Some(entry.building));

        let hero_lib = if crate::uv0_maps_enabled() {
            let lib = Uv0HeroLibrary::load_provenance(
                repo_root,
                SUNSET_HEROES_PROVENANCE_REL,
                SUNSET_HEROES_MATERIAL_PREFIX,
                materials,
            );
            if !lib.is_empty() {
                eprintln!(
                    "stucco house interior: loaded {} Cycles-baked F_UV0_MAPS hero assets ({} texture layers)",
                    lib.len(),
                    lib.texture_layer_count()
                );
                Some(lib)
            } else {
                None
            }
        } else {
            None
        };
        let uv4k_specs = hero_lib
            .as_ref()
            .map(|lib| sunset_hero_uv4k_specs(repo_root, lib, materials))
            .unwrap_or_default();

        let shell_mats = ShellMaterials {
            // Varnished 1940s California honey-amber oak strip flooring (roughness 0.20 catches
            // broad daylight window specular bounce just like real Sunset Doelger interiors).
            oak: shell_material(materials, "structure:stucco-house:oak", 0.20, 0.0, [0.0; 3]),
            furniture_oak: shell_material(materials, "structure:stucco-house:furniture-oak", 0.32, 0.0, [0.0; 3]),
            upholstery: shell_material(materials, "structure:stucco-house:upholstery", 0.90, 0.0, [0.0; 3]),
            rug: shell_material(materials, "structure:stucco-house:rug", 0.94, 0.0, [0.0; 3]),
            plaster: shell_material(materials, "structure:stucco-house:plaster", 0.85, 0.0, [0.0; 3]),
            trim: shell_material(materials, "structure:stucco-house:trim", 0.30, 0.0, [0.0; 3]),
            tile: shell_material(materials, "structure:stucco-house:tile", 0.32, 0.0, [0.0; 3]),
            garage_floor: shell_material(materials, "structure:stucco-house:garage-floor", 0.62, 0.0, [0.0; 3]),
            garage_wall: shell_material(materials, "structure:stucco-house:garage-wall", 0.86, 0.0, [0.0; 3]),
            ceramic: shell_material(materials, "structure:stucco-house:ceramic", 0.20, 0.0, [0.0; 3]),
            foliage: shell_material(materials, "structure:stucco-house:foliage", 0.48, 0.0, [0.0; 3]),
            concrete: shell_material(materials, "structure:stucco-house:concrete", 0.78, 0.0, [0.0; 3]),
            brass: shell_material(materials, "structure:stucco-house:brass", 0.24, 0.90, [0.0; 3]),
            dark_metal: shell_material(materials, "structure:stucco-house:dark-metal", 0.32, 0.82, [0.0; 3]),
            lamp: shell_material(materials, "structure:stucco-house:lamp", 0.22, 0.0, [3.6, 2.7, 1.5]),
            lamp_shade: shell_material(materials, "structure:stucco-house:upholstery", 0.86, 0.0, [2.6, 1.80, 0.85]),
            glass: glass_material(materials),
            led_amber: shell_material(materials, "structure:stucco-house:led-amber", 0.14, 0.0, [4.2, 2.0, 0.25]),
            led_green: shell_material(materials, "structure:stucco-house:led-green", 0.14, 0.0, [0.35, 4.6, 0.85]),
            led_undercab: shell_material(materials, "structure:stucco-house:led-undercab", 0.20, 0.0, [5.2, 3.6, 1.7]),
            flame_outer: shell_material(materials, "structure:stucco-house:flame-outer", 0.45, 0.0, [6.4, 2.2, 0.28]),
            flame_core: shell_material(materials, "structure:stucco-house:flame-core", 0.40, 0.0, [9.2, 5.6, 1.6]),
        };

        let dir = repo_root.join(FURNITURE_DIR);
        let prov_path = dir.join("terrace.provenance.json");
        let manifest: ProvenanceManifest = serde_json::from_slice(
            &std::fs::read(&prov_path).with_context(|| format!("reading {}", prov_path.display()))?,
        )
        .with_context(|| format!("parsing {}", prov_path.display()))?;
        let raw_glb = eo_assets::glb::read_verified(&dir.join("terrace.glb"), &manifest.asset)?;

        let mut pieces = HashMap::new();
        let mut resolved_mats = HashMap::new();
        for &key in PIECE_KEYS {
            let ceiling = key == "dining-pendant";
            if let Some(pm) = extract_piece(&raw_glb, key, ceiling)? {
                let mats: Vec<(u32, u32, bool)> = pm
                    .model
                    .materials
                    .iter()
                    .map(|m| resolve_furniture_material(key, m, shell_mats, kit, materials))
                    .collect();
                resolved_mats.insert(key, mats);
                pieces.insert(key, pm);
            }
        }
        // Load verified Blender flax Roman blind for the sunlit living room front bay window.
        if let Some(blind) = load_whole_glb_piece(&repo_root.join(BLIND_DIR), "window-linen", true)? {
            let mats: Vec<(u32, u32, bool)> = blind
                .model
                .materials
                .iter()
                .map(|m| resolve_furniture_material("window-linen", m, shell_mats, kit, materials))
                .collect();
            resolved_mats.insert("window-linen", mats);
            pieces.insert("window-linen", blind);
        }
        // Load verified hand-built Blender fleet-v4 sports coupe to park cleanly inside the open garage!
        if let Some(coupe) = load_fleet_coupe(&repo_root.join(VEHICLE_DIR))? {
            let mats: Vec<(u32, u32, bool)> = coupe
                .model
                .materials
                .iter()
                .map(|m| resolve_furniture_material("garage-coupe", m, shell_mats, kit, materials))
                .collect();
            resolved_mats.insert("garage-coupe", mats);
            pieces.insert("garage-coupe", coupe);
        }

        struct Stage<'a> {
            bs: eo_kit::frame::Basis,
            pieces: &'a HashMap<&'static str, PieceMesh>,
            hero_lib: Option<&'a Uv0HeroLibrary>,
            placed: Vec<PlacedPiece>,
            hero_placements: Vec<(&'static str, Uv0HeroPlacement)>,
            colliders: Vec<SolidBox>,
        }
        impl Stage<'_> {
            fn to_world(&self, s: f64, y: f64, w: f64) -> Vec3 {
                let (x, z) = self.bs.at(s, w);
                Vec3::new(x as f32, y as f32, z as f32)
            }
            fn has_hero(&self, key: &str) -> bool {
                self.hero_lib.is_some_and(|l| l.get(key).is_some())
            }
            #[allow(clippy::too_many_arguments)]
            fn add_piece(
                &mut self,
                key: &'static str,
                s: f64,
                y: f64,
                w: f64,
                dir_s: f64,
                dir_w: f64,
                scale: Vec3,
                solid: bool,
                occupied: &mut Vec<[f64; 4]>,
            ) {
                let Some(pm) = self.pieces.get(key) else { return };
                let yaw = world_yaw_for_local_x(basis_vec(&self.bs, dir_s, dir_w));
                let world_pos = self.to_world(s, y, w);
                let sx = pm.size[0] as f64 * scale.x as f64;
                let sy = pm.size[1] as f64 * scale.y as f64;
                let sz = pm.size[2] as f64 * scale.z as f64;
                let (hs, hw) = if dir_s.abs() >= dir_w.abs() { (sx * 0.5, sz * 0.5) } else { (sz * 0.5, sx * 0.5) };
                if solid {
                    occupied.push([s - hs, s + hs, w - hw, w + hw]);
                    self.colliders.push(SolidBox {
                        center: [world_pos.x as f64, y + sy * 0.5, world_pos.z as f64],
                        half: [(sx * 0.45).max(0.08), (sy * 0.5).max(0.1), (sz * 0.45).max(0.08)],
                        yaw: yaw as f64,
                        support: false,
                    });
                }
                self.placed.push(PlacedPiece { piece_key: key, world_pos, yaw, scale });
            }
            #[allow(clippy::too_many_arguments)]
            fn add_hero(
                &mut self,
                key: &'static str,
                s: f64,
                y: f64,
                w: f64,
                dir_s: f64,
                dir_w: f64,
                scale: Vec3,
                dims_x_y_z: [f64; 3],
                solid: bool,
                occupied: &mut Vec<[f64; 4]>,
            ) -> bool {
                if !self.has_hero(key) {
                    return false;
                }
                let yaw = world_yaw_for_local_z(basis_vec(&self.bs, dir_s, dir_w));
                let world_pos = self.to_world(s, y, w);
                let sx = dims_x_y_z[0] * scale.x as f64;
                let sy = dims_x_y_z[1] * scale.y as f64;
                let sz = dims_x_y_z[2] * scale.z as f64;
                let (hs, hw) = if dir_s.abs() >= dir_w.abs() { (sz * 0.5, sx * 0.5) } else { (sx * 0.5, sz * 0.5) };
                if solid {
                    occupied.push([s - hs, s + hs, w - hw, w + hw]);
                    self.colliders.push(SolidBox {
                        center: [world_pos.x as f64, y + sy * 0.5, world_pos.z as f64],
                        half: [(sx * 0.44).max(0.08), (sy * 0.5).max(0.1), (sz * 0.44).max(0.08)],
                        yaw: yaw as f64,
                        support: false,
                    });
                }
                self.hero_placements.push((
                    key,
                    Uv0HeroPlacement {
                        pos: world_pos.to_array(),
                        yaw_rad: yaw,
                        scale: scale.to_array(),
                        kind: ObjectKind::Model,
                    },
                ));
                true
            }
        }
        let bs = entry.door.basis;
        let mut stage = Stage {
            bs,
            pieces: &pieces,
            hero_lib: hero_lib.as_ref(),
            placed: Vec::new(),
            hero_placements: Vec::new(),
            colliders: Vec::new(),
        };
        let mut extra_lights: Vec<GpuShopLight> = Vec::new();
        let mut interactive_meta = InteractiveMeta::default();

        let (ring_smin, ring_smax) = entry.ring.iter().fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), p| {
            let s = (p[0] - bs.origin[0]) * bs.u[0] + (p[1] - bs.origin[1]) * bs.u[1];
            (lo.min(s), hi.max(s))
        });
        let mouth_w = (entry.mouth[0] - bs.origin[0]) * bs.n[0] + (entry.mouth[1] - bs.origin[1]) * bs.n[1];
        let to_world = |s: f64, y: f64, w: f64| -> Vec3 {
            let (x, z) = bs.at(s, w);
            Vec3::new(x as f32, y as f32, z as f32)
        };

        let rooms = &entry.interior.rooms;
        let doors = &entry.interior.doors;
        let flights = &entry.interior.flights;
        let mut placed_kinds: HashSet<String> = HashSet::new();
        let is_doelger = is_doelger_plan(entry);

        // Precompute key Doelger architectural anchors so mirror-flipped Sunset lots stay exact:
        let patio_room = rooms.iter().find(|rm| rm.kind == "patio" || rm.id == "center_patio");
        let entry_void_room = rooms.iter().find(|rm| rm.id == "entry_void" || (rm.storey == 1 && rm.kind == "lightwell"));
        let entry_s_mid = entry_void_room
            .map(|rm| (rm.rect[0] + rm.rect[1]) * 0.5)
            .unwrap_or((entry.door.s0 + entry.door.s1) * 0.5);
        let mut doelger_bed_idx = 0usize;
        let mut laundry_bench_placed = false;

        // Pre-add Rapier colliders for tandem garage 6"x6" Douglas fir structural posts when Doelger is active.
        if is_doelger {
            if let Some(gr) = rooms.iter().find(|rm| rm.kind == "garage") {
                let gy = gr.floor_y + 0.033;
                let gh = (gr.ceiling_y - gy).max(2.10);
                for (ps, pw) in doelger_garage_post_positions(entry) {
                    let wp = to_world(ps, gy + gh * 0.5, pw);
                    stage.colliders.push(SolidBox {
                        center: [wp.x as f64, wp.y as f64, wp.z as f64],
                        half: [0.12, gh * 0.5, 0.12],
                        yaw: world_yaw_for_local_x(bs.u) as f64,
                        support: false,
                    });
                }
            }
        }
        // Warm brass ceiling lantern under the arched tunnel vestibule portal (lights iron gate & tile!)
        // emitted whenever a Doelger EntryGate is present, even on fallback interior templates.
        if has_doelger_portal(entry)
            && let Some(gate) = &entry.entry_gate
        {
            let gs = (gate.s0 + gate.s1) * 0.5;
            let gw = ((gate.w0 + gate.w1) * 0.5) - 0.85;
            let gy = (gate.y1 - 0.14).max(gate.y0 + 2.25);
            let (lx, lz) = gate.basis.at(gs, gw);
            extra_lights.push(interior_practical(
                [lx as f32, gy as f32, lz as f32],
                [0.0, -1.0, 0.0],
                [1.0, 0.82, 0.54],
                360.0,
                7.4,
                0.24,
                INTERIOR_TUBE_Y_KIND,
                false,
            ));
        }

        for room in rooms {
            if room.kind == "stair"
                || room.kind == "closet"
                || room.kind == "lightwell"
                || room.id.contains("_wing_")
                || room.id.ends_with("_bay_floor")
            {
                continue;
            }
            let r = room.rect;
            let span_s = r[1] - r[0];
            let span_w = r[3] - r[2];
            if is_doelger && ((room.kind == "living" && placed_kinds.contains("living")) || (room.kind == "garage" && placed_kinds.contains("garage"))) {
                continue;
            }
            let min_dim = if is_doelger && (room.id == "bath_wc" || room.kind == "bath" || room.kind == "patio" || room.kind == "nook") {
                0.78
            } else {
                1.30
            };
            if span_s < min_dim || span_w < min_dim {
                continue;
            }
            let ms = (r[0] + r[1]) * 0.5;
            let mw = (r[2] + r[3]) * 0.5;
            let y = room.floor_y + if room.storey == 0 { 0.033 } else { 0.005 };
            let free = free_walls(room, doors);
            let mut occupied: Vec<[f64; 4]> = Vec::new();
            let s_left_in = if (r[0] - ring_smin).abs() < 0.8 { r[0].max(ring_smin + 0.295) + 0.02 } else { r[0] + 0.02 };
            let s_right_in = if (ring_smax - r[1]).abs() < 0.8 { r[1].min(ring_smax - 0.295) - 0.02 } else { r[1] - 0.02 };
            let w_front_in = if r[3] > mouth_w - 1.5 { r[3].min(mouth_w - 0.295) - 0.02 } else { r[3] - 0.02 };

            // =====================================================================
            // 1940s SF Henry Doelger Master Blueprint Room Furnishing (26 4K Heroes)
            // =====================================================================
            if is_doelger {
                let id = room.id.as_str();
                let kind = room.kind.as_str();
                let is_garden_family = id == "garden_family"
                    || (room.storey == 0 && matches!(kind, "family" | "living" | "recreation" | "bonus" | "den"));
                let is_laundry = id == "laundry_mech" || (room.storey == 0 && matches!(kind, "laundry" | "utility"));
                let is_lower_bath = id == "lower_bath" || (room.storey == 0 && kind == "bath");
                let is_patio = id == "center_patio" || kind == "patio";
                let is_nook = id == "nook" || kind == "nook";
                let is_bath_wc = id == "bath_wc" || (room.storey == 1 && kind == "bath" && span_w < 1.45);
                let is_bath_main = id == "bath_main" || (room.storey == 1 && kind == "bath" && !is_bath_wc);

                if is_patio {
                    // Open-Air Center Patio (1.92 x 1.60 m): Meyer lemon tree in terracotta pot + bistro café set!
                    let sx = ((span_s - 0.14) / 1.723).clamp(0.82, 1.0) as f32;
                    let sz = ((span_w - 0.14) / 1.257).clamp(0.84, 1.0) as f32;
                    stage.add_hero(
                        "patio_lemon_cafe_hero",
                        ms,
                        y,
                        mw,
                        0.0,
                        1.0,
                        Vec3::new(sx, 1.0, sz),
                        [1.72, 1.77, 1.26],
                        true,
                        &mut occupied,
                    );
                    placed_kinds.insert("patio".into());
                    continue;
                } else if is_nook {
                    // Pullman Breakfast Nook (1.96 x 1.72 m): 1941 Doelger L-booth + scalloped valance + pedestal table!
                    let sx = ((span_s - 0.06) / 1.90).clamp(0.82, 1.0) as f32;
                    let sz = ((span_w - 0.06) / 1.655).clamp(0.82, 1.0) as f32;
                    // Back bench against street/dining wall (+w), open walk-in facing kitchen (-w)!
                    stage.add_hero(
                        "pullman_banquette_nook_hero",
                        ms,
                        y,
                        mw,
                        0.0,
                        -1.0,
                        Vec3::new(sx, 1.0, sz),
                        [1.90, 2.26, 1.66],
                        true,
                        &mut occupied,
                    );
                    let np = to_world(ms, (room.ceiling_y - 0.44).max(y + 1.95), mw);
                    extra_lights.push(interior_practical(
                        np.to_array(),
                        [0.0, -1.0, 0.0],
                        [1.0, 0.84, 0.58],
                        220.0,
                        5.8,
                        0.24,
                        INTERIOR_TUBE_Y_KIND,
                        false,
                    ));
                    placed_kinds.insert("nook".into());
                    continue;
                } else if kind == "kitchen" {
                    // Daylight U-Kitchen (4.00 x 1.73 m): U-counters w/ stainless sink directly under Center Patio
                    // window + 30" gas range & stainless canopy hood + counter-depth vintage-modern fridge!
                    let patio_on_low_s = patio_room
                        .map(|pr| (pr.rect[0] + pr.rect[1]) * 0.5 < ms)
                        .unwrap_or(entry_s_mid > ms);
                    let u_want_w = (span_s - 1.66).clamp(2.15, 2.86);
                    let u_sx = (u_want_w / 2.905).clamp(0.74, 1.0) as f32;
                    let u_sz = ((span_w - 0.06) / 1.68).clamp(0.86, 1.0) as f32;
                    let u_half_s = (2.905 * u_sx as f64) * 0.5;
                    let u_s = if patio_on_low_s {
                        (r[0] + u_half_s + 0.02).min(r[1] - u_half_s - 0.02)
                    } else {
                        (r[1] - u_half_s - 0.02).max(r[0] + u_half_s + 0.02)
                    };
                    // Back sink wall (`z = -0.83`) flush against Center Patio window wall (`r[3]`), faces `-w` into kitchen!
                    let u_w = r[3] - (1.68 * u_sz as f64) * 0.5 - 0.01;
                    stage.add_hero(
                        "doelger_kitchen_u_counters_hero",
                        u_s,
                        y,
                        u_w,
                        0.0,
                        -1.0,
                        Vec3::new(u_sx, 1.0, u_sz),
                        [2.90, 2.24, 1.68],
                        true,
                        &mut occupied,
                    );
                    // 30" Gas Range + Stainless Vent Hood & Counter-Depth Fridge along rear kitchen wall (`r[2]`)
                    // cleanly beside the U-counter with >1.0 m clear cooking aisle in front!
                    let app_w_range = r[2] + 0.36;
                    let app_w_fridge = r[2] + 0.37;
                    let (range_s, fridge_s) = if patio_on_low_s {
                        let start = (u_s + u_half_s + 0.42).min(r[1] - 1.24);
                        (start, (start + 0.84).min(r[1] - 0.44))
                    } else {
                        let start = (u_s - u_half_s - 0.42).max(r[0] + 1.24);
                        (start, (start - 0.84).max(r[0] + 0.44))
                    };
                    stage.add_hero(
                        "doelger_gas_range_hood_hero",
                        range_s,
                        y,
                        app_w_range,
                        0.0,
                        1.0,
                        Vec3::ONE,
                        [0.76, 2.24, 0.70],
                        true,
                        &mut occupied,
                    );
                    stage.add_hero(
                        "doelger_fridge_hero",
                        fridge_s,
                        y,
                        app_w_fridge,
                        0.0,
                        1.0,
                        Vec3::ONE,
                        [0.80, 1.81, 0.74],
                        true,
                        &mut occupied,
                    );
                    // Warm 2800K architectural under-cabinet linear LED strips beneath upper kitchen cabinets
                    // (both side runs of `doelger_kitchen_u_counters_hero` at y = 1.38 m) + soft linear lights!
                    let uc_y = y + 1.375;
                    let uc_w0 = (u_w - 0.52 * u_sz as f64).max(r[2] + 0.18);
                    let uc_w1 = (u_w + 0.68 * u_sz as f64).min(r[3] - 0.12);
                    for side_sign in [-1.0_f64, 1.0_f64] {
                        let uc_s = u_s + side_sign * (u_half_s - 0.20);
                        interactive_meta.undercab_strips.push(BasisBox {
                            basis: bs,
                            s0: uc_s - 0.014,
                            s1: uc_s + 0.014,
                            y0: uc_y,
                            y1: uc_y + 0.014,
                            w0: uc_w0,
                            w1: uc_w1,
                        });
                        let lp = to_world(uc_s - side_sign * 0.04, uc_y - 0.03, (uc_w0 + uc_w1) * 0.5);
                        extra_lights.push(interior_practical(
                            lp.to_array(),
                            [0.0, -1.0, 0.0],
                            [1.0, 0.80, 0.50],
                            145.0,
                            4.2,
                            0.36,
                            INTERIOR_TUBE_Y_KIND,
                            false,
                        ));
                    }
                    // Motivated clean 3400K architectural kitchen counter & range hood task fills
                    let kp1 = to_world(u_s, y + 1.52, r[3] - 0.56);
                    extra_lights.push(interior_practical(
                        kp1.to_array(),
                        [0.0, -1.0, 0.0],
                        [1.0, 0.92, 0.80],
                        210.0,
                        5.8,
                        0.36,
                        INTERIOR_TUBE_Y_KIND,
                        false,
                    ));
                    let kp2 = to_world(range_s, y + 1.68, app_w_range + 0.24);
                    extra_lights.push(interior_practical(
                        kp2.to_array(),
                        [0.0, -1.0, 0.0],
                        [1.0, 0.90, 0.76],
                        165.0,
                        5.4,
                        0.30,
                        INTERIOR_TUBE_Y_KIND,
                        false,
                    ));
                    placed_kinds.insert("kitchen".into());
                    continue;
                } else if is_bath_main {
                    // Iconic SF Split Bath Main (2.18 x 2.38 m): 5'0" soaking tub + separate 0.90 m glass shower +
                    // Art Deco pedestal vanity & oval mirror w/ warm milk-glass sconces!
                    let outer_high_s = (ring_smax - r[1]).abs() <= (r[0] - ring_smin).abs();
                    let tub_sx = ((span_s - 0.14).min(1.52) / 1.522).clamp(0.86, 1.0) as f32;
                    let tub_s = if outer_high_s { r[1] - 0.76 * tub_sx as f64 - 0.03 } else { r[0] + 0.76 * tub_sx as f64 + 0.03 };
                    let tub_w = r[3] - 0.40;
                    stage.add_hero(
                        "split_bath_tub_alcove_hero",
                        tub_s,
                        y,
                        tub_w,
                        0.0,
                        -1.0,
                        Vec3::new(tub_sx, 1.0, 1.0),
                        [1.52, 1.34, 0.78],
                        true,
                        &mut occupied,
                    );
                    // Separate 0.90 x 0.90 x 2.15 m frameless clear-glass walk-in shower tucked in rear-outer corner
                    let (sh_s, sh_ds, sh_dw) = if outer_high_s {
                        (r[1] - 0.46, -1.0, 0.0)
                    } else {
                        (r[0] + 0.46, 0.0, 1.0)
                    };
                    let sh_w = r[2] + 0.46;
                    stage.add_hero(
                        "split_bath_glass_shower_hero",
                        sh_s,
                        y,
                        sh_w,
                        sh_ds,
                        sh_dw,
                        Vec3::ONE,
                        [0.90, 2.15, 0.92],
                        true,
                        &mut occupied,
                    );
                    // Art Deco pedestal vanity & oval mirror along opposite clear wall (facing into bath)
                    let van_s = if outer_high_s { r[0] + 0.56 } else { r[1] - 0.56 };
                    let van_w = r[2] + 0.26;
                    stage.add_hero(
                        "split_bath_vanity_mirror_hero",
                        van_s,
                        y,
                        van_w,
                        0.0,
                        1.0,
                        Vec3::ONE,
                        [0.99, 1.88, 0.49],
                        true,
                        &mut occupied,
                    );
                    // Clean 3300K architectural milk-glass vanity sconce fill aimed smoothly into the bath
                    let vp = to_world(van_s, y + 1.62, van_w + 0.28);
                    let vdir = basis_vec(&bs, 0.0, 1.0);
                    extra_lights.push(interior_practical(
                        vp.to_array(),
                        [vdir[0] as f32 * 0.52, -0.85, vdir[1] as f32 * 0.52],
                        [1.0, 0.90, 0.76],
                        195.0,
                        5.6,
                        0.32,
                        INTERIOR_TUBE_Y_KIND,
                        false,
                    ));
                    placed_kinds.insert("bath_main".into());
                    continue;
                } else if is_bath_wc {
                    // Separate SF Split Bath W.C. (2.18 x 0.93 m): porcelain toilet + petite handwash basin
                    let wc_sz = ((span_w - 0.20) / 0.661).clamp(0.84, 1.0) as f32;
                    let wc_sx = ((span_s - 0.24) / 1.27).clamp(0.86, 1.0) as f32;
                    let (wc_w, wc_dw) = if free[2] { (r[2] + 0.34 * wc_sz as f64, 1.0) } else { (r[3] - 0.34 * wc_sz as f64, -1.0) };
                    let outer_high_s = (ring_smax - r[1]).abs() <= (r[0] - ring_smin).abs();
                    let wc_s = if outer_high_s { r[1] - 0.72 * wc_sx as f64 } else { r[0] + 0.72 * wc_sx as f64 };
                    stage.add_hero(
                        "split_bath_wc_hero",
                        wc_s,
                        y,
                        wc_w,
                        0.0,
                        wc_dw,
                        Vec3::new(wc_sx, 1.0, wc_sz),
                        [1.27, 1.00, 0.66],
                        true,
                        &mut occupied,
                    );
                    placed_kinds.insert("bath_wc".into());
                    continue;
                } else if is_lower_bath {
                    // Ground-Floor 3/4 Garden Bath (2.18 x 1.66 m): frameless glass walk-in shower + WC/basin
                    let outer_high_s = (ring_smax - r[1]).abs() <= (r[0] - ring_smin).abs();
                    let sh_sy = ((room.ceiling_y - y - 0.08) / 2.15).clamp(0.92, 1.0) as f32;
                    let (sh_s, sh_ds, sh_dw) = if outer_high_s { (r[1] - 0.46, -1.0, 0.0) } else { (r[0] + 0.46, 0.0, 1.0) };
                    stage.add_hero(
                        "split_bath_glass_shower_hero",
                        sh_s,
                        y,
                        r[2] + 0.46,
                        sh_ds,
                        sh_dw,
                        Vec3::new(1.0, sh_sy, 1.0),
                        [0.90, 2.15, 0.92],
                        true,
                        &mut occupied,
                    );
                    let wc_s = if outer_high_s { r[0] + 0.68 } else { r[1] - 0.68 };
                    let wc_sx = ((span_s - 1.02).max(1.05) / 1.27).clamp(0.84, 1.0) as f32;
                    stage.add_hero(
                        "split_bath_wc_hero",
                        wc_s,
                        y,
                        r[3] - 0.36,
                        0.0,
                        -1.0,
                        Vec3::new(wc_sx, 1.0, 1.0),
                        [1.27, 1.00, 0.66],
                        true,
                        &mut occupied,
                    );
                    placed_kinds.insert("lower_bath".into());
                    continue;
                } else if is_laundry {
                    // Laundry & Mechanical Room (3.32 x 2.78 m): side-by-side W/D + folding counter + utility sink + workbench!
                    let along_s = span_s >= span_w;
                    let wall_span = if along_s { span_s } else { span_w };
                    let lb_sx = ((wall_span - 0.16) / 2.98).clamp(0.78, 1.0) as f32;
                    let (ls, lw, lds, ldw) = if along_s {
                        if free[2] { (ms, r[2] + 0.42, 0.0, 1.0) } else { (ms, r[3] - 0.42, 0.0, -1.0) }
                    } else if free[1] {
                        (r[1] - 0.42, mw, -1.0, 0.0)
                    } else {
                        (r[0] + 0.42, mw, 1.0, 0.0)
                    };
                    if stage.add_hero(
                        "tandem_garage_laundry_bench_hero",
                        ls,
                        y,
                        lw,
                        lds,
                        ldw,
                        Vec3::new(lb_sx, 1.0, 1.0),
                        [2.98, 1.67, 0.83],
                        true,
                        &mut occupied,
                    ) {
                        laundry_bench_placed = true;
                        let lp = to_world(ls, (room.ceiling_y - 0.28).max(y + 1.95), lw + ldw * 0.36);
                        extra_lights.push(interior_practical(
                            lp.to_array(),
                            [0.0, -1.0, 0.0],
                            [0.98, 0.95, 0.89],
                            230.0,
                            6.8,
                            0.42,
                            INTERIOR_TUBE_Y_KIND,
                            false,
                        ));
                    }
                    placed_kinds.insert("laundry".into());
                    continue;
                } else if is_garden_family {
                    // Rear Garden Family Suite (4.82 x 3.52 m): walnut/emerald-tile Wet Bar + lounge sofa, rug & coffee table!
                    let wb_sx = ((span_s - 0.60).min(2.22) / 2.22).clamp(0.84, 1.0) as f32;
                    let wb_s = safe_clamp(ms - 0.35, r[0] + 1.18, r[1] - 1.18);
                    let wb_w = r[3] - 0.60;
                    stage.add_hero(
                        "rear_wet_bar_hero",
                        wb_s,
                        y,
                        wb_w,
                        0.0,
                        -1.0,
                        Vec3::new(wb_sx, 1.0, 1.0),
                        [2.22, 2.16, 1.14],
                        true,
                        &mut occupied,
                    );
                    // Warm 2800K under-shelf linear LED strips underneath both floating walnut wet-bar shelves
                    // (y = 1.41 m & 1.79 m) + soft linear wash wrapping emerald zellige tile & brass sink!
                    let wb_half_s = (2.20 * wb_sx as f64) * 0.44;
                    let wb_strip_w = wb_w + 0.44;
                    for shelf_y in [y + 1.405, y + 1.785] {
                        interactive_meta.undercab_strips.push(BasisBox {
                            basis: bs,
                            s0: wb_s - wb_half_s,
                            s1: wb_s + wb_half_s,
                            y0: shelf_y,
                            y1: shelf_y + 0.014,
                            w0: wb_strip_w - 0.014,
                            w1: wb_strip_w + 0.014,
                        });
                    }
                    let wlp = to_world(wb_s, y + 1.74, wb_w + 0.28);
                    extra_lights.push(interior_practical(
                        wlp.to_array(),
                        [0.0, -1.0, 0.0],
                        [1.0, 0.80, 0.50],
                        215.0,
                        6.4,
                        0.44,
                        INTERIOR_TUBE_Y_KIND,
                        false,
                    ));
                    let wlp_low = to_world(wb_s, y + 1.37, wb_w + 0.28);
                    extra_lights.push(interior_practical(
                        wlp_low.to_array(),
                        [0.0, -1.0, 0.0],
                        [1.0, 0.78, 0.46],
                        155.0,
                        4.8,
                        0.44,
                        INTERIOR_TUBE_Y_KIND,
                        false,
                    ));
                    // Cozy garden lounge seating facing backyard French doors (`-w`)
                    let lg_s = safe_clamp(r[0] + span_s * 0.58, r[0] + 1.25, r[1] - 1.25);
                    let lg_w = (r[2] + 1.38).min(wb_w - 1.18);
                    stage.add_hero("woven_rug_hero", lg_s, y + 0.002, lg_w, 0.0, -1.0, Vec3::new(0.82, 1.0, 0.78), [2.30, 0.02, 1.64], false, &mut occupied);
                    let sofa_w = (lg_w + 0.38).min(wb_w - 1.02);
                    if stage.add_hero("boucle_sofa_hero", lg_s, y, sofa_w, 0.0, -1.0, Vec3::new(0.92, 1.0, 1.0), [2.08, 0.86, 0.88], true, &mut occupied) {
                        let face_v = basis_vec(&bs, 0.0, -1.0);
                        let seat_yaw = face_v[0].atan2(face_v[1]);
                        for off in [-0.48_f64, 0.48_f64] {
                            let (fx, fz) = bs.at(lg_s + off, sofa_w - 0.14);
                            let (tx, tz) = bs.at(lg_s + off, sofa_w - 0.68);
                            interactive_meta.seats.push(InteractiveSeat {
                                label: "Garden Lounge Sofa".into(),
                                seat_feet: [fx, y, fz],
                                stand_feet: [tx, y, tz],
                                yaw: seat_yaw,
                                pick_min: [fx - 0.44, y + 0.18, fz - 0.44],
                                pick_max: [fx + 0.44, y + 0.88, fz + 0.44],
                            });
                        }
                        let ct_w = sofa_w - 0.94;
                        if ct_w > r[2] + 0.45 {
                            stage.add_hero("walnut_coffee_table_hero", lg_s, y, ct_w, 0.0, -1.0, Vec3::new(0.92, 1.0, 0.92), [1.14, 0.58, 0.62], true, &mut occupied);
                        }
                    }
                    placed_kinds.insert("garden_family".into());
                    continue;
                } else if kind == "bedroom" {
                    // Twin Rear Garden Bedrooms (3.66 x 3.52 m): double bed + bedside table/lamp +
                    // walnut 6-drawer dresser & mirror (`bedroom_wardrobe_dresser_hero`) + coastal print + desk/chair in bed_left!
                    let is_left_bed = id == "bed_left" || (id != "bed_right" && doelger_bed_idx == 0);
                    doelger_bed_idx += 1;
                    let outer_low_s = (r[0] - ring_smin).abs() <= (ring_smax - r[1]).abs();
                    let bed_scale = if span_s.min(span_w) < 3.1 { 0.82 } else { 0.88 };
                    let b_w = 2.33 * bed_scale as f64;
                    let b_d = 2.27 * bed_scale as f64;
                    // Headboard against exterior side wall so bed looks across room & out rear garden bay window!
                    let (bx, bw, ds, dw) = if outer_low_s {
                        (s_left_in + b_d * 0.5 + 0.04, mw - 0.06, 0.0, 1.0)
                    } else {
                        (s_right_in - b_d * 0.5 - 0.04, mw - 0.06, 0.0, -1.0)
                    };
                    let brect = [bx - b_d * 0.5, bx + b_d * 0.5, bw - b_w * 0.5, bw + b_w * 0.5];
                    if rect_clear(brect, r, room.storey, doors, flights, &occupied, 0.02, 0.52) {
                        stage.add_piece("double-bed", bx, y, bw, ds, dw, Vec3::splat(bed_scale), true, &mut occupied);
                        // Bedside table + glowing bedside lamp + framed coastal print over headboard
                        let ts = if outer_low_s { s_left_in + 0.28 } else { s_right_in - 0.28 };
                        let tw = (bw + b_w * 0.5 + 0.34).min(r[3] - 0.34);
                        if rect_clear([ts - 0.24, ts + 0.24, tw - 0.24, tw + 0.24], r, room.storey, doors, flights, &occupied, 0.02, 0.45) {
                            stage.add_piece("bedside-table", ts, y, tw, ds, dw, Vec3::splat(0.92), true, &mut occupied);
                            stage.add_piece("bedside-lamp", ts, y + 0.54, tw, ds, dw, Vec3::splat(0.94), false, &mut occupied);
                            let lp = to_world(ts + if outer_low_s { 0.16 } else { -0.16 }, y + 0.94, tw);
                            extra_lights.push(interior_practical(
                                lp.to_array(),
                                [0.0, -1.0, 0.0],
                                [1.0, 0.78, 0.48],
                                135.0,
                                5.8,
                                0.26,
                                INTERIOR_TUBE_Y_KIND,
                                false,
                            ));
                        }
                        let art_s = if outer_low_s { s_left_in + 0.04 } else { s_right_in - 0.04 };
                        stage.add_piece("framed-coastal-print", art_s, y + 1.54, bw, 0.0, if outer_low_s { 1.0 } else { -1.0 }, Vec3::splat(0.92), false, &mut occupied);
                    }
                    // Mid-century solid walnut 6-drawer dresser + framed wall mirror on opposite wall!
                    let (dr_s, dr_ds) = if outer_low_s { (r[1] - 0.26, -1.0) } else { (r[0] + 0.26, 1.0) };
                    let dr_w = safe_clamp(mw - 0.10, r[2] + 0.82, r[3] - 0.82);
                    if rect_clear([dr_s - 0.25, dr_s + 0.25, dr_w - 0.74, dr_w + 0.74], r, room.storey, doors, flights, &occupied, 0.0, 0.44) {
                        stage.add_hero("bedroom_wardrobe_dresser_hero", dr_s, y, dr_w, dr_ds, 0.0, Vec3::ONE, [1.46, 1.85, 0.49], true, &mut occupied);
                        let dlp = to_world(dr_s + dr_ds * 0.24, y + 1.32, dr_w - dr_ds * 0.48);
                        extra_lights.push(interior_practical(
                            dlp.to_array(),
                            [0.0, -1.0, 0.0],
                            [1.0, 0.78, 0.48],
                            130.0,
                            5.6,
                            0.26,
                            INTERIOR_TUBE_Y_KIND,
                            false,
                        ));
                    }
                    // Sunlit study desk & chair near rear garden bay window in Bedroom 2 (`bed_left`)
                    if is_left_bed {
                        let dk_s = if outer_low_s { r[1] - 0.92 } else { r[0] + 0.92 };
                        let dk_w = r[2] + 0.36;
                        if rect_clear([dk_s - 0.62, dk_s + 0.62, dk_w - 0.34, dk_w + 0.34], r, room.storey, doors, flights, &occupied, 0.02, 0.48) {
                            stage.add_piece("workroom-desk", dk_s, y, dk_w, 1.0, 0.0, Vec3::new(0.88, 1.0, 0.88), true, &mut occupied);
                            stage.add_piece("workroom-chair", dk_s, y, dk_w + 0.56, 0.0, -1.0, Vec3::splat(0.94), false, &mut occupied);
                        }
                    }
                    placed_kinds.insert("bedroom".into());
                    continue;
                }
            }

            match room.kind.as_str() {
                "living" => {
                    let wide_living = span_s >= 4.5 && span_w >= 4.2;

                    // 1. Hand-knotted Moroccan diamond wool rug anchoring the seating & hearth zone.
                    let rug_s = if wide_living {
                        safe_clamp(s_left_in + span_s * 0.60, s_left_in + 1.65, s_right_in - 1.45)
                    } else {
                        ms + 0.04
                    };
                    let rug_w = safe_clamp(w_front_in - 2.02, r[2] + 1.55, w_front_in - 1.35);
                    if stage.has_hero("woven_rug_hero") {
                        let (ds, dw, sx, sz) = if wide_living {
                            // 2.80 m along w, 2.35 m across s: front legs of floating sofa on rug, coffee table centered, hearth edge framed!
                            (1.0, 0.0, ((span_w - 1.75) / 2.80).clamp(0.86, 1.08) as f32, 1.12f32)
                        } else if span_w >= span_s {
                            (1.0, 0.0, ((span_w - 1.25) / 2.80).clamp(0.72, 1.05) as f32, ((span_s - 1.10) / 2.10).clamp(0.78, 1.05) as f32)
                        } else {
                            (0.0, 1.0, ((span_s - 1.25) / 2.80).clamp(0.72, 1.05) as f32, ((span_w - 1.10) / 2.10).clamp(0.78, 1.05) as f32)
                        };
                        stage.add_hero("woven_rug_hero", rug_s, y + 0.002, rug_w, ds, dw, Vec3::new(sx, 1.0, sz), [2.80, 0.02, 2.10], false, &mut occupied);
                    } else if let Some(rug) = pieces.get("sitting-room-rug") {
                        let want_s = (span_s - 0.85).clamp(1.8, 3.2);
                        let want_w = (span_w - 0.85).clamp(1.8, 2.9);
                        let (scale_x, scale_z) = if span_s >= span_w {
                            ((want_s as f32 / rug.size[0]).clamp(0.50, 0.92), (want_w as f32 / rug.size[2]).clamp(0.50, 0.92))
                        } else {
                            ((want_w as f32 / rug.size[0]).clamp(0.50, 0.92), (want_s as f32 / rug.size[2]).clamp(0.50, 0.92))
                        };
                        let (ds, dw) = if span_s >= span_w { (1.0, 0.0) } else { (0.0, 1.0) };
                        stage.add_piece("sitting-room-rug", ms, y + 0.003, mw, ds, dw, Vec3::new(scale_x, 1.0, scale_z), false, &mut occupied);
                    }

                    // 2. Classic 1940s SF Sunset plaster & zellige-tile fireplace + arched brass mirror
                    //    flush on the solid front-right wall (or outer party wall opposite entry on Doelger!).
                    let ceil_h = (room.ceiling_y - y).max(2.30);
                    let fp_sy = ((ceil_h + 0.01) / 2.49).clamp(0.96, if is_doelger { 1.16 } else { 1.12 }) as f32;
                    let fp_w = (w_front_in - 2.02).max(r[2] + 1.75);
                    let mut fp_on_right = false;
                    let doelger_fp_left = is_doelger && entry_s_mid > ms;
                    let fp_order = if doelger_fp_left {
                        [
                            (false, s_left_in + 0.24, fp_w, 1.0, 0.0, [s_left_in + 0.02, s_left_in + 0.62, fp_w - 0.84, fp_w + 0.84]),
                            (true, s_right_in - 0.22, fp_w, -1.0, 0.0, [s_right_in - 0.58, s_right_in, fp_w - 0.84, fp_w + 0.84]),
                        ]
                    } else {
                        [
                            (true, s_right_in - 0.22, fp_w, -1.0, 0.0, [s_right_in - 0.58, s_right_in, fp_w - 0.84, fp_w + 0.84]),
                            (false, s_left_in + 0.28, fp_w, 1.0, 0.0, [s_left_in + 0.06, s_left_in + 0.64, fp_w - 0.84, fp_w + 0.84]),
                        ]
                    };
                    for (is_right, fs, fw, ds, dw, rect) in fp_order {
                        if rect_clear(rect, r, room.storey, doors, flights, &occupied, 0.0, 0.45)
                            && stage.add_hero("sunset_fireplace_hero", fs, y, fw, ds, dw, Vec3::new(1.0, fp_sy, 1.0), [1.66, 2.49, 0.56], true, &mut occupied)
                        {
                            fp_on_right = is_right;
                            let hearth_s = fs + ds * 0.05;
                            let hearth_w = fw + dw * 0.05;
                            let fp_pos = to_world(hearth_s + ds * 0.24, y + 0.42, hearth_w + dw * 0.24);
                            let fp_light_idx = extra_lights.len();
                            extra_lights.push(interior_practical(
                                fp_pos.to_array(),
                                [ds as f32 * bs.u[0] as f32, 0.25, ds as f32 * bs.u[1] as f32],
                                [1.0, 0.52, 0.16],
                                280.0, // warm 2200K hearth firelight bouncing real RT GI onto hearth, table & sofa
                                6.8,
                                0.26,
                                INTERIOR_TUBE_Y_KIND,
                                false,
                            ));
                            interactive_meta.fireplace = Some(FireplaceMeta {
                                s: hearth_s,
                                y,
                                w: hearth_w,
                                ds,
                                dw,
                                light_index: fp_light_idx,
                            });
                            // Built-in fluted walnut bookshelves (`living_built_in_bookshelf_hero`)
                            // flanking the fireplace (right first, plus left if room fits cleanly!)
                            let bc_s = if is_right { s_right_in - 0.19 } else { s_left_in + 0.19 };
                            let bc_ds = if is_right { -1.0 } else { 1.0 };
                            let bs_sy = ((ceil_h - 0.02) / 2.55).clamp(0.92, 1.06) as f32;
                            let mut bookshelf_placed = false;
                            for off_w in [-1.42_f64, 1.42_f64] {
                                let bw = fw + off_w;
                                let brect = [bc_s - 0.20, bc_s + 0.20, bw - 0.54, bw + 0.54];
                                if rect_clear(brect, r, room.storey, doors, flights, &occupied, 0.0, 0.36) {
                                    if stage.add_hero(
                                        "living_built_in_bookshelf_hero",
                                        bc_s,
                                        y,
                                        bw,
                                        bc_ds,
                                        0.0,
                                        Vec3::new(1.0, bs_sy, 1.0),
                                        [1.10, 2.55, 0.36],
                                        true,
                                        &mut occupied,
                                    ) {
                                        bookshelf_placed = true;
                                    } else {
                                        stage.add_piece("stocked-bookcase", bc_s, y, bw, bc_ds, 0.0, Vec3::new(0.88, 1.0, 0.88), true, &mut occupied);
                                        bookshelf_placed = true;
                                    }
                                }
                            }
                            if !bookshelf_placed {
                                // Fallback: flush against rear living wall or opposite wall if fireplace flanks are tight
                                let fb_candidates = [
                                    (ms, r[2] + 0.20, 0.0, 1.0, [ms - 0.54, ms + 0.54, r[2] + 0.02, r[2] + 0.40]),
                                    (s_left_in + 0.19, r[2] + 0.72, 1.0, 0.0, [s_left_in + 0.01, s_left_in + 0.39, r[2] + 0.18, r[2] + 1.26]),
                                    (s_right_in - 0.19, r[2] + 0.72, -1.0, 0.0, [s_right_in - 0.39, s_right_in - 0.01, r[2] + 0.18, r[2] + 1.26]),
                                ];
                                for (bs_s, bs_w, bds, bdw, brect) in fb_candidates {
                                    if rect_clear(brect, r, room.storey, doors, flights, &occupied, 0.0, 0.36)
                                        && stage.add_hero(
                                            "living_built_in_bookshelf_hero",
                                            bs_s,
                                            y,
                                            bs_w,
                                            bds,
                                            bdw,
                                            Vec3::new(1.0, bs_sy, 1.0),
                                            [1.10, 2.55, 0.36],
                                            true,
                                            &mut occupied,
                                        )
                                    {
                                        break;
                                    }
                                }
                            }
                            break;
                        }
                    }

                    // 3. Mid-century fluted-oak credenza with sculptural stoneware vases, glowing warm linen
                    //    lamp & framed coastal artwork along the opposite gallery wall (matching 1575 43rd Ave!).
                    let cred_candidates: Vec<(f64, f64, f64, f64, f64, f64, bool)> = if wide_living {
                        if fp_on_right {
                            vec![
                                (s_left_in + 0.25, w_front_in - 2.38, 1.0, 0.0, 0.24, 0.78, true),
                                (s_left_in + 0.25, r[2] + 1.10, 1.0, 0.0, 0.24, 0.78, true),
                            ]
                        } else {
                            vec![
                                (s_right_in - 0.25, w_front_in - 2.38, -1.0, 0.0, 0.24, 0.78, true),
                                (s_right_in - 0.25, r[2] + 1.10, -1.0, 0.0, 0.24, 0.78, true),
                            ]
                        }
                    } else {
                        vec![
                            (s_left_in + 0.25, r[2] + 1.04, 1.0, 0.0, 0.24, 0.78, false),
                            (s_right_in - 0.25, r[2] + 1.04, -1.0, 0.0, 0.24, 0.78, false),
                            (s_right_in - 0.25, w_front_in - 1.08, -1.0, 0.0, 0.24, 0.78, false),
                        ]
                    };
                    for (bx, bw, ds, dw, hs, hw, _add_art) in cred_candidates {
                        let rect = [bx - hs, bx + hs, bw - hw, bw + hw];
                        if rect_clear(rect, r, room.storey, doors, flights, &occupied, 0.0, 0.58) {
                            if stage.add_hero("fluted_credenza_hero", bx, y, bw, ds, dw, Vec3::ONE, [1.54, 1.44, 0.46], true, &mut occupied) {
                                // Place motivated warm 2750K soft pool centered above the credenza's linen lamp shade
                                let lamp_s = bx + ds * 0.18;
                                let lamp_w = bw + if ds > 0.0 { -0.48 } else { 0.48 };
                                let lp = to_world(lamp_s, y + 1.34, lamp_w);
                                let lamp_idx = extra_lights.len();
                                extra_lights.push(interior_practical(
                                    lp.to_array(),
                                    [0.0, -1.0, 0.0],
                                    [1.0, 0.78, 0.46],
                                    220.0,
                                    6.2,
                                    0.26,
                                    INTERIOR_TUBE_Y_KIND,
                                    false,
                                ));
                                interactive_meta.lamps.push(DynamicLamp {
                                    label: "Living Room Lamp".into(),
                                    world_pos: [lp.x as f64, lp.y as f64, lp.z as f64],
                                    pick_min: [lp.x as f64 - 0.24, y + 0.86, lp.z as f64 - 0.24],
                                    pick_max: [lp.x as f64 + 0.24, y + 1.48, lp.z as f64 + 0.24],
                                    light_index: lamp_idx,
                                });
                                let art_y = y + 1.62;
                                let (ax, aw) = (bx - ds * 0.20, bw - dw * 0.20);
                                stage.add_piece("framed-coastal-print", ax, art_y, aw, -dw, ds, Vec3::splat(1.16), false, &mut occupied);
                                break;
                            } else {
                                stage.add_piece("oak-sideboard", bx, y, bw, ds, dw, Vec3::new(0.92, 1.0, 0.92), true, &mut occupied);
                                let lamp_w = bw + 0.34 * if ds != 0.0 { 1.0 } else { 0.0 };
                                stage.add_piece("bedside-lamp", bx, y + 0.92, lamp_w, ds, dw, Vec3::splat(1.02), false, &mut occupied);
                                let lp = to_world(bx + ds * 0.16, y + 1.28, lamp_w);
                                extra_lights.push(interior_practical(
                                    lp.to_array(),
                                    [0.0, -1.0, 0.0],
                                    [1.0, 0.78, 0.46],
                                    210.0,
                                    5.8,
                                    0.26,
                                    INTERIOR_TUBE_Y_KIND,
                                    false,
                                ));
                                break;
                            }
                        }
                    }

                    // 4. Sculpted 3-seat cream bouclé sofa (true 1:1 scale: 0.44 m seat / 0.84 m back)
                    //    with draped terracotta knit throw & accent pillows. On full-bay Sunset living rooms
                    //    (>= 4.5 m wide), float the sofa 1.9 m off the credenza wall facing the fireplace
                    //    across the Moroccan rug (golden 2.25 m hearth conversation distance + open gallery aisle!).
                    let mut sofa_placed = None;
                    let sofa_candidates: Vec<(f64, f64, f64, f64, f32, bool)> = if wide_living {
                        if fp_on_right {
                            vec![
                                (s_left_in + 1.92, fp_w, 1.0, 0.0, 1.0f32, false),
                                (s_left_in + 1.72, fp_w, 1.0, 0.0, 0.96f32, false),
                                (s_left_in + 0.48, fp_w, 1.0, 0.0, 0.96f32, true),
                            ]
                        } else {
                            vec![
                                (s_right_in - 1.92, fp_w, -1.0, 0.0, 1.0f32, false),
                                (s_right_in - 1.72, fp_w, -1.0, 0.0, 0.96f32, false),
                                (s_right_in - 0.48, fp_w, -1.0, 0.0, 0.96f32, true),
                            ]
                        }
                    } else {
                        vec![
                            (s_right_in - 0.48, w_front_in - 1.48, -1.0, 0.0, 1.0f32, true),
                            (s_right_in - 0.48, w_front_in - 1.72, -1.0, 0.0, 0.92f32, true),
                            (s_right_in - 0.48, w_front_in - 1.38, -1.0, 0.0, 0.88f32, true),
                            (s_right_in - 0.48, mw, -1.0, 0.0, 0.90f32, true),
                            (s_left_in + 0.48, w_front_in - 1.60, 1.0, 0.0, 0.94f32, true),
                            (ms, r[2] + 0.48, 0.0, 1.0, 0.92f32, true),
                        ]
                    };
                    for (sx, sw, ds, dw, w_sc, wall_backed) in sofa_candidates {
                        let hw = 1.12 * w_sc as f64;
                        let hs = 0.44;
                        let (rx, rw) = if ds != 0.0 { (hs, hw) } else { (hw, hs) };
                        let rect = [sx - rx, sx + rx, sw - rw, sw + rw];
                        if rect_clear(rect, r, room.storey, doors, flights, &occupied, 0.0, 0.42) {
                            let placed_ok = if stage.has_hero("boucle_sofa_hero") {
                                stage.add_hero("boucle_sofa_hero", sx, y, sw, ds, dw, Vec3::new(w_sc, 1.0, 1.0), [2.25, 0.86, 0.88], true, &mut occupied)
                            } else {
                                stage.add_piece("upholstered-sofa", sx, y, sw, ds, dw, Vec3::new(0.92, 1.0, w_sc), true, &mut occupied);
                                true
                            };
                            if placed_ok {
                                if wall_backed {
                                    let art_y = y + 1.54;
                                    let (ax, aw) = (sx - ds * 0.44, sw - dw * 0.44);
                                    stage.add_piece("framed-coastal-print", ax, art_y, aw, -dw, ds, Vec3::splat(0.88), false, &mut occupied);
                                }
                                // Register two interactive seats on the bouclé sofa (left & right cushions).
                                let face_v = basis_vec(&bs, ds, dw);
                                let seat_yaw = face_v[0].atan2(face_v[1]);
                                for (idx, off) in [(-0.52_f64, "Bouclé Sofa"), (0.52_f64, "Bouclé Sofa")] {
                                    let (ss, sw_p) = if ds != 0.0 { (sx + ds * 0.14, sw + idx) } else { (sx + idx, sw + dw * 0.14) };
                                    let (st_s, st_w) = (ss + ds * 0.56, sw_p + dw * 0.56);
                                    let (fx, fz) = bs.at(ss, sw_p);
                                    let (tx, tz) = bs.at(st_s, st_w);
                                    interactive_meta.seats.push(InteractiveSeat {
                                        label: off.into(),
                                        seat_feet: [fx, y, fz],
                                        stand_feet: [tx, y, tz],
                                        yaw: seat_yaw,
                                        pick_min: [fx - 0.46, y + 0.18, fz - 0.46],
                                        pick_max: [fx + 0.46, y + 0.88, fz + 0.46],
                                    });
                                }
                                sofa_placed = Some((sx, sw, ds, dw));
                                break;
                            }
                        }
                    }

                    // 5. Solid walnut pill-top coffee table styled with tray, art books & candle
                    //    (true 0.42 m height, leaving wide sunlit standing promenade on the woven rug!).
                    if let Some((sx, sw, ds, dw)) = sofa_placed {
                        let offset = if wide_living { 1.04 } else { 0.98 };
                        let (cx, cw) = (sx + ds * offset, sw + dw * offset);
                        let (hs, hw) = if ds != 0.0 { (0.34, 0.62) } else { (0.62, 0.34) };
                        let rect = [cx - hs, cx + hs, cw - hw, cw + hw];
                        if rect_clear(rect, r, room.storey, doors, flights, &occupied, 0.02, 0.50) {
                            if !stage.add_hero("walnut_coffee_table_hero", cx, y, cw, ds, dw, Vec3::ONE, [1.24, 0.58, 0.68], true, &mut occupied) {
                                stage.add_piece("coffee-table", cx, y, cw, ds, dw, Vec3::new(0.86, 1.0, 0.86), true, &mut occupied);
                                stage.add_piece("clothbound-book", cx - ds * 0.06, y + 0.42, cw - dw * 0.06 + 0.16, ds, dw, Vec3::ONE, false, &mut occupied);
                                stage.add_piece("sitting-room-coffee-cup", cx + ds * 0.08, y + 0.42, cw + dw * 0.08 - 0.16, ds, dw, Vec3::ONE, false, &mut occupied);
                            }
                        }
                    }

                    // 6. Towering 2.23 m (7.3 ft) sculptural indoor olive tree in the sunny front bay corner
                    //    (front-right sunlit corner on Doelger, matching Sheet A-03 & 1575 43rd Ave!).
                    let tree_spots = if is_doelger {
                        [
                            (s_right_in - 0.52, w_front_in - 0.58),
                            (s_left_in + 0.50, w_front_in - 0.58),
                            (s_right_in - 0.52, r[2] + 0.68),
                        ]
                    } else {
                        [
                            (s_left_in + 0.50, w_front_in - 0.58),
                            (s_right_in - 0.52, w_front_in - 0.58),
                            (s_left_in + 0.52, r[2] + 0.68),
                        ]
                    };
                    for (px, pw) in tree_spots {
                        let rect = [px - 0.28, px + 0.28, pw - 0.28, pw + 0.28];
                        if rect_clear(rect, r, room.storey, doors, flights, &occupied, 0.02, 0.40) {
                            if !stage.add_hero("olive_tree_hero", px, y, pw, 0.5, -0.86, Vec3::ONE, [0.56, 2.23, 0.56], true, &mut occupied) {
                                stage.add_piece("living-plant", px, y, pw, 1.0, 0.0, Vec3::splat(1.0), true, &mut occupied);
                            }
                            break;
                        }
                    }

                    // 7. Curved barrel bouclé accent armchair angled casually by the sunlit front bay window
                    //    (frames the bay window without crowding either the olive tree or the bouclé sofa!).
                    let chair_candidates = if wide_living {
                        [
                            (s_left_in + span_s * 0.66, w_front_in - 0.64, -0.38, -0.92),
                            (s_left_in + span_s * 0.36, w_front_in - 0.64, 0.34, -0.94),
                            (s_right_in - 0.85, w_front_in - 0.60, -0.72, -0.69),
                        ]
                    } else {
                        [
                            (ms + 0.32, w_front_in - 0.56, -0.34, -0.94),
                            (ms - 0.15, w_front_in - 0.56, 0.28, -0.96),
                            (s_right_in - 0.78, w_front_in - 0.48, -0.76, -0.65),
                        ]
                    };
                    for (ax, aw, ds, dw) in chair_candidates {
                        let rect = [ax - 0.35, ax + 0.35, aw - 0.35, aw + 0.35];
                        if rect_clear(rect, r, room.storey, doors, flights, &occupied, 0.02, 0.45)
                            && stage.add_hero("boucle_accent_chair_hero", ax, y, aw, ds, dw, Vec3::ONE, [0.78, 0.79, 0.72], true, &mut occupied)
                        {
                            let face_v = basis_vec(&bs, ds, dw);
                            let chair_yaw = face_v[0].atan2(face_v[1]);
                            let (fx, fz) = bs.at(ax + ds * 0.06, aw + dw * 0.06);
                            let (tx, tz) = bs.at(ax + ds * 0.68, aw + dw * 0.68);
                            interactive_meta.seats.push(InteractiveSeat {
                                label: "Bouclé Accent Chair".into(),
                                seat_feet: [fx, y, fz],
                                stand_feet: [tx, y, tz],
                                yaw: chair_yaw,
                                pick_min: [fx - 0.42, y + 0.18, fz - 0.42],
                                pick_max: [fx + 0.42, y + 0.84, fz + 0.42],
                            });
                            break;
                        }
                    }

                    // 7b. Large framed California coastal artwork on the rear living wall (when clear of doors)
                    //     so no large blank plaster wall stares back empty!
                    if free[2] {
                        let art_s = safe_clamp(ms, s_left_in + 0.90, s_right_in - 0.90);
                        let art_rect = [art_s - 0.45, art_s + 0.45, r[2] + 0.01, r[2] + 0.14];
                        if rect_clear(art_rect, r, room.storey, doors, flights, &occupied, 0.0, 0.35) {
                            stage.add_piece("framed-coastal-print", art_s, y + 1.58, r[2] + 0.04, 1.0, 0.0, Vec3::splat(1.18), false, &mut occupied);
                        }
                    }

                    // 7c. Tall arched brushed-brass floor lamp (`arched_brass_floor_lamp_hero`) arching warmly
                    //     over the reading nook / sofa-armchair corner + motivated 2700K warm GI pool!
                    let lamp_candidates: Vec<(f64, f64, f64, f64)> = if let Some((sx, sw, ds, dw)) = sofa_placed {
                        if ds.abs() > 0.5 {
                            vec![
                                (sx - ds * 0.34, sw + 1.34, ds * 0.72, -0.69),
                                (sx - ds * 0.34, sw - 1.34, ds * 0.72, 0.69),
                                (s_left_in + 0.34, w_front_in - 0.56, 0.72, -0.69),
                                (s_right_in - 0.34, w_front_in - 0.56, -0.72, -0.69),
                                (s_left_in + 0.38, r[2] + 0.42, 0.70, 0.71),
                                (s_right_in - 0.38, r[2] + 0.42, -0.70, 0.71),
                            ]
                        } else {
                            vec![
                                (sx + 1.32, sw - dw * 0.32, -0.70, dw * 0.71),
                                (sx - 1.32, sw - dw * 0.32, 0.70, dw * 0.71),
                                (s_left_in + 0.34, w_front_in - 0.56, 0.72, -0.69),
                                (s_right_in - 0.34, w_front_in - 0.56, -0.72, -0.69),
                                (s_left_in + 0.38, r[2] + 0.42, 0.70, 0.71),
                            ]
                        }
                    } else {
                        vec![
                            (s_left_in + 0.34, w_front_in - 0.56, 0.72, -0.69),
                            (s_right_in - 0.34, w_front_in - 0.56, -0.72, -0.69),
                            (s_left_in + 0.38, r[2] + 0.42, 0.70, 0.71),
                            (s_right_in - 0.38, r[2] + 0.42, -0.70, 0.71),
                        ]
                    };
                    for (lx, lw, lds, ldw) in lamp_candidates {
                        let rect = [lx - 0.18, lx + 0.18, lw - 0.18, lw + 0.18];
                        if rect_clear(rect, r, room.storey, doors, flights, &occupied, 0.0, 0.08)
                            && stage.add_hero(
                                "arched_brass_floor_lamp_hero",
                                lx,
                                y,
                                lw,
                                lds,
                                ldw,
                                Vec3::ONE,
                                [0.36, 2.15, 0.36],
                                true,
                                &mut occupied,
                            )
                        {
                            let dlen = lds.hypot(ldw).max(1e-4);
                            let (us, uw) = (lds / dlen, ldw / dlen);
                            let shade_p = to_world(lx + us * 0.86, y + 1.72, lw + uw * 0.86);
                            let lamp_idx = extra_lights.len();
                            extra_lights.push(interior_practical(
                                shade_p.to_array(),
                                [0.0, -1.0, 0.0],
                                [1.0, 0.78, 0.44],
                                245.0,
                                6.2,
                                0.26,
                                INTERIOR_TUBE_Y_KIND,
                                false,
                            ));
                            interactive_meta.lamps.push(DynamicLamp {
                                label: "Arched Brass Floor Lamp".into(),
                                world_pos: [shade_p.x as f64, shade_p.y as f64, shade_p.z as f64],
                                pick_min: [shade_p.x as f64 - 0.26, y + 1.48, shade_p.z as f64 - 0.26],
                                pick_max: [shade_p.x as f64 + 0.26, y + 2.02, shade_p.z as f64 + 0.26],
                                light_index: lamp_idx,
                            });
                            break;
                        }
                    }

                    // 8. Full-height pleated flax linen bay window drapery panels on slim brushed-brass rod
                    //    framing the ENTIRE front bay window expanse (outer panels clear of all glass!).
                    //    Falls back cleanly to `[s_left_in, s_right_in]` on barrel-bay living rooms whose
                    //    curved bay glazing is emitted directly as prisms rather than `entry.interior.windows`.
                    let front_wins: Vec<_> = entry
                        .interior
                        .windows
                        .iter()
                        .filter(|w| {
                            let ws = w.s1 - w.s0;
                            ws > 0.5 && w.y0 >= room.floor_y && w.y1 <= room.ceiling_y + 0.35 && (w.w0 + w.w1) * 0.5 >= r[3] - 0.85 && w.s1 > r[0] + 0.15 && w.s0 < r[1] - 0.15
                        })
                        .collect();
                    if stage.has_hero("bay_curtains_hero") {
                        let (u_s0, u_s1, max_y1, span_want) = if !front_wins.is_empty() {
                            let mut u0 = f64::INFINITY;
                            let mut u1 = f64::NEG_INFINITY;
                            let mut my1 = room.floor_y + 2.25;
                            for win in &front_wins {
                                u0 = u0.min(win.s0.max(s_left_in + 0.06));
                                u1 = u1.max(win.s1.min(s_right_in - 0.06));
                                my1 = my1.max(win.y1);
                            }
                            let pad = if wide_living { 0.84 } else { 0.44 };
                            let sw = ((u1 - u0) + pad).min((s_right_in - s_left_in) - 0.08).max(1.80);
                            (u0, u1, my1, sw)
                        } else {
                            // Barrel-bay fallback: span full interior front wall width so pleated drapes frame left & right edges!
                            let u0 = s_left_in + 0.12;
                            let u1 = s_right_in - 0.12;
                            let sw = (u1 - u0).clamp(2.20, 4.40);
                            (u0, u1, room.ceiling_y - 0.23, sw)
                        };
                        let rod_s = safe_clamp((u_s0 + u_s1) * 0.5, s_left_in + span_want * 0.5 + 0.04, s_right_in - span_want * 0.5 - 0.04);
                        let rod_y = (max_y1 + 0.14).min(room.ceiling_y - 0.09);
                        let drop_h = (rod_y - y - 0.02).clamp(2.05, 2.75);
                        let sx = (span_want / 2.60) as f32;
                        let sy = (drop_h / 2.36) as f32;
                        stage.add_hero("bay_curtains_hero", rod_s, rod_y, w_front_in - 0.145, 0.0, -1.0, Vec3::new(sx, sy, 1.0), [span_want, drop_h, 0.15], false, &mut occupied);
                    } else if let Some(blind) = pieces.get("window-linen") {
                        for win in front_wins {
                            let win_w = ((win.s1 - win.s0) - 0.04).clamp(0.55, 2.95) as f32;
                            let win_h = (win.y1 - win.y0).clamp(0.8, 2.4) as f32;
                            let want_drop = (win_h * 0.20).clamp(0.24, 0.38);
                            let sx = (win_w / blind.size[0].max(0.5)).clamp(0.22, 1.45);
                            let sy = (want_drop / blind.size[1].max(0.2)).clamp(0.30, 0.62);
                            let ws = (win.s0 + win.s1) * 0.5;
                            let ww = (win.w0.min(r[3]) - 0.04).max(r[3] - 0.14);
                            let wy = (win.y1 - 0.01).min(room.ceiling_y - 0.02);
                            stage.add_piece("window-linen", ws, wy, ww, 1.0, 0.0, Vec3::new(sx, sy, 0.68), false, &mut occupied);
                        }
                    }
                    placed_kinds.insert("living".into());
                }
                "dining" => {
                    // True 1:1 0.75 m tall beveled walnut dining table (NEVER vertically shrunk!) +
                    // 4 sculpted steam-bent walnut & cream-bouclé dining chairs (true 0.46 m seat / 0.82 m back)
                    // + glowing opal dining pendant!
                    let (ds, dw) = if span_s >= span_w { (0.0, 1.0) } else { (1.0, 0.0) };
                    let plan_scale = if span_s.max(span_w) < 3.25 { 0.88f32 } else { 0.96f32 };
                    let (fs, fw) = if dw != 0.0 {
                        (1.68 * plan_scale as f64, 0.94 * plan_scale as f64)
                    } else {
                        (0.94 * plan_scale as f64, 1.68 * plan_scale as f64)
                    };
                    let mut dt_s = ms;
                    let mut dt_w = mw;
                    if free[0] && span_s > fs + 1.35 {
                        dt_s = r[0] + fs * 0.5 + 0.58;
                    } else if free[1] && span_s > fs + 1.35 {
                        dt_s = r[1] - fs * 0.5 - 0.58;
                    } else if free[2] && span_w > fw + 1.35 {
                        dt_w = r[2] + fw * 0.5 + 0.58;
                    }
                    let rect = [dt_s - fs * 0.5, dt_s + fs * 0.5, dt_w - fw * 0.5, dt_w + fw * 0.5];
                    if rect_clear(rect, r, room.storey, doors, flights, &occupied, 0.12, 0.64) {
                        let used_hero_table = stage.add_hero(
                            "walnut_dining_table_hero",
                            dt_s,
                            y,
                            dt_w,
                            ds,
                            dw,
                            Vec3::new(plan_scale, 1.0, plan_scale), // exact 0.75 m real table height!
                            [1.68, 0.75, 0.94],
                            true,
                            &mut occupied,
                        );
                        if !used_hero_table {
                            let (p_ds, p_dw) = if span_s >= span_w { (1.0, 0.0) } else { (0.0, 1.0) };
                            stage.add_piece("oak-dining-table", dt_s, y, dt_w, p_ds, p_dw, Vec3::new(plan_scale, 1.0, plan_scale), true, &mut occupied);
                            stage.add_piece("painted-fruit-bowl", dt_s, y + 0.75, dt_w, p_ds, p_dw, Vec3::ONE, false, &mut occupied);
                        }
                        if room.ceiling_y - y > 2.2 {
                            stage.add_piece("dining-pendant", dt_s, room.ceiling_y - 0.01, dt_w, 1.0, 0.0, Vec3::new(1.0, 0.82, 1.0), false, &mut occupied);
                            let pp = to_world(dt_s, room.ceiling_y - 0.86, dt_w);
                            extra_lights.push(interior_practical(
                                pp.to_array(),
                                [0.0, -1.0, 0.0],
                                [1.0, 0.82, 0.54],
                                310.0,
                                6.8,
                                0.26,
                                INTERIOR_TUBE_Y_KIND,
                                false,
                            ));
                        }
                        // Place 4 side chairs (+ 2 head chairs = 6 total on Doelger!) at true 1.0 Y-scale!
                        let no_table: &[[f64; 4]] = &[];
                        let side_off = (if dw != 0.0 { fw } else { fs }) * 0.5 + 0.16;
                        let along_off = (if dw != 0.0 { fs } else { fw }) * 0.27;
                        let mut dining_chair_spots: Vec<(f64, f64, f64, f64)> = Vec::with_capacity(6);
                        for side in [-1.0_f64, 1.0_f64] {
                            for slot in [-1.0_f64, 1.0_f64] {
                                let (cs, cw, cds, cdw) = if dw != 0.0 {
                                    (dt_s + slot * along_off, dt_w + side * side_off, 0.0, -side)
                                } else {
                                    (dt_s + side * side_off, dt_w + slot * along_off, -side, 0.0)
                                };
                                dining_chair_spots.push((cs, cw, cds, cdw));
                            }
                        }
                        if is_doelger {
                            let head_off = (if dw != 0.0 { fs } else { fw }) * 0.5 + 0.18;
                            for end in [-1.0_f64, 1.0_f64] {
                                let (cs, cw, cds, cdw) = if dw != 0.0 {
                                    (dt_s + end * head_off, dt_w, -end, 0.0)
                                } else {
                                    (dt_s, dt_w + end * head_off, 0.0, -end)
                                };
                                dining_chair_spots.push((cs, cw, cds, cdw));
                            }
                        }
                        for (cs, cw, cds, cdw) in dining_chair_spots {
                            let crect = [cs - 0.24, cs + 0.24, cw - 0.24, cw + 0.24];
                            if rect_clear(crect, r, room.storey, doors, flights, no_table, 0.06, 0.54) {
                                let ok = stage.add_hero("sculpted_dining_chair_hero", cs, y, cw, cds, cdw, Vec3::ONE, [0.51, 0.81, 0.49], false, &mut occupied);
                                if !ok {
                                    stage.add_piece("dining-chair", cs, y, cw, cds, cdw, Vec3::new(0.94, 1.0, 0.94), false, &mut occupied);
                                }
                                let face_v = basis_vec(&bs, cds, cdw);
                                let cyaw = face_v[0].atan2(face_v[1]);
                                let (fx, fz) = bs.at(cs, cw);
                                let (tx, tz) = bs.at(cs - cds * 0.52, cw - cdw * 0.52);
                                interactive_meta.seats.push(InteractiveSeat {
                                    label: "Walnut Dining Chair".into(),
                                    seat_feet: [fx, y, fz],
                                    stand_feet: [tx, y, tz],
                                    yaw: cyaw,
                                    pick_min: [fx - 0.30, y + 0.20, fz - 0.30],
                                    pick_max: [fx + 0.30, y + 0.85, fz + 0.30],
                                });
                            }
                        }
                    }
                    // Fluted oak buffet credenza + warm linen table lamp (+ framed coastal print on Doelger!)
                    for (bx, bw, ds, dw, hs, hw) in [
                        (s_right_in - 0.24, mw, -1.0, 0.0, 0.24, 0.76),
                        (s_right_in - 0.24, r[3] - 0.86, -1.0, 0.0, 0.24, 0.76),
                        (s_left_in + 0.24, mw, 1.0, 0.0, 0.24, 0.76),
                    ] {
                        let rect = [bx - hs, bx + hs, bw - hw, bw + hw];
                        if rect_clear(rect, r, room.storey, doors, flights, &occupied, 0.0, 0.44)
                            && stage.add_hero("fluted_credenza_hero", bx, y, bw, ds, dw, Vec3::ONE, [1.54, 1.44, 0.46], true, &mut occupied)
                        {
                            let lamp_s = bx + ds * 0.18 + if dw != 0.0 { 0.48 * dw } else { 0.0 };
                            let lamp_w = bw + dw * 0.18 + if ds != 0.0 { -0.48 * ds } else { 0.0 };
                            let lp = to_world(lamp_s, y + 1.34, lamp_w);
                            let lamp_idx = extra_lights.len();
                            extra_lights.push(interior_practical(
                                lp.to_array(),
                                [0.0, -1.0, 0.0],
                                [1.0, 0.78, 0.46],
                                210.0,
                                6.0,
                                0.26,
                                INTERIOR_TUBE_Y_KIND,
                                false,
                            ));
                            interactive_meta.lamps.push(DynamicLamp {
                                label: "Dining Buffet Lamp".into(),
                                world_pos: [lp.x as f64, lp.y as f64, lp.z as f64],
                                pick_min: [lp.x as f64 - 0.24, y + 0.86, lp.z as f64 - 0.24],
                                pick_max: [lp.x as f64 + 0.24, y + 1.48, lp.z as f64 + 0.24],
                                light_index: lamp_idx,
                            });
                            if is_doelger {
                                let (ax, aw) = (bx - ds * 0.20, bw - dw * 0.20);
                                stage.add_piece("framed-coastal-print", ax, y + 1.62, aw, -dw, ds, Vec3::splat(0.95), false, &mut occupied);
                            }
                            break;
                        }
                    }
                    placed_kinds.insert("dining".into());
                }
                "kitchen" => {
                    for (ok, wx, ww, ds, dw, along_w) in [
                        (free[1], r[1] - 0.42, mw, -1.0, 0.0, true),
                        (free[0], r[0] + 0.42, mw, 1.0, 0.0, true),
                        (free[2], ms, r[2] + 0.42, 0.0, 1.0, false),
                        (free[3], ms, r[3] - 0.42, 0.0, -1.0, false),
                    ] {
                        if !ok {
                            continue;
                        }
                        let span = if along_w { span_w } else { span_s };
                        if span < 1.9 {
                            continue;
                        }
                        let (r_s, r_w) = if along_w { (wx, ww - 0.55) } else { (wx - 0.55, ww) };
                        let r_rect = [r_s - 0.42, r_s + 0.42, r_w - 0.52, r_w + 0.52];
                        if rect_clear(r_rect, r, room.storey, doors, flights, &occupied, 0.03, 0.68) {
                            stage.add_piece("oven-range", r_s, y, r_w, ds, dw, Vec3::splat(0.90), true, &mut occupied);
                            stage.add_piece("range-hood", r_s - ds * 0.08, y + 1.55, r_w - dw * 0.08, ds, dw, Vec3::splat(0.86), false, &mut occupied);
                        }
                        let (f_s, f_w) = if along_w { (wx, ww + 0.56) } else { (wx + 0.56, ww) };
                        let f_rect = [f_s - 0.44, f_s + 0.44, f_w - 0.44, f_w + 0.44];
                        if rect_clear(f_rect, r, room.storey, doors, flights, &occupied, 0.03, 0.68) {
                            stage.add_piece("enamel-refrigerator", f_s, y, f_w, ds, dw, Vec3::splat(0.90), true, &mut occupied);
                        }
                        break;
                    }
                    placed_kinds.insert("kitchen".into());
                }
                "bedroom" => {
                    let bed_scale = if span_s.min(span_w) < 2.9 { 0.78 } else { 0.86 };
                    let b_w = 2.33 * bed_scale as f64;
                    let b_d = 2.27 * bed_scale as f64;
                    for (ok, bx, bw, ds, dw, fs, fw) in [
                        (free[2], ms, r[2] + b_d * 0.5 + 0.06, -1.0, 0.0, b_w, b_d),
                        (free[0], r[0] + b_d * 0.5 + 0.06, mw, 0.0, 1.0, b_d, b_w),
                        (free[1], r[1] - b_d * 0.5 - 0.06, mw, 0.0, -1.0, b_d, b_w),
                    ] {
                        if !ok {
                            continue;
                        }
                        let rect = [bx - fs * 0.5, bx + fs * 0.5, bw - fw * 0.5, bw + fw * 0.5];
                        if rect_clear(rect, r, room.storey, doors, flights, &occupied, 0.04, 0.68) {
                            stage.add_piece("double-bed", bx, y, bw, ds, dw, Vec3::splat(bed_scale), true, &mut occupied);
                            let (ts, tw) = if ds.abs() > 0.5 {
                                (bx + b_w * 0.5 + 0.34, bw - b_d * 0.5 + 0.34)
                            } else {
                                (bx - b_d * 0.5 + 0.34, bw + b_w * 0.5 + 0.34)
                            };
                            let trect = [ts - 0.26, ts + 0.26, tw - 0.26, tw + 0.26];
                            if rect_clear(trect, r, room.storey, doors, flights, &occupied, 0.03, 0.66) {
                                stage.add_piece("bedside-table", ts, y, tw, ds, dw, Vec3::splat(0.90), true, &mut occupied);
                                stage.add_piece("bedside-lamp", ts, y + 0.54, tw, ds, dw, Vec3::splat(0.90), false, &mut occupied);
                            }
                            break;
                        }
                    }
                    placed_kinds.insert("bedroom".into());
                }
                "bath" => {
                    if free[0] && span_w >= 1.80 {
                        let rect = [r[0] + 0.03, r[0] + 0.80, mw - 0.84, mw + 0.84];
                        if rect_clear(rect, r, room.storey, doors, flights, &occupied, 0.02, 0.62) {
                            stage.add_piece("bathtub", r[0] + 0.42, y, mw, 1.0, 0.0, Vec3::splat(0.90), true, &mut occupied);
                        }
                    } else if free[2] && span_s >= 1.80 {
                        let rect = [ms - 0.84, ms + 0.84, r[2] + 0.03, r[2] + 0.80];
                        if rect_clear(rect, r, room.storey, doors, flights, &occupied, 0.02, 0.62) {
                            stage.add_piece("bathtub", ms, y, r[2] + 0.42, 0.0, 1.0, Vec3::splat(0.90), true, &mut occupied);
                        }
                    }
                    if free[1] {
                        let rect = [r[1] - 0.64, r[1] - 0.03, mw - 0.42, mw + 0.42];
                        if rect_clear(rect, r, room.storey, doors, flights, &occupied, 0.02, 0.62) {
                            stage.add_piece("washstand", r[1] - 0.34, y, mw, 0.0, -1.0, Vec3::splat(0.86), true, &mut occupied);
                        }
                    }
                    placed_kinds.insert("bath".into());
                }
                "garage" => {
                    // Park the owner's hand-built Blender sports coupe dead-center in line with the wide-open
                    // front garage door (nose facing straight out onto 37th Ave!) at true 1:1 sports-coupe
                    // proportions (1.82 m wide x 1.34 m roof height x 4.00 m long — true chest height!).
                    let door_s = entry
                        .interior
                        .garage_opening
                        .as_ref()
                        .map_or(ms, |g| (g.s0 + g.s1) * 0.5);
                    if let Some(car) = pieces.get("garage-coupe") {
                        let car_scale = Vec3::new(0.84, 0.79, 0.88);
                        let car_w = car.size[0] as f64 * car_scale.x as f64;
                        let car_l = car.size[2] as f64 * car_scale.z as f64;
                        if span_s > car_w + 0.65 && span_w > car_l + 0.85 {
                            let parked_s = safe_clamp(door_s, r[0] + car_w * 0.5 + 0.42, r[1] - car_w * 0.5 - 0.42);
                            let car_w_pos = (w_front_in - car_l * 0.5 - 0.52).max(r[2] + car_l * 0.5 + 1.00);
                            stage.add_piece("garage-coupe", parked_s, y, car_w_pos, 1.0, 0.0, car_scale, true, &mut occupied);
                        }
                    }
                    // Ceiling-mounted LiftMaster-style garage door opener motor & central galvanized T-rail!
                    if stage.has_hero("garage_opener_hero") {
                        let op_w = (w_front_in - 2.66).max(r[2] + 0.55);
                        stage.add_hero("garage_opener_hero", door_s, room.ceiling_y - 0.005, op_w, 0.0, 1.0, Vec3::ONE, [0.38, 0.35, 2.93], false, &mut occupied);
                        let wl_pos = to_world(door_s, room.ceiling_y - 0.28, op_w);
                        interactive_meta.garage_work_light_index = Some(extra_lights.len());
                        extra_lights.push(interior_practical(
                            wl_pos.to_array(),
                            [0.0, -1.0, 0.0],
                            [0.99, 0.96, 0.90],
                            0.0, // turns ON automatically when the wall button activates the garage opener!
                            9.5,
                            0.36,
                            INTERIOR_TUBE_Y_KIND,
                            false,
                        ));
                    }
                    // Reserve 6"x6" Douglas fir structural posts in occupied rects so racks/buttons stay clear
                    if is_doelger {
                        for (ps, pw) in doelger_garage_post_positions(entry) {
                            occupied.push([ps - 0.18, ps + 0.18, pw - 0.18, pw + 0.18]);
                        }
                    }
                    // Authentic 4-tier steel & plywood garage storage rack stocked with totes, boxes & red toolbox!
                    for (ok, gx, gw, ds, dw, hs, hw) in [
                        (free[1], s_right_in - 0.26, r[2] + 1.12, -1.0, 0.0, 0.24, 0.75),
                        (free[0], s_left_in + 0.26, r[2] + 1.12, 1.0, 0.0, 0.24, 0.75),
                        (free[1], s_right_in - 0.26, mw, -1.0, 0.0, 0.24, 0.75),
                    ] {
                        if !ok {
                            continue;
                        }
                        let rect = [gx - hs, gx + hs, gw - hw, gw + hw];
                        if rect_clear(rect, r, room.storey, doors, flights, &occupied, 0.0, 0.55) {
                            if !stage.add_hero("garage_utility_rack_hero", gx, y, gw, ds, dw, Vec3::ONE, [1.46, 2.00, 0.46], true, &mut occupied) {
                                stage.add_piece("oak-sideboard", gx, y, gw, ds, dw, Vec3::splat(0.88), true, &mut occupied);
                            }
                            break;
                        }
                    }
                    // Fallback: if no separate `laundry_mech` room exists in this Doelger plan, place the
                    // W/D + utility sink + Douglas fir workbench along a clear side/rear wall in the tandem bay!
                    if is_doelger && !laundry_bench_placed && !rooms.iter().any(|rm| rm.id == "laundry_mech" || (rm.storey == 0 && matches!(rm.kind.as_str(), "laundry" | "utility"))) {
                        for (ls, lw, ds, dw, hs, hw) in [
                            (s_left_in + 0.44, r[2] + 1.85, 1.0, 0.0, 0.44, 1.50),
                            (s_right_in - 0.44, r[2] + 1.85, -1.0, 0.0, 0.44, 1.50),
                        ] {
                            let rect = [ls - hs, ls + hs, lw - hw, lw + hw];
                            if rect_clear(rect, r, room.storey, doors, flights, &occupied, 0.02, 0.55)
                                && stage.add_hero("tandem_garage_laundry_bench_hero", ls, y, lw, ds, dw, Vec3::ONE, [2.98, 1.67, 0.83], true, &mut occupied)
                            {
                                laundry_bench_placed = true;
                                break;
                            }
                        }
                    }
                    interactive_meta.garage_occupied = occupied.clone();
                    placed_kinds.insert("garage".into());
                }
                "entry" => {
                    for (px, pw) in [(r[0] + 0.34, r[3] - 0.34), (r[1] - 0.34, r[3] - 0.34)] {
                        let rect = [px - 0.25, px + 0.25, pw - 0.25, pw + 0.25];
                        if rect_clear(rect, r, room.storey, doors, flights, &occupied, 0.03, 0.65) {
                            stage.add_piece("kitchen-plant", px, y, pw, 1.0, 0.0, Vec3::splat(1.10), false, &mut occupied);
                            break;
                        }
                    }
                }
                _ => {}
            }
        }

        // Soft studio-area overhead fills + motivated warm practicals, with generous radii so
        // illumination wraps cleanly around curved furniture & plaster walls with zero halo rings.
        let mut lights = extra_lights;
        for fx in &entry.interior.fixtures {
            let (colour, candela, range, half_len, drop_y) = match fx.kind {
                1 => ([1.0, 0.92, 0.80], 240.0, 7.6, 0.34, 0.26), // Kitchen / Bath architectural 3400K
                2 => ([0.97, 0.96, 0.93], 290.0, 9.6, 0.52, 0.28), // Garage / Utility clean daylight 3700K
                3 => ([1.0, 0.84, 0.56], 360.0, 7.4, 0.24, 0.14), // Inviting porch soffit lantern 2800K
                _ => ([1.0, 0.86, 0.64], 220.0, 8.6, 0.38, 0.26), // Living / Dining / Bedroom / Hall 2900K soft fill
            };
            interactive_meta.fixture_light_indices.push(lights.len());
            lights.push(interior_practical(
                [fx.pos[0] as f32, (fx.pos[1] - drop_y) as f32, fx.pos[2] as f32],
                [0.0, -1.0, 0.0],
                colour,
                candela,
                range,
                half_len,
                INTERIOR_TUBE_Y_KIND,
                false,
            ));
        }

        let Stage { placed, hero_placements, colliders, .. } = stage;
        let volume = build_house_volume(entry);
        // (`--interior-light`) here, so the switches' own uploads carry the same lamps
        if eo_render::room_base::asked() {
            use eo_render::room_base::{HOME_LM, KITCHEN_LM, PORCH_LM, fitting, lamp};
            // the added fills are home lamps; each ceiling fitting by its room
            for l in lights.iter_mut() {
                *l = lamp(fitting(*l, HOME_LM));
            }
            for (fx, &i) in entry.interior.fixtures.iter().zip(&interactive_meta.fixture_light_indices) {
                let lumens = match fx.kind {
                    1 | 2 => KITCHEN_LM,
                    3 => PORCH_LM,
                    _ => HOME_LM,
                };
                lights[i] = fitting(lights[i], lumens);
            }
        }
        let interior_probes = build_house_probes(entry);

        let hero_keys: Vec<&str> = hero_placements.iter().map(|(k, _)| *k).collect();
        eprintln!(
            "stucco house interior: building {} ({}) furnished with {} base + {} UV0 hero pieces {:?} across {:?}, {} windows, {} warm lights, {} local probes",
            entry.building,
            entry.interior.template.unwrap_or("open"),
            placed.len(),
            hero_placements.len(),
            hero_keys,
            placed_kinds,
            entry.interior.windows.len(),
            lights.len(),
            interior_probes.len()
        );

        Ok((
            Self {
                building: entry.building,
                entry: entry.clone(),
                shell_mats,
                pieces,
                placed,
                hero_placements,
                resolved_mats,
                lights,
                volume,
                interior_probes,
                uv4k_specs,
                colliders,
                interactive_meta,
            },
            hero_lib,
        ))
    }

    /// Native 4K BC7/BC5 `uv4k` texture specs for all loaded Sunset interior hero GLBs.
    pub fn uv4k_specs(&self) -> &[crate::cc0_runtime::GlbUv4kSpec] {
        &self.uv4k_specs
    }

    /// Append the 4K CC0 PBR architectural interior shell, transparent window glazing, Cycles-baked
    /// `F_UV0_MAPS` interior heroes, placed Blender furniture meshes, and closed dynamic doors /
    /// wrought-iron tunnel gate / garage wall button / switches / hearth flames into `scene`,
    /// returning `(objects_added, dynamic_handles)`.
    pub fn append(&self, scene: &mut Scene, materials: &MaterialTable, hero_lib: Option<&Uv0HeroLibrary>) -> (usize, StuccoHouseDynamic) {
        let is_doelger = is_doelger_plan(&self.entry);
        let doelger_portal = has_doelger_portal(&self.entry);
        let use_speakeasy_hero = (is_doelger || doelger_portal)
            && hero_lib.is_some_and(|l| l.get("doelger_speakeasy_door_hero").is_some());
        let (mut objects_added, mut dyn_handles) = self.append_architecture(scene, !use_speakeasy_hero);
        if use_speakeasy_hero && let Some(lib) = hero_lib {
            objects_added += emit_dynamic_doelger_front_door(scene, materials, lib, &self.entry, self.shell_mats, &mut dyn_handles);
        }
        if doelger_portal {
            objects_added += emit_dynamic_entry_gate(scene, materials, hero_lib, &self.entry, self.shell_mats, &mut dyn_handles);
        }
        if let Some(lib) = hero_lib {
            let mut stats = Uv0HeroStats::default();
            for &(key, placement) in &self.hero_placements {
                if lib.append_instance(scene, materials, key, placement, &mut stats) {
                    objects_added += 1;
                }
            }
            if stats.instances > 0 {
                eprintln!(
                    "stucco house interior heroes: placed {} Cycles-baked F_UV0_MAPS instances ({} tris)",
                    stats.instances, stats.triangles
                );
            }
        }
        for inst in &self.placed {
            let Some(pm) = self.pieces.get(inst.piece_key) else { continue };
            let Some(mats) = self.resolved_mats.get(inst.piece_key) else { continue };
            let rot = Mat3::from_rotation_y(inst.yaw);
            let scale_mat = Mat3::from_diagonal(inst.scale);
            let lin = rot * scale_mat;
            let norm_mat = rot * Mat3::from_diagonal(Vec3::new(1.0 / inst.scale.x, 1.0 / inst.scale.y, 1.0 / inst.scale.z));

            // Bake each part's exact authored color into vertex colors for 4K CC0 PBR `F_VERTEX_COLOUR` materials.
            let mut vcols = vec![0xffff_ffffu32; pm.model.positions.len()];
            for part in &pm.model.parts {
                let (_, vcol, _) = mats.get(part.material as usize).copied().unwrap_or((0, 0xffff_ffff, false));
                let start = part.first_index as usize;
                let end = (start + part.index_count as usize).min(pm.model.indices.len());
                for &ix in &pm.model.indices[start..end] {
                    if let Some(slot) = vcols.get_mut(ix as usize) {
                        *slot = vcol;
                    }
                }
            }

            let base_vertex = scene.vertices.len() as i32;
            let first_index = scene.indices.len() as u32;
            for ((&p, &n), &color) in pm.model.positions.iter().zip(&pm.model.normals).zip(&vcols) {
                let local = Vec3::from_array(p) - pm.pivot;
                let world = inst.world_pos + lin * local;
                let wn = (norm_mat * eo_assets::glb::unpack_normal(n)).normalize_or(Vec3::Y);
                scene.vertices.push(Vertex {
                    pos: world.to_array(),
                    normal: eo_assets::glb::pack_normal(wn),
                    color,
                });
            }
            scene.indices.extend_from_slice(&pm.model.indices);
            for part in &pm.model.parts {
                let mut lo = Vec3::splat(f32::INFINITY);
                let mut hi = Vec3::splat(f32::NEG_INFINITY);
                for x in [part.min[0], part.max[0]] {
                    for y in [part.min[1], part.max[1]] {
                        for z in [part.min[2], part.max[2]] {
                            let w = inst.world_pos + lin * (Vec3::new(x, y, z) - pm.pivot);
                            lo = lo.min(w);
                            hi = hi.max(w);
                        }
                    }
                }
                let (mat_id, _, is_blend) = mats.get(part.material as usize).copied().unwrap_or((0, 0xffff_ffff, false));
                let mut obj = GpuObject::new(
                    ObjectKind::Model,
                    lo.to_array(),
                    hi.to_array(),
                    first_index + part.first_index,
                    part.index_count,
                    base_vertex,
                );
                if is_blend {
                    obj.kind |= BLEND_BIT;
                }
                obj.material = mat_id;
                scene.objects.push(obj);
                objects_added += 1;
            }
        }
        (objects_added, dyn_handles)
    }

    /// Emit the 4K CC0 PBR interior architectural surfaces, dynamic closed doors (front interior liner,
    /// hinged interior doors, 4-panel sectional garage door), physical garage wall button, room light
    /// switches, and fireplace hearth flames.
    fn append_architecture(&self, scene: &mut Scene, emit_legacy_front_door: bool) -> (usize, StuccoHouseDynamic) {
        let inner = &self.entry.interior;
        let bs = self.entry.door.basis;
        let sm = self.shell_mats;

        let mut by_mat: HashMap<u32, MeshBuf> = HashMap::new();

        let push_flat = |mat: u32, poly: &[[f64; 2]], y: f32, up: bool, rgb: u32, map: &mut HashMap<u32, MeshBuf>| {
            let tri = eo_render::enterable::triangulate_ring(poly);
            if tri.is_empty() {
                return;
            }
            let buf = map.entry(mat).or_insert_with(|| MeshBuf { verts: vec![], idx: vec![] });
            let o = buf.verts.len() as u32;
            let normal = eo_assets::glb::pack_normal(if up { Vec3::Y } else { -Vec3::Y });
            let color = pack_srgb(rgb);
            for p in poly {
                buf.verts.push(Vertex { pos: [p[0] as f32, y, p[1] as f32], normal, color });
            }
            for t in tri.chunks_exact(3) {
                buf.idx.extend_from_slice(&[o + t[0], o + t[1], o + t[2]]);
            }
        };

        let push_box = |mat: u32, bx: &BasisBox, rgb: u32, map: &mut HashMap<u32, MeshBuf>| {
            let buf = map.entry(mat).or_insert_with(|| MeshBuf { verts: vec![], idx: vec![] });
            let c = |s: f64, w: f64| {
                let (x, z) = bx.basis.at(s, w);
                [x, z]
            };
            let q = [c(bx.s0, bx.w0), c(bx.s1, bx.w0), c(bx.s1, bx.w1), c(bx.s0, bx.w1)];
            let (y0, y1) = (bx.y0 as f32, bx.y1 as f32);
            let color = pack_srgb(rgb);
            let p = |pt: [f64; 2], y: f32| [pt[0] as f32, y, pt[1] as f32];
            let centre = Vec3::new(((q[0][0] + q[2][0]) * 0.5) as f32, (y0 + y1) * 0.5, ((q[0][1] + q[2][1]) * 0.5) as f32);
            let mut face = |corners: [[f32; 3]; 4]| {
                let (a, b, c) = (Vec3::from(corners[0]), Vec3::from(corners[1]), Vec3::from(corners[2]));
                let mid = corners.iter().fold(Vec3::ZERO, |m, k| m + Vec3::from(*k)) * 0.25;
                let mut n = (b - a).cross(c - a).normalize_or(Vec3::Y);
                if n.dot(mid - centre) < 0.0 {
                    n = -n;
                }
                let normal = eo_assets::glb::pack_normal(n);
                let o = buf.verts.len() as u32;
                for k in corners {
                    buf.verts.push(Vertex { pos: k, normal, color });
                }
                buf.idx.extend_from_slice(&[o, o + 1, o + 2, o, o + 2, o + 3]);
            };
            face([p(q[0], y1), p(q[3], y1), p(q[2], y1), p(q[1], y1)]);
            face([p(q[0], y0), p(q[1], y0), p(q[2], y0), p(q[3], y0)]);
            for e in 0..4 {
                let (a, b) = (q[e], q[(e + 1) % 4]);
                face([p(a, y0), p(a, y1), p(b, y1), p(b, y0)]);
            }
        };

        // 1. Structural upper-storey subfloors (dark oak groove bed beneath narrow-strip floorboards).
        for (fk, (y, polys)) in inner.floors.iter().enumerate() {
            if fk == 0 {
                continue;
            }
            for poly in polys {
                push_flat(sm.oak, poly, *y as f32, true, 0x865d38, &mut by_mat);
            }
        }

        // 2. Per-room finished floors: rich warm honey-amber narrow-strip oiled-oak floorboards,
        //    warm Sunset terracotta/ceramic tiles, and authentic 4K worn troweled garage concrete.
        for r in &inner.rooms {
            if r.kind == "stair" {
                continue;
            }
            let [s0, s1, w0, w1] = r.rect;
            if s1 - s0 < 0.1 || w1 - w0 < 0.1 {
                continue;
            }
            let y_top = (r.floor_y + if r.storey == 0 { 0.032 } else { 0.003 }) as f32;
            match r.floor_mat {
                FloorMaterial::OakHardwood | FloorMaterial::FirHardwood => {
                    let base_rgb = if r.floor_mat == FloorMaterial::OakHardwood { 0xc68e52 } else { 0xb57f48 };
                    let strip_w = 0.125;
                    let plank_len = 1.65;
                    let mut col_idx = 0i32;
                    let mut cs = s0;
                    while cs < s1 - 1e-4 {
                        let ns = (cs + strip_w).min(s1);
                        let stagger = ((col_idx.unsigned_abs() % 3) as f64) * 0.55;
                        let mut cw = w0;
                        let mut row_idx = 0i32;
                        while cw < w1 - 1e-4 {
                            let step = if row_idx == 0 { plank_len - stagger } else { plank_len };
                            let nw = (cw + step).min(w1);
                            let h = board_hash(col_idx, row_idx);
                            let mul = 0.86 + h * 0.26;
                            let rgb = shift_rgb(base_rgb, mul);
                            let c = |s: f64, w: f64| {
                                let (x, z) = bs.at(s, w);
                                [x, z]
                            };
                            let gap = 0.002;
                            let quad = [c(cs + gap, cw + gap), c(ns - gap, cw + gap), c(ns - gap, nw - gap), c(cs + gap, nw - gap)];
                            if (ns - cs) > 0.01 && (nw - cw) > 0.01 {
                                push_flat(sm.oak, &quad, y_top, true, rgb, &mut by_mat);
                            }
                            cw = nw;
                            row_idx += 1;
                        }
                        cs = ns;
                        col_idx += 1;
                    }
                }
                FloorMaterial::CeramicTile | FloorMaterial::KitchenTile | FloorMaterial::QuarryTile => {
                    let (base_rgb, tile_sz) = match r.floor_mat {
                        FloorMaterial::CeramicTile => (0xe2ddd0, 0.28),
                        FloorMaterial::KitchenTile => (0xd8cfbd, 0.34),
                        FloorMaterial::QuarryTile => (0xb67d58, 0.30),
                        _ => (0xe2ddd0, 0.30),
                    };
                    let c = |s: f64, w: f64| {
                        let (x, z) = bs.at(s, w);
                        [x, z]
                    };
                    push_flat(sm.concrete, &[c(s0, w0), c(s1, w0), c(s1, w1), c(s0, w1)], y_top - 0.001, true, 0x867c70, &mut by_mat);
                    let mut ci = 0i32;
                    let mut cs = s0;
                    while cs < s1 - 1e-4 {
                        let ns = (cs + tile_sz).min(s1);
                        let mut ri = 0i32;
                        let mut cw = w0;
                        while cw < w1 - 1e-4 {
                            let nw = (cw + tile_sz).min(w1);
                            let mul = 0.92 + board_hash(ci, ri) * 0.14;
                            let gap = 0.004;
                            if (ns - cs) > 0.02 && (nw - cw) > 0.02 {
                                push_flat(sm.tile, &[c(cs + gap, cw + gap), c(ns - gap, cw + gap), c(ns - gap, nw - gap), c(cs + gap, nw - gap)], y_top, true, shift_rgb(base_rgb, mul), &mut by_mat);
                            }
                            cw = nw;
                            ri += 1;
                        }
                        cs = ns;
                        ci += 1;
                    }
                }
                FloorMaterial::SealedConcrete => {
                    let c = |s: f64, w: f64| {
                        let (x, z) = bs.at(s, w);
                        [x, z]
                    };
                    push_flat(sm.garage_floor, &[c(s0, w0), c(s1, w0), c(s1, w1), c(s0, w1)], y_top, true, 0xa8a49c, &mut by_mat);
                }
            }
        }

        // 3. Smooth warm-ivory hand-troweled plaster ceilings across all storeys (including top storey).
        for (cy, crgb, polys) in &inner.ceilings {
            for poly in polys {
                push_flat(sm.plaster, poly, *cy as f32, false, *crgb, &mut by_mat);
            }
        }

        // 4. Hand-troweled warm buttery-cream plaster upper-storey partitions + crisp white garage walls.
        let upper_y = inner.floors.get(1).map_or(self.entry.sill, |f| f.0) - 0.4;
        let warm_plaster_rgb = 0xf4ebd6;
        for bx in &inner.walls {
            if bx.y0 < upper_y {
                push_box(sm.garage_wall, bx, 0xf0ede6, &mut by_mat);
            } else {
                push_box(sm.plaster, bx, warm_plaster_rgb, &mut by_mat);
            }
        }
        // Clean interior wall liners on exterior-facing front & side walls (clipped strictly around
        // every window and open garage doorway) so real interior warm-cream plaster / painted garage
        // drywall replaces the exterior stucco face (eliminating cool grey wall cast and damp bands).
        let subtract_2d = |rects: Vec<[f64; 4]>, hole: [f64; 4]| -> Vec<[f64; 4]> {
            let mut out = Vec::with_capacity(rects.len() + 4);
            for r in rects {
                if hole[1] <= r[0] || hole[0] >= r[1] || hole[3] <= r[2] || hole[2] >= r[3] {
                    out.push(r);
                    continue;
                }
                if hole[0] > r[0] + 0.02 {
                    out.push([r[0], hole[0], r[2], r[3]]);
                }
                if hole[1] < r[1] - 0.02 {
                    out.push([hole[1], r[1], r[2], r[3]]);
                }
                let (sa, sb) = (r[0].max(hole[0]), r[1].min(hole[1]));
                if sb > sa + 0.02 {
                    if hole[2] > r[2] + 0.02 {
                        out.push([sa, sb, r[2], hole[2]]);
                    }
                    if hole[3] < r[3] - 0.02 {
                        out.push([sa, sb, hole[3], r[3]]);
                    }
                }
            }
            out
        };
        let mouth_w = (self.entry.mouth[0] - bs.origin[0]) * bs.n[0] + (self.entry.mouth[1] - bs.origin[1]) * bs.n[1];
        // Clean interior wall liners on EVERY room's exposed exterior front/side/rear walls
        // (clipped strictly around every doorway, window, and open garage doorway via `subtract_2d`)
        // so spotless warm buttery-cream plaster (upper floor) and crisp white garage drywall (ground
        // floor) completely cover the pastel-blue exterior stucco face inside every single room!
        for room in &inner.rooms {
            let r = room.rect;
            let (y0, y1) = (room.floor_y, room.ceiling_y);
            if y1 - y0 < 0.5 || r[1] - r[0] < 0.3 || r[3] - r[2] < 0.3 {
                continue;
            }
            if room.kind == "landing"
                || room.kind == "patio"
                || room.kind == "lightwell"
                || room.id == "center_patio"
                || room.id == "entry_void"
                || room.id.ends_with("_bay_floor")
                || (room.kind == "stair" && room.storey == 0 && room.id == "entry_stair")
            {
                continue;
            }
            let (mat, rgb) = if room.storey == 0 {
                (sm.garage_wall, 0xf0ede6)
            } else {
                (sm.plaster, warm_plaster_rgb)
            };
            let w_front_in = r[3].min(mouth_w - 0.295);
            let w_hi = if r[3] > mouth_w - 1.5 { w_front_in } else { r[3] - 0.01 };
            let has_non_stair_room_at = |s_probe: f64, w_probe: f64| {
                inner.rooms.iter().any(|o| {
                    o.storey == room.storey
                        && o.id != room.id
                        && o.kind != "stair"
                        && !o.id.ends_with("_bay_floor")
                        && s_probe >= o.rect[0] - 0.05
                        && s_probe <= o.rect[1] + 0.05
                        && w_probe >= o.rect[2] - 0.05
                        && w_probe <= o.rect[3] + 0.05
                })
            };
            let has_wall_near_s = |s_wall: f64| {
                inner.walls.iter().any(|w| {
                    w.y1 > y0 + 0.3
                        && w.y0 < y1 - 0.3
                        && (w.s1 - w.s0) < 0.35
                        && ((w.s0 + w.s1) * 0.5 - s_wall).abs() < 0.16
                        && w.w1 > r[2] + 0.25
                        && w.w0 < r[3] - 0.25
                })
            };
            let emit_side_liner = |s_wall: f64, s0_box: f64, s1_box: f64, map: &mut HashMap<u32, MeshBuf>| {
                let mut panels = vec![[r[2] + 0.01, w_hi, y0, y1]];
                // On L-shaped multi-rect garages (`tandem_garage` + `tandem_garage_wing_1`), never
                // place a drywall liner across an open internal seam shared with another garage wing.
                if room.kind == "garage" {
                    for o in inner.rooms.iter().filter(|o| o.storey == room.storey && o.id != room.id && o.kind == "garage") {
                        if (o.rect[0] - s_wall).abs() < 0.16 || (o.rect[1] - s_wall).abs() < 0.16 {
                            panels = subtract_2d(panels, [o.rect[2] - 0.05, o.rect[3] + 0.05, y0 - 0.05, y1 + 0.05]);
                        }
                    }
                }
                for d in inner.doors.iter().filter(|d| d.storey == room.storey && d.along_s && (d.at[0] - s_wall).abs() < 0.35) {
                    let half = d.width * 0.5 + 0.02;
                    let door_top = if d.width > 1.15 { y1 } else { (y0 + 2.08).min(y1) };
                    panels = subtract_2d(panels, [d.at[1] - half, d.at[1] + half, y0 - 0.05, door_top]);
                }
                for win in &inner.windows {
                    if win.y1 > y0 && win.y0 < y1 && (win.s1 - win.s0) < (win.w1 - win.w0) && ((win.s0 + win.s1) * 0.5 - s_wall).abs() < 0.45 {
                        panels = subtract_2d(panels, [win.w0 - 0.02, win.w1 + 0.02, win.y0 - 0.02, win.y1 + 0.02]);
                    }
                }
                for p in panels {
                    if p[1] - p[0] > 0.04 && p[3] - p[2] > 0.04 {
                        push_box(mat, &BasisBox { basis: bs, s0: s0_box, s1: s1_box, y0: p[2], y1: p[3], w0: p[0], w1: p[1] }, rgb, map);
                    }
                }
            };
            let w_mid = (r[2] + r[3]) * 0.5;
            // Use 0.070 m liner depth on exterior side walls (0.036 m inside narrow stairwells) so
            // slightly non-orthogonal surveyed SF building footprints never poke exterior blue stucco
            // through the warm interior cream plaster / white garage drywall!
            let side_d = if room.kind == "stair" { 0.036 } else { 0.072 };
            if room.kind == "garage" || (!has_wall_near_s(r[0]) && !has_non_stair_room_at(r[0] - 0.35, w_mid)) {
                emit_side_liner(r[0], r[0] - 0.005, r[0] + side_d, &mut by_mat);
            }
            if room.kind == "garage" || (!has_wall_near_s(r[1]) && !has_non_stair_room_at(r[1] + 0.35, w_mid)) {
                emit_side_liner(r[1], r[1] - side_d, r[1] + 0.005, &mut by_mat);
            }
            // Front exterior wall liner (`w_front_in` extended 0.055 m inward to stay proud of any
            // subtle survey skew across the 8 m facade) for every front-facing room, cleanly cut
            // around every front window AND the wide-open garage doorway!
            if room.kind != "stair" && r[3] > mouth_w - 1.5 && !has_non_stair_room_at((r[0] + r[1]) * 0.5, r[3] + 0.35) {
                let s_lo = r[0] + 0.002;
                let s_hi = r[1] - 0.002;
                let mut panels = vec![[s_lo, s_hi, y0, y1]];
                for win in &inner.windows {
                    if win.y1 > y0 && win.y0 < y1 && (win.w0 + win.w1) * 0.5 >= w_front_in - 0.65 {
                        panels = subtract_2d(panels, [win.s0 - 0.01, win.s1 + 0.01, win.y0 - 0.01, win.y1 + 0.01]);
                    }
                }
                // Subtract projecting front curved/canted bay-window openings so the warm cream
                // front wall plaster wraps cleanly around the bay sill, head, and piers without
                // ever occluding the walk-in bay glazing.
                if !inner.bay_glass_facets.is_empty() {
                    let (mut bs0, mut bs1, mut by0, mut by1) = (f64::INFINITY, f64::NEG_INFINITY, f64::INFINITY, f64::NEG_INFINITY);
                    for f in &inner.bay_glass_facets {
                        let wa = (f.p0[0] - bs.origin[0]) * bs.n[0] + (f.p0[1] - bs.origin[1]) * bs.n[1];
                        let wb = (f.p1[0] - bs.origin[0]) * bs.n[0] + (f.p1[1] - bs.origin[1]) * bs.n[1];
                        if wa.max(wb) > w_front_in - 0.15 && f.y1 > y0 && f.y0 < y1 {
                            let sa = (f.p0[0] - bs.origin[0]) * bs.u[0] + (f.p0[1] - bs.origin[1]) * bs.u[1];
                            let sb = (f.p1[0] - bs.origin[0]) * bs.u[0] + (f.p1[1] - bs.origin[1]) * bs.u[1];
                            bs0 = bs0.min(sa.min(sb));
                            bs1 = bs1.max(sa.max(sb));
                            by0 = by0.min(f.y0);
                            by1 = by1.max(f.y1);
                        }
                    }
                    if bs1 > bs0 + 0.2 && by1 > by0 + 0.2 {
                        panels = subtract_2d(panels, [bs0 - 0.02, bs1 + 0.02, by0 - 0.02, by1 + 0.02]);
                    }
                }
                if room.kind == "garage" {
                    if let Some(go) = &inner.garage_opening {
                        panels = subtract_2d(panels, [go.s0 - 0.02, go.s1 + 0.02, y0 - 0.05, go.y1 + 0.02]);
                    }
                } else {
                    for d in inner.doors.iter().filter(|d| d.storey == room.storey && !d.along_s && (d.at[1] - r[3]).abs() < 0.35) {
                        let half = d.width * 0.5 + 0.02;
                        let door_top = if d.width > 1.15 { y1 } else { (y0 + 2.08).min(y1) };
                        panels = subtract_2d(panels, [d.at[0] - half, d.at[0] + half, y0 - 0.05, door_top]);
                    }
                }
                for p in panels {
                    if p[1] - p[0] > 0.04 && p[3] - p[2] > 0.04 {
                        push_box(
                            mat,
                            &BasisBox { basis: bs, s0: p[0], s1: p[1], y0: p[2], y1: p[3], w0: w_front_in - 0.055, w1: w_front_in + 0.008 },
                            rgb,
                            &mut by_mat,
                        );
                    }
                }
            }
        }
        for bx in &inner.leaves {
            push_box(sm.trim, bx, 0xf2ece0, &mut by_mat);
        }

        // 5. Architectural trim: baseboards, crown moulding, doorway casings, header panels.
        for tb in &inner.trim_boxes {
            let (mat, rgb) = if tb.rgb == inner.wall_rgb {
                (sm.plaster, warm_plaster_rgb)
            } else {
                (sm.trim, tb.rgb)
            };
            push_box(mat, &tb.bx, rgb, &mut by_mat);
        }

        // 6. Interior painted-wood window casings, protruding sills & aprons + crystal-clear architectural thin glass!
        let mouth_w_front = (self.entry.mouth[0] - bs.origin[0]) * bs.n[0] + (self.entry.mouth[1] - bs.origin[1]) * bs.n[1];
        let mut glass_buf = MeshBuf { verts: vec![], idx: vec![] };
        for win in &inner.windows {
            let ds = (win.s1 - win.s0).abs();
            let dw = (win.w1 - win.w0).abs();
            let along_s = ds >= dw;
            let cw = 0.085;
            let cd = 0.028;
            let trim_rgb = 0xf6f2ea;
            if along_s {
                // Window sits on a front/rear wall (`w ≈ const`). Wrap spotless painted-wood interior
                // jambs, casing, protruding stool & apron cleanly through the full interior reveal.
                let is_front_win = (win.w0 + win.w1) * 0.5 > mouth_w_front - 0.8;
                let w_in = if is_front_win {
                    (win.w0 - 0.02).min(mouth_w_front - 0.352)
                } else {
                    win.w0 - 0.02
                };
                let w_jamb_out = win.w1 - 0.01;
                let casing = |s0: f64, s1: f64, y0: f64, y1: f64, d_extra: f64| BasisBox {
                    basis: bs,
                    s0,
                    s1,
                    y0,
                    y1,
                    w0: w_in - cd - d_extra,
                    w1: w_in + 0.03,
                };
                // Left/right side casings, top header, protruding sill, lower apron.
                push_box(sm.trim, &casing(win.s0 - cw, win.s0 + 0.015, win.y0, win.y1 + cw, 0.0), trim_rgb, &mut by_mat);
                push_box(sm.trim, &casing(win.s1 - 0.015, win.s1 + cw, win.y0, win.y1 + cw, 0.0), trim_rgb, &mut by_mat);
                push_box(sm.trim, &casing(win.s0 - cw, win.s1 + cw, win.y1 - 0.015, win.y1 + cw, 0.008), trim_rgb, &mut by_mat);
                push_box(sm.trim, &casing(win.s0 - cw - 0.02, win.s1 + cw + 0.02, win.y0 - 0.036, win.y0 + 0.018, 0.045), trim_rgb, &mut by_mat);
                push_box(sm.trim, &casing(win.s0 - cw, win.s1 + cw, win.y0 - 0.10, win.y0 - 0.036, 0.004), trim_rgb, &mut by_mat);
                // Clean painted interior reveal liners (left, right, top, sill board) spanning wall thickness.
                if w_jamb_out > w_in + 0.02 {
                    push_box(sm.trim, &BasisBox { basis: bs, s0: win.s0, s1: win.s0 + 0.022, y0: win.y0, y1: win.y1, w0: w_in, w1: w_jamb_out }, trim_rgb, &mut by_mat);
                    push_box(sm.trim, &BasisBox { basis: bs, s0: win.s1 - 0.022, s1: win.s1, y0: win.y0, y1: win.y1, w0: w_in, w1: w_jamb_out }, trim_rgb, &mut by_mat);
                    push_box(sm.trim, &BasisBox { basis: bs, s0: win.s0, s1: win.s1, y0: win.y1 - 0.022, y1: win.y1, w0: w_in, w1: w_jamb_out }, trim_rgb, &mut by_mat);
                    push_box(sm.trim, &BasisBox { basis: bs, s0: win.s0, s1: win.s1, y0: win.y0, y1: win.y0 + 0.026, w0: w_in - 0.04, w1: w_jamb_out }, trim_rgb, &mut by_mat);
                }
                // Single outward-facing thin crystal-clear glass quad (casts zero sun shadow!).
                let wm = (win.w0 + win.w1) * 0.5;
                let (x0, z0) = bs.at(win.s0, wm);
                let (x1, z1) = bs.at(win.s1, wm);
                let n = eo_assets::glb::pack_normal(Vec3::new(bs.n[0] as f32, 0.0, bs.n[1] as f32));
                let o = glass_buf.verts.len() as u32;
                let (y0, y1) = (win.y0 as f32, win.y1 as f32);
                glass_buf.verts.push(Vertex { pos: [x0 as f32, y0, z0 as f32], normal: n, color: 0xffff_ffff });
                glass_buf.verts.push(Vertex { pos: [x1 as f32, y0, z1 as f32], normal: n, color: 0xffff_ffff });
                glass_buf.verts.push(Vertex { pos: [x1 as f32, y1, z1 as f32], normal: n, color: 0xffff_ffff });
                glass_buf.verts.push(Vertex { pos: [x0 as f32, y1, z0 as f32], normal: n, color: 0xffff_ffff });
                glass_buf.idx.extend_from_slice(&[o, o + 1, o + 2, o, o + 2, o + 3]);
            } else {
                // Side-wall window (`s ≈ const`).
                let smid = (win.s0 + win.s1) * 0.5;
                let (x0, z0) = bs.at(smid, win.w0);
                let (x1, z1) = bs.at(smid, win.w1);
                let n = eo_assets::glb::pack_normal(Vec3::new(bs.u[0] as f32, 0.0, bs.u[1] as f32));
                let o = glass_buf.verts.len() as u32;
                let (y0, y1) = (win.y0 as f32, win.y1 as f32);
                glass_buf.verts.push(Vertex { pos: [x0 as f32, y0, z0 as f32], normal: n, color: 0xffff_ffff });
                glass_buf.verts.push(Vertex { pos: [x1 as f32, y0, z1 as f32], normal: n, color: 0xffff_ffff });
                glass_buf.verts.push(Vertex { pos: [x1 as f32, y1, z1 as f32], normal: n, color: 0xffff_ffff });
                glass_buf.verts.push(Vertex { pos: [x0 as f32, y1, z0 as f32], normal: n, color: 0xffff_ffff });
                glass_buf.idx.extend_from_slice(&[o, o + 1, o + 2, o, o + 2, o + 3]);
            }
        }
        // 6b. (`--doelger-blueprint`) Harvested curved/canted projecting bay-window glass facets (`F_GLASS`)
        //     so walk-in 5-part barrel bays & 3-part canted bays render crystal-clear two-way glazing!
        for facet in &inner.bay_glass_facets {
            let n_out = Vec3::new(facet.outward_xz[0] as f32, 0.0, facet.outward_xz[1] as f32).normalize_or(Vec3::Z);
            let e_h = Vec3::new((facet.p1[0] - facet.p0[0]) as f32, 0.0, (facet.p1[1] - facet.p0[1]) as f32);
            if e_h.length_squared() < 1e-6 || facet.y1 <= facet.y0 + 1e-3 {
                continue;
            }
            let (pa, pb) = if e_h.cross(Vec3::Y).dot(n_out) >= 0.0 {
                (facet.p0, facet.p1)
            } else {
                (facet.p1, facet.p0)
            };
            let n = eo_assets::glb::pack_normal(n_out);
            let o = glass_buf.verts.len() as u32;
            let (y0, y1) = (facet.y0 as f32, facet.y1 as f32);
            glass_buf.verts.push(Vertex { pos: [pa[0] as f32, y0, pa[1] as f32], normal: n, color: 0xffff_ffff });
            glass_buf.verts.push(Vertex { pos: [pb[0] as f32, y0, pb[1] as f32], normal: n, color: 0xffff_ffff });
            glass_buf.verts.push(Vertex { pos: [pb[0] as f32, y1, pb[1] as f32], normal: n, color: 0xffff_ffff });
            glass_buf.verts.push(Vertex { pos: [pa[0] as f32, y1, pa[1] as f32], normal: n, color: 0xffff_ffff });
            glass_buf.idx.extend_from_slice(&[o, o + 1, o + 2, o, o + 2, o + 3]);
        }

        // 7. Crafted staircase: honey-oak bullnose treads, white enamel risers, continuous sloped oiled-oak handrail.
        for sr in &inner.stair_risers {
            push_box(sm.trim, &sr.bx, sr.rgb, &mut by_mat);
        }
        for st in &inner.stair_treads {
            push_box(sm.oak, &st.bx, 0xb88652, &mut by_mat);
        }
        emit_sloped_handrails(&inner.wood_trim, sm.furniture_oak, &mut by_mat);

        // 8. Brushed brass door hardware & dark bronze stair handrail brackets.
        for bb in &inner.brass_boxes {
            let mat = if bb.rgb == 0x3f3a35 { sm.dark_metal } else { sm.brass };
            push_box(mat, &bb.bx, bb.rgb, &mut by_mat);
        }

        // 9. Warm glowing flush-mount architectural ceiling luminaires (static brass bezel + unlit
        //    inner core; glowing emissive domes committed dynamically per room so wall switches work!).
        let mut dyn_handles = StuccoHouseDynamic {
            building: self.building,
            lamps: self.interactive_meta.lamps.clone(),
            seats: self.interactive_meta.seats.clone(),
            garage_work_light_index: self.interactive_meta.garage_work_light_index,
            base_lights: self.lights.clone(),
            ..Default::default()
        };
        let mut room_fixtures: HashMap<String, Vec<(usize, CeilingFixture)>> = HashMap::new();
        for (fx_idx, &fx) in inner.fixtures.iter().enumerate() {
            let fs = (fx.pos[0] - bs.origin[0]) * bs.u[0] + (fx.pos[2] - bs.origin[1]) * bs.u[1];
            let fw = (fx.pos[0] - bs.origin[0]) * bs.n[0] + (fx.pos[2] - bs.origin[1]) * bs.n[1];
            let owner = inner
                .rooms
                .iter()
                .find(|r| {
                    r.kind != "stair"
                        && (fx.pos[1] - r.ceiling_y).abs() < 0.65
                        && fs >= r.rect[0] - 0.15
                        && fs <= r.rect[1] + 0.15
                        && fw >= r.rect[2] - 0.15
                        && fw <= r.rect[3] + 0.15
                })
                .map(|r| r.id.clone());
            if let Some(rid) = owner {
                emit_model_fixture_static(fx, sm.brass, sm.ceramic, &mut by_mat);
                room_fixtures.entry(rid).or_default().push((fx_idx, fx));
            } else {
                emit_model_fixture(fx, sm.brass, sm.lamp, &mut by_mat);
            }
        }

        // 10. Static galvanized steel L-shaped garage door side tracks + header torsion spring bar
        //     (the 4 articulated sectional panels + trolley are committed dynamically below, CLOSED at rest!).
        if let Some(go) = &inner.garage_opening {
            let g_room = inner.rooms.iter().find(|r| r.kind == "garage");
            let floor_y = g_room.map_or(go.y0, |r| r.floor_y + 0.032);
            let ceil_y = g_room.map_or(go.y1 + 0.30, |r| r.ceiling_y);
            let track_y = (ceil_y - 0.14).max(go.y1 + 0.08);
            let curve_r = (track_y - (go.y1 - 0.18)).clamp(0.18, 0.34);
            let y_curve = track_y - curve_r;
            let travel = (y_curve - floor_y).max(0.2) + std::f64::consts::FRAC_PI_2 * curve_r + 0.14;
            let w_closed = ((go.w0 + go.w1) * 0.5 - 0.04).min(go.w0 - 0.02);
            // Left & right L-tracks (vertical jamb track + 6-segment curved elbow + horizontal ceiling rail).
            for sx in [go.s0 - 0.015, go.s1 - 0.022] {
                // Vertical track beside jamb
                push_box(
                    sm.dark_metal,
                    &BasisBox { basis: bs, s0: sx, s1: sx + 0.036, y0: floor_y, y1: y_curve + 0.02, w0: w_closed - 0.035, w1: w_closed + 0.025 },
                    0x6a7076,
                    &mut by_mat,
                );
                // 6-segment curved corner elbow
                for seg in 0..6 {
                    let t0 = (seg as f64 / 6.0) * std::f64::consts::FRAC_PI_2;
                    let t1 = ((seg + 1) as f64 / 6.0) * std::f64::consts::FRAC_PI_2;
                    let y0 = y_curve + curve_r * t0.sin();
                    let y1 = y_curve + curve_r * t1.sin();
                    let w0 = w_closed - curve_r * (1.0 - t0.cos());
                    let w1 = w_closed - curve_r * (1.0 - t1.cos());
                    push_box(
                        sm.dark_metal,
                        &BasisBox {
                            basis: bs,
                            s0: sx,
                            s1: sx + 0.036,
                            y0: y0.min(y1) - 0.018,
                            y1: y0.max(y1) + 0.018,
                            w0: w0.min(w1) - 0.018,
                            w1: w0.max(w1) + 0.018,
                        },
                        0x6a7076,
                        &mut by_mat,
                    );
                }
                // Horizontal ceiling rail
                let w_back = w_closed - curve_r - travel - 0.12;
                push_box(
                    sm.dark_metal,
                    &BasisBox { basis: bs, s0: sx, s1: sx + 0.036, y0: track_y - 0.024, y1: track_y + 0.032, w0: w_back, w1: w_closed - curve_r + 0.03 },
                    0x6a7076,
                    &mut by_mat,
                );
                // Ceiling suspension hang bracket at rear end of rail
                push_box(
                    sm.dark_metal,
                    &BasisBox { basis: bs, s0: sx + 0.008, s1: sx + 0.028, y0: track_y + 0.02, y1: ceil_y, w0: w_back + 0.14, w1: w_back + 0.17 },
                    0x5c6168,
                    &mut by_mat,
                );
            }
            // Header galvanized torsion spring bar & center winding drum
            let bar_y = (go.y1 + 0.09).min(ceil_y - 0.05);
            push_box(
                sm.dark_metal,
                &BasisBox { basis: bs, s0: go.s0 - 0.02, s1: go.s1 + 0.02, y0: bar_y - 0.022, y1: bar_y + 0.022, w0: w_closed - 0.05, w1: w_closed - 0.005 },
                0x545960,
                &mut by_mat,
            );
            let mid_s = (go.s0 + go.s1) * 0.5;
            push_box(
                sm.dark_metal,
                &BasisBox { basis: bs, s0: mid_s - 0.30, s1: mid_s + 0.30, y0: bar_y - 0.036, y1: bar_y + 0.036, w0: w_closed - 0.064, w1: w_closed + 0.008 },
                0x3b4046,
                &mut by_mat,
            );
        }

        // 10b. (`--doelger-blueprint`) Authentic 1940s SF Tandem Garage 6"x6" Douglas fir structural posts
        //      on concrete pedestals, central timber girder beam, and exposed ceiling joists (matching 1576 27th Ave!).
        if is_doelger_plan(&self.entry)
            && let Some((gr_rect, gr_floor_y, ceil_y, _storey)) = doelger_garage_bounds(&self.entry)
        {
            let posts = doelger_garage_post_positions(&self.entry);
            let floor_y = gr_floor_y + 0.032;
            let beam_y0 = (ceil_y - 0.22).max(floor_y + 2.15);
            if !posts.is_empty() {
                let post_s = posts[0].0;
                for &(_ps, pw) in &posts {
                    // Chamfered concrete footing pedestal (`0.24 x 0.24 x 0.11 m`)
                    push_box(
                        sm.concrete,
                        &BasisBox { basis: bs, s0: post_s - 0.12, s1: post_s + 0.12, y0: floor_y, y1: floor_y + 0.11, w0: pw - 0.12, w1: pw + 0.12 },
                        0x9a968e,
                        &mut by_mat,
                    );
                    // Heavy `6"x6"` (`0.15 x 0.15 m`) oiled Douglas fir structural post
                    push_box(
                        sm.furniture_oak,
                        &BasisBox { basis: bs, s0: post_s - 0.075, s1: post_s + 0.075, y0: floor_y + 0.11, y1: beam_y0, w0: pw - 0.075, w1: pw + 0.075 },
                        0x966b40,
                        &mut by_mat,
                    );
                    // Diagonal Douglas fir knee-brace collars supporting the girder beam
                    push_box(
                        sm.furniture_oak,
                        &BasisBox { basis: bs, s0: post_s - 0.06, s1: post_s + 0.06, y0: beam_y0 - 0.18, y1: beam_y0, w0: pw - 0.18, w1: pw + 0.18 },
                        0x8b623a,
                        &mut by_mat,
                    );
                }
                // Continuous longitudinal Douglas fir girder beam spanning all posts across full tandem depth
                push_box(
                    sm.furniture_oak,
                    &BasisBox { basis: bs, s0: post_s - 0.08, s1: post_s + 0.08, y0: beam_y0, y1: ceil_y - 0.01, w0: gr_rect[2] + 0.08, w1: gr_rect[3] - 0.14 },
                    0x8c633c,
                    &mut by_mat,
                );
            }
            // Exposed transverse Douglas fir floor joists (`0.05 x 0.14 m`, 0.48 m OC) across tandem garage ceiling
            let joist_y0 = (ceil_y - 0.14).max(beam_y0 + 0.02);
            for gr_part in inner.rooms.iter().filter(|r| r.kind == "garage") {
                let mut jw = gr_part.rect[2] + 0.36;
                while jw < gr_part.rect[3] - 0.42 {
                    push_box(
                        sm.furniture_oak,
                        &BasisBox {
                            basis: bs,
                            s0: gr_part.rect[0] + 0.08,
                            s1: gr_part.rect[1] - 0.08,
                            y0: joist_y0,
                            y1: ceil_y - 0.005,
                            w0: jw - 0.024,
                            w1: jw + 0.024,
                        },
                        0x7e5a37,
                        &mut by_mat,
                    );
                    jw += 0.48;
                }
            }
        }

        // 11. Fireplace cast-iron grate & seasoned charred oak logs inside `sunset_fireplace_hero`.
        if let Some(fp) = &self.interactive_meta.fireplace {
            let (s0, s1) = (fp.s - 0.10, fp.s + 0.10);
            let (w0, w1) = (fp.w - 0.28, fp.w + 0.28);
            // Cast-iron firebox grate
            push_box(
                sm.dark_metal,
                &BasisBox { basis: bs, s0, s1, y0: fp.y + 0.12, y1: fp.y + 0.16, w0, w1 },
                0x282726,
                &mut by_mat,
            );
            // Three stacked charred oak logs
            push_box(
                sm.furniture_oak,
                &BasisBox { basis: bs, s0: fp.s - 0.06, s1: fp.s + 0.05, y0: fp.y + 0.16, y1: fp.y + 0.24, w0: fp.w - 0.24, w1: fp.w + 0.24 },
                0x3e2a1d,
                &mut by_mat,
            );
            push_box(
                sm.furniture_oak,
                &BasisBox { basis: bs, s0: fp.s - 0.08, s1: fp.s + 0.02, y0: fp.y + 0.20, y1: fp.y + 0.28, w0: fp.w - 0.18, w1: fp.w + 0.20 },
                0x332116,
                &mut by_mat,
            );
            push_box(
                sm.furniture_oak,
                &BasisBox { basis: bs, s0: fp.s - 0.02, s1: fp.s + 0.07, y0: fp.y + 0.23, y1: fp.y + 0.30, w0: fp.w - 0.20, w1: fp.w + 0.14 },
                0x473022,
                &mut by_mat,
            );
        }

        // 11b. Warm 2800K under-cabinet & under-shelf linear LED light bars (kitchen + wet bar).
        for strip in &self.interactive_meta.undercab_strips {
            push_box(sm.led_undercab, strip, 0xffeed2, &mut by_mat);
        }

        // Commit each static opaque material bucket into `scene` as clean `ObjectKind::Model` draw objects.
        let mut objects_added = 0usize;
        for (mat_id, buf) in by_mat {
            if buf.idx.is_empty() {
                continue;
            }
            let base_vertex = scene.vertices.len() as i32;
            let first_index = scene.indices.len() as u32;
            let mut lo = Vec3::splat(f32::INFINITY);
            let mut hi = Vec3::splat(f32::NEG_INFINITY);
            for v in &buf.verts {
                let p = Vec3::from_array(v.pos);
                lo = lo.min(p);
                hi = hi.max(p);
            }
            scene.vertices.extend(buf.verts);
            scene.indices.extend(buf.idx.iter().copied());
            let mut obj = GpuObject::new(
                ObjectKind::Model,
                lo.to_array(),
                hi.to_array(),
                first_index,
                buf.idx.len() as u32,
                base_vertex,
            );
            obj.material = mat_id;
            scene.objects.push(obj);
            objects_added += 1;
        }

        // Commit crystal-clear thin architectural window glass (`BLEND_BIT`, zero shadow casting!).
        if !glass_buf.idx.is_empty() {
            let base_vertex = scene.vertices.len() as i32;
            let first_index = scene.indices.len() as u32;
            let mut lo = Vec3::splat(f32::INFINITY);
            let mut hi = Vec3::splat(f32::NEG_INFINITY);
            for v in &glass_buf.verts {
                let p = Vec3::from_array(v.pos);
                lo = lo.min(p);
                hi = hi.max(p);
            }
            scene.vertices.extend(glass_buf.verts);
            scene.indices.extend(glass_buf.idx.iter().copied());
            let mut obj = GpuObject::new(
                ObjectKind::Model,
                lo.to_array(),
                hi.to_array(),
                first_index,
                glass_buf.idx.len() as u32,
                base_vertex,
            );
            obj.kind |= BLEND_BIT;
            obj.material = sm.glass;
            scene.objects.push(obj);
            objects_added += 1;
        }

        // 12. Dynamic interactive elements (each committed with expanded motion-envelope AABBs
        //     so GPU frustum culling never culls a moving door, garage panel, switch, or flame!).
        if emit_legacy_front_door {
            objects_added += emit_dynamic_front_door_liner(scene, &self.entry, sm, &mut dyn_handles);
        }
        objects_added += emit_dynamic_interior_doors(scene, &self.entry, sm, &mut dyn_handles);
        if has_doelger_portal(&self.entry) {
            objects_added += emit_vestibule_garage_fallback_door(scene, &self.entry, sm, &mut dyn_handles);
        }
        objects_added += emit_dynamic_garage_door_and_button(
            scene,
            &self.entry,
            sm,
            &self.interactive_meta.garage_occupied,
            &mut dyn_handles,
        );
        objects_added += emit_dynamic_light_switches(
            scene,
            &self.entry,
            sm,
            &room_fixtures,
            &self.interactive_meta.fixture_light_indices,
            &mut dyn_handles,
        );
        if let Some(fp) = &self.interactive_meta.fireplace {
            objects_added += emit_dynamic_fireplace(scene, bs, fp, sm, &mut dyn_handles);
        }

        (objects_added, dyn_handles)
    }
}

struct MeshBuf {
    verts: Vec<Vertex>,
    idx: Vec<u32>,
}

/// Collapse per-step handrail boxes from `enterable_plans.rs` into one continuous smooth sloped
/// oiled-oak handrail beam per stair flight (cleanly pitched along the stair angle with end caps).
fn emit_sloped_handrails(
    segments: &[eo_render::enterable::ColoredBox],
    mat_oak: u32,
    by_mat: &mut HashMap<u32, MeshBuf>,
) {
    if segments.is_empty() {
        return;
    }
    let centre_of = |b: &BasisBox| -> Vec3 {
        let (x, z) = b.basis.at((b.s0 + b.s1) * 0.5, (b.w0 + b.w1) * 0.5);
        Vec3::new(x as f32, ((b.y0 + b.y1) * 0.5) as f32, z as f32)
    };
    let mut start = 0usize;
    while start < segments.len() {
        let mut end = start;
        while end + 1 < segments.len() {
            let p_cur = centre_of(&segments[end].bx);
            let p_nxt = centre_of(&segments[end + 1].bx);
            if p_nxt.y > p_cur.y + 0.02 && p_nxt.distance(p_cur) < 0.85 {
                end += 1;
            } else {
                break;
            }
        }
        let a0 = centre_of(&segments[start].bx);
        let a1 = centre_of(&segments[end].bx);
        let dir = (a1 - a0).normalize_or(Vec3::X);
        let p0 = a0 - dir * 0.14;
        let p1 = a1 + dir * 0.14;
        let side = dir.cross(Vec3::Y).normalize_or(Vec3::Z);
        let up = side.cross(dir).normalize_or(Vec3::Y);
        let hw = 0.026f32;
        let hh = 0.024f32;
        let ring = |c: Vec3| -> [Vec3; 4] {
            [
                c - side * hw - up * hh,
                c + side * hw - up * hh,
                c + side * hw + up * hh,
                c - side * hw + up * hh,
            ]
        };
        let q0 = ring(p0);
        let q1 = ring(p1);
        let buf = by_mat.entry(mat_oak).or_insert_with(|| MeshBuf { verts: vec![], idx: vec![] });
        let color = pack_srgb(0x9e6c42);
        let mut quad = |corners: [Vec3; 4], n: Vec3| {
            let normal = eo_assets::glb::pack_normal(n.normalize_or(Vec3::Y));
            let o = buf.verts.len() as u32;
            for pt in corners {
                buf.verts.push(Vertex { pos: pt.to_array(), normal, color });
            }
            buf.idx.extend_from_slice(&[o, o + 1, o + 2, o, o + 2, o + 3]);
        };
        quad([q0[3], q0[2], q1[2], q1[3]], up);
        quad([q0[0], q1[0], q1[1], q0[1]], -up);
        quad([q0[1], q1[1], q1[2], q0[2]], side);
        quad([q0[0], q0[3], q1[3], q1[0]], -side);
        quad([q0[0], q0[1], q0[2], q0[3]], -dir);
        quad([q1[0], q1[3], q1[2], q1[1]], dir);
        start = end + 1;
    }
}

fn emit_model_fixture(
    fx: CeilingFixture,
    mat_brass: u32,
    mat_lamp: u32,
    by_mat: &mut HashMap<u32, MeshBuf>,
) {
    const N: usize = 12;
    let cx = fx.pos[0] as f32;
    let y_ceil = fx.pos[1] as f32;
    let cz = fx.pos[2] as f32;
    let r_bezel = (fx.radius as f32).clamp(0.11, 0.28);
    let r_dome = r_bezel * 0.86;
    let r_tip = r_bezel * 0.58;
    let y_bezel_bot = y_ceil - 0.016;
    let y_dome_mid = y_ceil - 0.044;
    let y_dome_bot = y_ceil - 0.056;

    let ring = |rad: f32, y: f32| -> [[f32; 3]; N] {
        let mut pts = [[0.0; 3]; N];
        for (i, slot) in pts.iter_mut().enumerate() {
            let a = (i as f32 / N as f32) * std::f32::consts::TAU;
            *slot = [cx + rad * a.cos(), y, cz + rad * a.sin()];
        }
        pts
    };

    {
        let buf = by_mat.entry(mat_brass).or_insert_with(|| MeshBuf { verts: vec![], idx: vec![] });
        let col = pack_srgb(0xc6a05c);
        let top = ring(r_bezel, y_ceil);
        let bot = ring(r_bezel, y_bezel_bot);
        let inner = ring(r_dome, y_bezel_bot);
        for i in 0..N {
            let j = (i + 1) % N;
            let a = (i as f32 + 0.5) / N as f32 * std::f32::consts::TAU;
            let n_out = eo_assets::glb::pack_normal(Vec3::new(a.cos(), 0.0, a.sin()));
            let o = buf.verts.len() as u32;
            buf.verts.push(Vertex { pos: top[i], normal: n_out, color: col });
            buf.verts.push(Vertex { pos: bot[i], normal: n_out, color: col });
            buf.verts.push(Vertex { pos: bot[j], normal: n_out, color: col });
            buf.verts.push(Vertex { pos: top[j], normal: n_out, color: col });
            buf.idx.extend_from_slice(&[o, o + 1, o + 2, o, o + 2, o + 3]);

            let n_dn = eo_assets::glb::pack_normal(-Vec3::Y);
            let o2 = buf.verts.len() as u32;
            buf.verts.push(Vertex { pos: bot[i], normal: n_dn, color: col });
            buf.verts.push(Vertex { pos: inner[i], normal: n_dn, color: col });
            buf.verts.push(Vertex { pos: inner[j], normal: n_dn, color: col });
            buf.verts.push(Vertex { pos: bot[j], normal: n_dn, color: col });
            buf.idx.extend_from_slice(&[o2, o2 + 1, o2 + 2, o2, o2 + 2, o2 + 3]);
        }
    }

    {
        let buf = by_mat.entry(mat_lamp).or_insert_with(|| MeshBuf { verts: vec![], idx: vec![] });
        let col = pack_srgb(0xfff4e0);
        let r0 = ring(r_dome, y_bezel_bot);
        let r1 = ring(r_dome * 0.92, y_dome_mid);
        let r2 = ring(r_tip, y_dome_bot);
        for i in 0..N {
            let j = (i + 1) % N;
            let a = (i as f32 + 0.5) / N as f32 * std::f32::consts::TAU;
            let n_side = eo_assets::glb::pack_normal(Vec3::new(a.cos(), -0.35, a.sin()).normalize());
            let o = buf.verts.len() as u32;
            buf.verts.push(Vertex { pos: r0[i], normal: n_side, color: col });
            buf.verts.push(Vertex { pos: r1[i], normal: n_side, color: col });
            buf.verts.push(Vertex { pos: r1[j], normal: n_side, color: col });
            buf.verts.push(Vertex { pos: r0[j], normal: n_side, color: col });
            buf.idx.extend_from_slice(&[o, o + 1, o + 2, o, o + 2, o + 3]);

            let n_bev = eo_assets::glb::pack_normal(Vec3::new(a.cos() * 0.55, -0.83, a.sin() * 0.55).normalize());
            let o2 = buf.verts.len() as u32;
            buf.verts.push(Vertex { pos: r1[i], normal: n_bev, color: col });
            buf.verts.push(Vertex { pos: r2[i], normal: n_bev, color: col });
            buf.verts.push(Vertex { pos: r2[j], normal: n_bev, color: col });
            buf.verts.push(Vertex { pos: r1[j], normal: n_bev, color: col });
            buf.idx.extend_from_slice(&[o2, o2 + 1, o2 + 2, o2, o2 + 2, o2 + 3]);
        }
        let n_dn = eo_assets::glb::pack_normal(-Vec3::Y);
        let c_idx = buf.verts.len() as u32;
        buf.verts.push(Vertex { pos: [cx, y_dome_bot - 0.004, cz], normal: n_dn, color: col });
        let ring_start = buf.verts.len() as u32;
        for pt in r2 {
            buf.verts.push(Vertex { pos: pt, normal: n_dn, color: col });
        }
        for i in 0..N as u32 {
            buf.idx.extend_from_slice(&[c_idx, ring_start + i, ring_start + ((i + 1) % N as u32)]);
        }
    }
}

fn build_house_volume(entry: &KitEntry) -> Option<InteriorVolume> {
    if entry.ring.len() < 3 {
        return None;
    }
    let bs = entry.door.basis;
    let s_of = |p: [f64; 2]| (p[0] - bs.origin[0]) * bs.u[0] + (p[1] - bs.origin[1]) * bs.u[1];
    let w_of = |p: [f64; 2]| (p[0] - bs.origin[0]) * bs.n[0] + (p[1] - bs.origin[1]) * bs.n[1];
    let (mut s0, mut s1) = (f64::MAX, f64::MIN);
    let (mut w0, mut w1) = (f64::MAX, f64::MIN);
    for &p in &entry.ring {
        let s = s_of(p);
        let w = w_of(p);
        s0 = s0.min(s);
        s1 = s1.max(s);
        w0 = w0.min(w);
        w1 = w1.max(w);
    }
    if !(s1 - s0 > 2.0 && w1 - w0 > 2.0) {
        return None;
    }
    // Orient the volume from the front street facade (`w1`) looking inward (`-bs.n`) and open
    // BOTH `IV_PORTAL_FRONT` (front bay window + entry stair mouth) AND `IV_PORTAL_BACK` (rear
    // garden bedroom bay windows + lower garden family room sliders) so cool San Francisco coastal
    // daylight streams cleanly into both front and rear hero rooms, while keeping a crisp low
    // ambient floor (`0.04`) so sunlit bay bounce, hearth fire, under-cabinet LEDs & floor lamp
    // sculpt real Cycles-grade contrast!
    let (ox, oz) = bs.at(s0, w1);
    let y0 = entry.interior.floors.first().map_or(entry.floor, |f| f.0).min(entry.floor) - 0.1;
    let y1 = entry.interior.ceilings.last().map_or(entry.sill + 3.0, |c| c.0) + 0.1;
    let w_leaf = (entry.door.w0 + entry.door.w1) * 0.5;
    let porch_depth = (w1 - w_leaf).max(1.0);
    let portal_u0 = (entry.door.recess_s0 - s0 - 0.25).max(0.0) as f32;
    let portal_u1 = (entry.door.recess_s1 - s0 + 0.25).min(s1 - s0) as f32;
    let portal_reach = (porch_depth + 0.85).clamp(3.2, 5.2) as f32;
    if eo_render::room_base::asked() {
        return eo_render::room_base::RoomSpec {
            origin: [ox, oz],
            across: bs.u,
            back: [-bs.n[0], -bs.n[1]],
            size: [s1 - s0, w1 - w0],
            floor: y0,
            top: y1,
            open: IV_PORTAL_FRONT | IV_PORTAL_BACK,
            doorway: [f64::from(portal_u0), f64::from(portal_u1)],
            reach: f64::from(portal_reach),
            ..Default::default()
        }
        // the windows its walls are cut with
        .with_openings(&entry.interior.windows.iter().chain(&entry.interior.panes).map(crate::house_light::box_points).collect::<Vec<_>>())
        .volume(None);
    }
    InteriorVolume::from_basis(
        [ox, oz],
        [bs.u[0], bs.u[1]],
        [-bs.n[0], -bs.n[1]],
        [s1 - s0, w1 - w0],
        y0,
        y1,
        IV_SEAL_SKY | IV_MICRO_AO | IV_PARALLAX_PROBE,
    )
    .map(|v| {
        v.with_portal(portal_u0, portal_u1, IV_PORTAL_FRONT | IV_PORTAL_BACK, portal_reach)
            .with_ambient_floor([1.0, 0.92, 0.78], 0.04)
    })
}

/// Maximum active per-house interior probes safely fitting inside `probe_grid`'s active slot cap
/// (`MAX_SLOTS - SPARE_SLOTS = 9`).
const MAX_HOUSE_PROBES: usize = MAX_SLOTS - SPARE_SLOTS;

/// Build room-accurate box-parallax-corrected local reflection cubemap probes across every major
/// hero room (living, split bath, kitchen, dining, primary rear bedroom, lower garden family /
/// wetbar suite, and garage) so mirrors, glazed ceramic tile, honey-oak floorboards, stainless
/// appliances, and garage coupe paint reflect their own real room instead of leaking outdoor sky.
fn build_house_probes(entry: &KitEntry) -> Vec<InteriorProbe> {
    let bs = entry.door.basis;
    let rooms = &entry.interior.rooms;

    let probe_from_rooms = |matching: &[&PlanRoom]| -> Option<InteriorProbe> {
        if matching.is_empty() {
            return None;
        }
        let (mut min_x, mut max_x) = (f64::INFINITY, f64::NEG_INFINITY);
        let (mut min_z, mut max_z) = (f64::INFINITY, f64::NEG_INFINITY);
        let (mut min_s, mut max_s) = (f64::INFINITY, f64::NEG_INFINITY);
        let (mut min_w, mut max_w) = (f64::INFINITY, f64::NEG_INFINITY);
        let mut floor_y = f64::INFINITY;
        let mut ceiling_y = f64::NEG_INFINITY;
        for r in matching {
            min_s = min_s.min(r.rect[0]);
            max_s = max_s.max(r.rect[1]);
            min_w = min_w.min(r.rect[2]);
            max_w = max_w.max(r.rect[3]);
            floor_y = floor_y.min(r.floor_y);
            ceiling_y = ceiling_y.max(r.ceiling_y);
            for (x, z) in [
                bs.at(r.rect[0], r.rect[2]),
                bs.at(r.rect[1], r.rect[2]),
                bs.at(r.rect[1], r.rect[3]),
                bs.at(r.rect[0], r.rect[3]),
            ] {
                min_x = min_x.min(x);
                max_x = max_x.max(x);
                min_z = min_z.min(z);
                max_z = max_z.max(z);
            }
        }
        if !(max_s > min_s && max_w > min_w && ceiling_y > floor_y) {
            return None;
        }
        let (cx, cz) = bs.at((min_s + max_s) * 0.5, (min_w + max_w) * 0.5);
        let cy = (floor_y + 1.45).min(ceiling_y - 0.35);
        let diag = ((max_x - min_x).hypot(max_z - min_z)).hypot(ceiling_y - floor_y) as f32;
        Some(InteriorProbe {
            pos: [cx as f32, cy as f32, cz as f32],
            box_min: [min_x as f32, floor_y as f32, min_z as f32],
            box_max: [max_x as f32, ceiling_y as f32, max_z as f32],
            radius_m: (diag * 1.15).clamp(6.0, 12.0),
        })
    };

    let room_area = |r: &PlanRoom| (r.rect[1] - r.rect[0]).max(0.0) * (r.rect[3] - r.rect[2]).max(0.0);

    // 1. Living (main upper floor)
    let living: Vec<&PlanRoom> = rooms
        .iter()
        .filter(|r| r.kind == "living" && r.storey >= 1 && !r.id.ends_with("_bay_floor"))
        .collect();
    // 2. Split Bath (prefer `bath_main` over narrow `bath_wc`; fallback to any upper bath)
    let mut bath: Vec<&PlanRoom> = rooms
        .iter()
        .filter(|r| r.storey >= 1 && (r.id == "bath_main" || (r.kind == "bath" && r.id != "bath_wc")))
        .collect();
    if bath.is_empty() {
        bath = rooms.iter().filter(|r| r.kind == "bath" && r.storey >= 1).collect();
    }
    // 3. Kitchen (prefer main `kitchen` over separate `nook` so probe centers on counters/appliances)
    let mut kitchen: Vec<&PlanRoom> = rooms
        .iter()
        .filter(|r| r.storey >= 1 && (r.id == "kitchen" || r.id.starts_with("kitchen_")))
        .collect();
    if kitchen.is_empty() {
        kitchen = rooms.iter().filter(|r| r.kind == "kitchen" && r.storey >= 1).collect();
    }
    // 4. Dining (upper floor)
    let dining: Vec<&PlanRoom> = rooms.iter().filter(|r| r.kind == "dining" && r.storey >= 1).collect();
    // 5. Primary rear bedroom (pick single largest rear bedroom so probe sits in open air, not a partition wall)
    let bedroom: Vec<&PlanRoom> = rooms
        .iter()
        .filter(|r| r.kind == "bedroom" && r.storey >= 1)
        .max_by(|a, b| {
            let a_rear = a.id == "bed_right" || a.id == "bed_rear";
            let b_rear = b.id == "bed_right" || b.id == "bed_rear";
            a_rear
                .cmp(&b_rear)
                .then_with(|| room_area(a).total_cmp(&room_area(b)))
                .then_with(|| b.rect[2].total_cmp(&a.rect[2]))
        })
        .into_iter()
        .collect();
    // 6. Lower rear garden family / wetbar suite (storey 0 living/family/den)
    let family: Vec<&PlanRoom> = rooms
        .iter()
        .filter(|r| {
            r.id == "garden_family"
                || r.id.contains("family")
                || r.id.contains("wetbar")
                || (r.storey == 0 && matches!(r.kind.as_str(), "living" | "family" | "recreation" | "den" | "bonus"))
        })
        .collect();
    // 7. Garage (ground floor)
    let garage: Vec<&PlanRoom> = rooms.iter().filter(|r| r.kind == "garage" && r.storey == 0).collect();

    let mut out: Vec<InteriorProbe> = Vec::new();
    for group in [&living, &bath, &kitchen, &dining, &bedroom, &family, &garage] {
        if out.len() >= MAX_HOUSE_PROBES {
            break;
        }
        let Some(cand) = probe_from_rooms(group) else {
            continue;
        };
        let c_pos = Vec3::from_array(cand.pos);
        // Deduplicate probes whose capture origins nearly overlap on the same storey
        let overlaps_existing = out.iter().any(|p| {
            let same_floor = (p.pos[1] - cand.pos[1]).abs() < 1.0;
            same_floor && Vec3::from_array(p.pos).distance(c_pos) < 1.35
        });
        if !overlaps_existing {
            out.push(cand);
        }
    }
    out
}

fn push_box_buf(buf: &mut MeshBuf, bx: &BasisBox, rgb: u32) {
    let c = |s: f64, w: f64| {
        let (x, z) = bx.basis.at(s, w);
        [x, z]
    };
    let q = [c(bx.s0, bx.w0), c(bx.s1, bx.w0), c(bx.s1, bx.w1), c(bx.s0, bx.w1)];
    let (y0, y1) = (bx.y0 as f32, bx.y1 as f32);
    let color = pack_srgb(rgb);
    let p = |pt: [f64; 2], y: f32| [pt[0] as f32, y, pt[1] as f32];
    let centre = Vec3::new(((q[0][0] + q[2][0]) * 0.5) as f32, (y0 + y1) * 0.5, ((q[0][1] + q[2][1]) * 0.5) as f32);
    let mut face = |corners: [[f32; 3]; 4]| {
        let (a, b, c) = (Vec3::from(corners[0]), Vec3::from(corners[1]), Vec3::from(corners[2]));
        let mid = corners.iter().fold(Vec3::ZERO, |m, k| m + Vec3::from(*k)) * 0.25;
        let mut n = (b - a).cross(c - a).normalize_or(Vec3::Y);
        if n.dot(mid - centre) < 0.0 {
            n = -n;
        }
        let normal = eo_assets::glb::pack_normal(n);
        let o = buf.verts.len() as u32;
        for k in corners {
            buf.verts.push(Vertex { pos: k, normal, color });
        }
        buf.idx.extend_from_slice(&[o, o + 1, o + 2, o, o + 2, o + 3]);
    };
    face([p(q[0], y1), p(q[3], y1), p(q[2], y1), p(q[1], y1)]);
    face([p(q[0], y0), p(q[1], y0), p(q[2], y0), p(q[3], y0)]);
    for e in 0..4 {
        let (a, b) = (q[e], q[(e + 1) % 4]);
        face([p(a, y0), p(a, y1), p(b, y1), p(b, y0)]);
    }
}

fn commit_dynamic_mesh(
    scene: &mut Scene,
    mat_id: u32,
    blend: bool,
    buf: MeshBuf,
    extra_lo: Vec3,
    extra_hi: Vec3,
    initial_collapse: Option<[f32; 3]>,
) -> Option<DynamicVertSpan> {
    if buf.idx.is_empty() || buf.verts.is_empty() {
        return None;
    }
    let vertex_at = scene.vertices.len() as u32;
    let base_vertex = vertex_at as i32;
    let first_index = scene.indices.len() as u32;
    let mut lo = extra_lo;
    let mut hi = extra_hi;
    for v in &buf.verts {
        let p = Vec3::from_array(v.pos);
        lo = lo.min(p);
        hi = hi.max(p);
    }
    let rest = buf.verts;
    if let Some(pivot) = initial_collapse {
        for v in &rest {
            scene.vertices.push(Vertex { pos: pivot, ..*v });
        }
    } else {
        scene.vertices.extend(rest.iter().copied());
    }
    scene.indices.extend(buf.idx.iter().copied());
    let mut obj = GpuObject::new(
        ObjectKind::Model,
        lo.to_array(),
        hi.to_array(),
        first_index,
        buf.idx.len() as u32,
        base_vertex,
    );
    if blend {
        obj.kind |= BLEND_BIT;
    }
    obj.material = mat_id;
    scene.objects.push(obj);
    Some(DynamicVertSpan { vertex_at, rest })
}

fn rotated_bounds(verts: &[Vertex], pivot: Vec3, angles: &[f32]) -> (Vec3, Vec3) {
    let mut lo = Vec3::splat(f32::INFINITY);
    let mut hi = Vec3::splat(f32::NEG_INFINITY);
    for &a in angles {
        let q = glam::Quat::from_rotation_y(a);
        for v in verts {
            let p = pivot + q * (Vec3::from_array(v.pos) - pivot);
            lo = lo.min(p);
            hi = hi.max(p);
        }
    }
    (lo - Vec3::splat(0.05), hi + Vec3::splat(0.05))
}

fn emit_model_fixture_static(
    fx: CeilingFixture,
    mat_brass: u32,
    mat_ceramic: u32,
    by_mat: &mut HashMap<u32, MeshBuf>,
) {
    const N: usize = 12;
    let cx = fx.pos[0] as f32;
    let y_ceil = fx.pos[1] as f32;
    let cz = fx.pos[2] as f32;
    let r_bezel = (fx.radius as f32).clamp(0.11, 0.28);
    let r_dome = r_bezel * 0.86;
    let r_tip = r_bezel * 0.56;
    let y_bezel_bot = y_ceil - 0.016;
    let y_dome_bot = y_ceil - 0.050;

    let ring = |rad: f32, y: f32| -> [[f32; 3]; N] {
        let mut pts = [[0.0; 3]; N];
        for (i, slot) in pts.iter_mut().enumerate() {
            let a = (i as f32 / N as f32) * std::f32::consts::TAU;
            *slot = [cx + rad * a.cos(), y, cz + rad * a.sin()];
        }
        pts
    };

    {
        let buf = by_mat.entry(mat_brass).or_insert_with(|| MeshBuf { verts: vec![], idx: vec![] });
        let col = pack_srgb(0xc6a05c);
        let top = ring(r_bezel, y_ceil);
        let bot = ring(r_bezel, y_bezel_bot);
        let inner = ring(r_dome, y_bezel_bot);
        for i in 0..N {
            let j = (i + 1) % N;
            let a = (i as f32 + 0.5) / N as f32 * std::f32::consts::TAU;
            let n_out = eo_assets::glb::pack_normal(Vec3::new(a.cos(), 0.0, a.sin()));
            let o = buf.verts.len() as u32;
            buf.verts.push(Vertex { pos: top[i], normal: n_out, color: col });
            buf.verts.push(Vertex { pos: bot[i], normal: n_out, color: col });
            buf.verts.push(Vertex { pos: bot[j], normal: n_out, color: col });
            buf.verts.push(Vertex { pos: top[j], normal: n_out, color: col });
            buf.idx.extend_from_slice(&[o, o + 1, o + 2, o, o + 2, o + 3]);

            let n_dn = eo_assets::glb::pack_normal(-Vec3::Y);
            let o2 = buf.verts.len() as u32;
            buf.verts.push(Vertex { pos: bot[i], normal: n_dn, color: col });
            buf.verts.push(Vertex { pos: inner[i], normal: n_dn, color: col });
            buf.verts.push(Vertex { pos: inner[j], normal: n_dn, color: col });
            buf.verts.push(Vertex { pos: bot[j], normal: n_dn, color: col });
            buf.idx.extend_from_slice(&[o2, o2 + 1, o2 + 2, o2, o2 + 2, o2 + 3]);
        }
    }
    // Unlit inner matte opal glass dome (revealed cleanly when the wall light switch turns OFF).
    {
        let buf = by_mat.entry(mat_ceramic).or_insert_with(|| MeshBuf { verts: vec![], idx: vec![] });
        let col = pack_srgb(0xd8d3c9);
        let r0 = ring(r_dome * 0.96, y_bezel_bot + 0.002);
        let r1 = ring(r_tip, y_dome_bot);
        for i in 0..N {
            let j = (i + 1) % N;
            let a = (i as f32 + 0.5) / N as f32 * std::f32::consts::TAU;
            let n_bev = eo_assets::glb::pack_normal(Vec3::new(a.cos() * 0.55, -0.83, a.sin() * 0.55).normalize());
            let o = buf.verts.len() as u32;
            buf.verts.push(Vertex { pos: r0[i], normal: n_bev, color: col });
            buf.verts.push(Vertex { pos: r1[i], normal: n_bev, color: col });
            buf.verts.push(Vertex { pos: r1[j], normal: n_bev, color: col });
            buf.verts.push(Vertex { pos: r0[j], normal: n_bev, color: col });
            buf.idx.extend_from_slice(&[o, o + 1, o + 2, o, o + 2, o + 3]);
        }
        let n_dn = eo_assets::glb::pack_normal(-Vec3::Y);
        let c_idx = buf.verts.len() as u32;
        buf.verts.push(Vertex { pos: [cx, y_dome_bot - 0.002, cz], normal: n_dn, color: col });
        let ring_start = buf.verts.len() as u32;
        for pt in r1 {
            buf.verts.push(Vertex { pos: pt, normal: n_dn, color: col });
        }
        for i in 0..N as u32 {
            buf.idx.extend_from_slice(&[c_idx, ring_start + i, ring_start + ((i + 1) % N as u32)]);
        }
    }
}

fn build_fixture_bulb_buf(fx: CeilingFixture) -> MeshBuf {
    const N: usize = 12;
    let cx = fx.pos[0] as f32;
    let y_ceil = fx.pos[1] as f32;
    let cz = fx.pos[2] as f32;
    let r_bezel = (fx.radius as f32).clamp(0.11, 0.28);
    let r_dome = r_bezel * 0.86;
    let r_tip = r_bezel * 0.58;
    let y_bezel_bot = y_ceil - 0.016;
    let y_dome_mid = y_ceil - 0.044;
    let y_dome_bot = y_ceil - 0.056;
    let ring = |rad: f32, y: f32| -> [[f32; 3]; N] {
        let mut pts = [[0.0; 3]; N];
        for (i, slot) in pts.iter_mut().enumerate() {
            let a = (i as f32 / N as f32) * std::f32::consts::TAU;
            *slot = [cx + rad * a.cos(), y, cz + rad * a.sin()];
        }
        pts
    };
    let mut buf = MeshBuf { verts: vec![], idx: vec![] };
    let col = pack_srgb(0xfff4e0);
    let r0 = ring(r_dome, y_bezel_bot);
    let r1 = ring(r_dome * 0.92, y_dome_mid);
    let r2 = ring(r_tip, y_dome_bot);
    for i in 0..N {
        let j = (i + 1) % N;
        let a = (i as f32 + 0.5) / N as f32 * std::f32::consts::TAU;
        let n_side = eo_assets::glb::pack_normal(Vec3::new(a.cos(), -0.35, a.sin()).normalize());
        let o = buf.verts.len() as u32;
        buf.verts.push(Vertex { pos: r0[i], normal: n_side, color: col });
        buf.verts.push(Vertex { pos: r1[i], normal: n_side, color: col });
        buf.verts.push(Vertex { pos: r1[j], normal: n_side, color: col });
        buf.verts.push(Vertex { pos: r0[j], normal: n_side, color: col });
        buf.idx.extend_from_slice(&[o, o + 1, o + 2, o, o + 2, o + 3]);

        let n_bev = eo_assets::glb::pack_normal(Vec3::new(a.cos() * 0.55, -0.83, a.sin() * 0.55).normalize());
        let o2 = buf.verts.len() as u32;
        buf.verts.push(Vertex { pos: r1[i], normal: n_bev, color: col });
        buf.verts.push(Vertex { pos: r2[i], normal: n_bev, color: col });
        buf.verts.push(Vertex { pos: r2[j], normal: n_bev, color: col });
        buf.verts.push(Vertex { pos: r1[j], normal: n_bev, color: col });
        buf.idx.extend_from_slice(&[o2, o2 + 1, o2 + 2, o2, o2 + 2, o2 + 3]);
    }
    let n_dn = eo_assets::glb::pack_normal(-Vec3::Y);
    let c_idx = buf.verts.len() as u32;
    buf.verts.push(Vertex { pos: [cx, y_dome_bot - 0.004, cz], normal: n_dn, color: col });
    let ring_start = buf.verts.len() as u32;
    for pt in r2 {
        buf.verts.push(Vertex { pos: pt, normal: n_dn, color: col });
    }
    for i in 0..N as u32 {
        buf.idx.extend_from_slice(&[c_idx, ring_start + i, ring_start + ((i + 1) % N as u32)]);
    }
    buf
}

/// Emit a warm-white 2-panel residential interior liner + brushed-brass lever handles on BOTH
/// faces of the exterior front house door, rotating in exact lockstep with `KitDoors`.
fn emit_dynamic_front_door_liner(
    scene: &mut Scene,
    entry: &KitEntry,
    sm: ShellMaterials,
    out: &mut StuccoHouseDynamic,
) -> usize {
    let d = &entry.door;
    let bs = d.basis;
    let hinge_s = (entry.hinge[0] - bs.origin[0]) * bs.u[0] + (entry.hinge[2] - bs.origin[1]) * bs.u[1];
    let near_s0 = (hinge_s - d.s0).abs() < (d.s1 - hinge_s).abs();
    let handle_s = if near_s0 { d.s1 - 0.11 } else { d.s0 + 0.11 };
    let lever_dir = if near_s0 { -1.0 } else { 1.0 };
    let y0 = d.y0 + 0.006;
    let y1 = d.y1 - 0.008;
    let h = (y1 - y0).max(1.8);
    let w_in0 = d.w0 - 0.024;
    let w_in1 = d.w0 - 0.004;

    let mut trim_buf = MeshBuf { verts: vec![], idx: vec![] };
    // Full warm-white residential interior door slab (replaces dark exterior door face inside!)
    push_box_buf(
        &mut trim_buf,
        &BasisBox { basis: bs, s0: d.s0 + 0.012, s1: d.s1 - 0.012, y0, y1, w0: w_in0, w1: w_in1 },
        0xf4efe6,
    );
    // Two raised 2-panel shaker moldings on the interior face
    let p_s0 = d.s0 + 0.13;
    let p_s1 = d.s1 - 0.13;
    if p_s1 > p_s0 + 0.12 {
        push_box_buf(
            &mut trim_buf,
            &BasisBox { basis: bs, s0: p_s0, s1: p_s1, y0: y0 + 0.18, y1: y0 + h * 0.44, w0: w_in0 - 0.008, w1: w_in0 },
            0xfaf7f2,
        );
        push_box_buf(
            &mut trim_buf,
            &BasisBox { basis: bs, s0: p_s0, s1: p_s1, y0: y0 + h * 0.50, y1: y1 - 0.18, w0: w_in0 - 0.008, w1: w_in0 },
            0xfaf7f2,
        );
    }

    let mut brass_buf = MeshBuf { verts: vec![], idx: vec![] };
    let hy = y0 + 0.96;
    let (ls0, ls1) = if lever_dir > 0.0 {
        (handle_s - 0.018, handle_s + 0.115)
    } else {
        (handle_s - 0.115, handle_s + 0.018)
    };
    // Interior brushed-brass rosette, lever handle & deadbolt thumbturn
    push_box_buf(
        &mut brass_buf,
        &BasisBox { basis: bs, s0: handle_s - 0.032, s1: handle_s + 0.032, y0: hy - 0.032, y1: hy + 0.032, w0: w_in0 - 0.014, w1: w_in0 },
        0xcba358,
    );
    push_box_buf(
        &mut brass_buf,
        &BasisBox { basis: bs, s0: ls0, s1: ls1, y0: hy - 0.012, y1: hy + 0.012, w0: w_in0 - 0.056, w1: w_in0 - 0.034 },
        0xd8b164,
    );
    push_box_buf(
        &mut brass_buf,
        &BasisBox { basis: bs, s0: handle_s - 0.012, s1: handle_s + 0.012, y0: hy - 0.012, y1: hy + 0.012, w0: w_in0 - 0.044, w1: w_in0 - 0.010 },
        0xcba358,
    );
    push_box_buf(
        &mut brass_buf,
        &BasisBox { basis: bs, s0: handle_s - 0.026, s1: handle_s + 0.026, y0: hy + 0.10, y1: hy + 0.152, w0: w_in0 - 0.016, w1: w_in0 },
        0xcba358,
    );
    // Exterior brushed-brass rosette & lever handle
    push_box_buf(
        &mut brass_buf,
        &BasisBox { basis: bs, s0: handle_s - 0.032, s1: handle_s + 0.032, y0: hy - 0.032, y1: hy + 0.032, w0: d.w1, w1: d.w1 + 0.014 },
        0xcba358,
    );
    push_box_buf(
        &mut brass_buf,
        &BasisBox { basis: bs, s0: ls0, s1: ls1, y0: hy - 0.012, y1: hy + 0.012, w0: d.w1 + 0.034, w1: d.w1 + 0.056 },
        0xd8b164,
    );
    push_box_buf(
        &mut brass_buf,
        &BasisBox { basis: bs, s0: handle_s - 0.012, s1: handle_s + 0.012, y0: hy - 0.012, y1: hy + 0.012, w0: d.w1 + 0.010, w1: d.w1 + 0.044 },
        0xcba358,
    );

    let pivot = Vec3::new(entry.hinge[0] as f32, entry.hinge[1] as f32, entry.hinge[2] as f32);
    let swing = (std::f64::consts::FRAC_PI_2 * entry.swing) as f32;
    let angles = [0.0, swing * 0.5, swing];
    let (lo_t, hi_t) = rotated_bounds(&trim_buf.verts, pivot, &angles);
    let (lo_b, hi_b) = rotated_bounds(&brass_buf.verts, pivot, &angles);
    let mut spans = Vec::new();
    let mut added = 0;
    if let Some(sp) = commit_dynamic_mesh(scene, sm.trim, false, trim_buf, lo_t, hi_t, None) {
        spans.push(sp);
        added += 1;
    }
    if let Some(sp) = commit_dynamic_mesh(scene, sm.brass, false, brass_buf, lo_b, hi_b, None) {
        spans.push(sp);
        added += 1;
    }
    let (hx, hz) = bs.at(handle_s, (d.w0 + d.w1) * 0.5);
    let c0 = bs.at(d.s0, d.w0 - 0.05);
    let c1 = bs.at(d.s1, d.w1 + 0.05);
    let c2 = bs.at(d.s0, d.w1 + 0.05);
    let c3 = bs.at(d.s1, d.w0 - 0.05);
    let (mut pmin_x, mut pmax_x) = (f64::INFINITY, f64::NEG_INFINITY);
    let (mut pmin_z, mut pmax_z) = (f64::INFINITY, f64::NEG_INFINITY);
    for (x, z) in [c0, c1, c2, c3] {
        pmin_x = pmin_x.min(x);
        pmax_x = pmax_x.max(x);
        pmin_z = pmin_z.min(z);
        pmax_z = pmax_z.max(z);
    }
    out.front_door = Some(DynamicFrontDoorLiner {
        hinge: entry.hinge,
        handle_world: [hx, hy, hz],
        pick_min: [pmin_x - 0.08, y0, pmin_z - 0.08],
        pick_max: [pmax_x + 0.08, y1, pmax_z + 0.08],
        spans,
    });
    added
}

fn friendly_door_label(from: &str, to: &str, rooms: &[PlanRoom]) -> String {
    let kind_of = |id: &str| -> &str {
        rooms.iter().find(|r| r.id == id).map(|r| r.kind.as_str()).unwrap_or("")
    };
    let (a, b) = (kind_of(from), kind_of(to));
    for pref in ["garage", "bedroom", "bath", "kitchen", "dining", "living", "utility", "hall"] {
        if a == pref || b == pref {
            let cap = match pref {
                "garage" => "Garage Entry Door",
                "bedroom" => "Bedroom Door",
                "bath" => "Bathroom Door",
                "kitchen" => "Kitchen Door",
                "dining" => "Dining Door",
                "living" => "Living Room Door",
                "utility" => "Utility Door",
                _ => "Hallway Door",
            };
            return cap.into();
        }
    }
    "Interior Door".into()
}

/// Emit every interior room door CLOSED inside its jamb with 2-panel shaker moldings and
/// brushed-brass lever handles on both sides.
fn emit_dynamic_interior_doors(
    scene: &mut Scene,
    entry: &KitEntry,
    sm: ShellMaterials,
    out: &mut StuccoHouseDynamic,
) -> usize {
    let mut added = 0;
    for idoor in &entry.interior.interactive_doors {
        let bx = idoor.closed_box;
        let bs = bx.basis;
        let mut trim_buf = MeshBuf { verts: vec![], idx: vec![] };
        push_box_buf(&mut trim_buf, &bx, 0xf2ece0);

        let h = (bx.y1 - bx.y0).max(1.8);
        let hs = (idoor.handle_world[0] - bs.origin[0]) * bs.u[0] + (idoor.handle_world[2] - bs.origin[1]) * bs.u[1];
        let hw = (idoor.handle_world[0] - bs.origin[0]) * bs.n[0] + (idoor.handle_world[2] - bs.origin[1]) * bs.n[1];
        let hy = idoor.handle_world[1];

        let mut brass_buf = MeshBuf { verts: vec![], idx: vec![] };
        if idoor.along_s {
            // Leaf runs along `w`, thickness along `s`
            let pw0 = bx.w0 + 0.12;
            let pw1 = bx.w1 - 0.12;
            if pw1 > pw0 + 0.12 {
                for (sa, sb) in [(bx.s0 - 0.006, bx.s0), (bx.s1, bx.s1 + 0.006)] {
                    push_box_buf(&mut trim_buf, &BasisBox { basis: bs, s0: sa, s1: sb, y0: bx.y0 + 0.18, y1: bx.y0 + h * 0.44, w0: pw0, w1: pw1 }, 0xfaf7f2);
                    push_box_buf(&mut trim_buf, &BasisBox { basis: bs, s0: sa, s1: sb, y0: bx.y0 + h * 0.50, y1: bx.y1 - 0.18, w0: pw0, w1: pw1 }, 0xfaf7f2);
                }
            }
            let hinge_w = (idoor.hinge[0] - bs.origin[0]) * bs.n[0] + (idoor.hinge[2] - bs.origin[1]) * bs.n[1];
            let dir = (hinge_w - hw).signum();
            let (lw0, lw1) = if dir > 0.0 { (hw - 0.015, hw + 0.105) } else { (hw - 0.105, hw + 0.015) };
            for (s_rose0, s_rose1, s_lev0, s_lev1) in [
                (bx.s0 - 0.014, bx.s0, bx.s0 - 0.054, bx.s0 - 0.032),
                (bx.s1, bx.s1 + 0.014, bx.s1 + 0.032, bx.s1 + 0.054),
            ] {
                push_box_buf(&mut brass_buf, &BasisBox { basis: bs, s0: s_rose0, s1: s_rose1, y0: hy - 0.030, y1: hy + 0.030, w0: hw - 0.030, w1: hw + 0.030 }, 0xcba358);
                push_box_buf(&mut brass_buf, &BasisBox { basis: bs, s0: s_lev0, s1: s_lev1, y0: hy - 0.011, y1: hy + 0.011, w0: lw0, w1: lw1 }, 0xd8b164);
                push_box_buf(&mut brass_buf, &BasisBox { basis: bs, s0: s_rose0.min(s_lev0), s1: s_rose1.max(s_lev1), y0: hy - 0.010, y1: hy + 0.010, w0: hw - 0.010, w1: hw + 0.010 }, 0xcba358);
            }
        } else {
            // Leaf runs along `s`, thickness along `w`
            let ps0 = bx.s0 + 0.12;
            let ps1 = bx.s1 - 0.12;
            if ps1 > ps0 + 0.12 {
                for (wa, wb) in [(bx.w0 - 0.006, bx.w0), (bx.w1, bx.w1 + 0.006)] {
                    push_box_buf(&mut trim_buf, &BasisBox { basis: bs, s0: ps0, s1: ps1, y0: bx.y0 + 0.18, y1: bx.y0 + h * 0.44, w0: wa, w1: wb }, 0xfaf7f2);
                    push_box_buf(&mut trim_buf, &BasisBox { basis: bs, s0: ps0, s1: ps1, y0: bx.y0 + h * 0.50, y1: bx.y1 - 0.18, w0: wa, w1: wb }, 0xfaf7f2);
                }
            }
            let hinge_s = (idoor.hinge[0] - bs.origin[0]) * bs.u[0] + (idoor.hinge[2] - bs.origin[1]) * bs.u[1];
            let dir = (hinge_s - hs).signum();
            let (ls0, ls1) = if dir > 0.0 { (hs - 0.015, hs + 0.105) } else { (hs - 0.105, hs + 0.015) };
            for (w_rose0, w_rose1, w_lev0, w_lev1) in [
                (bx.w0 - 0.014, bx.w0, bx.w0 - 0.054, bx.w0 - 0.032),
                (bx.w1, bx.w1 + 0.014, bx.w1 + 0.032, bx.w1 + 0.054),
            ] {
                push_box_buf(&mut brass_buf, &BasisBox { basis: bs, s0: hs - 0.030, s1: hs + 0.030, y0: hy - 0.030, y1: hy + 0.030, w0: w_rose0, w1: w_rose1 }, 0xcba358);
                push_box_buf(&mut brass_buf, &BasisBox { basis: bs, s0: ls0, s1: ls1, y0: hy - 0.011, y1: hy + 0.011, w0: w_lev0, w1: w_lev1 }, 0xd8b164);
                push_box_buf(&mut brass_buf, &BasisBox { basis: bs, s0: hs - 0.010, s1: hs + 0.010, y0: hy - 0.010, y1: hy + 0.010, w0: w_rose0.min(w_lev0), w1: w_rose1.max(w_lev1) }, 0xcba358);
            }
        }

        let pivot = Vec3::new(idoor.hinge[0] as f32, idoor.hinge[1] as f32, idoor.hinge[2] as f32);
        let sw = idoor.swing_rad as f32;
        let angles = [0.0, sw * 0.5, sw];
        let (lo_t, hi_t) = rotated_bounds(&trim_buf.verts, pivot, &angles);
        let (lo_b, hi_b) = rotated_bounds(&brass_buf.verts, pivot, &angles);
        let mut spans = Vec::new();
        if let Some(sp) = commit_dynamic_mesh(scene, sm.trim, false, trim_buf, lo_t, hi_t, None) {
            spans.push(sp);
            added += 1;
        }
        if let Some(sp) = commit_dynamic_mesh(scene, sm.brass, false, brass_buf, lo_b, hi_b, None) {
            spans.push(sp);
            added += 1;
        }
        out.interior_doors.push(DynamicInteriorDoor {
            id: idoor.id.clone(),
            label: friendly_door_label(&idoor.from, &idoor.to, &entry.interior.rooms),
            storey: idoor.storey,
            from: idoor.from.clone(),
            to: idoor.to.clone(),
            hinge: idoor.hinge,
            closed_centre: idoor.closed_centre,
            half: idoor.half,
            closed_yaw: idoor.closed_yaw,
            swing_rad: idoor.swing_rad,
            handle_world: idoor.handle_world,
            along_s: idoor.along_s,
            width: idoor.width,
            spans,
        });
    }
    added
}

/// Emit the 4-panel articulated sectional steel garage door (CLOSED vertically at rest with
/// top-row frosted glass lites), overhead LiftMaster trolley, and the physical clickable
/// garage wall button console (with EMT conduit, tactile push pad & dual amber/green LEDs).
fn emit_dynamic_garage_door_and_button(
    scene: &mut Scene,
    entry: &KitEntry,
    sm: ShellMaterials,
    garage_occupied: &[[f64; 4]],
    out: &mut StuccoHouseDynamic,
) -> usize {
    let Some(go) = &entry.interior.garage_opening else {
        return 0;
    };
    let bs = entry.door.basis;
    let g_room = entry.interior.rooms.iter().find(|r| r.kind == "garage");
    let floor_y = g_room.map_or(go.y0, |r| r.floor_y + 0.032);
    let ceil_y = g_room.map_or(go.y1 + 0.30, |r| r.ceiling_y);
    let track_y = (ceil_y - 0.14).max(go.y1 + 0.08);
    let door_h = (go.y1 - floor_y).max(1.80);
    let panel_h = door_h / 4.0;
    let curve_r = (track_y - (go.y1 - 0.18)).clamp(0.18, 0.34);
    let travel = (track_y - curve_r - floor_y).max(0.2) + std::f64::consts::FRAC_PI_2 * curve_r + 0.14;
    let w_closed = ((go.w0 + go.w1) * 0.5 - 0.04).min(go.w0 - 0.02);
    let s0 = go.s0 + 0.012;
    let s1 = go.s1 - 0.012;
    let width = (s1 - s0).max(1.2);
    let half_t = 0.024;

    // Expanded AABB covering the ENTIRE vertical-to-horizontal L-track travel envelope.
    let w_env_lo = w_closed - curve_r - travel - 0.25;
    let w_env_hi = w_closed + 0.18;
    let mut env_lo = Vec3::splat(f32::INFINITY);
    let mut env_hi = Vec3::splat(f32::NEG_INFINITY);
    for &s in &[s0 - 0.08, s1 + 0.08] {
        for &w in &[w_env_lo, w_env_hi] {
            let (x, z) = bs.at(s, w);
            for &y in &[floor_y - 0.05, track_y + 0.16] {
                let p = Vec3::new(x as f32, y as f32, z as f32);
                env_lo = env_lo.min(p);
                env_hi = env_hi.max(p);
            }
        }
    }

    let mut added = 0usize;
    let mut panels: [Vec<DynamicVertSpan>; 4] = Default::default();
    let bay_n = 4usize;
    let bay_w = (width - 0.18) / bay_n as f64;
    for p in 0..4usize {
        let py0 = floor_y + p as f64 * panel_h + 0.003;
        let py1 = floor_y + (p + 1) as f64 * panel_h - 0.003;
        let mut paint_buf = MeshBuf { verts: vec![], idx: vec![] };
        let mut metal_buf = MeshBuf { verts: vec![], idx: vec![] };
        let mut lite_buf = MeshBuf { verts: vec![], idx: vec![] };

        if p < 3 {
            // Solid insulated carriage steel section
            push_box_buf(
                &mut paint_buf,
                &BasisBox { basis: bs, s0, s1, y0: py0, y1: py1, w0: w_closed - half_t, w1: w_closed + half_t },
                0xede8df,
            );
            // 4 raised carriage-panel molding frames on exterior (+w) & interior (-w) faces
            let my0 = py0 + 0.085;
            let my1 = py1 - 0.085;
            if my1 > my0 + 0.08 {
                for b in 0..bay_n {
                    let ms0 = s0 + 0.09 + b as f64 * bay_w + 0.05;
                    let ms1 = s0 + 0.09 + (b + 1) as f64 * bay_w - 0.05;
                    if ms1 > ms0 + 0.10 {
                        push_box_buf(
                            &mut paint_buf,
                            &BasisBox { basis: bs, s0: ms0, s1: ms1, y0: my0, y1: my1, w0: w_closed + half_t, w1: w_closed + half_t + 0.009 },
                            0xf6f2ea,
                        );
                        push_box_buf(
                            &mut paint_buf,
                            &BasisBox { basis: bs, s0: ms0, s1: ms1, y0: my0, y1: my1, w0: w_closed - half_t - 0.006, w1: w_closed - half_t },
                            0xe3ddd3,
                        );
                    }
                }
            }
            // Bottom EPDM rubber weatherseal on panel 0
            if p == 0 {
                push_box_buf(
                    &mut metal_buf,
                    &BasisBox { basis: bs, s0, s1, y0: floor_y, y1: floor_y + 0.028, w0: w_closed - half_t - 0.002, w1: w_closed + half_t + 0.002 },
                    0x26282b,
                );
            }
        } else {
            // Top section (panel 3): steel frame stiles/rails around 4 frosted glass window lites!
            let wy0 = py0 + 0.105;
            let wy1 = py1 - 0.105;
            push_box_buf(&mut paint_buf, &BasisBox { basis: bs, s0, s1, y0: py0, y1: wy0, w0: w_closed - half_t, w1: w_closed + half_t }, 0xede8df);
            push_box_buf(&mut paint_buf, &BasisBox { basis: bs, s0, s1, y0: wy1, y1: py1, w0: w_closed - half_t, w1: w_closed + half_t }, 0xede8df);
            // Outer stiles + 3 mullions separating the 4 top lites
            let stile_w = 0.11;
            push_box_buf(&mut paint_buf, &BasisBox { basis: bs, s0, s1: s0 + stile_w, y0: wy0, y1: wy1, w0: w_closed - half_t, w1: w_closed + half_t }, 0xede8df);
            push_box_buf(&mut paint_buf, &BasisBox { basis: bs, s0: s1 - stile_w, s1, y0: wy0, y1: wy1, w0: w_closed - half_t, w1: w_closed + half_t }, 0xede8df);
            let inner_span = (s1 - stile_w) - (s0 + stile_w);
            let mullion_w = 0.075;
            let lite_w = (inner_span - 3.0 * mullion_w) / 4.0;
            for b in 0..4usize {
                let ls0 = s0 + stile_w + b as f64 * (lite_w + mullion_w);
                let ls1 = ls0 + lite_w;
                if b < 3 {
                    push_box_buf(&mut paint_buf, &BasisBox { basis: bs, s0: ls1, s1: ls1 + mullion_w, y0: wy0, y1: wy1, w0: w_closed - half_t, w1: w_closed + half_t }, 0xede8df);
                }
                // Frosted window lite pane (translucent architectural glass, zero shadow cast!)
                let (x0, z0) = bs.at(ls0, w_closed);
                let (x1, z1) = bs.at(ls1, w_closed);
                let n = eo_assets::glb::pack_normal(Vec3::new(bs.n[0] as f32, 0.0, bs.n[1] as f32));
                let col = pack_srgb(0xf4f7fa);
                let o = lite_buf.verts.len() as u32;
                lite_buf.verts.push(Vertex { pos: [x0 as f32, wy0 as f32, z0 as f32], normal: n, color: col });
                lite_buf.verts.push(Vertex { pos: [x1 as f32, wy0 as f32, z1 as f32], normal: n, color: col });
                lite_buf.verts.push(Vertex { pos: [x1 as f32, wy1 as f32, z1 as f32], normal: n, color: col });
                lite_buf.verts.push(Vertex { pos: [x0 as f32, wy1 as f32, z0 as f32], normal: n, color: col });
                lite_buf.idx.extend_from_slice(&[o, o + 1, o + 2, o, o + 2, o + 3]);
            }
        }
        // Galvanized interior reinforcement hinge brackets at panel ends & center
        for &hs in &[s0 + 0.04, (s0 + s1) * 0.5, s1 - 0.08] {
            push_box_buf(
                &mut metal_buf,
                &BasisBox { basis: bs, s0: hs, s1: hs + 0.045, y0: py1 - 0.06, y1: py1 - 0.005, w0: w_closed - half_t - 0.014, w1: w_closed - half_t },
                0x6e7378,
            );
        }
        if let Some(sp) = commit_dynamic_mesh(scene, sm.trim, false, paint_buf, env_lo, env_hi, None) {
            panels[p].push(sp);
            added += 1;
        }
        if let Some(sp) = commit_dynamic_mesh(scene, sm.dark_metal, false, metal_buf, env_lo, env_hi, None) {
            panels[p].push(sp);
            added += 1;
        }
        if let Some(sp) = commit_dynamic_mesh(scene, sm.glass, true, lite_buf, env_lo, env_hi, None) {
            panels[p].push(sp);
            added += 1;
        }
    }

    // Overhead LiftMaster trolley carriage sliding backward along the central T-rail
    let mid_s = (s0 + s1) * 0.5;
    let trolley_w0 = w_closed - 0.14;
    let mut trolley_buf = MeshBuf { verts: vec![], idx: vec![] };
    push_box_buf(
        &mut trolley_buf,
        &BasisBox { basis: bs, s0: mid_s - 0.055, s1: mid_s + 0.055, y0: track_y + 0.02, y1: track_y + 0.095, w0: trolley_w0 - 0.10, w1: trolley_w0 + 0.10 },
        0x363a40,
    );
    let mut trolley_spans = Vec::new();
    if let Some(sp) = commit_dynamic_mesh(scene, sm.dark_metal, false, trolley_buf, env_lo, env_hi, None) {
        trolley_spans.push(sp);
        added += 1;
    }

    // Closed barrier collider & pick AABB
    let (bcx, bcz) = bs.at(mid_s, w_closed);
    let barrier_yaw = (-bs.u[1]).atan2(bs.u[0]);
    let mut pmin = [f64::INFINITY; 3];
    let mut pmax = [f64::NEG_INFINITY; 3];
    for &s in &[s0, s1] {
        for &w in &[w_closed - 0.08, w_closed + 0.08] {
            let (x, z) = bs.at(s, w);
            pmin[0] = pmin[0].min(x);
            pmax[0] = pmax[0].max(x);
            pmin[2] = pmin[2].min(z);
            pmax[2] = pmax[2].max(z);
        }
    }
    pmin[1] = floor_y;
    pmax[1] = go.y1;

    out.garage_door = Some(DynamicGarageDoor {
        basis: bs,
        s0,
        s1,
        floor_y,
        header_y: go.y1,
        track_y,
        curve_r,
        w_closed,
        panel_h,
        travel,
        panels,
        trolley_spans,
        trolley_w0,
        barrier_centre: [bcx, (floor_y + go.y1) * 0.5, bcz],
        barrier_half: [width * 0.5, door_h * 0.5, 0.06],
        barrier_yaw,
        pick_min: pmin,
        pick_max: pmax,
    });

    // Physical LiftMaster-style wall button console on the wide interior garage aisle wall!
    if let Some(gr) = g_room {
        let aisle_side = if gr.rect[1] - mid_s >= mid_s - gr.rect[0] { 1.0 } else { -1.0 };
        let (s_face, in_s) = if aisle_side > 0.0 {
            (gr.rect[1] - 0.072, -1.0)
        } else {
            (gr.rect[0] + 0.072, 1.0)
        };
        let is_clear_w = |w: f64| -> bool {
            if w < gr.rect[2] + 0.45 || w > gr.rect[3] - 0.85 {
                return false;
            }
            let b_s0 = s_face.min(s_face + in_s * 0.30);
            let b_s1 = s_face.max(s_face + in_s * 0.30);
            !garage_occupied.iter().any(|o| b_s1 > o[0] - 0.08 && b_s0 < o[1] + 0.08 && (w + 0.24) > o[2] && (w - 0.24) < o[3])
        };
        let w_btn = [
            gr.rect[2] + 3.05,
            gr.rect[2] + 2.85,
            gr.rect[2] + 2.48,
            gr.rect[2] + 2.18,
            (gr.rect[2] + gr.rect[3]) * 0.5,
        ]
        .into_iter()
        .find(|&w| is_clear_w(w))
        .unwrap_or((gr.rect[2] + gr.rect[3]) * 0.5);
        let y_btn = gr.floor_y + 1.32;
        let s_box = |d0: f64, d1: f64| {
            let a = s_face + in_s * d0;
            let b = s_face + in_s * d1;
            (a.min(b), a.max(b))
        };

        // Static wall console plate, dark bezel, & vertical galvanized EMT conduit up to ceiling
        let mut housing_buf = MeshBuf { verts: vec![], idx: vec![] };
        let (hs0, hs1) = s_box(0.0, 0.028);
        push_box_buf(&mut housing_buf, &BasisBox { basis: bs, s0: hs0, s1: hs1, y0: y_btn - 0.092, y1: y_btn + 0.092, w0: w_btn - 0.062, w1: w_btn + 0.062 }, 0xf4f2ec);
        let mut bezel_buf = MeshBuf { verts: vec![], idx: vec![] };
        let (bs0, bs1) = s_box(0.026, 0.036);
        push_box_buf(&mut bezel_buf, &BasisBox { basis: bs, s0: bs0, s1: bs1, y0: y_btn - 0.076, y1: y_btn + 0.076, w0: w_btn - 0.048, w1: w_btn + 0.048 }, 0x262a30);
        // Vertical steel EMT conduit pipe running from top of button console up to the ceiling
        let (cs0, cs1) = s_box(0.0, 0.022);
        push_box_buf(&mut bezel_buf, &BasisBox { basis: bs, s0: cs0, s1: cs1, y0: y_btn + 0.090, y1: ceil_y - 0.02, w0: w_btn - 0.011, w1: w_btn + 0.011 }, 0x8d9399);

        let pad_ext = Vec3::splat(0.06);
        let (wx, wz) = bs.at(s_face + in_s * 0.035, w_btn);
        let btn_v = Vec3::new(wx as f32, y_btn as f32, wz as f32);
        if commit_dynamic_mesh(scene, sm.trim, false, housing_buf, btn_v - pad_ext, btn_v + pad_ext, None).is_some() {
            added += 1;
        }
        if commit_dynamic_mesh(scene, sm.dark_metal, false, bezel_buf, btn_v - pad_ext, btn_v + pad_ext, None).is_some() {
            added += 1;
        }

        // Dynamic tactile push-button bar (depresses 9 mm inward when clicked!)
        let mut pad_buf = MeshBuf { verts: vec![], idx: vec![] };
        let (ps0, ps1) = s_box(0.034, 0.052);
        push_box_buf(&mut pad_buf, &BasisBox { basis: bs, s0: ps0, s1: ps1, y0: y_btn - 0.056, y1: y_btn + 0.012, w0: w_btn - 0.038, w1: w_btn + 0.038 }, 0xe4e8ee);
        let mut pad_spans = Vec::new();
        if let Some(sp) = commit_dynamic_mesh(scene, sm.ceramic, false, pad_buf, btn_v - pad_ext, btn_v + pad_ext, None) {
            pad_spans.push(sp);
            added += 1;
        }

        // Dynamic amber (closed) & green (moving/open) glowing status LEDs right above push bar
        let (ls0, ls1) = s_box(0.035, 0.046);
        let (lx, lz) = bs.at(s_face + in_s * 0.038, w_btn);
        let led_pivot = [lx as f32, (y_btn + 0.044) as f32, lz as f32];
        let mut amber_buf = MeshBuf { verts: vec![], idx: vec![] };
        push_box_buf(&mut amber_buf, &BasisBox { basis: bs, s0: ls0, s1: ls1, y0: y_btn + 0.034, y1: y_btn + 0.054, w0: w_btn - 0.030, w1: w_btn + 0.030 }, 0xffb84d);
        let mut green_buf = MeshBuf { verts: vec![], idx: vec![] };
        push_box_buf(&mut green_buf, &BasisBox { basis: bs, s0: ls0, s1: ls1, y0: y_btn + 0.034, y1: y_btn + 0.054, w0: w_btn - 0.030, w1: w_btn + 0.030 }, 0x4dff88);

        let led_amber_span = commit_dynamic_mesh(scene, sm.led_amber, false, amber_buf, btn_v - pad_ext, btn_v + pad_ext, None);
        if led_amber_span.is_some() {
            added += 1;
        }
        // Green LED starts collapsed until garage button is clicked!
        let led_green_span = commit_dynamic_mesh(scene, sm.led_green, false, green_buf, btn_v - pad_ext, btn_v + pad_ext, Some(led_pivot));
        if led_green_span.is_some() {
            added += 1;
        }

        let (sx, sz) = bs.at(s_face + in_s * 0.46, w_btn);
        let out_n = [in_s * bs.u[0], 0.0, in_s * bs.u[1]];
        let face_yaw = (-out_n[0]).atan2(-out_n[2]);
        out.wall_button = Some(DynamicWallButton {
            world_pos: [wx, y_btn, wz],
            out_normal: out_n,
            stand_pos: [sx, gr.floor_y + 0.032, sz],
            face_yaw,
            pick_min: [wx - 0.16, y_btn - 0.18, wz - 0.16],
            pick_max: [wx + 0.16, y_btn + 0.18, wz + 0.16],
            pad_spans,
            led_amber_span,
            led_green_span,
            led_pivot,
        });
    }

    added
}

/// Emit wall-mounted rocker light switches beside room doorways + dynamic ceiling bulb domes
/// so every room's lights can be clicked / pressed with `E` to turn ON/OFF!
fn emit_dynamic_light_switches(
    scene: &mut Scene,
    entry: &KitEntry,
    sm: ShellMaterials,
    room_fixtures: &HashMap<String, Vec<(usize, CeilingFixture)>>,
    fixture_light_indices: &[usize],
    out: &mut StuccoHouseDynamic,
) -> usize {
    let bs = entry.door.basis;
    let mut added = 0usize;
    for r in &entry.interior.rooms {
        if matches!(r.kind.as_str(), "stair" | "landing" | "closet") {
            continue;
        }
        let Some(fxs) = room_fixtures.get(&r.id) else {
            continue;
        };
        if fxs.is_empty() {
            continue;
        }
        // Commit each room's glowing ceiling fixture domes as dynamic spans
        let mut bulb_spans = Vec::new();
        let mut bulb_pivots = Vec::new();
        let mut light_indices = Vec::new();
        for &(fx_idx, fx) in fxs {
            let b_buf = build_fixture_bulb_buf(fx);
            let piv = [fx.pos[0] as f32, (fx.pos[1] - 0.012) as f32, fx.pos[2] as f32];
            let p = Vec3::from_array(piv);
            if let Some(sp) = commit_dynamic_mesh(scene, sm.lamp, false, b_buf, p - Vec3::splat(0.32), p + Vec3::splat(0.32), None) {
                bulb_spans.push(sp);
                bulb_pivots.push(piv);
                added += 1;
            }
            if let Some(&li) = fixture_light_indices.get(fx_idx) {
                light_indices.push(li);
            }
        }
        if light_indices.is_empty() {
            continue;
        }

        // Mount a satin-white wall rocker switch at y = floor + 1.22 m strictly on a SOLID wall
        // span (clear of every doorway, front door, and window opening!).
        let y_sw = r.floor_y + 1.22;
        let wall_spot_clear = |s_w: f64, w_w: f64| -> bool {
            let near_door = entry.interior.doors.iter().any(|d| {
                d.storey == r.storey
                    && (d.at[0] - s_w).abs() < (if d.along_s { 0.45 } else { d.width * 0.5 + 0.25 })
                    && (d.at[1] - w_w).abs() < (if d.along_s { d.width * 0.5 + 0.25 } else { 0.45 })
            });
            let near_front = (entry.sill - r.floor_y).abs() < 0.6
                && s_w >= entry.door.s0 - 0.35
                && s_w <= entry.door.s1 + 0.35
                && w_w >= entry.door.w0 - 0.45
                && w_w <= entry.door.w1 + 0.45;
            let near_win = entry.interior.windows.iter().any(|win| {
                win.y0 <= y_sw + 0.25
                    && win.y1 >= y_sw - 0.25
                    && s_w >= win.s0 - 0.25
                    && s_w <= win.s1 + 0.25
                    && w_w >= win.w0 - 0.25
                    && w_w <= win.w1 + 0.25
            });
            !near_door && !near_front && !near_win
        };
        let mut chosen: Option<(f64, f64, f64)> = None;
        let s_left = r.rect[0] + 0.072;
        let s_right = r.rect[1] - 0.072;
        let w_lo = r.rect[2] + 0.36;
        let w_hi = r.rect[3] - 0.36;
        let w_mid = (r.rect[2] + r.rect[3]) * 0.5;
        let candidates: Vec<(f64, f64, f64)> = if r.kind == "living" {
            vec![
                (s_right, -1.0, (r.rect[2] + 1.48).clamp(w_lo, w_hi)),
                (s_left, 1.0, (r.rect[2] + 0.55).clamp(w_lo, w_hi)),
                (s_left, 1.0, w_mid),
                (s_right, -1.0, w_mid),
            ]
        } else if r.kind == "garage" {
            let mid_s = entry.interior.garage_opening.as_ref().map_or((r.rect[0] + r.rect[1]) * 0.5, |g| (g.s0 + g.s1) * 0.5);
            if r.rect[1] - mid_s >= mid_s - r.rect[0] {
                vec![(s_right, -1.0, w_lo), (s_right, -1.0, (r.rect[2] + 0.72).clamp(w_lo, w_hi)), (s_left, 1.0, w_lo)]
            } else {
                vec![(s_left, 1.0, w_lo), (s_left, 1.0, (r.rect[2] + 0.72).clamp(w_lo, w_hi)), (s_right, -1.0, w_lo)]
            }
        } else {
            vec![
                (s_left, 1.0, w_mid),
                (s_right, -1.0, w_mid),
                (s_left, 1.0, w_lo),
                (s_right, -1.0, w_lo),
                (s_left, 1.0, w_hi),
                (s_right, -1.0, w_hi),
            ]
        };
        for (sf, ins, ww) in candidates {
            if wall_spot_clear(sf, ww) {
                chosen = Some((sf, ins, ww));
                break;
            }
        }
        let Some((s_face, in_s, w_sw)) = chosen else {
            continue;
        };
        let s_box = |d0: f64, d1: f64| {
            let a = s_face + in_s * d0;
            let b = s_face + in_s * d1;
            (a.min(b), a.max(b))
        };
        let (wx, wz) = bs.at(s_face + in_s * 0.016, w_sw);
        let sw_v = Vec3::new(wx as f32, y_sw as f32, wz as f32);
        let mut plate_buf = MeshBuf { verts: vec![], idx: vec![] };
        let (ps0, ps1) = s_box(0.0, 0.012);
        push_box_buf(&mut plate_buf, &BasisBox { basis: bs, s0: ps0, s1: ps1, y0: y_sw - 0.062, y1: y_sw + 0.062, w0: w_sw - 0.042, w1: w_sw + 0.042 }, 0xf8f6f0);
        if commit_dynamic_mesh(scene, sm.trim, false, plate_buf, sw_v - Vec3::splat(0.08), sw_v + Vec3::splat(0.08), None).is_some() {
            added += 1;
        }
        let mut paddle_buf = MeshBuf { verts: vec![], idx: vec![] };
        let (rs0, rs1) = s_box(0.010, 0.024);
        push_box_buf(&mut paddle_buf, &BasisBox { basis: bs, s0: rs0, s1: rs1, y0: y_sw - 0.032, y1: y_sw + 0.032, w0: w_sw - 0.018, w1: w_sw + 0.018 }, 0xedeae2);
        let mut paddle_spans = Vec::new();
        if let Some(sp) = commit_dynamic_mesh(scene, sm.ceramic, false, paddle_buf, sw_v - Vec3::splat(0.08), sw_v + Vec3::splat(0.08), None) {
            paddle_spans.push(sp);
            added += 1;
        }
        let room_label = match r.kind.as_str() {
            "living" => "Living Room Lights",
            "dining" => "Dining Room Lights",
            "kitchen" => "Kitchen Lights",
            "bedroom" => "Bedroom Lights",
            "bath" => "Bathroom Lights",
            "garage" => "Garage Lights",
            "utility" => "Utility Lights",
            _ => "Room Lights",
        };
        out.light_switches.push(DynamicLightSwitch {
            room_id: r.id.clone(),
            label: room_label.into(),
            world_pos: [wx, y_sw, wz],
            pivot: [wx, y_sw, wz],
            tilt_axis: [bs.n[0], 0.0, bs.n[1]],
            pick_min: [wx - 0.14, y_sw - 0.16, wz - 0.14],
            pick_max: [wx + 0.14, y_sw + 0.16, wz + 0.14],
            paddle_spans,
            bulb_spans,
            bulb_pivots,
            light_indices,
        });
    }
    added
}

/// Emit sculpted multi-layered fireplace flames & glowing hearth ember coals (starts collapsed
/// / unlit at rest; expands and flickers smoothly when lit!).
fn emit_dynamic_fireplace(
    scene: &mut Scene,
    bs: eo_kit::frame::Basis,
    fp: &FireplaceMeta,
    sm: ShellMaterials,
    out: &mut StuccoHouseDynamic,
) -> usize {
    let (fx, fz) = bs.at(fp.s, fp.w);
    let fire_origin = [fx as f32, (fp.y + 0.22) as f32, fz as f32];
    let origin_v = Vec3::from_array(fire_origin);
    let ext = Vec3::new(0.45, 0.55, 0.45);
    let mut added = 0usize;

    // Glowing ember coal bed beneath the oak logs
    let mut ember_buf = MeshBuf { verts: vec![], idx: vec![] };
    push_box_buf(
        &mut ember_buf,
        &BasisBox { basis: bs, s0: fp.s - 0.075, s1: fp.s + 0.075, y0: fp.y + 0.14, y1: fp.y + 0.21, w0: fp.w - 0.22, w1: fp.w + 0.22 },
        0xff5518,
    );
    let mut ember_spans = Vec::new();
    if let Some(sp) = commit_dynamic_mesh(scene, sm.flame_outer, false, ember_buf, origin_v - ext, origin_v + ext, Some(fire_origin)) {
        ember_spans.push(sp);
        added += 1;
    }

    // Sculpted diamond-tapered outer orange & inner gold flame tongues
    let push_flame_tongue = |buf: &mut MeshBuf, s_off: f64, w_off: f64, y_base: f64, h: f64, r_s: f64, r_w: f64, rgb: u32| {
        let (cx, cz) = bs.at(fp.s + s_off, fp.w + w_off);
        let mid_y = (y_base + h * 0.34) as f32;
        let top_y = (y_base + h) as f32;
        let bot_y = y_base as f32;
        let u = Vec3::new(bs.u[0] as f32, 0.0, bs.u[1] as f32);
        let n = Vec3::new(bs.n[0] as f32, 0.0, bs.n[1] as f32);
        let c = Vec3::new(cx as f32, mid_y, cz as f32);
        let ring = [
            c - u * r_s as f32,
            c + n * r_w as f32,
            c + u * r_s as f32,
            c - n * r_w as f32,
        ];
        let bot = Vec3::new(cx as f32, bot_y, cz as f32);
        let top = Vec3::new(cx as f32, top_y, cz as f32);
        let col = pack_srgb(rgb);
        let mut tri = |a: Vec3, b: Vec3, d: Vec3| {
            let norm = eo_assets::glb::pack_normal((b - a).cross(d - a).normalize_or(Vec3::Y));
            let o = buf.verts.len() as u32;
            buf.verts.push(Vertex { pos: a.to_array(), normal: norm, color: col });
            buf.verts.push(Vertex { pos: b.to_array(), normal: norm, color: col });
            buf.verts.push(Vertex { pos: d.to_array(), normal: norm, color: col });
            buf.idx.extend_from_slice(&[o, o + 1, o + 2]);
        };
        for i in 0..4 {
            let j = (i + 1) % 4;
            tri(bot, ring[j], ring[i]);
            tri(ring[i], ring[j], top);
        }
    };

    let mut outer_buf = MeshBuf { verts: vec![], idx: vec![] };
    for &(so, wo, h, rs, rw) in &[
        (0.00, 0.00, 0.34, 0.055, 0.095),
        (-0.02, -0.11, 0.27, 0.045, 0.075),
        (0.01, 0.12, 0.29, 0.045, 0.080),
        (0.02, -0.05, 0.24, 0.040, 0.065),
        (-0.01, 0.06, 0.25, 0.040, 0.065),
    ] {
        push_flame_tongue(&mut outer_buf, so, wo, fp.y + 0.20, h, rs, rw, 0xff6e1a);
    }
    let mut core_buf = MeshBuf { verts: vec![], idx: vec![] };
    for &(so, wo, h, rs, rw) in &[
        (0.00, 0.00, 0.22, 0.032, 0.052),
        (-0.01, -0.09, 0.17, 0.026, 0.042),
        (0.01, 0.09, 0.18, 0.026, 0.044),
    ] {
        push_flame_tongue(&mut core_buf, so, wo, fp.y + 0.21, h, rs, rw, 0xffe484);
    }

    let mut flame_spans = Vec::new();
    if let Some(sp) = commit_dynamic_mesh(scene, sm.flame_outer, false, outer_buf, origin_v - ext, origin_v + ext, Some(fire_origin)) {
        flame_spans.push(sp);
        added += 1;
    }
    if let Some(sp) = commit_dynamic_mesh(scene, sm.flame_core, false, core_buf, origin_v - ext, origin_v + ext, Some(fire_origin)) {
        flame_spans.push(sp);
        added += 1;
    }

    let (px, pz) = bs.at(fp.s + fp.ds * 0.22, fp.w + fp.dw * 0.22);
    out.fireplace = Some(DynamicFireplace {
        world_pos: [px, fp.y + 0.45, pz],
        fire_origin,
        pick_min: [px - 0.55, fp.y + 0.05, pz - 0.55],
        pick_max: [px + 0.55, fp.y + 0.92, pz + 0.55],
        flame_spans,
        ember_spans,
        light_index: fp.light_index,
    });
    added
}

/// Build a right-handed (`det > 0`) world affine `(Mat3, Vec3)` mapping a hinge-origin hero GLB
/// (`x in [0, glb_w]`, `y in [0, glb_h]`, exterior face `+Z`) across `[s0..s1, y0..y1]` at `w_mid`
/// so its exterior `+Z` face ALWAYS points outward along `+bs.n` without mirroring text or normals.
fn hinge_hero_transform(
    bs: eo_kit::frame::Basis,
    s0: f64,
    s1: f64,
    y0: f64,
    y1: f64,
    w_mid: f64,
    hinge_near_s0: bool,
    glb_w: f64,
    glb_h: f64,
) -> (Mat3, Vec3) {
    let width = (s1 - s0).max(0.4);
    let height = (y1 - y0).max(1.5);
    let sx = (width / glb_w) as f32;
    let sy = (height / glb_h) as f32;
    let u = Vec3::new(bs.u[0] as f32, 0.0, bs.u[1] as f32).normalize_or(Vec3::X);
    let n_out = Vec3::new(bs.n[0] as f32, 0.0, bs.n[1] as f32).normalize_or(Vec3::Z);
    // In right-handed coordinates `(x_axis × Y) · z_axis > 0`.
    let want_leaf_dir = if hinge_near_s0 { u } else { -u };
    let (x_axis, origin_s) = if want_leaf_dir.cross(Vec3::Y).dot(n_out) >= 0.0 {
        (want_leaf_dir, if hinge_near_s0 { s0 } else { s1 })
    } else {
        (-want_leaf_dir, if hinge_near_s0 { s1 } else { s0 })
    };
    let (ox, oz) = bs.at(origin_s, w_mid);
    let linear = Mat3::from_cols(x_axis * sx, Vec3::Y * sy, n_out);
    (linear, Vec3::new(ox as f32, y0 as f32, oz as f32))
}

/// (`--doelger-blueprint`) Emit the Cycles-baked 4K PBR 1941 Henry Doelger 4-panel mahogany front
/// door with ornate cast-brass speakeasy peephole grille (`doelger_speakeasy_door_hero.glb`),
/// hinged at `entry.hinge` and rotating smoothly in lockstep with `KitDoors`.
///
/// Positioned with its exterior `+Z` face strictly along `+bs.n` (facing the sunlit top terrazzo
/// landing) and proud of `KitDoors`'s exterior `door-leaf`/`door_leaf_detail` (`d.w1 + 0.030`),
/// paired with a stained-mahogany interior 4-panel liner + brushed-brass lever covering `d.w0`
/// so neither face ever z-fights with the underlying `KitDoors` leaf.
fn emit_dynamic_doelger_front_door(
    scene: &mut Scene,
    materials: &MaterialTable,
    hero_lib: &Uv0HeroLibrary,
    entry: &KitEntry,
    sm: ShellMaterials,
    out: &mut StuccoHouseDynamic,
) -> usize {
    let d = &entry.door;
    let bs = d.basis;
    let hinge_s = (entry.hinge[0] - bs.origin[0]) * bs.u[0] + (entry.hinge[2] - bs.origin[1]) * bs.u[1];
    let near_s0 = (hinge_s - d.s0).abs() < (d.s1 - hinge_s).abs();
    let handle_s = if near_s0 { d.s1 - 0.09 } else { d.s0 + 0.09 };
    let lever_dir = if near_s0 { -1.0 } else { 1.0 };
    let y0 = d.y0 + 0.004;
    let y1 = d.y1 - 0.004;
    let h = (y1 - y0).max(1.8);
    // Offset center to `d.w1 + 0.026` so the hero's recessed mahogany panels (`+0.010` local ->
    // `d.w1 + 0.036`) clear `KitDoors`'s `door-panel` (`d.w1 + 0.014`) & `grille-bar` (`d.w1 + 0.030`),
    // outer stiles (`+0.024` -> `d.w1 + 0.050`) sit flush with `door-casing`, and the ornate cast-brass
    // speakeasy grille (`+0.024..+0.046`) gleams cleanly on the exterior `+bs.n` porch face.
    let w_hero = d.w1 + 0.026;

    let (linear, origin) = hinge_hero_transform(bs, d.s0, d.s1, y0, y1, w_hero, near_s0, 0.91, 2.03);
    let v_first = scene.vertices.len() as u32;
    let obj_first = scene.objects.len();
    let mut stats = Uv0HeroStats::default();
    if !hero_lib.append_instance_transform(
        scene,
        materials,
        "doelger_speakeasy_door_hero",
        linear,
        origin,
        ObjectKind::Model,
        &mut stats,
    ) {
        return 0;
    }
    let rest = scene.vertices[v_first as usize..].to_vec();
    let pivot = Vec3::new(entry.hinge[0] as f32, entry.hinge[1] as f32, entry.hinge[2] as f32);
    let swing = (std::f64::consts::FRAC_PI_2 * entry.swing) as f32;
    let angles = [0.0, swing * 0.5, swing];
    let (lo, hi) = rotated_bounds(&rest, pivot, &angles);
    for obj in &mut scene.objects[obj_first..] {
        for k in 0..3 {
            obj.min[k] = obj.min[k].min(lo[k]);
            obj.max[k] = obj.max[k].max(hi[k]);
        }
    }
    let mut added = scene.objects.len() - obj_first;
    let mut spans = vec![DynamicVertSpan { vertex_at: v_first, rest }];

    // Interior foyer face (`-bs.n`): stained mahogany 4-panel liner + stile edge caps + brass lever
    // & deadbolt thumbturn covering `KitDoors`'s plain back face (`d.w0`) with zero z-fighting.
    let w_in0 = d.w0 - 0.024;
    let w_in1 = d.w0 - 0.003;
    let mut wood_buf = MeshBuf { verts: vec![], idx: vec![] };
    push_box_buf(
        &mut wood_buf,
        &BasisBox { basis: bs, s0: d.s0 + 0.004, s1: d.s1 - 0.004, y0, y1, w0: w_in0, w1: w_in1 },
        0x5b351e,
    );
    // Thin mahogany edge caps bridging interior liner to hero stiles when swung open 90 deg
    push_box_buf(
        &mut wood_buf,
        &BasisBox { basis: bs, s0: d.s0, s1: d.s0 + 0.014, y0, y1, w0: w_in0, w1: w_hero + 0.022 },
        0x52301a,
    );
    push_box_buf(
        &mut wood_buf,
        &BasisBox { basis: bs, s0: d.s1 - 0.014, s1: d.s1, y0, y1, w0: w_in0, w1: w_hero + 0.022 },
        0x52301a,
    );
    let p_s0 = d.s0 + 0.12;
    let p_s1 = d.s1 - 0.12;
    let p_sm = (p_s0 + p_s1) * 0.5;
    if p_s1 > p_s0 + 0.24 {
        for (sa, sb) in [(p_s0, p_sm - 0.045), (p_sm + 0.045, p_s1)] {
            push_box_buf(
                &mut wood_buf,
                &BasisBox { basis: bs, s0: sa, s1: sb, y0: y0 + 0.22, y1: y0 + h * 0.43, w0: w_in0 - 0.007, w1: w_in0 },
                0x683d23,
            );
            push_box_buf(
                &mut wood_buf,
                &BasisBox { basis: bs, s0: sa, s1: sb, y0: y0 + h * 0.51, y1: y1 - 0.18, w0: w_in0 - 0.007, w1: w_in0 },
                0x683d23,
            );
        }
    }
    let mut brass_buf = MeshBuf { verts: vec![], idx: vec![] };
    let hy = y0 + 0.94;
    let (ls0, ls1) = if lever_dir > 0.0 {
        (handle_s - 0.018, handle_s + 0.115)
    } else {
        (handle_s - 0.115, handle_s + 0.018)
    };
    push_box_buf(
        &mut brass_buf,
        &BasisBox { basis: bs, s0: handle_s - 0.030, s1: handle_s + 0.030, y0: hy - 0.030, y1: hy + 0.030, w0: w_in0 - 0.014, w1: w_in0 },
        0xcba358,
    );
    push_box_buf(
        &mut brass_buf,
        &BasisBox { basis: bs, s0: ls0, s1: ls1, y0: hy - 0.011, y1: hy + 0.011, w0: w_in0 - 0.054, w1: w_in0 - 0.032 },
        0xd8b164,
    );
    push_box_buf(
        &mut brass_buf,
        &BasisBox { basis: bs, s0: handle_s - 0.011, s1: handle_s + 0.011, y0: hy - 0.011, y1: hy + 0.011, w0: w_in0 - 0.042, w1: w_in0 - 0.010 },
        0xcba358,
    );
    push_box_buf(
        &mut brass_buf,
        &BasisBox { basis: bs, s0: handle_s - 0.025, s1: handle_s + 0.025, y0: hy + 0.10, y1: hy + 0.150, w0: w_in0 - 0.016, w1: w_in0 },
        0xcba358,
    );
    let (lo_w, hi_w) = rotated_bounds(&wood_buf.verts, pivot, &angles);
    if let Some(sp) = commit_dynamic_mesh(scene, sm.furniture_oak, false, wood_buf, lo_w, hi_w, None) {
        spans.push(sp);
        added += 1;
    }
    let (lo_b, hi_b) = rotated_bounds(&brass_buf.verts, pivot, &angles);
    if let Some(sp) = commit_dynamic_mesh(scene, sm.brass, false, brass_buf, lo_b, hi_b, None) {
        spans.push(sp);
        added += 1;
    }

    let (hx, hz) = bs.at(handle_s, w_hero);
    let mut pmin = [f64::INFINITY; 3];
    let mut pmax = [f64::NEG_INFINITY; 3];
    for &(s, w) in &[(d.s0, w_in0 - 0.05), (d.s1, w_hero + 0.08), (d.s0, w_hero + 0.08), (d.s1, w_in0 - 0.05)] {
        let (x, z) = bs.at(s, w);
        pmin[0] = pmin[0].min(x);
        pmax[0] = pmax[0].max(x);
        pmin[2] = pmin[2].min(z);
        pmax[2] = pmax[2].max(z);
    }
    out.front_door = Some(DynamicFrontDoorLiner {
        hinge: entry.hinge,
        handle_world: [hx, hy, hz],
        pick_min: [pmin[0] - 0.08, y0, pmin[2] - 0.08],
        pick_max: [pmax[0] + 0.08, y1, pmax[2] + 0.08],
        spans,
    });
    added
}

/// (`--doelger-blueprint`) Defensive closed vestibule-to-garage side door leaf + casing when
/// `eo-render/src/kit.rs` strips static `vestibule-door*` parts on a furnished building whose
/// fitted interior template lacks an `L0` vestibule-to-garage door in `interactive_doors` (e.g.
/// fallback templates). On `sunset-doelger-master`, `L0_d03` (`tunnel_vestibule` -> `tandem_garage`)
/// is already emitted by `emit_dynamic_interior_doors`, so this helper is a no-op (`0`).
fn emit_vestibule_garage_fallback_door(
    scene: &mut Scene,
    entry: &KitEntry,
    sm: ShellMaterials,
    out: &mut StuccoHouseDynamic,
) -> usize {
    let Some(gate) = &entry.entry_gate else {
        return 0;
    };
    let bs = gate.basis;
    let has_vestibule_door = out.interior_doors.iter().any(|d| {
        d.storey == 0
            && (d.from == "tunnel_vestibule"
                || d.to == "tunnel_vestibule"
                || (d.along_s && {
                    let ds = (d.closed_centre[0] - bs.origin[0]) * bs.u[0]
                        + (d.closed_centre[2] - bs.origin[1]) * bs.u[1];
                    let dw = (d.closed_centre[0] - bs.origin[0]) * bs.n[0]
                        + (d.closed_centre[2] - bs.origin[1]) * bs.n[1];
                    ((ds - gate.s0).abs() < 0.35 || (ds - gate.s1).abs() < 0.35) && dw > -2.8 && dw < -0.15
                }))
    });
    if has_vestibule_door {
        return 0;
    }

    let gate_mid_s = (gate.s0 + gate.s1) * 0.5;
    let garage_mid_s = entry
        .interior
        .garage_opening
        .as_ref()
        .map(|g| (g.s0 + g.s1) * 0.5)
        .or_else(|| {
            entry
                .interior
                .rooms
                .iter()
                .find(|r| r.storey == 0 && r.kind == "garage")
                .map(|r| (r.rect[0] + r.rect[1]) * 0.5)
        });
    let Some(garage_mid_s) = garage_mid_s else {
        return 0;
    };
    let garage_on_right = garage_mid_s > gate_mid_s;

    // Match `stucco_row::add_doelger_stair_porch`'s vestibule cheek-wall cutout exactly:
    // steps begin at `w = -vestibule`, and the cutout spans `w_mid = -vestibule * 0.56 ± 0.42`.
    let raw_vestibule = entry
        .door
        .steps
        .iter()
        .map(|p| -p.w1)
        .fold(f64::INFINITY, f64::min);
    let vestibule = if raw_vestibule.is_finite() && (1.45..=3.0).contains(&raw_vestibule) {
        raw_vestibule
    } else {
        1.85
    };
    let w_mid = -vestibule * 0.56;
    let w_d0 = (w_mid - 0.42).max(-vestibule + 0.16);
    let w_d1 = (w_mid + 0.42).min(-0.32);
    let base = gate.y0 - 0.055;
    let d_y1 = (base + 2.08).min(gate.y1 - 0.20);
    if w_d1 - w_d0 < 0.65 || d_y1 - base < 1.80 {
        return 0;
    }

    let entry_s0 = gate.s0 - 0.03;
    let entry_s1 = gate.s1 + 0.03;
    let (s_leaf0, s_leaf1, s_trim0, s_trim1, s_face, s_deep) = if garage_on_right {
        (entry_s1 + 0.018, entry_s1 + 0.062, entry_s1 - 0.012, entry_s1 + 0.025, entry_s1, entry_s1 + 0.08)
    } else {
        (entry_s0 - 0.062, entry_s0 - 0.018, entry_s0 - 0.025, entry_s0 + 0.012, entry_s0 - 0.08, entry_s0)
    };
    let s_mid = (s_leaf0 + s_leaf1) * 0.5;
    let y0 = base + 0.032;
    let y1 = d_y1 - 0.028;
    let lw0 = w_d0 + 0.028;
    let lw1 = w_d1 - 0.028;
    let h = (y1 - y0).max(1.70);
    let width = (lw1 - lw0).max(0.55);

    let mut added = 0usize;
    // Static white doorway casing & jamb liners matching `stucco_row::add_doelger_stair_porch`.
    let fw = 0.065;
    let mut frame_buf = MeshBuf { verts: vec![], idx: vec![] };
    for (w0, w1, fy0, fy1) in [
        (w_d0 - fw, w_d0, base + 0.025, d_y1 + fw),
        (w_d1, w_d1 + fw, base + 0.025, d_y1 + fw),
        (w_d0 - fw, w_d1 + fw, d_y1, d_y1 + fw),
    ] {
        push_box_buf(&mut frame_buf, &BasisBox { basis: bs, s0: s_trim0, s1: s_trim1, y0: fy0, y1: fy1, w0, w1 }, 0xf6f2ea);
    }
    for (w0, w1, fy0, fy1) in [
        (w_d0, w_d0 + 0.028, base + 0.025, d_y1),
        (w_d1 - 0.028, w_d1, base + 0.025, d_y1),
        (w_d0, w_d1, d_y1 - 0.028, d_y1),
    ] {
        push_box_buf(&mut frame_buf, &BasisBox { basis: bs, s0: s_face, s1: s_deep, y0: fy0, y1: fy1, w0, w1 }, 0xf6f2ea);
    }
    if !frame_buf.idx.is_empty() {
        let base_vertex = scene.vertices.len() as i32;
        let first_index = scene.indices.len() as u32;
        let mut lo = Vec3::splat(f32::INFINITY);
        let mut hi = Vec3::splat(f32::NEG_INFINITY);
        for v in &frame_buf.verts {
            let p = Vec3::from_array(v.pos);
            lo = lo.min(p);
            hi = hi.max(p);
        }
        scene.vertices.extend(frame_buf.verts);
        scene.indices.extend(frame_buf.idx.iter().copied());
        let mut obj = GpuObject::new(
            ObjectKind::Model,
            lo.to_array(),
            hi.to_array(),
            first_index,
            frame_buf.idx.len() as u32,
            base_vertex,
        );
        obj.material = sm.trim;
        scene.objects.push(obj);
        added += 1;
    }

    // Dynamic closed 2-panel painted wood door leaf + brushed-brass levers on both sides,
    // hinged at `lw0` and swinging cleanly INTO the garage.
    let bx = BasisBox { basis: bs, s0: s_leaf0, s1: s_leaf1, y0, y1, w0: lw0, w1: lw1 };
    let mut trim_buf = MeshBuf { verts: vec![], idx: vec![] };
    push_box_buf(&mut trim_buf, &bx, 0xf2ece0);
    let pw0 = lw0 + 0.11;
    let pw1 = lw1 - 0.11;
    if pw1 > pw0 + 0.12 {
        for (sa, sb) in [(s_leaf0 - 0.006, s_leaf0), (s_leaf1, s_leaf1 + 0.006)] {
            push_box_buf(&mut trim_buf, &BasisBox { basis: bs, s0: sa, s1: sb, y0: y0 + 0.18, y1: y0 + h * 0.44, w0: pw0, w1: pw1 }, 0xfaf7f2);
            push_box_buf(&mut trim_buf, &BasisBox { basis: bs, s0: sa, s1: sb, y0: y0 + h * 0.50, y1: y1 - 0.18, w0: pw0, w1: pw1 }, 0xfaf7f2);
        }
    }
    let hw = lw1 - 0.09;
    let hy = y0 + 0.93;
    let mut brass_buf = MeshBuf { verts: vec![], idx: vec![] };
    for (s_rose0, s_rose1, s_lev0, s_lev1) in [
        (s_leaf0 - 0.014, s_leaf0, s_leaf0 - 0.054, s_leaf0 - 0.032),
        (s_leaf1, s_leaf1 + 0.014, s_leaf1 + 0.032, s_leaf1 + 0.054),
    ] {
        push_box_buf(&mut brass_buf, &BasisBox { basis: bs, s0: s_rose0, s1: s_rose1, y0: hy - 0.030, y1: hy + 0.030, w0: hw - 0.030, w1: hw + 0.030 }, 0xcba358);
        push_box_buf(&mut brass_buf, &BasisBox { basis: bs, s0: s_lev0, s1: s_lev1, y0: hy - 0.011, y1: hy + 0.011, w0: hw - 0.105, w1: hw + 0.015 }, 0xd8b164);
        push_box_buf(&mut brass_buf, &BasisBox { basis: bs, s0: s_rose0.min(s_lev0), s1: s_rose1.max(s_lev1), y0: hy - 0.010, y1: hy + 0.010, w0: hw - 0.010, w1: hw + 0.010 }, 0xcba358);
    }

    let (hx, hz) = bs.at(s_mid, lw0);
    let (lx, lz) = bs.at(s_mid, lw1);
    let (cx, cz) = bs.at(s_mid, (lw0 + lw1) * 0.5);
    let (hdlx, hdlz) = bs.at(s_mid, hw);
    let v_closed = glam::DVec3::new(lx - hx, 0.0, lz - hz).normalize_or(glam::DVec3::X);
    let garage_dir = if garage_on_right {
        glam::DVec3::new(bs.u[0], 0.0, bs.u[1]).normalize_or(glam::DVec3::Z)
    } else {
        glam::DVec3::new(-bs.u[0], 0.0, -bs.u[1]).normalize_or(-glam::DVec3::Z)
    };
    let max_rad = 93.0_f64.to_radians();
    let swing_rad = if (glam::DQuat::from_rotation_y(max_rad) * v_closed).dot(garage_dir) >= 0.0 {
        max_rad
    } else {
        -max_rad
    };
    let closed_yaw = v_closed.z.atan2(v_closed.x);
    let pivot = Vec3::new(hx as f32, y0 as f32, hz as f32);
    let sw = swing_rad as f32;
    let angles = [0.0, sw * 0.5, sw];
    let (lo_t, hi_t) = rotated_bounds(&trim_buf.verts, pivot, &angles);
    let (lo_b, hi_b) = rotated_bounds(&brass_buf.verts, pivot, &angles);
    let mut spans = Vec::new();
    if let Some(sp) = commit_dynamic_mesh(scene, sm.trim, false, trim_buf, lo_t, hi_t, None) {
        spans.push(sp);
        added += 1;
    }
    if let Some(sp) = commit_dynamic_mesh(scene, sm.brass, false, brass_buf, lo_b, hi_b, None) {
        spans.push(sp);
        added += 1;
    }
    out.interior_doors.push(DynamicInteriorDoor {
        id: "L0_vestibule_garage_fallback".into(),
        label: "Garage Entry Door".into(),
        storey: 0,
        from: "tunnel_vestibule".into(),
        to: "tandem_garage".into(),
        hinge: [hx, y0, hz],
        closed_centre: [cx, (y0 + y1) * 0.5, cz],
        half: [width * 0.5, h * 0.5, 0.026],
        closed_yaw,
        swing_rad,
        handle_world: [hdlx, hy, hdlz],
        along_s: true,
        width,
        spans,
    });
    added
}

/// (`--doelger-blueprint`) Emit the Cycles-baked 4K PBR scrolled arched wrought-iron tunnel security
/// gate (`doelger_wrought_iron_gate_hero.glb`, hinged at `EntryGate::hinge_xz()`, `"1849"` plaque
/// facing the street, swinging smoothly INWARD into the sheltered vestibule!).
fn emit_dynamic_entry_gate(
    scene: &mut Scene,
    materials: &MaterialTable,
    hero_lib: Option<&Uv0HeroLibrary>,
    entry: &KitEntry,
    sm: ShellMaterials,
    out: &mut StuccoHouseDynamic,
) -> usize {
    let Some(gate) = &entry.entry_gate else {
        return 0;
    };
    let bs = gate.basis;
    let (hx, hz) = gate.hinge_xz();
    let y0 = gate.y0;
    let y1 = gate.y1;
    let width = (gate.s1 - gate.s0).max(0.75);
    let height = (y1 - y0).max(1.80);
    let w_mid = (gate.w0 + gate.w1) * 0.5;
    let near_s0 = (gate.hinge_s - gate.s0).abs() <= (gate.s1 - gate.hinge_s).abs();
    let latch_s = if near_s0 { gate.s1 - 0.08 } else { gate.s0 + 0.08 };
    let (lx, lz) = bs.at(latch_s, w_mid);

    // Algebraically select the inward swing sign so the gate ALWAYS swings cleanly INTO the vestibule
    // (`-bs.n`) rather than out across the public sidewalk!
    let leaf_vec = Vec3::new((lx - hx) as f32, 0.0, (lz - hz) as f32).normalize_or(Vec3::X);
    let inward_dir = Vec3::new(-bs.n[0] as f32, 0.0, -bs.n[1] as f32).normalize_or(-Vec3::Z);
    let swing_sign = if glam::Quat::from_rotation_y(std::f32::consts::FRAC_PI_2)
        .mul_vec3(leaf_vec)
        .dot(inward_dir)
        >= 0.0
    {
        1.0_f64
    } else {
        -1.0_f64
    };
    let swing_rad = swing_sign * 1.48; // ~85 deg clean inward swing into the 1.87 m vestibule

    let pivot = Vec3::new(hx as f32, y0 as f32, hz as f32);
    let angles = [0.0, (swing_rad * 0.5) as f32, swing_rad as f32];
    let mut spans = Vec::new();
    let mut added = 0usize;

    if let Some(lib) = hero_lib
        && lib.get("doelger_wrought_iron_gate_hero").is_some()
    {
        let (linear, origin) = hinge_hero_transform(bs, gate.s0, gate.s1, y0, y1, w_mid, near_s0, 1.65, 2.55);
        let v_first = scene.vertices.len() as u32;
        let obj_first = scene.objects.len();
        let mut stats = Uv0HeroStats::default();
        if lib.append_instance_transform(
            scene,
            materials,
            "doelger_wrought_iron_gate_hero",
            linear,
            origin,
            ObjectKind::Model,
            &mut stats,
        ) {
            let rest = scene.vertices[v_first as usize..].to_vec();
            let (lo, hi) = rotated_bounds(&rest, pivot, &angles);
            for obj in &mut scene.objects[obj_first..] {
                for k in 0..3 {
                    obj.min[k] = obj.min[k].min(lo[k]);
                    obj.max[k] = obj.max[k].max(hi[k]);
                }
            }
            added = scene.objects.len() - obj_first;
            spans.push(DynamicVertSpan { vertex_at: v_first, rest });
        }
    }

    // Fallback forged wrought-iron bar gate when `--no-uv0-maps` disables hero GLBs.
    if spans.is_empty() {
        let mut iron_buf = MeshBuf { verts: vec![], idx: vec![] };
        push_box_buf(&mut iron_buf, &BasisBox { basis: bs, s0: gate.s0, s1: gate.s0 + 0.04, y0, y1, w0: w_mid - 0.02, w1: w_mid + 0.02 }, 0x2c3035);
        push_box_buf(&mut iron_buf, &BasisBox { basis: bs, s0: gate.s1 - 0.04, s1: gate.s1, y0, y1, w0: w_mid - 0.02, w1: w_mid + 0.02 }, 0x2c3035);
        for ry in [y0 + 0.10, y0 + 1.00, y1 - 0.06] {
            push_box_buf(&mut iron_buf, &BasisBox { basis: bs, s0: gate.s0, s1: gate.s1, y0: ry - 0.02, y1: ry + 0.02, w0: w_mid - 0.02, w1: w_mid + 0.02 }, 0x2c3035);
        }
        let n_pickets = 8usize;
        for i in 1..n_pickets {
            let ps = gate.s0 + width * (i as f64 / n_pickets as f64);
            push_box_buf(&mut iron_buf, &BasisBox { basis: bs, s0: ps - 0.01, s1: ps + 0.01, y0: y0 + 0.10, y1: y1 - 0.06, w0: w_mid - 0.01, w1: w_mid + 0.01 }, 0x2c3035);
        }
        let (lo, hi) = rotated_bounds(&iron_buf.verts, pivot, &angles);
        if let Some(sp) = commit_dynamic_mesh(scene, sm.dark_metal, false, iron_buf, lo, hi, None) {
            spans.push(sp);
            added += 1;
        }
    }

    let (cx, cz) = bs.at((gate.s0 + gate.s1) * 0.5, w_mid);
    let closed_yaw = (-bs.u[1]).atan2(bs.u[0]);
    out.entry_gate = Some(DynamicEntryGate {
        hinge: [hx, y0, hz],
        closed_centre: [cx, y0 + height * 0.5, cz],
        half: [width * 0.5, height * 0.5, 0.045],
        closed_yaw,
        swing_rad,
        handle_world: [lx, y0 + 1.02, lz],
        spans,
    });
    added
}

/// House plans and window cuts are process-wide. A concurrent change can
/// give the same building a different layout during a walkthrough.
#[cfg(test)]
pub(crate) fn house_plan_guard() -> impl Drop {
    use eo_kit::{archetypes::stucco_row, elevation, house_plans, pipeline};
    use eo_render::{enterable, kit};
    use eo_street::grounding;
    use std::sync::{Mutex, MutexGuard};

    static LOCK: Mutex<()> = Mutex::new(());
    struct Guard {
        _lock: MutexGuard<'static, ()>,
        restore: Vec<(fn(bool), bool)>,
    }
    impl Drop for Guard {
        fn drop(&mut self) {
            for &(set, value) in &self.restore {
                set(value);
            }
        }
    }
    Guard {
        _lock: LOCK.lock().unwrap_or_else(|e| e.into_inner()),
        // The switch census visits the off forms as well as the on forms.
        // Keep the same entrance, street floor and room layout across tests.
        restore: vec![
            (stucco_row::set_variety, stucco_row::variety()),
            (stucco_row::set_storey_heights, stucco_row::storey_heights()),
            (stucco_row::set_ground_level_storeys, stucco_row::ground_level_storeys()),
            (elevation::set_real_doors, elevation::real_doors()),
            (pipeline::set_row_front_floor, pipeline::row_front_floor()),
            (grounding::set_ground_level, grounding::ground_level()),
            (grounding::set_front_walk_floor, grounding::front_walk_floor()),
            (grounding::set_front_yards, grounding::front_yards()),
            (kit::set_enterable_houses, kit::enterable_houses()),
            (enterable::set_house_plans, enterable::house_plans()),
            (enterable::set_house_interior_detail, enterable::house_interior_detail()),
            (enterable::set_house_cycles_pbr, enterable::house_cycles_pbr()),
            (house_plans::set_doelger_blueprint, house_plans::doelger_blueprint()),
            // Both enterable houses and interior detail change this switch.
            (stucco_row::set_open_bay_windows, stucco_row::open_bay_windows()),
        ],
    }
}

#[cfg(test)]
mod doelger_hero_tests {
    use super::*;

    #[test]
    fn sunset_interior_provenance_loads_all_26_heroes_with_glass_and_metal_tags() {
        let repo_root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let mut table = MaterialTable::new();
        let lib = Uv0HeroLibrary::load_provenance(
            &repo_root,
            SUNSET_HEROES_PROVENANCE_REL,
            SUNSET_HEROES_MATERIAL_PREFIX,
            &mut table,
        );
        assert_eq!(lib.len(), 28, "expected 12 original + 14 Doelger + 2 tactile living hero GLBs");
        let new14 = [
            "doelger_kitchen_u_counters_hero",
            "doelger_gas_range_hood_hero",
            "doelger_fridge_hero",
            "pullman_banquette_nook_hero",
            "split_bath_tub_alcove_hero",
            "split_bath_glass_shower_hero",
            "split_bath_vanity_mirror_hero",
            "split_bath_wc_hero",
            "doelger_speakeasy_door_hero",
            "doelger_wrought_iron_gate_hero",
            "patio_lemon_cafe_hero",
            "tandem_garage_laundry_bench_hero",
            "rear_wet_bar_hero",
            "bedroom_wardrobe_dresser_hero",
            "living_built_in_bookshelf_hero",
            "arched_brass_floor_lamp_hero",
        ];
        for key in new14 {
            let asset = lib.get(key).unwrap_or_else(|| panic!("missing hero asset '{key}'"));
            assert_eq!(asset.mesh.missing_uv_primitives, 0, "{key} has primitives missing TEXCOORD_0");
            assert!(!asset.mesh.positions.is_empty(), "{key} has empty geometry");
            assert!(asset.materials.len() >= 2, "{key} should have multi-material dielectric + metal/glass slots");
        }
        // Verify frameless glass shower binds global F_GLASS | F_BLEND Fresnel reflections!
        let shower = lib.get("split_bath_glass_shower_hero").expect("shower hero");
        let has_glass_flag = shower.materials.iter().any(|&mid| {
            let g = table.gpu[mid as usize];
            (g.flags & (F_GLASS | F_BLEND)) == (F_GLASS | F_BLEND) && g.params[0] <= 0.14
        });
        assert!(has_glass_flag, "split_bath_glass_shower_hero must bind F_GLASS | F_BLEND with clear roughness");
    }

    #[test]
    fn hinge_hero_transform_is_always_right_handed() {
        for (u, n) in [([1.0, 0.0], [0.0, 1.0]), ([0.0, 1.0], [-1.0, 0.0]), ([-1.0, 0.0], [0.0, -1.0])] {
            let bs = eo_kit::frame::Basis { origin: [0.0, 0.0], u, n };
            for near_s0 in [true, false] {
                let (lin, _) = hinge_hero_transform(bs, 0.0, 1.65, 0.0, 2.55, 0.0, near_s0, 1.65, 2.55);
                assert!(lin.determinant() > 0.5, "non-right-handed transform det={}", lin.determinant());
                // Exterior `+Z` face must ALWAYS point outward along `+bs.n`.
                let z_out = lin.z_axis;
                assert!(
                    z_out.dot(Vec3::new(n[0] as f32, 0.0, n[1] as f32)) > 0.99,
                    "exterior +Z axis must face +bs.n (got {z_out:?} for n={n:?})"
                );
            }
        }
    }

    #[test]
    fn entry_gate_speakeasy_and_vestibule_door_work_on_fallback_templates() {
        let bs = eo_kit::frame::Basis { origin: [0.0, 0.0], u: [0.0, -1.0], n: [1.0, 0.0] };
        let gate = eo_kit::doors::EntryGate {
            aperture: "entry-0-gate".into(),
            edge: Some(0),
            basis: bs,
            s0: 6.02,
            s1: 7.58,
            y0: 0.055,
            y1: 2.55,
            w0: -0.18,
            w1: -0.10,
            hinge_s: 7.58,
            hinge_w: -0.14,
        };
        let door = eo_kit::doors::FrontDoor {
            aperture: "entry-0".into(),
            edge: Some(0),
            basis: bs,
            s0: 6.32,
            s1: 7.28,
            y0: 2.86,
            y1: 4.88,
            w0: -5.77,
            w1: -5.73,
            hinge_s: 6.32,
            hinge_w: -5.75,
            recess_s0: 5.99,
            recess_s1: 7.61,
            steps: vec![],
        };
        let mut inner = eo_render::enterable::Interior::default();
        inner.template = Some("sunset-short-lot");
        inner.garage_opening = Some(eo_render::enterable::BasisBox {
            basis: bs,
            s0: 0.90,
            s1: 4.10,
            y0: 0.0,
            y1: 2.25,
            w0: -0.30,
            w1: -0.05,
        });
        let (hx, hz) = bs.at(door.hinge_s, door.hinge_w);
        let (lx, lz) = door.leaf_centre_xz();
        let entry = KitEntry {
            id: "sf-building-test".into(),
            building: 91422,
            ring: vec![[0.0, 0.0], [0.0, -7.6], [-13.0, -7.6], [-13.0, 0.0]],
            door,
            entry_gate: Some(gate),
            floor: 0.0,
            sill: 2.84,
            walk: vec![],
            barrier: vec![],
            leaf_centre: [lx, 3.87, lz],
            leaf_half: [0.48, 1.01, 0.02],
            leaf_yaw: 0.0,
            hinge: [hx, 2.86, hz],
            swing: -1.0,
            mouth: [0.0, -6.8],
            leaf_mid: [lx, lz],
            normal: [1.0, 0.0],
            interior: inner,
        };

        let flag_guard = house_plan_guard();
        eo_kit::archetypes::stucco_row::set_open_bay_windows(true);
        eo_kit::house_plans::set_doelger_blueprint(false);
        assert!(!has_doelger_portal(&entry), "has_doelger_portal must be false under --no-doelger-blueprint");
        eo_kit::house_plans::set_doelger_blueprint(true);
        assert!(!is_doelger_plan(&entry), "sunset-short-lot is a non-doelger fallback template");
        assert!(has_doelger_portal(&entry), "has_doelger_portal must be true whenever EntryGate is present");
        drop(flag_guard);

        let repo_root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let mut materials = MaterialTable::new();
        let lib = Uv0HeroLibrary::load_provenance(
            &repo_root,
            SUNSET_HEROES_PROVENANCE_REL,
            SUNSET_HEROES_MATERIAL_PREFIX,
            &mut materials,
        );
        let sm = ShellMaterials {
            oak: 0,
            furniture_oak: 0,
            upholstery: 0,
            rug: 0,
            plaster: 0,
            trim: 0,
            tile: 0,
            garage_floor: 0,
            garage_wall: 0,
            ceramic: 0,
            foliage: 0,
            concrete: 0,
            brass: 0,
            dark_metal: 0,
            lamp: 0,
            lamp_shade: 0,
            glass: 0,
            led_amber: 0,
            led_green: 0,
            led_undercab: 0,
            flame_outer: 0,
            flame_core: 0,
        };
        let mut scene = Scene {
            vertices: Vec::new(),
            indices: Vec::new(),
            objects: Vec::new(),
            stats: eo_render::scene::SceneStats::default(),
            world_min: [0.0; 3],
            world_max: [0.0; 3],
        };
        let mut dyn_handles = StuccoHouseDynamic::default();

        // 1. Wrought-iron tunnel gate populates even on fallback template!
        let gate_objs = emit_dynamic_entry_gate(&mut scene, &materials, Some(&lib), &entry, sm, &mut dyn_handles);
        assert!(gate_objs >= 2, "expected multi-material wrought-iron gate hero draw objects, got {gate_objs}");
        let eg = dyn_handles.entry_gate.as_ref().expect("StuccoHouseDynamic.entry_gate must be populated");
        assert!(!eg.spans.is_empty());

        // 2. Speakeasy hero front door faces +bs.n (+X) cleanly proud of KitDoors (`d.w1 + 0.030`)
        //    and includes its interior mahogany liner behind `d.w0`.
        let door_objs = emit_dynamic_doelger_front_door(&mut scene, &materials, &lib, &entry, sm, &mut dyn_handles);
        assert!(door_objs >= 3, "expected speakeasy hero + interior liner/brass spans, got {door_objs}");
        let fd = dyn_handles.front_door.as_ref().expect("front_door must be populated");
        let max_w = fd.spans[0].rest.iter().map(|v| v.pos[0] as f64).fold(f64::NEG_INFINITY, f64::max);
        assert!(
            max_w > entry.door.w1 + 0.055,
            "exterior cast-brass speakeasy grille must protrude cleanly past KitDoors detail (max_w={max_w:.3}, d.w1={:.3})",
            entry.door.w1
        );

        // 3. Fallback vestibule-to-garage door fills the cheek cutout when interactive_doors lacks d03,
        //    and is a no-op once a vestibule door already exists.
        let fb_objs = emit_vestibule_garage_fallback_door(&mut scene, &entry, sm, &mut dyn_handles);
        assert!(fb_objs >= 3, "expected frame + closed door + brass handles on fallback template, got {fb_objs}");
        assert_eq!(dyn_handles.interior_doors.len(), 1);
        assert_eq!(dyn_handles.interior_doors[0].from, "tunnel_vestibule");
        let noop_objs = emit_vestibule_garage_fallback_door(&mut scene, &entry, sm, &mut dyn_handles);
        assert_eq!(noop_objs, 0, "must not duplicate vestibule-to-garage door when one already exists");
    }

    #[test]
    fn sunset_hero_uv4k_specs_register_deduplicate_and_resolve_via_uv4k_layer_of() {
        let repo_root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let mut table = MaterialTable::new();
        let lib = Uv0HeroLibrary::load_provenance(
            &repo_root,
            SUNSET_HEROES_PROVENANCE_REL,
            SUNSET_HEROES_MATERIAL_PREFIX,
            &mut table,
        );
        let specs = sunset_hero_uv4k_specs(&repo_root, &lib, &table);
        // All 28 heroes have at least `body` textured; untextured glass slots are excluded.
        assert!(specs.len() >= 28, "expected >= 28 Sunset hero uv4k specs, got {}", specs.len());
        let unique_assets: HashSet<&str> = specs
            .iter()
            .filter_map(|s| s.material_key.strip_prefix(SUNSET_HEROES_MATERIAL_PREFIX)?.split('/').next())
            .collect();
        assert_eq!(unique_assets.len(), 28, "every one of the 28 Sunset hero GLBs must register uv4k specs");

        // Shared metallic atlases (`pulls:brass`, `sink:stainless`, `fixtures:chrome`) on the same GLB
        // must deduplicate onto one shared `content_digest` & `cache_id` while keeping distinct material keys.
        let kitchen_metals: Vec<_> = specs
            .iter()
            .filter(|s| {
                s.material_key.starts_with("sunset-interior/doelger_kitchen_u_counters_hero/")
                    && !s.material_key.ends_with("/body")
            })
            .collect();
        assert_eq!(kitchen_metals.len(), 3, "expected 3 metallic slots on doelger_kitchen_u_counters_hero");
        assert!(
            kitchen_metals.iter().all(|s| s.content_digest == kitchen_metals[0].content_digest),
            "shared metallic slots on one GLB should deduplicate onto one content_digest"
        );
        assert!(
            kitchen_metals.iter().all(|s| s.cache_id == kitchen_metals[0].cache_id),
            "shared metallic slots on one GLB should share one .eocc cache_id"
        );

        // Verify exact matching through `eo_render::cc0::set_uv4k_materials`, `uv4k_layer_of`, and `material_table`.
        let prev = eo_render::cc0::uv4k_materials();
        let keys: Vec<String> = specs.iter().map(|s| s.material_key.clone()).collect();
        eo_render::cc0::set_uv4k_materials(keys.clone());
        let infos = vec![eo_render::cc0::LayerInfo::default(); eo_render::cc0::material_layers()];
        let (mat_table_gpu, _) = eo_render::cc0::material_table(&table, &[], &infos);
        for spec in &specs {
            let layer = eo_render::cc0::uv4k_layer_of(&spec.material_key)
                .unwrap_or_else(|| panic!("uv4k_layer_of missed {}", spec.material_key));
            let mid = table
                .by_name(&spec.material_key)
                .unwrap_or_else(|| panic!("MaterialTable missing {}", spec.material_key)) as usize;
            let row = mat_table_gpu[mid * 4];
            assert_eq!(row[0], layer as f32, "material_table layer mismatch for {}", spec.material_key);
            assert!(row[3] > 0.5, "uv4k flag must be enabled for {}", spec.material_key);
        }
        eo_render::cc0::set_uv4k_materials(prev);

        // Verify full-resolution GLB RGBA decoding succeeds on a representative multi-material hero.
        let sample = kitchen_metals[0];
        let (res, alb, nrm, orm) = crate::cc0_runtime::decode_glb_uv4k_rgba(sample)
            .expect("decode_glb_uv4k_rgba must decode verified Sunset hero GLB");
        assert!(res >= 1024, "expected >= 1024px embedded atlas, got {res}");
        assert_eq!(alb.len(), res * res * 4);
        assert_eq!(nrm.len(), res * res * 4);
        assert_eq!(orm.len(), res * res * 4);
    }

    #[test]
    fn multi_room_house_probes_and_dual_daylight_portals_cover_doelger_hero_rooms() {
        let bs = eo_kit::frame::Basis { origin: [0.0, 0.0], u: [1.0, 0.0], n: [0.0, 1.0] };
        let door = eo_kit::doors::FrontDoor {
            aperture: "entry-0".into(),
            edge: Some(0),
            basis: bs,
            s0: 5.8,
            s1: 6.8,
            y0: 2.86,
            y1: 4.88,
            w0: -3.2,
            w1: -3.16,
            hinge_s: 5.8,
            hinge_w: -3.18,
            recess_s0: 5.6,
            recess_s1: 7.0,
            steps: vec![],
        };
        let mk_room = |id: &str, kind: &str, storey: usize, rect: [f64; 4], floor_y: f64, ceiling_y: f64| PlanRoom {
            id: id.into(),
            kind: kind.into(),
            storey,
            rect,
            floor_y,
            ceiling_y,
            floor_mat: FloorMaterial::OakHardwood,
            wall_rgb: 0xf4eee2,
            ceiling_rgb: 0xfaf7f0,
            trim_rgb: 0xfaf6ec,
            trim_height_m: 0.14,
        };
        let mut inner = eo_render::enterable::Interior::default();
        inner.template = Some("sunset-doelger-master");
        inner.floors = vec![(0.0, vec![]), (2.86, vec![])];
        inner.ceilings = vec![(2.60, 0xfaf7f0, vec![]), (5.56, 0xfaf7f0, vec![])];
        inner.rooms = vec![
            mk_room("tandem_garage", "garage", 0, [0.2, 5.4, -9.0, -0.2], 0.0, 2.60),
            mk_room("garden_family", "living", 0, [0.2, 5.0, -14.2, -9.6], 0.0, 2.60),
            mk_room("living", "living", 1, [0.2, 5.2, -5.2, -0.2], 2.86, 5.56),
            mk_room("dining", "dining", 1, [0.2, 3.6, -8.8, -5.4], 2.86, 5.56),
            mk_room("kitchen", "kitchen", 1, [0.2, 4.2, -11.0, -9.0], 2.86, 5.56),
            mk_room("bath_main", "bath", 1, [4.6, 7.2, -10.8, -8.2], 2.86, 5.56),
            mk_room("bath_wc", "bath", 1, [4.6, 7.2, -8.0, -7.0], 2.86, 5.56),
            mk_room("bed_left", "bedroom", 1, [0.2, 3.6, -14.6, -11.2], 2.86, 5.56),
            mk_room("bed_right", "bedroom", 1, [3.8, 7.2, -14.6, -11.2], 2.86, 5.56),
        ];
        let entry = KitEntry {
            id: "sf-building-test".into(),
            building: 91422,
            ring: vec![[0.0, 0.0], [7.6, 0.0], [7.6, -15.0], [0.0, -15.0]],
            door,
            entry_gate: None,
            floor: 0.0,
            sill: 2.86,
            walk: vec![],
            barrier: vec![],
            leaf_centre: [6.3, 3.87, -3.18],
            leaf_half: [0.5, 1.01, 0.02],
            leaf_yaw: 0.0,
            hinge: [5.8, 2.86, -3.18],
            swing: -1.0,
            mouth: [6.3, 0.0],
            leaf_mid: [6.3, -3.18],
            normal: [0.0, 1.0],
            interior: inner,
        };

        // 1. Multi-room probes cover all 7 major hero rooms without exceeding MAX_HOUSE_PROBES.
        let probes = build_house_probes(&entry);
        assert_eq!(probes.len(), 7, "expected 7 hero room probes (living, bath, kitchen, dining, bedroom, family, garage)");
        assert!(probes.len() <= MAX_HOUSE_PROBES);
        for (room_id, want_box) in [
            ("living", [0.2_f32, 5.2, -5.2, -0.2, 2.86, 5.56]),
            ("bath_main", [4.6, 7.2, -10.8, -8.2, 2.86, 5.56]),
            ("kitchen", [0.2, 4.2, -11.0, -9.0, 2.86, 5.56]),
            ("dining", [0.2, 3.6, -8.8, -5.4, 2.86, 5.56]),
            ("bed_right", [3.8, 7.2, -14.6, -11.2, 2.86, 5.56]),
            ("garden_family", [0.2, 5.0, -14.2, -9.6, 0.0, 2.60]),
            ("tandem_garage", [0.2, 5.4, -9.0, -0.2, 0.0, 2.60]),
        ] {
            let covered = probes.iter().any(|p| {
                p.pos[0] >= want_box[0]
                    && p.pos[0] <= want_box[1]
                    && p.pos[2] >= want_box[2]
                    && p.pos[2] <= want_box[3]
                    && p.pos[1] >= want_box[4]
                    && p.pos[1] <= want_box[5]
            });
            assert!(covered, "expected an InteriorProbe inside hero room '{room_id}'");
        }

        // 2. House volume opens both front and rear daylight portals with low 0.04 ambient floor.
        let vol = build_house_volume(&entry).expect("house InteriorVolume");
        let side_mask = (vol.portal_rect[2] + 0.5) as u32;
        assert_eq!(side_mask & (IV_PORTAL_FRONT | IV_PORTAL_BACK), IV_PORTAL_FRONT | IV_PORTAL_BACK);
        assert!((vol.ambient_floor[3] - 0.04).abs() < 1e-4, "ambient floor should be 0.04, got {}", vol.ambient_floor[3]);
    }

    #[test]
    fn living_room_spawns_curtains_bookshelf_and_arched_brass_lamp_in_ds91422() {
        let repo_root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let bs = eo_kit::frame::Basis { origin: [0.0, 0.0], u: [1.0, 0.0], n: [0.0, 1.0] };
        let door = eo_kit::doors::FrontDoor {
            aperture: "entry-0".into(),
            edge: Some(0),
            basis: bs,
            s0: 5.8,
            s1: 6.8,
            y0: 2.86,
            y1: 4.88,
            w0: -3.2,
            w1: -3.16,
            hinge_s: 5.8,
            hinge_w: -3.18,
            recess_s0: 5.6,
            recess_s1: 7.0,
            steps: vec![],
        };
        let mk_room = |id: &str, kind: &str, storey: usize, rect: [f64; 4], floor_y: f64, ceiling_y: f64| PlanRoom {
            id: id.into(),
            kind: kind.into(),
            storey,
            rect,
            floor_y,
            ceiling_y,
            floor_mat: FloorMaterial::OakHardwood,
            wall_rgb: 0xf4eee2,
            ceiling_rgb: 0xfaf7f0,
            trim_rgb: 0xfaf6ec,
            trim_height_m: 0.14,
        };
        let mut inner = eo_render::enterable::Interior::default();
        inner.template = Some("sunset-doelger-master");
        inner.floors = vec![(0.0, vec![]), (2.86, vec![])];
        inner.ceilings = vec![(2.60, 0xfaf7f0, vec![]), (5.56, 0xfaf7f0, vec![])];
        // Storey 0 rooms precede storey 1 rooms (matching house-plans.json); leave `windows` empty to test barrel-bay curtain fallback!
        inner.rooms = vec![
            mk_room("garden_family", "living", 0, [0.2, 5.0, -14.2, -9.6], 0.0, 2.60),
            mk_room("living", "living", 1, [0.2, 5.2, -5.2, -0.2], 2.86, 5.56),
            mk_room("kitchen", "kitchen", 1, [0.2, 4.2, -11.0, -9.0], 2.86, 5.56),
        ];
        let entry = KitEntry {
            id: "sf-building-test".into(),
            building: 91422,
            ring: vec![[0.0, 0.0], [7.6, 0.0], [7.6, -15.0], [0.0, -15.0]],
            door,
            entry_gate: None,
            floor: 0.0,
            sill: 2.86,
            walk: vec![],
            barrier: vec![],
            leaf_centre: [6.3, 3.87, -3.18],
            leaf_half: [0.5, 1.01, 0.02],
            leaf_yaw: 0.0,
            hinge: [5.8, 2.86, -3.18],
            swing: -1.0,
            mouth: [6.3, 0.0],
            leaf_mid: [6.3, -3.18],
            normal: [0.0, 1.0],
            interior: inner,
        };

        let flag_guard = house_plan_guard();
        eo_kit::archetypes::stucco_row::set_open_bay_windows(true);
        eo_kit::house_plans::set_doelger_blueprint(true);
        let kit = KitLibrary::load().expect("load KitLibrary");
        let mut materials = MaterialTable::new();
        let build_res = StuccoHouseInterior::build_for_entry(&repo_root, &entry, &kit, &mut materials);
        drop(flag_guard);
        let (interior, hero_lib) = build_res.expect("build_for_entry for ds91422");
        assert!(hero_lib.is_some(), "expected Sunset Uv0HeroLibrary to load");

        let living_heroes: HashSet<&str> = interior
            .hero_placements
            .iter()
            .filter(|(_, p)| p.pos[1] >= 2.80)
            .map(|(k, _)| *k)
            .collect();
        for want in [
            "bay_curtains_hero",
            "living_built_in_bookshelf_hero",
            "arched_brass_floor_lamp_hero",
            "sunset_fireplace_hero",
        ] {
            assert!(
                living_heroes.contains(want),
                "expected '{want}' to spawn inside ds91422 living room; got {living_heroes:?}"
            );
        }
        let fp = interior.interactive_meta.fireplace.as_ref().expect("fireplace meta");
        assert!(
            interior.lights[fp.light_index].candela > 100.0,
            "fireplace hearth practical light should be warmly lit by default"
        );
        assert!(
            interior.interactive_meta.undercab_strips.len() >= 4,
            "expected kitchen + wet-bar under-cabinet LED strips, got {}",
            interior.interactive_meta.undercab_strips.len()
        );
    }
}
