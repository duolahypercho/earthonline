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
    F_BLEND, F_GLASS, F_THIN_GLASS, GpuMaterial, MaterialTable, Uv0HeroLibrary, Uv0HeroPlacement, Uv0HeroStats,
};
use eo_render::enterable::{BasisBox, CeilingFixture, FloorMaterial, KitEntry, PlanDoor, PlanFlight, PlanRoom};
use eo_render::interior_volumes::{IV_MICRO_AO, IV_PARALLAX_PROBE, IV_SEAL_SKY, InteriorVolume};
use eo_render::probe_grid::InteriorProbe;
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
    /// Box-parallax local interior reflection probes (living floor + ground garage).
    pub interior_probes: Vec<InteriorProbe>,
    pub colliders: Vec<SolidBox>,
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

        for room in rooms {
            let r = room.rect;
            let span_s = r[1] - r[0];
            let span_w = r[3] - r[2];
            if span_s < 1.3 || span_w < 1.3 || room.kind == "stair" {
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

            match room.kind.as_str() {
                "living" => {
                    let wide_living = span_s >= 4.5 && span_w >= 4.2;

                    // 1. Hand-knotted Moroccan diamond wool rug anchoring the seating & hearth zone.
                    let rug_s = if wide_living {
                        (s_left_in + span_s * 0.60).clamp(s_left_in + 1.65, s_right_in - 1.45)
                    } else {
                        ms + 0.04
                    };
                    let rug_w = (w_front_in - 2.02).clamp(r[2] + 1.55, w_front_in - 1.35);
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
                    //    flush on the solid front-right wall (well clear of the rear-right front entry door!).
                    let ceil_h = (room.ceiling_y - y).max(2.30);
                    let fp_sy = ((ceil_h + 0.01) / 2.49).clamp(0.96, 1.12) as f32;
                    let fp_w = (w_front_in - 2.02).max(r[2] + 1.75);
                    let mut fp_on_right = false;
                    for (is_right, fs, fw, ds, dw, rect) in [
                        (
                            true,
                            s_right_in - 0.22,
                            fp_w,
                            -1.0,
                            0.0,
                            [s_right_in - 0.58, s_right_in, fp_w - 0.84, fp_w + 0.84],
                        ),
                        (
                            false,
                            s_left_in + 0.28,
                            fp_w,
                            1.0,
                            0.0,
                            [s_left_in + 0.06, s_left_in + 0.64, fp_w - 0.84, fp_w + 0.84],
                        ),
                    ] {
                        if rect_clear(rect, r, room.storey, doors, flights, &occupied, 0.0, 0.45)
                            && stage.add_hero("sunset_fireplace_hero", fs, y, fw, ds, dw, Vec3::new(1.0, fp_sy, 1.0), [1.66, 2.49, 0.56], true, &mut occupied)
                        {
                            fp_on_right = is_right;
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
                    for (bx, bw, ds, dw, hs, hw, add_art) in cred_candidates {
                        let rect = [bx - hs, bx + hs, bw - hw, bw + hw];
                        if rect_clear(rect, r, room.storey, doors, flights, &occupied, 0.0, 0.58) {
                            if stage.add_hero("fluted_credenza_hero", bx, y, bw, ds, dw, Vec3::ONE, [1.54, 1.44, 0.46], true, &mut occupied) {
                                // Place motivated warm 2600K local pool right inside the credenza's linen lamp shade!
                                let lamp_s = bx + ds * 0.06;
                                let lamp_w = bw + if ds > 0.0 { -0.48 } else { 0.48 };
                                let lp = to_world(lamp_s, y + 1.32, lamp_w);
                                extra_lights.push(interior_practical(
                                    lp.to_array(),
                                    [0.0, -1.0, 0.0],
                                    [1.0, 0.74, 0.40],
                                    280.0,
                                    4.8,
                                    0.12,
                                    INTERIOR_TUBE_Y_KIND,
                                    false,
                                ));
                                if add_art {
                                    let art_y = y + 1.62;
                                    let (ax, aw) = (bx - ds * 0.20, bw - dw * 0.20);
                                    stage.add_piece("framed-coastal-print", ax, art_y, aw, -dw, ds, Vec3::splat(0.95), false, &mut occupied);
                                }
                                break;
                            } else {
                                stage.add_piece("oak-sideboard", bx, y, bw, ds, dw, Vec3::new(0.92, 1.0, 0.92), true, &mut occupied);
                                let lamp_w = bw + 0.34 * if ds != 0.0 { 1.0 } else { 0.0 };
                                stage.add_piece("bedside-lamp", bx, y + 0.92, lamp_w, ds, dw, Vec3::splat(1.02), false, &mut occupied);
                                let lp = to_world(bx + ds * 0.04, y + 1.24, lamp_w);
                                extra_lights.push(interior_practical(
                                    lp.to_array(),
                                    [0.0, -1.0, 0.0],
                                    [1.0, 0.74, 0.40],
                                    260.0,
                                    4.4,
                                    0.10,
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
                    //    beside the fluted credenza (rising cleanly above the standing avatar, matching 1575 43rd Ave!).
                    for (px, pw) in [
                        (s_left_in + 0.50, w_front_in - 0.58),
                        (s_right_in - 0.52, w_front_in - 0.58),
                        (s_left_in + 0.52, r[2] + 0.68),
                    ] {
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
                            break;
                        }
                    }

                    // 8. Full-height pleated flax linen bay window drapery panels on slim brushed-brass rod
                    //    framing the ENTIRE front bay window expanse (outer panels clear of all glass!).
                    let front_wins: Vec<_> = entry
                        .interior
                        .windows
                        .iter()
                        .filter(|w| {
                            let ws = w.s1 - w.s0;
                            ws > 0.5 && w.y0 >= room.floor_y && w.y1 <= room.ceiling_y + 0.35 && (w.w0 + w.w1) * 0.5 >= r[3] - 0.85 && w.s1 > r[0] + 0.15 && w.s0 < r[1] - 0.15
                        })
                        .collect();
                    if stage.has_hero("bay_curtains_hero") && !front_wins.is_empty() {
                        let mut u_s0 = f64::INFINITY;
                        let mut u_s1 = f64::NEG_INFINITY;
                        let mut max_y1 = room.floor_y + 2.25;
                        for win in &front_wins {
                            u_s0 = u_s0.min(win.s0.max(s_left_in + 0.06));
                            u_s1 = u_s1.max(win.s1.min(s_right_in - 0.06));
                            max_y1 = max_y1.max(win.y1);
                        }
                        let pad = if wide_living { 0.84 } else { 0.44 };
                        let span_want = ((u_s1 - u_s0) + pad).min((s_right_in - s_left_in) - 0.08).max(1.80);
                        let rod_s = ((u_s0 + u_s1) * 0.5).clamp(s_left_in + span_want * 0.5 + 0.04, s_right_in - span_want * 0.5 - 0.04);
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
                                [1.0, 0.80, 0.50],
                                360.0,
                                5.6,
                                0.12,
                                INTERIOR_TUBE_Y_KIND,
                                false,
                            ));
                        }
                        // Place 4 dining chairs at true 1.0 Y-scale cleanly tucked along both long sides!
                        let no_table: &[[f64; 4]] = &[];
                        let side_off = (if dw != 0.0 { fw } else { fs }) * 0.5 + 0.16;
                        let along_off = (if dw != 0.0 { fs } else { fw }) * 0.27;
                        for side in [-1.0_f64, 1.0_f64] {
                            for slot in [-1.0_f64, 1.0_f64] {
                                let (cs, cw, cds, cdw) = if dw != 0.0 {
                                    (dt_s + slot * along_off, dt_w + side * side_off, 0.0, -side)
                                } else {
                                    (dt_s + side * side_off, dt_w + slot * along_off, -side, 0.0)
                                };
                                let crect = [cs - 0.24, cs + 0.24, cw - 0.24, cw + 0.24];
                                if rect_clear(crect, r, room.storey, doors, flights, no_table, 0.06, 0.54)
                                    && !stage.add_hero("sculpted_dining_chair_hero", cs, y, cw, cds, cdw, Vec3::ONE, [0.51, 0.81, 0.49], false, &mut occupied)
                                {
                                    stage.add_piece("dining-chair", cs, y, cw, cds, cdw, Vec3::new(0.94, 1.0, 0.94), false, &mut occupied);
                                }
                            }
                        }
                    }
                    // Fluted oak buffet credenza + warm linen table lamp ONLY along a side wall
                    // far from the rear-left dining camera corner (never photobombing foreground!).
                    for (bx, bw, ds, dw, hs, hw) in [
                        (s_right_in - 0.24, mw, -1.0, 0.0, 0.24, 0.76),
                        (s_right_in - 0.24, r[3] - 0.86, -1.0, 0.0, 0.24, 0.76),
                    ] {
                        let rect = [bx - hs, bx + hs, bw - hw, bw + hw];
                        if rect_clear(rect, r, room.storey, doors, flights, &occupied, 0.0, 0.44)
                            && stage.add_hero("fluted_credenza_hero", bx, y, bw, ds, dw, Vec3::ONE, [1.54, 1.44, 0.46], true, &mut occupied)
                        {
                            let lamp_s = bx + ds * 0.06 + if dw != 0.0 { 0.48 * dw } else { 0.0 };
                            let lamp_w = bw + dw * 0.06 + if ds != 0.0 { -0.48 * ds } else { 0.0 };
                            let lp = to_world(lamp_s, y + 1.32, lamp_w);
                            extra_lights.push(interior_practical(
                                lp.to_array(),
                                [0.0, -1.0, 0.0],
                                [1.0, 0.74, 0.40],
                                260.0,
                                4.6,
                                0.12,
                                INTERIOR_TUBE_Y_KIND,
                                false,
                            ));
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
                            let parked_s = door_s.clamp(r[0] + car_w * 0.5 + 0.42, r[1] - car_w * 0.5 - 0.42);
                            let car_w_pos = (w_front_in - car_l * 0.5 - 0.52).max(r[2] + car_l * 0.5 + 1.00);
                            stage.add_piece("garage-coupe", parked_s, y, car_w_pos, 1.0, 0.0, car_scale, true, &mut occupied);
                        }
                    }
                    // Ceiling-mounted LiftMaster-style garage door opener motor & central galvanized T-rail!
                    if stage.has_hero("garage_opener_hero") {
                        let op_w = (w_front_in - 2.66).max(r[2] + 0.55);
                        stage.add_hero("garage_opener_hero", door_s, room.ceiling_y - 0.005, op_w, 0.0, 1.0, Vec3::ONE, [0.38, 0.35, 2.93], false, &mut occupied);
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

        // Restrained overhead residential fill + motivated warm practical lights (lamp & dining pendant),
        // letting real golden California sunlight through the transparent windows lead the contrast ratio!
        let mut lights = extra_lights;
        for fx in &entry.interior.fixtures {
            let (colour, candela, range, half_len) = match fx.kind {
                1 => ([1.0, 0.92, 0.78], 270.0, 6.2, 0.16), // Kitchen / Bath 3400K
                2 => ([0.98, 0.96, 0.92], 340.0, 8.2, 0.36), // Garage / Utility warm daylight 3600K
                3 => ([1.0, 0.80, 0.50], 240.0, 5.2, 0.14), // Porch soffit lantern 2700K
                _ => ([1.0, 0.86, 0.64], 250.0, 7.6, 0.22), // Living / Dining / Bedroom / Hall 2900K warm fill
            };
            lights.push(interior_practical(
                [fx.pos[0] as f32, (fx.pos[1] - 0.22) as f32, fx.pos[2] as f32],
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
                colliders,
            },
            hero_lib,
        ))
    }

    /// Append the 4K CC0 PBR architectural interior shell, transparent window glazing, Cycles-baked
    /// `F_UV0_MAPS` interior heroes, and placed Blender furniture meshes into `scene`.
    pub fn append(&self, scene: &mut Scene, materials: &MaterialTable, hero_lib: Option<&Uv0HeroLibrary>) -> usize {
        let mut objects_added = self.append_architecture(scene);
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
        objects_added
    }

    /// Emit the 4K CC0 PBR interior architectural surfaces (narrow-strip satin oiled-oak floorboards,
    /// warm ceramic/quarry tiles, worn troweled garage concrete, hand-troweled plaster walls & ceilings,
    /// baseboards, crown moulding, doorway & window casings + protruding sills, crystal-clear thin
    /// architectural window glass, crafted oak/white stairs + continuous sloped oak handrail, brushed
    /// brass hardware, and warm flush-mount ceiling luminaires).
    fn append_architecture(&self, scene: &mut Scene) -> usize {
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
            if room.kind == "landing" {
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

        // 9. Warm glowing flush-mount architectural ceiling luminaires.
        for fx in &inner.fixtures {
            emit_model_fixture(*fx, sm.brass, sm.lamp, &mut by_mat);
        }

        // 10. Raised sectional white garage door tucked horizontally on overhead steel tracks beneath garage ceiling.
        if let Some(go) = &inner.garage_opening {
            let ceil_y = inner
                .rooms
                .iter()
                .find(|r| r.kind == "garage")
                .map_or(go.y1 + 0.30, |r| r.ceiling_y);
            let track_y = (ceil_y - 0.14).max(go.y1 + 0.04);
            let w_front = go.w0 - 0.15;
            let w_back = w_front - 2.10;
            // 4 horizontal sectional panels tucked overhead + left/right steel ceiling track rails.
            for p in 0..4 {
                let pa = w_front - p as f64 * 0.52;
                let pb = pa - 0.49;
                push_box(
                    sm.trim,
                    &BasisBox { basis: bs, s0: go.s0 + 0.04, s1: go.s1 - 0.04, y0: track_y, y1: track_y + 0.042, w0: pb, w1: pa },
                    0xeae5db,
                    &mut by_mat,
                );
            }
            for sx in [go.s0 + 0.01, go.s1 - 0.04] {
                push_box(
                    sm.dark_metal,
                    &BasisBox { basis: bs, s0: sx, s1: sx + 0.03, y0: track_y - 0.02, y1: track_y + 0.06, w0: w_back - 0.10, w1: w_front + 0.10 },
                    0x505458,
                    &mut by_mat,
                );
            }
        }

        // Commit each opaque material bucket into `scene` as clean `ObjectKind::Model` draw objects.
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

        objects_added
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
    let (ox, oz) = bs.at(s0, w0);
    let y0 = entry.interior.floors.first().map_or(entry.floor, |f| f.0).min(entry.floor) - 0.1;
    let y1 = entry.interior.ceilings.last().map_or(entry.sill + 3.0, |c| c.0) + 0.1;
    // Seal out cold outdoor sky leakage through the solid roof/ceilings (`IV_SEAL_SKY`) while
    // keeping `IV_SEAL_SUN` OFF so golden morning California sunlight pours straight through the
    // transparent front bay windows! `IV_PARALLAX_PROBE` routes floor & coupe reflections to our
    // living-room & garage local cubemap probes.
    InteriorVolume::from_basis(
        [ox, oz],
        [bs.u[0], bs.u[1]],
        [bs.n[0], bs.n[1]],
        [s1 - s0, w1 - w0],
        y0,
        y1,
        IV_SEAL_SKY | IV_MICRO_AO | IV_PARALLAX_PROBE,
    )
    .map(|v| v.with_ambient_floor([1.0, 0.90, 0.72], 0.16))
}

/// Build box-parallax-corrected local reflection cubemap probes inside the living room and garage
/// so varnished honey-oak floorboards, fireplace brass/mirror, and ocean-teal garage coupe paint
/// reflect the real warm interior rooms instead of leaking outdoor sky!
fn build_house_probes(entry: &KitEntry) -> Vec<InteriorProbe> {
    let bs = entry.door.basis;
    let mut out = Vec::new();
    for want in ["living", "garage"] {
        let Some(r) = entry.interior.rooms.iter().find(|r| r.kind == want) else { continue };
        let corners = [
            bs.at(r.rect[0], r.rect[2]),
            bs.at(r.rect[1], r.rect[2]),
            bs.at(r.rect[1], r.rect[3]),
            bs.at(r.rect[0], r.rect[3]),
        ];
        let (mut min_x, mut max_x) = (f64::INFINITY, f64::NEG_INFINITY);
        let (mut min_z, mut max_z) = (f64::INFINITY, f64::NEG_INFINITY);
        for (x, z) in corners {
            min_x = min_x.min(x);
            max_x = max_x.max(x);
            min_z = min_z.min(z);
            max_z = max_z.max(z);
        }
        let (cx, cz) = bs.at((r.rect[0] + r.rect[1]) * 0.5, (r.rect[2] + r.rect[3]) * 0.5);
        let cy = (r.floor_y + 1.45).min(r.ceiling_y - 0.35);
        out.push(InteriorProbe {
            pos: [cx as f32, cy as f32, cz as f32],
            box_min: [min_x as f32, r.floor_y as f32, min_z as f32],
            box_max: [max_x as f32, r.ceiling_y as f32, max_z as f32],
            radius_m: 12.0,
        });
    }
    out
}
