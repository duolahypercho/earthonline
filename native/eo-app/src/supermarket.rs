//! (`--supermarket`; off by default, in no tier, not in the play look) The walkable
//! supermarket "Bay Market" at 182 2nd Street (SF building 79377222, 2nd and Howard):
//! its site, scene, sliding doors, collision and smart-object anchors.
//!
//! Modelled on `house.rs` and `house/door.rs`: the authored 24 m x 24 m ground floor
//! is laid on the building's four-vertex footprint ring (`eo_data::groundscale`).
//! The GLBs, the UV0 maps and the manifest are `public/assets/buildings/supermarket/`
//! (`bay-market.provenance.json`), built by `scripts/blender-buildings/supermarket/`
//! and `scripts/assets/build-supermarket-v1.py`, every file hash-verified at load.

use anyhow::{Context, Result, ensure};
use eo_assets::glb::AlphaMode;
use eo_assets::kit::{BakedMaps, HIGH_RES};
use eo_assets::{AssetRef, CookedModel, KitLibrary};
use eo_player::world::{CollisionWorld, DeckPart, MovableBox};
use eo_render::authored::{F_BLEND, F_GLASS, F_UV0_MAPS, GpuMaterial, MaterialTable};
use eo_render::scene::{BLEND_BIT, GpuObject, ObjectKind, Scene, Vertex};
use glam::{DVec2, DVec3, Mat3, Vec3};
use serde::Deserialize;
use std::collections::{HashMap, HashSet};
use std::path::Path;

/// Recorded OpenStreetMap / sf-city building ID for 182 2nd Street (corner of
/// 2nd Street & Howard Street).
pub const ID: &str = "79377222";

const SUPERMARKET_DIR: &str = "public/assets/buildings/supermarket";
const PROVENANCE_FILE: &str = "bay-market.provenance.json";

/// True when `id` names the flagship walkable Bay Market supermarket building.
pub fn owns(id: &str) -> bool {
    id.trim_start_matches("sf-building-") == ID
}

type Point = [f64; 3];

const FACES: [[usize; 4]; 6] = [
    [0, 3, 2, 1],
    [4, 5, 6, 7],
    [0, 1, 5, 4],
    [3, 7, 6, 2],
    [0, 4, 7, 3],
    [1, 2, 6, 5],
];

fn corners([x, y, z]: Point, [u, v, w]: Point) -> [Point; 8] {
    [
        [x, y, z],
        [u, y, z],
        [u, v, z],
        [x, v, z],
        [x, y, w],
        [u, y, w],
        [u, v, w],
        [x, v, w],
    ]
}

// ------------------------------------------------------------------ manifest

#[derive(Clone, Debug, Deserialize)]
struct DoorAssetManifest {
    #[serde(flatten)]
    asset: AssetRef,
    bounds: [Point; 2],
}

#[derive(Clone, Debug, Deserialize)]
struct DoorsManifest {
    left: DoorAssetManifest,
    right: DoorAssetManifest,
    slide_distance_m: f64,
    trigger_center_local: Point,
    trigger_radius_m: f64,
}

#[derive(Clone, Debug, Deserialize)]
struct LightManifest {
    pos: [f32; 3],
    color: [f32; 3],
    intensity: f32,
    radius_m: f32,
    kind: String,
}

#[derive(Clone, Debug, Deserialize)]
struct EntranceManifest {
    local: Point,
    approach_outside_local: Point,
    vestibule_inside_local: Point,
    opening_width_m: f64,
    trigger_radius_m: f64,
}

#[derive(Clone, Debug, Deserialize)]
struct SlotManifest {
    id: String,
    #[serde(default)]
    zone: String,
    local: Point,
    facing: [f64; 2],
}

#[derive(Clone, Debug, Deserialize)]
struct CheckoutLaneManifest {
    lane: usize,
    cashier_local: Point,
    shopper_local: Point,
    queue_locals: Vec<Point>,
}

#[derive(Clone, Debug, Deserialize)]
struct SmartObjectsManifest {
    entrance: EntranceManifest,
    cart_dispensers: Vec<SlotManifest>,
    shelf_browse_slots: Vec<SlotManifest>,
    checkout_lanes: Vec<CheckoutLaneManifest>,
}

fn default_scale() -> [f64; 3] {
    [1.0, 1.0, 1.0]
}

fn default_one() -> f32 {
    1.0
}

/// UV0-mapped 512x512 RGBA8 PBR texture set bound to one named glTF material.
#[derive(Clone, Debug, Deserialize)]
struct PartTextureSpec {
    material: String,
    albedo: AssetRef,
    normal: AssetRef,
    orm: AssetRef,
    #[serde(default = "default_one")]
    normal_strength: f32,
}

/// One placed instance of a modular Blender supermarket GLB inside Bay Market's
/// local `[0..24, 0..building_h, 0..24]` metre coordinate frame.
#[derive(Clone, Debug, Deserialize, PartialEq)]
struct PartPlacement {
    pos: Point,
    /// Counter-clockwise rotation around local `+Y` in degrees (matches Blender `+Z`
    /// rotation after `export_yup=True`: `rx = sx*cos + sz*sin`, `rz = -sx*sin + sz*cos`).
    #[serde(default)]
    yaw_deg: f64,
    #[serde(default = "default_scale")]
    scale: [f64; 3],
}

/// One reusable modular Blender part GLB and all of its instances in Bay Market.
#[derive(Clone, Debug, Deserialize)]
struct ModularPartManifest {
    #[serde(flatten)]
    asset: AssetRef,
    name: String,
    #[serde(default)]
    placements: Vec<PartPlacement>,
    #[serde(default)]
    textures: Vec<PartTextureSpec>,
}

#[derive(Clone, Debug, Deserialize)]
struct Manifest {
    #[serde(flatten)]
    asset: AssetRef,
    building_id: String,
    name: String,
    footprint_m: [f64; 2],
    ceiling_height_m: f64,
    building_height_m: f64,
    doors: DoorsManifest,
    boxes: Vec<[Point; 2]>,
    practical_lights: Vec<LightManifest>,
    smart_objects: SmartObjectsManifest,
    #[serde(default)]
    parts: Vec<ModularPartManifest>,
    #[serde(default)]
    textures: Vec<PartTextureSpec>,
}

// ------------------------------------------------------------------ public descriptors

/// Interior practical light source in world coordinates (ceiling linear LEDs,
/// deli showcase warm accent, back-wall refrigerated cooler backlight).
#[derive(Clone, Debug)]
pub struct PracticalLight {
    pub position: Vec3,
    pub color: [f32; 3],
    pub intensity: f32,
    pub radius_m: f32,
    pub kind: String,
}

/// One Smart-Object interaction anchor inside the walkable supermarket.
#[derive(Clone, Debug)]
pub struct SmartSlot {
    pub id: String,
    pub zone: String,
    pub pos: DVec3,
    pub facing: DVec2,
}

/// One checkout lane: cashier stand, shopper pay point, and ordered FIFO queue.
#[derive(Clone, Debug)]
pub struct CheckoutLaneLayout {
    pub lane: usize,
    pub cashier: DVec3,
    pub cashier_facing: DVec2,
    pub shopper: DVec3,
    pub shopper_facing: DVec2,
    pub queue: Vec<DVec3>,
}

/// World-space walkable venue layout exported to `eo-sim::venues` and app wiring.
#[derive(Clone, Debug)]
pub struct VenueLayout {
    pub building_id: String,
    pub name: String,
    /// Footprint corners in world XZ (`ring[0..4]`).
    pub footprint_xz: [[f64; 2]; 4],
    pub floor_y: f64,
    pub ceiling_y: f64,
    /// Center of the automatic sliding doors on the Howard Street facade.
    pub entrance: DVec3,
    /// Outward street-facing unit normal at the entrance.
    pub entrance_normal: DVec2,
    /// Sidewalk approach point outside the sliding doors.
    pub approach_outside: DVec3,
    /// Vestibule arrival point just inside the sliding doors.
    pub vestibule_inside: DVec3,
    pub opening_width_m: f64,
    pub door_trigger_radius_m: f64,
    pub cart_dispensers: Vec<SmartSlot>,
    pub shelf_slots: Vec<SmartSlot>,
    pub checkout_lanes: Vec<CheckoutLaneLayout>,
    /// Solid interior obstacle AABBs in local `[0..W, 0..H, 0..D]` coordinates.
    pub local_obstacles: Vec<[Point; 2]>,
    /// Basis mapping local `(x, y, z)` into world space.
    pub origin: DVec2,
    pub across: DVec2,
    pub back: DVec2,
}

impl VenueLayout {
    /// Convert a local supermarket point `(x, y, z)` in metres to world coordinates.
    pub fn local_to_world(&self, x: f64, y: f64, z: f64) -> DVec3 {
        let p = self.origin + self.across * x + self.back * z;
        DVec3::new(p.x, self.floor_y + y, p.y)
    }

    /// Convert a world point `(x, y, z)` into supermarket local coordinates.
    pub fn world_to_local(&self, world: DVec3) -> DVec3 {
        let p = DVec2::new(world.x, world.z) - self.origin;
        let det = self.across.perp_dot(self.back);
        let x = p.perp_dot(self.back) / det;
        let z = self.across.perp_dot(p) / det;
        DVec3::new(x, world.y - self.floor_y, z)
    }
}

// ------------------------------------------------------------------ UV0 PBR helpers

type TextureTripletKey = ([String; 3], [String; 3]);

fn pack_uv0_f16(uv: [f32; 2]) -> u32 {
    let u = u32::from(eo_farshore::half::f16::from_f32(uv[0]).to_bits());
    let v = u32::from(eo_farshore::half::f16::from_f32(uv[1]).to_bits());
    u | (v << 16)
}

fn read_rgba512_png(root: &Path, asset: &AssetRef) -> Result<Vec<u8>> {
    let bytes = eo_assets::glb::read_verified(&asset.path(root), asset)?;
    let mut reader = png::Decoder::new(std::io::Cursor::new(bytes))
        .read_info()
        .with_context(|| format!("decoding PNG header for {}", asset.url))?;
    let info = reader.info();
    ensure!(
        info.width as usize == HIGH_RES
            && info.height as usize == HIGH_RES
            && info.color_type == png::ColorType::Rgba
            && info.bit_depth == png::BitDepth::Eight,
        "supermarket texture {} must be {}x{} RGBA8 (got {}x{} {:?} {:?})",
        asset.url,
        HIGH_RES,
        HIGH_RES,
        info.width,
        info.height,
        info.color_type,
        info.bit_depth
    );
    let mut pixels = vec![0u8; HIGH_RES * HIGH_RES * 4];
    reader
        .next_frame(&mut pixels)
        .with_context(|| format!("decoding PNG pixels for {}", asset.url))?;
    Ok(pixels)
}

fn validate_uv0_for_part(
    part_name: &str,
    model: &CookedModel,
    uv: &[[f32; 2]],
    resolved: &[u32],
    table: &MaterialTable,
) -> Result<()> {
    ensure!(
        uv.len() == model.positions.len(),
        "supermarket part '{part_name}' UV0 count {} != vertex count {}",
        uv.len(),
        model.positions.len()
    );
    for part in &model.parts {
        let mat_idx = resolved[part.material as usize] as usize;
        if table.gpu[mat_idx].flags & F_UV0_MAPS == 0 {
            continue;
        }
        let start = part.first_index as usize;
        let end = start + part.index_count as usize;
        for &vi in &model.indices[start..end] {
            let [u, v] = uv[vi as usize];
            ensure!(
                u.is_finite() && v.is_finite() && u.abs() < 65504.0 && v.abs() < 65504.0,
                "supermarket part '{part_name}' vertex {vi} has out-of-f16-range UV0 [{u}, {v}]"
            );
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn resolve_model_materials(
    part_name: &str,
    model: &CookedModel,
    tex_specs: &[PartTextureSpec],
    root: &Path,
    kit: &KitLibrary,
    table: &mut MaterialTable,
    texture_maps: &mut Vec<BakedMaps>,
    texture_cache: &mut HashMap<TextureTripletKey, usize>,
) -> Result<Vec<u32>> {
    table.register_gltf_uvs(model)?;
    let mut spec_by_mat: HashMap<&str, &PartTextureSpec> = HashMap::with_capacity(tex_specs.len());
    let model_mat_names: HashSet<&str> = model.materials.iter().map(|m| m.name.as_str()).collect();
    for spec in tex_specs {
        ensure!(
            spec.normal_strength.is_finite() && spec.normal_strength >= 0.0,
            "supermarket part '{part_name}' texture for '{}' has invalid normal_strength {}",
            spec.material,
            spec.normal_strength
        );
        ensure!(
            spec_by_mat.insert(spec.material.as_str(), spec).is_none(),
            "supermarket part '{part_name}' has duplicate texture spec for material '{}'",
            spec.material
        );
        ensure!(
            model_mat_names.contains(spec.material.as_str()),
            "supermarket part '{part_name}' texture spec references unknown material '{}' (GLB has: {:?})",
            spec.material,
            model.materials.iter().map(|m| m.name.as_str()).collect::<Vec<_>>()
        );
    }

    let mut resolved = Vec::with_capacity(model.materials.len());
    for mat in &model.materials {
        if let Some(spec) = spec_by_mat.get(mat.name.as_str()) {
            let cache_key: TextureTripletKey = (
                [
                    spec.albedo.url.clone(),
                    spec.normal.url.clone(),
                    spec.orm.url.clone(),
                ],
                [
                    spec.albedo.sha256.to_ascii_lowercase(),
                    spec.normal.sha256.to_ascii_lowercase(),
                    spec.orm.sha256.to_ascii_lowercase(),
                ],
            );
            let relative_idx = if let Some(&idx) = texture_cache.get(&cache_key) {
                idx
            } else {
                let albedo = read_rgba512_png(root, &spec.albedo).with_context(|| {
                    format!("loading albedo for supermarket '{part_name}/{}'", mat.name)
                })?;
                let normal = read_rgba512_png(root, &spec.normal).with_context(|| {
                    format!("loading normal for supermarket '{part_name}/{}'", mat.name)
                })?;
                let orm = read_rgba512_png(root, &spec.orm).with_context(|| {
                    format!("loading ORM for supermarket '{part_name}/{}'", mat.name)
                })?;
                let idx = texture_maps.len();
                texture_maps.push(BakedMaps {
                    res: HIGH_RES,
                    metres_per_tile: 1.0,
                    albedo,
                    normal,
                    orm,
                });
                texture_cache.insert(cache_key, idx);
                idx
            };
            let blend = mat.alpha_mode == AlphaMode::Blend;
            let mut flags = F_UV0_MAPS;
            if blend {
                flags |= F_BLEND | F_GLASS;
            }
            let s = mat.emissive_strength;
            let gpu = GpuMaterial {
                base: [
                    mat.base_color[0],
                    mat.base_color[1],
                    mat.base_color[2],
                    if blend { mat.base_color[3] } else { 1.0 },
                ],
                emissive: [
                    mat.emissive[0] * s,
                    mat.emissive[1] * s,
                    mat.emissive[2] * s,
                    0.0,
                ],
                params: [mat.roughness, mat.metallic, spec.normal_strength, 1.0],
                layer: relative_idx as i32,
                flags,
                rough_flatten: 0.0,
                thin_absorption: 0.0,
            };
            let key = format!("bay-market-uv/{part_name}/{}", mat.name);
            resolved.push(table.gltf(&key, gpu, mat));
        } else if kit.kit_name(&mat.name).is_none() && mat.alpha_mode == AlphaMode::Blend {
            // Non-kit transparent PET plastic or glass (bottles, jars, cooler/deli glass):
            // mark F_BLEND | F_GLASS so look_light applies Fresnel rim reflection and glass IBL.
            let s = mat.emissive_strength;
            let gpu = GpuMaterial {
                base: mat.base_color,
                emissive: [
                    mat.emissive[0] * s,
                    mat.emissive[1] * s,
                    mat.emissive[2] * s,
                    0.0,
                ],
                params: [mat.roughness, mat.metallic, 0.0, 0.0],
                layer: -1,
                flags: F_BLEND | F_GLASS,
                rough_flatten: 0.0,
                thin_absorption: 0.0,
            };
            let key = format!(
                "bay-market-glass/{part_name}/{}|{:?}|{}|{}|{:?}|{}",
                mat.name,
                mat.base_color,
                mat.metallic,
                mat.roughness,
                mat.emissive,
                mat.emissive_strength
            );
            resolved.push(table.gltf(&key, gpu, mat));
        } else {
            resolved.push(table.resolve(kit, mat));
        }
    }
    Ok(resolved)
}

// ------------------------------------------------------------------ Supermarket

/// One verified, cooked modular Blender supermarket asset ready to be instanced
/// across all of its manifest [`PartPlacement`]s.
struct LoadedModularPart {
    #[allow(dead_code)]
    name: String,
    model: CookedModel,
    uv: Option<Vec<[f32; 2]>>,
    materials: Vec<u32>,
    placements: Vec<PartPlacement>,
}

/// Pure transform for one modular part instance inside Bay Market's local frame
/// (`scale -> yaw around +Y -> translate`).
#[derive(Clone, Copy, Debug)]
struct PartTransform {
    pos: DVec3,
    scale: DVec3,
    cos_yaw: f64,
    sin_yaw: f64,
    flip_winding: bool,
}

impl PartTransform {
    fn identity() -> Self {
        Self {
            pos: DVec3::ZERO,
            scale: DVec3::ONE,
            cos_yaw: 1.0,
            sin_yaw: 0.0,
            flip_winding: false,
        }
    }

    fn from_placement(p: &PartPlacement) -> Self {
        let rad = p.yaw_deg.to_radians();
        let sx = p.scale[0];
        let sy = p.scale[1];
        let sz = p.scale[2];
        Self {
            pos: DVec3::from_array(p.pos),
            scale: DVec3::new(sx, sy, sz),
            cos_yaw: rad.cos(),
            sin_yaw: rad.sin(),
            flip_winding: (sx * sy * sz) < 0.0,
        }
    }

    #[inline]
    fn local_point(&self, p: [f32; 3]) -> DVec3 {
        let sx = p[0] as f64 * self.scale.x;
        let sy = p[1] as f64 * self.scale.y;
        let sz = p[2] as f64 * self.scale.z;
        let rx = sx * self.cos_yaw + sz * self.sin_yaw;
        let rz = -sx * self.sin_yaw + sz * self.cos_yaw;
        DVec3::new(self.pos.x + rx, self.pos.y + sy, self.pos.z + rz)
    }

    #[inline]
    fn linear_mat3(&self) -> Mat3 {
        let c = self.cos_yaw as f32;
        let s = self.sin_yaw as f32;
        Mat3::from_cols(
            Vec3::new(c * self.scale.x as f32, 0.0, -s * self.scale.x as f32),
            Vec3::new(0.0, self.scale.y as f32, 0.0),
            Vec3::new(s * self.scale.z as f32, 0.0, c * self.scale.z as f32),
        )
    }
}

/// Loaded, verified Bay Market supermarket ready to append to `Scene` and
/// register with Rapier `CollisionWorld` and `eo-sim::venues`.
pub struct Supermarket {
    origin: DVec2,
    across: DVec2,
    back: DVec2,
    floor: f64,
    upper_height_scale: f64,
    footprint_m: [f64; 2],
    ceiling_h: f64,
    model: CookedModel,
    model_uv: Option<Vec<[f32; 2]>>,
    materials: Vec<u32>,
    door_left_model: CookedModel,
    door_left_materials: Vec<u32>,
    door_right_model: CookedModel,
    door_right_materials: Vec<u32>,
    modular_parts: Vec<LoadedModularPart>,
    texture_maps: Vec<BakedMaps>,
    doors_manifest: DoorsManifest,
    pub collision: DeckPart,
    pub lights: Vec<PracticalLight>,
    pub layout: VenueLayout,
}

/// Vertex buffer bases captured when [`Supermarket::append`] appends the static
/// shell and both sliding door leaves into `Scene`, and the objects it added.
#[derive(Clone, Copy, Debug)]
pub struct SupermarketSceneHandles {
    /// The market's objects in the scene's table (`eo_render::rt_scene::set_traced_models`).
    pub objects: (usize, usize),
    pub shell_vertex_base: usize,
    pub door_left_vertex_base: usize,
    pub door_left_vertex_count: usize,
    pub door_right_vertex_base: usize,
    pub door_right_vertex_count: usize,
}

impl SupermarketSceneHandles {
    /// The sliding doors' vertices, which the doors rewrite as they open.
    pub fn door_vertex_ranges(&self) -> [std::ops::Range<u32>; 2] {
        [(self.door_left_vertex_base, self.door_left_vertex_count), (self.door_right_vertex_base, self.door_right_vertex_count)]
            .map(|(first, count)| first as u32..(first + count) as u32)
    }
}

impl Supermarket {
    /// Load and verify the Bay Market GLBs and manifest, fitting the 24 m x 24 m
    /// floor plan onto `b` (SF building `79377222`) at the sampled terrain grade.
    pub fn load(
        b: &eo_data::Building,
        ground: &dyn Fn(f64, f64) -> f64,
        root: &Path,
        kit: &KitLibrary,
        materials: &mut MaterialTable,
    ) -> Result<Self> {
        ensure!(
            b.ring.len() == 4,
            "unexpected Bay Market footprint vertex count: {}",
            b.ring.len()
        );
        let dir = root.join(SUPERMARKET_DIR);
        let manifest_path = dir.join(PROVENANCE_FILE);
        let manifest: Manifest = serde_json::from_slice(
            &std::fs::read(&manifest_path)
                .with_context(|| format!("reading {}", manifest_path.display()))?,
        )
        .context("parsing bay-market.provenance.json")?;
        ensure!(
            manifest.building_id == ID,
            "supermarket provenance building_id {} != {}",
            manifest.building_id,
            ID
        );

        let raw_main = eo_assets::glb::read_verified(&manifest.asset.path(root), &manifest.asset)?;
        let raw_left = eo_assets::glb::read_verified(
            &manifest.doors.left.asset.path(root),
            &manifest.doors.left.asset,
        )?;
        let raw_right = eo_assets::glb::read_verified(
            &manifest.doors.right.asset.path(root),
            &manifest.doors.right.asset,
        )?;

        let (model, model_uv) = if manifest.textures.is_empty() {
            (eo_assets::glb::cook_glb(&raw_main)?, None)
        } else {
            let (m, uv) = eo_assets::glb::cook_glb_with_uv0(&raw_main)
                .context("cooking textured Bay Market shell with UV0")?;
            (m, Some(uv))
        };
        let door_left_model = eo_assets::glb::cook_glb(&raw_left)?;
        let door_right_model = eo_assets::glb::cook_glb(&raw_right)?;

        let mut texture_maps: Vec<BakedMaps> = Vec::new();
        let mut texture_cache: HashMap<TextureTripletKey, usize> = HashMap::new();

        let resolved_main = resolve_model_materials(
            "shell",
            &model,
            &manifest.textures,
            root,
            kit,
            materials,
            &mut texture_maps,
            &mut texture_cache,
        )?;
        if let Some(uv) = model_uv.as_deref() {
            validate_uv0_for_part("shell", &model, uv, &resolved_main, materials)?;
        }
        let resolved_left = resolve_model_materials(
            "door-left",
            &door_left_model,
            &[],
            root,
            kit,
            materials,
            &mut texture_maps,
            &mut texture_cache,
        )?;
        let resolved_right = resolve_model_materials(
            "door-right",
            &door_right_model,
            &[],
            root,
            kit,
            materials,
            &mut texture_maps,
            &mut texture_cache,
        )?;

        let mut modular_parts = Vec::with_capacity(manifest.parts.len());
        for part in manifest.parts {
            for (idx, pl) in part.placements.iter().enumerate() {
                ensure!(
                    pl.pos.iter().all(|v| v.is_finite()) && pl.yaw_deg.is_finite(),
                    "modular supermarket part '{}' placement #{idx} has non-finite pose",
                    part.name
                );
                ensure!(
                    pl.scale.iter().all(|s| s.is_finite() && s.abs() > 1e-6),
                    "modular supermarket part '{}' placement #{idx} has invalid scale {:?}",
                    part.name,
                    pl.scale
                );
            }
            let raw_part = eo_assets::glb::read_verified(&part.asset.path(root), &part.asset)
                .with_context(|| format!("verifying modular supermarket part '{}'", part.name))?;
            let (part_model, part_uv) = if part.textures.is_empty() {
                (
                    eo_assets::glb::cook_glb(&raw_part)
                        .with_context(|| format!("cooking modular supermarket part '{}'", part.name))?,
                    None,
                )
            } else {
                let (m, uv) = eo_assets::glb::cook_glb_with_uv0(&raw_part).with_context(|| {
                    format!("cooking textured modular supermarket part '{}' with UV0", part.name)
                })?;
                (m, Some(uv))
            };
            let part_materials = resolve_model_materials(
                &part.name,
                &part_model,
                &part.textures,
                root,
                kit,
                materials,
                &mut texture_maps,
                &mut texture_cache,
            )?;
            if let Some(uv) = part_uv.as_deref() {
                validate_uv0_for_part(&part.name, &part_model, uv, &part_materials, materials)?;
            }
            modular_parts.push(LoadedModularPart {
                name: part.name,
                model: part_model,
                uv: part_uv,
                materials: part_materials,
                placements: part.placements,
            });
        }

        let ring: Vec<DVec2> = b
            .ring
            .iter()
            .map(|p| DVec2::new(p[0] as f64, p[1] as f64))
            .collect();
        let [w_m, d_m] = manifest.footprint_m;
        let origin = ring[1];
        let across = (ring[2] - ring[1]) / w_m;
        let back = (ring[0] - ring[1]) / d_m;
        ensure!(
            across.perp_dot(back) > 0.0,
            "Bay Market footprint basis must be right-handed"
        );

        // Anchor ground-floor finish grade flush with the Howard Street entrance
        // sidewalk (+0.04 m threshold curb) so players & NPCs walk straight in.
        let door_site = origin + across * manifest.smart_objects.entrance.local[0];
        let sidewalk_y = ground(door_site.x, door_site.y);
        let corner_max = ring
            .iter()
            .map(|p| ground(p.x, p.y))
            .fold(f64::NEG_INFINITY, f64::max);
        let floor = sidewalk_y.max(corner_max - 0.10) + 0.04;

        let upper_span = (manifest.building_height_m - manifest.ceiling_height_m).max(1.0);
        let target_upper = (b.height as f64 - manifest.ceiling_height_m).max(1.0);
        let upper_height_scale = (target_upper / upper_span).clamp(0.5, 2.0);

        let to_world = |x: f64, y: f64, z: f64| -> DVec3 {
            let p = origin + across * x + back * z;
            let wy = if y <= manifest.ceiling_height_m {
                floor + y
            } else {
                floor + manifest.ceiling_height_m + (y - manifest.ceiling_height_m) * upper_height_scale
            };
            DVec3::new(p.x, wy, p.y)
        };
        let dir_to_world = |d: [f64; 2]| -> DVec2 {
            (across * d[0] + back * d[1]).normalize_or_zero()
        };

        let lights: Vec<PracticalLight> = manifest
            .practical_lights
            .iter()
            .map(|l| PracticalLight {
                position: to_world(l.pos[0] as f64, l.pos[1] as f64, l.pos[2] as f64).as_vec3(),
                color: l.color,
                intensity: l.intensity,
                radius_m: l.radius_m * across.length() as f32,
                kind: l.kind.clone(),
            })
            .collect();

        let so = &manifest.smart_objects;
        let entrance = to_world(so.entrance.local[0], so.entrance.local[1], so.entrance.local[2]);
        let approach_outside = to_world(
            so.entrance.approach_outside_local[0],
            so.entrance.approach_outside_local[1],
            so.entrance.approach_outside_local[2],
        );
        let vestibule_inside = to_world(
            so.entrance.vestibule_inside_local[0],
            so.entrance.vestibule_inside_local[1],
            so.entrance.vestibule_inside_local[2],
        );
        let entrance_normal = (-back).normalize_or_zero();

        let map_slot = |s: &SlotManifest| SmartSlot {
            id: s.id.clone(),
            zone: s.zone.clone(),
            pos: to_world(s.local[0], s.local[1], s.local[2]),
            facing: dir_to_world(s.facing),
        };
        let cart_dispensers = so.cart_dispensers.iter().map(map_slot).collect();
        let shelf_slots = so.shelf_browse_slots.iter().map(map_slot).collect();
        let checkout_lanes = so
            .checkout_lanes
            .iter()
            .map(|cl| CheckoutLaneLayout {
                lane: cl.lane,
                cashier: to_world(cl.cashier_local[0], cl.cashier_local[1], cl.cashier_local[2]),
                cashier_facing: dir_to_world([1.0, 0.0]),
                shopper: to_world(cl.shopper_local[0], cl.shopper_local[1], cl.shopper_local[2]),
                shopper_facing: dir_to_world([-1.0, 0.0]),
                queue: cl
                    .queue_locals
                    .iter()
                    .map(|q| to_world(q[0], q[1], q[2]))
                    .collect(),
            })
            .collect();

        // Keep only interior obstacles (exclude floor slab at index 0) for navmesh
        let local_obstacles = manifest.boxes.iter().skip(1).copied().collect();

        let layout = VenueLayout {
            building_id: manifest.building_id.clone(),
            name: manifest.name.clone(),
            footprint_xz: [
                [ring[0].x, ring[0].y],
                [ring[1].x, ring[1].y],
                [ring[2].x, ring[2].y],
                [ring[3].x, ring[3].y],
            ],
            floor_y: floor,
            ceiling_y: floor + manifest.ceiling_height_m,
            entrance,
            entrance_normal,
            approach_outside,
            vestibule_inside,
            opening_width_m: so.entrance.opening_width_m * across.length(),
            door_trigger_radius_m: so.entrance.trigger_radius_m * across.length(),
            cart_dispensers,
            shelf_slots,
            checkout_lanes,
            local_obstacles,
            origin,
            across,
            back,
        };

        let mut sm = Self {
            origin,
            across,
            back,
            floor,
            upper_height_scale,
            footprint_m: manifest.footprint_m,
            ceiling_h: manifest.ceiling_height_m,
            model,
            model_uv,
            materials: resolved_main,
            door_left_model,
            door_left_materials: resolved_left,
            door_right_model,
            door_right_materials: resolved_right,
            modular_parts,
            texture_maps,
            doors_manifest: manifest.doors,
            collision: DeckPart {
                name: "Bay Market (182 2nd Street)".into(),
                building_floor: true,
                ..Default::default()
            },
            lights,
            layout,
        };

        for [a, b_max] in manifest.boxes {
            sm.solid_box(a, b_max);
        }
        // Add gentle walkable entrance apron ramp bridging sidewalk to threshold
        let ramp_a = [10.35, -0.04, -0.75];
        let ramp_b = [13.65, -0.04, -0.75];
        let ramp_c = [13.65, 0.002, 0.05];
        let ramp_d = [10.35, 0.002, 0.05];
        sm.solid_quad([ramp_a, ramp_b, ramp_c, ramp_d], true);

        Ok(sm)
    }

    /// Map supermarket local coordinates to world space (1:1 physical metres on
    /// ground floor Y so doors, counters, and shelves stay human-proportioned).
    pub fn point(&self, x: f64, y: f64, z: f64) -> DVec3 {
        let p = self.origin + self.across * x + self.back * z;
        let wy = if y <= self.ceiling_h {
            self.floor + y
        } else {
            self.floor + self.ceiling_h + (y - self.ceiling_h) * self.upper_height_scale
        };
        DVec3::new(p.x, wy, p.y)
    }

    /// World position outside the Howard Street entrance for camera / spawn setup.
    pub fn entry_position(&self) -> DVec3 {
        self.layout.approach_outside
    }

    /// Yaw facing straight into the Bay Market sliding entrance doors.
    pub fn entry_yaw(&self) -> f64 {
        self.back.x.atan2(self.back.y)
    }

    /// World position inside the front center aisle for interior showcase views.
    pub fn interior_camera_position(&self) -> DVec3 {
        self.point(12.0, 1.7, 3.2)
    }

    /// True when `feet` lies inside the walkable supermarket ground floor.
    pub fn contains_feet(&self, feet: DVec3) -> bool {
        let local = self.layout.world_to_local(feet);
        (0.15..self.footprint_m[0] - 0.15).contains(&local.x)
            && (0.05..self.footprint_m[1] - 0.15).contains(&local.z)
            && (-0.25..self.ceiling_h - 0.1).contains(&local.y)
    }

    /// Ground-floor elevation in world metres (flush with Howard Street entrance).
    pub fn floor_y(&self) -> f64 {
        self.floor
    }

    /// Export a cloned [`VenueLayout`] with full world-space coordinates and obstacles.
    pub fn venue_layout(&self) -> VenueLayout {
        self.layout.clone()
    }

    /// Export an `eo_sim::venues::VenueLayout` anchored at this building's exact
    /// sampled terrain floor elevation and active ground-plan scale.
    pub fn to_sim_venue_layout(&self) -> eo_sim::venues::VenueLayout {
        eo_sim::venues::bay_market_layout(eo_data::groundscale::scale(), self.floor)
    }

    fn solid_quad(&mut self, q: [Point; 4], walkable: bool) {
        let pts = q.map(|[x, y, z]| self.point(x, y, z).to_array());
        let faces = if walkable {
            &mut self.collision.walk
        } else {
            &mut self.collision.barrier
        };
        for tri in [[0, 1, 2], [0, 2, 3]] {
            faces.push(tri.map(|i| pts[i]));
        }
    }

    fn solid_box(&mut self, a: Point, b: Point) {
        let pts = corners(a, b);
        for face in FACES {
            self.solid_quad(face.map(|i| pts[i]), face == [3, 7, 6, 2]);
        }
    }

    /// Number of unique verified modular part GLBs loaded from the manifest.
    #[allow(dead_code)]
    pub fn modular_part_count(&self) -> usize {
        self.modular_parts.len()
    }

    /// Total number of placed modular part instances across all loaded parts.
    #[allow(dead_code)]
    pub fn modular_instance_count(&self) -> usize {
        self.modular_parts.iter().map(|p| p.placements.len()).sum()
    }

    /// Take Bay Market's loaded 512x512 UV0 PBR texture layers for GPU texture array upload.
    pub fn take_texture_maps(&mut self) -> Vec<BakedMaps> {
        std::mem::take(&mut self.texture_maps)
    }

    /// Rebase Bay Market UV0 PBR materials onto their slot in the kit texture array
    /// (`first_layer` sits right after the kit bake and optional coastal rock layer,
    /// before 21 Beaver Street house maps so end-of-array house indices stay exact).
    pub fn bind_texture_layers(table: &mut MaterialTable, first_layer: usize) {
        let offset = first_layer as i32;
        for (name, material) in table.names.iter().zip(&mut table.gpu) {
            if name.starts_with("bay-market-uv/") && material.layer >= 0 {
                material.layer += offset;
            }
        }
    }

    fn bounds_of_transformed(
        &self,
        min: [f32; 3],
        max: [f32; 3],
        xform: PartTransform,
    ) -> ([f32; 3], [f32; 3]) {
        let mut lo = Vec3::splat(f32::INFINITY);
        let mut hi = -lo;
        for [x, y, z] in corners(min.map(f64::from), max.map(f64::from)) {
            let local = xform.local_point([x as f32, y as f32, z as f32]);
            let p = self.point(local.x, local.y, local.z).as_vec3();
            lo = lo.min(p);
            hi = hi.max(p);
        }
        (lo.to_array(), hi.to_array())
    }

    fn append_cooked(
        &self,
        cooked: &CookedModel,
        uv: Option<&[[f32; 2]]>,
        resolved: &[u32],
        scene: &mut Scene,
        materials: &MaterialTable,
        extra_slide_pad: Option<f64>,
    ) -> (usize, usize) {
        self.append_cooked_transformed(
            cooked,
            uv,
            resolved,
            scene,
            materials,
            PartTransform::identity(),
            extra_slide_pad,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn append_cooked_transformed(
        &self,
        cooked: &CookedModel,
        uv: Option<&[[f32; 2]]>,
        resolved: &[u32],
        scene: &mut Scene,
        materials: &MaterialTable,
        xform: PartTransform,
        extra_slide_pad: Option<f64>,
    ) -> (usize, usize) {
        let base = scene.vertices.len();
        let first = scene.indices.len();
        let bldg_ground = Mat3::from_cols(
            Vec3::new(self.across.x as f32, 0.0, self.across.y as f32),
            Vec3::Y,
            Vec3::new(self.back.x as f32, 0.0, self.back.y as f32),
        );
        let bldg_upper = Mat3::from_cols(
            Vec3::new(self.across.x as f32, 0.0, self.across.y as f32),
            Vec3::new(0.0, self.upper_height_scale as f32, 0.0),
            Vec3::new(self.back.x as f32, 0.0, self.back.y as f32),
        );
        let part_lin = xform.linear_mat3();
        let normals_ground = (bldg_ground * part_lin).inverse().transpose();
        let normals_upper = (bldg_upper * part_lin).inverse().transpose();

        let uv = uv.or_else(|| (!cooked.uv0.is_empty()).then_some(cooked.uv0.as_slice()).or_else(|| (!cooked.uv1.is_empty()).then_some(cooked.uv1.as_slice())));
        // Only pack f16x2 UV0 into Vertex.color for mapped parts;
        // non-UV0 parts (e.g. exterior F_TEXTURED brick/stone or untextured glass on the
        // same GLB) keep white 0xffff_ffff so vertex-colour tinting stays untouched.
        let mut uv_vertex_mask = Vec::new();
        if let Some(uvs) = uv {
            debug_assert_eq!(uvs.len(), cooked.positions.len());
            uv_vertex_mask.resize(cooked.positions.len(), false);
            for part in &cooked.parts {
                let mat_idx = resolved[part.material as usize] as usize;
                if materials.gpu[mat_idx].flags & F_UV0_MAPS != 0 || materials.uses_gltf_uv0(mat_idx) {
                    let start = part.first_index as usize;
                    let end = start + part.index_count as usize;
                    for &vi in &cooked.indices[start..end] {
                        if let Some(slot) = uv_vertex_mask.get_mut(vi as usize) {
                            *slot = true;
                        }
                    }
                }
            }
        }

        for (vi, (&pos, &n)) in cooked.positions.iter().zip(&cooked.normals).enumerate() {
            let local = xform.local_point(pos);
            let nmat = if local.y <= self.ceiling_h {
                normals_ground
            } else {
                normals_upper
            };
            let normal = eo_assets::glb::pack_normal(nmat * eo_assets::glb::unpack_normal(n));
            let color = match uv {
                Some(_) if uv_vertex_mask[vi] && !cooked.uv1.is_empty() => materials.packed_gltf_uv(&cooked, vi),
                Some(uvs) if uv_vertex_mask[vi] => pack_uv0_f16(uvs[vi]),
                _ => 0xffff_ffff,
            };
            scene.vertices.push(Vertex {
                pos: self.point(local.x, local.y, local.z).as_vec3().to_array(),
                color,
                normal,
            });
        }
        if xform.flip_winding {
            for tri in cooked.indices.chunks_exact(3) {
                scene.indices.push(tri[0]);
                scene.indices.push(tri[2]);
                scene.indices.push(tri[1]);
            }
        } else {
            scene.indices.extend_from_slice(&cooked.indices);
        }

        let pad_x = extra_slide_pad.unwrap_or(0.0) as f32;
        for part in &cooked.parts {
            let mut pmin = part.min;
            let mut pmax = part.max;
            if pad_x > 0.0 {
                pmin[0] -= pad_x;
                pmax[0] += pad_x;
            }
            let (lo, hi) = self.bounds_of_transformed(pmin, pmax, xform);
            let mut obj = GpuObject::new(
                ObjectKind::Model,
                lo,
                hi,
                first as u32 + part.first_index,
                part.index_count,
                base as i32,
            );
            obj.material = resolved[part.material as usize];
            if materials.gpu[obj.material as usize].is_blend() {
                obj.kind |= BLEND_BIT;
            }
            scene.objects.push(obj);
        }
        (base, cooked.positions.len())
    }

    /// Append the static supermarket shell, both animated sliding glass door leaves,
    /// and every placed instance of every modular interior/exterior part to `scene`,
    /// returning vertex handles for [`SlidingDoors`].
    pub fn append(
        &self,
        scene: &mut Scene,
        materials: &MaterialTable,
    ) -> SupermarketSceneHandles {
        let start_verts = scene.vertices.len();
        let start_indices = scene.indices.len();
        let start_objects = scene.objects.len();

        let (shell_vertex_base, _) = self.append_cooked(
            &self.model,
            self.model_uv.as_deref(),
            &self.materials,
            scene,
            materials,
            None,
        );
        let slide_pad = self.doors_manifest.slide_distance_m + 0.15;
        let (door_left_vertex_base, door_left_vertex_count) = self.append_cooked(
            &self.door_left_model,
            None,
            &self.door_left_materials,
            scene,
            materials,
            Some(slide_pad),
        );
        let (door_right_vertex_base, door_right_vertex_count) = self.append_cooked(
            &self.door_right_model,
            None,
            &self.door_right_materials,
            scene,
            materials,
            Some(slide_pad),
        );
        for modular in &self.modular_parts {
            for placement in &modular.placements {
                self.append_cooked_transformed(
                    &modular.model,
                    modular.uv.as_deref(),
                    &modular.materials,
                    scene,
                    materials,
                    PartTransform::from_placement(placement),
                    None,
                );
            }
        }

        scene.stats.objects += scene.objects.len() - start_objects;
        scene.stats.vertices += scene.vertices.len() - start_verts;
        scene.stats.indices += scene.indices.len() - start_indices;
        scene.stats.triangles += ((scene.indices.len() - start_indices) / 3) as u64;

        SupermarketSceneHandles {
            objects: (start_objects, scene.objects.len()),
            shell_vertex_base,
            door_left_vertex_base,
            door_left_vertex_count,
            door_right_vertex_base,
            door_right_vertex_count,
        }
    }
}

// ------------------------------------------------------------------ SlidingDoors

struct SlideLeaf {
    first: usize,
    closed: Vec<Vertex>,
    /// the leaf as drawn (the doors' own copy: the scene's vertices are freed once uploaded).
    live: Vec<Vertex>,
    closed_center: DVec3,
    slide_vec: DVec3,
    collider: MovableBox,
}

/// Bay Market's automatic sliding glass doors on Howard Street: they open for the
/// player and for the walkers near them (`AgentRuntime::nearby_npc_positions`).
pub struct SlidingDoors {
    trigger_center: DVec3,
    trigger_radius: f64,
    yaw: f64,
    left: SlideLeaf,
    right: SlideLeaf,
    fraction: f64,
    hold_open_s: f64,
    was_moving: bool,
}

impl SlidingDoors {
    pub fn new(
        sm: &Supermarket,
        scene: &Scene,
        handles: SupermarketSceneHandles,
        collision: &mut CollisionWorld,
    ) -> Result<Self> {
        let yaw = -sm.across.y.atan2(sm.across.x);
        let slide_vec_pos =
            DVec3::new(sm.across.x, 0.0, sm.across.y) * sm.doors_manifest.slide_distance_m;

        let make_leaf = |first: usize,
                         count: usize,
                         bounds: [Point; 2],
                         slide_vec: DVec3,
                         collision: &mut CollisionWorld|
         -> Result<SlideLeaf> {
            ensure!(count > 0 && first + count <= scene.vertices.len(), "missing sliding door vertices");
            let [lo, hi] = bounds;
            let center = sm.point(
                (lo[0] + hi[0]) * 0.5,
                (lo[1] + hi[1]) * 0.5,
                (lo[2] + hi[2]) * 0.5,
            );
            let half = DVec3::new(
                (hi[0] - lo[0]) * sm.across.length(),
                hi[1] - lo[1],
                (hi[2] - lo[2]) * sm.back.length(),
            ) * 0.5;
            let closed = scene.vertices[first..first + count].to_vec();
            Ok(SlideLeaf {
                first,
                live: closed.clone(),
                closed,
                closed_center: center,
                slide_vec,
                collider: MovableBox::new(collision, half, center, yaw),
            })
        };

        let left = make_leaf(
            handles.door_left_vertex_base,
            handles.door_left_vertex_count,
            sm.doors_manifest.left.bounds,
            -slide_vec_pos,
            collision,
        )?;
        let right = make_leaf(
            handles.door_right_vertex_base,
            handles.door_right_vertex_count,
            sm.doors_manifest.right.bounds,
            slide_vec_pos,
            collision,
        )?;

        let tc = sm.doors_manifest.trigger_center_local;
        Ok(Self {
            trigger_center: sm.point(tc[0], tc[1], tc[2]),
            trigger_radius: sm.doors_manifest.trigger_radius_m * sm.across.length(),
            yaw,
            left,
            right,
            fraction: 0.0,
            hold_open_s: 0.0,
            was_moving: false,
        })
    }

    /// Current opening fraction (`0.0` closed .. `1.0` fully open).
    #[allow(dead_code)]
    pub fn open_fraction(&self) -> f32 {
        self.fraction as f32
    }

    /// True on the frame a door slide begins (`--audio-cues`: the doors' sound, audio.rs).
    pub fn just_started_moving(&self) -> bool {
        self.was_moving
    }

    /// World position of the door center (for spatial audio placement).
    pub fn world_center(&self) -> DVec3 {
        self.trigger_center
    }

    fn ease(t: f64) -> f64 {
        t * t * (3.0 - 2.0 * t)
    }

    /// Advance the doors by `player_feet` and the walkers' `npc_positions` near them.
    /// True when the leaves moved and want [`Self::upload`].
    pub fn advance(&mut self, dt: f64, player_feet: Option<DVec3>, npc_positions: &[DVec3], collision: &mut CollisionWorld) -> bool {
        let r2 = self.trigger_radius * self.trigger_radius;
        let near = |p: DVec3| {
            let dx = p.x - self.trigger_center.x;
            let dz = p.z - self.trigger_center.z;
            let dy = (p.y - self.trigger_center.y).abs();
            dy < 3.0 && (dx * dx + dz * dz) <= r2
        };
        let someone_near =
            player_feet.is_some_and(near) || npc_positions.iter().copied().any(near);

        if someone_near {
            self.hold_open_s = 1.6;
        } else {
            self.hold_open_s = (self.hold_open_s - dt).max(0.0);
        }

        let want_open = someone_near || self.hold_open_s > 0.0;
        let speed = if want_open { 1.0 / 0.75 } else { -1.0 / 1.05 };
        let next = (self.fraction + dt * speed).clamp(0.0, 1.0);
        let moving = (next - self.fraction).abs() > 1e-6;
        self.was_moving = moving && (self.fraction == 0.0 || self.fraction == 1.0);
        if !moving {
            return false;
        }
        self.fraction = next;
        let s = Self::ease(self.fraction);

        for leaf in [&mut self.left, &mut self.right] {
            let delta = leaf.slide_vec * s;
            leaf.collider
                .move_to(collision, leaf.closed_center + delta, self.yaw);
            let delta_f = delta.as_vec3();
            for (live, rest) in leaf.live.iter_mut().zip(&leaf.closed) {
                *live = *rest;
                live.pos = [
                    rest.pos[0] + delta_f.x,
                    rest.pos[1] + delta_f.y,
                    rest.pos[2] + delta_f.z,
                ];
            }
        }
        true
    }

    /// Write the leaves as they stand into the renderer's vertex buffer.
    pub fn upload(&self, r: &eo_render::Renderer, q: &eo_render::wgpu::Queue) {
        for leaf in [&self.left, &self.right] {
            r.write_moved(q, leaf.first as u32, &leaf.live);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use eo_assets::glb::{AlphaMode, CookedMaterial, CookedPart};
    use eo_render::scene::SceneStats;
    use std::path::PathBuf;

    fn repo_root() -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .and_then(Path::parent)
            .expect("native/eo-app inside repo root")
            .to_path_buf()
    }

    fn empty_scene() -> Scene {
        Scene {
            vertices: Vec::new(),
            indices: Vec::new(),
            objects: Vec::new(),
            stats: SceneStats::default(),
            world_min: [0.0; 3],
            world_max: [0.0; 3],
        }
    }

    fn sample_cooked_fixture(opaque_mat: CookedMaterial, glass_mat: CookedMaterial) -> CookedModel {
        // Two triangles:
        //  - Tri 0 (opaque): slanted face in XZ/Y with non-axis-aligned normal so non-uniform scale
        //    strictly tests inverse-transpose normal transformation.
        //  - Tri 1 (blend glass): vertical front pane facing +Z.
        let p0 = Vec3::new(0.0, 0.0, 0.0);
        let p1 = Vec3::new(1.0, 0.0, 1.0);
        let p2 = Vec3::new(0.0, 1.0, 0.5);
        let n_opaque = (p1 - p0).cross(p2 - p0).normalize();
        let n_opaque_packed = eo_assets::glb::pack_normal(n_opaque);

        let g0 = Vec3::new(-0.5, 0.2, 0.6);
        let g1 = Vec3::new(0.5, 0.2, 0.6);
        let g2 = Vec3::new(0.0, 1.8, 0.6);
        let n_glass = (g1 - g0).cross(g2 - g0).normalize();
        let n_glass_packed = eo_assets::glb::pack_normal(n_glass);

        CookedModel {
            uv0: Vec::new(),
            uv1: Vec::new(),
            positions: vec![
                p0.to_array(),
                p1.to_array(),
                p2.to_array(),
                g0.to_array(),
                g1.to_array(),
                g2.to_array(),
            ],
            normals: vec![
                n_opaque_packed,
                n_opaque_packed,
                n_opaque_packed,
                n_glass_packed,
                n_glass_packed,
                n_glass_packed,
            ],
            indices: vec![0, 1, 2, 3, 4, 5],
            parts: vec![
                CookedPart {
                    material: 0,
                    first_index: 0,
                    index_count: 3,
                    min: [0.0, 0.0, 0.0],
                    max: [1.0, 1.0, 1.0],
                },
                CookedPart {
                    material: 1,
                    first_index: 3,
                    index_count: 3,
                    min: [-0.5, 0.2, 0.6],
                    max: [0.5, 1.8, 0.6],
                },
            ],
            materials: vec![opaque_mat, glass_mat],
            min: [-0.5, 0.0, 0.0],
            max: [1.0, 1.8, 1.0],
            primitives: 2,
            dropped_shadow_nodes: 0,
            dropped_shadow_triangles: 0,
            posed_parts: Vec::new(),
        }
    }

    fn test_supermarket_with_parts(
        modular_parts: Vec<LoadedModularPart>,
        materials: &mut MaterialTable,
        kit: &KitLibrary,
    ) -> Supermarket {
        let shell_mat = CookedMaterial {
            extension_maps: Vec::new(),
            extensions: Default::default(),
            name: "bay-shell-test".into(),
            base_color: [0.85, 0.85, 0.82, 1.0],
            metallic: 0.0,
            roughness: 0.7,
            emissive: [0.0; 3],
            emissive_strength: 1.0,
            alpha_mode: AlphaMode::Opaque,
            alpha_cutoff: 0.5,
            double_sided: false,
        };
        let n_up = eo_assets::glb::pack_normal(Vec3::Y);
        let shell = CookedModel {
            uv0: Vec::new(),
            uv1: Vec::new(),
            positions: vec![[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 0.0, 2.0]],
            normals: vec![n_up; 3],
            indices: vec![0, 1, 2],
            parts: vec![CookedPart {
                material: 0,
                first_index: 0,
                index_count: 3,
                min: [0.0, 0.0, 0.0],
                max: [2.0, 0.0, 2.0],
            }],
            materials: vec![shell_mat],
            min: [0.0, 0.0, 0.0],
            max: [2.0, 0.0, 2.0],
            primitives: 1,
            dropped_shadow_nodes: 0,
            dropped_shadow_triangles: 0,
            posed_parts: Vec::new(),
        };
        let shell_resolved = vec![materials.resolve(kit, &shell.materials[0])];

        // Rotated 36.87 deg (3-4-5 right-handed basis) + slight groundscale factor 1.1x
        let across = DVec2::new(0.88, -0.66); // length 1.1
        let back = DVec2::new(0.66, 0.88); // perp_dot > 0, orthogonal
        let origin = DVec2::new(100.0, -50.0);
        let floor = 5.25;

        let dummy_asset = AssetRef {
            url: "/assets/buildings/supermarket/door-left.glb".into(),
            sha256: "0".repeat(64),
            bytes: 0,
            storey: None,
        };
        let doors_manifest = DoorsManifest {
            left: DoorAssetManifest {
                asset: dummy_asset.clone(),
                bounds: [[10.44, 0.0, 0.14], [12.0, 2.6, 0.22]],
            },
            right: DoorAssetManifest {
                asset: dummy_asset,
                bounds: [[12.0, 0.0, 0.14], [13.56, 2.6, 0.22]],
            },
            slide_distance_m: 1.4,
            trigger_center_local: [12.0, 0.0, 0.2],
            trigger_radius_m: 3.2,
        };
        let layout = VenueLayout {
            building_id: ID.into(),
            name: "Bay Market Test".into(),
            footprint_xz: [[0.0; 2]; 4],
            floor_y: floor,
            ceiling_y: floor + 4.5,
            entrance: DVec3::ZERO,
            entrance_normal: DVec2::NEG_Y,
            approach_outside: DVec3::ZERO,
            vestibule_inside: DVec3::ZERO,
            opening_width_m: 3.1,
            door_trigger_radius_m: 3.2,
            cart_dispensers: Vec::new(),
            shelf_slots: Vec::new(),
            checkout_lanes: Vec::new(),
            local_obstacles: Vec::new(),
            origin,
            across,
            back,
        };
        Supermarket {
            origin,
            across,
            back,
            floor,
            upper_height_scale: 1.2,
            footprint_m: [24.0, 24.0],
            ceiling_h: 4.5,
            model: shell.clone(),
            model_uv: None,
            materials: shell_resolved.clone(),
            door_left_model: shell.clone(),
            door_left_materials: shell_resolved.clone(),
            door_right_model: shell,
            door_right_materials: shell_resolved,
            modular_parts,
            texture_maps: Vec::new(),
            doors_manifest,
            collision: DeckPart::default(),
            lights: Vec::new(),
            layout,
        }
    }

    #[test]
    fn manifest_backward_compat_without_parts() {
        let path = repo_root().join(SUPERMARKET_DIR).join(PROVENANCE_FILE);
        let mut raw: serde_json::Value =
            serde_json::from_slice(&std::fs::read(&path).expect("read bay-market.provenance.json"))
                .expect("parse json");
        raw.as_object_mut().expect("json object").remove("parts");
        let manifest: Manifest =
            serde_json::from_value(raw).expect("Manifest must parse when `parts` is absent");
        assert_eq!(manifest.building_id, ID);
        assert!(manifest.parts.is_empty());
        assert!(!manifest.boxes.is_empty());
        assert!(!manifest.practical_lights.is_empty());
        assert_eq!(manifest.smart_objects.checkout_lanes.len(), 3);
    }

    #[test]
    fn manifest_parses_modular_parts_and_defaults() {
        let path = repo_root().join(SUPERMARKET_DIR).join(PROVENANCE_FILE);
        let mut raw: serde_json::Value =
            serde_json::from_slice(&std::fs::read(&path).expect("read bay-market.provenance.json"))
                .expect("parse json");
        raw.as_object_mut().expect("json object").insert(
            "parts".into(),
            serde_json::json!([
                {
                    "name": "cooler-bay",
                    "url": "/assets/buildings/supermarket/parts/cooler-bay.glb",
                    "sha256": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
                    "bytes": 4096,
                    "placements": [
                        { "pos": [2.55, 0.0, 23.08] },
                        { "pos": [4.25, 0.0, 23.08], "yaw_deg": 90.0, "scale": [1.0, 1.05, 1.0] }
                    ]
                }
            ]),
        );
        let manifest: Manifest =
            serde_json::from_value(raw).expect("Manifest must parse modular `parts` array");
        assert_eq!(manifest.parts.len(), 1);
        let part = &manifest.parts[0];
        assert_eq!(part.name, "cooler-bay");
        assert_eq!(
            part.asset.url,
            "/assets/buildings/supermarket/parts/cooler-bay.glb"
        );
        assert_eq!(part.asset.bytes, 4096);
        assert_eq!(part.placements.len(), 2);
        assert_eq!(part.placements[0].pos, [2.55, 0.0, 23.08]);
        assert_eq!(part.placements[0].yaw_deg, 0.0);
        assert_eq!(part.placements[0].scale, [1.0, 1.0, 1.0]);
        assert_eq!(part.placements[1].yaw_deg, 90.0);
        assert_eq!(part.placements[1].scale, [1.0, 1.05, 1.0]);
    }

    #[test]
    fn modular_part_transform_scale_yaw_pos_normals_and_blend() {
        let kit = KitLibrary::load().expect("load kit library");
        let mut materials = MaterialTable::new();

        let opaque_mat = CookedMaterial {
            extension_maps: Vec::new(),
            extensions: Default::default(),
            name: "bay-fixture-oak".into(),
            base_color: [0.55, 0.36, 0.20, 1.0],
            metallic: 0.0,
            roughness: 0.62,
            emissive: [0.0; 3],
            emissive_strength: 1.0,
            alpha_mode: AlphaMode::Opaque,
            alpha_cutoff: 0.5,
            double_sided: false,
        };
        let glass_mat = CookedMaterial {
            extension_maps: Vec::new(),
            extensions: Default::default(),
            name: "bay-glass-cooler".into(),
            base_color: [0.86, 0.94, 0.98, 0.24],
            metallic: 0.0,
            roughness: 0.06,
            emissive: [0.0; 3],
            emissive_strength: 1.0,
            alpha_mode: AlphaMode::Blend,
            alpha_cutoff: 0.5,
            double_sided: true,
        };
        let fixture = sample_cooked_fixture(opaque_mat, glass_mat);
        let resolved: Vec<u32> = fixture
            .materials
            .iter()
            .map(|m| materials.resolve(&kit, m))
            .collect();

        let placements = vec![
            PartPlacement {
                pos: [10.0, 0.25, 12.0],
                yaw_deg: 90.0,
                scale: [2.0, 1.5, 0.5],
            },
            PartPlacement {
                pos: [4.0, 0.0, 8.0],
                yaw_deg: -45.0,
                scale: [-1.0, 1.0, 1.0], // mirrored: must flip winding and keep outward normal
            },
        ];

        let sm = test_supermarket_with_parts(
            vec![LoadedModularPart {
                name: "cooler-bay".into(),
                model: fixture.clone(),
                uv: None,
                materials: resolved,
                placements: placements.clone(),
            }],
            &mut materials,
            &kit,
        );
        assert_eq!(sm.modular_part_count(), 1);
        assert_eq!(sm.modular_instance_count(), 2);

        let mut scene = empty_scene();
        let _handles = sm.append(&mut scene, &materials);

        // 3 objects from shell + left door + right door, plus 2 parts * 2 placements = 7 total objects.
        assert_eq!(scene.objects.len(), 7);
        assert_eq!(scene.stats.objects, 7);
        assert_eq!(scene.stats.vertices, scene.vertices.len());
        assert_eq!(scene.stats.indices, scene.indices.len());
        assert_eq!(scene.stats.triangles, (scene.indices.len() / 3) as u64);

        // Check both placed instances (objects 3..7: opaque+glass for placement 0, opaque+glass for placement 1).
        for (inst_idx, pl) in placements.iter().enumerate() {
            let xform = PartTransform::from_placement(pl);
            let opaque_obj = &scene.objects[3 + inst_idx * 2];
            let glass_obj = &scene.objects[3 + inst_idx * 2 + 1];

            assert_eq!(
                opaque_obj.kind & BLEND_BIT,
                0,
                "opaque fixture part must NOT carry BLEND_BIT"
            );
            assert_ne!(
                glass_obj.kind & BLEND_BIT,
                0,
                "transparent cooler/deli glass part MUST preserve BLEND_BIT"
            );

            for obj in [opaque_obj, glass_obj] {
                let first = obj.first_index as usize;
                let base = obj.base_vertex as usize;
                let i0 = base + scene.indices[first] as usize;
                let i1 = base + scene.indices[first + 1] as usize;
                let i2 = base + scene.indices[first + 2] as usize;
                let v0 = Vec3::from_array(scene.vertices[i0].pos);
                let v1 = Vec3::from_array(scene.vertices[i1].pos);
                let v2 = Vec3::from_array(scene.vertices[i2].pos);

                // Verify AABB encloses every transformed triangle vertex
                let bmin = Vec3::from_array(obj.min);
                let bmax = Vec3::from_array(obj.max);
                for v in [v0, v1, v2] {
                    assert!(
                        v.x >= bmin.x - 1e-4
                            && v.y >= bmin.y - 1e-4
                            && v.z >= bmin.z - 1e-4
                            && v.x <= bmax.x + 1e-4
                            && v.y <= bmax.y + 1e-4
                            && v.z <= bmax.z + 1e-4,
                        "vertex {v:?} escaped GpuObject bounds {bmin:?}..{bmax:?}"
                    );
                }

                // Verify geometric face normal matches stored vertex normal (both orthogonality
                // under non-uniform scale AND outward hemisphere even after negative-scale flip!)
                let e1 = (v1 - v0).normalize();
                let e2 = (v2 - v0).normalize();
                let face_n = (v1 - v0).cross(v2 - v0).normalize();
                for vi in [i0, i1, i2] {
                    let stored_n = eo_assets::glb::unpack_normal(scene.vertices[vi].normal);
                    assert!(
                        (stored_n.length() - 1.0).abs() < 0.03,
                        "unpacked normal not unit-length: {stored_n:?}"
                    );
                    assert!(
                        stored_n.dot(e1).abs() < 0.03 && stored_n.dot(e2).abs() < 0.03,
                        "normal {stored_n:?} not orthogonal to transformed edges {e1:?}, {e2:?}"
                    );
                    assert!(
                        stored_n.dot(face_n) > 0.97,
                        "normal {stored_n:?} flipped relative to triangle winding {face_n:?} (inst {inst_idx})"
                    );
                }
            }

            // Explicitly verify exact vertex position formula on vertex 1 of placement 0 (`pos=(1,0,1)`):
            // scale (2, 1.5, 0.5) -> (2, 0, 0.5); yaw +90 deg -> rx = 0.5, rz = -2.0; + pos(10, 0.25, 12) -> (10.5, 0.25, 10.0)
            let base = opaque_obj.base_vertex as usize;
            for (v_idx, &src) in fixture.positions.iter().enumerate() {
                let local = xform.local_point(src);
                let expected = sm.point(local.x, local.y, local.z).as_vec3();
                let actual = Vec3::from_array(scene.vertices[base + v_idx].pos);
                assert!(
                    (actual - expected).length() < 1e-4,
                    "vertex {v_idx} pos mismatch: got {actual:?}, expected {expected:?}"
                );
            }
        }
    }

    #[test]
    fn supermarket_load_verifies_on_disk_manifest_and_append() {
        let root = repo_root();
        let kit = KitLibrary::load().expect("load kit library");
        let mut materials = MaterialTable::new();
        // Right-handed 24 m x 24 m footprint ring matching Bay Market's ring[0..4] winding:
        // origin = ring[1], across = (ring[2] - ring[1]) / 24, back = (ring[0] - ring[1]) / 24.
        let building = eo_data::Building {
            id: format!("sf-building-{ID}"),
            source: eo_data::BuildingSource::Extract,
            height: 15.0,
            ring: vec![[0.0, 24.0], [0.0, 0.0], [24.0, 0.0], [24.0, 24.0]],
            closed: false,
            points: vec![0.0, 24.0, 0.0, 0.0, 24.0, 0.0, 24.0, 24.0],
            tags: eo_data::BuildingTags {
                building: "commercial".into(),
                amenity: String::new(),
                name: "Bay Market".into(),
                levels: Some(4.0),
                height: Some(15.0),
                area: Some(576.0),
                trade_source: None,
                addr: String::new(),
            },
        };
        let sm = Supermarket::load(&building, &|_, _| 2.0, &root, &kit, &mut materials)
            .expect("Supermarket::load must verify shell, sliding doors, and any modular parts");
        let shelf = sm.layout.shelf_slots.first().expect("browsing position");
        assert_eq!(sm.nearby_shelf(shelf.pos, 0).unwrap().0, shelf.zone);
        assert!(sm.nearby_shelf(shelf.pos + DVec3::X * 3.0, 0).is_none());
        assert!(sm.nearby_shelf(shelf.pos + DVec3::Y * 4.0, 0).is_none());
        let layers = sm.texture_maps.len();
        let mut scene = empty_scene();
        let handles = sm.append(&mut scene, &materials);
        // what `--supermarket` adds to the scene (the report's on-cost)
        eprintln!(
            "bay market: {} objects ({} blended), {} vertices, {} triangles, {} map layers ({} MiB of maps)",
            scene.objects.len(),
            scene.objects.iter().filter(|o| o.kind & BLEND_BIT != 0).count(),
            scene.vertices.len(),
            scene.stats.triangles,
            layers,
            layers * HIGH_RES * HIGH_RES * 4 * 3 / (1 << 20)
        );
        assert_eq!(handles.objects, (0, scene.objects.len()), "every object the market adds is its own");
        assert!(handles.door_left_vertex_count > 0);
        assert!(handles.door_right_vertex_count > 0);
        assert!(scene.stats.triangles > 0);
        assert!(
            scene.objects.iter().any(|o| o.kind & BLEND_BIT != 0),
            "Bay Market must emit transparent glass objects with BLEND_BIT"
        );
    }

    #[test]
    fn part_transform_matches_blender_yup_yaw_convention() {
        // Right-handed Y-up yaw around +Y matches Blender +Z rotation after export_yup=True:
        //   yaw = +90 deg: +Z -> +X, +X -> -Z
        //   yaw = 180 deg: +Z -> -Z, +X -> -X
        //   yaw = -90 deg: +Z -> -X, +X -> +Z
        let cases = [
            (0.0, [0.0, 0.0, 1.0], [0.0, 0.0, 1.0]),
            (90.0, [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]),
            (90.0, [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]),
            (180.0, [0.0, 0.0, 1.0], [0.0, 0.0, -1.0]),
            (-90.0, [0.0, 0.0, 1.0], [-1.0, 0.0, 0.0]),
        ];
        for (yaw_deg, pt, expected) in cases {
            let xf = PartTransform::from_placement(&PartPlacement {
                pos: [0.0, 0.0, 0.0],
                yaw_deg,
                scale: [1.0, 1.0, 1.0],
            });
            let got = xf.local_point(pt);
            let exp = DVec3::from_array(expected);
            assert!(
                (got - exp).length() < 1e-12,
                "yaw={yaw_deg} pt={pt:?}: got {got:?}, expected {exp:?}"
            );
        }
    }

    #[test]
    fn manifest_parses_textures_on_shell_and_parts_with_defaults() {
        let path = repo_root().join(SUPERMARKET_DIR).join(PROVENANCE_FILE);
        let mut raw: serde_json::Value =
            serde_json::from_slice(&std::fs::read(&path).expect("read bay-market.provenance.json"))
                .expect("parse json");
        let obj = raw.as_object_mut().expect("json object");
        let zero_sha = "a".repeat(64);
        obj.insert(
            "textures".into(),
            serde_json::json!([
                {
                    "material": "bay-floor-terrazzo",
                    "albedo": { "url": "/assets/buildings/supermarket/textures/floor_albedo.png", "sha256": zero_sha, "bytes": 100 },
                    "normal": { "url": "/assets/buildings/supermarket/textures/floor_normal.png", "sha256": zero_sha, "bytes": 100 },
                    "orm": { "url": "/assets/buildings/supermarket/textures/floor_orm.png", "sha256": zero_sha, "bytes": 100 }
                }
            ]),
        );
        obj.insert(
            "parts".into(),
            serde_json::json!([
                {
                    "name": "water-bottle-500ml",
                    "url": "/assets/buildings/supermarket/goods/drinks/water-bottle-500ml.glb",
                    "sha256": zero_sha,
                    "bytes": 2048,
                    "placements": [{ "pos": [5.0, 1.1, 22.8] }],
                    "textures": [
                        {
                            "material": "label-uv",
                            "albedo": { "url": "/assets/buildings/supermarket/goods/drinks/water-bottle-500ml_albedo.png", "sha256": zero_sha, "bytes": 100 },
                            "normal": { "url": "/assets/buildings/supermarket/goods/drinks/water-bottle-500ml_normal.png", "sha256": zero_sha, "bytes": 100 },
                            "orm": { "url": "/assets/buildings/supermarket/goods/drinks/water-bottle-500ml_orm.png", "sha256": zero_sha, "bytes": 100 },
                            "normal_strength": 0.75
                        }
                    ]
                }
            ]),
        );
        let manifest: Manifest =
            serde_json::from_value(raw).expect("Manifest must parse shell and part textures");
        assert_eq!(manifest.textures.len(), 1);
        assert_eq!(manifest.textures[0].material, "bay-floor-terrazzo");
        assert_eq!(manifest.textures[0].normal_strength, 1.0);
        assert_eq!(manifest.parts.len(), 1);
        assert_eq!(manifest.parts[0].textures.len(), 1);
        assert_eq!(manifest.parts[0].textures[0].material, "label-uv");
        assert!((manifest.parts[0].textures[0].normal_strength - 0.75).abs() < 1e-6);
    }

    #[test]
    fn uv0_packing_preserves_f16_coords_and_keeps_non_uv_parts_white() {
        let kit = KitLibrary::load().expect("load kit library");
        let mut materials = MaterialTable::new();

        let n_up = eo_assets::glb::pack_normal(Vec3::Y);
        let mat_uv = CookedMaterial {
            extension_maps: Vec::new(),
            extensions: Default::default(),
            name: "label-uv".into(),
            base_color: [1.0, 1.0, 1.0, 1.0],
            metallic: 0.0,
            roughness: 0.45,
            emissive: [0.0; 3],
            emissive_strength: 1.0,
            alpha_mode: AlphaMode::Opaque,
            alpha_cutoff: 0.5,
            double_sided: false,
        };
        let mat_pet = CookedMaterial {
            extension_maps: Vec::new(),
            extensions: Default::default(),
            name: "pet-clear".into(),
            base_color: [0.92, 0.97, 1.0, 0.26],
            metallic: 0.0,
            roughness: 0.06,
            emissive: [0.0; 3],
            emissive_strength: 1.0,
            alpha_mode: AlphaMode::Blend,
            alpha_cutoff: 0.5,
            double_sided: true,
        };
        let mat_kit = CookedMaterial {
            extension_maps: Vec::new(),
            extensions: Default::default(),
            name: "brick-running-bond@8d5342".into(),
            base_color: [1.0; 4],
            metallic: 0.0,
            roughness: 0.9,
            emissive: [0.0; 3],
            emissive_strength: 1.0,
            alpha_mode: AlphaMode::Opaque,
            alpha_cutoff: 0.5,
            double_sided: false,
        };
        let model = CookedModel {
            uv0: Vec::new(),
            uv1: Vec::new(),
            positions: vec![
                // part 0: label-uv (verts 0..3)
                [0.0, 0.0, 0.0],
                [0.1, 0.0, 0.0],
                [0.0, 0.2, 0.0],
                // part 1: pet-clear (verts 3..6)
                [0.0, 0.0, 0.1],
                [0.1, 0.0, 0.1],
                [0.0, 0.2, 0.1],
                // part 2: kit brick (verts 6..9)
                [0.0, 0.0, 0.2],
                [0.1, 0.0, 0.2],
                [0.0, 0.2, 0.2],
            ],
            normals: vec![n_up; 9],
            indices: vec![0, 1, 2, 3, 4, 5, 6, 7, 8],
            parts: vec![
                CookedPart {
                    material: 0,
                    first_index: 0,
                    index_count: 3,
                    min: [0.0, 0.0, 0.0],
                    max: [0.1, 0.2, 0.0],
                },
                CookedPart {
                    material: 1,
                    first_index: 3,
                    index_count: 3,
                    min: [0.0, 0.0, 0.1],
                    max: [0.1, 0.2, 0.1],
                },
                CookedPart {
                    material: 2,
                    first_index: 6,
                    index_count: 3,
                    min: [0.0, 0.0, 0.2],
                    max: [0.1, 0.2, 0.2],
                },
            ],
            materials: vec![mat_uv, mat_pet, mat_kit],
            min: [0.0, 0.0, 0.0],
            max: [0.1, 0.2, 0.2],
            primitives: 3,
            dropped_shadow_nodes: 0,
            dropped_shadow_triangles: 0,
            posed_parts: Vec::new(),
        };
        let uvs = vec![
            [0.125, 0.875],
            [10.0, 4.5],
            [0.0, 1.0],
            [0.25, 0.25],
            [0.5, 0.5],
            [0.75, 0.75],
            [0.3, 0.4],
            [0.5, 0.6],
            [0.7, 0.8],
        ];

        // Resolve textured UV0 material directly + non-textured blend/kit materials via helper.
        let uv_mat_id = materials.named(
            "bay-market-uv/bottle/label-uv",
            GpuMaterial {
                base: [1.0, 1.0, 1.0, 1.0],
                emissive: [0.0; 4],
                params: [0.45, 0.0, 0.85, 1.0],
                layer: 0,
                flags: F_UV0_MAPS,
                rough_flatten: 0.0,
                thin_absorption: 0.0,
            },
        );
        let pet_mat_id = materials.named(
            "bay-market-glass/bottle/pet-clear",
            GpuMaterial {
                base: [0.92, 0.97, 1.0, 0.26],
                emissive: [0.0; 4],
                params: [0.06, 0.0, 0.0, 0.0],
                layer: -1,
                flags: F_BLEND | F_GLASS,
                rough_flatten: 0.0,
                thin_absorption: 0.0,
            },
        );
        let kit_mat_id = materials.resolve(&kit, &model.materials[2]);
        let resolved = vec![uv_mat_id, pet_mat_id, kit_mat_id];

        validate_uv0_for_part("bottle", &model, &uvs, &resolved, &materials)
            .expect("valid f16 UV0 coords must pass");

        let sm = test_supermarket_with_parts(
            vec![LoadedModularPart {
                name: "bottle".into(),
                model,
                uv: Some(uvs.clone()),
                materials: resolved,
                placements: vec![PartPlacement {
                    pos: [12.0, 1.0, 22.8],
                    yaw_deg: 0.0,
                    scale: [1.0, 1.0, 1.0],
                }],
            }],
            &mut materials,
            &kit,
        );

        let mut scene = empty_scene();
        let _ = sm.append(&mut scene, &materials);
        // 3 objects from shell + left/right doors, then 3 objects from the bottle part
        let uv_obj = &scene.objects[3];
        let pet_obj = &scene.objects[4];
        let kit_obj = &scene.objects[5];

        assert_eq!(uv_obj.kind & BLEND_BIT, 0);
        assert_ne!(pet_obj.kind & BLEND_BIT, 0, "pet-clear must have BLEND_BIT");
        assert_eq!(kit_obj.kind & BLEND_BIT, 0);

        let base = uv_obj.base_vertex as usize;
        for (i, expected_uv) in uvs[0..3].iter().enumerate() {
            let word = scene.vertices[base + i].color;
            let got_u = eo_farshore::half::f16::from_bits((word & 0xffff) as u16).to_f32();
            let got_v = eo_farshore::half::f16::from_bits((word >> 16) as u16).to_f32();
            assert!(
                (got_u - expected_uv[0]).abs() < 1e-3 && (got_v - expected_uv[1]).abs() < 1e-3,
                "vertex {i} f16 UV mismatch: got [{got_u}, {got_v}], expected {expected_uv:?}"
            );
        }
        for i in 3..9 {
            assert_eq!(
                scene.vertices[base + i].color,
                0xffff_ffff,
                "non-UV0 vertex {i} must keep pure white vertex colour"
            );
        }
    }

    #[test]
    fn bind_texture_layers_rebases_alongside_rock_and_house_scan_bind() {
        let mut table = MaterialTable::new();
        table.layers = vec!["kit-a".into(), "kit-b".into()];

        // Simulated coastal rock layer right after the 2 kit layers (layer 2).
        let rock = table.named(
            eo_render::seabed::rock_maps::NAME,
            GpuMaterial {
                layer: 2,
                ..GpuMaterial::vertex_colour()
            },
        );
        // 3 Bay Market UV0 materials (relative layers 0..3) + 1 untextured glass (-1).
        let sm0 = table.named(
            "bay-market-uv/shell/bay-floor-terrazzo",
            GpuMaterial {
                layer: 0,
                flags: F_UV0_MAPS,
                ..GpuMaterial::vertex_colour()
            },
        );
        let sm1 = table.named(
            "bay-market-uv/water-bottle-500ml/label-uv",
            GpuMaterial {
                layer: 1,
                flags: F_UV0_MAPS,
                ..GpuMaterial::vertex_colour()
            },
        );
        let sm2 = table.named(
            "bay-market-uv/sparkling-glass-750ml/glass-uv",
            GpuMaterial {
                layer: 2,
                flags: F_UV0_MAPS | F_BLEND | F_GLASS,
                ..GpuMaterial::vertex_colour()
            },
        );
        let sm_glass = table.named(
            "bay-market-glass/water-bottle-500ml/pet-clear",
            GpuMaterial {
                layer: -1,
                flags: F_BLEND | F_GLASS,
                ..GpuMaterial::vertex_colour()
            },
        );
        // 21 Beaver Street house materials (relative layers 0..6, end-of-array preserved).
        let house_scan = table.named(
            "21-beaver-scan/limewash",
            GpuMaterial {
                layer: 0,
                ..GpuMaterial::vertex_colour()
            },
        );
        let house_fitted = table.named(
            "21-beaver-fitted/Oak",
            GpuMaterial {
                layer: 3,
                thin_absorption: 1.0,
                params: [0.0, 0.0, 0.0, 4.0],
                ..GpuMaterial::vertex_colour()
            },
        );
        let house_unmapped = table.named(
            "21-beaver-fitted/Cord",
            GpuMaterial {
                layer: -1,
                ..GpuMaterial::vertex_colour()
            },
        );

        let kit_count = table.layers.len();
        let rock_count = 1usize;
        let sm_count = 3usize;
        Supermarket::bind_texture_layers(&mut table, kit_count + rock_count);
        crate::house::Scan::bind(&mut table, rock_count + sm_count);

        // Layout: [0..2 kit] [2 rock] [3..6 supermarket] [6..12 house]
        assert_eq!(table.gpu[rock as usize].layer, 2);
        assert_eq!(table.gpu[sm0 as usize].layer, 3);
        assert_eq!(table.gpu[sm1 as usize].layer, 4);
        assert_eq!(table.gpu[sm2 as usize].layer, 5);
        assert_eq!(table.gpu[sm_glass as usize].layer, -1);
        assert_eq!(table.gpu[house_scan as usize].layer, 6);
        assert_eq!(table.gpu[house_fitted as usize].layer, 9);
        assert_eq!(table.gpu[house_fitted as usize].params[3], 10.0);
        assert_eq!(table.gpu[house_unmapped as usize].layer, -1);
    }

    #[test]
    fn resolve_model_materials_loads_512_rgba8_pngs_deduplicates_and_rejects_bad_size() {
        fn write_test_png(path: &Path, width: u32, height: u32, rgba: [u8; 4]) -> AssetRef {
            if let Some(parent) = path.parent() {
                std::fs::create_dir_all(parent).expect("create temp png dir");
            }
            let mut png_bytes = Vec::new();
            {
                let mut enc = png::Encoder::new(&mut png_bytes, width, height);
                enc.set_color(png::ColorType::Rgba);
                enc.set_depth(png::BitDepth::Eight);
                let mut writer = enc.write_header().expect("png header");
                let mut data = Vec::with_capacity((width * height * 4) as usize);
                for _ in 0..(width * height) {
                    data.extend_from_slice(&rgba);
                }
                writer.write_image_data(&data).expect("png pixels");
            }
            std::fs::write(path, &png_bytes).expect("write test png");
            let sha256 = eo_assets::glb::sha256_hex(&png_bytes);
            let bytes = png_bytes.len() as u64;
            AssetRef {
                url: format!("/{}", path.file_name().unwrap().to_string_lossy()),
                sha256,
                bytes,
                storey: None,
            }
        }

        let tmp_root = std::env::temp_dir().join(format!(
            "eo-supermarket-uv0-test-{}",
            std::process::id()
        ));
        let public_dir = tmp_root.join("public");
        let _ = std::fs::remove_dir_all(&tmp_root);
        std::fs::create_dir_all(&public_dir).expect("create temp public dir");

        let alb_ref = write_test_png(&public_dir.join("alb.png"), 512, 512, [210, 120, 60, 255]);
        let nrm_ref = write_test_png(&public_dir.join("nrm.png"), 512, 512, [128, 128, 255, 255]);
        let orm_ref = write_test_png(&public_dir.join("orm.png"), 512, 512, [255, 110, 10, 255]);
        let bad_ref = write_test_png(&public_dir.join("bad.png"), 64, 64, [255, 255, 255, 255]);

        let model = CookedModel {
            uv0: Vec::new(),
            uv1: Vec::new(),
            materials: vec![
                CookedMaterial {
                    extension_maps: Vec::new(),
                    extensions: Default::default(),
                    name: "label-uv".into(),
                    base_color: [1.0, 1.0, 1.0, 1.0],
                    metallic: 0.0,
                    roughness: 0.5,
                    emissive: [0.0; 3],
                    emissive_strength: 1.0,
                    alpha_mode: AlphaMode::Opaque,
                    alpha_cutoff: 0.5,
                    double_sided: false,
                },
                CookedMaterial {
                    extension_maps: Vec::new(),
                    extensions: Default::default(),
                    name: "cap-uv".into(),
                    base_color: [1.0, 1.0, 1.0, 1.0],
                    metallic: 0.0,
                    roughness: 0.35,
                    emissive: [0.0; 3],
                    emissive_strength: 1.0,
                    alpha_mode: AlphaMode::Opaque,
                    alpha_cutoff: 0.5,
                    double_sided: false,
                },
                CookedMaterial {
                    extension_maps: Vec::new(),
                    extensions: Default::default(),
                    name: "pet-clear".into(),
                    base_color: [0.92, 0.97, 1.0, 0.26],
                    metallic: 0.0,
                    roughness: 0.06,
                    emissive: [0.0; 3],
                    emissive_strength: 1.0,
                    alpha_mode: AlphaMode::Blend,
                    alpha_cutoff: 0.5,
                    double_sided: true,
                },
            ],
            ..Default::default()
        };

        let specs = vec![
            PartTextureSpec {
                material: "label-uv".into(),
                albedo: alb_ref.clone(),
                normal: nrm_ref.clone(),
                orm: orm_ref.clone(),
                normal_strength: 1.0,
            },
            PartTextureSpec {
                material: "cap-uv".into(),
                albedo: alb_ref.clone(),
                normal: nrm_ref.clone(),
                orm: orm_ref.clone(),
                normal_strength: 0.8,
            },
        ];

        let kit = KitLibrary::load().expect("load kit library");
        let mut table = MaterialTable::new();
        let mut maps = Vec::new();
        let mut cache = HashMap::new();
        let resolved = resolve_model_materials(
            "water-bottle-500ml",
            &model,
            &specs,
            &tmp_root,
            &kit,
            &mut table,
            &mut maps,
            &mut cache,
        )
        .expect("resolve valid 512x512 RGBA8 UV0 materials");

        // Shared atlas between label-uv & cap-uv deduplicates to 1 BakedMaps layer!
        assert_eq!(maps.len(), 1);
        assert_eq!(maps[0].res, 512);
        assert_eq!(maps[0].metres_per_tile, 1.0);
        assert_eq!(maps[0].albedo.len(), 512 * 512 * 4);
        assert_eq!(&maps[0].albedo[0..4], &[210, 120, 60, 255]);
        assert_eq!(&maps[0].normal[0..4], &[128, 128, 255, 255]);
        assert_eq!(&maps[0].orm[0..4], &[255, 110, 10, 255]);

        let label_gpu = table.gpu[resolved[0] as usize];
        let cap_gpu = table.gpu[resolved[1] as usize];
        let pet_gpu = table.gpu[resolved[2] as usize];
        assert_eq!(label_gpu.flags, F_UV0_MAPS);
        assert_eq!(label_gpu.layer, 0);
        assert_eq!(label_gpu.rough_flatten, 0.0);
        assert_eq!(label_gpu.params, [0.5, 0.0, 1.0, 1.0]);
        assert_eq!(cap_gpu.flags, F_UV0_MAPS);
        assert_eq!(cap_gpu.layer, 0);
        assert_eq!(cap_gpu.params, [0.35, 0.0, 0.8, 1.0]);
        assert_eq!(pet_gpu.flags, F_BLEND | F_GLASS);
        assert_eq!(pet_gpu.layer, -1);

        // Wrong resolution (64x64) must fail validation cleanly.
        let bad_specs = vec![PartTextureSpec {
            material: "label-uv".into(),
            albedo: bad_ref,
            normal: nrm_ref,
            orm: orm_ref,
            normal_strength: 1.0,
        }];
        let mut table2 = MaterialTable::new();
        let mut maps2 = Vec::new();
        let mut cache2 = HashMap::new();
        assert!(
            resolve_model_materials(
                "bad-part",
                &model,
                &bad_specs,
                &tmp_root,
                &kit,
                &mut table2,
                &mut maps2,
                &mut cache2,
            )
            .is_err(),
            "64x64 PNG must be rejected"
        );

        let _ = std::fs::remove_dir_all(&tmp_root);
    }
}


impl Supermarket {
    /// The slots are shopper standing positions. Anchor the hint on the shelf face.
    pub fn nearby_shelf(&self, feet: DVec3, index: usize) -> Option<(&str, DVec3)> {
        let slot = self.layout.shelf_slots.get(index)?;
        let at = slot.pos + DVec3::new(slot.facing.x * 0.55, 1.15, slot.facing.y * 0.55);
        (self.contains_feet(feet) && (feet + DVec3::Y * 1.1).distance(at) <= 1.45).then_some((&slot.zone, at))
    }

    pub fn offer_shelves(&self, feet: DVec3, focus: &mut crate::interaction::Focus) {
        use crate::interaction::{Hint, Target};
        if !self.contains_feet(feet) { return; }
        for i in 0..self.layout.shelf_slots.len() {
            if let Some((_, at)) = self.nearby_shelf(feet, i) {
                focus.offer(Target::Shelf(i), at, Hint::Discover, || "Inspect shelf".into());
            }
        }
    }
}
