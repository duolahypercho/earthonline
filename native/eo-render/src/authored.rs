//! The game's Blender-built buildings in the GPU-driven renderer: materials,
//! LOD groups, reserved GPU space, and the background loader that streams
//! the models in around the camera.
//!
//! Startup (fast, no GLB binary is read): every manifest entry is matched to
//! its record in the merged city, placed (eo_assets::placement), and its GLB's
//! JSON header is read for vertex/index/part counts and materials. Each
//! building gets an LOD group, a reserved range of the shared vertex, index
//! and object buffers, and its materials resolve into the one material table.
//! The footprint of each placed building becomes its far stand-in.
//!
//! Streaming: worker threads take the nearest pending building to the
//! camera, load its model (binary cache, or verified GLB + cook), transform it
//! to world space and hand it to the render thread, which writes it into its
//! reserved range and flips the group's `ready` flag. Until then the cull pass
//! keeps drawing the footprint.

use crate::scene::{BLEND_BIT, GpuObject, LOD_NEAR, NO_GROUP, ObjectKind, Vertex};
use anyhow::Result;
use bytemuck::{Pod, Zeroable};
use eo_assets::glb::{AlphaMode, CookedMaterial, GlbCounts, peek_header};
use eo_assets::kit::{KitLibrary, hex_to_linear};
use eo_assets::placement::{Placement, PlacementConstants, place};
use eo_assets::{AssetRef, BlenderBuilding, LoadSource};
use glam::{DVec2, Mat3, Mat4, Vec3};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::mpsc::{Receiver, Sender};
use std::sync::{Arc, Mutex};
use std::time::Instant;

/// Material flags (mirrored in draw.wgsl).
pub const F_VERTEX_COLOUR: u32 = 1;
pub const F_TEXTURED: u32 = 2;
pub const F_BLEND: u32 = 4;
pub const F_GLASS: u32 = 8;
pub const F_THIN_GLASS: u32 = 16;
/// the street surface material (draw.wgsl `street_surface`).
pub const F_STREET: u32 = 32;
pub const F_FRONT_DAYLIGHT: u32 = 64;
/// Source-lit house joinery. Bits 8–10 identify the corresponding baked finish.
pub const F_JOINERY_LIGHT: u32 = 128;
/// Registered diffuse light on the fitted entrance clay.
pub const F_STOOP_LIGHT: u32 = 1 << 18;
/// (`--uv0-maps`, `--supermarket`, `--park-aaa-assets`) Direct UV0-mapped PBR maps: albedo, normal
/// and ORM layers in the kit texture array, the vertex colour packing the f16 x 2 UV0 (draw.wgsl,
/// compiled in with `ShaderFeatures::uv0_maps`, `supermarket`, or `park_aaa`; auto-enabled at
/// runtime whenever any `F_UV0_MAPS` material is registered unless `--no-uv0-maps` is passed).
pub const F_UV0_MAPS: u32 = 1 << 19;
/// Outdoor printed faces. Bit 17 identifies the facade atlas only under F_TEXTURED,
/// which uses a separate material path from authored UV0 maps.
pub const F_UV0_SIGN: u32 = 1 << 17;
/// (`--park-aaa-assets`, `--uv0-maps`, `--gas-station`) Alpha-cutout discard for UV0-mapped glTF `AlphaMode::Mask`
/// foliage/perforated props (`base.a` carries `alpha_cutoff`).
pub const F_ALPHA_MASK: u32 = 1 << 20;
/// (`--gas-station`) Backlit / self-illuminated UV0-mapped graphics (LCD registers, CRIND/kiosk/EV
/// touchscreens, backlit menu & pylon lightboxes): multiplies `m.emissive.rgb` by sampled `s.albedo`
/// inside `// sf:UV0_MAPS+` so dark text/bezels stay black while bright UI glows crisply day & night.
pub const F_UV0_EMISSIVE: u32 = 1 << 21;
/// (`--gas-station`) Wet glossy car-wash concrete floor and ceramic dado walls: bypasses the dry
/// flat-roof roughness clamp and adds standing water-film puddle specular contrast (`// sf:SUPERMARKET+`).
pub const F_WET_SURFACE: u32 = 1 << 22;
/// (`--gas-station`) Horizontal glossy machinery/metal/solar tops (`brushed-stainless`, `diamond-plate`,
/// `enamel-metal`, `solar-panel`): bypasses the dry tar-roof roughness clamp (`// sf:SUPERMARKET+`).
pub const F_NO_ROOF_CLAMP: u32 = 1 << 23;
/// A lamp's own glowing face, its emission a true luminance (a material named `...:nits`, its
/// glTF emissive strength in cd/m2): the draw shader brings it onto the lamps' scale at night, and
/// no traced ray counts it, as the lamp's light comes from its own `GpuShopLight`.
pub const F_TRUE_NITS: u32 = 1 << 25;
/// (`--listed-lamps-once`, lamps_once.rs) A glowing face on which a lamp of the list lies.
pub const F_LISTED_LAMP: u32 = 1 << 31;
/// (`--listed-lamps-once` 2) A lamp face of which the list's lamp is made at load.
pub const F_ADDED_LAMP: u32 = 1 << 26;
/// Playable house material routed to `CITY_SPECIAL` (`cull.wgsl::city_class`) so
/// `CITY_GENERAL` can compile out `SF_HOUSE` and `HOUSE_VARYINGS` for all other buildings.
pub const F_HOUSE_SPECIAL: u32 = 1 << 24;
/// Opaque subway-station material routed to `CITY_SPECIAL` (`cull.wgsl::city_class`) so
/// `CITY_GENERAL` can compile out the station's multi-material texture/sign shader while
/// keeping `F_UV0_MAPS` and city buildings/landmarks inside Apple AGX's compiler budget.
/// Reuses bit 24 (`CC_F_HOUSE_MASK` is inspected solely by `cull.wgsl::city_class`).
pub const F_STATION_SPECIAL: u32 = F_HOUSE_SPECIAL;

/// Extract the trailing semantic `:tag` suffix from a glTF material name
/// (stripping any `@rrggbb` tint suffix, e.g. `window:glass@d8ecf4` -> `"glass"`).
pub fn semantic_material_tag(name: &str) -> Option<&str> {
    eo_assets::material_tags::trailing_tag(name)
}

fn uv0_sign_flags(flags: u32, name: &str) -> u32 {
    if flags & F_UV0_MAPS != 0 && semantic_material_tag(name) == Some("outdoor-sign") {
        flags | F_UV0_SIGN
    } else {
        flags
    }
}

/// True when a glTF material should bind the global glass shader (`F_GLASS`):
/// either via an explicit glass semantic tag (`:glass`, `:clear-glass`,
/// `:frosted-glass`, `:emissive-glass`, `:lamp-glass`, `:glass-block`), or
/// `AlphaMode::Blend` with a glazing name (`glass`, `polycarb`, `acrylic`,
/// `globe`, `dome`, `lens`).
pub fn is_glass_material_name(name: &str, alpha_mode: AlphaMode) -> bool {
    eo_assets::material_tags::is_glass_material_name(name, alpha_mode)
}

/// True when a glTF material carries an explicit bare-metallic semantic tag
/// (`:metallic`, `:metal`, `:bare-metal`, `:chrome`, `:stainless`, `:brass`,
/// `:copper`, `:bronze`, `:zinc`, `:aluminum`, `:aluminium`).
/// Excludes `:painted-metal` and `:rusted-metal`, whose outer layer is dielectric.
pub fn is_bare_metallic_tag(name: &str) -> bool {
    crate::finish::is_brushed(name) || eo_assets::material_tags::is_bare_metallic_tag(name)
}

/// One material (64 bytes, std430).
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable, PartialEq)]
pub struct GpuMaterial {
    /// Linear RGB multiplier (kit tint, or the glTF base colour) and opacity.
    pub base: [f32; 4],
    /// Linear emissive RGB (factor x strength). W holds coat weight or the glTF extension index.
    pub emissive: [f32; 4],
    /// Roughness, metalness, normal strength (or negative IOR for
    /// uncoated thin kit glass), 1 / metres per texture repeat.
    pub params: [f32; 4],
    /// Texture array layer of the kit maps (-1: none).
    pub layer: i32,
    pub flags: u32,
    /// Mix of sampled roughness toward `params.x` (kit `roughFlatten`).
    pub rough_flatten: f32,
    /// Thin glazing absorption (kit `thinAbsorption`), or an opaque `finish::Finish` code.
    pub thin_absorption: f32,
}

/// Opaque UV0 material profile, separate from the weathering and brushed
/// finish codes. Keep the exact mask flags used by camera visibility.
pub(crate) const APERTURE_PROFILE: f32 = -192.0;

impl GpuMaterial {
    /// A perforated sheet has physical holes even when several repeats
    /// fall within one sun texel. Foliage keeps its filtered alpha.
    pub fn mark_perforated_sheet(&mut self) -> bool {
        if self.flags != (F_UV0_MAPS | F_ALPHA_MASK) || self.layer < 0
            || self.emissive[3] < 0. || !(self.base[3] > 0. && self.base[3] <= 1.)
            || (self.thin_absorption != 0. && self.thin_absorption != APERTURE_PROFILE)
        {
            return false;
        }
        self.thin_absorption = APERTURE_PROFILE;
        true
    }

    pub fn vertex_colour() -> Self {
        Self {
            base: [1.0, 1.0, 1.0, 1.0],
            emissive: [0.0; 4],
            params: [0.9, 0.0, 0.0, 0.0],
            layer: -1,
            flags: F_VERTEX_COLOUR,
            rough_flatten: 0.0,
            thin_absorption: 0.0,
        }
    }
    pub fn is_blend(&self) -> bool {
        self.flags & F_BLEND != 0
    }

    /// Only the UV0 branch of the draw shader interprets bit 20 as a
    /// cutout. Kit glass stores a four-bit transmittance starting there.
    pub(crate) fn uses_uv0_cutout(&self) -> bool {
        let mask = F_UV0_MAPS | F_ALPHA_MASK;
        self.flags & mask == mask
    }
}

/// The one table of an interior's lit faces, cd/m2, by material name: what the eye and the rays
/// read alike. The models' own factors are a look (0.4 to 7 units, thousands of cd/m2 and
/// more in the lamps' unit). None: not an interior lit face by its name.
pub fn lit_face_nits(name: &str) -> Option<f32> {
    Some(match name {
        // ceiling troughs' diffusers, bulkheads and bare downlights
        "tube0" | "tube1" => 2500.0,
        "tunnel_lamp" | "led_task_white" | "led_warm_downlight" => 3000.0,
        // screens
        "tvm_screen" | "tvm_graphics_emit" | "faregate_emit" | "elevator_emit" | "street_pavilion_emit" | "sign_booth_monitor" | "ui_amber" | "ui_cyan" => 350.0,
        // backlit sign boxes and LED boards
        "sign_face" => 250.0,
        "sign_led_bart" | "sign_led_muni" | "arrow_go" => 300.0,
        n if n.starts_with("sign_exit") => 100.0,
        // indicator lamps and light strips
        "led" | "indicator" | "led_cyan_glow" | "led_beacon_green" | "led_green_bar" => 200.0,
        "led_button_halo" | "led_button_emerg" | "call_up_glow" | "call_dn_glow" | "status_led" | "fire_jewel" => 100.0,
        _ => return None,
    })
}

/// (`--true-sources` under `--interior-light`) `rgb` at its face's published luminance.
pub fn at_face_level(name: &str, rgb: [f32; 3]) -> [f32; 3] {
    let luminance = 0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2];
    match lit_face_nits(name) {
        Some(nits) if luminance > 0.0 => rgb.map(|c| c * nits * crate::room_base::units_per_nit() / luminance),
        _ => rgb,
    }
}

/// (`--true-sources`) Model materials with emission that are no lamp, sign or screen: drums of
/// chemicals, a painted portal legend, a sprinkler's red glass, a strobe with no alarm.
pub fn glows_by_mistake(name: &str) -> bool {
    name.starts_with("gas-chem-drum") || matches!(name, "portal_signage" | "ruby_bulb" | "strobe_lens")
}

/// Only explicit UV0 height charts can supply displacement in metres.
#[derive(Clone, Copy, Debug, Default)]
pub struct DisplacementStats {
    pub requested: bool,
    pub tagged_assets: u32,
    pub diced_assets: u32,
    pub projected_charts: u32,
    pub projected_missing: u32,
    pub adaptive_charts: u32,
    pub adaptive_patches: u32,
    pub placed: u32,
    pub placed_triangles: u64,
    pub clustered: u32,
}

#[derive(Default)]
struct HeightCharts {
    per_asset: u32,
    remaining: u32,
    projected: bool,
    projected_charts: u32,
    projected_missing: u32,
    tagged: u32,
    rows: Vec<u32>,
}

/// Every material the static world and the models draw, and the kit map
/// sources (texture array layers) they sample.
pub struct MaterialTable {
    pub gpu: Vec<GpuMaterial>,
    pub names: Vec<String>,
    by_key: HashMap<String, u32>,
    /// Kit material whose bake is layer i of the texture arrays.
    pub layers: Vec<String>,
    layer_of: HashMap<String, i32>,
    pub kit_materials: usize,
    pub factor_materials: usize,
    /// Material ID and dielectric index for each uncoated kit sheet.
    sheet_indices: Vec<(u32, f32)>,
    pub gltf_maps: eo_assets::extension_atlas::Atlas,
    // Only models with two UV sets need an indirection in the 20-byte vertex.
    uv_pair_ids: HashMap<[u32; 4], u32>,
    pub gltf_factors_only: bool,
    pub gltf_materials: bool,
    pub gltf_transmission: bool,
    height_charts: HeightCharts,
    pub(crate) projected_sources: Option<crate::cluster_geometry::submission::displacement::evidence::Sources>,
    /// Kit materials the JS draws from a map set this port bakes differently
    /// (a borrowed interior bake, or the scanned facade atlas): name -> why.
    pub deviations: Vec<(String, String)>,
}

impl MaterialTable {
    pub fn new() -> Self {
        Self {
            gpu: vec![GpuMaterial::vertex_colour()],
            names: vec!["vertex-colour".into()],
            by_key: HashMap::new(),
            layers: vec![],
            layer_of: HashMap::new(),
            kit_materials: 0,
            factor_materials: 0,
            sheet_indices: Vec::new(),
            gltf_maps: Default::default(),
            uv_pair_ids: HashMap::new(),
            gltf_factors_only: false,
            gltf_materials: false,
            gltf_transmission: false,
            height_charts: HeightCharts::default(),
            projected_sources: None,
            deviations: vec![],
        }
    }

    /// Set the geometry limits before loading verified static libraries.
    pub fn enable_height_charts(&mut self, per_asset: u32, total: u32) {
        self.height_charts.per_asset = per_asset;
        self.height_charts.remaining = total;
    }

    /// Match the launch that loads scanned park materials.
    pub fn enable_projected_height(&mut self) {
        self.height_charts.projected = true;
    }

    pub(crate) fn projected_budget(&mut self) -> Option<u32> {
        let h = &mut self.height_charts;
        if !h.projected || h.per_asset == 0 { return None; }
        h.tagged += 1;
        Some(h.per_asset.min(h.remaining))
    }

    pub(crate) fn projected_missing(&mut self) {
        self.height_charts.projected_missing += 1;
    }

    pub(crate) fn register_projected(&mut self, original: u32, triangles: u32) -> u32 {
        let mut row = self.gpu[original as usize];
        row.layer = crate::park_pbr4k::GEOMETRIC_HEIGHT;
        let id = self.push(format!("{}|geometry-height-{original}", self.names[original as usize]), row);
        self.height_charts.remaining -= triangles;
        self.height_charts.projected_charts += 1;
        self.height_charts.rows.push(id);
        id
    }

    pub(crate) fn is_height_chart(&self, id: u32) -> bool {
        self.height_charts.rows.binary_search(&id).is_ok()
            && self.gpu.get(id as usize).is_some_and(|m| {
                (m.params[3] == 0. && m.flags & F_UV0_MAPS != 0)
                    || crate::cluster_geometry::submission::displacement::projected::owns(m)
            })
    }

    pub fn displacement_stats(&self, objects: &[GpuObject], clustered: &[u32]) -> DisplacementStats {
        let h = &self.height_charts;
        let mut stats = DisplacementStats {
            requested: h.per_asset != 0,
            tagged_assets: h.tagged,
            diced_assets: h.rows.len() as u32,
            projected_charts: h.projected_charts,
            projected_missing: h.projected_missing,
            ..Default::default()
        };
        if !h.rows.is_empty() {
            let displaced = |o: &GpuObject| o.copy == 0 && o.index_count != 0
                && (o.kind == ObjectKind::Model as u32 || o.kind == ObjectKind::Landmark as u32)
                && h.rows.binary_search(&o.material).is_ok();
            for object in objects.iter().filter(|o| displaced(o)) {
                stats.placed += 1;
                stats.placed_triangles += u64::from(object.index_count / 3);
            }
            stats.clustered = clustered.iter().filter(|&&i| objects.get(i as usize).is_some_and(displaced)).count() as u32;
        }
        stats
    }

    /// the street surface material, added once; its index.
    pub fn street(&mut self) -> u32 {
        if let Some(&i) = self.by_key.get("street-surface") {
            return i;
        }
        let i = self.gpu.len() as u32;
        self.gpu.push(crate::street::street_material());
        self.names.push("street-surface".into());
        self.by_key.insert("street-surface".into(), i);
        i
    }

    /// a material under its own key, added once; its index.
    pub fn named(&mut self, key: &str, g: GpuMaterial) -> u32 {
        if let Some(&i) = self.by_key.get(key) {
            return i;
        }
        self.push(key.to_string(), g)
    }

    /// Keep the common 64-byte material stride and the texture layer intact.
    /// The two extra rows are addressed from the parent, never by geometry.
    pub fn gltf(&mut self, key: &str, mut g: GpuMaterial, m: &CookedMaterial) -> u32 {
        g.flags = uv0_sign_flags(g.flags, &m.name);
        if crate::true_sources::on() && glows_by_mistake(&m.name) {
            g.emissive[..3].fill(0.0);
        }
        if crate::true_sources::on() && crate::room_base::asked() {
            let lit = at_face_level(&m.name, [g.emissive[0], g.emissive[1], g.emissive[2]]);
            g.emissive[..3].copy_from_slice(&lit);
        }
        if !self.gltf_materials || (m.extensions == Default::default() && (self.gltf_factors_only || m.extension_maps.is_empty())) {
            return self.named(key, g);
        }
        let mut descriptors = if self.gltf_factors_only { Vec::new() } else { self.gltf_maps.descriptors(&m.extension_maps) };
        let height = if m.alpha_mode == AlphaMode::Opaque && g.flags & (F_GLASS | F_BLEND | F_ALPHA_MASK) == 0 && m.extensions.optics[1] == 0. {
            eo_assets::extension_atlas::set_height(&mut descriptors, eo_assets::material_tags::height_depth_m(&m.name))
        } else { 0 };
        descriptors.extend(m.extensions.scatter_row());
        let key = format!("{key}|{:?}|{descriptors:?}|{:?}", m.extensions, bytemuck::bytes_of(&g));
        if let Some(&id) = self.by_key.get(&key) { return id; }
        let first = self.gpu.len();
        // A packed ORM map commonly uses metallicFactor = 1 even when
        // individual texels are fully dielectric.
        let metallic_map = !self.gltf_factors_only && m.extension_maps.iter().any(|map| {
            map.kind == eo_assets::material_extensions::MapKind::MetallicRoughness
        });
        if self.gltf_transmission && m.extensions.optics[1] > 0. && (m.metallic < 1. || metallic_map) {
            g.flags |= F_BLEND | F_GLASS;
        }
        if m.alpha_mode == AlphaMode::Mask && descriptors.iter().any(|d| d.b[3] == 14.) {
            g.base[3] = m.base_color[3];
        }
        let mut rows = m.extensions.rows();
        // Preserve the fallback clearcoat for glass authored by the building kit.
        rows[0].layer = -1 - (g.emissive[3].clamp(0., 1.) * 65535.).round() as i32;
        rows[1].layer = -1 - descriptors.len() as i32;
        rows[1].flags = height;
        for row in rows.into_iter().chain(descriptors) {
            self.gpu.push(bytemuck::cast(row));
            self.names.push(String::new());
        }
        g.emissive[3] = -(first as f32 + 1.);
        self.push(key, g)
    }

    /// Includes materials with projected kit layers and a separate UV0 extension.
    pub fn uses_gltf_uv0(&self, index: usize) -> bool {
        let link = self.gpu[index].emissive[3];
        link < 0. && self.gpu[-link as usize].layer < -1 && self.gpu[-link as usize + 1].emissive[3] != 21.
    }

    /// Intern pairs before the immutable material buffer is created. The common
    /// single-set path still packs the UV directly into the vertex colour.
    pub fn register_gltf_uvs(&mut self, model: &eo_assets::CookedModel) -> Result<()> {
        if !self.gltf_materials || self.gltf_factors_only || model.uv1.is_empty() { return Ok(()); }
        anyhow::ensure!(model.uv1.len() == model.positions.len() &&
            (model.uv0.is_empty() || model.uv0.len() == model.positions.len()), "incomplete glTF UV sets");
        for (i, &[u, v]) in model.uv1.iter().enumerate() {
            let [s, t] = model.uv0.get(i).copied().unwrap_or([0.; 2]);
            let pair = [s, t, u, v];
            let next = self.gltf_maps.uv_pairs.len();
            anyhow::ensure!(next < 1 << 26, "glTF UV pair index exceeds 26 bits");
            self.uv_pair_ids.entry(pair.map(f32::to_bits)).or_insert_with(|| {
                self.gltf_maps.uv_pairs.push(pair);
                next as u32
            });
        }
        Ok(())
    }

    pub fn packed_gltf_uv(&self, model: &eo_assets::CookedModel, i: usize) -> u32 {
        let [s, t] = model.uv0.get(i).copied().unwrap_or([0.; 2]);
        if let Some(&[u, v]) = model.uv1.get(i) {
            // Reserve the high half's positive infinity / NaN range for pair IDs.
            0x7c00_0000 | self.uv_pair_ids[&[s, t, u, v].map(f32::to_bits)]
        } else {
            pack_uv0_f16([s, t].map(|x| x.clamp(-65504., 65504.)))
        }
    }

    fn layer(&mut self, source: &str) -> i32 {
        if let Some(&l) = self.layer_of.get(source) {
            return l;
        }
        let l = self.layers.len() as i32;
        self.layers.push(source.to_string());
        self.layer_of.insert(source.to_string(), l);
        l
    }

    /// Profile only the upload copy, after ray-query capability and the real
    /// render target are known. Registrations and cached source bytes never
    /// depend on a launch switch. Streamed geometry reuses these material IDs.
    pub fn profiles_for_upload<'a>(
        &self, materials: &'a [GpuMaterial], features: crate::look::ShaderFeatures,
        ray_query: bool, samples: u32, debug_ids: bool,
    ) -> std::borrow::Cow<'a, [GpuMaterial]> {
        let mut rows = if features.physical_materials {
            std::borrow::Cow::Owned(crate::finish::with_profiles(materials, &self.names))
        } else {
            std::borrow::Cow::Borrowed(materials)
        };
        if crate::rt_reflect::thin_sheet_unavailable(features, ray_query, samples, debug_ids).is_none() {
            for &(id, ior) in &self.sheet_indices {
                let Some(g) = rows.get(id as usize) else { continue };
                // The planar normal map is disabled on kit glass in raster
                // and ray shaders. Do not repurpose the lane on a changed
                // row, a coated pane, a scan or a glTF extension record.
                let sheet = F_TEXTURED | F_GLASS | F_THIN_GLASS | F_BLEND;
                if g.flags & sheet == sheet && g.flags & (F_UV0_MAPS | F_ALPHA_MASK) == 0
                    && g.base[3] == 1. && g.emissive[3] == 0. && g.params[1] == 0. && g.params[2] == 0.
                    && (0.0..=1.0).contains(&g.thin_absorption)
                {
                    rows.to_mut()[id as usize].params[2] = -ior;
                }
            }
        }
        rows
    }

    /// The material index for a GLB material, adding it on first sight.
    /// Kit-named materials follow `build()` in kit/materials.js; any other
    /// keeps its glTF factors, as `dressScene` in blender/runtime.js does.
    pub fn resolve(&mut self, kit: &KitLibrary, m: &CookedMaterial) -> u32 {
        if let Some(name) = kit.kit_name(&m.name) {
            if let Some(&i) = self.by_key.get(&m.name).filter(|_| !self.gltf_materials || (m.extensions == Default::default() && (self.gltf_factors_only || m.extension_maps.is_empty()))) {
                return i;
            }
            let spec = &kit.specs[name];
            // `paint` (the @rrggbb a Blender build wrote) times the alias's baseTint.
            let paint = m.name.split('@').nth(1).and_then(hex_to_linear).unwrap_or([1.0; 3]);
            let base_tint = spec.base_tint.as_deref().and_then(hex_to_linear).unwrap_or([1.0; 3]);
            let mut tint = [paint[0] * base_tint[0], paint[1] * base_tint[1], paint[2] * base_tint[2]];
            let source = kit.map_source(name).to_string();
            let layer = self.layer(&source);
            if let Some(why) = spec.borrow.as_ref().map(|b| format!("JS borrows the interior library's '{b}' bake; this draws the kit spec's own bake"))
                .or(spec.atlas_id.as_ref().map(|a| format!("surfaces: draws the scanned facade atlas cell '{a}' (public/assets/facade-atlas-v2-*) as the JS does (facade: two offset taps under its noise mask on the directional face frame; the cell resampled to a 512 px kit layer)")))
            {
                if !self.deviations.iter().any(|d| d.0 == name) {
                    self.deviations.push((name.to_string(), why));
                }
            }
            // an atlas finish is `albedo x tint x paint / atlasMeanLinear`
            // (kit/materials.js build()), so its multiplier carries the division.
            if let Some(mean) = spec.atlas_mean_linear {
                tint = [tint[0] / mean[0].max(1e-3), tint[1] / mean[1].max(1e-3), tint[2] / mean[2].max(1e-3)];
            }
            let tile = spec.world_tile_m.filter(|t| *t > 0.0).unwrap_or(spec.metres_per_tile);
            let physical = spec.physical.as_ref();
            let transparent = physical.map(|p| p.transparent).unwrap_or(false);
            let opacity = if transparent { physical.map(|p| p.opacity).unwrap_or(1.0) } else { 1.0 };
            let mut flags = F_TEXTURED;
            let thin = spec.p.get("thinAbsorption").and_then(|v| v.as_f64());
            if spec.kind == "glass" {
                flags |= F_GLASS;
                let glass = spec.p.get("color").and_then(|c| c.as_str()).and_then(hex_to_linear).unwrap_or([1.0; 3]);
                tint = [glass[0] * tint[0], glass[1] * tint[1], glass[2] * tint[2]];
                if thin.is_some() {
                    flags |= F_THIN_GLASS;
                }
            }
            if transparent {
                flags |= F_BLEND;
            }
            // the finish's ageing class, detail spec and atlas taps.
            flags |= crate::facade::material_flags(name, spec.kind == "glass", spec.atlas_id.is_some());
            if spec.kind == "glass" && thin.is_none() {
                // the room behind kit glazing (NIGHT_INTERIOR_KIT_GLASS; thin glass draws none).
                flags |= crate::rooms::kit_glass_room(name) << crate::rooms::ROOM_SHIFT;
                // the pane's visible transmittance (rooms.rs `pane_transmittance`; none: as before).
                flags |= crate::rooms::pane_tv_flags(name);
            }
            let g = GpuMaterial {
                base: [tint[0] as f32, tint[1] as f32, tint[2] as f32, opacity as f32],
                // w = the glass's clearcoat (MeshPhysicalMaterial clearcoat layer).
                emissive: [0.0, 0.0, 0.0, if spec.kind == "glass" { physical.map(|p| p.clearcoat).unwrap_or(0.0) as f32 } else { 0.0 }],
                params: [
                    spec.rough as f32,
                    spec.metal as f32,
                    if spec.kind == "glass" { 0.0 } else { spec.normal_strength.unwrap_or(0.9) as f32 },
                    (1.0 / tile) as f32,
                ],
                layer,
                flags,
                rough_flatten: spec.rough_flatten.unwrap_or(0.0).clamp(0.0, 1.0) as f32,
                thin_absorption: thin.unwrap_or(0.0) as f32,
            };
            self.kit_materials += 1;
            let id = self.gltf(&m.name, g, m);
            if flags & F_THIN_GLASS != 0 && transparent && opacity == 1. && spec.metal == 0.
                && thin.is_some_and(|a| (0.0..=1.0).contains(&a))
                && m.extensions == Default::default() && m.extension_maps.is_empty()
                && let Some(ior) = physical.filter(|p| p.clearcoat == 0.).and_then(|p| p.ior)
                && (ior as f32).is_finite() && ior as f32 > 1.
            {
                self.sheet_indices.push((id, ior as f32));
            }
            return id;
        }
        let mut key = format!(
            "{}|{:?}|{}|{}|{:?}|{}|{:?}",
            m.name, m.base_color, m.metallic, m.roughness, m.emissive, m.emissive_strength, m.alpha_mode
        );
        // Two primitives can share every factor but have different masks.
        // Even adjacent f32 cutoffs can put them on opposite draw lists.
        if m.alpha_mode == AlphaMode::Mask {
            use std::fmt::Write;
            let cutoff = if m.alpha_cutoff == 0. { 0. } else { m.alpha_cutoff };
            write!(key, "|cutoff={:08x}", cutoff.to_bits()).unwrap();
        }
        if let Some(&i) = self.by_key.get(&key).filter(|_| !self.gltf_materials || (m.extensions == Default::default() && (self.gltf_factors_only || m.extension_maps.is_empty()))) {
            return i;
        }
        // Non-kit glass is made transparent by dressScene (`glass*` prefix) or tagged via `:glass`;
        // BLEND is the glTF's own alpha mode. Bind `F_GLASS` so `look_light.wgsl` applies Fresnel
        // clearcoat and glass reflections instead of flat alpha blending.
        let silver = crate::surface_optics::enabled() && eo_assets::material_tags::is_mirror(&m.name);
        let glass_tag = is_glass_material_name(&m.name, AlphaMode::Opaque);
        let blend = !silver && (m.alpha_mode == AlphaMode::Blend
            || m.name.starts_with("glass")
            || (glass_tag && m.base_color[3] < 0.99));
        let is_glass = !silver && (glass_tag
            || m.name.starts_with("glass")
            || is_glass_material_name(&m.name, m.alpha_mode));
        let metallic = if silver { 1.0 } else if is_bare_metallic_tag(&m.name) && m.metallic < 0.5 {
            0.85
        } else {
            m.metallic
        };
        // Equality passes the mask. A malformed threshold cannot establish
        // opaque coverage, so keep it on the ordinary transparent route.
        let cut_out = m.alpha_mode == AlphaMode::Mask
            && (!m.alpha_cutoff.is_finite() || m.alpha_cutoff < 0. || m.base_color[3] < m.alpha_cutoff);
        let s = m.emissive_strength;
        let mut flags = if blend || cut_out { F_BLEND } else { 0 };
        if is_glass {
            flags |= F_GLASS;
        }
        let g = GpuMaterial {
            base: [
                m.base_color[0],
                m.base_color[1],
                m.base_color[2],
                if cut_out { 0.0 } else if blend && m.alpha_mode != AlphaMode::Mask { m.base_color[3] } else { 1.0 },
            ],
            emissive: [m.emissive[0] * s, m.emissive[1] * s, m.emissive[2] * s, 0.0],
            params: [if silver { m.roughness.min(0.04) } else { m.roughness }, metallic, 0.0, 0.0],
            layer: -1,
            flags,
            rough_flatten: 0.0,
            thin_absorption: if is_glass && blend { 0.06 } else { 0.0 },
        };
        self.factor_materials += 1;
        self.gltf(&key, g, m)
    }

    /// Register every kit material (sorted by name) as one contiguous palette
    /// for the kit buildings, which pick their material per vertex (the
    /// vertex colour's alpha byte is the palette index). Returns the first
    /// material index and the names in palette order. Idempotent per name.
    pub fn register_kit_palette(&mut self, kit: &KitLibrary) -> (u32, Vec<String>) {
        let mut names: Vec<String> = kit.specs.keys().cloned().collect();
        names.sort();
        assert!(names.len() <= 255, "kit palette must fit a byte");
        let base = self.gpu.len() as u32;
        for name in &names {
            // A fresh entry per palette slot (even when a Blender model already
            // uses the name) so the palette is contiguous.
            let m = CookedMaterial {
                extension_maps: Vec::new(),
                extensions: Default::default(),
                name: name.clone(),
                base_color: [1.0; 4],
                metallic: 0.0,
                roughness: 1.0,
                emissive: [0.0; 3],
                emissive_strength: 1.0,
                alpha_mode: AlphaMode::Opaque,
                alpha_cutoff: 0.5,
                double_sided: true,
            };
            let before = self.by_key.remove(name);
            let at = self.resolve(kit, &m);
            // a painted wall finish draws on the neutral primer (eo_kit::wall_paint; off: as before).
            if let Some(l) = eo_kit::wall_paint::primer_lift(name) {
                let g = &mut self.gpu[at as usize];
                for k in 0..3 {
                    g.base[k] *= l[k];
                }
            }
            if let Some(prev) = before {
                self.by_key.insert(name.clone(), prev);
            }
        }
        // (`--house-cycles-pbr`) Append a dedicated smooth interior architectural plaster slot
        // at the end of the palette (never shifting existing 0..N-1 indices; omitted when off so
        // `house_cycles_pbr = false` stays bit-identical). Clones `scanned-painted-plaster`'s
        // base texture layer with exterior facade weathering/peeling stripped and smooth matte
        // roughness, binding via `cc0::kit_class("interior-smooth-plaster")`.
        if crate::enterable::house_cycles_pbr()
            && !names.iter().any(|n| n == "interior-smooth-plaster")
            && names.len() < 255
        {
            if let Some(src_pos) = ["scanned-painted-plaster", "painted-stucco"]
                .iter()
                .find_map(|k| names.iter().position(|n| n == k))
            {
                let mut g = self.gpu[base as usize + src_pos];
                g.flags = F_TEXTURED;
                // (`--room-plaster`) the scanned paint's mean roughness
                g.params[0] = if crate::cc0::set_a_uses() & crate::cc0::SET_A_ROOM_PLASTER != 0 { 0.62 } else { 0.88 };
                g.params[2] = 0.06;
                g.rough_flatten = 0.92;
                let before = self.by_key.remove("interior-smooth-plaster");
                self.push("interior-smooth-plaster".to_string(), g);
                if let Some(prev) = before {
                    self.by_key.insert("interior-smooth-plaster".to_string(), prev);
                }
                names.push("interior-smooth-plaster".to_string());
            }
        }
        // (`--plain-front-paths`) a house's poured path and driveway, at the end like the plaster and
        // on the deck's kit maps; its scan and mode are `cc0::kit_class`'s.
        if let Some(deck) = names.iter().position(|n| n == "deck-concrete").filter(|_| crate::front_yard::poured() && names.len() < 255) {
            let g = self.gpu[base as usize + deck];
            self.push(crate::front_yard::POURED.to_string(), g);
            names.push(crate::front_yard::POURED.to_string());
        }
        (base, names)
    }

    /// the material registered under `key` (a kit finish's name once the kit palette is in), if any.
    pub fn by_name(&self, key: &str) -> Option<u32> {
        self.by_key.get(key).copied()
    }

    /// A kit finish by name, or `<finish>*<k>[~<c>]` (`kit_repeat`): that
    /// finish with its texture repeat k times larger (eo-landmarks' Ferry
    /// Building ashlar), registered once beside the palette's entry.
    pub fn kit_finish(&mut self, key: &str) -> Option<u32> {
        if let Some(i) = self.by_name(key) {
            return Some(i);
        }
        let (name, k, c) = kit_repeat(key);
        if k == 1.0 && c == 1.0 {
            return None;
        }
        let source = self.by_name(name)?;
        let mut g = self.gpu[source as usize];
        g.params[3] /= k as f32;
        let id = self.push(key.to_string(), g);
        if let Some(&(_, ior)) = self.sheet_indices.iter().find(|(slot, _)| *slot == source) {
            self.sheet_indices.push((id, ior));
        }
        Some(id)
    }

    /// True when any registered material carries `F_UV0_MAPS` (runtime Path B auto-enable).
    pub fn has_uv0_maps(&self) -> bool {
        self.gpu.iter().any(|g| g.flags & F_UV0_MAPS != 0)
    }

    /// Does the city need the alpha-cutout shader and its separate draw lists?
    pub fn has_alpha_mask(&self) -> bool {
        self.gpu.iter().any(GpuMaterial::uses_uv0_cutout)
    }

    fn push(&mut self, key: String, mut g: GpuMaterial) -> u32 {
        // UV0 has no world-repeat scale. Negative W carries an explicit
        // physical depth only for opaque, height-bearing charts.
        if g.flags & (F_UV0_MAPS | F_BLEND | F_ALPHA_MASK | F_GLASS) == F_UV0_MAPS {
            let depth = eo_assets::material_tags::height_depth_m(&key);
            if depth > 0. { g.params[3] = -depth; }
        }
        let i = self.gpu.len() as u32;
        let name = key.split('|').next().unwrap_or_default().to_string();
        self.gpu.push(g);
        self.names.push(name);
        self.by_key.insert(key, i);
        i
    }
}

impl Default for MaterialTable {
    fn default() -> Self {
        Self::new()
    }
}

/// A kit finish key's name, repeat scale and scan contrast: `<finish>*<k>`
/// draws `<finish>` with its texture k times larger, `<finish>*<k>~<c>` also
/// with its CC0 scan's variation around its mean times c; a plain name is (1, 1).
pub fn kit_repeat(key: &str) -> (&str, f64, f64) {
    let pos = |v: &str| v.parse::<f64>().ok().filter(|k| *k > 1e-3);
    match key.split_once('*') {
        Some((name, rest)) => {
            let (k, c) = rest.split_once('~').unwrap_or((rest, "1"));
            (name, pos(k).unwrap_or(1.0), pos(c).unwrap_or(1.0))
        }
        None => (key, 1.0, 1.0),
    }
}

/// One Blender building's LOD state on the GPU (32 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable, PartialEq)]
pub struct GpuLodGroup {
    /// The JS HLOD centre (frame centre, baseY + height / 2) and bounds radius.
    pub center: [f32; 3],
    pub radius: f32,
    /// 1 once the model is resident (written by the CPU on upload).
    pub ready: u32,
    /// Hysteresis state, written by the LOD pass each frame (kit groups: the
    /// distance zone, 0 near / 1 mid / 2 far).
    pub detailed: u32,
    /// 0: a Blender building (HLOD radii); 1: a kit building (`kit::GROUP_KIND_KIT`).
    pub kind: u32,
    /// Kit groups: the level drawn this frame (0 near rung, 1 mid rung, 2 box),
    /// written by the LOD pass. `ready` holds bit 0 (near resident) and bit 1 (mid resident).
    pub level: u32,
}

/// Reserved space of one model, relative to the start of the model arena.
#[derive(Clone, Copy, Debug, Default)]
pub struct ModelSlot {
    pub vertex_offset: u32,
    pub vertex_count: u32,
    pub index_offset: u32,
    pub index_count: u32,
    pub object_offset: u32,
    pub object_count: u32,
}

pub struct AuthoredBuilding {
    pub id: String,
    /// Key of the record in the merged city.
    pub record_key: String,
    pub asset: AssetRef,
    pub placement: Placement,
    pub group: u32,
    pub slot: ModelSlot,
    pub counts: GlbCounts,
    /// GLB material index -> material table index.
    pub material_map: Vec<u32>,
    // A map-bearing model was already verified and cooked for the atlas.
    // Give that geometry to the first streaming worker instead of decoding twice.
    prepared: Mutex<Option<Box<(eo_assets::CookedModel, LoadSource)>>>,
    /// the weathering record its kit materials read (blender/runtime.js).
    pub weather: crate::facade::WeatherRecord,
}

pub struct AuthoredSet {
    pub buildings: Vec<AuthoredBuilding>,
    /// Source rings for the assembled exterior models with a closed round
    /// ground storey. No inferred curves on ordinary polygonal buildings.
    pub closed_pavilions: Vec<Vec<[f64; 2]>>,
    /// Manifest entries not drawn from their model, with the reason.
    pub skipped: Vec<(String, String)>,
    pub materials: MaterialTable,
    pub groups: Vec<GpuLodGroup>,
    /// City building id -> LOD group (feeds `SceneInputs::authored`).
    pub group_of_record: HashMap<String, u32>,
    pub vertex_capacity: u32,
    pub index_capacity: u32,
    pub object_capacity: u32,
    pub manifest_entries: usize,
    pub hlod_enter_m: f32,
    pub hlod_exit_m: f32,
    pub prepare_ms: f64,
    pub triangles_reserved: u64,
}

impl AuthoredSet {
    /// An empty set (models off): footprints everywhere, one material.
    pub fn empty() -> Self {
        Self {
            buildings: vec![],
            closed_pavilions: vec![],
            skipped: vec![],
            materials: MaterialTable::new(),
            groups: vec![],
            group_of_record: HashMap::new(),
            vertex_capacity: 0,
            index_capacity: 0,
            object_capacity: 0,
            manifest_entries: 0,
            hlod_enter_m: 0.0,
            hlod_exit_m: 0.0,
            prepare_ms: 0.0,
            triangles_reserved: 0,
        }
    }

    pub fn prepare(
        repo_root: &Path,
        city: &eo_data::City,
        elevation: &eo_data::ElevationGrid,
        kit: &KitLibrary,
        constants: &PlacementConstants,
    ) -> Result<Self> {
        Self::prepare_with_materials(repo_root, city, elevation, kit, constants, Default::default())
    }

    pub fn prepare_with_materials(
        repo_root: &Path,
        city: &eo_data::City,
        elevation: &eo_data::ElevationGrid,
        kit: &KitLibrary,
        constants: &PlacementConstants,
        pbr: crate::brdf::PbrFeatures,
    ) -> Result<Self> {
        Self::prepare_cached(repo_root, city, elevation, kit, constants, pbr, None)
    }

    pub fn prepare_cached(
        repo_root: &Path,
        city: &eo_data::City,
        elevation: &eo_data::ElevationGrid,
        kit: &KitLibrary,
        constants: &PlacementConstants,
        pbr: crate::brdf::PbrFeatures,
        cache: Option<&Path>,
    ) -> Result<Self> {
        let t0 = Instant::now();
        let manifest: Vec<BlenderBuilding> = eo_assets::load_blender_buildings(repo_root)?;
        let records: HashMap<&str, &eo_data::Building> = city.buildings.iter().map(|b| (b.id.as_str(), b)).collect();
        let height_at = |x: f64, z: f64| elevation.sample(x, z);
        let mut set = Self::empty();
        set.materials.gltf_materials = pbr.materials();
        set.materials.gltf_factors_only = !pbr.maps();
        set.materials.gltf_transmission = pbr.has(crate::brdf::PbrFeatures::TRANSMISSION);
        set.manifest_entries = manifest.len();
        set.hlod_enter_m = constants.hlod.enter_radius_m as f32;
        set.hlod_exit_m = constants.hlod.exit_radius_m as f32;
        for b in &manifest {
            let Some(rec) = records.get(b.record_key()) else {
                set.skipped.push((b.id.clone(), "no record with this id in the merged city (the JS draws nothing for it either)".into()));
                continue;
            };
            let ring: Vec<DVec2> = rec.record_polygon().iter().map(|p| DVec2::new(p[0] as f64, p[1] as f64)).collect();
            let placement = match place(b, &ring, rec.height as f64, constants, &height_at) {
                Ok(p) => p,
                Err(e) => {
                    set.skipped.push((b.id.clone(), format!("{e:#}")));
                    continue;
                }
            };
            let asset = b.assets.exterior.clone();
            let header = match peek_header(&asset.path(repo_root)) {
                Ok(h) => h,
                Err(e) => {
                    set.skipped.push((b.id.clone(), format!("exterior GLB header: {e:#}")));
                    continue;
                }
            };
            let c = header.counts;
            if c.indices == 0 {
                set.skipped.push((b.id.clone(), "exterior GLB draws nothing (empty build)".into()));
                continue;
            }
            // Headers never decode images. Only models referring to extension maps need
            // the verified binary here, so we can assign global layers before streaming.
            let prepared = if pbr.maps() && header.has_extension_maps {
                let loaded = eo_assets::cache::load_model_with_counts(repo_root, cache, &asset, Some(c))?;
                set.materials.register_gltf_uvs(&loaded.0)?;
                Some(loaded)
            } else {
                None
            };
            let materials = prepared.as_ref().map_or(&header.materials, |(model, _)| &model.materials);
            let material_map: Vec<u32> = materials.iter().map(|m| set.materials.resolve(kit, m)).collect();
            let group = set.groups.len() as u32;
            set.groups.push(GpuLodGroup {
                center: placement.lod_center.as_vec3().to_array(),
                radius: placement.lod_radius as f32,
                ready: 0,
                detailed: 1,
                kind: 0,
                level: 0,
            });
            set.group_of_record.insert(rec.id.clone(), group);
            let subdiv = eo_assets::mesh_polish::subdivide_curved_enabled();
            let slot_v = if subdiv { c.vertices.saturating_add(c.indices) } else { c.vertices };
            let slot_i = if subdiv { c.indices.saturating_mul(4) } else { c.indices };
            let slot = ModelSlot {
                vertex_offset: set.vertex_capacity,
                vertex_count: slot_v,
                index_offset: set.index_capacity,
                index_count: slot_i,
                object_offset: set.object_capacity,
                object_count: c.parts,
            };
            set.vertex_capacity += slot_v;
            set.index_capacity += slot_i;
            set.object_capacity += c.parts;
            set.triangles_reserved += slot_i as u64 / 3;
            if b.report.as_ref().and_then(|r| r.ground.as_deref()) == Some("pavilion") {
                set.closed_pavilions.push(rec.ring.iter().map(|p| p.map(f64::from)).collect());
            }
            set.buildings.push(AuthoredBuilding {
                id: b.id.clone(),
                record_key: rec.id.clone(),
                asset,
                placement,
                group,
                slot,
                counts: c,
                material_map,
                prepared: Mutex::new(prepared.map(Box::new)),
                // the runtime's weathering object at this floor and frame (authoring frame, z north).
                weather: crate::facade::weather_record(
                    crate::facade::authored_weathering(&b.levels, &b.weathering, placement.base_y, [placement.frame.center.x, placement.frame.center.y]).as_ref(),
                ),
            });
        }
        set.prepare_ms = t0.elapsed().as_secs_f64() * 1e3;
        Ok(set)
    }

    /// Placeholder objects for every reserved model part: role NEAR, empty,
    /// so nothing draws until a model is uploaded over them.
    pub fn placeholder_objects(&self) -> Vec<GpuObject> {
        let mut out = Vec::with_capacity(self.object_capacity as usize);
        for b in &self.buildings {
            for _ in 0..b.slot.object_count {
                let mut o = GpuObject::new(ObjectKind::Model, [0.0; 3], [0.0; 3], 0, 0, 0);
                o.lod_group = b.group;
                o.lod_role = LOD_NEAR;
                out.push(o);
            }
        }
        out
    }
}

/// Where the model arena starts in the shared buffers.
#[derive(Clone, Copy, Debug, Default)]
pub struct ArenaBase {
    pub vertex: u32,
    pub index: u32,
    pub object: u32,
}

/// Use the asset revision and the placed record, independent of load order,
/// worker count, arena relocation or the index assigned by this camera.
pub(crate) fn model_primitive(
    source: &str, record: &str, sha256: &str, part: usize, original: u32, resolved: u32,
) -> Option<crate::cluster_geometry::submission::Primitive> {
    use crate::cluster_geometry::submission::{Key, Primitive};
    use sha2::{Digest, Sha256};
    if record.trim().is_empty() || sha256.len() != 64 || !sha256.is_ascii() {
        return None;
    }
    let mut revision = [0u8; 32];
    for (i, byte) in revision.iter_mut().enumerate() {
        *byte = u8::from_str_radix(&sha256[2 * i..2 * i + 2], 16).ok()?;
    }
    let object = u64::from_le_bytes(Sha256::digest(record.as_bytes())[..8].try_into().ok()?);
    Some(Primitive {
        key: Key { source: source.into(), object, part: part.try_into().ok()? },
        revision,
        scene_id: 0, // single local part, replaced by the live slot on admission
        original_material: original,
        resolved_material: resolved,
        rigid: true,
    })
}

/// A model ready to be written into its reserved slot.
pub struct ModelUpload {
    // Owned by this upload until the final arena addresses are assigned.
    pub(crate) camera_pages: Option<crate::cluster_draw::kit::ModelPages>,
    pub building: usize,
    pub vertices: Vec<Vertex>,
    pub indices: Vec<u32>,
    pub objects: Vec<GpuObject>,
    pub source: LoadSource,
    pub load_ms: f64,
    pub triangles: u64,
}

// model_upload produces snorm8 XYZ, W initially zero. Preserve all three
// normal channels and the material. The marker travels with the vertices,
// so flat trim in the very same draw keeps its original UV projection.
const CURVED_FINISH: u32 = 123 << 24;

fn continuous_finish(name: &str) -> bool {
    // Classify the scan, so new tints and kit aliases inherit the same
    // projection. A directional pattern (mortar, seams, siding) must keep
    // its authored alignment even on a curved wall.
    let base = name.split(['@', '*', '~']).next().unwrap_or_default();
    crate::cc0::kit_class(base).is_some_and(|scan| {
        matches!(scan.a, "white_stucco" | "blue_metal_plate" | "concrete_wall_008")
    })
}

fn smooth_upright(vertices: &[Vertex], indices: &[u32]) -> bool {
    indices.chunks_exact(3).any(|tri| {
        let [a, b, c] = [tri[0], tri[1], tri[2]].map(|i| vertices[i as usize].normal & 0x00ff_ffff);
        if a == b && b == c || a == 0 || b == 0 || c == 0 {
            return false;
        }
        let [x, y, z] = [a, b, c].map(eo_assets::glb::unpack_normal);
        // Only a horizontal turn. Reject roof bevels and accidental
        // interpolation between opposing normals.
        x.y.abs().max(y.y.abs()).max(z.y.abs()) < 0.1
            && x.dot(y).min(y.dot(z)).min(z.dot(x)) > 0.5
            && ((a ^ b) | (a ^ c)) & 0xff00ff != 0
    })
}

fn mark_smooth_walls(vertices: &mut [Vertex], indices: &[u32]) {
    for tri in indices.chunks_exact(3) {
        if smooth_upright(vertices, tri) {
            for &i in tri {
                vertices[i as usize].normal = (vertices[i as usize].normal & 0x00ff_ffff) | CURVED_FINISH;
            }
        }
    }
}

/// Transform a cooked model into its slot: world-space vertices (white
/// vertex colour), indices local to the model, one object per part with
/// absolute draw ranges, world AABB, material and LOD group.
pub fn model_upload(
    set: &AuthoredSet,
    building: usize,
    model: &eo_assets::CookedModel,
    base: ArenaBase,
    materials: &[GpuMaterial],
) -> Result<ModelUpload> {
    let b = &set.buildings[building];
    let subdiv = eo_assets::mesh_polish::subdivide_curved_enabled();
    let bad_counts = if subdiv {
        model.positions.len() as u32 > b.slot.vertex_count
            || model.indices.len() as u32 > b.slot.index_count
            || model.parts.len() as u32 != b.slot.object_count
    } else {
        model.positions.len() as u32 != b.slot.vertex_count
            || model.indices.len() as u32 != b.slot.index_count
            || model.parts.len() as u32 != b.slot.object_count
    };
    if bad_counts {
        anyhow::bail!(
            "{}: cooked model ({} v, {} i, {} parts) does not fit its reserved slot ({} v, {} i, {} parts)",
            b.id,
            model.positions.len(),
            model.indices.len(),
            model.parts.len(),
            b.slot.vertex_count,
            b.slot.index_count,
            b.slot.object_count
        );
    }
    let m: Mat4 = b.placement.world_from_model.as_mat4();
    let nm = Mat3::from_mat4(m).inverse().transpose();
    let white = u32::MAX;
    let mut vertices: Vec<Vertex> = model
        .positions
        .iter()
        .zip(&model.normals)
        .map(|(p, &n)| Vertex {
            pos: m.transform_point3(Vec3::from(*p)).to_array(),
            normal: if n == 0 {
                0
            } else {
                // ObjectKind::Model also carries the station's baked light,
                // sign and moving step tags. A single step byte excludes the
                // entire static model from ray export. Keep the nearest
                // unreserved curvature on ordinary building uploads.
                let curv = match eo_assets::glb::unpack_normal_curv(n) {
                    24 => 23,
                    25 | 26 => 27,
                    c => c.clamp(-118, 118),
                };
                eo_assets::glb::pack_normal_with_curv((nm * eo_assets::glb::unpack_normal(n)).to_array(), curv)
            },
            color: white,
        })
        .collect();
    let mut objects = Vec::with_capacity(model.parts.len());
    for part in &model.parts {
        let (mut mn, mut mx) = ([f32::MAX; 3], [f32::MIN; 3]);
        // World AABB of the part: its 8 local box corners transformed.
        for k in 0..8 {
            let c = Vec3::new(
                if k & 1 == 0 { part.min[0] } else { part.max[0] },
                if k & 2 == 0 { part.min[1] } else { part.max[1] },
                if k & 4 == 0 { part.min[2] } else { part.max[2] },
            );
            let w = m.transform_point3(c);
            for a in 0..3 {
                mn[a] = mn[a].min(w[a]);
                mx[a] = mx[a].max(w[a]);
            }
        }
        let material = b.material_map.get(part.material as usize).copied().unwrap_or(0);
        if (!model.uv0.is_empty() || !model.uv1.is_empty()) && set.materials.uses_gltf_uv0(material as usize) {
            let first = part.first_index as usize;
            for &idx in &model.indices[first..first + part.index_count as usize] {
                vertices[idx as usize].color = set.materials.packed_gltf_uv(model, idx as usize);
            }
        }
        let mut o = GpuObject::new(
            ObjectKind::Model,
            mn,
            mx,
            base.index + b.slot.index_offset + part.first_index,
            part.index_count,
            (base.vertex + b.slot.vertex_offset) as i32,
        );
        o.material = material;
        if materials.get(material as usize).map(|g| g.is_blend()).unwrap_or(false) {
            o.kind |= BLEND_BIT;
        }
        o.lod_group = b.group;
        o.lod_role = LOD_NEAR;
        if eo_kit::clutter::continuous_surfaces()
            && model.materials.get(part.material as usize).is_some_and(|m| continuous_finish(&m.name))
        {
            let start = part.first_index as usize;
            mark_smooth_walls(&mut vertices, &model.indices[start..start + part.index_count as usize]);
        }
        objects.push(o);
    }
    debug_assert!(objects.iter().all(|o| o.lod_group != NO_GROUP));
    Ok(ModelUpload {
        camera_pages: None,
        building,
        vertices,
        indices: model.indices.clone(),
        objects,
        source: LoadSource::Cache,
        load_ms: 0.0,
        triangles: model.triangles(),
    })
}

/// Background model loader.
pub struct Streamer {
    rx: Receiver<Result<ModelUpload, (usize, String)>>,
    held: Option<ModelUpload>,
    camera: Arc<Mutex<Vec3>>,
    pending: Arc<Mutex<Vec<usize>>>,
    in_flight: Arc<AtomicUsize>,
    stop: Arc<AtomicBool>,
    threads: Vec<std::thread::JoinHandle<()>>,
    pub total: usize,
    pub received: usize,
    pub failed: Vec<(String, String)>,
    /// gated (the caller requests each model; nothing is loaded
    /// unasked), the requests not yet handed to the workers, and the view
    /// the workers order by.
    pub gated: bool,
    outbox: crate::hitch::Outbox<usize>,
    view: Arc<Mutex<Option<crate::view_detail::ViewCone>>>,
}

impl Streamer {
    /// Start `threads` workers over every building of `set`, nearest to
    /// `camera` first, inside `radius_m` of the camera (all of them when infinite).
    pub fn start(
        set: Arc<AuthoredSet>,
        repo_root: PathBuf,
        cache_dir: Option<PathBuf>,
        base: ArenaBase,
        camera: Vec3,
        radius_m: f32,
        threads: usize,
    ) -> Self {
        Self::start_with(set, repo_root, cache_dir, base, camera, radius_m, threads, false)
    }

    /// `start`, or with `gated` workers that load only what
    /// `request` asks for (in view first, by screen importance) and wait for
    /// more instead of finishing when nothing is pending.
    #[allow(clippy::too_many_arguments)]
    pub fn start_with(
        set: Arc<AuthoredSet>,
        repo_root: PathBuf,
        cache_dir: Option<PathBuf>,
        base: ArenaBase,
        camera: Vec3,
        radius_m: f32,
        threads: usize,
        gated: bool,
    ) -> Self {
        Self::start_with_camera(set, repo_root, cache_dir, base, camera, radius_m, threads, gated, false)
    }

    /// Only the active shared camera asks workers for a reduced parent.
    /// Other loaders retain the original exact model upload.
    #[allow(clippy::too_many_arguments)]
    pub fn start_with_camera(
        set: Arc<AuthoredSet>,
        repo_root: PathBuf,
        cache_dir: Option<PathBuf>,
        base: ArenaBase,
        camera: Vec3,
        radius_m: f32,
        threads: usize,
        gated: bool,
        camera_pages: bool,
    ) -> Self {
        let page_budget = camera_pages.then(|| Arc::new(AtomicUsize::new(0)));
        let (tx, rx): (Sender<_>, Receiver<_>) = std::sync::mpsc::channel();
        let pending = Arc::new(Mutex::new(if gated { vec![] } else { (0..set.buildings.len()).collect::<Vec<_>>() }));
        let cam = Arc::new(Mutex::new(camera));
        let in_flight = Arc::new(AtomicUsize::new(0));
        let stop = Arc::new(AtomicBool::new(false));
        let materials: Arc<Vec<GpuMaterial>> = Arc::new(set.materials.gpu.clone());
        let view: Arc<Mutex<Option<crate::view_detail::ViewCone>>> = Arc::new(Mutex::new(None));
        let mut handles = vec![];
        for _ in 0..threads.max(1) {
            let view = view.clone();
            let page_budget = page_budget.clone();
            let (set, repo, cache, tx, pending, cam, in_flight, stop, materials) = (
                set.clone(),
                repo_root.clone(),
                cache_dir.clone(),
                tx.clone(),
                pending.clone(),
                cam.clone(),
                in_flight.clone(),
                stop.clone(),
                materials.clone(),
            );
            handles.push(std::thread::spawn(move || {
                crate::hitch::worker_started(); // below the render thread
                loop {
                    if stop.load(Ordering::Relaxed) {
                        break;
                    }
                    let next = {
                        let c = *cam.lock().unwrap();
                        let v = *view.lock().unwrap();
                        let mut p = pending.lock().unwrap();
                        let mut best: Option<(usize, f32)> = None;
                        for (k, &i) in p.iter().enumerate() {
                            let g = &set.groups[set.buildings[i].group as usize];
                            let d = (Vec3::from(g.center) - c).length() - g.radius;
                            // in view first by screen importance (no view: nearest, as before).
                            let r = crate::view_detail::rank(v.as_ref(), Vec3::from(g.center) - g.radius, Vec3::from(g.center) + g.radius, d);
                            if d <= radius_m && best.map(|b| r < b.1).unwrap_or(true) {
                                best = Some((k, r));
                            }
                        }
                        best.map(|(k, _)| {
                            in_flight.fetch_add(1, Ordering::SeqCst);
                            p.swap_remove(k)
                        })
                    };
                    let Some(i) = next else {
                        if !gated && pending.lock().unwrap().is_empty() {
                            break;
                        }
                        std::thread::sleep(std::time::Duration::from_millis(15));
                        continue;
                    };
                    let t = Instant::now();
                    let building = &set.buildings[i];
                    let prepared = building.prepared.lock().unwrap().take().map(|loaded| *loaded);
                    let r = prepared.map_or_else(|| eo_assets::cache::load_model_with_counts(&repo, cache.as_deref(), &building.asset, Some(building.counts)), Ok)
                        .and_then(|(model, src)| {
                            let mut up = model_upload(&set, i, &model, base, &materials)?;
                            up.source = src;
                            if let Some(budget) = &page_budget {
                                up.camera_pages = crate::cluster_draw::kit::ModelPages::from_model(
                                    &up, base.index + building.slot.index_offset, &set.materials,
                                    budget, building, &model,
                                );
                            }
                            Ok(up)
                        })
                        .map(|mut up| {
                            up.load_ms = t.elapsed().as_secs_f64() * 1e3;
                            up
                        })
                        .map_err(|e| (i, format!("{e:#}")));
                    in_flight.fetch_sub(1, Ordering::SeqCst);
                    if tx.send(r).is_err() {
                        break;
                    }
                }
            }));
        }
        Self {
            rx,
            held: None,
            camera: cam,
            pending,
            in_flight,
            stop,
            threads: handles,
            total: set.buildings.len(),
            received: 0,
            failed: vec![],
            gated,
            outbox: Default::default(),
            view,
        }
    }

    pub fn set_camera(&self, eye: Vec3) {
        crate::hitch::try_set(&self.camera, eye); // never wait for a worker's lock
    }

    /// the view the workers order requests by.
    pub fn set_view(&self, cone: Option<crate::view_detail::ViewCone>) {
        crate::hitch::try_set(&self.view, cone);
    }

    /// viewdetail (gated): load building `i`; `cancel` takes back a request
    /// no worker has taken yet. Both reach the workers at `flush`.
    pub fn request(&mut self, i: usize) {
        self.outbox.request(i);
    }

    pub fn cancel(&mut self, i: usize) {
        self.outbox.cancel(i);
    }

    /// hand the requests to the workers (never waits for their lock).
    pub fn flush(&mut self) {
        self.outbox.flush(&self.pending);
    }

    /// requests queued here or with the workers, and loads in flight.
    pub fn busy(&self) -> bool {
        !self.outbox.is_empty() || self.in_flight.load(Ordering::SeqCst) > 0 || self.held.is_some() || self.pending.try_lock().map(|p| !p.is_empty()).unwrap_or(true)
    }

    /// Models finished since the last call (non-blocking).
    pub fn poll(&mut self, max: usize) -> Vec<ModelUpload> {
        self.poll_bytes(max, usize::MAX)
    }

    /// Like `poll`, stopping once `max_bytes` of vertices and indices are
    /// taken (the first model is always taken; the one that would overflow
    /// waits for the next call).
    pub fn poll_bytes(&mut self, max: usize, max_bytes: usize) -> Vec<ModelUpload> {
        let mut out = vec![];
        let mut bytes = 0usize;
        while out.len() < max {
            let next = match self.held.take() {
                Some(up) => Ok(Ok(up)),
                None => self.rx.try_recv(),
            };
            match next {
                Ok(Ok(up)) => {
                    let b = up.vertices.len() * std::mem::size_of::<Vertex>() + up.indices.len() * 4;
                    if !out.is_empty() && bytes + b > max_bytes {
                        self.held = Some(up);
                        break;
                    }
                    bytes += b;
                    self.received += 1;
                    out.push(up);
                }
                Ok(Err((i, e))) => {
                    self.received += 1;
                    self.failed.push((i.to_string(), e));
                }
                Err(_) => break,
            }
        }
        out
    }

    /// Nothing pending, nothing in flight, nothing unreceived.
    pub fn done(&self) -> bool {
        self.received >= self.total
            || (self.pending.lock().unwrap().is_empty() && self.in_flight.load(Ordering::SeqCst) == 0 && self.received >= self.total)
    }

    /// Buildings still waiting (outside the radius, or not yet reached).
    pub fn pending(&self) -> usize {
        self.pending.lock().unwrap().len()
    }
}

impl Drop for Streamer {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        for h in self.threads.drain(..) {
            let _ = h.join();
        }
    }
}

/// Box-filtered mip chain of a square RGBA8 image. `srgb` filters in linear.
pub fn mip_chain(rgba: &[u8], res: usize, srgb: bool) -> Vec<Vec<u8>> {
    filtered_mips(rgba, res, if srgb { MipFilter::Color } else { MipFilter::Linear })
}

#[derive(Clone, Copy, PartialEq)]
pub(crate) enum MipFilter {
    Color,
    Linear,
    Orm,
}

pub(crate) fn filtered_mips(rgba: &[u8], res: usize, filter: MipFilter) -> Vec<Vec<u8>> {
    let to_lin = |c: u8| {
        let c = c as f32 / 255.0;
        if c <= 0.04045 { c / 12.92 } else { ((c + 0.055) / 1.055).powf(2.4) }
    };
    let to_srgb = |c: f32| {
        let v = c.clamp(0.0, 1.0);
        let s = if v <= 0.0031308 { v * 12.92 } else { 1.055 * v.powf(1.0 / 2.4) - 0.055 };
        (s * 255.0).round() as u8
    };
    let mut levels = vec![rgba.to_vec()];
    let mut r = res;
    while r > 1 {
        let prev = levels.last().unwrap();
        let n = r / 2;
        let mut next = vec![0u8; n * n * 4];
        for y in 0..n {
            for x in 0..n {
                for c in 0..4 {
                    let at = |xx: usize, yy: usize| prev[((yy * r) + xx) * 4 + c];
                    let px = [at(2 * x, 2 * y), at(2 * x + 1, 2 * y), at(2 * x, 2 * y + 1), at(2 * x + 1, 2 * y + 1)];
                    next[(y * n + x) * 4 + c] = if filter == MipFilter::Color && c < 3 {
                        to_srgb(px.iter().map(|&p| to_lin(p)).sum::<f32>() / 4.0)
                    } else if c == 1 && filter == MipFilter::Orm {
                        // Average GGX alpha (perceptual roughness squared). Metal coverage,
                        // AO and the resident/opacity lane still filter linearly.
                        let sum = px.iter().map(|&p| u32::from(p).pow(2)).sum::<u32>();
                        (sum as f32 * 0.25).sqrt().round() as u8
                    } else {
                        ((px.iter().map(|&p| p as u32).sum::<u32>() + 2) / 4) as u8
                    };
                }
            }
        }
        levels.push(next);
        r = n;
    }
    levels
}

/// Paired normal + ORM (`[R=AO, G=roughness, B=metalness]`) mip chains for GLB, kit, vehicle,
/// prop, and rock RGBA8 textures. When `--rough-mips` is enabled, folds lost normal-map mip
/// variance (`2 * (1 - |N_avg|) / |N_avg|`) into `ORM.g` (Toksvig 2005) while renormalizing
/// tangent normals; when off, preserves exact baseline `mip_chain` output.
pub fn mip_chain_normal_orm(normal_rgba: &[u8], orm_rgba: &[u8], res: usize) -> (Vec<Vec<u8>>, Vec<Vec<u8>>) {
    mip_chain_normal_orm_with_filter(normal_rgba, orm_rgba, res, MipFilter::Linear)
}

/// With rough mips active the paired filter already handles roughness variance.
/// Otherwise use the selected ORM filter, including GGX for physical materials.
pub(crate) fn mip_chain_normal_orm_with_filter(
    normal_rgba: &[u8],
    orm_rgba: &[u8],
    res: usize,
    filter: MipFilter,
) -> (Vec<Vec<u8>>, Vec<Vec<u8>>) {
    if !eo_assets::cc0::rough_mips() || normal_rgba.len() != res * res * 4 || orm_rgba.len() != res * res * 4 {
        return (mip_chain(normal_rgba, res, false), filtered_mips(orm_rgba, res, filter));
    }
    let mut avg_n: Vec<[f32; 3]> = normal_rgba
        .chunks_exact(4)
        .map(|p| {
            let nx = (p[0] as f32 / 255.0) * 2.0 - 1.0;
            let ny = (p[1] as f32 / 255.0) * 2.0 - 1.0;
            let nz = (1.0 - nx * nx - ny * ny).max(0.0).sqrt();
            let len = (nx * nx + ny * ny + nz * nz).sqrt().max(1e-6);
            [nx / len, ny / len, nz / len]
        })
        .collect();
    let mut avg_a2: Vec<f32> = orm_rgba
        .chunks_exact(4)
        .map(|p| {
            let r = p[1] as f32 / 255.0;
            let a = r * r;
            a * a
        })
        .collect();
    let mut n_levels = vec![normal_rgba.to_vec()];
    let mut o_levels = vec![orm_rgba.to_vec()];
    let mut r = res;
    while r > 1 {
        let prev_o = o_levels.last().unwrap();
        let n = r / 2;
        let mut next_avg_n = vec![[0f32; 3]; n * n];
        let mut next_avg_a2 = vec![0f32; n * n];
        let mut next_n = vec![0u8; n * n * 4];
        let mut next_o = vec![0u8; n * n * 4];
        for y in 0..n {
            for x in 0..n {
                let mut sn = [0f32; 3];
                let mut sa2 = 0f32;
                let mut so = [0u32; 4];
                for (dx, dy) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
                    let idx = (2 * y + dy) * r + (2 * x + dx);
                    let nv = avg_n[idx];
                    sn[0] += nv[0];
                    sn[1] += nv[1];
                    sn[2] += nv[2];
                    sa2 += avg_a2[idx];
                    let po = idx * 4;
                    for c in 0..4 {
                        so[c] += prev_o[po + c] as u32;
                    }
                }
                let an = [sn[0] * 0.25, sn[1] * 0.25, sn[2] * 0.25];
                let len = (an[0] * an[0] + an[1] * an[1] + an[2] * an[2]).sqrt();
                let inv_len = 1.0 / len.max(1e-6);
                let ux = (an[0] * inv_len).clamp(-1.0, 1.0);
                let uy = (an[1] * inv_len).clamp(-1.0, 1.0);
                let uz = (an[2] * inv_len).clamp(0.0, 1.0);
                let base_a2 = sa2 * 0.25;
                let r_len = len.clamp(0.05, 1.0);
                let toksvig_a2 = if r_len >= 0.99999 { 0.0 } else { 2.0 * (1.0 - r_len) / r_len };
                let rough_out = (base_a2 + toksvig_a2).clamp(0.0, 1.0).powf(0.25);

                let dst = y * n + x;
                next_avg_n[dst] = an;
                next_avg_a2[dst] = base_a2;
                let d4 = dst * 4;
                next_n[d4] = ((ux * 0.5 + 0.5) * 255.0).round() as u8;
                next_n[d4 + 1] = ((uy * 0.5 + 0.5) * 255.0).round() as u8;
                next_n[d4 + 2] = ((uz * 0.5 + 0.5) * 255.0).round() as u8;
                next_n[d4 + 3] = 255;
                next_o[d4] = ((so[0] + 2) / 4) as u8;
                next_o[d4 + 1] = (rough_out * 255.0).round() as u8;
                next_o[d4 + 2] = ((so[2] + 2) / 4) as u8;
                next_o[d4 + 3] = ((so[3] + 2) / 4) as u8;
            }
        }
        avg_n = next_avg_n;
        avg_a2 = next_avg_a2;
        n_levels.push(next_n);
        o_levels.push(next_o);
        r = n;
    }
    (n_levels, o_levels)
}

/// Pack UV0 `[u, v]` into two IEEE-754 f16 lanes inside `Vertex::color` for `F_UV0_MAPS`.
pub fn pack_uv0_f16(uv: [f32; 2]) -> u32 {
    let u = u32::from(eo_farshore::half::f16::from_f32(uv[0].clamp(-65000.0, 65000.0)).to_bits());
    let v = u32::from(eo_farshore::half::f16::from_f32(uv[1].clamp(-65000.0, 65000.0)).to_bits());
    u | (v << 16)
}

fn flat_rgba_u8(px: [u8; 4], res: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(res * res * 4);
    for _ in 0..(res * res) {
        out.extend_from_slice(&px);
    }
    out
}

/// A cooked `F_UV0_MAPS` hero GLB mesh ready to instance into [`crate::scene::Scene`].
#[derive(Clone, Debug)]
pub struct Uv0HeroAsset {
    pub mesh: eo_assets::park_models::ParkAssetMesh,
    pub materials: Vec<u32>,
    pub double_sided: Vec<bool>,
}

impl Uv0HeroAsset {
    /// A mixed atlas can name its brushed base separately from its GLB
    /// primitive name. Measure metres per UV once, before animation or
    /// perspective can disturb the phase. UV0 maps do not use kit tiling.
    pub fn mark_brushed_atlas(&self, table: &mut MaterialTable, name: &str) {
        for (i, mat) in self.mesh.materials.iter().enumerate() {
            if mat.name != name { continue; }
            let gpu = &mut table.gpu[self.materials[i] as usize];
            if gpu.flags & F_UV0_MAPS == 0 || gpu.flags & (F_BLEND | F_GLASS) != 0 { continue; }
            let mut area = 0.;
            let mut uv_area = 0.;
            for part in self.mesh.parts.iter().filter(|p| p.material as usize == i) {
                let start = part.first_index as usize;
                for tri in self.mesh.indices[start..start + part.index_count as usize].chunks_exact(3) {
                    let [a, b, c] = [tri[0], tri[1], tri[2]].map(|v| Vec3::from(self.mesh.positions[v as usize]));
                    let [u, v, w] = [tri[0], tri[1], tri[2]].map(|v| glam::Vec2::from(self.mesh.uvs[v as usize]));
                    area += (b - a).cross(c - a).length();
                    uv_area += (v - u).perp_dot(w - u).abs();
                }
            }
            if area > 0. && uv_area > 0. {
                crate::finish::mark_brushed(gpu);
                gpu.params[3] = (area / uv_area).sqrt();
            }
        }
    }
}

/// World-space placement for one [`Uv0HeroAsset`] instance.
#[derive(Clone, Copy, Debug)]
pub struct Uv0HeroPlacement {
    pub pos: [f32; 3],
    pub yaw_rad: f32,
    pub scale: [f32; 3],
    pub kind: ObjectKind,
}

impl Uv0HeroPlacement {
    pub fn new(pos: [f32; 3], yaw_rad: f32) -> Self {
        Self {
            pos,
            yaw_rad,
            scale: [1.0, 1.0, 1.0],
            kind: ObjectKind::Landmark,
        }
    }

    pub fn with_scale(mut self, scale: [f32; 3]) -> Self {
        self.scale = scale;
        self
    }

    pub fn with_kind(mut self, kind: ObjectKind) -> Self {
        self.kind = kind;
        self
    }
}

/// Instance and geometry summary accumulated while appending [`Uv0HeroLibrary`] assets.
#[derive(Clone, Copy, Debug, Default)]
pub struct Uv0HeroStats {
    pub instances: usize,
    pub triangles: usize,
    pub assets_loaded: usize,
    pub texture_layers: usize,
}

/// The gutter round each quarter of a packed layer, as a share of its side (16 texels of 4096).
pub const QUARTER_GUTTER: f32 = 16.0 / 4096.0;

/// Where `uv` (0..1) of the image in quarter `q` of a packed layer lies in the layer.
pub fn quarter_uv(q: usize, uv: [f32; 2]) -> [f32; 2] {
    let corner = [(q % 2) as f32 * 0.5, (q / 2) as f32 * 0.5];
    std::array::from_fn(|a| corner[a] + QUARTER_GUTTER + uv[a].clamp(0.0, 1.0) * (0.5 - 2.0 * QUARTER_GUTTER))
}

/// Draws the square RGBA8 `src` into quarter `q` of the `res` x `res` image `dst`, its edge
/// texels repeated over the gutter so that no mip level takes in a neighbour.
pub fn quarter_image(dst: &mut [u8], res: usize, q: usize, src: &[u8], src_res: usize) {
    let half = res / 2;
    let gutter = QUARTER_GUTTER * res as f32;
    let content = half as f32 - 2.0 * gutter;
    let at = |i: usize| {
        let p = (((i as f32 + 0.5 - gutter) / content).clamp(0.0, 1.0) * src_res as f32 - 0.5).clamp(0.0, (src_res - 1) as f32);
        (p as usize, (p as usize + 1).min(src_res - 1), p.fract())
    };
    for y in 0..half {
        let (y0, y1, wy) = at(y);
        for x in 0..half {
            let (x0, x1, wx) = at(x);
            let to = ((q / 2 * half + y) * res + q % 2 * half + x) * 4;
            for c in 0..4 {
                let p = |x: usize, y: usize| f32::from(src[(y * src_res + x) * 4 + c]);
                let top = p(x0, y0) * (1.0 - wx) + p(x1, y0) * wx;
                let bottom = p(x0, y1) * (1.0 - wx) + p(x1, y1) * wx;
                dst[to + c] = (top * (1.0 - wy) + bottom * wy).round() as u8;
            }
        }
    }
}

/// One layer holding up to four materials' textures.
pub struct QuarterPack {
    /// The key its layer is registered under.
    pub name: String,
    /// (quarter, the name a material in it had before)
    pub rows: Vec<(usize, String)>,
}

/// Reusable loader, content-addressed 512x512 albedo/normal/ORM texture cooker, and
/// `Scene` instancer for SHA-256-verified `F_UV0_MAPS` hero GLBs.
pub struct Uv0HeroLibrary {
    prefix: String,
    assets: HashMap<String, Uv0HeroAsset>,
    displaced: HashMap<String, (u32, Uv0HeroAsset)>,
    texture_maps: Vec<eo_assets::kit::BakedMaps>,
    layer_cache: HashMap<String, usize>,
    /// `(material_table_index, relative_layer_index)` pairs owned by this library.
    uv0_materials: Vec<(u32, usize)>,
}

impl Uv0HeroLibrary {
    pub fn new(prefix: impl Into<String>) -> Self {
        Self {
            prefix: prefix.into(),
            assets: HashMap::new(),
            displaced: HashMap::new(),
            texture_maps: Vec::new(),
            layer_cache: HashMap::new(),
            uv0_materials: Vec::new(),
        }
    }

    /// Load and SHA-256-verify every GLB under `"assets": { "<key>": { "path", "sha256", "bytes" } }`
    /// in `provenance_rel` (relative to `repo_root`). Missing or corrupt files warn and skip cleanly.
    pub fn load_provenance(
        repo_root: &Path,
        provenance_rel: &str,
        prefix: impl Into<String>,
        materials: &mut MaterialTable,
    ) -> Self {
        let mut lib = Self::new(prefix);
        let prov_path = repo_root.join(provenance_rel);
        let bytes = match std::fs::read(&prov_path) {
            Ok(b) => b,
            Err(e) => {
                eprintln!("uv0 hero ({}): provenance {} not found ({e}); skipping", lib.prefix, prov_path.display());
                return lib;
            }
        };
        let parsed: serde_json::Value = match serde_json::from_slice(&bytes) {
            Ok(v) => v,
            Err(e) => {
                eprintln!("uv0 hero ({}): failed to parse {} ({e}); skipping", lib.prefix, prov_path.display());
                return lib;
            }
        };
        let Some(entries) = parsed.get("assets").and_then(|v| v.as_object()) else {
            eprintln!("uv0 hero ({}): provenance {} has no 'assets' object; skipping", lib.prefix, prov_path.display());
            return lib;
        };
        let mut keys: Vec<&String> = entries.keys().collect();
        keys.sort();
        for key in keys {
            let entry = &entries[key];
            let Some(rel) = entry.get("path").and_then(|v| v.as_str()) else { continue };
            let Some(sha) = entry.get("sha256").and_then(|v| v.as_str()) else { continue };
            let Some(len) = entry.get("bytes").and_then(|v| v.as_u64()) else { continue };
            let thin_sheet = entry
                .get("thinSheet")
                .or_else(|| entry.get("thin_sheet"))
                .and_then(|v| v.as_bool())
                .unwrap_or(false);
            let glb_path = repo_root.join(rel);
            match eo_assets::park_models::load_glb_verified(&glb_path, len, sha) {
                Ok(mesh) if !mesh.positions.is_empty() => {
                    lib.insert_mesh(key.clone(), mesh, thin_sheet, materials);
                    lib.prepare_static_chart(key, materials);
                }
                Ok(_) => {
                    eprintln!("uv0 hero ({}): asset '{key}' is empty; skipping", lib.prefix);
                }
                Err(e) => {
                    eprintln!("uv0 hero ({}): asset '{key}' failed verification/load ({e:#}); skipping", lib.prefix);
                }
            }
        }
        lib
    }

    /// Cook a loaded `ParkAssetMesh` under `key`, deduplicating 512x512 PBR texture triplets.
    pub fn insert_mesh(
        &mut self,
        key: impl Into<String>,
        mut mesh: eo_assets::park_models::ParkAssetMesh,
        thin_sheet: bool,
        materials: &mut MaterialTable,
    ) -> &Uv0HeroAsset {
        let key = key.into();
        let mut mat_ids = Vec::with_capacity(mesh.materials.len());
        let mut double_sided = Vec::with_capacity(mesh.materials.len());
        let mut uses_uv0 = false;
        for idx in 0..mesh.materials.len() {
            crate::indoor_finish::straighten_paint(&mut mesh, idx);
            crate::indoor_finish::finish_paint(&mut mesh, idx);
            let mat = &mesh.materials[idx];
            let id = self.register_material(&key, idx, mat, materials);
            if materials.gpu.get(id as usize).is_some_and(|g| g.flags & F_UV0_MAPS != 0) {
                uses_uv0 = true;
            }
            mat_ids.push(id);
            double_sided.push(mat.alpha_mode == AlphaMode::Mask || (thin_sheet && mat.double_sided));
        }
        if uses_uv0 && mesh.missing_uv_primitives > 0 {
            eprintln!(
                "uv0 hero ({}): asset '{key}' has {} primitive(s) missing TEXCOORD_0; UV-mapped PBR textures will sample [0, 0]",
                self.prefix, mesh.missing_uv_primitives
            );
        }
        let asset = Uv0HeroAsset {
            mesh,
            materials: mat_ids,
            double_sided,
        };
        self.displaced.remove(&key);
        self.assets.insert(key.clone(), asset);
        self.assets.get(&key).expect("inserted hero asset")
    }

    fn register_material(
        &mut self,
        tag: &str,
        idx: usize,
        mat: &eo_assets::park_models::ParkAssetMaterial,
        table: &mut MaterialTable,
    ) -> u32 {
        let has_any_map = mat.albedo.is_some() || mat.normal.is_some() || mat.orm.is_some();
        let nits = semantic_material_tag(&mat.name) == Some("nits");
        let lit = if nits { F_TRUE_NITS } else { 0 };
        let s = if nits { mat.emissive_strength / eo_look::phys::lux_per_unit() as f32 } else { mat.emissive_strength };
        let s = if crate::true_sources::on() && glows_by_mistake(&mat.name) { 0.0 } else { s };
        let mut emissive = [mat.emissive[0] * s, mat.emissive[1] * s, mat.emissive[2] * s, 0.0];
        if crate::true_sources::on() && crate::room_base::asked() {
            let lit = at_face_level(&mat.name, [emissive[0], emissive[1], emissive[2]]);
            emissive[..3].copy_from_slice(&lit);
        }
        let silver = crate::surface_optics::enabled() && eo_assets::material_tags::is_mirror(&mat.name);
        let alpha = if silver { AlphaMode::Opaque } else { mat.alpha_mode };
        let roughness = if silver && mat.orm.is_none() { 0.04 } else { mat.roughness.clamp(0.04, 1.0) };
        let glass_like = is_glass_material_name(&mat.name, alpha);
        let metallic = if silver && mat.orm.is_none() { 1. } else if mat.orm.is_none() && is_bare_metallic_tag(&mat.name) && mat.metallic < 0.5 {
            0.85
        } else {
            mat.metallic.clamp(0.0, 1.0)
        };

        if !has_any_map {
            let blend = alpha == AlphaMode::Blend;
            let mut flags = lit | if blend { F_BLEND } else { 0 };
            if glass_like {
                flags |= F_GLASS;
            }
            let gpu = GpuMaterial {
                base: [
                    mat.base_color[0],
                    mat.base_color[1],
                    mat.base_color[2],
                    if blend { mat.base_color[3].clamp(0.0, 1.0) } else { 1.0 },
                ],
                emissive,
                params: [roughness, metallic, 0.0, 0.0],
                layer: -1,
                flags,
                rough_flatten: 0.0,
                thin_absorption: if glass_like && blend { 0.06 } else { 0.0 },
            };
            let key = format!("{}flat/{tag}/{idx}/{}", self.prefix, mat.name);
            return table.named(&key, gpu);
        }

        let res = eo_assets::kit::HIGH_RES as u32;
        let albedo = match &mat.albedo {
            Some(img) => {
                let mut resized = img.resize_rgba(res);
                if alpha == AlphaMode::Mask && resized.rgba.chunks_exact(4).any(|p| p[3] < 128) {
                    resized.dilate_alpha_rgb(4);
                }
                resized.rgba
            }
            None => flat_rgba_u8([255, 255, 255, 255], eo_assets::kit::HIGH_RES),
        };
        let has_normal = mat.normal.is_some();
        let normal = match &mat.normal {
            Some(img) => img.resize_normal(res).rgba,
            None => flat_rgba_u8([128, 128, 255, 255], eo_assets::kit::HIGH_RES),
        };
        let orm = match &mat.orm {
            Some(img) => img.resize_rgba(res).rgba,
            None => {
                let r = (roughness * 255.0).round() as u8;
                let m = (metallic * 255.0).round() as u8;
                flat_rgba_u8([255, r, m, 255], eo_assets::kit::HIGH_RES)
            }
        };

        let digest = format!(
            "{}{}{}",
            eo_assets::glb::sha256_hex(&albedo),
            eo_assets::glb::sha256_hex(&normal),
            eo_assets::glb::sha256_hex(&orm)
        );
        let rel_layer = if let Some(&existing) = self.layer_cache.get(&digest) {
            existing
        } else {
            let layer_idx = self.texture_maps.len();
            self.texture_maps.push(eo_assets::kit::BakedMaps {
                res: eo_assets::kit::HIGH_RES,
                metres_per_tile: 1.0,
                albedo,
                normal,
                orm,
            });
            self.layer_cache.insert(digest, layer_idx);
            layer_idx
        };

        let (flags, base_a) = match alpha {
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
                roughness,
                metallic,
                if has_normal { 1.0 } else { 0.0 },
                1.0,
            ],
            layer: rel_layer as i32,
            flags: lit | uv0_sign_flags(flags, &mat.name),
            rough_flatten: 0.0,
            thin_absorption: if glass_like && mat.alpha_mode == AlphaMode::Blend { 0.06 } else { 0.0 },
        };
        let key = format!("{}{tag}/{idx}/{}", self.prefix, mat.name);
        let id = table.named(&key, gpu);
        self.uv0_materials.push((id, rel_layer));
        id
    }

    pub fn get(&self, key: &str) -> Option<&Uv0HeroAsset> {
        self.assets.get(key)
    }

    pub fn is_empty(&self) -> bool {
        self.assets.is_empty()
    }

    pub fn len(&self) -> usize {
        self.assets.len()
    }

    pub fn texture_layer_count(&self) -> usize {
        self.texture_maps.len()
    }

    /// Cooked albedo, normal and ORM SHA-256s in order. The library keeps
    /// its content key when the maps move to the shared texture array.
    /// Quarter packing discards that direct mapping.
    pub fn texture_content_key(&self, material: u32) -> Option<&str> {
        let &(_, local) = self.uv0_materials.iter().find(|&&(id, _)| id == material)?;
        self.layer_cache.iter().find_map(|(key, &layer)| (layer == local).then_some(key.as_str()))
    }

    /// Idempotently rebase this library's `F_UV0_MAPS` texture layers onto `first_layer`
    /// inside the shared kit texture array.
    pub fn bind_texture_layers(&self, materials: &mut MaterialTable, first_layer: usize) {
        for &(id, rel) in &self.uv0_materials {
            if let Some(gpu) = materials.gpu.get_mut(id as usize) {
                gpu.layer = (first_layer + rel) as i32;
            }
        }
    }

    /// Assets split out of one model (`to`) draw with `from`'s materials of the same
    /// name, so their textures are held once. A textured one keeps its own over an untextured.
    pub fn share_materials(&mut self, from: &str, to: &str) {
        let Some(source) = self.assets.get(from) else { return };
        let textured = |m: &eo_assets::park_models::ParkAssetMaterial| m.albedo.is_some() || m.normal.is_some() || m.orm.is_some();
        let named: Vec<(String, u32, bool)> =
            source.mesh.materials.iter().zip(&source.materials).map(|(m, id)| (m.name.clone(), *id, textured(m))).collect();
        let Some(asset) = self.assets.get_mut(to) else { return };
        for (mat, id) in asset.mesh.materials.iter().zip(&mut asset.materials) {
            if let Some((_, shared, pictures)) = named.iter().find(|n| n.0 == mat.name)
                && (*pictures || !textured(mat))
            {
                *id = *shared;
            }
        }
    }

    /// Puts the texture sets of up to 2048 a side four to a layer, a quarter each, and moves
    /// their UVs there. A set stays whole when it is larger, is cut or blended, carries height,
    /// or its UVs leave 0..1. Before `take_texture_maps` and `drop_images`.
    pub fn pack_quarters(&mut self, materials: &mut MaterialTable) -> Vec<QuarterPack> {
        use std::collections::BTreeSet;
        self.uv0_materials.sort_unstable();
        self.uv0_materials.dedup();
        let (mut used, mut whole) = (BTreeSet::new(), BTreeSet::new());
        for (key, asset) in &self.assets {
            for (i, mat) in asset.mesh.materials.iter().enumerate() {
                let id = asset.materials[i];
                let Some(&(_, layer)) = self.uv0_materials.iter().find(|m| m.0 == id) else { continue };
                used.insert(layer);
                let side = [&mat.albedo, &mat.normal, &mat.orm].into_iter().flatten().map(|m| m.width.max(m.height)).max().unwrap_or(0);
                let tiles = asset.mesh.parts.iter().filter(|p| p.material as usize == i).any(|p| {
                    let range = p.first_index as usize..(p.first_index + p.index_count) as usize;
                    asset.mesh.indices[range].iter().any(|&v| asset.mesh.uvs[v as usize].iter().any(|c| !(-0.001..=1.001).contains(c)))
                });
                if tiles {
                    eprintln!("uv0 hero ({}): '{key}' {} has UVs outside 0..1; its texture keeps a whole layer", self.prefix, mat.name);
                }
                if tiles || side > 2048 || mat.alpha_mode != AlphaMode::Opaque || eo_assets::material_tags::height_depth_m(&materials.names[id as usize]) > 0.0 {
                    whole.insert(layer);
                }
            }
        }
        let share: Vec<usize> = used.difference(&whole).copied().collect();
        let groups: Vec<&[usize]> = share.chunks(4).filter(|g| g.len() > 1).collect();
        let old = std::mem::take(&mut self.texture_maps);
        // each old layer's new one, and its quarter when packed
        let mut to = vec![(0, None); old.len()];
        for (layer, maps) in old.iter().enumerate() {
            if !groups.iter().any(|g| g.contains(&layer)) {
                to[layer] = (self.texture_maps.len(), None);
                self.texture_maps.push(maps.clone());
            }
        }
        let res = eo_assets::kit::HIGH_RES;
        for group in &groups {
            let mut maps = eo_assets::kit::BakedMaps {
                res,
                metres_per_tile: 1.0,
                albedo: flat_rgba_u8([255, 255, 255, 255], res),
                normal: flat_rgba_u8([128, 128, 255, 255], res),
                orm: flat_rgba_u8([255, 128, 0, 255], res),
            };
            for (q, &layer) in group.iter().enumerate() {
                quarter_image(&mut maps.albedo, res, q, &old[layer].albedo, res);
                quarter_image(&mut maps.normal, res, q, &old[layer].normal, res);
                quarter_image(&mut maps.orm, res, q, &old[layer].orm, res);
                to[layer] = (self.texture_maps.len(), Some(q));
            }
            self.texture_maps.push(maps);
        }
        let mut packs: Vec<QuarterPack> = (0..groups.len()).map(|n| QuarterPack { name: format!("{}pack{n}", self.prefix), rows: vec![] }).collect();
        let first_packed = self.texture_maps.len() - groups.len();
        let mut quarter_of = HashMap::new();
        for (id, layer) in &mut self.uv0_materials {
            let (new, quarter) = to[*layer];
            *layer = new;
            materials.gpu[*id as usize].layer = new as i32;
            if let Some(q) = quarter {
                let pack = &mut packs[new - first_packed];
                let name = &mut materials.names[*id as usize];
                pack.rows.push((q, name.clone()));
                *name = format!("{}|pack|{name}", pack.name);
                quarter_of.insert(*id, q);
            }
        }
        for asset in self.assets.values_mut() {
            let mut moved = vec![false; asset.mesh.uvs.len()];
            for part in &asset.mesh.parts {
                let Some(&q) = quarter_of.get(&asset.materials[part.material as usize]) else { continue };
                let range = part.first_index as usize..(part.first_index + part.index_count) as usize;
                for &v in &asset.mesh.indices[range] {
                    if !std::mem::replace(&mut moved[v as usize], true) {
                        asset.mesh.uvs[v as usize] = quarter_uv(q, asset.mesh.uvs[v as usize]);
                    }
                }
            }
        }
        self.layer_cache.clear();
        packs
    }

    /// Frees the pixels of one asset's source images and keeps their sizes, which
    /// `pack_quarters` reads.
    pub fn drop_pixels(&mut self, key: &str) {
        for mat in self.assets.get_mut(key).into_iter().flat_map(|a| &mut a.mesh.materials) {
            for image in [&mut mat.albedo, &mut mat.normal, &mut mat.orm].into_iter().flatten() {
                image.rgba = vec![];
            }
        }
    }

    /// The materials that draw a texture set, by the set's layer in this library.
    pub fn layers(&self) -> Vec<(usize, u32)> {
        let mut rows: Vec<(usize, u32)> = self.uv0_materials.iter().map(|&(id, layer)| (layer, id)).collect();
        rows.sort_unstable();
        rows.dedup();
        rows
    }

    /// Frees the decoded source images, once nothing compares or cooks them again.
    pub fn drop_images(&mut self) {
        for mat in self.assets.values_mut().flat_map(|a| &mut a.mesh.materials) {
            (mat.albedo, mat.normal, mat.orm) = (None, None, None);
        }
    }

    /// Take the deduplicated 512x512 maps to append into `KitUpload::build`.
    pub fn take_texture_maps(&mut self) -> Vec<eo_assets::kit::BakedMaps> {
        std::mem::take(&mut self.texture_maps)
    }

    /// Explicit offline cook of an isolated opaque height chart. Run after
    /// registration and before layer rebasing or pixel extraction. Rejected
    /// charts keep their ordinary geometry and parallax binding.
    pub fn cook_displacement(
        &mut self,
        key: &str,
        materials: &mut MaterialTable,
        max_triangles: u32,
    ) -> Option<usize> {
        let (id, diced) = self.displaced_geometry(key, materials, max_triangles)?;
        self.displaced.remove(key);
        let asset = self.assets.get_mut(key)?;
        asset.materials[0] = id;
        diced.install(&mut asset.mesh);
        Some(asset.mesh.indices.len() / 3)
    }

    /// Keep the original material and geometry available for animated or
    /// non-metric placements. Only one version is appended to the scene.
    pub(crate) fn prepare_static_chart(&mut self, key: &str, materials: &mut MaterialTable) {
        let h = &mut materials.height_charts;
        let limit = h.per_asset.min(h.remaining);
        if h.per_asset == 0 || self.displaced.contains_key(key) { return; }
        let Some(asset) = self.assets.get(key) else { return };
        if !asset.materials.iter().any(|&id| materials.gpu.get(id as usize)
            .is_some_and(|g| g.flags & F_UV0_MAPS != 0 && g.params[3] < 0.))
        {
            return;
        }
        h.tagged += 1;
        let original = asset.materials[0];
        let Some((id, diced)) = self.displaced_geometry(key, materials, limit) else { return };
        let mut mesh = eo_assets::park_models::ParkAssetMesh {
            parts: self.assets[key].mesh.parts.clone(),
            ..Default::default()
        };
        diced.install(&mut mesh);
        materials.height_charts.remaining -= (mesh.indices.len() / 3) as u32;
        materials.height_charts.rows.push(id);
        self.displaced.insert(key.to_owned(), (original, Uv0HeroAsset {
            mesh, materials: vec![id], double_sided: vec![false],
        }));
    }

    fn displaced_geometry(
        &mut self, key: &str, materials: &mut MaterialTable, max_triangles: u32,
    ) -> Option<(u32, crate::cluster_geometry::submission::displacement::Diced)> {
        use crate::cluster_geometry::submission::{displacement, opaque_material};
        let asset = self.assets.get(key)?;
        let [original] = asset.materials.as_slice() else { return None };
        let original = *original;
        let mut gpu = *materials.gpu.get(original as usize)?;
        if asset.double_sided.as_slice() != [false]
            || gpu.flags & F_UV0_MAPS == 0 || gpu.emissive[3] < 0.
            || !opaque_material(&materials.gpu, original as usize).ok()? {
            return None;
        }
        let &(_, layer) = self.uv0_materials.iter().find(|&&(id, _)| id == original)?;
        if usize::try_from(gpu.layer).ok()? != layer { return None; }
        let maps = self.texture_maps.get(layer)?;
        let diced = displacement::dice(&asset.mesh, maps, -gpu.params[3], max_triangles)?;
        // The source row may still shade an undiced instance. The generated
        // row keeps its texture binding and name, with no second height trace.
        gpu.params[3] = 0.;
        let name = materials.names.get(original as usize)?.clone();
        let id = u32::try_from(materials.gpu.len()).ok()?;
        materials.gpu.push(gpu);
        materials.names.push(name);
        self.uv0_materials.push((id, layer));
        Some((id, diced))
    }

    /// Append one world-space instance of `key` into `scene`. Returns `false` if not loaded.
    pub fn append_instance(
        &self,
        scene: &mut crate::scene::Scene,
        materials: &MaterialTable,
        key: &str,
        placement: Uv0HeroPlacement,
        stats: &mut Uv0HeroStats,
    ) -> bool {
        self.append_instance_with_bounds(scene, materials, key, placement, None, stats).is_some()
    }

    /// Append one world-space instance of `key` into `scene`, optionally expanding every
    /// pushed `GpuObject`'s culling AABB to enclose `extra_bounds` (e.g. a moving elevator
    /// cab's full vertical shaft travel or a sliding door's retracted pocket). Returns the
    /// contiguous `(first_vertex, vertex_count)` range pushed into `scene.vertices` so
    /// dynamic animators such as `LiftVisuals` can rewrite vertices in place.
    pub fn append_instance_with_bounds(
        &self,
        scene: &mut crate::scene::Scene,
        materials: &MaterialTable,
        key: &str,
        placement: Uv0HeroPlacement,
        extra_bounds: Option<([f32; 3], [f32; 3])>,
        stats: &mut Uv0HeroStats,
    ) -> Option<(u32, u32)> {
        let lin = Mat3::from_rotation_y(placement.yaw_rad) * Mat3::from_diagonal(Vec3::from(placement.scale));
        let v_first = scene.vertices.len() as u32;
        let obj_first = scene.objects.len();
        if !self.append_placed(scene, materials, key, lin, Vec3::from(placement.pos), placement.kind, stats, extra_bounds.is_none()) {
            return None;
        }
        if let Some((eb_lo, eb_hi)) = extra_bounds {
            for obj in &mut scene.objects[obj_first..] {
                for k in 0..3 {
                    obj.min[k] = obj.min[k].min(eb_lo[k]);
                    obj.max[k] = obj.max[k].max(eb_hi[k]);
                }
            }
        }
        let v_count = scene.vertices.len() as u32 - v_first;
        Some((v_first, v_count))
    }

    /// Append one world-space instance using an arbitrary affine transform (`linear` + `translation`).
    #[allow(clippy::too_many_arguments)]
    pub fn append_instance_transform(
        &self,
        scene: &mut crate::scene::Scene,
        materials: &MaterialTable,
        key: &str,
        linear: Mat3,
        translation: Vec3,
        kind: ObjectKind,
        stats: &mut Uv0HeroStats,
    ) -> bool {
        self.append_placed(scene, materials, key, linear, translation, kind, stats, true)
    }

    #[allow(clippy::too_many_arguments)]
    fn append_placed(
        &self, scene: &mut crate::scene::Scene, materials: &MaterialTable, key: &str, linear: Mat3,
        translation: Vec3, kind: ObjectKind, stats: &mut Uv0HeroStats, still: bool,
    ) -> bool {
        let Some(original) = self.assets.get(key) else {
            return false;
        };
        let asset = if still && matches!(kind, ObjectKind::Model | ObjectKind::Landmark)
            && let Some((source, chart)) = self.displaced.get(key)
            && original.materials.as_slice() == [*source]
            && linear.determinant() > 0.
            && (linear.transpose() * linear).abs_diff_eq(Mat3::IDENTITY, 1e-5)
        {
            chart
        } else {
            original
        };
        let mesh = &asset.mesh;
        let n_verts = mesh.positions.len();
        if n_verts == 0 || mesh.indices.is_empty() {
            return false;
        }
        let nmat = if linear.determinant().abs() > 1e-12 {
            linear.inverse().transpose()
        } else {
            Mat3::IDENTITY
        };
        let base_vertex = scene.vertices.len();

        let mut uv_mask = vec![false; n_verts];
        for part in &mesh.parts {
            let mat_idx = asset.materials[part.material as usize] as usize;
            if materials.gpu.get(mat_idx).is_some_and(|g| g.flags & F_UV0_MAPS != 0) {
                let start = part.first_index as usize;
                let end = (start + part.index_count as usize).min(mesh.indices.len());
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
            let wp = linear * Vec3::from(mesh.positions[vi]) + translation;
            let wn = (nmat * Vec3::from(mesh.normals[vi])).normalize_or(Vec3::Y);
            let col = if uv_mask[vi] { pack_uv0_f16(mesh.uvs[vi]) } else { u32::MAX };
            world_pos.push(wp);
            world_nrm.push(wn);
            colors.push(col);
            scene.vertices.push(Vertex {
                pos: wp.to_array(),
                color: col,
                normal: eo_assets::glb::pack_normal(wn),
            });
        }

        let any_double = mesh.parts.iter().any(|p| asset.double_sided[p.material as usize]);
        let back_offset = if any_double {
            let off = n_verts as u32;
            for vi in 0..n_verts {
                scene.vertices.push(Vertex {
                    pos: world_pos[vi].to_array(),
                    color: colors[vi],
                    normal: eo_assets::glb::pack_normal(-world_nrm[vi]),
                });
            }
            Some(off)
        } else {
            None
        };

        for part in &mesh.parts {
            let first_index = scene.indices.len() as u32;
            let start = part.first_index as usize;
            let end = (start + part.index_count as usize).min(mesh.indices.len());
            let slice = &mesh.indices[start..end];
            if slice.is_empty() {
                continue;
            }
            let mut lo = Vec3::splat(f32::INFINITY);
            let mut hi = -lo;
            for &vi in slice {
                let p = world_pos[vi as usize];
                lo = lo.min(p);
                hi = hi.max(p);
            }
            scene.indices.extend_from_slice(slice);

            if asset.double_sided[part.material as usize]
                && let Some(off) = back_offset
            {
                for tri in slice.chunks_exact(3) {
                    scene.indices.push(tri[0] + off);
                    scene.indices.push(tri[2] + off);
                    scene.indices.push(tri[1] + off);
                }
            }

            let index_count = scene.indices.len() as u32 - first_index;
            let mat_idx = asset.materials[part.material as usize];
            let mut obj = GpuObject::new(kind, lo.to_array(), hi.to_array(), first_index, index_count, base_vertex as i32);
            obj.material = mat_idx;
            if materials.gpu.get(mat_idx as usize).is_some_and(|g| g.is_blend()) {
                obj.kind |= BLEND_BIT;
            }
            scene.objects.push(obj);
            stats.triangles += index_count as usize / 3;
        }
        stats.instances += 1;
        true
    }
}

#[cfg(test)]
mod kit_repeat_tests {
    use super::*;

    #[test]
    fn physical_materials_weather_only_tagged_signs() {
        let uv = F_UV0_MAPS;
        assert_eq!(uv0_sign_flags(uv, "panel:outdoor-sign@ffffff"), uv | F_UV0_SIGN);
        assert_eq!(uv0_sign_flags(uv, "door:stainless"), uv);
        assert_eq!(uv0_sign_flags(uv, "interior-sign"), uv);
        assert_eq!(uv0_sign_flags(0, "panel:outdoor-sign"), 0);
    }

    #[test]
    fn camera_model_import_bakes_only_the_default_morph_on_original_material() {
        use crate::cluster_draw::kit::ModelPages;
        use eo_assets::cache::{decode, encode};
        use glam::{DMat4, DVec3};
        use serde_json::json;
        use std::sync::atomic::AtomicUsize;

        // A raised centre in an otherwise planar grid. Include a second
        // instance on the same material with an explicit zero override.
        let n = 32u32;
        let mut pos = Vec::new();
        let mut delta = Vec::new();
        let mut indices = Vec::new();
        for y in 0..=n {
            for x in 0..=n {
                pos.push([x as f32, y as f32, 0.]);
                delta.push([0f32, 0., if (x, y) == (16, 16) { 1. } else { 0. }]);
                if x < n && y < n {
                    let i = y * (n + 1) + x;
                    let j = i + n + 1;
                    indices.extend([i, i + 1, j + 1, i, j + 1, j]);
                }
            }
        }
        let mut bin = bytemuck::cast_slice::<[f32; 3], u8>(&pos).to_vec();
        let span = bin.len();
        bin.extend_from_slice(bytemuck::cast_slice(&delta));
        bin.extend_from_slice(bytemuck::cast_slice(&indices));
        let doc = json!({
            "asset":{"version":"2.0"}, "scenes":[{"nodes":[0,1]}],
            "nodes":[{"mesh":0},{"mesh":0,"translation":[40,0,0],"weights":[0]}],
            "buffers":[{"byteLength":bin.len()}], "bufferViews":[{"buffer":0,"byteLength":bin.len()}],
            "accessors":[
                {"bufferView":0,"componentType":5126,"count":pos.len(),"type":"VEC3","min":[0,0,0],"max":[32,32,0]},
                {"bufferView":0,"byteOffset":span,"componentType":5126,"count":pos.len(),"type":"VEC3","min":[0,0,0],"max":[0,0,1]},
                {"bufferView":0,"byteOffset":2*span,"componentType":5125,"count":indices.len(),"type":"SCALAR"}
            ],
            "meshes":[{"weights":[0.5],"primitives":[
                {"attributes":{"POSITION":0},"indices":2,"material":0,"targets":[{"POSITION":1}]}
            ]}], "materials":[{}]
        });
        let bytes = gltf::binary::Glb {
            header: gltf::binary::Header { magic: *b"glTF", version: 2, length: 0 },
            json: serde_json::to_vec(&doc).unwrap().into(), bin: Some(bin.into()),
        }.to_vec().unwrap();
        let cold = eo_assets::glb::cook_glb(&bytes).unwrap();
        let warm = decode(&encode(&cold)).unwrap();
        assert_eq!(cold.posed_parts, [0]);
        assert_eq!(cold.positions.iter().filter(|v| v[2] == 0.5).count(), 1);
        let mut set = AuthoredSet::empty();
        set.materials.gpu.push(GpuMaterial::vertex_colour());
        let frame = eo_assets::placement::footprint_frame(
            &[DVec2::ZERO, DVec2::X, DVec2::ONE, DVec2::Y], 0,
        ).unwrap();
        set.buildings.push(AuthoredBuilding {
            id: "test".into(), record_key: "placement".into(), group: 7,
            asset: AssetRef { url: "grid.glb".into(), sha256: eo_assets::glb::sha256_hex(&bytes),
                bytes: bytes.len() as u64, storey: None },
            placement: Placement { world_from_model: DMat4::from_translation(DVec3::NEG_Z * 40.),
                frame, base_y: 0., drift_m: 0., lod_center: DVec3::ZERO, lod_radius: 100. },
            slot: ModelSlot { vertex_offset: 0, vertex_count: cold.positions.len() as u32,
                index_offset: 0, index_count: cold.indices.len() as u32, object_offset: 0, object_count: 1 },
            counts: GlbCounts { default_morph: true, ..Default::default() }, material_map: vec![1],
            prepared: Mutex::new(None), weather: Default::default(),
        });
        let arena = ArenaBase { vertex: 500, index: 900, object: 12 };
        for model in [&cold, &warm] {
            let mut up = model_upload(&set, 0, model, arena, &set.materials.gpu).unwrap();
            let submit = |up: &ModelUpload, offers| ModelPages::from_model(up, 900, &set.materials,
                &Arc::new(AtomicUsize::new(offers)), &set.buildings[0], model);
            for (offers, reduced) in [(0, true), (1 << 20, false)] {
                let pages = submit(&up, offers).unwrap();
                let (p, serial, paged) = pages.imported_part(&up, arena.object, arena.index).unwrap();
                assert_eq!(p.scene_id, arena.object);
                assert_eq!((p.original_material, p.resolved_material), (0, 1));
                assert!(!p.rigid);
                assert_eq!(serial, Some(p.baked_serial()));
                assert_eq!(paged, reduced);
            }
            let stale = submit(&up, 1 << 20).unwrap();
            up.vertices[0].pos[0] += 0.125;
            assert!(stale.imported_part(&up, arena.object, arena.index).is_none());
            up.vertices[0].pos[0] -= 0.125;
            up.vertices[0].normal = 26 << 24;
            assert!(submit(&up, 0).is_none(), "shader motion must retain ordinary ownership");
        }
    }

    #[test]
    fn multipart_mask_cutoffs_survive_cache_placement_and_ordinary_fallback() {
        use crate::cluster_geometry::submission::{State, validate_and_cook};
        use eo_assets::cache::{decode, encode};
        use glam::{DMat4, DVec3};
        use serde_json::json;

        // Adjacent thresholds straddle the same constant alpha on two
        // equally named primitives. Each part has four faces for admission.
        let threshold = f32::from_bits(0.5f32.to_bits() + 1);
        let mask = |cutoff: f32| json!({
            "name": "mesh-screen", "alphaMode": "MASK", "alphaCutoff": cutoff,
            "pbrMetallicRoughness": {"baseColorFactor": [1, 1, 1, 0.5]}
        });
        let mut bin = Vec::new();
        for x in [0f32, 2.] {
            for v in [x, 0., 0., x + 1., 0., 0., x, 1., 0., x, 0., 1.] {
                bin.extend(v.to_le_bytes());
            }
        }
        bin.extend([0, 2, 1, 1, 2, 3, 0, 1, 3, 0, 3, 2]);
        let doc = json!({
            "asset":{"version":"2.0"}, "scenes":[{"nodes":[0]}], "nodes":[{"mesh":0}],
            "buffers":[{"byteLength":bin.len()}], "bufferViews":[{"buffer":0,"byteLength":bin.len()}],
            "accessors":[
                {"bufferView":0,"componentType":5126,"count":4,"type":"VEC3","min":[0,0,0],"max":[1,1,1]},
                {"bufferView":0,"byteOffset":48,"componentType":5126,"count":4,"type":"VEC3","min":[2,0,0],"max":[3,1,1]},
                {"bufferView":0,"byteOffset":96,"componentType":5121,"count":12,"type":"SCALAR"}
            ],
            "meshes":[{"primitives":[
                {"attributes":{"POSITION":0},"indices":2,"material":0},
                {"attributes":{"POSITION":1},"indices":2,"material":1}
            ]}],
            "materials":[mask(0.5), mask(threshold)]
        });
        let bytes = gltf::binary::Glb {
            header: gltf::binary::Header { magic: *b"glTF", version: 2, length: 0 },
            json: serde_json::to_vec(&doc).unwrap().into(),
            bin: Some(bin.into()),
        }.to_vec().unwrap();
        let source = eo_assets::glb::cook_glb(&bytes).unwrap();
        let cached = decode(&encode(&source)).unwrap();
        let asset = AssetRef {
            url: "shared.glb".into(), sha256: eo_assets::glb::sha256_hex(&bytes),
            bytes: bytes.len() as u64, storey: None,
        };
        let kit = KitLibrary::load().unwrap();
        let frame = eo_assets::placement::footprint_frame(
            &[DVec2::ZERO, DVec2::X, DVec2::ONE, DVec2::Y], 0,
        ).unwrap();
        for (advanced, order) in [(false, [0, 1]), (false, [1, 0]), (true, [0, 1]), (true, [1, 0])] {
            let mut set = AuthoredSet::empty();
            set.materials.gltf_materials = advanced;
            let mut vertices = Vec::new();
            let mut indices = Vec::new();
            let mut objects = Vec::new();
            let mut parts = Vec::new();
            for (i, model) in [&source, &cached].into_iter().enumerate() {
                assert_eq!(model.materials[1].alpha_cutoff, threshold);
                let mut rows = [0; 2];
                for j in order {
                    rows[j] = set.materials.resolve(&kit, &model.materials[j]);
                }
                assert_ne!(rows[0], rows[1]);
                let origin = DVec3::X * (i as f64 * 4.);
                let record = format!("instance-{i}");
                set.buildings.push(AuthoredBuilding {
                    id: record.clone(), record_key: record.clone(), asset: asset.clone(),
                    placement: Placement {
                        world_from_model: DMat4::from_translation(origin), frame, base_y: 0., drift_m: 0.,
                        lod_center: origin, lod_radius: 4.,
                    },
                    group: i as u32,
                    slot: ModelSlot {
                        vertex_offset: vertices.len() as u32, vertex_count: model.positions.len() as u32,
                        index_offset: indices.len() as u32, index_count: model.indices.len() as u32,
                        object_offset: objects.len() as u32, object_count: 2,
                    },
                    counts: GlbCounts::default(), material_map: rows.to_vec(),
                    prepared: Mutex::new(None), weather: Default::default(),
                });
                let upload = model_upload(&set, i, model, ArenaBase::default(), &set.materials.gpu).unwrap();
                for (j, o) in upload.objects.iter().enumerate() {
                    assert_eq!(o.material, rows[j]);
                    assert_eq!(o.kind & BLEND_BIT != 0, j == 1);
                    assert_eq!(set.materials.gpu[o.material as usize].base[3], if j == 0 { 1. } else { 0. });
                    let mut p = model_primitive(
                        &asset.url, &record, &asset.sha256, j, model.parts[j].material, o.material,
                    ).unwrap();
                    p.scene_id = objects.len() as u32;
                    parts.push(p);
                    objects.push(*o);
                }
                vertices.extend(upload.vertices);
                indices.extend(upload.indices);
            }
            assert_eq!(set.materials.factor_materials, 2);
            assert_ne!(parts[0].key.object, parts[2].key.object);
            let (batch, cooked) = validate_and_cook(
                &vertices, &indices, &objects, &set.materials, &parts, None, true,
            ).unwrap();
            assert!(cooked.page_report.applied);
            assert_eq!(cooked.object_ids, [0, 2]);
            for id in [0, 2] {
                assert!(cooked.clusters.iter().any(|c| c.object_id == id));
            }
            for p in &parts {
                let binding = batch.registration(p.scene_id).unwrap();
                assert_eq!(binding.primitive, p);
                assert_eq!(p.original_material, p.key.part);
                assert_eq!(binding.state, if p.key.part == 0 { State::Rigid } else { State::Ordinary });
            }

            // Signed zero expresses one threshold. A malformed import must
            // never inherit a valid opaque row, even when the name matches.
            let mut mask = source.materials[0].clone();
            mask.alpha_cutoff = 0.;
            let zero = set.materials.resolve(&kit, &mask);
            mask.alpha_cutoff = -0.;
            assert_eq!(set.materials.resolve(&kit, &mask), zero);
            for bad in [-1., f32::NAN, f32::INFINITY] {
                mask.alpha_cutoff = bad;
                let row = set.materials.resolve(&kit, &mask);
                assert!(set.materials.gpu[row as usize].is_blend());
            }
        }
    }

    #[test]
    fn static_model_curvature_preserves_ray_admission_and_station_tags() {
        use crate::rt_gi::lumen::scene::source::Source;
        use crate::rt_scene::nanite::Model;
        use eo_assets::glb::{CookedModel, CookedPart, pack_normal_with_curv, unpack_normal_curv};
        use glam::{DMat4, DVec3};

        let normal = |c| pack_normal_with_curv([0., 1., 0.], c);
        let mut model = CookedModel {
            positions: vec![[0.; 3], [1., 0., 0.], [0., 1., 0.], [0., 0., 1.]],
            indices: vec![0, 2, 1, 1, 2, 3, 0, 1, 3, 0, 3, 2],
            parts: vec![CookedPart {
                material: 0, first_index: 0, index_count: 12, min: [0.; 3], max: [1.; 3],
            }],
            ..Default::default()
        };
        let mut set = AuthoredSet::empty();
        let frame = eo_assets::placement::footprint_frame(
            &[DVec2::ZERO, DVec2::X, DVec2::ONE, DVec2::Y], 0,
        ).unwrap();
        set.buildings.push(AuthoredBuilding {
            id: "static".into(), record_key: "static".into(),
            asset: AssetRef { url: "static.glb".into(), sha256: "0".repeat(64), bytes: 0, storey: None },
            placement: Placement {
                world_from_model: DMat4::IDENTITY, frame, base_y: 0., drift_m: 0.,
                lod_center: DVec3::ZERO, lod_radius: 2.,
            },
            group: 7,
            slot: ModelSlot {
                vertex_offset: 0, vertex_count: 4, index_offset: 0, index_count: 12,
                object_offset: 0, object_count: 1,
            },
            counts: GlbCounts::default(), material_map: vec![0],
            prepared: Mutex::new(None), weather: Default::default(),
        });
        let direct = |up: &ModelUpload| Model::direct(&up.objects, 7, Source {
            vertices: &up.vertices, indices: &up.indices, vertex_at: 0, index_at: 0,
        }, &set.materials.gpu);
        for samples in [[24, 25, 26, -26], [23, 27, 0, 118], [-127, -24, 119, 127]] {
            model.normals = samples.map(normal).to_vec();
            let mut up = model_upload(&set, 0, &model, ArenaBase::default(), &set.materials.gpu).unwrap();
            assert_eq!(direct(&up).unwrap().geoms[0].index_count, 12);
            for (v, c) in up.vertices.iter().zip(samples) {
                let stored = unpack_normal_curv(v.normal);
                assert_eq!(v.normal & 0x00ff_ffff, normal(c) & 0x00ff_ffff);
                assert!(!(24..=26).contains(&stored));
                if (24..=26).contains(&c) {
                    assert_eq!(stored.abs_diff(c), (c - 23).min(27 - c) as u8);
                } else {
                    assert_eq!(stored, c.clamp(-118, 118));
                }
            }
            // Deliberate step data must still force the ordinary fallback.
            up.vertices[1].normal = normal(26);
            assert!(direct(&up).is_none());
        }
    }

    #[test]
    fn continuous_pavilion_preserves_flat_faces_and_panel_joints() {
        // sf-building-112072207. The source endpoints are rounded to the
        // same snorm8 values as the model upload, before interpolation.
        let vertex = |x, y, z, nx: i8, nz: i8| Vertex {
            pos: [x, y, z],
            normal: (nx as u8 as u32) | ((nz as u8 as u32) << 16),
            color: u32::MAX,
        };
        let a = vertex(-4952.9785, 54.0, -3284.4558, -20, 125);
        let b = vertex(-4951.52, 54.0, -3284.344, 0, 127);
        let c = vertex(-4951.52, 56.0, -3284.344, 0, 127);
        assert!(continuous_finish("painted-stucco@ecd3a2"));
        assert!(continuous_finish("anodized-aluminium*0.7~0.6"));
        assert!(continuous_finish("painted-concrete"));
        assert!(continuous_finish("cast-stone-trim"));
        for jointed in ["brick-running-bond", "standing-seam-metal", "glazed-tile", "window-glass"] {
            assert!(!continuous_finish(jointed), "{jointed}");
        }
        assert!(!continuous_finish("granite-panel"));
        assert!(!continuous_finish("brick"));
        assert!(smooth_upright(&[a, b, c], &[0, 1, 2]));
        let flat = Vertex { normal: b.normal, ..a };
        assert!(!smooth_upright(&[flat, b, c, a], &[0, 1, 2, 3, 3, 3]));
        let mut run = [a, b, c, flat, b, c];
        mark_smooth_walls(&mut run, &[0, 1, 2, 3, 4, 5]);
        assert_eq!(run[0].normal, a.normal | CURVED_FINISH);
        assert_eq!(run[2].normal, c.normal | CURVED_FINISH);
        assert_eq!(&run[3..], &[flat, b, c]);
        let top = Vertex { normal: eo_assets::glb::pack_normal(Vec3::Y), ..c };
        assert!(!smooth_upright(&[a, b, top], &[0, 1, 2]));
    }

    #[test]
    fn a_finish_key_reads_its_repeat_and_contrast() {
        assert_eq!(kit_repeat("limestone-ashlar"), ("limestone-ashlar", 1.0, 1.0));
        assert_eq!(kit_repeat("limestone-ashlar*3.300"), ("limestone-ashlar", 3.3, 1.0));
        assert_eq!(kit_repeat("limestone-ashlar*3.300~0.500"), ("limestone-ashlar", 3.3, 0.5));
        // a malformed scale is the plain finish's
        assert_eq!(kit_repeat("cast-stone*x"), ("cast-stone", 1.0, 1.0));
    }

    #[test]
    fn uv0_hero_library_cooks_deduplicates_rebases_and_instances_cleanly() {
        use eo_assets::park_models::{DecodedImage, ParkAssetMaterial, ParkAssetMesh, ParkAssetPart};
        let make_mesh = |alpha_mode: AlphaMode, name: &str| ParkAssetMesh {
            positions: vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            normals: vec![[0.0, 0.0, 1.0]; 3],
            uvs: vec![[0.25, 0.75], [0.5, 0.25], [0.75, 0.5]],
            indices: vec![0, 1, 2],
            parts: vec![ParkAssetPart {
                material: 0,
                first_index: 0,
                index_count: 3,
                min: [0.0, 0.0, 0.0],
                max: [1.0, 1.0, 0.0],
            }],
            materials: vec![ParkAssetMaterial {
                name: name.into(),
                base_color: [1.0, 1.0, 1.0, 0.6],
                metallic: 0.2,
                roughness: 0.35,
                emissive: [0.0; 3],
                emissive_strength: 1.0,
                alpha_mode,
                alpha_cutoff: 0.5,
                double_sided: false,
                albedo: Some(DecodedImage { width: 4, height: 4, rgba: flat_rgba_u8([180, 90, 60, 255], 4) }),
                normal: Some(DecodedImage { width: 4, height: 4, rgba: flat_rgba_u8([128, 128, 255, 255], 4) }),
                orm: Some(DecodedImage { width: 4, height: 4, rgba: flat_rgba_u8([255, 90, 51, 255], 4) }),
            }],
            min: [0.0, 0.0, 0.0],
            max: [1.0, 1.0, 0.0],
            missing_uv_primitives: 0,
        };

        let mut table = MaterialTable::new();
        assert!(!table.has_uv0_maps());
        assert!(!table.has_alpha_mask());

        let mut lib = Uv0HeroLibrary::new("hero-test/");
        lib.insert_mesh("bench_a", make_mesh(AlphaMode::Opaque, "steel"), false, &mut table);
        lib.insert_mesh("bench_b", make_mesh(AlphaMode::Opaque, "steel"), false, &mut table);
        lib.insert_mesh("globe", make_mesh(AlphaMode::Blend, "frosted_glass"), false, &mut table);
        // a lamp's face is given in cd/m2 and drawn at that luminance; any other glow stays as authored
        for (name, flag, strength) in [("lamp:nits", F_TRUE_NITS, 1.0 / eo_look::phys::lux_per_unit() as f32), ("lamp", 0, 1.0)] {
            let mut lamp = make_mesh(AlphaMode::Opaque, name);
            (lamp.materials[0].emissive, lamp.materials[0].emissive_strength) = ([1.0, 0.5, 0.25], 14150.0);
            lib.insert_mesh(name, lamp, false, &mut table);
            let got = table.gpu[lib.get(name).unwrap().materials[0] as usize];
            assert_eq!(got.flags & F_TRUE_NITS, flag, "{name}");
            assert!((got.emissive[0] - 14150.0 * strength).abs() < 1e-3 * 14150.0 * strength, "{name}: {:?}", got.emissive);
        }
        assert!(table.has_uv0_maps());
        assert!(!table.has_alpha_mask());
        assert_eq!(lib.len(), 5);
        assert_eq!(lib.texture_layer_count(), 1, "identical 512px PBR maps deduplicate to 1 layer");

        lib.bind_texture_layers(&mut table, 25);
        lib.bind_texture_layers(&mut table, 25); // idempotent
        let bench_mat = lib.get("bench_a").unwrap().materials[0] as usize;
        let globe_mat = lib.get("globe").unwrap().materials[0] as usize;
        assert_eq!(table.gpu[bench_mat].layer, 25);
        assert_eq!(table.gpu[globe_mat].layer, 25);
        assert_ne!(table.gpu[globe_mat].flags & (F_UV0_MAPS | F_BLEND | F_GLASS), 0);

        let mut scene = crate::scene::Scene {
            vertices: Vec::new(),
            indices: Vec::new(),
            objects: Vec::new(),
            stats: Default::default(),
            world_min: [0.0; 3],
            world_max: [0.0; 3],
        };
        let mut stats = Uv0HeroStats::default();
        assert!(lib.append_instance(&mut scene, &table, "bench_a", Uv0HeroPlacement::new([10.0, 2.0, -5.0], 0.0).with_kind(ObjectKind::Model), &mut stats));
        assert!(lib.append_instance(&mut scene, &table, "globe", Uv0HeroPlacement::new([12.0, 2.0, -5.0], 1.57).with_kind(ObjectKind::LandmarkNoShadow), &mut stats));
        assert!(!lib.append_instance(&mut scene, &table, "missing", Uv0HeroPlacement::new([0.0; 3], 0.0), &mut stats));
        assert_eq!(stats.instances, 2);
        assert_eq!(stats.triangles, 2);
        assert_eq!(scene.objects[0].kind, ObjectKind::Model as u32);
        assert_eq!(scene.objects[1].kind, (ObjectKind::LandmarkNoShadow as u32) | BLEND_BIT);
        assert_eq!(scene.vertices[0].color, pack_uv0_f16([0.25, 0.75]));
    }

    #[test]
    fn semantic_glass_and_metallic_tags_bind_expected_flags_and_metalness() {
        assert_eq!(semantic_material_tag("window:glass@d8ecf4"), Some("glass"));
        assert_eq!(semantic_material_tag("railing:metallic"), Some("metallic"));
        assert_eq!(semantic_material_tag("plain_wall"), None);
        assert!(is_glass_material_name("canopy:glass", AlphaMode::Opaque));
        assert!(!is_glass_material_name("clear_pane", AlphaMode::Blend));
        assert!(is_glass_material_name("clear_glass", AlphaMode::Blend));
        assert!(!is_glass_material_name("glass_frame", AlphaMode::Opaque));
        assert!(is_bare_metallic_tag("trim:metallic"));
        assert!(is_bare_metallic_tag("cap:chrome"));
        assert!(!is_bare_metallic_tag("pole:painted-metal"));

        let kit = KitLibrary::load().expect("kit specs");
        let mut table = MaterialTable::new();

        let mat_with = |name: &str, alpha_mode: AlphaMode, base_a: f32, metallic: f32, roughness: f32| CookedMaterial {
            extension_maps: Vec::new(),
            extensions: Default::default(),
            name: name.into(),
            base_color: [0.4, 0.5, 0.55, base_a],
            metallic,
            roughness,
            emissive: [0.0; 3],
            emissive_strength: 1.0,
            alpha_mode,
            alpha_cutoff: 0.5,
            double_sided: false,
        };

        let g_blend = table.resolve(&kit, &mat_with("canopy:glass", AlphaMode::Blend, 0.25, 0.0, 0.06)) as usize;
        assert_eq!(table.gpu[g_blend].flags & (F_GLASS | F_BLEND), F_GLASS | F_BLEND);
        assert!((table.gpu[g_blend].thin_absorption - 0.06).abs() < 1e-6);

        let g_opaque = table.resolve(&kit, &mat_with("spandrel:glass", AlphaMode::Opaque, 1.0, 0.0, 0.08)) as usize;
        assert_eq!(table.gpu[g_opaque].flags & F_GLASS, F_GLASS);
        assert_eq!(table.gpu[g_opaque].flags & F_BLEND, 0);

        let g_prefix = table.resolve(&kit, &mat_with("glass_custom", AlphaMode::Opaque, 0.35, 0.0, 0.05)) as usize;
        assert_eq!(table.gpu[g_prefix].flags & (F_GLASS | F_BLEND), F_GLASS | F_BLEND);

        let m_bare = table.resolve(&kit, &mat_with("trim:metallic", AlphaMode::Opaque, 1.0, 0.0, 0.28)) as usize;
        assert!(table.gpu[m_bare].params[1] >= 0.85, "explicit :metallic tag must bind bare-metal reflectance");
        assert!((table.gpu[m_bare].params[0] - 0.28).abs() < 1e-6);

        let m_paint = table.resolve(&kit, &mat_with("pole:painted-metal", AlphaMode::Opaque, 1.0, 0.0, 0.45)) as usize;
        assert!(table.gpu[m_paint].params[1] < 0.01, ":painted-metal keeps dielectric metallicFactor");
    }

    #[test]
    fn mip_chain_normal_orm_applies_toksvig_only_when_enabled() {
        let res = 16usize;
        let orm: Vec<u8> = [255u8, 64, 0, 255].repeat(res * res); // base roughness ~0.251
        let flat_nrm: Vec<u8> = [128u8, 128, 255, 255].repeat(res * res);
        let mut bumpy_nrm = Vec::with_capacity(res * res * 4);
        for y in 0..res {
            for x in 0..res {
                let sign = if (x + y) & 1 == 0 { 1.0f32 } else { -1.0f32 };
                let nx = 0.5736 * sign; // +/-35 deg tilt
                let nz = (1.0 - nx * nx).sqrt();
                bumpy_nrm.extend_from_slice(&[
                    ((nx * 0.5 + 0.5) * 255.0).round() as u8,
                    128,
                    ((nz * 0.5 + 0.5) * 255.0).round() as u8,
                    255,
                ]);
            }
        }

        let prev = eo_assets::cc0::rough_mips();

        eo_assets::cc0::set_rough_mips(false);
        let (off_n, off_o) = mip_chain_normal_orm(&bumpy_nrm, &orm, res);
        assert_eq!(off_n, mip_chain(&bumpy_nrm, res, false));
        assert_eq!(off_o, mip_chain(&orm, res, false));

        eo_assets::cc0::set_rough_mips(true);
        let (_, flat_o) = mip_chain_normal_orm(&flat_nrm, &orm, res);
        let (_, bumpy_o) = mip_chain_normal_orm(&bumpy_nrm, &orm, res);
        eo_assets::cc0::set_rough_mips(prev);

        // Flat normals keep roughness unchanged at coarse mips.
        assert!((flat_o[2][1] as i32 - 64).abs() <= 2, "flat normal mip2 rough={}", flat_o[2][1]);
        // Bumpy checkerboard normals must widen ORM.g significantly at coarse mips.
        assert!(
            bumpy_o[2][1] > flat_o[2][1] + 40,
            "Toksvig should widen bumpy ORM.g (bumpy={}, flat={})",
            bumpy_o[2][1],
            flat_o[2][1]
        );
    }
}
