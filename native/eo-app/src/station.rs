//! (`--subway-art`, with `--subway`; off by default) Embarcadero station drawn as its
//! Blender art: `scripts/blender-subway/build_embarcadero.py --export` builds the
//! station over the deck's own layout (eo-landmarks `subway_layout`), bakes its 743
//! tube lamps' light in Cycles into each vertex, and writes the GLB and its sidecar
//! to `public/assets/stations/embarcadero/`. Loaded here hash-verified, as the house
//! and the market are, and checked against the layout this build's deck makes, so the
//! art stands on the collision (`eo_landmarks::subway_deck`).
//!
//! Each vertex carries its light pass in its colour (E = sqrt(L / (1 + L)) per channel,
//! the sidecar's `bake.encoding`) and normal w byte [`BAKED_W`]: draw.wgsl `st_baked_light`
//! (`// sf:STATION`) lights it by that alone. The deck stops drawing what the art covers
//! (`eo_landmarks::features::subway_art`); its walk and barriers stay.

use anyhow::{Context, Result, ensure};
use eo_assets::{AssetRef, CookedModel};
use glam::Vec3;
use eo_render::authored::{F_BLEND, F_GLASS, F_THIN_GLASS, GpuMaterial, MaterialTable};
use eo_render::scene::{BLEND_BIT, GpuObject, ObjectKind, Scene, Vertex};
use serde::Deserialize;
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::path::Path;

const DIR: &str = "public/assets/stations/embarcadero";
const PROVENANCE_FILE: &str = "embarcadero-station.provenance.json";
/// Each textured material's recipe (build_embarcadero.py `--texture-spec`), beside the GLB.
const TEXTURES_FILE: &str = "embarcadero-station.textures.json";
/// High-resolution UV0 station sign & backlit ad poster images + SHA-256 manifest (`build_station_signs.py`).
const SIGNS_DIR: &str = "public/assets/stations/embarcadero/signs";
const SIGNS_PROVENANCE_FILE: &str = "signs.provenance.json";
/// Curated real-time clustered practicals, parallax cubemap probes & level `InteriorVolume`s (`build_embarcadero.py`).
const LIGHTS_FILE: &str = "embarcadero-lights.json";
/// Minimum HDR emissive radiance for smoked-acrylic LED arrival signs so active dots exceed `sky_bloom.wgsl`'s threshold.
const LED_SIGN_HDR_MIN_EMISSIVE: f32 = 3.15;
/// The station the art draws (`eo_landmarks::subway::station`).
pub const STATION: &str = "Embarcadero";
/// Normal w byte of a baked vertex (draw.wgsl `ST_BAKED_W`).
pub const BAKED_W: u32 = 24;
/// Normal w byte of a UV0-mapped station sign / backlit poster vertex (draw.wgsl `ST_SIGN_W`).
pub const SIGN_W: u32 = 25;
/// Normal w byte of a moving interior escalator step vertex (draw.wgsl `ST_ESC_W`).
pub const ESC_W: u32 = 26;
/// GLB material name for hinged Next-Gen BART clear polycarbonate faregate door leaves.
#[allow(dead_code)]
const FAREGATE_DOOR_MAT: &str = "faregate_glass_door";
/// Maximum faregate door swing angle when fully open (radians, ~85 deg).
#[allow(dead_code)]
pub const FAREGATE_MAX_SWING_RAD: f32 = 1.48;
/// The cull cell (m): each material's triangles are cut into objects this wide in
/// plan, so the frustum and occlusion culls skip what the eye cannot see of a box
/// over 200 m long. INFERRED (a few columns' bays; a few hundred objects).
const CELL_M: f32 = 16.0;
/// The camera's exposure below the street (sky.rs `StationZone`): the look-dev renders'
/// (Blender's AgX at -0.2 EV over the baked units, `build_embarcadero.py`). INFERRED until
/// matched against the reference photos in the game's own camera.
pub const STATION_EXPOSURE: f64 = 0.870_550_563; // 2^-0.2

/// Concourse dropped coffered ceiling height above concourse floor (matches build_embarcadero.py DROPPED_CONCOURSE).
pub const DROPPED_CONCOURSE_M: f64 = 4.55;
/// Plan margin around street stairwell openings included in `StationZone` (m) for smooth descent exposure.
const OPENING_ZONE_MARGIN_M: f32 = 1.0;

#[derive(Deserialize)]
struct Joints {
    tile_m: [f32; 2],
    width_m: f32,
    colour: [f32; 3],
}

#[derive(Deserialize)]
struct Rough {
    base: f32,
    gain: f32,
}

/// One material's recipe, as the look-dev draws it (build_embarcadero.py `material`).
#[derive(Deserialize)]
struct TexSpec {
    set: String,
    repeat_m: f32,
    albedo: [f32; 3],
    flatten: f32,
    saturation: f32,
    tile_tone: Option<[f32; 3]>,
    tile_shift: Option<[f32; 2]>,
    joints: Option<Joints>,
    roughness: Rough,
    normal: f32,
    /// Optional metalness override (keeps GLB material's own metalness when omitted).
    #[serde(default)]
    metalness: Option<f32>,
    /// Optional physical grout bevel normal + crevice AO strength (defaults to 1.0 when `joints` is set).
    #[serde(default)]
    grout_depth: Option<f32>,
    /// Optional matte grout roughness (defaults to 0.92 when `joints` is set).
    #[serde(default)]
    grout_rough: Option<f32>,
    /// Optional CC0 AO + height-cavity weight (defaults to 0.65).
    #[serde(default)]
    ao: Option<f32>,
    /// Optional foot-traffic / wear roughness modulation (auto on walkable floors when omitted).
    #[serde(default)]
    rough_scuff: Option<f32>,
}

#[derive(Deserialize)]
struct TexFile {
    materials: BTreeMap<String, TexSpec>,
}

/// The station's textured materials: its axis in plan and each material's index and recipe, resolved to
/// the CC0 layers once the sets are fixed (`resolve`).
pub struct Textures {
    axis: [f32; 2],
    specs: Vec<(u32, TexSpec)>,
}

impl Textures {
    /// The CC0 sets the recipes draw.
    pub fn sets(&self) -> impl Iterator<Item = &str> {
        self.specs.iter().map(|(_, t)| t.set.as_str())
    }

    /// The table for the shaders (eo-render station.rs), each recipe on its set's layer (`layer_of`:
    /// eo-render cc0.rs); a set not loaded leaves its material untextured.
    pub fn resolve(&self, layer_of: impl Fn(&str) -> Option<u32>) -> ([f32; 2], Vec<eo_render::station::StationTexture>) {
        let mut extras = Vec::new();
        let v = self
            .specs
            .iter()
            .filter_map(|(mi, t)| {
                let layer = layer_of(&t.set)?;
                let j = t.joints.as_ref();
                let def = eo_render::station::StationTextureExtra::DEFAULT;
                extras.push(eo_render::station::StationTextureExtra {
                    material: *mi,
                    metalness: t.metalness.unwrap_or(def.metalness),
                    grout_depth: t.grout_depth.unwrap_or(def.grout_depth),
                    grout_rough: t.grout_rough.unwrap_or(def.grout_rough),
                    ao: t.ao.unwrap_or(def.ao),
                    rough_scuff: t.rough_scuff.unwrap_or(def.rough_scuff),
                });
                Some(eo_render::station::StationTexture {
                    material: *mi,
                    layer,
                    repeat_m: t.repeat_m,
                    albedo: t.albedo,
                    flatten: t.flatten,
                    saturation: t.saturation,
                    tile_tone: t.tile_tone.unwrap_or([0.0, 0.0, 1.0]),
                    tile_shift: t.tile_shift.unwrap_or([0.0, 0.0]),
                    joints: j.map_or([0.0; 3], |j| [j.tile_m[0], j.tile_m[1], j.width_m]),
                    joint_colour: j.map_or([0.0; 3], |j| j.colour),
                    rough_base: t.roughness.base,
                    rough_gain: t.roughness.gain,
                    normal: t.normal,
                })
            })
            .collect();
        eo_render::station::set_extras(extras);
        (self.axis, v)
    }
}

/// (`--no-station-textures`) the station's materials flat, as before its textures.
pub fn textures_on() -> bool {
    !std::env::args().any(|a| a == "--no-station-textures")
}

#[derive(Deserialize)]
struct Bake {
    encoding: String,
}

#[derive(Deserialize)]
struct Provenance {
    url: String,
    sha256: String,
    bytes: u64,
    layout_sha256: String,
    bake: Bake,
}

#[derive(Deserialize)]
struct SignEntry {
    material: String,
    file: String,
    kind: String,
    width: u32,
    height: u32,
    bytes: u64,
    sha256: String,
    #[serde(default)]
    emissive: Option<f32>,
}

#[derive(Deserialize)]
struct SignsProvenance {
    version: String,
    signs: Vec<SignEntry>,
}

/// One level's `InteriorVolume` descriptor exported in `embarcadero-lights.json`.
#[derive(Clone, Debug, Deserialize)]
#[allow(dead_code)]
pub struct StationVolumeSpec {
    pub id: String,
    pub level: i32,
    pub origin_xz: [f64; 2],
    pub across_xz: [f64; 2],
    pub back_xz: [f64; 2],
    pub extent_xz: [f64; 2],
    pub floor_y: f64,
    pub ceil_y: f64,
    pub seal_sun: bool,
    pub seal_sky: bool,
    pub depth_haze: bool,
    pub micro_ao: bool,
    pub parallax_probe: bool,
    pub tube_spec: bool,
    pub portal_fade_m: f32,
    pub ambient_bounce_rgb: [f32; 3],
    pub base_irrad: f32,
    pub haze_rgb: [f32; 3],
    pub haze_density: f32,
    pub probe_box_min: [f32; 3],
    pub probe_box_max: [f32; 3],
    pub probe_slot: f32,
    pub exposure_target: f32,
}

/// One parallax-corrected local reflection cubemap probe box exported in `embarcadero-lights.json`.
#[derive(Clone, Debug, Deserialize)]
#[allow(dead_code)]
pub struct StationProbeSpec {
    pub id: String,
    pub level: i32,
    pub pos: [f32; 3],
    pub box_min: [f32; 3],
    pub box_max: [f32; 3],
    pub radius_m: f32,
}

/// One curated real-time clustered practical luminaire exported in `embarcadero-lights.json`.
#[derive(Clone, Debug, Deserialize)]
#[allow(dead_code)]
pub struct StationPracticalSpec {
    pub id: String,
    pub level: i32,
    pub pos: [f32; 3],
    pub dir: [f32; 3],
    pub tube_kind: String,
    pub half_len_m: f32,
    pub range_m: f32,
    pub color_rgb: [f32; 3],
    pub candela: f32,
    pub shadow: bool,
}

/// Curated Embarcadero lighting, local cubemap probes, and level `InteriorVolume` specs (`embarcadero-lights.json`).
#[derive(Clone, Debug, Deserialize)]
#[allow(dead_code)]
pub struct StationLights {
    pub version: String,
    pub layout_sha256: String,
    pub volumes: Vec<StationVolumeSpec>,
    pub probes: Vec<StationProbeSpec>,
    pub lights: Vec<StationPracticalSpec>,
}

impl StationLights {
    /// The lights as exported (on the deck at the street's old datum) moved down by `drop`
    /// metres with the station (`--one-ground`, `Station::load`); 0: as exported.
    fn moved_down(mut self, drop: f64) -> Self {
        if drop == 0.0 {
            return self;
        }
        let d = drop as f32;
        for v in &mut self.volumes {
            v.floor_y -= drop;
            v.ceil_y -= drop;
            v.probe_box_min[1] -= d;
            v.probe_box_max[1] -= d;
        }
        for p in &mut self.probes {
            p.pos[1] -= d;
            p.box_min[1] -= d;
            p.box_max[1] -= d;
        }
        for l in &mut self.lights {
            l.pos[1] -= d;
        }
        self
    }

    /// Where a level's space ends: at the floor of the level above it where only the slab lies
    /// between (its edge stands open to the escalators' well). In the gap the slab's edge belonged to
    /// no level: the sky lit it, and below the concourse, where the sun casts no shadows, the sun.
    fn top_of(&self, level: &StationVolumeSpec) -> f64 {
        const SLAB_M: f64 = 1.5;
        let over = self.volumes.iter().map(|v| v.floor_y).filter(|f| (0.0..SLAB_M).contains(&(f - level.ceil_y)));
        over.fold(None, |a: Option<f64>, f| Some(a.map_or(f, |a| a.min(f)))).unwrap_or(level.ceil_y)
    }

    /// Convert the 3 station level descriptors (Concourse `-1`, Muni `-2`, BART `-3`) into GPU `InteriorVolume`s.
    pub fn interior_volumes(&self) -> Vec<eo_render::interior_volumes::InteriorVolume> {
        use eo_render::interior_volumes::{
            IV_DEPTH_HAZE, IV_MICRO_AO, IV_PARALLAX_PROBE, IV_SEAL_SKY, IV_SEAL_SUN, IV_TUBE_SPEC, InteriorVolume,
        };
        self.volumes
            .iter()
            .filter_map(|v| {
                // (`--interior-light`) a level under the street: closed, clear air (the authored haze is a
                // radiance on the indoor scale: beside lamps in lux, a blue veil), no fixed fill
                if eo_render::room_base::asked() && v.seal_sun && v.seal_sky {
                    let room = eo_render::room_base::RoomSpec {
                        origin: v.origin_xz,
                        across: v.across_xz,
                        back: v.back_xz,
                        size: v.extent_xz,
                        floor: v.floor_y,
                        top: self.top_of(v),
                        closed: true,
                        tubes: v.tube_spec,
                        ..Default::default()
                    };
                    return room.volume(None).map(|r| r.with_probe_box(v.probe_box_min, v.probe_box_max, v.probe_slot));
                }
                let mut flags = 0u32;
                if v.seal_sun {
                    flags |= IV_SEAL_SUN;
                }
                if v.seal_sky {
                    flags |= IV_SEAL_SKY;
                }
                if v.depth_haze && v.haze_density > 0.0 {
                    flags |= IV_DEPTH_HAZE;
                }
                if v.micro_ao {
                    flags |= IV_MICRO_AO;
                }
                if v.parallax_probe {
                    flags |= IV_PARALLAX_PROBE;
                }
                if v.tube_spec {
                    flags |= IV_TUBE_SPEC;
                }
                let mut vol = InteriorVolume::from_basis(v.origin_xz, v.across_xz, v.back_xz, v.extent_xz, v.floor_y, v.ceil_y, flags)?
                    .with_portal_fade(v.portal_fade_m)
                    .with_ambient_floor(v.ambient_bounce_rgb, v.base_irrad)
                    .with_probe_box(v.probe_box_min, v.probe_box_max, v.probe_slot)
                    .with_exposure_target(v.exposure_target);
                if v.depth_haze && v.haze_density > 0.0 {
                    vol = vol.with_haze(v.haze_rgb, v.haze_density);
                }
                Some(vol)
            })
            .collect()
    }

    /// Convert the 5 station parallax-corrected local cubemap probe boxes into `probe_grid::InteriorProbe`s.
    pub fn interior_probes(&self) -> Vec<eo_render::probe_grid::InteriorProbe> {
        self.probes
            .iter()
            .map(|p| eo_render::probe_grid::InteriorProbe {
                pos: p.pos,
                box_min: p.box_min,
                box_max: p.box_max,
                radius_m: p.radius_m,
            })
            .collect()
    }

    /// Convert the curated ~6 m ceiling fluorescent bays, booth lights & atrium hero practicals into
    /// `GpuShopLight` entries (flagging top 8 shadow heroes with `INTERIOR_SHADOW_FLAG`).
    pub fn shop_lights(&self) -> Vec<eo_render::shop_lights::GpuShopLight> {
        use eo_render::shop_lights::{INTERIOR_TUBE_X_KIND, INTERIOR_TUBE_Y_KIND, INTERIOR_TUBE_Z_KIND, interior_practical};
        self.lights
            .iter()
            .map(|l| {
                let tube_kind = match l.tube_kind.as_str() {
                    "tube_x" => INTERIOR_TUBE_X_KIND,
                    "tube_y" => INTERIOR_TUBE_Y_KIND,
                    _ => INTERIOR_TUBE_Z_KIND,
                };
                // (`--lamps-stay-on-their-storey`) out of the trough of the storey above it
                let mut pos = l.pos;
                if eo_render::storey_lamps::launched() {
                    pos[1] = eo_render::storey_lamps::under_floor(pos[1], self.volumes.iter().map(|v| v.floor_y as f32));
                }
                let mut lamp = interior_practical(pos, l.dir, l.color_rgb, l.candela, l.range_m, l.half_len_m, tube_kind, l.shadow);
                // (`--interior-light`) a fluorescent row's lumens by its length
                // and 4,000 K: the list's tubes are cool white (linear blue over green up to 1.09),
                // which left the grey concrete blue
                if eo_render::room_base::asked() {
                    let lumens = eo_render::room_base::ROW_LM_PER_M * f64::from(2.0 * l.half_len_m);
                    lamp = eo_render::room_base::fitting(lamp, lumens);
                    lamp.colour = eo_render::room_base::lamp_colour(4000.0);
                }
                // (`--listed-lamps-once`) a lamp made from a face: lit only at value 2
                // (sky_lights.wgsl reads the mark; the indoor scale is the list's)
                if l.id.starts_with(ADDED) {
                    lamp.security = 0.75;
                }
                // (`--lamps-stay-on-their-storey`) `open`: where its light stops below
                if eo_render::storey_lamps::launched() {
                    let floors = self.volumes.iter().map(|v| v.floor_y as f32);
                    lamp.open = eo_render::storey_lamps::cut_height(pos[1], floors);
                }
                lamp
            })
            .collect()
    }
}

/// Decode an RGB, RGBA, Grayscale, or Palette PNG into top-left sRGB RGBA8 pixels.
fn decode_png_rgba(bytes: &[u8], expected_w: u32, expected_h: u32, label: &str) -> Result<Vec<u8>> {
    let mut dec = png::Decoder::new(std::io::Cursor::new(bytes));
    dec.set_transformations(png::Transformations::EXPAND | png::Transformations::STRIP_16);
    let mut reader = dec.read_info().with_context(|| format!("decoding PNG header {label}"))?;
    let info = reader.info();
    ensure!(
        info.width == expected_w && info.height == expected_h,
        "{label}: PNG dimensions {}x{} differ from manifest {}x{}",
        info.width,
        info.height,
        expected_w,
        expected_h
    );
    let mut buf = vec![0u8; reader.output_buffer_size().context("PNG buffer size")?];
    let out_info = reader.next_frame(&mut buf).with_context(|| format!("decoding PNG frame {label}"))?;
    let data = &buf[..out_info.buffer_size()];
    let n = (expected_w as usize) * (expected_h as usize);
    let rgba = match out_info.color_type {
        png::ColorType::Rgba => data.to_vec(),
        png::ColorType::Rgb => {
            let mut out = Vec::with_capacity(n * 4);
            for p in data.chunks_exact(3) {
                out.extend_from_slice(&[p[0], p[1], p[2], 255]);
            }
            out
        }
        png::ColorType::GrayscaleAlpha => {
            let mut out = Vec::with_capacity(n * 4);
            for p in data.chunks_exact(2) {
                out.extend_from_slice(&[p[0], p[0], p[0], p[1]]);
            }
            out
        }
        png::ColorType::Grayscale => {
            let mut out = Vec::with_capacity(n * 4);
            for &g in data {
                out.extend_from_slice(&[g, g, g, 255]);
            }
            out
        }
        other => anyhow::bail!("{label}: unsupported decoded PNG color type {other:?}"),
    };
    ensure!(rgba.len() == n * 4, "{label}: decoded {} bytes, expected {}", rgba.len(), n * 4);
    Ok(rgba)
}

fn parse_sign_kind(kind: &str) -> Result<eo_render::station::SignKind> {
    match kind {
        "poster" => Ok(eo_render::station::SignKind::Poster),
        "wayfinding" => Ok(eo_render::station::SignKind::Wayfinding),
        "led" => Ok(eo_render::station::SignKind::Led),
        "plaque" => Ok(eo_render::station::SignKind::Plaque),
        other => anyhow::bail!("unknown station sign kind '{other}'"),
    }
}

/// The station's baked model, ready to append to the scene.
pub struct Station {
    model: CookedModel,
    /// Each vertex's encoded light (E per channel), as baked.
    light: Vec<[f32; 3]>,
    /// Optional per-vertex UV0 (`TEXCOORD_0`), present when the GLB exports UVs and sign art is loaded.
    uv0: Option<Vec<[f32; 2]>>,
    /// GLB material indices rendered via UV0 high-res sign/poster slices (`SIGN_W`).
    sign_part_materials: BTreeSet<u32>,
    /// GLB material indices rendered as moving interior escalator steps (`ESC_W`).
    esc_part_materials: BTreeSet<u32>,
    /// Each glTF material's index in the material table.
    materials: Vec<u32>,
    /// The street datum over the station (the deck's).
    datum_y: f64,
    /// Concourse walking floor height (world y, metres) for faregate door hinges.
    #[allow(dead_code)]
    concourse_y: f32,
    /// Plan bounds of the street stairwell openings, merged into `StationZone` so descending
    /// any Market Street stairwell transitions smoothly to subterranean exposure.
    opening_bounds: Option<([f32; 2], [f32; 2])>,
    /// Its textured materials (None: no recipe file, or `--no-station-textures`).
    textures: Option<Textures>,
    /// Curated real-time practical lights, 5 local cubemap probes & 3 level `InteriorVolume`s (`embarcadero-lights.json`).
    #[allow(dead_code)]
    lights_spec: Option<StationLights>,
}

/// One hinged clear polycarbonate swing-door leaf of a Next-Gen BART faregate (`faregate_glass_door`),
/// carrying its scene vertex indices and rest-pose vertices for live GPU updates (`Renderer::write_vertices`).
#[derive(Clone, Debug)]
#[allow(dead_code)]
pub struct FaregateDoorLeaf {
    /// Gate lane id matching `ConcourseInfra` (e.g. `"east-0"`).
    pub gate_id: String,
    /// `-1.0` = left leaf, `+1.0` = right leaf (along lane `across_dir`).
    pub side: f32,
    /// Hinge pivot position in world XZ, plus floor Y.
    pub hinge: [f32; 3],
    /// Swing direction (`+1.0` or `-1.0` radians for opening toward `paid_dir`).
    pub swing_sign: f32,
    /// Explicit `(scene_vertex_idx, rest_vertex)` list for all vertices belonging to this leaf.
    pub verts: Vec<(u32, Vertex)>,
}

fn is_moving_esc_material(name: &str) -> bool {
    name.starts_with("esc_step_moving") || name.starts_with("esc_step_yellow_moving")
}

/// Average baked Cycles linear irradiance across coincident upward-facing `"marble"` floor vertices
/// (within 1 cm) so unwelded floor-strip seams never show a sharp step discontinuity in diffuse or SSR.
fn weld_floor_light_seams(model: &CookedModel, light: &mut [[f32; 3]]) {
    let Some(marble_idx) = model.materials.iter().position(|m| m.name == "marble").map(|i| i as u32) else {
        return;
    };
    let mut is_marble = vec![false; model.positions.len()];
    for part in &model.parts {
        if part.material == marble_idx {
            let end = (part.first_index + part.index_count) as usize;
            for &vi in &model.indices[part.first_index as usize..end.min(model.indices.len())] {
                if let Some(slot) = is_marble.get_mut(vi as usize) {
                    *slot = true;
                }
            }
        }
    }
    let mut buckets: HashMap<(i32, i32, i32), Vec<usize>> = HashMap::new();
    for (vi, (&pos, &n_packed)) in model.positions.iter().zip(&model.normals).enumerate() {
        if !is_marble[vi] {
            continue;
        }
        if eo_assets::glb::unpack_normal(n_packed).y < 0.95 {
            continue;
        }
        let key = (
            (pos[0] * 100.0).round() as i32,
            (pos[1] * 100.0).round() as i32,
            (pos[2] * 100.0).round() as i32,
        );
        buckets.entry(key).or_default().push(vi);
    }
    let decode = |e: f32| {
        let x = e.clamp(0.0, 0.998);
        x * x / (1.0 - x * x)
    };
    let encode = |l: f32| {
        let lp = l.max(0.0);
        (lp / (1.0 + lp)).sqrt()
    };
    for verts in buckets.values() {
        if verts.len() < 2 {
            continue;
        }
        let first = light[verts[0]];
        let differs = verts[1..].iter().any(|&vi| {
            let e = light[vi];
            (e[0] - first[0]).abs() > 1e-4 || (e[1] - first[1]).abs() > 1e-4 || (e[2] - first[2]).abs() > 1e-4
        });
        if !differs {
            continue;
        }
        let mut sum = [0.0f32; 3];
        for &vi in verts {
            let e = light[vi];
            sum[0] += decode(e[0]);
            sum[1] += decode(e[1]);
            sum[2] += decode(e[2]);
        }
        let inv = 1.0 / verts.len() as f32;
        let avg = [encode(sum[0] * inv), encode(sum[1] * inv), encode(sum[2] * inv)];
        for &vi in verts {
            light[vi] = avg;
        }
    }
}

fn build_layout(
    height_at: &dyn Fn(f64, f64) -> f64,
) -> Result<(String, f64, eo_render::station::StationLayout, Option<([f32; 2], [f32; 2])>)> {
    let dims = eo_landmarks::subway::dimensions()?;
    let s = eo_landmarks::subway::station(STATION)?;
    let b = eo_landmarks::subway_deck::build_on_terrain(s, dims, height_at)?;
    // the box's axis (the deck's view looks down it): x east, z south
    let h = b.deck.view.heading_deg.to_radians();
    let axis = [h.sin() as f32, -h.cos() as f32];
    let across = [-axis[1], axis[0]];
    // Anchor ST_ORIGIN at (u_min, v_mid) of the box outline so along_st = 0 aligns with
    // build_embarcadero.py's u0 (3.0 m ceiling beam/trough pitch) and across_st = 0 is the box centreline.
    let (mut u_min, mut v_min, mut v_max) = (f64::MAX, f64::MAX, f64::MIN);
    for p in &b.outline {
        let u = p[0] * axis[0] as f64 + p[1] * axis[1] as f64;
        let v = p[0] * across[0] as f64 + p[1] * across[1] as f64;
        u_min = u_min.min(u);
        v_min = v_min.min(v);
        v_max = v_max.max(v);
    }
    let (origin, conc_half_w, v_mid) = if u_min.is_finite() && v_max > v_min {
        let v_mid = 0.5 * (v_min + v_max);
        (
            [(u_min * axis[0] as f64 + v_mid * across[0] as f64) as f32, (u_min * axis[1] as f64 + v_mid * across[1] as f64) as f32],
            (0.5 * (v_max - v_min)) as f32,
            v_mid,
        )
    } else {
        ([0.0, 0.0], 13.57, 0.0)
    };
    // Platform levels (-2, -3) span their track walls (`rails` + `trackCentreToWall`) rather than the wider concourse box.
    let wall_off = dims.get("trackCentreToWall").unwrap_or(2.3);
    let (mut pv_min, mut pv_max) = (f64::MAX, f64::MIN);
    for (_, [a, c]) in &b.rails {
        for p in [a, c] {
            let v = p[0] * across[0] as f64 + p[2] * across[1] as f64 - v_mid;
            pv_min = pv_min.min(v);
            pv_max = pv_max.max(v);
        }
    }
    let plat_half_w = if pv_min.is_finite() && pv_max > pv_min {
        (0.5 * (pv_max - pv_min) + wall_off) as f32
    } else {
        7.62
    };
    let half_w = [conc_half_w, plat_half_w];
    // the openings over each platform storey (the wells and voids of the floor above), from the box's corner
    let open = [-1, -2].map(|l| {
        let mut out = [[0.0f32; 4]; eo_render::station::OPENINGS];
        let boxes = b.openings_in_floor(l, [axis[0] as f64, axis[1] as f64], [across[0] as f64, across[1] as f64]);
        for (o, r) in out.iter_mut().zip(boxes) {
            *o = [(r[0] - u_min) as f32, (r[1] - u_min) as f32, (r[2] - v_mid) as f32, (r[3] - v_mid) as f32];
        }
        out
    });
    // each platform's deck across the box from its centre line: past it no floor is painted, only the bed's
    let shipped = eo_render::station::StationLayout::default().deck;
    let [muni, bart] = [(-2, shipped[0]), (-3, shipped[1])].map(|(l, or)| {
        b.platform_across(l, [across[0] as f64, across[1] as f64]).map_or(or, |(lo, hi)| [(lo - v_mid) as f32, (hi - v_mid) as f32])
    });
    let lvl = |k: i32, fallback: f32| b.level_y.get(&k).map_or(fallback, |&y| y as f32);
    let y_conc = lvl(-1, (b.datum_y - 5.8) as f32);
    let y_muni = lvl(-2, y_conc - 5.28);
    let y_bart = lvl(-3, y_muni - 5.26);
    let c_conc = b.ceiling_y.get(&-1).map_or(y_conc + DROPPED_CONCOURSE_M as f32, |&c| c.min(y_conc as f64 + DROPPED_CONCOURSE_M) as f32);
    let c_muni = b.ceiling_y.get(&-2).map_or(y_muni + 4.65, |&c| c as f32);
    let c_bart = b.ceiling_y.get(&-3).map_or(y_bart + 4.45, |&c| c as f32);
    let tb_muni = b.trackbed_y.get(&-2).map_or(y_muni - 1.06, |&y| y as f32);
    let tb_bart = b.trackbed_y.get(&-3).map_or(y_bart - 1.19, |&y| y as f32);
    let layout = eo_render::station::StationLayout {
        axis,
        origin,
        half_w,
        level_y: [y_conc, y_muni, y_bart],
        ceil_y: [c_conc, c_muni, c_bart],
        trackbed_y: [tb_muni, tb_bart],
        deck: [muni, bart],
        open,
    };
    let mut o_lo = [f32::MAX; 2];
    let mut o_hi = [f32::MIN; 2];
    let mut any_o = false;
    for o in &b.openings {
        for p in &o.ring {
            o_lo[0] = o_lo[0].min(p[0] as f32);
            o_lo[1] = o_lo[1].min(p[1] as f32);
            o_hi[0] = o_hi[0].max(p[0] as f32);
            o_hi[1] = o_hi[1].max(p[1] as f32);
            any_o = true;
        }
    }
    let opening_bounds = any_o.then_some((o_lo, o_hi));
    Ok((b.layout_json(), b.datum_y, layout, opening_bounds))
}

/// The deck layout's bytes as the art build reads them (the `subway_layout` example's
/// stdout) on the ground `height_at`.
#[allow(dead_code)]
pub fn layout_bytes(height_at: &dyn Fn(f64, f64) -> f64) -> Result<(String, f64, [f32; 2])> {
    let (json, datum_y, layout, _) = build_layout(height_at)?;
    Ok((json, datum_y, layout.axis))
}

/// Each material's transmission (KHR_materials_transmission): the share of light a pane
/// passes, its opacity's complement here (the station's glass and smoked panels).
fn transmission(bytes: &[u8]) -> Result<BTreeMap<String, f32>> {
    ensure!(bytes.len() >= 20 && &bytes[0..4] == b"glTF", "not a GLB");
    let len = u32::from_le_bytes(bytes[12..16].try_into()?) as usize;
    let json: serde_json::Value = serde_json::from_slice(bytes.get(20..20 + len).context("GLB JSON chunk")?)?;
    let mut out = BTreeMap::new();
    for m in json["materials"].as_array().into_iter().flatten() {
        if let (Some(name), Some(t)) = (m["name"].as_str(), m["extensions"]["KHR_materials_transmission"]["transmissionFactor"].as_f64()) {
            out.insert(name.to_string(), t as f32);
        }
    }
    Ok(out)
}

/// The units a lit face is drawn in: the lamps' own, which under `--interior-light` are
/// lux's (0.028 to a candela without it).
fn face_units() -> f32 {
    if eo_render::room_base::asked() { eo_render::room_base::units_per_nit() } else { UNITS_PER_CD }
}

/// (`--true-sources`) `m` glowing at its kind's luminance, in its own colour.
fn at_true_level(m: &mut eo_assets::glb::CookedMaterial) {
    let [r, g, b] = m.emissive;
    let luminance = 0.2126 * r + 0.7152 * g + 0.0722 * b;
    if m.emissive_strength <= 0.0 || luminance <= 0.0 {
        return;
    }
    // the one table (eo-render authored.rs); the station's other glows are painted: posters,
    // sign faces with no lamp, the shaft
    let nits = eo_render::authored::lit_face_nits(&m.name).unwrap_or(0.0);
    m.emissive_strength = nits * face_units() / luminance;
}

/// A glTF material as the station's own entry (never a kit or city material of the same
/// name): its factors, its emission x strength, and transmitting glass panes configured
/// as physical thin architectural glass (`F_GLASS | F_BLEND | F_THIN_GLASS`) with low
/// physical base absorption and subtle green tempered-glass edge tint so `look_light()`
/// renders crisp Fresnel reflections without milky diffuse wash.
fn station_material(m: &eo_assets::glb::CookedMaterial, transmission: f32) -> GpuMaterial {
    let s = m.emissive_strength;
    let is_glass = transmission > 0.0
        || matches!(
            m.name.as_str(),
            "booth_glass" | "guard_glass" | "shaft_glass" | "smoked" | "faregate_glass_door" | "glass" | "flap"
        );
    if is_glass {
        let (thin_absorption, tint, rough_max) = match m.name.as_str() {
            "booth_glass" => (0.05, [0.84, 0.94, 0.90], 0.04),
            "guard_glass" => (0.09, [0.68, 0.85, 0.79], 0.06),
            "shaft_glass" => (0.18, [0.56, 0.71, 0.68], 0.08),
            "smoked" => (0.18, [0.42, 0.51, 0.49], 0.09),
            "faregate_glass_door" | "flap" => (0.06, [0.76, 0.90, 0.88], 0.06),
            _ => (
                ((1.0 - transmission) * 0.35).clamp(0.05, 0.24),
                [
                    (m.base_color[0] * 0.92).clamp(0.0, 1.0),
                    (m.base_color[1] * 1.02).clamp(0.0, 1.0),
                    (m.base_color[2] * 0.97).clamp(0.0, 1.0),
                ],
                0.08,
            ),
        };
        return GpuMaterial {
            base: [tint[0], tint[1], tint[2], thin_absorption],
            emissive: [m.emissive[0] * s, m.emissive[1] * s, m.emissive[2] * s, 0.0],
            params: [m.roughness.clamp(0.015, rough_max), 0.0, 0.0, 0.0],
            layer: -1,
            flags: F_GLASS | F_BLEND | F_THIN_GLASS,
            rough_flatten: 0.0,
            thin_absorption,
        };
    }
    GpuMaterial {
        base: [m.base_color[0], m.base_color[1], m.base_color[2], 1.0],
        emissive: [m.emissive[0] * s, m.emissive[1] * s, m.emissive[2] * s, 0.0],
        params: [m.roughness, m.metallic, 0.0, 0.0],
        layer: -1,
        flags: 0,
        rough_flatten: 0.0,
        thin_absorption: 0.0,
    }
}

/// The name a lamp made from a face begins with.
const ADDED: &str = "added:";
/// The list's candela to scene units underground (sky.rs `st_k`).
const UNITS_PER_CD: f32 = 0.028;

/// (`--listed-lamps-once`, eo-render `lamps_once`) Splits each glowing material's triangles
/// by whether a lamp of the list lies on them: those that do go to a copy of the material
/// with `F_LISTED_LAMP`, so gathering rays see them dark. Signs, posters and glows with no
/// lamp on them keep their material. Says what it found.
fn mark_listed_faces(model: &mut CookedModel, resolved: &mut Vec<u32>, ls: &mut StationLights, materials: &mut MaterialTable) {
    use eo_render::lamps_once::{Tube, listed_first};
    // the tubes lie on their level's own axes (interior_volumes.wgsl `iv_tube_axis`)
    let tubes: Vec<Tube> = ls
        .lights
        .iter()
        .map(|l| {
            let volume = ls.volumes.iter().find(|v| v.level == l.level).or(ls.volumes.first());
            let flat = |a: Option<[f64; 2]>, or: Vec3| a.map_or(or, |a| Vec3::new(a[0] as f32, 0.0, a[1] as f32).normalize_or(or));
            let axis = match l.tube_kind.as_str() {
                "tube_x" => flat(volume.map(|v| v.across_xz), Vec3::X),
                "tube_y" => Vec3::Y,
                _ => flat(volume.map(|v| v.back_xz), Vec3::Z),
            };
            Tube { middle: Vec3::from(l.pos), axis, half_len: l.half_len_m }
        })
        .collect();
    use eo_render::authored::{F_ADDED_LAMP, F_LISTED_LAMP};
    use eo_render::lamps_once::LAMP_RADIANCE;
    let mut copy_of: BTreeMap<(u32, u32), u32> = BTreeMap::new();
    let mut lamp_faces: Vec<([Vec3; 3], f32, bool)> = Vec::new();
    let (mut chroma, mut chromas) = (Vec3::ZERO, 0.0f32);
    let mut area: BTreeMap<String, [f32; 2]> = BTreeMap::new();
    let mut parts = Vec::with_capacity(model.parts.len());
    for part in model.parts.clone() {
        let m = &model.materials[part.material as usize];
        let glows = m.emissive_strength > 0.0 && m.emissive.iter().any(|&c| c > 0.0);
        if !glows {
            parts.push(part);
            continue;
        }
        let name = m.name.clone();
        let range = part.first_index as usize..(part.first_index + part.index_count) as usize;
        let positions = &model.positions;
        let listed = listed_first(&mut model.indices[range.clone()], |i| Vec3::from(positions[i as usize]), &tubes) as u32;
        let of = |ix: &[u32]| {
            ix.chunks_exact(3)
                .map(|t| {
                    let [a, b, c] = [0, 1, 2].map(|k| Vec3::from(positions[t[k] as usize]));
                    0.5 * (b - a).cross(c - a).length()
                })
                .sum::<f32>()
        };
        let sum = area.entry(name.clone()).or_default();
        sum[0] += of(&model.indices[range.start..range.start + listed as usize]);
        sum[1] += of(&model.indices[range.start + listed as usize..range.end]);
        // a lamp's face by its radiance: what no lamp stands for gets one (value 2)
        let m = &model.materials[part.material as usize];
        let radiance = (0.2126 * m.emissive[0] + 0.7152 * m.emissive[1] + 0.0722 * m.emissive[2]) * m.emissive_strength;
        let units = if eo_render::true_sources::on() { face_units() } else { UNITS_PER_CD };
        let lamp_face = radiance >= LAMP_RADIANCE * units / UNITS_PER_CD;
        let emissive = Vec3::from(m.emissive);
        let mut give = |flag: u32, suffix: &str, first: u32, count: u32, parts: &mut Vec<eo_assets::glb::CookedPart>| {
            if count == 0 {
                return;
            }
            let mut piece = part;
            (piece.first_index, piece.index_count) = (first, count);
            if flag != 0 {
                piece.material = *copy_of.entry((part.material, flag)).or_insert_with(|| {
                    let m = model.materials[part.material as usize].clone();
                    let mut mat = materials.gpu[resolved[part.material as usize] as usize];
                    mat.flags |= flag;
                    resolved.push(materials.gltf(&format!("subway-station/{}#{suffix}", m.name), mat, &m));
                    model.materials.push(m);
                    (model.materials.len() - 1) as u32
                });
            }
            parts.push(piece);
        };
        give(F_LISTED_LAMP, "listed", part.first_index, listed, &mut parts);
        let rest = part.index_count - listed;
        give(if lamp_face { F_ADDED_LAMP } else { 0 }, "added", part.first_index + listed, rest, &mut parts);
        if lamp_face {
            for (first, count, on_list) in [(part.first_index, listed, true), (part.first_index + listed, rest, false)] {
                for t in model.indices[first as usize..(first + count) as usize].chunks_exact(3) {
                    let at = [0, 1, 2].map(|k| Vec3::from(model.positions[t[k] as usize]));
                    lamp_faces.push((at, radiance, on_list));
                }
            }
            let e = emissive;
            chroma += e / (0.2126 * e.x + 0.7152 * e.y + 0.0722 * e.z).max(1e-6);
            chromas += 1.0;
        }
    }
    model.parts = parts;
    add_lamps(model, &lamp_faces, chroma / f32::max(chromas, 1.0), ls);
    for (name, [listed, other]) in area {
        eprintln!("listed-lamps-once: station {name}: {listed:.1} m2 on a lamp of the list, {other:.1} m2 without one (value 2 makes their lamps)");
    }
}

/// (`--listed-lamps-once` 2) The lamps of the faces that the list has none for, added to it
/// from the faces themselves, and the station's light printed before and after.
fn add_lamps(model: &CookedModel, faces: &[([Vec3; 3], f32, bool)], chroma: Vec3, ls: &mut StationLights) {
    use eo_render::lamps_once::{Surfaces, TUBE_SR, fixtures};
    let all = model.indices.chunks_exact(3).map(|t| [0, 1, 2].map(|k| Vec3::from(model.positions[t[k] as usize])));
    let surfaces = Surfaces::new(all);
    let flux_of = |t: &[Vec3; 3], radiance: f32| radiance * 0.5 * (t[1] - t[0]).cross(t[2] - t[0]).length() * std::f32::consts::PI;
    let (mut open, mut counted_twice) = (Vec::new(), 0.0f32);
    for (t, radiance, on_list) in faces {
        if surfaces.open(t) {
            if *on_list {
                counted_twice += flux_of(t, *radiance);
            } else {
                open.push((*t, *radiance));
            }
        }
    }
    let Some(volume) = ls.volumes.first() else { return };
    let flat = |a: [f64; 2]| Vec3::new(a[0] as f32, 0.0, a[1] as f32).normalize_or_zero();
    let (across, back) = (flat(volume.across_xz), flat(volume.back_xz));
    let units = if eo_render::true_sources::on() { face_units() } else { UNITS_PER_CD };
    let listed: f32 = ls.lights.iter().map(|l| l.candela * units * TUBE_SR).sum();
    let mean = listed / ls.lights.len().max(1) as f32;
    let found = fixtures(&open, across, back);
    let added: f32 = found.iter().map(|f| f.flux).sum();
    for (n, f) in found.iter().enumerate() {
        let level = ls
            .volumes
            .iter()
            .find(|v| (v.floor_y - 0.5..v.ceil_y + 0.5).contains(&f64::from(f.middle.y)))
            .map_or(-1, |v| v.level);
        // (the beam stays a downward one, as the list's: a sideways face leans it)
        let dir = Vec3::new(f.dir.x, f.dir.y.min(-0.6), f.dir.z).normalize();
        ls.lights.push(StationPracticalSpec {
            id: format!("{ADDED}{n}"),
            level,
            pos: (f.middle + f.dir * 0.05).to_array(),
            dir: dir.to_array(),
            tube_kind: ["tube_x", "tube_y", "tube_z"][f.along].to_owned(),
            half_len_m: f.half_len,
            range_m: f.reach(mean),
            color_rgb: chroma.to_array(),
            candela: f.flux / (TUBE_SR * units),
            shadow: false,
        });
    }
    let glow = added + counted_twice;
    eprintln!(
        "listed-lamps-once: station light emitted (scene units): as before {:.0} (list {listed:.0} + faces {glow:.0}), \
         value 1 {:.0}, value 2 {:.0} (list {listed:.0} + {} lamps of faces {added:.0}); counted twice before {counted_twice:.0}",
        listed + glow,
        listed + added,
        listed + added,
        found.len()
    );
}

/// One encoded light channel as its byte (E in 0..1).
fn e_byte(e: f32) -> u32 {
    (e.clamp(0.0, 1.0) * 255.0).round() as u32
}

/// Returns true if the GLB JSON chunk declares `TEXCOORD_0` on its primitives.
fn glb_has_uv0(bytes: &[u8]) -> Result<bool> {
    ensure!(bytes.len() >= 20 && &bytes[0..4] == b"glTF", "not a GLB");
    let len = u32::from_le_bytes(bytes[12..16].try_into()?) as usize;
    let json = bytes.get(20..20 + len).context("GLB JSON chunk")?;
    Ok(json.windows(12).any(|w| w == b"\"TEXCOORD_0\""))
}

/// The vertex colour of a baked vertex: E per channel in r, g, b (Unorm8x4, byte 0 r).
pub fn pack_light(e: [f32; 3]) -> u32 {
    e_byte(e[0]) | e_byte(e[1]) << 8 | e_byte(e[2]) << 16 | 0xff << 24
}

/// A packed normal (`eo_assets::glb::pack_normal`, w 0) marked baked.
pub fn mark_baked(normal: u32) -> u32 {
    (normal & 0x00ff_ffff) | (BAKED_W << 24)
}

/// Pack UV0 (`[0..1]` x 2, 12 bits each; corners 0.0 and 1.0 are bit-exact) + encoded Cycles
/// baked luminance (`E_luma = sqrt(L / (1 + L))`, 8 bits in byte 3) into `Vertex::color`.
pub fn pack_sign_uv_luma(uv: [f32; 2], e: [f32; 3]) -> u32 {
    let u12 = (uv[0].clamp(0.0, 1.0) * 4095.0).round() as u32;
    let v12 = (uv[1].clamp(0.0, 1.0) * 4095.0).round() as u32;
    let hi = (u12 >> 8) | ((v12 >> 8) << 4);
    let dec = |c: f32| {
        let x = c.clamp(0.0, 0.998);
        x * x / (1.0 - x * x)
    };
    let luma = 0.2126 * dec(e[0]) + 0.7152 * dec(e[1]) + 0.0722 * dec(e[2]);
    let e_luma = (luma / (1.0 + luma)).sqrt();
    (u12 & 0xff) | ((v12 & 0xff) << 8) | (hi << 16) | (e_byte(e_luma) << 24)
}

/// A packed normal (`eo_assets::glb::pack_normal`, w 0) marked as a UV0 station sign/poster (`SIGN_W`).
pub fn mark_sign(normal: u32) -> u32 {
    (normal & 0x00ff_ffff) | (SIGN_W << 24)
}

/// A packed normal (`eo_assets::glb::pack_normal`, w 0) marked as a moving interior escalator step (`ESC_W`).
pub fn mark_esc(normal: u32) -> u32 {
    (normal & 0x00ff_ffff) | (ESC_W << 24)
}

/// Rotate one faregate door leaf's vertices and normals smoothly around its Y-axis hinge by
/// `open_frac * FAREGATE_MAX_SWING_RAD * leaf.swing_sign` (~85 deg at `open_frac = 1.0`),
/// coalescing contiguous vertex index spans for minimal `Renderer::write_vertices` uploads.
#[allow(dead_code)]
pub fn write_faregate_leaf(leaf: &FaregateDoorLeaf, open_frac: f32) -> Vec<(u32, Vec<Vertex>)> {
    if leaf.verts.is_empty() {
        return Vec::new();
    }
    let theta = open_frac.clamp(-1.0, 1.0) * FAREGATE_MAX_SWING_RAD * leaf.swing_sign;
    let (sin_t, cos_t) = theta.sin_cos();
    let hx = leaf.hinge[0];
    let hz = leaf.hinge[2];
    let rotate_vert = |v: Vertex| -> Vertex {
        if theta == 0.0 {
            return v;
        }
        let dx = v.pos[0] - hx;
        let dz = v.pos[2] - hz;
        let pos = [hx + dx * cos_t + dz * sin_t, v.pos[1], hz - dx * sin_t + dz * cos_t];
        let tag = v.normal & 0xff00_0000;
        let n = eo_assets::glb::unpack_normal(v.normal);
        let rn = glam::Vec3::new(n.x * cos_t + n.z * sin_t, n.y, -n.x * sin_t + n.z * cos_t);
        let normal = (eo_assets::glb::pack_normal(rn) & 0x00ff_ffff) | tag;
        Vertex { pos, color: v.color, normal }
    };
    let already_sorted = leaf.verts.windows(2).all(|w| w[0].0 <= w[1].0);
    let mut spans: Vec<(u32, Vec<Vertex>)> = Vec::new();
    let mut push_one = |idx: u32, v: Vertex| {
        let rv = rotate_vert(v);
        if let Some((start, buf)) = spans.last_mut()
            && *start + buf.len() as u32 == idx
        {
            buf.push(rv);
        } else {
            spans.push((idx, vec![rv]));
        }
    };
    if already_sorted {
        for &(idx, v) in &leaf.verts {
            push_one(idx, v);
        }
    } else {
        let mut sorted = leaf.verts.clone();
        sorted.sort_by_key(|(idx, _)| *idx);
        for (idx, v) in sorted {
            push_one(idx, v);
        }
    }
    spans
}

impl Station {
    /// Load and verify the station's art (`root`: the repository), checked against the
    /// layout the deck builds on `height_at` (eo-net `game.rs`'s ground: the elevation grid).
    pub fn load(root: &Path, height_at: &dyn Fn(f64, f64) -> f64, materials: &mut MaterialTable) -> Result<Self> {
        let side = root.join(DIR).join(PROVENANCE_FILE);
        let p: Provenance = serde_json::from_slice(&std::fs::read(&side).with_context(|| format!("reading {}", side.display()))?)
            .with_context(|| format!("parsing {}", side.display()))?;
        ensure!(p.bake.encoding.starts_with("E = sqrt(L / (1 + L))"), "station bake encoding '{}' is not the shader's", p.bake.encoding);
        // (`--one-ground`, eo-data `one_ground`) the art is baked on the deck laid out at the
        // street's old datum: the layout is checked there, then the whole station (its art, its
        // levels and its zone) moved down with the street by the fill it no longer stands on,
        // where the deck's walkable floors (eo-landmarks `subway_deck`) are built. Off: 0.
        let drop = eo_data::one_ground::street_drop();
        let (layout, mut datum_y, mut station_layout, opening_bounds) = build_layout(&|x, z| height_at(x, z) + drop)?;
        datum_y -= drop;
        for y in station_layout.level_y.iter_mut().chain(station_layout.ceil_y.iter_mut()).chain(station_layout.trackbed_y.iter_mut()) {
            *y -= drop as f32;
        }
        let axis = station_layout.axis;
        let concourse_y = station_layout.level_y[0];
        eo_render::station::set_layout(station_layout);
        let layout = eo_assets::glb::sha256_hex(layout.as_bytes());
        ensure!(
            layout == p.layout_sha256,
            "the station art was built on another layout (art {}, this deck {layout}): rebuild it (scripts/blender-subway/build_embarcadero.py --export)",
            p.layout_sha256
        );
        let asset = AssetRef { url: p.url.clone(), sha256: p.sha256.clone(), bytes: p.bytes, storey: None };
        let bytes = eo_assets::glb::read_verified(&asset.path(root), &asset)?;
        let (mut model, mut light) = eo_assets::glb::cook_glb_with_colors(&bytes)?;
        for p in &mut model.positions {
            p[1] -= drop as f32;
        }
        ensure!(light.len() == model.positions.len(), "station: {} lights for {} vertices", light.len(), model.positions.len());
        weld_floor_light_seams(&model, &mut light);
        let esc_part_materials: BTreeSet<u32> = model
            .materials
            .iter()
            .enumerate()
            .filter_map(|(i, m)| is_moving_esc_material(&m.name).then_some(i as u32))
            .collect();
        // (`--true-sources`) before the materials and the lamps of faces are made from them
        if eo_render::true_sources::on() {
            model.materials.iter_mut().for_each(at_true_level);
        }
        let tr = transmission(&bytes)?;
        let resolved: Vec<u32> = model
            .materials
            .iter()
            .map(|m| {
                let mut mat = station_material(m, tr.get(&m.name).copied().unwrap_or(0.0));
                if !mat.is_blend() {
                    mat.flags |= eo_render::authored::F_STATION_SPECIAL;
                }
                materials.gltf(&format!("subway-station/{}", m.name), mat, m)
            })
            .collect();
        let tex_path = root.join(DIR).join(TEXTURES_FILE);
        let textures = if textures_on() && tex_path.exists() {
            let f: TexFile = serde_json::from_slice(&std::fs::read(&tex_path)?).with_context(|| format!("parsing {}", tex_path.display()))?;
            let mut specs = Vec::new();
            for (name, t) in f.materials {
                let i = model.materials.iter().position(|m| m.name == name).with_context(|| format!("{}: material '{name}' is not in the station's GLB", tex_path.display()))?;
                ensure!(t.repeat_m > 0.0 && t.albedo.iter().all(|c| (0.0..=1.0).contains(c)), "{}: '{name}' has a bad repeat or albedo", tex_path.display());
                ensure!(t.metalness.is_none_or(|v| (0.0..=1.0).contains(&v)), "{}: '{name}' has a bad metalness", tex_path.display());
                ensure!(t.grout_depth.is_none_or(|v| (0.0..=2.0).contains(&v)), "{}: '{name}' has a bad grout_depth", tex_path.display());
                ensure!(t.grout_rough.is_none_or(|v| (0.02..=1.0).contains(&v)), "{}: '{name}' has a bad grout_rough", tex_path.display());
                ensure!(t.ao.is_none_or(|v| (0.0..=1.0).contains(&v)), "{}: '{name}' has a bad ao", tex_path.display());
                ensure!(t.rough_scuff.is_none_or(|v| (0.0..=1.0).contains(&v)), "{}: '{name}' has a bad rough_scuff", tex_path.display());
                specs.push((resolved[i], t));
            }
            Some(Textures { axis, specs })
        } else {
            eo_render::station::clear_textures();
            None
        };
        let signs_manifest = root.join(SIGNS_DIR).join(SIGNS_PROVENANCE_FILE);
        let mut sign_part_materials = BTreeSet::new();
        let mut uv0 = None;
        if textures_on() && signs_manifest.exists() {
            let sp: SignsProvenance = serde_json::from_slice(
                &std::fs::read(&signs_manifest).with_context(|| format!("reading {}", signs_manifest.display()))?,
            )
            .with_context(|| format!("parsing {}", signs_manifest.display()))?;
            ensure!(sp.version == "station-signs-v1", "{}: unsupported version '{}'", signs_manifest.display(), sp.version);
            let has_uv = glb_has_uv0(&bytes)?;
            let mut slices = Vec::new();
            for entry in &sp.signs {
                let kind = parse_sign_kind(&entry.kind)?;
                let mut emissive = entry.emissive.unwrap_or_else(|| kind.default_emissive());
                if kind == eo_render::station::SignKind::Led {
                    emissive = emissive.max(LED_SIGN_HDR_MIN_EMISSIVE);
                }
                // (`--true-sources`) the manifest's numbers are a look, not a luminance: an
                // internally lit transit sign is 100 to 600 cd/m2
                if eo_render::true_sources::on() {
                    emissive = eo_render::station::sign_nits(kind) * eo_render::room_base::units_per_nit();
                }
                ensure!(emissive >= 0.0 && emissive <= 20.0, "{}: '{}' bad emissive {emissive}", signs_manifest.display(), entry.material);
                let Some(mat_idx) = model.materials.iter().position(|m| m.name == entry.material) else {
                    continue;
                };
                let png_path = root.join(SIGNS_DIR).join(&entry.file);
                let png_bytes = std::fs::read(&png_path).with_context(|| format!("reading {}", png_path.display()))?;
                ensure!(
                    png_bytes.len() as u64 == entry.bytes,
                    "{}: size {} differs from provenance {}",
                    png_path.display(),
                    png_bytes.len(),
                    entry.bytes
                );
                let digest = eo_assets::glb::sha256_hex(&png_bytes);
                ensure!(
                    digest == entry.sha256,
                    "{}: sha256 {digest} differs from provenance {}",
                    png_path.display(),
                    entry.sha256
                );
                let rgba = decode_png_rgba(&png_bytes, entry.width, entry.height, &entry.file)?;
                sign_part_materials.insert(mat_idx as u32);
                slices.push(eo_render::station::StationSignSlice {
                    material: resolved[mat_idx],
                    kind,
                    emissive,
                    width: entry.width,
                    height: entry.height,
                    rgba,
                });
            }
            if !slices.is_empty() && has_uv {
                let (_uv_model, coords) = eo_assets::glb::cook_glb_with_uv0(&bytes)?;
                ensure!(coords.len() == model.positions.len(), "station: {} UVs for {} vertices", coords.len(), model.positions.len());
                eprintln!("subway: {} high-res UV0 station signs & posters verified from {}", slices.len(), SIGNS_DIR);
                eo_render::station::set_signs(slices);
                uv0 = Some(coords);
            } else {
                sign_part_materials.clear();
                eo_render::station::clear_signs();
            }
        } else {
            eo_render::station::clear_signs();
        }
        let lights_path = root.join(DIR).join(LIGHTS_FILE);
        let lights_spec = if lights_path.exists() {
            let ls: StationLights = serde_json::from_slice(
                &std::fs::read(&lights_path).with_context(|| format!("reading {}", lights_path.display()))?,
            )
            .with_context(|| format!("parsing {}", lights_path.display()))?;
            ensure!(ls.version == "embarcadero-lights-v1", "{}: unsupported version '{}'", lights_path.display(), ls.version);
            ensure!(
                ls.layout_sha256 == layout,
                "{}: layout_sha256 {} differs from deck layout {layout}",
                lights_path.display(),
                ls.layout_sha256
            );
            Some(ls.moved_down(drop))
        } else {
            None
        };
        let mut resolved = resolved;
        let mut lights_spec = lights_spec;
        // (`--listed-lamps-once`) the faces the lamps lie on get materials of their own
        if eo_render::lamps_once::launched() {
            if let Some(ls) = &mut lights_spec {
                mark_listed_faces(&mut model, &mut resolved, ls, materials);
            }
        }
        Ok(Self {
            model,
            light,
            uv0,
            sign_part_materials,
            esc_part_materials,
            materials: resolved,
            datum_y,
            concourse_y,
            opening_bounds,
            textures,
            lights_spec,
        })
    }

    /// Curated real-time practical lights, 5 cubemap probe boxes & 3 level volumes (`embarcadero-lights.json`).
    #[allow(dead_code)]
    pub fn lights_spec(&self) -> Option<&StationLights> {
        self.lights_spec.as_ref()
    }

    /// Its textured materials (None without the recipe file or with `--no-station-textures`).
    pub fn take_textures(&mut self) -> Option<Textures> {
        self.textures.take()
    }

    /// The camera's zone: the art's plan bounds plus street stairwell openings, under the street datum.
    pub fn zone(&self) -> eo_render::sky::StationZone {
        let mut min = [self.model.min[0], self.model.min[2]];
        let mut max = [self.model.max[0], self.model.max[2]];
        if let Some((o_lo, o_hi)) = self.opening_bounds {
            min[0] = min[0].min(o_lo[0] - OPENING_ZONE_MARGIN_M);
            min[1] = min[1].min(o_lo[1] - OPENING_ZONE_MARGIN_M);
            max[0] = max[0].max(o_hi[0] + OPENING_ZONE_MARGIN_M);
            max[1] = max[1].max(o_hi[1] + OPENING_ZONE_MARGIN_M);
        }
        eo_render::sky::StationZone { min, max, datum_y: self.datum_y as f32, exposure: STATION_EXPOSURE }
    }

    pub fn triangles(&self) -> u64 {
        self.model.triangles()
    }

    /// Collect hinged clear polycarbonate faregate door leaves (`faregate_glass_door`) from the
    /// appended station vertices, matching each unique door vertex to the nearest gate lane in `gates`
    /// (`(center_xz, paid_dir, across_dir, lane_w, id)`).
    #[allow(dead_code)]
    pub fn collect_faregate_doors(
        &self,
        scene: &Scene,
        vertex_base: usize,
        gates: &[([f64; 2], [f64; 2], [f64; 2], f64, String)],
    ) -> Vec<FaregateDoorLeaf> {
        if gates.is_empty() {
            return Vec::new();
        }
        let door_mats: BTreeSet<u32> = self
            .model
            .materials
            .iter()
            .enumerate()
            .filter_map(|(i, m)| (m.name == FAREGATE_DOOR_MAT).then_some(i as u32))
            .collect();
        if door_mats.is_empty() {
            return Vec::new();
        }
        let mut door_verts = BTreeSet::new();
        for part in &self.model.parts {
            if door_mats.contains(&part.material) {
                let end = (part.first_index + part.index_count) as usize;
                for &vi in &self.model.indices[part.first_index as usize..end.min(self.model.indices.len())] {
                    door_verts.insert(vi);
                }
            }
        }
        if door_verts.is_empty() {
            return Vec::new();
        }
        let norm2 = |d: [f64; 2]| {
            let l = d[0].hypot(d[1]);
            if l > 1e-9 { [d[0] / l, d[1] / l] } else { [1.0, 0.0] }
        };
        let norm_gates: Vec<([f64; 2], [f64; 2], [f64; 2], f64, &str)> = gates
            .iter()
            .map(|(c, p, a, w, id)| (*c, norm2(*p), norm2(*a), *w, id.as_str()))
            .collect();
        let mut grouped: BTreeMap<(usize, i8), Vec<(u32, Vertex)>> = BTreeMap::new();
        for vi in door_verts {
            let scene_vi = vertex_base + vi as usize;
            let Some(&vert) = scene.vertices.get(scene_vi) else {
                continue;
            };
            let pos = vert.pos;
            let mut best: Option<(usize, f64, f64)> = None;
            for (gi, (center, paid, across, lane_w, _)) in norm_gates.iter().enumerate() {
                let dx = pos[0] as f64 - center[0];
                let dz = pos[2] as f64 - center[1];
                let along = dx * paid[0] + dz * paid[1];
                let acr = dx * across[0] + dz * across[1];
                if acr.abs() <= lane_w * 0.65 && along.abs() <= 0.8 {
                    let d2 = along * along + acr * acr;
                    if best.is_none_or(|(_, bd2, _)| d2 < bd2) {
                        best = Some((gi, d2, acr));
                    }
                }
            }
            if let Some((gi, _, acr)) = best {
                let side_key: i8 = if acr < 0.0 { -1 } else { 1 };
                grouped.entry((gi, side_key)).or_default().push((scene_vi as u32, vert));
            }
        }
        grouped
            .into_iter()
            .map(|((gi, side_key), verts)| {
                let (center, paid, across, lane_w, id) = norm_gates[gi];
                let side = side_key as f32;
                let hinge = [
                    (center[0] + across[0] * (side as f64 * lane_w * 0.5)) as f32,
                    self.concourse_y,
                    (center[1] + across[1] * (side as f64 * lane_w * 0.5)) as f32,
                ];
                // Right-handed Y-axis rotation moves leaf_dir = -side * across initially along (-side * across.z, side * across.x).
                // Its dot with paid_dir is side * (across.x * paid.z - across.z * paid.x).
                let cross_y = across[0] * paid[1] - across[1] * paid[0];
                let swing_sign = if side as f64 * cross_y >= 0.0 { 1.0 } else { -1.0 };
                FaregateDoorLeaf { gate_id: id.to_string(), side, hinge, swing_sign, verts }
            })
            .collect()
    }

    /// Append the station to `scene`: its vertices once, and each material's triangles
    /// as one object per [`CELL_M`] plan cell. Returns the objects' range in the table.
    pub fn append(&self, scene: &mut Scene, materials: &MaterialTable) -> (usize, usize) {
        self.append_to(&mut scene.vertices, &mut scene.indices, &mut scene.objects, materials)
    }

    fn append_to(&self, vertices: &mut Vec<Vertex>, indices: &mut Vec<u32>, objects: &mut Vec<GpuObject>, materials: &MaterialTable) -> (usize, usize) {
        let base = vertices.len();
        let mut is_sign_vert = vec![false; self.model.positions.len()];
        let mut is_esc_vert = vec![false; self.model.positions.len()];
        let ix = &self.model.indices;
        if self.uv0.is_some() && !self.sign_part_materials.is_empty() {
            for part in &self.model.parts {
                if self.sign_part_materials.contains(&part.material) {
                    for &vi in &ix[part.first_index as usize..(part.first_index + part.index_count) as usize] {
                        is_sign_vert[vi as usize] = true;
                    }
                }
            }
        }
        if !self.esc_part_materials.is_empty() {
            for part in &self.model.parts {
                if self.esc_part_materials.contains(&part.material) {
                    for &vi in &ix[part.first_index as usize..(part.first_index + part.index_count) as usize] {
                        is_esc_vert[vi as usize] = true;
                    }
                }
            }
        }
        let uvs = self.uv0.as_deref();
        for (vi, ((&pos, &n), &e)) in self.model.positions.iter().zip(&self.model.normals).zip(&self.light).enumerate() {
            if is_sign_vert[vi] {
                let uv = uvs.map_or([0.0, 0.0], |u| u[vi]);
                vertices.push(Vertex { pos, color: pack_sign_uv_luma(uv, e), normal: mark_sign(n) });
            } else if is_esc_vert[vi] {
                vertices.push(Vertex { pos, color: pack_light(e), normal: mark_esc(n) });
            } else {
                vertices.push(Vertex { pos, color: pack_light(e), normal: mark_baked(n) });
            }
        }
        let first_object = objects.len();
        let ix = &self.model.indices;
        let p = &self.model.positions;
        for part in &self.model.parts {
            let tris = &ix[part.first_index as usize..(part.first_index + part.index_count) as usize];
            let mut cells: BTreeMap<(i32, i32), Vec<u32>> = BTreeMap::new();
            for t in tris.chunks_exact(3) {
                let c = |k: usize| (p[t[0] as usize][k] + p[t[1] as usize][k] + p[t[2] as usize][k]) / 3.0;
                let key = ((c(0) / CELL_M).floor() as i32, (c(2) / CELL_M).floor() as i32);
                cells.entry(key).or_default().extend_from_slice(t);
            }
            let material = self.materials[part.material as usize];
            for idx in cells.values() {
                let (mut lo, mut hi) = ([f32::MAX; 3], [f32::MIN; 3]);
                for &i in idx {
                    for k in 0..3 {
                        lo[k] = lo[k].min(p[i as usize][k]);
                        hi[k] = hi[k].max(p[i as usize][k]);
                    }
                }
                let first = indices.len() as u32;
                indices.extend_from_slice(idx);
                let mut obj = GpuObject::new(ObjectKind::Model, lo, hi, first, idx.len() as u32, base as i32);
                obj.material = material;
                if materials.gpu[material as usize].is_blend() {
                    obj.kind |= BLEND_BIT;
                }
                objects.push(obj);
            }
        }
        (first_object, objects.len())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Between two levels lies only the slab, and its edge stands open to the escalators' well: every
    /// height from the lowest floor to the concourse's ceiling belongs to a level.
    #[test]
    fn no_height_between_the_levels_belongs_to_the_street() {
        let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../../public/assets/stations/embarcadero/embarcadero-lights.json");
        let lights: StationLights = serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
        let levels: Vec<_> = lights.volumes.iter().map(|v| (v.floor_y, lights.top_of(v))).collect();
        let (lo, hi) = levels.iter().fold((f64::MAX, f64::MIN), |a, l| (a.0.min(l.0), a.1.max(l.1)));
        let mut y = lo;
        while y < hi {
            assert!(levels.iter().any(|l| (l.0..=l.1).contains(&y)), "{y} m lies in no level of {levels:?}");
            y += 0.02;
        }
    }

    /// From the street down the stair to the lowest platform, and at every step between: what follows
    /// the camera indoors comes on by and by. It came on in one picture at the concourse's ceiling,
    /// and the shadows on the stair went black.
    #[test]
    fn the_way_down_from_the_street_is_no_step() {
        let spec: StationLights = serde_json::from_slice(&std::fs::read(concat!(env!("CARGO_MANIFEST_DIR"), "/../../public/assets/stations/embarcadero/embarcadero-lights.json")).unwrap()).unwrap();
        let rooms: Vec<_> = spec.volumes.iter().map(|v| eo_render::room_base::RoomSpec {
            origin: v.origin_xz, across: v.across_xz, back: v.back_xz, size: v.extent_xz, floor: v.floor_y, top: spec.top_of(v), closed: true, ..Default::default()
        }.volume(None).unwrap()).collect();
        let c = &spec.volumes[0];
        // (the middle of the plan, inside every level's)
        let mid = |k: usize| (c.origin_xz[k] + c.across_xz[k] * c.extent_xz[0] / 2.0 + c.back_xz[k] * c.extent_xz[1] / 2.0) as f32;
        // (the concourse lies 5.8 m under the street, `subway_deck`)
        let street = Some((c.floor_y + 5.8) as f32);
        let share = |y: f64| eo_render::interior_volumes::eye_share(&rooms, [mid(0), y as f32, mid(1)], street);
        let (top, bottom) = (c.ceil_y + 2.5, spec.volumes[2].floor_y + 1.0);
        let steps = ((top - bottom) / 0.01) as usize;
        let mut last = 0.0;
        for i in 0..=steps {
            let y = top - i as f64 * 0.01;
            let s = share(y);
            // (a stair is walked down at under 1 cm a picture)
            assert!(s >= last && s - last < 0.02, "at {y:.2}: {last} to {s}");
            last = s;
        }
        assert_eq!((share(top), share(c.floor_y + 1.7), last), (0.0, 1.0, 1.0));
        // a room on the street has no way in through its ceiling: the lens under it is in the room
        let high = [mid(0), (c.ceil_y - 0.1) as f32, mid(1)];
        assert_eq!(eo_render::interior_volumes::eye_share(&rooms, high, None), 1.0);
    }

    #[test]
    fn a_baked_vertex_carries_its_mark_and_its_code() {
        let n = eo_assets::glb::pack_normal(glam::Vec3::Y);
        let m = mark_baked(n);
        assert_eq!(m & 0x00ff_ffff, n & 0x00ff_ffff, "the normal kept");
        assert_eq!((m >> 24) as i8 as f32 / 127.0 * 127.0, 24.0, "draw.wgsl reads normal.w * 127 = 24");
        // the shader decodes the code per vertex: L = E^2 / (1 - E^2)
        let l = 2.0f32;
        let e = (l / (1.0 + l)).sqrt();
        let c = pack_light([e, e, e]);
        let back = (c & 0xff) as f32 / 255.0;
        let decoded = back * back / (1.0 - back * back);
        assert!((decoded - l).abs() / l < 0.04, "{decoded} for {l}: one byte step");
        assert_eq!(c >> 24, 0xff);
    }

    /// The installed art: verified, every vertex baked, materials the station's own,
    /// lit where people stand (the marble floor's median about the look-dev's), and
    /// built on the layout this build's deck makes on the city's ground.
    /// (`--listed-lamps-once`) On the installed station: every triangle stays, the lamp tubes'
    /// faces under a lamp go to marked copies, and no sign, poster or shaft glow does.
    #[test]
    fn listed_lamps_once_marks_the_installed_stations_tubes_and_nothing_else() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        if !root.join(DIR).join(PROVENANCE_FILE).exists() {
            eprintln!("skip: no station art at {DIR}");
            return;
        }
        let paths = eo_data::DataPaths::discover().expect("data paths");
        let elevation = eo_data::ElevationGrid::load(&paths).expect("elevation");
        let mut table = MaterialTable::default();
        let mut st = Station::load(&root, &|x, z| elevation.sample(x, z).unwrap_or(0.0), &mut table).expect("the station loads");
        let ls = st.lights_spec.clone().expect("the lamp list");
        let triangles = st.triangles();
        let mut before: Vec<[u32; 3]> = st.model.indices.chunks_exact(3).map(|t| [t[0], t[1], t[2]]).collect();
        let mut ls = ls;
        let listed_lamps = ls.lights.len();
        mark_listed_faces(&mut st.model, &mut st.materials, &mut ls, &mut table);
        let made = &ls.lights[listed_lamps..];
        assert!((300..700).contains(&made.len()), "{} lamps made", made.len());
        assert!(made.iter().all(|l| l.id.starts_with(ADDED) && l.half_len_m <= 2.06 && l.range_m <= 7.5 && l.dir[1] < -0.5 && l.candela > 0.0));
        let gpu = ls.shop_lights();
        assert!(gpu[..listed_lamps].iter().all(|l| l.security == 1.0) && gpu[listed_lamps..].iter().all(|l| l.security == 0.75));
        let mut after: Vec<[u32; 3]> = st.model.indices.chunks_exact(3).map(|t| [t[0], t[1], t[2]]).collect();
        before.sort_unstable();
        after.sort_unstable();
        assert_eq!(before, after, "the same triangles");
        assert_eq!(st.triangles(), triangles);
        assert_eq!(st.model.materials.len(), st.materials.len());
        let both = eo_render::authored::F_LISTED_LAMP | eo_render::authored::F_ADDED_LAMP;
        let mut marked: Vec<&str> = st
            .model
            .parts
            .iter()
            .filter(|p| table.gpu[st.materials[p.material as usize] as usize].flags & both != 0)
            .map(|p| st.model.materials[p.material as usize].name.as_str())
            .collect();
        marked.sort_unstable();
        marked.dedup();
        assert_eq!(marked, ["tube0", "tube1"]);
        let covered: u32 = st.model.parts.iter().map(|p| p.index_count).sum();
        assert_eq!(covered as usize, st.model.indices.len(), "every index in one part");
    }

    #[test]
    fn the_installed_station_loads_on_its_layout() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        if !root.join(DIR).join(PROVENANCE_FILE).exists() {
            eprintln!("skip: no station art at {DIR}");
            return;
        }
        let paths = eo_data::DataPaths::discover().expect("data paths");
        let elevation = eo_data::ElevationGrid::load(&paths).expect("elevation");
        let mut table = MaterialTable::default();
        let mut st = Station::load(&root, &|x, z| elevation.sample(x, z).unwrap_or(0.0), &mut table).expect("the station loads");
        // every recipe names a material of the GLB and a set the game has (the shared sets, set A's, the stations')
        let tex = st.take_textures().expect("the recipes beside the GLB");
        let known: Vec<&str> = eo_assets::cc0::MATERIAL_SETS.iter().map(|d| d.id).chain(eo_render::cc0::STATION_SETS.iter().map(|d| d.id)).collect();
        let (axis, all) = tex.resolve(|_| Some(0));
        assert!(all.len() >= 10, "{} textured materials", all.len());
        assert!((axis[0].hypot(axis[1]) - 1.0).abs() < 1e-4, "the axis {axis:?}");
        let missing: Vec<&str> = tex.sets().filter(|s| !known.contains(s)).collect();
        assert!(missing.iter().all(|s| *s == "Grate002"), "sets the game cannot load: {missing:?}");
        assert!(st.triangles() > 100_000, "{} triangles", st.triangles());
        let marble = st.model.materials.iter().position(|m| m.name == "marble").expect("a marble floor") as u32;
        let part = st.model.parts.iter().find(|p| p.material == marble).unwrap();
        let mut l: Vec<f32> = st.model.indices[part.first_index as usize..(part.first_index + part.index_count) as usize]
            .iter()
            .map(|&i| {
                let e = st.light[i as usize][1];
                e * e / (1.0 - e * e).max(1e-4)
            })
            .collect();
        l.sort_by(f32::total_cmp);
        let median = l[l.len() / 2];
        assert!((1.0..4.0).contains(&median), "the marble floor's median light {median}");
        let (mut vertices, mut indices, mut objects) = (Vec::new(), Vec::new(), Vec::new());
        let (a, b) = st.append_to(&mut vertices, &mut indices, &mut objects, &table);
        assert!(b - a > st.model.parts.len(), "cut into cells: {} objects", b - a);
        assert_eq!(indices.len(), st.model.indices.len(), "every triangle in one cell");
        assert!(
            vertices.iter().all(|v: &Vertex| {
                let w = v.normal >> 24;
                w == BAKED_W
                    || (!st.sign_part_materials.is_empty() && w == SIGN_W)
                    || (!st.esc_part_materials.is_empty() && w == ESC_W)
            }),
            "every station vertex carries BAKED_W, SIGN_W, or ESC_W"
        );
        // dynamic 1:1 layout heights propagated into WGSL (not the stale 1.25x -4.809/-11.413/-17.986 constants)
        let wgsl = eo_render::station::wgsl();
        assert!(wgsl.contains("const ST_LEVEL_Y: vec3<f32> ="), "dynamic level heights emitted");
        assert!(wgsl.contains("const ST_CEIL_Y: vec3<f32> ="), "dynamic ceiling heights emitted");
        assert!(wgsl.contains("const ST_TRACKBED_Y: vec2<f32> ="), "dynamic trackbed heights emitted");
        assert!(!wgsl.contains("-4.809") && !wgsl.contains("-11.413") && !wgsl.contains("-17.986"), "stale 1.25x heights must not appear");
        let (_, datum_y, lay, openings) = build_layout(&|x, z| elevation.sample(x, z).unwrap_or(0.0)).expect("build_layout");
        // every cell between the BART trackbed and a storey over the street: a part built at
        // kilometres off (2026-12-09: escalator soffit joints at y -1704 m) stretches the far
        // shadow map's height range over the whole city
        let (lo, hi) = (lay.level_y[2] - 3.0, datum_y as f32 + 12.0);
        let outside: Vec<_> = objects[a..b].iter().filter(|o| o.min[1] < lo || o.max[1] > hi).map(|o| (o.min[1], o.max[1])).collect();
        assert!(outside.is_empty(), "station cells outside y {lo}..{hi}: {outside:?}");
        assert!(lay.level_y[0] > -3.8 && lay.level_y[0] < -2.6, "concourse floor 1:1 y: {}", lay.level_y[0]);
        assert!(lay.level_y[1] > -9.1 && lay.level_y[1] < -7.9, "muni floor 1:1 y: {}", lay.level_y[1]);
        assert!(lay.level_y[2] > -14.4 && lay.level_y[2] < -13.1, "bart floor 1:1 y: {}", lay.level_y[2]);
        assert!(lay.half_w[0] > 8.0 && lay.half_w[0] < 18.0, "concourse half-width: {}", lay.half_w[0]);
        assert!(lay.half_w[1] > 5.0 && lay.half_w[1] < 12.0, "platform half-width: {}", lay.half_w[1]);
        if let Some((o_lo, o_hi)) = openings {
            let z = st.zone();
            assert!(z.min[0] <= o_lo[0] && z.min[1] <= o_lo[1] && z.max[0] >= o_hi[0] && z.max[1] >= o_hi[1], "StationZone covers all street stairwell openings");
        }
        if let Some(ls) = st.lights_spec() {
            assert_eq!(ls.volumes.len(), 3, "3 level InteriorVolumes (concourse, muni, bart)");
            assert_eq!(ls.probes.len(), 5, "5 parallax-corrected local cubemap probe boxes");
            for pr in &ls.probes {
                for k in 0..3 {
                    assert!(pr.box_min[k] < pr.pos[k] && pr.pos[k] < pr.box_max[k], "probe '{}' pos inside box on axis {k}", pr.id);
                }
            }
            assert!(ls.lights.len() >= 100, "curated practical bays: {}", ls.lights.len());
            let shadow_heroes = ls.lights.iter().filter(|l| l.shadow).count();
            assert!((6..=8).contains(&shadow_heroes), "6-8 hero shadow lights, got {shadow_heroes}");
            let gpu_vols = ls.interior_volumes();
            assert_eq!(gpu_vols.len(), 3, "all 3 station levels convert to valid InteriorVolumes");
            assert!(gpu_vols.iter().all(|v| (v.flags() & eo_render::interior_volumes::IV_DEPTH_HAZE) != 0));
            let gpu_probes = ls.interior_probes();
            assert_eq!(gpu_probes.len(), 5);
            let gpu_lights = ls.shop_lights();
            assert_eq!(gpu_lights.len(), ls.lights.len());
            assert!(gpu_lights.iter().all(eo_render::shop_lights::is_interior));
            assert_eq!(
                gpu_lights.iter().filter(|l| eo_render::shop_lights::is_shadowed_interior(l)).count(),
                shadow_heroes,
                "shadow hero count preserved in GpuShopLight::kind"
            );
        }
        eprintln!("{} objects, marble median light {median}, levels {:?}, half_w {:?}", b - a, lay.level_y, lay.half_w);
    }

    #[test]
    fn sign_vertex_packs_bit_exact_uv0_corners_and_baked_luma() {
        let n = eo_assets::glb::pack_normal(glam::Vec3::X);
        let m = mark_sign(n);
        assert_eq!(m & 0x00ff_ffff, n & 0x00ff_ffff);
        assert_eq!(m >> 24, SIGN_W);
        let l = 1.8f32;
        let e = (l / (1.0 + l)).sqrt();
        for uv in [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [0.375, 0.625]] {
            let c = pack_sign_uv_luma(uv, [e, e, e]);
            // Exact WGSL vertex decode:
            let r = c & 0xff;
            let g = (c >> 8) & 0xff;
            let b = (c >> 16) & 0xff;
            let a = (c >> 24) & 0xff;
            let u = (r | ((b & 15) << 8)) as f32 / 4095.0;
            let v = (g | ((b >> 4) << 8)) as f32 / 4095.0;
            assert!((u - uv[0]).abs() < 3e-4, "u {u} vs {}", uv[0]);
            assert!((v - uv[1]).abs() < 3e-4, "v {v} vs {}", uv[1]);
            if uv[0] == 0.0 || uv[0] == 1.0 {
                assert_eq!(u, uv[0], "corner u bit-exact");
            }
            if uv[1] == 0.0 || uv[1] == 1.0 {
                assert_eq!(v, uv[1], "corner v bit-exact");
            }
            let el = a as f32 / 255.0;
            let decoded_l = el * el / (1.0 - el * el);
            assert!((decoded_l - l).abs() / l < 0.04, "luma {decoded_l} vs {l}");
        }
    }

    #[test]
    fn signs_provenance_parses_and_png_decoder_expands_rgb_to_rgba() {
        let json = r#"{
            "version": "station-signs-v1",
            "signs": [
                {
                    "material": "poster0",
                    "file": "poster0.png",
                    "kind": "poster",
                    "width": 2,
                    "height": 2,
                    "bytes": 100,
                    "sha256": "0000"
                },
                {
                    "material": "sign_led_bart",
                    "file": "sign_led_bart.png",
                    "kind": "led",
                    "width": 4,
                    "height": 1,
                    "bytes": 100,
                    "sha256": "1111",
                    "emissive": 3.5
                }
            ]
        }"#;
        let sp: SignsProvenance = serde_json::from_str(json).expect("manifest parses");
        assert_eq!(sp.signs.len(), 2);
        assert_eq!(parse_sign_kind(&sp.signs[0].kind).unwrap(), eo_render::station::SignKind::Poster);
        assert_eq!(parse_sign_kind(&sp.signs[1].kind).unwrap(), eo_render::station::SignKind::Led);
        assert_eq!(sp.signs[1].emissive, Some(3.5));
        // Encode a 2x2 RGB8 PNG in memory and verify decode_png_rgba expands alpha to 255 cleanly.
        let mut png_buf = Vec::new();
        {
            let mut enc = png::Encoder::new(&mut png_buf, 2, 2);
            enc.set_color(png::ColorType::Rgb);
            enc.set_depth(png::BitDepth::Eight);
            let mut w = enc.write_header().unwrap();
            w.write_image_data(&[10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120]).unwrap();
        }
        let rgba = decode_png_rgba(&png_buf, 2, 2, "test.png").expect("rgb png decodes");
        assert_eq!(rgba, vec![10, 20, 30, 255, 40, 50, 60, 255, 70, 80, 90, 255, 100, 110, 120, 255]);
    }

    #[test]
    fn optional_recipe_fields_default_cleanly_and_override_when_present() {
        let json = r#"{
            "materials": {
                "legacy": {
                    "set": "Marble012",
                    "repeat_m": 0.8,
                    "albedo": [0.42, 0.42, 0.46],
                    "flatten": 0.2,
                    "saturation": 1.0,
                    "roughness": { "base": 0.14, "gain": 0.8 },
                    "normal": 1.0
                },
                "upgraded": {
                    "set": "Metal009",
                    "repeat_m": 0.6,
                    "albedo": [0.74, 0.75, 0.76],
                    "flatten": 0.1,
                    "saturation": 0.2,
                    "roughness": { "base": 0.12, "gain": 0.6 },
                    "normal": 0.9,
                    "metalness": 0.94,
                    "grout_depth": 1.3,
                    "grout_rough": 0.95,
                    "ao": 0.8,
                    "rough_scuff": 0.05
                }
            }
        }"#;
        let parsed: TexFile = serde_json::from_str(json).expect("recipe parses");
        let legacy = &parsed.materials["legacy"];
        assert!(legacy.metalness.is_none() && legacy.grout_depth.is_none() && legacy.grout_rough.is_none() && legacy.ao.is_none() && legacy.rough_scuff.is_none());
        let up = &parsed.materials["upgraded"];
        assert_eq!(up.metalness, Some(0.94));
        assert_eq!(up.grout_depth, Some(1.3));
        assert_eq!(up.grout_rough, Some(0.95));
        assert_eq!(up.ao, Some(0.8));
        assert_eq!(up.rough_scuff, Some(0.05));
    }

    #[test]
    fn moving_escalator_vertex_carries_esc_w_and_material_matcher() {
        let n = eo_assets::glb::pack_normal(glam::Vec3::Y);
        let m = mark_esc(n);
        assert_eq!(m & 0x00ff_ffff, n & 0x00ff_ffff, "normal xyz preserved");
        assert_eq!(m >> 24, ESC_W, "ESC_W = 26");
        assert!(is_moving_esc_material("esc_step_moving"));
        assert!(is_moving_esc_material("esc_step_yellow_moving"));
        assert!(is_moving_esc_material("esc_step_moving_bart"));
        assert!(!is_moving_esc_material("marble"));
        assert!(!is_moving_esc_material("steel"));
    }

    #[test]
    fn faregate_door_leaf_rotates_vertices_and_normals_cleanly_around_hinge() {
        let hinge = [10.0f32, -3.96, -5.0];
        let rest_n = mark_baked(eo_assets::glb::pack_normal(glam::Vec3::new(0.0, 0.0, -1.0)));
        let rest_c = pack_light([0.8, 0.8, 0.8]);
        // 3 vertices: two contiguous (100, 101) and one separated (105) to test span coalescing.
        // Leaf extends along -X from the right hinge (+X side), swinging toward -Z (paid_dir = (0, -1)):
        // across = (1, 0), paid = (0, -1), side = +1 => cross_y = -1 => swing_sign = -1.
        let v_hinge = Vertex { pos: [10.0, -3.5, -5.0], color: rest_c, normal: rest_n };
        let v_tip = Vertex { pos: [9.6, -3.5, -5.0], color: rest_c, normal: rest_n };
        let v_top = Vertex { pos: [9.6, -2.13, -5.0], color: rest_c, normal: rest_n };
        let leaf = FaregateDoorLeaf {
            gate_id: "east-0".to_string(),
            side: 1.0,
            hinge,
            swing_sign: -1.0,
            verts: vec![(100, v_hinge), (101, v_tip), (105, v_top)],
        };
        // Closed (0.0): exact rest pose and coalesced into 2 spans (100..102 and 105..106).
        let closed = write_faregate_leaf(&leaf, 0.0);
        assert_eq!(closed.len(), 2);
        assert_eq!(closed[0].0, 100);
        assert_eq!(closed[0].1.len(), 2);
        assert_eq!(closed[1].0, 105);
        assert_eq!(closed[1].1.len(), 1);
        assert_eq!(closed[0].1[1].pos, v_tip.pos);
        assert_eq!(closed[0].1[1].normal, v_tip.normal);

        // Fully open (1.0 => -1.48 rad ~ -84.8 deg): hinge stays fixed, leaf length preserved,
        // tip moves in -Z (toward paid_dir), height Y preserved, normal rotated rigidly, BAKED_W kept.
        let open = write_faregate_leaf(&leaf, 1.0);
        assert_eq!(open.len(), 2);
        let oh = open[0].1[0];
        let ot = open[0].1[1];
        let otop = open[1].1[0];
        assert!((oh.pos[0] - hinge[0]).abs() < 1e-6 && (oh.pos[2] - hinge[2]).abs() < 1e-6, "hinge fixed");
        assert!((ot.pos[1] - v_tip.pos[1]).abs() < 1e-6 && (otop.pos[1] - v_top.pos[1]).abs() < 1e-6, "Y unchanged");
        let rest_len = (v_tip.pos[0] - hinge[0]).hypot(v_tip.pos[2] - hinge[2]);
        let open_len = (ot.pos[0] - hinge[0]).hypot(ot.pos[2] - hinge[2]);
        assert!((open_len - rest_len).abs() < 1e-5, "rigid length preserved: {open_len} vs {rest_len}");
        let tip_dz = ot.pos[2] - hinge[2];
        assert!(tip_dz < -0.39, "leaf swung cleanly toward paid_dir (-Z): dz={tip_dz}");
        assert_eq!(ot.color, rest_c, "baked light colour preserved");
        assert_eq!(ot.normal >> 24, BAKED_W, "BAKED_W tag preserved");
        // Rest normal was (0, 0, -1). Rotated by theta = -1.48 rad around +Y:
        // rx = -sin(-1.48) = +sin(1.48) ~ +0.996, rz = -cos(-1.48) ~ -0.091.
        let rn = eo_assets::glb::unpack_normal(ot.normal);
        assert!((rn.length() - 1.0).abs() < 0.02, "rotated normal unit length: {rn:?}");
        assert!((rn.x - 1.48f32.sin()).abs() < 0.02, "rotated normal x: {rn:?}");
        assert!((rn.z + 1.48f32.cos()).abs() < 0.02, "rotated normal z: {rn:?}");
    }

    #[test]
    fn collect_faregate_doors_splits_left_and_right_leaves_with_matching_swing_signs() {
        let n = eo_assets::glb::pack_normal(glam::Vec3::NEG_Z);
        let model = CookedModel {
            uv0: Vec::new(),
            uv1: Vec::new(),
            positions: vec![
                [9.70, -3.5, -5.0],  // left leaf (x < 10.0)
                [9.95, -2.2, -5.0],  // left leaf tip
                [10.05, -2.2, -5.0], // right leaf tip
                [10.30, -3.5, -5.0], // right leaf (x > 10.0)
            ],
            normals: vec![n; 4],
            indices: vec![0, 1, 2, 2, 3, 0],
            parts: vec![eo_assets::glb::CookedPart {
                first_index: 0,
                index_count: 6,
                material: 0,
                min: [9.7, -3.5, -5.0],
                max: [10.3, -2.2, -5.0],
            }],
            materials: vec![eo_assets::glb::CookedMaterial {
                extension_maps: Vec::new(),
                extensions: Default::default(),
                name: FAREGATE_DOOR_MAT.to_string(),
                base_color: [0.9, 0.95, 1.0, 0.25],
                metallic: 0.0,
                roughness: 0.06,
                emissive: [0.0; 3],
                emissive_strength: 0.0,
                alpha_mode: eo_assets::glb::AlphaMode::Blend,
                alpha_cutoff: 0.5,
                double_sided: true,
            }],
            min: [9.7, -3.5, -5.0],
            max: [10.3, -2.2, -5.0],
            ..CookedModel::default()
        };
        let st = Station {
            model,
            light: vec![[0.8; 3]; 4],
            uv0: None,
            sign_part_materials: BTreeSet::new(),
            esc_part_materials: BTreeSet::new(),
            materials: vec![0],
            datum_y: 2.2,
            concourse_y: -3.96,
            opening_bounds: None,
            textures: None,
            lights_spec: None,
        };
        let mut scene = Scene {
            vertices: vec![Vertex { pos: [0.0; 3], color: 0, normal: 0 }; 10],
            indices: Vec::new(),
            objects: Vec::new(),
            stats: eo_render::scene::SceneStats::default(),
            world_min: [0.0; 3],
            world_max: [0.0; 3],
        };
        let vbase = scene.vertices.len();
        let mut mats = MaterialTable::default();
        let _ = mats.named("dummy", GpuMaterial::vertex_colour());
        st.append(&mut scene, &mats);

        // Gate centered at (10.0, -5.0), paid_dir = (0, -1), across_dir = (1, 0), lane_w = 0.62.
        let gates = vec![([10.0, -5.0], [0.0, -1.0], [1.0, 0.0], 0.62, "east-0".to_string())];
        let leaves = st.collect_faregate_doors(&scene, vbase, &gates);
        assert_eq!(leaves.len(), 2);
        let left = leaves.iter().find(|l| l.side < 0.0).expect("left leaf");
        let right = leaves.iter().find(|l| l.side > 0.0).expect("right leaf");
        assert_eq!(left.gate_id, "east-0");
        assert_eq!(right.gate_id, "east-0");
        assert_eq!(left.verts.len(), 2);
        assert_eq!(right.verts.len(), 2);
        assert_eq!(left.verts[0].0, (vbase + 0) as u32);
        assert_eq!(right.verts[0].0, (vbase + 2) as u32);
        // Both left and right leaves must swing their tips toward paid_dir (0, -1) when open_frac = 1.0!
        for leaf in [left, right] {
            let spans = write_faregate_leaf(leaf, 1.0);
            for (_, vs) in spans {
                for v in vs {
                    assert!(v.pos[2] <= -5.0 + 1e-4, "leaf side {} moved wrong way: {:?}", leaf.side, v.pos);
                }
            }
            let tip = write_faregate_leaf(leaf, 1.0)
                .into_iter()
                .flat_map(|(_, vs)| vs)
                .map(|v| v.pos[2])
                .fold(f32::INFINITY, f32::min);
            assert!(tip < -5.2, "leaf side {} tip swung into paid zone (-Z): {tip}", leaf.side);
        }
    }

    #[test]
    fn weld_floor_light_seams_averages_coincident_marble_vertices_linearly() {
        let up = eo_assets::glb::pack_normal(glam::Vec3::Y);
        let encode = |l: f32| (l / (1.0 + l)).sqrt();
        let decode = |e: f32| e * e / (1.0 - e * e);
        let model = CookedModel {
            uv0: Vec::new(),
            uv1: Vec::new(),
            positions: vec![
                [10.0, -3.96, -5.0],
                [10.002, -3.96, -5.001], // coincident within 1 cm
                [12.0, -3.96, -5.0],     // separate vertex
            ],
            normals: vec![up; 3],
            indices: vec![0, 1, 2],
            parts: vec![eo_assets::glb::CookedPart {
                first_index: 0,
                index_count: 3,
                material: 0,
                min: [10.0, -3.96, -5.001],
                max: [12.0, -3.96, -5.0],
            }],
            materials: vec![eo_assets::glb::CookedMaterial {
                extension_maps: Vec::new(),
                extensions: Default::default(),
                name: "marble".to_string(),
                base_color: [0.42, 0.42, 0.46, 1.0],
                metallic: 0.0,
                roughness: 0.2,
                emissive: [0.0; 3],
                emissive_strength: 0.0,
                alpha_mode: eo_assets::glb::AlphaMode::Opaque,
                alpha_cutoff: 0.5,
                double_sided: false,
            }],
            min: [10.0, -3.96, -5.001],
            max: [12.0, -3.96, -5.0],
            ..CookedModel::default()
        };
        let mut light = vec![[encode(1.6); 3], [encode(4.0); 3], [encode(2.5); 3]];
        weld_floor_light_seams(&model, &mut light);
        let l0 = decode(light[0][1]);
        let l1 = decode(light[1][1]);
        let l2 = decode(light[2][1]);
        assert!((l0 - 2.8).abs() < 1e-4 && (l1 - 2.8).abs() < 1e-4, "coincident seam averaged linearly: {l0}, {l1}");
        assert!((l2 - 2.5).abs() < 1e-4, "non-coincident vertex untouched: {l2}");
    }

    #[test]
    fn station_glass_materials_use_physical_thin_glass_flags_and_absorption() {
        let mk = |name: &str, rough: f32| eo_assets::glb::CookedMaterial {
            extension_maps: Vec::new(),
            extensions: Default::default(),
            name: name.to_string(),
            base_color: [0.8, 0.85, 0.85, 1.0],
            metallic: 0.0,
            roughness: rough,
            emissive: [0.0; 3],
            emissive_strength: 0.0,
            alpha_mode: eo_assets::glb::AlphaMode::Blend,
            alpha_cutoff: 0.5,
            double_sided: true,
        };
        let expected_flags = F_GLASS | F_BLEND | F_THIN_GLASS;
        for (name, tr, want_abs) in [
            ("booth_glass", 0.91, 0.05f32),
            ("guard_glass", 0.68, 0.09),
            ("shaft_glass", 0.72, 0.18),
            ("smoked", 0.62, 0.18),
            ("faregate_glass_door", 0.76, 0.06),
        ] {
            let gpu = station_material(&mk(name, 0.06), tr);
            assert_eq!(gpu.flags, expected_flags, "{name} flags");
            assert!((gpu.thin_absorption - want_abs).abs() < 1e-5, "{name} thin_absorption: {}", gpu.thin_absorption);
            assert!((gpu.base[3] - want_abs).abs() < 1e-5, "{name} base.a: {}", gpu.base[3]);
            assert!(gpu.base[1] > gpu.base[0], "{name} subtle green tempered tint: {:?}", gpu.base);
            assert!(gpu.is_blend(), "{name} stays in blend pass");
        }
        let opaque = station_material(&mk("marble", 0.2), 0.0);
        assert_eq!(opaque.flags, 0);
        assert_eq!(opaque.thin_absorption, 0.0);
        assert_eq!(opaque.base[3], 1.0);
    }
}
