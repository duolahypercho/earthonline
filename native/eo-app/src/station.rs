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
use eo_render::authored::{F_BLEND, GpuMaterial, MaterialTable};
use eo_render::scene::{BLEND_BIT, GpuObject, ObjectKind, Scene, Vertex};
use serde::Deserialize;
use std::collections::BTreeMap;
use std::path::Path;

const DIR: &str = "public/assets/stations/embarcadero";
const PROVENANCE_FILE: &str = "embarcadero-station.provenance.json";
/// Each textured material's recipe (build_embarcadero.py `--texture-spec`), beside the GLB.
const TEXTURES_FILE: &str = "embarcadero-station.textures.json";
/// The station the art draws (`eo_landmarks::subway::station`).
pub const STATION: &str = "Embarcadero";
/// Normal w byte of a baked vertex (draw.wgsl `ST_BAKED_W`).
pub const BAKED_W: u32 = 24;
/// The cull cell (m): each material's triangles are cut into objects this wide in
/// plan, so the frustum and occlusion culls skip what the eye cannot see of a box
/// over 200 m long. INFERRED (a few columns' bays; a few hundred objects).
const CELL_M: f32 = 16.0;
/// The camera's exposure below the street (sky.rs `StationZone`): the look-dev renders'
/// (Blender's AgX at -0.2 EV over the baked units, `build_embarcadero.py`). INFERRED until
/// matched against the reference photos in the game's own camera.
pub const STATION_EXPOSURE: f64 = 0.870_550_563; // 2^-0.2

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
        let v = self
            .specs
            .iter()
            .filter_map(|(mi, t)| {
                let layer = layer_of(&t.set)?;
                let j = t.joints.as_ref();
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

/// The station's baked model, ready to append to the scene.
pub struct Station {
    model: CookedModel,
    /// Each vertex's encoded light (E per channel), as baked.
    light: Vec<[f32; 3]>,
    /// Each glTF material's index in the material table.
    materials: Vec<u32>,
    /// The street datum over the station (the deck's).
    datum_y: f64,
    /// Its textured materials (None: no recipe file, or `--no-station-textures`).
    textures: Option<Textures>,
}

/// The deck layout's bytes as the art build reads them (the `subway_layout` example's
/// stdout) on the ground `height_at`.
pub fn layout_bytes(height_at: &dyn Fn(f64, f64) -> f64) -> Result<(String, f64, [f32; 2])> {
    let dims = eo_landmarks::subway::dimensions()?;
    let s = eo_landmarks::subway::station(STATION)?;
    let b = eo_landmarks::subway_deck::build(s, dims, height_at)?;
    // the box's axis (the deck's view looks down it): x east, z south
    let h = b.deck.view.heading_deg.to_radians();
    Ok((b.layout_json(), b.datum_y, [h.sin() as f32, -h.cos() as f32]))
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

/// A glTF material as the station's own entry (never a kit or city material of the same
/// name): its factors, its emission x strength, and a transmitting pane drawn blended.
fn station_material(m: &eo_assets::glb::CookedMaterial, transmission: f32) -> GpuMaterial {
    let s = m.emissive_strength;
    let opacity = (1.0 - transmission).clamp(0.05, 1.0);
    GpuMaterial {
        base: [m.base_color[0], m.base_color[1], m.base_color[2], if transmission > 0.0 { opacity } else { 1.0 }],
        emissive: [m.emissive[0] * s, m.emissive[1] * s, m.emissive[2] * s, 0.0],
        params: [m.roughness, m.metallic, 0.0, 0.0],
        layer: -1,
        flags: if transmission > 0.0 { F_BLEND } else { 0 },
        rough_flatten: 0.0,
        thin_absorption: 0.0,
    }
}

/// One encoded light channel as its byte (E in 0..1).
fn e_byte(e: f32) -> u32 {
    (e.clamp(0.0, 1.0) * 255.0).round() as u32
}

/// The vertex colour of a baked vertex: E per channel in r, g, b (Unorm8x4, byte 0 r).
pub fn pack_light(e: [f32; 3]) -> u32 {
    e_byte(e[0]) | e_byte(e[1]) << 8 | e_byte(e[2]) << 16 | 0xff << 24
}

/// A packed normal (`eo_assets::glb::pack_normal`, w 0) marked baked.
pub fn mark_baked(normal: u32) -> u32 {
    (normal & 0x00ff_ffff) | (BAKED_W << 24)
}

impl Station {
    /// Load and verify the station's art (`root`: the repository), checked against the
    /// layout the deck builds on `height_at` (eo-net `game.rs`'s ground: the elevation grid).
    pub fn load(root: &Path, height_at: &dyn Fn(f64, f64) -> f64, materials: &mut MaterialTable) -> Result<Self> {
        let side = root.join(DIR).join(PROVENANCE_FILE);
        let p: Provenance = serde_json::from_slice(&std::fs::read(&side).with_context(|| format!("reading {}", side.display()))?)
            .with_context(|| format!("parsing {}", side.display()))?;
        ensure!(p.bake.encoding.starts_with("E = sqrt(L / (1 + L))"), "station bake encoding '{}' is not the shader's", p.bake.encoding);
        let (layout, datum_y, axis) = layout_bytes(height_at)?;
        let layout = eo_assets::glb::sha256_hex(layout.as_bytes());
        ensure!(
            layout == p.layout_sha256,
            "the station art was built on another layout (art {}, this deck {layout}): rebuild it (scripts/blender-subway/build_embarcadero.py --export)",
            p.layout_sha256
        );
        let asset = AssetRef { url: p.url.clone(), sha256: p.sha256.clone(), bytes: p.bytes, storey: None };
        let bytes = eo_assets::glb::read_verified(&asset.path(root), &asset)?;
        let (model, light) = eo_assets::glb::cook_glb_with_colors(&bytes)?;
        ensure!(light.len() == model.positions.len(), "station: {} lights for {} vertices", light.len(), model.positions.len());
        let tr = transmission(&bytes)?;
        let resolved: Vec<u32> = model
            .materials
            .iter()
            .map(|m| materials.named(&format!("subway-station/{}", m.name), station_material(m, tr.get(&m.name).copied().unwrap_or(0.0))))
            .collect();
        let tex_path = root.join(DIR).join(TEXTURES_FILE);
        let textures = if textures_on() && tex_path.exists() {
            let f: TexFile = serde_json::from_slice(&std::fs::read(&tex_path)?).with_context(|| format!("parsing {}", tex_path.display()))?;
            let mut specs = Vec::new();
            for (name, t) in f.materials {
                let i = model.materials.iter().position(|m| m.name == name).with_context(|| format!("{}: material '{name}' is not in the station's GLB", tex_path.display()))?;
                ensure!(t.repeat_m > 0.0 && t.albedo.iter().all(|c| (0.0..=1.0).contains(c)), "{}: '{name}' has a bad repeat or albedo", tex_path.display());
                specs.push((resolved[i], t));
            }
            Some(Textures { axis, specs })
        } else {
            None
        };
        Ok(Self { model, light, materials: resolved, datum_y, textures })
    }

    /// Its textured materials (None without the recipe file or with `--no-station-textures`).
    pub fn take_textures(&mut self) -> Option<Textures> {
        self.textures.take()
    }

    /// The camera's zone: the art's plan bounds, under the street datum.
    pub fn zone(&self) -> eo_render::sky::StationZone {
        eo_render::sky::StationZone { min: [self.model.min[0], self.model.min[2]], max: [self.model.max[0], self.model.max[2]], datum_y: self.datum_y as f32, exposure: STATION_EXPOSURE }
    }

    pub fn triangles(&self) -> u64 {
        self.model.triangles()
    }

    /// Append the station to `scene`: its vertices once, and each material's triangles
    /// as one object per [`CELL_M`] plan cell. Returns the objects' range in the table.
    pub fn append(&self, scene: &mut Scene, materials: &MaterialTable) -> (usize, usize) {
        self.append_to(&mut scene.vertices, &mut scene.indices, &mut scene.objects, materials)
    }

    fn append_to(&self, vertices: &mut Vec<Vertex>, indices: &mut Vec<u32>, objects: &mut Vec<GpuObject>, materials: &MaterialTable) -> (usize, usize) {
        let base = vertices.len();
        for ((&pos, &n), &e) in self.model.positions.iter().zip(&self.model.normals).zip(&self.light) {
            vertices.push(Vertex { pos, color: pack_light(e), normal: mark_baked(n) });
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
        assert!(vertices.iter().all(|v: &Vertex| v.normal >> 24 == BAKED_W));
        eprintln!("{} objects, marble median light {median}", b - a);
    }
}
