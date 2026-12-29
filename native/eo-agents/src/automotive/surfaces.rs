//! (`--car-surfaces`) The vehicles' surface library: seamless pictures of leather,
//! cloth, plastics and the like, `external/vehicle-surfaces/<name>.png`, and their
//! index `eo-agents/data/vehicle-surfaces.json`, whose order is the texture layer.
//! A finish names its surface in its `params` (car-finishes.json `"surface"`); the
//! layer rides in its material row (`surface_code`), so a bound car follows the index.

use anyhow::{Result, ensure};
use std::sync::OnceLock;

/// The names a finish may give. One the index does not list draws flat.
pub const NAMES: [&str; 18] = [
    "leather-fine", "leather-nappa", "leather-perforated", "fabric-woven", "fabric-sport", "suede", "headliner-knit",
    "carpet-loop", "plastic-soft-grain", "plastic-hard-grain", "plastic-trim-coarse", "rubber-ribbed", "carbon-twill",
    "wood-open-pore", "aluminium-brushed", "paint-orange-peel", "vinyl-floor-speckle", "panel-perforated",
];

/// The most layers the texture holds.
pub const MAX_LAYERS: usize = 18;

/// The index, under `native/`.
pub const INDEX: &str = "eo-agents/data/vehicle-surfaces.json";

#[derive(Clone, Debug, PartialEq, serde::Deserialize)]
pub struct Layer {
    pub name: String,
    pub file: String,
    #[serde(default)]
    pub sha256: String,
    /// The picture's side on the part, mm.
    pub tile_mm: f64,
    /// How much of the colour the height channel takes where it is 0.
    #[serde(default = "groove")]
    pub tone: f64,
    /// The height channel's mean, for a tile whose height is its colour (flecks,
    /// holes): the finish's colour is then kept on average, near and far. 1: a groove.
    #[serde(default = "one")]
    pub mean_b: f64,
    /// How much the scan's slopes are raised in the game's light (1: as scanned). A grain
    /// a pixel or two across is averaged flat by its mips unless it stands higher.
    #[serde(default = "one")]
    pub relief: f64,
    /// The strength of a second, six times coarser reading of the tile: hide's creases. 0: none.
    #[serde(default)]
    pub crease: f64,
    /// The least light the material reflects (linear): what its blackest real stock does.
    /// A model's file may say far less and then draws as a hole.
    #[serde(default = "darkest")]
    pub darkest: f64,
    /// The roughness the material's dark stock is held under, 0: none. Black hide is
    /// finished to a sheen; it is what shows a wheel's rim as round.
    #[serde(default)]
    pub dark_rough: f64,
}

/// How much a groove's floor is darkened (an estimate).
fn groove() -> f64 {
    0.3
}

fn darkest() -> f64 {
    0.022
}

fn one() -> f64 {
    1.0
}

#[derive(serde::Deserialize)]
struct Index {
    schema: String,
    layers: Vec<Layer>,
}

pub fn parse(text: &str) -> Result<Vec<Layer>> {
    let index: Index = serde_json::from_str(text)?;
    ensure!(index.schema == "vehicle-surfaces-1", "schema {:?}", index.schema);
    ensure!(index.layers.len() <= MAX_LAYERS, "{} layers, at most {MAX_LAYERS}", index.layers.len());
    ensure!(index.layers.iter().all(|l| l.tile_mm.is_finite() && l.tile_mm > 0.0), "a tile_mm is not above 0");
    Ok(index.layers)
}

/// The index as this run first read it: empty when there is none or it fails its checks.
pub fn layers() -> &'static [Layer] {
    static LAYERS: OnceLock<Vec<Layer>> = OnceLock::new();
    LAYERS.get_or_init(|| {
        let Ok(text) = std::fs::read_to_string(eo_data::native_dir().join(INDEX)) else {
            return vec![];
        };
        parse(&text).unwrap_or_else(|e| {
            eprintln!("car surfaces: {INDEX}: {e:#}; the finishes draw flat");
            vec![]
        })
    })
}

/// A surface's layer from 1; 0 for none, or a name the index does not list.
pub fn layer_of(name: &str) -> usize {
    layers().iter().position(|l| l.name == name).map_or(0, |i| i + 1)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn car_surface_index_is_checked_and_the_finishes_name_it() {
        let text = r#"{"schema": "vehicle-surfaces-1", "layers": [{"name": "suede", "file": "suede.png", "sha256": "", "tile_mm": 40, "source": "test", "licence": "test", "note": ""}]}"#;
        assert_eq!(parse(text).unwrap()[0].tile_mm, 40.0);
        assert!(parse(&text.replace("surfaces-1", "surfaces-2")).is_err());
        assert!(parse(&text.replace("40", "0")).is_err());
        let finishes = crate::automotive::catalog().filter(|i| !i.surface.is_empty()).map(|i| i.name).collect::<Vec<_>>();
        for name in ["leather", "seat-charcoal", "suede", "headliner", "carpet", "dash", "rubber-seal", "carbon-twill", "walnut", "brushed-aluminium"] {
            assert!(finishes.contains(&name), "{name} names no surface");
        }
        assert!(crate::automotive::instances().iter().take(crate::automotive::PAINT_COUNT).all(|p| p.surface.is_empty()), "paints keep their own");
    }
}

#[cfg(test)]
mod fleet_tests {
    use crate::library::{CookOptions, Library, PeopleSource};

    /// As play binds them: every body's finest level has triangles whose material carries a surface.
    #[test]
    fn car_surface_reaches_every_bodys_cabin() {
        let root = eo_data::DataPaths::discover().unwrap().repo_root;
        let opts = CookOptions { fleet_v4: true, studio_cars: true, fleet_v5: true, car_materials: true, vehicle_materials: Some(Default::default()), ..Default::default() };
        let lib = Library::load_opts(&root, None, &PeopleSource::Off, opts).unwrap();
        let mut without = vec![];
        for (id, &model) in &lib.meta.vehicle_models {
            let mesh = &lib.meshes[lib.models[model as usize].meshes[0] as usize];
            let (mut with, mut all) = (0, 0);
            for i in mesh.first_index..mesh.first_index + mesh.index_count {
                let v = &lib.vertices[mesh.base_vertex as usize + lib.indices[i as usize] as usize];
                let m = &lib.materials[(v.tag & 0xffff) as usize];
                all += 1;
                with += u32::from(m.params[3] < 0.0 && (m.rough_flatten.abs() as u32) >> 17 != 0);
            }
            println!("car surfaces: {id}: {:.1} % of its corners", 100.0 * with as f32 / all as f32);
            if with == 0 {
                without.push(id.clone());
            }
        }
        assert!(without.is_empty(), "no surface on {without:?}");
    }
}

#[cfg(test)]
mod bus_tests {
    /// Every part of the city bus binds a role and a finish by its name, and every part that
    /// has a grain (inside the cabin, its trim, seals, rails and steps) draws a surface.
    #[test]
    fn car_surface_reaches_every_bus_part() {
        let root = eo_data::DataPaths::discover().unwrap().repo_root;
        for level in 0..3 {
            let bytes = std::fs::read(root.join(format!("public/assets/vehicles/city-bus/cityBus-lod{level}.glb"))).unwrap();
            let length = u32::from_le_bytes(bytes[12..16].try_into().unwrap()) as usize;
            let doc: serde_json::Value = serde_json::from_slice(&bytes[20..20 + length]).unwrap();
            for m in doc["materials"].as_array().unwrap() {
                let name = m["name"].as_str().unwrap();
                let mut row = crate::AgentMaterial::default();
                let bound = crate::automotive::Bindings::default().bind_named(name, &mut row, None);
                assert!(bound.is_some(), "lod{level} {name}: no role");
                let role = name.split(['|', '@']).next().unwrap().trim();
                let grained = matches!(
                    role,
                    "VehicleFloor" | "VehicleHeadliner" | "VehicleSeatInsert" | "VehicleSeatFabric" | "VehicleInterior"
                        | "VehicleInteriorTrim" | "VehicleLeather" | "VehicleRubberSeal" | "VehicleTrimBlack" | "VehicleTrimSatin"
                ) || name.contains("@bus-");
                let layer = (row.rough_flatten.abs() as u32) >> 17;
                assert!(!grained || layer != 0, "lod{level} {name}: no surface");
                if let Some((_, finish)) = name.split_once("@bus-") {
                    let p = crate::automotive::find(&format!("bus-{finish}")).unwrap_or_else(|| panic!("{name}: no finish"));
                    assert_eq!(layer as usize, super::layer_of(p.surface), "{name}: not its finish");
                }
            }
        }
    }
}

#[cfg(test)]
mod census {
    use crate::library::{CookOptions, Library, PeopleSource, local_coupe::LocalCoupe};

    /// Every bound part of every car the play look loads: `EO_CENSUS=file` writes them.
    #[test]
    fn car_materials_census() {
        let root = eo_data::DataPaths::discover().unwrap().repo_root;
        let opts = CookOptions { fleet_v4: true, studio_cars: true, fleet_v5: true, sf_city_bus: true, sf_patrol_sedan: true, car_materials: true, car_panels: true, high_stop: true, vehicle_materials: Some(Default::default()), ..Default::default() };
        let mut lib = Library::load_opts(&root, None, &PeopleSource::Off, opts).unwrap();
        match LocalCoupe::for_play(false).map(|c| c.with_textures(true).with_optics(true)).and_then(|c| c.install(&mut lib, opts)) {
            Ok(()) => {}
            Err(e) => println!("no private coupe: {e:#}"),
        }
        let cat = crate::automotive::records::current();
        let mut out = String::new();
        for m in &lib.meta.missing {
            out += &format!("missing\t{m}\n");
        }
        for (id, &model) in &lib.meta.vehicle_models {
            let mesh = &lib.meshes[lib.models[model as usize].meshes[0] as usize];
            let mut area = std::collections::BTreeMap::<u32, f64>::new();
            for (first, count) in [(mesh.first_index, mesh.index_count), (mesh.glass_first, mesh.glass_count)] {
                for t in lib.indices[first as usize..(first + count) as usize].chunks_exact(3) {
                    let v = |i: u32| lib.vertices[mesh.base_vertex as usize + i as usize];
                    let p = |i: u32| glam::Vec3::from(v(i).pos);
                    *area.entry(v(t[0]).tag & 0xffff).or_default() += 0.5 * f64::from((p(t[1]) - p(t[0])).cross(p(t[2]) - p(t[0])).length());
                }
            }
            for (row, a) in area {
                let m = &lib.materials[row as usize];
                let bound = lib.bound.iter().find(|b| b.row == row);
                let finish = bound.map_or("-", |b| cat.catalog[b.binding.finish as usize].name);
                let slot = crate::automotive::slot_of(m).map_or("-", |s| crate::automotive::SLOTS[s].0);
                let layer = if m.params[3] < 0.0 { (m.rough_flatten.abs() as u32) >> 17 } else { 0 };
                let surface = if layer > 0 { super::layers()[layer as usize - 1].name.as_str() } else { "-" };
                out += &format!("{id}\t{slot}\t{finish}\t{surface}\t{:.3},{:.3},{:.3},{:.2}\t{:.2}\t{:.2}\t{}\t{}\t{a:.3}\t{row}\n", m.base[0], m.base[1], m.base[2], m.base[3], m.params[0], m.params[1], m.layer, m.flags);
            }
        }
        if let Ok(file) = std::env::var("EO_CENSUS") {
            std::fs::write(file, &out).unwrap();
        }
        // Every road body's cabin: seats, carpet and a headliner of their own, each grained.
        let mut bare = vec![];
        for id in lib.meta.vehicle_models.keys().filter(|id| *id != "cityBus") {
            let has = |part: &[&str]| out.lines().any(|l| {
                let f: Vec<_> = l.split('\t').collect();
                f[0] == id && part.iter().any(|p| f[1].starts_with(p)) && f[3] != "-"
            });
            for (what, slots) in [("seat", &["VehicleSeat", "VehicleLeather"][..]), ("floor", &["VehicleFloor"]), ("headliner", &["VehicleHeadliner", "VehicleSuede"])] {
                // The private coupe is open over its seats and keeps its own file's cabin.
                if !has(slots) && !(id == "localCoupe" && what == "headliner") {
                    bare.push(format!("{id} {what}"));
                }
            }
        }
        assert!(bare.is_empty(), "no grained {bare:?}");
        // Every grained kind of part has its picture (painted cargo lining has none).
        let flat: Vec<_> = out.lines().filter(|l| {
            let f: Vec<_> = l.split('\t').collect();
            f.len() > 3 && f[3] == "-" && !["ceramic", "white-enamel"].contains(&f[2])
                && ["VehicleInterior", "VehicleSeat", "VehicleLeather", "VehicleFloor", "VehicleHeadliner", "VehicleSuede", "VehicleBelt", "VehicleWood"].iter().any(|p| f[1].starts_with(p))
        }).collect();
        assert!(flat.is_empty(), "no surface on {flat:?}");
        // Every material of every body's file has a role; the ones listed keep their own look on purpose
        // (voids, plates, the taxi sign and compactHatchSport's authored lamp optics).
        let mut js = crate::catalog::AgentsJs::load_fleet(true).unwrap();
        js.apply_studio_cars().unwrap();
        js.apply_fleet_v5().unwrap();
        js.apply_city_bus().unwrap();
        js.apply_sf_patrol_sedan().unwrap();
        let mut unknown = std::collections::BTreeSet::new();
        for (id, body) in &js.vehicles {
            let Some(Ok(doc)) = body.lods.first().and_then(|l| std::fs::read(l.asset().path(&root)).ok()).map(|b| gltf::Gltf::from_slice(&b)) else {
                continue;
            };
            for name in doc.materials().filter_map(|m| m.name()) {
                let slot = crate::automotive::blender_slot(name).0;
                if !["VehicleVoid", "VehiclePlate", "VehicleSign", "VehicleGarnet", "VehicleMetroLens", "VehiclePrism", "VehicleRuby"].contains(&slot) && !crate::automotive::SLOTS.iter().any(|s| s.0 == slot) {
                    unknown.insert(format!("{id}: {name}"));
                }
            }
        }
        assert!(unknown.is_empty(), "no role for {unknown:?}");
    }
}
