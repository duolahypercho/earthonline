//! What the JS game says about its traffic bodies and its crowd: the exported
//! `data/agents-js.json` (see the earlier browser version's exporter).

use anyhow::{Context, Result, anyhow};
use eo_assets::AssetRef;
use serde::Deserialize;
use std::collections::BTreeMap;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};

pub const AGENTS_JS: &str = include_str!("../data/agents-js.json");

/// (`--fleet-v4`) The fleet-v4 bodies (public/assets/vehicles/fleet-v4): each
/// replaces its fleet-v3 namesake's three files and nothing else. Written by
/// scripts/assets/enhance-vehicles/build_fleet_v4.py with the provenance
/// beside the files.
pub const FLEET_V4: &str = include_str!("../data/fleet-v4.json");
pub const STUDIO_CARS: &str = include_str!("../data/studio-cars.json");
/// (`--fleet-v5`) The next road cars, each with its own files, length and wheels, over the studio
/// cars (public/assets/vehicles/fleet-v5). scripts/assets/pin-fleet-v5.py writes sizes and digests.
/// Read at run time, so a better model needs no build.
pub fn fleet_v5() -> Result<&'static str> {
    eo_data::tables::text("eo-agents/data/fleet-v5.json")
}

/// The pinned SHA-256 of a `--fleet-v5` file, by its URL (None for any other file).
pub fn fleet_v5_sha256(url: &str) -> Option<String> {
    let overlay: Overlay = serde_json::from_str(fleet_v5().ok()?).ok()?;
    overlay.vehicles.into_values().flat_map(|b| b.lods).find(|l| l.url == url).map(|l| l.sha256)
}

/// (`--sf-city-bus`) The city bus built from photographs (public/assets/vehicles/city-bus) in
/// place of the fleet's, with its own length and wheels. Its files' digests are written by
/// scripts/assets/pin-city-bus.py; until then each is `NOT_PINNED` and the switch refuses.
pub const CITY_BUS: &str = include_str!("../data/city-bus.json");
const NOT_PINNED: &str = "not-pinned";

/// Whether the new bus's files are pinned; why not, in words for the player.
pub fn city_bus_ready() -> Result<()> {
    let overlay: Overlay = serde_json::from_str(CITY_BUS).context("eo-agents/data/city-bus.json")?;
    let pinned = overlay.vehicles.values().flat_map(|b| &b.lods).all(|l| l.sha256 != NOT_PINNED);
    anyhow::ensure!(pinned, "--sf-city-bus: the new bus's model files are not in this build yet (once they are, scripts/assets/pin-city-bus.py pins them)");
    Ok(())
}

/// (`--sf-patrol-sedan`) The new patrol sedan (public/assets/vehicles/patrol-sedan) in place of
/// the fleet's: its three files and its door handles' centres, the length and wheels unchanged.
/// Written by scripts/assets/pin-patrol-sedan.py.
pub const PATROL_SEDAN: &str = include_str!("../data/patrol-sedan.json");

/// Whether the library last loaded draws the new patrol sedan (`own_handles`).
pub(crate) static PATROL_SEDAN_LOADED: AtomicBool = AtomicBool::new(false);

/// A replaced body's own door handle centres in body space [FL, FR, RL, RR], in place of
/// car-age.json's (`car/wear/handles`), while the library last loaded draws that replacement.
pub fn own_handles(id: &str) -> Option<[f32; 12]> {
    #[derive(Deserialize)]
    struct Handles {
        handles_m: [f32; 12],
    }
    (id == "patrolSedan" && PATROL_SEDAN_LOADED.load(Ordering::Relaxed))
        .then(|| serde_json::from_str::<Handles>(PATROL_SEDAN).expect("eo-agents/data/patrol-sedan.json").handles_m)
}

#[derive(Deserialize)]
struct Overlay {
    vehicles: BTreeMap<String, OverlayBody>,
}

#[derive(Deserialize)]
struct OverlayBody {
    lods: Vec<Lod>,
    /// Its own sizes, where they are not the replaced body's.
    length_m: Option<f64>,
    wheel_radius_m: Option<f64>,
}

#[derive(Clone, Debug, Deserialize)]
pub struct Lod {
    pub url: String,
    pub sha256: String,
    pub bytes: u64,
}

impl Lod {
    pub fn asset(&self) -> AssetRef {
        AssetRef { url: self.url.clone(), sha256: self.sha256.clone(), bytes: self.bytes, storey: None }
    }
}

#[derive(Clone, Debug, Deserialize)]
pub struct Body {
    pub length_m: f64,
    pub wheel_radius_m: f64,
    pub type_ids: Vec<String>,
    pub lods: Vec<Lod>,
}

#[derive(Clone, Debug, Deserialize)]
pub struct Paint {
    pub hex: String,
    pub weight: f64,
    pub name: String,
}

#[derive(Clone, Debug, Deserialize)]
pub struct Spec {
    pub paint_set: String,
    pub length_m: Option<f64>,
    pub wheel_radius_m: Option<f64>,
}

#[derive(Clone, Copy, Debug, Deserialize)]
pub struct HeroOverlay {
    pub near_radius: f64,
    pub near_max: u32,
    pub radius: f64,
    pub max: u32,
    pub far_radius: f64,
    pub far_max: u32,
}

#[derive(Clone, Debug, Deserialize)]
pub struct LampChannel {
    pub hex: String,
    pub day: f64,
    pub night: f64,
}

#[derive(Clone, Copy, Debug, Deserialize)]
pub struct Bands {
    pub skinned: f64,
    pub instanced: f64,
    pub far: f64,
}

#[derive(Clone, Copy, Debug, Deserialize)]
pub struct Budget {
    pub skinned: u32,
    pub instanced: u32,
    pub far: u32,
}

#[derive(Clone, Debug, Deserialize)]
pub struct Crowd {
    pub band_distances: Bands,
    pub budget: Budget,
}

#[derive(Clone, Debug, Deserialize)]
pub struct AgentsJs {
    pub vehicles: BTreeMap<String, Body>,
    pub traffic_kind_map: BTreeMap<String, Vec<String>>,
    pub paint_sets: BTreeMap<String, Vec<Paint>>,
    pub rim_finishes: Vec<Paint>,
    pub specs: BTreeMap<String, Spec>,
    pub hero_overlay: HeroOverlay,
    pub hero_lamp: BTreeMap<String, LampChannel>,
    pub hero_lamp_day_running_floor: f64,
    pub crowd: Crowd,
    pub sources: BTreeMap<String, String>,
}

impl AgentsJs {
    pub fn load() -> Result<Self> {
        serde_json::from_str(AGENTS_JS).context("eo-agents/data/agents-js.json")
    }

    /// `load`, and with `fleet_v4` (`--fleet-v4`) the fleet-v4 bodies' files
    /// in place of fleet-v3's (`apply_fleet_v4`); without it, `load` exactly.
    pub fn load_fleet(fleet_v4: bool) -> Result<Self> {
        let mut js = Self::load()?;
        if fleet_v4 {
            js.apply_fleet_v4()?;
        }
        Ok(js)
    }

    /// Each body fleet-v4 holds draws from its fleet-v4 files: only the
    /// level-of-detail files change (their digests too); the catalogue
    /// slot, footprint, paint and every other body are as loaded.
    pub fn apply_fleet_v4(&mut self) -> Result<()> {
        self.apply_overlay("fleet-v4", FLEET_V4)
    }

    pub fn apply_studio_cars(&mut self) -> Result<()> {
        self.apply_overlay("studio-cars", STUDIO_CARS)
    }

    /// (`--fleet-v5`) Each body it holds draws from its fleet-v5 files, in its own size.
    pub fn apply_fleet_v5(&mut self) -> Result<()> {
        self.apply_overlay("fleet-v5", fleet_v5()?)
    }

    /// (`--sf-city-bus`) The new bus's files and sizes; an error while its files are not pinned.
    pub fn apply_city_bus(&mut self) -> Result<()> {
        city_bus_ready()?;
        self.apply_overlay("city-bus", CITY_BUS)
    }

    pub fn apply_sf_patrol_sedan(&mut self) -> Result<()> {
        self.apply_overlay("patrol-sedan", PATROL_SEDAN)
    }

    fn apply_overlay(&mut self, name: &str, data: &str) -> Result<()> {
        let overlay: Overlay = serde_json::from_str(data).with_context(|| format!("eo-agents/data/{name}.json"))?;
        for (id, b) in overlay.vehicles {
            let body = self.vehicles.get_mut(&id).ok_or_else(|| anyhow!("{name} body {id} is not in the catalogue"))?;
            anyhow::ensure!(b.lods.len() == body.lods.len(), "{name} body {id} has {} levels of detail, the catalogue {}", b.lods.len(), body.lods.len());
            body.lods = b.lods;
            body.length_m = b.length_m.unwrap_or(body.length_m);
            body.wheel_radius_m = b.wheel_radius_m.unwrap_or(body.wheel_radius_m);
        }
        Ok(())
    }


    /// The catalogue ids a simulation kind (0 sedan, 1 taxi, 2 truck, 3 bus) draws from.
    pub fn pool(&self, kind: u16) -> &[String] {
        let name = eo_sim::vehicle_catalogue::kind_name(kind);
        if let Some(pool) = eo_data::vehicle_profile::street_fleet().and_then(|f| f.traffic.get(name)) {
            return pool; // (`--newest-cars`)
        }
        self.traffic_kind_map.get(name).or_else(|| self.traffic_kind_map.get("sedan")).map(|v| v.as_slice()).unwrap_or(&[])
    }

    /// The body a resident's car asks for by name; None where `--newest-cars` keeps it off the
    /// streets (the traffic's own pick then stands in).
    pub fn hinted(name: Option<&'static str>) -> Option<&'static str> {
        name.filter(|n| eo_data::vehicle_profile::street_fleet().is_none_or(|f| f.has(n)))
    }

    /// `spawnCar` (src/citygen/traffic.js): `pool[floor(keyedRandom(`${seedInt}:${entityId}`, `vehicle-catalogue:${kind}`) * pool.length)]`.
    pub fn pick_body(&self, seed_int: u32, entity: u32, kind: u16) -> Option<&str> {
        eo_sim::vehicle_catalogue::pick(seed_int, entity, kind, self.pool(kind))
    }

    /// The car's paint: `pickWeighted(PAINT_SETS[spec.paintSet], draw)` with a
    /// keyed draw on the entity (the JS presentation pass draws from its own
    /// seeded stream; this keeps the paint stable per car without it).
    pub fn pick_paint(&self, seed_int: u32, entity: u32, body: &str) -> &Paint {
        let set = self.specs.get(body).map(|s| s.paint_set.as_str()).unwrap_or("civilian");
        let list = self.paint_sets.get(set).or_else(|| self.paint_sets.get("civilian")).expect("civilian paint set");
        let draw = eo_sim::rng::keyed_random(&format!("{seed_int}:{entity}"), "vehicle-paint");
        // (`--car-paint-master`, CM4) the civilian colours by their sourced on-street shares
        if crate::car_paint::colour_shares() && (set == "civilian" || !self.paint_sets.contains_key(set)) {
            let weights = crate::car_paint::share_weights(list).unwrap_or_else(|e| panic!("car paint shares: {e:#}"));
            return pick_by(list, &weights, draw);
        }
        pick_weighted(list, draw)
    }

    pub fn pick_rim(&self, seed_int: u32, entity: u32) -> &Paint {
        let draw = eo_sim::rng::keyed_random(&format!("{seed_int}:{entity}"), "vehicle-rim");
        pick_weighted(&self.rim_finishes, draw)
    }
}

/// `pickWeighted` (vehicle-catalogue.js).
pub fn pick_weighted(list: &[Paint], draw: f64) -> &Paint {
    let total: f64 = list.iter().map(|p| p.weight.max(0.0)).sum();
    if total <= 0.0 {
        return &list[0];
    }
    let mut t = draw.clamp(0.0, 0.999999) * total;
    for p in list {
        t -= p.weight.max(0.0);
        if t <= 0.0 {
            return p;
        }
    }
    list.last().unwrap()
}

/// `pick_weighted` with `weights` (one per colour) in place of the list's own.
pub fn pick_by<'a>(list: &'a [Paint], weights: &[f64], draw: f64) -> &'a Paint {
    let total: f64 = weights.iter().map(|w| w.max(0.0)).sum();
    if total <= 0.0 {
        return &list[0];
    }
    let mut t = draw.clamp(0.0, 0.999999) * total;
    for (p, w) in list.iter().zip(weights) {
        t -= w.max(0.0);
        if t <= 0.0 {
            return p;
        }
    }
    list.last().unwrap()
}

pub fn read_verified(repo_root: &Path, asset: &AssetRef) -> Result<Vec<u8>> {
    let p = asset.path(repo_root);
    if !p.exists() {
        return Err(anyhow!("{} is not in this checkout ({}); not downloaded", asset.url, p.display()));
    }
    eo_assets::glb::read_verified(&p, asset)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bus_livery;

    /// `--newest-cars`: each car the profiles put on the streets is in the catalogue.
    #[test]
    fn newest_cars_are_all_in_the_catalogue() {
        let (js, fleet) = (AgentsJs::load().unwrap(), eo_data::vehicle_profile::StreetFleet::of(&eo_data::vehicle_profile::all()));
        for body in fleet.traffic.values().flatten().chain(fleet.kerb.keys()) {
            assert!(js.vehicles.contains_key(body) && js.specs.contains_key(body), "{body}");
        }
    }

    /// `--sf-city-bus` refuses in plain words while its files are not pinned; the overlay names
    /// the body the paint schemes fit, in its own size.
    #[test]
    fn bus_livery_body_is_the_overlays_and_waits_for_its_pins() {
        let mut js = AgentsJs::load().unwrap();
        assert!(!bus_livery::fits(&js.vehicles["cityBus"].lods), "the fleet's bus");
        let old = js.vehicles["cityBus"].length_m;
        let got = js.apply_city_bus();
        let data: serde_json::Value = serde_json::from_str(CITY_BUS).unwrap();
        let waiting = data["vehicles"]["cityBus"]["lods"].as_array().unwrap().iter().any(|l| l["sha256"] == NOT_PINNED);
        if waiting {
            let e = format!("{:#}", got.unwrap_err());
            assert!(e.starts_with("--sf-city-bus: ") && e.contains("pin-city-bus.py"), "{e}");
            assert_eq!(js.vehicles["cityBus"].length_m, old, "nothing half done");
            js.apply_overlay("city-bus", CITY_BUS).unwrap();
        } else {
            got.unwrap();
        }
        let bus = &js.vehicles["cityBus"];
        assert!(bus_livery::fits(&bus.lods) && bus.lods.len() == 3);
        assert!((12.24..13.1).contains(&bus.length_m) && (bus.wheel_radius_m - 0.499).abs() < 0.013);
    }

    /// `--fleet-v5` changes the bodies it names and no other, each to three files of its own folder.
    #[test]
    fn fleet_v5_replaces_only_the_bodies_it_names() {
        let before = AgentsJs::load().unwrap();
        let mut js = before.clone();
        js.apply_fleet_v5().unwrap();
        let named: serde_json::Value = serde_json::from_str(fleet_v5().unwrap()).unwrap();
        let named = named["vehicles"].as_object().unwrap();
        assert!(named.contains_key("sedanSport"));
        for (id, body) in &js.vehicles {
            let old = &before.vehicles[id];
            let own = body.lods.iter().all(|l| l.url.starts_with("/assets/vehicles/fleet-v5/"));
            assert_eq!(own, named.contains_key(id), "{id}");
            if own {
                assert!((body.length_m / old.length_m - 1.0).abs() < 0.05, "{id}: near the length traffic keeps clear");
                assert!((body.wheel_radius_m / old.wheel_radius_m - 1.0).abs() < 0.08, "{id}");
            } else {
                assert_eq!(body.length_m, old.length_m, "{id}");
            }
        }
    }
}
