//! The place layer (spec 4.5, "shapes common, detail local"): per 25 m cell a
//! region record of fog, salt, wind, water, traffic and canyon effects on every
//! plant, baked in the tile cook; its 8-byte layout is
//! `veg_instance::RegionCell`. R1 builds the grid.
//!
//! So far: which plants belong where (`data/regional-plants-v1.json`), and the
//! map's own trees turned into plants and sizes. A mapped species, genus or size
//! wins; the region's list fills the rest. Pure: the same OSM id and tags give
//! the same plant.

use crate::veg_traits::{self, Cycle, Leaves, PlantType, RawPlant};
use crate::veg_wind::sway_hz;
use anyhow::{Context, Result, ensure};
use eo_data::osm_buildings::Tags;
use serde::Deserialize;
use std::collections::BTreeMap;
use std::sync::OnceLock;

pub const JSON: &str = include_str!("../data/regional-plants-v1.json");

/// The most trees one survey plants (the regional footways' point budget).
const MAX_PLANTED: usize = 16384;

/// Plant index and weight.
pub type Weighted = Vec<(usize, f32)>;

#[derive(Debug)]
pub struct PlantList {
    pub trees: Weighted,
    pub shrubs: Weighted,
    pub herbs: Weighted,
}

#[derive(Debug, Deserialize)]
pub struct City {
    pub name: String,
    pub lat: f64,
    pub lon: f64,
    /// Its Koeppen-Geiger class.
    pub koppen: String,
    pub region: String,
    /// Set for a city with its own planting list: the list then holds within a
    /// square root of this area of the centre, and nowhere else.
    pub area_km2: Option<f64>,
}

#[derive(Deserialize)]
struct File {
    meta: Meta,
    plants: Vec<RawPlant>,
    regions: BTreeMap<String, RawList>,
    cities: Vec<City>,
}
#[derive(Deserialize)]
struct Meta {
    leaf_t_over_r: [f32; 3],
}
#[derive(Deserialize)]
struct RawList {
    trees: Vec<(String, f32)>,
    shrubs: Vec<(String, f32)>,
    herbs: Vec<(String, f32)>,
}

pub struct Catalog {
    pub plants: Vec<PlantType>,
    pub regions: BTreeMap<String, PlantList>,
    pub cities: Vec<City>,
}

/// A mapped `natural=tree`: position in the caller's local x/z metres.
#[derive(Clone, Debug)]
pub struct MapTree {
    pub key: u64,
    pub pos: [f64; 2],
    pub tags: Tags,
}

/// A mapped `natural=tree_row`.
#[derive(Clone, Debug)]
pub struct MapTreeRow {
    pub key: u64,
    pub line: Vec<[f64; 2]>,
    pub tags: Tags,
}

#[derive(Clone, Debug, Default)]
pub struct TreeSurvey {
    pub trees: Vec<MapTree>,
    pub rows: Vec<MapTreeRow>,
}

/// What decided a tree's plant.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Chosen {
    Species,
    Genus,
    Regional,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Pick {
    /// Into `Catalog::plants`.
    pub plant: usize,
    pub height_m: f32,
    pub crown_m: f32,
    /// Only when the map gives the trunk's circumference.
    pub dbh_cm: Option<f32>,
    pub sway_hz: Option<f32>,
    pub from: Chosen,
    /// For the drawing's variant and turn.
    pub seed: u64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Planted {
    /// The OSM node or way, and the tree's place along a way.
    pub key: u64,
    pub ordinal: u32,
    pub pos: [f64; 2],
    pub pick: Pick,
}

/// splitmix64 (Steele et al. 2014).
fn mix(x: u64) -> u64 {
    let mut z = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

/// 0..1 from a seed and a use.
fn unit(seed: u64, salt: u64) -> f32 {
    (mix(seed ^ mix(salt)) >> 40) as f32 / (1u64 << 24) as f32
}

/// A plant name without hybrid marks, cultivar quotes or case.
fn name(s: &str) -> String {
    s.to_lowercase()
        .replace(['\'', '"'], "")
        .split_whitespace()
        .filter(|w| !matches!(*w, "x" | "×"))
        .map(|w| w.trim_start_matches('×'))
        .collect::<Vec<_>>()
        .join(" ")
}

/// An OSM length: metres by default, or feet. Bounded by the tallest known tree (116 m).
fn metres(s: &str) -> Option<f32> {
    let s = s.trim();
    let (n, k) = if let Some(n) = s.strip_suffix("ft").or_else(|| s.strip_suffix('\'')) {
        (n, 0.3048)
    } else {
        (s.strip_suffix('m').unwrap_or(s), 1.0)
    };
    let v = n.trim().parse::<f32>().ok()? * k;
    (v > 0.0 && v <= 116.0).then_some(v)
}

/// Great-circle distance, km (mean Earth radius 6371 km).
fn km(a: [f64; 2], b: [f64; 2]) -> f64 {
    let [p, q] = [a[0].to_radians(), b[0].to_radians()];
    let h = ((q - p) * 0.5).sin().powi(2) + p.cos() * q.cos() * ((b[1] - a[1]).to_radians() * 0.5).sin().powi(2);
    2.0 * 6371.0 * h.sqrt().min(1.0).asin()
}

fn draw(list: &[(usize, f32)], u: f32) -> Option<usize> {
    let mut left = u * list.iter().map(|e| e.1).sum::<f32>();
    for &(plant, weight) in list {
        left -= weight;
        if left < 0.0 {
            return Some(plant);
        }
    }
    list.last().map(|e| e.0)
}

impl Catalog {
    pub fn parse(json: &str) -> Result<Catalog> {
        let file: File = serde_json::from_str(json).context("regional plants")?;
        let plants = veg_traits::resolve(&file.plants, file.meta.leaf_t_over_r)?;
        let ids: BTreeMap<String, usize> = plants.iter().enumerate().map(|(i, p)| (p.id.clone(), i)).collect();
        ensure!(ids.len() == plants.len(), "a plant id twice");
        let list = |v: &[(String, f32)]| -> Result<Weighted> {
            v.iter()
                .map(|(id, w)| Ok((*ids.get(id.as_str()).with_context(|| format!("unknown plant {id}"))?, *w)))
                .collect()
        };
        let mut regions = BTreeMap::new();
        for (id, r) in &file.regions {
            let l = PlantList { trees: list(&r.trees)?, shrubs: list(&r.shrubs)?, herbs: list(&r.herbs)? };
            ensure!(l.trees.iter().all(|e| plants[e.0].form.is_tree()), "{id}: a tree list holds a shrub or herb");
            regions.insert(id.clone(), l);
        }
        ensure!(file.cities.iter().all(|c| regions.contains_key(&c.region)), "a city with no region list");
        Ok(Catalog { plants, regions, cities: file.cities })
    }

    /// The shipped file's catalog.
    pub fn get() -> &'static Catalog {
        static C: OnceLock<Catalog> = OnceLock::new();
        C.get_or_init(|| Catalog::parse(JSON).expect("regional-plants-v1.json"))
    }

    /// The city whose planting a place follows: its own city's list within that
    /// city, else the nearest climate anchor. None only for a non-finite place.
    pub fn place(&self, lat: f64, lon: f64) -> Option<&City> {
        if !lat.is_finite() || !lon.is_finite() {
            return None;
        }
        let near = |c: &&City| km([lat, lon], [c.lat, c.lon]);
        let nearest = |a: &&City, b: &&City| near(a).total_cmp(&near(b));
        self.cities
            .iter()
            .filter(|c| c.area_km2.is_some_and(|area| near(c) <= area.sqrt()))
            .min_by(nearest)
            .or_else(|| self.cities.iter().filter(|c| c.area_km2.is_none()).min_by(nearest))
    }

    /// The tree a mapped record stands for in a region. `seed` names the record.
    /// None: an unknown region, or one with no trees and no mapped name.
    pub fn assign(&self, seed: u64, tags: &Tags, region: &str) -> Option<Pick> {
        let list = self.regions.get(region)?;
        let tag = |k: &str| tags.get(k).map(String::as_str);
        let species = tag("species").or_else(|| tag("taxon")).map(name);
        let genus = tag("genus")
            .map(name)
            .or_else(|| species.as_deref()?.split(' ').next().map(str::to_owned));
        let trees = || self.plants.iter().enumerate().filter(|(_, p)| p.form.is_tree());
        let named = species.as_deref().and_then(|s| {
            trees().find(|(_, p)| {
                std::iter::once(&p.latin).chain(&p.aka).map(|n| name(n)).any(|n| {
                    s == n || s.strip_prefix(&n).is_some_and(|rest| rest.starts_with(' '))
                })
            })
        });
        let leaves = match tag("leaf_type") {
            Some("broadleaved") => Some(Leaves::Broadleaved),
            Some("needleleaved") => Some(Leaves::Needleleaved),
            _ => None,
        };
        let cycle = match tag("leaf_cycle") {
            Some("deciduous") => Some(Cycle::Deciduous),
            Some("evergreen") => Some(Cycle::Evergreen),
            _ => None,
        };
        let fits = |i: usize| {
            let p = &self.plants[i];
            leaves.is_none_or(|l| l == p.leaves) && cycle.is_none_or(|c| p.cycle.is_none_or(|own| own == c))
        };
        let fitting = |from: &[(usize, f32)]| -> Weighted { from.iter().copied().filter(|e| fits(e.0)).collect() };
        let u = unit(seed, 1);
        let (plant, from) = if let Some((i, _)) = named {
            (i, Chosen::Species)
        } else {
            let of_genus = |i: usize| {
                genus.as_deref().is_some_and(|g| name(&self.plants[i].latin).split(' ').next() == Some(g))
            };
            let mut kin: Weighted = list.trees.iter().copied().filter(|e| of_genus(e.0)).collect();
            if kin.is_empty() {
                kin = trees().filter(|(i, _)| of_genus(*i)).map(|(i, _)| (i, 1.0)).collect();
            }
            if !kin.is_empty() {
                let narrowed = fitting(&kin);
                (draw(if narrowed.is_empty() { &kin } else { &narrowed }, u)?, Chosen::Genus)
            } else {
                if list.trees.is_empty() {
                    return None;
                }
                let mut pool = fitting(&list.trees);
                if pool.is_empty() {
                    pool = fitting(&trees().map(|(i, _)| (i, 1.0)).collect::<Vec<_>>());
                }
                (draw(if pool.is_empty() { &list.trees } else { &pool }, u)?, Chosen::Regional)
            }
        };
        Some(self.sized(plant, from, seed, tags))
    }

    /// The mapped sizes, else a draw from the plant's mature range.
    fn sized(&self, plant: usize, from: Chosen, seed: u64, tags: &Tags) -> Pick {
        let p = &self.plants[plant];
        let [lo, hi] = p.height_m;
        let height_m = tags.get("height").and_then(|s| metres(s)).unwrap_or_else(|| lo + (hi - lo) * unit(seed, 2));
        let crown_m = tags
            .get("diameter_crown")
            .and_then(|s| metres(s))
            .unwrap_or_else(|| height_m * (p.crown_m[0] + p.crown_m[1]) / (lo + hi));
        // OSM `circumference`: of the trunk, metres.
        let dbh_cm = tags
            .get("circumference")
            .and_then(|s| metres(s))
            .map(|c| c * 100.0 / std::f32::consts::PI);
        let pine = p.latin.starts_with("Pinus ");
        let sway_hz = dbh_cm.and_then(|d| sway_hz(d, height_m, pine));
        Pick { plant, height_m, crown_m, dbh_cm, sway_hz, from, seed: mix(seed) }
    }

    /// Every mapped tree and row of a region, in the survey's order.
    pub fn plant_trees(&self, survey: &TreeSurvey, region: &str) -> Vec<Planted> {
        let mut out = Vec::new();
        for t in &survey.trees {
            if out.len() == MAX_PLANTED {
                return out;
            }
            if let Some(pick) = self.assign(mix(t.key), &t.tags, region) {
                out.push(Planted { key: t.key, ordinal: 0, pos: t.pos, pick });
            }
        }
        for row in &survey.rows {
            // (ways and nodes number apart, so salt the way's id)
            let seed = mix(!row.key);
            let Some(first) = self.assign(seed, &row.tags, region) else { continue };
            // one plant a row, its trees crown to crown.
            let p = &self.plants[first.plant];
            let step = f64::from(
                row.tags.get("diameter_crown").and_then(|s| metres(s)).unwrap_or((p.crown_m[0] + p.crown_m[1]) * 0.5),
            )
            .max(1.0); // (a zero step would never end)
            let length: f64 = row.line.windows(2).map(|s| (s[1][0] - s[0][0]).hypot(s[1][1] - s[0][1])).sum();
            let (mut at, mut walked, mut ordinal) = ((step * 0.5).min(length * 0.5), 0.0, 0u32);
            for s in row.line.windows(2) {
                let len = (s[1][0] - s[0][0]).hypot(s[1][1] - s[0][1]);
                while len > 0.0 && at <= walked + len {
                    if out.len() == MAX_PLANTED {
                        return out;
                    }
                    let f = (at - walked) / len;
                    let pos = [0, 1].map(|k| s[0][k] + (s[1][k] - s[0][k]) * f);
                    // a tree mapped on its own stands for this one.
                    if !survey.trees.iter().any(|t| (t.pos[0] - pos[0]).hypot(t.pos[1] - pos[1]) < step * 0.5) {
                        let pick = self.sized(first.plant, first.from, mix(seed ^ u64::from(ordinal)), &row.tags);
                        out.push(Planted { key: row.key, ordinal, pos, pick });
                    }
                    ordinal += 1;
                    at += step;
                }
                walked += len;
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::veg_traits::Draw;
    use serde_json::{Value, json};
    use std::collections::BTreeSet;

    const SF: [f64; 2] = [37.7749, -122.4194];
    const BERLIN: [f64; 2] = [52.52, 13.4055];

    fn tags(v: &[(&str, &str)]) -> Tags {
        v.iter().map(|(k, v)| (k.to_string(), v.to_string())).collect()
    }

    fn region(at: [f64; 2]) -> &'static str {
        &Catalog::get().place(at[0], at[1]).unwrap().region
    }

    fn nodes(n: u64, t: &Tags) -> TreeSurvey {
        let trees = (1..=n).map(|key| MapTree { key, pos: [key as f64 * 20.0, 0.0], tags: t.clone() }).collect();
        TreeSurvey { trees, rows: Vec::new() }
    }

    #[test]
    fn sf_and_berlin_plant_different_stable_lists() {
        let c = Catalog::get();
        assert_eq!((region(SF), region(BERLIN)), ("sf", "berlin"));
        // the tags the Berlin extract's trees carry.
        let survey = nodes(400, &tags(&[("natural", "tree"), ("leaf_type", "broadleaved")]));
        let ids = |r: &str| -> BTreeSet<&'static str> {
            c.plant_trees(&survey, r).iter().map(|p| c.plants[p.pick.plant].id.as_str()).collect()
        };
        let (sf, berlin) = (ids("sf"), ids("berlin"));
        assert!(sf.contains("tristaniopsis-laurina") && !sf.contains("tilia-cordata"), "{sf:?}");
        assert!(berlin.contains("tilia-cordata") && !berlin.contains("tristaniopsis-laurina"), "{berlin:?}");
        assert_eq!(c.plant_trees(&survey, "berlin"), c.plant_trees(&survey, "berlin"));
        for p in c.plant_trees(&survey, "berlin") {
            let [lo, hi] = c.plants[p.pick.plant].height_m;
            assert!((lo..=hi).contains(&p.pick.height_m) && p.pick.crown_m > 0.0);
        }
        // a deciduous record never draws an evergreen.
        let bare = nodes(200, &tags(&[("leaf_cycle", "deciduous")]));
        assert!(c.plant_trees(&bare, "sf").iter().all(|p| c.plants[p.pick.plant].cycle != Some(Cycle::Evergreen)));
    }

    #[test]
    fn mapped_names_and_sizes_win() {
        let c = Catalog::get();
        let id = |p: &Pick| c.plants[p.plant].id.as_str();
        let t = tags(&[("species", "Tilia cordata 'Greenspire'"), ("height", "7"), ("diameter_crown", "3 m"), ("circumference", "0.94")]);
        let p = c.assign(9, &t, "sf").unwrap();
        assert_eq!((id(&p), p.from, p.height_m, p.crown_m), ("tilia-cordata", Chosen::Species, 7.0, 3.0));
        let dbh = 94.0 / std::f32::consts::PI;
        assert!((p.dbh_cm.unwrap() - dbh).abs() < 1e-3);
        assert!((p.sway_hz.unwrap() - (0.0948 + 3.4317 * dbh / 49.0)).abs() < 1e-4);
        let p = c.assign(9, &tags(&[("species", "Platanus × acerifolia")]), "berlin").unwrap();
        assert_eq!(id(&p), "platanus-x-hispanica");
        assert_eq!((p.dbh_cm, p.sway_hz), (None, None));
        let p = c.assign(9, &tags(&[("genus", "Quercus")]), "berlin").unwrap();
        assert_eq!((id(&p), p.from), ("quercus-robur", Chosen::Genus));
        // a genus the region lacks still comes from the catalog.
        let p = c.assign(9, &tags(&[("genus", "Pinus")]), "berlin").unwrap();
        assert!(c.plants[p.plant].latin.starts_with("Pinus "));
    }

    #[test]
    fn a_plant_added_to_the_file_is_complete_without_code() {
        let mut file: Value = serde_json::from_str(JSON).unwrap();
        for (id, form) in [("new-tree", "broadleaf"), ("new-palm", "palm"), ("new-herb", "herb")] {
            file["plants"].as_array_mut().unwrap().push(json!({"id": id, "latin": format!("Novus {id}"), "form": form}));
        }
        file["regions"]["berlin"]["trees"] = json!([["new-tree", 1]]);
        let c = Catalog::parse(&file.to_string()).unwrap();
        for p in &c.plants {
            assert!(p.height_m[0] > 0.0 && p.height_m[0] <= p.height_m[1], "{} {:?}", p.id, p.height_m);
            assert!(p.crown_m[0] > 0.0 && p.crown_m[0] <= p.crown_m[1], "{} {:?}", p.id, p.crown_m);
        }
        let p = c.assign(1, &Tags::new(), "berlin").unwrap();
        assert_eq!(c.plants[p.plant].id, "new-tree");
        assert_eq!(c.plants[p.plant].draw, Draw::Street("street-full".into()));
        assert!(p.height_m > 0.0 && p.crown_m > 0.0);
    }

    #[test]
    fn every_place_on_earth_has_a_list() {
        let c = Catalog::get();
        for lat in (-90i32..=90).step_by(10) {
            for lon in (-180i32..=180).step_by(20) {
                let city = c.place(lat.into(), lon.into()).unwrap();
                assert!(city.area_km2.is_none() || city.region == "sf" || city.region == "berlin");
                assert!(c.regions.contains_key(&city.region));
            }
        }
        for (at, want) in [
            ([37.759, -122.505], "sf"),         // Ocean Beach
            ([37.8044, -122.2712], "california"), // Oakland
            ([51.34, 12.37], "temperate-europe"), // Leipzig
            ([32.22, -110.97], "arid-america"),  // Tucson
            ([25.2, 55.3], "arid-old-world"),    // Dubai
            ([-37.81, 144.96], "australia"),     // Melbourne
            ([69.65, 18.96], "boreal-eurasia"),  // Tromso: forest, not Svalbard's tundra
        ] {
            assert_eq!(region(at), want, "{at:?}");
        }
        assert!(c.place(f64::NAN, 0.0).is_none());
    }

    #[test]
    fn a_row_is_one_plant_crown_to_crown_and_yields_to_mapped_trees() {
        let c = Catalog::get();
        let row = MapTreeRow { key: 5, line: vec![[0.0, 0.0], [60.0, 0.0], [60.0, 60.0]], tags: tags(&[("diameter_crown", "8")]) };
        let mut survey = TreeSurvey { trees: Vec::new(), rows: vec![row] };
        let a = c.plant_trees(&survey, "berlin");
        assert_eq!(a.len(), 15, "one every 8 m from 4 m along 120 m");
        assert!(a.iter().all(|p| p.pick.plant == a[0].pick.plant && (p.pos[1] == 0.0 || p.pos[0] == 60.0)));
        assert_eq!(a, c.plant_trees(&survey, "berlin"));
        survey.trees.push(MapTree { key: 1, pos: a[3].pos, tags: Tags::new() });
        assert_eq!(c.plant_trees(&survey, "berlin").len(), 15, "the mapped tree replaces the row's");
    }

    /// The SF list's counts and sizes are the project's species table's.
    #[test]
    fn the_sf_list_copies_the_species_table() {
        let c = Catalog::get();
        let table: Value = serde_json::from_str(include_str!("../data/sf-tree-species-v1.json")).unwrap();
        for &(i, weight) in &c.regions["sf"].trees {
            let p = &c.plants[i];
            let row = table["rows"].as_array().unwrap().iter().find(|r| r["key"] == p.latin.as_str()).unwrap();
            assert_eq!(row["trees"].as_u64().unwrap() as f32, weight, "{}", p.id);
            assert_eq!(p.draw, Draw::Street(row["streetForm"].as_str().unwrap().into()), "{}", p.id);
            if let Some(hi) = row["habit"]["heightM"][1].as_f64() {
                assert!((f64::from(p.height_m[1]) - hi).abs() < 0.01, "{}", p.id);
            }
        }
    }
}
