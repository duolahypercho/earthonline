//! The place layer (spec 4.5, "shapes common, detail local"): per 25 m cell a
//! region record of fog, salt, wind, water, traffic and canyon effects on every
//! plant, baked in the tile cook; its 8-byte layout is
//! `veg_instance::RegionCell`. R1 builds the grid.
//!
//! So far: which plants belong where (`data/regional-plants-v1.json`), and the
//! map's own trees turned into plants and sizes. A mapped species, genus or size
//! wins; the region's list fills the rest. Pure: the same OSM id and tags give
//! the same plant.
//!
//! A list is data: it names the zones of `climate`'s world grid it plants (plant
//! realm and biome, narrowed by climate class or by ecoregion). [`Catalog::place`]
//! gives any latitude and longitude its list and says which step found it.

pub mod climate;

use crate::veg_traits::{self, Cycle, Leaves, PlantType, RawPlant};
use crate::veg_wind::sway_hz;
use anyhow::{Context, Result, bail, ensure};
use climate::{Cell, Grid, treeless};
use eo_data::osm_buildings::Tags;
use serde::Deserialize;
use std::collections::{BTreeMap, BTreeSet, HashMap};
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
    zones: Vec<Zone>,
    ecoregions: Vec<String>,
    /// The trees a mapped genus or leaf type the list lacks is drawn from.
    pool: Vec<usize>,
    /// Set when the file names the pool: nothing outside it is drawn for one.
    closed: bool,
}

/// `REALM/biome` or `REALM/biome/class prefix`.
#[derive(Debug)]
struct Zone {
    realm: String,
    biome: u8,
    class: String,
}

impl PlantList {
    /// How exactly the list names a cell: by ecoregion, else by zone, a longer
    /// climate class winning. None: it does not.
    fn claim(&self, cell: &Cell) -> Option<usize> {
        if self.ecoregions.iter().any(|e| e == cell.ecoregion) {
            return Some(usize::MAX);
        }
        self.zones
            .iter()
            .filter(|z| z.realm == cell.realm && z.biome == cell.biome && cell.koppen.starts_with(&z.class))
            .map(|z| z.class.len())
            .max()
    }
}

/// How a place found its list.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Step {
    /// Inside a city that has its own planting list.
    City,
    /// A list names the place's realm and biome, or its ecoregion.
    Zone,
    /// None does: the nearest land of the same biome that has a list.
    Biome,
    /// No list covers the biome: the nearest land of the closest climate class.
    Climate,
}

impl Step {
    pub fn name(self) -> &'static str {
        match self {
            Step::City => "city",
            Step::Zone => "zone",
            Step::Biome => "biome",
            Step::Climate => "climate",
        }
    }
}

#[derive(Clone, Debug)]
pub struct Place<'a> {
    /// Into `Catalog::regions`.
    pub region: &'a str,
    pub step: Step,
    pub city: Option<&'a City>,
    /// What the world grid says of the place.
    pub cell: Cell<'static>,
}

/// Land that a list claims, thinned to one a 2 degree block.
struct Sample<'a> {
    at: [f64; 2],
    biome: u8,
    class: &'a str,
    region: String,
}

#[derive(Debug, Deserialize)]
pub struct City {
    pub name: String,
    pub lat: f64,
    pub lon: f64,
    /// Its Koeppen-Geiger class, as its source gives it.
    pub koppen: String,
    pub region: String,
    /// The city's own list holds within a square root of this area of the
    /// centre, and nowhere else.
    pub area_km2: f64,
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
    #[serde(default)]
    typical_from: Vec<String>,
}
#[derive(Deserialize)]
struct RawList {
    trees: Vec<(String, f32)>,
    shrubs: Vec<(String, f32)>,
    herbs: Vec<(String, f32)>,
    #[serde(default)]
    zones: Vec<String>,
    #[serde(default)]
    ecoregions: Vec<String>,
    fallback: Option<Vec<String>>,
}

fn zone(s: &str) -> Result<Zone> {
    let mut part = s.split('/');
    let realm = part.next().unwrap_or_default().to_owned();
    let biome = part.next().and_then(|b| b.parse().ok()).with_context(|| format!("zone {s}: no biome"))?;
    let class = part.next().unwrap_or_default().to_owned();
    let grid = Grid::get();
    ensure!(part.next().is_none() && grid.has_class(&class), "zone {s}: an unknown climate class");
    ensure!(grid.ecoregions().any(|e| e.1 == realm && e.2 == biome), "zone {s}: no such realm and biome");
    Ok(Zone { realm, biome, class })
}

pub struct Catalog {
    pub plants: Vec<PlantType>,
    pub regions: BTreeMap<String, PlantList>,
    pub cities: Vec<City>,
    samples: Vec<Sample<'static>>,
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

/// The list that claims a cell most exactly.
fn claimant<'a>(regions: &'a BTreeMap<String, PlantList>, cell: &Cell) -> Option<&'a str> {
    regions
        .iter()
        .filter_map(|(id, l)| Some((l.claim(cell)?, id)))
        .max_by_key(|e| e.0)
        .map(|e| e.1.as_str())
}

/// A list with no pool of its own shares the trees of the lists whose zones name
/// a realm and biome it names too: the same kind of place. An ecoregion claim is
/// local and shares nothing.
fn share_pools(regions: &mut BTreeMap<String, PlantList>) {
    let kinds =
        |l: &PlantList| -> BTreeSet<(String, u8)> { l.zones.iter().map(|z| (z.realm.clone(), z.biome)).collect() };
    let shared: Vec<(String, Vec<usize>)> = regions
        .iter()
        .filter(|(_, l)| !l.closed)
        .map(|(id, l)| {
            let own = kinds(l);
            let kin = regions.values().filter(|o| !own.is_disjoint(&kinds(o)));
            let pool: BTreeSet<usize> = kin.flat_map(|o| o.trees.iter().map(|e| e.0)).collect();
            (id.clone(), pool.into_iter().collect())
        })
        .collect();
    for (id, pool) in shared {
        if let Some(l) = regions.get_mut(&id) {
            l.pool = pool;
        }
    }
}

/// The claimed land of the grid. Refuses a list without trees on land that
/// grows them.
fn samples(grid: &'static Grid, regions: &BTreeMap<String, PlantList>) -> Result<Vec<Sample<'static>>> {
    let [width, height] = grid.size();
    let block = width / 180;
    let mut claims = HashMap::new();
    let mut seen = BTreeSet::new();
    let mut out = Vec::new();
    for i in 0..width * height {
        let cell = grid.cell(i);
        if cell.sea {
            continue;
        }
        let Some(region) = *claims.entry(grid.kind(i)).or_insert_with(|| claimant(regions, &cell)) else {
            continue;
        };
        if !treeless(cell.biome) && regions[region].trees.is_empty() {
            bail!("{region}: no tree, but it plants {}", cell.ecoregion);
        }
        if seen.insert((i / width / block, i % width / block, region, cell.biome, cell.koppen)) {
            out.push(Sample { at: grid.centre(i), biome: cell.biome, class: cell.koppen, region: region.to_owned() });
        }
    }
    Ok(out)
}

impl Catalog {
    pub fn parse(json: &str) -> Result<Catalog> {
        let file: File = serde_json::from_str(json).context("regional plants")?;
        let plants = veg_traits::resolve(&file.plants, &file.meta.typical_from, file.meta.leaf_t_over_r)?;
        let ids: BTreeMap<String, usize> = plants.iter().enumerate().map(|(i, p)| (p.id.clone(), i)).collect();
        ensure!(ids.len() == plants.len(), "a plant id twice");
        let list = |v: &[(String, f32)]| -> Result<Weighted> {
            v.iter()
                .map(|(id, w)| Ok((*ids.get(id.as_str()).with_context(|| format!("unknown plant {id}"))?, *w)))
                .collect()
        };
        let grid = Grid::get();
        let mut regions = BTreeMap::new();
        let mut keys = BTreeSet::new();
        for (id, r) in &file.regions {
            let zones = r.zones.iter().map(|z| zone(z)).collect::<Result<Vec<_>>>()?;
            for key in r.zones.iter().chain(&r.ecoregions) {
                ensure!(keys.insert(key.as_str()), "{id}: {key} is another list's already");
            }
            for e in &r.ecoregions {
                ensure!(grid.ecoregions().any(|g| g.0 == e), "{id}: no ecoregion {e}");
            }
            let pool = match &r.fallback {
                Some(v) => v
                    .iter()
                    .map(|p| ids.get(p.as_str()).copied().with_context(|| format!("unknown plant {p}")))
                    .collect::<Result<BTreeSet<_>>>()?,
                None => BTreeSet::new(),
            };
            let l = PlantList {
                trees: list(&r.trees)?,
                shrubs: list(&r.shrubs)?,
                herbs: list(&r.herbs)?,
                zones,
                ecoregions: r.ecoregions.clone(),
                pool: pool.into_iter().collect(),
                closed: r.fallback.is_some(),
            };
            ensure!(l.trees.iter().all(|e| plants[e.0].form.is_tree()), "{id}: a tree list holds a shrub or herb");
            regions.insert(id.clone(), l);
        }
        share_pools(&mut regions);
        ensure!(file.cities.iter().all(|c| regions.contains_key(&c.region)), "a city with no region list");
        let samples = samples(grid, &regions)?;
        Ok(Catalog { plants, regions, cities: file.cities, samples })
    }

    /// The shipped file's catalog.
    pub fn get() -> &'static Catalog {
        static C: OnceLock<Catalog> = OnceLock::new();
        C.get_or_init(|| Catalog::parse(JSON).expect("regional-plants-v1.json"))
    }

    /// The list a place follows: its own city's within that city, else the
    /// list of its zone on the world grid, else the nearest like it. None only
    /// for a non-finite place, or a catalog whose lists claim no land at all.
    pub fn place(&self, lat: f64, lon: f64) -> Option<Place<'_>> {
        let cell = Grid::get().at(lat, lon)?;
        let near = |c: &&City| km([lat, lon], [c.lat, c.lon]);
        if let Some(city) = self
            .cities
            .iter()
            .filter(|c| near(c) <= c.area_km2.sqrt())
            .min_by(|a, b| near(a).total_cmp(&near(b)))
        {
            return Some(Place { region: &city.region, step: Step::City, city: Some(city), cell });
        }
        let (region, step) = self.zone_list(&cell, [lat, lon])?;
        Some(Place { region, step, city: None, cell })
    }

    /// The list of a grid cell, and which step found it.
    fn zone_list(&self, cell: &Cell, at: [f64; 2]) -> Option<(&str, Step)> {
        if let Some(id) = claimant(&self.regions, cell) {
            return Some((id, Step::Zone));
        }
        // a place that grows trees never takes a list without one.
        let usable = |s: &&Sample| treeless(cell.biome) || !self.regions[&s.region].trees.is_empty();
        let nearest = |a: &&Sample, b: &&Sample| km(at, a.at).total_cmp(&km(at, b.at));
        if let Some(s) = self.samples.iter().filter(usable).filter(|s| s.biome == cell.biome).min_by(nearest) {
            return Some((&s.region, Step::Biome));
        }
        let shared = |s: &Sample| s.class.chars().zip(cell.koppen.chars()).take_while(|(a, b)| a == b).count();
        let s = self.samples.iter().filter(usable).min_by(|a, b| shared(b).cmp(&shared(a)).then_with(|| nearest(a, b)))?;
        Some((&s.region, Step::Climate))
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
            let pooled = || -> Weighted { list.pool.iter().map(|&i| (i, 1.0)).collect() };
            let anywhere = || -> Weighted { trees().map(|(i, _)| (i, 1.0)).collect() };
            let mut kin: Weighted = list.trees.iter().copied().filter(|e| of_genus(e.0)).collect();
            if kin.is_empty() {
                kin = pooled().into_iter().filter(|e| of_genus(e.0)).collect();
            }
            if kin.is_empty() && !list.closed {
                kin = anywhere().into_iter().filter(|e| of_genus(e.0)).collect();
            }
            if !kin.is_empty() {
                let narrowed = fitting(&kin);
                (draw(if narrowed.is_empty() { &kin } else { &narrowed }, u)?, Chosen::Genus)
            } else {
                if list.trees.is_empty() {
                    return None;
                }
                let mut pool = fitting(&list.trees);
                // (a leaf tag alone never brings in a tree from another kind of place)
                if pool.is_empty() {
                    pool = fitting(&pooled());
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
        Catalog::get().place(at[0], at[1]).unwrap().region
    }

    fn latins(list: &[(usize, f32)]) -> Vec<&'static str> {
        list.iter().map(|e| Catalog::get().plants[e.0].latin.as_str()).collect()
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
    fn every_land_cell_has_a_list_with_a_tree_where_trees_grow() {
        let c = Catalog::get();
        let grid = Grid::get();
        let [w, h] = grid.size();
        let mut seen = BTreeSet::new();
        for i in 0..w * h {
            let cell = grid.cell(i);
            if cell.sea || !seen.insert(grid.kind(i)) {
                continue;
            }
            let at = grid.centre(i);
            let p = c.place(at[0], at[1]).unwrap();
            let list = &c.regions[p.region];
            assert!(treeless(cell.biome) || !list.trees.is_empty(), "{}: {}", cell.ecoregion, p.region);
        }
        assert!(seen.len() > 847);
        // ice and bare rock are planted with nothing, by name.
        let ice = c.place(75.0, -40.0).unwrap();
        assert_eq!((ice.region, ice.step), ("ice", Step::Zone));
        assert!(c.regions["ice"].trees.is_empty());
        // and the sea reads as its nearest land.
        assert!(c.place(0.0, -140.0).unwrap().cell.sea);
        assert!(c.place(f64::NAN, 0.0).is_none());
    }

    #[test]
    fn places_far_from_any_listed_city_get_their_own_list() {
        let c = Catalog::get();
        for (at, want) in [
            ([37.759, -122.505], "sf"),           // Ocean Beach
            ([37.8044, -122.2712], "california"), // Oakland
            ([51.34, 12.37], "temperate-europe"), // Leipzig
            ([32.22, -110.97], "arid-america"),   // Tucson
            ([25.2, 55.3], "arid-old-world"),     // Dubai
            ([-37.81, 144.96], "australia"),      // Melbourne
            ([69.65, 18.96], "boreal-eurasia"),   // Tromso: forest, not Svalbard's tundra
            ([47.61, -122.33], "pacific-northwest"), // Seattle
            ([49.28, -123.12], "pacific-northwest"), // Vancouver
            ([39.74, -104.99], "great-plains"),   // Denver
            ([25.77, -80.19], "south-florida"),   // Miami
            ([21.31, -157.86], "hawaii"),         // Honolulu
            ([4.71, -74.07], "northern-andes"),   // Bogota
            ([-16.50, -68.15], "central-andes"),  // La Paz
            ([-12.05, -77.04], "peruvian-coast"), // Lima
            ([14.72, -17.47], "sahel-sudan"),     // Dakar
            ([9.03, 38.74], "ethiopian-highlands"), // Addis Ababa
            ([41.01, 28.98], "balkan-anatolia"),  // Istanbul
            ([35.69, 51.39], "iranian-plateau"),  // Tehran
            ([27.72, 85.32], "himalaya"),         // Kathmandu
            ([47.92, 106.92], "inner-asian-steppe"), // Ulaanbaatar
            ([21.03, 105.85], "tropical-asia"),   // Hanoi
            ([-6.21, 106.85], "tropical-asia"),   // Jakarta
            ([-12.46, 130.84], "northern-australia"), // Darwin
            ([-43.53, 172.64], "new-zealand"),    // Christchurch
            ([35.69, 139.69], "east-asia"),       // Tokyo
            ([19.43, -99.13], "mexican-highlands"), // Mexico City
            ([45.52, -122.68], "pacific-northwest"), // Portland: Willamette savanna
            ([38.58, -121.49], "california"),     // Sacramento
            ([28.54, -81.38], "southeast-coast"), // Orlando
            ([29.76, -95.37], "southeast-coast"), // Houston
            ([41.88, -87.63], "eastern-north-america"), // Chicago
            ([-23.55, -46.63], "tropical-america"), // Sao Paulo: not Andean
            ([21.12, -101.68], "tropical-america"), // Leon
            ([23.11, -82.37], "dry-caribbean"),   // Havana
            ([-0.18, -78.47], "northern-andes"),  // Quito
            ([31.55, 74.34], "arid-old-world"),   // Lahore
            ([24.86, 67.0], "arid-old-world"),    // Karachi
            ([51.17, 71.43], "inner-asian-steppe"), // Astana
            ([41.30, 69.24], "central-asian-desert"), // Tashkent
            ([52.52, 13.4055], "berlin"),
            ([37.7749, -122.4194], "sf"),
        ] {
            let p = c.place(at[0], at[1]).unwrap();
            let step = if p.city.is_some() { Step::City } else { Step::Zone };
            assert_eq!((p.region, p.step), (want, step), "{at:?} {}", p.cell.ecoregion);
            let l = &c.regions[p.region];
            assert!(!l.trees.is_empty() && !l.shrubs.is_empty(), "{want}");
        }
        let seattle = &c.regions["pacific-northwest"];
        let trees = latins(&seattle.trees);
        for conifer in ["Pseudotsuga menziesii", "Tsuga heterophylla", "Thuja plicata"] {
            assert!(trees.contains(&conifer), "{trees:?}");
        }
        assert!(!trees.contains(&"Quercus agrifolia"));
        // nor does a mapped oak or needle-leaved tree bring one in.
        for t in [tags(&[("genus", "Quercus")]), tags(&[("leaf_type", "needleleaved")])] {
            for seed in 0..200 {
                let p = c.assign(seed, &t, "pacific-northwest").unwrap();
                assert_ne!(c.plants[p.plant].latin, "Quercus agrifolia");
            }
        }
    }

    #[test]
    fn a_leaf_tag_draws_only_from_the_same_kind_of_place() {
        let c = Catalog::get();
        let evergreen = tags(&[("leaf_type", "broadleaved"), ("leaf_cycle", "evergreen")]);
        let drawn = |region: &str| -> BTreeSet<&'static str> {
            (0..200).map(|seed| c.plants[c.assign(seed, &evergreen, region).unwrap().plant].latin.as_str()).collect()
        };
        // Europe's temperate list has no evergreen: the Mediterranean's, on the
        // same biome, stand in, and no desert palm does.
        let europe = drawn("temperate-europe");
        assert!(europe.contains("Quercus ilex") && !europe.contains("Phoenix dactylifera"), "{europe:?}");
        // the plains have none of their own kind, so the local trees stand.
        let local = latins(&c.regions["great-plains"].trees);
        let plains = drawn("great-plains");
        assert!(plains.iter().all(|p| local.contains(p)), "{plains:?}");
    }

    #[test]
    fn a_zone_without_a_list_takes_the_same_biome_then_the_nearest_climate() {
        // New Guinea's forest has no list: the nearest moist forest's stands in.
        let c = Catalog::get();
        let p = c.place(-5.5, 141.5).unwrap();
        assert_eq!((p.cell.realm, p.cell.biome, p.step), ("AA", 1, Step::Biome), "{}", p.cell.ecoregion);
        assert_eq!(p.region, "tropical-asia");
        // a new list is a new record: with only one, everything else is found
        // by biome, then by climate class.
        let mut file: Value = serde_json::from_str(JSON).unwrap();
        file["regions"] = json!({"only": {"trees": [["tilia-cordata", 1]], "shrubs": [], "herbs": [], "zones": ["PA/4"]}});
        file["cities"] = json!([]);
        let one = Catalog::parse(&file.to_string()).unwrap();
        for (at, step) in [([48.86, 2.35], Step::Zone), ([40.71, -74.0], Step::Biome), ([47.61, -122.33], Step::Climate)] {
            let p = one.place(at[0], at[1]).unwrap();
            assert_eq!((p.region, p.step, p.step.name()), ("only", step, step.name()), "{at:?}");
        }
        file["regions"]["only"]["trees"] = json!([]);
        assert!(Catalog::parse(&file.to_string()).is_err(), "forest planted with no tree");
        file["regions"]["only"]["zones"] = json!(["PA/99"]);
        assert!(Catalog::parse(&file.to_string()).is_err(), "no such zone");
    }

    #[test]
    fn the_shipped_plants_cite_a_source_and_new_ones_a_native_range() {
        let file: Value = serde_json::from_str(JSON).unwrap();
        let old: BTreeSet<&str> = file["meta"]["typical_from"].as_array().unwrap().iter().filter_map(Value::as_str).collect();
        assert_eq!(old.len(), 61);
        for p in file["plants"].as_array().unwrap() {
            let id = p["id"].as_str().unwrap();
            let src = p["src"].as_array().unwrap();
            assert!(!src.is_empty() && src.iter().all(|s| file["sources"][s.as_str().unwrap()]["licence"].is_string()), "{id}");
            assert!(old.contains(id) || p["native"].as_str().is_some_and(|n| !n.is_empty()), "{id}");
        }
        // the plants added since leave the first ones' derived sizes alone.
        let raw: Vec<RawPlant> = serde_json::from_value(file["plants"].clone()).unwrap();
        let first: Vec<RawPlant> = raw.iter().filter(|p| old.contains(p.id.as_str())).cloned().collect();
        for (was, now) in veg_traits::resolve(&first, &[], [1.0; 3]).unwrap().iter().zip(&Catalog::get().plants) {
            assert_eq!((&was.id, was.height_m, was.crown_m), (&now.id, now.height_m, now.crown_m));
        }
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
