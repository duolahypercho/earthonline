//! Street life (`--street-life 1|2`, stage W2b; eo-render street_life.rs):
//! the level and the survey its decals place by. The survey is each
//! building's land use, from the building-metadata packs
//! (public/data/sf/building-metadata/v1, then v1-pack: the first record of an
//! id wins, as eo-kit's tenancy reads them) and, for a building with no
//! record, its OSM tags; and the freeway decks (`--structures`). It is read on
//! a thread of its own beside the load; a street tile that places before it
//! is ready waits for it. Nothing runs without the switch.

use eo_render::street_life::LandUse;
use serde::Deserialize;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

#[derive(Deserialize)]
struct Index {
    tiles: HashMap<String, TileRef>,
}

#[derive(Deserialize)]
struct TileRef {
    file: String,
}

#[derive(Deserialize)]
struct Tile {
    #[serde(default)]
    buildings: HashMap<String, Record>,
}

#[derive(Deserialize)]
struct Record {
    #[serde(rename = "use", default)]
    use_: Option<String>,
}

/// Building id -> the packs' `use`; the first pack that records an id wins.
pub fn load_uses(repo_root: &Path) -> HashMap<String, String> {
    let mut out: HashMap<String, String> = HashMap::new();
    for base in ["public/data/sf/building-metadata/v1", "public/data/sf/building-metadata/v1-pack"] {
        let dir = repo_root.join(base);
        let Ok(text) = std::fs::read(dir.join("index.json")) else { continue };
        let Ok(index) = serde_json::from_slice::<Index>(&text) else {
            eprintln!("street life: {base}/index.json not read");
            continue;
        };
        let mut files: Vec<PathBuf> = index.tiles.values().map(|t| dir.join(&t.file)).collect();
        files.sort();
        let threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4).clamp(1, 8);
        let chunk = files.len().div_ceil(threads).max(1);
        let parts: Vec<Vec<(String, String)>> = std::thread::scope(|s| {
            let hs: Vec<_> = files
                .chunks(chunk)
                .map(|c| {
                    s.spawn(move || {
                        eo_render::hitch::worker_started();
                        let mut v = vec![];
                        for f in c {
                            let Ok(bytes) = std::fs::read(f) else { continue };
                            let Ok(tile) = serde_json::from_slice::<Tile>(&bytes) else { continue };
                            let mut recs: Vec<(String, String)> = tile.buildings.into_iter().filter_map(|(id, r)| r.use_.map(|u| (id, u))).collect();
                            recs.sort();
                            v.extend(recs);
                        }
                        v
                    })
                })
                .collect();
            hs.into_iter().map(|h| h.join().unwrap_or_default()).collect()
        });
        for (id, u) in parts.into_iter().flatten() {
            out.entry(id).or_insert(u);
        }
    }
    out
}

/// One building's land use: its record's, else its OSM tags', else (`by_kit`) that of the kind
/// of building the kit puts there.
fn class(b: &eo_data::Building, uses: &HashMap<String, String>, by_kit: bool) -> LandUse {
    let rec = uses.get(&b.id).or_else(|| uses.get(b.id.trim_start_matches("sf-building-")));
    let lu = rec.and_then(|u| LandUse::from_metadata(u)).unwrap_or_else(|| LandUse::from_osm(&b.tags.building, &b.tags.amenity));
    if lu != LandUse::Unknown || !by_kit || b.ring.len() < 3 {
        return lu;
    }
    let src = eo_kit::pipeline::SourceRecord {
        key: &b.id,
        points: &b.points,
        building: &b.tags.building,
        amenity: &b.tags.amenity,
        name: &b.tags.name,
        levels: b.tags.levels,
        height_raw: b.tags.height,
        area_raw: b.tags.area,
        height: b.height as f64,
    };
    eo_kit::far_facade::classify_source(&src).map_or(lu, |(_, c)| LandUse::from_archetype(c.archetype, c.has_retail_ground))
}

/// Each building's land use, in `City::buildings` order (the street world's building index).
/// With `--wall-condition` the buildings nobody recorded a use for (four of five in San
/// Francisco) are told by what the kit builds there, so a home is not taken for a blank wall.
pub fn classes(city: &eo_data::City, uses: &HashMap<String, String>) -> Vec<u8> {
    let by_kit = eo_kit::condition::enabled();
    let threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4).clamp(1, 8);
    let chunk = city.buildings.len().div_ceil(threads).max(1);
    std::thread::scope(|s| {
        let hs: Vec<_> = city
            .buildings
            .chunks(chunk)
            .map(|c| {
                s.spawn(move || {
                    eo_render::hitch::worker_started();
                    c.iter().map(|b| class(b, uses, by_kit) as u8).collect::<Vec<_>>()
                })
            })
            .collect();
        hs.into_iter().flat_map(|h| h.join().expect("a building's land use")).collect()
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 37th Avenue's row houses have no recorded use: with the kit asked they are homes, and
    /// what has a record or a telling tag keeps it.
    #[test]
    fn a_home_without_a_record_is_a_home() {
        let points: Vec<f64> = vec![0.0, 0.0, 7.62, 0.0, 7.62, 14.3, 0.0, 14.3, 0.0, 0.0];
        let ring = vec![[0.0, 0.0], [7.62, 0.0], [7.62, 14.3], [0.0, 14.3]];
        let mut b = eo_data::Building {
            id: "sf-building-test".into(),
            source: eo_data::BuildingSource::Pack,
            height: 7.0,
            ring,
            closed: true,
            points,
            tags: eo_data::BuildingTags { building: "yes".into(), height: Some(7.0), ..Default::default() },
        };
        let none = HashMap::new();
        assert_eq!(class(&b, &none, false), LandUse::Unknown, "without the kit: as before");
        let by_kit = class(&b, &none, true);
        assert!(matches!(by_kit, LandUse::House | LandUse::Flats), "{by_kit:?}");
        assert_eq!(class(&b, &HashMap::from([(b.id.clone(), "industrial".to_string())]), true), LandUse::Industrial);
        b.tags.building = "warehouse".into();
        assert_eq!(class(&b, &none, true), LandUse::Industrial);
    }

    #[test]
    fn every_kind_the_kit_builds_has_a_use() {
        use eo_kit::classify as k;
        assert_eq!(LandUse::from_archetype(k::STUCCO_ROW, false), LandUse::House);
        assert_eq!(LandUse::from_archetype(k::STUCCO_ROW, true), LandUse::Retail);
        for a in [k::BAY_WINDOW_APARTMENT, k::MIDCENTURY_STUCCO, k::VICTORIAN_ROW, k::RETAIL_STRIP, k::SOMA_WAREHOUSE, k::CIVIC_CONCRETE,
            k::DOWNTOWN_TOWER, k::INDUSTRIAL_SHED, k::EDWARDIAN_FLATS, k::COTTAGE_GARAGE, k::PARKING_STRUCTURE] {
            assert_ne!(LandUse::from_archetype(a, false), LandUse::Unknown, "{a}");
        }
    }
}

/// With `--street-life`: the placement level, and the survey read on a
/// thread of its own (the street tiles wait for it). Without: nothing.
pub fn start(level: u8, city: Arc<eo_data::City>, repo_root: PathBuf, structures: Option<Arc<eo_structures::StructureWorld>>) {
    eo_render::street_life::set_level(level);
    if level == 0 {
        return;
    }
    let spawned = std::thread::Builder::new().name("eo-street-life".into()).spawn(move || {
        eo_render::hitch::worker_started();
        let t = Instant::now();
        let uses = load_uses(&repo_root);
        let cls = classes(&city, &uses);
        let mut count = [0usize; 8];
        for &c in &cls {
            count[c as usize & 7] += 1;
        }
        eprintln!(
            "street life: level {level}; {} building uses read, {} buildings: unknown {}, house {}, flats {}, office {}, retail {}, industrial {}, vacant {}, civic {}; decks {} ({:.0} ms)",
            uses.len(),
            cls.len(),
            count[0],
            count[1],
            count[2],
            count[3],
            count[4],
            count[5],
            count[6],
            count[7],
            if structures.is_some() { "on" } else { "off" },
            t.elapsed().as_secs_f64() * 1e3
        );
        eo_render::street_life::set_survey(cls, structures);
    });
    if let Err(e) = spawned {
        eprintln!("street life: survey thread not started ({e}); placing without it");
        eo_render::street_life::set_survey(vec![], None);
    }
}
