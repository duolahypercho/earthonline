//! Read the local OSM map paired with a v2 package. Only records and the
//! neighbourhood index persist here. The stream owns mesh residency.
#[path = "bench.rs"]
pub(super) mod bench;
#[path = "footways.rs"]
mod footways;

use super::model::ModelCook;
use anyhow::{Context, Result, ensure};
use eo_assets::region::{Generated, OsmProfile, OsmSource};
use eo_data::{osm_buildings, planet::GeoPos};
use eo_kit::{
    city::KitCity,
    pcg,
    pipeline::KitWorld,
    street::StreetIndex,
};
use std::{collections::{BTreeMap, HashSet}, fs::File, io::Read, path::Path};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum FootwayKind {
    Footway,
    Path,
    Cycleway,
}

/// An OSM way in the survey's east/south metre frame. Width stays optional;
/// consumers must resolve the mapped surface and eligibility before draping.
#[derive(Clone, Debug, PartialEq)]
pub struct Footway {
    pub key: u64,
    pub kind: FootwayKind,
    pub points: Vec<[f64; 2]>,
    pub width_m: Option<f64>,
    pub surface: Option<String>,
    pub ground: bool,
    pub tags: osm_buildings::Tags,
}

/// Closed OSM way and the primary centreline ways supporting its asphalt finish.
pub(super) struct AsphaltArea {
    pub key: u64,
    pub ring: Vec<[f64; 2]>,
    pub sources: Vec<u64>,
    pub inferred: bool,
}

pub(super) struct RoadMask {
    pub relation: u64,
    pub way: u64,
    pub inner: bool,
    pub ring: Vec<[f64; 2]>,
}

#[derive(Default)]
pub(super) struct RoadCover {
    pub areas: Vec<AsphaltArea>,
    pub masks: Vec<RoadMask>,
}

pub(super) struct Catalog {
    city: KitCity,
    models: ModelCook,
    elevated: HashSet<u64>,
    footways: Vec<Footway>,
    asphalt: RoadCover,
    benches: Vec<bench::Bench>,
}

const LIMIT: u64 = 16 * 1024 * 1024;

// A route can check the local prerequisite without reading distant payloads.
pub(super) fn source_file(path: &Path) -> Result<File> {
    ensure!(
        path.extension().is_some_and(|ext| ext == "region"),
        "expected a .region manifest"
    );
    let source = path.with_extension("json");
    let file = File::open(&source).with_context(|| format!("OSM source {}", source.display()))?;
    let info = file.metadata()?;
    ensure!(
        info.is_file() && (1..=LIMIT).contains(&info.len()),
        "OSM source size"
    );
    Ok(file)
}

fn explicit_part_height(part: &osm_buildings::Footprint) -> bool {
    if part.tags.contains_key("height") {
        part.metres("height").is_some_and(|h| h > 0.)
    } else {
        part.tag("building:levels").parse::<usize>().is_ok_and(|n| (1..=512).contains(&n))
    }
}

impl Catalog {
    pub(super) fn open(path: &Path, meta: &OsmSource) -> Result<Self> {
        Self::open_for(path, meta, true, false)
    }

    pub(super) fn open_for(
        path: &Path, meta: &OsmSource, furniture: bool, cover: bool,
    ) -> Result<Self> {
        let mut bytes = Vec::new();
        source_file(path)?.take(LIMIT + 1).read_to_end(&mut bytes)?;
        ensure!(
            bytes.len() <= LIMIT as usize && eo_assets::glb::sha256_hex(&bytes) == meta.sha256,
            "OSM source size or digest mismatch"
        );
        let frame = meta.frame()?;
        let furniture = furniture && meta.furniture_sha256.is_some();
        let (footways, mut benches, asphalt) = if meta.footways || furniture {
            footways::survey_with_cover(&bytes, frame, meta.footways, furniture, cover)?
        } else {
            Default::default()
        };
        // Priors for missing tags only. The Bay Area shares the San Francisco
        // low-rise defaults; regional records still use their surveyed tags.
        // The Canberra campus sample retains its original material and grammar.
        let profile = match meta.profile {
            OsmProfile::Berlin => pcg::BERLIN,
            OsmProfile::BayArea => pcg::SAN_FRANCISCO,
            OsmProfile::Canberra => pcg::Profile {
                name: "Canberra",
                wall: "brick-running-bond",
                facade_rule: "Window+",
                ..pcg::SAN_FRANCISCO
            },
        };
        let mut measured = HashSet::new();
        let features = osm_buildings::read_with_parts(&bytes, |lat, lon| {
            let Some(p) = GeoPos::new(lat, lon, 0.) else {
                return [f64::NAN; 2];
            };
            let [x, y, z] = frame.local(p.ecef());
            // API extracts can include distant nodes on unrelated ways.
            // Bound the actual buildings below, after assembling the rings.
            if y < -6_000_000. {
                return [f64::NAN; 2];
            }
            [x, z]
        }, |part| {
            if part.source == "osm/way" && explicit_part_height(part) {
                measured.insert(part.key);
            }
        })?;
        ensure!(
            (1..=256).contains(&features.len()),
            "expected 1 to 256 building footprints"
        );
        let mut keys = HashSet::new();
        let mut records = Vec::new();
        let mut elevated = HashSet::new();
        for f in features {
            ensure!(
                f.outer
                    .iter()
                    .chain(f.holes.iter().flatten())
                    .all(|p| p[0].hypot(p[1]) <= 2000.),
                "building outside the 2 km package frame"
            );
            ensure!(
                f.source == "osm/way" && keys.insert(f.key),
                "this profile requires unique OSM way identities"
            );
            if f.metres("min_height").unwrap_or(0.) > 0.
                || f.tag("building:min_level").parse::<usize>().unwrap_or(0) > 0
            {
                elevated.insert(f.key);
            }
            let record = if meta.neighborhood {
                pcg::record_with_neighborhood(f, profile, None, None)
            } else {
                pcg::record(f, profile, None, None)
            };
            records.push(record.map_err(anyhow::Error::msg)?);
        }
        // The rigid bench must clear every mapped building, including
        // buildings whose current render leaf has already retired.
        benches.retain(|bench| {
            let [x, _, z] = frame.local(bench.survey.ecef());
            records.iter().all(|r| {
                eo_kit::frame::signed_distance_to_footprint(x, z, &r.polygon) > 1.04
            })
        });
        let world = KitWorld {
            streets: StreetIndex::build([]),
            occlusion: pcg::regional_occlusion(&records, meta.graded_roofs.as_ref(), &measured)
                .map_err(anyhow::Error::msg)?,
        };
        Ok(Self {
            city: KitCity {
                world,
                records,
                excluded: HashSet::new(),
                build_ms: 0.,
            },
            models: ModelCook::new()?,
            elevated,
            footways,
            asphalt,
            benches,
        })
    }

    /// Offline only. The centroid and tangent projection are the same
    /// ones used for the manifest position in package::cook_recipe.
    pub(super) fn grade_ranges(
        &self,
        frame: eo_data::planet::LocalFrame,
    ) -> Result<BTreeMap<u64, [i32; 2]>> {
        use eo_data::planet::{CellId, DETAIL_LEVEL, TileStore, anchor_range_mm};
        use eo_kit::frame::footprint_frame;
        let terrain = eo_farshore::planet::terrain(&eo_data::DataPaths::discover()?, None)?;
        let mut store = TileStore::new(terrain, None);
        let mut tiles = BTreeMap::new();
        let mut ranges = BTreeMap::new();
        for r in &self.city.records {
            let c = footprint_frame(&r.polygon, 0, &Default::default())
                .context("bad graded roof outline")?.centroid;
            let pos = frame.world([c.x, 0., c.z]).geodetic().context("bad site")?;
            let p = GeoPos::new(pos.lat(), pos.lon(), 0.).context("bad grade site")?;
            let id = CellId::at(p, DETAIL_LEVEL).context("grade tile")?;
            if let std::collections::btree_map::Entry::Vacant(slot) = tiles.entry(id) {
                slot.insert(store.load(id)?);
            }
            let range = anchor_range_mm(tiles[&id].clone(), p, frame).context("grade sample")?;
            ranges.insert(r.key.parse()?, range);
        }
        Ok(ranges)
    }

    pub(super) fn asphalt_areas(&self) -> &[AsphaltArea] {
        &self.asphalt.areas
    }

    pub(super) fn road_masks(&self) -> &[RoadMask] {
        &self.asphalt.masks
    }

    pub(super) fn footways(&self) -> &[Footway] {
        &self.footways
    }

    pub(super) fn fit_foundations(
        &self,
        stream: &eo_data::planet::Stream,
        models: &mut [eo_assets::region::Exterior],
        previous: &[eo_assets::region::Exterior],
    ) {
        for e in models {
            if !self.elevated.contains(&e.placement.object.key) {
                e.fit_foundation_from(stream, previous);
            }
        }
    }

    pub(super) fn keys(&self) -> impl Iterator<Item = &str> {
        self.city.records.iter().map(|r| r.key.as_str())
    }

    pub(super) fn build(&self, key: &str) -> Result<Generated> {
        let i = self
            .keys()
            .position(|id| id == key)
            .context("missing OSM record")?;
        let r = &self.city.records[i];
        let g = pcg::cook_package(r, &self.city.world, i as u32).map_err(anyhow::Error::msg)?;
        self.models.adapt(&g)
    }
}

#[test]
fn planet_bay_area_profile_preserves_surveyed_tags_and_pins_generated_models() -> Result<()> {
    use eo_assets::{glb::sha256_hex, region::{Package, generated_revision}};
    use serde_json::Value;
    use std::fs;

    let tmp = std::env::temp_dir().join(format!("eo-bay-area-package-{}", std::process::id()));
    fs::create_dir(&tmp)?;
    let result = (|| -> Result<()> {
        // Synthetic OSM-format rectangles, independent of any external extract.
        let bytes = br#"{"elements":[
          {"type":"way","id":1,"tags":{"building":"yes","roof:shape":"flat"},
           "geometry":[{"lat":37.6540,"lon":-122.4120},{"lat":37.6540,"lon":-122.4118},
                       {"lat":37.65415,"lon":-122.4118},{"lat":37.65415,"lon":-122.4120},
                       {"lat":37.6540,"lon":-122.4120}]},
          {"type":"way","id":2,"tags":{"building":"detached","height":"7.75","building:levels":"2",
                                      "building:material":"wood","roof:shape":"flat"},
           "geometry":[{"lat":37.6543,"lon":-122.4120},{"lat":37.6543,"lon":-122.4118},
                       {"lat":37.65445,"lon":-122.4118},{"lat":37.65445,"lon":-122.4120},
                       {"lat":37.6543,"lon":-122.4120}]}
        ]}"#;
        let input = tmp.join("bay-area.json");
        fs::write(&input, bytes)?;
        let path = super::package::cook_recipe(
            &input, 37.654, -122.412, OsmProfile::BayArea, true, false, false, false,
        )?;
        let root = eo_data::DataPaths::discover()?.repo_root;
        let package = Package::open(&root, &path)?;
        let source = package.osm.as_ref().context("missing OSM metadata")?;
        assert!(matches!(source.profile, OsmProfile::BayArea));
        assert_eq!(source.sha256, sha256_hex(bytes));
        assert!(source.neighborhood);

        let manifest: Value = serde_json::from_slice(&fs::read(&path)?)?;
        assert_eq!(manifest["version"], 2);
        assert_eq!(manifest["osm"]["profile"], "bay-area");
        let placements = manifest["placements"].as_array().unwrap();
        assert_eq!(placements.len(), 2);
        let catalog = Catalog::open(&path, source)?;
        let hex = |digest: [u8; 32]| digest.iter().map(|b| format!("{b:02x}")).collect::<String>();
        for (key, height, inferred, wall) in [
            (1, 6.4, true, "painted-stucco"),
            (2, 7.75, false, "wood-siding"),
        ] {
            let id = key.to_string();
            let record = catalog.city.records.iter().find(|r| r.key == id).unwrap();
            assert_eq!(record.id, format!("osm/way/{key}"));
            assert_eq!(record.height, height);
            assert_eq!(record.stories, 2.);
            assert_eq!(record.height_guessed, inferred);
            let built = catalog.build(&id)?;
            assert!(built.model.materials.iter().any(|m| {
                eo_kit::pipeline::base_material_name(&m.name) == wall
            }));
            assert!(!built.model.indices.is_empty());
            let collision = built.collision.context("missing producer collision")?;
            assert!(!collision.indices.is_empty());
            let row = placements.iter().find(|p| p["key"].as_u64() == Some(key)).unwrap();
            assert_eq!(row["sha256"], hex(generated_revision(&built.model)));
            assert_eq!(row["producer_sha256"], hex(collision.producer_revision));
        }
        Ok(())
    })();
    fs::remove_dir_all(tmp)?;
    result
}

#[test]
fn graded_roof_eligibility_precedes_osm_outline_inheritance() {
    let data = br#"{"elements":[
      {"type":"way","id":1,"tags":{"building":"apartments","building:levels":"13"},
       "geometry":[{"lat":0,"lon":0},{"lat":0,"lon":4},{"lat":4,"lon":4},{"lat":4,"lon":0},{"lat":0,"lon":0}]},
      {"type":"way","id":2,"tags":{"building:part":"yes"},
       "geometry":[{"lat":0,"lon":0},{"lat":0,"lon":2},{"lat":4,"lon":2},{"lat":4,"lon":0},{"lat":0,"lon":0}]},
      {"type":"way","id":3,"tags":{"building:part":"yes","building:levels":"2"},
       "geometry":[{"lat":0,"lon":2},{"lat":0,"lon":4},{"lat":4,"lon":4},{"lat":4,"lon":2},{"lat":0,"lon":2}]}
    ]}"#;
    let mut measured = vec![];
    let parts = osm_buildings::read_with_parts(data, |lat, lon| [lon, lat], |part| {
        if explicit_part_height(part) {
            measured.push(part.key);
        }
    }).unwrap();
    assert_eq!(measured, vec![3]);
    assert_eq!(parts.len(), 2);
    assert_eq!(parts[0].tag("building:levels"), "13");
}
