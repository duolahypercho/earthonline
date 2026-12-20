//! Read the local OSM map paired with a v2 package. Only records and the
//! neighbourhood index persist here. The stream owns mesh residency.
use super::model::ModelCook;
use anyhow::{Context, Result, ensure};
use eo_assets::region::{Generated, OsmProfile, OsmSource};
use eo_data::{osm_buildings, planet::GeoPos};
use eo_kit::{
    city::KitCity,
    pcg,
    pipeline::KitWorld,
    street::{OcclusionIndex, StreetIndex},
};
use std::{collections::HashSet, fs::File, io::Read, path::Path};

pub(super) struct Catalog {
    city: KitCity,
    models: ModelCook,
    elevated: HashSet<u64>,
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

impl Catalog {
    pub(super) fn open(path: &Path, meta: &OsmSource) -> Result<Self> {
        let mut bytes = Vec::new();
        source_file(path)?.take(LIMIT + 1).read_to_end(&mut bytes)?;
        ensure!(
            bytes.len() <= LIMIT as usize && eo_assets::glb::sha256_hex(&bytes) == meta.sha256,
            "OSM source size or digest mismatch"
        );
        let frame = meta.frame()?;
        // Inference for missing tags only. The campus sample shares the
        // existing low-rise priors. Keep this out of the kit producer hash.
        let profile = match meta.profile {
            OsmProfile::Berlin => pcg::BERLIN,
            OsmProfile::Canberra => pcg::Profile {
                name: "Canberra",
                wall: "brick-running-bond",
                facade_rule: "Window+",
                ..pcg::SAN_FRANCISCO
            },
        };
        let features = osm_buildings::read(&bytes, |lat, lon| {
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
        let world = KitWorld {
            streets: StreetIndex::build([]),
            occlusion: OcclusionIndex::build(
                records
                    .iter()
                    .enumerate()
                    .map(|(i, r)| (i as u32, r.polygon.clone(), r.height)),
            ),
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
        })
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
