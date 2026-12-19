//! Local, versioned references to verified exterior assets. A region may
//! span arbitrary faces. Coordinates, never file order, determine ownership.
//! Do not open paths or URLs from an authored package.
use crate::{
    cache,
    glb::CookedModel,
    manifest::{AssetRef, load_blender_buildings},
};
use anyhow::{Context, Result, ensure};
use eo_data::planet::*;
use serde::Deserialize;
use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeMap, BTreeSet},
    io::Read,
    path::{Path, PathBuf},
    sync::Arc,
};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Manifest {
    version: u32,
    source: String,
    attribution: String,
    license: String,
    placements: Vec<Record>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Record {
    key: u64,
    building: String,
    sha256: String,
    lat: f64,
    lon: f64,
    offset_m: f64,
    yaw_deg: f64,
}

struct Site {
    id: ObjectId,
    anchor: GeoPos,
    basis: [[f64; 3]; 3],
    family: Arc<str>,
    asset: AssetRef,
}

pub struct Package {
    pub revision: [u8; 32],
    pub attribution: String,
    pub license: String,
    root: PathBuf,
    sites: BTreeMap<CellId, Vec<Site>>,
}

#[derive(Clone)]
pub struct Exterior {
    pub placement: Placement,
    pub model: Arc<CookedModel>,
}

impl Package {
    pub fn open(root: &Path, path: &Path) -> Result<Self> {
        let mut data = Vec::new();
        std::fs::File::open(path)?
            .take(1_048_577)
            .read_to_end(&mut data)?;
        ensure!(data.len() <= 1_048_576, "region manifest exceeds 1 MiB");
        let manifest: Manifest = serde_json::from_slice(&data)?;
        ensure!(manifest.version == 1, "unsupported region version");
        ensure!(
            !manifest.source.trim().is_empty()
                && manifest.source.len() <= 96
                && !manifest.license.trim().is_empty()
                && !manifest.attribution.trim().is_empty(),
            "source, license and attribution required"
        );
        let registry = load_blender_buildings(root)?;
        let source: Arc<str> = manifest.source.into();
        let mut keys = BTreeSet::new();
        let mut sites = BTreeMap::<CellId, Vec<Site>>::new();
        for row in manifest.placements {
            ensure!(keys.insert(row.key), "duplicate object key {}", row.key);
            let anchor = GeoPos::new(row.lat, row.lon, row.offset_m).context("invalid site")?;
            ensure!(
                row.offset_m.abs() <= 10000. && row.yaw_deg.is_finite(),
                "invalid transform"
            );
            let asset = &registry
                .iter()
                .find(|r| r.id == row.building && r.assets.exterior.sha256 == row.sha256)
                .context("unregistered exterior or stale digest")?
                .assets
                .exterior;
            let (s, c) = row.yaw_deg.to_radians().sin_cos();
            sites
                .entry(CellId::at(anchor, DETAIL_LEVEL).unwrap())
                .or_default()
                .push(Site {
                    id: ObjectId {
                        source: source.clone(),
                        key: row.key,
                    },
                    anchor,
                    basis: [[c, 0., s], [0., 1., 0.], [-s, 0., c]],
                    family: row.building.into(),
                    asset: asset.clone(),
                });
        }
        Ok(Self {
            revision: Sha256::digest(&data).into(),
            attribution: manifest.attribution,
            license: manifest.license,
            root: root.to_owned(),
            sites,
        })
    }

    pub fn members(&self, cell: CellId) -> impl Iterator<Item = &ObjectId> {
        self.sites.get(&cell).into_iter().flatten().map(|s| &s.id)
    }

    /// Called on the stream worker. Only load models for current leaves,
    /// sharing verified resources across placements and adjacent generations.
    pub fn resolve(
        &self,
        stream: &Stream,
        previous: &[Exterior],
        cache_dir: Option<&Path>,
    ) -> Result<Vec<Exterior>> {
        let mut out = Vec::<Exterior>::new();
        let mut indices = 0usize;
        for site in stream
            .patches()
            .keys()
            .filter_map(|id| self.sites.get(id))
            .flatten()
        {
            let p = site.anchor;
            let grade = stream
                .detail_surface(p)
                .and_then(Ecef::geodetic)
                .context("missing grade")?;
            let anchor = GeoPos::new(p.lat(), p.lon(), grade.height() + p.height())
                .context("site height")?;
            let mut revision = [0; 32];
            for (dst, pair) in revision
                .iter_mut()
                .zip(site.asset.sha256.as_bytes().chunks_exact(2))
            {
                *dst = u8::from_str_radix(std::str::from_utf8(pair)?, 16)?;
            }
            let model = match previous
                .iter()
                .chain(&out)
                .find(|e| e.placement.resource.revision == revision)
            {
                Some(old) => old.model.clone(),
                None => Arc::new(cache::load_model(&self.root, cache_dir, &site.asset)?.0),
            };
            indices += model.indices.len();
            ensure!(
                indices <= 3_000_000 && out.len() < 256,
                "region exceeds resident exterior budget"
            );
            out.push(Exterior {
                placement: Placement {
                    object: site.id.clone(),
                    resource: Resource {
                        family: site.family.clone(),
                        revision,
                    },
                    survey: None,
                    anchor,
                    basis: site.basis,
                    local_bounds: Bounds {
                        min: model.min.map(f64::from),
                        max: model.max.map(f64::from),
                    },
                },
                model,
            });
        }
        Ok(out)
    }
}
