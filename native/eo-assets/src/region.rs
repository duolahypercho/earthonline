//! Local, versioned references to verified exterior assets. A region may
//! span arbitrary faces. Coordinates, never file order, determine ownership.
//! Do not open paths or URLs from an authored package.
mod foundation;
use crate::{
    cache,
    glb::CookedModel,
    manifest::{AssetRef, load_blender_buildings},
};
use anyhow::{Context, Result, ensure};
use eo_data::planet::*;
pub use foundation::foundation_height;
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
    osm: Option<OsmSource>,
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
    producer_sha256: Option<String>,
}

/// Version 2 presets are explicit. Unknown names must not fall back to a
/// different city's geometry, even during an offline cook.
#[derive(Clone, Copy, Deserialize, serde::Serialize)]
#[serde(rename_all = "lowercase")]
pub enum OsmProfile {
    Berlin,
    Canberra,
    #[serde(rename = "bay-area")]
    BayArea,
}

/// Only a sibling OSM JSON extract can supply records. Never read a path
/// from a package. The origin is the original survey tangent frame.
#[derive(Deserialize, serde::Serialize)]
#[serde(deny_unknown_fields)]
pub struct OsmSource {
    pub lat: f64,
    pub lon: f64,
    pub sha256: String,
    pub profile: OsmProfile,
    /// Optional producer recipe. Never infer this from the active game.
    #[serde(default, skip_serializing_if = "is_false")]
    pub neighborhood: bool,
    /// Offline survey-frame Y limits of the actual terrain anchors (mm).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub graded_roofs: Option<BTreeMap<u64, [i32; 2]>>,
    /// Retain mapped linear footways from the same pinned OSM extract.
    #[serde(default, skip_serializing_if = "is_false")]
    pub footways: bool,
    /// Optional pin for the armless four-seat wood bench from surveyed nodes.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub furniture_sha256: Option<String>,
}

fn is_false(value: &bool) -> bool {
    !*value
}

impl OsmSource {
    fn check_anchor(&self, key: u64, anchor: GeoPos) -> Result<()> {
        if let Some(bounds) = &self.graded_roofs {
            let &[lo, hi] = bounds.get(&key).context("missing grade pin")?;
            let y = self.frame()?.local(anchor.ecef())[1] * 1000.;
            ensure!(f64::from(lo) <= y && y <= f64::from(hi),
                "site {key} outside graded roof interval, recook the region");
        }
        Ok(())
    }

    pub fn frame(&self) -> Result<LocalFrame> {
        Ok(LocalFrame::at(
            GeoPos::new(self.lat, self.lon, 0.).context("OSM origin")?,
        ))
    }
}

fn digest(hex: &str) -> Result<[u8; 32]> {
    ensure!(
        hex.len() == 64 && hex.bytes().all(|b| b.is_ascii_hexdigit()),
        "invalid resource digest"
    );
    let mut value = [0; 32];
    for (i, byte) in value.iter_mut().enumerate() {
        *byte = u8::from_str_radix(&hex[i * 2..i * 2 + 2], 16)?;
    }
    Ok(value)
}

struct Site {
    id: ObjectId,
    anchor: GeoPos,
    basis: [[f64; 3]; 3],
    family: Arc<str>,
    asset: Option<AssetRef>,
    revision: [u8; 32],
    producer: Option<[u8; 32]>,
}

pub struct Package {
    pub osm: Option<OsmSource>,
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
    foundation: Option<Arc<foundation::Foundation>>,
    // None retains the v1 and original v2 all-triangles collision contract.
    pub collision: Option<Arc<GeneratedCollision>>,
}

impl Exterior {
    /// Place a rigid kit resource without fitting a building foundation.
    pub fn rigid(placement: Placement, model: Arc<CookedModel>, collision: Arc<GeneratedCollision>) -> Self {
        Self { placement, model, collision: Some(collision), foundation: None }
    }
}

/// The producer's revision includes part identity and collision eligibility.
/// The v2 placement still pins the exact final render model independently.
pub struct GeneratedCollision {
    pub producer_revision: [u8; 32],
    pub origin: [f64; 3],
    pub indices: Box<[u32]>,
    /// Original kit sRGB paint per non-empty group, in CookedPart order.
    /// Like collision eligibility, it is covered by the producer digest.
    pub kit_paint: Box<[u32]>,
}

pub struct Generated {
    pub model: CookedModel,
    pub collision: Option<Arc<GeneratedCollision>>,
}

impl Package {
    pub fn open(root: &Path, path: &Path) -> Result<Self> {
        let mut data = Vec::new();
        std::fs::File::open(path)?
            .take(1_048_577)
            .read_to_end(&mut data)?;
        ensure!(data.len() <= 1_048_576, "region manifest exceeds 1 MiB");
        let manifest: Manifest = serde_json::from_slice(&data)?;
        ensure!(
            matches!(manifest.version, 1 | 2),
            "unsupported region version"
        );
        ensure!(
            !manifest.source.trim().is_empty()
                && manifest.source.len() <= 96
                && !manifest.license.trim().is_empty()
                && !manifest.attribution.trim().is_empty(),
            "source, license and attribution required"
        );
        let survey = manifest.osm.as_ref().map(OsmSource::frame).transpose()?;
        if let Some(meta) = &manifest.osm {
            ensure!(
                manifest.version == 2
                    && manifest.source == "osm/way"
                    && (1..=256).contains(&manifest.placements.len()),
                "unsupported OSM package"
            );
            digest(&meta.sha256)?;
            if let Some(bounds) = &meta.graded_roofs {
                ensure!(meta.neighborhood && bounds.len() == manifest.placements.len()
                    && manifest.placements.iter().all(|r| bounds.get(&r.key).is_some_and(|[l,h]| l <= h)),
                    "invalid graded roof package");
            }
            if let Some(pin) = &meta.furniture_sha256 {
                digest(pin)?;
            }
        }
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
            let revision = digest(&row.sha256)?;
            let producer = row.producer_sha256.as_deref().map(digest).transpose()?;
            if let Some(frame) = survey {
                // Tangent x/z alone also match a second point on the far
                // side of Earth. Check the full chord before indexing a site.
                ensure!(
                    frame.world([0.; 3]).distance(anchor.ecef()) <= 2000.001,
                    "OSM site outside the 2 km package frame"
                );
                ensure!(
                    row.building == format!("kit:{}", row.key)
                        && producer.is_some()
                        && row.offset_m == 0.
                        && row.yaw_deg == 0.,
                    "unbound OSM site"
                );
            }
            let asset = if manifest.version == 2
                && let Some(key) = row.building.strip_prefix("kit:")
            {
                ensure!(!key.is_empty() && key.len() <= 128, "missing kit record");
                None
            } else {
                Some(
                    registry
                        .iter()
                        .find(|r| r.id == row.building && r.assets.exterior.sha256 == row.sha256)
                        .context("unregistered exterior or stale digest")?
                        .assets
                        .exterior
                        .clone(),
                )
            };
            ensure!(
                producer.is_none() || asset.is_none(),
                "producer pin requires kit"
            );
            let (s, c) = row.yaw_deg.to_radians().sin_cos();
            let mut basis = [[c, 0., s], [0., 1., 0.], [-s, 0., c]];
            if let Some(frame) = survey {
                basis = basis.map(|v| frame.rotate_into(LocalFrame::at(anchor), v));
            }
            sites
                .entry(CellId::at(anchor, DETAIL_LEVEL).unwrap())
                .or_default()
                .push(Site {
                    id: ObjectId {
                        source: source.clone(),
                        key: row.key,
                    },
                    anchor,
                    basis,
                    producer,
                    family: row.building.into(),
                    asset,
                    revision,
                });
        }
        Ok(Self {
            revision: Sha256::digest(&data).into(),
            osm: manifest.osm,
            attribution: manifest.attribution,
            license: manifest.license,
            root: root.to_owned(),
            sites,
        })
    }

    pub fn members(&self, cell: CellId) -> impl Iterator<Item = &ObjectId> {
        self.sites.get(&cell).into_iter().flatten().map(|s| &s.id)
    }

    /// Verified manifest metadata for routing before a survey or mesh is loaded.
    pub fn site_index(&self) -> impl Iterator<Item = (CellId, &ObjectId, GeoPos)> {
        self.sites
            .iter()
            .flat_map(|(&owner, sites)| sites.iter().map(move |s| (owner, &s.id, s.anchor)))
    }

    /// Called on the stream worker. Only load models for current leaves,
    /// sharing verified resources across placements and adjacent generations.
    pub fn resolve(
        &self,
        stream: &Stream,
        previous: &[Exterior],
        cache_dir: Option<&Path>,
    ) -> Result<Vec<Exterior>> {
        self.resolve_with(stream, previous, cache_dir, |_| {
            anyhow::bail!("kit producer required")
        })
    }

    pub fn needs_kit(&self) -> bool {
        self.sites.values().flatten().any(|s| s.asset.is_none())
    }

    /// A v2 kit record resolves through the application's native building
    /// planner. No authored package can supply a path, parser or executable.
    pub fn resolve_with(
        &self,
        stream: &Stream,
        previous: &[Exterior],
        cache_dir: Option<&Path>,
        mut kit: impl FnMut(&str) -> Result<CookedModel>,
    ) -> Result<Vec<Exterior>> {
        self.resolve_generated(stream, previous, cache_dir, |key, _| {
            Ok(Generated {
                model: kit(key)?,
                collision: None,
            })
        })
    }

    pub fn resolve_generated(
        &self,
        stream: &Stream,
        previous: &[Exterior],
        cache_dir: Option<&Path>,
        mut kit: impl FnMut(&str, [u8; 32]) -> Result<Generated>,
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
            // Recheck even for retained models. A different terrain layer or
            // stitch can change this placement without changing the model.
            if let Some(meta) = &self.osm {
                meta.check_anchor(site.id.key, anchor)?;
            }
            let revision = site.revision;
            let (model, collision) = match previous.iter().chain(&out).find(|e| {
                e.placement.resource.revision == revision
                    && e.placement.resource.family == site.family
                    && site.producer.is_none_or(|pin| {
                        e.collision
                            .as_ref()
                            .is_some_and(|c| c.producer_revision == pin)
                    })
            }) {
                Some(old) => (old.model.clone(), old.collision.clone()),
                None => match &site.asset {
                    Some(asset) => (
                        Arc::new(cache::load_model(&self.root, cache_dir, asset)?.0),
                        None,
                    ),
                    None => {
                        let key = site.family.strip_prefix("kit:").context("kit family")?;
                        let Generated { model, collision } = kit(key, revision)?;
                        let actual = generated_revision(&model);
                        let hex = |pin: [u8; 32]| crate::interiors::hex_lower(&pin);
                        ensure!(
                            actual == revision,
                            "stale generated geometry for {key}, cooked {}, expected {}, \
                             producer {:?}, expected {:?}, {} vertices, {} triangles, materials {:?}",
                            hex(actual),
                            hex(revision),
                            collision.as_ref().map(|c| hex(c.producer_revision)),
                            site.producer.map(hex),
                            model.positions.len(),
                            model.indices.len() / 3,
                            model.materials.iter().map(|m| &m.name).collect::<Vec<_>>(),
                        );
                        (Arc::new(model), collision)
                    }
                },
            };
            if let Some(pin) = site.producer {
                let data = collision.as_ref().context("missing producer collision")?;
                ensure!(data.producer_revision == pin, "stale producer revision");
                if let Some(meta) = &self.osm {
                    let [x, _, z] = meta.frame()?.local(p.ecef());
                    ensure!(
                        (x - data.origin[0]).hypot(z - data.origin[2]) < 0.001,
                        "OSM site moved"
                    );
                }
            }
            indices += model.indices.len();
            ensure!(
                indices <= 3_000_000 && out.len() < 256,
                "region exceeds resident exterior budget"
            );
            out.push(Exterior {
                foundation: None,
                collision,
                placement: Placement {
                    object: site.id.clone(),
                    resource: Resource {
                        family: site.family.clone(),
                        revision,
                    },
                    survey: self.osm.as_ref().map(|_| p),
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

/// Pin the deterministic native cache payload, including all part ranges,
/// material names, colours, positions, normals and indices.
pub fn generated_revision(model: &CookedModel) -> [u8; 32] {
    Sha256::digest(cache::encode(model)).into()
}

#[test]
fn osm_profile_names_remain_explicit() {
    for (name, profile) in [
        ("berlin", OsmProfile::Berlin),
        ("canberra", OsmProfile::Canberra),
        ("bay-area", OsmProfile::BayArea),
    ] {
        let value = serde_json::Value::String(name.into());
        assert_eq!(serde_json::to_value(profile).unwrap(), value);
        let parsed = serde_json::from_value::<OsmProfile>(value.clone()).unwrap();
        assert_eq!(serde_json::to_value(parsed).unwrap(), value);
    }
    for unknown in ["bay_area", "unknown", ""] {
        assert!(serde_json::from_value::<OsmProfile>(unknown.into()).is_err());
    }
}

#[test]
fn graded_roof_guard_uses_survey_y_and_rejects_stale_terrain() {
    let mut source: OsmSource = serde_json::from_value(serde_json::json!({
        "lat":52.52, "lon":13.4055, "sha256":"", "profile":"berlin", "neighborhood":true,
        "graded_roofs":{"8":[29998, 30002]}
    })).unwrap();
    let at = |h| GeoPos::new(source.lat, source.lon, h).unwrap();
    let moved = at(30.56);
    assert!(source.check_anchor(8, at(30.)).is_ok());
    assert!(source.check_anchor(8, moved).is_err());
    assert!(source.check_anchor(9, at(30.)).is_err());
    source.graded_roofs = None;
    assert!(source.check_anchor(8, moved).is_ok());
}
