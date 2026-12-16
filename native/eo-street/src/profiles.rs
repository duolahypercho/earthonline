//! Local, opt-in SF street survey. The offline join writes one file per
//! group of tiles. Look up a segment in its original (unscaled) first cell.
use crate::{
    Layer, StreetWorld, TileMesh,
    city::Segment,
    mesh,
    tile_cache::{HeapBytes, TileCache},
};
use serde::Deserialize;
use std::{
    collections::HashMap,
    path::PathBuf,
    sync::{Arc, OnceLock},
};

pub const CONCRETE_ROAD_MARK: u32 = 0xc9;
// Same sRGB tint as the native concrete deck (#92918a).
const CONCRETE_RGB: u32 = 0x8a9192;

/// One reserved colour byte per paving substrate. Keep the mesh independent
/// of the GPU's array order. The road's tagged surface never labels the
/// adjacent kerb, sidewalk, utility lids or junction pad.
pub const FIRST_SCAN_MARK: u32 = 0xd0;
pub const STREET_SCANS: [&str; 8] = [
    "patterned_concrete_pavers",
    "herringbone_pavement",
    "red_bricks_04",
    "cobblestone_floor_08",
    "gravel_floor_03",
    "park_dirt",
    "coast_sand_04",
    "Planks010",
];

pub fn surface_mark(surface: &str) -> Option<u32> {
    use eo_streetscape::paving_material::{PavingMaterial as P, parse_osm_surface};
    let id = match surface {
        "asphalt" | "paved" | "" => return None,
        "sand" => 6,
        "wood" | "wooden_planks" => 7,
        // These coarse tags tell us nothing about the actual substrate.
        "unpaved" | "woodchips" | "dirt;sand" | "concrete;asphalt" => return None,
        _ => match parse_osm_surface(surface, None)? {
            P::ConcreteBroom | P::ConcreteCommercial => return Some(CONCRETE_ROAD_MARK),
            P::ConcretePavers => 0,
            P::BrickHerringbone => 1,
            P::BrickRunningBond => 2,
            P::GraniteSett | P::Cobblestone => 3,
            P::Gravel => 4,
            P::Compacted => 5,
            _ => return None,
        },
    };
    Some(FIRST_SCAN_MARK + id)
}

#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq)]
pub enum StreetType {
    #[serde(rename = "Downtown Commercial")]
    DowntownCommercial,
    #[serde(rename = "Commercial Throughway")]
    CommercialThroughway,
    #[serde(rename = "Neighborhood Commercial")]
    NeighborhoodCommercial,
    #[serde(rename = "Downtown Residential")]
    DowntownResidential,
    #[serde(rename = "Residential Throughway")]
    ResidentialThroughway,
    #[serde(rename = "Neighborhood Residential")]
    NeighborhoodResidential,
    Industrial,
    #[serde(rename = "Mixed-use")]
    MixedUse,
    #[serde(rename = "Park Interior")]
    ParkInterior,
    Alley,
    Paseo,
    Parkway,
    #[serde(rename = "Park Edge")]
    ParkEdge,
    #[serde(rename = "Multi-way Boulevard")]
    MultiWayBoulevard,
    #[serde(rename = "Ceremonial/Civic")]
    Civic,
    #[serde(rename = "Shared Public Way")]
    SharedPublicWay,
}

#[derive(Clone, Copy, Debug, Deserialize, PartialEq)]
#[serde(rename_all = "lowercase")]
pub(crate) enum Issue {
    Pavement,
    Settled,
    Lifted,
}

#[derive(Clone, Copy, Debug, Deserialize)]
pub(crate) struct Report {
    pub kind: Issue,
    pub x: f32,
    pub z: f32,
}

#[derive(Debug, Deserialize)]
pub struct Profile {
    pub cnn: Option<u32>,
    pub kind: Option<StreetType>,
    pub special: Option<StreetType>,
    pub surface: Option<String>,
    pub pci: Option<u8>,
    #[serde(default)]
    reports: Vec<Report>,
}

impl Profile {
    // A generic 311 road complaint is a candidate for the wear preview
    // only. Never infer asphalt from road use or damage from a low PCI.
    fn eligible(&self, report: Report, brick: bool) -> bool {
        if self.kind.is_none()
            || self.kind == Some(StreetType::Paseo)
            || self.special == Some(StreetType::SharedPublicWay)
        {
            return false;
        }
        match report.kind {
            Issue::Pavement => self.surface.as_deref() == Some("asphalt"),
            Issue::Settled | Issue::Lifted => !brick && self.special != Some(StreetType::Civic),
        }
    }
}

#[derive(Default, Deserialize)]
struct Cell(HashMap<String, ArcRecord>);

#[derive(Deserialize)]
#[serde(from = "Profile")]
struct ArcRecord(Arc<Profile>);
impl From<Profile> for ArcRecord {
    fn from(value: Profile) -> Self {
        Self(Arc::new(value))
    }
}

impl HeapBytes for Cell {
    fn heap_bytes(&self) -> usize {
        self.0.capacity() * std::mem::size_of::<(String, ArcRecord)>()
            + self
                .0
                .iter()
                .map(|(key, p)| {
                    key.capacity()
                        + std::mem::size_of::<Profile>()
                        + p.0.surface.as_ref().map_or(0, String::capacity)
                        + crate::tile_cache::vec_bytes(&p.0.reports)
                })
                .sum::<usize>()
            + std::mem::size_of::<Self>()
    }
}

fn directory() -> Option<&'static PathBuf> {
    static PATH: OnceLock<Option<PathBuf>> = OnceLock::new();
    PATH.get_or_init(|| {
        let root = eo_data::native_cache_dir().join("sf-street-profiles");
        let version = std::fs::read_to_string(root.join("current")).unwrap_or_default();
        if version.len()!=64 || !version.bytes().all(|c| c.is_ascii_hexdigit()) || !root.join(&version).join("profiles.NOTICE.txt").is_file() {
            eprintln!("SF street profiles unavailable. Run scripts/world-data/build-sf-street-profiles.py. No local defects placed.");
            return None;
        }
        Some(root.join(version))
    }).as_ref()
}

pub fn get(segment: &Segment) -> Option<Arc<Profile>> {
    if !crate::options::sf_street_profiles() || segment.separated {
        return None;
    }
    let key = segment.key.as_ref()?;
    let dir = directory()?;
    let size = 4.0 * crate::STREET_TILE_M * eo_data::groundscale::scale();
    let [x, z] = segment.points.first()?.map(|v| (v / size).floor() as i32);
    static CACHE: OnceLock<TileCache<Arc<Cell>>> = OnceLock::new();
    let cache = CACHE.get_or_init(|| TileCache::new(4 * 1024 * 1024));
    let cell = cache.get((x, z)).unwrap_or_else(|| {
        let file = dir.join(format!("{x}_{z}.json"));
        let cell = std::fs::read(&file)
            .ok()
            .and_then(|b| {
                serde_json::from_slice(&b)
                    .map_err(|err| eprintln!("Invalid SF profiles {}: {err}", file.display()))
                    .ok()
            })
            .unwrap_or_default();
        cache.insert((x, z), Arc::new(cell))
    });
    cell.0.get(key).map(|p| p.0.clone())
}

impl StreetWorld {
    pub(crate) fn profile_span(
        &self,
        m: &mut TileMesh,
        ei: usize,
        i: usize,
        first: usize,
        base: usize,
    ) {
        let e = &self.plan.entries[ei];
        let segments = &self.city.segments;
        // A short merged run can cross a material or class boundary.
        let pick = if e.pieces.len() < 2 {
            e.road
        } else {
            let pair = &self.geoms[ei].stations[i..=i + 1];
            let x = (pair[0].x + pair[1].x) * 0.5;
            let z = (pair[0].z + pair[1].z) * 0.5;
            let distance = |idx: usize| {
                segments[idx]
                    .points
                    .windows(2)
                    .map(|p| {
                        let [a, b] = p[0];
                        let (dx, dz) = (p[1][0] - a, p[1][1] - b);
                        let t = (((x - a) * dx + (z - b) * dz)
                            / (dx * dx + dz * dz).max(f64::EPSILON))
                        .clamp(0., 1.);
                        (x - a - t * dx).powi(2) + (z - b - t * dz).powi(2)
                    })
                    .fold(f64::INFINITY, f64::min)
            };
            *e.pieces
                .iter()
                .min_by(|&&a, &&b| distance(a).total_cmp(&distance(b)))
                .unwrap()
        };
        let Some(p) = get(&segments[pick]) else {
            return;
        };
        if let Some(mark) = p.surface.as_deref().and_then(surface_mark) {
            let reserved = [mesh::gutter_rgb(), mesh::pad_rgb()];
            for t in first..m.layers.len() {
                if m.layers[t] != Layer::Carriageway {
                    continue;
                }
                let tri = &m.indices[t * 3..t * 3 + 3];
                if tri
                    .iter()
                    .any(|&v| reserved.contains(&(m.colors[v as usize] & 0xffffff)))
                {
                    continue;
                }
                for &v in tri {
                    let color = &mut m.colors[v as usize];
                    let rgb = if mark == CONCRETE_ROAD_MARK {
                        CONCRETE_RGB
                    } else {
                        *color & 0xffffff
                    };
                    *color = (mark << 24) | rgb;
                }
            }
        }
        if crate::options::pavement_distress() && !p.reports.is_empty() {
            let scale = eo_data::groundscale::scale() as f32;
            for &report in &p.reports {
                if !p.eligible(report, self.brick_walk(ei)) {
                    continue;
                }
                let r = Report {
                    x: report.x * scale,
                    z: report.z * scale,
                    ..report
                };
                let verts = &m.positions[base..];
                if !verts.iter().all(|v| v[0] < r.x)
                    && !verts.iter().all(|v| v[0] > r.x)
                    && !verts.iter().all(|v| v[2] < r.z)
                    && !verts.iter().all(|v| v[2] > r.z)
                {
                    m.reports.push((base..m.positions.len(), r));
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sf_profiles_separate_use_overlay_material_and_condition() {
        let cell: Cell = serde_json::from_str(r#"{
            "linden":{"kind":"Alley","special":"Shared Public Way","surface":"asphalt","pci":32},
            "path":{"kind":"Paseo","surface":"asphalt"},
            "quay":{"kind":"Industrial","surface":"concrete"},
            "market":{"kind":"Downtown Commercial","special":"Ceremonial/Civic","surface":"asphalt"},
            "block":{"kind":"Neighborhood Residential","surface":"asphalt","pci":90},
            "unknown":{"kind":"Alley","pci":0}
        }"#).unwrap();
        let road = Report {
            kind: Issue::Pavement,
            x: 0.,
            z: 0.,
        };
        let walk = Report {
            kind: Issue::Lifted,
            ..road
        };
        for key in ["linden", "path", "quay", "unknown"] {
            assert!(!cell.0[key].0.eligible(road, false));
        }
        let block = &cell.0["block"].0;
        assert!(block.eligible(road, false));
        assert!(block.reports.is_empty());
        assert!(block.eligible(walk, false));
        assert!(!block.eligible(walk, true));
        assert!(!cell.0["market"].0.eligible(walk, false));
    }
}
