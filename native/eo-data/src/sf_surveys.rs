//! Single-owner loader bundle for San Francisco street, bikeway, parking,
//! garage, surface-lot, stop-control, and turn-restriction datasets under
//! `public/data/sf/` and `native/eo-data/data/`.
//!
//! Reuses the crate's existing decoders (`SimSource`, `Bikeways`,
//! `StreetSurvey`, `ParkingCensus`, `TrafficStop`, `TrafficTurn`) and adds
//! typed parsers for `sf-parking-osm.json.gz`, `sf-garages.json.gz`, and
//! `sf-lots-parks.json.gz` so downstream crates (`eo-streetscape`, `eo-street`)
//! never duplicate SF survey ingestion.

use std::collections::HashMap;

use anyhow::{Context, Result, bail};

use crate::bikeways::{self, Bikeways};
use crate::parking_census::{self, ParkingCensus};
use crate::sim_source::{SimSource, TrafficStop, TrafficTurn};
use crate::street_survey::{self, StreetSurvey};
use crate::{DataPaths, read_maybe_gzip};

pub const SF_PARKING_OSM_FILE: &str = "sf-parking-osm.json.gz";
pub const SF_PARKING_OSM_VERSION: &str = "sf-parking-osm-v1";
pub const SF_GARAGES_FILE: &str = "sf-garages.json.gz";
pub const SF_LOTS_PARKS_FILE: &str = "sf-lots-parks.json.gz";

/// OSM kerbside parking permission status for one side of a way in `sf-parking-osm.json.gz`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum OsmParkingStatus {
    /// Mapped as no parking (`0`).
    #[default]
    NoParking,
    /// Cars park along this kerb (`1`).
    Allowed,
    /// Mapped separately as a street-side/off-street facility (`-1`).
    Separate,
}

/// OSM kerbside parking stall orientation (`fields.orientation`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum OsmParkingOrientation {
    #[default]
    Unknown,
    Parallel,
    Diagonal,
    Perpendicular,
}

impl OsmParkingOrientation {
    fn from_index(i: i64) -> Self {
        match i {
            1 => Self::Parallel,
            2 => Self::Diagonal,
            3 => Self::Perpendicular,
            _ => Self::Unknown,
        }
    }
}

/// OSM kerbside parking lateral position (`fields.position`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum OsmParkingPosition {
    #[default]
    Unknown,
    Lane,
    StreetSide,
    OnKerb,
    HalfOnKerb,
    Shoulder,
    Separate,
}

impl OsmParkingPosition {
    fn from_index(i: i64) -> Self {
        match i {
            1 => Self::Lane,
            2 => Self::StreetSide,
            3 => Self::OnKerb,
            4 => Self::HalfOnKerb,
            5 => Self::Shoulder,
            6 => Self::Separate,
            _ => Self::Unknown,
        }
    }
}

/// One side (`left` or `right` relative to way direction) of an OSM street parking record.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SfParkingOsmSide {
    pub status: OsmParkingStatus,
    pub orientation: OsmParkingOrientation,
    pub position: OsmParkingPosition,
    pub restriction: String,
    pub fee: String,
    pub maxstay: String,
}

/// One street way's OSM kerbside parking tags from `sf-parking-osm.json.gz`.
#[derive(Clone, Debug, PartialEq)]
pub struct SfParkingOsmStreet {
    pub way_id: String,
    pub highway: String,
    pub left: Option<SfParkingOsmSide>,
    pub right: Option<SfParkingOsmSide>,
    pub line: Vec<[f64; 2]>,
}

/// One individual mapped parking stall from `sf-parking-osm.json.gz`.
#[derive(Clone, Debug, PartialEq)]
pub struct SfParkingOsmStall {
    pub kind: String,
    pub capacity: Option<u32>,
    pub access: String,
    pub points: Vec<[f64; 2]>,
}

/// One OSM parking entrance node from `sf-parking-osm.json.gz`.
#[derive(Clone, Debug, PartialEq)]
pub struct SfParkingOsmEntrance {
    pub at: [f64; 2],
    pub kind: String,
    pub access: String,
}

/// One OSM parking point amenity from `sf-parking-osm.json.gz`.
#[derive(Clone, Debug, PartialEq)]
pub struct SfParkingOsmPoint {
    pub at: [f64; 2],
    pub kind: String,
    pub capacity: Option<u32>,
    pub access: String,
    pub fee: String,
}

/// One OSM parking garage building outline from `sf-parking-osm.json.gz`.
#[derive(Clone, Debug, PartialEq)]
pub struct SfParkingOsmGarageOutline {
    pub way_id: String,
    pub levels: Option<u32>,
    pub outline: Vec<[f64; 2]>,
}

/// Decoded contents of `public/data/sf/sf-parking-osm.json.gz` with O(1) lookup by OSM way ID.
#[derive(Clone, Debug)]
pub struct SfParkingOsm {
    pub streets: Vec<SfParkingOsmStreet>,
    pub stalls: Vec<SfParkingOsmStall>,
    pub entrances: Vec<SfParkingOsmEntrance>,
    pub points: Vec<SfParkingOsmPoint>,
    pub garage_outlines: Vec<SfParkingOsmGarageOutline>,
    by_way: HashMap<String, usize>,
}

impl SfParkingOsm {
    /// Load `public/data/sf/sf-parking-osm.json.gz` on the active groundscale.
    pub fn load(paths: &DataPaths) -> Result<Self> {
        Self::load_scaled(paths, crate::groundscale::scale())
    }

    /// Load `public/data/sf/sf-parking-osm.json.gz` scaling coordinates by `ground_scale`.
    pub fn load_scaled(paths: &DataPaths, ground_scale: f64) -> Result<Self> {
        let p = paths.sf(SF_PARKING_OSM_FILE);
        let bytes = read_maybe_gzip(&p)?;
        Self::parse(&bytes, ground_scale).with_context(|| format!("parsing {}", p.display()))
    }

    /// Parse raw JSON bytes of `sf-parking-osm.json.gz`.
    pub fn parse(bytes: &[u8], ground_scale: f64) -> Result<Self> {
        let v: serde_json::Value = serde_json::from_slice(bytes)?;
        if v["version"].as_str() != Some(SF_PARKING_OSM_VERSION) {
            bail!(
                "sf-parking-osm: version {:?}, expected {SF_PARKING_OSM_VERSION}",
                v["version"]
            );
        }

        let parse_side = |s: &serde_json::Value| -> Option<SfParkingOsmSide> {
            let arr = s.as_array()?;
            let status = match arr.first().and_then(|x| x.as_i64())? {
                1 => OsmParkingStatus::Allowed,
                -1 => OsmParkingStatus::Separate,
                _ => OsmParkingStatus::NoParking,
            };
            let orientation =
                OsmParkingOrientation::from_index(arr.get(1).and_then(|x| x.as_i64()).unwrap_or(0));
            let position =
                OsmParkingPosition::from_index(arr.get(2).and_then(|x| x.as_i64()).unwrap_or(0));
            let restriction = arr.get(3).and_then(|x| x.as_str()).unwrap_or("").to_string();
            let fee = arr.get(4).and_then(|x| x.as_str()).unwrap_or("").to_string();
            let maxstay = arr.get(5).and_then(|x| x.as_str()).unwrap_or("").to_string();
            Some(SfParkingOsmSide {
                status,
                orientation,
                position,
                restriction,
                fee,
                maxstay,
            })
        };

        let parse_flat = |a: &serde_json::Value| -> Vec<[f64; 2]> {
            let flat: Vec<f64> = a
                .as_array()
                .map(|arr| arr.iter().filter_map(|x| x.as_f64()).collect())
                .unwrap_or_default();
            flat.chunks_exact(2)
                .map(|c| [c[0] * ground_scale, c[1] * ground_scale])
                .collect()
        };

        let id_str = |x: &serde_json::Value| -> Option<String> {
            if let Some(n) = x.as_u64() {
                Some(n.to_string())
            } else if let Some(s) = x.as_str() {
                (!s.is_empty()).then(|| s.to_string())
            } else {
                x.as_f64().map(|f| (f as u64).to_string())
            }
        };

        let mut streets = Vec::new();
        let mut by_way = HashMap::new();
        for r in v["streets"].as_array().into_iter().flatten() {
            let Some(arr) = r.as_array() else { continue };
            let Some(way_id) = arr.first().and_then(id_str) else { continue };
            let highway = arr.get(1).and_then(|x| x.as_str()).unwrap_or("").to_string();
            let left = arr.get(2).and_then(parse_side);
            let right = arr.get(3).and_then(parse_side);
            let line = arr.get(4).map(parse_flat).unwrap_or_default();
            let idx = streets.len();
            by_way.entry(way_id.clone()).or_insert(idx);
            streets.push(SfParkingOsmStreet {
                way_id,
                highway,
                left,
                right,
                line,
            });
        }

        let mut stalls = Vec::new();
        for r in v["stalls"].as_array().into_iter().flatten() {
            let Some(arr) = r.as_array() else { continue };
            let kind = arr.first().and_then(|x| x.as_str()).unwrap_or("").to_string();
            let capacity = arr
                .get(1)
                .and_then(|x| x.as_i64())
                .filter(|&c| c > 0)
                .map(|c| c as u32);
            let access = arr.get(2).and_then(|x| x.as_str()).unwrap_or("").to_string();
            let points = arr.get(3).map(parse_flat).unwrap_or_default();
            if !points.is_empty() {
                stalls.push(SfParkingOsmStall {
                    kind,
                    capacity,
                    access,
                    points,
                });
            }
        }

        let mut entrances = Vec::new();
        for r in v["entrances"].as_array().into_iter().flatten() {
            let Some(arr) = r.as_array() else { continue };
            let (Some(x), Some(z)) = (
                arr.first().and_then(|v| v.as_f64()),
                arr.get(1).and_then(|v| v.as_f64()),
            ) else {
                continue;
            };
            entrances.push(SfParkingOsmEntrance {
                at: [x * ground_scale, z * ground_scale],
                kind: arr.get(2).and_then(|x| x.as_str()).unwrap_or("").to_string(),
                access: arr.get(3).and_then(|x| x.as_str()).unwrap_or("").to_string(),
            });
        }

        let mut points = Vec::new();
        for r in v["points"].as_array().into_iter().flatten() {
            let Some(arr) = r.as_array() else { continue };
            let (Some(x), Some(z)) = (
                arr.first().and_then(|v| v.as_f64()),
                arr.get(1).and_then(|v| v.as_f64()),
            ) else {
                continue;
            };
            let capacity = arr
                .get(3)
                .and_then(|x| x.as_i64())
                .filter(|&c| c > 0)
                .map(|c| c as u32);
            points.push(SfParkingOsmPoint {
                at: [x * ground_scale, z * ground_scale],
                kind: arr.get(2).and_then(|x| x.as_str()).unwrap_or("").to_string(),
                capacity,
                access: arr.get(4).and_then(|x| x.as_str()).unwrap_or("").to_string(),
                fee: arr.get(5).and_then(|x| x.as_str()).unwrap_or("").to_string(),
            });
        }

        let mut garage_outlines = Vec::new();
        for r in v["garageOutlines"].as_array().into_iter().flatten() {
            let Some(arr) = r.as_array() else { continue };
            let Some(way_id) = arr.first().and_then(id_str) else { continue };
            let levels = arr
                .get(1)
                .and_then(|x| x.as_i64())
                .filter(|&l| l > 0)
                .map(|l| l as u32);
            let outline = arr.get(2).map(parse_flat).unwrap_or_default();
            if outline.len() >= 3 {
                garage_outlines.push(SfParkingOsmGarageOutline {
                    way_id,
                    levels,
                    outline,
                });
            }
        }

        Ok(Self {
            streets,
            stalls,
            entrances,
            points,
            garage_outlines,
            by_way,
        })
    }

    /// Look up the OSM parking record for a street by its OSM way ID string.
    pub fn street_by_way(&self, way_id: &str) -> Option<&SfParkingOsmStreet> {
        self.by_way.get(way_id).map(|&i| &self.streets[i])
    }
}

/// One mapped garage portal entrance read from `public/data/sf/sf-garages.json.gz`.
#[derive(Clone, Debug, PartialEq)]
pub struct SfGarageEntrance {
    pub garage_id: String,
    pub at: [f64; 2],
    pub kind: String,
    pub access: String,
}

/// One mapped mouth on a parking lot in `public/data/sf/sf-lots-parks.json.gz`.
#[derive(Clone, Debug, PartialEq)]
pub struct SfLotMouth {
    pub pos: [f64; 2],
    pub service: String,
    pub host_way: Option<u64>,
    pub via_way: Option<u64>,
}

/// One surface parking lot read from `public/data/sf/sf-lots-parks.json.gz`.
#[derive(Clone, Debug, PartialEq)]
pub struct SfSurfaceLotRecord {
    pub id: String,
    pub osm: String,
    pub ring: Vec<[f64; 2]>,
    pub holes: Vec<Vec<[f64; 2]>>,
    pub mouths: Vec<SfLotMouth>,
    pub bbox: [f64; 4],
    pub capacity: Option<u32>,
}

fn ring_bbox(ring: &[[f64; 2]]) -> [f64; 4] {
    let (mut min_x, mut max_x) = (f64::INFINITY, f64::NEG_INFINITY);
    let (mut min_z, mut max_z) = (f64::INFINITY, f64::NEG_INFINITY);
    for p in ring {
        min_x = min_x.min(p[0]);
        max_x = max_x.max(p[0]);
        min_z = min_z.min(p[1]);
        max_z = max_z.max(p[1]);
    }
    [min_x, max_x, min_z, max_z]
}

fn parse_ring_pairs(v: &serde_json::Value, scale: f64) -> Vec<[f64; 2]> {
    let flat: Vec<f64> = v
        .as_array()
        .map(|a| a.iter().filter_map(|x| x.as_f64()).collect())
        .unwrap_or_default();
    let mut out: Vec<[f64; 2]> = flat
        .chunks_exact(2)
        .map(|c| [c[0] * scale, c[1] * scale])
        .collect();
    if out.len() > 1 && out.first() == out.last() {
        out.pop();
    }
    out
}

/// Parse `public/data/sf/sf-garages.json.gz` into scaled world-plan garage portal entrances.
pub fn load_sf_garage_entrances(
    paths: &DataPaths,
    ground_scale: f64,
) -> Result<Vec<SfGarageEntrance>> {
    let p = paths.sf(SF_GARAGES_FILE);
    let bytes = read_maybe_gzip(&p)?;
    parse_sf_garage_entrances(&bytes, ground_scale)
        .with_context(|| format!("parsing {}", p.display()))
}

/// Parse raw JSON bytes of `sf-garages.json.gz`.
pub fn parse_sf_garage_entrances(bytes: &[u8], ground_scale: f64) -> Result<Vec<SfGarageEntrance>> {
    let val: serde_json::Value = serde_json::from_slice(bytes)?;
    let mut out = Vec::new();
    for g in val["garages"].as_array().into_iter().flatten() {
        let gid = g["building"]
            .as_str()
            .or_else(|| g["lot"].as_str())
            .unwrap_or("garage")
            .to_string();
        let gkind = g["kind"].as_str().unwrap_or("").to_string();
        for ent in g["entrances"].as_array().into_iter().flatten() {
            let Some(at) = ent["at"].as_array() else { continue };
            let (Some(x), Some(z)) = (
                at.first().and_then(|v| v.as_f64()),
                at.get(1).and_then(|v| v.as_f64()),
            ) else {
                continue;
            };
            let kind = ent["kind"]
                .as_str()
                .filter(|s| !s.is_empty())
                .unwrap_or(&gkind)
                .to_string();
            out.push(SfGarageEntrance {
                garage_id: gid.clone(),
                at: [x * ground_scale, z * ground_scale],
                kind,
                access: ent["access"].as_str().unwrap_or("").to_string(),
            });
        }
    }
    Ok(out)
}

/// Parse `public/data/sf/sf-lots-parks.json.gz` surface parking lots and their mapped mouths
/// (including OSM `service=driveway|drive-through|parking_aisle` mouth tags).
pub fn load_sf_surface_lots(
    paths: &DataPaths,
    ground_scale: f64,
) -> Result<Vec<SfSurfaceLotRecord>> {
    let p = paths.sf(SF_LOTS_PARKS_FILE);
    let bytes = read_maybe_gzip(&p)?;
    parse_sf_surface_lots(&bytes, ground_scale).with_context(|| format!("parsing {}", p.display()))
}

/// Parse raw JSON bytes of `sf-lots-parks.json.gz`.
pub fn parse_sf_surface_lots(bytes: &[u8], ground_scale: f64) -> Result<Vec<SfSurfaceLotRecord>> {
    let val: serde_json::Value = serde_json::from_slice(bytes)?;
    let mut out = Vec::new();
    for l in val["lots"].as_array().into_iter().flatten() {
        let kind = l["parking"].as_str().unwrap_or("");
        if l["building"].as_bool().unwrap_or(false)
            || matches!(
                kind,
                "multi-storey" | "underground" | "rooftop" | "street_side" | "lane" | "layby"
            )
        {
            continue;
        }
        let ring = parse_ring_pairs(&l["polygon"], ground_scale);
        if ring.len() < 3 {
            continue;
        }
        let holes: Vec<Vec<[f64; 2]>> = l["holes"]
            .as_array()
            .into_iter()
            .flatten()
            .map(|h| parse_ring_pairs(h, ground_scale))
            .filter(|h| h.len() >= 3)
            .collect();
        let mouths: Vec<SfLotMouth> = l["mouths"]
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(|m| {
                Some(SfLotMouth {
                    pos: [m["x"].as_f64()? * ground_scale, m["z"].as_f64()? * ground_scale],
                    service: m["service"].as_str().unwrap_or("").to_ascii_lowercase(),
                    host_way: m["host"].as_u64(),
                    via_way: m["via"].as_u64(),
                })
            })
            .collect();
        let id = l["id"].as_str().unwrap_or("").to_string();
        let osm = l["osm"].as_str().unwrap_or(&id).to_string();
        let bbox = ring_bbox(&ring);
        let capacity = l["capacity"]
            .as_u64()
            .filter(|&c| c > 0)
            .map(|c| c as u32);
        out.push(SfSurfaceLotRecord {
            id,
            osm,
            ring,
            holes,
            mouths,
            bbox,
            capacity,
        });
    }
    Ok(out)
}

/// Authoritative bundle of all San Francisco street, multimodal, parking,
/// garage, surface-lot, stop-control, and turn-restriction datasets.
pub struct SfSurveyBundle {
    pub sim: SimSource,
    pub bikeways: Option<Bikeways>,
    pub street_survey: Option<StreetSurvey>,
    pub parking_census: Option<ParkingCensus>,
    pub parking_osm: Option<SfParkingOsm>,
    pub garages: Vec<SfGarageEntrance>,
    pub surface_lots: Vec<SfSurfaceLotRecord>,
    pub stops: Vec<TrafficStop>,
    pub turns: Vec<TrafficTurn>,
}

impl SfSurveyBundle {
    /// Load all available San Francisco survey datasets from `paths`.
    ///
    /// `sf-city.json.gz` (`SimSource`) is required; every optional survey file
    /// (`sf-bikeways.json.gz`, `sf-street-survey.json.gz`, `sf-parking.json.gz`,
    /// `sf-parking-osm.json.gz`, `sf-garages.json.gz`, `sf-lots-parks.json.gz`)
    /// gracefully yields `None` / empty `Vec` when absent on disk, with zero
    /// panics. Embedded `sf-traffic-stops.json` and `sf-traffic-turns.json` are
    /// loaded through `TrafficStop::load` and `TrafficTurn::load`.
    pub fn load(paths: &DataPaths) -> Result<Self> {
        let scale = crate::groundscale::scale();
        let sim = SimSource::load(paths)?;

        let bikeways = if paths.sf(bikeways::FILE).is_file() {
            Some(Bikeways::load(paths)?)
        } else {
            None
        };
        let street_survey = if paths.sf(street_survey::FILE).is_file() {
            Some(StreetSurvey::load(paths)?)
        } else {
            None
        };
        let parking_census = if paths.sf(parking_census::FILE).is_file() {
            Some(ParkingCensus::load(paths)?)
        } else {
            None
        };
        let parking_osm = if paths.sf(SF_PARKING_OSM_FILE).is_file() {
            Some(SfParkingOsm::load_scaled(paths, scale)?)
        } else {
            None
        };
        let garages = if paths.sf(SF_GARAGES_FILE).is_file() {
            load_sf_garage_entrances(paths, scale)?
        } else {
            Vec::new()
        };
        let surface_lots = if paths.sf(SF_LOTS_PARKS_FILE).is_file() {
            load_sf_surface_lots(paths, scale)?
        } else {
            Vec::new()
        };

        let stops = TrafficStop::load()?;
        let turns = TrafficTurn::load()?;

        Ok(Self {
            sim,
            bikeways,
            street_survey,
            parking_census,
            parking_osm,
            garages,
            surface_lots,
            stops,
            turns,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn loads_real_sf_survey_bundle_cleanly() {
        let Ok(paths) = DataPaths::discover() else { return };
        let bundle = SfSurveyBundle::load(&paths).expect("SfSurveyBundle::load on real public/data/sf/");
        assert!(bundle.sim.roads.len() > 60_000, "roads={}", bundle.sim.roads.len());
        assert!(bundle.sim.signals.len() > 1_500, "signals={}", bundle.sim.signals.len());

        let bw = bundle.bikeways.as_ref().expect("sf-bikeways.json.gz present");
        assert!(bw.segments.len() > 1_000);

        let ss = bundle.street_survey.as_ref().expect("sf-street-survey.json.gz present");
        assert!(ss.meters.len() > 20_000 && ss.parking.len() > 5_000);

        let pc = bundle.parking_census.as_ref().expect("sf-parking.json.gz present");
        assert!(pc.census.len() > 1_000 && pc.blue.len() > 4_000);

        let po = bundle.parking_osm.as_ref().expect("sf-parking-osm.json.gz present");
        assert!(po.streets.len() > 2_000, "parking_osm streets={}", po.streets.len());
        assert!(po.stalls.len() > 2_000, "parking_osm stalls={}", po.stalls.len());
        assert!(po.entrances.len() > 200, "parking_osm entrances={}", po.entrances.len());
        let sample = po.street_by_way("7373736").expect("known SF way 7373736");
        assert_eq!(sample.highway, "residential");
        let left = sample.left.as_ref().expect("left side mapped");
        assert_eq!(left.status, OsmParkingStatus::Allowed);
        assert_eq!(left.orientation, OsmParkingOrientation::Perpendicular);
        assert_eq!(left.position, OsmParkingPosition::Lane);

        assert!(bundle.garages.len() >= 90, "garages={}", bundle.garages.len());
        assert!(bundle.surface_lots.len() > 500, "surface_lots={}", bundle.surface_lots.len());
        assert!(bundle.stops.len() > 3_000, "stops={}", bundle.stops.len());
        assert!(!bundle.turns.is_empty(), "turns should be non-empty");
    }

    #[test]
    fn loads_cleanly_with_zero_panics_when_optional_files_absent() {
        let tmp = std::env::temp_dir().join(format!("eo-sf-surveys-minimal-{}", std::process::id()));
        let sf_dir = tmp.join("public/data/sf");
        std::fs::create_dir_all(&sf_dir).unwrap();
        let minimal_city = r#"{
            "meta": {
                "projection": {
                    "metersPerDegreeLat": 110574.0,
                    "metersPerDegreeLon": 87990.0,
                    "axes": "x east, z south, metres"
                }
            },
            "roads": [
                {
                    "id": 42,
                    "name": "Test St",
                    "highway": "residential",
                    "oneway": false,
                    "lanes": 2,
                    "points": [0.0, 0.0, 50.0, 0.0]
                }
            ],
            "signals": [[25.0, 0.0]]
        }"#;
        std::fs::write(sf_dir.join("sf-city.json.gz"), minimal_city).unwrap();

        let paths = DataPaths { repo_root: tmp.clone() };
        let bundle = SfSurveyBundle::load(&paths).expect("minimal bundle must load without panics");
        assert!(bundle.bikeways.is_none());
        assert!(bundle.street_survey.is_none());
        assert!(bundle.parking_census.is_none());
        assert!(bundle.parking_osm.is_none());
        assert!(bundle.garages.is_empty());
        assert!(bundle.surface_lots.is_empty());
        assert!(!bundle.stops.is_empty());
        assert!(!bundle.turns.is_empty());
        assert!(bundle.sim.roads.iter().any(|r| r.id == "42"));
        assert_eq!(bundle.sim.signals.len(), 1);

        let _ = std::fs::remove_dir_all(&tmp);
    }
}
