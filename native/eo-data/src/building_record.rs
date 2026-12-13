//! The building record (plan step BU2): one row per runtime footprint joining
//! the footprint, the lidar height and roof statistics, the assessor roll,
//! ground-floor use and street frontage, each with its confidence class.
//!
//! Read from the place pack's `sf-building-record.json.gz`, which
//! `scripts/world-data/build-sf-building-record.py` writes from DataSF
//! "Building Footprints" (ynuv-fyni, lidar fields), the 2025 closed assessor
//! roll (wv5m-vpq2) and the building-metadata tiles (see its NOTICE). This
//! module knows no place: it reads whatever pack file it is handed.

use anyhow::{Context, Result};
use serde::Deserialize;
use std::collections::{HashMap, HashSet};
use std::path::Path;

/// The pack file's name inside a place's data folder.
pub const FILE: &str = "sf-building-record.json.gz";

/// How a record's lidar fields were joined (the builder's rule, recorded in the file's meta).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum LidarConf {
    /// One survey footprint, area ratio 0.8..1.25.
    One,
    /// Several survey footprints together covering 0.8..1.25 of the area.
    Many,
    /// Covering 0.3..0.8.
    Part,
    /// Under 0.3 or over 1.25.
    Weak,
    /// No lidar footprint joined.
    None,
}

impl LidarConf {
    /// Whether the lidar fields describe this footprint as a whole (one or many, area within 0.8..1.25).
    pub fn whole(self) -> bool {
        matches!(self, LidarConf::One | LidarConf::Many)
    }
}

#[derive(Clone, Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Lidar {
    pub conf: LidarConf,
    /// Joined survey area over the footprint's area.
    pub cover: f64,
    /// Survey footprints joined.
    pub n: u32,
    /// Median first-return height above ground over the footprint's 50 cm cells (m).
    pub median_m: f64,
    /// Highest first return above ground (m).
    pub max_m: Option<f64>,
    /// Spread of the heights (m): a flat roof is small, a pitched or stepped one large.
    pub sd_m: Option<f64>,
    /// Lowest ground under the footprint (m above the survey datum).
    pub ground_m: Option<f64>,
    /// A mapped bridge deck passes over the footprint: the first returns are partly the deck.
    #[serde(default)]
    pub overhead: bool,
}

#[derive(Clone, Debug, Deserialize, Default)]
#[serde(rename_all = "camelCase")]
pub struct Assessor {
    /// joined | roll | roll-many | landuse | none
    pub conf: String,
    pub class: Option<String>,
    pub use_code: Option<String>,
    pub storeys: Option<f64>,
    pub year_built: Option<f64>,
    pub units: Option<f64>,
}

#[derive(Clone, Debug, Deserialize, Default)]
pub struct Osm {
    #[serde(rename = "heightM")]
    pub height_m: Option<f64>,
    pub levels: Option<f64>,
}

#[derive(Clone, Debug, Deserialize, Default)]
pub struct Use {
    #[serde(rename = "use")]
    pub use_: Option<String>,
    pub subtype: Option<String>,
    pub conf: Option<f64>,
}

#[derive(Clone, Debug, Deserialize, Default)]
#[serde(rename_all = "camelCase")]
pub struct Ground {
    pub frontage_m: Option<f64>,
    pub units: u32,
    pub lobby: Option<String>,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct BuildingRecord {
    /// extract | pack | supplement
    pub src: String,
    pub area_m2: f64,
    #[serde(default)]
    pub osm: Osm,
    pub lidar: Option<Lidar>,
    #[serde(default)]
    pub assessor: Assessor,
    #[serde(rename = "use", default)]
    pub use_: Use,
    #[serde(default)]
    pub ground: Ground,
}

impl BuildingRecord {
    /// The lidar median height when the survey describes the whole footprint
    /// and no deck stands over it.
    pub fn lidar_height(&self) -> Option<f64> {
        self.lidar.as_ref().filter(|l| l.conf.whole() && !l.overhead && l.median_m > 0.0).map(|l| l.median_m)
    }
}

#[derive(Deserialize)]
struct File {
    meta: serde_json::Value,
    records: HashMap<String, BuildingRecord>,
}

/// The records of `path`, all of them or only `ids`; with the file's meta.
pub fn load(path: &Path, ids: Option<&HashSet<String>>) -> Result<(serde_json::Value, HashMap<String, BuildingRecord>)> {
    let f = std::fs::File::open(path).with_context(|| format!("building record: {}", path.display()))?;
    let file: File = serde_json::from_reader(std::io::BufReader::new(flate2::read::GzDecoder::new(f)))
        .with_context(|| format!("building record: parsing {}", path.display()))?;
    let mut records = file.records;
    if let Some(ids) = ids {
        records.retain(|k, _| ids.contains(k));
    }
    Ok((file.meta, records))
}

/// Per-field coverage of a record set: (field, records with it, all records).
pub fn coverage(records: &HashMap<String, BuildingRecord>) -> Vec<(&'static str, usize, usize)> {
    let n = records.len();
    let count = |f: &dyn Fn(&BuildingRecord) -> bool| records.values().filter(|r| f(r)).count();
    vec![
        ("footprint", count(&|r| r.area_m2 > 0.0), n),
        ("lidar height (one/many)", count(&|r| r.lidar_height().is_some()), n),
        ("lidar any", count(&|r| r.lidar.is_some()), n),
        ("assessor (joined/roll)", count(&|r| matches!(r.assessor.conf.as_str(), "joined" | "roll" | "roll-many")), n),
        ("storeys", count(&|r| r.assessor.storeys.is_some_and(|s| s > 0.0)), n),
        ("year built", count(&|r| r.assessor.year_built.is_some_and(|y| y > 0.0)), n),
        ("ground-floor use", count(&|r| r.use_.use_.is_some()), n),
        ("street frontage", count(&|r| r.ground.frontage_m.is_some()), n),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pack() -> std::path::PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../public/data/sf").join(FILE)
    }

    #[test]
    fn building_record_covers_the_city_and_matches_its_meta() {
        let (meta, recs) = load(&pack(), None).unwrap();
        let cov = &meta["coverage"];
        assert_eq!(recs.len() as u64, cov["records"].as_u64().unwrap());
        let one_many = cov["lidar"]["one"].as_u64().unwrap() + cov["lidar"]["many"].as_u64().unwrap();
        let c = coverage(&recs);
        let get = |name: &str| c.iter().find(|r| r.0 == name).unwrap().1 as u64;
        // the builder's lidar classes and the reader's agree (a median of 0 m is not a height)
        let overhead = cov["lidar_overhead"].as_u64().unwrap();
        assert!(overhead > 0 && overhead < 1000, "{overhead}");
        assert!(get("lidar height (one/many)") <= one_many && get("lidar height (one/many)") + 2000 >= one_many);
        assert_eq!(get("storeys"), cov["storeys"].as_u64().unwrap());
        // BU2's floor: nine in ten footprints have a whole-footprint lidar height and an assessor row
        assert!(get("lidar height (one/many)") * 10 >= recs.len() as u64 * 9, "{c:?}");
        assert!(get("assessor (joined/roll)") * 10 >= recs.len() as u64 * 9, "{c:?}");
    }

    #[test]
    fn building_record_reads_only_the_asked_ids() {
        let ids: HashSet<String> = ["558731934".to_string(), "no-such-id".to_string()].into_iter().collect();
        let (_, recs) = load(&pack(), Some(&ids)).unwrap();
        assert_eq!(recs.len(), 1);
        let r = &recs["558731934"];
        assert!(r.lidar.as_ref().is_some_and(|l| l.median_m > 3.0));
    }

    #[test]
    fn building_record_keeps_a_deck_covered_footprint_out_of_the_heights() {
        // Pier 26 (record 104599978) under the bridge approach: its highest return is the deck
        let ids: HashSet<String> = ["104599978".to_string()].into_iter().collect();
        let (_, recs) = load(&pack(), Some(&ids)).unwrap();
        let r = &recs["104599978"];
        assert!(r.lidar.as_ref().is_some_and(|l| l.overhead && l.max_m.unwrap_or(0.0) > 40.0));
        assert_eq!(r.lidar_height(), None);
    }
}
