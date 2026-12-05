//! (parking plan P10) San Francisco's kerbside parking supply
//! (`public/data/sf/sf-parking.json.gz`, built by
//! `scripts/world-data/build-sf-parking.py` from DataSF's on-street parking
//! census, the SFMTA parking meter inventory, parking regulations and blue
//! zones, PDDL 1.0; see its NOTICE). Positions are the city file's local
//! metres (sf-city.json `meta`: x east, z south), the surveyed plan before the
//! ground-plan scale.

use anyhow::{Context, Result, bail};

pub const FILE: &str = "sf-parking.json.gz";
pub const VERSION: &str = "sf-parking-v1";

/// What a metered space is for (the inventory's cap colour; `fields.meterUses`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum MeterUse {
    General,
    CommercialLoading,
    Motorcycle,
    ShortTerm,
    SixWheelLoading,
    Accessible,
    BoatTrailer,
    TourBus,
    PassengerLoading,
    Unknown,
}

impl MeterUse {
    fn of(i: i64) -> Self {
        match i {
            0 => Self::General,
            1 => Self::CommercialLoading,
            2 => Self::Motorcycle,
            3 => Self::ShortTerm,
            4 => Self::SixWheelLoading,
            5 => Self::Accessible,
            6 => Self::BoatTrailer,
            7 => Self::TourBus,
            8 => Self::PassengerLoading,
            _ => Self::Unknown,
        }
    }
}

/// The meter's state (`fields.meterStates`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum MeterState {
    Active,
    TemporarilyInactive,
    PayByPlate,
    Legislated,
    Unmetered,
}

/// A metered space: where its meter stands, what the space is for, its state, whether it is in a
/// city lot (off-street) and whether a multi-space pay station serves it.
#[derive(Clone, Copy, Debug)]
pub struct Meter {
    pub at: [f64; 2],
    pub use_: MeterUse,
    pub state: MeterState,
    pub off_street: bool,
    pub pay_station: bool,
}

impl Meter {
    /// A space on the kerb with its own meter post (a single-space meter, on street, in service
    /// or out for a while): one marked stall.
    pub fn marks_a_stall(&self) -> bool {
        !self.off_street && !self.pay_station && matches!(self.state, MeterState::Active | MeterState::TemporarilyInactive)
    }
}

/// The census's count of a street segment's spaces (both kerbs), with its centreline.
#[derive(Clone, Debug)]
pub struct CensusSegment {
    pub cnn: u32,
    pub spaces: u32,
    pub year: u32,
    /// Counted in the field (true) or from imagery.
    pub field: bool,
    pub line: Vec<[f64; 2]>,
}

/// A blue-zone space (an accessible kerb space with its sign).
#[derive(Clone, Copy, Debug)]
pub struct BlueZone {
    pub at: [f64; 2],
    pub cnn: u32,
    pub in_service: bool,
    /// The space's length (m; None unknown).
    pub length: Option<f64>,
}

pub struct ParkingCensus {
    pub census: Vec<CensusSegment>,
    pub meters: Vec<Meter>,
    pub blue: Vec<BlueZone>,
    pub as_of: serde_json::Value,
}

impl ParkingCensus {
    pub fn load(paths: &crate::DataPaths) -> Result<Self> {
        let p = paths.sf(FILE);
        Self::parse(&crate::read_maybe_gzip(&p)?).with_context(|| format!("{}", p.display()))
    }

    pub fn parse(bytes: &[u8]) -> Result<Self> {
        let v: serde_json::Value = serde_json::from_slice(bytes)?;
        if v["version"].as_str() != Some(VERSION) {
            bail!("version {:?}, expected {VERSION}", v["version"]);
        }
        let pts = |a: &serde_json::Value| -> Vec<[f64; 2]> {
            let flat: Vec<f64> = a.as_array().map(|a| a.iter().filter_map(|x| x.as_f64()).collect()).unwrap_or_default();
            flat.chunks_exact(2).map(|c| [c[0], c[1]]).collect()
        };
        let mut census = vec![];
        for r in v["census"].as_array().context("census")? {
            let line = pts(&r[4]);
            if line.len() >= 2 {
                census.push(CensusSegment {
                    cnn: r[0].as_f64().unwrap_or(0.0) as u32,
                    spaces: r[1].as_f64().unwrap_or(0.0) as u32,
                    year: r[2].as_f64().unwrap_or(0.0) as u32,
                    field: r[3].as_u64() == Some(1),
                    line,
                });
            }
        }
        let mut meters = vec![];
        for r in v["meters"].as_array().context("meters")? {
            let (Some(x), Some(z)) = (r[0].as_f64(), r[1].as_f64()) else { continue };
            let state = match r[3].as_i64() {
                Some(0) => MeterState::Active,
                Some(1) => MeterState::TemporarilyInactive,
                Some(2) => MeterState::PayByPlate,
                Some(3) => MeterState::Legislated,
                _ => MeterState::Unmetered,
            };
            meters.push(Meter { at: [x, z], use_: MeterUse::of(r[2].as_i64().unwrap_or(-1)), state, off_street: r[4].as_i64() == Some(1), pay_station: r[5].as_i64() == Some(1) });
        }
        let mut blue = vec![];
        for r in v["blue"].as_array().context("blue")? {
            let (Some(x), Some(z)) = (r[0].as_f64(), r[1].as_f64()) else { continue };
            let ft = r[4].as_f64().unwrap_or(0.0);
            blue.push(BlueZone { at: [x, z], cnn: r[2].as_f64().unwrap_or(0.0) as u32, in_service: r[3].as_i64() == Some(0), length: (ft > 0.0).then_some(ft * 0.3048) });
        }
        Ok(Self { census, meters, blue, as_of: v["asOf"].clone() })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The bundled file reads: the census's 275,339 spaces, the meter inventory with its uses
    /// (most general, then commercial loading), the blue zones.
    #[test]
    fn the_census_reads_the_city_s_kerbside_supply() {
        let Ok(paths) = crate::DataPaths::discover() else { return };
        let c = ParkingCensus::load(&paths).expect("sf-parking.json.gz");
        let spaces: u64 = c.census.iter().map(|s| s.spaces as u64).sum();
        assert_eq!(spaces, 275_339, "the census's spaces");
        assert!(c.meters.len() > 30_000);
        let marked = c.meters.iter().filter(|m| m.marks_a_stall()).count();
        let general = c.meters.iter().filter(|m| m.use_ == MeterUse::General).count();
        let loading = c.meters.iter().filter(|m| m.use_ == MeterUse::CommercialLoading).count();
        eprintln!("{} census segments, {spaces} spaces; {} meters ({marked} single-space on street), {general} general, {loading} commercial loading; {} blue zones", c.census.len(), c.meters.len(), c.blue.len());
        assert!(general > loading && loading > 1000);
        assert!(marked > 20_000);
        assert!(c.blue.len() > 4000);
    }
}
