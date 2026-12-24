//! What any place on Earth is: its ecoregion (hence plant realm and biome) and
//! Koeppen-Geiger class, on a 0.25 degree grid of the world
//! (`data/biome-grid-v1.bin.gz`, made by
//! `scripts/vegetation/build-biome-grid.py`; sources in its NOTICE). A cell
//! with no land holds the nearest land's and says so.

use anyhow::{Context, Result, ensure};
use serde::Deserialize;
use std::io::Read;
use std::sync::OnceLock;

const DATA: &[u8] = include_bytes!("../../data/biome-grid-v1.bin.gz");
const MAGIC: &[u8] = b"EOBIOME1";
/// The plane's sea bit; the rest is the ecoregion.
const SEA: u16 = 0x8000;

#[derive(Debug, Deserialize)]
struct Header {
    width: usize,
    height: usize,
    /// Biome names, from biome 1.
    biomes: Vec<String>,
    /// Class codes, from grid value 1.
    koppen: Vec<String>,
    /// Name, realm and biome number.
    ecoregions: Vec<(String, String, u8)>,
}

pub struct Grid {
    header: Header,
    eco: Vec<u16>,
    koppen: Vec<u8>,
}

/// One grid cell.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Cell<'a> {
    pub ecoregion: &'a str,
    /// AA, AN, AT, IM, NA, NT, OC, PA, or "none" for rock and ice.
    pub realm: &'a str,
    /// 1..=15: the ecoregions' biome number, 15 for rock and ice.
    pub biome: u8,
    pub biome_name: &'a str,
    pub koppen: &'a str,
    /// The cell has no land of its own.
    pub sea: bool,
}

/// Biomes where a list may rightly have no tree: tundra, desert, rock and ice.
pub fn treeless(biome: u8) -> bool {
    matches!(biome, 11 | 13 | 15)
}

impl Grid {
    pub fn parse(packed: &[u8]) -> Result<Grid> {
        let mut raw = Vec::new();
        flate2::read::GzDecoder::new(packed).read_to_end(&mut raw).context("biome grid")?;
        ensure!(raw.len() > 12 && &raw[..8] == MAGIC, "not a biome grid");
        let n = u32::from_le_bytes(raw[8..12].try_into()?) as usize;
        let header: Header = serde_json::from_slice(raw.get(12..12 + n).context("biome grid header")?)?;
        let cells = header.width * header.height;
        let planes = &raw[12 + n..];
        ensure!(cells > 0 && planes.len() == cells * 3, "a biome grid of the wrong size");
        let eco: Vec<u16> = planes[..cells * 2].chunks_exact(2).map(|b| u16::from_le_bytes([b[0], b[1]])).collect();
        let koppen = planes[cells * 2..].to_vec();
        ensure!(eco.iter().all(|&e| usize::from(e & !SEA) < header.ecoregions.len()), "an unknown ecoregion");
        ensure!(koppen.iter().all(|&k| k >= 1 && usize::from(k) <= header.koppen.len()), "an unknown climate class");
        ensure!(
            header.ecoregions.iter().all(|e| e.2 >= 1 && usize::from(e.2) <= header.biomes.len()),
            "an unknown biome"
        );
        Ok(Grid { header, eco, koppen })
    }

    /// The shipped grid.
    pub fn get() -> &'static Grid {
        static G: OnceLock<Grid> = OnceLock::new();
        G.get_or_init(|| Grid::parse(DATA).expect("biome-grid-v1.bin.gz"))
    }

    pub fn size(&self) -> [usize; 2] {
        [self.header.width, self.header.height]
    }

    /// Cells run west to east from 180 W, rows north to south.
    pub fn cell(&self, index: usize) -> Cell<'_> {
        let e = self.eco[index];
        let (name, realm, biome) = &self.header.ecoregions[usize::from(e & !SEA)];
        Cell {
            ecoregion: name,
            realm,
            biome: *biome,
            biome_name: &self.header.biomes[usize::from(*biome) - 1],
            koppen: &self.header.koppen[usize::from(self.koppen[index]) - 1],
            sea: e & SEA != 0,
        }
    }

    /// The cell's ecoregion and class as small numbers, for memoising.
    pub(super) fn kind(&self, index: usize) -> (u16, u8) {
        (self.eco[index] & !SEA, self.koppen[index])
    }

    pub fn centre(&self, index: usize) -> [f64; 2] {
        let [w, h] = self.size();
        [
            90.0 - ((index / w) as f64 + 0.5) * 180.0 / h as f64,
            ((index % w) as f64 + 0.5) * 360.0 / w as f64 - 180.0,
        ]
    }

    /// The cell holding a place. None only for a non-finite place.
    pub fn at(&self, lat: f64, lon: f64) -> Option<Cell<'_>> {
        if !lat.is_finite() || !lon.is_finite() {
            return None;
        }
        let [w, h] = self.size();
        let row = (((90.0 - lat) / 180.0 * h as f64).max(0.0) as usize).min(h - 1);
        let col = ((lon + 180.0).rem_euclid(360.0) / 360.0 * w as f64) as usize % w;
        Some(self.cell(row * w + col))
    }

    pub fn ecoregions(&self) -> impl Iterator<Item = (&str, &str, u8)> {
        self.header.ecoregions.iter().map(|e| (e.0.as_str(), e.1.as_str(), e.2))
    }

    /// Whether `prefix` starts one of the grid's climate classes.
    pub fn has_class(&self, prefix: &str) -> bool {
        self.header.koppen.iter().any(|k| k.starts_with(prefix))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn known_places_read_their_biome_realm_and_class() {
        let g = Grid::get();
        assert_eq!(g.size(), [1440, 720]);
        assert!(DATA.len() < 300_000, "{}", DATA.len());
        for (at, realm, biome, class) in [
            ([47.61, -122.33], "NA", 5, "Csb"), // Seattle
            ([39.74, -104.99], "NA", 8, "BSk"), // Denver
            ([-12.05, -77.04], "NT", 13, "BWh"), // Lima
            ([21.31, -157.86], "OC", 2, "Aw"),  // Honolulu
            ([47.92, 106.92], "PA", 8, "BSk"),  // Ulaanbaatar
        ] {
            let c = g.at(at[0], at[1]).unwrap();
            assert_eq!((c.realm, c.biome, c.koppen), (realm, biome, class), "{at:?} {}", c.ecoregion);
        }
        // open ocean takes the nearest land and says so; longitude wraps.
        let sea = g.at(0.0, -140.0).unwrap();
        assert!(sea.sea && sea.realm == "OC");
        assert_eq!(g.at(47.61, -122.33), g.at(47.61, 237.67));
        assert!(g.at(90.0, 180.0).is_some() && g.at(-90.0, -180.0).is_some());
        assert!(g.at(f64::NAN, 0.0).is_none());
    }
}
