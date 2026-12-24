//! The spontaneous weeds of streets, by region (`--caused-weeds`): which species the
//! placement may put where a cause exists, and in what proportion. A new city is a new
//! row; a place with no row gets no weeds rather than another city's.

/// A region's box and its weeds (species ids of the ground-plants table, weights).
pub struct Region {
    pub id: &'static str,
    /// (south, north) and (west, east), degrees: a coarse selector, not a boundary.
    pub lat: [f64; 2],
    pub lon: [f64; 2],
    pub weeds: &'static [(&'static str, f64)],
    /// The walks' scoring grid (eo-data's standards table), whose joints the weeds keep to.
    /// `None`: no grid is known there, and the weeds stand where they fall.
    pub scoring: Option<&'static str>,
}

/// The San Francisco Bay first. Weights: the records per species in Melander et al. 2009,
/// Weed Research 49:516-525, Table 7 (pavements of five NORTH EUROPEAN towns; no count for
/// SF's pavements was found): Poa annua 457, bryophytes 446, Taraxacum officinale 157,
/// Plantago major 36 (26 + 10), Sonchus 36 (22 + 14); the last two are only over the towns where
/// each reached the ten commonest, so lower bounds, not totals. The paper's other common weeds have
/// no model in the table.
pub const REGIONS: &[Region] = &[Region {
    id: "us-sf-bay",
    lat: [36.9, 38.9],
    lon: [-123.1, -121.2],
    weeds: &[("poa", 457.0), ("moss", 446.0), ("dandelion", 157.0), ("plantain", 36.0), ("sowthistle", 36.0)],
    scoring: Some("sidewalk-scoring-grid-sf"),
}];

/// The region holding (lat, lon), if any.
pub fn at(lat: f64, lon: f64) -> Option<&'static Region> {
    REGIONS.iter().find(|r| (r.lat[0]..=r.lat[1]).contains(&lat) && (r.lon[0]..=r.lon[1]).contains(&lon))
}

/// Every species some region lists (the library cooks these).
pub fn all_species() -> Vec<&'static str> {
    REGIONS.iter().flat_map(|r| r.weeds.iter().map(|w| w.0)).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_place_takes_its_own_list_or_none() {
        assert_eq!(at(37.778, -122.4194).map(|r| r.id), Some("us-sf-bay"));
        assert!(at(52.52, 13.405).is_none(), "Berlin has no row yet, not San Francisco's");
    }
}
