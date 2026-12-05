//! The corridor's street rails leave out the rail ways that run underground
//! (tram.rs, data/sf-rail-tunnels.json).

use eo_landmarks::ferry_building as fb;
use eo_landmarks::tram;
use std::collections::HashSet;

/// The Central Subway under Stockton Street, southbound and northbound (OSM ways).
const CENTRAL_SUBWAY: [u64; 2] = [1115468659, 1115468660];
/// The Muni Metro under Market Street, both tracks.
const MARKET_SUBWAY: [u64; 2] = [340366203, 551273337];
/// The F line in Market Street, both tracks.
const F_LINE: [u64; 2] = [160305461, 331003151];
/// The Muni Metro on The Embarcadero's median, both tracks.
const EMBARCADERO_SURFACE: [u64; 2] = [396435906, 396435909];

fn root() -> std::path::PathBuf {
    eo_data::DataPaths::discover().unwrap().repo_root
}

fn ids(runs: &[(u64, Vec<[f64; 2]>)]) -> HashSet<u64> {
    runs.iter().map(|r| r.0).collect()
}

#[test]
fn the_table_lists_the_subways_and_not_the_street_tracks() {
    let t = tram::tunnel_ids().unwrap();
    for id in CENTRAL_SUBWAY.iter().chain(&MARKET_SUBWAY) {
        assert!(t.contains(id), "way {id} runs underground");
    }
    for id in F_LINE.iter().chain(&EMBARCADERO_SURFACE) {
        assert!(!t.contains(id), "way {id} runs in the street");
    }
}

#[test]
fn every_tunnel_way_is_a_city_rail_way() {
    use std::io::Read;
    #[derive(serde::Deserialize)]
    struct Way {
        id: u64,
    }
    #[derive(serde::Deserialize)]
    struct City {
        #[serde(rename = "railWays")]
        rail_ways: Vec<Way>,
    }
    let bytes = std::fs::read(root().join("public/data/sf/sf-city.json.gz")).unwrap();
    let mut s = String::new();
    flate2::read::GzDecoder::new(&bytes[..]).read_to_string(&mut s).unwrap();
    let city: City = serde_json::from_str(&s).unwrap();
    let rail: HashSet<u64> = city.rail_ways.iter().map(|w| w.id).collect();
    let t = tram::tunnel_ids().unwrap();
    assert!(!t.is_empty());
    let stray: Vec<&u64> = t.iter().filter(|id| !rail.contains(id)).collect();
    assert!(stray.is_empty(), "tunnel ways not in the city file: {stray:?}");
}

#[test]
fn the_corridor_rails_leave_out_only_the_tunnels() {
    let c = fb::spec().tower.centre_surveyed;
    let all = tram::load_corridor_runs(&root(), c, false).unwrap();
    let kept = tram::load_corridor_runs(&root(), c, true).unwrap();
    let t = tram::tunnel_ids().unwrap();
    let (all_ids, kept_ids) = (ids(&all), ids(&kept));
    for id in CENTRAL_SUBWAY.iter().chain(&MARKET_SUBWAY) {
        assert!(all_ids.contains(id), "way {id} is in the corridor");
        assert!(!kept_ids.contains(id), "way {id} is drawn in the street");
    }
    for id in F_LINE.iter().chain(&EMBARCADERO_SURFACE) {
        assert!(kept_ids.contains(id), "way {id} is not drawn");
    }
    // the same runs, in the same order, less those of the tunnel ways.
    let expect: Vec<(u64, Vec<[f64; 2]>)> = all.iter().filter(|r| !t.contains(&r.0)).cloned().collect();
    assert_eq!(kept, expect);
    assert!(kept.len() < all.len());
}
