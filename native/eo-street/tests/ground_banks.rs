//! `--ground-banks`: the street ground's open edges closed (the black gap east of Lombard's
//! crooked block, where the sheet ended 1.5 m and more over the terrain with no face).
use eo_data::{City, DataPaths, ElevationGrid};
use eo_street::{BuildingIndex, Layer, StreetCity, StreetOptions, StreetWorld, Terrain};
use std::sync::Arc;

#[test]
fn ground_banks_close_the_open_step_and_change_nothing_when_off() {
    let paths = DataPaths::discover().unwrap();
    let city = City::load(&paths).unwrap();
    let elev = Arc::new(ElevationGrid::load(&paths).unwrap());
    let rings: Vec<Vec<[f64; 2]>> = city.buildings.iter().map(|b| b.ring.iter().map(|p| [p[0] as f64, p[1] as f64]).collect()).collect();
    let build = |banks: bool| {
        let mut o = StreetOptions::parse(eo_street::options::OPTIONS_JSON).unwrap();
        o.real_switchbacks = true;
        o.ground_banks = banks;
        let lift = o.open_ground_lift;
        StreetWorld::build(o, StreetCity::load().unwrap(), Terrain { grid: elev.clone(), carpet_lift: lift }, BuildingIndex::new(rings.clone()))
    };
    let (off, on) = (build(false), build(true));
    for key in [(0, -22), (0, -21)] {
        let (a, b) = (off.ground_overlay(key), on.ground_overlay(key));
        assert!(b.positions.len() > a.positions.len(), "{key:?}: no bank made");
        assert_eq!(a.positions[..], b.positions[..a.positions.len()], "{key:?}: the sheet itself is unchanged");
        assert_eq!(b.positions.len(), b.normals.len());
        assert_eq!(b.indices.len(), b.layers.len() * 3);
        assert!(b.layers.iter().all(|&l| l == Layer::Ground || l == Layer::CurbFace));
    }
    // under the film camera's gap: something of the overlay now stands between the terrain
    // (51.4) and the sheet's edge (about 53.9) at x 111.5, z -2689.5
    let covers = |w: &StreetWorld| {
        let m = w.ground_overlay((0, -22));
        m.indices.chunks_exact(3).any(|t| {
            let p = [0, 1, 2].map(|k| m.positions[t[k] as usize].map(f64::from));
            let s = |a: [f64; 3], b: [f64; 3]| (b[0] - a[0]) * (-2689.5 - a[2]) - (b[2] - a[2]) * (111.5 - a[0]);
            let d = [s(p[0], p[1]), s(p[1], p[2]), s(p[2], p[0])];
            d.iter().all(|&v| v >= 0.0) || d.iter().all(|&v| v <= 0.0)
        })
    };
    assert!(off.ground_bank_places((0, -22)).is_empty());
    let places = on.ground_bank_places((0, -22));
    assert!(places.len() > 10, "{} places for ground cover on the banks", places.len());
    assert!(!covers(&off), "the step is open without the switch");
    assert!(covers(&on), "the bank closes it");
}

#[test]
fn ground_banks_give_the_street_cache_its_own_key() {
    let mut o = eo_street::options::StreetOptions::load().unwrap();
    let off = o.structures_tag();
    o.ground_banks = true;
    let on = o.structures_tag();
    assert_ne!(off, on, "two launches with different switches must not read each other's stairs");
    assert!(on.contains("ground-banks-v2") && !off.contains("ground-banks"), "{off} / {on}");
}
