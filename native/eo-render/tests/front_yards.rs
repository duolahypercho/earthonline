//! `--front-yards` (on by default, with `--front-walk-floor`) on the 37th Avenue
//! block (Outer Sunset, Noriega to Ortega) and Shotwell Street at 22nd (Mission):
//! the street pass paves a house's front yard to its facade, and the kit dresses
//! the yard from the house's own front (driveways before its garage doors, a path
//! before its entrance, beds and lawn elsewhere), every piece lying on that paving
//! and on the house's own ground (past the street's right of way). Off, nothing is
//! dressed, the tag leaves the cache key and the floors are `--front-walk-floor`'s.
//! No GPU. One test in its own binary: the switches are process-wide statics.

use eo_kit::city::KitCity;
use eo_render::kit::kit_floor;
use eo_street::{BuildingIndex, StreetCity, StreetOptions, StreetWorld, Terrain};
use std::sync::Arc;

/// A dressing piece's corner lies at most this far under its paving's top or
/// over its own lift (m): it is drawn on the paving, not through it or afloat.
const ON_PAVING_TOL_M: f64 = 0.03;
/// The tallest piece over the paving: a bed's kerb (m).
const TALLEST_M: f64 = 0.16;

fn street_world(city: &eo_data::City, elev: &eo_data::ElevationGrid) -> StreetWorld {
    let o = StreetOptions::load().unwrap();
    let lift = o.open_ground_lift;
    let rings: Vec<Vec<[f64; 2]>> = city.buildings.iter().map(|b| b.ring.iter().map(|p| [p[0] as f64, p[1] as f64]).collect()).collect();
    StreetWorld::build(o, StreetCity::load().unwrap(), Terrain { grid: Arc::new(elev.clone()), carpet_lift: lift }, BuildingIndex::new(rings))
}

fn picks_near(kc: &KitCity, city: &eo_data::City, lat: f64, lon: f64, half: f64) -> Vec<usize> {
    let pf = eo_data::roof_colours::PlanFrame::from_meta(&city.meta);
    let (cx, cz) = pf.to_plan(lon, lat);
    let [cx, cz] = eo_data::groundscale::plan([cx, cz]);
    (0..kc.records.len())
        .filter(|i| !kc.excluded.contains(i))
        .filter(|&i| kc.records[i].polygon.iter().all(|p| (p.x - cx).abs() < half && (p.z - cz).abs() < half))
        .collect()
}

#[test]
fn front_yards_are_paved_dressed_on_the_paving_and_off_restores_them() {
    let paths = eo_data::DataPaths::discover().unwrap();
    let city = eo_data::City::load(&paths).unwrap();
    let elev = eo_data::ElevationGrid::load(&paths).unwrap();
    let tenancy = eo_kit::tenancy::Tenancy::load(&paths.repo_root).unwrap();
    let kc = KitCity::build(&city, &tenancy, &eo_kit::city::load_exclusions());
    let mut picks = picks_near(&kc, &city, 37.752461, -122.495712, 120.0);
    picks.extend(picks_near(&kc, &city, 37.755497, -122.415549, 90.0));
    assert!(picks.len() > 80, "{} buildings", picks.len());

    // On (the default).
    assert!(eo_street::grounding::front_walk_floor() && eo_street::grounding::front_yards(), "on by default");
    assert!(eo_street::grounding::cache_tag().contains("front-yards"));
    let sw = street_world(&city, &elev);
    let (mut houses, mut garages, mut driveways, mut entries, mut paths_n, mut quads) = (0, 0, 0, 0, 0, 0);
    let mut floors_on = vec![];
    for &b in &picks {
        let (floor, _, _) = kit_floor(&kc, &sw, b as u32);
        floors_on.push(floor.y);
        let Some(p) = eo_kit::pipeline::plan_building(&kc.records[b], &kc.world, b as u32, floor.y) else { continue };
        let Some(d) = eo_render::front_yard::plan(&p, &sw, b as u32) else { continue };
        houses += 1;
        garages += d.garages;
        driveways += d.driveways;
        entries += d.entries;
        paths_n += d.paths;
        for q in &d.quads {
            quads += 1;
            for c in &q.corners {
                // on the house's own ground, not in the street's right of way, nor in another building
                let inward = 0.02; // a corner on the line itself
                let (x, z) = (c[0], c[2]);
                let own = sw.buildings.at(x, z).is_none_or(|k| k as usize == b);
                assert!(own, "{}: a yard piece in another building at ({x:.2}, {z:.2})", kc.records[b].id);
                let probe_in = (0..4).all(|k| {
                    let a = k as f64 * std::f64::consts::FRAC_PI_2;
                    sw.in_right_of_way(x + inward * a.cos(), z + inward * a.sin())
                });
                assert!(!probe_in, "{}: a yard piece in the street's right of way at ({x:.2}, {z:.2})", kc.records[b].id);
                // on the paving: no lower than its top, no higher than the tallest piece
                if let Some(top) = sw.paved_at(x, z) {
                    assert!(c[1] >= top - ON_PAVING_TOL_M && c[1] <= top + TALLEST_M + ON_PAVING_TOL_M, "{}: a yard piece at {:.3} over paving at {top:.3}", kc.records[b].id, c[1]);
                }
            }
        }
    }
    eprintln!("on: {houses} houses dressed, {quads} pieces; garage doors {garages} with a driveway {driveways}; entrances {entries} with a path {paths_n}");
    assert!(houses > 40, "{houses} houses dressed");
    assert!(driveways * 10 >= garages * 7, "{driveways} driveways for {garages} garage doors");
    assert!(paths_n * 10 >= entries * 6, "{paths_n} paths for {entries} entrances");

    // Off: nothing dressed, the tag out of the key, the floors as `--front-walk-floor` alone draws them.
    eo_street::grounding::set_front_yards(false);
    assert_eq!(eo_street::grounding::cache_tag(), "front-walk-floor-v5");
    let sw_off = street_world(&city, &elev);
    for &b in &picks {
        if let Some(p) = eo_kit::pipeline::plan_building(&kc.records[b], &kc.world, b as u32, 0.0) {
            assert!(eo_render::front_yard::plan(&p, &sw_off, b as u32).is_none(), "off, nothing is dressed");
        }
    }
    let off: Vec<f64> = picks.iter().map(|&b| kit_floor(&kc, &sw_off, b as u32).0.y).collect();
    let changed = floors_on.iter().zip(&off).filter(|(a, b)| (*a - *b).abs() > 1e-9).count();
    eprintln!("floors moved by the yards: {changed} of {}", picks.len());
    eo_street::grounding::set_front_yards(true);

    // `--frontage-paths`: upgrades entry paths, vestibules & narrow between-building side passages
    // with 4K CC0 materials and beveled border curbs while keeping all geometric invariants intact.
    let k_off = eo_render::kit::tile_cache_key("deadbeef");
    eo_render::front_yard::set_frontage_paths(true);
    let k_on = eo_render::kit::tile_cache_key("deadbeef");
    assert_ne!(k_off, k_on, "frontage_paths must salt kit tile cache key");
    let (mut rich_paths, mut passages, mut rich_quads) = (0usize, 0usize, 0usize);
    for &b in &picks {
        let (floor, _, _) = kit_floor(&kc, &sw, b as u32);
        let Some(p) = eo_kit::pipeline::plan_building(&kc.records[b], &kc.world, b as u32, floor.y) else { continue };
        let Some(d) = eo_render::front_yard::plan(&p, &sw, b as u32) else { continue };
        rich_paths += d.paths;
        passages += d.side_passages;
        for q in &d.quads {
            rich_quads += 1;
            for c in &q.corners {
                let (x, z) = (c[0], c[2]);
                let own = sw.buildings.at(x, z).is_none_or(|k| k as usize == b);
                assert!(own, "{}: frontage-path piece inside another building at ({x:.2}, {z:.2})", kc.records[b].id);
                let probe_in = (0..4).all(|k| {
                    let a = k as f64 * std::f64::consts::FRAC_PI_2;
                    sw.in_right_of_way(x + 0.025 * a.cos(), z + 0.025 * a.sin())
                });
                assert!(!probe_in, "{}: frontage-path piece inside public right of way at ({x:.2}, {z:.2})", kc.records[b].id);
                if let Some(top) = sw.paved_at(x, z) {
                    assert!(c[1] >= top - ON_PAVING_TOL_M && c[1] <= top + TALLEST_M + ON_PAVING_TOL_M, "{}: frontage-path piece at {:.3} over paving at {top:.3}", kc.records[b].id, c[1]);
                }
            }
        }
    }
    eprintln!("frontage-paths: {rich_paths} entry paths, {passages} narrow between-building passages, {rich_quads} pieces");
    assert!(rich_paths >= paths_n, "frontage-paths should preserve/expand entry paths ({rich_paths} vs {paths_n})");
    assert!(passages > 0, "expected narrow between-building side passages in Sunset/Mission blocks");
    assert!(rich_quads > quads, "expected beveled path curbs, aprons, and side passages to add pieces");

    // `--plain-front-paths`: the houses' paths are concrete or brick, without kerbs beside them,
    // from the wall to the walk's own line, on the same ground.
    eo_render::front_yard::set_plain_paths(true);
    assert_ne!(k_on, eo_render::kit::tile_cache_key("deadbeef"), "plain paths have their own tiles");
    let (mut plain_n, mut kerbs) = (0usize, 0usize);
    for &b in &picks {
        let (floor, _, _) = kit_floor(&kc, &sw, b as u32);
        let Some(p) = eo_kit::pipeline::plan_building(&kc.records[b], &kc.world, b as u32, floor.y) else { continue };
        let Some(d) = eo_render::front_yard::plan(&p, &sw, b as u32) else { continue };
        if !eo_render::front_yard::RESIDENTIAL.contains(&p.classified.archetype) || p.classified.has_retail_ground || d.side_passages > 0 {
            continue;
        }
        plain_n += d.paths;
        kerbs += usize::from(d.bed_m == 0.0 && d.quads.iter().any(|q| q.finish == eo_render::front_yard::Finish::StoneKerb));
        for q in &d.quads {
            assert!(!matches!(q.finish, eo_render::front_yard::Finish::FlagstonePath | eo_render::front_yard::Finish::PaverPath), "{}: {:?}", kc.records[b].id, q.finish);
            for c in &q.corners {
                let (x, z) = (c[0], c[2]);
                assert!(sw.buildings.at(x, z).is_none_or(|k| k as usize == b), "{}: a path in another building", kc.records[b].id);
                assert!(!(0..4).all(|k| {
                    let a = k as f64 * std::f64::consts::FRAC_PI_2;
                    sw.in_right_of_way(x + 0.025 * a.cos(), z + 0.025 * a.sin())
                }), "{}: a path in the public right of way", kc.records[b].id);
                if let Some(top) = sw.paved_at(x, z) {
                    assert!(c[1] >= top - ON_PAVING_TOL_M && c[1] <= top + TALLEST_M + ON_PAVING_TOL_M, "{}: a path at {:.3} over paving at {top:.3}", kc.records[b].id, c[1]);
                }
            }
        }
    }
    eprintln!("plain-front-paths: {plain_n} paths, {kerbs} houses without beds that keep a kerb");
    assert!(plain_n > 20 && kerbs == 0, "{plain_n} paths, {kerbs} kerbs");
    eo_render::front_yard::set_plain_paths(false);
    eo_render::front_yard::set_frontage_paths(false);
}
