//! `--front-walk-floor` (on by default since 2026-12-03) on the 37th Avenue block (Outer Sunset, Noriega to
//! Ortega), where the owner found houses sunk below the walk with a strip of
//! lowered ground against their wall. No GPU. One test in its own binary: the
//! switch is a process-wide static.
//!
//! Off, some houses stand well below the walk beside their front (a front yard
//! paved only to the line between the facades met at a span's ends, or a
//! stepped front whose projection reads the unpaved ground inside its outline).
//! On, every house with a street front stands within BURIED_TOL_M of the walk
//! or above it, no floor is lowered, and switching it off again restores every
//! floor.

use eo_kit::city::KitCity;
use eo_render::kit::kit_floor;
use eo_street::{BuildingIndex, StreetCity, StreetOptions, StreetWorld, Terrain};
use std::sync::Arc;

/// As eo-render/tests/grounding.rs: a third of the 6 in kerb, the step a
/// doorway threshold hides.
const BURIED_TOL_M: f64 = 0.05;
/// The off run's own deepest house must be at least this far below the walk
/// (the defect the switch mends is there to be mended).
const SUNK_OFF_M: f64 = 0.3;
/// A floor "lowered" by less than this is float noise, not the rule.
const LOWER_NOISE_M: f64 = 0.001;

fn street_world(city: &eo_data::City, elev: &eo_data::ElevationGrid) -> StreetWorld {
    let o = StreetOptions::load().unwrap();
    let lift = o.open_ground_lift;
    let rings: Vec<Vec<[f64; 2]>> = city.buildings.iter().map(|b| b.ring.iter().map(|p| [p[0] as f64, p[1] as f64]).collect()).collect();
    StreetWorld::build(o, StreetCity::load().unwrap(), Terrain { grid: Arc::new(elev.clone()), carpet_lift: lift }, BuildingIndex::new(rings))
}

/// Each house's floor and, beside a street front, the walk level in front of it.
fn floors(kc: &KitCity, sw: &StreetWorld, picks: &[usize]) -> Vec<(f64, Option<f64>)> {
    picks
        .iter()
        .map(|&b| {
            let (floor, _, front) = kit_floor(kc, sw, b as u32);
            let walk = front.and_then(|e| {
                let mid = [e.start[0] + e.u[0] * e.length * 0.5, e.start[1] + e.u[1] * e.length * 0.5];
                (0..250).find_map(|k| {
                    let d = k as f64 * 0.1;
                    sw.walk_level_beside(mid[0] + e.n[0] * d, mid[1] + e.n[1] * d, None)
                })
            });
            (floor.y, walk)
        })
        .collect()
}

#[test]
fn front_walk_floor_lifts_the_sunk_houses_and_off_restores_them() {
    let paths = eo_data::DataPaths::discover().unwrap();
    let city = eo_data::City::load(&paths).unwrap();
    let elev = eo_data::ElevationGrid::load(&paths).unwrap();
    let tenancy = eo_kit::tenancy::Tenancy::load(&paths.repo_root).unwrap();
    let kc = KitCity::build(&city, &tenancy, &eo_kit::city::load_exclusions());
    let pf = eo_data::roof_colours::PlanFrame::from_meta(&city.meta);
    let (cx, cz) = pf.to_plan(-122.495712, 37.752461);
    let [cx, cz] = eo_data::groundscale::plan([cx, cz]);
    let picks: Vec<usize> = (0..kc.records.len())
        .filter(|i| !kc.excluded.contains(i))
        .filter(|&i| kc.records[i].polygon.iter().all(|p| (p.x - cx).abs() < 120.0 && (p.z - cz).abs() < 120.0))
        .collect();
    assert!(picks.len() > 40, "{} buildings near the block", picks.len());

    // (`--front-yards`, on by default, runs the paving on to set-back facades: this test
    // holds `--front-walk-floor` alone, as PR #54 drew it)
    eo_street::grounding::set_front_yards(false);
    eo_street::grounding::set_front_walk_floor(false);
    assert_eq!(eo_street::grounding::cache_tag(), "");
    let off = floors(&kc, &street_world(&city, &elev), &picks);
    let sunk = |v: &[(f64, Option<f64>)]| v.iter().filter_map(|(f, w)| w.map(|w| w - f)).fold(f64::MIN, f64::max);
    let fronted = off.iter().filter(|r| r.1.is_some()).count();
    eprintln!("{fronted} houses with a walk before their front; deepest below its walk: off {:.2} m", sunk(&off));
    assert!(fronted > 30, "{fronted} houses with a walk before their front");
    assert!(sunk(&off) >= SUNK_OFF_M, "off, the deepest house is {:.2} m below its walk", sunk(&off));

    // On (a new street world: its tiles are drawn with the switch as it stands).
    eo_street::grounding::set_front_walk_floor(true);
    assert_eq!(eo_street::grounding::cache_tag(), "front-walk-floor-v5");
    let on = floors(&kc, &street_world(&city, &elev), &picks);
    eprintln!("on {:.2} m", sunk(&on));
    assert!(sunk(&on) <= BURIED_TOL_M, "on, a house is {:.2} m below its walk", sunk(&on));
    // A street-front floor is never lowered (to a millimetre: the frontage drawn in
    // more pieces moves the drawn surface's heights by float noise where nothing else
    // changed), except down to its own walk: a front whose drawn surface read ground
    // standing over the walk, now paved at the walk's level (since `--row-front-floor`
    // measures each stucco row at its real front, one house on this block,
    // ds148667, comes down 5 cm, from 8 to 3 cm over its walk). Never under the walk. A building with
    // no street front stands on the lowest ground round it, which moves where the
    // frontage now stops at the facades instead of running on past them into the gaps
    // between buildings: reported, not failed.
    let mut moved: f64 = 0.0;
    for (k, (a, b)) in off.iter().zip(&on).enumerate() {
        if let Some(walk) = a.1 {
            let onto_walk = b.0 >= walk - LOWER_NOISE_M;
            if b.0 < a.0 - LOWER_NOISE_M {
                eprintln!("{}: floor {:.4} -> {:.4}, walk {walk:.4}", kc.records[picks[k]].id, a.0, b.0);
            }
            assert!(b.0 >= a.0 - LOWER_NOISE_M || onto_walk, "{}: floor lowered {:.4} -> {:.4} under its walk {walk:.4}", kc.records[picks[k]].id, a.0, b.0);
        } else {
            moved = moved.max((b.0 - a.0).abs());
        }
    }
    eprintln!("buildings without a walk before their front: floors moved by at most {moved:.3} m");

    // Off again: every floor as before.
    eo_street::grounding::set_front_walk_floor(false);
    let again = floors(&kc, &street_world(&city, &elev), &picks);
    assert_eq!(again, off, "switching off restores every floor");
}
