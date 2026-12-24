//! `--stucco-storey-heights`: on by default (the 1:1 world), keyed, and every
//! stucco row at least as tall as the type's measured section; off, the storeys
//! of before. One test in its own binary: the switch is a process-wide static.

use eo_kit::archetypes::stucco_row;
use eo_kit::city::KitCity;
use eo_kit::pipeline::plan_building;

/// SF Planning's measured section (stucco_row.rs `MEASURED_*`): the lowest garage
/// storey, the upper storey and the lowest parapet and roof zone.
const MIN_FLAT_FRONT_M: f64 = 2.59 + 2.67 + 1.07;

/// (style, pitched, retail, height, storey heights) of a stucco row.
fn plan_of(kc: &KitCity, i: usize) -> Option<(String, bool, bool, f64, Vec<f64>)> {
    let p = plan_building(&kc.records[i], &kc.world, i as u32, 0.0)?;
    if p.classified.archetype != eo_kit::classify::STUCCO_ROW {
        return None;
    }
    let a = &p.spec["archetype"];
    let storeys = p.spec["storeys"].as_array()?.iter().filter_map(|s| s["height"].as_f64()).collect();
    Some((a["style"].to_string(), a["pitched"].as_bool() == Some(true), p.classified.has_retail_ground, p.spec["height"].as_f64()?, storeys))
}

#[test]
fn storey_heights_are_on_by_default_keyed_and_reach_the_measured_section() {
    let _settings = crate::facade_settings();
    assert!(stucco_row::storey_heights(), "on by default");
    let root = eo_kit::repo_root().expect("repo root");
    let (city, kc) = KitCity::load(&root).expect("city");
    // the 37th Avenue block (Outer Sunset), as tests/stucco_variety.rs
    let pf = eo_data::roof_colours::PlanFrame::from_meta(&city.meta);
    let (cx, cz) = pf.to_plan(-122.495712, 37.752461);
    let [cx, cz] = eo_data::groundscale::plan([cx, cz]);
    let picks: Vec<usize> = (0..kc.records.len())
        .filter(|i| !kc.excluded.contains(i))
        .filter(|&i| kc.records[i].polygon.iter().all(|p| (p.x - cx).abs() < 120.0 && (p.z - cz).abs() < 120.0))
        .collect();

    stucco_row::set_storey_heights(false);
    assert!(!eo_kit::rules_cache_tag().contains("stucco-storeys"));
    let off: Vec<_> = picks.iter().filter_map(|&i| plan_of(&kc, i)).collect();
    assert!(off.len() > 30, "{} stucco rows", off.len());
    let short = |v: &[(String, bool, bool, f64, Vec<f64>)]| v.iter().filter(|r| !r.1 && !r.2 && r.3 < MIN_FLAT_FRONT_M - 1e-6).count();
    let median = |v: &[(String, bool, bool, f64, Vec<f64>)]| {
        let mut h: Vec<f64> = v.iter().map(|r| r.3).collect();
        h.sort_by(|a, b| a.partial_cmp(b).unwrap());
        h[h.len() / 2]
    };

    stucco_row::set_storey_heights(true);
    assert!(eo_kit::rules_cache_tag().contains("stucco-storeys-v1"));
    let on: Vec<_> = picks.iter().filter_map(|&i| plan_of(&kc, i)).collect();
    assert_eq!(on.len(), off.len(), "the same houses are stucco rows either way");
    eprintln!(
        "block of {} stucco rows: median height {:.2} -> {:.2} m; flat fronts under the measured {:.2} m: {} -> {}",
        on.len(),
        median(&off),
        median(&on),
        MIN_FLAT_FRONT_M,
        short(&off),
        short(&on)
    );
    assert!(short(&off) > 0, "off, some flat fronts are under the measured section");
    assert_eq!(short(&on), 0, "on, every flat front reaches the measured section");
    for (a, b) in off.iter().zip(&on) {
        assert!(b.3 >= a.3 - 1e-9, "a height lowered {:.2} -> {:.2}", a.3, b.3);
        assert_eq!(a.0, b.0, "the style is the record's either way");
    }

    // Off again: back to the exact plans of before.
    stucco_row::set_storey_heights(false);
    let again: Vec<_> = picks.iter().filter_map(|&i| plan_of(&kc, i)).collect();
    assert_eq!(again, off, "switching off restores every plan");
}
