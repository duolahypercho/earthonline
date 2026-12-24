//! `--ground-level`'s stucco storeys: off by default and keyed; on, a city
//! sample of stucco rows has no upper storey over the band's top (3.05 m) where
//! the old stack drew up to about 5 m, the measured house (ds91422, the scale
//! card's pose a) keeps its 2.67 m upper storey, and no upper window's head
//! stands more than 0.6 m under the next floor; off again, the plans of
//! before. One test in its own binary: the switches are process-wide statics.

use eo_kit::archetypes::stucco_row;
use eo_kit::city::KitCity;
use eo_kit::pipeline::plan_building;

/// The band's top (stucco_row.rs `UPPER_BAND_M`).
const UPPER_MAX_M: f64 = 3.05;

/// (retail, height, storey heights, upper window heads) of a stucco row.
type Row = (bool, f64, Vec<f64>, Vec<f64>);

fn plan_of(kc: &KitCity, i: usize) -> Option<Row> {
    let p = plan_building(&kc.records[i], &kc.world, i as u32, 0.0)?;
    if p.classified.archetype != eo_kit::classify::STUCCO_ROW {
        return None;
    }
    let storeys: Vec<f64> = p.spec["storeys"].as_array()?.iter().filter_map(|s| s["height"].as_f64()).collect();
    let mut heads = vec![];
    for bay in p.spec["elevations"]["front"]["bays"].as_array().into_iter().flatten() {
        for (k, v) in bay["storeys"].as_object().into_iter().flatten() {
            if k != "0" {
                if let Some(h) = v["head"].as_f64() {
                    heads.push(h);
                }
            }
        }
    }
    Some((p.classified.has_retail_ground, p.spec["height"].as_f64()?, storeys, heads))
}

#[test]
fn ground_level_storeys_stay_in_the_band_keyed_and_off_by_default() {
    let _settings = crate::facade_settings();
    assert!(!stucco_row::ground_level_storeys(), "off by default");
    assert!(!eo_kit::rules_cache_tag().contains("ground-level-storeys"));
    let root = eo_kit::repo_root().expect("repo root");
    let (_city, kc) = KitCity::load(&root).expect("city");
    let ds91422 = kc.records.iter().position(|r| r.id == "sf-building-ds91422");
    let mut picks: Vec<usize> = (0..kc.records.len()).filter(|i| !kc.excluded.contains(i)).step_by(23).collect();
    picks.extend(ds91422);
    let off: Vec<(usize, Row)> = picks.iter().filter_map(|&i| plan_of(&kc, i).map(|r| (i, r))).collect();
    assert!(off.len() > 500, "{} stucco rows", off.len());

    stucco_row::set_ground_level_storeys(true);
    assert!(eo_kit::rules_cache_tag().contains("ground-level-storeys-v1"));
    let on: Vec<(usize, Row)> = picks.iter().filter_map(|&i| plan_of(&kc, i).map(|r| (i, r))).collect();
    assert_eq!(on.len(), off.len(), "the same houses are stucco rows either way");
    let tall = |v: &[(usize, Row)]| v.iter().filter(|(_, r)| !r.0 && r.2.iter().skip(1).any(|&h| h > 3.2)).count();
    let two = |v: &[(usize, Row)]| v.iter().filter(|(_, r)| !r.0 && r.2.len() > 2).count();
    let drop: Vec<f64> = off.iter().zip(&on).filter(|(a, _)| !a.1.0).map(|(a, b)| a.1.1 - b.1.1).collect();
    let max_drop = drop.iter().copied().fold(0.0f64, f64::max);
    eprintln!(
        "{} stucco rows: an upper storey over 3.2 m {} -> {}; two or more upper storeys {} -> {}; drawn front lowered at most {:.2} m",
        on.len(),
        tall(&off),
        tall(&on),
        two(&off),
        two(&on),
        max_drop
    );
    assert!(tall(&off) > 0, "off, some rows have a tall upper storey");
    for (i, r) in &on {
        if r.0 || r.2.len() < 2 {
            continue;
        }
        for &h in &r.2[1..] {
            assert!(h <= UPPER_MAX_M + 1e-9, "record {i}: an upper storey of {h:.2} m");
        }
        for &head in &r.3 {
            // the wall over an upper window's head within its storey: never a band over 0.6 m
            assert!(r.2[1..].iter().all(|&h| h - head <= 0.6 + 1e-9), "record {i}: a head at {head:.3} m in storeys {:?}", r.2);
        }
    }
    // about half a storey at most (a pitched roof's rise takes the rest up to the record's peak)
    assert!(max_drop < 1.5, "a front lowered by {max_drop:.2} m, more than about half a storey");
    if let Some(i) = ds91422 {
        let r = &on.iter().find(|(k, _)| *k == i).expect("ds91422 is a stucco row").1;
        assert!(r.2.len() >= 2 && (r.2[1] - 2.67).abs() <= 0.03 * 2.67, "ds91422's upper storey {:?}", r.2);
    }

    // Off again: back to the exact plans of before.
    stucco_row::set_ground_level_storeys(false);
    let again: Vec<(usize, Row)> = picks.iter().filter_map(|&i| plan_of(&kc, i).map(|r| (i, r))).collect();
    assert_eq!(again, off, "switching off restores every plan");
}
