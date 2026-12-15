//! `--stucco-variety` and `--wall-palette-v2`: opt-in, keyed, and they vary the houses.

use eo_kit::archetypes::stucco_row;
use eo_kit::city::KitCity;
use eo_kit::pipeline::{build_rung, plan_building};
use eo_kit::wall_paint;
use std::collections::BTreeSet;

/// A stucco row's front as the eye reads it: its style, its treatment and its wall paint.
fn front_signature(kc: &KitCity, i: usize) -> Option<(String, String)> {
    let p = plan_building(&kc.records[i], &kc.world, i as u32, 0.0)?;
    if p.classified.archetype != eo_kit::classify::STUCCO_ROW {
        return None;
    }
    let a = &p.spec["archetype"];
    let paint = build_rung(&p, 2).groups.iter().find(|g| g.0.contains("stucco") || g.0.contains("plaster")).and_then(|g| g.1).unwrap_or(0);
    // the features the eye counts: the style, its on/off features, the bay drawn curved, the
    // window frame (numbers such as the parapet's height are left out)
    let mut on: Vec<String> = a["treatment"].as_object().map(|t| t.iter().filter(|(_, v)| v.as_bool() == Some(true)).map(|(k, _)| k.clone()).collect()).unwrap_or_default();
    on.sort();
    let frame = p.spec["materials"]["frame"].as_str().unwrap_or("").to_string();
    Some((format!("{}|{}|curved={}|{}", a["style"], on.join(","), a["curvedBays"], frame), format!("{paint:06x}")))
}

/// Neighbouring houses that both draw a curved bay: stucco rows sorted along their street
/// (front midpoints projected on the front's direction), consecutive ones within 12 m.
fn curved_neighbour_pairs(kc: &KitCity, picks: &[usize]) -> (usize, usize, usize) {
    let mut rows: Vec<(i64, f64, bool)> = vec![];
    for &i in picks {
        let Some(p) = plan_building(&kc.records[i], &kc.world, i as u32, 0.0) else { continue };
        if p.classified.archetype != eo_kit::classify::STUCCO_ROW {
            continue;
        }
        let Some(fe) = p.frame.edge_for_role("front") else { continue };
        // one street side: the front's dominant axis, the side it faces, a 25 m band across
        let ns = fe.u.z.abs() > fe.u.x.abs();
        let (across, along, facing) = if ns { (fe.midpoint.x, fe.midpoint.z, fe.n.x > 0.0) } else { (fe.midpoint.z, fe.midpoint.x, fe.n.z > 0.0) };
        let street = ((across / 25.0).round() as i64) * 4 + (ns as i64) * 2 + facing as i64;
        rows.push((street, along, p.spec["archetype"]["curvedBays"].as_bool() == Some(true)));
    }
    rows.sort_by(|a, b| (a.0, a.1).partial_cmp(&(b.0, b.1)).unwrap());
    let (mut pairs, mut both) = (0, 0);
    for w in rows.windows(2) {
        if w[0].0 == w[1].0 && (w[1].1 - w[0].1) < 12.0 {
            pairs += 1;
            if w[0].2 && w[1].2 {
                both += 1;
            }
        }
    }
    (rows.iter().filter(|r| r.2).count(), pairs, both)
}

#[test]
fn variety_and_palette_are_opt_in_keyed_and_vary_the_block() {
    let root = eo_kit::repo_root().expect("repo root");
    let (city, kc) = KitCity::load(&root).expect("city");
    // The 37th Avenue block's neighbourhood (Outer Sunset): every stucco row within 120 m of
    // the middle of the block between Noriega and Ortega.
    let pf = eo_data::roof_colours::PlanFrame::from_meta(&city.meta);
    let (cx, cz) = pf.to_plan(-122.495712, 37.752461);
    let [cx, cz] = eo_data::groundscale::plan([cx, cz]);
    let picks: Vec<usize> = (0..kc.records.len())
        .filter(|i| !kc.excluded.contains(i))
        .filter(|&i| kc.records[i].polygon.iter().all(|p| (p.x - cx).abs() < 120.0 && (p.z - cz).abs() < 120.0))
        .collect();
    assert!(picks.len() > 40, "{} buildings near the block", picks.len());

    let _settings = crate::facade_settings();
    // Off (the default): no tags, and the plans are as they were.
    stucco_row::set_variety(false);
    wall_paint::set_palette_v2(false);
    assert!(!eo_kit::rules_cache_tag().contains("stucco-variety"));
    assert!(!wall_paint::cache_tag().contains("palette-v2"));
    let off: Vec<_> = picks.iter().filter_map(|&i| front_signature(&kc, i)).collect();
    assert!(off.len() > 30, "{} stucco rows", off.len());
    let curved_off = curved_neighbour_pairs(&kc, &picks);

    // On: both join the tile cache key, and the block's fronts and paints spread out.
    stucco_row::set_variety(true);
    wall_paint::set_palette_v2(true);
    assert!(eo_kit::rules_cache_tag().contains("stucco-variety-v1"));
    assert!(wall_paint::cache_tag().contains("palette-v2"));
    let on: Vec<_> = picks.iter().filter_map(|&i| front_signature(&kc, i)).collect();
    assert_eq!(on.len(), off.len(), "the same houses are stucco rows either way");
    let curved_on = curved_neighbour_pairs(&kc, &picks);
    eprintln!(
        "curved bays {} -> {}; neighbour pairs {}, both curved {} -> {}",
        curved_off.0, curved_on.0, curved_on.1, curved_off.2, curved_on.2
    );
    assert!(curved_on.2 * 3 <= curved_off.2, "both-curved neighbours {} -> {}", curved_off.2, curved_on.2);
    assert!(curved_on.0 * 3 >= curved_off.0, "curved bays stay common: {} -> {}", curved_off.0, curved_on.0);
    let fronts = |v: &[(String, String)]| v.iter().map(|s| s.0.clone()).collect::<BTreeSet<_>>().len();
    let paints = |v: &[(String, String)]| v.iter().map(|s| s.1.clone()).collect::<BTreeSet<_>>().len();
    let pale = |v: &[(String, String)]| {
        v.iter()
            .filter(|s| {
                let c = u32::from_str_radix(&s.1, 16).unwrap_or(0);
                let (r, g, b) = ((c >> 16) & 255, (c >> 8) & 255, c & 255);
                r.min(g).min(b) > 225 // a near-white wall on the primer
            })
            .count()
    };
    eprintln!(
        "block of {} stucco rows: distinct fronts {} -> {}, distinct paints {} -> {}, near-white walls {} -> {}",
        on.len(),
        fronts(&off),
        fronts(&on),
        paints(&off),
        paints(&on),
        pale(&off),
        pale(&on)
    );
    assert!(fronts(&on) >= fronts(&off) * 2, "fronts {} -> {}", fronts(&off), fronts(&on));
    assert!(pale(&on) < pale(&off), "near-white walls {} -> {}", pale(&off), pale(&on));

    // Off again: back to the exact plans of before.
    stucco_row::set_variety(false);
    wall_paint::set_palette_v2(false);
    let again: Vec<_> = picks.iter().filter_map(|&i| front_signature(&kc, i)).collect();
    assert_eq!(again, off, "switching off restores every plan");
}
