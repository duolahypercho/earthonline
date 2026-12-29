//! `--tower-records`: the tallest towers' walls, printed, and their spread of lightness.

use eo_kit::city::KitCity;
use eo_kit::pipeline::plan_building;
use eo_kit::typology;

/// Lightness (CIE L*) of the wall name's `@rrggbb`.
fn lightness(name: &str) -> Option<f64> {
    let hex = u32::from_str_radix(name.split('@').nth(1)?, 16).ok()?;
    let lin = |c: u32| {
        let v = f64::from(c & 255) / 255.0;
        if v <= 0.04045 { v / 12.92 } else { ((v + 0.055) / 1.055).powf(2.4) }
    };
    let y = 0.2126 * lin(hex >> 16) + 0.7152 * lin(hex >> 8) + 0.0722 * lin(hex);
    Some(116.0 * y.cbrt() - 16.0)
}

#[test]
fn the_sixty_tallest_towers_differ_and_take_a_top_form() {
    let _alone = crate::facade_settings(); // this test flips a switch
    assert!(!typology::records());
    let root = eo_kit::repo_root().expect("repo root");
    let (_city, kc) = KitCity::load(&root).expect("city");
    typology::set_records(true);
    let (mut towers, mut topped) = (Vec::new(), 0usize);
    for i in 0..kc.records.len() {
        if kc.excluded.contains(&i) || kc.records[i].height < 60.0 {
            continue;
        }
        let Some(p) = plan_building(&kc.records[i], &kc.world, i as u32, 0.0) else { continue };
        if p.classified.archetype != "downtown-tower" {
            continue;
        }
        let wall = p.plan.materials.get("wall").cloned().unwrap_or_default();
        let glass = p.plan.materials.get("glass").cloned().unwrap_or_default();
        let ring = p.plan.parts.iter().filter(|q| q.meta.get("part").and_then(|v| v.as_str()) == Some("tower-top")).count();
        let allowed = p.plan.envelope.roof_top + p.plan.envelope.roof_plant_allowance + 0.1;
        assert!(p.plan.parts.iter().all(|q| q.kind != "roof-crown" || q.y1 <= allowed), "{}: a top over its allowance", kc.records[i].id);
        topped += usize::from(ring > 0);
        towers.push((kc.records[i].height, kc.records[i].id.clone(), wall, glass));
    }
    typology::set_records(false);
    eprintln!("towers with a top form: {topped} of {}", towers.len());
    assert!(topped * 10 > towers.len() * 8, "{topped} of {}", towers.len());
    towers.sort_by(|a, b| b.0.total_cmp(&a.0));
    towers.truncate(60);
    let mut bands = [0usize; 4]; // L* under 35, to 55, to 75, over
    for (h, id, wall, glass) in &towers {
        let l = lightness(wall).unwrap_or(f64::NAN);
        eprintln!("{h:6.1} m {id:28} L* {l:5.1} {wall:24} {glass}");
        if l.is_finite() {
            bands[if l < 35.0 { 0 } else if l < 55.0 { 1 } else if l < 75.0 { 2 } else { 3 }] += 1;
        }
    }
    eprintln!("lightness bands of {}: under 35 {}, 35-55 {}, 55-75 {}, over 75 {}", towers.len(), bands[0], bands[1], bands[2], bands[3]);
    // (the share of dark towers follows the researched table; printed above, not asserted)
    assert!(towers.len() == 60 && bands.iter().all(|&n| n >= 6), "{bands:?}");
}
