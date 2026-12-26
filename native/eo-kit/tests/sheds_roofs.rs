//! `--shed-walls` and `--tower-roofs`: sheds take bays, towers take roof plant; off restores the plans.

use eo_kit::city::KitCity;
use eo_kit::lod::{lod1_drops, lod2_drops, triangles_for_part};
use eo_kit::pipeline::plan_building;
use eo_kit::sheds_roofs;

#[test]
fn sheds_take_bays_and_towers_take_roof_plant_and_off_restores_them() {
    let _alone = crate::facade_settings(); // this test flips switches
    assert!(sheds_roofs::cache_tag().is_empty());
    let root = eo_kit::repo_root().expect("repo root");
    let (_city, kc) = KitCity::load(&root).expect("city");
    // (buildings, changed, added triangles to 65 m, 65-170 m, 170-470 m, painted)
    let mut tally = std::collections::BTreeMap::<&str, [usize; 6]>::new();
    for i in (0..kc.records.len()).step_by(7) {
        if kc.excluded.contains(&i) {
            continue;
        }
        let Some(off) = plan_building(&kc.records[i], &kc.world, i as u32, 0.0) else { continue };
        let kind = match off.classified.archetype {
            "industrial-shed" => "shed",
            "downtown-tower" => "tower",
            _ => continue,
        };
        sheds_roofs::set_sheds(true);
        sheds_roofs::set_roofs(true);
        let on = plan_building(&kc.records[i], &kc.world, i as u32, 0.0);
        sheds_roofs::set_sheds(false);
        sheds_roofs::set_roofs(false);
        let on = on.expect("plans");
        let added: Vec<_> = on.plan.parts.iter().filter(|p| matches!(p.meta.get("part").and_then(|v| v.as_str()), Some("shed-wall" | "tower-roof"))).collect();
        if off.plan.parts.len() + added.len() != on.plan.parts.len() {
            let count = |v: &[eo_kit::elevation::Part]| v.iter().fold(std::collections::BTreeMap::<String, i64>::new(), |mut m, p| { *m.entry(p.kind.clone()).or_default() += 1; m });
            let (a, b) = (count(&off.plan.parts), count(&on.plan.parts));
            let mut d = b.clone();
            for (k, v) in &a { *d.entry(k.clone()).or_default() -= v; }
            d.retain(|_, v| *v != 0);
            panic!("{} {kind}: off {} on {} added {} {d:?}", kc.records[i].id, off.plan.parts.len(), on.plan.parts.len(), added.len());
        }
        let t = tally.entry(kind).or_default();
        t[0] += 1;
        t[1] += usize::from(!added.is_empty());
        t[2] += added.iter().map(|p| triangles_for_part(p)).sum::<usize>();
        t[3] += added.iter().filter(|p| !lod1_drops(&p.kind)).map(|p| triangles_for_part(p)).sum::<usize>();
        t[4] += added.iter().filter(|p| !lod2_drops(&p.kind)).map(|p| triangles_for_part(p)).sum::<usize>();
        t[5] += usize::from(on.plan.materials.values().any(|m| m.starts_with("painted-white@")));
    }
    for (kind, t) in &tally {
        let n = t[1].max(1);
        eprintln!("{kind}: {} of {} changed, {} painted; added triangles each: to 65 m {}, 65-170 m {}, 170-470 m {}", t[1], t[0], t[5], t[2] / n, t[3] / n, t[4] / n);
        assert!(t[1] * 3 > t[0], "{kind}: {} of {}", t[1], t[0]);
    }
    assert!(tally.contains_key("shed") && tally.contains_key("tower"));
}
