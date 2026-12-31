//! `--victorian-detail`: every Victorian row gets the ornament by its own
//! proportions, the distance levels keep what carries colour and silhouette,
//! and off restores the plans.

use eo_kit::archetypes::victorian_ornament;
use eo_kit::city::KitCity;
use eo_kit::lod::{lod1_drops, lod2_drops, triangles_for_part};
use eo_kit::pipeline::plan_building;

#[test]
fn victorian_ornament_is_off_until_asked_and_dresses_every_row() {
    let _still = crate::settings_still();
    assert!(!victorian_ornament::enabled() && !eo_kit::rules_cache_tag().contains("victorian-detail"));
    let root = eo_kit::repo_root().expect("repo root");
    let (_city, kc) = KitCity::load(&root).expect("city");
    let (mut rows, mut dressed, mut tris, mut near, mut mid, mut before) = (0usize, 0usize, 0usize, 0usize, 0usize, 0usize);
    let mut most = 0usize;
    for i in (0..kc.records.len()).step_by(11) {
        if kc.excluded.contains(&i) {
            continue;
        }
        let Some(off) = plan_building(&kc.records[i], &kc.world, i as u32, 0.0) else { continue };
        if off.classified.archetype != eo_kit::classify::VICTORIAN_ROW {
            continue;
        }
        victorian_ornament::set_enabled(true);
        let on = plan_building(&kc.records[i], &kc.world, i as u32, 0.0);
        victorian_ornament::set_enabled(false);
        let on = on.expect("plans");
        rows += 1;
        let added: Vec<_> = on.plan.parts.iter().filter(|p| p.kind.starts_with("vic-")).collect();
        assert!(off.plan.parts.iter().all(|p| !p.kind.starts_with("vic-")));
        assert_eq!(off.plan.parts.len() + added.len(), on.plan.parts.len(), "it only adds");
        if added.is_empty() {
            continue;
        }
        dressed += 1;
        let cost: usize = added.iter().map(|p| triangles_for_part(p)).sum();
        tris += cost;
        most = most.max(cost);
        before += off.plan.parts.iter().map(triangles_for_part).sum::<usize>();
        near += added.iter().filter(|p| !lod1_drops(&p.kind)).map(|p| triangles_for_part(p)).sum::<usize>();
        mid += added.iter().filter(|p| !lod2_drops(&p.kind)).map(|p| triangles_for_part(p)).sum::<usize>();
        let top = on.plan.envelope.roof_top + on.plan.envelope.roof_plant_allowance + 0.05;
        for p in &added {
            assert!(p.y1 <= top && p.y0 >= -0.2, "{}: {} {:.2}..{:.2} past {top:.2}", kc.records[i].id, p.kind, p.y0, p.y1);
        }
    }
    let n = dressed.max(1);
    eprintln!(
        "victorian ornament: {dressed} of {rows} rows; added triangles a house: to 65 m {}, 65-170 m {}, 170-470 m {}, most {most}; the house before {}",
        tris / n,
        near / n,
        mid / n,
        before / n
    );
    assert!(rows > 50 && dressed * 10 >= rows * 9, "{dressed} of {rows}");
    // the postcard row has its porches, posts and stairs, and nothing hangs in front of its glass.
    victorian_ornament::set_enabled(true);
    for (i, r) in kc.records.iter().enumerate() {
        if !r.id.ends_with("261412879") && !r.id.ends_with("261412894") {
            continue;
        }
        let p = plan_building(r, &kc.world, i as u32, 0.0).expect("plans");
        for kind in ["vic-porch", "stoop", "canopy-rod", "vic-casing"] {
            assert!(p.plan.parts.iter().any(|q| q.kind == kind), "{}: no {kind}", r.id);
        }
        assert!(p.plan.parts.iter().all(|q| q.kind != "vic-curtain" && q.slot != "fabric"));
    }
    victorian_ornament::set_enabled(false);
    assert!(lod1_drops("vic-fret") && !lod1_drops("vic-curtain") && lod2_drops("vic-curtain") && lod2_drops("vic-casing"));
    assert!(!lod2_drops("vic-accent") && !lod2_drops("vic-porch"));
}
