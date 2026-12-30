//! `--facade-orders`: blocks take the parts of their age; off restores the plans.

use eo_kit::city::KitCity;
use eo_kit::facade_orders::{self, Era};
use eo_kit::lod::{lod1_drops, lod2_drops, triangles_for_part};
use eo_kit::pipeline::plan_building;

#[test]
fn facade_orders_dress_blocks_by_their_age_and_off_restores_them() {
    let _alone = crate::facade_settings(); // this test flips switches
    assert!(!facade_orders::enabled() && !eo_kit::rules_cache_tag().contains("facade-orders"));
    assert_eq!(facade_orders::era("civic-concrete", 1925.0), Era::PreWar);
    assert_eq!(facade_orders::era("civic-concrete", 1972.0), Era::Frame);
    assert_eq!(facade_orders::era("bay-window-apartment", 0.0), Era::PreWar);
    let root = eo_kit::repo_root().expect("repo root");
    let (_city, kc) = KitCity::load(&root).expect("city");
    let (mut blocks, mut dressed, mut all, mut near, mut far) = (0usize, 0usize, 0usize, 0usize, 0usize);
    for i in (0..kc.records.len()).step_by(11) {
        if kc.excluded.contains(&i) {
            continue;
        }
        let Some(off) = plan_building(&kc.records[i], &kc.world, i as u32, 0.0) else { continue };
        let kinds = ["bay-window-apartment", "civic-concrete", "retail-strip", "soma-warehouse", "downtown-tower"];
        if !kinds.contains(&off.classified.archetype) {
            continue;
        }
        facade_orders::set_enabled(true);
        let on = plan_building(&kc.records[i], &kc.world, i as u32, 0.0);
        facade_orders::set_enabled(false);
        let on = on.expect("plans");
        blocks += 1;
        let added: Vec<_> = on.plan.parts.iter().filter(|p| p.meta.get("part").and_then(|v| v.as_str()) == Some("facade-order")).collect();
        assert_eq!(off.plan.parts.len() + added.len(), on.plan.parts.len(), "it only adds");
        if added.is_empty() {
            continue;
        }
        dressed += 1;
        all += added.iter().map(|p| triangles_for_part(p)).sum::<usize>();
        near += added.iter().filter(|p| !lod1_drops(&p.kind)).map(|p| triangles_for_part(p)).sum::<usize>();
        far += added.iter().filter(|p| !lod2_drops(&p.kind)).map(|p| triangles_for_part(p)).sum::<usize>();
        for p in &added {
            assert!(p.y1 <= on.plan.envelope.roof_top + on.plan.envelope.roof_plant_allowance + 0.1, "{}: {} to {:.1}", kc.records[i].id, p.kind, p.y1);
        }
    }
    let n = dressed.max(1);
    eprintln!("facade orders: {dressed} of {blocks} blocks; added triangles a block: to 65 m {}, 65-170 m {}, 170-470 m {}", all / n, near / n, far / n);
    assert!(dressed * 3 > blocks, "{dressed} of {blocks}");
}
