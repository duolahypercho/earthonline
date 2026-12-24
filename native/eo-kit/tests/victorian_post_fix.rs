//! A Victorian stoop's porch posts run from the stoop top to the hood over the
//! door on any ground (frontage design v2, D1). The opening record's y0 already
//! holds the plan's base_y; adding it again ran every post up to the roof line
//! on ground above 0 (before frames, defect 4). A building planned on higher
//! ground is the same building moved up: its posts move with it and keep
//! their height.

use eo_kit::city::KitCity;
use eo_kit::pipeline::plan_building;

/// The base height the second plan stands on (any ground above 0 shows the
/// double lift; this is the determinism test's).
const RAISED_BASE_M: f64 = 12.5;

fn posts(p: &eo_kit::elevation::Plan) -> Vec<(f64, f64)> {
    p.parts.iter().filter(|q| q.meta.get("part").and_then(|v| v.as_str()) == Some("porch-post")).map(|q| (q.y0, q.y1)).collect()
}

#[test]
fn victorian_porch_posts_move_with_the_ground() {
    let _still = crate::settings_still();
    assert!(eo_kit::archetypes::victorian_row::post_fix(), "on by default");
    assert!(eo_kit::rules_cache_tag().contains("victorian-post-fix-v1"));
    let root = eo_kit::repo_root().expect("repo root");
    let (_city, kc) = KitCity::load(&root).expect("city");
    let (mut rows, mut with_posts, mut tallest) = (0, 0, 0f64);
    for i in (0..kc.records.len()).step_by(7) {
        if kc.excluded.contains(&i) {
            continue;
        }
        let Some(flat) = plan_building(&kc.records[i], &kc.world, i as u32, 0.0) else { continue };
        if flat.classified.archetype != eo_kit::classify::VICTORIAN_ROW {
            continue;
        }
        rows += 1;
        let low = posts(&flat.plan);
        if low.is_empty() {
            continue;
        }
        with_posts += 1;
        let raised = plan_building(&kc.records[i], &kc.world, i as u32, RAISED_BASE_M).expect("plans");
        let high = posts(&raised.plan);
        let id = &kc.records[i].id;
        assert_eq!(low.len(), high.len(), "{id}: post count");
        for (a, b) in low.iter().zip(&high) {
            assert!((b.0 - a.0 - RAISED_BASE_M).abs() < 1e-9 && (b.1 - a.1 - RAISED_BASE_M).abs() < 1e-9, "{id}: post {a:?} at base 0 is {b:?} at base {RAISED_BASE_M}");
            let roof = RAISED_BASE_M + raised.plan.envelope.roof_top;
            assert!(b.1 < roof, "{id}: post top {:.2} reaches the roof {roof:.2}", b.1);
            tallest = tallest.max(a.1 - a.0);
        }
    }
    eprintln!("{rows} victorian rows sampled, {with_posts} with porch posts; tallest post {tallest:.2} m");
    assert!(with_posts > 20, "{with_posts} of {rows} rows have porch posts");
}
