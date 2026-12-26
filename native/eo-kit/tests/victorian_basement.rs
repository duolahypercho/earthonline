//! `--victorian-clad-basement`: on by default and keyed, the raised basement
//! under a Victorian's street fronts (the plinth from the ground up to the main
//! floor) is drawn in the house's own wall finish, as the storeys over it are,
//! not in the bare cast-stone base (frontage before frames, defect 2). Off, the
//! plans of before. Nothing else in a plan changes: the same parts, sizes and
//! places, only the street fronts' plinth slot. The switch is a process-wide
//! static: run by filter with `--test-threads 1`, as the other switch tests.

use eo_kit::city::KitCity;
use eo_kit::elevation::Plan;
use eo_kit::pipeline::plan_building;

/// A plan's parts, comparable (Part has no PartialEq), with the slot left out.
fn shapes(plan: &Plan) -> Vec<String> {
    plan.parts.iter().chain(plan.stoop_parts.iter()).map(|p| format!("{} {:?} {:?} {:?} {:?} {:?} {:?} {:?} {}", p.kind, p.s0, p.s1, p.y0, p.y1, p.w0, p.w1, p.edge, p.meta)).collect()
}

/// The street fronts' edges of a planned Victorian (its front and second street front).
fn street_edges(p: &eo_kit::pipeline::Planned) -> Vec<usize> {
    let mut v: Vec<usize> = p.frame.edge_for_role("front").map(|e| e.index).into_iter().collect();
    v.extend(p.frame.edges_for_role("front-secondary").iter().map(|e| e.index));
    v
}

#[test]
fn victorian_clad_basement_is_on_keyed_and_off_restores_the_plans() {
    let _settings = crate::facade_settings();
    use eo_kit::archetypes::victorian_row as vr;
    assert!(vr::clad_basement(), "on by default");
    assert!(eo_kit::rules_cache_tag().contains("victorian-clad-basement-v1"));
    let root = eo_kit::repo_root().expect("repo root");
    let (_city, kc) = KitCity::load(&root).expect("city");
    let picks: Vec<usize> = (0..kc.records.len()).step_by(5).filter(|i| !kc.excluded.contains(i)).collect();
    let plan_all = |on: bool| {
        vr::set_clad_basement(on);
        picks
            .iter()
            .filter_map(|&i| plan_building(&kc.records[i], &kc.world, i as u32, 0.0))
            .filter(|p| p.classified.archetype == eo_kit::classify::VICTORIAN_ROW)
            .collect::<Vec<_>>()
    };
    let off = plan_all(false);
    assert!(!eo_kit::rules_cache_tag().contains("victorian-clad-basement"), "off, the key is as before");
    let on = plan_all(true);
    assert!(eo_kit::rules_cache_tag().contains("victorian-clad-basement-v1"));
    assert_eq!(off.len(), on.len());
    let (mut rows, mut clad, mut finishes) = (0, 0, std::collections::BTreeMap::<String, usize>::new());
    for (a, b) in off.iter().zip(&on) {
        let id = &b.plan.id;
        assert_eq!(a.plan.id, b.plan.id);
        assert_eq!(shapes(&a.plan), shapes(&b.plan), "{id}: only slots change");
        rows += 1;
        let fronts = street_edges(b);
        let mut changed = 0;
        for (pa, pb) in a.plan.parts.iter().zip(&b.plan.parts) {
            if pa.slot == pb.slot {
                continue;
            }
            // only the elevation's plinth under a street front changes: off the
            // archetype's cast-stone base, on the wall finish over it (a shop
            // front's own water-table plinth, shop_ground.rs, keeps its base)
            assert!(pb.kind == "plinth" && pb.edge.is_some_and(|e| fronts.contains(&e)), "{id}: {} {:?} changed slot", pb.kind, pb.edge);
            assert_eq!((pa.slot.as_str(), pb.slot.as_str()), ("base", "wall"), "{id}");
            assert!((pb.s0, pb.y0) == (0.0, 0.0), "{id}: the plinth runs from the edge's start at the ground");
            changed += 1;
        }
        let floor = b.plan.storeys.first().map(|s| s.y0).unwrap_or(0.0);
        let retail = b.spec.pointer("/archetype/retail").and_then(|v| v.as_bool()).unwrap_or(false);
        if floor > 1e-4 && !retail {
            assert!(changed >= 1, "{id}: a raised floor {floor:.2} m over a street front with no clad plinth");
        }
        if changed > 0 {
            let wall = b.plan.material("wall").expect("a wall finish");
            assert_ne!(Some(wall), b.plan.material("base"), "{id}: the wall is not the base finish");
            *finishes.entry(wall.to_string()).or_default() += changed;
            clad += changed;
        }
    }
    eprintln!("{rows} victorian rows sampled; {clad} street-front plinths clad, by finish {finishes:?}");
    assert!(rows > 100 && clad > 100, "{clad} plinths over {rows} rows");
}
