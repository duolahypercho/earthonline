//! `--real-doors`: on by default, keyed, every sampled entrance leaf at least the
//! standard 6'8" (2.03 m) and no base plinth across a ground door, garage door or
//! shop front; off, the plans of before. One test in its own binary: the switch is
//! a process-wide static.

use eo_kit::city::KitCity;
use eo_kit::elevation::{self, DOOR_LEAF_M, DOOR_LEAF_TOLERANCE_M, Plan};
use eo_kit::pipeline::plan_building;
use std::collections::BTreeMap;

/// IRC R311.2: the egress door's least clear height, 78 in.
const IRC_EGRESS_CLEAR_M: f64 = 78.0 * 0.0254;

/// The door leaves of a plan, (archetype-free) heights: each entrance leaf is its
/// tallest `door-leaf` part by aperture and leaf (its rails and kick plate are shorter),
/// an Edwardian porch door its `door-leaf` part; narrow or transom-high pieces are not leaves.
fn leaves(plan: &Plan) -> Vec<f64> {
    let mut groups: BTreeMap<String, (f64, f64, f64)> = BTreeMap::new();
    for p in plan.parts.iter().chain(plan.stoop_parts.iter()) {
        let key = if p.kind == "door-leaf" {
            p.meta.get("aperture").and_then(|a| a.as_str()).map(|a| format!("{a}#{}", p.meta.get("leaf").map(|l| l.to_string()).unwrap_or_default()))
        } else if p.meta.get("part").and_then(|v| v.as_str()) == Some("door-leaf") {
            Some(format!("porch:{:?}:{:?}#{}", p.edge, p.bay, p.meta.get("door").map(|l| l.to_string()).unwrap_or_default()))
        } else {
            None
        };
        let Some(k) = key else { continue };
        let g = groups.entry(k).or_insert((0.0, f64::MAX, f64::MIN));
        g.0 = g.0.max(p.y1 - p.y0);
        g.1 = g.1.min(p.s0);
        g.2 = g.2.max(p.s1);
    }
    groups.values().filter(|g| g.0 >= 1.0 && g.2 - g.1 >= 0.4).map(|g| g.0).collect()
}

/// Ground doors, garage doors and shop fronts a `base` part runs across above their foot.
fn plinths_across(plan: &Plan) -> usize {
    let mut n = 0;
    for e in &plan.edges {
        for o in e.openings.iter().filter(|o| o.storey == 0 && matches!(o.type_.as_str(), "entrance" | "roller" | "storefront")) {
            let crosses = plan.parts.iter().any(|p| p.kind == "base" && p.edge == Some(e.index) && p.s1.min(o.s1) - p.s0.max(o.s0) > 0.05 && p.y1 > o.y0 + 0.02);
            n += crosses as usize;
        }
    }
    n
}

/// A plan's parts, comparable (Part has no PartialEq).
fn parts_of(plan: &Plan) -> Vec<String> {
    plan.parts.iter().chain(plan.stoop_parts.iter()).map(|p| format!("{} {} {:?} {:?} {:?} {:?} {:?} {:?} {:?} {}", p.kind, p.slot, p.s0, p.s1, p.y0, p.y1, p.w0, p.w1, p.edge, p.meta)).collect()
}

#[test]
fn real_doors_are_on_by_default_keyed_standard_and_off_restores_the_plans() {
    let _settings = crate::facade_settings(); // (another test's detail would change the plans between the two surveys)
    assert!(elevation::real_doors(), "on by default");
    assert!(eo_kit::rules_cache_tag().contains("real-doors-v1"));
    let root = eo_kit::repo_root().expect("repo root");
    let (_city, kc) = KitCity::load(&root).expect("city");
    // every 37th building: every archetype appears
    let picks: Vec<usize> = (0..kc.records.len()).step_by(37).filter(|i| !kc.excluded.contains(i)).collect();
    let survey = |on: bool| {
        elevation::set_real_doors(on);
        picks.iter().filter_map(|&i| plan_building(&kc.records[i], &kc.world, i as u32, 0.0)).map(|p| (p.classified.archetype.to_string(), p.plan)).collect::<Vec<_>>()
    };
    let off = survey(false);
    assert!(!eo_kit::rules_cache_tag().contains("real-doors"));
    let on = survey(true);
    assert!(eo_kit::rules_cache_tag().contains("real-doors-v1"));
    assert_eq!(off.len(), on.len());
    assert!(picks.len() > 4000, "{} buildings", picks.len());

    let tally = |v: &[(String, Plan)]| {
        let all: Vec<f64> = v.iter().flat_map(|(_, p)| leaves(p)).collect();
        let short = all.iter().filter(|&&h| h < DOOR_LEAF_M - DOOR_LEAF_TOLERANCE_M - 1e-6).count();
        let lowest = all.iter().copied().fold(f64::INFINITY, f64::min);
        let across: usize = v.iter().map(|(_, p)| plinths_across(p)).sum();
        (all.len(), short, lowest, across)
    };
    let (n_off, short_off, low_off, across_off) = tally(&off);
    let (n_on, short_on, low_on, across_on) = tally(&on);
    eprintln!(
        "{} buildings: leaves {n_off} -> {n_on}, under {:.3} m {short_off} -> {short_on}, lowest {low_off:.3} -> {low_on:.3} m, \
         plinths across a ground door {across_off} -> {across_on}",
        picks.len(),
        DOOR_LEAF_M - DOOR_LEAF_TOLERANCE_M
    );
    assert_eq!(n_on, n_off, "the same doors either way");
    assert!(short_off > n_off / 4 && across_off > 0, "off, the doll's-house doors and plinths are there to fix");
    // a storey too low for a standard leaf under its lintel keeps the tallest it can hold,
    // never under the egress clear height; that is a handful of the city's doors
    assert!(short_on * 1000 <= n_on, "{short_on} of {n_on} leaves under the standard");
    assert!(low_on >= IRC_EGRESS_CLEAR_M - 1e-6, "lowest leaf {low_on:.3} m");
    assert_eq!(across_on, 0, "no base plinth across a ground door, garage or shop front");
    for ((a, p), (b, q)) in off.iter().zip(&on) {
        assert_eq!(a, b, "the archetype is the record's either way");
        // (part ids, and so the leaves' keys, may shift: compare them sorted)
        let sorted = |mut v: Vec<f64>| {
            v.sort_by(f64::total_cmp);
            v
        };
        let (lo, lq) = (sorted(leaves(p)), sorted(leaves(q)));
        assert!(lq.iter().zip(&lo).all(|(x, y)| *x >= y - 1e-9), "{a}: a leaf lowered");
    }

    // Off again: back to the exact plans of before.
    let again = survey(false);
    for ((_, p), (_, q)) in off.iter().zip(&again) {
        assert_eq!(parts_of(p), parts_of(q), "switching off restores every plan");
    }
    elevation::set_real_doors(true);
}
