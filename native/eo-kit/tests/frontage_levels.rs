//! Per-opening levels from the frontage fit (frontage design v2, 6.2): a grade
//! opening (a garage) stands at the fit's sill with its height kept, and a
//! main-level window the ground in front would bury is drawn as a blank base
//! panel, never raised. Openings the fit does not name, and buildings with no
//! fit, plan as before.

use eo_kit::city::KitCity;
use eo_kit::frontage_fit::{FrontageFit, OpeningFit, OpeningLevel, with_fit};
use eo_kit::pipeline::plan_building;

/// Today's base (test input) and the garage sills tried, above and below it.
const BASE_M: f64 = 10.0;
const SILL_OFFSETS_M: [f64; 2] = [0.4, -0.3];
/// Sample every n-th record (test input).
const STEP: usize = 23;

fn same_span(a: (f64, f64), b: (f64, f64)) -> bool {
    (a.0 - b.0).abs() <= eo_kit::frontage_fit::SPAN_MATCH_M && (a.1 - b.1).abs() <= eo_kit::frontage_fit::SPAN_MATCH_M
}

#[test]
fn frontage_grade_openings_stand_at_the_fit_sill() {
    let _still = crate::settings_still();
    let root = eo_kit::repo_root().expect("repo root");
    let (_city, kc) = KitCity::load(&root).expect("city");
    let mut checked = 0;
    for i in (0..kc.records.len()).step_by(STEP) {
        if kc.excluded.contains(&i) {
            continue;
        }
        let rec = &kc.records[i];
        let Some(today) = plan_building(rec, &kc.world, i as u32, BASE_M) else { continue };
        let Some((edge, door)) = today.plan.edges.iter().find_map(|e| e.openings.iter().find(|o| o.storey == 0 && o.type_ == "roller").map(|o| (e.index, o.clone()))) else { continue };
        let top = today.plan.base_y + today.plan.storeys[0].y1;
        for dy in SILL_OFFSETS_M {
            let sill = door.y0 + dy;
            let fit = FrontageFit {
                y_d: BASE_M,
                floor_rise: None,
                openings: vec![OpeningFit { id: door.id.clone(), edge, s0: door.s0, s1: door.s1, level: OpeningLevel::Grade, sill_y: Some(sill), blank: false }],
                ..Default::default()
            };
            let p = with_fit(&rec.id, &fit, || plan_building(rec, &kc.world, i as u32, BASE_M)).expect("plans");
            let rec_e = p.plan.edges.iter().find(|e| e.index == edge).unwrap();
            let moved = rec_e.openings.iter().find(|o| o.storey == 0 && same_span((o.s0, o.s1), (door.s0, door.s1))).expect("the garage is still there");
            assert!((moved.y0 - sill).abs() <= 1e-9, "{}: garage sill {} vs the fit's {sill}", rec.id, moved.y0);
            let height = door.y1 - door.y0;
            assert!((moved.y1 - (sill + height).min(top)).abs() <= 1e-9, "{}: garage head {} (height {height}, storey top {top})", rec.id, moved.y1);
            // the roller door's own parts moved with it
            let leaf = p.plan.parts.iter().find(|q| q.kind == "roller-door" && q.edge == Some(edge) && q.s0 >= door.s0 - 1e-6 && q.s1 <= door.s1 + 1e-6).expect("roller door part");
            assert!((leaf.y0 - sill).abs() <= 0.05, "{}: roller door part at {} for a sill of {sill}", rec.id, leaf.y0);
            // every other opening as today
            for (a, b) in today.plan.edges.iter().zip(&p.plan.edges) {
                for (x, y) in a.openings.iter().zip(&b.openings) {
                    if same_span((x.s0, x.s1), (door.s0, door.s1)) && a.index == edge && x.storey == 0 {
                        continue;
                    }
                    assert!((x.y0 - y.y0).abs() <= 1e-9 && (x.y1 - y.y1).abs() <= 1e-9, "{}: opening {} moved", rec.id, x.id);
                }
            }
        }
        checked += 1;
    }
    eprintln!("grade openings: {checked} garages placed at the fit's sill");
    assert!(checked > 100, "{checked}");
}

#[test]
fn frontage_buried_windows_are_blank_base_panels() {
    let _still = crate::settings_still();
    let root = eo_kit::repo_root().expect("repo root");
    let (_city, kc) = KitCity::load(&root).expect("city");
    let mut checked = 0;
    for i in (0..kc.records.len()).step_by(STEP) {
        if kc.excluded.contains(&i) {
            continue;
        }
        let rec = &kc.records[i];
        let Some(today) = plan_building(rec, &kc.world, i as u32, BASE_M) else { continue };
        let window = today.plan.edges.iter().filter(|e| e.role == "front").find_map(|e| e.openings.iter().find(|o| o.storey == 0 && !matches!(o.type_.as_str(), "entrance" | "storefront" | "roller")).map(|o| (e.index, o.clone())));
        let Some((edge, w)) = window else { continue };
        let fit = FrontageFit {
            y_d: BASE_M,
            floor_rise: None,
            openings: vec![OpeningFit { id: w.id.clone(), edge, s0: w.s0, s1: w.s1, level: OpeningLevel::Main, sill_y: Some(w.y0), blank: true }],
            ..Default::default()
        };
        let p = with_fit(&rec.id, &fit, || plan_building(rec, &kc.world, i as u32, BASE_M)).expect("plans");
        let rec_e = p.plan.edges.iter().find(|e| e.index == edge).unwrap();
        assert!(!rec_e.openings.iter().any(|o| o.storey == 0 && same_span((o.s0, o.s1), (w.s0, w.s1))), "{}: the buried window is still an opening", rec.id);
        let inside = |q: &&eo_kit::elevation::Part| q.edge == Some(edge) && q.s0 >= w.s0 - 1e-6 && q.s1 <= w.s1 + 1e-6 && q.y0 >= w.y0 - 1e-6 && q.y1 <= w.y1 + 1e-6;
        // inside the window's box: one blank panel, the window's own parts gone, and only
        // what stood there before besides (trim of the storey, a cornice's brackets)
        let count = |parts: &[eo_kit::elevation::Part]| {
            let mut m: std::collections::BTreeMap<String, usize> = Default::default();
            for q in parts.iter().filter(inside) {
                *m.entry(q.kind.clone()).or_default() += 1;
            }
            m
        };
        let before = count(&today.plan.parts);
        let mut after = count(&p.plan.parts);
        assert_eq!(after.remove("blank-panel"), Some(1), "{}: one blank panel", rec.id);
        assert!(!before.contains_key("blank-panel"));
        for (k, n) in &after {
            assert!(before.get(k).is_some_and(|b| b >= n), "{}: {k} x{n} in the blank panel's box that was not there before", rec.id);
        }
        assert!(after.values().sum::<usize>() < before.values().sum::<usize>(), "{}: the window's parts are gone: {before:?} -> {after:?}", rec.id);
        // the roof and the other openings as today
        assert!((p.plan.envelope.roof_top - today.plan.envelope.roof_top).abs() <= 1e-9);
        let n_today: usize = today.plan.edges.iter().map(|e| e.openings.len()).sum();
        let n_fit: usize = p.plan.edges.iter().map(|e| e.openings.len()).sum();
        assert_eq!(n_fit + 1, n_today, "{}: exactly one opening blanked", rec.id);
        checked += 1;
    }
    eprintln!("buried windows: {checked} drawn as blank base panels");
    assert!(checked > 100, "{checked}");
}
