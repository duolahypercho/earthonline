//! The frontage fit's datum split (frontage design v2, 3.6, gate G13): the
//! kit's base_y is y_d, the ground at the primary door, and the fit's floor
//! rise R replaces the archetype's own floor band, never adds to it. So per
//! building the roof moves only by y_d - base_y(today), within T_lvl, and the
//! storey-0 floor stands at y_d + R: no floor is lifted twice.

use eo_kit::city::KitCity;
use eo_kit::frontage_fit::{FrontageFit, Suppress, with_fit};
use eo_kit::pipeline::{Planned, plan_building};

/// Today's base for the comparison (any ground; the determinism test's 12.5 m
/// less a little, so a fit's y_d both above and below it is covered).
const TODAY_BASE_M: f64 = 10.0;
/// Test inputs: the fit's ground at the door above and below today's base, and
/// a floor rise inside every archetype's height.
const DOOR_GROUND_OFFSETS_M: [f64; 2] = [0.8, -0.35];
const FLOOR_RISE_M: f64 = 0.6;

fn t_lvl() -> f64 {
    eo_data::standards::Rulebook::bundled("us-ca-sf").expect("rulebook").metric("level-change-vertical-max").expect("level-change-vertical-max")
}

fn drawn_top(p: &Planned) -> f64 {
    p.plan.parts.iter().chain(p.plan.stoop_parts.iter()).map(|q| q.y1).fold(f64::NEG_INFINITY, f64::max)
}

fn roof(p: &Planned) -> f64 {
    p.plan.base_y + p.plan.envelope.roof_top
}

#[test]
fn frontage_fit_moves_the_roof_only_by_the_datum() {
    let _still = crate::settings_still();
    let tol = t_lvl();
    let root = eo_kit::repo_root().expect("repo root");
    let (_city, kc) = KitCity::load(&root).expect("city");
    let mut by_kind: std::collections::BTreeMap<&str, usize> = Default::default();
    let (mut floors, mut clamped) = (0, 0);
    for i in (0..kc.records.len()).step_by(41) {
        if kc.excluded.contains(&i) {
            continue;
        }
        let rec = &kc.records[i];
        let Some(today) = plan_building(rec, &kc.world, i as u32, TODAY_BASE_M) else { continue };
        let kind = today.classified.archetype;
        // a fit scoped to another record leaves this one as it was
        let other = FrontageFit { y_d: TODAY_BASE_M + 3.0, floor_rise: Some(2.0), ..Default::default() };
        let same = with_fit("not-this-record", &other, || plan_building(rec, &kc.world, i as u32, TODAY_BASE_M)).expect("plans");
        assert_eq!(format!("{:?}", same.plan.parts), format!("{:?}", today.plan.parts), "{}: a fit for another record changed it", rec.id);
        for dy in DOOR_GROUND_OFFSETS_M {
            let fit = FrontageFit { y_d: TODAY_BASE_M + dy, floor_rise: Some(FLOOR_RISE_M), ..Default::default() };
            let p = with_fit(&rec.id, &fit, || plan_building(rec, &kc.world, i as u32, fit.y_d)).expect("plans");
            let id = &rec.id;
            let moved = roof(&p) - roof(&today);
            assert!((moved - dy).abs() <= tol, "{id} ({kind}): roof moved {moved:.4} m for a datum change of {dy} m");
            let top = drawn_top(&p) - drawn_top(&today);
            assert!((top - dy).abs() <= tol, "{id} ({kind}): drawn top moved {top:.4} m for a datum change of {dy} m");
            if kind == eo_kit::classify::VICTORIAN_ROW {
                // the fit's rise is the storey-0 floor: once, above y_d
                let floor = p.plan.base_y + p.plan.storeys[0].y0;
                if (p.plan.floor_level - FLOOR_RISE_M).abs() < 1e-9 {
                    assert!((floor - (fit.y_d + FLOOR_RISE_M)).abs() <= tol, "{id}: floor at {floor:.3}, y_d + R = {:.3}", fit.y_d + FLOOR_RISE_M);
                    floors += 1;
                } else {
                    clamped += 1;
                }
            }
        }
        *by_kind.entry(kind).or_insert(0) += 1;
    }
    eprintln!("G13 on {by_kind:?}; victorian floors at y_d + R: {floors}, clamped under the height: {clamped}");
    assert!(by_kind.values().sum::<usize>() > 2000, "{by_kind:?}");
    assert!(floors > 50, "{floors} victorian floors checked");
}

#[test]
fn frontage_fit_suppresses_the_kit_stoops_it_draws() {
    let _still = crate::settings_still();
    let root = eo_kit::repo_root().expect("repo root");
    let (_city, kc) = KitCity::load(&root).expect("city");
    let stoop_kinds = ["stoop", "stoop-step", "stoop-cheek", "stoop-tread", "stoop-rail"];
    let has_stoop = |p: &Planned| {
        p.plan.parts.iter().any(|q| stoop_kinds.contains(&q.kind.as_str()) || q.meta.get("part").and_then(|v| v.as_str()) == Some("porch-post"))
    };
    let mut checked: std::collections::BTreeMap<&str, usize> = Default::default();
    for i in (0..kc.records.len()).step_by(13) {
        if kc.excluded.contains(&i) {
            continue;
        }
        let rec = &kc.records[i];
        let Some(today) = plan_building(rec, &kc.world, i as u32, TODAY_BASE_M) else { continue };
        let kind = today.classified.archetype;
        if ![eo_kit::classify::VICTORIAN_ROW, eo_kit::classify::STUCCO_ROW].contains(&kind) || !has_stoop(&today) {
            continue;
        }
        let fit = FrontageFit { y_d: TODAY_BASE_M, floor_rise: None, suppress: Suppress { stoop: true, ..Default::default() }, ..Default::default() };
        let p = with_fit(&rec.id, &fit, || plan_building(rec, &kc.world, i as u32, fit.y_d)).expect("plans");
        assert!(!has_stoop(&p), "{} ({kind}): the kit still draws the stoop the frontage owns", rec.id);
        // the roof stays (held floor rise: the archetype's own floor)
        assert!((roof(&p) - roof(&today)).abs() < 1e-9, "{}: roof moved", rec.id);
        *checked.entry(kind).or_insert(0) += 1;
    }
    eprintln!("stoops suppressed on {checked:?}");
    assert!(checked.len() == 2 && checked.values().all(|&n| n > 20), "{checked:?}");
}
