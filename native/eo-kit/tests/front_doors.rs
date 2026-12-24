//! Every stucco row on the 37th Avenue block has a front door the game can
//! open (`--enterable-houses`, eo-kit doors.rs): a hinged leaf at least a
//! body wide and tall, on its frame's span, its steps rising to its sill.

use eo_kit::city::KitCity;
use eo_kit::pipeline::plan_building;

#[test]
fn stucco_rows_have_a_front_door_to_open() {
    let _still = crate::settings_still();
    let root = eo_kit::repo_root().expect("repo root");
    let (city, kc) = KitCity::load(&root).expect("city");
    let pf = eo_data::roof_colours::PlanFrame::from_meta(&city.meta);
    let (cx, cz) = pf.to_plan(-122.495712, 37.752461);
    let [cx, cz] = eo_data::groundscale::plan([cx, cz]);
    let (mut rows, mut doors, mut stairs) = (0, 0, 0);
    for i in 0..kc.records.len() {
        if kc.excluded.contains(&i) || !kc.records[i].polygon.iter().all(|p| (p.x - cx).abs() < 120.0 && (p.z - cz).abs() < 120.0) {
            continue;
        }
        let Some(p) = plan_building(&kc.records[i], &kc.world, i as u32, 0.0) else { continue };
        if p.classified.archetype != eo_kit::classify::STUCCO_ROW {
            continue;
        }
        rows += 1;
        let Some(d) = eo_kit::doors::front_door(&p.plan) else { continue };
        doors += 1;
        let id = &kc.records[i].id;
        assert!(d.s1 - d.s0 >= 0.75 && d.y1 - d.y0 >= 1.9, "{id}: leaf {:.2} x {:.2} m", d.s1 - d.s0, d.y1 - d.y0);
        assert!(d.hinge_s >= d.s0 - 0.1 && d.hinge_s <= d.s1 + 0.1, "{id}: hinge off the leaf");
        assert!(d.recess_s0 <= d.s0 && d.recess_s1 >= d.s1, "{id}: frame span inside the leaf");
        if let Some(top) = d.steps.iter().map(|s| s.y1).reduce(f64::max) {
            assert!((top - d.y0).abs() < 0.1, "{id}: the steps rise to {top:.2}, the sill is {:.2}", d.y0);
            if top > 1.5 {
                stairs += 1;
            }
        }
    }
    eprintln!("{rows} stucco rows: {doors} with a front door, {stairs} up a stair porch");
    assert!(rows > 30 && doors == rows, "{doors} of {rows} stucco rows have a front door");
}
