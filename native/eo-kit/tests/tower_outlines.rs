//! A listed tower's top: what the far layer keeps (rung 2) covers the near outline and height.

use eo_kit::city::KitCity;
use eo_kit::lod::lod2_drops;
use eo_kit::mesh::{Clamp, Sink, emit_part};
use eo_kit::pipeline::{plan_building, rung_parts};
use eo_kit::{tower_top, typology};

#[test]
fn a_listed_towers_top_is_the_same_outline_and_height_far_as_near() {
    let _alone = crate::facade_settings(); // this test flips a switch
    let root = eo_kit::repo_root().expect("repo root");
    let (_city, kc) = KitCity::load(&root).expect("city");
    let i = kc.records.iter().position(|r| r.id == "sf-building-288511106").expect("555 California");
    typology::set_records(true);
    let planned = plan_building(&kc.records[i], &kc.world, i as u32, 0.0);
    typology::set_records(false);
    let planned = planned.expect("plans");
    let bounds = |rung: u32| {
        let mut clamp = Clamp::new(&planned.plan, &planned.frame);
        let mut b = [f64::MAX, f64::MIN, f64::MAX, f64::MIN, f64::MIN]; // x0 x1 z0 z1 peak
        for part in rung_parts(&planned, rung).iter().filter(|p| tower_top::is_top(p)) {
            let mut sink = Sink::default();
            emit_part(&mut sink, part, &mut clamp);
            for q in &sink.positions {
                b = [b[0].min(q[0] as f64), b[1].max(q[0] as f64), b[2].min(q[2] as f64), b[3].max(q[2] as f64), b[4].max(q[1] as f64)];
            }
        }
        b
    };
    let (near, far) = (bounds(0), bounds(2));
    assert!(near[4] > f64::MIN && !lod2_drops("roof-crown"));
    for k in 0..5 {
        assert!((near[k] - far[k]).abs() < 0.5, "{k}: near {near:?} far {far:?}");
    }
}
