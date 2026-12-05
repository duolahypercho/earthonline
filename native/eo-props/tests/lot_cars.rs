//! (`--lot-cars` with eo-street `--lot-surface`) The cars parked in the car
//! park at 74 Mission Rock Street: each in one regular stall of its lot, nose
//! in, on the lot's paving, one per stall id, at the kerb rules' occupancy,
//! and the same cars every time the tile is planned.

use eo_props::lots::{LOT_ENTRY, lot_stall_id, set_lot_cars};
use eo_props::PropsWorld;
use eo_street::lots::StallKind;

fn world() -> PropsWorld {
    eo_street::options::set_lot_surface(true);
    set_lot_cars(true);
    let paths = eo_data::DataPaths::discover().unwrap();
    let street = eo_props::load_street_world(&paths).unwrap();
    let std = eo_props::Standards::load(&eo_data::CaStandards::load(&paths).unwrap()).unwrap();
    PropsWorld::new(street, std::sync::Arc::new(eo_props::JsProps::load().unwrap()), std)
}

fn inside(p: [f64; 2], q: &[[f64; 2]; 4]) -> bool {
    let mut c = false;
    let mut j = 3;
    for i in 0..4 {
        let (a, b) = (q[i], q[j]);
        if (a[1] > p[1]) != (b[1] > p[1]) && p[0] < (b[0] - a[0]) * (p[1] - a[1]) / (b[1] - a[1]) + a[0] {
            c = !c;
        }
        j = i;
    }
    c
}

#[test]
fn the_mission_rock_lot_parks_cars_in_its_stalls() {
    let w = world();
    let lots = w.street.lots.as_ref().expect("--lot-surface lays the lots out");
    let lot = lots.lots.iter().find(|l| l.osm == "way/817076992").expect("the 74 Mission Rock St lot");
    let mut keys: Vec<(i32, i32)> = lot.layout.stalls.iter().map(|s| eo_street::tile_key(s.centre[0], s.centre[1])).collect();
    keys.sort();
    keys.dedup();
    let mut cars = vec![];
    for &k in &keys {
        cars.extend(w.plan_tile(k).parked.into_iter().filter(|c| c.entry == LOT_ENTRY));
    }
    let ids: std::collections::HashMap<u64, usize> = lot.layout.stalls.iter().enumerate().map(|(i, _)| (lot_stall_id(&lot.osm, i), i)).collect();
    let mine: Vec<_> = cars.iter().filter(|c| ids.contains_key(&c.stall_id)).collect();
    let regular = lot.layout.stalls.iter().filter(|s| s.kind == StallKind::Regular).count();
    let share = mine.len() as f64 / regular as f64;
    let want = 1.0 - w.js.consts["parkedEmptyStallRate"].as_f64().unwrap();
    eprintln!("{} cars in {} regular stalls ({share:.3}; the kerbs' occupancy {want:.3})", mine.len(), regular);
    assert!((share - want).abs() < 0.05, "occupancy {share} vs {want}");
    let mut seen = std::collections::HashSet::new();
    for c in &mine {
        assert!(seen.insert(c.stall_id), "two cars in one stall");
        let st = &lot.layout.stalls[ids[&c.stall_id]];
        assert_eq!(st.kind, StallKind::Regular, "a car in an accessible space");
        assert!(inside([c.pos[0], c.pos[2]], &st.corners), "a car outside its stall");
        // nose in: the body's +Z (sin yaw, cos yaw) points from the aisle edge to the back
        let f = [(st.corners[3][0] + st.corners[2][0] - st.corners[0][0] - st.corners[1][0]) / 2.0, (st.corners[3][1] + st.corners[2][1] - st.corners[0][1] - st.corners[1][1]) / 2.0];
        assert!(c.yaw.sin() * f[0] + c.yaw.cos() * f[1] > 0.0, "a car facing the aisle");
        let paved = w.street.paved_at(c.pos[0], c.pos[2]).expect("the lot's paving under the car");
        assert!((c.pos[1] - paved).abs() < 0.05, "car at {} over paving at {paved}", c.pos[1]);
    }
    // the same cars again
    let again: Vec<_> = keys.iter().flat_map(|&k| w.plan_tile(k).parked).filter(|c| c.entry == LOT_ENTRY && ids.contains_key(&c.stall_id)).collect();
    assert_eq!(again.len(), mine.len());
    assert!(again.iter().zip(mine.iter()).all(|(a, b)| a.stall_id == b.stall_id && a.spec == b.spec && a.paint == b.paint && a.pos == b.pos));
}
