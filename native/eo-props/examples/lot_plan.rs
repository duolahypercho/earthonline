//! (`--lot-surface --lot-cars`) Dump car parks as planned, for a plan drawing:
//! each given lot's outline and stalls, its parked cars (centre, yaw, body
//! length and width, paint) and its oil stains (triangles with their colours,
//! drawn on a flat carpet), on the scaled plan.
//!
//! ```text
//! cargo run --release -p eo-props --example lot_plan -- OUT.json way/817076992 [...]
//! ```

use eo_props::lots::{LOT_ENTRY, lot_stall_id, set_lot_cars};

fn main() -> anyhow::Result<()> {
    let mut args = std::env::args().skip(1);
    let out = args.next().ok_or_else(|| anyhow::anyhow!("usage: lot_plan OUT.json osm..."))?;
    let want: Vec<String> = args.collect();
    eo_street::options::set_lot_surface(true);
    set_lot_cars(true);
    let paths = eo_data::DataPaths::discover()?;
    let street = eo_props::load_street_world(&paths)?;
    let std = eo_props::Standards::load(&eo_data::CaStandards::load(&paths)?)?;
    let w = eo_props::PropsWorld::new(street, std::sync::Arc::new(eo_props::JsProps::load()?), std);
    let set = w.street.lots.as_ref().ok_or_else(|| anyhow::anyhow!("no lots"))?;
    let line = eo_data::standards::deviation("lot-stall-line-width").ok();
    let mut lots = vec![];
    for lot in set.lots.iter().filter(|l| want.contains(&l.osm)) {
        let ids: std::collections::HashSet<u64> = (0..lot.layout.stalls.len()).map(|i| lot_stall_id(&lot.osm, i)).collect();
        let mut keys: Vec<(i32, i32)> = lot.ring.iter().map(|p| eo_street::tile_key(p[0], p[1])).collect();
        for s in &lot.layout.stalls {
            keys.push(eo_street::tile_key(s.centre[0], s.centre[1]));
        }
        keys.sort();
        keys.dedup();
        let mut cars = vec![];
        let mut stains = vec![];
        for &k in &keys {
            for c in w.plan_tile(k).parked.into_iter().filter(|c| c.entry == LOT_ENTRY && ids.contains(&c.stall_id)) {
                let spec = w.js.vehicle_specs.iter().find(|s| s.id == c.spec);
                cars.push(serde_json::json!({"x": c.pos[0], "z": c.pos[2], "yaw": c.yaw, "l": spec.map(|s| s.length), "w": spec.map(|s| s.width), "paint": c.paint, "spec": c.spec}));
            }
            // the stains: what the lot draws half a paint lift over its paving on a flat carpet
            let mut m = eo_street::TileMesh::default();
            let (lift, paint) = (eo_street::ground::SHOW_M, w.street.o.marking_lift);
            set.draw(k, &mut m, &|_, _| 0.0, 8.0, [0.0, 0.0], lift, paint, line, true);
            for t in m.indices.chunks_exact(3) {
                let p = [t[0], t[1], t[2]].map(|i| m.positions[i as usize]);
                if p.iter().all(|v| ((v[1] as f64) - lift - paint / 2.0).abs() < 1e-4) {
                    let c = [t[0], t[1], t[2]].map(|i| m.colors[i as usize]);
                    stains.push(serde_json::json!({"p": p.map(|v| [v[0], v[2]]), "c": c}));
                }
            }
        }
        lots.push(serde_json::json!({"osm": lot.osm, "ring": lot.ring, "stalls": lot.layout.stalls.iter().map(|s| s.corners).collect::<Vec<_>>(), "aisles": lot.layout.access_aisles, "cars": cars, "stains": stains}));
    }
    std::fs::write(&out, serde_json::to_vec(&serde_json::json!({"lots": lots}))?)?;
    eprintln!("{} lots written to {out}", lots.len());
    Ok(())
}
