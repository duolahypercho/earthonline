//! (`--kerb-stalls`, parking plan P10) The kerb's parked cars on a metered block go in its marked
//! stalls: on the twenty-meter kerb near 4th and Howard every car that reaches a marked stall stands
//! inside one, its body clear of the stall's ends, one car a stall, and a third of the stalls at
//! least are taken (the kerbs' occupancy, less the stalls too short for the car drawn).
//! Its own test binary: the switch is process-wide.

use eo_props::PropsWorld;

fn world() -> PropsWorld {
    eo_street::options::set_kerb_stalls(true);
    let paths = eo_data::DataPaths::discover().unwrap();
    let street = eo_props::load_street_world(&paths).unwrap();
    let std = eo_props::Standards::load(&eo_data::CaStandards::load(&paths).unwrap()).unwrap();
    PropsWorld::new(street, std::sync::Arc::new(eo_props::JsProps::load().unwrap()), std)
}

#[test]
fn the_kerb_s_cars_park_in_its_marked_stalls() {
    let paths = eo_data::DataPaths::discover().unwrap();
    if !paths.sf(eo_data::parking_census::FILE).is_file() {
        return;
    }
    let w = world();
    let s = eo_data::groundscale::scale();
    // the meters' run near 4th and Howard (city metres)
    let near = [1340.0 * s, -440.0 * s];
    let mut runs = vec![];
    for (ei, sides) in w.street.kerb_stalls.iter().enumerate() {
        let e = &w.street.plan.entries[ei];
        for (k, side) in sides.iter().enumerate() {
            if side.iter().any(|st| {
                let f = e.frame((st.s0 + st.s1) / 2.0, false);
                (f.x - near[0]).hypot(f.z - near[1]) < 80.0 * s
            }) {
                runs.push((ei, k));
            }
        }
    }
    assert!(!runs.is_empty(), "a marked kerb by 4th and Howard");
    let (mut cars, mut stalls) = (0, 0);
    for &(ei, k) in &runs {
        let e = &w.street.plan.entries[ei];
        let marked = &w.street.kerb_stalls[ei][k];
        stalls += marked.len();
        let mut keys: Vec<(i32, i32)> = marked
            .iter()
            .map(|st| {
                let f = e.frame((st.s0 + st.s1) / 2.0, false);
                eo_street::tile_key(f.x, f.z)
            })
            .collect();
        keys.sort();
        keys.dedup();
        let side = if k == 0 { 1 } else { -1 };
        let mut taken = std::collections::HashSet::new();
        for key in keys {
            for c in w.plan_tile(key).parked.into_iter().filter(|c| c.entry as usize == ei && c.side == side) {
                let spec = w.js.vehicle_specs.iter().find(|v| v.id == c.spec).expect("its body");
                let (lo, hi) = (c.station - spec.length / 2.0, c.station + spec.length / 2.0);
                // a car on the kerb past the marked run parks as before; one reaching a marked stall
                // stands wholly inside it
                if !marked.iter().any(|st| hi > st.s0 + 0.05 && lo < st.s1 - 0.05) {
                    continue;
                }
                let st = marked.iter().position(|st| lo >= st.s0 - 0.05 && hi <= st.s1 + 0.05);
                let st = st.unwrap_or_else(|| panic!("run {ei} side {k}: a car at {:.1} ({:.1} m long) across a marked stall's line", c.station, spec.length));
                assert!(taken.insert(st), "two cars in one stall");
                cars += 1;
            }
        }
    }
    eprintln!("4th and Howard: {cars} cars in {stalls} marked stalls on {} kerb sides", runs.len());
    assert!(cars * 3 >= stalls, "{cars} cars in {stalls} stalls");
}
