//! (`--kerb-stalls`, parking plan P10) The metered kerbs' marked stalls: the city's single-space
//! street meters laid as stalls on the kerb sides they stand beside, in order and apart, inside
//! their runs, most of them a marked stall's length; round the Fifth and Mission garage the
//! metered blocks marked, and their marks in the drawn tile on the parking lane's line. Its own
//! test binary: the switch is process-wide.

use eo_data::{City, DataPaths, ElevationGrid};
use eo_street::Layer;
use eo_street::{BuildingIndex, StreetCity, StreetOptions, StreetWorld, Terrain};
use std::sync::Arc;

#[test]
fn the_metered_kerbs_are_marked_stall_by_stall() {
    let paths = DataPaths::discover().unwrap();
    if !paths.sf(eo_data::parking_census::FILE).is_file() {
        return;
    }
    eo_street::options::set_kerb_stalls(true);
    let o = StreetOptions::load().unwrap();
    assert!(o.kerb_stalls && o.structures_tag().contains("kerb-stalls"), "tiles keyed on the marks: {}", o.structures_tag());
    let city = City::load(&paths).unwrap();
    let elev = ElevationGrid::load(&paths).unwrap();
    let sc = StreetCity::load().unwrap();
    let lift = o.open_ground_lift;
    let rings = city.buildings.iter().map(|b| b.ring.iter().map(|p| [p[0] as f64, p[1] as f64]).collect()).collect();
    let w = StreetWorld::build(o, sc, Terrain { grid: Arc::new(elev), carpet_lift: lift }, BuildingIndex::new(rings));
    let d = w.stall_dims.expect("the marks' sizes");
    let (mut stalls, mut in_size) = (0, 0);
    for (ei, sides) in w.kerb_stalls.iter().enumerate() {
        let e = &w.plan.entries[ei];
        let (m0, m1) = (e.marking_trim_start.max(e.s0()), (e.length - e.marking_trim_end).min(e.s1()));
        for side in sides {
            for (k, st) in side.iter().enumerate() {
                assert!(st.s0 >= m0 - 1e-9 && st.s1 <= m1 + 1e-9 && st.s1 > st.s0, "run {ei}: a stall off its kerb");
                if k > 0 {
                    assert!(side[k - 1].s1 <= st.s0 + 1e-9, "run {ei}: stalls overlapping");
                }
                let len = st.s1 - st.s0;
                in_size += (len >= d.end * 0.95 && len <= d.interior[1] + 1e-9) as usize;
                stalls += 1;
            }
        }
    }
    eprintln!("{stalls} stalls marked, {in_size} a marked stall's length ({:.1} to {:.1} m)", d.end, d.interior[1]);
    assert!(stalls > 15_000, "{stalls} stalls");
    assert!(in_size * 10 >= stalls * 7, "{in_size} of {stalls} a stall's length");
    // round the Fifth and Mission garage (city metres 1261, -607): metered blocks marked
    let s = eo_data::groundscale::scale();
    let fm = [1261.3 * s, -606.6 * s];
    let mut near = vec![];
    for (ei, sides) in w.kerb_stalls.iter().enumerate() {
        let e = &w.plan.entries[ei];
        for (k, side) in sides.iter().enumerate() {
            for st in side {
                let f = e.frame((st.s0 + st.s1) / 2.0, false);
                if (f.x - fm[0]).hypot(f.z - fm[1]) < 150.0 * s {
                    near.push((ei, k, *st));
                }
            }
        }
    }
    assert!(near.len() >= 10, "{} stalls round 5th and Mission", near.len());
    // the meters on Fourth Street's footway by Howard (city metres 1291.6, -392.6), six metres
    // past the drawn kerb: on its kerb, a row of stalls (they stood past a flat reach before)
    let fourth = [1291.6 * s, -392.6 * s];
    let row = w.kerb_stalls.iter().enumerate().flat_map(|(ei, sides)| sides.iter().flatten().map(move |st| (ei, *st))).filter(|(ei, st)| {
        let f = w.plan.entries[*ei].frame((st.s0 + st.s1) / 2.0, false);
        (f.x - fourth[0]).hypot(f.z - fourth[1]) < 60.0 * s
    });
    let row = row.count();
    assert!(row >= 6, "{row} stalls by the Fourth Street meters");
    // a T or an L of one of them on the drawn tile, on the parking lane's line
    let (ei, k, st) = near[near.len() / 2];
    let e = &w.plan.entries[ei];
    let side = if k == 0 { 1.0 } else { -1.0 };
    let u = side * (e.half - w.parking_lane_width(ei, k));
    let f = e.frame(st.s0, false);
    let at = f.at(u);
    let mesh = w.tile_mesh(eo_street::tile_key(at[0], at[1]));
    let mut nearest = f64::MAX;
    for (t, layer) in mesh.layers.iter().enumerate() {
        if *layer != Layer::Marking {
            continue;
        }
        for v in &mesh.indices[t * 3..t * 3 + 3] {
            let p = mesh.positions[*v as usize];
            nearest = nearest.min((p[0] as f64 - at[0]).hypot(p[2] as f64 - at[1]));
        }
    }
    assert!(nearest < d.arm + d.line, "a mark at the stall's start: the nearest paint {nearest:.2} m off");
}
