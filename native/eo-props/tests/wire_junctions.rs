//! `--wire-junctions` (PR6, `overhead::set_wire_junctions`): at three webbed trolley junctions of
//! the Ferry Building corridor, the contact wires that stopped short of the junction are carried
//! across it. Switched on, every wire of the plan with it off is still there, the new contact
//! wires start and end on contact wires of the plan without it, and each new hanger is no longer
//! than the overhead's own span-to-contact drop. The switch is process-wide: no other test sets it.
use eo_props::overhead::{self, Wire, WireKind};
use std::sync::Arc;

/// Junction centres (game x, z) whose approaches' contact runs stop short without the switch
/// (the close poses wj-a, wj-b, wj-c of the props track's round 3).
const SITES: [[f64; 2]; 3] = [[2224.0, -1612.0], [1899.0, -1818.0], [2066.0, -1729.0]];

/// The plan round the sites without and with the switch. The world and the city load once; each
/// state gets its own overhead index (`install` replaces the world's), built after the switch is
/// set, so nothing planned under one state is reused under the other.
fn plans() -> (Vec<Wire>, Vec<Wire>) {
    let paths = eo_data::DataPaths::discover().unwrap();
    let w = Arc::new(eo_props::load_world(&paths).unwrap());
    let city = eo_data::City::load(&paths).unwrap();
    // each site's tile and its neighbours: an approach's run may be owned next door.
    let mut keys: Vec<(i32, i32)> = SITES
        .iter()
        .map(|s| eo_street::tile_key(s[0], s[1]))
        .flat_map(|k| (-1..=1).flat_map(move |dz| (-1..=1).map(move |dx| (k.0 + dx, k.1 + dz))))
        .collect();
    keys.sort();
    keys.dedup();
    let plan = |on: bool| -> Vec<Wire> {
        overhead::set_wire_junctions(on);
        overhead::install(&w, overhead::DropBuilding::from_city(&city.buildings)).unwrap();
        let tiles: Vec<_> = keys.iter().map(|&k| overhead::plan_tile(&w, k)).collect();
        let joins = tiles.iter().map(|tile| tile.junction_contacts).sum::<usize>();
        if on { assert!(joins >= 3, "junction joins reported by the resident tiles"); }
        else { assert_eq!(joins, 0); }
        tiles.into_iter().flat_map(|tile| tile.wires).collect()
    };
    let off = plan(false);
    let on = plan(true);
    overhead::set_wire_junctions(false);
    (off, on)
}

fn same(a: &Wire, b: &Wire) -> bool {
    a.kind == b.kind && a.points == b.points
}

/// Distance (m) from `p` to the nearest point of the polyline `w`.
fn to_wire(p: [f32; 3], w: &Wire) -> f32 {
    let mut best = f32::INFINITY;
    for s in w.points.windows(2) {
        let (a, b) = (s[0], s[1]);
        let d = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
        let l2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
        let t = if l2 > 0.0 { (((p[0] - a[0]) * d[0] + (p[1] - a[1]) * d[1] + (p[2] - a[2]) * d[2]) / l2).clamp(0.0, 1.0) } else { 0.0 };
        let q = [a[0] + d[0] * t - p[0], a[1] + d[1] * t - p[1], a[2] + d[2] * t - p[2]];
        best = best.min((q[0] * q[0] + q[1] * q[1] + q[2] * q[2]).sqrt());
    }
    best
}

#[test]
fn wire_junctions_join_loose_contact_ends() {
    let _held = crate::OVERHEAD_SWITCHES.lock().unwrap_or_else(|e| e.into_inner());
    let (off, on) = plans();
    for w in &off {
        assert!(on.iter().any(|o| same(o, w)), "a {:?} wire of the plan without the switch is gone with it", w.kind);
    }
    let added: Vec<&Wire> = on.iter().filter(|o| !off.iter().any(|w| same(o, w))).collect();
    let contact: Vec<&&Wire> = added.iter().filter(|w| w.kind == WireKind::Contact).collect();
    assert!(contact.len() >= 3, "only {} contact wires carried across the three junctions", contact.len());
    // each carried wire starts and ends on a contact wire of the plan without the switch.
    let old_contact: Vec<&Wire> = off.iter().filter(|w| w.kind == WireKind::Contact).collect();
    // (only those whose start lies in a site's own tile: a neighbour's junction may join runs
    // owned by tiles outside the ring planned here)
    let centre: Vec<(i32, i32)> = SITES.iter().map(|s| eo_street::tile_key(s[0], s[1])).collect();
    let mut checked = 0;
    for w in contact.iter().filter(|w| centre.contains(&eo_street::tile_key(w.points[0][0] as f64, w.points[0][2] as f64))) {
        checked += 1;
        for e in [w.points[0], *w.points.last().unwrap()] {
            let d = old_contact.iter().map(|o| to_wire(e, o)).fold(f32::INFINITY, f32::min);
            assert!(d < 0.05, "a carried contact wire ends {d:.2} m from any contact wire at {e:?}");
        }
    }
    assert!(checked >= 3, "only {checked} carried contact wires start in the sites' own tiles");
    let js = overhead::OverheadJs::load().unwrap();
    let drop = js.h("spanHeightM") - js.h("contactHeightM") + js.h("supportSagM");
    let hangers: Vec<&&Wire> = added.iter().filter(|w| w.kind == WireKind::Hanger).collect();
    for h in &hangers {
        let len = (h.points[1][1] - h.points[0][1]) as f64;
        assert!(len > 0.0 && len <= drop, "a junction hanger {len:.2} m long, the span-to-contact drop is {drop:.2} m");
    }
    assert_eq!(added.len(), contact.len() + hangers.len(), "the switch added wires other than contact wires and their hangers");
    eprintln!("carried contact wires {} ({checked} checked end to end), hangers {}", contact.len(), hangers.len());
}
