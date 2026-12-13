//! `--wire-gauge` (PR6, `overhead::set_wire_gauge`): round three trolley junctions of the Ferry
//! Building corridor, the overhead is strung to its published sizes
//! (`data/trolley-overhead-gauge.json`). Switched on, the contact wires keep their paths at the
//! 4/0 grooved wire's radius; every mid-block cross span runs pole to fitting to pole at the
//! 8 mm rope's radius, each inner point on a contact wire it holds, each end rising from its
//! outermost fitting at no more than the standard's slope; the hangers those spans hung are gone
//! and nothing else changes. The switch is process-wide: the test holds `OVERHEAD_SWITCHES`.
use eo_props::overhead::{self, TrolleyGauge, Wire, WireKind};
use std::sync::Arc;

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
        overhead::set_wire_gauge(on);
        overhead::install(&w, overhead::DropBuilding::from_city(&city.buildings)).unwrap();
        keys.iter().flat_map(|&k| overhead::plan_tile(&w, k).wires).collect()
    };
    let off = plan(false);
    let on = plan(true);
    overhead::set_wire_gauge(false);
    (off, on)
}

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
fn wire_gauge_strings_spans_to_the_fittings() {
    let _held = crate::OVERHEAD_SWITCHES.lock().unwrap_or_else(|e| e.into_inner());
    let (off, on) = plans();
    let g = TrolleyGauge::get();
    let kinds = |v: &[Wire], k: WireKind| v.iter().filter(|w| w.kind == k).cloned().collect::<Vec<_>>();
    // contact wires: the same paths, at the 4/0 radius.
    let (c0, c1) = (kinds(&off, WireKind::Contact), kinds(&on, WireKind::Contact));
    assert_eq!(c0.len(), c1.len());
    for (a, b) in c0.iter().zip(&c1) {
        assert_eq!(a.points, b.points, "a contact wire moved");
        assert!((b.radius_m as f64 - g.contact_r).abs() < 1e-6);
    }
    // spans: as many, at the rope's radius.
    let (s0, s1) = (kinds(&off, WireKind::Span), kinds(&on, WireKind::Span));
    assert_eq!(s0.len(), s1.len(), "the switch added or removed span wires");
    assert!(s1.iter().all(|s| (s.radius_m as f64 - g.span_r).abs() < 1e-6));
    // the mid-block cross spans: every inner point on a contact wire, ends at the slope or under it.
    let reach = (g.contact_r + g.span_r) as f32 + 1e-3;
    let mut carried = 0;
    let mut slopes: Vec<f64> = vec![];
    for s in &s1 {
        let inner = &s.points[1..s.points.len() - 1];
        if inner.is_empty() || !inner.iter().all(|p| c1.iter().any(|c| to_wire(*p, c) <= reach)) {
            continue;
        }
        carried += 1;
        if carried <= 6 {
            let m = s.points[s.points.len() / 2];
            eprintln!("carried span {carried}: ends ({:.1},{:.1},{:.1}) ({:.1},{:.1},{:.1}), middle ({:.1},{:.1},{:.1})", s.points[0][0], s.points[0][1], s.points[0][2], s.points.last().unwrap()[0], s.points.last().unwrap()[1], s.points.last().unwrap()[2], m[0], m[1], m[2]);
        }
        let n = s.points.len();
        for (end, fit) in [(s.points[0], s.points[1]), (s.points[n - 1], s.points[n - 2])] {
            let run = ((end[0] - fit[0]) as f64).hypot((end[2] - fit[2]) as f64);
            let rise = (end[1] - fit[1]) as f64;
            assert!(run > 0.5 && rise >= -1e-3 && rise <= g.span_rise * run + 1e-3, "a span end rises {rise:.2} m over {run:.2} m");
            slopes.push(rise / run);
        }
    }
    assert!(carried >= 4, "only {carried} cross spans carried down to their fittings");
    // their hangers are gone; nothing else changes.
    let (h0, h1) = (kinds(&off, WireKind::Hanger), kinds(&on, WireKind::Hanger));
    assert!(h1.len() < h0.len(), "hangers {} with the switch, {} without", h1.len(), h0.len());
    for k in [WireKind::Primary, WireKind::Secondary, WireKind::Comm, WireKind::Drop, WireKind::Guy] {
        let (a, b) = (kinds(&off, k), kinds(&on, k));
        assert_eq!(a.len(), b.len());
        assert!(a.iter().zip(&b).all(|(x, y)| x.points == y.points && x.radius_m == y.radius_m), "{k:?} wires changed");
    }
    slopes.sort_by(|a, b| a.total_cmp(b));
    eprintln!(
        "cross spans {} of {} carried to their fittings; end slopes min {:.3} median {:.3} max {:.3}; hangers {} -> {}",
        carried,
        s1.len(),
        slopes[0],
        slopes[slopes.len() / 2],
        slopes[slopes.len() - 1],
        h0.len(),
        h1.len()
    );
}
