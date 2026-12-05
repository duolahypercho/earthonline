//! The station's street wells as built (subway_well.rs): an escalator beside a
//! stair at the cited slope and widths, the mapped wall's width, headroom under
//! the portal, the flight landing in the box, and the sky through the opening
//! falling off down the well and into the covered run.

use eo_landmarks::access_sky::Room;
use eo_landmarks::subway::{self, Station};
use eo_landmarks::subway_deck::{self, StationBuild};
use eo_landmarks::subway_well::{WALL_M, Well};

const STREET_Y: f64 = 3.0;

fn build() -> (&'static Station, StationBuild) {
    let s = subway::station("Embarcadero").unwrap();
    let b = subway_deck::build(s, subway::dimensions().unwrap(), &|_, _| STREET_Y).unwrap();
    (s, b)
}

fn inside(p: [f64; 2], poly: &[[f64; 2]]) -> bool {
    let mut c = false;
    let n = poly.len();
    for i in 0..n {
        let (a, b) = (poly[i], poly[(i + n - 1) % n]);
        if (a[1] > p[1]) != (b[1] > p[1]) && p[0] < (b[0] - a[0]) * (p[1] - a[1]) / (b[1] - a[1]) + a[0] {
            c = !c;
        }
    }
    c
}

#[test]
fn each_well_holds_an_escalator_beside_a_stair_at_the_cited_slope() {
    let (_, b) = build();
    let d = subway::dimensions().unwrap();
    assert_eq!(b.wells.len(), 6);
    let clear = d.get("escalatorWidth").unwrap() + 2.0 * 0.2 + 0.1 + d.get("publicStairMinWidth").unwrap();
    for (w, r) in b.wells.iter().zip(b.ramps.iter().filter(|r| r.upper == 0)) {
        assert!((w.width() - clear).abs() < 1e-9 && (r.width - clear).abs() < 1e-9);
        // OSM way 128479073 (the Drumm Street well's retaining wall): 3.68 m centre to centre
        assert!((w.width() + WALL_M - 3.68).abs() < 0.05, "{:.2} m clear", w.width());
        // a landing at the street, the incline at the cited slope, a landing on the concourse
        let l = &r.line;
        assert_eq!(l.len(), 4);
        assert!((l[0][1] - STREET_Y).abs() < 1e-9 && (l[1][1] - STREET_Y).abs() < 1e-9);
        let run = (l[2][0] - l[1][0]).hypot(l[2][2] - l[1][2]);
        let deg = ((l[1][1] - l[2][1]) / run).atan().to_degrees();
        assert!((deg - d.get("escalatorSlopeDeg").unwrap()).abs() < 1e-6, "{deg:.3} degrees");
        assert!((l[3][1] - b.level_y[&-1]).abs() < 1e-9 && (l[2][1] - b.level_y[&-1]).abs() < 1e-9);
    }
}

#[test]
fn the_covered_run_keeps_its_headroom_and_lands_in_the_box() {
    let (_, b) = build();
    let local_min = subway::dimensions().unwrap().get("ceilingClearLocalMin").unwrap();
    for w in &b.wells {
        // under the portal head and wherever the soffit covers the flight
        for k in 0..=20 {
            let s = w.arc_s() + (w.s_end - w.arc_s()) * k as f64 / 20.0;
            assert!(w.head_at(s) - w.flight_y(s) >= local_min - 1e-9, "{:.2} m clear at {s:.1} m", w.head_at(s) - w.flight_y(s));
            assert!(w.head_at(s) <= w.top_y - 0.5 + 1e-9 && w.head_at(s) >= w.head_y);
        }
        // under the bulkhead where the covered run meets the concourse
        let d = subway::dimensions().unwrap();
        assert!(d.get("ceilingClearMin").unwrap() - (w.flight_y(w.s_body() - 0.4) - w.floor_y) >= local_min - 1e-9);
        assert!(w.s_body() - 0.4 >= w.open && w.s_body() <= w.s_end, "the bulkhead under the soffit, before the landing's end");
        let end = w.xz(w.s_end, 0.0);
        assert!(inside(end, &b.outline), "a flight's foot lands outside the box");
    }
}

/// The station's room as the deck bakes it: every well's portals and occluders.
fn room(b: &StationBuild) -> Room {
    Room { portals: b.wells.iter().flat_map(|w| w.portals()).collect(), transmit: vec![], occluders: b.wells.iter().flat_map(|w| w.occluders()).collect(), fill: 0.0, open: b.wells.iter().map(|w| (w.ring(), w.top_y)).collect() }
}

#[test]
fn daylight_falls_off_down_the_well_and_under_the_portal() {
    let (_, b) = build();
    let room = room(&b);
    let patches = room.patches();
    let up = [0.0, 1.0, 0.0];
    for w in &b.wells {
        let sky = |s: f64| {
            let q = w.xz(s, 0.0);
            room.visibility([q[0], w.flight_y(s) + 0.01, q[1]], up, &patches)
        };
        let (landing, mid, portal, foot) = (sky(w.s_top + 0.5), sky(w.arc_s() * 0.6), sky(w.open + 0.5), sky(w.s_foot));
        assert_eq!(sky(0.3), 1.0, "the landing at the street is out under the sky");
        assert!(landing > 0.35, "the landing at the open end sees {landing:.3} of the sky");
        // (past the head the opening is seen through the portal at a lower angle: the foot no darker than under it)
        assert!(landing > mid && mid > 2.0 * portal && mid > 2.0 * foot, "{landing:.3} {mid:.3} {portal:.3} {foot:.3}");
        assert!(portal < 0.15 && foot < 0.15, "under the roof: {portal:.3} at the portal, {foot:.3} at the foot");
        // a wall faces across the well: it sees less than the landing
        let s = w.arc_s() * 0.8;
        let q = w.xz(s, -w.half);
        assert!(w.flight_y(s) + 0.5 < w.top_y - 1.0);
        let wall = room.visibility([q[0], w.flight_y(s) + 0.5, q[1]], [w.r[0], 0.0, w.r[1]], &patches);
        assert!(wall > 0.02 && wall < landing, "a wall sees {wall:.3}");
    }
    // the fill: the wells' inter-reflection and the station's light, a few per cent of the open sky
    for w in &b.wells {
        let f = w.fill();
        assert!((0.03..0.12).contains(&f), "fill {f:.3}");
    }
}

#[test]
fn the_wells_surfaces_take_the_sky_bake() {
    let (_, b) = build();
    let baked: Vec<_> = b.deck.structures.iter().filter(|s| s.name.contains(":well-") && s.name.ends_with(":interior")).collect();
    assert!(baked.len() >= 2, "{:?}", b.deck.structures.iter().map(|s| &s.name).collect::<Vec<_>>());
    for s in baked {
        let sky = s.mesh.sky.as_ref().expect("a well surface without its sky");
        let (lo, hi) = sky.iter().fold((f32::MAX, f32::MIN), |(a, c), v| (a.min(*v), c.max(*v)));
        assert!(lo < 0.1 && hi > 0.3, "{}: sky {lo:.3}..{hi:.3}", s.name);
    }
    // the coping and railing stand at the street: lit as open ground
    assert!(b.deck.structures.iter().any(|s| s.name.contains(":granite") && !s.name.ends_with(":interior") && s.mesh.sky.is_none()));
}

#[test]
fn a_well_from_its_mapped_way() {
    let d = subway::dimensions().unwrap();
    let w = Well::new([0.0, 0.0], [12.0, 0.0], 2.0, -5.0, 0.8, d).unwrap();
    // the open end across, the far end's apex at the mapped way's end plus the wall
    let ring = w.ring();
    assert!(ring.iter().all(|q| q[0] >= -1e-9 && q[0] <= 12.0 + WALL_M + 1e-9));
    assert!(w.over_flight([5.0, 0.0]) && !w.over_flight([5.0, w.half + WALL_M + 0.1]) && !w.over_flight([w.s_body() + 0.1, 0.0]));
    assert!((w.flight_y(w.s_top) - 2.0).abs() < 1e-12 && (w.flight_y(w.s_foot) + 5.0).abs() < 1e-9);
}
