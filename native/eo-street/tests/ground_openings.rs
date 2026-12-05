//! The street surface's openings over underground decks (`set_ground_openings`:
//! a subway station's stairwells, `--subway`): a sidewalk opening leaves the
//! sidewalk faces inside it out of the drawn tile, and only those, and the
//! street ground (`--street-ground`) does not fill the hole they leave.
//! (Its own test binary: the openings are process-wide.)

use eo_data::{City, DataPaths, ElevationGrid};
use eo_street::{BuildingIndex, Layer, StreetCity, StreetOptions, StreetWorld, Terrain, set_ground_openings, tile_key};
use std::sync::Arc;

fn world() -> StreetWorld {
    let paths = DataPaths::discover().unwrap();
    let city = City::load(&paths).unwrap();
    let elev = ElevationGrid::load(&paths).unwrap();
    let o = StreetOptions::load().unwrap();
    let lift = o.open_ground_lift;
    let rings: Vec<Vec<[f64; 2]>> = city.buildings.iter().map(|b| b.ring.iter().map(|p| [p[0] as f64, p[1] as f64]).collect()).collect();
    StreetWorld::build(o, StreetCity::load().unwrap(), Terrain { grid: Arc::new(elev), carpet_lift: lift }, BuildingIndex::new(rings))
}

fn inside(p: [f64; 2], ring: &[[f64; 2]]) -> bool {
    let mut c = false;
    let mut j = ring.len() - 1;
    for i in 0..ring.len() {
        let (a, b) = (ring[i], ring[j]);
        if (a[1] > p[1]) != (b[1] > p[1]) && p[0] < (b[0] - a[0]) * (p[1] - a[1]) / (b[1] - a[1]) + a[0] {
            c = !c;
        }
        j = i;
    }
    c
}

/// Each face's centroid (plan) and layer, as the tile is drawn and collided with (the paving and its street ground).
fn faces(w: &StreetWorld, key: (i32, i32)) -> Vec<([f64; 2], Layer)> {
    let m = w.drawn_mesh(key);
    m.indices
        .chunks_exact(3)
        .zip(m.layers.iter())
        .map(|(t, l)| {
            let p = t.iter().map(|&i| m.positions[i as usize]).fold([0.0f64; 2], |a, q| [a[0] + q[0] as f64 / 3.0, a[1] + q[2] as f64 / 3.0]);
            (p, *l)
        })
        .collect()
}

#[test]
fn a_sidewalk_opening_leaves_out_the_faces_inside_it_only() {
    // a sidewalk on Market Street over Embarcadero station (the box's centre)
    let before = world();
    let probe = [1981.5 * eo_data::groundscale::scale(), -1643.5 * eo_data::groundscale::scale()];
    let key = tile_key(probe[0], probe[1]);
    let all = faces(&before, key);
    let walk = all.iter().filter(|(_, l)| *l == Layer::Sidewalk).min_by(|a, b| (a.0[0] - probe[0]).hypot(a.0[1] - probe[1]).total_cmp(&(b.0[0] - probe[0]).hypot(b.0[1] - probe[1]))).unwrap().0;
    // a 2 m by 6 m opening (a stairwell) on that sidewalk
    let ring = vec![[walk[0] - 1.0, walk[1] - 3.0], [walk[0] - 1.0, walk[1] + 3.0], [walk[0] + 1.0, walk[1] + 3.0], [walk[0] + 1.0, walk[1] - 3.0]];
    let had = all.iter().filter(|(p, l)| *l == Layer::Sidewalk && inside(*p, &ring)).count();
    assert!(had > 0, "no sidewalk faces in the test ring");
    set_ground_openings(vec![ring.clone()]);
    let after = world();
    let now = faces(&after, key);
    // (the clip leaves f32 slivers along the cut line: count what is inside the ring shrunk by 5 cm)
    let shrunk = vec![[walk[0] - 0.95, walk[1] - 2.95], [walk[0] - 0.95, walk[1] + 2.95], [walk[0] + 0.95, walk[1] + 2.95], [walk[0] + 0.95, walk[1] - 2.95]];
    let left = now.iter().filter(|(p, l)| *l != Layer::Carriageway && *l != Layer::Marking && inside(*p, &shrunk)).count();
    let ground = now.iter().filter(|(p, l)| *l == Layer::Ground && inside(*p, &shrunk)).count();
    assert_eq!(ground, 0, "{ground} street ground faces fill the opening");
    assert_eq!(left, 0, "{left} sidewalk faces left inside the opening");
    // the rest of the tile keeps its sidewalk
    let outside = |v: &[([f64; 2], Layer)]| v.iter().filter(|(p, l)| *l == Layer::Sidewalk && !inside(*p, &ring) && (p[0] - walk[0]).hypot(p[1] - walk[1]) > 8.0).count();
    assert_eq!(outside(&now), outside(&all), "faces away from the opening changed");
    set_ground_openings(vec![]);
}
