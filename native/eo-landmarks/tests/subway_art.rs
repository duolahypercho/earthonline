//! (`--subway-art`) With the station drawn as its baked art (eo-app station.rs), the deck
//! draws only the street entrances the art leaves out, and walks, bars and lays out the
//! same. Its own test binary: the switch is a process-wide static.

use eo_landmarks::subway;
use eo_landmarks::subway_deck::{self, StationBuild};

const STREET_Y: f64 = 3.0;

fn build() -> StationBuild {
    subway_deck::build(subway::station("Embarcadero").unwrap(), subway::dimensions().unwrap(), &|_, _| STREET_Y).unwrap()
}

fn triangles(b: &StationBuild) -> usize {
    b.deck.structures.iter().map(|s| s.mesh.indices.len() / 3).sum()
}

#[test]
fn the_art_leaves_the_deck_its_entrances_and_its_collision() {
    eo_landmarks::features::set_subway_art(false);
    let blockout = build();
    eo_landmarks::features::set_subway_art(true);
    let art = build();
    eo_landmarks::features::set_subway_art(false);
    assert_eq!(art.deck.walk, blockout.deck.walk, "the walk");
    assert_eq!(art.deck.barrier, blockout.deck.barrier, "the barriers");
    assert_eq!(art.deck.guard, blockout.deck.guard, "the guards");
    assert_eq!(art.layout_json(), blockout.layout_json(), "the layout the art is built on");
    assert_eq!(art.deck.lights.len(), blockout.deck.lights.len(), "the lamps (the gather's)");
    let (all, kept) = (triangles(&blockout), triangles(&art));
    assert!(kept > 0 && kept < all, "the entrances only: {kept} of {all} triangles drawn");
    // every part drawn a street well's (subway_well.rs finishes)
    // (and the lift's car, its doors and its landing doors, which ride with the player in either drawing)
    let wells = ["well-wall", "well-floor", "granite", "stainless", "aluminium", "bronze", "rubber", "paint", "esc-steps", "lift-car", "lift-door", "lift-landing"];
    for s in &art.deck.structures {
        assert!(wells.iter().any(|k| s.name.contains(&format!(":{k}"))), "{} drawn with the art", s.name);
    }
    // every drawn vertex at the street's wells (the lift's parts aside): none on a platform level
    let deepest = art.level_y[&-2];
    for s in art.deck.structures.iter().filter(|s| !s.name.contains(":lift-")) {
        for p in s.mesh.positions.chunks_exact(3) {
            assert!(f64::from(p[1]) > deepest, "{}: a vertex at y {} under the Muni level", s.name, p[1]);
        }
    }
}
