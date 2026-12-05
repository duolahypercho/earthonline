//! A deck under the ground (a subway station, eo-landmarks subway_deck.rs):
//! the terrain is opened over its stairwell, the floor clamp lets a body be
//! under the ground inside the deck's underground region and nowhere else,
//! and a walker goes down the stair from the street to the floor below.

use eo_player::world::{self, BuildingSet, CollisionWorld, DeckOpening, DeckPart, Decks, GroundProvider, TileKey, UndergroundRegion};
use eo_player::{Player, StepInput};
use glam::DVec3;
use std::sync::Arc;

struct Flat;

impl GroundProvider for Flat {
    fn ground_y(&self, _x: f64, _z: f64) -> f64 {
        0.0
    }
    fn surface_tile(&self, _key: TileKey) -> Option<world::SurfaceMesh> {
        None
    }
}

/// A stair 2 m wide down +z at 30 degrees from the street (y 0) to a floor 5 m under it, then 12 m of floor.
const DEPTH: f64 = 5.0;
fn run() -> f64 {
    DEPTH / 30f64.to_radians().tan()
}

fn station() -> Decks {
    let r = run();
    let q = |a: [f64; 3], b: [f64; 3], c: [f64; 3], d: [f64; 3]| [[a, b, c], [a, c, d]];
    let mut walk = vec![];
    walk.extend(q([-1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, -DEPTH, r], [-1.0, -DEPTH, r]));
    walk.extend(q([-4.0, -DEPTH, r], [4.0, -DEPTH, r], [4.0, -DEPTH, r + 12.0], [-4.0, -DEPTH, r + 12.0]));
    // the stairwell's side walls (barriers) from the floor to over the street
    let mut barrier = vec![];
    for x in [-1.05, 1.05] {
        barrier.extend(q([x, -DEPTH - 0.2, -0.5], [x, -DEPTH - 0.2, r], [x, 2.0, r], [x, 2.0, -0.5]));
    }
    Decks {
        parts: vec![DeckPart { name: "station".into(), walk, barrier, ..Default::default() }],
        openings: vec![DeckOpening { ring: vec![[-1.1, -0.2], [1.1, -0.2], [1.1, r + 0.3], [-1.1, r + 0.3]], floor_y: -DEPTH }],
        underground: vec![
            UndergroundRegion { ring: vec![[-4.5, r - 0.5], [4.5, r - 0.5], [4.5, r + 12.5], [-4.5, r + 12.5]], y0: -DEPTH - 1.0, y1: 2.0 },
            UndergroundRegion { ring: vec![[-1.1, -0.2], [1.1, -0.2], [1.1, r + 0.3], [-1.1, r + 0.3]], y0: -DEPTH - 1.0, y1: 2.0 },
        ],
        ..Default::default()
    }
}

fn world() -> CollisionWorld {
    let mut cw = CollisionWorld::new(Arc::new(Flat), Arc::new(BuildingSet::empty().with_decks(station())), 1);
    cw.load_blocking(DVec3::new(0.0, 0.0, 5.0), 80.0);
    cw
}

#[test]
fn the_terrain_is_open_over_the_stairwell_only() {
    let cw = world();
    // inside the opening the floor queries answer the floor under it; outside, the terrain
    assert!((cw.floor_y(0.0, run() * 0.5) + DEPTH).abs() < 1e-3, "opening floor {}", cw.floor_y(0.0, run() * 0.5));
    assert_eq!(cw.floor_y(3.0, run() * 0.5), 0.0);
    assert_eq!(cw.floor_y(0.0, -3.0), 0.0);
    // a ray down the stairwell meets the stair, not the terrain
    let mid = run() * 0.5;
    let hit = cw.raycast(DVec3::new(0.0, 1.0, mid), DVec3::NEG_Y, 10.0, world::layer::WORLD | world::layer::STREET, None).unwrap();
    assert!((hit.point.y + DEPTH * 0.5).abs() < 0.1, "stair at {}", hit.point.y);
}

#[test]
fn the_floor_clamp_holds_a_body_under_the_ground_only_in_the_station() {
    let cw = world();
    let r = run();
    // in the station's region, under the terrain: the deck floor under it, not the terrain over it
    assert!((cw.floor_under(0.0, r + 6.0, -DEPTH + 0.9) + DEPTH).abs() < 1e-3);
    // outside it the old clamp: a body under the terrain goes back to the terrain
    assert_eq!(cw.floor_under(20.0, r + 6.0, -DEPTH + 0.9), 0.0);
}

#[test]
fn a_walker_goes_down_the_stair_to_the_floor_below() {
    let mut cw = world();
    let mut p = Player::new(DVec3::new(0.0, 0.05, -3.0), 0.0); // facing +z, the stair's way down
    for _ in 0..30 {
        p.fixed_step(&mut cw, &StepInput::default());
    }
    let mut lowest: f64 = 1.0;
    for _ in 0..600 {
        p.fixed_step(&mut cw, &StepInput { move_y: 1.0, ..Default::default() });
        let f = p.character.feet();
        lowest = lowest.min(f.y);
        assert!(f.y > -DEPTH - 0.3, "fell through the station floor: {f:?}");
        if f.z > run() + 8.0 {
            break;
        }
    }
    let f = p.character.feet();
    assert!(f.z > run() + 2.0, "never reached the floor below: {f:?}");
    assert!((f.y + DEPTH).abs() < 0.1, "not standing on the station floor: {f:?}");
    assert!(lowest > -DEPTH - 0.3);
}

/// The stair as a running escalator, up toward the street at 0.5 m/s along the incline.
fn escalator() -> eo_landmarks::access::Conveyor {
    let r = run();
    eo_landmarks::access::Conveyor { p: [0.0, 0.0], u: [0.0, 1.0], x: 0.0, half: 1.0, s0: 0.0, s1: r + 1.0, s_top: 0.0, s_foot: r, top_y: 0.0, floor_y: -DEPTH, tan: 30f64.to_radians().tan(), pitch: 0.4, speed: -0.5 }
}

#[test]
fn a_body_standing_on_the_escalator_rides_it_up_to_the_street() {
    let mut decks = station();
    decks.conveyors = vec![escalator()];
    let mut cw = CollisionWorld::new(Arc::new(Flat), Arc::new(BuildingSet::empty().with_decks(decks)), 1);
    cw.load_blocking(DVec3::new(0.0, 0.0, 5.0), 80.0);
    let r = run();
    // standing still on the belt's bottom landing, facing up the stair
    let mut p = Player::new(DVec3::new(0.0, -DEPTH + 0.05, r + 0.6), std::f64::consts::PI);
    for _ in 0..30 {
        p.fixed_step(&mut cw, &StepInput::default());
    }
    let start = p.character.feet();
    // ten seconds: 5 m along the incline, 4.3 m up the run and 2.5 m up
    for _ in 0..600 {
        p.fixed_step(&mut cw, &StepInput::default());
    }
    let f = p.character.feet();
    assert!(start.z - f.z > 3.6 && start.z - f.z < 5.1, "carried {:.2} m up the run", start.z - f.z);
    assert!(f.y - start.y > 2.0, "rose {:.2} m", f.y - start.y);
    assert!(f.x.abs() < 0.05, "drifted across the belt {f:?}");
    // to the end of the belt at the street, and no further
    for _ in 0..1200 {
        p.fixed_step(&mut cw, &StepInput::default());
    }
    let f = p.character.feet();
    assert!(f.y.abs() < 0.1 && f.z > -0.6 && f.z < 0.3, "left at the street {f:?}");
    // off the belt (the floor below) a body stands still
    let mut q = Player::new(DVec3::new(3.0, -DEPTH + 0.05, r + 6.0), 0.0);
    for _ in 0..120 {
        q.fixed_step(&mut cw, &StepInput::default());
    }
    assert!((q.character.feet() - DVec3::new(3.0, -DEPTH, r + 6.0)).length() < 0.05);
}
