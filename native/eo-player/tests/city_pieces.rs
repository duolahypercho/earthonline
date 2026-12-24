//! A ramp's foot, a bridge's two decks and a tunnel's mouth, cut out of the built city
//! (`examples/cut_city.rs`), so a drive over each takes a second and loads no city.
//!
//! A piece holds what collision asks of a [`GroundProvider`] near its ways: the ground's
//! heights on the lattice a tile samples, the tunnels' cuts, the drawn street and decks, and
//! the height the plan gives along each way (the decks' profile and the paving, not collision).

use eo_player::world::{GroundProvider, SurfaceMesh, TileKey};
use eo_structures::TerrainCut;
use serde::{Deserialize, Serialize};

#[derive(Serialize, Deserialize)]
pub struct Piece {
    pub source: String,
    /// The first sample, how many along x and z, metres apart, and the heights row by row in z.
    pub origin: [f64; 2],
    pub count: [usize; 2],
    pub apart: f64,
    pub heights: Vec<f32>,
    pub cuts: Vec<Cut>,
    /// Tile, street, barriers.
    pub tiles: Vec<([i32; 2], Vec<[[f64; 3]; 3]>, Vec<[[f64; 3]; 3]>)>,
    /// Name, points a metre apart with their planned height.
    pub ways: Vec<(String, Vec<[f64; 3]>)>,
}

#[derive(Serialize, Deserialize)]
pub struct Cut {
    pub ring: Vec<[f64; 2]>,
    pub floor: f64,
    pub canopy: bool,
    pub buried_roof: Option<f64>,
}

/// A [`Piece`] as the ground of a collision world.
pub struct Ground {
    pub piece: Piece,
    cuts: Vec<TerrainCut>,
}

impl From<Piece> for Ground {
    fn from(piece: Piece) -> Self {
        let cuts = piece.cuts.iter().map(|c| {
            let end = |start: f64, pick: fn(f64, f64) -> f64| [0, 1].map(|i| c.ring.iter().map(|p| p[i]).fold(start, pick));
            TerrainCut { chain: 0, s0: 0.0, s1: 0.0, ring: c.ring.clone(), floor: c.floor, min: end(f64::INFINITY, f64::min), max: end(f64::NEG_INFINITY, f64::max), canopy: c.canopy, buried_roof: c.buried_roof }
        }).collect();
        Self { piece, cuts }
    }
}

impl GroundProvider for Ground {
    /// Between the samples, linear; past the last, as the last.
    fn ground_y(&self, x: f64, z: f64) -> f64 {
        let p = &self.piece;
        let [(i, u), (j, v)] = [(x, 0), (z, 1)].map(|(at, axis)| {
            let k = ((at - p.origin[axis]) / p.apart).clamp(0.0, (p.count[axis] - 1) as f64);
            let low = (k as usize).min(p.count[axis] - 2);
            (low, k - low as f64)
        });
        let h = |i: usize, j: usize| f64::from(p.heights[j * p.count[0] + i]);
        (h(i, j) * (1.0 - u) + h(i + 1, j) * u) * (1.0 - v) + (h(i, j + 1) * (1.0 - u) + h(i + 1, j + 1) * u) * v
    }

    fn surface_tile(&self, key: TileKey) -> Option<SurfaceMesh> {
        let (_, street, barrier) = self.piece.tiles.iter().find(|t| t.0 == [key.x, key.z])?;
        Some(SurfaceMesh { street: street.clone(), barrier: barrier.clone() })
    }

    fn multi_level(&self) -> bool {
        true
    }

    fn terrain_cuts_in(&self, min: [f64; 2], max: [f64; 2]) -> Vec<&TerrainCut> {
        self.cuts.iter().filter(|c| (0..2).all(|i| c.max[i] >= min[i] && c.min[i] <= max[i])).collect()
    }

    fn terrain_cut(&self, x: f64, z: f64) -> Option<f64> {
        self.cuts.iter().filter(|c| c.contains(x, z)).map(|c| c.floor).min_by(f64::total_cmp)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use eo_player::routes::{DrivePilot, WalkPilot};
    use eo_player::world::{BuildingSet, CollisionWorld};
    use eo_player::{Mode, Player};
    use glam::DVec3;
    use rapier3d::parry::shape::HeightFieldFlags;
    use std::sync::Arc;

    fn piece(name: &str) -> Arc<Ground> {
        let at = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(format!("tests/data/{name}.json.gz"));
        let piece: Piece = serde_json::from_slice(&eo_data::read_maybe_gzip(&at).unwrap()).unwrap();
        Arc::new(piece.into())
    }

    /// The way driven or run, with the ground's inner edges smoothed or as before: where it was
    /// each step. A car goes at 50 km/h. Never 0.3 m off the plan's height, as the city's own tests ask.
    fn go(ground: &Arc<Ground>, name: &str, way: &[[f64; 3]], drives: bool, smooth: bool) -> Vec<DVec3> {
        let mut cw = CollisionWorld::new(ground.clone(), Arc::new(BuildingSet::empty()), 2);
        let (a, b, middle) = (way[0], way[3], way[way.len() / 2]);
        cw.load_blocking(DVec3::from(middle), 260.0);
        let flags = if smooth { HeightFieldFlags::FIX_INTERNAL_EDGES } else { HeightFieldFlags::empty() };
        for (_, c) in cw.physics.colliders.iter_mut() {
            if let Some(field) = c.shape_mut().as_heightfield_mut() {
                field.set_flags(flags);
            }
        }
        let mut player = Player::new(DVec3::from(a), 0.0);
        if drives {
            let car = player.spawn_vehicle_below(&mut cw, DVec3::new(a[0], a[1] + 1.0, a[2]), (b[0] - a[0]).atan2(b[2] - a[2]));
            player.enter_vehicle(car);
            assert!(matches!(player.mode, Mode::Driving(_)), "{name}: could not enter the car");
        }
        let plan: Vec<[f64; 2]> = way.iter().map(|p| [p[0], p[2]]).collect();
        let (mut drive, mut walk) = (DrivePilot::new(plan.clone(), 14.0), WalkPilot::new(plan, true));
        let (mut at, mut near, mut worst, mut down) = (vec![], 0, 0f64, 0);
        for step in 0..60 * 60 {
            if if drives { drive.done() } else { walk.done() } {
                break;
            }
            let input = if drives { drive.input(&player, &cw) } else { walk.input(&mut player, &cw) };
            player.fixed_step(&mut cw, &input);
            let p = if drives { player.vehicles[0].datum(&cw) } else { player.character.feet() };
            at.push(p);
            down += usize::from(drives && player.vehicles[0].wheels_in_contact() == 4);
            let off = |k: &usize| (way[*k][0] - p.x).hypot(way[*k][2] - p.z);
            near = (near..(near + 10).min(way.len())).min_by(|i, j| off(i).total_cmp(&off(j))).unwrap();
            let high = p.y - way[near][1];
            worst = worst.max(high.abs());
            assert!(high.abs() < 0.3, "{name}, drives {drives}, smooth {smooth}: step {step}, {high:.3} m off the plan at {p:?}");
        }
        assert!(if drives { drive.done() } else { walk.done() }, "{name}, drives {drives}, smooth {smooth}: stopped at point {near} of {}", way.len());
        println!("{name}, drives {drives}, smooth {smooth}: {} m in {} steps, at most {worst:.3} m off the plan, four wheels down in {down}", way.len(), at.len());
        // Before the tunnel the street rises 0.84 m in 6 m and falls again: at 50 km/h the car leaves it.
        assert!(!drives || at.len() - down <= 60, "{name}: a wheel off the road for over a second, {} of {} steps", at.len() - down, at.len());
        at
    }

    fn holds(name: &str) {
        let ground = piece(name);
        for (way, points) in &ground.piece.ways {
            for drives in [true, false] {
                let [sharp, smooth] = [false, true].map(|s| go(&ground, way, points, drives, s));
                assert!(sharp == smooth, "{way}, drives {drives}: the ground's edges changed the way");
            }
        }
    }

    #[test]
    fn a_ramps_foot_carries_a_car_and_a_walker() {
        holds("ramp-foot");
    }

    #[test]
    fn a_bridges_two_decks_carry_a_car_and_a_walker() {
        holds("bridge-decks");
    }

    #[test]
    fn a_tunnels_mouth_carries_a_car_and_a_walker() {
        holds("tunnel-mouth");
    }
}
