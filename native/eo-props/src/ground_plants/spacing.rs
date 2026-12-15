//! Resolve grass crowns across adjacent street ribbons and streaming cells.
//! A candidate loses to any higher priority neighbour, even one which is
//! itself suppressed. This keeps the decision local to one crown diameter.
use super::{GroundPlant, table};
use std::collections::HashMap;

pub(crate) fn diameter() -> f64 {
    table().iter().filter(|s| s.native_grass()).map(|s| f64::from(s.spread_m[1])).fold(0., f64::max)
}

pub(crate) fn separate(plants: &mut Vec<GroundPlant>, cell: f64) {
    let species = table();
    let mut grid = HashMap::<(i32, i32), Vec<usize>>::new();
    let key = |p: &GroundPlant| ((p.pos[0] / cell).floor() as i32, (p.pos[2] / cell).floor() as i32);
    let radius = |p: &GroundPlant| {
        f64::from(species[p.species as usize].spread_m[1] * p.scale[0].max(p.scale[2])) * 0.5
    };
    let mut keep = vec![true; plants.len()];
    for (i, p) in plants.iter().enumerate() {
        if !species[p.species as usize].native_grass() {
            continue;
        }
        let (x, z) = key(p);
        for a in x - 1..=x + 1 {
            for b in z - 1..=z + 1 {
                let Some(bucket) = grid.get(&(a, b)) else { continue };
                for &j in bucket {
                    let q = &plants[j];
                    if (p.pos[0] - q.pos[0]).powi(2) + (p.pos[2] - q.pos[2]).powi(2) < (radius(p) + radius(q)).powi(2) {
                        keep[if p.seed > q.seed { j } else { i }] = false;
                    }
                }
            }
        }
        grid.entry((x, z)).or_default().push(i);
    }
    let mut flags = keep.into_iter();
    plants.retain(|_| flags.next().unwrap());
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ground_plants::{Site, species::index};

    #[test]
    fn neighbouring_cells_agree_on_the_winning_grass() {
        let plant = |name, x, seed| GroundPlant {
            species: index(name).unwrap() as u16, site: Site::Crack, pos: [x, 0., -0.1],
            yaw: 0., scale: [1.; 3], lean: 0., tint: [1.; 3], grad: [0.; 2], seed,
        };
        let a = plant("red-fescue", -0.12, 3);
        let b = plant("california-oatgrass", 0.11, 5);
        let c = plant("red-fescue", 0.66, 1);
        let mut all = vec![a, b, c];
        separate(&mut all, diameter());
        assert_eq!(all, [b, c]);
        let mut left = vec![b, a];
        separate(&mut left, diameter());
        assert_eq!(left, [b]);
    }

    #[test]
    fn every_grass_mesh_fits_its_reserved_circle() {
        for s in table().iter().filter(|s| s.native_grass()) {
            for v in 0..s.variants {
                for level in 0..super::super::levels(s.form) {
                    let m = super::super::grow(s, v, level);
                    assert!(m.v.iter().all(|p| p.pos[0].hypot(p.pos[2]) <= 0.5 * s.spread_m[1] + 1e-6));
                }
            }
        }
    }
}
