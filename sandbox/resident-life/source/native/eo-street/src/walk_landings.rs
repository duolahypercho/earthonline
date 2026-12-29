//! Flat, solid landings drawn with a building's entry.
//! Residents can walk across these between the last paving triangle and
//! the leaf. Vehicle grade and subsequent foundation probes must keep
//! seeing the original street, even after the first visit.

use crate::StreetWorld;
use std::collections::HashMap;
use std::sync::{OnceLock, RwLock};

type Xz = [f64; 2];

#[derive(Clone, Copy)]
struct Landing {
    origin: Xz,
    across: Xz,
    forward: Xz,
    height: f64,
}

impl Landing {
    // Use the same three corners as the collision quad. Dual vectors
    // map a world point to fractions along its edges.
    fn new([a, b, c, d]: [Xz; 4], height: f64) -> Option<Self> {
        if ![a, b, c, d].into_iter().flatten().all(f64::is_finite)
            || (0..2).any(|k| (a[k] + c[k] - b[k] - d[k]).abs() > 1e-6)
        {
            return None;
        }
        let [ux, uz] = [b[0] - a[0], b[1] - a[1]];
        let [vx, vz] = [c[0] - b[0], c[1] - b[1]];
        // These are building thresholds. Bound the tile span even for
        // malformed placement data.
        if [ux, uz, vx, vz].iter().any(|v| v.abs() > crate::STREET_TILE_M) {
            return None;
        }
        let det = ux * vz - uz * vx;
        (height.is_finite() && det.is_finite() && det.abs() > 1e-9).then(|| Self {
            origin: a,
            across: [vz / det, -vx / det],
            forward: [-uz / det, ux / det],
            height,
        })
    }

    fn contains(&self, x: f64, z: f64) -> bool {
        let inside = |axis: Xz| {
            let t = (x - self.origin[0]) * axis[0] + (z - self.origin[1]) * axis[1];
            (-1e-9..=1.0 + 1e-9).contains(&t)
        };
        inside(self.across) && inside(self.forward)
    }
}

type Tile = (i32, i32);

#[derive(Default)]
struct Index {
    tiles: HashMap<Tile, Vec<(u32, Landing)>>,
    owners: HashMap<u32, Vec<Tile>>,
}

impl Index {
    fn remove(&mut self, building: u32) {
        if let Some(old) = self.owners.remove(&building) {
            for key in old {
                if let Some(landings) = self.tiles.get_mut(&key) {
                    landings.retain(|(owner, _)| *owner != building);
                    if landings.is_empty() {
                        self.tiles.remove(&key);
                    }
                }
            }
        }
    }

    fn install(&mut self, building: u32, corners: [Xz; 4], landing: Landing) {
        self.remove(building);
        // A doorway can straddle a tile edge or corner. Index the whole
        // footprint so walkers elsewhere never scan a city's shop list.
        let keys = corners.map(|[x, z]| crate::tile_key(x, z));
        let xs = keys.map(|k| k.0);
        let zs = keys.map(|k| k.1);
        let mut occupied = Vec::new();
        for i in *xs.iter().min().unwrap()..=*xs.iter().max().unwrap() {
            for j in *zs.iter().min().unwrap()..=*zs.iter().max().unwrap() {
                self.tiles.entry((i, j)).or_default().push((building, landing));
                occupied.push((i, j));
            }
        }
        self.owners.insert(building, occupied);
    }

    fn floor(&self, x: f64, z: f64, ground: f64) -> f64 {
        let Some(doors) = self.tiles.get(&crate::tile_key(x, z)) else {
            return ground;
        };
        doors
            .iter()
            .map(|(_, p)| p)
            .filter(|p| p.height > ground && p.contains(x, z))
            .fold(ground, |y, p| y.max(p.height))
    }
}

#[derive(Default)]
pub(crate) struct WalkLandings(OnceLock<RwLock<Index>>);

impl StreetWorld {
    /// Publish the active kit door's actual flat quad. Rebuilding a door
    /// replaces its old extent. An ordinary world never allocates a map.
    pub fn set_walk_landing(&self, building: u32, quad: Option<([Xz; 4], f64)>) {
        let slot = &self.surface_owner().walk_landings.0;
        if let Some((q, y)) = quad
            && let Some(landing) = Landing::new(q, y)
        {
            slot.get_or_init(Default::default)
                .write()
                .unwrap_or_else(|e| e.into_inner())
                .install(building, q, landing);
        } else if let Some(map) = slot.get() {
            let exists = map
                .read()
                .unwrap_or_else(|e| e.into_inner())
                .owners
                .contains_key(&building);
            if exists {
                map.write().unwrap_or_else(|e| e.into_inner()).remove(building);
            }
        }
    }

    pub(crate) fn with_walk_landing(&self, x: f64, z: f64, ground: f64) -> f64 {
        let Some(map) = self.surface_owner().walk_landings.0.get() else {
            return ground;
        };
        map.read().unwrap_or_else(|e| e.into_inner()).floor(x, z, ground)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn walk_landings_follow_owners_across_tiles_without_cutting_higher_walks() {
        let q = [[-1., -0.5], [1., -0.5], [1., 0.5], [-1., 0.5]];
        let mut map = Index::default();
        map.install(3, q, Landing::new(q, 1.).unwrap());
        map.install(4, q, Landing::new(q, 2.).unwrap());
        for [x, z] in q {
            assert_eq!(map.floor(x, z, 0.), 2.);
            assert_eq!(map.floor(x, z, 3.), 3.);
        }
        let moved = q.map(|[x, z]| [x + 2. * crate::STREET_TILE_M, z]);
        map.install(4, moved, Landing::new(moved, 1.5).unwrap());
        assert_eq!(map.floor(-0.2, -0.1, 0.), 1.);
        assert_eq!(map.floor(2. * crate::STREET_TILE_M, 0., 0.), 1.5);
        map.remove(3);
        map.remove(4);
        assert!(map.tiles.is_empty() && map.owners.is_empty());
        assert!(Landing::new([[0., 0.]; 4], 1.).is_none());
    }
}
