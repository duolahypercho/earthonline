//! Include long sidewalks in spatial queries outside their owning tile.
//! Only the owner holds the actual street data and controls its lifetime.
use super::{Footway, FootwayId, Network, TILE_M, TileKey};
use crate::geom::P2;
use std::collections::{HashMap, hash_map::Entry};

#[derive(Default)]
pub(super) struct FootwayIndex(HashMap<TileKey, Vec<FootwayId>>);

fn cells(way: &Footway, mut visit: impl FnMut(TileKey)) {
    for segment in way.pts.windows(2) {
        let [a, b] = [segment[0], segment[1]];
        let start = TileKey::of(a[0], a[1]);
        let end = TileKey::of(b[0], b[1]);
        if start == end {
            if start != way.tile {
                visit(start);
            }
            continue;
        }
        // Split long diagonals so index cost grows with length rather
        // than the area of the bounding rectangle.
        let delta = [b[0] - a[0], b[1] - a[1]];
        let steps = (delta[0].abs().max(delta[1].abs()) / TILE_M).ceil().max(1.) as usize;
        let mut lo = start;
        for i in 1..=steps {
            let u = i as f64 / steps as f64;
            let hi = if i == steps {
                end
            } else {
                TileKey::of(a[0] + delta[0] * u, a[1] + delta[1] * u)
            };
            for x in lo.x.min(hi.x)..=lo.x.max(hi.x) {
                for z in lo.z.min(hi.z)..=lo.z.max(hi.z) {
                    let key = TileKey { x, z };
                    if key != way.tile {
                        visit(key)
                    }
                }
            }
            lo = hi;
        }
    }
}

impl FootwayIndex {
    pub(super) fn add(&mut self, id: FootwayId, way: &Footway) {
        if !way.alive || !way.routable {
            return;
        }
        cells(way, |cell| {
            let ids = self.0.entry(cell).or_default();
            if ids.last() != Some(&id) {
                ids.push(id)
            }
        });
    }
    pub(super) fn remove(&mut self, id: FootwayId, way: &Footway) {
        cells(way, |cell| {
            if let Entry::Occupied(mut entry) = self.0.entry(cell) {
                entry.get_mut().retain(|&other| other != id);
                if entry.get().is_empty() {
                    entry.remove();
                }
            }
        })
    }
}
impl Network {
    /// Visit only polylines that can reach the query and would not be
    /// inspected by the usual tile search. Exact distance still decides.
    pub(crate) fn across_tile_footways(
        &self,
        pos: P2,
        radius: f64,
        padding: f64,
        mut visit: impl FnMut(FootwayId),
    ) {
        let lower = |r: f64| TileKey::of(pos[0] - r, pos[1] - r);
        let upper = |r: f64| TileKey::of(pos[0] + r, pos[1] + r);
        let (a, b) = (lower(radius), upper(radius));
        let (lo, hi) = (lower(radius + padding), upper(radius + padding));
        for x in a.x..=b.x {
            for z in a.z..=b.z {
                if let Some(ids) = self.footway_index.0.get(&TileKey { x, z }) {
                    for &id in ids {
                        let owner = self.footways[id as usize].tile;
                        if owner.x < lo.x || owner.x > hi.x || owner.z < lo.z || owner.z > hi.z {
                            visit(id);
                        }
                    }
                }
            }
        }
    }
}
