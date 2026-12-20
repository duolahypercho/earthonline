//! Bounded worker-side selection and residency. Each pump is synchronous
//! and does at most the requested number of tile reads/cooks. Only publish
//! the resulting change set to the scene, never do disk I/O on the draw path.
use super::{CellId, Ecef, Edge, GeoPos, INTERVALS, LocalFrame, Patch, Tile, TileStore};
use crate::geo::WGS84_A;
use anyhow::{Result, ensure};
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

pub const DETAIL_LEVEL: u8 = 16;

/// Select by range to the point of interest in metres, including while
/// tilted. Decouple this from height above the ellipsoid on high ground.
pub fn level_for_range(range: f64) -> Option<u8> {
    if !range.is_finite() || range < 0. {
        return None;
    }
    let ratio = 2.0 * WGS84_A / range.max(1.0);
    Some((ratio.log2().ceil() as u8).min(DETAIL_LEVEL))
}

/// Plan a balanced quadtree cut in O(depth) cells, independent of world area.
/// Refine the target and its edge neighbours. Each split requires all four
/// neighbours at least at the parent's resolution, even on another face.
/// Thus *any prefix* of the breadth-first order is a crack-fixable 2:1 cut.
fn splits(focus: CellId, limit: usize) -> Vec<CellId> {
    let Some(center) = focus.parent() else {
        return Vec::new();
    };
    let mut ring = BTreeSet::from([center]);
    ring.extend(Edge::ALL.map(|e| center.across(e).0));
    if focus.level() == DETAIL_LEVEL {
        // A site a metre away can be across two edges at a parent corner.
        // Walk the child graph so rotated cube faces need no special cases.
        // Straight and reverse steps only revisit the existing parent ring.
        for edge in Edge::ALL {
            let adjacent = focus.across(edge).0;
            ring.extend(Edge::ALL.map(|e| adjacent.across(e).0.parent().unwrap()));
        }
    }
    let mut levels = Vec::new();
    let target = focus.point([0.5; 2]).ecef();
    while !ring.is_empty() {
        let mut parents = BTreeSet::new();
        for &id in &ring {
            if let Some(p) = id.parent() {
                parents.insert(p);
                for edge in Edge::ALL {
                    parents.insert(id.across(edge).0.parent().unwrap());
                }
            }
        }
        // When the budget truncates a level, preserve the patches closest
        // to the requested position. Face number has no spatial priority.
        let mut ordered: Vec<_> = ring.into_iter().collect();
        ordered.sort_by_cached_key(|id| id.point([0.5; 2]).ecef().distance(target).to_bits());
        levels.push(ordered);
        ring = parents;
    }
    levels.into_iter().rev().flatten().take(limit).collect()
}

/// Apply atomically. Removed IDs leave this scene, but consumers may retain
/// their Arc snapshots through the last submitted draw. Replacements with
/// the same ID indicate a seam change. Previous and current origins allow
/// history reprojection. A fresh stream starts with no previous state.
pub struct ChangeSet {
    pub previous: Option<LocalFrame>,
    pub current: LocalFrame,
    pub rebased: bool,
    pub removed: Vec<CellId>,
    pub upserted: Vec<Patch>,
    pub loads: usize,
    pub settled: bool,
}

struct Entry {
    tile: Arc<Tile>,
    used: u64,
}

pub struct Stream {
    store: TileStore,
    capacity: usize,
    resident: BTreeMap<CellId, Entry>,
    active: BTreeMap<CellId, Patch>,
    origin: Option<LocalFrame>,
    epoch: u64,
    focus: Option<CellId>,
    plan: Vec<CellId>,
    globe: bool,
    settled: bool,
}

impl Stream {
    /// The capacity includes all fallback parents and the six pinned roots.
    /// Small budgets limit refinement, never coverage. Consumer snapshots
    /// and the fixed source rasters are separate from this resident budget.
    pub fn new(mut store: TileStore, capacity: usize) -> Result<Self> {
        ensure!(capacity >= 6, "need six roots");
        let mut resident = BTreeMap::new();
        for id in CellId::roots() {
            resident.insert(
                id,
                Entry {
                    tile: store.load(id)?,
                    used: 0,
                },
            );
        }
        Ok(Self {
            store,
            capacity,
            resident,
            active: BTreeMap::new(),
            origin: None,
            epoch: 0,
            focus: None,
            plan: Vec::new(),
            globe: false,
            settled: false,
        })
    }

    /// Retain a complete L3 base for the orbital silhouette. Splits are
    /// breadth first, so the same admission limit and 2:1 rule still apply.
    pub fn globe(store: TileStore) -> Result<Self> {
        let mut stream = Self::new(store, 1280)?;
        stream.globe = true;
        Ok(stream)
    }

    pub fn patches(&self) -> &BTreeMap<CellId, Patch> {
        &self.active
    }
    /// Position on a resident near triangle, split along the anti-diagonal.
    /// Returns None until detail is ready. Never pass a coarse orbital
    /// fallback to ground collision or use MSL heights as game y.
    pub fn detail_surface(&self, p: GeoPos) -> Option<Ecef> {
        sample_surface(&self.active, p)
    }

    /// Publish the current detail cut to physics or a server worker. Only
    /// immutable active triangles are retained. No lock or I/O on query.
    pub fn near_surface(&self) -> NearSurface {
        NearSurface {
            patches: self
                .active
                .iter()
                .filter(|(id, _)| id.level() == DETAIL_LEVEL)
                .map(|(&id, patch)| (id, patch.clone()))
                .collect(),
            geoid_m: self.store.geoid_m(),
        }
    }

    /// A peripheral leaf may have a stitched edge. Where exact contact
    /// matters only use the focused leaf for authoritative ground.
    pub fn focus(&self) -> Option<CellId> {
        self.focus
    }

    pub fn resident_count(&self) -> usize {
        self.resident.len()
    }
    pub fn store(&self) -> &TileStore {
        &self.store
    }

    /// A changed focus supersedes all outstanding requests. Already cooked
    /// tiles remain reusable until displaced by the new working set.
    pub fn pump(&mut self, eye: GeoPos, focus: CellId, budget: usize) -> Result<ChangeSet> {
        ensure!(focus.level() <= DETAIL_LEVEL, "focus deeper than the pilot");
        let mut current = self.origin.unwrap_or_else(|| LocalFrame::at(eye));
        let rebased = current.follow(eye).is_some();
        let mut delta = ChangeSet {
            previous: self.origin,
            current,
            rebased,
            removed: vec![],
            upserted: vec![],
            loads: 0,
            settled: true,
        };
        if self.focus != Some(focus) {
            let limit = (self.capacity - 6) / 4;
            self.plan = splits(focus, limit);
            if self.globe {
                let mut level = CellId::roots().to_vec();
                let mut base = Vec::new();
                for _ in 0..3 {
                    base.extend_from_slice(&level);
                    level = level.iter().flat_map(|p| p.children().unwrap()).collect();
                }
                base.extend(self.plan.iter().copied().filter(|id| id.level() >= 3));
                base.truncate(limit);
                self.plan = base;
            }
            self.focus = Some(focus);
            self.settled = false;
        }
        if !self.settled {
            self.epoch += 1;
            // Pin the *whole* desired working set before replacing old tiles.
            // Losing already-resident descendants while filling an unrelated
            // neighbour would interrupt contact with the ground.
            for id in self.plan.iter().flat_map(|p| p.children().unwrap()) {
                if let Some(entry) = self.resident.get_mut(&id) {
                    entry.used = self.epoch;
                }
            }
            let mut leaves = BTreeSet::from(CellId::roots());
            let mut available = leaves.clone();
            'refine: for &parent in &self.plan {
                let children = parent.children().unwrap();
                for child in children {
                    if self.resident.contains_key(&child) {
                        continue;
                    }
                    if delta.loads == budget {
                        delta.settled = false;
                        continue 'refine;
                    }
                    let tile = self.store.load(child)?;
                    if self.resident.len() == self.capacity {
                        let victim = *self
                            .resident
                            .iter()
                            .filter(|(id, e)| id.level() != 0 && e.used != self.epoch)
                            .min_by_key(|(_, e)| e.used)
                            .unwrap()
                            .0;
                        self.resident.remove(&victim);
                    }
                    self.resident.insert(
                        child,
                        Entry {
                            tile,
                            used: self.epoch,
                        },
                    );
                    delta.loads += 1;
                }
                // A pending split need only block its own dependents. Keep
                // other complete subtrees, subject to the 2:1 edge invariant.
                if !leaves.contains(&parent)
                    || Edge::ALL
                        .into_iter()
                        .any(|e| !available.contains(&parent.across(e).0))
                {
                    continue;
                }
                leaves.remove(&parent);
                available.extend(children);
                leaves.extend(children);
            }
            self.active.retain(|&id, _| {
                if leaves.contains(&id) {
                    true
                } else {
                    delta.removed.push(id);
                    false
                }
            });
            for &id in &leaves {
                let coarse_edges =
                    Edge::ALL.map(|e| id.across(e).0.parent().is_some_and(|p| leaves.contains(&p)));
                if self
                    .active
                    .get(&id)
                    .is_none_or(|old| old.coarse_edges != coarse_edges)
                {
                    let patch = Patch {
                        tile: Arc::clone(&self.resident[&id].tile),
                        coarse_edges,
                    };
                    self.active.insert(id, patch.clone());
                    delta.upserted.push(patch);
                }
            }
            self.settled = delta.settled;
        }
        self.origin = Some(current);
        Ok(delta)
    }
}

/// A snapshot pins the same triangles until its consumer retires the job.
/// It cannot consult a different stream generation partway through a cook.
#[derive(Clone)]
pub struct NearSurface {
    patches: BTreeMap<CellId, Patch>,
    geoid_m: f64,
}

impl NearSurface {
    pub fn sample_msl(&self, p: GeoPos) -> Option<f64> {
        let surface = sample_surface(&self.patches, p)?.geodetic()?;
        Some(surface.height() - self.geoid_m)
    }
}

fn sample_surface(patches: &BTreeMap<CellId, Patch>, p: GeoPos) -> Option<Ecef> {
    let (id, uv) = CellId::locate(p, DETAIL_LEVEL)?;
    Some(detail_triangle(patches.get(&id)?, uv))
}

/// Bounds for the final anchor in the survey frame, including every
/// possible detail edge stitch. Used only by the offline package writer.
pub fn anchor_range_mm(tile: Arc<Tile>, p: GeoPos, frame: LocalFrame) -> Option<[i32; 2]> {
    let (id, uv) = CellId::locate(p, DETAIL_LEVEL)?;
    if tile.id != id || p.height() != 0. {
        return None;
    }
    let mut range = [i32::MAX, i32::MIN];
    for mask in 0..16 {
        let patch = Patch {
            tile: tile.clone(),
            coarse_edges: std::array::from_fn(|i| mask & (1 << i) != 0),
        };
        let grade = detail_triangle(&patch, uv).geodetic()?;
        let anchor = GeoPos::new(p.lat(), p.lon(), grade.height())?;
        let mm = frame.local(anchor.ecef())[1] * 1000.;
        // Round outwards and allow for the JSON coordinate round trip.
        range[0] = range[0].min((mm.floor() as i32).checked_sub(1)?);
        range[1] = range[1].max((mm.ceil() as i32).checked_add(1)?);
    }
    Some(range)
}

fn detail_triangle(patch: &Patch, uv: [f64; 2]) -> Ecef {
    let [(x, s), (y, t)] = uv.map(|v| {
        let r = v * INTERVALS as f64;
        let i = (r as usize).min(INTERVALS - 1);
        (i, r - i as f64)
    });
    let (i, j, s, t) = if s + t <= 1.0 {
        (x, y, s, t)
    } else {
        (x + 1, y + 1, 1. - s, 1. - t)
    };
    let a = patch.point(i, j);
    let b = patch.point(x + (i == x) as usize, j);
    let c = patch.point(i, y + (j == y) as usize);
    Ecef([0, 1, 2].map(|k| {
        a.0[k] + s * (b.0[k] - a.0[k]) + t * (c.0[k] - a.0[k])
    }))
}
