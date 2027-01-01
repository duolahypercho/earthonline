// Copyright Epic Games, Inc. All Rights Reserved.
// Modified Code under the Unreal Engine EULA (LICENSE.txt).
// Unreal Engine 5.9.0, 3eff67728f3af055923319b71972e86b39cc77bd.
// LumenRadianceCache.cpp:1240–1376, LumenRadianceCacheUpdate.usf:106–240,
// 268–289,338–461,462–611. Each Earth ring slot is its own indirection entry.
// Use all cells in the three resident grids with one trace tile per probe.
// The work budget bounds traces. A newly exposed cell is always invalidated
// before it can be borrowed for the new world coordinate.
use super::{CASCADE_DIMS, CASCADES, TOTAL_PROBES, probe_flat_index, toroidal_wrap};
use glam::Vec3;

pub(super) fn spacing(level: usize) -> f32 {
    // ScreenProbeGather default 2500 cm extent, mapped to Earth's horizontal
    // grid resolution. Level geometry doubles the cell size at each level.
    50. / CASCADE_DIMS[0][0] as f32 * (1u32 << level) as f32
}
fn origin(eye: Vec3, level: usize) -> [i32; 3] {
    // FClipmapGeometry floors the camera, then subtracts half a cell from
    // the corner. Probe centers add it back. Earth stores the first center.
    let cell = spacing(level) as f64;
    std::array::from_fn(|axis| {
        (eye[axis] as f64 / cell).floor() as i32 - (CASCADE_DIMS[level][axis] / 2) as i32
    })
}

fn priority(used: u64, traced: u64, level: usize) -> usize {
    if traced == 0 {
        return 0;
    }
    let importance = used.saturating_sub(traced) as f32 / (level + 1) as f32;
    (15. - importance.log2().clamp(0., 14.)) as usize
}
/// Probes one static change may move to the front (`refresh_first`): a quarter of a frame's.
pub(super) const LOCAL_FIRST: usize = 256;

#[derive(Debug, Default, Clone, Copy)]
struct Slot {
    world: [i32; 3],
    traced: u64,
}
#[derive(Clone, Copy)]
struct Ticket {
    entry: [u32; 4],
    slot: usize,
    distance: u32,
}
#[derive(Default, Clone, Copy)]
struct Sweep {
    pending: usize,
    scrolled: usize,
    oldest: u64,
}
pub(super) struct Clipmaps {
    sweep: [Sweep; CASCADES],
    pub source: super::native::History,
    pub origins: [[i32; 3]; CASCADES],
    slots: Vec<Slot>,
    buckets: [Vec<Ticket>; 16],
    restart: bool,
    pub frames: u64,
    pub resets: u64,
    /// Cells the last step gave a new place because the grid moved (a restart's cells are not
    /// counted: they are counted as the restart).
    pub scrolled: usize,
    /// (`--local-light-updates`) room left in the update list for revoked probes.
    pub holes: super::holes::Window,
    /// The last step's room and the frame's number for its count.
    pub room: (u32, usize),
    pub pending: usize,
    pub max_age: u64,
    pub levels: [u32; CASCADES],
}
impl Default for Clipmaps {
    fn default() -> Self {
        Self {
            sweep: Default::default(),
            source: Default::default(),
            origins: [[0; 3]; CASCADES],
            slots: vec![Slot::default(); TOTAL_PROBES],
            buckets: std::array::from_fn(|_| Vec::new()),
            restart: true,
            frames: 0,
            resets: 0,
            scrolled: 0,
            holes: Default::default(),
            room: (0, 0),
            pending: 0,
            max_age: 0,
            levels: [0; CASCADES],
        }
    }
}

impl Clipmaps {
    /// The update kernel can replace the reserved tail on the GPU. Only
    /// attribute the guaranteed prefix to individual grids.
    pub(super) fn schedule_report(&self) -> serde_json::Value {
        if self.restart {
            return serde_json::json!({"valid":false});
        }
        let rays = super::MAX_RAYS_PER_PROBE;
        let grids: [_; CASCADES] = std::array::from_fn(|level| {
            let total = super::CASCADE_COUNTS[level];
            let sweep = self.sweep[level];
            let covered = total - sweep.pending;
            let scheduled = self.levels[level] * rays;
            serde_json::json!({
                "cells":total, "scheduled_since_placement":covered,
                "coverage":covered as f64 / total as f64,
                "pending_cells":sweep.pending, "scrolled_cells":sweep.scrolled,
                "oldest_before_update_frames":sweep.oldest,
                "scheduled_rays":scheduled, "rays_per_cell":scheduled as f64 / total as f64
            })
        });
        serde_json::json!({
            "valid":true, "grids":grids,
            "unassigned_rays":self.room.1 * rays as usize,
            "scope":"CPU schedule only. Promotions clear scheduling dates. GPU hole repair owns the unassigned tail. Visibility and motion rejection can reduce usable coverage."
        })
    }

    pub(super) fn invalidate(&mut self) -> bool {
        let fresh = !self.restart;
        if fresh {
            self.resets += 1;
            self.restart = true;
            self.holes.close();
        }
        fresh
    }
    /// (`--local-light-updates`) Moves the probes within a cell of a changed box to the front of
    /// the next step, without dropping what they hold: at most `LOCAL_FIRST`, nearest box first,
    /// and none traced in the last four frames. Returns (probes holding a result, of them moved).
    pub(super) fn refresh_first(&mut self, eye: Vec3, boxes: &mut [(Vec3, Vec3)]) -> (usize, usize) {
        let kept = if self.restart { 0 } else { self.slots.iter().filter(|s| s.traced != 0).count() };
        let near = |&(lo, hi): &(Vec3, Vec3)| (lo - eye).max(eye - hi).max(Vec3::ZERO).length_squared();
        boxes.sort_by(|a, b| near(a).total_cmp(&near(b)));
        let mut first = 0;
        // (finest first: the near light is what is seen)
        for (level, dims) in CASCADE_DIMS.iter().copied().enumerate() {
            let cell = spacing(level);
            for &(lo, hi) in boxes.iter() {
                if self.restart || first >= LOCAL_FIRST || !(lo.is_finite() && hi.is_finite()) {
                    break;
                }
                let range: [std::ops::RangeInclusive<i32>; 3] = std::array::from_fn(|a| {
                    let held = self.origins[level][a];
                    let from = ((lo[a] / cell).floor() as i32 - 1).max(held);
                    let to = ((hi[a] / cell).ceil() as i32 + 1).min(held + dims[a] as i32 - 1);
                    from..=to
                });
                for z in range[2].clone() {
                    for y in range[1].clone() {
                        for x in range[0].clone() {
                            let world = [x, y, z];
                            let t = std::array::from_fn(|a| toroidal_wrap(world[a], dims[a]));
                            let slot = &mut self.slots[probe_flat_index(level, t)];
                            if first < LOCAL_FIRST && slot.world == world && slot.traced != 0 && self.frames >= slot.traced + 4 {
                                slot.traced = 0;
                                first += 1;
                            }
                        }
                    }
                }
            }
        }
        (kept, first)
    }
    pub(super) fn step(
        &mut self,
        eye: Vec3,
        budget: usize,
        reset: &mut Vec<u32>,
        updates: &mut Vec<[u32; 4]>,
    ) -> (usize, usize) {
        self.frames += 1;
        reset.clear();
        updates.clear();
        self.levels = [0; CASCADES];
        self.sweep.fill(Sweep::default());
        for queue in &mut self.buckets {
            queue.clear();
        }
        for (level, dims) in CASCADE_DIMS.iter().copied().enumerate() {
            let sweep = &mut self.sweep[level];
            self.origins[level] = origin(eye, level);
            // Wrap once per axis. At most one seam lies inside each grid.
            let start: [u32; 3] =
                std::array::from_fn(|a| toroidal_wrap(self.origins[level][a], dims[a]));
            for z in 0..dims[2] {
                for y in 0..dims[1] {
                    for x in 0..dims[0] {
                        let coord = [x, y, z];
                        let world =
                            std::array::from_fn(|a| self.origins[level][a] + coord[a] as i32);
                        let t = std::array::from_fn(|a| {
                            let u = start[a] + coord[a];
                            if u < dims[a] { u } else { u - dims[a] }
                        });
                        let slot = probe_flat_index(level, t);
                        let entry = &mut self.slots[slot];
                        if self.restart || entry.world != world {
                            sweep.scrolled += usize::from(!self.restart);
                            reset.push(slot as u32);
                            *entry = Slot { world, traced: 0 };
                        }
                        if entry.traced == 0 {
                            sweep.pending += 1;
                        } else {
                            sweep.oldest = sweep.oldest.max(self.frames - entry.traced);
                        }
                        let distance = (0..3)
                            .map(|a| (coord[a].abs_diff(dims[a] / 2)).pow(2))
                            .sum::<u32>()
                            << (2 * level);
                        self.buckets[priority(self.frames, entry.traced, level)].push(Ticket {
                            entry: [level as u32, t[0], t[1], t[2]],
                            slot,
                            distance,
                        });
                    }
                }
            }
        }
        // (a restart refills everything: no room is left beside it)
        let (number, spare) = self.holes.next(budget);
        let spare = if self.restart { 0 } else { spare };
        self.room = (number, spare);
        let budget = budget - spare;
        self.restart = false;
        for bucket in &mut self.buckets {
            if updates.len() >= budget {
                break;
            }
            let n = bucket.len().min(budget - updates.len());
            if n < bucket.len() {
                // Select one deterministic prefix in the cutoff bucket. A
                // trace shared by several receivers is still submitted once.
                bucket.select_nth_unstable_by_key(n, |v| {
                    (self.slots[v.slot].traced, v.distance, v.slot)
                });
            }
            for t in &bucket[..n] {
                let slot = &mut self.slots[t.slot];
                let level = t.entry[0] as usize;
                self.sweep[level].pending -= usize::from(slot.traced == 0);
                slot.traced = self.frames;
                self.levels[level] += 1;
                updates.push(t.entry);
            }
        }
        self.scrolled = self.sweep.iter().map(|g| g.scrolled).sum();
        self.pending = self.sweep.iter().map(|g| g.pending).sum();
        self.max_age = self.sweep.iter().map(|g| g.oldest).max().unwrap_or(0);
        // The room for revoked probes (`radiance_holes.rs`): the next in turn, not counted as
        // traced, so those the kernel writes over lose nothing.
        let want = updates.len() + spare;
        let (slots, frames) = (&self.slots, self.frames);
        for bucket in &mut self.buckets {
            if updates.len() >= want {
                break;
            }
            bucket.retain(|t| slots[t.slot].traced != frames);
            let n = bucket.len().min(want - updates.len());
            if n < bucket.len() {
                bucket.select_nth_unstable_by_key(n, |v| (slots[v.slot].traced, v.distance, v.slot));
            }
            updates.extend(bucket[..n].iter().map(|t| t.entry));
        }
        (reset.len(), updates.len())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn lumen_radiance_cache_grid_does_not_round_negative_positions_or_reuse_scrolled_history() {
        let origin0 = origin(Vec3::ZERO, 0);
        assert_eq!(origin0, [-12, -5, -12]);
        assert_eq!(origin(Vec3::new(-0.0001, 0., 0.), 0), [-13, -5, -12]);
        assert_eq!(spacing(2), 4. * spacing(0));
        let mut cache = Clipmaps::default();
        let (mut reset, mut work) = (vec![], vec![]);
        assert_eq!(
            cache.step(Vec3::ZERO, TOTAL_PROBES, &mut reset, &mut work),
            (TOTAL_PROBES, TOTAL_PROBES)
        );
        let shared = probe_flat_index(0, [0, 0, 0]);
        let retired = probe_flat_index(0, [11, 0, 0]);
        assert_eq!(cache.slots[retired].world, [11, 0, 0]);
        cache.step(-Vec3::X * 0.001, 0, &mut reset, &mut work);
        assert_eq!(
            reset.len(),
            CASCADE_DIMS
                .iter()
                .map(|d| (d[1] * d[2]) as usize)
                .sum::<usize>()
        );
        assert!(reset.contains(&(retired as u32)));
        assert_eq!(cache.slots[retired].world, [-13, 0, 0]);
        assert_eq!(cache.slots[retired].traced, 0);
        assert_eq!(cache.slots[shared].traced, 1);
        assert!(!reset.contains(&(shared as u32)));
        let before = cache.pending;
        cache.step(-Vec3::X * 0.001, 20, &mut reset, &mut work);
        assert!(reset.is_empty());
        assert_eq!(cache.pending, before - 20);
        cache.invalidate();
        cache.invalidate();
        cache.step(-Vec3::X * 0.001, 0, &mut reset, &mut work);
        assert_eq!(cache.resets, 1);
        assert_eq!(reset.len(), TOTAL_PROBES);
        assert_eq!(cache.pending, TOTAL_PROBES);
        assert_eq!(cache.slots[shared].traced, 0);
        cache.step(Vec3::splat(-900.), 55, &mut reset, &mut work);
        assert_eq!(reset.len(), TOTAL_PROBES);
        assert_eq!(work.len(), 55);
    }
    #[test]
    fn lumen_radiance_cache_local_updates_keep_history_and_trace_near_changes_first() {
        let mut cache = Clipmaps::default();
        let (mut reset, mut work) = (vec![], vec![]);
        cache.step(Vec3::ZERO, TOTAL_PROBES, &mut reset, &mut work);
        assert_eq!(cache.scrolled, 0, "a start is no scroll");
        for _ in 0..4 {
            cache.step(Vec3::ZERO, 0, &mut reset, &mut work);
        }
        let mut boxes = [(Vec3::splat(0.5), Vec3::splat(1.5))];
        let (kept, first) = cache.refresh_first(Vec3::ZERO, &mut boxes);
        assert_eq!(kept, TOTAL_PROBES);
        assert!(first > 0 && first <= LOCAL_FIRST && cache.slots.iter().filter(|s| s.traced == 0).count() == first);
        cache.step(Vec3::ZERO, first, &mut reset, &mut work);
        assert!(reset.is_empty(), "nothing is dropped");
        assert_eq!((work.len(), cache.pending), (first, 0), "the moved ones are what the step traces");
        // the same change again at once moves nothing just traced
        assert_eq!(cache.refresh_first(Vec3::ZERO, &mut boxes).1, 0);
        // a box round the whole world moves no more than the limit
        for _ in 0..4 {
            cache.step(Vec3::ZERO, 0, &mut reset, &mut work);
        }
        assert_eq!(cache.refresh_first(Vec3::ZERO, &mut [(Vec3::splat(-500.), Vec3::splat(500.))]).1, LOCAL_FIRST);
        // one cell of walking gives one slab a level a new place, and no more
        cache.step(Vec3::X * spacing(0), 0, &mut reset, &mut work);
        assert_eq!(cache.scrolled, (CASCADE_DIMS[0][1] * CASCADE_DIMS[0][2]) as usize);
        cache.invalidate();
        cache.step(Vec3::X * spacing(0), 0, &mut reset, &mut work);
        assert_eq!((cache.scrolled, reset.len()), (0, TOTAL_PROBES));
    }
    #[test]
    fn lumen_radiance_cache_room_for_revoked_probes_marks_only_the_rest_traced() {
        let mut cache = Clipmaps::default();
        let (mut reset, mut work) = (vec![], vec![]);
        cache.step(Vec3::ZERO, TOTAL_PROBES, &mut reset, &mut work);
        cache.holes.changed();
        cache.step(Vec3::ZERO, 1024, &mut reset, &mut work);
        assert_eq!((work.len(), cache.room.1), (1024, 256), "the list keeps its length");
        assert_eq!(cache.slots.iter().filter(|s| s.traced == cache.frames).count(), 1024 - 256);
        let mut all = work.clone();
        all.sort_unstable();
        all.dedup();
        assert_eq!(all.len(), 1024, "no probe twice");
    }
    #[test]
    fn lumen_radiance_cache_cascade_coverage_follows_motion_and_recovery() {
        use super::super::{CASCADE_COUNTS, CASCADE_OFFSETS, MAX_ACTIVE_PROBES, MAX_RAYS_PER_PROBE};
        let mut grid = Clipmaps::default();
        let (mut reset, mut work) = (vec![], vec![]);
        assert_eq!(grid.schedule_report()["valid"], false);
        grid.step(Vec3::ZERO, TOTAL_PROBES, &mut reset, &mut work);
        // Walk all three grids in both directions, then teleport far enough to
        // invalidate every slot. Stop there until every level has recovered.
        let poses = (1..=12).chain((-12..=0).rev()).chain(
            std::iter::repeat_n(128, TOTAL_PROBES.div_ceil(MAX_ACTIVE_PROBES))
        );
        for step in poses {
            let eye = Vec3::new(1.0, -0.5, -1.0) * (step as f32 * spacing(0));
            let before = grid.slots.clone();
            if step == -5 {
                grid.holes.changed();
            }
            grid.step(eye, MAX_ACTIVE_PROBES, &mut reset, &mut work);
            // Return two empty hole counts, as the GPU does after repair.
            if grid.room.1 > 0 {
                grid.holes.counted(grid.room.0, 0, grid.room.1 as u32);
            }
            let report = grid.schedule_report();
            let mut distinct = work.clone();
            distinct.sort_unstable();
            distinct.dedup();
            assert_eq!(distinct.len(), MAX_ACTIVE_PROBES);
            let mut remaining = 0;
            let mut scheduled = 0;
            let mut moved = 0;
            for level in 0..CASCADES {
                let mut traced = 0usize;
                let mut scrolled = 0usize;
                let mut age = 0;
                let start = CASCADE_OFFSETS[level] as usize;
                let end = start + CASCADE_COUNTS[level];
                for index in start..end {
                    let slot = grid.slots[index];
                    let t = std::array::from_fn(|a| {
                        toroidal_wrap(slot.world[a], CASCADE_DIMS[level][a])
                    });
                    assert_eq!(index, probe_flat_index(level, t));
                    if before[index].world != slot.world {
                        scrolled += 1;
                        assert!(slot.traced == 0 || slot.traced == grid.frames);
                    } else if before[index].traced != 0 {
                        age = age.max(grid.frames - before[index].traced);
                        assert!(slot.traced >= before[index].traced);
                    }
                    traced += usize::from(slot.traced != 0);
                }
                let updates = work[..work.len() - grid.room.1].iter()
                    .filter(|t| t[0] as usize == level).count();
                let cells = end - start;
                let stats = &report["grids"][level];
                assert_eq!(stats["coverage"], traced as f64 / cells as f64);
                assert_eq!(stats["pending_cells"], cells - traced);
                assert_eq!(stats["scrolled_cells"], scrolled);
                assert_eq!(stats["oldest_before_update_frames"], age);
                assert_eq!(stats["scheduled_rays"], updates * MAX_RAYS_PER_PROBE as usize);
                scheduled += stats["scheduled_rays"].as_u64().unwrap();
                remaining += cells - traced;
                moved += scrolled;
            }
            assert_eq!(remaining, grid.pending);
            assert_eq!(moved, reset.len());
            assert_eq!(
                scheduled + report["unassigned_rays"].as_u64().unwrap(),
                MAX_ACTIVE_PROBES as u64 * MAX_RAYS_PER_PROBE as u64
            );
        }
        assert_eq!(grid.pending, 0);
        grid.invalidate();
        assert_eq!(grid.schedule_report()["valid"], false);
    }

    #[test]
    fn lumen_radiance_cache_priority_selects_untraced_then_older_and_finer() {
        assert_eq!(priority(8, 0, 2), 0);
        assert!(priority(65, 1, 0) < priority(65, 64, 0));
        assert!(priority(65, 1, 0) < priority(65, 1, 2));
        let mut cache = Clipmaps::default();
        let (mut reset, mut work) = (vec![], vec![]);
        for _ in 0..TOTAL_PROBES.div_ceil(1024) {
            cache.step(Vec3::ZERO, 1024, &mut reset, &mut work);
        }
        assert_eq!(cache.pending, 0);
        for s in &cache.slots {
            assert_ne!(s.traced, 0)
        }
    }
}
