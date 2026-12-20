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
pub(super) struct Clipmaps {
    pub source: super::native::History,
    pub origins: [[i32; 3]; CASCADES],
    slots: Vec<Slot>,
    buckets: [Vec<Ticket>; 16],
    restart: bool,
    pub frames: u64,
    pub resets: u64,
    pub pending: usize,
    pub motion_refresh: bool,
    pub refreshed: usize,
    pub max_age: u64,
    pub levels: [u32; CASCADES],
}
impl Default for Clipmaps {
    fn default() -> Self {
        Self {
            source: Default::default(),
            origins: [[0; 3]; CASCADES],
            slots: vec![Slot::default(); TOTAL_PROBES],
            buckets: std::array::from_fn(|_| Vec::new()),
            restart: true,
            frames: 0,
            resets: 0,
            pending: 0,
            motion_refresh: false,
            refreshed: 0,
            max_age: 0,
            levels: [0; CASCADES],
        }
    }
}

impl Clipmaps {
    pub(super) fn for_launch(args: &[String]) -> Self {
        let pair = super::MOTION_REFRESH_SWITCHES;
        let motion_refresh = args.iter().rev().find(|arg| pair.contains(&arg.as_str()))
            .is_some_and(|arg| arg == pair[0]);
        Self { motion_refresh, ..Self::default() }
    }

    pub(super) fn invalidate(&mut self) {
        if !self.restart {
            self.resets += 1;
            self.restart = true;
        }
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
        self.max_age = 0;
        self.pending = 0;
        self.refreshed = 0;
        // When a moving surface invalidates a probe, the GPU must still
        // reject it. Retrace the C0 cells surrounding the eye in this frame
        // instead of waiting for a full sweep through the far cascades.
        // Reserve 64 of 1024 tickets only at the regular full budget.
        let refresh = self.motion_refresh && self.source.current_revalidation
            && !self.restart && budget >= super::MAX_ACTIVE_PROBES;
        for queue in &mut self.buckets {
            queue.clear();
        }
        for (level, dims) in CASCADE_DIMS.iter().copied().enumerate() {
            self.origins[level] = origin(eye, level);
            for z in 0..dims[2] {
                for y in 0..dims[1] {
                    for x in 0..dims[0] {
                        let coord = [x, y, z];
                        let world =
                            std::array::from_fn(|a| self.origins[level][a] + coord[a] as i32);
                        let t = std::array::from_fn(|a| toroidal_wrap(world[a], dims[a]));
                        let slot = probe_flat_index(level, t);
                        let entry = &mut self.slots[slot];
                        if self.restart || entry.world != world {
                            reset.push(slot as u32);
                            *entry = Slot { world, traced: 0 };
                        }
                        if entry.traced == 0 {
                            self.pending += 1;
                        } else {
                            self.max_age = self.max_age.max(self.frames - entry.traced);
                        }
                        // A cell is the interval [floor(eye), floor(eye)+1].
                        // Include the two bounding planes and one beyond each.
                        if refresh && level == 0 && (0..3).all(|a| {
                            let middle = dims[a] / 2;
                            (middle - 1..=middle + 2).contains(&coord[a])
                        }) {
                            self.pending -= usize::from(entry.traced == 0);
                            entry.traced = self.frames;
                            self.levels[0] += 1;
                            self.refreshed += 1;
                            updates.push([0, t[0], t[1], t[2]]);
                            continue;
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
                self.pending -= usize::from(slot.traced == 0);
                slot.traced = self.frames;
                self.levels[t.entry[0] as usize] += 1;
                updates.push(t.entry);
            }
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
    fn lumen_radiance_cache_motion_refresh_keeps_sweep_and_current_owners() {
        use super::super::{MAX_ACTIVE_PROBES, MOTION_REFRESH_SWITCHES};
        use std::collections::BTreeSet;
        let [on, off] = MOTION_REFRESH_SWITCHES;
        assert!(!Clipmaps::for_launch(&[]).motion_refresh);
        assert!(!Clipmaps::for_launch(&[on.into(), off.into()]).motion_refresh);
        let mut grid = Clipmaps::for_launch(&[off.into(), on.into()]);
        let (mut reset, mut work) = (vec![], vec![]);
        let eye = Vec3::new(-0.005, 0., 104.8);
        let mut seen = BTreeSet::new();
        for frame in 0..17 {
            grid.source.current_revalidation = true;
            grid.step(eye, MAX_ACTIVE_PROBES, &mut reset, &mut work);
            assert_eq!(reset.len(), if frame == 0 { TOTAL_PROBES } else { 0 });
            assert_eq!(grid.refreshed, if frame == 0 { 0 } else { 64 });
            assert_eq!(work.len(), MAX_ACTIVE_PROBES);
            assert_eq!(work.iter().collect::<BTreeSet<_>>().len(), MAX_ACTIVE_PROBES);
            seen.extend(work.iter().copied());
            assert_eq!(grid.pending, TOTAL_PROBES - seen.len());
        }
        assert_eq!(grid.pending, 0);
        for shifted in [eye + Vec3::X, eye - 8. * Vec3::Z] {
            grid.step(shifted, MAX_ACTIVE_PROBES, &mut reset, &mut work);
            assert!(!reset.is_empty());
            assert_eq!(grid.refreshed, 64);
            let mut expected = BTreeSet::new();
            let cell = origin(shifted, 0);
            for z in -1..=2 {
                for y in -1..=2 {
                    for x in -1..=2 {
                        let dims = CASCADE_DIMS[0];
                        let world: [i32; 3] = std::array::from_fn(|a|
                            cell[a] + (dims[a] / 2) as i32 + [x,y,z][a]);
                        let t = std::array::from_fn(|a| toroidal_wrap(world[a], dims[a]));
                        let slot = grid.slots[probe_flat_index(0, t)];
                        assert_eq!(slot.world, world);
                        assert_eq!(slot.traced, grid.frames);
                        expected.insert([0, t[0], t[1], t[2]]);
                    }
                }
            }
            assert_eq!(expected.len(), 64);
            assert!(expected.iter().all(|ticket| work.contains(ticket)));
            assert_eq!(work.iter().collect::<BTreeSet<_>>().len(), MAX_ACTIVE_PROBES);
        }
        grid.step(eye, 8, &mut reset, &mut work);
        assert_eq!((work.len(), grid.refreshed), (8, 0));
        grid.source.current_revalidation = false;
        grid.step(eye, MAX_ACTIVE_PROBES, &mut reset, &mut work);
        assert_eq!(grid.refreshed, 0);
        grid.invalidate();
        grid.source.current_revalidation = true;
        grid.step(eye, MAX_ACTIVE_PROBES, &mut reset, &mut work);
        assert_eq!((reset.len(), grid.refreshed), (TOTAL_PROBES, 0));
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
