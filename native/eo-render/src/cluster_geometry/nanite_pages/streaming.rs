// Copyright Epic Games, Inc. All Rights Reserved.
// Use of this file is governed by the Unreal Engine End User License Agreement
// in LICENSE.txt (https://www.unrealengine.com/eula), unless a custom license
// from Epic governs your use. Modified Code under that agreement.
//
// Adapted from https://github.com/UnrealEngine/UnrealEngine at
// 3eff67728f3af055923319b71972e86b39cc77bd (5.9.0-release).
// Engine/Source/Runtime/Engine/Public/Rendering/NaniteResources.h:263-289
// (FPageRangeKey), Engine/Shaders/Shared/NaniteDefinitions.h:94-106,127-129.
// Engine/Source/Runtime/Engine/Private/Rendering/NaniteStreamingManager.cpp
//   1016-1094 RegisterStreamingPage, UnregisterStreamingPage
//   3389-3544 AddRequest, AddPendingGPURequests (direct ranges)
//   3587-3693 AddParentRequests and its recursive helpers
//   3726-3850 SelectHighestPriorityPagesAndUpdateLRU
//   3910-4034 AsyncUpdate (LRU candidate selection and registration).
//
// One static batch. The shader has already reduced duplicate GPU requests
// to a maximum per page. Earth keeps pinned roots outside the page table,
// accepts only completed static reads and handles kit generation checks
// and readback serials before installing pages.

use super::super::{MISSING, Residency, Upload};
use std::cmp::Reverse;
use std::collections::BinaryHeap;

const MAX_PAGE_INDEX: u32 = (1 << 25) - 2;
const MAX_PRIORITY: u32 = 0xffff_ffe0;

/// Direct range of one streaming page. Index 0x1ffffff is reserved.
pub(crate) fn range_key(page: u32) -> Option<u32> {
    (page <= MAX_PAGE_INDEX).then(|| (1 << 30) | (page << 5) | 1)
}

/// Immediate page dependencies, shared by all clusters that occupy a page.
/// Kit pages after the static prefix keep their independent fallback.
#[derive(Debug)]
pub(crate) struct Streaming {
    parents: Vec<Vec<u32>>,
}

impl Streaming {
    /// Page assignment orders coarse mips first. A child sharing a page
    /// with its parent does not require a second residency reference.
    pub(crate) fn new(
        static_pages: usize,
        dependencies: impl IntoIterator<Item = (u32, u32)>,
    ) -> Option<Self> {
        if static_pages > MAX_PAGE_INDEX as usize + 1 {
            return None;
        }
        let mut parents = vec![Vec::new(); static_pages];
        for (child, parent) in dependencies {
            if parent > child || child as usize >= static_pages {
                return None;
            }
            if parent != child {
                parents[child as usize].push(parent);
            }
        }
        // Check once that adding one per edge can never overflow a GPU
        // priority. Reject a reversed edge above, so page order is topological.
        let mut depth = vec![0u32; static_pages];
        for (page, deps) in parents.iter_mut().enumerate() {
            deps.sort_unstable();
            deps.dedup();
            for &parent in deps.iter() {
                depth[page] = depth[page].max(depth[parent as usize] + 1);
            }
            MAX_PRIORITY.checked_add(depth[page])?;
        }
        Some(Self { parents })
    }

    /// The camera can open a layout cooked with a larger residency budget.
    /// Count distinct prerequisites, including both sides of a split. A
    /// depth bound alone misses diamonds and unrelated ancestors.
    pub(crate) fn fits_slots(&self, slots: usize) -> bool {
        if slots >= self.parents.len() {
            return true;
        }
        let mut seen = vec![MISSING; self.parents.len()];
        let mut stack = Vec::new();
        for root in 0..self.parents.len() as u32 {
            let mut used = 0;
            stack.push(root);
            while let Some(page) = stack.pop() {
                if seen[page as usize] == root {
                    continue;
                }
                seen[page as usize] = root;
                used += 1;
                if used > slots {
                    return false;
                }
                stack.extend_from_slice(self.dependencies(page));
            }
        }
        true
    }

    fn dependencies(&self, page: u32) -> &[u32] {
        self.parents.get(page as usize).map_or(&[], Vec::as_slice)
    }

    /// Only caller-approved IDs can request a page. The priority slice can
    /// still contain values from a previous generation of a kit bank.
    pub(crate) fn update(
        &self,
        table: &mut Residency,
        requests: &[u32],
        priority: &[u32],
        max_uploads: usize,
    ) -> Vec<Upload> {
        self.schedule(table, requests, priority, max_uploads, false, |_| true)
    }

    pub(crate) fn update_available(
        &self,
        table: &mut Residency,
        requests: &[u32],
        priority: &[u32],
        max_uploads: usize,
        available: impl FnMut(u32) -> bool,
    ) -> Vec<Upload> {
        self.schedule(table, requests, priority, max_uploads, true, available)
    }

    fn schedule(
        &self,
        table: &mut Residency,
        requests: &[u32],
        priority: &[u32],
        max_uploads: usize,
        deferred_reads: bool,
        mut available: impl FnMut(u32) -> bool,
    ) -> Vec<Upload> {
        if requests.is_empty() || table.owners.is_empty() || table.slots.len() < self.parents.len()
        {
            return Vec::new();
        }
        table.frame += 1;
        let mut demand = vec![0u32; table.slots.len()];
        for &id in requests {
            let page = id as usize;
            if let Some(&p) = priority.get(page)
                && (1..=MAX_PRIORITY).contains(&p)
                && let Some(word) = demand.get_mut(page)
            {
                *word = (*word).max(p);
            }
        }
        // Equivalent to both recursive upstream walks. The maximum demand
        // has reached a child by the time we propagate it to its parents.
        for child in (0..self.parents.len()).rev() {
            let p = demand[child];
            if p != 0 {
                for &parent in &self.parents[child] {
                    let word = &mut demand[parent as usize];
                    *word = (*word).max(p + 1);
                }
            }
        }
        let mut missing = BinaryHeap::new();
        for (page, &p) in demand.iter().enumerate() {
            if p == 0 {
                continue;
            }
            let slot = table.slots[page];
            if slot == MISSING {
                missing.push((p, Reverse(page as u32)));
            } else {
                table.touched[slot as usize] = table.frame;
            }
        }
        if missing.is_empty() || max_uploads == 0 {
            return Vec::new();
        }

        // Rebuild counts from the small physical pool. A registered child
        // protects a parent even if neither was visible in this view.
        let mut refs = vec![0usize; self.parents.len()];
        for &owner in &table.owners {
            for &parent in self.dependencies(owner) {
                refs[parent as usize] += 1;
            }
        }
        // Deferred reads can arrive after lower-priority pages filled the
        // pool. Keep hits on ties, but allow a strictly better ready page to
        // replace an independent leaf. The synchronous path protects all hits.
        let ceiling = if deferred_reads {
            missing.peek().unwrap().0
        } else {
            1
        };
        let mut victims: Vec<_> = table
            .owners
            .iter()
            .enumerate()
            .filter_map(|(s, &owner)| {
                let rank = demand.get(owner as usize).copied().unwrap_or(0);
                (rank < ceiling).then_some((rank, table.touched[s], s))
            })
            .collect();
        victims.sort_unstable_by_key(|&v| Reverse(v));
        let mut uploads =
            Vec::with_capacity(max_uploads.min(missing.len()).min(table.owners.len()));
        while uploads.len() < max_uploads {
            let Some((rank, Reverse(page))) = missing.pop() else {
                break;
            };
            // Parents must already be installed or earlier in this upload
            // batch. Never skip the missing parent to install a descendant.
            if self
                .dependencies(page)
                .iter()
                .any(|&p| table.slots[p as usize] == MISSING)
            {
                continue;
            }
            while let Some(&(_, _, slot)) = victims.last()
                && refs
                    .get(table.owners[slot] as usize)
                    .is_some_and(|&n| n != 0)
            {
                victims.pop();
            }
            let Some(&(resident_rank, _, slot)) = victims.last() else {
                break;
            };
            if resident_rank >= rank {
                break;
            }
            // Leave this slot available for another candidate until the
            // read completes. Do not schedule reads that cannot win a slot.
            if !available(page) {
                continue;
            }
            victims.pop();
            let old = table.owners[slot];
            if old != MISSING {
                for &parent in self.dependencies(old) {
                    refs[parent as usize] -= 1;
                }
                table.slots[old as usize] = MISSING;
            }
            for &parent in self.dependencies(page) {
                refs[parent as usize] += 1;
            }
            table.owners[slot] = page;
            table.slots[page as usize] = slot as u32;
            table.touched[slot] = table.frame;
            uploads.push(Upload {
                page,
                slot: slot as u32,
            });
        }
        uploads
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pages(uploads: &[Upload]) -> Vec<u32> {
        uploads.iter().map(|u| u.page).collect()
    }

    #[test]
    fn direct_page_range_matches_the_upstream_key_limits() {
        assert_eq!(range_key(0), Some(0x4000_0001));
        assert_eq!(range_key(12345), Some(0x4006_0721));
        assert_eq!(range_key(MAX_PAGE_INDEX), Some(0x7fff_ffc1));
        assert_eq!(range_key(MAX_PAGE_INDEX + 1), None);
        assert_eq!(range_key(MISSING), None);
    }

    #[test]
    fn reject_invalid_dependency_order_and_priority_overflow() {
        assert!(Streaming::new(2, [(0, 1)]).is_none());
        assert!(Streaming::new(2, [(2, 2)]).is_none());
        assert!(Streaming::new(32, (1..32).map(|i| (i, i - 1))).is_some());
        assert!(Streaming::new(33, (1..33).map(|i| (i, i - 1))).is_none());
    }

    #[test]
    fn deduplicated_diamond_uploads_ancestors_before_children() {
        // Page 3 is jointly dependent on two pages. Page 4 competes at the
        // exact maximum GPU priority and must yield to the propagated values.
        let stream = Streaming::new(5, [(3, 1), (3, 2), (1, 0), (2, 0), (3, 3), (3, 1)]).unwrap();
        let mut table = Residency::new(5, 5);
        let weights = [1, 1, 1, MAX_PRIORITY, MAX_PRIORITY];
        let demand = [4, 0, 3, 3, 1];
        let first = stream.update(&mut table, &demand, &weights, 2);
        assert_eq!(pages(&first), [0, 1]);
        assert_eq!(table.slots()[3], MISSING);
        let next = stream.update(&mut table, &demand, &weights, 3);
        assert_eq!(pages(&next), [2, 3, 4]);
        assert!(stream.update(&mut table, &demand, &weights, 3).is_empty());
        assert!(table.slots().iter().all(|&slot| slot != MISSING));
    }

    #[test]
    fn resident_hit_and_unreferenced_ancestor_are_both_protected() {
        let stream = Streaming::new(5, [(1, 0)]).unwrap();
        let mut table = Residency::new(5, 3);
        let priority = [1, 9, 1, 10, 11];
        assert_eq!(
            pages(&stream.update(&mut table, &[1, 2], &priority, 3)),
            [0, 1, 2]
        );
        // A higher-priority miss cannot evict a hit or orphan the page it
        // depends on. With all three requested, even a large budget stalls.
        assert!(
            stream
                .update(&mut table, &[3, 2, 1], &priority, 3)
                .is_empty()
        );
        assert_eq!(
            pages(&stream.update(&mut table, &[3, 2], &priority, 1)),
            [3]
        );
        assert_eq!(table.slots()[1], MISSING);
        assert_ne!(table.slots()[0], MISSING);
        // Parent 0 is now eligible for reuse, while 2 and 3 remain hits.
        assert_eq!(
            pages(&stream.update(&mut table, &[2, 3, 4], &priority, 1)),
            [4]
        );
        assert_eq!(table.slots()[0], MISSING);
    }

    #[test]
    fn async_priority_never_orphans_a_child_or_its_replacement() {
        let stream = Streaming::new(4, [(1, 0), (2, 0)]).unwrap();
        let mut table = Residency::new(4, 2);
        let weights = [0, 1, 5, 10];
        let mut frame = |requests: &[u32]| {
            let uploads = stream.update_available(&mut table, requests, &weights, 2, |_| true);
            assert_ne!(table.slots()[0], MISSING);
            pages(&uploads)
        };
        assert_eq!(frame(&[1]), [0, 1]);
        // With both pages equally cold, the parent is first in LRU order.
        // Only the child may be evicted while that reference exists.
        assert_eq!(frame(&[3]), [3]);
        assert_eq!(frame(&[1]), [1]);
        // The independent page can evict the child but never its parent.
        // The new child must wait, since neither remaining slot is eligible.
        assert_eq!(frame(&[1, 2, 3]), [3]);
        assert!(frame(&[1, 2, 3]).is_empty());
        assert_eq!(frame(&[1, 2]), [2]);
        assert!(frame(&[1, 2]).is_empty());
        assert_eq!(table.slots()[1], MISSING);
        assert_ne!(table.slots()[2], MISSING);
    }

    #[test]
    fn filtered_kit_words_and_invalid_priorities_never_allocate() {
        let stream = Streaming::new(2, [(1, 0)]).unwrap();
        let mut table = Residency::new(5, 3);
        let weights = [0, 0, MAX_PRIORITY, MAX_PRIORITY + 1, 10];
        let uploads = stream.update(&mut table, &[0, 1, 3, 4, 4, 5, MISSING], &weights, 4);
        assert_eq!(pages(&uploads), [4]);
        assert_eq!(table.invalidate(4..5), 1);
        let uploads = stream.update(&mut table, &[2], &weights, 4);
        assert_eq!(pages(&uploads), [2]);
        assert_eq!(table.slots()[4], MISSING);
    }

    #[test]
    fn every_small_pool_preserves_parent_closure_and_slot_ownership() {
        let stream = Streaming::new(5, [(1, 0), (2, 0), (3, 1), (3, 2)]).unwrap();
        for capacity in 0..=6 {
            let mut table = Residency::new(6, capacity);
            for mask in 0u32..64 {
                let requested: Vec<_> = (0..6).filter(|&i| mask & (1 << i) != 0).collect();
                let previous = table.slots().to_vec();
                let budget = (mask as usize % 3) + 1;
                let uploads =
                    stream.update(&mut table, &requested, &[10, 8, 30, 25, 31, 7], budget);
                assert!(uploads.len() <= budget);
                for &page in &requested {
                    if previous[page as usize] != MISSING {
                        assert_eq!(previous[page as usize], table.slots()[page as usize]);
                    }
                }
                for (index, &page) in table.owners.iter().enumerate() {
                    if page != MISSING {
                        assert_eq!(table.slots()[page as usize], index as u32);
                    }
                }
                for (page, &slot) in table.slots().iter().enumerate() {
                    if slot != MISSING {
                        assert_eq!(table.owners[slot as usize], page as u32);
                        for &parent in stream.dependencies(page as u32) {
                            assert_ne!(table.slots()[parent as usize], MISSING);
                        }
                    }
                }
            }
        }
    }
}
