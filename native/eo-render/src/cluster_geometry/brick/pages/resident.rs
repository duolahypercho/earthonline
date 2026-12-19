//! Commit whole brick pages through the renderer's existing replacement policy.

use super::{Entry, Layout, Page, Selection};
use crate::cluster_geometry::{MISSING, PAGE_INDICES, Residency};

#[derive(Clone, Copy)]
struct Claim {
    page: u32,
    generation: u64,
}

/// One immutable layout and its physical GPU slot range. The residency table
/// plans writes. Claims identify only the writes the destination accepted.
pub struct Resident {
    layout: Layout,
    table: Residency,
    claims: Vec<Claim>,
    last_frame: Option<u64>,
}

impl Resident {
    pub fn new(layout: Layout, slot_budget: usize) -> Self {
        let slots = slot_budget.min(layout.page_count());
        Self {
            table: Residency::new(layout.page_count(), slots),
            layout,
            claims: vec![
                Claim {
                    page: MISSING,
                    generation: 0
                };
                slots
            ],
            last_frame: None,
        }
    }

    pub fn layout(&self) -> &Layout {
        &self.layout
    }

    pub fn slot_count(&self) -> usize {
        self.claims.len()
    }

    /// Views for checked CPU hit lookup in the same frame. An empty slot
    /// cannot supply any words, even if the old bytes remain on the device.
    pub fn pages(&self) -> Vec<Page<'_>> {
        self.claims
            .iter()
            .map(|c| {
                self.layout.page(c.page, c.generation).unwrap_or(Page {
                    page: MISSING,
                    generation: c.generation,
                    words: &[],
                })
            })
            .collect()
    }

    /// Revoke a logical page before reusing its GPU storage. Re-uploading the
    /// same page into the same slot will still require a new generation.
    pub fn invalidate(&mut self, logical: u32) -> bool {
        let i = logical as usize;
        let Some(&slot) = self.table.slots().get(i) else {
            return false;
        };
        if slot == MISSING {
            return false;
        }
        self.claims[slot as usize].page = MISSING;
        self.table.invalidate(i..i + 1);
        true
    }

    /// Attempt one complete selection per increasing frame serial. Return
    /// the number of u32 words committed by each write (zero on failure).
    /// A short write destroys the old contents of its slot. Other successful
    /// writes remain warm, but the caller keeps the entire ordinary draw on
    /// `None`. A zero upload budget can still render a fully resident cut.
    pub fn submit(
        &mut self,
        selected: &[Selection<'_>],
        frame_serial: u64,
        max_uploads: usize,
        mut write: impl FnMut(u32, &[u32]) -> usize,
    ) -> Option<Vec<Entry>> {
        self.submit_pages(selected, frame_serial, max_uploads, |slot, page| {
            write(slot, page.words)
        })
    }

    /// A GPU slot carries its own logical page and generation alongside its
    /// bytes. Publish that identity in the same upload, independently of the
    /// visible runs that will address it later.
    pub(crate) fn submit_pages(
        &mut self,
        selected: &[Selection<'_>],
        frame_serial: u64,
        max_uploads: usize,
        mut write: impl FnMut(u32, Page<'_>) -> usize,
    ) -> Option<Vec<Entry>> {
        if self.last_frame.is_some_and(|last| frame_serial <= last) {
            return None;
        }
        self.last_frame = Some(frame_serial);
        let requests = self.layout.requests(selected, self.slot_count())?;
        for upload in self.table.update(&requests, max_uploads) {
            let claim = &mut self.claims[upload.slot as usize];
            claim.page = MISSING;
            if let Some(generation) = claim.generation.checked_add(1)
                && let Some(page) = self.layout.page(upload.page, generation)
                && write(upload.slot, page) == PAGE_INDICES
            {
                *claim = Claim {
                    page: upload.page,
                    generation,
                };
            } else {
                // update has already evicted the old owner and tentatively
                // installed the new one. Undo this mapping so it can retry.
                self.invalidate(upload.page);
            }
        }
        if requests
            .iter()
            .any(|&id| self.table.slots()[id as usize] == MISSING)
        {
            return None;
        }
        let pages = self.pages();
        self.layout
            .snapshot(selected, frame_serial, self.table.slots(), &pages)
            .map(|frame| frame.entries)
    }
}

#[cfg(test)]
#[path = "resident/tests.rs"]
mod page_uploads;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cluster_geometry::{
        brick::{BRICK_WORDS, Hit, lookup, pages::Cluster},
        submission::{Key, Primitive},
    };

    fn producer() -> Primitive {
        Primitive {
            key: Key {
                source: "asset".into(),
                object: 43,
                part: 2,
            },
            revision: [7; 32],
            scene_id: 4,
            original_material: 9,
            resolved_material: 31,
            rigid: false,
        }
    }

    fn select(p: &Primitive, cluster_id: u32) -> Selection<'_> {
        Selection {
            cluster_id,
            primitive: p,
            deformation_key: 10 + u64::from(cluster_id),
        }
    }

    fn two_pages(p: &Primitive, slots: usize) -> Resident {
        let blocks = [[8; BRICK_WORDS]; 128];
        let clusters: Vec<_> = (0..7)
            .map(|cluster_id| Cluster {
                cluster_id,
                primitive: p,
                bricks: &blocks,
            })
            .collect();
        Resident::new(Layout::pack(&clusters).unwrap(), slots)
    }

    #[test]
    fn all_281_runs_become_visible_together_and_stay_warm() {
        let p = producer();
        let blocks: Vec<_> = (0..5167).map(|i| [i; BRICK_WORDS]).collect();
        let mut rest = &blocks[..];
        let clusters: Vec<_> = (0..281)
            .map(|cluster_id| {
                let (bricks, tail) = rest.split_at(if cluster_id < 109 { 19 } else { 18 });
                rest = tail;
                Cluster {
                    cluster_id,
                    primitive: &p,
                    bricks,
                }
            })
            .collect();
        assert!(rest.is_empty());
        let mut r = Resident::new(Layout::pack(&clusters).unwrap(), 10);
        assert_eq!(r.layout().page_count(), 7);
        assert_eq!(r.slot_count(), 7);
        let mut selected: Vec<_> = (0..281).rev().map(|id| select(&p, id)).collect();
        let mut gpu = vec![[0; PAGE_INDICES]; r.slot_count()];
        let mut uploads = 0;
        for serial in 0..4 {
            let result = r.submit(&selected, serial, 2, |slot, words| {
                gpu[slot as usize].copy_from_slice(words);
                uploads += 1;
                words.len()
            });
            if serial < 3 {
                assert!(result.is_none());
                continue;
            }
            let entries = result.unwrap();
            assert_eq!(entries.len(), 281);
            for (e, s) in entries.iter().zip(&selected) {
                assert_eq!(
                    (e.cluster_id, e.deformation_key),
                    (s.cluster_id, s.deformation_key)
                );
                assert_eq!((e.frame_serial, e.generation), (3, 1));
                let words = clusters[s.cluster_id as usize].bricks.as_flattened();
                assert_eq!(
                    &gpu[e.slot as usize][e.first_word as usize..][..words.len()],
                    words
                );
            }
        }
        assert_eq!(uploads, 7);
        selected[0].deformation_key += 1;
        let warm = r.submit(&selected, 4, 0, |_, _| panic!()).unwrap();
        assert_eq!(warm[0].deformation_key, selected[0].deformation_key);
        assert_eq!((warm[0].frame_serial, warm[0].generation), (4, 1));
    }

    #[test]
    fn short_write_retries_only_the_failed_page() {
        let p = producer();
        let mut r = two_pages(&p, 2);
        let selected = [select(&p, 0), select(&p, 6)];
        let mut writes = Vec::new();
        assert!(
            r.submit(&selected, 1, 2, |slot, words| {
                writes.push(slot);
                words.len() - usize::from(slot == 0)
            })
            .is_none()
        );
        assert_eq!(writes, [0, 1]);
        assert_eq!(r.pages()[0].page, MISSING);
        assert!(r.pages()[0].words.is_empty());
        assert_eq!(r.pages()[1].page, 1);
        // A duplicate or older frame cannot consume this frame's budget again.
        for serial in [1, 0] {
            assert!(r.submit(&selected, serial, 1, |_, _| panic!()).is_none());
        }
        let entries = r
            .submit(&selected, 2, 1, |slot, words| {
                writes.push(slot);
                words.len()
            })
            .unwrap();
        assert_eq!(writes, [0, 1, 0]);
        assert_eq!(entries.len(), 2);
    }

    #[test]
    fn eviction_failure_and_removal_revoke_the_previous_claim() {
        let p = producer();
        let mut r = two_pages(&p, 1);
        let a = [select(&p, 0)];
        let b = [select(&p, 6)];
        let write = |_: u32, page: &[u32]| page.len();
        let old = r.submit(&a, 1, 1, write).unwrap();
        let hit = Hit {
            key: &p.key,
            revision: p.revision,
            visible_slot: 0,
            entry: old[0],
            local_brick: 0,
            position_m: [0.; 3],
            reversed_depth: 0.,
        };
        assert!(lookup(&hit, &p, &old, &[], &r.pages()).is_some());
        assert!(r.submit(&b, 2, 1, |_, _| 0).is_none());
        assert!(lookup(&hit, &p, &old, &[], &r.pages()).is_none());
        assert!(r.submit(&a, 3, 0, write).is_none());
        let moved = r.submit(&b, 4, 1, write).unwrap();
        assert_eq!(
            (moved[0].page, moved[0].slot, moved[0].generation),
            (1, 0, 2)
        );
        assert!(r.invalidate(1));
        assert!(!r.invalidate(1));
        assert!(!r.invalidate(MISSING));
        assert!(r.submit(&b, 5, 0, write).is_none());
        let replaced = r.submit(&a, 6, 1, write).unwrap();
        assert_eq!(replaced[0].generation, 3);
        assert!(lookup(&hit, &p, &old, &[], &r.pages()).is_none());
    }

    #[test]
    fn mismatched_source_or_budget_never_mutates_a_live_slot() {
        let p = producer();
        let mut r = two_pages(&p, 1);
        let a = select(&p, 0);
        let b = select(&p, 6);
        let bad = Primitive {
            original_material: 10,
            ..p.clone()
        };
        let write = |_: u32, _: &[u32]| -> usize { panic!("unexpected upload") };
        r.submit(&[a], 1, 1, |_, page| page.len()).unwrap();
        assert!(r.submit(&[b, a], 2, 2, write).is_none());
        assert!(r.submit(&[select(&bad, 6)], 3, 1, write).is_none());
        assert!(r.submit(&[a], 4, 0, write).is_some());
        r.claims[0].generation = u64::MAX;
        assert!(r.submit(&[b], 5, 1, write).is_none());
        assert_eq!(r.pages()[0].page, MISSING);
    }
}
