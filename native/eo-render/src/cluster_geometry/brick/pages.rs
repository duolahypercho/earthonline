//! Immutable brick placement and a checked view of the renderer's current
//! page table. Uploads, eviction and slot generations stay with the renderer.

mod resident;
pub use resident::Resident;

use super::{BRICK_WORDS, Entry, Hit, Page};
use crate::cluster_geometry::{
    MISSING, PAGE_INDICES,
    nanite_pages::visibility::MAX_VISIBLE_INDEX,
    submission::{Key, Primitive},
};
use std::collections::{HashMap, HashSet};

/// One complete, ordered, single-material run. The producer owns the encoding
/// and the mapping from a local brick ordinal to its attribute records.
#[derive(Clone, Copy, Debug)]
pub struct Cluster<'a> {
    pub cluster_id: u32,
    pub primitive: &'a Primitive,
    pub bricks: &'a [[u32; BRICK_WORDS]],
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Location {
    pub page: u32,
    /// Offset in u32 words from this page's start.
    pub first_word: u32,
    pub brick_count: u16,
}

#[derive(Debug)]
struct Run {
    key: Key,
    revision: [u8; 32],
    original_material: u32,
    location: Location,
}

/// A resident asset's immutable payload. Scene IDs, material table indices,
/// physical slots and poses never enter the layout.
#[derive(Debug)]
pub struct Layout {
    pages: Vec<[u32; PAGE_INDICES]>,
    runs: HashMap<u32, Run>,
}

/// One hardware visibility slot. Its ordinal is its index in the selection.
#[derive(Clone, Copy, Debug)]
pub struct Selection<'a> {
    pub cluster_id: u32,
    pub primitive: &'a Primitive,
    pub deformation_key: u64,
}

#[derive(Debug)]
pub struct Snapshot<'a> {
    pub entries: Vec<Entry>,
    pub producers: Vec<&'a Primitive>,
    pub pages: &'a [Page<'a>],
}

impl Layout {
    /// Pack in submission order. Align the start of each run to 16 bytes,
    /// keeping the original five-word stride and zeroing all unused words.
    pub fn pack(clusters: &[Cluster<'_>]) -> Result<Self, &'static str> {
        let mut pages = Vec::new();
        let mut runs = HashMap::with_capacity(clusters.len());
        let mut sources = HashMap::new();
        let mut cursor = PAGE_INDICES;
        for &Cluster {
            cluster_id,
            primitive: p,
            bricks,
        } in clusters
        {
            if cluster_id == MISSING || runs.contains_key(&cluster_id) {
                return Err("invalid or repeated brick cluster");
            }
            if !(1..=128).contains(&bricks.len()) {
                return Err("brick cluster must contain 1 to 128 bricks");
            }
            let source = (p.revision, p.original_material);
            if p.key.source.trim().is_empty()
                || sources
                    .insert(&p.key, source)
                    .is_some_and(|old| old != source)
            {
                return Err("inconsistent brick producer");
            }
            let words = bricks.as_flattened();
            cursor = cursor.next_multiple_of(4);
            if cursor + words.len() > PAGE_INDICES {
                pages.push([0; PAGE_INDICES]);
                cursor = 0;
            }
            let page = u32::try_from(pages.len() - 1).map_err(|_| "too many brick pages")?;
            if page == MISSING {
                return Err("too many brick pages");
            }
            let location = Location {
                page,
                first_word: cursor as u32,
                brick_count: bricks.len() as u16,
            };
            pages[page as usize][cursor..cursor + words.len()].copy_from_slice(words);
            cursor += words.len();
            runs.insert(
                cluster_id,
                Run {
                    key: p.key.clone(),
                    revision: p.revision,
                    original_material: p.original_material,
                    location,
                },
            );
        }
        Ok(Self { pages, runs })
    }

    pub fn page_count(&self) -> usize {
        self.pages.len()
    }

    pub fn cluster_count(&self) -> usize {
        self.runs.len()
    }

    pub fn location(&self, cluster_id: u32) -> Option<Location> {
        Some(self.runs.get(&cluster_id)?.location)
    }

    /// The caller assigns the generation on upload and retains this borrowed
    /// page at the physical slot until eviction. Never retag an old upload.
    pub fn page(&self, page: u32, generation: u64) -> Option<Page<'_>> {
        Some(Page {
            page,
            generation,
            words: self.pages.get(page as usize)?,
        })
    }

    // Many clusters can share one producer. Its scene and material assignment
    // must be consistent throughout this selection, even after rebinding.
    fn visit<'a>(
        &self,
        selected: &[Selection<'a>],
        mut emit: impl FnMut(Selection<'a>, Location) -> Option<()>,
    ) -> Option<()> {
        if selected.len() > MAX_VISIBLE_INDEX as usize + 1 || selected.len() > self.runs.len() {
            return None;
        }
        let mut seen = HashSet::with_capacity(selected.len());
        let mut bindings = HashMap::new();
        let mut owners = HashMap::new();
        for &s in selected {
            let run = self.runs.get(&s.cluster_id)?;
            let p = s.primitive;
            let binding = (p.scene_id, p.resolved_material);
            if !seen.insert(s.cluster_id)
                || p.key != run.key
                || p.revision != run.revision
                || p.original_material != run.original_material
                || p.scene_id == MISSING
                || p.resolved_material == MISSING
                || bindings
                    .insert(&p.key, binding)
                    .is_some_and(|old| old != binding)
                || owners
                    .insert(p.scene_id, &p.key)
                    .is_some_and(|old| old != &p.key)
            {
                return None;
            }
            emit(s, run.location)?;
        }
        Some(())
    }

    /// Feed the distinct pages in selection order to
    /// [`Residency::update`](crate::cluster_geometry::Residency::update).
    /// A selection exceeding the caller's slot budget uses its ordinary draw.
    pub fn requests(&self, selected: &[Selection<'_>], slot_budget: usize) -> Option<Vec<u32>> {
        let mut requested = HashSet::new();
        let mut pages = Vec::new();
        self.visit(selected, |_, loc| {
            if requested.insert(loc.page) {
                if pages.len() >= slot_budget {
                    return None;
                }
                pages.push(loc.page);
            }
            Some(())
        })?;
        Some(pages)
    }

    /// Call after recording all uploads for this frame. `slots` maps logical
    /// pages to physical slots. `resident` holds the corresponding committed
    /// [`Layout::page`] views in physical order. A missing upload, including a
    /// hole due to the per-frame transfer budget, retains the entire fallback.
    pub fn snapshot<'a>(
        &'a self,
        selected: &[Selection<'a>],
        frame_serial: u64,
        slots: &[u32],
        resident: &'a [Page<'a>],
    ) -> Option<Snapshot<'a>> {
        let mut entries = Vec::with_capacity(selected.len());
        let mut producers = Vec::with_capacity(selected.len());
        self.visit(selected, |s, loc| {
            let slot = *slots.get(loc.page as usize)?;
            let page = resident.get(slot as usize)?;
            // A reused logical ID from another asset must never bless this
            // upload. Compare the borrowed page's address and full extent.
            if slot == MISSING
                || page.page != loc.page
                || !std::ptr::eq(page.words, &self.pages[loc.page as usize][..])
            {
                return None;
            }
            entries.push(Entry {
                scene_id: s.primitive.scene_id,
                material_id: s.primitive.resolved_material,
                cluster_id: s.cluster_id,
                page: loc.page,
                slot,
                generation: page.generation,
                frame_serial,
                first_word: loc.first_word,
                brick_count: loc.brick_count,
                deformation_key: s.deformation_key,
            });
            producers.push(s.primitive);
            Some(())
        })?;
        Some(Snapshot {
            entries,
            producers,
            pages: resident,
        })
    }
}

impl<'a> Snapshot<'a> {
    /// Resolve a captured hit against this frame's live binding and upload.
    pub fn lookup(&self, hit: &Hit<'_>) -> Option<&'a [u32; BRICK_WORDS]> {
        let p = self.producers.get(hit.visible_slot as usize)?;
        super::lookup(hit, p, &self.entries, &[], self.pages)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cluster_geometry::Residency;

    fn producer() -> Primitive {
        Primitive {
            key: Key {
                source: "asset".into(),
                object: 15,
                part: 3,
            },
            revision: [8; 32],
            scene_id: 75,
            original_material: 5,
            resolved_material: 37,
            rigid: false,
        }
    }

    fn selection(cluster_id: u32, primitive: &Primitive) -> Selection<'_> {
        Selection {
            cluster_id,
            primitive,
            deformation_key: 900 + u64::from(cluster_id),
        }
    }

    fn captured<'a>(p: &'a Primitive, slot: usize, e: Entry, local_brick: u8) -> Hit<'a> {
        Hit {
            key: &p.key,
            revision: p.revision,
            visible_slot: slot as u32,
            entry: e,
            local_brick,
            position_m: [1.25, 0.5, 3.],
            reversed_depth: 0.,
        }
    }

    #[test]
    fn complete_5167_brick_selection_survives_reordered_physical_slots() {
        // Synthetic words at the production block count with a short last run.
        let p = producer();
        let words: Vec<_> = (0..5167u32)
            .map(|i| [i, !i, i * 2, i + 7, i % 13])
            .collect();
        let clusters: Vec<_> = words
            .chunks(128)
            .enumerate()
            .map(|(i, bricks)| Cluster {
                cluster_id: 100 + 3 * i as u32,
                primitive: &p,
                bricks,
            })
            .collect();
        let layout = Layout::pack(&clusters).unwrap();
        assert_eq!((layout.cluster_count(), layout.page_count()), (41, 7));
        let selected: Vec<_> = clusters
            .iter()
            .rev()
            .map(|c| selection(c.cluster_id, &p))
            .collect();
        assert!(layout.requests(&selected, 6).is_none());
        let needed = layout.requests(&selected, 7).unwrap();
        assert_eq!(needed, [6, 5, 4, 3, 2, 1, 0]);
        let mut table = Residency::new(layout.page_count(), 7);
        let mut resident = [Page {
            page: MISSING,
            generation: 0,
            words: &[],
        }; 7];
        for u in table.update(&needed, 6) {
            resident[u.slot as usize] = layout.page(u.page, 27).unwrap();
        }
        assert!(
            layout
                .snapshot(&selected, 200, table.slots(), &resident)
                .is_none()
        );
        for u in table.update(&needed, 1) {
            resident[u.slot as usize] = layout.page(u.page, 28).unwrap();
        }
        let frame = layout
            .snapshot(&selected, 201, table.slots(), &resident)
            .unwrap();
        assert_eq!(frame.entries.len(), selected.len());
        let mut count = 0;
        for (i, c) in clusters.iter().rev().enumerate() {
            let e = frame.entries[i];
            assert_eq!(
                (e.scene_id, e.material_id, e.cluster_id),
                (75, 37, c.cluster_id)
            );
            assert_eq!(e.deformation_key, selected[i].deformation_key);
            assert_eq!(e.frame_serial, 201);
            assert_eq!(e.generation, if e.page == 0 { 28 } else { 27 });
            assert_eq!(e.slot, 6 - e.page);
            assert_eq!(e.brick_count as usize, c.bricks.len());
            for (j, words) in c.bricks.iter().enumerate() {
                assert_eq!(frame.lookup(&captured(&p, i, e, j as u8)), Some(words));
                count += 1;
            }
        }
        assert_eq!(count, 5167);
        assert!(table.update(&needed, 7).is_empty());
    }

    #[test]
    fn alignment_exact_page_end_and_atomic_fallback() {
        let p = producer();
        let words = [[42; BRICK_WORDS]; 128];
        let clusters: Vec<_> = [128, 128, 128, 128, 128, 128, 3, 48, 1]
            .into_iter()
            .enumerate()
            .map(|(i, n)| Cluster {
                cluster_id: i as u32,
                primitive: &p,
                bricks: &words[..n],
            })
            .collect();
        let layout = Layout::pack(&clusters).unwrap();
        assert_eq!(layout.page_count(), 2);
        assert_eq!(
            layout.location(7),
            Some(Location {
                page: 0,
                first_word: 3856,
                brick_count: 48
            })
        );
        assert_eq!(
            layout.location(8),
            Some(Location {
                page: 1,
                first_word: 0,
                brick_count: 1
            })
        );
        let a = layout.page(0, 9).unwrap();
        let b = layout.page(1, 10).unwrap();
        assert_eq!(a.words.len(), PAGE_INDICES);
        assert_eq!(a.words[3855], 0);
        assert_eq!(a.words[PAGE_INDICES - 1], 42);
        assert!(b.words[BRICK_WORDS..].iter().all(|&x| x == 0));
        let selected = [selection(7, &p), selection(8, &p)];
        assert!(layout.snapshot(&selected, 71, &[0, 1], &[a, b]).is_some());
        assert!(
            layout
                .snapshot(&selected, 71, &[0, MISSING], &[a, b])
                .is_none()
        );
        assert!(layout.snapshot(&selected, 71, &[0, 0], &[a, b]).is_none());
        assert!(layout.snapshot(&selected, 71, &[0, 1], &[a]).is_none());
        let partial = Page {
            words: &b.words[..BRICK_WORDS],
            ..b
        };
        assert!(
            layout
                .snapshot(&selected, 71, &[0, 1], &[a, partial])
                .is_none()
        );
        let other = Layout::pack(&clusters).unwrap();
        assert!(other.snapshot(&selected, 71, &[0, 1], &[a, b]).is_none());
        assert!(
            layout
                .snapshot(&selected[1..], 71, &[MISSING, 0], &[b])
                .is_some()
        );
    }

    #[test]
    fn reused_slot_or_binding_does_not_revive_a_stale_hit() {
        let p = producer();
        let c = Cluster {
            cluster_id: 9,
            primitive: &p,
            bricks: &[[1; 5]],
        };
        let layout = Layout::pack(&[c]).unwrap();
        let pages = [layout.page(0, 3).unwrap()];
        let owner = [selection(9, &p)];
        let original = layout.snapshot(&owner, 10, &[0], &pages).unwrap();
        let hit = captured(&p, 0, original.entries[0], 0);
        assert_eq!(original.lookup(&hit), Some(&[1; 5]));
        let changed = [layout.page(0, 4).unwrap()];
        assert!(
            layout
                .snapshot(&owner, 10, &[0], &changed)
                .unwrap()
                .lookup(&hit)
                .is_none()
        );
        assert!(
            layout
                .snapshot(&owner, 11, &[0], &pages)
                .unwrap()
                .lookup(&hit)
                .is_none()
        );
        for bound in [
            Primitive {
                scene_id: 12,
                ..p.clone()
            },
            Primitive {
                resolved_material: 41,
                ..p.clone()
            },
        ] {
            let fresh = layout
                .snapshot(&[selection(9, &bound)], 10, &[0], &pages)
                .unwrap();
            assert!(fresh.lookup(&hit).is_none());
            assert_eq!(
                fresh.lookup(&captured(&bound, 0, fresh.entries[0], 0)),
                Some(&[1; 5])
            );
        }
        let mut stale = p.clone();
        stale.revision[0] += 1;
        assert!(
            layout
                .snapshot(&[selection(9, &stale)], 10, &[0], &pages)
                .is_none()
        );
        stale.revision = p.revision;
        stale.key.source = "other".into();
        assert!(layout.requests(&[selection(9, &stale)], 1).is_none());
    }

    #[test]
    fn malformed_or_duplicate_runs_never_publish() {
        let p = producer();
        let c = Cluster {
            cluster_id: 8,
            primitive: &p,
            bricks: &[[3; 5]],
        };
        assert!(Layout::pack(&[c, c]).is_err());
        assert!(
            Layout::pack(&[Cluster {
                cluster_id: MISSING,
                ..c
            }])
            .is_err()
        );
        assert!(Layout::pack(&[Cluster { bricks: &[], ..c }]).is_err());
        assert!(
            Layout::pack(&[Cluster {
                bricks: &[[0; 5]; 129],
                ..c
            }])
            .is_err()
        );
        let layout = Layout::pack(&[
            c,
            Cluster {
                cluster_id: 19,
                ..c
            },
        ])
        .unwrap();
        let other = Primitive {
            resolved_material: 2,
            ..p.clone()
        };
        assert!(
            layout
                .requests(&[selection(8, &p), selection(19, &other)], 1)
                .is_none()
        );
        assert!(layout.requests(&[selection(8, &p); 2], 1).is_none());
        assert!(layout.requests(&[selection(17, &p)], 1).is_none());
        assert!(layout.requests(&[selection(8, &p)], 0).is_none());
    }
}
