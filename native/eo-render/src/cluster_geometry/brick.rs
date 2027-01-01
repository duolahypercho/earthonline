//! Checked handoff of an already selected opaque brick. The producer owns
//! the five-word payload format, transforms and deformation state.

use super::{
    MISSING, PAGE_INDICES,
    nanite_pages::visibility,
    submission::{Key, Primitive},
};

pub mod assembly;
pub mod pages;
pub mod registry;
mod ray;
pub use ray::{Intersection, Ray};

pub const BRICK_WORDS: usize = 5;

/// Snapshot of one visible cluster. Pinned entries have both page and slot
/// set to MISSING. All offsets count u32 words from the relevant slice.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Entry {
    pub scene_id: u32,
    pub material_id: u32,
    pub cluster_id: u32,
    pub page: u32,
    pub slot: u32,
    pub generation: u64,
    pub frame_serial: u64,
    pub first_word: u32,
    pub brick_count: u16,
    pub deformation_key: u64,
}

#[derive(Clone, Copy, Debug)]
pub struct Hit<'a> {
    pub key: &'a Key,
    pub revision: [u8; 32],
    pub visible_slot: u32,
    pub entry: Entry,
    pub local_brick: u8,
    /// Continuous producer-local position, in metres.
    pub position_m: [f32; 3],
    /// The slot determines validity. Zero is a possible far-plane depth.
    pub reversed_depth: f32,
}

impl<'a> Hit<'a> {
    /// Convert one copied visibility pixel into an immutable brick selection.
    /// Only use for slots emitted by a brick producer, with one material per
    /// cluster. The fourth slot word counts bricks, never packet words.
    ///
    /// Capture `producer` and `stamp` with the pixel before the next render
    /// reuses the attachments. The view carries no residency epoch of its own.
    /// `visible` is the current table indexed by hardware slot, repeating an
    /// identical entry for a cluster split across two consecutive slots.
    /// Only the original producer key is borrowed. Call [`lookup`] against the
    /// live producer and residency snapshot before reading the packet.
    pub fn from_visibility(
        view: &crate::cluster_draw::VisibilityView,
        pixel: [u32; 2],
        producer: &'a Primitive,
        stamp: Entry,
        visible: &[Entry],
        position_m: [f32; 3],
    ) -> Option<Self> {
        let decoded = view.decode(pixel)?;
        // decode returns the slot contents, not the hardware slot index.
        let (slot, _, _) = visibility::unpack(pixel)?;
        Self::from_decoded(slot, decoded, producer, stamp, visible, position_m)
    }

    fn from_decoded(
        slot: u32,
        ([scene, material, cluster, first], primitive, reversed_depth): ([u32; 4], u32, f32),
        producer: &'a Primitive,
        stamp: Entry,
        visible: &[Entry],
        position_m: [f32; 3],
    ) -> Option<Self> {
        const PER_SLOT: u32 = 128;
        if [scene, material, cluster] != [stamp.scene_id, stamp.material_id, stamp.cluster_id]
            || primitive >= PER_SLOT
            || first % PER_SLOT != 0
        {
            return None;
        }
        let local_brick = u8::try_from(first.checked_add(primitive)?).ok()?;
        // The renderer emits a contiguous run per cluster. A second slot
        // cannot switch object, material, upload, or deformation state.
        let previous = slot.checked_sub(1).and_then(|i| visible.get(i as usize));
        if first == 0 {
            if previous.is_some_and(|p| p.cluster_id == cluster) {
                return None;
            }
        } else if previous != Some(&stamp) {
            return None;
        }
        let hit = Self {
            key: &producer.key,
            revision: producer.revision,
            visible_slot: slot,
            entry: stamp,
            local_brick,
            position_m,
            reversed_depth,
        };
        hit.checked_run(producer, visible)?;
        Some(hit)
    }

    fn checked_run(
        &self,
        primitive: &Primitive,
        visible: &[Entry],
    ) -> Option<std::ops::Range<usize>> {
        let e = visible.get(self.visible_slot as usize)?;
        if e != &self.entry
            || e.scene_id == MISSING
            || e.material_id == MISSING
            || e.cluster_id == MISSING
            || primitive.scene_id != e.scene_id
            || primitive.resolved_material != e.material_id
            || self.key != &primitive.key
            || self.revision != primitive.revision
            || !self.position_m.iter().all(|v| v.is_finite())
            || !(0.0..=1.0).contains(&self.reversed_depth)
            || e.brick_count > 256
            || u16::from(self.local_brick) >= e.brick_count
            || (e.page == MISSING) != (e.slot == MISSING)
        {
            return None;
        }

        // Validate the entire declared run even for its first brick. Pinned
        // offsets address the full slice, resident offsets only one page.
        let len = u32::from(e.brick_count) * BRICK_WORDS as u32;
        let end = e.first_word.checked_add(len)? as usize;
        let start = e.first_word as usize;
        if start % PAGE_INDICES + len as usize > PAGE_INDICES
            || (e.page != MISSING && end > PAGE_INDICES)
        {
            return None;
        }
        Some(start..end)
    }
}

/// A complete physical slot from the current residency snapshot.
#[derive(Clone, Copy, Debug)]
pub struct Page<'a> {
    pub page: u32,
    pub generation: u64,
    pub words: &'a [u32],
}

/// Supply the current primitive resolved by scene ID independently of the hit.
/// Reusing a scene ID, material, visible slot or physical page must not revive
/// a selection from a different producer, revision, frame or upload.
pub fn lookup<'a>(
    hit: &Hit<'_>,
    primitive: &Primitive,
    visible: &[Entry],
    pinned: &'a [u32],
    resident: &[Page<'a>],
) -> Option<&'a [u32; BRICK_WORDS]> {
    let range = hit.checked_run(primitive, visible)?;
    let e = &hit.entry;
    let words = if e.page == MISSING {
        pinned
    } else {
        let live = resident.get(e.slot as usize)?;
        if live.page != e.page
            || live.generation != e.generation
            || live.words.len() != PAGE_INDICES
        {
            return None;
        }
        live.words
    };
    let run = words.get(range)?;
    let offset = usize::from(hit.local_brick) * BRICK_WORDS;
    run.get(offset..offset + BRICK_WORDS)?.try_into().ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn producer() -> Primitive {
        Primitive {
            key: Key {
                source: "trees".into(),
                object: 23,
                part: 7,
            },
            revision: [9; 32],
            scene_id: 2,
            original_material: 4,
            resolved_material: 12,
            rigid: false,
        }
    }

    fn hit(p: &Primitive) -> Hit<'_> {
        Hit {
            key: &p.key,
            revision: p.revision,
            visible_slot: 0,
            entry: Entry {
                scene_id: p.scene_id,
                material_id: p.resolved_material,
                cluster_id: 17,
                page: MISSING,
                slot: MISSING,
                generation: 51,
                frame_serial: 946,
                first_word: 2,
                brick_count: 2,
                deformation_key: 29,
            },
            local_brick: 1,
            position_m: [0.102, 1.303, -0.16],
            reversed_depth: 0.75,
        }
    }

    #[test]
    fn split_visibility_keeps_continuous_position_and_word_origin() {
        let p = producer();
        let e = Entry {
            brick_count: 256,
            first_word: 13,
            page: 99,
            slot: 0,
            ..hit(&p).entry
        };
        let visible = [e, e];
        let words = std::array::from_fn::<_, PAGE_INDICES, _>(|i| i as u32);
        let page = Page {
            page: e.page,
            generation: e.generation,
            words: &words,
        };
        let position = [-0.034, 2.225, 1.73];
        for (slot, first, primitive, ordinal) in
            [(0, 0, 127, 127), (1, 128, 0, 128), (1, 128, 127, 255)]
        {
            let decoded = ([2, 12, 17, first], primitive, 0.0);
            let h = Hit::from_decoded(slot, decoded, &p, e, &visible, position).unwrap();
            assert_eq!((h.visible_slot, h.local_brick), (slot, ordinal));
            assert_eq!((h.position_m, h.reversed_depth), (position, 0.0));
            let start = 13 + usize::from(ordinal) * 5;
            assert_eq!(
                lookup(&h, &p, &visible, &[], &[page]).unwrap(),
                &words[start..start + 5]
            );
        }
    }

    #[test]
    fn visibility_rejects_stale_stamps_and_changed_split_owners() {
        let p = producer();
        let e = Entry {
            brick_count: 129,
            ..hit(&p).entry
        };
        let select = |visible: &[Entry]| {
            Hit::from_decoded(1, ([2, 12, 17, 128], 0, 0.3), &p, e, visible, [0.; 3])
        };
        let selected = select(&[e, e]).unwrap();
        assert!(select(&[e]).is_none());
        for changed in [
            Entry {
                generation: e.generation + 1,
                ..e
            },
            Entry {
                frame_serial: e.frame_serial + 1,
                ..e
            },
            Entry {
                material_id: 13,
                ..e
            },
            Entry {
                cluster_id: 18,
                ..e
            },
            Entry {
                deformation_key: 30,
                ..e
            },
        ] {
            assert!(select(&[e, changed]).is_none());
            assert!(select(&[changed, e]).is_none());
            assert!(lookup(&selected, &p, &[e, changed], &[0; PAGE_INDICES], &[]).is_none());
        }
    }

    #[test]
    fn visibility_rejects_invalid_ids_ordinal_and_run() {
        let p = producer();
        let e = Entry {
            brick_count: 129,
            ..hit(&p).entry
        };
        let select = |s, owner, ordinal, entry| {
            Hit::from_decoded(s, (owner, ordinal, 1.), &p, entry, &[entry, entry], [0.; 3])
        };
        assert!(select(0, [2, 12, 17, 0], 127, e).is_some());
        for owner in [
            [3, 12, 17, 0],
            [2, 13, 17, 0],
            [2, 12, 18, 0],
            [2, 12, 17, 1],
            [2, 12, 17, 128],
            [2, 12, 17, 256],
            [2, 12, 17, u32::MAX],
        ] {
            assert!(select(0, owner, 1, e).is_none());
        }
        assert!(select(0, [2, 12, 17, 0], 128, e).is_none());
        assert!(select(1, [2, 12, 17, 0], 0, e).is_none());
        assert!(select(1, [2, 12, 17, 128], 1, e).is_none());
        assert!(select(1, [2, 12, 17, 128], u32::MAX, e).is_none());
        assert!(select(MISSING, [2, 12, 17, 0], 0, e).is_none());
        for entry in [
            Entry {
                first_word: u32::MAX - 644,
                ..e
            },
            Entry {
                page: 3,
                slot: 0,
                first_word: PAGE_INDICES as u32,
                ..e
            },
            Entry { slot: 0, ..e },
            Entry {
                cluster_id: MISSING,
                ..e
            },
        ] {
            assert!(select(0, [2, 12, entry.cluster_id, 0], 0, entry).is_none());
        }
    }

    #[test]
    fn pinned_and_resident_borrow_only_the_selected_words() {
        let p = producer();
        let mut h = hit(&p);
        let words = std::array::from_fn::<_, PAGE_INDICES, _>(|i| i as u32);
        let pinned = lookup(&h, &p, &[h.entry], &words, &[]).unwrap();
        assert_eq!(pinned, &[7, 8, 9, 10, 11]);
        assert_eq!(pinned.as_ptr(), words[7..].as_ptr());

        h.entry.page = 55;
        h.entry.slot = 0;
        let mut page = Page {
            page: 55,
            generation: 51,
            words: &words,
        };
        let live = [h.entry];
        assert_eq!(lookup(&h, &p, &live, &[], &[page]), Some(pinned));
        page.generation += 1;
        assert!(lookup(&h, &p, &live, &[], &[page]).is_none());
        page.generation -= 1;
        page.page += 1;
        assert!(lookup(&h, &p, &live, &[], &[page]).is_none());
        page.page -= 1;
        page.words = &words[..PAGE_INDICES - 1];
        assert!(lookup(&h, &p, &live, &[], &[page]).is_none());
        assert!(lookup(&h, &p, &live, &words, &[]).is_none());
    }

    #[test]
    fn stale_selection_cannot_follow_a_reused_scene_or_visible_slot() {
        let p = producer();
        let mut h = hit(&p);
        let words = [0; 12];
        let e = h.entry;
        for stale in [
            Entry {
                frame_serial: 945,
                ..e
            },
            Entry {
                deformation_key: 30,
                ..e
            },
            Entry {
                generation: 52,
                ..e
            },
            Entry {
                cluster_id: 18,
                ..e
            },
        ] {
            assert!(lookup(&h, &p, &[stale], &words, &[]).is_none());
        }
        let mut current = p.clone();
        current.key.source = "different".into();
        assert!(lookup(&h, &current, &[e], &words, &[]).is_none());
        current.key = p.key.clone();
        current.key.part += 1;
        assert!(lookup(&h, &current, &[e], &words, &[]).is_none());
        current.key = p.key.clone();
        current.revision[0] += 1;
        assert!(lookup(&h, &current, &[e], &words, &[]).is_none());
        current.revision = p.revision;
        current.resolved_material += 1;
        assert!(lookup(&h, &current, &[e], &words, &[]).is_none());
        h.visible_slot = 1;
        assert!(lookup(&h, &p, &[e], &words, &[]).is_none());
    }

    #[test]
    fn check_entire_run_and_eight_bit_address_space() {
        let p = producer();
        let mut h = hit(&p);
        let words = [0; PAGE_INDICES * 2];
        h.local_brick = 0;
        assert!(lookup(&h, &p, &[h.entry], &words[..11], &[]).is_none());
        h.entry.first_word = PAGE_INDICES as u32 - 5;
        assert!(lookup(&h, &p, &[h.entry], &words, &[]).is_none());
        h.entry.first_word = u32::MAX;
        assert!(lookup(&h, &p, &[h.entry], &words, &[]).is_none());
        h.entry.first_word = 0;
        h.local_brick = 255;
        for count in [0, 255, 257, u16::MAX] {
            h.entry.brick_count = count;
            assert!(lookup(&h, &p, &[h.entry], &words, &[]).is_none());
        }
        h.entry.brick_count = 256;
        assert!(lookup(&h, &p, &[h.entry], &words, &[]).is_some());
    }

    #[test]
    fn invalid_depth_or_position_cannot_resolve() {
        let p = producer();
        let mut h = hit(&p);
        h.reversed_depth = 0.;
        assert!(lookup(&h, &p, &[h.entry], &[0; 12], &[]).is_some());
        for z in [-0.1, 1.01, f32::NAN, f32::INFINITY] {
            h.reversed_depth = z;
            assert!(lookup(&h, &p, &[h.entry], &[0; 12], &[]).is_none());
        }
        h.reversed_depth = 1.;
        for x in [f32::NEG_INFINITY, f32::NAN] {
            h.position_m[0] = x;
            assert!(lookup(&h, &p, &[h.entry], &[0; 12], &[]).is_none());
        }
    }
}
