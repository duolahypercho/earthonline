//! Checked handoff of an already selected opaque brick. The producer owns
//! the five-word payload format, transforms and deformation state.

use super::{
    MISSING, PAGE_INDICES,
    submission::{Key, Primitive},
};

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
    let e = visible.get(hit.visible_slot as usize)?;
    if e != &hit.entry
        || e.scene_id == MISSING
        || e.material_id == MISSING
        || e.cluster_id == MISSING
        || primitive.scene_id != e.scene_id
        || primitive.resolved_material != e.material_id
        || hit.key != &primitive.key
        || hit.revision != primitive.revision
        || !hit.position_m.iter().all(|v| v.is_finite())
        || !(0.0..=1.0).contains(&hit.reversed_depth)
        || e.brick_count > 256
        || u16::from(hit.local_brick) >= e.brick_count
    {
        return None;
    }

    let words = match (e.page, e.slot) {
        (MISSING, MISSING) => pinned,
        (MISSING, _) | (_, MISSING) => return None,
        (page, slot) => {
            let live = resident.get(slot as usize)?;
            if live.page != page
                || live.generation != e.generation
                || live.words.len() != PAGE_INDICES
            {
                return None;
            }
            live.words
        }
    };
    // Validate the entire declared run even when only its first brick is
    // requested. A neighboring page must never complete a truncated run.
    let start = e.first_word as usize;
    let len = usize::from(e.brick_count) * BRICK_WORDS;
    if start % PAGE_INDICES + len > PAGE_INDICES {
        return None;
    }
    let run = words.get(start..)?.get(..len)?;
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
