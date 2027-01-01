//! Stable card residency for the first visibility query. Shading, shadow
//! queries and radiosity always run against the current frame.
use super::{Instance, MESHES, Owner, PAGES, RES, SLOTS};
use std::collections::BTreeMap;

pub(super) const BYTES: u64 =
    PAGES as u64 * RES as u64 * RES as u64 * crate::rt_waves::RECORD_BYTES;

pub(super) fn supported() -> bool {
    let f = crate::look::shader_features();
    // An alpha cutout can change visibility without a geometry publication.
    crate::rt_waves::storable() && !(f.trace_authored && f.park_aaa)
}

// Slot, signed direction, center and extent. The complete input snapshot
// below also covers every occluder, including unselected instances.
type Projection = [u32; 8];
const REUSED: u32 = 1 << 8;
const _: () = assert!(MESHES < REUSED);

#[derive(Default)]
pub(super) struct History {
    scene: Vec<Instance>,
    slots: BTreeMap<Projection, u32>,
    filled: bool,
    retained: u32,
    pub(super) reused: u32,
    pub(super) captured: u32,
    pub(super) total_reused: u64,
    pub(super) retained_after_sync: u64,
    synced: bool,
    pub(super) total_captured: u64,
    pub(super) evicted: u64,
}

impl History {
    pub(super) fn invalidate(&mut self) {
        self.evicted += self.slots.len() as u64;
        self.scene.clear();
        self.slots.clear();
        self.filled = false;
        self.retained = 0;
        self.synced = false;
        self.reused = 0;
        self.captured = 0;
    }

    pub(super) fn sync(&mut self, objects: &[Instance], submitted: usize, supported: bool) {
        // A rotating rigid body can have identical bounds, and skinned or
        // leaf occluders need not have cards. Unknown ownership means retrace.
        if !supported
            || objects.len() != submitted
            || objects.iter().any(|m| !matches!(m.owner, Owner::Static(_)))
        {
            self.invalidate();
        } else if self.scene != objects {
            self.invalidate();
            self.scene.extend_from_slice(objects);
        }
        self.synced = true;
    }

    /// Keep existing physical page numbers when the nearest mesh set changes.
    /// Rebuild every link into the compact dispatch range before publishing it.
    pub(super) fn place(&mut self, meshes: &[Instance], pages: u32, words: &mut [u32]) {
        if self.scene.is_empty() {
            return;
        }
        let heads = (4 + SLOTS + MESHES * 12) as usize;
        let atlas = heads + PAGES as usize;
        let count = pages as usize;
        let mut records: Vec<Projection> = words[atlas..atlas + 8 * count]
            .chunks_exact(8)
            .map(|w| w.try_into().unwrap())
            .collect();
        let mut remap = [0; PAGES as usize + 1];
        let mut occupied = [false; PAGES as usize];
        let mut keys = Vec::with_capacity(count);
        self.retained = 0;
        for (i, page) in records.iter_mut().enumerate() {
            let mut key = *page;
            key[7] = meshes[(page[3] & 0xffff) as usize].slot;
            key[3] >>= 16;
            keys.push(key);
            if self.filled
                && let Some(&slot) = self.slots.get(&key)
                && slot < pages
                && !occupied[slot as usize]
            {
                remap[i + 1] = slot + 1;
                occupied[slot as usize] = true;
                page[3] |= REUSED;
                self.retained += 1;
            }
        }
        self.evicted += self.slots.len() as u64 - u64::from(self.retained);
        self.slots.clear();
        let mut free = (0..pages).filter(|&p| !occupied[p as usize]);
        for (key, slot) in keys.into_iter().zip(&mut remap[1..]) {
            if *slot == 0 {
                *slot = free.next().unwrap() + 1;
            }
            self.slots.insert(key, *slot - 1);
        }
        for head in &mut words[heads..atlas] {
            *head = remap[*head as usize];
        }
        for (mut page, &slot) in records.into_iter().zip(&remap[1..]) {
            page[7] = remap[page[7] as usize];
            let start = atlas + 8 * (slot as usize - 1);
            words[start..start + 8].copy_from_slice(&page);
        }
        // Two camera moves without an intervening capture cannot promote
        // a slot that has only been reserved.
        self.filled = false;
    }

    /// 0 always traces, 1 retains marked pages, 2 retains every page.
    pub(super) fn capture(&mut self, pages: u32) -> u32 {
        self.reused = if self.filled { pages } else { self.retained };
        self.captured = pages - self.reused;
        if self.synced {
            self.retained_after_sync += u64::from(self.reused);
            self.synced = false;
        }
        self.total_reused += u64::from(self.reused);
        self.total_captured += u64::from(self.captured);
        let mode = if self.scene.is_empty() {
            0
        } else if self.filled {
            2
        } else {
            1
        };
        self.filled = mode != 0;
        mode
    }
}

#[cfg(test)]
mod tests {
    use super::super::{Resident, SIDES};
    use super::*;
    use crate::rt_scene::RtKey;
    use glam::Vec3;

    fn tile(slot: u32) -> Instance {
        Instance {
            slot,
            custom: slot + 100,
            min: Vec3::X * slot as f32,
            max: Vec3::X * slot as f32 + Vec3::ONE,
            owner: Owner::Static(RtKey::Model(slot)),
        }
    }

    fn sync(state: &mut Resident, objects: &[Instance], eye: Vec3) -> Vec<u32> {
        state.visibility.sync(objects, objects.len(), true);
        state.submitted = objects.len() as u32;
        state.pending = false;
        state.candidates = objects.to_vec();
        state.directory(eye)
    }

    fn face(words: &[u32], slot: u32, side: u32) -> (u32, bool) {
        let heads = 4 + SLOTS + MESHES * 12;
        let owner = words[4 + slot as usize] - 1;
        let physical = words[(heads + owner * SIDES + side) as usize] - 1;
        let record = (heads + PAGES + 8 * physical) as usize;
        let packed = words[record + 3];
        assert_eq!(packed & 255, owner);
        assert_eq!(packed >> 16, side);
        (physical, packed & REUSED != 0)
    }

    #[test]
    fn lumen_surface_cache_motion_keeps_only_matching_pages_after_build() {
        let mut s = Resident::default();
        let objects: Vec<_> = (0..=MESHES).map(tile).collect();
        let before = sync(&mut s, &objects, Vec3::ZERO);
        assert_eq!(s.visibility.capture(s.pages), 1);
        assert_eq!((s.visibility.reused, s.visibility.captured), (0, PAGES));
        assert_eq!(s.visibility.capture(s.pages), 2);
        assert_eq!((s.visibility.reused, s.visibility.captured), (PAGES, 0));

        let far = Vec3::X * 100.;
        assert!(s.camera_changed_selection(far));
        let after = s.directory(far);
        for side in 0..SIDES {
            for slot in 1..MESHES {
                assert_eq!(
                    face(&after, slot, side),
                    (face(&before, slot, side).0, true)
                );
            }
            assert_eq!(
                face(&after, MESHES, side),
                (face(&before, 0, side).0, false)
            );
        }
        assert_eq!(s.visibility.capture(s.pages), 1);
        assert_eq!(
            (s.visibility.reused, s.visibility.captured),
            (PAGES - SIDES, SIDES)
        );
        assert_eq!(s.visibility.evicted, SIDES as u64);
        sync(&mut s, &objects, far);
        assert_eq!(s.visibility.capture(s.pages), 1);
        assert_eq!(s.visibility.retained_after_sync, PAGES as u64);

        // Two publications without an intervening capture must not turn
        // a newly assigned physical slot into a cache hit.
        sync(&mut s, &objects, Vec3::ZERO);
        sync(&mut s, &objects, Vec3::ZERO);
        s.visibility.capture(s.pages);
        assert_eq!(s.visibility.reused, 0);
    }

    #[test]
    fn lumen_surface_cache_rejects_edit_rebase_occluder_and_rigid_reuse() {
        let mut s = Resident::default();
        let mut objects = [tile(0), tile(1)];
        let capture = |s: &mut Resident, objects: &[Instance]| {
            sync(s, objects, Vec3::ZERO);
            s.visibility.capture(s.pages);
            (s.visibility.reused, s.visibility.captured)
        };
        let all = SIDES * 2;
        assert_eq!(capture(&mut s, &objects), (0, all));
        assert_eq!(capture(&mut s, &objects), (all, 0));
        // The first owner did not change, but the second can occlude it.
        objects[1].min.y += 0.25;
        assert_eq!(capture(&mut s, &objects), (0, all));
        objects[1].owner = Owner::Static(RtKey::Street(7));
        assert_eq!(capture(&mut s, &objects), (0, all));
        objects[1].custom += 1;
        assert_eq!(capture(&mut s, &objects), (0, all));
        // Source edits and frame rebases revoke even bit-identical entries.
        for _ in 0..2 {
            assert_eq!(capture(&mut s, &objects), (all, 0));
            assert!(s.invalidate());
            assert_eq!(capture(&mut s, &objects), (0, all));
        }
        s.visibility.sync(&objects, objects.len() + 1, true);
        assert_eq!(s.visibility.capture(all), 0, "unrepresented occluder");
        objects[1].owner = Owner::Rigid { kind: 1, model: 1 };
        assert_eq!(capture(&mut s, &objects), (0, all));
        assert_eq!(capture(&mut s, &objects), (0, all));
    }
}
