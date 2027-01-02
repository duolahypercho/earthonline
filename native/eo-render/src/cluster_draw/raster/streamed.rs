//! Publish a complete camera slot table after a bank changes owner.
//! GPU buffers never move. An immutable CPU snapshot travels with any
//! queued probe so a later upload cannot relabel an earlier pixel.
use super::{Raster, materials, shading::Shading};
use crate::{
    RendererInit,
    cluster_draw::kit::{BANKS, Candidate},
    cluster_geometry::submission::opaque_material,
    scene::ObjectKind,
};
use std::{
    collections::{BTreeMap, BTreeSet},
    sync::{Arc, Mutex},
};

const PER_BANK: usize = crate::cluster_draw::kit::CAMERA_SLOTS;
pub(super) const MAX_SLOTS: usize = BANKS * PER_BANK;

pub(in crate::cluster_draw) struct Streamed {
    pub(super) slots: Mutex<Arc<[[u32; 4]]>>,
    palette: usize,
    categories: Vec<u32>,
    opaque: Vec<bool>,
    // Static cutouts keep their scene rows when opaque stream banks move.
    pub(in crate::cluster_draw) cutout_rows: Vec<u32>,
    pub(in crate::cluster_draw) patch_rows: Vec<[u32; 2]>,
}

fn category(kind: u32) -> u32 {
    if kind == ObjectKind::Kit as u32 {
        7
    } else if kind == ObjectKind::Model as u32 {
        4
    } else {
        0
    }
}

impl Streamed {
    // Never publish a partial table. An unsupported scene still has the
    // viewport counter and all of its ordinary and clustered draws.
    fn index_cutouts(rows: impl Iterator<Item = u32>) -> Vec<u32> {
        let mut unique = BTreeSet::new();
        for row in rows {
            unique.insert(row);
            if unique.len() > crate::cluster_draw::MAX_SAMPLES {
                return Vec::new();
            }
        }
        unique.into_iter().collect()
    }

    // One-based distance from the end of the diagnostic feedback buffer.
    // Zero keeps ordinary objects and unassigned slots out of the table.
    pub(super) fn cutout_offset(&self, row: u32) -> u32 {
        self.cutout_rows.binary_search(&row)
            .map_or(0, |i| (self.cutout_rows.len() - i) as u32)
    }

    pub(super) fn material_offset(&self, row: u32, material: u32) -> u32 {
        let mask = self.cutout_offset(row);
        if mask != 0 { return mask; }
        self.patch_rows.binary_search(&[row, material])
            .map_or(0, |i| 0x8000_0000 | (self.cutout_rows.len() + self.patch_rows.len() - i) as u32)
    }

    pub(super) fn new(slots: &[[u32; 4]], words: &[u32], init: &RendererInit<'_>) -> Self {
        let mut stream = Self::from_slots(slots, words.len(), init.objects, init.materials);
        // Match the same checked material headers consumed by mark_faces.
        // Stream banks cannot introduce a new static height chart.
        stream.patch_rows = Self::patch_index(slots, words, &stream.cutout_rows);
        stream
    }

    fn patch_index(slots: &[[u32; 4]], words: &[u32], masks: &[u32]) -> Vec<[u32; 2]> {
        let mut rows = BTreeSet::new();
        for (slot, header) in slots.iter().zip(words.chunks_exact(4)) {
            if header[3] & 0x8000_0000 == 0 { continue; }
            rows.insert([slot[0], slot[1]]);
            if masks.binary_search(&slot[0]).is_ok() || rows.len() + masks.len() > crate::cluster_draw::MAX_SAMPLES {
                return Vec::new();
            }
        }
        rows.into_iter().collect()
    }

    pub(super) fn from_slots(
        slots: &[[u32; 4]],
        palette: usize,
        objects: &[crate::scene::GpuObject],
        materials: &[crate::authored::GpuMaterial],
    ) -> Self {
        Self {
            slots: Mutex::new(slots.into()),
            patch_rows: Vec::new(),
            cutout_rows: Self::index_cutouts(slots.iter().filter_map(|s| {
                materials[s[1] as usize].uses_uv0_cutout().then_some(s[0])
            })),
            palette,
            categories: slots
                .iter()
                .map(|s| category(objects[s[0] as usize].object_kind()))
                .collect(),
            opaque: (0..materials.len())
                .map(|id| opaque_material(materials, id).unwrap_or(false))
                .collect(),
        }
    }

    pub(in crate::cluster_draw) fn opaque(&self, id: u32) -> bool {
        self.opaque.get(id as usize) == Some(&true)
    }

    pub(in crate::cluster_draw) fn accepts(&self, candidate: &Candidate) -> bool {
        let mesh = &candidate.mesh;
        candidate.materials.len() == mesh.clusters.len()
            && !mesh.clusters.is_empty()
            && candidate
                .materials
                .iter()
                .all(|&m| self.opaque.get(m as usize) == Some(&true))
            && mesh.camera_slots() <= PER_BANK
    }
}

#[test]
fn nanite_patch_index_groups_slots_and_preserves_mask_rows() {
    let slots = [[21, 5, 1, 0], [22, 1, 2, 0], [21, 5, 3, 0], [21, 7, 4, 0]];
    let patch = [8, 1, u32::MAX, 0x8000_0010];
    let headers = [patch, [0; 4], patch, patch].concat();
    assert_eq!(Streamed::patch_index(&slots, &headers, &[22]), [[21,5], [21,7]]);
    assert!(Streamed::patch_index(&slots, &headers, &[21]).is_empty());
}

#[cfg(test)]
#[test]
fn nanite_cutout_owners_share_offsets_and_refuse_a_partial_index() {
    use crate::cluster_draw::MAX_SAMPLES;
    let ids = [73, 73, 12, 18, 73, 18];
    assert_eq!(Streamed::index_cutouts(ids.into_iter()), [12, 18, 73]);
    assert_eq!(Streamed::index_cutouts(0..MAX_SAMPLES as u32).len(), MAX_SAMPLES);
    assert!(Streamed::index_cutouts(0..=MAX_SAMPLES as u32).is_empty());
}

impl crate::cluster_geometry::Cooked {
    pub(in crate::cluster_draw) fn camera_slots(&self) -> usize {
        self.clusters.iter().map(blocks).sum()
    }
}

fn counts(c: &super::Cluster) -> [u32; 2] {
    [
        c.coarse_count / 3,
        if c.children == 0 { c.fine_count / 3 } else { 0 },
    ]
}

fn blocks(c: &super::Cluster) -> usize {
    let [a, b] = counts(c);
    a.max(b).div_ceil(128) as usize
}

impl Raster {
    pub(in crate::cluster_draw) fn reserve_cutout_bytes(&mut self, available: u64) -> u64 {
        let Some(streamed) = &mut self.streamed else { return 0 };
        let bytes = 4 * streamed.cutout_rows.len() as u64;
        if bytes > available {
            streamed.cutout_rows.clear();
            streamed.patch_rows.clear();
            return 0;
        }
        let patch_bytes = 4 * streamed.patch_rows.len() as u64;
        if patch_bytes > available - bytes {
            streamed.patch_rows.clear();
            return bytes;
        }
        bytes + patch_bytes
    }

    pub(in crate::cluster_draw) fn disable_streamed(&mut self) {
        self.streamed = None;
    }

    pub(in crate::cluster_draw) fn dynamic(&self) -> Option<&Streamed> {
        self.streamed.as_ref()
    }

    pub(in crate::cluster_draw) fn publish<'a>(
        &self,
        queue: &wgpu::Queue,
        shading: &Shading,
        static_clusters: usize,
        bank_clusters: usize,
        active: impl Iterator<Item = (usize, u32, &'a Candidate)>,
    ) {
        let Some(streamed) = &self.streamed else {
            return;
        };
        let mut table = vec![u32::MAX; BANKS * bank_clusters];
        let first = self.slots.len();
        let mut slots = self.slots.to_vec();
        let mut kinds = streamed.categories.clone();
        let mut headers = Vec::new();
        let mut palette = Vec::new();
        for (bank, id, candidate) in active {
            for (i, (c, &m)) in candidate
                .mesh
                .clusters
                .iter()
                .zip(&candidate.materials)
                .enumerate()
            {
                let at = bank * bank_clusters + i;
                table[at] = slots.len() as u32;
                for block in 0..blocks(c) {
                    let skip = (block * 128) as u32;
                    let [coarse, fine] = counts(c).map(|n| n.saturating_sub(skip).min(128));
                    let encode = |n| materials::single(0, n).unwrap_or(u32::MAX);
                    headers.push([
                        (streamed.palette + palette.len()) as u32,
                        encode(coarse),
                        encode(fine),
                        fine,
                    ]);
                    palette.push(m);
                    slots.push([id, m, (static_clusters + at) as u32, skip]);
                    kinds.push(category(candidate.kind as u32));
                }
            }
        }
        let write = |target: &wgpu::Buffer, word: usize, data: &[u32]| {
            if !data.is_empty() {
                queue.write_buffer(target, word as u64 * 4, bytemuck::cast_slice(data));
            }
        };
        write(&self.commands, static_clusters, &table);
        write(&self.records, 4 * first, slots[first..].as_flattened());
        write(&self.material_words, 4 * first, headers.as_flattened());
        write(&self.material_words, streamed.palette, &palette);
        let mut ranges = BTreeMap::new();
        for slot in &slots {
            *ranges.entry(slot[0]).or_insert(0u32) += 128;
        }
        let mut cursor = shading.ownership.object_count + 2;
        for n in ranges.values_mut() {
            let size = *n;
            *n = cursor;
            cursor += size;
        }
        let mut seen = BTreeSet::new();
        let mut groups = slots
            .iter()
            .zip(kinds)
            .map(|(slot, kind)| {
                let id = slot[0];
                [id, kind | (u32::from(seen.insert(id)) << 8), ranges[&id], streamed.material_offset(id, slot[1])]
            })
            .collect::<Vec<_>>();
        // The final start_ranges workgroup can cover the preceding
        // owner's tail. Clear its unused lanes before any indirect draw.
        groups.resize(
            slots.len().next_multiple_of(64).min(first + MAX_SLOTS),
            [0; 4],
        );
        shading.publish(queue, &groups);
        *streamed.slots.lock().unwrap() = slots.into();
    }
}
