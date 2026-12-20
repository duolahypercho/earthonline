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
    pub(super) fn new(slots: &[[u32; 4]], palette: usize, init: &RendererInit<'_>) -> Self {
        Self {
            slots: Mutex::new(slots.into()),
            palette,
            categories: slots
                .iter()
                .map(|s| category(init.objects[s[0] as usize].object_kind()))
                .collect(),
            opaque: (0..init.materials.len())
                .map(|id| opaque_material(init.materials, id).unwrap_or(false))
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
                [id, kind | (u32::from(seen.insert(id)) << 8), ranges[&id], 0]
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
