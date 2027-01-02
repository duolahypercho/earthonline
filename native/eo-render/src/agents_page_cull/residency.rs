//! Exact opaque skin and rigid indices. The ordinary source prefix stays available to
//! unsupported poses, missing pages, hero morphs and traced geometry. Paged
//! draws address the same weighted vertices with the same signed base. The
//! pose changes independently of this immutable per-library page catalogue.
use super::{LIVE, Skins};
use crate::cluster_geometry::{
    MISSING, PAGE_INDICES, Residency, nanite_pages::streaming::Streaming,
};
use serde_json::{Value, json};

// Existing camera counters, then the eight pairs of virtual sun counters.
// Each mesh appends a (reverse begin, end, hits, misses) row for each view
// class. The rest is the published section and page table. See pa_geometry.
pub(crate) const COUNTERS: usize = 32;
const ROW: usize = 8;
const VIEW: usize = 4;

struct Section {
    // A section belongs to one mesh of one immutable library. A live rig
    // and its baked source may alias indices, never pages or pose ownership.
    rig: Option<[u32; 3]>,
    first: u32,
    count: u32,
    base: i32,
    page: usize,
}

/// Immutable translation for the submitted camera list. Never resolve a
/// delayed readback using a newer frame's physical slot assignments.
pub(crate) struct PageMap {
    pub(crate) generation: u32,
    prefix: u32,
    slots: Vec<u32>,
    first_page: Vec<Option<usize>>,
}

impl PageMap {
    pub(crate) fn offset(&self, mesh: usize, first: u32, count: u32) -> Option<u32> {
        let physical = first.checked_sub(self.prefix)? as usize;
        let slot = physical / PAGE_INDICES;
        let page = *self.slots.get(slot)?;
        let relative = (page as usize).checked_sub((*self.first_page.get(mesh)?)?)?;
        let end = physical.checked_add(count.checked_sub(1)? as usize)? / PAGE_INDICES;
        for (j, &id) in self.slots.get(slot..=end)?.iter().enumerate() {
            if id == MISSING || page.checked_add(j as u32)? != id {
                return None;
            }
        }
        let offset = relative.checked_mul(PAGE_INDICES)?.checked_add(physical % PAGE_INDICES)?;
        u32::try_from(offset).ok()
    }
}

pub(crate) struct Pool {
    sections: Vec<Option<Section>>,
    pages: Vec<Box<[u32]>>,
    stream: Streaming,
    table: Residency,
    // The scheduler chooses the resident set. Physical publication puts
    // adjacent logical pages next to one another for one indexed command.
    published: Vec<u32>,
    prefix: u32,
    serial: u64,
    installed_after: u64,
    generation: u32,
    uploads: u64,
    evictions: u64,
    moves: u64,
}

impl Pool {
    pub(super) fn new(
        skins: &Skins<'_>,
        headers: &[[u32; 2]],
        limit: u64,
        slots: impl FnOnce(usize, &Streaming) -> usize,
    ) -> Option<Self> {
        if headers.len() != skins.meshes.len().checked_mul(3)? {
            return None;
        }
        let sections: Vec<_> = skins
            .meshes
            .iter()
            .zip(headers.chunks_exact(3))
            .map(|(mesh, h)| {
                let [first, count] = h[0];
                // Only a complete, validated animation sweep can publish a header.
                if h[2][0] & !LIVE == 0
                    || first != mesh.first_index
                    || count != mesh.index_count
                    || h[1][0] != mesh.base_vertex as u32
                    || count == 0
                    || count % 3 != 0
                    || !(1..=256).contains(&mesh.pad[1])
                    || mesh.pad[2] != u32::from(h[2][0] & LIVE != 0)
                {
                    return None;
                }
                Some((first, count, mesh.base_vertex, Some(mesh.pad)))
            })
            .collect();
        Self::build(skins.indices, skins.indices.len(), sections, limit, slots)
    }

    /// An immutable prop library can already have a streamed grove tail.
    /// Reserve the entire preceding arena without copying that tail.
    pub(crate) fn rigid(
        indices: &[u32],
        prefix: usize,
        ranges: &[Option<(u32, u32, i32)>],
        limit: u64,
        slots: impl FnOnce(usize, &Streaming) -> usize,
    ) -> Option<Self> {
        let sections = ranges
            .iter()
            .map(|r| r.map(|(a, n, b)| (a, n, b, None)))
            .collect();
        Self::build(indices, prefix, sections, limit, slots)
    }

    fn build(
        indices: &[u32],
        prefix: usize,
        ranges: Vec<Option<(u32, u32, i32, Option<[u32; 3]>)>>,
        limit: u64,
        slots: impl FnOnce(usize, &Streaming) -> usize,
    ) -> Option<Self> {
        if prefix < indices.len() {
            return None;
        }
        let prefix = u32::try_from(prefix).ok()?;
        let capacity = (limit / 4)
            .min(u64::from(u32::MAX))
            .checked_sub(u64::from(prefix))? as usize
            / PAGE_INDICES;
        if capacity == 0 {
            return None;
        }
        let mut pages = Vec::new();
        let sections: Vec<_> = ranges
            .into_iter()
            .map(|range| {
                let (first, count, base, rig) = range?;
                if count == 0 || count % 3 != 0 {
                    return None;
                }
                let words = indices.get(first as usize..first.checked_add(count)? as usize)?;
                let page = pages.len();
                pages.extend(words.chunks(PAGE_INDICES).map(Box::<[u32]>::from));
                Some(Section {
                    rig,
                    first,
                    count,
                    base,
                    page,
                })
            })
            .collect();
        if pages.is_empty() {
            return None;
        }
        let stream = Streaming::new(pages.len(), [])?;
        let capacity = slots(capacity.min(pages.len()), &stream)
            .min(capacity)
            .min(pages.len());
        let words = COUNTERS + (ROW + 1) * sections.len() + pages.len() + 2;
        if capacity == 0 || words as u64 * 4 > limit {
            return None;
        }
        Some(Self {
            sections,
            table: Residency::new(pages.len(), capacity),
            stream,
            pages,
            published: vec![MISSING; capacity],
            prefix,
            serial: 0,
            installed_after: 0,
            generation: 0,
            uploads: 0,
            evictions: 0,
            moves: 0,
        })
    }

    pub(crate) fn index_bytes(&self) -> u64 {
        (self.prefix as u64 + (self.published.len() * PAGE_INDICES) as u64) * 4
    }

    pub(crate) fn request_words(&self) -> usize {
        self.sections.len() * ROW
    }

    fn table_offset(&self) -> usize {
        COUNTERS + self.request_words()
    }

    fn index(&self, slot: usize) -> u32 {
        self.prefix + (slot * PAGE_INDICES) as u32
    }

    fn mapping(&self) -> Vec<u32> {
        let start = self.table_offset() + self.sections.len();
        let mut addresses: Vec<u32> = self
            .sections
            .iter()
            .map(|s| s.as_ref().map_or(0, |s| (start + s.page) as u32))
            .collect();
        addresses.resize(self.sections.len() + self.pages.len(), 0);
        for (slot, &page) in self.published.iter().enumerate() {
            if page != MISSING {
                addresses[self.sections.len() + page as usize] = self.index(slot);
            }
        }
        addresses.extend([PAGE_INDICES as u32, self.generation]);
        addresses
    }

    pub(crate) fn initial_words(&self) -> Vec<u32> {
        let mut words = vec![0; self.table_offset()];
        words.extend(self.mapping());
        words
    }

    // Protect complete camera runs before requests only needed by the sun.
    // An over-budget union keeps the existing command, including when the
    // first page of that command is still resident from another view.
    fn demand(&self, words: &[u32]) -> Vec<u32> {
        let mut requests = Vec::new();
        let mut seen = vec![false; self.pages.len()];
        // A visible live rig may need most of the pool. It must not
        // starve behind baked meshes registered earlier in the library.
        for (channel, live) in [(0, 1), (0, 0), (VIEW, 1), (VIEW, 0)] {
            for (s, row) in self.sections.iter().zip(words.chunks_exact(ROW)) {
                let Some(section) = s else {
                    continue;
                };
                if section.rig.map_or(0, |r| r[2]) != live {
                    continue;
                }
                let Some(begin) = section.count.checked_sub(row[channel]) else {
                    continue;
                };
                let end = row[channel + 1];
                if begin >= end || end > section.count || begin % 3 != 0 || end % 3 != 0 {
                    continue;
                }
                let range = section.page + begin as usize / PAGE_INDICES
                    ..section.page + (end as usize).div_ceil(PAGE_INDICES);
                let need = seen[range.clone()].iter().filter(|&&x| !x).count();
                if requests.len() + need > self.published.len() {
                    continue;
                }
                for page in range {
                    if !std::mem::replace(&mut seen[page], true) {
                        requests.push(page as u32);
                    }
                }
            }
        }
        requests
    }

    fn install(&mut self, serial: u64, words: &[u32], mut write: impl FnMut(u32, &[u32])) -> bool {
        if serial <= self.serial || words.len() != self.request_words() {
            return false;
        }
        self.serial = serial;
        let requests = self.demand(words);
        if requests.is_empty() {
            return false;
        }
        let priority = vec![1; self.pages.len()];
        let updates =
            self.stream
                .update(&mut self.table, &requests, &priority, self.published.len());
        if updates.is_empty() {
            return false;
        }
        let mut next = self
            .table
            .slots()
            .iter()
            .enumerate()
            .filter_map(|(page, &slot)| (slot != MISSING).then_some(page as u32));
        let mut writes = 0u64;
        for slot in 0..self.published.len() {
            let page = next.next().unwrap_or(MISSING);
            let previous = self.published[slot];
            if previous == page {
                continue;
            }
            if previous != MISSING && self.table.slots()[previous as usize] == MISSING {
                self.evictions += 1;
            }
            if page != MISSING {
                write(self.index(slot), &self.pages[page as usize]);
                writes += 1;
            }
            self.published[slot] = page;
        }
        self.installed_after = serial;
        self.uploads += updates.len() as u64;
        self.moves += writes - updates.len() as u64;
        self.generation = self.generation.wrapping_add(1).max(1);
        true
    }

    pub(crate) fn update(
        &mut self,
        queue: &wgpu::Queue,
        indices: &wgpu::Buffer,
        counts: &wgpu::Buffer,
        serial: u64,
        words: &[u32],
    ) {
        if indices.size() != self.index_bytes() {
            return;
        }
        if self.install(serial, words, |first, slice| {
            queue.write_buffer(indices, u64::from(first) * 4, bytemuck::cast_slice(slice));
        }) {
            // The queue sees all payloads before any new address, in time
            // for both early and late camera culling in the coming frame.
            queue.write_buffer(
                counts,
                self.table_offset() as u64 * 4,
                bytemuck::cast_slice(&self.mapping()),
            );
        }
    }

    pub(crate) fn page_map(&self) -> PageMap {
        PageMap {
            generation: self.generation,
            prefix: self.prefix,
            slots: self.published.clone(),
            first_page: self.sections.iter().map(|s| s.as_ref().map(|s| s.page)).collect(),
        }
    }

    pub(crate) fn status(&self) -> Value {
        json!({
            "pages":self.pages.len(), "capacity":self.published.len(),
            "resident":self.published.iter().filter(|&&p|p != MISSING).count(),
            "installed_after":self.installed_after, "generation":self.generation,
            "uploaded":self.uploads, "evicted":self.evictions, "relocated":self.moves,
            "scope":"Opaque skin indices from the loaded library. Shared weighted vertices, fallback and ray inputs stay resident.",
        })
    }

    pub(crate) fn sample(&self, words: &[u32]) -> Value {
        let views = |channel: usize| {
            let mut resident = 0;
            let mut misses = 0;
            let mut witness = None;
            let mut live_resident = 0;
            let mut live_misses = 0;
            for (mesh, (s, row)) in self
                .sections
                .iter()
                .zip(words[10..].chunks_exact(ROW))
                .enumerate()
            {
                let Some(s) = s else {
                    continue;
                };
                let hits = row[channel + 2];
                resident += hits;
                misses += row[channel + 3];
                if s.rig.is_some_and(|r| r[2] == 1) {
                    live_resident += hits;
                    live_misses += row[channel + 3];
                }
                if hits != 0 && (witness.is_none() || s.rig.is_some_and(|r| r[2] == 1)) {
                    witness = Some(json!({"mesh":mesh, "rig":s.rig,
                        "first_index":s.first, "index_count":s.count, "base_vertex":s.base}));
                }
            }
            json!({"resident_commands":resident, "missing_commands":misses,
                "live_resident_commands":live_resident, "live_missing_commands":live_misses, "witness":witness})
        };
        json!({"generation":words[7], "unsupported_camera":words[8], "unsupported_sun":words[9],
            "camera":views(0), "sun":views(VIEW)})
    }
}

#[test]
fn skeletal_clip_resolves_only_contiguous_pages_from_the_submission_generation() {
    let stride = PAGE_INDICES as u32;
    let map = PageMap { generation: 7, prefix: 120, slots: vec![3,4,6,MISSING], first_page: vec![Some(3),None] };
    assert_eq!(map.offset(0,120+stride-1,3),Some(stride-1));
    assert_eq!(map.offset(0,120+2*stride-1,3),None);
    assert_eq!(map.offset(0,120+3*stride,3),None);
    assert_eq!(map.offset(1,120,3),None);
    assert_eq!(map.offset(0,119,3),None);
    assert_eq!(map.offset(0,120,0),None);
}

#[cfg(test)]
#[path = "residency/tests.rs"]
mod tests;
