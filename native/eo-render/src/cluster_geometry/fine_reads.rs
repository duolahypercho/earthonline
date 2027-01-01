//! Cold static fine pages share the validated cook file. The worker reconstructs
//! the GPU copy (including any post-coding split) by replaying source slices.
//! The render thread never waits on a seek, decode, channel or worker join.
use super::{Cluster, MISSING, PAGE_INDICES, disk_pages, nanite_pages::triangles};
use sha2::{Digest, Sha256};
use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::PathBuf;
use std::sync::mpsc::{self, Receiver, SyncSender};
use std::time::Instant;

#[derive(Default, Debug)]
pub(crate) struct Index {
    pub path: Option<PathBuf>,
    pub ranges: Vec<std::ops::Range<usize>>,
}

struct Part {
    page: u32,
    first: u16,
    words: u16,
    code: bool,
}

struct Page {
    parts: Vec<Part>,
    digest: [u8; 32],
}

impl Page {
    fn read(
        &self,
        file: &mut File,
        index: &Index,
        physical: bool,
        read_bytes: &mut u64,
    ) -> Option<Vec<u32>> {
        let mut result = Vec::new();
        let mut current = MISSING;
        let mut decoded = Vec::new();
        for part in &self.parts {
            if current != part.page {
                let span = index.ranges.get(part.page as usize)?;
                if span.len() > PAGE_INDICES * 4 + 10 {
                    return None;
                }
                file.seek(SeekFrom::Start(span.start as u64)).ok()?;
                let mut bytes = vec![0; span.len()];
                file.read_exact(&mut bytes).ok()?;
                *read_bytes += bytes.len() as u64;
                let mut frame = bytes.as_slice();
                decoded = disk_pages::read(&mut frame, PAGE_INDICES)?;
                // Stream directories describe one whole physical frame.
                // Legacy recipes intentionally select a subrange instead.
                if !frame.is_empty() || (physical && decoded.len() != usize::from(part.words)) {
                    return None;
                }
                current = part.page;
            }
            let first = usize::from(part.first);
            let words = decoded.get(first..first + usize::from(part.words))?;
            if part.code {
                result.extend(triangles::encode_for_page(words)?);
            } else {
                result.extend_from_slice(words);
            }
            if result.len() > PAGE_INDICES {
                return None;
            }
        }
        let digest: [u8; 32] = Sha256::digest(bytemuck::cast_slice(&result)).into();
        (digest == self.digest).then_some(result)
    }
}

// Exact pieces compress to face offsets during the cook. Only coarse
// simplifications may need triangle coding on the worker.
fn recipes(original: &[Cluster], packed: &[Cluster], pages: &[Vec<u32>]) -> Option<Vec<Page>> {
    if original.len() != packed.len() {
        return None;
    }
    let mut pieces = Vec::with_capacity(original.len());
    for (old, new) in original.iter().zip(packed) {
        if old.parent != 0 {
            let p = old.parent as usize - 1;
            let previous = (new.coarse_first >> 30) & 1;
            let page = packed.get(p)?.page.checked_sub(previous)?;
            let first = new.coarse_first & 0x3fff_ffff;
            pieces.push((
                page,
                first,
                Part {
                    page: original.get(p)?.page,
                    first: old.coarse_first.try_into().ok()?,
                    words: (if old.page == MISSING {
                        old.coarse_count / 3
                    } else {
                        old.coarse_count
                    })
                    .try_into()
                    .ok()?,
                    code: new.coarse_first >> 31 != 0,
                },
            ));
        }
        if old.children == 0 && old.page != MISSING {
            pieces.push((
                new.page,
                new.fine_first,
                Part {
                    page: old.page,
                    first: old.fine_first.try_into().ok()?,
                    words: (old.fine_count / 3).try_into().ok()?,
                    code: false,
                },
            ));
        }
    }
    let mut out: Vec<_> = pages
        .iter()
        .map(|page| Page {
            parts: Vec::new(),
            digest: Sha256::digest(bytemuck::cast_slice(page)).into(),
        })
        .collect();
    pieces.sort_unstable_by_key(|p| (p.0, p.1));
    for (id, _, part) in pieces {
        out.get_mut(id as usize)?.parts.push(part);
    }
    out.iter().all(|p| !p.parts.is_empty()).then_some(out)
}

#[derive(Clone, Copy, Default, Debug)]
pub struct ReadStats {
    pub active: bool,
    pub directory_bytes: u64,
    pub stored_root_bytes: u64,
    pub strip_roots: bool,
    pub stored_page_bytes: u64,
    pub strip_pages: usize,
    pub raw_pages: usize,
    pub frame_bytes_read: u64,
    pub verified_bytes: u64,
    pub queue_limit: usize,
    pub retries: u64,
    pub recovered: u64,
    pub degraded_pages: usize,
    pub uploaded_pages: u64,
    pub upload_limit: usize,
    pub peak_uploads_per_update: usize,
    pub fallback: Option<&'static str>,
    pub depth: usize,
    pub peak_depth: usize,
    pub misses: u64,
    pub waiting_frames: u64,
    pub stale: u64,
    pub failures: u64,
    pub completed: u64,
    pub max_read_us: u64,
    pub max_schedule_us: u64,
}

type Job = (u64, u32);
type Reply = (Job, Option<Vec<u32>>, u64, u64);

#[derive(Debug)]
pub(crate) struct Reader {
    jobs: SyncSender<Job>,
    results: Receiver<Reply>,
    capacity: usize,
    pages: usize,
    generation: u64,
    pending: HashSet<Job>,
    ready: HashMap<u32, Vec<u32>>,
    wanted: HashSet<u32>,
    failed: HashMap<u32, u64>,
    tick: u64,
    missed: bool,
    stats: ReadStats,
}

impl Reader {
    pub(crate) fn start(
        index: Index,
        original: &[Cluster],
        packed: &[Cluster],
        pages: &[Vec<u32>],
        slots: usize,
        budget: usize,
    ) -> Option<Self> {
        // Small working sets and uncacheable meshes keep the in-memory path.
        if pages.len() <= slots || slots == 0 || budget == 0 {
            return None;
        }
        let file = File::open(index.path.as_ref()?).ok()?;
        let plan = recipes(original, packed, pages)?;
        Self::spawn(index, file, plan, slots.min(budget.saturating_mul(2)), 0)
    }

    /// The physical cache already contains final GPU words. A seek and one
    /// checked disk frame produce the entire page without a source replay.
    pub(super) fn physical(
        index: Index,
        file: File,
        frames: &[(u16, [u8; 32])],
        directory_bytes: u64,
        stored_root_bytes: u64,
        strip_roots: bool,
    ) -> Option<Self> {
        if index.ranges.len() != frames.len() {
            return None;
        }
        let stored_page_bytes = index.ranges.iter().map(|span| span.len() as u64).sum();
        let strip_pages = index
            .ranges
            .iter()
            .zip(frames)
            .filter(|(span, (words, _))| span.len() < 10 + usize::from(*words) * 4)
            .count();
        let plan = frames
            .iter()
            .enumerate()
            .map(|(id, &(words, digest))| Page {
                parts: vec![Part {
                    page: id as u32,
                    first: 0,
                    words,
                    code: false,
                }],
                digest,
            })
            .collect();
        let mut reader = Self::spawn(
            index,
            file,
            plan,
            frames.len().min(crate::cluster_draw::arena::SLOTS),
            directory_bytes,
        )?;
        reader.stats.stored_root_bytes = stored_root_bytes;
        reader.stats.strip_roots = strip_roots;
        reader.stats.stored_page_bytes = stored_page_bytes;
        reader.stats.strip_pages = strip_pages;
        reader.stats.raw_pages = frames.len() - strip_pages;
        Some(reader)
    }

    pub(crate) fn configure(&mut self, slots: usize, budget: usize) -> ReadStats {
        self.capacity = self.capacity.min(slots).min(budget.saturating_mul(2));
        self.stats.queue_limit = self.capacity;
        self.stats.upload_limit = budget;
        if self.capacity == 0 {
            self.stats.active = false;
            self.stats.fallback = Some("no upload slots or budget");
        }
        self.stats
    }

    fn spawn(
        index: Index,
        mut file: File,
        plan: Vec<Page>,
        capacity: usize,
        directory_bytes: u64,
    ) -> Option<Self> {
        let pages = plan.len();
        if pages == 0 || capacity == 0 {
            return None;
        }
        let (jobs, input) = mpsc::sync_channel::<Job>(capacity);
        let (output, results) = mpsc::sync_channel(capacity);
        std::thread::Builder::new()
            .name("nanite-fine-read".into())
            .spawn(move || {
                while let Ok(job) = input.recv() {
                    let start = Instant::now();
                    let page = &plan[job.1 as usize];
                    let mut read_bytes = 0;
                    let physical = directory_bytes != 0;
                    let words = page
                        .read(&mut file, &index, physical, &mut read_bytes)
                        .or_else(|| {
                            // A repair can replace the file atomically. Keep this
                            // draw's immutable ranges and digest across the reopen.
                            file = File::open(index.path.as_ref()?).ok()?;
                            page.read(&mut file, &index, physical, &mut read_bytes)
                        });
                    if words.is_none()
                        && directory_bytes != 0
                        && let Some(path) = &index.path
                    {
                        // Do not delete a concurrent writer's cache. A failed
                        // page forces the next open to rebuild the stream.
                        let _ = std::fs::write(path.with_extension("repair"), []);
                    }
                    if output
                        .send((job, words, start.elapsed().as_micros() as u64, read_bytes))
                        .is_err()
                    {
                        break;
                    }
                }
            })
            .ok()?;
        Some(Self {
            jobs,
            results,
            capacity,
            pages,
            generation: 0,
            pending: HashSet::new(),
            ready: HashMap::new(),
            wanted: HashSet::new(),
            failed: HashMap::new(),
            tick: 0,
            missed: false,
            stats: ReadStats {
                active: true,
                queue_limit: capacity,
                directory_bytes,
                ..Default::default()
            },
        })
    }

    pub(crate) fn retire(&mut self) -> ReadStats {
        self.generation += 1;
        self.stats.stale += self.ready.len() as u64;
        self.ready.clear();
        self.stats.depth = self.pending.len();
        self.stats
    }

    fn receive(&mut self, (job, words, us, read_bytes): Reply) {
        self.stats.frame_bytes_read += read_bytes;
        if let Some(data) = &words {
            self.stats.verified_bytes += data.len() as u64 * 4;
        }
        self.pending.remove(&job);
        self.stats.max_read_us = self.stats.max_read_us.max(us);
        if job.0 != self.generation {
            self.stats.stale += 1;
        } else if let Some(words) = words {
            if self.failed.remove(&job.1).is_some() {
                self.stats.recovered += 1;
            }
            self.ready.insert(job.1, words);
            self.stats.completed += 1;
        } else {
            // Retry only when demanded, after a bounded feedback interval.
            // Until a complete verified reply arrives the parent owns the cut.
            self.failed.insert(job.1, self.tick.saturating_add(8));
            self.stats.failures += 1;
        }
    }

    pub(crate) fn begin(&mut self) {
        self.tick = self.tick.saturating_add(1);
        self.missed = false;
        self.wanted.clear();
        while let Ok(reply) = self.results.try_recv() {
            self.receive(reply);
        }
    }

    /// Called by the normal parent-first priority walk, before assigning a
    /// slot. Kit banks are already in memory and keep their generation checks.
    pub(crate) fn available(&mut self, page: u32) -> bool {
        if page as usize >= self.pages {
            return true;
        }
        if self.ready.contains_key(&page) {
            self.wanted.insert(page);
            return true;
        }
        self.missed = true;
        self.stats.misses += 1;
        let job = (self.generation, page);
        if self
            .failed
            .get(&page)
            .is_some_and(|&after| self.tick < after)
            || self.pending.contains(&job)
        {
            return false;
        }
        if self.pending.len() + self.ready.len() == self.capacity {
            // Full upload batches retain unvisited completions. A stale
            // completion must not block this higher-ranked read forever.
            // Earlier selections still need their data until take().
            let Some(id) = self
                .ready
                .keys()
                .copied()
                .filter(|id| !self.wanted.contains(id))
                .max()
            else {
                return false;
            };
            self.ready.remove(&id);
            self.stats.stale += 1;
        }
        if self.jobs.try_send(job).is_ok() {
            self.stats.retries += u64::from(self.failed.contains_key(&page));
            self.pending.insert(job);
        }
        false
    }

    pub(crate) fn take(&mut self, page: u32) -> Option<Vec<u32>> {
        self.ready.remove(&page)
    }

    pub(crate) fn finish(&mut self, start: Instant, uploaded: usize, full: bool) -> ReadStats {
        self.stats.uploaded_pages += uploaded as u64;
        self.stats.peak_uploads_per_update = self.stats.peak_uploads_per_update.max(uploaded);
        self.stats.degraded_pages = self.failed.len();
        let count = self.ready.len();
        if !full {
            self.ready.retain(|id, _| self.wanted.contains(id));
        }
        self.stats.stale += (count - self.ready.len()) as u64;
        self.stats.depth = self.pending.len() + self.ready.len();
        self.stats.peak_depth = self.stats.peak_depth.max(self.stats.depth);
        self.stats.max_schedule_us = self
            .stats
            .max_schedule_us
            .max(start.elapsed().as_micros() as u64);
        if self.missed && uploaded == 0 {
            self.stats.waiting_frames += 1;
        }
        self.stats
    }
}

#[cfg(test)]
pub(crate) use tests::drain as drain_for_test;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cluster_geometry::{Residency, nanite_pages::streaming::Streaming};
    use bytemuck::Zeroable;
    use std::time::Duration;

    pub(crate) fn drain(reader: &mut Reader) {
        // Only the test waits. Production consumes completed messages with try_recv.
        while !reader.pending.is_empty() {
            let reply = reader.results.recv_timeout(Duration::from_secs(3)).unwrap();
            reader.receive(reply);
        }
    }

    fn fixture(name: &str) -> (PathBuf, Index, Vec<Cluster>, Vec<Vec<u32>>) {
        let path =
            std::env::temp_dir().join(format!("eo-nanite-{name}-{}.tmp", std::process::id()));
        let mut index = Index {
            path: Some(path.clone()),
            ..Index::default()
        };
        let mut bytes = Vec::new();
        let mut pages = Vec::new();
        let mut nodes = Vec::new();
        for page in 0..5 {
            let data: Vec<_> = (0..128).map(|j| 3 * (page * 128 + j)).collect();
            let start = bytes.len();
            disk_pages::write(&mut bytes, &data);
            index.ranges.push(start..bytes.len());
            pages.push(data);
            nodes.push(Cluster {
                page,
                fine_count: 384,
                ..Cluster::zeroed()
            });
        }
        std::fs::write(&path, bytes).unwrap();
        (path, index, nodes, pages)
    }

    #[test]
    fn nanite_async_priority_recovers_one_slot_and_keeps_ties_stable() {
        let (path, index, nodes, pages) = fixture("priority");
        let mut reader = Reader::start(index, &nodes, &nodes, &pages, 1, 1).unwrap();
        let manager = Streaming::new(5, []).unwrap();
        let mut table = Residency::new(6, 1);
        let mut frame = |reader: &mut Reader, static_id: u32, static_rank: u32, kit_rank: u32| {
            let start = Instant::now();
            reader.begin();
            let mut priority = [0; 6];
            priority[static_id as usize] = static_rank;
            priority[5] = kit_rank;
            let uploads =
                manager.update_available(&mut table, &[5, static_id], &priority, 1, |p| {
                    reader.available(p)
                });
            assert!(uploads.len() <= 1);
            let uploaded = uploads.first().map(|u| u.page);
            let mut count = 0;
            if let Some(page) = uploaded
                && page < 5
            {
                assert_eq!(reader.take(page).unwrap(), pages[page as usize]);
                count = 1;
            }
            assert!(reader.finish(start, count, uploaded.is_some()).depth <= 1);
            (
                uploaded,
                table.slots().iter().position(|&slot| slot == 0).unwrap(),
            )
        };
        // The memory-backed kit immediately uses the one free slot. Both
        // requests remain visible when the higher-priority read completes.
        assert_eq!(frame(&mut reader, 0, 9, 1), (Some(5), 5));
        drain(&mut reader);
        assert_eq!(frame(&mut reader, 0, 9, 1), (Some(0), 0));
        for _ in 0..8 {
            assert_eq!(frame(&mut reader, 0, 9, 1), (None, 0));
            assert_eq!(frame(&mut reader, 0, 9, 9), (None, 0));
        }
        // Start another read, then change direction before it can publish.
        // A full kit upload leaves that obsolete completion in the queue.
        assert_eq!(frame(&mut reader, 1, 7, 6), (Some(5), 5));
        drain(&mut reader);
        assert_eq!(frame(&mut reader, 2, 7, 6), (None, 5));
        assert_eq!(reader.pending.len(), 1);
        drain(&mut reader);
        assert_eq!(frame(&mut reader, 2, 7, 6), (Some(2), 2));
        assert_eq!(reader.stats.stale, 1);
        assert_eq!(reader.stats.completed, 3);
        assert_eq!(reader.stats.depth, 0);
        drop(reader);
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn nanite_async_flight_bounds_queue_rejects_stale_and_reinstalls_parents() {
        let (path, mut index, nodes, pages) = fixture("flight");
        // A valid but incorrect frame must also fail the physical-page digest.
        index.ranges[4] = index.ranges[0].clone();
        let mut reader = Reader::start(index, &nodes, &nodes, &pages, 2, 1).unwrap();
        let manager = Streaming::new(5, [(1, 0)]).unwrap();
        let mut table = Residency::new(5, 2);
        let mut frame = |reader: &mut Reader, requests: &[u32], expected: Option<u32>| {
            let start = Instant::now();
            reader.begin();
            let uploads =
                manager.update_available(&mut table, requests, &[1; 5], 1, |p| reader.available(p));
            assert_eq!(
                uploads.iter().map(|u| u.page).collect::<Vec<_>>(),
                expected.into_iter().collect::<Vec<_>>()
            );
            for upload in &uploads {
                assert_eq!(
                    reader.take(upload.page).unwrap(),
                    pages[upload.page as usize]
                );
            }
            let stats = reader.finish(start, uploads.len(), uploads.len() == 1);
            assert!(stats.depth <= 2);
            assert!(table.slots()[1] == MISSING || table.slots()[0] != MISSING);
        };
        frame(&mut reader, &[1, 2, 3], None);
        assert_eq!(reader.stats.peak_depth, 2);
        drain(&mut reader);
        frame(&mut reader, &[1, 2], Some(0));
        frame(&mut reader, &[1], None);
        drain(&mut reader);
        frame(&mut reader, &[1], Some(1));
        frame(&mut reader, &[3], None);
        reader.retire();
        drain(&mut reader);
        assert_eq!(reader.stats.stale, 2); // superseded page 2 and retired generation
        frame(&mut reader, &[4], None);
        drain(&mut reader);
        assert_eq!(reader.stats.failures, 1);
        frame(&mut reader, &[4], None);
        assert!(reader.pending.is_empty());
        for (request, page) in [(3, 3), (2, 2), (1, 0), (1, 1)] {
            frame(&mut reader, &[request], None);
            drain(&mut reader);
            frame(&mut reader, &[request], Some(page));
        }
        assert_eq!(reader.stats.waiting_frames, 9);
        assert_eq!(reader.stats.completed, 7);
        assert_eq!(reader.stats.depth, 0);
        eprintln!("two slots, one upload/frame, {:?}", reader.stats);
        drop(reader);
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn nanite_async_recipes_replay_split_and_compressed_blocks() {
        let mut raw = Vec::new();
        for i in 0..64 {
            raw.extend([i, i + 1, i + 2]);
        }
        let code = triangles::encode_for_page(&raw).unwrap();
        let coarse = raw.len() as u32;
        raw.extend([42, 45, 48]);
        let mut bytes = Vec::new();
        disk_pages::write(&mut bytes, &raw);
        let path =
            std::env::temp_dir().join(format!("eo-nanite-recipe-{}.tmp", std::process::id()));
        std::fs::write(&path, &bytes).unwrap();
        let mut file = File::open(&path).unwrap();
        let index = Index {
            path: Some(path.clone()),
            ranges: vec![0..bytes.len()],
        };
        let mut original = [
            Cluster {
                parent: 3,
                coarse_count: coarse,
                page: 0,
                children: 1,
                ..Cluster::zeroed()
            },
            Cluster {
                parent: 3,
                coarse_count: 9,
                coarse_first: coarse,
                page: MISSING,
                ..Cluster::zeroed()
            },
            Cluster {
                page: 0,
                children: 2,
                ..Cluster::zeroed()
            },
        ];
        let mut packed = original;
        packed[0].coarse_first = 0xc000_0000;
        packed[1].coarse_first = 0;
        packed[2].page = 1;
        let pages = [code, vec![42, 45, 48]];
        let plan = recipes(&original, &packed, &pages).unwrap();
        for (i, p) in plan.iter().enumerate() {
            assert_eq!(p.read(&mut file, &index, false, &mut 0).unwrap(), pages[i]);
        }
        // A valid prefix of a larger frame is a legitimate legacy
        // recipe, but cannot be authenticated as an entire physical page.
        let prefix = Page {
            parts: vec![Part {
                page: 0,
                first: 0,
                words: 1,
                code: false,
            }],
            digest: Sha256::digest(bytemuck::cast_slice(&raw[..1])).into(),
        };
        assert!(prefix.read(&mut file, &index, false, &mut 0).is_some());
        assert!(prefix.read(&mut file, &index, true, &mut 0).is_none());
        original[1].coarse_first += 1;
        assert!(
            recipes(&original, &packed, &pages).unwrap()[1]
                .read(&mut file, &index, false, &mut 0)
                .is_none()
        );
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn nanite_async_cold_and_warm_cache_reproduce_every_gpu_page() {
        use crate::cluster_geometry::{cook_nanite_cached, packed_pages::Payload};
        let (vertices, indices, object) = super::super::tests::grid(64);
        let dir = std::env::temp_dir().join(format!(
            "eo-nanite-read-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        for hit in [false, true] {
            let mesh =
                cook_nanite_cached(&vertices, &indices, &[object], &[0], Some(&dir), &[]).unwrap();
            assert_eq!(mesh.cache_hit, hit);
            assert!(mesh.page_report.applied);
            assert_eq!(mesh.fine_index.ranges.len(), mesh.pages.len());
            let mut packed = Payload::compress(&mesh).unwrap();
            let _ = packed.compact(2);
            assert!(packed.pages.len() > 1);
            let mut reader = Reader::start(
                mesh.fine_index,
                &mesh.clusters,
                &packed.clusters,
                &packed.pages,
                1,
                1,
            )
            .unwrap();
            for (id, words) in packed.pages.iter().enumerate().rev() {
                reader.begin();
                assert!(!reader.available(id as u32));
                drain(&mut reader);
                assert!(reader.available(id as u32));
                assert_eq!(reader.take(id as u32).as_ref(), Some(words));
            }
            assert_eq!(reader.stats.completed as usize, packed.pages.len());
            assert_eq!(reader.stats.failures, 0);
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }
}

#[cfg(test)]
mod gameplay {
    use super::{MISSING, Reader};
    use crate::cluster_geometry::{
        Cooked, cook_camera_pages, cook_nanite_cached, packed_pages::Payload, shared::views,
    };
    use std::{path::PathBuf, time::Duration};

    fn dir(name: &str) -> PathBuf {
        std::env::temp_dir().join(format!(
            "eo-nanite-{}-{name}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ))
    }
    fn receive(reader: &mut Reader) {
        let reply = reader.results.recv_timeout(Duration::from_secs(3)).unwrap();
        reader.receive(reply);
    }

    #[test]
    fn nanite_gameplay_physical_pages_keep_mirrored_tangents_and_face_materials() {
        use crate::cluster_geometry::{PAGE_INDICES, uv_lanes};

        // One coincident surface, two vertex ranges with opposite UV0
        // handedness. Multiple leaves per range require real fine reads.
        let (mut vertices, indices, mut left) = super::super::tests::grid(64);
        left.material = 17;
        let mut right = left;
        right.base_vertex = vertices.len() as i32;
        right.material = 29;
        vertices.extend_from_within(1..);
        for (i, v) in vertices.iter_mut().enumerate().skip(1) {
            let [x, y, _] = v.pos;
            let u = if i < right.base_vertex as usize {
                x
            } else {
                64. - x
            };
            v.normal = 0x007f_0000;
            v.color = crate::authored::pack_uv0_f16([u, y]);
        }
        let objects = [left, right];
        let path = dir("mirrored");
        let load = |objects: &[crate::scene::GpuObject]| {
            cook_camera_pages(
                &vertices,
                &indices,
                objects,
                &[0, 1],
                Some(&path),
                &[0, 1],
                true,
            )
            .unwrap()
        };
        for hit in [false, true] {
            let mesh = load(&objects);
            assert_eq!(mesh.cache_hit, hit);
            assert!(mesh.page_report.applied && mesh.page_report.nanite_lod);
            assert!(mesh.pages.len() > 1 && mesh.pages.iter().all(Vec::is_empty));
            let cache = mesh.runtime.unwrap();
            let mut reader = cache.reader.into_inner().unwrap();
            let before = reader.configure(1, 1);
            assert!(before.active && before.strip_pages > 0);
            assert_eq!((before.queue_limit, before.frame_bytes_read), (1, 0));
            let mut pages = mesh.pages;
            for (id, page) in pages.iter_mut().enumerate().rev() {
                reader.begin();
                assert!(!reader.available(id as u32));
                receive(&mut reader);
                *page = reader.take(id as u32).unwrap();
                assert!(!page.is_empty() && page.len() <= PAGE_INDICES);
            }
            assert_eq!(reader.stats.failures, 0);
            assert_eq!(reader.stats.completed as usize, pages.len());
            assert_eq!(reader.stats.frame_bytes_read, before.stored_page_bytes);
            assert_eq!(reader.stats.verified_bytes, cache.encoded_page_bytes);

            // Follow the actual GPU addresses, including exact children
            // packed on the preceding physical page of a split group.
            let mut streamed = [false; 2];
            let mut faces = std::collections::BTreeSet::new();
            for c in mesh.clusters.iter().filter(|c| c.children == 0) {
                let object = objects[c.object_id as usize];
                let (words, first, count) = if c.page != MISSING {
                    streamed[c.object_id as usize] = true;
                    (&pages[c.page as usize], c.fine_first, c.fine_count)
                } else if c.parent != 0 {
                    let parent = mesh.clusters[c.parent as usize - 1];
                    let previous = (c.coarse_first >> 30) & 1;
                    let page = parent.page.checked_sub(previous).unwrap();
                    (
                        &pages[page as usize],
                        c.coarse_first & !(1 << 30),
                        c.coarse_count,
                    )
                } else {
                    (&mesh.coarse_indices, c.coarse_first, c.coarse_count)
                };
                assert_eq!(count % 3, 0);
                for &offset in &words[first as usize..][..count as usize / 3] {
                    assert!(faces.insert((object.material, offset)));
                    let tri = [0, 1, 2].map(|k| {
                        let local = indices[(object.first_index + offset + k) as usize];
                        vertices[local.checked_add_signed(object.base_vertex).unwrap() as usize]
                    });
                    let [a, b, c] = tri.map(|v| glam::Vec3::from(v.pos));
                    let [u, v, w] = tri.map(|v| glam::Vec2::from(uv_lanes(v.color)));
                    let det = (v - u).perp_dot(w - u);
                    let tangent = ((b - a) * (w - u).y - (c - a) * (v - u).y) / det;
                    let sign = if object.material == 17 { 1. } else { -1. };
                    assert_eq!((det.signum(), tangent.x, tangent.y), (sign, sign, 0.));
                }
            }
            assert_eq!(streamed, [true, true]);
            assert_eq!(faces.len(), 2 * left.index_count as usize / 3);
            for offset in (0..left.index_count).step_by(3) {
                assert!(faces.contains(&(17, offset)) && faces.contains(&(29, offset)));
            }
        }
        right.material += 1;
        assert!(!load(&[left, right]).cache_hit);
        std::fs::remove_dir_all(path).unwrap();
    }

    #[test]
    fn nanite_gameplay_directory_preserves_the_cut_without_startup_payloads() {
        let (v, ix, o) = super::super::tests::grid(64);
        let path = dir("camera");
        let load = |cache| cook_camera_pages(&v, &ix, &[o], &[0], cache, &[], true).unwrap();
        let baseline = load(None);
        assert!(baseline.runtime.is_none());
        let mut packed = Payload::compress(&baseline).unwrap();
        let _ = packed.compact(crate::cluster_draw::arena::SLOTS);
        assert!(packed.pages.len() > 1);
        let secondary = |mesh: &Cooked| {
            let mut sources = crate::rt_scene::nanite::Sources::default();
            let mut scratch = Vec::new();
            let rows = views::collect(mesh, &[o], true, |id, object, leaves| {
                sources
                    .add(id, object, leaves, &ix, &[0..1], &mut scratch)
                    .unwrap();
            })
            .unwrap();
            let cells = crate::rt_scene::static_cells_ranges_export(
                &[o],
                &ix,
                v.len() as u32,
                &[0..1],
                false,
                Some(&sources),
            );
            assert!(!cells.is_empty());
            (rows, cells)
        };
        let expected = secondary(&baseline);
        for hit in [false, true] {
            let mesh = load(Some(&path));
            assert_eq!(mesh.cache_hit, hit);
            assert_eq!(mesh.clusters, packed.clusters);
            assert_eq!(mesh.coarse_indices, packed.pinned);
            assert!(mesh.pages.iter().all(Vec::is_empty));
            assert_eq!(secondary(&mesh), expected);
            let cache = mesh.runtime.unwrap();
            let mut reader = cache.reader.into_inner().unwrap();
            let before = reader.configure(1, 1);
            assert!(before.active && before.directory_bytes > 0);
            assert_eq!(before.frame_bytes_read, 0);
            assert_eq!(before.verified_bytes, 0);
            assert!(before.stored_root_bytes <= (8 + 4 * packed.pinned.len()) as u64);
            assert_eq!(before.strip_pages + before.raw_pages, packed.pages.len());
            let file = std::fs::read_dir(&path)
                .unwrap()
                .map(|e| e.unwrap().path())
                .find(|p| p.extension().is_some_and(|x| x == "pages"))
                .unwrap();
            assert_eq!(
                std::fs::metadata(file).unwrap().len(),
                before.directory_bytes + before.stored_page_bytes
            );
            assert_eq!(
                (before.completed, before.depth, before.queue_limit),
                (0, 0, 1)
            );
            for (i, expected) in packed.pages.iter().enumerate().rev() {
                reader.begin();
                assert!(!reader.available(i as u32));
                receive(&mut reader);
                assert!(reader.available(i as u32));
                assert_eq!(reader.take(i as u32).as_ref(), Some(expected));
            }
            assert_eq!(reader.stats.completed as usize, packed.pages.len());
            assert_eq!(reader.stats.frame_bytes_read, before.stored_page_bytes);
            assert_eq!(reader.stats.verified_bytes, cache.encoded_page_bytes);
        }
        std::fs::remove_dir_all(path).unwrap();
    }

    #[test]
    fn nanite_gameplay_corruption_keeps_parent_then_accepts_verified_repair() {
        let (v, ix, o) = super::super::tests::grid(64);
        let path = dir("repair");
        let load = || cook_camera_pages(&v, &ix, &[o], &[0], Some(&path), &[], false).unwrap();
        let n = load().pages.len();
        assert!(n > 1);
        let file = std::fs::read_dir(&path)
            .unwrap()
            .map(|e| e.unwrap().path())
            .find(|p| p.extension().is_some_and(|x| x == "pages"))
            .unwrap();
        let original = std::fs::read(&file).unwrap();
        let mut damaged = original.clone();
        *damaged.last_mut().unwrap() ^= 1;
        std::fs::write(&file, damaged).unwrap();
        // A damaged tail does not cause any fine payload decode at open.
        let mesh = load();
        assert!(mesh.cache_hit && !mesh.coarse_indices.is_empty());
        let mut reader = mesh.runtime.unwrap().reader.into_inner().unwrap();
        reader.configure(1, 1);
        let id = n as u32 - 1;
        reader.begin();
        assert!(!reader.available(id));
        receive(&mut reader);
        assert!(reader.take(id).is_none());
        assert_eq!(reader.stats.failures, 1);
        assert!(file.with_extension("repair").exists());
        assert!(reader.stats.frame_bytes_read > 0);
        assert_eq!(reader.stats.verified_bytes, 0);
        let tmp = file.with_extension("restored");
        std::fs::write(&tmp, &original).unwrap();
        std::fs::rename(tmp, &file).unwrap();
        for _ in 0..7 {
            reader.begin();
            assert!(!reader.available(id));
            assert!(reader.pending.is_empty());
        }
        reader.begin();
        assert!(!reader.available(id));
        receive(&mut reader);
        assert!(reader.available(id));
        assert!(!reader.take(id).unwrap().is_empty());
        assert_eq!((reader.stats.retries, reader.stats.recovered), (1, 1));
        assert!(reader.stats.verified_bytes > 0);
        reader.begin();
        assert!(!reader.available(0));
        reader.retire();
        receive(&mut reader);
        assert!(reader.take(0).is_none());
        assert_eq!(reader.stats.stale, 1);
        drop(reader);
        assert!(!load().cache_hit);
        assert!(load().cache_hit);
        std::fs::remove_dir_all(path).unwrap();
    }

    #[test]
    fn nanite_gameplay_rejects_bad_metadata_and_preserves_eager_cache() {
        let (v, ix, o) = super::super::tests::grid(64);
        let path = dir("legacy");
        let raw = || cook_nanite_cached(&v, &ix, &[o], &[0], Some(&path), &[]).unwrap();
        let baseline = raw();
        let load = || cook_camera_pages(&v, &ix, &[o], &[0], Some(&path), &[], true).unwrap();
        let first = load();
        assert!(first.runtime.is_some());
        assert!(first.clusters.iter().any(|c| c.page != MISSING));
        let file = std::fs::read_dir(&path)
            .unwrap()
            .map(|e| e.unwrap().path())
            .find(|p| p.extension().is_some_and(|x| x == "pages"))
            .unwrap();
        for at in [0, 12, 40, 81] {
            let mut bytes = std::fs::read(&file).unwrap();
            bytes[at] ^= 0xff;
            std::fs::write(&file, bytes).unwrap();
            let restored = load();
            assert!(!restored.cache_hit);
            assert_eq!(restored.clusters, first.clusters);
            assert_eq!(restored.coarse_indices, first.coarse_indices);
            assert!(load().cache_hit);
        }
        let eager = raw();
        assert!(eager.cache_hit && eager.runtime.is_none());
        assert_eq!(eager.pages, baseline.pages);
        drop(first);
        std::fs::remove_dir_all(path).unwrap();
    }
}
