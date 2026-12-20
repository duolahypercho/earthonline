//! A single CC0 slice backs four façade scans. Feedback indices are valid
//! only for this renderer's immutable registration. Disk reads carry the
//! full content identity and a view generation, never a destination slot.
use crate::bounds::Feedback;
use eo_assets::virtual_texture::{self as vt, Key, Pack};

pub(crate) mod specialization;
pub(crate) mod split;
use std::{
    sync::{
        Arc, Mutex,
        atomic::{AtomicU64, Ordering},
        mpsc,
    },
    time::Instant,
};

const PILOT: [&str; 4] = [
    "WoodSiding009",
    "WoodSiding011",
    "brick_wall_006",
    "yellow_bricks",
];
pub const SETS: usize = PILOT.len();
const COUNT: usize = SETS * vt::PAGES;
const TABLE_BYTES: u64 = COUNT as u64 * 4;
const GRID: usize = vt::SIDE / vt::PITCH;
const SLOTS: usize = GRID * GRID;
const LOCKED: usize = SETS * vt::PINNED;
const IN_FLIGHT: usize = 24;
const MAX_UPLOAD: u64 = 1 << 20;
pub(crate) const FEEDBACK_BYTES: u64 = TABLE_BYTES + 8;
pub(crate) const BYTES: u64 = (TABLE_BYTES + FEEDBACK_BYTES).next_multiple_of(16);
pub(crate) const OVERHEAD: u64 =
    BYTES + (FEEDBACK_BYTES + 16) * crate::bounds::FEEDBACK_SLOTS as u64 + 16;

static UPLOAD_FITS: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);

/// One complete page and a coherent table must fit after the kit reserve.
/// A smaller launch budget keeps ordinary row-band uploads.
pub fn set_upload_budget(bytes: u64) {
    UPLOAD_FITS.store(
        bytes.saturating_sub(crate::kit::KIT_FRAME_RESERVE_BYTES)
            >= TABLE_BYTES + vt::PAGE_BYTES as u64,
        Ordering::Relaxed,
    );
}

pub fn enabled() -> bool {
    crate::pbr_pipeline::virtual_texturing()
        && !crate::pbr_pipeline::texture_stream()
        && eo_assets::cc0::material_res() as usize == vt::SIDE
        && UPLOAD_FITS.load(Ordering::Relaxed)
        && SUPPORTED.load(Ordering::Relaxed)
}
static SUPPORTED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);
pub(crate) fn set_supported(ok: bool) {
    SUPPORTED.store(ok, Ordering::Relaxed);
}

/// Place the virtual entries last in the ordinary material registry. Their
/// first layer is the physical atlas. Every ordinary layer still has a
/// direct texture index (including static lookups in the prop/agent shaders).
pub(crate) fn register(layer: usize, count: usize) -> usize {
    if !enabled() {
        return layer;
    }
    let sets = &eo_assets::cc0::MATERIAL_SETS;
    for (i, name) in PILOT.iter().enumerate() {
        let original = sets.iter().position(|s| s.id == *name).unwrap();
        let virtual_id = count - SETS + i;
        if layer == original {
            return virtual_id;
        }
        if layer == virtual_id {
            return original;
        }
    }
    layer
}

pub fn index(layer: u32) -> Option<usize> {
    if !enabled() {
        return None;
    }
    (layer as usize)
        .checked_sub(crate::cc0::material_layers() - SETS)
        .filter(|&i| i < SETS)
}

pub(crate) fn shader() -> String {
    if !enabled() {
        return String::new();
    }
    let mut source = format!(
        "
const VT_COUNT: u32 = {COUNT}u;
const VT_SET_COUNT: u32 = {SETS}u;
const VT_PAGES: u32 = {}u;
const VT_FINE: u32 = {}u;
const VT_SIDE: f32 = {}.;
const VT_TILE: u32 = {}u;
const VT_GUTTER: u32 = {}u;
const VT_PITCH: u32 = {}u;
const VT_GRID: u32 = {GRID}u;
const VT_TAIL: u32 = {}u;
const VT_LAST: u32 = {}u;
",
        vt::PAGES,
        vt::FINE,
        vt::SIDE,
        vt::TILE,
        vt::BORDER,
        vt::PITCH,
        vt::TAIL,
        vt::LEVELS - 1
    );
    source.push_str(crate::wgsl!("virtual_texture.wgsl"));
    source
}

#[derive(Default)]
struct Metrics {
    samples: u64,
    misses: u64,
    hits: u64,
    uploads: u64,
    bytes: u64,
    peak: u64,
    evictions: u64,
    stale: u64,
    failed: u64,
    pressure: u64,
    frames: u64,
    pump_us: u64,
    max_us: u64,
    reads_us: u64,
    coarse: u64,
}

#[derive(Clone, Copy)]
struct Request {
    id: usize,
    key: Key,
    generation: u64,
}
struct Read {
    request: Request,
    data: Option<Vec<u8>>,
    us: u64,
}
struct Worker {
    generation: Arc<AtomicU64>,
    send: mpsc::SyncSender<Request>,
    receive: mpsc::Receiver<Read>,
}

impl Worker {
    fn new(packs: Vec<Pack>) -> Self {
        let (send, jobs) = mpsc::sync_channel::<Request>(IN_FLIGHT);
        let (results, receive) = mpsc::sync_channel(IN_FLIGHT);
        let generation = Arc::new(AtomicU64::new(0));
        let active = generation.clone();
        std::thread::Builder::new()
            .name("eo-vt-read".into())
            .spawn(move || {
                crate::hitch::worker_started();
                while let Ok(request) = jobs.recv() {
                    if request.generation != active.load(Ordering::Acquire) {
                        continue;
                    }
                    let t = Instant::now();
                    let pack = &packs[request.id / vt::PAGES];
                    let data = (pack.key == request.key)
                        .then(|| pack.read(request.id % vt::PAGES).ok())
                        .flatten();
                    if results
                        .send(Read {
                            request,
                            data,
                            us: t.elapsed().as_micros() as u64,
                        })
                        .is_err()
                    {
                        break;
                    }
                }
            })
            .expect("start texture page reader");
        Self {
            generation,
            send,
            receive,
        }
    }
}

struct Residency {
    generation: u64,
    epoch: u64,
    table: Vec<u32>, // slot+1, zero is a miss
    owners: Vec<Option<usize>>,
    last: Vec<u64>,
    pending: Vec<bool>,
    blocked_until: Vec<u64>,
    wanted: Vec<usize>,
    metrics: Metrics,
}

impl Residency {
    fn new(slots: usize) -> Self {
        Self {
            generation: 0,
            epoch: 0,
            table: vec![0; COUNT],
            owners: vec![None; slots],
            last: vec![0; COUNT],
            pending: vec![false; COUNT],
            blocked_until: vec![0; COUNT],
            wanted: vec![],
            metrics: Metrics::default(),
        }
    }

    fn retire(&mut self) {
        self.generation += 1;
        self.pending.fill(false);
        self.last.fill(0);
        self.wanted.clear();
    }

    fn observe(&mut self, words: &[u32]) {
        self.epoch += 1;
        let samples = words[..COUNT].iter().map(|&n| u64::from(n)).sum::<u64>();
        let misses = u64::from(words[COUNT]);
        self.metrics.hits += samples.saturating_sub(misses);
        self.metrics.misses += misses;
        self.metrics.samples += samples;
        self.wanted.clear();
        for (id, &weight) in words[..COUNT].iter().enumerate() {
            if weight == 0 || id % vt::PAGES >= vt::FINE {
                continue;
            }
            self.last[id] = self.epoch;
            if self.table[id] == 0 && !self.pending[id] && self.blocked_until[id] <= self.epoch {
                self.wanted.push(id);
            }
        }
        // Suppress redundant disk reads when every slot is still hot.
        let available = self
            .owners
            .iter()
            .filter(|slot| {
                slot.is_none_or(|old| self.last[old] == 0 || self.last[old] + 2 < self.epoch)
            })
            .count();
        if available == 0 {
            self.metrics.pressure += self.wanted.len() as u64;
            self.wanted.clear();
        } else {
            self.wanted.sort_unstable_by_key(|&id| (words[id], id));
            let excess = self.wanted.len().saturating_sub(available);
            self.wanted.drain(..excess);
        }
    }

    // Never evict a page still being sampled to admit another miss. When
    // the demand exceeds capacity, keep the working set stable until it moves.
    fn admit(&mut self, id: usize) -> Option<usize> {
        if self.last[id] == 0 || self.last[id] + 4 < self.epoch {
            self.metrics.stale += 1;
            return None;
        }
        let slot = self.owners.iter().position(Option::is_none).or_else(|| {
            self.owners
                .iter()
                .enumerate()
                .min_by_key(|(_, owner)| self.last[owner.unwrap()])
                .map(|(i, _)| i)
        })?;
        if let Some(old) = self.owners[slot] {
            if self.last[old] > 0 && self.last[old] + 2 >= self.epoch {
                self.metrics.pressure += 1;
                return None;
            }
            self.table[old] = 0;
            self.metrics.evictions += 1;
        }
        self.owners[slot] = Some(id);
        self.table[id] = (LOCKED + slot + 1) as u32;
        Some(LOCKED + slot)
    }
}

pub(crate) struct Gpu {
    pub buffer: wgpu::Buffer,
    stream: Mutex<Stream>,
}

struct Stream {
    frame: u64,
    last_feedback: u64,
    feedback: Feedback<(u64, u64)>,
    cache: Residency,
    keys: [Key; SETS],
    packs: Vec<Option<Pack>>,
    tail: Vec<(usize, Vec<u8>)>,
    reader: Option<Worker>,
    outstanding: usize,
    slice: u32,
}

impl Gpu {
    pub fn new(device: &wgpu::Device, slice: u32, buffer: wgpu::Buffer) -> Self {
        Self {
            buffer,
            stream: Mutex::new(Stream {
                frame: 0,
                last_feedback: 0,
                feedback: Feedback::new(device, FEEDBACK_BYTES),
                cache: Residency::new(SLOTS - LOCKED),
                keys: [[0; 32]; SETS],
                packs: (0..SETS).map(|_| None).collect(),
                tail: vec![],
                reader: None,
                outstanding: 0,
                slice,
            }),
        }
    }

    pub fn install(&self, index: usize, mut pack: Pack) {
        let mut s = self.stream.lock().unwrap();
        assert!(s.reader.is_none() && s.packs[index].is_none() && pack.tail.len() == vt::PINNED);
        s.keys[index] = pack.key;
        if !pack.pageable() {
            s.cache.blocked_until[index * vt::PAGES..(index + 1) * vt::PAGES].fill(u64::MAX);
        }
        for (offset, bytes) in pack.tail.drain(..).enumerate() {
            s.tail.push((index * vt::PAGES + vt::FINE + offset, bytes));
        }
        s.packs[index] = Some(pack);
        if s.packs.iter().all(Option::is_some) {
            let packs = s.packs.drain(..).map(Option::unwrap).collect();
            let worker = Worker::new(packs);
            worker
                .generation
                .store(s.cache.generation, Ordering::Release);
            s.reader = Some(worker);
        }
    }

    pub fn retire(&self) {
        let mut s = self.stream.lock().unwrap();
        s.cache.retire();
        s.outstanding = 0;
        if let Some(worker) = &s.reader {
            worker
                .generation
                .store(s.cache.generation, Ordering::Release);
        }
    }

    pub fn ready(&self) -> bool {
        let s = self.stream.lock().unwrap();
        s.reader.is_some() && s.tail.is_empty()
    }

    pub fn pump(&self, queue: &wgpu::Queue, mat: &[wgpu::Texture; 3], budget: u64) -> (u64, u32) {
        let mut s = self.stream.lock().unwrap();
        s.pump(queue, mat, &self.buffer, budget.min(MAX_UPLOAD))
    }

    pub fn stamp(&self, queue: &wgpu::Queue) {
        let mut s = self.stream.lock().unwrap();
        s.frame += 1;
        s.feedback.stamp(queue, s.frame);
    }

    pub fn record(&self, enc: &mut wgpu::CommandEncoder) {
        let mut s = self.stream.lock().unwrap();
        let frame = s.frame;
        let generation = s.cache.generation;
        s.feedback.record(
            enc,
            frame,
            &[(&self.buffer, FEEDBACK_BYTES, 0)],
            (frame, generation),
        );
        enc.clear_buffer(&self.buffer, 0, Some(FEEDBACK_BYTES));
    }

    /// Actual installed pack identities for paired active feedback trials.
    pub(crate) fn probe_keys(&self) -> [String; SETS] {
        self.stream.lock().unwrap().keys.map(|key| {
            key.iter().map(|b| format!("{b:02x}")).collect()
        })
    }

    pub fn report(&self) -> serde_json::Value {
        let s = self.stream.lock().unwrap();
        let m = &s.cache.metrics;
        let slots = s.cache.owners.iter().flatten().count();
        serde_json::json!({
            "sources":PILOT, "generation":s.cache.generation, "frames":m.frames, "views_read":s.cache.epoch,
            "samples":m.samples, "hits":m.hits, "misses":m.misses,"pressure":m.pressure,
            "physical_bytes":3*crate::cc0::array_bytes(vt::SIDE as u32,1),"table_and_feedback_bytes":OVERHEAD,
            "pinned_pages":m.coarse,"resident_fine":slots,"fine_capacity":SLOTS-LOCKED,
            "resident_payload_bytes":(slots as u64+m.coarse)*vt::PAGE_BYTES as u64,
            "read_queue_cap":IN_FLIGHT,"read_us":m.reads_us,"pending":s.outstanding,
            "evictions":m.evictions, "stale":m.stale,"failed":m.failed,
            "upload_bytes":m.bytes,"uploaded_pages":m.uploads,"max_upload_bytes":m.peak,
            "pump_us":m.pump_us,"max_pump_us":m.max_us
        })
    }
}

fn upload(queue: &wgpu::Queue, mat: &[wgpu::Texture; 3], layer: u32, slot: usize, bytes: &[u8]) {
    let p = vt::PITCH as u32;
    for (tex, data) in mat.iter().zip(bytes.chunks_exact(vt::PITCH.pow(2))) {
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: tex,
                mip_level: 0,
                origin: wgpu::Origin3d {
                    x: (slot % GRID) as u32 * p,
                    y: (slot / GRID) as u32 * p,
                    z: layer,
                },
                aspect: wgpu::TextureAspect::All,
            },
            data,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(p * 4),
                rows_per_image: None,
            },
            wgpu::Extent3d {
                width: p,
                height: p,
                depth_or_array_layers: 1,
            },
        );
    }
}

impl Stream {
    fn pump(
        &mut self,
        q: &wgpu::Queue,
        mat: &[wgpu::Texture; 3],
        table: &wgpu::Buffer,
        budget: u64,
    ) -> (u64, u32) {
        let t = Instant::now();
        let cache = &mut self.cache;
        self.feedback.collect(
            |meta| meta.0,
            |(frame, generation), words| {
                if generation == cache.generation && frame > self.last_feedback {
                    self.last_feedback = frame;
                    cache.observe(words);
                }
            },
        );
        let mut count = 0u32;
        let limit = budget.saturating_sub(TABLE_BYTES) / vt::PAGE_BYTES as u64;
        for _ in 0..limit {
            if count > 0 && t.elapsed().as_micros() >= 350 {
                break;
            }
            if let Some((id, bytes)) = self.tail.pop() {
                let slot = id / vt::PAGES * vt::PINNED + id % vt::PAGES - vt::FINE;
                upload(q, mat, self.slice, slot, &bytes);
                cache.table[id] = (slot + 1) as u32;
                cache.metrics.coarse += 1;
            } else {
                let Some(worker) = &self.reader else { break };
                let Ok(read) = worker.receive.try_recv() else {
                    break;
                };
                let Request {
                    id,
                    generation,
                    key,
                } = read.request;
                if generation != cache.generation || key != self.keys[id / vt::PAGES] {
                    cache.metrics.stale += 1;
                    continue;
                }
                self.outstanding -= 1;
                cache.pending[id] = false;
                cache.metrics.reads_us += read.us;
                let Some(data) = read.data else {
                    cache.metrics.failed += 1;
                    cache.blocked_until[id] = cache.epoch + 120;
                    continue;
                };
                let Some(slot) = cache.admit(id) else {
                    continue;
                };
                upload(q, mat, self.slice, slot, &data);
            }
            count += 1;
        }
        let mut bytes = 0;
        if count > 0 {
            // Queue writes are ordered after previous submissions. Publish
            // all removals and replacements together, after all three maps.
            q.write_buffer(table, FEEDBACK_BYTES, bytemuck::cast_slice(&cache.table));
            bytes = TABLE_BYTES + count as u64 * vt::PAGE_BYTES as u64;
        }
        if let Some(worker) = &self.reader {
            while self.outstanding < IN_FLIGHT {
                let Some(id) = cache.wanted.pop() else { break };
                let req = Request {
                    id,
                    key: self.keys[id / vt::PAGES],
                    generation: cache.generation,
                };
                if worker.send.try_send(req).is_err() {
                    break;
                }
                cache.pending[id] = true;
                self.outstanding += 1;
            }
        }
        let us = t.elapsed().as_micros() as u64;
        let m = &mut cache.metrics;
        m.frames += 1;
        m.pump_us += us;
        m.max_us = m.max_us.max(us);
        m.peak = m.peak.max(bytes);
        m.bytes += bytes;
        m.uploads += count as u64;
        (bytes, count * 3 + u32::from(count > 0))
    }
}

#[cfg(test)]
mod tests;

#[cfg(test)]
mod gpu_test;
