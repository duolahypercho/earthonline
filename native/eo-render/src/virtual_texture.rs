//! A fixed physical cache backs scanned city materials. Feedback indices are valid
//! only for this renderer's immutable registration. Disk reads carry the
//! full content identity and a view generation, never a destination slot.
use crate::bounds::Feedback;
use eo_assets::virtual_texture::{self as vt, Key, Pack};
use std::{
    sync::{
        Arc, Mutex,
        atomic::{AtomicU64, Ordering},
        mpsc,
    },
    time::Instant,
};

pub(crate) mod specialization;
pub(crate) mod split;

const PILOT: [&str; 4] = [
    "WoodSiding009",
    "WoodSiding011",
    "brick_wall_006",
    "yellow_bricks",
];
// Compact prop/agent shaders sample nine common sets directly. They retain
// ordinary 4K backing; the remaining base scans support city VT.
const CITY: [&str; 27] = [
    "WoodSiding009", "WoodSiding011", "brick_wall_006", "yellow_bricks",
    "white_sandstone_blocks_02", "wood_textured_concrete",
    "corrugated_iron_02", "box_profile_metal_sheet", "rectangular_facade_tiles",
    "concrete_block_wall", "painted_metal_shutter", "tarred_gravel",
    "clay_roof_tiles_02", "worn_asphalt", "road_damaged", "clean_asphalt",
    "dirty_concrete", "concrete_floor_worn_001", "patterned_concrete_pavers",
    "cobblestone_floor_08", "leafy_grass", "withered_grass", "forest_floor",
    "coast_sand_04", "damp_beach_sand", "Grass004", "SolarPanel001",
];

pub const SETS: usize = PILOT.len();
#[cfg(test)]
const COUNT: usize = SETS * vt::PAGES;
const GRID: usize = vt::SIDE / vt::PITCH;
const SLOTS: usize = GRID * GRID;
#[cfg(test)]
const LOCKED: usize = SETS * vt::PINNED;
const IN_FLIGHT: usize = 24;
const MAX_UPLOAD: u64 = 1 << 20;
#[cfg(test)]
pub(crate) const FEEDBACK_BYTES: u64 = (COUNT as u64 + 2) * 4;
#[cfg(test)]
pub(crate) const BYTES: u64 = (COUNT as u64 * 4 + FEEDBACK_BYTES).next_multiple_of(16);

#[derive(Clone, Copy)]
pub(crate) struct Layout {
    pub sources: &'static [&'static str],
    pub slices: usize,
}
impl Layout {
    pub const fn sets(self) -> usize { self.sources.len() }
    pub const fn count(self) -> usize { self.sets() * vt::PAGES }
    pub const fn slots(self) -> usize { self.slices * SLOTS }
    pub const fn locked(self) -> usize { self.sets() * vt::PINNED }
    const fn table(self) -> u64 { self.count() as u64 * 4 }
    pub const fn feedback(self) -> u64 { self.table() + 8 }
    pub const fn bytes(self) -> u64 { (self.feedback() + self.table()).next_multiple_of(16) }
    pub const fn overhead(self) -> u64 {
        self.bytes() + (self.feedback() + 16) * crate::bounds::FEEDBACK_SLOTS as u64 + 16
    }
}
const PILOT_LAYOUT: Layout = Layout { sources: &PILOT, slices: 1 };
pub(crate) const CITY_LAYOUT: Layout = Layout { sources: &CITY, slices: 3 };

pub(crate) fn layout() -> Layout {
    if crate::pbr_pipeline::vt_city() { CITY_LAYOUT } else { PILOT_LAYOUT }
}

pub fn city_source(id: &str) -> bool {
    enabled() && crate::pbr_pipeline::vt_city() && CITY.contains(&id)
}

static UPLOAD_BUDGET: AtomicU64 = AtomicU64::new(u64::MAX);

pub fn set_upload_budget(bytes: u64) {
    UPLOAD_BUDGET.store(bytes.saturating_sub(crate::kit::KIT_FRAME_RESERVE_BYTES), Ordering::Relaxed);
}

pub fn enabled() -> bool {
    crate::pbr_pipeline::virtual_texturing()
        && !crate::pbr_pipeline::texture_stream()
        && eo_assets::cc0::material_res() as usize == vt::SIDE
        && UPLOAD_BUDGET.load(Ordering::Relaxed) >= layout().table() + vt::PAGE_BYTES as u64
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
    let active = layout();
    if count < sets.len() || layer >= count { return layer; }
    if active.sets() == SETS {
        for (i, name) in PILOT.iter().enumerate() {
            let original = sets.iter().position(|s| s.id == *name).unwrap();
            let virtual_id = count - SETS + i;
            if layer == original { return virtual_id; }
            if layer == virtual_id { return original; }
        }
        return layer;
    }
    if let Some(id) = sets.get(layer).map(|s| s.id) {
        if let Some(i) = active.sources.iter().position(|&name| name == id) {
            return count - active.sets() + i;
        }
    }
    let earlier = sets[..layer.min(sets.len())].iter()
        .filter(|s| active.sources.contains(&s.id)).count();
    layer - earlier
}

pub fn index(layer: u32) -> Option<usize> {
    if !enabled() { return None; }
    let sets = layout().sets();
    (layer as usize)
        .checked_sub(crate::cc0::material_layers() - sets)
        .filter(|&i| i < sets)
}

pub(crate) fn shader() -> String {
    if !enabled() {
        return String::new();
    }
    let active = layout();
    let count = active.count();
    let sets = active.sets();
    let mut source = format!(
        "
const VT_COUNT: u32 = {count}u;
const VT_SET_COUNT: u32 = {sets}u;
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
    replacements: u64,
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
    layout: Layout,
    generation: u64,
    epoch: u64,
    table: Vec<u32>, // slot+1, zero is a miss
    owners: Vec<Option<usize>>,
    last: Vec<u64>,
    weights: Vec<u64>,
    direct: Vec<u64>,
    scan_samples: Vec<u64>,
    scan_misses: Vec<u64>,
    pending: Vec<bool>,
    blocked_until: Vec<u64>,
    wanted: Vec<usize>,
    metrics: Metrics,
}

impl Residency {
    #[cfg(test)]
    fn new(slots: usize) -> Self {
        Self::for_layout(layout(), slots)
    }

    fn for_layout(layout: Layout, slots: usize) -> Self {
        let count = layout.count();
        Self {
            layout,
            generation: 0,
            epoch: 0,
            table: vec![0; count],
            owners: vec![None; slots],
            last: vec![0; count],
            weights: vec![0; count],
            direct: vec![0; count],
            scan_samples: vec![0; layout.sets()],
            scan_misses: vec![0; layout.sets()],
            pending: vec![false; count],
            blocked_until: vec![0; count],
            wanted: vec![],
            metrics: Metrics::default(),
        }
    }

    fn retire(&mut self) {
        self.generation += 1;
        self.pending.fill(false);
        self.last.fill(0);
        self.weights.fill(0);
        self.direct.fill(0);
        self.wanted.clear();
    }

    fn observe(&mut self, words: &[u32]) {
        self.epoch += 1;
        let count = self.layout.count();
        let misses = u64::from(words[count]);
        let samples = words[..count].iter().map(|&n| u64::from(n)).sum::<u64>();
        self.metrics.hits += samples.saturating_sub(misses);
        self.metrics.misses += misses;
        self.metrics.samples += samples;
        self.wanted.clear();
        self.weights.fill(0);
        self.direct.fill(0);
        for (id, &weight) in words[..count].iter().enumerate() {
            if weight == 0 { continue; }
            let scan = id / vt::PAGES;
            self.scan_samples[scan] += u64::from(weight);
            if self.table[id] == 0 { self.scan_misses[scan] += u64::from(weight); }
            if id % vt::PAGES >= vt::FINE { continue; }
            self.last[id] = self.epoch;
            self.weights[id] += u64::from(weight);
            self.direct[id] = u64::from(weight);
        }
        // Missing fine pages contribute demand to coarser parents and credit
        // the actual sampled ancestor so eviction preserves fallback.
        if self.layout.sets() != SETS {
            for (id, &weight) in words[..count].iter().enumerate() {
                if weight == 0 || self.table[id] != 0 { continue; }
                let mut page = id;
                let mut inherited = u64::from(weight);
                while let Some(parent) = parent_page(page) {
                    self.last[parent] = self.epoch;
                    self.weights[parent] += inherited;
                    if self.table[parent] != 0 { break; }
                    inherited = inherited.div_ceil(2);
                    page = parent;
                }
            }
        }
        for id in 0..count {
            if self.weights[id] > 0 && id % vt::PAGES < vt::FINE
                && self.table[id] == 0 && !self.pending[id]
                && self.blocked_until[id] <= self.epoch
            {
                self.wanted.push(id);
            }
        }
        let available = self.owners.iter().filter(|slot| {
            slot.is_none_or(|old| !self.hot(old))
        }).count();
        self.wanted.sort_unstable_by_key(|&id| (self.weights[id], self.direct[id], id));
        if self.layout.sets() == SETS {
            let excess = self.wanted.len().saturating_sub(available);
            self.metrics.pressure += excess as u64;
            self.wanted.drain(..excess);
            return;
        }

        let weakest = self.owners.iter().flatten()
            .filter(|&&old| self.last[old] == self.epoch)
            .map(|&old| self.weights[old]).min();
        let mut free = available;
        let mut replacements = self.owners.len().saturating_sub(available).min(IN_FLIGHT);
        let mut selected = Vec::with_capacity(self.wanted.len().min(free + replacements));
        // Match admission eligibility: there can be strong aggregate parent
        // requests that cannot evict anyone, while a child can reclaim the
        // ancestor that serves only that child's own request.
        for &id in self.wanted.iter().rev() {
            if free > 0 {
                free -= 1;
            } else if replacements > 0
                && (weakest.is_some_and(|weight| self.dominates(id, weight))
                    || self.own_fallback(id).is_some())
            {
                replacements -= 1;
            } else {
                continue;
            }
            selected.push(id);
        }
        self.metrics.pressure += (self.wanted.len() - selected.len()) as u64;
        selected.reverse();
        self.wanted = selected;
    }

    fn hot(&self, id: usize) -> bool {
        self.last[id] > 0 && self.last[id] + 2 >= self.epoch
    }

    fn dominates(&self, id: usize, old_weight: u64) -> bool {
        self.layout.sets() != SETS && self.last[id] == self.epoch
            && self.weights[id] > old_weight.saturating_mul(2).max(1)
    }

    // Reclaim only the first resident ancestor actually serving this
    // request, and only if it has no independent direct or sibling demand.
    fn own_fallback(&self, id: usize) -> Option<usize> {
        if self.layout.sets() == SETS || self.direct[id] == 0 || self.last[id] != self.epoch {
            return None;
        }
        let mut page = id;
        let mut own = self.direct[id];
        while let Some(parent) = parent_page(page) {
            let entry = self.table[parent] as usize;
            if entry != 0 {
                let slot = entry.checked_sub(self.layout.locked() + 1)?;
                return (self.owners.get(slot) == Some(&Some(parent))
                    && self.direct[parent] == 0 && self.weights[parent] <= own)
                    .then_some(slot);
            }
            own = own.div_ceil(2);
            page = parent;
        }
        None
    }

    fn admit(&mut self, id: usize) -> Option<usize> {
        if id % vt::PAGES >= vt::FINE || self.table[id] != 0
            || self.blocked_until[id] > self.epoch
        {
            return None;
        }
        if self.last[id] == 0 || self.last[id] + 4 < self.epoch {
            self.metrics.stale += 1;
            return None;
        }
        let slot = self.owners.iter().position(Option::is_none)
            .or_else(|| {
                self.owners.iter().enumerate()
                    .filter_map(|(slot, &old)| old.map(|id| (slot, id)))
                    .filter(|&(_, old)| !self.hot(old))
                    .min_by_key(|&(_, old)| self.last[old])
                    .map(|(slot, _)| slot)
            })
            .or_else(|| self.own_fallback(id))
            .or_else(|| {
                self.owners.iter().enumerate()
                    .filter_map(|(slot, &old)| old.map(|id| (slot, id)))
                    .filter(|&(_, old)| self.last[old] == self.epoch
                        && self.dominates(id, self.weights[old]))
                    .min_by_key(|&(_, old)| self.weights[old])
                    .map(|(slot, _)| slot)
            });
        let Some(slot) = slot else {
            self.metrics.pressure += 1;
            return None;
        };
        if let Some(old) = self.owners[slot] {
            if self.hot(old) { self.metrics.replacements += 1; }
            self.table[old] = 0;
            self.metrics.evictions += 1;
        }
        self.owners[slot] = Some(id);
        let physical = self.layout.locked() + slot;
        self.table[id] = (physical + 1) as u32;
        Some(physical)
    }

}

// IDs use the asset pack's row-major mip order.
fn parent_page(id: usize) -> Option<usize> {
    let local = id % vt::PAGES;
    if local >= vt::FINE { return None; }
    for mip in 0..vt::TAIL {
        let grid = (vt::SIDE >> mip) / vt::TILE;
        let start = vt::page_id(mip, 0, 0).unwrap();
        if local >= start && local < start + grid * grid {
            let offset = local - start;
            let parent = vt::page_id(mip + 1, (offset % grid) / 2, (offset / grid) / 2)?;
            return Some(id / vt::PAGES * vt::PAGES + parent);
        }
    }
    None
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
    keys: Vec<Key>,
    pageable: Vec<bool>,
    fallback: Vec<bool>,
    neutral_detail: Vec<&'static str>,
    packs: Vec<Option<Pack>>,
    tail: Vec<(usize, Vec<u8>)>,
    reader: Option<Worker>,
    outstanding: usize,
    slice: u32,
}

impl Gpu {
    pub fn new(device: &wgpu::Device, slice: u32, buffer: wgpu::Buffer) -> Self {
        let layout = layout();
        Self {
            buffer,
            stream: Mutex::new(Stream {
                frame: 0,
                last_feedback: 0,
                feedback: Feedback::new(device, layout.feedback()),
                cache: Residency::for_layout(layout, layout.slots() - layout.locked()),
                keys: vec![[0; 32]; layout.sets()],
                pageable: vec![false; layout.sets()],
                fallback: vec![false; layout.sets()],
                neutral_detail: Vec::new(),
                packs: (0..layout.sets()).map(|_| None).collect(),
                tail: vec![],
                reader: None,
                outstanding: 0,
                slice,
            }),
        }
    }

    pub fn note_detail_fallback(&self, id: &'static str) {
        let mut stream = self.stream.lock().unwrap();
        if !stream.neutral_detail.contains(&id) {
            stream.neutral_detail.push(id);
            stream.neutral_detail.sort_unstable();
        }
    }

    pub fn install(&self, index: usize, mut pack: Pack) {
        let mut s = self.stream.lock().unwrap();
        assert!(s.reader.is_none() && s.packs[index].is_none() && pack.tail.len() == vt::PINNED);
        s.keys[index] = pack.key;
        s.pageable[index] = pack.pageable();
        s.fallback[index] = pack.fallback;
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

    /// Cost of admitting cold pages, including the table publication. A
    /// share larger than half the pump means the two queues need turns.
    pub(crate) fn cold_reserve(&self, budget: u64) -> u64 {
        let s = self.stream.lock().unwrap();
        let one = s.cache.layout.table() + vt::PAGE_BYTES as u64;
        if s.tail.is_empty() || budget < one {
            return 0;
        }
        (budget / 2).clamp(one, MAX_UPLOAD)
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
        let feedback_bytes = s.cache.layout.feedback();
        s.feedback.record(
            enc,
            frame,
            &[(&self.buffer, feedback_bytes, 0)],
            (frame, generation),
        );
        enc.clear_buffer(&self.buffer, 0, Some(feedback_bytes));
    }

    /// Actual installed pack identities for paired active feedback trials.
    pub(crate) fn probe_keys(&self) -> Vec<String> {
        self.stream.lock().unwrap().keys.iter().map(|key| {
            key.iter().map(|b| format!("{b:02x}")).collect()
        }).collect()
    }

    pub fn report(&self) -> serde_json::Value {
        let s = self.stream.lock().unwrap();
        let m = &s.cache.metrics;
        let slots = s.cache.owners.iter().flatten().count();
        let layout = s.cache.layout;
        let scans: Vec<_> = layout.sources.iter().enumerate().map(|(i, name)| {
            let pages = &s.cache.table[i * vt::PAGES..(i + 1) * vt::PAGES];
            serde_json::json!({"source":name, "pageable":s.pageable[i], "fallback":s.fallback[i],
                "samples":s.cache.scan_samples[i], "estimated_misses":s.cache.scan_misses[i],
                "resident_fine":pages[..vt::FINE].iter().filter(|&&n| n != 0).count(),
                "pinned":pages[vt::FINE..].iter().filter(|&&n| n != 0).count()})
        }).collect();
        serde_json::json!({
            "sources":layout.sources, "scans":scans,
            "detail_fallback_sources":s.neutral_detail,
            "logical_layers":s.slice as usize + layout.sets(), "atlas_base":s.slice,
            "physical_layers":s.slice as usize + layout.slices,
            "all_scans_pageable":s.reader.is_some() && s.tail.is_empty() && s.pageable.iter().all(|&v| v)
                && !s.fallback.iter().any(|&v| v) && m.coarse as usize == layout.locked(),
            "fallback_sources":layout.sources.iter().enumerate().filter_map(|(i, name)| s.fallback[i].then_some(*name)).collect::<Vec<_>>(), "atlas_slices":layout.slices, "generation":s.cache.generation, "frames":m.frames, "views_read":s.cache.epoch,
            "samples":m.samples, "hits":m.hits, "misses":m.misses,"pressure":m.pressure,
            "physical_bytes":3*crate::cc0::array_bytes(vt::SIDE as u32,layout.slices),"table_and_feedback_bytes":layout.overhead(),
            "pinned_pages":m.coarse,"resident_fine":slots,"fine_capacity":layout.slots()-layout.locked(),
            "resident_payload_bytes":(slots as u64+m.coarse)*vt::PAGE_BYTES as u64,
            "read_queue_cap":IN_FLIGHT,"read_us":m.reads_us,"pending":s.outstanding,
            "evictions":m.evictions,"weighted_replacements":m.replacements, "stale":m.stale,"failed":m.failed,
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
                    y: ((slot % SLOTS) / GRID) as u32 * p,
                    z: layer + (slot / SLOTS) as u32,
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
        let layout = cache.layout;
        let table_bytes = layout.table();
        let limit = budget.saturating_sub(table_bytes) / vt::PAGE_BYTES as u64;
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
            q.write_buffer(table, layout.feedback(), bytemuck::cast_slice(&cache.table));
            bytes = table_bytes + count as u64 * vt::PAGE_BYTES as u64;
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
