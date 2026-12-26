//! A fixed physical cache backs scanned city materials. Feedback indices are valid
//! only for this renderer's immutable registration. Disk reads carry the
//! full content identity and a view generation, never a destination slot.
use crate::bounds::Feedback;
use eo_assets::virtual_texture::{self as vt, Key, Pack};
use std::{
    sync::{
        Arc, Mutex, OnceLock,
        atomic::{AtomicU64, Ordering},
        mpsc,
    },
    time::Instant,
};

pub mod resolved;
pub(crate) mod specialization;
pub(crate) mod split;
pub mod visible;

const PILOT: [&str; 4] = [
    "WoodSiding009",
    "WoodSiding011",
    "brick_wall_006",
    "yellow_bricks",
];
// These base scans are used by VT-aware city receivers. The remaining
// base scans join once compact receivers have a page-table path.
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
// The expanded atlas already owns the complete mip chains. Mip 1 holds
// full-resolution page payloads in the same slices, including both gutters.
const SHARED_SLICES: usize = 4;
const MIP_GRID: usize = (vt::SIDE / 2) / vt::PITCH;
const MIP_START: usize = SHARED_SLICES * SLOTS;
const MIP_SLOTS: usize = SHARED_SLICES * MIP_GRID * MIP_GRID;
#[cfg(test)]
const LOCKED: usize = SETS * vt::PINNED;
const IN_FLIGHT: usize = 24;
const MAX_UPLOAD: u64 = 1 << 20;
const PUMP_US: u128 = 350;
// Only use spare bulk upload capacity to fill free shared slots.
// Keep the pin reserve and hot replacement limit unchanged.
const SHARED_READS: usize = 48;
const SHARED_FILL_BYTES: u64 = 3 << 20;
#[cfg(test)]
pub(crate) const FEEDBACK_BYTES: u64 = (COUNT as u64 + 2) * 4;
#[cfg(test)]
pub(crate) const BYTES: u64 = (COUNT as u64 * 4 + FEEDBACK_BYTES).next_multiple_of(16);

#[derive(Clone, Copy)]
pub(crate) struct Layout {
    pub sources: &'static [&'static str],
    pub slices: usize,
    pub extra_level: bool,
}
impl Layout {
    pub const fn sets(self) -> usize { self.sources.len() }
    pub const fn count(self) -> usize { self.sets() * vt::PAGES }
    pub const fn slots(self) -> usize {
        self.slices * SLOTS + if self.extra_level { MIP_SLOTS } else { 0 }
    }
    const fn read_limit(self) -> usize {
        if self.extra_level { SHARED_READS } else { IN_FLIGHT }
    }
    pub const fn locked(self) -> usize { self.sets() * vt::PINNED }
    const fn table(self) -> u64 { table_bytes(self.sets()) }
    pub const fn feedback(self) -> u64 { self.table() + 8 }
    pub const fn bytes(self) -> u64 { prefix_bytes(self.sets()) }
    pub const fn overhead(self) -> u64 {
        self.bytes() + self.readback_bytes() + 16
    }

    const fn readback_bytes(self) -> u64 {
        (self.feedback() + 16).next_multiple_of(wgpu::MAP_ALIGNMENT)
            * crate::bounds::FEEDBACK_SLOTS as u64
    }

    pub(crate) fn atlas_bytes(self) -> u64 {
        3 * crate::cc0::array_bytes(vt::SIDE as u32, self.slices)
    }

    fn memory_ledger(self) -> serde_json::Value {
        let page_bytes = 3 * crate::cc0::bc_level_bytes(vt::PITCH as u32, vt::PITCH as u32);
        let slot_bytes = self.slots() as u64 * page_bytes;
        let atlas_bytes = self.atlas_bytes();
        serde_json::json!({
            "atlas_bytes":atlas_bytes, "page_payload_bytes":page_bytes,
            "slot_payload_capacity_bytes":slot_bytes,
            "atlas_bytes_outside_slot_payloads":atlas_bytes - slot_bytes,
            "pinned_payload_capacity_bytes":self.locked() as u64 * page_bytes,
            "fine_payload_capacity_bytes":(self.slots() - self.locked()) as u64 * page_bytes,
            "mapping_table_bytes":self.table(), "feedback_words_bytes":self.feedback(),
            "prefix_alignment_padding_bytes":self.bytes() - self.table() - self.feedback(),
            "prefix_bytes":self.bytes(), "readback_ring_bytes":self.readback_bytes(),
            "readback_stamp_bytes":16, "prefix_and_readback_bytes":self.overhead()
        })
    }
}
const PILOT_LAYOUT: Layout = Layout { sources: &PILOT, slices: 1, extra_level: false };
pub(crate) const CITY_LAYOUT: Layout = Layout { sources: &CITY, slices: 3, extra_level: false };

// Repeatable optional scans used by city terrain, buildings, station
// surfaces and machinery. The rail, vehicle and prop scans join separately.
const CITY_ONLY_OPTIONAL: [&str; 10] = [
    "seaside_rock", "bitumen", "plastered_wall_02", "asphalt_04",
    "forest_leaves_04", "rocky_trail", "Granite001B", "DiamondPlate008C", "Metal029",
    "beige_wall_001",
];

const fn table_bytes(sets: usize) -> u64 {
    (sets * vt::PAGES) as u64 * 4
}

const fn prefix_bytes(sets: usize) -> u64 {
    (2 * table_bytes(sets) + 8).next_multiple_of(16)
}

#[derive(Clone, Copy)]
struct DeviceLimits {
    array_layers: u32,
    texture_side: u32,
    storage_bytes: u64,
    buffer_bytes: u64,
}

impl DeviceLimits {
    const UNBOUNDED: Self = Self {
        array_layers: u32::MAX, texture_side: u32::MAX,
        storage_bytes: u64::MAX, buffer_bytes: u64::MAX,
    };

    fn allocation_headroom(
        self, layout: Layout, physical_layers: usize, binding_bytes: u64, upload_budget: u64,
    ) -> serde_json::Value {
        let storage_limit = self.storage_bytes.min(self.buffer_bytes);
        let upload_limit = upload_budget.min(MAX_UPLOAD);
        let one_page = layout.table() + vt::PAGE_BYTES as u64;
        let base_fine = (layout.slices * SLOTS).saturating_sub(layout.locked());
        let city_floor = CITY_LAYOUT.slots() - CITY_LAYOUT.locked();
        serde_json::json!({
            "texture_side_limit":self.texture_side, "atlas_side":vt::SIDE,
            "texture_side_headroom":self.texture_side.saturating_sub(vt::SIDE as u32),
            "array_layer_limit":self.array_layers, "array_layers_used":physical_layers,
            "array_layers_headroom":(self.array_layers as usize).saturating_sub(physical_layers),
            "storage_binding_limit_bytes":storage_limit, "storage_binding_used_bytes":binding_bytes,
            "storage_binding_headroom_bytes":storage_limit.saturating_sub(binding_bytes),
            "ordinary_upload_limit_bytes":upload_limit, "page_and_table_upload_bytes":one_page,
            "ordinary_upload_headroom_bytes":upload_limit.saturating_sub(one_page),
            "base_fine_slots":base_fine, "city_fine_floor":city_floor,
            "base_fine_headroom_slots":base_fine.saturating_sub(city_floor),
            "fits_device_and_upload_limits":self.texture_side >= vt::SIDE as u32
                && physical_layers <= self.array_layers as usize
                && binding_bytes <= storage_limit && one_page <= upload_limit,
            "meets_city_fine_floor":base_fine >= city_floor
        })
    }

    fn check(
        self, sources: usize, slices: usize, logical_layers: usize,
        material_count: usize, upload_budget: u64,
    ) -> Result<(), &'static str> {
        if self.texture_side < vt::SIDE as u32 {
            return Err("adapter texture dimension");
        }
        if logical_layers - sources + slices > self.array_layers as usize {
            return Err("adapter texture array layers");
        }
        let entries = material_count.max(1) as u64 * crate::cc0::MAT_VEC4 as u64 * 16;
        let binding_bytes = prefix_bytes(sources).saturating_add(entries);
        if binding_bytes > self.storage_bytes || binding_bytes > self.buffer_bytes {
            return Err("adapter storage buffer size");
        }
        if table_bytes(sources) + vt::PAGE_BYTES as u64 > upload_budget.min(MAX_UPLOAD) {
            return Err("page and table exceed upload budget");
        }
        if slices * SLOTS < sources * vt::PINNED + CITY_LAYOUT.slots() - CITY_LAYOUT.locked() {
            return Err("insufficient fine pages after pinning tails");
        }
        Ok(())
    }
}

static DEVICE_LIMITS: Mutex<DeviceLimits> = Mutex::new(DeviceLimits::UNBOUNDED);

/// Record the actual device limits before freezing the material registration.
pub fn set_device_limits(limits: &wgpu::Limits) {
    *DEVICE_LIMITS.lock().unwrap() = DeviceLimits {
        array_layers: limits.max_texture_array_layers,
        texture_side: limits.max_texture_dimension_2d,
        storage_bytes: limits.max_storage_buffer_binding_size as u64,
        buffer_bytes: limits.max_buffer_size,
    };
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct CityRegistration {
    catalog: Vec<&'static str>,
    uv4k: Vec<String>,
    requested: Vec<&'static str>,
    sources: Vec<&'static str>,
    remap: Vec<usize>,
    slices: usize,
    active: bool,
    shared_requested: bool,
    shared_active: bool,
    deferred_reason: Option<&'static str>,
}

fn city_sources(catalog: &[&'static str], shared: bool) -> Vec<&'static str> {
    // Preserve the original scan order and append newly admitted scans in
    // their ordinary layer order. Every entry has an actual upload job.
    let mut sources = CITY.to_vec();
    sources.extend(catalog.iter().copied().filter(|id| {
        !CITY.contains(id) && (shared || CITY_ONLY_OPTIONAL.contains(id))
    }));
    sources
}

fn city_slices(sources: usize) -> usize {
    // Keep the original 1713 fine slots after pinning and provide headroom
    // for requests from the newly admitted scans.
    if sources <= CITY.len() { CITY_LAYOUT.slices } else { SHARED_SLICES }
}

fn remap_city_layers(catalog: &[&str], sources: &[&str], count: usize) -> Vec<usize> {
    let first_virtual = count - sources.len();
    let mut ordinary = 0;
    (0..count).map(|i| {
        let source = catalog.get(i)
            .and_then(|id| sources.iter().position(|known| known == id));
        if let Some(source) = source {
            first_virtual + source
        } else {
            let layer = ordinary;
            ordinary += 1;
            layer
        }
    }).collect()
}

impl CityRegistration {
    fn select(
        catalog: Vec<&'static str>, uv4k: Vec<String>, material_count: usize,
        shared_requested: bool, limits: DeviceLimits, upload_budget: u64,
    ) -> Self {
        let count = catalog.len() + uv4k.len();
        let requested = city_sources(&catalog, shared_requested);
        let city_only = city_sources(&catalog, false);
        let mut deferred_reason = None;
        let mut sources = CITY.to_vec();
        let mut active = false;
        for candidate in [&requested[..], &city_only[..], &CITY[..]] {
            let slices = city_slices(candidate.len());
            match limits.check(candidate.len(), slices, count, material_count, upload_budget) {
                Ok(()) => {
                    sources = candidate.to_vec();
                    active = true;
                    break;
                }
                Err(reason) => {
                    deferred_reason.get_or_insert(reason);
                }
            }
        }
        let shared_active = active && shared_requested && sources == requested;
        let remap = remap_city_layers(&catalog, &sources, count);
        let slices = city_slices(sources.len());
        Self { catalog, uv4k, requested, sources, remap, slices, active,
            shared_requested, shared_active, deferred_reason }
    }

    fn report(&self) -> serde_json::Value {
        let active_sources = if self.active && enabled() { &self.sources[..] } else { &[] };
        serde_json::json!({
            "catalog_sources": self.catalog,
            "requested_sources": self.requested,
            "admitted_sources": active_sources,
            "ordinary_sources": self.catalog.iter().filter(|id| !active_sources.contains(id)).collect::<Vec<_>>(),
            "deferred_sources": self.requested.iter().filter(|id| !active_sources.contains(id)).collect::<Vec<_>>(),
            "deferred_reason": self.deferred_reason,
            "shared_requested": self.shared_requested,
            "shared_active": self.shared_active && enabled(),
            "authored_uv4k_layers": self.uv4k.len(),
        })
    }
}

// Pipeline constants, table offsets and asset workers share one registration
// selected after launch flags and authored UV4K keys have been resolved.
static CITY_REGISTRATION: OnceLock<CityRegistration> = OnceLock::new();

/// Freeze the city-only catalog, keeping compact receiver layers ordinary.
pub fn freeze_city_sources(material_count: usize) -> anyhow::Result<()> {
    freeze(material_count, false)
}

/// Freeze all repeatable scans. Requires compact page-table sampling and
/// camera-visible feedback for its consumers.
pub fn freeze_city_sources_with_shared(material_count: usize) -> anyhow::Result<()> {
    freeze(material_count, true)
}

fn freeze(material_count: usize, shared: bool) -> anyhow::Result<()> {
    if !crate::pbr_pipeline::virtual_texturing() || !crate::pbr_pipeline::vt_city()
        || crate::pbr_pipeline::texture_stream() || eo_assets::cc0::material_res() as usize != vt::SIDE
    {
        return Ok(());
    }
    let catalog: Vec<_> = crate::cc0::unregistered_sets().into_iter()
        .filter(|(kind, _, _)| *kind == eo_assets::cc0::SetKind::Material)
        .enumerate().map(|(i, (_, layer, def))| {
            assert_eq!(i, layer as usize, "ordinary scan registration");
            def.id
        }).collect();
    let mut proposed = CityRegistration::select(
        catalog, crate::cc0::uv4k_materials(), material_count, shared,
        *DEVICE_LIMITS.lock().unwrap(), UPLOAD_BUDGET.load(Ordering::Relaxed),
    );
    if !SUPPORTED.load(Ordering::Relaxed) {
        proposed.active = false;
        proposed.shared_active = false;
        proposed.deferred_reason = Some("adapter BC or writable fragment storage");
    }
    let registered = CITY_REGISTRATION.get_or_init(|| proposed.clone());
    anyhow::ensure!(*registered == proposed, "incompatible re-freeze of the city VT catalog");
    Ok(())
}

#[cfg(test)]
thread_local! {
    static TEST_SHARED_CITY: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

#[cfg(test)]
pub(crate) fn with_shared_city_test<R>(body: impl FnOnce() -> R) -> R {
    let old = TEST_SHARED_CITY.with(|value| value.replace(true));
    struct Restore(bool);
    impl Drop for Restore {
        fn drop(&mut self) { TEST_SHARED_CITY.with(|value| value.set(self.0)); }
    }
    let _restore = Restore(old);
    body()
}

#[cfg(test)]
fn test_shared_sources() -> &'static [&'static str] {
    static SOURCES: OnceLock<Vec<&'static str>> = OnceLock::new();
    SOURCES.get_or_init(|| {
        let catalog: Vec<_> = eo_assets::cc0::MATERIAL_SETS.iter().map(|d| d.id).collect();
        city_sources(&catalog, true)
    })
}

fn registration() -> Option<&'static CityRegistration> {
    #[cfg(test)]
    if TEST_SHARED_CITY.with(|value| value.get()) {
        return None;
    }
    CITY_REGISTRATION.get()
}

pub(crate) fn layout() -> Layout {
    if !crate::pbr_pipeline::vt_city() {
        return PILOT_LAYOUT;
    }
    #[cfg(test)]
    if TEST_SHARED_CITY.with(|value| value.get()) {
        return Layout { sources: test_shared_sources(), slices: SHARED_SLICES, extra_level: true };
    }
    registration().map_or(CITY_LAYOUT, |r| Layout {
        sources: &r.sources,
        slices: r.slices,
        extra_level: r.shared_active && r.slices == SHARED_SLICES,
    })
}

pub(crate) fn shared_city() -> bool {
    if !enabled() || !crate::pbr_pipeline::vt_city() { return false; }
    #[cfg(test)]
    if TEST_SHARED_CITY.with(|value| value.get()) { return true; }
    registration().is_some_and(|r| r.shared_active)
}

pub(crate) fn registration_report() -> Option<serde_json::Value> {
    if !crate::pbr_pipeline::vt_city() { return None; }
    registration().map(CityRegistration::report)
}

pub fn city_source(id: &str) -> bool {
    enabled() && crate::pbr_pipeline::vt_city() && layout().sources.contains(&id)
}

static UPLOAD_BUDGET: AtomicU64 = AtomicU64::new(u64::MAX);

pub fn set_upload_budget(bytes: u64) {
    UPLOAD_BUDGET.store(bytes.saturating_sub(crate::kit::KIT_FRAME_RESERVE_BYTES), Ordering::Relaxed);
}

pub fn enabled() -> bool {
    crate::pbr_pipeline::virtual_texturing()
        && !crate::pbr_pipeline::texture_stream()
        && eo_assets::cc0::material_res() as usize == vt::SIDE
        && SUPPORTED.load(Ordering::Relaxed)
        && (!crate::pbr_pipeline::vt_city() || registration().is_none_or(|r| r.active))
        && UPLOAD_BUDGET.load(Ordering::Relaxed) >= layout().table() + vt::PAGE_BYTES as u64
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
    if let Some(r) = registration() {
        assert_eq!(count, r.remap.len(), "frozen city VT logical layer count");
        return r.remap[layer];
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
    let extra = active.extra_level;
    let resolved = resolved::on();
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
const VT_EXTRA_LEVEL: bool = {extra};
const VT_MIP_START: u32 = {MIP_START}u;
const VT_TAIL: u32 = {}u;
const VT_LAST: u32 = {}u;
const VT_RESOLVED: bool = {resolved};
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
    let lookup = crate::wgsl!("virtual_texture.wgsl");
    // A stale disk override could compile yet index slice 4 for page 2500.
    assert!(!extra || lookup.contains("const VT_ATLAS_VERSION: u32 = 2u;"),
        "expanded VT needs matching physical mip atlas shaders");
    // And one that knows only slots would read the words as slots.
    assert!(!resolved || lookup.contains("if (VT_RESOLVED) {"), "resolved page table needs matching shaders");
    source.push_str(lookup);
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
    fill_frames: u64,
    fill_feedback_us: u64,
    fill_total_us: u64,
    texture_writes: u64,
    reader_empty: u64,
    page_budget_misses: u64,
    page_deadline_misses: u64,
    feedback_recorded: u64,
    feedback_ring_full: u64,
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
    // Peek one result before sharing the upload budget. It stays charged
    // to outstanding (or retiring after a cut) until taken in FIFO order.
    front: Option<Read>,
    // A single FIFO reader acknowledges every accepted request. Keep old
    // reads charged to the same cap until their results have been dropped.
    retiring: usize,
}

impl Worker {
    fn new(packs: Vec<Pack>, limit: usize) -> Self {
        let (send, jobs) = mpsc::sync_channel::<Request>(limit);
        let (results, receive) = mpsc::sync_channel(limit);
        let generation = Arc::new(AtomicU64::new(0));
        let active = generation.clone();
        std::thread::Builder::new()
            .name("eo-vt-read".into())
            .spawn(move || {
                crate::hitch::worker_started();
                while let Ok(request) = jobs.recv() {
                    let t = Instant::now();
                    let pack = &packs[request.id / vt::PAGES];
                    let data = (request.generation == active.load(Ordering::Acquire)
                        && pack.key == request.key)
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
            front: None,
            retiring: 0,
        }
    }

    fn fine_reserve(&mut self, layout: Layout, budget: u64, outstanding: usize) -> u64 {
        let table = layout.table();
        let page = vt::PAGE_BYTES as u64;
        if self.retiring != 0 || outstanding == 0 || budget.min(MAX_UPLOAD) < table + page {
            return 0;
        }
        if self.front.is_none() {
            self.front = self.receive.try_recv().ok();
            if self.front.is_none() { return 0; }
        }
        // A single page may require alternating turns. Otherwise leave at
        // least half for bulk, and reserve only whole pages plus one table.
        let fit = (budget / 2).min(MAX_UPLOAD).saturating_sub(table) / page;
        table + fit.max(1).min(outstanding as u64) * page
    }

    fn take_read(&mut self) -> Option<Read> {
        self.front.take().or_else(|| self.receive.try_recv().ok())
    }

    fn retire(&mut self, generation: u64, outstanding: &mut usize) {
        self.generation.store(generation, Ordering::Release);
        self.retiring += std::mem::take(outstanding);
    }

    // Cancelled requests precede all current results, including when cuts
    // overlap. Drain them without spending a page or replacement allowance.
    fn drain_retired(&mut self, cache: &mut Residency) {
        while self.retiring > 0 {
            let Some(read) = self.take_read() else { break };
            debug_assert_ne!(read.request.generation, cache.generation);
            self.retiring -= 1;
            cache.metrics.stale += 1;
        }
    }

    // A stale FIFO prefix must not spend every transfer turn during motion.
    // Only already completed work is examined, bounded by the reader cap.
    // A fresh page still gets just one admission attempt under pressure.
    fn take_fine(
        &mut self, cache: &mut Residency, keys: &[Key], outstanding: &mut usize,
    ) -> Option<(usize, Vec<u8>)> {
        while self.retiring == 0 && *outstanding != 0 {
            let Some(read) = self.take_read() else {
                cache.metrics.reader_empty += 1;
                break;
            };
            let Request { id, generation, key } = read.request;
            if generation != cache.generation {
                cache.metrics.stale += 1;
                continue;
            }
            *outstanding -= 1;
            cache.pending[id] = false;
            cache.metrics.reads_us += read.us;
            if key != keys[id / vt::PAGES] {
                cache.metrics.stale += 1;
                continue;
            }
            let Some(data) = read.data else {
                cache.metrics.failed += 1;
                cache.blocked_until[id] = cache.epoch + 120;
                continue;
            };
            if cache.expired(id) {
                cache.metrics.stale += 1;
                continue;
            }
            return Some((id, data));
        }
        None
    }

    fn dispatch(&self, cache: &mut Residency, keys: &[Key], outstanding: &mut usize) {
        while self.retiring + *outstanding < cache.layout.read_limit() {
            let Some(&id) = cache.wanted.last() else { break };
            let req = Request {
                id,
                key: keys[id / vt::PAGES],
                generation: cache.generation,
            };
            if self.send.try_send(req).is_err() {
                break;
            }
            cache.wanted.pop();
            cache.pending[id] = true;
            *outstanding += 1;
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
    /// (`--vt-visible-feedback`) each page's own request history.
    memory: Option<visible::Memory>,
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
            memory: None,
        }
    }

    fn retire(&mut self) {
        self.generation += 1;
        self.pending.fill(false);
        self.last.fill(0);
        self.weights.fill(0);
        self.direct.fill(0);
        self.wanted.clear();
        if let Some(memory) = &mut self.memory {
            memory.clear();
        }
    }

    fn fill_budget(&self, bytes: u64, idle_us: u128, can_fill: bool, reads: usize) -> (u64, u128) {
        let ordinary = (bytes.min(MAX_UPLOAD), PUMP_US);
        if !self.layout.extra_level || !can_fill || idle_us <= PUMP_US
            || bytes <= MAX_UPLOAD || reads <= IN_FLIGHT / 2
        {
            return ordinary;
        }
        // Count after collecting the latest feedback. Camera cuts retire
        // interest, keeping old tiles valid until another view needs them.
        // admit() always consumes these slots before any hot replacement.
        let free = self.owners.iter()
            .filter(|slot| slot.is_none_or(|old| !self.hot(old))).count();
        if free == 0 { return ordinary; }
        let fill = self.layout.table() + free as u64 * vt::PAGE_BYTES as u64;
        (bytes.min(SHARED_FILL_BYTES).min(fill),
            idle_us.min(crate::upload::DEFAULT_TIME_BUDGET.as_micros()))
    }

    fn observe(&mut self, words: &[u32]) {
        self.observe_demand(words, words);
    }

    /// `seen` is the newest frame's counts, for the report. `words` decides
    /// what to load and what to keep (`visible::Window`).
    fn observe_demand(&mut self, seen: &[u32], words: &[u32]) {
        self.epoch += 1;
        let count = self.layout.count();
        let misses = u64::from(seen[count]);
        let samples = seen[..count].iter().map(|&n| u64::from(n)).sum::<u64>();
        self.metrics.hits += samples.saturating_sub(misses);
        self.metrics.misses += misses;
        self.metrics.samples += samples;
        self.wanted.clear();
        self.weights.fill(0);
        self.direct.fill(0);
        for (id, (&weight, &new)) in words[..count].iter().zip(&seen[..count]).enumerate() {
            if weight == 0 { continue; }
            if let Some(memory) = &mut self.memory && new > 0 {
                memory.ask(id, self.epoch, new, true);
            }
            let scan = id / vt::PAGES;
            self.scan_samples[scan] += u64::from(new);
            if self.table[id] == 0 { self.scan_misses[scan] += u64::from(new); }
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
                let mut asked = seen[id];
                while let Some(parent) = parent_page(page) {
                    self.last[parent] = self.epoch;
                    self.weights[parent] += inherited;
                    if let Some(memory) = &mut self.memory && asked > 0 {
                        memory.ask(parent, self.epoch, asked, false);
                        asked = asked.div_ceil(2);
                    }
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
        // Loads come from the end. With visible requests and too few slots,
        // pages a pixel asks for go before pages that only stand in for them.
        if let Some(memory) = &self.memory && self.wanted.len() > available {
            self.wanted.sort_by_key(|&id| memory.holds_direct(id, self.epoch));
        }
        if self.layout.sets() == SETS {
            let excess = self.wanted.len().saturating_sub(available);
            self.metrics.pressure += excess as u64;
            self.wanted.drain(..excess);
            return;
        }

        let weakest_of = |barred: bool| self.owners.iter().flatten()
            .filter(|&&old| self.contested(old) && !(barred && self.asked(old)))
            .map(|&old| self.strength(old)).min();
        let (weakest, weakest_stand_in) = (weakest_of(false), weakest_of(true));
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
                && (if self.barred(id) { weakest_stand_in } else { weakest }
                    .is_some_and(|strength| self.dominates(id, strength))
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

    fn demand_ledger(&self) -> serde_json::Value {
        let mut pinned = 0;
        for scan in self.table.chunks_exact(vt::PAGES) {
            pinned += scan[vt::FINE..].iter().filter(|&&slot| slot != 0).count();
        }
        let fine = self.owners.iter().flatten().count();
        let hot = self.owners.iter().flatten().filter(|&&id| self.hot(id)).count();
        let mut demanded = 0;
        let mut missing = 0;
        let mut direct_votes = 0_u64;
        let mut inherited_votes = 0_u64;
        for (id, (&direct, &weight)) in self.direct.iter().zip(&self.weights).enumerate() {
            if direct != 0 {
                demanded += 1;
                missing += usize::from(self.table[id] == 0);
                direct_votes += direct;
            }
            inherited_votes += weight.saturating_sub(direct);
        }
        serde_json::json!({
            "interest_generation":self.generation, "feedback_epoch":self.epoch,
            "pinned_reserved":self.layout.locked(), "pinned_mapped":pinned,
            "fine_capacity":self.owners.len(), "fine_mapped":fine,
            "fine_free":self.owners.len() - fine, "fine_hot":hot,
            "fine_mapped_not_hot":fine - hot,
            "fine_direct_demand_pages":demanded, "fine_demand_pages_still_missing":missing,
            "latest_fine_direct_votes":direct_votes, "latest_inherited_votes":inherited_votes,
            "selected_wanted_pages":self.wanted.len(),
            "pending_pages":self.pending.iter().filter(|&&v| v).count()
        })
    }

    /// Too recently asked for to give its slot to any page.
    fn hot(&self, id: usize) -> bool {
        match &self.memory {
            Some(memory) => memory.holds(id, self.epoch),
            None => self.last[id] > 0 && self.last[id] + 2 >= self.epoch,
        }
    }

    /// A hot page a much stronger one may still replace.
    fn contested(&self, old: usize) -> bool {
        match &self.memory {
            Some(_) => self.hot(old),
            None => self.last[old] == self.epoch,
        }
    }

    /// What two pages are compared by. With visible requests one frame's counts
    /// are a sample, so it is the page's mean rate over its whole history.
    fn strength(&self, id: usize) -> u64 {
        self.memory.as_ref().map_or(self.weights[id], |memory| memory.rate(id))
    }

    /// (`--vt-visible-feedback`) a pixel asks for this page itself, not only for
    /// a finer one that is missing.
    fn asked(&self, id: usize) -> bool {
        self.memory.as_ref().is_some_and(|memory| memory.holds_direct(id, self.epoch))
    }

    /// A page that only stands in, and has already given its slot to a finer
    /// page of its own, takes no slot from a page a pixel asks for. Without
    /// this the two trade it for ever: the finer page reclaims its parent's
    /// slot, and the parent's history of that page's misses wins another back.
    fn barred(&self, id: usize) -> bool {
        self.memory.as_ref().is_some_and(|memory| memory.stood_down(id)) && !self.asked(id)
    }

    fn dominates(&self, id: usize, old_strength: u64) -> bool {
        if self.layout.sets() == SETS || self.last[id] != self.epoch {
            return false;
        }
        match &self.memory {
            // Four times the other's mean rate, so that two pages cannot
            // trade a slot back and forth on the noise of their samples.
            Some(memory) => memory.known(id) && memory.rate(id) > old_strength.saturating_mul(4).max(1),
            None => self.weights[id] > old_strength.saturating_mul(2).max(1),
        }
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
                    && self.direct[parent] == 0 && self.weights[parent] <= own
                    && !self.memory.as_ref().is_some_and(|m| m.holds_direct(parent, self.epoch)))
                    .then_some(slot);
            }
            own = own.div_ceil(2);
            page = parent;
        }
        None
    }

    fn expired(&self, id: usize) -> bool {
        self.last[id] == 0 || (self.last[id] + 4 < self.epoch && !self.hot(id))
    }

    fn admit(&mut self, id: usize) -> Option<usize> {
        if id % vt::PAGES >= vt::FINE || self.table[id] != 0
            || self.blocked_until[id] > self.epoch
        {
            return None;
        }
        if self.expired(id) {
            self.metrics.stale += 1;
            return None;
        }
        let mut stands_down = None;
        let slot = self.owners.iter().position(Option::is_none)
            .or_else(|| {
                self.owners.iter().enumerate()
                    .filter_map(|(slot, &old)| old.map(|id| (slot, id)))
                    .filter(|&(_, old)| !self.hot(old))
                    .min_by_key(|&(_, old)| self.last[old])
                    .map(|(slot, _)| slot)
            })
            .or_else(|| self.own_fallback(id).inspect(|&slot| stands_down = self.owners[slot]))
            .or_else(|| {
                self.owners.iter().enumerate()
                    .filter_map(|(slot, &old)| old.map(|id| (slot, id)))
                    .filter(|&(_, old)| self.contested(old)
                        && !(self.barred(id) && self.asked(old))
                        && self.dominates(id, self.strength(old)))
                    .min_by_key(|&(_, old)| self.strength(old))
                    .map(|(slot, _)| slot)
            });
        let Some(slot) = slot else {
            self.metrics.pressure += 1;
            return None;
        };
        if let (Some(memory), Some(parent)) = (&mut self.memory, stands_down) {
            memory.stand_down(parent);
        }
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
    window: Option<visible::Window>,
    cache: Residency,
    /// (`--vt-resolved-table`) the words the shader reads instead of the slots.
    resolved: Option<resolved::Published>,
    keys: Vec<Key>,
    pageable: Vec<bool>,
    fallback: Vec<bool>,
    neutral_detail: Vec<&'static str>,
    packs: Vec<Option<Pack>>,
    tail: Vec<(usize, Vec<u8>)>,
    reader: Option<Worker>,
    batch: PageBatch,
    outstanding: usize,
    slice: u32,
}

impl Gpu {
    pub fn new(device: &wgpu::Device, slice: u32, buffer: wgpu::Buffer) -> Self {
        let layout = layout();
        let mut cache = Residency::for_layout(layout, layout.slots() - layout.locked());
        cache.memory = visible::on().then(|| visible::Memory::new(layout.count()));
        Self {
            buffer,
            stream: Mutex::new(Stream {
                frame: 0,
                last_feedback: 0,
                feedback: Feedback::new(device, layout.feedback()),
                window: visible::on().then(|| visible::Window::new(layout.feedback() as usize / 4)),
                cache,
                resolved: resolved::on().then(Default::default),
                keys: vec![[0; 32]; layout.sets()],
                pageable: vec![false; layout.sets()],
                fallback: vec![false; layout.sets()],
                neutral_detail: Vec::new(),
                packs: (0..layout.sets()).map(|_| None).collect(),
                tail: vec![],
                reader: None,
                batch: PageBatch::default(),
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
            let worker = Worker::new(packs, s.cache.layout.read_limit());
            worker
                .generation
                .store(s.cache.generation, Ordering::Release);
            s.reader = Some(worker);
        }
    }

    pub fn retire(&self) {
        let mut s = self.stream.lock().unwrap();
        crate::cache_log::note("texture_pages", "retired", 1);
        s.last_feedback = 0;
        let Stream { cache, outstanding, reader, window, .. } = &mut *s;
        cache.retire();
        if let Some(window) = window {
            window.clear();
        }
        if let Some(worker) = reader {
            worker.retire(cache.generation, outstanding);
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

    pub(crate) fn fine_reserve(&self, budget: u64) -> u64 {
        let mut s = self.stream.lock().unwrap();
        let Stream { cache, outstanding, reader, .. } = &mut *s;
        reader.as_mut().map_or(0, |worker| worker.fine_reserve(cache.layout, budget, *outstanding))
    }

    pub fn ready(&self) -> bool {
        let s = self.stream.lock().unwrap();
        s.reader.is_some() && s.tail.is_empty()
    }

    pub(crate) fn pump(
        &self, queue: &wgpu::Queue, mat: &[wgpu::Texture; 3], budget: u64, window: crate::upload::PumpWindow,
    ) -> (u64, u32) {
        let mut s = self.stream.lock().unwrap();
        s.pump(queue, mat, &self.buffer, budget, window)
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
        if s.feedback.record(
            enc,
            frame,
            &[(&self.buffer, feedback_bytes, 0)],
            (frame, generation),
        ) {
            s.cache.metrics.feedback_recorded += 1;
        } else {
            s.cache.metrics.feedback_ring_full += 1;
        }
        enc.clear_buffer(&self.buffer, 0, Some(feedback_bytes));
    }

    /// Actual installed pack identities for paired active feedback trials.
    pub(crate) fn probe_keys(&self) -> Vec<String> {
        self.stream.lock().unwrap().keys.iter().map(|key| {
            key.iter().map(|b| format!("{b:02x}")).collect()
        }).collect()
    }

    pub(crate) fn layout_info(&self) -> Layout {
        self.stream.lock().unwrap().cache.layout
    }

    pub fn report(&self) -> serde_json::Value {
        let limits = *DEVICE_LIMITS.lock().unwrap();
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
        let mut report = serde_json::json!({
            "sources":layout.sources, "scans":scans,
            "detail_fallback_sources":s.neutral_detail,
            "logical_layers":s.slice as usize + layout.sets(), "atlas_base":s.slice,
            "physical_layers":s.slice as usize + layout.slices,
            "all_scans_pageable":s.reader.is_some() && s.tail.is_empty() && s.pageable.iter().all(|&v| v)
                && !s.fallback.iter().any(|&v| v) && m.coarse as usize == layout.locked(),
            "fallback_sources":layout.sources.iter().enumerate().filter_map(|(i, name)| s.fallback[i].then_some(*name)).collect::<Vec<_>>(), "atlas_slices":layout.slices, "generation":s.cache.generation, "frames":m.frames, "views_read":s.cache.epoch,
            "samples":m.samples, "hits":m.hits, "misses":m.misses,"pressure":m.pressure,
            "physical_bytes":layout.atlas_bytes(),"table_and_feedback_bytes":layout.overhead(),
            "memory_ledger":layout.memory_ledger(),
            "demand_ledger":s.cache.demand_ledger(),
            "allocation_headroom":limits.allocation_headroom(
                layout, s.slice as usize + layout.slices, self.buffer.size(),
                UPLOAD_BUDGET.load(Ordering::Relaxed)),
            "backing":{
                "pageable_scans":s.pageable.iter().filter(|&&v| v).count(),
                "fallback_scans":s.fallback.iter().filter(|&&v| v).count(),
                "pending_tail_payload_bytes":s.tail.iter().map(|(_, bytes)| bytes.len()).sum::<usize>(),
                "outstanding_reads":s.outstanding,
                "retiring_reads":s.reader.as_ref().map_or(0, |worker| worker.retiring)
            },
            "pinned_pages":m.coarse,"resident_fine":slots,"fine_capacity":layout.slots()-layout.locked(),
            "atlas_mip1_slots":layout.slots() - layout.slices * SLOTS,
            "atlas_mip1_resident":s.cache.owners.iter().skip(MIP_START - layout.locked()).flatten().count(),
            "last_fine_demand":s.cache.direct.iter().enumerate()
                .filter(|(i, votes)| *i % vt::PAGES < vt::FINE && **votes != 0).count(),
            "resident_payload_bytes":(slots as u64+m.coarse)*vt::PAGE_BYTES as u64,
            "read_queue_cap":layout.read_limit(),"read_us":m.reads_us,"pending":s.outstanding,
            "evictions":m.evictions,"weighted_replacements":m.replacements, "stale":m.stale,"failed":m.failed,
            "upload_bytes":m.bytes,"uploaded_pages":m.uploads,"max_upload_bytes":m.peak,
            "pump_us":m.pump_us,"max_pump_us":m.max_us
        });
        // The VT stamp advances independently of the presentation clock.
        // Recording a copy does not mean that its map was accepted.
        report["feedback"] = serde_json::json!({
            "frame":s.frame, "recorded":m.feedback_recorded, "ring_full":m.feedback_ring_full,
            "last_observed":(s.last_feedback != 0).then_some(s.last_feedback),
            "visible_pixels":s.window.is_some(),
        });
        report["transfers"] = serde_json::json!({
            "texture_writes":m.texture_writes,"reader_empty":m.reader_empty,
            "page_budget_misses":m.page_budget_misses,"page_deadline_misses":m.page_deadline_misses,
            "retiring_reads":s.reader.as_ref().map_or(0, |worker| worker.retiring),
            "fill_frames":m.fill_frames,"fill_feedback_us":m.fill_feedback_us,
            "fill_total_us":m.fill_total_us,"batch_scratch_bytes":s.batch.row.capacity(),
        });
        report
    }
}

// Keep the level-zero layout stable for pinned, pilot, and city-only pages.
// Remaining expanded slot ids continue from the last level-zero slice.
fn physical_page(slot: usize) -> (u32, wgpu::Origin3d) {
    debug_assert!(slot < MIP_START + MIP_SLOTS);
    let (level, grid, index) = if slot < MIP_START {
        (0, GRID, slot)
    } else {
        (1, MIP_GRID, slot - MIP_START)
    };
    (level, wgpu::Origin3d {
        x: ((index % grid) * vt::PITCH) as u32,
        y: ((index / grid % grid) * vt::PITCH) as u32,
        z: (index / (grid * grid)) as u32,
    })
}

// BC5 and BC7 both store 16 bytes per 4 x 4 block. Each map of one
// physical page is PITCH/4 compressed rows, including the border blocks.
const MAP_BYTES: usize = vt::PITCH * vt::PITCH;
const ROW_BYTES: usize = 4 * vt::PITCH;
const BATCH_PAGES: usize = 8;

fn write_page_row(
    q: &wgpu::Queue, texture: &wgpu::Texture, layer: u32, first: usize, count: usize, data: &[u8],
) {
    let (mip_level, mut origin) = physical_page(first);
    origin.z += layer;
    let width = (count * vt::PITCH) as u32;
    debug_assert_eq!(data.len(), count * MAP_BYTES);
    debug_assert!(origin.x + width <= (vt::SIDE as u32 >> mip_level));
    q.write_texture(
        wgpu::TexelCopyTextureInfo {
            texture, mip_level, origin, aspect: wgpu::TextureAspect::All,
        },
        data,
        wgpu::TexelCopyBufferLayout {
            offset: 0, bytes_per_row: Some(width * 4), rows_per_image: None,
        },
        wgpu::Extent3d { width, height: vt::PITCH as u32, depth_or_array_layers: 1 },
    );
}

fn upload(queue: &wgpu::Queue, mat: &[wgpu::Texture; 3], layer: u32, slot: usize, bytes: &[u8]) {
    debug_assert_eq!(bytes.len(), vt::PAGE_BYTES);
    for (tex, data) in mat.iter().zip(bytes.chunks_exact(MAP_BYTES)) {
        write_page_row(queue, tex, layer, slot, 1, data);
    }
}

/// Hold a short run of admitted pages in publication order. A break in
/// that sequence, including a slice or mip transition, ends the run.
#[derive(Default)]
struct PageBatch {
    first: usize,
    pages: Vec<Vec<u8>>,
    row: Vec<u8>,
    writes: u32,
}

impl PageBatch {
    fn push(
        &mut self, q: &wgpu::Queue, mat: &[wgpu::Texture; 3], layer: u32,
        slot: usize, data: Vec<u8>,
    ) {
        debug_assert_eq!(data.len(), vt::PAGE_BYTES);
        if !self.pages.is_empty()
            && (slot != self.first + self.pages.len() || physical_page(slot).1.x == 0)
        {
            self.flush(q, mat, layer);
        }
        if self.pages.is_empty() { self.first = slot; }
        self.pages.push(data);
        if self.pages.len() == BATCH_PAGES {
            self.flush(q, mat, layer);
        }
    }

    fn flush(&mut self, q: &wgpu::Queue, mat: &[wgpu::Texture; 3], layer: u32) {
        let count = self.pages.len();
        if count == 0 { return; }
        if count == 1 {
            upload(q, mat, layer, self.first, &self.pages[0]);
        } else {
            let stride = count * ROW_BYTES;
            let size = count * MAP_BYTES;
            if self.row.is_empty() { self.row.resize(BATCH_PAGES * MAP_BYTES, 0); }
            for (map, texture) in mat.iter().enumerate() {
                let rows = &mut self.row[..size];
                for (x, page) in self.pages.iter().enumerate() {
                    let start = x * ROW_BYTES;
                    let src = &page[map * MAP_BYTES..(map + 1) * MAP_BYTES];
                    for (to, from) in rows.chunks_exact_mut(stride).zip(src.chunks_exact(ROW_BYTES)) {
                        to[start..start + ROW_BYTES].copy_from_slice(from);
                    }
                }
                write_page_row(q, texture, layer, self.first, count, rows);
            }
        }
        self.pages.clear();
        self.writes += 3;
    }
}

impl Stream {
    fn pump(
        &mut self,
        q: &wgpu::Queue,
        mat: &[wgpu::Texture; 3],
        table: &wgpu::Buffer,
        budget: u64,
        window: crate::upload::PumpWindow,
    ) -> (u64, u32) {
        let t = Instant::now();
        let idle_us = window.idle_us();
        let cache = &mut self.cache;
        self.feedback.collect(
            |meta| meta.0,
            |(frame, generation), words| {
                if generation == cache.generation && frame > self.last_feedback {
                    self.last_feedback = frame;
                    match &mut self.window {
                        Some(window) => cache.observe_demand(words, window.push(words)),
                        None => cache.observe(words),
                    }
                }
            },
        );
        if let Some(worker) = &mut self.reader {
            worker.drain_retired(cache);
        }
        let can_fill = self.tail.is_empty()
            && self.reader.as_ref().is_some_and(|worker| worker.retiring == 0);
        let (budget, time_us) = cache.fill_budget(budget, idle_us, can_fill, self.outstanding);
        let batch_fill = budget > MAX_UPLOAD;
        if batch_fill {
            cache.metrics.fill_frames += 1;
            cache.metrics.fill_feedback_us += t.elapsed().as_micros() as u64;
        }
        let mut count = 0u32;
        let layout = cache.layout;
        let table_bytes = layout.table();
        let limit = budget.saturating_sub(table_bytes) / vt::PAGE_BYTES as u64;
        let ready = !self.tail.is_empty() || self.reader.as_ref().is_some_and(|w| w.front.is_some());
        if limit == 0 && ready {
            cache.metrics.page_budget_misses += 1;
        }
        for attempt in 0..limit {
            // Feedback, cancellations and dispatch still run on expired
            // pumps. Only an otherwise empty turn gets a guaranteed attempt.
            if (window.bulk || attempt > 0) && (window.expired() || t.elapsed().as_micros() >= time_us) {
                if attempt == 0 && ready { cache.metrics.page_deadline_misses += 1; }
                break;
            }
            if let Some((id, bytes)) = self.tail.pop() {
                let slot = id / vt::PAGES * vt::PINNED + id % vt::PAGES - vt::FINE;
                upload(q, mat, self.slice, slot, &bytes);
                cache.table[id] = (slot + 1) as u32;
                cache.metrics.coarse += 1;
            } else {
                let Some(worker) = &mut self.reader else { break };
                let Some((id, data)) = worker.take_fine(cache, &self.keys, &mut self.outstanding)
                else { break };
                let Some(slot) = cache.admit(id) else {
                    continue;
                };
                if batch_fill {
                    self.batch.push(q, mat, self.slice, slot, data);
                } else {
                    upload(q, mat, self.slice, slot, &data);
                }
            }
            count += 1;
        }
        let writes = if batch_fill {
            self.batch.flush(q, mat, self.slice);
            std::mem::take(&mut self.batch.writes)
        } else {
            count * 3
        };
        let mut bytes = 0;
        if count > 0 {
            // Queue writes are ordered after previous submissions. Publish
            // all removals and replacements together, after all three maps.
            let words = match &mut self.resolved {
                Some(published) => published.update(layout, &cache.table),
                None => &cache.table,
            };
            q.write_buffer(table, layout.feedback(), bytemuck::cast_slice(words));
            bytes = table_bytes + count as u64 * vt::PAGE_BYTES as u64;
        }
        if let Some(worker) = &self.reader {
            worker.dispatch(cache, &self.keys, &mut self.outstanding);
        }
        let us = t.elapsed().as_micros() as u64;
        let m = &mut cache.metrics;
        m.frames += 1;
        m.pump_us += us;
        m.max_us = m.max_us.max(us);
        m.peak = m.peak.max(bytes);
        m.bytes += bytes;
        m.uploads += count as u64;
        m.texture_writes += u64::from(writes);
        if batch_fill { m.fill_total_us += us; }
        (bytes, writes + u32::from(count > 0))
    }
}

#[cfg(test)]
mod ledger_tests {
    use super::*;

    #[test]
    fn fifty_class_memory_ledger_counts_reserved_bytes_once() {
        static SOURCES: [&str; 50] = ["fixture"; 50];
        let layout = Layout { sources: &SOURCES, slices: 4, extra_level: true };
        let ledger = layout.memory_ledger();
        assert_eq!(layout.slots(), 3_076);
        assert_eq!(layout.locked(), 300);
        assert_eq!(ledger["page_payload_bytes"], vt::PAGE_BYTES as u64);
        assert_eq!(ledger["atlas_bytes"], 268_435_392_u64);
        assert_eq!(ledger["slot_payload_capacity_bytes"], 236_236_800_u64);
        assert_eq!(ledger["atlas_bytes_outside_slot_payloads"], 32_198_592_u64);
        let n = |key: &str| ledger[key].as_u64().unwrap();
        assert_eq!(n("slot_payload_capacity_bytes"),
            n("fine_payload_capacity_bytes") + n("pinned_payload_capacity_bytes"));
        assert_eq!(n("prefix_and_readback_bytes"),
            n("mapping_table_bytes") + n("feedback_words_bytes")
            + n("prefix_alignment_padding_bytes") + n("readback_ring_bytes") + n("readback_stamp_bytes"));
        let cap = DeviceLimits {
            array_layers: 12, texture_side: 4096, storage_bytes: 2 << 20, buffer_bytes: 4 << 20,
        };
        let bind = layout.bytes() + 32_000;
        let headroom = cap.allocation_headroom(layout, 9, bind, 4 << 20);
        assert_eq!(headroom["array_layers_headroom"], 3);
        assert_eq!(headroom["storage_binding_headroom_bytes"], (2 << 20) - bind);
        assert_eq!(headroom["ordinary_upload_headroom_bytes"],
            MAX_UPLOAD - layout.table() - vt::PAGE_BYTES as u64);
        assert_eq!(headroom["fits_device_and_upload_limits"], true);
        let overflow = cap.allocation_headroom(layout, 13, bind, 4 << 20);
        assert_eq!(overflow["array_layers_headroom"], 0);
        assert_eq!(overflow["fits_device_and_upload_limits"], false);
    }

    #[test]
    fn demand_ledger_distinguishes_old_residency_from_current_interest() {
        let mut cache = Residency::for_layout(PILOT_LAYOUT, 3);
        cache.table[vt::FINE] = 1;
        cache.table[0] = (PILOT_LAYOUT.locked() + 1) as u32;
        cache.table[1] = (PILOT_LAYOUT.locked() + 2) as u32;
        cache.owners[0] = Some(0);
        cache.owners[1] = Some(1);
        cache.epoch = 5;
        cache.last[0] = 4;
        cache.last[1] = 1;
        cache.direct[2] = 12;
        cache.weights[2] = 12;
        cache.weights[0] = 6;
        cache.wanted.push(2);
        cache.pending[2] = true;
        let report = cache.demand_ledger();
        assert_eq!(report["pinned_mapped"], 1);
        assert_eq!(report["fine_mapped"], 2);
        assert_eq!(report["fine_hot"], 1);
        assert_eq!(report["fine_free"], 1);
        assert_eq!(report["fine_demand_pages_still_missing"], 1);
        assert_eq!(report["latest_fine_direct_votes"], 12);
        assert_eq!(report["latest_inherited_votes"], 6);
        cache.retire();
        let after = cache.demand_ledger();
        assert_eq!(after["fine_mapped"], 2);
        assert_eq!(after["fine_hot"], 0);
        assert_eq!(after["fine_direct_demand_pages"], 0);
        assert_eq!(after["pending_pages"], 0);
    }
}

#[cfg(test)]
mod tests;

#[cfg(test)]
mod gpu_test;
