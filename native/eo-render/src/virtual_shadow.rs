//! Directional virtual shadows inside the normal frame. The near cascade
//! still defines the conservative caster volume and the fallback. Screen
//! depth votes asynchronously; an old vote can waste work, never supply depth.
#[allow(dead_code)] // not drawn yet
mod clipmap;
mod caster_receipts;
mod residency;

use crate::{Renderer, bounds, lighting, look};
#[cfg(test)]
use residency::CELLS;
use residency::{ALL_CELLS, Cache, Frame, SLOTS};
use std::sync::{
    Mutex,
    atomic::{AtomicU64, Ordering},
};

const COMMANDS: u32 = 512;
// Slot counts, overflow, terrain and LOD, then the two posed-list receipts.
const PROP_CLASSES: u64 = (SLOTS as u64 + 3) * 4;
const AGENT_CLASSES: u64 = PROP_CLASSES + 4;
const BIN_BYTES: u64 = AGENT_CLASSES + 4;
// Receiver histogram indexed by fine, coarse, static depth, posed depth,
// and overflow bits. The same 8x8 sample can qualify at both levels.
const SAMPLE_BINS: usize = 32;
const CLIP_COUNTS: usize = ALL_CELLS + SAMPLE_BINS;
const REQUEST_WORDS: usize = CLIP_COUNTS + 2; // clipmap address reads and repeats
const REQUEST_BYTES: u64 = REQUEST_WORDS as u64 * 4;
pub(crate) const VIEW_COUNT: u64 = SLOTS as u64;
pub(crate) const TABLE_ROWS: usize = residency::ROWS;
pub(crate) const CLIP_ROWS: usize = residency::CLIP_ROWS;
pub(crate) const CLIP_SPANS: &[f32] = &residency::CLIP_SPANS;
const TABLE_OFFSET: u64 = (look::LOOK_LX_OFFSET + 16 * look::LX_VSM) as u64;

/// The top half holds static depth and the bottom half holds poses.
/// Clear a whole region only if every tile in it will be drawn this pass.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum PageClear { Tiles, PosedHalf, Atlas }

impl PageClear {
    fn for_pages(pages: &[residency::Allocation], side: u32) -> Self {
        if pages.len() != SLOTS || side % 4 != 0 {
            return Self::Tiles;
        }
        let mut occupied = [false; SLOTS];
        for page in pages {
            if page.slot >= SLOTS || occupied[page.slot] {
                return Self::Tiles;
            }
            occupied[page.slot] = true;
        }
        if pages.iter().all(|p| p.redraw) { Self::Atlas } else { Self::PosedHalf }
    }

    fn per_tile(self, posed: bool) -> bool {
        self == Self::Tiles || (!posed && self == Self::PosedHalf)
    }
}

/// The rows of the look a plan writes: (first row, rows).
fn page_rows(plan: &residency::Plan, clip: bool) -> impl Iterator<Item = (usize, &[[f32; 4]])> {
    [Some((look::LX_VSM, &plan.table[..])), clip.then_some((look::LX_CLIP, &plan.clip[..]))].into_iter().flatten()
}

pub(crate) fn supported(options: &look::LookOptions) -> bool {
    options.virtual_shadow_maps && options.shadows && options.shadow_map >= 2048
}

/// Model error is measured in texels. Keep the existing C0 ceiling for
/// cascades and tighten it if any page sharing those commands is finer.
/// The guard on each side repeats the coverage of the adjacent page.
pub(crate) fn model_shadow_texels(mut texels: [f32; 3], page_layout: Option<(u32, bool)>) -> [f32; 3] {
    texels[0] = texels[0].min(6.0 / 760.0);
    if let Some((tile, clip)) = page_layout {
        let span = if clip { residency::CLIP_SPANS[0] } else { residency::SPANS[0] };
        texels[0] = texels[0].min(span / (tile - 2 * residency::BORDER) as f32);
    }
    texels
}

/// The input is the entire C0 command list, including casters that turn out
/// to overflow a page. Only the output list is capped at COMMANDS. Fixed-slot
/// input can have its sole live command at the very end of the object table.
fn page_limits(objects: u32, compact: bool, bound: Option<u32>) -> (u32, u32) {
    let input = if compact { bound.unwrap_or(objects).min(objects) } else { objects };
    let output = bound.unwrap_or(COMMANDS).min(COMMANDS);
    (input.div_ceil(64), output)
}

// The GPU publishes rejection before any receiver can sample the partial
// list. CPU confirmation of cache writes is a separate, delayed operation.
fn publish_overflow(enc: &mut wgpu::CommandEncoder, bins: &wgpu::Buffer, look: &wgpu::Buffer) {
    enc.copy_buffer_to_buffer(bins, SLOTS as u64 * 4, look, TABLE_OFFSET + 4, 4);
}

fn cull_source() -> String {
    format!(
        "{}\n{}",
        crate::wgsl!("look_shadow_draw.wgsl"),
        crate::wgsl!("virtual_shadow_cull.wgsl")
    )
}

fn source() -> String {
    let common = crate::wgsl!("look_common.wgsl");
    let (layout, _) = common.split_once("struct InteriorVolume").unwrap();
    format!("{layout}\n{}", crate::wgsl!("virtual_shadow.wgsl"))
}

#[derive(Clone, Copy)]
struct Ticket {
    frame: u64,
    origin: residency::Origin,
    eye: [f32; 3],
    axes: [[f32; 3]; 2],
    // The page a bit referred to at submission, before any slot reuse.
    cells: [Option<u16>; SLOTS],
    clip: bool,
    // Only a completed submission can confirm a cached depth write.
    written: [u64; SLOTS],
}

impl Ticket {
    fn new(serial: u64, frame: Frame) -> Self {
        Self {
            frame: serial,
            origin: frame.origin(),
            eye: frame.eye,
            axes: frame.axes,
            cells: [None; SLOTS],
            clip: frame.clip,
            written: [0; SLOTS],
        }
    }

    /// A delayed count is a hint about a receiver, never a cached depth.
    /// A basis change can move the entire grid many cells far from the
    /// world origin. Translate votes by the nearest whole-cell shift at
    /// the old eye. Using the current eye would erase real camera travel.
    /// Unknown offsets from that anchor can only affect page priority.
    /// The cache still rebuilds depth for the current sun and casters.
    fn vote_origin(self, frame: Frame) -> residency::Origin {
        let mut origin = self.origin;
        if self.axes != frame.axes {
            for axis in 0..2 {
                let delta = (0..3).map(|i| {
                    (f64::from(frame.axes[axis][i]) - f64::from(self.axes[axis][i])) * f64::from(self.eye[i])
                }).sum::<f64>();
                for (cell, &span) in origin.iter_mut().zip(frame.spans()) {
                    cell[axis] += (delta / f64::from(span)).round() as i32;
                }
            }
        }
        origin
    }
}

#[derive(Clone, Copy)]
struct Receipt {
    ticket: Ticket,
    votes: [u32; ALL_CELLS],
    samples: [u32; SAMPLE_BINS],
    clip_reads: [u32; 2],
    bins: CasterBins,
}

#[derive(Clone, Copy, Default)]
struct CasterBins {
    commands: [u32; SLOTS],
    terrain: u32,
    source_classes: [u32; 3],
}

impl CasterBins {
    fn decode(words: &[u32]) -> (u32, Self) {
        (words[SLOTS] & 0xff, Self {
            commands: words[..SLOTS].try_into().unwrap(),
            terrain: words[SLOTS + 1] & 0xff,
            source_classes: words[SLOTS + 2..SLOTS + 5].try_into().unwrap(),
        })
    }
}

impl Receipt {
    fn depth_samples(&self) -> serde_json::Value {
        let count = |mask: usize| -> u32 {
            self.samples
                .iter()
                .enumerate()
                .filter(|(i, _)| i & mask != 0)
                .map(|(_, n)| *n)
                .sum()
        };
        serde_json::json!({
            "frame": self.ticket.frame,
            "stride": 8,
            "candidates": self.samples.iter().sum::<u32>(),
            "mapped": count(3),
            "misses": self.samples.iter().sum::<u32>() - count(3),
            "fine": count(1),
            "coarse": count(2),
            "static_depth": count(4),
            "posed_depth": count(8),
            "overflow": count(16),
            "clipmap_address_reads": self.clip_reads[0],
            "clipmap_repeated_reads": self.clip_reads[1],
            "scope": "Unbiased depth feedback. Fine is the requested level, coarse includes fallback levels. Reads count sampled page addresses before PCF.",
        })
    }
}

// CPU-only copy of the table sent to Look. Decode only on a status
// request. The GPU overwrites the overflow word later in the encoder.
struct EncodedTable {
    serial: u64,
    source_epoch: u64,
    table: residency::Table,
    clip: Option<residency::ClipTable>,
    mapped: usize,
    feedback_recorded: Option<bool>,
}

impl EncodedTable {
    fn new(serial: u64, source_epoch: u64, plan: &residency::Plan) -> Self {
        Self {
            serial,
            source_epoch,
            table: plan.table,
            clip: (plan.table[0][2] == residency::CLIP_SPANS[0]).then_some(plan.clip),
            mapped: plan.pages.len(),
            feedback_recorded: None,
        }
    }

    // Decode the exact nibble order of lk_virtual_page. Each level has
    // 64 cells. Both cell indices and slots start at zero.
    fn pairs(&self) -> Option<Vec<[usize; 2]>> {
        if !(1..=SLOTS).contains(&self.mapped) {
            return None;
        }
        let mut pairs = Vec::with_capacity(self.mapped);
        let mut used = 0u32;
        let words = self.clip.as_ref().map_or(&self.table[4..], |rows| &rows[3..]);
        for (word, &value) in words.iter().flatten().enumerate() {
            if f32::from(value as u16) != value {
                return None;
            }
            for nibble in 0..4 {
                let address = ((value as usize) >> (4 * nibble)) & 15;
                if address == 0 {
                    continue;
                }
                let slot = address - 1;
                if slot >= SLOTS || used & (1 << slot) != 0 {
                    return None;
                }
                used |= 1 << slot;
                pairs.push([4 * word + nibble, slot]);
            }
        }
        (pairs.len() == self.mapped).then_some(pairs)
    }
}

// Lifetime totals survive camera cuts. Plans describe submitted work. Only
// accepted, distinct GPU receipts contribute receiver samples, even when a
// delayed table informs several plans.
#[derive(Default)]
struct Totals {
    plans: u64,
    awaiting_feedback: u64,
    requested: u64,
    mapped: u64,
    allocations: u64,
    invalidated: u64,
    evicted: u64,
    caster_changes: u64,
    static_redraws: u64,
    clear_draws: u64,
    atlas_clears: u64,
    receipts: u64,
    samples: [u64; SAMPLE_BINS],
    clip_reads: [u64; 2],
}

impl Totals {
    fn report(&self, held: u64) -> serde_json::Value {
        let count = |mask: usize| self.samples.iter().enumerate()
            .filter(|(i, _)| i & mask != 0).map(|(_, n)| *n).sum::<u64>();
        let candidates: u64 = self.samples.iter().sum();
        let hits = count(3);
        serde_json::json!({
            "plans":self.plans, "awaiting_feedback":self.awaiting_feedback,
            "requested":self.requested, "mapped":self.mapped, "unmapped":self.requested-self.mapped,
            "allocations":self.allocations, "invalidated":self.invalidated, "evicted":self.evicted, "held":held,
            "caster_changes":self.caster_changes, "static_redraws":self.static_redraws,
            "clear_draws":self.clear_draws, "atlas_clears":self.atlas_clears,
            "static_reuse":self.mapped-self.static_redraws, "posed_redraws":self.mapped,
            "receipts":self.receipts, "depth_samples":{"stride":8, "candidates":candidates,
                "mapped":hits, "misses":candidates-hits, "overflow":count(16),
                "clipmap_address_reads":self.clip_reads[0], "clipmap_repeated_reads":self.clip_reads[1]},
            "scope":"Cumulative since atlas creation, including warmup. Page requests include C0 exclusions. Depth samples use returned GPU feedback only."
        })
    }
}

#[derive(Default)]
struct State {
    frame: u64,
    current: Option<Frame>,
    previous: Option<Frame>,
    cache: Cache,
    last: Option<Receipt>,
    cutoff: u64,
    generation: [u64; SLOTS],
    confirmed: [u64; SLOTS],
    overflow: u32,
    pending: Option<Ticket>,
    encoded: Option<EncodedTable>,
    stats: serde_json::Value,
    totals: Totals,
}

impl State {
    fn invalidate(&mut self) {
        self.cutoff = self.frame;
        self.cache = Cache::default();
        self.previous = None;
        self.last = None;
        self.stats = serde_json::json!({"active":false});
        self.pending = None;
        self.encoded = None;
        self.generation.fill(0);
        self.confirmed.fill(0);
        self.overflow = 0;
    }

    /// `invalidate`, counted when it drops resident pages.
    fn drop_for(&mut self, cause: &'static str) {
        let held = self.cache.held();
        if held > 0 {
            self.totals.invalidated += held;
            crate::cache_log::note("sun_pages", cause, held);
        }
        self.invalidate();
        self.stats["fallback_reason"] = cause.into();
    }

    fn begin_frame(&mut self, current: Option<Frame>) -> u64 {
        self.encoded = None;
        if let Some(frame) = current {
            if self.previous.is_some_and(|last| frame.clip != last.clip) {
                // A feedback cell changes world span when the page layout
                // switches. Retire queued votes as well as cached depths.
                self.drop_for("page layout changed");
            } else if self.previous.is_some_and(|last| frame.cut(last)) {
                self.drop_for("camera cut");
            }
            self.previous = Some(frame);
        }
        self.frame += 1;
        if current.is_none() {
            self.drop_for("no projection");
        }
        self.frame
    }

    fn receive(&mut self, ticket: Ticket, words: &[u32]) {
        if ticket.frame <= self.cutoff
            || self.last.as_ref().is_some_and(|old| ticket.frame <= old.ticket.frame)
        {
            return;
        }
        let (overflow, bins) = CasterBins::decode(&words[REQUEST_WORDS..]);
        self.overflow = overflow;
        for (slot, (dst, src)) in self.confirmed.iter_mut().zip(ticket.written).enumerate() {
            if self.overflow & (1 << slot) == 0 {
                *dst = (*dst).max(src);
            }
        }
        self.totals.receipts += 1;
        for (n, &value) in self.totals.samples.iter_mut().zip(&words[ALL_CELLS..CLIP_COUNTS]) {
            *n += u64::from(value);
        }
        for (n, &value) in self.totals.clip_reads.iter_mut().zip(&words[CLIP_COUNTS..REQUEST_WORDS]) {
            *n += u64::from(value);
        }
        self.last = Some(Receipt {
            ticket,
            votes: words[..ALL_CELLS].try_into().unwrap(),
            samples: words[ALL_CELLS..CLIP_COUNTS].try_into().unwrap(),
            clip_reads: words[CLIP_COUNTS..REQUEST_WORDS].try_into().unwrap(),
            bins,
        });
    }

    fn table_status(&self, owner: u64, epoch: u64) -> Option<serde_json::Value> {
        self.current_table(owner, epoch, None)
    }

    fn current_table(&self, owner: u64, epoch: u64, mut ticket: Option<&mut Ticket>) -> Option<serde_json::Value> {
        let encoded = self.encoded.as_ref()?;
        let recorded = encoded.feedback_recorded?;
        let frame = self.current?;
        if encoded.serial != self.frame || encoded.serial <= self.cutoff
            || self.previous != Some(frame) || encoded.source_epoch != epoch
            || self.pending.is_some()
        {
            return None;
        }
        let origin = frame.origin();
        let uploaded = match (&encoded.clip, frame.clip) {
            (Some(rows), true) => &rows[..3],
            (None, false) => &encoded.table[3..4],
            _ => return None,
        };
        if origin[..frame.spans().len()].iter().flatten().zip(uploaded.iter().flatten())
            .any(|(&v, &sent)| sent != v as f32)
        {
            return None;
        }
        let pairs = encoded.pairs()?;
        let mut redraw = 0u32;
        for &[cell, slot] in &pairs {
            let changed = self.generation[slot] != self.confirmed[slot];
            if changed {
                redraw |= 1 << slot;
            }
            if let Some(t) = ticket.as_deref_mut() {
                t.cells[slot] = Some(cell as u16);
                if changed { t.written[slot] = self.generation[slot]; }
            }
        }
        // Only redrawn slots can overflow. A stamped PCF result proves
        // that particular slot passed the same-submit GPU mask.
        Some(serde_json::json!({
            "owner":owner, "serial":encoded.serial, "source_epoch":epoch,
            "source_epoch_scope":"First plan using this atlas source after global invalidation. Content identity must be checked separately.",
            "eye":frame.eye, "forward":frame.forward, "view_proj_columns":frame.vp,
            "axes":frame.axes, "origin":&origin[..frame.spans().len()], "span_m":frame.spans(),
            "cell_slots":pairs, "static_redraw_mask":redraw,
            "overflow_mask":(redraw == 0).then_some(0u32),
            "feedback_recorded":recorded,
        }))
    }

    fn overflow_receipt(&self, owner: u64) -> Option<serde_json::Value> {
        let ticket = self.hints()?.ticket;
        Some(serde_json::json!({
            "owner":owner, "serial":ticket.frame, "mask":self.overflow,
        }))
    }

    fn hints(&self) -> Option<Receipt> {
        self.last
            .filter(|r| self.frame - r.ticket.frame <= bounds::FEEDBACK_SLOTS as u64)
    }
}

/// Diagnostic only. The cluster and sun lists use independent serials.
#[derive(Clone, Copy)]
pub(crate) struct DepthRequest {
    owner: u64,
    serial: u64,
}

pub(crate) struct DepthStamp {
    pub(crate) vp: residency::Matrix,
    ticket: Ticket,
    owner: u64,
    tile: u32,
    table: serde_json::Value,
}

impl DepthStamp {
    pub(crate) const BYTES: u64 = BIN_BYTES;

    pub(crate) fn read(self, bytes: &[u8]) -> anyhow::Result<serde_json::Value> {
        anyhow::ensure!(bytes.len() as u64 == BIN_BYTES, "incomplete virtual sun bins");
        let words = bytemuck::pod_collect_to_vec::<_, u32>(bytes);
        let (overflow, bins) = CasterBins::decode(&words);
        for (slot, &n) in bins.commands.iter().enumerate() {
            anyhow::ensure!(n == 0 || self.ticket.written[slot] != 0, "unexpected virtual sun commands");
            anyhow::ensure!((n > COMMANDS) == (overflow & (1 << slot) != 0),
                "virtual sun overflow disagrees with commands");
        }
        Ok(serde_json::json!({
            "layout": if self.ticket.clip { "clipmap" } else { "two_level" },
            "tile_px": self.tile, "border_px": residency::BORDER, "table": self.table,
            "overflow_mask": overflow, "caster_feedback": bins.report(self.owner, &self.ticket, overflow),
        }))
    }
}

impl State {
    fn depth_stamp(&self, request: DepthRequest, owner: u64, epoch: u64, tile: u32) -> Option<DepthStamp> {
        if owner != request.owner || self.frame != request.serial { return None; }
        let view = self.current?;
        let mut ticket = Ticket::new(self.frame, view);
        let table = self.current_table(owner, epoch, Some(&mut ticket))?;
        Some(DepthStamp { vp: view.vp, ticket, owner, tile, table })
    }
}

impl Maps {
    pub(crate) fn request_depth(&self) -> Option<DepthRequest> {
        let state = self.state.lock().unwrap();
        state.pages.current?;
        Some(DepthRequest { owner: self.owner, serial: state.pages.frame.checked_add(1)? })
    }

    pub(crate) fn depth_stamp(&self, request: DepthRequest) -> Option<DepthStamp> {
        let state = self.state.lock().unwrap();
        state.pages.depth_stamp(request, self.owner, self.epoch.current(), self.tile)
    }

    /// Use this submission's bins even if the normal feedback ring is full.
    /// Never feed this diagnostic read back into the residency algorithm.
    pub(crate) fn copy_depth_bins(&self, enc: &mut wgpu::CommandEncoder, dst: &wgpu::Buffer, offset: u64) {
        enc.copy_buffer_to_buffer(&self.bins, 0, dst, offset, BIN_BYTES);
    }
}

struct MapsState {
    pages: State,
    feedback: bounds::Feedback<Ticket>,
}

// A revision is the first plan serial to see a source after a global
// invalidation. Upload pumps may split the same data into many writes
// between plans. Zero revokes the old source immediately, including while
// the renderer has no active projection. Only an active plan can publish.
#[derive(Default)]
struct SourceEpoch(AtomicU64);

impl SourceEpoch {
    fn invalidate(&self) {
        self.0.store(0, Ordering::Release);
    }

    fn current(&self) -> u64 {
        self.0.load(Ordering::Acquire)
    }

    // The maps state lock serializes plans. A concurrent invalidation
    // after this point must stay pending for the next plan.
    fn publish(&self, serial: u64) -> u64 {
        debug_assert_ne!(serial, 0);
        match self.0.compare_exchange(0, serial, Ordering::AcqRel, Ordering::Acquire) {
            Ok(_) => serial,
            Err(epoch) => epoch,
        }
    }
}

pub(crate) struct Maps {
    owner: u64,
    state: Mutex<MapsState>,
    epoch: SourceEpoch,
    moved: Mutex<Vec<crate::shadow_local::Bounds>>,
    spared: std::sync::atomic::AtomicBool,
    tile: u32,
    clear: wgpu::RenderPipeline,
    gather: wgpu::ComputePipeline,
    counts: wgpu::Buffer,
    cull: wgpu::ComputePipeline,
    bins: wgpu::Buffer,
    draws: wgpu::Buffer,
    indirect_count: bool,
}

impl Maps {
    pub fn new(d: &wgpu::Device, side: u32) -> Self {
        let module = d.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("virtual_shadow.wgsl"),
            source: wgpu::ShaderSource::Wgsl(source().into()),
        });
        let gather = d.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("sun receiver requests"),
            layout: None,
            module: &module,
            entry_point: Some("request_pages"),
            compilation_options: Default::default(),
            cache: None,
        });
        let clear = d.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("clear sun page"),
            layout: None,
            vertex: wgpu::VertexState {
                module: &module,
                entry_point: Some("clear_page"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            primitive: Default::default(),
            depth_stencil: Some(wgpu::DepthStencilState {
                format: look::SHADOW_FORMAT,
                depth_write_enabled: Some(true),
                depth_compare: Some(wgpu::CompareFunction::Always),
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: Default::default(),
            fragment: None,
            multiview_mask: None,
            cache: None,
        });
        let counts = d.create_buffer(&wgpu::BufferDescriptor {
            label: Some("sun page votes"),
            size: REQUEST_BYTES,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let shader = d.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("virtual_shadow_cull.wgsl"),
            source: wgpu::ShaderSource::Wgsl(cull_source().into()),
        });
        let cull = d.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("sun page cull"),
            layout: None,
            module: &shader,
            entry_point: Some("bin_pages"),
            compilation_options: Default::default(),
            cache: None,
        });
        let indirect = |label, size| {
            d.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size,
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::INDIRECT
                    | wgpu::BufferUsages::COPY_SRC
                    | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        };
        let bins = indirect("sun page counts", BIN_BYTES);
        let draws = indirect(
            "sun page commands",
            SLOTS as u64 * u64::from(COMMANDS) * crate::DRAW_ARGS_BYTES,
        );
        let state = MapsState {
            pages: State::default(),
            feedback: bounds::Feedback::new(d, REQUEST_BYTES + BIN_BYTES),
        };
        static NEXT_OWNER: AtomicU64 = AtomicU64::new(1);
        Self {
            owner: NEXT_OWNER.fetch_add(1, Ordering::Relaxed),
            state: Mutex::new(state),
            epoch: SourceEpoch::default(),
            moved: Default::default(),
            spared: Default::default(),
            tile: side / 4,
            clear,
            gather,
            counts,
            cull,
            bins,
            draws,
            indirect_count: d
                .features()
                .contains(wgpu::Features::MULTI_DRAW_INDIRECT_COUNT),
        }
    }

    pub fn buffer_bytes(&self) -> u64 {
        self.draws.size()
            + REQUEST_BYTES
            + BIN_BYTES
            + (REQUEST_BYTES + BIN_BYTES + 16).next_multiple_of(wgpu::MAP_ALIGNMENT) * bounds::FEEDBACK_SLOTS as u64
            + 16
    }

    /// (`--local-shadow-updates`) Casters changed within these bounds only.
    pub fn moved(&self, b: crate::shadow_local::Bounds) {
        let mut moved = self.moved.lock().unwrap();
        if moved.len() >= 256 {
            moved.clear();
            self.source_changed();
        } else {
            moved.push(b);
        }
    }

    /// (`--local-shadow-updates`) A write that could not change a page's casters.
    pub fn spare(&self) {
        self.spared.store(true, Ordering::Relaxed);
    }

    pub fn source_changed(&self) {
        self.epoch.invalidate();
    }

    pub fn cut(&self) {
        let mut state = self.state.lock().unwrap();
        state.pages.drop_for("camera cut");
        state.pages.current = None;
        self.source_changed();
    }

    /// Return the allocated tile size and current level choice so the
    /// caster cull does not have to resample the live layout toggle.
    pub fn update(
        &self,
        vp: [[f32; 4]; 4],
        sun: [f64; 3],
        eye: [f32; 3],
        forward: [f32; 3],
        copy_step: f32,
        sloped: bool,
    ) -> (u32, bool) {
        let clip = crate::sun_rule::clipmap_on();
        let [x, y, _] = eo_look::shadow::light_basis(sun);
        let mut state = self.state.lock().unwrap();
        // A Look upload clears LX_VSM even if the camera is unchanged.
        state.pages.encoded = None;
        state.pages.pending = None;
        state.pages.stats = serde_json::Value::Null;
        state.pages.current = Some(Frame {
            vp,
            axes: [x, y].map(|a| a.map(|v| v as f32)),
            eye,
            forward,
            copy_step,
            sloped,
            clip,
        });
        (self.tile, clip)
    }
}

impl Renderer {
    pub fn virtual_shadow_stats(&self) -> serde_json::Value {
        let report = |mut stats: serde_json::Value, across_views| {
            use crate::shadow_bounds::keep;
            stats["retention"] = keep::retention_status(
                &stats, keep::asked(), keep::on(), self.shadow_casters.is_some(), across_views,
            );
            stats
        };
        let Some(maps) = &self.look.virtual_maps else {
            let options = &self.look.options;
            let reason = if !options.virtual_shadow_maps { "disabled" }
                else if !options.shadows { "shadows_disabled" }
                else if options.shadow_map < 2048 { "atlas_too_small" }
                else { "unavailable" };
            return report(serde_json::json!({"allocated":false,"active":false,"fallback_reason":reason}), false);
        };
        let state = maps.state.lock().unwrap();
        let pages = &state.pages;
        let epoch = maps.epoch.current();
        let stale = pages.encoded.as_ref().is_some_and(|t| t.source_epoch != epoch);
        let mut stats = if stale {
            serde_json::json!({"active":false,"fallback_reason":"source_changed"})
        } else if pages.stats.is_null() {
            serde_json::json!({"active":false,"fallback_reason":"awaiting_receiver_pass"})
        } else {
            pages.stats.clone()
        };
        let reported = !stale && !pages.stats.is_null();
        stats["totals"] = pages.totals.report(pages.cache.held());
        let table = pages.table_status(maps.owner, epoch).unwrap_or(serde_json::Value::Null);
        stats["c0_table"] = serde_json::Value::Null;
        if pages.current.is_some_and(|f| f.clip) {
            stats["clipmap_table"] = table;
        } else {
            stats["c0_table"] = table;
        }
        // These are the bins for one completed submission, never the
        // current page table. Kept static pages do not submit new commands.
        stats["caster_feedback"] = if reported {
            pages.caster_feedback(maps.owner).unwrap_or(serde_json::Value::Null)
        } else {
            serde_json::Value::Null
        };
        stats["overflow_receipt"] = pages.overflow_receipt(maps.owner).filter(|_| reported)
            .unwrap_or(serde_json::Value::Null);
        let keep = pages.cache.keep;
        drop(state);
        stats["agent_atlas_mask"] = (stats["active"] == true
            && self.agents.get().is_some_and(|a| a.shadow_atlas_active())).into();
        stats["allocated"] = true.into();
        stats["atlas_bytes"] = (2 * u64::from(self.look.options.shadow_map).pow(2)).into();
        stats["tile_px"] = maps.tile.into();
        stats["capacity"] = SLOTS.into();
        stats["caster_capacity_per_page"] = COMMANDS.into();
        stats["buffers_bytes"] = (maps.buffer_bytes() + 256 * VIEW_COUNT).into();
        report(stats, keep)
    }

    pub(crate) fn invalidate_shadow_sources(&self) {
        if let Some(maps) = &self.look.virtual_maps {
            maps.source_changed();
        }
    }

    pub(crate) fn encode_virtual_depth(
        &self,
        enc: &mut wgpu::CommandEncoder,
        receivers: bool,
        ts: lighting::Ts<'_>,
    ) {
        let idle = |enc: &mut wgpu::CommandEncoder| {
            lighting::empty_span(enc, ts, lighting::Q_VSM_CULL, "sun page cull idle");
            lighting::empty_span(enc, ts, lighting::Q_VSM_DEPTH, "sun pages idle")
        };
        let Some(maps) = &self.look.virtual_maps else {
            return idle(enc);
        };
        let start = std::time::Instant::now();
        let mut state = maps.state.lock().unwrap();
        let MapsState { pages: st, feedback } = &mut *state;
        let compact = self.look.options.vsm_compact_receivers
            && self.look.compiled_features().vsm_compact_receivers;
        let rect = self.props.get().and_then(|p| p.projected_shadow_rect(compact));
        let disabled = if self.planet_scene().is_some() {
            Some("regional_view")
        } else if self.look.encoded_shadow_mask() & 1 == 0 {
            Some("no_current_c0")
        } else if rect.is_some() && !compact {
            Some("projected_c0")
        } else if !receivers {
            Some("no_receiver_pass")
        } else if st.current.is_none() {
            Some("no_projection")
        } else {
            None
        };
        let frame = st.current.filter(|_| disabled.is_none());
        let serial = st.begin_frame(frame);
        let Some(frame) = frame else {
            // Also cover encodes with no intervening Look upload.
            self.queue
                .write_buffer(self.look.look_buffer(), TABLE_OFFSET, &[0; 16]);
            st.stats = serde_json::json!({"active":false, "projected_points":rect.is_some(),
                "projected_c0_rect":rect, "fallback_reason":disabled});
            return idle(enc);
        };
        feedback.collect(|t| t.frame, |t, words| st.receive(t, words));
        // Votes expire when readback stalls.
        let hints = st.hints();
        let (origin, mut counts) = hints
            .map(|r| (r.ticket.vote_origin(frame), r.votes))
            .unwrap_or((frame.origin(), [0; ALL_CELLS]));
        // Filter only this submission. Keep voting through a fully blocked
        // frame so leaving the swept crop does not require another warmup.
        let excluded = rect.map(|area| {
            frame.reserve_c0(self.look.options.shadow_map, area, origin, &mut counts)
        }).unwrap_or_default();
        let source_epoch = maps.epoch.publish(serial);
        let keeping = self.shadow_casters.as_ref().filter(|_| crate::shadow_bounds::keep::on());
        st.cache.keep = keeping.is_some();
        // (`--local-shadow-updates`) drop what moved casters can reach, keep the rest
        let moved = std::mem::take(&mut *maps.moved.lock().unwrap());
        let spared = maps.spared.swap(false, Ordering::Relaxed);
        if spared || !moved.is_empty() {
            let dropped = st.cache.drop_touching(frame.axes, maps.tile, &moved);
            if dropped > 0 {
                st.totals.invalidated += dropped;
                crate::cache_log::note("sun_pages", "moved vertices", dropped);
            }
            let held = st.cache.held();
            if held > 0 {
                crate::cache_log::note("sun_pages", "kept", held);
            }
        }
        let mut plan = st.cache.plan(
            frame,
            source_epoch,
            maps.tile,
            origin,
            &counts,
        );
        let mut ticket = Ticket::new(serial, frame);
        let mut views = [[0f32; 64]; SLOTS];
        let mut held = keeping.filter(|_| !plan.pages.is_empty()).map(|b| {
            let planes = self.look.shadow_cull_planes().0;
            (b.lock().unwrap(), planes)
        });
        for page in &mut plan.pages {
            let i = page.slot;
            ticket.cells[i] = Some(page.cell as u16);
            let view = page.view(&frame, maps.tile);
            let mut stale = page.redraw;
            if let Some((b, planes)) = &mut held {
                // every input of the depth: the matrix and copy step's bits,
                // the pipeline, and what the bounds' copy says would be drawn
                let mut words = [0u32; 17];
                for (w, v) in words.iter_mut().zip(view.as_flattened().iter().chain([&frame.copy_step])) {
                    *w = v.to_bits();
                }
                stale = stale || !b.page_unchanged(i, words, frame.sloped, &planes[..6]);
                if stale {
                    b.page_drawn(i, words, frame.sloped, &planes[..6]);
                }
            }
            if stale {
                if page.redraw {
                    st.totals.allocations += 1;
                } else {
                    st.totals.caster_changes += 1;
                }
                st.generation[i] = serial;
            }
            page.redraw = st.confirmed[i] != st.generation[i];
            if page.redraw {
                ticket.written[i] = st.generation[i];
            }
            views[i][..16].copy_from_slice(&view.as_flattened()[..]);
            views[i][16] = frame.copy_step;
            views[i][17] = u32::from(page.redraw) as f32;
            views[i][19] = 1.; // posed atlas visibility applies even when the static half was kept
        }
        drop(held);
        views[0][18] = u32::from(self.compact) as f32;
        st.pending = Some(ticket);
        for (row, rows) in page_rows(&plan, frame.clip) {
            self.queue.write_buffer(self.look.look_buffer(), (look::LOOK_LX_OFFSET + 16 * row) as u64, bytemuck::cast_slice(rows));
        }
        st.encoded = (!plan.pages.is_empty()).then(|| EncodedTable::new(serial, source_epoch, &plan));
        let redraws = plan.pages.iter().filter(|p| p.redraw).count();
        if redraws > 0 {
            crate::cache_log::note("sun_pages", "drawn", redraws as u64);
        }
        if let Some(b) = self.shadow_casters.as_ref().filter(|_| keeping.is_none()) {
            b.lock().unwrap().forget_pages();
        }
        let (cull_groups, commands) = if redraws == 0 {
            (0, 0)
        } else {
            let bound = self.page_caster_bound(redraws as u32, COMMANDS);
            page_limits(self.object_count, self.compact, bound)
        };
        let reason = if excluded.invalid {
            Some("invalid_c0_projection")
        } else if excluded.cells > 0 {
            Some("projected_c0_overlap")
        } else if hints.is_none() {
            Some("awaiting_feedback")
        } else if plan.pages.is_empty() {
            Some("no_current_requests")
        } else {
            None
        };
        let clear = PageClear::for_pages(&plan.pages, self.look.options.shadow_map);
        let clear_draws = match clear {
            PageClear::Tiles => plan.pages.len() + redraws,
            PageClear::PosedHalf => 1 + redraws,
            PageClear::Atlas => 0,
        };
        st.totals.clear_draws += clear_draws as u64;
        st.totals.atlas_clears += u64::from(clear == PageClear::Atlas);
        st.totals.plans += 1;
        st.totals.awaiting_feedback += u64::from(hints.is_none());
        st.totals.requested += (plan.requests + excluded.cells) as u64;
        st.totals.mapped += plan.pages.len() as u64;
        st.totals.evicted += plan.replacements;
        st.totals.invalidated += plan.invalidated;
        st.totals.static_redraws += redraws as u64;
        st.stats = serde_json::json!({"active":!plan.pages.is_empty(),
            "requested":plan.requests + excluded.cells,"mapped":plan.pages.len(),
            "projected_points":rect.is_some(),"projected_c0_rect":rect,
            "projected_c0_cells":excluded.cells,"projected_c0_votes":excluded.votes,
            "fallback_reason":reason, "clear_draws":clear_draws, "atlas_clear":clear == PageClear::Atlas,
            "static_redraws":redraws,"posed_redraws":plan.pages.len(),"evicted":plan.evictions,
            "cull_workgroups":cull_groups,"draw_limit_per_page":commands,
            "receivers":plan.receivers + excluded.votes,"covered":plan.covered,"feedback_age":hints.map(|r|serial-r.ticket.frame),
            "depth_samples":hints.as_ref().map(Receipt::depth_samples),
            "last_overflow_pages":hints.map_or(0, |_| st.overflow.count_ones()),
            "prepare_us":start.elapsed().as_micros() as u64});
        st.stats["layout"] = (if frame.clip { "clipmap" } else { "two_level" }).into();
        st.stats["levels"] = frame.spans().len().into();
        st.stats["static_reuse"] = (plan.pages.len() - redraws).into();
        drop(state);
        enc.clear_buffer(&maps.bins, 0, None);
        if plan.pages.is_empty() {
            return idle(enc);
        }
        self.queue.write_buffer(
            self.look.shadow_view_buffer(),
            3 * 256,
            bytemuck::cast_slice(&views),
        );
        if cull_groups > 0 {
            if !maps.indirect_count {
                enc.clear_buffer(&maps.draws, 0, None);
            }
            let resources = [
                &self.object_buf,
                self.look.sun_commands(),
                self.look.shadow_counter_buffer(),
                self.look.shadow_view_buffer(),
                &maps.draws,
                &maps.bins,
            ];
            let entries = std::array::from_fn::<_, 6, _>(|i| wgpu::BindGroupEntry {
                binding: i as u32 + 1,
                resource: resources[i].as_entire_binding(),
            });
            let bg = self
                .gpu_device()
                .create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("sun page cull"),
                    layout: &maps.cull.get_bind_group_layout(0),
                    entries: &entries,
                });
            {
                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("sun page cull"),
                    timestamp_writes: lighting::compute_writes(ts, lighting::Q_VSM_CULL),
                });
                pass.set_pipeline(&maps.cull);
                pass.set_bind_group(0, &bg, &[]);
                pass.dispatch_workgroups(cull_groups, 1, 1);
            }
            publish_overflow(enc, &maps.bins, self.look.look_buffer());
        } else {
            lighting::empty_span(enc, ts, lighting::Q_VSM_CULL, "sun pages cached");
        }
        // (`--posed-page-cull`) each page's own prop lists, from cascade 0's
        let pages = plan.pages.iter().fold(0u32, |m, p| m | 1 << p.slot);
        let own_lists = self.props.get().is_some_and(|p| p.encode_page_cull(self.gpu_device(), &self.queue, enc, self.look.shadow_view_buffer(), &views, pages));
        if own_lists && let Some(cull) = self.props.get().and_then(|p| p.page_cull()) {
            cull.copy_caster_classes(enc, &maps.bins, PROP_CLASSES);
        }
        let own_grass = self.groundcover.encode_page_cull(self.gpu_device(), &self.queue, enc, &self.look, pages);
        let own_people = self.agents.get().is_some_and(|a| a.encode_page_cull(&self.queue, enc, pages));
        if own_people && let Some(cull) = self.agents.get().and_then(|a| a.page_cull()) {
            cull.copy_caster_classes(enc, &maps.bins, AGENT_CLASSES);
        }
        let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("virtual sun pages"),
            color_attachments: &[],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: &self.look.shadow_layer_views()[3],
                depth_ops: Some(wgpu::Operations {
                    load: if clear == PageClear::Atlas { wgpu::LoadOp::Clear(1.) } else { wgpu::LoadOp::Load },
                    store: wgpu::StoreOp::Store,
                }),
                stencil_ops: None,
            }),
            timestamp_writes: lighting::render_writes(ts, lighting::Q_VSM_DEPTH),
            occlusion_query_set: None,
            multiview_mask: None,
        });
        if clear == PageClear::PosedHalf {
            // Full viewport, with the retained static rows outside the scissor.
            pass.set_scissor_rect(0, 2 * maps.tile, 4 * maps.tile, 2 * maps.tile);
            pass.set_pipeline(&maps.clear);
            pass.draw(0..3, 0..1);
        }
        for posed in [false, true] {
            for page in plan.pages.iter().filter(|p| posed || p.redraw) {
                let view = 3 + page.slot;
                let (x, y) = page.rect(maps.tile, posed);
                pass.set_viewport(
                    x as f32,
                    y as f32,
                    maps.tile as f32,
                    maps.tile as f32,
                    0.,
                    1.,
                );
                pass.set_scissor_rect(x, y, maps.tile, maps.tile);
                if clear.per_tile(posed) {
                    pass.set_pipeline(&maps.clear);
                    pass.draw(0..3, 0..1);
                }
                if posed {
                    self.groundcover
                        .draw_page_shadow(&mut pass, own_grass.then_some(page.slot), view, &self.look);
                    if let Some(a) = self.agents.get() {
                        a.draw_page_shadow(&mut pass, own_people.then_some(page.slot), view, &self.look);
                    }
                    if let Some(p) = self.props.get() {
                        if own_lists {
                            p.draw_page_shadow(&mut pass, page.slot, view, &self.look);
                        } else {
                            p.draw_shadow_view(&mut pass, 0, view, &self.look);
                        }
                    }
                } else {
                    self.look
                        .bind_casters(&mut pass, view, &self.vertex_buf, &self.index_buf);
                    let offset = page.slot as u64 * u64::from(COMMANDS) * crate::DRAW_ARGS_BYTES;
                    if commands == 0 || cull_groups == 0 {
                        continue;
                    }
                    if maps.indirect_count {
                        pass.multi_draw_indexed_indirect_count(
                            &maps.draws,
                            offset,
                            &maps.bins,
                            page.slot as u64 * 4,
                            commands,
                        );
                    } else {
                        pass.multi_draw_indexed_indirect(&maps.draws, offset, commands);
                    }
                }
            }
        }
    }

    pub(crate) fn request_virtual_pages(
        &self,
        enc: &mut wgpu::CommandEncoder,
        depth: &wgpu::TextureView,
        size: (u32, u32),
        ts: lighting::Ts<'_>,
    ) {
        let idle = |enc: &mut wgpu::CommandEncoder| {
            lighting::empty_span(enc, ts, lighting::Q_VSM_REQUESTS, "sun votes idle")
        };
        let Some(maps) = &self.look.virtual_maps else {
            return idle(enc);
        };
        let mut state = maps.state.lock().unwrap();
        let MapsState { pages: st, feedback } = &mut *state;
        let Some(t) = st.pending.take() else {
            return idle(enc);
        };
        let tex = depth.texture();
        if tex.sample_count() != 1 || !tex.usage().contains(wgpu::TextureUsages::TEXTURE_BINDING)
            || size.0 == 0 || size.1 == 0 || size.0 > tex.width() || size.1 > tex.height()
        {
            st.drop_for("no depth");
            return idle(enc);
        }
        for (i, n) in [size.0, size.1].into_iter().enumerate() {
            self.queue.write_buffer(
                self.look.look_buffer(),
                TABLE_OFFSET + 28 + 16 * i as u64,
                bytemuck::bytes_of(&(n as f32)),
            );
        }
        let bg = self
            .gpu_device()
            .create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("sun feedback"),
                layout: &maps.gather.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: self.look.look_buffer().as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(depth),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: maps.counts.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: wgpu::BindingResource::TextureView(&self.look.shadow_layer_views()[3]),
                    },
                ],
            });
        crate::frame_order::before(enc, crate::frame_order::SUN_REQUESTS);
        enc.clear_buffer(&maps.counts, 0, None);
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("sun receiver requests"),
                timestamp_writes: lighting::compute_writes(ts, lighting::Q_VSM_REQUESTS),
            });
            pass.set_pipeline(&maps.gather);
            pass.set_bind_group(0, &bg, &[]);
            pass.dispatch_workgroups(size.0.div_ceil(64), size.1.div_ceil(64), 1);
        }
        feedback.stamp(&self.queue, t.frame);
        let recorded = feedback.record(
            enc,
            t.frame,
            &[
                (&maps.counts, REQUEST_BYTES, 0),
                (&maps.bins, BIN_BYTES, REQUEST_BYTES),
            ],
            t,
        );
        if let Some(table) = st.encoded.as_mut().filter(|p| p.serial == t.frame) {
            table.feedback_recorded = Some(recorded);
        }
        crate::frame_order::after(enc, crate::frame_order::SUN_REQUESTS);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use wgpu::naga;

    #[test]
    fn vsm_clear_preserves_every_retained_or_unmapped_tile() {
        // All combinations of absent, static hit and static redraw. Compare
        // the union of actual tile rectangles against one clear per draw.
        for mut code in 0..3usize.pow(SLOTS as u32) {
            let mut pages = vec![];
            let mut expected = [0; 2 * SLOTS];
            for slot in (0..SLOTS).rev() {
                let state = code % 3;
                code /= 3;
                if state > 0 {
                    pages.push(residency::Allocation { slot, redraw: state == 2, cell: slot });
                    expected[slot] = u8::from(state == 2);
                    expected[slot + SLOTS] = 1;
                }
            }
            let clear = PageClear::for_pages(&pages, 2048);
            let mut actual = [0u8; 2 * SLOTS];
            match clear {
                PageClear::Atlas => actual.fill(1),
                PageClear::PosedHalf => actual[SLOTS..].fill(1),
                PageClear::Tiles => {}
            }
            for posed in [false, true] {
                if clear.per_tile(posed) {
                    for page in pages.iter().filter(|p| posed || p.redraw) {
                        let (x, y) = page.rect(1, posed);
                        actual[(x + 4 * y) as usize] += 1;
                    }
                }
            }
            assert_eq!(actual, expected);
        }
        let mut all: [_; SLOTS] = std::array::from_fn(|slot| residency::Allocation { slot, redraw: true, cell: slot });
        assert_eq!(PageClear::for_pages(&all, 2049), PageClear::Tiles);
        for slot in [1, SLOTS, usize::MAX] {
            all[0].slot = slot;
            assert_eq!(PageClear::for_pages(&all, 2048), PageClear::Tiles);
        }
    }

    fn view() -> Frame {
        Frame {
            vp: [
                [1., 0., 0., 0.],
                [0., 1., 0., 0.],
                [0., 0., 0.25, 0.],
                [0., 0., 0.5, 1.],
            ],
            axes: [[1., 0., 0.], [0., 1., 0.]],
            eye: [0.; 3],
            forward: [0., 0., -1.],
            copy_step: 0.,
            sloped: false,
            clip: false,
        }
    }

    fn ticket(frame: u64, view: Frame) -> Ticket {
        Ticket {
            frame,
            origin: view.origin(),
            eye: view.eye,
            axes: view.axes,
            cells: [None; SLOTS],
            clip: view.clip,
            written: [0; SLOTS],
        }
    }

    fn votes(count: u32, overflow: u32) -> [u32; REQUEST_WORDS + BIN_BYTES as usize / 4] {
        let mut words = [0; REQUEST_WORDS + BIN_BYTES as usize / 4];
        words[36] = count;
        words[REQUEST_WORDS + SLOTS] = overflow;
        words
    }

    /// Every write of rows into one frame's `look.lx`, with no GPU: a slice of the wrong
    /// length panics here and not at the game's first frame.
    #[test]
    fn a_frame_fills_every_row_of_the_look_in_its_own_place() {
        const KEPT: [f32; 4] = [7.; 4];
        let (glass, openings) = (crate::glass_types::rows(false), crate::window_openings::rows_now(9.0));
        for regional in [false, true] {
            for (real_windows, open) in [(false, None), (true, None), (false, Some(openings)), (true, Some(openings))] {
                for clip in [false, true] {
                    let frame = Frame { clip, ..view() };
                    let mut counts = [0; ALL_CELLS];
                    counts[36] = 10;
                    let plan = Cache::default().plan(frame, 1, 1024, frame.origin(), &counts);
                    let mut lx = [KEPT; look::LX_LEN];
                    look::test_frame_rows(&mut lx, regional, real_windows, open);
                    // a regional view draws no pages
                    if !regional {
                        for (row, rows) in page_rows(&plan, clip) {
                            assert!(look::LOOK_LX_OFFSET + 16 * (row + rows.len()) <= look::LOOK_UNIFORM_BYTES);
                            lx[row..row + rows.len()].copy_from_slice(rows);
                        }
                    }
                    let empty = |rows: &[[f32; 4]]| rows.iter().all(|r| *r == [0.; 4]);
                    let table = look::LX_VSM..look::LX_VSM + TABLE_ROWS;
                    let glass_at = table.end..table.end + glass.len();
                    let open_at = glass_at.end..glass_at.end + openings.len();
                    assert_eq!((open_at.end, open_at.end + CLIP_ROWS), (look::LX_CLIP, look::LX_OPTICS));
                    assert_eq!(look::LX_OPTICS + 1, look::LX_LEN);
                    assert_eq!(lx[look::LX_OPTICS], [0.; 4]);
                    assert_eq!(lx[table.clone()], if regional { [[0.; 4]; TABLE_ROWS] } else { plan.table });
                    if real_windows && !regional {
                        assert_eq!(lx[glass_at.clone()], glass);
                    } else if !real_windows {
                        assert!(empty(&lx[glass_at.clone()]));
                    }
                    match open {
                        Some(_) => assert_eq!(lx[open_at.clone()], openings),
                        None => assert!(empty(&lx[open_at.clone()])),
                    }
                    let pages = &lx[look::LX_CLIP..look::LX_OPTICS];
                    if clip && !regional {
                        assert_eq!(pages, &plan.clip[..]);
                    } else {
                        assert!(empty(pages));
                    }
                    // below the pages' rows only a regional view takes anything out
                    let touched = (0..look::LX_VSM).filter(|&i| lx[i] != KEPT).count();
                    assert_eq!(touched > 0, regional);
                }
            }
        }
    }

    #[test]
    fn vsm_source_epoch_tracks_first_valid_plan_after_each_write_batch() {
        let sequence = |writes| {
            let source = SourceEpoch::default();
            let mut state = State::default();
            for _ in 0..writes {
                source.invalidate();
            }
            let first = source.publish(state.begin_frame(Some(view())));
            let held = source.publish(state.begin_frame(Some(view())));
            source.invalidate();
            state.begin_frame(None);
            assert_eq!(source.current(), 0, "inactive projection cannot publish");
            let next = source.publish(state.begin_frame(Some(view())));
            source.invalidate();
            let again = source.publish(state.begin_frame(Some(view())));
            [first, held, next, again]
        };
        assert_eq!(sequence(1), [1, 1, 4, 5]);
        assert_eq!(sequence(257), sequence(1));
    }

    #[test]
    fn vsm_source_epoch_revokes_current_depth_and_redraws_retained_slots() {
        for keep in [false, true] {
            let source = SourceEpoch::default();
            let mut state = State::default();
            let frame = view();
            state.current = Some(frame);
            state.cache.keep = keep;
            let mut counts = [0; CELLS];
            counts[36] = 1;
            let plan = |state: &mut State| {
                let serial = state.begin_frame(Some(frame));
                let epoch = source.publish(serial);
                state.cache.plan(frame, epoch, 512, frame.origin(), &counts)
            };
            let cold = plan(&mut state);
            assert!(cold.pages[0].redraw);
            let warm = plan(&mut state);
            assert!(!warm.pages[0].redraw);
            let request = DepthRequest { owner: 23, serial: state.frame };
            let mut encoded = EncodedTable::new(state.frame, source.current(), &warm);
            encoded.feedback_recorded = Some(true);
            state.encoded = Some(encoded);
            assert!(state.depth_stamp(request, 23, source.current(), 512).is_some());
            for _ in 0..2 {
                source.invalidate();
                assert!(state.table_status(23, source.current()).is_none());
                assert!(state.depth_stamp(request, 23, source.current(), 512).is_none());
            }
            let changed = plan(&mut state);
            assert_eq!(changed.invalidated, 1);
            assert!(changed.pages[0].redraw);
            assert_eq!(source.current(), state.frame);
            assert!(!plan(&mut state).pages[0].redraw);
        }
    }

    #[test]
    fn vsm_clip_depth_matches_current_bins_in_both_layouts_even_without_delayed_feedback() {
        for clip in [false, true] {
            let frame = Frame { clip, ..view() };
            let mut state = State::default();
            state.current = Some(frame);
            let request = DepthRequest { owner: 23, serial: 1 };
            let serial = state.begin_frame(Some(frame));
            let mut counts = [0; ALL_CELLS];
            let distant = if clip { ALL_CELLS - 1 } else { CELLS - 1 };
            counts[36] = 7;
            counts[distant] = 3;
            let plan = state.cache.plan(frame, 17, 512, frame.origin(), &counts);
            let slot = |cell| plan.pages.iter().find(|p| p.cell == cell).unwrap().slot;
            let near = slot(36);
            let far = slot(distant);
            state.generation[near] = serial;
            state.generation[far] = serial;
            state.encoded = Some(EncodedTable::new(serial, 17, &plan));
            assert!(state.depth_stamp(request, 23, 17, 512).is_none(), "receiver pass not encoded");
            state.encoded.as_mut().unwrap().feedback_recorded = Some(false);
            assert!(state.depth_stamp(request, 24, 17, 512).is_none(), "different atlas");
            assert!(state.depth_stamp(request, 23, 18, 512).is_none(), "different source");
            let stamp = || state.depth_stamp(request, 23, 17, 512).unwrap();
            let mut bins = [0u32; BIN_BYTES as usize / 4];
            bins[near] = COMMANDS;
            bins[far] = COMMANDS + 1;
            bins[SLOTS + 1] = 1 << far;
            bins[SLOTS + 2] = 1 << near;
            bins[SLOTS + 3] = 0x01010100 << near;
            bins[SLOTS + 4] = 0x01010001 << near;
            assert!(stamp().read(&[]).is_err());
            assert!(stamp().read(bytemuck::cast_slice(&bins)).is_err(), "missing overflow");
            bins[SLOTS] = 1f32.to_bits() | (1 << far);
            let current = stamp();
            let mut delayed = State::default();
            delayed.frame = serial;
            let mut words = votes(0, 0);
            words[REQUEST_WORDS..].copy_from_slice(&bins);
            delayed.receive(current.ticket, &words);
            let out = current.read(bytemuck::cast_slice(&bins)).unwrap();
            assert_eq!(out["caster_feedback"], delayed.caster_feedback(23).unwrap());
            assert_eq!(out["table"], state.table_status(23, 17).unwrap());
            assert_eq!(out["layout"], if clip { "clipmap" } else { "two_level" });
            assert_eq!(out["overflow_mask"], 1u32 << far);
            assert_eq!(out["caster_feedback"]["terrain_accepted"], 0);
            let classes = &out["caster_feedback"]["source_classes"];
            assert_eq!(classes["slot_cells"][far], distant);
            assert_eq!(classes["indexed_props"]["cutout"]["accepted"], 1u32 << near);
            assert_eq!(classes["agents"]["bounded_skinned"]["accepted"], 1u32 << near);
            // A retained static half may receive new posed commands but no static ones.
            state.confirmed[near] = serial;
            let stamp = || state.depth_stamp(request, 23, 17, 512).unwrap();
            assert!(stamp().read(bytemuck::cast_slice(&bins)).is_err());
            bins[near] = 0;
            bins[SLOTS + 2] = 0;
            let kept = stamp().read(bytemuck::cast_slice(&bins)).unwrap();
            assert_eq!(kept["table"]["static_redraw_mask"], 1u32 << far);
            assert_eq!(kept["caster_feedback"]["source_classes"]["indexed_props"]["cutout"]["accepted"], 1u32 << near);
            state.begin_frame(Some(frame));
            assert!(state.depth_stamp(request, 23, 17, 512).is_none(), "old scheduled draw");
        }
    }

    #[test]
    fn vsm_table_joins_current_cells_without_reusing_a_previous_overflow() {
        let mut state = State::default();
        let first = view();
        state.current = Some(first);
        let a = state.begin_frame(Some(first));
        let mut counts = [0; CELLS];
        counts[36] = 10;
        let plan = state.cache.plan(first, 7, 512, first.origin(), &counts);
        let slot = plan.pages[0].slot;
        state.generation[slot] = a;
        state.encoded = Some(EncodedTable::new(a, 7, &plan));
        assert!(state.table_status(21, 7).is_none(), "no receiver encode yet");
        state.encoded.as_mut().unwrap().feedback_recorded = Some(true);
        let status = state.table_status(21, 7).unwrap();
        assert_eq!(status["cell_slots"], serde_json::json!([[36, slot]]));
        assert_eq!(status["serial"], a);
        assert_eq!(status["static_redraw_mask"], 1u32 << slot);
        assert!(status["overflow_mask"].is_null());
        assert!(state.table_status(21, 8).is_none(), "source changed");
        let mut old = ticket(a, first);
        old.written[slot] = a;

        // Move one fine cell without a cut. The old vote is now at 35.
        let next = Frame { eye: [residency::SPANS[0], 0., 0.], ..first };
        state.current = Some(next);
        let b = state.begin_frame(Some(next));
        assert!(state.table_status(21, 7).is_none());
        state.receive(old, &votes(10, 1 << slot));
        let receipt = state.hints().unwrap();
        let plan = state.cache.plan(next, 8, 512, receipt.ticket.vote_origin(next), &receipt.votes);
        assert_eq!(plan.pages[0].slot, slot);
        state.generation[slot] = b;
        let mut table = EncodedTable::new(b, 8, &plan);
        table.feedback_recorded = Some(false); // full ring still issued the page
        state.encoded = Some(table);
        let now = state.table_status(21, 8).unwrap();
        assert_eq!(now["serial"], b);
        assert_eq!(now["origin"], serde_json::json!(&next.origin()[..2]));
        assert_eq!(now["cell_slots"], serde_json::json!([[35, slot]]));
        assert_eq!(now["feedback_recorded"], false);
        assert!(now["overflow_mask"].is_null());
        assert!(state.table_status(21, 7).is_none());
        state.pending = Some(old);
        assert!(state.table_status(21, 8).is_none());
        state.pending = None;
        assert_eq!(state.overflow_receipt(21).unwrap(), serde_json::json!({
            "owner":21, "serial":a, "mask":1u32 << slot,
        }));
        // The full ring could not acknowledge b. The next redraw submits
        // its generation, then an actual clean receipt confirms it.
        let c = state.begin_frame(Some(next));
        let receipt = state.hints().unwrap();
        let redraw = state.cache.plan(next, 8, 512, receipt.ticket.vote_origin(next), &receipt.votes);
        assert_eq!(redraw.pages[0].slot, slot);
        let mut sent = ticket(c, next);
        sent.written[slot] = state.generation[slot];
        let mut current = EncodedTable::new(c, 8, &redraw);
        current.feedback_recorded = Some(true);
        state.encoded = Some(current);
        assert_eq!(state.table_status(21, 8).unwrap()["static_redraw_mask"], 1u32 << slot);
        let d = state.begin_frame(Some(next));
        let mut words = votes(0, 0);
        words[35] = 10;
        state.receive(sent, &words);
        assert_eq!(state.confirmed[slot], b);
        let receipt = state.hints().unwrap();
        let warm = state.cache.plan(next, 8, 512, receipt.ticket.vote_origin(next), &receipt.votes);
        assert_eq!(warm.pages[0].slot, slot);
        assert!(!warm.pages[0].redraw);
        let mut encoded = EncodedTable::new(d, 8, &warm);
        encoded.feedback_recorded = Some(true);
        state.encoded = Some(encoded);
        let clean = state.table_status(21, 8).unwrap();
        assert_eq!(clean["static_redraw_mask"], 0);
        assert_eq!(clean["overflow_mask"], 0);
        assert_eq!(state.overflow_receipt(21).unwrap(), serde_json::json!({
            "owner":21, "serial":c, "mask":0,
        }));
        state.invalidate();
        state.receive(old, &votes(10, 1 << slot));
        assert!(state.table_status(21, 8).is_none() && state.overflow_receipt(21).is_none());
    }

    #[test]
    fn vsm_table_decodes_eight_slot_addresses_and_rejects_aliases() {
        let frame = view();
        let mut counts = [0; CELLS];
        for cell in [0, 3, 4, 15, 16, 63, 64, 127] {
            counts[cell] = 1;
        }
        let plan = Cache::default().plan(frame, 0, 512, frame.origin(), &counts);
        let mut expected: Vec<_> = plan.pages.iter().map(|p| [p.cell, p.slot]).collect();
        expected.sort_unstable();
        assert_eq!(expected.len(), SLOTS);
        let mut table = EncodedTable::new(2, 0, &plan);
        assert_eq!(table.pairs().unwrap(), expected);
        table.table[4][0] = 17.; // two addresses for slot zero
        assert!(table.pairs().is_none());
        table.table[4][0] = 9.;
        assert!(table.pairs().is_none());
    }

    /// Eight physical slots across all six levels. The previous view's
    /// votes name world cells even as every window crosses the origin.
    #[test]
    fn vsm_clipmap_full_residency_crossing_sun_and_cut() {
        let start = Frame { clip: true, eye: [0.25, 0., 0.], ..view() };
        let across = Frame { eye: [-0.25, 0., 0.], ..start };
        let turned = Frame { axes: [[0.8, 0.6, 0.], [-0.6, 0.8, 0.]], ..across };
        let cut = Frame { forward: [1., 0., 0.], ..turned };
        let keys = [35, 36, 37, 100, 164, 228, 292, 356];
        let mut words = votes(0, 0);
        for cell in keys { words[cell] = 10; }
        words[357] = 1; // ninth, not admitted
        for keep in [false, true] {
            let mut state = State::default();
            let mut redraws = Vec::new();
            let mut pending = ticket(state.begin_frame(Some(start)), start);
            for (frame, shift) in [(start, 0), (start, 0), (across, 1), (turned, 1)] {
                state.begin_frame(Some(frame));
                state.cache.keep = keep;
                // Only delayed receipts from before the crossing have arrived.
                if frame == start || frame == across {
                    state.receive(pending, &words);
                    pending = ticket(state.frame, frame);
                }
                let receipt = state.hints().unwrap();
                let plan = state.cache.plan(frame, 1, 768, receipt.ticket.vote_origin(frame), &receipt.votes);
                assert_eq!((plan.requests, plan.pages.len(), plan.covered), (9, SLOTS, 80));
                let mut slots = 0u32;
                for cell in 0..ALL_CELLS {
                    let word = plan.clip[3 + cell / 16][cell / 4 % 4] as u32;
                    let address = (word >> (cell % 4 * 4)) & 15;
                    if !keys.iter().any(|&key| cell == key + shift) {
                        assert_eq!(address, 0, "stale cell {cell}");
                        continue;
                    }
                    assert!((1..=SLOTS as u32).contains(&address));
                    slots |= 1 << (address - 1);
                    assert!(plan.pages.iter().any(|p| p.cell == cell && p.slot + 1 == address as usize));
                }
                assert_eq!(slots, (1 << SLOTS) - 1);
                let mut table = EncodedTable::new(state.frame, 1, &plan);
                table.feedback_recorded = Some(true);
                state.current = Some(frame);
                state.encoded = Some(table);
                let status = state.table_status(21, 1).unwrap();
                let mut pairs: Vec<_> = plan.pages.iter().map(|p| [p.cell, p.slot]).collect();
                pairs.sort_unstable();
                assert_eq!(status["cell_slots"], serde_json::json!(pairs));
                assert_eq!(status["origin"], serde_json::json!(frame.origin()));
                assert!(state.table_status(21, 2).is_none(), "changed source");
                state.encoded.as_mut().unwrap().clip.as_mut().unwrap()[2][3] += 1.;
                assert!(state.table_status(21, 1).is_none(), "stale last-level origin");
                redraws.push(plan.pages.iter().filter(|p| p.redraw).count());
            }
            let delayed = ticket(state.begin_frame(Some(turned)), turned);
            let fresh = ticket(state.begin_frame(Some(cut)), cut);
            state.receive(delayed, &words);
            assert!(state.hints().is_none());
            assert_eq!(state.cache.held(), 0);
            state.receive(fresh, &words);
            state.cache.keep = keep;
            let receipt = state.hints().unwrap();
            let plan = state.cache.plan(cut, 1, 768, receipt.ticket.vote_origin(cut), &receipt.votes);
            redraws.push(plan.pages.iter().filter(|p| p.redraw).count());
            // The kept path can still redraw after the separate caster check.
            assert_eq!(redraws, [8, 0, if keep { 0 } else { 8 }, 8, 8]);
            eprintln!("clipmap keep={keep} static pages needing redraw before caster checks {redraws:?}");
        }
    }

    /// Exercise the actual level search and blend for every resident mask.
    /// A mock page returns a distinct visibility and counts successful filters.
    #[test]
    fn vsm_clipmap_handoff_reuses_coarser_hit_gpu() {
        let opts = crate::GpuOptions::default();
        let Ok(ctx) = crate::GpuContext::new(crate::GpuContext::create_instance(&opts), None, opts) else {
            eprintln!("no GPU adapter for clipmap handoff");
            return;
        };
        let light = include_str!("look_light.wgsl");
        let start = light.find("fn lk_clip_from(").unwrap();
        let (search, _) = light[start..].split_once("// sf:end").unwrap();
        // Log footprint, first level and expected weight on the next answer.
        // Sample both sides of -0.25 to avoid exp2 and log2 rounding at the edge.
        let cases: &[(f32, usize, f32)] = &[
            (-1., 0, 0.), (-0.251, 0, 0.), (-0.1875, 0, 0.15625),
            (-0.125, 0, 0.5), (0., 0, 1.),
            (0.875, 1, 0.5), (1.875, 2, 0.5), (2.875, 3, 0.5),
            (3.875, 4, 0.5), (4.875, 5, 0.5), (5., 5, 1.), (5.1, 6, 0.),
        ];
        let groups = cases.len() as u32;
        let spans = cases.iter().map(|(t, _, _)| format!("{:?}", 1.5 * t.exp2())).collect::<Vec<_>>();
        let inputs = format!("const spans = array<f32, {groups}>({});", spans.join(", "));
        let shader = [inputs.as_str(), r#"
            struct Look {
                cam_pos: vec4f,
                ao_params: vec4f,
                lx: array<vec4f, 60>,
            }
            var<private> look: Look;
            var<private> resident: u32;
            var<private> filters: u32;
            var<private> attempts: u32;
            var<private> visited: u32;
            @group(0) @binding(0) var<storage, read_write> output: array<vec4f>;
            fn lk_smooth(a: f32, b: f32, x: f32) -> f32 { return smoothstep(a, b, x); }
            fn lk_virtual_page(p: vec3f, n: vec3f, soft: bool, l: u32) -> f32 {
                attempts++;
                visited |= 1u << l;
                if ((resident & (1u << l)) == 0u) { return -1.; }
                filters++;
                return f32(l + 1u) / 8.;
            }
        "#, search, r#"
            @compute @workgroup_size(64)
            fn check(@builtin(global_invocation_id) id: vec3u) {
                resident = id.x % 64u;
                look.ao_params.y = 1.;
                look.lx[59].x = 9.;
                let p = vec3f(spans[id.x / 64u], 0., 0.);
                let v = lk_clip_shadow(p, vec3f(0., 1., 0.), true, 1.);
                output[id.x] = vec4f(v, f32(filters), f32(attempts), f32(countOneBits(visited)));
            }
        "#].concat();
        let d = &ctx.device;
        let module = d.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("clipmap handoff"),
            source: wgpu::ShaderSource::Wgsl(shader.into()),
        });
        let pipe = d.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: None, layout: None, module: &module, entry_point: Some("check"),
            compilation_options: Default::default(), cache: None,
        });
        let make = |usage| d.create_buffer(&wgpu::BufferDescriptor {
            label: None, size: u64::from(groups) * 64 * 16, usage, mapped_at_creation: false,
        });
        let results = make(wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC);
        let read = make(wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST);
        let bg = d.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None, layout: &pipe.get_bind_group_layout(0),
            entries: &[wgpu::BindGroupEntry { binding: 0, resource: results.as_entire_binding() }],
        });
        let mut enc = d.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(&pipe);
            pass.set_bind_group(0, &bg, &[]);
            pass.dispatch_workgroups(groups, 1, 1);
        }
        enc.copy_buffer_to_buffer(&results, 0, &read, 0, read.size());
        ctx.queue.submit([enc.finish()]);
        let bytes = crate::read_mapped(&ctx, &read).unwrap();
        assert_eq!(bytes.len(), cases.len() * 64 * 16);
        let mut lookups = 0;
        let mut filters = 0;
        for (i, row) in bytes.chunks_exact(16).enumerate() {
            let [v, hits, attempts, distinct] = bytemuck::pod_read_unaligned::<[f32; 4]>(row);
            let (t, level, blend) = cases[i / 64];
            let mask = i % 64;
            let first = |l: usize| (l..6).find(|&k| mask & (1 << k) != 0);
            let value = |l: Option<usize>| l.map_or(1., |k| (k + 1) as f32 / 8.);
            let a = first(level);
            let b = if blend > 0. { first(level + 1) } else { a };
            let expected = value(a) * (1. - blend) + value(b) * blend;
            assert!((v - expected).abs() < 1e-4, "t={t} level={level} mask={mask}: {v} vs {expected}");
            assert_eq!(hits, (usize::from(a.is_some()) + usize::from(a != b && b.is_some())) as f32);
            // In the blend band the first hit at or after the next
            // level ends both searches. A total miss visits the tail once.
            assert_eq!(attempts, distinct, "repeated page probe, level={level} mask={mask}");
            assert_eq!(attempts as usize, b.map_or(6, |k| k + 1) - level);
            lookups += attempts as usize;
            filters += hits as usize;
        }
        eprintln!("clipmap {} handoffs, {lookups} probes, {filters} filters, zero repeated levels", groups * 64);
    }

    #[test]
    fn vsm_cull_preserves_sparse_slots_and_detects_overflow_past_draw_limit() {
        let objects = 4097;
        assert_eq!(page_limits(objects, false, Some(1)), (65, 1));
        assert_eq!(page_limits(objects, true, None), (65, COMMANDS));
        assert_eq!(page_limits(objects, true, Some(0)), (0, 0));
        assert_eq!(page_limits(objects, true, Some(64)), (1, 64));
        assert_eq!(page_limits(objects, true, Some(65)), (2, 65));
        // The first excess command must still be binned, forcing fallback.
        assert_eq!(page_limits(objects, true, Some(COMMANDS + 1)), (9, COMMANDS));
    }

    #[test]
    fn vsm_feedback_layout_change_retires_votes() {
        for clip in [false, true] {
            let mut state = State::default();
            let a = Frame { clip, ..view() };
            let b = Frame { clip: !clip, ..a };
            let old = ticket(state.begin_frame(Some(a)), a);
            let delayed = ticket(state.begin_frame(Some(a)), a);
            state.receive(old, &votes(23, 0));
            assert!(state.hints().is_some());
            let fresh = ticket(state.begin_frame(Some(b)), b);
            state.receive(delayed, &votes(47, 1));
            assert!(state.hints().is_none());
            assert_eq!(state.overflow, 0);
            state.receive(fresh, &votes(11, 0));
            assert_eq!(state.hints().unwrap().votes[36], 11);
        }
    }

    #[test]
    fn vsm_feedback_keeps_distant_receivers_in_the_new_sun_grid_without_reusing_depth() {
        for clip in [false, true] {
            let old = Frame { eye: [2400., 24., -1860.], clip, ..view() };
            let (s, c) = 0.05f32.sin_cos();
            let turned = Frame { axes: [[c, 0., s], [0., 1., 0.]], ..old };
            let mut cache = Cache::default();
            cache.keep = true;
            let mut words = votes(11, 0);
            for i in 1..old.spans().len() { words[64 * i + 36] = 11; }
            let ticket = ticket(1, old);
            let full = cache.plan(old, 1, 768, ticket.vote_origin(old), &words);
            assert_eq!(full.pages.len(), old.spans().len());
            let cold = Cache::default().plan(turned, 1, 768, ticket.origin, &words);
            assert!(cold.covered < full.covered, "untranslated votes fell outside the light grid");
            let now = cache.plan(turned, 1, 768, ticket.vote_origin(turned), &words);
            assert_eq!(now.covered, full.covered);
            assert_eq!(now.invalidated as usize, full.pages.len());
            assert!(now.pages.iter().all(|p| p.redraw && p.cell % 64 == 36));
            let moved = Frame { eye: [old.eye[0], old.eye[1] + old.spans()[0], old.eye[2]], ..turned };
            let moving = cache.plan(moved, 1, 768, ticket.vote_origin(moved), &words);
            assert!(moving.pages.iter().any(|p| p.cell == 28), "camera motion must move the vote");
        }
    }

    #[test]
    fn vsm_feedback_camera_cut_accepts_the_first_new_vote() {
        let mut state = State::default();
        let old_view = view();
        let new_view = Frame { forward: [1., 0., 0.], ..old_view };
        let mut old = ticket(state.begin_frame(Some(old_view)), old_view);
        old.written[0] = old.frame;
        state.generation[0] = old.frame;
        let mut last = ticket(state.begin_frame(Some(old_view)), old_view);
        last.written[1] = last.frame;
        state.receive(old, &votes(22, 0));
        assert_eq!(state.confirmed[0], old.frame);
        assert_eq!(state.hints().unwrap().votes[36], 22);
        state.pending = Some(last);

        let fresh = ticket(state.begin_frame(Some(new_view)), new_view);
        assert_eq!(fresh.origin, old.origin);
        assert!(state.pending.is_none());
        assert_eq!(state.confirmed, [0; SLOTS]);
        assert_eq!(state.generation, [0; SLOTS]);
        assert!(state.hints().is_none());
        state.begin_frame(Some(new_view));
        // The serial adjacent to the new view must also be retired.
        state.receive(last, &votes(33, 1));
        assert!(state.hints().is_none());
        assert_eq!(state.confirmed, [0; SLOTS]);
        assert_eq!(state.overflow, 0);
        state.receive(old, &votes(99, 1));
        assert!(state.hints().is_none());
        assert_eq!(state.overflow, 0);

        state.receive(fresh, &votes(7, 0));
        let receipt = state.hints().unwrap();
        assert_eq!(receipt.ticket.frame, fresh.frame);
        assert_eq!(receipt.votes[36], 7);
        let plan = state.cache.plan(new_view, 0, 512, receipt.ticket.vote_origin(new_view), &receipt.votes);
        assert_eq!((plan.receivers, plan.covered, plan.pages.len()), (7, 7, 1));
        assert!(plan.pages[0].redraw);
        state.receive(old, &votes(99, 1));
        assert_eq!(state.hints().unwrap().votes[36], 7);
        assert_eq!(state.confirmed, [0; SLOTS]);
        assert_eq!(state.overflow, 0);
    }

    #[test]
    fn vsm_feedback_invalidation_retires_same_pose_votes_and_static_depth() {
        for inactive in [false, true] {
            let mut state = State::default();
            let pose = view();
            let mut old = ticket(state.begin_frame(Some(pose)), pose);
            let mut counts = [0; CELLS];
            counts[36] = 9;
            let plan = state.cache.plan(pose, 0, 512, pose.origin(), &counts);
            assert!(plan.pages[0].redraw);
            let slot = plan.pages[0].slot;
            old.written[slot] = old.frame;
            state.generation[slot] = old.frame;
            state.begin_frame(Some(pose));
            state.receive(old, &votes(9, 0));
            assert_eq!(state.confirmed[slot], old.frame);
            assert!(!state.cache.plan(pose, 0, 512, pose.origin(), &counts).pages[0].redraw);

            if inactive {
                state.begin_frame(None);
            } else {
                state.invalidate();
            }
            assert!(state.previous.is_none());
            let cutoff = state.frame;
            let fresh = ticket(state.begin_frame(Some(pose)), pose);
            assert_eq!(fresh.frame, cutoff + 1);
            assert_eq!(state.cutoff, cutoff);
            state.begin_frame(Some(pose));
            state.receive(old, &votes(99, 0));
            assert!(state.hints().is_none());
            assert_eq!(state.confirmed, [0; SLOTS]);
            state.receive(fresh, &votes(9, 0));
            let receipt = state.hints().unwrap();
            let plan = state.cache.plan(pose, 0, 512, receipt.ticket.vote_origin(pose), &receipt.votes);
            assert!(plan.pages[0].redraw);
            assert_eq!(state.frame - receipt.ticket.frame, 1);

            // Honor the readback deadline even when no later ticket arrives.
            for _ in 1..bounds::FEEDBACK_SLOTS {
                state.begin_frame(Some(pose));
            }
            assert!(state.hints().is_some());
            state.begin_frame(Some(pose));
            assert!(state.hints().is_none());
        }
    }

    #[test]
    fn vsm_feedback_reentry_after_explicit_cut_uses_the_next_serial() {
        let mut state = State::default();
        let pose = view();
        state.begin_frame(Some(pose));
        state.invalidate();
        let cutoff = state.frame;
        let moved = Frame { eye: [100., 0., 0.], ..pose };
        let fresh = ticket(state.begin_frame(Some(moved)), moved);
        assert_eq!(state.cutoff, cutoff);
        assert_eq!(fresh.frame, cutoff + 1);
        state.begin_frame(Some(moved));
        state.receive(fresh, &votes(9, 0));
        assert_eq!(state.hints().unwrap().ticket.frame, fresh.frame);
    }

    #[derive(Clone, Copy)]
    struct DepthProbe {
        strength: f32,
        split: f32,
        clip_x: f32,
        texel: f32,
        clip: Option<ClipProbe>,
    }

    #[derive(Clone, Copy)]
    struct ClipProbe {
        t: f32,
        resident: u32,
        overflow: u32,
        outside: u32,
    }

    pub(super) fn receiver_layout(src: &str) -> (usize, impl Fn(&str) -> usize + use<>) {
        let module = naga::front::wgsl::parse_str(src).unwrap();
        let (fields, bytes) = module.types.iter().find_map(|(_, ty)| {
            if ty.name.as_deref() == Some("Look")
                && let naga::TypeInner::Struct { members, span } = &ty.inner
            { Some((members.clone(), *span)) } else { None }
        }).unwrap();
        let at = move |name: &str| fields.iter().find(|m| m.name.as_deref() == Some(name)).unwrap().offset as usize / 16;
        (bytes as usize / 16, at)
    }

    // Dispatch the production feedback shader with one opaque depth sample.
    // Its unprojected position is eight metres in front of the camera,
    // in the fine/coarse blend band and in cell 36 of each level.
    fn receiver_feedback(probes: &[DepthProbe]) -> Vec<Vec<u32>> {
        use wgpu::util::DeviceExt;
        let options = crate::GpuOptions::default();
        let ctx = crate::GpuContext::new(crate::GpuContext::create_instance(&options), None, options)
            .expect("a GPU adapter is required");
        let d = &ctx.device;
        let src = source();
        let (row_count, at) = receiver_layout(&src);
        let shader = d.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("receiver vote check"), source: wgpu::ShaderSource::Wgsl(src.into()),
        });
        let pipeline = d.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: None, layout: None, module: &shader, entry_point: Some("request_pages"),
            compilation_options: Default::default(), cache: None,
        });
        let mut enc = d.create_command_encoder(&Default::default());
        let mut depth = |side| {
            let tex = d.create_texture(&wgpu::TextureDescriptor {
                label: None, size: wgpu::Extent3d { width: side, height: side, depth_or_array_layers: 1 },
                mip_level_count: 1, sample_count: 1, dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Depth32Float,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            });
            let view = tex.create_view(&Default::default());
            drop(enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &view, depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(0.5), store: wgpu::StoreOp::Store,
                    }), stencil_ops: None,
                }),
                ..Default::default()
            }));
            view
        };
        let camera = depth(8);
        let atlas = depth(128);
        let out = d.create_buffer(&wgpu::BufferDescriptor {
            label: None, size: REQUEST_BYTES, mapped_at_creation: false,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
        });
        let read = d.create_buffer(&wgpu::BufferDescriptor {
            label: None, size: REQUEST_BYTES * probes.len() as u64, mapped_at_creation: false,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        });
        for (i, p) in probes.iter().enumerate() {
            let mut rows = vec![[0f32; 4]; row_count];
            rows[at("key_dir")][3] = p.strength;
            rows[at("cam_fwd")][0] = 1.;
            rows[at("inv_view_proj") + 3] = [8., 0., 0., 1.];
            rows[at("cascade_vp") + 3] = [p.clip_x, 0., 0.5, 1.];
            rows[at("cascade_split")][0] = p.split;
            rows[at("cascade_bias")][2] = p.texel;
            if let Some(c) = p.clip {
                rows[at("ao_params")][1] = 1.5 * c.t.exp2() / (8. * 24.);
            }
            let lx = &mut rows[at("lx")..];
            lx[59] = [32., 0., 6., 12.];
            lx[60] = [0., 1., 0., 8.];
            lx[61] = [0., 0., 1., 8.];
            lx[62] = [-4.; 4];
            lx[65][1] = 1.;
            lx[69][1] = 2.;
            if let Some(c) = p.clip {
                lx[59] = [32., f32::from_bits(c.overflow), 1.5, 3.];
                for level in 0..6 {
                    let offset = 2 * (level % 2);
                    let origin = if c.outside & (1 << level) != 0 { 1. } else { -4. };
                    lx[85 + level / 2][offset..offset + 2].fill(origin);
                    if c.resident & (1 << level) != 0 {
                        // Cell 36 of every level uses slot equal to its level.
                        lx[88 + 4 * level + 2][1] = (level + 1) as f32;
                    }
                }
            }
            let uniform = d.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: None, contents: bytemuck::cast_slice(&rows), usage: wgpu::BufferUsages::UNIFORM,
            });
            let bg = d.create_bind_group(&wgpu::BindGroupDescriptor {
                label: None, layout: &pipeline.get_bind_group_layout(0), entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: uniform.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&camera) },
                    wgpu::BindGroupEntry { binding: 2, resource: out.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(&atlas) },
                ],
            });
            enc.clear_buffer(&out, 0, None);
            {
                let mut pass = enc.begin_compute_pass(&Default::default());
                pass.set_pipeline(&pipeline);
                pass.set_bind_group(0, &bg, &[]);
                pass.dispatch_workgroups(1, 1, 1);
            }
            enc.copy_buffer_to_buffer(&out, 0, &read, i as u64 * REQUEST_BYTES, REQUEST_BYTES);
        }
        ctx.queue.submit([enc.finish()]);
        crate::read_mapped(&ctx, &read).unwrap().chunks_exact(REQUEST_BYTES as usize)
            .map(bytemuck::pod_collect_to_vec).collect()
    }

    #[test]
    #[ignore = "requires a local GPU and real directional feedback shader"]
    fn vsm_receiver_votes_exclude_unsampleable_pages_gpu() {
        let base = DepthProbe { strength: 1., split: 9., clip_x: 0., texel: 0.51, clip: None };
        let results = receiver_feedback(&[
            base, DepthProbe { texel: 0.5, ..base }, DepthProbe { texel: 0.25, ..base },
            DepthProbe { strength: 0., ..base }, DepthProbe { split: 7., ..base },
            DepthProbe { clip_x: 0.96, ..base },
        ]);
        for (i, words) in results.iter().enumerate() {
            assert_eq!(words[36], u32::from(i < 2));
            assert_eq!(words[100], u32::from(i == 0));
            assert_eq!(words[..ALL_CELLS].iter().sum::<u32>(), [2, 1, 0, 0, 0, 0][i]);
            let samples = &words[ALL_CELLS..ALL_CELLS + SAMPLE_BINS];
            assert_eq!(samples.iter().sum::<u32>(), u32::from(i < 3));
            if i < 3 { assert_eq!(samples[[15, 13, 0][i]], 1); }
        }
        eprintln!("receiver votes 2,1,0,0,0,0 across texel limits, no sun, C0 split and edge guard");
    }

    #[test]
    #[ignore = "requires a local GPU and real directional feedback shader"]
    fn vsm_clipmap_feedback_counts_handoffs_and_fallback_gpu() {
        let probe = |t, resident, overflow, outside| DepthProbe {
            strength: 1., split: 9., clip_x: 0., texel: 3.,
            clip: Some(ClipProbe { t, resident, overflow, outside }),
        };
        // Probe, requested levels (bit mask), depth coverage and address reads.
        // A missing or overflowing level zero can use the next page even before the fade.
        let boundaries = [
            (probe(-1., 3, 0, 0), 1u32, Some(13usize), 1u32),
            (probe(-1., 2, 0, 0), 1, Some(14), 2),
            (probe(-1., 3, 1, 0), 1, Some(30), 2),
            (probe(-0.251, 1, 0, 0), 1, Some(13), 1),
            (probe(-0.249, 3, 0, 0), 3, Some(15), 2),
            (probe(-0.125, 3, 0, 0), 3, Some(15), 2),
            (probe(0., 3, 0, 0), 3, Some(15), 2),
            (probe(5., 32, 0, 0), 32, Some(13), 1),
            (probe(5.1, 63, 0, 0), 0, None, 0),
        ];
        // The fractional footprint requests level one. A blend also wants
        // level two. Missing addresses can resolve at any coarser level.
        let mut probes = vec![
            probe(0.9, 6, 0, 0), // both
            probe(0.9, 4, 0, 2), // fine window outside: one coarser vote
            probe(0.9, 4, 0, 0), // fine unmapped
            probe(0.9, 6, 2, 0), // fine overflowed
            probe(0.9, 0, 0, 0), // all absent
            probe(0.4, 6, 0, 0), // single level
            probe(0.4, 4, 0, 0), // single request, fallback hit
            DepthProbe { texel: 0.125, ..probe(0.9, 6, 0, 0) }, // C0 as good
            probe(0.9, 32, 0, 0), // last level
        ];
        let start = probes.len();
        probes.extend(boundaries.map(|(p, ..)| p));
        let all = receiver_feedback(&probes);
        assert_eq!(all.len(), probes.len());
        let (results, edges) = all.split_at(start);
        for (words, (p, levels, mask, reads)) in edges.iter().zip(boundaries) {
            let t = p.clip.unwrap().t;
            assert_eq!(words.len(), REQUEST_WORDS);
            let mut expected = [0u32; REQUEST_WORDS];
            for level in 0..residency::LEVELS {
                expected[level * 64 + 36] = (levels >> level) & 1;
            }
            if let Some(mask) = mask {
                expected[ALL_CELLS + mask] = 1;
            }
            expected[CLIP_COUNTS] = reads;
            for (i, (&got, want)) in words.iter().zip(expected).enumerate() {
                assert_eq!(got, want, "clipmap t={t} word={i}");
            }
        }
        let mut state = State::default();
        let frame = Frame { clip: true, ..view() };
        let expected = [
            (1, 1, 15, 2), (0, 1, 14, 1), (1, 1, 14, 2), (1, 1, 30, 2),
            (1, 1, 0, 5), (1, 0, 13, 1), (1, 0, 14, 2), (0, 0, 0, 0), (1, 1, 14, 5),
        ];
        assert_eq!(results.len(), expected.len());
        for (i, (words, (fine, coarse, mask, reads))) in results.iter().zip(expected).enumerate() {
            assert_eq!((words[100], words[164]), (fine, coarse), "case {i}");
            assert_eq!(words[..ALL_CELLS].iter().sum::<u32>(), fine + coarse, "case {i}");
            assert_eq!(words[ALL_CELLS..CLIP_COUNTS].iter().sum::<u32>(), 1);
            assert_eq!(words[ALL_CELLS + mask], 1, "case {i}");
            assert_eq!(&words[CLIP_COUNTS..], &[reads, 0], "case {i}");
            let mut feedback = votes(0, 0);
            feedback[..REQUEST_WORDS].copy_from_slice(words);
            let serial = state.begin_frame(Some(frame));
            state.receive(ticket(serial, frame), &feedback);
            let samples = state.last.as_ref().unwrap().depth_samples();
            assert_eq!(samples["clipmap_address_reads"], reads);
            assert_eq!(samples["clipmap_repeated_reads"], 0);
        }
        let totals = state.totals.report(0);
        let samples = &totals["depth_samples"];
        assert_eq!(samples["mapped"], 7);
        assert_eq!(samples["misses"], 2);
        assert_eq!(samples["overflow"], 1);
        assert_eq!(samples["clipmap_address_reads"], 20);
        assert_eq!(samples["clipmap_repeated_reads"], 0);
        eprintln!("clipmap feedback over nine probes: {samples}, {} boundary cases verified", edges.len());
    }

    #[test]
    fn receiver_depth_and_scissored_clear_validate() {
        for src in [source(), cull_source()] {
            let module = naga::front::wgsl::parse_str(&src)
                .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&src)));
            naga::valid::Validator::new(
                naga::valid::ValidationFlags::all(),
                naga::valid::Capabilities::all(),
            )
            .validate(&module)
            .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&src)));
        }
    }

    #[test]
    fn virtual_shadow_maps_compact_receivers_validate_with_local_shadows() {
        for enabled in [false, true] {
            let mut options = look::LookOptions {
                virtual_shadow_maps: enabled,
                vsm_compact_receivers: true,
                soft_shadows: true,
                ..Default::default()
            };
            options.lighting.light_shadows = 1;
            options.lighting.headlight_shadows = 8;
            let features = look::ShaderFeatures::of(&options, false, false, false);
            assert_eq!(features.vsm_compact_receivers, enabled);
            look::with_shader_features(features, || {
                for src in [
                    crate::agents::physical_materials_test_source(),
                    crate::props::prop_draw_source(),
                    look::city_shader_source(),
                ] {
                    let module = naga::front::wgsl::parse_str(&src)
                        .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&src)));
                    naga::valid::Validator::new(
                        naga::valid::ValidationFlags::all(),
                        naga::valid::Capabilities::all(),
                    )
                    .validate(&module)
                    .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&src)));
                }
            });
        }
    }

    /// Run each assembled receiver on the CPU. Only the two depth lookups
    /// are synthetic, with a distinct answer per level and a count even on
    /// misses. A declaration that the receiver never calls cannot pass.
    #[test]
    fn virtual_shadow_maps_compact_receivers_follow_requested_level() {
        use crate::wgsl_cpu::{Shader, V};

        let features = look::ShaderFeatures {
            virtual_shadow_maps: true,
            vsm_compact_receivers: true,
            ..look::ShaderFeatures::NONE
        };
        for clip in [false, true] {
            let old = crate::sun_rule::CLIP_SCOPED.replace(Some(clip));
            let sources = look::with_shader_features(features, || {
                let types = crate::props::pr_types_src();
                [
                    ("opaque props", crate::props::prop_draw_source_split(&types, true)),
                    ("cutout props", crate::props::prop_draw_source_split(&types, false)),
                    ("agents", crate::agents::physical_materials_test_source()),
                    ("city", look::city_shader_source()),
                ]
            });
            crate::sun_rule::CLIP_SCOPED.set(old);
            for (name, src) in sources {
                let src = src.replacen("fn lk_virtual_page(", r#"
                    var<private> test_sun_calls: u32;
                    var<private> test_sun_pages: u32;
                    fn lk_virtual_page(w: vec3f, n: vec3f, soft: bool, level: u32) -> f32 {
                        test_sun_calls++;
                        if ((test_sun_pages & (1u << level)) == 0u) { return -1.; }
                        return f32(level + 1u) / 8.;
                    }
                    fn test_real_page("#, 1);
                let module = naga::front::wgsl::parse_str(&src)
                    .unwrap_or_else(|e| panic!("{name}: {}", e.emit_to_string(&src)));
                naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
                    .validate(&module)
                    .unwrap_or_else(|e| panic!("{name}: {}", e.emit_to_string(&src)));
                let mut shader = Shader::new(module);
                shader.stub("lk_cascade", V::F(1.));
                let V::Ptr(look, _) = shader.global("look") else { unreachable!() };
                let V::Ptr(frame, _) = shader.global("frame") else { unreachable!() };
                let set = |field, row: [f32; 4]| {
                    shader.store(&V::Ptr(look, vec![shader.member("Look", field)]), V::vec(&row));
                };
                set("key_dir", [0., 1., 0., 1.]);
                set("cam_fwd", [1., 0., 0., 0.]);
                set("cascade_split", [12., 20., 40., 35.]);
                let tile = V::Ptr(look, vec![shader.member("Look", "lx"), 59, 0]);
                shader.store(&tile, V::F(520.)); // 512 interior
                let calls = shader.global("test_sun_calls");
                let pages = shader.global("test_sun_pages");
                let check = |distance: f32, focal: f32, mask, expected: f32, reads| {
                    set("ao_params", [0., 1. / focal, 0., 0.]);
                    shader.store(&pages, V::U(mask));
                    shader.store(&calls, V::U(0));
                    let pos = V::vec(&[distance, 0., 0.]);
                    let args = vec![pos, V::vec(&[0., 1., 0.])];
                    let vis = shader.call("lk_shadow", args).unwrap().f();
                    assert_eq!((vis, shader.load(&calls).u()), (expected, reads),
                        "{name}, clip={clip}, distance={distance}, focal={focal}, mask={mask}");
                };
                if name == "city" {
                    // The city can still advance past a missing level.
                    if clip {
                        check(4., 512., 1 << 3, 0.5, 2);
                    } else {
                        check(8., 512., 3, 0.1875, 2);
                    }
                    continue;
                }
                check(1., 512., 63, 0.125, 1);
                check(4., 512., 63, if clip { 0.375 } else { 0.125 }, 1);
                check(4., 1024., 63, if clip { 0.25 } else { 0.125 }, 1);
                check(4., 512., 1 << 3, 1., 1); // miss even with a coarser page
                check(7., 512., 63, if clip { 0.5 } else { 0.125 }, 1);
                check(8., 512., 63, if clip { 0.75 } else { 0.5625 }, 1);
                check(9., 512., 63, 1., 0);
                if clip {
                    check(4., 128., 63, 0.625, 1);
                    check(4., 64., 63, 0.75, 1);
                    check(4., 32., 63, 1., 0); // beyond the last level
                }
                check(-1., 512., 63, 1., 0);
                set("cascade_split", [3., 20., 40., 35.]);
                check(4., 512., 63, 1., 0);
                set("cascade_split", [12., 20., 40., 35.]);
                shader.store(&tile, V::F(0.));
                check(4., 512., 63, 1., 0);
                shader.store(&tile, V::F(520.));
                shader.store(&V::Ptr(frame, vec![shader.member("Frame", "copy_step"), 2]), V::F(1.));
                check(4., 512., 63, 1., 0);
            }
        }
    }

    #[test]
    fn virtual_shadow_maps_count_unique_samples_in_the_blend_band() {
        let mut samples = [0; SAMPLE_BINS];
        samples[0] = 3; // no mapping
        samples[3 | 4 | 8] = 6; // both levels and both depth halves
        samples[1 | 16] = 2; // fine mapped, coarse rejected
        samples[16] = 4; // overflow only
        let receipt = Receipt {
            ticket: Ticket {
                frame: 3,
                origin: [[0; 2]; residency::LEVELS],
                eye: view().eye,
                axes: view().axes,
                cells: [None; SLOTS],
                clip: false,
                written: [0; SLOTS],
            },
            votes: [0; ALL_CELLS],
            samples,
            clip_reads: [0; 2],
            bins: CasterBins::default(),
        };
        let stats = receipt.depth_samples();
        assert_eq!(stats["candidates"], 15);
        assert_eq!(stats["mapped"], 8);
        assert_eq!(stats["fine"], 8);
        assert_eq!(stats["coarse"], 6);
        assert_eq!(stats["overflow"], 6);
        assert_eq!(stats["static_depth"], 6);
        assert_eq!(stats["posed_depth"], 6);
    }

    #[test]
    fn unsupported_maps_and_disabled_shadows_do_not_allocate() {
        let mut options = look::LookOptions::default();
        assert!(!supported(&options));
        options.virtual_shadow_maps = true;
        assert!(supported(&options));
        options.shadows = false;
        assert!(!supported(&options));
        options.shadows = true;
        options.shadow_map = 1024;
        assert!(!supported(&options));
    }
}
