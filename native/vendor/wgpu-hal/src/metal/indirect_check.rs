//! Earth Online change (see EARTH-ONLINE.md): check every indirect draw's arguments.
//!
//! wgpu-core's indirect validation turns a draw whose index, vertex or instance range
//! leaves the bound buffer into an empty one, and a dispatch over the group limit too.
//! Before a run goes without it (`--no-indirect-validation`), this shows whether any
//! argument would ever have been changed. With `EO_CHECK_INDIRECT=1` each pass copies
//! the arguments it drew from, after it ends, and compares them on completion with the
//! buffers that were bound, by wgpu-core's own rules. Nothing is changed or dropped.
//! Without the variable nothing is recorded.
//!
//! Only with validation off does this layer see the renderer's own argument buffers;
//! draws from wgpu-core's rewritten copy are counted as `already validated`.
use alloc::{
    collections::BTreeMap,
    string::{String, ToString as _},
    sync::Arc,
    vec::Vec,
};
use core::sync::atomic::{AtomicU8, Ordering};
use objc2::{rc::Retained, runtime::ProtocolObject};
use objc2_metal::{
    MTLBlitCommandEncoder as _, MTLBuffer, MTLCommandBuffer, MTLCommandBufferStatus,
    MTLCommandEncoder as _, MTLDevice, MTLResource as _, MTLResourceOptions,
};
use parking_lot::Mutex;

/// 0: the variable not read yet, 1: off, 2: on.
static STATE: AtomicU8 = AtomicU8::new(0);

/// Turn the check on or off; until then `EO_CHECK_INDIRECT` decides. Off prints the counts.
pub fn set_indirect_check(on: bool) {
    let before = STATE.swap(1 + u8::from(on), Ordering::Relaxed);
    if before == 2 && !on {
        TOTALS.lock().print();
    }
}

pub(super) fn enabled() -> bool {
    match STATE.load(Ordering::Relaxed) {
        0 => {
            let on = std::env::var("EO_CHECK_INDIRECT").is_ok_and(|v| v != "0");
            set_indirect_check(on);
            on
        }
        state => state == 2,
    }
}

/// wgpu's default `max_compute_workgroups_per_dimension`.
const MAX_GROUPS: u32 = 65535;

/// What was found in one argument buffer.
#[derive(Clone, Copy, Debug, Default)]
pub struct IndirectCounts {
    /// Indirect draws looked at, the empty ones included.
    pub draws: u64,
    /// Of them, those that draw something.
    pub drawing: u64,
    pub dispatches: u64,
    /// Arguments the validation would have emptied.
    pub bad: u64,
}

struct Totals {
    buffers: BTreeMap<String, IndirectCounts>,
    validated: u64,
    failures_printed: u32,
    printed: Option<std::time::Instant>,
}

static TOTALS: Mutex<Totals> = Mutex::new(Totals {
    buffers: BTreeMap::new(),
    validated: 0,
    failures_printed: 0,
    printed: None,
});

/// Counts so far, per argument buffer label.
pub fn indirect_check_counts() -> Vec<(String, IndirectCounts)> {
    TOTALS
        .lock()
        .buffers
        .iter()
        .map(|(k, v)| (k.clone(), *v))
        .collect()
}

/// A pipeline's vertex buffer, as wgpu-core sizes it.
#[derive(Clone, Copy, Debug)]
pub(super) struct VertexStep {
    pub slot: u32,
    pub stride: u64,
    pub last_stride: u64,
    pub instance: bool,
}

#[derive(Clone, Copy, Debug)]
pub(super) enum Limits {
    Indexed { indices: u64, instances: u64 },
    Plain { vertices: u64, instances: u64 },
    Dispatch,
}

#[derive(Debug)]
struct Record {
    source: Retained<ProtocolObject<dyn MTLBuffer>>,
    offset: u64,
    count: u32,
    limits: Limits,
}

impl Record {
    fn stride(&self) -> u64 {
        match self.limits {
            Limits::Indexed { .. } => 20,
            Limits::Plain { .. } => 16,
            Limits::Dispatch => 12,
        }
    }
}

/// The open pass's indirect work.
#[derive(Debug, Default)]
pub(super) struct Watch {
    pass: String,
    steps: Arc<[VertexStep]>,
    records: Vec<Record>,
}

impl Watch {
    pub fn begin(&mut self, pass: Option<&str>) {
        self.pass = pass.unwrap_or("").to_string();
        self.steps = Arc::default();
        self.records.clear();
    }

    pub fn pipeline(&mut self, steps: &Arc<[VertexStep]>) {
        self.steps = Arc::clone(steps);
    }

    /// The shortest vertex and instance buffers, by the pipeline's steps and the sizes bound
    /// (wgpu-core's `VertexLimits`). `size` gives a slot's bound size, 0 when unbound.
    pub fn vertex_limits(&self, size: impl Fn(u32) -> u64) -> (u64, u64) {
        let (mut vertices, mut instances) = (u64::MAX, u64::MAX);
        for step in self.steps.iter() {
            let bound = size(step.slot);
            let limit = if bound < step.last_stride {
                0
            } else if step.stride == 0 {
                continue;
            } else {
                (bound - step.last_stride) / step.stride + 1
            };
            let shortest = if step.instance {
                &mut instances
            } else {
                &mut vertices
            };
            *shortest = (*shortest).min(limit);
        }
        (vertices, instances)
    }

    pub fn record(
        &mut self,
        source: &Retained<ProtocolObject<dyn MTLBuffer>>,
        offset: u64,
        count: u32,
        limits: Limits,
    ) {
        if count > 0 {
            self.records.push(Record {
                source: source.clone(),
                offset,
                count,
                limits,
            });
        }
    }

    pub fn clear(&mut self) {
        self.records.clear();
    }

    /// Copy the arguments after the pass that read them and check them when it has run.
    pub fn flush(
        &mut self,
        device: &ProtocolObject<dyn MTLDevice>,
        commands: &ProtocolObject<dyn MTLCommandBuffer>,
    ) {
        if self.records.is_empty() {
            return;
        }
        let records = core::mem::take(&mut self.records);
        let bytes: u64 = records
            .iter()
            .map(|r| r.stride() * u64::from(r.count))
            .sum();
        let (Some(copy), Some(blit)) = (
            device
                .newBufferWithLength_options(bytes as usize, MTLResourceOptions::StorageModeShared),
            commands.blitCommandEncoder(),
        ) else {
            std::eprintln!(
                "indirect check: no memory for {bytes} B; {:?} unchecked",
                self.pass
            );
            return;
        };
        let mut at = 0;
        for r in &records {
            let size = r.stride() * u64::from(r.count);
            unsafe {
                blit.copyFromBuffer_sourceOffset_toBuffer_destinationOffset_size(
                    &r.source,
                    r.offset as usize,
                    &copy,
                    at as usize,
                    size as usize,
                )
            };
            at += size;
        }
        blit.endEncoding();
        let pass = self.pass.clone();
        let block = block2::RcBlock::new(
            move |done: core::ptr::NonNull<ProtocolObject<dyn MTLCommandBuffer>>| {
                // SAFETY: Metal hands the handler the live buffer that completed.
                let status = unsafe { done.as_ref() }.status();
                if status != MTLCommandBufferStatus::Completed {
                    std::eprintln!("indirect check: {pass:?} did not complete; unchecked");
                    return;
                }
                // SAFETY: a shared buffer of `bytes` bytes that the finished copy wrote.
                let words = unsafe {
                    core::slice::from_raw_parts(
                        copy.contents().as_ptr().cast::<u32>(),
                        bytes as usize / 4,
                    )
                };
                check(&pass, &records, words);
            },
        );
        unsafe { commands.addCompletedHandler(block2::RcBlock::as_ptr(&block)) };
    }
}

fn check(pass: &str, records: &[Record], mut words: &[u32]) {
    let mut totals = TOTALS.lock();
    for r in records {
        let label = r
            .source
            .label()
            .map(|l| l.to_string())
            .unwrap_or_else(|| "(unlabelled)".to_string());
        let (args, rest) = words.split_at(r.stride() as usize / 4 * r.count as usize);
        words = rest;
        if label.contains("validation destination") {
            totals.validated += u64::from(r.count);
            continue;
        }
        let mut found = IndirectCounts::default();
        for (i, a) in args.chunks_exact(r.stride() as usize / 4).enumerate() {
            let over =
                |first: u32, count: u32, limit: u64| u64::from(first) + u64::from(count) > limit;
            let (bad, limits) = match r.limits {
                Limits::Indexed { indices, instances } => {
                    found.draws += 1;
                    found.drawing += u64::from(a[0] > 0 && a[1] > 0);
                    (
                        over(a[2], a[0], indices) || over(a[4], a[1], instances),
                        (indices, instances),
                    )
                }
                Limits::Plain {
                    vertices,
                    instances,
                } => {
                    found.draws += 1;
                    found.drawing += u64::from(a[0] > 0 && a[1] > 0);
                    (
                        over(a[2], a[0], vertices) || over(a[3], a[1], instances),
                        (vertices, instances),
                    )
                }
                Limits::Dispatch => {
                    found.dispatches += 1;
                    (
                        a.iter().any(|&n| n > MAX_GROUPS),
                        (u64::from(MAX_GROUPS), 0),
                    )
                }
            };
            if bad {
                found.bad += 1;
                if totals.failures_printed < 40 {
                    totals.failures_printed += 1;
                    std::eprintln!(
                        "indirect check: BAD pass {pass:?} buffer {label:?} command {i} at byte {}: {a:?} limits {limits:?}",
                        r.offset + i as u64 * r.stride()
                    );
                }
            }
        }
        let sum = totals.buffers.entry(label).or_default();
        sum.draws += found.draws;
        sum.drawing += found.drawing;
        sum.dispatches += found.dispatches;
        sum.bad += found.bad;
    }
    if totals.printed.is_none_or(|t| t.elapsed().as_secs() >= 5) {
        totals.print();
    }
}

impl Totals {
    fn print(&mut self) {
        self.printed = Some(std::time::Instant::now());
        let all = self
            .buffers
            .values()
            .fold(IndirectCounts::default(), |a, b| IndirectCounts {
                draws: a.draws + b.draws,
                drawing: a.drawing + b.drawing,
                dispatches: a.dispatches + b.dispatches,
                bad: a.bad + b.bad,
            });
        std::eprintln!(
            "indirect check: {} draws ({} drawing), {} dispatches, {} bad, {} already validated (not checked)",
            all.draws, all.drawing, all.dispatches, all.bad, self.validated
        );
        for (label, c) in &self.buffers {
            std::eprintln!(
                "indirect check:   {label:?} draws {} drawing {} dispatches {} bad {}",
                c.draws,
                c.drawing,
                c.dispatches,
                c.bad
            );
        }
    }
}
