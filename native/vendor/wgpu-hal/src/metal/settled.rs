//! Earth Online change (see vendor/wgpu-hal/EARTH-ONLINE.md): pipelines with the settled
//! values of their uniform buffers built in.
//!
//! The large shaders read hundreds of switches, limits and strengths from uniform buffers.
//! The CPU writes the same values every frame, but Apple's compiler has to keep the code, and
//! above all the registers, for any value. What does not fit in the registers goes to memory
//! at every pixel. With the values known, the same shader does less and spills less.
//!
//! Off unless [`set_settled_uniforms`] turns it on before the buffers and pipelines are made.
//! Then:
//!
//! - every uniform buffer that only the CPU writes has a [`Block`]: its present contents, read
//!   from wgpu-core's staging copies, and when each word last changed;
//! - every pipeline that reads a uniform buffer in its fragment or compute stage has
//!   [`Twins`]: what it was made from, which block each binding holds, and its [`Variant`]s.
//!   A variant is the same pipeline from the same module, with each read of a settled word
//!   replaced by its value in naga's IR, and the list of the words it relies on;
//! - a draw or dispatch takes a variant only if the blocks bound now hold exactly the values
//!   it relies on. Otherwise it takes the pipeline as it was made. A changed word takes effect
//!   in the pass that is encoded next. Without this module it also does in passes encoded earlier
//!   for the same submission, so every command buffer keeps what its variants rely on until it is
//!   submitted: a word that changed in between is never built in again, and the command buffer
//!   counts in [`SettledUniforms::late`];
//! - variants are built on threads of their own once a pipeline is in use. Nothing waits.
//!   The first has the whole numbers that have held for a moment (switches, counts, modes).
//!   A second one, some time later, also has every other value that has held for longer and
//!   changed a few times at most since the start (a scene change, not a camera or a clock).
//!   If one of those does change, the first still fits;
//! - what a variant that was in use for a while relied on is kept for the next run, which has it
//!   built before any other (`settled/memory.rs`).
//!
//! Vertex stages keep their uniforms: positions stay the same bits in every pass.

use super::pipeline_threads::{OwnedComputePipelineDescriptor, OwnedRenderPipelineDescriptor};
use alloc::{
    borrow::Cow,
    string::String,
    sync::{Arc, Weak},
    vec::Vec,
};
use core::{cell::Cell, fmt, ptr::NonNull};
use naga::{Expression, Handle, Literal, Scalar, ScalarKind, Statement, TypeInner, VectorSize};
use parking_lot::Mutex;
use std::{
    collections::HashMap,
    sync::{
        atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicU8, Ordering},
        Condvar, Mutex as StdMutex, OnceLock,
    },
    time::Instant,
};

mod memory;
mod order;
pub use memory::remember_settled_uniforms;
use memory::Words;

/// Builder threads (0: off, nothing is tracked and no pipeline keeps its descriptor).
static THREADS: AtomicU32 = AtomicU32::new(0);
/// Whether draws take the variants (they are built either way).
static IN_USE: AtomicBool = AtomicBool::new(true);
/// Milliseconds a whole number must have kept its value before it is built in.
static HOLD_MS: AtomicU32 = AtomicU32::new(1500);
/// The same for any other value, if it changed no more than [`FEW`] times (0: never built in).
static STILL_MS: AtomicU32 = AtomicU32::new(0);
/// Uses of a pipeline without a fitting variant before one is asked for.
static MISSES: AtomicU32 = AtomicU32::new(24);

/// Milliseconds a word must have kept its value if it ever held something other than a whole
/// number (a camera or a fade at rest is no switch).
const MIXED_MS: u32 = 20_000;
/// How often a word may have changed since the start and be built in with a value that is not a
/// whole number. What follows the camera, the clock or the exposure is soon past it, so a view
/// at rest gets no pipeline that a view in motion would not have.
const FEW: u8 = 8;
/// A variant built while some words have not held long enough is followed by one with them, if
/// they need no longer than this (milliseconds).
const SOON_MS: u32 = 30_000;
/// Milliseconds between two variants of one pipeline.
const NEXT_MS: u32 = 4_000;
/// The longest wait after a try with nothing to build in: the first is as long as a whole number
/// has to hold, and each one after it twice as long.
const BARE_MS: u32 = 10_000;
/// Milliseconds a variant that left is kept: command buffers do not retain it, and one may wait
/// for a long time behind a GPU that is stuck.
const LEFT_MS: u32 = 600_000;
/// Variants kept a pipeline (the one used longest ago leaves first), and the most that are built
/// soon after the one before (`order::Churn`).
const KEEP: usize = 6;
const MOST: u32 = 16;
/// Milliseconds after which more is looked for to build in than an earlier run had.
const AGAIN_MS: u32 = 45_000;
/// Pipelines that are built before others of the same worth: parts of their labels, the first first.
static FIRST: StdMutex<&'static [&'static str]> = StdMutex::new(&[]);

/// Build the settled values of uniform buffers into the pipelines, on `threads` threads (0: off).
/// Only buffers and pipelines made after this call take part.
pub fn set_settled_uniforms(threads: u32) {
    THREADS.store(threads, Ordering::Relaxed);
}

/// Take the variants built so far (true, the start value) or the pipelines as they were made.
/// Can change between any two passes.
pub fn use_settled_uniforms(on: bool) {
    IN_USE.store(on, Ordering::Relaxed);
}

/// How long a whole number must have held (milliseconds), how long any other value that seldom
/// changes (0: never built in), and after how many uses a pipeline gets a variant.
pub fn settle_uniforms_after(hold_ms: u32, still_ms: u32, uses: u32) {
    HOLD_MS.store(hold_ms, Ordering::Relaxed);
    STILL_MS.store(still_ms, Ordering::Relaxed);
    MISSES.store(uses, Ordering::Relaxed);
}

/// Pipelines whose labels have one of these parts get their variants before the others, those with
/// the first part first of all.
pub fn settle_uniforms_first(labels: &'static [&'static str]) {
    *FIRST.lock().unwrap_or_else(|e| e.into_inner()) = labels;
}

fn on() -> bool {
    THREADS.load(Ordering::Relaxed) > 0
}

/// The renderer's frames, for what a pipeline issued in the last one.
static FRAME: AtomicU32 = AtomicU32::new(1);
/// The pixels of the frame the renderer draws (0: not said).
static SCREEN: AtomicU64 = AtomicU64::new(0);
/// Pixels on screen by pipeline label, where the renderer knows them.
static PIXELS: StdMutex<Option<HashMap<String, u64>>> = StdMutex::new(None);
/// Every pipeline that can have variants, for [`settled_uniforms_rows`].
static ALL: StdMutex<(Vec<Job>, usize)> = StdMutex::new((Vec::new(), 0));

/// A frame of `screen` pixels begins.
pub fn settled_uniforms_frame(screen: u64) {
    SCREEN.store(screen, Ordering::Relaxed);
    FRAME.fetch_add(1, Ordering::Relaxed);
}

/// The pixels the pipelines with these labels draw now. Takes the place of what was said before.
/// A pipeline without a figure goes by an estimate from what it issued (`settled/order.rs`).
pub fn settled_uniforms_pixels(pixels: Vec<(String, u64)>) {
    *PIXELS.lock().unwrap_or_else(|e| e.into_inner()) = Some(pixels.into_iter().collect());
}

fn pixels_of(label: &str) -> Option<u64> {
    PIXELS.lock().unwrap_or_else(|e| e.into_inner()).as_ref()?.get(label).copied()
}

/// One pipeline, as [`settled_uniforms_rows`] shows it.
#[derive(Clone, Debug)]
pub struct SettledRow {
    pub label: String,
    /// Pixels on screen now; `estimated` unless the renderer counted them.
    pub pixels: u64,
    pub estimated: bool,
    /// `yes`, `no`, `waiting` (for a builder, or in one) or `failed`.
    pub settled: &'static str,
    /// Milliseconds since `settled` became what it is.
    pub for_ms: u32,
}

/// The pipelines that are on screen now.
pub fn settled_uniforms_rows() -> Vec<SettledRow> {
    let all = ALL.lock().unwrap_or_else(|e| e.into_inner());
    all.0.iter().filter_map(Job::row).collect()
}

const SHOWN: [&str; 4] = ["no", "yes", "waiting", "failed"];
const NO: u8 = 0;
const YES: u8 = 1;
const WAITING: u8 = 2;
const FAILED: u8 = 3;

macro_rules! counters {
    ($($(#[$doc:meta])* $name:ident),* $(,)?) => {
        /// Counts since the process started.
        #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
        pub struct SettledUniforms { $($(#[$doc])* pub $name: u64,)* }
        #[allow(non_upper_case_globals)]
        mod count { use super::AtomicU64; $(pub static $name: AtomicU64 = AtomicU64::new(0);)* }
        /// What [`set_settled_uniforms`] did so far.
        pub fn settled_uniforms() -> SettledUniforms {
            SettledUniforms { $($name: count::$name.load(Ordering::Relaxed),)* }
        }
    };
}
counters!(
    /// Uniform buffers whose contents are followed.
    buffers,
    /// Pipelines that can have variants.
    pipelines,
    /// Variants built.
    variants,
    /// Those of them that an earlier run had in use.
    remembered,
    /// Tries that found nothing settled to build in.
    bare,
    /// Variants that failed to build (the pipeline keeps its uniforms).
    failed,
    /// Pipelines waiting for a builder, or in one.
    waiting,
    /// Uniform reads replaced by values, over all variants.
    reads,
    /// Pipeline uses with a variant, and without one that fits.
    uses_settled,
    uses_general,
    /// Changes of a word to or from a value that a variant relies on.
    changes,
    /// Command buffers with a variant that no longer held when they were submitted: its passes
    /// had an old value for this once.
    late,
    /// Milliseconds of building, over all threads.
    build_ms,
);

/// `EO_SETTLED_LOG=1` (diagnostic): a line for each variant, and for each value that one loses.
fn log() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("EO_SETTLED_LOG").is_some())
}

fn add(c: &AtomicU64, n: u64) {
    c.fetch_add(n, Ordering::Relaxed);
}

fn now_ms() -> u32 {
    static START: OnceLock<Instant> = OnceLock::new();
    START.get_or_init(Instant::now).elapsed().as_millis() as u32
}

/// What a uniform buffer holds.
#[derive(Debug)]
pub(super) struct Block {
    held: Mutex<Held>,
    /// Moves when a word enters or leaves a value that a variant relies on.
    version: AtomicU32,
    /// The buffer's name, for the log.
    name: String,
}

#[derive(Debug)]
struct Held {
    words: Vec<Word>,
    /// The values that variants rely on, by word.
    wanted: HashMap<u32, Vec<u32>>,
}

impl Held {
    /// Whether these words have these values, and may be relied on.
    fn has(&self, words: &[(u32, u32)]) -> bool {
        words.iter().all(|&(at, bits)| {
            self.words
                .get(at as usize)
                .is_some_and(|w| w.known && !w.late && w.bits == bits)
        })
    }
}

#[derive(Clone, Copy, Debug, Default)]
struct Word {
    bits: u32,
    /// When it last changed.
    since: u32,
    /// How often it left a value that a variant relied on.
    broken: u8,
    known: bool,
    /// How often it changed after its first value.
    changes: u8,
    /// It held something other than a whole number.
    mixed: bool,
    /// It is in [`Held::wanted`].
    wanted: bool,
    /// It changed between a pass that had it built in and the submit: no variant may rely on it.
    late: bool,
}

/// Whether the bits are a whole number of modest size, as a float or as an integer: switches,
/// counts and modes are.
fn whole(bits: u32) -> bool {
    const LARGE: u32 = 1 << 20;
    let f = f32::from_bits(bits);
    (f.abs() <= LARGE as f32 && f == f.trunc()) || (bits as i32).unsigned_abs() < LARGE
}

impl Word {
    /// How long it has to hold its present value to be built in. None: as it is, never.
    fn needs(&self) -> Option<u32> {
        if !self.known || self.late {
            return None;
        }
        // 24 s, 96 s, ...: each time it cost a variant it has to hold for longer
        let again = match self.broken {
            0 => 0,
            n => 6_000u32.saturating_mul(4u32.saturating_pow(n.min(8).into())),
        };
        if whole(self.bits) {
            let mixed = if self.mixed { MIXED_MS } else { 0 };
            return Some(HOLD_MS.load(Ordering::Relaxed).max(mixed).max(again));
        }
        let still = STILL_MS.load(Ordering::Relaxed);
        (still > 0 && self.changes <= FEW).then_some(still.max(again))
    }
}

impl Block {
    /// The block of a new buffer, if the CPU alone writes it and shaders read it as a uniform.
    pub(super) fn new(desc: &crate::BufferDescriptor<'_>) -> Option<Arc<Self>> {
        use wgt::BufferUses as U;
        let plain = U::UNIFORM | U::COPY_DST | U::COPY_SRC;
        if !on() || !desc.usage.contains(U::UNIFORM | U::COPY_DST) || !plain.contains(desc.usage) {
            return None;
        }
        if desc.size == 0 || desc.size > 64 << 10 {
            return None;
        }
        add(&count::buffers, 1);
        let words = alloc::vec![Word::default(); desc.size.div_ceil(4) as usize];
        Some(Arc::new(Self {
            held: Mutex::new(Held { words, wanted: HashMap::new() }),
            version: AtomicU32::new(0),
            name: desc.label.unwrap_or_default().into(),
        }))
    }

    /// The words from byte `offset` on are now `new`.
    fn write(&self, offset: u64, new: impl Iterator<Item = u32>) {
        let now = now_ms();
        let first = offset as usize / 4;
        let mut moved = false;
        let mut held = self.held.lock();
        let Held { words, wanted } = &mut *held;
        let Some(words) = words.get_mut(first..) else { return };
        for (i, (word, bits)) in words.iter_mut().zip(new).enumerate() {
            if word.known && word.bits == bits {
                continue;
            }
            if word.wanted {
                let values = wanted.get(&((first + i) as u32));
                let is = |b: u32| values.is_some_and(|v| v.contains(&b));
                if word.known && is(word.bits) {
                    word.broken = word.broken.saturating_add(1);
                    moved = true;
                    if log() {
                        let (old, f) = (word.bits, f32::from_bits);
                        std::eprintln!(
                            "settled: {} word {} goes from {:?} ({old}) to {:?} ({bits}) after {} ms, time {}",
                            self.name, first + i, f(old), f(bits), now.wrapping_sub(word.since), word.broken
                        );
                    }
                }
                moved |= is(bits);
            }
            word.changes = word.changes.saturating_add(word.known.into());
            word.mixed |= !whole(bits);
            word.bits = bits;
            word.since = now;
            word.known = true;
        }
        if moved {
            self.moved();
        }
    }

    /// (with `held` locked)
    fn moved(&self) {
        self.version.fetch_add(1, Ordering::Release);
        add(&count::changes, 1);
    }

    /// `size` bytes were copied from `src`, which wgpu-core filled for this copy.
    ///
    /// # Safety
    /// `src` points to `size` readable bytes that no one writes meanwhile.
    pub(super) unsafe fn copied(&self, src: NonNull<u8>, offset: u64, size: u64) {
        let mut bytes = alloc::vec![0u8; size as usize];
        // (one read of it all: the memory is write-combined)
        unsafe { core::ptr::copy_nonoverlapping(src.as_ptr(), bytes.as_mut_ptr(), bytes.len()) };
        self.write(offset, bytes.chunks_exact(4).map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]])));
    }

    /// A command buffer sets `size` bytes to zero, but it may never be submitted: what they hold
    /// is not known until the CPU writes them again.
    pub(super) fn cleared(&self, offset: u64, size: u64) {
        self.forget(offset, size, |word| {
            word.changes = word.changes.saturating_add(word.known.into());
            word.known = false;
        });
    }

    /// The GPU writes to these bytes, or they are copied from a buffer that may still change:
    /// never again is one of their words built in. The rest of the buffer stays as it is.
    pub(super) fn lost(&self, offset: u64, size: u64) {
        self.forget(offset, size, |word| {
            let (wanted, late) = (word.wanted, word.late);
            *word = Word { broken: u8::MAX, changes: u8::MAX, mixed: true, wanted, late, ..Word::default() };
        });
    }

    fn forget(&self, offset: u64, size: u64, mut change: impl FnMut(&mut Word)) {
        let mut held = self.held.lock();
        let (first, end) = (offset as usize / 4, offset.saturating_add(size).div_ceil(4) as usize);
        let end = end.min(held.words.len());
        let mut moved = false;
        for word in held.words.get_mut(first..end).into_iter().flatten() {
            moved |= word.wanted && word.known;
            change(word);
        }
        if moved {
            self.moved();
        }
    }

    /// The values that are settled at `now`, and when more will be if nothing changes.
    fn settled(&self, now: u32) -> (Vec<Option<u32>>, Option<u32>) {
        let mut more = None;
        let held = self.held.lock();
        let value = |w: &Word| {
            let needs = w.needs()?;
            if now.wrapping_sub(w.since) >= needs {
                return Some(w.bits);
            }
            if needs <= SOON_MS {
                more = more.max(Some(w.since.saturating_add(needs)));
            }
            None
        };
        let values = held.words.iter().map(value).collect();
        (values, more)
    }

    /// From now on `version` moves when one of these words enters or leaves its value.
    fn want(&self, values: &[(u32, u32)]) {
        let mut held = self.held.lock();
        let Held { words, wanted } = &mut *held;
        for &(at, bits) in values {
            words[at as usize].wanted = true;
            let list = wanted.entry(at).or_default();
            if !list.contains(&bits) {
                list.push(bits);
            }
        }
    }
}

/// A uniform buffer bound by a bind group: its binding and block.
pub(super) type Uniform = (u32, Arc<Block>);

/// The uniform buffers of a bind group whose contents are followed.
pub(super) fn uniforms(
    desc: &crate::BindGroupDescriptor<
        super::BindGroupLayout,
        super::Buffer,
        super::Sampler,
        super::TextureView,
        super::AccelerationStructure,
    >,
) -> Option<Arc<[Uniform]>> {
    if !on() {
        return None;
    }
    let mut out = Vec::new();
    for entry in desc.entries {
        let uniform = desc.layout.entries.iter().any(|l| {
            l.binding == entry.binding
                && l.count.is_none()
                && matches!(
                    l.ty,
                    wgt::BindingType::Buffer {
                        ty: wgt::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        ..
                    }
                )
        });
        if !uniform {
            continue;
        }
        let source = &desc.buffers[entry.resource_index as usize];
        if let (0, Some(block)) = (source.offset, &source.buffer.settled) {
            out.push((entry.binding, block.clone()));
        }
    }
    (!out.is_empty()).then(|| out.into())
}

/// A bind group's index and the binding in it.
type Slot = (u32, u32);

/// The words a variant relies on, of one binding.
#[derive(Debug)]
struct Reliance {
    slot: Slot,
    block: Arc<Block>,
    /// Word and value; [`Block::want`] has them all.
    words: Vec<(u32, u32)>,
    /// The block's version when the words were last compared, times two, plus one if they held.
    seen: AtomicU64,
}

impl Reliance {
    fn holds(&self) -> bool {
        let version = u64::from(self.block.version.load(Ordering::Acquire));
        let seen = self.seen.load(Ordering::Relaxed);
        if seen >> 1 == version {
            return seen & 1 == 1;
        }
        let held = self.block.held.lock();
        // (the version cannot move while the lock is held)
        let version = u64::from(self.block.version.load(Ordering::Acquire));
        let same = held.has(&self.words);
        self.seen.store(version << 1 | u64::from(same), Ordering::Relaxed);
        same
    }

    /// A pass has these values built in, and it is submitted now: whether they still hold. Those
    /// that do not are never built in again, and no variant with them is taken again.
    fn held_until_now(&self) -> bool {
        if self.holds() {
            return true;
        }
        let mut held = self.block.held.lock();
        let (mut same, mut moved) = (true, false);
        for &(at, bits) in &self.words {
            let Some(word) = held.words.get_mut(at as usize) else { continue };
            if word.known && word.bits == bits {
                continue;
            }
            same = false;
            if core::mem::replace(&mut word.late, true) {
                continue;
            }
            moved = true;
            let f = f32::from_bits;
            log::warn!(
                "settled uniforms: {} word {at} went from {:?} ({bits}) to {:?} ({}) between a pass and its submit",
                self.block.name, f(bits), f(word.bits), word.bits
            );
        }
        if moved {
            self.block.moved();
        }
        same
    }
}

/// What the variants of a command buffer rely on.
#[derive(Debug, Default)]
pub(super) struct Taken(Vec<Arc<[Reliance]>>);

/// A pipeline with some uniform words built in.
#[derive(Debug)]
pub(super) struct Variant<P> {
    relies: Arc<[Reliance]>,
    uses: AtomicU32,
    pub(super) pipeline: P,
}

impl<P> Variant<P> {
    fn words(&self) -> usize {
        self.relies.iter().map(|r| r.words.len()).sum()
    }
}

type Stage<'a> = (naga::ShaderStage, crate::ProgrammableStage<'a, super::ShaderModule>);

/// What render and compute pipelines do differently.
pub(super) trait Kind: Send + Sync + Sized + 'static {
    type Built: Send + Sync + fmt::Debug;
    fn stage(&self) -> Option<Stage<'_>>;
    fn label(&self) -> &str;
    /// The pipeline with the stage's code from `module`, whose constants are worked in.
    fn build(
        &self,
        device: &super::Device,
        module: &super::ShaderModule,
    ) -> Result<Self::Built, crate::PipelineError>;
    fn job(twins: Weak<Twins<Self>>) -> Job;
}

impl Kind for OwnedRenderPipelineDescriptor {
    type Built = super::BuiltRenderPipeline;
    fn stage(&self) -> Option<Stage<'_>> {
        self.fragment().map(|s| (naga::ShaderStage::Fragment, s))
    }
    fn label(&self) -> &str {
        self.name()
    }
    fn build(
        &self,
        device: &super::Device,
        module: &super::ShaderModule,
    ) -> Result<Self::Built, crate::PipelineError> {
        self.with_fragment_from(Some(module), |desc| unsafe {
            crate::Device::create_render_pipeline(device, desc)
        })
        .map(super::RenderPipeline::into_built)
    }
    fn job(twins: Weak<Twins<Self>>) -> Job {
        Job::Render(twins)
    }
}

impl Kind for OwnedComputePipelineDescriptor {
    type Built = super::BuiltComputePipeline;
    fn stage(&self) -> Option<Stage<'_>> {
        Some((naga::ShaderStage::Compute, self.compute()))
    }
    fn label(&self) -> &str {
        self.name()
    }
    fn build(
        &self,
        device: &super::Device,
        module: &super::ShaderModule,
    ) -> Result<Self::Built, crate::PipelineError> {
        self.with_code_from(Some(module), |desc| unsafe {
            crate::Device::create_compute_pipeline(device, desc)
        })
        .map(super::ComputePipeline::into_built)
    }
    fn job(twins: Weak<Twins<Self>>) -> Job {
        Job::Compute(twins)
    }
}

/// It can ask for a variant.
const FRESH: u8 = 0;
/// A builder has it, or will.
const ASKED: u8 = 1;
/// It asks for no more variants; those it has stay in use.
const DONE: u8 = 2;

/// What a pipeline's variants are made from, and those built.
pub(super) struct Twins<K: Kind> {
    from: K,
    device: super::Device,
    state: AtomicU8,
    misses: AtomicU32,
    /// Not before this time is another variant asked for.
    not_before: AtomicU32,
    /// Builds that failed.
    fails: AtomicU8,
    /// Of the module it is made from: its expressions.
    size: usize,
    /// What is known of its pixels, and what is guessed (`settled/order.rs`).
    used: order::Used,
    guessed: order::Used,
    /// The threads of its last direct dispatch.
    direct: AtomicU64,
    /// The words of an earlier run are what was asked for.
    soon: AtomicBool,
    /// What the status says of it (`SHOWN`), and since when.
    shown: AtomicU8,
    shown_since: AtomicU32,
    inner: Mutex<Inner<K::Built>>,
}

struct Inner<P> {
    /// The block each uniform binding holds; none for one that did not always hold the same.
    bound: Vec<(Slot, Option<Arc<Block>>)>,
    /// The one used last comes first.
    variants: Vec<Arc<Variant<P>>>,
    /// Those that left, and when.
    left: Vec<(u32, Arc<Variant<P>>)>,
    built: u32,
    /// Tries since the last variant that found nothing to build in.
    bare: u32,
    /// When a variant with more values can be built, though one fits.
    again: Option<u32>,
    /// What variants of earlier runs had built in and none has here yet (`None`: not looked up).
    known: Option<Vec<Arc<Words>>>,
    /// The one of them that is built next.
    next: Option<Arc<Words>>,
    /// When it was first used without a variant.
    since: Option<u32>,
    churn: order::Churn,
}

impl<K: Kind> fmt::Debug for Twins<K> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Twins({:?})", self.from.label())
    }
}

std::thread_local! {
    /// The pipeline made on this thread gets no variants: it is one, or its handle has them.
    static WITHOUT: Cell<bool> = const { Cell::new(false) };
}

/// Run `make`; the pipelines it creates get no variants.
pub(super) fn without<R>(make: impl FnOnce() -> R) -> R {
    struct Restore(bool);
    impl Drop for Restore {
        fn drop(&mut self) {
            WITHOUT.set(self.0);
        }
    }
    let _restore = Restore(WITHOUT.replace(true));
    make()
}

impl<K: Kind> Twins<K> {
    /// For a new pipeline whose fragment or compute stage is `stage`, if that reads a uniform.
    pub(super) fn new(
        device: &super::Device,
        stage: Option<Stage<'_>>,
        from: impl FnOnce() -> K,
    ) -> Option<Arc<Self>> {
        if !on() || WITHOUT.get() {
            return None;
        }
        let (stage, s) = stage?;
        let super::ShaderModuleSource::Naga(shader) = &*s.module.source else { return None };
        let entries = &shader.module.entry_points;
        let at = entries.iter().position(|e| e.stage == stage && e.name == s.entry_point)?;
        let used = shader.info.get_entry_point(at);
        let reads = shader.module.global_variables.iter().any(|(h, g)| {
            g.space == naga::AddressSpace::Uniform && g.binding.is_some() && !used[h].is_empty()
        });
        if !reads {
            return None;
        }
        add(&count::pipelines, 1);
        let size = shader.module.functions.iter().map(|(_, f)| f.expressions.len()).sum::<usize>()
            + shader.module.entry_points.iter().map(|e| e.function.expressions.len()).sum::<usize>();
        let twins = Arc::new(Self {
            from: from(),
            device: device.for_worker(),
            state: AtomicU8::new(FRESH),
            misses: AtomicU32::new(0),
            not_before: AtomicU32::new(0),
            fails: AtomicU8::new(0),
            size,
            used: order::Used::default(),
            guessed: order::Used::default(),
            direct: AtomicU64::new(0),
            soon: AtomicBool::new(false),
            shown: AtomicU8::new(NO),
            shown_since: AtomicU32::new(now_ms()),
            inner: Mutex::new(Inner {
                bound: Vec::new(),
                variants: Vec::new(),
                left: Vec::new(),
                built: 0,
                bare: 0,
                again: None,
                known: None,
                next: None,
                since: None,
                churn: order::Churn::default(),
            }),
        });
        let mut all = ALL.lock().unwrap_or_else(|e| e.into_inner());
        all.0.push(K::job(Arc::downgrade(&twins)));
        // (those that are gone leave when the list has doubled)
        if all.0.len() >= all.1.max(512) {
            all.0.retain(|job| job.lives());
            all.1 = 2 * all.0.len();
        }
        drop(all);
        Some(twins)
    }

    fn show(&self, shown: u8) {
        if self.shown.swap(shown, Ordering::Relaxed) != shown {
            self.shown_since.store(now_ms(), Ordering::Relaxed);
        }
    }

    /// Its pixels, and whether the renderer counted them.
    fn amount(&self) -> (u64, bool) {
        if let Some(pixels) = pixels_of(self.from.label()) {
            return (pixels, true);
        }
        let frame = FRAME.load(Ordering::Relaxed);
        let (known, guessed) = (self.used.amount(frame), self.guessed.amount(frame));
        (order::pixels(known, guessed, SCREEN.load(Ordering::Relaxed)), false)
    }

    fn key(&self) -> order::Key {
        order::Key {
            worth: order::worth(self.amount().0, self.size),
            soon: self.soon.load(Ordering::Relaxed),
            rank: self.rank(),
            size: self.size,
        }
    }

    fn row(&self) -> Option<SettledRow> {
        let (pixels, counted) = self.amount();
        (pixels > 0).then(|| SettledRow {
            label: self.from.label().into(),
            pixels,
            estimated: !counted,
            settled: SHOWN[usize::from(self.shown.load(Ordering::Relaxed))],
            for_ms: now_ms().wrapping_sub(self.shown_since.load(Ordering::Relaxed)),
        })
    }

    /// A builder panicked: nothing more is tried.
    fn broke(&self) {
        self.state.store(DONE, Ordering::Relaxed);
        self.show(FAILED);
    }

    /// The variant that relies on just what the bound blocks hold, if there is one.
    fn pick(self: &Arc<Self>, groups: &Groups) -> Option<Arc<Variant<K::Built>>> {
        if !IN_USE.load(Ordering::Relaxed) {
            return None;
        }
        let mut inner = self.inner.lock();
        // Of those that fit, the one with the most built in.
        let best = inner
            .variants
            .iter()
            .enumerate()
            .filter(|(_, v)| v.relies.iter().all(|r| groups.holds(r.slot, &r.block) && r.holds()))
            .max_by_key(|(_, v)| v.words())
            .map(|(i, _)| i);
        if let Some(i) = best {
            let variant = inner.variants[i].clone();
            if i > 0 {
                inner.variants[..=i].rotate_right(1);
            }
            add(&count::uses_settled, 1);
            self.show(YES);
            let again = inner.again.is_some_and(|at| now_ms() >= at);
            if again {
                inner.again = None;
            }
            drop(inner);
            if again {
                self.ask(false);
            }
            if variant.uses.fetch_add(1, Ordering::Relaxed) + 1 == memory::worth() {
                let words = variant.relies.iter().map(|r| (r.slot, r.words.clone())).collect();
                if memory::keep(self.from.label(), words) {
                    write_memory();
                }
            }
            return Some(variant);
        }
        add(&count::uses_general, 1);
        let state = self.state.load(Ordering::Relaxed);
        let failed = self.fails.load(Ordering::Relaxed) > 0;
        self.show(match state {
            ASKED => WAITING,
            _ if failed => FAILED,
            _ => NO,
        });
        if state != FRESH || (failed && now_ms() < self.not_before.load(Ordering::Relaxed)) {
            return None;
        }
        groups.note(&mut inner.bound);
        let now = now_ms();
        let known = inner
            .known
            .get_or_insert_with(|| memory::lists(self.from.label()));
        if let Some(i) = known.iter().position(|words| groups.have(words)) {
            inner.next = Some(known.remove(i));
            drop(inner);
            self.ask(true);
            return None;
        }
        let waits = !known.is_empty();
        let since = *inner.since.get_or_insert(now);
        drop(inner);
        if waits && now.wrapping_sub(since) < order::patience_ms(self.amount().0, SCREEN.load(Ordering::Relaxed)) {
            return None;
        }
        if self.misses.fetch_add(1, Ordering::Relaxed) + 1 >= MISSES.load(Ordering::Relaxed)
            && now >= self.not_before.load(Ordering::Relaxed)
        {
            self.ask(false);
        }
        None
    }

    /// Have a variant built, unless one is under way or enough were; `soon`: before those that
    /// are not from an earlier run.
    fn ask(self: &Arc<Self>, soon: bool) {
        let order = Ordering::Relaxed;
        if self
            .state
            .compare_exchange(FRESH, ASKED, order, order)
            .is_ok()
        {
            self.soon.store(soon, order);
            if self.shown.load(order) != YES {
                self.show(WAITING);
            }
            ask(K::job(Arc::downgrade(self)));
        }
    }

    /// Build a variant for the blocks bound so far, if there is something settled to build in.
    fn build(self: &Arc<Self>) {
        let start = Instant::now();
        let from = self.inner.lock().next.take();
        let next = match self.make(from.as_deref(), false) {
            Ok(Some((variant, more))) => {
                add(&count::remembered, from.is_some().into());
                let mut inner = self.inner.lock();
                inner.again = more;
                if log() {
                    let words: Vec<String> = variant
                        .relies
                        .iter()
                        .map(|r| alloc::format!("{} {}", r.words.len(), r.block.name))
                        .collect();
                    let turns = inner.bound.iter().filter(|(_, b)| b.is_none()).count();
                    std::eprintln!(
                        "settled: {:?} number {}{}: words {}; {turns} bindings in turns; {} ms, at {} ms",
                        self.from.label(), inner.built + 1, if from.is_some() { " from an earlier run" } else { "" },
                        words.join(", "), start.elapsed().as_millis(), now_ms()
                    );
                }
                let variant = Arc::new(variant);
                if super::pipeline_threads::built_small() {
                    self.look_again(&variant);
                }
                inner.variants.insert(0, variant);
                inner.built += 1;
                let short = inner.churn.built(now_ms());
                inner.bare = 0;
                self.fails.store(0, Ordering::Relaxed);
                let now = now_ms();
                inner.left.retain(|(when, _)| now.wrapping_sub(*when) < LEFT_MS);
                while inner.variants.len() > KEEP {
                    if let Some(old) = inner.variants.pop() {
                        inner.left.push((now, old));
                    }
                }
                add(&count::variants, 1);
                (short < MOST).then_some(NEXT_MS)
            }
            // Nothing it reads is settled now: look again later.
            Ok(None) => {
                add(&count::bare, 1);
                let mut inner = self.inner.lock();
                let wait = HOLD_MS.load(Ordering::Relaxed).saturating_mul(1 << inner.bare.min(16));
                inner.bare += 1;
                Some(wait.min(BARE_MS))
            }
            Err(e) => {
                add(&count::failed, 1);
                log::warn!("settled uniforms: {:?} keeps its uniforms: {e}", self.from.label());
                // (it waits, out of the others' way)
                self.show(FAILED);
                order::again_after(self.fails.fetch_add(1, Ordering::Relaxed) + 1, &e)
            }
        };
        add(&count::build_ms, start.elapsed().as_millis() as u64);
        self.misses.store(0, Ordering::Relaxed);
        if let Some(ms) = next {
            self.not_before.store(now_ms().saturating_add(ms), Ordering::Relaxed);
        }
        self.state.store(if next.is_some() { FRESH } else { DONE }, Ordering::Relaxed);
    }

    /// `small` was built for size because the compiler went away with it alone: once more, when
    /// nothing has been in the compiler for a while, as it was asked, and in its place if that
    /// builds. Once a pipeline.
    fn look_again(self: &Arc<Self>, small: &Arc<Variant<K::Built>>) {
        static SEEN: StdMutex<Option<std::collections::HashSet<String>>> = StdMutex::new(None);
        let label = alloc::format!("{} settled", self.from.label());
        if !SEEN.lock().unwrap_or_else(|e| e.into_inner()).get_or_insert_default().insert(label.clone()) {
            return;
        }
        let words: Words = small.relies.iter().map(|r| (r.slot, r.words.clone())).collect();
        let (twins, small) = (Arc::downgrade(self), Arc::downgrade(small));
        later(alloc::boxed::Box::new(move || {
            let (Some(twins), Some(small)) = (twins.upgrade(), small.upgrade()) else { return };
            super::pipeline_threads::forgive(&label);
            match twins.make(Some(&words), true) {
                Ok(Some((variant, _))) if !super::pipeline_threads::built_small() => {
                    let mut inner = twins.inner.lock();
                    if let Some(at) = inner.variants.iter().position(|v| Arc::ptr_eq(v, &small)) {
                        let old = inner.variants.remove(at);
                        inner.left.push((now_ms(), old));
                    }
                    inner.variants.insert(0, Arc::new(variant));
                    drop(inner);
                    std::eprintln!("shader {label:?}: built as asked at the second look, in the small one's place");
                }
                _ => std::eprintln!("shader {label:?}: the second look did not give it, it stays as it is"),
            }
        }));
    }

    /// A variant of what is settled now, or of the words `known`, and when one with more values
    /// can be built.
    #[expect(clippy::type_complexity)]
    fn make(&self, known: Option<&Words>, replace: bool) -> Result<Option<(Variant<K::Built>, Option<u32>)>, String> {
        let Some((stage, s)) = self.from.stage() else { return Ok(None) };
        let super::ShaderModuleSource::Naga(shader) = &*s.module.source else { return Ok(None) };
        let bound: HashMap<Slot, Arc<Block>> = {
            let inner = self.inner.lock();
            inner.bound.iter().filter_map(|(slot, block)| Some((*slot, block.clone()?))).collect()
        };
        let now = now_ms();
        let mut more = None;
        let values = match known {
            Some(known) => {
                more = Some(now.saturating_add(AGAIN_MS));
                known
                    .iter()
                    .filter(|(slot, _)| bound.contains_key(slot))
                    .map(by_index)
                    .collect()
            }
            None => bound
                .iter()
                .map(|(slot, block)| {
                    let (values, later) = block.settled(now);
                    more = more.max(later);
                    (*slot, values)
                })
                .collect(),
        };
        let Some(baked) = bake(shader, stage, s.entry_point, s.constants, &values)? else {
            return Ok(None);
        };
        // One that fits now and has about as much built in is there: a few words more are not worth
        // a minute of the compiler. (What else is settled now, this stage may not read.)
        let words: usize = baked.words.iter().map(|(_, words)| words.len()).sum();
        let there = self.inner.lock().variants.iter().any(|v| {
            v.words() * 10 >= words * 9
                && v.relies.iter().all(|r| {
                    bound.get(&r.slot).is_some_and(|b| Arc::ptr_eq(b, &r.block)) && r.holds()
                })
        });
        if there && !replace {
            return Ok(None);
        }
        let module = s.module.with_code(crate::NagaShader {
            module: Cow::Owned(baked.module),
            info: baked.info,
            debug_source: None,
        });
        let pipeline = without(|| self.from.build(&self.device, &module)).map_err(|e| alloc::format!("{e}"))?;
        add(&count::reads, baked.reads);
        let mut relies = Vec::new();
        for (slot, words) in baked.words {
            let block = bound[&slot].clone();
            block.want(&words);
            // (never compared yet)
            relies.push(Reliance { slot, block, words, seen: AtomicU64::new(u64::MAX) });
        }
        Ok(Some((Variant { relies: relies.into(), uses: AtomicU32::new(0), pipeline }, more)))
    }

    /// Its place among those to be built first ([`settle_uniforms_first`]), the first the highest.
    fn rank(&self) -> usize {
        let first = *FIRST.lock().unwrap_or_else(|e| e.into_inner());
        first.iter().position(|part| self.from.label().contains(part)).map_or(0, |i| first.len() - i)
    }
}

/// A binding's words as [`Block::settled`] gives them.
fn by_index((slot, words): &(Slot, Vec<(u32, u32)>)) -> (Slot, Vec<Option<u32>>) {
    let count = words.iter().map(|(at, _)| *at as usize + 1).max().unwrap_or(0);
    let mut values = alloc::vec![None; count];
    for &(at, bits) in words {
        values[at as usize] = Some(bits);
    }
    (*slot, values)
}

impl super::ShaderModule {
    /// The module, compiled the same way, with other code.
    fn with_code(&self, shader: crate::NagaShader) -> Self {
        Self {
            source: Arc::new(super::ShaderModuleSource::Naga(shader)),
            vertex_library: Default::default(),
            ..self.clone()
        }
    }
}

/// A pipeline to build a variant of, if it still exists by then, or the lists to write.
pub(super) enum Job {
    Render(Weak<Twins<OwnedRenderPipelineDescriptor>>),
    Compute(Weak<Twins<OwnedComputePipelineDescriptor>>),
    Write,
}

impl Job {
    fn lives(&self) -> bool {
        match self {
            Self::Render(t) => t.strong_count() > 0,
            Self::Compute(t) => t.strong_count() > 0,
            Self::Write => true,
        }
    }

    /// Where it stands in the queue now. A pipeline that is gone costs nothing: it goes at once.
    fn key(&self) -> order::Key {
        let at_once = order::Key { worth: u64::MAX, ..order::Key::default() };
        match self {
            Self::Render(t) => t.upgrade().map_or(at_once, |t| t.key()),
            Self::Compute(t) => t.upgrade().map_or(at_once, |t| t.key()),
            Self::Write => at_once,
        }
    }

    fn row(&self) -> Option<SettledRow> {
        match self {
            Self::Render(t) => t.upgrade()?.row(),
            Self::Compute(t) => t.upgrade()?.row(),
            Self::Write => None,
        }
    }

    fn broke(&self) {
        match self {
            Self::Render(t) => t.upgrade().map(|t| t.broke()),
            Self::Compute(t) => t.upgrade().map(|t| t.broke()),
            Self::Write => None,
        };
    }

    fn run(&self) {
        match self {
            Self::Render(t) => t.upgrade().map(|t| t.build()),
            Self::Compute(t) => t.upgrade().map(|t| t.build()),
            Self::Write => {
                WRITES.store(false, Ordering::Release);
                if let Err(e) = memory::write() {
                    log::warn!("settled uniforms: {e}");
                }
                None
            }
        };
    }
}

/// Nothing in the compiler for this long before a second look.
const QUIET: core::time::Duration = core::time::Duration::from_secs(60);

type Later = alloc::boxed::Box<dyn FnOnce() + Send>;

/// Run `job` on a thread of its own when the compiler has been quiet ([`Twins::look_again`]).
fn later(job: Later) {
    static WRITER: OnceLock<StdMutex<std::sync::mpsc::Sender<Later>>> = OnceLock::new();
    let tx = WRITER.get_or_init(|| {
        let (tx, rx) = std::sync::mpsc::channel::<Later>();
        let _ = std::thread::Builder::new()
            .name("mtl-settled-again".into())
            .stack_size(16 << 20)
            .spawn(move || {
                while let Ok(job) = rx.recv() {
                    while !super::pipeline_threads::quiet(QUIET) {
                        std::thread::sleep(core::time::Duration::from_secs(5));
                    }
                    let run = core::panic::AssertUnwindSafe(|| objc2::rc::autoreleasepool(|_| job()));
                    let _ = std::panic::catch_unwind(run);
                }
            });
        StdMutex::new(tx)
    });
    let _ = tx.lock().unwrap_or_else(|e| e.into_inner()).send(job);
}

/// A builder writes the lists, or will.
static WRITES: AtomicBool = AtomicBool::new(false);

fn write_memory() {
    if !WRITES.swap(true, Ordering::AcqRel) {
        ask(Job::Write);
    }
}

/// The jobs that wait for a builder, and the signal that one came.
static JOBS: (StdMutex<order::Queue<Job>>, Condvar) = (StdMutex::new(order::Queue::new()), Condvar::new());

fn ask(job: Job) {
    static STARTED: OnceLock<()> = OnceLock::new();
    STARTED.get_or_init(|| {
        for i in 0..THREADS.load(Ordering::Relaxed).max(1) {
            let _ = std::thread::Builder::new()
                .name(alloc::format!("mtl-settled-{i}"))
                .stack_size(16 << 20)
                .spawn(builder);
        }
    });
    add(&count::waiting, 1);
    JOBS.0.lock().unwrap_or_else(|e| e.into_inner()).push(job);
    JOBS.1.notify_one();
}

fn builder() {
    loop {
        let job = {
            let mut jobs = JOBS.0.lock().unwrap_or_else(|e| e.into_inner());
            loop {
                // (weighed now: the screen has changed since it was asked for)
                if let Some(job) = jobs.take(Job::key) {
                    break job;
                }
                jobs = JOBS.1.wait(jobs).unwrap_or_else(|e| e.into_inner());
            }
        };
        let run = core::panic::AssertUnwindSafe(|| objc2::rc::autoreleasepool(|_| job.run()));
        if std::panic::catch_unwind(run).is_err() {
            job.broke();
            add(&count::failed, 1);
        }
        count::waiting.fetch_sub(1, Ordering::Relaxed);
    }
}

/// The uniform buffers bound now, by group.
#[derive(Default)]
pub(super) struct Groups([Option<Arc<[Uniform]>>; 8]);

impl Groups {
    /// Whether the buffers bound now hold these words.
    fn have(&self, words: &Words) -> bool {
        words.iter().all(|((group, binding), list)| {
            let uniforms = self.0.get(*group as usize).and_then(|g| g.as_ref());
            let bound = uniforms.and_then(|g| g.iter().find(|(b, _)| b == binding));
            bound.is_some_and(|(_, block)| block.held.lock().has(list))
        })
    }

    fn holds(&self, (group, binding): Slot, block: &Arc<Block>) -> bool {
        self.0
            .get(group as usize)
            .and_then(|g| g.as_ref())
            .is_some_and(|g| g.iter().any(|(b, held)| *b == binding && Arc::ptr_eq(held, block)))
    }

    /// Bring what a pipeline's bindings held so far up to date.
    fn note(&self, bound: &mut Vec<(Slot, Option<Arc<Block>>)>) {
        for (slot, held) in bound.iter_mut() {
            if held.as_ref().is_some_and(|block| !self.holds(*slot, block)) {
                *held = None;
            }
        }
        for (group, uniforms) in self.0.iter().enumerate() {
            for (binding, block) in uniforms.iter().flat_map(|u| u.iter()) {
                let slot = (group as u32, *binding);
                if !bound.iter().any(|(s, _)| *s == slot) {
                    bound.push((slot, Some(block.clone())));
                }
            }
        }
    }
}

/// The part of an encoder's state that picks variants.
#[derive(Default)]
pub(super) struct Picker {
    groups: Groups,
    /// The pipeline set last, if it can have variants, and as it was made. (wgpu-core keeps the
    /// pipelines of a pass alive until the pass is encoded.)
    render: Option<(Arc<Twins<OwnedRenderPipelineDescriptor>>, NonNull<super::BuiltRenderPipeline>)>,
    compute: Option<(Arc<Twins<OwnedComputePipelineDescriptor>>, NonNull<super::BuiltComputePipeline>)>,
    /// The pixels of the render pass' target, scissor and viewport.
    target: u64,
    scissor: u64,
    viewport: u64,
    /// The pipeline or a uniform buffer changed since the last pick.
    dirty: bool,
    /// The encoder holds a variant.
    varied: bool,
    /// Of this command buffer so far.
    taken: Taken,
}

/// What the encoder has to set before the next draw or dispatch.
pub(super) enum Pick<P> {
    Same,
    Variant(Arc<Variant<P>>),
    /// The pipeline as it was made, again.
    General(NonNull<P>),
}

impl Picker {
    /// A pass begins.
    pub(super) fn reset(&mut self) {
        let taken = core::mem::take(&mut self.taken);
        *self = Self { taken, ..Self::default() };
    }

    /// A render pass into `target` pixels begins (after [`Self::reset`]).
    pub(super) fn target(&mut self, target: u64) {
        (self.target, self.scissor, self.viewport) = (target, u64::MAX, u64::MAX);
    }

    pub(super) fn scissor(&mut self, pixels: u64) {
        self.scissor = pixels;
    }

    pub(super) fn viewport(&mut self, pixels: u64) {
        self.viewport = pixels;
    }

    /// `draws` draws of the render pipeline set now; `full`: one that covers its whole area.
    pub(super) fn drew(&mut self, draws: u32, full: bool) {
        let Some((twins, _)) = &self.render else { return };
        let area = self.target.min(self.scissor).min(self.viewport);
        let frame = FRAME.load(Ordering::Relaxed);
        if full {
            twins.used.add(frame, area);
        } else {
            twins.guessed.add(frame, order::draws_guess(draws, area));
        }
    }

    /// A direct draw.
    pub(super) fn drew_direct(&mut self, vertices: u32, instances: u32, vertex_buffers: bool) {
        self.drew(1, order::full_screen(vertices, instances, vertex_buffers));
    }

    /// A dispatch of the compute pipeline set now, with `threads` threads (`None`: indirect).
    pub(super) fn dispatched(&mut self, threads: Option<u64>) {
        let Some((twins, _)) = &self.compute else { return };
        let frame = FRAME.load(Ordering::Relaxed);
        match threads {
            Some(threads) => {
                twins.direct.store(threads, Ordering::Relaxed);
                twins.used.add(frame, threads);
            }
            None => {
                let direct = twins.direct.load(Ordering::Relaxed);
                match order::indirect_guess(direct, SCREEN.load(Ordering::Relaxed)) {
                    (threads, true) => twins.guessed.add(frame, threads),
                    (threads, false) => twins.used.add(frame, threads),
                }
            }
        }
    }

    pub(super) fn group(&mut self, index: u32, group: &super::BindGroup) {
        let Some(held) = self.groups.0.get_mut(index as usize) else { return };
        if held.is_some() || group.uniforms.is_some() {
            held.clone_from(&group.uniforms);
            self.dirty = true;
        }
    }

    pub(super) fn render(&mut self, pipeline: &super::RenderPipeline) {
        self.render = pipeline.1.clone().map(|t| (t, NonNull::from(&**pipeline)));
        self.dirty = true;
        self.varied = false;
    }

    pub(super) fn compute(&mut self, pipeline: &super::ComputePipeline) {
        self.compute = pipeline.1.clone().map(|t| (t, NonNull::from(&**pipeline)));
        self.dirty = true;
        self.varied = false;
    }

    pub(super) fn pick_render(&mut self) -> Pick<super::BuiltRenderPipeline> {
        match &self.render {
            Some((twins, general)) if self.dirty => {
                let (picked, general) = (twins.pick(&self.groups), *general);
                self.answer(picked, general)
            }
            _ => Pick::Same,
        }
    }

    pub(super) fn pick_compute(&mut self) -> Pick<super::BuiltComputePipeline> {
        match &self.compute {
            Some((twins, general)) if self.dirty => {
                let (picked, general) = (twins.pick(&self.groups), *general);
                self.answer(picked, general)
            }
            _ => Pick::Same,
        }
    }

    fn answer<P>(&mut self, picked: Option<Arc<Variant<P>>>, general: NonNull<P>) -> Pick<P> {
        self.dirty = false;
        let varied = core::mem::replace(&mut self.varied, picked.is_some());
        match picked {
            Some(variant) => {
                // (draws in turns take the same few again and again)
                let taken = &mut self.taken.0;
                if !taken.iter().rev().take(8).any(|t| Arc::ptr_eq(t, &variant.relies)) {
                    taken.push(variant.relies.clone());
                }
                Pick::Variant(variant)
            }
            None if varied => Pick::General(general),
            None => Pick::Same,
        }
    }

    /// The command buffer ends or is discarded: what [`submitted`] asks for.
    pub(super) fn finish(&mut self) -> Taken {
        core::mem::take(self).taken
    }
}

/// A command buffer whose [`Picker::finish`] was `taken` is submitted.
pub(super) fn submitted(taken: &Taken) {
    // (each is looked at, so that all late words are found at once)
    let late = taken.0.iter().flat_map(|r| r.iter()).filter(|r| !r.held_until_now()).count();
    if late > 0 {
        add(&count::late, 1);
    }
}

/// A module with values built in.
struct Baked {
    module: naga::Module,
    info: naga::valid::ModuleInfo,
    /// The words of each binding whose values are in it.
    words: Vec<(Slot, Vec<(u32, u32)>)>,
    reads: u64,
}

/// What an expression stands for: a part of a uniform buffer, as a pointer or its loaded value.
#[derive(Clone, Copy)]
struct Place {
    slot: Slot,
    /// Bytes from the buffer's start.
    at: u32,
    ty: Shape,
    loaded: bool,
}

#[derive(Clone, Copy)]
enum Shape {
    Type(Handle<naga::Type>),
    Scalar(Scalar),
    Vector(VectorSize, Scalar),
}

impl Shape {
    /// As a scalar or a vector.
    fn small(self, module: &naga::Module) -> Option<(Option<VectorSize>, Scalar)> {
        match self {
            Self::Scalar(s) => Some((None, s)),
            Self::Vector(n, s) => Some((Some(n), s)),
            Self::Type(t) => match module.types[t].inner {
                TypeInner::Scalar(s) => Some((None, s)),
                TypeInner::Vector { size, scalar } => Some((Some(size), scalar)),
                _ => None,
            },
        }
    }

    /// The part `index` of it, with its byte offset.
    fn part(self, module: &naga::Module, index: u32) -> Option<(u32, Self)> {
        if let Some((size, scalar)) = self.small(module) {
            return size.map(|_| (index * u32::from(scalar.width), Self::Scalar(scalar)));
        }
        let Self::Type(t) = self else { return None };
        match module.types[t].inner {
            TypeInner::Struct { ref members, .. } => {
                members.get(index as usize).map(|m| (m.offset, Self::Type(m.ty)))
            }
            TypeInner::Array { base, stride, .. } => Some((index * stride, Self::Type(base))),
            TypeInner::Matrix { rows, scalar, .. } => {
                let row = if rows == VectorSize::Bi { 2 } else { 4 };
                Some((index * row * u32::from(scalar.width), Self::Vector(rows, scalar)))
            }
            _ => None,
        }
    }
}

fn literal(bits: u32, scalar: Scalar) -> Option<Literal> {
    match (scalar.kind, scalar.width) {
        // (a subnormal, an infinity or a NaN may not come through the compiler as it is)
        (ScalarKind::Float, 4) => {
            let f = f32::from_bits(bits);
            (f == 0.0 || f.is_normal()).then_some(Literal::F32(f))
        }
        (ScalarKind::Uint, 4) => Some(Literal::U32(bits)),
        (ScalarKind::Sint, 4) => Some(Literal::I32(bits as i32)),
        _ => None,
    }
}

/// The words of `values` that expressions stand for, and what they were asked for.
struct Reader<'a> {
    values: &'a HashMap<Slot, Vec<Option<u32>>>,
    used: HashMap<(Slot, u32), u32>,
    reads: u64,
}

impl Reader<'_> {
    /// The components `picks` of the scalar or vector at `place`, if all are known.
    fn read(&mut self, place: &Place, picks: &[u32], scalar: Scalar) -> Option<Vec<Literal>> {
        let known = self.values.get(&place.slot)?;
        let mut words = Vec::with_capacity(picks.len());
        let mut out = Vec::with_capacity(picks.len());
        for pick in picks {
            let at = place.at / 4 + pick;
            let bits = (*known.get(at as usize)?)?;
            out.push(literal(bits, scalar)?);
            words.push(((place.slot, at), bits));
        }
        self.used.extend(words);
        self.reads += 1;
        Some(out)
    }
}

/// An expression to replace, with its value; `true` for a vector.
type Swap = (Handle<Expression>, Vec<Literal>, bool);

fn swaps(module: &naga::Module, function: &naga::Function, reader: &mut Reader<'_>) -> Vec<Swap> {
    let mut out = Vec::new();
    let mut places: Vec<Option<Place>> = alloc::vec![None; function.expressions.len()];
    for (h, expression) in function.expressions.iter() {
        let place = match *expression {
            Expression::GlobalVariable(g) => {
                let g = &module.global_variables[g];
                g.binding
                    .filter(|_| g.space == naga::AddressSpace::Uniform)
                    .map(|b| (b.group, b.binding))
                    .filter(|slot| reader.values.contains_key(slot))
                    .map(|slot| Place { slot, at: 0, ty: Shape::Type(g.ty), loaded: false })
            }
            Expression::AccessIndex { base, index } => places[base.index()].and_then(|p| {
                let (by, ty) = p.ty.part(module, index)?;
                Some(Place { at: p.at + by, ty, ..p })
            }),
            Expression::Load { pointer } => {
                places[pointer.index()].map(|p| Place { loaded: true, ..p })
            }
            Expression::Swizzle { size, vector, ref pattern } => {
                let from = places[vector.index()].filter(|p| p.loaded);
                if let Some((p, (Some(_), scalar))) = from.and_then(|p| Some((p, p.ty.small(module)?))) {
                    let picks: Vec<u32> = pattern[..size as usize].iter().map(|&c| c as u32).collect();
                    out.extend(reader.read(&p, &picks, scalar).map(|v| (h, v, true)));
                }
                None
            }
            _ => None,
        };
        places[h.index()] = place;
        let Some(p) = place.filter(|p| p.loaded) else { continue };
        let Some((size, scalar)) = p.ty.small(module) else { continue };
        let picks: Vec<u32> = (0..size.map_or(1, |s| s as u32)).collect();
        out.extend(reader.read(&p, &picks, scalar).map(|v| (h, v, size.is_some())));
    }
    out
}

/// `shader` for one entry point, with every read of a word that `values` knows replaced by its
/// value. `None` when it reads no such word.
fn bake(
    shader: &crate::NagaShader,
    stage: naga::ShaderStage,
    entry: &str,
    constants: &naga::back::PipelineConstants,
    values: &HashMap<Slot, Vec<Option<u32>>>,
) -> Result<Option<Baked>, String> {
    let (module, _) = naga::back::pipeline_constants::process_overrides(
        &shader.module,
        &shader.info,
        Some((stage, entry)),
        constants,
    )
    .map_err(|e| alloc::format!("{e:?}"))?;
    let mut reader = Reader { values, used: HashMap::new(), reads: 0 };
    let of_functions: Vec<Vec<Swap>> =
        module.functions.iter().map(|(_, f)| swaps(&module, f, &mut reader)).collect();
    let of_entries: Vec<Vec<Swap>> =
        module.entry_points.iter().map(|e| swaps(&module, &e.function, &mut reader)).collect();
    if reader.reads == 0 {
        return Ok(None);
    }
    let mut module = module.into_owned();
    let mut functions = core::mem::take(&mut module.functions);
    let mut entries = core::mem::take(&mut module.entry_points);
    let functions_and_entries =
        functions.iter_mut().map(|(_, f)| f).chain(entries.iter_mut().map(|e| &mut e.function));
    for (function, swaps) in functions_and_entries.zip(of_functions.into_iter().chain(of_entries)) {
        if swaps.is_empty() {
            continue;
        }
        for (h, value, vector) in swaps {
            let new = if vector { vector_of(&mut module, &value) } else { Expression::Literal(value[0]) };
            *function.expressions.get_mut(h) = new;
        }
        let body = core::mem::take(&mut function.body);
        function.body = emit_the_rest(body, &function.expressions);
    }
    module.functions = functions;
    module.entry_points = entries;
    let info = naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::all(),
    )
    .validate_resolved_overrides(&module)
    .map_err(|e| alloc::format!("{e:?}"))?;
    let mut used: Vec<_> = reader.used.into_iter().collect();
    used.sort_unstable();
    let mut words: Vec<(Slot, Vec<(u32, u32)>)> = Vec::new();
    for ((slot, at), bits) in used {
        match words.last_mut().filter(|(s, _)| *s == slot) {
            Some((_, list)) => list.push((at, bits)),
            None => words.push((slot, alloc::vec![(at, bits)])),
        }
    }
    Ok(Some(Baked { module, info, words, reads: reader.reads }))
}

/// A constant vector.
fn vector_of(module: &mut naga::Module, value: &[Literal]) -> Expression {
    let span = naga::Span::UNDEFINED;
    let size = match value.len() {
        2 => VectorSize::Bi,
        3 => VectorSize::Tri,
        _ => VectorSize::Quad,
    };
    let inner = TypeInner::Vector { size, scalar: value[0].scalar() };
    let ty = module.types.insert(naga::Type { name: None, inner }, span);
    let components =
        value.iter().map(|&l| module.global_expressions.append(Expression::Literal(l), span)).collect();
    let init = module.global_expressions.append(Expression::Compose { ty, components }, span);
    Expression::Constant(module.constants.append(naga::Constant { name: None, ty, init }, span))
}

/// `block` with the expressions that are constants now taken out of its `Emit` ranges, where
/// naga does not allow them.
fn emit_the_rest(block: naga::Block, expressions: &naga::Arena<Expression>) -> naga::Block {
    let rest = |b: naga::Block| emit_the_rest(b, expressions);
    let mut out = naga::Block::with_capacity(block.len());
    for (statement, span) in block.span_into_iter() {
        let statement = match statement {
            Statement::Emit(range) => {
                let mut run: Option<(Handle<Expression>, Handle<Expression>)> = None;
                for h in range {
                    if !expressions[h].needs_pre_emit() {
                        run = Some((run.map_or(h, |r| r.0), h));
                    } else if let Some((first, last)) = run.take() {
                        out.push(Statement::Emit(naga::Range::new_from_bounds(first, last)), span);
                    }
                }
                let Some((first, last)) = run else { continue };
                Statement::Emit(naga::Range::new_from_bounds(first, last))
            }
            Statement::Block(b) => Statement::Block(rest(b)),
            Statement::If { condition, accept, reject } => {
                Statement::If { condition, accept: rest(accept), reject: rest(reject) }
            }
            Statement::Switch { selector, mut cases } => {
                for case in &mut cases {
                    case.body = rest(core::mem::take(&mut case.body));
                }
                Statement::Switch { selector, cases }
            }
            Statement::Loop { body, continuing, break_if } => {
                Statement::Loop { body: rest(body), continuing: rest(continuing), break_if }
            }
            other => other,
        };
        out.push(statement, span);
    }
    out
}
