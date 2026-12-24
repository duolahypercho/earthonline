//! Earth Online change (see vendor/wgpu-hal/EARTH-ONLINE.md): pipelines built
//! again from the same input reuse the Metal objects built the first time.
//!
//! The shared engine builds a part's pipelines again for every shader edit it
//! measures, though an edit to one file changes few of them. Off unless
//! [`set_pipeline_reuse`] gives a capacity above zero: then a Metal library is
//! kept per MSL text and math mode, and a pipeline state per everything its
//! descriptor holds (each stage's library, entry function and buffer
//! mutability, the vertex layout, targets, depth, blend, multisample and the
//! label). The key is the content itself, compared in full, so a different
//! input never gets a kept object. naga's MSL is still written for each
//! pipeline (the key is made of it); Apple's compiler is skipped.
//!
//! Each store keeps at most the capacity's entries and 256 MiB of keys, the
//! least recently used leaving first. A build that is the same as one in
//! flight waits for it.

use alloc::{string::String, sync::Arc};
use core::cell::{Cell, RefCell};
use std::{
    collections::HashMap,
    sync::{
        atomic::{AtomicU64, AtomicUsize, Ordering},
        Mutex, OnceLock,
    },
    time::Instant,
};

use objc2::{rc::Retained, runtime::ProtocolObject};
use objc2_metal::{MTLComputePipelineState, MTLLibrary, MTLRenderPipelineState};

/// Entries each store keeps (0: no reuse, as upstream).
static CAPACITY: AtomicUsize = AtomicUsize::new(0);

/// Keep up to `entries` libraries and as many pipeline states per device for
/// reuse (0: off, every pipeline is compiled as upstream compiles it).
pub fn set_pipeline_reuse(entries: usize) {
    CAPACITY.store(entries, Ordering::Relaxed);
}

/// The capacity [`set_pipeline_reuse`] set.
pub fn pipeline_reuse() -> usize {
    CAPACITY.load(Ordering::Relaxed)
}

/// Bytes of keys (mostly MSL text) each store keeps at most.
const MAX_BYTES: usize = 256 << 20;

/// Entries kept on every device, and their keys' bytes.
static KEPT: AtomicUsize = AtomicUsize::new(0);
static KEPT_BYTES: AtomicUsize = AtomicUsize::new(0);

/// Entries kept now (libraries and pipeline states, every device) and their keys' bytes.
pub fn pipeline_reuse_kept() -> (usize, usize) {
    (KEPT.load(Ordering::Relaxed), KEPT_BYTES.load(Ordering::Relaxed))
}

/// One store: a value per key, built once; at most [`pipeline_reuse`] entries.
struct Store<K, V> {
    map: Mutex<HashMap<K, (Arc<OnceLock<Option<V>>>, u64)>>,
    clock: AtomicU64,
    /// The keys' bytes.
    bytes: AtomicUsize,
}

impl<K, V> Default for Store<K, V> {
    fn default() -> Self {
        Self {
            map: Mutex::new(HashMap::new()),
            clock: AtomicU64::new(0),
            bytes: AtomicUsize::new(0),
        }
    }
}

impl<K, V> Store<K, V> {
    /// An entry of `bytes` left.
    fn forget(&self, bytes: usize) {
        KEPT.fetch_sub(1, Ordering::Relaxed);
        KEPT_BYTES.fetch_sub(bytes, Ordering::Relaxed);
        self.bytes.fetch_sub(bytes, Ordering::Relaxed);
    }
}

impl<K: Eq + core::hash::Hash + Clone, V: Clone> Store<K, V> {
    /// The next `get` of `key` builds it anew.
    fn drop_kept(&self, key: &K, weigh: impl Fn(&K) -> usize) {
        let gone = self.map.lock().unwrap_or_else(|e| e.into_inner()).remove(key);
        if gone.is_some() {
            self.forget(weigh(key));
        }
    }

    /// The kept value for `key`, or `build`'s (kept when it succeeds). True when kept.
    fn get<E>(&self, key: K, weigh: impl Fn(&K) -> usize, build: impl FnOnce() -> Result<V, E>) -> Result<(V, bool), E> {
        let cap = pipeline_reuse();
        let now = self.clock.fetch_add(1, Ordering::Relaxed);
        let slot = {
            let mut map = self.map.lock().unwrap_or_else(|e| e.into_inner());
            if let Some((slot, used)) = map.get_mut(&key) {
                *used = now;
                slot.clone()
            } else {
                let size = weigh(&key);
                while !map.is_empty() && (map.len() >= cap.max(1) || self.bytes.load(Ordering::Relaxed) + size > MAX_BYTES) {
                    let oldest = map.iter().min_by_key(|(_, (_, used))| *used).map(|(k, _)| k.clone());
                    match oldest {
                        Some(k) => {
                            map.remove(&k);
                            self.forget(weigh(&k));
                        }
                        None => break,
                    }
                }
                let slot = Arc::new(OnceLock::new());
                map.insert(key.clone(), (slot.clone(), now));
                KEPT.fetch_add(1, Ordering::Relaxed);
                KEPT_BYTES.fetch_add(size, Ordering::Relaxed);
                self.bytes.fetch_add(size, Ordering::Relaxed);
                slot
            }
        };
        let mut error = None;
        let mut build = Some(build);
        let value = slot.get_or_init(|| match (build.take().expect("built once"))() {
            Ok(v) => Some(v),
            Err(e) => {
                error = Some(e);
                None
            }
        });
        match (value, error) {
            (Some(v), _) => Ok((v.clone(), build.is_some())),
            (None, Some(e)) => {
                // a failed build is not kept: the next one tries again.
                let mut map = self.map.lock().unwrap_or_else(|e| e.into_inner());
                if map.get(&key).is_some_and(|(s, _)| Arc::ptr_eq(s, &slot)) {
                    map.remove(&key);
                    self.forget(weigh(&key));
                }
                Err(e)
            }
            // (the same build, in flight elsewhere, failed: this one tries for itself)
            (None, None) => (build.take().expect("not built"))().map(|v| (v, false)),
        }
    }
}

type Library = Retained<ProtocolObject<dyn MTLLibrary>>;

/// A device's kept libraries and pipeline states.
#[derive(Default)]
pub(super) struct Kept {
    /// (math mode relaxed, for size, MSL text) -> (the library's number, the library)
    libraries: Store<(bool, bool, Arc<str>), (u64, Library)>,
    renders: Store<String, Retained<ProtocolObject<dyn MTLRenderPipelineState>>>,
    computes: Store<String, Retained<ProtocolObject<dyn MTLComputePipelineState>>>,
    next_library: AtomicU64,
}

impl<K, V> Drop for Store<K, V> {
    fn drop(&mut self) {
        // (the counts are of every device's stores: this one's leave them)
        let map = self.map.get_mut().unwrap_or_else(|e| e.into_inner());
        KEPT.fetch_sub(map.len(), Ordering::Relaxed);
        KEPT_BYTES.fetch_sub(self.bytes.load(Ordering::Relaxed), Ordering::Relaxed);
    }
}

impl core::fmt::Debug for Kept {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str("Kept")
    }
}

std::thread_local! {
    /// The pipeline being built on this thread: its key so far (None: not
    /// reusable, a stage from a Metal library given whole).
    static KEY: RefCell<Option<String>> = const { RefCell::new(None) };
    /// Whether the last pipeline built on this thread was a kept one.
    static REUSED: Cell<bool> = const { Cell::new(false) };
    /// Milliseconds this build spent in naga's MSL, Metal's libraries and its state.
    static PHASES: Cell<[f64; 3]> = const { Cell::new([0.0; 3]) };
}

/// A pipeline build starts on this thread.
pub(super) fn begin() {
    KEY.with(|k| *k.borrow_mut() = Some(String::new()));
    REUSED.set(false);
    PHASES.set([0.0; 3]);
}

/// The build on this thread ended: whether its state was a kept one, and its phases.
pub(super) fn end() -> (bool, [f64; 3]) {
    KEY.with(|k| *k.borrow_mut() = None);
    (REUSED.get(), PHASES.get())
}

/// Whether the last pipeline built on this thread was a kept one.
pub(super) fn last_reused() -> bool {
    REUSED.get()
}

/// Add `since`'s time to phase `i` (0 MSL, 1 library, 2 state).
pub(super) fn phase(i: usize, since: Instant) {
    let mut p = PHASES.get();
    p[i] += since.elapsed().as_secs_f64() * 1e3;
    PHASES.set(p);
}

/// The build on this thread has a part the key cannot name: it is not reused.
pub(super) fn opaque() {
    KEY.with(|k| *k.borrow_mut() = None);
}

fn note(s: &str) {
    KEY.with(|k| {
        if let Some(k) = k.borrow_mut().as_mut() {
            k.push_str(s);
        }
    });
}

impl Kept {
    /// The library for `source` (kept, with reuse on), and notes it in this build's key.
    pub(super) fn library<E>(
        &self,
        stage: naga::ShaderStage,
        relaxed_math: bool,
        for_size: bool,
        source: &str,
        compile: impl FnOnce() -> Result<Library, E>,
    ) -> Result<Library, E> {
        let start = Instant::now();
        let got = if pipeline_reuse() == 0 {
            compile().map(|l| (u64::MAX, l))
        } else {
            let key = (relaxed_math, for_size, Arc::from(source));
            if super::pipeline_threads::fresh() {
                self.libraries.drop_kept(&key, |k| k.2.len());
            }
            self.libraries
                .get(key, |k| k.2.len(), || {
                    compile().map(|l| (self.next_library.fetch_add(1, Ordering::Relaxed), l))
                })
                .map(|(v, _)| v)
        };
        phase(1, start);
        let (id, library) = got?;
        note(&alloc::format!("{stage:?}:{id}:"));
        Ok(library)
    }

    /// The render pipeline state for this build's key and `state` (the
    /// descriptor's other fields), kept or made with `make`.
    pub(super) fn render<E>(
        &self,
        state: impl FnOnce() -> String,
        make: impl FnOnce() -> Result<Retained<ProtocolObject<dyn MTLRenderPipelineState>>, E>,
    ) -> Result<Retained<ProtocolObject<dyn MTLRenderPipelineState>>, E> {
        let start = Instant::now();
        let got = match self.key(state) {
            Some(key) => self.renders.get(key, String::len, make).map(|(v, kept)| {
                REUSED.set(kept);
                v
            }),
            None => make(),
        };
        phase(2, start);
        got
    }

    /// [`Self::render`] for a compute pipeline.
    pub(super) fn compute<E>(
        &self,
        state: impl FnOnce() -> String,
        make: impl FnOnce() -> Result<Retained<ProtocolObject<dyn MTLComputePipelineState>>, E>,
    ) -> Result<Retained<ProtocolObject<dyn MTLComputePipelineState>>, E> {
        let start = Instant::now();
        let got = match self.key(state) {
            Some(key) => self.computes.get(key, String::len, make).map(|(v, kept)| {
                REUSED.set(kept);
                v
            }),
            None => make(),
        };
        phase(2, start);
        got
    }

    fn key(&self, state: impl FnOnce() -> String) -> Option<String> {
        if pipeline_reuse() == 0 {
            return None;
        }
        let mut key = KEY.with(|k| k.borrow().clone())?;
        key.push('|');
        key.push_str(&state());
        Some(key)
    }
}

/// Notes the entry function and buffer mutability of the stage just loaded.
pub(super) fn note_stage(function: &str, immutable_buffers: usize) {
    note(&alloc::format!("{function}:{immutable_buffers:x};"));
}
