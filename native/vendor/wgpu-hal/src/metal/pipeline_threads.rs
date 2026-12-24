//! Earth Online change (see vendor/wgpu-hal/EARTH-ONLINE.md): render and
//! compute pipelines built on worker threads.
//!
//! Upstream builds a pipeline on the thread that creates it: naga's MSL, then
//! `newLibraryWithSource` and `newRenderPipelineStateWithDescriptor`, both of
//! which wait on Apple's out-of-process shader compiler. A renderer that makes
//! its pipelines one after another waits for each compile in turn, though the
//! compiler takes many requests at once.
//!
//! Inside [`defer_pipelines`] (opt in, on one thread, with
//! [`set_pipeline_threads`] above zero), creating a pipeline returns at once
//! with a handle, and a worker thread builds it with the very code and
//! descriptor upstream would have used on the calling thread. The scope
//! returns when every pipeline created in it is built (the calling thread
//! builds those no worker has started), so what it returns is as upstream's
//! would be; only the builds overlap. Outside the scope, or with no threads,
//! every pipeline is built as upstream builds it.
//!
//! A build that fails inside the scope is not reported as a wgpu error when
//! the pipeline is created: the scope panics with Metal's message when it
//! ends. Code that needs the error from creation (an error scope around a
//! pipeline) creates it outside the scope.

use alloc::{boxed::Box, string::String, sync::Arc, vec::Vec};
use core::{
    cell::{Cell, RefCell},
    fmt,
};
use std::{
    sync::{
        atomic::{AtomicUsize, Ordering},
        mpsc, Mutex, OnceLock,
    },
    time::Instant,
};

// Earth Online change: pipelines from one module often differ only in
// their fragment stage. A module fixes the device, MSL version and math
// mode. The exact generated vertex source includes any differences from
// vertex layouts, entry points, binding maps or pipeline constants.
// Keep one entry per live module and release it with the module.
pub(super) type VertexLibrary<T> = OnceLock<(String, OnceLock<Option<T>>)>;

pub(super) fn vertex_library<T: Clone, E>(
    cache: &VertexLibrary<T>,
    source: &str,
    compile: impl Fn() -> Result<T, E>,
) -> Result<T, E> {
    if QUEUED.with(|q| q.get()).is_none() || fresh() {
        return compile();
    }
    // Pick a key before compiling. A different variant can immediately
    // compile in parallel. Only identical requests wait for each other.
    let (key, slot) = cache.get_or_init(|| (source.into(), OnceLock::new()));
    if key != source {
        return compile();
    }
    let mut error = None;
    let value = slot.get_or_init(|| match compile() {
        Ok(library) => Some(library),
        Err(e) => {
            error = Some(e);
            None
        }
    });
    match (value, error) {
        (Some(library), _) => Ok(library.clone()),
        (_, Some(e)) => Err(e),
        // Preserve the first caller's error and let subsequent callers retry.
        (None, None) => compile(),
    }
}

/// Worker threads for deferred builds (0: none, every pipeline is built
/// where it is created, as upstream).
static THREADS: AtomicUsize = AtomicUsize::new(0);

std::thread_local! {
    /// How many [`defer_pipelines`] scopes this thread is inside.
    static DEFER_DEPTH: Cell<u32> = const { Cell::new(0) };
    /// The builds this thread's outermost scope started, waited for at its end.
    static STARTED: RefCell<Vec<Arc<dyn Build>>> = const { RefCell::new(Vec::new()) };
    /// While a deferred build runs on this thread: when it was queued.
    static QUEUED: Cell<Option<Instant>> = const { Cell::new(None) };
}

/// Set how many worker threads build deferred pipelines (0: none). Read when
/// a pipeline is created; the pool starts with the first deferred build and
/// keeps the count it started with.
pub fn set_pipeline_threads(threads: usize) {
    THREADS.store(threads, Ordering::Relaxed);
}

/// The worker count [`set_pipeline_threads`] set.
pub fn pipeline_threads() -> usize {
    THREADS.load(Ordering::Relaxed)
}

/// Run `f` with the pipelines this thread creates inside it built on the
/// worker threads (when [`pipeline_threads`] is above zero), and return when
/// they are all built.
///
/// # Panics
///
/// When a pipeline created in the scope failed to build, with each failure's
/// label and Metal's message.
pub fn defer_pipelines<R>(f: impl FnOnce() -> R) -> R {
    let (result, started) = scoped(f);
    let failed = started.failed();
    if !failed.is_empty() {
        panic!(
            "{} Metal pipeline(s) failed to build on worker threads: {} \
             (built where they are created instead, outside `defer_pipelines`, \
             wgpu reports these as errors)",
            failed.len(),
            failed.join("; ")
        );
    }
    result
}

/// [`defer_pipelines`] without the wait at its end: the builds go on while the
/// caller does, and the second value says how many are left. A pipeline used
/// before it is built is waited for at that use.
pub fn defer_pipelines_detached<R>(f: impl FnOnce() -> R) -> (R, PendingPipelines) {
    scoped(f)
}

/// Pipelines still being built ([`defer_pipelines_detached`]).
#[derive(Default)]
pub struct PendingPipelines(Vec<Arc<dyn Build>>);

impl fmt::Debug for PendingPipelines {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "PendingPipelines({} of {} left)", self.left(), self.total())
    }
}

impl PendingPipelines {
    /// Finish only the builds submitted by `f` under an existing defer scope.
    /// Its caller handles these errors before publishing the pipeline handles.
    /// The outer scope still owns every other build. Outside a defer scope,
    /// creation stays synchronous and errors go through wgpu as usual.
    pub fn checked<R>(f: impl FnOnce() -> R) -> (R, Vec<String>) {
        if DEFER_DEPTH.with(|d| d.get()) == 0 {
            return (f(), Vec::new());
        }
        let first = STARTED.with(|s| s.borrow().len());
        let value = f();
        let batch = STARTED.with(|s| s.borrow_mut().split_off(first));
        (value, Self(batch).failed())
    }

    pub fn total(&self) -> usize {
        self.0.len()
    }

    /// How many are not built yet.
    pub fn left(&self) -> usize {
        self.0.iter().filter(|b| !b.done()).count()
    }

    /// Wait for every build; each failure's label and Metal's message.
    pub fn failed(&self) -> Vec<String> {
        self.0.iter().filter_map(|b| b.wait()).collect()
    }

    /// How many of those built so far were kept ones (`set_pipeline_reuse`), not compiled.
    pub fn reused(&self) -> usize {
        self.0.iter().filter(|b| b.reused()).count()
    }
}

/// Run `f` in a scope; the builds its outermost scope started (none for an inner one).
fn scoped<R>(f: impl FnOnce() -> R) -> (R, PendingPipelines) {
    struct Exit;
    impl Drop for Exit {
        fn drop(&mut self) {
            let depth = DEFER_DEPTH.with(|d| {
                d.set(d.get() - 1);
                d.get()
            });
            if depth == 0 && std::thread::panicking() {
                // (unwinding: the builds go on; their first use waits for them)
                STARTED.with(|s| s.borrow_mut().clear());
            }
        }
    }
    DEFER_DEPTH.with(|d| d.set(d.get() + 1));
    let exit = Exit;
    let result = f();
    drop(exit);
    let mut started = PendingPipelines::default();
    if DEFER_DEPTH.with(|d| d.get()) == 0 {
        started.0 = STARTED.with(|s| core::mem::take(&mut *s.borrow_mut()));
    }
    (result, started)
}

/// Whether a pipeline created now is queued: inside a scope, with threads,
/// and not by a queued build running on this thread (that one builds here).
pub(super) fn deferring() -> bool {
    pipeline_threads() > 0
        && DEFER_DEPTH.with(|d| d.get()) > 0
        && QUEUED.with(|q| q.get()).is_none()
}

/// One pipeline built, for [`set_pipeline_observer`].
#[derive(Clone, Copy, Debug)]
pub struct PipelineBuilt<'a> {
    pub label: &'a str,
    /// `"render"` or `"compute"`.
    pub kind: &'static str,
    /// Milliseconds the build took (naga's MSL, the libraries and the state).
    pub build_ms: f64,
    /// Milliseconds from creation to the build's start (0 when built where created).
    pub queued_ms: f64,
    /// Built as a deferred build (on a worker, or by its scope's end).
    pub deferred: bool,
    pub ok: bool,
    /// A kept pipeline state was taken (`set_pipeline_reuse`): nothing was compiled.
    pub reused: bool,
    /// Milliseconds of the build in naga's MSL, Metal's libraries and the pipeline state.
    pub msl_ms: f64,
    pub library_ms: f64,
    pub state_ms: f64,
}

static OBSERVER: OnceLock<fn(&PipelineBuilt<'_>)> = OnceLock::new();

/// Call `f` after every pipeline build, on the thread that built it (the
/// first observer set stays).
pub fn set_pipeline_observer(f: fn(&PipelineBuilt<'_>)) {
    let _ = OBSERVER.set(f);
}

pub(super) fn observe(built: &PipelineBuilt<'_>) {
    if let Some(f) = OBSERVER.get() {
        f(built);
    }
}

type Job<T> = Box<dyn FnOnce() -> Result<T, crate::PipelineError> + Send>;

/// A pipeline being built: its result once built, or the job that builds it.
pub(super) struct Deferred<T> {
    label: String,
    cell: OnceLock<Result<T, crate::PipelineError>>,
    job: Mutex<Option<Job<T>>>,
    /// A kept pipeline state was taken (`set_pipeline_reuse`).
    reused: core::sync::atomic::AtomicBool,
}

impl<T> Deferred<T> {
    fn result(&self) -> &Result<T, crate::PipelineError> {
        // Whoever comes first (a worker or the first use) runs the job; anyone
        // else waits for it in `get_or_init`.
        self.cell.get_or_init(|| {
            let job = self.job.lock().unwrap_or_else(|e| e.into_inner()).take();
            match job {
                Some(job) => std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    let built = job();
                    self.reused.store(super::pipeline_reuse::last_reused(), Ordering::Relaxed);
                    built
                }))
                    .unwrap_or_else(|_| {
                        Err(crate::PipelineError::Linkage(
                            wgt::ShaderStages::all(),
                            "the build panicked".into(),
                        ))
                    }),
                None => Err(crate::PipelineError::Linkage(
                    wgt::ShaderStages::all(),
                    "the build was lost".into(),
                )),
            }
        })
    }
}

trait Build: Send + Sync {
    /// Build it (or wait for the build); `Some` with the label and error if it failed.
    fn wait(&self) -> Option<String>;
    /// Whether its build ended.
    fn done(&self) -> bool;
    /// Whether it ended with a kept pipeline state.
    fn reused(&self) -> bool;
}

impl<T: Send + Sync> Build for Deferred<T> {
    fn wait(&self) -> Option<String> {
        self.result()
            .as_ref()
            .err()
            .map(|e| alloc::format!("{:?}: {e}", self.label))
    }

    fn done(&self) -> bool {
        self.cell.get().is_some()
    }

    fn reused(&self) -> bool {
        self.done() && self.reused.load(Ordering::Relaxed)
    }
}

/// A pipeline built where it was created, or on a worker.
pub(super) enum Handle<T> {
    Built(T),
    Deferred(Arc<Deferred<T>>),
}

impl<T> Handle<T> {
    /// The built pipeline, waiting for its build if it is still running.
    pub(super) fn get(&self) -> &T {
        match self {
            Self::Built(t) => t,
            Self::Deferred(d) => match d.result() {
                Ok(t) => t,
                Err(e) => panic!(
                    "Metal pipeline {:?} failed to build on a worker thread: {e} \
                     (built where it is created instead, outside `defer_pipelines`, \
                     wgpu reports this as an error)",
                    d.label
                ),
            },
        }
    }
}

impl<T: fmt::Debug> fmt::Debug for Handle<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Built(t) => t.fmt(f),
            Self::Deferred(d) => match d.cell.get() {
                Some(r) => r.fmt(f),
                None => write!(f, "Deferred({:?}, building)", d.label),
            },
        }
    }
}

/// Queue `job` (the pipeline's build) for a worker and return its handle.
pub(super) fn spawn<T: Send + Sync + 'static>(
    label: Option<&str>,
    job: impl FnOnce() -> Result<T, crate::PipelineError> + Send + 'static,
) -> Handle<T> {
    let queued = Instant::now();
    let job: Job<T> = Box::new(move || {
        QUEUED.with(|q| q.set(Some(queued)));
        let result = job();
        QUEUED.with(|q| q.set(None));
        result
    });
    let deferred = Arc::new(Deferred {
        label: label.unwrap_or_default().into(),
        cell: OnceLock::new(),
        job: Mutex::new(Some(job)),
        reused: Default::default(),
    });
    STARTED.with(|s| s.borrow_mut().push(deferred.clone()));
    // (no pool: the scope's end builds it)
    let _ = pool().lock().unwrap_or_else(|e| e.into_inner()).send(deferred.clone());
    Handle::Deferred(deferred)
}

fn pool() -> &'static Mutex<mpsc::Sender<Arc<dyn Build>>> {
    static POOL: OnceLock<Mutex<mpsc::Sender<Arc<dyn Build>>>> = OnceLock::new();
    POOL.get_or_init(|| {
        let (tx, rx) = mpsc::channel::<Arc<dyn Build>>();
        let rx = Arc::new(Mutex::new(rx));
        for i in 0..pipeline_threads().max(1) {
            let rx = rx.clone();
            let _ = std::thread::Builder::new()
                .name(alloc::format!("mtl-pipeline-{i}"))
                .spawn(move || loop {
                    let next = rx.lock().unwrap_or_else(|e| e.into_inner()).recv();
                    match next {
                        Ok(job) => drop(job.wait()),
                        Err(_) => break,
                    }
                });
        }
        Mutex::new(tx)
    })
}

#[path = "pipeline_retry.rs"]
mod pipeline_retry;
pub use pipeline_retry::built_for_size;

/// See `pipeline_retry`.
pub(super) fn for_size() -> bool {
    pipeline_retry::for_size()
}

/// See `pipeline_retry`.
pub(super) fn fresh() -> bool {
    pipeline_retry::fresh()
}

/// See `pipeline_retry::noinline`.
pub(super) fn noinline(label: Option<&str>, source: String) -> String {
    pipeline_retry::noinline(label, source)
}

/// See `pipeline_retry::as_compiled`.
pub(super) fn as_compiled(source: &str) -> std::borrow::Cow<'_, str> {
    pipeline_retry::as_compiled(source)
}

/// See `pipeline_retry`: the three calls of `settled.rs`'s one more try.
pub(super) fn built_small() -> bool {
    pipeline_retry::built_small()
}

pub(super) fn quiet(long: core::time::Duration) -> bool {
    pipeline_retry::quiet(long)
}

pub(super) fn forgive(label: &str) {
    pipeline_retry::forgive(label)
}

/// See `pipeline_retry::held`.
pub(super) fn large_held() -> usize {
    pipeline_retry::held()
}

/// See `pipeline_retry::aside`.
pub(super) fn aside<R>(bytes: usize, work: impl FnOnce() -> R) -> R {
    pipeline_retry::aside(bytes, work)
}

/// See `pipeline_retry`: called with each Metal text before it compiles.
pub(super) fn large_text(bytes: usize) {
    pipeline_retry::text(bytes)
}

/// Run upstream's build of a pipeline and tell the observer how long it took.
pub(super) fn timed<T>(
    label: Option<&str>,
    kind: &'static str,
    mut build: impl FnMut() -> Result<T, crate::PipelineError>,
) -> Result<T, crate::PipelineError> {
    let start = Instant::now();
    let mut phases = [0.0; 3];
    let mut reused = false;
    // Recompute the cache key for each attempt. Report one build, including
    // time spent on the failed attempt, with the final result and reuse flag.
    let result = pipeline_retry::compile(
        label.unwrap_or_default(),
        || {
            super::pipeline_reuse::begin();
            super::own_archive::begin();
            let result = build();
            let (kept, timings) = super::pipeline_reuse::end();
            reused = kept;
            for (total, ms) in phases.iter_mut().zip(timings) {
                *total += ms;
            }
            result
        },
        |error| match error {
            crate::PipelineError::Linkage(_, message) => Some(message.as_str()),
            _ => None,
        },
    );
    let [msl_ms, library_ms, state_ms] = phases;
    let queued = QUEUED.with(|q| q.get());
    observe(&PipelineBuilt {
        label: label.unwrap_or_default(),
        kind,
        build_ms: start.elapsed().as_secs_f64() * 1e3,
        queued_ms: queued.map_or(0.0, |q| (start - q).as_secs_f64() * 1e3),
        deferred: queued.is_some(),
        ok: result.is_ok(),
        reused,
        msl_ms,
        library_ms,
        state_ms,
    });
    result
}

impl super::Device {
    /// The device as a worker thread's build uses it (the same Metal device).
    pub(super) fn for_worker(&self) -> Self {
        Self {
            shared: self.shared.clone(),
            features: self.features,
            counters: self.counters.clone(),
            limits: self.limits.clone(),
        }
    }
}

/// A programmable stage that owns what it names.
struct OwnedStage {
    module: super::ShaderModule,
    entry_point: String,
    constants: naga::back::PipelineConstants,
    zero_initialize_workgroup_memory: bool,
}

impl OwnedStage {
    fn new(stage: &crate::ProgrammableStage<'_, super::ShaderModule>) -> Self {
        Self {
            module: stage.module.clone(),
            entry_point: stage.entry_point.into(),
            constants: stage.constants.clone(),
            zero_initialize_workgroup_memory: stage.zero_initialize_workgroup_memory,
        }
    }

    fn stage(&self) -> crate::ProgrammableStage<'_, super::ShaderModule> {
        crate::ProgrammableStage {
            module: &self.module,
            entry_point: &self.entry_point,
            constants: &self.constants,
            zero_initialize_workgroup_memory: self.zero_initialize_workgroup_memory,
        }
    }

    /// The stage with its code from `module`, whose constants are worked in (`settled.rs`).
    fn code_from<'a>(&'a self, module: Option<&'a super::ShaderModule>) -> crate::ProgrammableStage<'a, super::ShaderModule> {
        static NONE: OnceLock<naga::back::PipelineConstants> = OnceLock::new();
        let mut stage = self.stage();
        if let Some(module) = module {
            stage.module = module;
            stage.constants = NONE.get_or_init(Default::default);
        }
        stage
    }
}

struct OwnedVertexBuffer {
    array_stride: wgt::BufferAddress,
    step_mode: wgt::VertexStepMode,
    attributes: Vec<wgt::VertexAttribute>,
}

enum OwnedVertexProcessor {
    Standard {
        vertex_buffers: Vec<Option<OwnedVertexBuffer>>,
        vertex_stage: OwnedStage,
    },
    Mesh {
        task_stage: Option<OwnedStage>,
        mesh_stage: OwnedStage,
    },
}

/// A copy of a render pipeline's descriptor that a worker thread can hold.
pub(super) struct OwnedRenderPipelineDescriptor {
    label: Option<String>,
    layout: super::PipelineLayout,
    vertex_processor: OwnedVertexProcessor,
    primitive: wgt::PrimitiveState,
    depth_stencil: Option<wgt::DepthStencilState>,
    multisample: wgt::MultisampleState,
    fragment_stage: Option<OwnedStage>,
    color_targets: Vec<Option<wgt::ColorTargetState>>,
    multiview_mask: Option<core::num::NonZeroU32>,
    cache: bool,
}

type RenderDesc<'a> =
    crate::RenderPipelineDescriptor<'a, super::PipelineLayout, super::ShaderModule, super::PipelineCache>;
type ComputeDesc<'a> =
    crate::ComputePipelineDescriptor<'a, super::PipelineLayout, super::ShaderModule, super::PipelineCache>;

impl OwnedRenderPipelineDescriptor {
    pub(super) fn new(desc: &RenderDesc<'_>) -> Self {
        Self {
            label: desc.label.map(Into::into),
            layout: desc.layout.clone(),
            vertex_processor: match desc.vertex_processor {
                crate::VertexProcessor::Standard {
                    vertex_buffers,
                    ref vertex_stage,
                } => OwnedVertexProcessor::Standard {
                    vertex_buffers: vertex_buffers
                        .iter()
                        .map(|b| {
                            b.as_ref().map(|b| OwnedVertexBuffer {
                                array_stride: b.array_stride,
                                step_mode: b.step_mode,
                                attributes: b.attributes.to_vec(),
                            })
                        })
                        .collect(),
                    vertex_stage: OwnedStage::new(vertex_stage),
                },
                crate::VertexProcessor::Mesh {
                    ref task_stage,
                    ref mesh_stage,
                } => OwnedVertexProcessor::Mesh {
                    task_stage: task_stage.as_ref().map(OwnedStage::new),
                    mesh_stage: OwnedStage::new(mesh_stage),
                },
            },
            primitive: desc.primitive,
            depth_stencil: desc.depth_stencil.clone(),
            multisample: desc.multisample,
            fragment_stage: desc.fragment_stage.as_ref().map(OwnedStage::new),
            color_targets: desc.color_targets.to_vec(),
            multiview_mask: desc.multiview_mask,
            cache: desc.cache.is_some(),
        }
    }

    pub(super) fn name(&self) -> &str {
        self.label.as_deref().unwrap_or_default()
    }

    pub(super) fn fragment(&self) -> Option<crate::ProgrammableStage<'_, super::ShaderModule>> {
        self.fragment_stage.as_ref().map(OwnedStage::stage)
    }

    /// Call `f` with the descriptor this copy was made from.
    pub(super) fn with<R>(&self, f: impl FnOnce(&RenderDesc<'_>) -> R) -> R {
        self.with_fragment_from(None, f)
    }

    /// The same with the fragment stage's code from `module` ([`OwnedStage::code_from`]).
    pub(super) fn with_fragment_from<R>(
        &self,
        module: Option<&super::ShaderModule>,
        f: impl FnOnce(&RenderDesc<'_>) -> R,
    ) -> R {
        let label = module.map(|_| alloc::format!("{} settled", self.name()));
        let vertex_buffers: Vec<Option<crate::VertexBufferLayout<'_>>>;
        let vertex_processor = match self.vertex_processor {
            OwnedVertexProcessor::Standard {
                vertex_buffers: ref owned,
                ref vertex_stage,
            } => {
                vertex_buffers = owned
                    .iter()
                    .map(|b| {
                        b.as_ref().map(|b| crate::VertexBufferLayout {
                            array_stride: b.array_stride,
                            step_mode: b.step_mode,
                            attributes: &b.attributes,
                        })
                    })
                    .collect();
                crate::VertexProcessor::Standard {
                    vertex_buffers: &vertex_buffers,
                    vertex_stage: vertex_stage.stage(),
                }
            }
            OwnedVertexProcessor::Mesh {
                ref task_stage,
                ref mesh_stage,
            } => crate::VertexProcessor::Mesh {
                task_stage: task_stage.as_ref().map(OwnedStage::stage),
                mesh_stage: mesh_stage.stage(),
            },
        };
        f(&crate::RenderPipelineDescriptor {
            label: label.as_deref().or(self.label.as_deref()),
            layout: &self.layout,
            vertex_processor,
            primitive: self.primitive,
            depth_stencil: self.depth_stencil.clone(),
            multisample: self.multisample,
            fragment_stage: self.fragment_stage.as_ref().map(|s| s.code_from(module)),
            color_targets: &self.color_targets,
            multiview_mask: self.multiview_mask,
            cache: self.cache.then_some(&super::PipelineCache),
        })
    }
}

/// A copy of a compute pipeline's descriptor that a worker thread can hold.
pub(super) struct OwnedComputePipelineDescriptor {
    label: Option<String>,
    layout: super::PipelineLayout,
    stage: OwnedStage,
    cache: bool,
}

impl OwnedComputePipelineDescriptor {
    pub(super) fn new(desc: &ComputeDesc<'_>) -> Self {
        Self {
            label: desc.label.map(Into::into),
            layout: desc.layout.clone(),
            stage: OwnedStage::new(&desc.stage),
            cache: desc.cache.is_some(),
        }
    }

    pub(super) fn name(&self) -> &str {
        self.label.as_deref().unwrap_or_default()
    }

    pub(super) fn compute(&self) -> crate::ProgrammableStage<'_, super::ShaderModule> {
        self.stage.stage()
    }

    /// Call `f` with the descriptor this copy was made from.
    pub(super) fn with<R>(&self, f: impl FnOnce(&ComputeDesc<'_>) -> R) -> R {
        self.with_code_from(None, f)
    }

    /// The same with the code from `module` ([`OwnedStage::code_from`]).
    pub(super) fn with_code_from<R>(
        &self,
        module: Option<&super::ShaderModule>,
        f: impl FnOnce(&ComputeDesc<'_>) -> R,
    ) -> R {
        let label = module.map(|_| alloc::format!("{} settled", self.name()));
        f(&crate::ComputePipelineDescriptor {
            label: label.as_deref().or(self.label.as_deref()),
            layout: &self.layout,
            stage: self.stage.code_from(module),
            cache: self.cache.then_some(&super::PipelineCache),
        })
    }
}
