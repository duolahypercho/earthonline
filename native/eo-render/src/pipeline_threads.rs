//! Start-up: the renderer's pipelines built on worker threads (`--no-pipeline-threads`
//! builds them one at a time where they are made, as before).
//!
//! Metal compiles a pipeline in Apple's out-of-process shader compiler, and wgpu waits
//! for it on the thread that creates the pipeline. The renderer makes about 200 at
//! construction, one after another, so on a miss of the system's shader cache (a new
//! build, or another build's shaders pushed ours out) the start waited for every compile
//! in turn: `startup: gpu: renderer` 139 s, with eo-app idle. The compiler takes many
//! requests at once.
//!
//! Inside [`defer`] (eo-app wraps the renderer's construction in it, and the props' and
//! the rocks' builder threads theirs), a pipeline the calling thread creates returns at
//! once and one of [`THREADS`] workers builds it with the same code and descriptor
//! (vendor/wgpu-hal `metal::pipeline_threads`, see vendor/wgpu-hal/EARTH-ONLINE.md);
//! `defer` returns when every pipeline made in it is built. The pipelines, and so the
//! pictures, are the ones the calling thread would have built, and what `defer` returns
//! is ready as before; only the compiles overlap. A pipeline Metal fails to build panics
//! at the scope's end with Metal's message, where without the threads wgpu reported it
//! (and the devlog's handler let the run go on). Off Apple's platforms nothing changes.
//!
//! With the `shader` perf tag (`EO_PERF_TAGS=shader`), every pipeline built logs a
//! `[PERF:SHADER] build` line: its build time, how long it queued, and where it ran.

use std::cell::Cell;
use std::sync::atomic::{AtomicBool, Ordering};

/// Worker threads for the pipelines (`EO_PIPELINE_THREADS=<n>` overrides it). On a
/// 36-core Apple M-series Mac, 8 to 32 gave the same start within the noise (the
/// slowest single pipeline, about 25 s, sets it); more only made each compile slower.
pub const THREADS: usize = 12;

static ENABLED: AtomicBool = AtomicBool::new(true);

thread_local! {
    static DEFERRING: Cell<u32> = const { Cell::new(0) };
}

/// `--no-pipeline-threads` (false): every pipeline built where it is made, one at a time.
pub fn set_pipeline_threads(on: bool) {
    ENABLED.store(on, Ordering::Relaxed);
}

/// Whether [`defer`] builds pipelines on worker threads.
pub fn pipeline_threads() -> bool {
    ENABLED.load(Ordering::Relaxed)
}

/// `--trusted-loops`: shader loops without the counter that naga adds to each of them.
/// The counter ends a loop after 2^64 turns, so it never acts in a shader that ends, but
/// Apple's compiler cannot unroll a loop that has one: small arrays then stay in memory.
/// `--no-trusted-loops` keeps the counters.
pub const LOOP_SWITCHES: [&str; 2] = ["--trusted-loops", "--no-trusted-loops"];

static TRUSTED_LOOPS: AtomicBool = AtomicBool::new(false);

/// Takes one of [`LOOP_SWITCHES`]; false for any other argument.
pub fn loop_switch(arg: &str) -> bool {
    match arg {
        "--trusted-loops" => set_trusted_loops(true),
        "--no-trusted-loops" => set_trusted_loops(false),
        _ => return false,
    }
    true
}

/// For the shader modules made after this call.
pub fn set_trusted_loops(on: bool) {
    TRUSTED_LOOPS.store(on, Ordering::Relaxed);
    #[cfg(target_vendor = "apple")]
    wgpu_hal::metal::set_loop_guards(!on);
}

/// Whether shader modules are made without loop counters.
pub fn trusted_loops() -> bool {
    TRUSTED_LOOPS.load(Ordering::Relaxed)
}

/// `--lazy-command-buffers`: each Metal command buffer is made at its first command, so
/// the empty buffer wgpu keeps for every pass's barriers is never made or committed. The
/// GPU gets the same commands in the same order. `--no-lazy-command-buffers` makes every
/// buffer. Lab toggle `lazy_command_buffers`.
pub const COMMAND_BUFFER_SWITCHES: [&str; 6] = ["--lazy-command-buffers", "--no-lazy-command-buffers", "--keep-residency-set", "--no-keep-residency-set", "--merge-command-buffers", "--no-merge-command-buffers"];
/// `--merge-command-buffers`: what wgpu would put in one Metal command buffer after another
/// goes into one, where the order cannot change. Lab toggle `merge_command_buffers`: 0 off,
/// 1 copy and build runs, 2 compute passes too, 3 render passes too (only without indirect
/// validation and indirect command draws).
static MERGE_COMMAND_BUFFERS: AtomicBool = AtomicBool::new(false);

/// The switch, for the encodings begun after this call.
pub fn set_merge_command_buffers(on: bool) {
    MERGE_COMMAND_BUFFERS.store(on, Ordering::Relaxed);
    #[cfg(target_vendor = "apple")]
    wgpu_hal::metal::set_merge_command_buffers(if on { 3 } else { 0 });
}

/// The level in force: the switch's, or the lab's toggle.
pub fn merge_command_buffers() -> u8 {
    let on = if MERGE_COMMAND_BUFFERS.load(Ordering::Relaxed) { 3 } else { 0 };
    if !crate::lab::enabled() {
        return on;
    }
    crate::lab::toggle("merge_command_buffers").and_then(|v| v.trim().parse().ok()).unwrap_or(on)
}

/// Once every 120 frames with merging on: the joins and refusals of those frames.
#[cfg(target_vendor = "apple")]
fn log_joins() {
    static SEEN: std::sync::Mutex<(u32, u64, [u64; 4])> = std::sync::Mutex::new((0, 0, [0; 4]));
    let level = merge_command_buffers();
    if level == 0 {
        return;
    }
    let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
    seen.0 += 1;
    if seen.0 < 120 {
        return;
    }
    let (joined, refused) = wgpu_hal::metal::command_buffer_joins();
    let by: [u64; 4] = std::array::from_fn(|i| refused[i] - seen.2[i]);
    eprintln!(
        "[merge] level {level}, 120 frames: {} joined; refused: {} after a discard, {} indirect check, {} indirect commands, {} nothing before",
        joined - seen.1, by[0], by[1], by[2], by[3]
    );
    *seen = (0, joined, refused);
}

/// Once every 120 frames with the sets kept: what was made, and the parts of the newest list.
#[cfg(target_vendor = "apple")]
fn log_residency() {
    static SEEN: std::sync::Mutex<(u32, u64, [u64; 4])> = std::sync::Mutex::new((0, 0, [0; 4]));
    if !keep_residency_set() {
        return;
    }
    let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
    seen.0 += 1;
    if seen.0 < 120 {
        return;
    }
    let (made, used) = (wgpu_hal::metal::residency_sets_made(), wgpu_hal::metal::residency_use());
    eprintln!(
        "[residency] 120 frames: {} lists, {} sets made of {} members in all; newest list: {} steady, {} other",
        used[0] - seen.2[0], made - seen.1, used[1] - seen.2[1], used[2], used[3]
    );
    *seen = (0, made, used);
}

/// `--keep-residency-set`: the residency set of the ray structures is made again only when
/// their list changes, not at every submit. Lab toggle `keep_residency_set`.
static KEEP_RESIDENCY_SET: AtomicBool = AtomicBool::new(false);

/// The switch, for the submits after this call.
pub fn set_keep_residency_set(on: bool) {
    KEEP_RESIDENCY_SET.store(on, Ordering::Relaxed);
    #[cfg(target_vendor = "apple")]
    wgpu_hal::metal::set_keep_residency_set(on);
}

/// Whether the set is kept: the switch, or the lab's toggle.
pub fn keep_residency_set() -> bool {
    let on = KEEP_RESIDENCY_SET.load(Ordering::Relaxed);
    if crate::lab::enabled() { crate::lab::toggle_bool("keep_residency_set", on) } else { on }
}

static LAZY_COMMAND_BUFFERS: AtomicBool = AtomicBool::new(false);

/// Takes one of [`COMMAND_BUFFER_SWITCHES`]; false for any other argument.
pub fn command_buffer_switch(arg: &str) -> bool {
    match arg {
        "--lazy-command-buffers" => set_lazy_command_buffers(true),
        "--no-lazy-command-buffers" => set_lazy_command_buffers(false),
        "--keep-residency-set" => set_keep_residency_set(true),
        "--no-keep-residency-set" => set_keep_residency_set(false),
        "--merge-command-buffers" => set_merge_command_buffers(true),
        "--no-merge-command-buffers" => set_merge_command_buffers(false),
        _ => return false,
    }
    true
}

/// The switch, for the encodings begun after this call.
pub fn set_lazy_command_buffers(on: bool) {
    LAZY_COMMAND_BUFFERS.store(on, Ordering::Relaxed);
    #[cfg(target_vendor = "apple")]
    wgpu_hal::metal::set_lazy_command_buffers(on);
}

/// Whether command buffers wait for their first command: the switch, or the lab's toggle.
pub fn lazy_command_buffers() -> bool {
    let on = LAZY_COMMAND_BUFFERS.load(Ordering::Relaxed);
    if crate::lab::enabled() { crate::lab::toggle_bool("lazy_command_buffers", on) } else { on }
}

/// (the lab, once a frame) Put the toggle in force. A normal run keeps the switch.
pub(crate) fn apply_command_buffer_toggle() {
    #[cfg(target_vendor = "apple")]
    log_joins();
    #[cfg(target_vendor = "apple")]
    log_residency();
    #[cfg(target_vendor = "apple")]
    if crate::lab::enabled() {
        wgpu_hal::metal::set_lazy_command_buffers(lazy_command_buffers());
        wgpu_hal::metal::set_keep_residency_set(keep_residency_set());
        wgpu_hal::metal::set_merge_command_buffers(merge_command_buffers());
    }
}

/// `--fast-ray-structures`: the acceleration structures the renderer marks for fast rays are
/// built for them on Metal too (macOS 26 and later). They cost more to build and hold the
/// same triangles, so a ray meets the same surface. `--no-fast-ray-structures` keeps Metal's
/// default build.
pub const RAY_STRUCTURE_SWITCHES: [&str; 2] = ["--fast-ray-structures", "--no-fast-ray-structures"];

static FAST_RAY_STRUCTURES: AtomicBool = AtomicBool::new(false);

/// Takes one of [`RAY_STRUCTURE_SWITCHES`]; false for any other argument.
pub fn ray_structure_switch(arg: &str) -> bool {
    let on = match arg {
        "--fast-ray-structures" => true,
        "--no-fast-ray-structures" => false,
        _ => return false,
    };
    FAST_RAY_STRUCTURES.store(on, Ordering::Relaxed);
    #[cfg(target_vendor = "apple")]
    wgpu_hal::metal::set_fast_trace(on);
    true
}

/// Whether acceleration structures are built for the fastest rays.
pub fn fast_ray_structures() -> bool {
    FAST_RAY_STRUCTURES.load(Ordering::Relaxed)
}

/// The worker count: `EO_PIPELINE_THREADS`, else [`THREADS`] (0 turns the workers off).
pub fn thread_count() -> usize {
    std::env::var("EO_PIPELINE_THREADS").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(THREADS)
}

/// Run `f` with the pipelines this thread creates inside it built on worker threads
/// (with [`pipeline_threads`] on, on Apple's platforms), returning when they are all
/// built; else just run it.
pub fn defer<R>(f: impl FnOnce() -> R) -> R {
    #[cfg(target_vendor = "apple")]
    if pipeline_threads() && thread_count() > 0 {
        wgpu_hal::metal::set_pipeline_threads(thread_count());
        DEFERRING.with(|d| d.set(d.get() + 1));
        struct Exit;
        impl Drop for Exit {
            fn drop(&mut self) {
                DEFERRING.with(|d| d.set(d.get() - 1));
            }
        }
        let _exit = Exit;
        return wgpu_hal::metal::defer_pipelines(f);
    }
    f()
}

/// Pipelines still being built after [`detach`].
#[cfg(target_vendor = "apple")]
pub use wgpu_hal::metal::PendingPipelines as Pending;

/// Pipelines still being built after [`detach`]: none, every one is built where it is made.
#[cfg(not(target_vendor = "apple"))]
#[derive(Default)]
pub struct Pending;

#[cfg(not(target_vendor = "apple"))]
impl Pending {
    pub fn total(&self) -> usize {
        0
    }
    pub fn left(&self) -> usize {
        0
    }
    pub fn failed(&self) -> Vec<String> {
        vec![]
    }
    pub fn reused(&self) -> usize {
        0
    }
}

/// [`defer`] without the wait at its end (the shared engine compiles a job's shaders while the
/// game goes on): `f`'s value, and the builds still running.
pub fn detach<R>(f: impl FnOnce() -> R) -> (R, Pending) {
    #[cfg(target_vendor = "apple")]
    if pipeline_threads() && thread_count() > 0 {
        wgpu_hal::metal::set_pipeline_threads(thread_count());
        return wgpu_hal::metal::defer_pipelines_detached(f);
    }
    (f(), Pending::default())
}

/// Validate a startup batch before its handles are installed. Metal workers
/// report directly to the enclosing queue, outside wgpu error scopes.
pub(crate) fn checked<T>(device: &wgpu::Device, build: impl FnOnce() -> anyhow::Result<T>) -> anyhow::Result<T> {
    let oom = device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
    let internal = device.push_error_scope(wgpu::ErrorFilter::Internal);
    let validation = device.push_error_scope(wgpu::ErrorFilter::Validation);
    #[cfg(target_vendor = "apple")]
    let (value, mut errors) = Pending::checked(build);
    #[cfg(not(target_vendor = "apple"))]
    let (value, mut errors) = (build(), Vec::<String>::new());
    for scope in [validation, internal, oom] {
        if let Some(e) = pollster::block_on(scope.pop()) {
            errors.push(e.to_string());
        }
    }
    anyhow::ensure!(errors.is_empty(), "pipeline initialization failed: {}", errors.join("\n"));
    value
}

/// Whether pipelines this thread creates now are built on a worker.
pub fn deferring_here() -> bool {
    DEFERRING.with(|d| d.get() > 0)
}

/// Pipelines kept for reuse with [`set_reuse`] on: libraries and as many pipeline states. A
/// renderer has about 200 pipelines; an A/B job's two sides add the ones they change.
pub const REUSE_ENTRIES: usize = 1024;

/// (the shared engine, the lab) A pipeline built again from the same input takes the Metal
/// objects built the first time instead of compiling them again (vendor/wgpu-hal
/// `metal::pipeline_reuse`). Off in the game: every pipeline is compiled as before.
pub fn set_reuse(on: bool) {
    REUSE.store(on, Ordering::Relaxed);
    if !on {
        *MODULES.lock().unwrap_or_else(|e| e.into_inner()) = None;
    }
    #[cfg(target_vendor = "apple")]
    wgpu_hal::metal::set_pipeline_reuse(if on { REUSE_ENTRIES } else { 0 });
    #[cfg(not(target_vendor = "apple"))]
    let _ = on;
}

/// Whether [`set_reuse`] is on.
pub fn reuse() -> bool {
    REUSE.load(Ordering::Relaxed)
}

static REUSE: AtomicBool = AtomicBool::new(false);

/// Entries kept for reuse now and their keys' bytes (mostly MSL text).
pub fn reuse_kept() -> (usize, usize) {
    #[cfg(target_vendor = "apple")]
    return wgpu_hal::metal::pipeline_reuse_kept();
    #[cfg(not(target_vendor = "apple"))]
    (0, 0)
}

/// Labels of the pipelines built for size since the start: Apple's compiler refuses them as they are.
pub fn built_for_size() -> Vec<String> {
    #[cfg(target_vendor = "apple")]
    return wgpu_hal::metal::built_for_size();
    #[cfg(not(target_vendor = "apple"))]
    Vec::new()
}

/// Shader modules kept with [`set_reuse`] on (the lab's sets make about 150).
pub const REUSE_MODULES: usize = 384;

type ModuleKey = (wgpu::Device, Option<String>, String);
static MODULES: std::sync::Mutex<Option<std::collections::HashMap<ModuleKey, (wgpu::ShaderModule, u64)>>> = std::sync::Mutex::new(None);
static MODULE_CLOCK: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// A shader module from WGSL. With [`set_reuse`] on, the module made before from the same text
/// and label on this device, so the text is not parsed and validated again (most of a rebuild's
/// time on the calling thread); a module with errors is not kept, so they are reported each time.
pub fn module(d: &wgpu::Device, label: Option<&str>, wgsl: &str) -> wgpu::ShaderModule {
    let make = || d.create_shader_module(wgpu::ShaderModuleDescriptor { label, source: wgpu::ShaderSource::Wgsl(wgsl.into()) });
    if !reuse() {
        return make();
    }
    let key = (d.clone(), label.map(str::to_string), wgsl.to_string());
    let now = MODULE_CLOCK.fetch_add(1, Ordering::Relaxed);
    if let Some((m, used)) = MODULES.lock().unwrap_or_else(|e| e.into_inner()).get_or_insert_default().get_mut(&key) {
        *used = now;
        STATS.lock().unwrap_or_else(|e| e.into_inner()).modules_reused += 1;
        return m.clone();
    }
    let m = make();
    STATS.lock().unwrap_or_else(|e| e.into_inner()).modules += 1;
    let clean = pollster::block_on(m.get_compilation_info()).messages.is_empty();
    if clean {
        let mut kept = MODULES.lock().unwrap_or_else(|e| e.into_inner());
        let kept = kept.get_or_insert_default();
        while kept.len() >= REUSE_MODULES {
            let Some(oldest) = kept.iter().min_by_key(|(_, (_, used))| *used).map(|(k, _)| k.clone()) else { break };
            kept.remove(&oldest);
        }
        kept.insert(key, (m.clone(), now));
    }
    m
}

/// Pipelines built since [`take_stats`]: how many, how many were kept ones, and the
/// milliseconds summed over them (the whole builds; naga's MSL, Metal's libraries, the states);
/// shader modules made by [`module`] and taken kept.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct BuildStats {
    pub built: usize,
    pub reused: usize,
    pub modules: usize,
    pub modules_reused: usize,
    pub build_ms: f64,
    pub msl_ms: f64,
    pub library_ms: f64,
    pub state_ms: f64,
}

static STATS: std::sync::Mutex<BuildStats> = std::sync::Mutex::new(BuildStats { built: 0, reused: 0, modules: 0, modules_reused: 0, build_ms: 0.0, msl_ms: 0.0, library_ms: 0.0, state_ms: 0.0 });

/// The pipelines built since `take_stats` last ran (every thread), left in place.
pub fn built() -> usize {
    STATS.lock().unwrap_or_else(|e| e.into_inner()).built
}

/// The builds since the last call (every thread).
pub fn take_stats() -> BuildStats {
    std::mem::take(&mut *STATS.lock().unwrap_or_else(|e| e.into_inner()))
}

/// Log every pipeline build under the `shader` perf tag and count it (called when a device is made).
pub(crate) fn observe_builds() {
    if crate::lab::enabled() {
        set_reuse(true);
    }
    #[cfg(target_vendor = "apple")]
    wgpu_hal::metal::set_pipeline_observer(|b| {
        let mut s = STATS.lock().unwrap_or_else(|e| e.into_inner());
        s.built += 1;
        s.reused += b.reused as usize;
        s.build_ms += b.build_ms;
        s.msl_ms += b.msl_ms;
        s.library_ms += b.library_ms;
        s.state_ms += b.state_ms;
        drop(s);
        crate::perf_log::log_pipeline_build(b.label, b.kind, b.build_ms, b.queued_ms, b.deferred, b.ok, b.reused);
    });
}

/// The pair eo-app accepts for the archives of our own (`--own-shader-archives`, off).
pub const ARCHIVE_SWITCHES: [&str; 2] = ["--own-shader-archives", "--no-own-shader-archives"];

static OWN_ARCHIVES: AtomicBool = AtomicBool::new(false);

/// Takes one of [`ARCHIVE_SWITCHES`]; false for any other argument.
pub fn archive_switch(arg: &str) -> bool {
    let Some(i) = ARCHIVE_SWITCHES.iter().position(|s| *s == arg) else { return false };
    OWN_ARCHIVES.store(i == 0, Ordering::Relaxed);
    true
}

/// With `--own-shader-archives`: keep compiled pipelines under `cache` (`None`: nowhere).
/// Before the renderer is made.
pub fn keep_archives(cache: Option<std::path::PathBuf>) {
    #[cfg(target_vendor = "apple")]
    if let Some(dir) = cache {
        // (with or without the switch: a text the compiler refuses is kept to be looked at)
        wgpu_hal::metal::set_refused_texts(dir.join("refused-texts"));
        if OWN_ARCHIVES.load(Ordering::Relaxed) {
            wgpu_hal::metal::set_own_archives(dir.join("shader-archives"));
        }
    }
    #[cfg(not(target_vendor = "apple"))]
    let _ = cache;
}

/// The status row of `--own-shader-archives`.
pub fn own_archives_status() -> serde_json::Value {
    #[cfg(target_vendor = "apple")]
    {
        let a = wgpu_hal::metal::own_archives();
        serde_json::json!({
            "on": a.on, "hits": a.hits, "misses": a.misses, "stored": a.stored, "skipped": a.skipped, "failed": a.failed,
            "seconds_saved": a.saved_ms as f64 / 1e3, "mb": a.bytes >> 20,
        })
    }
    #[cfg(not(target_vendor = "apple"))]
    serde_json::json!({ "on": false })
}

#[cfg(test)]
#[path = "../../vendor/wgpu-hal/src/metal/own_archive_files.rs"]
mod own_archive_files;

// The vendored HAL is outside the workspace. Exercise its retry policy
// without requiring a GPU or interrupting another test's compiler.
#[cfg(test)]
#[path = "../../vendor/wgpu-hal/src/metal/pipeline_retry.rs"]
mod pipeline_retry;

#[cfg(test)]
mod tests {
    use super::*;

    /// `defer` returns its closure's value and defers only inside itself (the switch's
    /// round trip is eo-app's `the_start_up_switches_parse_in_both_launchers`).
    #[test]
    fn the_scope() {
        assert!(pipeline_threads(), "on by default");
        assert!(!deferring_here());
        let inside = defer(|| defer(deferring_here));
        assert_eq!(inside, cfg!(target_vendor = "apple") && thread_count() > 0);
        assert!(!deferring_here());
        assert_eq!(defer(|| 7), 7);
    }

    const SHADER: &str = r#"
override uv_scale: f32 = 1.0;
struct VOut { @builtin(position) pos: vec4<f32>, @location(0) uv: vec2<f32> }
@vertex fn vs(@builtin(vertex_index) i: u32) -> VOut {
    let p = vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u));
    var o: VOut;
    o.pos = vec4<f32>(p * 2.0 - 1.0, 0.0, 1.0);
    o.uv = p * uv_scale;
    return o;
}
@fragment fn fs(v: VOut) -> @location(0) vec4<f32> {
    return vec4<f32>(fract(v.uv.x * 7.3), fract(v.uv.y * 3.1), sin(v.pos.x * 0.37) * 0.5 + 0.5, 1.0);
}
@group(0) @binding(0) var<storage, read_write> out: array<f32>;
@compute @workgroup_size(64) fn cs(@builtin(global_invocation_id) id: vec3<u32>) {
    out[id.x] = sin(f32(id.x) * 0.731) * exp2(f32(id.x % 7u));
}
"#;

    /// Draw a picture and fill a buffer with a render and a compute pipeline.
    fn draw(ctx: &crate::GpuContext, variants: bool) -> (Vec<u8>, Vec<u8>) {
        let d = &ctx.device;
        let module = d.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("pipeline-threads-test"), source: wgpu::ShaderSource::Wgsl(SHADER.into()) });
        let format = wgpu::TextureFormat::Rgba8Unorm;
        let render = |scale| d.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("pipeline-threads-test-draw"),
            layout: None,
            vertex: wgpu::VertexState {
                module: &module,
                entry_point: Some("vs"),
                compilation_options: wgpu::PipelineCompilationOptions { constants: &[("uv_scale", scale)], ..Default::default() },
                buffers: &[],
            },
            primitive: Default::default(),
            depth_stencil: None,
            multisample: Default::default(),
            fragment: Some(wgpu::FragmentState { module: &module, entry_point: Some("fs"), compilation_options: Default::default(), targets: &[Some(format.into())] }),
            multiview_mask: None,
            cache: None,
        });
        let main = render(1.0);
        let extra = variants.then(|| [render(0.0), render(1.0)]);
        let compute = d.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("pipeline-threads-test-fill"),
            layout: None,
            module: &module,
            entry_point: Some("cs"),
            compilation_options: Default::default(),
            cache: None,
        });
        let size = 64u32;
        let tex = d.create_texture(&wgpu::TextureDescriptor {
            label: None,
            size: wgpu::Extent3d { width: size, height: size, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let view = tex.create_view(&Default::default());
        let pixels = d.create_buffer(&wgpu::BufferDescriptor { label: None, size: (size * size * 4) as u64, usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
        let values = d.create_buffer(&wgpu::BufferDescriptor { label: None, size: 256 * 4, usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC, mapped_at_creation: false });
        let values_read = d.create_buffer(&wgpu::BufferDescriptor { label: None, size: 256 * 4, usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
        let bg = d.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout: &compute.get_bind_group_layout(0), entries: &[wgpu::BindGroupEntry { binding: 0, resource: values.as_entire_binding() }] });
        let mut enc = d.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: None,
                color_attachments: &[Some(wgpu::RenderPassColorAttachment { view: &view, depth_slice: None, resolve_target: None, ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::BLACK), store: wgpu::StoreOp::Store } })],
                ..Default::default()
            });
            pass.set_pipeline(&main);
            pass.draw(0..3, 0..1);
            if let Some(extra) = &extra {
                for (i, pipeline) in extra.iter().enumerate() {
                    pass.set_scissor_rect(i as u32 * size / 3, 0, size / 3, size);
                    pass.set_pipeline(pipeline);
                    pass.draw(0..3, 0..1);
                }
            }
        }
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(&compute);
            pass.set_bind_group(0, &bg, &[]);
            pass.dispatch_workgroups(4, 1, 1);
        }
        enc.copy_texture_to_buffer(
            tex.as_image_copy(),
            wgpu::TexelCopyBufferInfo { buffer: &pixels, layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(size * 4), rows_per_image: Some(size) } },
            wgpu::Extent3d { width: size, height: size, depth_or_array_layers: 1 },
        );
        enc.copy_buffer_to_buffer(&values, 0, &values_read, 0, 256 * 4);
        ctx.queue.submit([enc.finish()]);
        (crate::read_mapped(ctx, &pixels).unwrap(), crate::read_mapped(ctx, &values_read).unwrap())
    }

    /// Pipelines built on the workers draw the same bytes as those built where they are
    /// made, and `defer` returns them built.
    #[test]
    fn pipelines_built_on_workers_draw_the_same_bytes() {
        crate::perf_log::init_from_env(); // (`EO_PERF_TAGS=shader`: each build's line, `on=worker` inside `defer`)
        let opts = crate::GpuOptions::default();
        let Ok(ctx) = crate::GpuContext::new(crate::GpuContext::create_instance(&opts), None, opts) else {
            return;
        };
        let here = draw(&ctx, false);
        let threaded = defer(|| {
            assert_eq!(deferring_here(), cfg!(target_vendor = "apple") && thread_count() > 0);
            draw(&ctx, false)
        });
        assert!(here.0.iter().any(|&b| b != 0) && here.1.iter().any(|&b| b != 0), "the test draws something");
        assert!(here == threaded, "the pictures and buffers differ");
    }

    #[test]
    fn failed_startup_batch_never_publishes_invalid_handles() {
        let opts = crate::GpuOptions::default();
        let Ok(ctx) = crate::GpuContext::new(crate::GpuContext::create_instance(&opts), None, opts) else {
            eprintln!("no GPU adapter for pipeline attachment");
            return;
        };
        let d = &ctx.device;
        let shader = module(d, Some("startup batch"), SHADER);
        let build = |entry| d.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("startup batch"),
            layout: None,
            module: &shader,
            entry_point: Some(entry),
            compilation_options: Default::default(),
            cache: None,
        });
        let outer = d.push_error_scope(wgpu::ErrorFilter::Validation);
        let ((before, accepted, after), pending) = detach(|| {
            let before = build("cs");
            let rejected = checked(d, || Ok(build("missing_entry")));
            assert!(rejected.is_err(), "invalid handle escaped its startup batch");
            let accepted = checked(d, || Ok(build("cs"))).unwrap();
            (before, accepted, build("cs"))
        });
        assert!(pending.failed().is_empty());
        assert!(pollster::block_on(outer.pop()).is_none());
        // The sibling pipelines must remain usable after the rejected batch.
        for pipe in [before, accepted, after] {
            let _ = pipe.get_bind_group_layout(0);
        }
    }

    #[test]
    fn shared_vertex_libraries_keep_pipeline_constants_distinct() {
        let opts = crate::GpuOptions::default();
        let Ok(ctx) = crate::GpuContext::new(crate::GpuContext::create_instance(&opts), None, opts) else {
            return;
        };
        let reference = draw(&ctx, true).0;
        let threaded = defer(|| draw(&ctx, true)).0;
        assert_eq!(threaded, reference);
        // The left third has zero UVs. The repeated and original variants
        // both draw the normal UV gradient on the remaining two thirds.
        for row in threaded.chunks_exact(64 * 4) {
            for (i, px) in row.chunks_exact(4).enumerate() {
                assert_eq!(px[3], 255);
                assert_eq!(px[0] == 0, i < 64 / 3);
            }
        }
    }
}
