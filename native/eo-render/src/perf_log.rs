//! Structured, tag-filterable performance debugging logs (`--perf-log` / `EO_PERF_LOG`).
//!
//! Zero-overhead when disabled (one relaxed atomic load; no GPU query sets or
//! allocations). When enabled, emits monotonically timestamped, grep-friendly
//! lines tagged with `[PERF:<TAG>]` to stderr and optionally to a file:
//!
//! - `[PERF:CONFIG]` — adapter, mode, resolution, quality tier, active `ShaderFeatures`
//! - `[PERF:SHADER]` — per-pipeline WGSL size, active `SF_*` count, `var<private>` count,
//!   `look_light(` call sites, `VOut` varyings, and compile time
//! - `[PERF:WINDOW]` — swapchain dimensions, pixel ratio vs 1080p, present mode, MSAA
//! - `[PERF:GPU]`    — non-blocking live GPU pass breakdown (`total`, `serial_sum`, `gap`,
//!   `early_draw`, `pyr_cull`, `late_draw`, `water`, `ao`, `sky_*`, `post`, `lighting:*`)
//! - `[PERF:CPU]`    — frame `wall_ms`, `present_wait_ms`, `cpu_work_ms`, `off_cpu_ms`,
//!   and top `hitch::Phase` durations
//! - `[PERF:DRAWS]`  — `count_emulation` draw-call bounds, total CPU indirect draws,
//!   and uncompacted `--leaf-pbr` routed draws
//! - `[PERF:HITCH]`  — single-frame spike report (`wall_ms >= threshold`) with CPU phases,
//!   marks (`sky_history_reset`, `probe_face`, etc.), camera step, and latest GPU sample
//! - `[PERF:SYNC]`   — synchronous CPU→GPU `device.poll(Wait)` stalls (`counted`, `scene_meter`)

use std::fs::{File, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU8, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Instant;

use crate::{Q_LATE_DRAW, Q_LIQUID_SIM, Q_OCCLUSION, Q_PROBE, Q_SCENE_METER, Q_WATER, Q_WATER_FFT, Q_WATER_PPR, Q_WIRE_OVERLAY, QUERIES_PER_FRAME, Renderer, lighting, look, sky};

/// Log category tags (`[PERF:<TAG>]`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum Tag {
    Config = 1 << 0,
    Shader = 1 << 1,
    Window = 1 << 2,
    Gpu    = 1 << 3,
    Cpu    = 1 << 4,
    Draws  = 1 << 5,
    Hitch  = 1 << 6,
    Sync   = 1 << 7,
}

impl Tag {
    pub const ALL_BITS: u32 = (1 << 8) - 1;

    pub const fn as_str(self) -> &'static str {
        match self {
            Tag::Config => "CONFIG",
            Tag::Shader => "SHADER",
            Tag::Window => "WINDOW",
            Tag::Gpu => "GPU",
            Tag::Cpu => "CPU",
            Tag::Draws => "DRAWS",
            Tag::Hitch => "HITCH",
            Tag::Sync => "SYNC",
        }
    }

    pub fn parse_mask(csv: &str) -> u32 {
        let mut mask = 0u32;
        for raw in csv.split([',', '|', ' ']) {
            let tok = raw.trim().to_ascii_lowercase();
            if tok.is_empty() {
                continue;
            }
            match tok.as_str() {
                "all" | "*" => return Self::ALL_BITS,
                "none" | "off" => return 0,
                "config" | "cfg" => mask |= Tag::Config as u32,
                "shader" | "shaders" => mask |= Tag::Shader as u32,
                "window" | "win" => mask |= Tag::Window as u32,
                "gpu" => mask |= Tag::Gpu as u32,
                "cpu" => mask |= Tag::Cpu as u32,
                "draws" | "draw" => mask |= Tag::Draws as u32,
                "hitch" | "hitches" | "spike" | "spikes" => mask |= Tag::Hitch as u32,
                "sync" | "stall" | "stalls" => mask |= Tag::Sync as u32,
                _ => {}
            }
        }
        if mask == 0 { Self::ALL_BITS } else { mask }
    }
}

static TAG_MASK: AtomicU32 = AtomicU32::new(0);
static HITCH_MS_BITS: AtomicU64 = AtomicU64::new(0);
static INTERVAL_MS: AtomicU64 = AtomicU64::new(1000);
static START_TIME: OnceLock<Instant> = OnceLock::new();
static SINK: OnceLock<Mutex<LogSink>> = OnceLock::new();

struct LogSink {
    file: Option<File>,
    path: Option<PathBuf>,
    also_stderr: bool,
}

fn sink() -> &'static Mutex<LogSink> {
    SINK.get_or_init(|| Mutex::new(LogSink { file: None, path: None, also_stderr: true }))
}

fn start_time() -> Instant {
    *START_TIME.get_or_init(Instant::now)
}

/// Fast check: true if any perf-log tag is active.
#[inline]
pub fn enabled() -> bool {
    TAG_MASK.load(Ordering::Relaxed) != 0
}

/// Fast check: true if `tag` is currently enabled.
#[inline]
pub fn tag_on(tag: Tag) -> bool {
    (TAG_MASK.load(Ordering::Relaxed) & (tag as u32)) != 0
}

/// Hitch reporting threshold in milliseconds (default 16.6 ms).
pub fn hitch_threshold_ms() -> f64 {
    let bits = HITCH_MS_BITS.load(Ordering::Relaxed);
    if bits == 0 { 16.6 } else { f64::from_bits(bits) }
}

/// Summary emission interval in milliseconds (default 1000 ms).
pub fn interval_ms() -> u64 {
    INTERVAL_MS.load(Ordering::Relaxed).max(100)
}

/// Configured log file path, if any.
pub fn log_path() -> Option<PathBuf> {
    sink().lock().ok().and_then(|s| s.path.clone())
}

/// Configure perf logging programmatically (used by CLI flags and env vars).
pub fn configure(
    enable: bool,
    file_path: Option<&Path>,
    tags_csv: Option<&str>,
    hitch_ms: Option<f64>,
    interval: Option<u64>,
) {
    let _ = start_time();
    if let Some(ms) = hitch_ms.filter(|v| v.is_finite() && *v > 0.0) {
        HITCH_MS_BITS.store(ms.to_bits(), Ordering::Relaxed);
    }
    if let Some(iv) = interval.filter(|v| *v >= 100) {
        INTERVAL_MS.store(iv, Ordering::Relaxed);
    }
    if !enable {
        TAG_MASK.store(0, Ordering::Relaxed);
        return;
    }
    let mask = tags_csv.map(Tag::parse_mask).unwrap_or(Tag::ALL_BITS);
    if let Some(path) = file_path {
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            let _ = std::fs::create_dir_all(parent);
        }
        match OpenOptions::new().create(true).append(true).open(path) {
            Ok(f) => {
                if let Ok(mut s) = sink().lock() {
                    s.file = Some(f);
                    s.path = Some(path.to_path_buf());
                }
            }
            Err(e) => {
                eprintln!("[PERF:CONFIG] failed to open perf log file {}: {e}", path.display());
            }
        }
    }
    TAG_MASK.store(mask, Ordering::Relaxed);
}

/// Initialize from `EO_PERF_LOG`, `EO_PERF_TAGS`, `EO_PERF_HITCH_MS`, `EO_PERF_INTERVAL_MS`.
///
/// `EO_PERF_LOG` values:
/// - unset / `0` / `false` / `off`: disabled
/// - `1` / `true` / `on` / `stderr`: enabled to stderr
/// - any other non-empty string: enabled and appended to that file path (plus stderr)
pub fn init_from_env() {
    let raw = std::env::var("EO_PERF_LOG").ok();
    let Some(val) = raw.as_deref().map(str::trim).filter(|s| !s.is_empty()) else {
        return;
    };
    let lower = val.to_ascii_lowercase();
    if matches!(lower.as_str(), "0" | "false" | "off" | "no") {
        return;
    }
    let path = if matches!(lower.as_str(), "1" | "true" | "on" | "yes" | "stderr") {
        None
    } else {
        Some(PathBuf::from(val))
    };
    let tags = std::env::var("EO_PERF_TAGS").ok();
    let hitch_ms = std::env::var("EO_PERF_HITCH_MS").ok().and_then(|s| s.parse::<f64>().ok());
    let interval = std::env::var("EO_PERF_INTERVAL_MS").ok().and_then(|s| s.parse::<u64>().ok());
    configure(true, path.as_deref(), tags.as_deref(), hitch_ms, interval);
}

/// Emit a single tagged performance log line if `tag` is enabled.
pub fn emit(tag: Tag, msg: &str) {
    if !tag_on(tag) {
        return;
    }
    let elapsed = start_time().elapsed().as_secs_f64();
    let line = format!("+{elapsed:8.3}s [PERF:{}] {msg}\n", tag.as_str());
    let perf_file_path = if let Ok(mut s) = sink().lock() {
        if s.also_stderr {
            let _ = std::io::stderr().write_all(line.as_bytes());
        }
        if let Some(f) = s.file.as_mut() {
            let _ = f.write_all(line.as_bytes());
            let _ = f.flush();
        }
        s.path.clone()
    } else {
        None
    };
    if crate::devlog::enabled() {
        let lvl = match tag {
            Tag::Hitch | Tag::Sync => crate::devlog::Level::Warn,
            _ => crate::devlog::Level::Info,
        };
        crate::devlog::record_perf_mirror(elapsed, tag.as_str(), lvl, msg, perf_file_path.as_deref());
    }
}

/// Emit a `[PERF:SYNC]` line for a synchronous CPU wait on the GPU.
pub fn log_sync(site: &str, wait_ms: f64, detail: &str) {
    if !tag_on(Tag::Sync) {
        return;
    }
    emit(Tag::Sync, &format!("site={site} wait_ms={wait_ms:.3} {detail}"));
}

/// Static WGSL complexity summary emitted under `[PERF:SHADER]`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ShaderMetrics {
    pub bytes: usize,
    pub lines: usize,
    pub sf_true: usize,
    pub sf_false: usize,
    pub private_vars: usize,
    pub look_light_calls: usize,
    pub vout_locations: usize,
}

impl ShaderMetrics {
    pub fn analyze(wgsl: &str) -> Self {
        let mut m = Self { bytes: wgsl.len(), lines: wgsl.lines().count(), ..Default::default() };
        let mut in_vout = false;
        for line in wgsl.lines() {
            let trimmed = line.trim();
            if trimmed.starts_with("//") {
                continue;
            }
            if trimmed.starts_with("struct VOut") {
                in_vout = true;
            }
            if in_vout {
                if trimmed.contains("@location(") {
                    m.vout_locations += 1;
                }
                if trimmed.contains('}') {
                    in_vout = false;
                }
            }
            if trimmed.starts_with("const SF_") {
                if trimmed.contains("= true;") {
                    m.sf_true += 1;
                } else if trimmed.contains("= false;") {
                    m.sf_false += 1;
                }
            }
            if trimmed.starts_with("var<private>") {
                m.private_vars += 1;
            }
            if trimmed.contains("look_light(") && !trimmed.starts_with("fn look_light(") {
                m.look_light_calls += trimmed.matches("look_light(").count();
            }
        }
        m
    }
}

/// Emit `[PERF:SHADER]` for a compiled shader pipeline. `compile_ms` is the creating
/// thread's time; when the pipeline was handed to a worker (`pipeline_threads::defer`),
/// the line says `built=worker` and its `build` line has the compile.
pub fn log_shader(label: &str, wgsl: &str, compile_ms: f64) {
    if !tag_on(Tag::Shader) {
        return;
    }
    let m = ShaderMetrics::analyze(wgsl);
    let worker = if crate::pipeline_threads::deferring_here() { " built=worker" } else { "" };
    emit(
        Tag::Shader,
        &format!(
            "pipeline={label} compile_ms={compile_ms:.1} bytes={} lines={} sf_on={} sf_off={} priv_vars={} look_light_calls={} vout_locs={}{worker}",
            m.bytes, m.lines, m.sf_true, m.sf_false, m.private_vars, m.look_light_calls, m.vout_locations
        ),
    );
}

/// Emit `[PERF:SHADER] build` for one pipeline built (every render and compute pipeline,
/// on Metal): how long its build took, how long it queued for a worker, and where it ran.
pub fn log_pipeline_build(label: &str, kind: &str, build_ms: f64, queued_ms: f64, worker: bool, ok: bool) {
    if !tag_on(Tag::Shader) {
        return;
    }
    let thread = std::thread::current();
    emit(
        Tag::Shader,
        &format!(
            "build pipeline={label} kind={kind} build_ms={build_ms:.1} queued_ms={queued_ms:.1} on={} thread={} ok={ok}",
            if worker { "worker" } else { "creator" },
            thread.name().unwrap_or("?")
        ),
    );
}

// ---------------------------------------------------------------------------
// Non-blocking live GPU timestamp ring (`[PERF:GPU]`)
// ---------------------------------------------------------------------------

const MAIN_Q: u32 = QUERIES_PER_FRAME;
const LIGHT_Q: u32 = lighting::QUERIES_PER_FRAME;
const QUERY_RESOLVE_ALIGN: u64 = wgpu::QUERY_RESOLVE_BUFFER_ALIGNMENT;
const MAIN_BYTES: u64 = MAIN_Q as u64 * 8;
const LIGHT_BYTES: u64 = LIGHT_Q as u64 * 8;
/// `wgpu::QUERY_RESOLVE_BUFFER_ALIGNMENT` is 256 bytes; round up from `MAIN_BYTES` and `LIGHT_BYTES`.
const LIGHT_RESOLVE_OFFSET: u64 = MAIN_BYTES.div_ceil(QUERY_RESOLVE_ALIGN) * QUERY_RESOLVE_ALIGN;
const SLOT_BUF_BYTES: u64 =
    LIGHT_RESOLVE_OFFSET + LIGHT_BYTES.div_ceil(QUERY_RESOLVE_ALIGN) * QUERY_RESOLVE_ALIGN;
const RING_SLOTS: usize = 6;

const STATE_FREE: u8 = 0;
const STATE_ENCODED: u8 = 1;
const STATE_MAPPING: u8 = 2;
const STATE_READY: u8 = 3;
const STATE_FAILED: u8 = 4;

/// Core passes in frame execution order for Apple-GPU overlap-free serial attribution.
pub const SERIAL_PASSES: [(&str, u32); 21] = [
    ("cull", 0),
    ("shadow_cull", look::Q_SHADOW_CULL),
    ("shadow_depth", look::Q_SHADOW_DRAW),
    ("probe", Q_PROBE),
    ("cloud_shadow", sky::Q_CLOUD_SHADOW),
    ("sky_lights", sky::Q_SKY_LIGHTS),
    ("liquid_sim", Q_LIQUID_SIM),
    ("city", 2),
    ("pyramid_late_cull", Q_OCCLUSION),
    ("late_city", Q_LATE_DRAW),
    ("water_fft", Q_WATER_FFT),
    ("water_ppr", Q_WATER_PPR),
    ("water_and_glass", Q_WATER),
    ("ao", look::Q_AO),
    ("sky_fx", sky::Q_SKY_FX),
    ("sky_volume", sky::Q_SKY_VOLUME),
    ("sky_resolve", sky::Q_SKY_RESOLVE),
    ("sky_bloom", sky::Q_SKY_BLOOM),
    ("wire_overlay", Q_WIRE_OVERLAY),
    ("scene_meter", Q_SCENE_METER),
    ("post", look::Q_POST),
];

/// Decoded GPU timings for one completed frame.
#[derive(Clone, Debug)]
pub struct GpuFrameSample {
    pub frame_id: u64,
    /// Full span from cull begin to post end (includes gaps / external GPU preemption).
    pub total_ms: f64,
    /// Sum of serial shares across `SERIAL_PASSES`.
    pub serial_sum_ms: f64,
    /// `total_ms - serial_sum_ms` clamped at 0 (preemption / untimed gap indicator).
    pub gap_ms: f64,
    /// Serial shares per `SERIAL_PASSES` entry.
    pub serial_ms: [f64; SERIAL_PASSES.len()],
    /// Direct begin→end pass durations for key passes (`SERIAL_PASSES` order).
    pub direct_ms: [f64; SERIAL_PASSES.len()],
    /// Direct begin→end pass durations for `lighting::PASSES` (far_shadow, probe_grid, light_shadows, etc.).
    pub lighting_ms: [f64; lighting::PASSES.len()],
}

impl GpuFrameSample {
    pub fn early_draw_ms(&self) -> f64 {
        self.direct_ms[7] // "city"
    }
    pub fn late_draw_ms(&self) -> f64 {
        self.direct_ms[9] // "late_city"
    }
    pub fn pyr_cull_ms(&self) -> f64 {
        self.direct_ms[8] // "pyramid_late_cull"
    }
    pub fn water_ms(&self) -> f64 {
        self.direct_ms[12] // "water_and_glass"
    }
    pub fn ao_ms(&self) -> f64 {
        self.direct_ms[13] // "ao"
    }
    pub fn post_ms(&self) -> f64 {
        self.direct_ms[20] // "post"
    }

    /// Format top serial GPU passes + active lighting passes as a compact key=val string.
    pub fn format_top(&self, max_passes: usize) -> String {
        let mut pairs: Vec<(&str, f64)> = SERIAL_PASSES
            .iter()
            .enumerate()
            .map(|(i, (n, _))| (*n, self.serial_ms[i]))
            .filter(|(_, ms)| *ms >= 0.05)
            .collect();
        pairs.sort_by(|a, b| b.1.total_cmp(&a.1));
        let mut out = String::new();
        for (i, (n, ms)) in pairs.into_iter().take(max_passes).enumerate() {
            if i > 0 {
                out.push(' ');
            }
            out.push_str(&format!("{n}={ms:.2}"));
        }
        let mut lpairs: Vec<(&str, f64)> = lighting::PASSES
            .iter()
            .enumerate()
            .map(|(i, (n, _))| (*n, self.lighting_ms[i]))
            .filter(|(_, ms)| *ms >= 0.05)
            .collect();
        lpairs.sort_by(|a, b| b.1.total_cmp(&a.1));
        if !lpairs.is_empty() {
            out.push_str(" | lx:");
            for (n, ms) in lpairs.into_iter().take(4) {
                out.push_str(&format!(" {n}={ms:.2}"));
            }
        }
        out
    }
}

struct TimerSlot {
    main_qs: wgpu::QuerySet,
    light_qs: wgpu::QuerySet,
    resolve_buf: wgpu::Buffer,
    read_buf: wgpu::Buffer,
    state: Arc<AtomicU8>,
    frame_id: u64,
}

/// Non-blocking ring of GPU timestamp query sets for live interactive windows.
pub struct LiveGpuTimer {
    slots: Vec<TimerSlot>,
    period_ns: f64,
    active: Option<usize>,
    pub skipped_frames: u64,
}

impl LiveGpuTimer {
    /// Returns `None` when the adapter does not support `TIMESTAMP_QUERY`.
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue, timestamps_supported: bool) -> Option<Self> {
        if !timestamps_supported {
            return None;
        }
        let period_ns = queue.get_timestamp_period() as f64;
        if !(period_ns.is_finite() && period_ns > 0.0) {
            return None;
        }
        let mut slots = Vec::with_capacity(RING_SLOTS);
        for i in 0..RING_SLOTS {
            let main_qs = device.create_query_set(&wgpu::QuerySetDescriptor {
                label: Some(&format!("perf-live-ts-{i}")),
                ty: wgpu::QueryType::Timestamp,
                count: MAIN_Q,
            });
            let light_qs = device.create_query_set(&wgpu::QuerySetDescriptor {
                label: Some(&format!("perf-live-lx-ts-{i}")),
                ty: wgpu::QueryType::Timestamp,
                count: LIGHT_Q,
            });
            let resolve_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(&format!("perf-live-ts-resolve-{i}")),
                size: SLOT_BUF_BYTES,
                usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            });
            let read_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(&format!("perf-live-ts-read-{i}")),
                size: SLOT_BUF_BYTES,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            slots.push(TimerSlot {
                main_qs,
                light_qs,
                resolve_buf,
                read_buf,
                state: Arc::new(AtomicU8::new(STATE_FREE)),
                frame_id: 0,
            });
        }
        Some(Self { slots, period_ns, active: None, skipped_frames: 0 })
    }

    /// Acquire a free query-set slot for this frame. Never blocks.
    pub fn begin_frame(&mut self, renderer: &Renderer, frame_id: u64) -> Option<(&wgpu::QuerySet, u32)> {
        self.active = None;
        let idx = self.slots.iter().position(|s| s.state.load(Ordering::Acquire) == STATE_FREE);
        let Some(i) = idx else {
            self.skipped_frames += 1;
            renderer.set_lighting_timestamps(None);
            return None;
        };
        self.slots[i].frame_id = frame_id;
        self.slots[i].state.store(STATE_ENCODED, Ordering::Release);
        renderer.set_lighting_timestamps(Some((self.slots[i].light_qs.clone(), 0)));
        self.active = Some(i);
        Some((&self.slots[i].main_qs, 0))
    }

    /// Resolve and copy the active slot's timestamps into its staging readback buffer.
    pub fn resolve_into(&mut self, enc: &mut wgpu::CommandEncoder, renderer: &Renderer) {
        renderer.set_lighting_timestamps(None);
        let Some(i) = self.active else {
            return;
        };
        let slot = &self.slots[i];
        enc.resolve_query_set(&slot.main_qs, 0..MAIN_Q, &slot.resolve_buf, 0);
        enc.resolve_query_set(&slot.light_qs, 0..LIGHT_Q, &slot.resolve_buf, LIGHT_RESOLVE_OFFSET);
        enc.copy_buffer_to_buffer(&slot.resolve_buf, 0, &slot.read_buf, 0, SLOT_BUF_BYTES);
    }

    /// Arm asynchronous map after the frame's command buffer has been submitted.
    pub fn after_submit(&mut self) {
        let Some(i) = self.active.take() else {
            return;
        };
        let slot = &self.slots[i];
        slot.state.store(STATE_MAPPING, Ordering::Release);
        let flag = slot.state.clone();
        slot.read_buf.slice(..).map_async(wgpu::MapMode::Read, move |res| {
            flag.store(if res.is_ok() { STATE_READY } else { STATE_FAILED }, Ordering::Release);
        });
    }

    /// Poll non-blockingly and return any newly completed GPU frame samples.
    pub fn poll(&mut self, device: &wgpu::Device) -> Vec<GpuFrameSample> {
        let _ = device.poll(wgpu::PollType::Poll);
        let period_ns = self.period_ns;
        let mut out = Vec::new();
        for slot in &mut self.slots {
            match slot.state.load(Ordering::Acquire) {
                STATE_READY => {
                    if let Ok(view) = slot.read_buf.slice(..).get_mapped_range() {
                        let main_u64: &[u64] = bytemuck::cast_slice(&view[..(MAIN_Q as usize * 8)]);
                        let lx_start = LIGHT_RESOLVE_OFFSET as usize;
                        let lx_u64: &[u64] = bytemuck::cast_slice(&view[lx_start..lx_start + LIGHT_BYTES as usize]);
                        if let Some(sample) = Self::decode(period_ns, slot.frame_id, main_u64, lx_u64) {
                            out.push(sample);
                        }
                    }
                    slot.read_buf.unmap();
                    slot.state.store(STATE_FREE, Ordering::Release);
                }
                STATE_FAILED => {
                    slot.state.store(STATE_FREE, Ordering::Release);
                }
                _ => {}
            }
        }
        out.sort_by_key(|s| s.frame_id);
        out
    }

    fn decode(period_ns: f64, frame_id: u64, ts: &[u64], lx: &[u64]) -> Option<GpuFrameSample> {
        let ms = |a: u64, b: u64| {
            let d = b.wrapping_sub(a) as i64;
            if d > 0 { d as f64 * period_ns / 1e6 } else { 0.0 }
        };
        let post_end = ts[(look::Q_POST + 1) as usize];
        let start = ts[0];
        let total_ms = if post_end >= start { ms(start, post_end) } else { return None };
        // Guard against garbled Metal timestamps (> 10 s single frame).
        if !total_ms.is_finite() || total_ms > 10_000.0 {
            return None;
        }
        let mut serial_ms = [0.0f64; SERIAL_PASSES.len()];
        let mut direct_ms = [0.0f64; SERIAL_PASSES.len()];
        let mut prev = start;
        let mut serial_sum = 0.0;
        for (k, &(_, q)) in SERIAL_PASSES.iter().enumerate() {
            let b = ts[q as usize];
            let e = ts[q as usize + 1];
            direct_ms[k] = ms(b, e).min(10_000.0);
            let s = ms(prev, e).min(10_000.0);
            serial_ms[k] = s;
            serial_sum += s;
            prev = prev.max(e);
        }
        let mut lighting_ms = [0.0f64; lighting::PASSES.len()];
        for (k, &(_, q)) in lighting::PASSES.iter().enumerate() {
            let b = lx[q as usize];
            let e = lx[q as usize + 1];
            lighting_ms[k] = ms(b, e).min(10_000.0);
        }
        Some(GpuFrameSample {
            frame_id,
            total_ms,
            serial_sum_ms: serial_sum,
            gap_ms: (total_ms - serial_sum).max(0.0),
            serial_ms,
            direct_ms,
            lighting_ms,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tag_mask_parses_single_multiple_and_all() {
        assert_eq!(Tag::parse_mask("all"), Tag::ALL_BITS);
        assert_eq!(Tag::parse_mask("*"), Tag::ALL_BITS);
        assert_eq!(Tag::parse_mask("off"), 0);
        assert_eq!(Tag::parse_mask("gpu"), Tag::Gpu as u32);
        assert_eq!(
            Tag::parse_mask("GPU, hitch, sync, shader"),
            (Tag::Gpu as u32) | (Tag::Hitch as u32) | (Tag::Sync as u32) | (Tag::Shader as u32)
        );
    }

    #[test]
    fn shader_metrics_counts_flags_privates_varyings_and_look_light_calls() {
        let sample = r#"
const SF_HOUSE: bool = true;
const SF_TUNNELS: bool = true;
const SF_RT_GI: bool = false;
var<private> room_radiance: vec3<f32>;
var<private> oak_coated: bool;
struct VOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) world: vec3<f32>,
    @location(8) house_z: f32,
};
fn look_light(a: f32) -> vec4<f32> { return vec4<f32>(a); }
fn tunnel_mouth() -> vec4<f32> { return look_light(1.0); }
fn shade() -> vec4<f32> {
    // look_light(0.0);
    if (true) { return look_light(2.0); }
    return look_light(3.0);
}
"#;
        let m = ShaderMetrics::analyze(sample);
        assert_eq!(m.sf_true, 2);
        assert_eq!(m.sf_false, 1);
        assert_eq!(m.private_vars, 2);
        assert_eq!(m.vout_locations, 2);
        assert_eq!(m.look_light_calls, 3);
    }

    #[test]
    fn resolve_buffer_layout_respects_256_byte_alignment() {
        assert_eq!(LIGHT_RESOLVE_OFFSET % QUERY_RESOLVE_ALIGN, 0);
        assert_eq!(SLOT_BUF_BYTES % QUERY_RESOLVE_ALIGN, 0);
        assert!(LIGHT_RESOLVE_OFFSET >= MAIN_BYTES);
        assert!(SLOT_BUF_BYTES >= LIGHT_RESOLVE_OFFSET + LIGHT_BYTES);
    }

    #[test]
    fn decode_and_format_top_cover_all_serial_and_lighting_passes() {
        let period_ns = 1_000.0; // 1 us per tick -> 100 ticks = 0.1 ms
        let mut ts = vec![0u64; MAIN_Q as usize];
        let mut cursor = 10_000u64;
        for (k, &(_, q)) in SERIAL_PASSES.iter().enumerate() {
            let dur = (k as u64 + 1) * 100;
            ts[q as usize] = cursor;
            cursor += dur;
            ts[q as usize + 1] = cursor;
        }
        let mut lx = vec![0u64; LIGHT_Q as usize];
        let mut lx_cursor = 50_000u64;
        for (k, &(_, q)) in lighting::PASSES.iter().enumerate() {
            let dur = (k as u64 + 1) * 100;
            lx[q as usize] = lx_cursor;
            lx_cursor += dur;
            lx[q as usize + 1] = lx_cursor;
        }

        let sample = LiveGpuTimer::decode(period_ns, 42, &ts, &lx)
            .expect("synthetic timestamps should decode");
        assert_eq!(sample.frame_id, 42);
        assert_eq!(sample.serial_ms.len(), SERIAL_PASSES.len());
        assert_eq!(sample.direct_ms.len(), SERIAL_PASSES.len());
        assert_eq!(sample.lighting_ms.len(), lighting::PASSES.len());

        let mut expected_total = 0.0;
        for k in 0..SERIAL_PASSES.len() {
            let expected = (k + 1) as f64 * 0.1;
            expected_total += expected;
            assert!((sample.direct_ms[k] - expected).abs() < 1e-6, "serial pass {k} direct_ms");
            assert!((sample.serial_ms[k] - expected).abs() < 1e-6, "serial pass {k} serial_ms");
        }
        assert!((sample.total_ms - expected_total).abs() < 1e-6);
        assert!((sample.serial_sum_ms - expected_total).abs() < 1e-6);
        assert!(sample.gap_ms < 1e-6);

        for k in 0..lighting::PASSES.len() {
            let expected = (k + 1) as f64 * 0.1;
            assert!(
                (sample.lighting_ms[k] - expected).abs() < 1e-6,
                "lighting pass {k} ({})",
                lighting::PASSES[k].0
            );
        }

        let top = sample.format_top(8);
        assert!(top.contains(SERIAL_PASSES.last().unwrap().0), "top missing heaviest serial pass: {top}");
        assert!(top.contains("| lx:"), "top missing lighting breakdown: {top}");
        assert!(
            top.contains(lighting::PASSES.last().unwrap().0),
            "top missing heaviest lighting pass: {top}"
        );
    }
}
