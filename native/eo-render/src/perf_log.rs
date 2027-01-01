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
//! - `[PERF:SLOW]`   — one JSON record for a slow place (`--slow-spots`, `slow_spots`)
//! - `[PERF:SYNC]`   — synchronous CPU→GPU `device.poll(Wait)` stalls (`counted`, `scene_meter`)

use std::fs::{File, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU8, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Instant;

use crate::{Q_LATE_DRAW, Q_LIQUID_SIM, Q_OCCLUSION, Q_PROBE, Q_SCENE_METER, Q_WATER, Q_WATER_FFT, Q_WATER_PPR, Q_WIRE_OVERLAY, QUERIES_PER_FRAME, Renderer, lighting, look, pass_stamps, sky};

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
    Slow   = 1 << 8,
}

impl Tag {
    pub const ALL_BITS: u32 = (1 << 9) - 1;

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
            Tag::Slow => "SLOW",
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
                "slow" => mask |= Tag::Slow as u32,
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

/// One tag on or off while the game runs; the others stay as they are.
pub fn set_tag(tag: Tag, on: bool) {
    if on {
        TAG_MASK.fetch_or(tag as u32, Ordering::Relaxed);
    } else {
        TAG_MASK.fetch_and(!(tag as u32), Ordering::Relaxed);
    }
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

/// A log destination before the application applies command line overrides.
/// Resolving it never creates a file or starts a logger.
#[derive(Default, Debug, PartialEq, Eq)]
pub struct LogOutput {
    pub enabled: bool,
    pub path: Option<PathBuf>,
}

impl LogOutput {
    pub fn from_env(key: &str) -> Self {
        Self::from_value(&std::env::var(key).unwrap_or_default())
    }

    fn from_value(value: &str) -> Self {
        let value = value.trim();
        match value.to_ascii_lowercase().as_str() {
            "" | "0" | "false" | "off" | "no" => Self::default(),
            "1" | "true" | "on" | "yes" | "stderr" => Self { enabled: true, path: None },
            _ => Self { enabled: true, path: Some(PathBuf::from(value)) },
        }
    }
}

#[test]
fn log_destinations_preserve_case_and_resolve_before_opening_a_sink() {
    for value in ["", "  ", "0", "FALSE", "Off", "no"] {
        assert_eq!(LogOutput::from_value(value), LogOutput::default());
    }
    for value in ["1", "TRUE", "on", "yes", " stderr "] {
        assert_eq!(LogOutput::from_value(value), LogOutput { enabled: true, path: None });
    }
    let value = LogOutput::from_value(" Draft/StageOne.log ");
    assert!(value.enabled);
    assert_eq!(value.path.as_deref(), Some(Path::new("Draft/StageOne.log")));
}

/// Initialize from `EO_PERF_LOG`, `EO_PERF_TAGS`, `EO_PERF_HITCH_MS`, `EO_PERF_INTERVAL_MS`.
///
/// `EO_PERF_LOG` values:
/// - unset / `0` / `false` / `off`: disabled
/// - `1` / `true` / `on` / `stderr`: enabled to stderr
/// - any other non-empty string: enabled and appended to that file path (plus stderr)
pub fn init_from_env() {
    let output = crate::perf_log::LogOutput::from_env("EO_PERF_LOG");
    if !output.enabled {
        return;
    }
    let tags = std::env::var("EO_PERF_TAGS").ok();
    let hitch_ms = std::env::var("EO_PERF_HITCH_MS").ok().and_then(|s| s.parse::<f64>().ok());
    let interval = std::env::var("EO_PERF_INTERVAL_MS").ok().and_then(|s| s.parse::<u64>().ok());
    configure(true, output.path.as_deref(), tags.as_deref(), hitch_ms, interval);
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
pub fn log_pipeline_build(label: &str, kind: &str, build_ms: f64, queued_ms: f64, worker: bool, ok: bool, reused: bool) {
    if !tag_on(Tag::Shader) {
        return;
    }
    let thread = std::thread::current();
    emit(
        Tag::Shader,
        &format!(
            "build pipeline={label} kind={kind} build_ms={build_ms:.1} queued_ms={queued_ms:.1} on={} thread={} ok={ok} reused={reused}",
            if worker { "worker" } else { "creator" },
            thread.name().unwrap_or("?")
        ),
    );
}

// ---------------------------------------------------------------------------
// Non-blocking live GPU timestamp ring (`[PERF:GPU]`)
// ---------------------------------------------------------------------------

const LUMEN_N: usize = lighting::LUMEN_PASSES.len();
type LumenCounts = [u64; LUMEN_N];

// Snapshot actual dispatch counts at either end of the same encoder frame.
// Do not infer valid measurements from flags or from nonzero query memory.
fn lumen_counts(r: &Renderer) -> LumenCounts {
    // Each gather encodes trace and integrate together. Attached radiosity
    // runs once per card capture. Cache update and revalidation are independent.
    let probes = r.rt_gi().map_or(0, |g| g.stats().screen_probe_frames);
    let cards = r.rt_scene().and_then(|s| s.lumen_surface_cache_frames()).unwrap_or(0);
    let hzb = r.lumen_hzb_frames();
    let reflections = r.rt_reflect().map_or(0, |p| p.stats().lumen_reflection_frames);
    let radiosity = if r.rt_scene().is_some_and(|s| s.lumen_radiosity_active()) { cards } else { 0 };
    let (updates, checks) = r.radiance_cache().filter(|c| c.lumen_radiance_cache_active())
        .map_or((0, 0), |c| c.lumen_query_frames());
    [probes, probes, cards, hzb, reflections, radiosity, updates, checks]
}

fn lumen_tick_mask(before: LumenCounts, after: LumenCounts) -> [bool; LUMEN_N] {
    std::array::from_fn(|i| after[i] > before[i])
}

use crate::city_probe;
const MAIN_Q: u32 = QUERIES_PER_FRAME;
const LIGHT_Q: u32 = lighting::QUERIES_PER_FRAME;
const MAX_LIGHT_Q: u32 = LIGHT_Q + lighting::LUMEN_QUERY_COUNT;
const QUERY_RESOLVE_ALIGN: u64 = wgpu::QUERY_RESOLVE_BUFFER_ALIGNMENT;
const MAIN_BYTES: u64 = MAIN_Q as u64 * 8;
const LIGHT_BYTES: u64 = MAX_LIGHT_Q as u64 * 8;
/// `wgpu::QUERY_RESOLVE_BUFFER_ALIGNMENT` is 256 bytes; round up from `MAIN_BYTES` and `LIGHT_BYTES`.
const LIGHT_RESOLVE_OFFSET: u64 = MAIN_BYTES.div_ceil(QUERY_RESOLVE_ALIGN) * QUERY_RESOLVE_ALIGN;
const PASS_RESOLVE_OFFSET: u64 =
    LIGHT_RESOLVE_OFFSET + LIGHT_BYTES.div_ceil(QUERY_RESOLVE_ALIGN) * QUERY_RESOLVE_ALIGN;
const PASS_BYTES: u64 = pass_stamps::QUERIES as u64 * 8;
const SLOT_BUF_BYTES: u64 =
    PASS_RESOLVE_OFFSET + PASS_BYTES.div_ceil(QUERY_RESOLVE_ALIGN) * QUERY_RESOLVE_ALIGN;
// The optional inner city endpoints fit before the existing aligned lighting data.
const _: () = assert!(city_probe::MAX_Q as u64 * 8 <= LIGHT_RESOLVE_OFFSET);
const RING_SLOTS: usize = 8;

const STATE_FREE: u8 = 0;
const STATE_ENCODED: u8 = 1;
const STATE_SUBMITTED: u8 = 2;
const STATE_GPU_DONE: u8 = 3;
const STATE_RESOLVING: u8 = 4;
const STATE_MAPPING: u8 = 5;
const STATE_READY: u8 = 6;
const STATE_FAILED: u8 = 7;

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

const MAX_FRAME_MS: f64 = 10_000.0;
// Allow small negative overlap before the cull timestamp, as the legacy timer does.
const MIN_OVERLAP_MS: f64 = -1.0;

fn timeline_anchor(ts: &[u64]) -> Option<(u64, f64)> {
    if ts[0] != 0 {
        Some((ts[0], MIN_OVERLAP_MS))
    } else {
        let first = SERIAL_PASSES
            .iter()
            .flat_map(|&(_, q)| [ts[q as usize], ts[q as usize + 1]])
            .filter(|&t| t != 0)
            .min()?;
        Some((first, 0.0))
    }
}

fn frame_detail_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    tag_on(Tag::Draws)
        && *ENABLED.get_or_init(|| {
            std::env::var("EO_LAB_FRAME_DETAIL").as_deref() == Ok("1")
                && std::env::var("EO_METAL_FRAME_TIMES").as_deref() == Ok("1")
        })
}

fn emit_frame_detail(report: serde_json::Value) {
    // The matching metal_frame receipt uses this same uncapped sink and frame ID.
    emit(Tag::Draws, &format!("gpu_frame_detail {report}"));
}

fn frame_detail_miss(frame_id: u64, status: &str) {
    if frame_detail_enabled() {
        emit_frame_detail(serde_json::json!({"frame": frame_id, "status": status}));
    }
}

fn detail_endpoint(
    tick: Option<u64>,
    anchor: Option<(u64, f64)>,
    period_ns: f64,
) -> (Option<f64>, &'static str) {
    let Some(tick) = tick else { return (None, "unresolved") };
    if tick == 0 {
        // poll() already rejected zero and unchanged samples from previous use of this slot.
        return (None, "missing_or_stale");
    }
    let Some((anchor, min_ms)) = anchor else { return (None, "no_anchor") };
    let ms = (tick.wrapping_sub(anchor) as i64) as f64 * period_ns / 1e6;
    if !ms.is_finite() || !(min_ms..=MAX_FRAME_MS).contains(&ms) {
        return (None, "outside_frame");
    }
    (Some(ms), "measured")
}

fn detail_range(
    ts: &[u64],
    q: u32,
    anchor: Option<(u64, f64)>,
    period_ns: f64,
    unavailable: Option<&'static str>,
) -> serde_json::Value {
    use serde_json::json;
    if let Some(reason) = unavailable {
        return json!({"begin_ms": null, "end_ms": null, "duration_ms": null,
            "begin_status": reason, "end_status": reason, "status": reason});
    }
    let (begin, begin_status) = detail_endpoint(ts.get(q as usize).copied(), anchor, period_ns);
    let (end, end_status) = detail_endpoint(ts.get(q as usize + 1).copied(), anchor, period_ns);
    let (duration, status) = match (begin, end) {
        (Some(_), Some(_)) => {
            // Compute the duration from ticks using the legacy timer's direct-span convention.
            let ticks = ts[q as usize + 1].wrapping_sub(ts[q as usize]) as i64;
            if ticks >= 0 {
                (Some(ticks as f64 * period_ns / 1e6), "measured")
            } else {
                (None, "reversed")
            }
        }
        _ => (None, "invalid_endpoint"),
    };
    json!({"begin_ms": begin, "end_ms": end, "duration_ms": duration,
        "begin_status": begin_status, "end_status": end_status, "status": status})
}

/// Describe the already-resolved and stale-filtered query pairs, all on the same clock.
/// The signed gaps are endpoint differences, and may be negative because passes overlap.
fn frame_detail(
    period_ns: f64,
    frame_id: u64,
    last_begin: u64,
    ts: &[u64],
    lx: &[u64],
    probes: Option<[bool; LUMEN_N]>,
    legacy: Option<&GpuFrameSample>,
) -> serde_json::Value {
    use serde_json::{Map, Value, json};
    let anchor = timeline_anchor(ts);
    let ranges = |passes: &[(&str, u32)], times: &[u64]| -> Map<String, Value> {
        passes.iter().map(|&(name, q)| {
            (name.to_owned(), detail_range(times, q, anchor, period_ns, None))
        }).collect()
    };
    let main = ranges(&SERIAL_PASSES, ts);
    let lighting = ranges(&lighting::PASSES, lx);
    let lumen: Map<String, Value> = lighting::LUMEN_PASSES.iter().map(|&(name, q)| {
        let unavailable = match probes {
            None => Some("not_enabled"),
            Some(mask) if !mask[(q / 2) as usize] => Some("not_dispatched"),
            _ => None,
        };
        (name.to_owned(), detail_range(lx, LIGHT_Q + q, anchor, period_ns, unavailable))
    }).collect();
    let gap = |from: Option<&Value>, to: Option<&Value>| -> Option<f64> {
        let from = from?;
        let to = to?;
        from["duration_ms"].as_f64()?;
        to["duration_ms"].as_f64()?;
        Some(to["begin_ms"].as_f64()? - from["end_ms"].as_f64()?)
    };
    let mut gaps = Map::new();
    for pair in SERIAL_PASSES.windows(2) {
        let (from, to) = (pair[0].0, pair[1].0);
        gaps.insert(format!("{from}_end_to_{to}_begin"), json!(gap(main.get(from), main.get(to))));
    }
    // This interval contains the optional scene copy and PPR work (and may overlap).
    // Keep it as a signed gap, as in the bench's FFT-to-draw boundary calculation.
    gaps.insert("water_fft_end_to_water_and_glass_begin".into(),
        json!(gap(main.get("water_fft"), main.get("water_and_glass"))));
    gaps.insert("late_city_end_to_city_rest_begin".into(),
        json!(gap(main.get("late_city"), lighting.get("city_rest"))));
    gaps.insert("city_rest_end_to_water_fft_begin".into(),
        json!(gap(lighting.get("city_rest"), main.get("water_fft"))));
    let anchor_source = anchor.map(|_| if ts[0] != 0 { "cull_begin" } else { "earliest_main" });
    json!({
        "frame": frame_id, "readback_after_frame_begin": last_begin, "status": "resolved",
        "legacy_valid": legacy.is_some(), "legacy_total_ms": legacy.map(|s| s.total_ms),
        "legacy_serial_sum_ms": legacy.map(|s| s.serial_sum_ms), "legacy_gap_ms": legacy.map(|s| s.gap_ms),
        "anchor_ticks": anchor.map(|(tick, _)| tick),
        "anchor_source": anchor_source, "timestamp_period_ns": period_ns,
        "main": main, "lighting": lighting, "lumen": lumen, "gaps_ms": gaps
    })
}

/// (`gpu_frame_detail`'s `passes`) The passes that took a pair from `pass_stamps`, in the order
/// they began, on the same clock as the other ranges.
fn pass_detail(period_ns: f64, ts: &[u64], taken: &pass_stamps::Taken, ticks: &[u64]) -> serde_json::Value {
    let anchor = timeline_anchor(ts);
    taken.names.iter().enumerate().map(|(i, name)| {
        let mut row = detail_range(ticks, i as u32 * 2, anchor, period_ns, None);
        row["pass"] = (*name).into();
        row
    }).collect()
}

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
    /// Optional Lumen query pairs, reserved only by the requested live path.
    pub lumen_ms: [Option<f64>; lighting::LUMEN_PASSES.len()],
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
        lpairs.extend(lighting::LUMEN_PASSES.iter().zip(self.lumen_ms)
            .filter_map(|((name, _), ms)| ms.map(|v| (*name, v))));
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
    resolve_buf: wgpu::Buffer,
    read_buf: wgpu::Buffer,
    state: Arc<AtomicU8>,
    frame_id: u64,
    prev_main: [u64; city_probe::MAX_Q as usize],
    city: Option<city_probe::Frame>,
    light_count: u32,
    probes_before: Option<LumenCounts>,
    probes_written: [bool; LUMEN_N],
    prev_lx: [u64; MAX_LIGHT_Q as usize],
    passes: pass_stamps::Taken,
    prev_passes: [u64; pass_stamps::QUERIES as usize],
}

/// Non-blocking ring of GPU timestamp query sets for live interactive windows.
///
/// Each frame writes into a disjoint sub-range of two shared query sets
/// (`main_qs` and `light_qs`, keeping Metal's scarce `MTLCounterSampleBuffer`
/// count at 2 instead of `2 * RING_SLOTS`). Resolving a slot's timestamps
/// (`resolve_query_set` + `copy_buffer_to_buffer`) is deferred to a subsequent
/// frame's command buffer *after* `queue.on_submitted_work_done` confirms that
/// the frame's own command buffer finished executing on the GPU — on Apple
/// Metal, encoding `resolveCounters` in the same (or immediately following
/// in-flight) command buffer races ahead of the final `post` render pass and
/// reads back 0 or stale counter samples from the slot's prior reuse.
pub struct LiveGpuTimer {
    device: wgpu::Device,
    queue: wgpu::Queue,
    main_qs: wgpu::QuerySet,
    main_stride: u32,
    last_begin: u64,
    light_qs: wgpu::QuerySet,
    light_stride: u32,
    probe_queries: u32,
    pass_queries: u32,
    slots: Vec<TimerSlot>,
    period_ns: f64,
    active: Option<usize>,
    pending_maps: Vec<usize>,
    next_slot: usize,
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
        let main_stride = if city_probe::enabled() { city_probe::MAX_Q } else { MAIN_Q };
        let main_qs = device.create_query_set(&wgpu::QuerySetDescriptor {
            label: Some("perf-live-ts-main"),
            ty: wgpu::QueryType::Timestamp,
            count: main_stride * RING_SLOTS as u32,
        });
        let probe_queries = if crate::rt_gi::lumen_screen_probes_enabled()
            || crate::rt_gi::lumen_surface_cache_enabled()
            || crate::rt_gi::lumen_screen_trace_enabled()
            || crate::rt_reflect::lumen_reflections_enabled()
            || crate::radiance_cache::lumen_radiance_cache_enabled()
        {
            lighting::LUMEN_QUERY_COUNT
        } else {
            0
        };
        // Read by the frame detail only: no other timer pays for them.
        let pass_queries = if frame_detail_enabled() { pass_stamps::QUERIES } else { 0 };
        let light_stride = LIGHT_Q + probe_queries + pass_queries;
        let light_qs = device.create_query_set(&wgpu::QuerySetDescriptor {
            label: Some("perf-live-ts-lx"),
            ty: wgpu::QueryType::Timestamp,
            count: light_stride * RING_SLOTS as u32,
        });
        let mut slots = Vec::with_capacity(RING_SLOTS);
        for i in 0..RING_SLOTS {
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
                resolve_buf,
                read_buf,
                state: Arc::new(AtomicU8::new(STATE_FREE)),
                frame_id: 0,
                prev_main: [0u64; city_probe::MAX_Q as usize],
                city: None,
                light_count: LIGHT_Q,
                probes_before: None,
                probes_written: [false; LUMEN_N],
                prev_lx: [0u64; MAX_LIGHT_Q as usize],
                passes: Default::default(),
                prev_passes: [0u64; pass_stamps::QUERIES as usize],
            });
        }
        Some(Self {
            device: device.clone(),
            queue: queue.clone(),
            main_qs,
            main_stride,
            last_begin: 0,
            light_qs,
            light_stride,
            probe_queries,
            pass_queries,
            slots,
            period_ns,
            active: None,
            pending_maps: Vec::with_capacity(RING_SLOTS),
            next_slot: 0,
            skipped_frames: 0,
        })
    }

    /// Acquire a free query-set slot for this frame. Never blocks.
    pub fn begin_frame(&mut self, renderer: &Renderer, frame_id: u64) -> Option<(&wgpu::QuerySet, u32)> {
        self.last_begin = frame_id;
        let _ = pass_stamps::take(); // an abandoned frame's
        // Recover cleanly if a previous frame abandoned its command encoder before `after_submit`.
        if let Some(prev) = self.active.take() {
            if self.slots[prev].state.compare_exchange(
                STATE_ENCODED,
                STATE_FREE,
                Ordering::AcqRel,
                Ordering::Acquire,
            ).is_ok() {
                frame_detail_miss(self.slots[prev].frame_id, "abandoned");
            }
        }
        for prev in self.pending_maps.drain(..) {
            let _ = self.slots[prev].state.compare_exchange(
                STATE_RESOLVING,
                STATE_GPU_DONE,
                Ordering::AcqRel,
                Ordering::Acquire,
            );
        }

        let n = self.slots.len();
        let idx = (0..n)
            .map(|off| (self.next_slot + off) % n)
            .find(|&i| self.slots[i].state.load(Ordering::Acquire) == STATE_FREE);
        let Some(i) = idx else {
            if self.main_stride > MAIN_Q {
                eprintln!("[CITY_PROBE_MISS] frame={frame_id} reason=no_slot");
            }
            self.skipped_frames += 1;
            frame_detail_miss(frame_id, "no_slot");
            renderer.set_lighting_timestamps(None);
            return None;
        };
        self.next_slot = (i + 1) % n;
        self.slots[i].frame_id = frame_id;
        self.slots[i].state.store(STATE_ENCODED, Ordering::Release);
        let base = i as u32 * self.light_stride;
        let slot = &mut self.slots[i];
        slot.probes_before = (self.probe_queries > 0).then(|| lumen_counts(renderer));
        slot.probes_written = [false; LUMEN_N];
        renderer.lighting_ts.set_live(self.light_qs.clone(), base, slot.probes_before.is_some());
        slot.light_count = LIGHT_Q;
        if self.pass_queries > 0 {
            pass_stamps::arm(self.light_qs.clone(), base + LIGHT_Q + self.probe_queries);
        }
        self.active = Some(i);
        let main_base = i as u32 * self.main_stride;
        if self.main_stride > MAIN_Q {
            city_probe::arm(renderer, &self.main_qs, main_base, frame_id);
        }
        Some((&self.main_qs, main_base))
    }

    /// Resolve and copy any previously completed (`STATE_GPU_DONE`) slots into
    /// their staging readback buffers.
    ///
    /// Never resolves the currently encoding slot (`self.active`); that slot is
    /// only resolved on a later frame after `queue.on_submitted_work_done`
    /// confirms its command buffer has finished on the GPU.
    pub fn resolve_into(&mut self, enc: &mut wgpu::CommandEncoder, renderer: &Renderer) {
        renderer.set_lighting_timestamps(None);
        // Store submission evidence alongside the slot before asynchronous readback.
        if let Some(i) = self.active {
            let slot = &mut self.slots[i];
            slot.passes = pass_stamps::take();
            if self.main_stride > MAIN_Q {
                slot.city = city_probe::take(renderer, &self.main_qs, i as u32 * self.main_stride, slot.frame_id);
                if slot.city.is_none() && renderer.planet.is_none() {
                    eprintln!("[CITY_PROBE_MISS] frame={} reason=ineligible", slot.frame_id);
                }
            }
            if let Some(before) = slot.probes_before {
                slot.probes_written = lumen_tick_mask(before, lumen_counts(renderer));
                if slot.probes_written.contains(&true) {
                    slot.light_count = LIGHT_Q + self.probe_queries;
                    // Resolve requires initialized slots before any later measurement.
                    // Keep these holes null even when both timestamps resolve.
                    let ts = Some((&self.light_qs, i as u32 * self.light_stride + LIGHT_Q));
                    for ((name, q), active) in lighting::LUMEN_PASSES.into_iter().zip(slot.probes_written) {
                        if !active { lighting::empty_span(enc, ts, q, name); }
                    }
                }
            }
        }
        // Pump any `on_submitted_work_done` callbacks that fired while this frame
        // was waiting on swapchain acquisition or encoding on the CPU.
        let _ = self.device.poll(wgpu::PollType::Poll);
        for (i, slot) in self.slots.iter().enumerate() {
            if slot.state.load(Ordering::Acquire) != STATE_GPU_DONE {
                continue;
            }
            let main_base = i as u32 * self.main_stride;
            let count = slot.city.as_ref().map_or(MAIN_Q, city_probe::Frame::count);
            let light_base = i as u32 * self.light_stride;
            enc.resolve_query_set(&self.main_qs, main_base..main_base + count, &slot.resolve_buf, 0);
            enc.resolve_query_set(
                &self.light_qs,
                light_base..light_base + slot.light_count,
                &slot.resolve_buf,
                LIGHT_RESOLVE_OFFSET,
            );
            if slot.passes.count() > 0 {
                let first = light_base + LIGHT_Q + self.probe_queries;
                enc.resolve_query_set(&self.light_qs, first..first + slot.passes.count(), &slot.resolve_buf, PASS_RESOLVE_OFFSET);
            }
            enc.copy_buffer_to_buffer(&slot.resolve_buf, 0, &slot.read_buf, 0, SLOT_BUF_BYTES);
            slot.state.store(STATE_RESOLVING, Ordering::Release);
            self.pending_maps.push(i);
        }
    }

    /// Arm GPU-completion tracking for this frame's timestamp slot and async
    /// readback mapping for any completed slots resolved into this frame's
    /// command buffer. Call immediately after submitting the command buffer.
    pub fn after_submit(&mut self) {
        if let Some(i) = self.active.take() {
            let slot = &self.slots[i];
            slot.state.store(STATE_SUBMITTED, Ordering::Release);
            let flag = slot.state.clone();
            self.queue.on_submitted_work_done(move || {
                flag.store(STATE_GPU_DONE, Ordering::Release);
            });
        }
        for i in self.pending_maps.drain(..) {
            let slot = &self.slots[i];
            slot.state.store(STATE_MAPPING, Ordering::Release);
            let flag = slot.state.clone();
            slot.read_buf.slice(..).map_async(wgpu::MapMode::Read, move |res| {
                flag.store(if res.is_ok() { STATE_READY } else { STATE_FAILED }, Ordering::Release);
            });
        }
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
                        let count = slot.city.as_ref().map_or(MAIN_Q, city_probe::Frame::count) as usize;
                        let raw_main: &[u64] = bytemuck::cast_slice(&view[..count * 8]);
                        let lx_start = LIGHT_RESOLVE_OFFSET as usize;
                        let raw_lx: &[u64] = bytemuck::cast_slice(&view[lx_start..lx_start + slot.light_count as usize * 8]);
                        // Metal does not clear MTLCounterSampleBuffer entries between
                        // reuses; any query whose value is unchanged from the slot's
                        // prior frame was not written this frame.
                        let mut clean_main = [0u64; city_probe::MAX_Q as usize];
                        for j in 0..count {
                            let v = raw_main[j];
                            if v != 0 && v != slot.prev_main[j] {
                                clean_main[j] = v;
                            }
                        }
                        let mut clean_lx = [0u64; MAX_LIGHT_Q as usize];
                        for j in 0..raw_lx.len() {
                            let v = raw_lx[j];
                            if v != 0 && v != slot.prev_lx[j] {
                                clean_lx[j] = v;
                            }
                        }
                        let taken = slot.passes.count() as usize;
                        let pass_start = PASS_RESOLVE_OFFSET as usize;
                        let raw_passes: &[u64] = bytemuck::cast_slice(&view[pass_start..pass_start + taken * 8]);
                        let clean_passes: Vec<u64> = raw_passes.iter().zip(&slot.prev_passes)
                            .map(|(&v, &prev)| if v == prev { 0 } else { v })
                            .collect();
                        slot.prev_passes[..taken].copy_from_slice(raw_passes);
                        slot.prev_main[..count].copy_from_slice(raw_main);
                        if let Some(city) = slot.city.take() {
                            city.report(&clean_main[..count], period_ns, self.last_begin);
                        }
                        slot.prev_lx[..raw_lx.len()].copy_from_slice(raw_lx);
                        let probes = slot.probes_before.is_some() && slot.light_count > LIGHT_Q;
                        let ts = &clean_main[..MAIN_Q as usize];
                        let lx = &clean_lx[..raw_lx.len()];
                        let sample = Self::decode_ranges(period_ns, slot.frame_id, ts, lx, probes.then_some(slot.probes_written));
                        if frame_detail_enabled() {
                            let mut detail = frame_detail(period_ns, slot.frame_id, self.last_begin, ts, lx,
                                slot.probes_before.is_some().then_some(slot.probes_written), sample.as_ref());
                            detail["passes"] = pass_detail(period_ns, ts, &slot.passes, &clean_passes);
                            detail["passes_left_out"] = slot.passes.left_out.into();
                            emit_frame_detail(detail);
                        }
                        if let Some(sample) = sample {
                            out.push(sample);
                        }
                    } else {
                        frame_detail_miss(slot.frame_id, "timer_range");
                        if slot.city.take().is_some() {
                            eprintln!("[CITY_PROBE_MISS] frame={} reason=timer_range", slot.frame_id);
                        }
                    }
                    slot.read_buf.unmap();
                    slot.state.store(STATE_FREE, Ordering::Release);
                }
                STATE_FAILED => {
                    frame_detail_miss(slot.frame_id, "timer_map");
                    if slot.city.take().is_some() {
                        eprintln!("[CITY_PROBE_MISS] frame={} reason=timer_map", slot.frame_id);
                    }
                    slot.state.store(STATE_FREE, Ordering::Release);
                }
                _ => {}
            }
        }
        out.sort_by_key(|s| s.frame_id);
        out
    }

    #[cfg(test)]
    fn decode(period_ns: f64, frame_id: u64, ts: &[u64], lx: &[u64]) -> Option<GpuFrameSample> {
        Self::decode_ranges(period_ns, frame_id, ts, lx, None)
    }

    fn decode_ranges(period_ns: f64, frame_id: u64, ts: &[u64], lx: &[u64], probes: Option<[bool; LUMEN_N]>) -> Option<GpuFrameSample> {
        let ms = |a: u64, b: u64| {
            let d = b.wrapping_sub(a) as i64;
            if d > 0 { d as f64 * period_ns / 1e6 } else { 0.0 }
        };
        let signed_ms = |a: u64, b: u64| b.wrapping_sub(a) as i64 as f64 * period_ns / 1e6;

        // Anchor the frame on ts[0] (cull begin); if ts[0] was unwritten (0), fall
        // back to the earliest non-zero pass timestamp in SERIAL_PASSES.
        let (anchor, min_delta_ms) = timeline_anchor(ts)?;
        let in_frame = |t: u64| -> bool {
            if t == 0 {
                return false;
            }
            let d = signed_ms(anchor, t);
            d.is_finite() && d >= min_delta_ms && d <= MAX_FRAME_MS
        };

        let mut start = anchor;
        for &(_, q) in &SERIAL_PASSES {
            for t in [ts[q as usize], ts[q as usize + 1]] {
                if in_frame(t) && (t.wrapping_sub(start) as i64) < 0 {
                    start = t;
                }
            }
        }

        let mut serial_ms = [0.0f64; SERIAL_PASSES.len()];
        let mut direct_ms = [0.0f64; SERIAL_PASSES.len()];
        let mut prev = start;
        let mut max_end = start;
        let mut serial_sum = 0.0;
        for (k, &(_, q)) in SERIAL_PASSES.iter().enumerate() {
            let b = ts[q as usize];
            let e = ts[q as usize + 1];
            if in_frame(b) && in_frame(e) && (e.wrapping_sub(b) as i64) >= 0 {
                direct_ms[k] = ms(b, e).min(MAX_FRAME_MS);
            }
            if in_frame(e) {
                let s = ms(prev, e).min(MAX_FRAME_MS);
                serial_ms[k] = s;
                serial_sum += s;
                if (e.wrapping_sub(prev) as i64) > 0 {
                    prev = e;
                }
                if (e.wrapping_sub(max_end) as i64) > 0 {
                    max_end = e;
                }
            }
        }

        let post_end = ts[(look::Q_POST + 1) as usize];
        let total_ms = if in_frame(post_end) && (post_end.wrapping_sub(start) as i64) > 0 {
            ms(start, post_end)
        } else if (max_end.wrapping_sub(start) as i64) > 0 {
            // If post_end was unwritten (0) or stale on Metal, fall back to the
            // measured span across all passes that produced valid timestamps.
            ms(start, max_end)
        } else {
            return None;
        };
        if !total_ms.is_finite() || total_ms <= 0.0 || total_ms > MAX_FRAME_MS {
            return None;
        }

        let mut lighting_ms = [0.0f64; lighting::PASSES.len()];
        for (k, &(_, q)) in lighting::PASSES.iter().enumerate() {
            let b = lx[q as usize];
            let e = lx[q as usize + 1];
            if in_frame(b) && in_frame(e) && (e.wrapping_sub(b) as i64) >= 0 {
                lighting_ms[k] = ms(b, e).min(MAX_FRAME_MS);
            }
        }
        let extra = &lx[LIGHT_Q as usize..];
        let measured = |q: u32| {
            let b = *extra.get(q as usize)?;
            let e = *extra.get(q as usize + 1)?;
            (in_frame(b) && in_frame(e) && (e.wrapping_sub(b) as i64) >= 0).then_some((b, e))
        };
        let lumen_ms = lighting::LUMEN_PASSES.map(|(_, q)| {
            if probes.is_some_and(|mask| mask[(q / 2) as usize]) { measured(q).map(|(b,e)| ms(b,e)) } else { None }
        });
        Some(GpuFrameSample {
            frame_id,
            total_ms,
            serial_sum_ms: serial_sum,
            gap_ms: (total_ms - serial_sum).max(0.0),
            serial_ms,
            direct_ms,
            lighting_ms,
            lumen_ms,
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
        assert!((MAIN_Q as usize * RING_SLOTS) <= wgpu::QUERY_SET_MAX_QUERIES as usize);
        assert!((LIGHT_Q as usize * RING_SLOTS) <= wgpu::QUERY_SET_MAX_QUERIES as usize);
        assert!(((MAX_LIGHT_Q + pass_stamps::QUERIES) as usize * RING_SLOTS) <= wgpu::QUERY_SET_MAX_QUERIES as usize);
        assert_eq!(PASS_RESOLVE_OFFSET % QUERY_RESOLVE_ALIGN, 0);
        assert!(PASS_RESOLVE_OFFSET >= LIGHT_RESOLVE_OFFSET + LIGHT_BYTES);
        assert!(SLOT_BUF_BYTES >= PASS_RESOLVE_OFFSET + PASS_BYTES);
        for (index, (_, q)) in lighting::LUMEN_PASSES.iter().enumerate() {
            assert_eq!(*q, index as u32 * 2);
            assert!(q + 1 < lighting::LUMEN_QUERY_COUNT);
        }
        for &(name, q) in &SERIAL_PASSES {
            assert!(q + 1 < MAIN_Q, "SERIAL_PASSES entry {name} ({q}) out of MAIN_Q ({MAIN_Q})");
        }
        for &(name, q) in &lighting::PASSES {
            assert!(q + 1 < LIGHT_Q, "lighting::PASSES entry {name} ({q}) out of LIGHT_Q ({LIGHT_Q})");
        }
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

    #[test]
    fn lumen_timing_requires_a_dispatch_and_two_fresh_endpoints() {
        let mut ts = vec![0u64; MAIN_Q as usize];
        ts[0] = 10_000;
        ts[(look::Q_POST + 1) as usize] = 15_000;
        let lx = vec![0u64; LIGHT_Q as usize];
        let ordinary = LiveGpuTimer::decode(1_000., 6, &ts, &lx).unwrap();
        assert_eq!(ordinary.total_ms, 5.);
        assert_eq!(ordinary.lumen_ms, [None; LUMEN_N]);
        let mut ranged = lx[..LIGHT_Q as usize].to_vec();
        ranged.extend([11_000, 11_500, 12_000, 13_000, 12_100, 12_350, 12_350, 12_850, 13_000, 13_500, 13_600, 14_000, 14_000, 15_100, 14_000, 14_300]);
        let ranges = |x: &[u64], sent| LiveGpuTimer::decode_ranges(1_000., 7, &ts, x, Some(sent)).unwrap();
        let all = [true; LUMEN_N];
        let idle = [false; LUMEN_N];
        let active = ranges(&ranged, all);
        assert_eq!(active.lumen_ms, [Some(0.5), Some(1.), Some(0.25), Some(0.5), Some(0.5), Some(0.4), Some(1.1), Some(0.3)]);
        assert_eq!(active.total_ms, ordinary.total_ms);
        assert_eq!(active.lighting_ms, ordinary.lighting_ms);
        assert_eq!(ranges(&ranged, idle).lumen_ms, [None; LUMEN_N]);
        assert_eq!(ranges(&lx, all).lumen_ms, [None; LUMEN_N]);
        let mask = lumen_tick_mask([9; LUMEN_N], [9, 9, 10, 8, 10, 9, 10, 9]);
        assert_eq!(ranges(&ranged, mask).lumen_ms, [None, None, Some(0.25), None, Some(0.5), None, Some(1.1), None]);
        ranged[LIGHT_Q as usize] = 0;
        assert_eq!(ranges(&ranged, all).lumen_ms, [None, Some(1.), Some(0.25), Some(0.5), Some(0.5), Some(0.4), Some(1.1), Some(0.3)]);
        let first = LIGHT_Q as usize;
        ranged[first] = ranged[first + 1];
        assert_eq!(ranges(&ranged, all).lumen_ms[0], Some(0.));
        ranged[first] += 1;
        assert_eq!(ranges(&ranged, all).lumen_ms[0], None);
        ranged[first + 1] = 0;
        assert_eq!(ranges(&ranged, all).lumen_ms[0], None);
    }

    #[test]
    fn the_passes_of_a_frame_keep_their_order_and_a_missing_end_stays_missing() {
        let mut ts = vec![0u64; MAIN_Q as usize];
        ts[0] = 10_000;
        let taken = pass_stamps::Taken { names: vec!["a", "b", "a"], left_out: 0 };
        let rows = pass_detail(1_000., &ts, &taken, &[11_000, 11_500, 12_000, 0, 13_000, 13_250]);
        let row = |i: usize| (rows[i]["pass"].as_str(), rows[i]["begin_ms"].as_f64(), rows[i]["duration_ms"].as_f64());
        assert_eq!(rows.as_array().unwrap().len(), 3);
        assert_eq!(row(0), (Some("a"), Some(1.), Some(0.5)));
        assert_eq!(row(1), (Some("b"), Some(2.), None));
        assert_eq!(rows[1]["end_status"], "missing_or_stale");
        assert_eq!(row(2), (Some("a"), Some(3.), Some(0.25)));
    }

    #[test]
    fn frame_detail_joins_existing_queries_by_frame_and_keeps_signed_gaps() {
        let mut ts = [0; MAIN_Q as usize];
        let mut lx = [0; MAX_LIGHT_Q as usize];
        // 1 us per tick, with overlapping FFT / PPR / draw and an earlier shadow start.
        for (q, begin, end) in [
            (0, 100_000, 100_100),
            (look::Q_SHADOW_CULL, 99_900, 101_000),
            (Q_LATE_DRAW, 102_000, 103_000),
            (Q_WATER_FFT, 105_000, 107_000),
            (Q_WATER_PPR, 106_000, 108_000),
            (Q_WATER, 107_500, 111_000),
            (look::Q_POST, 112_000, 113_000),
        ] {
            ts[q as usize..q as usize + 2].copy_from_slice(&[begin, end]);
        }
        lx[lighting::Q_CITY_REST as usize..lighting::Q_CITY_REST as usize + 2]
            .copy_from_slice(&[103_500, 105_500]);
        let q = (LIGHT_Q + lighting::Q_LUMEN_TRACE) as usize;
        lx[q..q + 2].copy_from_slice(&[104_000, 104_500]);
        let q = (LIGHT_Q + lighting::Q_LUMEN_CARDS) as usize;
        lx[q..q + 2].copy_from_slice(&[104_500, 105_000]); // inactive filler pair
        let mut probes = [false; LUMEN_N];
        probes[0] = true;

        let legacy = LiveGpuTimer::decode_ranges(1_000.0, 42, &ts, &lx, Some(probes)).unwrap();
        let report = frame_detail(1_000.0, 42, 44, &ts, &lx, Some(probes), Some(&legacy));
        assert_eq!(report["frame"], 42);
        assert_eq!(report["readback_after_frame_begin"], 44);
        assert_eq!(report["anchor_source"], "cull_begin");
        assert_eq!(report["legacy_total_ms"].as_f64(), Some(legacy.total_ms));
        assert_eq!(report["legacy_serial_sum_ms"].as_f64(), Some(legacy.serial_sum_ms));
        assert_eq!(report["main"].as_object().unwrap().len(), SERIAL_PASSES.len());
        assert_eq!(report["lighting"].as_object().unwrap().len(), lighting::PASSES.len());
        assert_eq!(report["lumen"].as_object().unwrap().len(), lighting::LUMEN_PASSES.len());
        let close = |value: &serde_json::Value, expected: f64| {
            assert!((value.as_f64().unwrap() - expected).abs() < 1e-9);
        };
        close(&report["main"]["shadow_cull"]["begin_ms"], -0.1);
        close(&report["main"]["water_and_glass"]["duration_ms"], legacy.water_ms());
        close(&report["lighting"]["city_rest"]["begin_ms"], 3.5);
        close(&report["gaps_ms"]["water_fft_end_to_water_ppr_begin"], -1.0);
        close(&report["gaps_ms"]["water_ppr_end_to_water_and_glass_begin"], -0.5);
        close(&report["gaps_ms"]["water_fft_end_to_water_and_glass_begin"], 0.5);
        close(&report["gaps_ms"]["city_rest_end_to_water_fft_begin"], -0.5);
        close(&report["lumen"]["lumen_trace"]["duration_ms"], 0.5);
        assert_eq!(report["lumen"]["lumen_cards"]["status"], "not_dispatched");
        assert!(report["lumen"]["lumen_cards"]["duration_ms"].is_null());
    }

    #[test]
    fn frame_detail_preserves_missing_unresolved_outside_and_reversed_endpoints() {
        let mut ts = [0; MAIN_Q as usize];
        let mut lx = [0; LIGHT_Q as usize];
        // No cull start. The first nonzero main sample anchors the detail receipt.
        ts[Q_WATER_FFT as usize] = 20_000;
        ts[Q_WATER_FFT as usize + 1] = 19_000; // reversed, fallback anchor at 19_000
        ts[Q_WATER_PPR as usize] = 20_500; // missing end
        ts[Q_WATER as usize..Q_WATER as usize + 2].copy_from_slice(&[21_000, 11_000_000]);
        lx[lighting::Q_CITY_REST as usize..lighting::Q_CITY_REST as usize + 2]
            .copy_from_slice(&[18_000, 18_900]); // before the fallback anchor
        let mut mask = [false; LUMEN_N];
        mask[0] = true;
        let report = frame_detail(1_000.0, 123, 124, &ts, &lx, Some(mask), None);
        assert_eq!(report["legacy_valid"], false);
        assert!(report["legacy_total_ms"].is_null());
        assert_eq!(report["anchor_source"], "earliest_main");
        assert_eq!(report["main"]["water_fft"]["status"], "reversed");
        assert_eq!(report["main"]["water_ppr"]["begin_status"], "measured");
        assert_eq!(report["main"]["water_ppr"]["end_status"], "missing_or_stale");
        assert_eq!(report["main"]["water_and_glass"]["end_status"], "outside_frame");
        assert_eq!(report["lighting"]["city_rest"]["begin_status"], "outside_frame");
        assert!(report["gaps_ms"]["water_fft_end_to_water_ppr_begin"].is_null());
        assert_eq!(report["lumen"]["lumen_trace"]["begin_status"], "unresolved");
        let empty = frame_detail(1_000.0, 125, 126, &[0; MAIN_Q as usize], &lx, None, None);
        assert!(empty["anchor_ticks"].is_null());
        assert_eq!(empty["lighting"]["city_rest"]["begin_status"], "no_anchor");
        assert_eq!(empty["lumen"]["lumen_trace"]["status"], "not_enabled");
    }

    #[test]
    fn decode_handles_unwritten_stale_and_overlapping_metal_timestamps() {
        let period_ns = 1_000.0; // 1 us per tick -> 1_000 ticks = 1.0 ms
        let lx_zero = vec![0u64; LIGHT_Q as usize];

        // 1. All-zero unwritten query set must return None (never a fake 0.0 ms sample).
        let all_zero = vec![0u64; MAIN_Q as usize];
        assert!(LiveGpuTimer::decode(period_ns, 1, &all_zero, &lx_zero).is_none());

        // 2. Unwritten post_end (0) falls back to measured span across valid earlier passes.
        let mut ts_no_post = vec![0u64; MAIN_Q as usize];
        ts_no_post[0] = 100_000; // cull begin
        ts_no_post[1] = 100_200; // cull end (+0.2 ms)
        ts_no_post[2] = 100_500; // city begin
        ts_no_post[3] = 102_500; // city end (+2.5 ms from start)
        let s = LiveGpuTimer::decode(period_ns, 2, &ts_no_post, &lx_zero)
            .expect("missing post_end should fall back to measured serial span");
        assert!((s.total_ms - 2.5).abs() < 1e-6, "got {}", s.total_ms);
        assert!((s.serial_sum_ms - 2.5).abs() < 1e-6, "got {}", s.serial_sum_ms);
        assert_eq!(s.post_ms(), 0.0);

        // 3. Stale post_end and stale optional pass from an earlier frame (< start - 1 ms)
        //    are rejected rather than dropping the frame or reporting phantom pass durations.
        let mut ts_stale = ts_no_post.clone();
        ts_stale[look::Q_POST as usize] = 80_000; // 20 ms stale
        ts_stale[(look::Q_POST + 1) as usize] = 80_300;
        ts_stale[Q_PROBE as usize] = 81_000; // 19 ms stale optional probe pass
        ts_stale[(Q_PROBE + 1) as usize] = 81_500;
        let mut lx_stale = vec![0u64; LIGHT_Q as usize];
        lx_stale[lighting::Q_RT_GI as usize] = 82_000; // 18 ms stale lighting pass
        lx_stale[(lighting::Q_RT_GI + 1) as usize] = 82_800;
        let s = LiveGpuTimer::decode(period_ns, 3, &ts_stale, &lx_stale)
            .expect("stale post_end should fall back cleanly");
        assert!((s.total_ms - 2.5).abs() < 1e-6, "got {}", s.total_ms);
        assert_eq!(s.direct_ms[3], 0.0, "stale probe direct_ms must be zero");
        assert_eq!(s.post_ms(), 0.0, "stale post_ms must be zero");
        assert!(s.lighting_ms.iter().all(|&v| v == 0.0), "stale lighting pass must be zero");

        // 4. Unwritten ts[0] (0) anchors on the earliest written pass timestamp.
        let mut ts_no_cull = vec![0u64; MAIN_Q as usize];
        ts_no_cull[2] = 200_000;
        ts_no_cull[3] = 201_200;
        ts_no_cull[look::Q_POST as usize] = 202_000;
        ts_no_cull[(look::Q_POST + 1) as usize] = 202_500;
        let s = LiveGpuTimer::decode(period_ns, 4, &ts_no_cull, &lx_zero)
            .expect("missing cull begin should anchor on earliest non-zero pass");
        assert!((s.total_ms - 2.5).abs() < 1e-6, "got {}", s.total_ms);
        assert!((s.serial_sum_ms - 2.5).abs() < 1e-6, "got {}", s.serial_sum_ms);

        // 5. Small negative TBDR compute overlap (shadow_cull begins 0.05 ms before cull)
        //    and a garbled huge (+30 s) outlier pass are handled without poisoning totals.
        let mut ts_overlap = vec![0u64; MAIN_Q as usize];
        ts_overlap[0] = 300_000;
        ts_overlap[1] = 300_100;
        ts_overlap[look::Q_SHADOW_CULL as usize] = 299_950; // 0.05 ms ahead of cull
        ts_overlap[(look::Q_SHADOW_CULL + 1) as usize] = 300_080;
        ts_overlap[Q_WIRE_OVERLAY as usize] = 300_000 + 30_000_000; // +30 s garbled
        ts_overlap[(Q_WIRE_OVERLAY + 1) as usize] = 300_000 + 30_000_500;
        ts_overlap[look::Q_POST as usize] = 301_900;
        ts_overlap[(look::Q_POST + 1) as usize] = 302_000;
        let s = LiveGpuTimer::decode(period_ns, 5, &ts_overlap, &lx_zero)
            .expect("small overlap + garbled optional pass should decode cleanly");
        assert!((s.total_ms - 2.05).abs() < 1e-6, "got {}", s.total_ms);
        assert!((s.serial_sum_ms - 2.05).abs() < 1e-6, "got {}", s.serial_sum_ms);
        assert!((s.direct_ms[1] - 0.13).abs() < 1e-6, "shadow_cull direct_ms got {}", s.direct_ms[1]);
    }
}
