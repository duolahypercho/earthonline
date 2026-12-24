//! App-side performance debugging log driver (`--perf-log`, `--perf-tags`,
//! `--perf-hitch-ms`, `--perf-interval-ms`, and `EO_PERF_LOG` / `EO_PERF_TAGS`).
//!
//! Hooks into interactive windows (`window.rs`, `play.rs`, `ui.rs`) and `--bench`
//! with zero cost when disabled.

use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{SyncSender, sync_channel};
use std::time::Instant;

use eo_render::hitch;
use eo_render::perf_log::{self, GpuFrameSample, LiveGpuTimer, Tag};
use eo_render::slow_spots;
use eo_render::{GpuContext, Renderer, wgpu};
use glam::Vec3;

use crate::Args;

/// The slow-spot limit in ms as `f64` bits; 0: off. `--slow-spots` sets it at
/// start, the live value `slow_spots` while the game runs.
static SLOW_MS: AtomicU64 = AtomicU64::new(0);

pub fn slow_ms() -> Option<f64> {
    let bits = SLOW_MS.load(Ordering::Relaxed);
    (bits != 0).then(|| f64::from_bits(bits))
}

pub fn set_slow(limit_ms: Option<f64>) {
    SLOW_MS.store(limit_ms.map_or(0, f64::to_bits), Ordering::Relaxed);
    perf_log::set_tag(Tag::Slow, limit_ms.is_some());
}

/// The live value: false or null is off, true is on at 10 ms, a number is the
/// limit in ms (0.1 to 1000). `None`: not a value of this setting.
pub fn slow_value(v: &serde_json::Value) -> Option<Option<f64>> {
    match v {
        serde_json::Value::Null | serde_json::Value::Bool(false) => Some(None),
        serde_json::Value::Bool(true) => Some(Some(slow_spots::Rule::default().limit_ms)),
        _ => v.as_f64().filter(|ms| (0.1..=1000.0).contains(ms)).map(Some),
    }
}

/// Parse `--perf-log [PATH]`, `--perf-tags CSV`, `--perf-hitch-ms MS`,
/// `--perf-interval-ms MS`, `--slow-spots` plus `EO_PERF_*` env vars once at startup.
pub fn init_from_cli_and_env() {
    perf_log::init_from_env();
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut enable = perf_log::enabled();
    let mut path: Option<PathBuf> = perf_log::log_path();
    let mut tags: Option<String> = std::env::var("EO_PERF_TAGS").ok();
    let mut hitch_ms: Option<f64> = std::env::var("EO_PERF_HITCH_MS").ok().and_then(|s| s.parse().ok());
    let mut interval_ms: Option<u64> = std::env::var("EO_PERF_INTERVAL_MS").ok().and_then(|s| s.parse().ok());

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--perf-log" => {
                enable = true;
                if let Some(next) = args.get(i + 1)
                    && !next.starts_with('-')
                {
                    path = Some(PathBuf::from(next));
                    i += 1;
                }
            }
            "--no-perf-log" => {
                enable = false;
            }
            "--perf-tags" => {
                enable = true;
                if let Some(next) = args.get(i + 1) {
                    tags = Some(next.clone());
                    i += 1;
                }
            }
            "--perf-hitch-ms" => {
                if let Some(next) = args.get(i + 1) {
                    hitch_ms = next.parse::<f64>().ok();
                    i += 1;
                }
            }
            "--perf-interval-ms" => {
                if let Some(next) = args.get(i + 1) {
                    interval_ms = next.parse::<u64>().ok();
                    i += 1;
                }
            }
            _ => {}
        }
        i += 1;
    }

    if enable {
        perf_log::configure(true, path.as_deref(), tags.as_deref(), hitch_ms, interval_ms);
    }
    // the records are log lines: alone, the switch logs them and nothing else
    if let Some(rule) = slow_spots::rule_from_args(&args) {
        set_slow(Some(rule.limit_ms));
    }
}

/// Shared CLI argument consumer for `main.rs`, `play.rs`, and `ui.rs` parsers.
/// Returns `Some(extra_consumed)` (0 or 1) if `flag` is a perf-log switch.
pub fn consume_cli_flag(flag: &str, next: Option<&str>) -> Option<usize> {
    match flag {
        "--slow-spots" | "--no-slow-spots" => Some(0),
        "--slow-spots-ms" => Some(usize::from(next.is_some())),
        "--perf-log" => Some(usize::from(next.is_some_and(|s| !s.starts_with('-')))),
        "--no-perf-log" => Some(0),
        "--perf-tags" | "--perf-hitch-ms" | "--perf-interval-ms" => Some(usize::from(next.is_some())),
        _ => None,
    }
}

/// Emit `[PERF:CONFIG]` once after the renderer is initialized.
pub fn log_config(mode: &str, ctx: &GpuContext, args: &Args, renderer: &Renderer) {
    if !perf_log::tag_on(Tag::Config) {
        return;
    }
    let sf = eo_render::look::shader_features();
    let sf_wgsl = sf.wgsl();
    let active_flags: Vec<&str> = sf_wgsl
        .lines()
        .filter_map(|l| l.strip_prefix("const "))
        .filter_map(|l| l.strip_suffix(": bool = true;"))
        .collect();
    let lx = args.look.lighting;
    let out_file = perf_log::log_path().map(|p| p.display().to_string()).unwrap_or_else(|| "stderr".into());
    perf_log::emit(
        Tag::Config,
        &format!(
            "mode={mode} adapter={:?} backend={:?} timestamps={} res={}x{} msaa={} vsync={} quality={} play_look={} \
             structures={} tunnels={} beaver_house={} underwater={} soft_shadows={} screen_gi={} wet={} night_photo={} \
             shadow_map={} far_shadows={} ambient_vol={} probe_grid={} light_shadows={} head_shadows={} lit_fog={} \
             aaa_buildings=0x{:x} nature=0x{:x} arbor={} leaf_pbr={} ground_plants=0x{:x} \
             compact={} bounded_draws={} log_out={} sf_on_count={} sf_on=[{}]",
            ctx.info.name,
            ctx.info.backend,
            ctx.timestamps,
            args.width,
            args.height,
            args.msaa,
            args.vsync,
            args.quality.name(),
            args.play_globals.is_some(),
            args.structures.is_some(),
            args.structures.as_ref().is_some_and(|o| o.tunnels),
            args.beaver_house,
            args.underwater_habitats,
            args.look.soft_shadows,
            args.look.screen_gi,
            args.look.sky.wet_surfaces,
            args.look.sky.night_photometry,
            args.look.shadow_map,
            lx.far_shadows,
            lx.ambient_volume,
            lx.probe_grid,
            lx.light_shadows,
            lx.headlight_shadows,
            lx.lit_fog,
            args.look.aaa_buildings,
            args.look.nature,
            args.props2.arbor,
            args.props2.leaf_pbr,
            args.props2.ground_plants,
            renderer.compact,
            ctx.bounded_draws,
            out_file,
            active_flags.len(),
            active_flags.join(",")
        ),
    );
}

/// Emit `[PERF:WINDOW]` at init and on every resize.
pub fn log_window(event: &str, width: u32, height: u32, scale_factor: f64, msaa: u32, present_mode: wgpu::PresentMode) {
    if !perf_log::tag_on(Tag::Window) {
        return;
    }
    let px_ratio = (width as f64 * height as f64) / (1920.0 * 1080.0);
    perf_log::emit(
        Tag::Window,
        &format!("event={event} size={width}x{height} scale={scale_factor:.2} px_vs_1080p={px_ratio:.2}x msaa={msaa} present={present_mode:?}"),
    );
}

/// Per-frame token returned by [`LivePerfTracker::frame_begin`].
pub struct FrameGuard {
    active: bool,
    gpu_ts: bool,
    pub(crate) frame_id: u64,
    start: Instant,
    c0: u64,
    present_wait_ms: f64,
}

/// Live per-window performance logger (GPU timestamp ring + CPU phases + hitches + draws).
/// Zero-cost when `--perf-log` / `EO_PERF_LOG` / `--devlogs` and Dynamic Resolution are disabled,
/// automatically activates/deactivates when DevLogs Mode or DRS is toggled live (`F9` / Settings).
pub struct LivePerfTracker {
    device: wgpu::Device,
    queue: wgpu::Queue,
    timestamps: bool,
    clear_lighting: bool,
    drs_active: bool,
    frame_id: u64,
    last_drs_gpu_ms: Option<f64>,
    gpu_timer: Option<LiveGpuTimer>,
    inner: Option<TrackerInner>,
    slow: Option<Box<SlowSpots>>,
}

/// What `--slow-spots` keeps between frames.
struct SlowSpots {
    watch: slow_spots::Watch,
    /// The writer thread: the render thread never formats or writes a record.
    send: SyncSender<slow_spots::Record>,
    /// The live switches at the first watched frame.
    first: Vec<bool>,
    started: Instant,
    /// The frame `frame_end` last saw: id, processor ms and phases.
    frame: Option<(u64, f64, [f64; hitch::PHASES])>,
    writer: std::thread::JoinHandle<()>,
}

/// Makes, changes or lets go what `--slow-spots` keeps, as the setting says.
/// Off keeps nothing: dropping the sender ends the writer thread.
fn sync_slow(slow: &mut Option<Box<SlowSpots>>, limit_ms: Option<f64>) {
    match (limit_ms, slow.as_mut()) {
        (None, None) => {}
        (None, Some(_)) => *slow = None,
        (Some(ms), Some(s)) => s.watch.set_limit(ms),
        (Some(ms), None) => *slow = Some(Box::new(SlowSpots::new(slow_spots::Rule { limit_ms: ms, ..Default::default() }))),
    }
}

/// Whether this frame's passes are stamped.
fn need_timer(log_stamps: bool, drs: bool, slow: bool) -> bool {
    log_stamps || drs || slow
}

impl SlowSpots {
    fn new(rule: slow_spots::Rule) -> Self {
        let (send, receive) = sync_channel::<slow_spots::Record>(4);
        let writer = std::thread::spawn(move || {
            hitch::worker_started();
            for record in receive {
                perf_log::emit(Tag::Slow, &record.json().to_string());
            }
        });
        Self { watch: slow_spots::Watch::new(rule), send, first: Vec::new(), started: Instant::now(), frame: None, writer }
    }
}

/// What the window knows and the renderer does not, asked only for a record.
pub struct SlowContext {
    pub size: [u32; 2],
    pub weather: &'static str,
    /// Tiles or models were still on their way.
    pub loading: bool,
    pub uploads_pending: usize,
}

fn live_switches(renderer: &Renderer) -> impl Iterator<Item = (&'static str, bool)> {
    let mut look = renderer.look.options;
    look.sky = renderer.look.sky.options();
    crate::flags::SPECS.iter().map(move |s| (s.cli, (s.get)(&look)))
}

/// The command line's switches and their values, without paths.
fn launch_switches() -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    for a in std::env::args().skip(1) {
        if out.len() < 60 && !a.contains('/') && a.len() < 40 {
            out.push(a);
        }
    }
    out
}

struct TrackerInner {
    last_frame_start: Option<Instant>,
    // Summary vectors are drained before a live status request can read them.
    last_cpu: Option<(u64, f64, f64, f64)>,
    last_eye: Option<Vec3>,
    last_summary: Instant,
    last_hitch_sec: Instant,
    hitches_this_sec: u32,
    last_gpu: Option<GpuFrameSample>,
    // Rolling window accumulators (cleared every interval_ms).
    wall_ms: Vec<f64>,
    present_ms: Vec<f64>,
    cpu_ms: Vec<f64>,
    off_cpu_ms: Vec<f64>,
    phase_sum: [f64; hitch::PHASES],
    marks_sum: [u64; hitch::MARKS],
    write_bytes_sum: u64,
    hitch_frames: u32,
    gpu_samples: Vec<GpuFrameSample>,
}

impl LivePerfTracker {
    /// Keep delayed timestamps associated with the frame that encoded them.
    #[cfg(unix)]
    pub(crate) fn live_sample(&self) -> serde_json::Value {
        use serde_json::json;
        let Some(t) = &self.inner else { return serde_json::Value::Null };
        let gpu = t.last_gpu.as_ref().map(|sample| {
            let passes: std::collections::BTreeMap<_, _> = perf_log::SERIAL_PASSES.iter()
                .map(|(name, _)| *name).zip(sample.serial_ms).collect();
            // These nested intervals overlap their parent passes. An unwritten pair stays null.
            let lumen: std::collections::BTreeMap<_, _> = eo_render::lighting::LUMEN_PASSES.iter()
                .map(|(name, _)| *name).zip(sample.lumen_ms).collect();
            json!({"frame": sample.frame_id, "total_ms": sample.total_ms,
                   "serial_ms": sample.serial_sum_ms, "passes_ms": passes, "lumen_ms": lumen})
        });
        let cpu = t.last_cpu.filter(|s| s.0 == self.frame_id);
        json!({"frame": self.frame_id, "cpu_work_ms": cpu.map(|s| s.1),
               "wall_ms": cpu.map(|s| s.2), "present_wait_ms": cpu.map(|s| s.3), "gpu": gpu})
    }

    fn build_inner() -> TrackerInner {
        let _ = hitch::cycles_per_ms(); // calibrate once upfront
        let now = Instant::now();
        TrackerInner {
            last_frame_start: None,
            last_cpu: None,
            last_eye: None,
            last_summary: now,
            last_hitch_sec: now,
            hitches_this_sec: 0,
            last_gpu: None,
            wall_ms: Vec::with_capacity(128),
            present_ms: Vec::with_capacity(128),
            cpu_ms: Vec::with_capacity(128),
            off_cpu_ms: Vec::with_capacity(128),
            phase_sum: [0.0; hitch::PHASES],
            marks_sum: [0; hitch::MARKS],
            write_bytes_sum: 0,
            hitch_frames: 0,
            gpu_samples: Vec::with_capacity(128),
        }
    }

    pub fn new(ctx: &GpuContext) -> Self {
        let perf_on = perf_log::enabled();
        let inner = perf_on.then(Self::build_inner);
        let gpu_timer = if perf_on && (perf_log::tag_on(Tag::Gpu) || perf_log::tag_on(Tag::Hitch)) {
            LiveGpuTimer::new(&ctx.device, &ctx.queue, ctx.timestamps)
        } else {
            None
        };
        Self {
            device: ctx.device.clone(),
            queue: ctx.queue.clone(),
            timestamps: ctx.timestamps,
            clear_lighting: false,
            drs_active: false,
            frame_id: 0,
            last_drs_gpu_ms: None,
            gpu_timer,
            inner,
            slow: None,
        }
    }

    /// Enable or disable lightweight GPU timestamp collection for closed-loop Dynamic Resolution
    /// without turning on perf-log text output or CPU hitch accounting.
    pub fn set_drs_active(&mut self, on: bool) {
        self.drs_active = on;
        if !on {
            self.last_drs_gpu_ms = None;
        }
    }

    /// Take the most recently completed GPU frame duration (ms) for `Renderer::observe_drs_gpu_ms`.
    pub fn take_last_gpu_ms(&mut self) -> Option<f64> {
        self.last_drs_gpu_ms.take()
    }

    pub fn frame_begin(&mut self, device: &wgpu::Device) -> FrameGuard {
        sync_slow(&mut self.slow, slow_ms());
        if self.slow.is_some() && !perf_log::tag_on(Tag::Slow) {
            perf_log::set_tag(Tag::Slow, true); // (DevLogs set the tags anew)
        }
        let perf_on = perf_log::enabled();
        let log_stamps = perf_on && (perf_log::tag_on(Tag::Gpu) || perf_log::tag_on(Tag::Hitch));
        let need_timer = need_timer(log_stamps, self.drs_active, self.slow.is_some());
        if !perf_on {
            self.inner = None;
        } else if self.inner.is_none() {
            self.inner = Some(Self::build_inner());
        }
        if need_timer && self.timestamps {
            if self.gpu_timer.is_none() {
                self.gpu_timer = LiveGpuTimer::new(&self.device, &self.queue, self.timestamps);
                self.clear_lighting = false;
            }
        } else if self.gpu_timer.take().is_some() {
            self.clear_lighting = true;
        }

        if let Some(gt) = self.gpu_timer.as_mut() {
            for sample in gt.poll(device) {
                if self.drs_active {
                    // Prefer the overlap-free serial pass sum (falling back to total_ms),
                    // matching `bench_ab.py` on Apple TBDR and ignoring non-positive glitches.
                    let gpu_ms = if sample.serial_sum_ms.is_finite() && sample.serial_sum_ms > 0.0 {
                        sample.serial_sum_ms
                    } else {
                        sample.total_ms
                    };
                    if gpu_ms.is_finite() && gpu_ms > 0.0 {
                        self.last_drs_gpu_ms = Some(gpu_ms);
                    }
                }
                if let Some(t) = self.inner.as_mut() {
                    t.last_gpu = Some(sample.clone());
                    t.gpu_samples.push(sample);
                }
            }
        }

        let gpu_ts = self.gpu_timer.is_some();
        if !perf_on {
            if !gpu_ts {
                return FrameGuard { active: false, gpu_ts: false, frame_id: 0, start: Instant::now(), c0: 0, present_wait_ms: 0.0 };
            }
            self.frame_id += 1;
            return FrameGuard { active: false, gpu_ts: true, frame_id: self.frame_id, start: Instant::now(), c0: 0, present_wait_ms: 0.0 };
        }

        let _ = hitch::take(); // clear anything outside the frame
        self.frame_id += 1;
        FrameGuard {
            active: true,
            gpu_ts,
            frame_id: self.frame_id,
            start: Instant::now(),
            c0: hitch::thread_cycles(),
            present_wait_ms: 0.0,
        }
    }

    pub fn note_present_wait(&mut self, fg: &mut FrameGuard, wait_ms: f64) {
        if fg.active || self.drs_active {
            fg.present_wait_ms += wait_ms;
        }
    }

    /// Called after command submission and before waiting on presentation.
    pub fn record_render_work(&self, renderer: &Renderer, fg: &FrameGuard) {
        if self.drs_active && fg.gpu_ts {
            renderer.observe_drs_cpu_ms((fg.start.elapsed().as_secs_f64() * 1e3 - fg.present_wait_ms).max(0.));
        }
    }

    pub fn gpu_ts_begin(&mut self, renderer: &Renderer, fg: &FrameGuard) -> Option<(&wgpu::QuerySet, u32)> {
        if !fg.gpu_ts {
            if self.clear_lighting {
                renderer.set_lighting_timestamps(None);
                self.clear_lighting = false;
            }
            return None;
        }
        self.gpu_timer.as_mut()?.begin_frame(renderer, fg.frame_id)
    }

    pub fn gpu_ts_resolve(&mut self, enc: &mut wgpu::CommandEncoder, renderer: &Renderer) {
        if let Some(gt) = self.gpu_timer.as_mut() {
            gt.resolve_into(enc, renderer);
        }
    }

    /// `--slow-spots`, after `frame_end`: nothing when off. A record allocates
    /// on this thread (at most one in ten seconds); the writing is a worker's.
    pub fn slow_spot(&mut self, renderer: &Renderer, camera: &eo_render::camera::Camera, context: impl FnOnce() -> SlowContext) {
        let Some(slow) = self.slow.as_mut() else { return };
        let Some((frame_id, cpu_ms, phases)) = slow.frame.take() else { return };
        if slow.first.is_empty() {
            slow.first = live_switches(renderer).map(|(_, v)| v).collect();
        }
        let sample = self.inner.as_ref().and_then(|t| t.last_gpu.as_ref());
        // a sample comes a few frames late; an old one says nothing about here
        let fresh = sample.filter(|g| frame_id.saturating_sub(g.frame_id) <= 8 && g.total_ms.is_finite() && g.total_ms > 0.0);
        let forward = camera.forward();
        let frame = slow_spots::Frame {
            t_s: slow.started.elapsed().as_secs_f64(),
            eye: camera.eye,
            forward,
            cpu_ms,
            gpu_ms: fresh.map(|g| g.total_ms),
            phases,
        };
        let Some(run) = slow.watch.frame(&frame) else { return };
        let context = context();
        let mut missing = Vec::new();
        if !self.timestamps {
            missing.push("graphics times: the adapter has no timestamps");
        } else if self.gpu_timer.is_none() {
            missing.push("graphics times: no stamp timer");
        } else if fresh.is_none() {
            missing.push("graphics times: no stamped frame among the last eight");
        }
        let stamps = fresh.map(|g| {
            missing.push("only the stamped passes are listed; other graphics work is inside gpu_ms");
            let core = perf_log::SERIAL_PASSES.iter().map(|(name, _)| *name).zip(g.serial_ms);
            let lumen = eo_render::lighting::LUMEN_PASSES.iter().zip(g.lumen_ms).filter_map(|((name, _), ms)| Some((*name, ms?)));
            slow_spots::Stamps { total_ms: g.total_ms, serial_ms: g.serial_sum_ms, passes: core.filter(|(_, ms)| *ms > 0.0).chain(lumen).collect() }
        });
        let clusters = renderer.cluster_draw.as_ref().filter(|_| renderer.planet_scene().is_none()).map(|c| {
            let s = c.stats();
            serde_json::json!({"objects": s.objects, "visible": s.visible, "triangles": s.triangles,
                "resident_pages": s.resident_pages, "requested_pages": s.requested_pages, "missing_pages": s.missing_pages})
        });
        if clusters.is_none() {
            missing.push("cluster counts: no cluster draw in this view");
        }
        let mut draws = renderer.perf_draw_bounds_summary();
        draws.truncate(draws.floor_char_boundary(1500));
        let record = slow_spots::Record {
            run,
            limit_ms: slow.watch.rule().limit_ms,
            eye: camera.eye,
            target: slow_spots::target_of(camera.eye, forward),
            fov_deg: camera.fov_y_deg,
            hour: renderer.look.time_of_day(),
            weather: context.weather,
            size: context.size,
            commit: env!("EO_BUILD_COMMIT"),
            launch: launch_switches(),
            changed: live_switches(renderer).zip(&slow.first).filter(|((_, now), was)| now != *was).map(|(s, _)| s).collect(),
            stamps,
            missing,
            counts: serde_json::json!({"lamps": renderer.look.sky.lamp_count(), "draws": draws, "clusters": clusters,
                "uploads_pending": context.uploads_pending}),
            loading: context.loading,
            coords: if renderer.planet_scene().is_some() { slow_spots::PLANET } else { slow_spots::CITY_PLAN },
        };
        // a full queue means the writer is stuck: drop the record, never wait
        let _ = slow.send.try_send(record);
    }

    pub fn frame_end(&mut self, renderer: &Renderer, eye: Vec3, fg: FrameGuard) {
        if fg.gpu_ts {
            if let Some(gt) = self.gpu_timer.as_mut() {
                gt.after_submit();
            }
        }
        if !fg.active {
            return;
        }
        let skipped = self.gpu_timer.as_ref().map_or(0, |gt| gt.skipped_frames);
        let Some(t) = self.inner.as_mut() else { return };
        let trace = hitch::take();
        let now = Instant::now();
        let frame_exec_ms = (now - fg.start).as_secs_f64() * 1e3;
        let cpu_work_ms = (frame_exec_ms - fg.present_wait_ms).max(0.0);
        let on_cpu = hitch::on_cpu_ms(fg.c0, hitch::thread_cycles());
        let off_cpu = if on_cpu.is_finite() { (frame_exec_ms - fg.present_wait_ms - on_cpu).max(0.0) } else { 0.0 };
        let wall_ms = t.last_frame_start.map_or(frame_exec_ms, |prev| (fg.start - prev).as_secs_f64() * 1e3);
        t.last_frame_start = Some(fg.start);
        let cam_step_m = t.last_eye.map_or(0.0, |p| p.distance(eye));
        t.last_eye = Some(eye);

        t.last_cpu = Some((fg.frame_id, cpu_work_ms, wall_ms, fg.present_wait_ms));
        if let Some(slow) = self.slow.as_mut() {
            // time on a processor, so that a wait for the card is not counted
            slow.frame = Some((fg.frame_id, if on_cpu.is_finite() { on_cpu } else { cpu_work_ms }, trace.ms));
        }
        t.wall_ms.push(wall_ms);
        t.present_ms.push(fg.present_wait_ms);
        t.cpu_ms.push(cpu_work_ms);
        t.off_cpu_ms.push(off_cpu);
        for (i, &ms) in trace.ms.iter().enumerate() {
            t.phase_sum[i] += ms;
        }
        for (i, &cnt) in trace.marks.iter().enumerate() {
            t.marks_sum[i] += cnt;
        }
        t.write_bytes_sum += trace.write_bytes;

        let thresh = perf_log::hitch_threshold_ms();
        if wall_ms >= thresh {
            t.hitch_frames += 1;
            if perf_log::tag_on(Tag::Hitch) {
                if t.last_hitch_sec.elapsed().as_secs_f64() >= 1.0 {
                    t.last_hitch_sec = now;
                    t.hitches_this_sec = 0;
                }
                if t.hitches_this_sec < 4 {
                    t.hitches_this_sec += 1;
                    let phases = trace
                        .phases()
                        .into_iter()
                        .take(5)
                        .map(|(n, ms)| format!("{n}={ms:.2}"))
                        .collect::<Vec<_>>()
                        .join(" ");
                    let marks = trace
                        .marks()
                        .into_iter()
                        .map(|(n, c)| format!("{n}={c}"))
                        .collect::<Vec<_>>()
                        .join(",");
                    let gpu_note = t.last_gpu.as_ref().map_or_else(
                        || "gpu=pending".to_string(),
                        |g| {
                            format!(
                                "last_gpu_f{}: tot={:.2} ser={:.2} gap={:.2} early={:.2} pyr={:.2} late={:.2} water={:.2} ao={:.2} post={:.2}",
                                g.frame_id,
                                g.total_ms,
                                g.serial_sum_ms,
                                g.gap_ms,
                                g.early_draw_ms(),
                                g.pyr_cull_ms(),
                                g.late_draw_ms(),
                                g.water_ms(),
                                g.ao_ms(),
                                g.post_ms()
                            )
                        },
                    );
                    perf_log::emit(
                        Tag::Hitch,
                        &format!(
                            "frame={} wall={wall_ms:.2}ms present_wait={:.2}ms cpu={cpu_work_ms:.2}ms off_cpu={off_cpu:.2}ms \
                             writes={}B({}c) eye=({:.1},{:.1},{:.1}) step={cam_step_m:.2}m phases=[{phases}] marks=[{marks}] {gpu_note}",
                            fg.frame_id,
                            fg.present_wait_ms,
                            trace.write_bytes,
                            trace.write_calls,
                            eye.x,
                            eye.y,
                            eye.z
                        ),
                    );
                }
            }
        }

        if t.last_summary.elapsed().as_millis() as u64 >= perf_log::interval_ms() {
            t.flush_summary(renderer, skipped);
            t.last_summary = now;
        }
    }
}

impl TrackerInner {
    fn flush_summary(&mut self, renderer: &Renderer, skipped: u64) {
        let n = self.wall_ms.len();
        if n == 0 {
            return;
        }
        if perf_log::tag_on(Tag::Cpu) {
            let (w_min, w_med, w_max) = stats(&self.wall_ms);
            let mut ordered = self.wall_ms.clone();
            let p95 = (ordered.len() * 95).div_ceil(100) - 1;
            let w_p95 = *ordered.select_nth_unstable_by(p95, f64::total_cmp).1;
            let (_, p_med, p_max) = stats(&self.present_ms);
            let (_, c_med, c_max) = stats(&self.cpu_ms);
            let (_, o_med, o_max) = stats(&self.off_cpu_ms);
            let fps = if w_med > 0.0 { 1000.0 / w_med } else { 0.0 };
            let mut phases: Vec<(&str, f64)> = hitch::PHASE_NAMES
                .iter()
                .zip(self.phase_sum)
                .map(|(name, sum)| (*name, sum / n as f64))
                .filter(|(_, avg)| *avg >= 0.05)
                .collect();
            phases.sort_by(|a, b| b.1.total_cmp(&a.1));
            let phase_str = phases.into_iter().take(6).map(|(k, v)| format!("{k}={v:.2}")).collect::<Vec<_>>().join(" ");
            let marks_str = hitch::MARK_NAMES
                .iter()
                .zip(self.marks_sum)
                .filter(|(_, c)| *c > 0)
                .map(|(k, c)| format!("{k}={c}"))
                .collect::<Vec<_>>()
                .join(",");
            perf_log::emit(
                Tag::Cpu,
                &format!(
                    "n={n} fps={fps:.1} wall_ms(min/med/max)={w_min:.2}/{w_med:.2}/{w_max:.2} \
                     present_wait(med/max)={p_med:.2}/{p_max:.2} cpu_work(med/max)={c_med:.2}/{c_max:.2} \
                     off_cpu(med/max)={o_med:.2}/{o_max:.2} hitches={} writes={}KB/s avg_phases=[{phase_str}] marks=[{marks_str}] wall_p95_ms={w_p95:.2}",
                    self.hitch_frames,
                    self.write_bytes_sum / 1024
                ),
            );
        }

        if perf_log::tag_on(Tag::Gpu) && !self.gpu_samples.is_empty() {
            let tot: Vec<f64> = self.gpu_samples.iter().map(|s| s.total_ms).collect();
            let ser: Vec<f64> = self.gpu_samples.iter().map(|s| s.serial_sum_ms).collect();
            let gap: Vec<f64> = self.gpu_samples.iter().map(|s| s.gap_ms).collect();
            let early: Vec<f64> = self.gpu_samples.iter().map(|s| s.early_draw_ms()).collect();
            let late: Vec<f64> = self.gpu_samples.iter().map(|s| s.late_draw_ms()).collect();
            let pyr: Vec<f64> = self.gpu_samples.iter().map(|s| s.pyr_cull_ms()).collect();
            let water: Vec<f64> = self.gpu_samples.iter().map(|s| s.water_ms()).collect();
            let ao: Vec<f64> = self.gpu_samples.iter().map(|s| s.ao_ms()).collect();
            let post: Vec<f64> = self.gpu_samples.iter().map(|s| s.post_ms()).collect();

            let (t_min, t_med, t_max) = stats(&tot);
            let (s_min, s_med, _) = stats(&ser);
            let (_, g_med, _) = stats(&gap);
            let (e_min, e_med, _) = stats(&early);
            let (_, l_med, _) = stats(&late);
            let (_, py_med, _) = stats(&pyr);
            let (_, wa_med, _) = stats(&water);
            let (_, ao_med, _) = stats(&ao);
            let (_, po_med, _) = stats(&post);

            // Median sample's top serial + lighting breakdown.
            let mid_idx = self.gpu_samples.len() / 2;
            let mut sorted_by_tot = self.gpu_samples.clone();
            sorted_by_tot.sort_by(|a, b| a.total_ms.total_cmp(&b.total_ms));
            let top_str = sorted_by_tot[mid_idx].format_top(8);

            perf_log::emit(
                Tag::Gpu,
                &format!(
                    "n={} skip={skipped} gpu_tot(min/med/max)={t_min:.2}/{t_med:.2}/{t_max:.2} \
                     serial_sum(min/med)={s_min:.2}/{s_med:.2} gap_med={g_med:.2} \
                     early(min/med)={e_min:.2}/{e_med:.2} pyr={py_med:.2} late={l_med:.2} water={wa_med:.2} ao={ao_med:.2} post={po_med:.2} \
                     top_serial=[{top_str}]",
                    self.gpu_samples.len()
                ),
            );
        }

        if perf_log::tag_on(Tag::Draws) {
            perf_log::emit(Tag::Draws, &renderer.perf_draw_bounds_summary());
        }

        self.wall_ms.clear();
        self.present_ms.clear();
        self.cpu_ms.clear();
        self.off_cpu_ms.clear();
        self.phase_sum = [0.0; hitch::PHASES];
        self.marks_sum = [0; hitch::MARKS];
        self.write_bytes_sum = 0;
        self.hitch_frames = 0;
        self.gpu_samples.clear();
    }
}

fn stats(xs: &[f64]) -> (f64, f64, f64) {
    if xs.is_empty() {
        return (0.0, 0.0, 0.0);
    }
    let mut v = xs.to_vec();
    v.sort_by(|a, b| a.total_cmp(b));
    let min = v[0];
    let med = v[v.len() / 2];
    let max = v[v.len() - 1];
    (min, med, max)
}

#[cfg(test)]
mod slow_tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn slow_spots_off_keeps_nothing() {
        let mut slow = None;
        sync_slow(&mut slow, None);
        assert!(slow.is_none());
        sync_slow(&mut slow, Some(12.0));
        sync_slow(&mut slow, Some(16.0));
        let held = slow.take().expect("made on the first on");
        assert_eq!(held.watch.rule().limit_ms, 16.0);
        let SlowSpots { send, writer, .. } = *held;
        drop(send);
        writer.join().expect("the writer ends with its sender");
        let mut slow = None;
        sync_slow(&mut slow, Some(12.0));
        sync_slow(&mut slow, None);
        assert!(slow.is_none());
        // stamps: only for what asks for them
        assert!(!need_timer(false, false, false));
        assert!(need_timer(false, false, true) && need_timer(true, false, false) && need_timer(false, true, false));
    }

    #[test]
    fn slow_spots_live_value() {
        assert_eq!(slow_value(&json!(false)), Some(None));
        assert_eq!(slow_value(&json!(null)), Some(None));
        assert_eq!(slow_value(&json!(true)), Some(Some(10.0)));
        assert_eq!(slow_value(&json!(16.6)), Some(Some(16.6)));
        assert!(slow_value(&json!(0)).is_none() && slow_value(&json!("on")).is_none());
        set_slow(Some(8.0));
        assert_eq!(slow_ms(), Some(8.0));
        assert!(perf_log::tag_on(Tag::Slow));
        set_slow(None);
        assert!(slow_ms().is_none() && !perf_log::tag_on(Tag::Slow));
    }

    /// A record's eye and target, read back through `earth_ab.py`'s own camera
    /// (`bench::look_at`), give the camera play drew with.
    #[test]
    fn slow_spots_eye_is_earth_abs_eye() {
        for (yaw, pitch) in [(0.0_f32, 0.0_f32), (1.57, -0.3), (-2.4, 0.5)] {
            let drawn = eo_render::camera::Camera::new(Vec3::new(1530.25, 4.5, -360.125), yaw, pitch, 16.0 / 9.0);
            let (eye, target) = (drawn.eye, slow_spots::target_of(drawn.eye, drawn.forward()));
            let written = |v: Vec3| Vec3::from(v.to_array().map(|x| (x * 1000.0).round() / 1000.0));
            let back = crate::bench::look_at(written(eye), written(target), drawn.far, drawn.aspect, drawn.fov_y_deg);
            assert!(back.eye.distance(drawn.eye) < 0.002 && back.forward().distance(drawn.forward()) < 0.001, "{yaw} {pitch}");
        }
        // x east, z south: yaw 0 looks north (-z), a quarter turn east (+x)
        let at = |yaw| eo_render::camera::Camera::new(Vec3::ZERO, yaw, 0.0, 1.0).forward();
        assert!(at(0.0).z < -0.99 && at(std::f32::consts::FRAC_PI_2).x > 0.99);
    }
}
