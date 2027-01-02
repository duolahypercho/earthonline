//! Ray-traced one-bounce diffuse light (`--rt-gi`; opt-in, no tier turns it
//! on): hardware ray queries (wgpu `EXPERIMENTAL_RAY_QUERY`) against the
//! shared scene (rt_scene.rs), half resolution, one ray a texel from the
//! G-buffer's normal (rt_composite.rs), accumulated over frames and filtered
//! (rt_gi.wgsl); rt_composite.rs adds it in place of the rig's indirect
//! diffuse in the same frame.
//!
//! Stage R1 read the previous frame's result inside every lit pipeline,
//! which cost the city's opaque draw 1-2.5 ms in registers and occupancy even
//! where nothing was traced; stage R2 moved the read to the deferred
//! composite.
//!
//! The switch: `ShaderFeatures::rt_gi` composes the G-buffer's hook, values
//! and `fs_rtg` into the city shaders; without it the shader text, the
//! layouts and every pass are as before (`--no-rt-gi` is today's frame byte
//! for byte). The pass itself (`RtGi`) exists only on a device with ray
//! queries (`GpuContext::ray_query`: Metal only, the one backend tested)
//! with a single-sample target; eo-app turns the option off with one line
//! elsewhere.
//!
//! This gather starts on eligible opaque G-buffer receivers. A ray can
//! still hit a tree, prop or moving proxy that receives its own lighting
//! in a forward pass.

use crate::lab::{leaves_out, part};
use crate::lighting;
use crate::rt_scene::RtScene;
use glam::{Mat4, Vec3};
use std::cell::Cell;
use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::{Mutex, OnceLock};
use wgpu::util::DeviceExt;

mod hair;
#[path = "lumen/mod.rs"]
pub(crate) mod lumen;
#[path = "lumen/final_gather.rs"]
mod final_gather;
#[path = "lumen/restir_gather.rs"]
mod restir_gather;
pub use restir_gather::LUMEN_RESTIR_GATHER_SWITCHES;
pub use final_gather::{LUMEN_LITE_SWITCHES, lumen_final_gather_status};

// The composite, contact lighting and trace must agree on whether there
// is a screen-probe atlas and a donor mask in this pipeline.
pub fn lumen_screen_probes_enabled() -> bool {
    lumen::lumen_screen_probes_enabled() && !final_gather::lite()
}
pub use lumen::scene::radiosity::{
    lumen_radiosity_enabled, set_lumen_radiosity, with_lumen_radiosity,
};
pub use lumen::scene::{
    LUMEN_SURFACE_CACHE_SWITCHES, lumen_surface_cache_enabled, set_lumen_surface_cache,
    with_lumen_surface_cache,
};
pub use lumen::isolated::ISOLATED_SWITCHES;
pub use lumen::adaptive::SWITCHES as ADAPTIVE_PROBES_SWITCHES;
pub use lumen::motion_guard::SWITCHES as MOTION_GUARD_SWITCHES;
pub use lumen::jitter::SWITCHES as PROBE_DIRECTION_JITTER_SWITCHES;
pub use lumen::jitter::R2_SWITCHES as PROBE_DIRECTION_R2_SWITCHES;
pub use lumen::probe_filter::SWITCHES as PROBE_SPATIAL_FILTER_SWITCHES;
pub use lumen::probe_filter::lumen_probe_sampling_status;
pub use lumen::hit_cache::lumen_world_cache_status;
pub use lumen::aim::SWITCHES as PROBE_AIM_RAYS_SWITCHES;
pub use lumen::aim::status as probe_aim_status;
pub use lumen::speed::{hit_cache_in, FALLBACK_LIST_SWITCHES, HIT_CACHE_SWITCHES, HIT_REGIONS_SWITCHES, LIST_ONCE_SWITCHES, PROBE_CULL_SWITCHES,
    PROBE_SHARE_SWITCHES};
pub use lumen::{
    LUMEN_PROBE_VISIBILITY_SWITCHES, LUMEN_SCREEN_PROBE_SWITCHES, LUMEN_SCREEN_TRACE_SWITCHES,
    lumen_probe_visibility_enabled, lumen_screen_probes_enabled as lumen_screen_probes_requested, lumen_screen_trace_enabled,
    set_lumen_probe_visibility, set_lumen_screen_probes, set_lumen_screen_trace,
    with_lumen_probe_visibility, with_lumen_screen_probes, with_lumen_screen_trace,
};

pub const LUMEN_RADIOSITY_SWITCH: &str = "--lumen-radiosity";
pub const NO_LUMEN_RADIOSITY_SWITCH: &str = "--no-lumen-radiosity";
pub const LUMEN_RADIOSITY_SWITCHES: [&str; 2] = [LUMEN_RADIOSITY_SWITCH, NO_LUMEN_RADIOSITY_SWITCH];

/// CLI switch enabling Lumen-style Screen-Trace-First + importance guidance + variance-guided denoising in RTGI.
pub const RT_SCREEN_TRACE_SWITCH: &str = "--rt-screen-trace";
/// CLI kill switch disabling Screen-Trace-First (restores pure hardware-RTGI baseline for A/B).
pub const NO_RT_SCREEN_TRACE_SWITCH: &str = "--no-rt-screen-trace";
pub const RT_SCREEN_TRACE_SWITCHES: [&str; 2] = [RT_SCREEN_TRACE_SWITCH, NO_RT_SCREEN_TRACE_SWITCH];

// 0 = unset (resolve from CLI / auto-enable), 1 = forced off, 2 = forced on.
static RT_SCREEN_TRACE_EXPLICIT: AtomicU8 = AtomicU8::new(0);
static PROCESS_ARGS: OnceLock<Vec<String>> = OnceLock::new();

thread_local! {
    static RT_SCREEN_TRACE_SCOPED: Cell<Option<bool>> = const { Cell::new(None) };
}

pub(crate) fn process_args() -> &'static [String] {
    #[cfg(test)]
    if let Some(args) = TEST_ARGS.get() {
        return args;
    }
    PROCESS_ARGS.get_or_init(|| std::env::args().collect())
}

#[cfg(test)]
thread_local! { static TEST_ARGS: std::cell::Cell<Option<&'static [String]>> = const { std::cell::Cell::new(None) }; }

/// (tests) `body` with `args` as this thread's command line, for what reads `process_args`.
#[cfg(test)]
pub(crate) fn with_process_args<R>(args: &[&str], body: impl FnOnce() -> R) -> R {
    struct Restore(Option<&'static [String]>);
    impl Drop for Restore {
        fn drop(&mut self) { TEST_ARGS.set(self.0); }
    }
    let args: Vec<String> = args.iter().map(|a| a.to_string()).collect();
    let _restore = Restore(TEST_ARGS.replace(Some(args.leak())));
    body()
}

/// Process-wide override for `--rt-screen-trace` / `--no-rt-screen-trace`.
pub fn set_rt_screen_trace(on: bool) {
    RT_SCREEN_TRACE_EXPLICIT.store(if on { 2 } else { 1 }, Ordering::Relaxed);
}

/// Clear any process-wide override (restores CLI / auto-enable resolution).
pub fn clear_rt_screen_trace_override() {
    RT_SCREEN_TRACE_EXPLICIT.store(0, Ordering::Relaxed);
}

/// Thread-local scoped override (for unit tests).
pub fn with_rt_screen_trace<R>(on: bool, body: impl FnOnce() -> R) -> R {
    let old = RT_SCREEN_TRACE_SCOPED.with(|s| s.replace(Some(on)));
    struct Restore(Option<bool>);
    impl Drop for Restore {
        fn drop(&mut self) {
            RT_SCREEN_TRACE_SCOPED.with(|s| s.set(self.0));
        }
    }
    let _restore = Restore(old);
    body()
}

/// Last-wins parser for `--rt-screen-trace` / `--no-rt-screen-trace`.
pub fn rt_screen_trace_last_given<S: AsRef<str>>(args: &[S]) -> Option<bool> {
    args.iter()
        .rev()
        .map(|a| a.as_ref())
        .find(|a| *a == RT_SCREEN_TRACE_SWITCH || *a == NO_RT_SCREEN_TRACE_SWITCH)
        .map(|a| a == RT_SCREEN_TRACE_SWITCH)
}

/// Resolve whether Screen-Trace-First is active: strictly off when `rt_gi_active` is false
/// (so `medium` / `--no-realtime-gi` stays byte-for-byte identical), and auto-on whenever
/// `--rt-gi` is active unless `--no-rt-screen-trace` is the last given switch.
pub fn resolve_rt_screen_trace<S: AsRef<str>>(args: &[S], rt_gi_active: bool) -> bool {
    if !rt_gi_active {
        return false;
    }
    rt_screen_trace_last_given(args).unwrap_or(true)
}

/// Active Screen-Trace-First state for the current process / scoped test override.
pub fn rt_screen_trace_enabled(rt_gi_active: bool) -> bool {
    if !rt_gi_active {
        return false;
    }
    if let Some(scoped) = RT_SCREEN_TRACE_SCOPED.with(|s| s.get()) {
        return scoped;
    }
    match RT_SCREEN_TRACE_EXPLICIT.load(Ordering::Relaxed) {
        1 => false,
        2 => true,
        _ => resolve_rt_screen_trace(process_args(), true),
    }
}

/// Strip `// st:SCREEN_TRACE+` / `// st:SCREEN_TRACE-` / `// st:end` conditional blocks in `rt_gi.wgsl`.
fn strip_screen_trace(src: &str, on: bool) -> String {
    let mut out = String::with_capacity(src.len());
    let mut keep = true;
    for line in src.lines() {
        let trimmed = line.trim();
        if trimmed.starts_with("// lp:") {
            continue;
        }
        if trimmed == "// st:SCREEN_TRACE+" {
            keep = on;
            continue;
        }
        if trimmed == "// st:SCREEN_TRACE-" {
            keep = !on;
            continue;
        }
        if trimmed == "// st:end" {
            keep = true;
            continue;
        }
        if keep {
            out.push_str(line);
            out.push('\n');
        }
    }
    out
}

/// The result's format (rgb irradiance, a the environment's open share) and its depth's.
pub const GI_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
pub const GI_Z_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::R32Float;
const G_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba32Float;
/// The history's moments: frame count, the filter guide's mean and mean square.
const MOMENTS_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba32Float;
/// The filter's 3 x 3 variance sum of the guide (the moments do not change between passes).
const VAR_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::R32Float;
/// The pass's tunables. Defaults are the stage R1 prototype's;
/// the traced scene's own are `rt_scene::RtSceneConfig`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RtGiConfig {
    /// A ray's reach (m).
    pub reach_m: f32,
    /// The ray's origin off the surface along its normal: a constant (m) and per metre of view depth.
    pub origin_m: f32,
    pub origin_per_m: f32,
    /// The share of the rig's open-sky light a hit surface takes (its own sky
    /// visibility is not traced: one bounce).
    pub hit_sky: f32,
    /// The most frames the history averages.
    pub max_frames: f32,
    /// The traced light fades out from this view depth to that (m); past it the rig's.
    pub fade_start_m: f32,
    pub fade_end_m: f32,
    /// The filter's normal power and plane distance scale (m).
    pub normal_power: f32,
    pub plane_m: f32,
    /// A-trous passes (0: none; steps 1, 2, 4, 8).
    pub atrous: u32,
    /// How much of the screen-space occlusion stays on the indirect diffuse (0: replaced).
    pub ssao_keep: f32,
    /// The traced light's weight against the rig's (1: all of it).
    pub weight: f32,
    /// 1: draw the traced diffuse light alone (irradiance x the surface's diffuse
    /// albedo), 2 the open share, 3 the irradiance without the environment.
    pub debug: u32,
}

impl Default for RtGiConfig {
    fn default() -> Self {
        Self { reach_m: 220.0, origin_m: 0.05, origin_per_m: 0.002, hit_sky: 0.74, max_frames: 24.0, fade_start_m: 280.0, fade_end_m: 380.0, normal_power: 32.0, plane_m: 0.25, atrous: 3, ssao_keep: 0.15, weight: 1.0, debug: 0 }
    }
}

impl RtGiConfig {
    pub fn from_env() -> Self {
        Self::default()
    }

    pub fn json(&self) -> serde_json::Value {
        serde_json::json!({
            "reach_m": self.reach_m, "origin_m": self.origin_m, "origin_per_m": self.origin_per_m, "hit_sky": self.hit_sky,
            "max_frames": self.max_frames, "fade_start_m": self.fade_start_m, "fade_end_m": self.fade_end_m,
            "normal_power": self.normal_power, "plane_m": self.plane_m, "atrous": self.atrous, "ssao_keep": self.ssao_keep,
            "weight": self.weight, "debug": self.debug,
        })
    }
}

/// The trace uniform (rt_gi.wgsl `RtTrace`).
#[repr(C)]
#[derive(Clone, Copy, Debug, bytemuck::Pod, bytemuck::Zeroable)]
struct RtTrace {
    cam: [f32; 4],
    fwd: [f32; 4],
    cur_vp: [[f32; 4]; 4],
    prev_vp: [[f32; 4]; 4],
    prev_cam: [f32; 4],
    prev_fwd: [f32; 4],
    params: [f32; 4],
    fade: [f32; 4],
    size: [u32; 4],
    /// lumen/jitter.rs and lumen/probe_rest.rs.
    jitter: [f32; 4],
}

/// What the pass did, for the bench JSON (`RtGi::stats`).
#[derive(Clone, Copy, Debug, Default)]
pub struct RtGiStats {
    pub frames: u64,
    pub traced_frames: u64,
    pub screen_probe_frames: u64,
    /// Encodes with the contact correction in the active filtered gather.
    pub gi_contact_frames: u64,
    pub gi_contact_last: bool,
    pub probe_visibility_frames: u64,
    pub screen_trace_frames: u64,
    /// (`--lumen-fallback-list`) the refused receivers of a recent frame.
    pub fallback_receivers: Option<u32>,
    /// (`--lumen-adaptive-probes`) of a recent frame: the receivers the uniform
    /// grid refused, and the adaptive probes placed for them.
    /// `fallback_receivers` is then what no probe of either kind serves.
    pub adaptive: Option<[u32; 2]>,
    /// (`--lumen-hit-cache`) hits and misses lit in full in a recent frame, of
    /// the probes' rays and of the listed receivers'.
    pub lit_rays: [Option<[u32; 2]>; 2],
    pub encode_ms_sum: f64,
    pub encode_ms_max: f64,
}

impl RtGiStats {
    pub fn json(&self) -> serde_json::Value {
        let mut report = serde_json::json!({
            "frames": self.frames, "traced_frames": self.traced_frames,
            "screen_probe_frames": self.screen_probe_frames,
            "gi_contact_frames": self.gi_contact_frames,
            "probe_visibility_frames": self.probe_visibility_frames,
            "screen_trace_frames": self.screen_trace_frames,
            "encode_cpu_ms_mean": if self.frames > 0 { self.encode_ms_sum / self.frames as f64 } else { 0.0 },
            "encode_cpu_ms_max": self.encode_ms_max,
        });
        if let Some(count) = self.fallback_receivers {
            report["lumen_fallback_receivers"] = count.into();
        }
        if let Some([refused, probes]) = self.adaptive {
            report["lumen_adaptive_refused_receivers"] = refused.into();
            report["lumen_adaptive_probes"] = probes.into();
        }
        for (name, lit) in ["lumen_probe_rays_lit", "lumen_receiver_rays_lit"].into_iter().zip(self.lit_rays) {
            if let Some([hits, misses]) = lit {
                report[name] = serde_json::json!({ "hits": hits, "misses": misses });
            }
        }
        report
    }
}

#[derive(Clone, Copy)]
struct Cam {
    vp: Mat4,
    eye: Vec3,
    fwd: Vec3,
    prev_half: Option<(u32, u32)>,
    proof_epoch: Option<((u64, u64, u64), [u64; 2])>,
}

/// Snapshot of the global lighting state used to detect sharp time-of-day or
/// weather shifts and shorten per-pixel RT-GI temporal history without ghosting.
#[derive(Clone, Copy, Debug)]
struct LightingSnapshot {
    key_dir: Vec3,
    sun_luma: f32,
    sky_luma: f32,
}

impl LightingSnapshot {
    fn from_frame(f: &eo_look::LookFrame) -> Self {
        let luma = |c: eo_look::math::Rgb| (0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]).max(0.0) as f32;
        Self {
            key_dir: Vec3::new(f.key_dir[0] as f32, f.key_dir[1] as f32, f.key_dir[2] as f32).normalize_or_zero(),
            sun_luma: luma(f.key),
            sky_luma: luma(f.hemi_sky) + luma(f.ambient),
        }
    }
}

/// Adaptive temporal responsiveness tracker: keeps steady-state history at exact
/// `base_max_frames` (zero extra noise), and drops effective max frames down to
/// `MIN_ADAPTIVE_FRAMES` during sharp sun/sky shifts so per-pixel GI converges
/// rapidly without ghosting, then exponentially recovers back to `base_max_frames`.
#[derive(Clone, Copy, Debug, Default)]
struct TemporalResponsiveness {
    prev: Option<LightingSnapshot>,
    shift_heat: f32,
}

impl TemporalResponsiveness {
    const MIN_ADAPTIVE_FRAMES: f32 = 3.0;
    const DECAY: f32 = 0.80;

    fn step(&mut self, base_max_frames: f32, cur: LightingSnapshot) -> f32 {
        let stim = if let Some(prev) = self.prev {
            let cos_a = prev.key_dir.dot(cur.key_dir).clamp(-1.0, 1.0);
            let angle_delta = (1.0 - cos_a).max(0.0).sqrt();
            let sun_rel = (cur.sun_luma - prev.sun_luma).abs() / cur.sun_luma.max(prev.sun_luma).max(1e-3);
            let sky_rel = (cur.sky_luma - prev.sky_luma).abs() / cur.sky_luma.max(prev.sky_luma).max(1e-3);
            if sun_rel < 0.04 && sky_rel < 0.04 && angle_delta < 0.025 {
                0.0
            } else {
                ((sun_rel - 0.04) * 2.5)
                    .max((sky_rel - 0.04) * 2.5)
                    .max((angle_delta - 0.025) * 6.0)
                    .clamp(0.0, 1.0)
            }
        } else {
            0.0
        };
        self.prev = Some(cur);
        self.shift_heat = (self.shift_heat * Self::DECAY).max(stim);
        if self.shift_heat < 0.01 {
            self.shift_heat = 0.0;
            return base_max_frames;
        }
        let min_frames = Self::MIN_ADAPTIVE_FRAMES.min(base_max_frames);
        base_max_frames + (min_frames - base_max_frames) * self.shift_heat
    }
}

/// The half-resolution targets and their bind groups (per history parity).
struct Targets {
    size: (u32, u32),
    gi_view: wgpu::TextureView,
    z_view: wgpu::TextureView,
    moments: [wgpu::TextureView; 2],
    choice: Option<wgpu::TextureView>,
    trace: [wgpu::BindGroup; 2],
    probes: Option<Box<lumen::Targets>>,
    fallback_list: Option<lumen::fallback_list::Targets>,
    temporal: [wgpu::BindGroup; 2],
    atrous: [Vec<wgpu::BindGroup>; 2],
    bytes: u64,
}

type FrameBgKey = (
    wgpu::Texture,
    wgpu::Texture,
    Option<wgpu::Texture>,
    Option<wgpu::Texture>,
    Option<[wgpu::TextureView; 3]>,
    Option<wgpu::TextureView>,
);

#[derive(Default)]
struct State {
    frame: u32,
    /// The camera and secondary lights the history in these targets was made with.
    made: Option<Cam>,
    lighting: lumen::hit_cache::ViewLightHistory,
    temporal_resp: TemporalResponsiveness,
    targets: Option<Targets>,
    /// Cached per-parity frame bind groups (two slots so ping-ponging `prev_hdr` creates zero bind groups after warm-up).
    frame_bg: [Option<(FrameBgKey, wgpu::BindGroup)>; 2],
    /// Active DRS sub-rectangle inside the full-size targets (`None` when DRS is off).
    active_size: Option<(u32, u32)>,
    stats: RtGiStats,
    // Capture and availability at the most recently submitted guarded pass.
    last_history: Option<(bool, bool)>,
    last_probes: Option<lumen::probe_filter::Submission>,
}

// The legacy trace rejects a 1x1 stand-in. Lumen replaces its candidate
// and also requires the shared screen-depth hierarchy for this view.
fn reads_previous_color(lumen: bool, hierarchy: bool, extent: Option<(u32, u32)>) -> bool {
    (!lumen || hierarchy) && extent.is_some_and(|(w, h)| w > 1 && h > 1)
}

impl State {
    // Only an actual GI draw consumes the snapshot. An editor or room edit
    // invalidates reprojection and the probe guide together, without
    // resetting the frame index shared with the world-space hit cells.
    fn prior_gather(&mut self, cur: Cam, sources: lumen::hit_cache::LocalSources) -> Result<Cam, &'static str> {
        self.lighting.previous(sources, self.made, |p| {
            crate::camera::history_continues(p.vp, p.eye, cur.vp, cur.eye)
        })
    }

    fn invalidate(&mut self) {
        self.frame = 0;
        self.made = None;
        self.temporal_resp = TemporalResponsiveness::default();
        self.last_history = None;
        self.last_probes = None;
        self.stats.adaptive = None;
        self.stats.gi_contact_last = false;
    }
}

/// The pass (made only with the option and a device with ray queries).
pub struct RtGi {
    pub config: RtGiConfig,
    has_radiance_cache: bool,
    native_cache: bool,
    lite: bool,
    sample_choice: bool,
    restir_gather: bool,
    pub(crate) contact_compiled: bool,
    pub screen_trace: bool,
    pub(crate) directional: bool,
    device: wgpu::Device,
    queue: wgpu::Queue,
    trace_buf: wgpu::Buffer,
    step_bufs: Vec<wgpu::Buffer>,
    bgl_frame: wgpu::BindGroupLayout,
    bgl_trace: wgpu::BindGroupLayout,
    bgl_temporal: wgpu::BindGroupLayout,
    bgl_atrous: wgpu::BindGroupLayout,
    trace: wgpu::ComputePipeline,
    probes: Option<Box<lumen::Pass>>,
    probe_visibility: bool,
    isolated_gather: bool,
    fallback_list: Option<lumen::fallback_list::FallbackList>,
    /// (`--lumen-hit-cache`) the light both sets of rays share.
    hit_cells: Option<std::sync::Arc<lumen::hit_cache::Cells>>,
    screen_fallback: Option<lumen::screen::Frame>,
    hair: Option<hair::Hair>,
    temporal: wgpu::ComputePipeline,
    /// (`--traced-near-hits`) the same pass with its history proof on the near query.
    temporal_near: Option<wgpu::ComputePipeline>,
    history: Option<[wgpu::Buffer; 2]>,
    atrous: wgpu::ComputePipeline,
    state: Mutex<State>,
    /// Bytes allocated on the GPU (uniforms; the targets are `target_bytes`).
    pub bytes: u64,
}

/// The trace's shader source (compiled with ray queries).
pub fn shader_source() -> String {
    receiver_source(false)
}

fn receiver_source(sample_choice: bool) -> String {
    let raw = crate::wgsl!("rt_gi.wgsl");
    let lite = final_gather::lite();
    let field = lite.then(|| final_gather::specialize(raw));
    let source = field.as_deref().unwrap_or(raw);
    if sample_choice {
        return assemble(&final_gather::record_choice(source.to_owned(), lite), true, None);
    }
    assemble(source, true, None)
}

pub(crate) fn lumen_source(trace: bool, inspect: bool) -> String {
    let source = crate::room_edge_light::gather(crate::room_shared_weights::specialize(crate::room_window_rays::specialize(crate::thin_cloth::specialize(crate::class_turns::specialize(crate::even_classes::specialize(lumen::probe_filter::specialize(lumen::jitter::specialize(assemble(
        &lumen::shader(crate::wgsl!("rt_gi.wgsl"), trace, inspect),
        !trace,
        lumen_probe_visibility_enabled().then_some(inspect),
    )))))))));
    let source = crate::gi_contact::gather(source);
    if trace && crate::people_hero::hero_features().strand_hair {
        hair::inject(source)
    } else {
        source
    }
}

fn assemble(raw: &str, receiver: bool, guarded: Option<bool>) -> String {
    let features = crate::look::shader_features();
    let screen_trace = rt_screen_trace_enabled(features.rt_gi);
    let specialized = lumen::scene::radiosity::select_receiver(raw);
    let specialized = crate::radiance_cache::native::receiver(&specialized);
    let mut pass = strip_screen_trace(&specialized, screen_trace);
    if features.rt_gi && !features.path_trace && lumen_screen_trace_enabled() {
        lumen::screen::inject_gi(&mut pass, screen_trace, receiver, guarded);
    }
    if features.radiance_cache {
        pass = format!("{}\n{}", crate::radiance_cache::sample_wgsl_at(3), pass);
    }
    crate::rt_scene::module_source(&pass)
}

pub(crate) fn target(device: &wgpu::Device, label: &str, size: (u32, u32), format: wgpu::TextureFormat, usage: wgpu::TextureUsages) -> wgpu::TextureView {
    device
        .create_texture(&wgpu::TextureDescriptor {
            label: Some(label),
            size: wgpu::Extent3d { width: size.0, height: size.1, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: usage | wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        })
        .create_view(&Default::default())
}

impl RtGi {
    #[cfg(test)]
    pub(crate) fn probe_aim_built(&self) -> bool {
        self.probes.as_ref().is_some_and(|p| p.aim.is_some())
    }

    pub(crate) fn gi_contact_active(&self) -> bool {
        self.stats().gi_contact_last
    }

    pub(crate) fn probe_filter_built(&self) -> bool {
        self.probes.as_ref().is_some_and(|p| p.filter.is_some())
    }

    /// (`--lumen-hit-cache`) the cells that hold the light of ray hits.
    pub(crate) fn hit_cells(&self) -> Option<&std::sync::Arc<lumen::hit_cache::Cells>> { self.hit_cells.as_ref() }

    pub(crate) fn invalidate_lumen_history(&self) {
        self.state.lock().unwrap().invalidate();
    }

    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue, scene: &RtScene) -> Self {
        Self::new_with_radiance_cache(device, queue, scene, None)
    }

    /// Construct the RTGI pass, optionally binding the 3-cascade DDGI radiance cache
    /// at `@group(3)` when `ShaderFeatures::radiance_cache` is compiled in.
    pub fn new_with_radiance_cache(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        scene: &RtScene,
        rc_bgl: Option<&wgpu::BindGroupLayout>,
    ) -> Self {
        let config = RtGiConfig::from_env();
        let features = crate::look::shader_features();
        let has_radiance_cache = features.radiance_cache && rc_bgl.is_some();
        let screen_trace = rt_screen_trace_enabled(features.rt_gi);
        let uni = wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST;
        let trace_buf = device.create_buffer(&wgpu::BufferDescriptor { label: Some("rt-gi-trace"), size: std::mem::size_of::<RtTrace>() as u64, usage: uni, mapped_at_creation: false });
        // the a-trous steps (x the step, y 1 on the last pass, z the pass).
        let passes = config.atrous.max(1);
        let step_bufs = (0..passes)
            .map(|k| {
                let step = if config.atrous == 0 { 0 } else { 1u32 << k };
                let last = (k + 1 == passes) as u32;
                device.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: Some("rt-gi-step"), contents: bytemuck::cast_slice(&[step, last, k, 0u32]), usage: wgpu::BufferUsages::UNIFORM })
            })
            .collect();

        let entry = |vis| move |binding, ty| wgpu::BindGroupLayoutEntry { binding, visibility: vis, ty, count: None };
        let e = entry(wgpu::ShaderStages::COMPUTE);
        let ubuf = wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None };
        let tex = wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable: false }, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false };
        let depth_tex = wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Depth, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false };
        let store = |format| wgpu::BindingType::StorageTexture { access: wgpu::StorageTextureAccess::WriteOnly, format, view_dimension: wgpu::TextureViewDimension::D2 };
        let directional = features.surface_lighting;
        let mut frame_entries = vec![e(0, ubuf), e(1, depth_tex), e(2, tex)];
        if directional {
            frame_entries.push(e(3, tex));
        }
        let screen_fallback =
            (features.rt_gi && !features.path_trace && lumen_screen_trace_enabled())
                .then(|| lumen::screen::Frame::unavailable(device));
        if screen_trace || screen_fallback.is_some() {
            frame_entries.push(e(4, tex));
        }
        if screen_fallback.is_some() {
            frame_entries.extend(lumen::screen::layout_entries(5));
        }
        let hair = (features.rt_gi && !features.path_trace && lumen_screen_probes_enabled()
            && crate::people_hero::hero_features().strand_hair).then(|| {
                frame_entries.extend([e(8, depth_tex), e(9, tex), e(10, ubuf)]);
                hair::Hair::new(device)
            });
        let bgl_frame = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some("rt-gi-bgl-frame"), entries: &frame_entries });
        // An independent directional moment reuses the existing cosine rays.
        // The z target is scratch until the last filter pass writes depth.
        let mut trace_entries = vec![e(4, store(GI_FORMAT)), e(5, store(G_FORMAT))];
        let mut temporal_entries = vec![e(0, tex), e(1, tex), e(2, tex), e(3, tex), e(8, tex), e(4, store(GI_FORMAT)), e(5, store(MOMENTS_FORMAT))];
        let mut filter_entries = vec![e(0, tex), e(1, tex), e(2, tex), e(4, store(GI_FORMAT)), e(7, ubuf)];
        temporal_entries.push(e(11, store(wgpu::TextureFormat::R32Float)));
        filter_entries.push(e(12, tex));
        // Legacy layouts reserve these two slots. The current variance
        // estimate is computed inline from moments. The guarded path
        // dedicates the spare slot to a two-channel visibility mask.
        let guard = features.rt_gi
            && !features.path_trace
            && lumen_screen_probes_enabled()
            && lumen_probe_visibility_enabled();
        let restir_gather = guard && restir_gather::selected() && restir_gather::supported(&device.limits());
        if restir_gather {
            trace_entries.push(e(restir_gather::BINDING, wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: false },
                has_dynamic_offset: false,
                min_binding_size: None,
            }));
        }
        let history = guard.then(|| scene.history_buffers()).flatten();
        if history.is_some() {
            temporal_entries.extend([20, 21].map(|i| e(i, wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: true },
                has_dynamic_offset: false,
                min_binding_size: None,
            })));
        }
        let support_format = if guard { wgpu::TextureFormat::Rg32Float } else { VAR_FORMAT };
        filter_entries.extend([e(13, store(support_format)), e(14, tex)]);
        let sample_choice = final_gather::sample_choice();
        if guard || sample_choice {
            trace_entries.push(e(13, store(support_format)));
        }
        if guard {
            temporal_entries.extend([e(14, tex), e(18, tex)]);
        }
        if directional {
            let moment = e(
                6,
                store(if guard {
                    wgpu::TextureFormat::Rgba32Float
                } else {
                    wgpu::TextureFormat::Rg32Float
                }),
            );
            trace_entries.push(moment);
            temporal_entries.extend([moment, e(9, tex), e(10, tex)]);
            filter_entries.extend([moment, e(9, tex)]);
        } else {
            filter_entries.push(e(
                6,
                store(if guard {
                    wgpu::TextureFormat::Rgba32Float
                } else {
                    GI_Z_FORMAT
                }),
            ));
        }
        let layout = |label, entries: &[_]| device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some(label), entries });
        let rc_layout = rc_bgl.filter(|_| has_radiance_cache);
        let screen_probes = features.rt_gi && !features.path_trace && lumen_screen_probes_enabled();
        let hit_cells = (screen_probes && has_radiance_cache).then(|| lumen::hit_cache::Cells::new(device)).flatten();
        let probes = screen_probes
            .then(|| {
                Box::new(lumen::Pass::new(
                    device,
                    scene,
                    &bgl_frame,
                    e(4, store(GI_FORMAT)),
                    rc_layout,
                    hit_cells.as_ref(),
                ))
            });
        if probes.is_some() {
            trace_entries.push(e(0, tex));
        }
        let bgl_trace = layout("rt-gi-bgl-trace", &trace_entries);
        let bgl_temporal = layout("rt-gi-bgl-temporal", &temporal_entries);
        let bgl_atrous = layout("rt-gi-bgl-atrous", &filter_entries);
        let source = if probes.is_some() {
            let source = lumen_source(false, false);
            if restir_gather { restir_gather::specialize(source) } else { source }
        } else {
            receiver_source(sample_choice)
        };
        let source = crate::room_smooth::atrous(crate::room_light_frames::temporal(source));
        let temporal_source = history.as_ref().map(|_| lumen::history::source(source.clone()));
        let near_source = temporal_source.as_ref().filter(|_| crate::rt_near::build())
            .map(|code| crate::rt_near::temporal(code.clone()));
        let separate = temporal_source.map(|code| device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("GI static history visibility"),
            source: wgpu::ShaderSource::Wgsl(code.into()),
        }));
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("rt_gi.wgsl"),
            source: wgpu::ShaderSource::Wgsl(source.into()),
        });
        let pipe = |label: &str, bgl: &wgpu::BindGroupLayout, with_rc: bool| {
            let layouts: Vec<Option<&wgpu::BindGroupLayout>> = if with_rc {
                vec![Some(scene.bind_group_layout()), Some(&bgl_frame), Some(bgl), rc_bgl]
            } else {
                vec![Some(scene.bind_group_layout()), Some(&bgl_frame), Some(bgl)]
            };
            let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some(label), bind_group_layouts: &layouts, immediate_size: 0 });
            let module = if label == "rt_temporal" { separate.as_ref().unwrap_or(&module) } else { &module };
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor { label: Some(label), layout: Some(&layout), module, entry_point: Some(label), compilation_options: Default::default(), cache: None })
        };
        let trace = pipe("rt_trace", &bgl_trace, has_radiance_cache);
        // Only the guarded isolated gather has refused receivers to move.
        let experiment = lumen::speed::Experiment::fallback_list();
        // A single receiver dispatch owns each proposal slot. Refused
        // receivers still run the same isolated fallback in that dispatch.
        let fallback_list = (!restir_gather && probes.is_some() && guard && lumen::isolated::enabled() && experiment.build())
            .then(|| {
                lumen::fallback_list::FallbackList::new(
                    device, experiment, scene, &bgl_frame, &trace_entries,
                    rc_bgl.filter(|_| has_radiance_cache), hit_cells.as_ref(), &lumen_source(false, false),
                )
            });
        let adaptive = lumen::speed::Experiment::adaptive_probes();
        if adaptive.launched() && fallback_list.is_none() && screen_probes {
            eprintln!("lumen adaptive probes: needs --lumen-fallback-list and the isolated gather; off");
        }
        let fallback_list = fallback_list.map(|mut list| {
            if adaptive.build() {
                list.adaptive = Some(lumen::adaptive::Adaptive::new(
                    device, adaptive, scene, &bgl_frame, &trace_entries, e(4, store(GI_FORMAT)),
                    rc_bgl.filter(|_| has_radiance_cache), hit_cells.as_ref(), &lumen_source(false, false),
                ));
            }
            list
        });
        let temporal = pipe("rt_temporal", &bgl_temporal, false);
        let temporal_near = near_source.map(|code| {
            let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("GI static history visibility, near hits"),
                source: wgpu::ShaderSource::Wgsl(code.into()),
            });
            let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("rt_temporal"),
                bind_group_layouts: &[Some(scene.bind_group_layout()), Some(&bgl_frame), Some(&bgl_temporal)],
                immediate_size: 0,
            });
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("rt_temporal"), layout: Some(&layout), module: &module,
                entry_point: Some("rt_temporal"), compilation_options: Default::default(), cache: None,
            })
        });
        let atrous = pipe("rt_atrous", &bgl_atrous, false);
        Self {
            config,
            has_radiance_cache,
            native_cache: has_radiance_cache && crate::radiance_cache::native::active(),
            lite: has_radiance_cache && final_gather::lite(),
            sample_choice,
            restir_gather,
            contact_compiled: screen_probes && crate::gi_contact::active(),
            screen_trace,
            directional,
            device: device.clone(),
            queue: queue.clone(),
            trace_buf,
            step_bufs,
            bgl_frame,
            bgl_trace,
            bgl_temporal,
            bgl_atrous,
            trace,
            probe_visibility: guard,
            isolated_gather: guard && lumen::isolated::enabled(),
            fallback_list,
            hit_cells,
            screen_fallback,
            hair,
            probes,
            temporal,
            temporal_near,
            history,
            atrous,
            state: Mutex::new(State::default()),
            bytes: 512,
        }
    }

    /// Set the active DRS render sub-rectangle (`None` when DRS is off or at full scale).
    /// Targets stay allocated at the full depth size (zero reallocation).
    pub fn set_active_size(&self, active: Option<(u32, u32)>) {
        let mut st = self.state.lock().unwrap();
        if st.active_size != active {
            // Guided plans and child placements address one active viewport.
            st.last_probes = None;
            st.stats.adaptive = None;
            st.stats.gi_contact_last = false;
            if self.probe_visibility {
                // Packed donor rows are only comparable within one extent.
                st.made = None;
            }
        }
        st.active_size = active;
    }

    pub fn stats(&self) -> RtGiStats {
        self.state.lock().unwrap().stats
    }

    /// Pipeline attachment and allocation are distinct from a submitted gather.
    pub fn lumen_screen_probes_active(&self) -> bool {
        self.probes.is_some()
    }

    pub(crate) fn history_active(&self) -> bool { self.history.is_some() }

    pub(crate) fn history_report(&self, capture: (u64, bool), object_bytes: u64) -> serde_json::Value {
        let state = self.state.lock().unwrap().last_history;
        let opaque = self.uses_prior_opaque();
        serde_json::json!({
            "guard": self.probe_visibility,
            "static_centers_supported": lumen::history::Owners::supported(&self.device.limits(), object_bytes),
            "static_centers_bound": self.history_active(),
            "owner_table_bytes": self.history.as_ref().map_or(0, |b| b[0].size()),
            "stable_epoch": state.filter(|_| self.history_active()).map(|s| s.0),
            "pre_resolve_color": opaque,
            "color_bytes": capture.0,
            "prior_color_available": state.filter(|_| opaque).map(|s| s.1),
            "next_color_ready": opaque.then_some(capture.1),
            "color_copy_bytes_read_plus_written": if opaque && capture.1 { 2 * capture.0 } else { 0 },
            "scope": "GI only. A ready opaque snapshot can be used next frame after continuity and depth checks. Reuse requires a matching static Model, side, primitive, material and a clear segment. Kit, streamed and moving geometry cannot qualify."
        })
    }

    pub(crate) fn uses_prior_opaque(&self) -> bool {
        self.probe_visibility && self.screen_fallback.is_some()
    }

    pub fn lumen_restir_gather_active(&self) -> bool {
        self.restir_gather
    }

    pub fn lumen_lite_active(&self) -> bool {
        self.lite
    }

    pub fn lumen_isolated_gather_active(&self) -> bool {
        self.isolated_gather
    }

    pub fn lumen_probe_visibility_active(&self) -> bool {
        self.probe_visibility
    }

    pub fn lumen_screen_trace_active(&self) -> bool {
        self.screen_fallback.is_some()
    }

    fn visibility_bytes(&self, pixels: u64) -> u64 {
        if !self.probe_visibility { return 0; }
        let support = 2 * 8 - 4;
        let depth = if self.directional { 3 * (16 - 8) } else { 16 - 4 };
        pixels * (support + depth)
    }

    /// Incremental storage of the atlas and, when active, the donor,
    /// ownership, and depth targets (including the widened stand-in).
    pub fn lumen_screen_probe_bytes(&self) -> u64 {
        self.state.lock().unwrap().targets.as_ref().map_or(0, |t| {
            t.probes.as_ref().map_or(0, |p| {
                p.bytes + self.visibility_bytes(u64::from(t.size.0) * u64::from(t.size.1))
                    + if self.restir_gather { restir_gather::bytes(&self.device.limits(), t.size) } else { 0 }
                    + if self.probe_visibility { 4 } else { 0 }
            })
        })
    }

    /// Bytes of the targets (once made), including any screen probes.
    pub fn target_bytes(&self) -> u64 {
        self.state.lock().unwrap().targets.as_ref().map(|t| t.bytes).unwrap_or(0)
    }

    fn make_targets(&self, size: (u32, u32), full: (u32, u32)) -> Targets {
        let d = &self.device;
        let s = wgpu::TextureUsages::STORAGE_BINDING;
        let cur = target(d, "rt-gi-sample", size, GI_FORMAT, s);
        let g = [target(d, "rt-gi-g0", size, G_FORMAT, s), target(d, "rt-gi-g1", size, G_FORMAT, s)];
        let hist = [target(d, "rt-gi-hist0", size, GI_FORMAT, s), target(d, "rt-gi-hist1", size, GI_FORMAT, s)];
        let cnt = [target(d, "rt-gi-moments0", size, MOMENTS_FORMAT, s), target(d, "rt-gi-moments1", size, MOMENTS_FORMAT, s)];
        // The temporal dispatch finishes reading the raw trace before the
        // first filter writes. Reuse it and spend half the saved space on
        // the shared f32 sky term, leaving both histories untouched.
        let scratch = cur.clone();
        let ping = [scratch, target(d, "rt-gi-b", size, GI_FORMAT, s)];
        let sky = target(d, "rt-gi-sky", size, wgpu::TextureFormat::R32Float, s);
        let support_format = if self.probe_visibility { wgpu::TextureFormat::Rg32Float } else { VAR_FORMAT };
        let var = target(
            d,
            if self.probe_visibility {
                "GI verified donor support"
            } else {
                "rt-gi-variance"
            },
            size,
            support_format,
            s,
        );
        // bound where a pass neither writes nor reads the variance sum
        let var_stand_in = target(d, "rt-gi-variance-stand-in", (1, 1), support_format, s);
        // One support image per temporal parity. Probe positions jitter,
        // so compare neighbors on the same image, never across frames.
        let second = self
            .probe_visibility
            .then(|| target(d, "GI second donor support", size, support_format, s));
        let masks = [&var, second.as_ref().unwrap_or(&var)];
        let out = target(d, "rt-gi", size, GI_FORMAT, s);
        let z_format = if self.probe_visibility {
            wgpu::TextureFormat::Rgba32Float
        } else if self.directional {
            wgpu::TextureFormat::Rg32Float
        } else {
            GI_Z_FORMAT
        };
        let z = target(d, "rt-gi-z", size, z_format, s);
        let angular = self.directional.then(|| ["rt-gi-direction0", "rt-gi-direction1"].map(|name| target(d, name, size, z_format, s)));
        use wgpu::BindingResource::TextureView as T;
        let bg = |layout: &wgpu::BindGroupLayout, entries: &[wgpu::BindGroupEntry]| d.create_bind_group(&wgpu::BindGroupDescriptor { label: Some("rt-gi-bg"), layout, entries });
        let be = |binding: u32, resource| wgpu::BindGroupEntry { binding, resource };
        let probes = self
            .probes
            .as_ref()
            .map(|pass| Box::new(pass.targets(d, full)));
        let reservoir = self.restir_gather.then(|| restir_gather::history(d, size));
        let trace_entries = [0, 1].map(|p| {
            let mut entries = vec![be(4, T(&cur)), be(5, T(&g[p]))];
            if let Some(history) = &reservoir {
                entries.push(be(restir_gather::BINDING, history.as_entire_binding()));
            }
            if self.directional {
                entries.push(be(6, T(&z)));
            }
            if self.sample_choice {
                entries.push(be(13, T(&var)));
            }
            if let Some((pass, lp)) = self.probes.as_ref().zip(probes.as_ref()) {
                entries.push(be(0, T(pass.read(lp))));
                if self.probe_visibility {
                    entries.push(be(13, T(masks[p])));
                }
            }
            entries
        });
        let trace = [0, 1].map(|p| bg(&self.bgl_trace, &trace_entries[p]));
        let fallback_list = self.fallback_list.as_ref().and_then(|f| {
            // The same outputs by view, for buffers made at a later frame.
            let views = [0, 1].map(|p| {
                let mut views = vec![(4u32, cur.clone()), (5, g[p].clone())];
                if self.directional {
                    views.push((6, z.clone()));
                }
                if let Some((pass, lp)) = self.probes.as_ref().zip(probes.as_ref()) {
                    views.push((0, pass.read(lp).clone()));
                    if self.probe_visibility {
                        views.push((13, masks[p].clone()));
                    }
                }
                views
            });
            f.targets(d, size, &trace_entries, views, full)
        });
        let temporal = [0, 1].map(|p| {
            let mut entries = vec![be(0, T(&cur)), be(1, T(&g[p])), be(2, T(&g[1 - p])), be(3, T(&hist[1 - p])), be(8, T(&cnt[1 - p])), be(4, T(&hist[p])), be(5, T(&cnt[p]))];
            entries.push(be(11, T(&sky)));
            if self.probe_visibility {
                entries.extend([be(14, T(masks[p])), be(18, T(masks[1 - p]))]);
            }
            if let Some(pair) = &angular {
                entries.extend([be(6, T(&pair[p])), be(9, T(&z)), be(10, T(&pair[1 - p]))]);
            }
            if let Some([owners, objects]) = &self.history {
                entries.extend([be(20, owners.as_entire_binding()), be(21, objects.as_entire_binding())]);
            }
            bg(&self.bgl_temporal, &entries)
        });
        let passes = self.step_bufs.len();
        let atrous = [0, 1].map(|p| {
            let mut src = &hist[p];
            let mut v = vec![];
            for k in 0..passes {
                let dst = if k + 1 == passes { &out } else { &ping[k % 2] };
                let mut entries = vec![be(0, T(src)), be(1, T(&g[p])), be(2, T(&cnt[p])), be(4, T(dst)), be(6, T(&z)), be(7, self.step_bufs[k].as_entire_binding())];
                entries.push(be(12, T(&sky)));
                let (var_out, var_in) = if k == 0 && !self.probe_visibility {
                    (&var, &var_stand_in)
                } else {
                    (&var_stand_in, masks[p])
                };
                entries.extend([be(13, T(var_out)), be(14, T(var_in))]);
                if let Some(pair) = &angular {
                    entries.push(be(9, T(&pair[p])));
                }
                v.push(bg(&self.bgl_atrous, &entries));
                src = dst;
            }
            v
        });
        let px = size.0 as u64 * size.1 as u64;
        let bytes = px
            * (8 + 2 * 16
                + 2 * 8
                + 2 * 16
                + 8
                + 4
                + 8
                + 4
                + 4
                + if self.directional { 20 } else { 0 });
        // Two RG32F support planes replace one R32F plane. Guarded
        // depth (+ angular when active) widens to RGBA32F. Keep the
        // corner key and full-rate ownership exact through all passes.
        let bytes = bytes + support_format.block_copy_size(None).unwrap() as u64;
        let bytes = bytes + self.visibility_bytes(px) + reservoir.as_ref().map_or(0, wgpu::Buffer::size);
        let bytes = bytes + probes.as_ref().map_or(0, |p| p.bytes);
        Targets {
            size,
            gi_view: out,
            z_view: z,
            moments: cnt,
            choice: self.sample_choice.then(|| var.clone()),
            trace,
            probes,
            fallback_list,
            temporal,
            atrous,
            bytes,
        }
    }

    /// The frame's pass, after the city's opaque pass (its depth and G-buffer
    /// stored) and the scene's `update`: trace, temporal and a-trous at half
    /// resolution (`lighting::Q_RT_GI`; the BLAS and TLAS builds are outside
    /// it). Returns the result and its view depth for the composite, or None
    /// when nothing was traced (the rig's light stays).
    pub fn encode(&self, enc: &mut wgpu::CommandEncoder, scene: &RtScene, look: &crate::look::LookGpu, depth: &wgpu::TextureView, gb_n: &wgpu::TextureView, ts: lighting::Ts<'_>) -> Option<(wgpu::TextureView, wgpu::TextureView)> {
        self.encode_with_rc(enc, scene, look, depth, gb_n, None, ts)
    }

    /// Same as [`Self::encode`], binding the DDGI radiance cache sample bind group at `@group(3)`
    /// when `ShaderFeatures::radiance_cache` is active.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_with_rc(
        &self,
        enc: &mut wgpu::CommandEncoder,
        scene: &RtScene,
        look: &crate::look::LookGpu,
        depth: &wgpu::TextureView,
        gb_n: &wgpu::TextureView,
        rc_bg: Option<&wgpu::BindGroup>,
        ts: lighting::Ts<'_>,
    ) -> Option<(wgpu::TextureView, wgpu::TextureView)> {
        let sources = lumen::hit_cache::ViewSources::new(lumen::hit_cache::local_sources(look, scene.regional));
        self.encode_with_finish(enc, scene, look, depth, gb_n, None, rc_bg, ts, None, None, None, None, None, &sources)
    }

    /// The opaque reflection buffer holds the final perceptual roughness.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode_with_finish(
        &self,
        enc: &mut wgpu::CommandEncoder,
        scene: &RtScene,
        look: &crate::look::LookGpu,
        depth: &wgpu::TextureView,
        gb_n: &wgpu::TextureView,
        finish: Option<&wgpu::TextureView>,
        rc_bg: Option<&wgpu::BindGroup>,
        ts: lighting::Ts<'_>,
        probe_ts: lighting::Ts<'_>,
        screen: Option<&lumen::screen::Frame>,
        samples: Option<&crate::light_samples::Samples>,
        object_epoch: Option<[u64; 2]>,
        groom_start: Option<(&crate::people_strands::PeopleStrandsGpu, u64)>,
        view_sources: &lumen::hit_cache::ViewSources,
    ) -> Option<(wgpu::TextureView, wgpu::TextureView)> {
        let t0 = std::time::Instant::now();
        let mut guard = self.state.lock().unwrap();
        let st: &mut State = &mut guard;
        st.stats.frames += 1;
        st.stats.adaptive = None;
        st.stats.gi_contact_last = false;
        st.last_history = None;
        let last_probes = st.last_probes.take();
        let dt = depth.texture();
        let alloc_full = (dt.width(), dt.height());
        let usable = dt.sample_count() == 1 && dt.usage().contains(wgpu::TextureUsages::TEXTURE_BINDING) && dt.format() == crate::DEPTH_FORMAT && gb_n.texture().width() == alloc_full.0 && gb_n.texture().height() == alloc_full.1;
        // Missing this frame's atlas binding cannot safely execute a
        // cache-specialized pipeline. Leave the ordinary rig in place.
        let cam = look.current_camera().filter(|_| usable && scene.live() && (!self.lite || rc_bg.is_some()));
        let Some((vp, eye, fwd, _)) = cam else {
            st.made = None;
            lighting::empty_span(enc, ts, lighting::Q_RT_GI, "rt-gi (idle)");
            return None;
        };
        let cfg = self.config;

        let alloc_half = ((alloc_full.0 / 2).max(1), (alloc_full.1 / 2).max(1));
        if st.targets.as_ref().is_none_or(|t| {
            t.size != alloc_half || t.probes.as_ref().is_some_and(|p| p.full != alloc_full)
        }) {
            st.targets = Some(self.make_targets(alloc_half, alloc_full));
            st.made = None;
        }
        let size_full = st.active_size.map_or(alloc_full, |(w, h)| (w.clamp(1, alloc_full.0.max(1)), h.clamp(1, alloc_full.1.max(1))));
        let size = ((size_full.0 / 2).max(1), (size_full.1 / 2).max(1));
        let cur = Cam {
            vp, eye, fwd, prev_half: st.active_size.map(|_| size),
            proof_epoch: self.history.is_some()
                .then(|| scene.lumen_generation())
                .and_then(|(live,epoch)| live.then_some(epoch)).zip(object_epoch),
        };
        // GI-only configurations have no specular target and never consume
        // the angular component. Reuse the normal binding in that case.
        let finish = self.directional.then(|| finish.unwrap_or(gb_n));
        let sky_p = look.sky.parity();
        let screen_bound = self
            .screen_fallback
            .as_ref()
            .map(|empty| screen.unwrap_or(empty));
        let prev_hdr = (self.screen_trace || screen_bound.is_some()).then(|| {
            if self.uses_prior_opaque() {
                // The 1x1 stand-in makes the screen route unavailable; the
                // accepted zero-radiance case still requires a real image.
                return screen_bound.and_then(lumen::screen::Frame::prior_opaque)
                    .unwrap_or_else(|| look.sky.dummy_hist.clone());
            }
            look.sky
                .history_view(1 - sky_p)
                .unwrap_or_else(|| look.sky.dummy_hist.clone())
        });
        let bg_slot = if prev_hdr.is_some() { sky_p & 1 } else { 0 };
        let groom = groom_start.and_then(|(g, old)| (g.dom_generation() != old).then_some(g));
        let strands = self.hair.as_ref().map(|h| h.views(groom));
        let key: FrameBgKey = (
            dt.clone(),
            gb_n.texture().clone(),
            finish.map(|v| v.texture().clone()),
            prev_hdr.as_ref().map(|v| v.texture().clone()),
            screen_bound.map(lumen::screen::Frame::key),
            strands.map(|(front, _, _)| front.clone()),
        );
        if st.frame_bg[bg_slot].as_ref().is_none_or(|(k, _)| *k != key) {
            crate::hitch::mark(crate::hitch::Mark::BindGroupCreated, 1);
            let mut entries = vec![
                wgpu::BindGroupEntry { binding: 0, resource: self.trace_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(depth) },
                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(gb_n) },
            ];
            if let Some(view) = finish {
                entries.push(wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(view) });
            }
            if let Some(view) = &prev_hdr {
                entries.push(wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::TextureView(view) });
            }
            if let Some(frame) = screen_bound {
                entries.extend(frame.entries(5));
            }
            if let Some(views) = strands {
                entries.extend(hair::entries(views));
            }
            let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("rt-gi-bg-frame"),
                layout: &self.bgl_frame,
                entries: &entries,
            });
            st.frame_bg[bg_slot] = Some((key, bg));
        }
        st.frame = st.frame.wrapping_add(1);
        let previous_color = reads_previous_color(screen_bound.is_some(), screen.is_some(),
            prev_hdr.as_ref().map(|view| (view.texture().width(), view.texture().height())));
        let sources = view_sources.for_pass(look, scene.regional, previous_color);
        let prev = match st.prior_gather(cur, sources) {
            Ok(old) => Some(old),
            Err(reason) => {
                crate::cache_log::note("gi_history", reason, u64::from(size.0) * u64::from(size.1));
                None
            }
        };
        let max_frames = st.temporal_resp.step(cfg.max_frames, LightingSnapshot::from_frame(&look.frame()));
        // Decide from the real list and this target allocation. An ignored
        // adaptive request must not suppress the uniform grid's filter.
        let list = self.fallback_list.as_ref().filter(|f| {
            f.experiment.active() && st.targets.as_ref().is_some_and(|t| t.fallback_list.is_some())
        });
        let adaptive = list.and_then(|f| f.adaptive.as_ref()).is_some_and(|a| a.experiment.active());
        let filter_mode = if self.probe_filter_built() { lumen::probe_filter::for_list(adaptive) } else { 0. };
        let tr = RtTrace {
            cam: [eye.x, eye.y, eye.z, (st.frame % (1 << 23)) as f32],
            fwd: [fwd.x, fwd.y, fwd.z, cfg.reach_m],
            cur_vp: vp.to_cols_array_2d(),
            prev_vp: prev.map(|p| p.vp.to_cols_array_2d()).unwrap_or([[0.0; 4]; 4]),
            prev_cam: prev.map(|p| p.eye.extend(1.0).to_array()).unwrap_or([0.0; 4]),
            prev_fwd: prev
                .map(|p| {
                    let packed = p.prev_half.map_or(0.0, |(w, h)| (w.min(4095) + h.min(4095) * 4096) as f32);
                    p.fwd.extend(packed).to_array()
                })
                .unwrap_or([0.0; 4]),
            params: [cfg.origin_m, cfg.origin_per_m, cfg.hit_sky, max_frames],
            fade: [cfg.fade_start_m, cfg.fade_end_m, cfg.normal_power, cfg.plane_m],
            size: [size.0, size.1, size_full.0, size_full.1],
            // (z: `--probe-share-rest`'s rule; 0 as it was)
            jitter: {
                let mut j = lumen::jitter::uniform(st.frame as u64);
                j[2] = crate::probe_rest::code();
                // (whole numbers on top of the point: its `fract` drops them exactly)
                j[0] += 2.0 * filter_mode;
                j[1] += crate::even_classes::code();
                j[1] += crate::class_turns::code();
                j[1] += crate::room_shared_weights::for_filter(filter_mode);
                j
            },
        };
        let tr = {
            let mut report = tr;
            if let Some(epoch) = cur.proof_epoch {
                if prev.and_then(|p| p.proof_epoch) == Some(epoch) {
                    report.prev_cam[3] = 2.;
                }
            }
            report
        };
        if self.probe_visibility {
            let prior = self.uses_prior_opaque() && prev.is_some()
                && screen.and_then(lumen::screen::Frame::prior_opaque).is_some();
            st.last_history = Some((tr.prev_cam[3] > 1.5, prior));
        }
        self.queue.write_buffer(&self.trace_buf, 0, bytemuck::bytes_of(&tr));
        crate::uniform_dump::note("rt-gi", bytemuck::bytes_of(&tr));
        let p = (st.frame % 2) as usize;
        let t = st.targets.as_mut().unwrap();
        let groups = (size.0.div_ceil(8), size.1.div_ceil(8));
        let frame = &st.frame_bg[bg_slot].as_ref().unwrap().1;
        let cache = rc_bg.filter(|_| self.has_radiance_cache);
        // The native cache already read the freshly captured cards earlier in this encoder.
        if !self.native_cache || cache.is_none() { scene.refresh_lumen_surface_cache(enc, probe_ts); }
        if let Some(cells) = self.hit_cells.as_ref().filter(|c| c.active()) {
            // Only the native cache has a separate static identity. Its
            // other generation words also change on ordinary actor motion.
            let owner = self.native_cache.then(|| scene.lumen_generation().1.0);
            cells.begin_world(enc, st.frame, owner);
            cells.bounce(&self.device, &self.queue, enc);
            if crate::light_by_cause::launched() {
                let sun = crate::radiance_cache::LightingSnapshot::from_look(look, Vec3::ZERO, false).sun_dir;
                cells.causes(&self.device, &self.queue, enc, sun);
            }
        }
        if let (Some(pipeline), Some(lp)) = (&self.probes, &mut t.probes) {
            let trace_probes = !leaves_out(part::PROBE_TRACE);
            let integrate = !leaves_out(part::INTEGRATE);
            if let Some(hair) = &self.hair {
                hair.active.store(groom.is_some() && trace_probes, Ordering::Relaxed);
            }
            let waves = pipeline.waves.as_ref().filter(|_| crate::rt_waves::active()).and_then(|w| {
                let grid = (lp.full.0.div_ceil(16), lp.full.1.div_ceil(16));
                let targets = lp.waves.get_or_init(|| w.targets(&self.device, &lp.atlas, grid));
                Some((w, targets.as_ref()?))
            });
            // (`--probe-aim-rays`) the same waves, each probe's rays aimed
            let aimed = pipeline.aim.as_ref().filter(|_| lumen::aim::active(waves.is_some()));
            let aimed = aimed.and_then(|a| {
                let grid = (lp.full.0.div_ceil(16), lp.full.1.div_ceil(16));
                let targets = lp.aim.get_or_init(|| a.targets(&self.device, &lp.atlas, grid));
                Some((a, targets.as_ref()?))
            });
            if let Some((a, targets)) = aimed {
                a.reset(enc, targets);
            } else if let Some((w, targets)) = waves {
                w.reset(enc, targets);
            }
            {
                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("Lumen probe trace"),
                    timestamp_writes: lighting::compute_writes(probe_ts, lighting::Q_LUMEN_TRACE),
                });
                pass.set_bind_group(0, scene.bind_group(), &[]);
                pass.set_bind_group(1, frame, &[]);
                if let Some(bg) = cache {
                    pass.set_bind_group(3, bg, &[]);
                }
                let grid = (size_full.0.div_ceil(16), size_full.1.div_ceil(16));
                if !trace_probes {
                } else if let Some((a, targets)) = aimed {
                    a.dispatch(&mut pass, targets, pipeline.cull.active(), grid, st.frame as u64);
                } else if let Some((w, targets)) = waves {
                    w.dispatch(&mut pass, targets, pipeline.cull.active(), grid);
                } else {
                    let culled = pipeline.culled.as_ref().filter(|_| pipeline.cull.active());
                    pass.set_pipeline(culled.unwrap_or(&pipeline.trace));
                    pass.set_bind_group(2, &lp.trace, &[]);
                    pass.dispatch_workgroups(grid.0, grid.1, 1);
                }
            }
            st.stats.lit_rays[0] = match aimed {
                Some((a, targets)) if trace_probes => a.observe(enc, targets, st.stats.frames),
                Some(_) => None,
                None => waves.and_then(|(w, targets)| w.observe(enc, targets)),
            };
            if let Some((filter, (_, group))) = pipeline.filter.as_ref().zip(lp.filtered.as_ref()) {
                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("Lumen probe filter"), timestamp_writes: crate::pass_stamps::stamp("Lumen probe filter").compute() });
                pass.set_bind_group(0, scene.bind_group(), &[]);
                pass.set_bind_group(1, frame, &[]);
                filter.encode(&mut pass, group, (size_full.0.div_ceil(16), size_full.1.div_ceil(16)));
            }
            // (`--room-window-rays`) into the rows below the probes, which the filter leaves alone
            if let Some((aimed, group)) = pipeline.windows.as_ref().zip(lp.windows.as_ref()).filter(|_| scene.openings() > 0) {
                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("Lumen window rays"), timestamp_writes: crate::pass_stamps::stamp("Lumen window rays").compute() });
                pass.set_bind_group(0, scene.bind_group(), &[]);
                pass.set_bind_group(1, frame, &[]);
                if let Some(bg) = cache {
                    pass.set_bind_group(3, bg, &[]);
                }
                pass.set_pipeline(aimed);
                pass.set_bind_group(2, group, &[]);
                pass.dispatch_workgroups(size_full.0.div_ceil(16).div_ceil(8), size_full.1.div_ceil(16).div_ceil(8), 1);
            }
            let split = list.zip(t.fallback_list.as_ref());
            if let Some((f, targets)) = split {
                f.reset(enc, targets);
            }
            {
                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("Lumen probe integrate"),
                    timestamp_writes: lighting::compute_writes(
                        probe_ts,
                        lighting::Q_LUMEN_INTEGRATE,
                    ),
                });
                pass.set_bind_group(0, scene.bind_group(), &[]);
                pass.set_bind_group(1, frame, &[]);
                if let Some(bg) = cache {
                    pass.set_bind_group(3, bg, &[]);
                }
                if !integrate {
                } else if let Some((f, targets)) = split {
                    f.dispatch(&mut pass, targets, p, groups);
                } else {
                    pass.set_pipeline(&self.trace);
                    pass.set_bind_group(2, &t.trace[p], &[]);
                    pass.dispatch_workgroups(groups.0, groups.1, 1);
                }
            }
            st.stats.fallback_receivers = split.and_then(|(f, targets)| f.observe(enc, targets, size));
            st.stats.lit_rays[1] = split.and_then(|(f, targets)| f.observe_hits(enc, targets));
            if trace_probes && integrate {
                let adaptive = adaptive.then(|| {
                    let previous = prev.and(last_probes)
                        .filter(|s| s.waves == waves.is_some() && s.guided_since.is_some() == aimed.is_some())
                        .and_then(|s| s.adaptive);
                    lumen::adaptive::PlacementWindow::at(st.stats.frames, previous)
                });
                if let (Some((f, targets)), Some(window)) = (split, adaptive) {
                    st.stats.adaptive = f.observe_adaptive(enc, targets, window);
                }
                let filtered = if lp.filtered.is_some() { filter_mode as u32 } else { 0 };
                let guided_since = aimed.map(|_| {
                    prev.and(last_probes).and_then(|s| s.guided_since).unwrap_or(st.stats.frames)
                });
                st.last_probes = Some(lumen::probe_filter::Submission {
                    waves: waves.is_some(), guided_since, adaptive, filtered, split: split.is_some(),
                });
                st.stats.gi_contact_last = self.contact_compiled && filtered != 0;
            }
            st.stats.gi_contact_frames += u64::from(st.stats.gi_contact_last);
            st.stats.screen_probe_frames += 1;
            st.stats.probe_visibility_frames += u64::from(self.probe_visibility);
        }
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("rt-gi"), timestamp_writes: lighting::compute_writes(ts, lighting::Q_RT_GI) });
            pass.set_bind_group(0, scene.bind_group(), &[]);
            pass.set_bind_group(1, frame, &[]);
            if self.probes.is_none() {
                pass.set_pipeline(&self.trace);
                pass.set_bind_group(2, &t.trace[p], &[]);
                if let Some(bg) = cache {
                    pass.set_bind_group(3, bg, &[]);
                }
                pass.dispatch_workgroups(groups.0, groups.1, 1);
            }
            if !leaves_out(part::GI_FILTER) {
                let near = self.temporal_near.as_ref().filter(|_| crate::rt_near::active());
                pass.set_pipeline(near.unwrap_or(&self.temporal));
                pass.set_bind_group(2, &t.temporal[p], &[]);
                pass.dispatch_workgroups(groups.0, groups.1, 1);
                pass.set_pipeline(&self.atrous);
                for b in &t.atrous[p] {
                    pass.set_bind_group(2, b, &[]);
                    pass.dispatch_workgroups(groups.0, groups.1, 1);
                }
            }
        }
        if let Some(samples) = samples.filter(|_| !leaves_out(part::GI_FILTER)) {
            // cur aliases filter scratch. Read the actual composite inputs and
            // this dispatch's moments after the final write, before parity flips.
            samples.capture_gi(enc, st.frame, size_full, [&t.gi_view, &t.z_view, &t.moments[p]], t.choice.as_ref());
        }
        let out = (t.gi_view.clone(), t.z_view.clone());
        st.made = Some(cur);
        st.stats.traced_frames += 1;
        st.stats.screen_trace_frames += u64::from(screen_bound.is_some() && screen.is_some());
        let ms = t0.elapsed().as_secs_f64() * 1e3;
        st.stats.encode_ms_sum += ms;
        st.stats.encode_ms_max = st.stats.encode_ms_max.max(ms);
        Some(out)
    }

    /// What the composite takes from a result (rt_composite.rs `RtResult`).
    pub fn composite_input<'a>(&self, result: &'a wgpu::TextureView, z: &'a wgpu::TextureView) -> crate::rt_composite::RtResult<'a> {
        let c = self.config;
        crate::rt_composite::RtResult { result, z, weight: c.weight, fade: (c.fade_start_m, c.fade_end_m), keep: c.ssao_keep, debug: c.debug }
    }

    /// The result's views (tests).
    pub fn result_views(&self) -> Option<(wgpu::TextureView, wgpu::TextureView)> {
        self.state.lock().unwrap().targets.as_ref().map(|t| (t.gi_view.clone(), t.z_view.clone()))
    }
}

#[cfg(test)]
#[path = "rt_gi_bench.rs"]
mod bench;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gi_history_previous_image_requires_the_live_trace_inputs() {
        let real = Some((640, 360));
        assert!(reads_previous_color(false, false, real), "legacy screen trace");
        assert!(reads_previous_color(true, true, real), "Lumen screen trace");
        assert!(!reads_previous_color(true, false, real), "unavailable hierarchy");
        for size in [None, Some((1, 1)), Some((640, 1)), Some((1, 360))] {
            assert!(!reads_previous_color(false, false, size));
            assert!(!reads_previous_color(true, true, size));
        }
    }

    #[test]
    fn gi_history_static_camera_follows_editor_and_room_light_changes_once() {
        use crate::sky::GpuLight;
        use lumen::hit_cache::LocalSources;

        let camera = Cam {
            vp: crate::camera::Camera::new(Vec3::ZERO, 0., 0., 16. / 9.).view_proj(),
            eye: Vec3::ZERO, fwd: Vec3::NEG_Z,
            prev_half: Some((640, 360)), proof_epoch: Some(((7, 9, 2), [5, 0])),
        };
        let lamp = GpuLight {
            pos: [1., 3., 2.], intensity: 300., color: [0.7, 1., 0.8], range: 5.,
            ..Default::default()
        };
        let off = GpuLight { intensity: 0., ..lamp };
        let moved = GpuLight { pos: [1., 2., 4.], ..lamp };
        let mut state = State { frame: 73, ..Default::default() };
        let mut draw = |lights, room| {
            let sources = LocalSources { editor: GpuLight::editor_sources(lights), room };
            let continuous = state.prior_gather(camera, sources).is_ok();
            state.made = Some(camera);
            continuous
        };
        assert!(!draw(vec![], 0));
        assert!(draw(vec![off], 0));
        assert!(!draw(vec![lamp], 0));
        assert!(draw(vec![lamp], 0), "same GPU lamp in a new allocation");
        assert!(!draw(vec![moved], 0));
        assert!(!draw(vec![lamp], 0), "undo");
        assert!(!draw(vec![], 0), "removed");
        assert!(draw(vec![off], 0));
        assert!(!draw(vec![lamp], 0));
        assert!(!draw(vec![], 1), "edit and room switch together");
        assert!(draw(vec![], 1));
        assert!(!draw(vec![], 2));
        assert!(draw(vec![], 2));
        assert_eq!(state.frame, 73);
        assert!(state.prior_gather(Cam { eye: Vec3::X * 100., ..camera },
            LocalSources { editor: None, room: 2 }).err() == Some("camera jump"), "camera cut");
    }

    #[test]
    fn gi_contact_follows_the_selected_diffuse_owner() {
        use crate::look::{ShaderFeatures, with_shader_features};
        use wgpu::naga;
        let f = ShaderFeatures {
            rt_gi: true,
            light_field: true,
            radiance_cache: true,
            rt_contact: true,
            interior_volumes: true,
            interior_pbr: true,
            ..ShaderFeatures::NONE
        };
        with_shader_features(f, || with_lumen_screen_probes(true, || {
            with_lumen_probe_visibility(true, || crate::radiance_cache::with_lumen_radiance_cache(true, || {
                crate::room_contact_shade::with(true, || {
                    let args = ["--gi-contact", "--probe-spatial-filter", "--lumen-lite"];
                    with_process_args(&args, || {
                        assert!(!crate::gi_contact::active());
                        assert!(crate::room_contact_shade::built());
                    });
                    let mut both = args.to_vec();
                    both.push("--lumen-restir-gather");
                    with_process_args(&both, || {
                        assert!(crate::gi_contact::active());
                        assert!(!crate::room_contact_shade::built());
                        let src = restir_gather::specialize(lumen_source(false, false));
                        let module = naga::front::wgsl::parse_str(&src)
                            .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&src)));
                        naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
                            .validate(&module).unwrap_or_else(|e| panic!("{}", e.emit_to_string(&src)));
                    });
                });
            }));
        }));
    }

    /// (`--true-sources`) a 5x5 binomial pass with no brightness stop (the first a-trous pass) over
    /// a field with one spike keeps the mean; the old trace cap (18 at exposure key 1) lost it.
    #[test]
    fn the_true_first_pass_keeps_a_spikes_light() {
        const N: i32 = 17;
        let field = |h: i32, y: i32| if (h, y) == (N / 2, N / 2) { 500.0f64 } else { 0.1 };
        let k = [0.0625, 0.25, 0.375, 0.25, 0.0625];
        let mut total = 0.0;
        for y in 0..N {
            for h in 0..N {
                let (mut sum, mut w_sum) = (0.0, 0.0);
                for dy in -2..=2i32 {
                    for dx in -2..=2i32 {
                        if (0..N).contains(&(h + dx)) && (0..N).contains(&(y + dy)) {
                            let w = k[(dx + 2) as usize] * k[(dy + 2) as usize];
                            sum += field(h + dx, y + dy) * w;
                            w_sum += w;
                        }
                    }
                }
                total += sum / w_sum;
            }
        }
        let rest = (N * N - 1) as f64 * 0.1;
        let (kept, capped) = (total / (rest + 500.0), (rest + 18.0) / (rest + 500.0));
        println!("kept: {kept:.4} under --true-sources, {capped:.4} with the old trace cap");
        assert!((kept - 1.0).abs() < 1e-3 && capped < 0.1);
        let shader = crate::wgsl!("rt_gi.wgsl");
        assert_eq!(shader.matches("1.0, TRUE_SOURCES && step == 1)").count(), 2);
        assert_eq!(shader.matches("!TRUE_SOURCES && ").count(), 3);
    }

    #[test]
    fn uniforms_match_their_wgsl_structs() {
        let span = |src: &str, name: &str| {
            let m = wgpu::naga::front::wgsl::parse_str(src).unwrap_or_else(|e| panic!("{}", e.emit_to_string(src)));
            wgpu::naga::valid::Validator::new(wgpu::naga::valid::ValidationFlags::all(), wgpu::naga::valid::Capabilities::all()).validate(&m).unwrap_or_else(|e| panic!("{}", e.emit_to_string(src)));
            let (_, ty) = m.types.iter().find(|(_, t)| t.name.as_deref() == Some(name)).expect(name);
            let wgpu::naga::TypeInner::Struct { span, .. } = ty.inner else { panic!() };
            span as usize
        };
        assert_eq!(span(&shader_source(), "RtTrace"), std::mem::size_of::<RtTrace>());
        let rc_src = crate::look::with_shader_features(
            crate::look::ShaderFeatures { rt_gi: true, radiance_cache: true, ..crate::look::ShaderFeatures::NONE },
            shader_source,
        );
        assert_eq!(span(&rc_src, "RtTrace"), std::mem::size_of::<RtTrace>());
        assert!(rc_src.contains("rc_sample_irradiance"), "radiance_cache variant must include DDGI sampler");
    }

    #[test]
    fn the_config_reads_its_defaults() {
        let c = RtGiConfig::default();
        let s = crate::rt_scene::RtSceneConfig::default();
        assert!(c.fade_start_m < c.fade_end_m && c.fade_end_m <= s.scene_radius_m, "the traced light fades out inside the traced set");
        assert!(c.reach_m <= s.scene_radius_m);
    }

    #[test]
    fn adaptive_temporal_responsiveness_holds_steady_state_and_flushes_on_lighting_shift() {
        let base = RtGiConfig::default().max_frames;
        let noon = LightingSnapshot { key_dir: Vec3::new(0.2, 0.96, 0.2).normalize(), sun_luma: 10.0, sky_luma: 2.5 };
        let dusk = LightingSnapshot { key_dir: Vec3::new(-0.85, 0.15, 0.5).normalize(), sun_luma: 1.2, sky_luma: 0.4 };
        let mut resp = TemporalResponsiveness::default();

        // Steady-state frames preserve exact base_max_frames (24.0).
        for _ in 0..8 {
            assert_eq!(resp.step(base, noon), base);
        }

        // Sharp time-of-day jump drops effective max_frames immediately to avoid ghosting.
        let jumped = resp.step(base, dusk);
        assert!(jumped <= 4.0, "expected rapid history flush on noon->dusk shift, got {jumped}");

        // Calm frames smoothly recover monotonically back to exact steady-state base_max_frames.
        let mut prev = jumped;
        for _ in 0..30 {
            let cur = resp.step(base, dusk);
            assert!(cur >= prev, "recovery must be monotonic: {prev} -> {cur}");
            prev = cur;
        }
        assert_eq!(prev, base, "steady-state must recover back to exact base_max_frames");
    }

    #[test]
    fn hybrid_radiance_cache_rt_gi_variants_validate_and_conserve_energy() {
        for (name, f) in [
            ("rt_gi_only", crate::look::ShaderFeatures { rt_gi: true, ..crate::look::ShaderFeatures::NONE }),
            ("rt_gi_rc", crate::look::ShaderFeatures { rt_gi: true, radiance_cache: true, ..crate::look::ShaderFeatures::NONE }),
            (
                "realtime_gi_play_look",
                crate::look::ShaderFeatures {
                    rt_gi: true,
                    radiance_cache: true,
                    rt_refine: true,
                    underwater_gi_atten: true,
                    hybrid_reflect: true,
                    interior_volumes: true,
                    station_patina: true,
                    surface_lighting: true,
                    ..crate::look::ShaderFeatures::ALL
                },
            ),
        ] {
            let src = crate::look::with_shader_features(f, shader_source);
            let m = wgpu::naga::front::wgsl::parse_str(&src)
                .unwrap_or_else(|e| panic!("{name}: {}", e.emit_to_string(&src)));
            wgpu::naga::valid::Validator::new(wgpu::naga::valid::ValidationFlags::all(), wgpu::naga::valid::Capabilities::all())
                .validate(&m)
                .unwrap_or_else(|e| panic!("{name}: {e:?}"));
            if f.radiance_cache {
                assert!(src.contains("let rc_w = clamp(rc_mb.a, 0.0, 1.0);"), "{name}: missing clamped DDGI confidence");
                assert!(src.contains("clamp(h.albedo, vec3<f32>(0.0), vec3<f32>(0.92))"), "{name}: missing energy-conserved multi-bounce albedo clamp");
            } else {
                assert!(!src.contains("rc_sample_irradiance"), "{name}: off-state must not sample radiance cache");
            }
        }
    }

    #[test]
    fn screen_trace_switch_resolution_and_off_state_parity() {
        // Strictly off when `--rt-gi` is inactive (medium / `--no-realtime-gi` parity),
        // even if `--rt-screen-trace` is passed explicitly.
        assert!(!resolve_rt_screen_trace::<&str>(&[], false));
        assert!(!resolve_rt_screen_trace(&["--rt-screen-trace"], false));
        assert!(!rt_screen_trace_enabled(false));

        // Auto-on whenever `--rt-gi` is active unless `--no-rt-screen-trace` is last.
        assert!(resolve_rt_screen_trace::<&str>(&[], true));
        assert!(resolve_rt_screen_trace(&["--play-look"], true));
        assert!(!resolve_rt_screen_trace(&["--play-look", "--no-rt-screen-trace"], true));
        assert!(resolve_rt_screen_trace(&["--no-rt-screen-trace", "--rt-screen-trace"], true));
        assert!(!resolve_rt_screen_trace(&["--rt-screen-trace", "--no-rt-screen-trace"], true));

        // Scoped override works when rt_gi is active and never overrides rt_gi=false.
        with_rt_screen_trace(true, || {
            assert!(rt_screen_trace_enabled(true));
            assert!(!rt_screen_trace_enabled(false));
        });
        with_rt_screen_trace(false, || {
            assert!(!rt_screen_trace_enabled(true));
            assert!(!rt_screen_trace_enabled(false));
        });

        // Off-state shader parity: `ShaderFeatures::NONE` (`rt_gi = false`) omits screen-trace
        // bindings and code identically regardless of `--rt-screen-trace`.
        let none_off = crate::look::with_shader_features(crate::look::ShaderFeatures::NONE, || {
            with_rt_screen_trace(false, shader_source)
        });
        let none_on = crate::look::with_shader_features(crate::look::ShaderFeatures::NONE, || {
            with_rt_screen_trace(true, shader_source)
        });
        assert_eq!(none_off, none_on, "rt_gi=false shader must be byte-for-byte identical regardless of screen-trace flag");
        assert!(!none_off.contains("rt_prev_hdr"));
        assert!(!none_off.contains("fn rt_screen_trace("));
    }

    #[test]
    fn screen_trace_importance_guidance_and_variance_denoiser_validate_on_and_off() {
        let variants = [
            (
                "non_directional_gi_sky_guide",
                crate::look::ShaderFeatures {
                    rt_gi: true,
                    radiance_cache: true,
                    rt_refine: true,
                    underwater_gi_atten: true,
                    hybrid_reflect: true,
                    interior_volumes: true,
                    station_patina: true,
                    surface_lighting: false,
                    ..crate::look::ShaderFeatures::ALL
                },
            ),
            ("rt_gi_only", crate::look::ShaderFeatures { rt_gi: true, ..crate::look::ShaderFeatures::NONE }),
            ("rt_gi_rc", crate::look::ShaderFeatures { rt_gi: true, radiance_cache: true, ..crate::look::ShaderFeatures::NONE }),
            (
                "realtime_gi_play_look",
                crate::look::ShaderFeatures {
                    rt_gi: true,
                    radiance_cache: true,
                    rt_refine: true,
                    underwater_gi_atten: true,
                    hybrid_reflect: true,
                    interior_volumes: true,
                    station_patina: true,
                    surface_lighting: true,
                    ..crate::look::ShaderFeatures::ALL
                },
            ),
            (
                "realtime_gi_dynamic_lighting",
                crate::look::ShaderFeatures {
                    rt_gi: true,
                    radiance_cache: true,
                    dynamic_lighting: true,
                    rt_refine: true,
                    surface_lighting: true,
                    ..crate::look::ShaderFeatures::NONE
                },
            ),
        ];

        for (name, f) in variants {
            for screen_trace in [false, true] {
                let src = crate::look::with_shader_features(f, || {
                    with_rt_screen_trace(screen_trace, shader_source)
                });
                let m = wgpu::naga::front::wgsl::parse_str(&src)
                    .unwrap_or_else(|e| panic!("{name} (screen_trace={screen_trace}): {}", e.emit_to_string(&src)));
                wgpu::naga::valid::Validator::new(
                    wgpu::naga::valid::ValidationFlags::all(),
                    wgpu::naga::valid::Capabilities::all(),
                )
                .validate(&m)
                .unwrap_or_else(|e| panic!("{name} (screen_trace={screen_trace}): {e:?}"));

                let (_, ty) = m.types.iter().find(|(_, t)| t.name.as_deref() == Some("RtTrace")).expect("RtTrace");
                let wgpu::naga::TypeInner::Struct { span, .. } = ty.inner else { panic!("RtTrace struct") };
                assert_eq!(span as usize, std::mem::size_of::<RtTrace>(), "{name}: RtTrace layout mismatch");

                if screen_trace {
                    assert!(src.contains("var rt_prev_hdr: texture_2d<f32>;"), "{name}: missing rt_prev_hdr binding");
                    assert!(src.contains("fn rt_screen_trace("), "{name}: missing rt_screen_trace");
                    assert!(src.contains("fn rt_guide_lobe("), "{name}: missing rt_guide_lobe");
                    assert!(src.contains("fn rt_sample_guided("), "{name}: missing rt_sample_guided");
                    assert!(src.contains("let noise_level ="), "{name}: missing variance-guided spatial denoiser");
                } else {
                    assert!(!src.contains("rt_prev_hdr"), "{name}: --no-rt-screen-trace must omit rt_prev_hdr");
                    assert!(!src.contains("fn rt_screen_trace("), "{name}: --no-rt-screen-trace must omit rt_screen_trace");
                    assert!(!src.contains("fn rt_guide_lobe("), "{name}: --no-rt-screen-trace must omit rt_guide_lobe");
                    assert!(!src.contains("let noise_level ="), "{name}: --no-rt-screen-trace must restore baseline atrous");
                }
            }
        }
    }
}
