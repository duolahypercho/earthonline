//! Ray-traced reflections (`--rt-reflect`, stage R3; opt-in, no tier turns it
//! on): one ray a texel at half resolution along the surface's GGX lobe from
//! the G-buffer (rt_composite.rs), through the traced scene (rt_scene.rs);
//! a hit takes its Lambert light, a miss the analytic sky the rig reflects;
//! accumulated over a number of frames that grows with the roughness and
//! filtered as far as the roughness reaches (rt_reflect.wgsl); rt_composite.rs
//! adds it in place of the rig's environment reflection (the sky or probe
//! along the reflection and the screen-space reflection) in the same frame.
//!
//! The half-resolution gather starts on eligible G-buffer receivers up
//! to `max_rough`. It may find a surface on screen or trace against the
//! shared scene, including dynamic proxies and analytic water.
//!
//! The switch: `ShaderFeatures::rt_reflect` composes the G-buffer's hook,
//! values and `fs_rtg` (with `rt_gi`, one G-buffer for both); without either
//! option the shader text, the layouts and every pass are as before
//! (`--no-rt-reflect` is the frame without it). The pass exists only on a
//! device with ray queries (Metal), with a single-sample target.

#[path = "lumen/reflection.rs"]
mod reflection;
mod hit_cache;
mod waves;
#[path = "rt_mirror.rs"]
pub mod mirror;
pub use crate::rt_gi::lumen::speed::{REFLECT_HIT_CACHE_SWITCHES as HIT_CACHE_SWITCHES, REFLECT_WAVES_SWITCHES as WAVES_SWITCHES};
pub use reflection::{HEMISPHERE_SWITCHES, lumen_reflections_enabled, set_lumen_reflections, with_lumen_reflections};
pub const LUMEN_REFLECTION_SWITCH: &str = "--lumen-reflections";
pub const NO_LUMEN_REFLECTION_SWITCH: &str = "--no-lumen-reflections";
pub const LUMEN_REFLECTION_SWITCHES: [&str; 2] = [LUMEN_REFLECTION_SWITCH, NO_LUMEN_REFLECTION_SWITCH];
use crate::lighting;
use crate::rt_gi::lumen::hit_cache::{EditorHistory, LocalSources, local_sources};
use crate::rt_gi::lumen::screen;
use crate::rt_gi::lumen::waves::Shared;
use crate::rt_scene::RtScene;
use glam::{Mat4, Vec3};
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, Ordering};
use wgpu::util::DeviceExt;

const RESULT_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
const Z_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::R32Float;
const G_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba32Float;
const MOMENTS_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba32Float;

/// The pass's tunables.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RtReflectConfig {
    /// A ray's reach (m); past it the sky.
    pub reach_m: f32,
    /// The ray's origin off the surface along its normal: a constant (m) and per metre of view depth.
    pub origin_m: f32,
    pub origin_per_m: f32,
    /// The share of the rig's open-sky light a hit surface takes.
    pub hit_sky: f32,
    /// The most frames a rough surface's history averages (a mirror's none).
    pub max_frames: f32,
    /// The traced reflection fades out from this view depth to that (m).
    pub fade_start_m: f32,
    pub fade_end_m: f32,
    /// The roughest surface traced (rougher: the rig's reflection).
    pub max_rough: f32,
    /// A rough sample's luminance clamp (fireflies).
    pub clamp: f32,
    /// A-trous passes (0: none; steps 1, 2, 4).
    pub atrous: u32,
    /// The traced reflection's weight against the rig's (1: all of it).
    pub weight: f32,
    /// 1: draw the traced reflection alone, 2 its radiance, 3 the rig's reflection it replaces.
    pub debug: u32,
}

impl Default for RtReflectConfig {
    fn default() -> Self {
        Self { reach_m: 380.0, origin_m: 0.03, origin_per_m: 0.002, hit_sky: 0.72, max_frames: 16.0, fade_start_m: 300.0, fade_end_m: 400.0, max_rough: 0.6, clamp: 6.0, atrous: 2, weight: 1.0, debug: 0 }
    }
}

impl RtReflectConfig {
    pub fn from_env() -> Self {
        let mut cfg = Self::default();
        if let Ok(v) = std::env::var("EO_RT_REFLECT_DEBUG") {
            if let Ok(d) = v.parse::<u32>() {
                cfg.debug = d;
            }
        }
        cfg
    }

    pub fn json(&self) -> serde_json::Value {
        serde_json::json!({
            "reach_m": self.reach_m, "origin_m": self.origin_m, "origin_per_m": self.origin_per_m, "hit_sky": self.hit_sky,
            "max_frames": self.max_frames, "fade_start_m": self.fade_start_m, "fade_end_m": self.fade_end_m,
            "max_rough": self.max_rough, "clamp": self.clamp, "atrous": self.atrous, "weight": self.weight, "debug": self.debug,
        })
    }
}

/// The pass's uniform (rt_reflect.wgsl `RtRefl`).
#[repr(C)]
#[derive(Clone, Copy, Debug, bytemuck::Pod, bytemuck::Zeroable)]
struct RtRefl {
    cam: [f32; 4],
    fwd: [f32; 4],
    prev_vp: [[f32; 4]; 4],
    prev_cam: [f32; 4],
    prev_fwd: [f32; 4],
    prev_height: [f32; 4],
    params: [f32; 4],
    limits: [f32; 4],
    sky_flags: [f32; 4],
    /// Physical sky-view LUT gain: rgb = `Daylight::sun_toa` (`skyu.atmo4.rgb`), w = daylight weight.
    atmo_gain: [f32; 4],
    sky_weather: [f32; 4],
    size: [u32; 4],
    /// (`--reflected-city`) on, where the far city starts and ends round the eye (m).
    far_city: [f32; 4],
    /// (`--reflect-read-only`) x its mode.
    gates: [u32; 4],
}

/// What the pass did, for the bench JSON (`RtReflect::stats`).
#[derive(Clone, Copy, Debug, Default)]
pub struct RtReflectStats {
    pub frames: u64,
    pub traced_frames: u64,
    pub glass_frames: u64,
    pub lumen_reflection_frames: u64,
    pub lumen_screen_trace_frames: u64,
    /// (`--reflect-waves`) hits, misses and receivers left to the one kernel, of a recent frame.
    pub waves: Option<[u32; 3]>,
    /// (`--reflect-hit-cache`) of those hits, the ones lit in full.
    pub hits_lit: Option<u32>,
    pub encode_ms_sum: f64,
    pub encode_ms_max: f64,
}

impl RtReflectStats {
    pub fn json(&self) -> serde_json::Value {
        serde_json::json!({
            "frames": self.frames, "traced_frames": self.traced_frames, "glass_frames": self.glass_frames,
            "lumen_reflection_frames":self.lumen_reflection_frames,
            "lumen_screen_trace_frames":self.lumen_screen_trace_frames,
            "waves": self.waves.map(|[hits, misses, rest]| serde_json::json!({"hits": hits, "misses": misses, "rest": rest})),
            "hits_lit": self.hits_lit,
            "encode_cpu_ms_mean": if self.frames > 0 { self.encode_ms_sum / self.frames as f64 } else { 0.0 },
            "encode_cpu_ms_max": self.encode_ms_max,
        })
    }
}

#[derive(Clone, Copy)]
struct Cam {
    vp: Mat4,
    eye: Vec3,
    fwd: Vec3,
    prev_half: Option<(u32, u32)>,
}

impl Cam {
    /// Relative world height per metre of view depth at (u, v). Remove the
    /// optical centre shift before inverting the projected right/up axes.
    /// This also handles a rolled camera without inverting a translated VP.
    fn height_plane(self) -> [f32; 4] {
        let axis = |row: Vec3| {
            let shift = row.dot(self.fwd);
            let transverse = row - shift * self.fwd;
            (transverse.y / transverse.length_squared().max(1e-8), shift)
        };
        let (x, sx) = axis(self.vp.row(0).truncate());
        let (y, sy) = axis(self.vp.row(1).truncate());
        [2.0 * x, -2.0 * y, self.fwd.y - x * (1.0 + sx) + y * (1.0 - sy), 0.0]
    }
}

struct Targets {
    size: (u32, u32),
    full_size: (u32, u32),
    out_view: wgpu::TextureView,
    z_view: wgpu::TextureView,
    // Existing temporal bind-group views for opt-in scene-light captures.
    filter_input: wgpu::TextureView,
    history: [wgpu::TextureView; 2],
    moments: [wgpu::TextureView; 2],
    glass_view: Option<wgpu::TextureView>,
    glass_bg: Option<wgpu::BindGroup>,
    trace: [wgpu::BindGroup; 2],
    waves: Option<waves::Targets>,
    /// What the trace writes for Lumen's resolve, per parity: radiance, geometry, direction.
    #[cfg(test)]
    sampled: Option<[[wgpu::TextureView; 3]; 2]>,
    resolve: Option<[wgpu::BindGroup; 2]>,
    temporal: [wgpu::BindGroup; 2],
    atrous: [Vec<wgpu::BindGroup>; 2],
    bytes: u64,
}

/// Optional previous-frame HDR radiance + half-resolution view-depth inputs for
/// unified hybrid SSR-first reflections (`--hybrid-reflect`).
#[derive(Clone, Copy)]
pub struct HybridSsrInputs<'a> {
    /// Previous frame's resolved HDR color (`Rgba16Float`, filterable; optionally mip-mapped).
    pub prev_hdr: &'a wgpu::TextureView,
    /// Previous frame's half-resolution linear view depth (`R32Float`, matching `look.ao_vp`).
    pub ao_z: &'a wgpu::TextureView,
    /// Clamped linear filtering sampler for `prev_hdr`.
    pub sampler: &'a wgpu::Sampler,
}

#[derive(Clone)]
struct HybridSsrBound {
    prev_hdr: wgpu::TextureView,
    ao_z: wgpu::TextureView,
    sampler: wgpu::Sampler,
}

#[derive(Clone, PartialEq, Eq)]
struct FrameBgKey {
    optics: wgpu::TextureView,
    depth: wgpu::Texture,
    gbuffer: [wgpu::Texture; 3],
    skyline: wgpu::Texture,
    prev_hdr: wgpu::Texture,
    screen: Option<[wgpu::TextureView; 3]>,
    hybrid: Option<(wgpu::Texture, wgpu::Sampler)>,
}

#[derive(Default)]
struct State {
    frame: u32,
    made: Option<Cam>,
    editor_lights: EditorHistory,
    room_revision: u64,
    glass_ready: bool,
    skipped: Option<&'static str>,
    previous_camera_available: bool,
    targets: Option<Targets>,
    /// Group 1 cache: up to 2 slots, one per sky-history parity, so the ping-ponging previous
    /// HDR+Hi-Z pyramid (binding 9) never churns bind groups (uniform, depth, G-buffer n/c/d,
    /// clouds, atmo LUT, sampler, skyline field, prev HDR+Hi-Z; `--hybrid-reflect`: ao_z, sampler).
    frame_bgs: Vec<(FrameBgKey, wgpu::BindGroup)>,
    /// Optional explicit hybrid SSR inputs supplied via [`RtReflect::set_hybrid_ssr_inputs`].
    hybrid_ssr: Option<HybridSsrBound>,
    /// Active DRS sub-rectangle inside the full-size targets (`None` when DRS is off).
    active_size: Option<(u32, u32)>,
    stats: RtReflectStats,
}

/// The pass (made only with the option and a device with ray queries).
pub struct RtReflect {
    pub config: RtReflectConfig,
    glass_rt: AtomicBool,
    adaptive_glass: bool,
    bounce_cache: Option<wgpu::BindGroup>,
    hybrid_reflect: bool,
    device: wgpu::Device,
    queue: wgpu::Queue,
    uni_buf: wgpu::Buffer,
    step_bufs: Vec<wgpu::Buffer>,
    sky_sampler: wgpu::Sampler,
    /// 1x1 zeroed `ao_z` stand-in allocated only when `hybrid_reflect` is compiled in.
    hybrid_dummies: Option<wgpu::TextureView>,
    bgl_frame: wgpu::BindGroupLayout,
    bgl_trace: wgpu::BindGroupLayout,
    /// (`--one-light-cache` bit 4) the gather's cells.
    read_cells: Option<std::sync::Arc<crate::rt_gi::lumen::hit_cache::Cells>>,
    bgl_glass: wgpu::BindGroupLayout,
    bgl_temporal: wgpu::BindGroupLayout,
    bgl_atrous: wgpu::BindGroupLayout,
    trace: wgpu::ComputePipeline,
    /// (`--reflect-waves`) in place of `trace`.
    waves: Option<waves::Waves>,
    lumen: Option<(wgpu::BindGroupLayout, wgpu::ComputePipeline)>,
    hemisphere: bool,
    screen_fallback: Option<screen::Frame>,
    trace_glass: wgpu::ComputePipeline,
    /// (`--car-sharp-reflections`)
    mirror: Option<mirror::Mirror>,
    /// (`--traced-cache-any-hit`) the two traces with the cache's yes-or-no visibility.
    any_hit: Option<[wgpu::ComputePipeline; 2]>,
    temporal: wgpu::ComputePipeline,
    atrous: wgpu::ComputePipeline,
    state: Mutex<State>,
}

/// The pass's shader source (compiled with ray queries).
/// `--traced-windows` (`--no-traced-windows`; off by default, in every tier and the play
/// look): in the traced glass reflection (`rr_trace_glass`, with `--glass-rt`) a window
/// across the street is its own reflection of the street over its room, by day and by
/// night, not dark glass under the open sky's gradient, and a recessed shop front sees past
/// its own building's outer plane to the street (rt_reflect.wgsl `wg_window_hit`,
/// `WG_SHELL_M`). Compiled in only with the switch (`ShaderFeatures::traced_windows`,
/// `// sf:TRACED_WINDOWS`): off, the pass's shader text is as before. Read once from the
/// command line; the last of the two wins.
pub fn traced_windows_from_args() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let on = *ON.get_or_init(|| {
        let args: Vec<String> = std::env::args().collect();
        traced_windows_at_launch(&args)
    });
    crate::lab::toggle_bool("traced_windows", on)
}

/// Whether `--traced-windows` is the last of it and `--no-traced-windows` in `args` (neither: off).
/// Real windows include the traced surface unless explicitly disabled.
pub fn traced_windows_at_launch(args: &[String]) -> bool {
    traced_windows_in(args) || (crate::rooms::real_windows_in(args) && !args.iter().any(|a| a == "--no-traced-windows"))
}

pub fn traced_windows_in(args: &[String]) -> bool {
    args.iter().rev().find(|a| *a == "--traced-windows" || *a == "--no-traced-windows").is_some_and(|a| a == "--traced-windows")
}

/// `--glass-detail` (`--no-glass-detail`; off by default, `--real-windows` brings it): the traced
/// glass reflection meets the trees' own alpha-tested leaves, not their closed stand-ins, and
/// the walls' relief (rt_reflect.wgsl `rr_leaf_hit`, rt_scene.wgsl `rt_fine`).
pub fn glass_detail_from_args() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let on = *ON.get_or_init(|| glass_detail_in(&std::env::args().collect::<Vec<_>>()));
    crate::lab::toggle_bool("glass_detail", on)
}

pub fn glass_detail_in(args: &[String]) -> bool {
    args.iter().rev().find(|a| *a == "--glass-detail" || *a == "--no-glass-detail").map_or_else(|| crate::rooms::real_windows_in(args), |a| a == "--glass-detail")
}

/// One invocation can shade a 2 x 2 region of a distant flat pane. No tier implies it.
pub fn adaptive_glass_from_args() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| adaptive_glass_in(std::env::args()))
}

pub fn adaptive_glass_in(args: impl IntoIterator<Item = impl AsRef<str>>) -> bool {
    args.into_iter().fold(false, |on, arg| match arg.as_ref() {
        "--adaptive-glass" => true,
        "--no-adaptive-glass" => false,
        _ => on,
    })
}

/// `--glass-reproject` (opt-in, acts only with `--glass-rt`; `--no-glass-reproject` restores the play
/// look): the temporal anti-aliasing reads a glass pixel's history where its traced
/// reflection was last frame (the reflected point's mirror image, `t` past the pane on the
/// eye ray), not only where the pane was; without it a walk or a turn dragged the reflection
/// behind the glass for the history's dozen frames (sky_resolve.wgsl `rs_glass_prev_uv`,
/// `// sf:GLASS_REPROJECT`). Off, the resolve's shader text is as before. Opt-in (2026-12-08
/// A/B: +0.17-0.84 ms GPU per 1080p path for about 7 % less window smear). Read once from the
/// command line; the last of the two wins.
pub fn glass_reproject_from_args() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let args: Vec<String> = std::env::args().collect();
        glass_reproject_in(&args)
    })
}

/// Whether `--glass-reproject` is the last of it and `--no-glass-reproject` in `args` (neither: off).
pub fn glass_reproject_in(args: &[String]) -> bool {
    args.iter().rev().find(|a| *a == "--glass-reproject" || *a == "--no-glass-reproject").is_some_and(|a| a == "--glass-reproject")
}

pub(crate) use reflection::opaque_enabled as lumen_opaque_enabled;

/// The inline glass pipeline and the separate Lumen reflection pass must
/// both be attached. Neither a request nor the glass-only G-buffer suffices.
pub fn thin_sheet_unavailable(
    features: crate::look::ShaderFeatures, ray_query: bool, samples: u32, debug_ids: bool,
) -> Option<&'static str> {
    if !lumen_reflections_enabled() { return Some("Lumen reflections not requested"); }
    if !ray_query { return Some("ray queries unavailable"); }
    if samples != 1 { return Some("requires single-sample rendering"); }
    if debug_ids { return Some("requires ordinary colour attachments"); }
    if features.pt_specular { return Some("path tracing owns specular"); }
    if !features.rt_reflect { return Some("opaque RT reflections disabled"); }
    if !features.glass_rt { return Some("inline glass disabled"); }
    None
}


pub fn shader_source() -> String {
    source_with_hemisphere(reflection::hemisphere_active())
}

pub(crate) fn capture_reprojection() -> bool {
    crate::scene_light::enabled()
        && crate::facade::last_switch(crate::rt_gi::process_args(), "--light-samples", "--no-light-samples")
}

fn with_reprojection_tags(body: String, capture: bool) -> String {
    if capture { body.replace("// rr:reveal ", "") } else { body }
}

fn source_with_hemisphere(hemisphere: bool) -> String {
    composed(hemisphere, "")
}

/// The module's source, with a pass of its own (`mirror::pass`) after the reflection's code.
pub(crate) fn composed(hemisphere: bool, own: &str) -> String {
    let features = crate::look::shader_features();
    let mut body = mirror::guard(reflection::shader(crate::rooms_reflect_rooms::reflection(crate::reflected_city::shader(String::from(crate::wgsl!("rt_reflect.wgsl")))), hemisphere));
    body = with_reprojection_tags(body, capture_reprojection());
    body.push_str(&crate::lamp_glow::mirrors_wgsl()); // rt_scene.wgsl `rt_own_light`: a mirror shows a lamp's face
    body.push_str(own);
    body = crate::pane_mirror::opaque(body); // (`--pane-hit-light`) a mirrored leaf's light
    if features.dynamic_lighting && features.radiance_cache {
        body = format!("{}\n{}", crate::radiance_cache::sample_wgsl_at(3), body);
    }
    crate::mirrored_windows::opaque(crate::rt_scene::module_source(&body)) // (`--mirrored-windows`) what a mirrored window looks like
}

fn target(device: &wgpu::Device, label: &str, size: (u32, u32), format: wgpu::TextureFormat) -> wgpu::TextureView {
    device
        .create_texture(&wgpu::TextureDescriptor {
            label: Some(label),
            size: wgpu::Extent3d { width: size.0, height: size.1, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        })
        .create_view(&Default::default())
}

fn dummy_tex(device: &wgpu::Device, label: &str, format: wgpu::TextureFormat) -> wgpu::TextureView {
    device
        .create_texture(&wgpu::TextureDescriptor {
            label: Some(label),
            size: wgpu::Extent3d { width: 1, height: 1, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        })
        .create_view(&Default::default())
}

impl crate::Renderer {
    /// Dispatch receipt, not a per-pixel acceptance count. Individual
    /// histories still need matching depth, normal and roughness class.
    pub fn reflection_filter_status(&self) -> serde_json::Value {
        let Some(filter) = self.rt_reflect() else {
            return serde_json::json!({"active": false, "fallback_reason": "no_reflection_pass"});
        };
        let st = filter.state.lock().unwrap();
        let active = st.made.is_some() && filter.lumen.is_some();
        let reason = if filter.lumen.is_none() { Some("native_reflection_resolve") }
            else if !active { Some("no_current_gbuffer_or_trace") }
            else { None };
        serde_json::json!({
            "active": active,
            "fallback_reason": reason,
            "measurement": "opaque_lumen_resolve_and_filter_dispatch",
            "previous_camera_available": active && st.previous_camera_available,
            "spatial_steps": if active { filter.config.atrous } else { 0 },
            "max_frames": filter.config.max_frames,
            "lumen_frames": st.stats.lumen_reflection_frames,
        })
    }
}

impl State {
    // The previous HDR used by screen hits and the temporal reflection
    // targets must agree on lighting. Only consume edits on a live trace,
    // without rewinding the sample sequence or the glass submission count.
    fn prior_reflection(&mut self, cur: Cam, sources: LocalSources) -> Result<Cam, &'static str> {
        let edited = self.editor_lights.change(sources.editor);
        let switched = std::mem::replace(&mut self.room_revision, sources.room) != sources.room;
        let prior = self.made.ok_or("dropped")?;
        if edited { return Err("editor lights changed"); }
        if switched { return Err("room lights changed"); }
        if !crate::camera::history_continues(prior.vp, prior.eye, cur.vp, cur.eye) { return Err("camera jump"); }
        Ok(prior)
    }

    /// Drop camera-dependent data only. Light-change counters and allocations
    /// survive a cut, but no old hit, glass or temporal sample may be reused.
    fn invalidate_history(&mut self, reason: &'static str) {
        self.skipped = Some(reason);
        self.frame = 0;
        self.made = None;
        self.glass_ready = false;
        self.previous_camera_available = false;
    }
}

impl RtReflect {
    pub(crate) fn invalidate_lumen_history(&self) {
        self.skip_frame("no_current_submission");
    }

    pub(crate) fn skip_frame(&self, reason: &'static str) {
        self.state.lock().unwrap().invalidate_history(reason);
    }

    /// The submitted view's outcome, independent of any later change to lab switches.
    pub(crate) fn receiver_status(&self) -> (Option<&'static str>, bool) {
        let state = self.state.lock().unwrap();
        (state.skipped, state.glass_ready)
    }

    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue, scene: &RtScene) -> Self {
        Self::new_with_cache(device, queue, scene, None, None)
    }

    /// `cells` are the gather's, where the launch has them.
    pub(crate) fn new_with_cache(device: &wgpu::Device, queue: &wgpu::Queue, scene: &RtScene, cache: Option<&crate::radiance_cache::RadianceCache>,
        cells: Option<&std::sync::Arc<crate::rt_gi::lumen::hit_cache::Cells>>) -> Self {
        let f = crate::look::shader_features();
        let cache = cache.filter(|_| f.dynamic_lighting && f.radiance_cache);
        let config = RtReflectConfig::from_env();
        let hybrid_reflect = crate::look::shader_features().hybrid_reflect;
        let uni_buf = device.create_buffer(&wgpu::BufferDescriptor { label: Some("rt-reflect"), size: std::mem::size_of::<RtRefl>() as u64, usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
        let passes = config.atrous.max(1);
        let step_bufs = (0..passes)
            .map(|k| {
                let step = if config.atrous == 0 { 0 } else { 1u32 << k };
                let last = (k + 1 == passes) as u32;
                device.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: Some("rt-reflect-step"), contents: bytemuck::cast_slice(&[step, last, k, 0u32]), usage: wgpu::BufferUsages::UNIFORM })
            })
            .collect();
        let e = |binding, ty| wgpu::BindGroupLayoutEntry { binding, visibility: wgpu::ShaderStages::COMPUTE, ty, count: None };
        let ubuf = wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None };
        let tex = wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable: false }, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false };
        let tex_filt = wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable: true }, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false };
        let samp_filt = wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering);
        let depth_tex = wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Depth, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false };
        let store = |format| wgpu::BindingType::StorageTexture { access: wgpu::StorageTextureAccess::WriteOnly, format, view_dimension: wgpu::TextureViewDimension::D2 };
        let sky_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("rt-reflect-sky-samp"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Linear,
            ..Default::default()
        });
        let mut frame_entries = vec![e(0, ubuf), e(1, depth_tex), e(2, tex), e(3, tex), e(4, tex), e(5, tex_filt), e(6, tex_filt), e(7, samp_filt), e(8, tex_filt), e(9, tex_filt)];
        let hybrid_dummies = if hybrid_reflect {
            frame_entries.push(e(10, tex));
            frame_entries.push(e(11, samp_filt));
            Some(dummy_tex(device, "rt-reflect-ao-z-dummy", Z_FORMAT))
        } else {
            None
        };
        let screen_fallback = (lumen_opaque_enabled() && crate::rt_gi::lumen_screen_trace_enabled()).then(|| {
            frame_entries.extend(screen::layout_entries(12));
            screen::Frame::unavailable(device)
        });
        frame_entries.push(e(crate::look::B_SURFACE_OPTICS, crate::surface_optics::BINDING));
        let bgl_frame = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("rt-reflect-bgl-frame"),
            entries: &frame_entries,
        });
        let mut trace_entries = vec![e(4, store(RESULT_FORMAT)), e(5, store(G_FORMAT))];
        let resolve = lumen_opaque_enabled().then(|| {
            trace_entries.push(e(9, store(G_FORMAT)));
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("rt-reflect-bgl-lumen-resolve"),
                entries: &[e(0, tex), e(1, tex), e(10, tex), e(4, store(RESULT_FORMAT))],
            })
        });
        // (`--one-light-cache` bit 4) the trace kernels read the gather's cells at their hits
        let read_cells = cells.filter(|_| crate::one_light_cache::launched() && cache.is_some()).cloned();
        let with_cells = |mut entries: Vec<wgpu::BindGroupLayoutEntry>| {
            if read_cells.is_some() {
                entries.extend([31, 32].map(crate::rt_gi::lumen::hit_cache::lookup_entry));
            }
            entries
        };
        let bgl_trace = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some("rt-reflect-bgl-trace"), entries: &with_cells(trace_entries.clone()) });
        let bgl_glass = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some("rt-reflect-bgl-glass"), entries: &with_cells(vec![e(4, store(RESULT_FORMAT))]) });
        let bgl_temporal = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("rt-reflect-bgl-temporal"),
            entries: &[e(0, tex), e(1, tex), e(2, tex), e(3, tex), e(8, tex), e(4, store(RESULT_FORMAT)), e(5, store(MOMENTS_FORMAT))],
        });
        let bgl_atrous = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("rt-reflect-bgl-atrous"),
            entries: &[e(0, tex), e(1, tex), e(2, tex), e(4, store(RESULT_FORMAT)), e(6, store(Z_FORMAT)), e(7, ubuf)],
        });
        let hemisphere = reflection::hemisphere_active();
        let source = source_with_hemisphere(hemisphere);
        // (`--one-light-cache` bit 4) every kernel cut from it reads the cells at its hits
        let source = if read_cells.is_some() { reads_cells(&source) } else { source };
        let any_hit_source = crate::rt_near::build_cache().then(|| crate::rt_near::cache_any_hit(&source)).flatten();
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("rt_reflect.wgsl"),
            source: wgpu::ShaderSource::Wgsl(source.as_str().into()),
        });
        let pipe_in = |module: &wgpu::ShaderModule, label: &str, bgl: &wgpu::BindGroupLayout| {
            let mut groups = vec![Some(scene.bind_group_layout()), Some(&bgl_frame), Some(bgl)];
            if let Some(c) = cache.filter(|_| label == "rr_trace" || label == "rr_trace_glass") {
                groups.push(Some(c.sample_bind_group_layout()));
            }
            let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some(label), bind_group_layouts: &groups, immediate_size: 0 });
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor { label: Some(label), layout: Some(&layout), module, entry_point: Some(label), compilation_options: Default::default(), cache: None })
        };
        let pipe = |label: &str, bgl: &wgpu::BindGroupLayout| pipe_in(&module, label, bgl);
        let trace = pipe("rr_trace", &bgl_trace);
        let shared = Shared { scene, frame: &bgl_frame, cache: cache.map(|c| c.sample_bind_group_layout()), cells };
        let waves = waves::Waves::new(device, &shared, &with_cells(trace_entries.clone()), &source);
        let lumen = resolve.map(|layout| {
            let pipeline = pipe("lr_resolve", &layout);
            (layout, pipeline)
        });
        let trace_glass = pipe("rr_trace_glass", &bgl_glass);
        let mirror = mirror::Mirror::new(device, scene, &bgl_frame, cache.map(|c| c.sample_bind_group_layout()), read_cells.clone(), || {
            let source = composed(hemisphere, &mirror::pass());
            if read_cells.is_some() { reads_cells(&source) } else { source }
        });
        let temporal = pipe("rr_temporal", &bgl_temporal);
        let atrous = pipe("rr_atrous", &bgl_atrous);
        let any_hit = any_hit_source.map(|code| {
            let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("rt_reflect.wgsl, cache any hit"),
                source: wgpu::ShaderSource::Wgsl(code.into()),
            });
            [pipe_in(&module, "rr_trace", &bgl_trace), pipe_in(&module, "rr_trace_glass", &bgl_glass)]
        });
        Self {
            config,
            glass_rt: AtomicBool::new(false),
            adaptive_glass: f.adaptive_glass,
            bounce_cache: cache.map(|c| c.sample_bind_group().clone()),
            read_cells,
            hybrid_reflect,
            device: device.clone(),
            queue: queue.clone(),
            uni_buf,
            step_bufs,
            sky_sampler,
            hybrid_dummies,
            bgl_frame,
            bgl_trace,
            bgl_glass,
            bgl_temporal,
            bgl_atrous,
            trace,
            waves,
            lumen,
            hemisphere,
            screen_fallback,
            trace_glass,
            mirror,
            any_hit,
            temporal,
            atrous,
            state: Mutex::new(State::default()),
        }
    }

    /// Set the active DRS render sub-rectangle (`None` when DRS is off or at full scale).
    /// Targets stay allocated at the full depth size (zero reallocation).
    pub fn set_active_size(&self, active: Option<(u32, u32)>) {
        self.state.lock().unwrap().active_size = active;
    }

    /// Whether the hybrid SSR-first + hardware RT fallback path (`--hybrid-reflect`) was compiled in.
    pub fn hybrid_reflect(&self) -> bool {
        self.hybrid_reflect
    }

    /// (`--hybrid-reflect`) Supply explicit previous-frame HDR radiance (`prev_hdr`), half-resolution
    /// view depth (`ao_z`, matching `look.ao_vp`), and linear sampler for the SSR-first pre-pass.
    /// When unset, [`Self::encode`] resolves `look.sky.reflect_view(1 - look.sky.parity())` and
    /// `look.ao_z_view()` automatically (falling back to 1x1 dummy stand-ins when unavailable).
    pub fn set_hybrid_ssr_inputs(&self, prev_hdr: &wgpu::TextureView, ao_z: &wgpu::TextureView, sampler: &wgpu::Sampler) {
        let mut st = self.state.lock().unwrap();
        st.hybrid_ssr = Some(HybridSsrBound {
            prev_hdr: prev_hdr.clone(),
            ao_z: ao_z.clone(),
            sampler: sampler.clone(),
        });
    }

    /// (`--hybrid-reflect`) Set or clear hybrid SSR inputs via [`HybridSsrInputs`].
    pub fn set_hybrid_ssr(&self, inputs: Option<HybridSsrInputs<'_>>) {
        let mut st = self.state.lock().unwrap();
        st.hybrid_ssr = inputs.map(|i| HybridSsrBound {
            prev_hdr: i.prev_hdr.clone(),
            ao_z: i.ao_z.clone(),
            sampler: i.sampler.clone(),
        });
    }

    /// (`--hybrid-reflect`) Clear any explicit override set via [`Self::set_hybrid_ssr_inputs`].
    pub fn clear_hybrid_ssr_inputs(&self) {
        self.state.lock().unwrap().hybrid_ssr = None;
    }

    /// (`--glass-rt`) Enable or disable the dedicated full-resolution glass mirror trace pass.
    /// When `false`, zero full-resolution glass target memory is allocated and half-res `rr_trace`
    /// handles all surfaces as before.
    pub fn set_glass_rt(&self, on: bool) {
        self.glass_rt.store(on, Ordering::Relaxed);
    }

    /// Whether the full-resolution architectural glass trace pass is active.
    pub fn glass_rt(&self) -> bool {
        self.glass_rt.load(Ordering::Relaxed)
    }

    /// Full-resolution architectural glass reflection target (`Rgba16Float`), populated when
    /// `glass_rt` is active and this frame traced; `None` otherwise.
    pub fn glass_view(&self) -> Option<wgpu::TextureView> {
        let st = self.state.lock().unwrap();
        if !st.glass_ready {
            return None;
        }
        st.targets.as_ref().and_then(|t| t.glass_view.clone())
    }

    pub fn lumen_reflections_active(&self) -> bool { self.lumen.is_some() }

    pub(crate) fn filter_samples(&self, color: &wgpu::TextureView) -> Option<[wgpu::TextureView; 3]> {
        let st = self.state.lock().unwrap();
        let targets = st.targets.as_ref()?;
        // The full-allocation light patches cannot identify a smaller DRS viewport.
        if st.made.is_none() || &targets.out_view != color
            || st.active_size.is_some_and(|s| s != targets.full_size)
        {
            return None;
        }
        let p = (st.frame % 2) as usize;
        Some([targets.filter_input.clone(), targets.history[p].clone(), targets.moments[p].clone()])
    }
    pub fn lumen_hemisphere_active(&self) -> bool { self.hemisphere && self.lumen.is_some() }
    pub fn lumen_screen_trace_active(&self) -> bool { self.screen_fallback.is_some() }

    pub fn stats(&self) -> RtReflectStats {
        self.state.lock().unwrap().stats
    }

    /// Bytes of the targets (once made).
    pub fn target_bytes(&self) -> u64 {
        self.state.lock().unwrap().targets.as_ref().map(|t| t.bytes).unwrap_or(0)
    }

    /// (`--one-light-cache` bit 4) the trace bind groups' two cell buffers.
    fn cell_entries(&self) -> Vec<wgpu::BindGroupEntry<'_>> {
        self.read_cells.as_ref().map_or(vec![], |c| {
            let (cells, tags) = c.lookup();
            vec![
                wgpu::BindGroupEntry { binding: 31, resource: cells.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 32, resource: tags.as_entire_binding() },
            ]
        })
    }

    fn make_targets(&self, size: (u32, u32), full_size: (u32, u32), glass_on: bool) -> Targets {
        let d = &self.device;
        let cur = target(d, "rt-reflect-sample", size, RESULT_FORMAT);
        let g = [target(d, "rt-reflect-g0", size, G_FORMAT), target(d, "rt-reflect-g1", size, G_FORMAT)];
        let hist = [target(d, "rt-reflect-hist0", size, RESULT_FORMAT), target(d, "rt-reflect-hist1", size, RESULT_FORMAT)];
        let cnt = [target(d, "rt-reflect-moments0", size, MOMENTS_FORMAT), target(d, "rt-reflect-moments1", size, MOMENTS_FORMAT)];
        let ping = [target(d, "rt-reflect-a", size, RESULT_FORMAT), target(d, "rt-reflect-b", size, RESULT_FORMAT)];
        let out = target(d, "rt-reflect", size, RESULT_FORMAT);
        let z = target(d, "rt-reflect-z", size, Z_FORMAT);
        use wgpu::BindingResource::TextureView as T;
        let bg = |layout: &wgpu::BindGroupLayout, entries: &[wgpu::BindGroupEntry]| d.create_bind_group(&wgpu::BindGroupDescriptor { label: Some("rt-reflect-bg"), layout, entries });
        fn be(binding: u32, resource: wgpu::BindingResource<'_>) -> wgpu::BindGroupEntry<'_> {
            wgpu::BindGroupEntry { binding, resource }
        }
        let (glass_view, glass_bg, glass_bytes) = if glass_on {
            let gv = target(d, "rt-reflect-glass", full_size, RESULT_FORMAT);
            let mut entries = vec![wgpu::BindGroupEntry { binding: 4, resource: T(&gv) }];
            entries.extend(self.cell_entries());
            let gbg = bg(&self.bgl_glass, &entries);
            let gb = full_size.0 as u64 * full_size.1 as u64 * 8;
            (Some(gv), Some(gbg), gb)
        } else {
            (None, None, 0)
        };
        let lumen = self.lumen.as_ref().map(|(layout, _)| {
            let rays = target(d, "rt-reflect-lumen-directions", size, G_FORMAT);
            let radiance = target(d, "rt-reflect-lumen-resolved", size, RESULT_FORMAT);
            let groups = [0, 1].map(|p| bg(layout, &[be(0, T(&cur)), be(1, T(&g[p])), be(10, T(&rays)), be(4, T(&radiance))]));
            (rays, radiance, groups)
        });
        let trace = [0, 1].map(|p| {
            let mut entries = vec![be(4, T(&cur)), be(5, T(&g[p]))];
            if let Some((rays, _, _)) = &lumen { entries.push(be(9, T(rays))); }
            entries.extend(self.cell_entries());
            bg(&self.bgl_trace, &entries)
        });
        let waves = self.waves.as_ref().zip(lumen.as_ref()).and_then(|(waves, (rays, ..))| {
            waves.targets(d, size, [0, 1].map(|p: usize| [(4, &cur), (5, &g[p]), (9, rays)]))
        });
        let input = lumen.as_ref().map_or(&cur, |(_, radiance, _)| radiance);
        let temporal = [0, 1].map(|p| {
            bg(&self.bgl_temporal, &[be(0, T(input)), be(1, T(&g[p])), be(2, T(&g[1 - p])), be(3, T(&hist[1 - p])), be(8, T(&cnt[1 - p])), be(4, T(&hist[p])), be(5, T(&cnt[p]))])
        });
        let passes = self.step_bufs.len();
        let atrous = [0, 1].map(|p| {
            let mut src = &hist[p];
            let mut v = vec![];
            for k in 0..passes {
                let dst = if k + 1 == passes { &out } else { &ping[k % 2] };
                v.push(bg(&self.bgl_atrous, &[be(0, T(src)), be(1, T(&g[p])), be(2, T(&cnt[p])), be(4, T(dst)), be(6, T(&z)), be(7, self.step_bufs[k].as_entire_binding())]));
                src = dst;
            }
            v
        });
        let px = size.0 as u64 * size.1 as u64;
        let bytes = px * (8 + 2 * 16 + 2 * 8 + 2 * 16 + 2 * 8 + 8 + 4) + glass_bytes + if lumen.is_some() { px * 24 } else { 0 }
            + waves.as_ref().map_or(0, |w| w.bytes);
        #[cfg(test)]
        let sampled = lumen.as_ref().map(|(rays, ..)| [0, 1].map(|p: usize| [cur.clone(), g[p].clone(), rays.clone()]));
        let filter_input = input.clone();
        let resolve = lumen.map(|(_, _, groups)| groups);
        Targets {
            #[cfg(test)]
            sampled,
            filter_input, history: hist, moments: cnt,
            size, full_size, out_view: out, z_view: z, glass_view, glass_bg, trace, waves, resolve, temporal, atrous, bytes }
    }

    /// The frame's pass, after the city's opaque pass and the scene's
    /// `update`: trace, temporal and a-trous at half resolution (plus the
    /// full-resolution architectural glass mirror pass when `--glass-rt` is on;
    /// `lighting::Q_RT_REFLECT`). Returns the half-res result and its view depth
    /// for the composite (and populates `glass_view()`), or None when nothing was traced.
    #[allow(clippy::too_many_arguments)]
    pub fn encode(&self, enc: &mut wgpu::CommandEncoder, scene: &RtScene, look: &crate::look::LookGpu, depth: &wgpu::TextureView, gb_n: &wgpu::TextureView, gb_c: &wgpu::TextureView, gb_d: &wgpu::TextureView, ts: lighting::Ts<'_>) -> Option<(wgpu::TextureView, wgpu::TextureView)> {
        self.encode_with_screen(enc, scene, look, depth, gb_n, gb_c, gb_d, ts, None, None, local_sources(look, scene.regional))
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode_with_screen(&self, enc: &mut wgpu::CommandEncoder, scene: &RtScene, look: &crate::look::LookGpu, depth: &wgpu::TextureView, gb_n: &wgpu::TextureView, gb_c: &wgpu::TextureView, gb_d: &wgpu::TextureView, ts: lighting::Ts<'_>, probe_ts: lighting::Ts<'_>, screen: Option<&screen::Frame>, sources: LocalSources) -> Option<(wgpu::TextureView, wgpu::TextureView)> {
        let t0 = std::time::Instant::now();
        let mut guard = self.state.lock().unwrap();
        let st: &mut State = &mut guard;
        st.stats.frames += 1;
        let dt = depth.texture();
        let alloc_full = (dt.width(), dt.height());
        let usable = dt.format() == crate::DEPTH_FORMAT && [depth, gb_n, gb_c, gb_d].iter().all(|v| {
            let t = v.texture();
            t.sample_count() == 1 && t.size() == dt.size() && t.usage().contains(wgpu::TextureUsages::TEXTURE_BINDING)
        });
        let Some((vp, eye, fwd, _)) = look.current_camera().filter(|_| usable && scene.live()) else {
            st.invalidate_history(if !usable { "invalid_attachments" } else if !scene.live() { "no_live_scene" } else { "missing_camera" });
            lighting::empty_span(enc, ts, lighting::Q_RT_REFLECT, "rt-reflect (idle)");
            lighting::empty_span(enc, ts, lighting::Q_RT_GLASS, "rt-glass (idle)");
            return None;
        };
        let cfg = self.config;
        let glass_on = self.glass_rt.load(Ordering::Relaxed);
        let alloc_half = ((alloc_full.0 / 2).max(1), (alloc_full.1 / 2).max(1));
        if st.targets.as_ref().map(|t| (t.size, t.full_size, t.glass_view.is_some())) != Some((alloc_half, alloc_full, glass_on)) {
            st.targets = Some(self.make_targets(alloc_half, alloc_full, glass_on));
            st.made = None;
        }
        let size_full = st.active_size.map_or(alloc_full, |(w, h)| (w.clamp(1, alloc_full.0.max(1)), h.clamp(1, alloc_full.1.max(1))));
        let size = ((size_full.0 / 2).max(1), (size_full.1 / 2).max(1));
        let skyline_view = look.lighting_bindings().skyline_field;
        let sky_p = look.sky.parity();
        let ssr_on = look.sky.options().ssr;
        // (`--hybrid-reflect`) an explicit override of the SSR pre-pass's inputs (`set_hybrid_ssr_inputs`)
        let hyb_ov = st.hybrid_ssr.as_ref().filter(|_| self.hybrid_reflect && ssr_on).cloned();
        // binding 9: the previous resolved HDR scene pyramid (the water's Hi-Z SSR; with
        // `--hybrid-reflect` also the colour its SSR-first pre-pass samples)
        let prev_hdr = match &hyb_ov {
            Some(ov) => ov.prev_hdr.clone(),
            None => look.sky.reflect_view(1 - sky_p).unwrap_or_else(|| look.sky.dummy_hist.clone()),
        };
        // (`--hybrid-reflect`) bindings 10-11: the half-resolution view depth and its sampler
        // (a 1x1 stand-in makes the pre-pass miss everywhere when the inputs are not there)
        let hybrid_views = if self.hybrid_reflect {
            let dummy_z = self.hybrid_dummies.as_ref().expect("hybrid SSR dummy views");
            if let Some(ov) = &hyb_ov {
                Some((ov.ao_z.clone(), ov.sampler.clone()))
            } else if look.options.hybrid_reflect && ssr_on {
                match (look.sky.reflect_view(1 - sky_p), look.ao_z_view()) {
                    (Some(_), Some(ao_z)) => Some((ao_z, look.sky.linear_sampler().clone())),
                    _ => Some((dummy_z.clone(), self.sky_sampler.clone())),
                }
            } else {
                Some((dummy_z.clone(), self.sky_sampler.clone()))
            }
        } else {
            None
        };
        let screen_bound = self.screen_fallback.as_ref().map(|empty| screen.unwrap_or(empty));
        let key = FrameBgKey {
            optics: look.lighting_bindings().surface_optics,
            screen: screen_bound.map(screen::Frame::key),
            depth: dt.clone(),
            gbuffer: [gb_n, gb_c, gb_d].map(|v| v.texture().clone()),
            skyline: skyline_view.texture().clone(),
            prev_hdr: prev_hdr.texture().clone(),
            hybrid: hybrid_views.as_ref().map(|(z, s)| (z.texture().clone(), s.clone())),
        };
        let frame_bg_idx = if let Some(pos) = st.frame_bgs.iter().position(|(k, _)| *k == key) {
            pos
        } else {
            crate::hitch::mark(crate::hitch::Mark::BindGroupCreated, 1);
            let tv = |v| wgpu::BindingResource::TextureView(v);
            let (atmo_view, _) = look.sky.atmo_tables();
            let mut entries = vec![
                wgpu::BindGroupEntry { binding: 0, resource: self.uni_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: tv(depth) },
                wgpu::BindGroupEntry { binding: 2, resource: tv(gb_n) },
                wgpu::BindGroupEntry { binding: 3, resource: tv(gb_c) },
                wgpu::BindGroupEntry { binding: 4, resource: tv(gb_d) },
                wgpu::BindGroupEntry { binding: 5, resource: tv(look.sky.cloud_refl_view()) },
                wgpu::BindGroupEntry { binding: 6, resource: tv(atmo_view) },
                wgpu::BindGroupEntry { binding: 7, resource: wgpu::BindingResource::Sampler(&self.sky_sampler) },
                wgpu::BindGroupEntry { binding: 8, resource: tv(&skyline_view) },
                wgpu::BindGroupEntry { binding: 9, resource: tv(&prev_hdr) },
                wgpu::BindGroupEntry { binding: crate::look::B_SURFACE_OPTICS, resource: tv(&key.optics) },
            ];
            if let Some(hzb) = screen_bound { entries.extend(hzb.entries(12)); }
            if let Some((ao_z, ssr_samp)) = &hybrid_views {
                entries.push(wgpu::BindGroupEntry { binding: 10, resource: tv(ao_z) });
                entries.push(wgpu::BindGroupEntry { binding: 11, resource: wgpu::BindingResource::Sampler(ssr_samp) });
            }
            let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("rt-reflect-bg-frame"),
                layout: &self.bgl_frame,
                entries: &entries,
            });
            if st.frame_bgs.len() >= 2 {
                st.frame_bgs.remove(0);
            }
            st.frame_bgs.push((key, bg));
            st.frame_bgs.len() - 1
        };
        st.frame = st.frame.wrapping_add(1);
        // A primary screen hit can still see a changed lamp when secondary
        // ray lighting is disabled. In this case local_sources skipped the
        // sky snapshot, so obtain it only if we can sample the old HDR.
        let sources = if !scene.regional && !look.options.rt_local_lights
            && ((screen.is_some() && self.lumen_screen_trace_active()) || (self.hybrid_reflect && ssr_on)
                || prev_hdr.texture().mip_level_count() > 2)
        {
            let (editor, room) = look.sky.local_sources();
            LocalSources { editor, room }
        } else { sources };
        let cur = Cam { vp, eye, fwd, prev_half: st.active_size.map(|_| size) };
        let prev = match st.prior_reflection(cur, sources) {
            Ok(camera) => Some(camera),
            Err(reason) => {
                crate::cache_log::note("reflection_history", reason, u64::from(size.0) * u64::from(size.1));
                None
            }
        };
        let sky_o = look.sky.options();
        let clouds_on = if sky_o.clouds && sky_o.volumetric_clouds { 1.0 } else { 0.0 };
        let phys_on = if sky_o.phys_sky && (!scene.regional || sky_o.atmosphere) { 1.0 } else { 0.0 };
        // The raster key includes cloud and deck transmission. Severity
        // alone cannot reconstruct it. Legacy misses used an unobscured sun.
        let beam = look.sky.source_transport().map_or(1.0, |frame| frame.sun_transmission);
        // Exact top-of-atmosphere solar spectral scale matching `sky.rs::atmo4` & `look_light.wgsl::lk_phys_sky`.
        // Regional misses use the raster frame's gain and atmosphere switch
        // even when the cinematic weather correction is compiled out.
        let [atmo_gain, sky_weather] = if scene.regional || look.options.cinematic_reflections || crate::optics_pbr::enabled() {
            look.sky.reflection_daylight()
        } else if sky_o.phys_sky {
            let gain = eo_look::phys::last_daylight().map_or([0.0; 4], |d| [d.sun_toa[0] as f32, d.sun_toa[1] as f32, d.sun_toa[2] as f32, d.weight.clamp(0.0, 1.0) as f32]);
            [gain, [0.0; 4]]
        } else {
            [[0.0; 4]; 2]
        };
        let any_hit = self.any_hit.as_ref().filter(|_| crate::rt_near::cache_active());
        let waves = self.waves.as_ref().zip(st.targets.as_ref().unwrap().waves.as_ref()).filter(|_| any_hit.is_none());
        let cells = waves.and_then(|(waves, held)| waves.cells(held));
        let mut prev_height = prev.filter(|_| look.options.wave_optics).map(Cam::height_plane).unwrap_or_default();
        prev_height[3] = cells.map_or(0., |frame| (frame % (1 << 23)) as f32);
        let mut u = RtRefl {
            cam: [eye.x, eye.y, eye.z, (st.frame % (1 << 23)) as f32],
            fwd: [fwd.x, fwd.y, fwd.z, cfg.reach_m],
            prev_vp: prev.map(|p| p.vp.to_cols_array_2d()).unwrap_or([[0.0; 4]; 4]),
            prev_cam: prev.map(|p| p.eye.extend(1.0).to_array()).unwrap_or([0.0; 4]),
            prev_fwd: prev
                .map(|p| {
                    let packed = p.prev_half.map_or(0.0, |(w, h)| (w.min(4095) + h.min(4095) * 4096) as f32);
                    p.fwd.extend(packed).to_array()
                })
                .unwrap_or([0.0; 4]),
            prev_height,
            // (`--still-settle`) four times the frames: a still surface's agreeing light (rt_reflect.wgsl `rr_temporal`)
            params: [cfg.origin_m, cfg.origin_per_m, cfg.hit_sky, cfg.max_frames * if crate::room_light_frames::still_settle() { 4.0 } else { 1.0 }],
            limits: [cfg.fade_start_m, cfg.fade_end_m, cfg.max_rough, cfg.clamp],
            sky_flags: [clouds_on, phys_on, beam, if glass_on { 1.0 } else { 0.0 }],
            atmo_gain,
            sky_weather,
            size: [size.0, size.1, size_full.0, size_full.1],
            far_city: crate::reflected_city::uniform(scene.regional, scene.config.scene_radius_m),
            gates: [crate::reflect_read_only::mode(), 0, 0, 0],
        };
        if mirror::skips() {
            u.sky_flags[3] += mirror::SKIP;
            if crate::ray_guards::shell_late() { u.sky_flags[3] += mirror::LATE; }
        }
        self.queue.write_buffer(&self.uni_buf, 0, bytemuck::bytes_of(&u));
        crate::uniform_dump::note("rt-reflect", bytemuck::bytes_of(&u));
        let p = (st.frame % 2) as usize;
        let t = st.targets.as_ref().unwrap();
        if let Some((_, held)) = waves { held.reset(enc); }
        let mirror = self.mirror.as_ref().zip(t.glass_view.as_ref()).filter(|(m, _)| m.begin(enc, &self.queue));
        {
            let groups = (size.0.div_ceil(8), size.1.div_ceil(8));
            let split = probe_ts.is_some() && self.lumen.is_some();
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("rt-reflect"), timestamp_writes: lighting::compute_range_writes(ts, lighting::Q_RT_REFLECT, true, !split) });
            pass.set_bind_group(0, scene.bind_group(), &[]);
            pass.set_bind_group(1, &st.frame_bgs[frame_bg_idx].1, &[]);
            if let Some(cache) = &self.bounce_cache { pass.set_bind_group(3, cache, &[]); }
            if let Some((waves, held)) = waves {
                waves.dispatch(&mut pass, held, p, groups, cells.is_some());
            } else {
                pass.set_pipeline(any_hit.map_or(&self.trace, |a| &a[0]));
                pass.set_bind_group(2, &t.trace[p], &[]);
                pass.dispatch_workgroups(groups.0, groups.1, 1);
            }
            if let Some((_, pipeline)) = &self.lumen {
                if split {
                    drop(pass);
                    pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("rt-reflect-lumen-resolve"),
                        timestamp_writes: lighting::compute_writes(probe_ts, lighting::Q_LUMEN_REFLECTION_RESOLVE),
                    });
                    pass.set_bind_group(0, scene.bind_group(), &[]);
                    pass.set_bind_group(1, &st.frame_bgs[frame_bg_idx].1, &[]);
                }
                pass.set_pipeline(pipeline);
                pass.set_bind_group(2, &t.resolve.as_ref().unwrap()[p], &[]);
                pass.dispatch_workgroups(groups.0, groups.1, 1);
                if split {
                    drop(pass);
                    pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("rt-reflect-temporal"),
                        timestamp_writes: lighting::compute_range_writes(ts, lighting::Q_RT_REFLECT, false, true),
                    });
                    pass.set_bind_group(0, scene.bind_group(), &[]);
                    pass.set_bind_group(1, &st.frame_bgs[frame_bg_idx].1, &[]);
                }
            }
            pass.set_pipeline(&self.temporal);
            pass.set_bind_group(2, &t.temporal[p], &[]);
            pass.dispatch_workgroups(groups.0, groups.1, 1);
            pass.set_pipeline(&self.atrous);
            for b in &t.atrous[p] {
                pass.set_bind_group(2, b, &[]);
                pass.dispatch_workgroups(groups.0, groups.1, 1);
            }
            if let Some(gbg) = &t.glass_bg {
                // Split only timed encodes. Normal play keeps both dispatches in one pass.
                if ts.is_some() {
                    drop(pass);
                    pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("rt-glass"), timestamp_writes: lighting::compute_writes(ts, lighting::Q_RT_GLASS) });
                    pass.set_bind_group(0, scene.bind_group(), &[]);
                    pass.set_bind_group(1, &st.frame_bgs[frame_bg_idx].1, &[]);
                }
                let span = if self.adaptive_glass { 16 } else { 8 };
                // (`--whole-panes`) the shared blocks move up to a pixel back over the picture's edge
                let over = u32::from(crate::whole_panes::on());
                let full_groups = ((size_full.0 + over).div_ceil(span), (size_full.1 + over).div_ceil(span));
                pass.set_pipeline(any_hit.map_or(&self.trace_glass, |a| &a[1]));
                pass.set_bind_group(2, gbg, &[]);
                if let Some(cache) = &self.bounce_cache { pass.set_bind_group(3, cache, &[]); }
                pass.dispatch_workgroups(full_groups.0, full_groups.1, 1);
                if let Some((mirror, target)) = mirror { mirror.dispatch(&self.device, &mut pass, target, size_full); }
            } else {
                drop(pass);
                lighting::empty_span(enc, ts, lighting::Q_RT_GLASS, "rt-glass (off)");
            }
        }
        let out = (t.out_view.clone(), t.z_view.clone());
        if let Some((mirror, _)) = mirror { mirror.observe(enc); }
        st.stats.waves = waves.and_then(|(_, held)| held.observe(enc));
        st.stats.hits_lit = waves.filter(|_| cells.is_some()).and_then(|(waves, held)| waves.observe_lit(enc, held));
        st.skipped = None;
        st.previous_camera_available = prev.is_some();
        st.made = Some(cur);
        st.glass_ready = t.glass_view.is_some();
        st.stats.traced_frames += 1;
        if self.lumen.is_some() { st.stats.lumen_reflection_frames += 1; }
        if self.screen_fallback.is_some() && screen.is_some() { st.stats.lumen_screen_trace_frames += 1; }
        if st.glass_ready {
            st.stats.glass_frames += 1;
        }
        let ms = t0.elapsed().as_secs_f64() * 1e3;
        st.stats.encode_ms_sum += ms;
        st.stats.encode_ms_max = st.stats.encode_ms_max.max(ms);
        Some(out)
    }

    /// What the composite takes from a result (rt_composite.rs `RtResult`).
    pub fn composite_input<'a>(&self, result: &'a wgpu::TextureView, z: &'a wgpu::TextureView) -> crate::rt_composite::RtResult<'a> {
        let c = self.config;
        crate::rt_composite::RtResult { result, z, weight: c.weight, fade: (c.fade_start_m, c.fade_end_m), keep: c.max_rough, debug: mirror::debug(c.debug) }
    }

    /// The result's views (tests).
    pub fn result_views(&self) -> Option<(wgpu::TextureView, wgpu::TextureView)> {
        self.state.lock().unwrap().targets.as_ref().map(|t| (t.out_view.clone(), t.z_view.clone()))
    }
}

/// (`--one-light-cache` bit 4) `source` with a hit's bounced light taken from the gather's
/// cell there, which holds the hit's whole light; the world probes are asked only while the
/// bit is off. A hit without a cell keeps its direct light and gets the sky as outside the
/// probes' volume.
pub(crate) fn reads_cells(source: &str) -> String {
    let mut s = source.to_owned();
    // (only the lighting of `--dynamic-lighting` asks the probes at a hit)
    if !s.contains("    let bounce = rc_sample_irradiance(o + h.t * d, h.n, -d);\n") {
        return s;
    }
    crate::rt_waves::swap(&mut s, "    let bounce = rc_sample_irradiance(o + h.t * d, h.n, -d);\n", "    var bounce = vec4f(0.);
    if ((br_bits() & 4u) != 0u) {
        let br_slot = br_hit(o + h.t * d, d, h.t);
        br_tally(select(9u, 8u, br_slot != LH_NONE));
        if (br_slot != LH_NONE) { return lh_cells[br_slot].light; }
    } else {
        bounce = rc_sample_irradiance(o + h.t * d, h.n, -d);
    }
");
    let no_cell = crate::rooms_traced_light::no_cell();
    if !no_cell.is_empty() {
        const AFTER: &str = "    let coverage = select(clamp(bounce.a, 0.0, 1.0), 0.0, (h.flags & RT_HF_WATER) != 0u);\n";
        crate::rt_waves::swap(&mut s, AFTER, &format!("{no_cell}{AFTER}"));
    }
    crate::mirrored_windows::past_the_cells(&mut s);
    crate::rt_gi::lumen::hit_cache::hits_read_cells(&mut s, "rr.cam.xyz");
    s
}

#[cfg(test)]
mod denoise_tests;

#[cfg(test)]
mod tests {
    #[test]
    fn reflection_history_tracks_editor_and_room_changes_only_on_current_draws() {
        use crate::sky::GpuLight;
        let eye = glam::Vec3::ZERO;
        let view = crate::Camera::new(eye, 0., 0., 16. / 9.);
        let cur = super::Cam {
            vp: view.view_proj(), eye, fwd: view.forward(), prev_half: Some((640, 360)),
        };
        let lamp = GpuLight {
            pos: [1., 3., 2.], intensity: 300., color: [0.7, 1., 0.8], range: 5.,
            ..Default::default()
        };
        let off = GpuLight { intensity: 0., ..lamp };
        let moved = GpuLight { pos: [1., 2., 4.], ..lamp };
        let mut state = super::State { frame: 42, ..Default::default() };
        state.stats.glass_frames = 15;
        let mut draw = |lamps, room| {
            let sources = super::LocalSources { editor: GpuLight::editor_sources(lamps), room };
            let prev = state.prior_reflection(cur, sources);
            state.made = Some(cur);
            prev.err()
        };
        let edit = Some("editor lights changed");
        assert_eq!(draw(vec![], 0), Some("dropped"));
        assert_eq!(draw(vec![off], 0), None, "a dark row changes no radiance");
        assert_eq!(draw(vec![lamp], 0), edit);
        assert_eq!(draw(vec![lamp], 0), None, "same effective sources, new allocation");
        assert_eq!(draw(vec![moved], 0), edit);
        assert_eq!(draw(vec![lamp], 0), edit, "undo");
        assert_eq!(draw(vec![], 0), edit, "removal");
        assert_eq!(draw(vec![], 0), None);
        assert_eq!(draw(vec![], 1), Some("room lights changed"));
        assert_eq!(draw(vec![], 1), None);
        assert_eq!(draw(vec![lamp], 2), edit, "simultaneous edits");
        assert_eq!(draw(vec![lamp], 2), None, "consume both edits at once");
        assert_eq!(draw(vec![], 0), edit);
        assert_eq!(draw(vec![], 0), None);
        assert_eq!(state.frame, 42);
        assert_eq!(state.stats.glass_frames, 15);
        assert_eq!(state.prior_reflection(super::Cam { eye: glam::Vec3::X * 100., ..cur },
            super::LocalSources::default()).err(), Some("camera jump"));
    }

    #[test]
    fn reflection_gap_retires_glass_and_camera_without_resetting_totals() {
        let mut state = super::State {
            frame: 12,
            made: Some(super::Cam {
                vp: glam::Mat4::IDENTITY,
                eye: glam::Vec3::ZERO,
                fwd: glam::Vec3::Z,
                prev_half: Some((80, 64)),
            }),
            previous_camera_available: true,
            glass_ready: true,
            active_size: Some((160, 128)),
            ..Default::default()
        };
        state.stats.glass_frames = 12;
        state.invalidate_history("missing_gbuffer");
        assert_eq!(state.skipped, Some("missing_gbuffer"));
        assert!(!state.glass_ready && !state.previous_camera_available);
        assert!(state.made.is_none());
        assert_eq!(state.frame, 0);
        assert_eq!(state.stats.glass_frames, 12);
        assert_eq!(state.active_size, Some((160, 128)));
    }

    /// (`--one-light-cache` bit 4) both trace kernels read the cells and validate.
    #[test]
    fn one_light_cache_reflections_read_the_cells() {
        use wgpu::naga;
        crate::radiance_cache::with_lumen_radiance_cache(true, || {
            super::waves::tests::launch(super::waves::tests::play(), false, || crate::one_light_cache::with_launched(|| {
                let s = super::reads_cells(&super::source_with_hemisphere(false));
                assert!(s.contains("br_hit(o + h.t * d, d, h.t)"), "no probe bounce to replace");
                // a hit without a cell is counted, leaves the bounce uncovered and so keeps the
                // sky term and its direct light: never nothing
                assert!(s.contains("br_tally(select(9u, 8u, br_slot != LH_NONE));"));
                assert!(s.contains("var bounce = vec4f(0.);"));
                assert!(s.contains("fallback = (1.0 - coverage) * rr.params.z * rt_sun_visible(p, sky_dir, rr.fwd.w);"));
                assert!(s.contains("let direct = rt_hit_light_ex(h, o, d, fallback,"));
                let module = naga::front::wgsl::parse_str(&s).unwrap_or_else(|e| panic!("{}", e.emit_to_string(&s)));
                let info = naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
                    .validate(&module)
                    .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&s)));
                for (name, text) in waves::kernel_texts(&s).into_iter().chain([("mirror", super::mirror::with_enabled(true, || super::reads_cells(&super::composed(false, &super::mirror::pass()))))]) {
                    assert!(text.contains("br_hit("), "{name}");
                    let module = naga::front::wgsl::parse_str(&text).unwrap_or_else(|e| panic!("{name}: {}", e.emit_to_string(&text)));
                    naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
                        .validate(&module)
                        .unwrap_or_else(|e| panic!("{name}: {}", e.emit_to_string(&text)));
                }
                for entry in ["rr_trace", "rr_trace_glass"] {
                    let at = module.entry_points.iter().position(|e| e.name == entry).unwrap();
                    let used = info.get_entry_point(at);
                    let buffers = module.global_variables.iter()
                        .filter(|(h, v)| matches!(v.space, naga::AddressSpace::Storage { .. } | naga::AddressSpace::Uniform) && !used[*h].is_empty())
                        .count();
                    eprintln!("{entry}: {buffers} buffers");
                    assert!(buffers <= 30, "{entry}: {buffers} buffers");
                }
            }));
        });
    }

    use super::*;

    #[test]
    fn the_uniform_matches_its_wgsl_struct() {
        let src = shader_source();
        let m = wgpu::naga::front::wgsl::parse_str(&src).unwrap_or_else(|e| panic!("{}", e.emit_to_string(&src)));
        wgpu::naga::valid::Validator::new(wgpu::naga::valid::ValidationFlags::all(), wgpu::naga::valid::Capabilities::all()).validate(&m).unwrap_or_else(|e| panic!("{}", e.emit_to_string(&src)));
        let (_, ty) = m.types.iter().find(|(_, t)| t.name.as_deref() == Some("RtRefl")).expect("RtRefl");
        let wgpu::naga::TypeInner::Struct { span, .. } = ty.inner else { panic!() };
        assert_eq!(span as usize, std::mem::size_of::<RtRefl>());
    }

    #[test]
    fn wave_optics_history_height_tracks_the_previous_camera() {
        let eye = Vec3::new(-6860.5, 6.7, 6065.0);
        let mut camera = crate::Camera::new(eye, -2.2, -0.37, 16.0 / 9.0);
        camera.fov_y_deg = 59.0;
        for (roll, jitter) in [(0.0, [0.0, 0.0]), (0.34, [0.004, -0.002])] {
            camera.roll = roll;
            camera.jitter = jitter;
            let cam = Cam { vp: camera.view_proj(), eye, fwd: camera.forward(), prev_half: None };
            let [x, y, intercept, _] = cam.height_plane();
            for offset in [Vec3::new(-42.0, -2.66, 10.0), Vec3::new(-290.0, -2.66, 125.0), Vec3::new(-320.0, 12.0, 165.0)] {
                let clip = cam.vp * (eye + offset).extend(1.0);
                let u = 0.5 + 0.5 * clip.x / clip.w;
                let v = 0.5 - 0.5 * clip.y / clip.w;
                let height = (x * u + y * v + intercept) * offset.dot(cam.fwd);
                assert!((height - offset.y).abs() < 0.002, "bank height {height}, expected {}", offset.y);
            }
        }
    }

    #[test]
    fn the_config_reads_its_defaults() {
        let c = RtReflectConfig::default();
        let s = crate::rt_scene::RtSceneConfig::default();
        assert!(c.fade_start_m < c.fade_end_m && c.fade_end_m <= s.scene_radius_m);
        assert!(c.max_rough > 0.0 && c.max_rough <= 1.0 && c.clamp > 0.0);
    }

    // Exercise the production retry loop with deterministic intersections. The
    // query returns no surface data for distance-only hits, just as rt_hit_ex does.
    #[test]
    fn glass_retry_gpu_preserves_the_first_accepted_surface_and_shades_the_final_hit() {
        let shader = crate::look::with_shader_features(crate::look::ShaderFeatures::NONE, shader_source);
        let mut src = String::new();
        for name in ["struct RtHit {", "fn rr_glass_hit("] {
            let body = &shader[shader.find(name).unwrap()..];
            src.push_str(&body[..body.find("\n}").unwrap() + 2]);
            src.push('\n');
        }
        src += r#"
var<private> distances: vec4f;
var<private> normal: vec3f;
var<private> starts: vec4f;
var<private> queries: u32;
fn rt_hit_ex(o: vec3f, d: vec3f, tmin: f32, tmax: f32, stop_on_bf: bool, cutoff: f32) -> RtHit {
    var h: RtHit;
    starts[queries] = tmin;
    h.t = distances[queries];
    queries++;
    h.hit = h.t < tmax;
    if (h.hit && h.t >= cutoff) {
        h.n = normal;
        h.albedo = vec3f(1.);
    }
    return h;
}
@group(0) @binding(0) var<storage, read_write> results: array<vec4f>;
@compute @workgroup_size(1)
fn furnace(@builtin(global_invocation_id) id: vec3u) {
    let n = vec3f(0., 0., 1.);
    normal = n;
    distances = vec4f(0.10, 0.20, 0.30, 0.40);
    var reach = 100.;
    if (id.x >= 1u && id.x <= 3u) {
        distances = vec4f(0.24, 0.45, 0.60, 0.75);
        if (id.x == 1u) { normal = vec3f(0., 1., 0.); }
        if (id.x == 2u) { normal = vec3f(1., 0., 0.); }
    }
    if (id.x == 4u) { reach = 0.13; }
    if (id.x == 5u) { reach = 0.08; }
    let h = rr_glass_hit(vec3f(0.), n, vec3f(0.), n, select(3., 40., id.x == 0u), reach);
    results[id.x * 2u] = vec4f(select(0., 1., h.hit), h.t, h.albedo.r, f32(queries));
    results[id.x * 2u + 1u] = starts;
}
"#;
        let Some(rows) = crate::metal_energy_tests::read_grid(src, 6, 1) else { return };
        // Four nearby hits still shade the fourth. A lintel at its exact cutoff
        // survives, while a side jamb or parallel pane there needs another ray.
        for (i, (distance, count)) in [(0.40, 4.), (0.24, 1.), (0.45, 2.), (0.45, 2.)].into_iter().enumerate() {
            assert_eq!(rows[i][..4], [1., distance, 1., count], "case {i}");
        }
        for (got, expected) in rows[0][4..].iter().zip([0.05, 0.16, 0.26, 0.36]) {
            assert!((got - expected).abs() < 1e-6, "retry origins {:?}", rows[0]);
        }
        // Exhaustion after a rejected hit and an immediate miss each end the trace.
        for row in &rows[4..] {
            assert_eq!([row[0], row[3]], [0., 1.]);
        }
    }

    #[test]
    fn adaptive_glass_switch_is_explicit_and_last_wins() {
        assert!(!adaptive_glass_in(["--play", "--glass-rt"]));
        assert!(adaptive_glass_in(["--no-adaptive-glass", "--adaptive-glass"]));
        assert!(!adaptive_glass_in(["--adaptive-glass", "--no-adaptive-glass", "--adaptive-glasses"]));
    }

    #[test]
    fn adaptive_glass_validates_with_and_without_reflected_windows() {
        for traced_windows in [false, true] {
            let f = crate::look::ShaderFeatures {
                rt_reflect: true,
                glass_rt: true,
                adaptive_glass: true,
                traced_windows,
                glass_reproject: true,
                ..crate::look::ShaderFeatures::ALL
            };
            let src = crate::look::with_shader_features(f, shader_source);
            crate::cache_visibility_test::validate(&src);
        }
    }

    // Run the real dispatch on synthetic panes. Substitute the G-buffer and
    // mirror query so that the GPU can report both ray counts and coverage.
    #[test]
    fn adaptive_glass_gpu_preserves_edges_near_panes_and_odd_extents() {
        let f = crate::look::ShaderFeatures { adaptive_glass: true, glass_rt: true, ..crate::look::ShaderFeatures::NONE };
        let shader = crate::look::with_shader_features(f, || crate::look::sf_select(crate::wgsl!("rt_reflect.wgsl")));
        let start = shader.find("fn rr_share_glass(").unwrap();
        let end = shader.find("fn rr_glass_mirror(").unwrap();
        let base = shader.find("// The lower corner of a 2 x 2 block").unwrap()..shader.find("@compute @workgroup_size(8, 8)\nfn rr_trace_glass(").unwrap();
        let body = shader[start..end]
            .replace(&shader[base], "")
            .replace("@compute @workgroup_size(8, 8)", "")
            .replace("@builtin(global_invocation_id) ", "")
            .replace("textureLoad(rr_gb_n, ", "normal(")
            .replace("textureLoad(rr_gb_c, ", "response(")
            .replace("textureLoad(rr_gb_d, ", "response(")
            .replace("textureStore(rr_out_a, ", "record(");
        let mut src = String::from(r#"
@group(0) @binding(0) var<storage,read_write> results: array<vec4f>;
struct Params { size: vec4u, fwd: vec4f, limits: vec4f }
struct Camera { inv_view_proj: mat4x4f }
var<private> rr: Params;
var<private> look: Camera;
var<private> which: u32;
var<private> rays: f32;
var<private> writes: vec4f;
const RR_GLASS_ALPHA = 0.85;
const RR_NONE = -1.0;
fn rr_pos(p: vec2i) -> vec4f {
    let far = select(100., 100.5, which == 3u && all(p == vec2i(1)));
    return vec4f(vec2f(p) * 0.1, select(far, 10., which == 1u), 1.);
}
fn normal(p: vec2i, mip: i32) -> vec4f {
    if (which == 2u && all(p == vec2i(1))) { return vec4f(0.); }
    if (which == 4u && all(p == vec2i(1))) { return vec4f(0.4,0.5,1.,1.); }
    return vec4f(0.5,0.5,1.,1.);
}
fn response(p: vec2i, mip: i32) -> vec4f {
    return vec4f(select(1., 0., which == 6u && all(p == vec2i(1))));
}
fn rr_share_base(g: vec2u) -> vec2i { return vec2i(g * 2u); }
fn rr_glass_mirror(n: vec4f, c: vec4f, g: vec4f, d: vec4f, z: f32) -> vec4f {
    rays += 1.;
    return vec4f(c.xyz, 10.);
}
fn record(p: vec2i, v: vec4f) {
    writes[p.x + 2*p.y] += select(-1., 1., v.a > 0.);
}
@compute @workgroup_size(1)
fn furnace(@builtin(global_invocation_id) gid: vec3u) {
    which = gid.x;
    rr.size = vec4u(0u,0u,select(2u,1u,which==5u),1080u);
    rr.fwd.z = 1.;
    rr.limits.y = 400.;
    look.inv_view_proj[1].y = select(0.54, 0.12, which == 7u);
    rr_trace_glass(vec3u(0u));
    results[2u*gid.x] = vec4f(rays);
    results[2u*gid.x+1u] = writes;
}
"#);
        src.push_str(&body);
        crate::cache_visibility_test::validate(&src);
        let Some(rows) = crate::metal_energy_tests::read_grid(src, 8, 1) else { return };
        for (i, expected) in [1., 4., 3., 4., 4., 2., 3., 4.].into_iter().enumerate() {
            assert_eq!(rows[i][0], expected, "scenario {i} ray count");
            let writes = match i {
                2 => [1.,1.,1.,0.], // no writes to a mullion
                5 => [1.,0.,1.,0.], // active width one
                6 => [1.,1.,1.,-1.], // zero response keeps the invalid-hit sentinel
                _ => [1.;4],
            };
            assert_eq!(&rows[i][4..], &writes, "scenario {i} each pixel has one owner");
        }
    }

    #[test]
    fn glass_history_gpu_follows_the_matching_image_and_releases_stale_colour() {
        let shader = crate::wgsl!("sky_resolve.wgsl");
        let start = shader.find("fn rs_glass_match(").unwrap();
        let end = shader.find("fn rs_glass_history(").unwrap();
        let body = &shader[start..end];
        let mut src = String::from(r#"
@group(0) @binding(0) var<storage,read_write> results: array<vec4f>;
@compute @workgroup_size(1)
fn furnace() {
    let dark = vec3f(0.1);
    let light = vec3f(0.9);
    let now = vec3f(0.5);
    results[0] = vec4f(rs_glass_match(dark, light, light), 0.);
    results[1] = vec4f(rs_glass_match(dark, light, dark).x, rs_glass_match(dark, light, now));
}
"#);
        src.push_str(body);
        crate::cache_visibility_test::validate(&src);
        let Some(rows) = crate::metal_energy_tests::read_grid(src, 1, 1) else { return };
        for (actual, expected) in rows[0].into_iter().zip([0.9,0.9,0.9,0.,0.1,0.5,0.5,0.5]) {
            assert!((actual - expected).abs() < 1e-4, "reflection, room, disocclusion: {:?}", rows[0]);
        }
    }

    #[test]
    fn glass_trace_and_skyline_handoff_validate_across_feature_variants() {
        for (rt_refine, cinematic_reflections, wave_optics, photoreal) in [
            (false, false, false, false),
            (true, false, false, false),
            (false, true, false, false),
            (true, true, false, false),
            (false, false, true, true),
            (false, true, true, false),
            (true, true, true, true),
        ] {
            for interior_pbr in [false, true] {
                let f = crate::look::ShaderFeatures {
                    rt_reflect: true,
                    rt_refine,
                    cinematic_reflections,
                    wave_optics,
                    photoreal,
                    supermarket: interior_pbr,
                    interior_pbr,
                    unified_reflect: true,
                    ..crate::look::ShaderFeatures::NONE
                };
                let src = crate::look::with_shader_features(f, shader_source);
                assert!(src.contains("fn rr_trace_glass("), "missing full-res glass trace entry point");
                assert!(src.contains("fn rr_skyline_far_hit("), "missing skyline field miss handoff");
                assert!(src.contains("rr_skyline_field"), "missing skyline field binding");
                assert!(src.contains("rr_prev_hdr") && src.contains("fn rr_ssr_water("), "missing Hybrid Hi-Z SSR water reflection path");
                assert!(src.contains("atmo_gain"), "missing exact physical sun_toa gain");
                assert!(src.contains("let is_reveal =") && src.contains("let is_self ="), "missing recessed reveal & curved self-hit retry skip");
                assert!(src.contains("smoothstep(0.0, pen, h - ray_y)"), "rr_skyline_far_hit must not falsely darken open sky above skyline");
                let m = wgpu::naga::front::wgsl::parse_str(&src).unwrap_or_else(|e| panic!("rt_refine={rt_refine} interior_pbr={interior_pbr}: {}", e.emit_to_string(&src)));
                wgpu::naga::valid::Validator::new(wgpu::naga::valid::ValidationFlags::all(), wgpu::naga::valid::Capabilities::all())
                    .validate(&m)
                    .unwrap_or_else(|e| panic!("rt_refine={rt_refine} interior_pbr={interior_pbr}: {e:?}"));
                let has_entry = m.entry_points.iter().any(|ep| ep.name == "rr_trace_glass");
                assert!(has_entry, "naga module missing rr_trace_glass entry point");
                // Also verify with `--optics-pbr` enabled (overcast-accurate RT sky miss path).
                let src_op = crate::optics_pbr::with_enabled(true, || crate::look::with_shader_features(f, shader_source));
                let m_op = wgpu::naga::front::wgsl::parse_str(&src_op).unwrap_or_else(|e| panic!("optics_pbr rt_refine={rt_refine} interior_pbr={interior_pbr}: {}", e.emit_to_string(&src_op)));
                wgpu::naga::valid::Validator::new(wgpu::naga::valid::ValidationFlags::all(), wgpu::naga::valid::Capabilities::all())
                    .validate(&m_op)
                    .unwrap_or_else(|e| panic!("optics_pbr rt_refine={rt_refine} interior_pbr={interior_pbr}: {e:?}"));
            }
        }
    }

    /// (`--traced-windows`) off unless its switch is the last of the two; not part of `--window-glass`.
    #[test]
    fn traced_windows_is_off_unless_its_switch_is_last() {
        let a = |v: &[&str]| v.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        assert!(!traced_windows_in(&a(&[])), "off by default");
        assert!(!traced_windows_in(&a(&["--play-look", "--glass-rt", "--window-glass"])), "not in the play look or the window glass");
        assert!(traced_windows_in(&a(&["--shots", "v.json", "--play-look", "--traced-windows"])));
        assert!(!traced_windows_in(&a(&["--traced-windows", "--no-traced-windows"])));
        assert!(traced_windows_in(&a(&["--no-traced-windows", "--traced-windows", "--bench"])));
        assert!(!traced_windows_in(&a(&[concat!("--traced-windows", "s")])), "exact names only");
    }

    /// (`--glass-reproject`) off unless `--glass-reproject` is the last of the two.
    #[test]
    fn glass_reproject_is_opt_in_and_the_last_switch_wins() {
        let a = |v: &[&str]| v.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        // off by default: 2026-12-08 A/B, +0.17-0.84 ms GPU per 1080p path for about 7 % less smear
        assert!(!glass_reproject_in(&a(&[])), "off by default");
        assert!(!glass_reproject_in(&a(&["--play", "--glass-rt"])), "not in the play look");
        assert!(glass_reproject_in(&a(&["--play", "--glass-reproject"])));
        assert!(!glass_reproject_in(&a(&["--play", "--no-glass-reproject"])));
        assert!(glass_reproject_in(&a(&["--no-glass-reproject", "--glass-reproject"])));
        assert!(!glass_reproject_in(&a(&["--glass-reproject", "--no-glass-reproject", "--bench"])));
        assert!(!glass_reproject_in(&a(&[concat!("--glass-reproject", "s")])), "exact names only");
    }

    /// (`--traced-windows`) the glass trace's window hits (`wg_window_hit`) validate with each
    /// variant of the hit's light, and none of the switch's code is in the pass without it, the
    /// window glass on or off.
    #[test]
    fn traced_windows_hits_validate_and_are_absent_when_off() {
        for (rt_refine, source_lighting) in [(false, false), (true, false), (false, true), (true, true)] {
            for interior_pbr in [false, true] {
                let base = crate::look::ShaderFeatures {
                    source_lighting,
                    enclosed_light: source_lighting && interior_pbr,
                    rt_reflect: true,
                    rt_refine,
                    supermarket: interior_pbr,
                    interior_pbr,
                    unified_reflect: true,
                    glass_rt: true,
                    ..crate::look::ShaderFeatures::NONE
                };
                let on = crate::look::with_shader_features(crate::look::ShaderFeatures { traced_windows: true, ..base }, shader_source);
                assert!(on.contains("fn wg_window_hit(") && on.contains("wg_window_hit(hit, o, l, rad, gd.a)"), "compiled in with the switch");
                assert!(!on.contains("// sf:"), "no marker is left");
                assert_eq!(on.contains("let indigo_n ="), !source_lighting);
                assert_eq!(on.contains("let run_on = run_h < share;"), !source_lighting);
                let m = wgpu::naga::front::wgsl::parse_str(&on).unwrap_or_else(|e| panic!("rt_refine={rt_refine} interior_pbr={interior_pbr}: {}", e.emit_to_string(&on)));
                wgpu::naga::valid::Validator::new(wgpu::naga::valid::ValidationFlags::all(), wgpu::naga::valid::Capabilities::all())
                    .validate(&m)
                    .unwrap_or_else(|e| panic!("window glass rt_refine={rt_refine} interior_pbr={interior_pbr}: {e:?}"));
                let off = crate::look::with_shader_features(base, shader_source);
                assert!(!off.contains("wg_window_hit") && !off.contains("WG_HIT_NEAR"), "off: none of the switch's code");
                let glass = crate::look::with_shader_features(crate::look::ShaderFeatures { window_glass: true, ..base }, shader_source);
                assert!(!glass.contains("wg_window_hit") && !glass.contains("WG_SHELL_M"), "--window-glass alone: none of the switch's code");
            }
        }
    }

    #[test]
    fn glass_detail_follows_real_windows_unless_told() {
        let a = |v: &[&str]| v.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        assert!(!glass_detail_in(&a(&["--play", "--play-look", "--glass-rt"])), "off by default");
        assert!(glass_detail_in(&a(&["--real-windows"])));
        assert!(!glass_detail_in(&a(&["--no-glass-detail", "--real-windows"])));
        assert!(glass_detail_in(&a(&["--glass-detail"])));
    }

    /// (`--glass-detail`) the leaves and the relief validate with each form of the solid trace, and
    /// the leaf query is absent without the switch or without the leaves it reads.
    #[test]
    fn glass_detail_validates_and_is_absent_when_off() {
        for (photoreal, trace_cutouts) in [(false, false), (true, false), (true, true)] {
            for physical_materials in [false, true] {
                let base = crate::look::ShaderFeatures {
                    photoreal, trace_authored: trace_cutouts, physical_materials,
                    rt_reflect: true, unified_reflect: true, glass_rt: true, traced_windows: true, rt_shadows: true, rt_leaf_shadows: true,
                    ..crate::look::ShaderFeatures::NONE
                };
                let on = crate::look::with_shader_features(crate::look::ShaderFeatures { glass_detail: true, ..base }, shader_source);
                assert!(on.contains("fn rr_leaf_hit(") && on.contains("const RT_GLASS_DETAIL: bool = true;"));
                crate::cache_visibility_test::validate(&on);
                let bare = crate::look::ShaderFeatures { glass_detail: true, rt_leaf_shadows: false, ..base };
                for f in [base, bare] {
                    let off = crate::look::with_shader_features(f, shader_source);
                    assert!(!off.contains("fn rr_leaf_hit(") && off.contains("const RT_GLASS_DETAIL: bool = false;"));
                    crate::cache_visibility_test::validate(&off);
                }
            }
        }
    }

    /// (`--glass-detail`) The shader's own packing, through a ten-bit store: the traced mirror
    /// turns by a sixth of what the plain store turned it, and a plain reader still gets the normal.
    #[test]
    fn a_pane_normal_keeps_its_mirror_still_gpu() {
        let common = crate::look::with_shader_features(crate::look::ShaderFeatures { glass_detail: true, ..crate::look::ShaderFeatures::NONE },
            || crate::look::sf_select(crate::wgsl!("look_common.wgsl")));
        let start = common.find("const LK_PANE_TOP").unwrap();
        let body = &common[start..start + common[start..].find("return normalize(q);\n}\n").unwrap() + 23];
        let src = String::from(r#"
@group(0) @binding(0) var<storage,read_write> results: array<vec4f>;
fn store(e: vec3f) -> vec3f { return floor(e * 1023.0 + 0.5) / 1023.0; }
fn turn(a: vec3f, b: vec3f) -> f32 { return 2.0 * degrees(length(a - b)); }
@compute @workgroup_size(1)
fn furnace(@builtin(global_invocation_id) gid: vec3u) {
    var sum = vec2f(0.0);
    var most = vec2f(0.0);
    for (var i = 0u; i < 512u; i++) {
        // row 0 all round and near upright (a street's panes), row 1 any way, row 2 along the diagonals
        let k = f32(gid.x * 512u + i);
        let a = select(k * 2.3999632, 0.7853982 + 1.5707963 * f32(i & 3u) + (k / 65536.0 - 0.5) * 0.01, gid.y == 2u);
        let y = select((fract(k * 0.7548777) - 0.5) * 0.03, fract(k * 0.7548777) * 2.0 - 1.0, gid.y == 1u);
        let h = sqrt(1.0 - y * y);
        let n = vec3f(h * cos(a), y, h * sin(a));
        let e = store(lk_pane_pack(n));
        let was = turn(n, normalize(store(n * 0.5 + 0.5) * 2.0 - 1.0));
        let now = turn(n, lk_pane_unpack(e));
        let plain = turn(n, normalize(e * 2.0 - 1.0));
        sum += vec2f(was, now);
        most = max(most, vec2f(now, plain));
    }
    results[2u * (gid.y * 64u + gid.x)] = vec4f(sum / 512.0, most);
}
"#) + body;
        crate::cache_visibility_test::validate(&src);
        let Some(rows) = crate::metal_energy_tests::read_grid(src, 64, 3) else { return };
        for (i, r) in rows.iter().enumerate() {
            assert!(r[1] < 0.02 && r[1] * 4.0 < r[0] && r[2] < 0.04, "group {i}: mean was {} now {}, most {} degrees", r[0], r[1], r[2]);
            assert!(r[3] < 0.8, "group {i}: a plain reader is {} degrees out", r[3]);
        }
    }

    #[test]
    fn hybrid_reflect_validates_and_strips_cleanly_when_off() {
        let base_f = crate::look::ShaderFeatures {
            rt_reflect: true,
            rt_refine: true,
            unified_reflect: true,
            interior_volumes: true,
            station: true,
            station_patina: true,
            hybrid_reflect: false,
            ..crate::look::ShaderFeatures::NONE
        };
        let off_src = crate::look::with_shader_features(base_f, shader_source);
        // (`rr_prev_hdr`, binding 9, is the water's Hi-Z SSR pyramid and stays; the pre-pass shares it)
        assert!(!off_src.contains("rr_ssr_samp"), "hybrid SSR sampler binding must compile out when hybrid_reflect=false");
        assert!(!off_src.contains("rr_ao_z"), "hybrid ao_z binding must compile out when hybrid_reflect=false");
        assert!(!off_src.contains("fn rr_hybrid_ssr("), "hybrid SSR function must compile out when hybrid_reflect=false");
        assert!(off_src.contains("(c.y + rr.cam.y) < 0.0"), "legacy station bypass must stay intact when hybrid_reflect=false");

        for rt_refine in [false, true] {
            for interior_pbr in [false, true] {
                for interior_volumes in [false, true] {
                    let f = crate::look::ShaderFeatures {
                        rt_reflect: true,
                        rt_refine,
                        supermarket: interior_pbr,
                        interior_pbr,
                        interior_volumes,
                        station: interior_volumes,
                        station_patina: interior_volumes,
                        unified_reflect: true,
                        hybrid_reflect: true,
                        ..crate::look::ShaderFeatures::NONE
                    };
                    let src = crate::look::with_shader_features(f, shader_source);
                    assert!(src.contains("rr_prev_hdr") && src.contains("rr_ao_z") && src.contains("rr_ssr_samp"), "missing hybrid SSR bindings");
                    assert!(src.contains("fn rr_hybrid_ssr("), "missing hybrid SSR pre-pass");
                    assert!(!src.contains("(c.y + rr.cam.y) < 0.0"), "station-only y < 0.0 bypass must be removed when hybrid_reflect=true");
                    assert!(!src.contains("// sf:"), "leftover sf directive in hybrid rt_reflect.wgsl");
                    if interior_volumes {
                        assert!(src.contains("if (iv_tr.seal_sky > 0.5 && n.y < 0.70 && rough >= 0.10) {"));
                        assert!(src.contains("in_int_floor = in_int_floor || (iv_tr.seal_sky > 0.5 && n.y > 0.85);"));
                    }
                    let m = wgpu::naga::front::wgsl::parse_str(&src)
                        .unwrap_or_else(|e| panic!("hybrid rt_refine={rt_refine} pbr={interior_pbr} iv={interior_volumes}: {}", e.emit_to_string(&src)));
                    wgpu::naga::valid::Validator::new(wgpu::naga::valid::ValidationFlags::all(), wgpu::naga::valid::Capabilities::all())
                        .validate(&m)
                        .unwrap_or_else(|e| panic!("hybrid rt_refine={rt_refine} pbr={interior_pbr} iv={interior_volumes}: {e:?}"));
                    for ep in ["rr_trace", "rr_trace_glass", "rr_temporal", "rr_atrous"] {
                        assert!(m.entry_points.iter().any(|e| e.name == ep), "missing entry point {ep}");
                    }
                    let (_, ty) = m.types.iter().find(|(_, t)| t.name.as_deref() == Some("RtRefl")).expect("RtRefl");
                    let wgpu::naga::TypeInner::Struct { span, .. } = ty.inner else { panic!() };
                    assert_eq!(span as usize, std::mem::size_of::<RtRefl>());
                }
            }
        }
    }

    #[test]
    fn sky_light_hybrid_ssr_validates_and_strips_cleanly_when_off() {
        let validate = |label: &str, src: &str| {
            assert!(!src.contains("// sf:"), "{label}: leftover sf directive");
            let m = wgpu::naga::front::wgsl::parse_str(src).unwrap_or_else(|e| panic!("{label}: {}", e.emit_to_string(src)));
            wgpu::naga::valid::Validator::new(wgpu::naga::valid::ValidationFlags::all(), wgpu::naga::valid::Capabilities::all())
                .validate(&m)
                .unwrap_or_else(|e| panic!("{label}: {e:?}"));
        };
        let off = crate::look::ShaderFeatures {
            cinematic: true,
            screen_reflect: true,
            unified_reflect: true,
            interior_volumes: true,
            station: true,
            station_patina: true,
            hybrid_reflect: false,
            ..crate::look::ShaderFeatures::NONE
        };
        crate::look::with_shader_features(off, || {
            let general = crate::look::city_shader_source_class(crate::look::CITY_GENERAL);
            assert!(!general.contains("hyb_fl_hi"), "hybrid SSR must strip cleanly from sky_light.wgsl when off");
            assert!(!general.contains("sr_bias"), "HiZ IGN jitter must strip cleanly when off");
            assert!(!general.contains("fx_j"), "HiZ sub-texel phase jitter must strip cleanly when off");
            validate("city general hybrid off", &general);
        });
        for (unified_reflect, interior_volumes) in [(false, false), (true, false), (false, true), (true, true)] {
            let on = crate::look::ShaderFeatures {
                cinematic: true,
                screen_reflect: true,
                unified_reflect,
                interior_volumes,
                station: interior_volumes,
                station_patina: interior_volumes,
                hybrid_reflect: true,
                ..crate::look::ShaderFeatures::NONE
            };
            crate::look::with_shader_features(on, || {
                let general = crate::look::city_shader_source_class(crate::look::CITY_GENERAL);
                let props = crate::look::props_city_source(crate::look::city_shader_source_variant_probes(
                    crate::ambient::ShaderLevels::Plane,
                    crate::look::ShadowLevels::Near,
                    false,
                ));
                assert!(general.contains("hyb_fl_hi"), "missing global satin floor SSR in sky_light.wgsl");
                assert!(general.contains("mix(0.24, 0.04, clamp(sky_streak_w, 0.0, 1.0))"), "missing close-contact wet-mirror clamp");
                assert!(general.contains("sr_bias") && general.contains("fx_j"), "missing HiZ IGN phase jitter");
                validate(&format!("city general ur={unified_reflect} iv={interior_volumes}"), &general);
                validate(&format!("props ur={unified_reflect} iv={interior_volumes}"), &props);
            });
        }
    }

    #[test]
    fn hybrid_reflect_gpu_compute_pipelines_compile_and_accept_ssr_inputs() {
        let Some(ctx) = crate::rt_scene::test_context() else { return };
        let f = crate::look::ShaderFeatures {
            rt_reflect: true,
            rt_refine: true,
            unified_reflect: true,
            interior_volumes: true,
            station: true,
            station_patina: true,
            hybrid_reflect: true,
            ..crate::look::ShaderFeatures::NONE
        };
        crate::look::with_shader_features(f, || {
            let d = &ctx.device;
            let scope = d.push_error_scope(wgpu::ErrorFilter::Validation);
            let verts = [crate::scene::Vertex { pos: [0.0; 3], normal: 0x0000_7f00, color: 0xffff_ffff }];
            let idx = [0u32, 0, 0];
            let vbuf = d.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: None, contents: bytemuck::cast_slice(&verts), usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::BLAS_INPUT });
            let ibuf = d.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: None, contents: bytemuck::cast_slice(&idx), usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::BLAS_INPUT });
            let mbuf = d.create_buffer(&wgpu::BufferDescriptor { label: None, size: 256, usage: wgpu::BufferUsages::STORAGE, mapped_at_creation: false });
            let lbuf = d.create_buffer(&wgpu::BufferDescriptor { label: None, size: crate::look::LOOK_UNIFORM_BYTES as u64, usage: wgpu::BufferUsages::UNIFORM, mapped_at_creation: false });
            let scene = crate::rt_scene::RtScene::new(d, &ctx.queue, crate::rt_scene::RtSceneInit { vertex_buf: &vbuf, index_buf: &ibuf, material_buf: &mbuf, look_buf: &lbuf, kit_albedo_view: None, kit_orm_view: None, kit_normal_view: None, kit_layers: 1 });
            let rr = RtReflect::new(d, &ctx.queue, &scene);
            assert!(rr.hybrid_reflect());
            let prev_hdr = dummy_tex(d, "test-prev-hdr", RESULT_FORMAT);
            let ao_z = dummy_tex(d, "test-ao-z", Z_FORMAT);
            let samp = d.create_sampler(&wgpu::SamplerDescriptor { mag_filter: wgpu::FilterMode::Linear, min_filter: wgpu::FilterMode::Linear, ..Default::default() });
            rr.set_hybrid_ssr_inputs(&prev_hdr, &ao_z, &samp);
            rr.set_hybrid_ssr(Some(HybridSsrInputs { prev_hdr: &prev_hdr, ao_z: &ao_z, sampler: &samp }));
            rr.clear_hybrid_ssr_inputs();
            if let Some(e) = pollster::block_on(scope.pop()) {
                panic!("Metal/wgpu validation error compiling hybrid RtReflect pipelines: {e}");
            }
        });
    }
}
