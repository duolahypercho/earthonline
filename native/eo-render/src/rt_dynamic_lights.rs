//! Real-time dynamic moving-vehicle emitters (`--rt-dynamic-lights` / `--no-rt-dynamic-lights`)
//! for the RTGI / DDGI local-light bounce path (`RtScene` `rt_local_lights`).
//!
//! Why a dedicated RT dynamic-emitter slice?
//! `SkyGpu::encode_lights` (`sky_lights.wgsl::lights_agents`) frustum-culls vehicle headlamps to
//! the camera frustum, omits rear lamps unless `--rear-lamps` / `--car-lamps` is active, and skips
//! all vehicle lamps during daytime tunnels when outdoor `terms.vehicle_lamps == 0`.
//!
//! When enabled, this module extracts up to [`MAX_RT_DYNAMIC_LIGHTS`] (32 = up to 16 nearest
//! active moving vehicles × headlight + taillight/brake emitter) within [`RT_DYNAMIC_LIGHT_RADIUS_M`]
//! (80 m) of the camera with **zero per-frame heap allocations**, uploads them into a small
//! pre-allocated GPU buffer, and merges them into `RtScene`'s read-only `rt_local_lights` buffer
//! ahead of `radiance_cache` / `rt_gi` / `rt_reflect` while deduplicating any overlapping
//! frustum-culled vehicle lamps already pushed by `sky_lights.wgsl`.
//!
//! Strictly off by default unless `--rt-dynamic-lights` is passed or auto-enabled by
//! `--realtime-gi` / (`--radiance-cache` + `--rt-local-lights`) without `--no-rt-dynamic-lights`.

use crate::agents::{FLAG_BRAKING, FLAG_HEADLAMPS, FLAG_PARKED};
use crate::rt_scene::RtAgentInstance;
use crate::sky::{FRAME_LIGHT_CAP, REAR_LIGHT_KIND};
use glam::{Quat, Vec3};
use std::cell::Cell;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU8, Ordering};
use wgpu::util::DeviceExt;

/// CLI switch enabling dynamic moving-vehicle emitters in RTGI / DDGI.
pub const RT_DYNAMIC_LIGHTS_SWITCH: &str = "--rt-dynamic-lights";
/// CLI kill switch disabling dynamic moving-vehicle emitters even under `--realtime-gi` / `--radiance-cache`.
pub const NO_RT_DYNAMIC_LIGHTS_SWITCH: &str = "--no-rt-dynamic-lights";
pub const RT_DYNAMIC_LIGHTS_SWITCHES: [&str; 2] = [RT_DYNAMIC_LIGHTS_SWITCH, NO_RT_DYNAMIC_LIGHTS_SWITCH];

/// Maximum dynamic emitters (headlights + taillights) injected into `rt_local_lights` per frame.
pub const MAX_RT_DYNAMIC_LIGHTS: usize = 32;
/// Maximum nearest active vehicles extracted per frame (each emits 1 nose headlight + 1 rear taillight/brake).
pub const MAX_RT_DYNAMIC_VEHICLES: usize = MAX_RT_DYNAMIC_LIGHTS / 2;
/// Extraction radius around the camera (m).
pub const RT_DYNAMIC_LIGHT_RADIUS_M: f32 = 80.0;

/// Half the distance between the two lamps a combined emitter stands for, head and rear (m, a car
/// 1.8 m wide): a mirror draws them as two (rt_mirror.wgsl `rm_lamps`).
pub const HEAD_HALF_APART_M: f32 = 0.62;
pub const TAIL_HALF_APART_M: f32 = 0.68;
/// Combined pair low-beam headlight factor (two low-beam lamps with partial cross-beam overlap).
pub const HEADLIGHT_PAIR_SCALE: f32 = 1.60;
/// Low-beam headlight reach (m), matching `sky.rs` `lt.scale.w`.
pub const HEADLIGHT_RANGE_M: f32 = 45.0;
/// Low-beam headlight outer half-angle (rad), matching `sky_lights.wgsl` (`0.42 rad`).
pub const HEADLIGHT_OUTER_RAD: f32 = 0.42;
/// Low-beam headlight inner half-angle (rad), matching `sky_lights.wgsl` (`0.42 * 0.45`).
pub const HEADLIGHT_INNER_RAD: f32 = HEADLIGHT_OUTER_RAD * 0.45;
/// Position-deduplication radius (m) when merging against `SkyGpu::frame_lights` vehicle lamps.
pub const DEDUP_RADIUS_M: f32 = 2.5;

/// Headlight light kind in `RtLocalLight` (matches `sky_lights.wgsl` / `rt_scene.wgsl::rt_headlight_shape`).
pub const RT_HEADLIGHT_KIND: u32 = 1;
/// Taillight / brake-light kind in `RtLocalLight` (matches `sky::REAR_LIGHT_KIND`).
pub const RT_TAILLIGHT_KIND: u32 = REAR_LIGHT_KIND;

// 0 = unset (resolve from CLI / auto-enable), 1 = forced off, 2 = forced on.
static RT_DYNAMIC_LIGHTS_EXPLICIT: AtomicU8 = AtomicU8::new(0);
static PROCESS_ARGS: OnceLock<Vec<String>> = OnceLock::new();

thread_local! {
    static RT_DYNAMIC_LIGHTS_SCOPED: Cell<Option<bool>> = const { Cell::new(None) };
}

fn process_args() -> &'static [String] {
    PROCESS_ARGS.get_or_init(|| std::env::args().collect())
}

/// Process-wide override for dynamic vehicle emitters in `RtScene`.
pub fn set_rt_dynamic_lights(on: bool) {
    RT_DYNAMIC_LIGHTS_EXPLICIT.store(if on { 2 } else { 1 }, Ordering::Relaxed);
}

/// Clear any process-wide override (restores CLI / auto-enable resolution).
pub fn clear_rt_dynamic_lights_override() {
    RT_DYNAMIC_LIGHTS_EXPLICIT.store(0, Ordering::Relaxed);
}

/// Thread-local scoped override (for unit tests).
pub fn with_rt_dynamic_lights<R>(on: bool, body: impl FnOnce() -> R) -> R {
    let old = RT_DYNAMIC_LIGHTS_SCOPED.with(|s| s.replace(Some(on)));
    struct Restore(Option<bool>);
    impl Drop for Restore {
        fn drop(&mut self) {
            RT_DYNAMIC_LIGHTS_SCOPED.with(|s| s.set(self.0));
        }
    }
    let _restore = Restore(old);
    body()
}

/// Last-wins parser for `--rt-dynamic-lights` / `--no-rt-dynamic-lights`.
pub fn rt_dynamic_lights_last_given<S: AsRef<str>>(args: &[S]) -> Option<bool> {
    args.iter()
        .rev()
        .map(|a| a.as_ref())
        .find(|a| *a == RT_DYNAMIC_LIGHTS_SWITCH || *a == NO_RT_DYNAMIC_LIGHTS_SWITCH)
        .map(|a| a == RT_DYNAMIC_LIGHTS_SWITCH)
}

fn realtime_gi_last_given<S: AsRef<str>>(args: &[S]) -> Option<bool> {
    args.iter()
        .rev()
        .map(|a| a.as_ref())
        .find(|a| *a == "--realtime-gi" || *a == "--no-realtime-gi")
        .map(|a| a == "--realtime-gi")
}

/// Resolve whether dynamic vehicle emitters should be active for a given argument list and
/// renderer state (`radiance_cache_on`, `rt_local_lights_on`).
///
/// Rules:
/// - Explicit `--rt-dynamic-lights` / `--no-rt-dynamic-lights` (last wins) takes priority
///   (still requires `rt_local_lights_on` so `--no-rt-local-lights` shuts off all RT local lights).
/// - Otherwise auto-enabled when `rt_local_lights_on` AND (`radiance_cache_on` OR `--realtime-gi`).
/// - Strictly `false` by default (baseline without `--radiance-cache` / `--realtime-gi`).
pub fn resolve_rt_dynamic_lights<S: AsRef<str>>(args: &[S], radiance_cache_on: bool, rt_local_lights_on: bool) -> bool {
    if !rt_local_lights_on {
        return false;
    }
    match rt_dynamic_lights_last_given(args) {
        Some(explicit) => explicit,
        None => radiance_cache_on || realtime_gi_last_given(args) == Some(true),
    }
}

/// Whether dynamic vehicle emitters are enabled for this process / thread and renderer state.
pub fn rt_dynamic_lights_enabled(radiance_cache_on: bool, rt_local_lights_on: bool) -> bool {
    if !rt_local_lights_on {
        return false;
    }
    if let Some(scoped) = RT_DYNAMIC_LIGHTS_SCOPED.with(|s| s.get()) {
        return scoped;
    }
    match RT_DYNAMIC_LIGHTS_EXPLICIT.load(Ordering::Relaxed) {
        1 => false,
        2 => true,
        _ => resolve_rt_dynamic_lights(process_args(), radiance_cache_on, rt_local_lights_on),
    }
}

/// ReSTIR always needs the frame light list. Only select the merged list
/// when sync_dynamic_lights_with_ts will actually populate it. With local
/// bounce off, the sky light buffers remain a complete direct-light source.
pub(crate) fn scene_light_inputs(local_bounce: bool, f: crate::look::ShaderFeatures) -> (bool, bool) {
    let direct = f.restir_di || f.pt_restir_di;
    let merge = rt_dynamic_lights_enabled(f.radiance_cache || direct || f.sharc || f.path_trace, local_bounce);
    (local_bounce, merge)
}

/// Mirrors `RtLocalLight` (`rt_scene.wgsl`) and `SkyLight` (`sky_light_core.wgsl`), 64 bytes.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct RtDynamicLight {
    pub pos: [f32; 3],
    pub intensity: f32,
    pub color: [f32; 3],
    pub range: f32,
    pub dir: [f32; 3],
    pub cos_outer: f32,
    pub cos_inner: f32,
    pub kind: u32,
    pub size: f32,
    pub pad: f32,
}
const _: () = assert!(std::mem::size_of::<RtDynamicLight>() == 64);

/// Per-frame photometric context for scaling moving-vehicle headlights and taillights.
#[derive(Clone, Copy, Debug)]
pub struct DynamicLightContext {
    /// Vehicle lamp activity in `[0, 1]` (`SkyTerms::vehicle_lamps`; > 0 at dusk/night/rain).
    pub vehicle_lamps: f32,
    /// Streetlamp dusk/night ramp in `[0, 1]` (`SkyTerms::lamps_on`).
    pub lamps_on: f32,
    /// Rig irradiance units per lux at night (`SkyTerms::lamp_units_per_lux`).
    pub lamp_units_per_lux: f32,
    /// Whether local lights are enabled (`SkyOptions::lights`).
    pub lights_on: bool,
}

impl DynamicLightContext {
    /// Build from `SkyTerms` and `SkyOptions::lights`.
    pub fn from_sky_terms(terms: Option<eo_sky::SkyTerms>, lights_on: bool) -> Self {
        match terms {
            Some(t) => Self {
                vehicle_lamps: t.vehicle_lamps.clamp(0.0, 1.0) as f32,
                lamps_on: t.lamps_on.clamp(0.0, 1.0) as f32,
                lamp_units_per_lux: t.lamp_units_per_lux.max(0.0) as f32,
                lights_on,
            },
            None => Self {
                vehicle_lamps: 0.0,
                lamps_on: 0.0,
                lamp_units_per_lux: eo_sky::night::lamp_units_per_lux() as f32,
                lights_on,
            },
        }
    }

    /// Physical rig irradiance units per candela for outdoor vehicles (matches `sky.rs:3689-3698`).
    pub fn outdoor_units_per_cd(&self) -> f32 {
        let veh_night_k = self.lamp_units_per_lux as f64;
        if veh_night_k <= 0.0 {
            return 0.0;
        }
        let day_k = (1.0 / eo_sky::photometry::lux_per_unit()).min(veh_night_k);
        let night_t = (self.lamps_on as f64).clamp(0.0, 1.0);
        let k = if night_t >= 1.0 {
            veh_night_k
        } else if night_t <= 0.0 {
            day_k
        } else {
            day_k.powf(1.0 - night_t) * veh_night_k.powf(night_t)
        };
        k as f32
    }

    /// Photometric scale for vehicles inside a covered tunnel / underpass bore (`AGENT_IN_BORE`).
    pub fn tunnel_units_per_cd(&self) -> f32 {
        let outdoor = self.outdoor_units_per_cd();
        let bore_floor = self.lamp_units_per_lux * 0.45;
        outdoor.max(bore_floor)
    }
}

/// Deterministic warm halogen vs cool LED headlight colour (linear RGB at unit luminance).
pub fn headlight_color_for(model: u32, color_rgba: u32) -> [f32; 3] {
    // Simple deterministic mix from vehicle model and paint color.
    let h = model.wrapping_mul(0x9e37_79b1) ^ color_rgba.wrapping_mul(0x85eb_ca6b);
    let u = ((h >> 16) & 0xff) as f32 / 255.0;
    // Warm 3600 K halogen -> neutral-cool 5600 K modern LED.
    let warm = [1.08_f32, 0.98, 0.80];
    let cool = [0.95_f32, 0.99, 1.10];
    let raw = [
        warm[0] + (cool[0] - warm[0]) * u,
        warm[1] + (cool[1] - warm[1]) * u,
        warm[2] + (cool[2] - warm[2]) * u,
    ];
    let luma = (0.2126 * raw[0] + 0.7152 * raw[1] + 0.0722 * raw[2]).max(1e-4);
    [raw[0] / luma, raw[1] / luma, raw[2] / luma]
}

/// SAE J578 red taillight / brake-light colour (linear RGB at unit luminance).
pub fn taillight_color() -> [f32; 3] {
    let c = eo_sky::lights::rear_lamp_color();
    [c[0] as f32, c[1] as f32, c[2] as f32]
}

fn safe_quat(q: [f32; 4]) -> Quat {
    let raw = Quat::from_xyzw(q[0], q[1], q[2], q[3]);
    let len2 = raw.length_squared();
    if len2 > 1e-8 && len2.is_finite() {
        raw / len2.sqrt()
    } else {
        Quat::IDENTITY
    }
}

// Bit 0 is left (+X on the body), bit 1 right. A surviving single
// lens must not become a pair again when rm_lamps reads its separation.
#[derive(Clone, Copy, Default)]
struct ActiveLenses {
    head: u32,
    tail: u32,
    high: bool,
}

impl ActiveLenses {
    fn of(v: &RtAgentInstance, controls: bool) -> Self {
        use crate::lamp_beams::{AUTO, BROKEN_SHIFT, DRIVEN, HIGH, LOW, SIDE};
        if !controls { return Self { head: 3, tail: 3, high: false }; }
        let flags = eo_agents::feed::vehicle_lamp_flags(v.flags, v.color);
        let working = !(flags >> BROKEN_SHIFT);
        let dark_front = flags & (DRIVEN | LOW | HIGH | AUTO) == DRIVEN;
        let dark_tail = flags & (DRIVEN | SIDE | AUTO | FLAG_BRAKING) == DRIVEN;
        Self {
            head: if dark_front { 0 } else { working & 3 },
            tail: if dark_tail { 0 } else { (working >> 2) & 3 },
            high: flags & HIGH != 0,
        }
    }

    fn offset(mask: u32, half: f32) -> f32 {
        match mask { 1 => half, 2 => -half, _ => 0. }
    }
}

/// Pre-allocated, zero-heap-allocation per-frame extractor for moving vehicle emitters.
pub struct RtDynamicLightsExtractor {
    ranked: [(f32, RtAgentInstance, ActiveLenses); MAX_RT_DYNAMIC_VEHICLES],
    ranked_len: usize,
    emitters: [RtDynamicLight; MAX_RT_DYNAMIC_LIGHTS],
    emitter_len: usize,
    // merge_dyn preserves this prefix. Never infer a vehicle identity from
    // a slot in the atomically appended remainder of the frame list.
    observed_owners: Option<Box<[Option<u64>; MAX_RT_DYNAMIC_LIGHTS]>>,
}

impl Default for RtDynamicLightsExtractor {
    fn default() -> Self {
        Self::new()
    }
}

impl RtDynamicLightsExtractor {
    pub fn new() -> Self {
        let zero_agent = RtAgentInstance {
            card_actor: None,
            pos: [0.0; 3],
            rot: [0.0, 0.0, 0.0, 1.0],
            scale: 0.0,
            model: 0,
            color: 0,
            flags: 0,
        };
        Self {
            ranked: [(f32::INFINITY, zero_agent, ActiveLenses::default()); MAX_RT_DYNAMIC_VEHICLES],
            ranked_len: 0,
            emitters: [RtDynamicLight::default(); MAX_RT_DYNAMIC_LIGHTS],
            emitter_len: 0,
            observed_owners: crate::rt_scene::lumen_evidence::enabled()
                .then(|| Box::new([None; MAX_RT_DYNAMIC_LIGHTS])),
        }
    }

    /// Extract up to [`MAX_RT_DYNAMIC_LIGHTS`] nearest active moving vehicle headlights and
    /// taillights within [`RT_DYNAMIC_LIGHT_RADIUS_M`] of `eye`. Performs **zero heap allocations**.
    pub fn extract(&mut self, eye: Vec3, vehicles: &[RtAgentInstance], ctx: DynamicLightContext) -> &[RtDynamicLight] {
        self.extract_for(eye, vehicles, ctx, crate::lamp_beams::on())
    }

    fn extract_for(&mut self, eye: Vec3, vehicles: &[RtAgentInstance], ctx: DynamicLightContext, controls: bool) -> &[RtDynamicLight] {
        self.ranked_len = 0;
        self.emitter_len = 0;
        if !ctx.lights_on || vehicles.is_empty() {
            return &[];
        }
        let r2_max = RT_DYNAMIC_LIGHT_RADIUS_M * RT_DYNAMIC_LIGHT_RADIUS_M;
        let outdoor_active = ctx.vehicle_lamps > 0.01;

        for &v in vehicles {
            if v.scale <= 0.0 || (v.flags & FLAG_PARKED) != 0 {
                continue;
            }
            let in_bore = (v.flags & eo_agents::AGENT_IN_BORE) != 0;
            let explicit_head = (v.flags & FLAG_HEADLAMPS) != 0;
            if !outdoor_active && !in_bore && !explicit_head {
                continue;
            }
            let d2 = (Vec3::from(v.pos) - eye).length_squared();
            if !d2.is_finite() || d2 > r2_max {
                continue;
            }
            let lenses = ActiveLenses::of(&v, controls);
            if lenses.head | lenses.tail == 0 {
                continue;
            }
            // In-place bounded top-K insertion (zero allocation).
            if self.ranked_len < MAX_RT_DYNAMIC_VEHICLES {
                self.ranked[self.ranked_len] = (d2, v, lenses);
                self.ranked_len += 1;
            } else {
                // Find the farthest currently kept vehicle and replace it if this one is closer.
                let mut worst_idx = 0;
                let mut worst_d2 = self.ranked[0].0;
                for i in 1..MAX_RT_DYNAMIC_VEHICLES {
                    if self.ranked[i].0 > worst_d2 {
                        worst_d2 = self.ranked[i].0;
                        worst_idx = i;
                    }
                }
                if d2 < worst_d2 {
                    self.ranked[worst_idx] = (d2, v, lenses);
                }
            }
        }

        if self.ranked_len == 0 {
            return &[];
        }
        self.ranked[..self.ranked_len].sort_by(|a, b| a.0.total_cmp(&b.0));

        let head_cos_outer = HEADLIGHT_OUTER_RAD.cos();
        let head_cos_inner = HEADLIGHT_INNER_RAD.cos();
        let (tail_inner, tail_outer) = crate::car_lamp_master::rear_cone_deg();
        let tail_cos_outer = (tail_outer as f32).to_radians().cos();
        let tail_cos_inner = (tail_inner as f32).to_radians().cos();
        // (`--car-lamp-master`) the records' rear set in eo-sky's place (car_lamp_master.rs, item 2)
        let rear = crate::car_lamp_master::rear(crate::car_lamp_master::Rear {
            tail_cd: eo_sky::lights::REAR_TAIL_CD,
            stop_cd: eo_sky::lights::REAR_STOP_CD,
            lens_m2: eo_sky::lights::REAR_LENS_AREA_M2,
            red: eo_sky::lights::rear_lamp_color(),
        });
        let tail_col = [rear.red[0] as f32, rear.red[1] as f32, rear.red[2] as f32];
        let tail_lens = rear.lens_m2 as f32;
        // the drawn headlamps' own peak (`--real-low-beam`)
        let low_beam_cd = crate::natural_sky::low_beam_cd(eo_sky::photometry::LOW_BEAM_PEAK_CD) as f32;

        for idx in 0..self.ranked_len {
            let (_, v, lenses) = self.ranked[idx];
            let in_bore = (v.flags & eo_agents::AGENT_IN_BORE) != 0;
            let braking = (v.flags & FLAG_BRAKING) != 0;
            let weight = if in_bore || (v.flags & FLAG_HEADLAMPS) != 0 {
                1.0
            } else {
                ctx.vehicle_lamps.clamp(0.0, 1.0)
            };
            let units_per_cd = if in_bore {
                ctx.tunnel_units_per_cd()
            } else {
                ctx.outdoor_units_per_cd()
            };
            if units_per_cd <= 0.0 || weight <= 0.0 {
                continue;
            }

            let q = safe_quat(v.rot);
            let pos = Vec3::from(v.pos);
            let sc = v.scale.clamp(0.5, 2.5);

            // 1. Combined forward low-beam headlight emitter at vehicle nose.
            if lenses.head != 0 && self.emitter_len < MAX_RT_DYNAMIC_LIGHTS {
                let offset = ActiveLenses::offset(lenses.head, HEAD_HALF_APART_M);
                let nose_pos = pos + q * (Vec3::new(offset, 0.72, 2.05) * sc);
                let head_dir = (q * Vec3::new(0.0, -0.0819, 1.0)).normalize_or_zero();
                let scale = if lenses.head == 3 { HEADLIGHT_PAIR_SCALE } else { 1. };
                let head_intensity = units_per_cd * low_beam_cd * scale * weight;
                if head_dir.length_squared() > 0.5 && head_intensity > 0.0 {
                    self.emitters[self.emitter_len] = RtDynamicLight {
                        pos: nose_pos.to_array(),
                        intensity: head_intensity,
                        color: headlight_color_for(v.model, v.color),
                        range: HEADLIGHT_RANGE_M,
                        dir: head_dir.to_array(),
                        cos_outer: head_cos_outer,
                        cos_inner: head_cos_inner,
                        kind: RT_HEADLIGHT_KIND,
                        size: if lenses.high { 1. } else { 0. },
                        pad: if lenses.head == 3 { HEAD_HALF_APART_M * sc } else { 0. },
                    };
                    self.finish_emitter(v.card_actor);
                }
            }

            // 2. Combined rear taillight / brake-light emitter behind rear bumper.
            if lenses.tail != 0 && self.emitter_len < MAX_RT_DYNAMIC_LIGHTS {
                let offset = ActiveLenses::offset(lenses.tail, TAIL_HALF_APART_M);
                let rear_pos = pos + q * (Vec3::new(offset, 0.82, -2.10) * sc);
                let rear_dir = (q * Vec3::new(0.0, -0.05, -1.0)).normalize_or_zero();
                let cd = if braking { rear.stop_cd } else { rear.tail_cd };
                let tail_cd = (cd * f64::from(lenses.tail.count_ones())) as f32;
                let tail_intensity = units_per_cd * tail_cd * weight;
                let tail_range = (eo_sky::lights::rear_lamp_reach_m(tail_cd as f64) as f32).clamp(10.0, 28.0);
                if rear_dir.length_squared() > 0.5 && tail_intensity > 0.0 {
                    self.emitters[self.emitter_len] = RtDynamicLight {
                        pos: rear_pos.to_array(),
                        intensity: tail_intensity,
                        color: tail_col,
                        range: tail_range,
                        dir: rear_dir.to_array(),
                        cos_outer: tail_cos_outer,
                        cos_inner: tail_cos_inner,
                        kind: RT_TAILLIGHT_KIND,
                        size: tail_lens,
                        pad: if lenses.tail == 3 { TAIL_HALF_APART_M * sc } else { 0. },
                    };
                    self.finish_emitter(v.card_actor);
                }
            }
        }

        &self.emitters[..self.emitter_len]
    }

    fn finish_emitter(&mut self, actor: Option<crate::agents::CardActor>) {
        if let Some(owners) = &mut self.observed_owners {
            owners[self.emitter_len] = match actor {
                Some(crate::agents::CardActor::Vehicle(id)) => Some(id),
                _ => None,
            };
        }
        self.emitter_len += 1;
    }

    pub(crate) fn observed_vehicle(&self, slot: usize, kind: u32, lens: [f32; 3]) -> Option<u64> {
        let light = self.emitters().get(slot)?;
        if light.kind != kind || light.pos != lens {
            return None;
        }
        self.observed_owners.as_ref()?[slot]
    }

    pub fn emitters(&self) -> &[RtDynamicLight] {
        &self.emitters[..self.emitter_len]
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, bytemuck::Pod, bytemuck::Zeroable)]
struct MergeParams {
    dyn_count: u32,
    cap: u32,
    dedup_r2: f32,
    pad: u32,
}

// Four counter words, then one 32-bit occupancy summary and 1024
// candidate bits for each periodic X and Z bin. See rt_candidates.
const MERGED_COUNT_WORDS: u64 = 4 + 2 * 128 * (1 + FRAME_LIGHT_CAP as u64 / 32);

const MERGE_WGSL: &str = r#"
struct RtDynLight {
    pos: vec3<f32>,
    intensity: f32,
    color: vec3<f32>,
    range: f32,
    dir: vec3<f32>,
    cos_outer: f32,
    cos_inner: f32,
    kind: u32,
    size: f32,
    pad: f32,
};

struct MergeParams {
    dyn_count: u32,
    cap: u32,
    dedup_r2: f32,
    pad: u32,
};

@group(0) @binding(0) var<storage, read> src_lights: array<RtDynLight>;
@group(0) @binding(1) var<storage, read> src_count: array<u32>;
@group(0) @binding(2) var<storage, read> dyn_lights: array<RtDynLight>;
@group(0) @binding(3) var<uniform> params: MergeParams;
@group(0) @binding(4) var<storage, read_write> dst_lights: array<RtDynLight>;
@group(0) @binding(5) var<storage, read_write> dst_count: array<atomic<u32>>;

// Each axis has 128 periodic 16 m bins. A bin holds a mask of nonempty
// words followed by one bit per slot of the merged list in its original
// order. A wrap can only admit more candidates. No frame-to-frame state.
fn bin_light(index: u32, l: RtDynLight) {
    // Includes the night-time 1.42x range extension and FP roundoff.
    let reach = abs(l.range) * 1.5 + 0.125;
    let word = index >> 5u;
    for (var axis = 0u; axis < 2u; axis++) {
        let p = l.pos[axis * 2u];
        var lo = 0;
        var count = 128;
        if (reach < 1024. && abs(p) < 1048576.) {
            lo = i32(floor((p - reach) / 16.));
            count = min(128, i32(floor((p + reach) / 16.)) - lo + 1);
        }
        for (var j = 0; j < count; j++) {
            let bin = axis * 128u + (u32(lo + j) & 127u);
            let base = 4u + bin * 33u;
            atomicOr(&dst_count[base], 1u << word);
            atomicOr(&dst_count[base + 1u + word], 1u << (index & 31u));
        }
    }
}

@compute @workgroup_size(64)
fn merge_dyn(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    let n = min(params.dyn_count, params.cap);
    if (i == 0u) {
        atomicStore(&dst_count[0], n);
        atomicStore(&dst_count[1], 0x524c4731u);
    }
    if (i < n) {
        dst_lights[i] = dyn_lights[i];
        bin_light(i, dyn_lights[i]);
    }
}

fn is_rear_kind(k: u32) -> bool {
    return k == 7u || k == 8u;
}

@compute @workgroup_size(64)
fn merge_src(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    let n = min(src_count[0], params.cap);
    if (i >= n) {
        return;
    }
    let l = src_lights[i];
    let dn = min(params.dyn_count, params.cap);
    if (dn > 0u && (l.kind == 1u || is_rear_kind(l.kind))) {
        let l_rear = is_rear_kind(l.kind);
        for (var j = 0u; j < dn; j = j + 1u) {
            let d = dyn_lights[j];
            let same_class = (l.kind == 1u && d.kind == 1u) || (l_rear && is_rear_kind(d.kind));
            if (same_class) {
                let diff = l.pos - d.pos;
                if (dot(diff, diff) <= params.dedup_r2) {
                    return;
                }
            }
        }
    }
    let out_i = atomicAdd(&dst_count[0], 1u);
    if (out_i < params.cap) {
        dst_lights[out_i] = l;
        bin_light(out_i, l);
    }
}
"#;

/// GPU resources for merging `SkyGpu::frame_lights` with per-frame dynamic vehicle emitters into
/// an RT-owned `rt_local_lights` buffer (allocated only when `--rt-dynamic-lights` is active).
pub(crate) struct RtDynamicLightsGpu {
    pub(crate) merged_lights: wgpu::Buffer,
    pub(crate) merged_count: wgpu::Buffer,
    dyn_lights: wgpu::Buffer,
    params: wgpu::Buffer,
    merge_dyn_pipe: wgpu::ComputePipeline,
    merge_src_pipe: wgpu::ComputePipeline,
    merge_bg: wgpu::BindGroup,
}

impl RtDynamicLightsGpu {
    pub(crate) fn new(device: &wgpu::Device, src_lights: &wgpu::Buffer, src_count: &wgpu::Buffer) -> Self {
        let merged_lights = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("rt-merged-local-lights"),
            size: FRAME_LIGHT_CAP as u64 * 64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let merged_count = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("rt-merged-local-count"),
            size: MERGED_COUNT_WORDS * 4,
            mapped_at_creation: false,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
        });
        let dyn_lights = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("rt-dynamic-vehicle-lights"),
            size: MAX_RT_DYNAMIC_LIGHTS as u64 * 64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let init_params = MergeParams {
            dyn_count: 0,
            cap: FRAME_LIGHT_CAP,
            dedup_r2: DEDUP_RADIUS_M * DEDUP_RADIUS_M,
            pad: 0,
        };
        let params = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("rt-dynamic-lights-params"),
            contents: bytemuck::bytes_of(&init_params),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("rt-dynamic-lights-merge"),
            source: wgpu::ShaderSource::Wgsl(MERGE_WGSL.into()),
        });
        let sbuf_ro = wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only: true },
            has_dynamic_offset: false,
            min_binding_size: None,
        };
        let sbuf_rw = wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only: false },
            has_dynamic_offset: false,
            min_binding_size: None,
        };
        let ubuf = wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: None,
        };
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("rt-dynamic-lights-merge-bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry { binding: 0, visibility: wgpu::ShaderStages::COMPUTE, ty: sbuf_ro, count: None },
                wgpu::BindGroupLayoutEntry { binding: 1, visibility: wgpu::ShaderStages::COMPUTE, ty: sbuf_ro, count: None },
                wgpu::BindGroupLayoutEntry { binding: 2, visibility: wgpu::ShaderStages::COMPUTE, ty: sbuf_ro, count: None },
                wgpu::BindGroupLayoutEntry { binding: 3, visibility: wgpu::ShaderStages::COMPUTE, ty: ubuf, count: None },
                wgpu::BindGroupLayoutEntry { binding: 4, visibility: wgpu::ShaderStages::COMPUTE, ty: sbuf_rw, count: None },
                wgpu::BindGroupLayoutEntry { binding: 5, visibility: wgpu::ShaderStages::COMPUTE, ty: sbuf_rw, count: None },
            ],
        });
        let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("rt-dynamic-lights-merge-pl"),
            bind_group_layouts: &[Some(&bgl)],
            immediate_size: 0,
        });
        let merge_dyn_pipe = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("rt-dynamic-lights-merge-dyn"),
            layout: Some(&pl),
            module: &shader,
            entry_point: Some("merge_dyn"),
            compilation_options: Default::default(),
            cache: None,
        });
        let merge_src_pipe = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("rt-dynamic-lights-merge-src"),
            layout: Some(&pl),
            module: &shader,
            entry_point: Some("merge_src"),
            compilation_options: Default::default(),
            cache: None,
        });
        let merge_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("rt-dynamic-lights-merge-bg"),
            layout: &bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: src_lights.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: src_count.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: dyn_lights.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: params.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: merged_lights.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 5, resource: merged_count.as_entire_binding() },
            ],
        });

        Self {
            merged_lights,
            merged_count,
            dyn_lights,
            params,
            merge_dyn_pipe,
            merge_src_pipe,
            merge_bg,
        }
    }

    /// Upload the extracted dynamic emitters and encode the GPU merge pass into `merged_lights`.
    pub(crate) fn encode(
        &self,
        queue: &wgpu::Queue,
        enc: &mut wgpu::CommandEncoder,
        emitters: &[RtDynamicLight],
        ts: Option<(&wgpu::QuerySet, u32)>,
    ) {
        let count = emitters.len().min(MAX_RT_DYNAMIC_LIGHTS);
        if count > 0 {
            queue.write_buffer(&self.dyn_lights, 0, bytemuck::cast_slice(&emitters[..count]));
        }
        let p = MergeParams {
            dyn_count: count as u32,
            cap: FRAME_LIGHT_CAP,
            dedup_r2: DEDUP_RADIUS_M * DEDUP_RADIUS_M,
            pad: 0,
        };
        queue.write_buffer(&self.params, 0, bytemuck::bytes_of(&p));

        enc.clear_buffer(&self.merged_count, 0, None);
        let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("rt-dynamic-lights-merge"),
            timestamp_writes: ts.map(|(q, slot)| wgpu::ComputePassTimestampWrites {
                query_set: q,
                beginning_of_pass_write_index: Some(slot),
                end_of_pass_write_index: Some(slot + 1),
            }),
        });
        pass.set_bind_group(0, &self.merge_bg, &[]);
        pass.set_pipeline(&self.merge_dyn_pipe);
        pass.dispatch_workgroups(1, 1, 1);
        pass.set_pipeline(&self.merge_src_pipe);
        pass.dispatch_workgroups(FRAME_LIGHT_CAP.div_ceil(64), 1, 1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn vehicle(x: f32, z: f32, flags: u32, model: u32, color: u32) -> RtAgentInstance {
        RtAgentInstance {
            card_actor: None,
            pos: [x, 0.0, z],
            rot: [0.0, 0.0, 0.0, 1.0],
            scale: 1.0,
            model,
            color,
            flags,
        }
    }

    fn night_ctx() -> DynamicLightContext {
        DynamicLightContext {
            vehicle_lamps: 1.0,
            lamps_on: 1.0,
            lamp_units_per_lux: eo_sky::night::lamp_units_per_lux() as f32,
            lights_on: true,
        }
    }

    fn day_ctx() -> DynamicLightContext {
        DynamicLightContext {
            vehicle_lamps: 0.0,
            lamps_on: 0.0,
            lamp_units_per_lux: eo_sky::night::lamp_units_per_lux() as f32,
            lights_on: true,
        }
    }

    #[test]
    fn lumen_card_lamp_identity_tracks_the_current_emitted_prefix() {
        use crate::agents::CardActor;
        let mut ext = crate::rt_scene::lumen_evidence::with_test_observer(RtDynamicLightsExtractor::new);
        let mut car = vehicle(0., 3., 0, 1, 42);
        car.card_actor = Some(CardActor::Vehicle(345));
        let head = ext.extract_for(Vec3::ZERO, &[car], night_ctx(), false)[0];
        assert_eq!(ext.observed_vehicle(0, head.kind, head.pos), Some(345));
        assert_eq!(ext.observed_vehicle(0, RT_TAILLIGHT_KIND, head.pos), None);
        assert_eq!(ext.observed_vehicle(0, head.kind, car.pos), None);
        car.card_actor = Some(CardActor::Vehicle(15));
        let moved = ext.extract_for(Vec3::ZERO, &[car], night_ctx(), false)[0];
        assert_eq!(ext.observed_vehicle(0, moved.kind, moved.pos), Some(15));
        car.card_actor = None;
        ext.extract_for(Vec3::ZERO, &[car], night_ctx(), false);
        assert_eq!(ext.observed_vehicle(0, moved.kind, moved.pos), None);
        ext.extract_for(Vec3::ZERO, &[], night_ctx(), false);
        assert_eq!(ext.observed_vehicle(0, moved.kind, moved.pos), None);
    }

    #[test]
    fn direct_lamps_do_not_force_local_bounce_or_an_empty_merge() {
        use crate::look::ShaderFeatures;
        for (restir_di, pt_restir_di) in [(true, false), (false, true), (false, false)] {
            let f = ShaderFeatures { restir_di, pt_restir_di, radiance_cache: true, ..ShaderFeatures::NONE };
            for dynamic in [false, true] {
                with_rt_dynamic_lights(dynamic, || {
                    assert_eq!(scene_light_inputs(false, f), (false, false));
                    assert_eq!(scene_light_inputs(true, f), (true, dynamic));
                });
            }
        }
    }

    #[test]
    fn switch_resolution_defaults_off_and_honors_auto_and_kill_switches() {
        // Strictly off by default (baseline / medium / play-look).
        assert!(!resolve_rt_dynamic_lights(&["--play-look"], false, true));
        assert!(!resolve_rt_dynamic_lights::<&str>(&[], false, true));

        // Auto-enabled with --radiance-cache + rt_local_lights or --realtime-gi + rt_local_lights.
        assert!(resolve_rt_dynamic_lights(&["--play-look", "--radiance-cache"], true, true));
        assert!(resolve_rt_dynamic_lights(&["--play-look", "--realtime-gi"], false, true));
        assert!(resolve_rt_dynamic_lights(&["--play-look", "--realtime-gi"], true, true));

        // Kill switches always win.
        assert!(!resolve_rt_dynamic_lights(&["--realtime-gi", "--no-rt-dynamic-lights"], true, true));
        assert!(!resolve_rt_dynamic_lights(&["--radiance-cache", "--no-rt-dynamic-lights"], true, true));
        assert!(!resolve_rt_dynamic_lights(&["--rt-dynamic-lights", "--no-rt-dynamic-lights"], true, true));
        assert!(resolve_rt_dynamic_lights(&["--no-rt-dynamic-lights", "--rt-dynamic-lights"], false, true));

        // Disabled when rt_local_lights itself is off.
        assert!(!resolve_rt_dynamic_lights(&["--realtime-gi", "--rt-dynamic-lights"], true, false));

        // Scoped thread-local override isolates per thread.
        with_rt_dynamic_lights(true, || {
            assert!(rt_dynamic_lights_enabled(false, true));
            assert!(!rt_dynamic_lights_enabled(false, false));
            with_rt_dynamic_lights(false, || {
                assert!(!rt_dynamic_lights_enabled(true, true));
            });
            assert!(rt_dynamic_lights_enabled(false, true));
        });
    }

    #[test]
    fn nearest_vehicle_extraction_respects_radius_cap_and_parked_exclusion() {
        let mut ext = RtDynamicLightsExtractor::new();
        let eye = Vec3::ZERO;
        let mut fleet = Vec::new();
        // 1 parked vehicle very close (must be skipped).
        fleet.push(vehicle(0.0, 2.0, FLAG_PARKED, 1, 0xff808080));
        // 1 vehicle beyond 80 m radius (must be skipped).
        fleet.push(vehicle(0.0, 95.0, 0, 2, 0xff808080));
        // 24 active moving vehicles at distances 5 m .. 74 m (including behind the camera, negative z!).
        for i in 0..24 {
            let z = if i % 2 == 0 { 5.0 + i as f32 * 3.0 } else { -(5.0 + i as f32 * 3.0) };
            fleet.push(vehicle(0.0, z, if i % 3 == 0 { FLAG_BRAKING } else { 0 }, i as u32, 0xff224466 + i as u32));
        }

        let out = ext.extract(eye, &fleet, night_ctx());
        assert_eq!(out.len(), MAX_RT_DYNAMIC_LIGHTS, "must cap at MAX_RT_DYNAMIC_LIGHTS (16 vehicles x 2)");

        // Verify nearest-first ordering (pairs of headlight + taillight per vehicle) and no parked/out-of-range car.
        let mut prev_d = 0.0_f32;
        for pair in out.chunks_exact(2) {
            let head = &pair[0];
            let tail = &pair[1];
            assert_eq!(head.kind, RT_HEADLIGHT_KIND);
            assert_eq!(tail.kind, RT_TAILLIGHT_KIND);
            let mid = (Vec3::from(head.pos) + Vec3::from(tail.pos)) * 0.5;
            let d = mid.distance(eye);
            assert!(d >= 4.5 && d <= RT_DYNAMIC_LIGHT_RADIUS_M, "extracted vehicle distance {d} out of expected active band");
            assert!(d + 0.25 >= prev_d, "vehicles must be sorted nearest-first: {d} < {prev_d}");
            prev_d = d;
        }
    }

    #[test]
    fn headlight_and_taillight_cones_colors_and_candela_are_physically_bounded() {
        let mut ext = RtDynamicLightsExtractor::new();
        let eye = Vec3::ZERO;
        let cars = [
            vehicle(0.0, 12.0, 0, 0, 0xff102030),             // cruising
            vehicle(3.0, 16.0, FLAG_BRAKING, 5, 0xffaabbcc),  // braking
        ];
        let out = ext.extract(eye, &cars, night_ctx());
        assert_eq!(out.len(), 4);

        let h0 = &out[0];
        let t0 = &out[1];
        let t1 = &out[3];

        // Forward headlight direction points along +Z with slight downward aim.
        assert!(h0.dir[2] > 0.99 && h0.dir[1] < -0.05, "headlight dir: {:?}", h0.dir);
        assert!(h0.cos_inner > h0.cos_outer && h0.cos_outer > 0.85, "headlight cone bounds");
        assert_eq!(h0.range, HEADLIGHT_RANGE_M);

        // Rear taillight direction points along -Z.
        assert!(t0.dir[2] < -0.99, "taillight dir: {:?}", t0.dir);
        assert!(t0.cos_inner > t0.cos_outer && t0.cos_outer > 0.2, "taillight cone bounds");
        assert!(t0.color[0] > t0.color[1] * 4.0 && t0.color[0] > t0.color[2] * 4.0, "taillight must be SAE red: {:?}", t0.color);

        // Unit-luminance normalized colors.
        let h_luma = 0.2126 * h0.color[0] + 0.7152 * h0.color[1] + 0.0722 * h0.color[2];
        assert!((h_luma - 1.0).abs() < 1e-3, "headlight color must have unit luminance, got {h_luma}");

        // Braking taillight must be 12x brighter than running taillight (120 cd vs 10 cd) and reach farther.
        let ratio = t1.intensity / t0.intensity;
        assert!((ratio - 12.0).abs() < 1e-3, "brake/tail candela ratio must be 12.0, got {ratio}");
        assert!(t1.range > t0.range, "brake light reach must exceed running tail reach");

        // Headlight intensity must exceed brake light intensity (low beam 20000 cd vs stop 120 cd).
        assert!(h0.intensity > t1.intensity * 100.0);
    }

    #[test]
    fn daytime_outdoor_emits_zero_while_daytime_tunnel_emits_active_vehicle_lights() {
        let mut ext = RtDynamicLightsExtractor::new();
        let eye = Vec3::ZERO;
        let outdoor_car = [vehicle(0.0, 10.0, 0, 1, 0xffffffff)];
        assert!(ext.extract(eye, &outdoor_car, day_ctx()).is_empty(), "clear daytime outdoor car emits 0 dynamic lights");

        let tunnel_car = [vehicle(0.0, 10.0, eo_agents::AGENT_IN_BORE, 1, 0xffffffff)];
        let out = ext.extract(eye, &tunnel_car, day_ctx());
        assert_eq!(out.len(), 2, "vehicle inside daytime tunnel bore must emit headlight + taillight");
        assert!(out[0].intensity > 0.0 && out[1].intensity > 0.0);

        // Lights globally off -> 0 emitters even at night.
        let mut off_ctx = night_ctx();
        off_ctx.lights_on = false;
        assert!(ext.extract(eye, &tunnel_car, off_ctx).is_empty());
    }

    #[test]
    fn moving_emitters_match_the_driver_switch_each_lens_and_bore() {
        use crate::lamp_beams::{AUTO, BROKEN_SHIFT, DRIVEN, HIGH, LOW, SIDE};
        let mut ext = RtDynamicLightsExtractor::new();
        let eye = Vec3::ZERO;
        for mode in [0, SIDE, SIDE | LOW, SIDE | HIGH, AUTO] {
            for damage in 0..16u32 {
                for braking in [false, true] {
                    let flags = eo_agents::AGENT_PLAYER | DRIVEN | mode | (damage << BROKEN_SHIFT)
                        | if braking { FLAG_BRAKING } else { 0 };
                    for (depth, ctx) in [(None, night_ctx()), (Some(12.0), day_ctx()), (Some(f64::INFINITY), night_ctx())] {
                        let mut a = eo_agents::GpuAgent { flags, color: 0xff112233, ..Default::default() };
                        eo_agents::feed::vehicle_bore(&mut a, depth);
                        let car = vehicle(0., 8., a.flags, 2, a.color);
                        let units = if depth.is_some() { ctx.tunnel_units_per_cd() } else { ctx.outdoor_units_per_cd() };
                        let out = ext.extract_for(eye, &[car], ctx, true);
                        let front_on = mode != 0 && mode != SIDE;
                        let rear_on = mode != 0 || braking;
                        let mut i = 0;
                        for (on, shift, kind, half) in [
                            (front_on, 0, RT_HEADLIGHT_KIND, HEAD_HALF_APART_M),
                            (rear_on, 2, RT_TAILLIGHT_KIND, TAIL_HALF_APART_M),
                        ] {
                            let left = on && damage & (1 << shift) == 0;
                            let right = on && damage & (2 << shift) == 0;
                            if !(left || right) { continue; }
                            let l = &out[i];
                            i += 1;
                            assert_eq!(l.kind, kind);
                            assert_eq!(l.pos[0], if left && right { 0. } else if left { half } else { -half });
                            assert_eq!(l.pad, if left && right { half } else { 0. });
                            assert!(l.intensity > 0.);
                            if kind == RT_HEADLIGHT_KIND {
                                let cd = crate::natural_sky::low_beam_cd(eo_sky::photometry::LOW_BEAM_PEAK_CD) as f32;
                                let factor = if left && right { HEADLIGHT_PAIR_SCALE } else { 1. };
                                assert_eq!(l.intensity, units * cd * factor);
                                assert_eq!(l.size, f32::from(u8::from(mode & HIGH != 0)));
                            }
                        }
                        assert_eq!(out.len(), i);
                        assert_eq!(ext.extract_for(eye, &[car], ctx, false).len(), 2);
                    }
                }
            }
        }
        // Fully dark cars must not spend the nearest-vehicle budget.
        let mut fleet = [vehicle(0., 1., DRIVEN, 2, 0xffffffff); MAX_RT_DYNAMIC_VEHICLES + 1];
        fleet[MAX_RT_DYNAMIC_VEHICLES] = vehicle(0., 8., eo_agents::bore_flags(f64::INFINITY), 2, 0xffffffff);
        let light = ext.extract_for(eye, &fleet, night_ctx(), true);
        assert_eq!(light.len(), 2);
        assert_eq!(light[0].pad, HEAD_HALF_APART_M);
        assert_eq!(light[1].pad, TAIL_HALF_APART_M);
    }

    #[test]
    fn repeated_extraction_is_zero_allocation_and_stable() {
        let mut ext = RtDynamicLightsExtractor::new();
        let fleet: Vec<RtAgentInstance> = (0..64)
            .map(|i| vehicle((i % 8) as f32 * 4.0, (i / 8) as f32 * 8.0, 0, i, 0xff445566))
            .collect();
        let ctx = night_ctx();
        let base_ptr = ext.emitters.as_ptr();
        let first_len = ext.extract(Vec3::ZERO, &fleet, ctx).len();
        assert_eq!(first_len, MAX_RT_DYNAMIC_LIGHTS);
        let first_copy = ext.emitters;
        for _ in 0..16 {
            let out = ext.extract(Vec3::ZERO, &fleet, ctx);
            assert_eq!(out.len(), first_len);
            assert_eq!(out.as_ptr(), base_ptr, "emitter storage must remain fixed-address in-place");
            assert_eq!(out, &first_copy[..first_len]);
        }
    }

    #[test]
    fn merge_wgsl_parses_and_validates_with_naga() {
        use wgpu::naga;
        let module = naga::front::wgsl::parse_str(MERGE_WGSL)
            .unwrap_or_else(|e| panic!("rt_dynamic_lights MERGE_WGSL parse failed: {}", e.emit_to_string(MERGE_WGSL)));
        naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
            .validate(&module)
            .unwrap_or_else(|e| panic!("rt_dynamic_lights MERGE_WGSL validation failed: {e:?}"));
    }
}
