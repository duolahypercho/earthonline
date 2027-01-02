//! the static street props (signals, signs, trees, tactile pads, and
//! (props2) the street-furniture kinds, the ez-tree trees and the street
//! overhead) as an INSTANCED class of the GPU-driven path.
//!
//! The library (`props_lib.rs`, `props_lib2.rs`: meshes with up to three
//! levels each, their materials and texture arrays) is written once.
//! Instances (48 bytes: position, yaw, scale, model, variant, lamp channel,
//! slope) live in one arena; the app streams them per 128 m street tile
//! (planned on worker threads by eo-props, written through the budgeted
//! upload queue, `upload::Target::PropInstances`). Nothing is done per
//! instance on the CPU.
//!
//! Per frame (`props_cull.wgsl`):
//! 1. before the city pass, after the look's and the agents' casters: one
//!    compute pass classifies every slot for the sun cascades the look
//!    refreshed (and for the camera when occlusion is off), with the model's
//!    distance level and caster cascades; prefix sums give one compacted
//!    command list per (view, part) with its count; each refreshed cascade
//!    draws its casters with two count-driven multi-draws (opaque,
//!    alpha-tested);
//! 2. inside the occlusion pass, after the city's pyramid: the camera view,
//!    each instance's box tested with the city's own `hzb_occluded`, and
//!    (props2) the wire segments;
//! 3. in the late city pass (the single pass with occlusion off), before the
//!    the camera lists (opaque, alpha-tested) and (props2) the
//!    cross-fade pair (views 4 and 5, dithered), lit by `look_light` with the
//!    cascaded sun shadow; the AO pass reads their depth like any other;
//! 4. (props2) after the late city pass, a pass of its own (so it can be
//!    timed): the wires, one indirect draw, alpha-blended, depth-tested.
//! Signal and pedestrian lamps read a small per-frame lamp-channel array
//! (`write_lamps`) the app fills from the simulation's signal controllers.
//!
//! props2 lamp lights: the district street lights' luminaires
//! (`eo_props::furniture::LampLight`) of the resident tiles are kept in a
//! storage buffer here (`lights_buffer`, `GpuLampLight`, 64 bytes each, the
//! count in `light_count_buffer`), written per tile through the upload queue
//! (`Target::PropLights`). Nothing reads them yet: they are for the night lighting.

use crate::camera::{Camera, frustum_planes};
use crate::look::LookGpu;
use crate::props_lib::PropLibrary;

mod loose_pages;
use crate::rigid_vegetation::grove;
use crate::{DEPTH_FORMAT, DRAW_ARGS_BYTES, GpuContext, IDS_FORMAT};
use anyhow::{Result, anyhow};
use bytemuck::{Pod, Zeroable};
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use wgpu::util::DeviceExt;

/// Instance slots in the arena (sized once at start; props2 measured at most
/// ~40 k resident on the bench paths, see the README).
pub const INSTANCE_CAPACITY: u32 = 131_072;
/// Lamp channels (signal and pedestrian heads resident at once).
pub const LAMP_CAPACITY: u32 = 16_384;
/// 0 camera, 1..3 cascades, 4..5 the camera's cross-fade pair.
pub const VIEWS: u64 = 6;
/// Timestamps this module writes per frame (props2): cascade cull begin/end,
/// casters begin/end, wires begin/end.
pub const QUERIES_PER_FRAME: u32 = 6;
/// wire segment slots.
pub const WIRE_CAPACITY: u32 = 196_608;
/// lamp light slots.
pub const LIGHT_CAPACITY: u32 = 16_384;
/// (`--look cinematic`, stage L2; with `--no-signal-light` only: the lenses as lights
/// are their own luminance, props_draw.wgsl `pr_sl_vertex`) A lit signal lens at full night over its
/// tone-solved radiance (the default's ~0.6 of the display's white, under the
/// look's bloom threshold): 3.5 x puts the lens's core over the threshold
/// (eo-look `CINE_BLOOM_THRESHOLD_X` 0.9), so a signal bleeds into the bloom
/// as the reference's red and green heads do (sheet 7.1, 7.2); the hue-keeping
/// shoulder holds its colour. Ramped in with the lamps (`night::lamps_on`).
pub const CINE_SIGNAL_LENS_GAIN: f32 = 3.5;
/// props2 feature bits (PrParams.mode.z).
pub const F_FADE: u32 = 1;
pub const F_WIND: u32 = 2;
pub const F_LEAF: u32 = 4;
pub const F_DOMES: u32 = 8;
pub const F_SIGNS: u32 = 16;
pub const F_WEATHER_WIND: u32 = 32;
/// Moored boats ride the harbour's chop (props_types.wgsl `pr_afloat`; eo-app `--no-boat-motion`).
pub const F_AFLOAT: u32 = 64;
/// (eo-app `--no-retro-viewer` clears it) An arm Street Name sign's sheeting returns light only
/// to a lamp at the viewer (retroreflection), and the pedestrian and free cameras carry none:
/// its face takes no glow of its own at night, only the street's lights.
pub const F_RETRO_VIEWER: u32 = 128;
/// (eo-app `--no-sign-back-aged` clears it) An arm Street Name sign's back is weathered mill
/// aluminium: dull and rough, not the bright metal it was.
pub const F_SIGN_BACK_AGED: u32 = 256;
/// (G2; cleared by eo-app `--no-plant-cast-rule`, eo-landmarks `PlantDetail::plant_cast_rule`) One
/// shadow rule for plants: a plant whose own table casts into no cascade casts into the near one
/// once its drawn height reaches `props_lib2::plant_cast_h0` (props_cull.wgsl `pr_plant_casts`,
/// the height in `PrParams.mode.w`).
pub const F_PLANT_CAST: u32 = 512;
/// Priority 7 (`--screen-cull`): reject camera-view props projecting below ~1.5 px.
pub const F_SCREEN_CULL: u32 = 1024;
/// (`--tree-shadow-detail`) a street tree casts into the two nearer cascades from its middle level.
pub const F_TREE_SHADOW: u32 = 2048;

static TREE_SHADOW: AtomicBool = AtomicBool::new(false);

/// The one model whose blades hold bud words (props_instance.wgsl `PR_BOX_MODEL`):
/// the surveyed Brisbane box with botanical leaves; `u32::MAX` without it.
pub(crate) fn box_model() -> u32 {
    if !eo_props::survey_models::botanical_box() {
        return u32::MAX;
    }
    eo_props::survey_models::brisbane_box_row().ok()
        .and_then(eo_props::survey_models::index)
        .map_or(u32::MAX, |s| crate::props_lib2::SURVEY_BASE + s as u32)
}

/// (`--tree-shadow-detail`, off by default, with `--tree-impostors`) Past 10 m every sun caster is
/// its model's coarsest level: for a street tree a dozen cards up to 3.4 m across, in cascades whose
/// texels are 2 and 5 cm. On, a street tree casts there from its middle level.
/// Lab toggle `tree_shadow_detail`; `LookOptions::tree_shadow_detail` holds it, live, and each
/// frame's props pass carries it here for the traced leaf shadows (rt_leaf.rs).
pub fn set_tree_shadow_detail(on: bool) {
    TREE_SHADOW.store(on, Ordering::Relaxed);
}

pub fn tree_shadow_detail() -> bool {
    crate::lab::toggle_bool("tree_shadow_detail", TREE_SHADOW.load(Ordering::Relaxed))
}

static TREE_SHADOW_TRACED: AtomicBool = AtomicBool::new(false);

/// The props pass's last answer, for the traced leaves (rt_leaf.rs), which ask once per
/// tree: `tree_shadow_detail` reads the environment. As the cascades' rule, only with
/// `--tree-impostors`.
pub(crate) fn tree_shadow_detail_traced() -> bool {
    TREE_SHADOW_TRACED.load(Ordering::Relaxed)
}

pub const F_ALL: u32 = 31 | F_AFLOAT | F_RETRO_VIEWER | F_SIGN_BACK_AGED | F_PLANT_CAST;

static LOOSE_PROPS: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// (eo-app `--breakaway-props`) Compile in the poses of props that have come loose (the `lo:`
/// blocks of props_types.wgsl and props_cull.wgsl). Set before the pipelines are made; off, the
/// shaders' text is as before.
pub fn set_loose_props(on: bool) {
    LOOSE_PROPS.store(on, std::sync::atomic::Ordering::Relaxed);
}

pub(crate) fn loose_props() -> bool {
    LOOSE_PROPS.load(std::sync::atomic::Ordering::Relaxed)
}

/// An instance's `variant`, bit 31: it stands under a roof, so the wind does not move it
/// (props_types.wgsl `PR_SHELTERED_BIT`; no model's own variant word uses it).
pub const VARIANT_SHELTERED: u32 = 1 << 31;
/// An instance's `variant`, bit 29: no baked far picture stands in for it (a plant placed
/// by hand), so it keeps its mesh to its model's draw distance (`PR_WHOLE_BIT`).
pub const VARIANT_WHOLE: u32 = 1 << 29;
/// A slot no instance uses (its model is out of range).
pub const EMPTY: GpuPropInstance = GpuPropInstance { pos: [0.0; 3], yaw: 0.0, scale: [0.0; 3], model: u32::MAX, variant: 0, lamp: 0, slope: 0.0, pad: 0 };

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable, PartialEq)]
pub struct GpuPropInstance {
    pub pos: [f32; 3],
    pub yaw: f32,
    pub scale: [f32; 3],
    pub model: u32,
    pub variant: u32,
    pub lamp: u32,
    pub slope: f32,
    pub pad: u32,
}
const _: () = assert!(std::mem::size_of::<GpuPropInstance>() == 48);

/// one wire segment (32 bytes): end a, true radius, end b, kind; radius 0 = empty slot.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable, PartialEq)]
pub struct GpuWireSeg {
    pub a: [f32; 3],
    pub radius: f32,
    pub b: [f32; 3],
    pub kind: u32,
}
const _: () = assert!(std::mem::size_of::<GpuWireSeg>() == 32);

/// one luminaire (64 bytes), `eo_props::furniture::LampLight` as the GPU will read it.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable, PartialEq)]
pub struct GpuLampLight {
    /// The luminaire (`streetLampHead`); the spot source sits `source_lift` above it.
    pub pos: [f32; 3],
    /// three.js `SpotLight.distance` (m).
    pub range: f32,
    /// `LAMP_PRACTICALS.color`, linear RGB.
    pub colour: [f32; 3],
    /// Candela at full `lampsOn` (0: empty slot).
    pub intensity: f32,
    /// Cone half-angle (rad), penumbra fraction, decay, source lift (m).
    pub angle: f32,
    pub penumbra: f32,
    pub decay: f32,
    pub source_lift: f32,
    /// `eo_props::Model` of the lamp (LampHistoric / LampBanner / LampCobra).
    pub kind: u32,
    pub pad: [u32; 3],
}
const _: () = assert!(std::mem::size_of::<GpuLampLight>() == 64);

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct PrParams {
    planes: [[f32; 4]; 6],
    cam: [f32; 4],
    counts: [u32; 4],
    mode: [u32; 4],
    view_proj: [[f32; 4]; 4],
    lens: [f32; 4],
    dome: [f32; 4],
    wind: [f32; 4],
    wire: [f32; 4],
    extra: [u32; 4],
}

#[cfg(test)]
pub(crate) fn wind_probe_params(seconds: f32, count: u32) -> Vec<u8> {
    let mut params = PrParams::zeroed();
    params.counts[0] = count;
    params.mode[2] = F_WIND;
    params.lens[2] = seconds;
    params.wind = [1., 0., 0.6, 0.];
    bytemuck::bytes_of(&params).to_vec()
}

/// draw.wgsl's `Frame`.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct PrFrame {
    view_proj: [[f32; 4]; 4],
    cam_pos: [f32; 4],
    sun_dir: [f32; 4],
    sun_color: [f32; 4],
    ambient_sky: [f32; 4],
    ambient_ground: [f32; 4],
    copy_step: [f32; 4],
}

/// CPU pose of one rooted plant, driven by the same clock and weather as
/// pr_wind. The existing prop instance pipeline owns its own deformation.
#[derive(Clone, Copy)]
pub struct PlantWind {
    t: f32,
    wd: [f32; 2],
    amp: f32,
    ws: f32,
    weather: bool,
}

impl PlantWind {
    /// The exact shared wind inputs used to pose this planted span.
    pub fn status(self) -> serde_json::Value {
        serde_json::json!({
            "clock_s": self.t, "direction": self.wd, "amplitude": self.amp,
            "speed_norm": self.ws, "weather": self.weather,
        })
    }

    /// Rigid tilt for an imported plant with no per-vertex flex data.
    /// A unit-height crown gives the same lean at every authored scale.
    pub fn tilt(self, root: glam::Vec3) -> glam::Quat {
        let d = self.offset(root, glam::Vec3::Y, 1., 1., 0);
        let up = glam::Vec3::new(d.x, 1., d.z).normalize_or_zero();
        if up.y <= 0. { return glam::Quat::IDENTITY; }
        glam::Quat::from_rotation_arc(glam::Vec3::Y, up)
    }

    fn offset(self, pos: glam::Vec3, p: glam::Vec3, w: f32, scale_y: f32, variant: u8) -> glam::Vec3 {
        let Self { t, wd, amp, ws, weather } = self;
        let phase = pos.x * 0.071 + pos.z * 0.113 + f32::from(variant) * 0.37;
        if !weather {
            let gust = (t * 0.9 + phase).sin() * 0.6 + (t * 2.1 + phase * 1.3).sin() * 0.3;
            let flutter = (t * 5.3 + phase * 2.9 + (p.x + p.z) * 3.0).sin() * 0.1 * w;
            let a = (gust + flutter) * w * amp * scale_y;
            return glam::Vec3::new(wd[0] * a, -a.abs() * 0.05, wd[1] * a);
        }
        let perp = [-wd[1], wd[0]];
        let adv = (pos.x * wd[0] + pos.z * wd[1]) * 0.042;
        let cross_p = (pos.x * perp[0] + pos.z * perp[1]) * 0.029;
        let wave_spd = 1.15 + 2.35 * ws;
        let squall = 0.5 + 0.5 * (adv * 0.45 - t * (0.42 + 0.65 * ws) + cross_p * 0.7).sin();
        let g1 = (adv - t * wave_spd + phase * 0.35).sin();
        let g2 = (adv * 1.75 - t * (wave_spd * 1.95) + phase * 1.15).sin();
        let gust_along = (0.30 + 0.58 * squall) * (0.55 * ws) + (g1 * 0.62 + g2 * 0.34) * (0.55 + 0.55 * squall);
        let sway_cross = ((t * (1.05 + 1.45 * ws) + phase * 1.7).sin() * 0.36
            + (t * (2.6 + 2.1 * ws) + phase * 2.3 + p.y * 0.4).sin() * 0.16)
            * (0.35 + 0.65 * ws);
        let leaf_freq = 4.6 + 6.5 * ws;
        let f_arg = t * leaf_freq + phase * 2.9 + (p.x * 2.7 + p.z * 3.1 + p.y * 1.9);
        let flutter_a = f_arg.sin() * (0.12 + 0.24 * ws) * w;
        let flutter_c = (f_arg * 1.27 + 1.1).cos() * (0.09 + 0.19 * ws) * w;
        let flutter_y = (f_arg * 1.63 + 2.4).sin() * (0.04 + 0.10 * ws) * w * w;
        let scale = w * amp * scale_y;
        let dx = wd[0] * ((gust_along + flutter_a) * scale) + perp[0] * ((sway_cross + flutter_c) * scale);
        let dz = wd[1] * ((gust_along + flutter_a) * scale) + perp[1] * ((sway_cross + flutter_c) * scale);
        let approx_h = (p.y * scale_y).max(2.5);
        let droop = -(dx * dx + dz * dz) / (2.0 * approx_h) + flutter_y * amp * scale_y;
        glam::Vec3::new(dx, droop, dz)
    }
}

/// Previous-frame prop wind/clock snapshot uploaded to the standalone velocity pass
/// (`props_velocity.wgsl`, `props_leaf_fall_velocity.wgsl`, `@group(3)`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable, PartialEq)]
pub(crate) struct PrVelPrev {
    /// x: prev_t (prev pr.lens.z), y: prev_wind_amp, z: prev_ws (prev pr.wire.w), w: valid (1.0 / 0.0)
    pub clock: [f32; 4],
    /// xy: prev_wind_dir, z: prev_rain_milli as f32, w: prev_feat_bits ((feat & F_WEATHER_WIND) as f32)
    pub wind: [f32; 4],
}
const _: () = assert!(std::mem::size_of::<PrVelPrev>() == 32);

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct PrVelSnapshot {
    pub t: f32,
    pub wind_dir: [f32; 2],
    pub wind_amp: f32,
    pub wind_speed_norm: f32,
    pub rain_milli: f32,
    pub weather_wind_bits: f32,
    pub wind_enabled: bool,
}

impl PrVelSnapshot {
    fn to_prev(self, valid: bool) -> PrVelPrev {
        PrVelPrev {
            clock: [self.t, self.wind_amp, self.wind_speed_norm, if valid { 1.0 } else { 0.0 }],
            wind: [self.wind_dir[0], self.wind_dir[1], self.rain_milli, self.weather_wind_bits],
        }
    }
}

#[derive(Debug, Default)]
pub(crate) struct PrVelState {
    last: Option<(glam::Vec3, PrVelSnapshot)>,
    pub(crate) uploaded: PrVelPrev,
    moved: bool,
}

impl PrVelState {
    pub(crate) fn invalidate(&mut self) {
        self.last = None;
        self.uploaded.clock[3] = 0.0;
        self.moved = false;
    }

    pub(crate) fn step(&mut self, eye: glam::Vec3, cur: PrVelSnapshot) -> PrVelPrev {
        let reset = match self.last {
            None => true,
            Some((prev_eye, prev)) => {
                eye.distance(prev_eye) > 25.0
                    || (cur.t - prev.t).abs() > if crate::look::shader_features().foliage_velocity { 0.25 } else { 0.5 }
                    || cur.t < prev.t
                    || cur.wind_enabled != prev.wind_enabled
            }
        };
        let (uploaded, moved) = if reset {
            (cur.to_prev(false), false)
        } else {
            let prev = self.last.unwrap().1;
            let changed = (cur.t - prev.t).abs() >= 1e-6
                || (cur.wind_dir[0] - prev.wind_dir[0]).hypot(cur.wind_dir[1] - prev.wind_dir[1]) >= 1e-6
                || (cur.wind_amp - prev.wind_amp).abs() >= 1e-6
                || (cur.wind_speed_norm - prev.wind_speed_norm).abs() >= 1e-6
                || (cur.rain_milli - prev.rain_milli).abs() >= 1e-3
                || (cur.weather_wind_bits - prev.weather_wind_bits).abs() >= 0.5;
            (prev.to_prev(true), changed)
        };
        self.last = Some((eye, cur));
        self.uploaded = uploaded;
        self.moved = moved;
        uploaded
    }

    pub(crate) fn active_motion(&self) -> bool {
        self.uploaded.clock[3] >= 0.5 && self.moved
    }
}

/// Cutout-only subset of `props_yards::leaf_shapes_wgsl()` (drops `pr_lsh_surface` so the
/// lightweight velocity module needs no `Surface` or `pr_uv_bump` definitions).
fn leaf_shapes_cut_only_wgsl() -> String {
    let full = crate::props_yards::leaf_shapes_wgsl();
    let before = full.split("fn pr_lsh_surface(").next().expect("props_leaf_shapes.wgsl has pr_lsh_surface");
    let tbl_idx = full.find("// generated by props_yards.rs leaf_shapes_wgsl").expect("leaf_shapes_wgsl has generated table");
    format!("{before}\n{}", &full[tbl_idx..])
}

/// Standalone dynamic motion-vector shader source for wind-animated props, foliage cards, and birds.
pub(crate) fn prop_velocity_source_with(prop_types: &str, lsh: bool, cr: bool) -> String {
    let body = crate::look::sf_select(&marker_select(&marker_select(crate::wgsl!("props_velocity.wgsl"), "lsh", lsh), "cr", cr));
    let shapes = if lsh { leaf_shapes_cut_only_wgsl() } else { String::new() };
    format!("{}\n{prop_types}\n{body}\n{shapes}", crate::look::look_common_source())
}

#[cfg(test)]
pub(crate) fn prop_velocity_source() -> String {
    prop_velocity_source_with(&pr_types_src(), eo_props::survey_models::leaf_shapes::enabled(), eo_props::eztree::tree_crowns_enabled())
}

/// Standalone dynamic motion-vector shader source for `--leaf-fall` falling leaves.
pub(crate) fn leaf_fall_velocity_source() -> String {
    format!("{}\n{}", crate::look::look_common_source(), crate::wgsl!("props_leaf_fall_velocity.wgsl"))
}

// Street props use the lean props base shader (ambient plane, near cascades, no unused city/house/room/landmark modules).
#[cfg(test)]
pub(crate) fn prop_draw_source() -> String {
    prop_draw_source_with(&pr_types_src())
}

/// The prop modules that carry the lit leaf, as play builds them with `--leaf-light`.
#[cfg(test)]
pub(crate) fn leaf_glint_modules() -> Vec<(&'static str, String)> {
    let types = pr_types_src();
    let module = |relief| {
        let raw = crate::props_yards::draw_wgsl_lit(false, true, true, false, None, true, true, true, relief);
        let draw = marker_select(&marker_select(&marker_select(&raw, "po", false), "pc", true), "sl", false);
        prop_module(&types, &draw, false)
    };
    vec![("prop-cutout", module(false)), ("prop-cutout with --leaf-relief", module(true))]
}

#[cfg(test)]
fn prop_draw_source_with(prop_types: &str) -> String {
    let draw = marker_select(&marker_select(&crate::props_yards::draw_wgsl(), "po", true), "pc", true);
    prop_module(prop_types, &draw, true)
}

fn prop_module(types: &str, draw: &str, signals: bool) -> String {
    let body = marker_select(draw, "fig", types.contains("const PR_FIG: bool = true;"));
    let (header, body) = crate::look::prop_draw_sources(&body);
    let body = if signals { signal_light_select(&body) } else { body };
    let (header, body) = crate::props_leaf_glint::apply(header, body); // (`--leaf-glint`)
    format!("{header}\n{types}\n{body}")
}

pub(crate) fn prop_draw_source_split(types: &str, opaque: bool) -> String {
    if opaque { prop_opaque_source_with(types) } else { prop_cutout_source_with(types) }
}

/// Opaque prop shader (`prop-opaque`, `prop-opaque-fade`, `marine-glass`): keeps all opaque-only
/// branches (`po:on+`, signal lights, `--aged-signs`, `--streetscape-look`, `--yard-detail`,
/// `--underpass-dressing`) while stripping cutout-only foliage/crown/leaf-shape paths (`pc:on+`,
/// `cr:on+`, `lsh:on+`) to preserve Apple Metal AGX compiler headroom.
fn prop_opaque_source_with(prop_types: &str) -> String {
    let chain = if eo_props::underpass::enabled() { eo_props::underpass::ChainLink::bundled().ok() } else { None };
    let raw = crate::props_yards::draw_wgsl_with(
        eo_props::yards::enabled(),
        eo_props::yards::plants_enabled(),
        eo_props::yards::wood_enabled(),
        false, // crown cores render exclusively in prop-cutout
        chain.as_ref(),
        false, // survey leaf shapes render exclusively in prop-cutout
    );
    let draw = marker_select(&marker_select(&raw, "po", true), "pc", false);
    prop_module(prop_types, &draw, true)
}

/// Lean alpha-cutout prop shader (`prop-cutout`, `prop-cutout-fade`): folds `SF_AGED_SIGNS = false`
/// and `SF_STREETSCAPE_LOOK = false` and strips opaque-only branches (`po:on+` signal heads,
/// luminaires, tactile pads, yards, chain-link, poles, hydrants, rocks, specimen bark; `sl:on+`
/// signal optics) so `prop-cutout` compiles cleanly on Apple Metal even with full `--play-look
/// --aged-signs --leaf-shapes`.
fn prop_cutout_source_with(prop_types: &str) -> String {
    let mut cut_features = crate::look::shader_features();
    cut_features.street &= !(crate::look::AGED_SIGNS | crate::look::STREETSCAPE_LOOK);
    crate::look::with_shader_features(cut_features, || {
        let raw = crate::props_yards::draw_wgsl_with(
            false, // rear-yard fences & items are opaque-only
            false,
            false,
            eo_props::eztree::tree_crowns_enabled(),
            None, // chain-link fabric & windscreen are opaque-only
            eo_props::survey_models::leaf_shapes::enabled(),
        );
        let draw = marker_select(
            &marker_select(&marker_select(&raw, "po", false), "pc", true),
            "sl",
            false,
        );
        prop_module(prop_types, &draw, false)
    })
}

/// (lab toggle `prop_cut_prepass`, `--cutout-early-tests`) The cutout lists' depth prepass
/// (`depth`, `depth_fade`: the coverage alone, depth written) and their shading at equal depth
/// (`prop_fs_cut`, `prop_fs_cut_fade`, no depth write), all from `cut_prepass_source`.
struct CutPrepass {
    depth: wgpu::RenderPipeline,
    depth_fade: wgpu::RenderPipeline,
    /// The shading and its fade pair (`prop_cut_prepass`).
    shade: Option<[wgpu::RenderPipeline; 2]>,
    /// (`--cutout-early-tests`) The pair of a module marked for early tests: the depth test
    /// comes first although the shader writes its page requests, so a pixel shades one leaf.
    early: Option<[wgpu::RenderPipeline; 2]>,
}

/// Whether the props build the cutout prepass pipelines: in the lab (`EO_LAB_DIR`), with the
/// toggle on at start (`EO_LAB_PROP_CUT_PREPASS`) or with `--cutout-early-tests`. Otherwise
/// nothing is built: main's frame.
pub fn cut_prepass_wanted() -> bool {
    crate::lab::enabled() || cut_prepass() || crate::early_tests::cutout_switch()
}

/// Whether the cutout lists draw with the depth prepass (when its pipelines were built): the
/// lab's `prop_cut_prepass` toggle, read every frame.
pub fn cut_prepass() -> bool {
    crate::lab::toggle_bool("prop_cut_prepass", false)
}

/// The cutout module with its position invariant (so a prepass and a shading pipeline of it
/// rasterise the same depths) and the prepass's two entry points.
fn cut_prepass_source(cutout: &str) -> String {
    const POS: &str = "struct PrOut {\n    @builtin(position) clip: vec4<f32>,";
    assert_eq!(cutout.matches(POS).count(), 1, "props cutout module has one PrOut position");
    let mut src = cutout.replace(POS, "struct PrOut {\n    @builtin(position) @invariant clip: vec4<f32>,");
    src.push_str(
        r#"
@fragment
fn prop_fs_cut_depth(in: PrOut) -> @location(0) vec4<f32> {
    pr_cut(in);
    pr_cut_rim(in);
    return vec4<f32>(0.0);
}

@fragment
fn prop_fs_cut_fade_depth(in: PrOut) -> @location(0) vec4<f32> {
    pr_fade_test(in);
    pr_cut(in);
    pr_cut_rim(in);
    return vec4<f32>(0.0);
}

// The one coverage test `pr_shade` makes itself (a meadow mat's lobed rim): without it the
// prepass would write depth where the shading then discards, and leave a hole.
fn pr_cut_rim(in: PrOut) {
    let m = materials[in.material];
    if ((m.flags & PR_MEADOW) != 0u && PR_HAS_MEADOW_MATS && (m.flags & PR_MEADOW_MAT) != 0u && PR_MEADOW_BREAKUP) {
        let rl = length(in.local.xz) / 0.95;
        let lobe = pr_noise3(vec3<f32>(in.world.xz * 1.6, 2.0)) * 0.65 + pr_noise3(vec3<f32>(in.world.xz * 5.0, 4.0)) * 0.35;
        if (rl > 0.4 + 0.8 * lobe) {
            discard;
        }
    }
}
"#,
    );
    src
}

pub(crate) fn prop_receiver_source(opaque: &str) -> String {
    // The opaque and fading entries share the clustered lamp loop with
    // city geometry. Both hand eligible diffuse lamps to the composite.
    with_fade_entry(crate::rt_composite::receiver_source_with_lamps(
        opaque,
        "PrOut, @builtin(front_facing) front: bool",
        "pr_shade(in, front, false)",
        true,
    ))
}

fn with_fade_entry(mut src: String) -> String {
    // This entry is added after the receiver is finished. Start only the
    // diagnostics actually installed on the shared shader, after rejection.
    let probe = if src.contains("fn cl_start(") { "\n    cl_start(in.clip);" } else { "" };
    let begin = if src.contains("fn vt_begin(") { crate::virtual_texture::visible::BEGIN } else { "" };
    src.push_str(&format!(r#"
@fragment
fn prop_fade_rtg(in: PrOut, @builtin(front_facing) front: bool) -> RtgOut {{
    pr_fade_test(in);
    rtg_init();{begin}{probe}
    let shaded = pr_shade(in, front, false);
    return rtg_pack(shaded);
}}
"#));
    src
}

#[test]
fn fading_prop_receiver_arms_the_same_probe_only_after_fade_rejection() {
    use crate::look::{ShaderFeatures, with_shader_features};
    use wgpu::naga::{self, Statement};
    use crate::{pbr_pipeline as p, virtual_texture as vt};
    let check = |restir_di: bool, pages: bool| {
        with_shader_features(ShaderFeatures {
            rt_gi: true,
            rt_reflect: true,
            rt_shadows: true,
            restir_di,
            path_trace: false,
            pt_restir_di: false,
            supermarket: false,
            interior_pbr: false,
            ..if pages { ShaderFeatures::ALL } else { ShaderFeatures::NONE }
        }, || {
            let opaque = prop_draw_source_split(&pr_types_src(), true);
            let base = crate::rt_composite::receiver_source_with_lamps(
                &opaque, "PrOut, @builtin(front_facing) front: bool", "pr_shade(in, front, false)", true,
            );
            for capture in [false, true] {
                let source = with_fade_entry(if capture {
                    crate::light_samples::clustered::instrument(base.clone(), 2)
                } else {
                    base.clone()
                });
                let module = naga::front::wgsl::parse_str(&source).unwrap();
                naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
                    .validate(&module).unwrap();
                for name in ["fs_rtg", "prop_fade_rtg"] {
                    let entry = module.entry_points.iter().find(|e| e.name == name).unwrap();
                    let calls: Vec<_> = entry.function.body.iter().filter_map(|s| match s {
                        Statement::Call { function, .. } => module.functions[*function].name.as_deref(),
                        _ => None,
                    }).collect();
                    let at = |call: &str| calls.iter().position(|&f| f == call).unwrap();
                    if name == "prop_fade_rtg" {
                        assert!(at("pr_fade_test") < at("rtg_init"));
                    }
                    assert_eq!(calls.iter().filter(|&&f| f == "cl_start").count(), usize::from(capture));
                    assert_eq!(calls.iter().filter(|&&f| f == "vt_begin").count(), usize::from(pages));
                    if capture {
                        assert!(at("rtg_init") < at("cl_start") && at("cl_start") < at("pr_shade"));
                    }
                }
            }
        });
    };
    for active in [false, true] {
        p::with_mask(0, || check(active, false));
        p::with_mask(p::BIT_VIRTUAL_TEXTURES | p::BIT_VT_CITY | p::BIT_TAG_MATERIALS, || {
            vt::with_shared_city_test(|| vt::visible::with(true, || check(active, true)));
        });
    }
}

#[test]
fn tree_volume_shaders_validate_and_write_surface_depth() {
    use crate::look::{ShaderFeatures, with_shader_features};
    use wgpu::naga::{self, Binding, BuiltIn, TypeInner};
    crate::props_lib2::tree_volume::enable_for_test_thread();
    for features in [ShaderFeatures::NONE, ShaderFeatures { nature: crate::look::NATURE_ALL, ..ShaderFeatures::ALL }] {
        with_shader_features(features, || {
            for (fallback, late) in [(false, false), (true, true)] {
                let src = crate::hlod_trees::draw_shader_source_with(fallback, late, true);
                let module = naga::front::wgsl::parse_str(&src).unwrap_or_else(|e| panic!("{}", e.emit_to_string(&src)));
                naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
                    .validate(&module).unwrap_or_else(|e| panic!("{}", e.emit_to_string(&src)));
                for name in ["far_tree_fs", "far_tree_fs_ids"] {
                    let entry = module.entry_points.iter().find(|e| e.name == name).unwrap();
                    let result = entry.function.result.as_ref().unwrap();
                    let TypeInner::Struct { members, .. } = &module.types[result.ty].inner else { panic!("missing depth") };
                    assert!(members.iter().any(|m| matches!(m.binding, Some(Binding::BuiltIn(BuiltIn::FragDepth)))));
                }
            }
        });
    }
    leaf_pbr_shaders_validate();
    tree_tone_validates_near_far_and_impostor_draws();
    leaf_light_shader_validates_and_strips_out();
}

#[test]
fn tree_tone_validates_near_far_and_impostor_draws() {
    use crate::cache_visibility_test::validate;
    use crate::look::{ShaderFeatures, with_shader_features};
    for base in [ShaderFeatures::NONE, ShaderFeatures::ALL] {
        with_shader_features(ShaderFeatures { tree_tone: true, ..base }, || {
            let types = pr_types_src();
            validate(&prop_opaque_source_with(&types));
            validate(&prop_cutout_source_with(&types));
            for fallback in [true, false] {
                validate(&crate::hlod_trees::draw_shader_source_with(fallback, fallback, true));
                validate(&crate::tree_impostors::shader_source(fallback, fallback));
            }
        });
    }
}

#[test]
fn tree_tone_gpu_model_boundaries_and_dynamic_range() {
    use crate::look::{ShaderFeatures, with_shader_features};
    use crate::props_lib2::{OH_BASE, SURVEY_BASE, TEA_TREE_BASE, TREE_BASE, WORN_TURF_BASE, vegetation_models::*};
    let mut source = with_shader_features(ShaderFeatures { tree_tone: true, ..ShaderFeatures::NONE }, || {
        let types = pr_types_src();
        let draw = crate::look::sf_select(&crate::props_yards::draw_wgsl());
        let predicate = &draw[draw.find("fn pr_tone_tree(").unwrap()..];
        let predicate = &predicate[..predicate.find('}').unwrap() + 1];
        let constants = types.lines().filter(|l| {
            let mut words = l.split_whitespace();
            words.next() == Some("const") && words.next().is_some_and(|name| predicate.contains(name.trim_end_matches(':')))
        }).collect::<Vec<_>>().join("\n");
        format!("{constants}\n{predicate}\n{}", crate::wgsl!("tree_tone.wgsl"))
    });
    // Two output vectors for every input. The low end is sampled more densely.
    source += r#"
@group(0) @binding(0) var<storage,read_write> meter: array<vec4f>;
@compute @workgroup_size(1)
fn furnace(@builtin(global_invocation_id) id: vec3u) {
    let f = f32(id.x) / 100.0;
    let y = f * f * 0.18;
    let c = vec4f(y,y,y,0.4375);
    let rgb = tree_tone(vec4f(y,2.0*y,0.5*y,0.0),1.0,1.0,0.0);
    meter[2u*id.x] = tree_tone(c,1.0,1.0,0.0);
    meter[2u*id.x+1u] = vec4f(tree_tone(c,1.0,-0.1,0.0).x, tree_tone(c,1.0,1.0,1.0).x,
        rgb.g - 2.0*rgb.r, select(0.0,1.0,pr_tone_tree(id.x)));
}"#;
    let Some(rows) = crate::metal_energy_tests::read_grid(source, SURVEY_BASE + 2, 1) else { return };
    let mut prev = -1.0;
    for (i, r) in rows.iter().enumerate() {
        let y = (i as f32 / 100.).powi(2) * 0.18;
        assert!(r[0].is_finite() && r[0] > prev, "lost contrast at {y}");
        assert_eq!(&r[1..4], &[r[0], r[0], 0.4375]);
        assert!((r[4] - y).abs() + (r[5] - y).abs() < 1e-5 * (1. + y));
        assert!(r[6].abs() < 1e-5 * (1. + y));
        prev = r[0];
    }
    assert_eq!(rows[0][0], 0.);
    assert!(rows[25][0] > 0.018);
    assert!((rows[100][0] - 0.18).abs() < 1e-5);
    assert!(rows[200][0] < 0.72);
    for id in [TREE_BASE, OH_BASE - 1, V_TREE, V_GARDEN_TREE, V_SPECIMEN, V_SPECIMEN + 8, V_FORK, TEA_TREE_BASE, SURVEY_BASE + 1] {
        assert_eq!(rows[id as usize][7], 1., "missed tree {id}");
    }
    for id in [TREE_BASE - 1, OH_BASE, V_SHRUB, V_GRASS, V_LAWN, V_SPECIMEN + 4, V_SPECIMEN + 5, WORN_TURF_BASE] {
        assert_eq!(rows[id as usize][7], 0., "graded unrelated model {id}");
    }
}

#[test]
fn grove_blade_receivers_validate() {
    use crate::cache_visibility_test::validate;
    use crate::look::{NATURE_ALL, NATURE_FOLIAGE, ShaderFeatures, with_shader_features};
    for nature in [0, NATURE_FOLIAGE, NATURE_ALL] {
        let features = ShaderFeatures {
            nature, physical_materials: true, rt_gi: true, rt_reflect: true, rt_shadows: true,
            virtual_shadow_maps: true, vsm_compact_receivers: true, ..ShaderFeatures::ALL
        };
        with_shader_features(features, || {
            let facts = PrTypesFacts { population: true, grove_rows: [2, 4], ..pr_types_facts(None) };
            let opaque = prop_opaque_source_with(&pr_types_src_from(facts));
            validate(&opaque);
            validate(&prop_receiver_source(&opaque));
        });
    }
}

// Use the actual specialized WGSL for both the row and energy probes.
#[cfg(test)]
fn grove_probe_source(grove_rows: [u32; 2]) -> String {
    use crate::look::{NATURE_FOLIAGE, NATURE_LEAF_SHADE, ShaderFeatures, with_shader_features};
    let nature = NATURE_FOLIAGE | NATURE_LEAF_SHADE;
    with_shader_features(ShaderFeatures { nature, ..ShaderFeatures::NONE }, || {
        let facts = PrTypesFacts { population: true, grove_rows, ..pr_types_facts(None) };
        let draw = prop_opaque_source_with(&pr_types_src_from(facts));
        let constants = ["PR_GROVE_ROWS", "PR_NONE", "PR_TREE", "PR_TAG_FOLIAGE",
            "PR_NANITE_FOLIAGE", "PR_LEAF_T_OVER_R", "LK_PI"];
        let mut src = draw.lines().map(str::trim_start)
            .filter(|l| constants.iter().any(|c| l.starts_with(&format!("const {c}:"))))
            .collect::<Vec<_>>().join("\n");
        for name in ["lk_diffuse_transmission", "lk_luma", "pr_grove_blade", "pr_grove_transmission",
            "pr_grove_sun", "pr_grove_light"] {
            let body = &draw[draw.find(&format!("fn {name}(")).unwrap()..];
            src.push('\n');
            src += &body[..body.find("\n}").unwrap() + 2];
        }
        src
    })
}

#[test]
fn grove_blade_transmission_only_on_admitted_rows() {
    use crate::props_lib::{P_CUT, P_LEAF, PropMaterial, SURFACE_TAG_FOLIAGE, surface_tag_of};
    let mut rows = vec![PropMaterial::default()];
    let admitted = grove::Materials::register(&mut rows, true).blade_rows();
    assert_eq!(admitted, [2, 4]);
    assert_eq!(grove::Materials::register(&mut Vec::new(), false).blade_rows(), [1, u32::MAX]);
    // Two non-grove materials match the model, tag, flags and parameters.
    rows[0] = rows[2];
    rows.push(rows[4]);
    for m in &rows {
        assert_eq!(surface_tag_of(m.flags), SURFACE_TAG_FOLIAGE);
        assert_eq!(m.flags & (P_CUT | P_LEAF), 0);
        assert_eq!(m.emissive, [0.; 4]);
    }
    for ids in [admitted, [u32::MAX; 2]] {
        let mut source = grove_probe_source(ids);
        source += r#"
@group(0) @binding(0) var<storage, read_write> meter: array<vec4f>;
@compute @workgroup_size(1)
fn furnace(@builtin(global_invocation_id) id: vec3u) {
    let row = id.x;
    let valid = pr_grove_blade(row, PR_TREE, PR_TAG_FOLIAGE);
    let wrong = pr_grove_blade(row, PR_TREE + 1u, PR_TAG_FOLIAGE)
        || pr_grove_blade(row, PR_TREE, 0u) || pr_grove_blade(PR_NONE, PR_TREE, PR_TAG_FOLIAGE);
    let r = vec3f(0.05, 0.07, 0.035);
    meter[2u*row] = vec4f(pr_grove_transmission(r), select(0., 1., valid));
    meter[2u*row+1u] = vec4f(pr_grove_transmission(vec3f(0., 0.875, 1.)), select(0., 1., wrong));
}"#;
        let Some(samples) = crate::metal_energy_tests::read_grid(source, rows.len() as u32, 1) else { return };
        for (i, sample) in samples.iter().enumerate() {
            assert_eq!(sample[3], if ids.contains(&(i as u32)) { 1. } else { 0. }, "row {i}");
            for (actual, expected) in sample[..3].iter().zip([0.05 * 0.8, 0.07 * 0.95, 0.035 * 0.35]) {
                assert!((actual - expected).abs() < 1e-6);
            }
            assert_eq!(&sample[4..], &[0., 0.125, 0., 0.]);
        }
    }
}

#[test]
fn grove_blade_sun_integral_and_grazing_continuity() {
    const N: usize = 64;
    let mut source = grove_probe_source([2, 4]);
    source += r#"
@group(0) @binding(0) var<storage, read_write> meter: array<vec4f>;
@compute @workgroup_size(1)
fn furnace(@builtin(global_invocation_id) id: vec3u, @builtin(num_workgroups) grid: vec3u) {
    let nv = (f32(id.x) + 0.5) / f32(grid.x);
    let angles = array<f32, 7>(-1e-5, 0., 1e-5, 0.25, 0.5, 0.875, 1.);
    let light = pr_grove_sun(pr_grove_transmission(vec3f(0.5)), 0.7, nv, angles[id.y]);
    let sun = vec3f(1., 0., 0.);
    let sky = vec3f(0., 1., 0.);
    let bulbs = vec3f(0., 0., 1.);
    let i = 2u * (id.y * grid.x + id.x);
    meter[i] = vec4f(light, length(pr_grove_light(15, sun, sky, bulbs, 0.5)));
    meter[i+1u] = vec4f(pr_grove_light(11, sun, sky, bulbs, 0.5).x,
        pr_grove_light(13, sun, sky, bulbs, 0.5).y, pr_grove_light(22, sun, sky, bulbs, 0.5).y,
        pr_grove_light(0, sun, sky, bulbs, 0.5).z);
}"#;
    let angles = [-1e-5f32, 0., 1e-5, 0.25, 0.5, 0.875, 1.];
    let Some(samples) = crate::metal_energy_tests::read_grid(source, N as u32, angles.len() as u32) else { return };
    for (nl, row) in angles.into_iter().zip(samples.chunks_exact(N)) {
        let mut outgoing = [0.; 3];
        for (i, sample) in row.iter().enumerate() {
            let nv = (i as f32 + 0.5) / N as f32;
            for band in 0..3 {
                let radiance = sample[band];
                assert!(radiance >= 0. && radiance <= nl.max(0.) / std::f32::consts::PI);
                outgoing[band] += radiance * std::f32::consts::TAU * nv / N as f32;
            }
            assert_eq!(sample[3], 0., "transmission in bounce channel");
            for (actual, expected) in sample[4..].iter().zip([1., 1., 0.0722, 0.5]) {
                assert!((actual - expected).abs() < 1e-6);
            }
        }
        if nl > 0. {
            for (flux, t) in outgoing.into_iter().zip([0.4, 0.475, 0.175]) {
                let transmitted = flux / nl;
                assert!(transmitted > 0. && transmitted <= t * 0.96 * 0.96 + 1e-6);
                assert!(0.5 + transmitted <= 1.);
            }
        }
    }
}

#[test]
fn physical_materials_prop_receivers_validate() {
    use crate::look::{ShaderFeatures, with_shader_features};
    for features in [
        ShaderFeatures { physical_materials: true, restir_di: true, ..ShaderFeatures::NONE },
        ShaderFeatures { physical_materials: true, restir_di: true, rt_reflect: true, rt_gi: true, ..ShaderFeatures::NONE },
        ShaderFeatures { physical_materials: true, rt_reflect: true, ..ShaderFeatures::NONE },
        ShaderFeatures { rt_reflect: true, rt_gi: true, rt_shadows: true, glass_rt: true, ..ShaderFeatures::ALL },
        ShaderFeatures { glass_rt: true, radiance_cache: true, cache_precision: true, ..ShaderFeatures::ALL },
    ] {
        with_shader_features(features, || {
            let opaque = prop_opaque_source_with(&pr_types_src());
            crate::cache_visibility_test::validate(&prop_receiver_source(&opaque));
        });
    }
}

#[test]
fn prop_shader_validates_each_combination_using_tree_wind_weight() {
    use crate::look::{ShaderFeatures, AAA_DETAIL, NATURE_CROWN, NATURE_LEAF_SHADE};
    for nature in [0, NATURE_CROWN, NATURE_LEAF_SHADE, NATURE_CROWN | NATURE_LEAF_SHADE] {
        // (`--leaf-palette`) with the detail, the leaves' palette in and out
        for aaa_buildings in [0, AAA_DETAIL, AAA_DETAIL | crate::look::AAA_LEAF_PALETTE] {
            let features = ShaderFeatures { nature, aaa_buildings, ..ShaderFeatures::NONE };
            let source = crate::look::with_shader_features(features, prop_draw_source);
            wgpu::naga::front::wgsl::parse_str(&source).unwrap_or_else(|e| {
                panic!("nature={nature} detail={aaa_buildings}: {}", e.emit_to_string(&source))
            });
            assert!(source.contains(&format!("const SF_AAA_LEAF_PALETTE: bool = {};", aaa_buildings & crate::look::AAA_LEAF_PALETTE != 0)), "the palette follows its bit");
        }
    }
    // Validate full `--play-look --game-cinematic` permutation on real `prop_draw_source` & `leaf_pbr_source`.
    let gc_features = ShaderFeatures {
        cinematic: true,
        cinematic_shaders: true,
        game_cinematic: true,
        taa_polish: true,
        aaa_buildings: crate::look::AAA_ALL,
        nature: crate::look::NATURE_ALL,
        ..ShaderFeatures::ALL
    };
    for (label, src) in [
        ("prop_draw_source (game_cinematic)", crate::look::with_shader_features(gc_features, prop_draw_source)),
        ("leaf_pbr_source (game_cinematic)", crate::look::with_shader_features(gc_features, leaf_pbr_source)),
    ] {
        let module = wgpu::naga::front::wgsl::parse_str(&src)
            .unwrap_or_else(|e| panic!("{label}: {}", e.emit_to_string(&src)));
        wgpu::naga::valid::Validator::new(wgpu::naga::valid::ValidationFlags::all(), wgpu::naga::valid::Capabilities::all())
            .validate(&module)
            .unwrap_or_else(|e| panic!("{label}: {}", e.emit_to_string(&src)));
    }
}

/// (lab toggle `prop_cut_prepass`) The prepass module validates, writes Metal with an invariant position,
/// and differs from the cutout module only in that attribute and its two entry points.
#[test]
fn cut_prepass_source_validates() {
    use crate::look::{ShaderFeatures, with_shader_features};
    for features in [ShaderFeatures::NONE, ShaderFeatures::ALL] {
        with_shader_features(features, || {
            let cut = prop_cutout_source_with(&pr_types_src());
            let src = cut_prepass_source(&cut);
            assert_eq!(src.replace(" @invariant", "").split("\n@fragment\nfn prop_fs_cut_depth").next().unwrap().trim_end(), cut.trim_end());
            let module = wgpu::naga::front::wgsl::parse_str(&src).unwrap_or_else(|e| panic!("{}", e.emit_to_string(&src)));
            let info = wgpu::naga::valid::Validator::new(wgpu::naga::valid::ValidationFlags::all(), wgpu::naga::valid::Capabilities::all())
                .validate(&module)
                .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&src)));
            #[cfg(target_os = "macos")]
            {
                let opts = wgpu::naga::back::msl::Options { lang_version: (2, 4), ..Default::default() };
                let (msl, _) = wgpu::naga::back::msl::write_string(&module, &info, &opts, &wgpu::naga::back::msl::PipelineOptions::default()).expect("msl");
                assert!(msl.contains("[[position, invariant]]"));
            }
            #[cfg(not(target_os = "macos"))]
            let _ = info;
        });
    }
}

/// (`--cutout-early-tests`) The prepass writes the depth of exactly what the shading keeps: the
/// cutout module discards only in the coverage functions the depth entries call, and once in
/// `pr_shade` (the meadow mat's rim, which `pr_cut_rim` repeats word for word).
#[test]
fn cut_prepass_knows_every_discard_of_the_cutout_module() {
    use crate::look::{ShaderFeatures, with_shader_features};
    let body = |src: &str, head: &str| {
        let from = src.find(head).unwrap_or_else(|| panic!("no {head}"));
        src[from..from + src[from..].find("\n}").expect("function end")].to_string()
    };
    for features in [ShaderFeatures::NONE, ShaderFeatures::ALL] {
        with_shader_features(features, || {
            let cut = prop_cutout_source_with(&pr_types_src());
            let functions = cut.split("\nfn ").skip(1);
            let discarding: std::collections::BTreeMap<&str, usize> = functions
                .filter_map(|f| {
                    let f = &f[..f.find("\n}").unwrap_or(f.len())];
                    let n = f.lines().filter(|l| l.split("//").next().unwrap().contains("discard;")).count();
                    (n > 0).then(|| (&f[..f.find('(').unwrap()], n))
                })
                .collect();
            for name in discarding.keys() {
                assert!(["pr_fade_test", "pr_cut", "pr_lsh_cut", "pr_shade"].contains(name), "the prepass does not know {name}'s discard");
            }
            assert_eq!(discarding.get("pr_shade"), Some(&1), "{discarding:?}");
            let squeeze = |s: &str| s.split_whitespace().collect::<String>();
            let rim = "let rl = length(in.local.xz) / 0.95; let lobe = pr_noise3(vec3<f32>(in.world.xz * 1.6, 2.0)) * 0.65 + pr_noise3(vec3<f32>(in.world.xz * 5.0, 4.0)) * 0.35; if (rl > 0.4 + 0.8 * lobe) { discard;";
            let shade = squeeze(&body(&cut, "fn pr_shade(").lines().map(|l| l.split("//").next().unwrap()).collect::<String>());
            let prepass = cut_prepass_source(&cut);
            assert!(shade.contains(&squeeze(rim)), "pr_shade's rim changed: pr_cut_rim must follow");
            assert!(squeeze(&body(&prepass, "fn pr_cut_rim(")).contains(&squeeze(rim)));
        });
    }
}

#[test]
fn aged_signs_and_streetscape_props_shaders_validate_on_and_off() {
    use crate::look::{
        AGED_SIGNS, CITY_GENERAL, CITY_GLASS, CITY_LANDMARK, CITY_SPECIAL, CITY_STREET,
        REAL_PAVING, STREETSCAPE_LOOK, ShaderFeatures, city_shader_source_blend,
        city_shader_source_class, city_shader_source_far, city_shader_source_probe,
        city_shader_source_wire, with_shader_features,
    };
    let validate_msl = |label: &str, src: &str| {
        let module = wgpu::naga::front::wgsl::parse_str(src)
            .unwrap_or_else(|e| panic!("{label}: {}", e.emit_to_string(src)));
        let info = wgpu::naga::valid::Validator::new(
            wgpu::naga::valid::ValidationFlags::all(),
            wgpu::naga::valid::Capabilities::all(),
        )
        .validate(&module)
        .unwrap_or_else(|e| panic!("{label}: {e:?}"));
        // wgpu builds naga's Metal writer on Apple targets only: elsewhere the WGSL is checked alone
        #[cfg(target_os = "macos")]
        {
            let opts = wgpu::naga::back::msl::Options { lang_version: (2, 4), ..Default::default() };
            wgpu::naga::back::msl::write_string(
                &module,
                &info,
                &opts,
                &wgpu::naga::back::msl::PipelineOptions::default(),
            )
            .unwrap_or_else(|e| panic!("{label} (msl): {e:?}"));
        }
        #[cfg(not(target_os = "macos"))]
        let _ = info;
    };

    // 1. Default `medium` (`ShaderFeatures::NONE`): `SF_AGED_SIGNS` and `SF_STREETSCAPE_SEAMS`
    //    are strictly false and aged-sign helpers are compiled out completely.
    with_shader_features(ShaderFeatures::NONE, || {
        let p = prop_draw_source();
        assert!(p.contains("const SF_AGED_SIGNS: bool = false;"));
        assert!(p.contains("const SF_STREETSCAPE_LOOK: bool = false;"));
        assert!(!p.contains("fn pr_aged_sign_front"), "aged-sign helpers stripped when off");
        validate_msl("props-none", &p);
        let lp = leaf_pbr_source();
        assert!(!lp.contains("fn pr_aged_sign_front"));
        validate_msl("leaf-none", &lp);
        let cg = city_shader_source_class(CITY_GENERAL);
        assert!(cg.contains("const SF_AGED_SIGNS: bool = false;"));
        assert!(cg.contains("const SF_STREETSCAPE_SEAMS: bool = false;"));
        validate_msl("city-general-none", &cg);
    });

    // 2. Standalone `--aged-signs` (without `--streetscape-look`).
    with_shader_features(ShaderFeatures { street: AGED_SIGNS, ..ShaderFeatures::NONE }, || {
        let p = prop_draw_source();
        assert!(p.contains("const SF_AGED_SIGNS: bool = true;"));
        assert!(p.contains("const SF_STREETSCAPE_LOOK: bool = false;"));
        assert!(p.contains("fn pr_aged_sign_front"));
        assert!(p.contains("fn pr_aged_sign_back"));
        assert!(p.contains("fn pr_aged_sign_post"));
        validate_msl("props-aged-standalone", &p);
        validate_msl("leaf-aged-standalone", &leaf_pbr_source());

        let cg = city_shader_source_class(CITY_GENERAL);
        assert!(cg.contains("const SF_AGED_SIGNS: bool = true;"));
        validate_msl("city-general-aged-standalone", &cg);
        for (lbl, src) in [
            ("street", city_shader_source_class(CITY_STREET)),
            ("landmark", city_shader_source_class(CITY_LANDMARK)),
            ("glass", city_shader_source_class(CITY_GLASS)),
            ("special", city_shader_source_class(CITY_SPECIAL)),
            ("far", city_shader_source_far()),
            ("wire", city_shader_source_wire()),
            ("blend", city_shader_source_blend()),
            ("probe", city_shader_source_probe()),
        ] {
            assert!(
                src.contains("const SF_AGED_SIGNS: bool = false;"),
                "{lbl} must fold SF_AGED_SIGNS = false"
            );
        }
    });

    // 3. `--streetscape --no-aged-signs` (`STREETSCAPE_LOOK` ON, `AGED_SIGNS` OFF):
    //    Embarcadero verdigris teal mast arms active in props, seam contact active in city,
    //    and aged-sign helpers stripped out completely.
    with_shader_features(
        ShaderFeatures { street_pbr: true, street: STREETSCAPE_LOOK | REAL_PAVING, ..ShaderFeatures::NONE },
        || {
            let p = prop_draw_source();
            assert!(p.contains("const SF_STREETSCAPE_LOOK: bool = true;"), "props keeps SF_STREETSCAPE_LOOK for Embarcadero teal");
            assert!(p.contains("const SF_AGED_SIGNS: bool = false;"));
            assert!(!p.contains("fn pr_aged_sign_front"));
            validate_msl("props-streetscape-no-aged", &p);
            let cg = city_shader_source_class(CITY_GENERAL);
            assert!(cg.contains("const SF_STREETSCAPE_SEAMS: bool = true;"));
            assert!(cg.contains("const SF_AGED_SIGNS: bool = false;"));
            validate_msl("city-general-streetscape-no-aged", &cg);
        },
    );

    // 4. Full `--streetscape` + `--aged-signs` (and stacked with `game_cinematic` + `ALL`).
    let full = ShaderFeatures {
        street_pbr: true,
        grime: true,
        wire_light: true,
        lamp_streaks: true,
        street: STREETSCAPE_LOOK | REAL_PAVING | AGED_SIGNS,
        ..ShaderFeatures::NONE
    };
    with_shader_features(full, || {
        let p = prop_draw_source();
        assert!(p.contains("const SF_STREETSCAPE_LOOK: bool = true;"));
        assert!(p.contains("const SF_AGED_SIGNS: bool = true;"));
        assert!(p.contains("fn pr_aged_sign_front"));
        validate_msl("props-streetscape-aged-full", &p);
        let types = pr_types_src();
        let op = prop_opaque_source_with(&types);
        assert!(op.contains("const SF_AGED_SIGNS: bool = true;"));
        assert!(op.contains("fn pr_aged_sign_front"));
        assert!(op.contains("inst.model == PR_PARKING_METER"), "opaque props shader must include SFMTA parking meter cap tinting");
        assert!(op.contains("fn prop_fs("));
        assert!(!op.contains("fn pr_cut("), "opaque module strips cutout-only pr_cut");
        assert!(!op.contains("fn prop_fs_cut("), "opaque module strips prop_fs_cut");
        validate_msl("props-opaque-aged-full", &op);
        let cu = prop_cutout_source_with(&types);
        assert!(cu.contains("const SF_AGED_SIGNS: bool = false;"), "cutout folds SF_AGED_SIGNS = false");
        assert!(cu.contains("const SF_STREETSCAPE_LOOK: bool = false;"), "cutout folds SF_STREETSCAPE_LOOK = false");
        assert!(!cu.contains("fn pr_aged_sign_front"), "cutout strips aged-sign helpers");
        assert!(!cu.contains("inst.model == PR_PARKING_METER"), "cutout strips opaque parking meter cap tinting");
        assert!(!cu.contains("fn pr_sl_vertex"), "cutout strips opaque signal-light vertex");
        assert!(!cu.contains("fn pr_lamp_glass"), "cutout strips opaque lamp glass");
        assert!(!cu.contains("fn prop_fs("), "cutout strips opaque entry point");
        assert!(cu.contains("fn pr_cut(") && cu.contains("fn prop_fs_cut("), "cutout keeps cutout entry points");
        validate_msl("props-cutout-aged-full", &cu);
        validate_msl("leaf-streetscape-aged-full", &leaf_pbr_source());
        for (lbl, cls) in [
            ("street", CITY_STREET),
            ("general", CITY_GENERAL),
            ("landmark", CITY_LANDMARK),
            ("special", CITY_SPECIAL),
        ] {
            validate_msl(&format!("city-{lbl}-streetscape-aged-full"), &city_shader_source_class(cls));
        }
    });
}

/// (`--leaf-shapes`) The survey trees' drawn leaves. With the switch the draw module parses and
/// validates with the `lsh:` blocks, props_leaf_shapes.wgsl and the kinds' table, bare and with the
/// play look's features; without it no line of them is in the module, and a blade's flutter is as before.
#[test]
fn leaf_shapes_shader_validates_and_strips_out() {
    use crate::look::ShaderFeatures;
    let off = crate::props_yards::draw_wgsl_with(false, true, true, false, None, false);
    assert!(!off.contains("pr_lsh") && !off.contains("lsh:"), "off: nothing of the drawn leaves");
    assert_eq!(off, crate::props_yards::draw_wgsl_for(false, true, true, false, None));
    let on = crate::props_yards::draw_wgsl_with(false, true, true, false, None, true);
    assert!(!on.contains("// lsh:"), "no marker is left");
    for call in ["pr_lsh_cut(in.uv, duvx, duvy, in.clip.xy, m.flags, m.layer, vm)", "pr_lsh_surface(&s, &leaf_through, n,", "fn pr_lsh_kind(f: u32) -> PrLshKind", "fn pr_lsh_draw("] {
        assert!(on.contains(call), "{call}");
    }
    // a row a kind, in eo-props' order
    let shapes = eo_props::survey_models::leaf_shapes::SHAPES;
    let at = |name: &str| on.find(&format!("; // {name}\n")).or_else(|| on.find(&format!("}} // {name}\n"))).unwrap_or_else(|| panic!("no {name} row"));
    assert!(shapes.windows(2).all(|p| at(p[0].name) < at(p[1].name)));
    assert_eq!(on.matches("case ").count() - off.matches("case ").count(), shapes.len() - 1);
    // the vertex side: a blade polygon flutters by its own cell's length
    let old = "let free = select(max(0.0, 1.0 - 2.0 * local.y), max(0.0, local.x - 0.012), blade);";
    let new = "let free = select(max(0.0, 1.0 - 2.0 * local.y), max(0.0, (fract(local.x * 16.0) - 0.04) / 0.92), blade);";
    let types = pr_types_src();
    assert!(types.contains(old) && !types.contains(new) && !types.contains("lsh:"), "off: the flutter as before");
    let instance = marker_select(crate::wgsl!("props_instance.wgsl"), "lsh", true);
    assert!(instance.contains(new) && !instance.contains(old));
    let types = types.replace(old, new);
    let play = ShaderFeatures { cinematic: true, cinematic_shaders: true, game_cinematic: true, taa_polish: true, aaa_buildings: crate::look::AAA_ALL, nature: crate::look::NATURE_ALL, ..ShaderFeatures::ALL };
    for (label, features) in [("bare", ShaderFeatures::NONE), ("play look", play)] {
        let src = crate::look::with_shader_features(features, || {
            format!("{}\n{}\n{}", crate::look::props_city_base_source(), types, signal_light_select(&crate::look::sf_select(&on)))
        });
        let module = wgpu::naga::front::wgsl::parse_str(&src).unwrap_or_else(|e| panic!("{label}: {}", e.emit_to_string(&src)));
        wgpu::naga::valid::Validator::new(wgpu::naga::valid::ValidationFlags::all(), wgpu::naga::valid::Capabilities::all())
            .validate(&module)
            .unwrap_or_else(|e| panic!("{label}: {}", e.emit_to_string(&src)));
    }
}

/// (`--leaf-light`) A survey tree's leaves lit by their place in the crown. Off, the draw module is
/// the file's lines without the `ll:` blocks; on, it holds props_leaf_lit.wgsl, reads no texture the
/// leaf did not read before, discards nothing of its own, and validates bare and in the play look.
#[test]
fn leaf_light_shader_validates_and_strips_out() {
    use crate::look::ShaderFeatures;
    let file = crate::wgsl!("props_draw.wgsl");
    let base = crate::props_yards::draw_wgsl_with(false, true, true, false, None, true);
    assert!(!base.contains("pr_ll_") && !base.contains("leaf_seen") && !base.contains("// ll:"), "off: nothing of it");
    let on = marker_select(&marker_select(file, "lsh", true), "op", true);
    let off = crate::props_yards::leaf_light_select(&on, false);
    let on = crate::props_yards::leaf_light_select(&on, true);
    assert!(!on.contains("// ll:") && !off.contains("// ll:"), "no marker is left");
    let gone: Vec<&str> = off.lines().filter(|l| !on.contains(*l)).collect();
    assert_eq!(gone.len(), 2, "only two lines are replaced: {gone:?}");
    // (`--crown-form`) the same module with the crown's shaping in it must build too
    let shaped = crate::crown_form::formed_for_test(&on);
    let lit = crate::wgsl!("props_leaf_lit.wgsl");
    assert!(!lit.contains("discard") && !lit.contains("atomic") && !lit.contains("textureSample"));
    let types = pr_types_src();
    let play = ShaderFeatures { cinematic: true, cinematic_shaders: true, game_cinematic: true, taa_polish: true, aaa_buildings: crate::look::AAA_ALL, nature: crate::look::NATURE_ALL, ..ShaderFeatures::ALL };
    let on = {
        // the whole module as `draw_wgsl_with` puts it together, its switches' blocks in or out
        let whole = crate::props_leaf_vein::select(&on);
        let whole = marker_select(&marker_select(&marker_select(&whole, "yd", false), "cr", false), "cl", false);
        format!("{whole}\n{}", crate::props_yards::leaf_shapes_wgsl())
    };
    let shaped = {
        let whole = crate::props_leaf_vein::select(&shaped);
        let whole = marker_select(&marker_select(&marker_select(&whole, "yd", false), "cr", false), "cl", false);
        format!("{whole}\n{}", crate::props_yards::leaf_shapes_wgsl())
    };
    assert_ne!(shaped, on);
    for (label, features, on) in [("bare", ShaderFeatures::NONE, &on), ("play look", play, &on), ("crown form", play, &shaped)] {
        let src = crate::look::with_shader_features(features, || {
            format!("{}\n{}\n{}", crate::look::props_city_base_source(), types, signal_light_select(&crate::look::sf_select(on)))
        });
        assert!(src.contains("return pr_leaf_lit(in, s, m, n, v, leaf_through, dpx, dpy);"));
        // a drawn leaf has its own tilt; any other card's highlight is spread by its leaves' tilts
        assert!(src.contains("pr_ll_printed = pr_lsh.x <= 0.0;") && src.contains("ll_spread(min(s0.rough, m.params.x), LL_CARD_SPREAD)"));
        let module = wgpu::naga::front::wgsl::parse_str(&src).unwrap_or_else(|e| panic!("{label}: {}", e.emit_to_string(&src)));
        wgpu::naga::valid::Validator::new(wgpu::naga::valid::ValidationFlags::all(), wgpu::naga::valid::Capabilities::all())
            .validate(&module)
            .unwrap_or_else(|e| panic!("{label}: {}", e.emit_to_string(&src)));
    }
}

/// (`--leaf-shapes`) The GPU's own compiler builds every prop pipeline with the drawn leaves in
/// `prop-cutout`, which stands at Apple Metal's compiler limit, with the play look's cinematic
/// and nature sets on top of the full set. Its own process: the survey switches are global.
#[test]
fn leaf_shapes_prop_pipelines_build_on_the_gpu() {
    const KEY: &str = "EO_TEST_LEAF_SHAPES_GPU";
    if std::env::var_os(KEY).is_none() {
        let out = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", "props::leaf_shapes_prop_pipelines_build_on_the_gpu", "--nocapture", "--test-threads=1"])
            .env(KEY, "1")
            .output()
            .unwrap();
        let log = format!("{}{}", String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr));
        assert!(out.status.success(), "{log}");
        for line in log.lines().filter(|l| l.starts_with("leaf shapes gpu:")) {
            eprintln!("{line}");
        }
        return;
    }
    use crate::look::ShaderFeatures;
    use crate::scene::{GpuObject, ObjectKind, Vertex};
    let opts = crate::GpuOptions::default();
    let Ok(ctx) = crate::GpuContext::new(crate::GpuContext::create_instance(&opts), None, opts) else {
        eprintln!("leaf shapes gpu: no adapter, nothing built");
        return;
    };
    let play = ShaderFeatures { cinematic: true, cinematic_shaders: true, game_cinematic: true, taa_polish: true, aaa_buildings: crate::look::AAA_ALL, nature: crate::look::NATURE_ALL, ..ShaderFeatures::ALL };
    crate::look::set_shader_features(play);
    let (mut v, mut i) = (vec![], vec![]);
    for k in 0..8 {
        let p = [if k & 1 != 0 { 20.0 } else { -20.0 }, if k & 2 != 0 { 0.0 } else { -1.0 }, if k & 4 != 0 { 20.0 } else { -20.0 }];
        v.push(Vertex { pos: p, normal: 0, color: 0xff80_8080 });
    }
    for f in [[0, 1, 3, 2], [4, 6, 7, 5], [0, 4, 5, 1], [2, 3, 7, 6], [0, 2, 6, 4], [1, 5, 7, 3]] {
        i.extend_from_slice(&[f[0], f[1], f[2], f[0], f[2], f[3]]);
    }
    let o = [GpuObject::new(ObjectKind::Terrain, [-20.0, -1.0, -20.0], [20.0, 0.0, 20.0], 0, 36, 0)];
    let r = crate::Renderer::from_parts(&ctx, &v, &i, &o, wgpu::TextureFormat::Rgba8UnormSrgb, 1).unwrap();
    let paths = eo_data::DataPaths::discover().expect("repo data");
    let js = eo_props::JsProps::load().unwrap();
    let lens = eo_data::CaStandards::load(&paths).unwrap().metric_key("signal-lens-size", "circularNewFaces").unwrap();
    let lib = PropLibrary::cook(&paths.repo_root, &js, lens).unwrap();
    // the tree switches as eo-app sets them (`--photoreal-trees --tree-impostors --natural-leaves
    // --leaf-geometry --botanical-box --box-growth`), after the cook: the pipelines read them,
    // the library above (the stock props) does not need them
    eo_props::survey_models::configure(true, true);
    eo_props::survey_models::set_natural_leaves(true);
    eo_props::survey_models::set_leaf_geometry(true);
    eo_props::survey_models::set_botanical_box(true);
    eo_props::survey_models::set_box_growth(true);
    // on first (the one in question), then off: the same build without the leaves;
    // also verify full `--play-look --aged-signs --streetscape-look --photoreal --photo-tonemap`
    // builds prop-opaque, prop-cutout, and prop-cutout-fade on Apple Metal with zero XPC errors.
    let play_aged = ShaderFeatures {
        street_pbr: true,
        street: crate::look::AGED_SIGNS | crate::look::STREETSCAPE_LOOK | crate::look::REAL_PAVING,
        photoreal: true,
        photo_tonemap: true,
        source_lighting: true,
        surface_lighting: true,
        continuous_surfaces: true,
        global_patina: true,
        ms_ggx: true,
        ..play
    };
    for (label, features, on, aged, relief) in [
        ("leaf-on-aged-on", play_aged, true, true, false),
        ("leaf-relief-aged-on", play_aged, true, true, true),
        ("leaf-on", play, true, false, false),
        ("leaf-off", play, false, false, false),
    ] {
        crate::look::set_shader_features(features);
        set_aged_signs(aged);
        eo_props::survey_models::leaf_shapes::set(on);
        eo_props::survey_models::leaf_relief::set(relief);
        assert_eq!(prop_draw_source().contains("fn pr_lr_surface("), relief);
        assert_eq!(eo_props::survey_models::leaf_shapes::enabled(), on);
        assert_eq!(prop_draw_source().contains("fn pr_lsh_draw("), on);
        let internal = ctx.device.push_error_scope(wgpu::ErrorFilter::Internal);
        let validation = ctx.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let t = std::time::Instant::now();
        let built = PropsGpu::new(&r.props_init(&ctx), &lib);
        ctx.device.poll(wgpu::PollType::wait_indefinitely()).ok();
        let errors = [pollster::block_on(validation.pop()), pollster::block_on(internal.pop())];
        eprintln!("leaf shapes gpu: {label} (leaf={on}, aged={aged}): every prop pipeline built in {:.1} s", t.elapsed().as_secs_f64());
        assert!(built.is_ok(), "{label}: {:?}", built.err());
        for e in errors.into_iter().flatten() {
            panic!("{label}: GPU error building the prop pipelines: {e}");
        }
    }
    set_aged_signs(false);
    eo_props::survey_models::leaf_shapes::set(false);
}

/// (`--play-look` + `--radiance-cache`) Regression test: every prop pipeline (`prop-opaque`,
/// `prop-cutout`, `prop-opaque-fade`, `prop-cutout-fade`, `prop-leaf-pbr`, `prop-leaf-fall`)
/// must compile cleanly on the real GPU (including Apple Metal `AGXMetalG17X` under parallel
/// `pipeline_threads::defer`) with the full `--play-look` switch set (`--yard-detail`,
/// `--tree-crowns`, `--leaf-shapes`, `--foliage-photoreal`, `--screen-gi`, `--photoreal`,
/// `--radiance-cache`). Runs in its own process because prop switches are process-global.
#[test]
fn play_look_prop_pipelines_build_on_the_gpu() {
    const KEY: &str = "EO_TEST_PLAY_LOOK_PROPS_GPU";
    if std::env::var_os(KEY).is_none() {
        let out = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", "props::play_look_prop_pipelines_build_on_the_gpu", "--nocapture", "--test-threads=1"])
            .env(KEY, "1")
            .output()
            .unwrap();
        let log = format!("{}{}", String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr));
        assert!(out.status.success(), "{log}");
        for line in log.lines().filter(|l| l.starts_with("play-look props gpu:")) {
            eprintln!("{line}");
        }
        return;
    }
    use crate::look::ShaderFeatures;
    use crate::scene::{GpuObject, ObjectKind, Vertex};
    let opts = crate::GpuOptions::default();
    let Ok(ctx) = crate::GpuContext::new(crate::GpuContext::create_instance(&opts), None, opts) else {
        eprintln!("play-look props gpu: no adapter, nothing built");
        return;
    };
    crate::pipeline_threads::set_pipeline_threads(true);
    set_leaf_fall(true);
    eo_props::yards::set_enabled(true);
    eo_props::eztree::crown::set_tree_crowns_enabled(true);
    eo_props::underpass::set_enabled(true);
    crate::props_lib2::set_foliage_photoreal(true);
    eo_props::survey_models::configure(true, true);
    eo_props::survey_models::set_natural_leaves(true);
    eo_props::survey_models::set_leaf_geometry(true);
    eo_props::survey_models::set_botanical_box(true);
    eo_props::survey_models::set_box_growth(true);
    eo_props::survey_models::leaf_shapes::set(true);
    let (mut v, mut i) = (vec![], vec![]);
    for k in 0..8 {
        let p = [if k & 1 != 0 { 20.0 } else { -20.0 }, if k & 2 != 0 { 0.0 } else { -1.0 }, if k & 4 != 0 { 20.0 } else { -20.0 }];
        v.push(Vertex { pos: p, normal: 0, color: 0xff80_8080 });
    }
    for f in [[0, 1, 3, 2], [4, 6, 7, 5], [0, 4, 5, 1], [2, 3, 7, 6], [0, 2, 6, 4], [1, 5, 7, 3]] {
        i.extend_from_slice(&[f[0], f[1], f[2], f[0], f[2], f[3]]);
    }
    let o = [GpuObject::new(ObjectKind::Terrain, [-20.0, -1.0, -20.0], [20.0, 0.0, 20.0], 0, 36, 0)];
    let paths = eo_data::DataPaths::discover().expect("repo data");
    let js = eo_props::JsProps::load().unwrap();
    let lens = eo_data::CaStandards::load(&paths).unwrap().metric_key("signal-lens-size", "circularNewFaces").unwrap();
    let lib = PropLibrary::cook(&paths.repo_root, &js, lens).unwrap();

    let play_look = ShaderFeatures {
        cinematic: true,
        cinematic_shaders: true,
        game_cinematic: true,
        taa_polish: true,
        photoreal: true,
        photo_tonemap: true,
        night_light: true,
        station_patina: true,
        interior_volumes: true,
        street_pbr: true,
        street: crate::look::STREETSCAPE_LOOK | crate::look::ROAD_WEAR | crate::look::PAVEMENT_AGE | crate::look::AGED_SIGNS,
        aaa_buildings: crate::look::AAA_ALL,
        nature: crate::look::NATURE_ALL,
        ..ShaderFeatures::ALL
    };
    let play_look_rc = ShaderFeatures {
        radiance_cache: true,
        global_gi: true,
        hybrid_reflect: true,
        ..play_look
    };
    // Both prop variants need vertex access to binding 2 and the same shore
    // texture layout as the material shader at binding 30.
    crate::look::set_shader_features(ShaderFeatures {
        nature: crate::look::NATURE_PROP_FAR,
        physical_materials: play_look.physical_materials,
        ..ShaderFeatures::NONE
    });
    let r = crate::Renderer::from_parts(&ctx, &v, &i, &o, wgpu::TextureFormat::Rgba8UnormSrgb, 1).unwrap();
    let init = r.props_init(&ctx);
    for (label, features) in [("play-look", play_look), ("play-look+radiance-cache", play_look_rc)] {
        crate::look::set_shader_features(features);
        let base = crate::look::props_city_base_source();
        for dead in [
            "SF_AAA_BUILDINGS",
            "SF_STATION_PATINA",
            "SF_GLOBAL_GI",
            "SF_HYBRID_REFLECT",
            "SF_RADIANCE_CACHE",
            "SF_ENCLOSED_LIGHT",
            "SF_FAR_CITY",
        ] {
            assert!(
                base.contains(&format!("const {dead}: bool = false;")),
                "{label}: props_city_base_source must fold {dead} = false"
            );
        }
        let t = std::time::Instant::now();
        let built = crate::pipeline_threads::defer(|| PropsGpu::new(&init, &lib));
        ctx.device.poll(wgpu::PollType::wait_indefinitely()).ok();
        eprintln!("play-look props gpu: {label}: built in {:.1} s", t.elapsed().as_secs_f64());
        assert!(built.is_ok(), "{label}: {:?}", built.err());
    }
}

/// (`--leaf-pbr`) the leaf pipeline's module parses and validates with each nature and detail
/// combination the colour module is tested with, and the routed cull too.
#[test]
fn leaf_pbr_shaders_validate() {
    use crate::look::{ShaderFeatures, AAA_DETAIL, NATURE_CROWN, NATURE_FOLIAGE, NATURE_LEAF_SHADE, NATURE_PROP_FAR};
    let validate = |label: &str, source: &str| {
        let module = wgpu::naga::front::wgsl::parse_str(source).unwrap_or_else(|e| panic!("{label}: {}", e.emit_to_string(source)));
        wgpu::naga::valid::Validator::new(wgpu::naga::valid::ValidationFlags::all(), wgpu::naga::valid::Capabilities::all())
            .validate(&module)
            .unwrap_or_else(|e| panic!("{label}: {}", e.emit_to_string(source)));
    };
    for nature in [0, NATURE_FOLIAGE | NATURE_PROP_FAR, NATURE_CROWN | NATURE_LEAF_SHADE | NATURE_FOLIAGE] {
        for aaa_buildings in [0, AAA_DETAIL] {
            let features = ShaderFeatures { nature, aaa_buildings, ..ShaderFeatures::NONE };
            let source = crate::look::with_shader_features(features, leaf_pbr_source);
            validate(&format!("leaf pbr nature={nature} detail={aaa_buildings}"), &source);
            for e in ["prop_fs_leaf_pbr", "prop_fs_leaf_pbr_fade", "prop_fs_leaf_pbr_ids", "prop_fs_leaf_pbr_fade_ids"] {
                assert!(source.contains(&format!("fn {e}(")), "{e}");
            }
        }
    }
    let plain = |lp: Option<u32>, ti: bool| format!("{}\n{}\nfn pr_occluded(mn: vec3<f32>, mx: vec3<f32>) -> bool {{ return false; }}\n", pr_types_src(), cull_source(lp, ti));
    validate("cull routed", &plain(Some(700), false));
    validate("cull", &plain(None, false));
    validate("cull (tree impostors)", &plain(None, true));
    validate("cull routed (tree impostors)", &plain(Some(700), true));
}

/// (`--breakaway-props`) the poses of loose props are in the shaders with the switch alone: on, the
/// text is the off one with the `lo:` blocks added, and it validates drawn, shadowed and culled.
#[test]
fn loose_props_are_in_the_shaders_with_their_switch_alone() {
    let types = |loose: bool| pr_types_src_from(PrTypesFacts { loose, ..pr_types_facts(None) });
    let cull = |loose: bool| cull_source_with(Some(700), true, loose);
    for (file, off, on) in [(crate::wgsl!("props_types.wgsl"), types(false), types(true)), (crate::wgsl!("props_cull.wgsl"), cull(false), cull(true))] {
        assert!(!off.contains("pr_loose") && !off.contains("// lo:") && !on.contains("// lo:"));
        let mut inside = false;
        let blocks: Vec<&str> = file.lines().filter(|l| {
            let l = l.trim();
            inside = (inside || l == "// lo:on+") && l != "// lo:end";
            inside && l != "// lo:on+"
        }).collect();
        let (mut left, mut added) = (off.lines().peekable(), vec![]);
        for l in on.lines() {
            if left.peek() == Some(&l) { left.next(); } else { added.push(l); }
        }
        assert!(left.next().is_none(), "nothing of the off text is lost");
        assert_eq!(added.len(), blocks.len(), "and only the blocks are new");
    }
    let validate = crate::cache_visibility_test::validate;
    validate(&prop_draw_source_with(&types(true)));
    validate(&format!("{}\n{}", types(true), crate::wgsl!("props_shadow.wgsl")));
    validate(&format!("{}\n{}\nfn pr_occluded(mn: vec3<f32>, mx: vec3<f32>) -> bool {{ return false; }}\n", types(true), cull(true)));
}

/// (`--leaf-fall`) the falling leaves' module parses and validates with the colour module's
/// feature sets, its entry points there, and the leaf pipeline's own module is untouched by it.
#[test]
fn leaf_fall_shaders_validate() {
    use crate::look::{ShaderFeatures, AAA_DETAIL, NATURE_CROWN, NATURE_FOLIAGE, NATURE_LEAF_SHADE, NATURE_PROP_FAR};
    for nature in [0, NATURE_FOLIAGE | NATURE_PROP_FAR, NATURE_CROWN | NATURE_LEAF_SHADE | NATURE_FOLIAGE] {
        for aaa_buildings in [0, AAA_DETAIL] {
            let features = ShaderFeatures { nature, aaa_buildings, ..ShaderFeatures::NONE };
            let source = crate::look::with_shader_features(features, leaf_fall_source);
            let module = wgpu::naga::front::wgsl::parse_str(&source).unwrap_or_else(|e| panic!("leaf fall nature={nature}: {}", e.emit_to_string(&source)));
            wgpu::naga::valid::Validator::new(wgpu::naga::valid::ValidationFlags::all(), wgpu::naga::valid::Capabilities::all())
                .validate(&module)
                .unwrap_or_else(|e| panic!("leaf fall nature={nature} detail={aaa_buildings}: {}", e.emit_to_string(&source)));
            for e in ["lf_vs", "lf_fs", "lf_fs_ids"] {
                assert!(source.contains(&format!("fn {e}(")), "{e}");
            }
            let leaf = crate::look::with_shader_features(features, leaf_pbr_source);
            assert!(!leaf.contains("lf_vs") && !leaf.contains("LfTrees"), "the leaf pipeline's module as before");
        }
    }
}

// Mirror the High, single-sample play look with Lumen and compact sun
// receivers. Only city draws bind VT. Props consume the forward GI feed
// and retain their own material bindings. Use the production descriptor
// with inferred layouts to avoid building the rest of the city in this test.
#[cfg(target_os = "macos")]
#[test]
fn leaf_fall_high_compact_receivers_compile_on_metal() {
    crate::cache_visibility_test::high_receiver_pipeline("prop-leaf-fall", |d| {
        leaf_fall_pipeline(d, None, 1, false)
    });
}

/// (the vegetation programme's shader seams) `--leaf-diag`: off, the leaf module is the file's
/// with the `ld:on+` blocks left out (no `LP_DIAG`); each mode 1-5 parses and validates with the
/// colour module's feature sets. `--legacy-leaf-hue`: every props module gets one leaf chroma,
/// the same value either way on the base; the instance transform (props_instance.wgsl) is in
/// every module that composes the types, once.
#[test]
fn the_vegetation_seams_compose_and_validate() {
    use crate::look::{ShaderFeatures, AAA_DETAIL, NATURE_CROWN, NATURE_FOLIAGE, NATURE_LEAF_SHADE, NATURE_PROP_FAR};
    let validate = |label: &str, source: &str| {
        let module = wgpu::naga::front::wgsl::parse_str(source).unwrap_or_else(|e| panic!("{label}: {}", e.emit_to_string(source)));
        wgpu::naga::valid::Validator::new(wgpu::naga::valid::ValidationFlags::all(), wgpu::naga::valid::Capabilities::all())
            .validate(&module)
            .unwrap_or_else(|e| panic!("{label}: {}", e.emit_to_string(source)));
    };
    let off = leaf_pbr_source_for(0);
    assert!(!off.contains("LP_DIAG") && !off.contains("// ld:"), "off: no debug path");
    assert_eq!(marker_select(crate::wgsl!("props_leaf_pbr.wgsl"), "ld", false).lines().filter(|l| l.contains("LP_DIAG")).count(), 0);
    for nature in [0, NATURE_CROWN | NATURE_LEAF_SHADE | NATURE_FOLIAGE | NATURE_PROP_FAR] {
        for aaa_buildings in [0, AAA_DETAIL] {
            let features = ShaderFeatures { nature, aaa_buildings, ..ShaderFeatures::NONE };
            for diag in 1..=LEAF_DIAG_MODES {
                let src = crate::look::with_shader_features(features, || leaf_pbr_source_for(diag));
                assert!(src.contains(&format!("const LP_DIAG: u32 = {diag}u;")) && !src.contains("// ld:"));
                validate(&format!("leaf diag {diag} nature={nature} detail={aaa_buildings}"), &src);
            }
        }
    }
    let (off_llh, on_llh) = (leaf_legacy_wgsl(false), leaf_legacy_wgsl(true));
    for t in [&off_llh, &on_llh] {
        assert_eq!(t.matches("const PR_LEAF_CHROMA").count(), 1, "one chroma");
        assert!(!t.contains("// llh:"));
    }
    let value = |t: &str| t.lines().find(|l| l.contains("const PR_LEAF_CHROMA")).unwrap().to_string();
    assert_eq!(value(&off_llh), value(&on_llh), "the base's --legacy-leaf-hue block holds the same chroma");
    let types = pr_types_src();
    for f in ["fn pr_local(", "fn pr_local_dir(", "fn pr_world(", "fn pr_world_leaf(", "const PR_LEAF_CHROMA"] {
        assert_eq!(types.matches(f).count(), 1, "{f} once in the composed types");
    }
    assert!(!crate::wgsl!("props_types.wgsl").contains("fn pr_world("), "the instance transform lives in props_instance.wgsl");
    assert!(crate::wgsl!("props_draw.wgsl").contains("fn pr_vs_core(") && crate::wgsl!("props_draw.wgsl").contains("return pr_vs_core(pos, normal, uv, color, material, sway, ii);"));
    assert!(crate::wgsl!("props_draw.wgsl").contains("if (SF_LUMINAIRES && color.a < 0.9 && !is_leaf) {"), "the luminaire glass test leaves the leaves' card ids alone");
}

#[test]
fn park_botanical_shader_flags_and_validation() {
    use crate::look::{ShaderFeatures, AAA_DETAIL, NATURE_CROWN, NATURE_FOLIAGE, NATURE_LEAF_SHADE, NATURE_PROP_FAR};
    let flag = crate::props_lib::P_PARK_BOTANICAL;
    assert!(crate::wgsl!("props_draw.wgsl").contains(&format!("const PR_PARK_BOT: u32 = {flag}u;")));
    assert!(crate::wgsl!("props_shadow.wgsl").contains(&format!("const PR_S_PARK_BOT: u32 = {flag}u;")));
    let validate = |label: &str, source: &str| {
        let module = wgpu::naga::front::wgsl::parse_str(source).unwrap_or_else(|e| panic!("{label}: {}", e.emit_to_string(source)));
        wgpu::naga::valid::Validator::new(wgpu::naga::valid::ValidationFlags::all(), wgpu::naga::valid::Capabilities::all())
            .validate(&module)
            .unwrap_or_else(|e| panic!("{label}: {}", e.emit_to_string(source)));
    };
    let shadow_src = format!("{}\n{}", pr_types_src(), crate::wgsl!("props_shadow.wgsl"));
    validate("props_shadow.wgsl", &shadow_src);
    for nature in [0, NATURE_CROWN | NATURE_LEAF_SHADE | NATURE_FOLIAGE | NATURE_PROP_FAR] {
        for aaa_buildings in [0, AAA_DETAIL] {
            let features = ShaderFeatures { nature, aaa_buildings, ..ShaderFeatures::NONE };
            let src = crate::look::with_shader_features(features, prop_draw_source);
            validate(&format!("props_draw nature={nature} detail={aaa_buildings}"), &src);
        }
    }
}

/// A placed plant's two `variant` bits are the shaders': the wind (colour, shadow and
/// velocity) and the rain stop at a sheltered one, and the impostor's camera end at a whole one.
#[test]
fn a_placed_plants_variant_bits_reach_the_shaders() {
    let types = crate::wgsl!("props_types.wgsl");
    assert!(types.contains(&format!("const PR_SHELTERED_BIT: u32 = {VARIANT_SHELTERED:#x}u;")));
    assert!(types.contains(&format!("const PR_WHOLE_BIT: u32 = {VARIANT_WHOLE:#x}u;")));
    for (file, n) in [(types, 2), (crate::wgsl!("props_velocity.wgsl"), 2), (crate::wgsl!("props_draw.wgsl"), 3)] {
        assert_eq!(file.matches("& PR_SHELTERED_BIT)").count(), n);
    }
    assert!(cull_source(None, true).contains("(inst.variant & PR_WHOLE_BIT) != 0u"));
    // (nor does the vegetation's thinning grow it past its given size)
    let scale = types.split("fn pr_veg_scale").nth(1).and_then(|t| t.split("fn pr_verge").next()).expect("pr_veg_scale");
    let whole = scale.find("(i.variant & PR_WHOLE_BIT) != 0u").expect("a placed plant is not thinned");
    assert!(whole < scale.find("pr_veg_thin(i.model)").expect("the thinning"));
    assert!(!cull_source(None, false).contains("PR_WHOLE_BIT"));
}

/// (`--leaf-pbr` off) the cull's text is the file's with the routing's blocks left out, the
/// markers dropped and nothing added; the colour module has no leaf pipeline in it.
#[test]
fn leaf_pbr_off_leaves_the_shaders_as_they_were() {
    let off = cull_source(None, false);
    assert!(!off.contains("PR_LP") && !off.contains("lp:") && !off.contains("pr_lp_view"));
    // the shared projection the cull begins with (`cull_source_with`), then the file
    let (projection, _) = crate::wgsl!("cluster_geometry/nanite_pages/lod.wgsl").split_once("fn evaluate_lod(").unwrap();
    let file = format!("{projection}\n{}", marker_select(crate::wgsl!("props_cull.wgsl"), "ti", false));
    let unmarked: String = file.lines().filter(|l| !l.contains("lp:")).map(|l| format!("{l}\n")).collect();
    // every line of the off text is the file's own, in order (the routed blocks only taken out)
    let mut it = unmarked.lines();
    for line in off.lines() {
        assert!(it.any(|u| u == line), "the off cull has a line the file has not: {line}");
    }
    assert!(marker_select("a\nb\n", "lp", false) == "a\nb\n" && marker_select("a\nb\n", "lp", true) == "a\nb\n");
    assert!(!prop_draw_source().contains("pr_leaf_pbr"), "the props colour module stays as it was");
    let on = cull_source(Some(9), false);
    assert!(on.contains("const PR_LP_FIRST: u32 = 9u;"));
}

// ---- the vegetation programme's switches (eo-app; V0: carried, inert) ----
//
// The wave-1 switches that reach the renderer, as bits (`set_veg_bits`, before the props
// modules are built): each package's code reads its own bit when it lands; in the base every
// bit but `VEG_LEGACY_LEAF_HUE` changes nothing, and that one selects props_leaf_legacy.wgsl's
// `llh:on+` block, which holds the base's constant. `--leaf-diag <mode>` (`set_leaf_diag`) is
// the leaf pipeline's debug path (props_leaf_pbr.wgsl `ld:` blocks), compiled out at 0.

/// (`--leaf-decorrelate`, W1-LEAF) the leaf coverage's threshold seeded per card.
pub const VEG_LEAF_DECORRELATE: u32 = 1;
/// (`--leaf-near-casters`, W1-LEAF) the arbor near forms cast in cascade 0.
pub const VEG_LEAF_NEAR_CASTERS: u32 = 1 << 1;
/// (`--leaf-shadow-hash`, W1-LEAF) hashed alpha in the leaves' shadow pass.
pub const VEG_LEAF_SHADOW_HASH: u32 = 1 << 2;
/// (`--leaf-crown-terms`, W1-LEAF) the crown-scale terms on the crown's normal.
pub const VEG_LEAF_CROWN_TERMS: u32 = 1 << 3;
/// (`--legacy-leaf-hue`, W1-HUE) the legacy leaves' chroma (props_leaf_legacy.wgsl `llh:on+`).
pub const VEG_LEGACY_LEAF_HUE: u32 = 1 << 4;
/// (`--basin-contact`, W1-TRUNK) the basin's contact ring at the trunk.
pub const VEG_BASIN_CONTACT: u32 = 1 << 5;
/// (`--leaf-cards2`, W1-CARDS) the cards v2's layers and leaf materials.
pub const VEG_LEAF_CARDS2: u32 = 1 << 6;
/// (`--tree-variety`, W1-VARIETY) the street trees' instance words decoded (the mirror).
pub const VEG_TREE_VARIETY: u32 = 1 << 7;
/// Every bit.
pub const VEG_ALL: u32 = (1 << 8) - 1;

static VEG_BITS: AtomicU32 = AtomicU32::new(0);
static LEAF_DIAG: AtomicU32 = AtomicU32::new(0);
/// `--leaf-diag`'s modes (props_leaf_pbr.wgsl): 0 off, 1 no cuticle reflection, 2 no light
/// through the leaf, 3 diffuse only, 4 a neutral grey leaf, 5 the card's flat colour.
pub const LEAF_DIAG_MODES: u32 = 5;

/// Set before the props modules are built (eo-app, from the programme's switches).
pub fn set_veg_bits(bits: u32) {
    VEG_BITS.store(bits & VEG_ALL, Ordering::Relaxed);
}

pub fn veg_bits() -> u32 {
    VEG_BITS.load(Ordering::Relaxed)
}

/// (`--leaf-diag <mode>`) Set before the props modules are built; a mode past
/// `LEAF_DIAG_MODES` is off.
pub fn set_leaf_diag(mode: u32) {
    LEAF_DIAG.store(if mode <= LEAF_DIAG_MODES { mode } else { 0 }, Ordering::Relaxed);
}

pub fn leaf_diag() -> u32 {
    LEAF_DIAG.load(Ordering::Relaxed)
}

static LEAF_FALL: AtomicBool = AtomicBool::new(false);

/// (`--leaf-fall`, off by default) Leaves falling now and then from the street trees near the
/// camera (props_leaf_fall.wgsl). Set before the props modules are built (eo-app); off, no
/// pipeline, buffer or draw is made and the frame is as before.
pub fn set_leaf_fall(on: bool) {
    LEAF_FALL.store(on, Ordering::Relaxed);
}

pub fn leaf_fall() -> bool {
    LEAF_FALL.load(Ordering::Relaxed)
}

/// (`--leaf-fall`) The trees the falling leaves come from (props_leaf_fall.wgsl `LfTrees`): at
/// most this many, the nearest the camera.
pub const FALL_TREES: usize = 64;
/// (`--leaf-fall`) The leaves' slots: each carries at most one leaf a cycle (14-26 s), drawing
/// its tree the nearer the likelier (props_leaf_fall.wgsl), so the nearest tree can shed up to
/// about 12 leaves a second and the 64th about 0.8 (at 1,024 drawn evenly, every tree was held
/// to 0.8: a plane's autumn fall, and the tree in view, shed at that).
pub const FALL_SLOTS: u32 = 2048;

/// (`--leaf-fall`) One tree the leaves fall from (props_leaf_fall.wgsl `LfTree`, 48 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable, PartialEq)]
pub struct FallTree {
    /// The trunk's foot (m).
    pub pos: [f32; 3],
    /// The tree's height (m).
    pub height: f32,
    /// The crown's radius (m).
    pub crown_r: f32,
    /// The ground's gradient along x and z (m/m), where its leaves land.
    pub grad: [f32; 2],
    /// The leaves it sheds a second.
    pub rate: f32,
    /// Its kind (props_leaf_fall.wgsl `LF_KIND_*`: its leaves' shape, size and colours).
    pub kind: f32,
    /// Its tint jitter (-1..1).
    pub tint: f32,
    pub pad: [f32; 2],
}
const _: () = assert!(std::mem::size_of::<FallTree>() == 48);

/// (`--leaf-fall`) The falling leaves' pipeline, its trees' buffer and how many are listed.
struct LeafFall {
    pipe: wgpu::RenderPipeline,
    buf: wgpu::Buffer,
    bg: wgpu::BindGroup,
    trees: AtomicU32,
}

/// Lazily built dynamic motion-vector pipelines for wind-animated props, arbor leaves, and falling leaves.
struct PropVel {
    prev_buf: wgpu::Buffer,
    prev_bg: wgpu::BindGroup,
    opaque: wgpu::RenderPipeline,
    cutout: wgpu::RenderPipeline,
    opaque_fade: wgpu::RenderPipeline,
    cutout_fade: wgpu::RenderPipeline,
    leaf_pbr: Option<(wgpu::RenderPipeline, wgpu::RenderPipeline)>,
    leaf_fall: Option<(wgpu::RenderPipeline, wgpu::BindGroup)>,
}

/// Falling leaves draw only in the camera pass. PrFrame always writes zero
/// for the probe flag and probe weight, and Near uses the same tent filter
/// with a precomputed key. Keep this specialization local to falling leaves.
pub(crate) fn leaf_fall_source() -> String {
    let lighting = leaf_pbr_source_for(0)
        .replacen("const LK_SUN_PRE: bool = false;", "const LK_SUN_PRE: bool = true;", 1)
        .replace("frame.copy_step.z", "(0.0)")
        .replace("frame.probe_info.w", "(0.0)");
    format!("{lighting}\n{}", crate::wgsl!("props_leaf_fall.wgsl"))
}

fn leaf_fall_pipeline(
    d: &wgpu::Device,
    layout: Option<&wgpu::PipelineLayout>,
    sample_count: u32,
    debug_ids: bool,
) -> wgpu::RenderPipeline {
    let module = crate::pipeline_threads::module(d, Some("props_leaf_fall.wgsl"), &leaf_fall_source());
    let color = wgpu::ColorTargetState { format: crate::look::HDR_FORMAT, blend: None, write_mask: wgpu::ColorWrites::ALL };
    let ids = wgpu::ColorTargetState { format: IDS_FORMAT, blend: None, write_mask: wgpu::ColorWrites::ALL };
    let targets_ids = [Some(color.clone()), Some(ids)];
    let targets = [Some(color)];
    d.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("prop-leaf-fall"),
        layout,
        vertex: wgpu::VertexState { module: &module, entry_point: Some("lf_vs"), compilation_options: Default::default(), buffers: &[] },
        primitive: wgpu::PrimitiveState { topology: wgpu::PrimitiveTopology::TriangleList, cull_mode: None, ..Default::default() },
        depth_stencil: Some(wgpu::DepthStencilState {
            format: DEPTH_FORMAT,
            depth_write_enabled: Some(true),
            depth_compare: Some(wgpu::CompareFunction::Greater),
            stencil: Default::default(),
            bias: Default::default(),
        }),
        multisample: wgpu::MultisampleState { count: sample_count, ..Default::default() },
        fragment: Some(wgpu::FragmentState {
            module: &module,
            entry_point: Some(if debug_ids { "lf_fs_ids" } else { "lf_fs" }),
            compilation_options: Default::default(),
            targets: if debug_ids { &targets_ids } else { &targets },
        }),
        multiview_mask: None,
        cache: None,
    })
}

/// props_leaf_legacy.wgsl with its `llh:` block for `--legacy-leaf-hue` (`on`).
pub(crate) fn leaf_legacy_wgsl(on: bool) -> String {
    marker_select(crate::wgsl!("props_leaf_legacy.wgsl"), "llh", on)
}

/// (`--tree-impostors` off) the cull's text is the file's with the `ti:` blocks' on halves left
/// out and their markers dropped: the cull as it was before the switch; on, the camera end is read.
#[test]
fn tree_impostors_off_leaves_the_cull_as_it_was() {
    for lp in [None, Some(9)] {
        let off = cull_source(lp, false);
        assert!(!off.contains("ti:") && !off.contains("casts.z"), "no camera end without the switch");
        let on = cull_source(lp, true);
        assert!(!on.contains("ti:") && on.contains("m.casts.z == 0u || dl < m.lod.y") && on.contains("let end = select(m.lod.w, min(m.lod.y, m.lod.w), m.casts.z != 0u);"));
        // the off text: the file's lines in order, each `ti:` block's off half kept
        let file = crate::wgsl!("props_cull.wgsl");
        let mut keep = true;
        let mut lines = vec![];
        for l in file.lines() {
            match l.trim() {
                "// ti:off+" => keep = true,
                "// ti:on+" => keep = false,
                "// ti:end" => keep = true,
                _ if keep => lines.push(l),
                _ => {}
            }
        }
        let expect = marker_select(&marker_select(&marker_select(&(lines.join("\n") + "\n"), "lp", lp.is_some()), "ts", false), "lo", false);
        assert!(off.ends_with(&expect), "the off cull is the file's off text (after the leaf routing's header)");
    }
}

/// props_types.wgsl with the vegetation's range and thinning ahead of it
/// (`props_lib2::vegetation_models::thin_wgsl`), the instance transform after it
/// (props_instance.wgsl) and the legacy leaves' chroma (props_leaf_legacy.wgsl,
/// `--legacy-leaf-hue`'s block): every shader that composes props_types.wgsl
/// takes it from here (light_shadow.rs's props variant too).
pub(crate) fn pr_types_src() -> String {
    pr_types_src_with(None)
}

// A library may contain leaf cards only in the alpha-cutout index list.
// Identify the flags reachable from opaque triangles before Metal compiles
// the material shader, using the same index ranges and base vertices as the draw.
fn opaque_material_flags(lib: &PropLibrary) -> Option<(u32, bool)> {
    use crate::props_lib::{P_CUT, P_PARK_BOTANICAL};
    let mut flags = 0;
    let mut park_leaf = false;
    for mesh in &lib.meshes {
        if mesh.count == 0 {
            continue;
        }
        let first = mesh.first as usize;
        let end = first.checked_add(mesh.count as usize)?;
        for &index in lib.indices.get(first..end)? {
            let vertex = usize::try_from(i64::from(mesh.base_vertex) + i64::from(index)).ok()?;
            let material = lib.vertices.get(vertex)?.material;
            let f = lib.materials.get(material as usize)?.flags;
            flags |= f;
            park_leaf |= (f & (P_CUT | P_PARK_BOTANICAL)) == (P_CUT | P_PARK_BOTANICAL);
        }
    }
    // The indirect brick draw consumes all registered roles in the
    // ordinary opaque stage. Blade templates otherwise only occur in cut.
    if lib.fig_bricks_active() {
        let leaf = *lib.fig.as_ref()?.words.get(12)? as usize;
        for m in lib.materials.get(leaf.checked_sub(5)?..=leaf)? {
            flags |= m.flags;
            park_leaf |= (m.flags & (P_CUT | P_PARK_BOTANICAL)) == (P_CUT | P_PARK_BOTANICAL);
        }
    }
    Some((flags, park_leaf))
}

/// What the prop types' header takes from a library (`pr_types_src_with`): kept by the props'
/// builders, so a pipeline built again composes the header from the sources in force.
#[derive(Clone, Copy)]
pub(crate) struct PrTypesFacts {
    opaque_flags: u32,
    grove_rows: [u32; 2],
    grove_voxels: bool,
    park_leaf: bool,
    sign_atlas: bool,
    birds: bool,
    bank_flowers: bool,
    verge_life: bool,
    mats: bool,
    fig: bool,
    population: bool,
    /// (`--breakaway-props`) `set_loose_props`.
    loose: bool,
}

fn pr_types_facts(library: Option<&PropLibrary>) -> PrTypesFacts {
    let has_model = |id: u32| library.is_none_or(|lib| {
        lib.models.get(id as usize).is_some_and(|model| model.meshes[0] != crate::props_lib::NONE)
    });
    // Keep all paths for generic modules and incomplete mesh data.
    let (opaque_flags, park_leaf) = library.and_then(opaque_material_flags).unwrap_or((u32::MAX, true));
    let sign_atlas = library.is_none_or(|lib| {
        lib.face_count > 0 && lib.faces.len() > 2 * lib.face_count as usize
    });
    let birds = has_model(crate::props_lib2::HUMMINGBIRD);
    let bank_flowers = has_model(crate::props_lib2::MONKEYFLOWER_BASE);
    let verge_life = has_model(crate::props_lib2::VERGE_LIFE_BASE);
    // The cooker retains material records for optional meadow mats even when
    // it emits no mat vertices. Only compile straw and soil for libraries
    // that can draw them, including libraries loaded from cache.
    let mats = library.is_none_or(|lib| {
        use crate::props_lib2::vegetation_models::{P_MEADOW, P_MEADOW_MAT};
        let mask = P_MEADOW | P_MEADOW_MAT;
        lib.vertices.iter().any(|v| {
            lib.materials.get(v.material as usize).is_none_or(|m| m.flags & mask == mask)
        })
    });
    // the chain-link fabric (props_lib2.rs `CHAIN_LINK_BASE`, `--underpass-dressing`): sheared along its length by its grade.
    // and switchback terrace botanicals (`SWITCHBACK_PLANT_BASE`, `--switchback-streets`): sheared to exact terrace slope via `pr_veg_grad`.
    let fig = library.is_some_and(|lib| lib.fig.is_some());
    PrTypesFacts { opaque_flags, grove_voxels: false, grove_rows: [u32::MAX; 2], park_leaf, sign_atlas, birds, bank_flowers, verge_life, mats, fig, population: crate::rigid_vegetation::foliage_enabled(), loose: loose_props() }
}

fn pr_types_src_with(library: Option<&PropLibrary>) -> String {
    pr_types_src_from(pr_types_facts(library))
}

fn pr_types_src_from(f: PrTypesFacts) -> String {
    let PrTypesFacts { opaque_flags, grove_voxels, grove_rows: [understory, tea], park_leaf, sign_atlas, birds, bank_flowers, verge_life, mats, fig, population, loose } = f;
    let (ferry_nw, ferry_u, ferry_n, _) = eo_props::embarcadero_props::ferry_frame();
    let emb_scale = eo_data::groundscale::scale() as f32;
    let chain = format!(
        "const PR_CHAIN_FABRIC: u32 = {}u;\nconst PR_CHAIN_SCREEN: u32 = {}u;\nconst PR_SB_PLANT_BASE: u32 = {}u;\nconst PR_SB_PLANT_END: u32 = {}u;\nconst PR_SIGN_POST: u32 = {}u;\nconst PR_SIGN_POLE: u32 = {}u;\nconst PR_SIGN_MODEL_BASE: u32 = {}u;\nconst PR_SIGN_MODEL_END: u32 = {}u;\nconst PR_SIGNAL_POLE_BASE: u32 = {}u;\nconst PR_SIGNAL_POLE_PARTS: u32 = {}u;\nconst PR_EMB_FERRY_NW: vec2<f32> = vec2<f32>({:.6}, {:.6});\nconst PR_EMB_FERRY_U: vec2<f32> = vec2<f32>({:.6}, {:.6});\nconst PR_EMB_FERRY_N: vec2<f32> = vec2<f32>({:.6}, {:.6});\nconst PR_EMB_SCALE: f32 = {:.6};\n",
        crate::props_lib2::CHAIN_LINK_BASE + crate::props_lib2::chain_link_models::FABRIC,
        crate::props_lib2::CHAIN_LINK_BASE + crate::props_lib2::chain_link_models::WINDSCREEN,
        crate::props_lib2::SWITCHBACK_PLANT_BASE,
        crate::props_lib2::SWITCHBACK_PLANT_BASE + crate::props_lib2::switchback_plants::COUNT,
        eo_props::Model::SignPost as u32,
        eo_props::Model::SignPole as u32,
        crate::props_lib2::SIGN_MODEL_BASE,
        crate::props_lib2::SIGNAL_POLE_BASE,
        crate::props_lib2::SIGNAL_POLE_BASE,
        eo_props::signal_poles::PARTS.len(),
        ferry_nw[0] as f32,
        ferry_nw[1] as f32,
        ferry_u[0] as f32,
        ferry_u[1] as f32,
        ferry_n[0] as f32,
        ferry_n[1] as f32,
        emb_scale
    );
    let box_model = box_model();
    let zoom = crate::impostor_bake::box_zoom();
    let growth = eo_props::survey_models::box_growth();
    let chain = chain + &format!(
        "const PR_OPAQUE_FLAGS: u32 = {opaque_flags}u;\n\
         const PR_GROVE_ROWS: vec2u = vec2u({understory}u, {tea}u);\n\
         const PR_OPAQUE_PARK_LEAF: bool = {park_leaf};\n\
         const PR_SIGN_ATLAS: bool = {sign_atlas};\n\
         const PR_HAS_MEADOW_MATS: bool = {mats};\n\
         const PR_BOX_MODEL: u32 = {box_model}u;\n\
         const PR_BOX_ZOOM: bool = {zoom};\n\
         const PR_BOX_GROWTH: bool = {growth};\n"
    )
        + crate::wgsl!("box_detail.wgsl");
    let chain = if crate::look::shader_features().tree_tone {
        use crate::props_lib2::{TEA_TREE_BASE, WORN_TURF_BASE, arbor_models::ARBOR_BASE, vegetation_models::*};
        chain + &format!(
            "const PR_TONE_ARBOR: u32 = {ARBOR_BASE}u;\nconst PR_TONE_GARDEN: u32 = {V_GARDEN_TREE}u;\n\
             const PR_TONE_LAWN: u32 = {V_LAWN}u;\nconst PR_TONE_SPECIMEN: u32 = {V_SPECIMEN}u;\n\
             const PR_TONE_TEA: u32 = {TEA_TREE_BASE}u;\nconst PR_TONE_TURF: u32 = {WORN_TURF_BASE}u;\n"
        )
    } else {
        chain
    };
    let boats = crate::props_lib2::BOAT_BASE..crate::props_lib2::SIGN_MODEL_BASE;
    let verge_base = crate::props_lib2::VERGE_LIFE_BASE;
    let blackbird_base = verge_base + eo_landmarks::park_verge_life::Form::Cock as u32;
    chain + &format!(
        "const PR_VERGE_LIFE: bool = {verge_life};\nconst PR_VERGE_BASE: u32 = {verge_base}u;\nconst PR_BLACKBIRD: u32 = {blackbird_base}u;\nconst PR_BIRDS: bool = {birds};\nconst PR_BANK_FLOWERS: bool = {bank_flowers};\nconst PR_HUMMINGBIRD: u32 = {}u;\nconst PR_MONKEYFLOWER_BASE: u32 = {}u;\nconst PR_WORN_TURF_BASE: u32 = {}u;\n{}\n{}\nconst PR_BOAT_START: u32 = {}u;\nconst PR_BOAT_END: u32 = {}u;\n// the rear-yard fence (props_lib2.rs `YARD_FENCE`, `--yard-detail`): sheared along its length (local +Z) by its grade.\nconst PR_YARD_FENCE: u32 = {}u;\n// the yards' objects and the houses' backs (props_lib2.rs `YARD_ITEM_BASE` .. the end of `YARD_BACK_BASE`'s).\nconst PR_YARD_ITEM_BASE: u32 = {}u;\nconst PR_YARD_ITEM_END: u32 = {}u;\n{}",
        crate::props_lib2::HUMMINGBIRD,
        crate::props_lib2::MONKEYFLOWER_BASE,
        crate::props_lib2::WORN_TURF_BASE,
        crate::props_lib2::vegetation_models::thin_wgsl(),
        signal_light_wgsl(),
        boats.start,
        boats.end,
        crate::props_lib2::YARD_FENCE,
        crate::props_lib2::YARD_ITEM_BASE,
        crate::props_lib2::YARD_BACK_BASE + crate::props_lib2::yard_backs::COUNT,
        // (`--leaf-shapes`) a survey tree's blade polygon flutters by its own cell's length (the `lsh:` pair)
        crate::props_lib2::ground_plant_models::types_wgsl(&format!("{}\n{}", marker_select(crate::wgsl!("props_types.wgsl"), "lo", loose), marker_select(crate::wgsl!("props_instance.wgsl"), "lsh", eo_props::survey_models::leaf_shapes::enabled())))
    ) + &leaf_legacy_wgsl(veg_bits() & VEG_LEGACY_LEAF_HUE != 0)
        + crate::rigid_vegetation::draw::shader()
        + &format!("\nconst PR_FIG: bool = {fig};\nconst PR_NANITE_FOLIAGE: bool = {population};\n")
        + crate::wgsl!("rigid_vegetation/assembly/skin.wgsl")
        + crate::wgsl!("rigid_vegetation/draw.wgsl")
        + crate::wgsl!("cluster_draw/brick/point.wgsl")
        + &format!("\nconst PR_GROVE_VOXELS: bool = {grove_voxels};\nconst PR_GROVE_TAG: u32 = {}u;\nconst PR_GROVE_PITCH: f32 = {};\n",
            grove::VOXEL_TAG, grove::VOXEL_PITCH_M)
        + crate::wgsl!("rigid_vegetation/grove/voxels.wgsl")
}

// ---- (`--signal-light`, eo-app `--no-signal-light`) the signal lenses as lights ----
//
// Off, a lit lens is the display value it was solved to (`SIGNAL_LENS_TONE_INPUT`): the
// same disc of paint by day and night, from any side. On (props_draw.wgsl `pr_sl_*`):
// - a lit lens or pedestrian symbol is its luminance (eo-sky `SIGNAL_CD` over the lens,
//   `PED_SIGNAL_NIT`), toward the eye by the module's lobe (`SIGNAL_LOBE`: the head's
//   yaw its axis), in the frame's units (`pr_sl_units`), so the tone curve, the camera
//   response and the bloom take it as they take any light: a saturated disc of LEDs by
//   day; at night, under the camera model's look, a white-hot core in its red halation, and
//   under the default chain (whose bloom, thresholded on luminance, passes over a saturated red)
//   a saturated disc rolled off like a camera's highlights (`SL_HOT`);
// - the glass (the lens's polycarbonate dome, the pedestrian face's cover) reflects the
//   sky through its visor's mouth (`SL_VISOR_*`: what the tunnel hides, the visor's dark
//   inside), the sun's glint and its light on the unlit LED module (a phantom) likewise.

static SIGNAL_LIGHT: AtomicBool = AtomicBool::new(true);
static AGED_SIGNS: AtomicBool = AtomicBool::new(false);

/// (`--aged-signs` / `--no-aged-signs`) Whether physically grounded weathered signage
/// (`SF_AGED_SIGNS`) is enabled for prop/sign lookdev. Off by default (`medium` parity).
pub fn set_aged_signs(on: bool) {
    AGED_SIGNS.store(on, Ordering::Relaxed);
}

pub fn aged_signs() -> bool {
    AGED_SIGNS.load(Ordering::Relaxed)
}

/// Whether the props draw module made after this call shades the signal lenses as
/// lights (default true; eo-app `--no-signal-light` sets false: the lenses as before).
pub fn set_signal_light(on: bool) {
    SIGNAL_LIGHT.store(on, Ordering::Relaxed);
}

pub fn signal_light() -> bool {
    SIGNAL_LIGHT.load(Ordering::Relaxed)
}

/// (`--signal-light`) The vehicle head's lens and tunnel visor (street-signals-v1 provenance,
/// `signalHead`: `lensRadiusM`, `lensFaceZ` the dome's apex, `lensDomeSagM`, `visorInsideRadiusM`,
/// `visorDoorZM`, `visorMouthZM`, `visorCutMouthOfRadius`; tests/signal_models.rs holds them to it):
/// a ray from the lens (its dome's mid surface) leaves through the visor's mouth or its cut-away
/// underside, or meets the visor's inside.
pub const SL_LENS_RADIUS_M: f32 = 0.1455;
pub const SL_LENS_APEX_Z_M: f32 = 0.023;
pub const SL_LENS_DOME_SAG_M: f32 = 0.0272;
pub const SL_VISOR_RADIUS_M: f32 = 0.147;
pub const SL_VISOR_DOOR_Z_M: f32 = -0.0338;
pub const SL_VISOR_MOUTH_Z_M: f32 = 0.2613;
pub const SL_VISOR_CUT_MOUTH: f32 = 0.5;
/// The lens's plane for the visor's tests: its dome's mid surface (m).
pub const SL_LENS_PLANE_Z_M: f32 = SL_LENS_APEX_Z_M - 0.5 * SL_LENS_DOME_SAG_M;
/// (`--signal-light`) The pedestrian head's hood in the face's half sizes (pedHead-v1.glb,
/// measured: the face 0.474 x 0.406 m, the hood's mouth 0.219 m in front of it, its inside
/// at the face's edge): depth over the half width and over the half height.
pub const SL_HOOD_DEPTH: [f32; 2] = [0.219 / 0.237, 0.219 / 0.203];
/// (`--signal-light`) The share of the lights' diffuse light (the sun's where the glass does not
/// see it, the lamps') the glass behind a visor or hood still gets (the mouth's view factor from
/// the lens, ~0.3 for a tunnel 1.7 radii deep, more with its underside cut away, the visor's
/// dark inside returning little; the sky's own is SL_VIEW_SAMPLES's). Modelling value.
pub const SL_VISOR_DIFFUSE: f32 = 0.4;
/// (`--signal-light`) The directions the glass's own view of the sky and the ground through
/// its visor or hood is taken over (props_draw.wgsl `pr_sl_view_irradiance`, in the vertex
/// stage): the unlit module's light, the visor's view factor at each point of the lens (a
/// lens's lower half under the cut-away sees the street; its top, under the hood, little),
/// in place of SL_VISOR_DIFFUSE for the sky's light. 16 hold the dome's gradient smooth.
pub const SL_VIEW_SAMPLES: u32 = 16;
/// (`--signal-light`) The glass's roughness: weathered polycarbonate (UV-hazed and dusty,
/// not new; a new cover is ~0.05). Modelling value.
pub const SL_GLASS_ROUGH: f32 = 0.14;
/// (`--signal-light`) The glass's reflection: look_light's own irradiance about the reflected ray
/// over pi (sky and ground, cosine-weighted) in its colour, at the analytic sky's luminance along
/// the ray (`lk_sky_sample`) held to this many times its own: the analytic sky alone made a
/// pedestrian face across the street a bright teal sheet, where in the street it sees facades.
/// Modelling value.
pub const SL_SKY_BOUND: f32 = 2.5;
/// (`--signal-light`) The street's skyline in the glass's reflection: the sines of the elevations
/// between which the analytic sky takes over from the facades (SF's three- to six-storey fronts
/// across 20-30 m streets stand 10-35 deg over a head's height), and the facades' share of the
/// rig's light (their albedo, ~0.35), in the glass's reflection and in the unlit module's own view
/// through its visor (props_draw.wgsl `pr_sl_street`). With the open horizon a far lens reflected
/// the sky's bright horizon and took its light (milky ochre and teal discs at 30-50 m, ~6 x the
/// black backplate beside them, where "Diridon Station by bike" (San Jose, 2025) shows the unlit
/// modules at 0.6-0.75 of it), and a pedestrian face was a grey sheet. Modelling values.
pub const SL_STREET: [f32; 3] = [0.17, 0.57, 0.35];
/// (`--signal-light`) The share of its axis intensity a module still sends wide of its lobe
/// (its emitters' own wide beams and the lens's scatter: photographs of SF heads from below
/// and beside still show the LEDs hot), times the cosine to its axis. Modelling value: the
/// ITE tables are minima and stop at 27.5 deg (~0.07 of the axis).
pub const SL_WIDE_SHARE: f32 = 0.3;
/// (`--signal-light`) A pedestrian module's: its symbols behind a diffusing face read from the
/// whole crosswalk and from under the head (photographs of SF countdown heads). Modelling value.
pub const SL_PED_WIDE_SHARE: f32 = 0.6;
/// (`--signal-light`) A lit source as a camera renders one far over its white (props_draw.wgsl
/// `pr_sl_hot`): its least channels lifted toward `[0]` x f of its brightest (a sensor's
/// crosstalk; f the LED module's local brightness over its mean, at most 4, so its centre and,
/// near, its LEDs clip pale first) from the display's white to `[1]` stops over it, its luminance
/// kept; its brightest channel rolled off from `[2] - 1` to `[2]` stops over the white, its hue
/// kept. Photographs of lit heads show a red lens a saturated pink-red: at night ~(247, 56, 125)
/// sRGB (Commons: "Red traffic light and no-walk crosswalk signal at night", 2024; "Green-over-red
/// stoplight at night (2013)"), by day at street distance ~(231, 42, 72) and (176, 42, 58)
/// ("Stevens Creek Blvd traffic light", "Market St at Fourth St in San Francisco ... (2011)").
/// Through the default display chain the standard red is (255, 51, 74) 1 stop over the white,
/// (255, 104, 107) at 2 and white-pink past that; without the roll-off a red at night (~10 stops
/// over) went white and the frame's resolve (YCoCg clip) fringed it in green. Modelling values
/// fitted to those photographs. Not under the camera model's look (`--cine-camera`, the game's
/// play mode): its response whitens a clipped source by its own crosstalk and its threshold-free
/// bloom spreads it, so it takes the lens's whole radiance (a white-hot core in a red halation,
/// as the night photographs show); rolled off there, the lens lost both.
pub const SL_HOT: [f32; 3] = [0.01, 2.0, 1.0];

// ---- (`--signal-chroma`, eo-app `--no-signal-chroma`) the lit lens's light on its visor's inside, held ----
//
// The visor's inside is the brightest part of a lit head seen from below (the cut-away shows its
// inside lit by its lens), and its light was taken whole while its lens was held (`SL_HOT`):
// - under the default chain the visor (its red 2.3-2.9 stops over the display white at a stop
//   line at 21 h; EO_AO_DEBUG=10's radiance) outshone its own lens (held 1 stop over) and the
//   display's path to white turned it a salmon pink, (254, 144, 151) sRGB against the lens's
//   (255, 95, 108): now the red's is held as its lens is (`pr_sl_hot`; the amber's held so went a
//   saturated orange, purity 0.70, where the photographs show it pale, 0.21-0.39: it is left whole);
// - under the camera model's look (`--cine-camera`) the curve's inset (AgX: 4.2 % of each channel
//   into the others) whitens a colour with nothing in its other channels from ~3.5 stops over
//   middle grey, where a camera's colour matrix cancels its sensor's crosstalk and keeps a narrow-
//   band source's colour until that crosstalk clips: the signal red's visor (~5.3 stops over grey
//   after the meter) read (248, 149, 180) where the photographs show it a saturated magenta-red,
//   (249, 67, 123) ("Red traffic light and no-walk crosswalk signal at night", 2024, from under
//   the head). A narrow-band colour (its second channel under `SL_VISOR_HOLD[2]` of its first:
//   the red's 0.05) is held under `SL_VISOR_HOLD[0]` stops over grey at the hour's exposure
//   (look.key.w; the meter adds ~1 stop at night), rolled off over its last `[1]`; the amber and the
//   green carry their own second channel (0.23 of the amber's red, 0.34 of the green's green) and
//   whiten under the curve as the same series' photographs show them (pale cream, pale cyan), so
//   they are left whole. The lens itself stays whole there (its white core and its bloom);
// - the lenses' colours inside their ITE boxes (eo-sky `SIGNAL_XY`, the standards table's
//   `signal-lens-chromaticity`): the green a blue-green (505 nm) where it was a yellow-green
//   outside its box; the red and yellow move by under 1 %.
//   Modelling values fitted to those photographs.

static SIGNAL_CHROMA: AtomicBool = AtomicBool::new(true);

/// Whether the props draw module made after this call holds the lit lens's light on its visor
/// (default true; eo-app `--no-signal-chroma` sets false: the visor's light whole, as before).
pub fn set_signal_chroma(on: bool) {
    SIGNAL_CHROMA.store(on, Ordering::Relaxed);
}

pub fn signal_chroma() -> bool {
    SIGNAL_CHROMA.load(Ordering::Relaxed)
}

/// (`--signal-chroma`) A lit lens's colour (0 red, 1 yellow, 2 green): inside its ITE box
/// (eo-sky `SIGNAL_XY`), or with the switch off the chromaticities before (`SIGNAL_XY_BEFORE`).
pub fn signal_color(aspect: usize) -> [f64; 3] {
    if signal_chroma() { eo_sky::lights::signal_color(aspect) } else { eo_sky::lights::signal_color_before(aspect) }
}

/// (`--signal-chroma`) Under the camera model's look: the hold's top in stops over middle grey at
/// the hour's exposure, the roll-off's width in stops under it, and the second channel's share of
/// the first under which a colour is held (fully under it, not at all from twice it).
pub const SL_VISOR_HOLD: [f32; 3] = [3.4, 1.0, 0.1];

// ---- (`--signal-hold-all`, eo-app `--no-signal-hold-all`) the amber's and the green's visor held too ----
//
// Round 4 held the red's visor only (`SL_VISOR_HOLD[2]`'s narrow band): under the camera model's look
// the amber and the green, taken whole, whitened past their photographs at night (purity of the
// lit module's pixels 0.11 and 0.13 from 2 m under the head, 0.12 and 0.21 at a stop line, where
// "Yellow traffic light ... at night" and "Green traffic light ... at night" (Ewing NJ 2024, from
// under the head; Kailua-Kona 2021, at street distance) show 0.21-0.39 and 0.35-0.47). Each colour's
// visor is held now at its own top (`SL_VISOR_HOLD_TOP`, fitted to those photographs: amber 0.25 /
// 0.30, green 0.33 at a stop line, the most the hold gives: held harder the visor falls under the
// lens's white core, 0.28 at 0.8 stops; from under the head the green's lens, wide in the cut-away,
// keeps the module paler than its photograph). The default chain keeps the red's only: its amber and green
// matched (0.40, 0.44). Modelling values.

static SIGNAL_HOLD_ALL: AtomicBool = AtomicBool::new(true);

/// Whether the props draw module made after this call holds every colour's visor light under the
/// camera model's look (default true; eo-app `--no-signal-hold-all` sets false: the red's only).
pub fn set_signal_hold_all(on: bool) {
    SIGNAL_HOLD_ALL.store(on, Ordering::Relaxed);
}

pub fn signal_hold_all() -> bool {
    SIGNAL_HOLD_ALL.load(Ordering::Relaxed)
}

/// (`--signal-hold-all`) Under the camera model's look, each colour's hold top in stops over middle
/// grey at the hour's exposure: red (`SL_VISOR_HOLD[0]`), amber, green.
pub const SL_VISOR_HOLD_TOP: [f32; 3] = [SL_VISOR_HOLD[0], 3.0, 1.5];

fn signal_chroma_wgsl() -> String {
    format!(
        "// (`--signal-chroma`) the lit lens's light on its visor, held (props.rs `SL_VISOR_HOLD`)\nconst PR_SL_CHROMA: bool = {};\nconst PR_SL_VISOR_HOLD: vec3<f32> = vec3<f32>({:.2}, {:.2}, {:.3});\n// (`--signal-hold-all`) every colour's visor held under the camera model's look, at its own top\nconst PR_SL_HOLD_ALL: bool = {};\nconst PR_SL_VISOR_TOP: vec3<f32> = vec3<f32>({:.2}, {:.2}, {:.2});\n// (`--signal-unlit-look`) the default chain's unlit module over the camera model's (`SL_UNLIT_SHARE_LOOK`)\nconst PR_SL_UNLIT_LOOK: f32 = {:.4};\n",
        signal_chroma(),
        SL_VISOR_HOLD[0],
        SL_VISOR_HOLD[1],
        SL_VISOR_HOLD[2],
        signal_hold_all(),
        SL_VISOR_HOLD_TOP[0],
        SL_VISOR_HOLD_TOP[1],
        SL_VISOR_HOLD_TOP[2],
        signal_unlit_look_ratio()
    )
}
/// (`--signal-light`) The LED module's emitters: a hex array this many across the lens (the
/// 12 in modules in photographs of SF heads show 12-14), each a hot dot of this radius (in
/// pitches) over a dim fill (the lenslets' scatter), and the module brighter at its centre
/// (1.3 - 0.6 r^2, mean 1 over the disc). Modelling values.
pub const SL_LEDS_ACROSS: f32 = 14.0;
pub const SL_LED_DOT: f32 = 0.22;
pub const SL_LED_FILL: f32 = 0.06;
/// (`--signal-light`) The vehicle head's lens centres (signalHead-v1.glb provenance
/// `lensCentres`: red 0.35 m over the middle lens, green 0.35 m under it).
pub const SL_LENS_PITCH_M: f32 = 0.35;
/// (`--signal-light`) The unlit LED module's albedo, red, amber, green (linear): the tinted
/// polycarbonate over the LED array, so sunlight and skylight come back through the tint (dark
/// ochre, dark teal). Fitted to photographs of unlit modules in daylight (Commons: "Chinatown
/// San Francisco" (2014): an unlit amber (0.111, 0.073, 0.055) linear, ~1.2 x the black housing
/// beside it, a green (0.021, 0.103, 0.075); "LED traffic light on red" (2009, no visors, in sun):
/// the unlit modules ~0.04 of the sky's luminance, olive and teal): a filter passed twice over
/// an LED board of ~0.5 reflectance (amber passes red and green, green blue-green). Modelling values.
pub const SL_UNLIT_ALBEDO: [[f32; 3]; 3] = [[0.30, 0.02, 0.02], [0.32, 0.19, 0.06], [0.02, 0.25, 0.18]];

// ---- (`--signal-unlit`, eo-app `--no-signal-unlit`) the unlit module refitted ----
//
// `SL_UNLIT_ALBEDO` was fitted when the module took a flat share of the sky's light
// (`SL_VISOR_DIFFUSE`); since it takes its own view through its visor (`SL_VIEW_SAMPLES`, the
// street's fronts at low elevations) that albedo times that light was ~83 % of an unlit lens
// (its gloss's reflection ~12 %, the lights' diffuse ~5 %: each term dropped in turn at 30 m,
// 15 h, play look), and an unlit amber read 4.8-5.0 x the black housing beside it at 30 m and
// 0.36 of the sky, where "Diridon Station by bike" (San Jose, 2025) shows unlit modules at
// 0.6-0.75 of their backplate and "LED traffic light on red" (2009, no visors, in sun) at ~0.04
// of the sky. At this share of it: 0.77 x the housing at 30 m, 0.059 of the sky, 0.79 x the
// backplate at 3 m ("Chinatown San Francisco" (2014) shows ~1.2 near, its lens in the sun).
// Modelling value fitted to those photographs.

static SIGNAL_UNLIT: AtomicBool = AtomicBool::new(true);

/// Whether the props draw module made after this call takes the refitted unlit module (default
/// true; eo-app `--no-signal-unlit` sets false: `SL_UNLIT_ALBEDO` whole, as before).
pub fn set_signal_unlit(on: bool) {
    SIGNAL_UNLIT.store(on, Ordering::Relaxed);
}

pub fn signal_unlit() -> bool {
    SIGNAL_UNLIT.load(Ordering::Relaxed)
}

/// (`--signal-unlit`) The share of `SL_UNLIT_ALBEDO` the unlit module takes.
pub const SL_UNLIT_SHARE: f32 = 0.1;

// ---- (`--signal-unlit-look`, eo-app `--no-signal-unlit-look`) the unlit module fitted per look ----
//
// One share (`SL_UNLIT_SHARE`) fitted the camera model's look (0.75 x the housing at 30 m by day) and
// left the default chain's unlit modules at 0.22, near black (its tone puts the dark end lower). Each
// look takes its own now, to "Diridon Station by bike" (San Jose, 2025: 0.6-0.75 of the backplate),
// against the chalked housing (build-street-signals-v1.py `poly`): 0.64 under the default chain, 0.67
// under the camera model (amber, 30 m, 15 h). Modelling values.

static SIGNAL_UNLIT_LOOK: AtomicBool = AtomicBool::new(true);

/// Whether the props draw module made after this call fits the unlit module to each look (default
/// true; eo-app `--no-signal-unlit-look` sets false: `SL_UNLIT_SHARE` in both, as before).
pub fn set_signal_unlit_look(on: bool) {
    SIGNAL_UNLIT_LOOK.store(on, Ordering::Relaxed);
}

pub fn signal_unlit_look() -> bool {
    SIGNAL_UNLIT_LOOK.load(Ordering::Relaxed)
}

/// (`--signal-unlit-look`) The unlit module's share of `SL_UNLIT_ALBEDO` per look: the default
/// chain, the camera model's.
pub const SL_UNLIT_SHARE_LOOK: [f32; 2] = [0.3, 0.12];

/// The unlit module's share in `PR_SL_UNLIT`: the camera model's look's (`--signal-unlit-look`),
/// `SL_UNLIT_SHARE` without it, all of the albedo with `--no-signal-unlit`.
fn signal_unlit_share() -> f32 {
    if !signal_unlit() { 1.0 } else if signal_unlit_look() { SL_UNLIT_SHARE_LOOK[1] } else { SL_UNLIT_SHARE }
}

/// The default chain's share over the camera model's (1 with either switch off).
fn signal_unlit_look_ratio() -> f32 {
    if signal_unlit() && signal_unlit_look() { SL_UNLIT_SHARE_LOOK[0] / SL_UNLIT_SHARE_LOOK[1] } else { 1.0 }
}
/// The mean luminance of the lens image's unlit cells over the module (r < 0.93; red, amber,
/// green; linear): the shader takes the cell's pattern (LEDs, lenslets, rings) over it.
pub const SL_UNLIT_CELL_LUM: [f32; 3] = [0.01872, 0.04267, 0.03213];
/// (`--signal-light`) The alpha a lens's, a pedestrian face's or a lit visor's pixel writes in the
/// scene's HDR target (nothing else reads the city pass's alpha), so the screen-space bounce
/// (surfaces_ao.wgsl) takes its light no brighter than `SL_AO_CAP` of the display's white.
pub const SL_AO_MARK: f32 = 0.125;
/// (`--signal-light`) The marked pixels' light in the screen-space bounce: at most this share of
/// the display's white (the lens drawn as before reached the walls round it at about this; at the
/// white a lit visor still tinted them pink). Modelling value.
pub const SL_AO_CAP: f32 = 0.25;

// ---- (`--signal-bounce`, eo-app `--no-signal-bounce`) the marked pixels' bounce, held ----
//
// The screen-space bounce gathers the lens's and the lit visor's pixels (`SL_AO_MARK`) as lights at
// up to `SL_AO_CAP` of the display's white, onto whatever stands near them in the frame: its own
// head's backplate and housing first, which the visor's tunnel and the housing hide from the lens.
// At night a lit red tinted the backplate beside it (0.134 linear red under the camera model from
// 2 m below at 21 h; without that bounce 0.087; the photographs show the plate black round the
// lens, "Red traffic light and no-walk crosswalk signal at night", 2024). Its light on what stands
// in its beam is the spill's (`--signal-spill`). Modelling value.
pub const SL_AO_CAP_HELD: f32 = 0.03;

static SIGNAL_BOUNCE: AtomicBool = AtomicBool::new(true);

/// Whether the occlusion pass made after this call takes the marked pixels under `SL_AO_CAP_HELD`
/// (default true; eo-app `--no-signal-bounce` sets false: `SL_AO_CAP`, as before).
pub fn set_signal_bounce(on: bool) {
    SIGNAL_BOUNCE.store(on, Ordering::Relaxed);
}

pub fn signal_bounce() -> bool {
    SIGNAL_BOUNCE.load(Ordering::Relaxed)
}

/// (`--signal-light`) props_draw.wgsl with the signal lenses' code for the switch's state: the
/// `// sl:on+` blocks (the lenses and faces as lights) with it on, the `// sl:off+` blocks (the
/// lenses as before) with it off, the markers dropped. Only one of the two reaches the compiler
/// (the props pipelines stand at the edge of what Apple's compiler takes; off, the shader is
/// the one before the feature).
pub(crate) fn signal_light_select(src: &str) -> String {
    let on = signal_light();
    let mut keep = true;
    let mut out = String::with_capacity(src.len());
    for line in src.lines() {
        match line.trim() {
            "// sl:on+" => keep = on,
            "// sl:off+" => keep = !on,
            "// sl:end" => keep = true,
            _ if keep => {
                out.push_str(line);
                out.push('\n');
            }
            _ => {}
        }
    }
    out
}

/// `// <tag>:on+` blocks kept when `on`, `// <tag>:off+` blocks when not, the markers dropped
/// (`signal_light_select`'s rule for any tag).
pub(crate) fn marker_select(src: &str, tag: &str, on: bool) -> String {
    let (on_m, off_m, end_m) = (format!("// {tag}:on+"), format!("// {tag}:off+"), format!("// {tag}:end"));
    let mut keep = true;
    let mut out = String::with_capacity(src.len());
    for line in src.lines() {
        let l = line.trim();
        if l == on_m {
            keep = on;
        } else if l == off_m {
            keep = !on;
        } else if l == end_m {
            keep = true;
        } else if keep {
            out.push_str(line);
            out.push('\n');
        }
    }
    out
}

/// (`--leaf-pbr`) props_cull.wgsl with the leaf pipeline's routing (the `lp:` blocks) when
/// meshes from `lp_first` route their camera views' alpha-tested parts to it; without, the cull as
/// before (its text byte for byte).
///
/// (`--tree-impostors`, `ti`) a model's camera end (its `cast[2]`: at its mid level's end,
/// props_lib2.rs `TREE_MID_END_M`) read only when on (the `ti:` blocks); off, the cull as before.
///
/// (`--breakaway-props`) a prop that has come loose is culled where it lies (the `lo:` block).
pub(crate) fn cull_source(lp_first: Option<u32>, ti: bool) -> String {
    cull_source_with(lp_first, ti, loose_props())
}

fn cull_source_with(lp_first: Option<u32>, ti: bool, loose: bool) -> String {
    let body = marker_select(&marker_select(&marker_select(crate::wgsl!("props_cull.wgsl"), "ti", ti), "lp", lp_first.is_some()), "lo", loose);
    let body = crate::tree_impostors::by_size_select(&body, ti && crate::tree_impostors::by_size());
    let (projection, _) = crate::wgsl!("cluster_geometry/nanite_pages/lod.wgsl")
        .split_once("fn evaluate_lod(").expect("shared projected sphere cut");
    let body = format!("{projection}\n{body}");
    match lp_first {
        Some(first) => format!(
            "// generated by props.rs cull_source (`--leaf-pbr`): meshes from PR_LP_FIRST draw their alpha-tested part in the leaf pipeline\nconst PR_LP_FIRST: u32 = {first}u;\nfn pr_lp_view(v: u32) -> bool {{ return v == 0u || v >= 4u; }}\n{body}"
        ),
        None => body,
    }
}

/// (`--leaf-pbr`) The leaf pipeline's module: props_draw.wgsl (as `prop_draw_source` composes it)
/// with props_leaf_pbr.wgsl's entry points appended, its `ld:` blocks for `--leaf-diag`'s mode
/// (off: the `ld:off+` blocks, as before).
pub(crate) fn leaf_pbr_source() -> String {
    leaf_pbr_source_for(leaf_diag())
}

pub(crate) fn leaf_pbr_source_for(diag: u32) -> String {
    let mut leaf_features = crate::look::shader_features();
    leaf_features.street &= !(crate::look::AGED_SIGNS | crate::look::STREETSCAPE_LOOK);
    crate::look::with_shader_features(leaf_features, || {
        let leaf = marker_select(&crate::scattered_undersides::source(crate::wgsl!("props_leaf_pbr.wgsl")), "ld", diag != 0);
        let leaf = marker_select(&leaf, "volume", crate::props_lib2::tree_volume::enabled());
        let leaf = if diag != 0 { format!("// generated by props.rs leaf_pbr_source (`--leaf-diag {diag}`)\nconst LP_DIAG: u32 = {diag}u;\n{leaf}") } else { leaf };
        let raw = crate::props_yards::draw_wgsl_with(false, false, false, false, None, false);
        let stripped = marker_select(&marker_select(&marker_select(&raw, "po", false), "pc", false), "sl", false);
        let draw = format!("{stripped}\n{leaf}");
        format!("{}\n{}\n{}", crate::look::props_city_base_source(), pr_types_src(), crate::look::sf_select(&draw))
    })
}

/// (`--signal-light`) The occlusion pass's constants (look.rs `ao_shader_source`): the marked
/// pixels' alpha and whether to look for it (off, the pass is as before).
pub fn signal_light_ao_wgsl() -> String {
    format!("\n// generated by props.rs signal_light_ao_wgsl (`--signal-light`)\nconst SL_AO_BOUND: bool = {};\nconst SL_AO_MARK: f32 = {:.4};\nconst SL_AO_CAP: f32 = {:.3};\n", signal_light(), SL_AO_MARK, if signal_bounce() { SL_AO_CAP_HELD } else { SL_AO_CAP })
}

/// (`--signal-light`) The constants props_draw.wgsl's `pr_sl_*` read (`PR_SIGNAL_LIGHT` false:
/// the lenses as before; the constants are declared either way so the module compiles).
pub fn signal_light_wgsl() -> String {
    let v3 = |c: [f64; 3]| format!("vec3<f32>({:.6}, {:.6}, {:.6})", c[0], c[1], c[2]);
    let v3f = |c: [f32; 3]| format!("vec3<f32>({:.5}, {:.5}, {:.5})", c[0], c[1], c[2]);
    let p = eo_sky::lights::PED_SIGNAL_NIT;
    format!(
        "\n// generated by props.rs signal_light_wgsl (`--signal-light`)\nconst PR_SIGNAL_LIGHT: bool = {};\n\
         // radiance units per cd/m2 by day (eo-look phys: one unit of irradiance is lux_per_unit lux)\n\
         const PR_SL_DAY_UNITS: f32 = {:.6e};\n\
         const PR_SL_PED_NIT: vec2<f32> = vec2<f32>({:.1}, {:.1});\n\
         const PR_SL_PED_RGB = array<vec3<f32>, 2>({}, {});\n\
         // the visor (lens radii): inside radius, mouth and door from the lens, the cut's chord at the mouth (share of the radius)\n\
         const PR_SL_VISOR: vec4<f32> = vec4<f32>({:.5}, {:.5}, {:.5}, {:.4});\n\
         const PR_SL_HOOD: vec2<f32> = vec2<f32>({:.5}, {:.5});\n\
         const PR_SL_VISOR_DIFFUSE: f32 = {:.3};\nconst PR_SL_GLASS_ROUGH: f32 = {:.3};\nconst PR_SL_WIDE_SHARE: f32 = {:.4};\nconst PR_SL_VF_N: u32 = {}u;\n\
         const PR_SL_LEDS: vec3<f32> = vec3<f32>({:.2}, {:.3}, {:.3});\n// the head's lens pitch, its lenses' plane and its visor's inside radius (m)\nconst PR_SL_LENS: vec3<f32> = vec3<f32>({:.4}, {:.4}, {:.4});\n\
         const PR_SL_PED_WIDE_SHARE: f32 = {:.3};\nconst PR_SL_HOT: vec3<f32> = vec3<f32>({:.3}, {:.2}, {:.2});\nconst PR_SL_SKY_BOUND: f32 = {:.2};\nconst PR_SL_STREET: vec3<f32> = vec3<f32>({:.3}, {:.3}, {:.3});\n\
         const PR_SL_UNLIT = array<vec3<f32>, 3>({}, {}, {});\nconst PR_SL_UNLIT_LUM: vec3<f32> = vec3<f32>({:.5}, {:.5}, {:.5});\nconst PR_SL_AO_MARK: f32 = {:.4};\n",
        signal_light(),
        1.0 / eo_look::phys::lux_per_unit(),
        p[0],
        p[1],
        v3(eo_sky::lights::ped_signal_color(0)),
        v3(eo_sky::lights::ped_signal_color(1)),
        SL_VISOR_RADIUS_M / SL_LENS_RADIUS_M,
        (SL_VISOR_MOUTH_Z_M - SL_LENS_PLANE_Z_M) / SL_LENS_RADIUS_M,
        (SL_VISOR_DOOR_Z_M - SL_LENS_PLANE_Z_M) / SL_LENS_RADIUS_M,
        SL_VISOR_CUT_MOUTH,
        SL_HOOD_DEPTH[0],
        SL_HOOD_DEPTH[1],
        SL_VISOR_DIFFUSE,
        SL_GLASS_ROUGH,
        SL_WIDE_SHARE,
        SL_VIEW_SAMPLES,
        SL_LEDS_ACROSS,
        SL_LED_DOT,
        SL_LED_FILL,
        SL_LENS_PITCH_M,
        SL_LENS_PLANE_Z_M,
        SL_VISOR_RADIUS_M,
        SL_PED_WIDE_SHARE,
        SL_HOT[0],
        SL_HOT[1],
        SL_HOT[2],
        SL_SKY_BOUND,
        SL_STREET[0],
        SL_STREET[1],
        SL_STREET[2],
        v3f(SL_UNLIT_ALBEDO[0].map(|v| v * signal_unlit_share())),
        v3f(SL_UNLIT_ALBEDO[1].map(|v| v * signal_unlit_share())),
        v3f(SL_UNLIT_ALBEDO[2].map(|v| v * signal_unlit_share())),
        SL_UNLIT_CELL_LUM[0],
        SL_UNLIT_CELL_LUM[1],
        SL_UNLIT_CELL_LUM[2],
        SL_AO_MARK
    ) + &signal_chroma_wgsl()
}

/// What building a `PropsGpu` needs from the renderer (clones: wgpu handles are shared).
#[derive(Clone)]
pub struct PropsInit {
    pub(crate) cluster_views: bool,
    /// First unused identity after all city object slots, including streamed arenas.
    pub first_prop_id: u32,
    pub(crate) grove_sources: Option<grove::Sources>,
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    pub main_bgl: wgpu::BindGroupLayout,
    pub shadow_views: wgpu::Buffer,
    pub late_bgl: wgpu::BindGroupLayout,
    pub rt_receivers: bool,
    pub sample_count: u32,
    pub debug_ids: bool,
}

/// the wire constants of `STREET_OVERHEAD` (street-overhead.js).
#[derive(Clone, Copy, Debug)]
pub struct WireLook {
    pub pixel_half_width_rad: f32,
    pub fade_near_m: f32,
    pub fade_far_m: f32,
    pub min_coverage: f32,
}

impl Default for WireLook {
    fn default() -> Self {
        // street-overhead.js STREET_OVERHEAD: pixelHalfWidthRad, fadeNearM, fadeFarM, minCoverage.
        Self { pixel_half_width_rad: 0.0014, fade_near_m: 140.0, fade_far_m: 205.0, min_coverage: 0.7 }
    }
}

/// (`--leaf-pbr`) the leaf pipeline (props_leaf_pbr.wgsl) and the mesh from which the camera
/// views' alpha-tested parts are routed to it (props_cull.wgsl `lp:`, `cull_source`).
struct LeafPbr {
    first: u32,
    cut: wgpu::RenderPipeline,
    cut_fade: wgpu::RenderPipeline,
}

/// Axis-aligned world-space bounding box of a resident group of prop instances
/// (plus the largest per-axis instance scale so model bounds expand conservatively).
#[derive(Clone, Copy, Debug)]
pub struct PropRegion {
    pub min: [f32; 3],
    pub max: [f32; 3],
    pub max_scale: f32,
}

impl PropRegion {
    pub fn from_instances(instances: &[GpuPropInstance]) -> Option<Self> {
        if instances.is_empty() {
            return None;
        }
        let (mut mn, mut mx, mut ms) = ([f32::MAX; 3], [f32::MIN; 3], 1.0f32);
        for inst in instances {
            for k in 0..3 {
                mn[k] = mn[k].min(inst.pos[k]);
                mx[k] = mx[k].max(inst.pos[k]);
                ms = ms.max(inst.scale[k].abs());
            }
        }
        Some(Self { min: mn, max: mx, max_scale: ms })
    }

    pub fn from_wires(wires: &[GpuWireSeg]) -> Option<Self> {
        if wires.is_empty() {
            return None;
        }
        let (mut mn, mut mx) = ([f32::MAX; 3], [f32::MIN; 3]);
        for w in wires {
            for p in [w.a, w.b] {
                for k in 0..3 {
                    mn[k] = mn[k].min(p[k]);
                    mx[k] = mx[k].max(p[k]);
                }
            }
        }
        Some(Self { min: mn, max: mx, max_scale: 1.0 })
    }

    pub fn union(self, other: Self) -> Self {
        Self {
            min: [self.min[0].min(other.min[0]), self.min[1].min(other.min[1]), self.min[2].min(other.min[2])],
            max: [self.max[0].max(other.max[0]), self.max[1].max(other.max[1]), self.max[2].max(other.max[2])],
            max_scale: self.max_scale.max(other.max_scale),
        }
    }
}

/// Conservative world-space bounds of resident prop instances separated by draw-distance class:
/// street/veg tiles (short/medium reach), `--yard-detail` fences/shrubs (up to `FENCE_FAR_M`),
/// moored boats (long reach, 3 km), and overhead wire segments.
#[derive(Clone, Copy, Debug, Default)]
pub struct ResidentPropBounds {
    pub street: Option<PropRegion>,
    pub yards: Option<PropRegion>,
    pub boats: Option<PropRegion>,
    pub wires: Option<PropRegion>,
}

pub(crate) fn prop_aabb_in_planes(min: [f32; 3], max: [f32; 3], planes: &[[f32; 4]; 6]) -> bool {
    for pl in planes {
        if pl[0] * pl[0] + pl[1] * pl[1] + pl[2] * pl[2] <= 1e-24 {
            continue;
        }
        let vx = if pl[0] >= 0.0 { max[0] } else { min[0] };
        let vy = if pl[1] >= 0.0 { max[1] } else { min[1] };
        let vz = if pl[2] >= 0.0 { max[2] } else { min[2] };
        if pl[0] * vx + pl[1] * vy + pl[2] * vz + pl[3] < 0.0 {
            return false;
        }
    }
    true
}

pub(crate) fn prop_aabb_dist(eye: glam::Vec3, min: [f32; 3], max: [f32; 3]) -> f32 {
    let cx = eye.x.clamp(min[0], max[0]);
    let cy = eye.y.clamp(min[1], max[1]);
    let cz = eye.z.clamp(min[2], max[2]);
    eye.distance(glam::Vec3::new(cx, cy, cz))
}

pub(crate) fn cascade_planes_from_vp(m: &[[f32; 4]; 4]) -> [[f32; 4]; 6] {
    let r0 = [m[0][0], m[1][0], m[2][0], m[3][0]];
    let r1 = [m[0][1], m[1][1], m[2][1], m[3][1]];
    let r2 = [m[0][2], m[1][2], m[2][2], m[3][2]];
    let r3 = [m[0][3], m[1][3], m[2][3], m[3][3]];
    let add = |a: [f32; 4], b: [f32; 4]| [a[0] + b[0], a[1] + b[1], a[2] + b[2], a[3] + b[3]];
    let sub = |a: [f32; 4], b: [f32; 4]| [a[0] - b[0], a[1] - b[1], a[2] - b[2], a[3] - b[3]];
    [add(r3, r0), sub(r3, r0), add(r3, r1), sub(r3, r1), r2, sub(r3, r2)]
}

/// (the resident lab) The props' draw pipelines, built together.
pub(crate) struct LabPropDraws {
    opaque: wgpu::RenderPipeline,
    cutout: wgpu::RenderPipeline,
    opaque_fade: wgpu::RenderPipeline,
    cutout_fade: wgpu::RenderPipeline,
    receivers: Option<[wgpu::RenderPipeline; 2]>,
    boat_glass: Option<(wgpu::RenderPipeline, u32)>,
    cut_prepass: Option<CutPrepass>,
    leaf_pbr: Option<LeafPbr>,
    more: Option<LabPropMore>,
}

/// (the resident lab) The props' other pipelines: the cull (plain, HZB), the sun casters
/// (plain, cutout, each with the slope bias), the wires' cull and draws, the falling leaves.
pub(crate) struct LabPropMore {
    cull_s: [wgpu::ComputePipeline; 3],
    cull_c: [wgpu::ComputePipeline; 3],
    shadow: [wgpu::RenderPipeline; 4],
    wire_cull: [wgpu::ComputePipeline; 2],
    wire: wgpu::RenderPipeline,
    wire_overlay: Option<wgpu::RenderPipeline>,
    leaf_fall: Option<wgpu::RenderPipeline>,
    /// the velocity pass (props, falling leaves), when it has been made.
    vel: Option<PropVel>,
}

impl PropsGpu {
    /// (the lab) The draw pipelines built again from the shader sources in force.
    pub(crate) fn lab_draws_build(&self) -> Option<LabPropDraws> {
        let more = self.lab_more.as_ref().map(|m| LabPropMore { vel: self.vel.get().and_then(|v| v.as_ref()).and_then(|_| self.init_velocity()), ..m() });
        self.lab_draws.as_ref().map(|b| LabPropDraws { more, ..b() })
    }

    /// (the lab) Draw with `p` from now on; returns the pipelines drawn with until now.
    pub(crate) fn lab_draws_swap(&mut self, p: LabPropDraws) -> LabPropDraws {
        use std::mem::replace as r;
        LabPropDraws {
            opaque: r(&mut self.opaque, p.opaque),
            cutout: r(&mut self.cutout, p.cutout),
            opaque_fade: r(&mut self.opaque_fade, p.opaque_fade),
            cutout_fade: r(&mut self.cutout_fade, p.cutout_fade),
            receivers: r(&mut self.receivers, p.receivers),
            boat_glass: r(&mut self.boat_glass, p.boat_glass),
            cut_prepass: r(&mut self.cut_prepass, p.cut_prepass),
            leaf_pbr: r(&mut self.leaf_pbr, p.leaf_pbr),
            more: p.more.map(|m| LabPropMore {
                cull_s: r(&mut self.cull_s, m.cull_s),
                cull_c: r(&mut self.cull_c, m.cull_c),
                shadow: [r(&mut self.shadow, m.shadow[0].clone()), r(&mut self.shadow_cut, m.shadow[1].clone()), r(&mut self.shadow_sloped, m.shadow[2].clone()), r(&mut self.shadow_cut_sloped, m.shadow[3].clone())],
                wire_cull: [r(&mut self.wire_cull_s, m.wire_cull[0].clone()), r(&mut self.wire_cull_c, m.wire_cull[1].clone())],
                wire: r(&mut self.wire_pipe, m.wire),
                wire_overlay: r(&mut self.wire_overlay_pipe, m.wire_overlay),
                leaf_fall: match (m.leaf_fall, self.leaf_fall.as_mut()) {
                    (Some(n), Some(lf)) => Some(r(&mut lf.pipe, n)),
                    (n, _) => n,
                },
                vel: match (m.vel, self.vel.get_mut()) {
                    (Some(n), Some(Some(v))) => Some(r(v, n)),
                    (n, _) => n,
                },
            }),
        }
    }
}

/// File captures always inspect the fixed-size command trailer. Candidate
/// data may be too large to copy or may fail independent page validation.
#[doc(hidden)]
pub struct FigBrickCapture {
    pub counters: serde_json::Value,
    pub payload: Option<Result<serde_json::Value>>,
}

/// A simulation phase already reduced to the packed prop uniform's precision.
#[derive(Clone, Copy)]
pub struct PropPhase(u32);

impl PropPhase {
    fn at(seconds: f64) -> Self {
        Self((seconds.rem_euclid(3600.0) as f32).to_bits())
    }

    fn load(bits: &AtomicU32) -> Self {
        Self(bits.load(Ordering::Relaxed))
    }

    fn store(self, bits: &AtomicU32) {
        bits.store(self.0, Ordering::Relaxed);
    }
}

#[test]
fn prop_phase_restores_the_last_fraction_of_an_hour_without_selecting_weather_time() {
    let clock = AtomicU32::new(0);
    PropPhase::at(3599.9999).store(&clock);
    let before = PropPhase::load(&clock);
    PropPhase::at(3600.0).store(&clock);
    assert_eq!(f32::from_bits(PropPhase::load(&clock).0), 0.0);
    before.store(&clock);
    assert_eq!(f32::from_bits(PropPhase::load(&clock).0), 3600.0);
}

pub struct PropsGpu {
    piece_pages: Option<loose_pages::Pages>,
    piece_fallback: &'static str,
    enabled: AtomicBool,
    active: AtomicBool,
    cam_in_range: AtomicBool,
    shadow_in_range: AtomicBool,
    wires_in_range: AtomicBool,
    close_boats_in_range: AtomicBool,
    camera_late: AtomicBool,
    high_water: AtomicU32,
    wire_high_water: AtomicU32,
    wires_active: AtomicBool,
    resident_bounds: Mutex<Option<ResidentPropBounds>>,
    max_street_reach_m: f32,
    max_street_extent_m: f32,
    max_yard_reach_m: f32,
    max_yard_extent_m: f32,
    max_boat_reach_m: f32,
    max_boat_extent_m: f32,
    features: AtomicU32,
    /// The model whose instances lie on the ground's plane (`set_grade_model`; u32::MAX: none).
    grade_model: AtomicU32,
    time_bits: AtomicU32,
    pub mesh_count: u32,
    pub model_count: u32,
    models: wgpu::Buffer,
    kinds: crate::prop_kinds::Kinds,
    indirect_count: bool,
    vbuf: wgpu::Buffer,
    ibuf: wgpu::Buffer,
    foliage: Option<crate::rigid_vegetation::population::Population>,
    foliage_failure: Option<String>,
    grove: Option<grove::Runtime>,
    grove_transmission: bool,
    instances: wgpu::Buffer,
    /// the visible words (the page cull reads them).
    visible_words: wgpu::Buffer,
    lamps: wgpu::Buffer,
    fig_poses: Option<crate::rigid_vegetation::draw::Poses>,
    brick_raster: Option<crate::cluster_draw::brick::Raster>,
    params_s: wgpu::Buffer,
    params_c: wgpu::Buffer,
    frame: wgpu::Buffer,
    counts: wgpu::Buffer,
    cmds: wgpu::Buffer,
    list_counts: wgpu::Buffer,
    /// The 12 compacted lists in the count emulation (no MULTI_DRAW_INDIRECT_COUNT), registered at attach.
    counted: std::sync::OnceLock<crate::counted::CountedLists>,
    /// the meshes the cascade lists can name (shadow_bounds.rs).
    casters_seen: Option<std::sync::Mutex<crate::shadow_bounds::PropCasters>>,
    /// (`--posed-page-cull`) the pages' lists, and the bind group their draws read them by.
    page_cull: Option<(crate::props_page_cull::PageCull, wgpu::BindGroup)>,
    stats: wgpu::Buffer,
    cull_bg_s: wgpu::BindGroup,
    cull_bg_c: wgpu::BindGroup,
    cull_s: [wgpu::ComputePipeline; 3],
    cull_c: [wgpu::ComputePipeline; 3],
    /// Workgroups of the cull's `offsets` step: one per view (props_cull.wgsl), or one for
    /// `offsets_large` (the serial fallback).
    offsets_groups: u32,
    draw_bg: wgpu::BindGroup,
    /// group 0 again with the CC0 scanned sets in bindings 17-20 and 22 (once they are on the
    /// GPU, `bind_cc0`): the tree basins' soil (props_draw.wgsl `pr_basin`).
    draw_bg_cc0: std::sync::OnceLock<wgpu::BindGroup>,
    draw_parts: DrawParts,
    /// the CC0 switches the props' frame carries (`set_cc0_run`; 0 until `bind_cc0`).
    cc0_run: AtomicU32,
    data_bg: wgpu::BindGroup,
    view_bg: wgpu::BindGroup,
    opaque: wgpu::RenderPipeline,
    cutout: wgpu::RenderPipeline,
    opaque_fade: wgpu::RenderPipeline,
    /// Opaque list and its cross-fade pair, using the city's attached G-buffer.
    receivers: Option<[wgpu::RenderPipeline; 2]>,
    boat_glass: Option<(wgpu::RenderPipeline, u32)>,
    cutout_fade: wgpu::RenderPipeline,
    /// (lab toggle `prop_cut_prepass`) the cutout lists' depth prepass and Equal-depth shading; None unless asked.
    cut_prepass: Option<CutPrepass>,
    shadow: wgpu::RenderPipeline,
    shadow_cut: wgpu::RenderPipeline,
    shadow_sloped: wgpu::RenderPipeline,
    shadow_cut_sloped: wgpu::RenderPipeline,
    /// (`--leaf-pbr`) the arbor leaves' pipelines and the first routed mesh; None without.
    leaf_pbr: Option<LeafPbr>,
    /// (the resident lab) the draw pipelines' builder, kept.
    lab_draws: Option<Box<dyn Fn() -> LabPropDraws + Send + Sync>>,
    /// (the resident lab) the cull's, sun casters', wires' and falling leaves' builder, kept.
    lab_more: Option<Box<dyn Fn() -> LabPropMore + Send + Sync>>,
    /// (`--leaf-fall`) the falling leaves; None without.
    leaf_fall: Option<LeafFall>,
    // wires.
    wires: wgpu::Buffer,
    wire_args: wgpu::Buffer,
    wire_cull_s: wgpu::ComputePipeline,
    wire_cull_c: wgpu::ComputePipeline,
    wire_cull_bg_s: wgpu::BindGroup,
    wire_cull_bg_c: wgpu::BindGroup,
    wire_draw_bg: wgpu::BindGroup,
    wire_pipe: wgpu::RenderPipeline,
    /// (`--taa-polish`) Post-resolve analytic tent-CDF street wire overlay pipeline (unjittered, `ColorWrites::COLOR`).
    wire_overlay_pipe: Option<wgpu::RenderPipeline>,
    wire_look: WireLook,
    // lamp lights for the night lighting (kept, not read yet).
    lights: wgpu::Buffer,
    /// (lighting) the buffers and group 2 the lamp and headlight shadow maps' prop casters read.
    pub(crate) casters: crate::light_shadow::Casters,
    light_count: wgpu::Buffer,
    timing: Mutex<Option<(wgpu::QuerySet, u32)>>,
    alpha_test: f32,
    lens_scale: Mutex<f32>,
    face_count: u32,
    dome: [f32; 4],
    /// (`--rt-reflect`, `--glass-rt`) cooked prop models for `RtScene::set_prop_library` (None when RT off).
    rt_lib: Option<crate::rt_scene::RtDynLibrary>,
    /// (`--rt-shadows`, rt_leaf.rs) every drawn crown's leaf cards for `RtScene::set_leaf_library`,
    /// taken once (None without `--rt-shadows` or RT).
    rt_leaf: Mutex<Option<crate::rt_leaf::RtLeafLibrary>>,
    rt_wind: Option<crate::rt_scene::wind::Gpu>,
    posed_trace: Mutex<Option<crate::rt_scene::posed::Input>>,
    /// Number of bound 4K/2K BC7 hero-prop PBR layers (`pr.extra.w`; `0` when `--no-photoreal` or stand-in).
    hero_layers: u32,
    device: wgpu::Device,
    main_bgl: wgpu::BindGroupLayout,
    data_bgl: wgpu::BindGroupLayout,
    sample_count: u32,
    debug_ids: bool,
    pub(crate) prop_types: String,
    vel_state: Mutex<PrVelState>,
    vel: std::sync::OnceLock<Option<PropVel>>,
    /// GPU bytes allocated here.
    pub bytes: u64,
}

/// Upload cached 4K (or 2K with `--no-cc0-4k`) BC7 hero-prop PBR texture arrays (`pr_hero_albedo`,
/// `pr_hero_normal`, `pr_hero_orm`) when `SF_PHOTOREAL` or `--tag-materials` is active and BC
/// compression is supported. Returns `(views[3], hero_layer_count, vram_bytes)`.
fn hero_bc7_arrays(d: &wgpu::Device, q: &wgpu::Queue, lib: &PropLibrary) -> ([wgpu::TextureView; 3], u32, u64) {
    let view = |t: &wgpu::Texture| t.create_view(&wgpu::TextureViewDescriptor { dimension: Some(wgpu::TextureViewDimension::D2Array), ..Default::default() });
    let stand_in = || {
        let t = d.create_texture(&wgpu::TextureDescriptor {
            label: Some("prop-hero-stand-in"),
            size: wgpu::Extent3d { width: 1, height: 1, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let v = view(&t);
        ([v.clone(), v.clone(), v], 0u32, 0u64)
    };
    if !(crate::look::shader_features().photoreal || crate::pbr_pipeline::tag_materials())
        || !d.features().contains(wgpu::Features::TEXTURE_COMPRESSION_BC)
        || lib.hero_pbr.is_empty()
    {
        return stand_in();
    }
    let Some(repo) = lib.hero_repo.clone().or_else(|| eo_data::DataPaths::discover().ok().map(|p| p.repo_root)) else {
        return stand_in();
    };
    let cache_dir = lib.hero_cache.clone().unwrap_or_else(eo_assets::default_cache_dir);
    let res = eo_assets::cc0::material_res();
    let cooked: Vec<Result<crate::props_lib::CookedHeroPbr>> = std::thread::scope(|s| {
        let handles: Vec<_> = lib
            .hero_pbr
            .iter()
            .map(|asset| {
                let repo = &repo;
                let cache_dir = &cache_dir;
                s.spawn(move || crate::props_lib::cook_or_load_hero_pbr(repo, Some(cache_dir), asset, res))
            })
            .collect();
        handles.into_iter().map(|h| h.join().unwrap_or_else(|_| Err(anyhow!("hero BC7 worker panicked")))).collect()
    });
    let mut ready = Vec::with_capacity(cooked.len());
    for (idx, item) in cooked.into_iter().enumerate() {
        match item {
            Ok(c) => ready.push(c),
            Err(e) => {
                eprintln!("props: hero BC7 {} unavailable ({e:#}); falling back to 512/256 arrays", lib.hero_pbr[idx].label);
                return stand_in();
            }
        }
    }
    let layers = ready.len() as u32;
    let mips = crate::props_lib::hero_mip_count(res);
    let formats = [
        ("prop-hero-albedo", wgpu::TextureFormat::Bc7RgbaUnormSrgb),
        ("prop-hero-normal", wgpu::TextureFormat::Bc7RgbaUnorm),
        ("prop-hero-orm", wgpu::TextureFormat::Bc7RgbaUnorm),
    ];
    let textures = std::array::from_fn::<_, 3, _>(|ch| {
        let (label, format) = formats[ch];
        let t = d.create_texture(&wgpu::TextureDescriptor {
            label: Some(label),
            size: wgpu::Extent3d { width: res, height: res, depth_or_array_layers: layers },
            mip_level_count: mips,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        for (layer, item) in ready.iter().enumerate() {
            let mut offset = 0usize;
            for mip in 0..mips {
                let r = res >> mip;
                let len = eo_assets::bc::bc7_bytes(r, r);
                let blocks = r / 4;
                q.write_texture(
                    wgpu::TexelCopyTextureInfo { texture: &t, mip_level: mip, origin: wgpu::Origin3d { x: 0, y: 0, z: layer as u32 }, aspect: wgpu::TextureAspect::All },
                    &item.channels[ch][offset..offset + len],
                    wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(blocks * 16), rows_per_image: Some(blocks) },
                    wgpu::Extent3d { width: r, height: r, depth_or_array_layers: 1 },
                );
                offset += len;
            }
        }
        t
    });
    let bytes = 3 * crate::props_lib::hero_bc7_chain_bytes(res) as u64 * layers as u64;
    ([view(&textures[0]), view(&textures[1]), view(&textures[2])], layers, bytes)
}

fn texture_array_normal_orm(
    d: &wgpu::Device,
    q: &wgpu::Queue,
    res: u32,
    normals: &[&[u8]],
    orms: &[&[u8]],
) -> (wgpu::Texture, u64, wgpu::Texture, u64) {
    let mips = res.ilog2() + 1;
    let n = normals.len().max(1) as u32;
    let make_tex = |label: &str| {
        d.create_texture(&wgpu::TextureDescriptor {
            label: Some(label),
            size: wgpu::Extent3d { width: res, height: res, depth_or_array_layers: n },
            mip_level_count: mips,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        })
    };
    let t_nor = make_tex("prop-normal");
    let t_orm = make_tex("prop-orm");
    let filter = if crate::look::shader_features().physical_materials { MipFilter::Orm } else { MipFilter::Linear };
    for (layer, (n_data, o_data)) in normals.iter().zip(orms.iter()).enumerate() {
        let (n_chain, o_chain) = crate::authored::mip_chain_normal_orm_with_filter(n_data, o_data, res as usize, filter);
        for mip in 0..(mips as usize).min(n_chain.len()).min(o_chain.len()) {
            let r = (res >> mip).max(1);
            let layout = wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(r * 4), rows_per_image: Some(r) };
            let extent = wgpu::Extent3d { width: r, height: r, depth_or_array_layers: 1 };
            q.write_texture(
                wgpu::TexelCopyTextureInfo { texture: &t_nor, mip_level: mip as u32, origin: wgpu::Origin3d { x: 0, y: 0, z: layer as u32 }, aspect: wgpu::TextureAspect::All },
                &n_chain[mip],
                layout,
                extent,
            );
            q.write_texture(
                wgpu::TexelCopyTextureInfo { texture: &t_orm, mip_level: mip as u32, origin: wgpu::Origin3d { x: 0, y: 0, z: layer as u32 }, aspect: wgpu::TextureAspect::All },
                &o_chain[mip],
                layout,
                extent,
            );
        }
    }
    let bytes = (0..mips).map(|m| ((res >> m).max(1) as u64).pow(2) * 4).sum::<u64>() * n as u64;
    (t_nor, bytes, t_orm, bytes)
}

use crate::authored::MipFilter;

fn texture_array(d: &wgpu::Device, q: &wgpu::Queue, label: &str, filter: MipFilter, res: u32, layers: &[&[u8]], keep_alpha_coverage: Option<(&[usize], f32)>) -> (wgpu::Texture, u64) {
    let format = if filter == MipFilter::Color { wgpu::TextureFormat::Rgba8UnormSrgb } else { wgpu::TextureFormat::Rgba8Unorm };
    let mips = res.ilog2() + 1;
    let n = layers.len().max(1) as u32;
    let t = d.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d { width: res, height: res, depth_or_array_layers: n },
        mip_level_count: mips,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    for (layer, data) in layers.iter().enumerate() {
        let mut chain = crate::authored::filtered_mips(data, res as usize, filter);
        // alpha-tested foliage keeps its mip 0 coverage at every mip
        // (else the crowns thin out with distance as the alpha averages down).
        if let Some((ls, test)) = keep_alpha_coverage {
            if ls.contains(&layer) {
                preserve_coverage(&mut chain, res as usize, test);
            }
        }
        for (mip, level) in chain.iter().enumerate().take(mips as usize) {
            let r = (res >> mip).max(1);
            q.write_texture(
                wgpu::TexelCopyTextureInfo { texture: &t, mip_level: mip as u32, origin: wgpu::Origin3d { x: 0, y: 0, z: layer as u32 }, aspect: wgpu::TextureAspect::All },
                level,
                wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(r * 4), rows_per_image: Some(r) },
                wgpu::Extent3d { width: r, height: r, depth_or_array_layers: 1 },
            );
        }
    }
    let bytes = (0..mips).map(|m| ((res >> m).max(1) as u64).pow(2) * 4).sum::<u64>() * n as u64;
    (t, bytes)
}

/// (`--arbor` & park botanical cards) the albedo array's layers whose alpha keeps its mip 0
/// coverage at every mip (`texture_array`): every alpha-cutout layer, surviving `.eopl` cache
/// reload via `lib.materials`. The traced sun shadow's leaf masks read the same set
/// (rt_leaf.rs), so their cutout is the shadow cascades'.
pub(crate) fn coverage_layers(lib: &crate::props_lib::PropLibrary) -> Vec<usize> {
    let mut cov_layers: Vec<usize> = lib.arbor.as_ref().map(|a| a.layers.iter().map(|&l| l as usize).collect()).unwrap_or_default();
    for m in &lib.materials {
        if (m.flags & (crate::props_lib::P_TEX | crate::props_lib::P_CUT)) == (crate::props_lib::P_TEX | crate::props_lib::P_CUT)
            && (m.flags & crate::props_lib::P_BIG) == 0
            && m.layer > 0
            && (m.layer as usize) < lib.layers.len()
        {
            let l = m.layer as usize;
            if !cov_layers.contains(&l) {
                cov_layers.push(l);
            }
        }
    }
    cov_layers
}

/// scale each mip's alpha so the fraction of texels passing `test` equals mip 0's
/// (the standard coverage-preserving alpha mip fix, bisection on the scale).
pub(crate) fn preserve_coverage(chain: &mut [Vec<u8>], res: usize, test: f32) {
    let cov = |m: &[u8], s: f32| m.chunks_exact(4).filter(|p| (p[3] as f32 / 255.0 * s) >= test).count() as f32 / (m.len() / 4).max(1) as f32;
    let target = cov(&chain[0], 1.0);
    for (k, m) in chain.iter_mut().enumerate().skip(1) {
        if (res >> k) < 4 {
            break;
        }
        let (mut lo, mut hi) = (0.25f32, 4.0f32);
        for _ in 0..12 {
            let mid = (lo + hi) / 2.0;
            if cov(m, mid) < target {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        let s = (lo + hi) / 2.0;
        for p in m.chunks_exact_mut(4) {
            p[3] = (p[3] as f32 * s).round().clamp(0.0, 255.0) as u8;
        }
    }
}

/// Both instance libraries have an analytic sky and a zero SH stand-in.
/// The shared VT variant spends exactly that storage slot on the city's
/// page table. A writable placeholder cannot alias the layer table.
pub(super) enum InstanceTable {
    Probe(wgpu::Buffer),
    Pages(wgpu::Buffer),
}

impl InstanceTable {
    pub(super) fn new(d: &wgpu::Device, probe: &wgpu::Buffer) -> Self {
        if crate::virtual_texture::shared_city() {
            Self::Pages(d.create_buffer(&wgpu::BufferDescriptor {
                label: Some("instance-vt-stand-in"),
                size: crate::virtual_texture::layout().bytes() + 16,
                usage: wgpu::BufferUsages::STORAGE,
                mapped_at_creation: false,
            }))
        } else {
            Self::Probe(probe.clone())
        }
    }

    /// Only this library's writable fallback. The resident page table
    /// belongs to the shared CC0 resources and is counted there.
    pub(super) fn page_bytes(&self) -> u64 {
        match self {
            Self::Pages(buffer) => buffer.size(),
            Self::Probe(_) => 0,
        }
    }

    pub(super) fn layout(&self) -> wgpu::BindGroupLayoutEntry {
        let probe = matches!(self, Self::Probe(_));
        wgpu::BindGroupLayoutEntry {
            binding: if probe { 16 } else { 21 },
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: probe },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        }
    }

    fn entry<'a>(&'a self, cc0: Option<&'a crate::cc0::Bind>) -> wgpu::BindGroupEntry<'a> {
        let table = match self {
            Self::Probe(probe) => probe,
            Self::Pages(dummy) => cc0.map_or(dummy, |b| &b.mats),
        };
        wgpu::BindGroupEntry { binding: self.layout().binding, resource: table.as_entire_binding() }
    }
}

/// What the props' and agents' group 0 binds, kept so it can be bound again with the CC0 sets.
pub(super) struct DrawParts {
    /// Only vehicle materials reference the optional extension atlas.
    pub(super) gltf_maps: Option<wgpu::TextureView>,
    pub(super) layout: wgpu::BindGroupLayout,
    pub(super) frame: wgpu::Buffer,
    pub(super) objects: wgpu::Buffer,
    pub(super) materials: wgpu::Buffer,
    pub(super) kit: [wgpu::TextureView; 3],
    pub(super) sampler: wgpu::Sampler,
    pub(super) probe: wgpu::TextureView,
    pub(super) table: InstanceTable,
    /// the CC0 stand-ins: a one-texel array and a small table.
    pub(super) cc0_tex: wgpu::TextureView,
    pub(super) cc0_layers: wgpu::Buffer,
}

impl DrawParts {
    pub(super) fn bind(&self, d: &wgpu::Device, label: &str, cc0: Option<(&crate::cc0::Bind, &wgpu::Sampler)>) -> wgpu::BindGroup {
        fn tv(binding: u32, v: &wgpu::TextureView) -> wgpu::BindGroupEntry<'_> {
            wgpu::BindGroupEntry { binding, resource: wgpu::BindingResource::TextureView(v) }
        }
        let (mat, samp, layers) = match cc0 {
            Some((b, s)) => (b.mat.each_ref(), s, &b.layers),
            None => ([&self.cc0_tex, &self.cc0_tex, &self.cc0_tex], &self.sampler, &self.cc0_layers),
        };
        let mut entries = vec![
            wgpu::BindGroupEntry { binding: 0, resource: self.frame.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 1, resource: self.objects.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 2, resource: self.materials.as_entire_binding() },
            tv(3, &self.kit[0]),
            tv(4, &self.kit[1]),
            tv(5, &self.kit[2]),
            wgpu::BindGroupEntry { binding: 6, resource: wgpu::BindingResource::Sampler(&self.sampler) },
            tv(14, &self.probe),
            wgpu::BindGroupEntry { binding: 15, resource: wgpu::BindingResource::Sampler(&self.sampler) },
            self.table.entry(cc0.map(|(b, _)| b)),
            tv(17, mat[0]),
            tv(18, mat[1]),
            tv(19, mat[2]),
            wgpu::BindGroupEntry { binding: 20, resource: wgpu::BindingResource::Sampler(samp) },
            wgpu::BindGroupEntry { binding: 22, resource: layers.as_entire_binding() },
        ];
        if let Some(view) = &self.gltf_maps {
            entries.push(tv(42, view));
        }
        d.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(label),
            layout: &self.layout,
            entries: &entries,
        })
    }

    /// Props group 0 bind group: includes the 1K CC0 decal & micro-detail arrays at bindings 23..25.
    pub(super) fn bind_with_decals(
        &self,
        d: &wgpu::Device,
        label: &str,
        cc0: Option<(&crate::cc0::Bind, &wgpu::Sampler)>,
    ) -> wgpu::BindGroup {
        fn tv(binding: u32, v: &wgpu::TextureView) -> wgpu::BindGroupEntry<'_> {
            wgpu::BindGroupEntry { binding, resource: wgpu::BindingResource::TextureView(v) }
        }
        let (mat, dec, samp, layers) = match cc0 {
            Some((b, s)) => (b.mat.each_ref(), b.decal.each_ref(), s, &b.layers),
            None => ([&self.cc0_tex, &self.cc0_tex, &self.cc0_tex], [&self.cc0_tex, &self.cc0_tex, &self.cc0_tex], &self.sampler, &self.cc0_layers),
        };
        d.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(label),
            layout: &self.layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: self.frame.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: self.objects.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: self.materials.as_entire_binding() },
                tv(3, &self.kit[0]),
                tv(4, &self.kit[1]),
                tv(5, &self.kit[2]),
                wgpu::BindGroupEntry { binding: 6, resource: wgpu::BindingResource::Sampler(&self.sampler) },
                tv(14, &self.probe),
                wgpu::BindGroupEntry { binding: 15, resource: wgpu::BindingResource::Sampler(&self.sampler) },
                self.table.entry(cc0.map(|(b, _)| b)),
                tv(17, mat[0]),
                tv(18, mat[1]),
                tv(19, mat[2]),
                wgpu::BindGroupEntry { binding: 20, resource: wgpu::BindingResource::Sampler(samp) },
                wgpu::BindGroupEntry { binding: 22, resource: layers.as_entire_binding() },
                tv(23, dec[0]),
                tv(24, dec[1]),
                tv(25, dec[2]),
            ],
        })
    }
}

/// Standard fast offsets capacity (props_cull.wgsl `PR_MESH_MAX`). The survey
/// path can specialize the same per-view scan for a larger library at load time.
pub const PROP_MESH_MAX: u32 = 2048;
/// The views the cull writes (props_types.wgsl `PR_VIEWS`: the camera, three cascades and
/// the camera's cross-fade pair): the offsets pass's workgroups, one a view.
pub const PROP_CULL_VIEWS: u32 = 6;
/// The offsets pass's workgroup memory (bytes, each view's workgroup): props_cull.wgsl
/// `pr_wg` (`PROP_MESH_MAX`), `pr_wg_total` (1) and `pr_wg_blk` (256-thread scan scratch),
/// u32 each (9,220 bytes, under WebGPU's 16 KB floor).
pub const PROP_CULL_WG_BYTES: u32 = (PROP_MESH_MAX + 1 + 256) * 4;
/// The workgroup memory Apple's GPUs give a compute pass (bytes): the cull's ceiling.
pub const PROP_CULL_WG_CEILING: u32 = 32 * 1024;

/// One workgroup per view. Round the mesh table to a whole number of slots
/// per lane and account for the 256-word scan scratch and padded total.
fn offsets_capacity(meshes: u32, natural: bool, storage: u32) -> Option<u32> {
    if meshes <= PROP_MESH_MAX {
        return Some(PROP_MESH_MAX);
    }
    if !natural || meshes > 1 << 12 {
        return None;
    }
    let capacity = meshes.next_multiple_of(256);
    let bytes = ((capacity + 256 + 1) * 4).next_multiple_of(16);
    (bytes <= storage.min(PROP_CULL_WG_CEILING)).then_some(capacity)
}

fn offsets_source(lp_first: Option<u32>, ti: bool, glass: bool, capacity: Option<u32>) -> String {
    let mut body = cull_source(lp_first, ti);
    match capacity {
        Some(cap) if cap > PROP_MESH_MAX => {
            let chunk = cap / 256;
            let rest = marker_select(&body, "stock", false);
            body = format!("const PR_MESH_MAX: u32 = {cap}u;\nconst PR_CHUNK: u32 = {chunk}u;\nvar<workgroup> pr_wg: array<u32, {cap}>;\n{rest}");
        }
        None => body.push_str(&marker_select(crate::wgsl!("props_offsets_large.wgsl"), "lp", lp_first.is_some())),
        _ => {}
    }
    marker_select(&body, "mg", glass)
}

/// (`--tree-impostors`) Whether the cull ends a model's camera draw where its impostor takes
/// over. The regional view draws no impostors, so its models keep their own draw distance.
pub(crate) fn camera_ends(models: &[crate::props_lib::GpuPropModel], regional: bool) -> bool {
    !regional && models.iter().any(|m| m.cast[2] != 0)
}

pub(super) static SURVEY_LIMITS: std::sync::OnceLock<wgpu::Limits> = std::sync::OnceLock::new();

/// First successful device's limits, for the props loader running off the render thread.
/// PropsGpu::new checks the actual device again in case it was replaced.
pub fn survey_limits() -> Option<&'static wgpu::Limits> {
    SURVEY_LIMITS.get()
}

/// Check the cooked library before committing to survey tree placements. Light shadows
/// bind the full vertex and index buffers as storage, so both device limits apply.
pub fn check_survey_buffers(lib: &PropLibrary, limits: &wgpu::Limits) -> Result<()> {
    if lib.models.len() <= crate::props_lib2::SURVEY_BASE as usize {
        return Ok(());
    }
    let vertices = std::mem::size_of_val(lib.vertices.as_slice()) as u64;
    let indices = std::mem::size_of_val(lib.indices.as_slice()) as u64;
    check_survey_sizes(vertices, indices, limits)
}

fn check_survey_sizes(vertices: u64, indices: u64, limits: &wgpu::Limits) -> Result<()> {
    let limit = limits.max_buffer_size.min(u64::from(limits.max_storage_buffer_binding_size));
    for (what, bytes) in [("vertices", vertices), ("indices", indices)] {
        if bytes > limit {
            return Err(anyhow!("props {what} with survey trees need {bytes} B, device limit {limit} B. Try --no-photoreal-trees"));
        }
    }
    Ok(())
}

#[test]
fn survey_buffers_respect_allocation_and_storage_limits() {
    let mut limits = wgpu::Limits { max_buffer_size: 128, max_storage_buffer_binding_size: 64, ..Default::default() };
    check_survey_sizes(64, 64, &limits).unwrap();
    assert!(check_survey_sizes(96, 64, &limits).is_err());
    limits.max_buffer_size = 32;
    assert!(check_survey_sizes(32, 36, &limits).is_err());
}

impl PropsGpu {
    /// Build on any thread (pipelines, buffers, texture mips): `init` from `Renderer::props_init`.
    pub fn new(pi: &PropsInit, lib: &PropLibrary) -> Result<Self> {
        Self::build(pi, lib, false)
    }

    /// (`--planet-trees`) The regional view's instances: nothing is cooked for the ray
    /// scene, and no model leaves the camera for an impostor, which that view never draws.
    pub(crate) fn new_regional(pi: &PropsInit, lib: &PropLibrary) -> Result<Self> {
        Self::build(pi, lib, true)
    }

    fn build(pi: &PropsInit, lib: &PropLibrary, regional: bool) -> Result<Self> {
        let d = &pi.device;
        let q = &pi.queue;
        let (sample_count, debug_ids, late_bgl) = (pi.sample_count, pi.debug_ids, &pi.late_bgl);
        check_survey_buffers(lib, &d.limits())?;
        let mesh_count = lib.meshes.len() as u32;
        // A cull record packs the mesh into its upper 12 bits and the instance slot into 20.
        // INSTANCE_CAPACITY is below 2^20, so even the last mesh cannot collide with PR_NONE.
        if mesh_count == 0 || mesh_count > 1 << 12 {
            return Err(anyhow!("props library has {mesh_count} meshes (1..=4096 supported)"));
        }
        if mesh_count <= PROP_MESH_MAX {
            let wg_bytes = PROP_CULL_WG_BYTES; // props_cull.wgsl `pr_wg`, `pr_wg_total` and `pr_wg_tail`
            if d.limits().max_compute_workgroup_storage_size < wg_bytes {
                return Err(anyhow!("the props cull needs {wg_bytes} bytes of compute workgroup storage (props_cull.wgsl `offsets`); the device gives {}", d.limits().max_compute_workgroup_storage_size));
            }
        }
        let indirect_count = d.features().contains(wgpu::Features::MULTI_DRAW_INDIRECT_COUNT);
        use wgpu::BufferUsages as U;
        let init = |label: &str, bytes: &[u8], usage: wgpu::BufferUsages| {
            let contents: Vec<u8> = if bytes.is_empty() { vec![0u8; 16] } else { bytes.to_vec() };
            d.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: Some(label), contents: &contents, usage })
        };
        let empty = |label: &str, size: u64, usage: wgpu::BufferUsages| d.create_buffer(&wgpu::BufferDescriptor { label: Some(label), size: size.max(16).next_multiple_of(16), usage, mapped_at_creation: false });
        // (also read as storage by the lamp and headlight shadow maps' casters, light_shadow.rs,
        // and as BLAS input when hardware RT is enabled)
        let rt_on = !regional && crate::rt_scene::wanted() && d.features().contains(wgpu::Features::EXPERIMENTAL_RAY_QUERY);
        let blas_input = if rt_on { U::BLAS_INPUT } else { U::empty() };
        use crate::rigid_vegetation::population::{Population, Prepared};
        let (packed, foliage_failure) = if crate::rigid_vegetation::foliage_enabled() {
            match Prepared::cook(lib, &d.limits()) {
                Ok(geometry) => (Some(geometry), None),
                Err(e) => {
                    eprintln!("startup: plant pages rejected, retaining original prop draws ({e:#})");
                    (None, Some(format!("{e:#}")))
                }
            }
        } else { (None, None) };
        let dynamic = if packed.is_some() { U::COPY_DST } else { U::empty() };
        let index_words = packed.as_ref().map_or(&lib.indices, |p| &p.indices);
        let big_ok = !lib.big_layers.is_empty()
            && lib.big_layers.iter().all(|l| l.len() == (crate::props_lib::BIG_RES as usize).pow(2) * 4);
        let vbytes = bytemuck::cast_slice(&lib.vertices);
        let ibytes = bytemuck::cast_slice(index_words);
        let vusage = U::VERTEX | U::STORAGE | blas_input;
        let iusage = U::INDEX | U::STORAGE | blas_input | dynamic;
        // The two immutable libraries can share an index arena. Preserve the
        // source and streamed plant addresses, including the entire grove tail.
        let mut piece_fallback = if regional { "regional prop library" }
            else if !pi.cluster_views { "cluster views inactive" }
            else if !loose_props() { "breakaway props disabled" }
            else if d.limits().max_storage_buffers_per_shader_stage < 8 { "insufficient storage bindings" }
            else { "" };
        let catalogue = piece_fallback.is_empty().then(|| loose_pages::Catalogue::new(
            packed.as_ref().map_or(&lib.models, |p| &p.models),
            packed.as_ref().map_or(&lib.meshes, |p| &p.meshes),
            &lib.vertices, index_words, d.limits().max_storage_buffer_binding_size as usize / 8,
        )).flatten();
        let index_arena = |tail: usize| {
            let pool = catalogue.as_ref().and_then(|c| c.pool(d, index_words, tail));
            let bytes = pool.as_ref().map_or(tail, |p| p.index_bytes() as usize - ibytes.len());
            if pool.is_some()
                && let Some(buffer) = grove::Arena::buffer(d, "prop-indices", ibytes, bytes, iusage) {
                return Some((buffer, pool));
            }
            if tail == 0 { return Some((init("prop-indices", ibytes, iusage), None)); }
            grove::Arena::buffer(d, "prop-indices", ibytes, tail, iusage).map(|b| (b, None))
        };
        let grove_buffers = pi.grove_sources.as_ref().filter(|_| packed.is_some()).and_then(|sources| {
            let arena = grove::Arena::prepare(sources, lib, index_words.len(), big_ok, &d.limits())?;
            let (vtail, itail) = arena.tails();
            let v = grove::Arena::buffer(d, "prop-vertices", vbytes, vtail, vusage)?;
            Some((v, index_arena(itail)?, Some(arena)))
        });
        let (vbuf, (ibuf, piece_pool), mut grove_arena) = grove_buffers.unwrap_or_else(|| {
            if pi.grove_sources.is_some() {
                eprintln!("startup: grove arena admission failed, retaining original near draws");
            }
            (init("prop-vertices", vbytes, vusage), index_arena(0).expect("ordinary prop indices"), None)
        });
        if piece_pool.is_none() && piece_fallback.is_empty() {
            piece_fallback = if catalogue.is_none() { "no eligible opaque rigid ranges" } else { "index page budget unavailable" };
        }
        let rt_lib = rt_on.then(|| lib.build_rt_library());
        let mut wind = (rt_on && crate::look::shader_features().rt_wind_leaf_shadows)
            .then(crate::rt_scene::wind::Catalog::default);
        let rt_leaf = (rt_on && crate::rt_leaf::enabled()).then(|| crate::rt_leaf::build_with_wind(lib, wind.as_mut()));
        let meshes = init("prop-meshes", bytemuck::cast_slice(packed.as_ref().map_or(&lib.meshes, |p| &p.meshes)), U::STORAGE | dynamic);
        let model_table = packed.as_ref().map_or(&lib.models, |p| &p.models);
        let models = init("prop-models", bytemuck::cast_slice(model_table), U::STORAGE | U::COPY_DST);
        let kinds = crate::prop_kinds::Kinds::new(model_table);
        // streamed plant pages rewrite their mesh records, so every mesh may then have both parts
        let casters_seen = crate::shadow_bounds::asked().then(|| {
            std::sync::Mutex::new(crate::shadow_bounds::PropCasters::new(
                model_table.iter().map(|m| (m.meshes, m.cast)),
                if packed.is_some() { vec![[true; 2]; lib.meshes.len()] } else { lib.meshes.iter().map(|m| [m.count > 0, m.cut_count > 0]).collect() },
            ))
        });
        let page_bounds = crate::props_page_cull::for_shadow_views(&pi.shadow_views).then(|| crate::props_page_cull::model_bounds(lib)).flatten();
        let foliage = packed.map(|p| Population::new(d, p.stream));
        let next_prop_id = grove_arena.as_mut().map_or(pi.first_prop_id, |g| g.reserve_assemblies(pi.first_prop_id));
        let material_rows = grove_arena.as_ref().map_or(&lib.materials, |g| &g.materials);
        let materials = init("prop-materials", bytemuck::cast_slice(material_rows), U::STORAGE);
        let faces = init("prop-faces", bytemuck::cast_slice(&lib.faces), U::STORAGE);
        let lens = init("prop-lens", bytemuck::cast_slice(&lib.lens), U::UNIFORM);
        let objects = init("prop-object", &[0u8; 64], U::STORAGE);
        let n = INSTANCE_CAPACITY as u64;
        let empty_slots = vec![EMPTY; INSTANCE_CAPACITY as usize];
        let instances = init("prop-instances", bytemuck::cast_slice(&empty_slots), U::STORAGE | U::COPY_DST);
        let fig_poses = lib.fig.as_ref().map(|data| data.poses(LAMP_CAPACITY as u64 * 4));
        let fig_words = lib.fig.as_ref().map_or(&[][..], |data| data.words.as_slice());
        let brick_output = crate::cluster_draw::brick::Output::allocate(pi, lib);
        let lamps = match &brick_output {
            Some(output) => output.buffer.clone(),
            None => crate::rigid_vegetation::draw::lamp_buffer(d, fig_words)?,
        };
        let points = brick_output.is_some();
        let params_s = empty("prop-params-pre", std::mem::size_of::<PrParams>() as u64, U::UNIFORM | U::COPY_DST);
        let params_c = empty("prop-params-camera", std::mem::size_of::<PrParams>() as u64, U::UNIFORM | U::COPY_DST);
        let frame = empty("prop-frame", std::mem::size_of::<PrFrame>() as u64, U::UNIFORM | U::COPY_DST);
        let records = empty("prop-records", n * VIEWS * 4, U::STORAGE);
        let visible = empty("prop-visible", n * VIEWS * 4 + if points { 16 } else { 0 }, U::STORAGE);
        let m = mesh_count as u64;
        let counts = empty("prop-counts", m * VIEWS * 2 * 4, U::STORAGE | U::COPY_DST | if foliage.is_some() { U::COPY_SRC } else { U::empty() });
        let glass_commands = lib.meshes.iter().map(|mesh| mesh.glass_slot).max().unwrap_or(0) * 2;
        let indexed_bytes = (m * VIEWS * 2 + u64::from(glass_commands)) * DRAW_ARGS_BYTES;
        let cmds = empty("prop-draws", indexed_bytes + if points { crate::cluster_draw::brick::COMMAND_BYTES } else { 0 }, U::STORAGE | U::INDIRECT | U::COPY_SRC | U::COPY_DST);
        let list_counts = empty("prop-list-counts", (VIEWS * 2 + 3) * 4, U::STORAGE | U::INDIRECT | U::COPY_DST | U::COPY_SRC);
        let stats = empty("prop-stats", 16 * 4, U::STORAGE | U::COPY_DST | U::COPY_SRC);
        let brick_raster = brick_output.map(|out| {
            let mut next = pi.clone();
            next.first_prop_id = next_prop_id;
            crate::cluster_draw::brick::Raster::new(&next, lib, out, &instances, &stats)
        });
        // wires and lamp lights.
        let wires = init("prop-wires", bytemuck::cast_slice(&vec![GpuWireSeg::default(); WIRE_CAPACITY as usize]), U::STORAGE | U::COPY_DST);
        let wire_vis = empty("prop-wire-visible", WIRE_CAPACITY as u64 * 4, U::STORAGE);
        let wire_args = empty("prop-wire-args", 32, U::STORAGE | U::INDIRECT | U::COPY_DST | U::COPY_SRC);
        let lights = init("prop-lamp-lights", bytemuck::cast_slice(&vec![GpuLampLight::default(); LIGHT_CAPACITY as usize]), U::STORAGE | U::COPY_DST | U::COPY_SRC);
        let light_count = empty("prop-lamp-light-count", 16, U::STORAGE | U::UNIFORM | U::COPY_DST | U::COPY_SRC);

        let alb: Vec<&[u8]> = lib.layers.iter().map(|l| l[0].as_slice()).collect();
        let nor: Vec<&[u8]> = lib.layers.iter().map(|l| l[1].as_slice()).collect();
        let orm: Vec<&[u8]> = lib.layers.iter().map(|l| l[2].as_slice()).collect();
        let cov_layers = coverage_layers(lib);
        let (t_alb, b0) = texture_array(d, q, "prop-albedo", MipFilter::Color, crate::props_lib::ALBEDO_RES, &alb, (!cov_layers.is_empty()).then_some((cov_layers.as_slice(), lib.alpha_test)));
        let (t_nor, b1, t_orm, b2) = texture_array_normal_orm(d, q, crate::props_lib::AUX_RES, &nor, &orm);
        // Restore coverage only for the vegetation atlases, including on a warm library load.
        let big: Vec<&[u8]> = lib.big_layers.iter().map(|l| l.as_slice()).collect();
        let fallback = crate::props_lib::flat_layer([255; 4], 4);
        let (t_big, b3) = if big_ok {
            use crate::props_lib2::survey_models;
            let coverage: &[usize] = if survey_models::has_sprays(&lib.big_layers, &lib.materials) { &[0, survey_models::SPRAY_LAYER] } else { &[0] };
            texture_array(d, q, "prop-big", MipFilter::Color, crate::props_lib::BIG_RES, &big, Some((coverage, lib.alpha_test)))
        } else {
            texture_array(d, q, "prop-big", MipFilter::Color, 4, &[&fallback, &fallback, &fallback], None)
        };
        let view = |t: &wgpu::Texture| t.create_view(&wgpu::TextureViewDescriptor { dimension: Some(wgpu::TextureViewDimension::D2Array), ..Default::default() });
        let sampler = d.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("prop-sampler"),
            address_mode_u: wgpu::AddressMode::Repeat,
            address_mode_v: wgpu::AddressMode::Repeat,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Linear,
            anisotropy_clamp: crate::facade::aniso_clamp(8),
            ..Default::default()
        });

        let entry = |binding, visibility, ty| wgpu::BindGroupLayoutEntry { binding, visibility, ty, count: None };
        let ubuf = wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None };
        let sbuf = |read_only| wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only }, has_dynamic_offset: false, min_binding_size: None };
        let cs = wgpu::ShaderStages::COMPUTE;
        let vf = wgpu::ShaderStages::VERTEX_FRAGMENT;
        let fs = wgpu::ShaderStages::FRAGMENT;
        fn bge(binding: u32, b: &wgpu::Buffer) -> wgpu::BindGroupEntry<'_> {
            wgpu::BindGroupEntry { binding, resource: b.as_entire_binding() }
        }
        let tex = |binding, vis| {
            entry(binding, vis, wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable: true }, view_dimension: wgpu::TextureViewDimension::D2Array, multisampled: false })
        };

        // Cull (group 0); the Hi-Z variant also binds the city pyramid (group 1).
        let cull_bgl = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("prop-cull-bgl"),
            entries: &[
                entry(0, cs, ubuf),
                entry(1, cs, sbuf(true)),
                entry(2, cs, sbuf(true)),
                entry(3, cs, sbuf(true)),
                entry(4, cs, sbuf(false)),
                entry(5, cs, sbuf(false)),
                entry(6, cs, sbuf(false)),
                entry(7, cs, sbuf(false)),
                entry(8, cs, sbuf(false)),
                entry(9, cs, ubuf),
                entry(10, cs, sbuf(false)),
            ],
        });
        let cascades = wgpu::BindGroupEntry {
            binding: 9,
            resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding { buffer: &pi.shadow_views, offset: 0, size: Some(std::num::NonZeroU64::new(768).unwrap()) }),
        };
        let cull_bg = |params: &wgpu::Buffer, label: &str| {
            d.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(label),
                layout: &cull_bgl,
                entries: &[
                    bge(0, params),
                    bge(1, &instances),
                    bge(2, &models),
                    bge(3, &meshes),
                    bge(4, &records),
                    bge(5, &visible),
                    bge(6, &counts),
                    bge(7, &cmds),
                    bge(8, &stats),
                    cascades.clone(),
                    bge(10, &list_counts),
                ],
            })
        };
        let cull_bg_s = cull_bg(&params_s, "prop-cull-bg-pre");
        let cull_bg_c = cull_bg(&params_c, "prop-cull-bg-camera");
        // (`--leaf-pbr`) the arbor meshes' alpha-tested parts routed to the leaf pipeline
        let lp_first = lib.arbor.as_ref().filter(|_| lib.leaf_pbr).map(|a| a.first_mesh).filter(|&f| f < mesh_count);
        // (`--tree-impostors`) the street trees' camera end, where their models carry one
        let ti = camera_ends(&lib.models, regional);
        let capacity = offsets_capacity(mesh_count, eo_props::survey_models::natural_leaves(), d.limits().max_compute_workgroup_storage_size);
        let (offsets, offsets_groups) = if capacity.is_some() { ("offsets", PROP_CULL_VIEWS) } else { ("offsets_large", 1) };
        let mut pr_facts = pr_types_facts(Some(lib));
        pr_facts.grove_voxels = grove_arena.as_ref().is_some_and(grove::Arena::voxels);
        // Specialize only the two admitted blade rows. Identical tags on
        // the supporting wood and other tree materials must not opt in.
        if let Some(arena) = &grove_arena
            && grove::transmission_requested()
            && crate::look::shader_features().nature & crate::look::NATURE_FOLIAGE != 0
        {
            pr_facts.grove_rows = arena.blade_rows();
        }
        for m in &material_rows[lib.materials.len()..] {
            pr_facts.opaque_flags |= m.flags;
        }
        let prop_types = pr_types_src_from(pr_facts);
        let piece_pages = catalogue.zip(piece_pool).map(|(catalogue, pool)| {
            loose_pages::Pages::new(d, catalogue, pool, &prop_types, loose_pages::Inputs {
                instances: &instances, models: &models, records: &records, visible: &visible,
                commands: &cmds, stats: &stats, cascades: &pi.shadow_views, params: [&params_s, &params_c],
            })
        });

        let (hero_views, hero_layers, b_hero) = hero_bc7_arrays(d, q, lib);
        let posed_trace = if rt_on && brick_raster.is_some() && crate::rt_match::posed_fig()
            && lib.fig.as_ref().is_some_and(|f| f.trace)
        {
            match crate::rt_scene::posed::Input::new(lib, &lamps, &vbuf, &materials, &hero_views, hero_layers, &sampler) {
                Ok(input) => Some(input),
                Err(e) => {
                    eprintln!("posed fig unavailable for ray queries, retaining survey proxy ({e:#})");
                    None
                }
            }
        } else {
            None
        };
        // Props data (group 2 of the colour and shadow pipelines).
        let data_bgl = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("prop-data-bgl"),
            entries: &[
                entry(0, vf, ubuf),
                entry(1, vf, sbuf(true)),
                entry(2, vf, sbuf(true)),
                entry(3, vf, sbuf(true)),
                entry(4, vf, sbuf(true)),
                entry(5, vf, ubuf),
                tex(6, vf),
                entry(7, vf, wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering)),
                entry(8, vf, sbuf(true)),
                tex(9, vf), // the big array
                tex(10, fs), // (`SF_PHOTOREAL`) 4K/2K BC7 hero-prop albedo array
                tex(11, fs), // (`SF_PHOTOREAL`) 4K/2K BC7 hero-prop normal array
                tex(12, fs), // (`SF_PHOTOREAL`) 4K/2K BC7 hero-prop ORM array
            ],
        });
        let (av, nv, ov, bv) = (view(&t_alb), view(&t_nor), view(&t_orm), view(&t_big));
        let bind_data = |placements: &wgpu::Buffer, ids: &wgpu::Buffer| d.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("prop-data-bg"),
            layout: &data_bgl,
            entries: &[
                bge(0, &params_s),
                bge(1, placements),
                bge(2, ids),
                bge(3, &lamps),
                bge(4, &faces),
                bge(5, &lens),
                wgpu::BindGroupEntry { binding: 6, resource: wgpu::BindingResource::TextureView(&av) },
                wgpu::BindGroupEntry { binding: 7, resource: wgpu::BindingResource::Sampler(&sampler) },
                bge(8, &materials),
                wgpu::BindGroupEntry { binding: 9, resource: wgpu::BindingResource::TextureView(&bv) },
                wgpu::BindGroupEntry { binding: 10, resource: wgpu::BindingResource::TextureView(&hero_views[0]) },
                wgpu::BindGroupEntry { binding: 11, resource: wgpu::BindingResource::TextureView(&hero_views[1]) },
                wgpu::BindGroupEntry { binding: 12, resource: wgpu::BindingResource::TextureView(&hero_views[2]) },
            ],
        });
        let data_bg = bind_data(&instances, &visible);
        // the same group with the pages' instance lists in the visible words' place
        let page_cull = page_bounds.map(|bounds| {
            let cull = crate::props_page_cull::PageCull::new(d, (&bounds.0, bounds.1), mesh_count, INSTANCE_CAPACITY);
            let bg = bind_data(&instances, &cull.visible);
            (cull, bg)
        });
        let grove = grove_arena.map(|arena| arena.bind(d, bind_data, &prop_types, &params_s, &vbuf, &ibuf, &materials, &bv, &sampler));
        let table = InstanceTable::new(d, &empty("prop-probe-sh-stand-in", 160, U::STORAGE));
        let draw_bgl = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("prop-draw-bgl"),
            entries: &[
                entry(0, vf, ubuf),
                entry(1, vf, sbuf(true)),
                // (the materials: the vertex stage reads a signal lens's flags, `--signal-spill`)
                entry(2, vf, sbuf(true)),
                tex(3, fs),
                tex(4, fs),
                tex(5, fs),
                entry(6, fs, wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering)),
                // A scene-probe slot for a look_light that names one (bindings
                // 14-16 of draw.wgsl's group 0 in trees that have it): a 1 x 1
                // stand-in; the props' frame says no probe.
                tex(14, fs),
                entry(15, fs, wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering)),
                table.layout(),
                // the CC0 material sets, layer table, and 1K decal/micro-detail arrays
                // (cc0.wgsl bindings 17-20, 22, 23-25): tree basins' soil scan & scanned
                // triplanar prop micro-detail; stand-ins until `bind_cc0`.
                tex(17, fs),
                tex(18, fs),
                tex(19, fs),
                entry(20, fs, wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering)),
                entry(22, fs, sbuf(true)),
                tex(23, fs),
                tex(24, fs),
                tex(25, fs),
            ],
        });
        let probe_stand_in = d.create_texture(&wgpu::TextureDescriptor {
            label: Some("prop-probe-stand-in"),
            size: wgpu::Extent3d { width: 1, height: 1, depth_or_array_layers: 6 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let probe_view = view(&probe_stand_in);
        let cc0_stand_in = d.create_texture(&wgpu::TextureDescriptor {
            label: Some("prop-cc0-stand-in"),
            size: wgpu::Extent3d { width: 1, height: 1, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let draw_parts = DrawParts {
            gltf_maps: None,
            layout: draw_bgl.clone(),
            frame: frame.clone(),
            objects: objects.clone(),
            materials: materials.clone(),
            kit: [av.clone(), nv.clone(), ov.clone()],
            sampler: sampler.clone(),
            probe: probe_view,
            table,
            cc0_tex: view(&cc0_stand_in),
            cc0_layers: empty("prop-cc0-layers-stand-in", 64, U::STORAGE),
        };
        let draw_bg = draw_parts.bind_with_decals(d, "prop-draw-bg", None);
        // Split opaque and alpha-cutout prop pipelines into dedicated shader modules: opaque keeps
        // signal optics, `--aged-signs`, yards, chain-link, and street furniture while stripping
        // cutout-only foliage/crown/leaf-shape paths; cutout strips all opaque-only branches and
        // folds `SF_AGED_SIGNS = false` so Apple Metal's AGX compiler stays well within IR limits.
        // Only the immutable material tags and procedural sign backs can
        // request brushing. Sign plates can occur in either draw range.
        let mut features = crate::look::shader_features();
        features.brushed_metal &= features.street & (crate::look::AGED_SIGNS | crate::look::STREETSCAPE_LOOK) != 0
            || features.aaa_buildings & crate::look::AAA_DETAIL != 0
            || lib.materials.iter().any(|m| {
                crate::props_lib::surface_tag_of(m.flags) == crate::props_lib::SURFACE_TAG_BRUSHED_METAL
            });
        let attrs = [
            wgpu::VertexAttribute { format: wgpu::VertexFormat::Float32x3, offset: 0, shader_location: 0 },
            wgpu::VertexAttribute { format: wgpu::VertexFormat::Snorm8x4, offset: 12, shader_location: 1 },
            wgpu::VertexAttribute { format: wgpu::VertexFormat::Unorm16x2, offset: 16, shader_location: 2 },
            wgpu::VertexAttribute { format: wgpu::VertexFormat::Unorm8x4, offset: 20, shader_location: 3 },
            wgpu::VertexAttribute { format: wgpu::VertexFormat::Uint32, offset: 24, shader_location: 4 },
            wgpu::VertexAttribute { format: wgpu::VertexFormat::Float32, offset: 28, shader_location: 5 }, // wind weight
        ];
        let stride = std::mem::size_of::<crate::props_lib::PropVertex>() as u64;
        // (the resident lab keeps this builder to build the draws again from other shaders)
        // `refusable`: what Apple's compiler refuses is left out where another path draws the same.
        let build_draws = {
            let (d, draw_bgl, main_bgl, data_bgl, rt_receivers) = (d.clone(), draw_bgl.clone(), pi.main_bgl.clone(), data_bgl.clone(), pi.rt_receivers);
            move |refusable: bool| {
        let d = &d;
        let prop_types = pr_types_src_from(pr_facts);
        let (opaque_src, cutout_src) = crate::look::with_shader_features(features, || {
            (prop_opaque_source_with(&prop_types), prop_cutout_source_with(&prop_types))
        });
        let opaque_mod = crate::pipeline_threads::module(&d, Some("props_draw_opaque.wgsl"), &opaque_src);
        let cutout_mod = crate::pipeline_threads::module(&d, Some("props_draw_cutout.wgsl"), &cutout_src);
        let draw_layout = d.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("prop-draw-layout"),
            bind_group_layouts: &[Some(&draw_bgl), Some(&main_bgl), Some(&data_bgl)],
            immediate_size: 0,
        });
        let make = |module: &wgpu::ShaderModule, label: &str, fs_entry: &str, glass: bool, mrt: Option<&[Option<wgpu::ColorTargetState>]>| {
            let color = wgpu::ColorTargetState {
                format: crate::look::HDR_FORMAT,
                blend: glass.then_some(wgpu::BlendState::ALPHA_BLENDING),
                write_mask: if glass { wgpu::ColorWrites::COLOR } else { wgpu::ColorWrites::ALL },
            };
            let ids = wgpu::ColorTargetState { format: IDS_FORMAT, blend: None, write_mask: wgpu::ColorWrites::ALL };
            let targets_ids = [Some(color.clone()), Some(ids)];
            let targets = [Some(color)];
            let entry_name = if debug_ids { format!("{fs_entry}_ids") } else { fs_entry.to_string() };
            d.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(&draw_layout),
                vertex: wgpu::VertexState {
                    module,
                    entry_point: Some("prop_vs"),
                    compilation_options: Default::default(),
                    buffers: &[Some(wgpu::VertexBufferLayout { array_stride: stride, step_mode: wgpu::VertexStepMode::Vertex, attributes: &attrs })],
                },
                primitive: wgpu::PrimitiveState { topology: wgpu::PrimitiveTopology::TriangleList, cull_mode: None, ..Default::default() },
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: DEPTH_FORMAT,
                    depth_write_enabled: Some(!glass),
                    depth_compare: Some(wgpu::CompareFunction::Greater),
                    stencil: Default::default(),
                    bias: Default::default(),
                }),
                multisample: wgpu::MultisampleState { count: sample_count, ..Default::default() },
                fragment: Some(wgpu::FragmentState {
                    module,
                    entry_point: Some(&entry_name),
                    compilation_options: Default::default(),
                    targets: mrt.unwrap_or(if debug_ids { &targets_ids } else { &targets }),
                }),
                multiview_mask: None,
                cache: None,
            })
        };
        let make_receivers = || {
            let src = prop_receiver_source(&opaque_src);
            let module = d.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("props-receivers.wgsl"),
                source: wgpu::ShaderSource::Wgsl(src.into()),
            });
            let targets = crate::rt_composite::receiver_targets();
            [
                make(&module, "prop-receiver", "fs_rtg", false, Some(&targets)),
                make(&module, "prop-receiver-fade", "prop_fade_rtg", false, Some(&targets)),
            ]
        };
        let make_in = |module: &wgpu::ShaderModule, label: &str, fs: &str, glass: bool| make(module, label, fs, glass, None);
        let boat_glass = (glass_commands > 0).then(|| (make_in(&opaque_mod, "marine-glass", "prop_fs_marine_glass", true), glass_commands));
        let prop_t0 = std::time::Instant::now();
        let opaque = make_in(&opaque_mod, "prop-opaque", "prop_fs", false);
        if crate::perf_log::tag_on(crate::perf_log::Tag::Shader) {
            crate::perf_log::log_shader("prop-opaque", &opaque_src, prop_t0.elapsed().as_secs_f64() * 1e3);
        }
        let cut_t0 = std::time::Instant::now();
        let cutout = make_in(&cutout_mod, "prop-cutout", "prop_fs_cut", false);
        if crate::perf_log::tag_on(crate::perf_log::Tag::Shader) {
            crate::perf_log::log_shader("prop-cutout", &cutout_src, cut_t0.elapsed().as_secs_f64() * 1e3);
        }
        let opaque_fade = make_in(&opaque_mod, "prop-opaque-fade", "prop_fs_fade", false);
        let cutout_fade = make_in(&cutout_mod, "prop-cutout-fade", "prop_fs_cut_fade", false);
        // (lab toggle `prop_cut_prepass`) the cutout lists' alpha-tested depth first, then their shading
        // where the depth is equal: a discarding pipeline keeps Apple's hidden-surface removal from
        // rejecting the leaves behind other leaves, so each covered pixel shaded the full `pr_shade`
        // once per leaf over it. Both from one module with an invariant position, so the two
        // passes' depths match to the bit.
        let cut_prepass = (cut_prepass_wanted() && !debug_ids).then(|| {
            let src = cut_prepass_source(&cutout_src);
            let module = crate::pipeline_threads::module(&d, Some("props_draw_cutout_prepass.wgsl"), &src);
            let build_in = |module: &wgpu::ShaderModule, label: &str, fs: &str, depth: bool| {
                let color = wgpu::ColorTargetState {
                    format: crate::look::HDR_FORMAT,
                    blend: None,
                    write_mask: if depth { wgpu::ColorWrites::empty() } else { wgpu::ColorWrites::ALL },
                };
                d.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                    label: Some(label),
                    layout: Some(&draw_layout),
                    vertex: wgpu::VertexState {
                        module,
                        entry_point: Some("prop_vs"),
                        compilation_options: Default::default(),
                        buffers: &[Some(wgpu::VertexBufferLayout { array_stride: stride, step_mode: wgpu::VertexStepMode::Vertex, attributes: &attrs })],
                    },
                    primitive: wgpu::PrimitiveState { topology: wgpu::PrimitiveTopology::TriangleList, cull_mode: None, ..Default::default() },
                    depth_stencil: Some(wgpu::DepthStencilState {
                        format: DEPTH_FORMAT,
                        depth_write_enabled: Some(depth),
                        depth_compare: Some(if depth { wgpu::CompareFunction::Greater } else { wgpu::CompareFunction::Equal }),
                        stencil: Default::default(),
                        bias: Default::default(),
                    }),
                    multisample: wgpu::MultisampleState { count: sample_count, ..Default::default() },
                    fragment: Some(wgpu::FragmentState { module, entry_point: Some(fs), compilation_options: Default::default(), targets: &[Some(color)] }),
                    multiview_mask: None,
                    cache: None,
                })
            };
            let shading = |module: &wgpu::ShaderModule| {
                [build_in(module, "prop-cutout-eq", "prop_fs_cut", false), build_in(module, "prop-cutout-fade-eq", "prop_fs_cut_fade", false)]
            };
            CutPrepass {
                depth: build_in(&module, "prop-cutout-depth", "prop_fs_cut_depth", true),
                depth_fade: build_in(&module, "prop-cutout-fade-depth", "prop_fs_cut_fade_depth", true),
                shade: (crate::lab::enabled() || cut_prepass()).then(|| shading(&module)),
                early: (crate::lab::enabled() || crate::early_tests::cutout_switch()).then(|| {
                    let name = crate::early_tests::label("props_draw_cutout_prepass.wgsl", true);
                    shading(&crate::pipeline_threads::module(&d, Some(&name), &src))
                }),
            }
        });
        // (`--leaf-pbr`) the leaf pipeline and its fade pair, in a module of their own
        let leaf_pbr = lp_first.map(|first| {
            let lp_t0 = std::time::Instant::now();
            let lp_src = leaf_pbr_source();
            let module = crate::pipeline_threads::module(&d, Some("props_leaf_pbr.wgsl"), &lp_src);
            let lp = LeafPbr { first, cut: make_in(&module, "prop-leaf-pbr", "prop_fs_leaf_pbr", false), cut_fade: make_in(&module, "prop-leaf-pbr-fade", "prop_fs_leaf_pbr_fade", false) };
            crate::perf_log::log_shader("prop-leaf-pbr", &lp_src, lp_t0.elapsed().as_secs_f64() * 1e3);
            lp
        });
        // (last: the wait for their result is then a wait for the others as well)
        let receivers = match (rt_receivers, refusable) {
            (false, _) => None,
            (true, false) => Some(make_receivers()),
            (true, true) => crate::pipeline_threads::checked(d, || Ok(make_receivers()))
                .map_err(|e| eprintln!("props: drawn whole in the forward pass, without traced receivers: {e:#}"))
                .ok(),
        };
        // (`--leaf-fall`) the falling leaves: no vertex buffer (each slot's quad from its index),
        // the props' groups and the trees' uniform as the fourth
        LabPropDraws { opaque, cutout, opaque_fade, cutout_fade, receivers, boat_glass, cut_prepass, leaf_pbr, more: None }
            }
        };
        let LabPropDraws { opaque, cutout, opaque_fade, cutout_fade, receivers, boat_glass, cut_prepass, leaf_pbr, .. } = build_draws(true);
        let lab_draws: Option<Box<dyn Fn() -> LabPropDraws + Send + Sync>> = crate::lab::enabled().then(|| Box::new(move || build_draws(false)) as _);
        let leaf_fall_parts = leaf_fall().then(|| {
            let bgl = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("prop-leaf-fall-bgl"),
                entries: &[entry(0, wgpu::ShaderStages::VERTEX, wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None })],
            });
            let buf = d.create_buffer(&wgpu::BufferDescriptor { label: Some("prop-leaf-fall-trees"), size: 16 + (FALL_TREES * std::mem::size_of::<FallTree>()) as u64, usage: U::UNIFORM | U::COPY_DST, mapped_at_creation: false });
            let bg = d.create_bind_group(&wgpu::BindGroupDescriptor { label: Some("prop-leaf-fall-bg"), layout: &bgl, entries: &[wgpu::BindGroupEntry { binding: 0, resource: buf.as_entire_binding() }] });
            let layout = d.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("prop-leaf-fall-layout"), bind_group_layouts: &[Some(&draw_bgl), Some(&pi.main_bgl), Some(&data_bgl), Some(&bgl)], immediate_size: 0 });
            (buf, bg, layout)
        });

        // Sun casters.
        let view_bgl = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("prop-shadow-view-bgl"),
            entries: &[entry(0, wgpu::ShaderStages::VERTEX, wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: true, min_binding_size: None })],
        });
        let view_bg = d.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("prop-shadow-view-bg"),
            layout: &view_bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding { buffer: &pi.shadow_views, offset: 0, size: Some(std::num::NonZeroU64::new(80).unwrap()) }),
            }],
        });

        // wires (cull in the props' compute passes, draw in a pass of its own).
        let wire_cull_bgl = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("prop-wire-cull-bgl"),
            entries: &[entry(0, cs, ubuf), entry(1, cs, sbuf(true)), entry(2, cs, sbuf(false)), entry(3, cs, sbuf(false))],
        });
        let wire_cull_bg = |p: &wgpu::Buffer, label: &str| {
            d.create_bind_group(&wgpu::BindGroupDescriptor { label: Some(label), layout: &wire_cull_bgl, entries: &[bge(0, p), bge(1, &wires), bge(2, &wire_vis), bge(3, &wire_args)] })
        };
        let wire_cull_bg_s = wire_cull_bg(&params_s, "prop-wire-cull-bg-pre");
        let wire_cull_bg_c = wire_cull_bg(&params_c, "prop-wire-cull-bg-camera");
        let wire_draw_bgl = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("prop-wire-draw-bgl"),
            entries: &[entry(0, vf, ubuf), entry(1, vf, sbuf(true)), entry(2, vf, sbuf(true))],
        });
        let wire_draw_bg = d.create_bind_group(&wgpu::BindGroupDescriptor { label: Some("prop-wire-draw-bg"), layout: &wire_draw_bgl, entries: &[bge(0, &params_c), bge(1, &wires), bge(2, &wire_vis)] });
        // (the resident lab keeps this builder: the props' cull, sun casters, wires and falling
        // leaves built again from other shaders)
        let lf_layout = leaf_fall_parts.as_ref().map(|(_, _, l)| l.clone());
        let build_more = {
            let (d, cull_bgl, late_bgl, view_bgl, data_bgl, wire_cull_bgl, wire_draw_bgl, main_bgl, glass) =
                (d.clone(), cull_bgl.clone(), late_bgl.clone(), view_bgl.clone(), data_bgl.clone(), wire_cull_bgl.clone(), wire_draw_bgl.clone(), pi.main_bgl.clone(), glass_commands > 0);
            move || {
        let d = &d;
        let prop_types = pr_types_src_from(pr_facts);
        let hzb_tail = format!(
            "struct HzbInfo {{ screen: vec4<f32> }};\n@group(1) @binding(0) var hzb: texture_2d<f32>;\n@group(1) @binding(1) var<uniform> hzb_info: HzbInfo;\n{}\nfn pr_occluded(mn: vec3<f32>, mx: vec3<f32>) -> bool {{ return hzb_occluded(mn, mx, pr.view_proj, hzb_info.screen.xy); }}\n",
            crate::occlusion::OCCLUSION_WGSL
        );
        let late_bgl = &late_bgl;
        let pi_main_bgl = &main_bgl;
        let compute = |module: &wgpu::ShaderModule, layout: &wgpu::PipelineLayout, e: &str| {
            d.create_compute_pipeline(&wgpu::ComputePipelineDescriptor { label: Some(e), layout: Some(layout), module, entry_point: Some(e), compilation_options: Default::default(), cache: None })
        };
        let cull_src = offsets_source(lp_first, ti, glass, capacity);
        let plain_src = format!("{prop_types}\n{cull_src}\nfn pr_occluded(mn: vec3<f32>, mx: vec3<f32>) -> bool {{ return false; }}\n");
        let hzb_src = format!("{prop_types}\n{cull_src}\n{hzb_tail}");
        let plain_mod = crate::pipeline_threads::module(&d, Some("props_cull.wgsl"), &plain_src);
        let hzb_mod = crate::pipeline_threads::module(&d, Some("props_cull.wgsl (hzb)"), &hzb_src);
        let lay_s = d.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("prop-cull-layout"), bind_group_layouts: &[Some(&cull_bgl)], immediate_size: 0 });
        let lay_c = d.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("prop-cull-hzb-layout"), bind_group_layouts: &[Some(&cull_bgl), Some(late_bgl)], immediate_size: 0 });
        let cull_s = [compute(&plain_mod, &lay_s, "classify"), compute(&plain_mod, &lay_s, offsets), compute(&plain_mod, &lay_s, "scatter")];
        let cull_c = [compute(&hzb_mod, &lay_c, "classify"), compute(&hzb_mod, &lay_c, offsets), compute(&hzb_mod, &lay_c, "scatter")];
        let shadow_src = crate::canopy::shut_sprigs(format!("{}\n{}", prop_types, crate::wgsl!("props_shadow.wgsl")));
        let shadow_mod = crate::pipeline_threads::module(&d, Some("props_shadow.wgsl"), &shadow_src);
        let shadow_layout = d.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("prop-shadow-layout"), bind_group_layouts: &[Some(&view_bgl), None, Some(&data_bgl)], immediate_size: 0 });
        let shadow_attrs = [attrs[0], attrs[2], attrs[4], attrs[5]];
        let shadow_pipe = |label: &str, cut: bool, bias: wgpu::DepthBiasState| {
            d.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(&shadow_layout),
                vertex: wgpu::VertexState {
                    module: &shadow_mod,
                    entry_point: Some("prop_shadow_vs"),
                    compilation_options: Default::default(),
                    buffers: &[Some(wgpu::VertexBufferLayout { array_stride: stride, step_mode: wgpu::VertexStepMode::Vertex, attributes: &shadow_attrs })],
                },
                primitive: wgpu::PrimitiveState { topology: wgpu::PrimitiveTopology::TriangleList, cull_mode: None, ..Default::default() },
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: crate::look::SHADOW_FORMAT,
                    depth_write_enabled: Some(true),
                    depth_compare: Some(wgpu::CompareFunction::Less),
                    stencil: Default::default(),
                    bias,
                }),
                multisample: Default::default(),
                fragment: cut.then(|| wgpu::FragmentState { module: &shadow_mod, entry_point: Some("prop_shadow_cut_fs"), compilation_options: Default::default(), targets: &[] }),
                multiview_mask: None,
                cache: None,
            })
        };
        let sloped_bias = wgpu::DepthBiasState { constant: 1, slope_scale: crate::look::SLOPE_BIAS_SCALE, clamp: crate::look::SLOPE_BIAS_CLAMP };
        let shadow = shadow_pipe("prop-shadow", false, Default::default());
        let shadow_cut = shadow_pipe("prop-shadow-cut", true, Default::default());
        let shadow_sloped = shadow_pipe("prop-shadow (slope bias)", false, sloped_bias);
        let shadow_cut_sloped = shadow_pipe("prop-shadow-cut (slope bias)", true, sloped_bias);
        let wsrc = crate::look::sf_select(crate::wgsl!("props_wires.wgsl"));
        let section = |tag: &str| -> String {
            let (open, close) = (format!("#ifdef_{tag}"), format!("#endif_{tag}"));
            let a = wsrc.find(&open).map(|i| i + open.len()).unwrap_or(0);
            let b = wsrc.find(&close).unwrap_or(wsrc.len());
            wsrc[a..b].to_string()
        };
        let head = wsrc.split("#ifdef_cull").next().unwrap_or("");
        let wire_cull_plain = format!("{}\n{head}\n{}\nfn pr_occluded(mn: vec3<f32>, mx: vec3<f32>) -> bool {{ return false; }}\n", prop_types, section("cull"));
        let wire_cull_hzb = format!("{}\n{head}\n{}\n{hzb_tail}", prop_types, section("cull"));
        let wire_draw_src = format!("{}\n{}\n{head}\n{}\n{}", crate::look::look_common_source(), prop_types, section("draw"), crate::look::LOOK_EXT_WGSL); // + group 1 bindings 12-18
        let wmod_p = crate::pipeline_threads::module(&d, Some("props_wires.wgsl (cull)"), &wire_cull_plain);
        let wmod_h = crate::pipeline_threads::module(&d, Some("props_wires.wgsl (cull, hzb)"), &wire_cull_hzb);
        let wlay_s = d.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("prop-wire-cull-layout"), bind_group_layouts: &[Some(&wire_cull_bgl)], immediate_size: 0 });
        let wlay_c = d.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("prop-wire-cull-hzb-layout"), bind_group_layouts: &[Some(&wire_cull_bgl), Some(late_bgl)], immediate_size: 0 });
        let wire_cull_s = compute(&wmod_p, &wlay_s, "wire_cull");
        let wire_cull_c = compute(&wmod_h, &wlay_c, "wire_cull");
        let wmod_d = crate::pipeline_threads::module(&d, Some("props_wires.wgsl (draw)"), &wire_draw_src);
        let wlay_d = d.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("prop-wire-draw-layout"), bind_group_layouts: &[Some(&wire_draw_bgl), Some(pi_main_bgl)], immediate_size: 0 });
        let wire_pipe = d.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("prop-wires"),
            layout: Some(&wlay_d),
            vertex: wgpu::VertexState { module: &wmod_d, entry_point: Some("wire_vs"), compilation_options: Default::default(), buffers: &[] },
            primitive: wgpu::PrimitiveState { topology: wgpu::PrimitiveTopology::TriangleList, cull_mode: None, ..Default::default() },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: DEPTH_FORMAT,
                depth_write_enabled: Some(false),
                depth_compare: Some(wgpu::CompareFunction::Greater),
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: wgpu::MultisampleState { count: sample_count, ..Default::default() },
            fragment: Some(wgpu::FragmentState {
                module: &wmod_d,
                entry_point: Some("wire_fs"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState { format: crate::look::HDR_FORMAT, blend: Some(wgpu::BlendState::ALPHA_BLENDING), write_mask: wgpu::ColorWrites::COLOR })],
            }),
            multiview_mask: None,
            cache: None,
        });
        let wire_overlay_pipe = crate::look::shader_features().taa_polish.then(|| {
            d.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("prop-wires-overlay"),
                layout: Some(&wlay_d),
                vertex: wgpu::VertexState { module: &wmod_d, entry_point: Some("wire_overlay_vs"), compilation_options: Default::default(), buffers: &[] },
                primitive: wgpu::PrimitiveState { topology: wgpu::PrimitiveTopology::TriangleList, cull_mode: None, ..Default::default() },
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: DEPTH_FORMAT,
                    depth_write_enabled: Some(false),
                    depth_compare: Some(wgpu::CompareFunction::Greater),
                    stencil: Default::default(),
                    bias: Default::default(),
                }),
                multisample: Default::default(),
                fragment: Some(wgpu::FragmentState {
                    module: &wmod_d,
                    entry_point: Some("wire_overlay_fs"),
                    compilation_options: Default::default(),
                    targets: &[Some(wgpu::ColorTargetState { format: crate::look::HDR_FORMAT, blend: Some(wgpu::BlendState::ALPHA_BLENDING), write_mask: wgpu::ColorWrites::COLOR })],
                }),
                multiview_mask: None,
                cache: None,
            })
        });
        let leaf_fall = lf_layout.as_ref().map(|layout| leaf_fall_pipeline(d, Some(layout), sample_count, debug_ids));
        LabPropMore { cull_s, cull_c, shadow: [shadow, shadow_cut, shadow_sloped, shadow_cut_sloped], wire_cull: [wire_cull_s, wire_cull_c], wire: wire_pipe, wire_overlay: wire_overlay_pipe, leaf_fall, vel: None }
            }
        };
        let LabPropMore { cull_s, cull_c, shadow: [shadow, shadow_cut, shadow_sloped, shadow_cut_sloped], wire_cull: [wire_cull_s, wire_cull_c], wire: wire_pipe, wire_overlay: wire_overlay_pipe, leaf_fall: lf_pipe, .. } = build_more();
        let leaf_fall = leaf_fall_parts.zip(lf_pipe).map(|((buf, bg, _), pipe)| LeafFall { pipe, buf, bg, trees: AtomicU32::new(0) });
        let lab_more: Option<Box<dyn Fn() -> LabPropMore + Send + Sync>> = crate::lab::enabled().then(|| Box::new(build_more) as _);
        let rt_wind = wind.and_then(|c| c.upload(d, &prop_types, &params_s, &instances, &vbuf));
        let bytes = [
            &vbuf, &ibuf, &meshes, &models, &materials, &faces, &lens, &objects, &instances, &lamps, &params_s, &params_c, &frame, &records, &visible, &counts, &cmds, &list_counts, &stats, &wires, &wire_vis, &wire_args, &lights, &light_count,
        ]
        .iter()
        .map(|b| b.size())
        .sum::<u64>()
            + b0
            + b1
            + b2
            + b3
            + b_hero
            + draw_parts.table.page_bytes()
            + foliage.as_ref().map_or(0, Population::bytes)
            + grove.as_ref().map_or(0, |g| g.bytes)
            + brick_raster.as_ref().map_or(0, |r| r.extras_bytes())
            + rt_wind.as_ref().map_or(0, |r| r.bytes);
        // (lighting) what the lamp and headlight shadow maps draw the props with.
        let casters = crate::light_shadow::Casters { vertices: vbuf.clone(), indices: ibuf.clone(), instances: instances.clone(), models: models.clone(), meshes: meshes.clone(), data_bgl: data_bgl.clone(), data_bg: data_bg.clone() };
        let mut max_street_reach_m = 0.0f32;
        let mut max_street_extent_m = 2.0f32;
        let mut max_yard_reach_m = 0.0f32;
        let mut max_yard_extent_m = 2.0f32;
        let mut max_boat_reach_m = 0.0f32;
        let mut max_boat_extent_m = 2.0f32;
        let veg_start = crate::props_lib2::vegetation_models::VEG_BASE;
        let veg_end = veg_start + crate::props_lib2::vegetation_models::COUNT;
        // (the yard plants' reach, or the headland shrubs' longer one, `--headland-scrub`)
        let yard_reach = crate::props_lib2::vegetation_models::YARD_REACH.min(crate::props_lib2::vegetation_models::FAR_SCRUB_REACH).max(0.1);
        let yard_end = crate::props_lib2::ground_plant_models::GROUND_PLANT_BASE;
        for (id, m) in lib.models.iter().enumerate() {
            let id = id as u32;
            let is_boat = id >= crate::props_lib2::BOAT_BASE && id < crate::props_lib2::SIGN_MODEL_BASE;
            // (the chain-link fence, `--underpass-dressing`, is drawn in the yards' off-street block too)
            let chain = crate::props_lib2::CHAIN_LINK_BASE..crate::props_lib2::CHAIN_LINK_BASE + crate::props_lib2::chain_link_models::COUNT;
            let is_yard = (id >= crate::props_lib2::YARD_FENCE && id < yard_end) || chain.contains(&id);
            let is_veg = id >= veg_start && id < veg_end;
            // Conservative per-unit-scale half-extent covering model radius, center offset,
            // slope shear/lean, wind sway and boat roll (`pr_sphere` in props_cull.wgsl).
            let extent = (m.radius * 2.5 + m.center[0].abs() + m.center[1].abs() + m.center[2].abs() + 4.0).max(2.0);
            if is_boat {
                max_boat_reach_m = max_boat_reach_m.max(m.lod[3]);
                max_boat_extent_m = max_boat_extent_m.max(extent);
            } else if crate::props_lib2::grown_palm_at(id).is_some() {
                // (`--grown-palms`) in tiles (street) and in the resident block (yards)
                max_street_reach_m = max_street_reach_m.max(m.lod[3]);
                max_street_extent_m = max_street_extent_m.max(extent);
                max_yard_reach_m = max_yard_reach_m.max(m.lod[3]);
                max_yard_extent_m = max_yard_extent_m.max(extent);
            } else if is_yard {
                max_yard_reach_m = max_yard_reach_m.max(m.lod[3]);
                max_yard_extent_m = max_yard_extent_m.max(extent);
            } else {
                max_street_reach_m = max_street_reach_m.max(m.lod[3]);
                max_street_extent_m = max_street_extent_m.max(extent);
                if is_veg {
                    // Yard shrubs reuse vegetation models with `YARD_PLANT_BIT` (`d * YARD_REACH < m.lod.w`).
                    max_yard_reach_m = max_yard_reach_m.max(m.lod[3] / yard_reach);
                    max_yard_extent_m = max_yard_extent_m.max(extent);
                }
            }
        }
        Ok(Self {
            enabled: AtomicBool::new(true),
            active: AtomicBool::new(false),
            cam_in_range: AtomicBool::new(true),
            shadow_in_range: AtomicBool::new(true),
            wires_in_range: AtomicBool::new(true),
            close_boats_in_range: AtomicBool::new(true),
            camera_late: AtomicBool::new(false),
            high_water: AtomicU32::new(0),
            wire_high_water: AtomicU32::new(0),
            wires_active: AtomicBool::new(false),
            resident_bounds: Mutex::new(None),
            max_street_reach_m,
            max_street_extent_m,
            max_yard_reach_m,
            max_yard_extent_m,
            max_boat_reach_m,
            max_boat_extent_m,
            features: AtomicU32::new(F_ALL),
            grade_model: AtomicU32::new(u32::MAX),
            time_bits: AtomicU32::new(0),
            mesh_count,
            model_count: lib.models.len() as u32,
            models,
            kinds,
            indirect_count,
            vbuf,
            ibuf,
            piece_pages,
            piece_fallback,
            foliage,
            foliage_failure,
            grove,
            grove_transmission: pr_facts.grove_rows[0] != u32::MAX,
            instances,
            visible_words: visible.clone(),
            lamps,
            fig_poses,
            brick_raster,
            params_s,
            params_c,
            frame,
            counts,
            cmds,
            list_counts,
            counted: std::sync::OnceLock::new(),
            casters_seen,
            stats,
            cull_bg_s,
            cull_bg_c,
            cull_s,
            cull_c,
            offsets_groups,
            draw_bg,
            draw_bg_cc0: std::sync::OnceLock::new(),
            draw_parts,
            cc0_run: AtomicU32::new(0),
            data_bg,
            page_cull,
            view_bg,
            opaque,
            cutout,
            opaque_fade,
            receivers,
            boat_glass,
            cutout_fade,
            cut_prepass,
            shadow,
            shadow_cut,
            shadow_sloped,
            shadow_cut_sloped,
            leaf_pbr,
            lab_draws,
            lab_more,
            leaf_fall,
            wires,
            wire_args,
            wire_cull_s,
            wire_cull_c,
            wire_cull_bg_s,
            wire_cull_bg_c,
            wire_draw_bg,
            wire_pipe,
            wire_overlay_pipe,
            wire_look: WireLook::default(),
            lights,
            casters,
            light_count,
            timing: Mutex::new(None),
            alpha_test: lib.alpha_test,
            lens_scale: Mutex::new(lib.lens[0][3]),
            face_count: lib.face_count,
            dome: lib.dome,
            rt_lib,
            rt_leaf: Mutex::new(rt_leaf),
            rt_wind,
            posed_trace: Mutex::new(posed_trace),
            hero_layers,
            device: d.clone(),
            main_bgl: pi.main_bgl.clone(),
            data_bgl,
            sample_count,
            debug_ids,
            prop_types,
            vel_state: Mutex::new(PrVelState::default()),
            vel: std::sync::OnceLock::new(),
            bytes,
        })
    }

    /// Cooked dynamic RT prop models for `RtScene::set_prop_library` (`None` when RT is off).
    pub fn rt_library(&self) -> Option<crate::rt_scene::RtDynLibrary> {
        self.rt_lib.clone()
    }

    /// (`--rt-shadows`) The crowns' leaf cards for `RtScene::set_leaf_library`, once.
    pub fn take_rt_leaf_library(&self) -> Option<crate::rt_leaf::RtLeafLibrary> {
        self.rt_leaf.lock().unwrap().take()
    }

    pub(crate) fn take_posed_trace(&self) -> Option<crate::rt_scene::posed::Input> {
        self.posed_trace.lock().unwrap().take()
    }

    /// Immutable current/previous geometry as supplied to the raster for
    /// validating independent ray hits. No animation or upload is triggered.
    pub fn fig_palette_snapshot(&self) -> Option<(u64, crate::rigid_vegetation::skeleton::Palette)> {
        self.fig_poses.as_ref()?.with_bricks(|v| (v.deformation_key, v.palette.snapshot()))
    }

    pub(crate) fn posed_frame(&self) -> Option<crate::rt_scene::posed::Frame> {
        self.brick_raster.as_ref()?.trace_frame(self.fig_poses.as_ref()?)
    }

    /// Put the 12 compacted prop draw lists in the count emulation (no MULTI_DRAW_INDIRECT_COUNT).
    /// `props_cull.wgsl` zeroes unused command slots itself and `mesh_count` is small (<= 512), so
    /// no per-frame clear or synchronous recovery stall is needed.
    pub fn register_counts(&self, counts: &std::sync::Arc<crate::counted::Counts>) {
        let m = self.mesh_count as u64;
        let mut lists: Vec<crate::counted::List> = (0..VIEWS * 2)
            .map(|k| crate::counted::List {
                word: k as u32,
                draws: self.cmds.clone(),
                offset: k * m * DRAW_ARGS_BYTES,
                stride: DRAW_ARGS_BYTES,
                max: match &self.leaf_pbr {
                    Some(lp) if Self::lp_list(k) => lp.first,
                    _ => self.mesh_count,
                },
                floor: None,
            })
            .collect();
        if let Some(lp) = &self.leaf_pbr {
            let max = self.mesh_count.saturating_sub(lp.first);
            for (slot, src_list) in [1u64, 9, 11].into_iter().enumerate() {
                lists.push(crate::counted::List {
                    word: (VIEWS * 2 + slot as u64) as u32,
                    draws: self.cmds.clone(),
                    offset: (src_list * m + lp.first as u64) * DRAW_ARGS_BYTES,
                    stride: DRAW_ARGS_BYTES,
                    max,
                    floor: None,
                });
            }
        }
        let opts = crate::counted::EntryOptions { margin: 32, zero_cmds: false, recover_sync: false, ..Default::default() };
        let _ = self.counted.set(counts.register_with("props", &self.list_counts, lists, opts));
    }

    /// Bind the CC0 material & 1K decal/micro-detail arrays (once they are all on the GPU; later calls are ignored).
    pub fn bind_cc0(
        &self,
        d: &wgpu::Device,
        scans: &crate::cc0::Bind,
        sampler: &wgpu::Sampler,
    ) {
        if self.draw_bg_cc0.get().is_none() {
            let _ = self.draw_bg_cc0.set(self.draw_parts.bind_with_decals(d, "prop-draw-bg-cc0", Some((scans, sampler))));
        }
    }

    /// The CC0 switches (`cc0::Cc0Gpu::run_bits`) for the next `update`: none until `bind_cc0`.
    pub fn set_cc0_run(&self, bits: u32) {
        self.cc0_run.store(if self.draw_bg_cc0.get().is_some() { bits } else { 0 }, Ordering::Relaxed);
    }

    /// Isolated source-view diagnostics, without changing render selection.
    #[doc(hidden)]
    pub(crate) fn foliage_feedback(&self, enc: &mut wgpu::CommandEncoder) {
        if let Some(grove) = &self.grove {
            grove.retire(enc);
        }
        if let Some(f) = &self.foliage {
            f.feedback(
                enc,
                &self.counts,
                self.brick_raster.as_ref().map(|r| (r, &self.stats, &self.cmds)),
            );
        }
    }

    pub(crate) fn park_grove_trace(&self) {
        if let Some(g) = &self.grove { g.park(); }
        if let Some(f) = &self.foliage { f.park(); }
        if let Some(raster) = &self.brick_raster { raster.invalidate(); }
    }

    pub(crate) fn retire_grove_prepare(&self, enc: &mut wgpu::CommandEncoder) {
        if let Some(g) = self.grove.as_ref().filter(|g| g.trace.is_some()) {
            g.retire(enc);
        }
    }

    pub(crate) fn grove_frame(&self, pool: &wgpu::Buffer) -> Option<crate::rt_scene::grove::Plan<'_>> {
        self.grove.as_ref()?.trace_frame(pool)
    }

    pub(crate) fn local_shadow_grove(&self) -> Option<&grove::Runtime> {
        self.grove.as_ref()
    }

    pub fn take_grove_worker(&self) -> Option<grove::Worker> {
        self.grove.as_ref()?.take_worker()
    }

    /// The last uploaded prop pose, independent of the RT leaf selection.
    pub fn wind_diagnostics(&self) -> serde_json::Value {
        let current = self.vel_state.lock().expect("prop velocity lock").last;
        current.map_or(serde_json::Value::Null, |(eye, p)| serde_json::json!({
            "eye": eye.to_array(), "clock_s": p.t, "active": p.wind_enabled,
            "speed_norm": p.wind_speed_norm, "amplitude": p.wind_amp, "direction": p.wind_dir,
        }))
    }

    pub fn foliage_diagnostics(&self) -> Option<serde_json::Value> {
        self.foliage.as_ref().map(|f| {
            let mut report = f.diagnostics();
            report["wind"] = self.wind_diagnostics();
            if let Some(grove) = &self.grove {
                report["groves"] = grove.diagnostics();
                report["groves"]["transmission_specialized"] = serde_json::json!(self.grove_transmission);
            } else if grove::enabled() {
                report["groves"] = serde_json::json!({"fallback": "original landmark draws"});
            }
            report
        }).or_else(|| {
            self.foliage_failure.as_ref().map(|why| serde_json::json!({"fallback":why}))
        })
    }

    /// A shader specialization. Submitted plants are counted separately.
    pub fn grove_transmission_specialized(&self) -> bool {
        self.grove_transmission
    }

    pub fn fig_diagnostics(&self) -> serde_json::Value {
        let mut d = self.fig_poses.as_ref().map(|p| p.diagnostics())
            .unwrap_or_else(|| serde_json::json!({"admitted":false}));
        let state = self.vel_state.lock().expect("prop velocity lock");
        d["motion"] = serde_json::json!(state.active_motion());
        d["previous_clock"] = serde_json::json!(state.uploaded.clock);
        d["velocity_pipeline"] = serde_json::json!(self.vel.get().is_some_and(Option::is_some));
        if let Some(raster) = &self.brick_raster {
            d["nanite"] = raster.diagnostics();
        }
        d["bound_hero_layers"] = serde_json::json!(self.hero_layers);
        d["hero_resolution"] = serde_json::json!(eo_assets::cc0::material_res());
        d
    }

    /// Props on or off (off: no pass runs, nothing is drawn).
    pub fn set_enabled(&self, on: bool) {
        self.enabled.store(on, Ordering::Relaxed);
    }

    pub fn enabled(&self) -> bool {
        self.enabled.load(Ordering::Relaxed)
    }

    /// the shader features (`F_*` bits; `--no-props2` clears them all).
    pub fn set_features(&self, f: u32) {
        self.features.store(f, Ordering::Relaxed);
    }

    pub(crate) fn traced_wind_bytes(&self) -> u64 {
        self.rt_wind.as_ref().map_or(0, |gpu| gpu.bytes)
    }

    pub fn traced_wind_ready(&self) -> bool {
        self.rt_wind.is_some()
    }

    pub(crate) fn traced_wind(&self) -> Option<(&wgpu::Buffer, &crate::rt_scene::wind::Gpu)> {
        self.rt_wind.as_ref().filter(|_| self.enabled() && self.high_water() != 0
            && (self.shadow_in_range.load(Ordering::Relaxed) || self.cam_in_range.load(Ordering::Relaxed))
            && self.features.load(Ordering::Relaxed) & F_WIND != 0).map(|gpu| (&self.instances, gpu))
    }

    /// The model whose instances are sheared onto the ground's plane by the gradient in their
    /// `pad` word, as the low vegetation is (props_types.wgsl `pr_veg_grad`; eo-app: the pull
    /// box, `--no-pull-boxes` off); u32::MAX: none.
    pub fn set_grade_model(&self, model: u32) {
        self.grade_model.store(model, Ordering::Relaxed);
    }

    /// the clock the wind runs on (the simulation's, seconds).
    pub fn set_time(&self, seconds: f64) {
        PropPhase::at(seconds).store(&self.time_bits);
    }

    pub fn phase(&self) -> PropPhase {
        PropPhase::load(&self.time_bits)
    }

    /// A value just below the hour can round up to 3600 in f32. Reducing
    /// it modulo the hour again would select the weather fallback.
    pub fn restore_phase(&self, phase: PropPhase) {
        phase.store(&self.time_bits);
    }

    /// the wire constants (`STREET_OVERHEAD`).
    pub fn set_wire_look(&mut self, w: WireLook) {
        self.wire_look = w;
    }

    /// Instance slots in use (the cull runs over `0..n`).
    pub fn set_high_water(&self, n: u32) {
        self.high_water.store(n.min(INSTANCE_CAPACITY), Ordering::Relaxed);
    }

    /// Supply conservative world-space bounds of resident prop instances so
    /// high-altitude or out-of-frustum cameras skip empty GPU cull & shadow passes.
    pub fn set_resident_bounds(&self, bounds: ResidentPropBounds) {
        *self.resident_bounds.lock().unwrap() = Some(bounds);
    }

    pub fn high_water(&self) -> u32 {
        self.high_water.load(Ordering::Relaxed)
    }

    /// wire segment slots in use (the wire cull runs over `0..n`).
    pub fn set_wire_high_water(&self, n: u32) {
        self.wire_high_water.store(n.min(WIRE_CAPACITY), Ordering::Relaxed);
    }

    pub fn wire_high_water(&self) -> u32 {
        self.wire_high_water.load(Ordering::Relaxed)
    }

    /// A write or staged copy into the instance arena (shadow_bounds.rs).
    pub(crate) fn note_instances(&self, offset: u64, data: &[u8]) {
        if let Some(seen) = &self.casters_seen {
            seen.lock().unwrap().write(offset, data);
        }
    }

    pub(crate) fn shadow_commands_saved(&self) -> u64 {
        self.casters_seen.as_ref().map_or(0, |s| s.lock().unwrap().saved)
    }

    pub fn instance_buffer(&self) -> &wgpu::Buffer {
        &self.instances
    }

    /// the wire segment arena (`Target::PropWires`).
    pub fn wire_buffer(&self) -> &wgpu::Buffer {
        &self.wires
    }

    /// the lamp lights of the resident tiles (`GpuLampLight` slots; `Target::PropLights`).
    pub fn lights_buffer(&self) -> &wgpu::Buffer {
        &self.lights
    }

    /// `[slots in use (high-water), capacity, 0, 0]` of `lights_buffer`.
    pub fn light_count_buffer(&self) -> &wgpu::Buffer {
        &self.light_count
    }

    /// the lamp-light slots in use (written when it changes).
    pub fn set_light_count(&self, queue: &wgpu::Queue, n: u32) {
        queue.write_buffer(&self.light_count, 0, bytemuck::cast_slice(&[n.min(LIGHT_CAPACITY), LIGHT_CAPACITY, 0, 0]));
    }

    /// This frame's lamp channel states (a few hundred words).
    pub fn write_lamps(&self, queue: &wgpu::Queue, lamps: &[u32]) {
        let n = lamps.len().min(LAMP_CAPACITY as usize);
        if n > 0 {
            queue.write_buffer(&self.lamps, 0, bytemuck::cast_slice(&lamps[..n]));
        }
    }

    pub fn set_timestamps(&self, ts: Option<(wgpu::QuerySet, u32)>) {
        *self.timing.lock().unwrap() = ts;
    }

    /// Body identity and original prop slot, including each carried part.
    pub fn set_loose_parts(&self, parts: impl Iterator<Item = (u32, u32)>) {
        if let Some(pages) = &self.piece_pages { pages.set_parts(parts); }
    }

    pub fn loose_page_status(&self) -> serde_json::Value {
        match &self.piece_pages {
            Some(pages) => pages.status(),
            None => serde_json::json!({"fallback": self.piece_fallback, "sample": null}),
        }
    }

    pub fn stats_buffer(&self) -> &wgpu::Buffer {
        &self.stats
    }

    /// Sample only when a visible, separately uploaded plant opts into wind.
    pub fn placed_wind(&self, look: &LookGpu) -> Option<PlantWind> {
        let mut feat = self.features.load(Ordering::Relaxed);
        (self.enabled() && feat & F_WIND != 0).then(|| self.wind_inputs(&mut feat, look).0)
    }

    fn wind_inputs(&self, feat: &mut u32, look: &LookGpu) -> (PlantWind, u32, Option<[f64; 2]>) {
        let mut t = f32::from_bits(self.phase().0);
        // Default: a light westerly (the bay breeze), amplitude 6 cm at the crown of a 1x tree.
        // Under `--weather-fx`, wind direction, gusting sway amplitude and normalized speed follow
        // the live weather state (gentle bay breeze in clear air, brisk sway in rain, gale in storm).
        let mut fig_air = None;
        let (wind_dir, wind_amp, wind_speed_norm, rain_milli) = if (*feat & F_WIND) != 0 && look.sky.options().weather_fx {
            *feat |= F_WEATHER_WIND;
            if t == 0.0 {
                t = look.sky.world_time().rem_euclid(3600.0) as f32;
            }
            let wx = look.sky.weather();
            // WeatherState.wind already includes the gust. Only the phase
            // clock uses sustained wind in continuous weather.
            fig_air = Some(wx.wind);
            let (d, a, mut sn) = weather_wind_params(&wx);
            // (continuous weather) the sway's rates (`pr.wire.w`, phases on the clock) from the
            // sustained wind, the gust in its amplitude only (sky.rs `clock_wind`)
            let (wind, gust) = crate::sky::clock_wind(&look.sky.options(), &wx);
            if gust != wx.gust {
                sn = weather_wind_params(&eo_sky::WeatherState { wind, gust, ..wx }).2;
            }
            let rm = ((wx.rain_mm_h / 22.0).clamp(0.0, 1.0) * 1000.0).round() as u32;
            (d, a, sn, rm)
        } else {
            ([0.94f32, 0.34], 0.06, 0.0, 0)
        };
        // (`plant/wind.sway`, a live setting; 1.0 unset, so the number is the one before)
        let wind_amp = wind_amp * crate::veg_family::catalog::plant_settings::sway();
        let wind = PlantWind {
            t, wd: wind_dir, amp: wind_amp, ws: wind_speed_norm,
            weather: *feat & F_WEATHER_WIND != 0,
        };
        (wind, rain_milli, fig_air)
    }

    /// The camera's uniforms (after the look's update). `occlusion`: whether
    /// this frame's camera view is culled in the occlusion pass (Hi-Z).
    pub fn update(&self, queue: &wgpu::Queue, cam: &Camera, look: &LookGpu, occlusion: bool) {
        self.update_with_suppress(queue, cam, look, occlusion, false);
    }

    /// As [`Self::update`], optionally suppressing all exterior props/wires/shadow casters
    /// when the camera is deep inside an enclosed underground station (`--no-underground-cull`).
    pub fn update_with_suppress(&self, queue: &wgpu::Queue, cam: &Camera, look: &LookGpu, occlusion: bool, suppress: bool) {
        self.update_with_cameras(queue, &crate::FrameCameras::new(cam, [0.; 2]), look, occlusion, suppress, None);
    }

    pub(crate) fn update_with_cameras(
        &self, queue: &wgpu::Queue, cameras: &crate::FrameCameras<'_>, look: &LookGpu,
        occlusion: bool, suppress: bool,
        trace: Option<crate::rt_scene::grove::View<'_>>,
    ) {
        let cam = &cameras.sampled;
        if suppress {
            if let Some(grove) = &self.grove {
                grove.update(queue, &self.vbuf, &self.ibuf, cam, look, false, (0, 0), None);
            }
            // Settling can prepare the TLAS before the next cull pass. A
            // suppressed exterior must never offer the last outdoor pose.
            if let Some(raster) = &self.brick_raster {
                raster.invalidate();
            }
            self.cam_in_range.store(false, Ordering::Relaxed);
            self.close_boats_in_range.store(false, Ordering::Relaxed);
            self.shadow_in_range.store(false, Ordering::Relaxed);
            self.wires_in_range.store(false, Ordering::Relaxed);
            self.camera_late.store(occlusion, Ordering::Relaxed);
            let prev = {
                let mut vs = self.vel_state.lock().unwrap();
                vs.invalidate();
                vs.uploaded
            };
            if let Some(Some(v)) = self.vel.get() {
                queue.write_buffer(&v.prev_buf, 0, bytemuck::bytes_of(&prev));
            }
            return;
        }
        let mut feat = self.features.load(Ordering::Relaxed);
        let w = self.wire_look;
        let (wind, rain_milli, fig_air) = self.wind_inputs(&mut feat, look);
        let PlantWind { t, wd: wind_dir, amp: wind_amp, ws: wind_speed_norm, .. } = wind;
        let mut grove_draws = (false, false);
        if let Some(f) = &self.foliage {
            let left = f.update(queue, &self.ibuf, &self.casters.meshes, cam.eye.to_array(), look.encoded_shadow_mask());
            if let Some(grove) = &self.grove {
                grove_draws = grove.update(queue, &self.vbuf, &self.ibuf, cam, look,
                    self.enabled() && self.high_water() > 0, left,
                    trace.map(|view| (view, crate::rt_scene::grove::pose(feat, t, wind_dir, wind_amp, wind_speed_norm))));
            }
        }
        let vp = cam.view_proj();
        let planes = frustum_planes(vp).map(|p| p.to_array());
        // Conservative CPU AABB reject for props camera cull, shadow cascades and overhead wires:
        // when the camera is far above all resident props (e.g. 1200 m overview), every instance
        // fails `d * pr_reach < m.lod.w` or frustum checks, so skipping both GPU culls is exact.
        let (cam_in, shadow_in, wires_in, close_boats) = match *self.resident_bounds.lock().unwrap() {
            None => (true, true, true, true),
            Some(rb) => {
                let mask = look.encoded_shadow_mask() & 0b111;
                let cvps = if mask != 0 { Some(look.shadow_cascade_vps()) } else { None };
                let cplanes: Option<[[[f32; 4]; 6]; 3]> = cvps.as_ref().map(|v| [cascade_planes_from_vp(&v[0]), cascade_planes_from_vp(&v[1]), cascade_planes_from_vp(&v[2])]);
                let test_region = |reg: Option<PropRegion>, extent: f32, reach: f32| -> (bool, bool) {
                    let Some(r) = reg else { return (false, false) };
                    let pad = (extent * r.max_scale.max(1.0) + 24.0).max(32.0);
                    let mn = [r.min[0] - pad, r.min[1] - pad, r.min[2] - pad];
                    let mx = [r.max[0] + pad, r.max[1] + pad, r.max[2] + pad];
                    if prop_aabb_dist(cam.eye, mn, mx) > reach {
                        return (false, false);
                    }
                    let in_cam = prop_aabb_in_planes(mn, mx, &planes);
                    let in_sh = cplanes.as_ref().is_some_and(|cp| (0..3).any(|c| (mask & (1 << c)) != 0 && prop_aabb_in_planes(mn, mx, &cp[c])));
                    (in_cam, in_sh)
                };
                let (sc, ss) = test_region(rb.street, self.max_street_extent_m, self.max_street_reach_m);
                let (yc, ys) = test_region(rb.yards, self.max_yard_extent_m, self.max_yard_reach_m);
                let (bc, bs) = test_region(rb.boats, self.max_boat_extent_m, self.max_boat_reach_m);
                let w_in = rb.wires.is_some_and(|r| {
                    let pad = 32.0;
                    let mn = [r.min[0] - pad, r.min[1] - pad, r.min[2] - pad];
                    let mx = [r.max[0] + pad, r.max[1] + pad, r.max[2] + pad];
                    prop_aabb_dist(cam.eye, mn, mx) <= self.wire_look.fade_far_m + 32.0 && prop_aabb_in_planes(mn, mx, &planes)
                });
                let close_boats = self.boat_glass.is_some() && bc && rb.boats.is_some_and(|r|
                    prop_aabb_dist(cam.eye, r.min, r.max) <= crate::props_lib2::BOAT_INTERIOR_EDGE_M + self.max_boat_extent_m * r.max_scale.max(1.0));
                (sc || yc || bc, ss || ys || bs, w_in, close_boats)
            }
        };
        let cam_in = cam_in || grove_draws.0;
        let shadow_in = shadow_in || grove_draws.1;
        self.cam_in_range.store(cam_in, Ordering::Relaxed);
        self.close_boats_in_range.store(close_boats, Ordering::Relaxed);
        self.shadow_in_range.store(shadow_in, Ordering::Relaxed);
        self.wires_in_range.store(wires_in, Ordering::Relaxed);
        let lf = look.frame();
        if let Some(wind) = &self.rt_wind {
            wind.set_view(cameras, lf.key_dir, look.sun_shadow_active());
        }
        let exposure = lf.exposure.max(1e-6) as f32;
        // (`--look cinematic`, stage L2) at night a lit signal's lens bright enough to bloom (`CINE_SIGNAL_LENS_GAIN`).
        let lens_gain = if look.options.look.is_cinematic() { 1.0 + (CINE_SIGNAL_LENS_GAIN - 1.0) * eo_sky::night::lamps_on(lf.model.sun.altitude_deg) as f32 } else { 1.0 };
        let aces = *self.lens_scale.lock().unwrap() * lens_gain;
        let counts = [self.high_water(), self.mesh_count, INSTANCE_CAPACITY, self.model_count];
        // (G2) the least drawn height a plant casts into the near cascade at, from that cascade's
        // texel and the sun (`PrParams.mode.w`); `--no-plant-cast-rule` clears the bit and the
        // cull reads the models' own tables as before.
        let mut plant_h0 = 0u32;
        if feat & F_PLANT_CAST != 0 {
            let height_rule = crate::rigid_vegetation::caster::height_rule(
                self.foliage.is_some(),
                eo_landmarks::vegetation::plant_detail().plant_cast_rule,
            );
            match (height_rule, look.cascade_summary().first()) {
                (true, Some(&(_, texel))) => {
                    let h0 = crate::props_lib2::plant_cast_h0(texel, lf.model.sun.altitude_deg);
                    plant_h0 = h0.to_bits();
                    // the height in the log whenever it moves by 5 % (a shot's lens, the sun), so
                    // a capture shows the rule ran and at what height
                    static LOGGED: AtomicU32 = AtomicU32::new(0);
                    let last = f32::from_bits(LOGGED.load(Ordering::Relaxed));
                    if (h0 - last).abs() > 0.05 * last.max(1e-6) {
                        LOGGED.store(plant_h0, Ordering::Relaxed);
                        eprintln!("props2: plant cast rule (G2): near cascade texel {:.2} cm, sun {:.1} deg up, h0 {:.2} cm", texel * 100.0, lf.model.sun.altitude_deg, h0 * 100.0);
                    }
                }
                _ => feat &= !F_PLANT_CAST,
            }
        }
        if crate::pbr_pipeline::screen_cull() {
            feat |= F_SCREEN_CULL;
        }
        set_tree_shadow_detail(look.options.tree_shadow_detail);
        let detail = tree_shadow_detail();
        if detail {
            feat |= F_TREE_SHADOW;
        }
        TREE_SHADOW_TRACED.store(detail && crate::tree_impostors::enabled(), Ordering::Relaxed);
        let base = PrParams {
            planes,
            cam: [cam.eye.x, cam.eye.y, cam.eye.z, if self.foliage.is_some() {
                let reference = (crate::camera::GAME_FOV_Y_DEG * 0.5).to_radians().tan();
                reference * look.drs_active_size().1 as f32 / (1080.0 * (cam.fov_y_deg * 0.5).to_radians().tan())
            } else { 0.0 }],
            counts,
            mode: [0, 0, feat, plant_h0],
            view_proj: vp.to_cols_array_2d(),
            lens: [aces / exposure, self.alpha_test, t, self.face_count as f32],
            dome: self.dome,
            wind: [wind_dir[0], wind_dir[1], wind_amp, w.pixel_half_width_rad],
            wire: [w.fade_near_m, w.fade_far_m, w.min_coverage, wind_speed_norm],
            extra: [self.wire_high_water(), rain_milli, self.grade_model.load(Ordering::Relaxed), self.hero_layers],
        };
        // Run S: only the cascades refreshed this frame (+ the camera when there is no occlusion pass).
        let cascade_bits = if shadow_in { (look.encoded_shadow_mask() & 0b111) << 1 } else { 0 };
        let cam_bits = if occlusion || !cam_in { 0 } else { 0b110001 };
        let run_s = cascade_bits | cam_bits;
        if let Some(pages) = &self.piece_pages { pages.upload(queue, &self.ibuf); }
        self.kinds.update(queue, &self.models);
        let s = PrParams { mode: [run_s, run_s, feat, plant_h0], ..base };
        let c = PrParams { mode: [0b110001, 0b110001, feat, plant_h0], ..base };
        queue.write_buffer(&self.params_s, 0, bytemuck::bytes_of(&s));
        if let Some((cull, _)) = &self.page_cull {
            let mut p = cull.wind.lock().unwrap();
            (p.wind, p.ws, p.rain, p.mode) = (s.wind, s.wire[3], s.extra[1] as f32 * 0.001, s.mode[2]);
        }
        queue.write_buffer(&self.params_c, 0, bytemuck::bytes_of(&c));
        let prev = self.vel_state.lock().unwrap().step(
            cam.eye,
            PrVelSnapshot {
                t,
                wind_dir,
                wind_amp,
                wind_speed_norm,
                rain_milli: rain_milli as f32,
                weather_wind_bits: (feat & F_WEATHER_WIND) as f32,
                wind_enabled: (feat & F_WIND) != 0,
            },
        );
        if let Some(poses) = &self.fig_poses {
            use crate::rigid_vegetation::skeleton::Wind;
            let enabled = feat & F_WIND != 0;
            let current = Wind {
                seconds: t,
                direction_xz: fig_air.map_or(wind_dir, |v| v.map(|x| x as f32)),
                speed: wind_speed_norm,
                amplitude_m: if enabled { wind_amp } else { 0. },
                // Without weather effects keep the same gentle bay breeze
                // as the shared prop driver. Never invert the rate clamp.
                speed_m_s: if enabled { fig_air.map_or(1.8, |v| v[0].hypot(v[1]) as f32) } else { 0. },
            };
            poses.update(queue, &self.lamps, current, (prev.clock[3] > 0.5).then_some(prev.clock[0]));
            if let Some(raster) = &self.brick_raster {
                let n = if self.enabled() && (cam_in || shadow_in) { self.high_water() } else { 0 };
                raster.update(queue, poses, cam, look, n);
            }
        }
        if let Some(Some(v)) = self.vel.get() {
            queue.write_buffer(&v.prev_buf, 0, bytemuck::bytes_of(&prev));
        }
        // the wire draw: 6 vertices a slot over every slot (culled slots degenerate,
        // fixed blend order); word 4 counts the segments the cull kept.
        queue.write_buffer(&self.wire_args, 0, bytemuck::cast_slice(&[6u32, self.wire_high_water(), 0, 0, 0, 0, 0, 0]));
        self.camera_late.store(occlusion, Ordering::Relaxed);
        let f = PrFrame {
            view_proj: vp.to_cols_array_2d(),
            cam_pos: cam.eye.extend(1.0).to_array(),
            sun_dir: [0.0, 1.0, 0.0, 0.0],
            sun_color: [1.0, 1.0, 1.0, 0.0],
            ambient_sky: [0.0; 4],
            ambient_ground: [0.0; 4],
            copy_step: [0.0, 0.0, 0.0, self.cc0_run.load(Ordering::Relaxed) as f32],
        };
        queue.write_buffer(&self.frame, 0, bytemuck::bytes_of(&f));
    }

    /// Empty timestamp passes (a query a frame resolves is always written).
    fn empty_ts(enc: &mut wgpu::CommandEncoder, ts: &Option<(wgpu::QuerySet, u32)>, slot: u32) {
        if let Some((q, b)) = ts {
            enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("props idle"),
                timestamp_writes: Some(wgpu::ComputePassTimestampWrites { query_set: q, beginning_of_pass_write_index: Some(b + slot), end_of_pass_write_index: Some(b + slot + 1) }),
            });
        }
    }

    /// A skipped prepass must not replay a point command from the last
    /// camera or leave a selection marker for a late camera cull.
    pub(crate) fn discard_brick_selection(&self, enc: &mut wgpu::CommandEncoder) {
        self.active.store(false, Ordering::Relaxed);
        self.wires_active.store(false, Ordering::Relaxed);
        enc.clear_buffer(&self.stats, 0, None);
        if let Some(raster) = &self.brick_raster {
            raster.invalidate();
            raster.encode(enc, &self.cmds, None);
        }
    }

    /// Before the city pass, after `LookGpu::encode_shadows` (and the agents'
    /// casters): the cascades' cull and their casters.
    pub fn encode_pre(&self, enc: &mut wgpu::CommandEncoder, look: &LookGpu) {
        self.encode_pre_with(enc, look, true);
    }

    /// `encode_pre`; without `casters` the caller draws them (`draw_shadow_view`)
    /// in a pass of its own (`--merge-caster-passes`).
    pub(crate) fn encode_pre_with(&self, enc: &mut wgpu::CommandEncoder, look: &LookGpu, casters: bool) {
        let n = self.high_water();
        let nw = self.wire_high_water();
        let cam_ok = self.cam_in_range.load(Ordering::Relaxed);
        let shadow_ok = self.shadow_in_range.load(Ordering::Relaxed);
        let any_on = self.enabled() && n > 0 && (cam_ok || shadow_ok);
        let wires_on = self.enabled() && nw > 0 && self.wires_in_range.load(Ordering::Relaxed);
        self.active.store(self.enabled() && n > 0 && cam_ok, Ordering::Relaxed);
        self.wires_active.store(wires_on, Ordering::Relaxed);
        if let Some(c) = self.counted.get() {
            c.set_active(any_on);
        }
        if let Some(pages) = &self.piece_pages { pages.begin(enc, any_on); }
        let ts = self.timing.lock().unwrap().clone();
        if !any_on {
            self.discard_brick_selection(enc);
            Self::empty_ts(enc, &ts, 0);
            Self::empty_ts(enc, &ts, 2);
            if wires_on && !self.camera_late.load(Ordering::Relaxed) {
                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("props-wire-cull"), timestamp_writes: None });
                pass.set_pipeline(&self.wire_cull_s);
                pass.set_bind_group(0, &self.wire_cull_bg_s, &[]);
                pass.dispatch_workgroups(nw.div_ceil(64), 1, 1);
            }
            return;
        }
        enc.clear_buffer(&self.counts, 0, None);
        enc.clear_buffer(&self.stats, 0, None);
        // Include both brick reductions and material resolution in the
        // existing prop cull interval, even when the camera culls after Hi-Z.
        let started = self.brick_raster.as_ref()
            .is_some_and(|raster| raster.encode(enc, &self.cmds, ts.as_ref()));
        let mask = if shadow_ok { look.encoded_shadow_mask() } else { 0 };
        if let Some(f) = &self.foliage { f.culled(cam_ok, mask); }
        let list: Vec<usize> = (0..3).filter(|c| mask & (1 << c) != 0).collect();
        let cam_late = self.camera_late.load(Ordering::Relaxed);
        let tw = ts.as_ref().map(|(q, b)| wgpu::ComputePassTimestampWrites {
            query_set: q,
            beginning_of_pass_write_index: (!started).then_some(*b),
            end_of_pass_write_index: Some(*b + 1),
        });
        if list.is_empty() && (cam_late || !cam_ok) {
            if tw.is_some() {
                enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("props cull end"),
                    timestamp_writes: tw,
                });
            }
        } else {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("props-cull"), timestamp_writes: tw });
            pass.set_bind_group(0, &self.cull_bg_s, &[]);
            let groups = n.div_ceil(64);
            for (k, p) in self.cull_s.iter().enumerate() {
                pass.set_pipeline(p);
                pass.dispatch_workgroups(if k == 1 { self.offsets_groups } else { groups }, 1, 1);
            }
            if let Some(pages) = &self.piece_pages { pages.encode(&mut pass, false); }
            // the wires, when the camera is culled here (occlusion off).
            if wires_on && !cam_late {
                pass.set_pipeline(&self.wire_cull_s);
                pass.set_bind_group(0, &self.wire_cull_bg_s, &[]);
                pass.dispatch_workgroups(nw.div_ceil(64), 1, 1);
            }
        }
        if list.is_empty() || !casters {
            Self::empty_ts(enc, &ts, 2);
        }
        let layers = look.shadow_layer_views();
        for (k, &c) in list.iter().enumerate().filter(|_| casters) {
            let tw = ts.as_ref().map(|(q, b)| wgpu::RenderPassTimestampWrites {
                query_set: q,
                beginning_of_pass_write_index: (k == 0).then_some(*b + 2),
                end_of_pass_write_index: (k == list.len() - 1).then_some(*b + 3),
            });
            let tw = tw.filter(|t| t.beginning_of_pass_write_index.is_some() || t.end_of_pass_write_index.is_some());
            let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("props-casters"),
                color_attachments: &[],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &layers[c],
                    depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Load, store: wgpu::StoreOp::Store }),
                    stencil_ops: None,
                }),
                timestamp_writes: tw,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            self.draw_shadow_view(&mut pass, c, c, look);
        }
    }

    pub(crate) fn projected_shadow_rect(&self, compact: bool) -> Option<[u32; 4]> {
        self.brick_raster.as_ref()?.shadow_rect(compact)
    }

    pub(crate) fn draw_shadow_view(&self, pass: &mut wgpu::RenderPass<'_>, c: usize, view: usize, look: &LookGpu) {
        self.draw_shadow_lists(pass, c, view, look, None);
    }

    /// (`--posed-page-cull`) Page `slot`'s casters: cascade 0's, drawn from the
    /// page's own lists. Only after `encode_page_cull` returned true.
    pub(crate) fn draw_page_shadow(&self, pass: &mut wgpu::RenderPass<'_>, slot: usize, view: usize, look: &LookGpu) {
        self.draw_shadow_lists(pass, 0, view, look, Some(slot as u64));
    }

    pub(crate) fn page_cull(&self) -> Option<&crate::props_page_cull::PageCull> {
        self.page_cull.as_ref().map(|c| &c.0)
    }

    /// Make the lists of the pages in `pages` (bits by slot), after this frame's
    /// cascade cull. False: not asked for, off, or nothing casts.
    pub(crate) fn encode_page_cull(&self, device: &wgpu::Device, queue: &wgpu::Queue, enc: &mut wgpu::CommandEncoder, views: &wgpu::Buffer, matrices: &[[f32; 64]; 8], pages: u32) -> bool {
        let Some((cull, _)) = self.page_cull.as_ref().filter(|_| crate::props_page_cull::on()) else { return false };
        if !self.enabled() || self.high_water() == 0 || !self.shadow_in_range.load(Ordering::Relaxed) {
            return false;
        }
        cull.set_views(matrices);
        cull.encode(device, queue, enc, &self.instances, &self.visible_words, &self.cmds, views, pages);
        true
    }

    fn draw_shadow_lists(&self, pass: &mut wgpu::RenderPass<'_>, c: usize, view: usize, look: &LookGpu, page: Option<u64>) {
        if !self.enabled() || self.high_water() == 0 || !self.shadow_in_range.load(Ordering::Relaxed) { return; }
        pass.set_bind_group(0, &self.view_bg, &[(view as u64 * 256) as u32]);
        pass.set_bind_group(2, &self.data_bg, &[]);
        pass.set_vertex_buffer(0, self.vbuf.slice(..));
        pass.set_index_buffer(self.ibuf.slice(..), wgpu::IndexFormat::Uint32);
        let v = 1 + c as u64;
        pass.set_pipeline(if look.options.z_stabilize { &self.shadow_sloped } else { &self.shadow });
        if c == 0 && let Some(grove) = &self.grove {
            let consumer = if view == 0 { grove::Consumer::Sun } else { grove::Consumer::Page };
            // (`--posed-page-cull`) a page draws only the grove plants that reach it
            match (page, &self.page_cull) {
                (Some(page), Some((cull, _))) => {
                    let test = cull.page_test(page as usize);
                    cull.count_grove(page as usize, grove.draw(pass, consumer, &self.data_bg, Some(&test)));
                }
                _ => {
                    grove.draw(pass, consumer, &self.data_bg, None);
                }
            }
        }
        // Projected points are in the original cascade's clip coordinates.
        // Only the indexed casters can follow a virtual page's cropped view.
        if let (Some(page), Some((cull, bg))) = (page, &self.page_cull) {
            let m = u64::from(self.mesh_count);
            // the page's commands keep the list's slots, so the list's own count bounds them
            let own = |pass: &mut wgpu::RenderPass<'_>, part: u64| {
                let list = v * 2 + part;
                let Some(max) = self.list_max(list) else { return };
                let at = (page * 2 + part) * m * DRAW_ARGS_BYTES;
                if let Some(c) = self.counted.get() {
                    crate::counted::draw_indexed(pass, Some(c), list as usize, &cull.cmds, at, &self.list_counts, list * 4, max);
                } else if self.indirect_count {
                    pass.multi_draw_indexed_indirect_count(&cull.cmds, at, &self.list_counts, list * 4, max);
                } else {
                    pass.multi_draw_indexed_indirect(&cull.cmds, at, max);
                }
            };
            pass.set_bind_group(2, bg, &[]);
            own(pass, 0);
            pass.set_pipeline(if look.options.z_stabilize { &self.shadow_cut_sloped } else { &self.shadow_cut });
            own(pass, 1);
            pass.set_bind_group(2, &self.data_bg, &[]);
            return;
        }
        if view == c {
            self.draw_list(pass, v * 2);
        } else {
            self.draw_indexed_population(pass, v * 2);
        }
        pass.set_pipeline(if look.options.z_stabilize { &self.shadow_cut_sloped } else { &self.shadow_cut });
        self.draw_list(pass, v * 2 + 1);
    }

    /// One compacted command list (props2): count-driven where the device can,
    /// else bounded by the count emulation (Metal).
    fn draw_list(&self, pass: &mut wgpu::RenderPass<'_>, list: u64) {
        if list == 0 && let Some(grove) = &self.grove {
            grove.draw(pass, grove::Consumer::Camera, &self.data_bg, None);
        }
        self.draw_population(pass, list);
    }

    fn draw_population(&self, pass: &mut wgpu::RenderPass<'_>, list: u64) {
        if matches!(list, 0 | 2) && let Some(raster) = &self.brick_raster {
            raster.draw(pass, &self.cmds, &self.vbuf, list == 2);
        }
        self.draw_indexed_population(pass, list);
    }

    /// The most commands list `list` is drawn with (None: none of them).
    fn list_max(&self, list: u64) -> Option<u32> {
        // (`--leaf-pbr`) a camera view's alpha-tested list ends where the routed meshes' slots begin
        let max = match &self.leaf_pbr {
            Some(lp) if Self::lp_list(list) => lp.first,
            _ => self.mesh_count,
        };
        // the cascades' lists (2..8, also the virtual pages'): no more meshes than the models written can name
        let max = match &self.casters_seen {
            Some(seen) if (2..8).contains(&list) && crate::shadow_bounds::on() => {
                let drawn = self.counted.get().map_or(max, |c| c.bound(list as usize).min(max));
                let mut seen = seen.lock().unwrap();
                let cap = max.min(seen.caps()[list as usize / 2 - 1][list as usize % 2]);
                seen.saved += u64::from(drawn.saturating_sub(cap));
                cap
            }
            _ => max,
        };
        (max > 0).then_some(max)
    }

    fn draw_indexed_population(&self, pass: &mut wgpu::RenderPass<'_>, list: u64) {
        let m = self.mesh_count as u64;
        let Some(max) = self.list_max(list) else { return };
        if let Some(c) = self.counted.get() {
            crate::counted::draw_indexed(pass, Some(c), list as usize, &self.cmds, list * m * DRAW_ARGS_BYTES, &self.list_counts, list * 4, max);
        } else if self.indirect_count {
            pass.multi_draw_indexed_indirect_count(&self.cmds, list * m * DRAW_ARGS_BYTES, &self.list_counts, list * 4, max);
        } else {
            pass.multi_draw_indexed_indirect(&self.cmds, list * m * DRAW_ARGS_BYTES, max);
        }
    }

    /// (`--leaf-pbr`) The lists the cull routes (props_cull.wgsl `pr_lp_view`): the alpha-tested
    /// parts of the camera (list 1) and of its cross-fade pair (9, 11).
    fn lp_list(list: u64) -> bool {
        list % 2 == 1 && matches!(list / 2, 0 | 4 | 5)
    }

    /// (`--leaf-pbr`) Number of uncompacted CPU indirect draws emitted per frame for routed leaf meshes (3 lists).
    pub fn leaf_pbr_routed_draws(&self) -> u32 {
        if self.counted.get().is_some() || self.indirect_count {
            return 0;
        }
        self.leaf_pbr.as_ref().map_or(0, |lp| 3 * self.mesh_count.saturating_sub(lp.first))
    }

    /// (`--leaf-pbr`) The compacted routed meshes' commands of list `list` (in `[lp.first .. mesh_count)`),
    /// count-driven where supported, else bounded by the count emulation (Metal).
    fn draw_routed(&self, pass: &mut wgpu::RenderPass<'_>, lp: &LeafPbr, list: u64) {
        let m = self.mesh_count as u64;
        let slot = match list {
            1 => 0u64,
            9 => 1,
            _ => 2,
        };
        let count_idx = VIEWS * 2 + slot;
        let offset = (list * m + lp.first as u64) * DRAW_ARGS_BYTES;
        let max = self.mesh_count - lp.first;
        if let Some(c) = self.counted.get() {
            crate::counted::draw_indexed(pass, Some(c), count_idx as usize, &self.cmds, offset, &self.list_counts, count_idx * 4, max);
        } else if self.indirect_count {
            pass.multi_draw_indexed_indirect_count(&self.cmds, offset, &self.list_counts, count_idx * 4, max);
        } else {
            pass.multi_draw_indexed_indirect(&self.cmds, offset, max);
        }
    }

    /// Inside the occlusion compute pass, after the pyramid: the camera view
    /// tested against it (`hzb_bg`: `OcclusionGpu::late_bgl`'s group).
    pub fn cull_camera(&self, pass: &mut wgpu::ComputePass<'_>, hzb_bg: &wgpu::BindGroup) {
        if !self.camera_late.load(Ordering::Relaxed) {
            return;
        }
        if self.active.load(Ordering::Relaxed) {
            let groups = self.high_water().div_ceil(64);
            pass.set_bind_group(0, &self.cull_bg_c, &[]);
            pass.set_bind_group(1, hzb_bg, &[]);
            for (k, p) in self.cull_c.iter().enumerate() {
                pass.set_pipeline(p);
                pass.dispatch_workgroups(if k == 1 { self.offsets_groups } else { groups }, 1, 1);
            }
            if let Some(pages) = &self.piece_pages { pages.encode(pass, true); }
        }
        // the wire segments against the same pyramid.
        if self.wires_active.load(Ordering::Relaxed) {
            pass.set_pipeline(&self.wire_cull_c);
            pass.set_bind_group(0, &self.wire_cull_bg_c, &[]);
            pass.set_bind_group(1, hzb_bg, &[]);
            pass.dispatch_workgroups(self.wire_high_water().div_ceil(64), 1, 1);
        }
    }

    pub(crate) fn preview_layouts(&self) -> [wgpu::BindGroupLayout; 3] {
        std::array::from_fn(|i| self.opaque.get_bind_group_layout(i as u32))
    }

    pub(crate) fn draw_with(&self, pass: &mut wgpu::RenderPass<'_>, look: &LookGpu, pipes: [&wgpu::RenderPipeline; 4]) {
        self.draw_color_with(pass, look, true, pipes);
    }

    fn bind_draw(&self, pass: &mut wgpu::RenderPass<'_>, look: &LookGpu) {
        pass.set_bind_group(0, self.draw_bg_cc0.get().unwrap_or(&self.draw_bg), &[]);
        look.bind_main(pass);
        pass.set_bind_group(2, &self.data_bg, &[]);
        pass.set_vertex_buffer(0, self.vbuf.slice(..));
        pass.set_index_buffer(self.ibuf.slice(..), wgpu::IndexFormat::Uint32);
    }

    /// Draw the opaque lists once, alongside the city's reflection receivers.
    pub(crate) fn draw_receivers(&self, pass: &mut wgpu::RenderPass<'_>, look: &LookGpu) -> bool {
        let Some([opaque, fade]) = &self.receivers else { return false };
        if !self.active.load(Ordering::Relaxed) { return false; }
        self.bind_draw(pass, look);
        pass.set_pipeline(opaque);
        self.draw_list(pass, 0);
        pass.set_pipeline(fade);
        self.draw_list(pass, 8);
        self.draw_list(pass, 10);
        true
    }

    /// Without the G-buffer the camera pass still draws the full list.
    pub fn draw(&self, pass: &mut wgpu::RenderPass<'_>, look: &LookGpu) {
        self.draw_color(pass, look, true);
    }

    pub(crate) fn draw_rest(&self, pass: &mut wgpu::RenderPass<'_>, look: &LookGpu) {
        self.draw_color(pass, look, self.receivers.is_none());
    }

    fn draw_color(&self, pass: &mut wgpu::RenderPass<'_>, look: &LookGpu, opaque: bool) {
        // (`--cutout-early-tests` over lab toggle `prop_cut_prepass`, each where it was built)
        let cp = self.cut_prepass.as_ref();
        let early = cp.filter(|_| crate::early_tests::cutout()).and_then(|cp| Some((cp, cp.early.as_ref()?)));
        let late = cp.filter(|_| cut_prepass()).and_then(|cp| Some((cp, cp.shade.as_ref()?)));
        match early.or(late) {
            Some((cp, shade)) => self.draw_color_prepass(pass, look, opaque, cp, shade),
            None => self.draw_color_with(pass, look, opaque, [&self.opaque, &self.cutout, &self.opaque_fade, &self.cutout_fade]),
        }
    }

    /// (`prop_cut_prepass`, `--cutout-early-tests`) As `draw_color_with`, the cutout lists'
    /// depth laid first, then their `shade` at equal depth (its own tests kept, so a pixel's
    /// survivor is the same fragment). The depth is written list by list in `draw_color_with`'s
    /// order, so where two lists meet at one depth the same one holds it.
    fn draw_color_prepass(&self, pass: &mut wgpu::RenderPass<'_>, look: &LookGpu, opaque: bool, cp: &CutPrepass, shade: &[wgpu::RenderPipeline; 2]) {
        if !self.active.load(Ordering::Relaxed) { return; }
        self.bind_draw(pass, look);
        if opaque {
            pass.set_pipeline(&self.opaque);
            self.draw_list(pass, 0);
        }
        pass.set_pipeline(&cp.depth);
        self.draw_list(pass, 1);
        if opaque {
            pass.set_pipeline(&self.opaque_fade);
            self.draw_list(pass, 8);
            self.draw_list(pass, 10);
        }
        pass.set_pipeline(&cp.depth_fade);
        self.draw_list(pass, 9);
        self.draw_list(pass, 11);
        pass.set_pipeline(&shade[0]);
        self.draw_list(pass, 1);
        pass.set_pipeline(&shade[1]);
        self.draw_list(pass, 9);
        self.draw_list(pass, 11);
        self.draw_leaves(pass);
    }

    fn draw_color_with(&self, pass: &mut wgpu::RenderPass<'_>, look: &LookGpu, opaque: bool, pipes: [&wgpu::RenderPipeline; 4]) {
        if !self.active.load(Ordering::Relaxed) { return; }
        self.bind_draw(pass, look);
        if opaque {
            pass.set_pipeline(pipes[0]);
            self.draw_list(pass, 0);
        }
        pass.set_pipeline(pipes[1]);
        self.draw_list(pass, 1);
        // the cross-fade pair (leaving level 8/9, arriving level 10/11).
        if opaque {
            pass.set_pipeline(pipes[2]);
            self.draw_list(pass, 8);
            self.draw_list(pass, 10);
        }
        pass.set_pipeline(pipes[3]);
        self.draw_list(pass, 9);
        self.draw_list(pass, 11);
        self.draw_leaves(pass);
    }

    /// The leaf pipeline's lists and the falling leaves, after the props' own lists.
    fn draw_leaves(&self, pass: &mut wgpu::RenderPass<'_>) {
        // (`--leaf-pbr`) the arbor leaves in the leaf pipeline
        if let Some(lp) = &self.leaf_pbr {
            pass.set_pipeline(&lp.cut);
            self.draw_routed(pass, lp, 1);
            pass.set_pipeline(&lp.cut_fade);
            self.draw_routed(pass, lp, 9);
            self.draw_routed(pass, lp, 11);
        }
        // (`--leaf-fall`) the falling leaves, while trees are listed
        if let Some(lf) = &self.leaf_fall
            && lf.trees.load(Ordering::Relaxed) > 0
        {
            pass.set_pipeline(&lf.pipe);
            pass.set_bind_group(3, &lf.bg, &[]);
            pass.draw(0..6, 0..FALL_SLOTS);
        }
    }

    fn init_velocity(&self) -> Option<PropVel> {
        if self.sample_count != 1 || self.debug_ids {
            return None;
        }
        let d = &self.device;
        let initial_prev = self.vel_state.lock().unwrap().uploaded;
        let prev_buf = d.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("prop-vel-prev"),
            contents: bytemuck::bytes_of(&initial_prev),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let ubuf = wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None };
        let prev_bgl = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("prop-vel-prev-bgl"),
            entries: &[wgpu::BindGroupLayoutEntry { binding: 0, visibility: wgpu::ShaderStages::VERTEX, ty: ubuf, count: None }],
        });
        let prev_bg = d.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("prop-vel-prev-bg"),
            layout: &prev_bgl,
            entries: &[wgpu::BindGroupEntry { binding: 0, resource: prev_buf.as_entire_binding() }],
        });
        let src = prop_velocity_source_with(
            &self.prop_types,
            eo_props::survey_models::leaf_shapes::enabled(),
            eo_props::eztree::tree_crowns_enabled(),
        );
        let module = crate::pipeline_threads::module(d, Some("props_velocity.wgsl"), &src);
        let layout = d.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("prop-vel-layout"),
            bind_group_layouts: &[Some(&self.draw_parts.layout), Some(&self.main_bgl), Some(&self.data_bgl), Some(&prev_bgl)],
            immediate_size: 0,
        });
        let attrs = [
            wgpu::VertexAttribute { format: wgpu::VertexFormat::Float32x3, offset: 0, shader_location: 0 },
            wgpu::VertexAttribute { format: wgpu::VertexFormat::Snorm8x4, offset: 12, shader_location: 1 },
            wgpu::VertexAttribute { format: wgpu::VertexFormat::Unorm16x2, offset: 16, shader_location: 2 },
            wgpu::VertexAttribute { format: wgpu::VertexFormat::Uint32, offset: 24, shader_location: 4 },
            wgpu::VertexAttribute { format: wgpu::VertexFormat::Float32, offset: 28, shader_location: 5 },
        ];
        let stride = std::mem::size_of::<crate::props_lib::PropVertex>() as u64;
        let targets = [Some(wgpu::ColorTargetState {
            format: crate::sky::vel_format(),
            blend: None,
            write_mask: wgpu::ColorWrites::ALL,
        })];
        let depth = Some(wgpu::DepthStencilState {
            format: DEPTH_FORMAT,
            depth_write_enabled: Some(false),
            depth_compare: Some(wgpu::CompareFunction::GreaterEqual),
            stencil: Default::default(),
            bias: wgpu::DepthBiasState { constant: 4, slope_scale: 1.0, clamp: 0.0 },
        });
        let make = |label: &str, fs_entry: &str| {
            d.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(&layout),
                vertex: wgpu::VertexState {
                    module: &module,
                    entry_point: Some("prop_vel_vs"),
                    compilation_options: Default::default(),
                    buffers: &[Some(wgpu::VertexBufferLayout { array_stride: stride, step_mode: wgpu::VertexStepMode::Vertex, attributes: &attrs })],
                },
                primitive: wgpu::PrimitiveState { topology: wgpu::PrimitiveTopology::TriangleList, cull_mode: None, ..Default::default() },
                depth_stencil: depth.clone(),
                multisample: wgpu::MultisampleState::default(),
                fragment: Some(wgpu::FragmentState {
                    module: &module,
                    entry_point: Some(fs_entry),
                    compilation_options: Default::default(),
                    targets: &targets,
                }),
                multiview_mask: None,
                cache: None,
            })
        };
        let opaque = make("prop-vel-opaque", "prop_vel_fs");
        let cutout = make("prop-vel-cutout", "prop_vel_cut_fs");
        let opaque_fade = make("prop-vel-opaque-fade", "prop_vel_fade_fs");
        let cutout_fade = make("prop-vel-cutout-fade", "prop_vel_cut_fade_fs");
        let leaf_pbr = self.leaf_pbr.as_ref().map(|_| {
            (
                make("prop-vel-leaf-pbr", "prop_vel_leaf_pbr_fs"),
                make("prop-vel-leaf-pbr-fade", "prop_vel_leaf_pbr_fade_fs"),
            )
        });
        let leaf_fall = self.leaf_fall.as_ref().map(|lf| {
            let lf_mod = crate::pipeline_threads::module(d, Some("props_leaf_fall_velocity.wgsl"), &leaf_fall_velocity_source());
            let lf_bgl = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("prop-leaf-fall-vel-bgl"),
                entries: &[
                    wgpu::BindGroupLayoutEntry { binding: 0, visibility: wgpu::ShaderStages::VERTEX, ty: ubuf, count: None },
                    wgpu::BindGroupLayoutEntry { binding: 1, visibility: wgpu::ShaderStages::VERTEX, ty: ubuf, count: None },
                ],
            });
            let lf_bg = d.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("prop-leaf-fall-vel-bg"),
                layout: &lf_bgl,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: lf.buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: prev_buf.as_entire_binding() },
                ],
            });
            let lf_layout = d.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("prop-leaf-fall-vel-layout"),
                bind_group_layouts: &[Some(&self.draw_parts.layout), Some(&self.main_bgl), Some(&self.data_bgl), Some(&lf_bgl)],
                immediate_size: 0,
            });
            let lf_pipe = d.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("prop-leaf-fall-vel"),
                layout: Some(&lf_layout),
                vertex: wgpu::VertexState {
                    module: &lf_mod,
                    entry_point: Some("lf_vel_vs"),
                    compilation_options: Default::default(),
                    buffers: &[],
                },
                primitive: wgpu::PrimitiveState { topology: wgpu::PrimitiveTopology::TriangleList, cull_mode: None, ..Default::default() },
                depth_stencil: depth.clone(),
                multisample: wgpu::MultisampleState::default(),
                fragment: Some(wgpu::FragmentState {
                    module: &lf_mod,
                    entry_point: Some("lf_vel_fs"),
                    compilation_options: Default::default(),
                    targets: &targets,
                }),
                multiview_mask: None,
                cache: None,
            });
            (lf_pipe, lf_bg)
        });
        Some(PropVel { prev_buf, prev_bg, opaque, cutout, opaque_fade, cutout_fade, leaf_pbr, leaf_fall })
    }

    /// Inside the `sky-velocity` pass (Rg16Float, read-only city depth): emit screen-space motion
    /// vectors for wind-animated vegetation, foliage cards, birds, and falling leaves.
    pub fn draw_velocity(&self, pass: &mut wgpu::RenderPass<'_>, look: &LookGpu) {
        if !self.active.load(Ordering::Relaxed) || self.sample_count != 1 || self.debug_ids {
            return;
        }
        if !self.vel_state.lock().unwrap().active_motion() {
            return;
        }
        let Some(vel) = self.vel.get_or_init(|| self.init_velocity()).as_ref() else {
            return;
        };
        pass.set_bind_group(0, self.draw_bg_cc0.get().unwrap_or(&self.draw_bg), &[]);
        look.bind_main(pass);
        pass.set_bind_group(2, &self.data_bg, &[]);
        pass.set_bind_group(3, &vel.prev_bg, &[]);
        pass.set_vertex_buffer(0, self.vbuf.slice(..));
        pass.set_index_buffer(self.ibuf.slice(..), wgpu::IndexFormat::Uint32);
        pass.set_pipeline(&vel.opaque);
        if let Some(grove) = &self.grove {
            grove.draw(pass, grove::Consumer::Velocity, &self.data_bg, None);
        }
        self.draw_population(pass, 0);
        pass.set_pipeline(&vel.cutout);
        self.draw_list(pass, 1);
        pass.set_pipeline(&vel.opaque_fade);
        self.draw_list(pass, 8);
        self.draw_list(pass, 10);
        pass.set_pipeline(&vel.cutout_fade);
        self.draw_list(pass, 9);
        self.draw_list(pass, 11);
        if let (Some(lp), Some((lp_cut, lp_fade))) = (&self.leaf_pbr, &vel.leaf_pbr) {
            pass.set_pipeline(lp_cut);
            self.draw_routed(pass, lp, 1);
            pass.set_pipeline(lp_fade);
            self.draw_routed(pass, lp, 9);
            self.draw_routed(pass, lp, 11);
        }
        if let (Some(lf), Some((lf_pipe, lf_bg))) = (&self.leaf_fall, &vel.leaf_fall)
            && lf.trees.load(Ordering::Relaxed) > 0
        {
            pass.set_pipeline(lf_pipe);
            pass.set_bind_group(3, lf_bg, &[]);
            pass.draw(0..6, 0..FALL_SLOTS);
        }
    }

    /// (`--leaf-fall`) The trees the leaves fall from this frame, nearest the camera first (at most
    /// `FALL_TREES` taken); none, nothing is drawn. A no-op without the switch.
    pub fn set_fall_trees(&self, queue: &wgpu::Queue, trees: &[FallTree]) {
        let Some(lf) = &self.leaf_fall else { return };
        let n = trees.len().min(FALL_TREES);
        let mut bytes = Vec::with_capacity(16 + n * 48);
        bytes.extend_from_slice(bytemuck::cast_slice(&[n as u32, FALL_SLOTS, 0, 0]));
        bytes.extend_from_slice(bytemuck::cast_slice(&trees[..n]));
        queue.write_buffer(&lf.buf, 0, &bytes);
        lf.trees.store(n as u32, Ordering::Relaxed);
    }

    /// (`--leaf-fall`) Whether the falling leaves are built (the switch was on when the props were).
    pub fn leaf_fall_on(&self) -> bool {
        self.leaf_fall.is_some()
    }

    /// Transparent cabin panes after the opaque cabin, occupants and water.
    pub fn draw_boat_glass(&self, pass: &mut wgpu::RenderPass<'_>, look: &LookGpu) {
        let Some((pipeline, commands)) = &self.boat_glass else { return };
        if !self.active.load(Ordering::Relaxed) || !self.close_boats_in_range.load(Ordering::Relaxed) {
            return;
        }
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, self.draw_bg_cc0.get().unwrap_or(&self.draw_bg), &[]);
        look.bind_main(pass);
        pass.set_bind_group(2, &self.data_bg, &[]);
        pass.set_vertex_buffer(0, self.vbuf.slice(..));
        pass.set_index_buffer(self.ibuf.slice(..), wgpu::IndexFormat::Uint32);
        pass.multi_draw_indexed_indirect(&self.cmds, u64::from(self.mesh_count) * VIEWS * 2 * DRAW_ARGS_BYTES, *commands);
    }

    /// whether the wire pass will draw this frame (the city pass keeps its depth for it).
    pub fn wires_pending(&self) -> bool {
        self.enabled() && self.wire_high_water() > 0 && self.wires_in_range.load(Ordering::Relaxed)
    }

    /// Draw the wires inside an existing HDR + depth render pass (depth test Greater, no depth
    /// write) to avoid a full-screen TBDR load/store pass on Metal.
    pub fn draw_wires_in_pass(&self, pass: &mut wgpu::RenderPass<'_>, look: &LookGpu) {
        if !self.wires_active.load(Ordering::Relaxed) {
            return;
        }
        pass.set_pipeline(&self.wire_pipe);
        pass.set_bind_group(0, &self.wire_draw_bg, &[]);
        look.bind_main(pass);
        pass.draw_indirect(&self.wire_args, 0);
    }

    /// (`--taa-polish`) Whether the post-resolve analytic tent-CDF street wire overlay pipeline is active.
    pub fn wires_overlay_ready(&self) -> bool {
        self.wire_overlay_pipe.is_some() && self.wires_active.load(Ordering::Relaxed)
    }

    /// (`--taa-polish`) Post-resolve street overhead wire overlay onto the non-history HDR target
    /// before bloom (unjittered `skyu.vp`, analytic 1-px tent-CDF coverage, `ColorWrites::COLOR`).
    pub fn draw_wires_overlay(&self, pass: &mut wgpu::RenderPass<'_>, look: &LookGpu) {
        let Some(p) = &self.wire_overlay_pipe else { return };
        if !self.wires_active.load(Ordering::Relaxed) {
            return;
        }
        pass.set_pipeline(p);
        pass.set_bind_group(0, &self.wire_draw_bg, &[]);
        look.bind_main_resolved(pass);
        pass.draw_indirect(&self.wire_args, 0);
    }

    /// Write an empty timestamp span for the wire slot when wires were folded into another pass.
    pub fn empty_wires_ts(&self, enc: &mut wgpu::CommandEncoder) {
        let ts = self.timing.lock().unwrap().clone();
        Self::empty_ts(enc, &ts, 4);
    }

    /// the wires, a pass of its own after the late city pass (timed).
    /// `color` / `resolve` / `depth` as the city pass had them.
    pub fn draw_wires(&self, enc: &mut wgpu::CommandEncoder, color: &wgpu::TextureView, resolve: Option<&wgpu::TextureView>, depth: &wgpu::TextureView, look: &LookGpu) {
        let ts = self.timing.lock().unwrap().clone();
        if !self.wires_active.load(Ordering::Relaxed) {
            Self::empty_ts(enc, &ts, 4);
            return;
        }
        let tw = ts.as_ref().map(|(q, b)| wgpu::RenderPassTimestampWrites { query_set: q, beginning_of_pass_write_index: Some(*b + 4), end_of_pass_write_index: Some(*b + 5) });
        let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("props-wires"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment { view: color, depth_slice: None, resolve_target: resolve, ops: wgpu::Operations { load: wgpu::LoadOp::Load, store: wgpu::StoreOp::Store } })],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment { view: depth, depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Load, store: wgpu::StoreOp::Store }), stencil_ops: None }),
            timestamp_writes: tw,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        if look.drs_active() {
            let (cw, ch) = (color.texture().width(), color.texture().height());
            let (aw, ah) = look.drs_active_size();
            let aw = aw.clamp(1, cw.max(1));
            let ah = ah.clamp(1, ch.max(1));
            if (aw, ah) != (cw, ch) {
                pass.set_viewport(0.0, 0.0, aw as f32, ah as f32, 0.0, 1.0);
                pass.set_scissor_rect(0, 0, aw, ah);
            }
        }
        pass.set_pipeline(&self.wire_pipe);
        pass.set_bind_group(0, &self.wire_draw_bg, &[]);
        look.bind_main(&mut pass);
        pass.draw_indirect(&self.wire_args, 0);
    }

    /// Blocking fixture receipt. Validate compact output against the exact
    /// page generation, resident owner, material and two posed samples.
    #[doc(hidden)]
    pub fn fig_brick_readback(&self, ctx: &GpuContext) -> Result<serde_json::Value> {
        self.fig_brick_capture(ctx, u32::MAX)?.payload.ok_or_else(|| anyhow!("missing fig payload"))?
    }

    /// Blocking final-frame diagnostic. The cap covers both views together.
    #[doc(hidden)]
    pub fn fig_brick_capture(&self, ctx: &GpuContext, max_points: u32) -> Result<FigBrickCapture> {
        let raster = self.brick_raster.as_ref().ok_or_else(||anyhow!("brick raster inactive"))?;
        let poses = self.fig_poses.as_ref().ok_or_else(||anyhow!("fig not admitted"))?;
        raster.readback(ctx, poses, &self.cmds, &self.stats, max_points)
    }

    /// The stats words of the last frame (tests; blocks): per view instances and triangles.
    pub fn stats_readback(&self, ctx: &GpuContext) -> Result<Vec<u32>> {
        let size = self.stats.size();
        let staging = ctx.device.create_buffer(&wgpu::BufferDescriptor { label: Some("prop-stats-readback"), size, usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
        let mut enc = ctx.device.create_command_encoder(&Default::default());
        enc.copy_buffer_to_buffer(&self.stats, 0, &staging, 0, size);
        ctx.queue.submit([enc.finish()]);
        Ok(bytemuck::pod_collect_to_vec(&crate::read_mapped(ctx, &staging)?))
    }

    /// the wire draw's instance count of the last frame (tests; blocks).
    pub fn wire_drawn_readback(&self, ctx: &GpuContext) -> Result<u32> {
        let staging = ctx.device.create_buffer(&wgpu::BufferDescriptor { label: Some("prop-wire-readback"), size: 32, usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
        let mut enc = ctx.device.create_command_encoder(&Default::default());
        enc.copy_buffer_to_buffer(&self.wire_args, 0, &staging, 0, 32);
        ctx.queue.submit([enc.finish()]);
        let w: Vec<u32> = bytemuck::pod_collect_to_vec(&crate::read_mapped(ctx, &staging)?);
        Ok(w[4])
    }
}

/// Weather-coupled tree wind parameters `(dir_xz, sway_amp_m, speed_norm)` for `--weather-fx`:
/// a gentle bay breeze on clear days, lively gusting sway in rain (`~4.5 m/s`), and strong
/// downwind bend + whip in storms (`~12.2 m/s`).
pub(crate) fn weather_wind_params(wx: &eo_sky::WeatherState) -> ([f32; 2], f32, f32) {
    let wx_speed = wx.wind[0].hypot(wx.wind[1]);
    let (dir, eff_speed) = if wx_speed > 0.25 {
        ([(wx.wind[0] / wx_speed) as f32, (wx.wind[1] / wx_speed) as f32], wx_speed)
    } else {
        ([0.9403761f32, 0.34013605], 1.8)
    };
    let gust = wx.gust.clamp(0.5, 1.6);
    let speed = eff_speed * gust;
    let speed_norm = ((speed - 1.2) / 11.8).clamp(0.0, 1.0) as f32;
    let rain_boost = ((wx.rain_mm_h / 22.0).clamp(0.0, 1.0) as f32) * 0.08;
    let amp = 0.07 + 0.50 * speed_norm.powf(1.15) + rain_boost;
    (dir, amp, speed_norm)
}

#[cfg(test)]
mod survey_offsets {
    use super::*;

    #[test]
    fn stock_and_extended_capacities_fit_the_device() {
        for opt_in in [false, true] {
            for n in [1297, 2048] {
                assert_eq!(offsets_capacity(n, opt_in, 16384), Some(PROP_MESH_MAX));
            }
        }
        assert_eq!(offsets_capacity(2215, false, 32768), None);
        assert_eq!(offsets_capacity(2215, true, 10255), None);
        assert_eq!(offsets_capacity(2215, true, 10256), Some(2304));
        assert_eq!(offsets_capacity(2215 + 306, true, 16384), Some(2560));
        assert_eq!(offsets_capacity(4096, true, 16384), None);
        assert_eq!(offsets_capacity(4096, true, 32768), Some(4096));
        assert_eq!(offsets_capacity(4097, true, 32768), None);
    }

    /// (`--tree-screen-size`) the cull with a street tree's levels by its size on the screen.
    #[test]
    fn the_size_rule_validates_in_the_cull() {
        let body = marker_select(&marker_select(&marker_select(crate::wgsl!("props_cull.wgsl"), "ti", true), "lp", false), "lo", false);
        let body = crate::tree_impostors::by_size_select(&body, true);
        let (projection, _) = crate::wgsl!("cluster_geometry/nanite_pages/lod.wgsl").split_once("fn evaluate_lod(").unwrap();
        let types = pr_types_src_from(PrTypesFacts { loose: false, ..pr_types_facts(None) });
        let src = format!("{types}\n{projection}\n{body}\nfn pr_occluded(mn: vec3<f32>, mx: vec3<f32>) -> bool {{ return false; }}\n");
        assert!(src.contains("m.lod.y = far;"));
        let module = wgpu::naga::front::wgsl::parse_str(&src).unwrap_or_else(|e| panic!("{}", e.emit_to_string(&src)));
        wgpu::naga::valid::Validator::new(wgpu::naga::valid::ValidationFlags::all(), wgpu::naga::valid::Capabilities::all())
            .validate(&module)
            .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&src)));
    }

    fn source(lp: Option<u32>, ti: bool, glass: bool, capacity: Option<u32>) -> String {
        format!("{}\n{}\nfn pr_occluded(mn: vec3<f32>, mx: vec3<f32>) -> bool {{ return false; }}\n", pr_types_src(), offsets_source(lp, ti, glass, capacity))
    }

    #[test]
    fn scan_variants_validate_with_leaf_glass_and_impostor_switches() {
        for cap in [None, Some(2304), Some(2560), Some(4096)] {
            for mask in 0..8 {
                let src = source((mask & 1 != 0).then_some(1999), mask & 2 != 0, mask & 4 != 0, cap);
                let module = wgpu::naga::front::wgsl::parse_str(&src).unwrap_or_else(|e| panic!("{}", e.emit_to_string(&src)));
                wgpu::naga::valid::Validator::new(wgpu::naga::valid::ValidationFlags::all(), wgpu::naga::valid::Capabilities::all())
                    .validate(&module)
                    .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&src)));
                assert_eq!(src.contains("fn offsets_large("), cap.is_none());
            }
        }
    }

    #[test]
    fn gpu_parallel_matches_serial_for_sparse_leaves_empty_fade_and_glass() {
        use crate::props_lib::GpuPropMesh;
        use wgpu::BufferUsages as U;
        let opts = crate::GpuOptions::default();
        let ctx = match GpuContext::new(GpuContext::create_instance(&opts), None, opts) {
            Ok(ctx) => ctx,
            Err(e) if e.to_string().contains("no GPU adapter") => {
                eprintln!("survey offsets GPU test skipped: {e}");
                return;
            }
            Err(e) => panic!("{e:#}"),
        };
        const M: usize = 2304; // exact capacity, with a visible mesh in the last slot
        const FIRST: usize = 1999;
        let mut pr = PrParams::zeroed();
        pr.counts = [0, M as u32, 64, 0];
        pr.mode[1] = 63;
        let mut meshes = vec![GpuPropMesh::default(); M];
        let mut counts = vec![0u32; M * 12];
        for (j, n) in [(2, 1), (7, 2), (FIRST + 7, 3), (M - 1, 4)] {
            meshes[j] = GpuPropMesh { count: 3, cut_count: 6, cut_first: j as u32 * 9, ..Default::default() };
            for view in [0, 1, 2, 3, 5] {
                counts[view * M + j] = n;
            }
        }
        meshes[2].cut_count = 0;
        meshes[2].glass_count = 6;
        meshes[2].glass_slot = 1;
        let d = &ctx.device;
        let run = |opt_in| {
            let cap = offsets_capacity(M as u32, opt_in, d.limits().max_compute_workgroup_storage_size);
            assert_eq!(cap.is_some(), opt_in);
            let src = source(Some(FIRST as u32), true, true, cap);
            let module = crate::pipeline_threads::module(&d, None, &src);
            let pipe = d.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: None, layout: None, module: &module, entry_point: Some(if opt_in { "offsets" } else { "offsets_large" }),
                compilation_options: Default::default(), cache: None,
            });
            let buf = |usage, contents: &[u8]| d.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: None, usage, contents });
            let rw = U::STORAGE | U::COPY_SRC;
            let buffers = [
                (0, buf(U::UNIFORM, bytemuck::bytes_of(&pr))),
                (3, buf(U::STORAGE, bytemuck::cast_slice(&meshes))),
                (10, buf(rw, &[255; 16 * 4])),
                (7, buf(rw, &vec![255; (M * 12 + 2) * 20])),
                (8, buf(rw, &[255; 16 * 4])),
                (6, buf(rw, bytemuck::cast_slice(&counts))),
            ];
            let entries = buffers.each_ref().map(|(binding, b)| wgpu::BindGroupEntry { binding: *binding, resource: b.as_entire_binding() });
            let bg = d.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout: &pipe.get_bind_group_layout(0), entries: &entries });
            let mut enc = d.create_command_encoder(&Default::default());
            {
                let mut pass = enc.begin_compute_pass(&Default::default());
                pass.set_pipeline(&pipe);
                pass.set_bind_group(0, &bg, &[]);
                pass.dispatch_workgroups(if opt_in { PROP_CULL_VIEWS } else { 1 }, 1, 1);
            }
            let size = buffers[2..].iter().map(|(_, b)| b.size()).sum();
            let staging = d.create_buffer(&wgpu::BufferDescriptor { label: None, size, usage: U::MAP_READ | U::COPY_DST, mapped_at_creation: false });
            let mut offset = 0;
            for (_, b) in &buffers[2..] {
                enc.copy_buffer_to_buffer(b, 0, &staging, offset, b.size());
                offset += b.size();
            }
            ctx.queue.submit([enc.finish()]);
            bytemuck::pod_collect_to_vec::<u8, u32>(&crate::read_mapped(&ctx, &staging).unwrap())
        };
        let serial = run(false);
        let parallel = run(true);
        assert_eq!(&parallel[..15], &[4, 1, 4, 3, 4, 3, 4, 3, 0, 0, 4, 1, 2, 0, 2]);
        let start = 16 + (M + FIRST) * 5;
        assert_eq!(&parallel[start..start + 5], &[6, 3, (FIRST as u32 + 7) * 9, 0, 3]);
        assert_eq!(&parallel[start + 5..start + 10], &[6, 4, (M as u32 - 1) * 9, 0, 6]);
        assert_eq!(&parallel[start + 10..start + 15], &[0; 5]);
        assert_eq!(parallel.iter().zip(serial).position(|(a, b)| *a != b), None, "first differing output word");
    }
}

#[cfg(test)]
mod wind_tests {
    use super::*;

    #[test]
    fn the_cull_shader_holds_max_meshes() {
        // props_cull.wgsl's workgroup array holds one view's PROP_MESH_MAX meshes (a workgroup a view)
        let cull = crate::wgsl!("props_cull.wgsl");
        assert!(cull.contains(&format!("const PR_MESH_MAX: u32 = {PROP_MESH_MAX}u;")));
        assert!(crate::wgsl!("props_types.wgsl").contains(&format!("const PR_VIEWS: u32 = {PROP_CULL_VIEWS}u;")));
        assert!(cull.contains(&format!("var<workgroup> pr_wg: array<u32, {PROP_MESH_MAX}>;")));
        // each of the 256 threads takes PR_CHUNK meshes, kept as bits of one u32 mask
        let chunk = PROP_MESH_MAX / 256;
        assert!(PROP_MESH_MAX % 256 == 0 && chunk <= 32, "PROP_MESH_MAX {PROP_MESH_MAX}: 256 threads of at most 32 meshes");
        assert!(cull.contains(&format!("const PR_CHUNK: u32 = {chunk}u;")));
    }

    #[test]
    fn the_cull_workgroup_memory_stays_under_32_kb() {
        // every workgroup array of props_cull.wgsl (u32 elements), as the shader declares them
        let cull = crate::wgsl!("props_cull.wgsl");
        let words: u32 = cull
            .lines()
            .filter_map(|l| l.trim().strip_prefix("var<workgroup> "))
            .map(|l| {
                let n = l.split("array<u32, ").nth(1).and_then(|r| r.split('>').next()).unwrap_or_else(|| panic!("props_cull.wgsl: a workgroup variable that is not a u32 array: {l}"));
                n.trim().parse::<u32>().unwrap_or_else(|e| panic!("props_cull.wgsl: {l}: {e}"))
            })
            .sum();
        assert_eq!(words * 4, PROP_CULL_WG_BYTES, "PROP_CULL_WG_BYTES is the shader's workgroup memory");
        assert!(PROP_CULL_WG_BYTES <= PROP_CULL_WG_CEILING, "the offsets pass needs {PROP_CULL_WG_BYTES} bytes of workgroup memory, over {PROP_CULL_WG_CEILING}: split it per view");
    }

    #[test]
    fn weather_wind_scales_monotonically_from_clear_through_rain_to_storm() {
        let clear = weather_wind_params(&eo_sky::weather::preset(eo_sky::Kind::Clear));
        let drizzle = weather_wind_params(&eo_sky::weather::preset(eo_sky::Kind::Drizzle));
        let light = weather_wind_params(&eo_sky::weather::preset(eo_sky::Kind::LightRain));
        let sun = weather_wind_params(&eo_sky::weather::preset(eo_sky::Kind::SunRain));
        let rain = weather_wind_params(&eo_sky::weather::preset(eo_sky::Kind::Rain));
        let heavy = weather_wind_params(&eo_sky::weather::preset(eo_sky::Kind::HeavyRain));
        let storm = weather_wind_params(&eo_sky::weather::preset(eo_sky::Kind::Storm));
        for (dir, amp, norm) in [clear, drizzle, light, sun, rain, heavy, storm] {
            let len = (dir[0] * dir[0] + dir[1] * dir[1]).sqrt();
            assert!((len - 1.0).abs() < 1e-4, "unit wind dir: {dir:?}");
            assert!(amp.is_finite() && amp > 0.0);
            assert!((0.0..=1.0).contains(&norm));
        }
        assert!(clear.1 < drizzle.1 && drizzle.1 < light.1 && light.1 < sun.1 && sun.1 < rain.1 && rain.1 < heavy.1 && heavy.1 < storm.1);
        assert!(rain.1 >= 0.18 && heavy.1 >= 0.35 && storm.1 >= 0.50, "rain={} heavy={} storm={}", rain.1, heavy.1, storm.1);
    }
}

#[cfg(test)]
mod signal_light_tests {
    use super::*;
    /// The tests that flip the props shader's switches (process-wide atomics) run one at a time.
    fn switch_lock() -> std::sync::MutexGuard<'static, ()> {
        static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
        LOCK.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// (`--signal-light`) the props shader's constants: the switch's state, the pedestrian
    /// symbols' luminance and colours from eo-sky, the visor measured from the modelled head
    /// (signalHead-v1 provenance: lens radius 0.1455 m), the switch restoring the shader as before.
    #[test]
    fn signal_light_constants_follow_the_sources_and_the_switch() {
        let _switches = switch_lock();
        let on = signal_light_wgsl();
        assert!(on.contains("const PR_SIGNAL_LIGHT: bool = true;"), "on by default");
        assert!(on.contains(&format!("vec2<f32>({:.1}, {:.1})", eo_sky::lights::PED_SIGNAL_NIT[0], eo_sky::lights::PED_SIGNAL_NIT[1])));
        assert!(SL_VISOR_RADIUS_M > SL_LENS_RADIUS_M && SL_VISOR_MOUTH_Z_M > SL_LENS_APEX_Z_M && SL_VISOR_DOOR_Z_M < SL_LENS_PLANE_Z_M);
        assert!(signal_light_ao_wgsl().contains("const SL_AO_BOUND: bool = true;"));
        assert!(SL_HOT[0] > 0.0 && SL_HOT[0] < eo_look::tone::SENSOR_CROSSTALK as f32 && SL_HOT[2] > 0.0);
        set_signal_light(false);
        let off = signal_light_wgsl();
        set_signal_light(true);
        assert!(off.contains("const PR_SIGNAL_LIGHT: bool = false;"));
        // the draw shader holds the lenses' new code with the switch on, the old without
        let draw = crate::look::sf_select(crate::wgsl!("props_draw.wgsl"));
        let with = signal_light_select(&draw);
        set_signal_light(false);
        let without = signal_light_select(&draw);
        set_signal_light(true);
        assert!(with.contains("fn pr_sl_vertex(") && with.contains("pr_sl_glass(") && !with.contains("SIGNAL_LENS_TONE_INPUT"));
        assert!(!without.contains("pr_sl_") && without.contains("SIGNAL_LENS_TONE_INPUT") && without.contains("pr_signal_lens(materials[material].flags"));
        assert!(!with.contains("// sl:") && !without.contains("// sl:"), "no marker is left");
    }

    /// (`--signal-chroma`) eo-sky's lens chromaticities inside their boxes in the California street standards table
    /// (`signal-lens-chromaticity`: half-planes a x + b y <= c).
    #[test]
    fn signal_chromaticities_lie_in_their_ite_boxes() {
        let _switches = switch_lock();
        let table = eo_data::standards::CaStandards::bundled().expect("the standards table");
        for (k, key) in ["red", "yellow", "green"].into_iter().enumerate() {
            let planes = table.metric_list(eo_sky::lights::SIGNAL_CHROMATICITY_ID, key).expect("the box");
            assert!(!planes.is_empty() && planes.len() % 3 == 0, "{key}: {planes:?}");
            let [x, y] = eo_sky::lights::SIGNAL_XY[k];
            for p in planes.chunks(3) {
                assert!(p[0] * x + p[1] * y <= p[2] + 1e-9, "{key} ({x}, {y}) outside {p:?}");
            }
        }
        // the green before was outside its box (a yellow-green)
        let g = table.metric_list(eo_sky::lights::SIGNAL_CHROMATICITY_ID, "green").unwrap();
        let [x, y] = eo_sky::lights::SIGNAL_XY_BEFORE[2];
        assert!(g.chunks(3).any(|p| p[0] * x + p[1] * y > p[2]));
    }

    /// (`--signal-chroma`) the visor's hold: on by default, its switch in the props shader's
    /// constants, the props shader parsing either way, and the narrow-band share between the
    /// signal red's second channel and the amber's and the green's (eo-sky's lens colours).
    #[test]
    fn signal_chroma_holds_the_red_only_and_switches() {
        let _switches = switch_lock();
        assert!(signal_light_wgsl().contains("const PR_SL_CHROMA: bool = true;"), "on by default");
        let second = |c: [f64; 3]| {
            let mut v = c;
            v.sort_by(|a, b| b.total_cmp(a));
            (v[1] / v[0]) as f32
        };
        let [red, amber, green] = [0, 1, 2].map(|k| second(eo_sky::lights::signal_color(k)));
        assert!(red < SL_VISOR_HOLD[2], "the red is held: {red}");
        assert!(amber >= 2.0 * SL_VISOR_HOLD[2] && green >= 2.0 * SL_VISOR_HOLD[2], "the amber and green are not: {amber} {green}");
        for on in [true, false] {
            set_signal_chroma(on);
            let src = prop_draw_source();
            set_signal_chroma(true);
            assert!(src.contains(&format!("const PR_SL_CHROMA: bool = {on};")));
            wgpu::naga::front::wgsl::parse_str(&src).unwrap_or_else(|e| panic!("signal chroma {on}: {}", e.emit_to_string(&src)));
        }
    }

    /// (`--signal-unlit`) the unlit module's albedo: refitted by default, the switch restoring it whole.
    #[test]
    fn signal_unlit_scales_the_unlit_module_and_switches() {
        let _switches = switch_lock();
        let amber = |w: &str| w.split("const PR_SL_UNLIT = array<vec3<f32>, 3>(").nth(1).and_then(|r| r.split("), vec3").nth(1)).map(str::to_owned).unwrap();
        let on = signal_light_wgsl();
        set_signal_unlit(false);
        let off = signal_light_wgsl();
        set_signal_unlit(true);
        let a = SL_UNLIT_ALBEDO[1];
        let k = SL_UNLIT_SHARE_LOOK[1];
        assert!(amber(&on).starts_with(&format!("<f32>({:.5}, {:.5}, {:.5}", a[0] * k, a[1] * k, a[2] * k)), "{}", amber(&on));
        assert!(amber(&off).starts_with(&format!("<f32>({:.5}, {:.5}, {:.5}", a[0], a[1], a[2])), "{}", amber(&off));
        assert!(SL_UNLIT_SHARE > 0.0 && SL_UNLIT_SHARE < 1.0);
    }

    /// (`--signal-unlit-look`, `--signal-hold-all`, `--signal-bounce`) round 5's fits: each on by
    /// default, each switch restoring round 4's constants, the props shader parsing either way.
    #[test]
    fn round_five_fits_follow_their_switches() {
        let _switches = switch_lock();
        let w = signal_light_wgsl();
        assert!(w.contains(&format!("const PR_SL_UNLIT_LOOK: f32 = {:.4};", SL_UNLIT_SHARE_LOOK[0] / SL_UNLIT_SHARE_LOOK[1])));
        assert!(w.contains("const PR_SL_HOLD_ALL: bool = true;"));
        assert!(w.contains(&format!("const PR_SL_VISOR_TOP: vec3<f32> = vec3<f32>({:.2}, {:.2}, {:.2});", SL_VISOR_HOLD_TOP[0], SL_VISOR_HOLD_TOP[1], SL_VISOR_HOLD_TOP[2])));
        assert!(signal_light_ao_wgsl().contains(&format!("const SL_AO_CAP: f32 = {:.3};", SL_AO_CAP_HELD)));
        assert!(SL_VISOR_HOLD_TOP[0] == SL_VISOR_HOLD[0] && SL_AO_CAP_HELD < SL_AO_CAP);
        set_signal_unlit_look(false);
        set_signal_hold_all(false);
        set_signal_bounce(false);
        let (w4, ao4, src4) = (signal_light_wgsl(), signal_light_ao_wgsl(), prop_draw_source());
        set_signal_unlit_look(true);
        set_signal_hold_all(true);
        set_signal_bounce(true);
        assert!(w4.contains("const PR_SL_UNLIT_LOOK: f32 = 1.0000;") && w4.contains("const PR_SL_HOLD_ALL: bool = false;"));
        let a = SL_UNLIT_ALBEDO[1];
        let amber = w4.split("const PR_SL_UNLIT = array<vec3<f32>, 3>(").nth(1).and_then(|r| r.split("), vec3").nth(1)).unwrap().to_owned();
        assert!(amber.starts_with(&format!("<f32>({:.5}, {:.5}, {:.5}", a[0] * SL_UNLIT_SHARE, a[1] * SL_UNLIT_SHARE, a[2] * SL_UNLIT_SHARE)), "round 4's share: {amber}");
        assert!(ao4.contains(&format!("const SL_AO_CAP: f32 = {:.3};", SL_AO_CAP)));
        wgpu::naga::front::wgsl::parse_str(&src4).unwrap_or_else(|e| panic!("round 4's switches: {}", e.emit_to_string(&src4)));
    }

    #[test]
    fn resident_prop_region_bounds_and_aabb_cull() {
        assert!(PropRegion::from_instances(&[]).is_none());
        assert!(PropRegion::from_wires(&[]).is_none());
        let insts = [
            GpuPropInstance { pos: [-10.0, 2.0, 5.0], yaw: 0.0, scale: [1.0, 2.5, 1.0], model: 0, variant: 0, lamp: 0, slope: 0.0, pad: 0 },
            GpuPropInstance { pos: [30.0, 12.0, -20.0], yaw: 0.0, scale: [3.0, 1.0, 1.0], model: 0, variant: 0, lamp: 0, slope: 0.0, pad: 0 },
        ];
        let r = PropRegion::from_instances(&insts).unwrap();
        assert_eq!(r.min, [-10.0, 2.0, -20.0]);
        assert_eq!(r.max, [30.0, 12.0, 5.0]);
        assert_eq!(r.max_scale, 3.0);
        // Overview eye 1200 m above ground is > 1100 m away from ground props.
        let d_high = prop_aabb_dist(glam::Vec3::new(0.0, 1200.0, 0.0), r.min, r.max);
        assert!((d_high - 1188.0).abs() < 1e-3, "got {d_high}");
        // Eye inside AABB has 0 distance.
        assert_eq!(prop_aabb_dist(glam::Vec3::new(0.0, 5.0, 0.0), r.min, r.max), 0.0);
        // Frustum looking straight down from (0, 1200, 0) sees downtown ground, not a marina 4 km east.
        let cam = Camera::new(glam::Vec3::new(0.0, 1200.0, 0.0), 0.0, -1.45, 16.0 / 9.0);
        let planes = frustum_planes(cam.view_proj()).map(|p| p.to_array());
        assert!(prop_aabb_in_planes(r.min, r.max, &planes));
        assert!(!prop_aabb_in_planes([3900.0, 0.0, -50.0], [4100.0, 20.0, 50.0], &planes));
    }

    #[test]
    fn wire_overlay_validates_with_and_without_taa_polish() {
        use wgpu::naga;
        for (label, f, expect_overlay) in [
            ("medium/none", crate::look::ShaderFeatures::NONE, false),
            ("medium/all", crate::look::ShaderFeatures::ALL, false),
            ("taa_polish", crate::look::ShaderFeatures { taa_polish: true, ..crate::look::ShaderFeatures::ALL }, true),
            ("taa_polish+wire_light", crate::look::ShaderFeatures { taa_polish: true, wire_light: true, ..crate::look::ShaderFeatures::ALL }, true),
        ] {
            crate::look::with_shader_features(f, || {
                let wsrc = crate::look::sf_select(crate::wgsl!("props_wires.wgsl"));
                let head = wsrc.split("#ifdef_cull").next().unwrap_or("");
                let a = wsrc.find("#ifdef_draw").map(|i| i + "#ifdef_draw".len()).unwrap_or(0);
                let b = wsrc.find("#endif_draw").unwrap_or(wsrc.len());
                let draw = &wsrc[a..b];
                assert_eq!(draw.contains("fn wire_overlay_vs"), expect_overlay, "{label}");
                assert_eq!(draw.contains("fn wire_overlay_fs"), expect_overlay, "{label}");
                let src = format!("{}\n{}\n{head}\n{draw}\n{}", crate::look::look_common_source(), super::pr_types_src(), crate::look::LOOK_EXT_WGSL);
                let m = naga::front::wgsl::parse_str(&src).unwrap_or_else(|e| panic!("{label}: {}", e.emit_to_string(&src)));
                naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
                    .validate(&m)
                    .unwrap_or_else(|e| panic!("{label}: {e:?}"));
            });
        }
    }
}

#[cfg(test)]
mod velocity_tests {
    use super::*;

    fn validate_wgsl_and_msl(label: &str, src: &str) {
        let module = wgpu::naga::front::wgsl::parse_str(src)
            .unwrap_or_else(|e| panic!("{label}: {}", e.emit_to_string(src)));
        let info = wgpu::naga::valid::Validator::new(
            wgpu::naga::valid::ValidationFlags::all(),
            wgpu::naga::valid::Capabilities::all(),
        )
        .validate(&module)
        .unwrap_or_else(|e| panic!("{label}: {e:?}"));
        #[cfg(target_os = "macos")]
        {
            let opts = wgpu::naga::back::msl::Options { lang_version: (2, 4), ..Default::default() };
            wgpu::naga::back::msl::write_string(
                &module,
                &info,
                &opts,
                &wgpu::naga::back::msl::PipelineOptions::default(),
            )
            .unwrap_or_else(|e| panic!("{label} (msl): {e:?}"));
        }
        #[cfg(not(target_os = "macos"))]
        let _ = info;
    }

    #[test]
    fn grove_voxels_validate_camera_velocity_sun_with_and_without_fig() {
        use crate::look::{NATURE_ALL, ShaderFeatures, with_shader_features};
        let features = ShaderFeatures { foliage_velocity: true, nature: NATURE_ALL, ..ShaderFeatures::ALL };
        with_shader_features(features, || {
            for fig in [false, true] {
                let types = pr_types_src_from(PrTypesFacts {
                    population: true, fig, grove_voxels: true, grove_rows: [1, 3], ..pr_types_facts(None)
                });
                validate_wgsl_and_msl("grove camera", &prop_opaque_source_with(&types));
                validate_wgsl_and_msl("grove motion", &prop_velocity_source_with(&types, true, true));
                validate_wgsl_and_msl("grove sun", &format!("{types}\n{}", crate::wgsl!("props_shadow.wgsl")));
            }
        });
    }

    #[test]
    fn admitted_fig_shaders_validate_on_both_profiles() {
        use crate::look::{NATURE_ALL, ShaderFeatures, with_shader_features};
        for sf in [ShaderFeatures::NONE, ShaderFeatures { foliage_velocity: true, nature: NATURE_ALL, ..ShaderFeatures::ALL }] {
            with_shader_features(sf, || {
                let mut facts = pr_types_facts(None);
                facts.fig = true;
                for population in [false, true] {
                    let types = pr_types_src_from(PrTypesFacts { population, ..facts });
                    let cut = prop_cutout_source_with(&types);
                    validate_wgsl_and_msl("fig wood", &prop_opaque_source_with(&types));
                    validate_wgsl_and_msl("fig blade", &cut);
                    validate_wgsl_and_msl("fig depth", &cut_prepass_source(&cut));
                    validate_wgsl_and_msl("fig motion", &prop_velocity_source_with(&types, true, true));
                    validate_wgsl_and_msl("fig sun", &format!("{types}\n{}", crate::wgsl!("props_shadow.wgsl")));
                    for extra in [cull_source(Some(1999), true), offsets_source(Some(1999), true, true, None), offsets_source(None, false, false, Some(2304))] {
                        let source = format!("{types}\n{extra}\nfn pr_occluded(mn: vec3<f32>, mx: vec3<f32>) -> bool {{ return false; }}\n");
                        validate_wgsl_and_msl("fig visibility", &source);
                    }
                }
            });
        }
    }

    #[test]
    fn prop_and_leaf_fall_velocity_shaders_validate_across_variants() {
        use crate::look::{NATURE_ALL, ShaderFeatures, with_shader_features};
        let types = pr_types_src();
        let sets = [
            ("none", ShaderFeatures::NONE),
            ("all", ShaderFeatures::ALL),
            ("nature_all", ShaderFeatures { nature: NATURE_ALL, ..ShaderFeatures::ALL }),
            ("wind", ShaderFeatures { foliage_velocity: true, nature: NATURE_ALL, ..ShaderFeatures::ALL }),
        ];
        for (sf_name, sf) in sets {
            with_shader_features(sf, || {
                for lsh in [false, true] {
                    for cr in [false, true] {
                        let src = prop_velocity_source_with(&types, lsh, cr);
                        assert!(!src.contains("// lsh:") && !src.contains("// cr:") && !src.contains("// sf:"), "{sf_name} lsh={lsh} cr={cr}: stray marker");
                        assert!(!src.contains("fn look_light(") && !src.contains("fn pr_shade("), "velocity shader must stay lightweight");
                        for ep in [
                            "prop_vel_vs",
                            "prop_vel_fs",
                            "prop_vel_fade_fs",
                            "prop_vel_cut_fs",
                            "prop_vel_cut_fade_fs",
                            "prop_vel_leaf_pbr_fs",
                            "prop_vel_leaf_pbr_fade_fs",
                        ] {
                            assert!(src.contains(&format!("fn {ep}(")), "missing entry {ep}");
                        }
                        validate_wgsl_and_msl(&format!("props_velocity {sf_name} lsh={lsh} cr={cr}"), &src);
                    }
                }
                let lf_src = leaf_fall_velocity_source();
                assert!(!lf_src.contains("fn look_light("), "leaf-fall velocity shader must stay lightweight");
                assert!(lf_src.contains("fn lf_vel_vs(") && lf_src.contains("fn lf_vel_fs("));
                validate_wgsl_and_msl(&format!("leaf_fall_velocity {sf_name}"), &lf_src);
            });
        }
        let default_src = prop_velocity_source();
        validate_wgsl_and_msl("props_velocity default", &default_src);
    }

    #[test]
    fn prop_vel_state_tracks_history_resets_and_suppress() {
        let mut st = PrVelState::default();
        let eye0 = glam::Vec3::new(10.0, 2.0, 20.0);
        let snap = |t: f32, amp: f32| PrVelSnapshot {
            t,
            wind_dir: [0.94, 0.34],
            wind_amp: amp,
            wind_speed_norm: 0.25,
            rain_milli: 0.0,
            weather_wind_bits: F_WEATHER_WIND as f32,
            wind_enabled: true,
        };

        // Frame 0: no history -> valid = 0, no active motion.
        let p0 = st.step(eye0, snap(10.0, 0.12));
        assert_eq!(p0.clock[3], 0.0);
        assert!(!st.active_motion());

        // Frame 1: normal 60 Hz step -> valid = 1, previous clock/wind carried, active motion.
        let eye1 = eye0 + glam::Vec3::new(0.2, 0.0, 0.0);
        let p1 = st.step(eye1, snap(10.0 + 1.0 / 60.0, 0.12));
        assert_eq!(p1.clock[3], 1.0);
        assert!((p1.clock[0] - 10.0).abs() < 1e-6);
        assert!((p1.clock[1] - 0.12).abs() < 1e-6);
        assert!((p1.clock[2] - 0.25).abs() < 1e-6);
        assert!(st.active_motion());

        // Frame 2: frozen clock & unchanged wind -> valid = 1 but active_motion = false.
        let p2 = st.step(eye1, snap(10.0 + 1.0 / 60.0, 0.12));
        assert_eq!(p2.clock[3], 1.0);
        assert!(!st.active_motion());

        // Frame 3: same clock but changed wind amplitude -> active_motion = true.
        let p3 = st.step(eye1, snap(10.0 + 1.0 / 60.0, 0.18));
        assert_eq!(p3.clock[3], 1.0);
        assert!((p3.clock[1] - 0.12).abs() < 1e-6);
        assert!(st.active_motion());

        // Camera teleport > 25 m -> invalidates history.
        let p4 = st.step(eye1 + glam::Vec3::new(30.0, 0.0, 0.0), snap(10.05, 0.18));
        assert_eq!(p4.clock[3], 0.0);
        assert!(!st.active_motion());

        // Re-establish valid history, then test large dt > 0.5 s reset.
        let eye2 = eye1 + glam::Vec3::new(30.0, 0.0, 0.0);
        let _ = st.step(eye2, snap(10.07, 0.18));
        assert!(st.active_motion());
        let p5 = st.step(eye2, snap(10.70, 0.18));
        assert_eq!(p5.clock[3], 0.0);
        assert!(!st.active_motion());

        // Clock wrap (3599.98 -> 0.01, t < prev_t) -> invalidates history.
        let _ = st.step(eye2, snap(3599.98, 0.18));
        let p6 = st.step(eye2, snap(0.01, 0.18));
        assert_eq!(p6.clock[3], 0.0);
        assert!(!st.active_motion());

        // Wind feature toggle -> invalidates history.
        let _ = st.step(eye2, snap(0.03, 0.18));
        assert!(st.active_motion());
        let mut no_wind = snap(0.05, 0.18);
        no_wind.wind_enabled = false;
        let p7 = st.step(eye2, no_wind);
        assert_eq!(p7.clock[3], 0.0);
        assert!(!st.active_motion());

        // Suppress invalidation clears history so next un-suppressed frame resets cleanly.
        let _ = st.step(eye2, snap(1.0, 0.18));
        let _ = st.step(eye2, snap(1.02, 0.18));
        assert!(st.active_motion());
        st.invalidate();
        assert_eq!(st.uploaded.clock[3], 0.0);
        assert!(!st.active_motion());
        let p8 = st.step(eye2, snap(1.04, 0.18));
        assert_eq!(p8.clock[3], 0.0);
    }

    fn ndc(m: glam::Mat4, p: glam::Vec3) -> glam::Vec2 {
        let c = m * p.extend(1.0);
        glam::Vec2::new(c.x / c.w, c.y / c.w)
    }

    /// The velocity's screen motion (uv a frame): sky_velocity.wgsl's convention.
    fn uv_motion(cur: glam::Vec2, prev: glam::Vec2) -> glam::Vec2 {
        (cur - prev) * glam::Vec2::new(0.5, -0.5)
    }

    /// On a moving camera the wind-marked velocity must include the leaf's own
    /// projected displacement. A rigid point or a paused clock has only camera motion.
    #[test]
    fn foliage_velocity_swaying_vertex_moves_by_its_projected_displacement() {
        use crate::{GpuContext, GpuOptions};
        use glam::{Vec3, Vec4};
        let opts = GpuOptions::default();
        let Ok(ctx) = GpuContext::new(GpuContext::create_instance(&opts), None, opts) else {
            eprintln!("SKIP: no GPU adapter");
            return;
        };
        let d = &ctx.device;
        let features = crate::look::ShaderFeatures { foliage_velocity: true, ..crate::look::ShaderFeatures::NONE };
        let src = crate::look::with_shader_features(features, prop_velocity_source)
            .replace("@group(2) @binding(0) var<uniform> pr: PrParams;", "var<private> pr: PrParams;");
        let src = src + r#"
struct TvIn {
    now: PrParams,
    last: PrParams,
    vp: mat4x4<f32>,
    prev_vp: mat4x4<f32>,
    inst: PrInstance,
    pos: vec4<f32>,
    uv: vec2<f32>,
    blade_flags: u32,
    wood_flags: u32,
};
@group(0) @binding(16) var<storage, read> tv: TvIn;
@group(0) @binding(17) var<storage, read_write> tv_out: array<vec4<f32>, 12>;
fn tv_position(u: PrParams, weight: f32) -> vec3<f32> {
    return tv.pos.xyz + pr_leaf_disp_at(tv.inst, tv.pos.xyz, tv.uv.xy, weight, weight > 0.0,
        u.lens.z, u.wind.xy, u.wind.z, u.wire.w, 0.0, true);
}
fn tv_velocity(a: vec3<f32>, b: vec3<f32>, mark: f32) -> vec4<f32> {
    var input: PrVelOut;
    input.cur = tv.vp * vec4<f32>(a, 1.0);
    input.prev = tv.prev_vp * vec4<f32>(b, 1.0);
    input.wind = mark;
    return pr_vel_encode(input);
}
@compute @workgroup_size(1)
fn tv_main() {
    pr = tv.now;
    let a = tv_position(tv.now, tv.pos.w);
    let b = tv_position(tv.last, tv.pos.w);
    let c = tv_position(tv.now, 0.0);
    let d = tv_position(tv.last, 0.0);
    let paused = tv_position(tv.now, tv.pos.w);
    tv_out[0] = vec4<f32>(a, 1.0);
    tv_out[1] = vec4<f32>(b, 1.0);
    tv_out[2] = tv_velocity(a, b, 1.0);
    tv_out[3] = vec4<f32>(c, 1.0);
    tv_out[4] = vec4<f32>(d, 1.0);
    tv_out[5] = tv_velocity(c, d, 0.0);
    tv_out[6] = tv_velocity(a, paused, 1.0);
    tv_out[7] = vec4<f32>(a - paused, 0.0);

    // A grove blade root and its woody support share position and weight
    // but have different UVs. Compare the actual color/sun transform with
    // the previous pose reconstructed by the velocity pass.
    let blade = (tv.blade_flags & PR_LEAF) != 0u;
    let wood = (tv.wood_flags & PR_LEAF) != 0u;
    let root = pr_world_leaf(tv.inst, tv.pos.xyz, tv.uv, tv.pos.w, blade);
    let support = pr_world_leaf(tv.inst, tv.pos.xyz, vec2f(0.9), tv.pos.w, wood);
    let cur = pr_leaf_disp_at(tv.inst, tv.pos.xyz, tv.uv, tv.pos.w, blade,
        pr.lens.z, pr.wind.xy, pr.wind.z, pr.wire.w, 0., true);
    pr = tv.last;
    let prev = pr_leaf_disp_at(tv.inst, tv.pos.xyz, tv.uv, tv.pos.w, blade,
        pr.lens.z, pr.wind.xy, pr.wind.z, pr.wire.w, 0., true);
    let old = pr_world_leaf(tv.inst, tv.pos.xyz, tv.uv, tv.pos.w, blade);
    tv_out[8] = vec4f(root, select(0., 1., pr_vel_grove(tv.inst.model, tv.blade_flags)));
    tv_out[9] = vec4f(support, select(0., 1., pr_vel_grove(tv.inst.model, tv.wood_flags)));
    tv_out[10] = vec4f(root + (prev - cur), select(0., 1., pr_vel_grove(tv.inst.model, 0u)));
    tv_out[11] = vec4f(old, select(0., 1., pr_vel_grove(PR_PALM, tv.blade_flags)));
}
"#;
        // the weather wind of a storm (`weather_wind_params`: amplitude, direction, speed 0..1)
        let mut now = PrParams::zeroed();
        now.mode[2] = F_WIND | F_WEATHER_WIND;
        now.lens = [1.0, 0.5, 100.0 + 1.0 / 60.0, 0.0];
        now.wind = [0.94, 0.34, 0.40, 0.0];
        now.wire[3] = 0.8;
        now.cam = [0.0, 3.0, 15.0, 0.0];
        let last = PrParams { lens: [1.0, 0.5, 100.0, 0.0], ..now };
        // the game's camera (reverse-Z), looking north and up at the crown, then a frame before
        // a little east and south of it (a walk past the tree)
        let vp = Camera::new(Vec3::new(0.0, 3.0, 15.0), 0.0, 0.15, 16.0 / 9.0).view_proj();
        let prev_vp = Camera::new(Vec3::new(0.25, 3.0, 15.1), 0.01, 0.15, 16.0 / 9.0).view_proj();
        let inst = GpuPropInstance { pos: [0.0; 3], yaw: 0.0, scale: [1.0; 3], model: eo_props::Model::Tree as u32, variant: 3, lamp: 0, slope: 0.0, pad: 0 };
        let vpos = Vec4::new(1.5, 6.0, 0.3, 0.8); // model metres, wind weight
        let mut bytes = Vec::new();
        bytes.extend_from_slice(bytemuck::bytes_of(&now));
        bytes.extend_from_slice(bytemuck::bytes_of(&last));
        bytes.extend_from_slice(bytemuck::cast_slice(&vp.to_cols_array()));
        bytes.extend_from_slice(bytemuck::cast_slice(&prev_vp.to_cols_array()));
        bytes.extend_from_slice(bytemuck::bytes_of(&inst));
        bytes.extend_from_slice(bytemuck::cast_slice(&vpos.to_array()));
        bytes.extend_from_slice(bytemuck::cast_slice(&[0.3f32, 0.2]));
        let mut grove = Vec::new();
        crate::rigid_vegetation::grove::Materials::register(&mut grove, true);
        // Atlas blade and generic wood exercise both material families.
        bytes.extend_from_slice(bytemuck::cast_slice(&[grove[3].flags, grove[0].flags]));
        let input = d.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: None, contents: &bytes, usage: wgpu::BufferUsages::STORAGE });
        let out = d.create_buffer(&wgpu::BufferDescriptor { label: None, size: 192, usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC, mapped_at_creation: false });
        let read = d.create_buffer(&wgpu::BufferDescriptor { label: None, size: 192, usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
        let module = crate::pipeline_threads::module(&d, None, &src);
        let pipe = d.create_compute_pipeline(&wgpu::ComputePipelineDescriptor { label: None, layout: None, module: &module, entry_point: Some("tv_main"), compilation_options: Default::default(), cache: None });
        let bg = d.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &pipe.get_bind_group_layout(0),
            entries: &[wgpu::BindGroupEntry { binding: 16, resource: input.as_entire_binding() }, wgpu::BindGroupEntry { binding: 17, resource: out.as_entire_binding() }],
        });
        let mut enc = d.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(&pipe);
            pass.set_bind_group(0, &bg, &[]);
            pass.dispatch_workgroups(1, 1, 1);
        }
        enc.copy_buffer_to_buffer(&out, 0, &read, 0, 192);
        ctx.queue.submit([enc.finish()]);
        let raw = crate::read_mapped(&ctx, &read).unwrap();
        let o: &[[f32; 4]] = bytemuck::cast_slice(&raw);
        let v3 = |k: usize| Vec3::new(o[k][0], o[k][1], o[k][2]);
        let (sway_now, sway_last, sway_vel) = (v3(0), v3(1), o[2]);
        let (still_now, still_last, still_vel) = (v3(3), v3(4), o[5]);
        let px = glam::Vec2::new(1920.0, 1080.0);
        // the swaying leaf moved between the frames (a storm's sway, centimetres a frame)
        let disp = (sway_now - sway_last).length();
        assert!(disp > 1e-3 && disp < 0.5, "sway displacement {disp} m a frame");
        // its velocity is its projected displacement: now by this frame's matrix, then by last frame's
        let want = uv_motion(ndc(vp, sway_now), ndc(prev_vp, sway_last));
        let got = glam::Vec2::new(sway_vel[0], sway_vel[1]);
        assert!((got - want).abs().max_element() < 1e-5, "sway velocity {got} != projected displacement {want}");
        assert_eq!(still_vel[2], 0.0);
        assert_eq!(sway_vel[2], 1.0, "the sway's mark");
        let camera_only = uv_motion(ndc(vp, sway_now), ndc(prev_vp, sway_now));
        let object = ((got - camera_only) * px).length();
        println!("foliage velocity: sway {:.2} cm a frame; velocity {:.3} px (camera alone {:.3} px, the sway's own {object:.3} px) at 1920 x 1080", disp * 100.0, (got * px).length(), (camera_only * px).length());
        assert!(object > 0.1, "the sway's own motion over the camera's: {object} px at 1920 x 1080");
        // the still vertex: the instance's transform alone, the same both frames, the camera's motion only
        assert!((still_now - Vec3::new(1.5, 6.0, 0.3)).length() < 1e-5, "{still_now}");
        assert_eq!(still_now, still_last);
        let still_want = uv_motion(ndc(vp, still_now), ndc(prev_vp, still_now));
        let still_got = glam::Vec2::new(still_vel[0], still_vel[1]);
        assert!((still_got - still_want).abs().max_element() < 1e-5, "still velocity {still_got} != camera motion {still_want}");
        assert!((still_want * px).length() > 1.0, "the camera moved between the frames");
        // a paused clock (last uniform = this frame's): no motion of its own
        assert_eq!(v3(7), Vec3::ZERO);
        assert_eq!([o[8][3], o[9][3], o[10][3], o[11][3]], [1., 1., 0., 0.]);
        assert_eq!(v3(8), v3(9), "the blade separated from its support");
        assert!(v3(8).distance(v3(11)) > 1e-4, "no wind on the attached blade");
        assert!(v3(10).distance(v3(11)) < 1e-5, "grove velocity reconstructed a different previous pose");
        let paused = glam::Vec2::new(o[6][0], o[6][1]);
        assert!((paused - camera_only).abs().max_element() < 1e-5, "paused {paused} != camera motion {camera_only}");
    }

    #[test]
    fn tracked_plant_wind_reports_the_shared_pose_inputs() {
        let wind = PlantWind { t: 13.25, wd: [-1., 0.], amp: 0.125, ws: 0.75, weather: true };
        assert_eq!(wind.status(), serde_json::json!({
            "clock_s": 13.25, "direction": [-1., 0.], "amplitude": 0.125,
            "speed_norm": 0.75, "weather": true,
        }));
    }

    #[test]
    fn prop_wind_velocity_math_sanity() {
        // CPU mirror of `pr_wind_at` (both classic bay breeze and weather-fx traveling gust)
        // verifying zero delta at zero dt / static wind and finite bounded motion under sway.
        let eval_wind = |t: f32, wd: [f32; 2], amp: f32, ws: f32, weather: bool| -> glam::Vec3 {
            let pos = glam::Vec3::new(120.0, 0.0, -45.0);
            let p = glam::Vec3::new(1.5, 6.0, 0.8);
            let w = 0.75f32;
            let scale_y = 1.2f32;
            PlantWind { t, wd, amp, ws, weather }.offset(pos, p, w, scale_y, 7)
        };
        let wd = [0.94f32, 0.34];
        for (weather, amp, ws) in [(false, 0.06, 0.0), (true, 0.25, 0.45), (true, 0.55, 0.95)] {
            let d0 = eval_wind(12.5, wd, amp, ws, weather);
            let d0_same = eval_wind(12.5, wd, amp, ws, weather);
            assert_eq!(d0 - d0_same, glam::Vec3::ZERO, "zero dt must yield exact zero delta");
            let d1 = eval_wind(12.5 + 1.0 / 60.0, wd, amp, ws, weather);
            let delta = d1 - d0;
            let wind = PlantWind { t: 12.5, wd, amp, ws, weather };
            let root = glam::Vec3::new(120., 0., -45.);
            let a = wind.tilt(root);
            assert!(a.is_normalized() && a != glam::Quat::IDENTITY);
            assert_eq!(a, wind.tilt(root));
            assert_ne!(a, PlantWind { t: 13., ..wind }.tilt(root));
            assert_eq!(glam::Quat::IDENTITY, PlantWind { amp: 0., ..wind }.tilt(root));
            assert!(delta.is_finite(), "delta must be finite: {delta:?}");
            let mag = delta.length();
            assert!(mag > 1e-6 && mag < 0.25, "weather={weather} amp={amp} ws={ws}: unexpected 60Hz sway delta {mag}");
        }
    }
}
