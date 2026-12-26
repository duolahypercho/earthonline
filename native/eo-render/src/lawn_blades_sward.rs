//! (`--turf-sward` / `--no-turf-sward`; off by default, in every tier and the play look)
//! The mapped lawns as a mown sward: clumped narrow blades lit as a canopy, and the
//! lawn material the ground carries past them, from one field.
//!
//! - **Where.** The lawn as eo-landmarks `tended_lawn_at` maps it (OSM `landuse=grass`,
//!   gardens, tended urban parks such as Dolores), per 2.5 m vertex (`LawnBladesData::build`
//!   with `tended`), with the vertex lawn weight (>= 0.36), the slope (ny >= 0.68) and the
//!   hardscape bitmask of the near-field blades (`lawn_blades.rs`): the hills' green floor and
//!   wild parks get none. Street packs reach the chunks as they reach today's (`apply_street_pack`).
//! - **Clumps.** One world-locked jittered lattice (pitch `CLUMP_PITCH_M`, up to
//!   `MAX_BLADES` blades a clump from a shared crown, the clump's height, lean, cure and hue).
//!   A preset's density sets the blades a clump (2,500 blades/m2 near for `irrigated-park`).
//! - **Level of detail by a stable rank.** Blade i of a clump survives while i + h < n(d)
//!   (h the clump's hash): full density to `FULL_M`, then n(d) ~ (FULL_M / d)^1.6, so the
//!   count falls smoothly and the last blade grows in; survivors widen by 1 / sqrt(keep)
//!   (coverage kept) and never below 0.85 px. The blades fade from `FADE_START_M` to
//!   `FADE_END_M`, where the ground's material (turf_sward.wgsl `ts_surface`) carries the
//!   same field. A clump writes one instance per 4 blades; its first carries a thatch floor
//!   quad to `FLOOR_M` (the canopy floor's light, about 0.3 of the top's: the dark gaps of a
//!   real close-up; opener where the edge or the wear thins the canopy).
//! - **Light.** Per blade: the shadow map at the blade, the canopy's self-shadow on the sun
//!   and the sky (exp(-k L (1 - t)^2), `ts_canopy_light`), the ambient through `look_light`
//!   from the blade's own normal and the canopy AO, the light through the leaf from the sun
//!   behind it (PR_LEAF_T_OVER_R), a GGX sheen (rough 0.42, F0 0.04) on the blade's normal.
//! - **Wear.** The aerial survey's dry and worn share (draw.wgsl `hm_tex`, read as a mask:
//!   `ts_cover_wear`, never its colour) and the distance to the nearest blocked mask cell
//!   (paths, kerbs, beds, benches: the worn edge band) drive the field: cured clumps shorter,
//!   worn ones sparser, straw blades among the green.
//! - **Wind.** The props' travelling gust front (props_types.wgsl `pr_wind`) on the weather's
//!   wind and the sky's clock (`props::weather_wind_params`): 1-3 cm at a blade tip;
//!   deterministic for a given clock (shots freeze it).
//!
//! Off: no chunk is built, no pass is made, `turf_sward.wgsl` is in no shader and the terrain's
//! lawn is today's (`sf:TURF&!TURF_SWARD`); today's tufts (`lawn_blades.rs`) draw as before.
//! On: the sward replaces today's tufts (never both). `--no-lawn-blades` or `--no-turf` turn the
//! blades off (`--no-turf` the material too).
//!
//! **Reuse.** The lawn is a material plus a patch API, not a place:
//! - *Material* (turf_sward.wgsl, appended to the city shader with the switch only):
//!   `struct TsPatch { preset: u32, wear: f32, edge_m: f32 }`;
//!   `fn ts_field(xz: vec2<f32>, p: TsPatch) -> TsField` (cure, wear, thatch, clover, vigour,
//!   soil, edge: deterministic, world-locked); `fn ts_surface(s: ptr<function, Surface>, world,
//!   n, dpx, dpy, p: TsPatch)` (albedo, roughness past the blades' reach, from the same field,
//!   callable from any city-shader surface); `fn ts_canopy_light(alb, n, v, l, t, p) -> TsCanopy`
//!   (the canopy's sun, sky and transmitted light at height fraction t) and
//!   `fn ts_canopy_tint(alb, n, v, l, share, p) -> vec3<f32>` (the flat lawn's optics);
//!   `fn ts_cover_wear(c: vec3<f32>) -> f32` (a ground photograph's colour read as wear).
//!   They read no city data, texture or place.
//! - *Presets* (data/turf-presets.json, one entry per kind of turf, every value with its
//!   source; generated as `TS_PRESET_*` ids and `fn ts_preset(id: u32) -> TsPreset`):
//!   `irrigated-park` (0), `residential-lawn` (1), `dry-verge` (2).
//! - *Patches* (`LawnPatch`, `SwardStore::upsert_lawn_patches(key, &[LawnPatch])`,
//!   `SwardStore::remove_lawn_patches(key)`, passed through by `GroundCover`'s
//!   `upsert_lawn_patches` / `remove_lawn_patches`): a convex world-space outline with its own
//!   plane heights, a preset and a wear. Blades grow from the patch's plane, only inside its
//!   outline, with the worn band at its edge, through the same cull, level of detail, budget
//!   and settle as the terrain chunks; incremental (keyed: a kit pack's lawns arrive and leave
//!   with it). Patch-only chunks take `PATCH_SLOTS` slots past the terrain's.
//! - *The `sf:TURF_SWARD` rule.* turf_sward.wgsl is in no shader while the switch is off, so
//!   every caller of a `ts_*` function (the terrain's `nt_turf` and `nt_lawn_keep`, a kit lawn on
//!   the 1:1 base) sits inside a `// sf:TURF_SWARD+` (or `TURF&TURF_SWARD`) block.
//! - Nothing assumes 80 m chunks or 2.5 m cells: the terrain grid step is detected
//!   (8 m / 2 m at 1.0x, 10 m / 2.5 m at 1.25x).

use super::pages;

#[path = "lawn_blades_sward_light.rs"]
pub mod light; // (`--sward-light`) the blades' light by canopy extinction
use super::{CHUNK_SIDE, CHUNK_VERTS, LawnBladesData, LbFrame, LbVert, MASK_SIDE, MASK_WORDS};
use crate::camera::{Camera, frustum_planes};
use crate::look::LookGpu;
use crate::scene::{GpuObject, ObjectKind, Vertex};
use crate::{DEPTH_FORMAT, IDS_FORMAT};
use bytemuck::{Pod, Zeroable};
use std::cell::Cell;
use std::collections::{BTreeSet, HashMap};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, OnceLock};
use wgpu::util::DeviceExt;

/// The clump lattice's pitch: 32 blades a clump at 2,500 blades/m2 (sqrt(32 / 2500)).
pub const CLUMP_PITCH_M: f32 = 0.113;
/// The most blades a clump grows.
pub const MAX_BLADES: f32 = 32.0;
/// Full density to here (m); then n(d) ~ (FULL_M / d)^1.6.
pub const FULL_M: f32 = 4.5;
/// The blades fade into the ground's material between these (m).
pub const FADE_START_M: f32 = 14.0;
pub const FADE_END_M: f32 = 21.0;
/// The thatch floor quads reach to about here (m, +-0.4 by the clump), their light rising to the
/// open lawn's from 2 m: the dark gaps of a lawn seen from close above; past it the blades hide
/// the floor and the ground's material carries it.
pub const FLOOR_M: f32 = 4.5;
/// The worn edge's search radius (m): past the widest preset band.
pub const EDGE_SEARCH_M: f32 = 1.6;
/// Chunk slots kept for patch-only chunks past the terrain's.
pub const PATCH_SLOTS: u32 = 128;
const VERTS_PER_INSTANCE: u32 = 78; // a thatch floor quad (6) + 4 blades x 3 segments x 6
const MAX_INSTANCES: u32 = 98_304;
const LATTICE_HALF: i32 = 187; // ceil(FADE_END_M / CLUMP_PITCH_M) + 1
const LATTICE_SIDE: u32 = (LATTICE_HALF * 2) as u32;

/// Whether the sward's material is compiled in (`--turf-sward` with the turf).
pub fn on() -> bool {
    let f = crate::look::shader_features();
    f.turf_sward && f.nature & crate::look::NATURE_TURF != 0
}

/// Whether the sward's blades draw (the material, and the blades not turned off).
pub fn blades_on() -> bool {
    on() && super::enabled()
}

// ---- Stage 4 & 5 feature flags (`--lawn-mix`, `--lawn-kinds`) -------------------------

/// Stage 4: photographic warm SF lawn material (off by default on `medium`; enabled by
/// `--lawn-mix` or `--play-look`, disabled by `--no-lawn-mix`).
pub const LAWN_MIX_SWITCH: &str = "--lawn-mix";
pub const NO_LAWN_MIX_SWITCH: &str = "--no-lawn-mix";
pub const LAWN_MIX_SWITCHES: [&str; 2] = [LAWN_MIX_SWITCH, NO_LAWN_MIX_SWITCH];

/// Stage 5: near blade botanical variety & TAA-safe sub-pixel stability (off by default on
/// `medium`; enabled by `--lawn-kinds` or `--play-look`, disabled by `--no-lawn-kinds`).
pub const LAWN_KINDS_SWITCH: &str = "--lawn-kinds";
pub const NO_LAWN_KINDS_SWITCH: &str = "--no-lawn-kinds";
pub const LAWN_KINDS_SWITCHES: [&str; 2] = [LAWN_KINDS_SWITCH, NO_LAWN_KINDS_SWITCH];

/// Photoreal turf: clumped radial tuft geometry, V-fold midrib shading, steep root-to-tip sky AO,
/// waxy cuticle Fresnel sky sheen, and warm-bottom/cool-top multi-bounce shadow lighting (off by
/// default on `medium`; enabled by `--lawn-photoreal` or `--play-look`, disabled by `--no-lawn-photoreal`).
pub const LAWN_PHOTOREAL_SWITCH: &str = "--lawn-photoreal";
pub const NO_LAWN_PHOTOREAL_SWITCH: &str = "--no-lawn-photoreal";
pub const LAWN_PHOTOREAL_SWITCHES: [&str; 2] = [LAWN_PHOTOREAL_SWITCH, NO_LAWN_PHOTOREAL_SWITCH];

static LAWN_MIX_ENABLED: AtomicBool = AtomicBool::new(false);
static LAWN_KINDS_ENABLED: AtomicBool = AtomicBool::new(false);
static LAWN_PHOTOREAL_ENABLED: AtomicBool = AtomicBool::new(false);

thread_local! {
    static LAWN_MIX_SCOPED: Cell<Option<bool>> = const { Cell::new(None) };
    static LAWN_KINDS_SCOPED: Cell<Option<bool>> = const { Cell::new(None) };
    static LAWN_PHOTOREAL_SCOPED: Cell<Option<bool>> = const { Cell::new(None) };
}

pub fn set_lawn_mix(on: bool) {
    LAWN_MIX_ENABLED.store(on, Ordering::Relaxed);
}

pub fn lawn_mix_last_given<S: AsRef<str>>(args: &[S]) -> Option<bool> {
    args.iter().rev().map(|a| a.as_ref()).find(|a| *a == LAWN_MIX_SWITCH || *a == NO_LAWN_MIX_SWITCH).map(|a| a == LAWN_MIX_SWITCH)
}

pub fn set_lawn_mix_from_args<S: AsRef<str>>(args: &[S]) {
    set_lawn_mix(lawn_mix_last_given(args).unwrap_or(false));
}

pub fn lawn_mix_enabled() -> bool {
    LAWN_MIX_SCOPED.with(|s| s.get()).unwrap_or_else(|| LAWN_MIX_ENABLED.load(Ordering::Relaxed))
}

pub fn with_lawn_mix<R>(on: bool, body: impl FnOnce() -> R) -> R {
    let old = LAWN_MIX_SCOPED.with(|s| s.replace(Some(on)));
    struct Restore(Option<bool>);
    impl Drop for Restore {
        fn drop(&mut self) {
            LAWN_MIX_SCOPED.with(|s| s.set(self.0));
        }
    }
    let _restore = Restore(old);
    body()
}

pub fn set_lawn_kinds(on: bool) {
    LAWN_KINDS_ENABLED.store(on, Ordering::Relaxed);
}

pub fn lawn_kinds_last_given<S: AsRef<str>>(args: &[S]) -> Option<bool> {
    args.iter().rev().map(|a| a.as_ref()).find(|a| *a == LAWN_KINDS_SWITCH || *a == NO_LAWN_KINDS_SWITCH).map(|a| a == LAWN_KINDS_SWITCH)
}

pub fn set_lawn_kinds_from_args<S: AsRef<str>>(args: &[S]) {
    set_lawn_kinds(lawn_kinds_last_given(args).unwrap_or(false));
}

pub fn lawn_kinds_enabled() -> bool {
    LAWN_KINDS_SCOPED.with(|s| s.get()).unwrap_or_else(|| LAWN_KINDS_ENABLED.load(Ordering::Relaxed))
}

pub fn with_lawn_kinds<R>(on: bool, body: impl FnOnce() -> R) -> R {
    let old = LAWN_KINDS_SCOPED.with(|s| s.replace(Some(on)));
    struct Restore(Option<bool>);
    impl Drop for Restore {
        fn drop(&mut self) {
            LAWN_KINDS_SCOPED.with(|s| s.set(self.0));
        }
    }
    let _restore = Restore(old);
    body()
}

pub fn set_lawn_photoreal(on: bool) {
    LAWN_PHOTOREAL_ENABLED.store(on, Ordering::Relaxed);
}

pub fn lawn_photoreal_last_given<S: AsRef<str>>(args: &[S]) -> Option<bool> {
    args.iter()
        .rev()
        .map(|a| a.as_ref())
        .find(|a| *a == LAWN_PHOTOREAL_SWITCH || *a == NO_LAWN_PHOTOREAL_SWITCH)
        .map(|a| a == LAWN_PHOTOREAL_SWITCH)
}

pub fn set_lawn_photoreal_from_args<S: AsRef<str>>(args: &[S]) {
    set_lawn_photoreal(lawn_photoreal_last_given(args).unwrap_or(false));
}

pub fn lawn_photoreal_enabled() -> bool {
    LAWN_PHOTOREAL_SCOPED.with(|s| s.get()).unwrap_or_else(|| LAWN_PHOTOREAL_ENABLED.load(Ordering::Relaxed))
}

pub fn with_lawn_photoreal<R>(on: bool, body: impl FnOnce() -> R) -> R {
    let old = LAWN_PHOTOREAL_SCOPED.with(|s| s.replace(Some(on)));
    struct Restore(Option<bool>);
    impl Drop for Restore {
        fn drop(&mut self) {
            LAWN_PHOTOREAL_SCOPED.with(|s| s.set(self.0));
        }
    }
    let _restore = Restore(old);
    body()
}

fn sward_feature_consts() -> String {
    format!(
        "const TS_LAWN_MIX: bool = {};\nconst TS_LAWN_KINDS: bool = {};\nconst TS_LAWN_PHOTOREAL: bool = {};\n",
        lawn_mix_enabled(),
        lawn_kinds_enabled(),
        lawn_photoreal_enabled(),
    )
}

// ---- presets (data/turf-presets.json) -------------------------------------------------

/// Each preset's fields: (JSON key, its place in `TsPreset`).
pub const PRESET_FIELDS: [&str; 23] = [
    "mown_height_m",
    "height_jitter",
    "blade_width_m",
    "near_density_per_m2",
    "clover_share",
    "cure_share",
    "wear_response",
    "edge_band_m",
    "edge_height",
    "edge_density",
    "canopy_lai",
    "k_sun",
    "k_sky",
    "leaf_gain",
    "green_luma",
    "green_rg",
    "green_bg",
    "straw_luma",
    "straw_rg",
    "straw_bg",
    "soil_luma",
    "soil_rg",
    "soil_bg",
];

/// One kind of turf: its name and its fields' values and sources (`PRESET_FIELDS` order).
#[derive(Clone, Debug)]
pub struct TurfPreset {
    pub name: String,
    pub values: Vec<f32>,
    pub sources: Vec<String>,
}

impl TurfPreset {
    pub fn get(&self, key: &str) -> f32 {
        PRESET_FIELDS.iter().position(|k| *k == key).map(|i| self.values[i]).unwrap_or(0.0)
    }

    /// A colour given as luminance and r/g, b/g ratios (`prefix` green, straw or soil), linear sRGB.
    pub fn colour(&self, prefix: &str) -> [f32; 3] {
        let l = self.get(&format!("{prefix}_luma"));
        let rg = self.get(&format!("{prefix}_rg"));
        let bg = self.get(&format!("{prefix}_bg"));
        let g = l / (0.2126 * rg + 0.7152 + 0.0722 * bg);
        [rg * g, g, bg * g]
    }
}

/// Parse a presets file: every preset has every field, each a number (or numbers) with a source.
pub fn parse_presets(text: &str) -> Result<Vec<TurfPreset>, String> {
    let v: serde_json::Value = serde_json::from_str(text).map_err(|e| format!("turf-presets.json: {e}"))?;
    let list = v.get("presets").and_then(|p| p.as_array()).ok_or("turf-presets.json: no \"presets\" array")?;
    let mut out = Vec::new();
    for p in list {
        let name = p.get("name").and_then(|n| n.as_str()).ok_or("a preset without a name")?.to_string();
        let mut values = Vec::new();
        let mut sources = Vec::new();
        for key in PRESET_FIELDS {
            let f = p.get(key).ok_or_else(|| format!("preset {name}: no {key}"))?;
            let val = f.get("value").and_then(|x| x.as_f64()).ok_or_else(|| format!("preset {name}: {key} has no numeric value"))?;
            let src = f.get("source").and_then(|x| x.as_str()).unwrap_or("").trim().to_string();
            if src.is_empty() {
                return Err(format!("preset {name}: {key} names no source"));
            }
            values.push(val as f32);
            sources.push(src);
        }
        out.push(TurfPreset { name, values, sources });
    }
    if out.is_empty() {
        return Err("turf-presets.json: no preset".into());
    }
    Ok(out)
}

/// The presets, read once.
pub fn presets() -> &'static [TurfPreset] {
    static P: OnceLock<Vec<TurfPreset>> = OnceLock::new();
    P.get_or_init(|| parse_presets(include_str!("../data/turf-presets.json")).expect("turf-presets.json"))
}

/// A preset's id by name (`irrigated-park` 0, `residential-lawn` 1, `dry-verge` 2).
pub fn preset_id(name: &str) -> Option<u32> {
    presets().iter().position(|p| p.name == name).map(|i| i as u32)
}

fn wgsl_f(x: f32) -> String {
    let s = format!("{x:?}");
    if s.contains('.') || s.contains('e') { s } else { format!("{s}.0") }
}

/// The presets as WGSL: `TS_PRESET_*` ids and `ts_preset(id)` (a switch: no constant array indexing).
pub fn presets_wgsl() -> String {
    let mut s = String::from("\n// generated by lawn_blades_sward.rs presets_wgsl (data/turf-presets.json)\n");
    let ps = presets();
    for (i, p) in ps.iter().enumerate() {
        s += &format!("const TS_PRESET_{}: u32 = {i}u;\n", p.name.to_uppercase().replace('-', "_"));
    }
    s += &format!("const TS_PRESET_COUNT: u32 = {}u;\n", ps.len());
    let ctor = |p: &TurfPreset| {
        let v3 = |c: [f32; 3]| format!("vec3<f32>({}, {}, {})", wgsl_f(c[0]), wgsl_f(c[1]), wgsl_f(c[2]));
        let f = |k: &str| wgsl_f(p.get(k));
        format!(
            "TsPreset({}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {})",
            f("mown_height_m"),
            f("height_jitter"),
            f("blade_width_m"),
            f("near_density_per_m2"),
            f("clover_share"),
            f("cure_share"),
            f("wear_response"),
            f("edge_band_m"),
            f("edge_height"),
            f("edge_density"),
            f("canopy_lai"),
            f("k_sun"),
            f("k_sky"),
            f("leaf_gain"),
            f("green_luma"),
            v3(p.colour("green")),
            v3(p.colour("straw")),
            v3(p.colour("soil")),
        )
    };
    s += "fn ts_preset(id: u32) -> TsPreset {\n    switch id {\n";
    for (i, p) in ps.iter().enumerate().skip(1) {
        s += &format!("        case {i}u: {{ return {}; }}\n", ctor(p));
    }
    s += &format!("        default: {{ return {}; }}\n    }}\n}}\n", ctor(&ps[0]));
    s
}

const MARKER: &str = "// ts:surface";

/// turf_sward.wgsl and the presets for the city shader (look.rs): nothing while off.
pub fn wgsl() -> String {
    if !on() {
        return String::new();
    }
    let src = crate::wgsl!("turf_sward.wgsl");
    let src = if light::on() { light::surface(&src) } else { src.to_string() };
    format!("\n{}{}\n{}", sward_feature_consts(), src, presets_wgsl())
}

/// The self-contained part of turf_sward.wgsl (above `ts:surface`) and the presets (the cull's).
pub fn field_wgsl() -> String {
    let src = crate::wgsl!("turf_sward.wgsl");
    let cut = src.find(MARKER).unwrap_or(src.len());
    format!("{}{}{}\n{}", super::grass_compute_source(), sward_feature_consts(), &src[..cut], presets_wgsl())
}

pub fn cull_plain_wgsl() -> String {
    format!(
        "{}\n{}\nfn sw_hzb_blocked(root: vec3<f32>, dist: f32) -> bool {{ return false; }}\n",
        field_wgsl(),
        crate::look::sf_select(crate::wgsl!("lawn_blades_sward_cull.wgsl"))
    )
}

pub fn cull_hzb_wgsl() -> String {
    format!(
        "{}\n{}\n\
struct HzbInfo {{ screen: vec4<f32> }};\n\
@group(1) @binding(0) var hzb: texture_2d<f32>;\n\
@group(1) @binding(1) var<uniform> hzb_info: HzbInfo;\n\
fn sw_hzb_blocked(root: vec3<f32>, dist: f32) -> bool {{\n\
    let to_cam = normalize(sw.cam.xyz - root);\n\
    let p = root + to_cam * (0.06 + dist * 0.002);\n\
    let c = sw.view_proj * vec4<f32>(p, 1.0);\n\
    if (c.w <= 1e-4) {{ return false; }}\n\
    let ndc = c.xyz / c.w;\n\
    if (ndc.z >= 1.0 || ndc.z <= 0.0) {{ return false; }}\n\
    let screen = hzb_info.screen.xy;\n\
    let px = clamp(vec2<f32>((ndc.x * 0.5 + 0.5) * screen.x, (0.5 - ndc.y * 0.5) * screen.y), vec2<f32>(0.0), screen - vec2<f32>(1.0));\n\
    let dims = textureDimensions(hzb, 0) - vec2<u32>(1u, 1u);\n\
    let t = min(vec2<u32>(floor(px)) >> vec2<u32>(1u, 1u), dims);\n\
    let hzb_z = textureLoad(hzb, t, 0).r;\n\
    if (hzb_z <= 1e-6) {{ return false; }}\n\
    return ndc.z < hzb_z * (1.0 - 2e-4);\n\
}}\n",
        field_wgsl(),
        crate::look::sf_select(crate::wgsl!("lawn_blades_sward_cull.wgsl"))
    )
}

/// Standalone dynamic motion-vector shader source for `--turf-sward` mown sward blades.
pub fn velocity_wgsl() -> String {
    format!(
        "{}\n{}\n{}",
        crate::look::look_common_source(),
        sward_feature_consts(),
        crate::look::sf_select(crate::wgsl!("lawn_blades_sward_velocity.wgsl")),
    )
}

/// The blades' draw shader: the city source (with turf_sward.wgsl, the switch being on) and the pass.
pub fn draw_wgsl() -> String {
    let lighting = super::blade_lighting(crate::look::shader_features(), false);
    let src = format!("{lighting}\n{}{}", super::grass_compute_source(), crate::look::sf_select(crate::wgsl!("lawn_blades_sward_draw.wgsl")));
    if light::on() { light::draw(&src) } else { src }
}

// ---- lawn patches (the reuse API) -----------------------------------------------------

/// A flat lawn piece some other code hands the sward (a 1:1 front yard's lawn): a convex
/// world-space outline (x, y, z; its own plane through the points), a preset
/// (`preset_id`) and a wear 0-1.
#[derive(Clone, Debug)]
pub struct LawnPatch {
    pub outline: Vec<[f32; 3]>,
    pub preset: u32,
    pub wear: f32,
}

impl LawnPatch {
    /// The plane (normal with ny > 0, centroid), or None for a degenerate outline.
    fn plane(&self) -> Option<([f32; 3], [f32; 3])> {
        let n = self.outline.len();
        if n < 3 {
            return None;
        }
        let mut c = [0.0f32; 3];
        for p in &self.outline {
            for k in 0..3 {
                c[k] += p[k] / n as f32;
            }
        }
        // Newell's normal
        let mut nn = [0.0f32; 3];
        for i in 0..n {
            let a = self.outline[i];
            let b = self.outline[(i + 1) % n];
            nn[0] += (a[1] - b[1]) * (a[2] + b[2]);
            nn[1] += (a[2] - b[2]) * (a[0] + b[0]);
            nn[2] += (a[0] - b[0]) * (a[1] + b[1]);
        }
        if nn[1] < 0.0 {
            nn = [-nn[0], -nn[1], -nn[2]];
        }
        let len = (nn[0] * nn[0] + nn[1] * nn[1] + nn[2] * nn[2]).sqrt();
        if len < 1e-6 || nn[1] / len < 0.5 {
            return None;
        }
        Some(([nn[0] / len, nn[1] / len, nn[2] / len], c))
    }

    fn height_at(n: [f32; 3], c: [f32; 3], x: f32, z: f32) -> f32 {
        c[1] - (n[0] * (x - c[0]) + n[2] * (z - c[2])) / n[1]
    }

    /// Whether (x, z) lies inside the convex outline (either winding).
    pub fn contains(&self, x: f32, z: f32) -> bool {
        let n = self.outline.len();
        if n < 3 {
            return false;
        }
        let mut sign = 0.0f32;
        for i in 0..n {
            let a = self.outline[i];
            let b = self.outline[(i + 1) % n];
            let cr = (b[0] - a[0]) * (z - a[2]) - (b[2] - a[2]) * (x - a[0]);
            if cr.abs() < 1e-9 {
                continue;
            }
            if sign == 0.0 {
                sign = cr.signum();
            } else if cr.signum() != sign {
                return false;
            }
        }
        true
    }

    fn bounds(&self) -> [f32; 4] {
        let mut b = [f32::INFINITY, f32::INFINITY, f32::NEG_INFINITY, f32::NEG_INFINITY];
        for p in &self.outline {
            b[0] = b[0].min(p[0]);
            b[1] = b[1].min(p[2]);
            b[2] = b[2].max(p[0]);
            b[3] = b[3].max(p[2]);
        }
        b
    }
}

/// Slot info word: bits 0..7 preset, 8 the aerial survey's wear on, 16..23 the slot's own wear.
fn slot_word(preset: u32, aerial: bool, wear: f32) -> u32 {
    (preset & 0xff) | if aerial { 0x100 } else { 0 } | (((wear.clamp(0.0, 1.0) * 255.0).round() as u32) << 16)
}

/// The sward's chunks on the CPU: the terrain's mapped-lawn chunks (slots `0..terrain`)
/// and patch-only chunks after them, the grid from chunk key to slot, and what changed.
pub struct SwardStore {
    pub data: LawnBladesData,
    pub slot_info: Vec<u32>,
    terrain: u32,
    capacity: u32,
    patches: HashMap<u64, Vec<LawnPatch>>,
    slot_keys: HashMap<u32, Vec<u64>>,
    key_slots: HashMap<u64, Vec<u32>>,
    pristine: HashMap<u32, (Vec<LbVert>, Vec<u32>)>,
    free: Vec<u32>,
    pub dirty: BTreeSet<u32>,
    pub grid_dirty: bool,
}

impl SwardStore {
    /// The mapped lawns of the static scene (`LawnBladesData::build` with `tended`).
    pub fn from_scene(objects: &[GpuObject], vertices: &[Vertex], indices: &[u32]) -> Option<Self> {
        LawnBladesData::build(objects, vertices, indices, true).map(|d| Self::from_data(d, PATCH_SLOTS))
    }

    pub fn from_data(data: LawnBladesData, patch_slots: u32) -> Self {
        let terrain = data.chunk_count;
        let preset = 0; // irrigated-park: the city's mapped lawns
        Self {
            slot_info: vec![slot_word(preset, true, 0.0); terrain as usize],
            terrain,
            capacity: terrain + patch_slots,
            patches: HashMap::new(),
            slot_keys: HashMap::new(),
            key_slots: HashMap::new(),
            pristine: HashMap::new(),
            free: Vec::new(),
            dirty: BTreeSet::new(),
            grid_dirty: false,
            data,
        }
    }

    /// Slots the GPU buffers hold (terrain + patch-only).
    pub fn capacity(&self) -> u32 {
        self.capacity
    }

    fn slots_used(&self) -> u32 {
        (self.data.verts.len() / CHUNK_VERTS) as u32
    }

    fn chunk_xz(&self, gx: u32, gz: u32) -> (f32, f32) {
        (self.data.origin_x + gx as f32 * self.data.chunk_m, self.data.origin_z + gz as f32 * self.data.chunk_m)
    }

    /// A slot for chunk (gx, gz): its own, or a new patch-only one (None: the pool is full).
    fn slot_for(&mut self, gx: u32, gz: u32) -> Option<u32> {
        let gi = (gz * self.data.grid_w + gx) as usize;
        let cur = self.data.grid[gi];
        if cur != u32::MAX {
            return Some(cur);
        }
        let slot = if let Some(s) = self.free.pop() {
            s
        } else if self.slots_used() < self.capacity {
            let s = self.slots_used();
            self.data.verts.extend(std::iter::repeat_n(LbVert { y: 0.0, packed: 0 }, CHUNK_VERTS));
            self.data.mask.extend(std::iter::repeat_n(0u32, MASK_WORDS));
            self.slot_info.push(0);
            s
        } else {
            return None;
        };
        self.data.grid[gi] = slot;
        self.grid_dirty = true;
        self.reset_slot(slot);
        Some(slot)
    }

    /// A slot's base: its terrain chunk as built, or (patch-only) no lawn and every cell blocked.
    fn reset_slot(&mut self, slot: u32) {
        let vb = slot as usize * CHUNK_VERTS;
        let mb = slot as usize * MASK_WORDS;
        if let Some((v, m)) = self.pristine.get(&slot) {
            self.data.verts[vb..vb + CHUNK_VERTS].copy_from_slice(v);
            self.data.mask[mb..mb + MASK_WORDS].copy_from_slice(m);
        } else if slot >= self.terrain {
            self.data.verts[vb..vb + CHUNK_VERTS].fill(LbVert { y: 0.0, packed: 0 });
            self.data.mask[mb..mb + MASK_WORDS].fill(u32::MAX);
            self.slot_info[slot as usize] = 0;
        }
        self.dirty.insert(slot);
    }

    /// Draw `patches` under `key` (replacing what `key` drew before).
    pub fn upsert_lawn_patches(&mut self, key: u64, patches: &[LawnPatch]) {
        self.remove_lawn_patches(key);
        if patches.is_empty() {
            return;
        }
        self.patches.insert(key, patches.to_vec());
        let (cm, gw, gh) = (self.data.chunk_m, self.data.grid_w, self.data.grid_h);
        let mut touched: BTreeSet<u32> = BTreeSet::new();
        for p in patches {
            let b = p.bounds();
            if !b[0].is_finite() {
                continue;
            }
            let pad = self.data.step_m;
            let gx0 = ((b[0] - pad - self.data.origin_x) / cm).floor().max(0.0) as u32;
            let gz0 = ((b[1] - pad - self.data.origin_z) / cm).floor().max(0.0) as u32;
            let gx1 = (((b[2] + pad - self.data.origin_x) / cm).floor() as i64).clamp(-1, gw as i64 - 1);
            let gz1 = (((b[3] + pad - self.data.origin_z) / cm).floor() as i64).clamp(-1, gh as i64 - 1);
            for gz in gz0 as i64..=gz1 {
                for gx in gx0 as i64..=gx1 {
                    let (gx, gz) = (gx as u32, gz as u32);
                    let Some(slot) = self.slot_for(gx, gz) else {
                        eprintln!("lawn sward: the patch slots ({PATCH_SLOTS}) are full; a lawn patch is left out");
                        continue;
                    };
                    if slot < self.terrain && !self.pristine.contains_key(&slot) {
                        let vb = slot as usize * CHUNK_VERTS;
                        let mb = slot as usize * MASK_WORDS;
                        self.pristine.insert(slot, (self.data.verts[vb..vb + CHUNK_VERTS].to_vec(), self.data.mask[mb..mb + MASK_WORDS].to_vec()));
                    }
                    touched.insert(slot);
                    let keys = self.slot_keys.entry(slot).or_default();
                    if !keys.contains(&key) {
                        keys.push(key);
                    }
                }
            }
        }
        for &slot in &touched {
            self.apply_patches(slot, key);
        }
        self.key_slots.insert(key, touched.into_iter().collect());
    }

    /// Take `key`'s patches out (their chunks back to the terrain, patch-only ones freed).
    pub fn remove_lawn_patches(&mut self, key: u64) {
        let Some(slots) = self.key_slots.remove(&key) else {
            self.patches.remove(&key);
            return;
        };
        self.patches.remove(&key);
        for slot in slots {
            let keys = self.slot_keys.entry(slot).or_default();
            keys.retain(|k| *k != key);
            let rest = keys.clone();
            self.reset_slot(slot);
            if rest.is_empty() {
                self.slot_keys.remove(&slot);
                if slot >= self.terrain {
                    // free the patch-only chunk
                    if let Some(gi) = self.data.grid.iter().position(|&s| s == slot) {
                        self.data.grid[gi] = u32::MAX;
                    }
                    self.grid_dirty = true;
                    self.free.push(slot);
                } else {
                    self.pristine.remove(&slot);
                }
            } else {
                for k in rest {
                    self.apply_patches(slot, k);
                }
            }
        }
    }

    /// Rasterize `key`'s patches into `slot`: the plane's heights and normal, lawn weight 1,
    /// the outline's interior unblocked (outside it a patch-only chunk stays blocked).
    fn apply_patches(&mut self, slot: u32, key: u64) {
        let Some(list) = self.patches.get(&key).cloned() else { return };
        let gi = self.data.grid.iter().position(|&s| s == slot).unwrap_or(0) as u32;
        let (gx, gz) = (gi % self.data.grid_w, gi / self.data.grid_w);
        let (cx, cz) = self.chunk_xz(gx, gz);
        let step = self.data.step_m;
        let mstep = self.data.chunk_m / MASK_SIDE as f32;
        let vb = slot as usize * CHUNK_VERTS;
        let mb = slot as usize * MASK_WORDS;
        for p in &list {
            let Some((n, c)) = p.plane() else { continue };
            let b = p.bounds();
            for lz in 0..CHUNK_SIDE {
                let z = cz + lz as f32 * step;
                if z < b[1] - step || z > b[3] + step {
                    continue;
                }
                for lx in 0..CHUNK_SIDE {
                    let x = cx + lx as f32 * step;
                    if x < b[0] - step || x > b[2] + step {
                        continue;
                    }
                    let y = LawnPatch::height_at(n, c, x, z);
                    let old = self.data.verts[vb + lz * CHUNK_SIDE + lx];
                    let moist = ((old.packed >> 8) & 0xff) as f32 / 255.0;
                    self.data.verts[vb + lz * CHUNK_SIDE + lx] = super::pack_vert(y, n, 1.0, moist);
                }
            }
            let mx0 = (((b[0] - cx) / mstep).floor() as i32).clamp(0, MASK_SIDE as i32 - 1) as usize;
            let mx1 = (((b[2] - cx) / mstep).floor() as i32).clamp(0, MASK_SIDE as i32 - 1) as usize;
            let mz0 = (((b[1] - cz) / mstep).floor() as i32).clamp(0, MASK_SIDE as i32 - 1) as usize;
            let mz1 = (((b[3] - cz) / mstep).floor() as i32).clamp(0, MASK_SIDE as i32 - 1) as usize;
            if b[2] < cx || b[0] > cx + self.data.chunk_m || b[3] < cz || b[1] > cz + self.data.chunk_m {
                continue;
            }
            for mz in mz0..=mz1 {
                for mx in mx0..=mx1 {
                    let px = cx + (mx as f32 + 0.5) * mstep;
                    let pz = cz + (mz as f32 + 0.5) * mstep;
                    if p.contains(px, pz) {
                        let bit = mz * MASK_SIDE + mx;
                        self.data.mask[mb + (bit >> 5)] &= !(1u32 << (bit & 31));
                    }
                }
            }
            if slot >= self.terrain {
                self.slot_info[slot as usize] = slot_word(p.preset, false, p.wear);
            }
        }
        self.dirty.insert(slot);
    }

    fn slot_at(&self, x: f32, z: f32) -> Option<(u32, usize, usize, f32, f32)> {
        let rx = x - self.data.origin_x;
        let rz = z - self.data.origin_z;
        let gx = (rx / self.data.chunk_m).floor();
        let gz = (rz / self.data.chunk_m).floor();
        if gx < 0.0 || gz < 0.0 || gx as u32 >= self.data.grid_w || gz as u32 >= self.data.grid_h {
            return None;
        }
        let slot = self.data.grid[(gz as u32 * self.data.grid_w + gx as u32) as usize];
        if slot == u32::MAX {
            return None;
        }
        let lx = rx - gx * self.data.chunk_m;
        let lz = rz - gz * self.data.chunk_m;
        let s = MASK_SIDE as f32 / self.data.chunk_m;
        let mx = ((lx * s) as usize).min(MASK_SIDE - 1);
        let mz = ((lz * s) as usize).min(MASK_SIDE - 1);
        Some((slot, mx, mz, lx, lz))
    }

    fn blocked(&self, x: f32, z: f32) -> bool {
        match self.slot_at(x, z) {
            None => true,
            Some((slot, mx, mz, _, _)) => {
                let bit = mz * MASK_SIDE + mx;
                self.data.mask[slot as usize * MASK_WORDS + (bit >> 5)] & (1u32 << (bit & 31)) != 0
            }
        }
    }

    /// The cull's test on the CPU (lawn_blades_sward_cull.wgsl): whether a clump at (x, z)
    /// grows (Some: its distance to the lawn's edge, m, and the ground's height) or not.
    pub fn site(&self, x: f32, z: f32) -> Option<(f32, f32)> {
        let (slot, _, _, lx, lz) = self.slot_at(x, z)?;
        if self.blocked(x, z) {
            return None;
        }
        let gf = [lx / self.data.step_m, lz / self.data.step_m];
        let gx = (gf[0].floor().max(0.0) as usize).min(31);
        let gz = (gf[1].floor().max(0.0) as usize).min(31);
        let u = (gf[0] - gx as f32).clamp(0.0, 1.0);
        let v = (gf[1] - gz as f32).clamp(0.0, 1.0);
        let vb = slot as usize * CHUNK_VERTS + gz * CHUNK_SIDE + gx;
        let vs = [self.data.verts[vb], self.data.verts[vb + 1], self.data.verts[vb + CHUNK_SIDE], self.data.verts[vb + CHUNK_SIDE + 1]];
        let lw = |p: u32| ((p >> 24) & 0xff) as f32 / 255.0;
        let (y, w) = if u + v <= 1.0 {
            let w00 = 1.0 - u - v;
            (vs[0].y * w00 + vs[1].y * u + vs[2].y * v, lw(vs[0].packed) * w00 + lw(vs[1].packed) * u + lw(vs[2].packed) * v)
        } else {
            let (w11, w10, w01) = (u + v - 1.0, 1.0 - v, 1.0 - u);
            (vs[3].y * w11 + vs[1].y * w10 + vs[2].y * w01, lw(vs[3].packed) * w11 + lw(vs[1].packed) * w10 + lw(vs[2].packed) * w01)
        };
        if w < 0.36 {
            return None;
        }
        let cell = self.data.chunk_m / MASK_SIDE as f32;
        let n_r = (EDGE_SEARCH_M / cell).ceil() as u32;
        let dirs = [(1.0, 0.0), (0.7071, 0.7071), (0.0, 1.0), (-0.7071, 0.7071), (-1.0, 0.0), (-0.7071, -0.7071), (0.0, -1.0), (0.7071, -0.7071)];
        for r in 1..=n_r {
            let rm = r as f32 * cell;
            if dirs.iter().any(|(dx, dz)| self.blocked(x + dx * rm, z + dz * rm)) {
                return Some(((rm - 0.5 * cell).max(0.0), y));
            }
        }
        Some((1.0e4, y))
    }
}

// ---- the GPU pass ---------------------------------------------------------------------

/// The aerial survey's placement (origin x, z; size x, z) and whether it is drawn, read from the
/// constants aerial_ground.rs generates for the city shader (the terrain's `hm_ground`), so the
/// cull reads the texel the ground reads.
fn aerial_frame() -> ([f32; 4], bool) {
    let src = crate::aerial_ground::wgsl();
    let on = src.contains("const HM_ON: bool = true;");
    let vec2 = |name: &str| -> Option<[f32; 2]> {
        let at = src.find(&format!("const {name}: vec2<f32> = vec2<f32>("))?;
        let rest = &src[at..];
        let open = rest.find("vec2<f32>(")? + "vec2<f32>(".len();
        let close = rest[open..].find(')')? + open;
        let mut it = rest[open..close].split(',').map(|t| t.trim().parse::<f32>());
        Some([it.next()?.ok()?, it.next()?.ok()?])
    };
    match (vec2("HM_ORIGIN"), vec2("HM_SIZE")) {
        (Some(o), Some(sz)) if on => ([o[0], o[1], sz[0], sz[1]], true),
        _ => ([0.0, 0.0, 1.0, 1.0], false),
    }
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct SwParams {
    planes: [[f32; 4]; 6],
    cam: [f32; 4],
    view_proj: [[f32; 4]; 4],
    grid_origin: [f32; 4],
    grid_dims: [u32; 4],
    lattice: [f32; 4],
    lod: [f32; 4],
    hm: [f32; 4],
    misc: [f32; 4],
}
const _: () = assert!(std::mem::size_of::<SwParams>() == 272);

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct SwDraw {
    wind: [f32; 4],
    clock: [f32; 4],
}

pub struct SwardGpu {
    pub bytes: u64,
    store: Mutex<SwardStore>,
    tree_count: u32,
    hm: [f32; 4],
    hm_on: bool,
    grid_buf: wgpu::Buffer,
    verts_buf: wgpu::Buffer,
    mask_buf: wgpu::Buffer,
    slots_buf: wgpu::Buffer,
    params: wgpu::Buffer,
    frame: wgpu::Buffer,
    draw_u: wgpu::Buffer,
    args: wgpu::Buffer,
    args_template: wgpu::Buffer,
    cull_bg: wgpu::BindGroup,
    cull_plain: wgpu::ComputePipeline,
    cull_hzb: wgpu::ComputePipeline,
    draw_bg: wgpu::BindGroup,
    data_bg: wgpu::BindGroup,
    draw_pipe: wgpu::RenderPipeline,
    /// (the resident lab) the draw pipeline's builder, kept.
    lab_draw: Option<Box<dyn Fn() -> wgpu::RenderPipeline + Send + Sync>>,
    device: wgpu::Device,
    draw_layout: wgpu::PipelineLayout,
    sample_count: u32,
    debug_ids: bool,
    vel: OnceLock<Option<wgpu::RenderPipeline>>,
    pages: Option<pages::GrassPages>,
    camera_late: AtomicBool,
    active: AtomicBool,
}

fn draw_uniform(lit: bool) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding: 1,
        visibility: if lit { wgpu::ShaderStages::VERTEX_FRAGMENT } else { wgpu::ShaderStages::VERTEX },
        ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None },
        count: None,
    }
}

impl SwardGpu {
    #[allow(clippy::too_many_arguments)]
    /// (the lab) The draw pipeline built again from the shader sources in force.
    pub fn lab_draw_build(&self) -> Option<wgpu::RenderPipeline> {
        self.lab_draw.as_ref().map(|b| b())
    }

    /// (the lab) Draw with `p` from now on; returns the pipeline drawn with until now.
    pub fn lab_draw_swap(&mut self, p: wgpu::RenderPipeline) -> wgpu::RenderPipeline {
        std::mem::replace(&mut self.draw_pipe, p)
    }

    /// (the lab) The velocity pass built again from the shader sources in force (None: not made yet).
    pub fn lab_vel_build(&self) -> Option<wgpu::RenderPipeline> {
        self.vel.get().and_then(|v| v.as_ref()).and_then(|_| self.init_velocity())
    }

    /// (the lab) Write velocity with `p` from now on; returns the pipeline used until now.
    pub fn lab_vel_swap(&mut self, p: wgpu::RenderPipeline) -> wgpu::RenderPipeline {
        match self.vel.get_mut() {
            Some(Some(v)) => std::mem::replace(v, p),
            _ => p,
        }
    }

    /// (the lab) The culls (plain, HZB) built again from the shader sources in force.
    pub fn lab_cull_build(&self) -> [wgpu::ComputePipeline; 2] {
        [
            crate::lab::compute_again(&self.device, &self.cull_plain, 1, "lawn_blades_sward_cull.wgsl", cull_plain_wgsl(), "cull"),
            crate::lab::compute_again(&self.device, &self.cull_hzb, 2, "lawn_blades_sward_cull.wgsl (hzb)", cull_hzb_wgsl(), "cull"),
        ]
    }

    /// (the lab) Cull with `p` from now on; returns the pipelines culled with until now.
    pub fn lab_cull_swap(&mut self, [a, b]: [wgpu::ComputePipeline; 2]) -> [wgpu::ComputePipeline; 2] {
        [std::mem::replace(&mut self.cull_plain, a), std::mem::replace(&mut self.cull_hzb, b)]
    }

    pub fn new(
        device: &wgpu::Device,
        main_bgl: &wgpu::BindGroupLayout,
        sample_count: u32,
        debug_ids: bool,
        aerial: &wgpu::TextureView,
        objects: &[GpuObject],
        vertices: &[Vertex],
        indices: &[u32],
    ) -> Option<Self> {
        if !blades_on() {
            return None;
        }
        let t0 = std::time::Instant::now();
        let store = SwardStore::from_scene(objects, vertices, indices)?;
        let gpu = Self::from_store(device, main_bgl, sample_count, debug_ids, aerial, store);
        eprintln!(
            "lawn sward: GPU {:.1} MB ({} chunk slots, {} instances), ready in {:.1} ms on the render thread",
            gpu.bytes as f64 / 1_048_576.0,
            gpu.store.lock().map(|s| s.capacity()).unwrap_or(0),
            MAX_INSTANCES,
            t0.elapsed().as_secs_f64() * 1e3
        );
        Some(gpu)
    }

    fn from_store(d: &wgpu::Device, main_bgl: &wgpu::BindGroupLayout, sample_count: u32, debug_ids: bool, aerial: &wgpu::TextureView, store: SwardStore) -> Self {
        use wgpu::BufferUsages as U;
        let init = |label: &str, bytes: &[u8], usage: U| d.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: Some(label), contents: bytes, usage });
        let empty = |label: &str, size: u64, usage: U| {
            d.create_buffer(&wgpu::BufferDescriptor { label: Some(label), size: size.max(16).next_multiple_of(16), usage, mapped_at_creation: false })
        };
        let cap = store.capacity() as u64;
        let data = &store.data;
        let grid_buf = init("sw-grid", bytemuck::cast_slice(&data.grid), U::STORAGE | U::COPY_DST);
        let verts_buf = empty("sw-verts", cap * CHUNK_VERTS as u64 * 8, U::STORAGE | U::COPY_DST);
        let mask_buf = empty("sw-mask", cap * MASK_WORDS as u64 * 4, U::STORAGE | U::COPY_DST);
        let slots_buf = empty("sw-slots", cap * 4, U::STORAGE | U::COPY_DST);
        let tree_count = data.trees.len() as u32;
        let tree_slice: &[[f32; 4]] = if data.trees.is_empty() { &[[0.0; 4]] } else { &data.trees };
        let trees_buf = init("sw-trees", bytemuck::cast_slice(tree_slice), U::STORAGE);
        let clumps_buf = empty("sw-clumps", MAX_INSTANCES as u64 * 48, U::STORAGE);
        let template_words: [u32; 4] = [VERTS_PER_INSTANCE, 0, 0, 0];
        let args_template = init("sw-args-template", bytemuck::cast_slice(&template_words), U::COPY_SRC);
        let args = empty("sw-args", 16, U::STORAGE | U::INDIRECT | U::COPY_DST);
        let params = empty("sw-params", std::mem::size_of::<SwParams>() as u64, U::UNIFORM | U::COPY_DST);
        let frame = empty("sw-frame", std::mem::size_of::<LbFrame>() as u64, U::UNIFORM | U::COPY_DST);
        let draw_u = empty("sw-draw", (std::mem::size_of::<SwDraw>() + if light::on() { 16 } else { 0 }) as u64, U::UNIFORM | U::COPY_DST);

        let stand_in_obj = GpuObject::new(ObjectKind::Terrain, [0.0; 3], [0.0; 3], 0, 0, 0);
        let objects_buf = init("sw-object", bytemuck::bytes_of(&stand_in_obj), U::STORAGE);
        let materials_buf = init("sw-material", &[0u8; 64], U::STORAGE);
        let probe_stand_in = d.create_texture(&wgpu::TextureDescriptor {
            label: Some("sw-probe-stand-in"),
            size: wgpu::Extent3d { width: 1, height: 1, depth_or_array_layers: 6 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let probe_view = probe_stand_in.create_view(&wgpu::TextureViewDescriptor { dimension: Some(wgpu::TextureViewDimension::D2Array), ..Default::default() });
        let probe_sampler = d.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("sw-probe-sampler"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let probe_sh = empty("sw-probe-sh", 160, U::STORAGE);

        let entry = |binding, visibility, ty| wgpu::BindGroupLayoutEntry { binding, visibility, ty, count: None };
        let ubuf = wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None };
        let sbuf = |read_only| wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only }, has_dynamic_offset: false, min_binding_size: None };
        fn bge(binding: u32, b: &wgpu::Buffer) -> wgpu::BindGroupEntry<'_> {
            wgpu::BindGroupEntry { binding, resource: b.as_entire_binding() }
        }
        let cs = wgpu::ShaderStages::COMPUTE;
        let vf = wgpu::ShaderStages::VERTEX_FRAGMENT;
        let fs = wgpu::ShaderStages::FRAGMENT;
        let cull_bgl = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("sw-cull-bgl"),
            entries: &[
                entry(0, cs, ubuf),
                entry(1, cs, sbuf(true)),
                entry(2, cs, sbuf(true)),
                entry(3, cs, sbuf(true)),
                entry(4, cs, sbuf(false)),
                entry(5, cs, sbuf(false)),
                entry(6, cs, sbuf(true)),
                entry(7, cs, sbuf(true)),
                entry(8, cs, wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable: true }, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false }),
            ],
        });
        let hzb_bgl = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("sw-hzb-bgl"),
            entries: &[
                entry(0, cs, wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable: false }, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false }),
                entry(1, cs, ubuf),
            ],
        });
        let cull_bg = d.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("sw-cull-bg"),
            layout: &cull_bgl,
            entries: &[
                bge(0, &params),
                bge(1, &grid_buf),
                bge(2, &verts_buf),
                bge(3, &mask_buf),
                bge(4, &args),
                bge(5, &clumps_buf),
                bge(6, &trees_buf),
                bge(7, &slots_buf),
                wgpu::BindGroupEntry { binding: 8, resource: wgpu::BindingResource::TextureView(aerial) },
            ],
        });
        let plain_mod = crate::pipeline_threads::module(&d, Some("lawn_blades_sward_cull.wgsl"), &cull_plain_wgsl());
        let hzb_mod = crate::pipeline_threads::module(&d, Some("lawn_blades_sward_cull.wgsl (hzb)"), &cull_hzb_wgsl());
        let plain_lay = d.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("sw-cull-plain"), bind_group_layouts: &[Some(&cull_bgl)], immediate_size: 0 });
        let hzb_lay = d.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("sw-cull-hzb"), bind_group_layouts: &[Some(&cull_bgl), Some(&hzb_bgl)], immediate_size: 0 });
        let cull_plain = d.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("sw-cull-plain"),
            layout: Some(&plain_lay),
            module: &plain_mod,
            entry_point: Some("cull"),
            compilation_options: Default::default(),
            cache: None,
        });
        let cull_hzb = d.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("sw-cull-hzb"),
            layout: Some(&hzb_lay),
            module: &hzb_mod,
            entry_point: Some("cull"),
            compilation_options: Default::default(),
            cache: None,
        });

        let tex_arr = |binding, vis| {
            entry(binding, vis, wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable: true },
                view_dimension: wgpu::TextureViewDimension::D2Array,
                multisampled: false,
            })
        };
        let draw_bgl = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("sw-draw-bgl"),
            entries: &[
                entry(0, vf, ubuf),
                entry(1, vf, sbuf(true)),
                entry(2, fs, sbuf(true)),
                tex_arr(14, fs),
                entry(15, fs, wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering)),
                entry(16, fs, sbuf(true)),
            ],
        });
        let draw_bg = d.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("sw-draw-bg"),
            layout: &draw_bgl,
            entries: &[
                bge(0, &frame),
                bge(1, &objects_buf),
                bge(2, &materials_buf),
                wgpu::BindGroupEntry { binding: 14, resource: wgpu::BindingResource::TextureView(&probe_view) },
                wgpu::BindGroupEntry { binding: 15, resource: wgpu::BindingResource::Sampler(&probe_sampler) },
                bge(16, &probe_sh),
            ],
        });
        let data_bgl = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("sw-data-bgl"),
            entries: &[entry(0, wgpu::ShaderStages::VERTEX, sbuf(true)), draw_uniform(light::on())],
        });
        let data_bg = d.create_bind_group(&wgpu::BindGroupDescriptor { label: Some("sw-data-bg"), layout: &data_bgl, entries: &[bge(0, &clumps_buf), bge(1, &draw_u)] });
        let draw_layout = d.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("sw-draw"),
            bind_group_layouts: &[Some(&draw_bgl), Some(main_bgl), Some(&data_bgl)],
            immediate_size: 0,
        });
        let shape = pages::Shape::Sward;
        let pages = pages::GrassPages::new(d, shape, &clumps_buf, &args, &draw_bgl, main_bgl, &data_bgl, &hzb_bgl, sample_count == 1 && !debug_ids);
        let paged = pages.is_some();
        if light::on() {
            light::declare();
        }
        // (the resident lab keeps this builder to build the draw again from other shaders)
        let build_draw = {
            let (d, draw_layout) = (d.clone(), draw_layout.clone());
            move || {
        let d = &d;
        let draw_mod = crate::pipeline_threads::module(&d, Some("lawn_blades_sward_draw.wgsl"), &if paged { shape.source(if light::on() { light::casting(draw_wgsl()) } else { draw_wgsl() }) } else { draw_wgsl() });
        let color = wgpu::ColorTargetState { format: crate::look::HDR_FORMAT, blend: None, write_mask: wgpu::ColorWrites::ALL };
        let ids = wgpu::ColorTargetState { format: IDS_FORMAT, blend: None, write_mask: wgpu::ColorWrites::ALL };
        let targets_ids = [Some(color.clone()), Some(ids)];
        let targets = [Some(color)];
        let fs_entry = if debug_ids { "sward_fs_ids" } else { "sward_fs" };
            d.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("sw-draw"),
            layout: Some(&draw_layout),
            vertex: wgpu::VertexState { module: &draw_mod, entry_point: Some(if paged { "grass_page_vs" } else { "sward_vs" }), compilation_options: Default::default(), buffers: &pages::vertex_buffers(paged) },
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
                module: &draw_mod,
                entry_point: Some(fs_entry),
                compilation_options: Default::default(),
                targets: if debug_ids { &targets_ids } else { &targets },
            }),
            multiview_mask: None,
            cache: None,
        })
            }
        };
        let draw_pipe = build_draw();
        let lab_draw: Option<Box<dyn Fn() -> wgpu::RenderPipeline + Send + Sync>> = crate::lab::enabled().then(|| Box::new(build_draw) as _);

        let bytes = [&grid_buf, &verts_buf, &mask_buf, &slots_buf, &trees_buf, &clumps_buf, &args_template, &args, &params, &frame, &draw_u, &objects_buf, &materials_buf, &probe_sh]
            .iter()
            .map(|b| b.size())
            .sum::<u64>();
        let (hm, hm_on) = aerial_frame();
        let mut store = store;
        store.dirty = (0..store.data.chunk_count).collect();
        store.grid_dirty = true;
        Self {
            bytes: bytes + pages.as_ref().map_or(0, |p| p.bytes),
            pages,
            store: Mutex::new(store),
            tree_count,
            hm,
            hm_on,
            grid_buf,
            verts_buf,
            mask_buf,
            slots_buf,
            params,
            frame,
            draw_u,
            args,
            args_template,
            cull_bg,
            cull_plain,
            cull_hzb,
            draw_bg,
            data_bg,
            draw_pipe,
            lab_draw,
            device: d.clone(),
            draw_layout,
            sample_count,
            debug_ids,
            vel: OnceLock::new(),
            camera_late: AtomicBool::new(false),
            active: AtomicBool::new(false),
        }
    }

    /// Upload what changed (chunk slots, the grid, the slots' info).
    fn flush(&self, queue: &wgpu::Queue) {
        let Ok(mut st) = self.store.lock() else { return };
        if st.grid_dirty {
            queue.write_buffer(&self.grid_buf, 0, bytemuck::cast_slice(&st.data.grid));
            st.grid_dirty = false;
        }
        if st.dirty.is_empty() {
            return;
        }
        let dirty: Vec<u32> = std::mem::take(&mut st.dirty).into_iter().collect();
        // runs of consecutive slots go up in one write each
        let mut i = 0;
        while i < dirty.len() {
            let mut j = i;
            while j + 1 < dirty.len() && dirty[j + 1] == dirty[j] + 1 {
                j += 1;
            }
            let (a, b) = (dirty[i] as usize, dirty[j] as usize + 1);
            queue.write_buffer(&self.verts_buf, (a * CHUNK_VERTS * 8) as u64, bytemuck::cast_slice(&st.data.verts[a * CHUNK_VERTS..b * CHUNK_VERTS]));
            queue.write_buffer(&self.mask_buf, (a * MASK_WORDS * 4) as u64, bytemuck::cast_slice(&st.data.mask[a * MASK_WORDS..b * MASK_WORDS]));
            queue.write_buffer(&self.slots_buf, (a * 4) as u64, bytemuck::cast_slice(&st.slot_info[a..b]));
            i = j + 1;
        }
    }

    /// Streamed street ground and paving into the overlapping chunks (lawn_blades.rs `apply_street_pack`).
    pub fn apply_street_pack(&self, pack_min: [f32; 3], pack_max: [f32; 3], verts: &[Vertex], ground_indices: &[u32], street_indices: &[u32]) {
        let Ok(mut st) = self.store.lock() else { return };
        let (dv, dm) = st.data.apply_street_pack_cpu(pack_min, pack_max, verts, ground_indices, street_indices);
        st.dirty.extend(dv);
        st.dirty.extend(dm);
    }

    pub fn upsert_lawn_patches(&self, key: u64, patches: &[LawnPatch]) {
        if let Ok(mut st) = self.store.lock() {
            st.upsert_lawn_patches(key, patches);
        }
    }

    pub fn remove_lawn_patches(&self, key: u64) {
        if let Ok(mut st) = self.store.lock() {
            st.remove_lawn_patches(key);
        }
    }

    pub fn update(&self, queue: &wgpu::Queue, cam: &Camera, look: &LookGpu, occlusion: bool) {
        self.flush(queue);
        let near = self.store.lock().map(|s| s.data.has_lawn_near(cam.eye.x, cam.eye.z)).unwrap_or(false);
        if !near {
            if let Some(p) = &self.pages { p.leave(); }
            self.active.store(false, Ordering::Relaxed);
            return;
        }
        self.active.store(true, Ordering::Relaxed);
        self.camera_late.store(occlusion, Ordering::Relaxed);
        let (origin, grid_dims, step) = {
            let st = self.store.lock().unwrap();
            ([st.data.origin_x, st.data.origin_z, st.data.chunk_m], [st.data.grid_w, st.data.grid_h], st.data.step_m)
        };
        let vp = cam.view_proj();
        let lx = (cam.eye.x / CLUMP_PITCH_M).floor() as i32 - LATTICE_HALF;
        let lz = (cam.eye.z / CLUMP_PITCH_M).floor() as i32 - LATTICE_HALF;
        let height = if self.pages.is_some() { look.render_size().1.max(1) as f32 } else { 1080.0 };
        let px_per_m = 2.0 * (cam.fov_y_deg.to_radians() * 0.5).tan() / height;
        let p = SwParams {
            planes: if self.pages.is_some() && look.sun_shadow_active() {
                pages::caster_planes(cam, look.shadow_refresh().2, 0.18)
            } else {
                frustum_planes(vp).map(|v| v.to_array())
            },
            cam: [cam.eye.x, cam.eye.y, cam.eye.z, self.tree_count as f32],
            view_proj: vp.to_cols_array_2d(),
            grid_origin: [origin[0], origin[1], origin[2], step],
            grid_dims: [grid_dims[0], grid_dims[1], MAX_INSTANCES, LATTICE_SIDE],
            lattice: [lx as f32, lz as f32, CLUMP_PITCH_M, MAX_BLADES],
            lod: [FULL_M, FADE_START_M, FADE_END_M, px_per_m],
            hm: self.hm,
            misc: [if self.hm_on { 1.0 } else { 0.0 }, FLOOR_M, EDGE_SEARCH_M, 0.0],
        };
        queue.write_buffer(&self.params, 0, bytemuck::bytes_of(&p));
        let f = LbFrame {
            view_proj: vp.to_cols_array_2d(),
            cam_pos: cam.eye.extend(1.0).to_array(),
            sun_dir: [0.0, 1.0, 0.0, 0.0],
            sun_color: [1.0, 1.0, 1.0, 0.0],
            ambient_sky: [0.0; 4],
            probe_info: [0.0; 4],
            copy_step: [0.0; 4],
        };
        queue.write_buffer(&self.frame, 0, bytemuck::bytes_of(&f));
        // the props' wind (props.rs `update`): the weather's direction and storm level, the sky's clock
        let opts = look.sky.options();
        let (dir, storm) = if opts.weather_fx {
            let wx = look.sky.weather();
            let (d, _amp, sn) = crate::props::weather_wind_params(&wx);
            (d, sn)
        } else {
            ([0.94f32, 0.34], 0.0)
        };
        // mown blades sway 1-3 cm at the tip (brief; INFERRED)
        let sway = 0.012 + 0.018 * storm.clamp(0.0, 1.0);
        let t = look.sky.world_time().rem_euclid(3600.0) as f32;
        let w = SwDraw { wind: [dir[0], dir[1], sway, storm], clock: [t, CLUMP_PITCH_M, CLUMP_PITCH_M * 0.62, FLOOR_M] };
        queue.write_buffer(&self.draw_u, 0, bytemuck::bytes_of(&w));
        if light::on() {
            let v = [light::lai_per_m(), 0.0, 0.0, 0.0];
            queue.write_buffer(&self.draw_u, std::mem::size_of::<SwDraw>() as u64, bytemuck::bytes_of(&v));
        }
        if let Some(p) = &self.pages {
            p.update(queue, cam, look, pages::Motion { eye: cam.eye.extend(1.0).to_array(), wind: w.wind, clock: w.clock, bend: super::LbBendU::zeroed() });
        }
    }

    pub(crate) fn has_grass_feedback(&self) -> bool {
        self.pages.is_some()
    }

    pub(crate) fn observe_grass(&self, frame: crate::cluster_draw::PresentedFrame) -> Option<serde_json::Value> {
        self.pages.as_ref()?.observe_grass(frame, self.active.load(Ordering::Relaxed))
    }

    pub(crate) fn encode_grass_feedback(
        &self, enc: &mut wgpu::CommandEncoder, visibility: Option<&wgpu::Buffer>,
        origin: Option<crate::cluster_draw::PresentedFrame>,
    ) {
        if let Some(pages) = &self.pages && self.active.load(Ordering::Relaxed) {
            pages.feedback(enc, visibility, origin);
        }
    }

    pub(crate) fn foliage_diagnostics(&self) -> Option<serde_json::Value> {
        let pages = self.pages.as_ref()?;
        let mut stats = pages.diagnostics(self.active.load(Ordering::Relaxed));
        stats["presets"] = serde_json::json!(presets().iter().map(|p| &p.name).collect::<Vec<_>>());
        Some(stats)
    }

    pub(crate) fn encode_grass_pre(&self, enc: &mut wgpu::CommandEncoder) {
        if let Some(pages) = &self.pages && self.active.load(Ordering::Relaxed) {
            self.encode_roots(enc);
            pages.select(enc);
        }
    }

    pub(crate) fn draw_shadow(&self, pass: &mut wgpu::RenderPass<'_>, cascade: usize, view: usize, look: &LookGpu) {
        if cascade == 0 && self.active.load(Ordering::Relaxed) && let Some(pages) = &self.pages {
            pages.shadow(pass, view, look, &self.draw_bg, &self.data_bg, None);
        }
    }

    pub fn encode_pre(&self, enc: &mut wgpu::CommandEncoder) {
        if let Some(pages) = &self.pages {
            if self.active.load(Ordering::Relaxed) && self.camera_late.load(Ordering::Relaxed) {
                pages.reset_camera(enc);
            }
        } else {
            self.encode_roots(enc);
        }
    }

    fn encode_roots(&self, enc: &mut wgpu::CommandEncoder) {
        if !self.active.load(Ordering::Relaxed) {
            return;
        }
        enc.copy_buffer_to_buffer(&self.args_template, 0, &self.args, 0, 16);
        if self.pages.is_some() || !self.camera_late.load(Ordering::Relaxed) {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("sw-cull-plain"), timestamp_writes: None });
            pass.set_pipeline(&self.cull_plain);
            pass.set_bind_group(0, &self.cull_bg, &[]);
            pass.dispatch_workgroups((LATTICE_SIDE * LATTICE_SIDE).div_ceil(64), 1, 1);
        }
    }

    pub fn cull_camera(&self, pass: &mut wgpu::ComputePass<'_>, hzb_bg: &wgpu::BindGroup) {
        if !self.active.load(Ordering::Relaxed) || !self.camera_late.load(Ordering::Relaxed) {
            return;
        }
        if let Some(pages) = &self.pages {
            return pages.camera(pass, hzb_bg);
        }
        pass.set_pipeline(&self.cull_hzb);
        pass.set_bind_group(0, &self.cull_bg, &[]);
        pass.set_bind_group(1, hzb_bg, &[]);
        pass.dispatch_workgroups((LATTICE_SIDE * LATTICE_SIDE).div_ceil(64), 1, 1);
    }

    pub fn draw(&self, pass: &mut wgpu::RenderPass<'_>, look: &LookGpu) -> bool {
        if !self.active.load(Ordering::Relaxed) {
            return false;
        }
        pass.set_pipeline(&self.draw_pipe);
        pass.set_bind_group(0, &self.draw_bg, &[]);
        look.bind_main(pass);
        pass.set_bind_group(2, &self.data_bg, &[]);
        if let Some(pages) = &self.pages {
            pages.draw(pass);
        } else {
            pass.draw_indirect(&self.args, 0);
        }
        true
    }

    fn init_velocity(&self) -> Option<wgpu::RenderPipeline> {
        if self.sample_count != 1 || self.debug_ids {
            return None;
        }
        let module = crate::pipeline_threads::module(&self.device, Some("lawn_blades_sward_velocity.wgsl"), &velocity_wgsl());
        let targets = [Some(wgpu::ColorTargetState {
            format: crate::sky::vel_format(),
            blend: None,
            write_mask: wgpu::ColorWrites::ALL,
        })];
        Some(self.device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("sw-velocity"),
            layout: Some(&self.draw_layout),
            vertex: wgpu::VertexState {
                module: &module,
                entry_point: Some("sward_vel_vs"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            primitive: wgpu::PrimitiveState { topology: wgpu::PrimitiveTopology::TriangleList, cull_mode: None, ..Default::default() },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: DEPTH_FORMAT,
                depth_write_enabled: Some(false),
                depth_compare: Some(wgpu::CompareFunction::GreaterEqual),
                stencil: Default::default(),
                bias: wgpu::DepthBiasState { constant: 4, slope_scale: 1.0, clamp: 0.0 },
            }),
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module: &module,
                entry_point: Some("sward_vel_fs"),
                compilation_options: Default::default(),
                targets: &targets,
            }),
            multiview_mask: None,
            cache: None,
        }))
    }

    /// Inside the `sky-velocity` pass (Rg16Float, read-only city depth): emit screen-space motion
    /// vectors for wind-animated `--turf-sward` mown sward blades.
    pub fn draw_velocity(&self, pass: &mut wgpu::RenderPass<'_>, look: &LookGpu) {
        if !self.active.load(Ordering::Relaxed) || self.sample_count != 1 || self.debug_ids {
            return;
        }
        if let Some(pages) = &self.pages {
            return pages.velocity(pass, look, &self.draw_bg, &self.data_bg);
        }
        let Some(pipe) = self.vel.get_or_init(|| self.init_velocity()).as_ref() else {
            return;
        };
        pass.set_pipeline(pipe);
        pass.set_bind_group(0, &self.draw_bg, &[]);
        look.bind_main(pass);
        pass.set_bind_group(2, &self.data_bg, &[]);
        pass.draw_indirect(&self.args, 0);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pack_rgba(r: u8, g: u8, b: u8, a: u8) -> u32 {
        (r as u32) | ((g as u32) << 8) | ((b as u32) << 16) | ((a as u32) << 24)
    }

    fn make_grid(x0: f32, z0: f32, step: f32, y: f32, col: u32) -> Vec<Vertex> {
        let mut out = Vec::with_capacity(CHUNK_VERTS);
        for z in 0..CHUNK_SIDE {
            for x in 0..CHUNK_SIDE {
                out.push(Vertex { pos: [x0 + x as f32 * step, y, z0 + z as f32 * step], normal: eo_assets::glb::pack_normal(glam::Vec3::Y), color: col });
            }
        }
        out
    }

    fn validate(label: &str, src: &str) {
        use wgpu::naga;
        let module = naga::front::wgsl::parse_str(src).unwrap_or_else(|e| panic!("{label}: {}", e.emit_to_string(src)));
        naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
            .validate(&module)
            .unwrap_or_else(|e| panic!("{label}: {}", e.emit_to_string(src)));
    }

    fn sward_features() -> crate::look::ShaderFeatures {
        crate::look::ShaderFeatures { nature: crate::look::NATURE_ALL, turf_sward: true, ..crate::look::ShaderFeatures::ALL }
    }

    #[test]
    fn sward_shaders_parse_and_validate_on_and_off() {
        validate("sward cull (plain)", &cull_plain_wgsl());
        validate("sward cull (hzb)", &cull_hzb_wgsl());
        crate::look::with_shader_features(sward_features(), || {
            assert!(on());
            validate("sward draw (on)", &draw_wgsl());
            let city = crate::look::city_shader_source_variant_probes(crate::ambient::ShaderLevels::Full, crate::look::ShadowLevels::Full, false);
            assert!(city.contains("fn ts_surface("), "the material is in with the switch");
            assert!(city.contains("ts_lawn_w = lawn * smoothstep("), "lawn keep records the mapped lawn's weight");
            assert!(city.contains("let ts_tint = ts_canopy_tint("), "nt_turf calls the material");
            assert_eq!(city.matches("fn nt_lawn_keep(").count(), 1, "one nt_lawn_keep");
            validate("city (sward on)", &city);
        });
        let off = crate::look::ShaderFeatures { nature: crate::look::NATURE_ALL, turf_sward: false, ..crate::look::ShaderFeatures::ALL };
        crate::look::with_shader_features(off, || {
            assert!(!on());
            assert_eq!(wgsl(), "", "nothing appended while off");
            let city = crate::look::city_shader_source_variant_probes(crate::ambient::ShaderLevels::Full, crate::look::ShadowLevels::Full, false);
            for s in ["fn ts_", "ts_lawn_w", "TsPatch", "TURF_SWARD", "turf_sward"] {
                assert!(!city.contains(s), "off: the city shader carries no {s}");
            }
            assert!(city.contains("    _ = aerial;\n    let lawn = nt_turf_weight(tone).x;\n    return 1.0 - lawn;"), "off: today's nt_lawn_keep");
            assert!(city.contains("let spectral = mix(vec3<f32>(1.0), sun_tint * shade_tint * canopy_tint * wall_lift, w.x);"), "off: today's turf optics");
        });
        // without the turf the switch compiles nothing in
        let no_turf = crate::look::ShaderFeatures { nature: 0, turf_sward: true, ..crate::look::ShaderFeatures::ALL };
        crate::look::with_shader_features(no_turf, || assert!(!on() && wgsl().is_empty()));
    }

    #[test]
    fn ts_surface_validates_from_a_non_terrain_caller() {
        crate::look::with_shader_features(sward_features(), || {
            let city = crate::look::city_shader_source_variant_probes(crate::ambient::ShaderLevels::Full, crate::look::ShadowLevels::Full, false);
            // a kit lawn's fragment (as on the 1:1 base): flat, its own patch, no terrain inputs
            let snippet = "\n@fragment\nfn ts_kit_lawn_test(@location(0) world: vec3<f32>) -> @location(0) vec4<f32> {\n    var s: Surface;\n    s.albedo = vec3<f32>(0.05);\n    s.rough = 0.8;\n    s.metal = 0.0;\n    s.ao = 1.0;\n    s.n = vec3<f32>(0.0, 1.0, 0.0);\n    s.alpha = 1.0;\n    s.env = 0;\n    let p = TsPatch(TS_PRESET_RESIDENTIAL_LAWN, 0.3, 0.4);\n    ts_surface(&s, world, s.n, dpdx(world), dpdy(world), p);\n    let f = ts_field(world.xz, p);\n    let c = ts_canopy_light(s.albedo, s.n, vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(0.3, 0.9, 0.3), 0.8, p);\n    return vec4<f32>(s.albedo * c.sky + c.trans + vec3<f32>(f.cure), 1.0);\n}\n";
            validate("ts_surface from a kit surface", &format!("{city}{snippet}"));
        });
    }

    #[test]
    fn presets_parse_with_every_field_and_source() {
        let ps = presets();
        let names: Vec<&str> = ps.iter().map(|p| p.name.as_str()).collect();
        for want in ["irrigated-park", "residential-lawn", "dry-verge"] {
            assert!(names.contains(&want), "preset {want}");
        }
        assert_eq!(preset_id("irrigated-park"), Some(0), "the terrain's preset is id 0");
        for p in ps {
            assert_eq!(p.values.len(), PRESET_FIELDS.len());
            for (k, src) in PRESET_FIELDS.iter().zip(&p.sources) {
                assert!(!src.is_empty(), "{} {k}: a source", p.name);
                let lower = src.to_lowercase();
                for place in ["dolores", "golden gate park", "alamo", "lawton", "conservatory"] {
                    // a place may be cited as a photo's source, never be a preset's name
                    assert!(!p.name.contains(place), "{}: named by kind, not place ({lower})", p.name);
                }
            }
            assert!(p.get("near_density_per_m2") * CLUMP_PITCH_M * CLUMP_PITCH_M <= MAX_BLADES + 0.5);
            let g = p.colour("green");
            assert!(g[1] > g[0] && g[1] > g[2], "{}: green is green", p.name);
        }
        assert!(parse_presets(r#"{"presets":[{"name":"x","mown_height_m":{"value":0.05}}]}"#).is_err(), "a missing field or source fails");
        let src = presets_wgsl();
        assert!(src.contains("const TS_PRESET_DRY_VERGE: u32 = 2u;"));
    }

    #[test]
    fn mask_follows_tended_lawn_at() {
        use eo_landmarks::plaza::Area;
        let area = |id: &str, kind: &str, poly: Vec<[f64; 2]>| Area { id: id.into(), kind: kind.into(), ground: String::new(), surface: String::new(), polygon: poly, holes: vec![] };
        // a mapped lawn (landuse=grass) on the west half, a meadow on the east half
        let lawn = area("osm-green-l1", "grass", vec![[0.0, 0.0], [150.0, 0.0], [150.0, 320.0], [0.0, 320.0]]);
        let meadow = area("osm-green-m1", "meadow", vec![[170.0, 0.0], [320.0, 0.0], [320.0, 320.0], [170.0, 320.0]]);
        let cover = eo_landmarks::ground_cover::GroundCover::new(&[lawn, meadow], &[], &[]);
        assert!(cover.tended_lawn_at(50.0, 50.0) && !cover.tended_lawn_at(250.0, 50.0));
        let verts = make_grid(0.0, 0.0, 10.0, 30.0, pack_rgba(84, 120, 62, 255));
        let tile = GpuObject::new(ObjectKind::Terrain, [0.0, 30.0, 0.0], [320.0, 30.0, 320.0], 0, 0, 0);
        let data = LawnBladesData::build_with(&[tile], &verts, &[], true, Some(&cover)).expect("sward data");
        let store = SwardStore::from_data(data, 4);
        assert!(store.site(50.0, 50.0).is_some(), "blades on the mapped lawn");
        assert!(store.site(250.0, 50.0).is_none(), "none on the meadow");
        // chunks: the meadow's column of 80 m chunks is not built
        assert!(store.data.chunk_count < 16, "only chunks with mapped lawn: {}", store.data.chunk_count);
    }

    #[test]
    fn lod_rank_conserves_coverage() {
        // blades kept x width^2 per clump (the cull's rule) stays the near clump's, until the pixel floor
        let w0 = 0.0038f32;
        let near = MAX_BLADES * w0;
        for d in [3.0f32, 5.0, 8.0, 12.0, 16.0, 20.0] {
            let keep = if d > FULL_M { (FULL_M / d).powf(1.6) } else { 1.0 };
            let width = w0 / keep.max(0.04).sqrt();
            let cover = MAX_BLADES * keep * width * width.max(0.0) / w0;
            assert!((cover / near - 1.0).abs() < 1e-3 || keep < 0.04, "coverage at {d} m: {cover} vs {near}");
            // the count never rises with distance, the width never falls
            let keep2 = if d + 1.0 > FULL_M { (FULL_M / (d + 1.0)).powf(1.6) } else { 1.0 };
            assert!(keep2 <= keep && w0 / keep2.max(0.04).sqrt() >= width);
        }
        // within reach of the target densities (brief: 2,000-3,000 /m2 near, 300-600 to 20 m)
        let dens = |d: f32| 2500.0 * if d > FULL_M { (FULL_M / d).powf(1.6) } else { 1.0 };
        assert!(dens(4.0) >= 2000.0 && dens(10.0) <= 800.0 && dens(16.0) >= 250.0);
    }

    #[test]
    fn nanite_grass_streamed_presets_reuse_a_single_slot_without_stale_roots() {
        let grass = pack_rgba(84, 120, 62, 255);
        let mut verts = make_grid(0.0, 0.0, 10.0, 20.0, grass);
        let offset = verts.len() as i32;
        verts.extend(make_grid(640.0, 0.0, 10.0, 20.0, pack_rgba(150, 150, 148, 255)));
        let objects = [
            GpuObject::new(ObjectKind::Terrain, [0.0, 20.0, 0.0], [320.0, 20.0, 320.0], 0, 0, 0),
            GpuObject::new(ObjectKind::Terrain, [640.0, 20.0, 0.0], [960.0, 20.0, 320.0], 0, 0, offset),
        ];
        let data = LawnBladesData::build_with(&objects, &verts, &[], true, None).unwrap();
        let mut s = SwardStore::from_data(data, 1);
        let count = presets().len();
        assert!(count >= 3);
        for i in 0..count * 3 {
            let preset = (i % count) as u32;
            let x = if i % 2 == 0 { 700.0 } else { 780.0 };
            let y = 20.0 + 0.1 * i as f32;
            let patch = LawnPatch {
                outline: vec![[x,y,100.0], [x+6.0,y,100.0], [x+6.0,y,106.0], [x,y,106.0]],
                preset, wear: 0.25,
            };
            s.upsert_lawn_patches(i as u64, &[patch]);
            let (slot, ..) = s.slot_at(x+3.0,103.0).expect("loaded root");
            assert_eq!(s.slot_info[slot as usize], slot_word(preset,false,0.25));
            assert!((s.site(x+3.0,103.0).unwrap().1-y).abs() < 0.001);
            assert!(s.slots_used() <= s.capacity());
            s.remove_lawn_patches(i as u64);
            assert!(s.site(x+3.0,103.0).is_none(), "previous owner survived eviction");
            assert!(s.site(50.0,50.0).is_some(), "terrain roots were lost");
        }
    }

    #[test]
    fn lawn_patch_grows_inside_its_outline_with_a_worn_edge() {
        // a terrain with no mapped lawn at all near the patch: an empty 1.25x store
        let grass = pack_rgba(84, 120, 62, 255);
        let mut verts = make_grid(0.0, 0.0, 10.0, 20.0, grass);
        let mut objs = vec![GpuObject::new(ObjectKind::Terrain, [0.0, 20.0, 0.0], [320.0, 20.0, 320.0], 0, 0, 0)];
        // a second, far tile of paving tone (no lawn): the patch lands there
        let pave = pack_rgba(150, 150, 148, 255);
        let b = verts.len() as i32;
        verts.extend(make_grid(640.0, 0.0, 10.0, 20.0, pave));
        objs.push(GpuObject::new(ObjectKind::Terrain, [640.0, 20.0, 0.0], [960.0, 20.0, 320.0], 0, 0, b));
        let data = LawnBladesData::build_with(&objs, &verts, &[], true, None).expect("data");
        let mut store = SwardStore::from_data(data, 8);
        assert!(store.site(700.0, 100.0).is_none(), "no lawn there before the patch");
        let patch = LawnPatch { outline: vec![[700.0, 20.3, 100.0], [706.0, 20.3, 100.0], [706.0, 20.3, 104.0], [700.0, 20.3, 104.0]], preset: preset_id("residential-lawn").unwrap(), wear: 0.2 };
        store.upsert_lawn_patches(7, std::slice::from_ref(&patch));
        let (edge_mid, y) = store.site(703.0, 102.0).expect("blades inside the outline");
        assert!((y - 20.3).abs() < 1e-3, "blades grow from the patch's plane, not the ground: {y}");
        assert!(edge_mid > 1.5, "the middle is past the worn band: {edge_mid}");
        let (edge_near, _) = store.site(700.2, 102.0).expect("blades at the edge");
        assert!(edge_near < 0.6, "the worn band at the outline: {edge_near}");
        assert!(store.site(699.0, 102.0).is_none() && store.site(707.0, 102.0).is_none() && store.site(703.0, 105.0).is_none(), "none outside");
        // incremental: removed with its key
        store.upsert_lawn_patches(7, std::slice::from_ref(&patch));
        store.remove_lawn_patches(7);
        assert!(store.site(703.0, 102.0).is_none(), "gone with its key");
        assert!(store.site(50.0, 50.0).is_some(), "the terrain's lawn kept");
    }

    #[test]
    fn sward_build_works_at_both_grid_steps() {
        let grass = pack_rgba(84, 120, 62, 255);
        for (step, chunk) in [(8.0f32, 64.0f32), (10.0, 80.0)] {
            let mut verts = make_grid(0.0, 0.0, step, 25.0, grass);
            let tile = GpuObject::new(ObjectKind::Terrain, [0.0, 25.0, 0.0], [step * 32.0, 25.0, step * 32.0], 0, 0, 0);
            let pb = verts.len() as i32;
            verts.extend(make_grid(0.0, 0.0, step / 4.0, 25.5, grass));
            let patch = GpuObject::new(ObjectKind::Terrain, [0.0, 25.5, 0.0], [step * 8.0, 25.5, step * 8.0], 0, 0, pb);
            let data = LawnBladesData::build_with(&[tile, patch], &verts, &[], true, None).expect("data");
            assert!((data.chunk_m - chunk).abs() < 1e-3 && (data.step_m - step / 4.0).abs() < 1e-3, "{step}: {} / {}", data.chunk_m, data.step_m);
            let store = SwardStore::from_data(data, 2);
            let (_, y) = store.site(chunk * 0.5, chunk * 0.5).expect("blades");
            assert!((y - 25.5).abs() < 1e-3, "the relief patch's height: {y}");
        }
    }

    #[test]
    fn lawn_mix_and_kinds_flags_default_off_and_validate_both_states() {
        assert!(!lawn_mix_enabled(), "lawn_mix defaults off on medium");
        assert!(!lawn_kinds_enabled(), "lawn_kinds defaults off on medium");
        assert_eq!(lawn_mix_last_given::<&str>(&[]), None);
        assert_eq!(lawn_mix_last_given(&["--lawn-mix", "--no-lawn-mix"]), Some(false));
        assert_eq!(lawn_mix_last_given(&["--no-lawn-mix", "--lawn-mix"]), Some(true));
        assert_eq!(lawn_kinds_last_given::<&str>(&[]), None);
        assert_eq!(lawn_kinds_last_given(&["--lawn-kinds", "--no-lawn-kinds"]), Some(false));
        assert_eq!(lawn_kinds_last_given(&["--no-lawn-kinds", "--lawn-kinds"]), Some(true));

        for (mix, kinds) in [(false, false), (true, false), (false, true), (true, true)] {
            with_lawn_mix(mix, || {
                with_lawn_kinds(kinds, || {
                    assert_eq!(lawn_mix_enabled(), mix);
                    assert_eq!(lawn_kinds_enabled(), kinds);
                    validate(&format!("sward cull plain mix={mix} kinds={kinds}"), &cull_plain_wgsl());
                    validate(&format!("sward cull hzb mix={mix} kinds={kinds}"), &cull_hzb_wgsl());
                    crate::look::with_shader_features(sward_features(), || {
                        let sward_draw = draw_wgsl();
                        validate(&format!("sward draw mix={mix} kinds={kinds}"), &sward_draw);
                        // Also validate the city shader and standard lawn_blades_draw with LB_LAWN_MIX / LB_LAWN_KINDS flipped on.
                        let mut city = crate::look::city_shader_source_variant_probes(crate::ambient::ShaderLevels::Full, crate::look::ShadowLevels::Full, false);
                        let mut lb_draw = super::super::draw_wgsl();
                        if mix {
                            city = city.replace("const LB_LAWN_MIX: bool = false;", "const LB_LAWN_MIX: bool = true;");
                            lb_draw = lb_draw.replace("const LB_LAWN_MIX: bool = false;", "const LB_LAWN_MIX: bool = true;");
                        }
                        if kinds {
                            city = city.replace("const LB_LAWN_KINDS: bool = false;", "const LB_LAWN_KINDS: bool = true;");
                            lb_draw = lb_draw.replace("const LB_LAWN_KINDS: bool = false;", "const LB_LAWN_KINDS: bool = true;");
                        }
                        validate(&format!("city mix={mix} kinds={kinds}"), &city);
                        validate(&format!("lawn_blades_draw mix={mix} kinds={kinds}"), &lb_draw);
                    });
                });
            });
        }
    }

    #[test]
    fn lawn_photoreal_flag_defaults_off_and_validates_both_states() {
        assert!(!lawn_photoreal_enabled(), "lawn_photoreal defaults off on medium");
        assert_eq!(lawn_photoreal_last_given::<&str>(&[]), None);
        assert_eq!(lawn_photoreal_last_given(&["--lawn-photoreal", "--no-lawn-photoreal"]), Some(false));
        assert_eq!(lawn_photoreal_last_given(&["--no-lawn-photoreal", "--lawn-photoreal"]), Some(true));

        for (mix, kinds, photoreal) in [(false, false, true), (true, true, true), (true, true, false)] {
            with_lawn_mix(mix, || {
                with_lawn_kinds(kinds, || {
                    with_lawn_photoreal(photoreal, || {
                        assert_eq!(lawn_photoreal_enabled(), photoreal);
                        validate(&format!("sward cull plain mix={mix} kinds={kinds} photoreal={photoreal}"), &cull_plain_wgsl());
                        validate(&format!("sward cull hzb mix={mix} kinds={kinds} photoreal={photoreal}"), &cull_hzb_wgsl());
                        crate::look::with_shader_features(sward_features(), || {
                            let sward_draw = draw_wgsl();
                            validate(&format!("sward draw mix={mix} kinds={kinds} photoreal={photoreal}"), &sward_draw);
                            let mut city = crate::look::city_shader_source_variant_probes(crate::ambient::ShaderLevels::Full, crate::look::ShadowLevels::Full, false);
                            let mut lb_draw = super::super::draw_wgsl();
                            if mix {
                                city = city.replace("const LB_LAWN_MIX: bool = false;", "const LB_LAWN_MIX: bool = true;");
                                lb_draw = lb_draw.replace("const LB_LAWN_MIX: bool = false;", "const LB_LAWN_MIX: bool = true;");
                            }
                            if kinds {
                                city = city.replace("const LB_LAWN_KINDS: bool = false;", "const LB_LAWN_KINDS: bool = true;");
                                lb_draw = lb_draw.replace("const LB_LAWN_KINDS: bool = false;", "const LB_LAWN_KINDS: bool = true;");
                            }
                            if photoreal {
                                city = city.replace("const LB_LAWN_PHOTOREAL: bool = false;", "const LB_LAWN_PHOTOREAL: bool = true;");
                                lb_draw = lb_draw.replace("const LB_LAWN_PHOTOREAL: bool = false;", "const LB_LAWN_PHOTOREAL: bool = true;");
                            }
                            validate(&format!("city mix={mix} kinds={kinds} photoreal={photoreal}"), &city);
                            validate(&format!("lawn_blades_draw mix={mix} kinds={kinds} photoreal={photoreal}"), &lb_draw);
                            validate(&format!("lawn_blades_cull plain mix={mix} kinds={kinds} photoreal={photoreal}"), &super::super::cull_plain_wgsl());
                            validate(&format!("lawn_blades_cull hzb mix={mix} kinds={kinds} photoreal={photoreal}"), &super::super::cull_hzb_wgsl());
                        });
                    });
                });
            });
        }
    }

    #[test]
    fn sward_velocity_shader_validates_across_feature_variants() {
        let validate_msl = |label: &str, src: &str| {
            let module = wgpu::naga::front::wgsl::parse_str(src)
                .unwrap_or_else(|e| panic!("{label}: {}", e.emit_to_string(src)));
            let info = wgpu::naga::valid::Validator::new(
                wgpu::naga::valid::ValidationFlags::all(),
                wgpu::naga::valid::Capabilities::all(),
            )
            .validate(&module)
            .unwrap_or_else(|e| panic!("{label}: {e:?}"));
            let mut found_clump = false;
            for (_, ty) in module.types.iter() {
                if ty.name.as_deref() == Some("SwClump") {
                    if let wgpu::naga::TypeInner::Struct { span, .. } = ty.inner {
                        assert_eq!(span, 48, "{label}: SwClump stride mismatch");
                        found_clump = true;
                    }
                }
            }
            assert!(found_clump, "{label}: SwClump struct not found");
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

        for natural_grass in [false, true] {
            let mut sf = sward_features();
            sf.natural_grass = natural_grass;
            crate::look::with_shader_features(sf, || {
                for (mix, kinds, photoreal) in [(false, false, false), (true, true, false), (true, true, true)] {
                    with_lawn_mix(mix, || {
                        with_lawn_kinds(kinds, || {
                            with_lawn_photoreal(photoreal, || {
                                let src = velocity_wgsl();
                                assert!(!src.contains("fn look_light(") && !src.contains("fn ts_preset("), "sward velocity must stay lightweight");
                                assert!(!src.contains("// sf:"), "stray sf marker");
                                assert!(src.contains("fn sward_vel_vs(") && src.contains("fn sward_vel_fs("));
                                assert!(!src.contains("discard;"), "sward velocity FS must stay discard-free");
                                validate_msl(&format!("sward_vel nat={natural_grass} mix={mix} kinds={kinds} pr={photoreal}"), &src);
                            });
                        });
                    });
                }
            });
        }
    }

    #[test]
    fn sward_wind_velocity_math_sanity() {
        let sw_wind = |t: f32, ws: f32, sway: f32| -> glam::Vec2 {
            let p = glam::Vec2::new(42.0, -19.0);
            let wd = glam::Vec2::new(0.94, 0.34);
            let perp = glam::Vec2::new(-wd.y, wd.x);
            let phase = 1.73f32;
            let adv = p.dot(wd) * 0.042;
            let cross_p = p.dot(perp) * 0.029;
            let wave_spd = 1.15 + 2.35 * ws;
            let squall = 0.5 + 0.5 * (adv * 0.45 - t * (0.42 + 0.65 * ws) + cross_p * 0.7).sin();
            let g1 = (adv - t * wave_spd + phase * 0.35).sin();
            let g2 = (adv * 1.75 - t * (wave_spd * 1.95) + phase * 1.15).sin();
            let along = (0.30 + 0.58 * squall) * (0.55 * ws) + (g1 * 0.62 + g2 * 0.34) * (0.55 + 0.55 * squall);
            let across = ((t * (1.05 + 1.45 * ws) + phase * 1.7).sin() * 0.36) * (0.35 + 0.65 * ws);
            (wd * along + perp * across) * sway
        };
        let dt = 1.0 / 60.0f32;
        for (ws, sway) in [(0.0, 0.012), (0.5, 0.021), (1.0, 0.030)] {
            let cur = sw_wind(8.4, ws, sway);
            assert_eq!(cur - sw_wind(8.4, ws, sway), glam::Vec2::ZERO, "zero dt => zero delta");
            let prev = sw_wind(8.4 - dt, ws, sway);
            let delta = cur - prev;
            assert!(delta.is_finite(), "delta must be finite");
            let mag = delta.length();
            assert!(mag > 1e-6 && mag < 0.05, "ws={ws}: unexpected 60Hz sward wind delta {mag}");
        }
    }
}
