//! the sky, the weather, the night and the camera finish on the GPU.
//!
//! The pure models live in `eo-sky` (weather schedule and ground water,
//! cloud decks and their coverage sheet, the moon, the practical clock,
//! exposure, photometric references, lamp records). This module owns the
//! passes and the resources, all on the GPU-driven path (no per-object or
//! per-light CPU work per frame):
//!
//! 1. **Lights** (compute, before the city pass): the street lamps near the
//!    camera and two low beams per lit vehicle (read straight from the agent
//!    instances) appended into one frame list, then assigned to a 16 x 9 x 24
//!    froxel grid that the city shader loops over (`sky_lights.wgsl`).
//! 2. In the **city pass** (`sky_light.wgsl`, group 1 of the look): cloud
//!    shadows on the key, the clustered lights, wet ground with puddles and
//!    rain rings, the screen-space reflection of the previous frame on glossy
//!    ground.
//! 3. **FX** (render, after the occlusion pass): the luminaires and rain
//!    streaks into the HDR scene; the moving agents' velocity.
//! 4. **Volume** (compute, half resolution): sun shafts in the haze, the
//!    marine layer, the low cloud deck (marched) and the high deck.
//! 5. **Resolve** (render): the volume composited by depth, temporal
//!    anti-aliasing with motion vectors, into the history the post reads.
//! 6. **Bloom** (compute): bright pass and a five-level pyramid.
//!
//! Every stage has a switch (`SkyOptions`), and the default must hold the
//! frame budget.

use crate::camera::Camera;
use bytemuck::{Pod, Zeroable};
use eo_sky::lights::{LampKind, LampLight};
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use wgpu::util::DeviceExt;
/// (`--no-headlamp-stray`) the low beams' stray light over their cut-off (sky_light.wgsl `sky_head_glare`).
pub use crate::sky_reflect::{headlamp_stray, set_headlamp_stray};

/// Timestamp slots (after the renderer's 22).
/// (after the water slice's 18-21)
pub const Q_SKY_LIGHTS: u32 = 22;
pub const Q_SKY_FX: u32 = 24;
pub const Q_SKY_VOLUME: u32 = 26;
pub const Q_SKY_RESOLVE: u32 = 28;
pub const Q_SKY_BLOOM: u32 = 30;
/// The cloud-shadow map's pass (and the noise bake on the first frame).
pub const Q_CLOUD_SHADOW: u32 = 32;

pub(crate) mod glass_history;
mod lamp_pools;
mod room_lights;
#[cfg(test)]
mod district_test;
#[cfg(test)]
mod pool_handoff;
#[cfg(test)]
mod post_mrt_test; // (`--post-mrt`)

pub const LAMP_CAP: u32 = 65_536;

// The first eight words include the indirect sprite draw. Only the
// source-lighting gather with lamp ownership (`--lamp-ownership`;
// `look::ShaderFeatures::lamp_ownership_active`) appends a bit per static
// light, cleared together with the counts before each dispatch, even if
// gathering is disabled. The bits follow everything below.
// Eight count words, the two lists' reaches and their distance bins (sky_lights.wgsl `LT_STABLE`).
pub(crate) const LIGHT_COUNTER_BYTES: u64 = 4 * (8 + 2 + 2 * 64);
pub(crate) const fn light_counter_bytes(lamp_ownership: bool) -> u64 {
    LIGHT_COUNTER_BYTES + if lamp_ownership { (LAMP_CAP / 8) as u64 } else { 0 }
}

/// (`--far-street-light`, on unless `--no-far-street-light`) past the frame's lamp
/// lights' reach a street is lit from a map of every placed lamp's pool on the
/// ground (`bake_lamp_map`): lux every `LAMP_MAP_TEXEL_M` over a square of
/// `LAMP_MAP_SIZE` texels from `LAMP_MAP_ORIGIN_M` (x and z), read by draw.wgsl
/// where the clustered lights stop (look_light.wgsl `LK_LAMP_MAP_*`, `lk_far_street_light`).
pub const LAMP_MAP_SIZE: u32 = 3072;
pub const LAMP_MAP_TEXEL_M: f32 = 8.0;
pub const LAMP_MAP_ORIGIN_M: f32 = -12_288.0;

pub fn far_street_light_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| !std::env::args().any(|a| a == "--no-far-street-light"))
}

/// The city's skyglow level `glow` by its lamps (NOGLOW.md): under `--true-sources` none
/// without them.
fn city_glow_of(glow: f64, lamps: bool, true_sources: bool) -> f64 {
    if true_sources && !lamps { 0.0 } else { glow }
}

/// A lamp face's light this hour over its light by day: its emission is written in the daylight's
/// units, and its lamp shines in the emitters' own once they are on (draw.wgsl `shade`, F_TRUE_NITS).
fn lamp_face_gain(lamp_k: f64, lamps_on: f64, nightness: f64) -> f32 {
    (lamp_k * eo_look::phys::lux_per_unit()).max(1.0).powf(lamps_on.max(nightness).clamp(0.0, 1.0)) as f32
}

// The static map has one population-wide twilight schedule. Individual
// switching thresholds are evaluated only by the live lamp shaders.
fn lamp_map_spare(lamp_k: f64, lamps_on: f64, led: bool, deck_sun: bool) -> [f32; 4] {
    let c = if led { let l = led_params().0; [l[0] as f64, l[1] as f64, l[2] as f64] } else { eo_sky::lights::street_lamp_color() };
    let c = crate::natural_sky::balanced(c, crate::natural_sky::lamp_gains());
    let k = lamp_k * lamps_on;
    let on = far_street_light_enabled() && k > 0.0;
    let w_flag = match (on, deck_sun) {
        (false, false) => 0.0,
        (true, false) => 1.0,
        (false, true) => -1.0,
        (true, true) => 2.0,
    };
    [(c[0] * k) as f32, (c[1] * k) as f32, (c[2] * k) as f32, w_flag]
}

// Same f32 world position and wrapping hash as lu_seed_at in the
// fallback gather and the distant lamp sprites. Props use post feet.
fn fallback_lamp_seed(pos: [f64; 3]) -> u32 {
    use eo_sky::lamp_units::hash;
    let x = (pos[0] as f32).to_bits();
    let z = (pos[2] as f32).to_bits();
    hash(x ^ hash(z.wrapping_add(1_759_714_724))) | 1
}

fn powered_lamp(l: &LampLight) -> bool {
    let positive = |x: f64| (x as f32).is_finite() && x as f32 > 0.;
    positive(l.candela) && positive(l.range) && l.color.iter().all(|&c| (c as f32).is_finite())
        && l.color.into_iter().any(positive)
}

// Static R is the nominal pool. Only builds where the live unit
// switch is available need G, the same footprint with unit failures
// and individual full-night output. Both share skyu.spare at dusk.
#[derive(Clone, Copy)]
struct LampMapLayout {
    side: u32,
    unit_channel: bool,
    /// (`--far-lamp-light`) four channels: blue the lux times the lamps' foot height.
    surfaces: bool,
}

impl LampMapLayout {
    fn new(enabled: bool, source_lighting: bool, lamp_units: bool) -> Self {
        Self {
            side: if enabled { LAMP_MAP_SIZE } else { 1 },
            unit_channel: enabled && source_lighting && lamp_units,
            surfaces: enabled && crate::far_wear::far_lamp_light(),
        }
    }

    fn format(self) -> wgpu::TextureFormat {
        if self.surfaces {
            wgpu::TextureFormat::Rgba16Float
        } else if self.unit_channel {
            wgpu::TextureFormat::Rg16Float
        } else {
            wgpu::TextureFormat::R16Float
        }
    }

    fn channels(self) -> u32 {
        if self.surfaces { 4 } else if self.unit_channel { 2 } else { 1 }
    }

    fn row_bytes(self) -> u32 {
        self.side * self.channels() * 2
    }

    fn bytes(self) -> u64 {
        u64::from(self.side) * u64::from(self.row_bytes())
    }
}

/// Each lamp's illuminance on the ground (lux) summed into the map: its
/// batwing (sky_light.wgsl's street head, `eo_sky::lights::street_lamp_lux`'s
/// shape) from its head's height (`candela / LAMP_POOL_PEAK_LUX`, the pool's
/// nadir the RP-8 peak), inverse square, the ground's cosine, out to the cobra
/// head's reach (`RANGE_MOUNTING_HEIGHTS`) under the shader's window.
pub fn bake_lamp_map(lamps: &[LampLight]) -> Vec<f32> {
    bake_lamp_map_for(lamps, false, LampMapLayout::new(true, false, false))
}

fn bake_lamp_map_for(lamps: &[LampLight], source_lighting: bool, layout: LampMapLayout) -> Vec<f32> {
    lamp_pools::bake(lamps, source_lighting, layout)
}
pub const FRAME_LIGHT_CAP: u32 = 1024;
/// Luminaires drawn a frame (near and far; sky_lights.wgsl LT_SPRITE_CAP).
pub const SPRITE_CAP: u32 = 32_768;
pub const CLUSTERS: [u32; 3] = [16, 9, 24];
pub const CLUSTER_CAP: u32 = 64;
/// (`--look cinematic`, stage L3) The streak lights a frame (sky_streaks.wgsl
/// `LT_STREAK_CAP`, sky_light.wgsl `SKY_STREAK_CAP`): their list's words
/// (count + indices) follow the clusters' only with SF_CINEMATIC compiled in.
/// Raised from 32 -> 48 so streetlamps, storefronts, colored neon signs, and
/// vehicle lamps all cast wet-asphalt reflection trails concurrently.
pub const STREAK_CAP: u32 = 48;
/// (`--neon-lights`) Frame light kind for glowing storefront neon/sign lights (`shop_lights::NEON_LIGHT_KIND`).
pub const NEON_LIGHT_KIND: u32 = crate::shop_lights::NEON_LIGHT_KIND;
/// sky_common.wgsl `SKY_SPRITES`.
const SKY_SPRITES_BIT: u32 = 1 << 12;
/// (`--weather damp`, stage L3) sky_common.wgsl `SKY_DAMP`.
pub const SKY_DAMP_BIT: u32 = 1 << 18;
/// (`--wet-surfaces`) the wet surfaces' runtime bit (sky_light.wgsl `SKY_WET_SURFACES`).
pub const SKY_WET_SURFACES_BIT: u32 = 1 << 23;
/// (`--screen-reflect`) the reflection's runtime bit (sky_light.wgsl `SKY_SCREEN_REFLECT`).
pub const SKY_SCREEN_REFLECT_BIT: u32 = 1 << 24;
/// (`--wet-relief`) the relief's water's runtime bit (sky_light.wgsl `SKY_WET_RELIEF`).
pub const SKY_WET_RELIEF_BIT: u32 = 1 << 22;
/// (`--night-photometry`) sky_lights.wgsl `LT_NIGHT_PHOTOMETRY_BIT`: the gather
/// marks each street luminaire's intensity toward the eye on its sprite.
pub const SKY_NIGHT_PHOTOMETRY_BIT: u32 = 1 << 25; // (1 << 24 is `--screen-reflect`'s, the reflect track)

/// (`--night-photometry`) the light gather's constants (sky_lights.wgsl): the
/// feature compiled in or out (`look::ShaderFeatures::night_photometry`) and its sky flag.
pub fn night_photometry_wgsl() -> String {
    format!(
        "\n// generated by sky.rs night_photometry_wgsl\nconst LT_NIGHT_PHOTOMETRY: bool = {};\nconst LT_NIGHT_PHOTOMETRY_BIT: u32 = {SKY_NIGHT_PHOTOMETRY_BIT}u;\n",
        crate::look::shader_features().night_photometry
    )
}
/// (`--lamp-bounce`) sky_lights.wgsl `LT_LAMP_BOUNCE_BIT`: the gather adds
/// each street lamp's pool as an upward Lambertian light (eo-sky `lamp_bounce`).
pub const SKY_LAMP_BOUNCE_BIT: u32 = 1 << 26;
/// (`--lamp-bounce`) the bounce light's kind in the frame list (after the
/// shop windows' `shop_lights::SHOP_LIGHT_KIND`; sky_light.wgsl shades kinds
/// from 3 as a spot of their cone, and from 4 widens the lobe by `size`).
pub const BOUNCE_LIGHT_KIND: u32 = 5;
/// (`--signal-spill`) a signal lens's light's kind in the frame list (after the
/// bounce's): its surfaces' and haze's shape the signal's lobe (eo-sky
/// `lights::SIGNAL_LOBE`), ranked with the shop windows (after the lamps).
pub const SIGNAL_LIGHT_KIND: u32 = 6;
/// (`--rear-lamps`) a rear lamp's light's kind (eo-sky `lights::REAR_LOBE`), ranked as the signals'.
pub const REAR_LIGHT_KIND: u32 = 7;
/// (`--signal-spill`, `--rear-lamps`) the two kinds for the modules that rank or shade them.
pub fn night_kinds_wgsl() -> String {
    format!("\n// generated by sky.rs night_kinds_wgsl\nconst NT_SIGNAL_KIND: u32 = {SIGNAL_LIGHT_KIND}u;\nconst NT_REAR_KIND: u32 = {REAR_LIGHT_KIND}u;\nconst NT_SIGNAL_BIT: u32 = {SKY_SIGNAL_SPILL_BIT}u;\n")
}
/// (`--urban-sky`) look_sky.wgsl's stars by the city sky's limiting magnitude.
pub const SKY_URBAN_SKY_BIT: u32 = 1 << 27;
/// (`--lamp-bounce`) the pools' bounce is drawn for lamps within these
/// distances of the eye (m), faded out between them: past them the rig's
/// unlit fill stands for the street's inter-reflection, and no far cluster
/// (which holds many lamps) drops a pool its neighbour keeps.
pub const BOUNCE_NEAR_M: f32 = 40.0;
pub const BOUNCE_FAR_M: f32 = 80.0;

/// (`--lamp-bounce`) the light gather's and the light shadows' constants:
/// the feature compiled in or out (`look::ShaderFeatures::lamp_bounce`), its
/// sky flag, the bounce's kind and eo-sky's model (`lamp_bounce::wgsl`).
pub fn lamp_bounce_wgsl() -> String {
    format!(
        "\n// generated by sky.rs lamp_bounce_wgsl\nconst LT_LAMP_BOUNCE: bool = {};\nconst LT_LAMP_BOUNCE_BIT: u32 = {SKY_LAMP_BOUNCE_BIT}u;\nconst LT_BOUNCE_KIND: u32 = {BOUNCE_LIGHT_KIND}u;\nconst LT_BOUNCE_NEAR_M: f32 = {BOUNCE_NEAR_M:?};\nconst LT_BOUNCE_FAR_M: f32 = {BOUNCE_FAR_M:?};\n{}",
        crate::look::shader_features().lamp_bounce,
        eo_sky::lamp_bounce::wgsl()
    )
}
/// (`--urban-sky`) the star field's constants (look_sky.wgsl `sky_stars_urban`):
/// its sky flag and eo-sky's model (`urban_sky::wgsl`).
pub fn urban_sky_wgsl() -> String {
    format!("\n// generated by sky.rs urban_sky_wgsl\nconst SKY_URBAN_SKY: u32 = {SKY_URBAN_SKY_BIT}u;\n{}", eo_sky::urban_sky::wgsl())
}
/// (`--night-sky`) night_sky.wgsl for the passes that draw the sky and declare `skyu` (the dome,
/// the probes' sky, the volume); nothing without the switch, so their text is unchanged.
pub(crate) fn night_sky_wgsl() -> String {
    if crate::look::shader_features().night_sky {
        format!("\n{}", crate::look::sf_select(crate::wgsl!("night_sky.wgsl")))
    } else {
        String::new()
    }
}
/// The uniform's last field in sky_common.wgsl, after which `night_sky_common` declares the
/// switch's two (`SkyUniform::glow_c`, `glow_l`).
pub(crate) const NIGHT_SKY_STRUCT_ANCHOR: &str = "    atmo_g: vec4<f32>,\n};";
/// (`--night-sky`) sky_common.wgsl with the uniform's `glow_c`, `glow_l` (the Rust struct always
/// carries them: every buffer is `size_of::<SkyUniform>`, and WGSL may bind a smaller struct);
/// the text as it is without the switch. sky_common.wgsl itself is not edited: about seventeen
/// passes include it raw.
pub(crate) fn night_sky_common(src: &str) -> std::borrow::Cow<'_, str> {
    if crate::look::shader_features().night_sky && src.contains(NIGHT_SKY_STRUCT_ANCHOR) {
        std::borrow::Cow::Owned(src.replacen(NIGHT_SKY_STRUCT_ANCHOR, "    atmo_g: vec4<f32>,\n    // (`--night-sky`) the city's glow (sky.rs `SkyUniform::glow_c`, `glow_l`)\n    glow_c: vec4<f32>,\n    glow_l: vec4<f32>,\n};", 1))
    } else {
        std::borrow::Cow::Borrowed(src)
    }
}
/// (`--dynamic-res`) sky_common.wgsl with the uniform's `drs: vec4<f32>` (`[cur_rw, cur_rh,
/// prev_rw, prev_rh]` at the tail of `SkyUniform`, after `glow_l`). Idempotent, and returns
/// `Cow::Borrowed(src)` when `ShaderFeatures::drs` is false so `medium` stays byte-identical.
pub(crate) fn drs_sky_common(src: &str) -> std::borrow::Cow<'_, str> {
    if !crate::look::shader_features().drs || src.contains("    drs: vec4<f32>,") {
        return std::borrow::Cow::Borrowed(src);
    }
    const NIGHT_TAIL: &str = "    glow_l: vec4<f32>,\n};";
    if src.contains(NIGHT_TAIL) {
        std::borrow::Cow::Owned(src.replacen(
            NIGHT_TAIL,
            "    glow_l: vec4<f32>,\n    // (`--dynamic-res`) active scene sub-rect: cur_rw, cur_rh, prev_rw, prev_rh\n    drs: vec4<f32>,\n};",
            1,
        ))
    } else if src.contains(NIGHT_SKY_STRUCT_ANCHOR) {
        std::borrow::Cow::Owned(src.replacen(
            NIGHT_SKY_STRUCT_ANCHOR,
            "    atmo_g: vec4<f32>,\n    glow_c: vec4<f32>,\n    glow_l: vec4<f32>,\n    // (`--dynamic-res`) active scene sub-rect: cur_rw, cur_rh, prev_rw, prev_rh\n    drs: vec4<f32>,\n};",
            1,
        ))
    } else {
        std::borrow::Cow::Borrowed(src)
    }
}
/// sky_volume.wgsl's line that adds the hand-placed city glow (sky_common.wgsl `sky_city_glow`).
pub(crate) const NIGHT_SKY_VOLUME_GLOW: &str = "        L = L + sky_city_glow(dir, eye, skyu.amb_top.w) * veil * glow_k * mix(1.0, T, 0.5);";
/// sky_volume.wgsl's `--photoreal` deep-night darkening of the clear dome (to 6 %).
pub(crate) const NIGHT_SKY_VOLUME_DARK: &str = "            let dark_w = 0.94 * dn_s;";
/// (`--night-sky`) the volume's source with the city's glow from the lamps (night_sky.wgsl
/// `ns_city`: integrated along the ray to the surface, or the sky) in place of the hand-placed
/// glow, its fixed veil and gains, and the `--photoreal` darkening of the clear night dome left
/// out where the dome is the switch's; the text as it is without the switch. sky_volume.wgsl
/// itself is not edited: tests and light_balance.rs validate it raw.
pub(crate) fn night_sky_volume(vol_src: &str) -> std::borrow::Cow<'_, str> {
    if !crate::look::shader_features().night_sky {
        return std::borrow::Cow::Borrowed(vol_src);
    }
    let glow = "        // (`--night-sky`) the city's light scattered toward the eye in front of the surface (behind\n        // the clouds' half on sky pixels, as before), from the street lamps' flux: night_sky.wgsl\n        L = L + ns_city(dir, eye, min(dist, 1e9)) * select(1.0, mix(1.0, T, 0.5), dist > 1e8);";
    let dark = "            let dark_w = 0.94 * dn_s * (1.0 - ns_weight());";
    std::borrow::Cow::Owned(vol_src.replacen(NIGHT_SKY_VOLUME_GLOW, glow, 1).replacen(NIGHT_SKY_VOLUME_DARK, dark, 1))
}
/// (`--office-floors`) rooms.wgsl `rm_office_floor`: an office building's
/// glass shows open-plan storeys (floors and tenants, mullions, spandrels).
pub const SKY_OFFICE_FLOORS_BIT: u32 = 1 << 28;
/// (`--room-depth`) rooms.wgsl: a lit home by its lamp as a point source,
/// its coverings lit from behind, the cap on its level; a shop's lit surfaces
/// at the street's exposure.
pub const SKY_ROOM_DEPTH_BIT: u32 = 1 << 29;
/// (`--lit-rooms`) rooms.wgsl: a home's light on the lamps' photometric scale (1 << 21, the night track's).
pub const SKY_LIT_ROOMS_BIT: u32 = 1 << 21;
/// (`--office-floors`, `--room-depth`) the rooms' constants (rooms.rs `wgsl_constants`).
pub fn interiors_wgsl() -> String {
    format!("\n// generated by sky.rs interiors_wgsl\nconst SKY_OFFICE_FLOORS: u32 = {SKY_OFFICE_FLOORS_BIT}u;\nconst SKY_ROOM_DEPTH: u32 = {SKY_ROOM_DEPTH_BIT}u;\nconst SKY_LIT_ROOMS: u32 = {SKY_LIT_ROOMS_BIT}u;\n")
}
/// (`--lamp-units`) the units' runtime bit (eo-sky `lamp_units`; `LU_BIT`).
/// (1 << 19..22 and 30, 31 were free at round 2; 30 and 31 are the night track's.)
pub const SKY_LAMP_UNITS_BIT: u32 = 1 << 30;
/// (`--luminaires`) the luminaires' runtime bit (`LUM_BIT`).
pub const SKY_LUMINAIRES_BIT: u32 = 1 << 31;
/// (`--rear-lamps`) the vehicles' rear lamps' runtime bit (`RL_BIT`; 1 << 19, the night track's).
pub const SKY_REAR_LAMPS_BIT: u32 = 1 << 19;
/// (`--signal-spill`) the signals' lenses' runtime bit (`SG_BIT`; 1 << 20, the night track's).
pub const SKY_SIGNAL_SPILL_BIT: u32 = 1 << 20;
/// (`--signal-spill`) the frame's signal lens lights at most (the lamp list's tail).
pub const SIGNAL_LIGHT_CAP: u32 = 256;
/// (`--signal-spill`) the mark a signal lens's record carries in its spare word.
pub const SIGNAL_MARK: f32 = -3.0;
const REGISTERED_MARK: f32 = -4.;
/// (`--luminaires`) a lantern's lamp seen through its clear panes: the fx pass's
/// core's radius over a lantern drawn lit (m; a corn-cob LED or an A19-sized lamp,
/// INFERRED), in place of a cobra head's lens (sky_fx.wgsl `FX_LENS_M`).
pub const LANTERN_LAMP_RADIUS_M: f32 = 0.06;
/// (`--lamp-units`) the units' constants and functions for a module built
/// with the feature compiled in (`on`) or out, and the luminaires' bit.
pub fn lamp_units_wgsl_with(on: bool) -> String {
    let text = lamp_units_text(on);
    // (`--lamps-come-on`) a unit fades up over a few seconds of the evening as the share passes
    // it, so none pops in one frame; a hash of where it stands, so a still hour does not flicker
    if !crate::natural_sky::lamps_come_on() {
        return text;
    }
    let hard = "return select(0.0, out / max(p, 1e-4), lit && !failed);";
    assert!(text.contains(hard), "lamp_units wgsl: lu_factor's return");
    text.replace(hard, "let at = 0.97 * lu_u01(seed);\n    return select(0.0, out / max(p, 1e-4), !failed) * smoothstep(at, at + 0.03, p);")
}

fn lamp_units_text(on: bool) -> String {
    let v3 = |c: [f64; 3]| format!("vec3<f32>({:.6}, {:.6}, {:.6})", c[0], c[1], c[2]);
    format!(
        "\n// generated by sky.rs lamp_units_wgsl\nconst LU_ON: bool = {on};\nconst LU_BIT: u32 = {SKY_LAMP_UNITS_BIT}u;\nconst LUM_BIT: u32 = {SKY_LUMINAIRES_BIT}u;\n\
         // (`--luminaires`) the glass: the pool's nadir (eo-sky photometry), the full-cutoff tail (eo-sky lit_fog), the colours\n\
         const LUM_POOL_PEAK_LUX: f32 = {:.4};\nconst LUM_EYE_FULL_COS: f32 = {:.6};\nconst LUM_EYE_TAIL_POWER: f32 = {:.4};\n\
         const LUM_MODEL_COBRA: u32 = {}u;\nconst LUM_MODEL_ARM: u32 = {}u;\nconst LUM_COLOR_LED: vec3<f32> = {};\nconst LUM_COLOR_WARM: vec3<f32> = {};\nconst LUM_GLASS_CUT_M: f32 = {:.1};\nconst LUM_LANTERN_LAMP_M: f32 = {LANTERN_LAMP_RADIUS_M:?};\n{}{}{}const NT_SIGNAL_CD: vec3<f32> = {};\n",
        eo_sky::photometry::LAMP_POOL_PEAK_LUX,
        eo_sky::lit_fog::LUMINAIRE_FULL_DEG.to_radians().cos(),
        eo_sky::lit_fog::LUMINAIRE_TAIL_POWER,
        eo_props::Model::LampCobra as u32,
        crate::props_lib2::OH_COBRA_ARM, // the same head on a distribution pole's arm
        v3(eo_sky::lights::led_street_lamp_color()),
        v3(eo_sky::cine_lamps::LampTint::Historic.colour()),
        crate::props_lib2::NEAR_RING_M,
        eo_sky::lamp_units::wgsl(),
        // (`--signal-spill`, `--rear-lamps`) the lights' kinds, lobes and the lenses' intensities
        night_kinds_wgsl(),
        eo_sky::lights::lobe_wgsl(),
        v3(eo_sky::lights::SIGNAL_CD)
    ) + &format!("const NT_SIGNAL_RGB = array<vec3<f32>, 3>({}, {}, {});\n", v3(crate::props::signal_color(0)), v3(crate::props::signal_color(1)), v3(crate::props::signal_color(2)))
}
/// (`--lamp-units`) `lamp_units_wgsl_with` for the light gather (the
/// features of this process), and the luminaires' compile flag there.
pub fn lamp_units_wgsl() -> String {
    let f = crate::look::shader_features();
    // (`--car-lamp-master`) the records' rear set in eo-sky's place (car_lamp_master.rs, item 2)
    let rear = crate::car_lamp_master::rear(crate::car_lamp_master::Rear {
        tail_cd: eo_sky::lights::REAR_TAIL_CD,
        stop_cd: eo_sky::lights::REAR_STOP_CD,
        lens_m2: eo_sky::lights::REAR_LENS_AREA_M2,
        red: eo_sky::lights::rear_lamp_color(),
    });
    let cone = crate::car_lamp_master::rear_cone_deg();
    let red = rear.red;
    format!(
        "{}const LUM_ON: bool = {};\nconst SG_ON: bool = {};\nconst SG_BIT: u32 = {SKY_SIGNAL_SPILL_BIT}u;\nconst SG_MARK: f32 = {SIGNAL_MARK:?};\nconst LT_REGISTERED: f32 = {REGISTERED_MARK:?};\n// (`--rear-lamps`) eo-sky lights `REAR_*`\nconst RL_ON: bool = {};\nconst RL_BIT: u32 = {SKY_REAR_LAMPS_BIT}u;\nconst RL_TAIL_CD: f32 = {:.3};\nconst RL_STOP_CD: f32 = {:.3};\nconst RL_REACH_LUX: f32 = {:.4};\nconst RL_INNER_DEG: f32 = {:.2};\nconst RL_OUTER_DEG: f32 = {:.2};\nconst RL_LENS_AREA_M2: f32 = {:.4};\nconst RL_LOW_BEAM_PEAK_CD: f32 = {:.1};\nconst RL_RED: vec3<f32> = vec3<f32>({:.5}, {:.5}, {:.5});\n",
        lamp_units_wgsl_with(f.lamp_units),
        f.luminaires,
        f.signal_spill,
        f.rear_lamps,
        rear.tail_cd,
        rear.stop_cd,
        eo_sky::lights::REAR_REACH_LUX,
        cone.0,
        cone.1,
        rear.lens_m2,
        eo_sky::photometry::LOW_BEAM_PEAK_CD,
        red[0],
        red[1],
        red[2]
    )
}
/// Lights are shaded within this view depth (m).
pub const CLUSTER_FAR_M: f32 = 300.0;
pub const CLUSTER_NEAR_M: f32 = 0.5;
pub const BLOOM_LEVELS: usize = 5;
/// (`--cine-camera`) the bloom's levels under the camera model: two more, down
/// to 1/128 of the frame, for the lens's long tail.
pub const CAM_BLOOM_LEVELS: usize = 7;

/// The bloom's level count: the camera model's when its code is compiled in
/// (chosen at start, as the pipelines are), else `BLOOM_LEVELS`.
fn bloom_level_count() -> usize {
    if crate::look::shader_features().camera { CAM_BLOOM_LEVELS } else { BLOOM_LEVELS }
}
pub const NOISE_RES: u32 = 64;
pub const NOISE_MIPS: u32 = 4;
const SHEET_RES: u32 = eo_sky::clouds::SHEET_RES as u32;
pub const VEL_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rg16Float;

/// Wind-driven props write a tag in Z. All other velocity producers leave Z clear.
pub fn vel_format() -> wgpu::TextureFormat {
    if crate::look::shader_features().foliage_velocity { wgpu::TextureFormat::Rgba16Float } else { VEL_FORMAT }
}
/// A velocity texel that says "no object motion here: reproject by the camera".
pub const VEL_NONE: f64 = 65000.0;

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum WeatherMode {
    Preset(eo_sky::Kind),
    /// The shared world schedule (eo-sky `weather::state_at`) at the world clock.
    Schedule,
}

/// The sky slice's switches (`--no-clouds`, ...) and quality.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SkyOptions {
    pub clouds: bool,
    pub cloud_shadows: bool,
    pub fog: bool,
    pub shafts: bool,
    pub moon_stars: bool,
    pub lights: bool,
    pub sprites: bool,
    pub wet: bool,
    pub rain: bool,
    pub ssr: bool,
    pub taa: bool,
    pub bloom: bool,
    pub adaptation: bool,
    /// the camera meter on the exposure (`--no-meter`).
    pub meter: bool,
    /// the sky from the atmosphere tables (`--no-atmosphere`: the JS analytic dome).
    pub atmosphere: bool,
    /// Contact shadows toward the key (`--no-contact-shadows`).
    pub contact: bool,
    /// The fair-weather cumulus field, off by default (a clear sky keeps the high sheet
    /// alone; the overcast, fog and rain decks are drawn either way); `EO_CUMULUS=1` draws it.
    pub cumulus: bool,
    /// Enable fair-weather clouds when the camera is near Aquatic Park.
    pub cove_cumulus: bool,
    /// A low-deck cloud seen over the ground takes the aerial perspective of its own depth
    /// and hides the haze behind it. Off by default until reviewed under the visual gate
    /// (`--cloud-depth-haze` turns it on); off, the ground's whole aerial perspective is in
    /// front of the cloud, a blue veil under the horizon, as before.
    pub cloud_depth_haze: bool,
    /// The physical daylight (`--no-phys-sky`): the sun, the sky and the ground's light from
    /// the clear coastal atmosphere (eo-look `atmosphere`, `phys`), the sky tables drawn at
    /// the sun's own scale and the city's reflections read from them, in place of the
    /// browser game's rig, aerosol and dome anchor.
    pub phys_sky: bool,
    /// The aerial-perspective volume (`--no-ap-lut`): the in-scattered light and
    /// transmittance of the atmosphere's own medium over the view distance, from a
    /// precomputed table, in place of the haze toward the horizon's colour.
    pub ap_lut: bool,
    /// The filmic display transform (`--no-filmic`): eo-look `tone::display_filmic`
    /// in place of the ACES fit with the post chain's shoulder, grade and finish.
    pub filmic: bool,
    /// The incident meter's exposure in EV100 while the sun is up (`--no-ev100`: the JS curve).
    pub ev100: bool,
    /// The canyon-scale sky visibility and wall bounce of the occlusion pass (`--no-sky-vis`:
    /// the 4 m contact term alone).
    pub sky_vis: bool,
    /// The night lit by its sky and its practicals alone (`--no-night-shaping`: the rig's rim
    /// fill stays on at night; eo-sky `frame::apply_night_shaping`).
    pub night_shaping: bool,
    /// (`--wet-surfaces`, the reflect track) every exposed surface takes the
    /// rain: a porosity-weighted darkening and film on walks, plazas, roofs and
    /// walls, puddles standing in the ground's hollows and the gutters with
    /// damp halos, a water surface's whole environment on the film, and the
    /// screen-space reflection traced and filtered for it (sky_light.wgsl
    /// `sky_w2_*`). Off by default (its code compiled out: `SF_WET_SURFACES`);
    /// off, the frame is as before.
    pub wet_surfaces: bool,
    /// (`--screen-reflect`, the reflect track) the screen-space reflection's
    /// second generation: a jittered trace the history accumulates, filtered
    /// by the surface's lobe at the hit (sharp at contact, long for far
    /// lights), the frame's own sky where a ray leaves the scene, and glass
    /// traced as well (sky_light.wgsl `sky_sr_*`). Off by default (its code
    /// compiled out: `SF_SCREEN_REFLECT`); off, the frame is as before.
    pub screen_reflect: bool,
    /// (`--probe-sky`, the reflect track) the probe grid's sky is the one the
    /// frame draws (the atmosphere tables over the drawn dome, the city's
    /// glow, greyed by the cloud cover) instead of the analytic dome alone, and
    /// its levels are GGX-prefiltered instead of box-filtered (probe_sky.wgsl,
    /// probe_grid.rs `SkyFill`). Off by default (made only with
    /// `SF_PROBE_SKY` compiled in); off, the probes are as before.
    pub probe_sky: bool,
    /// (`--wet-relief`, the reflect track; over `--wet-surfaces`) the water
    /// stands where the street's relief holds it (the street pass's ruts,
    /// birdbaths and flow line, not the switch's noise hollows on the road),
    /// the film as smooth as the surface under it (the streaks' lobes with
    /// it), and Lekner & Dorf's darkening (sky_light.wgsl `sky_wr_*`). Off by
    /// default (its code compiled out: `SF_WET_RELIEF`); off, the frame is as before.
    pub wet_relief: bool,
    /// (`--lamp-streaks`, the reflect track; under the cinematic look) the
    /// cars' rear lamps streak on the wet street as lights of their own
    /// (sky_lamp_streaks.wgsl picks the cars brightest at the eye, sky_light.wgsl
    /// `sky_cine_streaks` reflects them). Off by default (its code and pass made
    /// only with `SF_LAMP_STREAKS`); off, the gather writes no rear lamp.
    pub lamp_streaks: bool,
    /// (`--no-volumetric-clouds` to disable) deep multi-layer volumetric cloudscape
    /// (64^3 curl-advected detail, 512^2 meteorological weather map, altocumulus/cirrus
    /// and hemispherical water reflection dome). On by default.
    pub volumetric_clouds: bool,
    /// (`--weather-fx`) physical rain/wind weather details (puddle pooling, capillary ripples,
    /// raindrop impact splash crowns/sparkles, wind-coupled tree/leaf motion). Off by default
    /// (`--no-weather-fx` restores).
    pub weather_fx: bool,
    pub weather: WeatherMode,
    /// (`--no-continuous-weather` to disable) the weather schedule continuous in
    /// the world clock (eo-sky `weather::ContinuousSchedule`): its severity,
    /// gust and lightning at the instant, the ground water between the whole
    /// seconds; the low cloud deck where the integral of its drift puts it
    /// (eo-sky `clouds::schedule_low_offset`); and the sustained wind (the gust's
    /// mean) for what runs on the clock: the GPU's rain drift, crown sway,
    /// puddle ripples and cloud decks, the props' sway rate and the sea's plan.
    /// Off, the schedule's state at the whole second, held for that second (every
    /// term stepping once a second), as before. A preset's weather is the same
    /// either way.
    pub continuous_weather: bool,
    pub seed: u32,
    /// The world clock at the first frame (seconds since the world's epoch).
    pub world_time_s: f64,
    /// 0 low, 1 default, 2 high (cloud steps 12 / 18 / 28).
    pub quality: u32,
    pub moon_day: f64,
    /// (`--shop-light 1|2`, stage N1; shop_lights.rs) the shop windows' lights:
    /// 0 none (the frame as before), 1 within 160 m of the eye, 2 the clusters'
    /// whole 300 m. Lit only once their placement is handed over (`set_shop_lights`).
    pub shop_light: u8,
    /// (`--look cinematic`, the cinematic look plan) the sky, weather and night
    /// lights draw the cinematic look; false (the default) draws today's frame.
    /// Set with `LookOptions::look` (eo-app quality.rs); its shader code sits
    /// behind `SF_CINEMATIC`.
    pub cinematic: bool,
    /// (`--cine-camera`, camera track; cine_post.rs, cine_camera.wgsl) under the
    /// cinematic look, the camera model: the frame metered from its own
    /// histogram with local exposure, a hue-preserving filmic curve, a
    /// threshold-free long-tailed bloom (`CAM_BLOOM_LEVELS` levels) with no lamp
    /// starbursts, the sun's glare and ghosts, film grain and the optical fall-off.
    /// False (the default) is the frame as before; its shader code sits behind
    /// `SF_CAMERA`.
    pub cine_camera: bool,
    /// (camera track, round 2) the camera model's later features (cine_post.rs
    /// `CAM_BIT_*`: `--camera-tone`, `--white-balance`, `--lens-halation`,
    /// `--camera-sharpen`, `--lens-flare`, `--camera-resolve`, `--camera-print`), each
    /// compiled in only with its switch and `cine_camera`; 0 (the default) is the
    /// model as before.
    pub cam_bits: u32,
    /// (`--night-photometry`; eo-sky `night_photometry`) the night on one
    /// photometric scale: the practicals at their lux against the night's
    /// natural light and the exposure metered on the lit street. Off (the
    /// default) draws today's frame; its shader code sits behind `SF_NIGHT_PHOTOMETRY`.
    pub night_photometry: bool,
    /// (`--lamp-bounce`; eo-sky `lamp_bounce`) each street lamp's pool lights
    /// the walls, kerbs, cars and undersides round it (one bounce). Off (the
    /// default) draws today's frame; its shader code sits behind `SF_LAMP_BOUNCE`.
    pub lamp_bounce: bool,
    /// (`--urban-sky`) the sky over a lit city: the city's skyglow on the
    /// practicals' scale (it is their light, scattered) and only the stars a
    /// city sky's brightness leaves visible (its limiting magnitude). Off (the
    /// default) draws today's frame; its shader code sits behind `SF_URBAN_SKY`.
    pub urban_sky: bool,
    /// (`--office-floors`) an office building's glass shows open-plan storeys:
    /// lit and dark floors and tenants' zones, their fixtures, workstation
    /// rows and core, blinds, a curtain wall's mullions and spandrels. Off (the
    /// default) draws today's frame; its shader code sits behind `SF_OFFICE_FLOORS`.
    pub office_floors: bool,
    /// (`--room-depth`) a lit home by its lamp as a point source (a hot spot,
    /// dark corners, a low lamp's shade), its coverings lit from behind, the
    /// pane cap on the room's level; a lit shop's surfaces at the street's
    /// exposure. Off (the default) draws today's frame; its shader code sits
    /// behind `SF_ROOM_DEPTH`.
    pub room_depth: bool,
    /// (`--lamp-units`) the street lamps as the city's units (eo-sky
    /// `lamp_units`): each on by its own control as the sky darkens past its
    /// level (none in sun, all by the blue hour), at its own output and colour
    /// bin, a few failed. Off (the default) draws today's frame; its shader
    /// code sits behind `SF_LAMP_UNITS`.
    pub lamp_units: bool,
    /// (`--luminaires`) the luminaires' own optics: a lamp's light from inside
    /// its fixture's glass (each lantern of a twin post), the glass lit by it
    /// (a lantern's frosted panes, a cobra head's flat lens dimming off its
    /// axis), and no sprite orb where the fixture is drawn. Off (the default)
    /// draws today's frame; its shader code sits behind `SF_LUMINAIRES`.
    pub luminaires: bool,
    /// (`--rear-lamps`) a lit vehicle's tail lamps as lights of the frame (eo-sky
    /// `lights::REAR_*`), its stop lamps while it is held at a junction: red on
    /// its bumper, the road and the car behind, and in the wet street's streaks.
    /// Off (the default) draws today's frame; its shader code sits behind `SF_REAR_LAMPS`.
    pub rear_lamps: bool,
    /// (`--signal-spill`) each traffic signal's lit lens near the eye as a light
    /// of the frame (eo-sky `lights::SIGNAL_*`): its red, yellow or green on the
    /// mast, the road and the wet street's streaks. Off (the default) draws
    /// today's frame; its shader code sits behind `SF_SIGNAL_SPILL`.
    pub signal_spill: bool,
    /// (`--lit-rooms`, with `--room-depth`) a lit home's light on the street lamps'
    /// photometric scale (rooms.wgsl `RD_HOME_LUX`: 60 lux 1.5 m from its lamp), its
    /// cap a soft shoulder, so a lit window stands ~2.5-3.5 EV over the metered walk.
    /// Off (the default) draws today's frame; its shader code sits behind `SF_LIT_ROOMS`.
    pub lit_rooms: bool,
    /// (`--wire-light`) the street overhead's wires lit as the scene's surfaces are
    /// (a matte dark cable under the sky, the rig's fill and the key, by the
    /// cylinder's own shading) in place of the JS's unlit colour, which the
    /// night's exposure lifted into glowing strokes over the sky. Off (the
    /// default) draws today's frame; its shader code sits behind `SF_WIRE_LIGHT`.
    pub wire_light: bool,
    /// (`--aaa-buildings` / `--skyline-aerial`) refined clear-air skyline aerial
    /// perspective extinction (clean coastal median air so 1-4 km skyline layers keep
    /// crisp depth separation without grey slate washout; `--no-skyline-aerial` restores).
    pub aaa_aerial: bool,
    /// (`--fair-cumulus`; eo-sky `clouds::volumetric_decks_with`) the clear day's
    /// volumetric cumulus as San Francisco's fair-weather cumulus: the clear deck's
    /// slab (base at the lifting condensation level, humilis-to-mediocris depth) and
    /// `FAIR_CUMULUS_COVER`. Off (the default) draws the 1.6-3.5 km slab as before.
    pub fair_cumulus: bool,
    /// (`--haze-medium`) the cinematic look's haze (sky_volume.wgsl `vol_cine_*`, the
    /// aerial perspective, its shade and the clouds' and wires' haze, `atmo3.y`) in the
    /// medium the sky is drawn with: the atmosphere tables' aerosol extinction at the
    /// ground and its scale height (eo-look `atmosphere`, the measured clear-day column),
    /// not the photo finish's afternoon value x the skyline's 0.58 over a 600 m law; by the
    /// physical daylight's weight, as the tables' medium (the night keeps its haze).
    /// Off (the default) draws the haze as before.
    pub haze_medium: bool,
    /// (`--sky-ground-light`) the atmosphere's multiple scattering takes the sunlight the
    /// ground reflects (eo-look `atmosphere::Tables::with_ground`, sky_atmo_luts.wgsl
    /// `at_ms_main`; Hillaire 2020 section 5.5), at the region's land-cover albedo (eo-look
    /// `phys::regional_albedo`): on the CPU's tables that light the city and the GPU's that
    /// draw the sky and the aerial perspective. Off (the default) both leave it out as before.
    pub sky_ground_light: bool,
    /// (`--neon-lights` / `--no-neon-lights`) Analytical local lights and colored wet-asphalt
    /// streaks from glowing storefront neon fascia, dual-sided blade, and hanging window signs.
    /// Off by default (medium unchanged).
    pub neon_lights: bool,
    /// (`--wet <0..1>` / `--no-wet`) Explicit ground wetness override (`0.0..=1.0`) so damp/wet
    /// SF coastal nights render varied-roughness wet asphalt reflections under clear or foggy skies
    /// without forcing rainfall (`Some(0.0)` clears wetness even in rain). `None` follows weather.
    pub wet_override: Option<f32>,
    /// Decoupled compute-only vehicle signal, emergency strobe, turn-blinker, and reverse ground
    /// lights (`agents_lamps.wgsl::lt_signal_lights`) runnable on `high`/`hyper` without compiling
    /// `SF_CAR_SIGNALS` into `agents_draw.wgsl`. Off by default.
    pub vehicle_signal_lights: bool,
    /// (`--god-rays` / `--no-god-rays`) True 3D shadow-occluded daytime froxel god rays
    /// (`0.5–300 m` in `lit_fog.wgsl`) seamlessly handed off to `300–900 m` far sun shafts
    /// in `sky_volume.wgsl`. Off by default so `medium` stays bit-identical.
    pub god_rays: bool,
    /// (`--marine-fog` / `--no-marine-fog`) Authentic 2D SF geographic marine-layer advection
    /// field (Pacific -> Ocean Beach -> Golden Gate Strait tongue -> Twin Peaks / Marin Headlands
    /// topographic pooling), 16-step marine march with terrain/tower/bridge shadow sampling,
    /// anti-triple-stacking Koschmieder fog coordination, and 10-step cloud-gap shafts.
    /// Off by default so `medium` stays bit-identical.
    pub marine_fog: bool,
    /// (`--taa-polish` / `--no-taa-polish`) Pillar 5 TAA upgrade: jitter-compensated reprojection,
    /// 3x3 closest-depth velocity dilation, depth disocclusion rejection, rounded YCoCg variance
    /// clipping, anti-flicker stability, per-agent previous-frame motion, non-history wire overlays,
    /// and Tokuyoshi-Kaplanyan specular AA on curbs/walls/windows. Off by default (`medium` unchanged).
    pub taa_polish: bool,
    /// (`--render-scale <0.5..=2.0>` / `--ssaa [1.0..=2.0]`) Internal scene render scale
    /// (`1.0` = native / OFF; `< 0.999` enables TAAU upscaling; `> 1.001` enables gameplay SSAA
    /// supersampling with Mitchell-Netravali downsample). Default `1.0`.
    pub render_scale: f32,
    /// (`--rcas` / `--no-rcas`) Standalone post-TAA Robust Contrast-Adaptive Sharpening in post.
    /// Off by default (`medium` unchanged).
    pub rcas: bool,
    /// (`--auto-exposure-v2` / `--no-auto-exposure-v2`) Pillar 5 histogram auto-exposure with
    /// asymmetric eye adaptation, deadband hysteresis, and tunnel-aware exposure headroom.
    /// Off by default (`medium` unchanged).
    pub auto_exposure_v2: bool,
    /// (`--dof` / `--no-dof`) Subtle cinematic depth-of-field pass before bloom/post.
    /// Off by default (`medium` unchanged).
    pub dof: bool,
    /// (`--motion-blur` / `--no-motion-blur`) Per-pixel tile-max camera/object motion blur pass.
    /// Off by default (`medium` unchanged).
    pub motion_blur: bool,
    /// (`--bloom-karis` / `--no-bloom-karis`) Karis average firefly suppression on bloom prefilter.
    /// Off by default (`medium` unchanged).
    pub bloom_karis: bool,
    /// (`--motion-vectors` / `--no-motion-vectors`) Analytical screen-space motion vectors for
    /// wind-swaying foliage, falling leaves, lawn blades and sward, plus reactive TAA masks for
    /// water waves and rain streaks. Off by default (`medium` unchanged).
    pub motion_vectors: bool,
    /// (`--deck-sun` / `--no-deck-sun`) Beer-Lambert direct solar beam attenuation under
    /// continuous overcast cloud decks (Stephens 1978, Kasten & Czeplak 1980, CIE S 011:2003),
    /// eliminating hard direct sun shadows on overcast lawns/streets while leaving fair, clear,
    /// marine and sun-rain skies unchanged. Off by default (`medium` unchanged).
    pub deck_sun: bool,
    /// (`--ground-light` / `--no-ground-light`) Stage 2 near-cascade ground-light map (256^2,
    /// 3.2 km window = 12.5 m/texel): sharp near direct sun cloud transmittance blended into the
    /// 32 km cloud-shadow map and hemispherical sky-light-on-ground transmittance modulating
    /// diffuse sky irradiance. Off by default (`medium` unchanged).
    pub ground_light: bool,
    /// (`--cloud-fringe` / `--no-cloud-fringe`) Stage 3 wispy cloud fringes (curl-sheared wisp
    /// field in legacy `cl_detail.a`, torn volumetric cloud edges + denser shaded bases, KSFO
    /// ~2.5 okta fair-cumulus cover, and neutral cool silvery-grey overcast stratus).
    /// Off by default (`medium` unchanged).
    pub cloud_fringe: bool,
    /// (`--cloud-sculpt` / `--no-cloud-sculpt`) Sculpted convective cloud macro-forms with
    /// entrained dry-air clefts, signed multi-octave cauliflower boundary relief, a world-snapped
    /// 96x40x96 4-mip 3D radiance/multi-bounce cache (`cl_light3d`), tightened surface-shell
    /// stepping, and 3D clear-air crepuscular cloud-shadow shafts. On by default across all modes
    /// when `volumetric_clouds` and `clouds` are active (`--no-cloud-sculpt` / `--no-sky` disables).
    pub cloud_sculpt: bool,
    /// Opt in to the Cloud Lab shape for the sculpted fair-weather cumulus.
    pub cloud_lab: bool,
    /// (`--spectral-sky` / `--no-spectral-sky`) 12-band broadband spectral physical sky atmosphere
    /// (380..710 nm -> CIE 1931 XYZ -> linear sRGB), continuous civil/nautical twilight Earth
    /// shadow and Belt of Venus with refracted solar-limb visibility, and Hillaire section 5.3
    /// curved-horizon sky-view LUT parameterization. On by default across all modes when
    /// `atmosphere` is active (`--no-spectral-sky` / `--no-sky` disables).
    pub spectral_sky: bool,
    /// (`--tsr` / `--no-tsr`) Pure-WGSL temporal super resolution / reconstruction: single-loop
    /// jitter-aligned Blackman-Harris accumulation, per-pixel confidence & thin-detail lock, and
    /// clean disocclusion/reactive resets. Off by default (`medium` unchanged).
    pub tsr: bool,
    /// (`--dynamic-res [fps]` / `--no-dynamic-res`) Zero-allocation closed-loop GPU-timed
    /// dynamic resolution scaling target FPS (`0.0` = OFF, `20.0..=240.0` = active).
    /// Strictly off by default everywhere.
    pub drs_target_fps: f32,
    /// (`--drs-min <0.5..=1.0>`) Minimum internal scale floor for dynamic resolution scaling.
    /// Default `0.50`.
    pub drs_min_scale: f32,
    /// (`--cmaa2` / `--no-cmaa2`) Pure-WGSL compute CMAA2 non-temporal spatial anti-aliasing
    /// (`cmaa2.rs` / `cmaa2.wgsl`). Strictly off by default everywhere (`0` bytes / `0` ms).
    pub cmaa2: bool,
    /// (`--metalfx` / `--no-metalfx`) Native Apple MetalFX Temporal Scaler (`metalfx.rs`).
    /// Strictly off by default everywhere (`0` bytes / `0` ms on `medium` and when off).
    pub metalfx: bool,
}

impl Default for SkyOptions {
    fn default() -> Self {
        Self {
            clouds: true,
            cloud_shadows: true,
            fog: true,
            shafts: true,
            moon_stars: true,
            lights: true,
            sprites: true,
            wet: true,
            rain: true,
            ssr: true,
            taa: true,
            bloom: true,
            adaptation: true,
            meter: true,
            atmosphere: true,
            contact: true,
            cove_cumulus: false,
            cumulus: false,
            cloud_depth_haze: false,
            phys_sky: true,
            ap_lut: true,
            filmic: true,
            ev100: true,
            sky_vis: true,
            night_shaping: true,
            wet_surfaces: false,
            screen_reflect: false,
            probe_sky: false,
            wet_relief: false,
            lamp_streaks: false,
            volumetric_clouds: true,
            weather_fx: true,
            weather: WeatherMode::Preset(eo_sky::Kind::Clear),
            continuous_weather: true,
            seed: eo_sky::world_seed(),
            world_time_s: 0.0,
            quality: 1,
            moon_day: eo_sky::moon::DEFAULT_MOON_DAY,
            shop_light: 0,
            cinematic: false,
            cine_camera: false,
            cam_bits: 0,
            night_photometry: false,
            lamp_bounce: false,
            urban_sky: false,
            office_floors: false,
            room_depth: false,
            lamp_units: false,
            luminaires: false,
            rear_lamps: false,
            signal_spill: false,
            lit_rooms: false,
            wire_light: false,
            aaa_aerial: false,
            fair_cumulus: false,
            haze_medium: false,
            sky_ground_light: false,
            neon_lights: false,
            wet_override: None,
            vehicle_signal_lights: false,
            god_rays: false,
            marine_fog: false,
            taa_polish: false,
            render_scale: 1.0,
            rcas: false,
            auto_exposure_v2: false,
            dof: false,
            motion_blur: false,
            bloom_karis: false,
            motion_vectors: false,
            deck_sun: false,
            ground_light: false,
            cloud_fringe: false,
            cloud_sculpt: true,
            cloud_lab: false,
            spectral_sky: true,
            tsr: false,
            drs_target_fps: 0.0,
            drs_min_scale: 0.50,
            cmaa2: false,
            metalfx: false,
        }
    }
}

impl SkyOptions {
    /// Resolve the current A/B side without overwriting the player's sky.
    pub fn with_lab_overrides(mut self) -> Self {
        self.cloud_lab = crate::lab::toggle_bool("cloud_lab", self.cloud_lab);
        self
    }

    fn cloud_lab_weight(&self, weather: &eo_sky::WeatherState) -> f32 {
        if self.cloud_lab && self.clouds && self.volumetric_clouds && self.cloud_sculpt && weather.kind == eo_sky::Kind::Clear {
            eo_sky::clouds::clear_weight(weather.profile.overcast) as f32
        } else {
            0.0
        }
    }

    /// Every stage off (the renderer before this slice, but the weather's
    /// look terms still apply when a weather is asked for).
    pub fn off() -> Self {
        Self {
            clouds: false,
            cloud_shadows: false,
            fog: false,
            shafts: false,
            moon_stars: false,
            lights: false,
            sprites: false,
            wet: false,
            rain: false,
            ssr: false,
            taa: false,
            bloom: false,
            adaptation: false,
            meter: false,
            atmosphere: false,
            contact: false,
            cove_cumulus: false,
            cumulus: false,
            cloud_depth_haze: false,
            phys_sky: false,
            ap_lut: false,
            filmic: false,
            ev100: false,
            sky_vis: false,
            night_shaping: false,
            wet_surfaces: false,
            screen_reflect: false,
            probe_sky: false,
            wet_relief: false,
            lamp_streaks: false,
            volumetric_clouds: false,
            weather_fx: false,
            god_rays: false,
            marine_fog: false,
            cloud_sculpt: false,
            spectral_sky: false,
            ..Self::default()
        }
    }
    /// Whether any stage after the city pass runs (else post reads the HDR scene).
    pub fn any_post(&self) -> bool {
        self.clouds
            || self.fog
            || self.shafts
            || self.taa
            || self.bloom
            || self.rain
            || self.sprites
            || (self.render_scale - 1.0).abs() > 0.001
            || self.cmaa2
            || self.metalfx
            || self.tsr
            || self.drs_target_fps > 0.0
            || self.dof
            || self.motion_blur
    }
    /// Whether a separate non-history post-resolve HDR target (`post_hdr`) is needed so wire overlays,
    /// MetalFX, CMAA2, DoF, or Motion Blur operate cleanly before bloom without contaminating next frame's TAA history.
    pub(crate) fn needs_post_hdr(&self) -> bool {
        self.taa_polish || self.tsr || self.drs_target_fps > 0.0 || self.dof || self.motion_blur || (self.render_scale - 1.0).abs() > 0.001 || self.cmaa2 || self.metalfx
    }
    pub fn needs_volume(&self) -> bool {
        self.clouds || self.fog || self.shafts
    }
    fn cumulus_weight(&self, eye: glam::Vec3) -> f32 {
        if self.cumulus { return 1.0; }
        if !self.cove_cumulus { return 0.0; }
        let scale = eo_data::groundscale::scale() as f32;
        let distance = (eye.x / scale + 400.0).hypot(eye.z / scale + 3340.0);
        let t = ((1250.0 - distance) / 550.0).clamp(0.0, 1.0);
        t * t * (3.0 - 2.0 * t)
    }

    fn bits(&self) -> u32 {
        let mut b = 0;
        for (on, bit) in [
            (self.clouds, 1),
            (self.cloud_shadows, 2),
            (self.fog, 4),
            (self.shafts, 8),
            (self.moon_stars, 16),
            (self.lights, 32),
            (self.wet, 64),
            (self.rain, 128),
            (self.ssr, 256),
            (self.taa, 512),
            (self.bloom, 1024),
            (self.sprites, SKY_SPRITES_BIT),
            (self.contact, 8192),
            (self.cumulus || self.cove_cumulus, 16384), // SKY_CUMULUS
            (self.cloud_depth_haze, 2048), // SKY_CLOUD_DEPTH_HAZE
            (self.cinematic, 1 << 17), // SKY_CINEMATIC (`--look cinematic`, stage L4: the golden haze and shafts)
            (self.wet_surfaces, SKY_WET_SURFACES_BIT), // SKY_WET_SURFACES (`--wet-surfaces`, sky_light.wgsl)
            (self.screen_reflect, SKY_SCREEN_REFLECT_BIT), // SKY_SCREEN_REFLECT (`--screen-reflect`, sky_light.wgsl)
            (self.wet_relief, SKY_WET_RELIEF_BIT), // SKY_WET_RELIEF (`--wet-relief`, sky_light.wgsl)
            (self.night_photometry, SKY_NIGHT_PHOTOMETRY_BIT), // (`--night-photometry`) sky_lights.wgsl LT_NIGHT_PHOTOMETRY_BIT
            (self.lamp_bounce, SKY_LAMP_BOUNCE_BIT), // (`--lamp-bounce`) sky_lights.wgsl LT_LAMP_BOUNCE_BIT
            (self.urban_sky, SKY_URBAN_SKY_BIT), // (`--urban-sky`) look_sky.wgsl's stars
            (self.office_floors, SKY_OFFICE_FLOORS_BIT), // (`--office-floors`) rooms.wgsl SKY_OFFICE_FLOORS
            (self.room_depth, SKY_ROOM_DEPTH_BIT), // (`--room-depth`) rooms.wgsl SKY_ROOM_DEPTH
            (self.lamp_units, SKY_LAMP_UNITS_BIT), // (`--lamp-units`) LU_BIT
            (self.luminaires, SKY_LUMINAIRES_BIT), // (`--luminaires`) LUM_BIT
            (self.rear_lamps, SKY_REAR_LAMPS_BIT), // (`--rear-lamps`) RL_BIT
            (self.signal_spill, SKY_SIGNAL_SPILL_BIT), // (`--signal-spill`) SG_BIT
            (self.lit_rooms, SKY_LIT_ROOMS_BIT), // (`--lit-rooms`) rooms.wgsl SKY_LIT_ROOMS
        ] {
            if on {
                b |= bit;
            }
        }
        b
    }
    fn cloud_steps(&self) -> f32 {
        match self.quality {
            0 => 12.0,
            2 => 28.0,
            _ => 18.0,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct SkyUniform {
    vp: [[f32; 4]; 4],
    prev_vp: [[f32; 4]; 4],
    eye: [f32; 4],
    prev_eye: [f32; 4],
    jitter: [f32; 4],
    taa: [f32; 4],
    res: [f32; 4],
    cloud0: [f32; 4],
    cloud1: [f32; 4],
    cloud2: [f32; 4],
    cloud3: [f32; 4],
    cloud4: [f32; 4],
    sun_rad: [f32; 4],
    amb_top: [f32; 4],
    amb_base: [f32; 4],
    wet: [f32; 4],
    rain: [f32; 4],
    wind: [f32; 4],
    lights: [u32; 4],
    cluster: [f32; 4],
    cam_fwd: [f32; 4],
    cam_right: [f32; 4],
    cam_up: [f32; 4],
    night: [f32; 4],
    moon: [f32; 4],
    stars: [f32; 4],
    bloom: [f32; 4],
    bloom_w: [f32; 4],
    bloom_w2: [f32; 4],
    flags: [u32; 4],
    // x the weather's mean direct-beam transmission (the sun every pass
    // takes under a continuous deck), y the volume key's scale, z,w unused
    beam: [f32; 4],
    // the twilight light on the clouds from the sky toward the set sun (rgb); w a
    // tunnel bore's interior roadway irradiance (stage A8, `--tunnels`; 0 without bores)
    twi: [f32; 4],
    // the atmosphere tables (sky_atmo.wgsl): toward the sun, w the sky scale
    atmo: [f32; 4],
    // on, share of the sky, aerosol density x, the clouds' sun scale
    atmo2: [f32; 4],
    // aerial perspective: x the weather veils (1/0: its visibility under clear air's), y clear air's aerosol extinction at the ground (1/m), z, w the weather's range-fog near / far (m)
    atmo3: [f32; 4],
    sun_glint: [f32; 4],
    // the physical daylight: rgb a white sun at the top of the atmosphere x the Sun's colour
    // (look units; the sky tables are per unit solar illuminance), w its weight (0: the dome anchor)
    atmo4: [f32; 4],
    // the medium the tables integrate: x aerosol scattering, y aerosol absorption (1/km at the
    // ground, 550 nm, x the haze density), z the aerosol's scale height (km), w the
    // aerial-perspective volume on (1/0)
    atmo_m: [f32; 4],
    // rgb the aerosol's spectral factor per channel, w the aerial-perspective volume's reach (km)
    atmo_s: [f32; 4],
    // rgb Rayleigh scattering at sea level (1/km), w its scale height (km)
    atmo_r: [f32; 4],
    // rgb ozone's peak absorption (1/km), w (`--haze-medium`) the cinematic haze's scale height (m), 0 its own 600 m law
    atmo_o: [f32; 4],
    // the second high deck (eo_sky::clouds::Decks::cirrus): x its height (m), y its opacity, z, w unused; read by nothing yet
    cirrus: [f32; 4],
    // spare (the sky tracks' next field); zero
    spare: [f32; 4],
    // natural_sky.rs: x the `--natural-twilight` share of this hour, y the `--fog-billows` strength
    natural: [f32; 4],
    // natural_sky.rs: rgb the `--lamp-white-balance` gains, w their share (1, 1, 1, 0 off)
    lamp_wb: [f32; 4],
    // natural_sky.rs `extra`: x `--station-rider-light`, y `--lamp-pool-gaps`, z the share off
    // each headlamp (`--real-low-beam`), w `--lamp-lens-spill`
    extra: [f32; 4],
    // natural_sky.rs `extra2`: rgb the low sun's preset gains, w their share
    extra2: [f32; 4],
    // natural_sky.rs `more`: x the fog's softened sun shadow, y the bay's lamp columns, z the wet road's film,
    // w the far lamps' pools
    more: [f32; 4],
    // natural_sky.rs `more2`: x the lamps' trails on the wet road (-1 paints the wet surfaces), rest free
    more2: [f32; 4],
    // natural_sky.rs `lamps`: x `--lamp-optics`, y the twilight's aerosol share
    lamps: [f32; 4],
    // natural_sky.rs `fog2`: x the fog top's drop with the billows (m), y the morning's share, z `--night-colors`
    fog2: [f32; 4],
    // (`--sky-ground-light`) rgb the ground's albedo under the air (sky_atmo_luts.wgsl
    // `at_ms_main`'s ground term), w on (1/0)
    atmo_g: [f32; 4],
    // (`--night-sky`) the city's glow from the street lamp inventory (night_sky.wgsl `ns_city`):
    // xy the lamps' flux-weighted centre (world x, z), z their RMS radius (m), w on (1/0); zero
    // without the switch, whose shaders do not declare it (`night_sky_common`)
    glow_c: [f32; 4],
    // (`--night-sky`) rgb the zenith glow over that centre in the lamps' units, w unused
    glow_l: [f32; 4],
    // (`--dynamic-res`) active scene sub-rect: cur_rw, cur_rh, prev_rw, prev_rh; zero without DRS
    drs: [f32; 4],
}
const _: () = assert!(std::mem::offset_of!(SkyUniform, drs) == std::mem::offset_of!(SkyUniform, glow_l) + 16);
const _: () = assert!(std::mem::size_of::<SkyUniform>() == std::mem::offset_of!(SkyUniform, drs) + 16);

impl SkyUniform {
    /// (`lights_out`, NOGLOW.md) every source this uniform carries out: the sun's and the moon's
    /// light on the clouds, the sky's on clouds and fog, the skyglow, the moon, the stars and
    /// lightning. The other words of those rows (counts, shares) stay.
    pub(crate) fn sources_out(&mut self) {
        for row in [&mut self.sun_rad, &mut self.amb_top, &mut self.amb_base, &mut self.twi, &mut self.glow_l] {
            row[..3].fill(0.0);
        }
        self.amb_top[3] = 0.0; // the skyglow's level
        self.atmo2[3] = 0.0; // the sun through the tables on the clouds
        self.moon[3] = 0.0;
        self.stars[0] = 0.0;
        self.wind[3] = 0.0; // the lightning flash
    }

    // The frame-wide tests in hlod_lights.wgsl's far_lamp_vs. Tunnel
    // lamps can keep the near sprites live even with no street lamps.
    fn far_lamps_live(&self) -> bool {
        !(self.night[0] <= 0.0 || self.flags[0] & SKY_SPRITES_BIT == 0)
    }

    #[cfg(test)]
    pub(crate) fn set_camera_history(&mut self, dt: f32) {
        self.taa[1] = 1.0;
        self.taa[3] = dt;
    }
}

/// The CPU adaptation outlasts a bore's geometric boundary. Carry only that
/// part of its exposure into the street, never a new outdoor metering gain.
#[derive(Default)]
pub(crate) struct PortalMeter {
    lift_ev: f64,
}

impl PortalMeter {
    pub(crate) fn update(&mut self, u: &mut SkyUniform, in_bore: bool, drawn: f64, daylight: f64, target: f64, sun_alt_deg: f64) {
        let continuing = self.lift_ev > 0.0 && u.taa[1] >= 0.5;
        if !in_bore && !continuing {
            self.lift_ev = 0.0;
            return;
        }
        let reference = if in_bore { daylight } else { daylight.max(target) };
        let mut lift = if drawn > reference && reference > 0.0 && crate::cine_post::day_share(sun_alt_deg) > 0.0 {
            (drawn / reference).log2()
        } else {
            0.0
        };
        if !in_bore {
            // Even if the outdoor meter moves, decay at least as fast as
            // Adaptation::step. The log-domain path settles within its deadband.
            let decay = (-f64::from(u.taa[3]) / eo_sky::night::ADAPT_TAU_FALL_S).exp();
            lift = lift.min((1.0 + (self.lift_ev.exp2() - 1.0) * decay).log2());
            if lift <= 2.0 * eo_sky::night::ADAPT_V2_DEADBAND_EV {
                lift = 0.0;
            }
        }
        self.lift_ev = lift;
        if lift > 0.0 || continuing {
            // Bloom has its own level buffer. The unused fifth weight here is
            // nonnegative. Encode the lift below -1 and send exactly -1 once
            // to retire the portal hold before ordinary shade recovery resumes.
            u.bloom_w2[0] = -1.0 - lift as f32;
        }
    }
}

/// sky_lights.wgsl over sky_common.wgsl: the sea's, the street tile's, the shops', the cinematic
/// lamps', the night photometry's, the lamp bounce's and the lamp units' parts.
pub(crate) fn lights_source() -> String {
    let sky_only = crate::wgsl!("sky_common.wgsl");
    format!("{sky_only}\n{}\nconst LT_TILE_M: f32 = {:.1};\n{}{}{}", sea_wgsl(), eo_street::STREET_TILE_M, crate::shop_lights::wgsl(), cine_lamps_wgsl(crate::look::shader_features().cinematic) + &night_photometry_wgsl() + &lamp_bounce_wgsl() + &lamp_units_wgsl(), crate::look::sf_select(&crate::light_list::source(crate::wgsl!("sky_lights.wgsl"))))
}

/// sky_recon.wgsl over the common look source.
pub(crate) fn recon_source(common: &str) -> String {
    let text = format!("{common}\n{}", crate::look::sf_select(crate::wgsl!("sky_recon.wgsl")));
    crate::cloud_form::recon(text, crate::cloud_form::compiled())
}

/// sky_bloom.wgsl with (`--cine-camera`) the camera model's prefilter compiled in or out (`SF_CAMERA`).
fn bloom_source() -> String {
    format!("{}\n{}\n{}", crate::wgsl!("sky_common.wgsl"), crate::cine_post::bloom_wgsl(crate::look::shader_features().camera), crate::look::sf_select(crate::wgsl!("sky_bloom.wgsl")))
}

/// The resolve's pipeline (`tsr`: with the temporal confidence target) and (`pre_aa`) its
/// one-target pre-AA twin, from the resolve module `rm`.
/// The pair eo-app accepts for the resolve's post output; the last one given wins.
pub const POST_MRT_SWITCHES: [&str; 2] = ["--post-mrt", "--no-post-mrt"];

fn post_mrt_switch() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::args()
            .filter_map(|a| POST_MRT_SWITCHES.iter().position(|s| *s == a))
            .next_back()
            .is_some_and(|i| i == 0)
    })
}

/// Whether the resolve's twin writing the post target as one more output is built
/// (`resolve_post_pipe`): with `--post-mrt`, in the lab, or with the toggle set.
fn post_mrt_built() -> bool {
    post_mrt_switch() || crate::lab::enabled() || crate::lab::toggle("post_mrt").is_some()
}

/// (`--post-mrt`, lab toggle `post_mrt`, default off) The resolve writes the non-history post target in the
/// same pass (`resolve_post_pipe`) instead of a copy of the history after it: the same colour
/// written to two targets of the same format, so the post target's bytes are the copy's.
fn post_mrt_on() -> bool {
    crate::lab::toggle_bool("post_mrt", post_mrt_switch())
}

/// The resolve, (`pre_aa`) its pre-AA twin and (`post`) its twin with the post target as one more output.
fn resolve_pipes(d: &wgpu::Device, layout: &wgpu::PipelineLayout, rm: &wgpu::ShaderModule, hdr_format: wgpu::TextureFormat, tsr: bool, pre_aa: bool, post: bool) -> (wgpu::RenderPipeline, Option<wgpu::RenderPipeline>, Option<wgpu::RenderPipeline>) {
    let hdr = Some(wgpu::ColorTargetState { format: hdr_format, blend: None, write_mask: wgpu::ColorWrites::ALL });
    let targets_tsr = [hdr.clone(), Some(wgpu::ColorTargetState { format: wgpu::TextureFormat::Rg8Unorm, blend: None, write_mask: wgpu::ColorWrites::ALL })];
    let targets_tsr_post = [targets_tsr[0].clone(), targets_tsr[1].clone(), hdr.clone()];
    let targets_std_post = [hdr.clone(), hdr.clone()];
    let targets_std = [hdr];
    let make = |label: &str, fs: &str, targets: &[Option<wgpu::ColorTargetState>]| {
        d.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some(label),
            layout: Some(layout),
            vertex: wgpu::VertexState { module: rm, entry_point: Some("resolve_vs"), compilation_options: Default::default(), buffers: &[] },
            primitive: Default::default(),
            depth_stencil: None,
            multisample: Default::default(),
            fragment: Some(wgpu::FragmentState { module: rm, entry_point: Some(fs), compilation_options: Default::default(), targets }),
            multiview_mask: None,
            cache: None,
        })
    };
    let resolve = if tsr { make("sky-resolve", "resolve_fs_tsr", &targets_tsr) } else { make("sky-resolve", "resolve_fs", &targets_std) };
    let post = post.then(|| if tsr { make("sky-resolve-post", "resolve_fs_tsr_post", &targets_tsr_post) } else { make("sky-resolve-post", "resolve_fs_post", &targets_std_post) });
    (resolve, pre_aa.then(|| make("sky-resolve-pre-aa", "resolve_fs_pre_aa", &targets_std)), post)
}

/// (the resident lab) The sky's pipelines built from its WGSL: the cloud volume and its
/// reconstruction, the clouds' passes made from the volume module (clouds.rs), the resolve and
/// its pre-AA twin, the bloom.
pub(crate) struct LabSkyPipes {
    volume: wgpu::ComputePipeline,
    recon: wgpu::ComputePipeline,
    clouds: [wgpu::ComputePipeline; 10],
    resolve: wgpu::RenderPipeline,
    resolve_pre_aa: Option<wgpu::RenderPipeline>,
    resolve_post: Option<wgpu::RenderPipeline>,
    bloom: [wgpu::ComputePipeline; 3],
    /// the lights' gathers (lamps, agents, cluster, props, shops, rank; the streaks' picks).
    lights: [wgpu::ComputePipeline; 6],
    streaks: [Option<wgpu::ComputePipeline>; 2],
    /// (`--screen-reflect`) the reflection pyramid's levels.
    reflect: Option<[wgpu::ComputePipeline; 2]>,
    /// the atmosphere tables: transmittance, multiple scattering, sky view; (`--spectral-sky`)
    /// airmass and the spectral multiple scattering; the aerial-perspective volume.
    atmo: [wgpu::ComputePipeline; 3],
    atmo_spec: [wgpu::ComputePipeline; 3],
    ap: wgpu::ComputePipeline,
}

impl SkyGpu {
    // Construction can be scoped to a different feature set than the thread
    // that later updates or resizes this renderer. The camera pipeline owns
    // the two additional levels for the lifetime of its uniforms.
    pub(crate) fn camera_on(&self, o: &SkyOptions) -> bool {
        o.cine_camera && o.cinematic && self.bloom_levels.len() == CAM_BLOOM_LEVELS
    }

    /// (the resident lab) The sky's pipelines built again from the shader sources in force,
    /// under the features it was made with, over its own layouts. None outside the lab.
    pub(crate) fn lab_pipes_build(&self) -> Option<LabSkyPipes> {
        let (features, hdr_format) = self.lab?;
        let d = &self.device;
        Some(crate::look::with_shader_features(features, || {
            let module = |label: &str, src: String| crate::pipeline_threads::module(&d, Some(label), &src);
            let layout = |label: &str, bgl: &wgpu::BindGroupLayout| d.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some(label), bind_group_layouts: &[Some(bgl)], immediate_size: 0 });
            let compute = |label: &str, l: &wgpu::PipelineLayout, m: &wgpu::ShaderModule, e: &str| {
                d.create_compute_pipeline(&wgpu::ComputePipelineDescriptor { label: Some(label), layout: Some(l), module: m, entry_point: Some(e), compilation_options: Default::default(), cache: None })
            };
            let common = crate::look::look_common_source();
            let (vol_src, _) = crate::wgsl!("sky_volume.wgsl").split_once("// ---- noise module").expect("noise marker");
            let vm = module("sky_volume.wgsl", volume_source(&common, vol_src));
            let rcm = module("sky_recon.wgsl", recon_source(&common));
            let rm = module("sky_resolve.wgsl", crate::ambient::terrain_receivers::resolve(
                crate::lumen_haze::receivers::resolve(self.glass_history.reader(resolve_source(&common)), self.haze_receivers.is_some()),
                self.terrain_receivers.is_some()));
            let bm = module("sky_bloom.wgsl", bloom_source());
            let bl = layout("sky-bloom-layout", &self.bloom_bgl);
            let lights_streaks;
            let am = module("sky_atmo_luts.wgsl", format!("{}\n{}\n{}", crate::wgsl!("sky_common.wgsl"), crate::wgsl!("sky_atmo.wgsl"), crate::wgsl!("sky_atmo_luts.wgsl")));
            let al = layout("sky-atmo-layout", &self.atmo_pipes[0].get_bind_group_layout(0));
            let atmo_pipes = [compute("sky_atmo_trans", &al, &am, "at_trans_main"), compute("sky_atmo_ms", &al, &am, "at_ms_main"), compute("sky_atmo_view", &al, &am, "at_view_main")];
            let atmo_spec_pipes = [compute("sky_atmo_airmass", &al, &am, "at_airmass_main"), compute("sky_atmo_ms_spec", &al, &am, "at_ms_spec_main"), compute("sky_atmo_ms_spec_bounce", &al, &am, "at_ms_spec_bounce_main")];
            let ap_pipe = compute("sky_atmo_ap", &layout("sky-ap-layout", &self.ap_pipe.get_bind_group_layout(0)), &am, "at_ap_main");
            let (resolve, resolve_pre_aa, resolve_post) = resolve_pipes(d, &layout("sky-resolve-layout", &self.resolve_bgl), &rm, hdr_format, self.tsr_compiled, self.resolve_pre_aa_pipe.is_some(), self.resolve_post_pipe.is_some());
            LabSkyPipes {
                volume: compute("sky_volume", &layout("sky-volume-layout", &self.volume_bgl), &vm, "vol_main"),
                recon: compute("sky_recon", &layout("sky-recon-layout", &self.recon_bgl), &rcm, "rc_main"),
                clouds: self.clouds.lab_pipes_build(d, &vm),
                resolve,
                resolve_pre_aa,
                resolve_post,
                bloom: [compute("bloom_prefilter", &bl, &bm, "bloom_prefilter"), compute("bloom_down", &bl, &bm, "bloom_down"), compute("bloom_up", &bl, &bm, "bloom_up")],
                lights: {
                    let lm = module("sky_lights.wgsl", lights_source());
                    let ll = layout("sky-lights-layout", &self.lights_pipes[0].get_bind_group_layout(0));
                    let streaks = [self.streaks_pipe.as_ref().map(|_| "lights_streaks"), self.lamp_streaks_pipe.as_ref().map(|_| "lights_lamp_streaks")];
                    lights_streaks = streaks.map(|e| e.map(|e| compute(e, &ll, &lm, e)));
                    ["lights_lamps", "lights_agents", "lights_cluster", "lights_props", "lights_shops", "lights_rank"].map(|e| compute(e, &ll, &lm, e))
                },
                streaks: lights_streaks,
                reflect: self.reflect.as_ref().map(|r| r.lab_pipes_build(d)),
                atmo: atmo_pipes,
                atmo_spec: atmo_spec_pipes,
                ap: ap_pipe,
            }
        }))
    }

    /// (the resident lab) Draw with `p` from now on; returns the pipelines drawn with until now.
    pub(crate) fn lab_pipes_swap(&mut self, p: LabSkyPipes) -> LabSkyPipes {
        use std::mem::replace as r;
        LabSkyPipes {
            volume: r(&mut self.volume_pipe, p.volume),
            recon: r(&mut self.recon_pipe, p.recon),
            clouds: self.clouds.lab_pipes_swap(p.clouds),
            resolve: r(&mut self.resolve_pipe, p.resolve),
            resolve_pre_aa: r(&mut self.resolve_pre_aa_pipe, p.resolve_pre_aa),
            resolve_post: r(&mut self.resolve_post_pipe, p.resolve_post),
            bloom: r(&mut self.bloom_pipes, p.bloom),
            lights: r(&mut self.lights_pipes, p.lights),
            streaks: {
                let [a, b] = p.streaks;
                let keep = |slot: &mut Option<wgpu::ComputePipeline>, n: Option<wgpu::ComputePipeline>| match (n, slot.as_mut()) {
                    (Some(n), Some(s)) => Some(r(s, n)),
                    (n, _) => n,
                };
                [keep(&mut self.streaks_pipe, a), keep(&mut self.lamp_streaks_pipe, b)]
            },
            reflect: match (p.reflect, self.reflect.as_mut()) {
                (Some(n), Some(rp)) => Some(rp.lab_pipes_swap(n)),
                (n, _) => n,
            },
            atmo: {
                // the tables are kept while the medium and sun hold: made again with the new passes.
                let s = self.state.get_mut().unwrap();
                (s.atmo_built, s.atmo_view_built, s.ap_built) = (None, None, None);
                r(&mut self.atmo_pipes, p.atmo)
            },
            atmo_spec: r(&mut self.atmo_spec_pipes, p.atmo_spec),
            ap: r(&mut self.ap_pipe, p.ap),
        }
    }
}

/// The resolve's source after the common look source: (`// sf:ESCALATORS`) the running belts'
/// step motion (escalators.rs `wgsl_motion`), then sky_resolve.wgsl, with the frame's features.
pub(crate) fn resolve_source(common: &str) -> String {
    let text = format!("{common}\n{}\n{}", crate::look::sf_select(&crate::escalators::wgsl_motion()), crate::room_air::resolve(crate::lumen_haze::beams::resolve(crate::lumen_haze::resolve(crate::look::sf_select(crate::wgsl!("sky_resolve.wgsl"))))));
    // (`--edge-history`) only with the switch or in the lab
    let text = crate::edge_history::patch(&text, crate::edge_history::compiled());
    let text = crate::history_sharp::patch(&text, crate::history_sharp::compiled()).into_owned();
    let text = crate::carried_history::patch(&text, crate::carried_history::compiled()).into_owned();
    // (`--cloud-form`) no repaint of the march's clouds
    crate::cloud_form::resolve(text, crate::cloud_form::compiled())
}

/// (`--dynamic-res`) Patch `sky_volume.wgsl` with active DRS sub-rectangle dimensions only when
/// `ShaderFeatures::drs` is enabled, keeping `sky_volume.wgsl` raw-valid and byte-identical when off.
const DRS_VOLUME_DIMS_ANCHOR: &str = "    let od = vec2<i32>(textureDimensions(vol_out));\n    let hp = vec2<i32>(gid.xy);\n    if (hp.x >= od.x || hp.y >= od.y) {\n        return;\n    }\n    let dd = vec2<i32>(textureDimensions(vol_depth));\n    // the depth texel this volume texel stands for (full or half resolution)\n    let sc = max(dd.x / max(od.x, 1), 1);";
const DRS_VOLUME_DIMS_PATCH: &str = "    let od_alloc = vec2<i32>(textureDimensions(vol_out));\n    let dd_alloc = vec2<i32>(textureDimensions(vol_depth));\n    let sc_alloc = max(dd_alloc.x / max(od_alloc.x, 1), 1);\n    let dd = select(dd_alloc, clamp(max(vec2<i32>(skyu.drs.xy), vec2<i32>(1)), vec2<i32>(1), dd_alloc), skyu.drs.x > 0.5);\n    let od = select(od_alloc, clamp(max(dd / sc_alloc, vec2<i32>(1)), vec2<i32>(1), od_alloc), skyu.drs.x > 0.5);\n    let hp = vec2<i32>(gid.xy);\n    if (hp.x >= od.x || hp.y >= od.y) {\n        return;\n    }\n    // the depth texel this volume texel stands for (full or half resolution)\n    let sc = max(dd.x / max(od.x, 1), 1);";
const DRS_VOLUME_PREV_ANCHOR: &str = "                let pd = vec2<i32>(textureDimensions(vol_prevz));\n                let hz = textureLoad(vol_prevz, clamp(vec2<i32>(puv * vec2<f32>(pd)), vec2<i32>(0), pd - 1), 0).r;\n                let same = select(hz >= 0.0 && abs(hz - dist) < 0.05 * dist + 1.0, hz < 0.0, d <= 0.0);\n                if (same) {\n                    let h = textureSampleLevel(vol_prev, vol_lin, puv, 0.0);";
const DRS_VOLUME_PREV_PATCH: &str = "                let pd_alloc = vec2<i32>(textureDimensions(vol_prevz));\n                let pd = select(pd_alloc, clamp(max(vec2<i32>(skyu.drs.zw) / sc_alloc, vec2<i32>(1)), vec2<i32>(1), pd_alloc), skyu.drs.z > 0.5);\n                let hz = textureLoad(vol_prevz, clamp(vec2<i32>(puv * vec2<f32>(pd)), vec2<i32>(0), pd - 1), 0).r;\n                let same = select(hz >= 0.0 && abs(hz - dist) < 0.05 * dist + 1.0, hz < 0.0, d <= 0.0);\n                if (same) {\n                    let h = textureSampleLevel(vol_prev, vol_lin, drs_clamp_uv(puv, vec2<f32>(pd), vec2<f32>(pd_alloc)), 0.0);";

pub(crate) fn drs_volume(vol_src: &str) -> std::borrow::Cow<'_, str> {
    if !crate::look::shader_features().drs {
        return std::borrow::Cow::Borrowed(vol_src);
    }
    debug_assert!(vol_src.contains(DRS_VOLUME_DIMS_ANCHOR), "sky_volume.wgsl missing DRS dims anchor");
    debug_assert!(vol_src.contains(DRS_VOLUME_PREV_ANCHOR), "sky_volume.wgsl missing DRS prev anchor");
    std::borrow::Cow::Owned(
        vol_src
            .replacen(DRS_VOLUME_DIMS_ANCHOR, DRS_VOLUME_DIMS_PATCH, 1)
            .replacen(DRS_VOLUME_PREV_ANCHOR, DRS_VOLUME_PREV_PATCH, 1),
    )
}

/// (`--motion-vectors`) Reactive mask for falling rain streaks in `sky-velocity`.
/// Appended to `sky_fx.wgsl` only when `ShaderFeatures::motion_vectors` is enabled so
/// `sky_fx.wgsl` keeps `--lamp-ownership` as its sole `// sf:` switch block.
const RAIN_VEL_FS_WGSL: &str = r#"
/// (`--motion-vectors`) Reactive mask for falling rain streaks in `sky-velocity`.
/// Reuses `rain_vs` and writes `2000.0 + reactive * 1000.0` so TAA drops stale history on
/// streaks while `motion_blur.wgsl` (`abs(v.x) < 1000.0`) ignores them.
@fragment
fn rain_vel_fs(in: FxOut) -> @location(0) vec4<f32> {
    if (skyu.taa.w <= 0.0005 && (u32(look.fog_color.w + 0.5) & 256u) == 0u) {
        discard;
    }
    let e = max(1.0 - abs(in.uv.x), 0.0);
    let vc_on = sky_vol_clouds_on(skyu.cirrus);
    let edge = select(e, e * e, vc_on);
    let tip = max(1.0 - in.uv.y * in.uv.y, 0.0);
    let along = select(0.6 + 0.4 * (1.0 - abs(in.uv.y)), tip * (0.65 + 0.35 * clamp(-in.uv.y, 0.0, 1.0)), vc_on);
    let a = in.color.w * edge * along;
    if (a < 0.015) {
        discard;
    }
    let reactive = clamp(a * 4.5, 0.25, 0.95);
    return vec4<f32>(2000.0 + reactive * 1000.0, 0.0, 0.0, 1.0);
}
"#;

pub(crate) fn fx_source(common: &str) -> String {
    let mv = if crate::look::shader_features().motion_vectors { RAIN_VEL_FS_WGSL } else { "" };
    format!("{common}\n{}{mv}", crate::look::sf_select(crate::wgsl!("sky_fx.wgsl")))
}

/// The volume's source after the common look source: sky_volume.wgsl up to its noise module,
/// the clouds (sky_clouds.wgsl), and (`--night-sky`) the switch's glow and night_sky.wgsl.
pub(crate) fn volume_source(common: &str, vol_src: &str) -> String {
    let vol = night_sky_volume(vol_src);
    let vol = drs_volume(&vol);
    // (`--fog-sea`) the fog layer seen from above, only with the switch or in the lab
    let sea = crate::fog_sea::compiled();
    let vol = crate::fog_sea::patch(&vol, sea);
    // (`--cloud-form`) the same way, after the sea's dusk light
    let form = crate::cloud_form::compiled();
    let vol = crate::cloud_form::volume(&vol, form);
    format!("{common}\n{vol}\n{}{}{}", crate::cloud_form::clouds(crate::wgsl!("sky_clouds.wgsl"), form), night_sky_wgsl(), crate::fog_sea::wgsl(sea))
}

/// The aerial-perspective volume: texels (azimuth about the sun, elevation, distance) and reach.
pub const AP_SIZE: [u32; 3] = [32, 32, 32];
pub const AP_REACH_KM: f32 = 40.0;

// Secondary rays do not bind the moving cloud map. Reproduce the
// continuous-deck part of sky_cloud_transmittance, including the clear
// and no-cloud limits. This is not a visibility factor for sky or lamps.
fn transport_beam(cover: f32, deck_sun: bool, mean: f32, altitude: f64) -> f32 {
    if altitude <= 0. { return 1.; }
    let stratus = ((cover - 0.75) / if deck_sun { 0.10 } else { 0.20 }).clamp(0., 1.);
    1. - (1. - mean.clamp(0., 1.)) * stratus
}

#[derive(Clone, Copy)]
pub(crate) struct SourceTransport {
    pub indoor_units_per_cd: f32,
    pub sun_transmission: f32,
}

/// One light as the GPU reads it (sky_light.wgsl `SkyLight`), 64 bytes.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable, Debug, Default, PartialEq)]
pub struct GpuLight {
    pub pos: [f32; 3],
    /// Candela for the static lamps (scaled to irradiance units per frame), units on the frame list.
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
const _: () = assert!(std::mem::size_of::<GpuLight>() == 64);

impl GpuLight {
    fn for_gather(l: &LampLight, source_lighting: bool) -> Self {
        let mut g = Self::from_lamp(l);
        if source_lighting && !powered_lamp(l) {
            // Lamp spread derives a new range from the head's height,
            // and the bounce also uses that height. Both must stay off.
            g.intensity = 0.;
        } else {
            g.size = (l.candela / eo_sky::photometry::LAMP_POOL_PEAK_LUX).sqrt() as f32;
        }
        g
    }

    /// Keep the actual registered GPU values for ownership of cached
    /// lighting. An unpowered entry cannot contribute, even if it moves.
    pub(crate) fn editor_sources(mut gpu: Vec<Self>) -> Option<std::sync::Arc<[Self]>> {
        gpu.retain(|g| g.intensity > 0.);
        (!gpu.is_empty()).then(|| gpu.into())
    }

    fn registered(l: &LampLight) -> Self {
        // Static authored spotlights share the input Street variant but
        // carry their own cones. Their candela do not encode pole height.
        let mut g = Self::for_gather(l, true);
        if l.kind == LampKind::Street {
            g.kind = 3;
        }
        g.size = 0.;
        g.pad = REGISTERED_MARK;
        g
    }

    pub fn from_lamp(l: &LampLight) -> Self {
        let f = |v: [f64; 3]| v.map(|x| x as f32);
        // A plain point has no cone. Use a ramp ending at the minimum
        // direction cosine so every raster consumer gets unit weight, even
        // on the back axis. rt_local_lobe distinguishes this pair from the
        // negative cutoffs on kind-2 vehicle lights.
        let (outer, inner) = if l.kind == LampKind::Point && l.cos_outer == 0. && l.cos_inner == 0. {
            (-2., -1.)
        } else {
            (l.cos_outer as f32, l.cos_inner as f32)
        };
        Self {
            pos: f(l.pos),
            intensity: l.candela as f32,
            color: f(l.color),
            range: l.range as f32,
            dir: f(l.dir),
            cos_outer: outer,
            cos_inner: inner,
            kind: match l.kind {
                LampKind::Street => 0,
                LampKind::Headlight => 1,
                LampKind::Point => 2,
            },
            size: 0.0,
            pad: 0.0,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct LtParams {
    counts: [u32; 4],
    scale: [f32; 4],
    /// props lamps: units per JS candela (lamps on), any props tile resident (1/0).
    props: [f32; 4],
    /// The waterside cells: the grid corner x, z, the cell (m); columns, rows.
    water: [f32; 4],
    water_n: [u32; 4],
    /// (lighting, `--light-shadows`) SF's 3000 K LED lamps: rgb the colour a
    /// street lamp of the JS role takes (unit luminance), w 1 on (0: as before);
    /// `led_key` that role's chromaticity key (largest channel 1), w the tolerance.
    led: [f32; 4],
    led_key: [f32; 4],
    /// (`--shop-light`) the shop windows' lights: how many, units per candela
    /// (the lamps' scale times the rooms' dusk; 0 without them), the drawn
    /// hour, the eye distance they are gathered within (sky_lights.wgsl `lights_shops`).
    shops: [f32; 4],
    /// Editor sources occupy [city, lamp_count), before any signal lenses.
    editor_slots: [u32; 2],
    editor_scale: f32,
    editor_pad: u32,
    /// (`--supermarket`) the walkable market's practicals, open day and night: x units per
    /// candela (0 without them), y the eye distance they are gathered within
    /// (sky_lights.wgsl `lt_interior_shop`). Written only with the market's shader code
    /// compiled in (`SkyGpu::lt_params_len`): the uniform as before without it.
    interior: [f32; 4],
}

/// Configure the real non-interior gather prefix for the shadow-candidate probe.
#[cfg(test)]
pub(crate) fn vehicle_gather_fixture(agent_count: u32) -> Vec<u8> {
    let p = LtParams {
        counts: [0, agent_count, FRAME_LIGHT_CAP, 1],
        scale: [0., 1., 0., 45.],
        ..LtParams::zeroed()
    };
    bytemuck::bytes_of(&p)[..std::mem::offset_of!(LtParams, interior)].to_vec()
}

/// The mask words: the props tiles resident (STREET_TILE_M keys -128..127 on
/// each axis), then the waterside cells (up to `WATER_CELLS_MAX` squared).
const TILE_WORDS: usize = 2048;
pub const WATER_CELLS_MAX: usize = 512;
const MASK_WORDS: usize = TILE_WORDS + WATER_CELLS_MAX * WATER_CELLS_MAX / 32;
/// (`--look cinematic`, stage L2) the street lamp palette's grid after the
/// waterside cells (eo-sky `cine_lamps::PaletteGrid`, a byte a cell, four a
/// word), up to `PALETTE_CELLS_MAX` on a side; allocated only with
/// SF_CINEMATIC compiled in.
pub const PALETTE_CELLS_MAX: usize = 1024;
const PALETTE_WORDS: usize = PALETTE_CELLS_MAX * PALETTE_CELLS_MAX / 4;

struct Targets {
    /// Scaled scene resolution `(rw, rh)` for volume/recon/vel (equals `size` when `render_scale == 1.0`).
    render_size: (u32, u32),
    /// Native output resolution `(W, H)` for history, post_hdr, reflect pyramid, and bloom.
    size: (u32, u32),
    hdr_format: wgpu::TextureFormat,
    /// The volume and its view distance, one pair per history parity (the
    /// pass reprojects the other pair: temporal accumulation).
    vol: [wgpu::TextureView; 2],
    volz: [wgpu::TextureView; 2],
    /// the reconstructed full-resolution volume and its distance, per parity.
    full: [wgpu::TextureView; 2],
    fullz: [wgpu::TextureView; 2],
    hist: [wgpu::TextureView; 2],
    /// (`--tsr`) Per-pixel temporal confidence (R) and thin-detail lock (G) ping-pong targets
    /// (`Rg8Unorm`, native `out_size`). `None` when `!tsr_compiled` (zero VRAM on `medium`).
    tsr_conf: Option<[wgpu::TextureView; 2]>,
    /// Non-history native-res resolved HDR output (copied from `hist[parity]` after `sky-resolve`,
    /// or written directly by MetalFX when `--metalfx` is active; `None` on `medium` for zero VRAM cost).
    post_hdr: Option<wgpu::TextureView>,
    /// (`--metalfx`) Lazily allocated pre-AA linear HDR target (`alloc_render_size`, `Rgba16Float`)
    /// written by `resolve_fs_pre_aa` and consumed by `MTLFXTemporalScaler`. `None` (`0 B`) until MetalFX runs.
    mfx_color: Option<wgpu::TextureView>,
    vel: wgpu::TextureView,
    _mips: Vec<wgpu::TextureView>,
    ups: Vec<wgpu::TextureView>,
    /// Bind groups that depend on the scene's depth and HDR textures.
    scene: Option<(wgpu::Texture, wgpu::Texture, SceneBinds)>,
    /// (lighting) the lit fog binding's generation the scene binds were made with.
    lit_fog_gen: u64,
    bloom_bgs: [Vec<wgpu::BindGroup>; 2],
    /// Cached level-0 bloom prefilter bind group when `encode_bloom` reads a custom `src_hdr` or `cam_state`.
    bloom_custom_bg: Option<(wgpu::Texture, Option<wgpu::Buffer>, wgpu::BindGroup)>,
    bytes: u64,
    /// (`--screen-reflect`) the histories' mip chain (sky_reflect.rs).
    pyr: Option<crate::sky_reflect::ReflectTargets>,
}

/// (`--glass-reproject`) the resolve's glass inputs: the RT G-buffer's normal and the opaque
/// glass's traced reflection, and the transparent panes' mirror-image distances.
type GlassReprojectViews = (Option<(wgpu::TextureView, wgpu::TextureView)>, Option<wgpu::TextureView>);

struct SceneBinds {
    /// volume[p] writes volume p and reprojects volume 1 - p.
    volume: [wgpu::BindGroup; 2],
    /// recon[p] writes full p from volume p and full 1 - p.
    recon: [wgpu::BindGroup; 2],
    resolve: [wgpu::BindGroup; 2],
}

/// Shadow-casting interior practicals can be the only lamps powered by
/// day. Index their gather regions at upload, independently of fog and
/// sprite activity. A frame only visits candidates in the eye's cell.
#[derive(Default)]
struct InteriorShadowLights {
    cells: std::collections::HashMap<[i32; 2], Vec<crate::shop_lights::GpuShopLight>>,
    live: bool,
}

impl InteriorShadowLights {
    fn for_features(f: crate::look::ShaderFeatures) -> Option<Self> {
        (f.source_lighting && (f.supermarket || f.interior_volumes_active())
            && f.lx_bits & crate::look::LX_BIT_LIGHT_SHADOWS != 0)
            .then(Self::default)
    }

    fn cell(v: f32) -> i32 {
        (v / crate::shop_lights::reach_m(1) as f32).floor() as i32
    }

    // Match sky_lights.wgsl lt_interior_shop, including the underground cap.
    fn reach(y: f32) -> f32 {
        let r = crate::shop_lights::reach_m(1) as f32;
        if y < 1.5 { r.min(48.0) } else { r }
    }

    fn replace(&mut self, lights: &[crate::shop_lights::GpuShopLight]) {
        self.live = false;
        self.cells.clear();
        for l in lights {
            if l.kind & crate::shop_lights::INTERIOR_SHADOW_FLAG == 0
                || !crate::shop_lights::gathers_interior(l, true)
            {
                continue;
            }
            let [x, y, z] = l.pos;
            let r = Self::reach(y);
            for i in Self::cell(x - r)..=Self::cell(x + r) {
                for j in Self::cell(z - r)..=Self::cell(z + r) {
                    self.cells.entry([i, j]).or_default().push(*l);
                }
            }
        }
    }

    fn visible(&self, cam: &Camera, day: f32, night: f32) -> bool {
        let cell = [Self::cell(cam.eye.x), Self::cell(cam.eye.z)];
        let Some(lamps) = self.cells.get(&cell) else { return false };
        let fwd = cam.forward();
        let right = cam.right();
        let up = right.cross(fwd);
        let tan = (0.5 * cam.fov_y_deg.to_radians()).tan();
        lamps.iter().any(|l| {
            let scale = if l.security > 0.5 { day } else { night };
            let delta = glam::Vec3::from(l.pos) - cam.eye;
            let underground = l.pos[1] < 1.5;
            if scale <= 0. || (underground && delta.y.abs() > 10.5) || delta.length() > Self::reach(l.pos[1]) {
                return false;
            }
            // Same widened frustum as lt_visible. Only flagged practicals
            // enter this index, so the underground range limit is 10 m.
            let r = if underground { l.range.min(10.) } else { l.range };
            let z = fwd.dot(delta);
            let h = z.max(0.1) * tan;
            z >= -r && z - r <= CLUSTER_FAR_M
                && right.dot(delta).abs() <= h * cam.aspect + 1.5 * r
                && up.dot(delta).abs() <= h + 1.5 * r
        })
    }
}

fn shadow_sources_on(lights: bool, ordinary: bool, lamp_maps: bool, interior: Option<&InteriorShadowLights>) -> bool {
    lights && (ordinary || (lamp_maps && interior.is_some_and(|s| s.live)))
}

/// The agents as the light gather has them: how many this frame has, and the bind group with
/// their buffers. The frame's numbers are written before the group is, so a group that waits to be
/// built again must leave the count standing: with both gone, every car's lights went out for a
/// frame each time a street tile brought its windows' lights.
struct AgentsBound<G> {
    count: Option<u32>,
    group: Option<G>,
}

impl<G> Default for AgentsBound<G> {
    fn default() -> Self {
        Self { count: None, group: None }
    }
}

impl<G> AgentsBound<G> {
    /// Another buffer of the group changed: built again when the agents are bound next.
    fn stale(&mut self) {
        self.group = None;
    }
}

struct State {
    opts: SkyOptions,
    /// Regional water reads this frame's sky before the volume pass.
    regional: bool,
    frame: u32,
    rain_start_s: f64,
    world_s: f64,
    dt: f64,
    prev_vp: Option<glam::Mat4>,
    prev_eye: glam::Vec3,
    jitter: [f32; 2],
    prev_jitter: [f32; 2],
    history_valid: bool,
    /// Which history texture the coming resolve writes.
    parity: usize,
    /// (`--dynamic-res`) Current and previous frame active scene sub-rect `(rw, rh)` inside the
    /// fixed `out_size` scene targets (`(0, 0)` when unset -> falls back to `out_size`).
    cur_render_size: (u32, u32),
    prev_render_size: (u32, u32),
    adapt: eo_sky::night::Adaptation,
    /// the forward the meter last metered (a turn of more than ~30 deg snaps the adaptation, as a cut does).
    meter_fwd: Option<glam::Vec3>,
    /// the scene meter (`--no-scene-meter`): after a cut or a turn, the frame
    /// from which a reading counts as the new view's (its first snaps the adaptation).
    meter_snap_after: Option<u32>,
    interior_meter: Option<crate::interior_meter::InteriorMeter>,
    /// (`--subway-art`, `set_station`) an underground station's camera zone.
    station: Option<StationZone>,
    /// (`--subway-art`, `set_enclosure`) underground station enclosure & daylight portals
    /// for skipping exterior-only GPU passes (`--no-underground-cull`).
    enclosure: Option<UndergroundEnclosure>,
    /// This frame's underground visibility classification (updated by `eval_underground`).
    ug_frame: UndergroundFrame,
    exterior_camera: Option<crate::interior_meter::ExteriorCamera>,
    frame_bloom: bool,
    /// `lamp_face_gain` of the last frame.
    lamp_faces: f32,
    /// the uniform's bloom terms this frame (`bloom_terms`).
    bloom_terms: [f32; 4],
    /// Froxel cluster grid & camera basis for ReSTIR DI (`cluster_di_params`):
    /// `(cam_right + nightness, cam_up + lamps_on, cluster, [gx, gy, gz, cap])`.
    cluster_di: ([f32; 4], [f32; 4], [f32; 4], [u32; 4]),
    /// the frame of the last cut or turn the scene meter snapped for: no reading
    /// older (of the view before it) sets the exposure after it.
    meter_floor: u32,
    /// the aerosol density the transmittance and multiple-scattering
    /// tables were built for (they depend on the medium only; rebuilt on a change).
    atmo_built: Option<[[f32; 4]; 5]>,
    /// the medium the tables are built for (`atmo_m`, `atmo_s`, `atmo_r`, `atmo_o`), the rebuild key.
    atmo_medium: [[f32; 4]; 5],
    /// (`--night-sky`) the street lamp inventory's glow (`set_lamps_with_registered_prefix`); none
    /// without the switch.
    city_glow: Option<eo_sky::night_sky::CityGlow>,
    /// exact input key `(medium, sun_dir_bits, r0_bits)` for the sky-view and aerial-perspective LUTs
    /// (`at_view_main` and `at_ap_main` depend only on medium, `skyu.atmo.xyz`, and `AT_R + max(eye.y, 1.0) * 0.001`).
    // Calibration and weather read from the same frame as the sky pass.
    reflection_daylight: [[f32; 4]; 2],
    atmo_view_key: Option<([[f32; 4]; 5], [u32; 3], u32)>,
    atmo_view_built: Option<([[f32; 4]; 5], [u32; 3], u32)>,
    ap_built: Option<([[f32; 4]; 5], [u32; 3], u32)>,
    /// the (hour, weather) the histories were made under; frames left to discard after a change; frames of history since the last cut.
    hist_look: Option<(f64, (i64, i64, i64))>,
    recut: u32,
    /// a cut seen by `update` holds until a frame is encoded: a loop that
    /// updates many times before it draws (a capture's settle) used up the cut and
    /// the recut frames without drawing them, and the next card kept the last
    /// card's sky (its sun, its pink horizon, its clouds) in the histories.
    cut_hold: bool,
    hist_n: u32,
    /// The hour of the last update and the updates left of a fast clock (`CLOCK_FAST_H`).
    clock: (Option<f64>, u8),
    terms: Option<eo_sky::SkyTerms>,
    // The scales actually uploaded to the raster shaders. A dedicated lamp
    // can be outside the camera gather while still illuminating a traced hit.
    transport: Option<SourceTransport>,
    exposure: f64,
    agents_bg: AgentsBound<wgpu::BindGroup>,
    /// The depth texture usable by the passes after the city (single-sample, bindable).
    depth_ok: bool,
    weather_cache: Option<(f64, eo_sky::WeatherState)>,
    /// (continuous weather) The schedule's walk and ground water for the world
    /// clock, and its state at the last clock asked (several readers a frame).
    continuous: Option<eo_sky::weather::ContinuousSchedule>,
    weather_now: Option<(f64, eo_sky::WeatherState)>,
    /// The props slice's lamp lights and their count (bound with the lights), and the light bind group without agents.
    props: Option<(wgpu::Buffer, wgpu::Buffer)>,
    lights_bg0: Option<wgpu::BindGroup>,
    /// The props tiles resident (their mask words as last written) and the waterside grid.
    tiles: Vec<u32>,
    pools: Option<lamp_pools::PoolMap>,
    water: ([f32; 4], [u32; 4]),
    /// (`--look cinematic`, stage L2) the lamp palette's grid: its cell (m; 0
    /// none), columns, rows (`set_lamp_palette`; its corner is the waterside grid's).
    palette: (f32, u32, u32),
    /// `--smooth-time` (`LightingOptions::smooth_time`): no exposure snap but a
    /// camera cut, histories kept through small weather steps (see `update`).
    smooth: bool,
    /// Stage A8 (`--tunnels`, `set_bore`): how far into a tunnel's bore the
    /// eye is (None outside), and whether bores with lamps are drawn (their
    /// lamps are lit by day too). None and false without tunnels.
    bore_depth: Option<f64>,
    portal_meter: PortalMeter,
    tunnel_lamps: bool,
    // Inputs actually used by the last frame, exposed only to --light-samples.
    light_probe: [f64; 3],
    cpu_meter_read: bool,
    /// (water-look, `--dive-meter`, `set_dive`) the eye is under the water: the
    /// exposure is the in-air card's, the dive's own meter (underwater.wgsl
    /// `uw_meter`) the rest; false without the switch.
    dive: bool,
    /// Whether any local light is lit this frame (street lamps, vehicle lamps or
    /// a bore's lamps, with the lights on): the lit fog has nothing to scatter otherwise.
    lights_live: bool,
    editor_sources: Option<std::sync::Arc<[GpuLight]>>,
    /// (`--idle-lamp-maps-rest`) this frame's gather numbers, and the shop records that get maps.
    map_sources: Option<crate::lamp_maps_rest::Sources>,
    /// Whether any luminaire sprite emitter is active (street lamps or bore lamps).
    sprites_live: bool,
    /// Street lamps only, using the values uploaded for this frame.
    far_lamps_live: bool,
    /// Whether any shop window lights are active this frame.
    shops_live: bool,
    /// Whether rain streaks are active this frame (`rate > 0`).
    rain_live: bool,
    /// Whether the sun is high enough (`altitude_deg > -4.0`) for daytime froxel god rays.
    sun_shafts_live: bool,
    /// Key direction when the cloud-shadow map last did a full refresh; moves past ~0.35 deg
    /// (`--smooth-time` or `[`/`]` time scrubbing) trigger an immediate full refresh.
    prev_shadow_sun: Option<[f32; 3]>,
    shadow_full_refresh: bool,
    /// Sun direction when `cl_refl` last did a full refresh (~1.5 deg threshold).
    prev_refl_sun: Option<[f32; 3]>,
    refl_full_refresh: bool,
    /// 2 km snapped XZ origin and sun direction for the 3D cloud radiance cache (`--cloud-sculpt`).
    prev_rad_origin: Option<[f32; 2]>,
    prev_rad_sun: Option<[f32; 3]>,
    rad_full_refresh: bool,
    /// (lighting, `--light-shadows`) the street lamps in SF's 3000 K LED colour
    /// (`eo_sky::lights::led_street_lamp_color`): the gather's lamps, their
    /// luminaires and the city's glow. Off: the JS role's 0xffc46a, as before.
    led: bool,
    /// (`--photo-finish`, stage W4: `LookOptions::photo_finish`) San Francisco's
    /// measured air in the tables and the aerial perspective (eo-sky `photo`),
    /// and a lens's bloom (eo-look `tone::PHOTO_BLOOM_*`). 0: as before.
    photo: u8,
    /// (`--shop-light`) the shop windows' lights (shop_lights.rs `GpuShopLight`)
    /// and how many: bound with the lights at binding 12 (None: a stand-in).
    shops: Option<(wgpu::Buffer, u32)>,
    /// (lab) the lamps as the game last wrote them, for `lab_lamp_off`.
    lab_shops: Vec<crate::shop_lights::GpuShopLight>,
    /// Probe outputs, white balance, gather membership and shadow candidates.
    room_lights: room_lights::RoomLights,
    /// (`--lamp-kinds`) where the shop records that give lamps stand, whether a resident props tile
    /// holds a bore's lamp (until the app says: maybe), and the frames in a row the light list
    /// could hold interior tubes alone.
    lamp_records: crate::lamp_kinds::Records,
    tunnel_prop_lamps: bool,
    tube_frames: u32,
}

/// The sky textures have one producer per frame. A cloud refresh is
/// absent, staggered (false), or a full rebuild on a cut (true).
#[derive(Default)]
struct SkyTables {
    atmosphere: bool,
    spectral_sky: bool,
    ap_lut: bool,
    radiance: Option<bool>,
    reflection: Option<bool>,
}

impl State {
    fn take_sky_tables(&mut self, before_ground: bool) -> SkyTables {
        if before_ground != self.regional || self.ug_frame.no_sky_portal {
            return SkyTables::default();
        }
        let o = &self.opts;
        let volume = o.needs_volume();
        SkyTables {
            // The regional sky view needs neither scene depth nor fog.
            // Build the aerial table only when the volume will use it.
            atmosphere: o.atmosphere && (volume || (self.regional && o.phys_sky)),
            spectral_sky: o.spectral_sky,
            ap_lut: o.ap_lut && volume,
            radiance: (o.cloud_sculpt && o.volumetric_clouds && o.clouds)
                .then(|| std::mem::take(&mut self.rad_full_refresh)),
            reflection: (o.volumetric_clouds && (o.clouds || (o.fog && o.marine_fog)))
                .then(|| std::mem::take(&mut self.refl_full_refresh)),
        }
    }

    /// (continuous weather) The schedule's walk and ground water for the seed in force.
    fn continuous_schedule(&mut self) -> &mut eo_sky::weather::ContinuousSchedule {
        let seed = self.opts.seed;
        if self.continuous.as_ref().is_none_or(|c| c.seed != seed) {
            self.continuous = Some(eo_sky::weather::ContinuousSchedule::new(seed));
        }
        self.continuous.as_mut().unwrap()
    }

    /// (continuous weather) The schedule's weather at the world clock (once per
    /// clock value: the look, the water, the props and the frame's uniforms read it).
    fn continuous_weather(&mut self) -> eo_sky::WeatherState {
        let t = self.world_s;
        if let Some((at, w)) = self.weather_now {
            if at == t {
                return w;
            }
        }
        let w = self.continuous_schedule().state(t);
        self.weather_now = Some((t, w));
        w
    }
}

/// The wind for what runs on the clock (a phase or an offset that is the wind
/// times the clock: the rain's drift, the crowns' sway, the puddles' ripples,
/// the cloud decks, the sea's plan) and the gust it is drawn with. With the
/// continuous weather the sustained wind (the weather's wind over its gust)
/// and a gust of 1: the schedule's gust is an 11.3 and 29.7 s oscillation of
/// +-35 % (eo-sky weather `GUST_*`), and a change of a rate that multiplies a
/// clock of hundreds of seconds moves its phase by the clock times the change
/// (a gust's 0.04 in a second at 900 s: 160 m of rain drift, 55 rad of a
/// crown's sway); stepped once a second it jumped them, continuous it would
/// race them. A preset's gust is 1, so a preset's wind is the same either way.
pub fn clock_wind(o: &SkyOptions, w: &eo_sky::WeatherState) -> ([f64; 2], f64) {
    if o.continuous_weather { ([w.wind[0] / w.gust, w.wind[1] / w.gust], 1.0) } else { (w.wind, w.gust) }
}

pub struct SkyGpu {
    device: wgpu::Device,
    pub(crate) uniform: wgpu::Buffer,
    sheet: wgpu::Texture,
    pub(crate) sheet_view: wgpu::TextureView,
    sheet_ready: AtomicBool,
    _noise: wgpu::Texture,
    pub(crate) noise_view: wgpu::TextureView,
    // the atmosphere tables (transmittance, multiple scattering, sky view) and their passes
    atmo_views: [wgpu::TextureView; 3],
    atmo_pipes: [wgpu::ComputePipeline; 3],
    atmo_bgs: [wgpu::BindGroup; 3],
    atmo_sizes: [(u32, u32); 3],
    // (`--spectral-sky`) 12-band column airmass (256x64) and ping-pong packed spectral multi-scattering (96x32)
    atmo_spec_pipes: [wgpu::ComputePipeline; 3],
    atmo_spec_bgs: [wgpu::BindGroup; 6],
    ap_spec_bg: wgpu::BindGroup,
    /// the aerial-perspective volume (in-scattered light, transmittance) and its pass
    ap_views: [wgpu::TextureView; 2],
    ap_pipe: wgpu::ComputePipeline,
    ap_bg: wgpu::BindGroup,
    noise_ready: AtomicBool,
    /// the cloud noise, the blue-noise tile and the cloud-shadow map (clouds.rs).
    pub(crate) clouds: crate::clouds::CloudGpu,
    pub(crate) rep: wgpu::Sampler,
    lin: wgpu::Sampler,
    lamps: wgpu::Buffer,
    /// (`--cloud-form`) cloud_form.rs `lamp_grid` (zeros until the lamps are set)
    cloud_lamps: wgpu::Buffer,
    /// (`--far-street-light`) the lamps' pools on the ground, lux (`bake_lamp_map`; 1 x 1 while off).
    lamp_map: wgpu::Texture,
    pub(crate) lamp_map_view: wgpu::TextureView,
    lamp_count: AtomicU32,
    editor_count: AtomicU32,
    /// Of the static lamps, the registered sources at the front of the list
    /// (`set_lamps_with_registered_prefix`): the gather draws them as given, not as cut-off street heads.
    registered_count: AtomicU32,
    /// (`--lamp-ownership`) the far city's lamp sprites attached over the static lamps
    /// (`set_far_lamps`; 0: none, every near lens draws).
    far_lamp_count: AtomicU32,
    /// (`--signal-spill`) the signal lens lights after the static lamps (`set_signal_lights`).
    signal_count: AtomicU32,
    /// Of them, by the water.
    waterside: AtomicU32,
    pub(crate) frame_lights: wgpu::Buffer,
    sprites: wgpu::Buffer,
    pub(crate) counter: wgpu::Buffer,
    pub(crate) clusters: wgpu::Buffer,
    /// Deterministic nearest-first permutation of `frame_lights[0..n]` (`sky_lights.wgsl::lt_order`).
    light_order: wgpu::Buffer,
    // Keep CPU light classification and shadow ordering on the same
    // specialization even when the light upload leaves the shader scope.
    source_lighting: bool,
    lamp_map_layout: LampMapLayout,
    district_luminaires: bool,
    pub(crate) lt_params: wgpu::Buffer,
    /// The bytes of `LtParams` written each frame: all of it with the market's code compiled in
    /// (`ShaderFeatures::supermarket`), else all but its `interior` row (the write as before).
    lt_params_len: usize,
    /// sky_lights.wgsl `lt_mask` (`MASK_WORDS`).
    masks: wgpu::Buffer,
    dummy_storage: wgpu::Buffer,
    lights_bgl: wgpu::BindGroupLayout,
    lights_pipes: [wgpu::ComputePipeline; 6],
    /// (`--look cinematic`, stage L3) the streak lights' pick (sky_streaks.wgsl), made only with SF_CINEMATIC.
    streaks_pipe: Option<wgpu::ComputePipeline>,
    /// (`--lamp-streaks`) the cars' rear lamps' pick (sky_lamp_streaks.wgsl), made only with SF_LAMP_STREAKS and SF_CINEMATIC.
    lamp_streaks_pipe: Option<wgpu::ComputePipeline>,
    noise_pipe: wgpu::ComputePipeline,
    noise_bg: wgpu::BindGroup,
    noise_down: wgpu::ComputePipeline,
    noise_down_bgs: Vec<wgpu::BindGroup>,
    volume_bgl: wgpu::BindGroupLayout,
    volume_pipe: wgpu::ComputePipeline,
    /// the volume's full-resolution reconstruction (sky_recon.wgsl).
    recon_bgl: wgpu::BindGroupLayout,
    recon_pipe: wgpu::ComputePipeline,
    pub(crate) haze_receivers: Option<wgpu::Buffer>,
    pub(crate) terrain_receivers: Option<wgpu::Buffer>,
    resolve_bgl: wgpu::BindGroupLayout,
    /// (`--room-air`) the rooms about the eye, which the resolve leaves the outdoor air out of.
    room_air: Option<wgpu::Buffer>,
    resolve_pipe: wgpu::RenderPipeline,
    /// (`--metalfx`, or compiled alongside `--tsr`/`--taa-polish` for live switching) 1-target
    /// pre-AA HDR atmosphere/lighting resolve (`resolve_fs_pre_aa`). `None` on `medium`.
    resolve_pre_aa_pipe: Option<wgpu::RenderPipeline>,
    /// (lab toggle `post_mrt`) the resolve with the post target as one more output (`post_mrt_built`).
    resolve_post_pipe: Option<wgpu::RenderPipeline>,
    bloom_bgl: wgpu::BindGroupLayout,
    bloom_pipes: [wgpu::ComputePipeline; 3],
    bloom_levels: Vec<wgpu::Buffer>,
    /// 64-byte identity `CamState` fallback (`gain = 1.0`, `init = 0.0`) bound at `sky_bloom.wgsl` binding 6
    /// when `--cine-camera` state is not passed to `encode_bloom`.
    dummy_cam_state: wgpu::Buffer,
    fx_bg: wgpu::BindGroup,
    /// (`--long-reflections`) the far lamps' columns (sky_fx.wgsl `far_column_*`):
    /// the layout and buffers to bind them with, the draw, and the group and
    /// count once the far lamps are attached.
    fx_bgl: wgpu::BindGroupLayout,
    fx_look: wgpu::Buffer,

    far_columns: std::sync::OnceLock<crate::water_columns::Columns>,
    /// the lists' buffer, bound by the water's draw from the start (all zero: no lamp).
    column_buffer: wgpu::Buffer,
    sprite_pipe: wgpu::RenderPipeline,
    /// The waterside luminaires' glitter in the sea (sky_fx.wgsl `glitter_*`).
    glitter_pipe: wgpu::RenderPipeline,
    /// (`--look cinematic`, stage L1) the lamp glare (sky_fx.wgsl `glare_vs`), with SF_CINEMATIC compiled in.
    glare_pipe: Option<wgpu::RenderPipeline>,
    rain_pipe: wgpu::RenderPipeline,
    /// What flies and lies round a driven car (car_fx.rs), drawn with the effects.
    pub car_fx: crate::car_fx::CarFxPass,
    /// (`--motion-vectors`) rain reactive-mask pipeline into `sky-velocity` (`sky_fx.wgsl::rain_vel_fs`).
    rain_vel_pipe: Option<wgpu::RenderPipeline>,
    /// A 1 x 1 stand-in for the previous frame before there is one.
    pub(crate) dummy_hist: wgpu::TextureView,
    /// (lighting, `--lit-fog`) the resolve's lit fog bindings 10 and 11 while
    /// the lit fog has no volume: a 1 x 1 x 1 3D texture and a zero buffer
    /// (the shader reads neither without the feature's bit).
    lit_fog_stand_in: (wgpu::TextureView, wgpu::Buffer),
    /// The lit fog's integrated volume and its state word (`set_lit_fog_volume`),
    /// with a generation that rebuilds the resolve's bind groups when it changes.
    lit_fog_bind: Mutex<(u64, Option<(wgpu::TextureView, wgpu::Buffer)>)>,
    /// (`--look cinematic`, stage L4) the far sun shadow map (`--far-shadows`) at the volume's
    /// binding 22, for the shade in the golden haze past the cascades (`set_far_shadow_map`),
    /// with a generation that rebuilds the volume's bind groups; a 1 x 1 stand-in without it
    /// (the shader reads it only with SF_CINEMATIC, SKY_CINEMATIC and the far rings drawn).
    far_shadow_bind: Mutex<(u64, Option<wgpu::TextureView>)>,
    far_shadow_stand_in: wgpu::TextureView,
    /// (`--glass-reproject`) the resolve's bindings 12 and 13: the RT G-buffer's normal and the
    /// glass's full-resolution traced reflection, and 14: the transparent panes' mirror-image
    /// distances (`set_glass_reproject`), with a generation that rebuilds the resolve's bind
    /// groups when their textures change; 1 x 1 stand-ins without.
    glass_reproject_bind: Mutex<(u64, GlassReprojectViews)>,
    glass_reproject_stand_in: wgpu::TextureView,
    pub(crate) glass_history: glass_history::Mode,
    counted_glass_stand_in: Option<wgpu::TextureView>,
    targets: Mutex<Option<Targets>>,
    state: Mutex<State>,
    /// The exposure was asked to begin afresh (`snap_adaptation`), not yet told to the camera.
    snapped: std::sync::atomic::AtomicBool,
    pub bytes: u64,
    /// (`--screen-reflect`) the histories' mip chain's pipelines (sky_reflect.rs), with SF_SCREEN_REFLECT compiled in.
    reflect: Option<crate::sky_reflect::ReflectPyramid>,
    /// (the resident lab) the features the sky was made with and the HDR format: what its
    /// pipelines are built again with (`lab_pipes_build`); None outside the lab.
    lab: Option<(crate::look::ShaderFeatures, wgpu::TextureFormat)>,
    /// Whether `SF_TSR` was compiled into `resolve_pipe` / `resolve_bgl` at construction.
    tsr_compiled: bool,
    /// Whether `SF_DRS` was compiled into this `SkyGpu`'s shaders at construction.
    drs_compiled: bool,
    /// Whether the active GPU adapter supports native Apple `MTLFXTemporalScaler`.
    metalfx_supported: bool,
}

/// Inputs prepared by `SkyGpu::encode_after_no_bloom` when native Apple MetalFX temporal scaling
/// is active for this frame, consumed by `Renderer`'s lazy `MetalFxPass`.
pub(crate) struct MetalFxJob {
    pub color: wgpu::TextureView,
    pub vel: wgpu::TextureView,
    pub out: wgpu::TextureView,
    pub active_size: (u32, u32),
    pub out_size: (u32, u32),
    pub jitter_ndc: [f32; 2],
    pub reset: bool,
    pub drs_enabled: bool,
    pub drs_min_scale: f32,
    pub parity: usize,
}

fn tex(device: &wgpu::Device, label: &str, size: (u32, u32), format: wgpu::TextureFormat, usage: wgpu::TextureUsages) -> wgpu::TextureView {
    device
        .create_texture(&wgpu::TextureDescriptor {
            label: Some(label),
            size: wgpu::Extent3d { width: size.0.max(1), height: size.1.max(1), depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage,
            view_formats: &[],
        })
        .create_view(&Default::default())
}

fn make_post_hdr(device: &wgpu::Device, size: (u32, u32), format: wgpu::TextureFormat) -> wgpu::TextureView {
    let mut usage = wgpu::TextureUsages::RENDER_ATTACHMENT
        | wgpu::TextureUsages::TEXTURE_BINDING
        | wgpu::TextureUsages::COPY_SRC
        | wgpu::TextureUsages::COPY_DST;
    if format == wgpu::TextureFormat::Rgba16Float {
        usage |= wgpu::TextureUsages::STORAGE_BINDING;
    }
    tex(device, "sky-post-hdr", size, format, usage)
}

/// Halton jitter cycle length scaled for TAAU (`ceil(8 / scale^2)`, clamped `8..=32`;
/// exact `8` when `render_scale >= 0.999` so native / SSAA / `medium` keeps standard phase count).
pub(crate) fn taau_halton_phases(render_scale: f32) -> u32 {
    let s = render_scale.clamp(0.5, 1.0);
    if s < 0.999 {
        (8.0 / (s * s)).ceil().clamp(8.0, 32.0) as u32
    } else {
        8
    }
}

/// (lighting, `--light-shadows`) The gather's LED lamps (`LtParams.led`,
/// `led_key`): SF's 3000 K LED colour at unit luminance with w 1, and the JS
/// street lamp role's chromaticity key with the tolerance a channel may differ
/// by (sky_lights.wgsl `lt_led`).
pub fn led_params() -> ([f32; 4], [f32; 4]) {
    let c = eo_sky::lights::led_street_lamp_color();
    let k = eo_sky::lights::street_lamp_chroma();
    ([c[0] as f32, c[1] as f32, c[2] as f32, 1.0], [k[0] as f32, k[1] as f32, k[2] as f32, LED_KEY_TOLERANCE])
}

/// (`--look cinematic`, stage L2) The lights gather's constants for the
/// look's street lamps (sky_lights.wgsl `lt_cine_*`; eo-sky `cine_lamps`):
/// `LT_CINE` whether the code is compiled in (SF_CINEMATIC; the gather's
/// shader does not take the look's common constants), where the palette's
/// words start in `lt_mask`, each tint's colour (unit luminance, an eye
/// adapted to 3000 K), the street lamp role's key, the reach in mounting
/// heights, the axis's tilt into a light's `dir`, the fallback's cut-off and
/// peak (kind 0's cone, read by the lit fog and the pool decals), and the
/// props' lamp models (historic, banner) and the landmarks' mark.
/// `--lamp-spread` (on unless `--no-lamp-spread`, read once): the default
/// look's street lamps throw the cobra head's batwing over the street, as the
/// cinematic look's do (sky_lights.wgsl `LT_LAMP_SPREAD`): a props lamp is the
/// fallback's type III head at its own head (cut off at `STREET_CUTOFF_DEG`, its
/// peak at `STREET_PEAK_DEG`) instead of the JS practical's spot (a disc 1.75
/// mounting heights across, the road between the poles dark), and every such
/// head reaches `RANGE_MOUNTING_HEIGHTS` (the default's 2.6 windowed out the
/// batwing's own peak). The nadir stays the RP-8 peak (`LAMP_POOL_PEAK_LUX`).
pub fn lamp_spread_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| !std::env::args().any(|a| a == "--no-lamp-spread"))
}

pub fn cine_lamps_wgsl(on: bool) -> String {
    use eo_sky::cine_lamps::{LampTint, RANGE_MOUNTING_HEIGHTS};
    let v3 = |c: [f64; 3]| format!("vec3<f32>({:.6}, {:.6}, {:.6})", c[0], c[1], c[2]);
    let tints: Vec<String> = LampTint::ALL.iter().map(|t| v3(t.colour())).collect();
    let k = eo_sky::lights::street_lamp_chroma();
    let mut src = format!(
        "\n// generated by sky.rs cine_lamps_wgsl (`--look cinematic`, stage L2)\nconst LT_CINE: bool = {on};\nconst LT_AAA_NIGHT_LAMPS: bool = {};\nconst LT_PALETTE_WORD: u32 = {MASK_WORDS}u;\nconst LT_CINE_TINTS = array<vec3<f32>, 4>({});\nconst LT_CINE_KEY: vec3<f32> = {};\nconst LT_CINE_KEY_TOL: f32 = {LED_KEY_TOLERANCE:?};\nconst LT_CINE_RANGE_MH: f32 = {RANGE_MOUNTING_HEIGHTS:?};\nconst LT_CINE_AXIS_TILT: f32 = {CINE_AXIS_TILT:?};\nconst LT_CINE_COS_CUT: f32 = {:.6};\nconst LT_CINE_COS_PEAK: f32 = {:.6};\nconst LT_MODEL_HISTORIC: u32 = {}u;\nconst LT_MODEL_BANNER: u32 = {}u;\nconst LT_MODEL_COBRA: u32 = {}u;\nconst LT_MODEL_EMBARCADERO: u32 = {}u;\nconst LT_LANDMARK: u32 = {}u;\nconst LT_LAMP_SPREAD: bool = {};\n",
        crate::look::shader_features().aaa_buildings != 0,
        tints.join(", "),
        v3(k),
        eo_sky::lights::STREET_CUTOFF_DEG.to_radians().cos(),
        eo_sky::lights::STREET_PEAK_DEG.to_radians().cos(),
        eo_props::Model::LampHistoric as u32,
        eo_props::Model::LampBanner as u32,
        eo_props::Model::LampCobra as u32,
        eo_props::Model::LampEmbarcadero as u32,
        crate::landmarks::LIGHT_KIND_LANDMARK,
        lamp_spread_enabled(),
    );
    src += &crate::agents::car_lamps_wgsl(); // (`--car-lamps`) the cars' rear lamps, compiled out without it
    let sf = crate::look::shader_features();
    let streaks_on = on || (sf.lamp_streaks && (sf.street & crate::look::STREETSCAPE_LOOK) != 0);
    if streaks_on {
        // (stage L3 / `--streetscape-look`) the streak lights' pick (sky.rs `streaks_pipe`)
        src += &format!("const LT_STREAK_CAP: u32 = {STREAK_CAP}u;\n");
        src += &crate::car_lamp_master::streaks_wgsl(crate::wgsl!("sky_streaks.wgsl"));
        if sf.lamp_streaks {
            src += &crate::sky_reflect::lamp_streaks_gather_wgsl(); // (`--lamp-streaks`, the reflect track)
        }
    }
    src
}

/// (`--look cinematic`, stage L2) How far a street luminaire's `dir` leans
/// from straight down toward its street's axis (the horizontal part's
/// length): the axis its pool is long along (sky_light.wgsl
/// `sky_cine_cobra`), 2.9 deg, which nothing reading `dir` as the beam
/// (the lit fog, the lamp maps' straight-down spot) sees.
pub const CINE_AXIS_TILT: f32 = 0.05;

/// How far a light's chromaticity key may lie from the street lamp role's
/// (per channel, its largest channel 1) for the gather to take it for a
/// street lamp: the role's lamps carry 0xffc46a exactly (the tunnel lamps'
/// 4000 K key differs by 0.1 and more).
pub const LED_KEY_TOLERANCE: f32 = 0.02;

/// The sea the sky passes meet (eo-water): its level, its facets' mean square
/// slope at the water slice's reference wind (Cox & Munk 1954 as eo-water's
/// wind field has it), and where a view ray's air ends over it.
pub fn sea_wgsl() -> String {
    let mss = eo_water::surface::wind_field(eo_water::surface::REFERENCE_WIND).mss;
    format!(
        "\n// generated by sky.rs sea_wgsl (eo-water)\nconst SKY_SEA_Y: f32 = {:.6};\nconst SKY_SEA_MSS: f32 = {:.6};\n\
         fn sky_air_end(eye_y: f32, dir_y: f32, dist: f32) -> f32 {{\n    if (dir_y < -1e-4 && eye_y > SKY_SEA_Y) {{\n        return min(dist, (SKY_SEA_Y - eye_y) / dir_y);\n    }}\n    return dist;\n}}\n",
        eo_water::SEA_LEVEL_Y,
        mss
    )
}

/// Halton (2, 3), 8 phases, centred: the sub-pixel jitter sequence.
fn halton(i: u32, b: u32) -> f32 {
    let mut f = 1.0f32;
    let mut r = 0.0f32;
    let mut i = i;
    while i > 0 {
        f /= b as f32;
        r += f * (i % b) as f32;
        i /= b;
    }
    r
}

pub struct SkyInit<'a> {
    pub look_buf: &'a wgpu::Buffer,
    pub hdr_format: wgpu::TextureFormat,
    pub depth_format: wgpu::TextureFormat,
    pub shadow_array: &'a wgpu::TextureView,
    pub cmp_sampler: &'a wgpu::Sampler,
}

impl SkyGpu {
    pub fn new(device: &wgpu::Device, init: SkyInit) -> Self {
        Self::new_with_terrain(device, init, None)
    }

    pub(crate) fn new_with_terrain(device: &wgpu::Device, init: SkyInit, terrain_receivers: Option<wgpu::Buffer>) -> Self {
        let d = device;
        let common = crate::look::look_common_source();
        let buffer = |label: &str, size: u64, usage: wgpu::BufferUsages| d.create_buffer(&wgpu::BufferDescriptor { label: Some(label), size: size.max(16).next_multiple_of(16), usage, mapped_at_creation: false });
        let uni = wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST;
        let st = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST;
        let uniform = buffer("sky-uniform", std::mem::size_of::<SkyUniform>() as u64, uni);
        let lamps = buffer("sky-lamps", LAMP_CAP as u64 * 64, st);
        let cloud_lamps = buffer("sky-cloud-lamps", crate::cloud_form::GRID_BYTES, st);
        let sf_now = crate::look::shader_features();
        let lamp_map_layout = LampMapLayout::new(far_street_light_enabled(), sf_now.source_lighting, sf_now.lamp_units);
        let map_n = lamp_map_layout.side;
        let lamp_map = d.create_texture(&wgpu::TextureDescriptor {
            label: Some("sky-lamp-map"),
            size: wgpu::Extent3d { width: map_n, height: map_n, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: lamp_map_layout.format(),
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let lamp_map_view = lamp_map.create_view(&wgpu::TextureViewDescriptor::default());
        // (COPY_SRC: the light shadows' tests read the frame's lights, light_shadow.rs)
        // (`--lamp-streaks`, the reflect track & `--streetscape-look` wet taillight streaks)
        // the cars' rear lamps' records past the cap, only with streaks compiled in.
        let sf_init = crate::look::shader_features();
        let streaks_compiled = sf_init.cinematic || (sf_init.lamp_streaks && (sf_init.street & crate::look::STREETSCAPE_LOOK) != 0);
        let lamp_streaks = streaks_compiled && sf_init.lamp_streaks;
        let rear = if lamp_streaks { crate::sky_reflect::lamp_streak_lamps() } else { 0 };
        let frame_lights = buffer("sky-frame-lights", (FRAME_LIGHT_CAP as u64 + rear) * 64, wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC);
        let sprites = buffer("sky-sprites", SPRITE_CAP as u64 * 64, wgpu::BufferUsages::STORAGE);
        // (COPY_SRC: the light shadows' tests read the frame's light count, light_shadow.rs)
        // This is a storage array of u32s. Its exact length tells the far
        // draw whether the gather allocated the optional lamp claims. The
        // uniform helper's 16-byte rounding would look like two extra words.
        let counter = d.create_buffer(&wgpu::BufferDescriptor {
            label: Some("sky-light-counter"),
            size: light_counter_bytes(sf_now.lamp_ownership_active()),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::INDIRECT | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let ncl = (CLUSTERS[0] * CLUSTERS[1] * CLUSTERS[2]) as u64;
        // (COPY_SRC: the shop lights' tests and cards read the clusters, `lights_readback`)
        // (`--look cinematic`, stage L3 / `--streetscape-look`) the streak lights' count and indices after the clusters.
        let streak_words = if streaks_compiled { 1 + STREAK_CAP as u64 } else { 0 };
        // (`--lamp-streaks`) the cars' rear lamps' indices after them, only with both compiled in.
        let streak_words = streak_words + rear;
        let clusters = buffer("sky-clusters", (ncl * (1 + CLUSTER_CAP as u64) + streak_words + crate::far_sun_shade::extra_words() + 1) * 4, wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC);
        // The optional shadow atlas reuses this permutation, including its diagnostic readback.
        // Capture the feature here. The atlas can be created later, outside the shader scope.
        let share_shadow_order = sf_now.source_lighting;
        let order_usage = if share_shadow_order { wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC } else { wgpu::BufferUsages::STORAGE };
        let light_order = buffer("sky-light-order", FRAME_LIGHT_CAP as u64 * 4, order_usage);
        // (`--supermarket`, `--interior-volumes`) the `interior` row only with market or multi-volume code compiled in: the uniform as before without it.
        let lt_params_len = if sf_now.supermarket || sf_now.interior_volumes_active() { std::mem::size_of::<LtParams>() } else { std::mem::offset_of!(LtParams, interior) };
        let lt_params = buffer("sky-light-params", lt_params_len as u64, uni);
        let dummy_storage = buffer("sky-dummy-storage", 256, wgpu::BufferUsages::STORAGE);
        // (`--look cinematic`, stage L2) the lamp palette's words after the masks, only with the look compiled in.
        let mask_words = MASK_WORDS + if crate::look::shader_features().cinematic { PALETTE_WORDS } else { 0 };
        let masks = buffer("sky-light-masks", mask_words as u64 * 4, st);
        let sheet = d.create_texture(&wgpu::TextureDescriptor {
            label: Some("sky-cloud-sheet"),
            size: wgpu::Extent3d { width: SHEET_RES, height: SHEET_RES, depth_or_array_layers: 1 },
            mip_level_count: SHEET_RES.ilog2() + 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let sheet_view = sheet.create_view(&Default::default());
        let noise = d.create_texture(&wgpu::TextureDescriptor {
            label: Some("sky-cloud-noise"),
            size: wgpu::Extent3d { width: NOISE_RES, height: NOISE_RES, depth_or_array_layers: NOISE_RES },
            // Mips 64..8 (box filtered once): far samples read the level of their footprint.
            mip_level_count: NOISE_MIPS,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D3,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::STORAGE_BINDING,
            view_formats: &[],
        });
        let noise_view = noise.create_view(&Default::default());
        let noise_mip = |m: u32| noise.create_view(&wgpu::TextureViewDescriptor { base_mip_level: m, mip_level_count: Some(1), ..Default::default() });
        let rep = d.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("sky-repeat"),
            address_mode_u: wgpu::AddressMode::Repeat,
            address_mode_v: wgpu::AddressMode::Repeat,
            address_mode_w: wgpu::AddressMode::Repeat,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Linear,
            ..Default::default()
        });
        let lin = d.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("sky-linear-clamp"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let entry = |binding, visibility, ty| wgpu::BindGroupLayoutEntry { binding, visibility, ty, count: None };
        let cs = wgpu::ShaderStages::COMPUTE;
        let fs = wgpu::ShaderStages::FRAGMENT;
        let vf = wgpu::ShaderStages::VERTEX_FRAGMENT;
        let ubuf = wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None };
        let sbuf = |read_only| wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only }, has_dynamic_offset: false, min_binding_size: None };
        let t2 = |filterable| wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable }, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false };
        let depth2 = wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Depth, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false };
        let store = |format| wgpu::BindingType::StorageTexture { access: wgpu::StorageTextureAccess::WriteOnly, format, view_dimension: wgpu::TextureViewDimension::D2 };
        let samp = wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering);
        let module = |label: &str, src: String| crate::pipeline_threads::module(&d, Some(label), &src);
        let layout = |label: &str, bgl: &wgpu::BindGroupLayout| d.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some(label), bind_group_layouts: &[Some(bgl)], immediate_size: 0 });
        let compute = |label: &str, l: &wgpu::PipelineLayout, m: &wgpu::ShaderModule, e: &str| {
            d.create_compute_pipeline(&wgpu::ComputePipelineDescriptor { label: Some(label), layout: Some(l), module: m, entry_point: Some(e), compilation_options: Default::default(), cache: None })
        };

        // Lights.
        let lights_bgl = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("sky-lights-bgl"),
            entries: &[entry(0, cs, ubuf), entry(1, cs, sbuf(true)), entry(2, cs, sbuf(false)), entry(3, cs, sbuf(false)), entry(4, cs, sbuf(false)), entry(5, cs, sbuf(true)), entry(6, cs, sbuf(true)), entry(7, cs, ubuf), entry(8, cs, sbuf(false)), entry(9, cs, sbuf(true)), entry(10, cs, sbuf(true)), entry(11, cs, sbuf(true)), entry(12, cs, sbuf(true)), entry(13, cs, sbuf(false))],
        });
        let sky_only = crate::wgsl!("sky_common.wgsl");
        // (`--supermarket`) the market's practicals' blocks (`// sf:SUPERMARKET`) with its code compiled in.
        let lm = module("sky_lights.wgsl", lights_source());
        let ll = layout("sky-lights-layout", &lights_bgl);
        let lights_pipes = [
            compute("lights_lamps", &ll, &lm, "lights_lamps"),
            compute("lights_agents", &ll, &lm, "lights_agents"),
            compute("lights_cluster", &ll, &lm, "lights_cluster"),
            compute("lights_props", &ll, &lm, "lights_props"),
            compute("lights_shops", &ll, &lm, "lights_shops"), // (`--shop-light`, `--neon-lights`)
            compute("lights_rank", &ll, &lm, "lights_rank"),   // deterministic nearest-first order
        ];
        let streaks_pipe = streaks_compiled.then(|| compute("lights_streaks", &ll, &lm, "lights_streaks"));
        // (`--lamp-streaks`) the cars' rear lamps' pick, after the streaks' (sky_lamp_streaks.wgsl)
        let lamp_streaks_pipe = lamp_streaks.then(|| compute("lights_lamp_streaks", &ll, &lm, "lights_lamp_streaks"));

        // Cloud noise (once).
        let (vol_src, noise_src) = crate::wgsl!("sky_volume.wgsl").split_once("// ---- noise module").expect("noise marker");
        let noise_bgl = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("sky-noise-bgl"),
            entries: &[entry(0, cs, wgpu::BindingType::StorageTexture { access: wgpu::StorageTextureAccess::WriteOnly, format: wgpu::TextureFormat::Rgba8Unorm, view_dimension: wgpu::TextureViewDimension::D3 })],
        });
        let nm = module("sky_noise", format!("// ---- noise module{noise_src}"));
        let noise_pipe = compute("sky_noise", &layout("sky-noise-layout", &noise_bgl), &nm, "noise_main");
        let noise_bg = d.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("sky-noise-bg"),
            layout: &noise_bgl,
            entries: &[wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&noise_mip(0)) }],
        });
        // Its mips: each level the 2 x 2 x 2 mean of the one above.
        let down_bgl = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("sky-noise-down-bgl"),
            entries: &[
                entry(0, cs, wgpu::BindingType::StorageTexture { access: wgpu::StorageTextureAccess::WriteOnly, format: wgpu::TextureFormat::Rgba8Unorm, view_dimension: wgpu::TextureViewDimension::D3 }),
                entry(1, cs, wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable: true }, view_dimension: wgpu::TextureViewDimension::D3, multisampled: false }),
            ],
        });
        let noise_down = compute("sky_noise_down", &layout("sky-noise-down-layout", &down_bgl), &nm, "noise_down");
        let noise_down_bgs: Vec<wgpu::BindGroup> = (1..NOISE_MIPS)
            .map(|m| {
                d.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("sky-noise-down-bg"),
                    layout: &down_bgl,
                    entries: &[
                        wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&noise_mip(m)) },
                        wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&noise_mip(m - 1)) },
                    ],
                })
            })
            .collect();

        // Volume.
        let volume_bgl = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("sky-volume-bgl"),
            entries: &[
                entry(0, cs, ubuf),
                entry(1, cs, ubuf),
                entry(2, cs, depth2),
                entry(3, cs, t2(true)),
                entry(4, cs, wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable: true }, view_dimension: wgpu::TextureViewDimension::D3, multisampled: false }),
                entry(5, cs, samp),
                entry(6, cs, wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Depth, view_dimension: wgpu::TextureViewDimension::D2Array, multisampled: false }),
                entry(7, cs, wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Comparison)),
                entry(8, cs, store(wgpu::TextureFormat::Rgba16Float)),
                entry(9, cs, store(wgpu::TextureFormat::R32Float)),
                // The other parity's volume and distance (temporal reprojection), a clamped sampler.
                entry(10, cs, t2(true)),
                entry(11, cs, t2(false)),
                entry(12, cs, samp),
                // the atmosphere's transmittance and sky-view tables.
                entry(13, cs, t2(true)),
                entry(14, cs, t2(true)),
                // the base and detail noise, the curl field, the cloud-shadow map, the blue noise
                entry(15, cs, wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable: true }, view_dimension: wgpu::TextureViewDimension::D3, multisampled: false }),
                entry(16, cs, wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable: true }, view_dimension: wgpu::TextureViewDimension::D3, multisampled: false }),
                entry(17, cs, t2(true)),
                entry(18, cs, t2(true)),
                entry(19, cs, t2(true)),
                // the aerial-perspective volume: in-scattered light, transmittance
                entry(20, cs, wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable: true }, view_dimension: wgpu::TextureViewDimension::D3, multisampled: false }),
                entry(21, cs, wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable: true }, view_dimension: wgpu::TextureViewDimension::D3, multisampled: false }),
                // (`--look cinematic`, stage L4) the far sun shadow map (or its stand-in)
                entry(22, cs, wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Depth, view_dimension: wgpu::TextureViewDimension::D2Array, multisampled: false }),
                // (`--volumetric-clouds`) high-definition detail 3D noise and meteorological weather map
                entry(23, cs, wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable: true }, view_dimension: wgpu::TextureViewDimension::D3, multisampled: false }),
                entry(24, cs, t2(true)),
                entry(30, cs, wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable: true }, view_dimension: wgpu::TextureViewDimension::D3, multisampled: false }),
                // (`--cloud-sculpt`) world-snapped 96x40x96 4-mip 3D cloud radiance & multi-bounce cache
                entry(28, cs, wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable: true }, view_dimension: wgpu::TextureViewDimension::D3, multisampled: false }),
                // (`--cloud-form`) the lamps' upward light on its grid; read by the patched shader alone
                entry(29, cs, wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: true }, has_dynamic_offset: false, min_binding_size: None }),
            ],
        });
        let atmo_src = crate::wgsl!("sky_atmo.wgsl");
        let vm = module("sky_volume.wgsl", volume_source(&common, vol_src)); // + the cloud density and light
        // the atmosphere tables (Hillaire 2020), rebuilt each frame (the sun moves, the eye climbs).
        let atmo_sizes = [(256u32, 64u32), (32, 32), (192, 108)];
        let atmo_tex: Vec<wgpu::Texture> = ["sky-atmo-transmittance", "sky-atmo-multi", "sky-atmo-view"]
            .iter()
            .zip(atmo_sizes.iter())
            .map(|(l, s)| {
                d.create_texture(&wgpu::TextureDescriptor {
                    label: Some(l),
                    size: wgpu::Extent3d { width: s.0, height: s.1, depth_or_array_layers: 1 },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format: wgpu::TextureFormat::Rgba16Float,
                    usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING,
                    view_formats: &[],
                })
            })
            .collect();
        let atmo_views: [wgpu::TextureView; 3] = std::array::from_fn(|i| atmo_tex[i].create_view(&Default::default()));
        let atmo_bgl = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("sky-atmo-bgl"),
            entries: &[entry(0, cs, ubuf), entry(1, cs, store(wgpu::TextureFormat::Rgba16Float)), entry(2, cs, t2(true)), entry(3, cs, t2(true)), entry(4, cs, samp)],
        });
        let am = module("sky_atmo_luts.wgsl", format!("{sky_only}\n{atmo_src}\n{}", crate::wgsl!("sky_atmo_luts.wgsl")));
        let al = layout("sky-atmo-layout", &atmo_bgl);
        let atmo_pipes = [compute("sky_atmo_trans", &al, &am, "at_trans_main"), compute("sky_atmo_ms", &al, &am, "at_ms_main"), compute("sky_atmo_view", &al, &am, "at_view_main")];
        // Each pass reads the tables the others wrote, never the one it writes (a 1 x 1 placeholder there).
        let dummy = d.create_texture(&wgpu::TextureDescriptor {
            label: Some("sky-atmo-dummy"),
            size: wgpu::Extent3d { width: 1, height: 1, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba16Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let dummy_view = dummy.create_view(&Default::default());
        let atmo_bg = |out: usize, tr: &wgpu::TextureView, ms: &wgpu::TextureView| {
            d.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("sky-atmo-bg"),
                layout: &atmo_bgl,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: uniform.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&atmo_views[out]) },
                    wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(tr) },
                    wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(ms) },
                    wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::Sampler(&lin) },
                ],
            })
        };
        let atmo_bgs = [atmo_bg(0, &dummy_view, &dummy_view), atmo_bg(1, &atmo_views[0], &dummy_view), atmo_bg(2, &atmo_views[0], &atmo_views[1])];
        // (`--spectral-sky`) Three internal 2D LUTs reusing `atmo_bgl` / `ap_bgl` (176 KB total):
        // 0: 256x64 Rayleigh/Mie/Ozone column airmass; 1 & 2: 96x32 ping-pong packed 3x32 12-band multi-scattering.
        let atmo_spec_tex: Vec<wgpu::Texture> = [
            ("sky-atmo-airmass", (256u32, 64u32)),
            ("sky-atmo-ms-spec", (96u32, 32u32)),
            ("sky-atmo-ms-spec-tmp", (96u32, 32u32)),
        ]
            .iter()
            .map(|(l, s)| {
                d.create_texture(&wgpu::TextureDescriptor {
                    label: Some(l),
                    size: wgpu::Extent3d { width: s.0, height: s.1, depth_or_array_layers: 1 },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format: wgpu::TextureFormat::Rgba16Float,
                    usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING,
                    view_formats: &[],
                })
            })
            .collect();
        let atmo_spec_views: [wgpu::TextureView; 3] = std::array::from_fn(|i| atmo_spec_tex[i].create_view(&Default::default()));
        let atmo_spec_pipes = [
            compute("sky_atmo_airmass", &al, &am, "at_airmass_main"),
            compute("sky_atmo_ms_spec", &al, &am, "at_ms_spec_main"),
            compute("sky_atmo_ms_spec_bounce", &al, &am, "at_ms_spec_bounce_main"),
        ];
        let atmo_spec_bg = |out_view: &wgpu::TextureView, tr: &wgpu::TextureView, ms: &wgpu::TextureView| {
            d.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("sky-atmo-spec-bg"),
                layout: &atmo_bgl,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: uniform.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(out_view) },
                    wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(tr) },
                    wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(ms) },
                    wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::Sampler(&lin) },
                ],
            })
        };
        let atmo_spec_bgs = [
            atmo_spec_bg(&atmo_spec_views[0], &dummy_view, &dummy_view),          // 0: airmass out
            atmo_spec_bg(&atmo_views[0], &atmo_spec_views[0], &dummy_view),       // 1: RGB transmittance out
            atmo_spec_bg(&atmo_spec_views[2], &atmo_spec_views[0], &dummy_view),  // 2: pass 1 L_2 -> ms_tmp
            atmo_spec_bg(&atmo_spec_views[1], &atmo_spec_views[0], &atmo_spec_views[2]), // 3: bounce ms_tmp -> ms
            atmo_spec_bg(&atmo_spec_views[2], &atmo_spec_views[0], &atmo_spec_views[1]), // 4: bounce ms -> ms_tmp
            atmo_spec_bg(&atmo_views[2], &atmo_spec_views[0], &atmo_spec_views[1]),      // 5: sky-view out
        ];
        // the aerial-perspective volume (sky_atmo_luts.wgsl `at_ap_main`): two 3D tables, written
        // after the sky view from the same transmittance and multiple-scattering tables.
        let ap_tex: Vec<wgpu::Texture> = ["sky-ap-inscatter", "sky-ap-transmittance"]
            .iter()
            .map(|l| {
                d.create_texture(&wgpu::TextureDescriptor {
                    label: Some(l),
                    size: wgpu::Extent3d { width: AP_SIZE[0], height: AP_SIZE[1], depth_or_array_layers: AP_SIZE[2] },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D3,
                    format: wgpu::TextureFormat::Rgba16Float,
                    usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING,
                    view_formats: &[],
                })
            })
            .collect();
        let ap_views: [wgpu::TextureView; 2] = std::array::from_fn(|i| ap_tex[i].create_view(&Default::default()));
        let store3 = wgpu::BindingType::StorageTexture { access: wgpu::StorageTextureAccess::WriteOnly, format: wgpu::TextureFormat::Rgba16Float, view_dimension: wgpu::TextureViewDimension::D3 };
        let ap_bgl = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("sky-ap-bgl"),
            entries: &[entry(0, cs, ubuf), entry(2, cs, t2(true)), entry(3, cs, t2(true)), entry(4, cs, samp), entry(5, cs, store3), entry(6, cs, store3)],
        });
        let ap_bg = d.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("sky-ap-bg"),
            layout: &ap_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: uniform.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(&atmo_views[0]) },
                wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(&atmo_views[1]) },
                wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::Sampler(&lin) },
                wgpu::BindGroupEntry { binding: 5, resource: wgpu::BindingResource::TextureView(&ap_views[0]) },
                wgpu::BindGroupEntry { binding: 6, resource: wgpu::BindingResource::TextureView(&ap_views[1]) },
            ],
        });
        let ap_spec_bg = d.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("sky-ap-spec-bg"),
            layout: &ap_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: uniform.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(&atmo_spec_views[0]) },
                wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(&atmo_spec_views[1]) },
                wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::Sampler(&lin) },
                wgpu::BindGroupEntry { binding: 5, resource: wgpu::BindingResource::TextureView(&ap_views[0]) },
                wgpu::BindGroupEntry { binding: 6, resource: wgpu::BindingResource::TextureView(&ap_views[1]) },
            ],
        });
        let ap_pipe = compute("sky_atmo_ap", &layout("sky-ap-layout", &ap_bgl), &am, "at_ap_main");
        let volume_pipe = compute("sky_volume", &layout("sky-volume-layout", &volume_bgl), &vm, "vol_main");
        // the cloud noise, blue noise and cloud-shadow map (the shadow pass is the volume module's `cl_shadow_main`)
        let clouds = crate::clouds::CloudGpu::new(d, crate::clouds::ShadowInputs { module: &vm, look_buf: init.look_buf, sky_uniform: &uniform, sheet: &sheet_view, repeat: &rep, trans: &atmo_views[0], sky_view: &atmo_views[2], linear: &lin });
        // the reconstruction: this frame's traced quarter, the last frame's full-resolution volume, out.
        let recon_bgl = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("sky-recon-bgl"),
            entries: &[
                entry(0, cs, ubuf),
                entry(1, cs, ubuf),
                entry(2, cs, depth2),
                entry(3, cs, t2(false)),
                entry(4, cs, t2(false)),
                entry(5, cs, t2(true)),
                entry(6, cs, t2(false)),
                entry(7, cs, store(wgpu::TextureFormat::Rgba16Float)),
                entry(8, cs, store(wgpu::TextureFormat::R32Float)),
                entry(9, cs, samp),
            ],
        });
        let rcm = module("sky_recon.wgsl", recon_source(&common));
        let recon_pipe = compute("sky_recon", &layout("sky-recon-layout", &recon_bgl), &rcm, "rc_main");

        // Resolve.
        let tsr_compiled = sf_init.tsr;
        let drs_compiled = sf_init.drs;
        let glass_history = glass_history::Mode::select(d.features(), sf_init);
        let mut resolve_entries = vec![
            entry(0, fs, ubuf),
            entry(1, fs, ubuf),
            entry(2, fs, t2(false)),
            entry(3, fs, depth2),
            entry(4, fs, t2(false)),
            entry(5, fs, t2(false)),
            entry(6, fs, t2(true)),
            entry(7, fs, t2(false)),
            entry(8, fs, samp),
            // the atmosphere's transmittance table (the sun's disc colour)
            entry(9, fs, t2(true)),
            // (lighting, `--lit-fog`) the lit fog's integrated volume and its state word
            entry(10, fs, wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable: true }, view_dimension: wgpu::TextureViewDimension::D3, multisampled: false }),
            entry(11, fs, sbuf(true)),
            // (`--glass-reproject`) the RT G-buffer's normal and the glass's traced reflection
            // (`set_glass_reproject`; 1 x 1 stand-ins without them, unread without the feature)
            entry(12, fs, t2(false)),
            entry(13, fs, t2(false)),
            // (`--glass-reproject`) the transparent panes' mirror-image distances (lib.rs `GlassHit`)
            entry(14, fs, glass_history.reader_type(t2(false))),
        ];
        if tsr_compiled {
            // (`--tsr`) previous frame's per-pixel temporal confidence (R) & thin-detail lock (G)
            resolve_entries.push(entry(15, fs, t2(true)));
        }
        let room_air = crate::room_air::built().then(|| {
            resolve_entries.push(entry(crate::room_air::BINDING, fs, ubuf));
            d.create_buffer(&wgpu::BufferDescriptor {
                label: Some("room-air"),
                size: crate::room_air::BYTES,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        });
        let haze_receivers = if terrain_receivers.is_some() {
            resolve_entries.push(wgpu::BindGroupLayoutEntry {
                ty: sbuf(false),
                ..crate::lumen_haze::receivers::entry()
            });
            None
        } else {
            crate::lumen_haze::receivers::allocate(d, &mut resolve_entries)
        };
        let resolve_bgl = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("sky-resolve-bgl"),
            entries: &resolve_entries,
        });
        let rm = module("sky_resolve.wgsl", crate::ambient::terrain_receivers::resolve(
            crate::lumen_haze::receivers::resolve(glass_history.reader(resolve_source(&common)), haze_receivers.is_some()),
            terrain_receivers.is_some()));
        let resolve_layout = layout("sky-resolve-layout", &resolve_bgl);
        let (resolve_pipe, resolve_pre_aa_pipe, resolve_post_pipe) = resolve_pipes(d, &resolve_layout, &rm, init.hdr_format, tsr_compiled, sf_init.metalfx || sf_init.tsr || sf_init.taa_polish, post_mrt_built());
        let metalfx_supported = crate::metalfx::supports_device(d);

        // Bloom.
        let bloom_bgl = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("sky-bloom-bgl"),
            entries: &[
                entry(0, cs, ubuf),
                entry(1, cs, t2(true)),
                entry(2, cs, t2(true)),
                entry(3, cs, samp),
                entry(4, cs, store(wgpu::TextureFormat::Rgba16Float)),
                entry(5, cs, ubuf),
                entry(6, cs, sbuf(true)),
            ],
        });
        let dummy_cam_words: [f32; 16] = [0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.0];
        let dummy_cam_state = d.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("sky-bloom-cam-state-dummy"),
            contents: bytemuck::cast_slice(&dummy_cam_words),
            usage: wgpu::BufferUsages::STORAGE,
        });
        // (`--cine-camera`) the camera model's prefilter compiled in or out (`SF_CAMERA`) and its constants.
        let bm = module("sky_bloom.wgsl", bloom_source());
        let bl = layout("sky-bloom-layout", &bloom_bgl);
        let bloom_pipes = [compute("bloom_prefilter", &bl, &bm, "bloom_prefilter"), compute("bloom_down", &bl, &bm, "bloom_down"), compute("bloom_up", &bl, &bm, "bloom_up")];
        let bloom_levels = (0..bloom_level_count()).map(|_| buffer("sky-bloom-level", 16, uni)).collect();

        // FX: luminaires and rain.
        let fx_bgl = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("sky-fx-bgl"),
            // 3-5: the ranked frame lights the rain reads (`--lit-rain`); bound either way.
            entries: &[entry(0, vf, ubuf), entry(1, vf, ubuf), entry(2, wgpu::ShaderStages::VERTEX, sbuf(true)), entry(3, wgpu::ShaderStages::VERTEX, sbuf(true)), entry(4, wgpu::ShaderStages::VERTEX, sbuf(true)), entry(5, wgpu::ShaderStages::VERTEX, sbuf(true))],
        });
        let fx_bg = d.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("sky-fx-bg"),
            layout: &fx_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: init.look_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: uniform.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: sprites.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: frame_lights.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: light_order.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 5, resource: counter.as_entire_binding() },
            ],
        });
        // (`--lamp-ownership` is the file's one switch block: cut out, the text is as it was.)
        let fm = module("sky_fx.wgsl", fx_source(&common));
        let fl = layout("sky-fx-layout", &fx_bgl);
        let fx_pipe = |label: &str, vs: &str, fsn: &str, blend: wgpu::BlendState| {
            d.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(&fl),
                vertex: wgpu::VertexState { module: &fm, entry_point: Some(vs), compilation_options: Default::default(), buffers: &[] },
                primitive: wgpu::PrimitiveState { cull_mode: None, ..Default::default() },
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: init.depth_format,
                    depth_write_enabled: Some(false),
                    depth_compare: Some(wgpu::CompareFunction::GreaterEqual),
                    stencil: Default::default(),
                    bias: Default::default(),
                }),
                multisample: Default::default(),
                fragment: Some(wgpu::FragmentState {
                    module: &fm,
                    entry_point: Some(fsn),
                    compilation_options: Default::default(),
                    targets: &[Some(wgpu::ColorTargetState { format: init.hdr_format, blend: Some(blend), write_mask: wgpu::ColorWrites::ALL })],
                }),
                multiview_mask: None,
                cache: None,
            })
        };
        let add = wgpu::BlendComponent { src_factor: wgpu::BlendFactor::One, dst_factor: wgpu::BlendFactor::One, operation: wgpu::BlendOperation::Add };
        let sprite_pipe = fx_pipe("sky-sprites", "sprite_vs", "sprite_fs", wgpu::BlendState { color: add, alpha: add });
        let glitter_pipe = fx_pipe("sky-glitter", "glitter_vs", "glitter_fs", wgpu::BlendState { color: add, alpha: add });

        let pre = wgpu::BlendComponent { src_factor: wgpu::BlendFactor::One, dst_factor: wgpu::BlendFactor::OneMinusSrcAlpha, operation: wgpu::BlendOperation::Add };
        let rain_pipe = fx_pipe("sky-rain", "rain_vs", "rain_fs", wgpu::BlendState { color: pre, alpha: pre });
        let rain_vel_pipe = crate::look::shader_features().motion_vectors.then(|| {
            d.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("sky-rain-vel"),
                layout: Some(&fl),
                vertex: wgpu::VertexState { module: &fm, entry_point: Some("rain_vs"), compilation_options: Default::default(), buffers: &[] },
                primitive: wgpu::PrimitiveState { cull_mode: None, ..Default::default() },
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: init.depth_format,
                    depth_write_enabled: Some(false),
                    depth_compare: Some(wgpu::CompareFunction::GreaterEqual),
                    stencil: Default::default(),
                    bias: Default::default(),
                }),
                multisample: Default::default(),
                fragment: Some(wgpu::FragmentState {
                    module: &fm,
                    entry_point: Some("rain_vel_fs"),
                    compilation_options: Default::default(),
                    targets: &[Some(wgpu::ColorTargetState { format: vel_format(), blend: None, write_mask: wgpu::ColorWrites::ALL })],
                }),
                multiview_mask: None,
                cache: None,
            })
        });
        // (`--look cinematic`, stage L1) the lamp glare, only with the look compiled in.
        let glare_pipe = crate::look::shader_features().cinematic.then(|| fx_pipe("sky-glare", "glare_vs", "glare_fs", wgpu::BlendState { color: add, alpha: add }));
        let dummy_hist = tex(d, "sky-hist-stand-in", (1, 1), init.hdr_format, wgpu::TextureUsages::TEXTURE_BINDING);
        let lit_fog_stand_in = (
            d.create_texture(&wgpu::TextureDescriptor {
                label: Some("sky-lit-fog-stand-in"),
                size: wgpu::Extent3d { width: 1, height: 1, depth_or_array_layers: 1 },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D3,
                format: wgpu::TextureFormat::Rgba16Float,
                usage: wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            })
            .create_view(&Default::default()),
            buffer("sky-lit-fog-state-stand-in", 16, wgpu::BufferUsages::STORAGE),
        );
        let far_shadow_stand_in = d
            .create_texture(&wgpu::TextureDescriptor {
                label: Some("sky-far-shadow-stand-in"),
                size: wgpu::Extent3d { width: 1, height: 1, depth_or_array_layers: 1 },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: crate::look::SHADOW_FORMAT,
                usage: wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            })
            .create_view(&wgpu::TextureViewDescriptor { dimension: Some(wgpu::TextureViewDimension::D2Array), ..Default::default() });
        let bytes = uniform.size() + lamps.size() + frame_lights.size() + sprites.size() + counter.size() + clusters.size() + (SHEET_RES as u64).pow(2) * 4 * 4 / 3 + (NOISE_RES as u64).pow(3) * 4 * 8 / 7;
        let _ = (init.shadow_array, init.cmp_sampler);
        let bytes = bytes + masks.size() + clouds.bytes + lamp_map_layout.bytes();
        Self {
            device: d.clone(),
            uniform,
            sheet,
            sheet_view,
            sheet_ready: AtomicBool::new(false),
            _noise: noise,
            noise_view,
            noise_ready: AtomicBool::new(false),
            clouds,
            rep,
            lin,
            lamps,
            cloud_lamps,
            lamp_map,
            lamp_map_view,
            lamp_count: AtomicU32::new(0),
            editor_count: AtomicU32::new(0),
            registered_count: AtomicU32::new(0),
            far_lamp_count: AtomicU32::new(0),
            signal_count: AtomicU32::new(0),
            waterside: AtomicU32::new(0),
            frame_lights,
            sprites,
            counter,
            clusters,
            light_order,
            source_lighting: sf_now.source_lighting,
            district_luminaires: sf_now.luminaires,
            lamp_map_layout,
            lt_params,
            lt_params_len,
            masks,
            dummy_storage,
            lights_bgl,
            lights_pipes,
            streaks_pipe,
            lamp_streaks_pipe,
            noise_pipe,
            noise_bg,
            noise_down,
            noise_down_bgs,
            volume_bgl,
            volume_pipe,
            recon_bgl,
            recon_pipe,
            atmo_views,
            atmo_pipes,
            atmo_bgs,
            atmo_sizes,
            atmo_spec_pipes,
            atmo_spec_bgs,
            ap_spec_bg,
            ap_views,
            ap_pipe,
            ap_bg,
            haze_receivers,
            terrain_receivers,
            resolve_bgl,
            room_air,
            resolve_pipe,
            resolve_pre_aa_pipe,
            resolve_post_pipe,
            bloom_bgl,
            bloom_pipes,
            bloom_levels,
            dummy_cam_state,
            fx_bg,
            fx_bgl,
            fx_look: init.look_buf.clone(),
            far_columns: std::sync::OnceLock::new(),
            column_buffer: buffer("sky-far-column-lists", crate::water_columns::BYTES, wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST),
            sprite_pipe,
            glitter_pipe,
            glare_pipe,
            rain_pipe,
            car_fx: crate::car_fx::CarFxPass::new(init.hdr_format, init.depth_format),
            rain_vel_pipe,
            dummy_hist,
            lit_fog_stand_in,
            lit_fog_bind: Mutex::new((0, None)),
            far_shadow_bind: Mutex::new((0, None)),
            far_shadow_stand_in,
            glass_reproject_bind: Mutex::new((0, (None, None))),
            glass_history,
            counted_glass_stand_in: glass_history.counted().then(|| glass_history::counted_target(d, (1, 1))),
            glass_reproject_stand_in: tex(d, "sky-glass-reproject-stand-in", (1, 1), wgpu::TextureFormat::Rgba16Float, wgpu::TextureUsages::TEXTURE_BINDING),
            targets: Mutex::new(None),
            snapped: std::sync::atomic::AtomicBool::new(false),
            state: Mutex::new(State {
                opts: SkyOptions::off(),
                regional: false,
                frame: 0,
                rain_start_s: 0.0,
                world_s: 0.0,
                dt: 1.0 / 60.0,
                prev_vp: None,
                prev_eye: glam::Vec3::ZERO,
                jitter: [0.0; 2],
                prev_jitter: [0.0; 2],
                history_valid: false,
                parity: 0,
                cur_render_size: (0, 0),
                prev_render_size: (0, 0),
                adapt: Default::default(),
                meter_fwd: None,
                meter_snap_after: None,
                interior_meter: None,
                exterior_camera: None,
                station: None,
                enclosure: None,
                ug_frame: UndergroundFrame::default(),
                frame_bloom: false,
                lamp_faces: 1.0,
                bloom_terms: [0.0; 4],
                cluster_di: ([1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [CLUSTER_NEAR_M, CLUSTER_FAR_M, 1.0, 1.0], [CLUSTERS[0], CLUSTERS[1], CLUSTERS[2], 0]),
                meter_floor: 0,
                atmo_built: None,
                atmo_medium: [[0.0; 4]; 5],
                city_glow: None,
                reflection_daylight: [[0.0; 4]; 2],
                atmo_view_key: None,
                atmo_view_built: None,
                ap_built: None,
                hist_look: None,
                recut: 0,
                cut_hold: false,
                hist_n: 0,
                clock: (None, 0),
                terms: None,
                transport: None,
                exposure: 1.0,
                agents_bg: AgentsBound::default(),
                depth_ok: false,
                weather_cache: None,
                continuous: None,
                weather_now: None,
                props: None,
                lights_bg0: None,
                tiles: vec![0; TILE_WORDS],
                pools: None,
                water: ([0.0; 4], [0; 4]),
                palette: (0.0, 0, 0),
                smooth: false,
                bore_depth: None,
                portal_meter: PortalMeter::default(),
                tunnel_lamps: false,
                light_probe: [0.; 3],
                cpu_meter_read: false,
                dive: false,
                lights_live: false,
                editor_sources: None,
                map_sources: None,
                sprites_live: false,
                far_lamps_live: false,
                shops_live: false,
                rain_live: false,
                sun_shafts_live: false,
                prev_shadow_sun: None,
                shadow_full_refresh: false,
                prev_refl_sun: None,
                refl_full_refresh: false,
                prev_rad_origin: None,
                prev_rad_sun: None,
                rad_full_refresh: false,
                led: false,
                photo: 0,
                shops: None,
                lab_shops: Vec::new(),
                room_lights: room_lights::RoomLights::new(InteriorShadowLights::for_features(crate::look::shader_features())),
                lamp_records: Default::default(),
                tunnel_prop_lamps: true,
                tube_frames: 0,
            }),
            bytes,
            reflect: crate::look::shader_features().screen_reflect.then(|| crate::sky_reflect::ReflectPyramid::new(d)),
            lab: crate::lab::enabled().then_some((sf_init, init.hdr_format)),
            tsr_compiled,
            drs_compiled,
            metalfx_supported,
        }
    }

    /// (lighting, `--lit-fog`; called by `LitFogGpu` when its volume is made or
    /// dropped) the integrated volume the resolve composites and the state word
    /// it checks (`[0]`: the frame it was last integrated in), or None for the
    /// stand-ins. The resolve's bind groups are rebuilt at the next frame. Locks
    /// only its own slot (safe inside `encode_after`'s `mid` hook).
    /// (`--look cinematic`, stage L4) the far sun shadow map for the volume's binding 22
    /// (None: the stand-in); the volume's bind groups are rebuilt at the next frame.
    pub(crate) fn set_far_shadow_map(&self, v: Option<&wgpu::TextureView>) {
        let mut b = self.far_shadow_bind.lock().unwrap();
        b.0 += 1;
        b.1 = v.cloned();
    }

    /// (`--glass-reproject`; called every frame before the resolve) what the resolve reprojects
    /// the glass's history by: the RT G-buffer's normal and the opaque glass's traced reflection
    /// (`opaque`), and the transparent panes' mirror-image distances (`panes`), None for the
    /// stand-ins. The resolve's bind groups are rebuilt only when the textures change (made,
    /// resized, or the trace started or stopped).
    pub(crate) fn set_glass_reproject(&self, opaque: Option<(&wgpu::TextureView, &wgpu::TextureView)>, panes: Option<&wgpu::TextureView>) {
        let next: GlassReprojectViews = (opaque.map(|(n, g)| (n.clone(), g.clone())), panes.cloned());
        let tex = |v: &GlassReprojectViews| (v.0.as_ref().map(|(n, g)| (n.texture().clone(), g.texture().clone())), v.1.as_ref().map(|p| p.texture().clone()));
        let mut b = self.glass_reproject_bind.lock().unwrap();
        if tex(&b.1) != tex(&next) {
            b.0 += 1;
            b.1 = next;
        }
    }

    pub(crate) fn set_lit_fog_volume(&self, v: Option<(&wgpu::TextureView, &wgpu::Buffer)>) {
        let mut b = self.lit_fog_bind.lock().unwrap();
        b.0 += 1;
        b.1 = v.map(|(t, s)| (t.clone(), s.clone()));
    }

    /// Whether a local light was lit at the last update (street lamps, vehicle
    /// lamps or a bore's lamps, with the lights on): the lit fog skips its
    /// passes otherwise (by day nothing is scattered unless `--god-rays` is live).
    pub(crate) fn local_lights_on(&self) -> bool {
        self.state.lock().unwrap().lights_live
    }

    /// The gather finishes ranking before the shadow pass. Only the live prefix,
    /// bounded by the counter that the gather clears every frame, can be read.
    pub(crate) fn shadow_order(&self) -> Option<&wgpu::Buffer> {
        self.source_lighting.then_some(&self.light_order)
    }

    /// (`--idle-lamp-maps-rest`) whether [a lamp, a headlight] can get a map this frame.
    pub(crate) fn lamp_maps_why(&self) -> [&'static str; 2] {
        let s = self.state.lock().unwrap();
        s.map_sources.map_or(["no-gather"; 2], |m| crate::lamp_maps_rest::why(&m, s.tunnel_prop_lamps, &s.room_lights.practicals))
    }

    /// The shadow pass also serves nearby, individually mapped practicals
    /// by day. Keep the local light and fog switches independent.
    pub(crate) fn shadow_lights_on(&self, lamp_maps: bool) -> bool {
        let s = self.state.lock().unwrap();
        shadow_sources_on(s.opts.lights, s.lights_live, lamp_maps, s.room_lights.shadows.as_ref())
    }

    /// Whether daytime 3D froxel sun shafts (`--god-rays` + `--shafts`, sun > -4 deg) are active
    /// this frame so `LitFogGpu::encode` runs during daytime too.
    pub fn god_rays_on(&self) -> bool {
        let s = self.state.lock().unwrap();
        s.opts.god_rays && s.opts.shafts && s.sun_shafts_live
    }

    /// Whether the authentic 2D SF geographic marine layer (`--marine-fog` + `--fog`) is enabled.
    pub fn marine_fog_on(&self) -> bool {
        let s = self.state.lock().unwrap();
        s.opts.marine_fog && s.opts.fog
    }

    /// Read-only access to this frame's gathered local light list (`array<SkyLight>`, 64 B each,
    /// up to `FRAME_LIGHT_CAP` entries; populated by `encode_lights`), for RT night lighting.
    pub fn lights_buffer(&self) -> &wgpu::Buffer {
        &self.frame_lights
    }

    /// Read-only access to this frame's light counter buffer (`array<u32>`, word 0 = active count
    /// in `lights_buffer()`, clamped to `FRAME_LIGHT_CAP`), for RT night lighting.
    pub fn light_count_buffer(&self) -> &wgpu::Buffer {
        &self.counter
    }

    /// Read-only access to this frame's froxel light cluster buffer (`array<u32>`), for
    /// cluster-guided ReSTIR DI (`rt_restir_di.rs`).
    pub fn clusters_buffer(&self) -> &wgpu::Buffer {
        &self.clusters
    }

    /// Current frame's froxel cluster basis & grid for `RtRestirDi`:
    /// `(cam_right + nightness, cam_up + lamps_on, cluster, [gx, gy, gz, cap])`.
    pub fn cluster_di_params(&self) -> ([f32; 4], [f32; 4], [f32; 4], [u32; 4]) {
        self.state.lock().unwrap().cluster_di
    }

    /// Stage A8 (`--tunnels`; Renderer::update, before the look's update):
    /// how far into a tunnel's bore the eye is (None outside: the exposure
    /// as before; inside, it adapts to the bore's lighting,
    /// `structures::bore_exposure_gain`), and whether bores with lamps are
    /// drawn (their lamps are lit round the clock, `LtParams.props.w`).
    pub fn set_bore(&self, depth: Option<f64>, tunnel_lamps: bool) {
        let mut s = self.state.lock().unwrap();
        s.bore_depth = depth;
        s.tunnel_lamps = tunnel_lamps;
    }

    /// (water-look, `--dive-meter`; Renderer::update, before the look's update)
    /// whether the eye is under the water. While it is, the exposure's target
    /// is the in-air incident card's (no meter: the scene meter would read the
    /// opaque frame before the water, lit as in air, which the submerged pass
    /// replaces; the dome meter the sky the eye cannot see), and the
    /// submerged pass meters its own modelled light (underwater.wgsl `uw_meter`).
    pub fn set_dive(&self, submerged: bool) {
        self.state.lock().unwrap().dive = submerged;
    }

    /// the atmosphere tables for other passes: (sky view, transmittance),
    /// both Rgba16Float 2D, sampled with a clamped linear sampler through the
    /// look_common helpers `at_sky(view, sampler, dir, look.sun.xyz,
    /// lk_luma(lk_sky_dome(vec3(0, 1, 0))))` (the sky as the volume draws it) and
    /// `at_sun(transmittance, sampler, height_m, look.sun.y)` (the sun through the
    /// atmosphere to a height). Updated on key changes before regional
    /// geometry or, for SF, before the volume pass.
    pub fn atmo_tables(&self) -> (&wgpu::TextureView, &wgpu::TextureView) {
        (&self.atmo_views[2], &self.atmo_views[0])
    }
    /// Hemispherical off-screen cloud reflection dome (`128 x 128` RGBA16F, 5 mips, hemi-octahedral),
    /// refreshed before regional geometry or in the SF volume pass when clouds are on.
    pub fn cloud_refl_view(&self) -> &wgpu::TextureView {
        &self.clouds.refl_view
    }
    /// Near-cascade ground-light map (`256 x 256` RGBA16F, 3.2 km window, 12.5 m/texel),
    /// refreshed each frame inside `clouds-shadow` when `--ground-light` is on.
    pub fn cloud_ground_light_view(&self) -> &wgpu::TextureView {
        &self.clouds.ground_light_view
    }
    /// the frame whose scene-meter reading the exposure waits on (after a cut or a turn), if any.
    pub fn meter_snap_pending(&self) -> Option<u32> {
        self.state.lock().unwrap().meter_snap_after
    }

    /// the frame whose scene-meter reading the coming frame's exposure uses: the
    /// one `scene_meter::LAG` frames back, never one from before the last cut or
    /// turn (the frame after it uses that frame's own).
    pub fn meter_reading_frame(&self) -> u32 {
        let s = self.state.lock().unwrap();
        s.frame.wrapping_add(1).saturating_sub(crate::look::scene_meter::LAG).max(s.meter_floor)
    }

    /// the frame counter `update` advances (the scene meter tags its readings with it).
    pub fn frame_index(&self) -> u32 {
        self.state.lock().unwrap().frame
    }

    /// A new shot (eo-app `--shots`, its clock stopped): the exposure
    /// meters afresh instead of adapting from the last shot's (a camera's
    /// first frame after a cut), so a view does not inherit the exposure
    /// of a room shot taken a few metres away. With the scene meter, as
    /// after a cut: only a reading of the coming frames (the new shot's)
    /// counts, and its first snaps the adaptation.
    pub fn snap_adaptation(&self) {
        let mut s = self.state.lock().unwrap();
        s.adapt.current = None;
        s.meter_fwd = None;
        let next = s.frame.wrapping_add(1);
        s.meter_snap_after = Some(next);
        s.meter_floor = next;
        drop(s);
        self.snapped.store(true, std::sync::atomic::Ordering::Relaxed);
    }

    /// Whether the exposure was asked to begin afresh since the last call: a cut for the camera
    /// (cine_camera.wgsl `cam11.w`), also where the eye stands as it stood.
    pub(crate) fn take_snapped(&self) -> bool {
        self.snapped.swap(false, std::sync::atomic::Ordering::Relaxed)
    }

    /// the exposure the last frame was drawn with (the target, metered and adapted), None before the first.
    pub fn drawn_exposure(&self) -> Option<f64> {
        let s = self.state.lock().unwrap();
        if s.frame > 0 { Some(s.exposure) } else { None }
    }

    pub fn lighting_state(&self) -> serde_json::Value {
        let s = self.state.lock().unwrap();
        let [outdoor, zone, units] = s.light_probe;
        serde_json::json!({
            "frame": s.frame, "history_valid": s.history_valid, "history_frames": s.hist_n,
            "district_pools": s.pools.as_ref().map(lamp_pools::PoolMap::stats),
            "exterior_prior": outdoor, "drawn_exposure": s.exposure,
            "cpu_meter_read": s.cpu_meter_read, "camera": self.camera_on(&s.opts),
            "bore_depth_m": s.bore_depth, "threshold_prior": zone,
            "bore_lamp_units": units, "bore_lamp_pool": units / crate::structures::TUNNEL_POOL_OVERLAP,
            "portal_sky": crate::structures::portal_sky_enabled(),
            "physical_portal_sky": crate::structures::physical_portal_sky_enabled(),
            "mouth_light": crate::structures::mouth_light_enabled(),
            "portal_exposure": crate::structures::portal_exposure_enabled(),
        })
    }

    pub(crate) fn reflection_daylight(&self) -> [[f32; 4]; 2] {
        self.state.lock().unwrap().reflection_daylight
    }

    /// When the present weather began, on the world clock: puddles grow from here (`surface_water`).
    pub fn rain_started_s(&self) -> f64 {
        self.state.lock().unwrap().rain_start_s
    }

    /// The present weather as if it began at `at` (a lab job's rain that has already wetted the ground).
    pub fn set_rain_started_s(&self, at: f64) {
        self.state.lock().unwrap().rain_start_s = at;
    }

    pub fn options(&self) -> SkyOptions {
        self.state.lock().unwrap().opts
    }

    pub(crate) fn set_options(&self, o: SkyOptions) {
        let mut s = self.state.lock().unwrap();
        if s.opts != o {
            s.terms = None;
            s.transport = None;
        }
        // A live switch can retain TAA history. The staggered caches no
        // longer represent this sky, even if the sun and eye did not move.
        let cloud_inputs = |o: &SkyOptions| (o.clouds, o.volumetric_clouds, o.cloud_sculpt, o.fog, o.marine_fog, o.atmosphere, o.spectral_sky);
        if cloud_inputs(&s.opts) != cloud_inputs(&o) {
            s.shadow_full_refresh = true;
            s.rad_full_refresh = true;
            s.refl_full_refresh = true;
        }
        if s.opts.weather != o.weather || s.opts.seed != o.seed || s.opts.continuous_weather != o.continuous_weather || s.opts.wet_override != o.wet_override {
            s.weather_cache = None;
            s.weather_now = None;
        }
        if s.opts.cloud_lab != o.cloud_lab {
            s.recut = 2;
        }
        if s.opts.weather != o.weather {
            s.rain_start_s = s.world_s;
        }
        if s.opts.world_time_s != o.world_time_s {
            s.world_s = o.world_time_s;
        }
        if (!o.taa && !o.metalfx) || s.opts.metalfx != o.metalfx {
            s.history_valid = false;
        }
        s.opts = o;
    }

    /// Whether the active GPU adapter supports native Apple `MTLFXTemporalScaler`.
    pub fn metalfx_supported(&self) -> bool {
        self.metalfx_supported
    }

    /// Whether `resolve_fs_pre_aa` was compiled into `SkyGpu` (enabling live MetalFX toggles).
    pub fn metalfx_compiled(&self) -> bool {
        self.resolve_pre_aa_pipe.is_some()
    }

    /// The legacy look has no weather terms, but materials and regional water
    /// still bind Sky. Every live update sets the view key before uploading
    /// the uniform. Consume it once to restore the cold-start state, keeping
    /// the cached textures reusable by their original keys.
    pub(crate) fn update_off(&self, queue: &wgpu::Queue, regional: bool) {
        let mut s = self.state.lock().unwrap();
        s.regional = regional;
        if s.atmo_view_key.take().is_some() {
            s.reflection_daylight = [[0.; 4]; 2];
            s.lamp_faces = 1.0;
            s.far_lamps_live = false;
            s.prev_vp = None;
            s.history_valid = false;
            queue.write_buffer(&self.uniform, 0, bytemuck::bytes_of(&SkyUniform::zeroed()));
        }
    }

    pub(crate) fn invalidate_region(&self) {
        let mut s = self.state.lock().unwrap();
        s.history_valid = false;
        s.prev_vp = None;
    }

    /// Start a resident lab still sequence with the same cut as a change
    /// of hour. Many updates may run while the first camera settles.
    /// Only encoded frames consume the cut. Keep the real previous look,
    /// camera and history availability for the ordinary cut checks.
    pub fn lab_recut_shots(&self) {
        self.state.lock().unwrap().recut = LOOK_RECUT_FRAMES;
    }

    /// Whether the next temporal resolve / MetalFX frame must reset its history (frame 0 or cut).
    pub fn is_reset_frame(&self) -> bool {
        let s = self.state.lock().unwrap();
        s.cut_hold || !s.history_valid
    }

    pub(crate) fn history_available(&self) -> bool {
        self.state.lock().unwrap().history_valid
    }

    /// Register the daylight camera around the photographed site.
    pub fn set_exterior_camera(&self, camera: crate::interior_meter::ExteriorCamera) {
        self.state.lock().unwrap().exterior_camera = Some(camera);
    }

    /// Register the glazed enclosure used by the camera meter in the playable interior.
    /// (`--subway-art`) An underground station's camera zone: below the street there the
    /// camera exposes for the station's own light (`StationZone`).
    pub fn set_station(&self, zone: StationZone) {
        crate::lift_car::set_station_zone(Some(zone)); // a car standing in it takes its scale (lift_car.rs)
        self.state.lock().unwrap().station = Some(zone);
    }

    /// What a lamp's face gives off this hour over the day's, for the traced mirrors.
    pub(crate) fn lamp_face_gain(&self) -> f32 {
        self.state.lock().unwrap().lamp_faces
    }

    /// (`--subway-art`) Register the station's 3D enclosure and street stairwell portals so
    /// exterior-only passes can be skipped when provably unseen (`--no-underground-cull`).
    pub fn set_enclosure(&self, enclosure: UndergroundEnclosure) {
        self.state.lock().unwrap().enclosure = Some(enclosure);
    }

    /// Whether the camera is deep enough inside `StationZone` (`weight >= 1.0`) that the
    /// station supplies a fixed exposure and the GPU `SceneMeter` reading is unused.
    pub fn station_full_exposure(&self, eye: glam::Vec3) -> bool {
        !crate::room_base::one_meter() && self.state.lock().unwrap().station.is_some_and(|z| z.weight(eye) >= 1.0)
    }

    /// The street's height over an eye inside a station's plan.
    pub(crate) fn street_over(&self, eye: [f32; 3]) -> Option<f32> {
        self.state.lock().unwrap().station.filter(|z| (z.min[0]..=z.max[0]).contains(&eye[0]) && (z.min[1]..=z.max[1]).contains(&eye[2])).map(|z| z.datum_y)
    }

    /// Smooth `0..1` underground station adaptation weight (`StationZone::weight`, `0.0` outdoors).
    pub fn station_weight(&self, eye: glam::Vec3) -> f64 {
        self.state.lock().unwrap().station.map_or(0.0, |z| z.weight(eye))
    }

    pub(crate) fn outside_city(&self) -> (UndergroundFrame, UndergroundFrame) {
        let mut s = self.state.lock().unwrap();
        let prev = std::mem::take(&mut s.ug_frame);
        (prev, s.ug_frame)
    }

    /// Classify this frame's camera against the registered underground station enclosure,
    /// returning `(previous, current)` so callers detect transitions out of deep enclosure.
    pub fn eval_underground(&self, eye: glam::Vec3, planes: &[[f32; 4]; 6]) -> (UndergroundFrame, UndergroundFrame) {
        let mut s = self.state.lock().unwrap();
        let prev = s.ug_frame;
        let cur = s.enclosure.as_ref().map_or(UndergroundFrame::default(), |e| e.classify(eye, planes));
        if prev.no_sky_portal && !cur.no_sky_portal {
            s.shadow_full_refresh = true;
            s.refl_full_refresh = true;
            s.rad_full_refresh = true;
        }
        s.ug_frame = cur;
        (prev, cur)
    }

    /// Visibility shared by the city and water passes after the sky update.
    pub(crate) fn city_visibility(&self) -> (UndergroundFrame, bool) {
        let s = self.state.lock().unwrap();
        (s.ug_frame, s.far_lamps_live)
    }

    /// This frame's underground visibility classification (from the last `eval_underground`).
    pub fn underground_frame(&self) -> UndergroundFrame {
        self.state.lock().unwrap().ug_frame
    }

    /// World-Y cutoff for rejecting above-roof exterior city objects in `cull.wgsl` when
    /// `deep_enclosed` is true (`0.0` disables the cutoff). Only active below the solid concourse
    /// floor slab (Muni & BART), so street-level slabs sealing concourse stairwell edges stay drawn.
    pub fn underground_roof_cut_y(&self) -> f32 {
        let s = self.state.lock().unwrap();
        if !s.ug_frame.deep_enclosed {
            return 0.0;
        }
        s.enclosure.as_ref().map_or(0.0, |e| {
            let y = e.roof_y + 0.25;
            if y == 0.0 { 0.001 } else { y }
        })
    }

    pub fn set_interior_meter(&self, meter: crate::interior_meter::InteriorMeter) {
        self.state.lock().unwrap().interior_meter = Some(meter);
    }

    /// The world clock (seconds since the world's epoch) and the frame time
    /// the next update advances it by. Default: 1/60 s a frame from
    /// `SkyOptions::world_time_s`.
    pub fn set_clock(&self, world_s: f64, dt: f64) {
        let mut s = self.state.lock().unwrap();
        s.world_s = world_s;
        s.dt = dt.max(0.0);
    }

    /// (bench captures) The frame counter moves on to the next multiple of
    /// `period`: the sub-pixel jitter's phase and every pass seeded by the frame
    /// (`flags.y`: the reflections' and the lit fog's jitter, the volume's
    /// reconstruction offset, the clouds' blue-noise step; all periodic in a
    /// divisor of `period`) start from one phase, so the frames a capture
    /// renders do not depend on how many frames its settle took (a wall-clock
    /// bound); the counter never goes back, so no history (the lit fog's frame
    /// stamp) can match a frame of the capture before it.
    pub fn align_frame_phase(&self, period: u32) {
        let mut s = self.state.lock().unwrap();
        s.frame = (s.frame / period + 1).wrapping_mul(period);
    }

    /// `--smooth-time`: the exposure converges instead of snapping on a turn or
    /// a clock jump (only a camera cut snaps it), the histories survive weather
    /// steps under `WEATHER_RECUT_STEPS`, midnight is no clock jump, and the moon's
    /// key weight blends the clouds' light (`SkyTerms::moon_weight`).
    /// (lighting, `--light-shadows`) the street lamps in SF's 3000 K LED colour.
    pub(crate) fn set_led_lamps(&self, on: bool) {
        self.state.lock().unwrap().led = on;
    }

    pub(crate) fn set_smooth_time(&self, on: bool) {
        self.state.lock().unwrap().smooth = on;
    }

    /// (`--photo-finish`) the level (0 off): the measured air and the lens's bloom.
    /// The measured air reaches the tables through the medium `update` writes
    /// (`atmo_m`: the aerosol's absorption and scale height, eo-sky `photo`), so
    /// the tables' passes are the default ones and the medium's change rebuilds them.
    pub(crate) fn set_photo_finish(&self, level: u8) {
        self.state.lock().unwrap().photo = level;
    }

    pub fn world_time(&self) -> f64 {
        self.state.lock().unwrap().world_s
    }

    /// The frame time each update advances the world clock by (`set_clock`;
    /// 1/60 s by default). The probe grid's fades run on it (lighting).
    pub fn frame_dt(&self) -> f64 {
        self.state.lock().unwrap().dt
    }

    /// The weather in force (preset, or the schedule at the world clock: with
    /// the continuous weather at the instant, the ground water between the
    /// whole seconds; without it re-derived once a world second, the ground
    /// water's integration being a few thousand steps, and held for that second).
    pub fn weather(&self) -> eo_sky::WeatherState {
        let mut s = self.state.lock().unwrap();
        // the live calendar's date follows the world clock this sky draws (eo-look
        // `sun::set_calendar_clock`; eo-sky's weather functions stay pure)
        eo_look::sun::set_calendar_clock(s.world_s);
        if let WeatherMode::Schedule = s.opts.weather {
            if s.opts.continuous_weather {
                let w = s.continuous_weather();
                return apply_wet_override(&s.opts, w);
            }
            let sec = s.world_s.floor();
            if let Some((t, w)) = s.weather_cache {
                if t == sec {
                    return w;
                }
            }
            let w = weather_of(&s.opts, sec);
            s.weather_cache = Some((sec, w));
            return w;
        }
        weather_of(&s.opts, s.world_s)
    }

    pub(crate) fn inlet_fill(&self, w: &eo_sky::WeatherState) -> f32 {
        let s = self.state.lock().unwrap();
        if !s.opts.wet { return 0.0; }
        surface_water(&s.opts, w, s.world_s - s.rain_start_s).1 as f32
    }

    /// The weather at the world clock's whole second (`weather_of` at
    /// `floor(world_s)` under the schedule, a preset as `weather`): what eo-net
    /// and eo-server sample for the road and the player's physics, once a world
    /// second, so local play steps the player as online play predicts it; and
    /// what the look frame is graded with (look.rs `frame_built`: a regrade
    /// can build the physical daylight, ~6 ms, so it stays at most once a world
    /// second). Without the continuous weather it is `weather`.
    pub fn weather_tick(&self) -> eo_sky::WeatherState {
        {
            let mut s = self.state.lock().unwrap();
            if let (WeatherMode::Schedule, true) = (s.opts.weather, s.opts.continuous_weather) {
                eo_look::sun::set_calendar_clock(s.world_s);
                let sec = s.world_s.floor();
                if let Some((_, w)) = s.weather_cache.filter(|c| c.0 == sec) {
                    return w;
                }
                let w = s.continuous_schedule().whole_second(sec);
                let w = apply_wet_override(&s.opts, w);
                s.weather_cache = Some((sec, w));
                return w;
            }
        }
        self.weather()
    }

    pub(crate) fn source_transport(&self) -> Option<SourceTransport> {
        self.state.lock().unwrap().transport
    }

    /// The sky actually uploaded, as distinct from the next requested hour.
    pub fn terms(&self) -> Option<eo_sky::SkyTerms> {
        self.state.lock().unwrap().terms
    }

    /// The street lamps (replaces the set). Returns how many were kept.
    /// The fallback placement's street lamps (they stand down where the props
    /// slice's real lamps are resident, `set_props_tiles`).
    pub fn set_lamps(&self, queue: &wgpu::Queue, lamps: &[LampLight]) -> usize {
        self.set_lamps_with_registered_prefix(queue, lamps, 0)
    }

    pub fn source_lighting(&self) -> bool {
        self.source_lighting
    }

    /// (`--lamp-ownership`) Whether this sky's gather marks the static lamps
    /// whose lens it draws: its counter then carries a bit per lamp after the
    /// counts, reaches and histograms (`light_counter_bytes`).
    pub fn lamp_ownership(&self) -> bool {
        self.counter.size() == light_counter_bytes(true)
    }

    /// The registered sources at the front of the static lamp list, as the
    /// gather has them (0 without source lighting).
    pub fn registered_lamps(&self) -> u32 {
        self.registered_count.load(Ordering::Relaxed)
    }

    /// (`--lamp-ownership`) The far city's lamp sprites are attached over the
    /// static lamps, in their order (hlod_lights.rs `FarLights::new`). The
    /// gather may then leave a lamp's lens to its far sprite
    /// (sky_lights.wgsl `lt_far_lens`); with none attached every near lens draws.
    pub fn set_far_lamps(&self, count: u32) {
        self.far_lamp_count.store(count, Ordering::Relaxed);
    }

    /// (`--long-reflections`) The lamps that throw columns on the water (the
    /// far lamps and the reflection-only ones, hlod_lights.rs): from now their
    /// columns are drawn from these, by wedge, in place of the gathered lamps'.
    pub(crate) fn column_buffer(&self) -> &wgpu::Buffer {
        &self.column_buffer
    }

    pub(crate) fn set_far_columns(&self, lamps: Vec<crate::hlod_lights::FarLamp>) {
        if lamps.is_empty() || !crate::long_reflections::on() {
            return;
        }
        let _ = self.far_columns.set(crate::water_columns::Columns::new(self.column_buffer.clone(), lamps));
    }

    /// The props flags' bit 4 (sky_lights.wgsl `LT_FLAG_FAR_LAMPS`): set only
    /// with lamp ownership compiled in and far sprites attached, so the
    /// gather's uniform is as before without the switch.
    fn far_lamps_flag(&self) -> u32 {
        ((self.lamp_ownership() && self.far_lamp_count.load(Ordering::Relaxed) > 0) as u32) << 4
    }

    /// Registered lights precede procedural road lights. District uploads
    /// can displace only the latter, even when the list is capped.
    pub fn set_lamps_with_registered_prefix(&self, queue: &wgpu::Queue, lamps: &[LampLight], registered: usize) -> usize {
        let n = lamps.len().min(LAMP_CAP as usize);
        let registered = if self.source_lighting { registered.min(n) } else { 0 };
        self.registered_count.store(registered as u32, Ordering::Relaxed);
        let (sources, fallback) = lamps[..n].split_at(registered);
        // (`--night-colors`) where the lit streets are, for the camera's night lift
        crate::natural_sky::note_street_lamps(lamps[..n].iter().map(|l| l.pos));
        // (`--cloud-form`) the street lamps' light under the night clouds
        let grid = crate::cloud_form::lamp_grid(lamps[..n].iter().filter(|l| matches!(l.kind, LampKind::Street)).map(|l| (l.pos, l.candela)));
        queue.write_buffer(&self.cloud_lamps, 0, bytemuck::cast_slice(&grid));
        let gpu: Vec<GpuLight> = sources.iter().map(GpuLight::registered)
            .chain(fallback.iter().map(|l| GpuLight::for_gather(l, self.source_lighting))).collect();
        if !gpu.is_empty() {
            queue.write_buffer(&self.lamps, 0, bytemuck::cast_slice(&gpu));
        }
        self.lamp_count.store(n as u32, Ordering::Relaxed);
        if self.editor_count.swap(0, Ordering::Relaxed) != 0 {
            self.state.lock().unwrap().editor_sources = None;
            self.signal_count.store(0, Ordering::Relaxed);
            self.clear_light_hold(queue);
        }
        if crate::look::shader_features().night_sky {
            // (`--night-sky`) the glow the street lamps give the sky: their centre, spread and flux
            // (the fallback placement is the whole city's inventory, placed once at load: models.rs)
            self.state.lock().unwrap().city_glow = eo_sky::night_sky::CityGlow::from_lamps(fallback);
        }
        if far_street_light_enabled() {
            // (`--far-street-light`) the pools on the ground, for the streets past the frame's lights.
            let layout = self.lamp_map_layout;
            if self.source_lighting {
                let mut s = self.state.lock().unwrap();
                if let Some(pools) = &mut s.pools {
                    pools.reindex(fallback);
                } else {
                    s.pools = Some(lamp_pools::PoolMap::new(fallback, layout));
                }
            }
            let map: Vec<u16> = bake_lamp_map_for(fallback, self.source_lighting, layout)
                .into_iter().map(crate::ambient_bake::f16_bits).collect();
            let side = layout.side;
            queue.write_texture(
                wgpu::TexelCopyTextureInfo { texture: &self.lamp_map, mip_level: 0, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All },
                bytemuck::cast_slice(&map),
                wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(layout.row_bytes()), rows_per_image: Some(side) },
                wgpu::Extent3d { width: side, height: side, depth_or_array_layers: 1 },
            );
        }
        n
    }

    pub fn lamp_count(&self) -> u32 {
        self.lamp_count.load(Ordering::Relaxed)
    }

    /// Replace only the editor's suffix in the existing gather buffer.
    /// The caller supplies the count captured after city load, and calls
    /// this before the props pump publishes the current signal lenses.
    pub fn set_editor_lights(&self, queue: &wgpu::Queue, city: u32, lights: &[LampLight]) {
        let n = lights.len() as u32;
        assert!(city <= self.lamp_count() && n <= LAMP_CAP.saturating_sub(city + SIGNAL_LIGHT_CAP));
        let gpu: Vec<_> = lights.iter().map(GpuLight::registered).collect();
        if n > 0 {
            queue.write_buffer(&self.lamps, u64::from(city) * std::mem::size_of::<GpuLight>() as u64, bytemuck::cast_slice(&gpu));
        }
        self.state.lock().unwrap().editor_sources = GpuLight::editor_sources(gpu);
        self.lamp_count.store(city + n, Ordering::Relaxed);
        self.editor_count.store(n, Ordering::Relaxed);
        self.signal_count.store(0, Ordering::Relaxed);
        self.clear_light_hold(queue);
    }

    pub(crate) fn local_sources(&self) -> (Option<std::sync::Arc<[GpuLight]>>, u64) {
        let state = self.state.lock().unwrap();
        if !state.opts.lights { return (None, 0); }
        let editor = if self.editor_count.load(Ordering::Relaxed) == 0 { None } else { state.editor_sources.clone() };
        (editor, state.room_lights.switch_revision)
    }

    fn clear_light_hold(&self, queue: &wgpu::Queue) {
        // Word 3 lets lights_rank retain a populous list for one empty frame.
        // A deliberate edit is never a dropout, even when every source goes away.
        queue.write_buffer(&self.counter, 3 * 4, &0u32.to_ne_bytes());
    }

    /// (`--signal-spill`) This frame's lit signal lenses near the eye, after the
    /// static lamps in their buffer (at most `SIGNAL_LIGHT_CAP`): (lens centre,
    /// its axis, aspect 0 red / 1 yellow / 2 green). The gather takes each as a
    /// spot of its beam (eo-sky `lights::SIGNAL_*`), not as a street lamp.
    pub fn set_signal_lights(&self, queue: &wgpu::Queue, lenses: &[([f32; 3], [f32; 3], u32)]) {
        let base = self.lamp_count.load(Ordering::Relaxed);
        let n = (lenses.len() as u32).min(SIGNAL_LIGHT_CAP).min(LAMP_CAP.saturating_sub(base));
        let (co, ci) = (eo_sky::lights::SIGNAL_OUTER_DEG.to_radians().cos() as f32, eo_sky::lights::SIGNAL_INNER_DEG.to_radians().cos() as f32);
        let gpu: Vec<GpuLight> = lenses[..n as usize]
            .iter()
            .map(|(p, d, a)| {
                let k = (*a as usize).min(2);
                let cd = eo_sky::lights::SIGNAL_CD[k];
                GpuLight {
                    pos: *p,
                    intensity: cd as f32,
                    color: crate::props::signal_color(k).map(|v| v as f32),
                    range: (cd / eo_sky::lights::SIGNAL_REACH_LUX).sqrt() as f32,
                    dir: *d,
                    cos_outer: co,
                    cos_inner: ci,
                    kind: SIGNAL_LIGHT_KIND,
                    // its lens's area: its reflections' source size (the lobe and the beam's
                    // clear near reach are the kind's, sky_light.wgsl)
                    size: eo_sky::lights::SIGNAL_LENS_AREA_M2 as f32,
                    pad: SIGNAL_MARK,
                }
            })
            .collect();
        if !gpu.is_empty() {
            queue.write_buffer(&self.lamps, base as u64 * 64, bytemuck::cast_slice(&gpu));
        }
        self.signal_count.store(n, Ordering::Relaxed);
    }

    /// The cells by the water (`set_waterside`): a lamp in one is drawn in the sea too.
    pub fn waterside_count(&self) -> u32 {
        self.waterside.load(Ordering::Relaxed)
    }

    /// The waterside cells: a grid of `cols` x `rows` cells of `cell` metres
    /// from `corner` (x, z), `cells` row-major (true: within the waterside
    /// reach of the shore). At most `WATER_CELLS_MAX` on a side.
    /// (`--look cinematic`, stage L2) The street lamp palette (eo-sky
    /// `cine_lamps::PaletteGrid`): each street's lamp colour and axis, read by
    /// the gather where a street luminaire stands (sky_lights.wgsl
    /// `lt_cine_street`). Its corner becomes the waterside grid's (eo-app
    /// builds both on the elevation grid's corner). Nothing is written without
    /// the look compiled in (the masks then have no room for it) or for a grid
    /// over `PALETTE_CELLS_MAX` on a side. Returns whether it was kept.
    pub fn set_lamp_palette(&self, queue: &wgpu::Queue, grid: &eo_sky::cine_lamps::PaletteGrid) -> bool {
        if (self.masks.size() as usize) < (MASK_WORDS + PALETTE_WORDS) * 4 || grid.cols > PALETTE_CELLS_MAX || grid.rows > PALETTE_CELLS_MAX || grid.cell <= 0.0 {
            return false;
        }
        let words = grid.words();
        queue.write_buffer(&self.masks, MASK_WORDS as u64 * 4, bytemuck::cast_slice(&words[..words.len().min(PALETTE_WORDS)]));
        let mut s = self.state.lock().unwrap();
        s.water.0[0] = grid.corner[0] as f32;
        s.water.0[1] = grid.corner[1] as f32;
        s.palette = (grid.cell as f32, grid.cols as u32, grid.rows as u32);
        true
    }

    pub fn set_waterside(&self, queue: &wgpu::Queue, corner: [f64; 2], cell: f64, cols: usize, rows: usize, cells: &[bool]) {
        let (cols, rows) = (cols.min(WATER_CELLS_MAX), rows.min(WATER_CELLS_MAX));
        let mut words = vec![0u32; (cols * rows).div_ceil(32).max(1)];
        let mut n = 0;
        for r in 0..rows {
            for c in 0..cols {
                if cells.get(r * cols + c).copied().unwrap_or(false) {
                    let b = r * cols + c;
                    words[b / 32] |= 1 << (b % 32);
                    n += 1;
                }
            }
        }
        queue.write_buffer(&self.masks, TILE_WORDS as u64 * 4, bytemuck::cast_slice(&words));
        self.waterside.store(n, Ordering::Relaxed);
        self.state.lock().unwrap().water = ([corner[0] as f32, corner[1] as f32, cell as f32, 0.0], [cols as u32, rows as u32, 0, 0]);
    }

    /// The props slice's resident tiles (`eo_street` tile keys): the fallback
    /// lamps stand down in them, the props' own lamps light them. Written
    /// when the set changes.
    pub fn set_props_tiles(&self, queue: &wgpu::Queue, keys: impl Iterator<Item = (i32, i32)>) {
        let mut words = vec![0u32; TILE_WORDS];
        for (x, z) in keys {
            let (kx, kz) = (x + 128, z + 128);
            if (0..256).contains(&kx) && (0..256).contains(&kz) {
                let b = (kz * 256 + kx) as usize;
                words[b / 32] |= 1 << (b % 32);
            }
        }
        let mut s = self.state.lock().unwrap();
        if s.tiles != words {
            queue.write_buffer(&self.masks, 0, bytemuck::cast_slice(&words));
            s.tiles = words;
        }
    }

    /// Publish a complete tile on upload completion, or relinquish it on
    /// eviction. An empty resident list explicitly owns a dark tile.
    pub fn set_district_lights(&self, queue: &wgpu::Queue, key: (i32, i32), lamps: Option<&[crate::props::GpuLampLight]>) {
        if !self.source_lighting || !(-128..128).contains(&key.0) || !(-128..128).contains(&key.1) {
            return;
        }
        let b = ((key.1 + 128) * 256 + key.0 + 128) as usize;
        let mut s = self.state.lock().unwrap();
        let word = &mut s.tiles[b / 32];
        let bit = 1u32 << (b % 32);
        let was_resident = *word & bit != 0;
        if !was_resident && lamps.is_none() {
            return;
        }
        if was_resident != lamps.is_some() {
            *word ^= bit;
            queue.write_buffer(&self.masks, (b / 32 * 4) as u64, bytemuck::bytes_of(word));
        }
        if self.lamp_map_layout.side > 1 {
            let pools = s.pools.get_or_insert_with(|| lamp_pools::PoolMap::new(&[], self.lamp_map_layout));
            pools.replace(key, lamps, self.district_luminaires);
        }
    }

    /// The props slice's lamp lights (`PropsGpu::lights_buffer`, `light_count_buffer`), once they exist.
    pub(crate) fn bind_props(&self, props: Option<(&wgpu::Buffer, &wgpu::Buffer)>) {
        let mut s = self.state.lock().unwrap();
        let same = match (&s.props, props) {
            (None, None) => true,
            (Some((a, b)), Some((c, d))) => a == c && b == d,
            _ => false,
        };
        if !same {
            s.props = props.map(|(a, b)| (a.clone(), b.clone()));
            // The light bind groups carry them: built again.
            s.lights_bg0 = None;
            s.agents_bg.stale();
        }
    }

    /// (`--shop-light`, stage N1) The shop windows' lights (shop_lights.rs
    /// `build`; replaces the set, once their placement is done): gathered each
    /// night frame near the eye (`SkyOptions::shop_light`'s reach), lit by
    /// their hours. An empty set binds the stand-in and gathers nothing.
    /// (`--indoor-white`) the colour of the lamps about `eye` (indoor_white.rs `lamps_colour`).
    pub(crate) fn lamps_about(&self, eye: [f32; 3], inside: impl Fn([f32; 3]) -> bool) -> Option<[f32; 3]> {
        let state = self.state.lock().unwrap();
        state.room_lights.colour(state.opts.lights, eye, inside)
    }

    pub fn set_shop_lights(&self, queue: &wgpu::Queue, lights: &[crate::shop_lights::GpuShopLight]) {
        self.set_streamed_shop_lights(queue, lights, false);
    }

    /// The caller can identify changed room emitters before unrelated
    /// storefront, traffic and garage lights are merged into this upload.
    pub fn set_streamed_shop_lights(
        &self, queue: &wgpu::Queue, lights: &[crate::shop_lights::GpuShopLight], plan_lamps_changed: bool,
    ) {
        if crate::lab::enabled() {
            self.state.lock().unwrap().lab_shops = lights.to_vec();
        }
        self.write_shop_lights(queue, lights, plan_lamps_changed);
    }

    /// (lab `response`, toggle `lab_lamp_off`) Write the game's lamps again, the
    /// one indoors nearest `eye` dark when `off`: the same write as a real change,
    /// so every cache and local shadow sees it. Returns that lamp's place, or None
    /// where the game has written no lit lamp.
    pub fn lab_lamp_off(&self, queue: &wgpu::Queue, eye: [f32; 3], off: bool) -> Option<[f32; 3]> {
        let (mut lights, source) = {
            let s = self.state.lock().unwrap();
            (s.lab_shops.clone(), self.source_lighting)
        };
        let far = |l: &crate::shop_lights::GpuShopLight| (0..3).map(|i| (l.pos[i] - eye[i]).powi(2)).sum::<f32>();
        // a lamp of a room first; else the nearest lit one
        let nearest = [true, false].into_iter().find_map(|indoors| {
            lights.iter().enumerate()
                .filter(|(_, l)| l.candela > 0.0 && (!indoors || crate::shop_lights::gathers_interior(l, source)))
                .min_by(|a, b| far(a.1).total_cmp(&far(b.1)))
                .map(|(i, _)| i)
        })?;
        let place = lights[nearest].pos;
        if off {
            lights[nearest].candela = 0.0;
            lights[nearest].security = 0.0;
        }
        self.write_shop_lights(queue, &lights, false);
        Some(place)
    }

    /// The lamps as last written, for what is lit by them (probe_grid.rs `LampPoint`).
    pub(crate) fn lamp_points(&self) -> std::sync::Arc<Vec<crate::probe_grid::LampPoint>> {
        self.state.lock().unwrap().room_lights.points.clone()
    }

    fn write_shop_lights(
        &self, queue: &wgpu::Queue, lights: &[crate::shop_lights::GpuShopLight], plan_lamps_changed: bool,
    ) {
        let mut s = self.state.lock().unwrap();
        s.room_lights.replace(lights, self.source_lighting, plan_lamps_changed);
        if plan_lamps_changed {
            self.clear_light_hold(queue);
        }
        // (`--light-by-cause`) a whole new list: anything can have changed
        crate::light_by_cause::everywhere(crate::light_by_cause::LAMP);
        if s.lamp_records.replace(lights, self.source_lighting) {
            s.tube_frames = 0;
        }
        s.shops = (!lights.is_empty()).then(|| {
            let b = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("sky-shop-lights"),
                size: (lights.len() * std::mem::size_of::<crate::shop_lights::GpuShopLight>()) as u64,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            queue.write_buffer(&b, 0, bytemuck::cast_slice(lights));
            (b, lights.len() as u32)
        });
        // The light bind groups carry them: built again.
        s.lights_bg0 = None;
        s.agents_bg.stale();
    }

    /// (`--lamp-kinds`) whether a resident props tile holds a bore's lamp; a frame late at most.
    pub fn set_tunnel_prop_lamps(&self, any: bool) {
        self.state.lock().unwrap().tunnel_prop_lamps = any;
    }

    /// (`--lamp-kinds`) the light list can hold interior tubes alone, and has for as many
    /// frames as a late upload can take.
    pub(crate) fn tube_lamps(&self) -> bool {
        self.state.lock().unwrap().tube_frames >= crate::draw_ranges::VOLATILE_FRAMES
    }

    /// The shop windows' lights handed over (0 before or without them).
    pub fn shop_light_count(&self) -> u32 {
        self.state.lock().unwrap().shops.as_ref().map(|(_, n)| *n).unwrap_or(0)
    }

    /// Update a contiguous slice of `GpuShopLight` entries in-place on the GPU (e.g., interactive
    /// residential room light switches, lamps, garage work light, and animated hearth firelight).
    pub fn write_shop_lights_at(&self, queue: &wgpu::Queue, first: u32, lights: &[crate::shop_lights::GpuShopLight]) {
        if lights.is_empty() {
            return;
        }
        let mut s = self.state.lock().unwrap();
        let Some(end) = (first as usize).checked_add(lights.len()) else { return };
        let source = self.source_lighting;
        let State { shops, room_lights, lamp_records, lab_shops, tube_frames, .. } = &mut *s;
        let Some((buf, _)) = shops.as_ref().filter(|(_, count)| end <= *count as usize) else { return };
        if room_lights.patch(first, lights, source) {
            self.clear_light_hold(queue);
        }
        if lamp_records.write(first, lights, source) {
            *tube_frames = 0;
        }
        if let Some(entries) = lab_shops.get_mut(first as usize..end) {
            entries.copy_from_slice(lights);
        }
        for l in lights {
            let (at, reach) = (glam::Vec3::from_array(l.pos), glam::Vec3::splat(l.range.max(0.0)));
            crate::light_by_cause::note(crate::light_by_cause::LAMP, at - reach, at + reach);
        }
        let offset = u64::from(first) * std::mem::size_of::<crate::shop_lights::GpuShopLight>() as u64;
        queue.write_buffer(buf, offset, bytemuck::cast_slice(lights));
    }

    /// The last gather's frame list (as many as it kept) and every light
    /// cluster's list (its count, then its slots): tests and the capture
    /// cards' census (blocks; diagnostics only).
    pub fn lights_readback(&self, ctx: &crate::GpuContext) -> anyhow::Result<(Vec<GpuLight>, Vec<Vec<u32>>)> {
        let (lights, clusters, _) = self.lights_readback_with_count(ctx)?;
        Ok((lights, clusters))
    }

    /// Include the attempted append count before the frame-list cap. This
    /// reuses the same three still-probe copies, including the counter.
    pub fn lights_readback_with_count(&self, ctx: &crate::GpuContext) -> anyhow::Result<(Vec<GpuLight>, Vec<Vec<u32>>, u32)> {
        let copy = |b: &wgpu::Buffer| -> anyhow::Result<Vec<u8>> {
            let staging = ctx.device.create_buffer(&wgpu::BufferDescriptor { label: Some("sky-lights-readback"), size: b.size(), usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
            let mut enc = ctx.device.create_command_encoder(&Default::default());
            enc.copy_buffer_to_buffer(b, 0, &staging, 0, b.size());
            ctx.queue.submit([enc.finish()]);
            crate::read_mapped(ctx, &staging)
        };
        let count: Vec<u32> = bytemuck::pod_collect_to_vec(&copy(&self.counter)?);
        let n = (count[0] as usize).min(FRAME_LIGHT_CAP as usize);
        let lights: Vec<GpuLight> = bytemuck::pod_collect_to_vec(&copy(&self.frame_lights)?);
        let words: Vec<u32> = bytemuck::pod_collect_to_vec(&copy(&self.clusters)?);
        let ncl = (CLUSTERS[0] * CLUSTERS[1] * CLUSTERS[2]) as usize;
        let cap = CLUSTER_CAP as usize;
        let clusters = (0..ncl).map(|c| words[ncl + c * cap..ncl + c * cap + (words[c] as usize).min(cap)].to_vec()).collect();
        Ok((lights[..n].to_vec(), clusters, count[0]))
    }

    /// This frame's sub-pixel jitter (NDC), zero without TAA or MetalFX.
    pub fn jitter(&self) -> [f32; 2] {
        let s = self.state.lock().unwrap();
        if (s.opts.taa || s.opts.metalfx) && s.depth_ok { s.jitter } else { [0.0; 2] }
    }

    /// (`--dynamic-res`) Record the active scene sub-rect `(rw, rh)` for the current frame.
    /// Quantized even; call before `begin_frame` / `update` so jitter, `skyu.drs`, and scene
    /// dispatches/viewports match frame N synchronously.
    pub fn set_active_render_size(&self, active: (u32, u32)) {
        let mut s = self.state.lock().unwrap();
        s.cur_render_size = if active.0 > 0 && active.1 > 0 {
            ((active.0 & !1).max(2), (active.1 & !1).max(2))
        } else {
            (0, 0)
        };
    }

    /// (`--tsr`) Per-pixel temporal confidence (R) & thin-detail lock (G) texture view for
    /// parity `p` (`None` when `SF_TSR` was not compiled in or before targets exist).
    pub fn tsr_conf_view(&self, p: usize) -> Option<wgpu::TextureView> {
        self.targets.lock().unwrap().as_ref().and_then(|t| t.tsr_conf.as_ref().map(|c| c[p].clone()))
    }

    /// Advance the frame: the jitter for the coming frame (call before the camera is used).
    /// Pass the scaled render resolution `(rw, rh)` when TAAU (`render_scale < 0.999`) or DRS is active.
    pub(crate) fn begin_frame(&self, render_size: (u32, u32), lamp_agents: Option<u32>) {
        let mut s = self.state.lock().unwrap();
        // LtParams is uploaded before the encode binds this frame's agent
        // buffers. A stale count drops new beams or revives retired ones.
        s.agents_bg.count = lamp_agents;
        s.prev_jitter = s.jitter;
        let active = if self.drs_compiled && s.opts.drs_target_fps > 0.0 && s.cur_render_size.0 > 0 && s.cur_render_size.1 > 0 {
            s.cur_render_size
        } else {
            render_size
        };
        let phases = if self.drs_compiled && s.opts.drs_target_fps > 0.0 {
            taau_halton_phases(s.opts.drs_min_scale.clamp(0.5, 1.0)).max(16)
        } else if self.resolve_pre_aa_pipe.is_some() && s.opts.metalfx {
            taau_halton_phases(s.opts.render_scale).max(16)
        } else if self.tsr_compiled && s.opts.tsr && s.opts.render_scale >= 0.999 {
            16
        } else {
            taau_halton_phases(s.opts.render_scale)
        };
        let i = s.frame % phases + 1;
        let (w, h) = (active.0.max(1) as f32, active.1.max(1) as f32);
        s.jitter = [(halton(i, 2) - 0.5) * 2.0 / w, (halton(i, 3) - 0.5) * 2.0 / h];
    }

    pub(crate) fn room_air_buffer(&self) -> Option<&wgpu::Buffer> {
        self.room_air.as_ref()
    }

    /// The full-size sun pass supplied the near beam this frame. The room
    /// upload clears this word every frame, including when tracing drops out.
    pub(crate) fn traced_room_air(&self, queue: &wgpu::Queue) {
        if let Some(rooms) = &self.room_air {
            queue.write_buffer(rooms, crate::room_air::TRACED_OFFSET, bytemuck::bytes_of(&1.0f32));
        }
    }

    /// (`--room-air`) The rooms about the camera, for this frame's resolve.
    pub(crate) fn set_rooms(&self, queue: &wgpu::Queue, eye: [f32; 3], volumes: &[crate::interior_volumes::InteriorVolume]) {
        if let Some(rooms) = &self.room_air {
            queue.write_buffer(rooms, 0, bytemuck::bytes_of(&crate::room_air::about(eye, volumes, crate::room_air::on())));
        }
    }

    /// The weather, the decks and the night for this frame, and the uniform.
    /// `f` is the look frame (already built for this weather), `cam` the
    /// unjittered camera.
    /// `scene`: the scene meter's latest reading and the display's shoulder
    /// (`--no-scene-meter`: None, the dome estimate below meters the frame).
    /// `source_lens`: the playable house's calibrated source camera (`--blender-camera`) may take the ground floor's lens.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn update(&self, queue: &wgpu::Queue, cam: &Camera, f: &eo_look::LookFrame, terms: &eo_sky::SkyTerms, out_size: (u32, u32), depth_ok: bool, daylight: Option<&eo_look::phys::Daylight>, scene: Option<(Option<eo_sky::night::SceneMeterReading>, f64)>, source_lens: bool, regional: bool) -> f64 {
        if !self.sheet_ready.swap(true, Ordering::Relaxed) {
            let sheet = eo_sky::clouds::bake_sheet(0x5eed_c10d);
            for (mip, level) in eo_sky::clouds::sheet_mips(&sheet).iter().enumerate() {
                let r = (SHEET_RES >> mip).max(1);
                queue.write_texture(
                    wgpu::TexelCopyTextureInfo { texture: &self.sheet, mip_level: mip as u32, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All },
                    bytemuck::cast_slice(level),
                    wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(r * 4), rows_per_image: Some(r) },
                    wgpu::Extent3d { width: r, height: r, depth_or_array_layers: 1 },
                );
            }
        }
        self.clouds.upload_once(queue); // the blue-noise tile, once
        let mut s = self.state.lock().unwrap();
        // Lamp tables and the vehicle gather belong to the parked city.
        // Preserve authored options so returning restores the next frame.
        let mut o = if self.lab.is_some() { s.opts.with_lab_overrides() } else { s.opts };
        // (`lights_out`, true_sources.rs) no lamp of any list, near or far, and no cached lamp light
        if crate::true_sources::lights_out() {
            o.lights = false;
            for cause in [crate::light_by_cause::LAMP, crate::light_by_cause::SUN, crate::light_by_cause::STATIC] {
                crate::light_by_cause::everywhere(cause);
            }
        }
        s.regional = regional;
        if regional {
            o.lights = false;
        }
        s.frame = s.frame.wrapping_add(1);
        let dt = s.dt;
        s.world_s += dt;
        s.depth_ok = depth_ok;
        let vp = cam.view_proj();
        let prev_vp = s.prev_vp.unwrap_or(vp);
        let prev_eye = if s.prev_vp.is_some() { s.prev_eye } else { cam.eye };
        // A camera cut (or a first frame) discards the history.
        // a clock jump of a quarter hour or more is a cut too (the clouds and
        // the frame of another hour must not linger in the histories: a blue-hour
        // card taken after a golden one kept the golden clouds for its settle).
        // `--smooth-time`: the clock's distance wraps at midnight (a moving clock
        // passes it), and only a weather change of `WEATHER_RECUT_STEPS` key steps or of
        // kind between two updates recuts the histories (a schedule's slow drift does not).
        let smooth = s.smooth;
        let hour_gap = |a: f64, b: f64| {
            let d = (a - b).abs();
            if smooth { d.rem_euclid(24.0).min(24.0 - d.rem_euclid(24.0)) } else { d }
        };
        let weather_moved = |a: (i64, i64, i64), b: (i64, i64, i64)| {
            if smooth { a.2 != b.2 || (a.0 - b.0).abs() >= WEATHER_RECUT_STEPS || (a.1 - b.1).abs() >= WEATHER_RECUT_STEPS } else { a != b }
        };
        let jumped = s.adapt.last_hour.is_some_and(|h| hour_gap(h, f.hour) >= 0.25);
        // A change of hour or weather discards the histories for two frames (the first
        // frame after a change may still carry the last look's terms).
        let look_now = (f.hour, weather_key(&terms.weather));
        if s.hist_look.is_some_and(|l| hour_gap(l.0, look_now.0) >= 0.25 || weather_moved(l.1, look_now.1)) {
            s.recut = LOOK_RECUT_FRAMES;
        }
        s.hist_look = Some(look_now);
        // a clock running far over real time (a time-lapse): the clouds' march cannot lean on
        // its history, so a frame must be clean by itself (`taa.x` = 2; sky_volume.wgsl,
        // sky_recon.wgsl). Held a few updates: a settling frame repeats its hour.
        let moved = s.clock.0.is_some_and(|h| {
            let gap = hour_gap(h, f.hour);
            gap > CLOCK_FAST_H && gap < 0.25
        });
        s.clock = (Some(f.hour), if moved { 8 } else { s.clock.1.saturating_sub(1) });
        // the recut frames count down per encoded frame (in `encode`), not per update.
        let recut = s.recut > 0;
        // Keep exposure adaptation smooth during turns. Reject reprojection
        // across abrupt view changes even when the eye did not move.
        let camera_cut = s.prev_vp.is_none() || cam.eye.distance_squared(prev_eye) > 25.0 * 25.0;
        let cut = camera_cut || jumped || recut || s.cut_hold
            || !crate::camera::history_continues(prev_vp, prev_eye, vp, cam.eye);
        if cut && !s.cut_hold && s.history_valid {
            let cause = if recut { "hour or weather" } else if camera_cut || jumped { "camera jump" } else { "view cut" };
            crate::cache_log::note("sky_history", cause, u64::from(out_size.0) * u64::from(out_size.1));
        }
        s.cut_hold = cut;
        // Frames of history since the cut: the volume averages them evenly until its
        // own weight takes over (one frame no longer stands for a dozen).
        s.hist_n = if cut || !s.history_valid { 0 } else { s.hist_n.saturating_add(1) };
        // the camera meter (eo-sky `night::meter`) over a 5 x 3 grid of
        // the view, centre-weighted; a cut or a turn of more than ~30 deg
        // snaps the adaptation (a new shot, not a pan).
        let turned = s.meter_fwd.is_some_and(|p| p.dot(cam.forward()) < 0.87);
        // Inside a tunnel bore (`--tunnels`), precompute the open-loop bore zone & full-depth gain so
        // `--auto-exposure-v2` can let a valid GPU `SceneMeter` reading drive exposure directly
        // (expanding lift/cut bounds smoothly with bore depth while retaining stop-down headroom on
        // sunlit portals) instead of overwriting the meter with an open-loop boost.
        let bore_open_loop = s.bore_depth.map(|d| {
            let zone = crate::structures::metered_bore_zone(d, terms.lamps_on, o.lights && s.tunnel_lamps);
            let t = eo_look::math::smoothstep(0.0, crate::structures::BORE_ADAPT_M, d);
            let full = crate::structures::bore_exposure_in_zone(f, terms, 1.0, crate::structures::BORE_ADAPT_M, zone);
            (d, zone, t, full)
        });
        let mut meter_had_reading = false;
        let station = s.station.filter(|_| !regional);
        // (`--interior-light`) no interior has a meter of its own: the station, the photographed
        // house's two and their fixed exposures give way to the camera's (room_base.rs `one_meter`)
        let one_meter = crate::room_base::one_meter();
        let station_fixed = !one_meter && station.is_some_and(|z| z.weight(cam.eye) >= 1.0);
        if station_fixed {
            // Deep inside `StationZone`, `z.target()` discards `ordinary` completely:
            // clear any stale cut snap so climbing back up to street level never stalls.
            s.meter_snap_after = None;
        }
        let meter = if s.dive || station_fixed {
            1.0
        } else if o.meter && let Some((reading, shoulder)) = &scene {
            // the scene meter: a reading of this view (taken after the last cut or
            // turn) sets the exposure; its first snaps the adaptation (a new shot).
            // (`--smooth-time`: only a camera cut, as below; `step_smooth` converges.)
            if camera_cut || ((cut || turned) && !smooth) {
                s.meter_snap_after = Some(s.frame);
                s.meter_floor = s.frame;
            }
            match reading {
                Some(r) if s.meter_snap_after.is_none_or(|a| r.frame >= a) => {
                    if s.meter_snap_after.take().is_some() {
                        s.adapt.current = None;
                    }
                    meter_had_reading = true;
                    if o.auto_exposure_v2 {
                        if let Some((_, _, bore_t, bore_full)) = bore_open_loop {
                            let bore_full_ev = bore_full.max(1e-6).log2();
                            let k = eo_sky::night::scene_meter_bore_v2(f.model.sun.altitude_deg, &r.hist, bore_t, bore_full_ev);
                            let hi_ev = eo_sky::night::SCENE_METER_V2_RANGE_EV
                                + (bore_full_ev.max(eo_sky::night::SCENE_METER_V2_RANGE_EV) - eo_sky::night::SCENE_METER_V2_RANGE_EV) * bore_t;
                            let lo_ev = eo_sky::night::SCENE_METER_V2_RANGE_EV
                                + ((-bore_full_ev).max(eo_sky::night::SCENE_METER_V2_RANGE_EV) - eo_sky::night::SCENE_METER_V2_RANGE_EV) * bore_t;
                            (r.prior * k / terms.exposure_target.max(1e-12)).clamp((-lo_ev).exp2(), hi_ev.exp2())
                        } else {
                            let k = eo_sky::night::scene_meter_with_v2(f.model.sun.altitude_deg, &r.hist, *shoulder, true);
                            let range = eo_sky::night::SCENE_METER_V2_RANGE_EV.exp2();
                            (r.prior * k / terms.exposure_target.max(1e-12)).clamp(1.0 / range, range)
                        }
                    } else {
                        let k = eo_sky::night::scene_meter_with_v2(f.model.sun.altitude_deg, &r.hist, *shoulder, false);
                        let range = eo_sky::night::SCENE_METER_RANGE_EV.exp2();
                        (r.prior * k / terms.exposure_target.max(1e-12)).clamp(1.0 / range, range)
                    }
                }
                _ => 1.0,
            }
        } else if o.meter {
            let (fw, rt) = (cam.forward(), cam.right());
            let up = rt.cross(fw);
            let ty = (0.5 * cam.fov_y_deg.to_radians()).tan();
            let tx = ty * cam.aspect;
            let mut dirs = Vec::with_capacity(15);
            for j in 0..3 {
                for i in 0..5 {
                    let (x, y) = (i as f32 / 2.0 - 1.0, j as f32 - 1.0);
                    let d = (fw + rt * (x * tx) + up * (y * ty)).normalize();
                    dirs.push(([d.x as f64, d.y as f64, d.z as f64], 1.5 - 0.5 * (x * x + y * y) as f64));
                }
            }
            // inside a landmark deck's room (deck_rooms.rs; none with `--no-landmark-access`),
            // a direction that meets the room's own surfaces meters them, not the sky or the open ground
            // (the dome estimate's correction only: the scene meter above reads the room in the frame,
            // as it does the house's rooms; the house's interior meter below is 1 away from the house).
            let e = cam.eye;
            let room = if regional { None } else {
                crate::deck_rooms::classify([e.x as f64, e.y as f64, e.z as f64], &dirs.iter().map(|d| d.0).collect::<Vec<_>>())
            };
            let room_dirs = room.map(|k| dirs.iter().zip(k).map(|(d, k)| (d.0, d.1, k)).collect::<Vec<_>>());
            let sky_meter = match daylight.filter(|d| d.weight > 0.0) {
                // the physical daylight's sky and card where it lights the frame (by its weight)
                Some(d) => {
                    let wt = d.weight;
                    let eff_beam = if o.deck_sun {
                        eo_sky::night::deck_mean_beam(&terms.weather, f.model.sun.altitude_deg)
                    } else {
                        eo_sky::night::mean_beam(&terms.weather)
                    };
                    let beam = eo_sky::night::key_on_ground(f) * eff_beam;
                    let card_js = 0.18 * (beam + eo_sky::night::ground_fill(f, eo_sky::night::SIDEWALK_ENV)) / std::f64::consts::PI;
                    let card_ph = 0.18 * eo_sky::night::horizontal_illuminance(f, &terms.weather, wt) / std::f64::consts::PI;
                    let card = card_js + (card_ph - card_js) * wt;
                    let eye_m = cam.eye.y as f64;
                    let sky = |dd: [f64; 3]| {
                        let js = eo_look::math::luminance(f.model.dome(dd));
                        js + (eo_look::math::luminance(d.sky(dd, eye_m)) - js) * wt
                    };
                    match &room_dirs {
                        // a room's card: the card without the sun's beam (the room's sky visibility scales it)
                        Some(rd) => eo_sky::night::meter_room_with(f, rd, card, card - 0.18 * beam / std::f64::consts::PI, &sky),
                        None => eo_sky::night::meter_with(f, &dirs, card, &sky),
                    }
                }
                None => match &room_dirs {
                    Some(rd) => eo_sky::night::meter_room(f, &terms.weather, rd),
                    None => eo_sky::night::meter(f, &terms.weather, &dirs),
                },
            };
            // (`--one-exposure-meter`) the camera's meter reads the drawn picture: no estimate under it
            // outdoors (a deck's room and the photographed house keep theirs).
            let sky_meter = {
                use crate::one_exposure_meter as one;
                let own = one::own_rule(cam.eye, room_dirs.is_some(), s.interior_meter.as_ref().filter(|_| !regional && !one_meter), s.exterior_camera.as_ref().filter(|_| !regional && !one_meter));
                one::estimate(sky_meter, self.camera_on(&o), own)
            };
            // the playable house's interior meter (eo-app `--house-photo`): the light the
            // view takes in through the house's glazing, while the eye is inside it.
            let gain = s.interior_meter.as_ref().filter(|_| !regional && !one_meter).map_or(1.0, |m| m.scene_gain(cam, f, &terms.weather, &dirs, sky_meter, terms.exposure_target));
            sky_meter * (1. + (gain - 1.) * (1. - terms.nightness))
        } else {
            1.0
        };
        s.meter_fwd = Some(cam.forward());
        // (`--smooth-time` / `--auto-exposure-v2`: normal turns converge smoothly instead of snapping.)
        if (cut || turned) && !smooth && !o.auto_exposure_v2 {
            s.adapt.current = None;
        }
        // Exposure: the target (weather, night solve, the meter), filtered.
        let mut ordinary = terms.exposure_target * meter;
        if let Some((d, zone, _, _)) = bore_open_loop {
            if !(o.auto_exposure_v2 && meter_had_reading) {
                // in a tunnel's bore (`--tunnels`): adapted to its lighting, the meter giving way
                // (also serves as Frame-0 / no-reading fallback for `--auto-exposure-v2`).
                ordinary = terms.exposure_target * crate::structures::bore_exposure_in_zone(f, terms, meter, d, zone);
            }
        }
        // (`--subway-art`) under the street in a station: its own exposure, the meter giving way down the stairs.
        if let Some(z) = station.as_ref().filter(|_| !one_meter) {
            ordinary = z.target(cam.eye, ordinary);
        }
        // inside a lift car: the camera adapts to the car's own light (lift_car.rs; none without a finished car)
        if !regional && !one_meter {
            ordinary = crate::lift_car::exposure_target(cam.eye, ordinary, terms.lamp_units_per_lux);
        }
        // the playable house's site camera (`--house-site-camera`): its registered exposure near the house.
        let target = s.exterior_camera.as_ref().filter(|_| !regional && o.meter && !one_meter).map_or(ordinary, |camera| {
            let daylight = (1.-terms.nightness)*(1.-terms.weather.profile.overcast);
            camera.target(cam.eye, ordinary, daylight.clamp(0.,1.))
        });
        let exposure = if o.adaptation {
            if o.auto_exposure_v2 {
                s.adapt.step_v2(target, f.hour, dt, camera_cut || (cut && !smooth))
            } else if smooth {
                s.adapt.step_smooth(target, f.hour, dt, camera_cut)
            } else {
                s.adapt.step(target, f.hour, dt)
            }
        } else {
            s.adapt.last_hour = Some(f.hour);
            target
        };
        s.exposure = exposure;
        if cut || !s.history_valid {
            crate::hitch::mark(crate::hitch::Mark::SkyHistoryReset, 1);
        }
        // The weather of this instant (the frame's terms carry the one it was built for).
        let w_now = match o.weather {
            // (continuous weather) the schedule at this frame's clock
            WeatherMode::Schedule if o.continuous_weather => s.continuous_weather(),
            WeatherMode::Schedule => s.weather_cache.map(|c| c.1).unwrap_or(terms.weather),
            WeatherMode::Preset(_) => terms.weather,
        };
        let w = &w_now;
        crate::lumen_haze::weather(w, o.seed);
        let lab_weight = o.cloud_lab_weight(w);
        if lab_weight > 0.0 {
            self.clouds.upload_lab_once(queue);
        }
        let vol_decks;
        let decks = if o.volumetric_clouds {
            vol_decks = eo_sky::clouds::volumetric_decks_with(w, o.fair_cumulus);
            &vol_decks
        } else if o.cloud_fringe {
            vol_decks = eo_sky::clouds::decks_with_fringe(w);
            &vol_decks
        } else {
            &terms.decks
        };
        let world_s = s.world_s;
        // the decks drift with the hour of the day too (the clock the
        // look is set to), so each hour shows another field (every card of one
        // camera showed the same clouds at 12, 18.5, 19.4 and 21 h).
        let drift_s = world_s + f.hour * 3600.0;
        let low_wrap = if o.volumetric_clouds { eo_sky::clouds::VOL_WRAP_TILE_M } else { eo_sky::clouds::LOW_TILE_M };
        let high_wrap = if o.volumetric_clouds { eo_sky::clouds::VOL_WRAP_TILE_M } else { eo_sky::clouds::HIGH_TILE_M };
        let low = if o.continuous_weather && o.weather == WeatherMode::Schedule {
            // (continuous weather) where the integral of the schedule's drift puts the low deck
            let integral = s.continuous_schedule().sustained_integral(world_s);
            eo_sky::clouds::schedule_low_offset(integral, world_s, f.hour, low_wrap)
        } else {
            eo_sky::clouds::drift_offset(decks.drift_low, drift_s, low_wrap)
        };
        let high = eo_sky::clouds::drift_offset(decks.drift_high, drift_s, high_wrap);
        let marine = eo_sky::clouds::drift_offset(decks.marine_drift, drift_s, eo_sky::clouds::MARINE_TILE_M);
        let v4 = |a: [f64; 3], w: f64| [a[0] as f32, a[1] as f32, a[2] as f32, w as f32];
        // The sky's irradiance on the cloud tops, and under the deck the ground's
        // bounce plus, at night, the city's glow (urban glow x the lamp pool colour).
        let m = &f.model;
        let sky_irr = m.sky_irradiance();
        let amb_top = sky_irr.map(|v| v / std::f64::consts::PI);
        // At night a deck's base is lit by the city below it (the sodium-orange
        // underside of San Francisco's low cloud): the night sky's own
        // radiance x 2.5 in the street-lamp colour, x the weather's urban glow
        // over clear's (environment-ibl.js `urbanGlow`).
        // (the full night's sky radiance, not this hour's: the city's light does
        // not grow with the twilight; it shows once the sky is darker than it,
        // from nautical twilight: sun -6 .. -12 deg)
        let glow = if regional { 0.0 } else {
            terms.lamps_on * (1.0 - eo_look::math::smoothstep(-12.0, -6.0, f.model.sun.altitude_deg))
                * w.profile.urban_glow / eo_sky::weather::CLEAR.urban_glow
        };
        // (`--night-sky`) the glow's ramp and weather without the practical gain below: the
        // switch's glow is the lamps' own flux, already on their photometric scale.
        // (`--true-sources`) no lamps, no skyglow
        let glow = city_glow_of(glow, o.lights, crate::true_sources::on());
        let ns_glow = glow;
        // (`--urban-sky`) the skyglow is the street lamps' light scattered back by the air over the
        // city: on their photometric scale (`--night-photometry`'s practical gain; 1 without it).
        let glow = if o.urban_sky && o.night_photometry { glow * eo_sky::night_photometry::practical_gain(f.model.sun.altitude_deg) } else { glow };
        // (lighting, `--light-shadows`) the glow in the LED lamps' colour.
        let pool = if s.led { eo_sky::lights::led_street_lamp_color() } else { eo_sky::lights::street_lamp_color() };
        let pool = crate::natural_sky::balanced(pool, crate::natural_sky::lamp_gains());
        let night_sky = {
            static N: std::sync::OnceLock<f64> = std::sync::OnceLock::new();
            *N.get_or_init(|| eo_look::math::luminance(eo_look::sky::SkyModel::new(1.0).sky_irradiance()) / std::f64::consts::PI)
        };
        let gnd = m.ground_radiance;
        // the volume's light (clouds, the marine layer, the shafts; the
        // city keeps the rig's own key). The rig's key carries the shipped
        // look's warm grade (R/B 1.75 at noon); a cloud or a fog bank is lit
        // by the sun itself, near white at a high sun (~5500 K, R/B ~1.1), and
        // reddened only as it sinks: the key is taken 60 % of the way to its
        // luminance at a high sun, less as the sun drops under 30 deg, and all
        // the way under a full deck, where every point is lit by light
        // scattered many times (the cream overcast and the sepia storm).
        let alt = m.sun.altitude_deg;
        let ovc = w.profile.overcast.clamp(0.0, 1.0);
        let neutral = (0.6 * eo_look::math::smoothstep(4.0, 30.0, alt)).max(ovc);
        // The moon's key (the JS's day-for-night units, up to 0.02) is a third of
        // the twilight sky's irradiance at the blue hour, where the real moon is
        // ~1/1000 of it: through the clouds' forward lobe it lit a twilight
        // cumulus field bright peach. It lights the volume only as the
        // twilight fades (sun -4 .. -12 deg).
        let moon_keys = terms.moon_key > 0.0 && f.key_dir == terms.moon.dir;
        // (`--smooth-time`: by the moon's weight in the key, which blends instead of switching.)
        let moon_weight = if smooth { terms.moon_weight } else if moon_keys { 1.0 } else { 0.0 };
        let moon_fade = if smooth {
            1.0 + (eo_look::math::smoothstep(-4.0, -12.0, alt) - 1.0) * moon_weight
        } else if moon_keys {
            eo_look::math::smoothstep(-4.0, -12.0, alt)
        } else {
            1.0
        };
        // (`--smooth-time`: the clouds hand over to the moon only once the Earth's
        // shadow has risen over them, `CLOUD_MOON_HANDOVER_DEG`; sky_clouds.wgsl `cl_sun`.)
        let cloud_moon = moon_weight * (1.0 - eo_look::math::smoothstep(CLOUD_MOON_HANDOVER_DEG[1], CLOUD_MOON_HANDOVER_DEG[0], alt));
        let vkey = {
            let l = eo_look::math::luminance(f.key);
            f.key.map(|v| (v + (l - v) * neutral) * moon_fade)
        };
        // a cloud 1-2 km up still sees the sun for ~1-1.5 deg after it has
        // set for the ground, through the longest, reddest path: the rig's key
        // (the ground's) is gone by then, and the clouds over a setting sun went
        // black-brown. The volume takes at least a deep orange key from the sun
        // at +4 deg down to -2 deg.
        let vkey = {
            let k = eo_look::math::smoothstep(-2.0, 0.5, alt) * (1.0 - eo_look::math::smoothstep(1.5, 4.0, alt)) * (1.0 - ovc);
            [0, 1, 2].map(|i| vkey[i].max(SUNSET_CLOUD_KEY[i] * k))
        };
        // `--smooth-time`: the volume's light as the sun's part (its key, at least
        // the orange above) from the sun's key direction, plus the moon's part
        // (as above, from -4 deg) from the moon, the direction turning by their
        // shares (`beam.yzw`, sky_volume.wgsl). Without it the volume took the
        // surfaces' key direction, which swings to the moon at the ground's
        // takeover while the light is still the sunset's: a step in the haze.
        let (vkey, vol_dir) = if smooth {
            let neutralise = |c: [f64; 3]| {
                let l = eo_look::math::luminance(c);
                c.map(|v| v + (l - v) * neutral)
            };
            let moon_rgb = eo_sky::moon::COLOR.map(|v| v * terms.moon_intensity);
            let sun_rgb = [0, 1, 2].map(|i| (f.key[i] - moon_rgb[i]).max(0.0)); // (apply_with's key: the sun's share plus the moon)
            let k = eo_look::math::smoothstep(-2.0, 0.5, alt) * (1.0 - eo_look::math::smoothstep(1.5, 4.0, alt)) * (1.0 - ovc);
            let vsun = { let n = neutralise(sun_rgb); [0, 1, 2].map(|i| n[i].max(SUNSET_CLOUD_KEY[i] * k)) };
            let vmoon = neutralise(moon_rgb).map(|v| v * eo_look::math::smoothstep(-4.0, -12.0, alt));
            let (ls, lm) = (eo_look::math::luminance(vsun), eo_look::math::luminance(vmoon));
            let share = if ls + lm > 0.0 { lm / (ls + lm) } else { 0.0 };
            ([0, 1, 2].map(|i| vsun[i] + vmoon[i]), eo_look::blend::slerp_dir(eo_look::rig::key_direction(f.hour), terms.moon.dir, share))
        } else {
            (vkey, f.key_dir)
        };
        // The sky's light on the clouds: Preetham's irradiance is a deep blue
        // (B/R 5.8 at noon); skylight on a cloud is B/R ~1.5-2: half-way to grey.
        let amb_top = {
            let l = eo_look::math::luminance(amb_top);
            amb_top.map(|v| v + (l - v) * 0.5)
        };
        // Under the deck: mostly the sky (the base of a cumulus is blue-grey,
        // not the brown of the street multiplied in), a little ground bounce,
        // and at night the city's glow, about twice the skyglow at the horizon
        // (a low deck over a lit city is brighter than the clear sky between).
        let glow_rgb = eo_look::math::luminance(pool).max(1e-6);
        // (the city's glow on the bases is the shader's, by position: sky_volume `vol_extra_amb`)
        let _ = glow_rgb;
        let amb_base = [0, 1, 2].map(|i| gnd[i] * 0.3 + amb_top[i] * 0.55 + glow * night_sky * 2.5 * pool[i]);
        // the twilight sky's light toward the set sun on the clouds (the
        // afterglow arch at the horizon in the sun's azimuth, eo-look `SkyExt`).
        let twi = {
            let s = [m.sun.x, m.sun.y, m.sun.z];
            let h = (s[0] * s[0] + s[2] * s[2]).sqrt().max(1e-6);
            eo_look::sky::afterglow_arch([s[0] / h, 0.02, s[2] / h], s, m.ext.afterglow)
        };
        // (`--photo-finish`) San Francisco's measured air (eo-sky `photo`): the tables'
        // aerosol (its density here, its absorption and scale height in the medium below),
        // the aerial perspective's extinction (`atmo3.y` below); the lens's bloom (eo-look `tone`).
        let photo = s.photo > 0;
        let atmo_haze = if photo { eo_sky::photo::lut_density(w.profile.haze) as f32 } else { (ATMO_HAZE * (1.0 + 2.0 * w.profile.haze)) as f32 };
        // the medium the tables integrate: the clear coastal air (eo-look `atmosphere`) with the
        // physical daylight, else the standard aerosol x ATMO_HAZE as before; both x the weather's haze.
        // With the physical daylight the medium moves from the old one to the coastal air by
        // the daylight's weight (the sun up: all of it; the twilight and the night keep the
        // tables they were tuned on). The haze density folds into the aerosol's coefficients.
        let legacy = eo_look::atmosphere::Atmosphere::legacy();
        // (`--photo-finish`) the measured air's aerosol: its absorption per unit density and
        // its scale height (eo-sky `photo::LUT_MIE_ABSORB_PHOTO_PER_KM`, `LUT_AEROSOL_SCALE_KM`).
        let legacy = if photo { eo_look::atmosphere::Atmosphere { aerosol_abs: eo_sky::photo::LUT_MIE_ABSORB_PHOTO_PER_KM, aerosol_h_km: eo_sky::photo::LUT_AEROSOL_SCALE_KM, ..legacy } } else { legacy };
        let legacy = eo_look::atmosphere::Atmosphere { aerosol_scat: legacy.aerosol_scat * atmo_haze as f64, aerosol_abs: legacy.aerosol_abs * atmo_haze as f64, ..legacy };
        let atm = match daylight.filter(|_| o.phys_sky) {
            Some(d) => {
                let c = eo_look::atmosphere::Atmosphere::coastal_clear();
                let dens = eo_sky::frame::daylight_density(w);
                let c = eo_look::atmosphere::Atmosphere { aerosol_scat: c.aerosol_scat * dens, aerosol_abs: c.aerosol_abs * dens, ..c };
                let w_air = if o.spectral_sky {
                    d.weight.clamp(0.0, 1.0).max(eo_look::math::smoothstep(-10.0, -6.0, m.sun.altitude_deg))
                } else {
                    d.weight.clamp(0.0, 1.0)
                };
                eo_look::atmosphere::Atmosphere::lerp(&legacy, &c, w_air)
            }
            None if o.spectral_sky && o.phys_sky && m.sun.altitude_deg > -10.0 => {
                let c = eo_look::atmosphere::Atmosphere::coastal_clear();
                let dens = eo_sky::frame::daylight_density(w);
                let c = eo_look::atmosphere::Atmosphere { aerosol_scat: c.aerosol_scat * dens, aerosol_abs: c.aerosol_abs * dens, ..c };
                let w_air = eo_look::math::smoothstep(-10.0, -6.0, m.sun.altitude_deg);
                eo_look::atmosphere::Atmosphere::lerp(&legacy, &c, w_air)
            }
            None => legacy,
        };
        let atmo_m = [atm.aerosol_scat as f32, atm.aerosol_abs as f32, atm.aerosol_h_km as f32, if o.ap_lut { 1.0 } else { 0.0 }];
        let atmo_s = [atm.aerosol_spectral[0] as f32, atm.aerosol_spectral[1] as f32, atm.aerosol_spectral[2] as f32, AP_REACH_KM];
        let atmo_r = [atm.rayleigh[0] as f32, atm.rayleigh[1] as f32, atm.rayleigh[2] as f32, atm.rayleigh_h_km as f32];
        let atmo_o = [atm.ozone[0] as f32, atm.ozone[1] as f32, atm.ozone[2] as f32, 0.0];
        // the transmittance and multiple-scattering tables are rebuilt when any of the medium moves;
        // the sky-view and aerial-perspective tables also depend on sun direction and r0 = AT_R + max(eye.y, 1.0) * 0.001.
        // (`--sky-ground-light`) the albedo of the ground whose reflected sunlight the
        // multiple-scattering table takes: the daylight's own tables' (eo-look
        // `Tables::with_ground`, the region's), so the sky drawn and the sky that lights the city agree.
        let atmo_g = match daylight.filter(|_| o.phys_sky && o.sky_ground_light) {
            Some(d) => { let g = d.ground_light(); [g[0] as f32, g[1] as f32, g[2] as f32, 1.0] }
            None => [0.0; 4],
        };
        // (`--sky-fit`, eo-look `features::sky_fit`) w's bit 2: the clear sky's distribution held
        // inside the CIE clear skies (sky_atmo_luts.wgsl `at_fit_on`), with the physical daylight
        // whose own tables take the same fit (eo-look `Tables::fit`).
        // w's fraction carries the fit's level (`Tables::fit_norm`, the dome's horizontal
        // illuminance kept) as 0.2 x (level - 0.5), under 0.25 so `u32(w + 0.5)` still reads the bits.
        let atmo_g = if daylight.is_some() && o.phys_sky && eo_look::features::sky_fit() {
            let ground = if atmo_g[3] > 0.5 { [atmo_g[0] as f64, atmo_g[1] as f64, atmo_g[2] as f64] } else { [0.0; 3] };
            let sun = [m.sun.x as f64, m.sun.y as f64, m.sun.z as f64];
            let level = sky_fit_level(&atm, ground, sun, cam.eye.y.max(1.0) as f64);
            [atmo_g[0], atmo_g[1], atmo_g[2], atmo_g[3] + 2.0 + sky_fit_level_code(level)]
        } else {
            atmo_g
        };
        // (`--overcast-measured`, eo-look `features::overcast_measured`) w's bit 4: the resolve
        // leaves a dry overcast sky at the luminance the deck and the meter give it
        // (sky_resolve.wgsl `rs_overcast_measured`, no display lift of the sky pixels).
        let atmo_g = if eo_look::features::overcast_measured() {
            overcast_measured_report(f.model.sun.altitude_deg, terms.weather.profile.overcast, terms.weather.profile.beam, terms.weather.wetness);
            [atmo_g[0], atmo_g[1], atmo_g[2], atmo_g[3] + 4.0]
        } else {
            atmo_g
        };
        // (`--deck-law`, eo-look `features::deck_law`) w's bit 8: a dry continuous deck seen from
        // under it is drawn from its optical depth under the CIE overcast law (sky_volume.wgsl
        // `vol_deck_law_on`), at the zenith luminance the ground's sky light (`amb_top`) gives.
        let atmo_g = if eo_look::features::deck_law() {
            deck_law_report(m.sun.altitude_deg, w.profile.overcast, w.wetness, amb_top, o.volumetric_clouds);
            [atmo_g[0], atmo_g[1], atmo_g[2], atmo_g[3] + 8.0]
        } else {
            atmo_g
        };
        // (`--spectral-air`, eo-look `features::spectral_air`) w's bit 16: the clear air's aerial
        // perspective per colour channel (sky_volume.wgsl `vol_spectral_air_on`, sky_resolve.wgsl
        // `rs_spectral_air_on`, landmarks_wire.wgsl `lm_spectral_air_on`): Koschmieder in each
        // channel with the tables' Rayleigh and the aerosol's Angstrom law (`atmo_r`, `atmo_s`).
        let atmo_g = if eo_look::features::spectral_air() {
            spectral_air_report(&atm, m.sun.altitude_deg, cam.eye.y as f64);
            [atmo_g[0], atmo_g[1], atmo_g[2], atmo_g[3] + 16.0]
        } else {
            atmo_g
        };
        // (`--spectral-sky`) w's bit 32: 12-band spectral LUTs + curved-horizon + twilight optics.
        let atmo_g = if o.spectral_sky && o.atmosphere {
            [atmo_g[0], atmo_g[1], atmo_g[2], atmo_g[3] + 32.0]
        } else {
            atmo_g
        };
        // (`--fog-sea`, `--dusk-clouds`, fog_sea.rs) w's bits 64 and 128
        let fog_bits = if crate::natural_sky::fog_sea() >= 0.5 { 64.0 } else { 0.0 } + if crate::natural_sky::dusk_clouds() >= 0.5 { 128.0 } else { 0.0 };
        let atmo_g = [atmo_g[0], atmo_g[1], atmo_g[2], atmo_g[3] + fog_bits + crate::edge_history::bit() + crate::history_sharp::bit() + crate::carried_history::bit() + crate::lamp_air::code(w.profile.vis_far) + crate::cloud_form::bit()];
        let spec_veil_key = if o.atmosphere && w.profile.vis_far < eo_sky::weather::CLEAR.vis_far * 0.97 && w.kind != eo_sky::Kind::Marine { 2.0 } else { 0.0 };
        crate::far_sun_shade::pump(queue, &self.clusters, [m.sun.x as f64, m.sun.y as f64, m.sun.z as f64]);
        let natural = crate::natural_sky::uniform(m.sun.y as f64);
        // (the twilight share keys the tables with the medium: they read it)
        s.atmo_medium = [[atmo_m[0], atmo_m[1], atmo_m[2], (if o.cloud_sculpt { 1.0 } else { 0.0 }) + spec_veil_key + natural[0] * 0.25 + natural[2] * 0.001953125 + natural[3] * 0.00006103515625 + crate::natural_sky::lamps()[1] * 0.000030517578125 + crate::natural_sky::lamps()[2] * 0.0000152587890625], atmo_s, atmo_r, atmo_o, atmo_g];
        let atmo_r0 = 6360.0_f32 + cam.eye.y.max(1.0) * 0.001_f32;
        s.atmo_view_key = Some((s.atmo_medium, [(m.sun.x as f32).to_bits(), (m.sun.y as f32).to_bits(), (m.sun.z as f32).to_bits()], atmo_r0.to_bits()));
        // (`--haze-medium`) how much the cinematic haze is the tables' medium: the physical
        // daylight's weight (the medium's own blend from the night's tables), 0 without it.
        let haze_day = if o.haze_medium { daylight.filter(|_| o.phys_sky).map_or(0.0, |d| d.weight.clamp(0.0, 1.0) as f32) } else { 0.0 };
        let atmo4 = match daylight.filter(|_| o.phys_sky) {
            Some(d) => [d.sun_toa[0] as f32, d.sun_toa[1] as f32, d.sun_toa[2] as f32, d.weight as f32],
            None => [0.0; 4],
        };
        let fwd = cam.forward();
        let right = cam.right();
        let up = right.cross(fwd);
        let haze_sigma = if o.shafts { (3.912 / 30000.0) * (1.0 + 8.0 * w.profile.haze) } else { 0.0 };
        let is_snow = w.kind == eo_sky::Kind::Snow;
        let rate = w.rain_mm_h;
        let fall = if is_snow { 1.35 } else { (3.5 + 1.9 * (1.0 + rate).ln()).clamp(3.5, 9.5) };
        let live_near = if is_snow { 0.86 } else { 0.1 + 0.9 * (rate / 25.0).sqrt() };
        let live_far = if is_snow { 0.72 } else { ((rate - 1.5) / 18.0).clamp(0.0, 1.0) };
        // (`--look cinematic`, stage L1) the look's bloom (eo-look `cinematic::grade`): a lower,
        // softer threshold, a higher ceiling, the levels' weights summing to the share the
        // cinematic post pass takes off each pixel (energy kept); over the photo finish's too
        // (one bloom).
        let cine = o.cinematic;
        let threshold = if cine { eo_look::cinematic::grade::CINE_BLOOM_THRESHOLD_X / exposure.max(1e-3) } else if photo { eo_look::tone::PHOTO_BLOOM_THRESHOLD_X / exposure.max(1e-3) } else { 2.101 / exposure.max(1e-3) };
        // The fitted source camera has no glare compositor. Its response is
        // calibrated independently of the city's exterior lens.
        let lens_weight = if !regional && source_lens {
            s.interior_meter.as_ref().map_or(0., |m| m.ground_floor_lens(cam.eye))
        } else { 0. };
        let porch_lens = s.exterior_camera.as_ref().filter(|_| !regional).map_or(0., |c| c.porch_lens(cam.eye));
        let glare = if o.bloom { 1. - lens_weight.max(porch_lens) } else { 0. };
        s.frame_bloom = glare > 0.;
        let (strength, radius) = (0.26, 0.22);
        let mw = if cine { eo_look::cinematic::grade::bloom_weights().map(|v| v as f32) } else if photo { eo_look::tone::PHOTO_BLOOM_WEIGHTS.map(|v| v as f32) } else { [1.0, 0.8, 0.6, 0.4, 0.2].map(|fv: f64| ((fv + (1.2 - fv - fv) * radius) * strength) as f32) };
        // LIGHT-LEDGER(lamp-night-scale): the emitters' units per lux is the night rig's,
        // about 800 x the daylight's (eo-sky `night::lamp_units_per_lux` against
        // `photometry::lux_per_unit`); `--one-lux-scale` takes the daylight's while the sun is up.
        let lamp_k = if eo_look::light_truth::light_truth().one_lux_scale {
            eo_sky::night_photometry::emitter_units_per_lux(terms.lamp_units_per_lux, terms.lamps_on)
        } else {
            terms.lamp_units_per_lux
        };
        let lamps_on = if o.lights { terms.lamps_on } else { 0.0 };
        s.lamp_faces = lamp_face_gain(lamp_k, lamps_on, terms.nightness);
        // (`--shop-light`, `--neon-lights`) the shop windows' and glowing neon signs' lights, once
        // placed: lit with the rooms behind kit glass (rooms.rs `drive`'s dusk), at the lamps' units per candela.
        // (`--supermarket`) the market's practicals are gathered with or without `--shop-light`.
        let shop_n = s.shops.as_ref().filter(|_| (o.shop_light > 0 || o.neon_lights || s.room_lights.has_interior() || s.room_lights.has_garage()) && o.lights).map(|(_, n)| *n).unwrap_or(0);
        let shop_k = if shop_n > 0 && (o.shop_light > 0 || o.neon_lights) { lamp_k * crate::rooms::drive_ramp(f.model.sun.altitude_deg, f.hour, crate::rooms::dusk_ramp()).0[0] as f64 } else { 0.0 };
        let shop_bits = if shop_n > 0 && o.shop_light > 0 { crate::shop_lights::SKY_SHOPS | if o.shop_light >= 2 { crate::shop_lights::SKY_SHOPS_FAR } else { 0 } } else { 0 };
        // (`--supermarket`, `--interior-volumes`, `--gas-station`) interior practicals (`interior_k`), lit day and
        // night: by day at an indoor commercial level that holds against daylight exposure, by night at the lamps'
        // scale; inside a fixed-exposure underground station (`s.station`), stay calibrated to `STATION_EXPOSURE`
        // day and night. Exterior dusk-to-dawn photocell practicals (`interior_night_k`: 0 in full sun, smooth
        // dusk/night ramp via `terms.lamps_on`).
        let eff_beam = if o.deck_sun {
            eo_sky::night::deck_mean_beam(&terms.weather, f.model.sun.altitude_deg)
        } else {
            eo_sky::night::mean_beam(&terms.weather)
        };
        let gather_interior = shop_n > 0 && s.room_lights.has_interior();
        let (indoor_units, night_units) = if gather_interior || (self.source_lighting && o.lights) {
            let day_g = eo_sky::night::key_on_ground(f) * eff_beam + eo_sky::night::ground_fill(f, eo_sky::night::SIDEWALK_ENV);
            let day_k = 0.022 * (0.45 + 0.55 * day_g).max(0.75);
            let night_k = lamp_k * 0.48;
            let st_w = station.as_ref().map_or(0.0, |z| z.weight(cam.eye) as f64);
            let nt = terms.lamps_on.clamp(0.0, 1.0);
            let base_k = day_k * (1.0 - nt) + night_k * nt;
            let st_k = 0.028;
            (base_k * (1.0 - st_w) + st_k * st_w, night_k * nt)
        } else {
            (0.0, 0.0)
        };
        // A dedicated ray light does not by itself activate a raster gather.
        let (interior_k, interior_night_k) = if gather_interior { (indoor_units, night_units) } else { (0., 0.) };
        let veh = if o.lights { terms.vehicle_lamps } else { 0.0 };
        let moon = terms.moon;
        let volume_ok = depth_ok && o.needs_volume() && !s.ug_frame.no_sky_portal;
        // stage A8 (`--tunnels`): the bores' interior irradiance (0 without bores or lights).
        let bore_units = if s.tunnel_lamps && o.lights && crate::structures::bore_lamps_enabled() { crate::structures::bore_interior_units(f, terms) } else { 0.0 };
        s.light_probe = [terms.exposure_target, bore_open_loop.map_or(1., |(_, zone, _, _)| zone), bore_units];
        s.cpu_meter_read = meter_had_reading;
        let lamp_end = self.lamp_count.load(Ordering::Relaxed);
        let editor_count = self.editor_count.load(Ordering::Relaxed);
        // The editor owns its on/off state. Convert candela for the current sky
        // even when the streets are dark or use the legacy night calibration.
        let editor_scale = if o.lights && editor_count > 0 {
            eo_sky::night_photometry::emitter_units_per_lux(terms.lamp_units_per_lux, terms.lamps_on) as f32
        } else {
            0.0
        };
        // (lighting, `--lit-fog`) any local light lit this frame.
        s.lights_live = lamps_on > 0.0 || editor_scale > 0.0 || veh > 0.0 || bore_units > 0.0 || (o.neon_lights && shop_k > 0.0);
        s.sprites_live = lamps_on > 0.0 || bore_units > 0.0;
        s.shops_live = shop_k > 0.0 || interior_k > 0.0 || (shop_n > 0 && s.room_lights.has_garage());
        let interiors_only = !s.lights_live && shop_n > 0;
        if let Some(index) = &mut s.room_lights.shadows {
            index.live = interiors_only && index.visible(cam, interior_k as f32, interior_night_k as f32);
        }
        s.rain_live = rate > 0.0;
        s.sun_shafts_live = f.model.sun.altitude_deg > -4.0;
        // Trigger a full `cl_shadow` refresh when sun/key direction shifts past ~0.35 deg
        // (`--smooth-time` or `[`/`]` time scrubbing) so 3/4 of shadow texels never lag behind,
        // and a full `cl_refl` refresh when sun moves past ~1.5 deg or weather/time cuts.
        let key_d = [f.key_dir[0] as f32, f.key_dir[1] as f32, f.key_dir[2] as f32];
        let sun_d = [m.sun.x as f32, m.sun.y as f32, m.sun.z as f32];
        let shadow_moved = s.prev_shadow_sun.is_none_or(|p| p[0] * key_d[0] + p[1] * key_d[1] + p[2] * key_d[2] < 0.999_981);
        if cut || shadow_moved {
            s.shadow_full_refresh = true;
            s.prev_shadow_sun = Some(key_d);
        }
        let refl_moved = s.prev_refl_sun.is_none_or(|p| p[0] * sun_d[0] + p[1] * sun_d[1] + p[2] * sun_d[2] < 0.999_66);
        if cut || refl_moved {
            s.refl_full_refresh = true;
            s.prev_refl_sun = Some(sun_d);
        }
        if o.cloud_sculpt && o.volumetric_clouds {
            let rad_origin = [((cam.eye.x / 2000.0 + 0.5).floor()) * 2000.0, ((cam.eye.z / 2000.0 + 0.5).floor()) * 2000.0];
            let rad_moved = s.prev_rad_origin != Some(rad_origin)
                || s.prev_rad_sun.is_none_or(|p| p[0] * sun_d[0] + p[1] * sun_d[1] + p[2] * sun_d[2] < 0.999_85);
            if cut || rad_moved {
                s.rad_full_refresh = true;
                s.prev_rad_origin = Some(rad_origin);
                s.prev_rad_sun = Some(sun_d);
            }
        } else {
            s.prev_rad_origin = None;
            s.prev_rad_sun = None;
        }
        let (eff_wetness, eff_puddle) = surface_water(&o, w, world_s - s.rain_start_s);
        let damp_on = match o.wet_override {
            Some(v) => {
                let v = v.clamp(0.0, 1.0);
                v > 0.01 && v < 0.75 && rate <= 0.0
            }
            None => w.kind == eo_sky::Kind::Damp,
        };
        // (`--night-sky`) the city's glow from the street lamp inventory (eo-sky night_sky.rs): its
        // centre and spread, and the zenith over the centre in the lamps' units (the lamps' colour,
        // the city's ground albedo, the frame's medium), x the glow's night ramp and weather.
        let ns_on = crate::look::shader_features().night_sky;
        let (glow_c, glow_l) = match s.city_glow.filter(|_| !regional && ns_on) {
            Some(c) => {
                let z = c.zenith(pool, eo_look::atmosphere::URBAN_GROUND_ALBEDO, &eo_sky::night_sky::Medium::from_atmosphere(&atm));
                let k = lamp_k * ns_glow;
                ([c.centre[0] as f32, c.centre[1] as f32, c.rms_radius_m as f32, 1.0], [(z[0] * k) as f32, (z[1] * k) as f32, (z[2] * k) as f32, 0.0])
            }
            None => ([0.0; 4], [0.0; 4]),
        };
        let drs = if self.drs_compiled && o.drs_target_fps > 0.0 {
            let cur = if s.cur_render_size.0 > 0 && s.cur_render_size.1 > 0 {
                (s.cur_render_size.0.min(out_size.0).max(1), s.cur_render_size.1.min(out_size.1).max(1))
            } else {
                out_size
            };
            let prev = if cut || !s.history_valid || s.prev_render_size.0 == 0 || s.prev_render_size.1 == 0 {
                cur
            } else {
                (s.prev_render_size.0.min(out_size.0).max(1), s.prev_render_size.1.min(out_size.1).max(1))
            };
            [cur.0 as f32, cur.1 as f32, prev.0 as f32, prev.1 as f32]
        } else {
            [0.0; 4]
        };
        let mut u = SkyUniform {
            vp: vp.to_cols_array_2d(),
            prev_vp: prev_vp.to_cols_array_2d(),
            eye: [cam.eye.x, cam.eye.y, cam.eye.z, (world_s % 86400.0) as f32],
            prev_eye: prev_eye.extend(o.cumulus_weight(cam.eye)).to_array(),
            jitter: [s.jitter[0], s.jitter[1], s.prev_jitter[0], s.prev_jitter[1]],
            taa: [if o.taa && depth_ok { if s.clock.1 > 0 { 2.0 } else { 1.0 } } else { 0.0 }, if s.history_valid && !cut { s.hist_n.max(1) as f32 } else { 0.0 }, 0.1, dt.max(1e-4) as f32],
            res: [out_size.0 as f32, out_size.1 as f32, 1.0 / out_size.0.max(1) as f32, 1.0 / out_size.1.max(1) as f32],
            cloud0: [decks.low_base_m as f32, decks.low_top_m as f32, if o.clouds { decks.coverage as f32 } else { 0.0 }, decks.low_opacity as f32],
            cloud1: [decks.extinction as f32, decks.high_alt_m as f32, decks.high_opacity as f32, decks.beam as f32],
            cloud2: [low[0] as f32, low[1] as f32, high[0] as f32, high[1] as f32],
            cloud3: [
                if o.fog { decks.marine_sigma as f32 } else { 0.0 },
                decks.marine_top_m as f32,
                decks.marine_swing_m as f32,
                // Offshore, a bank stands over the Pacific in clear weather too.
                if o.fog { (eo_sky::weather::MARINE_FOG_SIGMA * 0.8) as f32 } else { 0.0 },
            ],
            cloud4: [marine[0] as f32, marine[1] as f32, haze_sigma as f32, 400.0],
            sun_rad: v4(vkey, if smooth { cloud_moon } else if terms.moon_key > 0.0 && f.key_dir == moon.dir { 1.0 } else { 0.0 }),
            amb_top: v4(amb_top, glow),
            amb_base: v4(amb_base, o.cloud_steps() as f64),
            wet: [if o.wet { eff_wetness as f32 } else { 0.0 }, eff_puddle as f32, if o.rain || o.wet { rate as f32 } else { 0.0 }, (world_s % 3600.0) as f32],
            rain: [live_near as f32, live_far as f32, fall as f32, if is_snow { -0.3 } else { 0.3 * crate::lit_rain::strength() }], // negative w signals explicit `--weather snow` without colliding with `flags.x` bits
            wind: {
                // what runs on the clock takes the sustained wind (`clock_wind`)
                let (wind, gust) = clock_wind(&o, w);
                [wind[0] as f32, wind[1] as f32, gust as f32, w.flash as f32]
            },
            lights: [if o.lights { FRAME_LIGHT_CAP } else { 0 }, CLUSTERS[0], CLUSTERS[1], CLUSTERS[2]],
            cluster: [CLUSTER_NEAR_M, CLUSTER_FAR_M, (0.5 * cam.fov_y_deg.to_radians()).tan(), cam.aspect],
            cam_fwd: fwd.extend(if o.god_rays && o.shafts { 1.0 } else { 0.0 }).to_array(),
            cam_right: right.extend(if !o.marine_fog { 0.0 } else if w.kind == eo_sky::Kind::Marine { 2.0 } else { 1.0 }).to_array(),
            cam_up: up.extend(porch_lens).to_array(),
            night: [lamps_on as f32, terms.dusk as f32, terms.nightness as f32, veh as f32],
            moon: v4(
                moon.dir,
                if o.moon_stars {
                    if o.spectral_sky {
                        eo_sky::moon::FULL_RADIANCE
                            * eo_sky::moon::disc_factor(moon.phase_angle_deg)
                            * eo_look::math::smoothstep(-1.1, -0.2, moon.altitude_deg)
                    } else {
                        terms.moon_disc
                    }
                } else {
                    0.0
                },
            ),
            // (`--night-sky`) x the scale at which a star's drawn core carries its own flux
            stars: [if o.moon_stars { if ns_on { (terms.star_level * eo_sky::night_sky::star_flux_scale(lamp_k)) as f32 } else { terms.star_level as f32 } } else { 0.0 }, (f.hour * 15.041 * std::f64::consts::PI / 180.0) as f32, moon.illuminated as f32, if moon.waxing { 1.0 } else { 0.0 }],
            // (`--look cinematic`: z the lamp glare's angle, rad; the default's z 1 is read by nothing)
            // w: the bloom's share (0 off; under 1 where the house's source lens takes the view)
            bloom: [threshold as f32, if cine { eo_look::cinematic::grade::CINE_BLOOM_KNEE as f32 } else if photo { eo_look::tone::PHOTO_BLOOM_KNEE as f32 } else { 0.55 }, if cine { eo_look::cinematic::grade::CINE_GLARE_ANGLE_DEG.to_radians() as f32 } else { 1.0 }, glare],
            // (the levels' weights reach the pyramid through `bloom_levels`; no shader reads these.
            // `--look cinematic`: the lamp glare's share, longest ray (px of this frame), the EV it
            // starts at and, negative (the look's mark), its EV range: sky_fx.wgsl `fx_glare`.)
            bloom_w: if cine { glare_params(out_size.1) } else { [mw[0], mw[1], mw[2], mw[3]] },
            bloom_w2: [mw[4], if cine { eo_look::cinematic::grade::CINE_BLOOM_CEILING as f32 } else if photo { eo_look::tone::PHOTO_BLOOM_CEILING as f32 } else { 4.0 }, lamp_k as f32, w.profile.lamp_haze as f32],
            flags: [o.bits() | shop_bits | if damp_on { SKY_DAMP_BIT } else { 0 }, s.frame, (o.ssr && s.history_valid && !cut) as u32, volume_ok as u32],
            // yzw: `--smooth-time`'s light direction for the volume (0 without it).
            beam: if smooth { [eff_beam as f32, vol_dir[0] as f32, vol_dir[1] as f32, vol_dir[2] as f32] } else { [eff_beam as f32, 0.0, 0.0, 0.0] },
            twi: v4(twi, bore_units),
            atmo: [m.sun.x as f32, m.sun.y as f32, m.sun.z as f32, ATMO_SKY_SCALE as f32],
            atmo2: [
                if o.atmosphere { 1.0 } else { 0.0 },
                // under a deck the weather's own (CIE overcast) dome
                (eo_look::math::smoothstep(-16.0, -9.0, m.sun.altitude_deg) * (1.0 - 0.9 * w.profile.overcast.clamp(0.0, 1.0))) as f32,
                atmo_haze,
                ATMO_CLOUD_SUN as f32,
            ],
            sun_glint: if smooth { sun_glint_smooth(f.hour, eff_beam) } else { sun_glint(f.hour, eff_beam) },
            atmo3: {
                // the weather's visibility over clear air's: the range fog reached 95 % at `aerial.far`
                let far = f.aerial.far.max(100.0);
                let far_clear = far * eo_sky::weather::CLEAR.vis_far / w.profile.vis_far.max(1e-3);
                // the weather's own veil is drawn here with the atmosphere on (look.rs
                // pushes the range fog out): surfaces fade to the sky the volume draws behind
                // them, not to `look.fog_color` (lighter and bluer than the grey fog bank and
                // rain veil, so the far hills stood out of the fog in front of them).
                let mut ap = if photo { eo_sky::photo::ap_extinction_per_m(w.profile.haze) as f32 } else { (AP_HAZE_PER_KM * 0.001 * (1.0 + 2.0 * w.profile.haze)) as f32 };
                let veil_on = o.atmosphere && far < far_clear * 0.97 && w.kind != eo_sky::Kind::Marine;
                if o.aaa_aerial && !veil_on {
                    // Clear coastal SF median air (IMPROVE Point Reyes ~80 km visual range vs 50 km p80):
                    // preserves crisp atmospheric depth layering across 1-4 km skyline while keeping
                    // weather fog/rain veils (`veil_on`) and distant horizon fades seamless.
                    ap *= 0.58;
                }
                if haze_day > 0.0 {
                    // (`--haze-medium`) the tables' own aerosol at the ground (scattering and
                    // absorption, 1/km at 550 nm, the weather's haze folded in), by the physical
                    // daylight's weight as the tables' medium itself: the haze the sky's horizon
                    // is drawn with, so a far hill fades to that sky. The night keeps its haze.
                    ap += (((atm.aerosol_scat + atm.aerosol_abs) * 1e-3) as f32 - ap) * haze_day;
                }
                [if veil_on { 1.0 } else { 0.0 }, ap, f.aerial.near as f32, far as f32]
            },
            atmo4,
            atmo_m,
            atmo_s,
            atmo_r,
            // w (`--haze-medium`): the tables' aerosol scale height (m) for the cinematic haze's
            // height law (sky_volume.wgsl `vol_cine_haze_h`); 0 keeps its own 600 m law.
            atmo_o: [atmo_o[0], atmo_o[1], atmo_o[2], if haze_day > 0.0 { (600.0 + (atm.aerosol_h_km * 1000.0 - 600.0) * haze_day as f64) as f32 } else { 0.0 }],
            natural,
            lamp_wb: crate::natural_sky::lamp_gains(),
            extra: crate::natural_sky::extra(),
            extra2: {
                let mut b = crate::natural_sky::extra2(m.sun.y as f64);
                // (`--fog-sea`) inside a fog there is no low sun's warm light to balance away:
                // the preset turned everything under the fog blue beside its grey sky
                if w.kind == eo_sky::Kind::Fog && (cam.eye.y as f64) < decks.marine_top_m {
                    b[3] *= 1.0 - crate::natural_sky::fog_sea();
                }
                b
            },
            more: crate::natural_sky::more(),
            more2: crate::natural_sky::more2(m.sun.y),
            lamps: crate::natural_sky::lamps(),
            fog2: crate::natural_sky::fog2(f.hour, [cam.eye.x as f64, cam.eye.y as f64, cam.eye.z as f64]),
            atmo_g,
            cirrus: {
                let c = decks.cirrus();
                // (`--cloud-fringe`, `--cloud-sculpt`, `--ground-light`) z encodes
                // (volumetric_clouds, cloud_fringe, cloud_sculpt) and w encodes
                // (weather_fx, ground_light), preserving `> 0.5` for `sky_vol_clouds_on`:
                // 0/1/-1/2 when cloud_sculpt is off, 3/4 when cloud_sculpt is on.
                let z_flag = match (o.volumetric_clouds, o.cloud_fringe, o.cloud_sculpt) {
                    (false, false, _) => 0.0,
                    (false, true, _) => -1.0,
                    (true, false, false) => 1.0,
                    (true, true, false) => 2.0,
                    (true, false, true) => 3.0,
                    (true, true, true) => 4.0,
                };
                let w_flag = match (o.weather_fx, o.ground_light) {
                    (false, false) => 0.0,
                    (true, false) => 1.0,
                    (false, true) => -1.0,
                    (true, true) => 2.0,
                };
                // The fractional part stays below all half-integer switch thresholds.
                // cs_macro_sdf recovers the weight as the clear sky fades into weather.
                [c.alt_m as f32, c.opacity as f32, z_flag + 0.25 * lab_weight, w_flag]
            },
            // (`--far-street-light`) the far streets' lamp light: rgb the lamps' colour (unit
            // luminance; SF's LED under the lighting's `led`) x units per lux x lamps on, w on.
            // (`--deck-sun`) w encodes both `on` (`> 0.0` in `look_light.wgsl`) and `o.deck_sun`
            // (`< -0.5 || > 1.5` in `sky_light_core.wgsl`): 0/1 when off, -1/2 when on.
            spare: lamp_map_spare(lamp_k, lamps_on, s.led, o.deck_sun),
            glow_c,
            glow_l,
            drs,
        };
        // (`lights_out`) the sun, the moon, the sky's light and the far lamps' map at zero
        if crate::true_sources::lights_out() {
            for v in [&mut u.sun_rad, &mut u.amb_top, &mut u.amb_base, &mut u.twi, &mut u.spare] {
                v[..3].fill(0.0);
            }
            u.spare[3] = 0.0;
            // the sky's own scale (its tables are per unit sun), the moon, stars and the city's glow
            u.atmo[3] = 0.0;
            u.glow_c = [0.0; 4];
            u.glow_l = [0.0; 4];
            u.amb_top[3] = 0.0;
            for v in [&mut u.moon, &mut u.stars, &mut u.night, &mut u.sun_glint] {
                v[..3].fill(0.0);
            }
        }
        if bore_open_loop.is_some() || s.portal_meter.lift_ev > 0.0 {
            if self.camera_on(&o) && crate::structures::portal_exposure_enabled() {
                s.portal_meter.update(&mut u, bore_open_loop.is_some(), exposure, terms.exposure_target, target, alt);
            } else {
                s.portal_meter = PortalMeter::default();
            }
        }
        s.terms = Some(*terms);
        s.transport = self.source_lighting.then_some(SourceTransport {
            indoor_units_per_cd: indoor_units as f32,
            sun_transmission: transport_beam(u.cloud0[2], o.deck_sun, u.beam[0], alt),
        });
        s.reflection_daylight = [u.atmo4, [u.atmo3[0], u.cloud0[2].max(u.prev_eye[3]), u.atmo2[0], u.atmo2[1]]];
        if crate::true_sources::lights_out() {
            u.sources_out();
        }
        queue.write_buffer(&self.uniform, 0, bytemuck::bytes_of(&u));
        if let Some(columns) = self.far_columns.get() {
            columns.update(queue, [cam.eye.x, cam.eye.y, cam.eye.z]);
        }
        crate::uniform_dump::note("sky", bytemuck::bytes_of(&u));
        s.far_lamps_live = u.far_lamps_live();
        s.bloom_terms = [u.bloom[0], u.bloom[1], u.bloom_w2[1], u.bloom[3]];
        s.cluster_di = (
            [right.x, right.y, right.z, terms.nightness as f32],
            [up.x, up.y, up.z, lamps_on as f32],
            u.cluster,
            [u.lights[1], u.lights[2], u.lights[3], if o.lights { CLUSTER_CAP } else { 0 }],
        );
        // The lights' scales: candela -> irradiance units, on with the lamps.
        let agents = s.agents_bg.count.unwrap_or(0);
        // The props lamps carry the JS practical's intensity in the JS's light
        // units, which are this rig's (only the lamps' clock and the twilight
        // scale, `lamp_k` over the night's units per lux, apply); their pools
        // are set to the RP-8 peak (sky_lights.wgsl `lights_props`).
        let props_k = lamp_k / eo_sky::night::lamp_units_per_lux();
        // Bulk uploads can finish together. Rebuild each affected block
        // once from its live sources before this frame samples the map.
        if let Some(pools) = s.pools.as_mut() {
            pools.flush(|[x, y], [width, height], bits| {
                queue.write_texture(
                    wgpu::TexelCopyTextureInfo {
                        texture: &self.lamp_map, mip_level: 0, origin: wgpu::Origin3d { x, y, z: 0 }, aspect: wgpu::TextureAspect::All,
                    },
                    bytemuck::cast_slice(bits),
                    wgpu::TexelCopyBufferLayout {
                        offset: 0, bytes_per_row: Some(width * self.lamp_map_layout.channels() * 2), rows_per_image: Some(height),
                    },
                    wgpu::Extent3d { width, height, depth_or_array_layers: 1 },
                );
            });
        }
        let tiles_any = s.tiles.iter().any(|w| *w != 0);
        // stage A8 (`--tunnels`): the bores' lamps' pool at the nadir (0 without bores or lights).
        let tunnel_pool = bore_units / crate::structures::TUNNEL_POOL_OVERLAP;
        // Vehicle headlamps turn on in daytime drizzle/rain/fog (`terms.vehicle_lamps > 0`),
        // when one rig irradiance unit is ~12,000 lux (`photometry::lux_per_unit()`), not
        // night's ~1.6 lux calibration (`lamp_k`). Ramp smoothly on a log (EV) scale from
        // daytime physical units/lux to night's `lamp_k` as `terms.lamps_on` rises at dusk
        // so wet-weather daytime headlamps shade physically instead of blasting ~400x too bright.
        // (the headlamps keep their own ramp from the night rig's scale, `--one-lux-scale` or not)
        let veh_night_k = terms.lamp_units_per_lux;
        let day_k = (1.0 / eo_sky::photometry::lux_per_unit()).min(veh_night_k);
        let night_t = terms.lamps_on.clamp(0.0, 1.0);
        let veh_k = if night_t >= 1.0 {
            veh_night_k
        } else if night_t <= 0.0 {
            day_k
        } else {
            day_k.powf(1.0 - night_t) * veh_night_k.powf(night_t)
        };
        let props_flags = (tiles_any as u32) | ((o.neon_lights as u32) << 1) | (((o.shop_light >= 2) as u32) << 2) | ((o.vehicle_signal_lights as u32) << 3) | self.far_lamps_flag()
            // (`--listed-lamps-once`) 32: the lamps made from faces are lit; 64: every interior
            // lamp underground is in the list, so no dark face is without its lamp
            | ((u32::from(crate::lamps_once::value() == 2)) << 5) | ((u32::from(crate::lamps_once::value() >= 1)) << 6)
            // (`--lamps-stay-on-their-storey`) 128
            | (u32::from(crate::storey_lamps::active()) << 7)
            // (`--interior-light`) 256: no beams from the track, low beams dipped to a third in a station
            | (u32::from(crate::room_base::asked() || crate::true_sources::on()) << 8)
            // 512: `lights_out`, for the lamps the shader itself sets (a train below ground)
            | (u32::from(crate::true_sources::lights_out()) << 9)
            // 1024: only what carries lamps gives lamp light (`GpuModel::carries_lamps`)
            | (u32::from(crate::true_sources::lamp_owners()) << 10);
        let tail_streak_k = if o.lamp_streaks {
            let night_tail = lamp_k * veh * lamps_on;
            // (`--photoreal` / `--streetscape-look`) In daytime overcast/drizzle/rain (`u.wet[0] > 0.12`,
            // `veh > 0`), modern LED taillights and brake lamps cast subtle crimson streaks on wet
            // asphalt even while streetlamps remain off (`lamps_on == 0`).
            let sf_now = crate::look::shader_features();
            let day_tail = if (sf_now.photoreal || (sf_now.street & crate::look::STREETSCAPE_LOOK) != 0)
                && u.wet[0] > 0.12
                && veh > 0.0
            {
                day_k * 13.0 * (u.wet[0] as f64).clamp(0.0, 1.0) * veh
            } else {
                0.0
            };
            night_tail.max(day_tail) as f32
        } else {
            0.0
        };
        let mut p = LtParams {
            counts: [lamp_end + self.signal_count.load(Ordering::Relaxed), agents, FRAME_LIGHT_CAP, s.agents_bg.count.is_some() as u32],
            editor_slots: [lamp_end.checked_sub(editor_count).unwrap_or(lamp_end), lamp_end],
            editor_scale,
            editor_pad: 0,
            // (z: `--lamp-streaks`, the cars' rear lamps' units per candela; under `--photoreal`
            // also active in daytime rain/drizzle via calibrated `day_k` so wet asphalt reflects
            // moving traffic's crimson brake/tail lamps)
            scale: [(lamp_k * lamps_on) as f32, (veh_k * eo_sky::photometry::LOW_BEAM_PEAK_CD * veh * f64::from(u8::from(!crate::true_sources::lights_out()))) as f32, tail_streak_k, 45.0],
            props: [(props_k * lamps_on) as f32, props_flags as f32, (eo_sky::photometry::LAMP_POOL_PEAK_LUX * lamp_k * lamps_on) as f32, tunnel_pool as f32],
            // (`--look cinematic`, stage L2) w the lamp palette's cell (0: none or the look off),
            // the waterside's z, w its columns and rows (both unread by the gather without the look).
            water: [s.water.0[0], s.water.0[1], s.water.0[2], if o.cinematic { s.palette.0 } else { 0.0 }],
            water_n: [s.water.1[0], s.water.1[1], s.palette.1, s.palette.2],
            led: if s.led { led_params().0 } else { [0.0; 4] },
            led_key: if s.led { led_params().1 } else { [0.0; 4] },
            shops: [shop_n as f32, if crate::true_sources::lights_out() { 0.0 } else { shop_k as f32 }, // (`lights_out`) no shop, sign or porch lamp
                 f.hour.rem_euclid(24.0) as f32, crate::shop_lights::reach_m(o.shop_light) as f32],
            // (`--walk-in-shops`) w: a walk-in shop's lamps in the daylight's own lux while the sun is up
            // (ledger row `lamp-night-scale`; the market's x is about 900 times that by day).
            interior: [
                interior_k as f32,
                crate::shop_lights::reach_m(1) as f32,
                interior_night_k as f32,
                if gather_interior { eo_sky::night_photometry::emitter_units_per_lux(terms.lamp_units_per_lux, terms.lamps_on) as f32 } else { 0.0 },
            ],
        };
        // (`lights_out`) every lamp list is a real source and goes out with the rest: the
        // station's tubes, rooms', shops', street, prop and vehicle lamps
        if crate::true_sources::lights_out() {
            lamps_out(&mut p.scale, &mut p.props, &mut p.shops, &mut p.interior);
        }
        queue.write_buffer(&self.lt_params, 0, &bytemuck::bytes_of(&p)[..self.lt_params_len]);
        s.map_sources = Some(crate::lamp_maps_rest::Sources {
            lamps: p.scale[0],
            headlights: p.scale[1],
            agents: p.counts[3] != 0,
            props: p.props[0],
            bores: p.props[3],
            eye: cam.eye.to_array(),
            interior: [p.interior[0], p.interior[2], p.interior[3]],
            interior_reach: p.interior[1],
        });
        let tubes = crate::lamp_kinds::wanted() && crate::lamp_kinds::tubes_only(&crate::lamp_kinds::Sources {
            lamps: (p.counts[0], p.scale[0]),
            agents: (p.counts[3] != 0, p.counts[1], p.scale[1]),
            props: (p.props[0], p.props[3]),
            tunnel_lamps: s.tunnel_prop_lamps,
            shops: (shop_n, p.shops[1]),
            eye: cam.eye.to_array(),
            interior_reach: p.interior[1],
        }, &s.lamp_records);
        s.tube_frames = if tubes { s.tube_frames.saturating_add(1) } else { 0 };
        let mut bw: Vec<[f32; 4]> = if self.camera_on(&o) {
            // (`--cine-camera`) the camera's levels (cine_post.rs `bloom_level_weights`, summing to 1:
            // the prefilter takes the shares), and the exposure the prefilter meters by (level 0's z).
            let w = crate::cine_post::bloom_level_weights();
            let n = CAM_BLOOM_LEVELS;
            (0..n).map(|i| if i + 1 == n { [0.0; 4] } else { [w[i], if i + 2 == n { w[i + 1] } else { 1.0 }, if i == 0 { exposure as f32 } else { 0.0 }, 0.0] }).collect()
        } else if self.bloom_levels.len() == CAM_BLOOM_LEVELS {
            // the camera's levels made but the model off: the five levels' weights, the two
            // widest levels empty (the old prefilter: level 0's z is 0).
            vec![[mw[0], 1.0, 0.0, 0.0], [mw[1], 1.0, 0.0, 0.0], [mw[2], 1.0, 0.0, 0.0], [mw[3], 1.0, 0.0, 0.0], [mw[4], 1.0, 0.0, 0.0], [0.0; 4], [0.0; 4]]
        } else {
            vec![[mw[0], 1.0, 0.0, 0.0], [mw[1], 1.0, 0.0, 0.0], [mw[2], 1.0, 0.0, 0.0], [mw[3], mw[4], 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]]
        };
        if let Some(lv0) = bw.first_mut() {
            lv0[3] = if o.bloom_karis { 1.0 } else { 0.0 };
        }
        for (b, w) in self.bloom_levels.iter().zip(bw.iter()) {
            queue.write_buffer(b, 0, bytemuck::cast_slice(w));
        }
        s.prev_vp = Some(vp);
        s.prev_eye = cam.eye;
        if self.drs_compiled && o.drs_target_fps > 0.0 {
            let cur = if s.cur_render_size.0 > 0 && s.cur_render_size.1 > 0 {
                (s.cur_render_size.0.min(out_size.0).max(1), s.cur_render_size.1.min(out_size.1).max(1))
            } else {
                out_size
            };
            s.prev_render_size = cur;
        }
        exposure
    }

    /// The agent buffers the light gather reads (once the agents exist; every
    /// frame, since their count moves).
    pub(crate) fn bind_agents(&self, agents: Option<(&wgpu::Buffer, &wgpu::Buffer, u32)>) {
        let mut s = self.state.lock().unwrap();
        match agents {
            Some((ab, mb, n)) => {
                if s.agents_bg.group.is_none() {
                    s.agents_bg.group = Some(self.lights_bg(Some((ab, mb)), s.props.as_ref(), s.shops.as_ref().map(|x| &x.0)));
                }
                s.agents_bg.count = Some(n);
            }
            None => s.agents_bg = AgentsBound::default(),
        }
    }

    fn lights_bg(&self, agents: Option<(&wgpu::Buffer, &wgpu::Buffer)>, props: Option<&(wgpu::Buffer, wgpu::Buffer)>, shops: Option<&wgpu::Buffer>) -> wgpu::BindGroup {
        let d = &self.dummy_storage;
        let (ab, mb) = agents.unwrap_or((d, d));
        let (pl, pn) = props.map(|(a, b)| (a, b)).unwrap_or((d, d));
        crate::hitch::mark(crate::hitch::Mark::LightsBindGroup, 1);
        crate::hitch::mark(crate::hitch::Mark::BindGroupCreated, 1);
        self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("sky-lights-bg"),
            layout: &self.lights_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: self.uniform.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: self.lamps.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: self.frame_lights.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: self.counter.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: self.clusters.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 5, resource: ab.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 6, resource: mb.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 7, resource: self.lt_params.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 8, resource: self.sprites.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 9, resource: pl.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 10, resource: pn.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 11, resource: self.masks.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 12, resource: shops.unwrap_or(d).as_entire_binding() }, // (`--shop-light`, `--neon-lights`)
                wgpu::BindGroupEntry { binding: 13, resource: self.light_order.as_entire_binding() },
            ],
        })
    }

    fn encode_atmosphere(&self, enc: &mut wgpu::CommandEncoder, tables: &SkyTables) {
        if tables.atmosphere {
            // Rebuild transmittance + multi-scatter only on medium changes, and sky-view + aerial-perspective
            // LUTs only when `(medium, sun_dir, AT_R + max(eye.y, 1.0) * 0.001)` changes (bit-identical).
            let (rebuild_base, rebuild_view, rebuild_ap) = {
                let mut s = self.state.lock().unwrap();
                let base = s.atmo_built != Some(s.atmo_medium);
                if base {
                    s.atmo_built = Some(s.atmo_medium);
                }
                let view = base || s.atmo_view_built != s.atmo_view_key;
                if view {
                    s.atmo_view_built = s.atmo_view_key;
                    // (`--sky-fit`) the reach counter: what the fit moved in this table
                    if let Some((med, sun, r0)) = s.atmo_view_key.filter(|k| (k.0[4][3] + 0.5) as u32 & 2 != 0) {
                        sky_fit_report(&med, sun.map(f32::from_bits), f32::from_bits(r0));
                    }
                }
                let ap = tables.ap_lut && (base || s.ap_built != s.atmo_view_key);
                if ap {
                    s.ap_built = s.atmo_view_key;
                }
                (base, view, ap)
            };
            // (`--photo-finish`'s measured air reaches these passes through the medium: `update`'s `atmo_m`.)
            if rebuild_base || rebuild_view || rebuild_ap {
                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("sky-atmosphere"), timestamp_writes: None });
                if tables.spectral_sky {
                    if rebuild_base {
                        // 0: 256x64 Rayleigh/Mie/Ozone column airmass LUT
                        pass.set_pipeline(&self.atmo_spec_pipes[0]);
                        pass.set_bind_group(0, &self.atmo_spec_bgs[0], &[]);
                        pass.dispatch_workgroups(self.atmo_sizes[0].0.div_ceil(8), self.atmo_sizes[0].1.div_ceil(8), 1);
                        // 1: 256x64 12-band CIE transmittance LUT (for clouds, water, direct sun)
                        pass.set_pipeline(&self.atmo_pipes[0]);
                        pass.set_bind_group(0, &self.atmo_spec_bgs[1], &[]);
                        pass.dispatch_workgroups(self.atmo_sizes[0].0.div_ceil(8), self.atmo_sizes[0].1.div_ceil(8), 1);
                        // 2: 4-pass coupled 12-band multi-scattering (L_2 -> L_2+L_3 -> L_2..L_4 -> L_2..L_5 -> ms_spec)
                        let (ms_gx, ms_gy) = (self.atmo_sizes[1].0.div_ceil(8), self.atmo_sizes[1].1.div_ceil(8));
                        pass.set_pipeline(&self.atmo_spec_pipes[1]);
                        pass.set_bind_group(0, &self.atmo_spec_bgs[2], &[]);
                        pass.dispatch_workgroups(ms_gx, ms_gy, 1);
                        pass.set_pipeline(&self.atmo_spec_pipes[2]);
                        for &bg_i in &[3usize, 4usize, 3usize] {
                            pass.set_bind_group(0, &self.atmo_spec_bgs[bg_i], &[]);
                            pass.dispatch_workgroups(ms_gx, ms_gy, 1);
                        }
                    }
                    if rebuild_view {
                        pass.set_pipeline(&self.atmo_pipes[2]);
                        pass.set_bind_group(0, &self.atmo_spec_bgs[5], &[]);
                        pass.dispatch_workgroups(self.atmo_sizes[2].0.div_ceil(8), self.atmo_sizes[2].1.div_ceil(8), 1);
                    }
                    if rebuild_ap {
                        pass.set_pipeline(&self.ap_pipe);
                        pass.set_bind_group(0, &self.ap_spec_bg, &[]);
                        pass.dispatch_workgroups(AP_SIZE[0].div_ceil(8), AP_SIZE[1].div_ceil(8), 1);
                    }
                } else {
                    if rebuild_base {
                        for k in 0..2 {
                            pass.set_pipeline(&self.atmo_pipes[k]);
                            pass.set_bind_group(0, &self.atmo_bgs[k], &[]);
                            pass.dispatch_workgroups(self.atmo_sizes[k].0.div_ceil(8), self.atmo_sizes[k].1.div_ceil(8), 1);
                        }
                    }
                    if rebuild_view {
                        pass.set_pipeline(&self.atmo_pipes[2]);
                        pass.set_bind_group(0, &self.atmo_bgs[2], &[]);
                        pass.dispatch_workgroups(self.atmo_sizes[2].0.div_ceil(8), self.atmo_sizes[2].1.div_ceil(8), 1);
                    }
                    if rebuild_ap {
                        pass.set_pipeline(&self.ap_pipe);
                        pass.set_bind_group(0, &self.ap_bg, &[]);
                        pass.dispatch_workgroups(AP_SIZE[0].div_ceil(8), AP_SIZE[1].div_ceil(8), 1);
                    }
                }
            }
        }
    }

    /// Gather + cluster the lights (before the city pass).
    pub(crate) fn encode_lights(&self, enc: &mut wgpu::CommandEncoder, ts: Option<(&wgpu::QuerySet, u32)>) {
        let tw = ts.map(|(q, b)| wgpu::ComputePassTimestampWrites { query_set: q, beginning_of_pass_write_index: Some(b + Q_SKY_LIGHTS), end_of_pass_write_index: Some(b + Q_SKY_LIGHTS + 1) });
        if !self.noise_ready.swap(true, Ordering::Relaxed) {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("sky-noise (once)"), timestamp_writes: None });
            pass.set_pipeline(&self.noise_pipe);
            pass.set_bind_group(0, &self.noise_bg, &[]);
            pass.dispatch_workgroups(NOISE_RES / 4, NOISE_RES / 4, NOISE_RES / 4);
            pass.set_pipeline(&self.noise_down);
            for (k, bg) in self.noise_down_bgs.iter().enumerate() {
                let r = (NOISE_RES >> (k + 1)).max(1);
                pass.set_bind_group(0, bg, &[]);
                pass.dispatch_workgroups(r.div_ceil(4), r.div_ceil(4), r.div_ceil(4));
            }
        }
        let (vol_clouds, ground_light, shadow_refresh, no_sky_portal, tables) = {
            let mut s = self.state.lock().unwrap();
            let no_sky = s.ug_frame.no_sky_portal;
            let refresh = if no_sky { false } else { std::mem::take(&mut s.shadow_full_refresh) };
            (s.opts.volumetric_clouds, s.opts.ground_light, refresh, no_sky, s.take_sky_tables(true))
        };
        // Both the shadow map and the reflection dome read the sky view.
        self.encode_atmosphere(enc, &tables);
        // the cloud noise (once) and this frame's cloud-shadow (+ optional near ground-light) map, before the city pass reads it
        if no_sky_portal {
            if let Some((q, b)) = ts.map(|(q, b)| (q, b + Q_CLOUD_SHADOW)) {
                enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("clouds-shadow (underground)"),
                    timestamp_writes: Some(wgpu::ComputePassTimestampWrites { query_set: q, beginning_of_pass_write_index: Some(b), end_of_pass_write_index: Some(b + 1) }),
                });
            }
        } else {
            self.clouds.encode(enc, ts.map(|(q, b)| (q, b + Q_CLOUD_SHADOW)), vol_clouds, ground_light, shadow_refresh);
        }
        let mut s = self.state.lock().unwrap();
        let on = s.opts.lights && (s.lights_live || s.shops_live || s.opts.cinematic);
        // (word 3 carries the last list's length over: sky_lights.wgsl `LT_HOLD`; words 8 and 9
        // the lists' reaches)
        // A disabled gather must retire the last list before re-enabling.
        enc.clear_buffer(&self.counter, 0, Some(if on { 12 } else { 16 }));
        enc.clear_buffer(&self.counter, 16, Some(16));
        enc.clear_buffer(&self.counter, 40, None);
        let ncl = CLUSTERS[0] * CLUSTERS[1] * CLUSTERS[2];
        if !on {
            enc.clear_buffer(&self.clusters, 0, Some(ncl as u64 * 4));
        }
        let label = if tables.reflection.is_some() { "regional-cloud-reflection" } else if on { "sky-lights" } else { "sky-lights (off)" };
        let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some(label), timestamp_writes: tw });
        if let Some(full) = tables.radiance {
            self.clouds.encode_rad(&mut pass, full);
        }
        if let Some(full) = tables.reflection {
            self.clouds.encode_refl(&mut pass, full);
        }
        if !on {
            return;
        }
        if s.agents_bg.group.is_none() && s.lights_bg0.is_none() {
            s.lights_bg0 = Some(self.lights_bg(None, s.props.as_ref(), s.shops.as_ref().map(|x| &x.0)));
        }
        let (bg, agents) = match &s.agents_bg.group {
            Some(bg) => (bg, s.agents_bg.count.unwrap_or(0)),
            None => (s.lights_bg0.as_ref().unwrap(), 0),
        };
        pass.set_bind_group(0, bg, &[]);
        let lamps = self.lamp_count.load(Ordering::Relaxed) + self.signal_count.load(Ordering::Relaxed); // (`--signal-spill`: its lenses after the lamps)
        if lamps > 0 {
            pass.set_pipeline(&self.lights_pipes[0]);
            pass.dispatch_workgroups(lamps.div_ceil(64), 1, 1);
        }
        if s.props.is_some() {
            // The props slice's lamps (the slots past its count return at once).
            pass.set_pipeline(&self.lights_pipes[3]);
            pass.dispatch_workgroups(crate::props::LIGHT_CAPACITY.div_ceil(64), 1, 1);
        }
        if agents > 0 {
            pass.set_pipeline(&self.lights_pipes[1]);
            pass.dispatch_workgroups(agents.div_ceil(64), 1, 1);
        }
        // (`--shop-light`, `--neon-lights`) the shop windows' & neon signs' lights, after every other (the frame list's cap drops them first).
        // (`--supermarket`) and the market's practicals, with or without the windows'.
        if let Some((_, n)) = s.shops.as_ref().filter(|(_, n)| *n > 0 && (s.opts.shop_light > 0 || s.opts.neon_lights || s.room_lights.has_interior() || s.room_lights.has_garage())) {
            pass.set_pipeline(&self.lights_pipes[4]);
            pass.dispatch_workgroups(n.div_ceil(64), 1, 1);
        }
        // Deterministic nearest-first ranking of `lt_frame[0..n]` before froxel clustering (fixes medium 16x9 blocks).
        pass.set_pipeline(&self.lights_pipes[5]);
        pass.dispatch_workgroups(FRAME_LIGHT_CAP.div_ceil(64), 1, 1);
        pass.set_pipeline(&self.lights_pipes[2]);
        pass.dispatch_workgroups(ncl, 1, 1);
        // (`--look cinematic`, stage L3 / `--streetscape-look` wet streaks) the streak lights, after the clusters
        let ssl_streaks = s.opts.lamp_streaks && (crate::look::shader_features().street & crate::look::STREETSCAPE_LOOK) != 0;
        if let (Some(p), true) = (&self.streaks_pipe, s.opts.cinematic || ssl_streaks) {
            pass.set_pipeline(p);
            pass.dispatch_workgroups(1, 1, 1);
        }
        // (`--lamp-streaks`) the cars' rear lamps after them (none written while the switch is off)
        if let (Some(p), true) = (&self.lamp_streaks_pipe, s.opts.cinematic || ssl_streaks) {
            pass.set_pipeline(p);
            pass.dispatch_workgroups(1, 1, 1);
        }
    }

    /// The parity of the history the coming resolve writes (the city pass
    /// reads the other one as the previous frame).
    pub(crate) fn parity(&self) -> usize {
        self.state.lock().unwrap().parity
    }

    /// Size-dependent targets (created on the first frame of a size). Returns
    /// whether they were (re)created.
    pub(crate) fn ensure_targets(&self, size: (u32, u32), hdr_format: wgpu::TextureFormat) -> bool {
        self.ensure_targets_scaled(size, size, hdr_format)
    }

    /// Size-dependent targets for TAAU (`render_size < out_size`) and gameplay SSAA
    /// (`render_size > out_size`): volume, recon, and velocity live at `render_size` while
    /// history, non-history `post_hdr`, reflect pyramid, and bloom live at native `out_size`.
    /// Returns whether targets were (re)created.
    pub(crate) fn ensure_targets_scaled(&self, render_size: (u32, u32), out_size: (u32, u32), hdr_format: wgpu::TextureFormat) -> bool {
        // When DRS is active (`drs_compiled && drs_target_fps > 0 && taa`), keep volume/recon/vel
        // at `out_size` so dynamic sub-rect scale changes (`<= 1.0`) never reallocate textures;
        // when DRS is off, match `hdr_target_scaled`'s exact `render_size` (fixed `< 1.0` or SSAA `> 1.0`).
        let drs_on = {
            let o = &self.state.lock().unwrap().opts;
            self.drs_compiled && o.drs_target_fps > 0.0 && (o.taa || o.metalfx)
        };
        let alloc_render_size = if drs_on && render_size.0 <= out_size.0 && render_size.1 <= out_size.1 {
            out_size
        } else {
            render_size
        };
        let mut t = self.targets.lock().unwrap();
        if t.as_ref().is_some_and(|t| t.render_size == alloc_render_size && t.size == out_size && t.hdr_format == hdr_format) {
            return false;
        }
        let need_post_hdr = self.state.lock().unwrap().opts.needs_post_hdr();
        let d = &self.device;
        // the volume's resolution divisor (`VOL_DIV`). At 1 (full resolution) the
        // cloud rims are sharper but the volume pass costs 0.5-1.15 ms more
        // (0.69-1.55 ms against 0.18-0.40 ms), so it stays at 2.
        // the trace stays a quarter of the pixels (one of each 2 x 2 block a
        // frame, in turn); sky_recon.wgsl rebuilds the full resolution from it.
        let half = ((alloc_render_size.0 / VOL_DIV).max(1), (alloc_render_size.1 / VOL_DIV).max(1));
        let su = wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING;
        let ru = wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING;
        let mut ru_hist = ru | wgpu::TextureUsages::COPY_SRC;
        if self.resolve_pre_aa_pipe.is_some() {
            ru_hist |= wgpu::TextureUsages::COPY_DST;
        }
        let vol = [0, 1].map(|_| tex(d, "sky-volume", half, wgpu::TextureFormat::Rgba16Float, su));
        let volz = [0, 1].map(|_| tex(d, "sky-volume-z", half, wgpu::TextureFormat::R32Float, su));
        let full = [0, 1].map(|_| tex(d, "sky-volume-full", alloc_render_size, wgpu::TextureFormat::Rgba16Float, su));
        let fullz = [0, 1].map(|_| tex(d, "sky-volume-full-z", alloc_render_size, wgpu::TextureFormat::R32Float, su));
        // (`--screen-reflect`) with their mip chain (level-0 views as without it)
        let (hist, pyr) = match self.reflect.as_ref().filter(|_| hdr_format == wgpu::TextureFormat::Rgba16Float) {
            Some(r) => {
                let (h, p) = r.histories(d, &self.uniform, out_size, hdr_format, ru_hist);
                (h, Some(p))
            }
            None => ([tex(d, "sky-history-0", out_size, hdr_format, ru_hist), tex(d, "sky-history-1", out_size, hdr_format, ru_hist)], None),
        };
        let tsr_conf = self.tsr_compiled.then(|| [
            tex(d, "sky-tsr-conf-0", out_size, wgpu::TextureFormat::Rg8Unorm, ru | wgpu::TextureUsages::COPY_SRC),
            tex(d, "sky-tsr-conf-1", out_size, wgpu::TextureFormat::Rg8Unorm, ru | wgpu::TextureUsages::COPY_SRC),
        ]);
        let post_hdr = need_post_hdr.then(|| make_post_hdr(d, out_size, hdr_format));
        let vel = tex(d, "sky-velocity", alloc_render_size, vel_format(), ru);
        let mut mips = vec![];
        let mut ups = vec![];
        let mut bytes = half.0 as u64 * half.1 as u64 * (8 + 4) * 2
            + out_size.0 as u64 * out_size.1 as u64 * (8 * 2)
            + alloc_render_size.0 as u64 * alloc_render_size.1 as u64 * (u64::from(vel_format().block_copy_size(None).unwrap_or(4)) + (8 + 4) * 2)
            + if tsr_conf.is_some() { out_size.0 as u64 * out_size.1 as u64 * 4 } else { 0 }
            + if post_hdr.is_some() { out_size.0 as u64 * out_size.1 as u64 * 8 } else { 0 };
        // (`--cine-camera`: `CAM_BLOOM_LEVELS`, else `BLOOM_LEVELS`)
        let levels = self.bloom_levels.len();
        for i in 0..levels {
            let s = ((out_size.0 >> (i + 1)).max(1), (out_size.1 >> (i + 1)).max(1));
            mips.push(tex(d, "sky-bloom-down", s, wgpu::TextureFormat::Rgba16Float, su));
            bytes += s.0 as u64 * s.1 as u64 * 8;
            if i + 1 < levels {
                ups.push(tex(d, "sky-bloom-up", s, wgpu::TextureFormat::Rgba16Float, su));
                bytes += s.0 as u64 * s.1 as u64 * 8;
            }
        }
        let bg = |src: &wgpu::TextureView, add: &wgpu::TextureView, dst: &wgpu::TextureView, level: usize| {
            d.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("sky-bloom-bg"),
                layout: &self.bloom_bgl,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: self.uniform.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(src) },
                    wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(add) },
                    wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::Sampler(&self.lin) },
                    wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::TextureView(dst) },
                    wgpu::BindGroupEntry { binding: 5, resource: self.bloom_levels[level].as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 6, resource: self.dummy_cam_state.as_entire_binding() },
                ],
            })
        };
        // Per history parity: prefilter, 4 downs, 4 ups.
        let mut bloom_bgs: [Vec<wgpu::BindGroup>; 2] = [vec![], vec![]];
        for (p, list) in bloom_bgs.iter_mut().enumerate() {
            list.push(bg(&hist[p], &hist[p], &mips[0], 0));
            for i in 1..levels {
                list.push(bg(&mips[i - 1], &mips[i - 1], &mips[i], i));
            }
            // up_3 = m3 w3 + tent(m4) w4; up_i = m_i w_i + tent(up_(i+1)).
            for i in (0..levels - 1).rev() {
                let src = if i == levels - 2 { &mips[i + 1] } else { &ups[i + 1] };
                list.push(bg(src, &mips[i], &ups[i], i));
            }
        }
        bytes += pyr.as_ref().map(|p| p.bytes).unwrap_or(0);
        *t = Some(Targets {
            render_size: alloc_render_size,
            size: out_size,
            hdr_format,
            vol,
            volz,
            full,
            fullz,
            hist,
            tsr_conf,
            post_hdr,
            mfx_color: None,
            vel,
            _mips: mips,
            ups,
            scene: None,
            lit_fog_gen: 0,
            bloom_bgs,
            bloom_custom_bg: None,
            bytes,
            pyr,
        });
        let mut s = self.state.lock().unwrap();
        s.history_valid = false;
        true
    }

    /// Bytes of the size-dependent targets, once they exist.
    pub fn target_bytes(&self) -> u64 {
        self.targets.lock().unwrap().as_ref().map(|t| t.bytes).unwrap_or(0)
    }

    /// The previous resolved frame (the city pass's reflection source) for a parity.
    pub(crate) fn history_view(&self, p: usize) -> Option<wgpu::TextureView> {
        self.targets.lock().unwrap().as_ref().map(|t| t.hist[p].clone())
    }

    /// Non-history native-res resolved HDR output (`Some` when `taa_polish`/`dof`/`motion_blur`/TAAU
    /// is active; safe target for wire overlays, DoF, and Motion Blur without contaminating TAA history).
    pub(crate) fn post_hdr_view(&self) -> Option<wgpu::TextureView> {
        self.targets.lock().unwrap().as_ref().and_then(|t| t.post_hdr.clone())
    }

    /// Per-pixel agent velocity target (`render_size`, `VEL_FORMAT = Rg16Float`) for Motion Blur.
    pub(crate) fn velocity_view(&self) -> Option<wgpu::TextureView> {
        self.targets.lock().unwrap().as_ref().map(|t| t.vel.clone())
    }

    /// Pre-composite moving-agent velocity pass for `--restir-di` / `--path-trace` / `--realtime-pt`:
    /// clears `t.vel` to `VEL_NONE` and rasterizes unoccluded moving vehicles and pedestrians against
    /// read-only static-city `depth` so RT temporal stages detect dynamic shadows, GI, reflections,
    /// and vehicle wakes before `CityPart::Rest` draws agents. Timed under `lighting::Q_RT_PRE_VEL`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode_pre_velocity(
        &self,
        enc: &mut wgpu::CommandEncoder,
        look: &crate::look::LookGpu,
        agents: Option<&crate::agents::AgentsGpu>,
        depth: &wgpu::TextureView,
        render_size: (u32, u32),
        out_size: (u32, u32),
        hdr_format: wgpu::TextureFormat,
        active_render_size: (u32, u32),
        drs_subrect: bool,
        lts: crate::lighting::Ts<'_>,
    ) -> Option<wgpu::TextureView> {
        let dt = depth.texture();
        let depth_ok = dt.sample_count() == 1 && dt.format() == crate::DEPTH_FORMAT;
        let Some(a) = agents.filter(|a| depth_ok && a.has_live_velocity()) else {
            crate::lighting::empty_span(enc, lts, crate::lighting::Q_RT_PRE_VEL, "rt-pre-vel (off)");
            return None;
        };
        self.ensure_targets_scaled(render_size, out_size, hdr_format);
        let tg = self.targets.lock().unwrap();
        let Some(t) = tg.as_ref() else {
            crate::lighting::empty_span(enc, lts, crate::lighting::Q_RT_PRE_VEL, "rt-pre-vel (no target)");
            return None;
        };
        {
            let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("rt-pre-velocity"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &t.vel,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color { r: VEL_NONE, g: VEL_NONE, b: 0.0, a: 0.0 }), store: wgpu::StoreOp::Store },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment { view: depth, depth_ops: None, stencil_ops: None }),
                timestamp_writes: crate::lighting::render_writes(lts, crate::lighting::Q_RT_PRE_VEL),
                occlusion_query_set: None,
                multiview_mask: None,
            });
            if drs_subrect {
                pass.set_viewport(0.0, 0.0, active_render_size.0 as f32, active_render_size.1 as f32, 0.0, 1.0);
                pass.set_scissor_rect(0, 0, active_render_size.0, active_render_size.1);
            }
            a.draw_velocity(&mut pass, look);
        }
        Some(t.vel.clone())
    }

    /// The bloom's prefilter threshold, knee and ceiling and its share as the
    /// last `update` wrote them (the uniform's `bloom.x`, `bloom.y`,
    /// `bloom_w2.y`, `bloom.w`; zeros before the first): photo mode adds the
    /// bloom as post would (photo_mode.rs `PostBloom`).
    pub(crate) fn bloom_terms(&self) -> [f32; 4] {
        self.state.lock().unwrap().bloom_terms
    }

    /// (`--screen-reflect`) The previous resolved frame for the city pass: every
    /// level of its mip chain where the histories carry one, else `history_view`.
    pub(crate) fn reflect_view(&self, p: usize) -> Option<wgpu::TextureView> {
        self.targets.lock().unwrap().as_ref().map(|t| t.pyr.as_ref().map(|r| r.all[p].clone()).unwrap_or_else(|| t.hist[p].clone()))
    }

    /// The bloom result (up level 0).
    pub(crate) fn bloom_view(&self) -> Option<wgpu::TextureView> {
        self.targets.lock().unwrap().as_ref().map(|t| t.ups[0].clone())
    }

    pub(crate) fn linear_sampler(&self) -> &wgpu::Sampler {
        &self.lin
    }

    /// After the city and occlusion passes: luminaires and rain into the HDR
    /// scene, the agents' velocity, the volume, the resolve, and the bloom.
    /// Legacy all-in-one entry point delegating to `encode_after_no_bloom` + `encode_bloom`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode_after(
        &self,
        enc: &mut wgpu::CommandEncoder,
        look_buf: &wgpu::Buffer,
        shadow_array: &wgpu::TextureView,
        cmp: &wgpu::Sampler,
        depth: &wgpu::TextureView,
        hdr: &wgpu::TextureView,
        agents: Option<&crate::agents::AgentsGpu>,
        look: &crate::look::LookGpu,
        ts: Option<(&wgpu::QuerySet, u32)>,
        depth_now: bool,
        mid: &mut dyn FnMut(&mut wgpu::CommandEncoder, bool),
    ) -> Option<usize> {
        let (parity, _mfx) = self.encode_after_no_bloom(enc, look_buf, shadow_array, cmp, depth, hdr, agents, look, ts, depth_now, mid, &mut |_, _| {});
        self.encode_bloom(enc, parity, None, None, ts);
        parity
    }

    /// After the city and occlusion passes through `sky-resolve` (and `sky_reflect` pyramid +
    /// non-history `post_hdr` copy when active), stopping BEFORE `sky-bloom` so wire overlays,
    /// DoF, Motion Blur, and `cine_camera` can operate on the non-history HDR target before
    /// `encode_bloom` runs. When `--metalfx` is active (on supported Apple hardware and
    /// `render_size <= out_size`), writes pre-AA linear HDR into `t.mfx_color` and returns
    /// `Some(MetalFxJob)` so `Renderer` runs `MTLFXTemporalScaler` straight into `t.post_hdr`
    /// and then calls `encode_post_metalfx_history`. Writes timestamps `Q_SKY_FX`, `Q_SKY_VOLUME`,
    /// `Q_SKY_RESOLVE` (leaving `Q_SKY_BLOOM` to `encode_bloom`).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode_after_no_bloom(
        &self,
        enc: &mut wgpu::CommandEncoder,
        look_buf: &wgpu::Buffer,
        shadow_array: &wgpu::TextureView,
        cmp: &wgpu::Sampler,
        depth: &wgpu::TextureView,
        hdr: &wgpu::TextureView,
        agents: Option<&crate::agents::AgentsGpu>,
        look: &crate::look::LookGpu,
        ts: Option<(&wgpu::QuerySet, u32)>,
        depth_now: bool,
        mid: &mut dyn FnMut(&mut wgpu::CommandEncoder, bool),
        vel_extra: &mut dyn FnMut(&mut wgpu::RenderPass<'_>, bool),
    ) -> (Option<usize>, Option<MetalFxJob>) {
        let tw = |slot: u32| ts.map(|(q, b)| (q, b + slot));
        let empty = |enc: &mut wgpu::CommandEncoder, slot: u32| {
            if let Some((q, b)) = tw(slot) {
                enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("sky (off)"),
                    timestamp_writes: Some(wgpu::ComputePassTimestampWrites { query_set: q, beginning_of_pass_write_index: Some(b), end_of_pass_write_index: Some(b + 1) }),
                });
            }
        };
        let (o, parity, history_valid, reset_frame, jitter_ndc, frame_bloom, sprites_live, rain_live, tables, no_sky_portal, cur_render_size) = {
            let mut s = self.state.lock().unwrap();
            let no_sky = s.ug_frame.no_sky_portal;
            let tables = if depth_now && s.opts.needs_volume() { s.take_sky_tables(false) } else { SkyTables::default() };
            let reset = s.cut_hold || !s.history_valid;
            (s.opts, s.parity, s.history_valid, reset, s.jitter, s.frame_bloom, s.sprites_live, s.rain_live, tables, no_sky, s.cur_render_size)
        };
        let depth_ok = depth_now;
        if !o.any_post() || !depth_ok {
            for slot in [Q_SKY_FX, Q_SKY_VOLUME, Q_SKY_RESOLVE] {
                empty(enc, slot);
            }
            mid(enc, false); // the lit fog hook (its timestamps), with nothing to composite into
            self.state.lock().unwrap().history_valid = false;
            return (None, None);
        }
        let mut tg = self.targets.lock().unwrap();
        let t = tg.as_mut().expect("ensure_targets before encode_after");
        let active_render_size = if self.drs_compiled && o.drs_target_fps > 0.0 && cur_render_size.0 > 0 && cur_render_size.1 > 0 {
            (cur_render_size.0.min(t.render_size.0).max(1), cur_render_size.1.min(t.render_size.1).max(1))
        } else {
            t.render_size
        };
        let drs_subrect = active_render_size != t.render_size;
        // FX: luminaires (additive) and rain (premultiplied) over the scene.
        // Skip the full-screen HDR + depth TBDR pass altogether when neither sprites nor rain are live.
        let draw_sprites = o.sprites && o.lights && sprites_live;
        let draw_rain = o.rain && rain_live;
        let draw_car_fx = self.car_fx.live();
        let fx_pass = draw_sprites || draw_rain || draw_car_fx;
        if fx_pass {
            let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("sky-fx"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment { view: hdr, depth_slice: None, resolve_target: None, ops: wgpu::Operations { load: wgpu::LoadOp::Load, store: wgpu::StoreOp::Store } })],
                // Read-only depth attachment (`depth_ops: None`): sprites/glitter/glare/rain all have
                // `depth_write_enabled: false`, avoiding an 8 MB Depth32Float store on Metal TBDR.
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment { view: depth, depth_ops: None, stencil_ops: None }),
                timestamp_writes: tw(Q_SKY_FX).map(|(q, b)| wgpu::RenderPassTimestampWrites { query_set: q, beginning_of_pass_write_index: Some(b), end_of_pass_write_index: None }),
                occlusion_query_set: None,
                multiview_mask: None,
            });
            if drs_subrect {
                pass.set_viewport(0.0, 0.0, active_render_size.0 as f32, active_render_size.1 as f32, 0.0, 1.0);
                pass.set_scissor_rect(0, 0, active_render_size.0, active_render_size.1);
            }
            if draw_car_fx {
                self.car_fx.draw(&mut pass);
            }
            pass.set_bind_group(0, &self.fx_bg, &[]);
            if draw_sprites {
                // Luminaires and far pools (12 vertices an instance, from the gather).
                pass.set_pipeline(&self.sprite_pipe);
                pass.draw_indirect(&self.counter, 16);
                // The lamps' columns in the sea: with the far set attached, every
                // static lamp by its place; else the gathered waterside ones
                // (the same list; 6 of the 12 vertices).
                // (with the far lamps' lists the water itself reflects them)
                if self.far_columns.get().is_none() {
                    pass.set_pipeline(&self.glitter_pipe);
                    pass.draw_indirect(&self.counter, 16);
                }
                // (`--look cinematic`) the brightest lights' glare (the same list; 6 of the 12 vertices).
                // (`--cine-camera`: none; the camera's bloom and the sun's glare stand in for it)
                if let (Some(p), true) = (&self.glare_pipe, o.cinematic && frame_bloom && !self.camera_on(&o)) {
                    pass.set_pipeline(p);
                    pass.draw_indirect(&self.counter, 16);
                }
            }
            if draw_rain {
                pass.set_pipeline(&self.rain_pipe);
                pass.draw(0..6, 0..11_000);
            }
        }
        // The agents' velocity (cleared to "none": the camera's motion).
        {
            let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("sky-velocity"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &t.vel,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color { r: VEL_NONE, g: VEL_NONE, b: 0.0, a: 0.0 }), store: wgpu::StoreOp::Store },
                })],
                // Read-only depth attachment (`depth_ops: None`): `agent-velocity` and `agent-velocity-glass`
                // both have `depth_write_enabled: false`, avoiding an 8 MB Depth32Float store on Metal TBDR.
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment { view: depth, depth_ops: None, stencil_ops: None }),
                timestamp_writes: tw(Q_SKY_FX).map(|(q, b)| wgpu::RenderPassTimestampWrites {
                    query_set: q,
                    beginning_of_pass_write_index: (!fx_pass).then_some(b),
                    end_of_pass_write_index: Some(b + 1),
                }),
                occlusion_query_set: None,
                multiview_mask: None,
            });
            if drs_subrect {
                pass.set_viewport(0.0, 0.0, active_render_size.0 as f32, active_render_size.1 as f32, 0.0, 1.0);
                pass.set_scissor_rect(0, 0, active_render_size.0, active_render_size.1);
            }
            if o.taa || o.metalfx || o.motion_blur {
                if let Some(a) = agents {
                    a.draw_velocity(&mut pass, look);
                }
                let all_motion = o.motion_vectors && crate::look::shader_features().motion_vectors;
                if all_motion || crate::look::shader_features().foliage_velocity {
                    vel_extra(&mut pass, all_motion);
                    if all_motion && draw_rain {
                        if let Some(p) = &self.rain_vel_pipe {
                            pass.set_pipeline(p);
                            pass.set_bind_group(0, &self.fx_bg, &[]);
                            pass.draw(0..6, 0..11_000);
                        }
                    }
                }
            }
        }
        // Scene-dependent bind groups.
        let dt = depth.texture();
        let ht = hdr.texture();
        // (lighting, `--lit-fog`) the lit fog's volume (or its stand-ins) at resolve bindings 10 and 11.
        let (fog_gen, fog_bind) = {
            let b = self.lit_fog_bind.lock().unwrap();
            (b.0, b.1.clone())
        };
        // (stage L4) the far sun shadow map's generation rides in the high half of the key.
        let (far_gen, far_bind) = {
            let b = self.far_shadow_bind.lock().unwrap();
            (b.0, b.1.clone())
        };
        // (`--glass-reproject`) the glass reprojection's generation in the top bits of the key.
        let (glass_gen, glass_bind) = {
            let b = self.glass_reproject_bind.lock().unwrap();
            (b.0, b.1.clone())
        };
        let fog_gen = fog_gen.wrapping_add(far_gen << 32) ^ (glass_gen << 48);
        let far_view = far_bind.as_ref().unwrap_or(&self.far_shadow_stand_in);
        if t.scene.as_ref().is_none_or(|(d, h, _)| d != dt || h != ht) || t.lit_fog_gen != fog_gen {
            t.lit_fog_gen = fog_gen;
            let (fog_view, fog_state) = match &fog_bind {
                Some((v, b)) => (v, b),
                None => (&self.lit_fog_stand_in.0, &self.lit_fog_stand_in.1),
            };
            let d = &self.device;
            let volume = |p: usize| {
                d.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("sky-volume-bg"),
                    layout: &self.volume_bgl,
                    entries: &[
                        wgpu::BindGroupEntry { binding: 0, resource: look_buf.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 1, resource: self.uniform.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(depth) },
                        wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(&self.sheet_view) },
                        wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::TextureView(&self.noise_view) },
                        wgpu::BindGroupEntry { binding: 5, resource: wgpu::BindingResource::Sampler(&self.rep) },
                        wgpu::BindGroupEntry { binding: 6, resource: wgpu::BindingResource::TextureView(shadow_array) },
                        wgpu::BindGroupEntry { binding: 7, resource: wgpu::BindingResource::Sampler(cmp) },
                        wgpu::BindGroupEntry { binding: 8, resource: wgpu::BindingResource::TextureView(&t.vol[p]) },
                        wgpu::BindGroupEntry { binding: 9, resource: wgpu::BindingResource::TextureView(&t.volz[p]) },
                        wgpu::BindGroupEntry { binding: 10, resource: wgpu::BindingResource::TextureView(&t.vol[1 - p]) },
                        wgpu::BindGroupEntry { binding: 11, resource: wgpu::BindingResource::TextureView(&t.volz[1 - p]) },
                        wgpu::BindGroupEntry { binding: 12, resource: wgpu::BindingResource::Sampler(&self.lin) },
                        wgpu::BindGroupEntry { binding: 13, resource: wgpu::BindingResource::TextureView(&self.atmo_views[0]) },
                        wgpu::BindGroupEntry { binding: 14, resource: wgpu::BindingResource::TextureView(&self.atmo_views[2]) },
                        // clouds
                        wgpu::BindGroupEntry { binding: 15, resource: wgpu::BindingResource::TextureView(&self.clouds.base_view) },
                        wgpu::BindGroupEntry { binding: 16, resource: wgpu::BindingResource::TextureView(&self.clouds.detail_view) },
                        wgpu::BindGroupEntry { binding: 17, resource: wgpu::BindingResource::TextureView(&self.clouds.curl_view) },
                        wgpu::BindGroupEntry { binding: 18, resource: wgpu::BindingResource::TextureView(&self.clouds.shadow_view) },
                        wgpu::BindGroupEntry { binding: 19, resource: wgpu::BindingResource::TextureView(&self.clouds.blue_view) },
                        wgpu::BindGroupEntry { binding: 20, resource: wgpu::BindingResource::TextureView(&self.ap_views[0]) },
                        wgpu::BindGroupEntry { binding: 21, resource: wgpu::BindingResource::TextureView(&self.ap_views[1]) },
                        wgpu::BindGroupEntry { binding: 22, resource: wgpu::BindingResource::TextureView(far_view) }, // (stage L4)
                        wgpu::BindGroupEntry { binding: 23, resource: wgpu::BindingResource::TextureView(&self.clouds.vol_detail_view) },
                        wgpu::BindGroupEntry { binding: 24, resource: wgpu::BindingResource::TextureView(&self.clouds.vol_weather_view) },
                        wgpu::BindGroupEntry { binding: 30, resource: wgpu::BindingResource::TextureView(&self.clouds.lab_view) },
                        wgpu::BindGroupEntry { binding: 28, resource: wgpu::BindingResource::TextureView(&self.clouds.rad_view) },
                        wgpu::BindGroupEntry { binding: 29, resource: self.cloud_lamps.as_entire_binding() },
                    ],
                })
            };
            let recon = |p: usize| {
                d.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("sky-recon-bg"),
                    layout: &self.recon_bgl,
                    entries: &[
                        wgpu::BindGroupEntry { binding: 0, resource: look_buf.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 1, resource: self.uniform.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(depth) },
                        wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(&t.vol[p]) },
                        wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::TextureView(&t.volz[p]) },
                        wgpu::BindGroupEntry { binding: 5, resource: wgpu::BindingResource::TextureView(&t.full[1 - p]) },
                        wgpu::BindGroupEntry { binding: 6, resource: wgpu::BindingResource::TextureView(&t.fullz[1 - p]) },
                        wgpu::BindGroupEntry { binding: 7, resource: wgpu::BindingResource::TextureView(&t.full[p]) },
                        wgpu::BindGroupEntry { binding: 8, resource: wgpu::BindingResource::TextureView(&t.fullz[p]) },
                        wgpu::BindGroupEntry { binding: 9, resource: wgpu::BindingResource::Sampler(&self.lin) },
                    ],
                })
            };
            let resolve = |p: usize| {
                let prev = 1 - p;
                let mut entries = vec![
                    wgpu::BindGroupEntry { binding: 0, resource: look_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: self.uniform.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(hdr) },
                    wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(depth) },
                    // the reconstructed full-resolution volume
                    wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::TextureView(&t.full[p]) },
                    wgpu::BindGroupEntry { binding: 5, resource: wgpu::BindingResource::TextureView(&t.fullz[p]) },
                    wgpu::BindGroupEntry { binding: 6, resource: wgpu::BindingResource::TextureView(&t.hist[prev]) },
                    wgpu::BindGroupEntry { binding: 7, resource: wgpu::BindingResource::TextureView(&t.vel) },
                    wgpu::BindGroupEntry { binding: 8, resource: wgpu::BindingResource::Sampler(&self.lin) },
                    wgpu::BindGroupEntry { binding: 9, resource: wgpu::BindingResource::TextureView(&self.atmo_views[0]) },
                    wgpu::BindGroupEntry { binding: 10, resource: wgpu::BindingResource::TextureView(fog_view) },
                    wgpu::BindGroupEntry { binding: 11, resource: fog_state.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 12, resource: wgpu::BindingResource::TextureView(glass_bind.0.as_ref().map_or(&self.glass_reproject_stand_in, |b| &b.0)) },
                    wgpu::BindGroupEntry { binding: 13, resource: wgpu::BindingResource::TextureView(glass_bind.0.as_ref().map_or(&self.glass_reproject_stand_in, |b| &b.1)) },
                    wgpu::BindGroupEntry { binding: 14, resource: wgpu::BindingResource::TextureView(glass_bind.1.as_ref().or(self.counted_glass_stand_in.as_ref()).unwrap_or(&self.glass_reproject_stand_in)) },
                ];
                if let Some(conf) = &t.tsr_conf {
                    entries.push(wgpu::BindGroupEntry { binding: 15, resource: wgpu::BindingResource::TextureView(&conf[prev]) });
                }
                if let Some(rooms) = &self.room_air {
                    entries.push(wgpu::BindGroupEntry { binding: crate::room_air::BINDING, resource: rooms.as_entire_binding() });
                }
                crate::lumen_haze::receivers::bind(&self.haze_receivers, &mut entries);
                crate::lumen_haze::receivers::bind(&self.terrain_receivers, &mut entries);
                d.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("sky-resolve-bg"),
                    layout: &self.resolve_bgl,
                    entries: &entries,
                })
            };
            // resolve[p] writes history p and reads history 1 - p and volume p.
            crate::hitch::mark(crate::hitch::Mark::BindGroupCreated, 4);
            t.scene = Some((dt.clone(), ht.clone(), SceneBinds { volume: [volume(0), volume(1)], recon: [recon(0), recon(1)], resolve: [resolve(0), resolve(1)] }));
        }
        let sb = &t.scene.as_ref().unwrap().2;
        self.encode_atmosphere(enc, &tables);
        // Volume.
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("sky-volume"),
                timestamp_writes: tw(Q_SKY_VOLUME).map(|(q, b)| wgpu::ComputePassTimestampWrites { query_set: q, beginning_of_pass_write_index: Some(b), end_of_pass_write_index: Some(b + 1) }),
            });
            if o.needs_volume() && !no_sky_portal {
                if let Some(full) = tables.radiance {
                    self.clouds.encode_rad(&mut pass, full);
                }
                let half = ((active_render_size.0 / VOL_DIV).max(1), (active_render_size.1 / VOL_DIV).max(1));
                pass.set_pipeline(&self.volume_pipe);
                pass.set_bind_group(0, &sb.volume[parity], &[]);
                pass.dispatch_workgroups(half.0.div_ceil(8), half.1.div_ceil(8), 1);
                // every full-resolution pixel from its quarter's trace and its history.
                pass.set_pipeline(&self.recon_pipe);
                pass.set_bind_group(0, &sb.recon[parity], &[]);
                pass.dispatch_workgroups(active_render_size.0.div_ceil(8), active_render_size.1.div_ceil(8), 1);
                if let Some(full) = tables.reflection {
                    self.clouds.encode_refl(&mut pass, full);
                }
            }
        }
        // the lit fog hook, between the volume and the resolve.
        mid(enc, true);
        // Resolve: either pre-AA HDR -> `mfx_color` when MetalFX runs, or temporal resolve -> `hist[parity]`.
        let metalfx_will_run = o.metalfx
            && self.metalfx_supported
            && self.resolve_pre_aa_pipe.is_some()
            && t.hdr_format == wgpu::TextureFormat::Rgba16Float
            && t.render_size.0 <= t.size.0
            && t.render_size.1 <= t.size.1;
        let mfx_job = if metalfx_will_run {
            let mfx_color = t
                .mfx_color
                .get_or_insert_with(|| {
                    let v = tex(
                        &self.device,
                        "sky-metalfx-color",
                        t.render_size,
                        t.hdr_format,
                        wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
                    );
                    t.bytes += t.render_size.0 as u64 * t.render_size.1 as u64 * 8;
                    v
                })
                .clone();
            let post_view = t
                .post_hdr
                .get_or_insert_with(|| {
                    let v = make_post_hdr(&self.device, t.size, t.hdr_format);
                    t.bytes += t.size.0 as u64 * t.size.1 as u64 * 8;
                    v
                })
                .clone();
            let color_mfx = [Some(wgpu::RenderPassColorAttachment {
                view: &mfx_color,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::BLACK), store: wgpu::StoreOp::Store },
            })];
            {
                let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("sky-resolve"),
                    color_attachments: &color_mfx,
                    depth_stencil_attachment: None,
                    timestamp_writes: tw(Q_SKY_RESOLVE).map(|(q, b)| wgpu::RenderPassTimestampWrites {
                        query_set: q,
                        beginning_of_pass_write_index: Some(b),
                        end_of_pass_write_index: Some(b + 1),
                    }),
                    occlusion_query_set: None,
                    multiview_mask: None,
                });
                if drs_subrect {
                    pass.set_viewport(0.0, 0.0, active_render_size.0 as f32, active_render_size.1 as f32, 0.0, 1.0);
                    pass.set_scissor_rect(0, 0, active_render_size.0, active_render_size.1);
                }
                pass.set_pipeline(self.resolve_pre_aa_pipe.as_ref().expect("checked above"));
                pass.set_bind_group(0, &sb.resolve[parity], &[]);
                pass.draw(0..3, 0..1);
            }
            Some(MetalFxJob {
                color: mfx_color,
                vel: t.vel.clone(),
                out: post_view,
                active_size: active_render_size,
                out_size: t.size,
                jitter_ndc,
                reset: reset_frame,
                drs_enabled: self.drs_compiled && o.drs_target_fps > 0.0,
                drs_min_scale: o.drs_min_scale,
                parity,
            })
        } else {
            // (lab toggle `post_mrt`) the resolve writes the post target too: no copy after the pass.
            // Measured fibre coverage is composited after the atmosphere.
            // Reuse the wire/lens target, never write fibres into history.
            let post_needed = o.needs_post_hdr() || agents.and_then(|a| a.resolved_scalp()).is_some();
            if !post_needed && t.post_hdr.take().is_some() {
                t.bytes -= t.size.0 as u64 * t.size.1 as u64 * 8;
            }
            let post_mrt = match (&self.resolve_post_pipe, post_needed && post_mrt_on()) {
                (Some(p), true) => {
                    let v = t.post_hdr.get_or_insert_with(|| {
                        let v = make_post_hdr(&self.device, t.size, t.hdr_format);
                        t.bytes += t.size.0 as u64 * t.size.1 as u64 * 8;
                        v
                    });
                    Some((p, v.clone()))
                }
                _ => None,
            };
            {
                let mut color_attachments = vec![Some(wgpu::RenderPassColorAttachment { view: &t.hist[parity], depth_slice: None, resolve_target: None, ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::BLACK), store: wgpu::StoreOp::Store } })];
                if let Some(c) = &t.tsr_conf {
                    color_attachments.push(Some(wgpu::RenderPassColorAttachment { view: &c[parity], depth_slice: None, resolve_target: None, ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT), store: wgpu::StoreOp::Store } }));
                }
                if let Some((_, v)) = &post_mrt {
                    color_attachments.push(Some(wgpu::RenderPassColorAttachment { view: v, depth_slice: None, resolve_target: None, ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::BLACK), store: wgpu::StoreOp::Store } }));
                }
                let color_attachments = &color_attachments[..];
                let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("sky-resolve"),
                    color_attachments,
                    depth_stencil_attachment: None,
                    timestamp_writes: tw(Q_SKY_RESOLVE).map(|(q, b)| wgpu::RenderPassTimestampWrites { query_set: q, beginning_of_pass_write_index: Some(b), end_of_pass_write_index: Some(b + 1) }),
                    occlusion_query_set: None,
                    multiview_mask: None,
                });
                pass.set_pipeline(post_mrt.as_ref().map_or(&self.resolve_pipe, |(p, _)| *p));
                pass.set_bind_group(0, &sb.resolve[parity], &[]);
                pass.draw(0..3, 0..1);
            }
            // Copy resolved history into the non-history `post_hdr` target when wire overlays, DoF,
            // Motion Blur, or TAAU are active so downstream passes never contaminate next frame's TAA history.
            if post_needed && post_mrt.is_none() {
                let post_view = t.post_hdr.get_or_insert_with(|| {
                    let v = make_post_hdr(&self.device, t.size, t.hdr_format);
                    t.bytes += t.size.0 as u64 * t.size.1 as u64 * 8;
                    v
                });
                enc.copy_texture_to_texture(
                    wgpu::TexelCopyTextureInfo { texture: t.hist[parity].texture(), mip_level: 0, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All },
                    wgpu::TexelCopyTextureInfo { texture: post_view.texture(), mip_level: 0, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All },
                    wgpu::Extent3d { width: t.size.0.max(1), height: t.size.1.max(1), depth_or_array_layers: 1 },
                );
            }
            // (`--screen-reflect`) the history's mip chain, read next frame (sky_reflect.rs)
            if let (Some(r), Some(p), true) = (&self.reflect, &t.pyr, o.screen_reflect) {
                r.encode(&self.device, &self.uniform, enc, p, parity, look.ao_z_view().as_ref()); // + the trace's Hi-Z from this frame's occlusion depth
            }
            None
        };
        drop(tg);
        let mut s = self.state.lock().unwrap();
        let _ = history_valid;
        s.history_valid = true;
        // this frame drew the cut (see `cut_hold`).
        s.cut_hold = false;
        s.recut = s.recut.saturating_sub(1);
        s.parity = 1 - parity;
        (Some(parity), mfx_job)
    }

    /// Copy MetalFX's resolved native-res `t.post_hdr` into `t.hist[parity]` and refresh the
    /// `--screen-reflect` mip chain so next frame's SSR/wet streets sample the crisp MetalFX output.
    pub(crate) fn encode_post_metalfx_history(&self, enc: &mut wgpu::CommandEncoder, parity: usize, look: &crate::look::LookGpu) {
        let o = self.state.lock().unwrap().opts;
        let tg = self.targets.lock().unwrap();
        let Some(t) = tg.as_ref() else { return };
        if let Some(post_view) = &t.post_hdr {
            enc.copy_texture_to_texture(
                wgpu::TexelCopyTextureInfo { texture: post_view.texture(), mip_level: 0, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All },
                wgpu::TexelCopyTextureInfo { texture: t.hist[parity].texture(), mip_level: 0, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All },
                wgpu::Extent3d { width: t.size.0.max(1), height: t.size.1.max(1), depth_or_array_layers: 1 },
            );
        }
        if let (Some(r), Some(p), true) = (&self.reflect, &t.pyr, o.screen_reflect) {
            r.encode(&self.device, &self.uniform, enc, p, parity, look.ao_z_view().as_ref());
        }
    }

    /// Bloom prefilter + downsample/upsample pyramid (`Q_SKY_BLOOM`).
    /// When `src_hdr` is `Some`, prefilters that post-resolve HDR view (e.g. post-wires / DoF /
    /// Motion Blur) instead of `t.hist[parity]`; when `cam_state` is `Some`, binds it at
    /// `sky_bloom.wgsl` binding 6 so `--cine-camera` exposure stays synchronized with bloom.
    pub(crate) fn encode_bloom(
        &self,
        enc: &mut wgpu::CommandEncoder,
        parity: Option<usize>,
        src_hdr: Option<&wgpu::TextureView>,
        cam_state: Option<&wgpu::Buffer>,
        ts: Option<(&wgpu::QuerySet, u32)>,
    ) {
        let tw = ts.map(|(q, b)| (q, b + Q_SKY_BLOOM));
        let frame_bloom = self.state.lock().unwrap().frame_bloom;
        let Some(parity) = parity else {
            if let Some((q, b)) = tw {
                enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("sky-bloom (off)"),
                    timestamp_writes: Some(wgpu::ComputePassTimestampWrites { query_set: q, beginning_of_pass_write_index: Some(b), end_of_pass_write_index: Some(b + 1) }),
                });
            }
            return;
        };
        let mut tg = self.targets.lock().unwrap();
        let Some(t) = tg.as_mut() else {
            if let Some((q, b)) = tw {
                enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("sky-bloom (off)"),
                    timestamp_writes: Some(wgpu::ComputePassTimestampWrites { query_set: q, beginning_of_pass_write_index: Some(b), end_of_pass_write_index: Some(b + 1) }),
                });
            }
            return;
        };
        let custom_bg = if frame_bloom && (src_hdr.is_some() || cam_state.is_some()) {
            let src = src_hdr.unwrap_or(&t.hist[parity]);
            let src_tex = src.texture();
            let same = t.bloom_custom_bg.as_ref().is_some_and(|(ct, cb, _)| ct == src_tex && cb.as_ref() == cam_state);
            if !same {
                let cam_buf = cam_state.unwrap_or(&self.dummy_cam_state);
                let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("sky-bloom-custom-bg"),
                    layout: &self.bloom_bgl,
                    entries: &[
                        wgpu::BindGroupEntry { binding: 0, resource: self.uniform.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(src) },
                        wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(src) },
                        wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::Sampler(&self.lin) },
                        wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::TextureView(&t._mips[0]) },
                        wgpu::BindGroupEntry { binding: 5, resource: self.bloom_levels[0].as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 6, resource: cam_buf.as_entire_binding() },
                    ],
                });
                crate::hitch::mark(crate::hitch::Mark::BindGroupCreated, 1);
                t.bloom_custom_bg = Some((src_tex.clone(), cam_state.cloned(), bg));
            }
            true
        } else {
            false
        };
        let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("sky-bloom"),
            timestamp_writes: tw.map(|(q, b)| wgpu::ComputePassTimestampWrites { query_set: q, beginning_of_pass_write_index: Some(b), end_of_pass_write_index: Some(b + 1) }),
        });
        if frame_bloom {
            let bgs = &t.bloom_bgs[parity];
            let levels = t._mips.len(); // (`--cine-camera`: `CAM_BLOOM_LEVELS`)
            let sizes: Vec<(u32, u32)> = (0..levels).map(|i| ((t.size.0 >> (i + 1)).max(1), (t.size.1 >> (i + 1)).max(1))).collect();
            pass.set_pipeline(&self.bloom_pipes[0]);
            if custom_bg {
                pass.set_bind_group(0, &t.bloom_custom_bg.as_ref().unwrap().2, &[]);
            } else {
                pass.set_bind_group(0, &bgs[0], &[]);
            }
            pass.dispatch_workgroups(sizes[0].0.div_ceil(8), sizes[0].1.div_ceil(8), 1);
            pass.set_pipeline(&self.bloom_pipes[1]);
            for i in 1..levels {
                pass.set_bind_group(0, &bgs[i], &[]);
                pass.dispatch_workgroups(sizes[i].0.div_ceil(8), sizes[i].1.div_ceil(8), 1);
            }
            pass.set_pipeline(&self.bloom_pipes[2]);
            for (k, i) in (0..levels - 1).rev().enumerate() {
                pass.set_bind_group(0, &bgs[levels + k], &[]);
                pass.dispatch_workgroups(sizes[i].0.div_ceil(8), sizes[i].1.div_ceil(8), 1);
            }
        }
    }
}

/// One water supply for surface shading and the local drain solver.
fn surface_water(o: &SkyOptions, w: &eo_sky::WeatherState, elapsed_s: f64) -> (f64, f64) {
    match o.wet_override {
        Some(v) => {
            let v = (v as f64).clamp(0.0, 1.0);
            (v, if v <= 0.0 { 0.0 } else { (v * 0.72).clamp(0.0, 0.72) })
        }
        None if (crate::pbr_pipeline::puddle_shore() || crate::pbr_pipeline::standing_water()) && matches!(o.weather, WeatherMode::Preset(_)) => {
            (w.wetness, eo_sky::weather::preset_pool(w.puddle_fill, w.rain_mm_h, elapsed_s))
        }
        None => (w.wetness, w.puddle_fill),
    }
}

/// Apply an explicit `--wet <0..1>` override onto a `WeatherState` without forcing rainfall.
fn apply_wet_override(o: &SkyOptions, mut w: eo_sky::WeatherState) -> eo_sky::WeatherState {
    if let Some(v) = o.wet_override {
        let v = (v as f64).clamp(0.0, 1.0);
        w.wetness = v;
        w.puddle_fill = if v <= 0.0 { 0.0 } else { (v * 0.72).clamp(0.0, 0.72) };
    }
    w
}

/// (`--fog-sea`) the fog weather's dome energy relative to a clear sky's: the sun's light
/// scattered down through the bank adds to the sky's own.
const FOG_SEA_BRIGHTNESS: f64 = 1.35;

/// The weather in force for options and a world clock.
pub fn weather_of(o: &SkyOptions, world_s: f64) -> eo_sky::WeatherState {
    let w = match o.weather {
        // the preset carries the world clock's game day, so a clear day's sky
        // (eo-sky `clouds::sky_state`) is drawn afresh each game day in live play
        WeatherMode::Preset(k) => eo_sky::weather::preset_at(k, world_s),
        WeatherMode::Schedule => eo_sky::weather::state_at(o.seed, world_s),
    };
    let mut w = w;
    // (`--fog-sea`) a fog bank a hundred metres or two deep passes most of the daylight
    // (optical depth about 1 over the street): the fog bucket's dome, 0.62 of a clear
    // sky's, left the air and the ground under it dark grey.
    let sea = crate::natural_sky::fog_sea() as f64;
    if sea > 0.0 && w.kind == eo_sky::Kind::Fog {
        w.profile.brightness += (FOG_SEA_BRIGHTNESS - w.profile.brightness).max(0.0) * sea;
    }
    apply_wet_override(o, w)
}

/// A key that changes when the weather changes enough to rebuild the look
/// frame (the JS regrades when wetness moves by 0.02).
/// the key on the clouds at a setting sun (deep orange, ~1.3 x the rig's key at +3 deg).
/// the atmosphere tables' scale in the look's units: the sky's
/// radiance per unit solar illuminance x this puts a clear noon zenith at the
/// JS dome's luminance (~0.15). The aerosol density over the standard
/// atmosphere's (coastal marine air, ~25-40 km visibility in clear weather),
/// and the sun's scale on the clouds (the rig's noon key, ~7).
pub const ATMO_SKY_SCALE: f64 = 11.0;
/// the volume's resolution divisor (1: full resolution; the half-resolution volume was 2).
pub const VOL_DIV: u32 = 2;
/// the sun's key light reaching the ground through the atmosphere, past the rig's
/// horizon envelope (the pinned `key_envelope` is 0 at 0 deg, so at 19.1 h the sea had no
/// glint under a sun the sky still draws): the rig table's unenveloped key x the direct
/// beam at the refracted elevation (Bennett), reddened by Rayleigh over the air mass, x the
/// weather's mean beam. rgb in key units, w the refracted elevation's sine.
pub fn sun_glint(hour: f64, beam: f64) -> [f32; 4] {
    use eo_look::rig;
    let alt = eo_look::sun::sun_direction(hour).altitude_deg;
    let a = alt.max(-1.5);
    let app = alt + 1.0 / ((a + 7.31 / (a + 4.4)).to_radians()).tan() / 60.0;
    if app <= -0.27 {
        return [0.0; 4];
    }
    // the unenveloped key of the nearest rig row with the sun up
    let mut best = (f64::MAX, 0.0, [1.0, 1.0, 1.0]);
    for r in rig::table() {
        let s = eo_look::sun::sun_direction(r.hour).altitude_deg;
        let e = rig::key_envelope(s) * rig::direct_beam_transmittance(s);
        let dh = (r.hour - hour).abs();
        if e > 0.02 && dh < best.0 {
            best = (dh, r.sun_intensity / e, r.sun_color);
        }
    }
    let e0 = app.max(0.0);
    let am = 1.0 / (e0.to_radians().sin() + 0.50572 * (e0 + 6.07995).powf(-1.6364));
    let t = 0.7f64.powf(am.powf(0.678)) * smoothstep_f(-0.27, 0.27, app);
    let ray = [5.802e-3, 13.558e-3, 33.1e-3];
    let g = (-ray[1] * 8.0 * am).exp();
    let c = [0, 1, 2].map(|i| best.2[i] * (-ray[i] * 8.0 * am).exp() / g.max(1e-9));
    let k = best.1 * t * beam;
    [(c[0] * k) as f32, (c[1] * k) as f32, (c[2] * k) as f32, app.to_radians().sin() as f32]
}

/// `--smooth-time`: `sun_glint` with the rig's unenveloped key taken between
/// the two rows with the sun up either side of the hour, linear in the hour,
/// instead of from the nearest one (which stepped at each row's midpoint).
pub fn sun_glint_smooth(hour: f64, beam: f64) -> [f32; 4] {
    use eo_look::rig;
    let alt = eo_look::sun::sun_direction(hour).altitude_deg;
    let a = alt.max(-1.5);
    let app = alt + 1.0 / ((a + 7.31 / (a + 4.4)).to_radians()).tan() / 60.0;
    if app <= -0.27 {
        return [0.0; 4];
    }
    // the rows with the sun up (as `sun_glint`'s), the nearest before and after the hour.
    let (mut before, mut after): (Option<(f64, f64, [f64; 3])>, Option<(f64, f64, [f64; 3])>) = (None, None);
    for r in rig::table() {
        let s = eo_look::sun::sun_direction(r.hour).altitude_deg;
        let e = rig::key_envelope(s) * rig::direct_beam_transmittance(s);
        if e <= 0.02 {
            continue;
        }
        let row = (r.hour, r.sun_intensity / e, r.sun_color);
        if r.hour <= hour && before.is_none_or(|b| r.hour > b.0) {
            before = Some(row);
        }
        if r.hour >= hour && after.is_none_or(|b| r.hour < b.0) {
            after = Some(row);
        }
    }
    let best = match (before, after) {
        (Some(b), Some(n)) if n.0 > b.0 => {
            let t = (hour - b.0) / (n.0 - b.0);
            (b.1 + (n.1 - b.1) * t, [0, 1, 2].map(|i| b.2[i] + (n.2[i] - b.2[i]) * t))
        }
        (Some(b), _) => (b.1, b.2),
        (None, Some(n)) => (n.1, n.2),
        (None, None) => (0.0, [1.0, 1.0, 1.0]),
    };
    let e0 = app.max(0.0);
    let am = 1.0 / (e0.to_radians().sin() + 0.50572 * (e0 + 6.07995).powf(-1.6364));
    let t = 0.7f64.powf(am.powf(0.678)) * smoothstep_f(-0.27, 0.27, app);
    let ray = [5.802e-3, 13.558e-3, 33.1e-3];
    let g = (-ray[1] * 8.0 * am).exp();
    let c = [0, 1, 2].map(|i| best.1[i] * (-ray[i] * 8.0 * am).exp() / g.max(1e-9));
    let k = best.0 * t * beam;
    [(c[0] * k) as f32, (c[1] * k) as f32, (c[2] * k) as f32, app.to_radians().sin() as f32]
}

fn smoothstep_f(a: f64, b: f64, x: f64) -> f64 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

pub const ATMO_HAZE: f64 = 0.55; // aerosol density scale; at 0.8 the long horizontal path drew a clipped white band ~1.5 deg tall along the horizon ~30 deg either side of a low sun
pub const ATMO_CLOUD_SUN: f64 = 12.0; // 12 (8): a sunlit cumulus face was 1-1.9 x the sky beside it
/// the aerosol extinction of clear coastal air at the ground for the
/// aerial perspective, per km (visibility ~ 3.912 / (0.06 + Rayleigh 0.013) ~ 55
/// km: San Francisco's clear-day 30-60 km); thinning with height (400 m).
pub const AP_HAZE_PER_KM: f64 = 0.06;

pub const SUNSET_CLOUD_KEY: [f64; 3] = [2.6, 1.0, 0.32];

/// `--smooth-time`: the sun altitudes (degrees) between which the clouds hand
/// their light over from the sun to the moon's key (`SkyUniform::sun_rad.w`).
/// Without the option they switch when the moon takes the ground's key, about
/// 0.2 deg before the sun sets, while every deck is still sunlit through the
/// atmosphere (a step on every cloud). The Earth's shadow stands about
/// R (sec(depression) - 1) over the ground: 1 km at -1 deg, 9 km at -3 deg,
/// 16 km at -4 deg, so by -4 deg no deck sees the sun.
pub const CLOUD_MOON_HANDOVER_DEG: [f64; 2] = [-1.0, -4.0];

/// `--smooth-time`: a weather change recuts the histories only when its severity
/// or wetness moved this many `weather_key` steps (1/50 each, so 0.1) between two
/// updates, or its kind changed: a preset switched, not a schedule drifting.
pub const WEATHER_RECUT_STEPS: i64 = 5;
const LOOK_RECUT_FRAMES: u32 = 2;

/// (`--look cinematic`, stage L1) the lamp glare's parameters in the sky
/// uniform's `bloom_w` (sky_fx.wgsl `fx_glare`): its energy share, its longest
/// ray in pixels of a frame `out_h` lines high, the EV (threshold-bright pixels'
/// worth of light, log2) it starts at, and minus its EV range (negative: the
/// look's mark; the default's weights there are positive).
pub fn glare_params(out_h: u32) -> [f32; 4] {
    use eo_look::cinematic::grade as g;
    [g::CINE_GLARE_SHARE as f32, (g::CINE_GLARE_LENGTH_PX * out_h.max(1) as f64 / 1080.0) as f32, g::CINE_GLARE_EV[0] as f32, -((g::CINE_GLARE_EV[1] - g::CINE_GLARE_EV[0]) as f32)]
}

pub fn weather_key(w: &eo_sky::WeatherState) -> (i64, i64, i64) {
    ((w.severity * 50.0).round() as i64, (w.wetness * 50.0).round() as i64, w.kind as i64)
}

#[cfg(test)]
mod agents_bound_tests {
    /// New window lights or a new props tile leave the cars in the frame's light numbers.
    #[test]
    fn a_group_to_be_built_again_keeps_the_agents_count() {
        let mut b = super::AgentsBound { count: Some(212), group: Some(()) };
        b.stale();
        assert_eq!((b.count, b.group), (Some(212), None));
        let sky = include_str!("sky.rs");
        assert!(!sky.contains(concat!("agents_bg", " = None")), "nothing but the agents' own absence takes the count away");
    }
}

#[cfg(test)]
mod continuous_weather_tests {
    use super::*;

    /// What runs on the clock takes the sustained wind with the continuous weather, the
    /// gusting wind without it; a preset's is the same either way.
    #[test]
    fn the_clock_wind_is_the_sustained_wind() {
        let on = SkyOptions { weather: WeatherMode::Schedule, ..SkyOptions::default() };
        let off = SkyOptions { continuous_weather: false, ..on };
        assert!(on.continuous_weather, "on by default");
        let seed = eo_sky::world_seed();
        let mut c = eo_sky::weather::ContinuousSchedule::new(seed);
        let mut winds = vec![];
        for i in 0..120 {
            let w = c.state(8100.0 + i as f64 / 10.0);
            assert_eq!(clock_wind(&off, &w), (w.wind, w.gust));
            let (wind, gust) = clock_wind(&on, &w);
            assert_eq!(gust, 1.0);
            for k in 0..2 {
                assert!((wind[k] * w.gust - w.wind[k]).abs() < 1e-12);
            }
            winds.push(wind);
        }
        // in a settled rung the sustained wind holds while the gust moves the wind in force
        assert!(winds.windows(2).all(|p| (p[0][0] - p[1][0]).abs() < 1e-12), "{:?}", &winds[..3]);
        for k in [eo_sky::Kind::Clear, eo_sky::Kind::Rain, eo_sky::Kind::Storm] {
            let w = weather_of(&SkyOptions { weather: WeatherMode::Preset(k), ..on }, 8100.5);
            assert_eq!(clock_wind(&on, &w), clock_wind(&off, &w), "{k:?}");
        }
        // the options' weather: the continuous state at the instant, the whole second's without it
        let w = c.state(8100.5);
        assert_eq!(weather_of(&off, 8100.0).gust, eo_sky::weather::state_at(seed, 8100.0).gust);
        assert_ne!(w.gust, eo_sky::weather::state_at(seed, 8100.0).gust);
    }
}

#[cfg(test)]
mod lamp_map_tests {
    use super::*;

    #[test]
    fn the_shaders_lamp_map_constants_are_the_bakes() {
        let src = crate::wgsl!("look_light.wgsl");
        for (k, v) in [("LK_LAMP_MAP_SIZE", LAMP_MAP_SIZE as f32), ("LK_LAMP_MAP_TEXEL_M", LAMP_MAP_TEXEL_M), ("LK_LAMP_MAP_ORIGIN_M", LAMP_MAP_ORIGIN_M)] {
            assert!(src.contains(&format!("const {k}: f32 = {v:?};")), "{k} is not {v}");
        }
    }

    #[test]
    fn source_lighting_lamp_map_storage_matches_live_unit_switch() {
        let single = LampMapLayout::new(true, true, false);
        let dual = LampMapLayout::new(true, true, true);
        for layout in [single, LampMapLayout::new(true, false, true), LampMapLayout::new(true, false, false)] {
            assert_eq!(layout.format(), wgpu::TextureFormat::R16Float);
            assert_eq!(layout.row_bytes(), 6144);
            assert_eq!(layout.bytes(), 18 << 20);
        }
        assert_eq!(dual.format(), wgpu::TextureFormat::Rg16Float);
        assert_eq!(dual.row_bytes(), 12288);
        assert_eq!(dual.bytes() - single.bytes(), 18 << 20);
        let off = LampMapLayout::new(false, true, true);
        assert_eq!(off.format(), wgpu::TextureFormat::R16Float);
        assert_eq!(off.bytes(), 2);
    }

    #[test]
    fn point_omni_registration_preserves_candela_and_authored_cones() {
        let lamp = LampLight {
            pos: [2., 3., 4.], candela: 4., color: [1., 0.5, 0.25], range: 4.,
            dir: [0., -1., 0.], kind: LampKind::Point, ..Default::default()
        };
        let sources = GpuLight::editor_sources(vec![GpuLight::registered(&lamp)]).unwrap();
        assert_eq!(&*sources, &[GpuLight {
            pos: [2., 3., 4.], intensity: 4., color: [1., 0.5, 0.25], range: 4.,
            dir: [0., -1., 0.], cos_outer: -2., cos_inner: -1., kind: 2, size: 0., pad: REGISTERED_MARK,
        }]);
        for (kind, tag) in [(LampKind::Point, 2), (LampKind::Street, 3), (LampKind::Headlight, 1)] {
            for (outer, inner) in [(-1., 0.), (0., 0.6), (0., f64::from(f32::EPSILON)), (0.5, 1.)] {
                let gpu = GpuLight::registered(&LampLight {
                    kind, cos_outer: outer, cos_inner: inner, ..lamp
                });
                assert_eq!((gpu.kind, gpu.cos_outer, gpu.cos_inner), (tag, outer as f32, inner as f32));
            }
        }
    }

    #[test]
    fn lumen_world_cache_editor_sources_match_the_registered_light_precision() {
        let source = |x, cd, color, range| {
            let lamp = LampLight {
                pos: [x, 4., 3.], candela: cd, range, color, dir: [0., -1., 0.],
                kind: LampKind::Point, ..Default::default()
            };
            GpuLight::editor_sources(vec![GpuLight::registered(&lamp)])
        };
        let live = source(100., 200., [1.; 3], 8.);
        assert!(live.is_some());
        assert_eq!(live, source(100. + 1e-9, 200., [1.; 3], 8.));
        assert_ne!(live, source(101., 200., [1.; 3], 8.));
        assert!(source(100., 0., [1.; 3], 8.).is_none());
        assert!(source(100., 200., [0.; 3], 8.).is_none());
        assert!(source(100., 200., [1.; 3], 0.).is_none());
    }

    #[test]
    fn source_lighting_filters_failed_and_disconnected_lamp_pools() {
        // Texel centres, disjoint footprints. The second street unit has a
        // failed-cell variate of 0.0064572096, below the 2% failure cutoff.
        let lamp = |x| LampLight {
            pos: [x, 8., 4.], candela: 1920., color: [1.; 3], range: 27.2,
            dir: [0., -1., 0.], cos_outer: 75f64.to_radians().cos(),
            cos_inner: 60f64.to_radians().cos(), kind: LampKind::Street,
        };
        let lamps = [
            lamp(4.), lamp(164.),
            LampLight { color: [0.; 3], ..lamp(324.) },
            LampLight { range: 0., ..lamp(484.) },
            LampLight { candela: 0., ..lamp(644.) },
            LampLight { color: [0.25; 3], ..lamp(804.) },
        ];
        assert_eq!(fallback_lamp_seed(lamps[0].pos), 2_203_747_213);
        assert_eq!(fallback_lamp_seed(lamps[1].pos), 3_805_875_415);
        let feet = |source, units| {
            let layout = LampMapLayout::new(true, source, units);
            let map = bake_lamp_map_for(&lamps, source, layout);
            assert_eq!(map.len() * 2, layout.bytes() as usize, "packed half upload");
            let read = |channel: usize| lamps.map(|l| {
                let cell = |p: f64| ((p as f32 - LAMP_MAP_ORIGIN_M) / LAMP_MAP_TEXEL_M) as usize;
                let texel = cell(l.pos[2]) * layout.side as usize + cell(l.pos[0]);
                map[texel * layout.channels() as usize + channel]
            });
            (read(0), layout.unit_channel.then(|| read(1)))
        };
        // Legacy map ignores both unit failures and disconnected records.
        assert_eq!(feet(false, true), ([30., 30., 30., 30., 0., 30.], None));
        let nominal = [30., 30., 0., 0., 0., 7.5];
        assert_eq!(feet(true, false), (nominal, None));
        // Both toggles read these very same texels, without re-registration.
        let (red, green) = feet(true, true);
        assert_eq!(red, nominal);
        let night = green.unwrap();
        assert!((night[0] - 30. * 0.82387216).abs() < 1e-5);
        assert_eq!(night[1..5], [0.; 4]);
        assert!((night[5] - 7.5 * 1.06333215).abs() < 1e-5);

        for l in &lamps[2..5] {
            let g = GpuLight::for_gather(l, true);
            assert_eq!((g.intensity, g.size), (0., 0.), "spread revived {l:?}");
        }
        let old = GpuLight::for_gather(&lamps[3], false);
        assert_eq!((old.intensity, old.size), (1920., 8.));
        // Do not scale or drop the valid near records. GPU lu_factor
        // decides their individual switching time with the current sky.
        for l in &lamps[..2] {
            let g = GpuLight::for_gather(l, true);
            assert_eq!((g.intensity, g.size), (1920., 8.));
        }
    }

    #[test]
    fn source_lighting_far_schedule_uses_one_population_scale() {
        use eo_sky::lamp_units::{factor, population_on};
        let p = [4., -0.5, -8.].map(|alt| population_on(alt, 1.));
        assert!(p[0] == 0. && p[1] > 0. && p[1] < 1. && p[2] == 1.);
        let gain = |share| lamp_map_spare(0.5, share, false, false);
        let day = gain(p[0]);
        let dusk = gain(p[1]);
        let night = gain(p[2]);
        assert_eq!(day, [0.; 4]);
        assert!(night[3] > 0. && dusk[3] > 0.);
        for c in 0..3 {
            assert!(night[c] > 0.);
            assert!((dusk[c] - night[c] * p[1] as f32).abs() < 1e-6);
        }
        for share in p {
            assert_eq!(factor(fallback_lamp_seed([164., 8., 4.]), share), 0.);
        }
    }

    #[test]
    fn a_lamps_pool_lands_in_the_map_at_its_foot() {
        let h = 8.84;
        let l = LampLight { pos: [100.0, h, -40.0], candela: eo_sky::photometry::nadir_candela_for_pool(h), color: [1.0; 3], range: h * 2.6, dir: [0.0, -1.0, 0.0], cos_outer: 75f64.to_radians().cos(), cos_inner: 60f64.to_radians().cos(), kind: LampKind::Street };
        let map = bake_lamp_map(&[l]);
        let n = LAMP_MAP_SIZE as usize;
        let at = |x: f32, z: f32| map[((z - LAMP_MAP_ORIGIN_M) / LAMP_MAP_TEXEL_M) as usize * n + ((x - LAMP_MAP_ORIGIN_M) / LAMP_MAP_TEXEL_M) as usize];
        let foot = at(100.0, -40.0);
        assert!(foot > 20.0 && foot < 40.0, "the pool's nadir near the RP-8 peak (30 lx): {foot}");
        assert!(at(116.0, -40.0) > 2.0 && at(116.0, -40.0) < foot, "16 m out lit, less: {}", at(116.0, -40.0));
        assert_eq!(at(160.0, -40.0), 0.0, "past the reach, dark");
    }
}

#[cfg(test)]
mod market_lights_tests {
    use wgpu::naga;

    /// (`--supermarket`) The gather's uniform with the market's row is the CPU's, and without its
    /// code the bytes written stop where the shader's struct ends (the write as before).
    #[test]
    fn the_light_params_are_the_gathers() {
        let f = crate::look::ShaderFeatures { supermarket: true, ..crate::look::ShaderFeatures::ALL };
        let src = crate::look::with_shader_features(f, || {
            format!("{}\n{}\nconst LT_TILE_M: f32 = 1.0;\n{}{}", crate::wgsl!("sky_common.wgsl"), super::sea_wgsl(), crate::shop_lights::wgsl() + &super::cine_lamps_wgsl(true) + &super::night_photometry_wgsl() + &super::lamp_bounce_wgsl() + &super::lamp_units_wgsl(), crate::look::sf_select(&crate::light_list::source(crate::wgsl!("sky_lights.wgsl"))))
        });
        let m = naga::front::wgsl::parse_str(&src).unwrap_or_else(|e| panic!("{}", e.emit_to_string(&src)));
        let (_, ty) = m.types.iter().find(|(_, t)| t.name.as_deref() == Some("LtParams")).expect("LtParams");
        let naga::TypeInner::Struct { span, .. } = ty.inner else { panic!() };
        assert_eq!(span as usize, std::mem::size_of::<super::LtParams>());
        let off = crate::look::with_shader_features(crate::look::ShaderFeatures::ALL, || crate::look::sf_select(&crate::light_list::source(crate::wgsl!("sky_lights.wgsl"))));
        assert!(!off.contains("interior: vec4<f32>"));
        assert_eq!(std::mem::offset_of!(super::LtParams, interior) + 16, std::mem::size_of::<super::LtParams>(), "the row is last");
    }
}

#[cfg(test)]
mod night_lights_core_tests {
    use super::*;
    use wgpu::naga;

    #[test]
    fn far_lamps_follow_the_uploaded_sprite_and_street_light_levels() {
        let mut u = SkyUniform::zeroed();
        let mut options = SkyOptions::off();
        options.lights = true;
        options.sprites = true;
        u.flags[0] = options.bits();
        u.twi[3] = 1.0;
        assert!(!u.far_lamps_live(), "tunnel lights alone do not light the streets");
        u.night[0] = f32::EPSILON;
        assert!(u.far_lamps_live(), "keep even the first hint of dusk");
        u.night[0] = 1.0;
        assert!(u.far_lamps_live());
        options.sprites = false;
        u.flags[0] = options.bits();
        assert!(!u.far_lamps_live(), "lamp pools can remain on without sprites");
    }

    fn validate_gather(f: crate::look::ShaderFeatures) -> naga::Module {
        let src = crate::look::with_shader_features(f, || {
            format!(
                "{}\n{}\nconst LT_TILE_M: f32 = 1.0;\n{}{}",
                crate::wgsl!("sky_common.wgsl"),
                sea_wgsl(),
                crate::shop_lights::wgsl()
                    + &cine_lamps_wgsl(f.cinematic)
                    + &night_photometry_wgsl()
                    + &lamp_bounce_wgsl()
                    + &lamp_units_wgsl(),
                crate::look::sf_select(&crate::light_list::source(crate::wgsl!("sky_lights.wgsl")))
            )
        });
        let m = naga::front::wgsl::parse_str(&src).unwrap_or_else(|e| panic!("{}", e.emit_to_string(&src)));
        naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
            .validate(&m)
            .unwrap_or_else(|e| panic!("{e:?}"));
        m
    }

    /// Wave 0 regression guard: `LtModel` (144 B) and `LtAgent` (64 B) in `sky_lights.wgsl`
    /// MUST match `eo_agents::GpuModel` and `eo_agents::GpuAgent` byte-for-byte, and every
    /// gather/rank/cluster/streak entry point validates cleanly across medium/high/hyper permutations.
    #[test]
    fn lt_model_and_agent_structs_match_cpu_layouts() {
        let perms = [
            crate::look::ShaderFeatures::NONE,
            crate::look::ShaderFeatures::ALL,
            crate::look::ShaderFeatures {
                source_lighting: true,
                lamp_ownership: true,
                ..crate::look::ShaderFeatures::ALL
            },
            crate::look::ShaderFeatures {
                cinematic: true,
                lamp_streaks: true,
                rear_lamps: true,
                signal_spill: true,
                lamp_bounce: true,
                lamp_units: true,
                luminaires: true,
                night_photometry: true,
                ..crate::look::ShaderFeatures::ALL
            },
            crate::look::ShaderFeatures {
                cinematic: true,
                lamp_streaks: true,
                car_lamps: true,
                car_signals: true,
                supermarket: true,
                ..crate::look::ShaderFeatures::ALL
            },
        ];
        for f in perms {
            let m = validate_gather(f);
            let span_of = |name: &str| -> usize {
                let (_, ty) = m.types.iter().find(|(_, t)| t.name.as_deref() == Some(name)).unwrap_or_else(|| panic!("missing struct {name}"));
                let naga::TypeInner::Struct { span, .. } = ty.inner else { panic!("{name} not struct") };
                span as usize
            };
            let lt_bytes = if f.supermarket || f.interior_volumes_active() { std::mem::size_of::<LtParams>() } else { std::mem::offset_of!(LtParams, interior) };
            assert_eq!(span_of("LtParams"), lt_bytes, "gather must see the same editor and optional interior rows as the upload");
            assert!(m.entry_points.iter().any(|e| e.name == "lights_lamps"));
            assert_eq!(span_of("LtModel"), std::mem::size_of::<eo_agents::GpuModel>(), "LtModel byte stride must match GpuModel (144 B)");
            assert_eq!(span_of("LtAgent"), std::mem::size_of::<eo_agents::GpuAgent>(), "LtAgent byte stride must match GpuAgent (64 B)");
            assert_eq!(span_of("SkyLight"), std::mem::size_of::<GpuLight>(), "SkyLight byte stride must match GpuLight (64 B)");
            assert_eq!(span_of("ShopLamp"), std::mem::size_of::<crate::shop_lights::GpuShopLight>(), "ShopLamp byte stride must match GpuShopLight (64 B)");
            assert!(m.entry_points.iter().any(|e| e.name == "lights_rank"), "deterministic lights_rank entry point present");
            assert!(m.entry_points.iter().any(|e| e.name == "lights_cluster"), "lights_cluster entry point present");
        }
    }

    #[test]
    fn standing_water_supply_slows_near_capacity_and_honours_dry_overrides() {
        crate::pbr_pipeline::with_mask(crate::pbr_pipeline::BIT_STANDING_WATER, || {
            let mut previous = 0.;
            for kind in [eo_sky::Kind::LightRain, eo_sky::Kind::Rain, eo_sky::Kind::HeavyRain] {
                let o = SkyOptions { weather: WeatherMode::Preset(kind), ..SkyOptions::default() };
                let w = weather_of(&o, 0.);
                let fill = |seconds| surface_water(&o, &w, seconds).1;
                assert_eq!(fill(0.), 0.);
                assert!(fill(60.) > previous && fill(60.) < fill(120.));
                assert!(fill(120.) - fill(60.) < fill(60.));
                assert!(fill(3600.) <= w.puddle_fill);
                previous = fill(60.);
                let dry = SkyOptions { wet_override: Some(0.), ..o };
                assert_eq!(surface_water(&dry, &w, 3600.), (0., 0.));
            }
        });
    }

    #[test]
    fn wet_override_controls_wetness_and_puddles_without_forcing_rain() {
        let clear = weather_of(&SkyOptions { weather: WeatherMode::Preset(eo_sky::Kind::Clear), wet_override: Some(0.8), ..SkyOptions::default() }, 0.0);
        assert!((clear.wetness - 0.8).abs() < 1e-6);
        assert!(clear.puddle_fill > 0.5 && clear.puddle_fill <= 0.72);
        assert_eq!(clear.rain_mm_h, 0.0, "--wet must not force rainfall");

        let dry_rain = weather_of(&SkyOptions { weather: WeatherMode::Preset(eo_sky::Kind::Rain), wet_override: Some(0.0), ..SkyOptions::default() }, 0.0);
        assert_eq!(dry_rain.wetness, 0.0, "--wet 0.0 clears wetness even in rain");
        assert_eq!(dry_rain.puddle_fill, 0.0);

        let default_clear = weather_of(&SkyOptions { weather: WeatherMode::Preset(eo_sky::Kind::Clear), ..SkyOptions::default() }, 0.0);
        assert_eq!(default_clear.wetness, 0.0);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use wgpu::naga;

    /// A lamp's face keeps the day's units by day, takes its lamp's at night, and never dims.
    #[test]
    fn a_lamps_face_follows_its_lamp_into_the_night() {
        let day = 1.0 / eo_look::phys::lux_per_unit();
        assert_eq!(lamp_face_gain(day * 900.0, 0.0, 0.0), 1.0);
        assert!((lamp_face_gain(day * 900.0, 1.0, 0.2) - 900.0).abs() < 0.1);
        assert!((lamp_face_gain(day * 900.0, 0.0, 0.5) - 30.0).abs() < 0.1);
        assert_eq!(lamp_face_gain(day * 0.5, 1.0, 1.0), 1.0);
    }

    #[test]
    fn source_transport_matches_the_continuous_deck_and_clear_limits() {
        let wx = eo_sky::weather::preset(eo_sky::Kind::Overcast);
        let measured = eo_sky::night::deck_mean_beam(&wx, 65.) as f32;
        let analytic = (-5.0_f32 / 65.0_f32.to_radians().sin()).exp();
        assert!((transport_beam(0.86, true, measured, 65.) - analytic).abs() < 1e-6);
        assert_eq!(transport_beam(0., true, measured, 65.), 1.);
        assert_eq!(transport_beam(0.75, true, measured, 65.), 1.);
        assert_eq!(transport_beam(1., true, measured, -2.), 1., "do not dim moonlight");
        for (cover, deck_sun) in [(0.80, true), (0.85, false)] {
            assert!((transport_beam(cover, deck_sun, measured, 65.) - (1. + measured) * 0.5).abs() < 1e-6);
        }
    }

    fn validate_wgsl(label: &str, src: &str) -> (naga::Module, naga::valid::ModuleInfo) {
        let m = naga::front::wgsl::parse_str(src).unwrap_or_else(|e| panic!("{label}:\n{}", e.emit_to_string(src)));
        let info = naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
            .validate(&m)
            .unwrap_or_else(|e| panic!("{label}: {e:?}"));
        #[cfg(target_os = "macos")]
        {
            let opts = naga::back::msl::Options { lang_version: (2, 4), ..Default::default() };
            naga::back::msl::write_string(&m, &info, &opts, &naga::back::msl::PipelineOptions::default())
                .unwrap_or_else(|e| panic!("{label} MSL: {e:?}"));
        }
        (m, info)
    }

    #[test]
    fn cloud_lab_follows_the_clear_weather_weight_and_parent_switches() {
        let mut clear = eo_sky::weather::preset(eo_sky::Kind::Clear);
        let on = SkyOptions { cloud_lab: true, ..SkyOptions::default() };
        assert_eq!(on.cloud_lab_weight(&clear), 1.0);
        for off in [
            SkyOptions::default(),
            SkyOptions { clouds: false, ..on },
            SkyOptions { volumetric_clouds: false, ..on },
            SkyOptions { cloud_sculpt: false, ..on },
        ] {
            assert_eq!(off.cloud_lab_weight(&clear), 0.0);
        }
        for kind in [eo_sky::Kind::Marine, eo_sky::Kind::Overcast, eo_sky::Kind::Fog, eo_sky::Kind::Storm] {
            assert_eq!(on.cloud_lab_weight(&eo_sky::weather::preset(kind)), 0.0);
        }
        clear.profile.overcast = 0.2;
        assert!((on.cloud_lab_weight(&clear) - 0.5).abs() < 1e-6);
    }

    #[test]
    fn god_rays_and_marine_fog_default_off_for_medium_identity() {
        let def = SkyOptions::default();
        assert!(!def.god_rays, "god_rays must default false so medium is bit-identical");
        assert!(!def.marine_fog, "marine_fog must default false so medium is bit-identical");
        let off = SkyOptions::off();
        assert!(!off.god_rays && !off.marine_fog);
        let marine = weather_of(&SkyOptions { weather: WeatherMode::Preset(eo_sky::Kind::Marine), ..def }, 0.0);
        assert_eq!(marine.kind, eo_sky::Kind::Marine);
        assert!(marine.profile.marine > 0.0, "Marine preset must carry coastal marine-layer extinction");
    }

    /// (`--sky-fit`) the atmosphere tables' module as `SkyGpu::new` builds it (sky_common +
    /// sky_atmo + sky_atmo_luts) parses and validates; sky_atmo.wgsl's helpers enter the
    /// volume's module too (the test below).
    /// (`--deck-law`) the shader's constants are the ones computed from their sources.
    #[test]
    fn deck_law_constants_match_their_sources() {
        let src = crate::wgsl!("sky_volume.wgsl");
        let c = |name: &str| -> f64 {
            let i = src.find(&format!("const {name}: f32 = ")).unwrap_or_else(|| panic!("{name}"));
            let rest = &src[i + name.len() + 14..];
            rest[..rest.find(';').unwrap()].trim().parse().unwrap()
        };
        assert!((deck_law::k1() - deck_law::K1).abs() < 1e-4, "K1 {}", deck_law::k1());
        assert!((c("VOL_DECK_K1") - deck_law::k1()).abs() < 1e-4);
        assert_eq!((c("VOL_DECK_CIE_A"), c("VOL_DECK_CIE_B")), deck_law::CIE1);
        assert!((c("VOL_DECK_TAU") - deck_law::tau_mean()).abs() < 1e-3, "tau {}", deck_law::tau_mean());
        assert!((c("VOL_DECK_SIGMA") - deck_law::sigma()).abs() < 1e-4, "sigma {}", deck_law::sigma());
        assert_eq!(c("VOL_DECK_G"), deck_law::G);
        assert!((c("VOL_DECK_CELL_MEAN") - deck_law::cell_mean()).abs() < 2e-4, "cell mean {}", deck_law::cell_mean());
        // the standard's own shape: a third of the zenith at the horizon
        assert!((1.0 / deck_law::gradation_zenith() - 0.335).abs() < 0.001);
    }

    /// (`taa.x` 2, a fast clock) every texel a pixel is drawn from is this frame's: at 600 times
    /// real time the clock counts as fast, the march stands for the same pixel each frame and
    /// the reconstruction takes no history.
    #[test]
    fn at_600_times_speed_no_cloud_texel_is_older_than_one_frame() {
        for fps in [30.0, 60.0] {
            assert!(600.0 / fps / 3600.0 > CLOCK_FAST_H, "{fps}");
            assert!(1.0 / fps / 3600.0 < CLOCK_FAST_H, "real time, {fps}");
        }
        let (vol, recon) = (crate::wgsl!("sky_volume.wgsl"), crate::wgsl!("sky_recon.wgsl"));
        assert!(vol.contains("let off = select(vec2<i32>(0), offs[skyu.flags.y % 4u], sc == 2 && !clock_fast);"));
        assert!(recon.contains("if (skyu.taa.x > 1.5) {") && recon.contains("} else if (skyu.taa.y > 0.5) {"));
        let fast = &recon[recon.find("if (skyu.taa.x > 1.5) {").unwrap()..recon.find("} else if (skyu.taa.y > 0.5) {").unwrap()];
        assert!(!fast.contains("rc_prev"), "no history in the fast branch");
    }

    #[test]
    fn sky_atmo_luts_shader_validates() {
        let src = format!("{}\n{}\n{}", crate::wgsl!("sky_common.wgsl"), crate::wgsl!("sky_atmo.wgsl"), crate::wgsl!("sky_atmo_luts.wgsl"));
        let _ = validate_wgsl("sky_atmo_luts.wgsl", &src);
    }

    #[test]
    fn sky_volume_clouds_and_resolve_shaders_validate_and_respect_bindings() {
        let (vol_src, _) = crate::wgsl!("sky_volume.wgsl").split_once("// ---- noise module").expect("noise marker");
        for (name, f) in [
            ("none", crate::look::ShaderFeatures::NONE),
            ("all", crate::look::ShaderFeatures::ALL),
            (
                "high",
                crate::look::ShaderFeatures {
                    cinematic: true,
                    lx_bits: crate::look::LX_BIT_FAR_SHADOWS | crate::look::LX_BIT_LIT_FOG | crate::look::LX_BIT_SMOOTH_TIME,
                    ..crate::look::ShaderFeatures::ALL
                },
            ),
        ] {
            crate::look::with_shader_features(f, || {
                let common = crate::look::look_common_source();
                let vm_src = format!("{common}\n{vol_src}\n{}", crate::wgsl!("sky_clouds.wgsl"));
                let (vm, vinfo) = validate_wgsl(&format!("sky_volume+clouds ({name})"), &vm_src);
                for ep in ["vol_main", "cl_shadow_main", "cl_shadow_full_main", "cl_refl_main", "cl_refl_full_main", "cl_refl_down_main", "cl_light3d_main", "cl_light3d_full_main", "cl_light3d_down_main"] {
                    assert!(vm.entry_points.iter().any(|e| e.name == ep), "missing entry point {ep}");
                }
                // Verify compute entry points only touch bindings present in their BGLs.
                let allowed_shadow: &[u32] = &[0, 1, 3, 5, 12, 14, 15, 17, 21, 23, 24, 30];
                let allowed_ground: &[u32] = &[0, 1, 3, 5, 15, 17, 23, 24, 27, 30];
                let allowed_refl: &[u32] = &[0, 1, 5, 12, 13, 14, 15, 17, 18, 23, 24, 25, 28, 30];
                let allowed_rad: &[u32] = &[0, 1, 5, 15, 17, 23, 24, 29, 30];
                let allowed_rad_down: &[u32] = &[1, 28, 29];
                for (ep_name, allowed) in [
                    ("cl_shadow_main", allowed_shadow),
                    ("cl_shadow_full_main", allowed_shadow),
                    ("cl_ground_light_main", allowed_ground),
                    ("cl_ground_light_full_main", allowed_ground),
                    ("cl_refl_main", allowed_refl),
                    ("cl_refl_full_main", allowed_refl),
                    ("cl_light3d_main", allowed_rad),
                    ("cl_light3d_full_main", allowed_rad),
                    ("cl_light3d_down_main", allowed_rad_down),
                ] {
                    let idx = vm.entry_points.iter().position(|e| e.name == ep_name).unwrap();
                    let ep_info = vinfo.get_entry_point(idx);
                    for (handle, gv) in vm.global_variables.iter() {
                        if !ep_info[handle].is_empty() {
                            if let Some(rb) = &gv.binding {
                                assert!(
                                    rb.group == 0 && allowed.contains(&rb.binding),
                                    "{ep_name} ({name}) uses binding ({}, {}) not in its BGL {allowed:?}",
                                    rb.group,
                                    rb.binding
                                );
                            }
                        }
                    }
                }
                let rc_src = format!("{common}\n{}", crate::look::sf_select(crate::wgsl!("sky_recon.wgsl")));
                let (rcm, _) = validate_wgsl(&format!("sky_recon ({name})"), &rc_src);
                assert!(rcm.entry_points.iter().any(|e| e.name == "rc_main"));
                let rs_src = resolve_source(&common);
                let (rm, _) = validate_wgsl(&format!("sky_resolve ({name})"), &rs_src);
                assert!(rm.entry_points.iter().any(|e| e.name == "resolve_fs"));
            });
        }
        // Guard against regressions in our key Pillar 4C fixes:
        let resolve = crate::wgsl!("sky_resolve.wgsl");
        assert!(resolve.contains("rs_fallback_fog(dist, ray)"), "thin-geometry fallback fog must be wired in rs_volume");
        let clouds = crate::wgsl!("sky_clouds.wgsl");
        assert!(clouds.contains("vec3<f32>(1.16, 0.96, 0.62)"), "cl_refl altocumulus sunset tint must match sky_volume.wgsl");
    }

    /// (`--glass-reproject`) the resolve validates with the glass's reprojection in each TAA
    /// path (polish, legacy, with TAAU and the camera's resolve), and none of its code is in
    /// the shader without it.
    #[test]
    fn glass_reproject_validates_in_every_taa_path_and_is_absent_when_off() {
        use crate::look::ShaderFeatures as F;
        // (the polish path is compiled in beside the legacy one, which stays its runtime fallback)
        for (label, base, paths) in [
            ("legacy", F { glass_rt: true, ..F::ALL }, 1),
            ("polish", F { glass_rt: true, taa_polish: true, ..F::ALL }, 2),
            ("polish+taau+cam", F { glass_rt: true, taa_polish: true, taau: true, camera: true, camera_bits: crate::cine_post::CAM_BIT_RESOLVE, ..F::ALL }, 2),
        ] {
            let on = crate::look::with_shader_features(F { glass_reproject: true, ..base }, || crate::look::sf_select(crate::wgsl!("sky_resolve.wgsl")));
            assert_eq!(on.matches("rs_glass_history(h,").count(), paths, "{label}: every compiled TAA path reads it");
            assert!(on.contains("var rs_gb_n") && !on.contains("// sf:"), "{label}");
            let common = crate::look::with_shader_features(F { glass_reproject: true, ..base }, crate::look::look_common_source);
            let (m, _) = validate_wgsl(&format!("sky_resolve glass_reproject ({label})"), &format!("{common}\n{on}"));
            assert!(m.entry_points.iter().any(|e| e.name == "resolve_fs"), "{label}");
            let off = crate::look::with_shader_features(base, || crate::look::sf_select(crate::wgsl!("sky_resolve.wgsl")));
            assert!(!off.contains("rs_glass") && !off.contains("rs_gb_n"), "{label}: off, none of its code");
        }
    }

    #[test]
    fn history_uncover_is_compiled_into_the_tsr_resolve_and_off_until_asked() {
        let f = crate::look::ShaderFeatures { tsr: true, drs: true, taau: true, taa_polish: true, motion_vectors: true, ..crate::look::ShaderFeatures::ALL };
        crate::look::with_shader_features(f, || {
            let src = resolve_source(&crate::look::look_common_source());
            assert!(src.contains(&format!("& {}u) != 0u;\n        let left_by_mover", crate::look::P5_BIT_HISTORY_UNCOVER)));
            validate_wgsl("sky_resolve history_uncover", &src);
        });
    }

    #[test]
    fn pillar5_taa_polish_and_taau_validate_and_default_off() {
        let def = SkyOptions::default();
        assert!(!def.taa_polish && (def.render_scale - 1.0).abs() < 1e-6 && !def.rcas && !def.auto_exposure_v2 && !def.dof && !def.motion_blur && !def.bloom_karis && !def.deck_sun && !def.ground_light && !def.cloud_fringe);
        assert!(def.cloud_sculpt && def.spectral_sky, "cloud_sculpt and spectral_sky are active by default across modes");
        assert!(!def.needs_post_hdr(), "medium default must not allocate post_hdr");
        let off = SkyOptions::off();
        assert!(!off.taa_polish && (off.render_scale - 1.0).abs() < 1e-6 && !off.needs_post_hdr() && !off.deck_sun && !off.ground_light && !off.cloud_fringe && !off.cloud_sculpt && !off.spectral_sky);

        assert_eq!(taau_halton_phases(1.0), 8);
        assert_eq!(taau_halton_phases(0.75), 15);
        assert_eq!(taau_halton_phases(0.5), 32);

        for (label, f, expect_polish, expect_taau) in [
            ("medium/none", crate::look::ShaderFeatures::NONE, false, false),
            ("medium/all", crate::look::ShaderFeatures::ALL, false, false),
            ("taa_polish", crate::look::ShaderFeatures { taa_polish: true, ..crate::look::ShaderFeatures::ALL }, true, false),
            ("taau_only", crate::look::ShaderFeatures { taau: true, ..crate::look::ShaderFeatures::ALL }, false, true),
            ("taa_polish+taau+cam", crate::look::ShaderFeatures { taa_polish: true, taau: true, camera: true, camera_bits: crate::cine_post::CAM_BIT_RESOLVE, ..crate::look::ShaderFeatures::ALL }, true, true),
        ] {
            crate::look::with_shader_features(f, || {
                let common = crate::look::look_common_source();
                let selected = crate::look::sf_select(crate::wgsl!("sky_resolve.wgsl"));
                assert_eq!(selected.contains("let taa_polish_on"), expect_polish, "{label}");
                assert_eq!(selected.contains("let jit_px ="), expect_taau, "{label}");
                let src = resolve_source(&common);
                let (m, _) = validate_wgsl(&format!("sky_resolve ({label})"), &src);
                assert!(m.entry_points.iter().any(|e| e.name == "resolve_fs"), "{label}");
            });
        }
        // Validate city shader (`draw.wgsl` + `look_light.wgsl` + `street_pbr.wgsl`) with TAA_POLISH & TAAU.
        for (label, f, expect_spec_aa, expect_taau) in [
            ("city/medium", crate::look::ShaderFeatures::NONE, false, false),
            ("city/taa_polish", crate::look::ShaderFeatures { taa_polish: true, ..crate::look::ShaderFeatures::ALL }, true, false),
            ("city/taa_polish+taau+streetscape+market", crate::look::ShaderFeatures { taa_polish: true, taau: true, street_pbr: true, street: crate::look::WALK_RELIEF | crate::look::STREETSCAPE_LOOK, supermarket: true, ..crate::look::ShaderFeatures::ALL }, true, true),
        ] {
            crate::look::with_shader_features(f, || {
                let src = crate::look::city_shader_source();
                assert_eq!(src.contains("fn lk_spec_aa_rough"), expect_spec_aa, "{label}");
                assert_eq!(src.contains("fn taau_grad_scale"), expect_taau, "{label}");
                validate_wgsl(label, &src);
            });
        }
    }

    #[test]
    fn motion_vectors_reactive_taa_suppresses_specular_fireflies_and_validates() {
        use crate::look::ShaderFeatures as F;
        // Medium & --no-motion-vectors must strip every reactive/debug helper completely.
        for (label, f) in [
            ("medium/none", F::NONE),
            ("medium/all", F::ALL),
            ("taa_polish_no_mv", F { taa_polish: true, taau: true, camera: true, camera_bits: crate::cine_post::CAM_BIT_RESOLVE, ..F::ALL }),
        ] {
            let selected = crate::look::with_shader_features(f, || crate::look::sf_select(crate::wgsl!("sky_resolve.wgsl")));
            assert!(
                !selected.contains("rs_vel_debug") && !selected.contains("rs_reactive_alpha") && !selected.contains("rs_reactive_gamma"),
                "{label}: motion-vector reactive code must be absent when off"
            );
        }
        // Validate WGSL + macOS MSL across legacy, taa_polish, and taa_polish+taau+camera permutations.
        for (label, f) in [
            ("legacy+mv", F { motion_vectors: true, ..F::ALL }),
            ("wind+mv", F { foliage_velocity: true, motion_vectors: true, ..F::ALL }),
            ("wind+polish", F { foliage_velocity: true, taa_polish: true, motion_vectors: true, ..F::ALL }),
            ("polish+mv", F { taa_polish: true, motion_vectors: true, ..F::ALL }),
            ("polish+taau+cam+mv", F { taa_polish: true, taau: true, camera: true, camera_bits: crate::cine_post::CAM_BIT_RESOLVE, motion_vectors: true, ..F::ALL }),
        ] {
            crate::look::with_shader_features(f, || {
                let common = crate::look::look_common_source();
                let src = resolve_source(&common);
                assert!(src.contains("fn rs_reactive_alpha(") && src.contains("fn rs_reactive_gamma("), "{label}");
                let (m, _) = validate_wgsl(&format!("sky_resolve {label}"), &src);
                assert!(m.entry_points.iter().any(|e| e.name == "resolve_fs"), "{label}");
            });
        }

        // Execute the production WGSL helpers on the GPU to verify specular fireflies vs coherent motion.
        let opts = crate::GpuOptions::default();
        let ctx = match crate::GpuContext::new(crate::GpuContext::create_instance(&opts), None, opts) {
            Ok(ctx) => ctx,
            Err(e) if e.to_string().contains("no GPU adapter") => {
                eprintln!("SKIP reactive TAA GPU: {e}");
                return;
            }
            Err(e) => panic!("{e}"),
        };
        let resolve = crate::wgsl!("sky_resolve.wgsl");
        let helpers = &resolve[resolve.find("fn rs_reactive_gamma(").unwrap()..resolve.find("// sf:end\n\n@vertex").unwrap()];
        let src = format!(
            "@group(0) @binding(0) var<storage, read_write> out: array<f32, 6>;\n{helpers}\n\
            @compute @workgroup_size(1)\n\
            fn check_reactive_taa() {{\n\
                out[0] = rs_reactive_gamma(2.0, 0.05);\n\
                out[1] = rs_reactive_gamma(2.0, 0.85);\n\
                // 1-px white specular firefly (cur=0.67, 8 neighbors=0.20 -> m1=0.2522, sig9=0.1477)\n\
                out[2] = rs_reactive_alpha(0.06, 0.06, 0.45, 0.32, 0.67, 0.252222, 0.147692);\n\
                // 2-px grazing specular glint pair (2 px=0.67, 7 px=0.20 -> m1=0.3044, sig9=0.1955)\n\
                out[3] = rs_reactive_alpha(0.06, 0.06, 0.45, 0.25, 0.67, 0.304444, 0.195506);\n\
                // 3-px coherent rain streak at any angle (3 px=0.55, 6 px=0.20 -> m1=0.3167, sig9=0.1650)\n\
                out[4] = rs_reactive_alpha(0.06, 0.06, 0.45, 0.85, 0.55, 0.316667, 0.164992);\n\
                // 4-px coherent foreground foam patch (4 px=0.55, 5 px=0.20 -> m1=0.3556, sig9=0.1739)\n\
                out[5] = rs_reactive_alpha(0.06, 0.06, 0.45, 0.24, 0.55, 0.355556, 0.173916);\n\
            }}\n"
        );
        let d = &ctx.device;
        let module = d.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("sky_resolve_reactive_taa_test"),
            source: wgpu::ShaderSource::Wgsl(src.into()),
        });
        let pipeline = d.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: None, layout: None, module: &module, entry_point: Some("check_reactive_taa"),
            compilation_options: Default::default(), cache: None,
        });
        let size = 6 * 4;
        let out = d.create_buffer(&wgpu::BufferDescriptor {
            label: None, size, usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC, mapped_at_creation: false,
        });
        let read = d.create_buffer(&wgpu::BufferDescriptor {
            label: None, size, usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false,
        });
        let group = d.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None, layout: &pipeline.get_bind_group_layout(0),
            entries: &[wgpu::BindGroupEntry { binding: 0, resource: out.as_entire_binding() }],
        });
        let mut enc = d.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &group, &[]);
            pass.dispatch_workgroups(1, 1, 1);
        }
        enc.copy_buffer_to_buffer(&out, 0, &read, 0, size);
        ctx.queue.submit([enc.finish()]);
        let got: Vec<f32> = bytemuck::pod_collect_to_vec(&crate::read_mapped(&ctx, &read).unwrap());
        let [gamma_water, gamma_rain, a_firefly1, a_glint2, a_rain3, a_foam4] = [got[0], got[1], got[2], got[3], got[4], got[5]];
        assert!(gamma_water > 1.98, "low-reactive grazing water must keep wide variance box ({gamma_water})");
        assert!(gamma_rain < 1.30, "high-reactive rain streak must tighten variance box ({gamma_rain})");
        assert!(a_firefly1 <= 0.061, "1-px specular firefly must stay damped to baseline alpha ({a_firefly1})");
        assert!(a_glint2 < 0.085, "2-px specular glint pair must be strongly damped ({a_glint2})");
        assert!(a_rain3 > 0.34, "3-px coherent rain streak must stay responsive ({a_rain3})");
        assert!(a_foam4 > 0.11 && a_foam4 < 0.18, "4-px coherent foreground foam stays mildly crisper ({a_foam4})");
    }

    /// (`--far-haze`) the skyline aerial's day pull-back toward the sun only: the resolve
    /// validates with the switch's code in (and with the air and the lens beside it); off, the
    /// resolve's text is that of a feature set that never heard of the switch.
    #[test]
    fn the_far_haze_validates_and_is_as_before_without_it() {
        let play = crate::look::ShaderFeatures { aaa_buildings: crate::look::AAA_ALL, cinematic: true, camera: true, camera_bits: crate::cine_post::CAM_BITS_ALL, taa_polish: true, ..crate::look::ShaderFeatures::ALL };
        let resolve = |f: crate::look::ShaderFeatures| crate::look::with_shader_features(f, || format!("{}\n{}", crate::look::look_common_source(), crate::look::sf_select(crate::wgsl!("sky_resolve.wgsl"))));
        let base = resolve(play);
        assert_eq!(base, resolve(crate::look::ShaderFeatures { far_haze: false, far_filter: true, ..play }), "off: the resolve as before");
        assert!(base.contains("let w = near_skyline * day_a * clear_air;\n") && !base.contains("rs_far_pull_back"));
        for (label, f) in [("far haze", crate::look::ShaderFeatures { far_haze: true, ..play }), ("far haze + air lens", crate::look::ShaderFeatures { far_haze: true, air_lens: true, ..play })] {
            let on = resolve(f);
            assert!(on.contains("fn rs_far_pull_back(") && on.contains("return rs_far_pull_back(vol_in, w * sunward, sunward);"), "{label}");
            let (m, _) = validate_wgsl(&format!("sky_resolve ({label})"), &on);
            assert!(m.entry_points.iter().any(|e| e.name == "resolve_fs"), "{label}");
        }
        // the play look's medium: the measured clear day's column over its scale height is the
        // visibility the far haze draws away from the sun (Koschmieder, 2 % contrast), about 39 km
        let ext_km = eo_sky::frame::CLEAR_DAY_AOD_550 + 0.0137; // + Rayleigh at 550 nm (/km, sea level)
        let v_km = 3.912 / ext_km;
        assert!((36.0..42.0).contains(&v_km), "{v_km}");
    }

    /// (`--spectral-air`) the resolve's copies of the cinematic haze's height law equal the
    /// volume's; the volume, the resolve and the bridge wires validate with the law's bit read;
    /// and over the measured clear day the law moves the colours the way Koschmieder per channel
    /// does: the in-scatter bluer than the luminance law's near, the same at the horizon, and the
    /// light let through warmer.
    #[test]
    fn spectral_air_mirrors_the_volume_validates_and_follows_koschmieder() {
        let vol = crate::wgsl!("sky_volume.wgsl");
        let rs = crate::wgsl!("sky_resolve.wgsl");
        let wire = crate::wgsl!("landmarks_wire.wgsl");
        let konst = |src: &str, name: &str| -> f32 {
            let line = src.lines().find(|l| l.trim_start().starts_with(&format!("const {name}: f32 = "))).unwrap_or_else(|| panic!("{name}"));
            line.split('=').nth(1).unwrap().trim().trim_end_matches(';').parse().unwrap()
        };
        for (r, v) in [("RS_AIR_HAZE_DEAD_M", "VOL_CINE_HAZE_DEAD_M"), ("RS_AIR_HAZE_H_M", "VOL_CINE_HAZE_H_M"), ("RS_AIR_GOLDEN_GAIN", "VOL_CINE_GOLDEN_GAIN")] {
            assert_eq!(konst(rs, r), konst(vol, v), "{r} vs {v}");
        }
        for src in [vol, rs, wire] {
            assert!(src.contains("(u32(skyu.atmo_g.w + 0.5) & 16u) != 0u"), "the law's bit");
        }
        // the three-channel chroma correction: each shader's copy is the tables' (eo-look
        // `atmosphere::RGB_CHROMA`, sky_atmo.wgsl `AT_RGB_CHROMA`), and each law uses it
        let k = eo_look::atmosphere::RGB_CHROMA as f32;
        for (src, name) in [(vol, "VOL_AIR_RGB_CHROMA"), (rs, "RS_AIR_RGB_CHROMA"), (wire, "LM_AIR_RGB_CHROMA"), (crate::wgsl!("sky_atmo.wgsl"), "AT_RGB_CHROMA")] {
            assert_eq!(konst(src, name), k, "{name}");
        }
        assert!(vol.contains("ins_w = vol_spectral_air_ins(t, tl);"), "the volume's in-scatter");
        assert!(rs.contains("ins_w = rs_spectral_air_ins(exp(-tau), tl);"), "the resolve's in-scatter");
        assert!(rs.contains("(t - vec3<f32>(tlk)) * RS_AIR_RGB_CHROMA"), "the resolve's transmittance colour");
        assert!(wire.contains("(vec3<f32>(tl) - t) * LM_AIR_RGB_CHROMA"), "the wires' in-scatter");
        // the volume and the resolve in the play look's features (and none, and all)
        let play = crate::look::ShaderFeatures { aaa_buildings: crate::look::AAA_ALL, cinematic: true, camera: true, camera_bits: crate::cine_post::CAM_BITS_ALL, taa_polish: true, far_haze: true, ..crate::look::ShaderFeatures::ALL };
        let (vol_src, _) = vol.split_once("// ---- noise module").expect("noise marker");
        for (name, f) in [("none", crate::look::ShaderFeatures::NONE), ("play", play), ("play + air lens", crate::look::ShaderFeatures { air_lens: true, ..play })] {
            crate::look::with_shader_features(f, || {
                let common = crate::look::look_common_source();
                let (vm, _) = validate_wgsl(&format!("sky_volume ({name})"), &format!("{common}\n{vol_src}\n{}", crate::wgsl!("sky_clouds.wgsl")));
                assert!(vm.entry_points.iter().any(|e| e.name == "vol_main"), "{name}");
                let rs_src = format!("{common}\n{}", crate::look::sf_select(rs));
                assert!(rs_src.contains("rs_spectral_air_chroma(dist, ray, vol.a)"), "{name}");
                let (rm, _) = validate_wgsl(&format!("sky_resolve ({name})"), &rs_src);
                assert!(rm.entry_points.iter().any(|e| e.name == "resolve_fs"), "{name}");
            });
        }
        // the bridge wires, each way the overlay builds them (landmarks.rs)
        for (joints, round, sky_vertex) in [(false, false, false), (true, true, true), (false, true, true)] {
            let src = format!("{}\nconst LM_WIRE_JOINTS: bool = {joints};\nconst LM_WIRE_ROUND: bool = {round};\nconst LM_WIRE_AERIAL_VERTEX: bool = {sky_vertex};\n{}", crate::look::city_shader_source_wire(), wire);
            let _ = validate_wgsl(&format!("landmarks_wire ({joints}, {round}, {sky_vertex})"), &src);
        }
        // the measured clear day at the waterfront's eye (AERONET 2011 day, Angstrom 1.0)
        let atm = eo_look::atmosphere::Atmosphere::coastal_clear();
        let ext = spectral_air_ext(&atm, 2.0);
        assert!(ext[2] > ext[1] && ext[1] > ext[0], "{ext:?}");
        let (near_ins, near_tr) = spectral_air_gain(ext, 2.0);
        let (far_ins, _) = spectral_air_gain(ext, 200.0);
        // near: the in-scatter's blue over its red well above the luminance law's 1, and the light let through warmer
        assert!(near_ins[2] / near_ins[0] > 1.4, "{near_ins:?}");
        assert!(near_tr[0] > 1.0 && near_tr[2] < 1.0, "{near_tr:?}");
        // the horizon: every channel's air saturated, the horizon's own colour
        assert!(far_ins.iter().all(|g| (g - 1.0).abs() < 0.01), "{far_ins:?}");
        // the luminance of the air laid on is the luminance law's (the eye's brightness kept)
        for d in [1.0, 3.0, 10.0] {
            let (ins, _) = spectral_air_gain(ext, d);
            let l = eo_look::math::luminance(ins);
            assert!((l - 1.0).abs() < 1e-6, "{d} km: {l}");
        }
    }

    #[test]
    fn portal_meter_releases_without_claiming_unrelated_exposure() {
        let mut meter = PortalMeter::default();
        let mut frame = |in_bore, history, drawn, target| {
            let mut u = SkyUniform::zeroed();
            u.bloom_w2[0] = 0.25;
            if history {
                u.set_camera_history(1.0 / 60.0);
            }
            meter.update(&mut u, in_bore, drawn, 0.4, target, 52.0);
            u.bloom_w2[0]
        };
        assert_eq!(frame(false, true, 8.0, 1.0), 0.25);
        assert_eq!(frame(true, false, 3.2, 3.2), -4.0);
        // An outdoor target of 0.8 is legitimately twice the reference.
        // Only the remaining factor of two is a bore correction.
        assert_eq!(frame(false, true, 1.6, 0.8), -2.0);
        assert_eq!(frame(false, true, 0.8, 0.8), -1.0);
        assert_eq!(frame(false, true, 1.6, 0.8), 0.25);
        assert_eq!(frame(true, true, 3.2, 3.2), -4.0);
        assert_eq!(frame(false, false, 1.6, 0.8), 0.25, "a cut discards history");
    }

    #[test]
    fn auto_exposure_v2_tunnel_bore_uses_scene_meter_and_keeps_legacy_fallback() {
        let mut f = eo_look::LookFrame::new(14.0);
        let terms = eo_sky::apply(&mut f, &eo_sky::Conditions { hour: 14.0, weather: eo_sky::weather::preset(eo_sky::Kind::Clear), moon_day: 0.0 });
        let depth = 30.0; // >= BORE_ADAPT_M (20 m)
        let zone = crate::structures::metered_bore_zone(depth, terms.lamps_on, true);
        let bore_t = eo_look::math::smoothstep(0.0, crate::structures::BORE_ADAPT_M, depth);
        let bore_full = crate::structures::bore_exposure_in_zone(&f, &terms, 1.0, crate::structures::BORE_ADAPT_M, zone);
        let bore_full_ev = bore_full.max(1e-6).log2();
        assert!(bore_full > 20.0 && bore_full_ev > 4.3, "daytime open-loop bore gain: {bore_full}");

        let hist_of = |samples: &[(f64, u32)]| -> Vec<u32> {
            let mut h = vec![0u32; eo_sky::night::SCENE_METER_BINS];
            for &(ev, w) in samples {
                let b = ((ev - eo_sky::night::SCENE_METER_LO_EV) * eo_sky::night::SCENE_METER_BINS_PER_EV)
                    .floor()
                    .clamp(0.0, (eo_sky::night::SCENE_METER_BINS - 1) as f64) as usize;
                h[b] += w;
            }
            h
        };
        // 1. Sunlit tunnel portal view (threshold walls + portal visible, trimmed mean ~ -1.5 EV):
        //    v2 histogram metering stops way down from open-loop bore_full instead of blowing out cream-white.
        let portal_hist = hist_of(&[(-2.2, 550), (-0.6, 380), (2.0, 70)]);
        let k_portal = eo_sky::night::scene_meter_bore_v2(f.model.sun.altitude_deg, &portal_hist, bore_t, bore_full_ev);
        assert!(k_portal < bore_full * 0.25 && k_portal > 1.2, "portal v2 gain {k_portal} vs open-loop {bore_full}");

        // 2. Deep dark tunnel bore (no portal in view, mean -6.5 EV):
        //    v2 histogram metering lifts cleanly past outdoor +2.5 EV up toward bore_full.
        let dark_hist = hist_of(&[(-6.5, 1000)]);
        let k_dark = eo_sky::night::scene_meter_bore_v2(f.model.sun.altitude_deg, &dark_hist, bore_t, bore_full_ev);
        assert!(k_dark > 2f64.powf(3.5) && k_dark <= bore_full + 1e-6, "deep dark bore v2 gain {k_dark} vs open-loop {bore_full}");
    }
}

/// (`--subway-art`, eo-app station.rs) An underground station's camera zone. Its baked light
/// is Cycles' (the art's units; draw.wgsl `st_baked_light`), lit by its lamps alone, so the
/// camera below the street exposes for it as the look-dev renders did (`exposure`: the
/// absolute exposure, the scene's units to the display's), from the meter's at the street
/// to the station's `STATION_ADAPT_M` down, inside the station's plan bounds.
#[derive(Clone, Copy, Debug)]
pub struct StationZone {
    /// The station's plan bounds (x, z), world metres.
    pub min: [f32; 2],
    pub max: [f32; 2],
    /// The street datum over the station (the deck's `datum_y`).
    pub datum_y: f32,
    pub exposure: f64,
}

/// How far below the street datum the eye adapts to the station (m): past the stair
/// top's eye height to about a third of the way down to the concourse. INFERRED.
pub const STATION_ADAPT_M: f32 = 3.5;

impl StationZone {
    /// The share of the station's exposure for an eye at `eye` (0 at the street or outside the plan).
    pub fn weight(&self, eye: glam::Vec3) -> f64 {
        if eye.x < self.min[0] || eye.x > self.max[0] || eye.z < self.min[1] || eye.z > self.max[1] {
            return 0.0;
        }
        let depth = self.datum_y - eye.y;
        let t = ((depth - 0.5) / (STATION_ADAPT_M - 0.5)).clamp(0.0, 1.0);
        f64::from(t * t * (3.0 - 2.0 * t))
    }

    /// The exposure target for `eye`, `ordinary` (the meter's) blended to the station's in log.
    pub fn target(&self, eye: glam::Vec3, ordinary: f64) -> f64 {
        let w = self.weight(eye);
        if w <= 0.0 || ordinary <= 0.0 {
            return ordinary;
        }
        ordinary * (self.exposure / ordinary).powf(w)
    }
}

/// Kill switch for underground station exterior-pass culling (`--no-underground-cull`
/// restores rendering all exterior passes even while enclosed underground, for A/B testing).
pub struct UndergroundCull;

thread_local! {
    static UNDERGROUND_CULL_SCOPE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

impl UndergroundCull {
    /// The switch (eo-app accepts it; this crate reads it).
    pub const SWITCH: &'static str = "--no-underground-cull";

    /// Whether underground exterior-pass culling is enabled (true unless `--no-underground-cull`).
    pub fn wanted() -> bool {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        UNDERGROUND_CULL_SCOPE.with(|s| s.get()).unwrap_or_else(|| *ON.get_or_init(|| !std::env::args().any(|a| a == Self::SWITCH)))
    }

    /// Runs `body` with underground culling forced on or off on this thread (tests).
    pub fn with<R>(on: bool, body: impl FnOnce() -> R) -> R {
        let old = UNDERGROUND_CULL_SCOPE.with(|s| s.replace(Some(on)));
        struct Restore(Option<bool>);
        impl Drop for Restore {
            fn drop(&mut self) {
                UNDERGROUND_CULL_SCOPE.with(|s| s.set(self.0));
            }
        }
        let _restore = Restore(old);
        body()
    }
}

/// One street-level stairwell / daylight opening of an underground station.
#[derive(Clone, Debug)]
pub struct UndergroundPortal {
    /// Station-local `(u, v)` bounds of the stairwell roof cutout (`ring`), metres.
    pub u_min: f32,
    pub u_max: f32,
    pub v_min: f32,
    pub v_max: f32,
    /// Street-level opening top and concourse floor heights (world y, metres).
    pub top_y: f32,
    pub floor_y: f32,
}

/// 3D geometric enclosure of an underground baked station (`--subway-art`), used to prove
/// when exterior-only passes (water, exterior probes, clouds/sky volume, far city, sun shadows,
/// exterior street props) cannot contribute a single pixel to the frame.
#[derive(Clone, Debug)]
pub struct UndergroundEnclosure {
    /// Plan bounds of the underground station box (x, z), world metres.
    pub min: [f32; 2],
    pub max: [f32; 2],
    /// Station-local plan frame (`origin`, unit `u_axis` along station, unit `v_axis` across).
    pub origin: [f32; 2],
    pub u_axis: [f32; 2],
    pub v_axis: [f32; 2],
    /// Street surface datum over the station (world y, metres).
    pub datum_y: f32,
    /// Structural concourse roof slab height (world y, metres).
    pub roof_y: f32,
    /// Dropped concourse ceiling soffit height (world y, metres).
    pub dropped_ceil_y: f32,
    /// Concourse walking floor height (world y, metres).
    pub concourse_floor_y: f32,
    /// Every street-level stairwell opening connecting the concourse to Market Street.
    pub portals: Vec<UndergroundPortal>,
}

/// Per-frame underground enclosure classification.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct UndergroundFrame {
    /// Camera is inside the station plan box and clearly below street level (`eye.y < datum_y - 2.0`).
    /// Bay water/surf cannot be seen; new exterior scene-probe captures pause (front cube preserved).
    pub below_street: bool,
    /// `below_street` AND no street stairwell roof aperture can show sky/clouds/farshore/HLOD.
    pub no_sky_portal: bool,
    /// Camera is below the solid concourse floor slab (`eye.y < concourse_floor_y - 0.5`: Muni & BART).
    /// Completely enclosed: suppresses exterior sun shadows, exterior street props, and above-roof city geometry.
    pub deep_enclosed: bool,
}

fn portal_obb_in_frustum(
    origin: [f32; 2],
    u_axis: [f32; 2],
    v_axis: [f32; 2],
    u_range: [f32; 2],
    v_range: [f32; 2],
    y_range: [f32; 2],
    planes: &[[f32; 4]; 6],
) -> bool {
    let mut corners = [[0.0f32; 3]; 8];
    let mut idx = 0;
    for &u in &u_range {
        for &v in &v_range {
            let x = origin[0] + u * u_axis[0] + v * v_axis[0];
            let z = origin[1] + u * u_axis[1] + v * v_axis[1];
            for &y in &y_range {
                corners[idx] = [x, y, z];
                idx += 1;
            }
        }
    }
    for p in planes {
        if corners.iter().all(|c| p[0] * c[0] + p[1] * c[1] + p[2] * c[2] + p[3] < 0.0) {
            return false;
        }
    }
    true
}

impl UndergroundEnclosure {
    /// Classify a camera view against this station enclosure. Never culls street-level views
    /// or stairwell views where the camera looks up through a concourse opening toward the sky.
    pub fn classify(&self, eye: glam::Vec3, planes: &[[f32; 4]; 6]) -> UndergroundFrame {
        if !UndergroundCull::wanted() {
            return UndergroundFrame::default();
        }
        if eye.x < self.min[0] || eye.x > self.max[0] || eye.z < self.min[1] || eye.z > self.max[1] {
            return UndergroundFrame::default();
        }
        if eye.y >= self.datum_y - 2.0 {
            return UndergroundFrame::default();
        }
        let deep_enclosed = eye.y < self.concourse_floor_y - 0.5;
        let dx = eye.x - self.origin[0];
        let dz = eye.z - self.origin[1];
        let eye_u = dx * self.u_axis[0] + dz * self.u_axis[1];
        let eye_v = dx * self.v_axis[0] + dz * self.v_axis[1];
        let no_sky_portal = if deep_enclosed {
            true
        } else {
            // Exact conservative roof-aperture cone test in station-local `(u, v)`: a ray from `eye`
            // to street level (`top_y`) can clear the solid concourse ceiling (`dropped_ceil_y`)
            // only if `eye` lies inside the opening's oriented vertical-shaft cone (expanded by a
            // 2.5 m safety margin) AND the padded oriented roof-aperture shaft intersects the frustum.
            !self.portals.iter().any(|p| {
                let shaft_h = (p.top_y - self.dropped_ceil_y).max(0.5);
                let below_ceil = (self.dropped_ceil_y - eye.y).max(0.0);
                let ratio = below_ceil / shaft_h;
                let pad_u = ratio * (p.u_max - p.u_min) + 2.5;
                let pad_v = ratio * (p.v_max - p.v_min) + 2.5;
                let in_cone = eye.y >= self.dropped_ceil_y - 0.25
                    || (eye_u >= p.u_min - pad_u
                        && eye_u <= p.u_max + pad_u
                        && eye_v >= p.v_min - pad_v
                        && eye_v <= p.v_max + pad_v);
                if !in_cone {
                    return false;
                }
                portal_obb_in_frustum(
                    self.origin,
                    self.u_axis,
                    self.v_axis,
                    [p.u_min - 1.5, p.u_max + 1.5],
                    [p.v_min - 1.5, p.v_max + 1.5],
                    [self.dropped_ceil_y - 1.0, p.top_y + 2.0],
                    planes,
                )
            })
        };
        UndergroundFrame { below_street: true, no_sky_portal, deep_enclosed }
    }
}

#[cfg(test)]
mod station_zone_tests {
    use super::*;

    #[test]
    fn the_station_exposes_below_the_street_and_not_above_it() {
        let z = StationZone { min: [0.0, 0.0], max: [200.0, 30.0], datum_y: 2.4, exposure: 0.8 };
        let street = glam::Vec3::new(100.0, 2.4 + 1.7, 10.0);
        assert_eq!(z.target(street, 1e-4), 1e-4, "the street's meter at the street");
        let concourse = glam::Vec3::new(100.0, 2.4 - 5.9 + 1.7, 10.0);
        assert!((z.target(concourse, 1e-4) - 0.8).abs() < 1e-9, "the station's on the concourse");
        let outside = glam::Vec3::new(-10.0, -3.0, 10.0);
        assert_eq!(z.target(outside, 1e-4), 1e-4, "outside the plan: as before");
        let mid = z.target(glam::Vec3::new(100.0, 2.4 - 2.0, 10.0), 1e-4);
        assert!(mid > 1e-4 && mid < 0.8, "down the stair: between ({mid})");
    }

    #[test]
    fn underground_enclosure_protects_stairwells_and_culls_deep_levels() {
        // 45-degree rotated station axis (matching Market Street's diagonal alignment) so we also
        // verify that oriented `(u, v)` portals do not suffer world-AABB over-inflation.
        let s = std::f32::consts::FRAC_1_SQRT_2;
        let origin = [100.0f32, -100.0f32];
        let u_axis = [-s, s];
        let v_axis = [-s, -s];
        let to_world = |u: f32, v: f32, y: f32| {
            glam::Vec3::new(origin[0] + u * u_axis[0] + v * v_axis[0], y, origin[1] + u * u_axis[1] + v * v_axis[1])
        };
        let enc = UndergroundEnclosure {
            min: [-100.0, -300.0],
            max: [300.0, 100.0],
            origin,
            u_axis,
            v_axis,
            datum_y: 2.0,
            roof_y: 0.75,
            dropped_ceil_y: -0.36,
            concourse_floor_y: -3.96,
            portals: vec![
                UndergroundPortal { u_min: -5.5, u_max: 3.4, v_min: -14.1, v_max: -10.1, top_y: 1.84, floor_y: -3.96 },
                UndergroundPortal { u_min: 15.4, u_max: 25.9, v_min: 8.9, v_max: 13.1, top_y: 2.17, floor_y: -3.96 },
            ],
        };
        let look_at = |eye: glam::Vec3, target: glam::Vec3| {
            let d = (target - eye).normalize();
            let yaw = d.x.atan2(-d.z);
            let pitch = d.y.clamp(-0.99, 0.99).asin();
            let cam = crate::camera::Camera::new(eye, yaw, pitch, 16.0 / 9.0);
            crate::camera::frustum_planes(cam.view_proj()).map(|p| p.to_array())
        };
        UndergroundCull::with(true, || {
            // Street level & stairwell top: untouched.
            let street_eye = to_world(0.0, -12.0, 3.6);
            assert_eq!(enc.classify(street_eye, &look_at(street_eye, to_world(0.0, -12.0, -2.0))), UndergroundFrame::default());
            // Standing near stairwell B2 looking up into the stairwell toward Market St & sky:
            // must keep sky, clouds, farshore, HLOD & shadows ON!
            let stair_eye = to_world(-2.0, -9.0, -2.3);
            let f_stair = enc.classify(stair_eye, &look_at(stair_eye, to_world(-1.0, -12.0, 1.8)));
            assert!(f_stair.below_street && !f_stair.no_sky_portal && !f_stair.deep_enclosed, "stairwell view keeps sky & shadows: {f_stair:?}");
            // Walking along concourse centerline (v = 0) past diagonal side openings B2 & A2:
            // roof slab blocks the sky aperture even on a 45-degree station!
            let conc_eye = to_world(0.0, 0.0, -2.3);
            let f_conc = enc.classify(conc_eye, &look_at(conc_eye, to_world(20.0, 0.0, -2.3)));
            assert_eq!(f_conc, UndergroundFrame { below_street: true, no_sky_portal: true, deep_enclosed: false });
            // Muni & BART platforms below concourse slab: fully enclosed.
            let muni_eye = to_world(0.0, 0.0, -7.6);
            assert_eq!(enc.classify(muni_eye, &look_at(muni_eye, to_world(20.0, 0.0, -7.6))), UndergroundFrame { below_street: true, no_sky_portal: true, deep_enclosed: true });
            let bart_eye = to_world(0.0, 0.0, -12.8);
            assert_eq!(enc.classify(bart_eye, &look_at(bart_eye, to_world(20.0, 0.0, -12.8))), UndergroundFrame { below_street: true, no_sky_portal: true, deep_enclosed: true });
        });
        // Kill switch restores all exterior passes everywhere.
        UndergroundCull::with(false, || {
            let bart_eye = to_world(0.0, 0.0, -12.8);
            assert_eq!(enc.classify(bart_eye, &look_at(bart_eye, to_world(20.0, 0.0, -12.8))), UndergroundFrame::default());
        });
    }
}

/// (`--deck-law`) The deck law's reach, once per change of weather: the stratiform share it
/// takes over (sky_clouds.wgsl `vc_stratus`: coverage 0.72 to 0.94, the volumetric clouds' path
/// only), the dry share (rain keeps the march), and the zenith luminance it draws the deck at:
/// pi x luminance(`amb_top`) / K1 (CIE type 1), in look units.
fn deck_law_report(sun_alt_deg: f64, overcast: f64, wetness: f64, amb_top: [f64; 3], volumetric: bool) {
    static LAST: std::sync::Mutex<Option<[i64; 3]>> = std::sync::Mutex::new(None);
    let key = [(sun_alt_deg * 2.0) as i64, (overcast * 100.0) as i64, (wetness * 100.0) as i64];
    {
        let mut last = LAST.lock().unwrap();
        if *last == Some(key) {
            return;
        }
        *last = Some(key);
    }
    let l = eo_look::math::luminance(amb_top);
    eprintln!(
        "deck-law: sun el {sun_alt_deg:.1} deg, overcast {overcast:.2}, wetness {wetness:.2}, volumetric clouds {volumetric}: sky irradiance / pi {l:.4} -> deck zenith luminance {:.4} (look units), horizon {:.4}",
        std::f64::consts::PI * l / deck_law::K1,
        std::f64::consts::PI * l / deck_law::K1 / deck_law::gradation_zenith(),
    );
}

/// (`--spectral-air`) The clear air's extinction per channel (1/km, red / green / blue at
/// eo-look `atmosphere::CHANNEL_NM`) at a height (m): the tables' Rayleigh over its scale
/// height, the aerosol (scattering and absorption at 550 nm x its Angstrom law) over the
/// cinematic haze's dead band and the aerosol's scale height (sky_volume.wgsl
/// `vol_cine_density_at`, with `--haze-medium` the tables' own).
fn spectral_air_ext(atm: &eo_look::atmosphere::Atmosphere, h_m: f64) -> [f64; 3] {
    let ray = (-h_m.max(0.0) / (atm.rayleigh_h_km * 1000.0)).exp();
    let mie = (-(h_m - 20.0).max(0.0) / (atm.aerosol_h_km * 1000.0)).exp();
    [0, 1, 2].map(|i| atm.rayleigh[i] * ray + (atm.aerosol_scat + atm.aerosol_abs) * mie * atm.aerosol_spectral[i])
}

/// (`--spectral-air`) Over a path of `d_km` through extinction `ext` (1/km): the in-scatter's
/// colour against the luminance law's, (1 - T(lambda)) / (1 - T_lum), and the transmittance's,
/// T(lambda) / T_lum (Rec. 709 luminance weights, as the shaders), each with the three-channel
/// model's chroma correction about its luminance (eo-look `atmosphere::RGB_CHROMA`; the shaders'
/// `VOL_AIR_RGB_CHROMA`, `RS_AIR_RGB_CHROMA`, `LM_AIR_RGB_CHROMA`).
fn spectral_air_gain(ext: [f64; 3], d_km: f64) -> ([f64; 3], [f64; 3]) {
    let k = eo_look::atmosphere::RGB_CHROMA;
    let t = ext.map(|e| (-e * d_km).exp());
    let tl = eo_look::math::luminance(t);
    (t.map(|x| (1.0 - tl + (tl - x) * k) / (1.0 - tl).max(1e-9)), t.map(|x| (tl + (x - tl) * k) / tl.max(1e-9)))
}

/// (`--spectral-air`) The law's reach, once per change of the medium or the eye's height band:
/// the clear air's extinction per channel at the eye and what the channels do over 1, 3 and
/// 10 km of level path (the in-scatter's colour gain and the transmittance's), so a capture's
/// log shows the switch on and its size.
fn spectral_air_report(atm: &eo_look::atmosphere::Atmosphere, sun_alt_deg: f64, eye_y: f64) {
    static LAST: std::sync::Mutex<Option<[i64; 4]>> = std::sync::Mutex::new(None);
    let ext = spectral_air_ext(atm, eye_y);
    let key = [(ext[1] * 1e5) as i64, (ext[2] * 1e5) as i64, (eye_y / 50.0) as i64, (sun_alt_deg / 5.0) as i64];
    {
        let mut last = LAST.lock().unwrap();
        if *last == Some(key) {
            return;
        }
        *last = Some(key);
    }
    let fmt = |v: [f64; 3]| format!("{:.2}/{:.2}/{:.2}", v[0], v[1], v[2]);
    let parts: Vec<String> = [1.0, 3.0, 10.0]
        .iter()
        .map(|&d| {
            let (ins, tr) = spectral_air_gain(ext, d);
            format!("{d:.0} km in-scatter {} transmittance {}", fmt(ins), fmt(tr))
        })
        .collect();
    eprintln!(
        "spectral-air: sun el {sun_alt_deg:.1} deg, eye {eye_y:.0} m: clear-air extinction r/g/b {:.4}/{:.4}/{:.4} per km (visibility {:.0} km); {}",
        ext[0],
        ext[1],
        ext[2],
        3.912 / ext[1].max(1e-9),
        parts.join("; ")
    );
}

/// (`--deck-law`) The deck law's constants, computed from their sources; the shader's copies
/// (sky_volume.wgsl `VOL_DECK_*`) are checked against these (the computations run in tests).
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) mod deck_law {
    /// CIE S 011/E:2003 type 1 gradation (a, b).
    pub const CIE1: (f64, f64) = (4.0, -0.7);
    /// The type-1 dome's horizontal illuminance over its zenith luminance.
    pub const K1: f64 = 2.44954;
    /// Wood & Hartmann (2006), table 2 scene (a): mean LWP (g/m2) and mean^2 / variance.
    pub const LWP_G_M2: f64 = 58.0;
    pub const LWP_NU: f64 = 5.02;
    /// Effective droplet radius (m), INFERRED (a typical marine stratocumulus value).
    pub const R_EFF_M: f64 = 10e-6;
    pub const G: f64 = 0.85;

    pub fn phi(z: f64) -> f64 {
        1.0 + CIE1.0 * (CIE1.1 / z.cos().max(1e-9)).exp()
    }
    /// phi(0): the zenith's gradation (the horizon is 1 / this).
    pub fn gradation_zenith() -> f64 {
        phi(0.0)
    }
    pub fn k1() -> f64 {
        let n = 20000;
        let dz = std::f64::consts::FRAC_PI_2 / n as f64;
        (0..n).map(|i| {
            let z = (i as f64 + 0.5) * dz;
            phi(z) / phi(0.0) * z.cos() * z.sin() * dz
        }).sum::<f64>() * 2.0 * std::f64::consts::PI
    }
    /// tau = 3 LWP / (2 rho_w r_e) (Stephens 1978).
    pub fn tau_mean() -> f64 {
        3.0 * LWP_G_M2 * 1e-3 / (2.0 * 1000.0 * R_EFF_M)
    }
    /// sigma of ln tau: CV_tau = 5/6 / sqrt(nu).
    pub fn sigma() -> f64 {
        let cv = 5.0 / 6.0 / LWP_NU.sqrt();
        (1.0 + cv * cv).ln().sqrt()
    }
    pub fn t_diffuse(tau: f64) -> f64 {
        1.0 / (1.0 + 0.5 * (1.0 - G) * tau)
    }
    /// The mean of T(tau) / T(tau mean) over the log-normal (Gauss-Hermite by a fine sum).
    pub fn cell_mean() -> f64 {
        let (tm, s) = (tau_mean(), sigma());
        let n = 4000;
        let (mut acc, mut wsum) = (0.0, 0.0);
        for i in 0..n {
            let z = -8.0 + 16.0 * (i as f64 + 0.5) / n as f64;
            let w = (-0.5 * z * z).exp();
            acc += w * t_diffuse(tm * (s * z - 0.5 * s * s).exp()) / t_diffuse(tm);
            wsum += w;
        }
        acc / wsum
    }
}

/// (`--sky-fit`) The fit's level as the fraction of `atmo_g.w`: 0.2 x (level - 0.5), held
/// under 0.25 (levels 0.5 to 1.75; sky_atmo_luts.wgsl `at_fit_level` reads it back).
/// Game hours a frame over which the clock is fast, about 60 times real time at 30 frames a
/// second (0.00056): real time is 0.000005 at 60 fps; a film's time-lapse of 65 minutes in 8 s
/// is 0.0043.
const CLOCK_FAST_H: f64 = 0.0005;

fn sky_fit_level_code(level: f64) -> f32 {
    (0.2 * (level - 0.5)).clamp(0.0, 0.2499) as f32
}

/// (`--sky-fit`) The level that keeps the fitted dome's horizontal illuminance (eo-look
/// `Tables::fit_norm`) for the medium the GPU's tables take and its ground, an eye `eye_m`
/// up. Kept while the sun stays within 0.05 deg of the sun it was taken for, the medium and
/// the ground the same, and the eye within 10 m (the level moves slowly with each).
fn sky_fit_level(atm: &eo_look::atmosphere::Atmosphere, ground: [f64; 3], sun: [f64; 3], eye_m: f64) -> f64 {
    type Key = (eo_look::atmosphere::Atmosphere, [f64; 3], [f64; 3], f64);
    static LAST: std::sync::Mutex<Option<(Key, f64)>> = std::sync::Mutex::new(None);
    let sl = (sun[0] * sun[0] + sun[1] * sun[1] + sun[2] * sun[2]).sqrt().max(1e-9);
    let s = sun.map(|v| v / sl);
    if let Some(((a, g, ls, le), v)) = *LAST.lock().unwrap() {
        if a == *atm && g == ground && (le - eye_m).abs() < 10.0 && ls[0] * s[0] + ls[1] * s[1] + ls[2] * s[2] > (0.05f64.to_radians()).cos() {
            return v;
        }
    }
    let t0 = std::time::Instant::now();
    let v = eo_look::atmosphere::tables_fit(atm, 1.0, ground, true).fit_norm(s, eye_m);
    static SAID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let n = SAID.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    if n < 4 || n % 200 == 0 {
        eprintln!("sky-fit: level x{v:.3} for the sun at el {:.2} deg (taken {:.2} ms, take {})", s[1].clamp(-1.0, 1.0).asin().to_degrees(), t0.elapsed().as_secs_f64() * 1e3, n + 1);
    }
    *LAST.lock().unwrap() = Some(((*atm, ground, s, eye_m), v));
    v
}

/// (`--sky-fit`) The reach counter of the CIE clear-sky fit: each time the sky-view
/// table is built with the fit for a sun more than half a degree from the last one
/// reported, the CPU's mirror of the table (eo-look `Tables::sky_radiance_raw` and
/// `atmosphere::cie_clear_fit_gain` over every other of the same 192 x 108 directions, sky_atmo.wgsl
/// `at_view_dir`, for the medium the GPU tables take) logs how many directions the fit
/// moved and by how much.
fn sky_fit_report(medium: &[[f32; 4]; 5], sun: [f32; 3], r0_km: f32) {
    use eo_look::atmosphere as at;
    static LAST: std::sync::Mutex<Option<[f32; 3]>> = std::sync::Mutex::new(None);
    static BUILDS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let n = BUILDS.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
    {
        let mut last = LAST.lock().unwrap();
        if last.is_some_and(|l| l[0] * sun[0] + l[1] * sun[1] + l[2] * sun[2] > 0.999_96) {
            return;
        }
        *last = Some(sun);
    }
    let [m, sp, r, o, g] = *medium;
    let f = |v: [f32; 4]| [v[0] as f64, v[1] as f64, v[2] as f64];
    let atm = at::Atmosphere { rayleigh: f(r), rayleigh_h_km: r[3] as f64, aerosol_scat: m[0] as f64, aerosol_abs: m[1] as f64, aerosol_h_km: m[2] as f64, aerosol_spectral: f(sp), ozone: f(o) };
    let ground = if (g[3] + 0.5) as u32 & 1 != 0 { f(g) } else { [0.0; 3] };
    let t = at::tables_fit(&atm, 1.0, ground, false);
    let sl = ((sun[0] * sun[0] + sun[1] * sun[1] + sun[2] * sun[2]) as f64).sqrt().max(1e-9);
    let s = [sun[0] as f64 / sl, sun[1] as f64 / sl, sun[2] as f64 / sl];
    let eye_m = ((r0_km - 6360.0) * 1000.0) as f64;
    let lum = eo_look::math::luminance;
    let zen = lum(t.sky_radiance_raw([0.0, 1.0, 0.0], s, eye_m));
    let (w, h) = (192usize, 108usize);
    let (mut moved, mut lo, mut hi, mut sum) = (0usize, f64::MAX, 0.0f64, 0.0f64);
    // every other texel each way (a quarter of the table: the count is of those sampled)
    let mut total = 0usize;
    for j in (0..h).step_by(2) {
        for i in (0..w).step_by(2) {
            total += 1;
            let (u, v) = ((i as f64 + 0.5) / w as f64, (j as f64 + 0.5) / h as f64);
            let c = v * 2.0 - 1.0;
            let el = c.signum() * c * c * std::f64::consts::FRAC_PI_2;
            let a = (u - 0.5) * std::f64::consts::TAU + s[2].atan2(s[0]);
            let d = [el.cos() * a.cos(), el.sin(), el.cos() * a.sin()];
            let dh = [a.cos(), 0.0, a.sin()];
            let l = lum(t.sky_radiance_raw(if d[1] >= 0.0 { d } else { dh }, s, eye_m));
            let k = at::cie_clear_fit_gain(l / zen.max(1e-30), d, s);
            if (k - 1.0).abs() > 1e-3 {
                moved += 1;
                lo = lo.min(k);
                hi = hi.max(k);
                sum += k;
            }
        }
    }
    let mean = if moved > 0 { sum / moved as f64 } else { 1.0 };
    eprintln!(
        "sky-fit: sky-view table build {n} with the CIE clear fit, sun el {:.1} deg: {moved} of {total} sampled directions moved (gain {:.2}..{:.2}, mean of the moved {mean:.2})",
        s[1].clamp(-1.0, 1.0).asin().to_degrees(),
        if moved > 0 { lo } else { 1.0 },
        if moved > 0 { hi } else { 1.0 }
    );
}

/// (`--overcast-measured`) The reach counter: each time the weather moves, the CPU's estimate of
/// the resolve's overcast-lift weight (sky_resolve.wgsl `rs_photo_overcast_sky_w`: day x overcast
/// x low beam x dry, with the profile's beam standing for the decks' `cloud1.w`) that the switch
/// now leaves out, and the lift it would have put on the sky (x 1.38 at the horizon, x 1.58 from
/// 27 deg up). The lift exists only with `--photo-tonemap` compiled in (the play look's).
fn overcast_measured_report(sun_alt_deg: f64, overcast: f64, beam: f64, wetness: f64) {
    static LAST: std::sync::Mutex<Option<[i64; 4]>> = std::sync::Mutex::new(None);
    let key = [(sun_alt_deg * 2.0) as i64, (overcast * 100.0) as i64, (beam * 100.0) as i64, (wetness * 100.0) as i64];
    {
        let mut last = LAST.lock().unwrap();
        if *last == Some(key) {
            return;
        }
        *last = Some(key);
    }
    let ss = |e0: f64, e1: f64, x: f64| {
        let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
        t * t * (3.0 - 2.0 * t)
    };
    let w = ss(0.035, 0.22, sun_alt_deg.to_radians().sin()) * ss(0.55, 0.90, overcast.clamp(0.0, 1.0)) * (1.0 - ss(0.25, 0.55, beam)) * (1.0 - ss(0.05, 0.35, wetness));
    eprintln!(
        "overcast-measured: sun el {sun_alt_deg:.1} deg, overcast {overcast:.2}, beam {beam:.2}, wetness {wetness:.2}: the sky lift left out has weight {w:.3} (it would have been x{:.2} at the horizon, x{:.2} from 27 deg up)",
        1.0 + 0.38 * w,
        1.0 + 0.58 * w
    );
}

#[cfg(test)]
mod source_lighting_interior_shadows {
    use super::{Camera, InteriorShadowLights, shadow_sources_on};
    use crate::look::{LX_BIT_HEADLIGHT_SHADOWS, LX_BIT_LIGHT_SHADOWS, ShaderFeatures};
    use crate::shop_lights::{GpuShopLight, INTERIOR_SHADOW_FLAG, INTERIOR_TUBE_Z_KIND, interior_practical};

    fn features() -> ShaderFeatures {
        ShaderFeatures {
            source_lighting: true,
            interior_volumes: true,
            lx_bits: LX_BIT_LIGHT_SHADOWS,
            ..ShaderFeatures::NONE
        }
    }

    fn tube() -> GpuShopLight {
        interior_practical([0., -3., -12.], [0., -1., 0.], [1.; 3], 460., 12., 0.4, INTERIOR_TUBE_Z_KIND, true)
    }

    #[test]
    fn a_daytime_tube_can_start_the_shadow_pass_alone() {
        let mut index = InteriorShadowLights::for_features(features()).unwrap();
        index.replace(&[tube()]);
        let camera = Camera::new(glam::vec3(-0.5, -5., 0.), 0., 0., 16. / 9.);
        index.live = index.visible(&camera, 0.028, 0.);
        assert!(shadow_sources_on(true, false, true, Some(&index)));
        assert!(!shadow_sources_on(false, false, true, Some(&index)));
        assert!(!shadow_sources_on(true, false, false, Some(&index)));
        assert!(!shadow_sources_on(true, false, true, None));
        assert!(shadow_sources_on(true, true, false, None)); // ordinary headlamps
        assert!(!shadow_sources_on(false, true, true, None));
        for inactive in [
            ShaderFeatures { source_lighting: false, ..features() },
            ShaderFeatures { interior_volumes: false, ..features() },
            ShaderFeatures { lx_bits: LX_BIT_HEADLIGHT_SHADOWS, ..features() },
        ] {
            assert!(InteriorShadowLights::for_features(inactive).is_none());
        }
        index.replace(&[]);
        assert!(!shadow_sources_on(true, false, true, Some(&index)));
        assert!(!index.visible(&camera, 0.028, 0.));
    }

    #[test]
    fn source_practical_sideways_shadow_follows_the_powered_tag() {
        let mut index = InteriorShadowLights::for_features(features()).unwrap();
        let camera = Camera::new(glam::Vec3::ZERO, 0., 0., 16. / 9.);
        let l = GpuShopLight { dir: [1., 0., 0.], candela: 0.01, ..tube() };
        index.replace(&[l]);
        assert!(index.visible(&camera, 0.02, 0.));
        index.replace(&[GpuShopLight { security: 0., ..l }]);
        assert!(!index.visible(&camera, 0.02, 0.));
        assert!(index.visible(&camera, 0.02, 0.01));
        index.replace(&[
            GpuShopLight { kind: INTERIOR_SHADOW_FLAG | 4, dir: [0., -1., 0.], ..l },
            GpuShopLight { kind: l.kind & !INTERIOR_SHADOW_FLAG, ..l },
            GpuShopLight { range: 0., ..l },
            GpuShopLight { candela: 0., ..l },
        ]);
        assert!(!index.visible(&camera, 0.02, 0.01));
    }

    #[test]
    fn inactive_or_unreachable_tubes_do_not_start_maps() {
        let mut index = InteriorShadowLights::for_features(features()).unwrap();
        let l = tube();
        let camera = Camera::new(glam::Vec3::ZERO, 0., 0., 16. / 9.);
        index.replace(&[
            GpuShopLight { candela: 0., ..l },
            GpuShopLight { range: 0., ..l },
            GpuShopLight { colour: [0.; 3], ..l },
            GpuShopLight { kind: l.kind & !INTERIOR_SHADOW_FLAG, ..l },
            GpuShopLight { kind: 4, ..l },
            GpuShopLight { span: 16., ..l },
            GpuShopLight { security: 0., ..l },
            GpuShopLight { pos: [0., -3., -49.], ..l },
            GpuShopLight { pos: [0., -11., -12.], ..l },
            GpuShopLight { pos: [0., -3., 12.], ..l },
            GpuShopLight { pos: [0., 4., -161.], ..l },
        ]);
        assert!(!index.visible(&camera, 0.028, 0.));
        assert!(index.visible(&camera, 0., 0.01)); // photocell only
        index.replace(&[GpuShopLight { pos: [0., 4., -159.], ..l }]);
        assert!(!index.visible(&camera, 0., 0.));
        assert!(index.visible(&camera, 0.02, 0.));
    }
}

#[cfg(test)]
mod sources_out_tests {
    /// (NOGLOW.md) with every source out the sky's uniform carries exactly no light.
    #[test]
    fn with_every_source_out_the_sky_uniform_carries_no_light() {
        assert_eq!(super::city_glow_of(0.8, false, true), 0.0);
        assert_eq!(super::city_glow_of(0.8, true, true), 0.8);
        assert_eq!(super::city_glow_of(0.8, false, false), 0.8);
        let mut u: super::SkyUniform = bytemuck::Zeroable::zeroed();
        let lit: &mut [f32] = bytemuck::cast_slice_mut(std::slice::from_mut(&mut u));
        lit.fill(1.0);
        u.sources_out();
        for row in [u.sun_rad, u.amb_top, u.amb_base, u.twi, u.glow_l] {
            assert_eq!(row[..3], [0.0; 3]);
        }
        assert_eq!([u.amb_top[3], u.atmo2[3], u.moon[3], u.stars[0], u.wind[3]], [0.0; 5]);
    }
}

/// The units per candela (or lux) of every lamp list in the gather's uniform, to nothing;
/// reaches, counts and flags stand.
fn lamps_out(scale: &mut [f32; 4], props: &mut [f32; 4], shops: &mut [f32; 4], interior: &mut [f32; 4]) {
    scale[..3].fill(0.0); // street lamps, low beams, rear lamps (w: their reach)
    [props[0], props[2], props[3]] = [0.0; 3]; // prop lamps, the lamp map's pools, the bores'
    shops[1] = 0.0; // shop windows
    [interior[0], interior[2], interior[3]] = [0.0; 3]; // rooms' and stations' lamps (y: reach)
}

#[cfg(test)]
mod lamps_out_tests {
    /// With all sources at zero no lamp list has any light left: a station's and the Ferry
    /// hall's lamps are in `interior`, and a room's painted environment has no tint of its own.
    #[test]
    fn lights_out_leaves_no_lamp_list_lit() {
        let (mut scale, mut props, mut shops, mut interior) = ([1.0; 4], [1.0; 4], [1.0; 4], [1.0; 4]);
        super::lamps_out(&mut scale, &mut props, &mut shops, &mut interior);
        assert_eq!(([scale[0], scale[1], scale[2]], [interior[0], interior[2], interior[3]]), ([0.0; 3], [0.0; 3]));
        assert_eq!((props, shops[1], interior[1], scale[3]), ([0.0, 1.0, 0.0, 0.0], 0.0, 1.0, 1.0));
        let src = crate::wgsl!("interior_volumes.wgsl");
        assert_eq!(src.matches("tint, TRUE_SOURCES);").count(), 2);
    }
}
