//! The look on the GPU: the JS game's light rig, sky, sun shadows and image
//! pipeline (the numbers and curves come from `eo-look`).
//!
//! Per frame, in order (all recorded by `Renderer::encode_with_ids`):
//!
//! 1. **Shadow cull** (compute, after the camera's LOD + cull pass, which
//!    decides every LOD group's level): one invocation per object against the
//!    three cascade boxes, appending to one indirect list per cascade.
//! 2. **Shadow depth**, one depth-only pass per cascade layer of a
//!    `Depth32Float` 2D array, each ONE `multi_draw_indexed_indirect_count`
//!    over its list: the same GPU-driven path as the city draw, no per-object
//!    CPU work.
//! 3. The **city pass** renders into a `Rgba16Float` HDR target with
//!    `look_light.wgsl` (bind group 1), then the **sky** (a full-screen
//!    triangle at the far plane, only where nothing was drawn), then the
//!    transparent list.
//! 4. **Post**: one full-screen pass from the HDR target to the output
//!    (shoulder, ACES, sRGB, grade, look finish, dither).
//!
//! The CPU writes three small uniforms a frame (the look, the cull boxes, the
//! cascade matrices); the sky model and light rig are rebuilt only when the
//! time of day changes.

use crate::camera::Camera;
use eo_look::shadow::{self, CASCADES, CascadeCamera};
use eo_look::{LookFrame, tone};
/// The look profile and the cinematic look's deviations (eo-look `cinematic`; `--look`, stage L0).
pub use eo_look::cinematic::{CINEMATIC_DEVIATIONS, Deviation, LookProfile};
use crate::cluster_geometry::shared::views::source::Capture as SourceCapture;
use std::sync::Mutex;

/// the camera look's switches and table (eo-look `tone::camera`).
pub mod camera_look;
pub use camera_look::CameraSwitches;
/// the scene meter (`--no-scene-meter`).
pub mod scene_meter;
#[cfg(test)] mod display_output_tests;
/// Pure-WGSL compute CMAA2 spatial anti-aliasing (`--cmaa2` / `--no-cmaa2`).
#[path = "cmaa2.rs"]
pub mod cmaa2;

pub const HDR_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
/// 16-bit is enough along the light (900 m range: 1.4 cm steps against
/// 5-10 cm texels and their bias) and halves the depth bandwidth.
pub const SHADOW_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Depth16Unorm;
/// Timestamp slots this module writes after the renderer's own four.
pub const Q_SHADOW_CULL: u32 = 4;
pub const Q_SHADOW_DRAW: u32 = 6;
pub const Q_POST: u32 = 8;
/// the occlusion + bounce compute pass.
pub const Q_AO: u32 = 10;
pub const AO_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
pub const AO_Z_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::R32Float;
const VIEW_STRIDE: u64 = 256;

/// The three cascades are always present. Only a virtual shadow layout
/// reserves the additional matrices that the per-page draws read.
pub(crate) const fn shadow_view_bytes(virtual_maps: bool) -> u64 {
    VIEW_STRIDE * (CASCADES as u64 + if virtual_maps { crate::virtual_shadow::VIEW_COUNT } else { 0 })
}

/// Counter words: commands per cascade [0..3), triangles per cascade [3..6),
/// pad, then per cascade the bounded lists' guards (bounds.rs): the ring
/// [8..11), the wide [11..14), pad.
pub const SHADOW_COUNTER_WORDS: usize = 16;
/// The counter bytes a shadow cull clears, as (offset, size): the refreshed cascades' command
/// counts, the triangles and the guards. A cascade the frame does not refresh keeps its last
/// count: the read-backs run every few frames, as the cascades' rotation does, and in step with
/// it they met one cascade's cleared word every time, so its list was drawn to the least bound.
fn cleared_shadow_counters(refreshed: u32) -> impl Iterator<Item = (u64, u64)> {
    let rest = CASCADES as u64 * 4;
    (0..CASCADES as u64).filter(move |c| refreshed & (1 << c) != 0).map(|c| (c * 4, 4)).chain([(rest, SHADOW_COUNTER_WORDS as u64 * 4 - rest)])
}

/// The shadow lists' guard holds while the eye moved less than this from where it was counted.
pub const SHADOW_GUARD_MOVE_M: f32 = 16.0;

/// Default hour when nobody asks: noon.
pub const DEFAULT_HOUR: f64 = 12.0;

/// What a regional view takes out of the frame's rows: SF's light grids, probes and liquids.
fn regional_rows(lx: &mut [[f32; 4]; LX_LEN]) {
    lx[LX_FLAGS] = [f32::from_bits(0x3f80_0000 | LX_BIT_REGIONAL), 0., 0., 0.];
    lx[LX_FAR_SHADOW_VP..=LX_FAR_SHADOW_PARAMS].fill([0.; 4]);
    lx[LX_SPARE] = [0.; 4];
    lx[LX_LIQUID_0] = [0.; 4];
    lx[LX_LIQUID_1] = [0.; 4];
    lx[17][3] = 0.;
    lx[28][0] = 0.;
}

/// A software GI request still needs the local emitter list. Only the
/// compiled traced gather can take over its bounce. Keep glass transmission.
fn frame_pbr_rows(
    lx: &mut [[f32; 4]; LX_LEN],
    sources: &crate::pbr_lighting::Sources,
    eye: glam::Vec3,
    sun: glam::Vec3,
    compiled: &ShaderFeatures,
    gi_requested: bool,
) {
    sources.write(eye, sun, lx);
    if compiled.rt_gi && gi_requested && crate::rt_scene::rt_emissive_bounce() {
        lx[28][0] = 0.;
    }
}

#[test]
fn lumen_software_emitter_survives_a_denied_gather() {
    use crate::authored::{F_BLEND, F_GLASS, GpuMaterial};
    use crate::scene::{GpuObject, ObjectKind, Vertex};
    use glam::Vec3;
    let mut sources = crate::pbr_lighting::Sources::default();
    sources.register(&[GpuMaterial {
        base: [1., 1., 1., 0.5],
        flags: F_GLASS | F_BLEND,
        emissive: [3., 2., 1., 0.],
        ..GpuMaterial::vertex_colour()
    }]);
    let pane = GpuObject::new(ObjectKind::Model, [0.; 3], [1.; 3], 0, 3, 0);
    let vertices = [Vec3::ZERO, Vec3::X, Vec3::Z].map(|p| Vertex { pos: p.into(), normal: 0, color: 0 });
    sources.ingest(&[pane], &vertices, &[0, 1, 2], 0, 0);
    let mut rows = [[0.; 4]; LX_LEN];
    for (compiled, requested, bounce, emitters) in [
        (true, true, true, 0.),
        (false, true, true, 1.),
        (true, false, true, 1.),
        (true, true, false, 1.),
    ] {
        let features = ShaderFeatures { rt_gi: compiled, ..ShaderFeatures::NONE };
        crate::rt_scene::with_rt_emissive_bounce(bounce, || {
            frame_pbr_rows(&mut rows, &sources, Vec3::Y, Vec3::Y, &features, requested);
        });
        assert_eq!(rows[28], [emitters, 1., 0., 0.], "compiled {compiled}, requested {requested}, bounce {bounce}");
        assert_eq!(rows[46], [3., 2., 1., 0.]);
    }
}

/// The frame's rows from `LX_VSM` on: the sun pages' (empty until their pass writes them), the
/// glass types and the window openings, each in its own rows. No GPU, so a test can fill them.
pub(crate) fn frame_tail_rows(lx: &mut [[f32; 4]; LX_LEN], regional: bool, real_windows: bool, openings: Option<crate::window_openings::Rows>) {
    // A missing page pass (including a cold frame) must see only cascades.
    lx[LX_VSM..].fill([0.; 4]);
    if real_windows {
        lx[LX_GLASS..LX_OPENINGS].copy_from_slice(&crate::glass_types::rows(regional));
    }
    if let Some(rows) = openings {
        lx[LX_OPENINGS..LX_CLIP].copy_from_slice(&rows);
    }
}

/// The whole of `lx` for one frame over `lx` as the features and passes left it.
#[cfg(test)]
pub(crate) fn test_frame_rows(lx: &mut [[f32; 4]; LX_LEN], regional: bool, real_windows: bool, openings: Option<crate::window_openings::Rows>) {
    if regional {
        regional_rows(lx);
    }
    frame_tail_rows(lx, regional, real_windows, openings);
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct LookUniform {
    key_dir: [f32; 4],
    key: [f32; 4],
    rim_dir: [f32; 4],
    rim: [f32; 4],
    hemi_sky: [f32; 4],
    hemi_ground: [f32; 4],
    ambient: [f32; 4],
    env_class: [f32; 4],
    sh: [[f32; 4]; 9],
    fog: [f32; 4],
    fog_color: [f32; 4],
    cam_pos: [f32; 4],
    cam_fwd: [f32; 4],
    inv_view_proj: [[f32; 4]; 4],
    cascade_vp: [[[f32; 4]; 4]; 3],
    cascade_split: [f32; 4],
    cascade_bias: [[f32; 4]; 3],
    sun: [f32; 4],
    beta_r: [f32; 4],
    beta_m: [f32; 4],
    beta_sum: [f32; 4],
    mean: [f32; 4],
    tw: [f32; 4],
    tw2: [f32; 4],
    horizon: [f32; 4],
    ground: [f32; 4],
    dg0: [f32; 4],
    dg1: [f32; 4],
    dg2: [f32; 4],
    haze_tint: [f32; 4],
    veil_tint: [f32; 4],
    disc: [f32; 4],
    post0: [f32; 4],
    post1: [f32; 4],
    post2: [f32; 4],
    shadow_tint: [f32; 4],
    highlight_tint: [f32; 4],
    // see look_common.wgsl.
    ao_vp: [[f32; 4]; 4],
    ao_cam: [f32; 4],
    ao_fwd: [f32; 4],
    ao_params: [f32; 4],
    field: [f32; 4],
    // the sky model's zenith radiance (computeSkyModel's zenithRadiance),
    // with `horizon` the two colours of the JS `skyDomeRadiance`.
    dome_zenith: [f32; 4],
    // the room drive (rooms.rs `drive`): (dusk, occupancy, shop occupancy, cool share), (office share, pixel angle).
    rooms_env: [f32; 4],
    rooms_work: [f32; 4],
    // the weather's dome (`upperFromRow`): overcast, isotropy, desaturation; tint.
    wx: [f32; 4],
    wx_tint: [f32; 4],
    cove: [f32; 4],
    // the filmic display transform (eo-look `tone::filmic_curve`): contrast a, shoulder d, b, c
    tone: [f32; 4],
    // x filmic on (1/0), y chroma gain, z the camera look on (1/0), w the season's dryness
    // (eo_look::season::current, 0 green .. 1 golden; read by nothing yet)
    tone2: [f32; 4],
    // the filmic transform's white balance (eo-look `tone::filmic_white_balance`), rows
    wb: [[f32; 4]; 3],
    // the playable house at 21 Beaver Street (house.rs, fitted_finish.wgsl,
    // window_optics.wgsl, porch_light.wgsl): all zero while it is not installed.
    enclosure_frame: [[f32; 4]; 4],
    dining_lamp: [f32; 4],
    table_light: [[f32; 4]; 3],
    oak_finish: [[f32; 4]; 3],
    fitted_finish: [[f32; 4]; 2],
    kitchen_frame: [[f32; 4]; 5],
    front_daylight: crate::front_daylight::Field,
    wall_sample: [f32; 4],
    wall_overcast: [f32; 4],
    window_sample: [f32; 4],
    porch_light: [[f32; 4]; 7],
    // x: the open sky's upward irradiance over pi (eo-look `sky_irradiance_up`; the
    // house's measured rooms scale their sky transfer by it)
    house_sky: [f32; 4],
    // the landmark decks (deck_rooms.rs `uniform`; landmarks_deck.wgsl, `SF_LANDMARK_ACCESS`): the
    // player's room (min, w its sky visibility, < 0 none; max) and the player's feet (w height, 0 none).
    deck_room_min: [f32; 4],
    deck_room_max: [f32; 4],
    deck_player: [f32; 4],
    // the lift cars this frame (lift_car.rs `uniform`; lift_car.wgsl): each shown car's floor middle and heading.
    lift_cars: [[f32; 4]; crate::lift_car::SLOTS],
    // each car's light scale (lift_car.rs `light_scales`: 1, or in a station's zone the station's)
    lift_light: [[f32; 4]; crate::lift_car::SLOTS / 4],
    // (`--z-stabilize`) camera-relative reversed-Z view-projection matrix (camera.rs `view_proj_rel`)
    view_proj_rel: [[f32; 4]; 4],
    // the lighting additions (`LightingOptions`), all zero while every one is off.
    // Rows (`LX_*`; mirrored in look_common.wgsl):
    //   0      flags: x the feature bits (`LightingOptions::flags_word`, read with
    //          bitcast<u32>), y z w the ground bounce's sun exitance (0: off)
    //   1-8    far shadow (far_shadow.rs, far_shadow.wgsl): per ring (rows 1-4,
    //          5-8) the three affine rows of world -> its map's clip space,
    //          then (front layer, normal offset, tap offset, fade-out distance)
    //   9      far shadow params (rings drawn, edge fade, radial fade start share)
    //   10-11  ambient volume: origin, scale, plane mapping
    //   12     probe grid params
    //   13     light shadow params
    //   14     smooth time params
    //   15     spare
    // Rows 1-15 are what the features set (`LookGpu::set_lighting_params`); row 0 x is written from the options.
    sources: [f32; 4],
    lx: [[f32; 4]; LX_LEN],
}

/// Bytes of the look uniform (the WGSL `Look` struct), and where its `lx` rows start.
pub const LOOK_UNIFORM_BYTES: usize = std::mem::size_of::<LookUniform>();
pub const LOOK_LX_OFFSET: usize = std::mem::offset_of!(LookUniform, lx);
pub(crate) const SAMPLE_KEY: u64 = std::mem::offset_of!(LookUniform, key_dir) as u64;
pub(crate) const SAMPLE_FORWARD: u64 = std::mem::offset_of!(LookUniform, cam_fwd) as u64;
pub(crate) const SAMPLE_INV_VP: u64 = std::mem::offset_of!(LookUniform, inv_view_proj) as u64;

// The daylight model already integrates the Lambertian lower hemisphere.
// Keep the total and the part driven by direct sun separate, in the same
// weather grade as apply_daylight. The shader applies daylight weight once.
fn ground_daylight(d: &eo_look::phys::Daylight, grade: [f64; 3]) -> [[f32; 3]; 2] {
    let total = d.face_split([0., -1., 0.]).ground;
    let sky = d.face_split([0., 1., 0.]).sky;
    let solar = eo_look::bounce::sh_ground_sun(total, sky, d.key, d.sun[1], 1.);
    [total, solar].map(|rgb| [0, 1, 2].map(|i| (rgb[i] * grade[i]) as f32))
}

fn write_ground_daylight(u: &mut LookUniform, [ground, solar]: [[f32; 3]; 2]) {
    // sh[0..4].w carry wind, cloud attenuation and the reference exposure.
    for c in 0..3 {
        u.sh[4 + c][3] = ground[c];
    }
    u.sh[7][3] = solar[0];
    u.sh[8][3] = solar[1];
    u.lx[23][3] = solar[2];
}

/// Precompute the frame-constant ambient occluder, soffit, and ground-lobe terms
/// into `u.lx[16..24]` so `ambient.wgsl` avoids redundant per-pixel SH9 reads and
/// physical-sky branches across every city fragment pipeline (reducing Apple AGX VGPR pressure).
fn populate_occluder_lx(u: &mut LookUniform, phys_sky: bool) {
    let w = if phys_sky { u.hemi_sky[3].clamp(0.0, 1.0) } else { 0.0 };
    let le = crate::light_env::current();
    let bounce_mul = if le.shader_active() { (le.bounce_gain * le.floor_bounce_gain).clamp(0.0, 4.0) } else { 1.0 };
    let lobe_albedo = (eo_look::bounce::LOBE_SKY_ALBEDO as f32) * bounce_mul;
    let deck_albedo = (eo_look::occluder::DECK_ALBEDO as f32) * bounce_mul;
    let any_bounce_sun = u.lx[0][1] > 0.0 || u.lx[0][2] > 0.0 || u.lx[0][3] > 0.0;
    let env_scale = u.ambient[3] * u.env_class[0] * (1.0 - w);
    let sun_scale = w * 0.17 * (u.key_dir[1] * 1.5).clamp(0.0, 1.0);
    for c in 0..3 {
        let base_sh = u.sh[0][c] * 0.282095 - u.sh[6][c] * 0.315392 - u.sh[8][c] * 0.546274;
        let y_sh = u.sh[1][c] * 0.488603;
        let p_sky = (base_sh + y_sh).max(0.0);
        let p_gnd = (base_sh - y_sh).max(0.0);
        let sky_e = u.hemi_sky[c] + p_sky * w;
        let g_lobe = (u.hemi_ground[c] + p_gnd * w) * bounce_mul;
        let ls = (lobe_albedo * (u.hemi_sky[c] + u.ambient[c])).min(u.hemi_ground[c] * bounce_mul);
        let ls_full = (lobe_albedo * (sky_e + u.ambient[c])).min(g_lobe);
        let env_side = (u.sh[0][c] * 0.282095 + u.sh[6][c] * 0.157696 + u.sh[8][c] * 0.273137).max(0.0) * env_scale;
        let sun_canyon_k = u.key[c] * sun_scale;
        let soffit_sun = if any_bounce_sun { u.lx[0][1 + c] } else { (g_lobe - ls_full).max(0.0) };
        u.lx[16][c] = 0.5 * (g_lobe - ls_full);
        u.lx[17][c] = sky_e + u.ambient[c] + env_side;
        u.lx[18][c] = 0.5 * (ls_full + u.ambient[c] + env_side) + sun_canyon_k;
        u.lx[19][c] = deck_albedo * (ls_full + soffit_sun);
        u.lx[20][c] = deck_albedo * ls_full;
        u.lx[21][c] = ls;
        u.lx[22][c] = g_lobe;
        u.lx[23][c] = (u.hemi_ground[c] + p_gnd * (0.60 * w)) * bounce_mul;
    }
    crate::light_balance::fill_lx(&mut u.lx, &u.sh, u.key, u.key_dir, u.hemi_sky, w); // (`--light-balance`) lx[16,22,18,19].w
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct ShadowCullParams {
    planes: [[f32; 4]; 18],
    camera: [f32; 4],
    object_count: u32,
    compact: u32,
    mask: u32,
    terrain: u32,
    /// the bounded lists' guard (bounds.rs): the light basis (x, y, z toward
    /// the sun), the eye in it (w 1 to count the guard), and per cascade the
    /// light-space box round the eye that holds the cascade's box for any
    /// view direction: x the half side, y the reach below the eye, z above.
    light: [[f32; 4]; 3],
    eye_l: [f32; 4],
    guard: [[f32; 4]; 3],
    /// the wide guard: per cascade its own box (light-space centre x, y and
    /// half side; z from, to) grown by what a turn of WIDE_DEG / 2 and the
    /// move the view key allows can shift it.
    wide: [[f32; 4]; 3],
    wide_z: [[f32; 4]; 3],
}

/// The JS refresh rotation (src/render/cascade-refresh.js, 'staggered'): the
/// near cascade every other frame, the middle and far ones every fourth, so
/// steady state is ONE shadow pass a frame. A camera jump (or a new clock)
/// refits all three at once (the module's pose convergence).
pub const REFRESH_SCHEDULE: [usize; 4] = [0, 1, 0, 2];
/// Cascade refresh masks with `--stable-car-shadows` (default on): cascade 0
/// refreshes every frame (60 Hz) so moving vehicles never desynchronise from
/// their near shadow on alternating frames, while cascades 1 and 2 keep their
/// 4-frame cadence. `--no-stable-car-shadows` restores `REFRESH_SCHEDULE`.
pub const REFRESH_MASKS_STABLE: [u32; 4] = [0b001, 0b011, 0b001, 0b101];

/// (`--one-cascade C`, eo-app's bench only; off: `u32::MAX`) the sun cascade every
/// frame refreshes, alone (`refresh_mask`).
static ONE_CASCADE: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(u32::MAX);

/// (`--one-cascade C`, VEGETATION-PLAN V0: a bench-only switch that forces one shadow
/// cascade for the whole frame) every frame refreshes sun cascade `c` and no other, so a
/// path's shadow cost is one cascade's on every frame, not the staggered rotation's mix.
/// It is not a vegetation switch: every caster of the sun pass (buildings, cars, people,
/// props, plants) draws into cascade `c` alone, since the props' casters follow
/// `encoded_shadow_mask`; the other cascades keep the maps the first frame drew. What
/// vegetation adds to that cascade is for the per-family counters and timers to split.
/// None (the default, and always in play) leaves the refresh as it is. eo-app's bench sets
/// it from `PerfArgs::one_cascade` and refuses the switch anywhere else.
pub fn set_one_cascade(c: Option<usize>) {
    let v = c.filter(|&c| c < CASCADES).map_or(u32::MAX, |c| c as u32);
    ONE_CASCADE.store(v, std::sync::atomic::Ordering::Relaxed);
}

/// The cascade `--one-cascade` forces, if any.
pub fn one_cascade() -> Option<usize> {
    let v = ONE_CASCADE.load(std::sync::atomic::Ordering::Relaxed);
    (v != u32::MAX).then_some(v as usize)
}

/// The cascades an update refreshes (bit c). Every cascade when the maps must all be drawn
/// again (`force_all`: the first frame, or shadows back on), when the camera jumped or the
/// key light turned; else the rotation's (`REFRESH_MASKS_STABLE` with `stable`,
/// `REFRESH_SCHEDULE` without). `one` (`--one-cascade`) is that cascade alone on every
/// frame but a `force_all` one, the jumps and turns included.
pub fn refresh_mask(force_all: bool, jumped: bool, turned: bool, stable: bool, rotation: usize, one: Option<usize>) -> u32 {
    let all = (1u32 << CASCADES) - 1;
    match one {
        Some(c) if !force_all && c < CASCADES => 1 << c,
        _ if force_all || jumped || turned => all,
        _ if stable => REFRESH_MASKS_STABLE[rotation % REFRESH_MASKS_STABLE.len()],
        _ => 1u32 << REFRESH_SCHEDULE[rotation % REFRESH_SCHEDULE.len()],
    }
}

/// Keep the normal cadence unless the old box would clamp samples from
/// this view. Use the six normalized culling planes (distances in metres).
/// For a plane, the least distance over a rectangular frustum slice is
/// attained at an extreme corner on one of its two end faces.
fn shadow_coverage_mask(
    mut mask: u32,
    cam: &CascadeCamera,
    held: &[shadow::Cascade; CASCADES],
    fitted: &[shadow::Cascade; CASCADES],
    blend: bool,
    soft: bool,
) -> u32 {
    if mask == (1 << CASCADES) - 1 {
        return mask;
    }
    let h = (0.5 * cam.fov_y_deg.to_radians()).tan();
    let eye = glam::DVec3::from(cam.eye);
    let forward = glam::DVec3::from(cam.forward);
    let right = glam::DVec3::from(cam.right) * (cam.aspect * h);
    let up = glam::DVec3::from(cam.up) * h;
    for c in 0..CASCADES {
        let bit = 1 << c;
        let old = &held[c];
        if mask & bit != 0 || old.view_proj == fitted[c].view_proj {
            continue;
        }
        let far = fitted[c].split_far;
        let mut near = if c == 0 { cam.near } else { fitted[c - 1].split_far };
        if blend && c > 0 {
            let start = if c == 1 { 0.0 } else { fitted[c - 2].split_far };
            near -= (near - start) * shadow::CASCADE_BLEND_BAND;
        }
        let clearance = |plane: [f32; 4]| {
            let n = glam::DVec3::new(plane[0] as f64, plane[1] as f64, plane[2] as f64);
            let slope = n.dot(forward) - n.dot(right).abs() - n.dot(up).abs();
            n.dot(eye) + plane[3] as f64 + slope * if slope < 0.0 { far } else { near }
        };
        // lk_cascade / lk_cascade_soft: normal offset at grazing, the
        // capped search disc or tent, and a texel for bilinear support.
        let texel = old.texel_world;
        let offset = old.normal_bias + 1.65 * texel;
        let radius = if soft { eo_look::penumbra::search_radius_texels(texel).min(6.0) } else { 0.0 };
        let xy = offset + (radius.max(1.0) + 1.0) * texel;
        // A projected tap can move in depth along both plane gradients.
        let z = offset + 2.8 * old.depth_bias_m
            + radius * texel * std::f64::consts::SQRT_2 * eo_look::penumbra::MAX_PLANE_SLOPE;
        for (i, &plane) in old.planes.iter().enumerate() {
            let room = clearance(plane);
            let guard = if i < 4 { xy } else { z };
            if room < guard {
                let fresh = clearance(fitted[c].planes[i]);
                // Some newly fitted corners also have a tight margin.
                // Repainting the same edge cannot restore missing room.
                if fresh > room && (room < 0.0 || fresh >= guard || fresh - room > 2.0 * texel) {
                    mask |= bit;
                    break;
                }
            }
        }
    }
    mask
}

/// The count emulation's recovery cull of the shadow lists counts every
/// cascade, each against this update's fit (`encode_shadow_recovery_cull`):
/// for a cascade the frame does not refresh, that is nearer the box its next
/// refresh culls with than the one its map still holds (after a fast turn the
/// held box faces the old view).
/// The frame's own cull counts only the cascades it refreshes, so a recovery
/// on a frame refreshing the near cascade alone read the middle and far lists
/// as empty and bounded them to the margin; their next refresh overflowed into
/// another recovery, a 4-5 ms wait every fourth frame for as long as the loop
/// held. `--no-recovery-cascades` recovers with the frame's cascades alone.
pub struct RecoveryCascades;

thread_local! {
    static RECOVERY_CASCADES_SCOPE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

impl RecoveryCascades {
    /// The switch (eo-app accepts it; this crate reads it).
    pub const SWITCH: &'static str = "--no-recovery-cascades";

    /// Whether the recovery counts every cascade (unless `--no-recovery-cascades`,
    /// or a `with` scope on this thread says otherwise).
    pub fn wanted() -> bool {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        RECOVERY_CASCADES_SCOPE.with(|s| s.get()).unwrap_or_else(|| *ON.get_or_init(|| !std::env::args().any(|a| a == Self::SWITCH)))
    }

    /// Runs `body` with recoveries encoded meanwhile on this thread counting
    /// every cascade or not (tests: the two side by side in one process).
    pub fn with<R>(on: bool, body: impl FnOnce() -> R) -> R {
        let old = RECOVERY_CASCADES_SCOPE.with(|s| s.replace(Some(on)));
        struct Restore(Option<bool>);
        impl Drop for Restore {
            fn drop(&mut self) {
                RECOVERY_CASCADES_SCOPE.with(|s| s.set(self.0));
            }
        }
        let _restore = Restore(old);
        body()
    }
}

/// The cull uniform with every cascade in its mask, each against `fitted`
/// (this update's fit, 6 planes a cascade; `RecoveryCascades`), or None when
/// the frame's own already holds them all.
fn every_cascade(p: &ShadowCullParams, fitted: &[[f32; 4]; 18]) -> Option<ShadowCullParams> {
    let all = (1u32 << CASCADES) - 1;
    (p.mask != all).then_some(ShadowCullParams { planes: *fitted, mask: all, ..*p })
}
/// A camera move larger than this between two updates refreshes every cascade.
pub const CONVERGE_JUMP_M: f32 = 4.0;

fn v4(a: [f64; 3], w: f64) -> [f32; 4] {
    [a[0] as f32, a[1] as f32, a[2] as f32, w as f32]
}

/// Two daylights `t` (0..1) of the way from `a` to `b` (`--smooth-time`: the
/// keyframe minutes either side of the hour): every number linear, the sun's
/// direction renormalised; the tables are `a`'s (one weather, one medium).
fn lerp_daylight(a: &eo_look::phys::Daylight, b: &eo_look::phys::Daylight, t: f64) -> eo_look::phys::Daylight {
    let t = t.clamp(0.0, 1.0);
    let m = |x: f64, y: f64| x + (y - x) * t;
    let m3 = |x: [f64; 3], y: [f64; 3]| [m(x[0], y[0]), m(x[1], y[1]), m(x[2], y[2])];
    let mut d = a.clone();
    d.weight = m(a.weight, b.weight);
    d.density = m(a.density, b.density);
    let s = m3(a.sun, b.sun);
    let n = (s[0] * s[0] + s[1] * s[1] + s[2] * s[2]).sqrt().max(1e-12);
    d.sun = s.map(|v| v / n);
    d.sun_toa = m3(a.sun_toa, b.sun_toa);
    d.key = m3(a.key, b.key);
    d.env_sh = std::array::from_fn(|k| m3(a.env_sh[k], b.env_sh[k]));
    d.env_sh_ground = std::array::from_fn(|k| m3(a.env_sh_ground[k], b.env_sh_ground[k]));
    d.ground = m3(a.ground, b.ground);
    d.e_h = m(a.e_h, b.e_h);
    d
}

/// Quality settings (`--shadow-map`, `--no-shadows`).
#[derive(Clone, Copy, Debug)]
pub struct LookOptions {
    /// Use shared material maps and exposure profiles in the camera and ray passes.
    pub physical_materials: bool,
    /// An explicit lighting override is independent of the material workflow.
    pub surface_lighting: Option<bool>,
    /// Stabilize traced reflections on physical materials.
    pub stable_reflections: bool,
    /// Preserve directional grain and highlights on brushed metal.
    pub brushed_metal: bool,
    /// Apply the calibrated Blender sRGB camera to the complete displayed frame.
    pub blender_camera: bool,
    pub shadow_map: u32,
    pub shadows: bool,
    /// scene-scale occlusion + one bounce (`--no-ao` turns it off).
    pub ao: bool,
    /// the facade pass's switches (`facade::RUN_*`; `--no-facade-age`, `--no-facade-detail`, `--no-atlas2`, `--no-probe`).
    pub facade: u32,
    /// clouds, weather, night lights and the camera finish (sky.rs).
    pub sky: crate::sky::SkyOptions,
    /// the water pass (`--no-water`: the flat sea quad, as before).
    pub water: bool,
    /// the water pass's features (water.rs `FEAT_*`; `--no-water-instanced`, `--no-water-brdf`, `--no-water-body`, `--no-water-foam-cover`).
    pub water_features: u32,
    /// Shared optical profiles for marine and inland waters (opt-in at launch).
    pub water_profiles: bool,
    /// Resolve calm lake reflections and omit cinematic film grain (`--clear-water`).
    pub clear_water: bool,
    /// Wind waves and depth-dependent clarity on inland water (`--water-waves`).
    pub water_waves: bool,
    /// Horizon-aware reflections and submerged light filtering (--wave-optics).
    pub wave_optics: bool,
    /// Directional gusts on inland ripples, gated by wave optics.
    pub lake_gusts: bool,
    /// Use the sky pass's spectral scale for reflected light.
    pub cinematic_reflections: bool,
    /// Cylindrical lens streaks and vertically oval out-of-focus highlights.
    pub anamorphic: bool,
    /// the water's iteration-2 and -3 parts left out on top of the command
    /// line's (eo-water `switches` bits; the quality tier's: eo-app quality.rs
    /// leaves `switches::LEAN` out below high unless `--water-lean`); 0 draws
    /// every part the command line keeps.
    pub water_parts_off: u32,
    /// Opt-in wave-driven underwater lighting and camera.
    pub water_optics: bool,
    pub ocean_life: bool,
    /// Instanced reef forms from the licensed procedural collection.
    pub ocean_reef: bool,
    /// Compensate the camera for daylight lost along the path down to the eye.
    pub dive_exposure: bool,
    /// Camera-relative dive rays and flexible reef kelp.
    pub dive_detail: bool,
    /// Locally shaped bull-kelp canopy and eelgrass shoots.
    pub coastal_habitat: bool,
    pub reef_kelp: bool,
    pub reef_canopy_light: bool,
    /// Spectral water-column daylight and soft projected canopy cover.
    pub dive_daylight: bool,
    /// Verified coastal material scans on the submerged bed and rock faces.
    pub reef_materials: bool,
    pub reef_rocks: bool,
    /// The opt-in underwater environment additions (`ocean_life::ENV_*`:
    /// `--pier-piles`, `--kelp-variety`, `--fish-flight`, `--bed-ripples`); 0 draws as before.
    pub habitat_env: u32,
    /// Local water attenuation in the Aquatic Park Cove preview.
    pub cove_detail: bool,
    pub cove_canopy: bool,
    pub cove_sediment: bool,
    pub cove_daylight: bool,
    /// the CC0 scanned sets' switches (`cc0::RUN_*`; `--no-cc0` and the per-feature `--no-cc0-*`).
    pub cc0: u32,
    /// The opt-in lighting additions (`--quality`, `--cascade-blend`, ...), all off by default.
    pub lighting: LightingOptions,
    /// The sun cascades' casters drawn with a slope-scaled depth bias
    /// (`--shadow-slope-bias`; `SLOPE_BIAS_SCALE`): surfaces the sun grazes
    /// stop shadowing themselves in stripes. Off: the maps as before.
    pub shadow_slope_bias: bool,
    /// Stable vehicle shadows (`--stable-car-shadows`, default on;
    /// `--no-stable-car-shadows` restores the prior staggered schedule and
    /// unbiased agent caster pass): refreshes cascade 0 every frame, applies
    /// slope-scaled depth bias to vehicle shadow casters, uses geometric
    /// normals for vehicle shadow bias, casts player car at LOD 0 in C0, and
    /// suppresses stale previous-frame half-res contact shadows on vehicles.
    pub stable_car_shadows: bool,
    /// Launch-only near directional pages. Keep the cascades for misses.
    pub virtual_shadow_maps: bool,
    /// Launch-only fine sun pages for specialized object receivers.
    pub vsm_compact_receivers: bool,
    /// Launch-only alpha-tested UV0 masks for static sun cascades and pages.
    pub sun_cutout_shadows: bool,
    /// Smooth clearcoat and shadow normals on the private coupe atlas only.
    pub coupe_reflections: bool,
    /// Use the textured coupe's metallic base coat beneath its clear lacquer.
    pub coupe_metallic: bool,
    /// Clear front and ruby rear outer lenses over the coupe optics.
    pub coupe_lens_glass: bool,
    /// Recessed barrels, machined brake tracks and cleared alloys on bound vehicles.
    pub wheel_finish: bool,
    pub rotor_pbr: bool,
    /// Shared 4K enamel for the non-rotating caliper casting.
    pub caliper_pbr: bool,
    /// Platform fixtures, rail finishes and interior reflections (`--rail-lighting`).
    pub rail_lighting: bool,
    /// Layered glazing, exposed metal and scene reflections within rail lighting.
    pub rail_finish: bool,
    /// (`--tree-shadow-detail`) A street tree's near sun shadow from its middle level
    /// (props.rs `set_tree_shadow_detail`). Read every frame.
    pub tree_shadow_detail: bool,
    /// Surface weathering that reads (`--grime 1|2`, stage W1; weathering.rs):
    /// 0 off (the frame as before), 1 high, 2 hyper. Carried to the shaders in
    /// the frame switches (`facade::grime_bits`).
    pub grime: u8,
    /// Street life (`--street-life 1|2`, stage W2b; street_life.rs): litter
    /// and leaves on the walks and in the gutters, graffiti and posters on
    /// ground floors and freeway columns. 0 off (the frame as before), 1 high,
    /// 2 hyper. Carried in the frame switches (`facade::street_life_bits`).
    pub street_life: u8,
    /// The photographic finish (`--photo-finish 1|2`, stage W4; photo.rs,
    /// look_photo.wgsl): a camera's response, sensor noise and lens in the post
    /// pass, San Francisco's measured air in the sky's tables and aerial
    /// perspective, a lens's bloom (sky.rs). 0 off (the post pass and the sky as
    /// before), 1 high, 2 hyper.
    pub photo_finish: u8,
    /// The look profile (`--look default|cinematic`, `--no-look`; eo-look
    /// `cinematic`): `Default` is today's frame; `Cinematic` the graded look the
    /// high and hyper tiers turn on. Its shader code sits behind `SF_CINEMATIC`
    /// (`ShaderFeatures::cinematic`); the sky reads `SkyOptions::cinematic`.
    pub look: eo_look::cinematic::LookProfile,
    /// The sun's first bounce off the sunlit walls round each point
    /// (`--sun-bounce`; surfaces_ao_sun.wgsl, eo-look `sun_bounce`): the
    /// occlusion pass gathers it from the far sun map's ring 1 as a reflective
    /// shadow map, each sunlit wall's radiance less the rig's stand-in for it,
    /// into the bounce channel. Needs `lighting.far_shadows` and `ao`. Off: the
    /// frame as before (its code is compiled out, `ShaderFeatures::sun_bounce`).
    pub sun_bounce: bool,
    /// (`--sun-bounce-reach`, with `--sun-bounce`; eo-look `sun_bounce::REACH_M`)
    /// the gather's disc out to 64 m in light space: a wide street's sunlit far
    /// front lies 23 m and more out under a high sun, past most of the 32 m
    /// disc, and its warm light is most of what a shaded street has besides
    /// the sky's blue. A run bit (look.ao_params.w bit 4), the same samples.
    /// On by default; `--no-sun-bounce-reach` keeps the 32 m disc (the frame
    /// as before).
    pub sun_bounce_reach: bool,
    /// (`--bounce-color`, with `--sun-bounce`; eo-look `sun_bounce::contribution_of`,
    /// far_shadow.rs `ALBEDO_FORMAT`) the sun bounce carries each sunlit
    /// wall's own colour: ring 1 of the far sun map keeps an albedo layer
    /// beside its depth (a reflective shadow map's flux layer, Dachsbacher and
    /// Stamminger 2005), each caster's diffuse albedo, and the gather reads
    /// it in place of the walls' one constant albedo. A run bit
    /// (look.ao_params.w bit 6) over code compiled in only with it
    /// (`ShaderFeatures::bounce_color`). Off by default everywhere: the frame
    /// as before.
    pub bounce_color: bool,
    /// (`--canopy-light`; canopy.rs, surfaces_ao.wgsl `ao_canopy`) the trees'
    /// crowns over the ground in a map round the eye: the occlusion pass takes
    /// the sky they hide off a surface under them and adds the sun's beam their
    /// leaves scatter down. Needs `ao`; eo-app writes the map (props/canopy_feed.rs).
    /// Off by default everywhere: the frame as before (its code compiled out,
    /// `ShaderFeatures::canopy_light`).
    pub canopy_light: bool,
    /// The occlusion's multi-bounce at each surface's own diffuse albedo, per
    /// channel, on the indirect diffuse (`--ao-albedo`; surfaces_ao_use.wgsl
    /// `ao_multi_bounce_albedo`) instead of the JS's single albedo of 0.7.
    /// Off: the frame as before (compiled out, `ShaderFeatures::ao_albedo`).
    pub ao_albedo: bool,
    /// The sun's penumbra (`--soft-shadows`; look_light.wgsl
    /// `lk_cascade_soft`, eo-look `penumbra`): the cascades' comparison
    /// filtered over the sun's disc (0.5334 degrees) at the distance of the
    /// edge that casts it, found from the casters' depth round the point. Off:
    /// the frame as before (compiled out, `ShaderFeatures::soft_shadows`).
    pub soft_shadows: bool,
    /// The screen-space indirect light (`--screen-gi`; surfaces_ao_gi.wgsl,
    /// surfaces_ao_gi_filter.wgsl, eo-look `screen_gi`): the occlusion pass
    /// as a visibility-bitmask gather out to 12 m (each sample a surface of
    /// some thickness, so a rail or a pole hides only its own sliver), blended
    /// into a reprojected history and filtered over its plane, its bounce
    /// the light of the walls and streets round each point in place of the
    /// rig's. Needs `ao`. Off: the frame as before (the gather, the history
    /// and the filter are compiled out, `ShaderFeatures::screen_gi`).
    pub screen_gi: bool,
    /// The light of what hides the sky (`--occluder-light`; ambient.wgsl
    /// `amb_irradiance`, eo-look `occluder`): with the ambient volume, the
    /// blocked sky is lit by the shaded walls' own exitance (their sky, the
    /// street below them and each other) instead of the rig's sunlit-street
    /// lobe, the street's lobe keeps its sky part only as far as the street
    /// sees the sky, and the sun bounce adds a sunlit wall's sun part whole.
    /// Off: the frame as before (compiled out, `ShaderFeatures::occluder_light`).
    pub occluder_light: bool,
    /// The environment's colour from the sky the frame paints (`--dome-env`;
    /// eo-look `env_sh_with_dome_colour`): the environment SH every lit
    /// surface reads for its diffuse environment and its rough reflections
    /// (the shaders' `lk_sh`) keeps the analytic dome's light and takes the
    /// painted dome's colour (the haze's grey low sky, not the analytic deep
    /// blue). CPU only, nothing in the shaders; off: the frame as before.
    pub dome_env: bool,
    /// (`--dome-yield`, with `--dome-env`; eo-look
    /// `env_sh_with_dome_colour_yielding`) the painted dome's colour only over
    /// the analytic dome's share of the frame: by a clear day the environment is
    /// the physical daylight's own (its atmosphere's sky, the weather's cirrus and
    /// haze), not recoloured by the analytic dome's paint. On by default;
    /// `--no-dome-yield` recolours the physical daylight too (the frame as before).
    pub dome_yield: bool,
    /// The cars' materials and lamps (`--car-materials`; agents_draw.wgsl
    /// `ag_car_*`, eo-agents `CookOptions::car_materials`): 0 off (the frame
    /// as before), 1 on. Its shader code sits behind `SF_CAR_MATERIALS`
    /// (`ShaderFeatures::car_materials`); the agents read the level from
    /// their parameters (agents.rs `AgParams::misc.y`).
    pub car_materials: u8,
    /// The cars' occlusion of the street round them (`--car-contact`;
    /// eo-render agents_contact.rs and .wgsl, a pass of its own after the city
    /// pass, made only when on): 0 off (no pass, the agents' module as
    /// before), 1 on.
    pub car_contact: u8,
    /// The cars' reflections of the street's brightest lights at any distance
    /// (`--car-reflections`; agents_draw.wgsl `ag_car_far_lights`, with
    /// `--car-materials` only): 0 off (the frame as before), 1 on. Its shader
    /// code sits behind `SF_CAR_REFLECTIONS` (`ShaderFeatures::car_reflections`).
    pub car_reflections: u8,
    /// The cars' lamps as a driver works them and as lights of the street
    /// (`--car-lamps`; agents_draw.wgsl `ag_lamp`, agents_lamps.wgsl in the
    /// light gather, with `--car-materials` only): 0 off (the frame as before),
    /// 1 on. Its shader code sits behind `SF_CAR_LAMPS` (`ShaderFeatures::car_lamps`).
    pub car_lamps: u8,
    /// The cars in the wet (`--car-wet`; agents_contact.wgsl `ag_ct_wet`, with
    /// `--car-materials` and `--car-contact`): 0 off (the frame as before), 1 on.
    /// Its shader code sits behind `SF_CAR_WET` (`ShaderFeatures::car_wet`).
    pub car_wet: u8,
    /// The cars' finish as the street wears it (`--car-finish`; agents_draw.wgsl
    /// `ag_car_finish_*`, with `--car-materials`): metallic flake glinting in the
    /// sun and orange peel in the lacquer, the road's film up the lower body,
    /// dust on the roof, bonnet and glass, faded lacquer on old cars, green-grey
    /// automotive glass over a dim cabin, rain beading on the bodies and glass:
    /// 0 off (the frame as before), 1 on. Its shader code sits behind
    /// `SF_CAR_FINISH` (`ShaderFeatures::car_finish`).
    pub car_finish: u8,
    /// The natural-detail shading (`NATURE_*` bits; eo-app `--foliage-light`,
    /// `--temporal-lod-fade`, `--turf`, `--palm-detail`, `--hill-cover`, `--ground-cover`, `--bare-ground`,
    /// `--palm-variety`, `--crown-light`, `--far-palms`, `--prop-far-shadow`, `--hill-relief`, `--leaf-shade`,
    /// `--wet-foliage`, `--lawn-albedo`, `--lawn-pattern`, `--lawn-tone`, `--lawn-keep`): 0 (the default) is the frame as before,
    /// and each bit's shader code is compiled out while it is off (`sf_select`).
    pub nature: u32,
    /// AAA photoreal building & skyline shaders (`AAA_*` bits; eo-app `--aaa-buildings`
    /// / `--no-aaa-buildings` and per-feature `--no-skyline-*` / `--no-building-clouds`):
    /// 0 (the default in `medium`) compiles out completely; enabled in `high`/`hyper` and `--play`.
    pub aaa_buildings: u32,
    /// Photoreal bridge, viaduct & tunnel weathering (`--structure-weather` /
    /// `--no-structure-weather`; `SF_STRUCTURE_WEATHER`, structures.wgsl): expansion joints,
    /// drainage scuppers, concrete pour lifts, damp fascia streaks, barrier scuffs, and
    /// tunnel tile/crown luminaire response. Off by default (compiled out).
    pub structure_weather: bool,
    /// Live traffic & emergency vehicle lighting (`--car-signals` / `--no-car-signals`;
    /// `SF_CAR_SIGNALS`, agents_draw.wgsl, agents_lamps.wgsl): ~1.4 Hz turn blinkers, dual
    /// hazards, red brake + CHMSL, white reverse lamps, auto headlamps, emergency lightbar
    /// strobes with ground spill, and optional incident smoke/debris FX. Off by default.
    pub car_signals: bool,
    /// Optional severe-incident smoke/steam/debris FX when `--car-signals` is on
    /// (`--no-injury-fx` disables them while keeping turn/brake/reverse/strobe signals active).
    pub injury_fx: bool,
    /// (`--grade-retune` / `--no-grade-retune`; under `--look cinematic`) the cinematic
    /// grade's retuned day and golden-hour keys (eo-look `grade::RETUNE_GRADE_KEYS`, and
    /// under the camera model cine_post.rs `CAM_GRADE_KEYS_RETUNE`, its white balance's
    /// preset with them). Off by default: the grade's tables are baked from the keys as
    /// before (`ShaderFeatures::grade_retune`; no shader code, the tables are baked at start).
    pub grade_retune: bool,
    /// (`--interior-pbr` / `--no-interior-pbr`; off by default, in no tier) the walkable
    /// market's interior shading inside its enclosure (`LookGpu::interior_enclosure`): the
    /// outdoor sky and rim sealed out, an indoor reflection environment, the practicals as
    /// linear tubes with a contact shadow, a clearcoat on the glossy floor and goods, the
    /// bottles' rim thickness, close contact occlusion. Compiled in only with the market
    /// loaded (`ShaderFeatures::interior_pbr`, `// sf:INTERIOR_PBR`); off, the frame as before.
    pub interior_pbr: bool,
    /// (`--house-cycles-pbr` / `--no-house-cycles-pbr`; off by default, in no tier) Blender
    /// Cycles-calibrated interior shading inside active `InteriorVolume`s: crisp `uv4k` roughness
    /// & Cycles AO preservation, dielectric clearcoat glaze (`F0 = 0.04`), Charlie/velvet
    /// microfiber fabric sheen, and full-strength indoor mirror & glazed RT reflections.
    /// Compiled in only when active (`ShaderFeatures::house_cycles_pbr`, `// sf:HOUSE_CYCLES_PBR`);
    /// off compiles out completely (`0.00 ms`, bit-identical output).
    pub house_cycles_pbr: bool,
    /// (`--rt-refine` / `--no-rt-refine`; off by default, in no tier) the ray-traced light's
    /// refinements with `--rt-gi` or `--rt-reflect`: near-camera ray offsets and history
    /// tolerances that keep small things (shelves, kerbs, sills), emissive surfaces lighting
    /// and reflecting, a normal-aware upsample, a softer firefly cap, mirror-sharp reflections
    /// to roughness 0.11 and a sky floor in the traced shade. Compiled in only with it
    /// (`ShaderFeatures::rt_refine`, `// sf:RT_REFINE`); off, the traced frame as before.
    pub rt_refine: bool,
    /// (`--unified-reflect` / `--no-unified-reflect`; off by default) Unified physical reflector
    /// classification & shared reflection resolver across windows, water, wet streets, cars,
    /// metals, and glossy stone: removes the 0.152 glazing blur floor, enables all-normal SSR,
    /// shares live physical sky + volumetric clouds + skyline heightfield reflections across
    /// every glossy/mirror surface, and fixes hardware RT reflections on grazing clearcoat glass.
    pub unified_reflect: bool,
    /// (`--window-sunlight` / `--no-window-sunlight`; off by default) Real sunlight projection
    /// through window openings onto 3D interior room floors/walls/blinds with interior bounce GI,
    /// separated physically from outer dielectric Fresnel glass reflections (no 0.048 albedo crush
    /// or hazy 0.152 clearcoat sun halo).
    pub window_sunlight: bool,
    /// (`--glass-rt` / `--no-glass-rt`; off by default in all tiers) True 3D hardware ray-traced
    /// reflections on architectural glass (opaque kit, Blender GLB, landmark curtain walls, and
    /// blended transparent glass): full-resolution per-pane bowed-normal ray trace, textured
    /// opposing facades/trees/vehicles/streets, seamless skyline+cloud miss handoff, and physical
    /// double-pane dielectric Fresnel energy conservation.
    pub glass_rt: bool,
    /// (`--hybrid-rooms` / `--no-hybrid-rooms`; off by default in all tiers) Stage 2 Hybrid
    /// Interiors: Tier A real instanced 3D street-level rooms behind transparent double-pane
    /// glass (`<= 44–56 m` crossfade) + Tier B distortion-free 5-wall & 3-card Cycles-baked
    /// dual-atlas parallax rooms with live normal-mapped sunlight and mullion/blind shadows.
    pub hybrid_rooms: bool,
    /// (`--rt-shadows` / `--no-rt-shadows`; off by default in all tiers) Primary hardware
    /// ray-traced sun shadows over the full traced scene (buildings, streets, vehicles,
    /// pedestrians, street furniture, signs, boats, and dappled tree canopies): exports
    /// unshadowed direct sun irradiance + raster visibility into `GSlot::K`, traces a half-res
    /// 0.5334 deg solar-disc shadow pass with temporal + edge-aware filtering, and applies the
    /// exact shadow delta in `rt_composite`.
    pub rt_shadows: bool,
    /// Trace alpha-tested leaf cards in primary sun rays.
    pub rt_leaf_shadows: bool,
    /// Pose nearby primary sun leaf meshes with their current prop wind.
    pub rt_wind_leaf_shadows: bool,
    /// Mark wind motion for temporal reuse without smearing it in motion blur.
    pub foliage_velocity: bool,
    /// (`--turf-sward` / `--no-turf-sward`; off by default, in every tier and the play look)
    /// the mapped lawns as a mown sward: clumped narrow blades lit as a canopy (eo-render
    /// lawn_blades_sward.rs) and the lawn material past them (turf_sward.wgsl, `sf:TURF_SWARD`).
    pub turf_sward: bool,
    /// (`--natural-ground` / `--no-natural-ground`; off by default in every tier and in the play
    /// look) Unbuilt, unirrigated ground (hills, coastal scrub, wild grassland, trails) as a
    /// statistical canopy over its floor from class shares, slope, aspect and the season
    /// (terrain_cover.rs, terrain_cover.wgsl; `ShaderFeatures::natural_ground`).
    pub natural_ground: bool,
    /// The mapped lawns and their blades share one filtered field of growth and wear.
    pub natural_grass: bool,
    /// (`--clump-sward` / `--no-clump-sward`; off by default) Unified multi-scale
    /// clumped sward system: fine multi-species radial tufts, shared macro wear/soil/straw
    /// field across blades and terrain, continuous multi-octave ground anti-tiling, deep
    /// root-cavity micro-AO with directional clump shadowing, traveling 2D wind gusts, and
    /// live entity bending.
    pub clump_sward: bool,
    /// (`--rt-local-lights` / `--no-rt-local-lights`; default on when RT is active) Evaluate
    /// `SkyGpu`'s real per-frame `lt_frame` local lights (streetlamps, storefronts, neon signs,
    /// vehicle headlights/taillights) on night `RtScene` hits instead of the legacy 28 m
    /// procedural streetlamp grid. Inert when RT passes are off.
    pub rt_local_lights: bool,
    /// (`--street-pbr` / `--no-street-pbr`; off in `low`/`medium`, on in `high`/`hyper`/`--play`)
    /// Physically based street surface pass (`street_pbr.wgsl`, `SF_STREET_PBR`) and its
    /// carriageway relief, wear, glare, aggregate, plaza setts, and walk/kerb relief features.
    pub street_pbr: bool,
    /// (`--air-lens` / `--no-air-lens`; off in every tier and in the play look; under `--look
    /// cinematic`) the air and the lens (`ShaderFeatures::air_lens`, `SF_AIR_LENS`): the
    /// aerial-perspective table under the cinematic haze, its colour through the resolve, a
    /// horizon the far haze meets, the twilight sky, the overcast sun and the camera's
    /// highlights and sharpen (sky_volume.wgsl, sky_resolve.wgsl, look_cine_camera.wgsl,
    /// cine_post.rs). Off: its code compiled out, the frame as before.
    pub air_lens: bool,
    /// (`--cinematic-shaders` / `--no-cinematic-shaders`; off by default in every tier and the
    /// play look; acts only under `--look cinematic`) Phase 5/6 cinematic daylight, contact
    /// shadow, crepuscular sun-shaft, filmic halation/finish, 4K grain/micro-clarity and
    /// cinema-lens bloom weighting (`ShaderFeatures::cinematic_shaders`, `SF_CINEMATIC_SHADERS`).
    /// Off: restores the prior output and zero extra shader work on `medium`.
    pub cinematic_shaders: bool,
    /// Opt-in physical high-sun chromaticity in the near-city direct key.
    pub neutral_sun_key: bool,
    /// (`--game-cinematic` / `--no-game-cinematic`; opt-in, off in every tier and `--play-look`)
    /// Physically based game cinematography lookdev (`ShaderFeatures::game_cinematic`,
    /// `SF_GAME_CINEMATIC`): removes unmotivated world rim/indigo/veiling-glare lifts, tightens
    /// near-field outdoor GTAO/SSGI tangent bias & wet specular occlusion, adds anthropogenic
    /// stair/wall/handrail wear & micro-beveling, fixes vertical wall & handrail wetness routing,
    /// adds backlit botanical petal translucency on terraced switchback flowers, and upgrades
    /// post-TAA film grain to 2-octave dye-cloud grain at all resolutions. Off: compiled out, 0 ms.
    pub game_cinematic: bool,
    /// (`--rt-contact` / `--no-rt-contact`; off by default in every tier and the play look)
    /// Ray-traced contact grounding (rt_contact.rs): near-field traced occlusion folded into the
    /// occlusion target, and contact-true primary RT sun shadows (`ShaderFeatures::rt_contact`).
    /// Needs a traced scene (`--rt-shadows`, `--glass-rt`, `--rt-gi` or `--rt-reflect`).
    pub rt_contact: bool,
    /// Multi-volume interior lighting (`--interior-volumes` / `--no-interior-volumes`;
    /// `interior_volumes.rs`, `interior_volumes.wgsl`, `ShaderFeatures::interior_volumes`):
    /// seals sun/sky inside registered `InteriorVolume` enclosures, restores underground GTAO,
    /// routes Embarcadero through unified `look_light()`, activates parallax-corrected interior
    /// probes, shadowed hero interior practicals, and subterranean vault depth haze.
    /// Off by default (compiled out in `ShaderFeatures::ALL`/`NONE` unless enabled alongside
    /// `station` or `supermarket + interior_pbr`).
    pub interior_volumes: bool,
    /// (`--far-haze` / `--no-far-haze`; on in the play look, off elsewhere) the far city in the
    /// air's own haze away from the sun (`ShaderFeatures::far_haze`, sky_resolve.wgsl
    /// `// sf:FAR_HAZE`): the skyline aerial's daytime pull-back (`rs_aaa_vol`) is kept only
    /// toward the sun, so beside and away from it the city takes the medium's measured
    /// in-scatter and extinction. Off: its code compiled out, the frame as before.
    pub far_haze: bool,
    /// (`--far-filter` / `--no-far-filter`; on in the play look, off elsewhere) far glass filtered
    /// by its pixel footprint (`ShaderFeatures::far_filter`, far_box.wgsl and hlod_draw.wgsl
    /// `// sf:FAR_FILTER`): the pane-by-pane tilt that fades out once a pane is under a pixel
    /// comes back as the glass's roughness, so a far tower face reflects as its many panes do,
    /// not as one mirror. Off: its code compiled out, the frame as before.
    pub far_filter: bool,
    /// (`--pane-grid` / `--no-pane-grid`; off everywhere) every glass path on one pane model
    /// (`ShaderFeatures::pane_grid`, look_common.wgsl `glass_pane_slope`, `// sf:PANE_GRID`): the
    /// kit's, the authored buildings' (on their own storeys and bays, rooms.wgsl
    /// `rm_authored_pane`), the landmarks', the far layer's and the far box's panes tilt as glazing
    /// is set (~0.13 degree), so a facade reflects its street as one picture broken at the joints.
    /// Off: its code compiled out, the frame as before.
    pub pane_grid: bool,
    /// (`--shop-luminance` / `--no-shop-luminance`; off everywhere) a lit shop's room at its
    /// window's own luminance (`ShaderFeatures::shop_luminance`, rooms.wgsl
    /// `// sf:HYBRID_ROOMS&SHOP_LUMINANCE`): the hybrid shop room's surfaces take the light that
    /// gives the window its trade's cd/m2 at the hour's level (the rule `rm_room` holds), where
    /// they took about an eighth of it compressed toward 60 cd/m2. Works only with
    /// `hybrid_rooms`. Off: its code compiled out, the frame as before.
    pub shop_luminance: bool,
    /// (`--lit-windows` / `--no-lit-windows`; off everywhere) lit rooms, not occupied homes: the
    /// homes' occupancy in the look's uniform times rooms.rs `LIT_ROOM_SHARE` (near rooms, far
    /// walls, far boxes and reflections alike: `rooms::lit_windows_env`), and a far home's
    /// windows lit by the room at the near homes' lamp bands and level spread, box filtered over
    /// the pixel (`ShaderFeatures::lit_windows`, hlod_draw.wgsl `// sf:LIT_WINDOWS`). Off: its
    /// code compiled out, the drive and the frame as before.
    pub lit_windows: bool,
    /// (`--liquid-physics` / `--no-liquid-physics`; default on) Unified camera-local 2D GPU
    /// shallow-water fluid solver, 4-channel liquid phase memory (wet/film/foam/strand),
    /// interactive impulses (player feet/shoes, boats, vehicles, rain), and continuous PPR
    /// reflections across ocean/beaches, wet sand, park lakes, and rain puddles.
    pub liquid_physics: bool,
    /// (`--liquid-micro` / `--no-liquid-micro`; default on when `liquid_physics` is on)
    /// Nested Cascade 1 micro-ripple solver (256^2 @ 0.125 m = 32 m camera-centered window)
    /// for cm-scale raindrop rings, shoe/duck/tire wakes, and curb/bank reflections.
    /// Off restores Cascade 0 alone.
    pub liquid_micro: bool,
    /// (`--photoreal` / `--no-photoreal`; off by default in every tier and the play look)
    /// Unified photorealism lookdev pass (`ShaderFeatures::photoreal`, `SF_PHOTOREAL`,
    /// `// sf:PHOTOREAL+`, `// sf:PHOTOREAL_CITY+`) bundling calibrated lighting/GI, surface
    /// PBR/roughness/glass/foliage/wetness, and photographic tone-mapping/optics. Off: compiles
    /// out completely, restoring exact baseline output and 0.0 ms cost.
    pub photoreal: bool,
    /// (`--photo-tonemap` / `--no-photo-tonemap`; off by default on `medium`, enabled in
    /// `--play-look` / `--play`) Photographic filmic AgX S-curve, crisp non-crushing shadow toe,
    /// hue-preserving highlight roll-off, and sky-suppressed ground-weighted overcast exposure
    /// metering (`ShaderFeatures::photo_tonemap`, `SF_PHOTO_TONEMAP`). Off: previous output bit for bit.
    pub photo_tonemap: bool,
    /// (`--hyper-tonemap` / `--no-hyper-tonemap`; on in `--play` / `--play-look`, off by default in
    /// plain runs and every quality tier) Unified global physical exposure, strict `f(0) = 0` black
    /// anchor, single C1 sensitometric AgX inset/outset tone mapper with high luminous highlight
    /// headroom, neutral-safe bimodal Oklab color rendering, and ISO-coupled luminance sensor noise
    /// (`ShaderFeatures::hyper_tonemap`, `// sf:HYPER_TONEMAP+`). Off: compiles out completely.
    pub hyper_tonemap: bool,
    /// Opt-in milder chroma with no extra blue gain in the cinematic tone mapper.
    pub natural_grade: bool,
    /// Trace nearby detailed static models registered with the scene.
    pub trace_authored: bool,
    /// Use one hue-preserving response and highlight meter for the entire HDR scene.
    pub scene_tonemap: bool,
    /// Realistic station wear, scratches of time, worn multi-walk stairs, damp reflective recesses,
    /// and directional non-flat real-world station lighting (`--station-patina` / `--no-station-patina`;
    /// auto-enabled with `--subway`; off in outdoor `medium` so default city frames stay bit-identical).
    pub station_patina: bool,
    /// Recursive temporal visibility-bitmask multi-bounce SSGI inside underground station interior
    /// volumes (`--station-gi` / `--no-station-gi`; auto-enabled with `--station-patina`; off
    /// outdoors so default city frames stay bit-identical and 0.0 ms delta).
    pub station_gi: bool,
    /// Unified engine-wide multi-bounce SSGI (`--global-gi` / `--no-global-gi`; `SF_GLOBAL_GI`,
    /// `// sf:GLOBAL_GI+`): continuous exposure-normalized soft-shoulder radiance, global
    /// decorrelated IGN/Weyl sampling, and enclosure-scaled back-hemisphere bounce across both
    /// outdoor streets and interiors. Opt-in only (off in all default tiers and `--play-look`).
    pub global_gi: bool,
    /// Unified hybrid reflections (`--hybrid-reflect` / `--no-hybrid-reflect`; `SF_HYBRID_REFLECT`,
    /// `// sf:HYBRID_REFLECT+`): textured Hi-Z SSR first on glossy/satin surfaces with seamless
    /// hardware RT fallback on off-screen/occluded rays. Opt-in only (off in all default tiers).
    pub hybrid_reflect: bool,
    /// Real-time world-space cascaded DDGI multi-bounce radiance cache (`--radiance-cache` /
    /// `--no-radiance-cache`; `SF_RADIANCE_CACHE`, `// sf:RADIANCE_CACHE+`): camera-centered
    /// 3-cascade toroidal probe volume feeding `rt_gi`, `rt_reflect`, and `rt_composite`. Requires
    /// hardware ray queries (falls back gracefully when unavailable). Opt-in only.
    pub radiance_cache: bool,
    /// ReSTIR DI / MegaLights-style stochastic many-light shadowing (`--restir-di` /
    /// `--no-restir-di`; `SF_RESTIR_DI`, `// sf:RESTIR_DI+`): half-resolution RIS + hardware RT
    /// shadow ray + spatiotemporal reservoir reuse over `rt_local_lights`. Opt-in only.
    pub restir_di: bool,
    /// Beer-Lambert RGB underwater medium attenuation for deferred GI (`--underwater-gi-atten` /
    /// `--no-underwater-gi-atten`; `// sf:UNDERWATER_GI_ATTEN+`): attenuates dry-air indirect
    /// irradiance and DDGI probe rays below `sea_level_y` (excluding sealed interior volumes) and
    /// blends smoothly across the waterline with underwater scattering. Opt-in only.
    pub underwater_gi_atten: bool,
    pub dynamic_lighting: bool,
    /// One runtime indirect-light path with nothing baked per place (`--light-field` /
    /// `--no-light-field`; `// sf:LIGHT_FIELD+`): the world cache fed by hardware rays, the traced
    /// gather with a screen trace first, sky radiance on escaping rays, the composite's full
    /// replacement and the occlusion target's feed for the forward passes (light_field.rs).
    /// Live only with ray queries, `rt_gi` and the radiance cache (eo-app models.rs). Off everywhere.
    pub light_field: bool,
    /// Global material-class surface patina (`--global-patina` / `--no-global-patina`;
    /// `SF_GLOBAL_PATINA`, `// sf:GLOBAL_PATINA+`): honed stone micro-scratches and wear, worn
    /// stair treads/nosings/risers, brushed metal grain, and baseboard grounding driven by shared
    /// CC0 material classes citywide. Opt-in only (off in all default tiers).
    pub global_patina: bool,
    /// (`--ms-ggx` / `--no-ms-ggx`, SU1; `SF_MS_GGX`) the GGX lobe's multiple-scattering term
    /// (Turquin 2019, `brdf.rs`): rough surfaces keep the energy single scattering drops. Opt-in.
    pub ms_ggx: bool,
    pub pbr: crate::brdf::PbrFeatures,
    /// (`--ground-contact-blend` / `--no-ground-contact-blend`; `// sf:GROUND_CONTACT+`,
    /// ground_contact.rs) where the scanned rock meets soil or lawn, its foot takes the ground's
    /// tone, a noisy band of splashed soil and a damp band. Opt-in.
    pub ground_contact_blend: bool,
    /// (`--micro-shadow` / `--no-micro-shadow`; `// sf:MICRO_SHADOW+`, `micro_shadow.rs`) the
    /// material's scanned occlusion narrows the sun's and moon's direct light in crevices
    /// (Chan 2018). Opt-in.
    pub micro_shadow: bool,
    /// (`--kit-scan-gaps` / `--no-kit-scan-gaps`, SU2; cc0.rs `set_kit_scan_gaps`) kit finishes with
    /// no scan take the scan class of their kind. Opt-in.
    pub kit_scan_gaps: bool,
    /// (`--aniso-16x` / `--no-aniso-16x`) Upgrade remaining 4x/8x texture samplers to 16x
    /// anisotropic filtering. Off in `low`/`medium`; on in `high`/`hyper`/`--play`.
    pub aniso_16x: bool,
    /// (`--procedural-aa` / `--no-procedural-aa`, `SF_PROCEDURAL_AA`) Analytic `fwidth`
    /// box-filtered procedural anti-aliasing for mullions, stripes, joints, and louvres.
    /// Off in `low`/`medium`; on in `high`/`hyper`/`--play`.
    pub procedural_aa: bool,
    /// (`--z-stabilize` / `--no-z-stabilize`, `SF_Z_STABILIZE`) Engine-level Z-fighting & shadow
    /// stabilization: camera-relative (RTE) vertex projection, deterministic reversed-Z layer
    /// priority + per-object spatial tie-breaking, sloped shadow bias across all casters
    /// (including props, groundcover rocks & hero NPCs), and Depth16Unorm grazing quantization guard.
    /// ON by default across all modes and every quality tier; `--no-z-stabilize` restores prior output.
    pub z_stabilize: bool,
}

/// (`--interior-pbr`) An oriented ground-floor enclosure (the walkable market's):
/// world XZ to local `[0..24] x [0..24]` m by the inverse 2 x 2 basis
/// (`inv_across_xz`, `inv_back_xz`), between `floor_y` and `ceiling_y`. Written into
/// nine lanes of `LookUniform` no shader read before (`hemi_ground.w` the gate,
/// `house_sky.yzw` origin x, z and the floor, `field.zw` the inverse across,
/// `rim_dir.w`, `rim.w` the inverse back, `fog.w` the ceiling) only with the switch
/// on and an enclosure set: otherwise they stay zero, the uniform as before.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct InteriorEnclosure {
    pub origin_xz: [f32; 2],
    pub inv_across_xz: [f32; 2],
    pub inv_back_xz: [f32; 2],
    pub floor_y: f32,
    pub ceiling_y: f32,
}

impl InteriorEnclosure {
    /// From an oriented ground-floor basis (`across_xz`, `back_xz`: world XZ per local
    /// metre); None for a degenerate basis or `ceiling_y <= floor_y`.
    pub fn from_basis(origin_xz: [f64; 2], across_xz: [f64; 2], back_xz: [f64; 2], floor_y: f64, ceiling_y: f64) -> Option<Self> {
        let det = across_xz[0] * back_xz[1] - across_xz[1] * back_xz[0];
        if det.abs() < 1e-9 || ceiling_y <= floor_y {
            return None;
        }
        Some(Self {
            origin_xz: [origin_xz[0] as f32, origin_xz[1] as f32],
            inv_across_xz: [(back_xz[1] / det) as f32, (-back_xz[0] / det) as f32],
            inv_back_xz: [(-across_xz[1] / det) as f32, (across_xz[0] / det) as f32],
            floor_y: floor_y as f32,
            ceiling_y: ceiling_y as f32,
        })
    }

    /// World XZ to local `(x, z)` in metres (look_light.wgsl `lk_sm_enclosure`).
    pub fn world_to_local(&self, world_xz: [f32; 2]) -> [f32; 2] {
        let dx = world_xz[0] - self.origin_xz[0];
        let dz = world_xz[1] - self.origin_xz[1];
        [dx * self.inv_across_xz[0] + dz * self.inv_across_xz[1], dx * self.inv_back_xz[0] + dz * self.inv_back_xz[1]]
    }

    /// Convert this ground-floor enclosure into a multi-volume `InteriorVolume` record
    /// (`interior_volumes.rs::InteriorVolume::from_enclosure`) for `lx_interiors[0]`.
    pub fn to_interior_volume(self) -> crate::interior_volumes::InteriorVolume {
        crate::interior_volumes::InteriorVolume::from_enclosure(self)
    }
}

/// `--aaa-buildings` sub-feature bits (`LookOptions::aaa_buildings`, `ShaderFeatures::aaa_buildings`):
/// dual-lobe facade BRDF, live mip-mapped volumetric cloud/bay reflection dome,
/// directional bay/ground bounce + grazing rim separation, skyline aerial perspective contrast,
/// and macro-frequency distant tower detail.
pub const AAA_BRDF: u32 = 1;
pub const AAA_CLOUD_REFL: u32 = 2;
pub const AAA_BOUNCE: u32 = 4;
pub const AAA_AERIAL: u32 = 8;
pub const AAA_DETAIL: u32 = 16;
pub const AAA_SKYLINE_FIELD: u32 = 32;
/// (`--shade-fill`, with `AAA_BRDF`) the shaded surfaces' "azure skylight" fill and
/// cool multiply by day (look_light.wgsl, fill (0.78, 0.93, 1.18), multiply
/// (0.94, 1.00, 1.09)): a tint over the physical sky and bounce terms, which a
/// shaded street's colour measured against photographs does not have (the shade
/// of an urban canyon is near neutral: its sunlit walls cancel the sky's blue).
/// Its own bit so it can be measured and taken out without the facade BRDF
/// (`--no-skyline-brdf` cleared both). Off in every tier since 2026-11-29 (not in
/// `AAA_ALL`): on shaded walls it added about 15 % over the physical shade light
/// (sky reference x 0.185 x 0.71, tinted), and the second blind panel read the
/// photo-exposed frame's shade as a "milky haze" with a weak sun/shade split on
/// facades; without it the shaded darks fall 9-14 % (Dolores St, Dolores Park).
/// `--shade-fill` (or `--skyline-brdf`) draws it again.
pub const AAA_SHADE_FILL: u32 = 64;
/// (`--night-indigo`, with `AAA_BRDF`) the night's cool skylight add on unlit
/// facades, roofs and asphalt (look_light.wgsl); its own bit as `AAA_SHADE_FILL`.
pub const AAA_NIGHT_INDIGO: u32 = 128;
/// (`--leaf-tint`, with `AAA_DETAIL`) the street trees' light through their
/// leaves tinted (0.86, 0.96, 0.38) of the leaf's colour (props_draw.wgsl
/// `t_col`): a fixed yellow-green over the leaf's own transmittance. Its own bit
/// so the leaves' colour can be measured without it (`AAA_DETAIL` also carries
/// the far towers' detail); in `AAA_ALL`, so a tier's frame is unchanged.
pub const AAA_LEAF_TINT: u32 = 256;
/// (`--leaf-sky-wrap`, with `AAA_DETAIL`) a sky-dome term added to every street
/// tree leaf by day (props_draw.wgsl `sky_wrap`, 0.2 of the dome x the leaf's
/// colour x AO squared), over the leaf's own sky light; its own bit as `AAA_LEAF_TINT`.
pub const AAA_LEAF_SKY_WRAP: u32 = 512;
/// (`--leaf-palette`, with `AAA_DETAIL`) every near street-tree leaf recoloured to
/// one of six hashed palette colours (props_draw.wgsl, the "botanical palette":
/// not by species, unsourced), its luminance pulled 60 % toward 0.05-0.08 and
/// clamped to 0.042-0.098, the crown's inside darkened by up to 0.6 and the leaf
/// held matte (roughness 0.84). Off (`--no-leaf-palette`), a leaf keeps its own
/// cooked colour under the measured chroma (`--crown-light`). Measured on the
/// Sacramento St card: near-leaf albedo luminance 0.069 under it, the bottom of a
/// leaf's measured range, and the sunlit leaves 0.20 of the sky against 0.28 in
/// 32 SF photos. Off in every tier since 2026-11-29 (not in `AAA_ALL`: the owner's
/// measured look by default); `--leaf-palette` draws it again.
pub const AAA_LEAF_PALETTE: u32 = 1024;
pub const AAA_ALL: u32 = AAA_BRDF | AAA_CLOUD_REFL | AAA_BOUNCE | AAA_AERIAL | AAA_DETAIL | AAA_SKYLINE_FIELD | AAA_NIGHT_INDIGO | AAA_LEAF_TINT | AAA_LEAF_SKY_WRAP;

/// `--foliage-light`: leaves and palm fronds pass light through (props_draw.wgsl
/// `pr_foliage`, hlod_trees.wgsl `ft_foliage`).
pub const NATURE_FOLIAGE: u32 = 1;
/// `--temporal-lod-fade`: the level cross-fades' dither moves every frame, so the
/// temporal anti-aliasing resolves it to a blend (props_draw.wgsl, hlod_trees.wgsl).
pub const NATURE_LOD_FADE: u32 = 2;
/// `--turf`: lawns shaded as a grass canopy (landmarks_surface.wgsl `nt_turf`).
pub const NATURE_TURF: u32 = 4;
/// `--palm-detail`: the palms' trunk relief and crown shading (props_draw.wgsl `pr_palm`).
pub const NATURE_PALM: u32 = 8;
/// `--hill-cover`: the far hills' vegetation cover (farshore.wgsl `fs_cover`).
pub const NATURE_HILLS: u32 = 16;
/// `--ground-cover`: the city's hills and wild parks as a mosaic of grass, brush,
/// groves and chert, their crowns drawn or shared out by the geometric-optical model
/// (landmarks_surface.wgsl `nt_cover`), and their tones without the per-vertex
/// jitter (ground2.rs `hill_tone`).
pub const NATURE_COVER: u32 = 32;
/// `--bare-ground`: WorldCover's bare ground and the shore's revetments drawn as
/// gravel, fines and weeds, and as riprap with its tide zones (landmarks_surface.wgsl
/// `nt_bare`), the vertices marked by ground2.rs `bare_ground`.
pub const NATURE_BARE: u32 = 64;
/// `--palm-variety`: each palm its own crown, skirt, fruit and trunk (props_draw.wgsl
/// `pr_palm_variety`).
pub const NATURE_PALM_VARIETY: u32 = 128;
/// `--crown-light`: the far trees' crowns lit as a volume of leaves (Ross's area
/// scattering phase function, the sun's and the sky's Beer-Lambert paths through
/// the crown; hlod_trees.wgsl `ft_crown`) at measured leaf reflectances.
pub const NATURE_CROWN: u32 = 256;
/// `--far-palms`: the survey's palms drawn as palms past the street props' palms
/// (hlod_trees.wgsl `ft_palm`; hlod_trees.rs `FAR_PALM`), not as round crowns
/// over them.
pub const NATURE_FAR_PALMS: u32 = 512;
/// `--prop-far-shadow`: the street props past the sun cascades take the far sun
/// map, sampled per vertex (props_draw.wgsl `pr_far_sun`, look_light.wgsl
/// `lk_far_vertex`), where they stood unshadowed.
pub const NATURE_PROP_FAR: u32 = 1024;
/// `--hill-relief`: the far hills' gullies and spurs under the height field's
/// 40 m lattice, bending its normal (farshore.wgsl `fs_relief`).
pub const NATURE_HILL_RELIEF: u32 = 2048;
/// `--leaf-shade`: the street lights without a shadow map of their own (shop
/// windows, the lamps' ground bounce, headlamps) reach a palm's or a street
/// tree's leaves through the crown's leaf area between them (Beer-Lambert over
/// the light's path through the crown; sky_light.wgsl `sky_leaf_t`, set by
/// props_draw.wgsl), and the light through a leaf takes the transmittance over
/// reflectance of each display primary's band (props_draw.wgsl `PR_LEAF_T_OVER_R`).
pub const NATURE_LEAF_SHADE: u32 = 4096;
/// `--wet-foliage`: in the rain the leaves carry drops and a film (darker, a
/// glossier lobe where the water stands) and the bark soaks (the albedo
/// halved on the palms' fibre, rain tracks down the trunk; props_draw.wgsl `pr_wet_leaf`, `pr_wet_bark`).
pub const NATURE_WET_FOLIAGE: u32 = 8192;
/// `--lawn-albedo` (with `--turf`): a mown lawn's tone held to a measured turf's
/// luminance, 0.06-0.10 (landmarks_surface.wgsl `NT_TURF_LUM`).
pub const NATURE_LAWN_ALBEDO: u32 = 16384;
/// `--lawn-pattern` (with `--turf`): a park lawn's pattern as the city's parks are
/// photographed (landmarks_surface.wgsl `nt_lawn_pattern`): faint mower stripes that
/// come and go and wander, each pass its own strength, in place of the even 14 %
/// square wave; the tones on a warped field turned off the noise lattice, weaker
/// irrigation patches, clover clumps, and dry patches graded into the green over
/// metres with a ragged foot.
pub const NATURE_LAWN_PATTERN: u32 = 32768;
/// `--lawn-tone` (with `--turf`): a mown lawn's colour held to a turf canopy's chromaticity
/// (linear sRGB r/g 0.55, b/g 0.35), its luminance kept (landmarks_surface.wgsl `nt_lawn_tone`):
/// the scans' olive pull and the aerial survey's colour left the city's lawns grey.
pub const NATURE_LAWN_TONE: u32 = 65536;
/// `--lawn-keep` (with `--turf`): where the terrain's tone is a mapped lawn and the aerial
/// survey's summer image is not green turf there (worn, picnicked or dry-season turf), the lawn
/// keeps its tone (draw.wgsl, landmarks_surface.wgsl `nt_lawn_keep`).
pub const NATURE_LAWN_KEEP: u32 = 131072;
/// `--street-wear` (the street track, round 2; street_pbr.wgsl `sw_*`): the
/// carriageway's distress as laid out by its causes (transverse and lane-joint
/// cracks, fatigue cracking in the wheel paths, sealed with meandering tar
/// snakes) in place of the weathering's crack web, the oil drips as a field of
/// spots down the lane, and utility patches of one pour.
pub const STREET_WEAR: u32 = 1;
/// `--street-glare` (street_pbr.wgsl `sg_*`): the polished binder on the
/// aggregate's tops as a smooth layer over the rough road, its share growing
/// toward grazing as the texture's valleys are masked (the low-sun glare down
/// a road, the wheel paths brightest); the kerb arris and the setts' crowns too.
pub const STREET_GLARE: u32 = 2;
/// `--street-aggregate` (street_pbr.wgsl `sa_*`): the hot mix's coarse stones
/// near the eye, each its rock, its top worn out of the binder film and
/// polished (most in the wheel paths), its faces tilted and its arris falling
/// into the mastic, every term over the layout's mean; the asphalt scans'
/// blotchy relief gives way to it.
pub const STREET_AGGREGATE: u32 = 4;
/// `--plaza-setts` (street_pbr.wgsl `ss_*`): the grey-stone plazas' cobble
/// scan with its joints filled to a level of their own along each stretch
/// (sand, packed grit and soil, moss; the parallax ray stops on the fill),
/// each sett's wear over the tops, the crowns cleaned and polished by soles.
pub const PLAZA_SETTS: u32 = 8;
/// `--walk-relief` (street_pbr.wgsl `wr_*`): the kerbs cast in segments
/// (joints on the walk's scoring lines, each its pour, nose and yaw), spalled
/// at random along the arris, a silt line at their foot; the walk's tooled
/// joints in relief between slabs settled each to its own height (the lip,
/// the groove, the noses, box-filtered across the joint).
pub const WALK_RELIEF: u32 = 16;
/// `--matte-wheel-paths` (street_pbr.wgsl `sp_wheel_polish`, street_pbr.rs
/// `ASPHALT_ROUGH_POLISHED_MATTE`; with `--street-pbr`): the wheel paths'
/// polish at 0.68 instead of 0.52, a faint sheen far down the road toward
/// grazing instead of sky-blue bands down every path in a building's shade.
pub const MATTE_WHEEL_PATHS: u32 = 32;
/// `--aged-aggregate` (street_pbr.wgsl `sa_aggregate`, street_pbr.rs
/// `AGG_AGED_*`; with `--street-aggregate`): an old street's grime film over the
/// stones (each tone keeps 0.3 of its departure from the mean), and their tones
/// only where a stone spans a few pixels: the shaded carriageway a few metres
/// off a near-even grey as photographed, not a mosaic of pale stones.
pub const AGED_AGGREGATE: u32 = 64;
/// `--road-wear` (street_pbr.wgsl `rw_*`, cc0_decals.rs `DK_LANE`): each travel
/// lane's traffic wear as the traffic lays it, soft overlapping tyre tracks
/// with thin lines along the travel and the drips between them, most where
/// the traffic waits (in place of the wheel strips and the drip line), the
/// patches' tones nearer the road's; with `--street-pbr` the wheel paths'
/// polish and glare at a share.
pub const ROAD_WEAR: u32 = 128;
/// `--pavement-age` (street_pbr.wgsl `rw_*`, cc0_decals.rs `DK_SURFACE`): each
/// street's pavement by the city's survey (DataSF PCI, eo-data `pavement`):
/// a new surface dark and filmed, without old repairs or cracks; an old or
/// poor one worn, cracked and patched.
pub const PAVEMENT_AGE: u32 = 256;
/// `--streetscape-look` (street_pbr.wgsl `ssl_*`, street.rs `StreetVertexSemantics`,
/// weathering.wgsl, cc0_decals.rs): layout-driven street & sidewalk PBR/weathering
/// consuming explicit per-vertex layout semantics from `eo-streetscape` with clean
/// legacy `eo-street` fallback. Off by default (compiled out via `SF_STREETSCAPE_LOOK`).
pub const STREETSCAPE_LOOK: u32 = 512;
/// `--real-paving` (street_pbr.rs `SF_REAL_PAVING`, `rp_paving_apply`, `rp_curb_apply`):
/// planet-ready 3-tier street, sidewalk, plaza, and curb 4K CC0 paving material dispatch
/// and per-block slab variation. Off by default (compiled out via `SF_REAL_PAVING`).
pub const REAL_PAVING: u32 = 1024;
/// `--aged-signs` (`SF_AGED_SIGNS`; props_draw.wgsl `pr_aged_sign_*`, draw.wgsl `sgn_sign`/`fc_glow`,
/// eo-props `signs::set_aged_signs`): physically grounded weathered traffic, street-name, and
/// storefront signage (substrate-accurate aluminum edge oxidation, fastener-anchored gravity rust,
/// directional solar chalking, top-rim rain-drip soot, reach-height urban stickers/scuffs,
/// roughness-first PBR & wear-modulated night retroreflection, brushed aluminum backs, and
/// weathered posts). Auto-enabled under `--streetscape` (with `--streetscape-look`) unless
/// `--no-aged-signs` is passed; off by default (`medium` compiles `SF_AGED_SIGNS` completely out).
pub const AGED_SIGNS: u32 = 2048;
/// `--real-switchbacks` (`SF_REAL_SWITCHBACKS`): localized 1:1 curve-aligned 4K brick
/// switchbacks, light-grey curved retaining walls, and flanking stairs active strictly on
/// switchback tiles (zero overhead on default `medium`, untouched outside switchback tiles).
pub const REAL_SWITCHBACKS: u32 = 4096;
/// Every natural-detail bit.
pub const NATURE_ALL: u32 = NATURE_FOLIAGE | NATURE_LOD_FADE | NATURE_TURF | NATURE_PALM | NATURE_HILLS | NATURE_COVER | NATURE_BARE | NATURE_PALM_VARIETY | NATURE_CROWN | NATURE_FAR_PALMS | NATURE_PROP_FAR | NATURE_HILL_RELIEF | NATURE_LEAF_SHADE | NATURE_WET_FOLIAGE | NATURE_LAWN_ALBEDO | NATURE_LAWN_PATTERN | NATURE_LAWN_TONE | NATURE_LAWN_KEEP;

impl Default for LookOptions {
    fn default() -> Self {
        Self {
            physical_materials: true,
            surface_lighting: None,
            stable_reflections: true,
            brushed_metal: true,
            blender_camera: false,
            cove_daylight: false,
            shadow_map: shadow::MAP_SIZE,
            shadows: true,
            ao: true,
            facade: crate::facade::RUN_AGE | crate::facade::RUN_DETAIL | crate::facade::RUN_ATLAS2 | crate::facade::RUN_PROBE | crate::facade::RUN_ROOMS | crate::facade::RUN_AGENT_HZB | crate::facade::RUN_PROBE_DEFER,
            water: true,
            water_features: crate::water::FEAT_ALL,
            water_profiles: false,
            clear_water: false,
            water_waves: false,
            wave_optics: false,
            lake_gusts: true,
            cinematic_reflections: false,
            anamorphic: false,
            water_parts_off: 0,
            water_optics: false,
            ocean_life: false,
            ocean_reef: false,
            dive_detail: false,
            coastal_habitat: false,
            reef_kelp: false,
            reef_canopy_light: false,
            dive_daylight: false,
            reef_materials: false,
            reef_rocks: false,
            habitat_env: 0,
            dive_exposure: false,
            cove_detail: false,
            cove_canopy: false,
            cove_sediment: false,
            sky: Default::default(),
            cc0: crate::cc0::RUN_DEFAULT,
            lighting: LightingOptions::OFF,
            shadow_slope_bias: false,
            stable_car_shadows: true,
            virtual_shadow_maps: false,
            vsm_compact_receivers: false,
            sun_cutout_shadows: false,
            coupe_reflections: false,
            coupe_metallic: false,
            coupe_lens_glass: false,
            wheel_finish: false,
            rotor_pbr: false,
            caliper_pbr: false,
            rail_lighting: false,
            rail_finish: true,
            tree_shadow_detail: false,
            grime: 0,
            street_life: 0,
            photo_finish: 0,
            look: eo_look::cinematic::LookProfile::Default,
            sun_bounce: false,
            sun_bounce_reach: true,
            bounce_color: false,
            canopy_light: false,
            ao_albedo: false,
            soft_shadows: false,
            screen_gi: false,
            occluder_light: false,
            dome_env: false,
            dome_yield: true,
            car_materials: 0,
            car_contact: 0,
            car_reflections: 0,
            car_lamps: 0,
            car_wet: 0,
            car_finish: 0,
            nature: 0,
            aaa_buildings: 0,
            structure_weather: false,
            car_signals: false,
            injury_fx: true,
            grade_retune: false,
            interior_pbr: false,
            house_cycles_pbr: false,
            rt_refine: false,
            unified_reflect: false,
            window_sunlight: false,
            glass_rt: false,
            hybrid_rooms: false,
            rt_shadows: false,
            rt_leaf_shadows: false,
            rt_wind_leaf_shadows: false,
            foliage_velocity: false,
            turf_sward: false,
            natural_ground: false,
            natural_grass: false,
            clump_sward: false,
            rt_local_lights: true,
            street_pbr: false,
            air_lens: false,
            cinematic_shaders: false,
            neutral_sun_key: false,
            game_cinematic: false,
            rt_contact: false,
            interior_volumes: false,
            far_haze: false,
            far_filter: false,
            pane_grid: false,
            shop_luminance: false,
            lit_windows: false,
            liquid_physics: true,
            liquid_micro: true,
            photoreal: false,
            photo_tonemap: false,
            hyper_tonemap: false,
            natural_grade: false,
            trace_authored: false,
            scene_tonemap: false,
            station_patina: false,
            station_gi: false,
            global_gi: false,
            hybrid_reflect: false,
            radiance_cache: false,
            restir_di: false,
            underwater_gi_atten: false,
            dynamic_lighting: false,
            light_field: false,
            global_patina: false,
            ms_ggx: false,
            pbr: crate::brdf::PbrFeatures(0),
            ground_contact_blend: false,
            micro_shadow: false,
            kit_scan_gaps: false,
            aniso_16x: false,
            procedural_aa: false,
            z_stabilize: true,
        } // + rooms, agent pyramid test, probe deferral // water // sky
    }
}

/// `--shadow-slope-bias`: the cascades' casters' depth is pushed away from
/// the sun by this many times its slope a texel (wgpu `DepthBiasState`), so
/// the PCF taps (up to a texel and a half from the receiver's own point) of
/// a surface the sun grazes compare it with itself no more. The existing
/// receiver bias (eo-look `recommend_bias`) protects to 75 degrees of
/// incidence at most; past it the I-80 fascia drew 0.4 m stripes (stage A3).
pub const SLOPE_BIAS_SCALE: f32 = 1.5;
/// ... at most this much (depth units: 0.002 of the cascades' 340-560 m
/// light ranges, 0.7-1.1 m), so a wall edge-on to the sun still casts.
pub const SLOPE_BIAS_CLAMP: f32 = 0.002;

/// The opt-in lighting additions, one field per feature (eo-app's
/// `--quality` tiers and per-feature switches fill it). Everything off
/// (`Default`, `OFF`) is the frame as it was before these options existed.
/// Levels are 0 for off; what a level means is the feature's.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LightingOptions {
    /// Blend between neighbouring sun cascades instead of switching (`--cascade-blend`).
    pub cascade_blend: bool,
    /// Sun shadows past the cascades: 0 off, 1 one ring, 2 two rings (`--far-shadows`).
    pub far_shadows: u8,
    /// Large-scale sky visibility: 0 off, 1 high (4 m cells, about 320 m), 2 hyper (2 m near, about 512 m) (`--ambient-volume`).
    pub ambient_volume: u8,
    /// Reflection probes: 0 the single cube, 1 cross-fade + 4 cubes, 2 nine cubes at 256 px (`--probe-grid`).
    pub probe_grid: u8,
    /// Shadowed street lamps in sixteens: 0 off, 1 = 16, 2 = 32, 3 = 48 (`--light-shadows N`).
    pub light_shadows: u8,
    /// Lamp shadows include moving casters (`--light-shadow-moving`).
    pub light_shadow_moving: bool,
    /// Headlight shadows for the nearest N vehicles, 0 off (`--headlight-shadows N`).
    pub headlight_shadows: u8,
    /// Fog lit by the local lights: 0 off, 1 coarse, 2 fine (`--lit-fog`).
    pub lit_fog: u8,
    /// The drawn hour follows the simulation clock, with smooth exposure (`--smooth-time`).
    pub smooth_time: bool,
    /// Light bounced up from the sunlit ground onto undersides and walls
    /// facing it, baked into the ambient volume beside the sky's visibility
    /// (`--ground-bounce`; only with `ambient_volume`, whose levels hold it:
    /// eo-app turns it on with the volume unless `--no-ground-bounce`).
    pub ground_bounce: bool,
    /// Ray-traced one-bounce diffuse light (`--rt-gi`, rt_gi.rs): no bit of
    /// its own (its shader code is spliced in by `ShaderFeatures::rt_gi`, its
    /// pass needs a device with ray queries); no tier turns it on.
    pub rt_gi: bool,
    /// Ray-traced reflections (`--rt-reflect`, rt_reflect.rs): as `rt_gi`
    /// (`ShaderFeatures::rt_reflect`); no tier turns it on.
    pub rt_reflect: bool,
    /// Multi-bounce path tracer (`--path-trace`, rt_path_trace.rs): as `rt_gi`
    /// (`ShaderFeatures::path_trace`); opt-in, no tier turns it on.
    pub path_trace: bool,
    /// Path-traced full-BRDF cluster-guided ReSTIR DI (`--pt-restir-di` / `--realtime-pt`, rt_restir_di.rs).
    pub pt_restir_di: bool,
    /// NVIDIA SHaRC world-space Spatial Hash Radiance Cache (`--sharc` / `--realtime-pt`, rt_sharc.rs).
    pub sharc: bool,
    /// NVIDIA ReSTIR GI spatiotemporal path resampling (`--restir-gi` / `--realtime-pt`, rt_path_trace.rs).
    pub restir_gi: bool,
    /// Unified multi-bounce GGX specular path tracer with ReBLUR denoiser (`--pt-specular` / `--realtime-pt`).
    pub pt_specular: bool,
    /// Unbiased stationary 4-bounce Monte Carlo reference accumulator (`--pt-reference`).
    pub pt_reference: bool,
}

/// Bits of `LightingOptions::mask` (`Look.lx[LX_FLAGS].x`, look_common.wgsl `LX_BIT_*`).
pub const LX_BIT_CASCADE_BLEND: u32 = 1 << 0;
pub const LX_BIT_FAR_SHADOWS: u32 = 1 << 1;
pub const LX_BIT_AMBIENT_VOLUME: u32 = 1 << 2;
pub const LX_BIT_PROBE_GRID: u32 = 1 << 3;
pub const LX_BIT_LIGHT_SHADOWS: u32 = 1 << 4;
pub const LX_BIT_HEADLIGHT_SHADOWS: u32 = 1 << 5;
pub const LX_BIT_LIT_FOG: u32 = 1 << 6;
pub const LX_BIT_SMOOTH_TIME: u32 = 1 << 7;
const LX_BIT_REGIONAL: u32 = 1 << 8;
/// Rows of `Look.lx` (see `LookUniform::lx` for who owns which).
/// Rows 16..24 carry frame-constant ambient occluder/soffit/lobe terms precomputed
/// once per frame on CPU in `LookGpu::update` so `ambient.wgsl` avoids per-pixel SH loads.
/// Rows 24..26 carry the unified camera-local liquid simulation window and parameters.
pub(crate) const LX_VSM: usize = 59;
/// (`--real-windows`) The kinds of window glass (glass_types.rs), after the sun tiles' table.
const LX_GLASS: usize = LX_VSM + crate::virtual_shadow::TABLE_ROWS;
/// (`--open-windows`, `--insect-screens`) How many windows stand open and wear a screen (window_openings.rs).
pub(crate) const LX_OPENINGS: usize = LX_GLASS + crate::glass_types::ROWS;
/// (`--sun-clipmap`) the clipmap's origins and page table after the window openings.
pub(crate) const LX_CLIP: usize = LX_OPENINGS + crate::window_openings::ROWS;
/// The surface table is independent of the shadow pages, even on regional frames.
pub(crate) const LX_OPTICS: usize = LX_CLIP + crate::virtual_shadow::CLIP_ROWS;
pub const LX_LEN: usize = LX_OPTICS + 1;
/// Six rows of conservative bounds for active interior volumes.
const LX_INTERIOR_BOUNDS: usize = 53;
/// The existing sea field's origin and span in metres. Zero when the field is absent.
pub const LX_FINISH_SHORE: usize = 26;
const LX_FINISH_WEATHER: usize = 27;
/// row 24: unified liquid simulation window `(origin_x, origin_z, inv_size_m, sea_level_y)`.
pub const LX_LIQUID_0: usize = 24;
/// row 25: unified liquid simulation params `(grid_cells, cell_m, coastal_mode, active)`.
pub const LX_LIQUID_1: usize = 25;
/// row 0: x the feature bits; y z w the ground bounce's sun exitance
/// (`ambient::AmbientGpu::update`, eo-look `bounce::sun_exitance`; zero
/// while the bounce is off or the sun is down).
pub const LX_FLAGS: usize = 0;
/// the far shadow rings (rows 1-4 and 5-8): each the three affine rows of
/// world -> its map's clip space and a row of params (far_shadow.wgsl).
pub const LX_FAR_SHADOW_VP: usize = 1;
pub const LX_FAR_SHADOW_PARAMS: usize = 9;
/// two rows (10, 11): the ambient volume's origin, scale and plane mapping.
pub const LX_AMBIENT: usize = 10;
pub const LX_PROBE_GRID: usize = 12;
pub const LX_LIGHT_SHADOW: usize = 13;
pub const LX_SMOOTH_TIME: usize = 14;
pub const LX_SPARE: usize = 15;

impl LightingOptions {
    /// Every feature off.
    pub const OFF: Self = Self { cascade_blend: false, far_shadows: 0, ambient_volume: 0, probe_grid: 0, light_shadows: 0, light_shadow_moving: false, headlight_shadows: 0, lit_fog: 0, smooth_time: false, ground_bounce: false, rt_gi: false, rt_reflect: false, path_trace: false, pt_restir_di: false, sharc: false, restir_gi: false, pt_specular: false, pt_reference: false };

    /// Whether any feature is on.
    pub fn any(&self) -> bool {
        *self != Self::OFF
    }

    /// Whether the ground bounce is drawn: asked for, and the ambient volume that holds it on.
    /// (No bit of its own: the shader takes it from `Look.lx[0].yzw`, zero while it is off.)
    pub fn ground_bounce_on(&self) -> bool {
        self.ground_bounce && self.ambient_volume > 0
    }

    /// The feature bits (`LX_BIT_*`); `light_shadow_moving` has none of its own (it refines `light_shadows`).
    pub fn mask(&self) -> u32 {
        let on = [
            (self.cascade_blend, LX_BIT_CASCADE_BLEND),
            (self.far_shadows > 0, LX_BIT_FAR_SHADOWS),
            (self.ambient_volume > 0, LX_BIT_AMBIENT_VOLUME),
            (self.probe_grid > 0, LX_BIT_PROBE_GRID),
            (self.light_shadows > 0, LX_BIT_LIGHT_SHADOWS),
            (self.headlight_shadows > 0, LX_BIT_HEADLIGHT_SHADOWS),
            (self.lit_fog > 0, LX_BIT_LIT_FOG),
            (self.smooth_time, LX_BIT_SMOOTH_TIME),
        ];
        on.iter().filter(|(b, _)| *b).fold(0, |m, (_, bit)| m | bit)
    }

    /// Street lamps that get a shadow map (`light_shadows` x 16).
    pub fn shadowed_lamps(&self) -> u32 {
        self.light_shadows as u32 * 16
    }

    /// `Look.lx[LX_FLAGS].x`: 0.0 with no bit set, else the bits under the
    /// exponent of 1.0, so the value is a normal float that no flush to zero
    /// can lose. The shader reads `bitcast<u32>(look.lx[0].x) & LX_BIT_*`.
    pub fn flags_word(&self) -> f32 {
        let m = self.mask();
        if m == 0 { 0.0 } else { f32::from_bits(0x3F80_0000 | m) }
    }
}

/// the half-resolution occlusion/bounce result and its depth.
struct AoTarget {
    size: (u32, u32),
    ao_view: wgpu::TextureView,
    z_view: wgpu::TextureView,
    /// The compute bind group for one (depth texture, HDR texture) pair.
    bind: Option<(wgpu::Texture, wgpu::Texture, wgpu::BindGroup)>,
    /// (`--screen-gi`) the gather's scratch target, the history and its depth, and their groups.
    gi: Option<AoGiTarget>,
}

/// (`--screen-gi`) the gather writes `scratch[cur]` (raw + history blend) and
/// the view depth (`z_view`); the filter reads them into `ao_view`; then
/// `scratch[cur]` and `z_view` are copied into the history the next gather
/// reads, `scratch[1 - cur]` and `hist_z`. (`--ao-chain`) no copies: `cur`
/// turns over instead, and the filter writes `hist_z` itself.
struct AoGiTarget {
    scratch: [wgpu::TextureView; 2],
    hist_z: wgpu::TextureView,
    cur: usize,
    /// The filter's group for each `cur`.
    filter_bind: [wgpu::BindGroup; 2],
    /// The gather's group for each `cur`, over one (depth texture, HDR texture, velocity view).
    bind: [Option<(wgpu::Texture, wgpu::Texture, Option<wgpu::TextureView>, wgpu::BindGroup)>; 2],
    /// (`--ao-chain`) made on the first frame that uses it.
    chain: Option<AoChainTarget>,
}

/// (`--ao-chain`) the filter's output for the feed or the contact pass, and the
/// filter's groups that also write `hist_z`: per `cur`, to `ao_view` then `staging`.
struct AoChainTarget {
    staging: wgpu::TextureView,
    binds: [[wgpu::BindGroup; 2]; 2],
}

/// (`--screen-gi`) the gather and filter pipelines (only when compiled in).
struct AoGiPipelines {
    gather: wgpu::ComputePipeline,
    gather_bgl: wgpu::BindGroupLayout,
    /// Binding 13 before any velocity target exists: one zero texel, read as standing still.
    vel_none: wgpu::TextureView,
    filter: wgpu::ComputePipeline,
    filter_bgl: wgpu::BindGroupLayout,
    /// (`--ao-chain`) the filter that also writes the history's depth, built on first use.
    filter_chain: std::sync::OnceLock<(wgpu::ComputePipeline, wgpu::BindGroupLayout)>,
}

/// What a frame's physical daylight was made for: the hour, the haze density and the weight (f64
/// bits), the day of the year (f64 bits) and the ground's albedo in 1/256 steps.
type DaylightKey = (u64, u64, u64, u64, [i64; 3]);

struct State {
    hour: f64,
    /// the scene probe's measured transfer (None: the JS fallback yield).
    transfer: Option<f64>,
    frame: Option<LookFrame>,
    frame_index: u32,
    /// The cascades as last rendered (a cascade keeps its box until it is refreshed).
    last_cascades: [shadow::Cascade; CASCADES],
    /// Cascades refreshed by the coming encode (bit c).
    mask: u32,
    /// Position in `REFRESH_SCHEDULE`, and the eye of the last update.
    rotation: usize,
    last_eye: Option<glam::Vec3>,
    /// Refit every cascade on the next update.
    force_all: bool,
    /// What the last update fitted (cascades as they will be after the coming encode, eye).
    pending: Option<([shadow::Cascade; CASCADES], glam::Vec3)>,
    /// the camera of the last update (view-projection, eye, forward, vertical fov radians).
    cur_cam: Option<(glam::Mat4, glam::Vec3, glam::Vec3, f32)>,
    transport: crate::transport::Selection,
    /// the camera the occlusion result now in the texture was made with.
    // Camera and full-resolution producer extent for the same AO target.
    ao_made: Option<(glam::Mat4, glam::Vec3, glam::Vec3, (u32, u32))>,
    /// the weather and night terms of `frame`, and the weather they were built for.
    terms: Option<eo_sky::SkyTerms>,
    /// the weather's key and the clear sky's (eo-sky `clouds::sky_key`: the live calendar's date, the
    /// day-change mix and the cirrus amount, which move without the weather's own key)
    weather_key: ((i64, i64, i64), [i64; 5]),
    /// the weather frame before its fill (hour, day of the year, sky profile, frame): `eo_sky::frame::base_frame`.
    sky_base: Option<(f64, f64, String, LookFrame)>,
    /// the physical daylight of the frame in force (`--no-phys-sky`: None), and what it was made for
    /// (hour, density, weight, the day of the year, the ground's albedo in 1/256 steps).
    daylight: Option<(DaylightKey, std::sync::Arc<eo_look::phys::Daylight>)>,
    /// (`--smooth-time`'s soft path) the daylight at the keyframe minutes either side of the
    /// hour (`smooth_time::KEY_INTERVAL_H`), which the frame's daylight is blended between.
    soft_daylight: Vec<(DaylightKey, std::sync::Arc<eo_look::phys::Daylight>)>,
    /// `--smooth-time`: the hour comes through `set_time_of_day_smooth` (the
    /// keyframes below), not `set_time_of_day`.
    soft: bool,
    keys: crate::smooth_time::Keys,
    /// `--smooth-time`: the key direction each cascade was last fitted with.
    cascade_dirs: [Option<[f64; 3]>; CASCADES],
}

/// Runtime Pillar 5 feature bitmask packed into `LookUniform::fog_color.w` as an exact f32.
/// Strictly `0.0` when all Pillar 5 features are off (byte-identical `LookUniform` on `medium`).
pub const P5_BIT_TAA_POLISH: u32 = 1 << 0;
pub const P5_BIT_TAAU: u32 = 1 << 1;
pub const P5_BIT_RCAS: u32 = 1 << 2;
pub const P5_BIT_AUTO_EXP_V2: u32 = 1 << 3;
pub const P5_BIT_DOF: u32 = 1 << 4;
pub const P5_BIT_MOTION_BLUR: u32 = 1 << 5;
pub const P5_BIT_BLOOM_KARIS: u32 = 1 << 6;
pub const P5_BIT_MOTION_VECTORS: u32 = 1 << 7;
pub const P5_BIT_VEL_DEBUG: u32 = 1 << 8;
pub const P5_BIT_TSR: u32 = 1 << 9;
pub const P5_BIT_DRS: u32 = 1 << 10;
pub const P5_BIT_CMAA2: u32 = 1 << 11;
pub const P5_BIT_METALFX: u32 = 1 << 12;
/// (`--history-uncover`, TSR) sky_resolve.wgsl drops the history a mover left on a still surface.
pub const P5_BIT_HISTORY_UNCOVER: u32 = 1 << 13;

/// Off by default, one of the DRIVE switches. A lab side turns it on or off live (`history_uncover`).
fn history_uncover() -> bool {
    crate::lab::toggle_bool("history_uncover", eo_data::drive_next::on("history-uncover"))
}

/// Whether `EO_VEL_DEBUG` is enabled (cached once per process; non-empty and not `"0"`).
pub(crate) fn vel_debug_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("EO_VEL_DEBUG").ok().is_some_and(|v| !v.is_empty() && v != "0"))
}

/// (`--render-scale < 1.0` / `--dynamic-res`) Edge-aware depth-only fullscreen triangle pass
/// upsampling active scaled scene depth (`du.xy`) into the caller's native output depth (`du.zw`)
/// right after `sky-resolve` so post-resolve wire overlays, DoF, Motion Blur, and Photo Mode all
/// run at native resolution. Uses closest reverse-Z depth (`max`) on silhouette jumps and bilinear
/// interpolation on smooth interiors, with an exact 1:1 bypass when `active == out`.
pub(crate) const TAAU_DEPTH_UPSAMPLE_WGSL: &str = r#"
@group(0) @binding(0) var src_depth: texture_depth_2d;
@group(0) @binding(1) var<uniform> du: vec4<u32>;

struct VOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) vi: u32) -> VOut {
    let uv = vec2<f32>(f32((vi << 1u) & 2u), f32(vi & 2u));
    var out: VOut;
    out.pos = vec4<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, 0.0, 1.0);
    out.uv = uv;
    return out;
}

struct FOut {
    @builtin(frag_depth) depth: f32,
};

@fragment
fn fs_main(in: VOut) -> FOut {
    let alloc = max(vec2<i32>(textureDimensions(src_depth)), vec2<i32>(1));
    let act_u = select(vec2<u32>(alloc), du.xy, du.x > 0u && du.y > 0u);
    let act = clamp(vec2<i32>(act_u), vec2<i32>(1), alloc);
    var out: FOut;
    // Exact 1:1 native bypass (DRS at scale == 1.0): preserve depth without 1-px silhouette dilation.
    if (du.z > 0u && du.w > 0u && u32(act.x) == du.z && u32(act.y) == du.w) {
        let p = clamp(vec2<i32>(floor(in.pos.xy)), vec2<i32>(0), act - 1);
        out.depth = textureLoad(src_depth, p, 0);
        return out;
    }
    // SSAA downsample (`active > out`): reverse-Z closest foreground depth (`max`) over the
    // full supersampled pixel footprint (`<= 3x3` bounded loop for scale <= 2.0) so post-resolve
    // wires, DoF, Motion Blur, and Photo Mode match foreground silhouettes at native resolution.
    if (du.z > 0u && du.w > 0u && (u32(act.x) > du.z || u32(act.y) > du.w)) {
        let hi = act - 1;
        let scale = vec2<f32>(act) / vec2<f32>(du.zw);
        let p_out = vec2<f32>(floor(in.pos.xy));
        let lo = clamp(vec2<i32>(floor(p_out * scale)), vec2<i32>(0), hi);
        let hi_fp = clamp(vec2<i32>(ceil((p_out + vec2<f32>(1.0)) * scale)) - vec2<i32>(1), lo, min(lo + vec2<i32>(2), hi));
        var z_max = 0.0;
        for (var oy = 0; oy <= 2; oy = oy + 1) {
            let sy = lo.y + oy;
            if (sy <= hi_fp.y) {
                for (var ox = 0; ox <= 2; ox = ox + 1) {
                    let sx = lo.x + ox;
                    if (sx <= hi_fp.x) {
                        z_max = max(z_max, textureLoad(src_depth, vec2<i32>(sx, sy), 0));
                    }
                }
            }
        }
        out.depth = z_max;
        return out;
    }
    let hi = act - 1;
    let coord = in.uv * vec2<f32>(act) - vec2<f32>(0.5);
    let p0 = vec2<i32>(floor(coord));
    let f = clamp(coord - vec2<f32>(p0), vec2<f32>(0.0), vec2<f32>(1.0));
    let p00 = clamp(p0, vec2<i32>(0), hi);
    let p10 = clamp(p0 + vec2<i32>(1, 0), vec2<i32>(0), hi);
    let p01 = clamp(p0 + vec2<i32>(0, 1), vec2<i32>(0), hi);
    let p11 = clamp(p0 + vec2<i32>(1, 1), vec2<i32>(0), hi);
    let z00 = textureLoad(src_depth, p00, 0);
    let z10 = textureLoad(src_depth, p10, 0);
    let z01 = textureLoad(src_depth, p01, 0);
    let z11 = textureLoad(src_depth, p11, 0);
    let z_max = max(max(z00, z10), max(z01, z11));
    let z_min = min(min(z00, z10), min(z01, z11));
    // Reverse-Z: larger depth is closer to camera. On silhouette jumps pick closest foreground depth;
    // on smooth interiors output bilinear depth.
    if ((z_max - z_min) > z_max * 0.08) {
        out.depth = z_max;
    } else {
        let z0 = mix(z00, z10, f.x);
        let z1 = mix(z01, z11, f.x);
        out.depth = mix(z0, z1, f.y);
    }
    return out;
}
"#;

struct TaauDepthUpsample {
    bgl: wgpu::BindGroupLayout,
    pipeline: wgpu::RenderPipeline,
    fallback_buf: Option<wgpu::Buffer>,
    cached: Option<(wgpu::Texture, wgpu::BindGroup)>,
}

impl TaauDepthUpsample {
    fn new(device: &wgpu::Device, has_shared_buf: bool) -> Self {
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("taau-depth-upsample-bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Depth,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: std::num::NonZeroU64::new(16),
                    },
                    count: None,
                },
            ],
        });
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("taau-depth-upsample.wgsl"),
            source: wgpu::ShaderSource::Wgsl(TAAU_DEPTH_UPSAMPLE_WGSL.into()),
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("taau-depth-upsample"),
            bind_group_layouts: &[Some(&bgl)],
            immediate_size: 0,
        });
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("taau-depth-upsample"),
            layout: Some(&layout),
            vertex: wgpu::VertexState { module: &module, entry_point: Some("vs_main"), buffers: &[], compilation_options: Default::default() },
            primitive: Default::default(),
            depth_stencil: Some(wgpu::DepthStencilState {
                format: crate::DEPTH_FORMAT,
                depth_write_enabled: Some(true),
                depth_compare: Some(wgpu::CompareFunction::Always),
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: Default::default(),
            fragment: Some(wgpu::FragmentState {
                module: &module,
                entry_point: Some("fs_main"),
                compilation_options: Default::default(),
                targets: &[],
            }),
            multiview_mask: None,
            cache: None,
        });
        let fallback_buf = (!has_shared_buf).then(|| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("taau-depth-upsample-u"),
                size: 16,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        });
        Self { bgl, pipeline, fallback_buf, cached: None }
    }
}

/// Minimum and maximum supported internal scene render scale (`--render-scale`, `--ssaa`).
pub const RENDER_SCALE_MIN: f32 = 0.5;
pub const RENDER_SCALE_MAX: f32 = 2.0;

/// Compute scaled internal TAAU/SSAA scene dimensions for `(out_w, out_h)` and `scale`,
/// preserving aspect ratio under `max_dim` (`device.limits().max_texture_dimension_2d`) so
/// supersampling on 4K/5K outputs never exceeds GPU texture limits.
/// Keeps even dimensions >= 2 so half-res passes align cleanly; returns `out_size` verbatim
/// when `!scale.is_finite() || (scale - 1.0).abs() < 0.001`.
pub fn scaled_render_size_clamped(out_size: (u32, u32), scale: f32, max_dim: u32) -> (u32, u32) {
    if !scale.is_finite() || (scale - 1.0).abs() < 0.001 {
        return out_size;
    }
    let max_d = (max_dim & !1).max(2);
    let mut s = scale.clamp(RENDER_SCALE_MIN, RENDER_SCALE_MAX);
    if s > 1.0 {
        let peak = out_size.0.max(out_size.1).max(1) as f32;
        if peak >= max_d as f32 {
            return out_size;
        }
        if peak * s > max_d as f32 {
            s = max_d as f32 / peak;
        }
        if (s - 1.0).abs() < 0.001 {
            return out_size;
        }
        let rw = ((out_size.0 as f32 * s).round() as u32).clamp(2, max_d);
        let rh = ((out_size.1 as f32 * s).round() as u32).clamp(2, max_d);
        return ((rw & !1).max(2), (rh & !1).max(2));
    }
    let rw = ((out_size.0 as f32 * s).round() as u32).clamp(2, out_size.0.max(2));
    let rh = ((out_size.1 as f32 * s).round() as u32).clamp(2, out_size.1.max(2));
    ((rw & !1).max(2), (rh & !1).max(2))
}

/// Compute scaled internal TAAU/SSAA scene dimensions for `(out_w, out_h)` and `scale`
/// using the portable 8192 px texture dimension ceiling.
pub fn scaled_render_size(out_size: (u32, u32), scale: f32) -> (u32, u32) {
    scaled_render_size_clamped(out_size, scale, 8192)
}

/// (photo mode) post's bind groups over photo mode's output, its bloom
/// black (photo_mode.rs adds the bloom): the default pass's, and the photo
/// finish's and the cinematic look's once their pipelines exist.
#[derive(Clone)]
pub(crate) struct PostBinds {
    post: wgpu::BindGroup,
    photo: Option<wgpu::BindGroup>,
    cine: Option<wgpu::BindGroup>,
}

struct PostTarget {
    size: (u32, u32),
    render_size: (u32, u32),
    view: wgpu::TextureView,
    scaled_depth: Option<wgpu::TextureView>,
    /// reading the HDR scene, the resolved history 0, history 1.
    bind: [wgpu::BindGroup; 3],
    /// (`--photo-finish`) the same three sources and the bloom, and the photo
    /// pass's bind groups over them (made once its pipeline exists).
    srcs: [wgpu::TextureView; 3],
    bloom: wgpu::TextureView,
    photo_bind: Option<[wgpu::BindGroup; 3]>,
    /// (`--look cinematic`) the cinematic pass's bind groups over them (once its pipeline exists).
    cine_bind: Option<[wgpu::BindGroup; 3]>,
}

/// (`--bounce-color`) the occlusion pass's binding (its group 0) of the far
/// map's albedo layer (surfaces_ao_sun.wgsl `ao_far_albedo`, far_shadow.rs).
pub const B_AO_FAR_ALBEDO: u32 = 12;

/// Group 1 bindings of the lighting additions (declared in look_ext.wgsl).
pub const B_FAR_SHADOW_MAP: u32 = 12;
pub const B_AMBIENT_VOLUME: u32 = 13;
pub const B_AMBIENT_PLANE: u32 = 14;
pub const B_PROBE_GRID: u32 = 15;
pub const B_PROBE_TABLE: u32 = 16;
pub const B_LIGHT_SHADOW_ATLAS: u32 = 17;
pub const B_LIGHT_SHADOW_TABLE: u32 = 18;
/// (`--shop-light`, stage N2) the shop fronts table (shop_lights.rs `fronts_table`).
pub const B_SHOP_FRONTS: u32 = 19;
/// Group 1 binding of the atmosphere's sky-view table (the physical daylight's sky in
/// reflections, `--no-phys-sky`; look_light.wgsl `lk_atmo_view`), after the lighting additions'.
pub const B_ATMO_VIEW: u32 = 20;
/// Group 1 binding of the playable house's window optics (window_optics.wgsl: its
/// traced scene, `LookGpu::install_window_optics`; a 16-byte stand-in without it).
pub const B_WINDOW_OPTICS: u32 = 21;
/// Group 1 binding of the street lamps' pools on the ground (`--far-street-light`,
/// sky.rs `bake_lamp_map`; look_light.wgsl `lk_lamp_map`).
pub const B_LAMP_MAP: u32 = 22;
/// Group 1 binding of the hemispherical volumetric cloud reflection dome (128^2 RGBA16F,
/// 5 mips; clouds.rs `refl_view`, look_light.wgsl `lk_cloud_refl`).
pub const B_CLOUD_REFL: u32 = 23;
/// Group 1 binding of the citywide 2.5D skyline heightfield + horizon sky-vis / bent-normal
/// map (2048^2 RGBA16F, 5 mips; skyline_field.rs, look_light.wgsl `lx_skyline_field`).
pub const B_SKYLINE_FIELD: u32 = 24;
/// Group 1 binding of the multi-volume interior descriptors (`interior_volumes.rs`,
/// `interior_volumes.wgsl`, `look_ext.wgsl`: `lx_interiors`, up to 32 x 128-byte volumes).
pub const B_INTERIOR_VOLUMES: u32 = 25;
/// Group 1 binding of the unified camera-local 2D liquid shallow-water state texture
/// (256^2 RGBA16F: R=eta_rel/dh, GB=u_x/u_z, A=turb; liquid.rs `lx_liquid_state`).
pub const B_LIQUID_STATE: u32 = 26;
/// Group 1 binding of the unified camera-local 4-channel liquid phase memory texture
/// (256^2 RGBA16F: R=wet, G=film, B=foam, A=strand; liquid.rs `lx_liquid_phase`).
pub const B_LIQUID_PHASE: u32 = 27;
/// Group 1 binding of the near-cascade ground-light map (256^2 RGBA16F, 3.2 km window;
/// clouds.rs `ground_light_view`, sky_light_core.wgsl `sky_ground_light`).
pub const B_GROUND_LIGHT: u32 = 28;
/// Group 1 binding of the nested Cascade 1 micro-ripple texture
/// (256^2 RGBA16F: R=h_micro, GB=precomputed (dh/dx, dh/dz), A=v_micro; liquid.rs `lx_liquid_micro`).
pub const B_LIQUID_MICRO: u32 = 29;
const B_FINISH_SHORE: u32 = 30;
pub(crate) const B_SURFACE_OPTICS: u32 = 31;
const B_GLASS_BACKDROP: u32 = 32;

/// What group 1 bindings 12-19 hold: a feature's real resources, or the
/// 1 x 1 stand-ins made once with the look (`LookGpu::lighting_stand_ins`).
/// The views must match the layout: depth 2D arrays at 12 and 17, a
/// filterable float 3D texture at 13, 2D at 14, 2D array at 15 (6 layers a
/// probe), read-only storage `array<vec4<f32>>` at 16 and 18, and
/// `array<vec4<u32>>` at 19 (its stand-in is 16's: zeros, no fronts).
#[derive(Clone, Debug)]
pub struct LightingBindings {
    pub far_shadow_map: wgpu::TextureView,
    pub ambient_volume: wgpu::TextureView,
    pub ambient_plane: wgpu::TextureView,
    pub probe_grid: wgpu::TextureView,
    pub probe_table: wgpu::Buffer,
    pub light_shadow_atlas: wgpu::TextureView,
    pub light_shadow_table: wgpu::Buffer,
    pub shop_fronts: wgpu::Buffer,
    pub(crate) surface_optics: wgpu::TextureView,
    glass_backdrop: Option<wgpu::TextureView>,
    pub skyline_field: wgpu::TextureView,
    finish_shore: Option<wgpu::TextureView>,
    pub liquid_state: wgpu::TextureView,
    pub liquid_phase: wgpu::TextureView,
    pub liquid_micro: wgpu::TextureView,
}

impl LightingBindings {
    /// The stand-ins: 1 x 1 texels (zero), one-matrix tables (zero). Returns them and their bytes.
    fn stand_ins(device: &wgpu::Device) -> (Self, u64) {
        let tex = |label: &str, dimension: wgpu::TextureDimension, layers: u32, format: wgpu::TextureFormat, view: wgpu::TextureViewDimension| {
            device
                .create_texture(&wgpu::TextureDescriptor {
                    label: Some(label),
                    size: wgpu::Extent3d { width: 1, height: 1, depth_or_array_layers: layers },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension,
                    format,
                    usage: wgpu::TextureUsages::TEXTURE_BINDING,
                    view_formats: &[],
                })
                .create_view(&wgpu::TextureViewDescriptor { dimension: Some(view), ..Default::default() })
        };
        let table = |label: &str| device.create_buffer(&wgpu::BufferDescriptor { label: Some(label), size: 64, usage: wgpu::BufferUsages::STORAGE, mapped_at_creation: false });
        let (d2, d3) = (wgpu::TextureDimension::D2, wgpu::TextureDimension::D3);
        let f16 = wgpu::TextureFormat::Rgba16Float;
        let probe_table = table("probe-table-stand-in");
        let b = Self {
            far_shadow_map: tex("far-shadow-stand-in", d2, 1, SHADOW_FORMAT, wgpu::TextureViewDimension::D2Array),
            ambient_volume: tex("ambient-volume-stand-in", d3, 1, f16, wgpu::TextureViewDimension::D3),
            ambient_plane: tex("ambient-plane-stand-in", d2, 1, f16, wgpu::TextureViewDimension::D2),
            probe_grid: tex("probe-grid-stand-in", d2, 6, f16, wgpu::TextureViewDimension::D2Array),
            // (stage N2) the shop fronts' stand-in is the probe table's (zeros: no fronts; no new allocation).
            shop_fronts: probe_table.clone(),
            surface_optics: tex("surface-optics-stand-in", d2, 1, wgpu::TextureFormat::Rgba32Float, wgpu::TextureViewDimension::D2),
            glass_backdrop: None,
            probe_table,
            light_shadow_atlas: tex("light-shadow-stand-in", d2, 1, SHADOW_FORMAT, wgpu::TextureViewDimension::D2Array),
            light_shadow_table: table("light-shadow-table-stand-in"),
            finish_shore: None,
            skyline_field: tex("skyline-field-stand-in", d2, 1, f16, wgpu::TextureViewDimension::D2),
            liquid_state: tex("liquid-state-stand-in", d2, 1, f16, wgpu::TextureViewDimension::D2),
            liquid_phase: tex("liquid-phase-stand-in", d2, 1, f16, wgpu::TextureViewDimension::D2),
            liquid_micro: tex("liquid-micro-stand-in", d2, 1, f16, wgpu::TextureViewDimension::D2),
        };
        (b, 2 * 2 + 8 + 8 + 8 + 6 * 8 + 2 * 64 + 24 + 16)
    }

    fn entries(&self) -> [wgpu::BindGroupEntry<'_>; 8] {
        use wgpu::BindingResource::TextureView as T;
        [
            wgpu::BindGroupEntry { binding: B_FAR_SHADOW_MAP, resource: T(&self.far_shadow_map) },
            wgpu::BindGroupEntry { binding: B_AMBIENT_VOLUME, resource: T(&self.ambient_volume) },
            wgpu::BindGroupEntry { binding: B_AMBIENT_PLANE, resource: T(&self.ambient_plane) },
            wgpu::BindGroupEntry { binding: B_PROBE_GRID, resource: T(&self.probe_grid) },
            wgpu::BindGroupEntry { binding: B_PROBE_TABLE, resource: self.probe_table.as_entire_binding() },
            wgpu::BindGroupEntry { binding: B_LIGHT_SHADOW_ATLAS, resource: T(&self.light_shadow_atlas) },
            wgpu::BindGroupEntry { binding: B_LIGHT_SHADOW_TABLE, resource: self.light_shadow_table.as_entire_binding() },
            wgpu::BindGroupEntry { binding: B_SHOP_FRONTS, resource: self.shop_fronts.as_entire_binding() },
        ]
    }

    /// The layout entries (fragment only; with `--prop-far-shadow` the far sun
    /// map also to the vertex stage, where the props sample it: `far_map_stages`).
    pub(crate) fn layout_entries() -> [wgpu::BindGroupLayoutEntry; 8] {
        let fs = wgpu::ShaderStages::FRAGMENT;
        let e = |binding, ty| wgpu::BindGroupLayoutEntry { binding, visibility: if binding == B_FAR_SHADOW_MAP { far_map_stages() } else { fs }, ty, count: None };
        let tex = |sample_type, view_dimension| wgpu::BindingType::Texture { sample_type, view_dimension, multisampled: false };
        let float = wgpu::TextureSampleType::Float { filterable: true };
        let table = wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: true }, has_dynamic_offset: false, min_binding_size: None };
        [
            e(B_FAR_SHADOW_MAP, tex(wgpu::TextureSampleType::Depth, wgpu::TextureViewDimension::D2Array)),
            e(B_AMBIENT_VOLUME, tex(float, wgpu::TextureViewDimension::D3)),
            e(B_AMBIENT_PLANE, tex(float, wgpu::TextureViewDimension::D2)),
            e(B_PROBE_GRID, tex(float, wgpu::TextureViewDimension::D2Array)),
            e(B_PROBE_TABLE, table),
            e(B_LIGHT_SHADOW_ATLAS, tex(wgpu::TextureSampleType::Depth, wgpu::TextureViewDimension::D2Array)),
            e(B_LIGHT_SHADOW_TABLE, table),
            e(B_SHOP_FRONTS, table),
        ]
    }
}

/// The stages that see the far sun map and the shadow comparison sampler (group 1
/// bindings 12 and 2): the fragment stage, and with `--prop-far-shadow`
/// (`NATURE_PROP_FAR`) the vertex stage too (props_draw.wgsl `pr_far_sun`).
pub(crate) fn far_map_stages() -> wgpu::ShaderStages {
    if shader_features().nature & NATURE_PROP_FAR != 0 { wgpu::ShaderStages::VERTEX_FRAGMENT } else { wgpu::ShaderStages::FRAGMENT }
}

pub struct LookGpu {
    /// World-to-building transform used by the local daylight transfer.
    pub enclosure_frame: glam::Mat4,
    /// (`--interior-pbr`) the walkable market's ground floor (eo-app sets it with the market
    /// loaded); written into the uniform only with the option on.
    pub interior_enclosure: Option<InteriorEnclosure>,
    /// (`--interior-volumes`) GPU storage buffer holding up to 32 `InteriorVolume` records (binding 25).
    interior_volumes_buf: wgpu::Buffer,
    pub(crate) lamp_receivers: Option<wgpu::Buffer>,
    pub(crate) lamp_receivers_unavailable: Option<&'static str>,
    /// Last explicit interior volumes uploaded via `set_interior_volumes`.
    interior_volumes: Mutex<Vec<crate::interior_volumes::InteriorVolume>>,
    /// (`--room-exposure`) the last frame's eye and forward, for `eye_jumped`.
    last_eye: Mutex<Option<([f32; 3], [f32; 3])>>,
    /// Bitmask of explicit `interior_volumes` currently compacted in `interior_volumes_buf`
    /// (`None` until first update or after `set_interior_volumes`).
    interior_volumes_active_mask: Mutex<Option<(u64, crate::interior_volumes::InteriorBounds)>>,
    /// Tracks whether `interior_enclosure` was auto-mirrored into `interior_volumes_buf[0]`.
    interior_enclosure_synced: Mutex<Option<InteriorEnclosure>>,
    /// World position and emitting radius of the furnished house pendant.
    pub dining_lamp: [f32; 4],
    pub table_light: [[f32; 4]; 3],
    pub oak_finish: [[f32; 4]; 3],
    pub fitted_finish: [[f32; 4]; 2],
    pub kitchen_frame: [[f32; 4]; 5],
    pub front_daylight: Option<crate::front_daylight::FrontDaylight>,
    pub wall_daylight_layer: Option<u32>,
    pub porch_light: [[f32; 4]; 7],
    window_optics: wgpu::Buffer,
    trace_window_glass: bool,
    front_door_open: bool,
    pub options: LookOptions,
    pub(crate) output_format: wgpu::TextureFormat,
    display_headroom: f32,
    paper_white: f32,
    /// the shadow lists' ring guard margin, metres (f32 bits; `set_guard_move`).
    guard_move: std::sync::atomic::AtomicU32,
    object_count: u32,
    compact: bool,
    bounded: bool,
    look_buf: wgpu::Buffer,
    cull_buf: wgpu::Buffer,
    view_buf: wgpu::Buffer,
    shadow_draws: wgpu::Buffer,
    shadow_counters: wgpu::Buffer,
    /// The cascades' lists in the count emulation (counter word c, list c).
    shadow_lists: Option<crate::counted::CountedLists>,
    /// Per-frame suppression of sun shadows when completely enclosed underground (`--no-underground-cull`).
    shadows_suppressed: std::sync::atomic::AtomicBool,
    /// True when the camera is deep inside `StationZone` (`weight >= 1.0`) so exposure is fixed and
    /// the GPU scene meter pass + blocking readback are unnecessary.
    station_fixed_exposure: std::sync::atomic::AtomicBool,
    /// True when the primary solar key light is active (`key_dir.w > 0 && sun.y > -0.02`),
    /// allowing `rt_shadow` to skip full-frame no-op compute dispatches at night.
    sun_shadow_active: std::sync::atomic::AtomicBool,
    /// The key light's sine of altitude this frame, as f32 bits.
    key_sine: std::sync::atomic::AtomicU32,
    /// the cascade planes and refresh mask the last `update` wrote for the shadow cull.
    shadow_planes: Mutex<([[f32; 4]; 18], u32)>,
    /// the shadow-cull uniform the last `update` wrote, the count recovery's
    /// every-cascade copy of it (`every_cascade`; None when the frame's own
    /// holds every cascade), and whether that copy stands in the buffer in the
    /// frame's place (`encode_shadow_recovery_cull`; `restore_shadow_cull`
    /// writes the frame's back).
    cull_params: Mutex<(Option<ShadowCullParams>, Option<ShadowCullParams>, bool)>,
    /// (fixed-slot lists) each cascade's slot ranges for this frame (`draw_ranges`, set by
    /// the renderer after `update`; None: the whole list).
    shadow_ranges: Mutex<Option<[crate::draw_ranges::Ranges; 3]>>,
    /// (the bounded draws) each cascade's bound for this frame (bounds.rs, set by
    /// the renderer after `update`; None: nothing planned, nothing drawn).
    shadow_bounds: Mutex<Option<[u32; 3]>>,
    /// the most commands each cascade's compacted list can hold this frame (shadow_bounds.rs).
    shadow_caps: Mutex<[u32; 3]>,
    shadow_layers: Vec<wgpu::TextureView>,
    pub(crate) virtual_maps: Option<crate::virtual_shadow::Maps>,
    main_bgl: wgpu::BindGroupLayout,
    /// one per history parity (the previous resolved frame differs).
    main_bg: Mutex<[wgpu::BindGroup; 2]>,
    pub(crate) shadow_array: wgpu::TextureView, // pub(crate)
    // occlusion + bounce.
    ao_pipeline: wgpu::ComputePipeline,
    ao_bgl: wgpu::BindGroupLayout,
    /// (`--sun-bounce`) the occlusion pass has the sun bounce compiled in: its binding 5 is the far sun map.
    ao_sun: bool,
    /// (`--interior-volumes`) the occlusion pass has multi-volume micro-GTAO compiled in: binding 9 is `lx_interiors`.
    ao_iv: bool,
    /// (`--bounce-color`) the far map's albedo layer bound at `B_AO_FAR_ALBEDO` (None: not
    /// compiled in), and its 1 x 1 stand-in until far_shadow.rs attaches the layer
    /// (`set_far_albedo_map`); whether it is attached.
    ao_far_albedo: Option<(wgpu::TextureView, Mutex<Option<wgpu::TextureView>>)>,
    /// (`--canopy-light`, canopy.rs) the crowns' map round the eye, bound at 10 and 11 when compiled in.
    canopy: Option<crate::canopy::CanopyGpu>,
    /// (`--screen-gi`) the gather and its filter, when compiled in.
    ao_gi: Option<AoGiPipelines>,
    ao_sampler: wgpu::Sampler,
    ao_dummy: (wgpu::TextureView, wgpu::TextureView),
    ao: Mutex<Option<AoTarget>>,
    /// (`--ao-chain`) this frame's occlusion between its passes.
    ao_chain: Mutex<crate::ao_chain::Chain>,
    cull_pipeline: wgpu::ComputePipeline,
    pub(crate) cluster_views: bool,
    cull_bg: wgpu::BindGroup,
    model_lods: Option<std::sync::Arc<crate::model_lods::ModelLods>>, // (`--model-lods`)
    depth_pipeline: wgpu::RenderPipeline,
    /// `--shadow-slope-bias`: the same pass with the slope-scaled caster bias.
    depth_pipeline_sloped: wgpu::RenderPipeline,
    depth_bg: wgpu::BindGroup,
    shadow_cutout_layers: Vec<u32>,
    shadow_uv_pairs: Option<u32>,
    pub(crate) sky_pipeline: wgpu::RenderPipeline,
    sky_bg: wgpu::BindGroup,
    pub(crate) post_pipeline: wgpu::RenderPipeline,
    /// (`EO_LIVE_GAME=1`) a watched look_post.wgsl drawn in the real frame instead of `post_pipeline`.
    pub(crate) live_post: Mutex<Option<wgpu::RenderPipeline>>,
    post_bgl: wgpu::BindGroupLayout,
    agx: Option<wgpu::Buffer>,
    post: Mutex<Option<PostTarget>>,
    /// (`--photo-finish`) the photo pass (photo.rs), made the first time the option is on.
    photo: Option<crate::photo::PhotoGpu>,
    /// (`--look cinematic`) the cinematic post pass (cine_post.rs), made the first time the look is on.
    cine: Option<crate::cine_post::CineGpu>,
    /// (`--npc-hero`) the portrait focus `(focus_m, f_number)`: a caller's lock, and the
    /// nearest hero's eyes found each frame (read only under the camera model).
    portrait_dof_override: Mutex<Option<(f32, f32)>>,
    portrait_dof_auto: Mutex<Option<(f32, f32)>>,
    /// the camera look's table and switches (`--no-camera-look`, `--no-gg2-camera`).
    cam_lut: camera_look::CameraLut,
    pub cam_switches: CameraSwitches,
    meter: scene_meter::SceneMeter,
    /// the prior exposure (the incident meter's target) this frame's meter pass bins about.
    meter_prior: Mutex<f64>,
    state: Mutex<State>,
    /// (`--dome-env`) the environment SH with the painted dome's colour, by the frame's own (hour, SH bits).
    dome_env: Mutex<Option<((u64, [[u64; 3]; 9]), [eo_look::math::Rgb; 9])>>,
    pub(crate) cmp_sampler: wgpu::Sampler, // pub(crate)
    pub(crate) device: wgpu::Device, // pub(crate) (the probe rebinds group 0)
    /// the sky, weather, night lights and camera finish passes.
    pub sky: crate::sky::SkyGpu,
    sky_depth_ok: std::sync::atomic::AtomicBool, // sky
    /// what post reads: 0 the HDR scene, 1 + p the resolved history p.
    post_source: std::sync::atomic::AtomicU32,
    /// Features compiled into this `LookGpu`'s pipelines at construction time.
    compiled: ShaderFeatures,
    /// Optional tunnel bore depth (metres) for `--auto-exposure-v2` tunnel mouth stabilization.
    bore_depth_m: Mutex<Option<f64>>,
    /// Covered parking-garage indoor share (`0.0..=1.0`) for `--garage-enclosure` daytime exposure.
    garage_indoor: Mutex<f32>,
    /// Lazy depth-only upsample pipeline created only when TAAU (`render_scale < 1.0`) or DRS runs.
    taau_depth: Mutex<Option<TaauDepthUpsample>>,
    /// (`--render-scale < 1.0` / `--dynamic-res`) 16-byte `[active_w, active_h, out_w, out_h]`
    /// uniform buffer for `TAAU_DEPTH_UPSAMPLE_WGSL` (`None` when `!compiled.taau && !compiled.drs`).
    taau_depth_buf: Option<wgpu::Buffer>,
    /// Last `[active_w, active_h, out_w, out_h]` written into `taau_depth_buf` (avoids redundant copies).
    taau_depth_written: Mutex<[u32; 4]>,
    /// (`--dynamic-res`) Current active scene sub-rect `(cur_rw, cur_rh)` and previous frame's
    /// half-res AO sub-rect `(prev_ao_w, prev_ao_h)` matching `look.ao_vp`.
    drs_sizes: Mutex<((u32, u32), (u32, u32))>,
    /// Cached live post bind groups when reading non-history HDR targets (`post_hdr` / DoF / Motion Blur).
    post_binds_live: Mutex<Option<(wgpu::Texture, wgpu::Texture, u8, PostBinds)>>,
    /// Per-frame override returned by `post_source_view` when post-resolve wires/DoF/MB wrote a non-history HDR target.
    post_hdr_override: Mutex<Option<wgpu::TextureView>>,
    /// group 1 bindings 12-18: the stand-ins (made once) and what is bound now.
    lighting_stand_ins: LightingBindings,
    lighting_bound: Mutex<LightingBindings>,
    optics_table: Mutex<crate::surface_optics::Table>,
    /// `Look.lx` rows as the lighting features set them (row 0 x is the feature mask, written by `update`).
    lx: Mutex<[[f32; 4]; LX_LEN]>,
    pub(crate) pbr_sources: Mutex<crate::pbr_lighting::Sources>,
    /// Bytes this module allocated on the GPU (shadow map, lists, uniforms; the
    /// HDR target is counted when it exists).
    pub bytes: u64,
}

pub(crate) const DISPLAY_SHADER: crate::shader_src::WgslSrc = crate::shader_src::WgslSrc(|| {
    static S: std::sync::OnceLock<String> = std::sync::OnceLock::new();
    let compose = || format!("{}\n{}\n{}\n{}\n{}", crate::temporal_stability::sharpen_shader(), crate::agx::shader(), crate::wgsl!("photo_camera_response.wgsl"), crate::wgsl!("display_output.wgsl"), crate::wgsl!("look_finish.wgsl"));
    // (the resident lab) composed from the sources in force each time, so a rebuild reads an edit
    if crate::lab::enabled() || cfg!(test) { crate::lab::intern(compose()) } else { S.get_or_init(compose).as_str() }
});

/// WGSL of the city shader: draw.wgsl + the look's shared code and lighting.
pub fn city_shader_source() -> String {
    city_shader_source_with(crate::ambient::ShaderLevels::Full)
}

/// Use the combined model shader when cutouts are the only special
/// surfaces. This keeps the same lighting as the regular model and lets
/// Metal reuse the pipeline. The culler and indirect lists stay split.
pub(crate) fn city_material_source(materials: &[crate::authored::GpuMaterial], class: u32, glass_split: bool) -> String {
    let f = shader_features();
    let masks_only = class == CITY_SPECIAL && f.park_aaa
        && !(f.house || f.structures || f.tunnels || f.seabed || f.station);
    if class != 0 && !masks_only {
        return city_shader_source_class_split(class, glass_split);
    }
    let src = city_shader_source();
    // ID readback also builds CITY_ALL when the opaque passes are split.
    // glTF maps can push this variant over the same compiler limit as masks.
    if !(f.park_aaa || f.pbr.has(crate::brdf::PbrFeatures::MAPS)) || materials.is_empty() {
        return src;
    }
    // Inlining all the unrelated surfaces alongside discard can exhaust
    // Metal before it eliminates dead code. The table is immutable even
    // when objects stream in. Only masks enter a cutout-only special list.
    let flags = materials.iter()
        .filter(|m| !masks_only || m.uses_uv0_cutout())
        .fold(0, |bits, m| bits | m.flags);
    trim_city_surfaces(src, flags)
}

// Probe faces and opaque draws see the same immutable material table.
// Keep a branch if any row can select it, even an extension descriptor.
fn trim_city_surfaces(mut src: String, flags: u32) -> String {
    for (name, mask, replacement) in [
        ("street", crate::authored::F_STREET, ""),
        ("landmark", crate::landmarks::surface_flags(15), ""),
        ("kit", crate::authored::F_TEXTURED, "if (false) {"),
    ] {
        if flags & mask == 0 {
            let start = src.find(&format!("// material:{name} begin")).unwrap();
            let end = src.find(&format!("// material:{name} end")).unwrap();
            src.replace_range(start..end, replacement);
        }
    }
    if flags & crate::authored::F_GLASS == 0 {
        src = fold_const_false(src, &["LK_GLASS"]);
    }
    src
}

/// The city shader for the far layer's pipelines (hlod cells, far trees,
/// far lights): the ambient volume reads only its citywide plane there (the
/// far cells lie beyond the volume's levels, and their fragment shader stands
/// at the edge of what Apple's compiler takes: `ambient::ShaderLevels`), and
/// the sun's shadow is the far map's alone (`ShadowLevels::Far`). Omits house
/// and streetscape varyings and folds out close-up-only flags unreachable past
/// the far-layer threshold.
const WD_STATION: u32 = 1;
const WD_PLAZA: u32 = 2;
const WD_LANDMARK: u32 = 4;
const WD_ALL: u32 = WD_STATION | WD_PLAZA | WD_LANDMARK;

pub fn city_shader_source_far() -> String {
    fold_const_false(
        city_shader_source_variant_ex(crate::ambient::ShaderLevels::Plane, ShadowLevels::Far, CityReceiver::City, false, false, false, false, 0, false, false),
        &[
            "SF_HOUSE",
            "SF_STRUCTURES",
            "SF_TUNNELS",
            "SF_SEABED",
            "SF_COVE_SEDIMENT",
            "SF_LANDMARK_ACCESS",
            "SF_STREET_PBR",
            "SF_STREET_WEAR",
            "SF_STREET_GLARE",
            "SF_STREET_AGGREGATE",
            "SF_PLAZA_SETTS",
            "SF_WALK_RELIEF",
            "SF_MATTE_WHEEL_PATHS",
            "SF_AGED_AGGREGATE",
            "SF_ROAD_WEAR",
            "SF_PAVEMENT_AGE",
            "SF_STREETSCAPE_LOOK",
            "SF_STREETSCAPE_SEAMS",
            "SF_AGED_SIGNS",
            "SF_REAL_PAVING",
            "SF_REAL_SWITCHBACKS",
            "SF_STRUCTURE_WEATHER",
            "SF_CAR_MATERIALS",
            "SF_CAR_REFLECTIONS",
            "SF_CAR_LAMPS",
            "SF_CAR_WET",
            "SF_CAR_FINISH",
            "SF_CAR_SIGNALS",
            "SF_REAR_LAMPS",
            "SF_WIRE_LIGHT",
            "SF_FACADE_GLASS",
            "SF_FACADE_WEATHER",
            "SF_CANYON_GLASS",
            "SF_FACADE_PATINA",
            "SF_WINDOW_DEPTH",
            "SF_SHOP_LIGHT",
            "SF_FACADE_CLUTTER",
            "SF_STREET_LIFE",
            "SF_ROOM_DEPTH",
            "SF_SOFT_SHADOWS",
            "SF_WET_RELIEF",
            "SF_LAMP_STREAKS",
            "SF_SCREEN_REFLECT",
            "SF_INTERIOR_VOLUMES",
            "SF_OPTICS_PBR",
            "SF_ONE_BRDF",
            "SF_SCAN_COLOUR",
            "SF_HEX_TILING",
            "SF_DETAIL_LAYER",
            "SF_AGE_MODEL",
            "SF_TEXTURE_STREAM",
            "SF_FAR_SURFACE",
            "SF_SURFACE_RELIEF",
            "SF_DECALS_BY_CAUSE",
            "SF_TRIM_SHEETS",
            "SF_EDGE_ROUND",
            "SF_ORGANIC_WARP",
            "SF_SMOOTH_UV",
            "SF_TAG_MATERIALS",
            "LK_INTERIOR_PBR",
            "LK_HOUSE_CYCLES_PBR",
            "LK_GLASS_COAT",
            "LK_STREAKS",
        ],
    )
}

/// The city shader specialized for bridge suspension wires (`landmarks.rs`,
/// `landmarks_wire.wgsl`): keeps full lighting, shadows, ambient volume and
/// bridge bounce while folding out glass/clearcoat and all street, facade,
/// house, vehicle, structure and seabed features wires never reach.
pub fn city_shader_source_wire() -> String {
    fold_const_false(
        city_shader_source_variant_ex(crate::ambient::ShaderLevels::Full, ShadowLevels::Full, CityReceiver::City, false, false, false, false, 0, false, false),
        &[
            "SF_HOUSE",
            "SF_STRUCTURES",
            "SF_TUNNELS",
            "SF_SEABED",
            "SF_COVE_SEDIMENT",
            "SF_LANDMARK_ACCESS",
            "SF_STREET_PBR",
            "SF_STREET_WEAR",
            "SF_STREET_GLARE",
            "SF_STREET_AGGREGATE",
            "SF_PLAZA_SETTS",
            "SF_WALK_RELIEF",
            "SF_MATTE_WHEEL_PATHS",
            "SF_AGED_AGGREGATE",
            "SF_ROAD_WEAR",
            "SF_PAVEMENT_AGE",
            "SF_STREETSCAPE_LOOK",
            "SF_STREETSCAPE_SEAMS",
            "SF_AGED_SIGNS",
            "SF_REAL_PAVING",
            "SF_REAL_SWITCHBACKS",
            "SF_STRUCTURE_WEATHER",
            "SF_CAR_MATERIALS",
            "SF_CAR_REFLECTIONS",
            "SF_CAR_LAMPS",
            "SF_CAR_WET",
            "SF_CAR_FINISH",
            "SF_CAR_SIGNALS",
            "SF_REAR_LAMPS",
            "SF_WIRE_LIGHT",
            "SF_FACADE_GLASS",
            "SF_FACADE_WEATHER",
            "SF_CANYON_GLASS",
            "SF_FACADE_PATINA",
            "SF_WINDOW_DEPTH",
            "SF_SHOP_LIGHT",
            "SF_FACADE_CLUTTER",
            "SF_STREET_LIFE",
            "SF_ROOM_DEPTH",
            "SF_OFFICE_FLOORS",
            "SF_LIT_ROOMS",
            "SF_FAR_FACADE",
            "SF_FAR_FACADES",
            "SF_FAR_RELIEF",
            "SF_PALM",
            "SF_AAA_CLOUD_REFL",
            "SF_AAA_BOUNCE",
            "SF_AAA_DETAIL",
            "SF_AAA_SKYLINE_FIELD",
            "SF_AAA_LEAF_TINT",
            "SF_AAA_LEAF_SKY_WRAP",
            "SF_AAA_LEAF_PALETTE",
            "SF_WET_RELIEF",
            "SF_LAMP_STREAKS",
            "SF_INTERIOR_VOLUMES",
            "SF_OPTICS_PBR",
            "SF_ONE_BRDF",
            "SF_SCAN_COLOUR",
            "SF_HEX_TILING",
            "SF_DETAIL_LAYER",
            "SF_AGE_MODEL",
            "SF_TEXTURE_STREAM",
            "SF_FAR_SURFACE",
            "SF_SURFACE_RELIEF",
            "SF_DECALS_BY_CAUSE",
            "SF_TRIM_SHEETS",
            "SF_EDGE_ROUND",
            "SF_ORGANIC_WARP",
            "SF_SMOOTH_UV",
            "SF_TAG_MATERIALS",
            "LK_INTERIOR_PBR",
            "LK_HOUSE_CYCLES_PBR",
            "LK_GLASS_COAT",
            "LK_STREAKS",
        ],
    )
}

/// The city shader with `ambient` of the ambient volume compiled in (the
/// full shadow lookup with the full volume, `ShadowLevels::Near` otherwise:
/// the props).
pub fn city_shader_source_with(ambient: crate::ambient::ShaderLevels) -> String {
    let shadow = if ambient == crate::ambient::ShaderLevels::Full { ShadowLevels::Full } else { ShadowLevels::Near };
    city_shader_source_variant(ambient, shadow)
}

/// What a pipeline's `lk_shadow` (look_light.wgsl) compiles, by the
/// constants `LK_SHADOW_CASCADES`, `LK_SHADOW_BLEND`, `LK_SHADOW_FAR`. On
/// Apple's GPU compiler the props' cut-outs and the far cells stand at the
/// edge of what compiles (stage B3), so they take less. Measured (stage B2,
/// every pipeline built): `prop-cutout` takes the cascades' blend but not the
/// far map (not even one compare with its three matrix rows), `hlod-draw`
/// takes the far map in place of the cascades.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ShadowLevels {
    /// The cascades, their blend (`--cascade-blend`) and the far map past
    /// them (`--far-shadows`): the city and its probe face, agents, landmark
    /// wires, CC0.
    Full,
    /// The cascades and their blend: the props (none stands past 300 m; past
    /// the cascades' 160 m they stay unshadowed, as before).
    Near,
    /// The far map, no cascades: the far layer (cells, far trees, far
    /// lights), every pixel of which lies past the cascades' 160 m of view
    /// depth (cells past 320 m, far trees past 270 m from the eye), where the
    /// cascades' lookup returned 1 before.
    Far,
}

impl ShadowLevels {
    /// (cascades, blend, far map) compiled in.
    pub fn parts(self) -> (bool, bool, bool) {
        match self {
            ShadowLevels::Full => (true, true, true),
            ShadowLevels::Near => (true, true, false),
            ShadowLevels::Far => (false, false, true),
        }
    }
}

/// The shadow lookup's constants for a variant (look_light.wgsl `lk_shadow`).
pub fn shadow_wgsl(levels: ShadowLevels) -> String {
    let (c, b, f) = levels.parts();
    format!(
        "// generated by look.rs shadow_wgsl\nconst LK_SHADOW_CASCADES: bool = {c};\nconst LK_SHADOW_BLEND: bool = {b};\nconst LK_SHADOW_FAR: bool = {f};\nconst LK_CASCADE_BLEND_BAND: f32 = {:.6};\nconst LK_SHADOW_SOFT: bool = {};\nconst LK_SUN_PRE: bool = false;\n",
        shadow::CASCADE_BLEND_BAND,
        // (`--soft-shadows`) the penumbra's search and filter in the full variant only: the
        // props' cut-out pipeline stands at the edge of what Apple's compiler takes, and with
        // them failed (XPC_ERROR_CONNECTION_INTERRUPTED, measured); props keep the tent.
        // LK_SUN_PRE (look_light.wgsl `lk_sun_pre`): agents and lawn blades turn it on.
        levels == ShadowLevels::Full
    )
}

/// The opt-in features whose shader code is compiled into the pipelines
/// (stage P1). A feature that is off at start has its code compiled out of
/// every pipeline (generated `const SF_*` in `look_common_source`, read by
/// each feature's gate: `lk_lx_on`, `wx_level`, `sl_level`, `sx_in_bore`,
/// the structures' concrete, the shop lights, the facade clutter, the lamp
/// and headlight shadow test), so the frame with the feature off costs what
/// it cost before the feature existed: an untaken uniform branch still costs
/// every pixel in registers and occupancy on Apple's GPU (measured: the city's
/// early opaque draw 0.65 ms before the features, 4.0 ms with all of them in
/// and off, street_walk). With the feature on, its gate is the runtime test
/// it was before, so the output is the same.
///
/// The set is process-wide (`set_shader_features`), chosen by the app from
/// its options before the renderer and its pipelines are made; until it is set
/// every feature is compiled in (`ShaderFeatures::ALL`, the shaders as they
/// were before this set existed: what the renderer's own tests compose).
/// Pipelines are made once, so a feature compiled out stays off until the
/// next start (`limit` keeps a later options change from asking for it).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ShaderFeatures {
    /// The lighting additions' bits compiled in (`LX_BIT_*`; `LightingOptions::mask`).
    pub lx_bits: u32,
    /// Surface weathering (`--grime`; weathering.wgsl `wx_level`).
    pub grime: bool,
    /// Street life (`--street-life`; street_life.wgsl `sl_level`).
    pub street_life: bool,
    /// The grade-separated roads' concrete (`--structures`; draw.wgsl kind 12).
    pub structures: bool,
    /// Tunnel bores (`--tunnels`; structures.wgsl `sx_in_bore`).
    pub tunnels: bool,
    /// The shop windows' lights and rooms (`--shop-light`; draw.wgsl `fc_lit`, rooms.wgsl).
    pub shop_light: bool,
    /// Facade clutter: lit sign faces and their lettering (`--facade-clutter`; draw.wgsl `shade`).
    pub facade_clutter: bool,
    /// The cinematic look (`--look cinematic`; `SF_CINEMATIC`): every shader line of the
    /// cinematic look plan sits behind it, as well as behind its runtime test.
    pub cinematic: bool,
    /// The ray-traced diffuse light's G-buffer (`--rt-gi`, rt_gi.rs,
    /// rt_composite.rs): the hook spliced into look_light.wgsl and the
    /// G-buffer's values and the city's `fs_rtg` appended. Not in `ALL` (the
    /// shaders as before): the source text and the generated constants are
    /// unchanged without it.
    pub rt_gi: bool,
    /// The ray-traced reflections' G-buffer (`--rt-reflect`, rt_reflect.rs):
    /// as `rt_gi` (one G-buffer holds what either uses). Not in `ALL`.
    pub rt_reflect: bool,
    /// The physical daylight's sky in the lit passes' reflections and the
    /// volume's sky scale (`--no-phys-sky`; `SF_PHYS_SKY`: look_light.wgsl
    /// `lk_phys`, sky_volume.wgsl `vol_phys`). On by default, so in `NONE` too
    /// (the default frame draws it); compiled out when the option is off at start.
    pub phys_sky: bool,
    /// The aerial-perspective volume's lookup in the volume pass (`--no-ap-lut`;
    /// `SF_AP_LUT`: sky_volume.wgsl `vol_aerial`). On by default, as `phys_sky`.
    pub ap_lut: bool,
    /// The playable house's measured materials, lights and optics (eo-app
    /// `--beaver-house` and its `--house-*` switches; `SF_HOUSE`: draw.wgsl
    /// `house_bit`, fitted_finish.wgsl, window_optics.wgsl, porch_light.wgsl and
    /// their terms in look_light.wgsl). The world's: eo-app sets it with the
    /// house loaded (`of` leaves it off).
    pub house: bool,
    /// Locally tagged turf, footways, stone and freshwater in Golden Gate Park.
    pub park_materials: bool,
    pub park_margins: bool,
    pub park_aerial_ground: bool,
    pub park_upper_track: bool,
    pub park_upper_wear: bool,
    pub park_turf_fibres: bool,
    /// The calibrated source camera's display (`--blender-camera`;
    /// `SF_BLENDER_CAMERA`: look_finish.wgsl `finish_blender_camera`).
    pub blender_camera: bool,
    /// The ground contact under other players' bodies (eo-app `--connect`,
    /// off with `--no-player-contact` or `--no-remote-bodies`;
    /// `SF_PLAYER_CONTACT`: agents_draw.wgsl `ag_contact`). The session's:
    /// eo-app's online client sets it (`of` leaves it off).
    pub player_contact: bool,
    /// Photo mode (eo-app's, on unless `--no-photo-mode`; `SF_PHOTO_MODE`):
    /// its own passes (photo_mode.rs) are a pipeline of their own; what it
    /// adds to a shared pass is behind this (look_cine.wgsl: the bloom photo
    /// mode added before it). The app's: `of` leaves it off.
    pub photo_mode: bool,
    /// The landmark decks' rooms and the player on a deck (eo-app
    /// `--no-landmark-access` turns them off; `SF_LANDMARK_ACCESS`:
    /// landmarks_deck.wgsl and its callers in draw.wgsl, agents_draw.wgsl and
    /// surfaces_ao.wgsl). The world's: eo-app sets it with the decks built
    /// (`LandmarkStatic::access`; `of` leaves it off).
    pub landmark_access: bool,
    /// The far box's facade (`--no-far-facade`, `eo_kit::far_facade::enabled`;
    /// `SF_FAR_FACADE`: draw.wgsl's call into far_box.wgsl `fb_apply`). On by
    /// default, so in `NONE` too (the default frame draws it); compiled out
    /// when the option is off at start (the boxes then carry no facade either).
    pub far_facade: bool,
    /// The sea bed's habitats (eo-app `--underwater-habitats`, `--cove-detail`,
    /// `--black-point-intertidal` and the dive sites; `SF_SEABED`: draw.wgsl's
    /// kind-13 terms, the blades' sway, the bed's grains and the rockweed's
    /// transmitted light). The world's: eo-app sets it when the scene holds a
    /// seabed object (`of` leaves it off).
    pub seabed: bool,
    /// The submerged cove sediment (`--cove-sediment` with `--cove-detail`;
    /// `SF_COVE_SEDIMENT`: draw.wgsl's call into landmarks_surface.wgsl
    /// `lm_cove_sediment`).
    pub cove_sediment: bool,
    /// The kit glazing as a two-surface dielectric pane over its room, with the
    /// rooms' office depth, ceilings and window coverings (`--facade-glass`;
    /// draw.wgsl, rooms.wgsl `SF_FACADE_GLASS`; eo-render `facade::glass_from_args`).
    pub facade_glass: bool,
    /// The far layer's facades and roofs (`--far-facades`; hlod_draw.wgsl
    /// `SF_FAR_FACADES`; eo-render `facade::far_from_args`).
    pub far_facades: bool,
    /// The kit walls' run-off under each window and their soiled foot
    /// (`--facade-weather`; draw.wgsl, facade_age.wgsl `SF_FACADE_WEATHER`;
    /// eo-render `facade::weather_from_args`).
    pub facade_weather: bool,
    /// The street canyon in the kit glass: the sky over the opposite roofline,
    /// the opposite facades in sun or shade and the street, cast from the
    /// ambient volume's canyon (`--canyon-glass`; draw.wgsl, look_light.wgsl,
    /// rooms.wgsl `SF_CANYON_GLASS`; eo-render `facade::canyon_from_args`).
    pub canyon_glass: bool,
    /// The far layer's construction depth (`--far-relief`; hlod_draw.wgsl `SF_FAR_RELIEF`,
    /// hlod.rs `draw_wgsl`, hlod_district.rs roof frames; eo-render `facade::far_relief_from_args`):
    /// compiled in only with the switch (`ALL` leaves it out: no runtime gate), and then always on.
    pub far_relief: bool,
    /// The kit walls' ageing laid on the building instead of tiled blocks (`--facade-patina`;
    /// facade_age.wgsl, cc0.wgsl `SF_FACADE_PATINA`; eo-render `facade::patina_from_args`):
    /// compiled in only with the switch (`ALL` leaves it out: no runtime gate), and then always on.
    pub facade_patina: bool,
    /// The reveal round every kit pane: its sun shade, the sky it hides from the room and its
    /// reflection in the glass (`--window-depth`; draw.wgsl, rooms.wgsl `SF_WINDOW_DEPTH`; eo-render
    /// `facade::window_depth_from_args`): compiled in only with the switch (`ALL` leaves it out: no
    /// runtime gate), and then always on.
    pub window_depth: bool,
    /// The street's physically based surface pass (`--street-pbr`; street_pbr.wgsl,
    /// `SF_STREET_PBR`): compiled in only with the switch (eo-app sets it; the look's
    /// options do not carry it, and `ALL` leaves it out), and then always on.
    pub street_pbr: bool,
    /// The street track's round-2 passes (`STREET_*` bits: `--street-wear`,
    /// `--street-glare`, `--street-aggregate`, `--plaza-setts`, `--walk-relief`;
    /// `SF_STREET_WEAR`, `SF_STREET_GLARE`, `SF_STREET_AGGREGATE`, `SF_PLAZA_SETTS`,
    /// `SF_WALK_RELIEF`; `--road-wear`, `--pavement-age`: `SF_ROAD_WEAR`, `SF_PAVEMENT_AGE`): as `street_pbr`,
    /// compiled in only with their switches (eo-app sets them; `ALL` leaves them out).
    pub street: u32,
    /// The sun bounce (`--sun-bounce`; `SF_SUN_BOUNCE`): the occlusion pass's
    /// gather (surfaces_ao_sun.wgsl, its binding 5; `ao_shader_source`).
    pub sun_bounce: bool,
    /// (`--bounce-color`, with `sun_bounce`; `// sf:BOUNCE_COLOR+`) the far map's
    /// albedo layer: far_shadow.rs makes it and its casters' pipelines, the
    /// gather reads it at binding `B_AO_FAR_ALBEDO`. Opt-in (`ALL` and `NONE`
    /// leave it false).
    pub bounce_color: bool,
    /// The crowns over the ground (`--canopy-light`; canopy.rs, `// sf:CANOPY_LIGHT+`):
    /// the occlusion pass's `ao_canopy` and its map's bindings (`canopy::BIND_MAP`,
    /// `BIND_PARAMS`; `ao_shader_source`). Opt-in (`ALL` and `NONE` leave it false).
    pub canopy_light: bool,
    /// The occlusion's multi-bounce at the surface's albedo (`--ao-albedo`; `SF_AO_ALBEDO`, look_light.wgsl).
    pub ao_albedo: bool,
    /// The sun's penumbra (`--soft-shadows`; `SF_SOFT_SHADOWS`, look_light.wgsl `lk_cascade_soft`).
    pub soft_shadows: bool,
    /// The screen-space indirect light (`--screen-gi`; `SF_SCREEN_GI`): the
    /// occlusion pass's gather, history and filter (`ao_shader_source`, `ao_gi_filter_source`).
    pub screen_gi: bool,
    /// The light of what hides the sky (`--occluder-light`; `SF_OCCLUDER_LIGHT`,
    /// ambient.wgsl `amb_irradiance`, surfaces_ao_sun.wgsl's stand-in).
    pub occluder_light: bool,
    /// The wet surfaces (`--wet-surfaces`; sky_light.wgsl `sky_w2_on`, `SF_WET_SURFACES`).
    pub wet_surfaces: bool,
    /// The screen-space reflection's second generation (`--screen-reflect`; sky_light.wgsl `sky_sr_on`, `SF_SCREEN_REFLECT`).
    pub screen_reflect: bool,
    /// The probe grid's sky as the frame draws it and its GGX levels (`--probe-sky`;
    /// probe_sky.wgsl, `SF_PROBE_SKY`): its pipelines are made only with it.
    pub probe_sky: bool,
    /// The water the street's relief holds and the film by the surface under it
    /// (`--wet-relief`; sky_light.wgsl `sky_wr_*`, `SF_WET_RELIEF`; over `--wet-surfaces`).
    pub wet_relief: bool,
    /// The cars' rear lamps as streak lights on the wet street (`--lamp-streaks`;
    /// sky_light.wgsl `sky_ls_*`, `SF_LAMP_STREAKS`; the gather's pick, sky_lamp_streaks.wgsl,
    /// and its words after the streak list made only with it; under the cinematic look).
    pub lamp_streaks: bool,
    /// The camera model under the cinematic look (`--cine-camera`; `SF_CAMERA`; cine_post.rs):
    /// its passes are made only with it, and its lines in the post and bloom shaders sit behind it.
    pub camera: bool,
    /// The camera model's later features compiled in (`cine_post::CAM_BIT_*`: `--camera-tone`,
    /// `--white-balance`, `--lens-halation`, `--camera-sharpen`, `--lens-flare`,
    /// `--camera-resolve` (`SF_CAM_RESOLVE` here: the resolve's shader), `--camera-print`;
    /// cine_post.rs `SF_CAM_*`), only with the model.
    /// New code: `ALL` leaves it out, as the shaders were before it.
    pub camera_bits: u32,
    /// The cars' materials and lamps (`--car-materials`; `SF_CAR_MATERIALS`,
    /// agents_draw.wgsl `ag_car_*`): compiled into the agents' pipelines only.
    pub car_materials: bool,
    /// The cars' reflections of the street's brightest lights (`--car-reflections`;
    /// `SF_CAR_REFLECTIONS`, agents_draw.wgsl `ag_car_far_lights`): the agents' pipelines only.
    pub car_reflections: bool,
    /// The cars' lamps (`--car-lamps`; `SF_CAR_LAMPS`, agents_draw.wgsl `ag_lamp`, the
    /// light gather's `LT_CAR_LAMPS`, agents.rs `car_lamps_wgsl`). New code with no
    /// runtime test in the gather: `ALL` leaves it out.
    pub car_lamps: bool,
    /// The cars in the wet (`--car-wet`; `SF_CAR_WET`, agents_contact.wgsl). `ALL` leaves it out.
    pub car_wet: bool,
    /// The cars' worn finish (`--car-finish`; `SF_CAR_FINISH`, agents_draw.wgsl). `ALL` leaves it out.
    pub car_finish: bool,
    /// The night's photometric scale (`--night-photometry`; `SF_NIGHT_PHOTOMETRY`):
    /// the practicals' gain on the emission the shaders carry in the rig's units.
    pub night_photometry: bool,
    /// Each street lamp's pool as a bounce light (`--lamp-bounce`; `SF_LAMP_BOUNCE`,
    /// sky.rs `lamp_bounce_wgsl`'s `LT_LAMP_BOUNCE`).
    pub lamp_bounce: bool,
    /// The city sky's stars by its limiting magnitude (`--urban-sky`; `SF_URBAN_SKY`).
    pub urban_sky: bool,
    /// Office storeys behind the glass (`--office-floors`; `SF_OFFICE_FLOORS`, rooms.wgsl).
    pub office_floors: bool,
    /// Lit homes and shops seen from the night street (`--room-depth`; `SF_ROOM_DEPTH`, rooms.wgsl).
    pub room_depth: bool,
    /// The street lamps as units (`--lamp-units`; `SF_LAMP_UNITS`: each switched on by its own
    /// control, its output, colour bin and faults; sky_lights.wgsl, hlod_lights.wgsl, props_draw.wgsl).
    pub lamp_units: bool,
    /// The luminaires' own optics (`--luminaires`; `SF_LUMINAIRES`: the lamp in its lantern
    /// or lens, the glass lit by it, no sprite orb where the fixture is drawn).
    pub luminaires: bool,
    /// The vehicles' rear lamps as lights (`--rear-lamps`; `SF_REAR_LAMPS`, sky_lights.wgsl).
    pub rear_lamps: bool,
    /// The signals' lit lenses as lights (`--signal-spill`; `SF_SIGNAL_SPILL`, sky_lights.wgsl).
    pub signal_spill: bool,
    /// Lit homes on the lamps' photometric scale (`--lit-rooms`; `SF_LIT_ROOMS`, rooms.wgsl).
    pub lit_rooms: bool,
    /// The overhead wires lit as the scene's surfaces (`--wire-light`; `SF_WIRE_LIGHT`, props_wires.wgsl).
    pub wire_light: bool,
    /// The natural-detail bits compiled in (`NATURE_*`; their `// sf:` blocks, `sf_select`).
    /// New code with no runtime test: `ALL` leaves it out, as the shaders were before it.
    pub nature: u32,
    /// Volumetric cloudscape (`--volumetric-clouds`; `SF_VOL_CLOUDS`, `// sf:VOL_CLOUDS`).
    pub volumetric_clouds: bool,
    /// Physical rain & wind surface FX (`--weather-fx`; `SF_WEATHER_FX`, `// sf:WEATHER_FX`).
    pub weather_fx: bool,
    /// AAA photoreal building & skyline shaders (`AAA_*` bits; `SF_AAA_*`, `// sf:AAA_BUILDINGS`).
    /// Compile-time gated (like `street_pbr`/`nature`): `ALL` and `NONE` leave it 0 so default `medium`
    /// and `tests/shader_features` bit-parity tests stay unchanged.
    pub aaa_buildings: u32,
    /// Photoreal bridge, viaduct & tunnel weathering (`--structure-weather`; `SF_STRUCTURE_WEATHER`,
    /// `// sf:STRUCTURE_WEATHER`). Opt-in (`ALL` and `NONE` leave it false).
    pub structure_weather: bool,
    /// Live traffic & emergency vehicle lighting (`--car-signals`; `SF_CAR_SIGNALS`,
    /// `// sf:CAR_SIGNALS`). Opt-in (`ALL` and `NONE` leave it false).
    pub car_signals: bool,
    /// The near-field hero's claim on the crowd's cull (eo-app `--npc-hero`;
    /// `// sf:NPC_HERO` blocks in agents_cull.wgsl). Its own shaders (people_hero.rs) are
    /// made only with it. The app's: `of` leaves it off; `ALL` and `NONE` too.
    pub npc_hero: bool,
    /// Limit physical infill trim to clear courses in the cooked plan.
    pub pcg_opening_trim: bool,
    /// The hero's portrait focus in the camera model's depth of field (`--npc-hero` under
    /// `--cine-camera`; `// sf:PORTRAIT_DOF` blocks in look_cine_camera.wgsl). The app's:
    /// `of` leaves it off; `ALL` and `NONE` too.
    pub portrait_dof: bool,
    /// The cinematic grade's retuned keys (`--grade-retune`, under `--look cinematic`): no
    /// shader code; cine_post.rs `CineGpu::new` bakes the grade's tables from them at start,
    /// as it bakes the camera's bits' keys. Opt-in (`ALL` and `NONE` leave it false).
    pub grade_retune: bool,
    /// The walkable market's materials and lights (eo-app `--supermarket`; `// sf:SUPERMARKET`):
    /// UV0-mapped PBR maps (`authored::F_UV0_MAPS`: draw.wgsl's vertex and fragment terms,
    /// the traced scene's albedo), its practicals in the light gather, the roof terms it keeps
    /// off its floor and its horizontal display glass. The world's: eo-app sets it with the
    /// market loaded (`of` leaves it off; `ALL` and `NONE` too: new code, the shaders as before).
    pub supermarket: bool,
    /// Golden Gate Park AAA textured GLB assets (eo-app `--park-aaa-assets`; `// sf:PARK_AAA`,
    /// `// sf:UV0_MAPS`): UV0-mapped PBR maps (`authored::F_UV0_MAPS`) + `AlphaMode::Mask` cutout
    /// (`authored::F_ALPHA_MASK`) on landmark hero & CC0 GLBs. Opt-in (`ALL` and `NONE` leave it false).
    pub park_aaa: bool,
    /// Generalized runtime `F_UV0_MAPS` shader path (`--uv0-maps` / `--no-uv0-maps`; `// sf:UV0_MAPS`):
    /// auto-enabled by `eo-app` whenever any `F_UV0_MAPS` material is registered in `MaterialTable`
    /// (Embarcadero modular props, Golden Gate Bridge & city landmark heroes, Bay Market, park heroes).
    /// `ALL`, `NONE`, and `of` leave it false so existing shader-gate tests remain unchanged.
    pub uv0_maps: bool,
    /// The market's interior shading (`--interior-pbr` with `--supermarket`;
    /// `// sf:INTERIOR_PBR`, `LK_INTERIOR_PBR`). The world's, as `supermarket`.
    pub interior_pbr: bool,
    /// Blender Cycles-calibrated residential interior shading (`--house-cycles-pbr`;
    /// `// sf:HOUSE_CYCLES_PBR`, `// sf:HOUSE_CYCLES_PBR_ALL`, `LK_HOUSE_CYCLES_PBR`).
    /// Opt-in (`ALL` and `NONE` leave it false so default `medium` stays bit-identical).
    pub house_cycles_pbr: bool,
    /// The parking garages' luminaires (`--garage-lights` with `--garage-structures`;
    /// `// sf:GARAGE_LIGHTS`, garage_lights.rs): their lenses' glow and their light. Opt-in
    /// (`ALL`, `NONE` and `of` leave it false: new code, the shaders as before).
    pub garage_lights: bool,
    /// Mix measured ground scans into the nearby regional land receiver.
    pub planet_ground_albedo: bool,
    /// Use the surveyed regional surface finishes for secondary ray hits.
    pub planet_trace_finishes: bool,
    /// Filtered building-local laps on upward regional kit membrane surfaces.
    pub planet_roof_laps: bool,
    /// The ray-traced light's refinements (`--rt-refine` with `--rt-gi` or `--rt-reflect`;
    /// `// sf:RT_REFINE`, rt_*.wgsl). Opt-in (`ALL` and `NONE` leave it false).
    pub rt_refine: bool,
    /// Unified reflector classification & shared reflection resolver (`--unified-reflect`;
    /// `SF_UNIFIED_REFLECT`, `// sf:UNIFIED_REFLECT`, `// sf:UNIFIED_REFLECT_ALL`). Opt-in.
    pub unified_reflect: bool,
    /// Real sunlight entering windows + physical dielectric glass transmission (`--window-sunlight`;
    /// `SF_WINDOW_SUNLIGHT`, `// sf:WINDOW_SUNLIGHT`). Opt-in.
    pub window_sunlight: bool,
    /// True 3D hardware ray-traced glass reflections (`--glass-rt`; `SF_GLASS_RT`,
    /// `// sf:GLASS_RT`, `// sf:GLASS_RT_ALL`). Opt-in (`ALL` and `NONE` leave it false).
    pub glass_rt: bool,
    /// Stage 2 Hybrid Interiors (`--hybrid-rooms`; `SF_HYBRID_ROOMS`, `// sf:HYBRID_ROOMS+`):
    /// dual Cycles-baked BC7 interior atlas (`rm_atlas` + `rm_atlas_nrd`), 5-wall + 3-card
    /// normal-mapped parallax with live sunlight/mullion shadows, and Tier A <-> Tier B glass
    /// crossfade. Opt-in (`ALL` and `NONE` leave it false).
    pub hybrid_rooms: bool,
    /// Primary hardware ray-traced sun shadows (`--rt-shadows`; `SF_RT_SHADOWS`,
    /// `// sf:RT_SHADOWS+`, `// sf:RT_SHADOWS_ALL+`): exports unshadowed direct sun lighting +
    /// raster visibility into `GSlot::K` (`rtg_k`) and composites the traced shadow delta.
    /// Opt-in (`ALL` and `NONE` leave it false).
    pub rt_shadows: bool,
    /// Trace alpha-tested leaf cards in primary sun rays.
    pub rt_leaf_shadows: bool,
    /// Pose nearby primary sun leaf meshes with their current prop wind.
    pub rt_wind_leaf_shadows: bool,
    /// Mark wind motion for temporal reuse without smearing it in motion blur.
    pub foliage_velocity: bool,
    /// (`--turf-sward`) the lawn sward's material (turf_sward.wgsl, `// sf:TURF_SWARD+`, with
    /// `NATURE_TURF`). Opt-in (`ALL` and `NONE` leave it false: the shader text as before).
    pub turf_sward: bool,
    /// (`--natural-ground`) the natural ground's canopy model: terrain_cover.wgsl appended to the
    /// city and far-layer shaders, draw.wgsl's `// sf:NATURAL_GROUND+` hook. Opt-in (`ALL` and
    /// `NONE` leave it false).
    pub natural_ground: bool,
    /// The mapped lawns and their blades share one filtered field of growth and wear.
    pub natural_grass: bool,
    /// (`--clump-sward`) Unified multi-scale clumped sward shading, fine multi-species
    /// tufts, ground micro-shadowing, and continuous anti-tiling (`clump_sward.wgsl`,
    /// `// sf:CLUMP_SWARD+`). Opt-in (`ALL` and `NONE` leave it false).
    pub clump_sward: bool,
    /// Pillar 5 TAA polish + wire/curb/window anti-shimmer (`--taa-polish`; `SF_TAA_POLISH`,
    /// `// sf:TAA_POLISH+`). Opt-in (`ALL` and `NONE` leave it false so `medium` stays bit-identical).
    pub taa_polish: bool,
    /// Pillar 5 TAAU temporal upscaling + MIP bias (`--render-scale < 1.0` / `--taau`; `SF_TAAU`,
    /// `// sf:TAAU+`). Opt-in (`ALL` and `NONE` leave it false).
    pub taau: bool,
    /// Pillar 5 standalone post-TAA RCAS sharpen (`--rcas`; `SF_RCAS`, `// sf:RCAS+`).
    /// Opt-in (`ALL` and `NONE` leave it false).
    pub rcas: bool,
    /// Pillar 5 auto-exposure v2 (percentile log-average, asymmetric adaptation, daytime stop-down;
    /// `--auto-exposure-v2`; `SF_AUTO_EXP_V2`, `// sf:AUTO_EXP_V2+`). Opt-in (`ALL` and `NONE` leave it false).
    pub auto_exposure_v2: bool,
    /// Pillar 5 subtle real-time gameplay depth of field (`--dof`; `SF_DOF`, `// sf:DOF+`).
    /// Opt-in (`ALL` and `NONE` leave it false).
    pub dof: bool,
    /// Pillar 5 per-pixel camera + object motion blur (`--motion-blur`; `SF_MOTION_BLUR`,
    /// `// sf:MOTION_BLUR+`). Opt-in (`ALL` and `NONE` leave it false).
    pub motion_blur: bool,
    /// Pillar 5 Karis-averaged firefly-free bloom prefilter (`--bloom-karis`; `SF_BLOOM_KARIS`,
    /// `// sf:BLOOM_KARIS+`). Opt-in (`ALL` and `NONE` leave it false).
    pub bloom_karis: bool,
    /// Dynamic motion vectors & reactive TAA masks for wind-swaying foliage, grass, falling
    /// leaves, water, and rain (`--motion-vectors` / `--no-motion-vectors`; `SF_MOTION_VECTORS`,
    /// `// sf:MOTION_VECTORS+`). Opt-in (`ALL` and `NONE` leave it false; inert on `medium`).
    pub motion_vectors: bool,
    /// Pure-WGSL temporal super resolution / reconstruction (`--tsr` / `--no-tsr`; `SF_TSR`,
    /// `// sf:TSR+`). Opt-in (`ALL` and `NONE` leave it false so `medium` stays bit-identical).
    pub tsr: bool,
    /// Zero-allocation dynamic resolution scaling (`--dynamic-res`; `SF_DRS`,
    /// `// sf:DRS+`). Opt-in (`ALL` and `NONE` leave it false so `medium` stays bit-identical).
    pub drs: bool,
    /// The subway station's baked light (eo-app `--subway-art`; `// sf:STATION`, draw.wgsl
    /// `st_baked_light`): a model vertex with normal w byte 24 carries its Cycles light pass
    /// in its colour and is lit by it alone. The world's, as `supermarket` (`of`, `ALL` and
    /// `NONE` leave it off: the shaders as before).
    pub station: bool,
    /// (`--subway`) The running escalators' steps along their belts (escalators.rs; `// sf:ESCALATORS`,
    /// draw.wgsl `esc_move`): on with a belt in the world (`--no-running-escalators`: none). The world's, as
    /// `station` (`of`, `ALL` and `NONE` leave it off: the shaders as before).
    pub escalators: bool,
    /// A lift car's finishes (lift_car.rs; `// sf:LIFT_CAR`, lift_car.wgsl `lift_surface`): on with a finished car
    /// in the world (`--no-lift-interior`: the plain car, none). The world's, as `escalators` (`of`, `ALL` and
    /// `NONE` leave it off: the shaders as before).
    pub lift_car: bool,
    /// The far city's canyons and lit storeys (`--far-city`; hlod_draw.wgsl `SF_FAR_CITY`,
    /// `// sf:FAR_CITY+`, hlod.rs `FC_*`; eo-render `facade::far_city_from_args`): compiled
    /// in only with the switch (`ALL` and `NONE` leave it false: no runtime gate).
    pub far_city: bool,
    /// (`--light-balance`, light_balance.rs) indirect light of the right amount and kind:
    /// `// sf:LIGHT_BALANCE` blocks. Opt-in (`ALL` and `NONE` leave it false).
    pub light_balance: bool,
    /// The air and the lens (`--air-lens`, under `--look cinematic`; `SF_AIR_LENS`,
    /// `// sf:AIR_LENS+`). Opt-in (`ALL` and `NONE` leave it false).
    pub air_lens: bool,
    /// Phase 5/6 cinematic photoreal shaders (`--cinematic-shaders`; `SF_CINEMATIC_SHADERS`):
    /// warm golden-sun directional scaling & rim, Mie sky aureole, quadratic IGN contact shadow,
    /// forward-scattered crepuscular shafts, filmic halation/finish, 4K clarity/grain, and
    /// cinema-lens bloom weights. Opt-in (`ALL` and `NONE` leave it false; inert on `medium`).
    pub cinematic_shaders: bool,
    /// Opt-in physical high-sun chromaticity in the near-city direct key.
    pub neutral_sun_key: bool,
    /// Physically based game cinematography lookdev (`--game-cinematic`; `SF_GAME_CINEMATIC`,
    /// `// sf:GAME_CINEMATIC+`). Opt-in (`ALL` and `NONE` leave it false; zero cost when off).
    pub game_cinematic: bool,
    /// (`--true-dark`, plan LI0.2; opt-in, eo-look `light_truth`) every light-ledger row with a
    /// shader gate off (`SF_TRUE_DARK`; the rows in eo-look `data/light-ledger.json`, each marked
    /// `LIGHT-LEDGER(<id>)` where it lives). `ALL` and `NONE` leave it false; off: compiled out.
    pub true_dark: bool,
    /// (`--palm-leaf-light`; opt-in, eo-look `light_truth`) the corridor's date palm leaflets lit as
    /// a measured leaf (draw.wgsl `// sf:PALM_LEAF_LIGHT+`). `ALL` and `NONE` leave it false; off:
    /// compiled out, the shader text as before.
    pub palm_leaf_light: bool,
    /// Night practicals: the lamps' pools, glare and low beams (`--night-light`; `SF_NIGHT_LIGHT`,
    /// `// sf:NIGHT_LIGHT+`; eo-sky `night::night_light`). Opt-in (`ALL` and `NONE` leave it false).
    pub night_light: bool,
    /// The windows' glass, rooms and night light (`--window-glass`; `// sf:WINDOW_GLASS`,
    /// `// sf:WINDOW_GLASS_ALL`: rooms.wgsl, rt_reflect.wgsl; `hybrid_rooms::window_glass_from_args`).
    /// Compiled in only with the switch (no runtime gate): `ALL` and `NONE` leave it false.
    pub window_glass: bool,
    /// (`--traced-windows`) A window the traced glass reflection meets on another facade drawn
    /// as its own reflection over its room, and a recessed shop front seeing past its own
    /// building's outer plane (rt_reflect.wgsl `// sf:TRACED_WINDOWS`, `rr_trace_glass` only;
    /// `rt_reflect::traced_windows_from_args`). Compiled in only with the switch (no runtime
    /// gate): `ALL` and `NONE` leave it false, and no tier or look turns it on.
    pub traced_windows: bool,
    /// (`--glass-detail`) The traced glass reflection meets the trees' real leaves and the walls'
    /// relief (rt_reflect.wgsl `rr_leaf_hit`; `rt_reflect::glass_detail_from_args`). It needs the
    /// leaves the traced sun shadow loads (`rt_leaf_shadows`).
    pub glass_detail: bool,
    /// Share a mirror sample inside flat, distant panes only (`--adaptive-glass`).
    pub adaptive_glass: bool,
    /// (`--glass-reproject`, opt-in, acts with `--glass-rt`; `--no-glass-reproject`) The resolve's
    /// temporal anti-aliasing reads a glass pixel's history where its traced reflection was
    /// last frame as well as where the pane was (sky_resolve.wgsl `// sf:GLASS_REPROJECT`;
    /// `rt_reflect::glass_reproject_from_args`). Compiled in only with it: `ALL` and `NONE`
    /// leave it false.
    pub glass_reproject: bool,
    /// (`--car-rt`) Traced reflections on the near cars' lacquer, glass and bare metal
    /// (agents_rt.wgsl; agents.rs `car_rt_source`, `AgentsGpu::enable_car_rt`): the cars' own
    /// traced pipelines are made only with it (and the traced scene), the agents' other
    /// pipelines and every other shader as before. Opt-in (`ALL` and `NONE` leave it false).
    pub car_rt: bool,
    /// Ray-traced contact grounding (`--rt-contact`; `// sf:RT_CONTACT+` in rt_shadow.wgsl, the
    /// near-field occlusion pass rt_contact.rs made only with it). Opt-in (`ALL` and `NONE` leave it false).
    pub rt_contact: bool,
    /// Multi-volume interior lighting (`--interior-volumes`; `SF_INTERIOR_VOLUMES`,
    /// `// sf:INTERIOR_VOLUMES+`, `// sf:INTERIOR_VOLUMES_ALL+`). Opt-in (`ALL` and `NONE` leave
    /// it false so existing shader-gate and outdoor `medium` tests remain bit-identical).
    pub interior_volumes: bool,
    /// The far city in the air's own haze away from the sun (`--far-haze`; sky_resolve.wgsl
    /// `// sf:FAR_HAZE+`, `// sf:FAR_HAZE-`): compiled in only with the switch (`ALL` and `NONE`
    /// leave it false: the shaders as before).
    pub far_haze: bool,
    /// Far glass filtered by its pixel footprint (`--far-filter`; far_box.wgsl, hlod_draw.wgsl
    /// `// sf:FAR_FILTER+`): compiled in only with the switch (`ALL` and `NONE` leave it false).
    pub far_filter: bool,
    /// Every glass path on one pane model (`--pane-grid`; look_common.wgsl `glass_pane_slope`,
    /// `// sf:PANE_GRID`): compiled in only with the switch (`ALL` and `NONE` leave it false).
    pub pane_grid: bool,
    /// Multi-bounce path tracer (`--path-trace`, rt_path_trace.rs, `// sf:PATH_TRACE`). Opt-in (`ALL` and `NONE` leave it false).
    pub path_trace: bool,
    /// Path-traced full-BRDF cluster-guided ReSTIR DI (`--pt-restir-di`, `// sf:PT_RESTIR_DI`). Opt-in (`ALL` and `NONE` leave it false).
    pub pt_restir_di: bool,
    /// NVIDIA SHaRC world-space Spatial Hash Radiance Cache (`--sharc`, `// sf:SHARC`). Opt-in (`ALL` and `NONE` leave it false).
    pub sharc: bool,
    /// NVIDIA ReSTIR GI spatiotemporal path resampling (`--restir-gi`, `// sf:RESTIR_GI`). Opt-in (`ALL` and `NONE` leave it false).
    pub restir_gi: bool,
    /// Unified multi-bounce GGX specular path tracing (`--pt-specular`, `// sf:PT_SPECULAR`). Opt-in (`ALL` and `NONE` leave it false).
    pub pt_specular: bool,
    /// Unbiased stationary Monte Carlo reference mode (`--pt-reference`, `// sf:PT_REFERENCE`). Opt-in (`ALL` and `NONE` leave it false).
    pub pt_reference: bool,
    /// Unified GPU liquid physics & phase memory (`--liquid-physics` / `--no-liquid-physics`, default on).
    pub liquid_physics: bool,
    /// Nested Cascade 1 micro-ripple solver (`--liquid-micro` / `--no-liquid-micro`, default on).
    pub liquid_micro: bool,
    /// Multi-weather aerial & coastal ocean cinematography (`--aerial-ocean` / `--no-aerial-ocean`, default on).
    pub aerial_ocean: bool,
    /// Inland absorption, scattering and wind shelter (`--water-profiles`).
    pub water_profiles: bool,
    /// Resolve calm lake reflections and omit cinematic film grain (`--clear-water`).
    pub clear_water: bool,
    /// Wind waves and depth-dependent clarity on inland water (`--water-waves`).
    pub water_waves: bool,
    /// Horizon-aware reflections and submerged light filtering (--wave-optics).
    pub wave_optics: bool,
    /// Directional gusts on inland ripples, gated by wave optics.
    pub lake_gusts: bool,
    /// Use the sky pass's spectral scale for reflected light.
    pub cinematic_reflections: bool,
    /// Cylindrical lens streaks and vertically oval out-of-focus highlights.
    pub anamorphic: bool,
    /// Respect sealed interiors and sky visibility in ordinary raster lighting.
    pub enclosed_light: bool,
    /// Draw direct light from the solar or lunar key and active emitter records.
    pub source_lighting: bool,
    /// Trace the finite emitters in a registered shop scene with source lighting.
    pub rt_interior_emitters: bool,
    /// (`--lamp-ownership`) Each static lamp shows its lens once, by the draw
    /// that showed more of it: the near lens up close, the far sprite from
    /// where it is the brighter (hlod_lights.rs `far_draws_lens`). Works only
    /// with `source_lighting` (`lamp_ownership_active`; `// sf:LAMP_OWNERSHIP+`).
    pub lamp_ownership: bool,
    /// (`--far-lamp-photometry`) Parsed and reported, but no shader reads it:
    /// its first law dimmed the far sprite to the near lens's level and was
    /// taken out (hlod_lights.rs). Works only with lamp ownership
    /// (`far_lamp_photometry_active`).
    pub far_lamp_photometry: bool,
    /// (`--pool-return`) Past the near lamps' bounce lights, a surface takes the
    /// street's return of its lamps' pools from the lamp pool map
    /// (look_light.wgsl `lk_pool_return`). Works only with `source_lighting`
    /// (`pool_return_active`; `// sf:POOL_RETURN+`).
    pub pool_return: bool,
    /// (`--cluster-fit`) A light enters only the light cells its field can
    /// reach, and a full cell ranks a low beam by its share toward the cell
    /// (sky_lights.wgsl `lt_fit_light`, `lt_fit_cell`, `lt_fit_share`). Works
    /// only with `source_lighting` (`cluster_fit_active`; `// sf:CLUSTER_FIT+`).
    pub cluster_fit: bool,
    /// (`--true-lamp-colour`) The night's sources emit their own chromaticity:
    /// the adaptation written into their colours is left to the camera
    /// (eo-sky `lights::night_source_adaptation`). Works only with
    /// `source_lighting` (`true_lamp_colour_active`); no shader text reads it.
    pub true_lamp_colour: bool,
    /// (`--shop-luminance`) A lit shop's hybrid room at its window's own
    /// luminance (rooms.wgsl `rm_hybrid_shop_pane`, `rm_hybrid_room`;
    /// `// sf:HYBRID_ROOMS&SHOP_LUMINANCE+`). In only with `hybrid_rooms`
    /// (`ShaderFeatures::of`).
    pub shop_luminance: bool,
    /// (`--lit-windows`) A far home's windows lit by the room (hlod_draw.wgsl
    /// `lw_night`; `// sf:LIT_WINDOWS+`); the look's uniform carries the share
    /// of lit rooms with the option (`rooms::lit_windows_env`).
    pub lit_windows: bool,
    /// Use the skyline fallback only where the ambient volume lacks coverage.
    pub visible_bounce: bool,
    /// Apply upper sky and lower ground visibility to their own daylight lobes.
    pub sky_transport: bool,
    /// Set the post-camera grain from the camera's gain (one code by day, the sensor's noise by night); the output dither stays.
    pub shadow_grain: bool,
    /// Reject cross-surface taps in screen bounce history and its reconstruction.
    pub gi_visibility: bool,
    /// (`--contact-visibility`; `// sf:CONTACT_VISIBILITY+` in rt_contact.wgsl) The traced near
    /// field as a visibility, joined with the gather's by the lesser of the two. The near-field
    /// pass (rt_contact.rs) is made with it, without `rt_contact`'s traced sun shadow part.
    /// Opt-in (`ALL` and `NONE` leave it false).
    pub contact_visibility: bool,
    /// (`--night-sky`; `// sf:NIGHT_SKY+` in look_sky.wgsl, probe_sky.wgsl, sky_resolve.wgsl and
    /// night_sky.wgsl; sky.rs `night_sky_common`, `night_sky_volume`) The clear night sky from its
    /// sources: the natural sky, the moon's light scattered by the air, and the street lamps' flux
    /// scattered back by the air over the city (eo-sky night_sky.rs), the stars at their flux; under
    /// a clear sky the dome's night tints and the resolve's indigo regrade and floor are not
    /// applied. Opt-in (`ALL` and `NONE` leave it false).
    pub night_sky: bool,
    /// Encode each compact indirect light channel logarithmically in scene units.
    pub cache_precision: bool,
    /// Reconstruct probe lighting from samples on the receiving surface.
    pub cache_visibility: bool,
    /// Linear diagnostics for the separate tunnel shader, only in probe captures.
    pub bore_probe: bool,
    /// Use a stable sampling phase and consistent cascade transitions.
    pub stable_shadows: bool,
    pub virtual_shadow_maps: bool,
    /// Launch-only fine sun pages for specialized object receivers.
    pub vsm_compact_receivers: bool,
    /// Launch-only alpha-tested UV0 masks for static sun cascades and pages.
    pub sun_cutout_shadows: bool,
    /// Keep the daytime highlight knee above middle grey in shade-dominated frames.
    pub daylight_highlights: bool,
    /// (`--shade-tone`) open shade at street-photo contrast in the photographic camera's display.
    pub shade_tone: bool,
    /// Opt-in tree-local curve on lit foliage and wood, including distant draws.
    pub tree_tone: bool,
    /// Preserve metal roughness and energy and transform traced normals correctly.
    pub surface_lighting: bool,
    /// Common material evaluation for raster and secondary hits, including mapped finishes.
    pub physical_materials: bool,
    /// Stabilize reflections when using the physical material workflow.
    pub stable_reflections: bool,
    /// Preserve directional grain and highlights on brushed metal.
    pub brushed_metal: bool,
    /// Stable projections on continuous finishes and tangent frames on imported meshes.
    pub continuous_surfaces: bool,
    /// Weathered grey sheet, separate from the gilt.
    pub cladding_finish: bool,
    /// Isolate the grey panels' projector contribution.
    pub skip_cladding_flood: bool,
    /// Unified photorealism lookdev pass (`--photoreal`; `SF_PHOTOREAL`, `// sf:PHOTOREAL+`,
    /// `// sf:PHOTOREAL_CITY+`). Opt-in (`ALL` and `NONE` leave it false; inert when off).
    pub photoreal: bool,
    /// Photographic filmic tone mapping and ground-weighted exposure metering (`--photo-tonemap`;
    /// `SF_PHOTO_TONEMAP`). Opt-in (`ALL` and `NONE` leave it false; inert on `medium`).
    pub photo_tonemap: bool,
    /// Unified global physical exposure and sensitometric AgX tone mapping (`--hyper-tonemap`;
    /// `// sf:HYPER_TONEMAP+`). Opt-in (`ALL` and `NONE` leave it false; 0 bytes when off).
    pub hyper_tonemap: bool,
    /// Opt-in milder chroma with no extra blue gain in the cinematic tone mapper.
    pub natural_grade: bool,
    /// Trace nearby detailed static models registered with the scene.
    pub trace_authored: bool,
    /// Use one hue-preserving response and highlight meter for the entire HDR scene.
    pub scene_tonemap: bool,
    /// Lived-in station wear, multi-walk stairs, damp reflective recesses, deep recessed micro-AO,
    /// and directional real-world lighting without flat room-filling ambient wash (`--station-patina`;
    /// `SF_STATION_PATINA`, `// sf:STATION_PATINA+`). Opt-in (`ALL` and `NONE` leave it false).
    pub station_patina: bool,
    /// Unified engine-wide multi-bounce SSGI (`--global-gi`; `SF_GLOBAL_GI`, `// sf:GLOBAL_GI+`).
    /// Opt-in (`ALL` and `NONE` leave it false).
    pub global_gi: bool,
    /// Unified hybrid reflections: textured SSR-first + hardware RT fallback (`--hybrid-reflect`;
    /// `SF_HYBRID_REFLECT`, `// sf:HYBRID_REFLECT+`). Opt-in (`ALL` and `NONE` leave it false).
    pub hybrid_reflect: bool,
    /// Real-time world-space cascaded DDGI multi-bounce radiance cache (`--radiance-cache`;
    /// `SF_RADIANCE_CACHE`, `// sf:RADIANCE_CACHE+`). Opt-in (`ALL` and `NONE` leave it false).
    pub radiance_cache: bool,
    /// ReSTIR DI / MegaLights-style stochastic many-light shadowing (`--restir-di`;
    /// `SF_RESTIR_DI`, `// sf:RESTIR_DI+`). Opt-in (`ALL` and `NONE` leave it false).
    pub restir_di: bool,
    /// Beer-Lambert RGB underwater medium attenuation for deferred GI (`--underwater-gi-atten`;
    /// `// sf:UNDERWATER_GI_ATTEN+`). Opt-in (`ALL` and `NONE` leave it false; inert when off).
    pub underwater_gi_atten: bool,
    pub dynamic_lighting: bool,
    /// (`--light-field`; `// sf:LIGHT_FIELD+`) the one runtime indirect-light path: set by eo-app
    /// models.rs only with ray queries, `rt_gi` and the radiance cache (`of` leaves it false).
    pub light_field: bool,
    /// Align previous-frame AO reprojection to its actual top-left receiver
    /// lattice (`--lf-phase-correct`, explicit and off by default).
    pub lf_phase_correct: bool,
    /// Keep verified distant map occlusion across a traced contact shadow.
    pub rt_map_hold: bool,
    /// Global material-class surface patina & stair wear (`--global-patina`; `SF_GLOBAL_PATINA`,
    /// `// sf:GLOBAL_PATINA+`, `// sf:GLOBAL_PATINA_ALL+`). Opt-in (`ALL` and `NONE` leave it false).
    pub global_patina: bool,
    /// (`--ms-ggx`) the GGX multiple-scattering term (`SF_MS_GGX`, brdf.rs). Opt-in (`ALL` and `NONE` leave it false).
    pub ms_ggx: bool,
    pub pbr: crate::brdf::PbrFeatures,
    /// (`--aniso-16x`) Upgrade remaining 4x/8x samplers to 16x anisotropic filtering. Opt-in (`ALL` and `NONE` leave it false).
    pub aniso_16x: bool,
    /// (`--ssaa` / `--render-scale > 1.0`) Gameplay SSAA Mitchell-Netravali downsample in
    /// `sky_resolve.wgsl` (`SF_SSAA`, `// sf:SSAA+`). Opt-in (`ALL` and `NONE` leave it false).
    pub ssaa: bool,
    /// (`--procedural-aa`) Analytic `fwidth` box-filtered procedural AA (`SF_PROCEDURAL_AA`,
    /// `// sf:PROCEDURAL_AA+`, `// sf:PROCEDURAL_AA_ALL+`). Opt-in (`ALL` and `NONE` leave it false).
    pub procedural_aa: bool,
    /// (`--metalfx`) Native Apple MetalFX Temporal Scaler pre-AA resolve & motion-vector path
    /// (`SF_METALFX`, `// sf:METALFX+`). Opt-in (`ALL` and `NONE` leave it false).
    pub metalfx: bool,
    /// (`--z-stabilize`) Engine-level Z-fighting & shadow stabilization (`SF_Z_STABILIZE`).
    /// On by default across all modes and quality tiers (`ALL` and `NONE` keep it true; `--no-z-stabilize` compiles it out).
    pub z_stabilize: bool,
    /// (`--ground-contact-blend`) the scanned rock's ground-contact band (`// sf:GROUND_CONTACT+`,
    /// ground_contact.rs). Opt-in (`ALL` and `NONE` leave it false).
    pub ground_contact_blend: bool,
    /// (`--micro-shadow`) the material occlusion's shadow over the key light (`// sf:MICRO_SHADOW+`,
    /// micro_shadow.rs; the city's near pipelines only). Opt-in (`ALL` and `NONE` leave it false).
    pub micro_shadow: bool,
}

impl ShaderFeatures {
    /// Every feature compiled in (the shaders as before stage P1). The street's
    /// physically based pass stays out: it has no runtime gate, so compiling it in
    /// turns it on; it comes in only with its switch (`--street-pbr`). So do the
    /// natural-detail bits (`nature`: new code with no runtime test).
    pub const ALL: Self = Self {
        lx_bits: u32::MAX, grime: true, street_life: true, structures: true, tunnels: true, shop_light: true, facade_clutter: true, cinematic: true,
        rt_gi: false, rt_reflect: false, phys_sky: true, ap_lut: true, house: true, park_materials: true, park_margins: true, park_aerial_ground: true, park_upper_track: true, park_upper_wear: true, park_turf_fibres: true, blender_camera: true, player_contact: true, photo_mode: true, landmark_access: true, far_facade: true, seabed: true, cove_sediment: true,
        facade_glass: true, far_facades: true, facade_weather: true, canyon_glass: true, far_relief: false, facade_patina: false, window_depth: false, // the facades track
        street_pbr: false, street: 0, // the street track
        sun_bounce: true, ao_albedo: true, soft_shadows: true, screen_gi: true, occluder_light: true, // the light track
        bounce_color: false, // (opt-in: its albedo layer is made only with the switch)
        wet_surfaces: true, screen_reflect: true, probe_sky: true, wet_relief: true, lamp_streaks: true, // the reflect track
        camera: true, camera_bits: 0, // the camera track
        car_materials: true, car_reflections: true, car_lamps: false, car_wet: false, car_finish: false, // the vehicles track
        night_photometry: true, lamp_bounce: true, urban_sky: true, office_floors: true, room_depth: true, lamp_units: true, luminaires: true, rear_lamps: true, signal_spill: true, lit_rooms: true, wire_light: true, // the night track
        nature: 0, // the nature track
        volumetric_clouds: true, weather_fx: true,
        aaa_buildings: 0,
        structure_weather: false,
        car_signals: false,
        npc_hero: false,
        pcg_opening_trim: false,
        portrait_dof: false,
        grade_retune: false,
        supermarket: false,
        park_aaa: false,
        uv0_maps: false,
        interior_pbr: false,
        house_cycles_pbr: false,
        garage_lights: false,
        planet_ground_albedo: false,
        planet_trace_finishes: false,
        planet_roof_laps: false,
        rt_refine: false,
        unified_reflect: false,
        window_sunlight: false,
        glass_rt: false,
        hybrid_rooms: false,
        rt_shadows: false,
        rt_leaf_shadows: false,
        rt_wind_leaf_shadows: false,
        foliage_velocity: false,
        turf_sward: false,
        natural_ground: false,
        natural_grass: false,
        clump_sward: false,
        taa_polish: false,
        taau: false,
        rcas: false,
        auto_exposure_v2: false,
        dof: false,
        motion_blur: false,
        bloom_karis: false,
        motion_vectors: false,
        tsr: false,
        drs: false,
        station: false,
        escalators: false,
        lift_car: false,
        far_city: false,
        light_balance: false,
        canopy_light: false,
        air_lens: false,
        cinematic_shaders: false,
        neutral_sun_key: false,
        game_cinematic: false,
        true_dark: false,
        palm_leaf_light: false,
        night_light: false,
        window_glass: false,
        traced_windows: false,
        glass_detail: false,
        adaptive_glass: false,
        glass_reproject: false,
        car_rt: false,
        rt_contact: false,
        interior_volumes: false,
        far_haze: false,
        far_filter: false,
        pane_grid: false,
        path_trace: false,
        pt_restir_di: false,
        sharc: false,
        restir_gi: false,
        pt_specular: false,
        pt_reference: false,
        liquid_physics: true,
        liquid_micro: true,
        aerial_ocean: true,
        water_profiles: false,
        clear_water: false,
        water_waves: false,
        wave_optics: false,
        lake_gusts: false, // (gated by `wave_optics`, which `ALL` leaves out)
        cinematic_reflections: false,
        anamorphic: false,
        enclosed_light: false,
        source_lighting: false,
        rt_interior_emitters: false,
        lamp_ownership: false,
        far_lamp_photometry: false,
        pool_return: false,
        cluster_fit: false,
        true_lamp_colour: false,
        shop_luminance: false,
        lit_windows: false,
        visible_bounce: false,
        sky_transport: false,
        shadow_grain: false,
        gi_visibility: false,
        contact_visibility: false,
        night_sky: false,
        cache_precision: false,
        cache_visibility: false,
        bore_probe: false,
        stable_shadows: false,
        virtual_shadow_maps: false,
        vsm_compact_receivers: false,
        sun_cutout_shadows: false,
        daylight_highlights: false,
        shade_tone: false,
        tree_tone: false,
        surface_lighting: true,
        physical_materials: true,
        stable_reflections: true,
        brushed_metal: true,
        continuous_surfaces: false,
        cladding_finish: false,
        skip_cladding_flood: false,
        photoreal: false,
        photo_tonemap: false,
        hyper_tonemap: false,
        natural_grade: false,
        trace_authored: false,
        scene_tonemap: false,
        station_patina: false,
        global_gi: false,
        hybrid_reflect: false,
        radiance_cache: false,
        restir_di: false,
        underwater_gi_atten: false,
        dynamic_lighting: false,
        light_field: false,
        lf_phase_correct: false,
        rt_map_hold: false,
        global_patina: false,
        ms_ggx: false,
        pbr: crate::brdf::PbrFeatures(0),
        aniso_16x: false,
        ssaa: false,
        procedural_aa: false,
        metalfx: false,
        z_stabilize: true,
        ground_contact_blend: false,
        micro_shadow: false,
    };
    /// No opt-in feature compiled in (the default frame's pipelines: the
    /// features on by default, `phys_sky`, `ap_lut`, `far_facade`, `volumetric_clouds` and `weather_fx`, stay in).
    pub const NONE: Self = Self {
        lx_bits: 0, grime: false, street_life: false, structures: false, tunnels: false, shop_light: false, facade_clutter: false, cinematic: false,
        rt_gi: false, rt_reflect: false, phys_sky: true, ap_lut: true, house: false, park_materials: false, park_margins: false, park_aerial_ground: false, park_upper_track: false, park_upper_wear: false, park_turf_fibres: false, blender_camera: false, player_contact: false, photo_mode: false, landmark_access: false, far_facade: true, seabed: false, cove_sediment: false,
        facade_glass: false, far_facades: false, facade_weather: false, canyon_glass: false, far_relief: false, facade_patina: false, window_depth: false, // the facades track
        street_pbr: false, street: 0, // the street track
        sun_bounce: false, ao_albedo: false, soft_shadows: false, screen_gi: false, occluder_light: false, // the light track
        bounce_color: false,
        wet_surfaces: false, screen_reflect: false, probe_sky: false, wet_relief: false, lamp_streaks: false, // the reflect track
        camera: false, camera_bits: 0, // the camera track
        car_materials: false, car_reflections: false, car_lamps: false, car_wet: false, car_finish: false, // the vehicles track
        night_photometry: false, lamp_bounce: false, urban_sky: false, office_floors: false, room_depth: false, lamp_units: false, luminaires: false, rear_lamps: false, signal_spill: false, lit_rooms: false, wire_light: false, // the night track
        nature: 0, // the nature track
        volumetric_clouds: true, weather_fx: true,
        aaa_buildings: 0,
        structure_weather: false,
        car_signals: false,
        npc_hero: false,
        pcg_opening_trim: false,
        portrait_dof: false,
        grade_retune: false,
        supermarket: false,
        park_aaa: false,
        uv0_maps: false,
        interior_pbr: false,
        house_cycles_pbr: false,
        garage_lights: false,
        planet_ground_albedo: false,
        planet_trace_finishes: false,
        planet_roof_laps: false,
        rt_refine: false,
        unified_reflect: false,
        window_sunlight: false,
        glass_rt: false,
        hybrid_rooms: false,
        rt_shadows: false,
        rt_leaf_shadows: false,
        rt_wind_leaf_shadows: false,
        foliage_velocity: false,
        turf_sward: false,
        natural_ground: false,
        natural_grass: false,
        clump_sward: false,
        taa_polish: false,
        taau: false,
        rcas: false,
        auto_exposure_v2: false,
        dof: false,
        motion_blur: false,
        bloom_karis: false,
        motion_vectors: false,
        tsr: false,
        drs: false,
        station: false,
        escalators: false,
        lift_car: false,
        far_city: false,
        light_balance: false,
        canopy_light: false,
        air_lens: false,
        cinematic_shaders: false,
        neutral_sun_key: false,
        game_cinematic: false,
        true_dark: false,
        palm_leaf_light: false,
        night_light: false,
        window_glass: false,
        traced_windows: false,
        glass_detail: false,
        adaptive_glass: false,
        glass_reproject: false,
        car_rt: false,
        rt_contact: false,
        interior_volumes: false,
        far_haze: false,
        far_filter: false,
        pane_grid: false,
        path_trace: false,
        pt_restir_di: false,
        sharc: false,
        restir_gi: false,
        pt_specular: false,
        pt_reference: false,
        liquid_physics: true,
        liquid_micro: true,
        aerial_ocean: true,
        water_profiles: false,
        clear_water: false,
        water_waves: false,
        wave_optics: false,
        lake_gusts: false,
        cinematic_reflections: false,
        anamorphic: false,
        enclosed_light: false,
        source_lighting: false,
        rt_interior_emitters: false,
        lamp_ownership: false,
        far_lamp_photometry: false,
        pool_return: false,
        cluster_fit: false,
        true_lamp_colour: false,
        shop_luminance: false,
        lit_windows: false,
        visible_bounce: false,
        sky_transport: false,
        shadow_grain: false,
        gi_visibility: false,
        contact_visibility: false,
        night_sky: false,
        cache_precision: false,
        cache_visibility: false,
        bore_probe: false,
        stable_shadows: false,
        virtual_shadow_maps: false,
        vsm_compact_receivers: false,
        sun_cutout_shadows: false,
        daylight_highlights: false,
        shade_tone: false,
        tree_tone: false,
        surface_lighting: false,
        physical_materials: false,
        stable_reflections: false,
        brushed_metal: false,
        continuous_surfaces: false,
        cladding_finish: false,
        skip_cladding_flood: false,
        photoreal: false,
        photo_tonemap: false,
        hyper_tonemap: false,
        natural_grade: false,
        trace_authored: false,
        scene_tonemap: false,
        station_patina: false,
        global_gi: false,
        hybrid_reflect: false,
        radiance_cache: false,
        restir_di: false,
        underwater_gi_atten: false,
        dynamic_lighting: false,
        light_field: false,
        lf_phase_correct: false,
        rt_map_hold: false,
        global_patina: false,
        ms_ggx: false,
        pbr: crate::brdf::PbrFeatures(0),
        aniso_16x: false,
        ssaa: false,
        procedural_aa: false,
        metalfx: false,
        z_stabilize: true,
        ground_contact_blend: false,
        micro_shadow: false,
    };

    /// The features the look's options ask for, with the world's (`structures`,
    /// `tunnels`, `facade_clutter`: eo-app's `--structures`, `--tunnels`,
    /// `--facade-clutter`, which the look's options do not carry).
    pub fn of(o: &LookOptions, structures: bool, tunnels: bool, facade_clutter: bool) -> Self {
        Self {
            lx_bits: o.lighting.mask(),
            grime: o.grime > 0,
            street_life: o.street_life > 0,
            structures,
            tunnels: structures && tunnels,
            shop_light: o.sky.shop_light > 0,
            facade_clutter,
            cinematic: o.look.is_cinematic(),
            rt_gi: o.lighting.rt_gi,
            rt_reflect: o.lighting.rt_reflect || o.glass_rt,
            phys_sky: o.sky.phys_sky,
            ap_lut: o.sky.ap_lut,
            house: false,
            park_materials: false,
            park_margins: false,
            park_aerial_ground: false, park_upper_track: false, park_upper_wear: false, park_turf_fibres: false,
            blender_camera: o.blender_camera,
            player_contact: false,
            photo_mode: false,
            landmark_access: false,
            far_facade: eo_kit::far_facade::enabled(),
            seabed: false,
            cove_sediment: o.cove_sediment && o.cove_detail,
            facade_glass: false,
            far_facades: false,
            facade_weather: false,
            canyon_glass: false,
            far_relief: false,
            facade_patina: false,
            window_depth: false,
            street_pbr: o.street_pbr,
            street: 0,
            sun_bounce: o.sun_bounce,
            bounce_color: o.ao && o.sun_bounce && o.bounce_color && o.lighting.far_shadows > 0,
            ao_albedo: o.ao_albedo,
            soft_shadows: o.soft_shadows,
            screen_gi: o.screen_gi,
            occluder_light: o.occluder_light,
            wet_surfaces: o.sky.wet_surfaces,
            screen_reflect: o.sky.screen_reflect,
            probe_sky: o.sky.probe_sky,
            wet_relief: o.sky.wet_relief,
            lamp_streaks: o.sky.lamp_streaks,
            camera: o.look.is_cinematic() && o.sky.cine_camera,
            camera_bits: if o.look.is_cinematic() && o.sky.cine_camera {
                o.sky.cam_bits & (crate::cine_post::CAM_BITS_ALL | crate::cine_post::CAM_BIT_SHADE_EXPOSURE | crate::cine_post::CAM_BIT_ADAPT_GLARE
                    | crate::cine_post::CAM_BIT_DAYLIGHT_SHOULDER)
            } else {
                0
            },
            car_materials: o.car_materials > 0,
            car_reflections: o.car_materials > 0 && o.car_reflections > 0,
            car_lamps: o.car_materials > 0 && o.car_lamps > 0,
            car_wet: o.car_materials > 0 && o.car_wet > 0,
            car_finish: o.car_materials > 0 && o.car_finish > 0,
            night_photometry: o.sky.night_photometry,
            lamp_bounce: o.sky.lamp_bounce,
            urban_sky: o.sky.urban_sky,
            office_floors: o.sky.office_floors,
            room_depth: o.sky.room_depth,
            lamp_units: o.sky.lamp_units,
            luminaires: o.sky.luminaires,
            rear_lamps: o.sky.rear_lamps,
            signal_spill: o.sky.signal_spill,
            lit_rooms: o.sky.lit_rooms,
            wire_light: o.sky.wire_light,
            nature: o.nature & NATURE_ALL,
            volumetric_clouds: o.sky.volumetric_clouds,
            weather_fx: o.sky.weather_fx,
            aaa_buildings: o.aaa_buildings & AAA_ALL,
            structure_weather: structures && o.structure_weather,
            car_signals: o.car_signals,
            npc_hero: false,
            pcg_opening_trim: false,
            portrait_dof: false,
            grade_retune: o.look.is_cinematic() && o.grade_retune,
            supermarket: false,
            park_aaa: false,
            uv0_maps: false,
            interior_pbr: false,
            house_cycles_pbr: o.house_cycles_pbr,
            garage_lights: false,
            planet_ground_albedo: false,
            planet_trace_finishes: false,
            planet_roof_laps: false,
            rt_refine: o.rt_refine && (o.lighting.rt_gi || o.lighting.rt_reflect || o.lighting.path_trace || o.lighting.pt_restir_di || o.glass_rt || o.rt_shadows),
            unified_reflect: o.unified_reflect || o.glass_rt,
            window_sunlight: o.window_sunlight || o.glass_rt || o.hybrid_rooms,
            glass_rt: o.glass_rt,
            hybrid_rooms: o.hybrid_rooms,
            rt_shadows: o.rt_shadows,
            rt_leaf_shadows: o.rt_shadows && o.rt_leaf_shadows,
            rt_wind_leaf_shadows: o.rt_shadows && o.rt_leaf_shadows && o.rt_wind_leaf_shadows,
            foliage_velocity: o.foliage_velocity,
            turf_sward: o.turf_sward,
            natural_ground: o.natural_ground,
            natural_grass: o.natural_grass,
            clump_sward: o.clump_sward,
            taa_polish: o.sky.taa_polish || o.sky.metalfx,
            taau: o.sky.render_scale < 0.999 || o.sky.taa_polish || (o.sky.tsr && o.sky.taa) || (o.sky.drs_target_fps > 0.0 && (o.sky.taa || o.sky.metalfx)) || o.sky.cmaa2 || o.sky.metalfx,
            rcas: o.sky.rcas,
            auto_exposure_v2: o.sky.auto_exposure_v2,
            dof: o.sky.dof,
            motion_blur: o.sky.motion_blur,
            bloom_karis: o.sky.bloom_karis,
            motion_vectors: o.sky.motion_vectors || o.sky.metalfx,
            tsr: o.sky.tsr && o.sky.taa,
            drs: (o.sky.drs_target_fps > 0.0 || (o.sky.tsr && o.sky.taa) || o.sky.metalfx) && (o.sky.taa || o.sky.metalfx),
            station: false,
            escalators: false,
            lift_car: false,
            far_city: false,
            light_balance: crate::light_balance::enabled(),
            canopy_light: o.ao && o.canopy_light,
            air_lens: o.look.is_cinematic() && o.air_lens,
            cinematic_shaders: o.look.is_cinematic() && o.cinematic_shaders,
            neutral_sun_key: o.neutral_sun_key
                && o.sky.phys_sky
                && o.sky.weather_fx
                && o.look.is_cinematic()
                && (o.cinematic_shaders || o.photoreal),
            game_cinematic: o.game_cinematic,
            true_dark: eo_look::light_truth::light_truth().true_dark,
            palm_leaf_light: eo_look::light_truth::light_truth().palm_leaf_light,
            night_light: eo_sky::night::night_light(),
            window_glass: crate::hybrid_rooms::window_glass_from_args(),
            traced_windows: crate::rt_reflect::traced_windows_from_args(),
            glass_detail: o.glass_rt && o.rt_shadows && o.rt_leaf_shadows && crate::rt_reflect::glass_detail_from_args(),
            adaptive_glass: o.glass_rt && crate::rt_reflect::adaptive_glass_from_args(),
            glass_reproject: o.glass_rt && crate::rt_reflect::glass_reproject_from_args(),
            car_rt: crate::agents::car_rt() && o.car_materials > 0,
            rt_contact: o.rt_contact,
            interior_volumes: o.interior_volumes,
            far_haze: o.far_haze,
            far_filter: o.far_filter,
            pane_grid: o.pane_grid || crate::rooms::real_windows_pane_grid(), // (`--real-windows` brings it)
            path_trace: o.lighting.path_trace,
            pt_restir_di: o.lighting.pt_restir_di,
            sharc: o.lighting.sharc,
            restir_gi: o.lighting.restir_gi,
            pt_specular: o.lighting.pt_specular,
            pt_reference: o.lighting.pt_reference,
            liquid_physics: o.liquid_physics,
            liquid_micro: o.liquid_physics && o.liquid_micro,
            aerial_ocean: (o.water_features & crate::water::FEAT_AERIAL_OCEAN) != 0,
            water_profiles: o.water_profiles,
            clear_water: o.clear_water,
            water_waves: o.water_waves,
            wave_optics: o.wave_optics,
            lake_gusts: o.wave_optics && o.lake_gusts,
            cinematic_reflections: o.cinematic_reflections,
            anamorphic: o.anamorphic && o.look.is_cinematic() && o.sky.cine_camera,
            enclosed_light: false,
            source_lighting: false,
            rt_interior_emitters: false,
            lamp_ownership: false,
            far_lamp_photometry: false,
            pool_return: false,
            cluster_fit: false,
            true_lamp_colour: false,
            // (`--shop-luminance`) the hybrid shop rooms' code alone: nothing to compile in without them
            shop_luminance: o.hybrid_rooms && o.shop_luminance,
            lit_windows: o.lit_windows,
            visible_bounce: false,
            sky_transport: false,
            shadow_grain: false,
            gi_visibility: false,
            contact_visibility: false,
            night_sky: false,
            cache_precision: false,
            cache_visibility: false,
            bore_probe: (18..=25).contains(&(probe_channel().round() as i32)),
            stable_shadows: false,
            virtual_shadow_maps: o.virtual_shadow_maps,
            vsm_compact_receivers: o.virtual_shadow_maps && o.vsm_compact_receivers,
            sun_cutout_shadows: o.sun_cutout_shadows,
            daylight_highlights: false,
            shade_tone: false,
            tree_tone: false,
            surface_lighting: o.surface_lighting.unwrap_or(o.physical_materials),
            physical_materials: o.physical_materials,
            stable_reflections: o.physical_materials && o.stable_reflections,
            brushed_metal: o.physical_materials && o.brushed_metal,
            continuous_surfaces: false,
            cladding_finish: false,
            skip_cladding_flood: false,
            photoreal: o.photoreal,
            photo_tonemap: o.photo_tonemap,
            hyper_tonemap: o.hyper_tonemap,
            trace_authored: o.trace_authored,
            natural_grade: o.natural_grade && o.hyper_tonemap && o.look.is_cinematic() && o.sky.cine_camera,
            scene_tonemap: o.scene_tonemap && o.hyper_tonemap && o.look.is_cinematic() && o.sky.cine_camera && !crate::one_camera::enabled(),
            station_patina: o.station_patina,
            global_gi: o.global_gi,
            hybrid_reflect: o.hybrid_reflect,
            radiance_cache: o.radiance_cache,
            restir_di: o.restir_di,
            underwater_gi_atten: o.underwater_gi_atten,
            dynamic_lighting: o.dynamic_lighting,
            light_field: false,
            lf_phase_correct: false,
            rt_map_hold: false,
            global_patina: o.global_patina,
            ms_ggx: o.ms_ggx,
            pbr: o.pbr,
            aniso_16x: o.aniso_16x,
            ssaa: o.sky.render_scale > 1.001 || o.sky.taa_polish || (o.sky.tsr && o.sky.taa) || o.sky.cmaa2 || o.sky.metalfx,
            procedural_aa: o.procedural_aa,
            metalfx: o.sky.metalfx,
            z_stabilize: o.z_stabilize,
            ground_contact_blend: o.ground_contact_blend,
            micro_shadow: o.micro_shadow,
        }
    }

    /// The Hyper display curve alone owns the daylight shoulder.
    pub fn daylight_shoulder_active(&self) -> bool {
        self.camera && self.hyper_tonemap && !self.scene_tonemap
            && self.camera_bits & crate::cine_post::CAM_BIT_METER != 0
            && self.camera_bits & crate::cine_post::CAM_BIT_DAYLIGHT_SHOULDER != 0
            && !crate::one_camera::enabled()
    }

    /// Brushed finishes use the physical material model in every draw path.
    pub fn brushed_metal_active(&self) -> bool {
        self.physical_materials && self.brushed_metal
    }

    /// Align the forward AO receiver to its producer's actual sampling lattice.
    pub fn lf_phase_correct_active(&self) -> bool {
        self.lf_phase_correct && self.light_field && self.rt_gi && self.radiance_cache && !self.path_trace
    }

    /// Whether multi-volume interior lighting (`// sf:INTERIOR_VOLUMES`,
    /// `// sf:INTERIOR_VOLUMES_ALL`) is compiled into shaders: active when
    /// `interior_volumes`, `station`, or `house_cycles_pbr` is enabled, or when
    /// both `interior_pbr` and `supermarket` are active.
    pub fn interior_volumes_active(&self) -> bool {
        self.interior_volumes || self.station || self.house_cycles_pbr || (self.interior_pbr && self.supermarket)
    }

    /// Share the frame-light diffuser model across primary ReSTIR DI, ray
    /// hits and the dedicated shop upload. PT has its own light enumeration
    /// and keeps its original profile until ownership is unified there.
    pub fn rt_interior_emitters_active(&self) -> bool {
        self.rt_interior_emitters && self.source_lighting && self.supermarket
            && !(self.path_trace || self.pt_restir_di || self.pt_specular
                || self.pt_reference || self.sharc || self.restir_gi)
    }

    /// Whether the per-lamp ownership bits are compiled in (`--lamp-ownership`):
    /// only with source lighting, whose gather writes them.
    pub fn lamp_ownership_active(&self) -> bool {
        self.source_lighting && self.lamp_ownership
    }

    /// Whether the far lamp sprites take the near lens's brightness
    /// (`--far-lamp-photometry`): only where lamp ownership hands a lamp from
    /// one draw to the other.
    pub fn far_lamp_photometry_active(&self) -> bool {
        self.lamp_ownership_active() && self.far_lamp_photometry
    }

    /// Whether surfaces take the pools' return from the lamp pool map
    /// (`--pool-return`): only with source lighting, which took out the fill
    /// that stood for it.
    pub fn pool_return_active(&self) -> bool {
        // `--far-lamp-light` brings it: at night a wall high over a lit street had the sky alone
        // (lab toggle `wall_return`, 0 or 1 at start-up, for an off and on pair)
        self.source_lighting && crate::lab::toggle_bool("wall_return", self.pool_return || crate::far_wear::far_lamp_light())
    }

    /// Whether the light cells are fitted to each light's field
    /// (`--cluster-fit`): only with source lighting, whose full cells choose
    /// their own lights.
    pub fn cluster_fit_active(&self) -> bool {
        self.source_lighting && self.cluster_fit
    }

    /// Whether the night's sources emit their own chromaticity
    /// (`--true-lamp-colour`): only with source lighting.
    pub fn true_lamp_colour_active(&self) -> bool {
        self.source_lighting && self.true_lamp_colour
    }

    /// Whether the lamp and headlight shadow test is compiled in (light_shadow.rs `use_wgsl`).
    pub fn light_shadows(&self) -> bool {
        self.lx_bits & (LX_BIT_LIGHT_SHADOWS | LX_BIT_HEADLIGHT_SHADOWS) != 0
    }

    /// `o` with every look feature this set compiled out turned off (a
    /// feature off at start comes on only after a restart; one compiled in
    /// may go off and on again). Levels are kept where the feature is in.
    pub fn limit(&self, o: &LookOptions) -> LookOptions {
        let mut l = *o;
        let lx = |bit: u32| self.lx_bits & bit != 0;
        let g = &mut l.lighting;
        g.cascade_blend &= lx(LX_BIT_CASCADE_BLEND);
        if !lx(LX_BIT_FAR_SHADOWS) {
            g.far_shadows = 0;
        }
        if !lx(LX_BIT_AMBIENT_VOLUME) {
            g.ambient_volume = 0;
            g.ground_bounce = false;
        }
        if !lx(LX_BIT_PROBE_GRID) {
            g.probe_grid = 0;
        }
        if !lx(LX_BIT_LIGHT_SHADOWS) {
            g.light_shadows = 0;
            g.light_shadow_moving = false;
        }
        if !lx(LX_BIT_HEADLIGHT_SHADOWS) {
            g.headlight_shadows = 0;
        }
        if !lx(LX_BIT_LIT_FOG) {
            g.lit_fog = 0;
        }
        g.smooth_time &= lx(LX_BIT_SMOOTH_TIME);
        g.rt_gi &= self.rt_gi;
        g.rt_reflect &= self.rt_reflect;
        g.path_trace &= self.path_trace;
        g.pt_restir_di &= self.pt_restir_di;
        g.sharc &= self.sharc;
        g.restir_gi &= self.restir_gi;
        g.pt_specular &= self.pt_specular;
        g.pt_reference &= self.pt_reference;
        if !self.grime {
            l.grime = 0;
        }
        if !self.street_life {
            l.street_life = 0;
        }
        if !self.shop_light {
            l.sky.shop_light = 0;
        }
        if !self.cinematic {
            l.look = eo_look::cinematic::LookProfile::Default;
            l.sky.cinematic = false;
        }
        l.sky.phys_sky &= self.phys_sky;
        l.sky.ap_lut &= self.ap_lut;
        l.blender_camera &= self.blender_camera;
        l.cove_sediment &= self.cove_sediment;
        l.sun_bounce &= self.sun_bounce;
        l.bounce_color &= self.bounce_color && self.sun_bounce;
        l.canopy_light &= self.canopy_light;
        l.ao_albedo &= self.ao_albedo;
        l.soft_shadows &= self.soft_shadows;
        l.screen_gi &= self.screen_gi;
        l.occluder_light &= self.occluder_light;
        if !self.wet_surfaces {
            l.sky.wet_surfaces = false;
        }
        if !self.screen_reflect {
            l.sky.screen_reflect = false;
        }
        l.sky.probe_sky &= self.probe_sky;
        l.sky.wet_relief &= self.wet_relief;
        l.sky.lamp_streaks &= self.lamp_streaks;
        l.sky.cine_camera &= self.camera;
        l.sky.cam_bits &= self.camera_bits;
        if !self.car_materials {
            l.car_materials = 0;
        }
        if !self.car_reflections {
            l.car_reflections = 0;
        }
        if !self.car_lamps {
            l.car_lamps = 0;
        }
        if !self.car_wet {
            l.car_wet = 0;
        }
        if !self.car_finish {
            l.car_finish = 0;
        }
        l.sky.night_photometry &= self.night_photometry;
        l.sky.lamp_bounce &= self.lamp_bounce;
        l.sky.urban_sky &= self.urban_sky;
        l.sky.office_floors &= self.office_floors;
        l.sky.room_depth &= self.room_depth;
        l.sky.lamp_units &= self.lamp_units;
        l.sky.luminaires &= self.luminaires;
        l.sky.rear_lamps &= self.rear_lamps;
        l.sky.signal_spill &= self.signal_spill;
        l.sky.lit_rooms &= self.lit_rooms;
        l.sky.wire_light &= self.wire_light;
        l.nature &= self.nature;
        l.sky.volumetric_clouds &= self.volumetric_clouds;
        l.sky.weather_fx &= self.weather_fx;
        l.aaa_buildings &= self.aaa_buildings;
        l.sky.aaa_aerial &= (self.aaa_buildings & AAA_AERIAL) != 0;
        l.structure_weather &= self.structure_weather;
        l.car_signals &= self.car_signals;
        l.grade_retune &= self.grade_retune;
        l.interior_pbr &= self.interior_pbr;
        l.house_cycles_pbr &= self.house_cycles_pbr;
        l.rt_refine &= self.rt_refine;
        l.unified_reflect &= self.unified_reflect;
        l.window_sunlight &= self.window_sunlight;
        l.glass_rt &= self.glass_rt;
        l.hybrid_rooms &= self.hybrid_rooms;
        l.rt_shadows &= self.rt_shadows;
        l.rt_leaf_shadows &= self.rt_leaf_shadows && l.rt_shadows;
        l.rt_wind_leaf_shadows &= self.rt_wind_leaf_shadows && l.rt_leaf_shadows;
        l.foliage_velocity &= self.foliage_velocity;
        l.natural_ground &= self.natural_ground;
        l.natural_grass &= self.natural_grass;
        l.clump_sward &= self.clump_sward;
        l.street_pbr &= self.street_pbr;
        l.sky.taa_polish &= self.taa_polish;
        if !self.taau && l.sky.render_scale < 1.0 {
            l.sky.render_scale = 1.0;
        }
        if !self.ssaa && l.sky.render_scale > 1.0 {
            l.sky.render_scale = 1.0;
        }
        l.sky.rcas &= self.rcas;
        l.sky.auto_exposure_v2 &= self.auto_exposure_v2;
        l.sky.dof &= self.dof;
        l.sky.motion_blur &= self.motion_blur;
        l.sky.bloom_karis &= self.bloom_karis;
        l.sky.motion_vectors &= self.motion_vectors;
        l.sky.tsr &= self.tsr;
        l.sky.metalfx &= self.metalfx || self.tsr || self.taa_polish;
        if !self.drs {
            l.sky.drs_target_fps = 0.0;
        }
        l.air_lens &= self.air_lens;
        l.cinematic_shaders &= self.cinematic_shaders;
        l.neutral_sun_key &= self.neutral_sun_key;
        l.game_cinematic &= self.game_cinematic;
        l.rt_contact &= self.rt_contact;
        l.interior_volumes &= self.interior_volumes_active();
        l.far_haze &= self.far_haze;
        l.far_filter &= self.far_filter;
        l.pane_grid &= self.pane_grid;
        l.shop_luminance &= self.shop_luminance;
        l.lit_windows &= self.lit_windows;
        l.liquid_physics &= self.liquid_physics;
        l.liquid_micro &= self.liquid_physics && self.liquid_micro;
        l.water_profiles &= self.water_profiles;
        l.clear_water &= self.clear_water;
        l.water_waves &= self.water_waves;
        // (`--lake-gusts`) a sub-switch of `--wave-optics`: limited only where wave optics are asked,
        // left as asked otherwise (its default is on, its parent's off).
        if l.wave_optics {
            l.lake_gusts &= self.wave_optics && self.lake_gusts;
        }
        l.wave_optics &= self.wave_optics;
        l.cinematic_reflections &= self.cinematic_reflections;
        l.anamorphic &= self.anamorphic;
        if !self.aerial_ocean {
            l.water_features &= !crate::water::FEAT_AERIAL_OCEAN;
        }
        l.photoreal &= self.photoreal;
        l.photo_tonemap &= self.photo_tonemap;
        l.hyper_tonemap &= self.hyper_tonemap;
        l.trace_authored &= self.trace_authored;
        l.natural_grade &= self.natural_grade && l.hyper_tonemap;
        l.scene_tonemap &= self.scene_tonemap && l.hyper_tonemap;
        l.station_patina &= self.station_patina;
        l.global_gi &= self.global_gi;
        l.hybrid_reflect &= self.hybrid_reflect;
        l.radiance_cache &= self.radiance_cache;
        l.restir_di &= self.restir_di;
        l.underwater_gi_atten &= self.underwater_gi_atten;
        l.global_patina &= self.global_patina;
        l.physical_materials &= self.physical_materials;
        l.stable_reflections &= l.physical_materials && self.stable_reflections;
        l.brushed_metal &= l.physical_materials && self.brushed_metal;
        if !self.surface_lighting {
            l.surface_lighting = Some(false);
        }
        l.ms_ggx &= self.ms_ggx;
        l.pbr.0 &= self.pbr.0;
        l.aniso_16x &= self.aniso_16x;
        l.procedural_aa &= self.procedural_aa;
        l.z_stabilize &= self.z_stabilize;
        l.ground_contact_blend &= self.ground_contact_blend;
        l.micro_shadow &= self.micro_shadow;
        l
    }

    /// The generated constants (look_common_source; every shader on the look's common code reads them).
    pub fn wgsl(&self) -> String {
        format!(
            "\n// generated by look.rs ShaderFeatures::wgsl (stage P1: what is off is compiled out)\nconst SF_LX_BITS: u32 = {}u;\n{}{}{}",
            self.lx_bits,
            [
                ("SF_GRIME", self.grime),
                ("SF_STREET_LIFE", self.street_life),
                ("SF_STRUCTURES", self.structures),
                ("SF_TUNNELS", self.tunnels),
                ("SF_SHOP_LIGHT", self.shop_light),
                ("SF_FACADE_CLUTTER", self.facade_clutter),
                ("SF_CINEMATIC", self.cinematic),
                ("SF_PHYS_SKY", self.phys_sky),
                ("SF_AP_LUT", self.ap_lut),
                ("SF_HOUSE", self.house),
                ("SF_BLENDER_CAMERA", self.blender_camera),
                ("SF_PLAYER_CONTACT", self.player_contact),
                ("SF_PHOTO_MODE", self.photo_mode),
                ("SF_LANDMARK_ACCESS", self.landmark_access),
                ("SF_FAR_FACADE", self.far_facade),
                ("SF_SEABED", self.seabed),
                ("SF_COVE_SEDIMENT", self.cove_sediment),
                ("SF_PARK_MATERIALS", self.park_materials),
                ("SF_PARK_MARGINS", self.park_margins),
                ("SF_PARK_AERIAL_GROUND", self.park_aerial_ground),
                ("SF_PARK_UPPER_TRACK", self.park_upper_track),
                ("SF_PARK_UPPER_WEAR", self.park_upper_wear),
                ("SF_PARK_TURF_FIBRES", self.park_turf_fibres),
                // the facades track
                ("SF_FACADE_GLASS", self.facade_glass),
                ("SF_FAR_FACADES", self.far_facades),
                ("SF_FACADE_WEATHER", self.facade_weather),
                ("SF_CANYON_GLASS", self.canyon_glass),
                ("SF_FAR_RELIEF", self.far_relief),
                ("SF_FACADE_PATINA", self.facade_patina),
                ("SF_WINDOW_DEPTH", self.window_depth),
                // the street track
                ("SF_STREET_PBR", self.street_pbr),
                ("SF_STREET_WEAR", self.street & STREET_WEAR != 0),
                ("SF_STREET_GLARE", self.street & STREET_GLARE != 0),
                ("SF_STREET_AGGREGATE", self.street & STREET_AGGREGATE != 0),
                ("SF_PLAZA_SETTS", self.street & PLAZA_SETTS != 0),
                ("SF_WALK_RELIEF", self.street & WALK_RELIEF != 0),
                ("SF_MATTE_WHEEL_PATHS", self.street & MATTE_WHEEL_PATHS != 0),
                ("SF_AGED_AGGREGATE", self.street & AGED_AGGREGATE != 0),
                ("SF_ROAD_WEAR", self.street & ROAD_WEAR != 0),
                ("SF_PAVEMENT_AGE", self.street & PAVEMENT_AGE != 0),
                ("SF_STREETSCAPE_LOOK", self.street & STREETSCAPE_LOOK != 0),
                ("SF_STREETSCAPE_SEAMS", self.street & STREETSCAPE_LOOK != 0),
                ("SF_AGED_SIGNS", self.street & AGED_SIGNS != 0),
                ("SF_REAL_SWITCHBACKS", self.street & REAL_SWITCHBACKS != 0),
                ("SF_STRUCTURE_WEATHER", self.structure_weather),
                ("SF_CAR_SIGNALS", self.car_signals),
                // the light track
                ("SF_SUN_BOUNCE", self.sun_bounce),
                ("SF_AO_ALBEDO", self.ao_albedo),
                ("SF_SOFT_SHADOWS", self.soft_shadows),
                ("SF_SCREEN_GI", self.screen_gi),
                ("SF_OCCLUDER_LIGHT", self.occluder_light),
                // the reflect track
                ("SF_WET_SURFACES", self.wet_surfaces),
                ("SF_SCREEN_REFLECT", self.screen_reflect),
                ("SF_PROBE_SKY", self.probe_sky),
                ("SF_WET_RELIEF", self.wet_relief),
                ("SF_LAMP_STREAKS", self.lamp_streaks),
                // the camera track
                ("SF_CAMERA", self.camera),
                ("SF_CAM_RESOLVE", self.camera && self.camera_bits & crate::cine_post::CAM_BIT_RESOLVE != 0),
                // the vehicles track
                ("SF_CAR_MATERIALS", self.car_materials),
                ("SF_CAR_REFLECTIONS", self.car_reflections),
                ("SF_CAR_LAMPS", self.car_lamps),
                ("SF_CAR_WET", self.car_wet),
                ("SF_CAR_FINISH", self.car_finish),
                // the night track
                ("SF_NIGHT_PHOTOMETRY", self.night_photometry),
                ("SF_LAMP_BOUNCE", self.lamp_bounce),
                ("SF_URBAN_SKY", self.urban_sky),
                ("SF_OFFICE_FLOORS", self.office_floors),
                ("SF_ROOM_DEPTH", self.room_depth),
                ("SF_LAMP_UNITS", self.lamp_units),
                ("SF_LUMINAIRES", self.luminaires),
                ("SF_REAR_LAMPS", self.rear_lamps),
                ("SF_SIGNAL_SPILL", self.signal_spill),
                ("SF_LIT_ROOMS", self.lit_rooms),
                ("SF_WIRE_LIGHT", self.wire_light),
                ("SF_VOL_CLOUDS", self.volumetric_clouds),
                ("SF_WEATHER_FX", self.weather_fx),
                ("SF_AAA_BUILDINGS", self.aaa_buildings != 0),
                ("SF_AAA_BRDF", self.aaa_buildings & AAA_BRDF != 0),
                ("SF_AAA_CLOUD_REFL", self.aaa_buildings & AAA_CLOUD_REFL != 0),
                ("SF_AAA_BOUNCE", self.aaa_buildings & AAA_BOUNCE != 0),
                ("SF_AAA_AERIAL", self.aaa_buildings & AAA_AERIAL != 0),
                ("SF_AAA_DETAIL", self.aaa_buildings & AAA_DETAIL != 0),
                ("SF_PALM", self.nature & NATURE_PALM != 0),
                ("SF_AAA_SKYLINE_FIELD", self.aaa_buildings & AAA_SKYLINE_FIELD != 0),
                ("SF_AAA_SHADE_FILL", self.aaa_buildings & AAA_SHADE_FILL != 0),
                ("SF_AAA_NIGHT_INDIGO", self.aaa_buildings & AAA_NIGHT_INDIGO != 0),
                ("SF_AAA_LEAF_TINT", self.aaa_buildings & AAA_LEAF_TINT != 0),
                ("SF_AAA_LEAF_SKY_WRAP", self.aaa_buildings & AAA_LEAF_SKY_WRAP != 0),
                ("SF_AAA_LEAF_PALETTE", self.aaa_buildings & AAA_LEAF_PALETTE != 0),
                ("SF_UNIFIED_REFLECT", self.unified_reflect),
                ("SF_WINDOW_SUNLIGHT", self.window_sunlight || self.hybrid_rooms),
                ("SF_GLASS_RT", self.glass_rt),
                ("SF_HYBRID_ROOMS", self.hybrid_rooms),
                ("SF_RT_SHADOWS", self.rt_shadows),
                ("SF_TAA_POLISH", self.taa_polish),
                ("SF_TAAU", self.taau),
                ("SF_RCAS", self.rcas),
                ("SF_AUTO_EXP_V2", self.auto_exposure_v2),
                ("SF_DOF", self.dof),
                ("SF_MOTION_BLUR", self.motion_blur),
                ("SF_BLOOM_KARIS", self.bloom_karis),
                ("SF_MOTION_VECTORS", self.motion_vectors),
                ("SF_TSR", self.tsr),
                ("SF_DRS", self.drs),
                ("SF_FAR_CITY", self.far_city),
                ("SF_AIR_LENS", self.air_lens),
                ("SF_CINEMATIC_SHADERS", self.cinematic_shaders),
                ("SF_GAME_CINEMATIC", self.game_cinematic),
                ("SF_TRUE_DARK", self.true_dark),
                ("SF_NIGHT_LIGHT", self.night_light),
                ("SF_INTERIOR_VOLUMES", self.interior_volumes_active()),
                ("SF_LIQUID_PHYSICS", self.liquid_physics),
                ("SF_LIQUID_MICRO", self.liquid_physics && self.liquid_micro),
                ("SF_AERIAL_OCEAN", self.aerial_ocean),
                ("SF_PHOTOREAL", self.photoreal),
                ("SF_OPTICS_PBR", crate::optics_pbr::enabled()),
                ("SF_WET_OPTICS", crate::pbr_pipeline::wet_optics()),
                ("SF_STANDING_WATER", crate::pbr_pipeline::standing_water()),
                ("SF_STILL_WATER", crate::still_water::on()),
                ("SF_LIT_RAIN", crate::lit_rain::on()),
                ("SF_LONG_REFLECTIONS", crate::long_reflections::on()),
                ("SF_RAIN_BEADS", crate::rain_beads::on()),
                ("SF_PUDDLE_SHORE", crate::pbr_pipeline::puddle_shore()),
                ("SF_CLEAN_PUDDLES", crate::pbr_pipeline::clean_puddles()),
                ("SF_ONE_BRDF", crate::pbr_pipeline::one_brdf()),
                ("SF_SCAN_COLOUR", crate::pbr_pipeline::scan_colour()),
                ("SF_HEX_TILING", crate::pbr_pipeline::hex_tiling()),
                ("SF_DETAIL_LAYER", crate::pbr_pipeline::detail_layer()),
                ("SF_AGE_MODEL", crate::pbr_pipeline::age_model()),
                ("SF_TEXTURE_STREAM", crate::pbr_pipeline::texture_stream()),
                ("SF_FAR_SURFACE", crate::pbr_pipeline::far_surface()),
                ("SF_SURFACE_RELIEF", crate::pbr_pipeline::surface_relief()),
                ("SF_DECALS_BY_CAUSE", crate::pbr_pipeline::decals_by_cause()),
                ("SF_TRIM_SHEETS", crate::pbr_pipeline::trim_sheets()),
                ("SF_EDGE_ROUND", crate::pbr_pipeline::edge_round()),
                ("SF_ORGANIC_WARP", crate::pbr_pipeline::organic_warp()),
                ("SF_SMOOTH_UV", crate::pbr_pipeline::smooth_uv()),
                ("SF_TAG_MATERIALS", crate::pbr_pipeline::tag_materials()),
                ("SF_PHOTO_TONEMAP", self.photo_tonemap),
                ("SF_SOURCE_LIGHTING", self.source_lighting),
                ("SF_ENCLOSED_LIGHT", self.enclosed_light),
                ("SF_STATION_PATINA", self.station_patina),
                ("SF_GLOBAL_GI", self.global_gi),
                ("SF_HYBRID_REFLECT", self.hybrid_reflect),
                ("SF_RADIANCE_CACHE", self.radiance_cache),
                ("SF_RESTIR_DI", self.restir_di),
                ("SF_GLOBAL_PATINA", self.global_patina),
                ("SF_MS_GGX", self.ms_ggx),
                ("SF_BRUSHED_METAL", self.brushed_metal_active()),
                ("PBR_SPECULAR", self.pbr.has(crate::brdf::PbrFeatures::SPECULAR)),
                ("PBR_ANISOTROPY", self.pbr.has(crate::brdf::PbrFeatures::ANISOTROPY)),
                ("PBR_COAT", self.pbr.has(crate::brdf::PbrFeatures::COAT)),
                ("PBR_SHEEN", self.pbr.has(crate::brdf::PbrFeatures::SHEEN)),
                ("PBR_VOLUME", !self.pbr.has(crate::brdf::PbrFeatures::THIN_ONLY)),
                ("PBR_TRANSMISSION", self.pbr.has(crate::brdf::PbrFeatures::TRANSMISSION)),
                ("PBR_DISPERSION", self.pbr.has(crate::brdf::PbrFeatures::DISPERSION)),
                ("PBR_IRIDESCENCE", self.pbr.has(crate::brdf::PbrFeatures::IRIDESCENCE)),
                ("PBR_DIFFUSE_TRANSMISSION", self.pbr.has(crate::brdf::PbrFeatures::DIFFUSE_TRANSMISSION)),
                ("SF_SSAA", self.ssaa),
                ("SF_PROCEDURAL_AA", self.procedural_aa),
                ("SF_METALFX", self.metalfx),
                ("SF_Z_STABILIZE", self.z_stabilize),
            ]
            .iter()
            .map(|(name, on)| format!("const {name}: bool = {on};\n"))
            .collect::<String>(),
            penumbra_wgsl() + &occluder_wgsl() + &crate::brdf::wgsl() + "\n" + &sf_select(crate::geom_polish::wgsl()) + "\n" + &crate::micro_shadow::wgsl(self.micro_shadow) + &crate::room_glass::wgsl() + &crate::sky::lamp_units_wgsl_with(self.lamp_units), // (`--ms-ggx`) brdf.rs; (`--edge-round`/`--organic-warp`) geom_polish.rs; (`--micro-shadow`) micro_shadow.rs, nothing without it; (`--lamp-units`) the units' functions (LU_ON its compile flag)
            crate::agents::rear_lamp_look_wgsl() // (`--car-lamps`) the rear lamps' kind and field, read only behind SF_CAR_LAMPS
        )
    }
}

/// (`--soft-shadows`) the penumbra's constants (eo-look `penumbra`; read only
/// behind `SF_SOFT_SHADOWS`, declared in every set so the code compiles either way).
fn penumbra_wgsl() -> String {
    use eo_look::penumbra as p;
    let f = |v: f64| format!("{v:.8}");
    format!(
        "const PS_TAN_DIAMETER: f32 = {};\nconst PS_MAX_SPREAD_M: f32 = {};\nconst PS_MIN_CASTER_M: f32 = {};\nconst PS_MAX_RADIUS_TEXELS: f32 = {};\nconst PS_TENT_TEXELS: f32 = {};\nconst PS_MAX_PLANE_SLOPE: f32 = {};\nconst PS_SEARCH_TAPS: u32 = {}u;\nconst PS_FILTER_TAPS: u32 = {}u;\nconst PS_SUBPIXEL_PX: f32 = {};\n",
        f(p::tan_diameter()),
        f(p::MAX_SPREAD_M),
        f(p::MIN_CASTER_M),
        f(p::MAX_RADIUS_TEXELS),
        f(p::TENT_TEXELS),
        f(p::MAX_PLANE_SLOPE),
        p::SEARCH_TAPS,
        p::FILTER_TAPS,
        f(p::SUBPIXEL_PX)
    ) + &vogel_wgsl("PS_SEARCH_DISC", p::SEARCH_TAPS)
        + &vogel_wgsl("PS_FILTER_DISC", p::FILTER_TAPS)
}

/// (`--occluder-light`) the constants of the light of what hides the sky (eo-look
/// `occluder`; read only behind `SF_OCCLUDER_LIGHT`, declared in every set).
fn occluder_wgsl() -> String {
    use eo_look::occluder as o;
    let f = |v: f64| format!("{v:.8}");
    format!(
        "const OL_WALL_ALBEDO: vec3<f32> = vec3<f32>({}, {}, {});\nconst OL_GROUND_SKY_H_M: f32 = {};\nconst OL_SIDE_OPEN: f32 = {};\nconst OL_MIN_STREET_SKY: f32 = {};\nconst OL_MAX_STREET_SKY: f32 = {};\nconst OL_SKIP_SHARE: f32 = {};\nconst OL_DECK_ALBEDO: f32 = {};\nconst OL_LID_R0: f32 = {};\nconst OL_LID_R1: f32 = {};\nconst OL_AGENTS_OCCLUDER: f32 = {};\n",
        f(o::WALL_ALBEDO[0]),
        f(o::WALL_ALBEDO[1]),
        f(o::WALL_ALBEDO[2]),
        f(o::GROUND_SKY_H_M),
        f(o::SIDE_OPEN),
        f(o::MIN_STREET_SKY),
        f(o::MAX_STREET_SKY),
        f(o::SKIP_SHARE),
        f(o::DECK_ALBEDO),
        f(o::LID_R0),
        f(o::LID_R1),
        f(o::AGENTS_OCCLUDER)
    )
}

/// (`--soft-shadows`) a Vogel disc of `n` taps as a constant array (eo-look
/// `penumbra::vogel_disc`): the shader turns it with one rotation a pixel.
fn vogel_wgsl(name: &str, n: u32) -> String {
    let taps = eo_look::penumbra::vogel_disc(n).iter().map(|p| format!("vec2<f32>({:.8}, {:.8})", p[0], p[1])).collect::<Vec<_>>().join(", ");
    format!("const {name}: array<vec2<f32>, {n}> = array<vec2<f32>, {n}>({taps});\n")
}

/// The sun's light this frame. Enclosed under the street its shadow maps are off, and a sun
/// without shadows lights every face that no indoor volume claims, through the ground.
fn sun_of_frame(key: [f64; 3], enclosed: bool) -> [f64; 3] {
    if enclosed { [0.0; 3] } else { key }
}

#[cfg(test)]
mod sun_of_frame_tests {
    #[test]
    fn a_frame_without_sun_shadows_has_no_sun() {
        assert_eq!(super::sun_of_frame([2.6, 2.4, 2.1], true), [0.0; 3]);
        assert_eq!(super::sun_of_frame([2.6, 2.4, 2.1], false), [2.6, 2.4, 2.1]);
        // the frame that turns the shadows off is the one that gets no sun
        let (look, lib) = (include_str!("look.rs"), include_str!("lib.rs"));
        assert!(lib.contains("self.look.set_shadows_suppressed(ug.deep_enclosed || self.planet.is_some());"));
        assert!(look.contains("key: v4(sun_of_frame(f.key, self.sky.underground_frame().deep_enclosed), exposure),"));
    }
}

/// (`--night-photometry`) the look uniform's `fog.z`: the practicals' gain
/// at the frame's sun, 0 with the switch off (the uniform as before).
fn night_gain(on: bool, f: &LookFrame) -> f32 {
    if on { eo_sky::night_photometry::practical_gain(f.model.sun.altitude_deg) as f32 } else { 0.0 }
}

/// A shader file's natural-detail blocks for the features compiled in now: the
/// lines between `// sf:NAME+` and `// sf:end` are kept only with the bit NAME
/// (`FOLIAGE`, `LOD_FADE`, `TURF`, `PALM`, `HILLS`, `COVER`, `BARE`, `PALM_VARIETY`, `CROWN`, `FAR_PALMS`, `PROP_FAR`, `HILL_RELIEF`, `LEAF_SHADE`, `WET_FOLIAGE`, `LAWN_ALBEDO`, `LAWN_PATTERN`, `LAWN_TONE`, `LAWN_KEEP`: `NATURE_*`) in, those between `// sf:NAME-`
/// and `// sf:end` only without it, and the marker lines are dropped (`NAME|OTHER`:
/// either bit; `NAME&OTHER`: both; `!NAME`: without it; blocks do not nest). With every
/// bit out the text is the file as it was before the bits existed, so a shader
/// at the edge of what Apple's compiler takes (the props' cut-out) compiles as
/// before, and with a bit in it holds its code alone, not the code it replaces.
pub fn sf_select(src: &str) -> String {
    let mut selected = sf_select_full(src, true, true, true, true, false, WD_ALL, false, false);
    if crate::surface_optics::enhanced() && let Some(i) = selected.find("const OP_DETAIL: bool = false;") {
        selected.replace_range(i..i + "const OP_DETAIL: bool = false;".len(), "const OP_DETAIL: bool = true;");
    }
    if crate::surface_optics::enabled() && let Some(i) = selected.find("const OP_ON: bool = false;") {
        selected.replace_range(i..i + "const OP_ON: bool = false;".len(), "const OP_ON: bool = true;");
    }
    selected
}

fn sf_select_with(src: &str, weather_fx_floor: bool, aaa_buildings: bool) -> String {
    sf_select_full(src, weather_fx_floor, aaa_buildings, true, weather_fx_floor, false, if weather_fx_floor { WD_ALL } else { 0 }, false, false)
}

fn sf_select_full(
    src: &str,
    weather_fx_floor: bool,
    aaa_buildings: bool,
    park_aaa_mask: bool,
    interior_volumes: bool,
    tag_iv_for_props: bool,
    world_decals_mask: u32,
    virtual_textures: bool,
    vsm_page_first: bool,
) -> String {
    sf_select_receiver(src, weather_fx_floor, aaa_buildings, park_aaa_mask, interior_volumes,
        tag_iv_for_props, world_decals_mask, virtual_textures, vsm_page_first, CityReceiver::Other)
}

fn sf_select_receiver(
    src: &str,
    weather_fx_floor: bool,
    aaa_buildings: bool,
    park_aaa_mask: bool,
    interior_volumes: bool,
    tag_iv_for_props: bool,
    world_decals_mask: u32,
    virtual_textures: bool,
    vsm_page_first: bool,
    receiver: CityReceiver,
) -> String {
    let f = shader_features();
    // The page-first experiment only handles the two-level layout. Use
    // the same layout choice throughout this receiver specialization.
    let sun_clipmap = f.virtual_shadow_maps && crate::sun_rule::clipmap_on();
    let on = |name: &str, iv_on: bool| match name {
        "FOLIAGE" => f.nature & NATURE_FOLIAGE != 0,
        "LOD_FADE" => f.nature & NATURE_LOD_FADE != 0,
        "TURF" => f.nature & NATURE_TURF != 0,
        "PALM" => f.nature & NATURE_PALM != 0,
        "HILLS" => f.nature & NATURE_HILLS != 0,
        "COVER" => f.nature & NATURE_COVER != 0,
        "BARE" => f.nature & NATURE_BARE != 0,
        "PALM_VARIETY" => f.nature & NATURE_PALM_VARIETY != 0,
        "CROWN" => f.nature & NATURE_CROWN != 0,
        "FAR_PALMS" => f.nature & NATURE_FAR_PALMS != 0,
        "PROP_FAR" => f.nature & NATURE_PROP_FAR != 0,
        "HILL_RELIEF" => f.nature & NATURE_HILL_RELIEF != 0,
        "LEAF_SHADE" => f.nature & NATURE_LEAF_SHADE != 0,
        "WET_FOLIAGE" => f.nature & NATURE_WET_FOLIAGE != 0,
        "LAWN_ALBEDO" => f.nature & NATURE_LAWN_ALBEDO != 0,
        "LAWN_PATTERN" => f.nature & NATURE_LAWN_PATTERN != 0,
        "LAWN_TONE" => f.nature & NATURE_LAWN_TONE != 0,
        "LAWN_KEEP" => f.nature & NATURE_LAWN_KEEP != 0,
        "VOL_CLOUDS" => f.volumetric_clouds,
        "WEATHER_FX" => f.weather_fx,
        "WEATHER_FX_FLOOR" => f.weather_fx && weather_fx_floor,
        "NEUTRAL_SUN_KEY" => f.neutral_sun_key,
        "AAA_BUILDINGS" => f.aaa_buildings != 0 && aaa_buildings,
        "AAA_AERIAL" => (f.aaa_buildings & AAA_AERIAL) != 0,
        "AAA_DETAIL" => (f.aaa_buildings & AAA_DETAIL) != 0,
        // (`--road-wear`, `--pavement-age`) their code out of every pipeline without them: the shader as before
        "ROAD_WEAR" => f.street & ROAD_WEAR != 0,
        "PAVEMENT_AGE" => f.street & PAVEMENT_AGE != 0,
        "STREETSCAPE_LOOK" => (f.street & (STREETSCAPE_LOOK | REAL_SWITCHBACKS)) != 0 && weather_fx_floor,
        "STREETSCAPE_SEAMS" => f.street & STREETSCAPE_LOOK != 0 && weather_fx_floor,
        "STREETSCAPE_PROPS" => f.street & STREETSCAPE_LOOK != 0,
        "AGED_SIGNS" => f.street & AGED_SIGNS != 0,
        "STRUCTURE_WEATHER" => f.structure_weather && weather_fx_floor,
        // (`--pane-weather`) rain and condensation on window glass: the city's near pipelines only
        "PANE_WEATHER" => crate::pane_weather::on() && weather_fx_floor,
        "CAR_SIGNALS" => f.car_signals,
        // (`--car-glass-master`, CM5) the windows' glass by position and body type, with the cars' materials
        // (`--car-day-glass` too: a cabin's light needs what each pane passes)
        "CAR_GLASS" => f.car_materials && crate::agents::car_glass_panes(),
        // (`--car-day-glass`) the cabins' light through the glass, and a traced window's own mirror
        "CAR_DAY_GLASS" => f.car_materials && crate::agents::car_day_glass(),
        // (`--seated-light`) a seated person's light through the windows, in every module
        "SEATED_LIGHT" => crate::agents::seated_light(),
        // (`--car-lights`) the headlamps' beams from their records and the driver's switch (lamp_beams.rs)
        "CAR_BEAMS" => crate::lamp_beams::on(),
        // (`--car-surfaces`) the interior's and trim's grain from the surface library
        "CAR_SURFACES" => f.car_materials && crate::car_surfaces::car_surfaces(),
        // (`--car-fleet-finish`) which ordinary cars are metallic, by record and by car
        "CAR_FLEET_FINISH" => f.car_materials && crate::agents::car_fleet_finish(),
        // (`--bus-livery`) the city bus's paint schemes
        "BUS_LIVERY" => f.car_materials && crate::agents::bus_livery(),
        // (`--car-lamp-master`, CM6) the cars' lamps from their records: the shader as before without it
        "CAR_LAMP_MASTER" => crate::car_lamp_master::car_lamp_master(),
        // (`--car-wheel-master`, CM7) the wheels from their records and the tyres' maps, in the
        // modules with `--car-materials` (their maps bound, agents.rs): the shader as before without it
        "CAR_WHEEL_MASTER" => f.car_materials && crate::car_wheel_master::car_wheel_master(),
        // (`--car-lamp-master` with `--car-materials`) the bodies' lit lens areas, group 2 binding 17
        "CAR_LAMP_AREAS" => f.car_materials && crate::car_lamp_master::car_lamp_master(),
        // (`--car-lamp-master` with CM3's car state compiled, `--car-wear`) the covers' build year and haze from it
        "CAR_LAMP_AGE" => crate::car_lamp_master::car_lamp_master() && crate::car_lamp_master::wear_state_compiled(),
        // (the CC0 set A uses, cc0.rs `SET_A_*`) each use's code out of every pipeline without it
        "ROOF_BITUMEN" => crate::cc0::set_a_uses() & crate::cc0::SET_A_ROOF_BITUMEN != 0,
        "STUCCO_WEAR" => crate::cc0::set_a_uses() & crate::cc0::SET_A_STUCCO_WEAR != 0,
        "ASPHALT_CRACKS" => crate::cc0::set_a_uses() & crate::cc0::SET_A_ASPHALT_CRACKS != 0,
        // (street_render.rs) the street render fixes, each out of every pipeline with its `--no-` switch
        "STREET_ASPHALT_4K" | "STREET_ASPHALT_DETAIL" | "VT_PAVING_FEEDBACK" | "STREET_SHARP" | "STREET_BANK_PBR" | "STREET_SCAN_CRACKS" => crate::street_render::shader_feature(name).unwrap_or(false),
        "LEAF_LITTER" => crate::cc0::set_a_uses() & crate::cc0::SET_A_LEAF_LITTER != 0,
        "TRAIL_GROUND" => crate::cc0::set_a_uses() & crate::cc0::SET_A_TRAIL_GROUND != 0,
        // (the scan is loaded, by either of its uses)
        "ROOM_PLASTER" => crate::cc0::set_a_uses() & (crate::cc0::SET_A_ROOM_PLASTER | crate::cc0::SET_A_SMOOTH_TRIM) != 0,
        // (`--npc-hero`) the hero's claim on the crowd's cull and its portrait focus
        "NPC_HERO" => f.npc_hero,
        "PORTRAIT_DOF" => f.portrait_dof && f.camera,
        // (`--supermarket`, `--interior-pbr`) the market's code in the city's pipelines only (not the
        // far layer's, the props' or the agents'), and in the traced scene's: the shaders as before without it
        "SUPERMARKET" => f.supermarket && weather_fx_floor,
        "UV0_MAPS" => (f.supermarket || f.park_aaa || f.uv0_maps) && weather_fx_floor,
        "PARK_AAA" => f.park_aaa && weather_fx_floor && park_aaa_mask,
        "PALACE_LAGOON" => weather_fx_floor && eo_landmarks::palace::cinematic(),
        "PALACE_GARDEN" => eo_landmarks::palace::garden(),
        "INTERIOR_PBR" => f.interior_pbr && f.supermarket && weather_fx_floor,
        // (`--house-cycles-pbr`) Cycles-grade interior clearcoat, sheen, uv4k AO/AA (city near
        // pipelines only) & indoor mirror/glazed RT reflections (`HOUSE_CYCLES_PBR_ALL`).
        "HOUSE_CYCLES_PBR" => f.house_cycles_pbr && weather_fx_floor,
        "HOUSE_CYCLES_PBR_ALL" => f.house_cycles_pbr,
        // (`--garage-lights`) parking garage luminaires & enclosure
        "GARAGE_LIGHTS" => f.garage_lights,
        // (`--ref-lookdev`) city-only real-world reference lookdev extensions (stripped from agents/props/hlod)
        "REF_LOOKDEV_CITY" => crate::garage_lights::ref_lookdev() && weather_fx_floor,
        // (`--rt-refine`) the traced light's refinements (rt_*.wgsl)
        "RT_REFINE" => f.rt_refine,
        "TRANSPORT_FAST" => crate::transport::fast(),
        // (`--unified-reflect`) unified reflector tag + shared reflection resolver
        // `UNIFIED_REFLECT`: city near/blend pipelines; `UNIFIED_REFLECT_ALL`: water, hlod, agents, RT
        "UNIFIED_REFLECT" => (f.unified_reflect || f.glass_rt) && weather_fx_floor,
        "UNIFIED_REFLECT_ALL" => f.unified_reflect || f.glass_rt,
        // (`--window-sunlight`) real sunlight beam inside 3D windows + pure dielectric glass
        "WINDOW_SUNLIGHT" => (f.window_sunlight || f.glass_rt || f.hybrid_rooms) && weather_fx_floor,
        // (`--glass-rt`) true 3D hardware ray-traced glass reflections
        "GLASS_RT" => f.glass_rt && weather_fx_floor,
        "GLASS_RT_ALL" => f.glass_rt,
        // (`--hybrid-rooms`) Stage 2 Hybrid Interiors (city near/blend pipelines only)
        "HYBRID_ROOMS" => f.hybrid_rooms && weather_fx_floor,
        // (`--window-habits`) their lamps, coverings and televisions (window_habits.wgsl)
        "WINDOW_HABITS" => crate::window_habits::on(),
        "COVERING_RELIEF" => crate::window_habits::relief_on(),
        "COATED_ALUMINIUM" => crate::finish::coated_on(),
        "EVEN_SLATS" => crate::room_pixels::even_slats(),
        // (`--whole-panes`) the shared pane model without the joints it guesses
        "WHOLE_PANES" => f.pane_grid && crate::whole_panes::on(),
        // (`--rt-shadows`) Primary hardware RT sun shadows (GSlot::K export in city near pipelines; full pass in rt_shadow/rt_composite)
        "RT_SHADOWS" => f.rt_shadows && (weather_fx_floor || receiver == CityReceiver::RegionalLawn),
        "RT_SHADOWS_ALL" => f.rt_shadows,
        "RT_LEAF_SHADOWS" => f.rt_shadows && f.rt_leaf_shadows,
        "FOLIAGE_VEL" => f.foliage_velocity,
        // (`--shade-fix`) the traced sun shadow only darkens (rt_composite.wgsl; shade_fix.rs)
        "SHADE_FIX" => crate::shade_fix::enabled(),
        "FAR_SHADE_BY_RAY" => crate::far_shade_by_ray::on(),
        "SUN_ONE_ANSWER" => crate::sun_rule::one_answer_on(),
        "SUN_CLIPMAP" => sun_clipmap,
        "RAYS_LEAVE_STAND_INS" => crate::rays_leave_stand_ins::on(),
        // (`--turf-sward`) the lawn sward's material, with the turf (`--no-turf` drops it as it drops the blades)
        "TURF_SWARD" => f.turf_sward && f.nature & NATURE_TURF != 0,
        // (`--lawn-mix`, `--lawn-kinds`, `--lawn-photoreal`) warm SF lawn palette/mix, blade botanical kinds, and photoreal turf
        "LAWN_MIX" => crate::lawn_blades::sward::lawn_mix_enabled() && f.nature & NATURE_TURF != 0,
        "LAWN_KINDS" => crate::lawn_blades::sward::lawn_kinds_enabled() && f.nature & NATURE_TURF != 0,
        "LAWN_PHOTOREAL" => crate::lawn_blades::sward::lawn_photoreal_enabled() && f.nature & NATURE_TURF != 0,
        // (`--foliage-photoreal`) multi-bounce foliage translucency and cuticle sheen
        "FOLIAGE_PHOTOREAL" => crate::props_lib2::foliage_photoreal_enabled(),
        // (`--natural-ground`) the terrain's hook: the city's pipelines and the far layer only (the
        // props', agents' and hlod pipelines never draw the terrain: their shaders as before)
        "NATURAL_GROUND" => f.natural_ground && weather_fx_floor,
        // Only terrain draws keep the field here. Blade passes select their own blocks.
        "NATURAL_GRASS" => f.natural_grass && aaa_buildings,
        "CLUMP_SWARD" => f.clump_sward && f.nature & NATURE_TURF != 0 && aaa_buildings,
        // Pillar 5 camera & post-processing polish (opt-in; compiled out when off so `medium` stays bit-identical).
        // `TAA_POLISH` and `TAAU` stay out of `props_city_base_source()` (`prop-opaque`/`prop-cutout`),
        // `agents`, and `hlod-draw` (`weather_fx_floor == false`), keeping those shaders well under
        // Apple AGX's Metal compiler IR limit while remaining active in near city (`draw.wgsl`,
        // `street_pbr.wgsl`) and all post/wire/resolve/velocity passes (`sf_select` -> `true`).
        "TAA_POLISH" => f.taa_polish && weather_fx_floor,
        "TAAU" => f.taau && weather_fx_floor,
        "TAAU_ALL" => f.taau,
        "TSR" => f.tsr,
        "DRS" => f.drs,
        "SSAA" => f.ssaa,
        "PROCEDURAL_AA" => f.procedural_aa && weather_fx_floor,
        "PROCEDURAL_AA_ALL" => f.procedural_aa,
        "METALFX" => f.metalfx,
        "MIP_BIAS" => f.taau || f.tsr || f.metalfx,
        "RCAS" => f.rcas,
        "AUTO_EXP_V2" => f.auto_exposure_v2,
        "DOF" => f.dof,
        "MOTION_BLUR" => f.motion_blur,
        "BLOOM_KARIS" => f.bloom_karis,
        "MOTION_VECTORS" => f.motion_vectors && weather_fx_floor,
        // (`--subway-art`) the station's baked light: the city's near pipelines only (the far
        // layer, props and agents never draw the station: their shaders as before)
        "STATION" => f.station && weather_fx_floor,
        // (`--subway`) the running escalators' steps: the city's near pipelines only, as the station's
        "ESCALATORS" => f.escalators && weather_fx_floor,
        // a lift car's finishes: the city's near pipelines only, as the escalators'
        "LIFT_CAR" => f.lift_car && weather_fx_floor,
        // (`--far-city`) the far layer's canyons and lit storeys (hlod_draw.wgsl; the one key-light hook in look_light.wgsl)
        "FAR_CITY" => f.far_city,
        // (`--indoor-finish`) no weather, street dirt or stone trim in a room: the city's near pipelines only
        "INDOOR_FINISH" => crate::indoor_finish::wanted() && weather_fx_floor,
        // (`--frontage-walk-tone`) the walk's tone on slabs without a kerb line: the city's near pipelines only
        "FRONTAGE_WALK_TONE" => crate::frontage_walk_tone::wanted() && weather_fx_floor,
        // (`--plain-front-paths`) a house's path on the sidewalk's scan is no garage's floor: the city's near pipelines only
        "POURED_PATHS" => crate::front_yard::poured() && weather_fx_floor,
        "LIGHT_BALANCE" => f.light_balance,
        // (`--canopy-light`) the crowns over the ground at the occlusion pass's stores (canopy.rs)
        "CANOPY_LIGHT" => f.canopy_light,
        // (`--bounce-color`) the sun bounce's albedo layer (far_shadow.rs, surfaces_ao_sun.wgsl, the casters' shaders)
        "BOUNCE_COLOR" => f.bounce_color && f.sun_bounce,
        "GAME_CINEMATIC" => f.game_cinematic,
        // (`--palm-leaf-light`) the corridor's date palm leaflets lit as a measured leaf (draw.wgsl)
        "PALM_LEAF_LIGHT" => f.palm_leaf_light,
        "AIR_LENS" => f.air_lens,
        "ANAMORPHIC" => f.anamorphic,
        "ANAMORPHIC_FLARE" => f.anamorphic && f.camera_bits & crate::cine_post::CAM_BIT_FLARE != 0,
        // (`--lens-streaks`) the lens's long line through each lamp in place of its short spikes
        "LENS_STREAKS" => f.anamorphic && f.camera_bits & crate::cine_post::CAM_BIT_FLARE != 0 && crate::lens_streaks::on(),
        "CINEMATIC_REFLECTIONS" => f.cinematic_reflections,
        // (`--far-haze`) the skyline aerial's day pull-back toward the sun only (sky_resolve.wgsl)
        "FAR_HAZE" => f.far_haze,
        // (`--far-filter`) far glass filtered by its pixel footprint (far_box.wgsl, hlod_draw.wgsl)
        "FAR_FILTER" => f.far_filter,
        // (`--pane-grid`) every glass path on one pane model (look_common.wgsl `glass_pane_slope`)
        "PANE_GRID" => f.pane_grid,
        // (`--night-light`) the lamps' pools, glare and low beams: their code out of every pipeline without it
        "NIGHT_LIGHT" => f.night_light,
        // (`--window-glass`) the windows' glass, rooms and night light: `WINDOW_GLASS` the city's
        // near pipelines (not the props', agents' or far layer's), `WINDOW_GLASS_ALL` the traced passes
        "WINDOW_GLASS" => f.window_glass && weather_fx_floor,
        "WINDOW_GLASS_ALL" => f.window_glass,
        // (`--traced-windows`) the windows the traced glass reflection meets (rt_reflect.wgsl)
        "TRACED_WINDOWS" => f.traced_windows,
        // a pane's normal with three more bits (look_common.wgsl `lk_pane_pack`), in every shader that writes or traces glass
        "PANE_BITS" => f.glass_detail,
        "GLASS_DETAIL" => f.glass_detail && f.rt_shadows && f.rt_leaf_shadows, // rt_scene.wgsl, rt_reflect.wgsl
        "PANE_PAST_STAND_INS" => f.glass_detail && f.rt_shadows && f.rt_leaf_shadows && crate::pane_mirror::past_stand_ins(), // rt_scene.wgsl
        "ADAPTIVE_GLASS" => f.adaptive_glass,
        // (`--glass-reproject`, opt-in, with `--glass-rt`) the glass's history read where its reflection was (sky_resolve.wgsl)
        "GLASS_REPROJECT" => f.glass_reproject,
        // (`--rt-contact`) the contact-true primary RT sun shadow's refinements (rt_shadow.wgsl)
        "RT_CONTACT" => f.rt_contact,
        "RT_MAP_HOLD" => f.rt_shadows && f.rt_map_hold,
        // (`--interior-volumes`) multi-volume interior lighting: `INTERIOR_VOLUMES` in city near/blend/probe
        // and agent pipelines (excluded from props and far layer), `INTERIOR_VOLUMES_AGENTS` in `agents_draw.wgsl`
        // (matching `agents_city_source`, which clears `station`/`supermarket`/`interior_pbr`), and
        // `INTERIOR_VOLUMES_ALL` in compute & RT passes.
        "INTERIOR_VOLUMES" => f.interior_volumes_active() && iv_on,
        "INTERIOR_VOLUMES_AGENTS" => f.interior_volumes,
        "INTERIOR_VOLUMES_ALL" => f.interior_volumes_active(),
        "ROOM_DIFFUSE" => f.interior_volumes_active() && crate::bounce_by_ray::room_diffuse(),
        "AGX" => crate::agx::enabled(),
        "STABLE_EDGES" => crate::temporal_stability::edges(),
        "MOTION_COVERAGE" => crate::temporal_stability::motion_coverage(),
        "NEUTRAL_AGX" => crate::natural_sky::neutral_agx(),
        "EDGE_COVERAGE" => crate::temporal_stability::coverage(),
        "STABLE_INDIRECT" => f.interior_volumes_active() && crate::temporal_stability::indirect(),
        "ROOM_AIR" => crate::room_air::built(),
        "ROOM_AGX" => crate::cine_post::room_agx(f),
        "INTERIOR_DAYLIGHT" => f.interior_volumes_active() && crate::sun_rule::interior_daylight(),
        // (`--path-trace`, `--realtime-pt`) real-time path tracing passes
        "PATH_TRACE" => f.path_trace,
        "PT_RESTIR_DI" => f.pt_restir_di,
        "SHARC" => f.sharc,
        "RESTIR_GI" => f.restir_gi,
        "PT_SPECULAR" => f.pt_specular,
        "PT_REFERENCE" => f.pt_reference,
        // (`--liquid-physics` / `--no-liquid-physics`) unified 2D liquid SWE physics + phase memory.
        // `LIQUID_PHYSICS` stays out of `agent-opaque`, `prop-opaque`, `prop-cutout`, and `hlod-draw`
        // (`weather_fx_floor == false`), keeping them well below Apple AGX IR limits.
        "LIQUID_PHYSICS" => f.liquid_physics && weather_fx_floor,
        "LIQUID_PHYSICS_ALL" => f.liquid_physics,
        "LIQUID_MICRO" => f.liquid_physics && f.liquid_micro && weather_fx_floor,
        // (`--aerial-ocean` / `--no-aerial-ocean`) multi-weather aerial & coastal ocean cinematography.
        "AERIAL_OCEAN" => f.aerial_ocean && weather_fx_floor,
        "AERIAL_OCEAN_ALL" => f.aerial_ocean,
        "WATER_PROFILES" => (f.water_profiles || f.water_waves) && weather_fx_floor,
        "CLEAR_WATER" => f.clear_water,
        "WATER_WAVES" => f.water_waves && weather_fx_floor,
        "WAVE_OPTICS" => f.wave_optics,
        "LAKE_GUSTS" => f.wave_optics && f.lake_gusts,
        "LAKE_REFLECTIONS" => f.clear_water || f.water_waves,
        // (`--photoreal`) unified photorealism lookdev pass (`PHOTOREAL`: all `sf_select` shaders;
        // `PHOTOREAL_CITY`: city near/blend/post/AO only, stripped from props/agents base/far hlod for Metal IR headroom)
        "ENCLOSED_LIGHT" => f.enclosed_light,
        "SOURCE_LIGHTING" => f.source_lighting,
        "RT_INTERIOR_EMITTERS" => f.rt_interior_emitters_active() && weather_fx_floor,
        "LAMP_OWNERSHIP" => f.lamp_ownership_active(),
        "FAR_LAMP_PHOTOMETRY" => f.far_lamp_photometry_active(),
        "POOL_RETURN" => f.pool_return_active(),
        "CLUSTER_FIT" => f.cluster_fit_active(),
        // (`--shop-luminance`, `--lit-windows`) rooms.wgsl writes the first as `HYBRID_ROOMS&SHOP_LUMINANCE`
        "SHOP_LUMINANCE" => f.shop_luminance,
        "LIT_WINDOWS" => f.lit_windows,
        "VISIBLE_BOUNCE" => f.visible_bounce,
        "SKY_TRANSPORT" => f.sky_transport,
        "SHADOW_GRAIN" => f.shadow_grain,
        "GI_VISIBILITY" => f.gi_visibility,
        // (`--contact-visibility`) the traced near field as a visibility, the lesser of it and the gather's kept (rt_contact.wgsl)
        "CONTACT_VISIBILITY" => f.contact_visibility,
        // (`--night-sky`) the clear night sky from its sources (night_sky.wgsl)
        "NIGHT_SKY" => f.night_sky,
        "CACHE_PRECISION" => f.cache_precision && f.radiance_cache,
        "CACHE_VISIBILITY" => f.cache_visibility && f.radiance_cache,
        "BORE_PROBE" => f.bore_probe,
        "STABLE_SHADOWS" => f.stable_shadows,
        "VIRTUAL_SHADOW_MAPS" => f.virtual_shadow_maps,
        "VSM_PAGE_FIRST" => f.virtual_shadow_maps && vsm_page_first && !sun_clipmap && !f.vsm_compact_receivers,
        "VSM_COMPACT_RECEIVERS" => f.virtual_shadow_maps && f.vsm_compact_receivers,
        "DAYLIGHT_HIGHLIGHTS" => f.daylight_highlights,
        "SHADE_TONE" => f.shade_tone,
        "TREE_TONE" => f.tree_tone,
        "SURFACE_LIGHTING" => f.surface_lighting,
        "TRACE_CUTOUTS" => f.trace_authored && f.park_aaa,
        "PBR_SPECULAR_AA" => f.pbr.has(crate::brdf::PbrFeatures::SPECULAR_AA),
        "PBR_SUBSURFACE" => f.pbr.has(crate::brdf::PbrFeatures::SUBSURFACE),
        "PBR_LIGHTING" => f.pbr.has(crate::brdf::PbrFeatures::LIGHTING),
        "PBR_MAPS" => f.pbr.has(crate::brdf::PbrFeatures::MAPS),
        "PBR_MATERIALS" => f.pbr.materials(),
        "ROUGH_DIFFUSE" => f.pbr.has(crate::brdf::PbrFeatures::ROUGH_DIFFUSE),
        "PHYSICAL_MATERIALS" => f.physical_materials,
        "BRUSHED_METAL" => f.brushed_metal_active(),
        "ANISOTROPIC_LIGHT" => f.brushed_metal_active() || f.pbr.materials(),
        "STABLE_REFLECTIONS" => f.physical_materials && f.stable_reflections,
        "CONTINUOUS_SURFACES" => f.continuous_surfaces,
        "PLANET_ROOF_LAPS" => f.planet_roof_laps,
        "CLADDING_FINISH" => f.cladding_finish,
        "SKIP_CLADDING_FLOOD" => f.skip_cladding_flood,
        "PHOTOREAL" => f.photoreal,
        "PHOTOREAL_CITY" => f.photoreal && weather_fx_floor,
        // (`--optics-pbr`) roughness-first PBR, reflection purity, contact grounding & 4K micro-detail:
        // `OPTICS_PBR` active in near city/street/blend/post/AO (stripped from props/agents/hlod for
        // Apple Metal IR headroom); `OPTICS_PBR_ALL` for dedicated AO and post passes.
        "OPTICS_PBR" => crate::optics_pbr::enabled() && weather_fx_floor,
        "OPTICS_PBR_ALL" => crate::optics_pbr::enabled(),
        "ONE_BRDF" => crate::pbr_pipeline::one_brdf() && weather_fx_floor,
        "ONE_BRDF_ALL" => crate::pbr_pipeline::one_brdf(),
        "SCAN_COLOUR" => crate::pbr_pipeline::scan_colour() && weather_fx_floor,
        "HEX_TILING" => crate::pbr_pipeline::hex_tiling() && weather_fx_floor,
        "DETAIL_LAYER" => crate::pbr_pipeline::detail_layer() && weather_fx_floor,
        "KIT_WALL_DATUM" => crate::pbr_pipeline::kit_wall_datum() && weather_fx_floor,
        "AGE_MODEL" => crate::pbr_pipeline::age_model() && weather_fx_floor,
        "TEXTURE_STREAM" => crate::pbr_pipeline::texture_stream() && weather_fx_floor,
        "TEXTURE_STREAM_ALL" => crate::pbr_pipeline::texture_stream(),
        "VIRTUAL_TEXTURES" => virtual_textures,
        // Agent frames always use the analytic sky. Their film depth pass
        // keeps ordinary material lookups even when the instance table
        // replaces the zeroed probe buffer with the city's page table.
        "VT_PROBE_STAND_IN" => matches!(receiver, CityReceiver::Agents { .. }) || (virtual_textures && !aaa_buildings),
        "SHARED_CITY_VT" => crate::virtual_texture::shared_city(),
        "FAR_SURFACE" => crate::pbr_pipeline::far_surface(),
        "MATERIAL_PARALLAX" => crate::pbr_pipeline::material_parallax(),
        "SURFACE_RELIEF" => crate::pbr_pipeline::surface_relief() && weather_fx_floor,
        "DECALS_BY_CAUSE" => crate::pbr_pipeline::decals_by_cause() && weather_fx_floor,
        "TRIM_SHEETS" => crate::pbr_pipeline::trim_sheets() && weather_fx_floor,
        // (`--probe-handover`) only where the blend by gloss after the probe is compiled out
        "PROBE_HANDOVER" => crate::probe_handover::wanted() && (f.unified_reflect || f.glass_rt) && weather_fx_floor,
        // (`--own-detail`) no made-up weave, glaze or pores over a material's own normal map
        "OWN_DETAIL" => crate::own_detail::wanted(),
        "BULB_LIGHT" => crate::bulb_light::built(),
        // (`--trim-on-masonry`) stone trim off painted stucco: the city's near pipelines only
        "TRIM_ON_MASONRY" => crate::trim_on_masonry::wanted() && weather_fx_floor,
        // (`--one-foot-dirt`, `--runs-from-sills`) the walls' foot and their runs: the city's near pipelines only
        "ONE_FOOT_DIRT" => crate::foot_dirt::wanted() && weather_fx_floor,
        "PLAIN_STUCCO" => crate::plain_stucco::wanted(),
        "FOOT_ON_GROUND" => crate::foot_dirt::wanted() && crate::drawn_ground::drawn() && weather_fx_floor,
        "RUNS_FROM_SILLS" => crate::sill_runs::wanted() && weather_fx_floor,
        "PCG_OPENING_TRIM" => f.pcg_opening_trim && crate::pbr_pipeline::trim_sheets() && weather_fx_floor,
        "EDGE_ROUND" => crate::pbr_pipeline::edge_round() && weather_fx_floor,
        "EDGE_ROUND_ALL" => crate::pbr_pipeline::edge_round(),
        "ORGANIC_WARP" => crate::pbr_pipeline::organic_warp() && weather_fx_floor,
        "ORGANIC_WARP_ALL" => crate::pbr_pipeline::organic_warp(),
        "SMOOTH_UV" => (crate::pbr_pipeline::smooth_uv() || crate::pbr_pipeline::tag_materials()) && weather_fx_floor,
        "SMOOTH_UV_ALL" => crate::pbr_pipeline::smooth_uv() || crate::pbr_pipeline::tag_materials(),
        "TAG_MATERIALS" => crate::pbr_pipeline::tag_materials() && weather_fx_floor,
        "TAG_MATERIALS_ALL" => crate::pbr_pipeline::tag_materials(),
        "PHOTO_TONEMAP" => f.photo_tonemap,
        "HYPER_TONEMAP" => f.hyper_tonemap,
        "HYPER_DAYLIGHT_SHOULDER" => f.daylight_shoulder_active(),
        "HYPER_SHADE_EXPOSURE" => f.hyper_tonemap && f.camera_bits & crate::cine_post::CAM_BIT_SHADE_EXPOSURE != 0,
        "SCENE_TONEMAP" => f.scene_tonemap,
        "STATION_PATINA" => f.station_patina && weather_fx_floor,
        "STATION_PATINA_ALL" => f.station_patina,
        // (`--global-gi`, `--hybrid-reflect`, `--radiance-cache`, `--global-patina`)
        // Unified engine-wide global lighting & patina directives. `GLOBAL_PATINA` strips from
        // props/agents/far (`weather_fx_floor == false`) like `STATION_PATINA` to protect Metal IR headroom.
        "GLOBAL_GI" => f.global_gi,
        "HYBRID_REFLECT" => f.hybrid_reflect,
        "RADIANCE_CACHE" => f.radiance_cache,
        "RESTIR_DI" => f.restir_di,
        "UNDERWATER_GI_ATTEN" => f.underwater_gi_atten,
        "DYNAMIC_LIGHTING" => f.dynamic_lighting && f.radiance_cache,
        "REFLECTION_BOUNCE" => crate::rt_scene::reflection_bounce(f),
        "LIGHT_FIELD" => f.light_field && f.rt_gi && f.radiance_cache,
        "LF_PHASE_CORRECT" => matches!(receiver, CityReceiver::Agents { forward_phase: true }) || f.lf_phase_correct_active(),
        "GLOBAL_PATINA" => f.global_patina && weather_fx_floor,
        "GLOBAL_PATINA_ALL" => f.global_patina,
        // (`--ground-contact-blend`) the scanned rock's ground-contact band (ground_contact.rs)
        "GROUND_CONTACT" => f.ground_contact_blend,
        // (`--micro-shadow`) the scanned surfaces' occlusion over the key light: the city's near
        // pipelines only, where every surface that reads a scan's occlusion is drawn (the props',
        // agents' and far layer's shaders as before, with the switch or without)
        "MICRO_SHADOW" => f.micro_shadow && weather_fx_floor,
        // (`--world-decals`, `--no-world-decals`) Class-specialized Y-banded world PBR weathering decals:
        // 100% stripped when `--no-world-decals` is active and out of `CITY_STREET`,
        // `draw-blend`, `draw-probe`, `draw-wire`, `hlod-draw`, `props`, and `agents`.
        "WORLD_DECALS_STATION" => crate::cc0_decals::world_decals_enabled() && weather_fx_floor && (world_decals_mask & WD_STATION) != 0 && f.station,
        "WORLD_DECALS_PLAZA" => crate::cc0_decals::world_decals_enabled() && weather_fx_floor && (world_decals_mask & WD_PLAZA) != 0,
        "WORLD_DECALS_LANDMARK" => crate::cc0_decals::world_decals_enabled() && weather_fx_floor && (world_decals_mask & WD_LANDMARK) != 0,
        // (`--car-paint-master`, CM4) the cars' layered paint, agents_draw's half (agents_car_paint.rs)
        "CAR_PAINT_DRAW" => crate::agents::car_paint::draw_selected(&f),
        _ => false,
    };
    // `A|B`: either bit in (code two features share); `A&B`: both (code that joins them);
    // `!A`: the bit out (`A&!B`: code of A's that B replaces).
    let any_on = |names: &str, iv_on: bool| {
        names.split('|').any(|n| {
            n.split('&').all(|t| t.strip_prefix('!').map_or_else(|| on(t, iv_on), |u| !on(u, iv_on)))
        })
    };
    let tag_iv = tag_iv_for_props && f.interior_volumes_active();
    let mut out = String::with_capacity(src.len());
    let mut keep = true;
    let mut keep_no_iv = true;
    let mut in_iv_drop = false;
    for line in src.split_inclusive('\n') {
        if let Some(rest) = line.trim().strip_prefix("// sf:") {
            if rest == "end" {
                keep = true;
                keep_no_iv = true;
                continue;
            }
            if let Some(names) = rest.strip_suffix('+') {
                keep = any_on(names, interior_volumes);
                keep_no_iv = if tag_iv { any_on(names, false) } else { keep };
                continue;
            }
            if let Some(names) = rest.strip_suffix('-') {
                keep = !any_on(names, interior_volumes);
                keep_no_iv = if tag_iv { !any_on(names, false) } else { keep };
                continue;
            }
        }
        if tag_iv {
            if keep && !keep_no_iv {
                if !in_iv_drop {
                    out.push_str("// iv:drop+\n");
                    in_iv_drop = true;
                }
                out.push_str(line);
            } else {
                if in_iv_drop {
                    out.push_str("// iv:end\n");
                    in_iv_drop = false;
                }
                if keep {
                    out.push_str(line);
                } else if keep_no_iv {
                    out.push_str("// iv:alt:");
                    out.push_str(line);
                }
            }
        } else if keep {
            out.push_str(line);
        }
    }
    if in_iv_drop {
        out.push_str("// iv:end\n");
    }
    // (`--car-lights`) the one beam and its numbers where the shader asks for them
    let out = crate::lamp_beams::splice(out);
    // (`--drawn-ground-plane`) the text as it was without it
    crate::drawn_ground::readers(out.into()).into_owned()
}

static SHADER_FEATURES: std::sync::RwLock<ShaderFeatures> = std::sync::RwLock::new(ShaderFeatures::ALL);

/// Chooses the features compiled into every pipeline made after this call
/// (eo-app, before it makes the renderer). Not set: `ShaderFeatures::ALL`.
pub fn set_shader_features(f: ShaderFeatures) {
    // (`--true-lamp-colour`) the lamps', shops' and lamp units' colours are made
    // after this call (shader constants, uniforms, the shop lights' records).
    eo_sky::lights::set_true_source_colour(f.true_lamp_colour_active());
    *SHADER_FEATURES.write().unwrap_or_else(|e| e.into_inner()) = f;
}

thread_local! {
    static SCOPED_SHADER_FEATURES: std::cell::Cell<Option<ShaderFeatures>> = const { std::cell::Cell::new(None) };
}

/// The features compiled into the pipelines made now (on this thread: a
/// `with_shader_features` scope's, else the process's).
pub fn shader_features() -> ShaderFeatures {
    SCOPED_SHADER_FEATURES.with(|s| s.get()).unwrap_or_else(|| *SHADER_FEATURES.read().unwrap_or_else(|e| e.into_inner()))
}

/// Runs `body` with `f` compiled into every pipeline and shader source this
/// thread makes meanwhile (tests: two renderers of different sets in one
/// process, without touching the process's set).
pub fn with_shader_features<R>(f: ShaderFeatures, body: impl FnOnce() -> R) -> R {
    let old = SCOPED_SHADER_FEATURES.with(|s| s.replace(Some(f)));
    struct Restore(Option<ShaderFeatures>);
    impl Drop for Restore {
        fn drop(&mut self) {
            SCOPED_SHADER_FEATURES.with(|s| s.set(self.0));
        }
    }
    let _restore = Restore(old);
    body()
}

/// Process override for Mission Dolores Park hyper-real optics (`--dolores-optics` /
/// `--no-dolores-optics`): -1 = read CLI args (ON with `--play` or `--play-look` unless
/// `--no-dolores-optics` follows; OFF on plain `medium` runs and unit tests), 0 = off, 1 = on.
static DOLORES_OPTICS_OVERRIDE: std::sync::atomic::AtomicI8 = std::sync::atomic::AtomicI8::new(-1);

thread_local! {
    static SCOPED_DOLORES_OPTICS: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// Evaluates `--dolores-optics` / `--no-dolores-optics` against CLI arguments:
/// enabled automatically under `--play` / `--play-look` unless disabled afterward,
/// and strictly off on default `medium` runs.
pub fn dolores_optics_in_args(args: &[String]) -> bool {
    let mut on = false;
    for a in args {
        match a.as_str() {
            "--play" | "--play-look" | "--dolores-optics" => on = true,
            "--no-dolores-optics" => on = false,
            _ => {}
        }
    }
    on
}

/// Whether Mission Dolores Park hyper-real optics (`--dolores-optics` / `--no-dolores-optics`)
/// are enabled for shaders and lighting uniforms.
pub fn dolores_optics_enabled() -> bool {
    if let Some(v) = SCOPED_DOLORES_OPTICS.with(|s| s.get()) {
        return v;
    }
    match DOLORES_OPTICS_OVERRIDE.load(std::sync::atomic::Ordering::Relaxed) {
        0 => false,
        1 => true,
        _ => {
            static FROM_ARGS: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            *FROM_ARGS.get_or_init(|| {
                let args: Vec<String> = std::env::args().collect();
                dolores_optics_in_args(&args)
            })
        }
    }
}

/// Process-wide override for `dolores_optics_enabled()` (`None` restores CLI args).
pub fn set_dolores_optics(override_on: Option<bool>) {
    let v = match override_on {
        None => -1,
        Some(false) => 0,
        Some(true) => 1,
    };
    DOLORES_OPTICS_OVERRIDE.store(v, std::sync::atomic::Ordering::Relaxed);
}

/// Runs `body` on this thread with `dolores_optics_enabled()` set to `on`.
pub fn with_dolores_optics<R>(on: bool, body: impl FnOnce() -> R) -> R {
    let old = SCOPED_DOLORES_OPTICS.with(|s| s.replace(Some(on)));
    struct Restore(Option<bool>);
    impl Drop for Restore {
        fn drop(&mut self) {
            SCOPED_DOLORES_OPTICS.with(|s| s.set(self.0));
        }
    }
    let _restore = Restore(old);
    body()
}

/// Process-wide opt-in flag for real-time aged-sign weathering (`--aged-signs` /
/// `--no-aged-signs`, strictly gated on `--gas-station` so default city frames stay untouched).
static AGED_SIGNS_FLAG: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

thread_local! {
    static SCOPED_AGED_SIGNS: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// Whether the real-time aged-sign coastal weathering pass (`SF_COASTAL_AGED_SIGNS`) is enabled.
pub fn aged_signs_enabled() -> bool {
    if let Some(v) = SCOPED_AGED_SIGNS.with(|s| s.get()) {
        return v;
    }
    AGED_SIGNS_FLAG.load(std::sync::atomic::Ordering::Relaxed)
}

/// Set whether the aged-sign shader pass is enabled (called by `eo-app` before pipeline creation).
pub fn set_aged_signs(on: bool) {
    AGED_SIGNS_FLAG.store(on, std::sync::atomic::Ordering::Relaxed);
}

/// Runs `body` on this thread with `aged_signs_enabled()` set to `on`.
pub fn with_aged_signs<R>(on: bool, body: impl FnOnce() -> R) -> R {
    let old = SCOPED_AGED_SIGNS.with(|s| s.replace(Some(on)));
    struct Restore(Option<bool>);
    impl Drop for Restore {
        fn drop(&mut self) {
            SCOPED_AGED_SIGNS.with(|s| s.set(self.0));
        }
    }
    let _restore = Restore(old);
    body()
}

/// Where draw.wgsl's `VOut` takes the playable house's varyings.
const HOUSE_VARYINGS_MARK: &str = "    // HOUSE_VARYINGS";
/// Where draw.wgsl's `VOut` takes the streetscape layout semantics varyings (`--streetscape-look`).
const STREETSCAPE_VARYINGS_MARK: &str = "    // STREETSCAPE_VARYINGS";

/// draw.wgsl with the playable house's varyings for `house` (`SF_HOUSE`), without streetscape varyings.
pub fn draw_wgsl(house: bool) -> String {
    draw_wgsl_with(house, false)
}

/// draw.wgsl with optional playable-house (`SF_HOUSE`) and streetscape-layout (`SF_STREETSCAPE_LOOK`)
/// varyings and sideband storage binding. When either feature is off, zero varyings and zero bindings
/// are emitted so the default shader compiles identically.
pub fn draw_wgsl_with(house: bool, streetscape: bool) -> String {
    let (fields, access) = if house {
        (
            "    @location(8) house_z: f32,\n    @location(9) table_fixture: vec4<f32>,\n    @location(10) table_reverse: vec4<f32>,\n",
            "fn vo_house_z(in: VOut) -> f32 { return in.house_z; }\n\
             fn vo_table_fixture(in: VOut) -> vec4<f32> { return in.table_fixture; }\n\
             fn vo_table_reverse(in: VOut) -> vec4<f32> { return in.table_reverse; }\n\
             fn vo_set_house(out: ptr<function, VOut>, z: f32, fixture: vec4<f32>, reverse: vec4<f32>) { (*out).house_z = z; (*out).table_fixture = fixture; (*out).table_reverse = reverse; }\n",
        )
    } else {
        (
            "",
            "fn vo_house_z(in: VOut) -> f32 { return 0.0; }\n\
             fn vo_table_fixture(in: VOut) -> vec4<f32> { return vec4<f32>(0.0); }\n\
             fn vo_table_reverse(in: VOut) -> vec4<f32> { return vec4<f32>(0.0); }\n\
             fn vo_set_house(out: ptr<function, VOut>, z: f32, fixture: vec4<f32>, reverse: vec4<f32>) {}\n",
        )
    };
    let (ss_fields, ss_access) = if streetscape {
        (
            "    @location(11) ss_uv_wp: vec4<f32>,\n    @location(12) ss_gut_w: vec4<f32>,\n    @location(13) @interpolate(flat) ss_meta: vec4<u32>,\n",
            "struct StreetSem {\n\
                 ids: u32,\n\
                 uv_x: f32,\n\
                 uv_y: f32,\n\
                 wheel_path: f32,\n\
                 stop_dist: f32,\n\
                 gutter_dist: f32,\n\
                 wear_seed: u32,\n\
                 flags: u32,\n\
             };\n\
             @group(0) @binding(32) var<storage, read> street_sem: array<StreetSem>;\n\
             fn vo_ss_uv_wp(in: VOut) -> vec4<f32> { return in.ss_uv_wp; }\n\
             fn vo_ss_gut_w(in: VOut) -> vec4<f32> { return in.ss_gut_w; }\n\
             fn vo_ss_meta(in: VOut) -> vec4<u32> { return in.ss_meta; }\n\
             fn vo_set_streetscape(out: ptr<function, VOut>, kind: u32, vidx: u32) {\n\
                 (*out).ss_uv_wp = vec4<f32>(0.0, 0.0, -2.0, -1.0);\n\
                 (*out).ss_gut_w = vec4<f32>(-1.0, 0.0, 0.0, 0.0);\n\
                 (*out).ss_meta = vec4<u32>(0u);\n\
                 if (kind != 6u && kind != 7u) { return; }\n\
                 let hdr = street_sem[0u];\n\
                 let cap = hdr.wear_seed;\n\
                 if (cap == 0u || vidx < hdr.ids || vidx >= hdr.ids + cap) { return; }\n\
                 let sm = street_sem[1u + (vidx - hdr.ids)];\n\
                 let valid = (sm.flags & 0x80000000u) != 0u\n\
                     || sm.ids != 0u || sm.wear_seed != 0u || sm.flags != 0u\n\
                     || sm.uv_x != 0.0 || sm.uv_y != 0.0\n\
                     || sm.wheel_path != 0.0 || sm.stop_dist != 0.0 || sm.gutter_dist != 0.0;\n\
                 if (!valid) { return; }\n\
                 (*out).ss_uv_wp = vec4<f32>(sm.uv_x, sm.uv_y, sm.wheel_path, sm.stop_dist);\n\
                 let low_w = select(0.0, 1.0, (sm.flags & 16u) != 0u);\n\
                 let red_w = select(0.0, 1.0, (sm.flags & 1u) != 0u || (sm.flags & 128u) != 0u);\n\
                 (*out).ss_gut_w = vec4<f32>(sm.gutter_dist, low_w, red_w, 1.0);\n\
                 (*out).ss_meta = vec4<u32>(sm.ids, sm.wear_seed, sm.flags, 1u);\n\
             }\n",
        )
    } else {
        (
            "",
            "fn vo_ss_uv_wp(in: VOut) -> vec4<f32> { return vec4<f32>(0.0, 0.0, -2.0, -1.0); }\n\
             fn vo_ss_gut_w(in: VOut) -> vec4<f32> { return vec4<f32>(-1.0, 0.0, 0.0, 0.0); }\n\
             fn vo_ss_meta(in: VOut) -> vec4<u32> { return vec4<u32>(0u); }\n\
             fn vo_set_streetscape(out: ptr<function, VOut>, kind: u32, vidx: u32) {}\n",
        )
    };
    let toned = crate::park_soil_tone::source(crate::shader_src::live_wgsl!("draw.wgsl"));
    let toned = crate::wild_slopes::source(toned.to_string());
    let toned = crate::bluff_relief::source(toned);
    let src = toned.as_str();
    debug_assert_eq!(src.matches(HOUSE_VARYINGS_MARK).count(), 1);
    debug_assert_eq!(src.matches(STREETSCAPE_VARYINGS_MARK).count(), 1);
    // `taau_grad_scale()` moved to `look_common.wgsl` under `// sf:MIP_BIAS+`; strip the legacy
    // `// sf:TAAU+` copy if still present in `draw.wgsl` so city shaders never see a duplicate symbol.
    const LEGACY_TAAU_GRAD: &str = "// sf:TAAU+\n/// (`--render-scale < 1.0`) Texture gradient scale `exp2(look.cam_fwd.w) == render_scale`\n/// applying negative MIP bias `-log2(1/scale)` to explicit `textureSampleGrad` fetches.\nfn taau_grad_scale() -> f32 {\n    return select(1.0, exp2(look.cam_fwd.w), look.cam_fwd.w < -1e-4);\n}\n// sf:end\n";
    let body = src
        .replacen(LEGACY_TAAU_GRAD, "", 1)
        .replacen(HOUSE_VARYINGS_MARK, &format!("{fields}    //"), 1)
        .replacen(STREETSCAPE_VARYINGS_MARK, &format!("{ss_fields}    //"), 1);
    let body = crate::one_joint::source(body); // (`--one-joint-pattern`)
    let body = if crate::rooms_traced_light::asked() {
        body.replacen("const HS_ROOM_TRACED: bool = false;", "const HS_ROOM_TRACED: bool = true;", 1)
    } else {
        body
    };
    let body = if eo_sky::shops::signs_lit() {
        body.replacen("const SS_SIGNS_LIT: bool = false;", "const SS_SIGNS_LIT: bool = true;", 1)
    } else {
        body
    };
    let body = crate::room_base::draw(body, crate::room_base::asked()); // (`--interior-light`)
    format!("{body}\n// generated by look.rs draw_wgsl_with (SF_HOUSE = {house}, SF_STREETSCAPE_LOOK = {streetscape})\n{access}\n{ss_access}")
}

/// The split city pass's classes (draw.wgsl `CITY_GENERAL`, `CITY_STREET`,
/// `CITY_LANDMARK`, `CITY_SPECIAL`; 0, `CITY_ALL`, the one shader with every surface).
pub const CITY_GENERAL: u32 = 1;
pub const CITY_STREET: u32 = 2;
pub const CITY_LANDMARK: u32 = 3;
pub const CITY_SPECIAL: u32 = 4;
pub const CITY_GLASS: u32 = 5;

/// The city shader's class line (draw.wgsl `CITY_CLASS`): every class's surface.
const CITY_CLASS_ALL_WGSL: &str = "const CITY_CLASS: u32 = 0u; // (look.rs city_shader_source_class)\n";

/// (`--landmark-trim`, BU8) the landmark class (`CITY_LANDMARK`) draws the skyline's trim and
/// roofs (`precast` with `bayM = 0`: arcade piers, lintels, parapets, cornices; upward precast
/// faces) as the one shader (`CITY_ALL`) draws them. 95181b771 folded `SF_AAA_DETAIL` out of the
/// landmark class as a dead flag, so a trim surface there falls through to the tower-panel path,
/// whose cell clamps to 0.1 m: a 10 cm chamfered tile grid with 40 mm V-grooves. On sets
/// landmarks_surface.wgsl `SF_LANDMARK_TRIM` (when the look has `SF_AAA_DETAIL`), which routes
/// only that branch to `lm_aaa_roof` / `lm_aaa_masonry`; the other `SF_AAA_DETAIL` branches stay
/// folded. Off (the default) keeps today's output.
static LANDMARK_TRIM: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

pub fn set_landmark_trim(on: bool) {
    LANDMARK_TRIM.store(on, std::sync::atomic::Ordering::Relaxed);
}

pub fn landmark_trim_on() -> bool {
    LANDMARK_TRIM.load(std::sync::atomic::Ordering::Relaxed)
}

/// The flags folded out of `CITY_LANDMARK`.
fn landmark_class_folds() -> Vec<&'static str> {
    vec![
        // `cull.wgsl::city_class` sends only `lm_kind != 0` non-kit objects here;
        // kit facades, street surfaces, far boxes, houses, seabed and structures never run.
        "SF_FACADE_GLASS",
        "SF_FACADE_WEATHER",
        "SF_CANYON_GLASS",
        "SF_FACADE_PATINA",
        "SF_WINDOW_DEPTH",
        "SF_WINDOW_SUNLIGHT",
        "SF_HYBRID_ROOMS",
        "SF_SHOP_LIGHT",
        "SF_FACADE_CLUTTER",
        "SF_STREET_LIFE",
        "SF_ROOM_DEPTH",
        "SF_OFFICE_FLOORS",
        "SF_LIT_ROOMS",
        "SF_FAR_FACADE",
        "SF_FAR_FACADES",
        "SF_FAR_RELIEF",
        "SF_HOUSE",
        "SF_STRUCTURES",
        "SF_TUNNELS",
        "SF_SEABED",
        "SF_COVE_SEDIMENT",
        "SF_STREET_PBR",
        "SF_STREET_WEAR",
        "SF_STREET_GLARE",
        "SF_STREET_AGGREGATE",
        "SF_PLAZA_SETTS",
        "SF_WALK_RELIEF",
        "SF_MATTE_WHEEL_PATHS",
        "SF_AGED_AGGREGATE",
        "SF_ROAD_WEAR",
        "SF_PAVEMENT_AGE",
        "SF_STREETSCAPE_LOOK",
        "SF_AGED_SIGNS",
        "SF_REAL_PAVING",
        "SF_REAL_SWITCHBACKS",
        "SF_STRUCTURE_WEATHER",
        "SF_PALM",
        "SF_AAA_LEAF_TINT",
        "SF_AAA_LEAF_SKY_WRAP",
        "SF_AAA_LEAF_PALETTE",
        "SF_CAR_MATERIALS",
        "SF_CAR_REFLECTIONS",
        "SF_CAR_LAMPS",
        "SF_CAR_WET",
        "SF_CAR_FINISH",
        "SF_CAR_SIGNALS",
        "SF_REAR_LAMPS",
        "SF_WIRE_LIGHT",
        "SF_WET_RELIEF",
        "SF_LAMP_STREAKS",
        "SF_AAA_DETAIL",
        "SF_AAA_SKYLINE_FIELD",
        "LK_INTERIOR_PBR",
        "LK_HOUSE_CYCLES_PBR",
        "LK_COAT",
        "LK_STREAKS",
    ]
}

/// The landmark class's source with `--landmark-trim` (`trim`) applied: `SF_LANDMARK_TRIM` on
/// when the look draws `SF_AAA_DETAIL` (read before the class folds it).
fn landmark_class_source(s: String, trim: bool) -> String {
    let trim = trim && s.contains("const SF_AAA_DETAIL: bool = true;");
    let s = fold_const_false(s, &landmark_class_folds());
    if trim { s.replacen("const SF_LANDMARK_TRIM: bool = false;", "const SF_LANDMARK_TRIM: bool = true;", 1) } else { s }
}

/// Fold a list of compile-time `const SF_*: bool = true;` flags to `false` inside a
/// specialized pipeline variant whose objects can never reach those branches.
fn fold_const_false(s: String, flags: &[&str]) -> String {
    // A city variant can exceed a megabyte. Scan once, copying only the
    // spans between matches. Each flag folds one declaration, as before.
    const ON: &str = ": bool = true;";
    let mut pending = flags.to_vec();
    let mut out = String::new();
    let mut start = 0;
    for (end, _) in s.match_indices(ON) {
        let Some((prefix, name)) = s[..end].rsplit_once(' ') else { continue };
        if !prefix.ends_with("const") {
            continue;
        }
        let Some(i) = pending.iter().position(|&flag| flag == name) else { continue };
        pending.swap_remove(i);
        if start == 0 {
            out.reserve(s.len() + flags.len());
        }
        out.push_str(&s[start..end]);
        out.push_str(": bool = false;");
        start = end + ON.len();
        if pending.is_empty() {
            break;
        }
    }
    if start == 0 {
        return s;
    }
    out.push_str(&s[start..]);
    out
}

#[test]
fn shader_specialization_matches_ordered_folds() {
    let check = |source: String, flags: &[&str]| {
        let mut expected = source.clone();
        for name in flags {
            expected = expected.replacen(&format!("const {name}: bool = true;"), &format!("const {name}: bool = false;"), 1);
        }
        assert_eq!(fold_const_false(source, flags), expected);
    };
    for features in [ShaderFeatures::NONE, ShaderFeatures::ALL] {
        check(features.wgsl(), &landmark_class_folds());
    }
    let source = "// façade\nconst A: bool = false; const A: bool = true; const AB: bool = true;\nconst A: bool = true; let A: bool = true;";
    for flags in [&[][..], &["B"], &["A"], &["A", "AB", "A"]] {
        check(source.into(), flags);
    }
}

/// The city shader for one opaque class of the split city pass (lib.rs
/// `CityClasses`; draw.wgsl `CITY_GENERAL` 1, `CITY_STREET` 2,
/// `CITY_LANDMARK` 3, `CITY_SPECIAL` 4, `CITY_GLASS` 5): the other classes'
/// surfaces compiled out (and `HOUSE_VARYINGS` / `STREETSCAPE_VARYINGS` omitted
/// from classes that never read them).
/// Each class's objects take the code they took in the one shader, so they draw the same.
pub fn city_shader_source_class(class: u32) -> String {
    city_shader_source_class_split(class, false)
}

/// Like `city_shader_source_class`, additionally folding `LK_GLASS` and interior room
/// raymarching out of `CITY_GENERAL` when `glass_split` routes all opaque glass
/// (`F_GLASS` + kit glass splits) to `CITY_GLASS`.
pub fn city_shader_source_class_split(class: u32, glass_split: bool) -> String {
    city_class_source(class, glass_split, landmark_trim_on())
}

/// `city_shader_source_class_split` with `--landmark-trim` (`landmark_trim`) given.
fn city_class_source(class: u32, glass_split: bool, landmark_trim: bool) -> String {
    let page_first = shader_features().virtual_shadow_maps && crate::lab::toggle_u32("vsm_page_first", 0) == 1;
    city_class_receiver(class, glass_split, landmark_trim, page_first)
}

// Only opaque class lists participate in the experiment. Wire, blend,
// probe, prop and agent pipelines retain their original specialization.
fn city_class_receiver(class: u32, glass_split: bool, landmark_trim: bool, page_first: bool) -> String {
    let f = shader_features();
    let house_v = match class {
        CITY_STREET | CITY_LANDMARK | CITY_GENERAL | CITY_GLASS => false,
        CITY_SPECIAL => f.house,
        _ => f.house,
    };
    let streetscape_v = match class {
        CITY_GENERAL | CITY_LANDMARK | CITY_SPECIAL | CITY_GLASS => false,
        _ => (f.street & (STREETSCAPE_LOOK | REAL_SWITCHBACKS)) != 0,
    };
    // Route alpha-cutout `F_ALPHA_MASK` (`discard;`) exclusively to `CITY_SPECIAL` (plus `CITY_ALL`),
    // keeping `CITY_GENERAL`, `CITY_LANDMARK`, and `CITY_STREET` strictly discard-free for TBDR Early-Z.
    let park_aaa_mask = class == CITY_SPECIAL || class == 0;
    // True-4K park PBR texture arrays (`@binding(38..40)`) are active on landmark and general shaders
    // under `sf.park_aaa` only; compiled out of `CITY_STREET` and `CITY_SPECIAL`.
    let park_pbr4k = class == CITY_LANDMARK || class == CITY_GENERAL || class == 0;
    let wd_mask = match class {
        CITY_GENERAL => WD_PLAZA,
        CITY_LANDMARK => WD_LANDMARK,
        CITY_SPECIAL => WD_STATION,
        CITY_STREET | CITY_GLASS => 0,
        _ => WD_ALL,
    };
    let terrain = matches!(class, 0 | CITY_GENERAL);
    let src = city_shader_source_variant_ex(crate::ambient::ShaderLevels::Full, ShadowLevels::Full, CityReceiver::City, house_v, streetscape_v, park_aaa_mask, park_pbr4k, wd_mask, terrain, page_first);
    debug_assert_eq!(src.matches(CITY_CLASS_ALL_WGSL).count(), 1);
    let s = src.replacen(CITY_CLASS_ALL_WGSL, &format!("const CITY_CLASS: u32 = {class}u; // (look.rs city_shader_source_class)\n"), 1);
    match class {
        CITY_STREET => {
            let mut flags = vec![
                // Streets, sidewalks, kerbs, street paint and structure decks return
                // after `street_surface` / `street_paint_surface` (draw.wgsl); kit,
                // landmark, house, concrete structure, seabed, glass and vehicle paths never run.
                "SF_FACADE_GLASS",
                "SF_FACADE_WEATHER",
                "SF_CANYON_GLASS",
                "SF_FACADE_PATINA",
                "SF_WINDOW_DEPTH",
                "SF_WINDOW_SUNLIGHT",
                "SF_GLASS_RT",
                "SF_HYBRID_ROOMS",
                "SF_SHOP_LIGHT",
                "SF_FACADE_CLUTTER",
                "SF_AGED_SIGNS",
                "SF_STREET_LIFE",
                "SF_ROOM_DEPTH",
                "SF_OFFICE_FLOORS",
                "SF_LIT_ROOMS",
                "SF_FAR_FACADE",
                "SF_FAR_FACADES",
                "SF_FAR_RELIEF",
                "SF_HOUSE",
                "SF_STRUCTURES",
                "SF_SEABED",
                "SF_COVE_SEDIMENT",
                "SF_LANDMARK_ACCESS",
                "SF_AAA_CLOUD_REFL",
                "SF_AAA_BOUNCE",
                "SF_AAA_SKYLINE_FIELD",
                "SF_AAA_LEAF_TINT",
                "SF_AAA_LEAF_SKY_WRAP",
                "SF_AAA_LEAF_PALETTE",
                "SF_PALM",
                "SF_CAR_REFLECTIONS",
                "SF_CAR_LAMPS",
                "SF_CAR_WET",
                "SF_CAR_FINISH",
                "SF_CAR_SIGNALS",
                "SF_REAR_LAMPS",
                "SF_WIRE_LIGHT",
                // (`--interior-pbr`) the market's interior is drawn by the general class only
                "LK_INTERIOR_PBR",
                "LK_HOUSE_CYCLES_PBR",
                // Streets never carry `F_GLASS` materials; keep `LK_COAT` when `--street-glare` is active.
                "LK_GLASS",
            ];
            if f.street & STREET_GLARE == 0 {
                flags.push("LK_COAT");
                flags.push("SF_CAR_MATERIALS");
            }
            fold_const_false(s, &flags)
        }
        CITY_LANDMARK => landmark_class_source(s, landmark_trim),
        CITY_GENERAL => {
            let mut flags = vec![
                // `CITY_GENERAL` draws buildings, kit, terrain and yards; `street_surface`,
                // street paint, structure decks, playable house, structures, tunnels, seabed,
                // clearcoat (`sky_coat`) and wet-street light streaks (`sky_streak_w`) never run.
                "SF_STREET_PBR",
                "SF_MARKET_CORRIDOR_LOOK",
                "SF_STREET_WEAR",
                "SF_STREET_GLARE",
                "SF_STREET_AGGREGATE",
                "SF_PLAZA_SETTS",
                "SF_WALK_RELIEF",
                "SF_MATTE_WHEEL_PATHS",
                "SF_AGED_AGGREGATE",
                "SF_ROAD_WEAR",
                "SF_PAVEMENT_AGE",
                "SF_STREETSCAPE_LOOK",
                "SF_REAL_PAVING",
                "SF_REAL_SWITCHBACKS",
                "SF_PALM",
                "SF_AAA_LEAF_TINT",
                "SF_AAA_LEAF_SKY_WRAP",
                "SF_AAA_LEAF_PALETTE",
                "SF_CAR_MATERIALS",
                "SF_CAR_REFLECTIONS",
                "SF_CAR_LAMPS",
                "SF_CAR_WET",
                "SF_CAR_FINISH",
                "SF_CAR_SIGNALS",
                "SF_REAR_LAMPS",
                "SF_WIRE_LIGHT",
                "SF_HOUSE",
                "SF_STRUCTURES",
                "SF_TUNNELS",
                "SF_STRUCTURE_WEATHER",
                "SF_SEABED",
                "SF_WET_RELIEF",
                "SF_LAMP_STREAKS",
                "LK_COAT",
                "LK_STREAKS",
            ];
            if glass_split {
                // Opaque glass (`F_GLASS` + kit glass splits) runs in `CITY_GLASS`, so
                // `CITY_GENERAL` walls/roofs/terrain compile out 5,000+ lines of interior
                // room raymarching (`rooms.wgsl`, `shop_rooms.wgsl`) and glass optics.
                // `SF_SHOP_LIGHT` stays on for storefront signs (`fc_lit` -> `rm_shop_light`).
                flags.extend([
                    "LK_GLASS",
                    "SF_FACADE_GLASS",
                    "SF_CANYON_GLASS",
                    "SF_WINDOW_DEPTH",
                    "SF_WINDOW_SUNLIGHT",
                    "SF_HYBRID_ROOMS",
                    "SF_ROOM_DEPTH",
                    "SF_OFFICE_FLOORS",
                    "SF_LIT_ROOMS",
                ]);
            }
            fold_const_false(s, &flags)
        }
        CITY_GLASS => fold_const_false(
            s,
            &[
                // `CITY_GLASS` draws opaque kit glass splits and non-landmark/special `F_GLASS`
                // models: keeps room raymarching, shop interiors, window optics, and RT glass
                // reflections while compiling out streets, CC0 wall PBR, patina, far boxes,
                // structures, tunnels, seabed, house, foliage, vehicles, and clearcoat.
                "SF_STREET_PBR",
                "SF_MARKET_CORRIDOR_LOOK",
                "SF_STREET_WEAR",
                "SF_STREET_GLARE",
                "SF_STREET_AGGREGATE",
                "SF_PLAZA_SETTS",
                "SF_WALK_RELIEF",
                "SF_MATTE_WHEEL_PATHS",
                "SF_AGED_AGGREGATE",
                "SF_ROAD_WEAR",
                "SF_PAVEMENT_AGE",
                "SF_STREETSCAPE_LOOK",
                "SF_STREETSCAPE_SEAMS",
                "SF_AGED_SIGNS",
                "SF_REAL_SWITCHBACKS",
                "SF_FACADE_WEATHER",
                "SF_FACADE_CLUTTER",
                "SF_FACADE_PATINA",
                "SF_GLOBAL_PATINA",
                "SF_FAR_FACADE",
                "SF_FAR_FACADES",
                "SF_FAR_RELIEF",
                "SF_HOUSE",
                "SF_STRUCTURES",
                "SF_TUNNELS",
                "SF_STRUCTURE_WEATHER",
                "SF_SEABED",
                "SF_COVE_SEDIMENT",
                "SF_LANDMARK_ACCESS",
                "SF_PALM",
                "SF_AAA_LEAF_TINT",
                "SF_AAA_LEAF_SKY_WRAP",
                "SF_AAA_LEAF_PALETTE",
                "SF_CAR_MATERIALS",
                "SF_CAR_REFLECTIONS",
                "SF_CAR_LAMPS",
                "SF_CAR_WET",
                "SF_CAR_FINISH",
                "SF_CAR_SIGNALS",
                "SF_REAR_LAMPS",
                "SF_WIRE_LIGHT",
                "SF_WET_RELIEF",
                "SF_LAMP_STREAKS",
                "LK_INTERIOR_PBR",
                "LK_HOUSE_CYCLES_PBR",
                "LK_COAT",
                "LK_STREAKS",
            ],
        ),
        CITY_SPECIAL => {
            let mut flags = vec![
                // `CITY_SPECIAL` draws grade-separated concrete, non-street tunnel bore parts,
                // underwater seabed habitats, the playable Beaver House, and opaque Embarcadero
                // Station geometry (`F_STATION_SPECIAL`); never kit/street/landmark/far-box.
                "SF_STREET_PBR",
                "SF_MARKET_CORRIDOR_LOOK",
                "SF_STREET_WEAR",
                "SF_STREET_GLARE",
                "SF_STREET_AGGREGATE",
                "SF_PLAZA_SETTS",
                "SF_WALK_RELIEF",
                "SF_MATTE_WHEEL_PATHS",
                "SF_AGED_AGGREGATE",
                "SF_ROAD_WEAR",
                "SF_PAVEMENT_AGE",
                "SF_STREETSCAPE_LOOK",
                "SF_STREETSCAPE_SEAMS",
                "SF_AGED_SIGNS",
                "SF_REAL_PAVING",
                "SF_REAL_SWITCHBACKS",
                "SF_FACADE_GLASS",
                "SF_FACADE_WEATHER",
                "SF_CANYON_GLASS",
                "SF_FACADE_PATINA",
                "SF_WINDOW_DEPTH",
                "SF_SHOP_LIGHT",
                "SF_FACADE_CLUTTER",
                "SF_STREET_LIFE",
                "SF_ROOM_DEPTH",
                "SF_OFFICE_FLOORS",
                "SF_LIT_ROOMS",
                "SF_FAR_FACADE",
                "SF_FAR_FACADES",
                "SF_FAR_RELIEF",
                "SF_AAA_CLOUD_REFL",
                "SF_AAA_BOUNCE",
                "SF_AAA_DETAIL",
                "SF_AAA_SKYLINE_FIELD",
                "SF_AAA_LEAF_TINT",
                "SF_AAA_LEAF_SKY_WRAP",
                "SF_AAA_LEAF_PALETTE",
                "SF_PALM",
                "SF_CAR_MATERIALS",
                "SF_CAR_REFLECTIONS",
                "SF_CAR_LAMPS",
                "SF_CAR_WET",
                "SF_CAR_FINISH",
                "SF_CAR_SIGNALS",
                "SF_REAR_LAMPS",
                "SF_WIRE_LIGHT",
                "SF_WET_RELIEF",
                "SF_LAMP_STREAKS",
                "LK_INTERIOR_PBR",
                "LK_HOUSE_CYCLES_PBR",
                "LK_COAT",
                "LK_STREAKS",
            ];
            // Embarcadero Station uses `deck_player_occlusion` (`SF_LANDMARK_ACCESS`) on floors/stairs.
            if !f.station {
                flags.push("SF_LANDMARK_ACCESS");
            }
            fold_const_false(s, &flags)
        }
        _ => s,
    }
}

/// The city shader specialized for the transparent (`F_BLEND`) glass pass (`water_and_glass`):
/// transparent objects never draw opaque street surfaces, far boxes, viaduct concrete, tunnels,
/// seabed, or opaque composite wall bounce/skyline-field paths, so folding those dead branches
/// lowers fragment register pressure with bit-identical glass output.
pub fn city_shader_source_blend() -> String {
    let f = shader_features();
    fold_const_false(
        city_shader_source_variant_ex(crate::ambient::ShaderLevels::Full, ShadowLevels::Full, CityReceiver::City, f.house, false, false, false, 0, false, false),
        &[
            "SF_STREET_PBR",
            "SF_STREET_WEAR",
            "SF_STREET_GLARE",
            "SF_STREET_AGGREGATE",
            "SF_PLAZA_SETTS",
            "SF_WALK_RELIEF",
            "SF_MATTE_WHEEL_PATHS",
            "SF_AGED_AGGREGATE",
            "SF_ROAD_WEAR",
            "SF_PAVEMENT_AGE",
            "SF_STREETSCAPE_LOOK",
            "SF_STREETSCAPE_SEAMS",
            "SF_AGED_SIGNS",
            "SF_REAL_PAVING",
            "SF_REAL_SWITCHBACKS",
            "SF_STRUCTURE_WEATHER",
            "SF_PALM",
            "SF_AAA_LEAF_TINT",
            "SF_AAA_LEAF_SKY_WRAP",
            "SF_AAA_LEAF_PALETTE",
            "SF_CAR_MATERIALS",
            "SF_CAR_REFLECTIONS",
            "SF_CAR_LAMPS",
            "SF_CAR_WET",
            "SF_CAR_FINISH",
            "SF_CAR_SIGNALS",
            "SF_REAR_LAMPS",
            "SF_WIRE_LIGHT",
            "SF_FAR_FACADE",
            "SF_FAR_FACADES",
            "SF_FAR_RELIEF",
            "SF_STRUCTURES",
            "SF_TUNNELS",
            "SF_SEABED",
            "SF_COVE_SEDIMENT",
            "SF_AAA_BOUNCE",
            "SF_AAA_DETAIL",
            "SF_AAA_SKYLINE_FIELD",
            "SF_WET_RELIEF",
            "SF_LAMP_STREAKS",
            "SF_RT_SHADOWS",
            "LK_HOUSE_CYCLES_PBR",
            "LK_COAT",
            "LK_STREAKS",
        ],
    )
}

/// Mapped glTF sampling alongside every city surface can exceed Metal's
/// compiler limit even for an isolated model. Preserve the same specialization
/// when the live shader is rebuilt. No table means the ordinary full probe.
pub(crate) fn city_material_probe(flags: Option<u32>) -> String {
    city_material_probe_variant(flags, crate::quiet_probe_faces::on())
}

/// The face shader with or without its page requests (quiet_probe_faces.rs).
pub(crate) fn city_material_probe_variant(flags: Option<u32>, quiet: bool) -> String {
    let src = city_shader_source_probe();
    let src = if quiet { crate::quiet_probe_faces::source(src) } else { src };
    match flags {
        Some(bits) => trim_city_surfaces(src, bits),
        None => src,
    }
}

/// The city shader specialized for 128 px scene-probe / probe-grid cubemap face captures
/// (`probe.rs`, where `frame.copy_step.z == 1.0` and `probe_cull.wgsl` skips blend + seabed).
/// Folds out every feature that is dynamically skipped in probe faces (`!probe`, `copy_step.z < 0.5`)
/// plus high-frequency camera-only surface detail, speeding up both pipeline compile and Ultra `probe_grid`.
pub fn city_shader_source_probe() -> String {
    // Omit `PARK_AAA` (`discard`) and 4K park PBR arrays from 128 px cubemap probe faces so the
    // combined `CITY_ALL` probe shader stays well under Apple AGX's Metal compiler IR limit.
    fold_const_false(
        city_shader_source_variant_ex(crate::ambient::ShaderLevels::Full, ShadowLevels::Full, CityReceiver::City, false, false, false, false, 0, false, false),
        &[
            // Strictly dead when `frame.copy_step.z > 0.5` or skipped by `probe_cull.wgsl`:
            "SF_SOFT_SHADOWS",
            "SF_SCREEN_GI",
            "SF_SCREEN_REFLECT",
            "SF_PROBE_SKY",
            "SF_WET_RELIEF",
            "SF_LAMP_STREAKS",
            "SF_FACADE_GLASS",
            "SF_ROOM_DEPTH",
            "SF_WINDOW_DEPTH",
            "SF_CANYON_GLASS",
            "SF_SEABED",
            "SF_COVE_SEDIMENT",
            "SF_HOUSE",
            "SF_STREETSCAPE_LOOK",
            "SF_STREETSCAPE_SEAMS",
            "SF_AGED_SIGNS",
            "SF_REAL_PAVING",
            "SF_REAL_SWITCHBACKS",
            "SF_CAR_SIGNALS",
            "SF_CAMERA",
            "SF_CAM_RESOLVE",
            "SF_AAA_AERIAL",
            "SF_AAA_DETAIL",
            "SF_AAA_SKYLINE_FIELD",
            "SF_RT_SHADOWS",
            "SF_GLASS_RT",
            "SF_HYBRID_ROOMS",
            "LK_INTERIOR_PBR",
            "LK_HOUSE_CYCLES_PBR",
            "LK_STREAKS",
        ],
    )
    // Every face upload in probe.rs and people_hero_probe.rs sets the
    // probe-pass bit and clears its own cube lookup. Fold those two
    // invariants in the face module only. On Metal, deferring the branch
    // to the GPU also compiles the entire player-view lighting path here.
    .replace("frame.copy_step.z", "(1.0)")
    .replace("frame.probe_info.w", "(0.0)")
}

/// The comment in `look_light.wgsl` replaced by `city_shader_source_blend_rt`.
pub const BLEND_GLASS_RT_MARKER: &str = "    // BLEND_GLASS_RT_HOOK";

/// (`--glass-rt`) Inline fragment `ray_query` trace for transparent (`F_BLEND`) building glass
/// in `blend_pipeline` (storefronts, doors, lobbies, clear/tinted panes, and future 3D room panes),
/// spliced into `look_light.wgsl` ONLY when `blend_pipeline` binds `RtScene` at `@group(2)`.
pub(crate) const BLEND_GLASS_RT_HOOK: &str = r#"    // (`--glass-rt`) inline 3D hardware ray-traced reflection on transparent (`F_BLEND`) building glass
    // Skipped inside sealed interiors (`lk_blend_rt_skip`: `iv.seal_sky > 0.05` or `sm_enc > 0.5`) so
    // stacked underground elevator/balustrade/faregate panes and interior market glass use their already-
    // evaluated parallax interior cubemap IBL with zero wasted outdoor-BVH ray queries or blocky glitches.
    if (SF_GLASS_RT && glass && (m.flags & F_BLEND) != 0u && !kitchen && !(SF_HOUSE && room_enclosure > 0.5) && !lk_blend_rt_skip && op_reflect && rough <= 0.20 && frame.copy_step.z < 0.5) {
        let b_vd = length(world - look.cam_pos.xyz);
        if (b_vd < 220.0) {
            let b_ndv = max(dot(ng, v), 0.0);
            let b_bias = mix(0.065, 0.026, smoothstep(0.08, 0.45, b_ndv)) + clamp(b_vd * 0.003, 0.0, 0.16);
            var b_orig = world + ng * b_bias;
            var b_dir = reflect(-v, n);
            let b_ng = dot(b_dir, ng);
            if (b_ng < 0.02) {
                b_dir = normalize(b_dir + ng * (0.02 - b_ng));
            }
            var b_hit = rt_hit(b_orig, b_dir, 0.04, 380.0);
            // Recessed punched windows (FiDi concrete piers ~0.26-0.45 m, Victorian bay frames/hoods):
            // if the ray immediately hits its own static 3D recess/pier/soffit (< 0.90 m), step the origin
            // outward along `ng` past the recess plane and trace out into the real 3D street canyon.
            let b_dyn_mask = RT_HF_PERSON | RT_HF_FOLIAGE | RT_HF_CAR_PAINT | RT_HF_HEADLIGHT | RT_HF_TAILLIGHT | RT_HF_LAMP_GLOW | RT_HF_WATER;
            if (b_vd < 60.0 && b_hit.hit && b_hit.t < 0.90 && !lk_room_glass && (b_hit.flags & b_dyn_mask) == 0u) {
                b_orig = world + ng * 0.68;
                b_hit = rt_hit(b_orig, b_dir, 0.04, 380.0);
            }
            var b_rad: vec3<f32>;
            if (b_hit.hit) {
// sf:RT_REFINE-
                b_rad = rt_hit_light(b_hit, b_orig, b_dir, 0.72, 760.0);
// sf:RT_REFINE+
                b_rad = rt_hit_light(b_hit, b_orig, b_dir, 0.72, 760.0, 1.0);
// sf:end
// sf:OPTICS_PBR+
                // (`--optics-pbr`) Porous leafy-canopy sky transmission & cool-olive scatter floor
                // for inline glass-reflected tree crowns (`RT_HF_FOLIAGE`): closed low-poly BVH
                // tree hulls otherwise shade downward/back faces to pitch black (`~0.002`) against
                // bright sky, producing binary cow-spot cutouts on bay windows (`r2_08`). Real
                // leafy canopies filter overhead coastal sky & canopy bounce through leaf gaps
                // while staying dark at night (`b_day_fol == 0`).
                if ((b_hit.flags & RT_HF_FOLIAGE) != 0u) {
                    let b_day_fol = smoothstep(-0.02, 0.14, look.sun.y);
                    if (b_day_fol > 0.001) {
                        let b_sky_up = normalize(vec3<f32>(b_dir.x, max(b_dir.y, 0.12), b_dir.z) + vec3<f32>(1e-5, 0.0, 0.0));
                        let b_sky_ref = aaa_building_env(b_sky_up, 0.18, world, ng, false) * env_s;
                        let b_hit_p = b_orig + b_dir * b_hit.t;
                        let b_gap = rt_vnoise3(b_hit_p * 4.2) * 0.65 + rt_vnoise3(b_hit_p * 11.5 + vec3<f32>(7.3, 19.1, 3.7)) * 0.35;
                        let b_fol_alb = max(b_hit.albedo, vec3<f32>(0.042, 0.068, 0.030));
                        let b_canopy_amb = rt_rig_irradiance(vec3<f32>(0.0, 1.0, 0.0)) * vec3<f32>(0.84, 0.98, 1.06) * (b_fol_alb * (0.72 / LK_PI));
                        let b_fol_base = max(b_rad, b_canopy_amb * (0.85 + 0.35 * b_gap) * b_day_fol) + b_canopy_amb * (0.28 * b_day_fol);
                        let b_edge_open = clamp(0.18 + 0.28 * (1.0 - abs(dot(b_hit.n, b_dir))) + 0.20 * smoothstep(0.35, 0.78, b_gap), 0.0, 0.56);
                        let b_sky_filt = b_sky_ref * mix(vec3<f32>(0.34, 0.44, 0.36), vec3<f32>(0.56, 0.64, 0.58), b_gap);
                        b_rad = mix(b_fol_base, max(b_fol_base, b_sky_filt), b_edge_open * b_day_fol);
                    }
                }
// sf:end
            } else {
                // BVH already traced 380 m of real 3D buildings/FarBoxes/near water; check shore-masked
                // far Bay/Pacific water past 380 m before falling back to physical sky + live clouds.
                let b_fw = rt_eval_far_water(b_orig, b_dir, 380.0, 4000.0, env_s);
                if (b_fw.w > 0.0) {
                    b_rad = b_fw.rgb;
                } else {
                    b_rad = aaa_building_env(b_dir, rough, world, ng, false) * env_s;
                }
// sf:INTERIOR_PBR+
                if (LK_INTERIOR_PBR && sm_enc > 0.05) {
                    b_rad = rad_e;
                }
// sf:end
// sf:INTERIOR_VOLUMES+
                if (iv.seal_sky > 0.05 && !lk_room_glass) { // (from a room's glass the ray left by a window)
                    b_rad = rad_e;
                }
// sf:end
            }
            let b_max = 32.0 / max(look.key.w, 0.15);
            b_rad = clamp(max(b_rad, vec3<f32>(0.0)), vec3<f32>(0.0), vec3<f32>(b_max));
// sf:GLASS_REPROJECT+
            // (`--glass-reproject`) how far down this pixel's ray the reflection's mirror image lies (the
            // pane, then the ray from it to the hit; 10 km for the sky), for the resolve's history
            // (sky_resolve.wgsl `rs_glass_prev_uv`), at the pixel this fragment shades (a pane behind
            // the opaque scene never gets here: the entry discards it, look.rs `city_shader_source_blend_rt`).
            let b_px = clamp(vec2<i32>(floor(lk_glass_frag.xy)), vec2<i32>(0), vec2<i32>(textureDimensions(lk_glass_hit)) - 1);
            let b_img = select(1.0e4, b_hit.t + length(b_orig - world), b_hit.hit);
            textureStore(lk_glass_hit, b_px, vec4<f32>(b_vd + b_img, 0.0, 0.0, 0.0));
// sf:end
            // Double-pane IGU Fresnel (`2R / (1 + R)`); real 3D rays already resolve geometric occlusion.
// sf:OPTICS_PBR-
            let b_r1 = glass_schlick3(f0, max(dot(n, v), 1e-3), 4.0);
// sf:OPTICS_PBR+
            let b_r1 = glass_schlick3(f0, max(dot(n, v), 1e-3), 5.0);
// sf:end
            var b_igu = glass_igu3(b_r1);
// sf:WINDOW_GLASS&OPTICS_PBR+
            let b_wg_r1 = glass_schlick(0.04, max(dot(n, v), 1e-3), 5.0);
            let b_wg_sg = min(glass_igu(b_wg_r1), 0.72);
            b_igu = mix(b_igu, min(b_igu, vec3<f32>(b_wg_sg)), wg_single);
// sf:end
// sf:WINDOW_GLASS+
            if (RM_REAL_WIN && rw_pane_r > 0.0) { b_igu = vec3<f32>(rw_pane_r); }
// sf:end
            if (RM_PANE_PHYS && lk_pane_clear) {
                // (`--pane-reflectance`) a clear pane: the clear unit's reflectance from its glass (rooms.wgsl `rm_pane_igu`)
                b_igu = vec3<f32>(rm_pane_igu(max(dot(n, v), 1e-3)));
            }
            // An uncoated thin sheet already has its front lobe in fss.
            // Do not substitute an insulated glazing unit's second lobe.
            // lr:thin if (lr_sheet) { b_igu = vec3f(0.); }
            let b_fade = 1.0 - smoothstep(180.0, 220.0, b_vd);
            indirect_s = mix(indirect_s, b_rad * max(fss, b_igu) * glass_trace_occ(spec_occ), b_fade);
            lk_spec_f = mix(lk_spec_f, lk_luma(max(fss, b_igu)), b_fade);
        }
    }"#;

/// (`--glass-rt`) `city_shader_source_blend` extended with `enable wgpu_ray_query;` and
/// `rt_scene` bound at `@group(2)` so transparent (`F_BLEND`) building glass traces crisp
/// full-resolution 3D reflections inline over transmitted interiors.
pub fn city_shader_source_blend_rt(rt_scene_group2_wgsl: &str) -> String {
    let f = shader_features();
    let base = fold_const_false(
        city_shader_source_variant_ex(
            crate::ambient::ShaderLevels::Full,
            ShadowLevels::Full,
            CityReceiver::City,
            f.house,
            false,
            false,
            false,
            0,
            false,
            false,
        ),
        &[
            "SF_STREET_PBR",
            "SF_STREET_WEAR",
            "SF_STREET_GLARE",
            "SF_STREET_AGGREGATE",
            "SF_PLAZA_SETTS",
            "SF_WALK_RELIEF",
            "SF_MATTE_WHEEL_PATHS",
            "SF_AGED_AGGREGATE",
            "SF_ROAD_WEAR",
            "SF_PAVEMENT_AGE",
            "SF_STREETSCAPE_LOOK",
            "SF_REAL_PAVING",
            "SF_REAL_SWITCHBACKS",
            "SF_STRUCTURE_WEATHER",
            "SF_PALM",
            "SF_CAR_MATERIALS",
            "SF_CAR_REFLECTIONS",
            "SF_CAR_LAMPS",
            "SF_CAR_WET",
            "SF_CAR_FINISH",
            "SF_CAR_SIGNALS",
            "SF_REAR_LAMPS",
            "SF_WIRE_LIGHT",
            "SF_FAR_FACADE",
            "SF_FAR_FACADES",
            "SF_FAR_RELIEF",
            "SF_STRUCTURES",
            "SF_TUNNELS",
            "SF_SEABED",
            "SF_COVE_SEDIMENT",
            "SF_AAA_BOUNCE",
            "SF_AAA_DETAIL",
            "SF_WET_RELIEF",
            "SF_LAMP_STREAKS",
            "SF_RT_SHADOWS",
            "LK_HOUSE_CYCLES_PBR",
            "LK_COAT",
            "LK_STREAKS",
        ],
    );
    assert!(base.contains(BLEND_GLASS_RT_MARKER), "look_light.wgsl lost its BLEND_GLASS_RT_HOOK marker");
    let (hook, scene) = crate::pane_mirror::hook(sf_select(BLEND_GLASS_RT_HOOK), rt_scene_group2_wgsl); // (`--pane-ray-on-line`, `--pane-leaves`, `--pane-hit-light`, `--pane-hit-scan`)
    let spliced = base.replacen(BLEND_GLASS_RT_MARKER, &hook, 1);
    // This entry exists only on a single-sample ray-query pipeline, without ID attachments.
    let spliced = if crate::rt_reflect::thin_sheet_unavailable(f, true, 1, false).is_none() {
        let mut src = spliced.replace("// lr:thin ", "");
        src.push_str(crate::wgsl!("lumen/reflection_thin.wgsl"));
        src
    } else {
        spliced
    };
    // (`--glass-reproject`) the panes' mirror-image distances (lib.rs `GlassHit`, group 3 of `draw-blend-rt` alone)
    // and the entry keeps the fragment's own position (pixel and depth) for the hook
    const FS: &str = "@fragment\nfn fs(in: VOut) -> @location(0) vec4<f32> {\n    return shade(in);\n}";
    let (spliced, glass_hit) = if f.glass_reproject {
        assert!(spliced.contains(FS), "draw.wgsl's fs entry changed: the glass reprojection keeps the fragment's position there");
        // A fragment that stores runs past the depth test it would have failed early, the whole
        // inline trace included, so the entry makes the same test first (reversed, `GreaterEqual`).
        let fs = "@fragment\nfn fs(in: VOut) -> @location(0) vec4<f32> {\n    lk_glass_frag = in.clip;\n    let g_px = clamp(vec2<i32>(floor(in.clip.xy)), vec2<i32>(0), vec2<i32>(textureDimensions(lk_glass_depth)) - 1);\n    if (in.clip.z < textureLoad(lk_glass_depth, g_px, 0)) {\n        discard;\n    }\n    return shade(in);\n}";
        (
            spliced.replacen(FS, fs, 1),
            "@group(3) @binding(0) var lk_glass_hit: texture_storage_2d<r32float, write>;\n@group(3) @binding(1) var lk_glass_depth: texture_depth_2d;\nvar<private> lk_glass_frag: vec4<f32>;\n",
        )
    } else {
        (spliced, "")
    };
    let spliced = crate::pane_weather::with_cover_ray(spliced);
    format!("enable wgpu_ray_query;\n{spliced}\nconst RT_PASS_GI: bool = false;\n{glass_hit}{scene}")
}

/// The city shader with `ambient` of the ambient volume and `shadow` of the sun's shadow lookup compiled in.
pub fn city_shader_source_variant(ambient: crate::ambient::ShaderLevels, shadow: ShadowLevels) -> String {
    city_shader_source_variant_probes(ambient, shadow, true)
}

/// `city_shader_source_variant`, and `single_probe` false compiles the
/// single scene probe's lookups out (facade_age.wgsl `FA_PROBE_SHADER`): for
/// the props and agents, whose frame never names a probe (their group 0
/// binds stand-ins), so their output is the same and their fragment shaders,
/// at the edge of what Apple's compiler takes, have room for the probe grid
/// (probe_grid.wgsl, compiled in everywhere but the far layer).
/// (`--leaf-shade`) The props' city shader: the crown's transmittance in the
/// lights' loop (sky_light.wgsl `SKY_LEAF_ON`) is compiled into the props'
/// module alone; every other pipeline keeps the const false, so its loop
/// compiles as before (measured, r2i3: with the hook in every city pipeline
/// the city overview's early draw took about 1 ms more by day, when no light
/// runs; with it in the props' alone, nothing measurable).
pub fn props_city_source(src: String) -> String {
    let src = if src.contains("// iv:") {
        let mut stripped = String::with_capacity(src.len());
        let mut drop = false;
        for line in src.split_inclusive('\n') {
            if line == "// iv:drop+\n" {
                drop = true;
                continue;
            }
            if line == "// iv:end\n" {
                drop = false;
                continue;
            }
            if drop {
                continue;
            }
            if let Some(alt) = line.strip_prefix("// iv:alt:") {
                stripped.push_str(alt);
            } else {
                stripped.push_str(line);
            }
        }
        stripped
    } else {
        src
    };
    let s = src
        .replace("const SKY_LEAF_ON: bool = false;", "const SKY_LEAF_ON: bool = true;")
        .replace("const LK_GLASS_COAT: bool = true;", "const LK_GLASS_COAT: bool = false;");
    // (`--prop-room-light`) the room code stays live: its two flags are not folded
    let rooms = crate::props_yards::room_light_active();
    fold_const_false(
        s,
        &[
            // Props use `ShadowLevels::Near` (`LK_SHADOW_FAR = false`, `LK_SHADOW_SOFT = false`)
            // and never draw cars, players, weathered city masonry, tunnels, landmark decks,
            // or building glass BRDF; folding those dead constants gives Apple's Metal compiler
            // ample IR headroom on `prop-opaque` and `prop-cutout`.
            "SF_OCCLUDER_LIGHT",
            "SF_HOUSE",
            "SF_STREET_PBR",
            "SF_STREET_WEAR",
            "SF_STREET_GLARE",
            "SF_STREET_AGGREGATE",
            "SF_PLAZA_SETTS",
            "SF_WALK_RELIEF",
            "SF_STREETSCAPE_SEAMS",
            "SF_REAL_PAVING",
            "SF_REAL_SWITCHBACKS",
            "SF_STRUCTURE_WEATHER",
            "SF_CAR_SIGNALS",
            "SF_FACADE_GLASS",
            "SF_FACADE_WEATHER",
            "SF_CANYON_GLASS",
            "SF_FACADE_PATINA",
            "SF_WINDOW_DEPTH",
            "SF_UNIFIED_REFLECT",
            "SF_WINDOW_SUNLIGHT",
            "SF_GLASS_RT",
            "SF_HYBRID_ROOMS",
            "SF_RT_SHADOWS",
            "SF_FAR_RELIEF",
            "SF_FAR_FACADE",
            "SF_OFFICE_FLOORS",
            "SF_ROOM_DEPTH",
            "SF_LIT_ROOMS",
            "SF_SHOP_LIGHT",
            "SF_FACADE_CLUTTER",
            "SF_STREET_LIFE",
            "SF_STRUCTURES",
            "SF_SEABED",
            "SF_COVE_SEDIMENT",
            "SF_AAA_BOUNCE",
            "SF_AAA_SKYLINE_FIELD",
            "SF_CAR_MATERIALS",
            "SF_CAR_REFLECTIONS",
            "SF_CAR_WET",
            "SF_CAR_FINISH",
            "SF_PLAYER_CONTACT",
            "SF_GRIME",
            "SF_TUNNELS",
            "SF_LANDMARK_ACCESS",
            "SF_AAA_BRDF",
            "SF_AAA_CLOUD_REFL",
            "SF_SOFT_SHADOWS",
            "SF_WET_SURFACES",
            "SF_SCREEN_REFLECT",
            "SF_WET_RELIEF",
            "SF_LAMP_STREAKS",
            "LK_GLASS",
            "LK_COAT",
            "LK_STREAKS",
            "SF_PARK_MATERIALS",
            "SF_PARK_MARGINS",
            "SF_GLOBAL_PATINA",
            "SF_PARK_AERIAL_GROUND",
            "SF_PARK_UPPER_TRACK",
            "SF_PARK_UPPER_WEAR",
            "SF_PARK_TURF_FIBRES",
            "SF_AAA_DETAIL",
            "SF_AAA_AERIAL",
            "SF_FAR_FACADES",
            "SF_MATTE_WHEEL_PATHS",
            "SF_AGED_AGGREGATE",
            "SF_ROAD_WEAR",
            "SF_PAVEMENT_AGE",
            "SF_CAMERA",
            "SF_CAM_RESOLVE",
            "SF_PROBE_SKY",
            "SF_URBAN_SKY",
            "SF_WIRE_LIGHT",
            "SF_CAR_LAMPS",
            "SF_TAA_POLISH",
            "SF_TAAU",
            "SF_RCAS",
            "SF_AUTO_EXP_V2",
            "SF_DOF",
            "SF_MOTION_BLUR",
            "SF_BLOOM_KARIS",
            "SF_MOTION_VECTORS",
            "SF_TSR",
            if rooms { "" } else { "SF_INTERIOR_VOLUMES" },
            "SF_OPTICS_PBR",
            "SF_ONE_BRDF",
            "SF_SCAN_COLOUR",
            "SF_HEX_TILING",
            "SF_DETAIL_LAYER",
            "SF_AGE_MODEL",
            "SF_TEXTURE_STREAM",
            "SF_FAR_SURFACE",
            "SF_SURFACE_RELIEF",
            "SF_DECALS_BY_CAUSE",
            "SF_TRIM_SHEETS",
            "SF_EDGE_ROUND",
            "SF_ORGANIC_WARP",
            "SF_SMOOTH_UV",
            "SF_TAG_MATERIALS",
            // Underground station patina, sealed-interior global GI, hybrid floor reflections,
            // deferred radiance cache, enclosed interiors, parking garages, far-city HLOD,
            // ocean/liquid micro ripples, and post/camera-only flags never execute on outdoor
            // street props. Folding them out removes dead IR from `look_light` and the per-light
            // loop in `sky_light` so `prop-cutout` / `prop-cutout-fade` keep ample Apple Metal headroom.
            "SF_AAA_BUILDINGS",
            "SF_STATION_PATINA",
            "SF_GLOBAL_GI",
            "SF_HYBRID_REFLECT",
            "SF_RADIANCE_CACHE",
            "SF_RESTIR_DI",
            if rooms { "" } else { "SF_ENCLOSED_LIGHT" },
            "SF_GARAGE_CINEMATIC",
            "SF_GARAGE_GRIME",
            "SF_FAR_CITY",
            "SF_AERIAL_OCEAN",
            "SF_AIR_LENS",
            "SF_BLENDER_CAMERA",
            "SF_PHOTO_MODE",
            "SF_LIQUID_MICRO",
        ],
    )
}

/// Minimal group-0 header and stubs for the street-props shader module (`props_city_base_source`):
/// supplies the exact structs, group-0 bindings (`props.rs::draw_bgl`), noise/sRGB/CC0-tap helpers,
/// and no-op stubs for city-only branches (`SF_HOUSE`, `SF_STREET_PBR`, `FA_PROBE_SHADER`,
/// `SF_CANYON_GLASS`, landmarks) so Apple's Metal compiler (`MTLCompilerService`) does not parse
/// ~16,500 lines of unreachable `draw`/`facade_age`/`rooms`/`landmarks_surface`/`street_pbr`/
/// `weathering`/`street_life`/`cc0` WGSL when building `prop-opaque` and `prop-cutout`.
const PROPS_CITY_HEADER_WGSL: &str = r#"
struct Frame {
    view_proj: mat4x4<f32>,
    cam_pos: vec4<f32>,
    sun_dir: vec4<f32>,
    sun_color: vec4<f32>,
    ambient_sky: vec4<f32>,
    probe_info: vec4<f32>,
    copy_step: vec4<f32>,
};

struct Object {
    min: vec3<f32>,
    index_count: u32,
    max: vec3<f32>,
    first_index: u32,
    base_vertex: i32,
    kind: u32,
    copy: u32,
    material: u32,
    lod_group: u32,
    lod_role: u32,
    far_first_index: u32,
    far_index_count: u32,
};

struct Material {
    base: vec4<f32>,
    emissive: vec4<f32>,
    params: vec4<f32>,
    layer: i32,
    flags: u32,
    rough_flatten: f32,
    thin_absorption: f32,
};

struct Surface {
    albedo: vec3<f32>,
    rough: f32,
    metal: f32,
    ao: f32,
    n: vec3<f32>,
    alpha: f32,
    env: i32,
};

const F_BLEND: u32 = 4u;
const F_GLASS: u32 = 8u;
const F_THIN_GLASS: u32 = 16u;
const TABLE_LIGHT_BIT: u32 = 67108864u;
const FITTED_ROOM_BIT: u32 = 536870912u;
const PI: f32 = 3.14159265;
const CC0_LUMA: vec3<f32> = vec3<f32>(0.2126, 0.7152, 0.0722);

@group(0) @binding(0) var<uniform> frame: Frame;
@group(0) @binding(1) var<storage, read> objects: array<Object>;
@group(0) @binding(2) var<storage, read> materials: array<Material>;
@group(0) @binding(3) var kit_albedo: texture_2d_array<f32>;
@group(0) @binding(4) var kit_normal: texture_2d_array<f32>;
@group(0) @binding(5) var kit_orm: texture_2d_array<f32>;
@group(0) @binding(6) var kit_sampler: sampler;
@group(0) @binding(17) var cc0_albedo: texture_2d_array<f32>;
@group(0) @binding(18) var cc0_normal: texture_2d_array<f32>;
@group(0) @binding(19) var cc0_rhm: texture_2d_array<f32>;
@group(0) @binding(20) var cc0_samp: sampler;
@group(0) @binding(22) var<storage, read> cc0_layers: array<vec4<f32>>;
@group(0) @binding(23) var cc0_dalbedo: texture_2d_array<f32>;
@group(0) @binding(24) var cc0_dnormal: texture_2d_array<f32>;
@group(0) @binding(25) var cc0_drhm: texture_2d_array<f32>;

fn srgb_decode(c: vec3<f32>) -> vec3<f32> {
    return select(pow((c + 0.055) / 1.055, vec3<f32>(2.4)), c / 12.92, c <= vec3<f32>(0.04045));
}

fn st_hash(p: vec2<f32>) -> f32 {
    let q = fract(p * vec2<f32>(0.1031, 0.1030));
    let r = q + dot(q, q.yx + 33.33);
    return fract((r.x + r.y) * r.x);
}

fn st_noise(p: vec2<f32>) -> f32 {
    let i = floor(p);
    let f = fract(p);
    let u = f * f * (3.0 - 2.0 * f);
    let a = st_hash(i);
    let b = st_hash(i + vec2<f32>(1.0, 0.0));
    let c = st_hash(i + vec2<f32>(0.0, 1.0));
    let d = st_hash(i + vec2<f32>(1.0, 1.0));
    return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}

fn cc0_run() -> u32 {
    return u32(frame.copy_step.w);
}

fn cc0_on(bit: u32) -> bool {
    let r = cc0_run();
    return (r & CC0_RUN_ON) != 0u && (r & bit) != 0u;
}

struct Cc0Tap {
    alb: vec4<f32>,
    n: vec2<f32>,
    rough: f32,
    ao: f32,
    h: f32,
    metal: f32,
};

fn cc0_tap(uv: vec2<f32>, gx: vec2<f32>, gy: vec2<f32>, layer: i32) -> Cc0Tap {
// sf:VIRTUAL_TEXTURES+
    if (vt_layer(layer)) { return vt_tap(uv, gx, gy, layer); }
// sf:end
    var t: Cc0Tap;
    t.alb = textureSampleGrad(cc0_albedo, cc0_samp, uv, layer, gx, gy);
    t.n = textureSampleGrad(cc0_normal, cc0_samp, uv, layer, gx, gy).xy * 2.0 - 1.0;
    let r = textureSampleGrad(cc0_rhm, cc0_samp, uv, layer, gx, gy);
    t.rough = r.x;
    t.ao = r.y;
    t.h = r.z;
    t.metal = r.w;
    return t;
}

// sf:SMOOTH_UV_ALL+
fn cc0_sample_normal(uv: vec2<f32>, layer: i32, gx: vec2<f32>, gy: vec2<f32>) -> vec4<f32> {
// sf:SMOOTH_UV_ALL&TEXTURE_STREAM_ALL+
    let slot_w = cc0_layers[u32(layer) * 3u + 1u].w;
    if (slot_w >= 0.5) {
        return textureSampleGrad(cc0_normal, cc0_samp, uv, i32(slot_w + 0.5), gx, gy);
    }
    let tail_slice = layer >> 6;
    let cell = layer & 63;
    let auv = (vec2<f32>(f32(cell & 7), f32((cell >> 3) & 7)) + (0.008 + fract(uv) * 0.984)) * 0.125;
    let agx = clamp(gx * 0.125, vec2<f32>(-0.014), vec2<f32>(0.014));
    let agy = clamp(gy * 0.125, vec2<f32>(-0.014), vec2<f32>(0.014));
    return textureSampleGrad(cc0_normal, cc0_samp, auv, tail_slice, agx, agy);
// sf:SMOOTH_UV_ALL&!TEXTURE_STREAM_ALL+
    return textureSampleGrad(cc0_normal, cc0_samp, uv, layer, gx, gy);
// sf:SMOOTH_UV_ALL+
}

fn cc0_sample_rhm(uv: vec2<f32>, layer: i32, gx: vec2<f32>, gy: vec2<f32>) -> vec4<f32> {
// sf:SMOOTH_UV_ALL&TEXTURE_STREAM_ALL+
    let slot_w = cc0_layers[u32(layer) * 3u + 1u].w;
    if (slot_w >= 0.5) {
        return textureSampleGrad(cc0_rhm, cc0_samp, uv, i32(slot_w + 0.5), gx, gy);
    }
    let tail_slice = layer >> 6;
    let cell = layer & 63;
    let auv = (vec2<f32>(f32(cell & 7), f32((cell >> 3) & 7)) + (0.008 + fract(uv) * 0.984)) * 0.125;
    let agx = clamp(gx * 0.125, vec2<f32>(-0.014), vec2<f32>(0.014));
    let agy = clamp(gy * 0.125, vec2<f32>(-0.014), vec2<f32>(0.014));
    return textureSampleGrad(cc0_rhm, cc0_samp, auv, tail_slice, agx, agy);
// sf:SMOOTH_UV_ALL&!TEXTURE_STREAM_ALL+
    return textureSampleGrad(cc0_rhm, cc0_samp, uv, layer, gx, gy);
// sf:SMOOTH_UV_ALL+
}
// sf:end

fn cc0_lmean(l: i32) -> vec4<f32> {
    return cc0_layers[u32(l) * 3u];
}

fn cc0_lmisc(l: i32) -> vec4<f32> {
    return cc0_layers[u32(l) * 3u + 1u];
}

fn cc0_linv(l: i32) -> vec2<f32> {
    return cc0_layers[u32(l) * 3u + 2u].xy;
}

fn fa_run() -> u32 {
    return u32(frame.copy_step.y);
}

fn fa_probe_on() -> bool {
    return false;
}

fn fa_probe_lod(r: f32) -> f32 {
    return 0.0;
}

fn fa_probe_sample(d: vec3<f32>, lod: f32) -> vec3<f32> {
    return vec3<f32>(0.0);
}

fn fa_glazing(dir: vec3<f32>, world: vec3<f32>, rough: f32) -> vec3<f32> {
    return vec3<f32>(0.0);
}

fn fa_probe_irradiance(n: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(0.0);
}

var<private> fr_sun_vis: f32 = 1.0;
var<private> cg_sky: vec4<f32>;
fn cg_apply(probe: vec3<f32>) -> vec3<f32> {
    return probe;
}

var<private> lm_key_vis: f32 = 1.0;
var<private> lm_rim_vis: f32 = 1.0;
fn lm_kind(flags: u32) -> u32 {
    return 0u;
}

fn lm_fog_depth(m: Material, vd: f32) -> f32 {
    return vd;
}

var<private> sp_sun_vis: f32 = 1.0;
var<private> sp_pond: f32 = 0.0;
var<private> sp_pond_water: f32 = -1.0;
var<private> fitted_coat_light: vec3<f32>;
var<private> fitted_pendant_horizontal: vec3<f32>;
fn porch_lit(base: vec3<f32>, world: vec3<f32>, n: vec3<f32>, v: vec3<f32>, diffuse: vec3<f32>, f0: vec3<f32>, rough: f32) -> vec3<f32> {
    return base;
}

fn pendant_gloss(direct: vec3<f32>, world: vec3<f32>, n: vec3<f32>, v: vec3<f32>, rough: f32) -> vec3<f32> {
    return vec3<f32>(0.0);
}
"#;

pub(crate) fn probe_channel() -> f32 {
    static PROBE: std::sync::OnceLock<f32> = std::sync::OnceLock::new();
    *PROBE.get_or_init(|| {
        std::env::var("EO_LOOK_DEBUG")
            .or_else(|_| std::env::var("EO_AO_DEBUG"))
            .ok()
            .and_then(|v| v.parse::<f32>().ok())
            .unwrap_or(0.0)
    })
}

fn ao_use_source() -> std::borrow::Cow<'static, str> {
    let src = crate::wgsl!("surfaces_ao_use.wgsl");
    if shader_features().gi_visibility {
        std::borrow::Cow::Owned(format!("{}\n{}", crate::wgsl!("gi_visible_bilinear.wgsl"), src))
    } else {
        std::borrow::Cow::Borrowed(src)
    }
}

// The brushed finish needs the draw shader's Surface, absent from standalone passes.
fn look_light_source(rt_gbuf: bool) -> String {
    let mut src = crate::far_wear::city_lights_wgsl(crate::rt_composite::splice_look_light(crate::shader_src::live_wgsl!("look_light.wgsl"), rt_gbuf));
    if shader_features().tree_tone {
        src.push('\n');
        src.push_str(crate::wgsl!("tree_tone.wgsl"));
    }
    if shader_features().brushed_metal_active() {
        src.push('\n');
        src.push_str(crate::wgsl!("brushed.wgsl"));
    }
    src
}

/// Lean base city shader for the street-props module (`props.rs::prop_draw_source`):
/// identical shading to `props_city_source(city_shader_source_variant_probes(Plane, Near, false))`,
/// without the ~16,500 lines of unreachable city/facade/room/landmark/street/house WGSL.
pub fn props_city_base_source() -> String {
    props_base(false)
}

/// Only material draws sample the city's feedback table. The leaf modules
/// compose the same body with an ordinary CC0 header on the shared prop layout.
pub(crate) fn prop_draw_sources(body: &str) -> (String, String) {
    let shared = crate::virtual_texture::shared_city();
    let draw = sf_select_full(body, true, true, true, true, false, WD_ALL, shared, false);
    (props_base(shared), draw)
}

fn props_base(virtual_textures: bool) -> String {
    let raw = format!(
        "{}\n{}\n{}\n{}\n{}\n{}\n{}\n{}\n{}{}\n{}\n{}\n{}{}",
        PROPS_CITY_HEADER_WGSL,
        street_constants_wgsl() + &format!("\nconst SP_POND_DRAIN_M: f32 = {};\n", crate::street_pbr::POND_DRAIN_M),
        look_common_source(),
        look_light_source(false),
        ao_use_source(),
        &crate::far_sun_shade::light_core(crate::shader_src::live_wgsl!("sky_light_core.wgsl")),
        crate::sky_reflect::sky_light_source(false),
        LOOK_EXT_WGSL,
        crate::far_shadow::WGSL,
        shadow_wgsl(ShadowLevels::Near),
        crate::ambient::wgsl(crate::ambient::ShaderLevels::Plane),
        // Street props omit single-probe / screen-reflection / wet-surface shading (`FA_PROBE_SHADER = false`,
        // `SF_SCREEN_REFLECT = false`, `SF_WET_SURFACES = false`); compiling `PG_SHADER = true` into the
        // large `props_draw.wgsl` fragment shader crashes Apple's `AGXMetalG17X` compiler (`XPC_ERROR_CONNECTION_INTERRUPTED`)
        // on `prop-opaque` even with all other features disabled (`tests/props`, `--probe-grid`).
        crate::probe_grid::wgsl(false),
        crate::light_shadow::use_wgsl(shader_features().light_shadows()),
        crate::cc0::wgsl_constants(crate::cc0::scoring_pitch_m()),
    ) + if shader_features().pbr.materials() { crate::wgsl!("pbr_glass.wgsl") } else { "" }
        + if shader_features().pbr.has(crate::brdf::PbrFeatures::MAPS) { crate::wgsl!("gltf_uv_pair.wgsl") } else { "" }
        + if shader_features().pbr.has(crate::brdf::PbrFeatures::MAPS) { crate::wgsl!("gltf_maps.wgsl") } else { "" }
        + if shader_features().pbr.has(crate::brdf::PbrFeatures::MAPS) && crate::pbr_pipeline::material_parallax() { crate::wgsl!("gltf_parallax.wgsl") } else { "" }
        + &crate::garage_lights::consts_wgsl(); // (`--garage-lights`) the constants sky_light.wgsl's garage blocks read (the city's come with the rooms')
    // Street props (trees, signs, lamps) sit outdoors and `prop-cutout` stands at Apple's Metal
    // compiler limit: fold `GL_ENCLOSURE` out so `gl_enclosure_info` is dead-code-eliminated.
    // The two-level lookup interrupts AGXMetalG17X compilation of prop-cutout.
    // Keep CSM there unless the one-level specialization is requested.
    let mut features = shader_features();
    features.virtual_shadow_maps &= !cfg!(target_os = "macos") || features.vsm_compact_receivers;
    // (`--prop-room-light`) the registered rooms' light, as the walls take it (look_light's
    // `iv` code and interior_volumes.wgsl); off, neither is in the props' modules.
    let rooms = crate::props_yards::room_light_active();
    let raw = if rooms { raw + &crate::interior_volumes::wgsl() } else { raw };
    let mut props = with_shader_features(features, || {
        let src = if virtual_textures {
            sf_select_full(&raw, false, false, true, rooms, false, 0, true, false)
        } else if rooms {
            sf_select_full(&raw, false, false, true, true, false, 0, false, false)
        } else {
            sf_select_with(&raw, false, false)
        };
        props_city_source(src)
    });
    if virtual_textures {
        props.push_str(&crate::city_probe::instance_votes::Receiver::Props.shader());
    }
    props.replacen("const GL_ENCLOSURE: bool = true;", "const GL_ENCLOSURE: bool = false;", 1)
}

pub fn city_shader_source_variant_probes(ambient: crate::ambient::ShaderLevels, shadow: ShadowLevels, single_probe: bool) -> String {
    let f = shader_features();
    let streetscape_on = single_probe && shadow != ShadowLevels::Far && (f.street & (STREETSCAPE_LOOK | REAL_SWITCHBACKS) != 0);
    let terrain = single_probe && shadow != ShadowLevels::Far;
    let wd_mask = if terrain { WD_ALL } else { 0 };
    let receiver = if single_probe { CityReceiver::City } else { CityReceiver::Other };
    city_shader_source_variant_ex(ambient, shadow, receiver, f.house && terrain, streetscape_on, single_probe, terrain, wd_mask, terrain, false)
}

// Other analytic-sky users (lawns, rocks, preview models) have independent
// layouts. Only the agent library shares the instance table with props.
#[derive(Clone, Copy, PartialEq)]
enum CityReceiver { City, Agents { forward_phase: bool }, Other, RegionalLawn }

// This receiver has the blade layout, not the city's terrain, decals or
// street features. Keep the primary sun export in its existing lighting hook.
pub(crate) fn regional_lawn_source() -> String {
    city_shader_source_variant_ex(crate::ambient::ShaderLevels::Plane, ShadowLevels::Near,
        CityReceiver::RegionalLawn, false, false, false, false, 0, false, false)
}

pub(crate) fn agent_shader_source(ambient: crate::ambient::ShaderLevels, shadow: ShadowLevels, forward_phase: bool) -> String {
    city_shader_source_variant_ex(ambient, shadow, CityReceiver::Agents { forward_phase }, false, false, false, false, 0, false, false)
}

fn city_shader_source_variant_ex(ambient: crate::ambient::ShaderLevels, shadow: ShadowLevels, receiver: CityReceiver, house_varyings: bool, streetscape_varyings: bool, park_aaa_mask: bool, park_pbr4k: bool, world_decals_mask: u32, terrain: bool, vsm_page_first: bool) -> String {
    // The far layer (`ShadowLevels::Far`: hlod-draw, hlod-trees, hlod-lights) lies past
    // street-level puddle/rain-ring range and stands at Apple's shader compiler's limit.
    // `single_probe` is true for city & far-layer building shaders and false for props/agents,
    // keeping `AAA_BUILDINGS` compiled out of `prop-cutout` and `agents` while keeping
    // `INTERIOR_VOLUMES` active for agents (`props_city_source` strips the tagged IV blocks).
    let single_probe = receiver == CityReceiver::City;
    let weather_fx_floor = single_probe && shadow != ShadowLevels::Far;
    let interior_volumes = shadow != ShadowLevels::Far;
    // Only the opaque terrain draw (including its coarse tiles) shades lawns.
    // In particular, blend-rt shares the city shader but has no terrain and
    // Metal can exhaust its compiler budget before pruning this path.
    let mut features = shader_features();
    features.natural_grass &= terrain && features.nature & NATURE_TURF != 0;
    features.clump_sward &= terrain && features.nature & NATURE_TURF != 0;
    let virtual_textures = match receiver {
        CityReceiver::City => crate::virtual_texture::enabled(),
        CityReceiver::Agents { .. } => crate::virtual_texture::shared_city(),
        CityReceiver::Other | CityReceiver::RegionalLawn => false,
    };
    features.vsm_compact_receivers &= !single_probe;
    features.virtual_shadow_maps &= single_probe || !cfg!(target_os = "macos") || features.vsm_compact_receivers;
    let mut s = with_shader_features(features, || {
        sf_select_receiver(
            &city_shader_parts_ex(ambient, shadow, single_probe, house_varyings, streetscape_varyings, park_pbr4k),
            weather_fx_floor,
            single_probe,
            park_aaa_mask,
            interior_volumes,
            !single_probe && interior_volumes,
            world_decals_mask,
            virtual_textures,
            vsm_page_first,
            receiver,
        )
    });
    if virtual_textures {
        // Keep the material array's runtime length and all existing readers.
        // Park and glTF relief paths use their ordinary channel numbers (0..3).
        s = s.replace("cc0_mats", "vt_materials.entries")
            .replace("// VT_HEIGHT_SAMPLE", "if (channel == 4u) { return cc0_sample_rhm(uv, layer, dx, dy).z; }");
        if matches!(receiver, CityReceiver::Agents { .. }) {
            s.push_str(&crate::city_probe::instance_votes::Receiver::Agents.shader());
        } else {
            s.push_str(&crate::virtual_texture::shader());
        }
    }
    if weather_fx_floor && (shader_features().water_profiles || shader_features().water_waves) {
        s.push_str(&eo_water::profiles::wgsl_constants());
        if shader_features().water_waves {
            s.push_str(&sf_select(crate::wgsl!("lake_waves.wgsl")));
        }
    }
    if ambient == crate::ambient::ShaderLevels::Plane {
        // (`--occluder-light`) the plane-only pipelines (the far layer, the props) keep the
        // stand-in for the blocked sky: on Apple's GPU `hlod-draw` failed to build with the
        // light of what hides the sky in it (r2i1; in r2i3 too, nothing read but the plane),
        // and `prop-cutout` with the test suite's feature set (r2i3, tests/props.rs, in every
        // shape tried, the agents' stand-in set first included), though it built with the
        // round's: XPC_ERROR_CONNECTION_INTERRUPTED.
        s = s.replacen("const SF_OCCLUDER_LIGHT: bool = true;", "const SF_OCCLUDER_LIGHT: bool = false;", 1);
    }
    if !single_probe {
        // `single_probe == false` serves `agents` (vehicles/people) and `props` (trees/furniture/signs):
        // neither ever draws buildings, kit rooms, playable houses, streets, structures, seabed, or
        // far-layer masonry. Folding those dead city-only flags out of `look_light` and shared modules
        // gives `agent-opaque` and `prop-cutout` substantial headroom inside Apple's Metal compiler.
        s = fold_const_false(
            s,
            &[
                "SF_HOUSE",
                "SF_STREET_PBR",
                "SF_MARKET_CORRIDOR_LOOK",
                "SF_STREET_WEAR",
                "SF_STREET_GLARE",
                "SF_STREET_AGGREGATE",
                "SF_PLAZA_SETTS",
                "SF_WALK_RELIEF",
                "SF_STREETSCAPE_LOOK",
                "SF_STREETSCAPE_SEAMS",
                "SF_AGED_SIGNS",
                "SF_REAL_PAVING",
                "SF_STRUCTURE_WEATHER",
                "SF_FACADE_GLASS",
                "SF_FACADE_WEATHER",
                "SF_CANYON_GLASS",
                "SF_FACADE_PATINA",
                "SF_WINDOW_DEPTH",
                "SF_FAR_RELIEF",
                "SF_FAR_FACADE",
                "SF_OFFICE_FLOORS",
                "SF_ROOM_DEPTH",
                "SF_LIT_ROOMS",
                "SF_SHOP_LIGHT",
                "SF_FACADE_CLUTTER",
                "SF_STREET_LIFE",
                "SF_STRUCTURES",
                "SF_SEABED",
                "SF_COVE_SEDIMENT",
                "SF_AAA_BOUNCE",
                "SF_AAA_SKYLINE_FIELD",
                "SF_WINDOW_SUNLIGHT",
                "SF_GLASS_RT",
                "SF_HYBRID_ROOMS",
                if receiver == CityReceiver::RegionalLawn { "" } else { "SF_RT_SHADOWS" },
                "SF_TAA_POLISH",
                "SF_TAAU",
                "SF_RCAS",
                "SF_AUTO_EXP_V2",
                "SF_DOF",
                "SF_MOTION_BLUR",
                "SF_BLOOM_KARIS",
                "SF_MOTION_VECTORS",
                "SF_TSR",
                "SF_GLOBAL_PATINA",
                "SF_OPTICS_PBR",
                "SF_ONE_BRDF",
                "SF_SCAN_COLOUR",
                "SF_HEX_TILING",
                "SF_DETAIL_LAYER",
                "SF_AGE_MODEL",
                "SF_TEXTURE_STREAM",
                "SF_SURFACE_RELIEF",
                "SF_DECALS_BY_CAUSE",
                "SF_TRIM_SHEETS",
                "SF_EDGE_ROUND",
                "SF_ORGANIC_WARP",
                "SF_SMOOTH_UV",
                "SF_TAG_MATERIALS",
                "CC0_WORLD_DECALS",
            ],
        );
    }
    if shadow == ShadowLevels::Far {
        // The far layer (`hlod-draw`, `hlod-trees`, `hlod-lights`) never draws near city streets,
        // kit facades, houses, viaducts, seabed, cascades or screen reflections; folding those
        // dead near-city branches out keeps `hlod-draw` well inside Apple Metal's compiler limit
        // when every round-2 track is enabled together in `--play`.
        s = fold_const_false(s, &[
            "SF_HOUSE",
            "SF_STREET_PBR",
            "SF_STREET_WEAR",
            "SF_STREET_GLARE",
            "SF_STREET_AGGREGATE",
            "SF_PLAZA_SETTS",
            "SF_WALK_RELIEF",
            "SF_MATTE_WHEEL_PATHS",
            "SF_AGED_AGGREGATE",
            "SF_ROAD_WEAR",
            "SF_PAVEMENT_AGE",
            "SF_STREETSCAPE_LOOK",
            "SF_STREETSCAPE_SEAMS",
            "SF_AGED_SIGNS",
            "SF_REAL_PAVING",
            "SF_REAL_SWITCHBACKS",
            "SF_STRUCTURE_WEATHER",
            "SF_CAR_SIGNALS",
            "SF_FACADE_GLASS",
            "SF_FACADE_WEATHER",
            "SF_CANYON_GLASS",
            "SF_FACADE_PATINA",
            "SF_WINDOW_DEPTH",
            "SF_UNIFIED_REFLECT",
            "SF_WINDOW_SUNLIGHT",
            "SF_GLASS_RT",
            "SF_HYBRID_ROOMS",
            "SF_RT_SHADOWS",
            "SF_SOFT_SHADOWS",
            "SF_WET_SURFACES",
            "SF_SCREEN_REFLECT",
            "SF_WET_RELIEF",
            "SF_LAMP_STREAKS",
            "SF_STRUCTURES",
            "SF_TUNNELS",
            "SF_SEABED",
            "SF_COVE_SEDIMENT",
            "SF_SHOP_LIGHT",
            "SF_FACADE_CLUTTER",
            "SF_STREET_LIFE",
            "SF_ROOM_DEPTH",
            "SF_REAR_LAMPS",
            "SF_SIGNAL_SPILL",
            "SF_WIRE_LIGHT",
            "SF_TAA_POLISH",
            "SF_TAAU",
            "SF_RCAS",
            "SF_AUTO_EXP_V2",
            "SF_DOF",
            "SF_MOTION_BLUR",
            "SF_BLOOM_KARIS",
            "SF_MOTION_VECTORS",
            "SF_TSR",
            "SF_INTERIOR_VOLUMES",
            "SF_GLOBAL_PATINA",
            "SF_OPTICS_PBR",
            "SF_ONE_BRDF",
            "SF_SCAN_COLOUR",
            "SF_HEX_TILING",
            "SF_DETAIL_LAYER",
            "SF_AGE_MODEL",
            "SF_TEXTURE_STREAM",
            "SF_SURFACE_RELIEF",
            "SF_DECALS_BY_CAUSE",
            "SF_TRIM_SHEETS",
            "SF_EDGE_ROUND",
            "SF_ORGANIC_WARP",
            "SF_SMOOTH_UV",
            "SF_TAG_MATERIALS",
            "GL_ENCLOSURE",
            "GL_DECK_ON",
            "CC0_WORLD_DECALS",
        ]);
    }
    if single_probe && shadow != ShadowLevels::Far && crate::ambient::terrain_receivers::bound() {
        return crate::ambient::terrain_receivers::draw(s);
    }
    s
}

/// A city shader for objects no interior volume reaches (lib.rs `VolumeClasses`): `iv_count()`
/// is 0, so `iv_eval` gives `iv_empty()`, as it does at every point outside every volume's box,
/// and the compiler folds the volumes' code away. Unchanged without the volumes compiled in.
pub fn volume_free(src: String) -> String {
    const COUNT: &str = "fn iv_count() -> u32 {\n    if (look.lx[20].w < 0.5) {\n        return 0u;\n    }\n    return min(u32(look.lx[20].w + 0.5), IV_MAX_VOLUMES);\n}\n";
    if !src.contains(COUNT) {
        return src;
    }
    src.replacen(COUNT, "fn iv_count() -> u32 {\n    return 0u; // (look.rs `volume_free`) no object this pipeline draws reaches a volume\n}\n", 1)
}

fn city_shader_parts_ex(ambient: crate::ambient::ShaderLevels, shadow: ShadowLevels, single_probe: bool, house_varyings: bool, streetscape_on: bool, park_pbr4k: bool) -> String {
    let f = shader_features();
    // Vehicle modules keep the PT light-loop fade. Their receiver adds
    // its own fs_rtg and activates that fade at the specialized entry.
    let rt_gbuf = f.rt_gi || f.rt_reflect || f.path_trace || (single_probe && f.pt_restir_di) || f.restir_di || f.glass_rt || f.rt_shadows;
    let park_pbr4k_on = f.park_aaa && park_pbr4k && single_probe && shadow != ShadowLevels::Far;
    let parts = format!(
        "{}\n{}\n{}\n{}\n{}\n{}\n{}",
        draw_wgsl_with(house_varyings, streetscape_on), // the playable house's and streetscape's varyings only when active
        street_constants_wgsl(),
        look_common_source(),
        look_light_source(rt_gbuf), // (`--rt-gi`, `--rt-reflect`, `--path-trace`, `--glass-rt`, `--rt-shadows`) the hook, with an option only
        ao_use_source(),
        crate::shader_src::live_wgsl!("facade_age.wgsl"),             // facade
        crate::facade::facade_constants_wgsl()        // facade
    ) + if f.pbr.materials() { crate::wgsl!("pbr_glass.wgsl") } else { "" }
        + if f.pbr.has(crate::brdf::PbrFeatures::MAPS) { crate::wgsl!("gltf_uv_pair.wgsl") } else { "" }
        + if f.pbr.has(crate::brdf::PbrFeatures::MAPS) { crate::wgsl!("gltf_maps.wgsl") } else { "" }
        + if f.pbr.has(crate::brdf::PbrFeatures::MAPS) && crate::pbr_pipeline::material_parallax() { crate::wgsl!("gltf_parallax.wgsl") } else { "" }
        + "\n" + &crate::rooms::wgsl_constants() + &crate::true_sources_rooms::rooms(crate::far_wear::rooms_wgsl(crate::shader_src::live_wgsl!("rooms.wgsl")).into())
        + "\n" + &crate::lamp_glow::wgsl() // (`--no-lamp-glow`)
        + "\n" + &crate::window_openings::wgsl_constants() + crate::shader_src::live_wgsl!("window_openings.wgsl") // (`--open-windows`, `--insect-screens`)
        + "\n" + &crate::far_sun_shade::light_core(crate::shader_src::live_wgsl!("sky_light_core.wgsl")) + "\n" + &crate::sky_reflect::sky_light_source(single_probe && shadow == ShadowLevels::Full) // sky (the reflect track's switches' code out of the props', agents' and far-layer variants, sky_reflect.rs: none has LK_SHADOW_FAR)
        + "\n" + &LOOK_EXT_WGSL // group 1 bindings 12-25
        + &crate::interior_volumes::wgsl() // (`--interior-volumes`) multi-volume descriptors & evaluation (`// sf:INTERIOR_VOLUMES+`)
        + "\n" + &crate::far_shadow::WGSL + &shadow_wgsl(shadow) // the far sun shadow map's lookup and the variant's shadow parts (lighting)
        + "\n" + &crate::ambient::wgsl(ambient) // the ambient volume's sampling (lighting)
        + "\n// sf:AAA_BUILDINGS|UNIFIED_REFLECT+\n" + crate::skyline_field::WGSL + "\n// sf:end\n" // citywide 2.5D skyline field (compiled out in medium / props / agents unless --unified-reflect)
        + &crate::garage_lights::draw_wgsl() // (`--garage-lights`) the lenses' constants (compiled out without them)
        + "\n" + &crate::probe_grid::wgsl(shadow != ShadowLevels::Far) // the probe grid's lookups; the far layer lies past its reach (lighting)
        + "\n" + &crate::light_shadow::use_wgsl(shadow != ShadowLevels::Far && shader_features().light_shadows()) // lamp and headlight shadows; the far layer lies past the lights' clusters, and without the option the test is compiled out (lighting, stage P1)
        + &crate::landmarks::city_wgsl() // landmarks
        + "\n" + crate::shader_src::live_wgsl!("cc0.wgsl") + &crate::cc0::wgsl_constants(crate::cc0::scoring_pitch_m()) + "\n" + crate::age_model::wgsl() + "\n" + crate::far_surface::wgsl() + "\n" + crate::trim_sheet::wgsl() // cc0 + unified age model (`--age-model`) + far surface cache (`--far-surface`) + 4K trim sheets (`--trim-sheets`)
        + &crate::station::wgsl() // (`--subway-art`) the station's textured materials (`// sf:STATION`: out without it)
        + &crate::escalators::wgsl() // (`--subway`) the running escalators' belts (`// sf:ESCALATORS`: out without one)
        + &crate::lift_car::wgsl() // a lift car's finishes (`// sf:LIFT_CAR`: out without a finished car)
        + &crate::park_pbr4k::wgsl(park_pbr4k_on) // true-4K park PBR arrays (bindings 38-40, strictly under sf.park_aaa)
        + &crate::aerial_ground::wgsl() // the open ground's colour from the aerial survey (`--no-aerial-ground`)
        + &if shader_features().natural_ground { crate::farshore::terrain_cover::city_wgsl() } else { String::new() } // (`--natural-ground`) the natural ground's canopy model
        + "\n" + crate::shader_src::live_wgsl!("far_box.wgsl") // the far box's facade
        + if f.natural_grass { crate::wgsl!("grass_field.wgsl") } else { "" }
        + if f.clump_sward { crate::wgsl!("clump_sward.wgsl") } else { "" }
        + &crate::lawn_blades::sward::wgsl() // (`--turf-sward`) the lawn sward's material and presets: nothing without it
        + if shader_features().park_margins { crate::wgsl!("park_margins.wgsl") } else { "\nfn park_margin_sample(p:vec2<f32>) -> vec4<f32> {return vec4<f32>(3.0,9.0,-128.0,0.0); }\n" }
        + if shader_features().park_aerial_ground { crate::wgsl!("park_aerial.wgsl") } else { "\nfn park_observation(p:vec2<f32>, dx:vec2<f32>, dy:vec2<f32>) -> vec4<f32> {return vec4<f32>(0.0); }\n" }
        + "\n" + crate::shader_src::live_wgsl!("park_materials.wgsl") + "\n" + crate::shader_src::live_wgsl!("fitted_finish.wgsl") + "\n" + crate::shader_src::live_wgsl!("window_optics.wgsl") + "\n" + crate::shader_src::live_wgsl!("porch_light.wgsl") // the playable house (`--house-*`; every term behind SF_HOUSE)
        + "\n" + crate::shader_src::live_wgsl!("weathering.wgsl") + &crate::weathering::wgsl() // the weathering level (`--grime`; every term behind it)
        + &crate::pane_weather::wgsl() // (`--pane-weather`) nothing without it
        + "\n" + crate::wgsl!("street_life.wgsl") + &crate::street_life::wgsl() // street life (`--street-life`; every term behind it)
        + "\n" + &crate::one_joint::street(&crate::wgsl!("street_pbr.wgsl")) + &crate::street_pbr::wgsl() // the street's physically based surface (`--street-pbr`; every call behind SF_STREET_PBR)
        + &crate::yards::wgsl() // the rear yards' measured ground (`--yard-detail`; group 0 binding 30)
        + &crate::structures::wgsl() // the grade-separated roads' concrete (draw.wgsl kind 12)
        + &format!("\n// generated by look.rs city_shader_source_variant_probes\nconst FA_PROBE_SHADER: bool = {single_probe};\n") // the single probe's lookups (lighting)
        + CITY_CLASS_ALL_WGSL // every class's surface (draw.wgsl `CITY_CLASS`; `city_shader_source_class` picks one)
        + &if rt_gbuf { crate::rt_composite::use_wgsl_with_local(f.rt_gi || f.path_trace || f.pt_restir_di, f.rt_reflect || f.path_trace || f.pt_restir_di || f.glass_rt, f.rt_shadows, f.pt_restir_di) } else { String::new() } ; // (`--rt-gi`, `--rt-reflect`, `--path-trace`, `--pt-restir-di`, `--restir-di`, `--glass-rt`, `--rt-shadows`) the G-buffer's values and `fs_rtg`, with an option only
    let parts = if rt_gbuf && crate::light_samples::clustered::supported_view() {
        crate::light_samples::clustered::instrument(parts, 1)
    } else { parts };
    // (`--one-lawn`) the lawn's ground as the blades' canopy
    if f.clump_sward && f.nature & NATURE_TURF != 0 && crate::one_lawn::on() { crate::one_lawn::ground(&parts) } else { parts }
}

/// Group 1 bindings 12-18 (the lighting additions' resources). Every shader
/// of a pipeline on `look-bgl` composes it (the city shader above, and the
/// far shore, water, surf and prop wire shaders, which build their own).
pub const LOOK_EXT_WGSL: crate::shader_src::WgslSrc = crate::shader_src::WgslSrc(|| crate::wgsl!("look_ext.wgsl"));

/// look_camera.wgsl with its table's shaper constants (eo-look `tone::camera`),
/// its table and sampler at group 0, bindings 5 and 6 (the post pass's).
pub fn camera_wgsl() -> String {
    camera_wgsl_at(0, 5, 6)
}

/// look_camera.wgsl with its table and sampler at the given group and bindings
/// (another pass that finishes a frame, e.g. the submerged camera, binds
/// `LookGpu::camera_lut` there and calls `finish_camera`).
pub fn camera_wgsl_at(group: u32, lut: u32, sampler: u32) -> String {
    let [mid, lo, inv, n] = camera_look::shaper_uniform();
    crate::shader_src::live_wgsl!("look_camera.wgsl")
        .replace("CAM_GROUP", &group.to_string())
        .replace("CAM_BIND_LUT", &lut.to_string())
        .replace("CAM_BIND_SAMP", &sampler.to_string())
        + &format!("const CAM_LOG2_MID: f32 = {mid:.8};\nconst CAM_LO_EV: f32 = {lo:.8};\nconst CAM_INV_SPAN: f32 = {inv:.8};\nconst CAM_N: f32 = {n:.1};\n")
}

/// The occlusion pass's shader (surfaces_ao.wgsl on the look's common code)
/// and, with `ShaderFeatures::sun_bounce`, the sun bounce's gather
/// (surfaces_ao_sun.wgsl, eo-look `sun_bounce`'s constants); without it a
/// stub that gathers nothing, compiled out with `SF_SUN_BOUNCE`.
pub fn ao_shader_source() -> String {
    // (`--interior-pbr`) the market's close contact occlusion (`// sf:INTERIOR_PBR`) with its code compiled in.
    let mut s = format!("{}\n{}", look_common_source(), sf_select(crate::wgsl!("surfaces_ao.wgsl")));
    if shader_features().interior_volumes_active() {
        s.push_str("\n@group(0) @binding(9) var<storage, read> lx_interiors: array<InteriorVolume>;\n");
        s.push_str(&sf_select(&crate::interior_volumes::wgsl_all()));
    }
    s.push_str(&crate::props::signal_light_ao_wgsl()); // (`--signal-light`) the marked pixels' bound
    let ao_gi_compiled = ao_gi_compiled(shader_features());
    if shader_features().sun_bounce {
        use eo_look::sun_bounce as sb;
        let f = |v: f64| format!("{v:.8}");
        let v3 = |v: [f64; 3]| format!("vec3<f32>({}, {}, {})", f(v[0]), f(v[1]), f(v[2]));
        s.push_str("\n// generated by look.rs ao_shader_source (eo-look sun_bounce)\n");
        s.push_str(&format!("const SB_SAMPLES: i32 = {};\nconst SB_SAMPLES_WITH_HISTORY: i32 = {};\n", sb::SAMPLES, sb::SAMPLES_WITH_HISTORY));
        for (n, v) in [("SB_RADIUS_M", sb::RADIUS_M), ("SB_REACH_M", sb::REACH_M), ("SB_MIN_DIST2", sb::MIN_DIST2_M2), ("SB_GROUND_COS", sb::GROUND_COS), ("SB_MIN_SUN_COS", sb::MIN_SUN_COS), ("SB_GOLDEN_ANGLE", sb::GOLDEN_ANGLE), ("SB_MAX_SLOPE", sb::MAX_SLOPE)] {
            s.push_str(&format!("const {n}: f32 = {};\n", f(v)));
        }
        s.push_str(&format!("const SB_WALL_ALBEDO: vec3<f32> = {};\n", v3(sb::WALL_ALBEDO)));
        // (`--bounce-color`, `// sf:BOUNCE_COLOR+`) ring 1's albedo layer at `B_AO_FAR_ALBEDO`; without it the file as it was
        s.push_str(&sf_select(crate::wgsl!("surfaces_ao_sun.wgsl")));
    } else {
        s.push_str("\nfn ao_sun_bounce(world: vec3<f32>, n: vec3<f32>, rot: f32, jit: f32, near: bool) -> vec3<f32> {\n    return vec3<f32>(0.0);\n}\n");
        if ao_gi_compiled {
            s.push_str("var<private> sb_near_m: f32 = AO_RADIUS_M;\nvar<private> sb_samples: i32 = 0;\nconst SB_SAMPLES_WITH_HISTORY: i32 = 0;\n");
        }
    }
    s.push_str(&crate::canopy::wgsl()); // (`--canopy-light`) the crowns over the ground (canopy.rs), with the switch only
    if ao_gi_compiled {
        // (`--screen-gi` / `--station-gi`) the gather (eo-look `screen_gi`'s constants).
        s.push_str(&gi_constants());
        if shader_features().gi_visibility {
            s.push_str(crate::wgsl!("gi_visible_bilinear.wgsl"));
        }
        s.push_str(&sf_select(crate::wgsl!("surfaces_ao_gi.wgsl")));
    }
    s
}

/// (`--screen-gi` / `--station-gi` / `--global-gi`) whether the occlusion module compiles the
/// visibility-bitmask SSGI gather (`ao_gi_main`) and `LookGpu` builds its gather/filter pipelines.
fn ao_gi_compiled(f: ShaderFeatures) -> bool {
    f.screen_gi || f.station_patina || f.global_gi
}

/// (`--screen-gi`) eo-look `screen_gi`'s constants for the gather and the filter.
fn gi_constants() -> String {
    use eo_look::screen_gi as g;
    let f = |v: f64| format!("{v:.8}");
    let mut s = String::from("\n// generated by look.rs gi_constants (eo-look screen_gi)\n");
    s.push_str(&format!("const GI_SLICES: u32 = {}u;\nconst GI_STEPS: u32 = {}u;\nconst GI_SECTORS: u32 = {}u;\n", g::SLICES, g::STEPS, g::SECTORS));
    for (n, v) in [
        ("GI_RADIUS_M", g::RADIUS_M),
        ("GI_MAX_REACH_SHARE", g::MAX_REACH_SHARE),
        ("GI_THICKNESS_M", g::THICKNESS_M),
        ("GI_THICKNESS_PER_M", g::THICKNESS_PER_M),
        ("GI_THICKNESS_SHARE", g::THICKNESS_SHARE),
        ("GI_HISTORY_WEIGHT", g::HISTORY_WEIGHT),
        ("GI_FILTER_PLANE_M", g::FILTER_PLANE_M),
        ("GI_FILTER_PLANE_REL", g::FILTER_PLANE_REL),
        ("GI_MAX_DIFFUSE_ALBEDO", g::MAX_DIFFUSE_ALBEDO),
    ] {
        s.push_str(&format!("const {n}: f32 = {};\n", f(v)));
    }
    s
}

/// (`--screen-gi`) the occlusion pass's spatial filter (its own module).
pub fn ao_gi_filter_source() -> String {
    let body = sf_select(crate::wgsl!("surfaces_ao_gi_filter.wgsl"));
    if shader_features().drs {
        let decl = if body.contains("var<uniform> look:") {
            ""
        } else {
            "@group(0) @binding(3) var<uniform> look: Look;\n"
        };
        format!("{}\n{decl}{}\n{body}", look_common_source(), gi_constants())
    } else {
        format!("{}\n{body}", gi_constants())
    }
}

/// The dome's source (inside the city pass): the common look source, (`--urban-sky`) the stars'
/// constants, look_sky.wgsl with the frame's features, and (`--night-sky`) night_sky.wgsl.
pub(crate) fn sky_dome_source() -> String {
    format!("{}\n{}\n{}{}", look_common_source(), crate::sky::urban_sky_wgsl(), sf_select(crate::shader_src::live_wgsl!("look_sky.wgsl")), crate::sky::night_sky_wgsl())
}

/// The dome's pipeline (inside the city pass: its targets and sample count), from the sources in force.
fn sky_pipeline_make(device: &wgpu::Device, layout: &wgpu::PipelineLayout, sample_count: u32, debug_ids: bool) -> wgpu::RenderPipeline {
    let sky_src = sky_dome_source(); // (`--urban-sky`) the stars' constants
    let sky_module = crate::pipeline_threads::module(&device, Some("look_sky.wgsl"), &sky_src);
    let hdr_target = wgpu::ColorTargetState { format: HDR_FORMAT, blend: None, write_mask: wgpu::ColorWrites::ALL };
    let ids_target = wgpu::ColorTargetState { format: crate::IDS_FORMAT, blend: None, write_mask: wgpu::ColorWrites::empty() };
    let sky_targets_ids = [Some(hdr_target.clone()), Some(ids_target)];
    let sky_targets = [Some(hdr_target)];
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("sky"),
        layout: Some(layout),
        vertex: wgpu::VertexState { module: &sky_module, entry_point: Some("sky_vs"), compilation_options: Default::default(), buffers: &[] },
        primitive: Default::default(),
        depth_stencil: Some(wgpu::DepthStencilState {
            format: crate::DEPTH_FORMAT,
            depth_write_enabled: Some(false),
            depth_compare: Some(wgpu::CompareFunction::GreaterEqual),
            stencil: Default::default(),
            bias: Default::default(),
        }),
        multisample: wgpu::MultisampleState { count: sample_count, ..Default::default() },
        fragment: Some(wgpu::FragmentState {
            module: &sky_module,
            entry_point: Some(if debug_ids { "sky_fs_ids" } else { "sky_fs" }),
            compilation_options: Default::default(),
            targets: if debug_ids { &sky_targets_ids } else { &sky_targets },
        }),
        multiview_mask: None,
        cache: None,
    })
}

/// A full-screen pass writing the output format (post, the photo finish, the cinematic pass).
fn screen_pipeline_make(device: &wgpu::Device, layout: &wgpu::PipelineLayout, label: &str, src: String, vs: &str, fs: &str, format: wgpu::TextureFormat) -> wgpu::RenderPipeline {
    let module = crate::pipeline_threads::module(&device, Some(label), &src);
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some(label),
        layout: Some(layout),
        vertex: wgpu::VertexState { module: &module, entry_point: Some(vs), compilation_options: Default::default(), buffers: &[] },
        primitive: Default::default(),
        depth_stencil: None,
        multisample: Default::default(),
        fragment: Some(wgpu::FragmentState {
            module: &module,
            entry_point: Some(fs),
            compilation_options: Default::default(),
            targets: &[Some(wgpu::ColorTargetState { format, blend: None, write_mask: wgpu::ColorWrites::ALL })],
        }),
        multiview_mask: None,
        cache: None,
    })
}

/// The post pass's pipeline, from the sources in force.
fn post_pipeline_make(device: &wgpu::Device, layout: &wgpu::PipelineLayout, format: wgpu::TextureFormat) -> wgpu::RenderPipeline {
    let post_src = format!("{}\n{}\n{}\n{}", look_common_source(), DISPLAY_SHADER, camera_wgsl(), crate::wgsl!("look_post.wgsl"));
    screen_pipeline_make(device, layout, "post", post_src, "post_vs", "post_fs", format)
}

/// look_shadow_cull.wgsl, as the sun casters' cull compiles it.
fn shadow_cull_source(model_lods: bool, views: bool) -> String {
    let src = crate::model_lods::shadow_source(crate::wgsl!("look_shadow_cull.wgsl").to_string(), model_lods);
    if views && !model_lods { crate::cluster_geometry::shared::views::shadow(src) } else { src }
}

/// The sun casters' depth pipelines (plain, slope bias) over `layout`, from the sources in force.
pub(crate) mod shadow_cutouts;

fn shadow_depth_make(device: &wgpu::Device, layout: &wgpu::PipelineLayout, vertex_stride: u64, uv_pairs: Option<u32>) -> [wgpu::RenderPipeline; 2] {
    let masks = uv_pairs.is_some();
    let depth_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("look_shadow_draw.wgsl"),
        source: wgpu::ShaderSource::Wgsl(if let Some(pairs) = uv_pairs {
            format!("{}\nconst SUN_MASK_BITS: u32 = {}u;\nconst SUN_BLEND_BIT: u32 = {}u;\nconst SUN_UV_PAIRS: u32 = {pairs}u;\nconst SUN_APERTURE_PROFILE: f32 = {:?};\n{}\n{}",
                crate::wgsl!("look_shadow_draw.wgsl"), crate::authored::F_UV0_MAPS | crate::authored::F_ALPHA_MASK,
                crate::authored::F_BLEND, crate::authored::APERTURE_PROFILE, crate::wgsl!("look_shadow_mask.wgsl"), crate::wgsl!("gltf_uv_pair.wgsl")).into()
        } else {
            crate::wgsl!("look_shadow_draw.wgsl").into()
        }),
    });
    let pos_only = [wgpu::VertexAttribute { format: wgpu::VertexFormat::Float32x3, offset: 0, shader_location: 0 }];
    let with_uv = [pos_only[0], wgpu::VertexAttribute {
        format: wgpu::VertexFormat::Uint32, offset: std::mem::offset_of!(crate::scene::Vertex, color) as u64, shader_location: 1,
    }];
    let depth_with = |label: &str, bias: wgpu::DepthBiasState| {
        device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some(label),
            layout: Some(layout),
            vertex: wgpu::VertexState {
                module: &depth_module,
                entry_point: Some(if masks { "shadow_mask_vs" } else { "shadow_vs" }),
                compilation_options: Default::default(),
                buffers: &[Some(wgpu::VertexBufferLayout { array_stride: vertex_stride, step_mode: wgpu::VertexStepMode::Vertex, attributes: if masks { &with_uv } else { &pos_only } })],
            },
            primitive: wgpu::PrimitiveState { topology: wgpu::PrimitiveTopology::TriangleList, cull_mode: None, ..Default::default() },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: SHADOW_FORMAT,
                depth_write_enabled: Some(true),
                depth_compare: Some(wgpu::CompareFunction::Less),
                stencil: Default::default(),
                bias,
            }),
            multisample: Default::default(),
            fragment: masks.then_some(wgpu::FragmentState {
                module: &depth_module, entry_point: Some("shadow_mask_fs"), compilation_options: Default::default(), targets: &[],
            }),
            multiview_mask: None,
            cache: None,
        })
    };
    [depth_with("shadow-depth", Default::default()), depth_with("shadow-depth (slope bias)", wgpu::DepthBiasState { constant: 0, slope_scale: SLOPE_BIAS_SCALE, clamp: SLOPE_BIAS_CLAMP })]
}

/// (the resident lab) The sky's and the full-screen passes' pipelines, built together: the
/// dome, post, and (when the look has them) the photo finish's and the cinematic pass's.
pub(crate) struct LabLookPipes {
    sky: wgpu::RenderPipeline,
    post: wgpu::RenderPipeline,
    photo: Option<wgpu::RenderPipeline>,
    cine: Option<wgpu::RenderPipeline>,
    /// the occlusion and bounce compute, (`--screen-gi`) its gather and filter, the sky's own (sky.rs).
    ao: wgpu::ComputePipeline,
    ao_gi: Option<[wgpu::ComputePipeline; 2]>,
    sky_gpu: Option<crate::sky::LabSkyPipes>,
    /// the sun casters' cull and depth (plain, slope bias).
    shadow_cull: wgpu::ComputePipeline,
    shadow_depth: [wgpu::RenderPipeline; 2],
}

impl LookGpu {
    /// (the resident lab) The sky's and the post passes' pipelines built again from the shader
    /// sources in force, under the features the look was made with and over its own layouts.
    pub(crate) fn lab_pipes_build(&self, device: &wgpu::Device, sample_count: u32, debug_ids: bool) -> LabLookPipes {
        with_shader_features(self.compiled, || {
            let layout = |p: &wgpu::RenderPipeline, label: &str| {
                device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some(label), bind_group_layouts: &[Some(&p.get_bind_group_layout(0))], immediate_size: 0 })
            };
            let f = self.output_format;
            let ao_gi;
            LabLookPipes {
                sky: sky_pipeline_make(device, &layout(&self.sky_pipeline, "sky-layout"), sample_count, debug_ids),
                post: post_pipeline_make(device, &layout(&self.post_pipeline, "post-layout"), f),
                photo: self.photo.as_ref().map(|p| screen_pipeline_make(device, &layout(&p.pipeline, "photo-layout"), "post-photo", crate::photo::shader_source(), "photo_vs", "photo_fs", f)),
                cine: self.cine.as_ref().map(|c| screen_pipeline_make(device, &layout(&c.pipeline, "cine-layout"), "post-cine", crate::cine_post::shader_source(), "photo_vs", "cine_fs", f)),
                ao: {
                    let m = crate::pipeline_threads::module(&device, Some("surfaces_ao.wgsl"), &ao_shader_source());
                    let compute = |bgl: &wgpu::BindGroupLayout, m: &wgpu::ShaderModule, e: &str| {
                        let l = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some(e), bind_group_layouts: &[Some(bgl)], immediate_size: 0 });
                        device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor { label: Some(e), layout: Some(&l), module: m, entry_point: Some(e), compilation_options: Default::default(), cache: None })
                    };
                    ao_gi = self.ao_gi.as_ref().map(|g| {
                        let fm = crate::pipeline_threads::module(&device, Some("surfaces_ao_gi_filter.wgsl"), &ao_gi_filter_source());
                        [compute(&g.gather_bgl, &m, "ao_gi_main"), compute(&g.filter_bgl, &fm, "ao_gi_filter")]
                    });
                    compute(&self.ao_bgl, &m, "ao_main")
                },
                ao_gi,
                sky_gpu: self.sky.lab_pipes_build(),
                shadow_cull: crate::lab::compute_again(device, &self.cull_pipeline, 1, "look_shadow_cull.wgsl", SourceCapture(self.shadow_counters.size() > (SHADOW_COUNTER_WORDS * 4) as u64)
                    .shader(shadow_cull_source(self.model_lods.is_some(), self.cluster_views), true), "shadow_cull"),
                shadow_depth: {
                    let bgl = self.depth_pipeline.get_bind_group_layout(0);
                    let l = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("shadow-depth-layout"), bind_group_layouts: &[Some(&bgl)], immediate_size: 0 });
                    shadow_depth_make(device, &l, std::mem::size_of::<crate::scene::Vertex>() as u64, self.shadow_uv_pairs)
                },
            }
        })
    }

    /// (the resident lab) Draw with `p` from now on (a photo or cinematic pipeline only where the
    /// look has that pass); returns the pipelines drawn with until now.
    pub(crate) fn lab_pipes_swap(&mut self, p: LabLookPipes) -> LabLookPipes {
        use std::mem::replace as r;
        LabLookPipes {
            sky: r(&mut self.sky_pipeline, p.sky),
            post: r(&mut self.post_pipeline, p.post),
            photo: match (p.photo, self.photo.as_mut()) {
                (Some(n), Some(g)) => Some(r(&mut g.pipeline, n)),
                _ => None,
            },
            cine: match (p.cine, self.cine.as_mut()) {
                (Some(n), Some(g)) => Some(r(&mut g.pipeline, n)),
                _ => None,
            },
            ao: r(&mut self.ao_pipeline, p.ao),
            ao_gi: match (p.ao_gi, self.ao_gi.as_mut()) {
                (Some([a, b]), Some(g)) => Some([r(&mut g.gather, a), r(&mut g.filter, b)]),
                _ => None,
            },
            sky_gpu: p.sky_gpu.map(|s| self.sky.lab_pipes_swap(s)),
            shadow_cull: r(&mut self.cull_pipeline, p.shadow_cull),
            shadow_depth: {
                let [a, b] = p.shadow_depth;
                [r(&mut self.depth_pipeline, a), r(&mut self.depth_pipeline_sloped, b)]
            },
        }
    }
}

/// look_common.wgsl with (surfaces) the street field's constants (GF_*), from
/// eo-look's `GroundField` (data/ground-field.json, the JS DEFAULT_GROUND_FIELD).
pub fn look_common_source() -> String {
    let g = eo_look::ground_field::GroundField::get();
    let f = |v: f64| format!("{v:.8}");
    let v3 = |v: [f64; 3]| format!("vec3<f32>({}, {}, {})", f(v[0]), f(v[1]), f(v[2]));
    let consts = [
        ("GF_S_KERB", "f32", f(g.s_kerb)),
        ("GF_S_FAR_KERB", "f32", f(g.s_far_kerb)),
        ("GF_S_FAR_WALK", "f32", f(g.s_far_walk)),
        ("GF_AXIS", "vec2<f32>", format!("vec2<f32>({}, {})", f(g.axis[0]), f(g.axis[1]))),
        ("GF_CROSS_SHARE", "f32", f(g.cross_share)),
        ("GF_ROAD_RATIO", "f32", f(g.road_ratio)),
        ("GF_WALL_RATIO", "f32", f(g.wall_ratio)),
        ("GF_ROAD_TINT", "vec3<f32>", v3(g.road_tint)),
        ("GF_WALL_TINT", "vec3<f32>", v3(g.wall_tint)),
        ("GF_SPEC_MAX", "f32", f(g.spec_max)),
        ("GF_WALLED_SHARE", "f32", f(g.walled_share)),
        ("GF_CLUTTER", "f32", f(g.clutter)),
        ("GF_CLUTTER_SIN", "f32", f(g.clutter_sin)),
        ("GF_SHARPNESS", "f32", f(g.sharpness)),
        ("GF_POOL_COLOR", "vec3<f32>", v3(g.pool_color)),
        ("GF_SPILL_COLOR", "vec3<f32>", v3(g.spill_color)),
    ];
    let mut s = crate::true_sources::enforced(crate::transport::plan().specialize(sf_select(crate::shader_src::live_wgsl!("look_common.wgsl"))), crate::true_sources::on());
    s.push_str("\n// generated by look.rs look_common_source (eo-look GroundField)\n");
    for (n, t, v) in consts {
        s.push_str(&format!("const {n}: {t} = {v};\n"));
    }
    let sky_text = crate::shader_src::live_wgsl!("sky_common.wgsl");
    let sky_common = crate::sky::night_sky_common(sky_text); // sky (`--night-sky`: + the uniform's glow_c, glow_l)
    s.push_str(&crate::sky::drs_sky_common(&sky_common)); // (`--dynamic-res`: + the uniform's drs)
    let dolores_optics = dolores_optics_enabled();
    if dolores_optics {
        // (`--dolores-optics`) luminous daytime California sky & coastal 2-4 km aerial perspective
        // haze (`AT_RAY` feeds `vol_aerial`/cloud/wire haze only; LUT passes read raw `sky_atmo.wgsl`).
        let atmo = crate::shader_src::live_wgsl!("sky_atmo.wgsl")
            .replacen("const AT_DAY_OPTICS: f32 = 0.0;", "const AT_DAY_OPTICS: f32 = 1.0;", 1)
            .replacen(
                "const AT_RAY: vec3<f32> = vec3<f32>(5.802e-3, 13.558e-3, 33.1e-3);",
                "const AT_RAY: vec3<f32> = vec3<f32>(22.0e-3, 46.0e-3, 92.0e-3);",
                1,
            );
        s.push_str(&atmo);
    } else {
        s.push_str(crate::shader_src::live_wgsl!("sky_atmo.wgsl")); // the atmosphere tables' sampling helpers
    }
    s.push_str(&crate::sky::sea_wgsl()); // sky
    let sf = shader_features();
    s.push_str(&sf.wgsl()); // the features compiled in (stage P1)
    if sf.physical_materials {
        s.push_str(&sf_select(crate::wgsl!("finish.wgsl")));
    }
    if sf.continuous_surfaces || sf.physical_materials {
        s.push_str(crate::wgsl!("surface_frame.wgsl"));
    }
    if crate::pbr_pipeline::material_parallax() {
        s.push_str(crate::wgsl!("parallax.wgsl"));
    }
    if sf.cladding_finish {
        s.push_str(crate::wgsl!("cladding.wgsl"));
    }
    s.push_str(&format!("const SF_DOLORES_OPTICS: bool = {dolores_optics};\n"));
    // (`--aged-signs` with `--gas-station`) the UV0 signs' coastal weathering; the streetscape's
    // weathered signage is `SF_AGED_SIGNS` (`ShaderFeatures::street` `AGED_SIGNS`), a pass of its own
    let aged_signs = aged_signs_enabled() && sf.supermarket;
    s.push_str(&format!("const SF_COASTAL_AGED_SIGNS: bool = {aged_signs};\n"));
    let garage_cinematic = crate::garage_lights::cinematic() && (sf.garage_lights || eo_kit::garages::registry().is_some());
    s.push_str(&format!("const SF_GARAGE_CINEMATIC: bool = {garage_cinematic};\n"));
    let garage_grime = eo_kit::garages::grime_flag() && (sf.garage_lights || eo_kit::garages::registry().is_some());
    s.push_str(&format!("const SF_GARAGE_GRIME: bool = {garage_grime};\n"));
    let ref_lookdev = crate::garage_lights::ref_lookdev();
    s.push_str(&format!("const SF_REF_LOOKDEV: bool = {ref_lookdev};\n"));
    crate::light_env::log_if_active();
    s.push_str(&crate::light_env::wgsl_consts());
    s.push_str(crate::wgsl!("landmarks_deck.wgsl")); // the landmark decks' room and the player's contact occlusion (`SF_LANDMARK_ACCESS`)
    s
}

/// the mean linear albedo (luminance) the walk concrete is drawn at:
/// weathered Portland-cement concrete, the measured 0.20-0.30 band of the
/// Lawrence Berkeley National Laboratory Heat Island Group's pavement albedo
/// survey (new concrete 0.35-0.45, falling to 0.20-0.30 as it weathers and
/// soils), at the band's top for a swept city footway. The JS draws its
/// footway at the sidewalk tint x the concrete tile's 0.456, a mean of 0.389:
/// new concrete, and the sunlit walk delivered near white (sRGB 219, 202, 185
/// at 11 h) with its scored joints in the tone curve's shoulder. A documented
/// departure from the JS (owner direction 2026-11-14: physical reference
/// values where the JS is the weaker reference).
pub const CONCRETE_AGED_ALBEDO: f64 = 0.30;

/// the fold that takes the mean JS footway (sidewalk tint x 0.456) to
/// `CONCRETE_AGED_ALBEDO`; applied to every walk-concrete class (footway,
/// kerb top, ramp, kerb face) in the street shader.
pub fn concrete_aged_fold() -> f64 {
    let m = eo_street::material::StreetMaterial::get();
    let t = m.tint("sidewalk").map(|v| eo_look::math::srgb_to_linear(v as f64 / 255.0) * m.concrete_base_mean_linear);
    let luma = 0.2126 * t[0] + 0.7152 * t[1] + 0.0722 * t[2];
    (CONCRETE_AGED_ALBEDO / luma).min(1.0)
}

/// the JS street material numbers (eo-street/data/street-material.json)
/// as WGSL constants for `street_surface` in draw.wgsl.
pub fn street_constants_wgsl() -> String {
    let m = eo_street::material::StreetMaterial::get();
    let (a, c) = (&m.pbr_sets.carriageway, &m.pbr_sets.concrete);
    let g = a.aggregate.as_ref().expect("carriageway aggregate tap");
    let sh = &m.shading;
    let f = |v: f64| format!("{:.6}", v);
    let v2 = |v: [f64; 2]| format!("vec2<f32>({}, {})", f(v[0]), f(v[1]));
    let v3 = |v: [f64; 3]| format!("vec3<f32>({}, {}, {})", f(v[0]), f(v[1]), f(v[2]));
    let rough = |k: &str| m.roughness.get(k).copied().unwrap_or(0.9);
    let base = a.base_mean_linear.unwrap_or([1.0; 3]);
    let mut s = String::from("// generated by look.rs street_constants_wgsl from eo-street/data/street-material.json\n");
    let mut c_ = |name: &str, ty: &str, val: String| s.push_str(&format!("const {name}: {ty} = {val};\n"));
    for (p, set) in [("ASPHALT", a), ("CONCRETE", c)] {
        let tile = if p == "CONCRETE" { sh.concrete_scan_period_m } else { set.tile_metres };
        c_(&format!("ST_{p}_TILE"), "f32", f(tile));
        c_(&format!("ST_{p}_MEAN"), "vec3<f32>", v3(set.mean_linear));
        c_(&format!("ST_{p}_CONTRAST"), "f32", f(set.albedo_contrast));
        c_(&format!("ST_{p}_FAR_CONTRAST"), "f32", f(set.far_contrast));
        c_(&format!("ST_{p}_NEAR"), "f32", f(set.detail_near_m));
        c_(&format!("ST_{p}_FAR"), "f32", f(set.detail_far_m));
        c_(&format!("ST_{p}_ALBEDO_CLAMP"), "vec2<f32>", v2(set.albedo_clamp));
        c_(&format!("ST_{p}_ROUGH_GAIN"), "f32", f(set.roughness_gain));
        c_(&format!("ST_{p}_ROUGH_CLAMP"), "vec2<f32>", v2(set.roughness_clamp));
        c_(&format!("ST_{p}_MEAN_ROUGH"), "f32", f(set.mean_roughness));
        c_(&format!("ST_{p}_MEAN_AO"), "f32", f(set.mean_ao));
        c_(&format!("ST_{p}_AO_STRENGTH"), "f32", f(set.ao_strength));
        c_(&format!("ST_{p}_NORMAL"), "f32", f(set.normal_strength));
    }
    c_("ST_ASPHALT_ROUGHNESS", "f32", f(rough("carriageway")));
    c_("ST_CONCRETE_ROUGHNESS", "f32", f(rough("concrete")));
    c_("ST_PAINT_ROUGHNESS", "f32", f(rough("markings")));
    // The asphalt's base fold is a neutral triple in the JS ([0.44, 0.44, 0.44]).
    c_("ST_ASPHALT_BASE", "vec3<f32>", v3(base));
    // x the aged-concrete fold (see `concrete_aged_fold`).
    c_("ST_CONCRETE_BASE", "f32", f(m.concrete_base_mean_linear * concrete_aged_fold()));
    c_("TRUE_ROOFS", "bool", eo_kit::roof_measured::true_roofs().to_string()); // (`--true-roofs`, cc0.wgsl's flat-roof detail)
    // (`--garage-aprons`) the apron's own pour, by its colour (eo-street `GARAGE_APRON_RGB`).
    c_("GARAGE_APRONS", "bool", eo_street::street_dress::garage_aprons().to_string());
    let apron = eo_street::street_dress::GARAGE_APRON_RGB.map(|v| eo_look::math::srgb_to_linear(v as f64 / 255.0));
    c_("GARAGE_APRON_TINT", "vec3<f32>", format!("vec3<f32>({:.6}, {:.6}, {:.6})", apron[0], apron[1], apron[2]));
    c_("PAVE_WEAR", "bool", crate::surface_wear::pave_wear().to_string()); // (`--pave-wear`, cc0.wgsl `pv_wear`)
    c_("ROAD_AGE", "bool", crate::surface_wear::road_age().to_string()); // (`--road-age`, cc0.wgsl `ra_road`)
    c_("IRON_COVERS", "bool", crate::surface_wear::iron_covers().to_string()); // (`--iron-covers`, cc0.wgsl DK_MANHOLE)
    c_("STUCCO_AGE", "bool", crate::surface_wear::stucco_age().to_string()); // (`--stucco-age`, cc0.wgsl `sa_stucco`)
    c_("ST_AGG_TILE", "f32", f(g.tile_metres));
    c_("ST_AGG_CONTRAST", "f32", f(g.albedo_contrast));
    c_("ST_AGG_FAR_CONTRAST", "f32", f(g.far_contrast));
    c_("ST_AGG_NEAR", "f32", f(g.near_m));
    c_("ST_AGG_FAR", "f32", f(g.far_m));
    c_("ST_AGG_ALBEDO_CLAMP", "vec2<f32>", v2(g.albedo_clamp));
    c_("ST_AGG_ROUGH_GAIN", "f32", f(g.roughness_gain));
    c_("ST_AGG_ROUGH_CLAMP", "vec2<f32>", v2(g.roughness_clamp));
    c_("ST_AGG_NORMAL", "f32", f(g.normal_strength));
    c_("ST_AGG_RELIEF_NEAR", "f32", f(g.relief_near_m));
    c_("ST_AGG_RELIEF_FAR", "f32", f(g.relief_far_m));
    let pt = a.patch.as_ref().expect("carriageway patch");
    c_("ST_PATCH_FREQ", "f32", f(pt.frequency));
    c_("ST_PATCH_PHASE", "f32", f(pt.phase));
    c_("ST_PATCH_START", "f32", f(pt.start));
    c_("ST_PATCH_FULL", "f32", f(pt.full));
    c_("ST_PATCH_SCALE", "f32", f(pt.scale));
    c_("ST_PATCH_OFFSET", "vec2<f32>", v2(pt.offset));
    c_("ST_PATCH_TONE", "f32", f(pt.tone));
    c_("ST_PATCH_ROUGH", "f32", f(pt.roughness));
    c_("ST_MACRO_COARSE", "f32", f(sh.macro_coarse));
    c_("ST_MACRO_FINE", "f32", f(sh.macro_fine));
    c_("ST_MACRO_AMPLITUDE", "f32", f(sh.macro_amplitude));
    c_("ST_CROSS_FALL_DARKEN", "f32", f(sh.cross_fall_darken));
    c_("ST_CROSS_FALL_REACH", "f32", f(sh.cross_fall_reach_m));
    c_("ST_SILT_REACH", "f32", f(sh.gutter_silt_reach_m));
    c_("ST_SILT_DARKEN", "f32", f(sh.gutter_silt_darken));
    c_("ST_GUTTER_POUR_SILT", "f32", f(sh.gutter_pan_pour_silt));
    c_("ST_GUTTER_WIDTH", "f32", f(m.gutter_width));
    c_("ST_INLET_DROP", "f32", f(crate::street_pbr::GUTTER_DIP_M));
    // A rendering cut-off, not a JS number: 400 m is past every range fade
    // (`detailFarM` 110, aggregate `farM` 85), where a 3 m scan tile is
    // smaller than a pixel and its mip chain has averaged it to the mean.
    c_("ST_SCAN_CUTOFF_M", "f32", f(400.0));
    c_("ST_ENV_PAINTED_METAL", "f32", f(m.env_base.get("painted-metal").copied().unwrap_or(0.9)));
    s
}

pub struct LookInit<'a> {
    pub object_buf: &'a wgpu::Buffer,
    pub group_buf: &'a wgpu::Buffer,
    pub object_count: u32,
    pub compact: bool,
    /// The count emulation (no MULTI_DRAW_INDIRECT_COUNT): the cascades' lists are registered in it.
    pub counts: Option<std::sync::Arc<crate::counted::Counts>>,
    /// The bounded draws (`--bounded-draws`): the cascades' lists take their
    /// bounds from the guards the shadow cull counts instead (bounds.rs).
    pub bounded: bool,
    pub output_format: wgpu::TextureFormat,
    pub sample_count: u32,
    pub debug_ids: bool,
    /// Bytes per vertex of the shared vertex buffer (position f32x3 first).
    pub vertex_stride: u64,
}

/// a half-resolution occlusion target (storage-written, sampled).
fn ao_texture(device: &wgpu::Device, format: wgpu::TextureFormat, size: (u32, u32)) -> wgpu::TextureView {
    ao_texture_with(device, format, size, wgpu::TextureUsages::empty())
}

/// An occlusion target with `extra` usages besides storage and sampling (`--screen-gi`'s copies).
fn ao_texture_with(device: &wgpu::Device, format: wgpu::TextureFormat, size: (u32, u32), extra: wgpu::TextureUsages) -> wgpu::TextureView {
    device
        .create_texture(&wgpu::TextureDescriptor {
            label: Some("ao"),
            size: wgpu::Extent3d { width: size.0, height: size.1, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING | extra,
            view_formats: &[],
        })
        .create_view(&Default::default())
}

fn shadow_texture(device: &wgpu::Device, size: u32, pages: bool, readable: bool) -> (Vec<wgpu::TextureView>, wgpu::TextureView, u64) {
    let count = CASCADES as u32 + u32::from(pages);
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("sun-shadow-cascades"),
        size: wgpu::Extent3d { width: size, height: size, depth_or_array_layers: count },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: SHADOW_FORMAT,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING
            | if readable { wgpu::TextureUsages::COPY_SRC } else { wgpu::TextureUsages::empty() },
        view_formats: &[],
    });
    let layers = (0..count)
        .map(|l| {
            tex.create_view(&wgpu::TextureViewDescriptor {
                dimension: Some(wgpu::TextureViewDimension::D2),
                base_array_layer: l,
                array_layer_count: Some(1),
                ..Default::default()
            })
        })
        .collect();
    let array = tex.create_view(&wgpu::TextureViewDescriptor { dimension: Some(wgpu::TextureViewDimension::D2Array), ..Default::default() });
    (layers, array, size as u64 * size as u64 * 2 * u64::from(count))
}

// The rig's second directional light represents open sky opposite the
// key. Convert the remaining share once on a copy of the frame, like
// eo_sky::frame::apply_cinematic_fill. An open, horizontal grey card
// receives the same diffuse irradiance. The sky lobe is occluded and
// can't generate a second solar highlight. Do not reinstate fill which
// was explicitly disabled. Physical clear daylight already has zero rim.
fn source_light_frame(f: &mut LookFrame, rim_disabled: bool) {
    if !rim_disabled {
        let up = f.rim_dir[1].max(0.0);
        for (sky, rim) in f.hemi_sky.iter_mut().zip(f.rim) {
            *sky += rim * up;
        }
    }
    f.rim = [0.0; 3];
}

impl LookGpu {
    /// Peak linear output relative to SDR white. Only a negotiated floating-point
    /// display or an explicit HDR capture can enable the extended shoulder.
    pub fn set_display_headroom(&mut self, peak: f32) {
        self.set_display_calibration(peak, 1.0);
    }

    /// Both levels are in SDR whites. The shader spends only the range
    /// between diffuse white and peak on highlights. No extra render pass.
    pub fn set_display_calibration(&mut self, peak: f32, paper_white: f32) {
        if self.output_format == wgpu::TextureFormat::Rgba16Float {
            let peak = if peak.is_finite() { peak.clamp(1.0, 65504.0) } else { 1.0 };
            self.paper_white = if paper_white.is_finite() { paper_white.clamp(0.5, peak.min(1.5)) } else { 1.0 };
            self.display_headroom = peak / self.paper_white;
        }
    }

    pub fn new(device: &wgpu::Device, init: LookInit) -> Self {
        Self::new_with_views(device, init, None, SourceCapture::default(), Ok(None), None)
    }

    pub(crate) fn new_with_views(device: &wgpu::Device, init: LookInit, views: Option<&wgpu::Buffer>, capture: SourceCapture,
        receivers: std::result::Result<Option<wgpu::Buffer>, &'static str>, cutouts: Option<shadow_cutouts::Maps<'_>>) -> Self {
        let (lamp_receivers, lamp_receivers_unavailable) = match receivers {
            Ok(buffer) => (buffer, None), Err(reason) => (None, Some(reason)),
        };
        // a bare renderer (tests) starts with the sky slice's stages off;
        // the app turns them on through `set_options` (LookOptions::default()).
        let options = LookOptions { sky: crate::sky::SkyOptions::off(), ..LookOptions::default() };
        let buffer = |label: &str, size: u64, usage: wgpu::BufferUsages| {
            device.create_buffer(&wgpu::BufferDescriptor { label: Some(label), size: size.max(16).next_multiple_of(16), usage, mapped_at_creation: false })
        };
        let uni = wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST;
        let look_buf = buffer("look", std::mem::size_of::<LookUniform>() as u64, crate::light_samples::sample_usage(uni));
        let cull_buf = buffer("shadow-cull", std::mem::size_of::<ShadowCullParams>() as u64, uni);
        let view_buf = buffer("shadow-views", shadow_view_bytes(shader_features().virtual_shadow_maps), uni);
        let n = init.object_count.max(1) as u64;
        let draws_bytes = n * CASCADES as u64 * crate::DRAW_ARGS_BYTES;
        let shadow_draws = buffer("shadow-draws", draws_bytes, wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::INDIRECT | wgpu::BufferUsages::COPY_DST); // COPY_DST: the count emulation and the bounded draws zero it
        let shadow_counters = buffer(
            "shadow-counters",
            capture.bytes(true),
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::INDIRECT | wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
        );
        let shadow_lists = init.counts.as_ref().filter(|_| init.compact && !init.bounded).map(|c| {
            let lists = (0..CASCADES as u32)
                .map(|k| crate::counted::List { word: k, draws: shadow_draws.clone(), offset: k as u64 * n * crate::DRAW_ARGS_BYTES, stride: crate::DRAW_ARGS_BYTES, max: n as u32, floor: None })
                .collect();
            let opts = crate::counted::EntryOptions { min_window: REFRESH_SCHEDULE.len(), ..Default::default() };
            c.register_with("shadow", &shadow_counters, lists, opts)
        });
        let (shadow_layers, shadow_array, shadow_bytes) = shadow_texture(device, options.shadow_map, false, capture.0);
        let cmp_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("shadow-compare"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            compare: Some(wgpu::CompareFunction::LessEqual),
            ..Default::default()
        });

        let entry = |binding, visibility, ty| wgpu::BindGroupLayoutEntry { binding, visibility, ty, count: None };
        let ubuf = wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None };
        let sbuf = |read_only| wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only }, has_dynamic_offset: false, min_binding_size: None };
        let fs = wgpu::ShaderStages::FRAGMENT;
        let vf = wgpu::ShaderStages::VERTEX_FRAGMENT;
        let cs = wgpu::ShaderStages::COMPUTE;

        // Group 1 of the city pipelines.
        let [l12, l13, l14, l15, l16, l17, l18, l19] = LightingBindings::layout_entries();
        let mut main_entries = vec![
                entry(0, vf | cs, ubuf),
                entry(1, fs, wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Depth, view_dimension: wgpu::TextureViewDimension::D2Array, multisampled: false }),
                entry(2, far_map_stages(), wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Comparison)),
                // occlusion + bounce result, its depth, a clamped linear sampler.
                entry(3, fs, wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable: true }, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false }),
                entry(4, fs | cs, wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable: false }, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false }),
                entry(5, fs | cs, wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering)),
                // the sky uniform (the agents' velocity vertex shader reads it too), the
                // cloud sheet, the frame's lights and clusters, the previous resolved frame, a repeat sampler.
                entry(6, vf | cs, ubuf),
                entry(7, fs, wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable: true }, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false }),
                entry(8, fs, sbuf(true)),
                entry(9, fs, sbuf(true)),
                entry(10, fs | cs, wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable: true }, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false }),
                entry(11, fs, wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering)),
                // the lighting additions (look_ext.wgsl), fragment only: far shadow
                // map, ambient volume and plane, probe grid and its table, light
                // shadow atlas and its matrices. Stand-ins until a feature binds its own.
                l12,
                l13,
                l14,
                l15,
                l16,
                l17,
                l18,
                l19, // (stage N2) the shop fronts
                // the atmosphere's sky-view table (the physical daylight's sky in reflections;
                // look_light.wgsl `lk_atmo_view`), after the lighting additions' bindings
                entry(B_ATMO_VIEW, fs, wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable: true }, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false }),
                // the playable house's window optics (window_optics.wgsl), after the atmosphere view
                entry(B_WINDOW_OPTICS, fs, sbuf(true)),
                // the street lamps' pools on the ground (look_light.wgsl `lk_lamp_map`)
                entry(B_LAMP_MAP, fs, wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable: true }, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false }),
                // the hemispherical volumetric cloud reflection dome (look_light.wgsl `lk_cloud_refl`)
                entry(B_CLOUD_REFL, fs, wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable: true }, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false }),
                // the citywide 2.5D skyline heightfield + horizon sky-vis / bent-normal map (skyline_field.rs `lx_skyline_field`)
                entry(B_SKYLINE_FIELD, fs, wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable: true }, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false }),
                // multi-volume interior descriptors (interior_volumes.rs, `lx_interiors`)
                entry(B_INTERIOR_VOLUMES, fs, sbuf(true)),
                entry(B_SURFACE_OPTICS, fs, crate::surface_optics::BINDING),
                entry(B_GLASS_BACKDROP, fs, wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable: false }, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false }),
                // unified camera-local 2D liquid SWE state (vertex + fragment for water displacement & shading)
                entry(B_LIQUID_STATE, vf, wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable: true }, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false }),
                // unified camera-local 4-channel liquid phase memory (wet, film, foam, strand)
                entry(B_LIQUID_PHASE, fs, wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable: true }, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false }),
                // the near-cascade ground-light map (sky_light_core.wgsl `sky_ground_light`)
                entry(B_GROUND_LIGHT, fs, wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable: true }, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false }),
                // nested Cascade 1 micro-ripple state & precomputed gradient (look_light.wgsl `lx_liquid_micro`)
                entry(B_LIQUID_MICRO, fs, wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable: true }, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false }),
        ];
        if lamp_receivers.is_some() {
            main_entries.push(entry(crate::light_samples::lamp_receivers::DRAW_BINDING, fs, sbuf(false)));
        }
        let (mut lighting_stand_ins, stand_in_bytes) = LightingBindings::stand_ins(device);
        if shader_features().physical_materials {
            main_entries.push(entry(B_FINISH_SHORE, fs, wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable: true },
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: false,
            }));
            lighting_stand_ins.finish_shore = Some(lighting_stand_ins.skyline_field.clone());
        }
        let main_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("look-bgl"),
            entries: &main_entries,
        });
        let ao_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("ao-linear"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Linear,
            ..Default::default()
        });
        let ao_dummy = (ao_texture(device, AO_FORMAT, (1, 1)), ao_texture(device, AO_Z_FORMAT, (1, 1)));
        // the sky passes and their resources.
        // The same optional slot serves one proof owner. Keep terrain out
        // of the lamp/people/fog observers even when they are compiled.
        let (lamp_receivers, terrain_receivers) = if crate::ambient::terrain_receivers::requested() {
            (None, lamp_receivers)
        } else {
            (lamp_receivers, None)
        };
        let sky = crate::sky::SkyGpu::new_with_terrain(
            device,
            crate::sky::SkyInit { look_buf: &look_buf, hdr_format: HDR_FORMAT, depth_format: crate::DEPTH_FORMAT, shadow_array: &shadow_array, cmp_sampler: &cmp_sampler },
            terrain_receivers,
        );
        let window_optics = buffer("empty-window-optics", 16, wgpu::BufferUsages::STORAGE);
        let interior_volumes_buf = crate::interior_volumes::create_buffer(device);
        let main_bg = [0, 1].map(|_| Self::make_main_bg(device, &main_bgl, &look_buf, &shadow_array, &cmp_sampler, &ao_dummy.0, &ao_dummy.1, &ao_sampler, &sky, &sky.dummy_hist, &lighting_stand_ins, &window_optics, &interior_volumes_buf, lamp_receivers.as_ref()));
        // the occlusion + bounce compute.
        let ao_src = ao_shader_source();
        let ao_sun = shader_features().sun_bounce;
        let ao_iv = shader_features().interior_volumes_active();
        let ao_module = crate::pipeline_threads::module(&device, Some("surfaces_ao.wgsl"), &ao_src);
        let mut ao_entries = vec![
            entry(0, cs, ubuf),
            entry(1, cs, wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Depth, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false }),
            entry(2, cs, wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable: false }, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false }),
            entry(3, cs, wgpu::BindingType::StorageTexture { access: wgpu::StorageTextureAccess::WriteOnly, format: AO_FORMAT, view_dimension: wgpu::TextureViewDimension::D2 }),
            entry(4, cs, wgpu::BindingType::StorageTexture { access: wgpu::StorageTextureAccess::WriteOnly, format: AO_Z_FORMAT, view_dimension: wgpu::TextureViewDimension::D2 }),
        ];
        if ao_sun {
            // (`--sun-bounce`) the far sun map (ring 1's layer read with textureLoad).
            ao_entries.push(entry(5, cs, wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Depth, view_dimension: wgpu::TextureViewDimension::D2Array, multisampled: false }));
        }
        // (`--bounce-color`) ring 1's albedo layer (far_shadow.rs), read with textureLoad; a 1 x 1 stand-in until it is attached.
        let ao_far_albedo = (ao_sun && crate::far_shadow::albedo_compiled()).then(|| {
            ao_entries.push(entry(B_AO_FAR_ALBEDO, cs, wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable: false }, view_dimension: wgpu::TextureViewDimension::D2Array, multisampled: false }));
            let t = device.create_texture(&wgpu::TextureDescriptor {
                label: Some("far-sun-albedo-stand-in"),
                size: wgpu::Extent3d { width: 1, height: 1, depth_or_array_layers: 1 },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: crate::far_shadow::ALBEDO_FORMAT,
                usage: wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            });
            (t.create_view(&wgpu::TextureViewDescriptor { dimension: Some(wgpu::TextureViewDimension::D2Array), ..Default::default() }), Mutex::new(None))
        });
        if ao_iv {
            // (`--interior-volumes`) multi-volume descriptors for underground/interior micro-GTAO.
            ao_entries.push(entry(9, cs, sbuf(true)));
        }
        // (`--canopy-light`, canopy.rs) the crowns' map and its params, in the gather's layout too.
        let canopy = crate::canopy::compiled().then(|| crate::canopy::CanopyGpu::new(device));
        if canopy.is_some() {
            crate::canopy::CanopyGpu::layout_entries(&mut ao_entries);
        }
        let ao_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some("ao-bgl"), entries: &ao_entries });
        let ao_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("ao-layout"), bind_group_layouts: &[Some(&ao_bgl)], immediate_size: 0 });
        let ao_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("ao_main"),
            layout: Some(&ao_layout),
            module: &ao_module,
            entry_point: Some("ao_main"),
            compilation_options: Default::default(),
            cache: None,
        });
        // (`--screen-gi` / `--station-gi` / `--global-gi`) the gather (the same module, its history bound at 6-8) and the filter.
        let ao_gi = ao_gi_compiled(shader_features()).then(|| {
            let mut entries = ao_entries.clone();
            entries.push(entry(6, cs, wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable: true }, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false }));
            entries.push(entry(7, cs, wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable: false }, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false }));
            entries.push(entry(8, cs, wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering)));
            entries.push(entry(13, cs, wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable: false }, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false }));
            let vel_none = device.create_texture(&wgpu::TextureDescriptor {
                label: Some("ao-gi-vel-none"), size: wgpu::Extent3d { width: 1, height: 1, depth_or_array_layers: 1 }, mip_level_count: 1, sample_count: 1,
                dimension: wgpu::TextureDimension::D2, format: crate::sky::vel_format(), usage: wgpu::TextureUsages::TEXTURE_BINDING, view_formats: &[],
            }).create_view(&Default::default());
            let gather_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some("ao-gi-bgl"), entries: &entries });
            let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("ao-gi-layout"), bind_group_layouts: &[Some(&gather_bgl)], immediate_size: 0 });
            let gather = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("ao_gi_main"),
                layout: Some(&layout),
                module: &ao_module,
                entry_point: Some("ao_gi_main"),
                compilation_options: Default::default(),
                cache: None,
            });
            let filter_module = crate::pipeline_threads::module(&device, Some("surfaces_ao_gi_filter.wgsl"), &ao_gi_filter_source());
            let mut filter_entries = vec![
                entry(0, cs, wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable: false }, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false }),
                entry(1, cs, wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable: false }, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false }),
                entry(2, cs, wgpu::BindingType::StorageTexture { access: wgpu::StorageTextureAccess::WriteOnly, format: AO_FORMAT, view_dimension: wgpu::TextureViewDimension::D2 }),
            ];
            if shader_features().drs {
                filter_entries.push(entry(3, cs, ubuf));
            }
            let filter_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("ao-gi-filter-bgl"),
                entries: &filter_entries,
            });
            let filter_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("ao-gi-filter-layout"), bind_group_layouts: &[Some(&filter_bgl)], immediate_size: 0 });
            let filter = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("ao_gi_filter"),
                layout: Some(&filter_layout),
                module: &filter_module,
                entry_point: Some("ao_gi_filter"),
                compilation_options: Default::default(),
                cache: None,
            });
            AoGiPipelines { gather, gather_bgl, vel_none, filter, filter_bgl, filter_chain: Default::default() }
        });

        // Shadow cull.
        let cull_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("look_shadow_cull.wgsl"),
            source: wgpu::ShaderSource::Wgsl(capture.shader(shadow_cull_source(false, views.is_some()), true).into()),
        });
        let mut cull_layout_entries = vec![entry(0, cs, ubuf), entry(1, cs, sbuf(true)), entry(2, cs, sbuf(true)), entry(3, cs, sbuf(false)), entry(4, cs, sbuf(false))];
        let mut cull_entries = vec![
                wgpu::BindGroupEntry { binding: 0, resource: cull_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: init.object_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: init.group_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: shadow_draws.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: shadow_counters.as_entire_binding() },
        ];
        if let Some(table) = views {
            cull_layout_entries.push(entry(6, cs, sbuf(true)));
            cull_entries.push(wgpu::BindGroupEntry { binding: 6, resource: table.as_entire_binding() });
        }
        let cull_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("shadow-cull-bgl"), entries: &cull_layout_entries,
        });
        let cull_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("shadow-cull-bg"), layout: &cull_bgl, entries: &cull_entries,
        });
        let cull_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("shadow-cull-layout"), bind_group_layouts: &[Some(&cull_bgl)], immediate_size: 0 });
        let cull_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("shadow_cull"),
            layout: Some(&cull_layout),
            module: &cull_module,
            entry_point: Some("shadow_cull"),
            compilation_options: Default::default(),
            cache: None,
        });

        // Shadow depth.
        let (depth_bgl, depth_bg) = shadow_cutouts::bind(device, &view_buf, init.object_buf, cutouts.as_ref());
        let depth_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("shadow-depth-layout"), bind_group_layouts: &[Some(&depth_bgl)], immediate_size: 0 });
        let shadow_uv_pairs = cutouts.as_ref().map(|m| m.uv_pairs);
        let [depth_pipeline, depth_pipeline_sloped] = shadow_depth_make(device, &depth_layout, init.vertex_stride, shadow_uv_pairs);

        // Sky (inside the city pass: same targets and sample count).
        // + the sky uniform (moon, stars).
        let look_only_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some("look-only-bgl"), entries: &[entry(0, vf, ubuf), entry(1, vf, ubuf)] });
        let sky_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("sky-bg"),
            layout: &look_only_bgl,
            entries: &[wgpu::BindGroupEntry { binding: 0, resource: look_buf.as_entire_binding() }, wgpu::BindGroupEntry { binding: 1, resource: sky.uniform.as_entire_binding() }],
        });
        let sky_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("sky-layout"), bind_group_layouts: &[Some(&look_only_bgl)], immediate_size: 0 });
        let sky_pipeline = sky_pipeline_make(device, &sky_layout, init.sample_count, init.debug_ids);

        // Post.
        let post_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("post-bgl"),
            entries: &crate::agx::layout(vec![
                entry(0, vf, ubuf),
                entry(1, fs, wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable: false }, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false }),
                // the sky uniform, the bloom, its sampler.
                entry(2, fs, ubuf),
                entry(3, fs, wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable: true }, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false }),
                entry(4, fs, wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering)),
                // the camera look's table and its sampler (look_camera.wgsl).
                entry(5, fs, wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable: true }, view_dimension: wgpu::TextureViewDimension::D3, multisampled: false }),
                entry(6, fs, wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering)),
            ]),
        });
        let post_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("post-layout"), bind_group_layouts: &[Some(&post_bgl)], immediate_size: 0 });
        let post_pipeline = post_pipeline_make(device, &post_layout, init.output_format);
        let cam_lut = camera_look::CameraLut::new(device);
        let cam_switches = CameraSwitches::from_env();
        let meter = scene_meter::SceneMeter::new(device);
        let compiled = shader_features();
        let taau_depth_buf = (compiled.taau || compiled.drs || compiled.ssaa).then(|| buffer("taau-depth-upsample-u", 16, uni));
        let bytes = meter.bytes + shadow_bytes + draws_bytes + shadow_counters.size() + look_buf.size() + cull_buf.size() + view_buf.size() + sky.bytes + stand_in_bytes + cam_lut.bytes + window_optics.size() + interior_volumes_buf.size() + lamp_receivers.as_ref().or(sky.terrain_receivers.as_ref()).map_or(0, |b| b.size()) + canopy.as_ref().map_or(0, |_| crate::canopy::BYTES + 16) + taau_depth_buf.as_ref().map_or(0, |b| b.size()); // sky; + the lighting stand-ins; + the camera look's table; + interior volumes; + (`--canopy-light`) the crowns' map
        Self {
            guard_move: std::sync::atomic::AtomicU32::new(SHADOW_GUARD_MOVE_M.to_bits()),
            sky, // sky
            sky_depth_ok: std::sync::atomic::AtomicBool::new(false), // sky
            post_source: std::sync::atomic::AtomicU32::new(0),       // sky
            compiled,
            bore_depth_m: Mutex::new(None),
            garage_indoor: Mutex::new(0.0),
            taau_depth: Mutex::new(None),
            taau_depth_buf,
            taau_depth_written: Mutex::new([0; 4]),
            drs_sizes: Mutex::new(((0, 0), (0, 0))),
            post_binds_live: Mutex::new(None),
            post_hdr_override: Mutex::new(None),
            lighting_bound: Mutex::new(lighting_stand_ins.clone()),
            optics_table: Mutex::default(),
            lighting_stand_ins,
            lx: Mutex::new([[0.0; 4]; LX_LEN]),
            pbr_sources: Mutex::default(),
            options,
            enclosure_frame: glam::Mat4::ZERO,
            interior_enclosure: None,
            interior_volumes_buf,
            lamp_receivers,
            lamp_receivers_unavailable,
            interior_volumes: Mutex::new(Vec::new()),
            last_eye: Mutex::new(None),
            interior_volumes_active_mask: Mutex::new(None),
            interior_enclosure_synced: Mutex::new(None),
            dining_lamp: [0.;4],
            table_light: [[0.;4];3],
            oak_finish: [[0.;4];3],
            fitted_finish: [[0.;4];2],
            kitchen_frame: [[0.;4];5],
            front_daylight: None,
            wall_daylight_layer: None,
            porch_light: [[0.; 4]; 7],
            window_optics,
            trace_window_glass: false,
            front_door_open: false,
            output_format: init.output_format,
            display_headroom: 0.0,
            paper_white: 1.0,
            object_count: init.object_count,
            compact: init.compact,
            bounded: init.bounded,
            look_buf,
            cull_buf,
            view_buf,
            shadow_draws,
            shadow_counters,
            shadow_lists,
            shadows_suppressed: std::sync::atomic::AtomicBool::new(false),
            station_fixed_exposure: std::sync::atomic::AtomicBool::new(false),
            sun_shadow_active: std::sync::atomic::AtomicBool::new(true),
            key_sine: std::sync::atomic::AtomicU32::new(1f32.to_bits()),
            shadow_planes: Mutex::new(([[0.0; 4]; 18], 0)),
            cull_params: Mutex::new((None, None, false)),
            shadow_ranges: Mutex::new(None),
            shadow_bounds: Mutex::new(None),
            shadow_caps: Mutex::new([u32::MAX; 3]),
            shadow_layers,
            virtual_maps: None,
            main_bgl,
            main_bg: Mutex::new(main_bg),
            shadow_array,
            ao_pipeline,
            ao_bgl,
            ao_sun,
            ao_iv,
            ao_far_albedo,
            canopy,
            ao_gi,
            ao_sampler,
            ao_dummy,
            ao: Mutex::new(None),
            ao_chain: Default::default(),
            cull_pipeline,
            cull_bg,
            model_lods: None,
            cluster_views: views.is_some(),
            depth_pipeline,
            depth_pipeline_sloped,
            depth_bg,
            shadow_uv_pairs,
            shadow_cutout_layers: cutouts.map(|m| m.layers).unwrap_or_default(),
            sky_pipeline,
            sky_bg,
            post_pipeline,
            live_post: Mutex::new(None),
            post_bgl,
            agx: crate::agx::upload(device),
            post: Mutex::new(None),
            photo: None, // (`--photo-finish`) made by `set_options`
            cine: None,  // (`--look cinematic`) made by `set_options`
            portrait_dof_override: Mutex::new(None),
            portrait_dof_auto: Mutex::new(None),
            cam_lut,
            cam_switches,
            meter,
            meter_prior: Mutex::new(1.0),
            dome_env: Mutex::new(None), // (`--dome-env`)
            state: Mutex::new(State {
                hour: DEFAULT_HOUR,
                transfer: None,
                frame: None,
                frame_index: 0,
                last_cascades: Default::default(),
                mask: 0,
                rotation: 0,
                last_eye: None,
                force_all: true,
                pending: None,
                cur_cam: None,
                transport: crate::transport::Selection::default(),
                ao_made: None,
                terms: None,                // sky
                weather_key: ((i64::MIN, 0, 0), [0; 5]), // sky
                sky_base: None,
                soft: false, // smooth time
                keys: Default::default(),
                cascade_dirs: [None; CASCADES],
                daylight: None,
                soft_daylight: Vec::new(),
            }),
            cmp_sampler,
            device: device.clone(),
            bytes,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn make_main_bg(
        device: &wgpu::Device,
        bgl: &wgpu::BindGroupLayout,
        look: &wgpu::Buffer,
        shadow: &wgpu::TextureView,
        sampler: &wgpu::Sampler,
        ao: &wgpu::TextureView,
        ao_z: &wgpu::TextureView,
        ao_sampler: &wgpu::Sampler,
        sky: &crate::sky::SkyGpu,     // sky
        prev: &wgpu::TextureView,     // the previous resolved frame
        lighting: &LightingBindings,  // bindings 12-18
        optics: &wgpu::Buffer,       // the house's window optics (B_WINDOW_OPTICS)
        interior_volumes: &wgpu::Buffer, // multi-volume interior descriptors (B_INTERIOR_VOLUMES)
        lamp_receivers: Option<&wgpu::Buffer>,
    ) -> wgpu::BindGroup {
        let [l12, l13, l14, l15, l16, l17, l18, l19] = lighting.entries();
        let mut entries = vec![
                wgpu::BindGroupEntry { binding: 0, resource: look.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(shadow) },
                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::Sampler(sampler) },
                wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(ao) },
                wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::TextureView(ao_z) },
                wgpu::BindGroupEntry { binding: 5, resource: wgpu::BindingResource::Sampler(ao_sampler) },
                // sky
                wgpu::BindGroupEntry { binding: 6, resource: sky.uniform.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 7, resource: wgpu::BindingResource::TextureView(&sky.clouds.shadow_view) }, // the cloud-shadow map (was the coverage sheet)
                wgpu::BindGroupEntry { binding: 8, resource: sky.frame_lights.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 9, resource: sky.clusters.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 10, resource: wgpu::BindingResource::TextureView(prev) },
                wgpu::BindGroupEntry { binding: 11, resource: wgpu::BindingResource::Sampler(&sky.rep) },
                // the lighting additions (stand-ins until a feature binds its own)
                l12,
                l13,
                l14,
                l15,
                l16,
                l17,
                l18,
                l19, // (stage N2) the shop fronts
                wgpu::BindGroupEntry { binding: B_SURFACE_OPTICS, resource: wgpu::BindingResource::TextureView(&lighting.surface_optics) },
                wgpu::BindGroupEntry { binding: B_GLASS_BACKDROP, resource: wgpu::BindingResource::TextureView(lighting.glass_backdrop.as_ref().unwrap_or(&sky.lamp_map_view)) },
                wgpu::BindGroupEntry { binding: B_ATMO_VIEW, resource: wgpu::BindingResource::TextureView(sky.atmo_tables().0) },
                wgpu::BindGroupEntry { binding: B_WINDOW_OPTICS, resource: optics.as_entire_binding() },
                wgpu::BindGroupEntry { binding: B_LAMP_MAP, resource: wgpu::BindingResource::TextureView(&sky.lamp_map_view) },
                wgpu::BindGroupEntry { binding: B_CLOUD_REFL, resource: wgpu::BindingResource::TextureView(sky.cloud_refl_view()) },
                wgpu::BindGroupEntry { binding: B_SKYLINE_FIELD, resource: wgpu::BindingResource::TextureView(&lighting.skyline_field) },
                wgpu::BindGroupEntry { binding: B_INTERIOR_VOLUMES, resource: interior_volumes.as_entire_binding() },
                wgpu::BindGroupEntry { binding: B_LIQUID_STATE, resource: wgpu::BindingResource::TextureView(&lighting.liquid_state) },
                wgpu::BindGroupEntry { binding: B_LIQUID_PHASE, resource: wgpu::BindingResource::TextureView(&lighting.liquid_phase) },
                wgpu::BindGroupEntry { binding: B_GROUND_LIGHT, resource: wgpu::BindingResource::TextureView(sky.cloud_ground_light_view()) },
                wgpu::BindGroupEntry { binding: B_LIQUID_MICRO, resource: wgpu::BindingResource::TextureView(&lighting.liquid_micro) },
        ];
        if let Some(buffer) = lamp_receivers.or(sky.terrain_receivers.as_ref()) {
            entries.push(wgpu::BindGroupEntry { binding: crate::light_samples::lamp_receivers::DRAW_BINDING,
                resource: buffer.as_entire_binding() });
        }
        if let Some(view) = &lighting.finish_shore {
            entries.push(wgpu::BindGroupEntry { binding: B_FINISH_SHORE, resource: wgpu::BindingResource::TextureView(view) });
        }
        device.create_bind_group(&wgpu::BindGroupDescriptor { label: Some("look-bg"), layout: bgl, entries: &entries })
    }

    pub(crate) fn set_finish_shore(&self, view: &wgpu::TextureView, frame: [f32; 4]) {
        if self.lighting_stand_ins.finish_shore.is_some() {
            self.edit_lighting(|b, _| b.finish_shore = Some(view.clone()));
            self.set_lighting_params(LX_FINISH_SHORE, &[frame]);
        }
    }

    /// Upload up to `MAX_INTERIOR_VOLUMES` (32) active `InteriorVolume` descriptors into
    /// group 1 binding 25 (`lx_interiors`). Passing an empty slice clears explicit volumes
    /// (falling back to `interior_enclosure` if set).
    pub fn set_interior_volumes(&self, queue: &wgpu::Queue, volumes: &[crate::interior_volumes::InteriorVolume]) {
        let clamped: Vec<_> = volumes.iter().take(crate::interior_volumes::MAX_INTERIOR_VOLUMES)
            .map(|v| v.for_lighting(self.compiled.enclosed_light))
            .map(|v| if crate::true_sources::on() { crate::room_base::sources_only(v) } else { v })
            .collect();
        // Keep the table and the selection used for draw limits in sync.
        let mut rooms = self.interior_volumes.lock().unwrap();
        if !clamped.is_empty() {
            queue.write_buffer(&self.interior_volumes_buf, 0, bytemuck::cast_slice(&clamped));
        }
        *rooms = clamped;
        *self.interior_volumes_active_mask.lock().unwrap() = None;
        *self.interior_enclosure_synced.lock().unwrap() = None;
    }

    /// Storage buffer holding the active `InteriorVolume` table (shared with `RtScene` and `RtComposite`).
    pub fn interior_volumes_buffer(&self) -> &wgpu::Buffer {
        &self.interior_volumes_buf
    }

    /// Match the explicit room table and selection uploaded to the city cull.
    /// A legacy enclosure or a pending update keeps the regular draw bounds.
    pub(crate) fn with_active_interiors<T>(&self, f: impl FnOnce(&[crate::interior_volumes::InteriorVolume], u64) -> T) -> Option<T> {
        let rooms = self.interior_volumes.lock().unwrap();
        let mask = self.interior_volumes_active_mask.lock().unwrap().as_ref()?.0;
        Some(f(&rooms, mask))
    }

    /// (`--sealed-rooms`) The volumes this frame's shaders read, after `update` wrote them; none
    /// while that is not sure (volumes set since, or the option off).
    pub(crate) fn sealing_rooms(&self) -> crate::glass_runs::Rooms {
        let enclosed = self.compiled.enclosed_light;
        if !self.options.interior_volumes || !self.compiled.interior_volumes_active() {
            return Default::default();
        }
        let explicit = self.interior_volumes.lock().unwrap();
        let volumes = if explicit.is_empty() {
            self.interior_enclosure.map(|e| vec![e.to_interior_volume()]).unwrap_or_default()
        } else {
            let mask = self.interior_volumes_active_mask.lock().unwrap().as_ref().map_or(0, |m| m.0);
            explicit.iter().enumerate().filter(|(i, _)| mask & (1u64 << i) != 0).map(|(_, v)| *v).collect()
        };
        crate::glass_runs::Rooms { volumes, enclosed }
    }

    /// Number of explicitly uploaded interior volumes (clamped to `MAX_INTERIOR_VOLUMES`).
    pub fn interior_volume_count(&self) -> u32 {
        self.interior_volumes.lock().unwrap().len() as u32
    }

    /// True when `world` lies inside any explicitly uploaded `InteriorVolume`.
    pub fn in_interior_volume(&self, world: [f32; 3]) -> bool {
        self.interior_volumes.lock().unwrap().iter().any(|v| v.contains(world))
    }

    /// (`--indoor-meter`) How far inside an interior volume the camera stands (0 in none).
    fn eye_in_volumes(&self, eye: [f32; 3]) -> f32 {
        let share = crate::interior_volumes::eye_share(&self.interior_volumes.lock().unwrap(), eye, self.sky.street_over(eye));
        share.max(self.interior_enclosure.map_or(0.0, |e| e.to_interior_volume().meter_share(eye)))
    }

    /// The porch lamp and its reach squared (w 0: none).
    pub(crate) fn porch_lamp(&self) -> [f32; 4] {
        self.porch_light[0]
    }

    /// The optical survey measured the entry leaf at its closed position.
    pub fn set_front_door_angle(&mut self, radians: f32) {
        self.front_door_open = radians != 0.;
        self.porch_light[6][3] = radians;
    }

    /// Install the source geometry once, before the first camera update.
    pub fn install_window_optics(&mut self, scene: &crate::window_optics::WindowOptics, trace_glass: bool) -> anyhow::Result<()> {
        use wgpu::util::DeviceExt;
        let bytes = scene.bytes();
        anyhow::ensure!(bytes.len() as u64 <= self.device.limits().max_storage_buffer_binding_size as u64, "optical scene exceeds device binding limit");
        let old_size = self.window_optics.size();
        self.trace_window_glass = trace_glass;
        self.window_optics = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("house-window-optics"), contents: bytes, usage: wgpu::BufferUsages::STORAGE,
        });
        self.bytes = self.bytes - old_size + self.window_optics.size();
        self.rebuild_main_bg();
        Ok(())
    }

    fn rebuild_main_bg(&self) {
        let ao = self.ao.lock().unwrap();
        let (a, z) = match ao.as_ref() {
            Some(t) => (&t.ao_view, &t.z_view),
            None => (&self.ao_dummy.0, &self.ao_dummy.1),
        };
        let lighting = self.lighting_bound.lock().unwrap().clone();
        // main_bg[p] is bound while the resolve writes history p: it reads history 1 - p.
        let bg = |p: usize| {
            let prev = self.sky.reflect_view(1 - p).unwrap_or_else(|| self.sky.dummy_hist.clone()); // (`--screen-reflect`: with its mip chain)
            Self::make_main_bg(&self.device, &self.main_bgl, &self.look_buf, &self.shadow_array, &self.cmp_sampler, a, z, &self.ao_sampler, &self.sky, &prev, &lighting, &self.window_optics, &self.interior_volumes_buf, self.lamp_receivers.as_ref())
        };
        *self.main_bg.lock().unwrap() = [bg(0), bg(1)];
    }

    /// The camera of the last `update` (world view-projection, eye, forward, vertical fov in radians).
    pub fn current_camera(&self) -> Option<(glam::Mat4, glam::Vec3, glam::Vec3, f32)> {
        self.state.lock().unwrap().cur_cam
    }

    fn virtual_casting(&self, regional: bool) -> bool {
        self.virtual_maps.is_some() && !regional
    }

    pub(crate) fn terrain_casting(&self, regional: bool) -> bool {
        self.virtual_casting(regional)
            && !(self.sky.terrain_receivers.is_some() && crate::ambient::terrain_receivers::omit_casters())
    }

    /// True when the solar key light casts shadows this frame (`key_dir.w > 0 && sun.y > -0.02`).
    pub fn sun_shadow_active(&self) -> bool {
        self.sun_shadow_active.load(std::sync::atomic::Ordering::Relaxed)
    }

    pub(crate) fn key_sine(&self) -> f32 {
        f32::from_bits(self.key_sine.load(std::sync::atomic::Ordering::Relaxed))
    }

    /// The renderer's specialization, including for pipelines attached
    /// after the launch thread's scoped feature selection has ended.
    pub fn compiled_features(&self) -> ShaderFeatures {
        self.compiled
    }

    /// The stand-ins group 1 bindings 12-18 hold while no feature binds its own.
    /// Live sun direction, sun irradiance, and sky ambient irradiance for auxiliary HDR passes
    /// (e.g., `--decals-by-cause` Mesh Decals) matching `--phys-sky` exposure automatically.
    pub fn decal_light(&self) -> (glam::Vec3, [f32; 3], [f32; 3]) {
        let s = self.state.lock().unwrap();
        let Some(f) = s.frame.as_ref() else {
            return (glam::Vec3::new(0.45, 0.78, 0.42).normalize(), [2.6, 2.45, 2.2], [0.42, 0.48, 0.58]);
        };
        let dir = glam::Vec3::new(f.key_dir[0] as f32, f.key_dir[1] as f32, f.key_dir[2] as f32).normalize_or_zero();
        let sun = [f.key[0] as f32, f.key[1] as f32, f.key[2] as f32];
        let amb = [f.hemi_sky[0] as f32, f.hemi_sky[1] as f32, f.hemi_sky[2] as f32];
        (if dir.length_squared() > 0.1 { dir } else { glam::Vec3::new(0.45, 0.78, 0.42).normalize() }, sun, amb)
    }

    pub fn lighting_stand_ins(&self) -> &LightingBindings {
        &self.lighting_stand_ins
    }

    /// What group 1 bindings 12-18 hold now.
    pub fn lighting_bindings(&self) -> LightingBindings {
        self.lighting_bound.lock().unwrap().clone()
    }

    /// Bind all of group 1 bindings 12-18 at once and rebuild both main bind
    /// groups (made on the calling thread; call it when a resource is
    /// created or replaced, not every frame).
    pub fn set_lighting_bindings(&self, b: LightingBindings) {
        *self.lighting_bound.lock().unwrap() = b;
        crate::hitch::mark(crate::hitch::Mark::BindGroupCreated, 2);
        self.rebuild_main_bg();
    }

    pub(crate) fn opaque_agent_film(&self) -> bool {
        self.optics_table.lock().unwrap().needs_agent_depth()
    }

    /// A current-frame source for frosted transmission. Never sample the
    /// render attachment in place. Frost and layered transmission share it.
    pub(crate) fn glass_backdrop(
        &self, size: (u32,u32), format: wgpu::TextureFormat,
        retain: impl FnOnce(&wgpu::Texture) -> Option<wgpu::TextureView>,
    ) -> Option<wgpu::TextureView> {
        // Layered glass replaces the live transmitted term from this same
        // pre-glass image. Never sample an attachment or last frame's backing.
        let need = self.optics_table.lock().unwrap().needs_backdrop() || self.sky.glass_history.counted();
        let current = self.lighting_bound.lock().unwrap().glass_backdrop.clone();
        if !need {
            if current.is_some() { self.edit_lighting(|b,_| b.glass_backdrop = None); }
            return None;
        }
        if let Some(v) = current.filter(|v| {
            let t = v.texture();
            (t.width(), t.height()) == size && t.format() == format
        }) {
            let Some(next) = retain(v.texture()) else { return Some(v) };
            self.edit_lighting(|b,_| b.glass_backdrop = Some(next.clone()));
            return Some(next);
        }
        let texture = self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("frosted glass background"),
            size: wgpu::Extent3d { width: size.0, height: size.1, depth_or_array_layers: 1 },
            mip_level_count: 1, sample_count: 1, dimension: wgpu::TextureDimension::D2, format,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST, view_formats: &[],
        });
        let view = texture.create_view(&Default::default());
        self.edit_lighting(|b,_| b.glass_backdrop = Some(view.clone()));
        Some(view)
    }

    /// Change some of bindings 12-18 (`f` edits the bound set) and rebuild once.
    fn edit_lighting(&self, f: impl FnOnce(&mut LightingBindings, &LightingBindings)) {
        let mut b = self.lighting_bindings();
        f(&mut b, &self.lighting_stand_ins);
        self.set_lighting_bindings(b);
    }

    /// Binding 12: the far sun shadow map (a depth 2D array, a layer per ring); None the stand-in.
    pub fn set_far_shadow_map(&self, map: Option<&wgpu::TextureView>) {
        self.edit_lighting(|b, s| b.far_shadow_map = map.unwrap_or(&s.far_shadow_map).clone());
        if self.ao_sun {
            if let Some(t) = self.ao.lock().unwrap().as_mut() {
                t.bind = None; // (`--sun-bounce`) the occlusion pass's group binds the map
                if let Some(g) = t.gi.as_mut() {
                    g.bind = [None, None]; // (`--screen-gi`) and so does the gather's
                }
            }
        }
        self.sky.set_far_shadow_map(map); // (stage L4) the golden haze's shade past the cascades
    }

    /// (`--bounce-color`) The far map's albedo layer (far_shadow.rs: ring 1's two
    /// layers, a 2D array), bound to the occlusion pass at `B_AO_FAR_ALBEDO`;
    /// None the stand-in (the gather's run bit off). Nothing without the feature compiled in.
    pub fn set_far_albedo_map(&self, map: Option<&wgpu::TextureView>) {
        let Some((_, slot)) = self.ao_far_albedo.as_ref() else { return };
        *slot.lock().unwrap() = map.cloned();
        if let Some(t) = self.ao.lock().unwrap().as_mut() {
            t.bind = None;
            if let Some(g) = t.gi.as_mut() {
                g.bind = [None, None];
            }
        }
    }

    /// (`--bounce-color`) What the occlusion pass binds at `B_AO_FAR_ALBEDO`: the layer, or its stand-in (None: not compiled in).
    fn far_albedo_view(&self) -> Option<wgpu::TextureView> {
        self.ao_far_albedo.as_ref().map(|(stand_in, s)| s.lock().unwrap().clone().unwrap_or_else(|| stand_in.clone()))
    }

    /// (`--bounce-color`) Whether the far map's albedo layer is attached (the gather reads it).
    pub fn far_albedo_attached(&self) -> bool {
        self.ao_far_albedo.as_ref().is_some_and(|(_, s)| s.lock().unwrap().is_some())
    }

    /// Bindings 13 and 14: the ambient volume (3D) and the citywide plane (2D); None the stand-ins.
    pub fn set_ambient_volume(&self, volume: Option<&wgpu::TextureView>, plane: Option<&wgpu::TextureView>) {
        self.edit_lighting(|b, s| {
            b.ambient_volume = volume.unwrap_or(&s.ambient_volume).clone();
            b.ambient_plane = plane.unwrap_or(&s.ambient_plane).clone();
        });
    }

    /// Bindings 15 and 16: the probe grid's cubes (a 2D array, 6 layers a probe) and its table; None the stand-ins.
    pub fn set_probe_grid(&self, cubes: Option<&wgpu::TextureView>, table: Option<&wgpu::Buffer>) {
        self.edit_lighting(|b, s| {
            b.probe_grid = cubes.unwrap_or(&s.probe_grid).clone();
            b.probe_table = table.unwrap_or(&s.probe_table).clone();
        });
    }

    /// Bindings 17 and 18: the light shadow atlas (a depth 2D array) and its matrices; None the stand-ins.
    pub fn set_light_shadows(&self, atlas: Option<&wgpu::TextureView>, matrices: Option<&wgpu::Buffer>) {
        self.edit_lighting(|b, s| {
            b.light_shadow_atlas = atlas.unwrap_or(&s.light_shadow_atlas).clone();
            b.light_shadow_table = matrices.unwrap_or(&s.light_shadow_table).clone();
        });
    }

    /// (`--shop-light`, stage N2) Binding 19: the shop fronts table
    /// (shop_lights.rs `fronts_table`, `fronts_buffer`); None the stand-in (no fronts).
    pub fn set_shop_fronts(&self, table: Option<&wgpu::Buffer>) {
        self.edit_lighting(|b, s| b.shop_fronts = table.unwrap_or(&s.shop_fronts).clone());
    }

    /// (`--skyline-field`) Binding 24: the citywide 2.5D skyline heightfield + horizon sky-vis /
    /// bent-normal texture, and its uniform row in `Look.lx[15]` (`LX_SPARE`). None binds the stand-in.
    pub fn set_skyline_field(&self, view: Option<&wgpu::TextureView>, params: [f32; 4]) {
        self.edit_lighting(|b, s| b.skyline_field = view.unwrap_or(&s.skyline_field).clone());
        self.set_lighting_params(LX_SPARE, &[if view.is_some() { params } else { [0.0; 4] }]);
    }

    /// (`--liquid-physics`) Bindings 26 and 27: unified camera-local 2D liquid SWE state and
    /// 4-channel phase memory textures. Passing `None` restores the 1x1 zero stand-ins.
    pub fn set_liquid_textures(&self, state: Option<&wgpu::TextureView>, phase: Option<&wgpu::TextureView>) {
        self.edit_lighting(|b, s| {
            b.liquid_state = state.unwrap_or(&s.liquid_state).clone();
            b.liquid_phase = phase.unwrap_or(&s.liquid_phase).clone();
        });
        if state.is_none() || phase.is_none() {
            self.set_lighting_params(LX_LIQUID_0, &[[0.0; 4], [0.0; 4]]);
        }
    }

    /// (`--liquid-micro`) Binding 29: nested Cascade 1 micro-ripple height & precomputed
    /// gradient texture (`lx_liquid_micro`). Passing `None` restores the 1x1 zero stand-in.
    pub fn set_liquid_micro(&self, micro: Option<&wgpu::TextureView>) {
        self.edit_lighting(|b, s| {
            b.liquid_micro = micro.unwrap_or(&s.liquid_micro).clone();
        });
    }

    /// Set rows of `Look.lx` from `first` on (rows 1-15, and row 0's y z w,
    /// see `LX_*`); the next `update` writes them. Row 0 x is always the feature mask.
    pub fn set_lighting_params(&self, first: usize, rows: &[[f32; 4]]) {
        let mut lx = self.lx.lock().unwrap();
        let end = (first + rows.len()).min(LX_LEN);
        if first < end {
            lx[first..end].copy_from_slice(&rows[..end - first]);
        }
    }

    /// The `Look.lx` rows the next `update` writes (row 0 x: the feature mask from the options).
    pub fn lighting_params(&self) -> [[f32; 4]; LX_LEN] {
        let mut lx = *self.lx.lock().unwrap();
        lx[LX_FLAGS][0] = self.options.lighting.flags_word();
        if (self.options.aaa_buildings & AAA_SKYLINE_FIELD) == 0 && !self.options.unified_reflect && !self.options.glass_rt {
            lx[LX_SPARE] = [0.0; 4];
        }
        if !self.options.liquid_physics {
            lx[LX_LIQUID_0] = [0.0; 4];
            lx[LX_LIQUID_1] = [0.0; 4];
        } else if !self.options.liquid_micro && lx[LX_LIQUID_1][3] > 1.5 {
            lx[LX_LIQUID_1][3] = 1.0;
        }
        lx
    }

    /// occlusion + bounce at half resolution of the output, after the
    /// city pass (needs the depth it drew, stored, and the HDR it lit).
    /// Records an empty pass (for the timestamps) when it cannot run.
    pub fn encode_ao(&self, enc: &mut wgpu::CommandEncoder, depth: &wgpu::TextureView, hdr: &wgpu::TextureView, ts: Option<(&wgpu::QuerySet, u32)>) {
        let _ = self.encode_ao_observed(enc, depth, hdr, ts, false);
    }

    // Return the producer actually dispatched, including the station GI override.
    pub(crate) fn encode_ao_observed(
        &self, enc: &mut wgpu::CommandEncoder, depth: &wgpu::TextureView,
        hdr: &wgpu::TextureView, ts: crate::lighting::Ts<'_>, sampled: bool,
    ) -> Option<(bool, (u32, u32))> {
        let tw = ts.map(|(q, b)| wgpu::ComputePassTimestampWrites { query_set: q, beginning_of_pass_write_index: Some(b + Q_AO), end_of_pass_write_index: Some(b + Q_AO + 1) });
        let dt = depth.texture();
        let usable = self.options.ao && dt.sample_count() == 1 && dt.usage().contains(wgpu::TextureUsages::TEXTURE_BINDING) && dt.format() == crate::DEPTH_FORMAT;
        if !usable {
            self.state.lock().unwrap().ao_made = None;
            enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("ao (off)"), timestamp_writes: tw });
            return None;
        }
        let alloc_full = (dt.width(), dt.height());
        let alloc_size = ((alloc_full.0 / 2).max(1), (alloc_full.1 / 2).max(1));
        // Keep the actual full extent alongside the producer camera. The
        // half-size allocation does not identify an odd full extent.
        let producer_full = if self.compiled.drs && self.sky.options().drs_target_fps > 0.0 {
            let cur = self.drs_sizes.lock().unwrap().0;
            if cur.0 > 0 && cur.1 > 0 {
                (cur.0.min(dt.width()), cur.1.min(dt.height()))
            } else {
                alloc_full
            }
        } else {
            alloc_full
        };
        let dispatch_size = ((producer_full.0 / 2).max(1), (producer_full.1 / 2).max(1));
        let mut created = false;
        let mut ao = self.ao.lock().unwrap();
        if ao.as_ref().map(|t| t.size) != Some(alloc_size)
            || (sampled && ao.as_ref().is_some_and(|t| [&t.ao_view, &t.z_view].iter()
                .any(|v| !v.texture().usage().contains(wgpu::TextureUsages::COPY_SRC))))
        {
            // (`--screen-gi`) the view depth is copied into the history: its target can be a copy's source.
            let z_extra = if sampled || self.ao_gi.is_some() { wgpu::TextureUsages::COPY_SRC } else { wgpu::TextureUsages::empty() };
            // (`--rt-contact`, `--contact-visibility`) rt_contact.rs copies the occlusion before it folds the traced term in.
            // (`--light-field`) light_field.rs copies it before it writes the cache's light in.
            let ao_extra = if sampled || cfg!(test) || self.options.rt_contact || self.compiled.contact_visibility || self.compiled.light_field { wgpu::TextureUsages::COPY_SRC } else { wgpu::TextureUsages::empty() };
            // (`--ao-chain`) `finish_ao_chain` can copy into it
            let ao_view = ao_texture_with(&self.device, AO_FORMAT, alloc_size, ao_extra | wgpu::TextureUsages::COPY_DST);
            let z_view = ao_texture_with(&self.device, AO_Z_FORMAT, alloc_size, z_extra);
            let gi = self.ao_gi.as_ref().map(|p| {
                let usage = wgpu::TextureUsages::COPY_SRC | wgpu::TextureUsages::COPY_DST;
                let scratch = [(); 2].map(|()| ao_texture_with(&self.device, AO_FORMAT, alloc_size, usage));
                let z_usage = if cfg!(test) { usage } else { wgpu::TextureUsages::COPY_DST };
                let hist_z = ao_texture_with(&self.device, AO_Z_FORMAT, alloc_size, z_usage);
                let filter_bind = [0, 1].map(|c| self.ao_filter_bind(&p.filter_bgl, &scratch[c], &z_view, &ao_view, None));
                AoGiTarget { scratch, hist_z, cur: 0, filter_bind, bind: [None, None], chain: None }
            });
            *ao = Some(AoTarget { size: alloc_size, ao_view, z_view, bind: None, gi });
            created = true;
        }
        let t = ao.as_mut().unwrap();
        // (`--ao-chain`) this frame's request, and nothing left of an earlier frame's
        let consumed = {
            let mut c = self.ao_chain.lock().unwrap();
            c.at = None;
            std::mem::take(&mut c.requested)
        };
        // (`--screen-gi` / `--station-gi` / `--global-gi`) the gather, its filter and the history's copies, in place of the 4 m search.
        // Underground inside a station volume with `--station-patina` (and without `--global-gi`), honor
        // `--station-gi` / `--no-station-gi` directly even when `--play-look` enables outdoor `--screen-gi`,
        // so `--no-station-gi` stays a clean A/B toggle; when `--global-gi` is on, unified SSGI runs globally.
        let ug_station = self.options.interior_volumes && self.sky.underground_frame().below_street;
        let run_gi = if ug_station && self.options.station_patina && !self.options.global_gi {
            self.options.station_gi
        } else {
            self.options.screen_gi || self.options.global_gi
        };
        if let (Some(p), Some(g), true) = (self.ao_gi.as_ref(), t.gi.as_mut(), run_gi) {
            let ht = hdr.texture();
            // (`--ao-chain`) only over the whole target: a copy takes the frame's own extent
            let chained = !sampled && !self.compiled.drs && dispatch_size == alloc_size && crate::ao_chain::wanted();
            let cur = g.cur;
            // Last frame's agent velocity (this frame's is drawn after this pass).
            let vel = self.sky.velocity_view();
            if g.bind[cur].as_ref().is_none_or(|(d, h, v, _)| d != dt || h != ht || *v != vel) {
                crate::hitch::mark(crate::hitch::Mark::BindGroupCreated, 1);
                let far = self.ao_sun.then(|| self.lighting_bound.lock().unwrap().far_shadow_map.clone());
                let mut entries = vec![
                    wgpu::BindGroupEntry { binding: 0, resource: self.look_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(depth) },
                    wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(hdr) },
                    wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(&g.scratch[cur]) },
                    wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::TextureView(&t.z_view) },
                ];
                if let Some(f) = far.as_ref() {
                    entries.push(wgpu::BindGroupEntry { binding: 5, resource: wgpu::BindingResource::TextureView(f) });
                }
                let albedo = self.far_albedo_view(); // (`--bounce-color`) ring 1's albedo layer or its stand-in
                if let Some(a) = albedo.as_ref() {
                    entries.push(wgpu::BindGroupEntry { binding: B_AO_FAR_ALBEDO, resource: wgpu::BindingResource::TextureView(a) });
                }
                if let Some(c) = self.canopy.as_ref() {
                    c.bind_entries(&mut entries); // (`--canopy-light`) the crowns' map
                }
                entries.push(wgpu::BindGroupEntry { binding: 6, resource: wgpu::BindingResource::TextureView(&g.scratch[1 - cur]) });
                entries.push(wgpu::BindGroupEntry { binding: 7, resource: wgpu::BindingResource::TextureView(&g.hist_z) });
                entries.push(wgpu::BindGroupEntry { binding: 8, resource: wgpu::BindingResource::Sampler(&self.ao_sampler) });
                entries.push(wgpu::BindGroupEntry { binding: 13, resource: wgpu::BindingResource::TextureView(vel.as_ref().unwrap_or(&p.vel_none)) });
                if self.ao_iv {
                    entries.push(wgpu::BindGroupEntry { binding: 9, resource: self.interior_volumes_buf.as_entire_binding() });
                }
                let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor { label: Some("ao-gi-bg"), layout: &p.gather_bgl, entries: &entries });
                g.bind[cur] = Some((dt.clone(), ht.clone(), vel.clone(), bg));
            }
            let tw0 = ts.map(|(q, b)| wgpu::ComputePassTimestampWrites { query_set: q, beginning_of_pass_write_index: Some(b + Q_AO), end_of_pass_write_index: None });
            let tw1 = ts.map(|(q, b)| wgpu::ComputePassTimestampWrites { query_set: q, beginning_of_pass_write_index: None, end_of_pass_write_index: Some(b + Q_AO + 1) });
            let filter_chain = chained.then(|| p.filter_chain.get_or_init(|| self.ao_filter_chain()));
            if let Some((_, bgl)) = filter_chain
                && g.chain.is_none()
            {
                let staging = ao_texture_with(&self.device, AO_FORMAT, alloc_size, wgpu::TextureUsages::COPY_SRC);
                let binds = [0, 1].map(|c| [&t.ao_view, &staging].map(|out| self.ao_filter_bind(bgl, &g.scratch[c], &t.z_view, out, Some(&g.hist_z))));
                g.chain = Some(AoChainTarget { staging, binds });
            }
            {
                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("ao gi"), timestamp_writes: tw0 });
                pass.set_pipeline(&p.gather);
                pass.set_bind_group(0, &g.bind[cur].as_ref().unwrap().3, &[]);
                pass.dispatch_workgroups(dispatch_size.0.div_ceil(8), dispatch_size.1.div_ceil(8), 1);
            }
            {
                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("ao gi filter"), timestamp_writes: tw1 });
                match (filter_chain, g.chain.as_ref()) {
                    (Some((pipeline, _)), Some(c)) => {
                        pass.set_pipeline(pipeline);
                        pass.set_bind_group(0, &c.binds[cur][usize::from(consumed)], &[]);
                    }
                    _ => {
                        pass.set_pipeline(&p.filter);
                        pass.set_bind_group(0, &g.filter_bind[cur], &[]);
                    }
                }
                pass.dispatch_workgroups(dispatch_size.0.div_ceil(8), dispatch_size.1.div_ceil(8), 1);
            }
            if chained {
                g.cur = 1 - cur;
                if consumed && let Some(c) = &g.chain {
                    self.put_ao_chain(c.staging.clone());
                }
            } else {
                let extent = wgpu::Extent3d { width: dispatch_size.0, height: dispatch_size.1, depth_or_array_layers: 1 };
                enc.copy_texture_to_texture(g.scratch[cur].texture().as_image_copy(), g.scratch[1 - cur].texture().as_image_copy(), extent);
                enc.copy_texture_to_texture(t.z_view.texture().as_image_copy(), g.hist_z.texture().as_image_copy(), extent);
            }
            drop(ao);
            if created {
                self.rebuild_main_bg();
            }
            if self.compiled.drs {
                self.drs_sizes.lock().unwrap().1 = dispatch_size;
            }
            let mut st = self.state.lock().unwrap();
            st.ao_made = st.cur_cam.map(|(vp, eye, fwd, _)| (vp, eye, fwd, producer_full));
            return Some((true, producer_full));
        }
        let ht = hdr.texture();
        if t.bind.as_ref().is_none_or(|(d, h, _)| d != dt || h != ht) {
            crate::hitch::mark(crate::hitch::Mark::BindGroupCreated, 1);
            // (`--sun-bounce`) the far sun map bound now (or its stand-in); `set_far_shadow_map` drops this group.
            let far = self.ao_sun.then(|| self.lighting_bound.lock().unwrap().far_shadow_map.clone());
            let mut entries = vec![
                wgpu::BindGroupEntry { binding: 0, resource: self.look_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(depth) },
                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(hdr) },
                wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(&t.ao_view) },
                wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::TextureView(&t.z_view) },
            ];
            if let Some(f) = far.as_ref() {
                entries.push(wgpu::BindGroupEntry { binding: 5, resource: wgpu::BindingResource::TextureView(f) });
            }
            let albedo = self.far_albedo_view(); // (`--bounce-color`) ring 1's albedo layer or its stand-in
            if let Some(a) = albedo.as_ref() {
                entries.push(wgpu::BindGroupEntry { binding: B_AO_FAR_ALBEDO, resource: wgpu::BindingResource::TextureView(a) });
            }
            if self.ao_iv {
                entries.push(wgpu::BindGroupEntry { binding: 9, resource: self.interior_volumes_buf.as_entire_binding() });
            }
            if let Some(c) = self.canopy.as_ref() {
                c.bind_entries(&mut entries); // (`--canopy-light`) the crowns' map
            }
            let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor { label: Some("ao-bg"), layout: &self.ao_bgl, entries: &entries });
            t.bind = Some((dt.clone(), ht.clone(), bg));
        }
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("ao"), timestamp_writes: tw });
            pass.set_pipeline(&self.ao_pipeline);
            pass.set_bind_group(0, &t.bind.as_ref().unwrap().2, &[]);
            pass.dispatch_workgroups(dispatch_size.0.div_ceil(8), dispatch_size.1.div_ceil(8), 1);
        }
        drop(ao);
        if created {
            self.rebuild_main_bg();
        }
        if self.compiled.drs {
            self.drs_sizes.lock().unwrap().1 = dispatch_size;
        }
        let mut st = self.state.lock().unwrap();
        st.ao_made = st.cur_cam.map(|(vp, eye, fwd, _)| (vp, eye, fwd, producer_full));
        Some((false, producer_full))
    }

    /// (`--ao-chain`, tests) the target, the view depth, the history and its depth,
    /// and whether the chain's own target exists.
    #[cfg(test)]
    pub(crate) fn ao_chain_textures(&self) -> Option<([wgpu::Texture; 4], bool)> {
        let ao = self.ao.lock().unwrap();
        let t = ao.as_ref()?;
        let g = t.gi.as_ref()?;
        let views = [&t.ao_view, &t.z_view, &g.scratch[1 - g.cur], &g.hist_z];
        Some((views.map(|v| v.texture().clone()), g.chain.is_some()))
    }

    /// (`--screen-gi`) the filter's group: the gather's blend and its depth into
    /// `out`, and (`--ao-chain`) the depth into the history `hist_z`.
    fn ao_filter_bind(&self, bgl: &wgpu::BindGroupLayout, blend: &wgpu::TextureView, z: &wgpu::TextureView, out: &wgpu::TextureView, hist_z: Option<&wgpu::TextureView>) -> wgpu::BindGroup {
        let mut entries = vec![
            wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(blend) },
            wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(z) },
            wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(out) },
        ];
        if self.compiled.drs {
            entries.push(wgpu::BindGroupEntry { binding: 3, resource: self.look_buf.as_entire_binding() });
        }
        if let Some(h) = hist_z {
            entries.push(wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::TextureView(h) });
        }
        self.device.create_bind_group(&wgpu::BindGroupDescriptor { label: Some("ao-gi-filter-bg"), layout: bgl, entries: &entries })
    }

    /// (`--ao-chain`) the filter with the history's depth as a second output
    /// (never with `--dynamic-res`, which keeps the copies).
    fn ao_filter_chain(&self) -> (wgpu::ComputePipeline, wgpu::BindGroupLayout) {
        let source = with_shader_features(self.compiled, ao_gi_filter_source).replace("// ac: ", "");
        let module = crate::pipeline_threads::module(&self.device, Some("surfaces_ao_gi_filter.wgsl"), &source);
        let texture = wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable: false }, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false };
        let storage = |format| wgpu::BindingType::StorageTexture { access: wgpu::StorageTextureAccess::WriteOnly, format, view_dimension: wgpu::TextureViewDimension::D2 };
        let entries = [(0, texture), (1, texture), (2, storage(AO_FORMAT)), (4, storage(AO_Z_FORMAT))]
            .map(|(binding, ty)| wgpu::BindGroupLayoutEntry { binding, visibility: wgpu::ShaderStages::COMPUTE, ty, count: None });
        let bgl = self.device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some("ao-gi-filter-chain-bgl"), entries: &entries });
        let layout = self.device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("ao-gi-filter-chain-layout"), bind_group_layouts: &[Some(&bgl)], immediate_size: 0 });
        let pipeline = self.device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("ao_gi_filter_chain"),
            layout: Some(&layout),
            module: &module,
            entry_point: Some("ao_gi_filter"),
            compilation_options: Default::default(),
            cache: None,
        });
        (pipeline, bgl)
    }

    /// (`--ao-chain`) The next `encode_ao` may leave its result where the light
    /// field feed or (`contact_follows`) the contact pass reads it. The caller
    /// ends the frame's chain with `finish_ao_chain`.
    pub(crate) fn request_ao_chain(&self, contact_follows: bool) {
        let mut c = self.ao_chain.lock().unwrap();
        c.requested = true;
        c.contact_follows = contact_follows;
    }

    /// (`--ao-chain`) Where this frame's occlusion is while not in the target,
    /// taken by the pass that reads it; with whether the contact pass follows.
    pub(crate) fn take_ao_chain(&self) -> (Option<wgpu::TextureView>, bool) {
        let mut c = self.ao_chain.lock().unwrap();
        (c.at.take(), c.contact_follows)
    }

    /// (`--ao-chain`) A pass left its result in `at`, not in the target.
    pub(crate) fn put_ao_chain(&self, at: wgpu::TextureView) {
        self.ao_chain.lock().unwrap().at = Some(at);
    }

    /// (`--ao-chain`) Copy the occlusion into its target if a pass of the chain did not run.
    pub(crate) fn finish_ao_chain(&self, enc: &mut wgpu::CommandEncoder) {
        let Some(at) = self.ao_chain.lock().unwrap().at.take() else { return };
        if let Some(t) = self.ao.lock().unwrap().as_ref() {
            enc.copy_texture_to_texture(at.texture().as_image_copy(), t.ao_view.texture().as_image_copy(), at.texture().size());
        }
    }

    /// (`--screen-reflect`, the reflect track) the occlusion pass's half-resolution
    /// view depth (group 1 binding 4, `lk_ao_z`), once made: the reflection
    /// pyramid's Hi-Z is built from it (sky_reflect.rs).
    pub(crate) fn ao_z_view(&self) -> Option<wgpu::TextureView> {
        self.ao.lock().unwrap().as_ref().map(|t| t.z_view.clone())
    }

    /// (`--rt-contact`) the occlusion target (rgba16f: bounce rgb, sky visibility a) and its
    /// half-resolution view depth, once made and written this frame (rt_contact.rs folds the
    /// traced near-field occlusion into it after `encode_ao`).
    pub fn ao_target_views(&self) -> Option<(wgpu::TextureView, wgpu::TextureView)> {
        if self.state.lock().unwrap().ao_made.is_none() {
            return None;
        }
        self.ao.lock().unwrap().as_ref().map(|t| (t.ao_view.clone(), t.z_view.clone()))
    }

    /// Bytes of the occlusion targets, once they exist.
    pub fn ao_bytes(&self) -> u64 {
        // (`--screen-gi`) + the scratch target and the history (8 + 8 + 4 bytes a texel).
        self.ao.lock().unwrap().as_ref().map(|t| t.size.0 as u64 * t.size.1 as u64 * (8 + 4 + if t.gi.is_some() { 20 } else { 0 })).unwrap_or(0)
    }

    /// (`--canopy-light`) the crowns' map round the eye (canopy.rs), when compiled in: eo-app
    /// writes it (props/canopy_feed.rs) as the props' tiles and the eye move.
    pub fn canopy(&self) -> Option<&crate::canopy::CanopyGpu> {
        self.canopy.as_ref()
    }

    /// Group 1 of the city pipelines.
    pub fn main_bind_group_layout(&self) -> &wgpu::BindGroupLayout {
        &self.main_bgl
    }

    /// Re-allocate the shadow map at another size (quality setting).
    pub fn set_options(&mut self, device: &wgpu::Device, mut options: LookOptions) {
        options.sky.aaa_aerial = (options.aaa_buildings & AAA_AERIAL) != 0;
        let pages = self.compiled.virtual_shadow_maps && crate::virtual_shadow::supported(&options);
        if options.shadow_map != self.options.shadow_map || pages != self.virtual_maps.is_some() {
            let side = options.shadow_map.max(256);
            let readable = self.shadow_array.texture().usage().contains(wgpu::TextureUsages::COPY_SRC);
            let (layers, array, bytes) = shadow_texture(device, side, pages, readable);
            let old = u64::from(self.shadow_array.texture().width()).pow(2) * 2 * self.shadow_layers.len() as u64;
            self.bytes -= old + self.virtual_maps.as_ref().map_or(0, |m| m.buffer_bytes());
            self.virtual_maps = pages.then(|| crate::virtual_shadow::Maps::new(device, side));
            self.bytes += bytes + self.virtual_maps.as_ref().map_or(0, |m| m.buffer_bytes());
            self.state.lock().unwrap().force_all = true;
            self.shadow_layers = layers;
            self.shadow_array = array;
            let _ = device;
            self.rebuild_main_bg();
        }
        if !options.ao {
            self.state.lock().unwrap().ao_made = None;
        }
        if options.shadow_slope_bias != self.options.shadow_slope_bias
            || options.stable_car_shadows != self.options.stable_car_shadows
            || options.z_stabilize != self.options.z_stabilize
        {
            self.state.lock().unwrap().force_all = true; // the maps were drawn with the other bias or schedule
        }
        // the stages and the weather; a new weather rebuilds the frame.
        self.set_sky_options(options.sky);
        // `--smooth-time`: the exposure's snaps and the histories' recuts (sky.rs);
        // turned off, the hour goes back to the hard path.
        let smooth = options.lighting.smooth_time;
        self.sky.set_smooth_time(smooth);
        // `--light-shadows`: the street lamps in SF's 3000 K LED colour (sky.rs `led_params`).
        self.sky.set_led_lamps(options.lighting.light_shadows > 0);
        if smooth != self.options.lighting.smooth_time {
            let mut s = self.state.lock().unwrap();
            s.frame = None;
            s.sky_base = None;
            if !smooth {
                s.soft = false;
                s.keys.clear();
            }
        }
        // `--photo-finish`: the photo pass, made the first time it is on (its bind
        // groups follow at the next `hdr_target`); the sky's air and bloom (sky.rs).
        if options.photo_finish > 0 && self.photo.is_none() {
            self.photo = Some(crate::photo::PhotoGpu::new(device, self.output_format, self.agx.clone()));
        }
        self.sky.set_photo_finish(options.photo_finish);
        // `--look cinematic`: the cinematic post pass, made the first time the look is on.
        if options.look.is_cinematic() && self.cine.is_none() {
            self.cine = Some(crate::cine_post::CineGpu::new(device, self.output_format, self.sky.room_air_buffer(), self.agx.clone()));
        }
        if options.look != self.options.look {
            self.state.lock().unwrap().frame = None; // the look's night exposure and fill (`cinematic_night`)
        }
        self.options = options;
    }

    /// (`--photo-tonemap` / `--no-photo-tonemap`) Toggle photographic filmic tone mapping and
    /// ground-weighted exposure metering (takes effect when `ShaderFeatures::photo_tonemap` is compiled in).
    pub fn set_photo_tonemap(&mut self, device: &wgpu::Device, on: bool) {
        let mut opts = self.options;
        opts.photo_tonemap = on;
        self.set_options(device, opts);
    }

    /// the output size the post targets were made for (1920 x 1080 before the first frame).
    pub fn out_size(&self) -> (u32, u32) {
        self.post.lock().unwrap().as_ref().map(|t| t.size).unwrap_or((1920, 1080))
    }

    /// (`--dynamic-res`) Set this frame's active scene sub-rect `(cur_rw, cur_rh)` and the previous
    /// frame's half-res AO sub-rect `(ao_w, ao_h)` matching `look.ao_vp`. Passing `(0, 0)` for `ao`
    /// keeps the last half-res AO sub-rect recorded by `encode_ao`.
    pub fn set_drs_active_size(&self, cur: (u32, u32), ao: (u32, u32)) {
        let mut g = self.drs_sizes.lock().unwrap();
        g.0 = if cur.0 > 0 && cur.1 > 0 {
            ((cur.0 & !1).max(2), (cur.1 & !1).max(2))
        } else {
            (0, 0)
        };
        if ao.0 > 0 && ao.1 > 0 {
            g.1 = ao;
        }
    }

    /// (`--dynamic-res`) Active scene sub-rect `(rw, rh)` for the current frame, or `out_size()` if unset.
    pub fn drs_active_size(&self) -> (u32, u32) {
        let out = self.out_size();
        let cur = self.drs_sizes.lock().unwrap().0;
        if cur.0 > 0 && cur.1 > 0 {
            (cur.0.min(out.0).max(1), cur.1.min(out.1).max(1))
        } else {
            out
        }
    }

    /// (`--dynamic-res`) Half-res AO sub-rect recorded by the previous `encode_ao`.
    pub fn drs_ao_size(&self) -> (u32, u32) {
        self.drs_sizes.lock().unwrap().1
    }

    /// Effective internal render scale (`1.0` when TAAU/DRS/SSAA is compiled out or inactive).
    /// DRS (`<= 1.0`, requires TAA) -> SSAA (`1.0..=2.0`, works with TSR, TAA, CMAA2, and Off) ->
    /// Upscale (`0.5..=1.0`, temporal TSR/TAAU with TAA or clamped Lanczos2 with CMAA2/Off) -> `1.0`.
    pub fn effective_render_scale(&self) -> f32 {
        let o = self.sky.options();
        if self.compiled.drs && (o.taa || o.metalfx) && o.drs_target_fps > 0.0 {
            let out = self.out_size();
            let cur = self.drs_sizes.lock().unwrap().0;
            if cur.0 > 0 && out.0 > 0 {
                return (cur.0 as f32 / out.0 as f32).clamp(RENDER_SCALE_MIN, 1.0);
            }
            return 1.0;
        }
        if self.compiled.ssaa && o.render_scale > 1.001 {
            return o.render_scale.clamp(1.0, RENDER_SCALE_MAX);
        }
        if self.compiled.taau && o.render_scale < 0.999 {
            o.render_scale.clamp(RENDER_SCALE_MIN, 1.0)
        } else {
            1.0
        }
    }

    /// Internal scene render size `(rw, rh)` for geometry, AO, velocity, and volumetrics (`== out_size()` when scale == 1.0).
    pub fn render_size(&self) -> (u32, u32) {
        let out = self.out_size();
        let o = self.sky.options();
        if self.compiled.drs && (o.taa || o.metalfx) && o.drs_target_fps > 0.0 {
            let cur = self.drs_sizes.lock().unwrap().0;
            if cur.0 > 0 && cur.1 > 0 {
                return (cur.0.min(out.0).max(1), cur.1.min(out.1).max(1));
            }
            return out;
        }
        scaled_render_size_clamped(out, self.effective_render_scale(), self.device.limits().max_texture_dimension_2d)
    }

    /// Whether pure-WGSL compute CMAA2 (`--cmaa2`) is active at runtime.
    pub fn cmaa2_active(&self) -> bool {
        self.sky.options().cmaa2
    }

    /// Whether native Apple MetalFX Temporal Scaler (`--metalfx`) is supported, compiled,
    /// requested, and in valid `<= 1.0x` scale range at runtime.
    pub fn metalfx_active(&self) -> bool {
        let o = self.sky.options();
        o.metalfx && self.sky.metalfx_supported() && self.sky.metalfx_compiled() && self.effective_render_scale() <= 1.001
    }

    /// Current frame exposure for post-resolve passes (`cmaa2` perceptual HDR transform).
    pub fn current_exposure(&self) -> f32 {
        if let Some(e) = self.sky.drawn_exposure() {
            if e.is_finite() && e > 1e-4 {
                return e as f32;
            }
        }
        let st = self.state.lock().unwrap();
        if let Some(f) = &st.frame {
            if f.exposure.is_finite() && f.exposure > 1e-4 {
                return f.exposure as f32;
            }
        }
        1.0
    }

    /// Whether Pillar 5 TAA polish (`--taa-polish`) is both compiled in and active at runtime.
    pub fn taa_polish_active(&self) -> bool {
        self.compiled.taa_polish && self.sky.options().taa_polish
    }

    /// Whether pure-WGSL TSR (`--tsr`) is both compiled in and active at runtime.
    pub fn tsr_active(&self) -> bool {
        let o = self.sky.options();
        self.compiled.tsr && o.tsr && o.taa
    }

    /// Whether dynamic resolution scaling (`--dynamic-res`) is both compiled in and active at runtime.
    pub fn drs_active(&self) -> bool {
        let o = self.sky.options();
        self.compiled.drs && o.drs_target_fps > 0.0 && (o.taa || o.metalfx)
    }

    /// Runtime Pillar 5 bitmask written to `LookUniform::fog_color.w` (strictly `0` on `medium` default).
    fn pillar5_mask(&self) -> u32 {
        let o = self.sky.options();
        let mut m = 0u32;
        if self.compiled.taa_polish && o.taa_polish {
            m |= P5_BIT_TAA_POLISH;
        }
        if self.effective_render_scale() < 0.999 {
            m |= P5_BIT_TAAU;
        }
        if self.compiled.rcas && o.rcas {
            m |= P5_BIT_RCAS;
        }
        if self.compiled.auto_exposure_v2 && o.auto_exposure_v2 {
            m |= P5_BIT_AUTO_EXP_V2;
        }
        if self.compiled.dof && o.dof {
            m |= P5_BIT_DOF;
        }
        if self.compiled.motion_blur && o.motion_blur {
            m |= P5_BIT_MOTION_BLUR;
        }
        if self.compiled.bloom_karis && o.bloom_karis {
            m |= P5_BIT_BLOOM_KARIS;
        }
        if self.compiled.motion_vectors && o.motion_vectors {
            m |= P5_BIT_MOTION_VECTORS;
            if vel_debug_enabled() {
                m |= P5_BIT_VEL_DEBUG;
            }
        }
        if self.compiled.tsr && o.tsr && o.taa {
            m |= P5_BIT_TSR;
            if history_uncover() {
                m |= P5_BIT_HISTORY_UNCOVER;
            }
        }
        if self.compiled.drs && o.drs_target_fps > 0.0 && (o.taa || o.metalfx) {
            m |= P5_BIT_DRS;
        }
        if o.cmaa2 {
            m |= P5_BIT_CMAA2;
        }
        if self.metalfx_active() {
            m |= P5_BIT_METALFX;
        }
        m
    }

    /// Record tunnel bore depth (metres inside bore, `None` outside) for `--auto-exposure-v2`.
    pub fn set_bore_depth(&self, depth_m: Option<f64>) {
        *self.bore_depth_m.lock().unwrap() = depth_m;
    }

    /// Record covered parking-garage indoor share (`0.0..=1.0`, `0.0` outdoors) for `--garage-enclosure`.
    pub fn set_garage_indoor(&self, share: f32) {
        *self.garage_indoor.lock().unwrap() = share;
    }

    /// Set or clear the per-frame non-history HDR view override for `post_source_view` (Photo Mode).
    pub(crate) fn set_post_hdr_override(&self, view: Option<wgpu::TextureView>) {
        *self.post_hdr_override.lock().unwrap() = view;
    }

    /// whether the passes after the city pass need the scene's depth.
    pub fn sky_wants_depth(&self) -> bool {
        let o = self.sky.options();
        o.any_post() || o.ssr
    }

    /// change the sky stages or the weather at run time (A/B, captures).
    pub fn set_sky_options(&self, o: crate::sky::SkyOptions) {
        // the night exposure solve meets the display transform the frame is drawn with
        eo_look::tone::set_filmic(o.filmic);
        eo_look::tone::camera::set_camera_look(self.cam_switches.look && o.filmic);
        if self.sky.options() != o {
            self.sky.set_options(o);
            let mut s = self.state.lock().unwrap();
            s.frame = None;
            s.weather_key = ((i64::MIN, 0, 0), [0; 5]);
            s.force_all = true;
        }
    }

    /// record whether this frame's depth is usable by the sky passes
    /// (single-sample, bindable); the next update writes it into the uniform.
    pub fn set_sky_depth_ok(&self, ok: bool) {
        self.sky_depth_ok.store(ok, std::sync::atomic::Ordering::Relaxed);
    }

    /// the lights' gather and clusters (before the city pass).
    pub fn encode_sky_lights(&self, enc: &mut wgpu::CommandEncoder, agents: Option<&crate::agents::AgentsGpu>, props: Option<&crate::props::PropsGpu>, ts: Option<(&wgpu::QuerySet, u32)>) {
        self.sky.bind_props(props.map(|p| (p.lights_buffer(), p.light_count_buffer())));
        self.sky.bind_agents(agents.map(|a| a.sky_buffers()));
        self.sky.encode_lights(enc, ts);
    }

    /// after the occlusion pass: luminaires and rain, the agents'
    /// velocity, the volume, the resolve and the bloom; post then reads the
    /// resolved frame.
    pub fn encode_sky_after(&self, enc: &mut wgpu::CommandEncoder, depth: &wgpu::TextureView, hdr: &wgpu::TextureView, agents: Option<&crate::agents::AgentsGpu>, ts: Option<(&wgpu::QuerySet, u32)>) {
        self.encode_sky_after_with(enc, depth, hdr, agents, ts, &mut |_, _| {});
    }

    /// `encode_sky_after` with a hook between the volume and the resolve (the
    /// renderer's lit fog, see `SkyGpu::encode_after` for what `mid` may do).
    pub fn encode_sky_after_with(
        &self,
        enc: &mut wgpu::CommandEncoder,
        depth: &wgpu::TextureView,
        hdr: &wgpu::TextureView,
        agents: Option<&crate::agents::AgentsGpu>,
        ts: Option<(&wgpu::QuerySet, u32)>,
        mid: &mut dyn FnMut(&mut wgpu::CommandEncoder, bool),
    ) {
        let dt = depth.texture();
        let depth_now = dt.sample_count() == 1 && dt.usage().contains(wgpu::TextureUsages::TEXTURE_BINDING) && dt.format() == crate::DEPTH_FORMAT;
        self.set_sky_depth_ok(depth_now);
        let r = self.sky.encode_after(enc, &self.look_buf, &self.shadow_array, &self.cmp_sampler, depth, hdr, agents, self, ts, depth_now, mid);
        self.post_source.store(r.map(|p| p as u32 + 1).unwrap_or(0), std::sync::atomic::Ordering::Relaxed);
    }

    /// Staged Pillar 5 sky pass up through `sky-resolve` (skipping `sky-bloom` so wire overlays,
    /// DoF, Motion Blur, and `cine_camera` exposure adapt can run cleanly before bloom).
    /// Returns `(parity, metalfx_job)`.
    pub(crate) fn encode_sky_resolve_with(
        &self,
        enc: &mut wgpu::CommandEncoder,
        depth: &wgpu::TextureView,
        hdr: &wgpu::TextureView,
        agents: Option<&crate::agents::AgentsGpu>,
        ts: Option<(&wgpu::QuerySet, u32)>,
        mid: &mut dyn FnMut(&mut wgpu::CommandEncoder, bool),
        vel_extra: &mut dyn FnMut(&mut wgpu::RenderPass<'_>, bool),
    ) -> (Option<usize>, Option<crate::sky::MetalFxJob>) {
        let dt = depth.texture();
        let depth_now = dt.sample_count() == 1 && dt.usage().contains(wgpu::TextureUsages::TEXTURE_BINDING) && dt.format() == crate::DEPTH_FORMAT;
        self.set_sky_depth_ok(depth_now);
        let (r, mfx) = self.sky.encode_after_no_bloom(enc, &self.look_buf, &self.shadow_array, &self.cmp_sampler, depth, hdr, agents, self, ts, depth_now, mid, vel_extra);
        self.post_source.store(r.map(|p| p as u32 + 1).unwrap_or(0), std::sync::atomic::Ordering::Relaxed);
        (r, mfx)
    }

    /// (`--render-scale < 1.0` / `--dynamic-res`) Edge-aware depth-only upsample from scaled
    /// internal scene depth (`active_size`) into caller's native output depth (`out_size`) so
    /// post-resolve wires, DoF, Motion Blur, and Photo Mode run seamlessly at native resolution.
    pub(crate) fn encode_taau_depth_upsample(
        &self,
        enc: &mut wgpu::CommandEncoder,
        scaled_depth: &wgpu::TextureView,
        native_depth: &wgpu::TextureView,
    ) {
        let mut g = self.taau_depth.lock().unwrap();
        let up = g.get_or_insert_with(|| TaauDepthUpsample::new(&self.device, self.taau_depth_buf.is_some()));
        let buf = self.taau_depth_buf.as_ref().unwrap_or_else(|| up.fallback_buf.as_ref().expect("fallback buffer"));
        let st = scaled_depth.texture();
        let nt = native_depth.texture();
        let active = if self.drs_active() {
            let cur = self.drs_sizes.lock().unwrap().0;
            if cur.0 > 0 && cur.1 > 0 {
                (cur.0.min(st.width()).max(1), cur.1.min(st.height()).max(1))
            } else {
                (st.width(), st.height())
            }
        } else {
            (st.width(), st.height())
        };
        let wanted = [active.0, active.1, nt.width(), nt.height()];
        {
            let mut written = self.taau_depth_written.lock().unwrap();
            if *written != wanted {
                use wgpu::util::DeviceExt;
                let staging = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("taau-depth-upsample-u-stage"),
                    contents: bytemuck::cast_slice(&wanted),
                    usage: wgpu::BufferUsages::COPY_SRC,
                });
                enc.copy_buffer_to_buffer(&staging, 0, buf, 0, 16);
                *written = wanted;
            }
        }
        if up.cached.as_ref().is_none_or(|(t, _)| t != st) {
            crate::hitch::mark(crate::hitch::Mark::BindGroupCreated, 1);
            let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("taau-depth-upsample-bg"),
                layout: &up.bgl,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(scaled_depth) },
                    wgpu::BindGroupEntry { binding: 1, resource: buf.as_entire_binding() },
                ],
            });
            up.cached = Some((st.clone(), bg));
        }
        let bg = &up.cached.as_ref().unwrap().1;
        let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("taau-depth-upsample"),
            color_attachments: &[],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: native_depth,
                depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(0.0), store: wgpu::StoreOp::Store }),
                stencil_ops: None,
            }),
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        pass.set_pipeline(&up.pipeline);
        pass.set_bind_group(0, bg, &[]);
        pass.draw(0..3, 0..1);
    }

    /// (`--cine-camera`) Run histogram exposure adaptation BEFORE `sky-bloom` so bloom binding 6
    /// reads fresh `cam_state.gain`. Writes `lighting::Q_CINE_CAMERA` (or an empty span when off).
    pub(crate) fn encode_cine_camera(
        &self,
        enc: &mut wgpu::CommandEncoder,
        src_hdr: Option<&wgpu::TextureView>,
        lts: crate::lighting::Ts<'_>,
    ) {
        if let (Some(c), true) = (&self.cine, self.options.look.is_cinematic()) {
            if let Some(src) = src_hdr {
                c.encode_camera_view(enc, &self.device, &self.look_buf, src, &self.sky.uniform, self.sky.linear_sampler(), lts);
            } else {
                let src = self.post_source.load(std::sync::atomic::Ordering::Relaxed) as usize;
                c.encode_camera_timed(enc, src, lts);
            }
        } else {
            crate::lighting::empty_span(enc, lts, crate::lighting::Q_CINE_CAMERA, "cine-camera (off)");
        }
    }

    /// Bloom pass reading `src_hdr` (post-wire / DoF / Motion Blur when active, else `t.hist[parity]`)
    /// and binding `--cine-camera`'s `cam_state` buffer at binding 6 for synchronized bloom threshold.
    pub(crate) fn active_meter_buffer(&self) -> Option<&wgpu::Buffer> {
        self.cine.as_ref()
            .filter(|_| self.options.look.is_cinematic() && self.sky.camera_on(&self.sky.options()))
            .and_then(|c| c.camera_state_buffer())
    }

    pub(crate) fn encode_sky_bloom(
        &self,
        enc: &mut wgpu::CommandEncoder,
        parity: Option<usize>,
        src_hdr: Option<&wgpu::TextureView>,
        ts: Option<(&wgpu::QuerySet, u32)>,
    ) {
        let cam_state = self.active_meter_buffer();
        self.sky.encode_bloom(enc, parity, src_hdr, cam_state, ts);
    }

    /// (bench captures) The look's and the sky's frame counters move on to the
    /// next multiple of `period` (sky.rs `align_frame_phase`; here the grain's
    /// and the photo finish's phase), so a capture's frames do not depend on
    /// its settle's length.
    pub fn align_frame_phase(&self, period: u32) {
        {
            let mut s = self.state.lock().unwrap();
            s.frame_index = (s.frame_index / period + 1).wrapping_mul(period);
        }
        self.sky.align_frame_phase(period);
    }

    /// The clock (hours, 0..24); the sky model and light rig follow on the next update.
    pub fn set_time_of_day(&self, hour: f64) {
        let mut s = self.state.lock().unwrap();
        // (a soft path in force hands over: the frame is built at this hour, not blended)
        if s.hour != hour || s.soft {
            s.hour = hour;
            s.frame = None;
            s.force_all = true;
        }
        s.soft = false;
    }

    /// `--smooth-time`'s soft path: the clock has moved on to `hour` (wrapped
    /// to 0..24). The look is the blend of the keyframes either side of it
    /// (`smooth_time::Keys`, at most one built on this thread a frame); no
    /// cascade refit is forced (they refit once the key light has turned
    /// `smooth_time::REFIT_DEG` from a cascade's fit). Without the option it
    /// is `set_time_of_day`.
    pub fn set_time_of_day_smooth(&self, hour: f64) {
        if !self.options.lighting.smooth_time {
            return self.set_time_of_day(hour);
        }
        let hour = hour.rem_euclid(24.0);
        let mut s = self.state.lock().unwrap();
        if s.hour != hour || !s.soft {
            s.hour = hour;
            s.frame = None;
        }
        s.soft = true;
    }

    /// Keyframes the soft path built on the render thread, and took from its worker.
    pub fn smooth_time_keys(&self) -> (u64, u64) {
        let s = self.state.lock().unwrap();
        (s.keys.built, s.keys.prefetched)
    }

    /// the look uniform buffer (the probe's sky fill reads it).
    pub fn look_buffer(&self) -> &wgpu::Buffer {
        &self.look_buf
    }

    /// the rig follows the scene probe's measured transfer (None:
    /// the JS fallback yield). The frame is rebuilt only when it moves by more
    /// than 0.005 (the readback lands once per capture).
    pub fn set_transfer(&self, transfer: Option<f64>) {
        let mut s = self.state.lock().unwrap();
        let changed = match (s.transfer, transfer) {
            (Some(a), Some(b)) => (a - b).abs() > 0.005,
            (None, None) => false,
            _ => true,
        };
        if changed {
            s.transfer = transfer;
            // Re-solve the fill only (no sky integration on the render thread).
            // a weather frame carries its own fill terms: rebuilt instead.
            // (`--smooth-time`: the cubic rig; the soft path's keyframes follow the transfer.)
            s.frame = if s.terms.is_some() || s.soft {
                None
            } else if self.options.lighting.smooth_time {
                s.frame.map(|f| f.retarget_interp(transfer, eo_look::rig::Interp::MonotoneCubic))
            } else {
                s.frame.map(|f| f.retarget(transfer))
            };
        }
    }

    pub fn transfer(&self) -> Option<f64> {
        self.state.lock().unwrap().transfer
    }

    pub fn time_of_day(&self) -> f64 {
        self.state.lock().unwrap().hour
    }

    /// The range fog's far end the passes apply (the look uniform's `fog.y`):
    /// pushed out of reach (2e7 m) when the volume carries the aerial
    /// perspective (the atmosphere on and the sky's terms in), else the
    /// frame's aerial far end. Stage L5 (the cinematic look): the sea's "all
    /// fogged" test reads this, not the aerial far end the volume replaced.
    pub fn fog_far_in_use(&self) -> f32 {
        let atmo_ap = self.sky.options().atmosphere && self.state.lock().unwrap().terms.is_some();
        if atmo_ap { 2.0e7 } else { self.frame().aerial.far as f32 }
    }

    /// A different tangent frame may start at the same eye and orientation.
    /// Camera motion alone cannot invalidate the parked lighting history.
    pub(crate) fn invalidate_region(&self) {
        let mut st = self.state.lock().unwrap();
        st.ao_made = None;
        st.pending = None;
        st.last_eye = None;
        st.cur_cam = None;
        st.force_all = true;
        st.cascade_dirs.fill(None);
        drop(st);
        self.sky.invalidate_region();
    }

    /// Drop the cached look frame, so the next `frame()` rebuilds it (for a
    /// change the frame's weather key does not see, such as a shot's date or
    /// sky). Called by nothing yet.
    pub fn invalidate(&self) {
        self.state.lock().unwrap().frame = None;
    }

    /// Restrict this capture to a subset of the lighting options in force.
    pub fn set_transport_selection(&self, selection: crate::transport::Selection) {
        self.state.lock().unwrap().transport = selection;
    }

    /// The look frame in force (built on demand). sky: with any sky stage on,
    /// the frame of the weather in force (its sky model, the weather's fill,
    /// the moon key, the night exposure; eo-sky `frame::look_frame`), rebuilt
    /// when the weather moves; with every stage off, the JS clear frame as before.
    pub fn frame(&self) -> LookFrame {
        let mut f = self.frame_built();
        if self.compiled.source_lighting {
            source_light_frame(&mut f, self.compiled.photoreal || self.compiled.game_cinematic);
        }
        if self.options.dome_env {
            // (`--dome-yield`) When physical daylight (`--phys-sky`) owns `env_sh`,
            // never overwrite its calibrated Rayleigh+Mie+ground-bounce SH with the
            // legacy cloudless Preetham cobalt dome. During twilight/overcast transitions,
            // blend `dome_env` onto the non-physical rig share only; `--no-dome-yield`
            // restores `phys_w = 0.0` (the pre-yield frame).
            let phys_w = if self.options.dome_yield && self.sky.options().phys_sky {
                let st = self.state.lock().unwrap();
                st.daylight.as_ref().map(|(_, d)| d.weight).or_else(|| st.terms.map(|t| t.daylight_weight)).unwrap_or(0.0).clamp(0.0, 1.0)
            } else {
                0.0
            };
            if phys_w < 1.0 {
                return self.with_dome_env(f, phys_w); // (`--dome-env`)
            }
        }
        f
    }

    /// (`--dome-env`) the frame's environment SH with the painted dome's colour
    /// (eo-look `env_sh_with_dome_colour`), integrated once per frame built,
    /// applied only to the legacy rig's share (`1 - phys_w`) when `--dome-yield`
    /// is active so physical daylight's calibrated sky + sunlit-ground SH stays intact.
    fn with_dome_env(&self, mut f: LookFrame, phys_w: f64) -> LookFrame {
        let key = (f.hour.to_bits(), f.env_sh.map(|c| c.map(f64::to_bits)));
        let mut c = self.dome_env.lock().unwrap();
        let dome = if let Some((_, sh)) = c.as_ref().filter(|(k, _)| *k == key) {
            *sh
        } else {
            let sh = eo_look::env_sh_with_dome_colour(&f.model, &f.env_sh);
            *c = Some((key, sh));
            sh
        };
        f.env_sh = blend_dome_env_sh(&dome, &f.env_sh, phys_w);
        f
    }

    fn frame_built(&self) -> LookFrame {
        let opts = self.sky.options(); // sky
        let legacy = opts == crate::sky::SkyOptions::off();
        // the frame is graded with the weather of the world clock's whole second (`weather_tick`;
        // `weather` without the continuous weather): a regrade builds the physical daylight (~6 ms
        // a build, two on the soft path) when the weather's haze moved, so through a change of
        // rung it stays at most once a world second as before; the frame's own uniforms take the
        // weather at the instant (sky.rs `update`).
        let w = if legacy { None } else { Some(self.sky.weather_tick()) };
        // the exposure the frame was drawn with (metered, adapted), for the frame's readers.
        let drawn = if legacy { None } else { self.sky.drawn_exposure() };
        let mut s = self.state.lock().unwrap();
        let (h, t) = (s.hour, s.transfer);
        // `--smooth-time`: the cubic rig, the blended moon key, the ramped vehicle lamps.
        let smooth = self.options.lighting.smooth_time;
        // (`--look cinematic`, stage L4) the golden hour applied to the frame (eo-sky `apply_with`).
        let fo = eo_sky::frame::FrameOptions { smooth, cinematic: opts.cinematic };
        if let Some(w) = w {
            let key = (crate::sky::weather_key(&w), eo_sky::clouds::sky_key(&w));
            if s.weather_key != key {
                s.weather_key = key;
                s.frame = None;
            }
            if s.frame.is_none() && s.soft {
                // the soft path: the blend of the keyframes either side of the hour.
                let inputs = crate::smooth_time::KeyInputs { weather: Some(w), weather_key: key.0, moon_day: opts.moon_day, transfer: t, cinematic: opts.cinematic };
                let fi = s.frame_index;
                let (mut f, mut terms) = s.keys.frame(h, inputs, fi, true);
                if let Some(tm) = terms.as_mut() {
                    self.light_weather_frame(&mut s, &opts, &w, true, &mut f, tm);
                }
                Self::lamp_units(opts.lamp_units, &f, terms.as_mut()); // (`--lamp-units`)
                self.night_photometry(opts.night_photometry, &mut f, terms.as_mut()); // (`--night-photometry`)
                s.frame = Some(f);
                s.terms = terms;
            }
            if s.frame.is_none() {
                let _span = crate::hitch::span(crate::hitch::Phase::LookFrame);
                crate::hitch::mark(crate::hitch::Mark::LookFrameRebuilt, 1);
                let c = eo_sky::Conditions { hour: h, weather: w, moon_day: opts.moon_day };
                // the sky is integrated once per hour and weather; a new
                // probe transfer (each capture) re-solves only the fill from it.
                let mut profile = format!("{:?}", eo_sky::weather::sky_profile(&w.profile));
                if smooth {
                    profile.push_str(" smooth"); // a base of the cubic rig
                }
                let day = eo_look::sun::day_of_year();
                if s.sky_base.as_ref().is_none_or(|(bh, bd, bp, _)| *bh != h || *bd != day || *bp != profile) {
                    s.sky_base = Some((h, day, profile, eo_sky::frame::base_frame_with(&c, t, fo)));
                }
                let (mut f, mut terms) = eo_sky::frame::look_frame_from_with(&s.sky_base.as_ref().unwrap().3, &c, t, fo);
                self.light_weather_frame(&mut s, &opts, &w, false, &mut f, &mut terms);
                Self::lamp_units(opts.lamp_units, &f, Some(&mut terms)); // (`--lamp-units`)
                self.night_photometry(opts.night_photometry, &mut f, Some(&mut terms)); // (`--night-photometry`)
                s.frame = Some(f);
                s.terms = Some(terms);
            }
            let mut fr = s.frame.unwrap();
            if let Some(e) = drawn {
                fr.exposure = e; // sky
            }
            return fr;
        }
        s.terms = None;
        if s.frame.is_none() && s.soft {
            let inputs = crate::smooth_time::KeyInputs { weather: None, weather_key: (0, 0, 0), moon_day: opts.moon_day, transfer: t, cinematic: opts.cinematic };
            let fi = s.frame_index;
            let (f, _) = s.keys.frame(h, inputs, fi, true);
            s.frame = Some(f);
        }
        *s.frame.get_or_insert_with(|| {
            let _span = crate::hitch::span(crate::hitch::Phase::LookFrame);
            crate::hitch::mark(crate::hitch::Mark::LookFrameRebuilt, 1);
            if smooth {
                LookFrame::with_sky_profile_interp(h, t, eo_look::sky::Profile::clear_with_look(&eo_look::look::LOOK), eo_look::rig::Interp::MonotoneCubic)
            } else {
                LookFrame::with_transfer(h, t)
            }
        })
    }

    /// (`--look cinematic`) the cinematic post pass, once the look has been on.
    pub fn cine(&self) -> Option<&crate::cine_post::CineGpu> {
        self.cine.as_ref()
    }

    /// The light of a weather frame `frame` has built (the hard path's frame and the
    /// soft path's blend): the physical daylight (eo-look `phys`) in place of the rig
    /// while the sun is up (`--no-phys-sky`), the incident meter's exposure (EV100,
    /// `--no-ev100`), the night without the rig's rim (`--no-night-shaping`), the street
    /// lamps on their photocells (`--no-lamp-photocell`), and last the cinematic look's
    /// night (`--look cinematic`; after the meter, whose exposure it shifts).
    /// `soft` (`--smooth-time`'s soft path, the hour moving every frame): the
    /// daylight is integrated at the keyframe minutes either side of the hour
    /// (once a clock minute, as the keyframes are) and blended between them
    /// (`lerp_daylight`), not integrated every frame; else for the frame's own sun.
    fn light_weather_frame(&self, s: &mut State, opts: &crate::sky::SkyOptions, w: &eo_sky::WeatherState, soft: bool, f: &mut LookFrame, terms: &mut eo_sky::SkyTerms) {
        if opts.phys_sky {
            use eo_look::phys::Daylight;
            use std::sync::Arc;
            let day = eo_look::sun::day_of_year();
            let density = eo_sky::frame::daylight_density(w);
            // the ground the sky light sees from the eye (eo-look `phys::ground_albedo_at`).
            let eye = s.cur_cam.map_or([0.0; 3], |c| [c.1.x as f64, c.1.y as f64, c.1.z as f64]);
            let ground = eo_look::phys::ground_albedo_at(eye);
            // (`--sky-ground-light`) the region's ground under the air (eo-look `phys::regional_albedo`).
            let air_ground = opts.sky_ground_light.then(eo_look::phys::regional_albedo);
            // what a daylight is made for (`DaylightKey`), its sun and its weight (eo-sky `frame::daylight_weight`)
            let made_for = |hour: f64, sun: eo_look::sun::Sun| {
                let weight = eo_look::phys::weather_weight(sun.altitude_deg, w.profile.overcast);
                ((hour.to_bits(), density.to_bits(), weight.to_bits(), day.to_bits(), ground.map(|a| (a * 256.0).round() as i64)), weight)
            };
            let d = if soft {
                let step = crate::smooth_time::KEY_INTERVAL_H;
                let lo = (s.hour / step).floor() * step;
                let at = |s: &mut State, hour: f64| -> Arc<Daylight> {
                    let sun = eo_look::sun::sun_direction(hour);
                    let (key, weight) = made_for(hour, sun);
                    if let Some((_, d)) = s.soft_daylight.iter().find(|(k, _)| *k == key) {
                        return d.clone();
                    }
                    let d = Arc::new(Daylight::new_with_ground_light(sun.dir(), density, weight, ground, air_ground));
                    s.soft_daylight.push((key, d.clone()));
                    if s.soft_daylight.len() > 3 {
                        s.soft_daylight.remove(0);
                    }
                    d
                };
                let (a, b) = (at(s, lo), at(s, lo + step));
                let d = Arc::new(lerp_daylight(&a, &b, (s.hour - lo) / step));
                s.daylight = Some((made_for(s.hour, f.model.sun).0, d.clone()));
                d
            } else {
                let (key, weight) = made_for(s.hour, f.model.sun);
                if s.daylight.as_ref().is_none_or(|(k, _)| *k != key) {
                    s.daylight = Some((key, Arc::new(Daylight::new_with_ground_light(f.model.sun.dir(), density, weight, ground, air_ground))));
                }
                s.daylight.as_ref().unwrap().1.clone()
            };
            eo_sky::frame::apply_daylight(f, terms, &d);
        } else {
            s.daylight = None;
        }
        if opts.ev100 {
            eo_sky::frame::apply_ev100(f, terms);
        }
        if opts.night_shaping {
            eo_sky::frame::apply_night_shaping(f, terms);
        }
        // the street lamps on their photocells (`--no-lamp-photocell`: the sun-altitude ramp)
        if self.cam_switches.photocell {
            terms.lamps_on = eo_sky::night::lamps_on_photocell(f, &terms.weather);
        }
        self.cinematic_night(f, Some(terms));
        // (`--dusk-contrast`, natural_sky.rs) the rig's fill follows the twilight's own fall.
        let fill = eo_look::math::luminance(f.hemi_sky) + eo_look::math::luminance(f.ambient);
        let k = crate::natural_sky::fill_factor(f.model.sun.altitude_deg, fill, crate::natural_sky::dusk_strength());
        if k < 1.0 {
            f.hemi_sky = f.hemi_sky.map(|v| v * k);
            f.hemi_ground = f.hemi_ground.map(|v| v * k);
            f.ambient = f.ambient.map(|v| v * k);
            f.rig.environment_intensity *= k;
        }
    }

    /// (`--look cinematic`, stage L1) the night of the look on a frame `frame` has
    /// built: the night fill keeps more of its colour (eo-sky
    /// `night::cinematic_night_fill`) and the exposure's night share takes the
    /// cinematic night solve (`night::cinematic_night_shift`: unlit ground at
    /// 3.5/255 through the cinematic display). Nothing without the look.
    fn cinematic_night(&self, f: &mut LookFrame, terms: Option<&mut eo_sky::SkyTerms>) {
        if !self.options.look.is_cinematic() {
            return;
        }
        let Some(t) = terms else { return };
        eo_sky::night::cinematic_night_fill(f, t.nightness);
        // only the night solve's share moves (the day part is the frame's, stage L4's included).
        t.exposure_target += eo_sky::night::cinematic_night_shift(f);
        f.exposure = t.exposure_target;
    }

    /// (`--night-photometry`) the night on one photometric scale on a frame
    /// `frame` has built (after `cinematic_night`): the lamps' units per lux
    /// with the practicals' gain and the exposure's night share metered on the
    /// lit street (eo-sky `night_photometry::apply`). Nothing without the switch.
    /// (`--lamp-units`) the share of the city's lamp units switched on
    /// (eo-sky `lamp_units::population_on`: none in sun, all by the blue hour,
    /// earlier under cloud) in place of the JS's one dimmer; the shaders turn
    /// each unit on or off by it (`lu_factor`).
    fn lamp_units(on: bool, f: &LookFrame, terms: Option<&mut eo_sky::SkyTerms>) {
        if !on {
            return;
        }
        let Some(t) = terms else { return };
        t.lamps_on = eo_sky::lamp_units::population_on(f.model.sun.altitude_deg, t.weather.profile.brightness);
        // (`--lamps-come-on`, natural_sky.rs) each lamp by its own photocell level
        if crate::natural_sky::lamps_come_on() {
            let sun = &f.model.sun;
            t.lamps_on = crate::natural_sky::lamp_share(sun.altitude_deg, t.weather.profile.brightness, sun.hour_angle_deg < 0.0);
        }
    }

    fn night_photometry(&self, on: bool, f: &mut LookFrame, terms: Option<&mut eo_sky::SkyTerms>) {
        if !on {
            return;
        }
        let Some(t) = terms else { return };
        let cinematic = self.options.look.is_cinematic();
        if crate::natural_sky::calibrated_night() {
            eo_sky::night_photometry::apply_calibrated(f, t, cinematic, crate::agx::enabled());
        } else {
            eo_sky::night_photometry::apply(f, t, cinematic);
        }
    }

    /// the weather and night terms of the frame in force (None with every sky stage off).
    pub fn sky_terms(&self) -> Option<eo_sky::SkyTerms> {
        let _ = self.frame();
        self.state.lock().unwrap().terms
    }

    /// The shadow counter buffer (see `SHADOW_COUNTER_WORDS`).
    pub fn shadow_counter_buffer(&self) -> &wgpu::Buffer {
        &self.shadow_counters
    }

    /// the camera look's table and sampler (look_camera.wgsl), uploaded on the first update.
    pub fn camera_lut(&self) -> (&wgpu::TextureView, &wgpu::Sampler) {
        (&self.cam_lut.view, &self.cam_lut.sampler)
    }

    /// whether the scene meter sets the exposure: its switch, with the sky's meter on,
    /// disabled whenever the GPU camera meter (`--cine-camera`) is active to prevent
    /// double metering and eliminate `SceneMeter`'s blocking CPU readback stall.
    pub fn scene_meter_active(&self) -> bool {
        self.cam_switches.meter && self.sky.options().meter && !self.sky.camera_on(&self.sky.options())
    }

    /// the display transform's shoulder as a scene value (eo-sky `night::display_shoulder`), per transform.
    fn display_shoulder(&self) -> f64 {
        static CAMERA: std::sync::OnceLock<f64> = std::sync::OnceLock::new();
        static OTHER: std::sync::OnceLock<f64> = std::sync::OnceLock::new();
        if eo_look::tone::camera::camera_look_on() { *CAMERA.get_or_init(eo_sky::night::display_shoulder) } else { *OTHER.get_or_init(eo_sky::night::display_shoulder) }
    }

    /// whether the post pass draws through the camera look: its switch, over the filmic stage.
    pub fn camera_look_active(&self) -> bool {
        self.cam_switches.look && self.sky.options().filmic
    }

    /// Write this frame's uniforms (the look, the cascade boxes and matrices).
    pub fn update(&self, queue: &wgpu::Queue, cam: &Camera, copy_step: f32) {
        self.update_in_region(queue, cam, copy_step, false);
    }

    pub(crate) fn update_in_region(&self, queue: &wgpu::Queue, cam: &Camera, copy_step: f32, regional: bool) {
        if self.camera_look_active() {
            self.cam_lut.upload(queue);
        }
        let f = self.frame();
        let fwd = cam.forward();
        let right = cam.right();
        let up = right.cross(fwd);
        let to = |v: glam::Vec3| [v.x as f64, v.y as f64, v.z as f64];
        let cc = CascadeCamera {
            eye: to(cam.eye),
            forward: to(fwd),
            right: to(right),
            up: to(up),
            fov_y_deg: cam.fov_y_deg as f64,
            aspect: cam.aspect as f64,
            // (the lens may cut nearer than the game's half metre: the rings stay where they are)
            near: f64::from(cam.near.max(crate::camera::GAME_NEAR_M)),
            far: cam.far as f64,
        };
        let fitted = shadow::fit_cascades(&cc, f.key_dir, self.options.shadow_map);
        let shadows_on = self.shadows_active();
        if let Some(sl) = &self.shadow_lists {
            sl.set_active(shadows_on);
        }
        // Which cascades the coming encode refreshes; the others keep the box
        // their depth map was rendered with (committed in `encode_shadows`).
        let mut st = self.state.lock().unwrap();
        st.frame_index = st.frame_index.wrapping_add(1);
        let jumped = st.last_eye.is_none_or(|e| e.distance(cam.eye) > CONVERGE_JUMP_M);
        // `--smooth-time`: with the hour moving, every cascade at once only when the
        // key light has turned `REFIT_DEG` from one cascade's fit (the staggered
        // refresh below fits one a frame with this frame's light).
        let smooth = self.options.lighting.smooth_time;
        let turned = smooth && st.cascade_dirs.iter().any(|d| d.is_none_or(|d| crate::smooth_time::angle_deg(d, f.key_dir) > crate::smooth_time::REFIT_DEG));
        let mask = refresh_mask(st.force_all, jumped, turned, self.options.stable_car_shadows, st.rotation, one_cascade());
        if st.force_all || jumped || turned {
            let cause = if st.force_all { "forced" } else if jumped { "camera jump" } else { "sun turned" };
            crate::cache_log::note("sun_cascades", cause, CASCADES as u64);
        }
        let mask = if self.compiled.stable_shadows && shadows_on && one_cascade().is_none() {
            shadow_coverage_mask(mask, &cc, &st.last_cascades, &fitted, self.options.lighting.cascade_blend, self.options.soft_shadows)
        } else {
            mask
        };
        if smooth {
            for c in 0..CASCADES {
                if mask & (1 << c) != 0 {
                    st.cascade_dirs[c] = Some(f.key_dir);
                }
            }
        }
        let mut cascades = st.last_cascades;
        for (c, fit) in fitted.iter().enumerate() {
            if mask & (1 << c) != 0 {
                cascades[c] = *fit;
            }
        }
        st.mask = mask;
        st.pending = Some((cascades, cam.eye));
        let frame_index = st.frame_index;
        // the occlusion result in the texture was made with `ao_made`;
        // this frame's camera is what the coming AO pass will run with.
        let ao_made = if self.options.ao { st.ao_made } else { None };
        st.cur_cam = Some((cam.view_proj(), cam.eye, fwd, cam.fov_y_deg.to_radians()));
        let terms = st.terms; // sky
        let daylight = st.daylight.as_ref().map(|d| d.1.clone());
        let transport = st.transport.active();
        drop(st);
        // the sky passes' uniform (unjittered camera) and the exposure, adapted.
        let out_size = self.post.lock().unwrap().as_ref().map(|t| t.size).unwrap_or((1920, 1080));
        let station_fixed = !regional && self.sky.station_full_exposure(cam.eye);
        self.station_fixed_exposure.store(station_fixed, std::sync::atomic::Ordering::Relaxed);
        let exposure = match terms {
            Some(t) => {
                let _span = crate::hitch::span(crate::hitch::Phase::SkyUpdate);
                // the scene meter's reading of a fixed frame back, whatever the GPU's lag
                // (`--no-scene-meter`: the dome estimate). Deep inside `StationZone` (`weight >= 1.0`),
                // exposure is fixed to the station's baked value, so never block waiting on the GPU.
                let scene = if self.scene_meter_active() && !station_fixed {
                    let need = self.sky.meter_reading_frame();
                    self.meter.poll(&self.device, need);
                    *self.meter_prior.lock().unwrap() = t.exposure_target;
                    // (`--photo-tonemap`'s sky-suppressed overcast metering; not under `--photoreal`, which takes precedence)
                    let photo_overcast = if self.options.photo_tonemap && !self.options.photoreal { t.weather.profile.overcast.clamp(0.0, 1.0) as f32 } else { 0.0 };
                    self.meter.set_prior_photo(queue, t.exposure_target, self.sky.options().auto_exposure_v2, photo_overcast);
                    Some((self.meter.reading(need), self.display_shoulder()))
                } else {
                    if self.scene_meter_active() {
                        self.meter.poll_nonblocking(&self.device);
                    }
                    None
                };
                // the camera without this frame's temporal sample (its lens shift, the house's
                // registered source camera, stays)
                let sample = self.sky.jitter();
                let unjittered = Camera { jitter: [cam.jitter[0] - sample[0], cam.jitter[1] - sample[1]], ..*cam };
                let source_lens = self.options.blender_camera && self.kitchen_frame[2][1] > 0.;
                // (`--dolores-optics`) lift daytime California sky & horizon luminance together via
                // `sun_toa` (which scales both `vol_atmo_sky` and its 4-deg horizon cap identically,
                // preventing any low-horizon clamp band while lifting the aerial-haze veil too).
                let sky_daylight = if dolores_optics_enabled() {
                    daylight.as_deref().map(|d| {
                        let clear_day = eo_look::math::smoothstep(10.0, 28.0, f.model.sun.altitude_deg)
                            * (1.0 - 0.85 * t.weather.profile.overcast.clamp(0.0, 1.0))
                            * d.weight.clamp(0.0, 1.0);
                        if clear_day > 1e-4 {
                            let mut d2 = d.clone();
                            let gain = [1.82, 2.02, 2.16];
                            for k in 0..3 {
                                d2.sun_toa[k] *= 1.0 + (gain[k] - 1.0) * clear_day;
                            }
                            std::borrow::Cow::Owned(d2)
                        } else {
                            std::borrow::Cow::Borrowed(d)
                        }
                    })
                } else {
                    daylight.as_deref().map(std::borrow::Cow::Borrowed)
                };
                let e = self.sky.update(queue, &unjittered, &f, &t, out_size, self.sky_depth_ok.load(std::sync::atomic::Ordering::Relaxed), sky_daylight.as_deref(), scene, source_lens, regional);
                if self.scene_meter_active() && !station_fixed {
                    // the first frame of a new view must be metered (a free readback slot)
                    self.meter.ensure_free(&self.device, self.sky.meter_snap_pending().is_some());
                }
                e
            }
            None => {
                self.sky.update_off(queue, regional);
                f.exposure
            }
        };
        self.sky.set_rooms(queue, cam.eye.to_array(), &self.interior_volumes.lock().unwrap());
        let render_size = self.render_size();
        let out_h = render_size.1 as f32;
        let focal_px = 0.5 * out_h / (0.5 * cam.fov_y_deg.to_radians()).tan();
        let eff_scale = self.effective_render_scale();
        let tsr_on = self.tsr_active();
        let metalfx_on = self.metalfx_active();
        let drs_on = self.drs_active();
        let taau_mip_bias = if eff_scale > 1.001 {
            0.0
        } else if self.compiled.taau && eff_scale < 0.999 {
            if self.sky.options().taa || metalfx_on {
                (eff_scale.clamp(0.5, 1.0).log2() - 0.15).max(-1.25)
            } else {
                // Non-temporal spatial upscale (`CMAA2` / `Off`): half-strength MIP bias keeps
                // oblique textures crisp without introducing unjittered sub-pixel shimmer.
                (eff_scale.clamp(0.5, 1.0).log2() * 0.5).max(-0.5)
            }
        } else if tsr_on || metalfx_on {
            -0.25
        } else {
            0.0
        };
        let taau_scale_lane = if eff_scale < 0.999 { eff_scale } else { 0.0 };
        let p5_mask_lane = self.pillar5_mask() as f32;
        let (drs_rw, drs_rh, drs_ao_w, drs_ao_h) = if drs_on {
            let ao = self.drs_sizes.lock().unwrap().1;
            let ao = if ao.0 > 0 && ao.1 > 0 {
                (ao.0.min((out_size.0 / 2).max(1)), ao.1.min((out_size.1 / 2).max(1)))
            } else {
                ((render_size.0 / 2).max(1), (render_size.1 / 2).max(1))
            };
            (render_size.0 as f32, render_size.1 as f32, ao.0 as f32, ao.1 as f32)
        } else {
            (0.0, 0.0, 0.0, 0.0)
        };
        if let Some(buf) = &self.taau_depth_buf {
            let du = [render_size.0, render_size.1, out_size.0, out_size.1];
            queue.write_buffer(buf, 0, bytemuck::cast_slice(&du));
            *self.taau_depth_written.lock().unwrap() = du;
        }
        let m = &f.model;
        let fld = &m.field;
        let fog = f.fog_color(fwd.x as f64, fwd.z as f64);
        // (a rolled photo camera's up; world up otherwise, as before)
        let rot = glam::camera::rh::view::look_to_mat4(glam::Vec3::ZERO, fwd, if cam.roll == 0.0 { glam::Vec3::Y } else { cam.up() });
        let inv = (cam.proj() * rot).inverse();
        let g = m.grade;
        let look = eo_look::look::LOOK;
        let mut sh = [[0f32; 4]; 9];
        for (k, c) in f.env_sh.iter().enumerate() {
            sh[k] = v4(*c, 0.0);
        }
        if transport & 2 != 0
            && let (Some(d), Some(t)) = (daylight.as_deref(), terms)
        {
            let p = t.weather.profile;
            crate::transport::anchor_skylight(&mut sh, d, p.tint.map(|x| x * p.brightness));
        }
        if self.compiled.source_lighting {
            // Like the two wind components below, use only the spare W.
            // Zero means clear. Never dim the primary key here, since raster
            // receivers already sample the cloud map at the receiver.
            sh[2][3] = self.sky.source_transport().map_or(0., |frame| 1. - frame.sun_transmission);
            // Match the rig's radiance limits in an outdoor reference view.
            // Neither the adapted eye nor a tunnel/station prior is a light.
            sh[3][3] = terms.map_or(f.exposure, |t| t.exposure_target) as f32;
        }
        if self.options.water_waves {
            // Use the same over-water forcing as the sea. The weather preset
            // alone has no breeze on a clear afternoon. SH uses RGB only.
            let wx = self.sky.weather();
            let (wind, _) = crate::sky::clock_wind(&self.sky.options(), &wx);
            let on = eo_water::switches::on() & !self.options.water_parts_off;
            let breeze = eo_water::waves::sea_state_on(
                eo_look::sun::day_of_year(), self.time_of_day(), wind, wx.severity,
                on & eo_water::switches::EXPOSURE != 0, on & eo_water::switches::STREAK_CAPS != 0,
            ).bay;
            sh[0][3] = (breeze.u10 * breeze.dir.cos()) as f32;
            sh[1][3] = (breeze.u10 * breeze.dir.sin()) as f32;
        }
        if dolores_optics_enabled() {
            // (`--dolores-optics`) gentle sunlit California sky/turf indirect bounce fill in
            // isotropic SH band 0 during clear daytime so shaded facades & alcoves stay open.
            let dw = terms.map(|t| t.daylight_weight).unwrap_or(0.0).clamp(0.0, 1.0);
            let clear_day = (eo_look::math::smoothstep(10.0, 26.0, m.sun.altitude_deg)
                * (1.0 - 0.75 * m.profile.overcast.clamp(0.0, 1.0))
                * dw) as f32;
            if clear_day > 1e-4 {
                sh[0][0] *= 1.0 + 0.09 * clear_day;
                sh[0][1] *= 1.0 + 0.14 * clear_day;
                sh[0][2] *= 1.0 + 0.18 * clear_day;
            }
        }
        let split_far = [fitted[0].split_far, fitted[1].split_far, fitted[2].split_far];
        let fade_start = split_far[2] * 0.75;
        // over the marine layer (fog weather, the eye 50-250 m above its
        // top: Twin Peaks, the towers, the air) the sky is the clear sky the fog
        // lies under: the dome's weather terms fade out and its gain makes the
        // zenith the clear hour's (eo-sky `above_fog_gain`); below, the fog's grey dome.
        let above = match terms {
            Some(t) if t.weather.kind == eo_sky::Kind::Fog => {
                let top = t.decks.low_top_m.max(t.decks.marine_top_m + t.decks.marine_swing_m);
                eo_look::math::smoothstep(top + 50.0, top + 250.0, cam.eye.y as f64)
            }
            _ => 0.0,
        };
        let wx_keep = 1.0 - above;
        let above_gain = 1.0 + (terms.map(|t| t.above_fog_gain).unwrap_or(1.0) - 1.0) * above;
        // clear air's aerial perspective is the volume's; a weather that veils (fog,
        // drizzle, rain, storm: visibility under clear air's) keeps the range fog in every
        // pass (the far land and other late passes take it too).
        // every weather: the veiling weathers' fog is the volume's too (sky.rs `atmo3.x`).
        let atmo_ap = self.sky.options().atmosphere && terms.is_some();
        // the landmark decks: the player's room and body (deck_rooms.rs; none with `--no-landmark-access`).
        let deck = crate::deck_rooms::uniform([cam.eye.x as f64, cam.eye.y as f64, cam.eye.z as f64]);
        // (`--interior-pbr`) the market's enclosure in nine lanes no shader read before; zero
        // (the uniform as before) without the option or an enclosure.
        let enc = (self.options.interior_pbr && !regional).then_some(self.interior_enclosure).flatten();
        let enc_lanes = enc.map_or([0.0f32; 9], |e| [1.0, e.origin_xz[0], e.origin_xz[1], e.floor_y, e.ceiling_y, e.inv_across_xz[0], e.inv_across_xz[1], e.inv_back_xz[0], e.inv_back_xz[1]]);
        crate::scene_light::note_exposure(exposure, m.sun.altitude_deg); // (`--scene-light-capture`; nothing when off)
        let u = LookUniform {
            // The parked city's depth maps are suppressed in other frames.
            // Keep the strength for a sun ray in a resident regional TLAS.
            key_dir: v4(f.key_dir, if shadows_on || regional && self.options.shadows { f.shadow_strength } else { 0.0 }),
            // adapted (f.exposure with every sky stage off). An eye enclosed under the street has no
            // shadow maps (`set_shadows_suppressed`): there is no sun either, or it lights through the ground
            key: v4(sun_of_frame(f.key, self.sky.underground_frame().deep_enclosed), exposure),
            rim_dir: v4(f.rim_dir, enc_lanes[7] as f64), // w: (`--interior-pbr`) the enclosure's inverse back, x
            rim: v4(f.rim, enc_lanes[8] as f64), // w: (`--interior-pbr`) its inverse back, z
            // w: the physical daylight's weight (look_light.wgsl: the environment at its own intensity)
            hemi_sky: v4(f.hemi_sky, terms.map(|t| t.daylight_weight).unwrap_or(0.0)),
            hemi_ground: v4(f.hemi_ground, enc_lanes[0] as f64), // w: (`--interior-pbr`) 1 with the enclosure set
            ambient: v4(f.ambient, f.rig.environment_intensity),
            env_class: [f.rig.env_painted as f32, f.rig.env_glass as f32, f.rig.env_asphalt as f32, f.rig.env_ground as f32],
            sh,
            // with the atmosphere tables the volume pass carries the aerial
            // perspective (sky_volume `vol_aerial`) for the city, the far land and
            // the sea: the range fog every pass applies is pushed out of reach.
            // z: (`--night-photometry`) the practicals' gain (eo-sky `night_photometry::practical_gain`; 0 without it).
            // w: (`--interior-pbr`) the enclosure's ceiling (m; 0 without it).
            fog: { let g = night_gain(self.sky.options().night_photometry && terms.is_some(), &f); if atmo_ap { [1.0e7, 2.0e7, g, enc_lanes[4]] } else { [f.aerial.near as f32, f.aerial.far as f32, g, enc_lanes[4]] } },
            fog_color: v4(fog, p5_mask_lane as f64),
            cam_pos: [cam.eye.x, cam.eye.y, cam.eye.z, eff_scale],
            cam_fwd: [fwd.x, fwd.y, fwd.z, taau_mip_bias],
            inv_view_proj: inv.to_cols_array_2d(),
            cascade_vp: [cascades[0].view_proj, cascades[1].view_proj, cascades[2].view_proj],
            cascade_split: [split_far[0] as f32, split_far[1] as f32, split_far[2] as f32, fade_start as f32],
            // w (`--soft-shadows`, while it runs) the cascade's light-space depth range, metres.
            cascade_bias: cascades.map(|c| [c.normal_bias as f32, (-c.depth_bias_m / c.depth_range) as f32, c.texel_world as f32, if self.options.soft_shadows { c.depth_range as f32 } else { 0.0 }]),
            sun: v4(m.sun.dir(), fld.state.sun_e),
            beta_r: v4(fld.state.beta_r, fld.state.horizon_up),
            beta_m: v4(fld.state.beta_m, fld.state.g),
            beta_sum: v4(fld.state.beta_sum, fld.grade),
            mean: v4(fld.mean, fld.twilight),
            tw: [fld.night as f32, fld.ozone as f32, fld.belt as f32, fld.shadow_top_sin as f32],
            tw2: [fld.deep_twilight as f32, fld.airglow as f32, m.profile.urban_glow as f32, m.profile.overcast as f32],
            horizon: v4(m.horizon_radiance, m.profile.turbidity),
            // the street field's unlit ground x `NIGHT_GROUND_FILL` by nightness, as the
            // surfaces' night fill (eo-sky frame.rs); its lamp pools and shop spill (`field`) keep theirs.
            // LIGHT-LEDGER(night-fill) (the street field's copy)
            ground: v4(m.ground_radiance.map(|v| v * (1.0 + (eo_sky::frame::night_ground_fill() - 1.0) * eo_sky::night::nightness(m.sun.altitude_deg))), if g.is_some() { 1.0 } else { 0.0 }),
            dg0: g.map(|g| [g.weight, g.veil_luminance, g.zenith_desaturation, g.horizon_desaturation].map(|x| x as f32)).unwrap_or_default(),
            dg1: g.map(|g| [g.horizon_lift, g.dome_gain * above_gain, g.skyline_share, g.low_sun_share].map(|x| x as f32)).unwrap_or([0.0, 1.0, 0.0, 0.0]),
            dg2: [
                g.map(|g| g.sunward_horizon_desaturation).unwrap_or(0.0) as f32,
                look.dome_gradient_power as f32,
                look.skyline_band_width as f32,
                look.skyline_band_peak as f32,
            ],
            haze_tint: v4(look.haze_tint, taau_scale_lane as f64),
            // w: (`--one-lawn`) the lawn's cover and dryness for its blades and ground; else 0
            veil_tint: v4(look.veil_tint, if crate::lawn_blades::clump_sward_enabled() && crate::one_lawn::on() { crate::one_lawn::live(cam.eye.x as f64, cam.eye.z as f64).look_lane() as f64 } else { 0.0 }),
            disc: v4(f.disc, f.disc_radius.cos()),
            post0: [tone::aces_neutral_inverse(tone::HIGHLIGHT_START_DISPLAY) as f32, tone::HIGHLIGHT_SCALE as f32, look.grade_saturation as f32, look.grade_contrast as f32],
            post1: [look.grade_brightness as f32, look.finish_balance as f32, look.finish_vibrance as f32, look.finish_vignette as f32],
            post2: [
                look.finish_density as f32,
                if self.display_headroom > 0.0 { 0.0 } else { 1.0 / 255.0 },
                if self.display_headroom > 0.0 { self.paper_white } else { f32::from(self.output_format.is_srgb()) },
                (frame_index % 64) as f32,
            ],
            shadow_tint: v4(look.finish_shadow_tint, self.display_headroom as f64),
            highlight_tint: v4(look.finish_highlight_tint, f64::from(self.options.blender_camera)),
            ao_vp: ao_made.map(|m| m.0.to_cols_array_2d()).unwrap_or([[0.0; 4]; 4]),
            ao_cam: ao_made.map(|m| m.1.extend(
                if self.compiled.lf_phase_correct_active() { m.3.0 as f32 } else { 1.0 }
            ).to_array()).unwrap_or([0.0; 4]),
            ao_fwd: ao_made.map(|m| m.2.extend(
                if self.compiled.lf_phase_correct_active() { m.3.1 as f32 } else { 0.0 }
            ).to_array()).unwrap_or([0.0; 4]),
            ao_params: [
                if ao_made.is_some() { 1.0 } else { 0.0 },
                1.0 / focal_px,
                probe_channel(),
                // the occlusion's additions that run: bit 0 (`--sun-bounce`) the gather (it reads
                // ring 1 of the far sun map, in the occlusion pass), bit 1 (`--ao-albedo`) the albedo's multi-bounce,
                // bit 2 (`--occluder-light`) the light of what hides the sky, bit 3 (`--sky-vis`) the canyon-scale sky visibility,
                // bit 4 (`--sun-bounce-reach`) the sun bounce's disc out to its reach,
                // bit 5 (`--no-underground-cull`) z-only fast path inside enclosed baked stations (`sky_ssr` keeps exact `lk_ao_z`),
                // bit 6 (`--bounce-color`) the sun bounce reads ring 1's albedo layer (compiled in and attached).
                (if !regional && self.ao_sun && self.options.sun_bounce && self.options.ao && self.options.lighting.far_shadows > 0 { 1.0 } else { 0.0 })
                    + if self.options.ao_albedo { 2.0 } else { 0.0 }
                    + if self.options.occluder_light { 4.0 } else { 0.0 }
                    + if self.sky.options().sky_vis { 8.0 } else { 0.0 }
                    + if self.options.sun_bounce_reach { 16.0 } else { 0.0 }
                    + if self.sky.underground_frame().deep_enclosed && !self.options.interior_volumes { 32.0 } else { 0.0 }
                    + if self.options.bounce_color && self.far_albedo_attached() { 64.0 } else { 0.0 },
            ],
            field: {
                // makeGroundField's practicals ramps on the sun's altitude (dry, model exposure 1).
                let gf = eo_look::ground_field::GroundField::get();
                let alt = m.sun.altitude_deg;
                let ss = |a: f64, b: f64, x: f64| {
                    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
                    t * t * (3.0 - 2.0 * t)
                };
                // the lamp pools follow the photocells with the switch on (their share is the frame's)
                let lamps = match terms {
                    Some(t) if self.cam_switches.photocell => t.lamps_on,
                    _ => 1.0 - ss(-3.0, 8.0, alt),
                };
                // zw: (`--interior-pbr`) the enclosure's inverse across
                [(gf.lamp_pool * lamps) as f32, (gf.shop_spill * (1.0 - ss(2.0, 16.0, alt))) as f32, enc_lanes[5], enc_lanes[6]]
            },
            dome_zenith: v4(m.zenith_radiance, drs_ao_h as f64),
            // (`--look cinematic`, stage L2: more lit homes, the screens' share and flicker; rooms.rs `drive_look`)
            // (`--lit-windows`: the occupancy as lit rooms, rooms.rs `lit_windows_env`; off, the drive's own)
            sources: crate::true_sources::uniform(),
            rooms_env: crate::rooms::lit_windows_env(crate::rooms::drive_look(m.sun.altitude_deg, self.time_of_day(), smooth, self.options.look.is_cinematic()).0, self.options.lit_windows),
            rooms_work: crate::room_pixels::drive(
                crate::rooms::drive_look(m.sun.altitude_deg, self.time_of_day(), smooth, self.options.look.is_cinematic()).1,
                focal_px, eff_scale, self.sky.options().taa || metalfx_on || tsr_on,
            ),
            wx: [(m.profile.overcast * wx_keep) as f32, (m.profile.isotropy * wx_keep) as f32, (m.profile.desaturation * wx_keep) as f32, if m.ext.on { 1.0 } else { 0.0 }], // eo-look `SkyExt`
            cove: [if self.options.cove_sediment && self.options.cove_detail { 1.0 / eo_data::groundscale::scale() as f32 } else { 0.0 },
                if self.options.cove_detail && self.options.cove_daylight { eo_water::optics::COVE_DAYLIGHT_KD } else { 0.0 }, self.options.ocean_life as u8 as f32, self.options.dive_detail as u8 as f32],
            wx_tint: v4(m.profile.tint.map(|v| 1.0 + (v - 1.0) * wx_keep), m.ext.afterglow), // w the afterglow arch
            tone: {
                let (b, c) = tone::filmic_coefficients(tone::FILMIC_CONTRAST, tone::FILMIC_SHOULDER, tone::FILMIC_WHITE, tone::FILMIC_MID_IN, tone::FILMIC_MID_OUT);
                [tone::FILMIC_CONTRAST as f32, tone::FILMIC_SHOULDER as f32, b as f32, c as f32]
            },
            wb: {
                let m_wb = tone::filmic_white_balance();
                let w_lanes = [drs_rw, drs_rh, drs_ao_w];
                std::array::from_fn(|i| [m_wb[i][0] as f32, m_wb[i][1] as f32, m_wb[i][2] as f32, w_lanes[i]])
            },
            // z: the camera look (it takes the filmic stage's place; `--no-filmic` keeps the old chain)
            tone2: [if self.sky.options().filmic { 1.0 } else { 0.0 }, tone::FILMIC_CHROMA as f32, if self.camera_look_active() { 1.0 } else { 0.0 }, eo_look::season::current()],
            enclosure_frame: self.enclosure_frame.to_cols_array_2d(),
            dining_lamp: self.dining_lamp,
            table_light: self.table_light,
            oak_finish: self.oak_finish,
            fitted_finish: self.fitted_finish,
            kitchen_frame: self.kitchen_frame,
            wall_sample: [self.wall_daylight_layer.unwrap_or(0) as f32,
                ((f.hour as f32-8.)*0.5).clamp(0.,5.), (m.profile.overcast*wx_keep) as f32, f32::from(self.front_door_open)],
            porch_light: self.porch_light,
            window_sample: {
                let [a, b, t] = crate::window_optics::light_sample(f.hour as f32);
                [f32::from(self.trace_window_glass), a, b, t]
            },
            wall_overcast: if self.wall_daylight_layer.is_some() || self.window_optics.size() > 16 || self.porch_light[0][3] > 0. {
                let [r,g,b] = crate::front_daylight::overcast_radiance(&f);
                [r,g,b,0.]
            } else { [0.;4] },
            front_daylight: self.front_daylight.as_ref().map_or([[[0.; 4]; 9]; 6], |light| {
                light.at(&f, (m.profile.overcast * wx_keep) as f32)
            }),
            // yzw: (`--interior-pbr`) the enclosure's origin x, z and its floor
            house_sky: [(f.sky_irradiance_up / std::f64::consts::PI) as f32, enc_lanes[1], enc_lanes[2], enc_lanes[3]],
            deck_room_min: deck.0,
            deck_room_max: deck.1,
            deck_player: deck.2,
            lift_cars: crate::lift_car::uniform(),
            lift_light: crate::lift_car::light_scales(),
            view_proj_rel: cam.view_proj_rel().to_cols_array_2d(),
            lx: self.lighting_params(), // zeros while every lighting addition is off
        };
        let mut u = u;
        crate::true_sources::apply(&mut u.ambient, [&mut u.key, &mut u.hemi_sky, &mut u.hemi_ground, &mut u.dome_zenith, &mut u.fog_color], &mut u.sh);
        let mut u = u;
        let l_len2 = u.key_dir[0] * u.key_dir[0] + u.key_dir[1] * u.key_dir[1] + u.key_dir[2] * u.key_dir[2];
        self.key_sine.store((u.key_dir[1] / l_len2.max(1e-12).sqrt()).to_bits(), std::sync::atomic::Ordering::Relaxed);
        self.sun_shadow_active.store(
            u.key_dir[3] > 0.0 && u.sun[1] > -0.02 && l_len2 >= 1e-6,
            std::sync::atomic::Ordering::Relaxed,
        );
        if !regional && self.options.pbr.has(crate::brdf::PbrFeatures::LIGHTING) {
            frame_pbr_rows(
                &mut u.lx, &self.pbr_sources.lock().unwrap(), cam.eye, glam::Vec3::from_slice(&u.key_dir),
                &self.compiled, self.options.lighting.rt_gi,
            );
        }
        // Compute ray passes share Look but do not bind the raster sky uniform.
        let sky = self.sky.options();
        if sky.wet && let Some(t) = terms {
            u.lx[LX_FINISH_WEATHER][0] = sky.wet_override.unwrap_or(t.weather.wetness as f32).clamp(0.0, 1.0);
        }
        u.lx[LX_FINISH_WEATHER][1] = (transport + crate::coat_ledger::card_word()) as f32;
        if crate::pane_weather::on() && let Some(t) = terms {
            u.lx[LX_FINISH_WEATHER][2..].copy_from_slice(&crate::pane_weather::outdoor_air(&t.weather));
        }
        let garage_indoor = if regional { 0. } else { *self.garage_indoor.lock().unwrap() };
        populate_occluder_lx(&mut u, self.sky.options().phys_sky);
        if self.compiled.sky_transport && u.hemi_sky[3] > 0.0
            && let (Some(d), Some(t)) = (daylight.as_deref(), terms)
        {
            let profile = t.weather.profile;
            // (`lights_out`) no daylight off the ground either
            if !crate::true_sources::lights_out() {
                write_ground_daylight(&mut u, ground_daylight(d, profile.tint.map(|x| x * profile.brightness)));
            }
        }
        // (`--garage-enclosure`) covered-storey eye indoor share (`0..1`, `0` outdoors or off) for
        // `sky_resolve.wgsl` so outdoor atmospheric haze never fills an enclosed garage deck.
        u.lx[17][3] = garage_indoor;
        // (`--interior-volumes`) active volume count in `lx[20].w` and runtime enable in `lx[21].w`
        // (0.0 when disabled or compiled out so outdoor `medium` stays bit-identical).
        // Explicit volumes are culled on CPU to those within 450 m of the camera (covering all
        // 420 m RT/DDGI/probe rays in every direction) or intersecting the view frustum, avoiding
        // 16-entry SSBO scans on every pixel when outdoors far from interior boxes.
        if !regional && self.options.interior_volumes && self.compiled.interior_volumes_active() {
            let explicit = self.interior_volumes.lock().unwrap();
            let count = if !explicit.is_empty() {
                let planes = crate::frustum_planes(cam.view_proj());
                let eye = cam.eye;
                let mut mask: u64 = 0;
                for (i, v) in explicit.iter().enumerate() {
                    let [ox, oz, w, d] = v.origin_extent;
                    let [ax, az, bx, bz] = v.inv_basis;
                    let det = ax * bz - az * bx;
                    let pad = v.y_bounds_flags[3].max(0.05) + 0.5;
                    let (mn, mx) = if det.abs() < 1e-8 || w <= 0.0 || d <= 0.0 {
                        ([ox - 1e6, v.y_bounds_flags[0] - pad, oz - 1e6], [ox + 1e6, v.y_bounds_flags[1] + pad, oz + 1e6])
                    } else {
                        let inv_det = 1.0 / det;
                        let across = [bz * inv_det, -bx * inv_det];
                        let back = [-az * inv_det, ax * inv_det];
                        let mut mn = [f32::INFINITY, v.y_bounds_flags[0] - pad, f32::INFINITY];
                        let mut mx = [f32::NEG_INFINITY, v.y_bounds_flags[1] + pad, f32::NEG_INFINITY];
                        for (cu, ct) in [(0.0, 0.0), (w, 0.0), (0.0, d), (w, d)] {
                            let x = ox + across[0] * cu + back[0] * ct;
                            let z = oz + across[1] * cu + back[1] * ct;
                            mn[0] = mn[0].min(x);
                            mx[0] = mx[0].max(x);
                            mn[2] = mn[2].min(z);
                            mx[2] = mx[2].max(z);
                        }
                        mn[0] -= pad;
                        mn[2] -= pad;
                        mx[0] += pad;
                        mx[2] += pad;
                        (mn, mx)
                    };
                    let dx = (mn[0] - eye.x).max(0.0).max(eye.x - mx[0]);
                    let dy = (mn[1] - eye.y).max(0.0).max(eye.y - mx[1]);
                    let dz = (mn[2] - eye.z).max(0.0).max(eye.z - mx[2]);
                    let near_rt = dx * dx + dy * dy + dz * dz <= 450.0 * 450.0;
                    let in_frustum = near_rt || planes.iter().all(|pl| {
                        let vx = if pl.x >= 0.0 { mx[0] + 10.0 } else { mn[0] - 10.0 };
                        let vy = if pl.y >= 0.0 { mx[1] + 10.0 } else { mn[1] - 10.0 };
                        let vz = if pl.z >= 0.0 { mx[2] + 10.0 } else { mn[2] - 10.0 };
                        pl.x * vx + pl.y * vy + pl.z * vz + pl.w >= 0.0
                    });
                    if in_frustum {
                        mask |= 1u64 << i;
                    }
                }
                let mut prev = self.interior_volumes_active_mask.lock().unwrap();
                if prev.as_ref().map(|p| p.0) != Some(mask) {
                    let active: Vec<_> = explicit.iter().enumerate()
                        .filter_map(|(i, v)| (mask & (1u64 << i) != 0).then_some(*v))
                        .collect();
                    if !active.is_empty() {
                        queue.write_buffer(&self.interior_volumes_buf, 0, bytemuck::cast_slice(&active));
                    }
                    *prev = Some((mask, crate::interior_volumes::interior_bounds(&active)));
                }
                u.lx[LX_INTERIOR_BOUNDS..LX_INTERIOR_BOUNDS + 6].copy_from_slice(&prev.as_ref().unwrap().1);
                mask.count_ones() as usize
            } else if let Some(enc) = self.interior_enclosure {
                let mut synced = self.interior_enclosure_synced.lock().unwrap();
                if *synced != Some(enc) {
                    let vol = enc.to_interior_volume();
                    queue.write_buffer(&self.interior_volumes_buf, 0, bytemuck::bytes_of(&vol));
                    *synced = Some(enc);
                }
                1
            } else {
                0
            };
            u.lx[20][3] = count as f32;
            u.lx[21][3] = 1.0;
        } else {
            u.lx[20][3] = 0.0;
            u.lx[21][3] = 0.0;
        }
        if regional {
            // Light grids, probes and liquid simulations belong to SF.
            // Preserve daylight and weather in the regional tangent frame.
            regional_rows(&mut u.lx);
            u.deck_room_min = [0.; 4];
            u.deck_room_max = [0.; 4];
        }
        let need_glass = crate::rooms::real_windows()
            || (crate::surface_optics::enabled() && eo_data::material_live::scoped_revision() != 0);
        frame_tail_rows(&mut u.lx, regional, need_glass, crate::window_openings::on().then(|| crate::window_openings::rows_now(self.time_of_day())));
        let replacement = self.optics_table.lock().unwrap().update(&self.device, queue, &mut u.lx[LX_OPTICS]);
        if let Some(table) = replacement {
            self.edit_lighting(|b,_| b.surface_optics = table);
        }
        if let Some(maps) = self.virtual_maps.as_ref().filter(|_| !regional) {
            maps.update(cascades[0].view_proj, f.key_dir, cam.eye.to_array(), fwd.to_array(), copy_step,
                self.options.shadow_slope_bias || self.options.z_stabilize);
        }
        queue.write_buffer(&self.look_buf, 0, bytemuck::bytes_of(&u));
        crate::uniform_dump::note("look", bytemuck::bytes_of(&u));
        // `--photo-finish`: the photo pass's frame (the camera's ISO from the scene's light, the noise's seed, the lens).
        if let (Some(p), true) = (&self.photo, self.options.photo_finish > 0) {
            let (lamps, dome) = terms.map(|t| (t.lamps_on, t.weather.profile.brightness)).unwrap_or((0.0, 1.0));
            p.write(queue, &crate::photo::params(self.options.photo_finish, frame_index, out_size, cam, m.sun.altitude_deg, lamps, dome));
        }
        // `--look cinematic`: the cinematic pass's frame (the photo finish's lens when it is on;
        // the hour's grade, its table baked again only when the keys' weights move).
        if let (Some(c), true) = (&self.cine, self.options.look.is_cinematic()) {
            let (lamps, dome) = terms.map(|t| (t.lamps_on, t.weather.profile.brightness)).unwrap_or((0.0, 1.0));
            let photo = (self.options.photo_finish > 0).then(|| crate::photo::params(self.options.photo_finish, frame_index, out_size, cam, m.sun.altitude_deg, lamps, dome));
            let overcast = terms.map(|t| t.weather.profile.overcast).unwrap_or(0.0);
            let bore_depth_m = if regional { None } else { *self.bore_depth_m.lock().unwrap() };
            let sky_o = self.sky.options();
            static CLI_NO_DOF: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            let cli_no_dof = *CLI_NO_DOF.get_or_init(|| std::env::args().any(|a| a == "--no-dof"));
            let allow_legacy_dof = !cli_no_dof && !sky_o.dof && !self.compiled.dof;
            let lift_car_w = if regional { 0. } else { crate::lift_car::eye_weight(cam.eye).0 };
            let station_indoor = if !regional && self.options.station_patina { self.sky.station_weight(cam.eye) as f32 } else { 0.0 };
            // (`--npc-hero`) the portrait focus: a caller's lock, else the nearest hero's eyes.
            if shader_features().portrait_dof {
                c.set_portrait_dof(if regional { None } else {
                    self.portrait_dof_override.lock().unwrap().or(*self.portrait_dof_auto.lock().unwrap())
                });
            }
            // (`--room-exposure`) a jump (a film's cut, a teleport, a respawn) by the eye's step
            // or turn between two frames
            c.set_jumped({
                let now = (cam.eye.to_array(), cam.forward().to_array());
                let mut last = self.last_eye.lock().unwrap();
                let jumped = last.map_or(2, |l| eye_jumped(l, now));
                *last = Some(now);
                // a new shot, or a view set afresh, is a cut wherever the eye was
                if self.sky.take_snapped() { 2 } else { jumped }
            });
            // (`--indoor-white`) the eye's white at night is its room's lamps'
            c.set_lamp_white(if !regional && crate::indoor_white::on() && crate::natural_sky::room_exposure() > 0.0 {
                let eye = cam.eye.to_array();
                let rooms = self.interior_volumes.lock().unwrap();
                let here: Vec<_> = rooms.iter().filter(|v| v.meter_share(eye) > 0.0).collect();
                self.sky.lamps_about(eye, |p| here.iter().any(|v| v.contains(p))).map_or([0.0; 2], crate::indoor_white::lamp_balance)
            } else {
                [0.0; 2]
            });
            // (`--room-exposure`) an eye at a door looking in
            c.set_doorway(if !regional && crate::natural_sky::room_exposure() > 0.0 {
                let (eye, fwd) = (cam.eye.to_array(), cam.forward().to_array());
                let near = self.interior_volumes.lock().unwrap().iter().map(|v| v.doorway_weight(eye, fwd)).fold(0.0, f32::max);
                near * (1.0 - self.eye_in_volumes(eye))
            } else {
                0.0
            });
            c.write_with_options(
                queue,
                photo.as_ref(),
                m.sun.altitude_deg,
                f.hour,
                overcast,
                self.sky.camera_on(&sky_o),
                bore_depth_m,
                sky_o.auto_exposure_v2,
                allow_legacy_dof,
                lift_car_w,
                garage_indoor,
                station_indoor,
                (!regional && crate::indoor_meter::on()).then(|| self.eye_in_volumes(cam.eye.to_array())),
                if !regional && crate::indoor_white::on() { self.eye_in_volumes(cam.eye.to_array()) } else { 0.0 },
                exposure,
            );
        }
        let mut planes = [[0f32; 4]; 18];
        for (c, cas) in cascades.iter().enumerate() {
            planes[c * 6..c * 6 + 6].copy_from_slice(&cas.planes);
        }
        // (the bounded draws) the guard boxes (bounds.rs). A cascade's box is the light-space box of
        // its frustum slice (every corner within `r` of the eye: the slice's far
        // corner distance), centred on it within `r` per axis and snapped to a
        // texel, `half_extent` to a side; along the light it reaches from 2 half
        // + 2 m below the slice to LIGHT_MARGIN_M above it (eo-look fit_cascades).
        // So whatever the view direction it lies in the box round the eye below,
        // and the eye may move SHADOW_GUARD_MOVE_M before the guard is stale.
        let lb = shadow::light_basis(f.key_dir);
        let eye = [cam.eye.x as f64, cam.eye.y as f64, cam.eye.z as f64];
        let dotl = |a: [f64; 3], b: [f64; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
        let th = (cam.fov_y_deg as f64 * 0.5).to_radians().tan();
        let corner = (1.0 + th * th * (1.0 + (cam.aspect as f64).powi(2))).sqrt();
        let mv = self.guard_move() as f64;
        let mut guard = [[0f32; 4]; 3];
        let (mut wide, mut wide_z) = ([[0f32; 4]; 3], [[0f32; 4]; 3]);
        // a turn of t moves a slice point at r by at most 2 r sin(t / 2); the
        // move the wide key allows (bounds::ViewKey::cover) at most NEAR_M sin(t).
        let t = (crate::bounds::WIDE_DEG as f64 * 0.5).to_radians();
        for (c, cas) in fitted.iter().enumerate().filter(|_| self.bounded) {
            let r = cas.split_far * corner;
            guard[c] = [(r + cas.half_extent + cas.texel_world + mv) as f32, (r + 2.0 * cas.half_extent + 2.0 + mv) as f32, (r + shadow::LIGHT_MARGIN_M + mv) as f32, 0.0];
            // the box from its clip matrix: x' = (p.lx - cx) / half, z' = (cz - near - p.lz) / dr.
            let half = cas.half_extent;
            let (cx, cy) = (-cas.view_proj[3][0] as f64 * half, -cas.view_proj[3][1] as f64 * half);
            let top = cas.view_proj[3][2] as f64 * cas.depth_range;
            let e = 2.0 * r * (t * 0.5).sin() + crate::bounds::NEAR_M as f64 * t.sin() + cas.texel_world + 1.0;
            wide[c] = [cx as f32, cy as f32, (half + e) as f32, 0.0];
            wide_z[c] = [(top - cas.depth_range - e) as f32, (top + e) as f32, 0.0, 0.0];
        }
        let p = ShadowCullParams {
            planes,
            camera: cam.eye.extend(crate::TERRAIN_LOD_DISTANCE_M).to_array(),
            object_count: self.object_count,
            compact: self.compact as u32,
            mask,
            terrain: u32::from(self.terrain_casting(regional)),
            light: lb.map(|v| [v[0] as f32, v[1] as f32, v[2] as f32, 0.0]),
            eye_l: [dotl(eye, lb[0]) as f32, dotl(eye, lb[1]) as f32, dotl(eye, lb[2]) as f32, self.bounded as u32 as f32],
            guard,
            wide,
            wide_z,
        };
        // (`RecoveryCascades`) the count recovery's copy: every cascade against this update's fit.
        let mut fitted_planes = [[0f32; 4]; 18];
        for (c, cas) in fitted.iter().enumerate() {
            fitted_planes[c * 6..c * 6 + 6].copy_from_slice(&cas.planes);
        }
        queue.write_buffer(&self.cull_buf, 0, bytemuck::bytes_of(&p));
        // (`--model-lods`) the finest map a cascade's list is drawn into: the
        // first also fills the sun pages (6 m over 760 texels).
        if let Some(m) = &self.model_lods {
            let texel = |c: usize| cascades[c].texel_world as f32;
            m.shadow_texels(queue, [texel(0).min(6.0 / 760.0), texel(1), texel(2)]);
        }
        *self.cull_params.lock().unwrap() = (Some(p), every_cascade(&p, &fitted_planes), false);
        *self.shadow_planes.lock().unwrap() = (planes, mask);
        *self.shadow_ranges.lock().unwrap() = None; // the renderer sets this update's (draw_ranges)
        *self.shadow_bounds.lock().unwrap() = None; // and the bounded draws' (bounds.rs)
        *self.shadow_caps.lock().unwrap() = [u32::MAX; 3];
        for (c, cas) in cascades.iter().enumerate() {
            let mut bytes = [0f32; 20];
            for col in 0..4 {
                bytes[col * 4..col * 4 + 4].copy_from_slice(&cas.view_proj[col]);
            }
            bytes[16] = copy_step;
            // A terrain-only exclusion must leave masked agent atlas coverage identical.
            bytes[19] = u32::from(self.virtual_casting(regional)) as f32;
            queue.write_buffer(&self.view_buf, c as u64 * VIEW_STRIDE, bytemuck::cast_slice(&bytes));
        }
    }

    /// Suppress or re-enable sun shadow cascades for the current frame (used deep underground
    /// inside an enclosed station box; `--no-underground-cull` disables suppression).
    pub(crate) fn set_shadows_suppressed(&self, suppressed: bool) {
        let prev = self.shadows_suppressed.swap(suppressed, std::sync::atomic::Ordering::Relaxed);
        if prev && !suppressed {
            self.state.lock().unwrap().force_all = true;
        }
    }

    fn shadows_active(&self) -> bool {
        !self.shadows_suppressed.load(std::sync::atomic::Ordering::Relaxed) && self.options.shadows && self.frame().shadow_strength > 0.0
    }

    /// How far the eye may move before the shadow lists' ring guard is stale
    /// (at least SHADOW_GUARD_MOVE_M; the renderer widens it with the camera's speed).
    pub fn set_guard_move(&self, m: f32) {
        self.guard_move.store(m.max(SHADOW_GUARD_MOVE_M).to_bits(), std::sync::atomic::Ordering::Relaxed);
    }

    pub fn guard_move(&self) -> f32 {
        f32::from_bits(self.guard_move.load(std::sync::atomic::Ordering::Relaxed))
    }

    /// What the coming `encode_shadows` refreshes (bit c; 0 with shadows off),
    /// the eye the cascades were fitted at and the direction to the sun: the
    /// shadow lists' bound key (bounds.rs).
    pub fn shadow_refresh(&self) -> (u32, glam::Vec3, glam::Vec3) {
        let mask = self.encoded_shadow_mask();
        let eye = self.state.lock().unwrap().pending.map(|p| p.1).unwrap_or(glam::Vec3::splat(f32::NAN));
        let k = self.frame().key_dir;
        (mask, eye, glam::Vec3::new(k[0] as f32, k[1] as f32, k[2] as f32))
    }

    /// Whether the sun (or moon) casts this frame (`--no-shadows`, a key with no shadow strength).
    pub(crate) fn shadows_on(&self) -> bool {
        self.shadows_active()
    }

    /// (`--model-lods`) The sun casters' cull again, each cascade taking a
    /// Model's level by its own texel.
    pub(crate) fn attach_model_lods(&mut self, device: &wgpu::Device, object_buf: &wgpu::Buffer, group_buf: &wgpu::Buffer, lods: std::sync::Arc<crate::model_lods::ModelLods>) {
        let cs = wgpu::ShaderStages::COMPUTE;
        let buffer = |binding, ty| wgpu::BindGroupLayoutEntry { binding, visibility: cs, ty: wgpu::BindingType::Buffer { ty, has_dynamic_offset: false, min_binding_size: None }, count: None };
        let storage = |read_only| wgpu::BufferBindingType::Storage { read_only };
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("shadow-cull-bgl"),
            entries: &[buffer(0, wgpu::BufferBindingType::Uniform), buffer(1, storage(true)), buffer(2, storage(true)), buffer(3, storage(false)), buffer(4, storage(false)), buffer(crate::model_lods::SHADOW_BINDING, storage(false))],
        });
        let buffers = [&self.cull_buf, object_buf, group_buf, &self.shadow_draws, &self.shadow_counters, &lods.buf];
        let entries: Vec<_> = buffers.iter().enumerate().map(|(i, b)| wgpu::BindGroupEntry { binding: i as u32, resource: b.as_entire_binding() }).collect();
        self.cull_bg = device.create_bind_group(&wgpu::BindGroupDescriptor { label: Some("shadow-cull-bg"), layout: &bgl, entries: &entries });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("shadow-cull-layout"), bind_group_layouts: &[Some(&bgl)], immediate_size: 0 });
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("look_shadow_cull.wgsl"), source: wgpu::ShaderSource::Wgsl(shadow_cull_source(true, false).into()) });
        self.cull_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor { label: Some("shadow_cull"), layout: Some(&layout), module: &module, entry_point: Some("shadow_cull"), compilation_options: Default::default(), cache: None });
        self.model_lods = Some(lods);
    }

    /// `refreshed`: the cascades whose lists this cull fills (`cleared_shadow_counters`).
    pub(crate) fn encode_shadow_cull(&self, enc: &mut wgpu::CommandEncoder, active: bool, refreshed: u32, ts: Option<(&wgpu::QuerySet, u32)>) {
        if active && crate::lab::toggle_bool("shadow_counts_rest", true) {
            for (offset, size) in cleared_shadow_counters(refreshed) {
                // Include the optional clip samples in the existing suffix clear.
                let end = offset + size == (SHADOW_COUNTER_WORDS * 4) as u64;
                enc.clear_buffer(&self.shadow_counters, offset, (!end).then_some(size));
            }
        } else {
            enc.clear_buffer(&self.shadow_counters, 0, None);
        }
        if let Some(m) = &self.model_lods {
            m.clear_shadows(enc);
        }
        {
            let tw = ts.map(|(q, b)| wgpu::ComputePassTimestampWrites { query_set: q, beginning_of_pass_write_index: Some(b + Q_SHADOW_CULL), end_of_pass_write_index: Some(b + Q_SHADOW_CULL + 1) });
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("shadow-cull"), timestamp_writes: tw });
            if active {
                pass.set_pipeline(&self.cull_pipeline);
                pass.set_bind_group(0, &self.cull_bg, &[]);
                pass.dispatch_workgroups(self.object_count.div_ceil(64), 1, 1);
            }
        }
    }

    /// The count emulation's recovery cull of the shadow lists
    /// (`Counts::prepare_recovery`): every cascade against this update's fit
    /// (`RecoveryCascades`), so no list the frame does not refresh is counted
    /// empty and each list's recovered bound covers its next refresh. Its
    /// uniform goes in for the recovery's submit alone; `restore_shadow_cull`
    /// puts the frame's back before the frame's. True when it wrote its own
    /// uniform (`restore_shadow_cull` does nothing otherwise, so callers may
    /// call it either way). With shadows off or suppressed underground the
    /// counters are cleared and nothing is culled.
    pub(crate) fn encode_shadow_recovery_cull(&self, queue: &wgpu::Queue, enc: &mut wgpu::CommandEncoder) -> bool {
        let active = self.encoded_shadow_mask() != 0;
        let mut wrote = false;
        if active && RecoveryCascades::wanted() {
            let mut held = self.cull_params.lock().unwrap();
            if let (_, Some(all), overridden) = &mut *held {
                queue.write_buffer(&self.cull_buf, 0, bytemuck::bytes_of(all));
                *overridden = true;
                wrote = true;
            }
        }
        self.encode_shadow_cull(enc, active, u32::MAX, None);
        wrote
    }

    /// After the recovery's submit: the frame's own shadow-cull uniform back
    /// (nothing to do when the recovery wrote none).
    pub(crate) fn restore_shadow_cull(&self, queue: &wgpu::Queue) {
        let mut held = self.cull_params.lock().unwrap();
        if let (Some(p), _, overridden) = &mut *held
            && std::mem::take(overridden)
        {
            queue.write_buffer(&self.cull_buf, 0, bytemuck::bytes_of(p));
        }
    }

    /// Shadow cull + one depth pass per cascade (after the camera's cull pass).
    pub fn encode_shadows(&self, enc: &mut wgpu::CommandEncoder, vertex: &wgpu::Buffer, index: &wgpu::Buffer, ts: Option<(&wgpu::QuerySet, u32)>) {
        self.encode_shadows_with(enc, vertex, index, ts, &|_, _| {});
    }

    /// `encode_shadows`, with `casters(pass, cascade)` called at the end of each
    /// refreshed cascade's shadow-depth pass, after the city's casters (the
    /// ground cover's hook: it may set its own pipeline and bind groups).
    pub fn encode_shadows_with(&self, enc: &mut wgpu::CommandEncoder, vertex: &wgpu::Buffer, index: &wgpu::Buffer, ts: Option<(&wgpu::QuerySet, u32)>, casters: &dyn Fn(&mut wgpu::RenderPass<'_>, usize)) {
        let active = self.shadows_active();
        // Commit what the last update fitted: these boxes are what the maps
        // will hold after this encode.
        let mask = {
            let mut st = self.state.lock().unwrap();
            let mask = st.mask;
            if let Some((cascades, eye)) = st.pending.take() {
                if active {
                    st.last_cascades = cascades;
                    st.last_eye = Some(eye);
                    if mask == (1u32 << CASCADES) - 1 {
                        st.force_all = false;
                    } else {
                        st.rotation += 1;
                    }
                } else {
                    st.force_all = true;
                }
            }
            if active { mask } else { 0 }
        };
        crate::hitch::mark(crate::hitch::Mark::CascadesRefreshed, mask.count_ones() as u64);
        // (the bounded draws) each refreshed cascade's bound, its first `bound`
        // commands emptied before the cull appends (bounds.rs; none planned: 0).
        let bounds = self.bounded.then(|| self.shadow_bounds.lock().unwrap().unwrap_or([0; 3]));
        if let Some(b) = bounds {
            for c in (0..CASCADES).filter(|c| mask & (1 << c) != 0) {
                crate::clear_list(enc, &self.shadow_draws, c as u64 * self.object_count as u64 * crate::DRAW_ARGS_BYTES, b[c], crate::DRAW_ARGS_BYTES);
            }
        }
        self.encode_shadow_cull(enc, active, mask, ts);
        // Only the refreshed cascades get a pass; the others keep their maps.
        // With nothing to refresh, one empty pass still carries the timestamps.
        let list: Vec<usize> = (0..CASCADES).filter(|c| mask & (1 << c) != 0).collect();
        let passes: Vec<Option<usize>> = if list.is_empty() { vec![None] } else { list.iter().map(|c| Some(*c)).collect() };
        for (k, pc) in passes.iter().enumerate() {
            let tw = ts.and_then(|(q, b)| {
                let begin = (k == 0).then_some(b + Q_SHADOW_DRAW);
                let end = (k == passes.len() - 1).then_some(b + Q_SHADOW_DRAW + 1);
                (begin.is_some() || end.is_some()).then_some(wgpu::RenderPassTimestampWrites { query_set: q, beginning_of_pass_write_index: begin, end_of_pass_write_index: end })
            });
            let Some(c) = *pc else {
                enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("shadow-depth (none this frame)"),
                    timestamp_writes: tw.map(|t| wgpu::ComputePassTimestampWrites {
                        query_set: t.query_set,
                        beginning_of_pass_write_index: t.beginning_of_pass_write_index,
                        end_of_pass_write_index: t.end_of_pass_write_index,
                    }),
                });
                continue;
            };
            let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("shadow-depth"),
                color_attachments: &[],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &self.shadow_layers[c],
                    depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(1.0), store: wgpu::StoreOp::Store }),
                    stencil_ops: None,
                }),
                timestamp_writes: tw,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            self.draw_casters(&mut pass, c, vertex, index, bounds);
            casters(&mut pass, c);
        }
    }

    pub(crate) fn sun_commands(&self) -> &wgpu::Buffer {
        &self.shadow_draws
    }

    pub(crate) fn bind_casters(&self, pass: &mut wgpu::RenderPass<'_>, view: usize, vertex: &wgpu::Buffer, index: &wgpu::Buffer) {
        pass.set_pipeline(if self.options.shadow_slope_bias || self.options.z_stabilize { &self.depth_pipeline_sloped } else { &self.depth_pipeline });
        pass.set_bind_group(0, &self.depth_bg, &[(view as u64 * VIEW_STRIDE) as u32]);
        pass.set_vertex_buffer(0, vertex.slice(..));
        pass.set_index_buffer(index.slice(..), wgpu::IndexFormat::Uint32);
    }

    fn draw_casters(&self, pass: &mut wgpu::RenderPass<'_>, c: usize, vertex: &wgpu::Buffer, index: &wgpu::Buffer, bounds: Option<[u32; 3]>) {
        let n = self.object_count;
        self.bind_casters(pass, c, vertex, index);
        let offset = c as u64 * n as u64 * crate::DRAW_ARGS_BYTES;
        if self.compact {
            let cap = n.min(self.shadow_caps.lock().unwrap()[c]);
            crate::draw_compacted(pass, bounds.map(|b| b[c]), self.shadow_lists.as_ref(), c, &self.shadow_draws, offset, &self.shadow_counters, c as u64 * 4, cap);
        } else if let Some(r) = self.shadow_ranges.lock().unwrap().as_ref() {
            // the blocks of slots the cascade's cull can fill, in slot order
            crate::draw_ranges::draw(pass, &self.shadow_draws, offset, &r[c]);
        } else {
            pass.multi_draw_indexed_indirect(&self.shadow_draws, offset, n);
        }
    }

    /// The commands cascade `c`'s compacted list would be drawn with, uncapped
    /// (None: fixed slots, which a count cannot shorten).
    pub(crate) fn shadow_list_bound(&self, c: usize) -> Option<u32> {
        let planned = self.bounded.then(|| self.shadow_bounds.lock().unwrap().map_or(0, |b| b[c]));
        self.compact.then(|| planned.or_else(|| self.shadow_lists.as_ref().map(|l| l.bound(c))).unwrap_or(self.object_count).min(self.object_count))
    }

    pub(crate) fn set_shadow_caps(&self, caps: [u32; 3]) {
        *self.shadow_caps.lock().unwrap() = caps;
    }

    /// the planes (6 per cascade) and the refresh mask the last `update` gave the shadow cull.
    pub fn shadow_cull_planes(&self) -> ([[f32; 4]; 18], u32) {
        *self.shadow_planes.lock().unwrap()
    }

    /// this frame's slot ranges per cascade for the fixed-slot lists (after `update`).
    pub fn set_shadow_ranges(&self, ranges: Option<[crate::draw_ranges::Ranges; 3]>) {
        *self.shadow_ranges.lock().unwrap() = ranges;
    }

    /// this frame's bound per cascade for the bounded draws (after `update`; bounds.rs).
    pub fn set_shadow_bounds(&self, bounds: Option<[u32; 3]>) {
        *self.shadow_bounds.lock().unwrap() = bounds;
    }

    pub fn bind_main(&self, pass: &mut wgpu::RenderPass<'_>) {
        let bg = self.main_bg.lock().unwrap()[self.sky.parity()].clone(); // the previous frame for this parity
        pass.set_bind_group(1, &bg, &[]);
    }

    /// Bind group 1 of `LookGpu` for compute passes reading `look`, `lk_ao_z`, `lk_ao_samp`, `skyu`, `sky_prev`.
    pub fn bind_main_compute(&self, pass: &mut wgpu::ComputePass<'_>) {
        let bg = self.main_bg.lock().unwrap()[self.sky.parity()].clone();
        pass.set_bind_group(1, &bg, &[]);
    }

    /// `bind_main` for a pass drawing into `resolved_view` after the resolve
    /// (which flipped the parity): the bind group this frame's city pass took,
    /// which reads the history before the one being drawn into.
    pub fn bind_main_resolved(&self, pass: &mut wgpu::RenderPass<'_>) {
        let resolved = self.post_source.load(std::sync::atomic::Ordering::Relaxed) != 0;
        let p = if resolved { 1 - self.sky.parity() } else { self.sky.parity() };
        let bg = self.main_bg.lock().unwrap()[p].clone();
        pass.set_bind_group(1, &bg, &[]);
    }

    /// The sky, inside the city pass, after the opaque list.
    pub fn draw_sky(&self, pass: &mut wgpu::RenderPass<'_>) {
        self.draw_sky_with(pass, &self.sky_pipeline);
    }

    pub(crate) fn draw_sky_with(&self, pass: &mut wgpu::RenderPass<'_>, pipe: &wgpu::RenderPipeline) {
        pass.set_pipeline(pipe);
        pass.set_bind_group(0, &self.sky_bg, &[]);
        pass.draw(0..3, 0..1);
    }

    // The private pass samples the same exposure, LUT and bloom but never
    // updates the scene meter, temporal history or the player's bindings.
    pub(crate) fn preview_post(&self, enc: &mut wgpu::CommandEncoder, src: &wgpu::TextureView, out: &wgpu::TextureView, pipe: &wgpu::RenderPipeline, timestamp_writes: Option<wgpu::RenderPassTimestampWrites<'_>>) {
        let post = self.post.lock().unwrap();
        let binds = self.post_binds_mode(src, &post.as_ref().expect("frame HDR").bloom, false);
        let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("worktree post"),
            timestamp_writes,
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: out, resolve_target: None, depth_slice: None,
                ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::BLACK), store: wgpu::StoreOp::Store },
            })],
            ..Default::default()
        });
        pass.set_pipeline(pipe);
        pass.set_bind_group(0, &binds.post, &[]);
        pass.draw(0..3, 0..1);
    }

    /// The HDR scene target (single-sample; the MSAA resolve target when MSAA is on) for an output size.
    pub fn hdr_target(&self, w: u32, h: u32) -> wgpu::TextureView {
        if let Some(t) = self.post.lock().unwrap().as_ref().filter(|t| t.size == (w, h)) {
            return t.view.clone();
        }
        self.hdr_target_scaled(w, h, false).0
    }

    /// The HDR scene target and optional scaled depth target (`Some` when TAAU `render_scale < 1.0`
    /// or DRS is active and `allow_scale` is true). Under DRS (`compiled.drs`), targets are
    /// pre-allocated once at fixed `out_size` so dynamic scale changes incur zero reallocations.
    pub(crate) fn hdr_target_scaled(&self, out_w: u32, out_h: u32, allow_scale: bool) -> (wgpu::TextureView, Option<wgpu::TextureView>) {
        let device = &self.device;
        let out_size = (out_w, out_h);
        let drs_alloc = self.compiled.drs && self.drs_active() && allow_scale;
        let scale = if allow_scale && !drs_alloc { self.effective_render_scale() } else { 1.0 };
        let render_size = if drs_alloc {
            out_size
        } else {
            scaled_render_size_clamped(out_size, scale, device.limits().max_texture_dimension_2d)
        };
        let need_scaled_depth = drs_alloc || render_size != out_size;
        let mut p = self.post.lock().unwrap();
        if p.as_ref().map(|t| (t.size, t.render_size, t.scaled_depth.is_some())) != Some((out_size, render_size, need_scaled_depth)) {
            let tex = device.create_texture(&wgpu::TextureDescriptor {
                label: Some("hdr-scene"),
                size: wgpu::Extent3d { width: render_size.0, height: render_size.1, depth_or_array_layers: 1 },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: HDR_FORMAT,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_SRC,
                view_formats: &[],
            });
            let view = tex.create_view(&Default::default());
            let scaled_depth = need_scaled_depth.then(|| {
                device
                    .create_texture(&wgpu::TextureDescriptor {
                        label: Some("taau-scaled-depth"),
                        size: wgpu::Extent3d { width: render_size.0, height: render_size.1, depth_or_array_layers: 1 },
                        mip_level_count: 1,
                        sample_count: 1,
                        dimension: wgpu::TextureDimension::D2,
                        format: crate::DEPTH_FORMAT,
                        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
                        view_formats: &[],
                    })
                    .create_view(&Default::default())
            });
            // Volume/recon/vel live at `render_size`, while resolved histories, post_hdr, and bloom live at native `out_size`.
            self.sky.ensure_targets_scaled(render_size, out_size, HDR_FORMAT);
            let bloom = self.sky.bloom_view().unwrap_or_else(|| self.sky.dummy_hist.clone());
            let make = |src: &wgpu::TextureView| {
                device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("post-bg"),
                    layout: &self.post_bgl,
                    entries: &crate::agx::bind(&self.agx, vec![
                        wgpu::BindGroupEntry { binding: 0, resource: self.look_buf.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(src) },
                        wgpu::BindGroupEntry { binding: 2, resource: self.sky.uniform.as_entire_binding() }, // sky
                        wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(&bloom) },
                        wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::Sampler(self.sky.linear_sampler()) },
                        wgpu::BindGroupEntry { binding: 5, resource: wgpu::BindingResource::TextureView(&self.cam_lut.view) },
                        wgpu::BindGroupEntry { binding: 6, resource: wgpu::BindingResource::Sampler(&self.cam_lut.sampler) },
                    ]),
                })
            };
            let h0 = self.sky.history_view(0).unwrap_or_else(|| self.sky.dummy_hist.clone());
            let h1 = self.sky.history_view(1).unwrap_or_else(|| self.sky.dummy_hist.clone());
            let bind = [make(&view), make(&h0), make(&h1)];
            self.meter.bind_sources(device, out_size, [&view, &h0, &h1]);
            *self.post_binds_live.lock().unwrap() = None;
            *p = Some(PostTarget {
                size: out_size,
                render_size,
                view: view.clone(),
                scaled_depth: scaled_depth.clone(),
                bind,
                srcs: [view, h0, h1],
                bloom,
                photo_bind: None,
                cine_bind: None,
            });
            self.ensure_photo_bind(p.as_mut().unwrap());
            drop(p);
            self.rebuild_main_bg(); // the city pass reads the new histories
            let g = self.post.lock().unwrap();
            let t = g.as_ref().unwrap();
            return (t.view.clone(), t.scaled_depth.clone());
        }
        self.ensure_photo_bind(p.as_mut().unwrap());
        let t = p.as_ref().unwrap();
        (t.view.clone(), t.scaled_depth.clone())
    }

    /// (`--scale-card`) The scene's own depth target while it renders at a scaled size (TAAU), else None.
    pub fn scaled_depth_view(&self) -> Option<wgpu::TextureView> {
        self.post.lock().unwrap().as_ref().and_then(|t| t.scaled_depth.clone())
    }

    /// (`--photo-finish`) the photo pass's bind groups over the post's sources, once its pipeline exists.
    fn ensure_photo_bind(&self, t: &mut PostTarget) {
        if let (Some(photo), None) = (&self.photo, &t.photo_bind) {
            let [a, b, c] = &t.srcs;
            t.photo_bind = Some(photo.bind_groups(&self.device, &self.look_buf, [a, b, c], &self.sky.uniform, &t.bloom, self.sky.linear_sampler()));
        }
        // (`--look cinematic`) and the cinematic pass's.
        if let (Some(cine), None) = (&self.cine, &t.cine_bind) {
            let [a, b, c] = &t.srcs;
            t.cine_bind = Some(cine.bind_groups(&self.device, &self.look_buf, [a, b, c], &self.sky.uniform, &t.bloom, self.sky.linear_sampler()));
        }
    }

    /// (`--npc-hero`) Lock the portrait focus to `(focus_m, f_number)`, or `None` to follow
    /// the nearest hero's eyes.
    /// (eo-app `--clip`, `focus_m` / `f_number`) The clip's own lens `(focus_m, f_number)` under
    /// the camera model, in place of the metered focus; None as before.
    pub fn set_clip_lens(&self, lens: Option<(f32, f32)>) {
        if let Some(c) = &self.cine {
            c.set_clip_lens(lens);
        }
    }

    pub fn set_portrait_dof(&self, target: Option<(f32, f32)>) {
        *self.portrait_dof_override.lock().unwrap() = target;
    }

    /// (`--npc-hero`) The nearest hero's eye plane as `(focus_m, f_number)`, set each frame.
    pub(crate) fn set_portrait_dof_auto(&self, target: Option<(f32, f32)>) {
        *self.portrait_dof_auto.lock().unwrap() = target;
    }

    /// The frame the post reads this frame when the sky resolve ran (its
    /// resolved history), else None (the HDR target): the bridges' wire
    /// members are drawn over it (landmarks.rs `draw_overlay`).
    pub fn resolved_view(&self) -> Option<wgpu::TextureView> {
        let src = self.post_source.load(std::sync::atomic::Ordering::Relaxed) as usize;
        if src == 0 { None } else { self.sky.history_view(src - 1) }
    }

    /// Bytes of the HDR target (plus optional TAAU scaled depth), once it exists.
    pub fn hdr_bytes(&self) -> u64 {
        self.post
            .lock()
            .unwrap()
            .as_ref()
            .map(|t| {
                let px = t.render_size.0 as u64 * t.render_size.1 as u64;
                px * 8 + if t.scaled_depth.is_some() { px * 4 } else { 0 }
            })
            .unwrap_or(0)
    }

    /// photo mode: what post would read this frame (non-history post HDR if set, else HDR scene or resolved history).
    pub(crate) fn post_source_view(&self, hdr: &wgpu::TextureView) -> wgpu::TextureView {
        if let Some(v) = self.post_hdr_override.lock().unwrap().as_ref() {
            return v.clone();
        }
        match self.post_source.load(std::sync::atomic::Ordering::Relaxed) {
            0 => hdr.clone(),
            n => self.sky.history_view((n - 1) as usize).unwrap_or_else(|| hdr.clone()),
        }
    }

    /// photo mode: the bloom post would add (None with the bloom stage off or no targets yet).
    pub(crate) fn bloom_view(&self) -> Option<wgpu::TextureView> {
        if self.sky.options().bloom { self.sky.bloom_view() } else { None }
    }

    /// photo mode: the bloom as this frame's post pass would add it (its
    /// share, and the cinematic look's energy-kept share and prefilter), after `update`.
    /// Under `--cine-camera`, signals `-1.0` so `photo_mode.wgsl` applies `bloom_cam_part`
    /// while `look_cine_camera.wgsl` skips duplicate highlight subtraction.
    pub(crate) fn post_bloom(&self) -> crate::photo_mode::PostBloom {
        let [threshold, knee, ceiling, share] = self.sky.bloom_terms();
        let cine = self.cine.is_some() && self.options.look.is_cinematic();
        let cine_share = if !cine {
            0.0
        } else if self.sky.camera_on(&self.sky.options()) {
            -1.0
        } else {
            eo_look::cinematic::grade::CINE_BLOOM_SHARE as f32
        };
        crate::photo_mode::PostBloom { share, cine_share, threshold, knee, ceiling }
    }

    /// photo mode: which display passes exist (bit 0 `--photo-finish`'s, bit 1
    /// the cinematic look's: both are made the first time their option is on).
    pub(crate) fn post_variant(&self) -> u8 {
        self.photo.is_some() as u8 | (self.cine.is_some() as u8) << 1
    }

    /// photo mode: post's bind groups reading `src` with `bloom` in the
    /// bloom's place, one for each display pass made (`encode_post_with_water`
    /// picks the one in use, as for its own sources).
    pub(crate) fn post_binds(&self, src: &wgpu::TextureView, bloom: &wgpu::TextureView) -> PostBinds {
        self.post_binds_mode(src, bloom, true)
    }

    fn post_binds_mode(&self, src: &wgpu::TextureView, bloom: &wgpu::TextureView, photo_mode: bool) -> PostBinds {
        let post = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(if photo_mode { "post-bg-photo-mode" } else { "post-bg-live-hdr" }),
            layout: &self.post_bgl,
            entries: &crate::agx::bind(&self.agx, vec![
                wgpu::BindGroupEntry { binding: 0, resource: self.look_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(src) },
                wgpu::BindGroupEntry { binding: 2, resource: self.sky.uniform.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(bloom) },
                wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::Sampler(self.sky.linear_sampler()) },
                wgpu::BindGroupEntry { binding: 5, resource: wgpu::BindingResource::TextureView(&self.cam_lut.view) },
                wgpu::BindGroupEntry { binding: 6, resource: wgpu::BindingResource::Sampler(&self.cam_lut.sampler) },
            ]),
        });
        let photo = self.photo.as_ref().map(|p| p.bind_group_over(&self.device, &self.look_buf, src, &self.sky.uniform, bloom, self.sky.linear_sampler()));
        let cine = self.cine.as_ref().map(|c| c.bind_group_over(&self.device, &self.look_buf, src, &self.sky.uniform, bloom, self.sky.linear_sampler(), photo_mode));
        PostBinds { post, photo, cine }
    }

    /// Cached live post bind groups over a non-history HDR target (`post_hdr` / DoF / Motion Blur)
    /// and the frame's live bloom texture (`photo_mode = false`). Zero per-frame allocations in steady state.
    fn post_binds_live_for(&self, src: &wgpu::TextureView, bloom: &wgpu::TextureView) -> PostBinds {
        let st = src.texture();
        let bt = bloom.texture();
        let var = self.post_variant();
        let mut g = self.post_binds_live.lock().unwrap();
        if let Some((cs, cb, cv, binds)) = g.as_ref() {
            if cs == st && cb == bt && *cv == var {
                return binds.clone();
            }
        }
        let binds = self.post_binds_mode(src, bloom, false);
        crate::hitch::mark(crate::hitch::Mark::BindGroupCreated, 1);
        *g = Some((st.clone(), bt.clone(), var, binds.clone()));
        binds
    }

    /// HDR target -> output.
    pub fn encode_post(&self, enc: &mut wgpu::CommandEncoder, out: &wgpu::TextureView, ts: Option<(&wgpu::QuerySet, u32)>) {
        self.encode_post_with_water_src(enc, out, ts, None, None, None, false);
    }

    /// HDR target (or non-history `custom_hdr` from post-resolve wires / DoF / Motion Blur) -> output.
    /// When `cine_encoded` is true, `encode_cine_camera` already ran before `sky-bloom`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode_post_with_water_src(
        &self, enc: &mut wgpu::CommandEncoder, out: &wgpu::TextureView,
        ts: Option<(&wgpu::QuerySet, u32)>, water: Option<(&crate::water::WaterGpu, usize)>,
        photo_mode: Option<&PostBinds>, custom_hdr: Option<&wgpu::TextureView>, cine_encoded: bool,
    ) {
        let p = self.post.lock().unwrap();
        let t = p.as_ref().expect("hdr_target before encode_post");
        if self.scene_meter_active() && !self.station_fixed_exposure.load(std::sync::atomic::Ordering::Relaxed) {
            // the scene meter reads the frame post reads, before post
            let src = self.post_source.load(std::sync::atomic::Ordering::Relaxed) as usize;
            let prior = *self.meter_prior.lock().unwrap();
            self.meter.encode(enc, src, t.size, prior, self.sky.frame_index(), ts.map(|(q, b)| (q, b + crate::Q_SCENE_METER)));
        } else if let Some((q, b)) = ts {
            // the slot is written every frame (an empty pass)
            enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("scene-meter (off)"),
                timestamp_writes: Some(wgpu::ComputePassTimestampWrites { query_set: q, beginning_of_pass_write_index: Some(b + crate::Q_SCENE_METER), end_of_pass_write_index: Some(b + crate::Q_SCENE_METER + 1) }),
            });
        }
        // (`--cine-camera`) legacy fallback when a caller calls `encode_post` directly without staged `encode_cine_camera`.
        if !cine_encoded {
            if let (Some(c), true) = (&self.cine, self.options.look.is_cinematic()) {
                c.encode_camera(enc, self.post_source.load(std::sync::atomic::Ordering::Relaxed) as usize);
            }
        }
        let live_binds = if photo_mode.is_none() {
            custom_hdr.map(|src_view| self.post_binds_live_for(src_view, &t.bloom))
        } else {
            None
        };
        let tw = ts.map(|(q, b)| wgpu::RenderPassTimestampWrites { query_set: q, beginning_of_pass_write_index: Some(b + Q_POST), end_of_pass_write_index: Some(b + Q_POST + 1) });
        let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("post"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: out,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::BLACK), store: wgpu::StoreOp::Store },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: tw,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        let src = self.post_source.load(std::sync::atomic::Ordering::Relaxed) as usize; // sky
        // the source's bind groups: photo mode's output, live non-history HDR (post_hdr/DoF/MB), or the frame (HDR or resolved history).
        let (post_bind, photo_bind, cine_bind) = match (photo_mode, live_binds.as_ref()) {
            (Some(m), _) | (None, Some(m)) => (&m.post, m.photo.as_ref(), m.cine.as_ref()),
            (None, None) => (&t.bind[src.min(2)], t.photo_bind.as_ref().map(|b| &b[src.min(2)]), t.cine_bind.as_ref().map(|b| &b[src.min(2)])),
        };
        // `--look cinematic`: the cinematic pass (cine_post.rs; it takes the photo finish's lens itself).
        let cine = match (&self.cine, cine_bind, self.options.look.is_cinematic()) {
            (Some(c), Some(b), true) => Some((c, b)),
            _ => None,
        };
        match (&self.photo, photo_bind, self.options.photo_finish > 0 && cine.is_none()) {
            // `--photo-finish`: the photo pass over the same source (photo.rs).
            (Some(photo), Some(bind), true) => {
                pass.set_pipeline(&photo.pipeline);
                pass.set_bind_group(0, bind, &[]);
            }
            _ if cine.is_some() => {}
            _ if crate::live_game::enabled() && self.live_post.lock().unwrap().is_some() => {
                pass.set_pipeline(self.live_post.lock().unwrap().as_ref().unwrap());
                pass.set_bind_group(0, post_bind, &[]);
            }
            _ => {
                pass.set_pipeline(&self.post_pipeline);
                pass.set_bind_group(0, post_bind, &[]);
            }
        }
        if let Some((c, b)) = cine {
            pass.set_pipeline(&c.pipeline);
            pass.set_bind_group(0, b, &[]);
        }
        pass.draw(0..3, 0..1);
        if let Some((water, front)) = water {
            water.draw_submerged(&mut pass, self, front);
        }
    }

    /// Capture metadata must distinguish a measured zero from an uninstrumented bore.
    pub fn bore_probe_enabled(&self) -> bool {
        self.compiled.bore_probe
    }

    // what the agent renderer (agents.rs) needs to cast into the cascades.
    /// The cascades the last `encode_shadows` refreshed (bit c), 0 when shadows are off.
    pub fn encoded_shadow_mask(&self) -> u32 {
        if self.shadows_active() { self.state.lock().unwrap().mask } else { 0 }
    }
    /// World-to-light view-projection matrices of the three sun shadow cascades for the current frame.
    pub fn shadow_cascade_vps(&self) -> [[[f32; 4]; 4]; 3] {
        let st = self.state.lock().unwrap();
        let cascades = st.pending.map(|(c, _)| c).unwrap_or(st.last_cascades);
        [cascades[0].view_proj, cascades[1].view_proj, cascades[2].view_proj]
    }
    /// One depth view per cascade layer.
    pub fn shadow_layer_views(&self) -> &[wgpu::TextureView] {
        &self.shadow_layers
    }
    /// The cascade view-projections, 256 bytes a cascade (mat4 + copy step).
    pub fn shadow_view_buffer(&self) -> &wgpu::Buffer {
        &self.view_buf
    }
    // end agents

    /// Cascade far edges (view depth, metres) and texel sizes of the last update.
    pub fn cascade_summary(&self) -> Vec<(f64, f64)> {
        self.state.lock().unwrap().last_cascades.iter().map(|c| (c.split_far, c.texel_world)).collect()
    }
}

/// Blend `--dome-env`'s legacy dome SH (`dome`) with the frame's SH (`frame`)
/// by the physical daylight's weight `phys_w`: 0 takes `dome` verbatim, 1 keeps
/// `frame` verbatim so `--dome-env` never clobbers physical daylight's sky and
/// warm sunlit-ground SH.
fn blend_dome_env_sh(dome: &[eo_look::math::Rgb; 9], frame: &[eo_look::math::Rgb; 9], phys_w: f64) -> [eo_look::math::Rgb; 9] {
    let w = phys_w.clamp(0.0, 1.0);
    if w <= 0.0 {
        return *dome;
    }
    if w >= 1.0 {
        return *frame;
    }
    std::array::from_fn(|k| [0, 1, 2].map(|ch| dome[k][ch] * (1.0 - w) + frame[k][ch] * w))
}

/// (`--room-exposure`) a step of over a metre or a turn of over 45 degrees between two frames is
/// a jump (a film's cut, a teleport, a respawn), not a walk.
/// 0 a walk, 1 such a jump (it counts in a room), 2 a teleport of over 20 m (it counts anywhere).
pub(crate) fn eye_jumped(last: ([f32; 3], [f32; 3]), now: ([f32; 3], [f32; 3])) -> u8 {
    let step: f32 = (0..3).map(|i| (now.0[i] - last.0[i]).powi(2)).sum();
    let facing: f32 = (0..3).map(|i| now.1[i] * last.1[i]).sum();
    if step > 400.0 {
        2
    } else {
        u8::from(step > 1.0 || facing < std::f32::consts::FRAC_1_SQRT_2)
    }
}

#[cfg(test)]
mod dome_env_phys_tests {
    use super::*;

    #[test]
    fn dome_env_preserves_physical_daylight_sh() {
        let mut f = LookFrame::new(12.0);
        let d = eo_look::phys::Daylight::new(f.model.sun.dir(), 1.0, 1.0);
        eo_look::phys::apply(&mut f, &d);
        let dome = eo_look::env_sh_with_dome_colour(&f.model, &f.env_sh);
        assert_eq!(blend_dome_env_sh(&dome, &f.env_sh, 1.0), f.env_sh);
        assert_eq!(blend_dome_env_sh(&dome, &f.env_sh, 0.0), dome);
        let mid = blend_dome_env_sh(&dome, &f.env_sh, 0.5);
        for k in 0..9 {
            for ch in 0..3 {
                assert!((mid[k][ch] - 0.5 * (dome[k][ch] + f.env_sh[k][ch])).abs() < 1e-12);
            }
        }
        // Under physical daylight at noon, the preserved SH keeps the warm sunlit-ground
        // lower hemisphere instead of the dome-colour replacement.
        let down_phys = eo_look::sh_eval(&f.env_sh, [0.0, -1.0, 0.0]);
        let down_dome = eo_look::sh_eval(&dome, [0.0, -1.0, 0.0]);
        assert!(down_phys[0] > down_phys[2], "physical ground bounce is warm: {down_phys:?}");
        assert!(down_phys[0] > down_dome[0], "physical ground bounce outshines legacy dome ground: {down_phys:?} vs {down_dome:?}");
    }
}

#[test]
fn wave_optics_lake_gusts_select_both_sides_of_the_surface() {
    let defaults = LookOptions::default();
    assert!(!ShaderFeatures::of(&defaults, false, false, false).lake_gusts);
    let requested = LookOptions { wave_optics: true, water_waves: true, ..defaults };
    assert!(ShaderFeatures::of(&requested, false, false, false).lake_gusts);
    assert!(!ShaderFeatures::NONE.limit(&requested).lake_gusts);
    for wave_optics in [false, true] {
        for lake_gusts in [false, true] {
            let active = wave_optics && lake_gusts;
            let manual = ShaderFeatures { wave_optics, lake_gusts, ..ShaderFeatures::NONE };
            assert_eq!(manual.limit(&requested).lake_gusts, active);
            with_shader_features(manual, || {
                let waves = sf_select(crate::wgsl!("lake_waves.wgsl"));
                assert_eq!(waves.contains("fn lake_stress("), active);
            });
            for water_waves in [false, true] {
                let opts = LookOptions { water_waves, wave_optics, lake_gusts, ..Default::default() };
                let features = ShaderFeatures::of(&opts, false, false, false);
                assert_eq!(features.lake_gusts, active);
                with_shader_features(features, || {
                    let surface = city_shader_source_class(CITY_LANDMARK);
                    assert_eq!(surface.contains("fn lake_waves("), water_waves);
                    assert_eq!(surface.contains("fn lake_stress("), water_waves && active);
                    let common = crate::water::common_source(false, crate::water::ShaderBits { features: 0, parts: 0, debug: 0.0, optics: false });
                    let underwater = crate::water::draw_source(&common, &opts);
                    assert_eq!(underwater.contains("fn lake_stress("), active);
                });
            }
        }
    }
}

#[test]
fn natural_grass_ground_is_opt_in_and_valid_across_blade_distance() {
    use wgpu::naga;
    assert!(!LookOptions::default().natural_grass);
    assert!(!ShaderFeatures::ALL.natural_grass && !ShaderFeatures::NONE.natural_grass);
    let options = LookOptions { natural_grass: true, nature: NATURE_TURF, ..LookOptions::default() };
    let f = ShaderFeatures::of(&options, false, false, false);
    assert!(f.natural_grass && f.limit(&options).natural_grass);
    assert!(!ShaderFeatures::NONE.limit(&options).natural_grass);
    for (on, sward, photoreal) in [(false, false, false), (true, false, false), (true, false, true), (true, true, true)] {
        let features = ShaderFeatures { natural_grass: on, turf_sward: sward, ..f };
        crate::lawn_blades::sward::with_lawn_photoreal(photoreal, || with_shader_features(features, || {
            for (label, source, active) in [
                ("opaque", city_shader_source(), on),
                ("terrain", city_shader_source_class(CITY_GENERAL), on),
                ("far buildings", city_shader_source_far(), false),
            ] {
                assert_eq!(source.contains("natural_grass_ground(&s,"), active, "{label}");
                assert_eq!(source.matches("fn grass_field_filtered(").count(), usize::from(active), "{label}");
                let module = naga::front::wgsl::parse_str(&source).unwrap_or_else(|e| panic!("{label}: {}", e.emit_to_string(&source)));
                naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
                    .validate(&module)
                    .unwrap_or_else(|e| panic!("{label}: {}", e.emit_to_string(&source)));
            }
        }));
    }
}

#[cfg(test)]
#[test]
fn natural_grass_leaves_non_terrain_city_shaders_identical() {
    let sources = |natural_grass| {
        let f = ShaderFeatures { natural_grass, nature: NATURE_TURF, glass_rt: true, ..ShaderFeatures::ALL };
        with_shader_features(f, || [
            city_shader_source_blend_rt(&crate::rt_scene::blend_trace_wgsl(2)),
            city_shader_source_blend(),
            city_shader_source_class(CITY_GLASS),
            city_shader_source_class(CITY_STREET),
            city_shader_source_class(CITY_SPECIAL),
            city_shader_source_class(CITY_LANDMARK),
            city_shader_source_variant_probes(crate::ambient::ShaderLevels::Plane, ShadowLevels::Near, false),
            city_shader_source_far(),
            city_shader_source_wire(),
            city_shader_source_probe(),
        ])
    };
    for (i, (off, on)) in sources(false).into_iter().zip(sources(true)).enumerate() {
        assert!(off == on, "non-terrain variant {i} changed with natural grass");
    }
}

#[test]
fn clump_sward_ground_is_opt_in_and_valid_across_combinations() {
    use wgpu::naga;
    assert!(!LookOptions::default().clump_sward);
    assert!(!ShaderFeatures::ALL.clump_sward && !ShaderFeatures::NONE.clump_sward);
    let options = LookOptions { clump_sward: true, nature: NATURE_TURF, ..LookOptions::default() };
    let f = ShaderFeatures::of(&options, false, false, false);
    assert!(f.clump_sward && f.limit(&options).clump_sward);
    assert!(!ShaderFeatures::NONE.limit(&options).clump_sward);
    for (on, natural_grass, sward, photoreal) in [
        (false, false, false, false),
        (true, false, false, false),
        (true, false, false, true),
        (true, false, true, true),
        (true, true, true, true),
    ] {
        let features = ShaderFeatures { clump_sward: on, natural_grass, turf_sward: sward, ..f };
        crate::lawn_blades::sward::with_lawn_photoreal(photoreal, || with_shader_features(features, || {
            for (label, source, active) in [
                ("opaque", city_shader_source(), on),
                ("terrain", city_shader_source_class(CITY_GENERAL), on),
                ("far buildings", city_shader_source_far(), false),
            ] {
                assert_eq!(source.contains("cs_apply_ground("), active, "{label}");
                assert_eq!(source.contains("cc0_clump_sward_apply("), active, "{label}");
                assert_eq!(source.matches("fn cs_field(").count(), usize::from(active), "{label}");
                assert_eq!(source.contains("palace_layered_ground(&s,"), !active, "{label}");
                let module = naga::front::wgsl::parse_str(&source).unwrap_or_else(|e| panic!("{label}: {}", e.emit_to_string(&source)));
                naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
                    .validate(&module)
                    .unwrap_or_else(|e| panic!("{label}: {}", e.emit_to_string(&source)));
                if label == "terrain" && source.contains(crate::yards::YD_STUB_WGSL) {
                    let yards_live = format!(
                        "\nconst YD_ON: bool = true;\nconst YD_CANOPY: bool = true;\nconst YD_TONES: array<vec3<f32>, 4> = array<vec3<f32>, 4>(vec3<f32>(0.1), vec3<f32>(0.1), vec3<f32>(0.3), vec3<f32>(0.2));\nconst YD_LITTER: vec3<f32> = vec3<f32>(0.06);\nconst YD_RATIO_MAX: f32 = 2.0;\nconst YD_PLANTS_M: vec2<f32> = vec2<f32>(35.0, 65.0);\nconst YD_PLANS: u32 = 2u;\n{}\n",
                        crate::wgsl!("yards.wgsl"),
                    );
                    let with_yards = source.replacen(crate::yards::YD_STUB_WGSL, &yards_live, 1);
                    assert!(with_yards.contains("cc0_yard_lawn_override("));
                    let ym = naga::front::wgsl::parse_str(&with_yards).unwrap_or_else(|e| panic!("terrain+yards: {}", e.emit_to_string(&with_yards)));
                    naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
                        .validate(&ym)
                        .unwrap_or_else(|e| panic!("terrain+yards: {}", e.emit_to_string(&with_yards)));
                }
            }
        }));
    }
}

#[test]
fn clump_sward_leaves_non_terrain_city_shaders_identical() {
    let sources = |clump_sward| {
        let f = ShaderFeatures { clump_sward, nature: NATURE_TURF, glass_rt: true, ..ShaderFeatures::ALL };
        with_shader_features(f, || [
            city_shader_source_blend_rt(&crate::rt_scene::blend_trace_wgsl(2)),
            city_shader_source_blend(),
            city_shader_source_class(CITY_GLASS),
            city_shader_source_class(CITY_STREET),
            city_shader_source_class(CITY_SPECIAL),
            city_shader_source_class(CITY_LANDMARK),
            city_shader_source_variant_probes(crate::ambient::ShaderLevels::Plane, ShadowLevels::Near, false),
            city_shader_source_far(),
            city_shader_source_wire(),
            city_shader_source_probe(),
        ])
    };
    for (i, (off, on)) in sources(false).into_iter().zip(sources(true)).enumerate() {
        assert!(off == on, "non-terrain variant {i} changed with clump sward");
    }
}

#[cfg(test)]
mod rt_refine_tests {
    //! (`--rt-refine`) The traced light's refinements: out of the traced passes' sources without
    //! the switch, in them (parsing and validating) with it, in no other source.
    use super::*;
    use wgpu::naga;

    fn validate(label: &str, src: &str) {
        let m = naga::front::wgsl::parse_str(src).unwrap_or_else(|e| panic!("{label}: {}", e.emit_to_string(src)));
        naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
            .validate(&m)
            .unwrap_or_else(|e| panic!("{label}: {}", e.emit_to_string(src)));
    }

    #[test]
    fn the_refinements_compile_in_only_with_the_switch() {
        for rt_refine in [false, true] {
            let f = ShaderFeatures { rt_refine, rt_gi: true, rt_reflect: true, ..ShaderFeatures::ALL };
            with_shader_features(f, || {
                for (label, src) in [("rt-gi", crate::rt_gi::shader_source()), ("rt-reflect", crate::rt_reflect::shader_source()), ("rt-composite", crate::rt_composite::shader_source())] {
                    validate(label, &src);
                    assert_eq!(src.contains("// (`--rt-refine`)"), rt_refine, "{label}");
                    assert!(!src.contains("// sf:RT_REFINE"), "{label}: a marker left");
                }
                assert!(!city_shader_source().contains("--rt-refine"), "the city's shaders hold none of it");
            });
        }
        let o = LookOptions::default();
        assert!(!o.rt_refine);
        assert!(!ShaderFeatures::of(&LookOptions { rt_refine: true, ..o }, false, false, false).rt_refine, "no refinements without a traced pass");
        let rt = LookOptions { rt_refine: true, lighting: LightingOptions { rt_gi: true, ..LightingOptions::OFF }, ..o };
        assert!(ShaderFeatures::of(&rt, false, false, false).rt_refine);
        assert!(!ShaderFeatures::NONE.limit(&rt).rt_refine && !ShaderFeatures::ALL.rt_refine);
    }
}

#[cfg(test)]
mod station_shader_tests {
    //! (`--subway-art`) The station's baked light: out of every source without the station,
    //! and in the city's near pipelines only (validating there) with it.
    use super::*;
    use wgpu::naga;

    fn validate(label: &str, src: &str) {
        let m = naga::front::wgsl::parse_str(src).unwrap_or_else(|e| panic!("{label}: {}", e.emit_to_string(src)));
        naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
            .validate(&m)
            .unwrap_or_else(|e| panic!("{label}: {}", e.emit_to_string(src)));
    }

    fn sources() -> Vec<(&'static str, String)> {
        vec![
            ("city", city_shader_source()),
            ("city general", city_shader_source_class(CITY_GENERAL)),
            ("city street", city_shader_source_class(CITY_STREET)),
            ("city landmark", city_shader_source_class(CITY_LANDMARK)),
            ("city blend", city_shader_source_blend()),
            ("far", city_shader_source_far()),
            ("props", props_city_source(city_shader_source_variant_probes(crate::ambient::ShaderLevels::Plane, ShadowLevels::Near, false))),
        ]
    }

    #[test]
    fn off_the_sources_hold_none_of_it() {
        for aaa in [0, AAA_ALL] {
            with_shader_features(ShaderFeatures { aaa_buildings: aaa, ..ShaderFeatures::ALL }, || {
                for (label, src) in sources() {
                    assert!(!src.contains("st_baked") && !src.contains("ST_BAKED_W") && !src.contains("fn st_tex"), "{label} holds the station without it (aaa {aaa})");
                    assert!(!src.contains("// sf:STATION"), "{label}: a marker left");
                }
            });
        }
    }

    #[test]
    fn on_the_city_validates_and_the_far_layer_and_props_stay_without_it() {
        // a textured material in the table (station.rs), as eo-app sets it with the art loaded
        let marble = crate::station::StationTexture {
            material: 3,
            layer: 0,
            repeat_m: 0.8,
            albedo: [0.42, 0.42, 0.46],
            flatten: 0.35,
            saturation: 1.0,
            tile_tone: [0.6, 0.6, 0.95],
            tile_shift: [0.6, 0.6],
            joints: [0.6, 0.6, 0.0096],
            joint_colour: [0.32, 0.32, 0.31],
            rough_base: 0.12,
            rough_gain: 1.6,
            normal: 1.0,
        };
        crate::station::set_textures([0.7071, -0.7071], vec![marble]);
        for aaa in [0, AAA_ALL] {
            for tunnels in [false, true] {
                let f = ShaderFeatures { station: true, aaa_buildings: aaa, tunnels, structures: tunnels, ..ShaderFeatures::ALL };
                with_shader_features(f, || {
                    for (label, src) in sources() {
                        let what = format!("{label} (aaa {aaa}, tunnels {tunnels})");
                        validate(&what, &src);
                        let here = label.starts_with("city");
                        assert_eq!(src.contains("fn st_baked_light"), here, "{what}: the station's light");
                        assert_eq!(src.contains("fn st_textured") && src.contains("case 3u:"), here, "{what}: the station's textures");
                    }
                });
            }
        }
    }

    #[test]
    fn the_station_is_the_worlds() {
        let o = LookOptions::default();
        assert!(!ShaderFeatures::of(&o, true, true, true).station, "`of` leaves it off: eo-app sets it with the station loaded");
        assert!(!ShaderFeatures::ALL.station && !ShaderFeatures::NONE.station);
    }
}

#[cfg(test)]
mod escalator_shader_tests {
    //! (`--subway`) The running escalators' steps: out of every source without a belt, and in the city's
    //! near pipelines only (validating there) with one.
    use super::*;
    use wgpu::naga;

    fn validate(label: &str, src: &str) {
        let m = naga::front::wgsl::parse_str(src).unwrap_or_else(|e| panic!("{label}: {}", e.emit_to_string(src)));
        naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
            .validate(&m)
            .unwrap_or_else(|e| panic!("{label}: {}", e.emit_to_string(src)));
    }

    fn sources() -> Vec<(&'static str, String)> {
        vec![
            ("city", city_shader_source()),
            ("city general", city_shader_source_class(CITY_GENERAL)),
            ("city landmark", city_shader_source_class(CITY_LANDMARK)),
            ("city blend", city_shader_source_blend()),
            ("far", city_shader_source_far()),
            ("props", props_city_source(city_shader_source_variant_probes(crate::ambient::ShaderLevels::Plane, ShadowLevels::Near, false))),
        ]
    }

    #[test]
    fn off_the_sources_hold_none_of_it_and_on_the_city_validates() {
        let _held = crate::escalators::TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        with_shader_features(ShaderFeatures::ALL, || {
            for (label, src) in sources() {
                assert!(!src.contains("esc_move") && !src.contains("// sf:ESCALATORS"), "{label} holds the escalators without them");
            }
        });
        let belt = eo_landmarks::access::Conveyor { p: [1.0, 2.0], u: [0.0, 1.0], x: -0.8, half: 0.6, s0: 1.6, s1: 16.0, s_top: 2.8, s_foot: 15.0, top_y: 3.0, floor_y: -4.0, tan: 0.57735, pitch: 0.4, speed: -0.5 };
        crate::escalators::set_belts(vec![belt]);
        with_shader_features(ShaderFeatures { escalators: true, ..ShaderFeatures::ALL }, || {
            for (label, src) in sources() {
                validate(label, &src);
                let here = label.starts_with("city");
                assert_eq!(src.contains("fn esc_move") && src.contains("case 0u: { return EscBelt("), here, "{label}: the belts");
            }
        });
        crate::escalators::set_belts(vec![]);
    }
}

#[cfg(test)]
mod lift_car_shader_tests {
    //! A lift car's finishes (`--no-lift-interior` off): out of every source without a finished car, and in the
    //! city's near pipelines only (validating there) with one.
    use super::*;
    use wgpu::naga;

    fn validate(label: &str, src: &str) {
        let m = naga::front::wgsl::parse_str(src).unwrap_or_else(|e| panic!("{label}: {}", e.emit_to_string(src)));
        naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
            .validate(&m)
            .unwrap_or_else(|e| panic!("{label}: {}", e.emit_to_string(src)));
    }

    #[test]
    fn off_the_sources_hold_none_of_it_and_on_the_city_validates() {
        let sources = || {
            vec![
                ("city", city_shader_source()),
                ("city general", city_shader_source_class(CITY_GENERAL)),
                ("city landmark", city_shader_source_class(CITY_LANDMARK)),
                ("city blend", city_shader_source_blend()),
                ("far", city_shader_source_far()),
                ("props", props_city_source(city_shader_source_variant_probes(crate::ambient::ShaderLevels::Plane, ShadowLevels::Near, false))),
            ]
        };
        with_shader_features(ShaderFeatures::ALL, || {
            for (label, src) in sources() {
                assert!(!src.contains("fn lift_surface") && !src.contains("// sf:LIFT_CAR"), "{label} holds the lift finishes without them");
            }
        });
        with_shader_features(ShaderFeatures { lift_car: true, ..ShaderFeatures::ALL }, || {
            for (label, src) in sources() {
                validate(label, &src);
                let here = label.starts_with("city");
                assert_eq!(src.contains("fn lift_surface") && src.contains("const LIFT_LAMP_CD"), here, "{label}: the lift finishes");
            }
        });
    }
}

#[cfg(test)]
mod market_shader_tests {
    //! (`--supermarket`, `--interior-pbr`, `--rt-refine`) The market's and the traced light's
    //! shader code: out of every source without the switches, and every source it reaches
    //! parsing and validating with them, in the city's classes and passes only.
    use super::*;
    use wgpu::naga;

    fn validate(label: &str, src: &str) {
        let m = naga::front::wgsl::parse_str(src).unwrap_or_else(|e| panic!("{label}: {}", e.emit_to_string(src)));
        naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
            .validate(&m)
            .unwrap_or_else(|e| panic!("{label}: {}", e.emit_to_string(src)));
    }

    fn gather() -> String {
        format!(
            "{}\n{}\nconst LT_TILE_M: f32 = 1.0;\n{}{}",
            crate::wgsl!("sky_common.wgsl"),
            crate::sky::sea_wgsl(),
            crate::shop_lights::wgsl() + &crate::sky::cine_lamps_wgsl(shader_features().cinematic) + &crate::sky::night_photometry_wgsl() + &crate::sky::lamp_bounce_wgsl() + &crate::sky::lamp_units_wgsl(),
            sf_select(crate::wgsl!("sky_lights.wgsl"))
        )
    }

    /// Every source the switches touch, by name.
    fn sources() -> Vec<(&'static str, String)> {
        vec![
            ("city", city_shader_source()),
            ("city general", city_shader_source_class(CITY_GENERAL)),
            ("city street", city_shader_source_class(CITY_STREET)),
            ("city landmark", city_shader_source_class(CITY_LANDMARK)),
            ("city special", city_shader_source_class(CITY_SPECIAL)),
            ("city probe", city_shader_source_probe()),
            ("city blend", city_shader_source_blend()),
            ("far", city_shader_source_far()),
            ("props", props_city_source(city_shader_source_variant_probes(crate::ambient::ShaderLevels::Plane, ShadowLevels::Near, false))),
            ("occlusion", ao_shader_source()),
            ("gather", gather()),
            ("rt-gi", crate::rt_gi::shader_source()),
            ("rt-reflect", crate::rt_reflect::shader_source()),
            ("rt-composite", crate::rt_composite::shader_source()),
        ]
    }

    const MARKERS: [&str; 7] = ["F_UV0_MAPS", "lk_sm_enclosure", "LK_INTERIOR_PBR", "lt_interior_shop", "ao_sm_inside", "rt_in_interior", "emissive_scale"];

    #[test]
    fn off_the_sources_hold_none_of_it() {
        for aaa in [0, AAA_ALL] {
            let f = ShaderFeatures { aaa_buildings: aaa, rt_gi: true, rt_reflect: true, ..ShaderFeatures::ALL };
            with_shader_features(f, || {
                for (label, src) in sources() {
                    for m in MARKERS {
                        assert!(!src.contains(m), "{label} holds {m} with the switches off (aaa {aaa})");
                    }
                    assert!(!src.contains("// sf:SUPERMARKET") && !src.contains("// sf:INTERIOR_PBR") && !src.contains("// sf:RT_REFINE"), "{label}: a marker left");
                }
            });
        }
    }

    /// (`--garage-lights`) Every source the switches touch validates with the garages' lights
    /// compiled in (their lenses, their light, the deck fill, the enclosure), on and off.
    #[test]
    fn the_garage_lights_validate_in_every_source() {
        let _switches = crate::garage_lights::SWITCHES.lock().unwrap_or_else(|e| e.into_inner());
        for (fill, enc) in [(true, true), (false, true), (true, false)] {
            crate::garage_lights::set_deck_fill(fill);
            crate::garage_lights::set_enclosure(enc);
            let f = ShaderFeatures { garage_lights: true, rt_gi: true, rt_reflect: true, ..ShaderFeatures::ALL };
            with_shader_features(f, || {
                // with the props thread's own modules (`props_city_base_source`: the draw and the leaves')
                let props = [("props draw", crate::props::prop_draw_source()), ("props leaves", crate::props::leaf_pbr_source())];
                for (label, src) in sources().into_iter().chain(props) {
                    validate(&format!("{label} (garage lights, deck fill {fill}, enclosure {enc})"), &src);
                }
                // `hlod-draw` (far layer) and `prop-cutout` sit at Apple Metal's compiler limit
                // and draw no covered garage interiors: `GL_ENCLOSURE` must fold false in both.
                assert!(city_shader_source_far().contains("const GL_ENCLOSURE: bool = false;"), "far layer folds GL_ENCLOSURE off");
                assert!(props_city_base_source().contains("const GL_ENCLOSURE: bool = false;"), "props fold GL_ENCLOSURE off");
            });
        }
        crate::garage_lights::set_deck_fill(true);
        crate::garage_lights::set_enclosure(true);
    }

    #[test]
    fn on_every_source_validates_and_the_market_stays_in_the_city() {
        for (supermarket, interior_pbr, rt_refine) in [(true, false, false), (true, true, false), (false, false, true), (true, true, true), (false, true, false)] {
            for aaa in [0, AAA_ALL] {
                let f = ShaderFeatures { supermarket, interior_pbr, rt_refine, aaa_buildings: aaa, rt_gi: true, rt_reflect: true, ..ShaderFeatures::ALL };
                with_shader_features(f, || {
                    for (label, src) in sources() {
                        let what = format!("{label} (market {supermarket}, interior {interior_pbr}, refine {rt_refine}, aaa {aaa})");
                        validate(&what, &src);
                        let market_here = matches!(label, "city" | "city general" | "city street" | "city landmark" | "city special" | "city probe" | "city blend" | "rt-gi" | "rt-reflect");
                        assert_eq!(src.contains("F_UV0_MAPS"), supermarket && market_here, "{what}: the UV0 maps");
                        assert_eq!(src.contains("fn lt_interior_shop"), supermarket && label == "gather", "{what}: the practicals' gather");
                        let interior = supermarket && interior_pbr;
                        let interior_here = matches!(label, "city" | "city general" | "city street" | "city landmark" | "city special" | "city probe" | "city blend" | "occlusion" | "rt-gi" | "rt-reflect" | "rt-composite");
                        assert_eq!(src.contains("ao_sm_inside") || src.contains("lk_sm_enclosure") || src.contains("rt_in_interior") || src.contains("rc_in_interior"), interior && interior_here, "{what}: the interior");
                        let rt = label.starts_with("rt-");
                        assert_eq!(src.contains("// (`--rt-refine`)"), rt_refine && rt, "{what}: the traced light's refinements");
                    }
                    if supermarket && interior_pbr {
                        for (class, on) in [(CITY_GENERAL, true), (CITY_STREET, false), (CITY_LANDMARK, false), (CITY_SPECIAL, false)] {
                            let src = city_shader_source_class(class);
                            assert_eq!(src.contains("const LK_INTERIOR_PBR: bool = true;"), on, "class {class}");
                        }
                    }
                });
            }
        }
    }

    #[test]
    fn park_aaa_uv0_and_alpha_mask_validate_and_stay_opt_in() {
        // Off by default in ALL / NONE (zero F_ALPHA_MASK, F_UV0_MAPS, or @binding(38..40) bleed).
        with_shader_features(ShaderFeatures::ALL, || {
            for (label, src) in sources() {
                assert!(!src.contains("F_ALPHA_MASK"), "{label}: F_ALPHA_MASK leaked when park_aaa is off");
                assert!(!src.contains("park_aaa_discard"), "{label}: park_aaa_discard leaked when park_aaa is off");
                assert!(!src.contains("// sf:PARK_AAA") && !src.contains("// sf:UV0_MAPS"), "{label}: unresolved marker");
                for b in 38..=40 {
                    assert!(!src.contains(&format!("@binding({b})")), "{label}: 4K @binding({b}) leaked when park_aaa is off");
                }
                assert!(!src.contains("const SF_PARK_PBR4K: bool = true;"), "{label}: SF_PARK_PBR4K leaked when park_aaa is off");
            }
        });
        // On with park_aaa alone, with supermarket, and with TAAU: every pipeline validates under naga,
        // `F_ALPHA_MASK` (`discard;`) lives ONLY in `CITY_SPECIAL` + `CITY_ALL` (preserving Early-Z on
        // `CITY_GENERAL`, `CITY_LANDMARK`, `CITY_STREET`), and 4K bindings 38..40 live ONLY in
        // `CITY_LANDMARK`, `CITY_GENERAL`, and `CITY_ALL`.
        for (supermarket, taau, aaa) in [
            (false, false, 0),
            (false, true, AAA_ALL),
            (true, true, AAA_ALL),
        ] {
            let f = ShaderFeatures {
                park_aaa: true,
                supermarket,
                taau,
                aaa_buildings: aaa,
                rt_gi: true,
                rt_reflect: true,
                glass_rt: true,
                ..ShaderFeatures::ALL
            };
            with_shader_features(f, || {
                let mut all_cases = sources();
                all_cases.push(("agents", city_shader_source_variant_probes(crate::ambient::ShaderLevels::Plane, ShadowLevels::Near, false)));
                all_cases.push(("city blend rt", city_shader_source_blend_rt(&crate::rt_scene::blend_trace_wgsl(2))));
                for (label, src) in &all_cases {
                    let what = format!("{label} (park_aaa, market {supermarket}, taau {taau}, aaa {aaa})");
                    validate(&what, src);
                    let uv0_here = matches!(
                        *label,
                        "city" | "city general" | "city street" | "city landmark" | "city special" | "city probe" | "city blend" | "city blend rt" | "rt-gi" | "rt-reflect"
                    );
                    let mask_here = matches!(*label, "city" | "city special");
                    let pbr4k_here = matches!(*label, "city" | "city general" | "city landmark");
                    assert_eq!(src.contains("F_UV0_MAPS"), uv0_here, "{what}: F_UV0_MAPS");
                    assert_eq!(src.contains("F_ALPHA_MASK"), mask_here, "{what}: F_ALPHA_MASK");
                    assert_eq!(src.contains("park_aaa_discard"), mask_here, "{what}: park_aaa_discard");
                    if matches!(*label, "city general" | "city landmark" | "city street" | "city blend" | "city blend rt" | "city probe") {
                        assert!(!src.contains("discard;"), "{what}: Early-Z regression — unexpected discard;");
                    }
                    assert_eq!(src.contains("const SF_PARK_PBR4K: bool = true;"), pbr4k_here, "{what}: SF_PARK_PBR4K");
                    for b in 38..=40 {
                        assert_eq!(src.contains(&format!("@binding({b})")), pbr4k_here, "{what}: @binding({b})");
                    }
                    assert_eq!(src.contains("fn lt_interior_shop"), supermarket && *label == "gather", "{what}: shop gather");
                }
            });
        }
    }

    #[test]
    fn interior_enclosure_maps_an_oriented_basis_and_refuses_a_degenerate_one() {
        let theta = 37.0f64.to_radians();
        let across = [theta.cos(), theta.sin()];
        let back = [-theta.sin(), theta.cos()];
        let origin = [142.5, -288.25];
        let enc = InteriorEnclosure::from_basis(origin, across, back, 6.2, 10.7).expect("a valid basis");
        let w = [(origin[0] + across[0] * 12.0 + back[0] * 7.5) as f32, (origin[1] + across[1] * 12.0 + back[1] * 7.5) as f32];
        let [lx, lz] = enc.world_to_local(w);
        assert!((lx - 12.0).abs() < 1e-4 && (lz - 7.5).abs() < 1e-4, "({lx}, {lz})");
        assert!(InteriorEnclosure::from_basis(origin, [1.0, 0.0], [2.0, 0.0], 0.0, 4.5).is_none());
        assert!(InteriorEnclosure::from_basis(origin, across, back, 5.0, 5.0).is_none());
    }

    #[test]
    fn the_switches_are_off_by_default_and_compiled_only_with_their_world() {
        let o = LookOptions::default();
        assert!(!o.interior_pbr && !o.rt_refine);
        let f = ShaderFeatures::of(&LookOptions { interior_pbr: true, rt_refine: true, ..o }, false, false, false);
        assert!(!f.supermarket && !f.interior_pbr, "the market is the world's: `of` leaves it off");
        assert!(!f.rt_refine, "no refinements without a traced pass");
        let rt = LookOptions { rt_refine: true, lighting: LightingOptions { rt_gi: true, ..LightingOptions::OFF }, ..o };
        assert!(ShaderFeatures::of(&rt, false, false, false).rt_refine);
        assert!(!ShaderFeatures::NONE.limit(&LookOptions { interior_pbr: true, rt_refine: true, ..o }).interior_pbr);
        assert!(!ShaderFeatures::ALL.supermarket && !ShaderFeatures::ALL.interior_pbr && !ShaderFeatures::ALL.rt_refine);
    }

    #[test]
    fn uv0_maps_validates_in_city_and_rt_and_stays_opt_in_for_all_none() {
        let o = LookOptions::default();
        assert!(!ShaderFeatures::ALL.uv0_maps && !ShaderFeatures::NONE.uv0_maps && !ShaderFeatures::of(&o, true, true, true).uv0_maps);
        for (taau, aaa) in [(false, 0), (true, AAA_ALL)] {
            let f = ShaderFeatures {
                uv0_maps: true,
                taau,
                aaa_buildings: aaa,
                rt_gi: true,
                rt_reflect: true,
                ..ShaderFeatures::ALL
            };
            with_shader_features(f, || {
                for (label, src) in sources() {
                    let what = format!("{label} (uv0_maps, taau {taau}, aaa {aaa})");
                    validate(&what, &src);
                    let uv0_here = matches!(
                        label,
                        "city" | "city general" | "city street" | "city landmark" | "city special" | "city probe" | "city blend" | "rt-gi" | "rt-reflect"
                    );
                    assert_eq!(src.contains("F_UV0_MAPS"), uv0_here, "{what}: F_UV0_MAPS");
                    assert!(!src.contains("F_ALPHA_MASK"), "{what}: uv0_maps alone does not pull park_aaa discard");
                }
                assert!(city_shader_source().contains("kind == 4u || kind == 9u || kind == 10u"));
                assert!(city_shader_source_far().contains("const CC0_WORLD_DECALS: bool = false;"));
                assert!(props_city_source(city_shader_source_variant_probes(crate::ambient::ShaderLevels::Plane, ShadowLevels::Near, false)).contains("const CC0_WORLD_DECALS: bool = false;"));
            });
        }
    }

    #[test]
    fn dolores_optics_switch_and_shaders_validate() {
        let a = |v: &[&str]| v.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        assert!(!dolores_optics_in_args(&a(&["eo-app"])));
        assert!(!dolores_optics_in_args(&a(&["eo-app", "--quality", "medium"])));
        assert!(dolores_optics_in_args(&a(&["eo-app", "--play"])));
        assert!(dolores_optics_in_args(&a(&["eo-app", "--play-look"])));
        assert!(!dolores_optics_in_args(&a(&["eo-app", "--play-look", "--no-dolores-optics"])));
        assert!(dolores_optics_in_args(&a(&["eo-app", "--no-dolores-optics", "--dolores-optics"])));
        with_dolores_optics(true, || {
            let f = ShaderFeatures { aaa_buildings: AAA_ALL, nature: NATURE_ALL, cinematic: true, ..ShaderFeatures::ALL };
            with_shader_features(f, || {
                for (label, src) in sources() {
                    validate(&format!("{label} (dolores_optics)"), &src);
                }
                assert!(look_common_source().contains("const SF_DOLORES_OPTICS: bool = true;"));
                assert!(look_common_source().contains("const AT_DAY_OPTICS: f32 = 1.0;"));
            });
        });
        with_dolores_optics(false, || {
            assert!(look_common_source().contains("const SF_DOLORES_OPTICS: bool = false;"));
            assert!(look_common_source().contains("const AT_DAY_OPTICS: f32 = 0.0;"));
        });
    }

    #[test]
    fn aged_signs_switch_and_shaders_validate() {
        // Strictly off by default so default city frames never compile or pay for it.
        assert!(!aged_signs_enabled());
        assert!(look_common_source().contains("const SF_COASTAL_AGED_SIGNS: bool = false;"));
        with_aged_signs(true, || {
            let f_on = ShaderFeatures { supermarket: true, ..ShaderFeatures::ALL };
            with_shader_features(f_on, || {
                assert!(look_common_source().contains("const SF_COASTAL_AGED_SIGNS: bool = true;"));
                for (label, src) in sources() {
                    validate(&format!("{label} (aged_signs)"), &src);
                }
            });
            // Even when enabled, remains false whenever UV0 signage (`supermarket`) is compiled out.
            let f_off = ShaderFeatures { supermarket: false, ..ShaderFeatures::NONE };
            with_shader_features(f_off, || {
                assert!(look_common_source().contains("const SF_COASTAL_AGED_SIGNS: bool = false;"));
            });
        });
        with_aged_signs(false, || {
            let f_on = ShaderFeatures { supermarket: true, ..ShaderFeatures::ALL };
            with_shader_features(f_on, || {
                assert!(look_common_source().contains("const SF_COASTAL_AGED_SIGNS: bool = false;"));
            });
        });
    }
}

#[cfg(test)]
mod unified_reflect_window_sunlight_tests {
    //! (`--unified-reflect`, `--window-sunlight`) Shader gating, Naga validation across every
    //! pipeline variant (city classes, blend, far, props, water, RT), and off-by-default invariants.
    use super::*;
    use wgpu::naga;

    fn validate(label: &str, src: &str) {
        let m = naga::front::wgsl::parse_str(src).unwrap_or_else(|e| panic!("{label}: {}", e.emit_to_string(src)));
        naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
            .validate(&m)
            .unwrap_or_else(|e| panic!("{label}: {}", e.emit_to_string(src)));
    }

    fn water_source() -> String {
        format!(
            "{}\n{}\n{}\n{}\n{}\n{}\n{}\n{}\n{}",
            crate::water::common_source(false, crate::water::ShaderBits { features: 0, parts: 0, debug: 0.0, optics: false }),
            look_common_source(),
            &crate::far_sun_shade::light_core(crate::wgsl!("sky_light_core.wgsl")),
            LOOK_EXT_WGSL,
            sf_select(crate::wgsl!("water.wgsl")),
            crate::wgsl!("water_surf.wgsl"),
            crate::wgsl!("water_spray.wgsl"),
            crate::far_shadow::WGSL,
            crate::probe_grid::wgsl(true),
        )
    }

    fn sources() -> Vec<(&'static str, String)> {
        vec![
            ("city", city_shader_source()),
            ("city general", city_shader_source_class(CITY_GENERAL)),
            ("city street", city_shader_source_class(CITY_STREET)),
            ("city landmark", city_shader_source_class(CITY_LANDMARK)),
            ("city blend", city_shader_source_blend()),
            ("far", city_shader_source_far()),
            ("props", props_city_source(city_shader_source_variant_probes(crate::ambient::ShaderLevels::Plane, ShadowLevels::Near, false))),
            ("props base", props_city_base_source()),
            ("water", water_source()),
            ("rt-gi", crate::rt_gi::shader_source()),
            ("rt-reflect", crate::rt_reflect::shader_source()),
            ("rt-composite", crate::rt_composite::shader_source()),
        ]
    }

    #[test]
    fn off_by_default_and_compiled_out() {
        let o = LookOptions::default();
        assert!(!o.unified_reflect && !o.window_sunlight);
        assert!(!ShaderFeatures::ALL.unified_reflect && !ShaderFeatures::ALL.window_sunlight);
        assert!(!ShaderFeatures::NONE.unified_reflect && !ShaderFeatures::NONE.window_sunlight);
        let on_o = LookOptions { unified_reflect: true, window_sunlight: true, ..o };
        let f_on = ShaderFeatures::of(&on_o, false, false, false);
        assert!(f_on.unified_reflect && f_on.window_sunlight);
        let lim_none = ShaderFeatures::NONE.limit(&on_o);
        assert!(!lim_none.unified_reflect && !lim_none.window_sunlight);
        let lim_on = f_on.limit(&on_o);
        assert!(lim_on.unified_reflect && lim_on.window_sunlight);

        for aaa in [0, AAA_ALL] {
            let f = ShaderFeatures { aaa_buildings: aaa, rt_gi: true, rt_reflect: true, ..ShaderFeatures::ALL };
            with_shader_features(f, || {
                for (label, src) in sources() {
                    for marker in ["lk_refl_class", "lk_unified_env", "rm_ws_eval_point", "lk_win_f0", "w_skyline_reflect", "// sf:UNIFIED_REFLECT", "// sf:WINDOW_SUNLIGHT"] {
                        assert!(!src.contains(marker), "{label} holds {marker} with both switches off (aaa {aaa})");
                    }
                }
            });
        }
    }

    #[test]
    fn all_combinations_parse_and_validate_and_stay_out_of_props_and_far() {
        for (unified_reflect, window_sunlight) in [(true, false), (false, true), (true, true)] {
            for aaa in [0, AAA_ALL] {
                let f = ShaderFeatures { unified_reflect, window_sunlight, aaa_buildings: aaa, rt_gi: true, rt_reflect: true, ..ShaderFeatures::ALL };
                with_shader_features(f, || {
                    for (label, src) in sources() {
                        let what = format!("{label} (ur {unified_reflect}, ws {window_sunlight}, aaa {aaa})");
                        validate(&what, &src);
                        assert!(!src.contains("// sf:UNIFIED_REFLECT") && !src.contains("// sf:WINDOW_SUNLIGHT"), "{what}: leftover sf marker");
                        let near_city = matches!(label, "city" | "city general" | "city street" | "city landmark" | "city blend");
                        assert_eq!(src.contains("fn lk_unified_env"), unified_reflect && near_city, "{what}: lk_unified_env");
                        assert_eq!(src.contains("fn rm_ws_eval_point"), window_sunlight && near_city, "{what}: rm_ws_eval_point");
                        assert_eq!(src.contains("fn w_skyline_reflect"), unified_reflect && label == "water", "{what}: w_skyline_reflect");
                        if label == "rt-reflect" {
                            assert!(src.contains("rt_eval_far_water("), "{what}: shore-masked rt water");
                        }
                        if matches!(label, "far" | "props" | "props base") {
                            assert!(!src.contains("fn lk_unified_env") && !src.contains("fn rm_ws_eval_point"), "{what}: leaked into far/props");
                        }
                    }
                    // Verify CITY_STREET and CITY_LANDMARK fold SF_WINDOW_SUNLIGHT to false while keeping SF_UNIFIED_REFLECT
                    if window_sunlight {
                        assert!(city_shader_source_class(CITY_GENERAL).contains("const SF_WINDOW_SUNLIGHT: bool = true;"));
                        assert!(city_shader_source_class(CITY_STREET).contains("const SF_WINDOW_SUNLIGHT: bool = false;"));
                        assert!(city_shader_source_class(CITY_LANDMARK).contains("const SF_WINDOW_SUNLIGHT: bool = false;"));
                    }
                });
            }
        }
    }
}

#[cfg(test)]
mod glass_rt_tests {
    //! (`--glass-rt`) Off-by-default contract, Naga validation across every pipeline variant
    //! (including fragment-stage `ray_query` on `city_shader_source_blend_rt`), and folding out
    //! of `prop-*`, `agent-*`, `far`, and `CITY_STREET` shaders for Metal compiler headroom.
    use super::*;
    use wgpu::naga;

    fn validate(label: &str, src: &str) {
        let m = naga::front::wgsl::parse_str(src).unwrap_or_else(|e| panic!("{label}: {}", e.emit_to_string(src)));
        naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
            .validate(&m)
            .unwrap_or_else(|e| panic!("{label}: {}", e.emit_to_string(src)));
    }

    #[test]
    fn off_by_default_and_expands_reflection_dependencies_without_rt_gi() {
        let o = LookOptions::default();
        assert!(!o.glass_rt);
        assert!(!ShaderFeatures::ALL.glass_rt);
        assert!(!ShaderFeatures::NONE.glass_rt);

        let on_o = LookOptions { glass_rt: true, ..o };
        let f_on = ShaderFeatures::of(&on_o, false, false, false);
        assert!(f_on.glass_rt);
        assert!(f_on.rt_reflect);
        assert!(!f_on.rt_refine, "rt_refine stays opt-in unless set on LookOptions");
        assert!(f_on.unified_reflect);
        assert!(f_on.window_sunlight);
        assert!(!f_on.rt_gi, "--glass-rt must not force rt_gi");

        let on_ref = LookOptions { glass_rt: true, rt_refine: true, ..o };
        assert!(ShaderFeatures::of(&on_ref, false, false, false).rt_refine);

        assert!(!ShaderFeatures::NONE.limit(&on_o).glass_rt);
        assert!(f_on.limit(&on_o).glass_rt);
    }

    #[test]
    fn glass_rt_variants_validate_and_fold_out_of_props_agents_far_and_streets() {
        for aaa in [0, AAA_ALL] {
            for (rt_refine, interior_pbr) in [(false, false), (true, false), (true, true)] {
                let f = ShaderFeatures {
                    glass_rt: true,
                    rt_reflect: true,
                    rt_refine,
                    unified_reflect: true,
                    window_sunlight: true,
                    aaa_buildings: aaa,
                    supermarket: interior_pbr,
                    interior_pbr,
                    ..ShaderFeatures::ALL
                };
                with_shader_features(f, || {
                    let blend_rt = city_shader_source_blend_rt(&crate::rt_scene::blend_trace_wgsl(2));
                    assert!(blend_rt.starts_with("enable wgpu_ray_query;\n"));
                    assert!(blend_rt.contains("@group(2) @binding(1) var rt_acc: acceleration_structure;"));
                    assert!(blend_rt.contains("const SF_GLASS_RT: bool = true;"));

                    let cases = [
                        ("city", city_shader_source()),
                        ("city general", city_shader_source_class(CITY_GENERAL)),
                        ("city street", city_shader_source_class(CITY_STREET)),
                        ("city landmark", city_shader_source_class(CITY_LANDMARK)),
                        ("city blend", city_shader_source_blend()),
                        ("city blend rt", blend_rt),
                        ("far", city_shader_source_far()),
                        ("props", props_city_source(city_shader_source_variant_probes(crate::ambient::ShaderLevels::Plane, ShadowLevels::Near, false))),
                        ("props base", props_city_base_source()),
                        ("agents", city_shader_source_variant_probes(crate::ambient::ShaderLevels::Plane, ShadowLevels::Near, false)),
                        ("rt-reflect", crate::rt_reflect::shader_source()),
                        ("rt-composite", crate::rt_composite::shader_source()),
                    ];
                    for (label, src) in &cases {
                        let what = format!("{label} (aaa={aaa}, refine={rt_refine}, ipbr={interior_pbr})");
                        validate(&what, src);
                        assert!(!src.contains("// sf:GLASS_RT"), "{what}: leftover sf:GLASS_RT marker");
                    }

                    // Building glass pipelines keep SF_GLASS_RT active.
                    assert!(cases[0].1.contains("const SF_GLASS_RT: bool = true;"));
                    assert!(cases[1].1.contains("const SF_GLASS_RT: bool = true;"));
                    assert!(cases[3].1.contains("const SF_GLASS_RT: bool = true;"));
                    assert!(cases[4].1.contains("const SF_GLASS_RT: bool = true;"));

                    // Streets, far, props, and agents fold SF_GLASS_RT to false and never enable ray_query.
                    for idx in [2usize, 6, 7, 8, 9] {
                        let (label, src) = &cases[idx];
                        assert!(src.contains("const SF_GLASS_RT: bool = false;"), "{label} must fold SF_GLASS_RT = false");
                        assert!(!src.contains("wgpu_ray_query"), "{label} must never pull wgpu_ray_query");
                    }
                });
            }
        }
    }
}

#[cfg(test)]
mod hybrid_rooms_tests {
    //! (`--hybrid-rooms`) Off-by-default contract, Naga validation across every pipeline variant
    //! (alone and combined with `--glass-rt` + `AAA_ALL`), and folding/stripping out of
    //! `prop-*`, `agent-*`, `far`, `water`, `CITY_STREET`, and `CITY_LANDMARK` for Metal safety.
    use super::*;
    use wgpu::naga;

    fn validate(label: &str, src: &str) {
        let m = naga::front::wgsl::parse_str(src).unwrap_or_else(|e| panic!("{label}: {}", e.emit_to_string(src)));
        naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
            .validate(&m)
            .unwrap_or_else(|e| panic!("{label}: {}", e.emit_to_string(src)));
    }

    fn water_source() -> String {
        format!(
            "{}\n{}\n{}\n{}\n{}\n{}\n{}\n{}\n{}",
            crate::water::common_source(false, crate::water::ShaderBits { features: 0, parts: 0, debug: 0.0, optics: false }),
            look_common_source(),
            &crate::far_sun_shade::light_core(crate::wgsl!("sky_light_core.wgsl")),
            LOOK_EXT_WGSL,
            sf_select(crate::wgsl!("water.wgsl")),
            crate::wgsl!("water_surf.wgsl"),
            crate::wgsl!("water_spray.wgsl"),
            crate::far_shadow::WGSL,
            crate::probe_grid::wgsl(true),
        )
    }

    #[test]
    fn off_by_default_and_compiled_out_completely() {
        let o = LookOptions::default();
        assert!(!o.hybrid_rooms);
        assert!(!ShaderFeatures::ALL.hybrid_rooms);
        assert!(!ShaderFeatures::NONE.hybrid_rooms);

        let on_o = LookOptions { hybrid_rooms: true, ..o };
        let f_on = ShaderFeatures::of(&on_o, false, false, false);
        assert!(f_on.hybrid_rooms);
        assert!(f_on.window_sunlight, "--hybrid-rooms enables live window sunlight projection");
        assert!(!f_on.glass_rt, "--hybrid-rooms alone must not force --glass-rt");
        assert!(!ShaderFeatures::NONE.limit(&on_o).hybrid_rooms);
        assert!(f_on.limit(&on_o).hybrid_rooms);

        for aaa in [0, AAA_ALL] {
            let f = ShaderFeatures { aaa_buildings: aaa, ..ShaderFeatures::ALL };
            with_shader_features(f, || {
                for (label, src) in [
                    ("city", city_shader_source()),
                    ("city general", city_shader_source_class(CITY_GENERAL)),
                    ("city street", city_shader_source_class(CITY_STREET)),
                    ("city landmark", city_shader_source_class(CITY_LANDMARK)),
                    ("city blend", city_shader_source_blend()),
                    ("far", city_shader_source_far()),
                    ("props", props_city_source(city_shader_source_variant_probes(crate::ambient::ShaderLevels::Plane, ShadowLevels::Near, false))),
                    ("props base", props_city_base_source()),
                    ("agents", city_shader_source_variant_probes(crate::ambient::ShaderLevels::Plane, ShadowLevels::Near, false)),
                    ("water", water_source()),
                ] {
                    for marker in ["rm_atlas_nrd", "fn rm_hybrid_room", "fn rm_hybrid_shop_pane", "// sf:HYBRID_ROOMS"] {
                        assert!(!src.contains(marker), "{label} holds {marker} with --no-hybrid-rooms (aaa={aaa})");
                    }
                    assert!(src.contains("const SF_HYBRID_ROOMS: bool = false;"), "{label} must emit SF_HYBRID_ROOMS = false");
                }
            });
        }
    }

    #[test]
    fn hybrid_rooms_and_glass_rt_combos_validate_and_fold_safely() {
        for (glass_rt, aaa) in [(false, 0u32), (false, AAA_ALL), (true, 0u32), (true, AAA_ALL)] {
            let f = ShaderFeatures {
                hybrid_rooms: true,
                window_sunlight: true,
                glass_rt,
                rt_reflect: glass_rt,
                unified_reflect: glass_rt,
                aaa_buildings: aaa,
                ..ShaderFeatures::ALL
            };
            with_shader_features(f, || {
                let mut cases: Vec<(&'static str, String)> = vec![
                    ("city", city_shader_source()),
                    ("city general", city_shader_source_class(CITY_GENERAL)),
                    ("city street", city_shader_source_class(CITY_STREET)),
                    ("city landmark", city_shader_source_class(CITY_LANDMARK)),
                    ("city blend", city_shader_source_blend()),
                    ("far", city_shader_source_far()),
                    ("props", props_city_source(city_shader_source_variant_probes(crate::ambient::ShaderLevels::Plane, ShadowLevels::Near, false))),
                    ("props base", props_city_base_source()),
                    ("agents", city_shader_source_variant_probes(crate::ambient::ShaderLevels::Plane, ShadowLevels::Near, false)),
                    ("water", water_source()),
                ];
                if glass_rt {
                    cases.push(("city blend rt", city_shader_source_blend_rt(&crate::rt_scene::blend_trace_wgsl(2))));
                }
                for (label, src) in &cases {
                    let what = format!("{label} (glass_rt={glass_rt}, aaa={aaa})");
                    validate(&what, src);
                    assert!(!src.contains("// sf:HYBRID_ROOMS"), "{what}: leftover sf:HYBRID_ROOMS marker");
                }
                // City, CITY_GENERAL, blend, and blend-rt keep SF_HYBRID_ROOMS + rm_atlas_nrd + rm_hybrid_room.
                for (label, src) in &cases {
                    if matches!(*label, "city" | "city general" | "city blend" | "city blend rt") {
                        assert!(src.contains("const SF_HYBRID_ROOMS: bool = true;"), "{label} must keep SF_HYBRID_ROOMS = true");
                        assert!(src.contains("@group(0) @binding(37) var rm_atlas_nrd"), "{label} must bind rm_atlas_nrd");
                        assert!(src.contains("fn rm_hybrid_room("), "{label} must include rm_hybrid_room");
                    }
                    if matches!(*label, "city street" | "city landmark" | "far" | "props" | "props base" | "agents") {
                        assert!(src.contains("const SF_HYBRID_ROOMS: bool = false;"), "{label} must fold SF_HYBRID_ROOMS = false");
                    }
                    if matches!(*label, "far" | "props" | "props base" | "agents" | "water") {
                        assert!(!src.contains("rm_atlas_nrd") && !src.contains("fn rm_hybrid_room("), "{label} must strip HYBRID_ROOMS blocks");
                    }
                }
            });
        }
    }
}

#[cfg(test)]
mod rt_shadows_tests {
    //! (`--rt-shadows`) Off-by-default contract, Naga validation across every pipeline variant
    //! (standalone and combined with `--rt-gi`, `--rt-reflect`, `--glass-rt`, `AAA_ALL`), and
    //! stripping/folding out of `far`, `props`, `agents`, and `blend` for Metal safety.
    use super::*;
    use wgpu::naga;

    fn validate(label: &str, src: &str) {
        let m = naga::front::wgsl::parse_str(src).unwrap_or_else(|e| panic!("{label}: {}", e.emit_to_string(src)));
        naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
            .validate(&m)
            .unwrap_or_else(|e| panic!("{label}: {}", e.emit_to_string(src)));
    }

    #[test]
    fn off_by_default_and_compiled_out_completely() {
        let o = LookOptions::default();
        assert!(!o.rt_shadows);
        assert!(!ShaderFeatures::ALL.rt_shadows);
        assert!(!ShaderFeatures::NONE.rt_shadows);

        let on_o = LookOptions { rt_shadows: true, ..o };
        let f_on = ShaderFeatures::of(&on_o, false, false, false);
        assert!(f_on.rt_shadows);
        assert!(!f_on.rt_gi && !f_on.rt_reflect && !f_on.glass_rt, "--rt-shadows alone must not force other RT passes");
        assert!(!ShaderFeatures::NONE.limit(&on_o).rt_shadows);
        assert!(f_on.limit(&on_o).rt_shadows);

        for (rt_gi, rt_reflect, aaa) in [(false, false, 0u32), (false, false, AAA_ALL), (true, true, AAA_ALL)] {
            let f = ShaderFeatures { rt_gi, rt_reflect, aaa_buildings: aaa, ..ShaderFeatures::ALL };
            with_shader_features(f, || {
                for (label, src) in [
                    ("city", city_shader_source()),
                    ("city general", city_shader_source_class(CITY_GENERAL)),
                    ("city street", city_shader_source_class(CITY_STREET)),
                    ("city landmark", city_shader_source_class(CITY_LANDMARK)),
                    ("city blend", city_shader_source_blend()),
                    ("far", city_shader_source_far()),
                    ("props", props_city_source(city_shader_source_variant_probes(crate::ambient::ShaderLevels::Plane, ShadowLevels::Near, false))),
                    ("props base", props_city_base_source()),
                    ("agents", city_shader_source_variant_probes(crate::ambient::ShaderLevels::Plane, ShadowLevels::Near, false)),
                ] {
                    validate(label, &src);
                    assert!(!src.contains("lk_rt_k") && !src.contains("// sf:RT_SHADOWS"), "{label} leaked RT_SHADOWS when off");
                    assert!(src.contains("const SF_RT_SHADOWS: bool = false;"), "{label} must emit SF_RT_SHADOWS = false");
                }
            });
        }
    }

    #[test]
    fn virtual_shadow_page_first_defers_to_clipmap_receivers() {
        use crate::wgsl_cpu::{Shader, V};
        use wgpu::naga;
        let features = ShaderFeatures { virtual_shadow_maps: true, ..ShaderFeatures::NONE };
        for class in [CITY_GENERAL, CITY_STREET, CITY_LANDMARK, CITY_SPECIAL, CITY_GLASS] {
            let old = crate::sun_rule::CLIP_SCOPED.replace(Some(true));
            let [base, trial] = with_shader_features(features, || {
                [false, true].map(|first| city_class_receiver(class, true, false, first))
            });
            crate::sun_rule::CLIP_SCOPED.set(old);
            assert!(trial == base, "two-level experiment overrode clipmap for city class {class}");

            // A live clipmap must reach the page, and a missing page must still use C0.
            let module = naga::front::wgsl::parse_str(&trial).unwrap_or_else(|e| panic!("{}", e.emit_to_string(&trial)));
            naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
                .validate(&module).unwrap_or_else(|e| panic!("{}", e.emit_to_string(&trial)));
            let mut shader = Shader::new(module);
            shader.stub("lk_cascade", V::F(0.75));
            let V::Ptr(look, _) = shader.global("look") else { unreachable!() };
            for (field, row) in [
                ("key_dir", [0., 1., 0., 1.]),
                ("cam_fwd", [1., 0., 0., 0.]),
                ("cascade_split", [12., 20., 40., 35.]),
                ("ao_params", [0., 1. / 512., 0., 0.]),
            ] {
                shader.store(&V::Ptr(look, vec![shader.member("Look", field)]), V::vec(&row));
            }
            shader.store(&V::Ptr(look, vec![shader.member("Look", "lx"), 59, 0]), V::F(520.));
            for (page, expected) in [(0.25, 0.25), (-1., 0.75)] {
                shader.stub("lk_virtual_page", V::F(page));
                let args = vec![V::vec(&[4., 0., 0.]), V::vec(&[0., 1., 0.])];
                assert_eq!(shader.call("lk_shadow", args).unwrap().f(), expected, "class {class} page {page}");
            }
        }
    }

    #[test]
    fn virtual_shadow_page_first_city_receivers_validate() {
        use crate::pbr_pipeline as p;
        let mask = p::PLAY_DEFAULT_MASK | p::BIT_VIRTUAL_TEXTURES | p::BIT_MATERIAL_PARALLAX;
        with_shader_features(ShaderFeatures::NONE, || {
            let baseline = city_class_receiver(CITY_GENERAL, false, false, false);
            assert!(city_class_receiver(CITY_GENERAL, false, false, true) == baseline,
                "the experiment must be inert without virtual pages");
        });
        for (rt, pbr) in [(false, 0), (true, mask)] {
            p::with_mask(pbr, || {
                let features = ShaderFeatures {
                    virtual_shadow_maps: true,
                    rt_gi: rt,
                    rt_reflect: rt,
                    rt_shadows: false,
                    ..ShaderFeatures::ALL
                };
                with_shader_features(features, || {
                    for class in [CITY_GENERAL, CITY_STREET, CITY_LANDMARK, CITY_SPECIAL, CITY_GLASS] {
                        let legacy = city_class_receiver(class, true, false, false);
                        let trial = city_class_receiver(class, true, false, true);
                        assert!(legacy != trial, "missing virtual page receiver specialization for class {class}");
                        for src in [&legacy, &trial] {
                            validate("city virtual shadow receiver", src);
                        }
                    }
                });
            });
        }
    }

    #[test]
    fn rt_shadows_combos_validate_and_fold_out_of_far_props_agents_and_blend() {
        for (rt_gi, rt_reflect, glass_rt, aaa) in [
            (false, false, false, 0u32),
            (false, false, false, AAA_ALL),
            (false, true, true, AAA_ALL),
            (true, true, false, 0u32),
            (true, true, true, AAA_ALL),
        ] {
            let f = ShaderFeatures {
                rt_shadows: true,
                rt_gi,
                rt_reflect,
                glass_rt,
                unified_reflect: glass_rt,
                window_sunlight: glass_rt,
                aaa_buildings: aaa,
                ..ShaderFeatures::ALL
            };
            with_shader_features(f, || {
                let mut cases: Vec<(&'static str, String)> = vec![
                    ("city", city_shader_source()),
                    ("city general", city_shader_source_class(CITY_GENERAL)),
                    ("city street", city_shader_source_class(CITY_STREET)),
                    ("city landmark", city_shader_source_class(CITY_LANDMARK)),
                    ("city blend", city_shader_source_blend()),
                    ("far", city_shader_source_far()),
                    ("props", props_city_source(city_shader_source_variant_probes(crate::ambient::ShaderLevels::Plane, ShadowLevels::Near, false))),
                    ("props base", props_city_base_source()),
                    ("agents", city_shader_source_variant_probes(crate::ambient::ShaderLevels::Plane, ShadowLevels::Near, false)),
                    ("rt-shadow", crate::rt_shadow::shader_source()),
                    ("rt-composite", crate::rt_composite::shader_source()),
                ];
                if glass_rt {
                    cases.push(("city blend rt", city_shader_source_blend_rt(&crate::rt_scene::blend_trace_wgsl(2))));
                }
                if rt_reflect {
                    cases.push(("rt-reflect", crate::rt_reflect::shader_source()));
                }
                if rt_gi {
                    cases.push(("rt-gi", crate::rt_gi::shader_source()));
                }
                for (label, src) in &cases {
                    let what = format!("{label} (gi={rt_gi}, refl={rt_reflect}, glass={glass_rt}, aaa={aaa})");
                    validate(&what, src);
                    assert!(!src.contains("// sf:RT_SHADOWS"), "{what}: leftover sf:RT_SHADOWS marker");
                }
                for (label, src) in &cases {
                    if matches!(*label, "city" | "city general" | "city street" | "city landmark") {
                        assert!(src.contains("const SF_RT_SHADOWS: bool = true;"), "{label} must keep SF_RT_SHADOWS = true");
                        assert!(src.contains("var lk_rt_k =") && src.contains("rtg_k = lk_rt_k;"), "{label} must write lk_rt_k -> rtg_k");
                        assert!(src.contains("out.k = rtg_k;"), "{label} must export GSlot::K in fs_rtg");
                    }
                    if matches!(*label, "far" | "props" | "props base" | "agents") {
                        assert!(src.contains("const SF_RT_SHADOWS: bool = false;"), "{label} must fold SF_RT_SHADOWS = false");
                        assert!(!src.contains("lk_rt_k"), "{label} must strip RT_SHADOWS blocks");
                    }
                    if matches!(*label, "city blend" | "city blend rt") {
                        assert!(src.contains("const SF_RT_SHADOWS: bool = false;"), "{label} must fold SF_RT_SHADOWS = false");
                    }
                }
            });
        }
    }

    /// Read-backs in step with the cascades' rotation (one frame in four, at any phase) find
    /// every cascade's count; with every word cleared they find one cascade's 0 for ever.
    #[test]
    fn a_read_back_in_step_with_the_cascades_finds_every_count() {
        const TRUE: [u32; CASCADES] = [300, 4583, 4778];
        let sampled = |phase: usize, rests: bool| {
            let mut words = [0u32; SHADOW_COUNTER_WORDS];
            let mut least = [u32::MAX; CASCADES];
            for frame in 0..32 {
                let mask = refresh_mask(frame == 0, false, false, true, frame, None);
                if rests {
                    for (offset, size) in cleared_shadow_counters(mask) {
                        words[offset as usize / 4..(offset + size) as usize / 4].fill(0);
                    }
                } else {
                    words.fill(0);
                }
                assert!(words[CASCADES..].iter().all(|w| *w == 0), "the triangles and the guards start at 0");
                for c in (0..CASCADES).filter(|c| mask & (1 << c) != 0) {
                    assert_eq!(words[c], 0, "a list the cull fills starts at 0");
                    words[c] = TRUE[c];
                    words[CASCADES + c] = 7;
                }
                if frame % 4 == phase {
                    least = std::array::from_fn(|c| least[c].min(words[c]));
                }
            }
            least
        };
        for phase in 0..4 {
            assert_eq!(sampled(phase, true), TRUE, "phase {phase}");
            assert!(sampled(phase, false)[1..].contains(&0), "phase {phase}: the fault this repairs");
        }
    }

    #[test]
    fn stable_car_shadows_refreshes_c0_every_frame_and_preserves_staggered_schedule() {
        assert!(LookOptions::default().stable_car_shadows);
        assert_eq!(REFRESH_SCHEDULE, [0, 1, 0, 2]);
        assert_eq!(REFRESH_MASKS_STABLE, [0b001, 0b011, 0b001, 0b101]);
        for m in REFRESH_MASKS_STABLE {
            assert_ne!(m & 0b001, 0, "cascade 0 must refresh every frame");
            assert_ne!(m, 0b111, "rotation must advance every steady-state frame");
        }
        assert_eq!(REFRESH_MASKS_STABLE.iter().filter(|&&m| m & 0b010 != 0).count(), 1, "cascade 1 refreshes once per 4 frames");
        assert_eq!(REFRESH_MASKS_STABLE.iter().filter(|&&m| m & 0b100 != 0).count(), 1, "cascade 2 refreshes once per 4 frames");
    }

    #[test]
    fn the_refresh_mask_is_the_rotation_unless_one_cascade_is_forced() {
        let all = (1u32 << CASCADES) - 1;
        // without `--one-cascade`: the refresh as `update` chose it before the switch
        let before = |force_all: bool, jumped: bool, turned: bool, stable: bool, rotation: usize| {
            if force_all || jumped || turned {
                all
            } else if stable {
                REFRESH_MASKS_STABLE[rotation % REFRESH_MASKS_STABLE.len()]
            } else {
                1u32 << REFRESH_SCHEDULE[rotation % REFRESH_SCHEDULE.len()]
            }
        };
        for bits in 0..16u32 {
            let [f, j, t, s] = [0, 1, 2, 3].map(|k| bits & (1 << k) != 0);
            for rotation in 0..9 {
                assert_eq!(refresh_mask(f, j, t, s, rotation, None), before(f, j, t, s, rotation), "force_all {f} jumped {j} turned {t} stable {s} rotation {rotation}");
                for c in 0..CASCADES {
                    let want = if f { all } else { 1 << c };
                    assert_eq!(refresh_mask(f, j, t, s, rotation, Some(c)), want, "cascade {c}: alone, after every cascade once");
                }
                assert_eq!(refresh_mask(f, j, t, s, rotation, Some(CASCADES)), before(f, j, t, s, rotation), "no such cascade: as before");
            }
        }
        assert_eq!(one_cascade(), None, "off unless the bench sets it");
    }

    #[test]
    fn source_lighting_preserves_open_sky_and_the_key() {
        assert!(!ShaderFeatures::of(&LookOptions::default(), false, false, false).source_lighting);
        for hour in [0.0, 6.5, 13., 20.5] {
            let mut f = LookFrame::new(hour);
            let base = f;
            source_light_frame(&mut f, false);
            assert_eq!(f.key, base.key);
            assert_eq!(f.key_dir, base.key_dir);
            assert_eq!(f.exposure, base.exposure);
            assert_eq!(f.shadow_strength, base.shadow_strength);
            assert_eq!(f.rim, [0.; 3]);
            for i in 0..3 {
                assert_eq!(f.hemi_sky[i], base.hemi_sky[i] + base.rim[i] * base.rim_dir[1].max(0.));
            }
            let sky = f.hemi_sky;
            source_light_frame(&mut f, false);
            assert_eq!(f.hemi_sky, sky);
            let mut no_fill = base;
            source_light_frame(&mut no_fill, true);
            assert_eq!(no_fill.hemi_sky, base.hemi_sky);
            assert_eq!(no_fill.rim, [0.; 3]);
        }
    }

    #[test]
    fn mapped_model_probe_specializations_validate() {
        use crate::authored::{F_GLASS, F_STREET, F_TEXTURED};
        use crate::brdf::PbrFeatures;
        let landmark = crate::landmarks::surface_flags(15);
        for mut features in [ShaderFeatures::NONE, ShaderFeatures::ALL] {
            features.pbr = PbrFeatures(PbrFeatures::GLTF | PbrFeatures::MAPS);
            with_shader_features(features, || {
                let full = city_shader_source_probe();
                assert_eq!(city_material_probe(None), full);
                assert_eq!(city_material_probe(Some(u32::MAX)), full);
                for flags in [0, F_STREET, F_TEXTURED, F_GLASS, landmark] {
                    let m = crate::authored::GpuMaterial { flags, ..crate::authored::GpuMaterial::vertex_colour() };
                    validate("mapped reflection probe", &city_material_probe(Some(flags)));
                    validate("quiet reflection probe", &crate::quiet_probe_faces::source(city_material_probe(Some(flags))));
                    validate("mapped opaque draw", &city_material_source(&[m], 0, false));
                }
            });
        }
    }

    #[test]
    fn bore_probe_specializations_validate() {
        for bore_probe in [false, true] {
            with_shader_features(ShaderFeatures { bore_probe, ..ShaderFeatures::ALL }, || {
                for src in [city_shader_source(), city_shader_source_class(CITY_STREET)] {
                    assert_eq!(src.contains("let bore_clustered ="), bore_probe);
                    validate("tunnel source diagnostics", &src);
                }
            });
        }
    }

    #[test]
    fn gi_visibility_specializations_validate() {
        assert!(!ShaderFeatures::of(&LookOptions::default(), false, false, false).gi_visibility);
        for gi_visibility in [false, true] {
            let f = ShaderFeatures { gi_visibility, screen_gi: true, ..ShaderFeatures::ALL };
            with_shader_features(f, || {
                for (name, src) in [
                    ("history", ao_shader_source()),
                    ("city", city_shader_source()),
                    ("street", city_shader_source_class(CITY_STREET)),
                    ("props", crate::props::prop_draw_source()),
                ] {
                    assert_eq!(src.contains("fn gi_visible_bilinear("), gi_visibility, "{name}");
                    assert_eq!(src.contains("gi_visible_bilinear(uv,"), gi_visibility, "{name}");
                    validate(name, &src);
                }
            });
        }
    }

    #[test]
    fn neutral_sun_key_specializes_only_near_city() {
        let baseline = LookOptions::default();
        assert!(!ShaderFeatures::of(&baseline, false, false, false).neutral_sun_key);
        let mut requested = LookOptions {
            look: eo_look::cinematic::LookProfile::Cinematic,
            cinematic_shaders: true,
            neutral_sun_key: true,
            ..baseline
        };
        requested.sky.phys_sky = true;
        requested.sky.weather_fx = true;
        assert!(ShaderFeatures::of(&requested, false, false, false).neutral_sun_key);
        requested.sky.phys_sky = false;
        assert!(!ShaderFeatures::of(&requested, false, false, false).neutral_sun_key);
        requested.sky.phys_sky = true;
        requested.sky.weather_fx = false;
        assert!(!ShaderFeatures::of(&requested, false, false, false).neutral_sun_key);
        requested.sky.weather_fx = true;
        requested.cinematic_shaders = false;
        assert!(!ShaderFeatures::of(&requested, false, false, false).neutral_sun_key);
        for neutral_sun_key in [false, true] {
            let f = ShaderFeatures {
                neutral_sun_key,
                phys_sky: true,
                weather_fx: true,
                cinematic_shaders: true,
                ..ShaderFeatures::ALL
            };
            with_shader_features(f, || {
                for (name, src, near) in [
                    ("city", city_shader_source(), true),
                    ("street", city_shader_source_class(CITY_STREET), true),
                    ("props", crate::props::prop_draw_source(), false),
                    ("agents", crate::agents::agents_city_source(), false),
                    ("far", city_shader_source_far(), false),
                ] {
                    assert_eq!(src.contains("let neutral_sun_share"), neutral_sun_key && near, "{name}");
                    validate(name, &src);
                }
            });
        }
    }

    #[test]
    fn daylight_visibility_specializations_validate() {
        let baseline = ShaderFeatures::of(&LookOptions::default(), false, false, false);
        assert!(!baseline.visible_bounce && !baseline.stable_shadows && !baseline.daylight_highlights && !baseline.source_lighting);
        for (visible_bounce, stable_shadows, enclosed_light, source_lighting) in [
            (true, false, false, false), (false, true, false, false), (true, true, true, false),
            (false, false, false, true), (true, true, true, true),
        ] {
            let f = ShaderFeatures {
                source_lighting,
                visible_bounce,
                stable_shadows,
                enclosed_light,
                interior_volumes: true,
                ..ShaderFeatures::ALL
            };
            with_shader_features(f, || {
                for (name, src) in [
                    ("daylight city", city_shader_source()),
                    ("daylight street", city_shader_source_class(CITY_STREET)),
                    ("daylight props base", props_city_base_source()),
                    ("daylight props", crate::props::prop_draw_source()),
                    ("daylight distant", city_shader_source_far()),
                ] {
                    validate(name, &src);
                }
            });
        }
    }

    #[test]
    fn enclosed_light_validates_outdoor_and_interior_shaders() {
        assert!(!ShaderFeatures::of(&LookOptions::default(), false, false, false).enclosed_light);
        for interior_volumes in [false, true] {
            let f = ShaderFeatures {
                enclosed_light: true,
                interior_volumes,
                station: false,
                supermarket: false,
                surface_lighting: interior_volumes,
                ..ShaderFeatures::ALL
            };
            with_shader_features(f, || {
                let city = city_shader_source();
                assert!(!city.contains("iv_base = select(max(lk_luma(irr)"));
                assert_eq!(city.contains("let iv_reflection_base = (iv_base"), interior_volumes);
                for (label, src) in [
                    ("outdoor", city),
                    ("glass", city_shader_source_blend()),
                    ("landmark", city_shader_source_class(CITY_LANDMARK)),
                    ("street", city_shader_source_class(CITY_STREET)),
                    ("far", city_shader_source_far()),
                    ("props", props_city_base_source()),
                ] {
                    validate(label, &src);
                }
            });
        }
    }

    #[test]
    fn surface_lighting_follows_physical_materials_and_survives_traced_gi() {
        let defaults = LookOptions::default();
        let on = ShaderFeatures::of(&defaults, false, false, false);
        assert!(on.physical_materials && on.surface_lighting && on.stable_reflections && on.brushed_metal);
        let legacy = LookOptions { physical_materials: false, ..defaults };
        let off = ShaderFeatures::of(&legacy, false, false, false);
        assert!(!off.physical_materials && !off.surface_lighting && !off.stable_reflections && !off.brushed_metal);
        let limited = ShaderFeatures::of(&off.limit(&defaults), false, false, false);
        assert!(!limited.physical_materials && !limited.surface_lighting && !limited.stable_reflections && !limited.brushed_metal);
        for surface_lighting in [false, true] {
            for rt in [false, true] {
                let f = ShaderFeatures {
                    surface_lighting,
                    rt_gi: rt,
                    rt_reflect: rt,
                    rt_shadows: rt,
                    photoreal: rt,
                    ..if rt { ShaderFeatures::ALL } else { ShaderFeatures::NONE }
                };
                with_shader_features(f, || {
                    let city = city_shader_source();
                    assert_eq!(city.contains("fn lk_metal_scatter("), surface_lighting);
                    assert_eq!(city.contains("indirect_response / LK_PI * s.ao"), surface_lighting && rt);
                    for (label, src) in [
                        ("city", city),
                        ("general", city_shader_source_class(CITY_GENERAL)),
                        ("street", city_shader_source_class(CITY_STREET)),
                        ("blend", city_shader_source_blend()),
                        ("far", city_shader_source_far()),
                        ("props", props_city_base_source()),
                        ("agents", city_shader_source_variant_probes(crate::ambient::ShaderLevels::Plane, ShadowLevels::Near, false)),
                    ] {
                        validate(label, &src);
                    }
                });
            }
        }
    }

    #[test]
    fn photoreal_guard_contract_and_shader_validation() {
        assert!(!LookOptions::default().photoreal, "photoreal must default off");
        assert!(!ShaderFeatures::NONE.photoreal && !ShaderFeatures::ALL.photoreal, "photoreal opt-in in NONE and ALL");
        assert!(!ShaderFeatures::of(&LookOptions::default(), false, false, false).photoreal);
        let on_o = LookOptions { photoreal: true, ..LookOptions::default() };
        let f_on = ShaderFeatures::of(&on_o, false, false, false);
        assert!(f_on.photoreal && f_on.limit(&on_o).photoreal);
        assert!(!ShaderFeatures::NONE.limit(&on_o).photoreal);

        let sample = "// sf:PHOTOREAL+\nA\n// sf:end\n// sf:PHOTOREAL-\nB\n// sf:end\n// sf:PHOTOREAL_CITY+\nC\n// sf:end\n";
        with_shader_features(ShaderFeatures::NONE, || {
            let s = sf_select(sample);
            assert!(!s.contains('A') && s.contains('B') && !s.contains('C'), "off: {s}");
        });
        let f_pr = ShaderFeatures { photoreal: true, ..ShaderFeatures::NONE };
        with_shader_features(f_pr, || {
            let full = sf_select_full(sample, true, true, true, true, false, WD_ALL, false, false);
            assert!(full.contains('A') && !full.contains('B') && full.contains('C'), "city on: {full}");
            let lean = sf_select_full(sample, false, false, true, false, false, 0, false, false);
            assert!(lean.contains('A') && !lean.contains('B') && !lean.contains('C'), "props/agents/far strip PHOTOREAL_CITY: {lean}");
        });

        for photoreal in [false, true] {
            let f = ShaderFeatures { photoreal, cinematic: true, camera: true, camera_bits: crate::cine_post::CAM_BITS_ALL, ..ShaderFeatures::NONE };
            with_shader_features(f, || {
                let want = format!("const SF_PHOTOREAL: bool = {photoreal};");
                for (label, src) in [
                    ("city", city_shader_source()),
                    ("far", city_shader_source_far()),
                    ("props base", props_city_base_source()),
                    ("ao", ao_shader_source()),
                    ("cine post", crate::cine_post::shader_source()),
                    ("cine camera", crate::cine_post::camera_compute_source()),
                ] {
                    assert!(src.contains(&want), "{label} missing `{want}`");
                    validate(label, &src);
                }
            });
        }
    }

    #[test]
    fn motion_vectors_guard_contract_and_shader_validation() {
        assert!(!crate::sky::SkyOptions::default().motion_vectors, "motion_vectors must default off");
        assert!(!crate::sky::SkyOptions::off().motion_vectors, "motion_vectors must be off in SkyOptions::off");
        assert!(!ShaderFeatures::NONE.motion_vectors && !ShaderFeatures::ALL.motion_vectors, "motion_vectors opt-in in NONE and ALL");
        assert!(!ShaderFeatures::of(&LookOptions::default(), false, false, false).motion_vectors);
        assert_eq!(P5_BIT_MOTION_VECTORS, 1 << 7);
        assert_eq!(P5_BIT_VEL_DEBUG, 1 << 8);
        assert_eq!(
            (P5_BIT_TAA_POLISH | P5_BIT_TAAU | P5_BIT_RCAS | P5_BIT_AUTO_EXP_V2 | P5_BIT_DOF | P5_BIT_MOTION_BLUR | P5_BIT_BLOOM_KARIS)
                & (P5_BIT_MOTION_VECTORS | P5_BIT_VEL_DEBUG),
            0,
            "P5 motion-vector bits must not collide with existing Pillar 5 bits"
        );

        let mut on_o = LookOptions::default();
        on_o.sky.motion_vectors = true;
        let f_on = ShaderFeatures::of(&on_o, false, false, false);
        assert!(f_on.motion_vectors && f_on.limit(&on_o).sky.motion_vectors);
        assert!(!ShaderFeatures::NONE.limit(&on_o).sky.motion_vectors);

        let sample = "// sf:MOTION_VECTORS+\nMV_ON\n// sf:MOTION_VECTORS-\nMV_OFF\n// sf:end\n";
        with_shader_features(ShaderFeatures::NONE, || {
            let s = sf_select(sample);
            assert!(!s.contains("MV_ON") && s.contains("MV_OFF"), "off: {s}");
        });
        let f_mv = ShaderFeatures { motion_vectors: true, ..ShaderFeatures::NONE };
        with_shader_features(f_mv, || {
            let full = sf_select_full(sample, true, true, true, true, false, WD_ALL, false, false);
            assert!(full.contains("MV_ON") && !full.contains("MV_OFF"), "on: {full}");
            let lean = sf_select_full(sample, false, false, true, false, false, 0, false, false);
            assert!(!lean.contains("MV_ON") && lean.contains("MV_OFF"), "props/agents/far strip MOTION_VECTORS: {lean}");
            for (label, src) in [
                ("props base", props_city_base_source()),
                ("agents", city_shader_source_variant_probes(crate::ambient::ShaderLevels::Plane, ShadowLevels::Near, false)),
                ("far", city_shader_source_far()),
            ] {
                assert!(src.contains("const SF_MOTION_VECTORS: bool = false;"), "{label} must fold SF_MOTION_VECTORS false");
            }
        });

        let validate_msl = |label: &str, src: &str| {
            let m = naga::front::wgsl::parse_str(src).unwrap_or_else(|e| panic!("{label}: {}", e.emit_to_string(src)));
            let info = naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
                .validate(&m)
                .unwrap_or_else(|e| panic!("{label}: {}", e.emit_to_string(src)));
            #[cfg(target_os = "macos")]
            {
                let mut opts = naga::back::msl::Options::default();
                opts.lang_version = (2, 3);
                let _ = naga::back::msl::write_string(&m, &info, &opts, &naga::back::msl::PipelineOptions::default())
                    .unwrap_or_else(|e| panic!("{label} MSL translation failed: {e:?}"));
            }
            #[cfg(not(target_os = "macos"))]
            let _ = info;
        };

        for taa_polish in [false, true] {
            for motion_vectors in [false, true] {
                let f = ShaderFeatures { taa_polish, motion_vectors, camera: true, glass_reproject: taa_polish, escalators: taa_polish, taau: taa_polish, ..ShaderFeatures::NONE };
                with_shader_features(f, || {
                    let common = look_common_source();
                    let resolve = crate::sky::resolve_source(&common);
                    assert_eq!(resolve.contains("fn rs_vel_debug("), motion_vectors, "resolve taa_polish={taa_polish} mv={motion_vectors}");
                    validate_msl(&format!("sky_resolve(taa_polish={taa_polish}, mv={motion_vectors})"), &resolve);

                    let fx = crate::sky::fx_source(&common);
                    assert_eq!(fx.contains("fn rain_vel_fs("), motion_vectors, "sky_fx mv={motion_vectors}");
                    validate_msl(&format!("sky_fx(mv={motion_vectors})"), &fx);
                });
            }
        }

        with_shader_features(ShaderFeatures { motion_vectors: true, ..ShaderFeatures::NONE }, || {
            let bits = crate::water::ShaderBits { features: crate::water::FEAT_ALL, parts: eo_water::switches::ALL, debug: 0.0, optics: false };
            let wcommon = crate::water::common_source(false, bits);
            let wvel = crate::water::velocity_source(&wcommon);
            assert!(wvel.contains("fn vs_vel(") && wvel.contains("fn fs_vel("));
            validate_msl("water_velocity", &wvel);
        });
    }
}

#[cfg(test)]
mod agent_interior_volume_tests {
    //! (Phase 2A) Unified `InteriorVolume` + clustered local-light shading for standard agents,
    //! remote multiplayer contact patches (`ag_contact`), and LOD0 hero characters
    //! (`people_hero_common.wgsl` + `people_strands`): validates Naga WGSL composition across
    //! `--interior-volumes`, `--no-interior-volumes`, station kill-switch parity, and heavy
    //! `--play` combos while keeping `props` and `far` stripped cleanly.
    use super::*;
    use wgpu::naga;

    fn validate(label: &str, src: &str) {
        let m = naga::front::wgsl::parse_str(src).unwrap_or_else(|e| panic!("{label}: {}", e.emit_to_string(src)));
        naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
            .validate(&m)
            .unwrap_or_else(|e| panic!("{label}: {}", e.emit_to_string(src)));
    }

    fn compose_agents(ambient: crate::ambient::ShaderLevels, shadows: ShadowLevels) -> String {
        format!(
            "{}\n{}\n{}\n{}\n{}\n{}\n{}",
            city_shader_source_variant_probes(ambient, shadows, false),
            "const SF_PEOPLE_SHADING: bool = true;\nconst SF_PEOPLE_BOUNCE: bool = true;\nconst SF_PEOPLE_LAMPS: bool = true;",
            crate::agents::car_wgsl(),
            crate::wgsl!("agents_types.wgsl"),
            crate::wgsl!("agents_common.wgsl"),
            sf_select(crate::wgsl!("agents_draw.wgsl")),
            sf_select(crate::wgsl!("sky_velocity.wgsl")),
        )
    }

    #[test]
    fn agents_and_heroes_compose_valid_interior_volume_shaders_and_preserve_kill_switch() {
        let cases = [
            ("default-off", ShaderFeatures::ALL, false),
            ("none-off", ShaderFeatures::NONE, false),
            // Kill-switch parity: `--subway --subway-art --no-interior-volumes` (`station=true, interior_volumes=false`).
            ("station-kill-switch", ShaderFeatures { station: true, interior_volumes: false, player_contact: true, ..ShaderFeatures::ALL }, false),
            ("medium-iv", ShaderFeatures { interior_volumes: true, player_contact: true, ..ShaderFeatures::NONE }, true),
            (
                "station-iv",
                ShaderFeatures {
                    interior_volumes: true,
                    station: true,
                    escalators: true,
                    landmark_access: true,
                    player_contact: true,
                    aaa_buildings: AAA_ALL,
                    ..ShaderFeatures::ALL
                },
                true,
            ),
            (
                "heavy-play-iv",
                ShaderFeatures {
                    interior_volumes: true,
                    station: true,
                    supermarket: true,
                    interior_pbr: true,
                    landmark_access: true,
                    player_contact: true,
                    car_materials: true,
                    car_reflections: true,
                    car_lamps: true,
                    car_finish: true,
                    car_signals: true,
                    structures: true,
                    tunnels: true,
                    cinematic: true,
                    aaa_buildings: AAA_ALL,
                    ..ShaderFeatures::ALL
                },
                true,
            ),
        ];

        for (name, f, expect_ag_iv) in cases {
            with_shader_features(f, || {
                // Mirror `agents_city_source`'s feature stripping (which clears `station`/`supermarket`/`interior_pbr`).
                let mut ag_f = f;
                ag_f.station = false;
                ag_f.supermarket = false;
                ag_f.interior_pbr = false;
                let ag_city = with_shader_features(ag_f, || city_shader_source_variant_probes(crate::ambient::ShaderLevels::Full, ShadowLevels::Full, false));
                let ag_full = format!(
                    "{ag_city}\nconst SF_PEOPLE_SHADING: bool = true;\nconst SF_PEOPLE_BOUNCE: bool = true;\nconst SF_PEOPLE_LAMPS: bool = true;\n{}\n{}\n{}\n{}\n{}",
                    crate::agents::car_wgsl(),
                    crate::wgsl!("agents_types.wgsl"),
                    crate::wgsl!("agents_common.wgsl"),
                    sf_select(crate::wgsl!("agents_draw.wgsl")),
                    sf_select(crate::wgsl!("sky_velocity.wgsl")),
                );
                validate(&format!("{name}/agent-opaque"), &ag_full);
                assert!(!ag_full.contains("// sf:"), "{name}/agent-opaque: leftover sf directive");
                assert_eq!(ag_full.contains("const SF_INTERIOR_VOLUMES: bool = true;"), expect_ag_iv, "{name}: SF_INTERIOR_VOLUMES");
                assert_eq!(ag_full.contains("fn iv_eval("), expect_ag_iv, "{name}: iv_eval");
                assert_eq!(ag_full.contains("let iv_pl = iv_eval(world);"), expect_ag_iv, "{name}: pl_person iv_eval");
                assert_eq!(ag_full.contains("let iv_c = iv_eval(in.world);"), expect_ag_iv, "{name}: ag_contact iv_eval");
                assert!(ag_full.contains("if (!ag_iv_active() && !TRUE_SOURCES && SF_LANDMARK_ACCESS && is_person_model)"), "{name}: Embarcadero AABB gated on !ag_iv_active()");
                assert!(ag_full.contains("mix(0.58, 1.0, smoothstep(0.0, 0.22, h_foot))"), "{name}: universal foot_ao");

                // Also validate Plane/Near agent variant (used under heavy car_finish + car_signals + tunnels).
                let ag_plane = compose_agents(crate::ambient::ShaderLevels::Plane, ShadowLevels::Near);
                validate(&format!("{name}/agent-plane-near"), &ag_plane);

                // Props and far layer must remain completely free of InteriorVolume code.
                let props = props_city_source(city_shader_source_variant_probes(crate::ambient::ShaderLevels::Plane, ShadowLevels::Near, false));
                validate(&format!("{name}/props"), &props);
                assert!(!props.contains("fn iv_eval"), "{name}/props must strip iv_eval");
                assert!(!props.contains("fn pg_box_parallax"), "{name}/props must strip pg_box_parallax");
                assert!(!props.contains("// iv:"), "{name}/props must strip internal iv markers");
                assert!(props.contains("const SF_INTERIOR_VOLUMES: bool = false;"), "{name}/props must fold SF_INTERIOR_VOLUMES false");

                // Hero shaders (skin, eye, hair, fur, strands) validate with and without InteriorVolumes.
                let hero_srcs = crate::people_hero::hero_shader_sources(crate::people_hero::HeroPeopleFeatures::ALL, false);
                for (hlabel, hsrc) in [
                    ("hero-skin", &hero_srcs.skin),
                    ("hero-eye", &hero_srcs.eye),
                    ("hero-hair", &hero_srcs.hair),
                    ("hero-fur", &hero_srcs.fur),
                ] {
                    validate(&format!("{name}/{hlabel}"), hsrc);
                    assert!(hsrc.contains("@group(1) @binding(25) var<storage, read> lx_interiors"), "{name}/{hlabel}: lx_interiors binding");
                    assert!(hsrc.contains("fn iv_eval("), "{name}/{hlabel}: iv_eval");
                    assert!(hsrc.contains("fn hero_pg_sample_interior("), "{name}/{hlabel}: hero_pg_sample_interior");
                    assert!(hsrc.contains("IV_DEPTH_HAZE"), "{name}/{hlabel}: IV_DEPTH_HAZE");
                    assert_eq!(hsrc.contains("const SF_INTERIOR_VOLUMES: bool = true;"), f.interior_volumes_active(), "{name}/{hlabel}: SF_INTERIOR_VOLUMES");
                }
                let strands = crate::people_strands::draw_shader_source(crate::people_hero::HeroPeopleFeatures::ALL, false);
                validate(&format!("{name}/hero-strands"), &strands);
                assert!(strands.contains("fn iv_eval("), "{name}/hero-strands: iv_eval");
            });
        }
    }

    #[test]
    fn metal_compiles_agents_and_heroes_with_interior_volumes() {
        use crate::{GpuContext, GpuOptions, Renderer, Targets};
        use crate::camera::Camera;
        use crate::interior_volumes::{IV_DEPTH_HAZE, IV_MICRO_AO, IV_PARALLAX_PROBE, IV_SEAL_SKY, IV_SEAL_SUN, IV_TUBE_SPEC, InteriorVolume};
        use crate::people_hero::{HeroPeopleFeatures, with_hero_features};
        use crate::scene::{GpuObject, ObjectKind, Vertex};

        let opts = GpuOptions::default();
        let Ok(ctx) = GpuContext::new(GpuContext::create_instance(&opts), None, opts) else {
            return;
        };

        let mut lib = eo_agents::library::Library::default();
        let mut atlas = eo_agents::people::Atlas { res: 4, ..Default::default() };
        for k in 0..3 {
            let px = match k {
                0 => [205u8, 152, 126, 255],
                1 => [128u8, 128, 255, 255],
                _ => [255u8, 128, 0, 255],
            };
            atlas.maps[k] = px.repeat(16);
        }
        lib.atlases.push(atlas);
        lib.meta.atlas_res = 4;
        lib.meta.clip_frames = [1, 1, 1, 1];
        lib.meta.clip_base = [0, 1, 2, 3];
        lib.materials.push(eo_agents::AgentMaterial {
            base: [0.2, 0.3, 0.7, 1.0],
            params: [0.25, 0.4, 1.0, 0.0],
            flags: eo_agents::M_PAINT,
            ..Default::default()
        });
        lib.materials.push(eo_agents::AgentMaterial {
            base: [0.78, 0.56, 0.46, 1.0],
            params: [0.50, 0.0, 1.0, 0.0],
            layer: 0,
            flags: eo_agents::M_ATLAS,
            ..Default::default()
        });
        for _ in 0..8 {
            lib.bones.push([1.0, 0.0, 0.0, 0.0]);
            lib.bones.push([0.0, 1.0, 0.0, 0.0]);
            lib.bones.push([0.0, 0.0, 1.0, 0.0]);
        }
        for (model_class, mat_id) in [(eo_agents::CLASS_VEHICLE, 0u32), (eo_agents::CLASS_PERSON, 1u32)] {
            let base = lib.vertices.len() as i32;
            let first = lib.indices.len() as u32;
            for p in [[-0.4, 0.0, 0.0], [0.4, 0.0, 0.0], [0.4, 1.7, 0.0], [-0.4, 1.7, 0.0]] {
                lib.vertices.push(eo_agents::AgentVertex {
                    pos: p,
                    normal: [0, 0, 127, 0],
                    uv: [0, 0],
                    joints: [0; 4],
                    weights: [255, 0, 0, 0],
                    tag: mat_id | (1u32 << crate::people_hero::HERO_ROLE_SHIFT),
                });
            }
            lib.indices.extend_from_slice(&[0, 1, 2, 0, 2, 3]);
            let mi = lib.meshes.len() as u32;
            lib.meshes.push(eo_agents::GpuMesh {
                first_index: first,
                index_count: 6,
                glass_first: lib.indices.len() as u32,
                glass_count: 0,
                base_vertex: base,
                pad: [0, 0, 0],
            });
            lib.models.push(eo_agents::GpuModel {
                meshes: [mi, mi, mi, mi],
                center: [0.0, 0.85, 0.0],
                radius: 1.2,
                class: model_class,
                joints: 1,
                ..Default::default()
            });
        }

        let floor_scene = || {
            let (mut v, mut i, mut o) = (vec![], vec![], vec![]);
            for k in 0..8 {
                let p = [if k & 1 != 0 { 20.0 } else { -20.0 }, if k & 2 != 0 { 0.0 } else { -1.0 }, if k & 4 != 0 { 20.0 } else { -20.0 }];
                v.push(Vertex { pos: p, normal: 0, color: 0xff80_8080 });
            }
            for f in [[0, 1, 3, 2], [4, 6, 7, 5], [0, 4, 5, 1], [2, 3, 7, 6], [0, 2, 6, 4], [1, 5, 7, 3]] {
                i.extend_from_slice(&[f[0], f[1], f[2], f[0], f[2], f[3]]);
            }
            o.push(GpuObject::new(ObjectKind::Terrain, [-20.0, -1.0, -20.0], [20.0, 0.0, 20.0], 0, 36, 0));
            (v, i, o)
        };

        let iv = InteriorVolume::from_basis(
            [-15.0, -15.0],
            [1.0, 0.0],
            [0.0, 1.0],
            [30.0, 30.0],
            -1.0,
            6.0,
            IV_SEAL_SUN | IV_SEAL_SKY | IV_DEPTH_HAZE | IV_MICRO_AO | IV_PARALLAX_PROBE | IV_TUBE_SPEC,
        )
        .unwrap()
        .with_ambient_floor([0.98, 0.96, 0.92], 0.14)
        .with_haze([0.10, 0.11, 0.12], 0.004);

        let combos = [
            (
                "unsplit-medium-subway-iv",
                ShaderFeatures {
                    interior_volumes: true,
                    station: true,
                    landmark_access: true,
                    player_contact: true,
                    ..ShaderFeatures::NONE
                },
                HeroPeopleFeatures::NONE,
                LightingOptions::OFF,
            ),
            (
                "heavy-play-subway-iv+heroes",
                ShaderFeatures {
                    interior_volumes: true,
                    station: true,
                    supermarket: true,
                    interior_pbr: true,
                    landmark_access: true,
                    player_contact: true,
                    car_materials: true,
                    car_reflections: true,
                    car_lamps: true,
                    car_wet: true,
                    car_finish: true,
                    car_signals: true,
                    structures: true,
                    tunnels: true,
                    soft_shadows: true,
                    occluder_light: true,
                    cinematic: true,
                    lx_bits: LightingOptions { light_shadows: 1, ..LightingOptions::OFF }.mask(),
                    ..ShaderFeatures::ALL
                },
                HeroPeopleFeatures::ALL,
                LightingOptions { light_shadows: 1, ..LightingOptions::OFF },
            ),
        ];

        for (label, f, hero_f, lighting) in combos {
            let scope = ctx.device.push_error_scope(wgpu::ErrorFilter::Validation);
            with_shader_features(f, || {
                with_hero_features(hero_f, || {
                    crate::agents::set_people_shading(true);
                    crate::agents::set_people_bounce(true);
                    crate::agents::set_people_lamps(true);

                    let (v, i, o) = floor_scene();
                    let mut r = Renderer::from_parts(&ctx, &v, &i, &o, wgpu::TextureFormat::Rgba8UnormSrgb, 1).unwrap();
                    let opts = LookOptions {
                        ao: false,
                        interior_volumes: true,
                        lighting,
                        car_materials: u8::from(f.car_materials),
                        car_finish: u8::from(f.car_finish),
                        car_lamps: u8::from(f.car_lamps),
                        car_signals: f.car_signals,
                        soft_shadows: f.soft_shadows,
                        occluder_light: f.occluder_light,
                        ..r.look.options
                    };
                    r.look.set_options(&ctx.device, opts);
                    r.look.set_interior_volumes(&ctx.queue, &[iv]);
                    r.look.set_time_of_day(14.0);
                    r.attach_agents(&ctx, &lib).unwrap();
                    if let Some(ag) = r.agents.get() {
                        let insts = [
                            eo_agents::GpuAgent { pos: [0.0, 0.0, -3.0], model: 1, rot: [0.0, 0.0, 0.0, 1.0], color: 0xffffffff, scale: 1.0, ..Default::default() },
                            eo_agents::GpuAgent { pos: [2.5, 0.0, -4.0], model: 0, rot: [0.0, 0.0, 0.0, 1.0], color: 0xff2244aa, scale: 1.0, ..Default::default() },
                        ];
                        ag.upload(&ctx.queue, &insts);
                    }
                    let out = ctx.device.create_texture(&wgpu::TextureDescriptor {
                        label: None,
                        size: wgpu::Extent3d { width: 128, height: 72, depth_or_array_layers: 1 },
                        mip_level_count: 1,
                        sample_count: 1,
                        dimension: wgpu::TextureDimension::D2,
                        format: wgpu::TextureFormat::Rgba8UnormSrgb,
                        usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
                        view_formats: &[],
                    });
                    let ov = out.create_view(&Default::default());
                    let targets = Targets::new(&ctx.device, 128, 72, wgpu::TextureFormat::Rgba8UnormSrgb, 1);
                    let cam = Camera::new(glam::Vec3::new(0.0, 1.5, 0.0), 0.0, 0.0, 128.0 / 72.0);
                    r.update(&ctx.queue, &cam);
                    let mut enc = ctx.device.create_command_encoder(&Default::default());
                    r.encode(&mut enc, &ov, None, &targets.depth, None);
                    ctx.queue.submit([enc.finish()]);

                    crate::agents::set_people_shading(false);
                    crate::agents::set_people_bounce(false);
                    crate::agents::set_people_lamps(false);
                });
            });
            if let Some(e) = pollster::block_on(scope.pop()) {
                panic!("{label}: GPU validation error: {e}");
            }
        }
    }
}

#[cfg(test)]
#[path = "sky_transport_test.rs"]
mod sky_transport_test;

#[cfg(test)]
mod global_lighting_switch_tests {
    //! Opt-in foundation contract for `--global-gi`, `--hybrid-reflect`, `--radiance-cache`,
    //! and `--global-patina`: strictly false in defaults/`NONE`/`ALL`, clean `of`/`limit`/`wgsl`/
    //! `sf_select` wiring, `ao_shader_source()` compiling `ao_gi_main` under `global_gi`, and
    //! Naga shader validation with all 4 off and with each/all on.
    use super::*;
    use wgpu::naga;

    fn validate(label: &str, src: &str) {
        let m = naga::front::wgsl::parse_str(src).unwrap_or_else(|e| panic!("{label}: {}", e.emit_to_string(src)));
        naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
            .validate(&m)
            .unwrap_or_else(|e| panic!("{label}: {}", e.emit_to_string(src)));
    }

    #[test]
    fn global_lighting_features_default_off_and_map_cleanly() {
        let o = LookOptions::default();
        assert!(!o.global_gi && !o.hybrid_reflect && !o.radiance_cache && !o.global_patina);
        for (name, f) in [("NONE", ShaderFeatures::NONE), ("ALL", ShaderFeatures::ALL)] {
            assert!(!f.global_gi && !f.hybrid_reflect && !f.radiance_cache && !f.global_patina, "{name} must keep all 4 opt-in flags false");
            let w = f.wgsl();
            assert!(w.contains("const SF_GLOBAL_GI: bool = false;"), "{name}");
            assert!(w.contains("const SF_HYBRID_REFLECT: bool = false;"), "{name}");
            assert!(w.contains("const SF_RADIANCE_CACHE: bool = false;"), "{name}");
            assert!(w.contains("const SF_GLOBAL_PATINA: bool = false;"), "{name}");
        }

        let on_o = LookOptions {
            global_gi: true,
            hybrid_reflect: true,
            radiance_cache: true,
            global_patina: true,
            ..o
        };
        let f_on = ShaderFeatures::of(&on_o, false, false, false);
        assert!(f_on.global_gi && f_on.hybrid_reflect && f_on.radiance_cache && f_on.global_patina);
        assert!(!f_on.rt_gi && !f_on.rt_reflect && !f_on.glass_rt && !f_on.rt_shadows);

        let limited_none = ShaderFeatures::NONE.limit(&on_o);
        assert!(!limited_none.global_gi && !limited_none.hybrid_reflect && !limited_none.radiance_cache && !limited_none.global_patina);
        let limited_on = f_on.limit(&on_o);
        assert!(limited_on.global_gi && limited_on.hybrid_reflect && limited_on.radiance_cache && limited_on.global_patina);

        let w_on = f_on.wgsl();
        assert!(w_on.contains("const SF_GLOBAL_GI: bool = true;"));
        assert!(w_on.contains("const SF_HYBRID_REFLECT: bool = true;"));
        assert!(w_on.contains("const SF_RADIANCE_CACHE: bool = true;"));
        assert!(w_on.contains("const SF_GLOBAL_PATINA: bool = true;"));

        let sample = "// sf:GLOBAL_GI+\nG\n// sf:end\n// sf:HYBRID_REFLECT+\nH\n// sf:end\n// sf:RADIANCE_CACHE+\nR\n// sf:end\n// sf:GLOBAL_PATINA+\nP\n// sf:end\n// sf:GLOBAL_PATINA_ALL+\nPA\n// sf:end\n";
        with_shader_features(ShaderFeatures::NONE, || {
            assert_eq!(sf_select(sample), "");
            assert!(!ao_gi_compiled(shader_features()));
            assert!(!ao_shader_source().contains("fn ao_gi_main"));
        });
        with_shader_features(f_on, || {
            assert_eq!(sf_select(sample), "G\nH\nR\nP\nPA\n");
            // With weather_fx_floor = false (props/agents/far), GLOBAL_PATINA strips while GLOBAL_PATINA_ALL stays.
            assert_eq!(sf_select_with(sample, false, false), "G\nH\nR\nPA\n");
        });
    }

    #[test]
    fn global_lighting_shader_variants_validate_on_and_off() {
        let combos = [
            ("none", ShaderFeatures::NONE),
            ("global-gi", ShaderFeatures { global_gi: true, ..ShaderFeatures::NONE }),
            ("hybrid-reflect", ShaderFeatures { hybrid_reflect: true, ..ShaderFeatures::NONE }),
            ("radiance-cache", ShaderFeatures { radiance_cache: true, ..ShaderFeatures::NONE }),
            ("global-patina", ShaderFeatures { global_patina: true, ..ShaderFeatures::NONE }),
            (
                "all-four-on",
                ShaderFeatures {
                    global_gi: true,
                    hybrid_reflect: true,
                    radiance_cache: true,
                    global_patina: true,
                    ..ShaderFeatures::ALL
                },
            ),
        ];
        for (name, f) in combos {
            with_shader_features(f, || {
                let ao = ao_shader_source();
                validate(&format!("{name}: ao"), &ao);
                assert_eq!(ao.contains("fn ao_gi_main"), ao_gi_compiled(f), "{name}: ao_gi_main presence");
                if ao_gi_compiled(f) {
                    validate(&format!("{name}: ao_gi_filter"), &ao_gi_filter_source());
                }
                for (label, src) in [
                    ("city", city_shader_source()),
                    ("far", city_shader_source_far()),
                    ("props base", props_city_base_source()),
                    ("agents", city_shader_source_variant_probes(crate::ambient::ShaderLevels::Plane, ShadowLevels::Near, false)),
                ] {
                    validate(&format!("{name}: {label}"), &src);
                    if matches!(label, "far" | "props base" | "agents") {
                        assert!(src.contains("const SF_GLOBAL_PATINA: bool = false;"), "{name}/{label} must fold SF_GLOBAL_PATINA = false");
                    }
                }
            });
        }
    }
    /// (`--ms-ggx`, SU1) the city, far, props and agents shaders validate with the term on and
    /// off, and each carries the generated `lk_ms_comp` with its compile flag.
    #[test]
    fn ms_ggx_variants_validate_on_and_off() {
        for (name, f) in [("off", ShaderFeatures::NONE), ("on", ShaderFeatures { ms_ggx: true, ..ShaderFeatures::NONE }), ("on-all", ShaderFeatures { ms_ggx: true, ..ShaderFeatures::ALL })] {
            with_shader_features(f, || {
                for (label, src) in [
                    ("city", city_shader_source()),
                    ("far", city_shader_source_far()),
                    ("props base", props_city_base_source()),
                    ("agents", city_shader_source_variant_probes(crate::ambient::ShaderLevels::Plane, ShadowLevels::Near, false)),
                ] {
                    validate(&format!("ms-ggx {name}: {label}"), &src);
                    assert!(src.contains("fn lk_ms_comp("), "{name}/{label}: the term is generated");
                    assert!(src.contains(&format!("const SF_MS_GGX: bool = {};", f.ms_ggx)), "{name}/{label}");
                }
            });
        }
    }
}

#[cfg(test)]
mod palm_leaf_light_tests {
    //! (`--palm-leaf-light`) The corridor's date palm leaflets lit as a measured leaf: out of
    //! the city's shaders without the switch (the text as before), in them (parsing and
    //! validating) with it, and its constants the measurements they cite.
    use super::*;
    use wgpu::naga;

    fn validate(label: &str, src: &str) {
        let m = naga::front::wgsl::parse_str(src).unwrap_or_else(|e| panic!("{label}: {}", e.emit_to_string(src)));
        naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
            .validate(&m)
            .unwrap_or_else(|e| panic!("{label}: {}", e.emit_to_string(src)));
    }

    /// The numbers of a `const NAME: ... = ...;` line of `src`.
    fn consts(src: &str, name: &str) -> Vec<f32> {
        let line = src.lines().find(|l| l.starts_with(&format!("const {name}:"))).unwrap_or_else(|| panic!("no {name}"));
        let rhs = line.split('=').nth(1).unwrap();
        let rhs = rhs.rsplit('(').next().unwrap();
        rhs.split(|c: char| c == ',' || c == ')' || c == ';').map(str::trim).filter(|t| !t.is_empty() && !t.starts_with("//")).map(|t| t.parse::<f32>().unwrap_or_else(|_| panic!("{name}: {t}"))).collect()
    }

    #[test]
    fn the_palm_leaf_light_compiles_in_only_with_the_switch() {
        for base in [ShaderFeatures::NONE, ShaderFeatures::ALL] {
            with_shader_features(ShaderFeatures { palm_leaf_light: false, ..base }, || {
                let city = city_shader_source();
                assert!(!city.contains("--palm-leaf-light") && !city.contains("PL_LEAF_T_OVER_R"), "off: none of it");
                assert!(!city.contains("sf:PALM_LEAF_LIGHT"), "a marker left");
            });
            with_shader_features(ShaderFeatures { palm_leaf_light: true, ..base }, || {
                let city = city_shader_source();
                validate("city", &city);
                validate("far", &city_shader_source_far());
                assert!(city.contains("PL_LEAF_T_OVER_R") && city.contains("rm_emit += pl_t * (pl_e + pl_irr * pl_ao / LK_PI);"), "on: the measured leaf");
                assert!(!city.contains("sf:PALM_LEAF_LIGHT"), "a marker left");
            });
        }
        // the reference lookdev (`--photoreal`) keeps its own palm terms
        with_shader_features(ShaderFeatures { palm_leaf_light: true, photoreal: true, ..ShaderFeatures::ALL }, || {
            assert!(!city_shader_source().contains("rm_emit += pl_t * (pl_e + pl_irr * pl_ao / LK_PI);"));
        });
        assert!(!ShaderFeatures::ALL.palm_leaf_light && !ShaderFeatures::NONE.palm_leaf_light);
    }

    #[test]
    fn the_palm_leaf_constants_are_the_measurements_they_cite() {
        let src = crate::wgsl!("draw.wgsl");
        assert_eq!(consts(src, "PL_LEAF_LUM"), crate::hlod_trees::LEAF_LUM.to_vec(), "the far crowns' measured bounds");
        let props = crate::wgsl!("props_draw.wgsl");
        // the props' leaf under `--leaf-shade` (the second of its two ratios)
        let pr = props.lines().filter(|l| l.starts_with("const PR_LEAF_T_OVER_R:")).last().unwrap();
        assert_eq!(consts(src, "PL_LEAF_T_OVER_R"), consts(pr, "PR_LEAF_T_OVER_R"));
        assert_eq!(consts(src, "PL_LEAF_T_OVER_R"), vec![0.8, 0.95, 0.35]);
        assert_eq!(consts(src, "PL_LEAF_FWD_G"), consts(props, "PR_LEAF_FWD_G"));
        assert_eq!(consts(src, "PL_LEAF_FWD_SHARE"), consts(props, "PR_LEAF_FWD_SHARE"));
        let luma = [0.2126, 0.7152, 0.0722];
        let lum = |c: [f64; 3]| c.iter().zip(luma).map(|(a, b)| a * b).sum::<f64>();
        let own = lum(eo_landmarks::palms::LEAF_LINEAR);
        assert!((consts(src, "PL_LEAF_OWN_LUM")[0] as f64 - own).abs() < 1e-4, "palms.rs LEAF_LINEAR's luminance {own}");
        assert_eq!(consts(src, "PL_LUMA"), luma.map(|x| x as f32).to_vec());
        // the far palm card's tint (hlod_trees.rs `street_tree_tint`, sRGB 78 / 96 / 52) is inside the bounds
        let lin = |u: f64| {
            let c = u / 255.0;
            if c <= 0.04045 { c / 12.92 } else { ((c + 0.055) / 1.055).powf(2.4) }
        };
        let far = lum([lin(78.0), lin(96.0), lin(52.0)]);
        assert!(far > 0.07 && far < 0.11, "far palm card {far}");
        assert!(own < crate::hlod_trees::LEAF_LUM[0] as f64, "the corridor's leaf colour lies under a measured leaf's");
    }
}

#[cfg(test)]
mod landmark_trim_tests {
    //! (`--landmark-trim`, BU8) Off, the landmark class is today's; on, it differs only in
    //! `SF_LANDMARK_TRIM` (and only when the look has `SF_AAA_DETAIL`), and validates.
    use super::*;
    use wgpu::naga;

    #[test]
    fn landmark_trim_sets_only_its_flag_and_validates() {
        with_shader_features(ShaderFeatures { aaa_buildings: AAA_ALL, ..ShaderFeatures::ALL }, || {
            let all = city_shader_source();
            assert!(all.contains("const SF_AAA_DETAIL: bool = true;") && all.contains("const SF_LANDMARK_TRIM: bool = false;"), "the one shader takes the trim path by SF_AAA_DETAIL");
            let off = city_class_source(CITY_LANDMARK, false, false);
            let on = city_class_source(CITY_LANDMARK, false, true);
            assert!(off.contains("const SF_AAA_DETAIL: bool = false;") && off.contains("const SF_LANDMARK_TRIM: bool = false;"));
            assert!(on.contains("const SF_AAA_DETAIL: bool = false;") && on.contains("const SF_LANDMARK_TRIM: bool = true;"));
            assert_eq!(off, on.replacen("const SF_LANDMARK_TRIM: bool = true;", "const SF_LANDMARK_TRIM: bool = false;", 1), "nothing else differs");
            let m = naga::front::wgsl::parse_str(&on).unwrap_or_else(|e| panic!("city landmark: {}", e.emit_to_string(&on)));
            naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
                .validate(&m)
                .unwrap_or_else(|e| panic!("city landmark: {}", e.emit_to_string(&on)));
        });
        // a look without the AAA detail: the switch changes nothing
        with_shader_features(ShaderFeatures { aaa_buildings: AAA_ALL & !AAA_DETAIL, ..ShaderFeatures::ALL }, || {
            assert_eq!(city_class_source(CITY_LANDMARK, false, false), city_class_source(CITY_LANDMARK, false, true));
        });
    }
}

#[cfg(test)]
mod window_daylight_tests {
    //! (`--window-daylight`, BU6) The switch is one shader constant (rooms.rs `RoomFixes`): off,
    //! the city and blend shaders carry `RM_WIN_DAYLIGHT` false; on, both validate in naga with
    //! the hybrid rooms, the traced glass and the window sunlight compiled in.
    use super::*;
    use wgpu::naga;

    #[test]
    fn window_daylight_is_one_constant_and_validates() {
        for real in [false, true] {
        let f = ShaderFeatures {
            hybrid_rooms: true,
            window_sunlight: true,
            window_glass: true, // (`--real-windows` acts on its zones and film)
            glass_rt: true,
            rt_reflect: true,
            unified_reflect: true,
            aaa_buildings: AAA_ALL,
            ..ShaderFeatures::ALL
        };
        with_shader_features(f, || {
            for (name, src) in [
                ("city", city_shader_source()),
                ("city general", city_shader_source_class(CITY_GENERAL)),
                ("blend", city_shader_source_blend()),
                ("blend rt", city_shader_source_blend_rt(&crate::rt_scene::blend_trace_wgsl(2))),
            ] {
                assert!(src.contains("const SF_HYBRID_ROOMS: bool = true;") && src.contains("const SF_GLASS_RT: bool = true;"), "{name}: the paths the switch acts on");
                assert!(src.contains("const RM_WIN_DAYLIGHT: bool = false;"), "{name}: off by default");
                assert!(src.contains("const RM_REAL_WIN: bool = false;"), "{name}: real windows off by default");
                let on = src.replacen("const RM_WIN_DAYLIGHT: bool = false;", "const RM_WIN_DAYLIGHT: bool = true;", 1);
                let on = if real { on.replacen("const RM_REAL_WIN: bool = false;", "const RM_REAL_WIN: bool = true;", 1) } else { on };
                let m = naga::front::wgsl::parse_str(&on).unwrap_or_else(|e| panic!("{name}: {}", e.emit_to_string(&on)));
                naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
                    .validate(&m)
                    .unwrap_or_else(|e| panic!("{name}: {}", e.emit_to_string(&on)));
            }
        });
        }
    }
}

#[cfg(test)]
mod stable_shadows_coverage {
    use super::*;

    // Stockton approach, including the filmed FOV and daylight direction.
    fn pose() -> Camera {
        let mut c = Camera::new(glam::vec3(1083.52, 28.944, -1332.88), -0.15984462, 0.08197931, 16. / 9.);
        c.fov_y_deg = 55.;
        c.far = 1250.;
        c
    }

    fn sun(altitude: f64) -> [f64; 3] {
        let (s, c) = altitude.to_radians().sin_cos();
        let (x, z) = 203.0269214_f64.to_radians().sin_cos();
        [x * c, s, -z * c]
    }

    fn slices(cam: &Camera, altitude: f64) -> (CascadeCamera, [shadow::Cascade; CASCADES]) {
        let cc = CascadeCamera {
            eye: cam.eye.as_dvec3().to_array(),
            right: cam.right().as_dvec3().to_array(),
            up: cam.up().as_dvec3().to_array(),
            forward: cam.forward().as_dvec3().to_array(),
            fov_y_deg: cam.fov_y_deg as f64,
            aspect: cam.aspect as f64,
            near: cam.near as f64,
            far: cam.far as f64,
        };
        (cc, shadow::fit_cascades(&cc, sun(altitude), shadow::MAP_SIZE))
    }

    #[test]
    fn fast_turn_restores_only_uncovered_slices() {
        let mut cam = pose();
        let alt = 50.417354;
        let (_, old) = slices(&cam, alt);
        cam.yaw += 18_f32.to_radians();
        let (cc, fit) = slices(&cam, alt);
        // Project a real screen corner at 55 m into both maps. The
        // previous middle map would sample a clamped border texel.
        let h = (cam.fov_y_deg.to_radians() * 0.5).tan();
        let p = cam.eye + (cam.forward() + cam.right() * (cam.aspect * h) + cam.up() * h) * 55.;
        let project = |c: &shadow::Cascade| (glam::Mat4::from_cols_array_2d(&c.view_proj) * p.extend(1.)).x;
        assert!(project(&old[1]) > 1.01 && project(&fit[1]).abs() < 1.);
        for soft in [false, true] {
            for blend in [false, true] {
                assert_eq!(shadow_coverage_mask(1, &cc, &old, &fit, blend, soft), 7);
                for c in 0..CASCADES {
                    let mut one_stale = fit;
                    one_stale[c] = old[c];
                    assert_eq!(shadow_coverage_mask(1, &cc, &one_stale, &fit, blend, soft), 1 | (1 << c));
                }
                assert_eq!(shadow_coverage_mask(7, &cc, &old, &fit, blend, soft), 7);
            }
        }
    }

    #[test]
    fn guard_anticipates_the_filter_before_the_centre_leaves() {
        let mut cam = pose();
        let (_, old) = slices(&cam, 50.417354);
        cam.yaw += 11.7_f32.to_radians();
        let (cc, fit) = slices(&cam, 50.417354);
        // The middle map has about six texels left. Its tent fits,
        // while a six-texel soft search plus normal offset does not.
        assert_eq!(shadow_coverage_mask(1, &cc, &old, &fit, true, false), 1);
        assert_eq!(shadow_coverage_mask(1, &cc, &old, &fit, true, true), 3);
    }

    #[test]
    fn still_jitter_and_smooth_travel_keep_the_day_and_twilight_cadence() {
        for alt in [50.417354, 3.] {
            for moving in [false, true] {
                let mut cam = pose();
                let (_, mut old) = slices(&cam, alt);
                for i in 0..64 {
                    let phase = if i % 2 == 0 { 1. } else { -1. };
                    cam.jitter = [phase / 1920., -phase / 1080.];
                    if moving {
                        cam.eye += cam.forward() * 0.13;
                        cam.yaw += 0.2_f32.to_radians();
                    }
                    let (cc, fit) = slices(&cam, alt);
                    let mask = REFRESH_MASKS_STABLE[i % REFRESH_MASKS_STABLE.len()];
                    assert_eq!(shadow_coverage_mask(mask, &cc, &old, &fit, true, true), mask, "alt={alt} moving={moving} i={i}");
                    for c in 0..CASCADES {
                        if mask & (1 << c) != 0 {
                            old[c] = fit[c];
                        }
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tsr_tests {
    use super::*;
    use wgpu::naga;

    fn validate_msl(label: &str, src: &str) -> naga::Module {
        let m = naga::front::wgsl::parse_str(src).unwrap_or_else(|e| panic!("{label}: {}", e.emit_to_string(src)));
        let info = naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
            .validate(&m)
            .unwrap_or_else(|e| panic!("{label}: {}", e.emit_to_string(src)));
        #[cfg(target_os = "macos")]
        {
            let mut opts = naga::back::msl::Options::default();
            opts.lang_version = (2, 3);
            let _ = naga::back::msl::write_string(&m, &info, &opts, &naga::back::msl::PipelineOptions::default())
                .unwrap_or_else(|e| panic!("{label} MSL translation failed: {e:?}"));
        }
        #[cfg(not(target_os = "macos"))]
        let _ = info;
        m
    }

    #[test]
    fn tsr_and_drs_features_and_medium_parity() {
        let sky_def = crate::sky::SkyOptions::default();
        assert!(!sky_def.tsr && sky_def.drs_target_fps == 0.0 && (sky_def.drs_min_scale - 0.50).abs() < 1e-6);
        assert!(!ShaderFeatures::ALL.tsr && !ShaderFeatures::ALL.drs);
        assert!(!ShaderFeatures::NONE.tsr && !ShaderFeatures::NONE.drs);

        let med = ShaderFeatures::of(&LookOptions::default(), false, false, false);
        assert!(!med.tsr && !med.drs && !med.taau && !med.taa_polish);

        let tsr_f = ShaderFeatures::of(
            &LookOptions { sky: crate::sky::SkyOptions { tsr: true, ..sky_def }, ..LookOptions::default() },
            false,
            false,
            false,
        );
        // TSR pre-compiles `drs` so toggling Dynamic Resolution live in Settings works without restart
        // (`drs_active()` stays false with 0 ms overhead while `drs_target_fps == 0.0`).
        assert!(tsr_f.tsr && tsr_f.taau && tsr_f.drs);
        let tsr_no_taa = ShaderFeatures::of(
            &LookOptions { sky: crate::sky::SkyOptions { tsr: true, taa: false, ..sky_def }, ..LookOptions::default() },
            false,
            false,
            false,
        );
        assert!(!tsr_no_taa.tsr && !tsr_no_taa.taau);

        let drs_f = ShaderFeatures::of(
            &LookOptions { sky: crate::sky::SkyOptions { drs_target_fps: 60.0, ..sky_def }, ..LookOptions::default() },
            false,
            false,
            false,
        );
        assert!(drs_f.drs && drs_f.taau && !drs_f.tsr);

        // `limit` clears tsr and drs_target_fps when compiled out.
        let lim = ShaderFeatures::NONE.limit(&LookOptions {
            sky: crate::sky::SkyOptions { tsr: true, drs_target_fps: 60.0, render_scale: 0.75, ..sky_def },
            ..LookOptions::default()
        });
        assert!(!lim.sky.tsr && lim.sky.drs_target_fps == 0.0 && (lim.sky.render_scale - 1.0).abs() < 1e-6);

        // Medium (`NONE`) shader sources omit all TSR/DRS/MIP_BIAS helpers and binding 15.
        with_shader_features(ShaderFeatures::NONE, || {
            let common = look_common_source();
            assert!(!common.contains("fn taau_grad_scale("));
            assert!(!common.contains("fn drs_active_dims("));
            assert!(!common.contains("drs: vec4<f32>"));
            assert!(common.contains("const SF_TSR: bool = false;"));
            assert!(common.contains("const SF_DRS: bool = false;"));
            let resolve = crate::sky::resolve_source(&common);
            assert!(!resolve.contains("rs_conf_prev"));
            assert!(!resolve.contains("fn resolve_fs_tsr("));
            assert!(resolve.contains("fn resolve_fs("));
        });
    }

    #[test]
    fn tsr_drs_resolve_volume_recon_depth_upsample_validate_wgsl_and_msl() {
        // 1. Edge-aware TAAU/DRS depth upsample shader validates in Naga + MSL.
        validate_msl("taau_depth_upsample", TAAU_DEPTH_UPSAMPLE_WGSL);

        // 2. Raw un-selected `sky_resolve.wgsl` (as validated by `cine_post.rs`) still validates cleanly.
        with_shader_features(ShaderFeatures::NONE, || {
            let raw = format!(
                "{}\n{}\n{}",
                look_common_source(),
                crate::escalators::wgsl_motion(),
                crate::wgsl!("sky_resolve.wgsl"),
            );
            validate_msl("sky_resolve(raw)", &raw);
        });

        // 3. `Sky.drs` byte offset in WGSL matches Rust `SkyUniform::drs` with night_sky both off and on.
        let rust_drs_off = std::mem::size_of::<crate::sky::SkyUniform>() - 16;
        for night_sky in [false, true] {
            let f = ShaderFeatures { drs: true, night_sky, ..ShaderFeatures::NONE };
            with_shader_features(f, || {
                let common = look_common_source();
                let resolve = crate::sky::resolve_source(&common);
                let m = validate_msl(&format!("sky_drs_layout(night_sky={night_sky})"), &resolve);
                let mut found_off = None;
                for (_, ty) in m.types.iter() {
                    if ty.name.as_deref() == Some("Sky") {
                        if let naga::TypeInner::Struct { members, .. } = &ty.inner {
                            for mem in members {
                                if mem.name.as_deref() == Some("drs") {
                                    found_off = Some(mem.offset as usize);
                                }
                            }
                        }
                    }
                }
                assert_eq!(
                    found_off,
                    Some(rust_drs_off),
                    "WGSL Sky.drs offset must match Rust SkyUniform::drs ({rust_drs_off}) for night_sky={night_sky}"
                );
            });
        }

        // 4. All TSR / DRS / TAAU / TAA-polish / motion-vectors / glass-reproject / escalators permutations.
        let (vol_src, _) = crate::wgsl!("sky_volume.wgsl").split_once("// ---- noise module").expect("noise marker");
        for tsr in [false, true] {
            for drs in [false, true] {
                for mv in [false, true] {
                    for extra in [false, true] {
                        let f = ShaderFeatures {
                            tsr,
                            drs,
                            taau: tsr || drs || extra,
                            taa_polish: extra,
                            motion_vectors: mv,
                            glass_reproject: extra,
                            escalators: extra,
                            camera: extra,
                            screen_gi: true,
                            ..ShaderFeatures::NONE
                        };
                        with_shader_features(f, || {
                            let common = look_common_source();
                            let resolve = crate::sky::resolve_source(&common);
                            assert_eq!(resolve.contains("rs_conf_prev"), tsr);
                            assert_eq!(resolve.contains("fn resolve_fs_tsr("), tsr);
                            validate_msl(
                                &format!("sky_resolve(tsr={tsr},drs={drs},mv={mv},extra={extra})"),
                                &resolve,
                            );
                            if !mv && !extra {
                                validate_msl(&format!("sky_volume(tsr={tsr},drs={drs})"), &crate::sky::volume_source(&common, vol_src));
                                let recon = format!("{common}\n{}", sf_select(crate::wgsl!("sky_recon.wgsl")));
                                validate_msl(&format!("sky_recon(tsr={tsr},drs={drs})"), &recon);
                                validate_msl(&format!("ao(tsr={tsr},drs={drs})"), &ao_shader_source());
                                validate_msl(&format!("ao_gi_filter(tsr={tsr},drs={drs})"), &ao_gi_filter_source());
                                validate_msl(&format!("city(tsr={tsr},drs={drs})"), &city_shader_source());
                            }
                        });
                    }
                }
            }
        }
    }

    #[test]
    fn tsr_gpu_confidence_convergence_cut_reset_and_drs_zero_alloc() {
        let opts = crate::GpuOptions::default();
        let Ok(ctx) = crate::GpuContext::new(crate::GpuContext::create_instance(&opts), None, opts) else {
            return;
        };
        let d = &ctx.device;
        let (w, h) = (192u32, 108u32);
        let quad_box = |min: glam::Vec3, max: glam::Vec3, kind: crate::scene::ObjectKind, color: u32, verts: &mut Vec<crate::scene::Vertex>, idx: &mut Vec<u32>, objs: &mut Vec<crate::scene::GpuObject>| {
            let base = verts.len() as i32;
            let first = idx.len() as u32;
            for i in 0..8 {
                let p = glam::Vec3::new(if i & 1 != 0 { max.x } else { min.x }, if i & 2 != 0 { max.y } else { min.y }, if i & 4 != 0 { max.z } else { min.z });
                verts.push(crate::scene::Vertex { pos: p.to_array(), normal: 0, color });
            }
            for f in [[0, 1, 3, 2], [4, 6, 7, 5], [0, 4, 5, 1], [2, 3, 7, 6], [0, 2, 6, 4], [1, 5, 7, 3]] {
                idx.extend_from_slice(&[f[0], f[1], f[2], f[0], f[2], f[3]]);
            }
            objs.push(crate::scene::GpuObject::new(kind, min.to_array(), max.to_array(), first, 36, base));
        };
        let build = |features: ShaderFeatures, look_opts: LookOptions| {
            with_shader_features(features, || {
                let (mut v, mut i, mut o) = (vec![], vec![], vec![]);
                quad_box(glam::vec3(-80.0, -1.0, -80.0), glam::vec3(80.0, 0.0, 80.0), crate::scene::ObjectKind::Terrain, 0xff70_7872, &mut v, &mut i, &mut o);
                quad_box(glam::vec3(-6.0, 0.0, -4.0), glam::vec3(-1.0, 14.0, 2.0), crate::scene::ObjectKind::Building, 0xffd8_d0c4, &mut v, &mut i, &mut o);
                quad_box(glam::vec3(2.0, 0.0, -6.0), glam::vec3(3.2, 16.0, -4.8), crate::scene::ObjectKind::Building, 0xff28_2c34, &mut v, &mut i, &mut o);
                quad_box(glam::vec3(4.5, 0.0, -5.0), glam::vec3(5.3, 12.0, -4.2), crate::scene::ObjectKind::Building, 0xffe4_e0d8, &mut v, &mut i, &mut o);
                let mut r = crate::Renderer::from_parts(&ctx, &v, &i, &o, wgpu::TextureFormat::Rgba8UnormSrgb, 1).unwrap();
                r.look.set_options(d, look_opts);
                r.look.set_time_of_day(14.5);
                r
            })
        };
        let read_tex = |tex: &wgpu::Texture, bpp: u32| -> Vec<u8> {
            let (tw, th) = (tex.width(), tex.height());
            let row = (tw * bpp).div_ceil(256) * 256;
            let buf = d.create_buffer(&wgpu::BufferDescriptor {
                label: Some("tsr-lib-readback"),
                size: (row * th) as u64,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let mut enc = d.create_command_encoder(&Default::default());
            enc.copy_texture_to_buffer(
                tex.as_image_copy(),
                wgpu::TexelCopyBufferInfo {
                    buffer: &buf,
                    layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(row), rows_per_image: Some(th) },
                },
                wgpu::Extent3d { width: tw, height: th, depth_or_array_layers: 1 },
            );
            ctx.queue.submit([enc.finish()]);
            let raw = crate::read_mapped(&ctx, &buf).unwrap();
            raw.chunks(row as usize).flat_map(|r| r[..(tw * bpp) as usize].to_vec()).collect()
        };
        let make_out = || {
            let out = d.create_texture(&wgpu::TextureDescriptor {
                label: Some("tsr-lib-out"),
                size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba8UnormSrgb,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
                view_formats: &[],
            });
            let view = out.create_view(&Default::default());
            (out, view)
        };

        // 1. Medium (`NONE`): zero TSR confidence targets, zero validation errors, non-black frame.
        {
            let scope = d.push_error_scope(wgpu::ErrorFilter::Validation);
            let med_opts = LookOptions { ao: false, lighting: LightingOptions::OFF, ..LookOptions::default() };
            let r_none = build(ShaderFeatures::NONE, med_opts);
            with_shader_features(ShaderFeatures::NONE, || {
                let (out, ov) = make_out();
                let targets = crate::Targets::new(d, w, h, wgpu::TextureFormat::Rgba8UnormSrgb, 1);
                let cam = Camera::new(glam::vec3(0.0, 12.0, 22.0), 0.0, -0.35, w as f32 / h as f32);
                for _ in 0..2 {
                    r_none.update(&ctx.queue, &cam);
                    let mut enc = d.create_command_encoder(&Default::default());
                    r_none.encode(&mut enc, &ov, None, &targets.depth, None);
                    ctx.queue.submit([enc.finish()]);
                }
                assert!(r_none.look.sky.tsr_conf_view(0).is_none());
                assert!(r_none.look.sky.tsr_conf_view(1).is_none());
                assert!(!r_none.look.tsr_active() && !r_none.look.drs_active());
                let rgba = read_tex(&out, 4);
                assert!(rgba.chunks(4).any(|p| p[0] > 4 || p[1] > 4 || p[2] > 4));
            });
            if let Some(e) = pollster::block_on(scope.pop()) {
                panic!("medium parity validation error: {e}");
            }
        }

        // 2. TSR at native 1.0 and upscaled 0.67 (reusing one TSR-compiled Renderer):
        //    confidence convergence > 0.5 + thin-detail lock + cut reset == 0 + `--no-tsr`.
        {
            let scope = d.push_error_scope(wgpu::ErrorFilter::Validation);
            let mut look_opts = LookOptions {
                ao: false,
                lighting: LightingOptions::OFF,
                sky: crate::sky::SkyOptions {
                    tsr: true,
                    taa: true,
                    taa_polish: true,
                    motion_vectors: true,
                    render_scale: 1.0,
                    ..crate::sky::SkyOptions::default()
                },
                ..LookOptions::default()
            };
            let f = ShaderFeatures::of(&look_opts, false, false, false);
            let mut r = build(f, look_opts);
            let stats = |raw: &[u8]| -> (f32, f32) {
                let n = (raw.len() / 2).max(1) as f32;
                let mr = raw.chunks_exact(2).map(|p| p[0] as f32 / 255.0).sum::<f32>() / n;
                let mg = raw.chunks_exact(2).map(|p| p[1] as f32 / 255.0).fold(0.0_f32, f32::max);
                (mr, mg)
            };
            with_shader_features(f, || {
                let (out, ov) = make_out();
                let targets = crate::Targets::new(d, w, h, wgpu::TextureFormat::Rgba8UnormSrgb, 1);
                let cam = Camera::new(glam::vec3(0.0, 12.0, 22.0), 0.0, -0.35, w as f32 / h as f32);
                for (label, render_scale) in [("tsr-1.0", 1.0_f32), ("tsr-0.67", 0.67_f32)] {
                    look_opts.sky.tsr = true;
                    look_opts.sky.render_scale = render_scale;
                    r.look.set_options(d, look_opts);
                    for _ in 0..10 {
                        r.update(&ctx.queue, &cam);
                        let mut enc = d.create_command_encoder(&Default::default());
                        r.encode(&mut enc, &ov, None, &targets.depth, None);
                        ctx.queue.submit([enc.finish()]);
                    }
                    let rgba = read_tex(&out, 4);
                    assert!(rgba.chunks(4).any(|p| p[0] > 4 || p[1] > 4 || p[2] > 4), "{label}: non-black output");
                    let (m0, g0) = stats(&read_tex(r.look.sky.tsr_conf_view(0).unwrap().texture(), 2));
                    let (m1, g1) = stats(&read_tex(r.look.sky.tsr_conf_view(1).unwrap().texture(), 2));
                    assert!(m0.max(m1) > 0.5, "{label}: confidence must converge > 0.5 (p0={m0:.3}, p1={m1:.3})");
                    assert!(g0.max(g1) > 0.05, "{label}: thin-detail lock must engage on high-contrast edges");

                    // Camera cut (> 25 m teleport): confidence must reset cleanly to 0.
                    let cam_cut = Camera::new(glam::vec3(60.0, 14.0, -35.0), 1.4, -0.30, w as f32 / h as f32);
                    r.update(&ctx.queue, &cam_cut);
                    let mut enc = d.create_command_encoder(&Default::default());
                    r.encode(&mut enc, &ov, None, &targets.depth, None);
                    ctx.queue.submit([enc.finish()]);
                    let k0 = stats(&read_tex(r.look.sky.tsr_conf_view(0).unwrap().texture(), 2)).0;
                    let k1 = stats(&read_tex(r.look.sky.tsr_conf_view(1).unwrap().texture(), 2)).0;
                    assert!(k0.min(k1) < 0.02, "{label}: cut must reset written confidence target to 0 (p0={k0:.3}, p1={k1:.3})");
                }
                // `--no-tsr` runtime toggle restores prior resolve cleanly.
                look_opts.sky.tsr = false;
                r.look.set_options(d, look_opts);
                let cam_off = Camera::new(glam::vec3(60.0, 14.0, -35.0), 1.4, -0.30, w as f32 / h as f32);
                for _ in 0..2 {
                    r.update(&ctx.queue, &cam_off);
                    let mut enc = d.create_command_encoder(&Default::default());
                    r.encode(&mut enc, &ov, None, &targets.depth, None);
                    ctx.queue.submit([enc.finish()]);
                }
            });
            if let Some(e) = pollster::block_on(scope.pop()) {
                panic!("TSR GPU validation error: {e}");
            }
        }

        // 3. DRS sub-rect stepping: zero BindGroupCreated after warmup and zero validation errors.
        {
            let scope = d.push_error_scope(wgpu::ErrorFilter::Validation);
            let look_opts = LookOptions {
                ao: true,
                lighting: LightingOptions::OFF,
                sky: crate::sky::SkyOptions {
                    tsr: true,
                    taa: true,
                    drs_target_fps: 60.0,
                    drs_min_scale: 0.50,
                    ..crate::sky::SkyOptions::default()
                },
                ..LookOptions::default()
            };
            let f = ShaderFeatures::of(&look_opts, false, false, false);
            let r = build(f, look_opts);
            with_shader_features(f, || {
                let (out, ov) = make_out();
                let targets = crate::Targets::new(d, w, h, wgpu::TextureFormat::Rgba8UnormSrgb, 1);
                let cam = Camera::new(glam::vec3(0.0, 12.0, 22.0), 0.0, -0.35, w as f32 / h as f32);
                for _ in 0..2 {
                    r.look.sky.set_active_render_size((w, h));
                    r.look.set_drs_active_size((w, h), (0, 0));
                    r.update(&ctx.queue, &cam);
                    let mut enc = d.create_command_encoder(&Default::default());
                    r.encode(&mut enc, &ov, None, &targets.depth, None);
                    ctx.queue.submit([enc.finish()]);
                }
                let _ = crate::hitch::take();
                for scale in [0.75_f32, 0.50, 0.85, 1.0] {
                    let aw = (((w as f32 * scale).round() as u32) & !1).clamp(64, w);
                    let ah = (((h as f32 * scale).round() as u32) & !1).clamp(64, h);
                    r.look.sky.set_active_render_size((aw, ah));
                    r.look.set_drs_active_size((aw, ah), (0, 0));
                    r.update(&ctx.queue, &cam);
                    let mut enc = d.create_command_encoder(&Default::default());
                    r.encode(&mut enc, &ov, None, &targets.depth, None);
                    ctx.queue.submit([enc.finish()]);
                }
                let snap = crate::hitch::take();
                assert_eq!(snap.marks[crate::hitch::Mark::BindGroupCreated as usize], 0, "DRS stepping must create 0 bind groups");
                let rgba = read_tex(&out, 4);
                assert!(rgba.chunks(4).any(|p| p[0] > 4 || p[1] > 4 || p[2] > 4), "DRS frame must be non-black");
            });
            if let Some(e) = pollster::block_on(scope.pop()) {
                panic!("DRS sub-rect validation error: {e}");
            }
        }
    }
}

#[cfg(test)]
mod ssaa_tests {
    use super::*;
    use wgpu::naga;

    fn validate_msl(label: &str, src: &str) -> naga::Module {
        let m = naga::front::wgsl::parse_str(src).unwrap_or_else(|e| panic!("{label}: {}", e.emit_to_string(src)));
        let info = naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
            .validate(&m)
            .unwrap_or_else(|e| panic!("{label}: {}", e.emit_to_string(src)));
        #[cfg(target_os = "macos")]
        {
            let mut opts = naga::back::msl::Options::default();
            opts.lang_version = (2, 3);
            let _ = naga::back::msl::write_string(&m, &info, &opts, &naga::back::msl::PipelineOptions::default())
                .unwrap_or_else(|e| panic!("{label} MSL translation failed: {e:?}"));
        }
        #[cfg(not(target_os = "macos"))]
        let _ = info;
        m
    }

    #[test]
    fn ssaa_render_scale_clamping_and_aspect_preservation() {
        assert_eq!(RENDER_SCALE_MIN, 0.5);
        assert_eq!(RENDER_SCALE_MAX, 2.0);
        // Native 1.0 (and non-finite) return out_size verbatim even when odd.
        assert_eq!(scaled_render_size((1920, 1080), 1.0), (1920, 1080));
        assert_eq!(scaled_render_size((1919, 1079), 1.0), (1919, 1079));
        assert_eq!(scaled_render_size((1920, 1080), f32::NAN), (1920, 1080));
        // Downscale TAAU preserved identically.
        assert_eq!(scaled_render_size((1920, 1080), 0.75), (1440, 810));
        assert_eq!(scaled_render_size((1920, 1080), 0.20), (960, 540));
        // Gameplay SSAA 1.5x and 2.0x.
        assert_eq!(scaled_render_size((1920, 1080), 1.5), (2880, 1620));
        assert_eq!(scaled_render_size((1920, 1080), 2.0), (3840, 2160));
        assert_eq!(scaled_render_size((1920, 1080), 3.0), (3840, 2160));
        // 4K x 2.0 fits inside 8192; 5K x 2.0 caps cleanly preserving 16:9 aspect ratio and even dims.
        assert_eq!(scaled_render_size_clamped((3840, 2160), 2.0, 8192), (7680, 4320));
        let (w5k, h5k) = scaled_render_size_clamped((5120, 2880), 2.0, 8192);
        assert_eq!((w5k, h5k), (8192, 4608));
        assert!(w5k <= 8192 && h5k <= 8192 && w5k % 2 == 0 && h5k % 2 == 0);
        let (w4k_cap, h4k_cap) = scaled_render_size_clamped((3840, 2160), 2.0, 4096);
        assert_eq!((w4k_cap, h4k_cap), (4096, 2304));
        // Already at or above max_dim never shrinks when supersampling.
        assert_eq!(scaled_render_size_clamped((8192, 4320), 2.0, 8192), (8192, 4320));
    }

    #[test]
    fn ssaa_cmaa2_aniso_procaa_features_and_medium_parity() {
        let sky_def = crate::sky::SkyOptions::default();
        let sky_off = crate::sky::SkyOptions::off();
        let look_def = LookOptions::default();
        assert!(!sky_def.cmaa2 && !sky_off.cmaa2);
        assert!((sky_def.render_scale - 1.0).abs() < 1e-6);
        assert!(!look_def.aniso_16x && !look_def.procedural_aa);
        assert!(!sky_def.needs_post_hdr() && !sky_off.needs_post_hdr());
        assert!(crate::sky::SkyOptions { cmaa2: true, ..sky_off }.any_post());
        assert!(crate::sky::SkyOptions { cmaa2: true, ..sky_off }.needs_post_hdr());
        assert!(crate::sky::SkyOptions { render_scale: 1.5, ..sky_off }.any_post());
        assert!(crate::sky::SkyOptions { render_scale: 1.5, ..sky_off }.needs_post_hdr());

        for f in [ShaderFeatures::ALL, ShaderFeatures::NONE] {
            assert!(!f.aniso_16x && !f.ssaa && !f.procedural_aa);
        }
        let med = ShaderFeatures::of(&look_def, false, false, false);
        assert!(!med.aniso_16x && !med.ssaa && !med.procedural_aa);

        // SSAA activates even with TAA off (CMAA2 / Off + SSAA).
        let ssaa_off_taa = ShaderFeatures::of(
            &LookOptions {
                sky: crate::sky::SkyOptions { render_scale: 1.5, taa: false, ..sky_def },
                ..look_def
            },
            false,
            false,
            false,
        );
        assert!(ssaa_off_taa.ssaa && !ssaa_off_taa.taau && !ssaa_off_taa.tsr);

        // CMAA2 compiles both SSAA and spatial upscale (`taau`) hooks so live `render_scale`
        // across the full 50%..200% range works without restart.
        let cmaa2_f = ShaderFeatures::of(
            &LookOptions {
                sky: crate::sky::SkyOptions { cmaa2: true, taa: false, ..sky_def },
                ..look_def
            },
            false,
            false,
            false,
        );
        assert!(cmaa2_f.ssaa && cmaa2_f.taau && !cmaa2_f.tsr && !cmaa2_f.drs);

        // `limit` clamps > 1.0 on `!ssaa` and < 1.0 on `!taau` independently, leaving `cmaa2` live.
        let req_hi = LookOptions {
            aniso_16x: true,
            procedural_aa: true,
            sky: crate::sky::SkyOptions { render_scale: 1.5, cmaa2: true, ..sky_def },
            ..look_def
        };
        let lim_none = ShaderFeatures::NONE.limit(&req_hi);
        assert!(!lim_none.aniso_16x && !lim_none.procedural_aa);
        assert!((lim_none.sky.render_scale - 1.0).abs() < 1e-6);
        assert!(lim_none.sky.cmaa2, "cmaa2 is lazy-initialized and always live");

        let only_ssaa = ShaderFeatures { ssaa: true, ..ShaderFeatures::NONE };
        assert!((only_ssaa.limit(&req_hi).sky.render_scale - 1.5).abs() < 1e-6);
        let req_lo = LookOptions { sky: crate::sky::SkyOptions { render_scale: 0.75, ..sky_def }, ..look_def };
        assert!((only_ssaa.limit(&req_lo).sky.render_scale - 1.0).abs() < 1e-6);

        let only_taau = ShaderFeatures { taau: true, ..ShaderFeatures::NONE };
        assert!((only_taau.limit(&req_lo).sky.render_scale - 0.75).abs() < 1e-6);
        assert!((only_taau.limit(&req_hi).sky.render_scale - 1.0).abs() < 1e-6);

        // Medium (`NONE`) shader sources omit all SSAA helpers completely.
        with_shader_features(ShaderFeatures::NONE, || {
            let common = look_common_source();
            assert!(common.contains("const SF_SSAA: bool = false;"));
            assert!(common.contains("const SF_PROCEDURAL_AA: bool = false;"));
            let resolve = crate::sky::resolve_source(&common);
            assert!(!resolve.contains("fn rs_mitchell("));
            assert!(!resolve.contains("var ssaa_on ="));
            assert!(!resolve.contains("fn resolve_fs_pre_aa("));
        });
    }

    #[test]
    fn ssaa_resolve_and_depth_downsample_validate_wgsl_and_msl() {
        validate_msl("taau_depth_upsample(ssaa)", TAAU_DEPTH_UPSAMPLE_WGSL);
        validate_msl("cmaa2", &cmaa2::shader_source());

        // Validate every SSAA resolve permutation in Naga + macOS MSL.
        let perms = [
            ("ssaa_only", ShaderFeatures { ssaa: true, ..ShaderFeatures::NONE }),
            ("ssaa+taa_polish", ShaderFeatures { ssaa: true, taa_polish: true, ..ShaderFeatures::NONE }),
            (
                "ssaa+tsr+mv",
                ShaderFeatures { ssaa: true, tsr: true, taau: true, taa_polish: true, motion_vectors: true, ..ShaderFeatures::NONE },
            ),
            (
                "ssaa+tsr+drs+cam+glass+esc",
                ShaderFeatures {
                    ssaa: true,
                    tsr: true,
                    drs: true,
                    taau: true,
                    taa_polish: true,
                    motion_vectors: true,
                    camera: true,
                    camera_bits: crate::cine_post::CAM_BIT_RESOLVE,
                    glass_reproject: true,
                    escalators: true,
                    ..ShaderFeatures::NONE
                },
            ),
            (
                "ssaa+photo+air+haze",
                ShaderFeatures {
                    ssaa: true,
                    photo_tonemap: true,
                    cinematic: true,
                    air_lens: true,
                    far_haze: true,
                    ..ShaderFeatures::ALL
                },
            ),
        ];
        for (label, f) in perms {
            with_shader_features(f, || {
                let common = look_common_source();
                let resolve = crate::sky::resolve_source(&common);
                assert!(resolve.contains("fn rs_mitchell("), "{label}: must include Mitchell kernel");
                assert!(resolve.contains("var ssaa_on ="), "{label}: must include ssaa_on");
                validate_msl(&format!("sky_resolve({label})"), &resolve);
            });
        }
    }

    #[test]
    fn house_cycles_pbr_defaults_kill_switch_and_shader_parity() {
        let def = LookOptions::default();
        assert!(!def.house_cycles_pbr, "LookOptions::default must keep house_cycles_pbr off");
        assert!(!ShaderFeatures::ALL.house_cycles_pbr, "ShaderFeatures::ALL must keep house_cycles_pbr off");
        assert!(!ShaderFeatures::NONE.house_cycles_pbr, "ShaderFeatures::NONE must keep house_cycles_pbr off");
        assert!(!ShaderFeatures::of(&def, false, false, false).house_cycles_pbr);

        let on_opt = LookOptions { house_cycles_pbr: true, ..def };
        let on_sf = ShaderFeatures::of(&on_opt, false, false, false);
        assert!(on_sf.house_cycles_pbr);
        assert!(on_sf.interior_volumes_active(), "house_cycles_pbr activates interior_volumes");
        assert!(!ShaderFeatures::NONE.limit(&on_opt).house_cycles_pbr);
        assert!(on_sf.limit(&on_opt).house_cycles_pbr);

        // Atomic enterable toggle defaults true and round-trips cleanly.
        assert!(crate::enterable::house_cycles_pbr());
        crate::enterable::set_house_cycles_pbr(false);
        assert!(!crate::enterable::house_cycles_pbr());
        crate::enterable::set_house_cycles_pbr(true);
        assert!(crate::enterable::house_cycles_pbr());

        // When off, zero house_cycles_pbr markers remain in any shader source.
        for base in [ShaderFeatures::NONE, ShaderFeatures::ALL] {
            let f = ShaderFeatures { rt_gi: true, rt_reflect: true, uv0_maps: true, interior_volumes: true, ..base };
            with_shader_features(f, || {
                for (label, src) in [
                    ("city-general", city_shader_source_class(CITY_GENERAL)),
                    ("city-blend", city_shader_source_blend()),
                    ("rt-reflect", crate::rt_reflect::shader_source()),
                    ("rt-composite", crate::rt_composite::shader_source()),
                ] {
                    assert!(!src.contains("LK_HOUSE_CYCLES_PBR"), "{label}: leaked LK_HOUSE_CYCLES_PBR when off");
                    assert!(!src.contains("hc_coat"), "{label}: leaked hc_coat when off");
                    assert!(!src.contains("hc_uv4k"), "{label}: leaked hc_uv4k when off");
                    assert!(!src.contains("// sf:HOUSE_CYCLES_PBR"), "{label}: unresolved sf directive");
                }
            });
        }
    }

    #[test]
    fn house_cycles_pbr_validates_all_shaders_in_naga_and_msl() {
        let perms = [
            (
                "off_baseline",
                ShaderFeatures {
                    house_cycles_pbr: false,
                    interior_volumes: true,
                    uv0_maps: true,
                    aaa_buildings: AAA_ALL,
                    rt_gi: true,
                    rt_reflect: true,
                    rt_shadows: true,
                    rt_refine: true,
                    ..ShaderFeatures::NONE
                },
            ),
            (
                "on_minimal",
                ShaderFeatures {
                    house_cycles_pbr: true,
                    rt_gi: true,
                    rt_reflect: true,
                    ..ShaderFeatures::NONE
                },
            ),
            (
                "on_uv0_aaa_rt",
                ShaderFeatures {
                    house_cycles_pbr: true,
                    interior_volumes: true,
                    uv0_maps: true,
                    aaa_buildings: AAA_ALL,
                    rt_gi: true,
                    rt_reflect: true,
                    rt_shadows: true,
                    rt_refine: true,
                    surface_lighting: true,
                    ..ShaderFeatures::NONE
                },
            ),
            (
                "on_with_supermarket_and_enclosed",
                ShaderFeatures {
                    house_cycles_pbr: true,
                    interior_volumes: true,
                    supermarket: true,
                    interior_pbr: true,
                    uv0_maps: true,
                    aaa_buildings: AAA_ALL,
                    rt_gi: true,
                    rt_reflect: true,
                    rt_shadows: true,
                    rt_refine: true,
                    enclosed_light: true,
                    surface_lighting: true,
                    ..ShaderFeatures::ALL
                },
            ),
        ];

        for (label, f) in perms {
            with_shader_features(f, || {
                let general = city_shader_source_class(CITY_GENERAL);
                let street = city_shader_source_class(CITY_STREET);
                let landmark = city_shader_source_class(CITY_LANDMARK);
                let glass = city_shader_source_class(CITY_GLASS);
                let special = city_shader_source_class(CITY_SPECIAL);
                let blend = city_shader_source_blend();
                let probe = city_shader_source_probe();
                let wire = city_shader_source_wire();
                let rt_refl = crate::rt_reflect::shader_source();
                let rt_comp = crate::rt_composite::shader_source();
                let props = crate::props::prop_draw_source();

                assert_eq!(general.contains("const LK_HOUSE_CYCLES_PBR: bool = true;"), f.house_cycles_pbr, "{label}: CITY_GENERAL");
                assert_eq!(general.contains("hc_coat"), f.house_cycles_pbr, "{label}: CITY_GENERAL hc_coat");
                assert_eq!(general.contains("hc_uv4k"), f.house_cycles_pbr && (f.uv0_maps || f.supermarket || f.park_aaa), "{label}: CITY_GENERAL hc_uv4k");
                assert!(!props.contains("LK_HOUSE_CYCLES_PBR"), "{label}: props must strip HOUSE_CYCLES_PBR");

                let rt_gi_src = crate::rt_gi::shader_source();
                let dof_src = crate::dof::shader_source();
                if f.house_cycles_pbr {
                    for (cls_name, cls_src) in [
                        ("street", &street),
                        ("landmark", &landmark),
                        ("glass", &glass),
                        ("special", &special),
                        ("blend", &blend),
                        ("probe", &probe),
                        ("wire", &wire),
                    ] {
                        assert!(cls_src.contains("const LK_HOUSE_CYCLES_PBR: bool = false;"), "{label}/{cls_name}: must fold LK_HOUSE_CYCLES_PBR false");
                    }
                    assert!(rt_comp.contains("hc_glaze_f"), "{label}: rt_composite glaze hook");
                    assert!(rt_refl.contains("hc_r_lim"), "{label}: rt_reflect vertical glazed gate");
                    assert!(rt_gi_src.contains("hc_in_iv"), "{label}: rt_gi indoor bounce boost");
                    assert!(dof_src.contains("dof.cfg.w > 1.5"), "{label}: dof indoor foreground gate");
                } else {
                    assert!(!rt_gi_src.contains("hc_in_iv"), "{label}: rt_gi leaked hc_in_iv when off");
                    assert!(!dof_src.contains("dof.cfg.w > 1.5"), "{label}: dof leaked indoor gate when off");
                }

                for (name, src) in [
                    ("city-general", general),
                    ("city-street", street),
                    ("city-landmark", landmark),
                    ("city-glass", glass),
                    ("city-special", special),
                    ("city-blend", blend),
                    ("city-probe", probe),
                    ("city-wire", wire),
                    ("rt-composite", rt_comp),
                    ("dof", dof_src),
                    ("props", props),
                ] {
                    validate_msl(&format!("house_cycles_pbr/{label}/{name}"), &src);
                }
                // `rt-reflect` and `rt-gi` use hardware `ray_query`, which requires MSL >= 2.4.
                for (rt_name, rt_src) in [("rt-reflect", &rt_refl), ("rt-gi", &rt_gi_src)] {
                    let rt_m = naga::front::wgsl::parse_str(rt_src)
                        .unwrap_or_else(|e| panic!("house_cycles_pbr/{label}/{rt_name}: {}", e.emit_to_string(rt_src)));
                    let rt_info = naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
                        .validate(&rt_m)
                        .unwrap_or_else(|e| panic!("house_cycles_pbr/{label}/{rt_name}: {}", e.emit_to_string(rt_src)));
                    #[cfg(target_os = "macos")]
                    {
                        let mut opts = naga::back::msl::Options::default();
                        opts.lang_version = (2, 4);
                        let _ = naga::back::msl::write_string(&rt_m, &rt_info, &opts, &naga::back::msl::PipelineOptions::default())
                            .unwrap_or_else(|e| panic!("house_cycles_pbr/{label}/{rt_name} MSL 2.4 translation failed: {e:?}"));
                    }
                    #[cfg(not(target_os = "macos"))]
                    let _ = rt_info;
                }
            });
        }
    }

    #[test]
    fn metalfx_features_rcas_and_pre_aa_resolve_validate_wgsl_and_msl() {
        let sky_def = crate::sky::SkyOptions::default();
        let sky_off = crate::sky::SkyOptions::off();
        let look_def = LookOptions::default();
        assert!(!sky_def.metalfx && !sky_off.metalfx);
        assert_eq!(P5_BIT_METALFX, 1 << 12);
        assert!(crate::sky::SkyOptions { metalfx: true, ..sky_off }.any_post());
        assert!(crate::sky::SkyOptions { metalfx: true, ..sky_off }.needs_post_hdr());

        for f in [ShaderFeatures::ALL, ShaderFeatures::NONE] {
            assert!(!f.metalfx);
        }
        let med = ShaderFeatures::of(&look_def, false, false, false);
        assert!(!med.metalfx);

        let mfx = ShaderFeatures::of(
            &LookOptions {
                sky: crate::sky::SkyOptions { metalfx: true, ..sky_def },
                ..look_def
            },
            false,
            false,
            false,
        );
        assert!(mfx.metalfx && mfx.taau && mfx.drs && mfx.ssaa && mfx.motion_vectors && mfx.taa_polish);

        // `limit` keeps MetalFX live when started with metalfx, tsr, or taa_polish, and off on NONE.
        let want_mfx = LookOptions { sky: crate::sky::SkyOptions { metalfx: true, ..sky_def }, ..look_def };
        assert!(!ShaderFeatures::NONE.limit(&want_mfx).sky.metalfx);
        assert!(ShaderFeatures { tsr: true, ..ShaderFeatures::NONE }.limit(&want_mfx).sky.metalfx);
        assert!(ShaderFeatures { taa_polish: true, ..ShaderFeatures::NONE }.limit(&want_mfx).sky.metalfx);
        assert!(ShaderFeatures { metalfx: true, ..ShaderFeatures::NONE }.limit(&want_mfx).sky.metalfx);

        // Validate `sky_resolve.wgsl` (`resolve_fs_pre_aa`) and `look_post.wgsl` (gentle MetalFX RCAS)
        // across MetalFX feature permutations in Naga + macOS MSL.
        let perms = [
            ("metalfx_only", ShaderFeatures { metalfx: true, ..ShaderFeatures::NONE }),
            (
                "metalfx+mv+drs+rcas",
                ShaderFeatures {
                    metalfx: true,
                    taau: true,
                    drs: true,
                    ssaa: true,
                    taa_polish: true,
                    motion_vectors: true,
                    rcas: true,
                    ..ShaderFeatures::NONE
                },
            ),
            (
                "metalfx+tsr+drs+cam+glass",
                ShaderFeatures {
                    metalfx: true,
                    tsr: true,
                    drs: true,
                    taau: true,
                    ssaa: true,
                    taa_polish: true,
                    motion_vectors: true,
                    rcas: true,
                    camera: true,
                    camera_bits: crate::cine_post::CAM_BIT_RESOLVE,
                    glass_reproject: true,
                    ..ShaderFeatures::NONE
                },
            ),
        ];
        for (label, f) in perms {
            with_shader_features(f, || {
                let common = look_common_source();
                assert!(common.contains("const SF_METALFX: bool = true;"), "{label}");
                let resolve = crate::sky::resolve_source(&common);
                assert!(resolve.contains("fn resolve_fs_pre_aa("), "{label}: must expose resolve_fs_pre_aa");
                validate_msl(&format!("sky_resolve({label})"), &resolve);
                let post = format!("{common}\n{}\n{}\n{}", DISPLAY_SHADER, camera_wgsl(), crate::wgsl!("look_post.wgsl"));
                validate_msl(&format!("look_post({label})"), &post);
            });
        }
    }

    #[test]
    fn z_stabilize_rank_hierarchy_and_shaders_validate_in_naga_and_msl() {
        // Default `LookOptions`, `ShaderFeatures::NONE`, and `ShaderFeatures::ALL` keep `z_stabilize` ON
        // across every quality tier; `--no-z-stabilize` compiles it out cleanly.
        let def = LookOptions::default();
        assert!(def.z_stabilize);
        assert!(ShaderFeatures::NONE.z_stabilize && ShaderFeatures::ALL.z_stabilize);
        let f_off = ShaderFeatures::of(&LookOptions { z_stabilize: false, ..def }, false, false, false);
        assert!(!f_off.z_stabilize);
        assert!(!f_off.limit(&LookOptions { z_stabilize: true, ..def }).z_stabilize);
        assert!(ShaderFeatures::NONE.limit(&LookOptions { z_stabilize: true, ..def }).z_stabilize);
        assert!(!ShaderFeatures::NONE.limit(&LookOptions { z_stabilize: false, ..def }).z_stabilize);

        // Mathematical contract matching `look_common.wgsl` (`ZSTAB_MAX_RANK = 8`, `ZSTAB_RANK_STEP = 4.5e-5`,
        // `ZSTAB_SLOT_STEP = 1.2e-6`): higher rank strictly beats lower rank across all 32 slots,
        // every distinct slot within a rank separates by >= 10 Depth32Float ULPs, and reversed-Z
        // depths stay strictly inside [0, 1] (zero near/far plane clipping).
        const MAX_RANK: u32 = 8;
        const RANK_STEP: f32 = 4.5e-5;
        const SLOT_STEP: f32 = 1.2e-6;
        let back_eps = |rank: u32, slot: u32| -> f32 {
            (MAX_RANK - rank.min(MAX_RANK)) as f32 * RANK_STEP + (slot & 31) as f32 * SLOT_STEP
        };
        for r in 0..MAX_RANK {
            let best_lower = 1.0 - back_eps(r, 0);
            let worst_higher = 1.0 - back_eps(r + 1, 31);
            assert!(worst_higher > best_lower, "rank {} slot 31 must strictly beat rank {} slot 0", r + 1, r);
        }
        for s in 0..31u32 {
            let z0 = 1.0 - back_eps(5, s);
            let z1 = 1.0 - back_eps(5, s + 1);
            assert!(z0 > z1 && (z0 - z1) >= 1.0e-6, "adjacent slots must separate cleanly: s={s}");
        }
        assert!(back_eps(0, 31) < 5.0e-4 && back_eps(MAX_RANK, 0) == 0.0);

        // Validate every shader touched by `SF_Z_STABILIZE` in Naga + macOS MSL both OFF and ON.
        for (label, f) in [
            ("z_stabilize_off", ShaderFeatures { z_stabilize: false, ..ShaderFeatures::NONE }),
            ("z_stabilize_on", ShaderFeatures::NONE),
            ("z_stabilize_on_soft", ShaderFeatures { z_stabilize: true, soft_shadows: true, ..ShaderFeatures::ALL }),
        ] {
            with_shader_features(f, || {
                let common = look_common_source();
                let want = format!("const SF_Z_STABILIZE: bool = {};", f.z_stabilize);
                assert!(common.contains(&want), "{label}: missing {want}");
                let city = city_shader_source();
                validate_msl(&format!("city({label})"), &city);
                let far = city_shader_source_far();
                validate_msl(&format!("city_far({label})"), &far);
            });
        }
    }
}
