//! the sea, on the GPU-driven path (see native/README.md "Water").
//!
//! Per frame, when attached and on (`Renderer::water_active`):
//!
//! 1. **Patch cull** (`water_cull.wgsl`): one invocation per patch of the
//!    camera-following grid; frustum,
//!    terrain extent, "wholly over land" from the shore field's max pyramid,
//!    and with occlusion on the city's hierarchical-Z test inside the city's
//!    own pyramid pass (the water is never drawn into that depth: a receiver,
//!    not an occluder). Survivors are listed for ONE instanced indirect draw
//!    (its instance count written by the cull), so the sea needs no
//!    multi-draw-indirect-count and draws on every adapter.
//! 2. **FFT** (`water_fft.wgsl`, two dispatches), only while water within
//!    `GATE_NEAR_M` was drawn in the last `SEEN_HOLD_FRAMES` frames (the cull's
//!    counters, read back without waiting).
//! 3. **Copy** of the HDR frame (the refracted bottom and the mirror read it),
//!    same condition.
//! 4. **Water pass** after the late city pass: depth tested against (and
//!    reading) the opaque depth, never writing it; `fs_copy`, or `fs_blend`
//!    when no copy was taken this frame; nothing when every water point lies
//!    past the range fog's far end (it would draw the fog colour the fogged
//!    seabed already shows).
//! 5. The city's glass and the agents' glass are drawn after the water, in
//!    the water pass (they test the read-only depth and never write it).
//!
//! Nothing here loops over objects on the CPU: the CPU writes two uniforms
//! and, every frame, maps one 32-byte counter from two frames back.

use crate::camera::{Camera, frustum_planes};
use bytemuck::{Pod, Zeroable};
use std::sync::Mutex;
use std::sync::atomic::{AtomicU8, AtomicU16, Ordering};

/// Cascade 0 (the 733 m tile: the open-ocean swell) in the bay. The JS draws
/// its Ocean Beach spectrum (Hs 2 m) over all water; the bay along the city
/// front is fetch-limited, and the JS's own bay figure is 0.35 m at its
/// reference wind (water-surface.js `buildSwellField`). Cascades 1-3 (the
/// wind sea) carry Hs 0.215 m here, so the swell keeps 0.14 of its amplitude:
/// sqrt((0.14 x 1.988)^2 + 0.215^2) = 0.35 m. West of the Golden Gate the full
/// spectrum (the same GOLDEN_GATE_X blend as the body water).
pub const BAY_SWELL: f32 = 0.14;
/// The land mask (ocean-open-sea.js `FAR_SHORE_REACH_M`) and its beach form.
pub const MASK_M: f32 = -4.0;
pub const BEACH_MASK_M: f32 = -60.0;
/// Patch box half height: the displaced surface's reach (a storm's
/// Pacific, Hs 4-5 m, crests to about 7 m).
pub const BOX_M: f32 = 8.0;
/// Frames the FFT and copy keep running after the last frame water was seen.
pub const SEEN_HOLD_FRAMES: u64 = 30;
/// Water counts as seen (the FFT and copy run) when a drawn patch is this
/// near: past it the cascades are mostly faded by the footprint and range, a
/// spectrum a few frames stale does not show, and the mirror falls back to the
/// sky and probe (a sliver of the bay down a street 3 km off costs nothing).
pub const GATE_NEAR_M: f32 = 1500.0;
/// The water's shading features (each with its kill switch; all on by default,
/// `LookOptions::water_features`):
/// - `FEAT_BRDF` (`--no-water-brdf`): the slope variance the pixel does not
///   resolve taken from the sea state's own spectrum and the Cox-Munk total
///   (what the cascades lose to the footprint goes to the BRDF, so the far
///   bay keeps its roughness), the Fresnel averaged over the visible facets
///   (Bruneton et al. 2010) and a Beckmann sun lobe of that variance.
/// - `FEAT_BODY` (`--no-water-body`): the water-leaving radiance from the
///   bay's and the coast's inherent optical properties (eo-water `optics`
///   `deep_rrs`) under the irradiance the city is lit with.
/// - `FEAT_FOAM` (`--no-water-foam-cover`): whitecaps cover what the
///   Monahan and O'Muircheartaigh fit gives (eo-water `FOAM_OVER_TOTAL`), and
///   a pixel that spans several foam texels shows their mean, not one texel.
/// - `FEAT_INSTANCED` (`--no-water-instanced`): the pass draws on an adapter
///   without multi-draw-indirect-count (its patches are one instanced
///   indirect draw); off, it needs the count as before, and without it the
///   flat sea quad draws.
/// - `FEAT_GLINT` (`--no-water-glint`): the sun's glints counted per pixel
///   (a Poisson count of the facets that mirror the sun's disc, from the
///   slope distribution), so the glitter path tapers and feathers by itself
///   and merges into a sheen far off; each pixel's glint held under a
///   screen-referred ceiling (no fireflies) and the water's output kept finite.
/// - `FEAT_TURBID` (`--no-water-turbid`): the body's reflectance and
///   attenuation integrated over the visible spectrum for the bay's sediment
///   (eo-water `BAY_TURBID_IOP`) and the coast.
/// - `FEAT_SHORE` (`--no-water-shore`): the shoreline contact: the waterline
///   fades over the last decimetres of column, foam lines where the water
///   meets a wall, a pier or a pile, the water darkened against them.
/// - `FEAT_FOAM_LIT` (`--no-water-foam-lit`): whitecaps as lit, lacy foam
///   (a coverage-threshold dissolve of bubble cells, wind-aligned residual
///   streaks, each crest its own size) at measured foam albedo under the
///   light the city is lit with.
/// - `FEAT_PPR` (`--no-water-ppr`): the frame's own geometry projected across
///   the sea plane (pixel-projected reflection), so the bridge decks, cables
///   and the skyline stand in the water; the march stays for what it misses.
/// - `FEAT_WIND` (`--no-water-wind-texture`): cat's-paw gust patches, the
///   tidal current's rough water through the Golden Gate and a rotated
///   re-read of the chop cascade against the wind's ribbons.
/// - `FEAT_GRAZE` (`--no-water-grazing`): the sky reflection integrated over
///   the unresolved facets the eye sees (each tilt's own Fresnel and sky), so
///   a grazing view's far water mirrors the bright low sky as it should.
/// - `FEAT_BASIN` (`--no-basin-chop`): the chop under 7 m runs up to walls
///   where the shore is not a beach (harbour basins, seawalls, piers), not
///   only past the open sea's 50 m hand-off, so the moored boats there ride it.
/// - `FEAT_HULLS` (`--no-dry-hulls`): the sea is not drawn inside the floating
///   hulls near the camera (below their deck line, within their waterplane), so
///   a wave over a boat's waterline does not show in its cockpit or on its deck.
/// - `FEAT_FOAM_LACE` (`--no-water-foam-lace`): fluid-advected multi-scale
///   reticulated ocean foam and surf lace (512² mipmapped procedural RGBA foam
///   atlas), two-layer optical depth (subsurface cyan/turquoise aerated bubble
///   plumes under bright 3D micro-relief surface foam), and clean separation of
///   open-ocean whitecaps from beach surf bores.
/// - `FEAT_AERIAL_OCEAN` (`--no-aerial-ocean`): multi-weather aerial & coastal
///   ocean look-dev (de-tiled whitecap cascades + macro squall modulation +
///   Langmuir wind rows, non-sawtooth long-crested surf, smooth foreshore wet
///   sand contours, natural coastal surf-zone silt plumes, projected-space NDF
///   specular AA & confetti-free aerial sun glints, aerial Pacific swell / rain
///   wind-gust readability, and altitude-aware night bridge/skyline reflections).
pub const FEAT_BRDF: u32 = 1;
pub const FEAT_BODY: u32 = 2;
pub const FEAT_FOAM: u32 = 4;
pub const FEAT_INSTANCED: u32 = 8;
pub const FEAT_GLINT: u32 = 16;
pub const FEAT_TURBID: u32 = 32;
pub const FEAT_SHORE: u32 = 64;
pub const FEAT_FOAM_LIT: u32 = 128;
pub const FEAT_PPR: u32 = 256;
pub const FEAT_WIND: u32 = 512;
pub const FEAT_GRAZE: u32 = 1024;
/// (basin chop, `--no-basin-chop`) the short chop (cascades 2 and 3) runs up to
/// walls wherever the shore is not a beach (water.wgsl `w_cascade_ramp`; the
/// physics' twin is eo-water `sea::shore_gains`, which reads the same switch).
pub const FEAT_BASIN: u32 = 2048;
/// (dry hulls, `--no-dry-hulls`) the sea is not drawn inside the floating hulls
/// near the camera (water.wgsl `w_in_hull`, the hulls `WaterGpu::set_hulls` is given).
pub const FEAT_HULLS: u32 = 4096;
/// (photoreal foam lace, `--no-water-foam-lace`) fluid-advected multi-scale
/// reticulated foam atlas, 2-layer subsurface turquoise aeration, 3D foam
/// micro-relief lighting, and open-ocean whitecap separation from beach surf.
pub const FEAT_FOAM_LACE: u32 = 8192;
/// (aerial & multi-weather ocean cinematography, `--no-aerial-ocean`) de-tiled
/// FFT whitecap cascades + Langmuir wind streaks, non-sawtooth surf crests,
/// smooth foreshore wet sand contours, organic coastal silt plumes, NDF
/// specular AA, aerial swell & rain contrast, and altitude-aware night columns.
pub const FEAT_AERIAL_OCEAN: u32 = 16384;
// Opt-in. Both the surf strip and the sea compile this bit into their pipelines.
const FEAT_PROFILES: u32 = 32768;
/// Close-up bubble caps, opt-in until the visual review.
pub const FEAT_BUBBLES: u32 = 65536;
/// --water-gi uses the active native radiance cache on sea and surf. Off by default.
pub const FEAT_WATER_GI: u32 = 1 << 17;
mod foam_cells;
mod irradiance;
pub mod near_fine; // (`--sea-near-fine`) the near patches' finer pyramid test
mod projected;
mod ppr_evidence;
mod receiver_mask;
pub use receiver_mask::WaterMask;
pub use ppr_evidence::Candidate as WaterPprCandidate;
pub const FEAT_ALL: u32 = FEAT_BRDF | FEAT_BODY | FEAT_FOAM | FEAT_INSTANCED | FEAT_GLINT | FEAT_TURBID | FEAT_SHORE | FEAT_FOAM_LIT | FEAT_PPR | FEAT_WIND | FEAT_GRAZE | FEAT_BASIN | FEAT_HULLS | FEAT_FOAM_LACE | FEAT_AERIAL_OCEAN;

/// (dry hulls) The most floating hulls the sea knows each frame (the nearest the camera).
pub const HULLS: usize = 16;

/// (dry hulls) One floating hull as the sea's fragments test it (water.wgsl `WHull`):
/// its waterline's middle in the world and its deck line, its turn, its
/// waterline's ends and half-beams in its own frame (eo-props `boats::HullForm`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
pub struct GpuHull {
    /// xyz the waterline's middle (world), w the deck line over the waterline (m).
    pub pos: [f32; 4],
    /// The body's turn, body to world (quaternion x, y, z, w).
    pub rot: [f32; 4],
    /// x, y the waterline's stern and bow ends (body z, m), z the draft (m), w a radius
    /// (from `pos`, m) past which no point is inside.
    pub ends: [f32; 4],
    /// The waterline's half-beam at its 9 evenly spaced stations from `ends.x` to `ends.y`.
    pub beam: [[f32; 4]; 3],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct HullsUniform {
    n: [u32; 4],
    hulls: [GpuHull; HULLS],
}

/// The cull's counters: drawn, in the frustum, land, occluded, nearest drawn (m), pad.
const COUNT_BYTES: u64 = 32;
/// Under the cinematic look (stage L5) the sea's reach (water_common.wgsl
/// `wg_reach`) runs this much further south too, as it does west, north and
/// east: the South Bay and the Pacific off the peninsula are the sea's, the
/// peninsula's land hides it by depth (`set_south_reach`).
pub const CINEMATIC_SOUTH_REACH_M: f32 = 60_000.0;
/// Under the cinematic look (stage L5) the sea pass stands down for distance
/// past this view depth (all its water at least this far: a camera 3.5 km or
/// more up), and the far layer draws the water in its place, inside the city
/// grid too (farshore.wgsl `fs_vs`, the sheet). The fog in use (2e7 m with
/// the volume's aerial perspective) alone would never skip it: from the
/// overview's 8 km the sea pass then cost 1.1 ms of GPU at high (15.6 ->
/// 16.7 ms, over the tier's 16.6), for waves no pixel resolves up there.
pub const CINEMATIC_SEA_LOD_M: f32 = 3_000.0;

/// All water is past the fog's far end (`fog_far`, view depth): a point in the
/// frustum lies within the half-diagonal angle of the view axis, so its view
/// depth (what the range fog reads) is at least its distance times that
/// angle's cosine, and no water is nearer than the camera's height over the
/// displaced surface. When even that bound is past the fog's far end every
/// water pixel would be the fog colour, which the fogged seabed behind it
/// already is: the sea pass draws nothing (`update`).
pub fn sea_fogged(cam: &Camera, fog_far: f32) -> bool {
    let sea = eo_water::tide::sea_y() as f32; // mean sea level, plus the tide with `--real-tide`
    let half_diag = ((cam.fov_y_deg.to_radians() * 0.5).tan() * (1.0 + cam.aspect * cam.aspect).sqrt()).atan();
    (cam.eye.y - sea - BOX_M).max(0.0) * half_diag.cos() >= fog_far
}

/// After them in the same buffer, the sea's one DrawIndexedIndirect (its
/// instance count the patches drawn, counted by the cull), then pad.
const DRAW_ARGS_OFFSET: u64 = 32;
const COUNT_BUF_BYTES: u64 = 64;

const PATCH_COUNT: u32 = eo_water::grid::PATCHES * eo_water::grid::PATCHES;
const N: u32 = eo_water::spectrum::N as u32;
const CASCADES: u32 = eo_water::spectrum::CASCADES as u32;
/// FFT steps one frame may run (the capture warm-up of the foam), and
/// their parameter slots (a dynamic offset each).
const MAX_STEPS: usize = 48;
const STEP_STRIDE: u64 = 256;
/// the warm-up a capture runs when its clock or sea changes: the foam
/// built from nothing over this many seconds in `MAX_STEPS` steps, so a still
/// frame is a function of its clock and sea alone.
const WARM_S: f64 = 12.0;
/// (sea ease) a new plan's sea settles in over seconds: each frame the drawn
/// spectrum and the plan's numbers move 1 - exp(-dt / tau) of the way to the
/// new plan's, and after `SEA_EASE_SPAN_S` (five tau: 0.7 % left) take them
/// outright. Without it the sea jumped between two frames, up to a quarter of
/// the bay's wave height on a 5-minute step of a clear afternoon and every
/// second or two in gusty rain (the wind's 0.5 m/s steps). The span is far
/// shorter than the plans' spacing (5 game minutes), so the sea is never far
/// behind its plan. The boats' physics reads the plan itself (eo-app
/// `boats.rs`), so for those seconds it floats them on the plan's sea, a few
/// per cent off the drawn one.
const SEA_EASE_TAU_S: f64 = 3.0;
const SEA_EASE_SPAN_S: f64 = 5.0 * SEA_EASE_TAU_S;
/// `--no-sea-ease`: a new plan's sea drawn from its first frame, as before.
pub const SEA_EASE_SWITCH: &str = "--no-sea-ease";
/// 0 off, 1 on, 2 not yet read from the command line.
static SEA_EASE: AtomicU8 = AtomicU8::new(2);

/// (sea ease) on unless `--no-sea-ease` was given (`set_sea_ease` overrides, for tests and tools).
pub fn sea_ease_on() -> bool {
    match SEA_EASE.load(Ordering::Relaxed) {
        2 => {
            let on = !std::env::args().any(|a| a == SEA_EASE_SWITCH);
            SEA_EASE.store(on as u8, Ordering::Relaxed);
            on
        }
        v => v == 1,
    }
}

pub fn set_sea_ease(on: bool) {
    SEA_EASE.store(on as u8, Ordering::Relaxed);
}

/// Opt in to matching current water depth with previous-frame colour.
pub const WATER_REPROJECTION_SWITCHES: &[&str] = &["--water-reprojection", "--no-water-reprojection"];

pub fn water_reprojection_in(args: impl IntoIterator<Item = impl AsRef<str>>) -> bool {
    args.into_iter()
        .filter_map(|s| match s.as_ref() {
            "--water-reprojection" => Some(true),
            "--no-water-reprojection" => Some(false),
            _ => None,
        })
        .last() == Some(true)
}

/// Last switch wins. Read when building the shader and reporting the bench configuration.
pub fn water_reprojection_from_args() -> bool {
    water_reprojection_in(std::env::args())
}

/// (water-look, `--dive-meter`) how far under mean sea level the eye must be for
/// the dive's meter to set the exposure. INFERRED: below the troughs of the
/// bay's chop and a calm day's swell at the eye, so a swimmer at the surface
/// keeps the in-air meter; the adaptation eases the change either way.
pub const DIVE_METER_DEPTH_M: f32 = 0.3;

/// The underwater light-and-effects switches this crate reads from the command
/// line (eo-app accepts them), one bit of `uw_fx_on` each, in this order:
/// `--no-caustic-detile` (the bed's caustics from the ripple cascade alone,
/// repeating every 9.7 m), `--no-dive-shade` (the sun's shadow and the sky
/// under a deck or a hull taken where the light enters above the eye, not above
/// each lit point), `--no-dive-cloud-shadow` (the cloud decks' shadow likewise),
/// `--no-silt-patches` (suspended grains evenly spread), `--no-waterline-meniscus`
/// (the waterline across the lens a hard edge). The silt patches are opt-in
/// (`UNDERWATER_FX_OPT_IN`): matched clips showed them as a haze level that
/// changes with the place, not as patches, so they are not a default yet.
/// The water-look track's five (each off unless its `--<name>` is given, off
/// again with `--no-<name>`; underwater.wgsl `UW_RADIANCE`, `UW_METER`,
/// `UW_MOTES`, `UW_SHAFTS`; eo-water `dive`): `--dive-radiance` (the bay's
/// measured murk and the in-water light by view direction), `--dive-meter`
/// (under water the exposure set from the modelled light, not the scene
/// meter's reading of the frame before the water), `--dive-motes` (suspended
/// flocs and marine snow near the eye), `--dive-shafts` (the sun's shafts
/// through the wave focus and the canopy's gaps), `--sea-clarity` (the open
/// Pacific's water by the season and the sea state).
pub const UNDERWATER_FX_SWITCHES: &[&str] = &["--no-caustic-detile", "--no-dive-shade", "--no-dive-cloud-shadow", "--no-silt-patches", "--no-waterline-meniscus", "--no-dive-radiance", "--no-dive-meter", "--no-dive-motes", "--no-dive-shafts", "--no-sea-clarity", "--no-capillary-filter", "--no-inland-dive"];
const UNDERWATER_FX_BITS: [u16; 12] = [UW_FX_CAUSTIC_DETILE, UW_FX_SHADE, UW_FX_CLOUD_SHADOW, UW_FX_SILT_PATCHES, UW_FX_MENISCUS, UW_FX_RADIANCE, UW_FX_METER, UW_FX_MOTES, UW_FX_SHAFTS, UW_FX_SEA_CLARITY, UW_FX_CAPILLARY_FILTER, UW_FX_INLAND_DIVE];
/// The underwater effects that are off unless asked for, and the bit each turns on.
pub const UNDERWATER_FX_OPT_IN: &[&str] = &["--silt-patches", "--dive-radiance", "--dive-meter", "--dive-motes", "--dive-shafts", "--sea-clarity"];
const UNDERWATER_FX_OPT_IN_BITS: [u16; 6] = [UW_FX_SILT_PATCHES, UW_FX_RADIANCE, UW_FX_METER, UW_FX_MOTES, UW_FX_SHAFTS, UW_FX_SEA_CLARITY];
pub const UW_FX_CAUSTIC_DETILE: u16 = 1;
pub const UW_FX_SHADE: u16 = 2;
pub const UW_FX_CLOUD_SHADOW: u16 = 4;
pub const UW_FX_SILT_PATCHES: u16 = 8;
pub const UW_FX_MENISCUS: u16 = 16;
pub const UW_FX_RADIANCE: u16 = 32;
pub const UW_FX_METER: u16 = 64;
pub const UW_FX_MOTES: u16 = 128;
pub const UW_FX_SHAFTS: u16 = 256;
pub const UW_FX_SEA_CLARITY: u16 = 512;
pub const UW_FX_CAPILLARY_FILTER: u16 = 1024;
pub const UW_FX_INLAND_DIVE: u16 = 2048;
/// A concurrent first read must never overwrite a tool's explicit settings.
static UW_FX: std::sync::LazyLock<AtomicU16> = std::sync::LazyLock::new(|| {
    let args: Vec<String> = std::env::args().collect();
    AtomicU16::new(underwater_mask(&args))
});

fn underwater_mask(args: &[String]) -> u16 {
    let mut v = UNDERWATER_FX_SWITCHES.iter().zip(UNDERWATER_FX_BITS)
        .filter(|(s, _)| !args.iter().any(|a| a == *s))
        .fold(0, |m, (_, b)| m | b);
    for (name, b) in UNDERWATER_FX_OPT_IN.iter().zip(UNDERWATER_FX_OPT_IN_BITS) {
        if !args.iter().any(|a| a == name) {
            v &= !b;
        }
    }
    v
}

/// Use the same opt-ins and explicit exclusions as the first render.
pub fn underwater_options(args: &[String]) -> impl Iterator<Item = (&'static str, bool)> {
    let mask = underwater_mask(args);
    UNDERWATER_FX_SWITCHES.iter().zip(UNDERWATER_FX_BITS)
        .map(move |(off, bit)| (&off[5..], mask & bit != 0))
}

/// Whether an underwater effect (`UW_FX_*`) is on: each is unless its switch
/// was given, but an opt-in one (`UNDERWATER_FX_OPT_IN`) only with its own.
pub fn uw_fx_on(bit: u16) -> bool {
    UW_FX.load(Ordering::Relaxed) & bit != 0
}

/// `EO_UW_DEBUG` (0 off): the submerged camera draws a term instead of the
/// frame. 1: the bed's caustic focus (grey, 0.4 x the factor, before any blur);
/// 2: the light's entries (r the sightline's sun, g its sky, b the bed's sun).
fn uw_debug() -> u32 {
    std::env::var("EO_UW_DEBUG").ok().and_then(|v| v.parse().ok()).unwrap_or(0)
}

/// Set an underwater effect on or off (tests and tools).
pub fn set_uw_fx(bit: u16, on: bool) {
    if on {
        UW_FX.fetch_or(bit, Ordering::Relaxed);
    } else {
        UW_FX.fetch_and(!bit, Ordering::Relaxed);
    }
}
/// the spray's slots (quads) and the wind (m/s) it starts at.
const SPRAY_SLOTS: u32 = 1536;
const SPRAY_WIND_MS: f32 = 9.0;
/// the derivative layers carry one level (a mip chain was tried and
/// dropped: 8 dispatches over 36 tracked subresources a frame, a suspect in the
/// encoder-finish outliers; the far field reads the plan's cover and the vertex
/// reads cascade 0 at level 0).
const DERIV_MIPS: u32 = 1;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct WaterUniform {
    view_proj: [[f32; 4]; 4],
    inv_view_proj: [[f32; 4]; 4],
    cam: [f32; 4],
    fwd: [f32; 4],
    grid: [f32; 4],
    field: [f32; 4],
    extent: [f32; 4],
    screen: [f32; 4],
    flags: [f32; 4],
    sizes: [f32; 4],
    probe: [f32; 4],
    bay: [f32; 4],
    planes: [[f32; 4]; 6],
    // per cascade, the bay's and the open Pacific's amplitude (water_common.wgsl `wg_cascade_amp`)
    wv_bay: [f32; 4],
    wv_pac: [f32; 4],
    // x U10 bay, y U10 Pacific (m/s), z foam cover bay, w foam cover Pacific (fractions)
    wv_sea: [f32; 4],
    // x storm 0..1, y the sine groundswell's gain (0: the spectrum carries the swell), z/w 0
    wv_misc: [f32; 4],
    // per cascade, the GPU spectrum's mean square slope (eo-water Plan `mss_gpu`, before each place's amplitude)
    wv_mss: [f32; 4],
    // (iteration 2) the exposure field's frame: origin x, z, 1 / extent x, z
    wv_expo: [f32; 4],
    // (iteration 2) x the tidal current (m/s, + flood), y the parts on (eo-water switches), z 1 with an exposure field
    wv_gg2: [f32; 4],
    // (iteration 2) per cascade, the wind sea's amplitude on the tidal jet (`doppler_gain`)
    wv_dop: [f32; 4],
    // (iteration 2, exposure) the fetch factors and wind ratios the bay's wind sea is tabulated at
    // (eo-water waves.rs `EXPO_FETCH_NODES`, `EXPO_WIND_NODES`), and per wind node g, fetch node b
    // (at 8 g + b) the bay's amplitude per cascade there (`Plan::expo_amp`)
    wv_xn: [[f32; 4]; 2],
    wv_gn: [[f32; 4]; 2],
    wv_xa: [[f32; 4]; 64],
    // (iteration 3) the extra field's frame (eo-water extra.rs): origin x, z, 1 / extent x, z;
    // the identity (0, 0, 1, 1) without a field
    wv_extra: [f32; 4],
    // x the sea's reach's extra run south (m; `CINEMATIC_SOUTH_REACH_M` under the
    // cinematic look, stage L5, else 0: water_common.wgsl `wg_reach`); y the occupied canopy depth bands;
    // zw the canopy map's lower corner (x, z; ocean_life canopy.wgsl)
    reach: [f32; 4],
    // (water-look) the open Pacific's water as the diver sees it (eo-water `dive::Channels::pack`):
    // c (1/m) with w the visibility (m), b, Kd, and the radiance looking down, level and up per unit Ed
    dive: [[f32; 4]; 6],
    inland: [f32; 4],
    inland_bed: [f32; 4],
    transport: [f32; 4],
    particles: [f32; 4],
    near_water: [[f32; 4]; eo_water::near_water::COUNT],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct FftParams {
    time: f32,
    dt: f32,
    choppiness: f32,
    depth: f32,
    sizes: [f32; 4],
    // water_fft.wgsl `FftParams`
    amp_pac: [f32; 4],
    amp_bay: [f32; 4],
    thr_pac: [f32; 4],
    thr_bay: [f32; 4],
    soft_pac: [f32; 4],
    soft_bay: [f32; 4],
    foam: [f32; 4],
    wind: [f32; 4],
    drift: [f32; 4],
}

/// water_spectrum.wgsl `SpecParams` (eo-water `SpecParamsRaw`).
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct SpecParams {
    sizes: [f32; 4],
    k_lo: [f32; 4],
    k_hi: [f32; 4],
    sa: [[f32; 4]; 3],
    sb: [[f32; 4]; 3],
    lead: [f32; 4],
    misc: [f32; 4],
}

impl From<eo_water::waves::SpecParamsRaw> for SpecParams {
    fn from(r: eo_water::waves::SpecParamsRaw) -> Self {
        Self { sizes: r.sizes, k_lo: r.k_lo, k_hi: r.k_hi, sa: r.sa, sb: r.sb, lead: r.lead, misc: r.misc }
    }
}

/// the sea's inputs (the hour, the weather's wind and severity) or a fixed state.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum SeaInput {
    Weather { hour: f64, wind: [f64; 2], severity: f64 },
    Fixed(eo_water::waves::SeaState),
}

/// What the app hands the water renderer.
pub struct WaterInit<'a> {
    pub data: &'a eo_water::WaterData,
    /// Where water may draw: min x, min z, max x, max z (the terrain grid, as the flat sea).
    pub extent: [f32; 4],
}

#[derive(Clone, Copy, Debug, Default)]
pub struct WaterStats {
    /// Frames the FFT ran / the copy was taken / the water pass drew (of `frames`).
    pub fft_frames: u64,
    pub copy_frames: u64,
    pub frames: u64,
    /// Frames all water lay past the fog's far end (culled, not drawn).
    pub fogged_frames: u64,
    /// The last counters read back: patches drawn, in the frustum, land, occluded.
    pub last_counts: [u32; 4],
    /// The nearest drawn patch in that frame (m; u32::MAX for none).
    pub last_nearest_m: u32,
    pub readbacks: u64,
}

struct Readback {
    buf: wgpu::Buffer,
    /// 0 free, 1 encoded (copy recorded), 2 mapping, 3 mapped
    stage: std::sync::Arc<AtomicU8>,
    frame: u64,
}

struct State {
    frame: u64,
    time: Option<f64>,
    last_time: Option<f64>,
    radius: f64,
    offset: [f64; 2],
    /// The last frame the cull reported a patch drawn (from the readback).
    seen: Option<u64>,
    /// This frame's decisions.
    fft: bool,
    copy: bool,
    fft_ever: bool,
    near_waterline: bool,
    /// (`--water-line`) the sheet draining off the port, and its age this frame (s)
    drain: crate::water_line::Drain,
    drain_age: f64,
    /// All water is past the fog's far end this frame: nothing drawn.
    fogged: bool,
    /// The reach's extra run south (m; 0, or `CINEMATIC_SOUTH_REACH_M` under the cinematic look).
    south_m: f32,
    active: bool,
    always: bool,
    stats: WaterStats,
    /// The readback slot this frame copies into.
    slot: Option<usize>,
    // the sea in force, its plan, and this frame's work
    sea_in: SeaInput,
    sea_key: Option<[i64; 4]>,
    wind_history: eo_water::transport::WindHistory,
    near_water: Option<Box<eo_water::near_water::Surface>>,
    particles: [f32; 4],
    /// (iteration 2) the day of the year the plan was made for (the station's wind by month).
    sea_day: f64,
    /// (water-look) the open Pacific's water for the submerged camera, and the
    /// (day, storm share in twentieths, `--sea-clarity`) it was made for.
    dive_rows: [[f32; 4]; 6],
    dive_key: Option<(i64, i64, bool)>,
    inland_nodes: Option<(f32, [[f32; 3]; 3])>,
    plan: Option<eo_water::waves::Plan>,
    /// The spectrum must be rebuilt on the GPU this frame.
    init: bool,
    /// The foam buffers are cleared before this frame's steps (a warm-up).
    reset_foam: bool,
    /// FFT steps this frame (1, or the warm-up's), and which foam buffer is read first.
    steps: usize,
    foam_flip: usize,
    /// The plan changed since the last warm-up (captures warm up again).
    plan_moved: bool,
    /// A warm-up is due and not yet encoded (a settle runs updates without encoding).
    warm_pending: bool,
    /// what the plan hands the GPU, made once per plan (no per-frame
    /// work but the clock): the FFT step template, the uniform's four vec4, the
    /// spectrum parameters.
    plan_gpu: Option<PlanGpu>,
    /// Active DRS sub-rectangle inside the output-sized HDR/depth targets (`None` when DRS is off).
    active_size: Option<(u32, u32)>,
    /// (sea ease) the plan's numbers as drawn this frame (`plan_gpu` once eased in),
    /// the seconds of easing left, the drawn spectrum not yet the plan's, and
    /// this frame's share for `spectrum_ease` (None: no dispatch).
    shown_gpu: Option<PlanGpu>,
    ease_left_s: f64,
    h0_behind: bool,
    ease_gpu: Option<f32>,
    /// the spray draws this frame (the wind over the water is over 9 m/s).
    spray: bool,
    /// a plan being built off the render thread (the hour or the
    /// weather moved; captures build it in place).
    plan_job: Option<std::thread::JoinHandle<([i64; 4], eo_water::waves::Plan)>>,
    /// the visible foam over the whitecap fit the plans are made with (`FEAT_FOAM`).
    foam_over: f64,
    /// latest floating boat hulls near the camera with tracked velocity & heave (for coupled liquid wake impulses).
    hulls: Vec<TrackedHull>,
    /// water clock timestamp of the last `set_hulls` update (seconds).
    hull_clock: Option<f64>,
}

#[derive(Clone, Copy, Debug)]
struct TrackedHull {
    hull: GpuHull,
    vel: [f32; 3],
    heave: f32,
}

/// a plan's GPU-side numbers.
#[derive(Clone, Copy)]
struct PlanGpu {
    step: FftParams,
    wv: [[f32; 4]; 5],
    spec: SpecParams,
    // (exposure) `Plan::expo_amp`, at 8 g + b
    xa: [[f32; 4]; 64],
}

impl PlanGpu {
    fn of(plan: &eo_water::waves::Plan) -> Self {
        let st = &plan.state;
        let f4 = |v: [f64; 4]| v.map(|x| x as f32);
        Self {
            step: WaterGpu::step_params(plan, 0.0, 0.0),
            wv: [f4(plan.amp_bay), f4(plan.amp_pac), [st.bay.u10 as f32, st.pacific.u10 as f32, plan.cover[1] as f32, plan.cover[0] as f32], [st.storm as f32, 0.0, 0.0, 0.0], f4(plan.mss_gpu)],
            spec: SpecParams::from(plan.spec_params()),
            xa: std::array::from_fn(|i| f4(plan.expo_amp[i / 8][i % 8])),
        }
    }

    /// (sea ease) these numbers the share `a` of the way to `to`'s: the FFT
    /// step's and the uniform's (amplitudes per place and cascade, whitecap
    /// thresholds, foam, winds, coverage) and the exposure table, each wind
    /// direction renormalised; the spectrum's parameters are `to`'s (the
    /// spectrum itself is eased on the GPU, `spectrum_ease`).
    fn eased(&self, to: &Self, a: f32) -> Self {
        if a >= 1.0 {
            return *to;
        }
        let lerp = |o: &mut [f32], from: &[f32]| {
            for (o, f) in o.iter_mut().zip(from) {
                *o = f + (*o - f) * a;
            }
        };
        let mut out = *to;
        lerp(bytemuck::cast_slice_mut(std::slice::from_mut(&mut out.step)), bytemuck::cast_slice(std::slice::from_ref(&self.step)));
        lerp(out.wv.as_flattened_mut(), self.wv.as_flattened());
        lerp(out.xa.as_flattened_mut(), self.xa.as_flattened());
        for w in out.step.wind.chunks_exact_mut(2) {
            let l = w[0].hypot(w[1]);
            if l > 1e-6 {
                w[0] /= l;
                w[1] /= l;
            }
        }
        out
    }
}

pub struct WaterGpu {
    device: wgpu::Device,
    pub bytes: u64,
    pub(crate) canopy_map: Option<wgpu::Texture>,
    canopy_view: Option<wgpu::TextureView>,
    uniform_buf: wgpu::Buffer,
    fft_buf: wgpu::Buffer,
    fft_rows: wgpu::ComputePipeline,
    fft_cols: wgpu::ComputePipeline,
    /// one per foam ping-pong side (reads A writes B, reads B writes A).
    fft_bg: [wgpu::BindGroup; 2],
    foam_bufs: [wgpu::Buffer; 2],
    spec_buf: wgpu::Buffer,
    spec_init: wgpu::ComputePipeline,
    /// (sea ease) the drawn spectrum's step toward the plan's, and its share a frame.
    spec_ease: wgpu::ComputePipeline,
    ease_buf: wgpu::Buffer,
    spec_bg: wgpu::BindGroup,
    h0_buf: wgpu::Buffer,
    disp_view: wgpu::TextureView,
    deriv_view: wgpu::TextureView,
    disp_tex: wgpu::Texture,
    field_view: wgpu::TextureView,
    detail_view: wgpu::TextureView,
    foam_view: wgpu::TextureView,
    index_buf: wgpu::Buffer,
    /// indices of one patch (16 x 16 quads).
    index_count: u32,
    draw_buf: wgpu::Buffer,
    count_buf: wgpu::Buffer,
    cull_plain: wgpu::ComputePipeline,
    cull_hzb: wgpu::ComputePipeline,
    cull_near: Option<wgpu::ComputePipeline>,
    cull_bg: wgpu::BindGroup,
    draw_copy: wgpu::RenderPipeline,
    projected: Option<projected::Pipeline>,
    draw_blend: wgpu::RenderPipeline,
    submerged: Option<(wgpu::RenderPipeline, eo_water::field::ShoreField)>,
    inland_source: std::sync::OnceLock<InlandSource>,
    fallback_dive: std::sync::atomic::AtomicBool,
    /// the spray pass (water_spray.wgsl).
    spray: wgpu::RenderPipeline,
    /// (`--motion-vectors`) reactive-mask pass into `sky-velocity` (`water_velocity.wgsl`).
    vel_pipe: Option<wgpu::RenderPipeline>,
    draw_bgl: wgpu::BindGroupLayout,
    /// (dry hulls) the hulls the fragments test (`HullsUniform`; none until `set_hulls`).
    hulls_buf: wgpu::Buffer,
    repeat: wgpu::Sampler,
    clamp: wgpu::Sampler,
    probe_sampler: wgpu::Sampler,
    scene: Mutex<SceneCopy>,
    /// (ppr) the projected reflection's target buffer (one u32 per pixel of the
    /// frame; 16 bytes while `FEAT_PPR` is off) and its pass.
    ppr: Mutex<Option<(u32, u32, wgpu::Buffer)>>,
    ppr_evidence: ppr_evidence::Evidence,
    ppr_bgl: wgpu::BindGroupLayout,
    ppr_pipe: wgpu::ComputePipeline,
    /// the projection's bind group, made when the depth or the buffer is new.
    ppr_bg: Mutex<Option<(wgpu::Texture, wgpu::Buffer, wgpu::BindGroup)>>,
    /// per probe front cube, both made when the depth or the frame copy is new.
    draw_bg: Mutex<Option<(wgpu::Texture, wgpu::Texture, [wgpu::BindGroup; 2], bool)>>,
    irradiance: Option<irradiance::Receiver>,
    readbacks: Mutex<Vec<Readback>>,
    state: Mutex<State>,
    extent: [f32; 4],
    field_frame: [f32; 4],
    on: std::sync::atomic::AtomicBool,
    /// the shading features in force (`FEAT_*`, from `LookOptions::water_features`).
    features: u32,
    /// (iteration 2) the exposure field (a 1 x 1 stand-in without one) and its frame.
    expo_view: wgpu::TextureView,
    expo_frame: [f32; 4],
    expo_on: bool,
    /// (iteration 3) the extra field (eo-water `extra`; a 1 x 1 zero texture without one) and its frame.
    extra_view: wgpu::TextureView,
    extra_frame: [f32; 4],
    /// (iteration 2) the beaches' measured slopes are in the exposure texture's A.
    slopes_on: bool,
    /// (iteration 2) the parts on (eo-water `switches`).
    gg2: u32,
    /// whether `--water-optics` enhanced underwater optics are enabled (separate from baseline submerged pass).
    water_optics: bool,
    /// (the resident lab) the layouts, sources' settings and features the pipelines are built
    /// again with (`lab_pipes_build`); None outside the lab.
    lab: Option<(WaterLayouts, WaterShape, crate::look::ShaderFeatures)>,
}

pub(crate) fn debug_mode() -> f32 {
    0.0
}

static SPRAY_ON: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

pub fn set_spray_on(on: bool) {
    SPRAY_ON.store(on, std::sync::atomic::Ordering::Relaxed);
}

fn spray_on() -> bool {
    SPRAY_ON.load(std::sync::atomic::Ordering::Relaxed)
}

static BAY_WIND: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// The wind the bay's sea is drawn with: speed (m/s) and the direction the air
/// moves (radians, x toward z). Calm until a sea state is in force.
pub(crate) fn bay_wind() -> [f32; 2] {
    let v = BAY_WIND.load(std::sync::atomic::Ordering::Relaxed);
    [f32::from_bits((v >> 32) as u32), f32::from_bits(v as u32)]
}

fn sea_override() -> Option<eo_water::waves::SeaState> {
    None
}

/// What the water's shaders compile in as constants (`common_source`), all
/// fixed for the life of the pipelines: the shading features (`FEAT_*`), the
/// iteration-2 and -3 parts (eo-water `switches`), the debug view
/// (`EO_WATER_DEBUG`, 0 off) and the submerged camera's wave optics
/// (`--water-optics`). The uniform still carries the same values.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct ShaderBits {
    pub features: u32,
    pub parts: u32,
    pub debug: f32,
    pub optics: bool,
}

/// The layouts the water's pipelines are made over (kept by the resident lab).
struct WaterLayouts {
    fft: wgpu::PipelineLayout,
    spec: wgpu::PipelineLayout,
    cull_plain: wgpu::PipelineLayout,
    cull_hzb: wgpu::PipelineLayout,
    ppr: wgpu::PipelineLayout,
    draw: wgpu::PipelineLayout,
}

/// What the water's sources and targets are made from, fixed for the life of its pipelines.
struct WaterShape {
    bits: ShaderBits,
    look: crate::look::LookOptions,
    output_format: wgpu::TextureFormat,
}

/// The water's pipelines: the FFT steps (rows, columns), the spectrum (init, ease), the cull
/// (plain, HZB), the projected reflection, the submerged camera, the sea (copy, blend), the
/// spray and (`--motion-vectors`) the velocity.
pub(crate) struct LabWaterPipes {
    fft: [wgpu::ComputePipeline; 2],
    spec: [wgpu::ComputePipeline; 2],
    cull: [wgpu::ComputePipeline; 2],
    cull_near: Option<wgpu::ComputePipeline>,
    ppr: wgpu::ComputePipeline,
    submerged: wgpu::RenderPipeline,
    draw: [wgpu::RenderPipeline; 2],
    projected: Option<projected::Pipeline>,
    spray: wgpu::RenderPipeline,
    vel: Option<wgpu::RenderPipeline>,
}

/// The water's pipelines from the sources in force (start-up, and the resident lab's rebuild).
fn water_pipes(d: &wgpu::Device, l: &WaterLayouts, s: &WaterShape) -> LabWaterPipes {
    let compute = |module: &wgpu::ShaderModule, layout: &wgpu::PipelineLayout, entry: &str| {
        d.create_compute_pipeline(&wgpu::ComputePipelineDescriptor { label: Some(entry), layout: Some(layout), module, entry_point: Some(entry), compilation_options: Default::default(), cache: None })
    };
    let fft_module = crate::pipeline_threads::module(&d, Some("water_fft.wgsl"), &crate::wgsl!("water_fft.wgsl"));
    let fft = [compute(&fft_module, &l.fft, "fft_rows"), compute(&fft_module, &l.fft, "fft_cols")];
    let spec_module = crate::pipeline_threads::module(&d, Some("water_spectrum.wgsl"), &crate::wgsl!("water_spectrum.wgsl"));
    let spec = [compute(&spec_module, &l.spec, "spectrum_init"), compute(&spec_module, &l.spec, "spectrum_ease")];
    let common = common_source(s.look.cove_detail, s.bits);
    let plain_src = format!("{common}\n{}\nfn patch_occluded(mn: vec3<f32>, mx: vec3<f32>, vp: mat4x4f) -> bool {{ return false; }}\n", crate::wgsl!("water_cull.wgsl"));
    let hzb_src = format!(
        "{common}\n{}\nstruct HzbInfo {{ screen: vec4<f32> }};\n@group(1) @binding(0) var hzb: texture_2d<f32>;\n@group(1) @binding(1) var<uniform> hzb_info: HzbInfo;\n{}\nfn patch_occluded(mn: vec3<f32>, mx: vec3<f32>, vp: mat4x4f) -> bool {{ return hzb_occluded(mn, mx, vp, hzb_info.screen.xy); }}\n",
        crate::wgsl!("water_cull.wgsl"),
        crate::occlusion::OCCLUSION_WGSL
    );
    let plain_module = crate::pipeline_threads::module(&d, Some("water_cull.wgsl (plain)"), &plain_src);
    let hzb_module = crate::pipeline_threads::module(&d, Some("water_cull.wgsl (hzb)"), &hzb_src);
    let cull = [compute(&plain_module, &l.cull_plain, "water_cull"), compute(&hzb_module, &l.cull_hzb, "water_cull")];
    let cull_near = near_fine::built().then(|| {
        let module = crate::pipeline_threads::module(&d, Some("water_cull.wgsl (near fine)"), &near_fine::source(&hzb_src));
        compute(&module, &l.cull_hzb, "water_cull")
    });
    let ppr_src = {
        let raw = crate::wgsl!("water_ppr.wgsl");
        let body: std::borrow::Cow<'_, str> = if crate::look::shader_features().drs {
            const DIMS_ANCHOR: &str = "    let dims = vec2<i32>(textureDimensions(p_depth));";
            const DIMS_PATCH: &str = "    let alloc = vec2<i32>(textureDimensions(p_depth));\n    let dims = select(alloc, clamp(max(vec2<i32>(wu.wv_misc.zw), vec2<i32>(1)), vec2<i32>(1), alloc), wu.wv_misc.z > 0.5);";
            const BUF_ANCHOR: &str = "    atomicMax(&p_buf[u32(q.y) * u32(dims.x) + u32(q.x)], v);";
            const BUF_PATCH: &str = "    atomicMax(&p_buf[u32(q.y) * u32(alloc.x) + u32(q.x)], v);";
            debug_assert!(raw.contains(DIMS_ANCHOR), "water_ppr.wgsl missing DRS dims anchor");
            debug_assert!(raw.contains(BUF_ANCHOR), "water_ppr.wgsl missing DRS buf anchor");
            std::borrow::Cow::Owned(raw.replacen(DIMS_ANCHOR, DIMS_PATCH, 1).replacen(BUF_ANCHOR, BUF_PATCH, 1))
        } else {
            std::borrow::Cow::Borrowed(raw)
        };
        format!("{common}\n{body}")
    };
    let projection_hash = (projected::requested() && s.bits.debug == 0.0)
        .then(|| eo_data::tables::sha256_hex(ppr_src.as_bytes()));
    let ppr_module = d.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("water_ppr.wgsl"),
        source: wgpu::ShaderSource::Wgsl(ppr_src.into()),
    });
    let ppr = d.create_compute_pipeline(&wgpu::ComputePipelineDescriptor { label: Some("ppr_project"), layout: Some(&l.ppr), module: &ppr_module, entry_point: Some("ppr_project"), compilation_options: Default::default(), cache: None });
    let draw_src = crate::lumen_haze::receivers::water(
        draw_source(&common, &s.look), crate::lumen_haze::receivers::enabled(d));
    let draw_module = crate::pipeline_threads::module(&d, Some("water.wgsl"), &draw_src);
    let make = |draw_module: &wgpu::ShaderModule, entry: &str, blend: Option<wgpu::BlendState>| {
        d.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some(entry),
            layout: Some(&l.draw),
            vertex: wgpu::VertexState { module: draw_module, entry_point: Some("vs"), compilation_options: Default::default(), buffers: &[] },
            primitive: wgpu::PrimitiveState { topology: wgpu::PrimitiveTopology::TriangleList, cull_mode: None, ..Default::default() },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: crate::DEPTH_FORMAT,
                depth_write_enabled: Some(false),
                depth_compare: Some(wgpu::CompareFunction::Greater),
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: wgpu::MultisampleState { count: 1, ..Default::default() },
            fragment: Some(wgpu::FragmentState {
                module: draw_module,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState { format: crate::look::HDR_FORMAT, blend, write_mask: wgpu::ColorWrites::ALL })],
            }),
            multiview_mask: None,
            cache: None,
        })
    };
    let submerged = d.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("submerged-camera"),
        layout: Some(&l.draw),
        vertex: wgpu::VertexState { module: &draw_module, entry_point: Some("uw_vs"), compilation_options: Default::default(), buffers: &[] },
        primitive: Default::default(),
        depth_stencil: None,
        multisample: Default::default(),
        fragment: Some(wgpu::FragmentState {
            module: &draw_module, entry_point: Some("uw_fs"), compilation_options: Default::default(),
            // (`--no-waterline-meniscus`: no blend) the film's dry pixels darken the air's frame
            targets: &[Some(wgpu::ColorTargetState { format: s.output_format, blend: uw_fx_on(UW_FX_MENISCUS).then_some(wgpu::BlendState {
                color: wgpu::BlendComponent { src_factor: wgpu::BlendFactor::One, dst_factor: wgpu::BlendFactor::OneMinusSrcAlpha, operation: wgpu::BlendOperation::Add },
                alpha: wgpu::BlendComponent { src_factor: wgpu::BlendFactor::Zero, dst_factor: wgpu::BlendFactor::One, operation: wgpu::BlendOperation::Add },
            }), write_mask: wgpu::ColorWrites::ALL })],
        }),
        multiview_mask: None,
        cache: None,
    });
    let draw_copy = make(&draw_module, "fs_copy", None);
    let projected = projection_hash.and_then(|projection| {
        let src = projected::source(&draw_src)?;
        let probe = crate::pipeline_threads::module(d, Some("water-ppr-hits"), &src);
        Some(projected::Pipeline {
            pipe: make(&probe, "fs_copy", None),
            hashes: [projection, eo_data::tables::sha256_hex(draw_src.as_bytes()), eo_data::tables::sha256_hex(src.as_bytes())],
        })
    });
    let premul = wgpu::BlendState {
        color: wgpu::BlendComponent { src_factor: wgpu::BlendFactor::One, dst_factor: wgpu::BlendFactor::OneMinusSrcAlpha, operation: wgpu::BlendOperation::Add },
        alpha: wgpu::BlendComponent { src_factor: wgpu::BlendFactor::Zero, dst_factor: wgpu::BlendFactor::One, operation: wgpu::BlendOperation::Add },
    };
    let draw_blend = make(&draw_module, "fs_blend", Some(premul));
    // the spray off the breaking crests (water_spray.wgsl), after the sea in its pass.
    let spray = d.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("water-spray"),
        layout: Some(&l.draw),
        vertex: wgpu::VertexState { module: &draw_module, entry_point: Some("vs_wspray"), compilation_options: Default::default(), buffers: &[] },
        primitive: wgpu::PrimitiveState { topology: wgpu::PrimitiveTopology::TriangleList, cull_mode: None, ..Default::default() },
        depth_stencil: Some(wgpu::DepthStencilState {
            format: crate::DEPTH_FORMAT,
            depth_write_enabled: Some(false),
            depth_compare: Some(wgpu::CompareFunction::Greater),
            stencil: Default::default(),
            bias: Default::default(),
        }),
        multisample: wgpu::MultisampleState { count: 1, ..Default::default() },
        fragment: Some(wgpu::FragmentState {
            module: &draw_module,
            entry_point: Some("fs_wspray"),
            compilation_options: Default::default(),
            targets: &[Some(wgpu::ColorTargetState { format: crate::look::HDR_FORMAT, blend: Some(premul), write_mask: wgpu::ColorWrites::ALL })],
        }),
        multiview_mask: None,
        cache: None,
    });
    let vel_pipe = crate::look::shader_features().motion_vectors.then(|| {
        let vel_src = velocity_source(&common);
        let vel_module = d.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("water_velocity.wgsl"),
            source: wgpu::ShaderSource::Wgsl(vel_src.into()),
        });
        d.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("water-velocity"),
            layout: Some(&l.draw),
            vertex: wgpu::VertexState { module: &vel_module, entry_point: Some("vs_vel"), compilation_options: Default::default(), buffers: &[] },
            primitive: wgpu::PrimitiveState { topology: wgpu::PrimitiveTopology::TriangleList, cull_mode: None, ..Default::default() },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: crate::DEPTH_FORMAT,
                depth_write_enabled: Some(false),
                depth_compare: Some(wgpu::CompareFunction::Greater),
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: wgpu::MultisampleState { count: 1, ..Default::default() },
            fragment: Some(wgpu::FragmentState {
                module: &vel_module,
                entry_point: Some("fs_vel"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState { format: crate::sky::vel_format(), blend: None, write_mask: wgpu::ColorWrites::ALL })],
            }),
            multiview_mask: None,
            cache: None,
        })
    });
    LabWaterPipes { fft, spec, cull, cull_near, ppr, submerged, projected, draw: [draw_copy, draw_blend], spray, vel: vel_pipe }
}

/// The most recent water image can also be the glass backdrop. Keep
/// at most one spare for the first frame when only glass needs an update.
#[derive(Default)]
struct SceneCopy {
    view: Option<wgpu::TextureView>,
    spare: Option<wgpu::TextureView>,
}

impl SceneCopy {
    fn allocate(d: &wgpu::Device, size: wgpu::Extent3d) -> wgpu::TextureView {
        d.create_texture(&wgpu::TextureDescriptor {
            label: Some("water-frame-copy"), size, mip_level_count: 1, sample_count: 1,
            dimension: wgpu::TextureDimension::D2, format: crate::look::HDR_FORMAT,
            usage: wgpu::TextureUsages::COPY_DST | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        }).create_view(&Default::default())
    }

    fn compatible(hdr: &wgpu::Texture, target: &wgpu::Texture) -> bool {
        hdr != target && target.size() == hdr.size() && target.format() == hdr.format()
            && target.format() == crate::look::HDR_FORMAT && target.sample_count() == 1
            && hdr.sample_count() == 1 && target.mip_level_count() == 1
            && target.dimension() == wgpu::TextureDimension::D2
            && target.usage().contains(wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST)
    }

    fn preserve(
        scene: &Mutex<Self>, d: &wgpu::Device, hdr: &wgpu::Texture, target: &wgpu::Texture, refresh: bool,
    ) -> Option<wgpu::TextureView> {
        if refresh && Self::compatible(hdr, target) { return None; }
        let mut scene = scene.lock().unwrap();
        if scene.view.as_ref()?.texture() != target { return None; }
        Some(scene.spare.take().unwrap_or_else(|| Self::allocate(d, target.size())))
    }

    fn capture(
        &mut self, d: &wgpu::Device, hdr: &wgpu::Texture, backdrop: Option<&wgpu::TextureView>,
        copy: bool, active: Option<(u32, u32)>, write: impl FnOnce(&wgpu::Texture),
    ) -> wgpu::TextureView {
        if self.view.as_ref().is_some_and(|v| v.texture().size() != hdr.size()) {
            *self = Self::default();
        }
        if copy && active.is_none() && let Some(v) = backdrop
            && Self::compatible(hdr, v.texture())
        {
            if self.view.as_ref().is_none_or(|old| old.texture() != v.texture()) {
                self.spare = self.view.replace(v.clone());
            }
            return v.clone();
        }
        self.spare = None;
        let view = self.view.get_or_insert_with(|| Self::allocate(d, hdr.size()));
        if copy { write(view.texture()); }
        view.clone()
    }
}

impl WaterGpu {
    /// (the resident lab) The water's pipelines built again from the shader sources in force.
    pub(crate) fn lab_pipes_build(&self) -> Option<LabWaterPipes> {
        let (l, s, f) = self.lab.as_ref()?;
        Some(crate::look::with_shader_features(*f, || water_pipes(&self.device, l, s)))
    }

    /// (the resident lab) Draw with `p` from now on; returns the pipelines drawn with until now.
    pub(crate) fn lab_pipes_swap(&mut self, p: LabWaterPipes) -> LabWaterPipes {
        use std::mem::replace as r;
        let LabWaterPipes { fft: [rows, cols], spec: [init, ease], cull: [plain, hzb], cull_near, ppr, submerged, projected, draw: [copy, blend], spray, vel } = p;
        let submerged = match self.submerged.as_mut() {
            Some((pipe, _)) => r(pipe, submerged),
            None => submerged,
        };
        LabWaterPipes {
            fft: [r(&mut self.fft_rows, rows), r(&mut self.fft_cols, cols)],
            spec: [r(&mut self.spec_init, init), r(&mut self.spec_ease, ease)],
            cull: [r(&mut self.cull_plain, plain), r(&mut self.cull_hzb, hzb)],
            cull_near: r(&mut self.cull_near, cull_near),
            ppr: r(&mut self.ppr_pipe, ppr),
            submerged,
            draw: [r(&mut self.draw_copy, copy), r(&mut self.draw_blend, blend)],
            projected: r(&mut self.projected, projected),
            spray: r(&mut self.spray, spray),
            vel: r(&mut self.vel_pipe, vel),
        }
    }
}

/// The sea's draw shader (water.wgsl and what it composes) plus the submerged
/// camera pass (underwater.wgsl), which always compiles a lightweight baseline
/// underwater medium (even in default `--quality medium` / `!o.water_optics`)
/// and layers full `--water-optics` / `--dive-*` features on top when enabled.
pub(crate) fn draw_source(common: &str, o: &crate::look::LookOptions) -> String {
    let draw_src = format!("{common}\n{}\n{}\n{}\n{}\n{}", crate::look::look_common_source(), &crate::far_sun_shade::light_core(crate::wgsl!("sky_light_core.wgsl")), crate::look::LOOK_EXT_WGSL, crate::look::sf_select(crate::wgsl!("water.wgsl")), crate::wgsl!("water_surf.wgsl")) + crate::wgsl!("water_spray.wgsl") + "\n" + &crate::far_shadow::WGSL + "\n" + &crate::probe_grid::wgsl(true); // + the spray, the cloud shadow and the fog depth; + group 1 bindings 12-18; + the far sun shadow map's lookup and the probe grid's (lighting)
    let opt = o.water_optics;
    let response = if crate::look::shader_features().scene_tonemap {
        crate::hyper_tonemap::wgsl(true)
            + "const CAM_LW = vec3f(0.2126, 0.7152, 0.0722);\n"
            + crate::wgsl!("scene_response.wgsl")
    } else {
        String::new()
    };
    // + baseline vs full underwater optics constants, display transforms (look.rs `DISPLAY_SHADER`, camera look at group 0 bindings 16, 17)
    draw_src + &format!("\nconst UW_CLEAR_WATER: bool = {};\nconst UW_WAVE_OPTICS: bool = {};\n", o.clear_water, o.wave_optics)
        + &format!("const UW_OPTICS: bool = {};\nconst UW_DEPTH_EXPOSURE: bool = {};\nconst UW_DIVE_DETAIL: bool = {};\nconst UW_COASTAL_HABITAT: bool = {};\nconst UW_DIVE_DAYLIGHT: bool = {};\n", opt, opt && o.dive_exposure, opt && o.dive_detail, opt && o.coastal_habitat, opt && o.dive_daylight)
        + &format!("const UW_WATER_LINE: bool = {};\n", crate::water_line::on())
        + &format!("const UW_SHADE: bool = {};\nconst UW_CLOUD_SHADOW: bool = {};\nconst UW_SILT_PATCHES: bool = {};\nconst UW_MENISCUS: bool = {};\nconst UW_DEBUG: u32 = {}u;\n", opt && uw_fx_on(UW_FX_SHADE), opt && uw_fx_on(UW_FX_CLOUD_SHADOW), opt && uw_fx_on(UW_FX_SILT_PATCHES), uw_fx_on(UW_FX_MENISCUS), uw_debug())
        // (water-look) the in-water light field, the dive's meter, the motes and the shafts, and the bay's water (eo-water `dive`)
        + &format!("const UW_RADIANCE: bool = {};\nconst UW_METER: bool = {};\nconst UW_MOTES: bool = {};\nconst UW_SHAFTS: bool = {};\nconst UW_KELP_FOREST: bool = {};\n", opt && uw_fx_on(UW_FX_RADIANCE), opt && uw_fx_on(UW_FX_METER), opt && uw_fx_on(UW_FX_MOTES), opt && uw_fx_on(UW_FX_SHAFTS), opt && (o.habitat_env & crate::ocean_life::ENV_KELP_FOREST != 0)) + &eo_water::dive::wgsl_constants()
        + &crate::look::DISPLAY_SHADER + &crate::look::camera_wgsl_at(0, 16, 17) + if opt && o.reef_canopy_light { crate::wgsl!("ocean_life/canopy.wgsl") } else { "\nfn reef_transmission(p:vec3f, sun:vec3f) -> vec2f { return vec2f(1.); }\n" }
        + &format!("\nconst UW_INLAND: bool = {};\n", o.wave_optics && uw_fx_on(UW_FX_INLAND_DIVE))
        + &crate::look::sf_select(crate::wgsl!("lake_waves.wgsl"))
        + &response + crate::wgsl!("underwater_meter.wgsl")
        + &crate::look::sf_select(crate::wgsl!("underwater.wgsl")) + crate::wgsl!("underwater_inland.wgsl")
}

/// Standalone lightweight reactive-mask shader for the sea surface in `sky-velocity`
/// (`--motion-vectors`, `SF_MOTION_VECTORS`). Reuses `water_common.wgsl` + `look_common_source()`
/// + `sky_light_core.wgsl` + `LOOK_EXT_WGSL` without SSR, lighting, or refraction.
pub(crate) fn velocity_source(common: &str) -> String {
    format!(
        "{common}\n{}\n{}\n{}\n{}",
        crate::look::look_common_source(),
        &crate::far_sun_shade::light_core(crate::wgsl!("sky_light_core.wgsl")),
        crate::look::LOOK_EXT_WGSL,
        crate::look::sf_select(crate::wgsl!("water_velocity.wgsl")),
    )
}

/// The water shaders' shared WGSL (constants generated from eo-water, the
/// grid and the uniform), with `bits` compiled in (`W_FEAT`, `W_GG2`,
/// `W_DEBUG`, `W_OPTICS`: water_common.wgsl `wv_feat`, `wg_gg2`, water.wgsl):
/// each gate is a constant, so the branch a run does not take (a feature's
/// code when it is off, the earlier path its switch restores when it is on,
/// the debug views, the wave optics' terms) is compiled out. Gated on the
/// uniform instead, every pixel of the sea carried all of that code in its
/// registers (measured, golden_gate: the water pass 6.2 ms against 1.6 ms
/// with the features and parts as constants, the output unchanged).
pub(crate) fn common_source(cove_detail: bool, bits: ShaderBits) -> String {
    common_source_with_reprojection(cove_detail, bits, water_reprojection_from_args())
}

fn common_wgsl() -> &'static str {
    crate::wgsl!("water_common.wgsl")
}

fn common_source_with_reprojection(cove_detail: bool, bits: ShaderBits, reproject: bool) -> String {
    format!(
        "{}\n{}\n{}\n{}\nconst W_COVE_DETAIL: bool = {cove_detail};\nconst W_COVE_SCALE: f32 = {:.8};\nconst W_FEAT: u32 = {}u;\nconst W_GG2: u32 = {}u;\nconst W_DEBUG: f32 = {:.3};\nconst W_OPTICS: bool = {};\nconst W_CAUSTIC_DETILE: bool = {};\nconst W_LIQUID_PHYSICS: bool = {};\n",
        eo_water::optics::wgsl_constants(),
        eo_water::surface::wgsl_constants(),
        common_wgsl(),
        crate::wgsl!("cove_daylight.wgsl"),
        eo_data::groundscale::scale(),
        bits.features,
        bits.parts,
        bits.debug,
        bits.optics,
        uw_fx_on(UW_FX_CAUSTIC_DETILE),
        crate::look::shader_features().liquid_physics
    ) + &format!("const W_PROFILES: bool = {};\nconst W_REPROJECT: bool = {reproject};\n", bits.features & FEAT_PROFILES != 0)
        + &format!("const W_FAR_LAMP_WATER: bool = {};\n", crate::far_shore_lights::on())
        // (the far lamps' columns are drawn by position: sky_fx.wgsl `far_column_vs`)
        + &format!("const W_LAMP_COLUMNS: bool = {};\n", crate::far_shore_lights::on() && crate::long_reflections::on())
        + &eo_water::profiles::wgsl_constants()
        + &crate::bay_water::wgsl_constants()
        + &format!("\nconst WC_FILTER: bool = {};\nconst WC_SHORTEST_M: f32 = {:.8};\n", uw_fx_on(UW_FX_CAPILLARY_FILTER), eo_water::waves::CUT_M[eo_water::waves::CASCADES])
        + crate::wgsl!("water_capillary.wgsl")
        + "\n" + crate::wgsl!("water_foam.wgsl")
        + "\n" + crate::wgsl!("water_roller.wgsl")
        + &irradiance::draw_source(bits.features)
}

pub use eo_water::transport::{doppler_gain, DOPPLER_MAX};

struct InlandSource {
    basins: std::sync::Arc<eo_landmarks::InlandWater>,
    terrain: Box<dyn Fn(f64, f64) -> Option<(f32, [f32; 3])> + Send + Sync>,
}

#[derive(Clone, Copy)]
pub(crate) struct InlandView {
    level: f32,
    floor: f32,
    bank: f32,
    openness: f32,
    albedo: [f32; 3],
}

// Match the surface's inferred pond/lake mixture. Its remote-sensing
// reflectance is measured in air. The immersed eye sees the directional
// radiance field normalized to unit downwelling irradiance instead.
fn inland_radiance_nodes(openness: f32) -> [[f32; 3]; 3] {
    use eo_water::profiles::{LAKE, POND, Profile};
    let t = ((f64::from(openness) - 0.08) / (0.85 - 0.08)).clamp(0.0, 1.0);
    let mix = 0.57 * t * t * (3.0 - 2.0 * t);
    let p = Profile::from_water(&POND)
        .and_then(|pond| pond.mix(Profile::from_water(&LAKE)?, mix))
        .expect("physical inland optical profiles");
    let mut rows = [[0.; 3]; 3];
    for c in 0..3 {
        let nodes = eo_water::dive::radiance_nodes(p.a[c], p.bb[c], p.kd[c]);
        for k in 0..3 { rows[k][c] = nodes[k] as f32; }
    }
    rows
}

impl InlandView {
    // Approximate the wettable front of the lens by its focal length in
    // front of the pinhole, bounded by the point where geometry starts.
    fn lens_fraction(cam: &Camera) -> f32 {
        let half_height = crate::cine_post::CAM_SENSOR_MM as f32 * 0.0005;
        let focal_m = half_height / (0.5 * cam.fov_y_deg.to_radians()).tan();
        (focal_m / cam.near).clamp(0., 1.)
    }

    pub(crate) fn submerged(self, cam: &Camera) -> bool {
        cam.eye.y < self.level
    }

    // The whole near rectangle must fit inside the surveyed bank, even
    // with a rolled camera. Don't seal dry ground or island pixels.
    fn covers(cam: &Camera, level: f32, bank: f32, floor: f32) -> bool {
        let h = (cam.fov_y_deg.to_radians() * 0.5).tan();
        let radius = cam.near * (1.0 + h * h * (1.0 + cam.aspect * cam.aspect)).sqrt();
        let lowest = cam.eye.y + cam.near * (cam.forward().y
            - h * (cam.up().y.abs() + cam.aspect * cam.right().y.abs()));
        bank > radius && floor < level && cam.eye.y > floor && (cam.eye.y <= level || lowest < level)
    }
}

impl WaterGpu {
    /// Reuse the world’s existing terrain sampler. No secondary height map or liquid solver needed.
    pub fn attach_inland_dive(&self, basins: std::sync::Arc<eo_landmarks::InlandWater>,
        terrain: impl Fn(f64, f64) -> Option<(f32, [f32; 3])> + Send + Sync + 'static,
    ) {
        let _ = self.inland_source.set(InlandSource { basins, terrain: Box::new(terrain) });
    }

    pub(crate) fn inland_view(&self, cam: &Camera) -> Option<InlandView> {
        let src = self.inland_source.get()?;
        let (x, z) = (cam.eye.x as f64, cam.eye.z as f64);
        let (body, bank) = src.basins.inland_body_at(x, z)?;
        let level = body.level as f32;
        let (floor, albedo) = (src.terrain)(x, z)?;
        if !InlandView::covers(cam, level, bank, floor) { return None; }
        let openness = crate::landmarks::basin_openness(body.water_area_m2, eo_data::groundscale::scale());
        Some(InlandView { level, floor, bank, openness, albedo })
    }

    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue, look: &crate::look::LookGpu, late_bgl: &wgpu::BindGroupLayout, init: &WaterInit) -> Self {
        Self::new_with_cache(device, queue, look, late_bgl, init, None)
    }

    pub(crate) fn new_with_cache(
        device: &wgpu::Device, queue: &wgpu::Queue, look: &crate::look::LookGpu,
        late_bgl: &wgpu::BindGroupLayout, init: &WaterInit,
        source: Option<(&crate::rt_scene::RtScene, &crate::radiance_cache::RadianceCache)>,
    ) -> Self {
        let d = device;
        let fld = &init.data.field;
        let mut bytes = 0u64;
        let buffer = |label: &str, size: u64, usage: wgpu::BufferUsages| d.create_buffer(&wgpu::BufferDescriptor { label: Some(label), size: size.max(16).next_multiple_of(16), usage, mapped_at_creation: false });
        let uniform_buf = buffer("water-uniform", std::mem::size_of::<WaterUniform>() as u64, wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST);
        // (dry hulls) zeroed at creation: no hulls until `set_hulls`
        let hulls_buf = buffer("water-hulls", std::mem::size_of::<HullsUniform>() as u64, wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST);
        bytes += std::mem::size_of::<HullsUniform>() as u64;
        // one parameter slot per FFT step (dynamic offsets).
        let fft_buf = buffer("water-fft-params", STEP_STRIDE * MAX_STEPS as u64, wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST);
        let texels = (N * N * CASCADES) as u64;
        // h0 is built on the GPU from the sea state's plan and these draws.
        let h0_buf = buffer("water-h0", texels * 16, wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC);
        // (sea ease) the plan's spectrum, which the drawn one (`h0_buf`) eases toward, and the share a frame.
        let h0_plan_buf = buffer("water-h0-plan", texels * 16, wgpu::BufferUsages::STORAGE);
        let ease_buf = buffer("water-spectrum-ease", 16, wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST);
        bytes += texels * 16;
        let gauss_buf = buffer("water-gauss", texels * 16, wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST);
        queue.write_buffer(&gauss_buf, 0, bytemuck::cast_slice(&eo_water::waves::gaussians()));
        let spec_buf_params = buffer("water-spectrum-params", std::mem::size_of::<SpecParams>() as u64, wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST);
        let spec_buf = buffer("water-spectrum", texels * 32, wgpu::BufferUsages::STORAGE);
        let foam_bufs = [0, 1].map(|i| buffer(if i == 0 { "water-foam-a" } else { "water-foam-b" }, texels * 8, wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST));
        bytes += texels * (16 + 16 + 32 + 8 + 8);
        let layered = |label: &str, mips: u32| {
            d.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size: wgpu::Extent3d { width: N, height: N, depth_or_array_layers: CASCADES },
                mip_level_count: mips,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba16Float,
                usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_SRC,
                view_formats: &[],
            })
        };
        let disp = layered("water-displacement", 1);
        let deriv = layered("water-derivatives", DERIV_MIPS);
        bytes += texels * 8 * 2;
        let arr = |t: &wgpu::Texture| t.create_view(&wgpu::TextureViewDescriptor { dimension: Some(wgpu::TextureViewDimension::D2Array), ..Default::default() });
        let (disp_view, deriv_view) = (arr(&disp), arr(&deriv));
        let mip_view = |m: u32| deriv.create_view(&wgpu::TextureViewDescriptor { dimension: Some(wgpu::TextureViewDimension::D2Array), base_mip_level: m, mip_level_count: Some(1), ..Default::default() });
        let deriv_store = mip_view(0);

        // FFT pipelines.
        let cs = wgpu::ShaderStages::COMPUTE;
        let entry = |binding, visibility, ty| wgpu::BindGroupLayoutEntry { binding, visibility, ty, count: None };
        let ubuf = wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None };
        let sbuf = |read_only| wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only }, has_dynamic_offset: false, min_binding_size: None };
        let store = wgpu::BindingType::StorageTexture { access: wgpu::StorageTextureAccess::WriteOnly, format: wgpu::TextureFormat::Rgba16Float, view_dimension: wgpu::TextureViewDimension::D2Array };
        // the step's parameters at a dynamic offset; the foam ping-pong (read 3, write 6).
        let step_ubuf = wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: true, min_binding_size: wgpu::BufferSize::new(std::mem::size_of::<FftParams>() as u64) };
        let fft_bgl = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("water-fft-bgl"),
            entries: &[entry(0, cs, step_ubuf), entry(1, cs, sbuf(true)), entry(2, cs, sbuf(false)), entry(3, cs, sbuf(true)), entry(4, cs, store), entry(5, cs, store), entry(6, cs, sbuf(false))],
        });
        let fft_bg = [0usize, 1].map(|side| {
            d.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("water-fft-bg"),
                layout: &fft_bgl,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding { buffer: &fft_buf, offset: 0, size: wgpu::BufferSize::new(std::mem::size_of::<FftParams>() as u64) }) },
                    wgpu::BindGroupEntry { binding: 1, resource: h0_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: spec_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 3, resource: foam_bufs[side].as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::TextureView(&disp_view) },
                    wgpu::BindGroupEntry { binding: 5, resource: wgpu::BindingResource::TextureView(&deriv_store) },
                    wgpu::BindGroupEntry { binding: 6, resource: foam_bufs[1 - side].as_entire_binding() },
                ],
            })
        });
        let fft_layout = d.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("water-fft"), bind_group_layouts: &[Some(&fft_bgl)], immediate_size: 0 });
        // the spectrum's build (when the sea's plan changes).
        let spec_bgl = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some("water-spectrum-bgl"), entries: &[entry(0, cs, ubuf), entry(1, cs, sbuf(true)), entry(2, cs, sbuf(false)), entry(3, cs, ubuf), entry(4, cs, sbuf(false))] });
        let spec_bg = d.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("water-spectrum-bg"),
            layout: &spec_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: spec_buf_params.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: gauss_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: h0_plan_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: ease_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: h0_buf.as_entire_binding() },
            ],
        });
        let spec_layout = d.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("water-spectrum"), bind_group_layouts: &[Some(&spec_bgl)], immediate_size: 0 });

        // The shore field (RG16F, filtered) and its max pyramid (R32F mips, loaded).
        let field_tex = d.create_texture(&wgpu::TextureDescriptor {
            label: Some("water-shore-field"),
            size: wgpu::Extent3d { width: fld.width as u32, height: fld.height as u32, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rg16Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        queue.write_texture(
            wgpu::TexelCopyTextureInfo { texture: &field_tex, mip_level: 0, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All },
            bytemuck::cast_slice(&fld.half),
            wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(fld.width as u32 * 4), rows_per_image: Some(fld.height as u32) },
            wgpu::Extent3d { width: fld.width as u32, height: fld.height as u32, depth_or_array_layers: 1 },
        );
        bytes += (fld.width * fld.height * 4) as u64;
        let pyr = fld.max_pyramid();
        let land_tex = d.create_texture(&wgpu::TextureDescriptor {
            label: Some("water-land-max"),
            size: wgpu::Extent3d { width: fld.width as u32, height: fld.height as u32, depth_or_array_layers: 1 },
            mip_level_count: pyr.len() as u32,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::R32Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        for (m, (w, h, v)) in pyr.iter().enumerate() {
            queue.write_texture(
                wgpu::TexelCopyTextureInfo { texture: &land_tex, mip_level: m as u32, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All },
                bytemuck::cast_slice(v),
                wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(*w as u32 * 4), rows_per_image: Some(*h as u32) },
                wgpu::Extent3d { width: *w as u32, height: *h as u32, depth_or_array_layers: 1 },
            );
            bytes += (*w * *h * 4) as u64;
        }
        let field_view = field_tex.create_view(&Default::default());
        let land_view = land_tex.create_view(&Default::default());
        // The sea detail noise (gusts, slicks, windrows), RGBA16F, repeat-sampled.
        let detail_size = 256u32;
        let noise: Vec<u16> = eo_water::surface::sea_detail_noise(detail_size as usize).iter().map(|v| eo_water::field::to_half_three(*v as f64)).collect();
        let detail_tex = d.create_texture(&wgpu::TextureDescriptor {
            label: Some("water-sea-detail"),
            size: wgpu::Extent3d { width: detail_size, height: detail_size, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba16Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        queue.write_texture(
            wgpu::TexelCopyTextureInfo { texture: &detail_tex, mip_level: 0, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All },
            bytemuck::cast_slice(&noise),
            wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(detail_size * 8), rows_per_image: Some(detail_size) },
            wgpu::Extent3d { width: detail_size, height: detail_size, depth_or_array_layers: 1 },
        );
        bytes += (detail_size * detail_size * 8) as u64;
        let detail_view = detail_tex.create_view(&Default::default());
        // (`FEAT_FOAM_LACE`, `--no-water-foam-lace`) Deterministic seamless 512² mipmapped
        // fluid-advected ocean foam atlas (RGBA8Unorm): R reticulated foam network & gossamer
        // filaments, G 3D billowing cauliflower height, B diffused subsurface aerated bubble
        // plume, A fine bubble fizz & micro-pinhole stipple. A 1x1 dummy when the feature is off.
        let (foam_tex, foam_bytes) = if look.options.water_features & FEAT_FOAM_LACE != 0 {
            let mips = foam_atlas_mips();
            let base_side = mips[0].0;
            let bubbles = (look.options.water_features & FEAT_BUBBLES != 0).then(foam_cells::mips);
            let tex = d.create_texture(&wgpu::TextureDescriptor {
                label: Some("water-foam-atlas"),
                size: wgpu::Extent3d { width: base_side, height: base_side, depth_or_array_layers: 1 + u32::from(bubbles.is_some()) },
                mip_level_count: mips.len() as u32,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba8Unorm,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
            });
            let mut tb = 0u64;
            for (layer, pixels) in std::iter::once(mips).chain(bubbles).enumerate() {
                for (level, (side, data)) in pixels.iter().enumerate() {
                    queue.write_texture(
                        wgpu::TexelCopyTextureInfo { texture: &tex, mip_level: level as u32, origin: wgpu::Origin3d { x: 0, y: 0, z: layer as u32 }, aspect: wgpu::TextureAspect::All },
                        bytemuck::cast_slice(data),
                        wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(*side * 4), rows_per_image: Some(*side) },
                        wgpu::Extent3d { width: *side, height: *side, depth_or_array_layers: 1 },
                    );
                    tb += (*side as u64) * (*side as u64) * 4;
                }
            }
            (tex, tb)
        } else {
            let tex = d.create_texture(&wgpu::TextureDescriptor {
                label: Some("water-foam-atlas-off"),
                size: wgpu::Extent3d { width: 1, height: 1, depth_or_array_layers: 1 },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba8Unorm,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
            });
            queue.write_texture(
                wgpu::TexelCopyTextureInfo { texture: &tex, mip_level: 0, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All },
                &[0u8; 4],
                wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(4), rows_per_image: Some(1) },
                wgpu::Extent3d { width: 1, height: 1, depth_or_array_layers: 1 },
            );
            (tex, 4)
        };
        bytes += foam_bytes;
        let foam_view = foam_tex.create_view(&wgpu::TextureViewDescriptor {
            dimension: Some(wgpu::TextureViewDimension::D2Array),
            ..Default::default()
        });
        // (iteration 2, exposure) the sea's exposure (eo-water exposure.rs), RGBA8,
        // clamp-sampled; a 1 x 1 stand-in without one (the shader then keeps the ramp)
        // the parts the command line keeps, less those the quality tier leaves out (`LookOptions::water_parts_off`).
        let gg2 = eo_water::switches::on() & !look.options.water_parts_off;
        let expo = eo_water::exposure::installed().filter(|_| gg2 & eo_water::switches::EXPOSURE != 0);
        // (beach profiles) each beach's slope in A, as 55 x the slope / 10 (water.wgsl `w_surf_k`)
        let slopes = eo_water::beaches::installed().filter(|_| gg2 & eo_water::switches::BEACH_PROFILES != 0);
        let (ew, eh, mut etex): (u32, u32, Vec<[u8; 4]>) = match (expo, slopes) {
            (Some(e), _) => (e.width as u32, e.height as u32, e.texels.clone()),
            (None, Some(_)) => {
                let d = eo_water::exposure::DOMAIN;
                let (w, h) = (((d[2] - d[0]) / eo_water::exposure::CELL_M).round() as u32, ((d[3] - d[1]) / eo_water::exposure::CELL_M).round() as u32);
                (w, h, vec![[0, 128, 255, 255]; (w * h) as usize])
            }
            (None, None) => (1, 1, vec![[0, 128, 255, 255]]),
        };
        let (eorigin, ecell) = (expo.map_or([eo_water::exposure::DOMAIN[0], eo_water::exposure::DOMAIN[1]], |e| e.origin), expo.map_or(eo_water::exposure::CELL_M, |e| e.cell_m));
        if let Some(v) = slopes {
            let fallback = eo_water::field::BEACH_FORESHORE_SLOPE;
            for j in 0..eh as usize {
                for i in 0..ew as usize {
                    let (x, z) = (eorigin[0] + (i as f64 + 0.5) * ecell, eorigin[1] + (j as f64 + 0.5) * ecell);
                    let k = eo_water::beaches::slope_at(v, x, z, fallback) / fallback;
                    etex[j * ew as usize + i][3] = ((k / 10.0).clamp(0.0, 1.0) * 255.0).round() as u8;
                }
            }
        }
        let expo_tex = d.create_texture(&wgpu::TextureDescriptor {
            label: Some("water-exposure"),
            size: wgpu::Extent3d { width: ew, height: eh, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        queue.write_texture(
            wgpu::TexelCopyTextureInfo { texture: &expo_tex, mip_level: 0, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All },
            bytemuck::cast_slice(&etex),
            wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(ew * 4), rows_per_image: Some(eh) },
            wgpu::Extent3d { width: ew, height: eh, depth_or_array_layers: 1 },
        );
        bytes += (ew * eh * 4) as u64;
        let expo_view = expo_tex.create_view(&Default::default());
        let expo_on = expo.is_some();
        let slopes_on = slopes.is_some();
        let expo_frame = if expo_on || slopes_on { [eorigin[0] as f32, eorigin[1] as f32, (1.0 / (ew as f64 * ecell)) as f32, (1.0 / (eh as f64 * ecell)) as f32] } else { [0.0; 4] };
        // (iteration 3) the extra field (eo-water extra.rs), RGBA16F: none yet, so a 1 x 1
        // zero texel and the identity frame; bound to every pipeline of group 0, read by none.
        let extra = eo_water::extra::field().filter(|f| f.width > 0 && f.height > 0 && f.texels.len() == f.width * f.height);
        let (xw, xh, xtex): (u32, u32, &[[u16; 4]]) = match extra {
            Some(f) => (f.width as u32, f.height as u32, &f.texels),
            None => (1, 1, &[[0u16; 4]]),
        };
        let extra_tex = d.create_texture(&wgpu::TextureDescriptor {
            label: Some("water-extra"),
            size: wgpu::Extent3d { width: xw, height: xh, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba16Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        queue.write_texture(
            wgpu::TexelCopyTextureInfo { texture: &extra_tex, mip_level: 0, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All },
            bytemuck::cast_slice(xtex),
            wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(xw * 8), rows_per_image: Some(xh) },
            wgpu::Extent3d { width: xw, height: xh, depth_or_array_layers: 1 },
        );
        bytes += (xw * xh * 8) as u64;
        let extra_view = extra_tex.create_view(&Default::default());
        let extra_frame = extra.map_or(eo_water::extra::IDENTITY_FRAME, |f| f.frame()).map(|v| v as f32);

        // The grid: one shared index list and a compact stream of visible patch IDs.
        let idx = eo_water::grid::patch_indices();
        let index_buf = buffer("water-patch-indices", (idx.len() * 4) as u64, wgpu::BufferUsages::INDEX | wgpu::BufferUsages::COPY_DST);
        queue.write_buffer(&index_buf, 0, bytemuck::cast_slice(&idx));
        let index_count = idx.len() as u32;
        // the patches drawn this frame (one u32 per patch, the vertex shader's
        // `w_patches`); the counters and the one indirect draw after them.
        let draw_buf = buffer("water-patch-list", PATCH_COUNT as u64 * 4, wgpu::BufferUsages::STORAGE);
        let count_buf = buffer("water-counts", COUNT_BUF_BYTES, wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::INDIRECT | wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST);
        bytes += idx.len() as u64 * 4 + PATCH_COUNT as u64 * 4 + COUNT_BUF_BYTES;

        // Patch cull: with the city's pyramid (group 1) and without.
        let tex_unfiltered = wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable: false }, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false };
        let cull_bgl = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("water-cull-bgl"),
            entries: &[entry(0, cs, ubuf), entry(1, cs, sbuf(false)), entry(2, cs, sbuf(false)), entry(3, cs, tex_unfiltered)],
        });
        let cull_bg = d.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("water-cull-bg"),
            layout: &cull_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: uniform_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: draw_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: count_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(&land_view) },
            ],
        });
        let mut features = look.options.water_features | if look.options.water_profiles { FEAT_PROFILES } else { 0 };
        let irradiance = source.filter(|(scene, rc)| {
            features & FEAT_WATER_GI != 0 && !scene.regional && rc.lumen_radiance_cache_active()
                && crate::radiance_cache::native::active()
        }).map(|(scene, rc)| irradiance::Receiver::new(d, scene, rc, &uniform_buf));
        if irradiance.is_some() {
            bytes += irradiance::BYTES;
        } else {
            features &= !FEAT_WATER_GI;
        }
        let bits = ShaderBits { features, parts: gg2, debug: debug_mode(), optics: look.options.water_optics };
        let plain_layout = d.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("water-cull"), bind_group_layouts: &[Some(&cull_bgl)], immediate_size: 0 });
        let hzb_layout = d.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("water-cull-hzb"), bind_group_layouts: &[Some(&cull_bgl), Some(late_bgl)], immediate_size: 0 });

        // The water pass.
        let fs = wgpu::ShaderStages::FRAGMENT;
        let vf = wgpu::ShaderStages::VERTEX_FRAGMENT;
        let tex = |sample_type, view_dimension| wgpu::BindingType::Texture { sample_type, view_dimension, multisampled: false };
        let filt = wgpu::TextureSampleType::Float { filterable: true };
        let mut draw_entries = vec![
                entry(0, vf, ubuf),
                entry(1, vf, tex(filt, wgpu::TextureViewDimension::D2)),
                entry(2, vf, tex(filt, wgpu::TextureViewDimension::D2Array)),
                entry(3, vf, tex(filt, wgpu::TextureViewDimension::D2Array)), // the vertex reads the far slope
                entry(4, vf, wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering)),
                entry(5, vf, wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering)),
                entry(6, fs, tex(wgpu::TextureSampleType::Depth, wgpu::TextureViewDimension::D2)),
                entry(7, fs, tex(filt, wgpu::TextureViewDimension::D2)),
                entry(8, fs, tex(filt, wgpu::TextureViewDimension::D2Array)),
                entry(9, fs, wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering)),
                entry(10, fs, tex(filt, wgpu::TextureViewDimension::D2)),
                // the sky slice's atmosphere tables (sky view, transmittance)
                entry(11, vf, tex(filt, wgpu::TextureViewDimension::D2)),
                entry(12, fs, tex(filt, wgpu::TextureViewDimension::D2)),
                // the patch list the cull wrote (the vertex shader's `w_patches`)
                entry(13, vf, wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: true }, has_dynamic_offset: false, min_binding_size: None }),
                // (ppr) the projected reflection's sources (water_ppr.wgsl)
                entry(14, fs, wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: true }, has_dynamic_offset: false, min_binding_size: None }),
                // (iteration 2) the exposure field
                entry(15, vf, tex(filt, wgpu::TextureViewDimension::D2)),
                // (iteration 3) the extra field and its sampler (eo-water extra.rs; read by nothing yet)
                entry(18, vf, tex(filt, wgpu::TextureViewDimension::D2)),
                entry(19, vf, wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering)),
                // (`--volumetric-clouds`) hemispherical off-screen cloud reflection dome
                entry(21, fs, tex(filt, wgpu::TextureViewDimension::D2)),
                // (`FEAT_FOAM_LACE`, `--no-water-foam-lace`) mipmapped procedural ocean foam atlas
                entry(22, fs, tex(filt, wgpu::TextureViewDimension::D2Array)),
                // (dry hulls) the floating hulls near the camera (water.wgsl `w_hulls`)
                // (`--long-reflections`) the lamps in the sea (water.wgsl `w_lamp_light`)
                entry(25, fs, wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: true }, has_dynamic_offset: false, min_binding_size: None }),
                entry(30, fs, wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None }),
        ];
        // (submerged camera) always bind the camera look's table and sampler (look_camera.wgsl),
        // so both baseline (`--quality medium`) and full (`--water-optics`) underwater frames
        // finish through the same display transform as the post pass.
        draw_entries.push(entry(16, fs, tex(filt, wgpu::TextureViewDimension::D3)));
        draw_entries.push(entry(17, fs, wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering)));
        let canopy_map = (look.options.reef_canopy_light && look.options.water_optics).then(|| {
            draw_entries.push(entry(20, fs, tex(filt, wgpu::TextureViewDimension::D2)));
            let side = crate::ocean_life::canopy::SIDE;
            let levels = if look.options.dive_daylight { crate::ocean_life::canopy::LEVELS } else { 1 };
            bytes += (0..levels).map(|level| u64::from((side >> level).pow(2) * 4)).sum::<u64>();
            d.create_texture(&wgpu::TextureDescriptor {
                label: Some("kelp projected blade area"), size: wgpu::Extent3d { width: side, height: side, depth_or_array_layers: 1 },
                mip_level_count: levels, sample_count: 1, dimension: wgpu::TextureDimension::D2, format: wgpu::TextureFormat::Rgba8Unorm,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST, view_formats: &[],
            })
        });
        if irradiance.is_some() {
            draw_entries.push(entry(23, fs, tex(filt, wgpu::TextureViewDimension::D2)));
        }
        let canopy_view = canopy_map.as_ref().map(|t| t.create_view(&Default::default()));
        if look.sky.haze_receivers.is_some() {
            draw_entries.push(crate::lumen_haze::receivers::entry());
        }
        let draw_bgl = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some("water-draw-bgl"), entries: &draw_entries });
        // (ppr) the projection pass: the uniform, the opaque depth, the target buffer.
        let cs = wgpu::ShaderStages::COMPUTE;
        let ppr_bgl = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("water-ppr-bgl"),
            entries: &[
                entry(0, cs, ubuf),
                entry(1, cs, tex(wgpu::TextureSampleType::Depth, wgpu::TextureViewDimension::D2)),
                entry(2, cs, wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: false }, has_dynamic_offset: false, min_binding_size: None }),
            ],
        });
        let ppr_layout = d.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("water-ppr"), bind_group_layouts: &[Some(&ppr_bgl)], immediate_size: 0 });
        let draw_layout = d.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("water-draw"), bind_group_layouts: &[Some(&draw_bgl), Some(look.main_bind_group_layout())], immediate_size: 0 });
        let layouts = WaterLayouts { fft: fft_layout, spec: spec_layout, cull_plain: plain_layout, cull_hzb: hzb_layout, ppr: ppr_layout, draw: draw_layout };
        let shape = WaterShape { bits, look: look.options, output_format: look.output_format };
        let LabWaterPipes { fft: [fft_rows, fft_cols], spec: [spec_init, spec_ease], cull: [cull_plain, cull_hzb], cull_near, ppr: ppr_pipe, submerged, projected, draw: [draw_copy, draw_blend], spray, vel: vel_pipe } = water_pipes(d, &layouts, &shape);
        let submerged = Some((submerged, fld.clone()));
        // (the resident lab) what the pipelines are built again with.
        let lab = crate::lab::enabled().then(|| (layouts, shape, crate::look::shader_features()));
        let sampler = |label: &str, mode: wgpu::AddressMode| {
            d.create_sampler(&wgpu::SamplerDescriptor {
                label: Some(label),
                address_mode_u: mode,
                address_mode_v: mode,
                address_mode_w: mode,
                mag_filter: wgpu::FilterMode::Linear,
                min_filter: wgpu::FilterMode::Linear,
                mipmap_filter: wgpu::MipmapFilterMode::Linear,
                ..Default::default()
            })
        };
        let readbacks = (0..4)
            .map(|_| Readback {
                buf: d.create_buffer(&wgpu::BufferDescriptor { label: Some("water-count-readback"), size: COUNT_BYTES, usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false }),
                stage: std::sync::Arc::new(AtomicU8::new(0)),
                frame: 0,
            })
            .collect();
        bytes += uniform_buf.size() + fft_buf.size();
        Self {
            device: d.clone(),
            canopy_map, canopy_view,
            bytes,
            uniform_buf,
            fft_buf,
            fft_rows,
            fft_cols,
            fft_bg,
            foam_bufs,
            spec_buf: spec_buf_params,
            spec_init,
            spec_ease,
            ease_buf,
            spec_bg,
            h0_buf,
            disp_view,
            deriv_view,
            disp_tex: disp,
            field_view,
            detail_view,
            foam_view,
            index_buf,
            index_count,
            draw_buf,
            count_buf,
            cull_plain,
            cull_hzb,
            cull_near,
            cull_bg,
            draw_copy,
            projected,
            draw_blend,
            submerged,
            inland_source: std::sync::OnceLock::new(),
            fallback_dive: std::sync::atomic::AtomicBool::new(false),
            spray,
            vel_pipe,
            draw_bgl,
            hulls_buf,
            repeat: sampler("water-repeat", wgpu::AddressMode::Repeat),
            clamp: sampler("water-clamp", wgpu::AddressMode::ClampToEdge),
            probe_sampler: sampler("water-probe", wgpu::AddressMode::ClampToEdge),
            scene: Mutex::new(SceneCopy::default()),
            ppr: Mutex::new(None),
            ppr_evidence: ppr_evidence::Evidence::default(),
            ppr_bgl,
            ppr_pipe,
            ppr_bg: Mutex::new(None),
            draw_bg: Mutex::new(None),
            irradiance,
            readbacks: Mutex::new(readbacks),
            state: Mutex::new(State {
                frame: 0,
                time: None,
                last_time: None,
                radius: eo_water::grid::MIN_RADIUS_M,
                offset: [0.0; 2],
                seen: None,
                fft: false,
                copy: false,
                fft_ever: false,
                near_waterline: false,
                drain: Default::default(),
                drain_age: 0.0,
                fogged: false,
                south_m: 0.0,
                active: false,
                always: false,
                active_size: None,
                stats: Default::default(),
                slot: None,
                sea_in: SeaInput::Weather { hour: 16.0, wind: [0.0, 0.0], severity: 0.0 },
                sea_key: None,
                wind_history: Default::default(),
                near_water: None,
                particles: [0.; 4],
                sea_day: f64::NAN,
                dive_rows: [[0.0; 4]; 6],
                dive_key: None,
                inland_nodes: None,
                plan: None,
                init: false,
                reset_foam: false,
                steps: 0,
                foam_flip: 0,
                plan_moved: false,
                warm_pending: false,
                plan_gpu: None,
                shown_gpu: None,
                ease_left_s: 0.0,
                h0_behind: false,
                ease_gpu: None,
                plan_job: None,
                spray: false,
                foam_over: if look.options.water_features & FEAT_FOAM != 0 { eo_water::waves::FOAM_OVER_TOTAL } else { eo_water::waves::FOAM_OVER_ACTIVE },
                hulls: Vec::new(),
                hull_clock: None,
            }),
            extent: init.extent,
            field_frame: [fld.origin[0] as f32, fld.origin[1] as f32, fld.size[0] as f32, fld.size[1] as f32],
            on: std::sync::atomic::AtomicBool::new(true),
            features,
            expo_view,
            expo_frame,
            expo_on,
            extra_view,
            extra_frame,
            slopes_on,
            gg2,
            water_optics: look.options.water_optics,
            lab,
        }
    }

    /// On / off (`--no-water` keeps the flat sea instead).
    pub fn set_on(&self, on: bool) {
        self.on.store(on, Ordering::Relaxed);
        if !on { self.invalidate_water_gi(); }
    }
    pub fn on(&self) -> bool {
        self.on.load(Ordering::Relaxed)
    }
    /// Citywide signed shore-distance texture view (`RG16Float`: R signed distance m `+` water / `-` land, G beach weight).
    pub fn shore_field_view(&self) -> &wgpu::TextureView {
        &self.field_view
    }
    /// World-space shore-field frame `[origin_x, origin_z, size_x, size_z]` (m).
    pub fn field_frame(&self) -> [f32; 4] {
        self.field_frame
    }
    /// Still sea surface elevation `y` (m).
    pub fn sea_level_y(&self) -> f32 {
        eo_water::tide::sea_y() as f32 // mean sea level, plus the tide with `--real-tide` (WA2)
    }
    /// the pass may draw without multi-draw-indirect-count (`FEAT_INSTANCED`).
    /// What the sea's shaders compile in (`common_source`), for the surf
    /// strip's, which shares them.
    pub(crate) fn shader_bits(&self) -> ShaderBits {
        ShaderBits { features: self.features, parts: self.gg2, debug: debug_mode(), optics: self.water_optics }
    }

    pub fn instanced(&self) -> bool {
        self.features & FEAT_INSTANCED != 0
    }

    /// The sea's reach past the terrain grid to the south (m; stage L5: 0 by
    /// default, `CINEMATIC_SOUTH_REACH_M` under the cinematic look).
    pub fn set_south_reach(&self, m: f32) {
        self.state.lock().unwrap().south_m = m;
    }

    /// Small fixed-step surface shared with the bodies. Reuse the allocation
    /// while the player stays in the water. No readback or new pass.
    pub fn set_transport(&self, window: Option<&eo_water::near_water::Window>, eye: glam::Vec3) {
        let mut st = self.state.lock().unwrap();
        if let Some(window) = window {
            let local = window.read([eye.x.into(), eye.z.into()], 0.);
            st.particles = [local.silt as f32, local.turbulence as f32, 0., 0.];
            let surface = &window.surface;
            let target = st.near_water.get_or_insert_with(|| Box::new(eo_water::near_water::Surface {
                origin: surface.origin, cells: [[0.; 4]; eo_water::near_water::COUNT],
            }));
            target.origin = surface.origin;
            target.cells = surface.cells;
        } else {
            st.near_water = None;
            st.particles = [0.; 4];
        }
    }

    /// The water clock (seconds), the time the spectrum and the collar run on.
    pub fn set_time(&self, t: f64) {
        self.state.lock().unwrap().time = Some(t);
    }

    /// (the live game's A/B jobs) Back to the world's clock after `set_time` and `set_always`.
    pub fn release_clock(&self) {
        let mut st = self.state.lock().unwrap();
        st.time = None;
        st.always = false;
    }

    /// (dry hulls) The floating hulls the sea is not drawn inside from now on (the
    /// first `HULLS`; eo-app's moored boats nearest the camera each frame). Drawn only
    /// with `FEAT_HULLS` (`--no-dry-hulls` leaves the sea as before).
    pub fn set_hulls(&self, queue: &wgpu::Queue, hulls: &[GpuHull]) {
        let n = hulls.len().min(HULLS);
        let mut u = HullsUniform { n: [n as u32, 0, 0, 0], hulls: [GpuHull::default(); HULLS] };
        u.hulls[..n].copy_from_slice(&hulls[..n]);
        queue.write_buffer(&self.hulls_buf, 0, bytemuck::bytes_of(&u));
        let mut st = self.state.lock().unwrap();
        let now = st.time.or(st.last_time);
        let dt = match (st.hull_clock, now) {
            (Some(prev), Some(cur)) if cur > prev && (cur - prev) <= 0.25 => (cur - prev) as f32,
            _ => 1.0 / 60.0,
        };
        if let Some(cur) = now {
            st.hull_clock = Some(cur);
        }
        let prev = std::mem::take(&mut st.hulls);
        st.hulls = track_hulls(&prev, &hulls[..n], dt);
    }

    /// Generate physically grounded liquid displacement, Kelvin wake, and wave-heave
    /// impulses for floating boat hulls near the camera: moving hulls emit real
    /// horizontal velocity + bow & stern wake points, while moored hulls emit
    /// gentle heave-rate ripples proportional to actual vertical motion.
    pub fn hull_impulses(&self) -> Vec<crate::liquid::LiquidImpulse> {
        let st = self.state.lock().unwrap();
        build_hull_impulses(&st.hulls)
    }

    /// Run the FFT and take the copy every frame, whatever the gate says
    /// (a still frame must not depend on the frames before it).
    /// with it on, a change of the clock or of the sea rebuilds the
    /// whitecap foam from nothing over `WARM_S` in one frame.
    /// The clock the waves are drawn at, given the world's (a fixed test time wins).
    pub fn clock(&self, world_time: f64) -> f64 {
        self.state.lock().unwrap().time.unwrap_or(world_time)
    }

    pub fn set_always(&self, always: bool) {
        self.state.lock().unwrap().always = always;
    }

    /// the sea's inputs this frame (the renderer passes the hour and the
    /// weather in force each frame; a fixed state, from a test or a tool, holds
    /// until `set_sea(None)`).
    pub fn set_sea(&self, input: Option<SeaInput>) {
        let mut st = self.state.lock().unwrap();
        match input {
            Some(i @ SeaInput::Weather { .. }) => {
                if let Some(f) = sea_override() {
                    st.sea_in = SeaInput::Fixed(f);
                } else if !matches!(st.sea_in, SeaInput::Fixed(_)) {
                    st.sea_in = i;
                }
            }
            Some(i) => st.sea_in = i,
            None => st.sea_in = SeaInput::Weather { hour: 16.0, wind: [0.0, 0.0], severity: 0.0 },
        }
    }

    /// the swell's significant height in force (m), without cloning the plan
    /// (the surf strip reads it every frame).
    pub fn swell_hs(&self) -> Option<f32> {
        self.state.lock().unwrap().plan.as_ref().map(|p| p.state.swell.hs as f32)
    }

    /// the plan in force (its sea state, cascades and whitecap thresholds).
    pub fn plan(&self) -> Option<eo_water::waves::Plan> {
        self.state.lock().unwrap().plan.clone()
    }

    /// the plan for the sea's inputs, rebuilt when they move. (off
    /// the render thread once a plan is in force, outside captures: the old
    /// plan stays until the new one is ready; nothing per frame but a key
    /// compare.)
    fn refresh_plan(st: &mut State, time: f64) {
        use eo_water::waves;
        if st.plan_job.as_ref().is_some_and(|j| j.is_finished()) {
            if let Ok((key, plan)) = st.plan_job.take().unwrap().join() {
                Self::install_plan(st, key, plan);
            }
        }
        let (state, key) = match st.sea_in {
            SeaInput::Weather { hour, wind, severity } => {
                let key = waves::quantise(hour, wind, severity);
                // (iteration 2) the station's wind by the day of the year
                let day = eo_look::sun::day_of_year().round();
                let history = eo_water::transport::enabled() & eo_water::transport::WIND != 0;
                if st.sea_key == Some(key) && st.plan.is_some() && st.sea_day == day && !(history && st.wind_history.due(time)) {
                    return;
                }
                if st.plan_job.is_some() || (history && !st.wind_history.ready(time)) { return; }
                st.sea_day = day;
                let (h, w, sev) = waves::unquantise(key);
                let on = eo_water::switches::on();
                let target = waves::sea_state_on(day, h, w, sev, on & eo_water::switches::EXPOSURE != 0, on & eo_water::switches::STREAK_CAPS != 0);
                (if history { st.wind_history.evolve(time, target) } else { target }, key)
            }
            SeaInput::Fixed(s) => {
                st.wind_history.reset();
                if st.plan.as_ref().is_some_and(|p| p.state == s) {
                    return;
                }
                (s, [i64::MIN; 4])
            }
        };
        if st.plan.is_none() || st.always || matches!(st.sea_in, SeaInput::Fixed(_)) {
            st.plan_job = None;
            Self::install_plan(st, key, waves::Plan::with_foam(&state, st.foam_over));
        } else if st.plan_job.is_none() {
            let over = st.foam_over;
            st.plan_job = Some(std::thread::spawn(move || (key, waves::Plan::with_foam(&state, over))));
        }
    }

    fn install_plan(st: &mut State, key: [i64; 4], plan: eo_water::waves::Plan) {
        // (sea ease) the first plan is drawn outright; a later one settles in
        st.ease_left_s = if st.plan.is_some() { SEA_EASE_SPAN_S } else { 0.0 };
        st.h0_behind = true;
        st.sea_key = Some(key);
        st.plan_gpu = Some(PlanGpu::of(&plan));
        let bay = &plan.state.bay;
        BAY_WIND.store(u64::from((bay.u10 as f32).to_bits()) << 32 | u64::from((bay.dir as f32).to_bits()), std::sync::atomic::Ordering::Relaxed);
        st.plan = Some(plan);
        st.init = true;
        st.plan_moved = true;
    }

    /// one FFT step's parameters.
    fn step_params(plan: &eo_water::waves::Plan, time: f64, dt: f64) -> FftParams {
        use eo_water::waves;
        let f4 = |v: [f64; 4]| v.map(|x| x as f32);
        let st = &plan.state;
        let short_dir = plan.systems[2].dir;
        let short_u = st.bay.u10.max(0.7 * st.pacific.u10);
        FftParams {
            time: time as f32,
            dt: dt as f32,
            choppiness: plan.chop as f32,
            depth: waves::DEPTH_M as f32,
            sizes: f4(waves::SIZES),
            amp_pac: f4(plan.amp_pac),
            amp_bay: f4(plan.amp_bay),
            thr_pac: f4(plan.thr[0]),
            thr_bay: f4(plan.thr[1]),
            soft_pac: f4(plan.soft[0]),
            soft_bay: f4(plan.soft[1]),
            foam: [(1.0 / plan.foam_tau[0]) as f32, (1.0 / plan.foam_tau[1]) as f32, waves::FOAM_RATE as f32, waves::FOAM_SPREAD as f32],
            wind: [st.pacific.dir.cos() as f32, st.pacific.dir.sin() as f32, short_dir.cos() as f32, short_dir.sin() as f32],
            drift: [(waves::FOAM_DRIFT * st.pacific.u10) as f32, (waves::FOAM_DRIFT * short_u) as f32, 0.0, 0.0],
        }
    }

    pub fn stats(&self) -> WaterStats {
        self.state.lock().unwrap().stats
    }

    /// The counters of the last frame encoded: patches drawn, in the frustum, land, occluded.
    pub fn counter_buffer(&self) -> &wgpu::Buffer {
        &self.count_buf
    }

    /// The FFT's displacement layers (dx, height, dz, foam per cascade; tests).
    pub fn displacement_texture(&self) -> &wgpu::Texture {
        &self.disp_tex
    }

    /// the FFT's derivative layers (dh/dx, dh/dz, Pacific foam, bay foam per cascade; tests).
    pub fn derivative_texture(&self) -> wgpu::Texture {
        self.deriv_view.texture().clone()
    }

    /// the spectrum the GPU built (h0 per texel; tests).
    pub fn h0_buffer(&self) -> &wgpu::Buffer {
        &self.h0_buf
    }

    /// the water pass's group-0 layout, for the surf strip's pipeline (surf.rs).
    pub fn surf_layout(&self) -> &wgpu::BindGroupLayout {
        &self.draw_bgl
    }

    /// this frame's group-0 bind group (made by `encode_draw`), for the surf strip's pass.
    pub fn surf_bind_group(&self, probe_front: usize) -> Option<wgpu::BindGroup> {
        self.draw_bg.lock().unwrap().as_ref().map(|c| c.2[probe_front].clone())
    }

    // On a device using fixed draw slots, keep the normal land renderer until
    // the dive camera reaches water. Both media at the waterline then use
    // the same displaced surface and the same opaque frame copy.
    pub(crate) fn locate_fallback_dive(&self, cam: &Camera, inland: bool) {
        let wet = inland || self.submerged.as_ref().is_some_and(|(_, field)|
            field.signed_at(cam.eye.x as f64, cam.eye.z as f64) > MASK_M as f64);
        self.fallback_dive.store(wet, Ordering::Relaxed);
    }

    /// The sky and skyline that a sheltered water surface reflects are in air.
    /// Share the cove's above-water cube while swimming. Nearby receivers and
    /// their reflections still come from this frame's exact screen positions.
    pub(crate) fn cove_reflection_eye(&self, eye: glam::Vec3) -> glam::Vec3 {
        let sea = eo_water::tide::sea_y() as f32; // mean sea level, plus the tide with `--real-tide`
        let scale = eo_data::groundscale::scale() as f32;
        let x = eye.x / scale;
        let z = eye.z / scale;
        let edge = ((x + 625.0) / 48.0).min((-150.0 - x) / 48.0)
            .min((z + 3620.0) / 64.0).min((-3110.0 - z) / 40.0);
        let w = edge.min((sea + 8.0 - eye.y) / 5.0).clamp(0.0, 1.0);
        if w == 0.0 || !self.water_optics || !self.submerged.as_ref().is_some_and(|(_, f)| f.signed_at(eye.x as f64, eye.z as f64) > 0.0) {
            return eye;
        }
        let anchor = glam::Vec3::new(-365.0 * scale, sea + 1.7, -3250.0 * scale);
        eye.lerp(anchor, w * w * (3.0 - 2.0 * w))
    }

    /// (water-look, `--dive-meter`) whether the eye is under the water with the
    /// submerged camera: wet there (the habitat's map where it has one, else the
    /// shore field) and deeper than `DIVE_METER_DEPTH_M` under mean sea level.
    pub(crate) fn eye_submerged(&self, cam: &Camera, mapped_wet: Option<bool>) -> bool {
        let sea = eo_water::tide::sea_y() as f32; // mean sea level, plus the tide with `--real-tide`
        self.water_optics && self.submerged.as_ref().is_some_and(|(_, field)| {
            cam.eye.y < sea - DIVE_METER_DEPTH_M && mapped_wet.unwrap_or_else(|| field.signed_at(cam.eye.x as f64, cam.eye.z as f64) > 0.0)
        })
    }

    pub(crate) fn fallback_dive(&self) -> bool {
        self.fallback_dive.load(Ordering::Relaxed)
    }

    pub(crate) fn draw_submerged(&self, pass: &mut wgpu::RenderPass<'_>, look: &crate::look::LookGpu, front: usize) {
        if let Some((pipeline, _)) = &self.submerged
            && self.state.lock().unwrap().near_waterline
            && let Some(bg) = self.surf_bind_group(front)
        {
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, &bg, &[]);
            look.bind_main(pass);
            pass.draw(0..3, 0..1);
        }
    }

    /// the sea draws nothing this frame (all of it past the fog), nor does the strip.
    pub fn surf_fogged(&self) -> bool {
        self.state.lock().unwrap().fogged
    }

    /// (`--motion-vectors`) Write water reactive masks into `sky-velocity` using the same culled
    /// patch list and group-0 bind group built by `encode_draw`.
    pub fn draw_velocity(&self, pass: &mut wgpu::RenderPass<'_>, look: &crate::look::LookGpu, probe_front: usize) {
        let Some(pipe) = &self.vel_pipe else { return };
        if !self.on.load(Ordering::Relaxed) || self.surf_fogged() {
            return;
        }
        let Some(bg) = self.surf_bind_group(probe_front) else { return };
        pass.set_pipeline(pipe);
        pass.set_bind_group(0, &bg, &[]);
        look.bind_main(pass);
        pass.set_index_buffer(self.index_buf.slice(..), wgpu::IndexFormat::Uint32);
        pass.draw_indexed_indirect(&self.count_buf, DRAW_ARGS_OFFSET);
    }

    /// Before glass overwrites its prior image, detach if water needs
    /// to retain that image. No extra locks on frames without frost.
    pub(crate) fn retain_scene(
        &self, hdr: &wgpu::Texture, target: &wgpu::Texture, full_water: bool,
    ) -> Option<wgpu::TextureView> {
        let refresh = full_water && self.state.lock().unwrap().copy;
        SceneCopy::preserve(&self.scene, &self.device, hdr, target, refresh)
    }

    /// Bytes retained for scene copies, including a spare between switches.
    pub fn copy_bytes(&self) -> u64 {
        let scene = self.scene.lock().unwrap();
        scene.view.iter().chain(&scene.spare).map(|v| {
            u64::from(v.texture().width()) * u64::from(v.texture().height()) * 8
        }).sum()
    }

    /// Collect finished readbacks and start mapping last frame's.
    fn poll_readbacks(&self, st: &mut State) {
        let mut rbs = self.readbacks.lock().unwrap();
        for rb in rbs.iter_mut() {
            match rb.stage.load(Ordering::Acquire) {
                1 => {
                    // Recorded in a frame already submitted (update runs before this frame's encode).
                    rb.stage.store(2, Ordering::Release);
                    let flag = rb.stage.clone();
                    rb.buf.slice(..).map_async(wgpu::MapMode::Read, move |r| {
                        flag.store(if r.is_ok() { 3 } else { 0 }, Ordering::Release);
                    });
                }
                3 => {
                    let counts: [u32; 8] = match rb.buf.slice(..).get_mapped_range() {
                        Ok(v) => bytemuck::pod_read_unaligned(&v[..COUNT_BYTES as usize]),
                        Err(_) => [0; 8],
                    };
                    rb.buf.unmap();
                    rb.stage.store(0, Ordering::Release);
                    st.stats.readbacks += 1;
                    st.stats.last_counts = [counts[0], counts[1], counts[2], counts[3]];
                    st.stats.last_nearest_m = counts[4];
                    if counts[0] > 0 && (counts[4] as f32) < GATE_NEAR_M {
                        st.seen = Some(st.seen.map_or(rb.frame, |s| s.max(rb.frame)));
                    }
                }
                _ => {}
            }
        }
        st.slot = rbs.iter().position(|rb| rb.stage.load(Ordering::Acquire) == 0);
    }

    /// Per frame, before encoding: the grid, the clock, this frame's decisions
    /// (FFT and copy while water was seen lately; nothing drawn when all water
    /// is past `fog_far`, the look's range fog end), the uniforms.
    pub fn update(&self, queue: &wgpu::Queue, cam: &Camera, probe: Option<glam::Vec3>, active: bool, fog_far: f32) {
        self.update_at_time(queue, cam, probe, active, fog_far, 0.0, None, self.inland_view(cam));
    }

    pub(crate) fn update_at_time(&self, queue: &wgpu::Queue, cam: &Camera, probe: Option<glam::Vec3>, active: bool, fog_far: f32, world_time: f64, mapped_ocean: Option<crate::ocean_life::HabitatView>, inland: Option<InlandView>) {
        let mut st = self.state.lock().unwrap();
        st.active = active;
        if !active {
            return;
        }
        let time = st.time.unwrap_or(world_time);
        st.frame += 1;
        self.poll_readbacks(&mut st);
        let sea = eo_water::tide::sea_y() as f32; // mean sea level, plus the tide with `--real-tide`
        let height = (cam.eye.y - sea).max(0.0) as f64;
        st.radius = eo_water::grid::radius_for(height, cam.far as f64, st.radius);
        let snap = eo_water::grid::snap_for(st.radius);
        st.offset = eo_water::grid::offset_for(cam.eye.x as f64, cam.eye.z as f64, snap);
        // FFT and copy while water was drawn within the hold, or before any
        // readback has answered (the first frames).
        let frame = st.frame;
        // Looking down can cull every surface patch. A submerged camera still
        // needs the current wave field and the opaque scene behind the water.
        let near_sea = inland.is_none() && self.submerged.as_ref().is_some_and(|(_, field)| {
            cam.eye.y <= sea + BOX_M + cam.near
                && cam.eye.x >= self.extent[0] - 60000.0 && cam.eye.x <= self.extent[2] + 60000.0
                && cam.eye.z >= self.extent[1] - 60000.0 && cam.eye.z <= self.extent[3] + if mapped_ocean.is_some() {st.south_m} else {0.0}
                && mapped_ocean.map(|v| v.wet).unwrap_or_else(||field.signed_at(cam.eye.x as f64, cam.eye.z as f64) > 0.0)
        });
        st.near_waterline = near_sea || inland.is_some();
        // (`--water-line`) still and mean levels: a passing crest moves the
        // moment a little, and the sheet is drawn on dry pixels alone
        if crate::water_line::on() {
            let under = match inland {
                Some(lake) => lake.submerged(cam),
                None => near_sea && cam.eye.y < sea + crate::water_line::PORT_M,
            };
            st.drain_age = st.drain.age(under, cam.eye, time);
            crate::water_line::set_age(st.drain_age as f32);
        }
        let recent = st.always || near_sea
            || match st.seen {
                Some(s) => frame.saturating_sub(s) <= SEEN_HOLD_FRAMES,
                None => st.stats.readbacks == 0,
            };
        // all water past the fog's far end: draw nothing (`sea_fogged`).
        st.fogged = sea_fogged(cam, fog_far);
        if st.fft != (recent && !st.fogged) {
            crate::hitch::mark(crate::hitch::Mark::WaterFftFlip, 1);
        }
        st.fft = recent && !st.fogged;
        // Inland light needs the opaque scene, never an extra ocean FFT.
        st.copy = st.fft || inland.is_some();
        st.fft_ever |= st.fft;
        let dt = st.last_time.map(|l| (time - l).clamp(0.0, 0.1)).unwrap_or(1.0 / 60.0);
        // a clock jump (or none yet); the plan for this frame's sea.
        let jumped = st.last_time.is_none_or(|l| time < l || time - l > 0.25);
        Self::refresh_plan(&mut st, time);
        if st.fft {
            st.last_time = Some(time);
        }
        let vp = cam.view_proj();
        let mut planes = frustum_planes(vp).map(|p| p.to_array());
        // no far plane for the sea (reverse Z: plane 4 is the far one): from
        // the air it runs on past the camera's far plane into the haze; the
        // vertex shader holds such points just inside the depth range.
        planes[4] = [0.0, 0.0, 0.0, 1.0];
        let s = &eo_water::waves::SIZES; // the sea state's cascades
        // (sea ease) the plan's numbers and spectrum as drawn: a share of the
        // way to a new plan each frame the FFT runs; outright for the first plan,
        // a still (`always`), `--no-sea-ease`, the end of the span, or when
        // the sea was not drawn meanwhile (nothing to see it jump).
        let goal = st.plan_gpu.expect("waves: a plan");
        let mut share = 1.0f32;
        if st.ease_left_s > 0.0 && st.fft && !st.always && sea_ease_on() {
            st.ease_left_s -= dt;
            if st.ease_left_s > 0.0 {
                share = (1.0 - (-dt / SEA_EASE_TAU_S).exp()) as f32;
            }
        } else {
            st.ease_left_s = 0.0;
        }
        let pg = match st.shown_gpu {
            Some(s) if share < 1.0 => s.eased(&goal, share),
            _ => goal,
        };
        st.shown_gpu = Some(pg);
        // (the spectrum's share is dispatched by `encode_compute`, which marks
        // it caught up; a settle runs updates without encoding)
        st.ease_gpu = (st.fft && st.h0_behind).then_some(share);
        if st.ease_gpu.is_some() {
            queue.write_buffer(&self.ease_buf, 0, bytemuck::bytes_of(&[share, 0.0, 0.0, 0.0]));
        }
        // (iteration 2, current) the tidal current at the Gate for the sea's hour and the day
        let current = match st.sea_in {
            SeaInput::Weather { hour, .. } if self.gg2 & eo_water::switches::CURRENT != 0 => eo_water::climate::tidal_current(eo_look::sun::day_of_year(), hour),
            _ => 0.0,
        };
        // (water-look, `--sea-clarity`) the open Pacific's water on this day and sea, else the constant one
        let clarity = uw_fx_on(UW_FX_SEA_CLARITY);
        let storm = st.plan.as_ref().map_or(0.0, |p| p.state.storm);
        let dive_key = (eo_look::sun::day_of_year().round() as i64, (storm * 20.0).round() as i64, clarity);
        if self.submerged.is_some() && st.dive_key != Some(dive_key) {
            let water = if clarity { eo_water::dive::pacific(dive_key.0 as f64, dive_key.1 as f64 / 20.0) } else { eo_water::dive::PACIFIC_CONSTANT };
            let channels = eo_water::dive::Channels::of(&water, eo_water::dive::PACIFIC_REF_M);
            st.dive_rows = channels.pack();
            // Use the same RGB wavelengths as the other water masses. Keep
            // the dive's directional radiance and pack bb in its spare lanes.
            if self.features & FEAT_PROFILES != 0 {
                let p = eo_water::profiles::Profile::from_water(&water).expect("physical coastal optics");
                for i in 0..3 {
                    st.dive_rows[0][i] = (p.a[i] + p.b[i]) as f32;
                    st.dive_rows[1][i] = p.b[i] as f32;
                    st.dive_rows[2][i] = p.kd[i] as f32;
                    st.dive_rows[3 + i][3] = p.bb[i] as f32;
                }
            }
            st.dive_key = Some(dive_key);
        }
        // Only the submerged pass consumes these three RGB rows. Keep the
        // marine coefficients in the other lanes for any visible sea.
        let mut dive = st.dive_rows;
        if let Some(lake) = inland {
            let nodes = match st.inland_nodes {
                Some((key, rows)) if key == lake.openness => rows,
                _ => {
                    let rows = inland_radiance_nodes(lake.openness);
                    st.inland_nodes = Some((lake.openness, rows));
                    rows
                }
            };
            for (dst, row) in dive[3..].iter_mut().zip(nodes) {
                dst[..3].copy_from_slice(&row);
            }
        }
        let u = WaterUniform {
            view_proj: vp.to_cols_array_2d(),
            inv_view_proj: vp.inverse().to_cols_array_2d(),
            cam: [cam.eye.x, cam.eye.y, cam.eye.z, time as f32],
            fwd: { let f = cam.forward(); [f.x, f.y, f.z, st.radius as f32] },
            grid: [st.offset[0] as f32, st.offset[1] as f32, sea, BOX_M],
            field: self.field_frame,
            extent: self.extent,
            // x: EO_WATER_DEBUG (1: foam / column / shore distance; 2: beach / surf / collar), 0 off
            screen: [debug_mode(), crate::surf::hands_over(), self.features as f32, self.water_optics as u32 as f32], // y 1 while the surf strip draws (water_surf.wgsl `surf_cover`); z the shading features (`FEAT_*`); w 1 with the submerged camera's wave optics (`--water-optics`)
            flags: [st.fft as u32 as f32, probe.is_some() as u32 as f32, MASK_M, st.fft_ever as u32 as f32],
            sizes: [s[0] as f32, s[1] as f32, s[2] as f32, s[3] as f32],
            probe: { let p = probe.unwrap_or_default(); [p.x, p.y, p.z, BEACH_MASK_M] },
            bay: [BAY_SWELL, 1.0, 1.0, eo_water::current::chart_scale() as f32],
            planes,
            wv_bay: pg.wv[0],
            wv_pac: pg.wv[1],
            wv_sea: pg.wv[2],
            wv_misc: {
                let mut m = pg.wv[3];
                if let Some((aw, ah)) = st.active_size {
                    m[2] = aw as f32;
                    m[3] = ah as f32;
                }
                m
            },
            wv_mss: pg.wv[4],
            wv_expo: self.expo_frame,
            wv_gg2: [current as f32, self.gg2 as f32, self.expo_on as u32 as f32, self.slopes_on as u32 as f32],
            wv_dop: {
                let direction = if eo_water::transport::enabled() & eo_water::transport::ACTION != 0 {
                    st.plan.as_ref().map(|plan| plan.state.bay.dir)
                } else { None };
                eo_water::transport::wave_action(current, direction.unwrap_or(eo_water::waves::BAY_DIR)).map(|g| g as f32)
            },
            wv_xn: { let n = eo_water::waves::EXPO_FETCH_NODES.map(|v| v as f32); [[n[0], n[1], n[2], n[3]], [n[4], n[5], n[6], n[7]]] },
            wv_gn: { let n = eo_water::waves::EXPO_WIND_NODES.map(|v| v as f32); [[n[0], n[1], n[2], n[3]], [n[4], n[5], n[6], n[7]]] },
            wv_xa: pg.xa,
            wv_extra: self.extra_frame,
            reach: [st.south_m, mapped_ocean.map_or(0., |v| f32::from(v.canopy_bands)), mapped_ocean.map_or(0., |v| v.canopy_origin.x), mapped_ocean.map_or(0., |v| v.canopy_origin.y)],
            dive,
            transport: {
                let mut tr = st.near_water.as_ref().map_or([0.; 4], |w| [w.origin[0], w.origin[1], 0.5, 0.]);
                tr[3] = (eo_water::transport::enabled() & eo_water::transport::ACTION != 0) as u32 as f32;
                tr
            },
            // (`--water-line`) z: the sheet's age (s), 0 none
            particles: [st.particles[0], st.particles[1], st.drain_age as f32, crate::bay_water::foam_lace()],
            near_water: st.near_water.as_ref().map_or([[0.; 4]; eo_water::near_water::COUNT], |w| w.cells),
            inland: inland.map_or([0.0; 4], |v| [v.level, v.bank, v.openness, v.floor]),
            inland_bed: inland.map_or([0.0; 4], |v| [v.albedo[0], v.albedo[1], v.albedo[2], InlandView::lens_fraction(cam)]),
        };
        queue.write_buffer(&self.uniform_buf, 0, bytemuck::bytes_of(&u));
        crate::uniform_dump::note("water", bytemuck::bytes_of(&u));
        queue.write_buffer(&self.count_buf, 0, bytemuck::cast_slice(&[0u32, 0, 0, 0, u32::MAX, 0, 0, 0, self.index_count, 0, 0, 0, 0, 0, 0, 0]));
        st.steps = 0;
        st.reset_foam = false;
        st.spray = spray_on() && st.fft_ever && !st.fogged && pg.wv[2][0].max(pg.wv[2][1]) > SPRAY_WIND_MS;
        if st.fft {
            // the spectrum when the plan moved; one step on the clock, or
            // (captures, after a clock jump or a new sea) the foam's warm-up:
            // MAX_STEPS steps over the WARM_S before the clock, from no foam.
            if st.init {
                queue.write_buffer(&self.spec_buf, 0, bytemuck::bytes_of(&pg.spec));
            }
            let warm = st.always && (jumped || st.plan_moved);
            st.plan_moved = false;
            st.warm_pending |= warm;
            let warm = st.warm_pending;
            let steps: Vec<(f64, f64)> = if warm {
                let h = WARM_S / MAX_STEPS as f64;
                (0..MAX_STEPS).map(|i| (time - WARM_S + (i + 1) as f64 * h, h)).collect()
            } else {
                Vec::new()
            };
            let steps = if steps.is_empty() { vec![(time, dt)] } else { steps };
            if steps.len() == 1 {
                let p = FftParams { time: time as f32, dt: dt as f32, ..pg.step };
                queue.write_buffer(&self.fft_buf, 0, bytemuck::bytes_of(&p));
            } else {
                let mut bytes = vec![0u8; STEP_STRIDE as usize * steps.len()];
                for (i, (t, h)) in steps.iter().enumerate() {
                    let p = FftParams { time: *t as f32, dt: *h as f32, ..pg.step };
                    let at = i * STEP_STRIDE as usize;
                    bytes[at..at + std::mem::size_of::<FftParams>()].copy_from_slice(bytemuck::bytes_of(&p));
                }
                queue.write_buffer(&self.fft_buf, 0, &bytes);
            }
            st.steps = steps.len();
            st.reset_foam = warm;
            st.stats.fft_frames += 1;
        }
        if st.copy {
            st.stats.copy_frames += 1;
        }
        if st.fogged {
            st.stats.fogged_frames += 1;
        }
        st.stats.frames += 1;
    }

    /// The patch cull with the city's pyramid (inside its compute pass).
    pub fn cull_hzb(&self, pass: &mut wgpu::ComputePass<'_>, hzb_bg: &wgpu::BindGroup) {
        pass.set_pipeline(self.cull_near.as_ref().filter(|_| near_fine::active()).unwrap_or(&self.cull_hzb));
        pass.set_bind_group(0, &self.cull_bg, &[]);
        pass.set_bind_group(1, hzb_bg, &[]);
        pass.dispatch_workgroups(PATCH_COUNT.div_ceil(64), 1, 1);
    }

    /// The FFT (when water was seen lately) and, without the pyramid, the
    /// plain patch cull: one compute pass (timestamps `ts`).
    pub fn encode_compute(&self, enc: &mut wgpu::CommandEncoder, culled: bool, ts: Option<(&wgpu::QuerySet, u32)>) {
        // this frame's spectrum build, foam reset and FFT steps.
        let (fft, init, ease, reset, steps, mut side) = {
            let mut st = self.state.lock().unwrap();
            let init = st.fft && st.init;
            if init {
                st.init = false;
            }
            // (sea ease) the drawn spectrum's step toward the plan's; caught up at a share of 1
            let ease = if st.fft { st.ease_gpu.take() } else { None };
            if ease.is_some_and(|a| a >= 1.0) {
                st.h0_behind = false;
            }
            let side = st.foam_flip;
            st.foam_flip = (side + st.steps) % 2;
            st.warm_pending = false;
            (st.fft, init, ease, st.reset_foam, st.steps, side)
        };
        if reset {
            for b in &self.foam_bufs {
                enc.clear_buffer(b, 0, None);
            }
        }
        let tw = ts.map(|(q, b)| wgpu::ComputePassTimestampWrites { query_set: q, beginning_of_pass_write_index: Some(b), end_of_pass_write_index: Some(b + 1) });
        let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("water fft + cull"), timestamp_writes: tw });
        if fft {
            if init {
                pass.set_pipeline(&self.spec_init);
                pass.set_bind_group(0, &self.spec_bg, &[]);
                pass.dispatch_workgroups((N * N * CASCADES).div_ceil(64), 1, 1);
            }
            if ease.is_some() {
                pass.set_pipeline(&self.spec_ease);
                pass.set_bind_group(0, &self.spec_bg, &[]);
                pass.dispatch_workgroups((N * N * CASCADES).div_ceil(64), 1, 1);
            }
            for i in 0..steps {
                let offset = (i as u64 * STEP_STRIDE) as u32;
                pass.set_bind_group(0, &self.fft_bg[side], &[offset]);
                pass.set_pipeline(&self.fft_rows);
                pass.dispatch_workgroups(N * CASCADES, 1, 1);
                pass.set_pipeline(&self.fft_cols);
                pass.dispatch_workgroups(N * CASCADES, 1, 1);
                side = 1 - side;
            }
        }
        if !culled {
            pass.set_pipeline(&self.cull_plain);
            pass.set_bind_group(0, &self.cull_bg, &[]);
            pass.dispatch_workgroups(PATCH_COUNT.div_ceil(64), 1, 1);
        }
    }

    /// The frame copy (when water was seen lately) and the water pass; `then`
    /// Set the active DRS render sub-rectangle (`None` when DRS is off or at full scale).
    /// Call before [`Self::update`] so `WaterUniform.wv_misc.zw` matches the copy, PPR dispatch,
    /// and draw viewport without reallocating `water-frame-copy` or `water-ppr`.
    pub fn set_active_size(&self, active: Option<(u32, u32)>) {
        self.state.lock().unwrap().active_size = active;
    }

    /// draws more into the same pass after the water (the city's and the
    /// agents' glass: their pipelines test depth without writing it, so they
    /// share the pass's read-only depth).
    #[allow(clippy::too_many_arguments)]
    pub fn encode_draw(
        &self,
        enc: &mut wgpu::CommandEncoder,
        look: &crate::look::LookGpu,
        hdr: &wgpu::TextureView,
        depth: &wgpu::TextureView,
        probe_views: [&wgpu::TextureView; 2], // both cubes (bind groups made once, a capture flips the index)
        probe_front: usize,
        ts: Option<(&wgpu::QuerySet, u32)>,
        ts_ppr: Option<(&wgpu::QuerySet, u32)>,
        then: impl FnOnce(&mut wgpu::RenderPass<'_>),
    ) {
        self.encode_draw_with_backdrop(enc, look, hdr, depth, probe_views, probe_front, ts, ts_ppr, None, then);
    }

    /// Only the renderer can supply a backdrop captured immediately before this draw.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode_draw_with_backdrop(
        &self,
        enc: &mut wgpu::CommandEncoder,
        look: &crate::look::LookGpu,
        hdr: &wgpu::TextureView,
        depth: &wgpu::TextureView,
        probe_views: [&wgpu::TextureView; 2], // both cubes (bind groups made once, a capture flips the index)
        probe_front: usize,
        ts: Option<(&wgpu::QuerySet, u32)>,
        ts_ppr: Option<(&wgpu::QuerySet, u32)>,
        backdrop: Option<&wgpu::TextureView>,
        then: impl FnOnce(&mut wgpu::RenderPass<'_>),
    ) {
        let ppr_tw = ts_ppr.map(|(q, b)| wgpu::ComputePassTimestampWrites { query_set: q, beginning_of_pass_write_index: Some(b), end_of_pass_write_index: Some(b + 1) });
        let (copy, slot, fogged, spray, sea_copy, active_size, water_frame) = {
            let st = self.state.lock().unwrap();
            (st.copy, st.slot, st.fogged, st.spray, st.fft, st.active_size, st.frame)
        };
        let receiver_skipped = !fogged && crate::lab::toggle_u32("rest_meas", 0) & 128 != 0;
        let mut receiver_encoded = false;
        let ht = hdr.texture();
        let (w, h) = (ht.width(), ht.height());
        let (aw, ah) = active_size.map_or((w, h), |(x, y)| (x.clamp(1, w.max(1)), y.clamp(1, h.max(1))));
        let scene_view = self.scene.lock().unwrap().capture(&self.device, ht, backdrop, copy, active_size, |dest| {
            enc.copy_texture_to_texture(ht.as_image_copy(), dest.as_image_copy(),
                wgpu::Extent3d { width: aw, height: ah, depth_or_array_layers: 1 });
        });
        // (ppr) the target buffer at the depth's size (16 bytes while the feature is off)
        let ppr_on = self.features & FEAT_PPR != 0;
        let (dw, dh) = (depth.texture().width(), depth.texture().height());
        let (adw, adh) = active_size.map_or((dw, dh), |(x, y)| (x.clamp(1, dw.max(1)), y.clamp(1, dh.max(1))));
        let ppr_buf = {
            let mut pb = self.ppr.lock().unwrap();
            if pb.as_ref().is_none_or(|p| p.0 != dw || p.1 != dh) {
                let size = if ppr_on { dw as u64 * dh as u64 * 4 } else { 16 };
                let b = self.device.create_buffer(&wgpu::BufferDescriptor { label: Some("water-ppr"), size, usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
                *pb = Some((dw, dh, b));
            }
            pb.as_ref().unwrap().2.clone()
        };
        let mut dispatched = false;
        if sea_copy && ppr_on && !fogged {
            let pbg = {
                let mut cache = self.ppr_bg.lock().unwrap();
                let dt = depth.texture();
                if cache.as_ref().is_none_or(|(d, b, _)| d != dt || *b != ppr_buf) {
                    crate::hitch::mark(crate::hitch::Mark::BindGroupCreated, 2);
                    let g = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some("water-ppr-bg"),
                        layout: &self.ppr_bgl,
                        entries: &[
                            wgpu::BindGroupEntry { binding: 0, resource: self.uniform_buf.as_entire_binding() },
                            wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(depth) },
                            wgpu::BindGroupEntry { binding: 2, resource: ppr_buf.as_entire_binding() },
                        ],
                    });
                    *cache = Some((dt.clone(), ppr_buf.clone(), g));
                }
                cache.as_ref().unwrap().2.clone()
            };
            enc.clear_buffer(&ppr_buf, 0, None);
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("water-ppr"), timestamp_writes: ppr_tw });
            pass.set_pipeline(&self.ppr_pipe);
            pass.set_bind_group(0, &pbg, &[]);
            pass.dispatch_workgroups(adw.div_ceil(8), adh.div_ceil(8), 1);
            dispatched = true;
        } else if ppr_tw.is_some() {
            enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("water-ppr (none)"), timestamp_writes: ppr_tw });
        }
        let bg = {
            let mut cache = self.draw_bg.lock().unwrap();
            let dt = depth.texture();
            let received = self.water_gi_active();
            let stale = cache.as_ref().is_none_or(|(d, s, _, lit)| d != dt || s != scene_view.texture() || *lit != received);
            if stale {
                crate::hitch::mark(crate::hitch::Mark::BindGroupCreated, 2);
                let g = probe_views.map(|probe_view| {
                    let mut entries = vec![
                        wgpu::BindGroupEntry { binding: 0, resource: self.uniform_buf.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&self.field_view) },
                        wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(&self.disp_view) },
                        wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(&self.deriv_view) },
                        wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::Sampler(&self.repeat) },
                        wgpu::BindGroupEntry { binding: 5, resource: wgpu::BindingResource::Sampler(&self.clamp) },
                        wgpu::BindGroupEntry { binding: 6, resource: wgpu::BindingResource::TextureView(depth) },
                        wgpu::BindGroupEntry { binding: 7, resource: wgpu::BindingResource::TextureView(&scene_view) },
                        wgpu::BindGroupEntry { binding: 8, resource: wgpu::BindingResource::TextureView(probe_view) },
                        wgpu::BindGroupEntry { binding: 9, resource: wgpu::BindingResource::Sampler(&self.probe_sampler) },
                        wgpu::BindGroupEntry { binding: 10, resource: wgpu::BindingResource::TextureView(&self.detail_view) },
                        wgpu::BindGroupEntry { binding: 11, resource: wgpu::BindingResource::TextureView(look.sky.atmo_tables().0) },
                        wgpu::BindGroupEntry { binding: 12, resource: wgpu::BindingResource::TextureView(look.sky.atmo_tables().1) },
                        wgpu::BindGroupEntry { binding: 13, resource: self.draw_buf.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 14, resource: ppr_buf.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 25, resource: look.sky.column_buffer().as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 15, resource: wgpu::BindingResource::TextureView(&self.expo_view) },
                        wgpu::BindGroupEntry { binding: 18, resource: wgpu::BindingResource::TextureView(&self.extra_view) },
                        wgpu::BindGroupEntry { binding: 19, resource: wgpu::BindingResource::Sampler(&self.clamp) },
                        wgpu::BindGroupEntry { binding: 21, resource: wgpu::BindingResource::TextureView(look.sky.cloud_refl_view()) },
                        wgpu::BindGroupEntry { binding: 22, resource: wgpu::BindingResource::TextureView(&self.foam_view) },
                        wgpu::BindGroupEntry { binding: 30, resource: self.hulls_buf.as_entire_binding() },
                    ];
                    if let Some(r) = &self.irradiance {
                        entries.push(wgpu::BindGroupEntry { binding: 23, resource: wgpu::BindingResource::TextureView(r.texture(received)) });
                    }
                    if let Some(view) = &self.canopy_view {
                        entries.push(wgpu::BindGroupEntry { binding: 20, resource: wgpu::BindingResource::TextureView(view) });
                    }
                    if self.submerged.is_some() {
                        let (lut, samp) = look.camera_lut();
                        entries.push(wgpu::BindGroupEntry { binding: 16, resource: wgpu::BindingResource::TextureView(lut) });
                        entries.push(wgpu::BindGroupEntry { binding: 17, resource: wgpu::BindingResource::Sampler(samp) });
                    }
                    crate::lumen_haze::receivers::bind(&look.sky.haze_receivers, &mut entries);
                    self.device.create_bind_group(&wgpu::BindGroupDescriptor { label: Some("water-draw-bg"), layout: &self.draw_bgl, entries: &entries })
                });
                *cache = Some((dt.clone(), scene_view.texture().clone(), g, received)); // one per probe cube
            }
            cache.as_ref().unwrap().2[probe_front].clone()
        };
        {
            let tw = ts.map(|(q, b)| wgpu::RenderPassTimestampWrites { query_set: q, beginning_of_pass_write_index: Some(b), end_of_pass_write_index: Some(b + 1) });
            let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some(crate::small_tiles::label("water")),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: hdr,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations { load: wgpu::LoadOp::Load, store: wgpu::StoreOp::Store },
                })],
                // Read-only depth: tested against and sampled in the same pass.
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment { view: depth, depth_ops: None, stencil_ops: None }),
                timestamp_writes: tw,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            if (aw, ah) != (w, h) {
                pass.set_viewport(0.0, 0.0, aw as f32, ah as f32, 0.0, 1.0);
                pass.set_scissor_rect(0, 0, aw, ah);
            }
            if !fogged && !receiver_skipped {
                pass.set_pipeline(if sea_copy { &self.draw_copy } else { &self.draw_blend });
                pass.set_bind_group(0, &bg, &[]);
                look.bind_main(&mut pass);
                pass.set_index_buffer(self.index_buf.slice(..), wgpu::IndexFormat::Uint32);
                pass.draw_indexed_indirect(&self.count_buf, DRAW_ARGS_OFFSET); // every patch the cull kept, one instance each
                receiver_encoded = true;
                if spray {
                    // the spray, same bind groups
                    pass.set_pipeline(&self.spray);
                    pass.draw(0..SPRAY_SLOTS * 6, 0..1);
                }
            }
            then(&mut pass);
        }
        self.ppr_evidence.record(|| ppr_evidence::Draw {
            water_frame,
            shader_enabled: ppr_on,
            sea_copy,
            fogged,
            receiver_skipped,
            dispatched,
            receiver_encoded,
            active_size: [adw, adh],
            buffer_bytes: ppr_buf.size(),
            // The lazy closure only runs for a shot candidate. No extra work
            // on gameplay, timed frames or frames outside the shot window.
            replay: (receiver_encoded && sea_copy && receiver_mask::requested())
                .then(|| self.replay_copy(enc, look, &bg, ht, depth, [aw, ah])),
        });
        // The counters of this frame, for the gate (mapped next frame, read when ready).
        if let Some(i) = slot {
            let frame = self.state.lock().unwrap().frame;
            let mut rbs = self.readbacks.lock().unwrap();
            if rbs[i].stage.load(Ordering::Acquire) == 0 {
                enc.copy_buffer_to_buffer(&self.count_buf, 0, &rbs[i].buf, 0, COUNT_BYTES);
                rbs[i].stage.store(1, Ordering::Release);
                rbs[i].frame = frame;
            }
        }
    }
}

/// (`FEAT_FOAM_LACE`, `--no-water-foam-lace`) Deterministic seamless 512² mipmapped
/// fluid-advected ocean foam atlas, generated once per process and cached:
/// - R: reticulated foam network (broad upwelling boils -> dark teal windows,
///      curved perforated bridges, and delicate gossamer hairline filaments)
/// - G: 3D billowing cauliflower foam mound height for sculpted micro-relief normals
/// - B: diffused subsurface aerated bubble plume cloud beneath and around foam mats
/// - A: fine bubbly stipple, micro-pinholes & frayed edge fizz
fn foam_atlas_mips() -> &'static [(u32, Vec<[u8; 4]>)] {
    static CACHE: std::sync::OnceLock<Vec<(u32, Vec<[u8; 4]>)>> = std::sync::OnceLock::new();
    CACHE.get_or_init(|| {
        const N: usize = 512;
        const VN: usize = 256;

        struct Rng(u64);
        impl Rng {
            fn new(seed: u64) -> Self {
                Self(seed ^ 0x9e3779b97f4a7c15)
            }
            fn next_u64(&mut self) -> u64 {
                self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
                let mut z = self.0;
                z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
                z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
                z ^ (z >> 31)
            }
            fn f32(&mut self) -> f32 {
                ((self.next_u64() >> 40) as f32) * (1.0 / 16_777_216.0)
            }
        }

        #[inline]
        fn fade(t: f32) -> f32 {
            t * t * t * (t * (t * 6.0 - 15.0) + 10.0)
        }
        #[inline]
        fn smoothstep(e0: f32, e1: f32, x: f32) -> f32 {
            let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
            t * t * (3.0 - 2.0 * t)
        }

        struct GradGrid {
            freq: usize,
            gx: Vec<f32>,
            gy: Vec<f32>,
        }
        impl GradGrid {
            fn new(freq: usize, rng: &mut Rng) -> Self {
                let len = freq * freq;
                let (mut gx, mut gy) = (Vec::with_capacity(len), Vec::with_capacity(len));
                for _ in 0..len {
                    let a = rng.f32() * std::f32::consts::TAU;
                    gx.push(a.cos());
                    gy.push(a.sin());
                }
                Self { freq, gx, gy }
            }
            #[inline]
            fn sample(&self, u: f32, v: f32) -> f32 {
                let f = self.freq as f32;
                let px = u.rem_euclid(1.0) * f;
                let py = v.rem_euclid(1.0) * f;
                let ix = px.floor() as usize % self.freq;
                let iy = py.floor() as usize % self.freq;
                let ix1 = (ix + 1) % self.freq;
                let iy1 = (iy + 1) % self.freq;
                let fx = px - px.floor();
                let fy = py - py.floor();
                let (sx, sy) = (fade(fx), fade(fy));
                let (i00, i10, i01, i11) = (iy * self.freq + ix, iy * self.freq + ix1, iy1 * self.freq + ix, iy1 * self.freq + ix1);
                let n00 = self.gx[i00] * fx + self.gy[i00] * fy;
                let n10 = self.gx[i10] * (fx - 1.0) + self.gy[i10] * fy;
                let n01 = self.gx[i01] * fx + self.gy[i01] * (fy - 1.0);
                let n11 = self.gx[i11] * (fx - 1.0) + self.gy[i11] * (fy - 1.0);
                let nx0 = n00 + (n10 - n00) * sx;
                let nx1 = n01 + (n11 - n01) * sx;
                (nx0 + (nx1 - nx0) * sy) * std::f32::consts::SQRT_2
            }
        }

        #[inline]
        fn sample_pow2(field: &[f32], side: usize, x: f32, y: f32) -> f32 {
            let mask = side - 1;
            let (fx, fy) = (x.floor(), y.floor());
            let (tx, ty) = (x - fx, y - fy);
            let x0 = (fx as i32 as usize) & mask;
            let y0 = (fy as i32 as usize) & mask;
            let (x1, y1) = ((x0 + 1) & mask, (y0 + 1) & mask);
            let (r0, r1) = (y0 * side, y1 * side);
            let a = field[r0 + x0] + (field[r0 + x1] - field[r0 + x0]) * tx;
            let b = field[r1 + x0] + (field[r1 + x1] - field[r1 + x0]) * tx;
            a + (b - a) * ty
        }

        fn periodic_blur(src: &[f32], radius: usize, passes: usize) -> Vec<f32> {
            if radius == 0 || passes == 0 {
                return src.to_vec();
            }
            let mut cur = src.to_vec();
            let mut tmp = vec![0.0f32; N * N];
            let inv = 1.0 / (2 * radius + 1) as f32;
            for _ in 0..passes {
                for y in 0..N {
                    let row = y * N;
                    let mut sum = 0.0f32;
                    for k in -(radius as isize)..=(radius as isize) {
                        sum += cur[row + (k.rem_euclid(N as isize) as usize)];
                    }
                    for x in 0..N {
                        tmp[row + x] = sum * inv;
                        sum += cur[row + ((x + radius + 1) & (N - 1))] - cur[row + ((x + N - radius) & (N - 1))];
                    }
                }
                for x in 0..N {
                    let mut sum = 0.0f32;
                    for k in -(radius as isize)..=(radius as isize) {
                        sum += tmp[(k.rem_euclid(N as isize) as usize) * N + x];
                    }
                    for y in 0..N {
                        cur[y * N + x] = sum * inv;
                        sum += tmp[((y + radius + 1) & (N - 1)) * N + x] - tmp[((y + N - radius) & (N - 1)) * N + x];
                    }
                }
            }
            cur
        }

        // Build 2D compressible + curl velocity field parameterized directly by target peak speed
        // in pixels/step: u = +grad(phi) + curl(psi). Scaling each potential octave by
        // `speed_px * N / (2*pi*freq)` ensures upwelling boils genuinely evacuate rounded dark
        // basins across all three power-law scales into connected sweeping foam bridges & mats.
        fn build_vel(div_octs: &[(usize, f32)], curl_octs: &[(usize, f32)], rng: &mut Rng) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
            let mut phi = vec![0.0f32; VN * VN];
            let mut psi = vec![0.0f32; VN * VN];
            let inv_vn = 1.0 / VN as f32;
            for &(p, speed_px) in div_octs {
                let g = GradGrid::new(p, rng);
                let amp = speed_px * (N as f32) / (std::f32::consts::TAU * p as f32);
                for y in 0..VN {
                    let v = (y as f32 + 0.5) * inv_vn;
                    for x in 0..VN {
                        let u = (x as f32 + 0.5) * inv_vn;
                        phi[y * VN + x] += g.sample(u, v) * amp;
                    }
                }
            }
            for &(p, speed_px) in curl_octs {
                let g = GradGrid::new(p, rng);
                let amp = speed_px * (N as f32) / (std::f32::consts::TAU * p as f32);
                for y in 0..VN {
                    let v = (y as f32 + 0.5) * inv_vn;
                    for x in 0..VN {
                        let u = (x as f32 + 0.5) * inv_vn;
                        psi[y * VN + x] += g.sample(u, v) * amp;
                    }
                }
            }
            let (mut vx, mut vy, mut div) = (vec![0.0f32; VN * VN], vec![0.0f32; VN * VN], vec![0.0f32; VN * VN]);
            let vm = VN - 1;
            let inv_2h = 1.0 / (2.0 * (N / VN) as f32);
            for y in 0..VN {
                let (ym, yp) = ((y + VN - 1) & vm, (y + 1) & vm);
                for x in 0..VN {
                    let (xm, xp) = ((x + VN - 1) & vm, (x + 1) & vm);
                    let dphi_dx = (phi[y * VN + xp] - phi[y * VN + xm]) * inv_2h;
                    let dphi_dy = (phi[yp * VN + x] - phi[ym * VN + x]) * inv_2h;
                    let dpsi_dx = (psi[y * VN + xp] - psi[y * VN + xm]) * inv_2h;
                    let dpsi_dy = (psi[yp * VN + x] - psi[ym * VN + x]) * inv_2h;
                    vx[y * VN + x] = dphi_dx + dpsi_dy;
                    vy[y * VN + x] = dphi_dy - dpsi_dx;
                }
            }
            for y in 0..VN {
                let (ym, yp) = ((y + VN - 1) & vm, (y + 1) & vm);
                for x in 0..VN {
                    let (xm, xp) = ((x + VN - 1) & vm, (x + 1) & vm);
                    div[y * VN + x] = (vx[y * VN + xp] - vx[y * VN + xm] + vy[yp * VN + x] - vy[ym * VN + x]) * inv_2h;
                }
            }
            (vx, vy, div)
        }

        fn advect_mass(rho: &[f32], vx: &[f32], vy: &[f32], div: &[f32], dt: f32, max_rho: f32) -> Vec<f32> {
            let mut next = vec![0.0f32; N * N];
            let v_scale = (VN as f32) / (N as f32);
            for y in 0..N {
                let fy = y as f32;
                let vy_c = fy * v_scale;
                for x in 0..N {
                    let fx = x as f32;
                    let vx_c = fx * v_scale;
                    let ux0 = sample_pow2(vx, VN, vx_c, vy_c);
                    let uy0 = sample_pow2(vy, VN, vx_c, vy_c);
                    let mx = fx - 0.5 * dt * ux0;
                    let my = fy - 0.5 * dt * uy0;
                    let (mxc, myc) = (mx * v_scale, my * v_scale);
                    let uxm = sample_pow2(vx, VN, mxc, myc);
                    let uym = sample_pow2(vy, VN, mxc, myc);
                    let r_prev = sample_pow2(rho, N, fx - dt * uxm, fy - dt * uym);
                    let d_mid = sample_pow2(div, VN, mxc, myc);
                    let amp = (-d_mid * dt).clamp(-1.6, 1.6).exp();
                    next[y * N + x] = (r_prev * amp).min(max_rho);
                }
            }
            next
        }

        // Pure divergence-free passive scalar advection: stretches zero-contours into organic 1D
        // curved gossamer hairline veins across evacuated dark water pools (zero point sinks).
        fn advect_passive(f: &[f32], vx: &[f32], vy: &[f32], dt: f32) -> Vec<f32> {
            let mut next = vec![0.0f32; N * N];
            let v_scale = (VN as f32) / (N as f32);
            for y in 0..N {
                let fy = y as f32;
                let vy_c = fy * v_scale;
                for x in 0..N {
                    let fx = x as f32;
                    let vx_c = fx * v_scale;
                    let ux0 = sample_pow2(vx, VN, vx_c, vy_c);
                    let uy0 = sample_pow2(vy, VN, vx_c, vy_c);
                    let mx = fx - 0.5 * dt * ux0;
                    let my = fy - 0.5 * dt * uy0;
                    let (mxc, myc) = (mx * v_scale, my * v_scale);
                    let uxm = sample_pow2(vx, VN, mxc, myc);
                    let uym = sample_pow2(vy, VN, mxc, myc);
                    next[y * N + x] = sample_pow2(f, N, fx - dt * uxm, fy - dt * uym);
                }
            }
            next
        }

        fn zero_contour_veins(f: &[f32], half_width_px: f32) -> Vec<f32> {
            let mut out = vec![0.0f32; N * N];
            let mask = N - 1;
            for y in 0..N {
                let (ym, yp) = ((y + N - 1) & mask, (y + 1) & mask);
                for x in 0..N {
                    let (xm, xp) = ((x + N - 1) & mask, (x + 1) & mask);
                    let val = f[y * N + x];
                    let gx = (f[y * N + xp] - f[y * N + xm]) * 0.5;
                    let gy = (f[yp * N + x] - f[ym * N + x]) * 0.5;
                    let dist_px = val.abs() / (gx * gx + gy * gy).sqrt().max(0.004);
                    out[y * N + x] = 1.0 - smoothstep(half_width_px * 0.35, half_width_px * 1.45, dist_px);
                }
            }
            out
        }

        let mut rng = Rng::new(0x5f_f0a5_2039_u64);
        let inv_n = 1.0 / N as f32;

        // Stage 1: Macro upwelling boils (p = 3, 5 -> ~170 & 102 px pools) + strong curl swirl.
        // Starting from uniform mass rho = 1.0 guarantees displaced foam accumulates into a
        // continuous curved network enclosing large rounded dark water windows.
        let (vx1, vy1, div1) = build_vel(&[(3, 9.5), (5, 5.8)], &[(2, 11.0), (4, 7.2), (7, 3.8)], &mut rng);
        let mut rho_macro = vec![1.0f32; N * N];
        for step in 0..5 {
            rho_macro = advect_mass(&rho_macro, &vx1, &vy1, &div1, 0.78, 7.0);
            if step == 2 {
                rho_macro = periodic_blur(&rho_macro, 1, 1);
            }
        }

        // Stage 2: Medium boils (p = 7, 11 -> ~73 & 46 px curved teardrop windows) + curl eddies.
        let (vx2, vy2, div2) = build_vel(&[(7, 6.8), (11, 4.4)], &[(6, 6.4), (10, 4.2)], &mut rng);
        let mut rho_mid = rho_macro.clone();
        for _ in 0..5 {
            rho_mid = advect_mass(&rho_mid, &vx2, &vy2, &div2, 0.74, 8.5);
        }

        // Stage 3: Small boil windows & pinholes (p = 18, 30 -> ~28 & 17 px rounded holes in ridges).
        let (vx3, vy3, div3) = build_vel(&[(18, 3.0), (30, 1.9)], &[(16, 3.2), (28, 2.0)], &mut rng);
        let mut rho_fin = rho_mid.clone();
        for _ in 0..4 {
            rho_fin = advect_mass(&rho_fin, &vx3, &vy3, &div3, 0.70, 9.0);
        }

        // Stage 4: Delicate frothy nested sub-webs & incompressible curl-warped 1D silk veins
        // spanning the evacuated dark emerald water basins.
        let mut sub_web = vec![0.85f32; N * N];
        for _ in 0..3 {
            sub_web = advect_mass(&sub_web, &vx2, &vy2, &div2, 0.62, 5.5);
        }
        for _ in 0..3 {
            sub_web = advect_mass(&sub_web, &vx3, &vy3, &div3, 0.62, 6.0);
        }

        let (vcx, vcy, _) = build_vel(&[], &[(4, 10.5), (9, 6.2), (17, 3.2), (30, 1.5)], &mut rng);
        let (gva1, gva2) = (GradGrid::new(6, &mut rng), GradGrid::new(13, &mut rng));
        let (gvb1, gvb2) = (GradGrid::new(9, &mut rng), GradGrid::new(21, &mut rng));
        let (mut sf_a, mut sf_b) = (vec![0.0f32; N * N], vec![0.0f32; N * N]);
        for y in 0..N {
            let v = (y as f32 + 0.5) * inv_n;
            for x in 0..N {
                let u = (x as f32 + 0.5) * inv_n;
                sf_a[y * N + x] = gva1.sample(u, v) * 0.64 + gva2.sample(u, v) * 0.36;
                sf_b[y * N + x] = gvb1.sample(u, v) * 0.58 + gvb2.sample(u, v) * 0.42;
            }
        }
        for _ in 0..4 {
            sf_a = advect_passive(&sf_a, &vcx, &vcy, 0.78);
            sf_b = advect_passive(&sf_b, &vcx, &vcy, 0.62);
        }
        let vein_primary = zero_contour_veins(&sf_a, 1.35);
        let vein_fine = zero_contour_veins(&sf_b, 1.05);

        let puff0 = GradGrid::new(6, &mut rng);
        let puff1 = GradGrid::new(12, &mut rng);
        let puff2 = GradGrid::new(24, &mut rng);
        let puff3 = GradGrid::new(48, &mut rng);
        let puff4 = GradGrid::new(96, &mut rng);
        let puff5 = GradGrid::new(176, &mut rng);
        let vein_mod1 = GradGrid::new(4, &mut rng);
        let vein_mod2 = GradGrid::new(10, &mut rng);
        let plume_mod1 = GradGrid::new(3, &mut rng);
        let plume_mod2 = GradGrid::new(9, &mut rng);

        let pillow_broad = periodic_blur(&rho_macro, 6, 2);
        let pillow_mid = periodic_blur(&rho_fin, 2, 1);

        let mut plume_src = vec![0.0f32; N * N];
        for i in 0..N * N {
            let p_main = 1.0 - (-rho_fin[i] * 0.55).exp();
            let p_mac = 1.0 - (-rho_macro[i] * 0.52).exp();
            plume_src[i] = smoothstep(0.16, 0.85, p_main * 0.62 + p_mac * 0.48);
        }
        let plume_wide = periodic_blur(&plume_src, 14, 2);
        let plume_tight = periodic_blur(&plume_src, 4, 2);

        let mut raw_net = vec![0.0f32; N * N];
        let mut raw_h = vec![0.0f32; N * N];
        let mut raw_b = vec![0.0f32; N * N];
        let mut raw_a = vec![0.0f32; N * N];
        let mut hist = [0u32; 512];

        for y in 0..N {
            let v = (y as f32 + 0.5) * inv_n;
            for x in 0..N {
                let u = (x as f32 + 0.5) * inv_n;
                let i = y * N + x;

                let n0 = 0.5 + 0.5 * puff0.sample(u, v);
                let n1 = 0.5 + 0.5 * puff1.sample(u, v);
                let n2 = 0.5 + 0.5 * puff2.sample(u, v);
                let n3 = 0.5 + 0.5 * puff3.sample(u, v);
                let n4 = 0.5 + 0.5 * puff4.sample(u, v);
                let n5 = 0.5 + 0.5 * puff5.sample(u, v);
                let billow_macro = (n0 * 0.36 + n1 * 0.38 + n2 * 0.26).clamp(0.0, 1.0);
                let cauliflower = (n1 * 0.36 + n2 * 0.32 + n3 * 0.20 + n4 * 0.12).clamp(0.0, 1.0);
                let micro_froth = (n3 * 0.24 + n4 * 0.40 + n5 * 0.36).clamp(0.0, 1.0);

                let m_fin = 1.0 - (-rho_fin[i] * 0.64).exp();
                let m_mid = 1.0 - (-rho_mid[i] * 0.52).exp();
                let bridge = (m_fin * 0.76 + m_mid * 0.32) * (0.74 + 0.36 * cauliflower);

                let vm = smoothstep(-0.35, 0.42, vein_mod1.sample(u, v) * 0.6 + vein_mod2.sample(u, v) * 0.4);
                let in_pool = 1.0 - smoothstep(0.36, 0.74, bridge);
                let near_mat = smoothstep(0.02, 0.55, plume_wide[i]);
                let froth_fray = smoothstep(0.14, 0.74, micro_froth * 0.68 + cauliflower * 0.32);
                let nested_lace = smoothstep(0.72, 2.25, sub_web[i]) * (0.55 + 0.45 * froth_fray) * (0.42 + 0.58 * near_mat);
                let silk_a = vein_primary[i] * (0.45 + 0.55 * vm) * (0.62 + 0.38 * froth_fray) * (0.55 + 0.45 * near_mat);
                let silk_b = vein_fine[i] * (0.42 + 0.58 * (1.0 - vm)) * (0.58 + 0.42 * froth_fray) * (0.48 + 0.52 * near_mat);
                let gossamer = (nested_lace * 0.80).max(silk_a * 0.94).max(silk_b * 0.86) * in_pool;

                let net_raw = bridge.max(gossamer * 0.86).clamp(0.0, 1.0);

                let dome_mac = (1.0 - (-pillow_broad[i] * 0.56).exp()).powf(0.65);
                let dome_mid = (1.0 - (-pillow_mid[i] * 0.85).exp()).powf(0.70);
                let dome = smoothstep(0.08, 0.88, dome_mac * 0.42 + dome_mid * 0.58);
                let crest_lump = smoothstep(0.10, 0.88, billow_macro * 0.58 + cauliflower * 0.30 + micro_froth * 0.12);
                let h = (dome * (0.14 + 0.86 * crest_lump) + gossamer * 0.04).clamp(0.0, 1.0);

                let pmod = 0.52 + 0.64 * (0.5 + 0.5 * (plume_mod1.sample(u, v) * 0.6 + plume_mod2.sample(u, v) * 0.4));
                let oi = ((y + N - 4) & (N - 1)) * N + ((x + 5) & (N - 1));
                let plume = smoothstep(0.14, 0.84, (plume_tight[i] * 0.58 + plume_wide[oi] * 0.52) * pmod);

                let pores = smoothstep(0.06, 0.52, rho_fin[i] * 0.65 + gossamer * 0.35);
                let fizz = smoothstep(0.18, 0.76, micro_froth * (0.48 + 0.52 * pores));

                raw_net[i] = net_raw;
                raw_h[i] = h;
                raw_b[i] = plume;
                raw_a[i] = fizz;
                hist[((net_raw * 511.0) as usize).min(511)] += 1;
            }
        }

        let mut cdf = [0.0f32; 512];
        let mut acc = 0u32;
        let inv_tot = 1.0 / (N * N) as f32;
        let (mut q10, mut q90, mut got10, mut got90) = (0.05f32, 0.75f32, false, false);
        for b in 0..512 {
            acc += hist[b];
            let c = acc as f32 * inv_tot;
            cdf[b] = c;
            if !got10 && c >= 0.10 {
                q10 = b as f32 / 511.0;
                got10 = true;
            }
            if !got90 && c >= 0.90 {
                q90 = b as f32 / 511.0;
                got90 = true;
            }
        }

        let mut base = vec![[0u8; 4]; N * N];
        for i in 0..N * N {
            let v = raw_net[i];
            let fb = v * 511.0;
            let b0 = (fb.floor() as usize).min(511);
            let b1 = (b0 + 1).min(511);
            let rank = cdf[b0] + (cdf[b1] - cdf[b0]) * (fb - fb.floor());
            let lin = ((v - q10) / (q90 - q10).max(0.05)).clamp(0.0, 1.0);
            let net_final = (lin * 0.52 + rank * 0.48).clamp(0.0, 1.0);
            base[i] = [
                (net_final * 255.0 + 0.5) as u8,
                (raw_h[i] * 255.0 + 0.5) as u8,
                (raw_b[i] * 255.0 + 0.5) as u8,
                (raw_a[i] * 255.0 + 0.5) as u8,
            ];
        }

        foam_mips(N, base)
    })
}

fn foam_mips(side: usize, base: Vec<[u8; 4]>) -> Vec<(u32, Vec<[u8; 4]>)> {
    // Full periodic 2x2 box-filtered mip chain (512 -> 1) for hardware trilinear anti-aliasing.
    let mut mips = vec![(side as u32, base)];
    while mips.last().unwrap().0 > 1 {
        let (ps, prev) = mips.last().unwrap();
        let ps = *ps as usize;
        let ns = ps / 2;
        let mut next = vec![[0u8; 4]; ns * ns];
        for y in 0..ns {
            let (y0, y1) = (y * 2, y * 2 + 1);
            for x in 0..ns {
                let (x0, x1) = (x * 2, x * 2 + 1);
                let a = prev[y0 * ps + x0];
                let b = prev[y0 * ps + x1];
                let c = prev[y1 * ps + x0];
                let d = prev[y1 * ps + x1];
                let mut out = [0u8; 4];
                for ch in 0..4 {
                    out[ch] = ((a[ch] as u16 + b[ch] as u16 + c[ch] as u16 + d[ch] as u16 + 2) / 4) as u8;
                }
                next[y * ns + x] = out;
            }
        }
        mips.push((ns as u32, next));
    }
    mips
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::look::{self, ShaderFeatures};

    #[test]
    #[ignore = "requires a GPU for HDR texture copies and readback"]
    fn water_glass_shared_copy_keeps_previous_frame_gpu() {
        let opts = crate::GpuOptions::default();
        let ctx = crate::GpuContext::new(crate::GpuContext::create_instance(&opts), None, opts)
            .expect("water and glass copy test requires a GPU adapter");
        let d = &ctx.device;
        let size = wgpu::Extent3d { width: 32, height: 1, depth_or_array_layers: 1 };
        let texture = |width, format| d.create_texture(&wgpu::TextureDescriptor {
            label: None, size: wgpu::Extent3d { width, ..size }, mip_level_count: 1,
            sample_count: 1, dimension: wgpu::TextureDimension::D2, format,
            usage: wgpu::TextureUsages::COPY_SRC | wgpu::TextureUsages::COPY_DST | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let [hdr, a, b] = std::array::from_fn(|_| texture(32, look::HDR_FORMAT));
        assert!(!SceneCopy::compatible(&hdr, &hdr));
        assert!(!SceneCopy::compatible(&hdr, &texture(16, look::HDR_FORMAT)));
        assert!(!SceneCopy::compatible(&hdr, &texture(32, wgpu::TextureFormat::Rgba8Unorm)));
        let mut glass = a.create_view(&Default::default());
        let scene = Mutex::new(SceneCopy { view: Some(b.create_view(&Default::default())), spare: None });
        let read = d.create_buffer(&wgpu::BufferDescriptor {
            label: None, size: 256, usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let layout = wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(256), rows_per_image: None };
        // Fresh glass every frame. A skipped water refresh must retain
        // the previous image. A partial draw must also retain the old border.
        let mut previous = [0u16; 128];
        let mut draws = 0;
        for (frame, (copy, active)) in [
            (true, None), (true, None), (false, None), (false, None),
            (true, None), (false, None), (true, None), (true, Some((16, 1))),
            (true, None), (true, Some((32, 1))), (false, None), (true, None),
        ].into_iter().enumerate() {
            let pixels = [0x3c00u16 + frame as u16; 128];
            ctx.queue.write_texture(hdr.as_image_copy(), bytemuck::cast_slice(&pixels), layout, size);
            let share = copy && active.is_none();
            if let Some(next) = SceneCopy::preserve(&scene, d, &hdr, glass.texture(), share) {
                glass = next;
            }
            let mut enc = d.create_command_encoder(&Default::default());
            enc.copy_texture_to_texture(hdr.as_image_copy(), glass.texture().as_image_copy(), size);
            let mut copies = 1;
            let width = active.map_or(32, |(w, _)| w);
            let view = scene.lock().unwrap().capture(d, &hdr, Some(&glass), copy, active, |dest| {
                copies += 1;
                enc.copy_texture_to_texture(hdr.as_image_copy(), dest.as_image_copy(), wgpu::Extent3d { width, ..size });
            });
            assert_eq!(copies, if copy && !share { 2 } else { 1 });
            assert_eq!(view.texture() == glass.texture(), share);
            assert!([&a, &b].contains(&view.texture()) && [&a, &b].contains(&glass.texture()));
            enc.copy_texture_to_buffer(view.texture().as_image_copy(), wgpu::TexelCopyBufferInfo {
                buffer: &read, layout,
            }, size);
            ctx.queue.submit([enc.finish()]);
            if copy {
                let n = width as usize * 4;
                previous[..n].copy_from_slice(&pixels[..n]);
            }
            let got: Vec<u16> = bytemuck::pod_collect_to_vec(&crate::read_mapped(&ctx, &read).unwrap());
            assert_eq!(got, previous, "frame {frame}");
            draws += copies;
        }
        eprintln!("twelve glass frames including skipped and scaled water, {draws} HDR copies, two targets");
    }

    #[test]
    fn inland_dive_radiance_conserves_downwelling_irradiance() {
        use eo_water::profiles::{LAKE, POND, Profile};
        let pond = Profile::from_water(&POND).unwrap();
        let lake = Profile::from_water(&LAKE).unwrap();
        for (openness, share) in [(0.0, 0.0), (0.465, 0.285), (1.0, 0.57)] {
            let p = pond.mix(lake, share).unwrap();
            let [down, level, up] = inland_radiance_nodes(openness);
            for c in 0..3 {
                let below = p.rrs[c] / (0.52 + 1.7 * p.rrs[c]);
                assert!((f64::from(down[c]) - below).abs() < 1e-6);
                assert!(level[c] > down[c] && up[c] >= level[c]);
                // Independently integrate the shader's log-linear upper field.
                let flux = (0..512).map(|i| {
                    let mu = (i as f64 + 0.5) / 512.;
                    let l = f64::from(level[c]);
                    mu * l * (f64::from(up[c]) / l).powf(mu)
                }).sum::<f64>() * std::f64::consts::TAU / 512.;
                assert!((flux - 1.).abs() < 1e-4, "channel {c}, flux {flux}");
            }
        }
    }

    #[test]
    fn inland_dive_stays_in_the_shallow_column() {
        let mut cam = Camera::new(glam::Vec3::new(-6900., 3.90, 6120.), 0., 0., 16. / 9.);
        for fov in [12., 54.] {
            cam.fov_y_deg = fov;
            let wet_height = InlandView::lens_fraction(&cam) * cam.near * (0.5 * fov.to_radians()).tan();
            assert!((wet_height - 0.012).abs() < 1e-6);
        }
        let wet = |cam: &Camera, bank| InlandView::covers(cam, 4.041, bank, 3.781);
        assert!(wet(&cam, 50.));
        assert!(!wet(&cam, 0.15));
        assert!(!wet(&cam, -5.));
        cam.eye.y = 3.78;
        assert!(!wet(&cam, 50.));
        cam.eye.y = 4.055;
        assert!(wet(&cam, 50.));
        cam.pitch = 1.1;
        assert!(!wet(&cam, 50.));
        cam.eye.y = 6.7;
        cam.pitch = -1.5;
        assert!(!wet(&cam, 50.));
    }

    #[test]
    fn water_reprojection_is_opt_in_and_last_switch_wins() {
        let on = "--water-reprojection";
        let off = "--no-water-reprojection";
        assert!(!water_reprojection_in(["eo-app", "--play-look"]));
        assert!(!water_reprojection_in([on, "--bench", off]));
        assert!(water_reprojection_in([off, on, "--play-look"]));
    }

    #[test]
    fn water_reprojection_draw_variants_validate() {
        use wgpu::naga;
        for enabled in [false, true] {
            for features in [ShaderFeatures::NONE, ShaderFeatures::ALL] {
                let src = look::with_shader_features(features, || {
                    let bits = ShaderBits { features: u32::MAX, parts: eo_water::switches::ALL, debug: 0.0, optics: true };
                    let common = common_source_with_reprojection(false, bits, enabled);
                    draw_source(&common, &look::LookOptions { water_optics: true, ..Default::default() })
                });
                assert!(src.contains(&format!("const W_REPROJECT: bool = {enabled};")));
                let m = naga::front::wgsl::parse_str(&src).unwrap_or_else(|e| panic!("{}", e.emit_to_string(&src)));
                naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
                    .validate(&m)
                    .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&src)));
            }
        }
    }

    #[test]
    #[ignore = "requires GPU"]
    fn water_reprojection_gpu_history_edges_and_rollback() {
        let opts = crate::GpuOptions::default();
        let ctx = crate::GpuContext::new(crate::GpuContext::create_instance(&opts), None, opts)
            .expect("water history edge test requires a GPU adapter");
        let d = &ctx.device;
        // Exercise real projected-colour and smear sampling. Shift the same
        // valid projected hit to a quarter texel inside each opposite edge.
        // The history has red on the right and green on the bottom.
        let water = crate::wgsl!("water.wgsl");
        let history = &water[water.find("fn w_mirror_history(").unwrap()..water.find("fn w_clip_uv(").unwrap()];
        let projected = &water[water.find("fn w_ppr_colour(").unwrap()..water.find("fn w_ppr_reflect(").unwrap()];
        let src = String::from(r#"
struct Inputs { flags: vec4u, taa: vec4f, jitter: vec4f }
var<private> skyu: Inputs;
var<private> W_REPROJECT: bool;
@group(0) @binding(0) var<storage, read_write> probes: array<vec2f, 10>;
@group(0) @binding(1) var sky_prev: texture_2d<f32>;
@group(0) @binding(2) var sky_rep: sampler;
@group(0) @binding(3) var w_clamp: sampler;
@group(0) @binding(4) var w_scene: texture_2d<f32>;
fn w_prev_uv(uv: vec2f) -> vec2f { return uv; }
fn w_scene_uv(uv: vec2f) -> vec2f { return vec2f(.75,.25); }
"#) + history + projected + r#"
@compute @workgroup_size(1)
fn edges(@builtin(global_invocation_id) id: vec3u) {
    W_REPROJECT = id.x == 1u;
    skyu.flags = vec4u(1u);
    skyu.taa = vec4f(1.0);
    let i = 5u * id.x;
    probes[i] = w_ppr_colour(vec2f(.125)).rg;
    probes[i+1u] = w_ppr_colour(vec2f(.875)).rg;
    probes[i+2u] = w_ppr_colour(vec2f(.5)).rg;
    probes[i+3u] = w_mirror_history(vec2f(.25, -.125)).rg;
    probes[i+4u] = w_ppr_colour(vec2f(-.125, .25)).rg;
}
"#;
        let module = d.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("water history edges"), source: wgpu::ShaderSource::Wgsl(src.into()),
        });
        let pipeline = d.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: None, layout: None, module: &module, entry_point: Some("edges"), compilation_options: Default::default(), cache: None,
        });
        let size = wgpu::Extent3d { width: 2, height: 2, depth_or_array_layers: 1 };
        let tex = d.create_texture(&wgpu::TextureDescriptor {
            label: None, size, mip_level_count: 1, sample_count: 1, dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST, view_formats: &[],
        });
        ctx.queue.write_texture(
            tex.as_image_copy(),
            &[0,0,0,255, 255,0,0,255, 0,255,0,255, 255,255,0,255],
            wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(8), rows_per_image: Some(2) },
            size,
        );
        let view = tex.create_view(&Default::default());
        let sampler = |mode| d.create_sampler(&wgpu::SamplerDescriptor {
            address_mode_u: mode, address_mode_v: mode, address_mode_w: mode,
            mag_filter: wgpu::FilterMode::Linear, min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Linear, ..Default::default()
        });
        let repeat = sampler(wgpu::AddressMode::Repeat);
        let clamp = sampler(wgpu::AddressMode::ClampToEdge);
        let bytes = 10 * 8;
        let buffer = |usage| d.create_buffer(&wgpu::BufferDescriptor { label: None, size: bytes, usage, mapped_at_creation: false });
        let out = buffer(wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC);
        let read = buffer(wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST);
        let group = d.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None, layout: &pipeline.get_bind_group_layout(0), entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: out.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&view) },
                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::Sampler(&repeat) },
                wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::Sampler(&clamp) },
                wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::TextureView(&view) },
            ],
        });
        let mut enc = d.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &group, &[]);
            pass.dispatch_workgroups(2, 1, 1);
        }
        enc.copy_buffer_to_buffer(&out, 0, &read, 0, bytes);
        ctx.queue.submit([enc.finish()]);
        let got: Vec<[f32; 2]> = bytemuck::pod_collect_to_vec(&crate::read_mapped(&ctx, &read).unwrap());
        let expected = [
            [0.25;2], [0.75;2], [0.5;2], [0.,0.75], [1.,0.],
            [0.;2], [1.;2], [0.5;2], [0.;2], [1.,0.],
        ];
        assert_eq!(got.len(), expected.len());
        for (i,(p,q)) in got.iter().zip(expected).enumerate() {
            assert!((p[0]-q[0]).abs() < 0.005 && (p[1]-q[1]).abs() < 0.005, "tap {i}: {p:?} vs {q:?}");
        }
    }

    #[test]
    fn water_reprojection_gpu_distinguishes_current_depth_and_previous_colour() {
        let opts = crate::GpuOptions::default();
        let ctx = match crate::GpuContext::new(crate::GpuContext::create_instance(&opts), None, opts) {
            Ok(ctx) => ctx,
            Err(e) if e.to_string().contains("no GPU adapter") => {
                eprintln!("SKIP water reprojection GPU: {e}");
                return;
            }
            Err(e) => panic!("{e}"),
        };
        // Run the production helpers with a finite reverse-Z projection.
        // This frame looks along +Z. The previous eye was 128 m right and
        // 2 m forward, with its optical centre shifted by 0.125 NDC.
        let water = crate::wgsl!("water.wgsl");
        let helpers = &water[water.find("fn w_clip_uv(").unwrap()..water.find("fn w_drawn_sky(").unwrap()];
        let src = String::from(r#"
const W_REPROJECT = true;
struct Frame { view_proj: mat4x4f, inv_view_proj: mat4x4f, cam: vec4f, fwd: vec4f }
struct History { prev_vp: mat4x4f }
var<private> wu: Frame;
var<private> skyu: History;
@group(0) @binding(0) var<storage, read_write> samples: array<vec2f, 6>;
"#) + helpers + r#"
@compute @workgroup_size(1)
fn check_mirror() {
    let x = vec4f(1, 0, 0, 0);
    let y = vec4f(0, 1, 0, 0);
    wu.view_proj = mat4x4f(x, y, vec4f(0, 0, -1.0 / 4096.0, 1), vec4f(0, 0, 1, 0));
    wu.inv_view_proj = mat4x4f(x, y, vec4f(0, 0, 0, 1), vec4f(0, 0, 1, 1.0 / 4096.0));
    wu.fwd = vec4f(0, 0, 1, 0);
    skyu.prev_vp = mat4x4f(x, y, vec4f(0.125, 0, 0, 1), vec4f(-128, 0, 0, -2));
    let d = vec3f(0.25, 0.125, 1);
    let uv = w_depth_uv(d, w_clip_uv(skyu.prev_vp * vec4f(d, 0)));
    samples[0] = uv;
    samples[1] = w_history_uv(uv, 1.0 / 512.0 - 1.0 / 4096.0);
    samples[2] = w_history_uv(uv, 1e-9 / 8192.0);
    samples[3] = w_history_uv(uv, 0.0);
    samples[4] = w_history_uv(uv, 1.0 - 1.0 / 4096.0);
    samples[5] = w_depth_uv(-d, uv);
}
"#;
        let d = &ctx.device;
        let module = d.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("water reprojection"), source: wgpu::ShaderSource::Wgsl(src.into()),
        });
        let pipeline = d.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: None, layout: None, module: &module, entry_point: Some("check_mirror"), compilation_options: Default::default(), cache: None,
        });
        let size = 6 * 8;
        let buffer = |usage| d.create_buffer(&wgpu::BufferDescriptor { label: None, size, usage, mapped_at_creation: false });
        let out = buffer(wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC);
        let read = buffer(wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST);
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
        let got: Vec<[f32; 2]> = bytemuck::pod_collect_to_vec(&crate::read_mapped(&ctx, &read).unwrap());
        let expected = [
            [0.625, 0.4375], // current depth
            [0.5 + 32.0 / 510.0, 0.5 - 32.0 / 510.0], // city
            [0.5 + 1472.0 / 8190.0, 0.5 - 512.0 / 8190.0], // far layer
            [0.6875, 0.4375], // sky
            [-1.0; 2], // behind previous eye
            [-1.0; 2], // behind current eye
        ];
        assert_eq!(got.len(), expected.len());
        for (i, (a, b)) in got.iter().zip(expected).enumerate() {
            assert!((a[0] - b[0]).abs() < 1e-5 && (a[1] - b[1]).abs() < 1e-5, "sample {i}: {a:?} vs {b:?}");
        }
    }

    #[test]
    fn water_draw_shader_validates_with_and_without_aaa_buildings() {
        use wgpu::naga;
        let common = common_source(false, ShaderBits { features: u32::MAX, parts: eo_water::switches::ALL, debug: 0.0, optics: false });
        for (label, features, expect_aaa) in [
            ("cinematic_reflections", ShaderFeatures { cinematic_reflections: true, phys_sky: true, ..ShaderFeatures::NONE }, false),
            ("wave_optics", ShaderFeatures { wave_optics: true, ..ShaderFeatures::NONE }, false),
            ("wave_optics_cinema", ShaderFeatures { wave_optics: true, cinematic_reflections: true, phys_sky: true, aaa_buildings: u32::MAX, ..ShaderFeatures::ALL }, true),
            ("default_medium", ShaderFeatures::NONE, false),
            ("aaa_high", ShaderFeatures { aaa_buildings: u32::MAX, ..ShaderFeatures::ALL }, true),
        ] {
            let src = look::with_shader_features(features, || {
                format!("{common}\n{}\n{}\n{}\n{}\n{}", look::look_common_source(), &crate::far_sun_shade::light_core(crate::wgsl!("sky_light_core.wgsl")), look::LOOK_EXT_WGSL, look::sf_select(crate::wgsl!("water.wgsl")), crate::wgsl!("water_surf.wgsl"))
                    + crate::wgsl!("water_spray.wgsl") + "\n" + &crate::far_shadow::WGSL + "\n" + &crate::probe_grid::wgsl(true)
            });
            assert_eq!(src.contains("fn w_rip2"), expect_aaa, "{label}: AAA water block presence mismatch");
            assert_eq!(src.contains("let disc_m2"), features.wave_optics);
            assert_eq!(src.contains("var g_mul = w_glints("), !features.wave_optics);
            let module = naga::front::wgsl::parse_str(&src).unwrap_or_else(|e| panic!("{label}: {}", e.emit_to_string(&src)));
            naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
                .validate(&module)
                .unwrap_or_else(|e| panic!("{label}: {}", e.emit_to_string(&src)));
            let replay = super::projected::source(&src).expect("water PPR replay hooks");
            let module = naga::front::wgsl::parse_str(&replay).unwrap_or_else(|e| panic!("{label}: {}", e.emit_to_string(&replay)));
            naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
                .validate(&module)
                .unwrap_or_else(|e| panic!("{label}: {}", e.emit_to_string(&replay)));
        }
    }

    // Both permutation tests temporarily override the same underwater flags.
    static UW_PERMUTATIONS: std::sync::Mutex<()> = std::sync::Mutex::new(());

    /// (underwater light and effects) the submerged camera's shader validates
    /// with each switch of `UNDERWATER_FX_SWITCHES` on and off, with the dive's
    /// daylight and canopy light and without them.
    #[test]
    fn the_submerged_shader_validates_with_each_underwater_switch() {
        let _lock = UW_PERMUTATIONS.lock().unwrap();
        use wgpu::naga;
        let bits = [UW_FX_CAUSTIC_DETILE, UW_FX_SHADE, UW_FX_CLOUD_SHADOW, UW_FX_SILT_PATCHES, UW_FX_MENISCUS, UW_FX_RADIANCE, UW_FX_METER, UW_FX_MOTES, UW_FX_SHAFTS, UW_FX_SEA_CLARITY, UW_FX_CAPILLARY_FILTER, UW_FX_INLAND_DIVE];
        assert_eq!(bits.len(), UNDERWATER_FX_SWITCHES.len());
        let before: Vec<bool> = bits.iter().map(|&b| uw_fx_on(b)).collect();
        for mask in [0u16, 0x1f, 0x01, 0x02, 0x04, 0x06, 0x08, 0x10, 0x3ff, 0x20, 0x40, 0x80, 0x100, 0x200, 0x1e0, 0x3e6, 0x400, 0x7ff, 0x800, 0xfff] {
            for daylight in [false, true] {
                for &b in &bits {
                    set_uw_fx(b, mask & b != 0);
                }
                let o = look::LookOptions { wave_optics: mask >= 0x800, water_optics: true, dive_exposure: true, dive_detail: true, coastal_habitat: daylight, dive_daylight: daylight, reef_canopy_light: daylight, habitat_env: if daylight { crate::ocean_life::ENV_KELP_FOREST } else { 0 }, ..Default::default() };
                let common = common_source(false, ShaderBits { features: u32::MAX, parts: eo_water::switches::ALL, debug: 0.0, optics: true });
                let src = draw_source(&common, &o);
                assert_eq!(src.contains("const W_CAUSTIC_DETILE: bool = true"), mask & UW_FX_CAUSTIC_DETILE != 0);
                assert_eq!(src.contains("const WC_FILTER: bool = true"), mask & UW_FX_CAPILLARY_FILTER != 0);
                assert_eq!(src.contains("const UW_INLAND: bool = true"), o.wave_optics && mask & UW_FX_INLAND_DIVE != 0);
                let label = format!("mask {mask:#x} daylight {daylight}");
                let module = naga::front::wgsl::parse_str(&src).unwrap_or_else(|e| panic!("{label}: {}", e.emit_to_string(&src)));
                naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
                    .validate(&module)
                    .unwrap_or_else(|e| panic!("{label}: {}", e.emit_to_string(&src)));
            }
        }
        for (&b, on) in bits.iter().zip(before) {
            set_uw_fx(b, on);
        }
    }

    /// (sea ease) the plan's numbers move a share of the way: amplitudes,
    /// thresholds and the exposure table in proportion, the winds stay unit
    /// vectors, the spectrum's parameters are the new plan's at once, and a
    /// share of 0 or 1 gives the old or the new numbers exactly.
    #[test]
    fn a_new_plans_numbers_ease_in() {
        use eo_water::waves::{Plan, sea_state};
        let from = PlanGpu::of(&Plan::new(&sea_state(16.0, [0.0, 0.0], 0.0)));
        let to = PlanGpu::of(&Plan::new(&sea_state(16.0, [9.0, 3.0], 3.0)));
        assert!(from.step.amp_bay != to.step.amp_bay && from.step.wind != to.step.wind && from.xa != to.xa, "the two plans differ");
        let quarter = from.eased(&to, 0.25);
        for c in 0..4 {
            let want = from.step.amp_bay[c] + (to.step.amp_bay[c] - from.step.amp_bay[c]) * 0.25;
            assert!((quarter.step.amp_bay[c] - want).abs() <= 1e-6 * want.abs().max(1.0), "amp_bay[{c}]");
            let want = from.wv[1][c] + (to.wv[1][c] - from.wv[1][c]) * 0.25;
            assert!((quarter.wv[1][c] - want).abs() <= 1e-6 * want.abs().max(1.0), "the uniform's amp_pac[{c}]");
        }
        for w in quarter.step.wind.chunks_exact(2) {
            assert!((w[0].hypot(w[1]) - 1.0).abs() < 1e-5, "a wind direction is not a unit vector: {w:?}");
        }
        assert!(bytemuck::bytes_of(&quarter.spec) == bytemuck::bytes_of(&to.spec), "the spectrum's parameters are the new plan's");
        let same = |a: &PlanGpu, b: &PlanGpu| bytemuck::bytes_of(&a.step) == bytemuck::bytes_of(&b.step) && a.wv == b.wv && a.xa == b.xa;
        assert!(same(&from.eased(&to, 1.0), &to), "a share of 1 is the new plan's numbers");
        let none = from.eased(&to, 0.0);
        assert!(none.wv == from.wv && none.xa == from.xa && none.step.amp_pac == from.step.amp_pac && none.step.thr_bay == from.step.thr_bay, "a share of 0 keeps the old numbers");
    }

    #[test]
    fn the_cloud_dome_stays_off_the_low_mirror_and_its_layout_has_no_seam() {
        let water = crate::wgsl!("water.wgsl");
        assert!(water.contains("const W_DOME_UP: vec2<f32> = vec2<f32>(0.15, 0.35);"));
        // water.wgsl `w_hemi_oct_encode` then sky_clouds.wgsl `vc_hemi_oct_decode`
        let round = |d: glam::Vec3| {
            let du = glam::Vec3::new(d.x, d.y.max(0.004), d.z).normalize();
            let k = (du.x.abs() + du.y.abs() + du.z.abs()).max(1e-5);
            let (px, pz) = (du.x / k, du.z / k);
            let uv = (((px + pz) * 0.5 + 0.5), ((px - pz) * 0.5 + 0.5));
            let (ox, oy) = (uv.0 * 2.0 - 1.0, uv.1 * 2.0 - 1.0);
            let (x, z) = (0.5 * (ox + oy), 0.5 * (ox - oy));
            glam::Vec3::new(x, (1.0 - x.abs() - z.abs()).max(0.004), z).normalize()
        };
        for el in [0.02_f32, 0.15, 0.35, 0.8] {
            for step in 0..720 {
                let a = (step as f32 * 0.5).to_radians();
                let d = glam::Vec3::new(a.sin() * (1.0 - el * el).sqrt(), el, -a.cos() * (1.0 - el * el).sqrt());
                assert!(round(d).dot(d) > 0.9999, "az {step} el {el}: {:?} != {d:?}", round(d));
            }
        }
    }

    #[test]
    fn foam_lace_shaders_and_atlas_validate_on_and_off() {
        use wgpu::naga;
        // Validate both water.wgsl and surf.wgsl with FEAT_FOAM_LACE and FEAT_AERIAL_OCEAN on and off.
        for (label, features) in [
            ("foam_lace_on", FEAT_ALL),
            ("foam_bubbles_on", FEAT_ALL | FEAT_BUBBLES),
            ("foam_lace_off", FEAT_ALL & !FEAT_FOAM_LACE),
            ("aerial_ocean_off", FEAT_ALL & !FEAT_AERIAL_OCEAN),
            ("far_lamps_lit", FEAT_ALL), // --far-shore-lights on
            ("true_sources", FEAT_ALL),  // --true-sources on
        ] {
            let true_on = |src: String| if label == "true_sources" { src.replace("const TRUE_SOURCES: bool = false;", "const TRUE_SOURCES: bool = true;") } else { src };
            let bits = ShaderBits { features, parts: eo_water::switches::ALL, debug: 0.0, optics: false };
            let mut common = common_source(false, bits);
            if label == "far_lamps_lit" {
                let off = "const W_FAR_LAMP_WATER: bool = false;";
                assert!(common.contains(off), "the switch is off by default");
                common = common.replacen(off, "const W_FAR_LAMP_WATER: bool = true;", 1);
            }
            let water_src = true_on(draw_source(&common, &look::LookOptions::default()));
            let wm = naga::front::wgsl::parse_str(&water_src).unwrap_or_else(|e| panic!("water {label}: {}", e.emit_to_string(&water_src)));
            naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
                .validate(&wm)
                .unwrap_or_else(|e| panic!("water {label}: {}", e.emit_to_string(&water_src)));
            let surf_src = format!(
                "{common}\n{}\n{}\n{}\n{}\n{}\n{}\n{}\n{}",
                look::look_common_source(),
                &crate::far_sun_shade::light_core(crate::wgsl!("sky_light_core.wgsl")),
                look::LOOK_EXT_WGSL,
                look::sf_select(crate::wgsl!("water.wgsl")),
                crate::wgsl!("water_surf.wgsl"),
                crate::wgsl!("surf.wgsl"),
                crate::far_shadow::WGSL,
                crate::probe_grid::wgsl(true),
            );
            let surf_src = true_on(surf_src);
            assert_eq!(surf_src.contains("const TRUE_SOURCES: bool = true;"), label == "true_sources");
            let sm = naga::front::wgsl::parse_str(&surf_src).unwrap_or_else(|e| panic!("surf {label}: {}", e.emit_to_string(&surf_src)));
            naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
                .validate(&sm)
                .unwrap_or_else(|e| panic!("surf {label}: {}", e.emit_to_string(&surf_src)));
        }
        // Validate deterministic seamless mipmapped 512^2 foam atlas.
        let mips = foam_atlas_mips();
        assert_eq!(mips.len(), 10, "512 -> 1 mip chain");
        assert_eq!(mips[0].0, 512);
        assert_eq!(mips.last().unwrap().0, 1);
        let base = &mips[0].1;
        assert_eq!(base.len(), 512 * 512);
        for ch in 0..4 {
            let mn = base.iter().map(|p| p[ch]).min().unwrap();
            let mx = base.iter().map(|p| p[ch]).max().unwrap();
            assert!(mx.saturating_sub(mn) > 150, "foam atlas channel {ch} dynamic range too narrow ({mn}..{mx})");
        }
        // Check seamless wrap across edges (mean adjacent wrap difference stays small).
        let wrap_diff: f32 = (0..512).map(|y| (base[y * 512][0] as f32 - base[y * 512 + 511][0] as f32).abs()).sum::<f32>() / 512.0;
        assert!(wrap_diff < 25.0, "foam atlas horizontal wrap seam too large ({wrap_diff:.2})");
    }

    #[test]
    fn scene_tonemap_validates_over_the_ocean_and_inland_water() {
        use wgpu::naga;
        for optics in [false, true] {
            let mut o = look::LookOptions {
                water_optics: optics,
                wave_optics: optics,
                look: look::LookProfile::Cinematic,
                hyper_tonemap: true,
                scene_tonemap: true,
                ..Default::default()
            };
            o.sky.cine_camera = true;
            let features = look::ShaderFeatures::of(&o, false, false, false);
            assert!(features.scene_tonemap);
            look::with_shader_features(features, || {
                let common = common_source(false, ShaderBits { features: FEAT_ALL, parts: eo_water::switches::ALL, debug: 0.0, optics });
                let src = draw_source(&common, &o);
                let module = naga::front::wgsl::parse_str(&src).unwrap_or_else(|e| panic!("{}", e.emit_to_string(&src)));
                let info = naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
                    .validate(&module)
                    .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&src)));
                #[cfg(target_os = "macos")]
                {
                    let opts = naga::back::msl::Options { lang_version: (2, 4), ..Default::default() };
                    naga::back::msl::write_string(&module, &info, &opts, &naga::back::msl::PipelineOptions::default()).unwrap();
                }
                #[cfg(not(target_os = "macos"))]
                let _ = info;
            });
        }
    }

    #[test]
    fn baseline_underwater_shader_validates_without_water_optics() {
        let _lock = UW_PERMUTATIONS.lock().unwrap();
        use wgpu::naga;
        let before_men = uw_fx_on(UW_FX_MENISCUS);
        for optics in [false, true] {
            for meniscus in [false, true] {
                set_uw_fx(UW_FX_MENISCUS, meniscus);
                let o = look::LookOptions { water_optics: optics, ..Default::default() };
                let common = common_source(false, ShaderBits { features: FEAT_ALL, parts: eo_water::switches::ALL, debug: 0.0, optics });
                let src = draw_source(&common, &o);
                let want_opt = format!("const UW_OPTICS: bool = {optics};");
                assert!(src.contains(&want_opt), "underwater shader must declare {want_opt}");
                assert!(src.contains("fn uw_fs("), "underwater shader must always compile uw_fs");
                let module = naga::front::wgsl::parse_str(&src)
                    .unwrap_or_else(|e| panic!("optics={optics} meniscus={meniscus}: {}", e.emit_to_string(&src)));
                naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
                    .validate(&module)
                    .unwrap_or_else(|e| panic!("optics={optics} meniscus={meniscus}: {}", e.emit_to_string(&src)));
            }
        }
        set_uw_fx(UW_FX_MENISCUS, before_men);
    }

    #[test]
    fn hull_impulses_track_real_velocity_and_bow_stern_wakes() {
        let yaw = std::f32::consts::FRAC_PI_2; // bow pointing +X
        let q = glam::Quat::from_rotation_y(yaw).to_array();
        let moving0 = GpuHull {
            pos: [10.0, -0.55, 20.0, 1.0],
            rot: q,
            ends: [-6.0, 6.0, 1.5, 7.0],
            beam: [[1.0, 1.5, 2.0, 2.0], [2.0, 2.0, 1.5, 1.0], [0.5, 0.0, 0.0, 0.0]],
        };
        let moored0 = GpuHull {
            pos: [40.0, -0.40, 20.0, 1.0],
            rot: glam::Quat::IDENTITY.to_array(),
            ends: [-4.0, 4.0, 1.2, 5.0],
            beam: [[0.8, 1.2, 1.5, 1.5], [1.5, 1.5, 1.2, 0.8], [0.4, 0.0, 0.0, 0.0]],
        };
        let dt = 0.05f32;
        let t0 = track_hulls(&[], &[moving0, moored0], dt);
        assert_eq!(t0.len(), 2);
        // Reorder the distance-sorted slice on the next frame while moving boat advances +X and heaves.
        let moving1 = GpuHull { pos: [10.0 + 4.0 * dt, -0.55 + 0.3 * dt, 20.0, 1.0], ..moving0 };
        let moored1 = GpuHull { pos: [40.0, -0.40 - 0.1 * dt, 20.0, 1.0], ..moored0 };
        let t1 = track_hulls(&t0, &[moored1, moving1], dt);
        assert_eq!(t1.len(), 2);
        let imps = build_hull_impulses(&t1);
        // Moving boat emits 2 impulses (bow + stern) first, moored boat emits 1 gentle heave impulse.
        assert_eq!(imps.len(), 3, "expected bow + stern + moored impulses");
        let bow = &imps[0];
        let stern = &imps[1];
        let moored = &imps[2];
        assert!(bow.vel_s[0] > 2.5, "bow tracks real +X velocity ({:?})", bow.vel_s);
        assert!(stern.vel_s[0] > 1.5, "stern tracks real +X velocity ({:?})", stern.vel_s);
        assert!(bow.pos_r[0] > moving1.pos[0] + 4.0, "bow impulse sits forward along +X ({})", bow.pos_r[0]);
        assert!(stern.pos_r[0] < moving1.pos[0] - 4.0, "stern impulse sits aft along -X ({})", stern.pos_r[0]);
        assert!(moored.vel_s[0].abs() < 1e-4 && moored.vel_s[2].abs() < 1e-4, "moored boat stays horizontally stationary");
        assert!(moored.vel_s[1] < -0.05, "moored boat carries downward heave ({})", moored.vel_s[1]);
    }

    #[test]
    fn water_velocity_reactive_tapers_grazing_waves_and_validates() {
        use wgpu::naga;
        let bits = ShaderBits { features: FEAT_ALL, parts: eo_water::switches::ALL, debug: 0.0, optics: false };
        for (label, features) in [
            ("mv_min", ShaderFeatures { motion_vectors: true, ..ShaderFeatures::NONE }),
            ("mv_all", ShaderFeatures { motion_vectors: true, ..ShaderFeatures::ALL }),
        ] {
            let src = look::with_shader_features(features, || {
                let common = common_source(false, bits);
                velocity_source(&common)
            });
            let module = naga::front::wgsl::parse_str(&src)
                .unwrap_or_else(|e| panic!("water_velocity {label}: {}", e.emit_to_string(&src)));
            let info = naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
                .validate(&module)
                .unwrap_or_else(|e| panic!("water_velocity {label}: {}", e.emit_to_string(&src)));
            assert!(module.entry_points.iter().any(|e| e.name == "vs_vel"), "{label}: missing vs_vel");
            assert!(module.entry_points.iter().any(|e| e.name == "fs_vel"), "{label}: missing fs_vel");
            #[cfg(target_os = "macos")]
            {
                let opts = naga::back::msl::Options { lang_version: (2, 4), ..Default::default() };
                naga::back::msl::write_string(&module, &info, &opts, &naga::back::msl::PipelineOptions::default())
                    .unwrap_or_else(|e| panic!("water_velocity {label} MSL: {e:?}"));
            }
            let _ = info;
        }

        let opts = crate::GpuOptions::default();
        let ctx = match crate::GpuContext::new(crate::GpuContext::create_instance(&opts), None, opts) {
            Ok(ctx) => ctx,
            Err(e) if e.to_string().contains("no GPU adapter") => {
                eprintln!("SKIP water velocity GPU: {e}");
                return;
            }
            Err(e) => panic!("{e}"),
        };
        let wvel = crate::wgsl!("water_velocity.wgsl");
        let helper = &wvel[wvel.find("fn w_vel_reactive(").unwrap()..wvel.find("@fragment").unwrap()];
        let src = format!(
            "@group(0) @binding(0) var<storage, read_write> out: array<f32, 5>;\n{helper}\n\
            @compute @workgroup_size(1)\n\
            fn check_reactive() {{\n\
                out[0] = w_vel_reactive(vec3<f32>(45.0, 2.68, 0.0), 35.0, 0.0);\n\
                out[1] = w_vel_reactive(vec3<f32>(200.0, 80.0, 0.0), 150.0, 0.0);\n\
                out[2] = w_vel_reactive(vec3<f32>(11.5, 2.68, 0.0), 6.0, 0.0);\n\
                out[3] = w_vel_reactive(vec3<f32>(12.0, 3.0, 0.0), 5.0, 1.0);\n\
                out[4] = w_vel_reactive(vec3<f32>(0.0, 0.0, 0.0), 0.0, 0.0);\n\
            }}\n"
        );
        let d = &ctx.device;
        let module = d.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("water_velocity_reactive_test"),
            source: wgpu::ShaderSource::Wgsl(src.into()),
        });
        let pipeline = d.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: None, layout: None, module: &module, entry_point: Some("check_reactive"),
            compilation_options: Default::default(), cache: None,
        });
        let size = 5 * 4;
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
        let [grazing_mid, aerial_far, fg_bay, close_surf, zero_dist] = [got[0], got[1], got[2], got[3], got[4]];
        assert!((0.04..=0.08).contains(&grazing_mid), "grazing mid-Bay must stay gently reactive ({grazing_mid})");
        assert!((0.04..=0.08).contains(&aerial_far), "distant aerial Bay must stay gently reactive ({aerial_far})");
        assert!((0.16..=0.30).contains(&fg_bay) && fg_bay > grazing_mid + 0.10, "foreground Bay ripples stay mildly reactive ({fg_bay} vs {grazing_mid})");
        assert!(close_surf > fg_bay && close_surf <= 0.35, "close beach surf carries slightly stronger reactivity ({close_surf} vs {fg_bay})");
        assert!(zero_dist.is_finite() && (0.04..=0.35).contains(&zero_dist), "zero-distance guard stays finite ({zero_dist})");
    }
}

/// Match hulls across frames by waterline dimensions & nearest position so distance-sorted
/// hull slices produce stable real horizontal velocity and wave-heave rates.
fn track_hulls(prev: &[TrackedHull], hulls: &[GpuHull], dt: f32) -> Vec<TrackedHull> {
    let dt = dt.max(1e-3);
    let mut used = vec![false; prev.len()];
    let mut next = Vec::with_capacity(hulls.len());
    for &h in hulls {
        let mut best: Option<(usize, f32)> = None;
        for (pi, p) in prev.iter().enumerate() {
            if used[pi] {
                continue;
            }
            let same_form = (p.hull.ends[0] - h.ends[0]).abs() < 0.25
                && (p.hull.ends[1] - h.ends[1]).abs() < 0.25
                && (p.hull.ends[3] - h.ends[3]).abs() < 0.25;
            if !same_form {
                continue;
            }
            let dx = h.pos[0] - p.hull.pos[0];
            let dz = h.pos[2] - p.hull.pos[2];
            let d2 = dx * dx + dz * dz;
            if d2 < 36.0 && best.is_none_or(|(_, bd2)| d2 < bd2) {
                best = Some((pi, d2));
            }
        }
        let (vel, heave) = if let Some((pi, _)) = best {
            used[pi] = true;
            let p = &prev[pi];
            let raw = [
                (h.pos[0] - p.hull.pos[0]) / dt,
                (h.pos[1] - p.hull.pos[1]) / dt,
                (h.pos[2] - p.hull.pos[2]) / dt,
            ];
            let h_spd = raw[0].hypot(raw[2]);
            if h_spd <= 25.0 && raw[1].abs() <= 8.0 {
                let v = [
                    p.vel[0] * 0.35 + raw[0] * 0.65,
                    p.vel[1] * 0.35 + raw[1] * 0.65,
                    p.vel[2] * 0.35 + raw[2] * 0.65,
                ];
                (v, v[1])
            } else {
                ([0.0; 3], 0.0)
            }
        } else {
            ([0.0; 3], 0.0)
        };
        next.push(TrackedHull { hull: h, vel, heave });
    }
    next
}

fn build_hull_impulses(hulls: &[TrackedHull]) -> Vec<crate::liquid::LiquidImpulse> {
    let mut order: Vec<usize> = (0..hulls.len()).collect();
    // Prioritize moving hulls so active wakes are never crowded out by stationary moored boats.
    order.sort_by(|&a, &b| {
        let sa = hulls[a].vel[0].hypot(hulls[a].vel[2]);
        let sb = hulls[b].vel[0].hypot(hulls[b].vel[2]);
        sb.total_cmp(&sa)
    });
    let mut out = Vec::with_capacity((hulls.len() * 2).min(crate::liquid::MAX_IMPULSES));
    for idx in order {
        if out.len() >= crate::liquid::MAX_IMPULSES {
            break;
        }
        let th = &hulls[idx];
        let h = &th.hull;
        let q = glam::Quat::from_array(h.rot);
        let q = if q.length_squared() > 1e-6 { q.normalize() } else { glam::Quat::IDENTITY };
        let fwd3 = q * glam::Vec3::Z;
        let fwd_len = fwd3.x.hypot(fwd3.z);
        let fwd = if fwd_len > 1e-4 { [fwd3.x / fwd_len, fwd3.z / fwd_len] } else { [0.0, 1.0] };
        let mid_beam = h.beam[1][0].max(h.ends[3] * 0.32);
        let h_spd = th.vel[0].hypot(th.vel[2]);
        let heave = th.heave.clamp(-2.5, 2.5);
        if h_spd > 0.25 {
            let bow_off = h.ends[1] * 0.72;
            let stern_off = h.ends[0] * 0.72;
            let bow_r = (mid_beam * 0.68).clamp(0.65, 2.4);
            let stern_r = (mid_beam * 0.88).clamp(0.85, 3.0);
            let press = 0.14 * h_spd.min(5.0);
            let bow_str = (0.48 + 0.22 * h_spd).clamp(0.48, 1.75);
            out.push(crate::liquid::LiquidImpulse::new(
                [h.pos[0] + fwd[0] * bow_off, h.pos[1], h.pos[2] + fwd[1] * bow_off],
                bow_r,
                [th.vel[0], heave - press, th.vel[2]],
                bow_str,
            ));
            if out.len() < crate::liquid::MAX_IMPULSES {
                let stern_str = (0.42 + 0.24 * h_spd).clamp(0.42, 1.65);
                out.push(crate::liquid::LiquidImpulse::new(
                    [h.pos[0] + fwd[0] * stern_off, h.pos[1], h.pos[2] + fwd[1] * stern_off],
                    stern_r,
                    [th.vel[0] * 0.65, heave - press * 1.25, th.vel[2] * 0.65],
                    stern_str,
                ));
            }
        } else {
            let radius = (mid_beam.max(h.ends[3] * 0.36)).clamp(0.75, 2.8);
            let str = (0.12 + heave.abs() * 0.85).clamp(0.12, 0.85);
            out.push(crate::liquid::LiquidImpulse::new(
                [h.pos[0], h.pos[1], h.pos[2]],
                radius,
                [th.vel[0], heave - 0.04, th.vel[2]],
                str,
            ));
        }
    }
    out
}
