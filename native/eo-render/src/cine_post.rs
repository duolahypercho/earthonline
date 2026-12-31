//! The cinematic look's post pass (`--look cinematic`, stage L1;
//! `LookOptions::look`): eo-look `cinematic::grade`'s display transform in
//! place of the JS chain's. Its own pipeline (`look_cine.wgsl`), made the
//! first time the look is on; with it off the post pass (and the photo pass)
//! is the old pipeline, its shader text and bind groups untouched, so the
//! frame is the old one bit for bit.
//!
//! In order, on the resolved frame:
//!
//! 1. under the photo finish (`--photo-finish 1|2`), its lens: lateral colour,
//!    the residual fall-off and the sensor's noise (photo.rs); the photo
//!    finish's own camera response and grade are not used: the look's curve
//!    and grade stand in for them, so the two stack cleanly;
//! 2. the bloom, energy kept: the pixel gives up `CINE_BLOOM_SHARE` of its
//!    bright part (as the pyramid's prefilter takes it) and the pyramid gives
//!    it back spread out (sky.rs builds the pyramid with the look's threshold,
//!    ceiling and weights, whether or not the photo finish is on: one bloom);
//! 3. the tone (`grade::tone`): a real white point, a hue-preserving
//!    shoulder, a deeper toe;
//! 4. sRGB, the hour's grade from a 32^3 table (`grade::key_weights`,
//!    baked from the keys' tables when the weights move by `grade::LUT_STEP`,
//!    not every frame), the display vignette, the dither.
//!
//! No mesopic fade: the night key's grade replaces it. The submerged camera
//! (`--water-optics`) keeps the old display transform. Cost: one full-screen
//! pass in place of the old one, one 3D texture read and a few dozen ALU
//! operations more a pixel; a 256 KiB upload when the grade moves.
//!
//! ## The camera model (`--cine-camera`, camera track)
//!
//! Under the look, `--cine-camera` (`SF_CAMERA`, `SkyOptions::cine_camera`)
//! replaces steps 1-4 with a camera that meters the frame it is shown:
//!
//! 1. (compute, before the pass; cine_camera.wgsl) a histogram of the resolved
//!    frame's log luminance (4 x 4 pixel blocks, weighted toward the lower
//!    centre of the frame), a plain one beside it (every block alike) and a
//!    bilateral grid of it (cells of `CAM_CELL_PX` pixels, `CAM_GRID_Z`
//!    luminance slices; Chen, Paris and Durand 2007); the meter's log-average
//!    over a percentile window (`cam1`), its correction of the hour's exposure
//!    (clamped, `cam0.z` up, `cam1.w` down, snapped on a cut, else converging at
//!    `CAM_ADAPT_RATE`); the visible sun's energy over its disc; the lens's
//!    focus (the mean dioptre of the frame's middle, from the distances the
//!    resolve leaves in its alpha, pulled at `CAM_FOCUS_RATE`); the grid blurred
//!    and written to a 3D texture;
//! 2. the lens: the depth of field (a gathered blur circle from the lens's
//!    focal length, f-number and focus, `cam_coc`), lateral colour, the bloom
//!    threshold-free and energy kept (the pixel gives up `cam_bloom_part`, the
//!    `CAM_BLOOM_LEVELS` levels give it back with a power-law tail), the
//!    optical fall-off (`CAM_VIGNETTE` of cos^4);
//! 3. the exposure (the hour's x the meter's) and the local exposure: the
//!    grid's base luminance compressed under middle grey and over the
//!    highlights' knee only as far as the frame's own range needs (the meter
//!    measures where its darkest and brightest few percent sit and compresses
//!    each side just enough to bring them inside the display's room, `cam3.xy`,
//!    never past `cam0.xy`), and the detail against the grid's edge-aware base
//!    raised by `cam3.z` (a print's local contrast); at night, when the frame's
//!    brightest sources fall short, a pixel's own highlights pushed toward
//!    white (`cam_push`); the sun's veiling glare, soft starburst and ghosts
//!    scaled by its measured energy (no lamp starbursts: sky.rs skips the
//!    sprite glare);
//! 4. the camera's response: a long toe under a mid-tone contrast
//!    (`CAM_TOE`, `tone_log`) into a hue-preserving filmic curve (an AgX-style
//!    log sigmoid in an inset gamut, so a bright colour runs to white without
//!    per-channel clipping), sRGB, the hour's grade (`CAM_GRADE_KEYS` through
//!    `cam_grade`: its S-curve over the mid-tones only, its warm highlights kept
//!    off a blue sky), a fine grain in the shadows and mid-tones (more at
//!    night; none in a bright sky) and the dither.
//!
//! The sharpen is a robust contrast-adaptive one (after AMD's RCAS: its
//! lobe limited so nothing clips or rings, halved on noise, gated off in
//! flat gradients so a clear sky is not roughened, and off where the focus
//! blurs), and the lens's lateral colour is the model's own (`CAM_LATERAL_CA`).
//!
//! ## The model's later features (camera track, round 2)
//!
//! Each behind its own switch and bit (`CAM_BIT_*`, `SF_CAM_*`), compiled in
//! only with it and `--cine-camera`: `--camera-tone` (the model's meter and
//! curve, the hour's grade open at the top and brought into the display's
//! gamut by a soft edge instead of clipped a channel at a time, golden keys
//! that split warm light from cooler shade, a veiling-glare floor, a grain of
//! luminance on the sensor's gain), `--white-balance` (a grey-world balance on
//! the frame's surfaces, the hour's tints halved over it: `show_key`),
//! `--lens-halation` (the weather's water widens the bloom's halo:
//! `cam_halation`), `--camera-sharpen` (a stronger robust sharpen and a 3 x 3
//! unsharp band held in its neighbourhood's range), `--lens-flare` (the meter
//! lists the frame's point sources; the post pass draws their diffraction
//! spikes, look_cine_flare.wgsl; the sun's ghosts stronger).

use bytemuck::{Pod, Zeroable};
use eo_look::cinematic::grade;
use std::sync::Mutex;

pub const SURFACES: &str = "--cinematic-surfaces";
pub const NO_SURFACES: &str = "--no-cinematic-surfaces";

fn surface_args(args: impl Iterator<Item = impl AsRef<str>>) -> bool {
    let mut enabled = false;
    for arg in args {
        match arg.as_ref() {
            NO_SURFACES => return false,
            SURFACES => enabled = true,
            _ => {}
        }
    }
    enabled
}

/// Shared by the city, vegetation, lens and reflection pipeline builders.
pub fn cinematic_surfaces() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| surface_args(std::env::args()))
}

#[test]
fn cinematic_surfaces_are_opt_in_and_off_wins() {
    assert!(!surface_args(["--play-look"].into_iter()));
    assert!(surface_args([SURFACES].into_iter()));
    assert!(!surface_args([NO_SURFACES, SURFACES].into_iter()));
    assert!(!surface_args([SURFACES, NO_SURFACES].into_iter()));
}

/// The pass's uniform (look_cine.wgsl `Cine`).
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable, Debug, Default, PartialEq)]
pub struct CineUniform {
    /// x the bloom's share of the bright part; y 1 where photo mode added the
    /// bloom before this pass (its bind groups, `bind_group_over`; the test is
    /// compiled out with `--no-photo-mode`: `SF_PHOTO_MODE`); zw unused.
    pub bloom: [f32; 4],
    /// x the display vignette, y the table's coordinate scale, z its offset; w (`--photo-tonemap`)
    /// the daytime photographic AgX blend weight (`0..1`, strictly `0` through blue hour and night;
    /// `photo_tonemap_terms`). Zero without the feature.
    pub grade: [f32; 4],
    /// (`--cine-camera`) x the local exposure's strongest compression in the
    /// shadows, y in the highlights (1: none), z the meter's largest lift (EV),
    /// w the model on (1/0).
    pub cam0: [f32; 4],
    /// x, y the meter's window (shares of the metered weight), z the exposure
    /// compensation (EV against middle grey), w the meter's largest cut (EV).
    pub cam1: [f32; 4],
    /// x the grain's amount (display, at its peak), y the sun glare's gain, z the
    /// debug bars (1/0), w the lateral colour (px, red to blue, at the corner).
    pub cam2: [f32; 4],
    /// x, y the display's room below and above middle grey (EV) before the local
    /// exposure compresses, z the detail's gain (1: none), w the highlights' knee (EV
    /// over middle grey: the local exposure moves only what lies above it).
    pub cam3: [f32; 4],
    /// x the local exposure's largest expansion of the highlights (1: none), y where the
    /// frame's brightest sources are placed (EV over middle grey: `CAM_TOP_SHARE` of the
    /// frame), z the glare's veil (exposed, at its core), w the lens's f-number (0: no
    /// depth of field).
    pub cam4: [f32; 4],
    /// x (`--camera-tone`) the lens's veiling glare floor (a share of the metered mean),
    /// z the shade's chroma kept (`CAM_TONE_SHADE_SAT`); w (`--camera-sharpen`) the
    /// sharpen's strength (of RCAS's limit), and its unsharp mask's amount in y. Zero
    /// without the features.
    pub cam5: [f32; 4],
    /// (`--white-balance`) the degrees of adaptation along the colour temperature's
    /// axis (x a warm light, y a cool one) and the green-magenta axis (z), w the
    /// temperature's largest correction (log2 a channel). Zero without the feature.
    pub cam6: [f32; 4],
    /// (`--white-balance`) xyz the hour's white-balance preset (`wb_preset`), w the
    /// hour's saturation in the scene (`wb_preset_sat`); zero without the feature.
    pub cam7: [f32; 4],
    /// (`--camera-print`) x the toe's slope in the deep shadows (`print_toe`), y its
    /// curve's constant (`toe_offset_at`); with the hyper camera's
    /// `--shade-exposure`, y is the outdoor daylight shadow recovery weight.
    /// Hyper does not use the print toe. With `--daylight-shoulder`, x holds its outdoor weight.
    /// z (`--sunlit-meter`) the hour's day share
    /// the sunlit hold applies at; w (`--shade-balance`) the day share the shade's balance
    /// applies at. Zero without the features.
    pub cam8: [f32; 4],
    /// (`--auto-exposure-v2`) x tunnel-bore awareness (`0..1`, expands daytime stop-down
    /// headroom looking out sunlit tunnel mouths), y `auto_exposure_v2` enabled (`1/0`);
    /// z (`--air-lens`) the highlights' push knee (EV over grey; read only behind `SF_AIR_LENS`,
    /// `air_lens_terms`); w (`--station-patina`) underground station adaptation weight (`0..1`,
    /// `0.0` outdoors and with `--no-station-patina`). Zero without the features.
    pub cam9: [f32; 4],
    /// (`--room-exposure`) x the eye's share in an interior volume (0 outdoors and without the
    /// switch): the room's own meter, balance and curve by it. y a room exposure held by hand
    /// (EV; 0 metered); z (`--true-sunset`) the dusk's largest under-correction (EV).
    pub cam10: [f32; 4],
    /// (`--room-exposure`) x the doorway meter's largest move (EV), y the doorway's shadow lift
    /// (EV), z a room's window hold (EV), w `eye_jumped`'s level this frame (the meter starts at
    /// its own reading). `cam10.w` is the doorway's weight.
    pub cam11: [f32; 4],
    /// (`--room-local-exposure`) x its strength in a room, y its share out of doors (0; lab
    /// toggle `local_out_centi`); z, w (`--indoor-white`) green's and blue's gain over red's
    /// toward the room's lamps (0: none).
    pub cam12: [f32; 4],
    /// (`--water-line`, look_cine.wgsl `cn_port_water`) x the seconds since the
    /// eye left the water; 0 dry and with the switch off.
    pub cam13: [f32; 4],
}

/// (`--auto-exposure-v2`) asymmetric adaptation rates (1/s) and EV hysteresis deadband.
pub const CAM_ADAPT_RATE_FALL: f64 = 3.0;
pub const CAM_ADAPT_RATE_RISE: f64 = 1.1;
pub const CAM_ADAPT_DEADBAND_EV: f64 = 0.03;
/// (`--auto-exposure-v2`) daytime stop-down headroom (EV) so glare and tunnel exits adapt smoothly.
pub const CAM_MAX_CUT_EV_DAY_V2: f64 = 1.0;
/// (`--garage-enclosure`) daytime auto-exposure lift headroom (EV) when the eye stands inside a
/// covered parking garage storey (~500 lux multi-bounce interior vs ~85,000 lux noon street,
/// bounded so sunlit exterior streetscapes outside open bays stay readable rather than `#FFFFFF`). INFERRED.
pub const CAM_GARAGE_INDOOR_LIFT_EV: f64 = 6.6;
/// (`--garage-enclosure`) daytime indoor key compensation (EV over middle grey) so covered decks
/// hold moody architectural shadow contrast (`floor_Y ~ 0.09-0.15`, `ceil/floor ~ 0.50-0.78`)
/// without washing out interiors or blowing out open perimeter bays. INFERRED.
pub const CAM_GARAGE_INDOOR_COMP_EV: f64 = -0.22;
/// (`--garage-enclosure`) daytime indoor histogram metering window balancing dark shaded bays and
/// luminous open perimeter edges. INFERRED.
pub const CAM_GARAGE_INDOOR_WINDOW: [f64; 2] = [0.28, 0.85];
/// (`--station-patina`) underground transit station camera-meter & tone calibration matched to
/// real Embarcadero concourse architectural photography (`corridor.jpg`): preserves mixed warm
/// Carnelian granite (`3400K`) vs cool-white marble hall (`4700K`) lighting instead of outdoor
/// high-sun AWB warm-cancellation (`CAM_WB_HIGH_SUN_DEGREE = 1.0`), keeps rich deep architectural
/// shadow density (`p1 ~ 11`, no lifted grey veil), and expands highlight latitude (`3.45 EV`) so
/// backlit egg-crate ceilings and white marble roll off smoothly to creamy photographic highlights.
pub const CAM_STATION_INDOOR_COMP_EV: f64 = 0.36;
pub const CAM_STATION_INDOOR_LIFT_EV: f64 = 2.8;
pub const CAM_STATION_INDOOR_CUT_EV: f64 = 1.2;
pub const CAM_STATION_INDOOR_WINDOW: [f64; 2] = [0.24, 0.88];
pub const CAM_STATION_INDOOR_SHADOW_CONTRAST: f64 = 0.94;
pub const CAM_STATION_INDOOR_HIGHLIGHT_CONTRAST: f64 = 0.62;
pub const CAM_STATION_INDOOR_SHADOW_ROOM_EV: f64 = 5.2;
pub const CAM_STATION_INDOOR_HIGHLIGHT_ROOM_EV: f64 = 3.55;
pub const CAM_STATION_INDOOR_DETAIL: f64 = 1.34;
pub const CAM_STATION_INDOOR_KNEE_EV: f64 = 1.5;
pub const CAM_STATION_INDOOR_SHADE_SAT: f64 = 0.96;
pub const CAM_STATION_INDOOR_WB_WARM: f64 = 0.14;
pub const CAM_STATION_INDOOR_WB_COOL: f64 = 0.12;
pub const CAM_STATION_INDOOR_WB_TINT: f64 = 0.18;
pub const CAM_STATION_INDOOR_CHROMA: f64 = 1.16;
pub const CAM_STATION_INDOOR_TOE: f64 = 0.82;

/// (`--auto-exposure-v2`) tunnel-bore awareness factor (`0.0` outside a tunnel,
/// smoothly rising to `1.0` over `structures::BORE_ADAPT_M` inside a bore) for `cine.cam9.x`.
pub fn bore_awareness(bore_depth_m: Option<f64>) -> f32 {
    bore_depth_m.map_or(0.0, |d| eo_look::math::smoothstep(0.0, crate::structures::BORE_ADAPT_M, d.max(0.0)) as f32)
}

/// (`--auto-exposure-v2`) camera meter parameters with modest daytime stop-down (`mix(2.0, 1.0)`).
pub fn camera_params_v2(sun_alt_deg: f64) -> CameraParams {
    let day = day_share(sun_alt_deg);
    CameraParams { max_cut_ev: 2.0 + (CAM_MAX_CUT_EV_DAY_V2 - 2.0) * day, ..camera_params(sun_alt_deg) }
}

impl CineUniform {
    pub fn new() -> Self {
        let n = grade::LUT_SIZE as f32;
        Self {
            bloom: [grade::CINE_BLOOM_SHARE as f32, 0.0, 0.0, 0.0],
            grade: [grade::CINE_VIGNETTE as f32, (n - 1.0) / n, 0.5 / n, 0.0],
            cam0: [0.0; 4],
            cam1: [0.0; 4],
            cam2: [0.0; 4],
            cam3: [0.0; 4],
            cam4: [0.0; 4],
            cam5: [0.0; 4],
            cam6: [0.0; 4],
            cam7: [0.0; 4],
            cam8: [0.0; 4],
            cam9: [0.0; 4],
            cam10: [0.0; 4],
            cam11: [0.0; 4],
            cam12: [0.0; 4],
            cam13: [0.0; 4],
        }
    }

    /// (`--cine-camera`) the uniform with the camera model's terms for the sun's altitude
    /// (and its later features' where their code is compiled in: `ShaderFeatures::camera_bits`).
    pub fn with_camera(sun_alt_deg: f64) -> Self {
        Self::with_camera_bits(sun_alt_deg, crate::look::shader_features().camera_bits)
    }

    /// (`--cine-camera`) as `with_camera_bits`, with Pillar 5 `--auto-exposure-v2`, tunnel-bore
    /// awareness (`cam9.x`), and legacy single-pass DoF control (`allow_legacy_dof`).
    pub fn with_camera_v2(sun_alt_deg: f64, bits: u32, auto_exp_v2: bool, bore_depth_m: Option<f64>, allow_legacy_dof: bool) -> Self {
        let mut u = Self::with_camera_bits(sun_alt_deg, bits);
        if auto_exp_v2 {
            let day = day_share(sun_alt_deg);
            u.cam1[3] = (2.0 + (CAM_MAX_CUT_EV_DAY_V2 - 2.0) * day) as f32;
            u.cam9[0] = bore_awareness(bore_depth_m);
            // 2: from a car's seat the meter reads through the glass (cine_camera.wgsl)
            u.cam9[1] = if eo_look::shadow::seat_meter() { 2.0 } else { 1.0 };
        }
        if !allow_legacy_dof {
            u.cam4[3] = 0.0;
        }
        u
    }

    /// Smoothly disable outdoor sunlit-street metering (`--sunlit-meter`, `cam8.z`), outdoor blue-sky shade
    /// colour correction (`--shade-balance`, `cam8.w`), and daytime stop-down cut (`cam1.w`) while the eye is
    /// inside an artificially lit finished lift car (`lift_car_w` in `0..1`, `0` outdoors and when
    /// `--no-lift-interior` is set), where `look.key.w` is already calibrated to the car's own four downlights.
    pub fn apply_lift_car_indoor(&mut self, lift_car_w: f64) {
        let outdoor = (1.0 - lift_car_w.clamp(0.0, 1.0)) as f32;
        if outdoor < 1.0 {
            self.cam8[2] *= outdoor;
            self.cam8[3] *= outdoor;
            self.cam1[3] *= outdoor;
        }
    }

    /// (`--indoor-meter`) The camera's meter inside any interior (indoor_meter.rs), in place of the
    /// hour's, a garage's or a station's. Exact no-op at `share <= 0.0`.
    pub fn apply_indoor_meter(&mut self, share: f32, sun_alt_deg: f64) {
        use crate::indoor_meter::{COMP_EV, CUT_EV, WINDOW, lift_ev};
        let w = share.clamp(0.0, 1.0);
        if w <= 0.0 {
            return;
        }
        let to = |v: &mut f32, indoors: f64| *v += (indoors as f32 - *v) * w;
        to(&mut self.cam0[2], lift_ev(sun_alt_deg));
        to(&mut self.cam1[0], WINDOW[0]);
        to(&mut self.cam1[1], WINDOW[1]);
        to(&mut self.cam1[2], COMP_EV);
        to(&mut self.cam1[3], CUT_EV);
        // no hold on what the sun lights outdoors, no balance for open shade
        self.cam8[2] *= 1.0 - w;
        self.cam8[3] *= 1.0 - w;
    }

    /// (`--indoor-reach`) A room's own limit in place of the covered deck's, after `apply_indoor_meter`.
    /// `room` is the eye's share in an interior volume, `share` the one that call had: a deck and a
    /// station keep theirs. Exact no-op at `room <= 0.0`.
    pub fn apply_indoor_reach(&mut self, room: f32, share: f32, sun_alt_deg: f64, exposure: f64) {
        let w = room.min(share).clamp(0.0, 1.0);
        if w > 0.0 {
            use crate::indoor_meter::{lift_ev, reach_ev};
            self.cam0[2] += (reach_ev(sun_alt_deg, exposure, crate::scene_light::SceneLight::cd_per_unit()) - lift_ev(sun_alt_deg)) as f32 * w;
        }
    }

    /// (`--indoor-white`) The white balance of an eye in a room (indoor_white.rs), in place of the
    /// hour's. `hyper`: the display transform is `--hyper-tonemap`'s, which reads the share in
    /// `cam7.x` over 1. Exact no-op at `share <= 0.0`. Without `--white-balance` nothing measures the
    /// room's light, and the hyper camera takes a fixed room balance (hyper_tonemap.wgsl
    /// `CAM_ROOM_WB`) by the share.
    pub fn apply_indoor_white(&mut self, share: f32, hyper: bool) {
        let w = share.clamp(0.0, 1.0);
        if w <= 0.0 {
            return;
        }
        if self.cam6[3] <= 0.0 {
            if hyper {
                self.cam7[0] = 1.0 + w;
            }
            return;
        }
        let to = |v: &mut f32, indoors: f64| *v += (indoors as f32 - *v) * w;
        to(&mut self.cam6[0], crate::indoor_white::WARM_DEGREE);
        to(&mut self.cam6[3], crate::indoor_white::LIMIT);
        if hyper {
            self.cam7[0] = 1.0 + w;
        } else if self.cam7[3] > 0.0 {
            // the hour's own cast is the sky's
            self.cam7[..3].iter_mut().for_each(|v| to(v, 1.0));
        }
    }

    /// (`--window-view`) How far the eye is in a room by day: the display then holds the street behind
    /// its windows (window_view.rs). `--hyper-tonemap`'s camera reads it in `cam7.y` over 1.
    pub fn apply_window_view(&mut self, share: f32, sun_alt_deg: f64, hyper: bool) {
        let w = share.clamp(0.0, 1.0) * day_share(sun_alt_deg) as f32;
        if hyper && w > 0.0 {
            self.cam7[1] = 1.0 + w;
        }
    }

    /// (`--garage-enclosure`) Adapt the camera meter for an eye standing inside a covered parking
    /// garage storey (`indoor` in `0.0..=1.0`, `0.0` outside every garage or when enclosure is off):
    /// opens daytime lift headroom from 2.5 EV up to `CAM_GARAGE_INDOOR_LIFT_EV`, releases the
    /// outdoor `--sunlit-meter` hold and `--shade-balance` cast correction so bright perimeter bays
    /// do not pin interior exposure to outdoor noon sun, and brings daytime key compensation to
    /// `CAM_GARAGE_INDOOR_COMP_EV`. Exact no-op when `indoor <= 0.0`.
    pub fn apply_garage_indoor(&mut self, indoor: f32, sun_alt_deg: f64) {
        let w = indoor.clamp(0.0, 1.0);
        if w <= 0.0 {
            return;
        }
        let day = day_share(sun_alt_deg);
        let t = (w as f64) * day;
        let lift = self.cam0[2] as f64;
        if CAM_GARAGE_INDOOR_LIFT_EV > lift {
            self.cam0[2] = (lift + (CAM_GARAGE_INDOOR_LIFT_EV - lift) * t) as f32;
        }
        let comp = self.cam1[2] as f64;
        self.cam1[2] = (comp + (CAM_GARAGE_INDOOR_COMP_EV - comp) * t) as f32;
        let w0 = self.cam1[0] as f64;
        let w1 = self.cam1[1] as f64;
        self.cam1[0] = (w0 + (CAM_GARAGE_INDOOR_WINDOW[0] - w0) * t) as f32;
        self.cam1[1] = (w1 + (CAM_GARAGE_INDOOR_WINDOW[1] - w1) * t) as f32;
        self.cam8[2] *= 1.0 - w;
        self.cam8[3] *= 1.0 - w;
        if crate::garage_lights::cinematic() {
            // (`--garage-cinematic`) eliminate veiling-glare black-floor lift inside covered decks
            // so shaded bays and tyre crevices anchor to true filmic black, and slightly sharpen
            // local midtone micro-contrast across worn concrete and painted columns.
            self.cam5[0] *= 1.0 - w;
            self.cam3[2] += (0.07 * t) as f32;
        }
        if crate::garage_lights::ref_lookdev() && !crate::look::shader_features().photoreal {
            // (`--ref-lookdev`, Docs/GAME-REF-AUDIT.md; `--photoreal`'s camera terms take precedence) Night covered-deck moody practical exposure:
            // pull night auto-exposure down so unlit soffit bays stay rich dark charcoal while
            // localized overhead LED pools and grazing concrete floor reflections read crisply,
            // and keep daytime indoor exposure balanced with crisp shadow anchor (`p05 ~ 17`).
            let night_t = (w as f64) * (1.0 - day);
            self.cam1[2] = (self.cam1[2] as f64 - 1.20 * night_t + 0.04 * t) as f32;
            self.cam0[0] = (self.cam0[0] as f64 + (0.89 - self.cam0[0] as f64) * night_t) as f32;
            self.cam5[0] *= 1.0 - w;
        }
    }

    /// (`--station-patina`) Adapt the camera meter, white balance, and local exposure for an eye
    /// descending into an artificially lit underground transit station (`station_w` in `0.0..=1.0`,
    /// `0.0` outdoors or when `--no-station-patina` is active):
    /// - replaces outdoor high-sun grey-world warm-cancellation (`cam6.x = 1.0`) with restrained
    ///   architectural mixed-CCT adaptation so warm Carnelian granite corridors and cool-white
    ///   marble concourse halls keep their real warm-vs-cool contrast;
    /// - releases outdoor `--sunlit-meter` (`cam8.z`), `--shade-balance` (`cam8.w`), veiling floor
    ///   (`cam5.x`), and shadow desaturation (`cam5.z`) so beam/column shadows hold deep warm-umber
    ///   richness rather than flat lifted grey;
    /// - widens shadow & highlight room and sets photographic indoor key (`+0.32 EV`) for natural
    ///   midtone luminance and smooth highlight roll-off on backlit louver ceilings and marble.
    /// Exact bit-for-bit no-op when `station_w <= 0.0`.
    pub fn apply_station_indoor(&mut self, station_w: f32) {
        let w = station_w.clamp(0.0, 1.0);
        if w <= 0.0 {
            return;
        }
        let wf = w as f64;
        let lerp = |a: f32, b: f64| (a as f64 + (b - a as f64) * wf) as f32;
        self.cam0[0] = lerp(self.cam0[0], CAM_STATION_INDOOR_SHADOW_CONTRAST);
        self.cam0[1] = lerp(self.cam0[1], CAM_STATION_INDOOR_HIGHLIGHT_CONTRAST);
        self.cam0[2] = lerp(self.cam0[2], CAM_STATION_INDOOR_LIFT_EV);
        self.cam1[0] = lerp(self.cam1[0], CAM_STATION_INDOOR_WINDOW[0]);
        self.cam1[1] = lerp(self.cam1[1], CAM_STATION_INDOOR_WINDOW[1]);
        self.cam1[2] = lerp(self.cam1[2], CAM_STATION_INDOOR_COMP_EV);
        self.cam1[3] = lerp(self.cam1[3], CAM_STATION_INDOOR_CUT_EV);
        self.cam3[0] = lerp(self.cam3[0], CAM_STATION_INDOOR_SHADOW_ROOM_EV);
        self.cam3[1] = lerp(self.cam3[1], CAM_STATION_INDOOR_HIGHLIGHT_ROOM_EV);
        self.cam3[2] = lerp(self.cam3[2], CAM_STATION_INDOOR_DETAIL);
        self.cam3[3] = lerp(self.cam3[3], CAM_STATION_INDOOR_KNEE_EV);
        // Zero veiling glare floor & preserve shadowed stone chroma underground.
        self.cam5[0] *= 1.0 - w;
        if self.cam5[2] > 0.0 {
            self.cam5[2] = lerp(self.cam5[2], CAM_STATION_INDOOR_SHADE_SAT);
        }
        // Preserve mixed warm/cool station lighting (stop midday high-sun AWB from greying warm granite).
        if self.cam6[3] > 0.0 {
            self.cam6[0] = lerp(self.cam6[0], CAM_STATION_INDOOR_WB_WARM);
            self.cam6[1] = lerp(self.cam6[1], CAM_STATION_INDOOR_WB_COOL);
            self.cam6[2] = lerp(self.cam6[2], CAM_STATION_INDOOR_WB_TINT);
        }
        if self.cam7[3] > 0.0 {
            self.cam7[0] = lerp(self.cam7[0], 1.0);
            self.cam7[1] = lerp(self.cam7[1], 1.0);
            self.cam7[2] = lerp(self.cam7[2], 1.0);
            self.cam7[3] = lerp(self.cam7[3], CAM_STATION_INDOOR_CHROMA);
        }
        // Constant 24/7 architectural print toe underground + release outdoor sunlit-hold & sky-shade balance.
        if self.cam8[0] > 0.0 {
            let lo = self.cam8[0] as f64 + (CAM_STATION_INDOOR_TOE - self.cam8[0] as f64) * wf;
            self.cam8[0] = lo as f32;
            self.cam8[1] = toe_offset_at(lo) as f32;
        }
        self.cam8[2] *= 1.0 - w;
        self.cam8[3] *= 1.0 - w;
        self.cam9[3] = w;
    }

    /// (`--cine-camera`) as `with_camera` for the later features `bits` (`CAM_BIT_*`).
    pub fn with_camera_bits(sun_alt_deg: f64, bits: u32) -> Self {
        let mut u = Self::new();
        let tone = bits & CAM_BIT_TONE != 0;
        let p = if tone { tone_params(sun_alt_deg) } else { camera_params(sun_alt_deg) };
        u.cam0 = [p.shadow_contrast as f32, p.highlight_contrast as f32, p.max_lift_ev as f32, 1.0];
        u.cam1 = [p.window[0] as f32, p.window[1] as f32, p.compensation_ev as f32, p.max_cut_ev as f32];
        if bits & CAM_BIT_METER != 0 {
            // (`--photo-meter`) a stills camera's day key and its reach
            u.cam1[2] = photo_meter_compensation(sun_alt_deg, photo_meter_ev()) as f32;
            u.cam0[2] = photo_meter_lift(sun_alt_deg) as f32;
        }
        u.cam2 = [p.grain as f32, CAM_FLARE_GAIN as f32, 0.0, CAM_LATERAL_CA as f32];
        u.cam3 = [p.shadow_room_ev as f32, p.highlight_room_ev as f32, p.detail as f32, p.knee_ev as f32];
        u.cam4 = [p.highlight_expand as f32, p.top_ev as f32, CAM_GLARE_VEIL as f32, p.f_number as f32];
        if tone {
            let day = day_share(sun_alt_deg);
            u.cam5[0] = (CAM_TONE_FLARE[0] + (CAM_TONE_FLARE[1] - CAM_TONE_FLARE[0]) * day) as f32;
            u.cam5[2] = (CAM_TONE_SHADE_SAT[0] + (CAM_TONE_SHADE_SAT[1] - CAM_TONE_SHADE_SAT[0]) * day) as f32;
        }
        if bits & CAM_BIT_PRINT != 0 {
            let day = day_share(sun_alt_deg);
            let lo = print_toe(sun_alt_deg);
            u.cam8 = [lo as f32, toe_offset_at(lo) as f32, 0.0, 0.0];
            u.cam3[2] = (p.detail + (CAM_PRINT_DETAIL_DAY - camera_params(90.0).detail) * day) as f32;
            // the veiling glare's floor fades out by day with the print's toe (a coated prime's
            // veil is under the print's black by day; at night it keeps an unlit facade's trace).
            u.cam5[0] *= (1.0 - day) as f32;
        }
        if bits & CAM_BIT_SUNLIT != 0 {
            u.cam8[2] = day_share(sun_alt_deg) as f32;
        }
        if crate::garage_lights::ref_lookdev() && !crate::look::shader_features().photoreal {
            // (`--ref-lookdev`, Docs/GAME-REF-AUDIT.md; `--photoreal`'s camera terms take precedence) Open California midday outdoor key & highlight
            // headroom so sunlit concrete, asphalt, and vehicles reach real-world 35mm luminosity
            // (`p50 ~ 125-138`, `p95 ~ 195`) without clipping, keeping crisp print shadow contrast
            // and black floor strictly f(0)=0.
            let day = day_share(sun_alt_deg);
            u.cam1[2] += (0.82 * day) as f32;
            u.cam0[2] += (0.86 * day) as f32;
            u.cam0[0] += (0.12 * day) as f32;
            u.cam3[1] += (0.55 * day) as f32;
            u.cam5[0] *= (1.0 - day) as f32;
        }
        let le_ev = crate::light_env::current().exposure_ev as f64;
        if le_ev.abs() > 1e-4 {
            // (`EO_EXPOSURE_EV`) Global camera exposure offset (day & night, f(0)=0 preserved).
            u.cam1[2] = (u.cam1[2] as f64 + le_ev) as f32;
            if le_ev > 0.0 {
                u.cam0[2] = (u.cam0[2] as f64 + le_ev) as f32;
            } else {
                u.cam1[3] = (u.cam1[3] as f64 - le_ev) as f32;
            }
        }
        if bits & CAM_BIT_SHADE_BAL != 0 {
            u.cam8[3] = day_share(sun_alt_deg) as f32;
        }
        if bits & CAM_BIT_SHARPEN != 0 {
            u.cam5[1] = CAM_SHARPEN_DETAIL as f32;
            u.cam5[3] = 2f64.powf(-CAM_SHARPEN_STRONG_STOPS) as f32;
        }
        if bits & CAM_BIT_WB != 0 {
            let d = day_share(sun_alt_deg);
            let [n, dd] = CAM_WB_DEGREE;
            let warm = wb_warm_degree(sun_alt_deg, eo_look::features::daylight().wb_high_sun);
            u.cam6 = [(n[0] + (warm - n[0]) * d) as f32, (n[1] + (dd[1] - n[1]) * d) as f32, CAM_WB_TINT_DEGREE as f32, CAM_WB_LIMIT[0] as f32];
        }
        // (`--dusk-contrast`, natural_sky.rs) from sunset to full night the meter lifts the
        // frame no further than `DUSK_LIFT_EV` over the hour's exposure.
        u.cam0[2] = crate::natural_sky::meter_lift(u.cam0[2] as f64, sun_alt_deg, crate::natural_sky::dusk_strength()) as f32;
        u
    }
}

// ---------------------------------------------------------------------------
// (camera track, round 2) the camera model's later features. Each has its own
// switch and bit (`SkyOptions::cam_bits` -> `ShaderFeatures::camera_bits`,
// `SF_CAM_*`), compiled in only with it and with `--cine-camera`; without its
// bit the model draws exactly as before.

/// `--camera-tone`: the camera's tone kept as the model meters and curves it
/// (its exposure, local exposure and per-channel sigmoid are the model's), with
/// the hour's grade made safe at the top and split by the light:
/// - the grade's table is baked open (`cam_grade_open`: its colour is not
///   clamped at 1) and its result is mapped into the display's gamut after the
///   table (`gamut`, `cam_gamut`): a channel past `CAM_TONE_GAMUT[0]` (display
///   linear) is brought toward 1 along a rational knee that reaches it at
///   `CAM_TONE_GAMUT[1]`, part of the excess taken by darkening the colour
///   (`CAM_TONE_GAMUT[2]` of it in log, as much as the colour is saturated: a
///   neutral white is never darkened) and the rest by desaturating it toward its
///   own luminance; so a golden sky or a sunlit wall keeps its hue and a
///   gradient where the display-space warm balance pushed its red to a flat 255
///   plateau, and a grey runs to white unchanged;
/// - the highlights' warm balance held to just under white (`CAM_TONE_WARM_TOP`,
///   eo-look's grade fades it from 0.92): a golden highlight stays golden up to
///   the gamut's edge instead of a cream plateau;
/// - the shade's colour toward neutral in the scene, before the curve
///   (`CAM_TONE_SHADE_SAT` of its chroma from `CAM_TONE_SHADE_EV[0]` EV under grey,
///   full again at `[1]`; by the hour: by day and through the golden hour, not at
///   night): the sky's blue in an open shade and a deck's orange bounce both read
///   near grey, so a golden frame splits warm light from a neutral shade instead
///   of one orange cast (`CAM_TONE_GRADE_KEYS`: by day the shadows' cool balance
///   is dropped too: a shaded street is not navy);
/// - the lens's veiling glare as a floor under the frame (`CAM_TONE_FLARE`: a
///   share of the metered mean, neutral), so a night's unlit facade keeps a
///   trace of detail instead of a void;
/// - by day the highlights' room 2.5 EV over grey (was 2.8): a frame whose sky
///   gap overflows brings it down a little further;
/// - a grain of luminance only that follows the sensor's gain (the meter's lift).
pub const CAM_BIT_TONE: u32 = 1;
/// `--white-balance`: the camera's automatic white balance on the scene's own
/// light: a grey-world estimate over the frame's surfaces (no sky, no lamps
/// or deep shadow, no strongly coloured surface), corrected along the colour
/// temperature's axis by `CAM_WB_DEGREE` (by the hour, a warm light less than a
/// cool one) and the green-magenta axis by `CAM_WB_TINT_DEGREE`, in the linear
/// scene before the exposure; and the hour's grade with its tints halved over
/// that balance (`show_key`): one camera's look whose colour follows the light.
pub const CAM_BIT_WB: u32 = 2;
/// `--lens-halation`: the weather's water in the air and on the front glass
/// spreads the bright sources' light into a wider, stronger halo
/// (`cam_halation`: the weather's lamp haze and the rain's rate; energy kept as
/// the bloom is).
pub const CAM_BIT_HALATION: u32 = 4;
/// `--camera-sharpen`: the resolved frame sharpened as a camera's processing
/// does after its demosaic: the robust contrast-adaptive sharpen at
/// `CAM_SHARPEN_STRONG_STOPS` under its limit (the model's: 0.5) and, on top,
/// an unsharp mask of the 3 x 3 neighbourhood's luminance (`CAM_SHARPEN_DETAIL`
/// of the pixel's difference from its binomial blur), held inside the
/// neighbourhood's range widened by `CAM_SHARPEN_OVERSHOOT` of it (no halo,
/// no ringing), off in flat gradients as the sharpen is and where the focus blurs.
pub const CAM_BIT_SHARPEN: u32 = 8;
/// `--lens-flare`: the lens's diffraction and its inter-reflections from every
/// bright source, not only the sun: the meter finds the frame's point sources
/// (in each grid cell its brightest 4 x 4 block over `CAM_FLARE_DETECT` exposed,
/// refined to its brightest pixel, kept only where that pixel is the brightest
/// within 5 px and stands `CAM_FLARE_POINT` over a ring `CAM_FLARE_RING_PX` round
/// it, or `CAM_FLARE_ORB` x that over a ring twice as wide (a near lamp's globe in
/// its glow): a lamp, a headlamp, a glint, not a lit window, not the sun's disc)
/// into a list of at most `CAM_FLARE_SOURCES`, each with its flux over
/// `CAM_FLARE_FLUX_FLOOR` (exposed; growing only logarithmically past
/// `CAM_FLARE_FLUX_CAP`) and its colour; the post pass draws each one's diffraction
/// spikes: six (a hexagonal aperture's three edge pairs, turned
/// `CAM_FLARE_ANGLE_DEG`), a pixel wide at the core and fanning out
/// (`CAM_FLARE_WIDTH`), their intensity `CAM_FLARE_SPIKE[0]` x the flux at the core
/// falling as a straight edge's diffraction, (r0 / (r0 + r))^2
/// (`CAM_FLARE_SPIKE[1..3]`), each colour's spike as long as its wavelength
/// (`CAM_FLARE_DISPERSION`: a spike's tip goes red), drawn out to where it falls
/// under `CAM_FLARE_SPIKE[3]` (a length that grows as the square root of the flux,
/// at most `CAM_FLARE_SPIKE_MAX_PX`; a source whose spikes would be shorter than
/// `CAM_FLARE_SPIKE_MIN_PX` draws none) and fading over its last 60 %; the sun's
/// ghost chain is scaled by `CAM_FLARE_GHOST_GAIN` and its own soft starburst gives
/// way to the spikes. (Changed in round 2 iteration 3: the spikes were drawn to
/// 360 px at a 1.7 power, on far lights more than on a near lamp's globe, and the
/// ghosts 2.2 x the model's.)
pub const CAM_BIT_FLARE: u32 = 16;
/// `--camera-resolve`: the temporal resolve (sky_resolve.wgsl, `SF_CAM_RESOLVE`)
/// accumulates the frames in the unjittered image: the history is fetched where
/// the pixel's point was without this frame's sub-pixel jitter (the camera's
/// motion alone; the model's resolve fetched it at the point's unjittered place
/// but wrote it back at the jittered pixel, so every frame resampled the history
/// half a pixel off at random and the fine detail went soft); the first frames
/// after a cut averaged evenly (1 / n); a still pixel's clipping box widened
/// (`CAM_RESOLVE_GAMMA`) so the jittered coverage of an edge or a wire thinner
/// than a pixel accumulates instead of being clipped back to whichever side
/// this frame's sample fell on. Its code is in the resolve's shader only
/// (`SF_CAM_RESOLVE`, ShaderFeatures' constants); no uniform term.
pub const CAM_BIT_RESOLVE: u32 = 32;
/// `--camera-print`: by day the camera's response takes a print's black: the
/// toe's slope in the deep shadows (`CAM_TOE[0]`, a cine camera's long toe, kept
/// at night) runs to `CAM_PRINT_TOE_DAY` by day (blended over the sun's altitude as
/// the model's terms are), so a doorway, the gap under a car or a deep reveal goes
/// to black over its last stops instead of resting on a milky floor (5 and 6 EV
/// under grey at sRGB 4 and 1 instead of 10 and 6, 4 EV under at 12 instead of 17;
/// 2 and 3 EV under within 2 levels); the lens's veiling
/// floor (`--camera-tone`) fades out by day with it; and the local exposure's detail
/// against the grid's edge-aware base is raised to `CAM_PRINT_DETAIL_DAY` by day (a
/// print's local contrast: mortar, reveals and the dark of a ledge's underside read);
/// the golden hours' grade keeps no cool push in the shadows (`print_key`: the camera
/// balanced for daylight; the shade's colour is the scene's light).
pub const CAM_BIT_PRINT: u32 = 64;
/// (`--camera-hue`) the filmic curve on the luminance alone (look_cine_camera.wgsl
/// `cam_hue_tone`, CPU reference `hue_tone`): a grey lands exactly where the
/// per-channel curve (`cam_agx`) puts it, and a colour keeps its scene
/// chromaticity under `CAM_HUE_EV[0]` and runs to white along its Oklab hue over
/// it. The per-channel curve multiplied a colour's log chroma by about 1.8 two
/// stops under grey (a shaded street's blue/red 1.15 in the scene drew as 1.31:
/// the navy shade) and by 1.2 at grey with `CAM_SATURATION` on top (lime
/// leaves). No colour is added: `CAM_SATURATION`, the hour preset's saturation
/// (`wb_preset_sat`) and the grade keys' (`hue_key`) are 1 under it. Off: the
/// per-channel curve, as before.
pub const CAM_BIT_HUE: u32 = 128;
/// `--photo-meter`: by day the meter keys the frame as a stills camera does, its
/// window's log-average `CAM_PHOTO_METER_EV` over middle grey in place of the
/// model's -0.5 (`camera_params`), faded in with the day's share squared as the
/// model's own key is (the blue hour and the night keep theirs). Measured: the
/// model's day frames sat about 1.2 EV under 32 openly licensed San Francisco
/// photos (eo-photoref `bands.json`, `critic/metrics.py`: the frame's median
/// display-linear luminance 0.07-0.09 against 0.19 [0.13-0.24], a clear sky's
/// 0.24-0.39 against 0.57 [0.43-0.75]). By day it may also lift further
/// (`CAM_PHOTO_METER_LIFT_EV`). Only the meter's uniform changes (the shaders
/// are the same text); the meter still never darkens a sunlit frame under the
/// hour's exposure. Off: the model's key and lift, as before.
pub const CAM_BIT_METER: u32 = 256;
/// `--camera-chroma` (with `--camera-hue` and `--white-balance`): the hue-preserving
/// curve renders colour as a stills camera's standard profile does, the scene's
/// chroma raised `CAM_HUE_CHROMA` about its luminance before the curve (the hour
/// preset's saturation slot, `cam7.w`, 1 under the hue curve without it). The blind
/// panel of round r1-camera-hue preferred the per-channel curve's colour 16 of 25
/// pairs to none ("grey wash", "muddy black-green" shade), and in Oklab the sunlit
/// leaves' chroma under the hue curve read 0.051 (median of seven SF views) against
/// 0.061 [0.050-0.088] in 32 SF photos. The hue stays the scene's. Off: chroma 1.
pub const CAM_BIT_CHROMA: u32 = 512;
/// `--wb-luma-weight` (with `--white-balance`): the balance's grey-world estimate
/// weighs each surface block by the light it sends (its exposed luminance), not by
/// its area: the mean colour of the light the surfaces reflect, so a frame's sunlit
/// surfaces set the balance and a large shade only does where little is sunlit.
/// Measured in openly licensed San Francisco photographs (2026-12-01, six Wikimedia
/// Commons frames): a phone's balance leaves sunlit asphalt neutral in a frame half
/// in shade (Valencia Street: B/R 0.97, its shaded sidewalk 1.38) and in a sunlit one
/// (Mission and 30th: 0.96-1.00), and neutralises the shade only in a frame that is
/// nearly all shade (Mission and 3rd: 1.04). The area-weighted estimate warmed the
/// play look's shaded noon frames: the same sunlit asphalt read B/R 0.90 on Valencia
/// Street and 0.69 (beige) on Hayes Street at 12:30. Off: every block counts by its
/// area, as before.
pub const CAM_BIT_WB_LUMA: u32 = 1024;
/// `--sunlit-meter`: by day the meter never exposes a frame brighter than its sunlit
/// surfaces call for. The meter (`cam_adapt`) also averages, in log, the surface blocks
/// that are sunlit at the hour's exposure (no sky: within `CAM_SUNLIT_EV` of middle
/// grey, by the meter's own weights), takes the correction that would put that average
/// at the meter's key, and, as the sunlit share of the surfaces' weight rises through
/// `CAM_SUNLIT_SHARE`, holds the frame's correction to at most it. A sunlit frame is
/// metered as before (its sunlit and its whole average agree); a frame under a
/// cumulus's shadow or down a shaded canyon has no sunlit share and keeps the whole
/// lift; a street half in a tree's shade keeps its sunlit asphalt where a sunlit
/// street's is, and the local exposure gives its shade back what the hold took
/// (`CAM_SUNLIT_SHADE_EV`, `CamState::held`), so the shade stays where it was. Measured (2026-12-01, play
/// look, 12:30, the sun at 52 degrees): sunlit asphalt drew sRGB 123-132 on the sunlit
/// Valencia, Folsom and 38th Avenue frames and 178-203 on the half-shaded Hayes Street
/// frame (the meter's lift on its shade), where it reads 114-154 in openly licensed San
/// Francisco photographs; there the camera's shoulder took the asphalt against its
/// sidewalk from 0.56 in the scene to 0.75 on the display (the photographs: 0.54).
/// Off: the meter as before.
pub const CAM_BIT_SUNLIT: u32 = 2048;
/// (`--sunlit-meter`) a surface block counts as sunlit within these EV of middle grey at
/// the hour's exposure (the play look at 12:30: sunlit asphalt -1.1, a sunlit walk -0.3,
/// shaded asphalt -3.75, a shaded pale wall about -2.3; the top keeps a lamp or a glint out).
pub const CAM_SUNLIT_EV: [f64; 2] = [-2.0, 2.5];
/// (`--sunlit-meter`) the sunlit share of the surfaces' metered weight over which the
/// hold comes in (none under the first, whole over the second). INFERRED: a frame with a
/// tenth of its surfaces sunlit is a shaded frame with a sunlit patch; a third is a sunlit street.
pub const CAM_SUNLIT_SHARE: [f64; 2] = [0.10, 0.30];
/// (`--sunlit-meter`) the local exposure gives the shade back what the hold took off the
/// frame: a base this many EV under middle grey (after the meter) or darker takes all of
/// it, one at the second none (a sunlit surface keeps the held exposure), so a shaded
/// stretch of the street stays where the meter put it before and only the sunlit ground
/// comes down. INFERRED from the play look at 12:30 on Hayes Street: held, the sunlit
/// asphalt's base sits about 0 EV and its leaf shade's about -2.5 EV.
pub const CAM_SUNLIT_SHADE_EV: [f64; 2] = [-2.5, -0.5];
/// (`--true-dark`, plan LI0.2) one exposure for the whole frame: the camera's terms that expose
/// parts of one frame differently, or put light under the frame, go to none. The meter, the
/// exposure and the display curve stay (a camera is allowed: plan law 1).
/// - LIGHT-LEDGER(local-exposure): the local exposure's compression of the shadows and the
///   highlights, its highlight expansion and its detail gain (`cam0.xy`, `cam4.x`, `cam3.z`: 1, none);
/// - LIGHT-LEDGER(sunlit-hold-giveback): the sunlit meter's hold, whose local exposure gives the
///   shade back what the hold took (`cam8.z`: 0, so the meter is the whole frame's);
/// - LIGHT-LEDGER(veiling-floor): the lens's veiling glare as a floor under every pixel (`cam5.x`: 0).
pub fn true_dark_camera(u: &mut CineUniform) {
    u.cam0[0] = 1.0;
    u.cam0[1] = 1.0;
    u.cam3[2] = 1.0;
    u.cam4[0] = 1.0;
    u.cam5[0] = 0.0;
    u.cam8[2] = 0.0;
}

/// `--shade-balance` (with `--white-balance`): a second, local balance for the shade's light. The
/// meter also takes the mean chromaticity of the frame's shaded surfaces (`CAM_SHADE_BAL_EV` at
/// the hour's exposure) and of its sunlit ones (`CAM_SUNLIT_EV`), each a grey world as the white
/// balance's (no sky, no strong colour); the shade's cast is half their log blue/red difference,
/// and `CAM_SHADE_BAL_DEGREE` of it (only a cast bluer than the sun, at most `CAM_SHADE_BAL_LIMIT`,
/// by day) is taken off each pixel as far as it lies in shade (`CAM_SHADE_BAL_PX_EV`), its
/// luminance kept. Unlike the shade's desaturation (`CAM_TONE_SHADE_SAT`) it moves only the
/// light's colour: a red car or a lawn in shade keeps its chroma. Measured (2026-12-01): in an
/// openly licensed photograph of Valencia Street half in shade the shaded sidewalk reads 1.42 x
/// the sunlit asphalt's blue/red, where the play look's scene light gives about 2.0 x (Hayes
/// Street, 12:30: its shade 1.68 against its sunlit asphalt 0.83 on the display). Off: as before.
pub const CAM_BIT_SHADE_BAL: u32 = 4096;
/// (`--shade-balance`) a surface block counts as shaded within these EV of middle grey at the
/// hour's exposure (the play look at 12:30: shaded asphalt -3.75, sunlit asphalt -1.1).
pub const CAM_SHADE_BAL_EV: [f64; 2] = [-6.5, -2.2];
/// (`--shade-balance`) the share of the shade's cast taken off: the photograph's 1.42 x against
/// the scene's 2.0 x is about half of it in log (log2 1.42 / log2 2.0 = 0.51).
pub const CAM_SHADE_BAL_DEGREE: f64 = 0.5;
/// (`--shade-balance`) the largest correction a channel takes (log2).
pub const CAM_SHADE_BAL_LIMIT: f64 = 0.35;
/// (`--shade-balance`) a pixel takes all of the correction at the first EV about middle grey at
/// the hour's exposure (as the estimate's bands; before the meter and the local exposure, which
/// lift the shade) and under it, none from the second: the play look at 12:30 puts shaded asphalt
/// at -3.75 and sunlit asphalt at -1.1 (a sunlit surface darker than albedo 0.05 takes some).
pub const CAM_SHADE_BAL_PX_EV: [f64; 2] = [-3.0, -1.6];
/// (`--shade-balance`) its histogram slots after the sunlit meter's: the shaded blocks' red, green,
/// blue (x weight) and weight, then the sunlit blocks'.
pub const CAM_SHADE_SLOTS: u64 = 8;
/// (`--room-exposure`) its histogram slots after those: a room's mid-tone red, green, blue
/// (each over its luminance, x weight) and weight.
/// Then the frame's block count and the histogram of its near blocks (the sunlit share).
pub const CAM_ROOM_SLOTS: u64 = 4 + 1 + 32 + 32 + 64 + 32 + 64;
/// (`--sunlit-meter`) the meter's histogram buffer's slots after the white balance's
/// (cine_camera.wgsl `cam_build`): the surfaces' weight, the sunlit weight, and the
/// sunlit blocks' EV over `CAM_SUNLIT_EV[0]` summed by weight (x 64).
pub const CAM_SUNLIT_SLOTS: u64 = 3;
mod daylight_shoulder;
mod shade_exposure;

/// (`--anamorphic-lens` / `--no-anamorphic-lens`) physically grounded vintage 2x cylindrical
/// anamorphic prime optics: multi-coated horizontal diffraction streaks with subtle outer-feather
/// spectral dispersion, compact short cross-glints, filled translucent 1.9x vertical oval
/// counter-ghosts (zero hollow O-rings), threshold-gated golden-hour & skylight optical veiling
/// glare + micro-specular glints, elliptical `cos^4` falloff, outer-15%-corner silhouette lateral
/// micro-fringing, and bounded warm red-orange filmic halation, executed strictly post-TAA and
/// pre-AgX tonemap in exposed scene-linear HDR.
pub const CAM_BIT_ANAMORPHIC: u32 = 8192;

/// (`--anamorphic-lens`) Vertical-to-horizontal elongation aspect ratio (`1.90x`, within `1.8x..2.0x`)
/// for filled translucent coated-lens vertical oval counter-ghosts & solar ghosts.
pub const ANAM_PRIME_OVAL_ASPECT: f64 = 1.90;
/// (`--anamorphic-lens`) Strict exposed-linear luminance threshold `[lo, hi]` for golden-hour &
/// sunlit skylight wide optical veiling glare (zero on flat sunlit walls, clear sky, and shadows).
pub const ANAM_PRIME_VEIL_KNEE: [f64; 2] = [0.11, 0.42];
/// (`--anamorphic-lens`) Strict exposed-linear specular threshold `[lo, hi]` for crisp
/// micro-specular glints off polished water, brass handrails, chrome, and glass.
pub const ANAM_PRIME_GLINT_KNEE: [f64; 2] = [2.40, 5.20];
/// (`--anamorphic-lens`) Strict excess-bloom threshold `[lo, hi]` for bounded warm red-orange
/// filmic halation around sharp bright-on-dark practicals (streetlamps, crimson neon, clock dial,
/// evening market pendants).
pub const ANAM_PRIME_HALATION_KNEE: [f64; 2] = [0.016, 0.18];

/// (`--anamorphic-lens`) CPU reference of `cam_anam_oval_fill`: strictly monotonically decreasing
/// center-weighted filled translucent coated-lens oval profile (`rn = 0` at center, `1` at nominal
/// radius, `0` beyond `1.18`), mathematically guaranteeing zero hollow O-rings.
pub fn anam_prime_oval_fill(rn: f64) -> f64 {
    if !rn.is_finite() || rn < 0.0 || rn >= 1.18 {
        return 0.0;
    }
    let disc = 1.0 - eo_look::math::smoothstep(0.68, 1.18, rn);
    let dome = 0.62 + 0.38 * (-1.6 * rn * rn).exp();
    disc * dome
}

/// (`--anamorphic-lens`) CPU reference of `cam_anam_coat_tint`: chroma-preserving vintage 2x
/// multi-coated anamorphic tint with subtle outer-feather spectral dispersion (`u_along` in `0..1`):
/// - cool LEDs / neutral headlights -> `H ~= 220 deg` cobalt-cyan -> delicate deep-indigo feather;
/// - warm tungsten / sodium Ferry lamps & pendants -> `H ~= 30 deg` amber-gold -> amber-copper;
/// - ruby-crimson taillights & rooftop neon -> rich ruby-crimson -> deep garnet feather;
/// - emerald green traffic signals -> preserved emerald -> subtle emerald-cyan feather.
pub fn anam_prime_coat_tint(src_rgb: [f64; 3], u_along: f64) -> [f64; 3] {
    let s = src_rgb.map(|v| if v.is_finite() { v.max(0.0) } else { 0.0 });
    let sl = (0.2126 * s[0] + 0.7152 * s[1] + 0.0722 * s[2]).max(1e-5);
    let sn = s.map(|v| v / sl);
    let sum_c = (sn[0] + sn[1] + sn[2]).max(1e-4);
    let warm_idx = (sn[0] - sn[2]) / sum_c;
    let crimson_idx = (sn[0] - sn[1].max(sn[2])) / sn[0].max(1e-4);
    let ruby_w = eo_look::math::smoothstep(0.45, 0.72, crimson_idx)
        * (1.0 - eo_look::math::smoothstep(0.28, 0.48, sn[1] / sn[0].max(1e-4)));
    let green_idx = (sn[1] - sn[0].max(sn[2])) / sn[1].max(1e-4);
    let green_w = eo_look::math::smoothstep(0.28, 0.56, green_idx);
    let warm_w = eo_look::math::smoothstep(0.08, 0.34, warm_idx) * (1.0 - ruby_w) * (1.0 - green_w);
    let cool_w = (1.0 - warm_w - ruby_w - green_w).max(0.0);

    let u = u_along.clamp(0.0, 1.0);
    let mid_t = eo_look::math::smoothstep(0.06, 0.44, u);
    let disp_t = eo_look::math::smoothstep(0.46, 0.96, u);
    let lerp3 = |a: [f64; 3], b: [f64; 3], t: f64| [0, 1, 2].map(|i| a[i] + (b[i] - a[i]) * t);
    let cool_c = lerp3([0.372, 0.946, 3.380], [0.320, 0.380, 3.150], 0.72 * disp_t);
    let warm_c = lerp3([1.922, 0.807, 0.192], [1.950, 0.440, 0.105], 0.72 * disp_t);
    let ruby_c = lerp3([3.150, 0.380, 0.260], [2.650, 0.240, 0.520], 0.55 * disp_t);
    let grn_c = lerp3([0.280, 1.240, 0.720], [0.220, 1.050, 1.150], 0.50 * disp_t);
    let coat_target = [0, 1, 2].map(|i| cool_c[i] * cool_w + warm_c[i] * warm_w + ruby_c[i] * ruby_w + grn_c[i] * green_w);
    let coat_amt = (0.18 + (0.78 - 0.18) * mid_t) * (1.0 - 0.18 * ruby_w);
    lerp3(sn, coat_target, coat_amt)
}

/// (`--anamorphic-lens`) CPU reference of the luminance threshold gate for golden-hour / skylight
/// optical veiling glare (`wide_y` exposed bloom luma, `cur_y` local pixel exposed luma).
pub fn anam_prime_veil_gate(wide_y: f64, cur_y: f64) -> f64 {
    if !wide_y.is_finite() || wide_y <= ANAM_PRIME_VEIL_KNEE[0] {
        return 0.0;
    }
    let peak = eo_look::math::smoothstep(ANAM_PRIME_VEIL_KNEE[0], ANAM_PRIME_VEIL_KNEE[1], wide_y);
    let sh = eo_look::math::smoothstep(0.015, 0.14, cur_y.max(0.0) + 0.25 * wide_y);
    peak * sh
}

/// (`--anamorphic-lens`) CPU reference of the bounded warm red-orange filmic halation gate
/// (`ex_y` excess ring bloom exposed luma, `cur_y` local pixel exposed luma).
pub fn anam_prime_halation_gate(ex_y: f64, cur_y: f64) -> f64 {
    if !ex_y.is_finite() || ex_y <= ANAM_PRIME_HALATION_KNEE[0] {
        return 0.0;
    }
    let bright = eo_look::math::smoothstep(ANAM_PRIME_HALATION_KNEE[0], ANAM_PRIME_HALATION_KNEE[1], ex_y);
    let dark_edge = (1.0 - eo_look::math::smoothstep(0.16, 0.72, cur_y.max(0.0)))
        * eo_look::math::smoothstep(0.005, 0.045, ex_y - 0.14 * cur_y.max(0.0));
    bright * dark_edge
}
/// Explicit local exposure adjustment. The standard camera bundle keeps
/// its original settings even when selected with --cine-camera.
pub const CAM_BIT_SHADE_EXPOSURE: u32 = 1 << 14;
/// (`--adapt-glare` / `--no-adapt-glare`) transient dark-to-light eye-adaptation glare
/// (dazzling onset horizontal streak + shimmering ciliary starburst + localized bloom halo
/// that smoothly fades to exact zero over ~0.6-1.6 s as the eye adapts). Auto-ON in
/// `--play` and `--play-look`; kept out of `CAM_BITS_ALL` so plain/`--quality` tiers stay untouched.
pub const CAM_BIT_ADAPT_GLARE: u32 = 1 << 15;
/// Opt-in compensation for lifted daylight midtones on the Hyper display path.
pub const CAM_BIT_DAYLIGHT_SHOULDER: u32 = 1 << 16;
pub const CAM_BITS_ALL: u32 = CAM_BIT_TONE | CAM_BIT_WB | CAM_BIT_HALATION | CAM_BIT_SHARPEN | CAM_BIT_FLARE | CAM_BIT_RESOLVE | CAM_BIT_PRINT | CAM_BIT_HUE | CAM_BIT_METER | CAM_BIT_CHROMA | CAM_BIT_WB_LUMA | CAM_BIT_SUNLIT | CAM_BIT_SHADE_BAL | CAM_BIT_ANAMORPHIC;

/// Selecting the cinematic camera enables its color and exposure controls.
/// The cylindrical optics are independent of this preset, in either CLI order.
pub fn camera_preset_bits(previous: u32, on: bool) -> u32 {
    if !on {
        return 0;
    }
    let keep = CAM_BIT_ANAMORPHIC | CAM_BIT_SHADE_EXPOSURE | CAM_BIT_ADAPT_GLARE | CAM_BIT_DAYLIGHT_SHOULDER;
    (CAM_BITS_ALL & !CAM_BIT_ANAMORPHIC) | (previous & keep)
}
/// (`--camera-chroma`) the profile's chroma gain about luminance (INFERRED: 0.061 / 0.051,
/// rounded down so the shaded leaves, 0.025 against 0.027, are not pushed past the photos).
pub const CAM_HUE_CHROMA: f64 = 1.15;
/// (`--photo-meter`) where the day meter's window lands, EV over middle grey
/// (INFERRED from the photo library above; `EO_CAM_METER_EV` overrides it for a sweep).
pub const CAM_PHOTO_METER_EV: f64 = 0.5;
/// (`--photo-meter`) the day meter's largest lift over the hour's exposure (EV), in place of
/// the model's 1.3: a stills camera's auto exposure brings a street under a cumulus's shadow
/// (the sun cut to a tenth, measured on the Long Bridge St card: probe 11 against the
/// physical sun) up to its key; the model's 1.3 EV stopped short and left it dark and flat
/// (the day keys +0.5 and +1.0 EV drew the same frame). The night's lift is kept.
/// LIGHT-LEDGER(day-meter-lift) (a whole-frame camera: kept under `--true-dark`, decision B2).
pub const CAM_PHOTO_METER_LIFT_EV: f64 = 2.5;

/// (`--photo-meter`) the day key, `EO_CAM_METER_EV` when set (a tuning sweep), else `CAM_PHOTO_METER_EV`.
pub fn photo_meter_ev() -> f64 {
    static EV: std::sync::OnceLock<f64> = std::sync::OnceLock::new();
    *EV.get_or_init(|| std::env::var("EO_CAM_METER_EV").ok().and_then(|v| v.parse::<f64>().ok()).filter(|v| v.is_finite() && v.abs() <= 3.0).unwrap_or(CAM_PHOTO_METER_EV))
}

/// (`--photo-meter`) the meter's largest lift at a sun altitude: the model's moved to
/// `CAM_PHOTO_METER_LIFT_EV` by the day's share, as the model blends its own.
pub fn photo_meter_lift(sun_alt_deg: f64) -> f64 {
    camera_params(sun_alt_deg).max_lift_ev + (CAM_PHOTO_METER_LIFT_EV - camera_params(90.0).max_lift_ev) * day_share(sun_alt_deg)
}

/// (`--photo-meter`) the meter's compensation at a sun altitude with the day key
/// `day_ev`: the model's (`camera_params`) moved by the day key's difference x the
/// day's share squared, as the model fades its own key in.
pub fn photo_meter_compensation(sun_alt_deg: f64, day_ev: f64) -> f64 {
    let day = day_share(sun_alt_deg);
    camera_params(sun_alt_deg).compensation_ev + (day_ev - camera_params(90.0).compensation_ev) * day * day
}
/// (`--camera-hue`) the highlights' roll to white: the Oklab chroma fades from
/// `[0]` EV over middle grey (scene luminance, exposed) and is gone at `[1]`
/// (a film's highlights desaturate as its layers saturate; under the knee a
/// colour is the scene's).
pub const CAM_HUE_EV: [f64; 2] = [2.0, 4.5];

/// (`--camera-tone`) the display gamut's soft edge (display linear): the knee a
/// channel is held under, where the rational curve reaches 1, and the share of
/// the excess (in log, x the colour's saturation) taken by darkening rather than
/// desaturating.
pub const CAM_TONE_GAMUT: [f64; 3] = [0.85, 1.6, 0.8];
/// (`--camera-tone`) the highlights' warm balance fades out over this display
/// luma (eo-look's grade: 0.92 .. 1).
pub const CAM_TONE_WARM_TOP: [f64; 2] = [0.97, 1.0];
/// (`--camera-tone`) the shade's chroma kept (at night, by day) at
/// `CAM_TONE_SHADE_EV[0]` EV about middle grey and under it, all of it from `[1]`.
pub const CAM_TONE_SHADE_SAT: [f64; 2] = [1.0, 0.7];
pub const CAM_TONE_SHADE_EV: [f64; 2] = [-4.0, -1.2];
/// (`--camera-tone`) the lens's veiling glare as a floor: this share of the
/// metered mean (exposed) under every pixel, at night and by day (a coated
/// prime's 0.5-1.5 % veiling glare index).
pub const CAM_TONE_FLARE: [f64; 2] = [0.015, 0.004];
/// (`--camera-tone`) the grain's standard deviation at its peak (display), night
/// and day, before the sensor's gain (x sqrt of the meter's lift, clamped to
/// 0.5 .. 3); luminance only.
pub const CAM_TONE_GRAIN: [f64; 2] = [0.0055, 0.0035];
/// (`--camera-tone`) the highlights' room by day (EV over grey; the model's 2.8).
pub const CAM_TONE_HIGHLIGHT_ROOM_EV: f64 = 2.5;

/// (`--camera-sharpen`) the robust sharpen's strength in stops under its limit
/// (the model's `CAM_SHARPEN_STOPS` is 0.5).
pub const CAM_SHARPEN_STRONG_STOPS: f64 = 0.15;
/// (`--camera-sharpen`) the unsharp mask's amount on the 3 x 3 binomial band of
/// the range-compressed luminance, and how far past the neighbourhood's range it
/// may take the pixel (a share of the range).
pub const CAM_SHARPEN_DETAIL: f64 = 0.65;
pub const CAM_SHARPEN_OVERSHOOT: f64 = 0.08;

/// (`--air-lens`) the highlights' room by day (EV over middle grey, after the meter): the frame's
/// brightest 1 % (`CAM_RANGE_SHARE`) is brought inside it by the local exposure. The model's 2.8
/// (2.5 under `--camera-tone`) put every sunlit frame's top near sRGB 210-217 (the curve's +2.5 EV),
/// where six openly licensed San Francisco street photographs (street-colour-check/real, A-J) reach
/// a 99th percentile of 227-250 (median 240) and a 99.9th of 245-255: 3.6 EV draws the 99th
/// percentile at about 238 on the curve (`agx_per_channel`), its 99.9th short of white.
pub const CAM_AIR_HIGHLIGHT_ROOM_EV: f64 = 3.6;
/// (`--air-lens`) by day a frame whose brightest sources fall short is expanded over a knee as
/// the night's is (`cam_push`: a stills camera's curve, steeper than the film-like sigmoid's
/// shoulder, puts a sunlit wall near white): the frame's brightest 0.1 % (`CAM_TOP_SHARE`) are
/// placed at `CAM_AIR_DAY_TOP_EV` over grey (sRGB ~241 on the curve) by at most
/// `CAM_AIR_DAY_EXPAND`, over `CAM_AIR_DAY_PUSH_KNEE_EV` (under it, the mid-tones keep their
/// level). The photographs above hold their 95th percentile at 197-226 and their 99.9th at
/// 246-255; the model's sunlit frames 166-206 and 205-222 (the play look's cards 1, 2, 4, 7, 8),
/// with the mid-tones matched (50th percentile 78-141 against 74-137).
pub const CAM_AIR_DAY_TOP_EV: f64 = 3.8;
pub const CAM_AIR_DAY_EXPAND: f64 = 1.6;
pub const CAM_AIR_DAY_PUSH_KNEE_EV: f64 = 1.0;
/// (`--air-lens`, with `--white-balance`) the colour rendering's chroma by day (1: the scene's):
/// the photographs' mean HSV saturation is 46-80 of 255 against the model's sunlit cards' 23-34,
/// part of it their content (paint, signals, foliage); a camera's standard profile carries ~8 %
/// more chroma than a neutral one (INFERRED), and the highlights' expansion fades some (`CAM_HUE_EV`).
pub const CAM_AIR_DAY_CHROMA: f64 = 1.08;
/// (`--air-lens`) the night's key raised by this much (EV, faded out by day with `day_share`), and
/// the meter's largest lift with it (the night meter sits at its lift, so the key alone moved
/// nothing): the model's -1.4 EV drew a lit SoMa street at a median of sRGB 23 at the end of
/// nautical twilight and a night street at 27; a city night photograph's median sits about 30-45
/// (INFERRED), dark but legible.
pub const CAM_AIR_NIGHT_KEY_EV: f64 = 0.55;
/// (`--air-lens`, `--camera-sharpen`) the unsharp band fades out where its 3 x 3 neighbourhood's
/// range (range-compressed, over its brightest) passes the first share and is gone at the second
/// (a silhouette against the sky, a pole, a palm's fronds), and takes no overshoot: the band's 8 %
/// past the range drew a bright ring round dark shapes against a bright sky. Texture under the
/// first share (mortar, cracks, grain of a wall) keeps the band's whole gain.
pub const CAM_AIR_SHARPEN_EDGE: [f64; 2] = [0.18, 0.45];

/// (`--air-lens`) the camera's terms the switch moves (the uniform's; the sharpen's edge and the
/// push's knee are its shaders', `SF_AIR_LENS`): by day the highlights' room
/// (`CAM_AIR_HIGHLIGHT_ROOM_EV`), the highlights' expansion (`CAM_AIR_DAY_*`; `cam9.z` the push's
/// knee, the night's knee by night) and the chroma (`CAM_AIR_DAY_CHROMA`, where the white
/// balance's colour rendering is on: `cam7.w` > 0); by night the key and the meter's lift
/// (`CAM_AIR_NIGHT_KEY_EV`). The white balance, the curve and the grade are the model's.
pub fn air_lens_terms(u: &mut CineUniform, sun_alt_deg: f64) {
    let day = day_share(sun_alt_deg);
    let room = u.cam3[1] as f64;
    u.cam3[1] = (room + (CAM_AIR_HIGHLIGHT_ROOM_EV.max(room) - room) * day) as f32;
    u.cam1[2] += (CAM_AIR_NIGHT_KEY_EV * (1.0 - day)) as f32;
    u.cam0[2] += (CAM_AIR_NIGHT_KEY_EV * (1.0 - day)) as f32;
    u.cam4[0] += ((CAM_AIR_DAY_EXPAND - 1.0) * day) as f32;
    u.cam4[1] += ((CAM_AIR_DAY_TOP_EV - u.cam4[1] as f64) * day) as f32;
    u.cam9[2] = (u.cam3[3] as f64 + (CAM_AIR_DAY_PUSH_KNEE_EV - u.cam3[3] as f64) * day) as f32;
    if u.cam7[3] > 0.0 {
        u.cam7[3] *= (1.0 + (CAM_AIR_DAY_CHROMA - 1.0) * day) as f32;
    }
}

// ---- (`--photoreal`, opt-in) photographic camera, H&D toe, optics and exposure constants ----

/// (`--photoreal`) realistic coated full-frame prime optical fall-off (`cos^4` strength;
/// ~-10% / -0.15 EV at extreme 16:9 corners instead of `CAM_VIGNETTE = 0.5`'s -37%).
pub const CAM_PHOTOREAL_VIGNETTE: f64 = 0.14;
/// (`--photoreal`) sensitometric H&D deep-shadow toe slopes (night, clear day) for `tone_log_at`:
/// strictly C^1 monotonic, middle grey (0.18) invariant, f(0) = 0; gentle night toe (0.56) avoids
/// crushing dark brick/asphalt while clear day (1.08) and overcast (+0.08) anchor deep architectural shade.
pub const CAM_PHOTOREAL_TOE: [f64; 2] = [0.56, 1.08];
/// (`--photoreal`) extra H&D toe depth blended in under overcast skies (0.0 clear -> +0.15 overcast).
pub const CAM_PHOTOREAL_OVERCAST_TOE_ADD: f64 = 0.15;
/// (`--photoreal`) bilateral local-exposure shadow-compression floors (night, clear day): prevents
/// local exposure from lifting crevices, soffits, arches, and wet asphalt flat (overcast raises
/// further toward 0.99 to disable milky shadow lifting).
pub const CAM_PHOTOREAL_SHADOW_CONTRAST: [f64; 2] = [0.96, 0.95];
/// (`--photoreal`) shadow headroom below middle grey (EV; night, clear day) before local compression acts.
pub const CAM_PHOTOREAL_SHADOW_ROOM_EV: [f64; 2] = [6.0, 5.3];
/// (`--photoreal`) edge-aware local micro-contrast gain (night, day): restrained to preserve natural
/// optical acuity without amplifying specular glass-mullion high-frequency ringing.
pub const CAM_PHOTOREAL_DETAIL: [f64; 2] = [1.03, 1.07];
/// (`--photoreal`) restrained 3x3 unsharp mask amount (down from `CAM_SHARPEN_DETAIL = 0.65`)
/// to prevent highlight HF noise on dense curtain-wall reflections while keeping stonework sharp.
pub const CAM_PHOTOREAL_SHARPEN_DETAIL: f64 = 0.40;
/// (`--photoreal`) high-sun clear-sky exposure compensation lift (EV over `--photo-meter`,
/// faded in over sun altitude 10..26 deg and gated off under overcast) so sunlit midday California
/// streets reach crisp highlights without lifting shaded foregrounds flat.
pub const CAM_PHOTOREAL_CLEAR_DAY_EV: f64 = 0.14;
/// (`--photoreal`) golden-hour low-sun exposure trim (EV) preserving moody canyon shadow contrast.
pub const CAM_PHOTOREAL_GOLDEN_EV: f64 = -0.04;
/// (`--photoreal`) overcast daytime exposure trim (EV) recovering bright coastal overcast sky
/// (`p95 ~ 230-236`) while deeper overcast H&D toe and S-curve pull wet darks to `p01 <= 12`.
pub const CAM_PHOTOREAL_OVERCAST_EV: f64 = -0.18;
/// (`--photoreal`) additional night key & lift headroom (EV on top of `--air-lens`'s +0.55 EV)
/// keeping foreground night brick/road breathable (`p50 ~ 28-32`, crush `< 4.5%`) against `f(0)=0` pitch blacks.
pub const CAM_PHOTOREAL_NIGHT_EV: f64 = 0.28;
/// (`--photoreal`) night highlight expansion cap (replaces `1.5` so lifted night exposure keeps
/// storefronts/headlights cleanly on AgX path-to-white around `p95 ~ 150` without blowing out).
pub const CAM_PHOTOREAL_NIGHT_EXPAND: f64 = 1.26;
/// (`--photoreal`) daytime shadow chroma retention (replaces `CAM_TONE_SHADE_SAT[1] = 0.70`,
/// since `--shade-balance` already removes excess sky-blue cast).
pub const CAM_PHOTOREAL_SHADE_SAT_DAY: f64 = 0.86;
/// (`--photoreal`) night white-balance adaptation degrees `[warm, cool]`: preserve warm tungsten
/// storefronts/streetlamps (0.08) while neutralizing cold slate-blue ambient haze (0.36).
pub const CAM_PHOTOREAL_WB_NIGHT: [f64; 2] = [0.08, 0.36];
/// (`--photoreal`) post-TAA organic 35mm dye-cloud film grain standard deviation (night, day):
/// subtle optical texture preserving clean dark shadows and near-baseline TAA stability.
pub const CAM_PHOTOREAL_GRAIN: [f64; 2] = [0.0042, 0.0026];
/// (`--photoreal`) restrained coated-prime sun glare gain and veiling-glare core (eliminates wide
/// milky glare wash over nearby shaded glass while preserving crisp solar disc scatter).
pub const CAM_PHOTOREAL_FLARE_GAIN: f64 = 0.42;
pub const CAM_PHOTOREAL_GLARE_VEIL: f64 = 0.28;
/// (`--photoreal`) highlight headroom and top placement (EV over middle grey) by day.
pub const CAM_PHOTOREAL_HIGHLIGHT_ROOM_EV: f64 = 3.6;
pub const CAM_PHOTOREAL_DAY_TOP_EV: f64 = 3.9;

/// (`--photoreal`) photographic calibration of the camera uniform on top of `air_lens_terms`.
/// Strictly opt-in (`ShaderFeatures::photoreal`): never called when `--no-photoreal`.
/// Guarantees `u.cam5[0] == 0.0` (strict `f(0) = 0`, zero veiling-glare black floor), deeper C^1
/// H&D shadow toe, restrained bilateral shadow lift, clear-day midtone exposure without lifting
/// overcast midtones, warm-preserving night white balance, and subtle 35mm dye-cloud grain.
pub fn photoreal_terms(u: &mut CineUniform, sun_alt_deg: f64, overcast: f64, bits: u32, indoor_weight: f64) {
    let day = day_share(sun_alt_deg);
    let alt = if sun_alt_deg.is_nan() { 90.0 } else { sun_alt_deg };
    let ov = if overcast.is_nan() { 0.0 } else { overcast.clamp(0.0, 1.0) };
    let clear_sky = 1.0 - eo_look::math::smoothstep(0.15, 0.55, ov);
    let high_sun = eo_look::math::smoothstep(10.0, 26.0, alt);
    let golden = eo_look::math::smoothstep(-2.0, 4.0, alt) * (1.0 - high_sun) * clear_sky;
    let clear_midday = day * high_sun * clear_sky;
    let outdoor = 1.0 - if indoor_weight.is_nan() { 0.0 } else { indoor_weight.clamp(0.0, 1.0) };
    let mix = |n: f64, d: f64| n + (d - n) * day;

    // 1. Bilateral local exposure: protect true shadow depth (and disable overcast shadow lift).
    let sc_day = (CAM_PHOTOREAL_SHADOW_CONTRAST[1] + 0.04 * ov).min(0.99);
    let sr_day = CAM_PHOTOREAL_SHADOW_ROOM_EV[1] + 0.7 * ov;
    u.cam0[0] = mix(CAM_PHOTOREAL_SHADOW_CONTRAST[0], sc_day) as f32;
    u.cam3[0] = mix(CAM_PHOTOREAL_SHADOW_ROOM_EV[0], sr_day) as f32;
    u.cam3[2] = mix(CAM_PHOTOREAL_DETAIL[0], CAM_PHOTOREAL_DETAIL[1]) as f32;

    // 2. Highlight headroom & outdoor exposure balance (indoor garages/lifts kept intact).
    let room = u.cam3[1] as f64;
    u.cam3[1] = (room + (CAM_PHOTOREAL_HIGHLIGHT_ROOM_EV.max(room) - room) * day) as f32;
    u.cam4[0] = (u.cam4[0] as f64 + (CAM_PHOTOREAL_NIGHT_EXPAND - u.cam4[0] as f64) * (1.0 - day) + 0.20 * day * ov) as f32;
    u.cam4[1] = (u.cam4[1] as f64 + (CAM_PHOTOREAL_DAY_TOP_EV - u.cam4[1] as f64) * day) as f32;
    if u.cam9[2] > 0.0 {
        u.cam9[2] = ((u.cam9[2] as f64) - 0.20 * day * ov).max(0.5) as f32;
    }
    let exp_delta = CAM_PHOTOREAL_CLEAR_DAY_EV * clear_midday
        + CAM_PHOTOREAL_GOLDEN_EV * golden
        + CAM_PHOTOREAL_OVERCAST_EV * day * ov
        + CAM_PHOTOREAL_NIGHT_EV * (1.0 - day);
    u.cam1[2] += (exp_delta * outdoor) as f32;
    u.cam0[2] += (CAM_PHOTOREAL_NIGHT_EV * (1.0 - day) * outdoor) as f32;

    // 3. Strict f(0) = 0 black floor (zero additive veiling-glare floor) & natural shade chroma.
    if bits & CAM_BIT_TONE != 0 {
        u.cam5[0] = 0.0;
        u.cam5[2] = (1.0 + (CAM_PHOTOREAL_SHADE_SAT_DAY - 1.0) * day) as f32;
    }
    if bits & CAM_BIT_SHARPEN != 0 {
        u.cam5[1] = CAM_PHOTOREAL_SHARPEN_DETAIL as f32;
    }

    // 4. Sensitometric H&D shadow toe (`tone_log_at`, middle grey 0.18 invariant).
    if bits & CAM_BIT_PRINT != 0 {
        let lo_day = CAM_PHOTOREAL_TOE[1] + CAM_PHOTOREAL_OVERCAST_TOE_ADD * ov;
        let lo = mix(CAM_PHOTOREAL_TOE[0], lo_day);
        u.cam8[0] = lo as f32;
        u.cam8[1] = toe_offset_at(lo) as f32;
    }

    // 5. White balance & natural chroma (preserve warm tungsten night, crisp golden/midday, cool overcast).
    if bits & CAM_BIT_WB != 0 {
        let warm_day = wb_warm_degree(sun_alt_deg, eo_look::features::daylight().wb_high_sun);
        u.cam6[0] = (CAM_PHOTOREAL_WB_NIGHT[0] + (warm_day - CAM_PHOTOREAL_WB_NIGHT[0]) * day) as f32;
        u.cam6[1] = (CAM_PHOTOREAL_WB_NIGHT[1] + (CAM_WB_DEGREE[1][1] - CAM_PHOTOREAL_WB_NIGHT[1]) * day) as f32;
        if u.cam7[3] > 0.0 {
            let clear_chroma = 1.20 + 0.04 * clear_midday;
            let chroma = clear_chroma + (1.12 - clear_chroma) * (day * ov);
            u.cam7[3] = chroma as f32;
        }
    }

    // 6. Coated-prime glare restraint & post-TAA organic dye-cloud film grain peak.
    u.cam2[0] = mix(CAM_PHOTOREAL_GRAIN[0], CAM_PHOTOREAL_GRAIN[1]) as f32;
    u.cam2[1] = CAM_PHOTOREAL_FLARE_GAIN as f32;
    u.cam4[2] = CAM_PHOTOREAL_GLARE_VEIL as f32;
}

/// (`--photo-tonemap`) Photographic daytime dynamic-range headroom, overcast ground exposure lift,
/// velvety shadow depth, shadow chroma preservation, and crisp photographic lens micro-contrast
/// on the camera uniform. Strictly `0` through blue hour (`sun_alt <= -1 deg`) and night so
/// night/blue-hour renders remain byte-for-byte unchanged:
/// - `grade.w`: daytime photographic AgX blend weight (`smoothstep(-1, 5, sun_alt_deg)`; `cam9.w`
///   is `--station-patina`'s station weight);
/// - daytime `highlight_room_ev` (`cam3.y`) raised to 3.85 EV and `highlight_contrast` floor
///   (`cam0.y`) raised to 0.78 so bilateral local exposure avoids crushing sunlit rims/curbs in
///   shade-dominated close-ups and leaves cloud/sky roll-off to the AgX shoulder;
/// - daytime `shadow_room_ev` (`cam3.x`) raised to 4.40 EV, `shadow_contrast` floor (`cam0.x`)
///   raised to 0.88, and daytime veiling-glare floor (`cam5.x`) reduced by 85% (for paths without
///   `--camera-print`) so deep inter-tuft crevices and curb undercuts anchor into velvety blacks
///   without milky lift;
/// - overcast exposure compensation (`cam1.z`) lifted +0.58 EV AND overcast lift ceiling (`cam0.z`)
///   opened to 2.86 EV (preserving larger indoor garage headroom) so overcast ground stays airy
///   (`p50 ~ 110-116`, crisp marine-layer sky headroom) while `cam_local`'s overcast crevice anchor
///   holds drain mouths, curb undercuts, and dark pockets deep (`p01 ~ 11-13, Crush <= 0.35%`);
/// - daytime highlight push (`cam4.x = 1.38`, `cam4.y = 3.55` over a `0.65 EV` knee on normal
///   daylight/overcast frames, smoothly widening on clear shade-dominated frames in `cine_camera.wgsl`
///   & `look_cine_camera.wgsl`) lets sunlit curbs/asphalt in shade close-ups shine cleanly without
///   disturbing shadows or overshooting golden-hour highlights;
/// - daytime shadow chroma floor (`cam5.z`) preserved at 0.88 (paired with Oklab green chroma
///   restraint in `cam_photo_agx`) so shaded foliage retains deep natural density without vivid
///   emerald overshoot;
/// - daytime local detail (`cam3.z`), 3x3 unsharp (`cam5.y`), and RCAS (`cam5.w`) balanced at
///   1.27 / 0.36 / 0.74 at midday & overcast (and eased to 1.14 / 0.20 / 0.56 alongside a -0.16 EV
///   exposure ease on clear golden-hour low sun `sun_alt ~ 12..26 deg` so grazing sunlit grass
///   stays silky without midtone overshoot or sharpening crunch).
pub fn photo_tonemap_terms(u: &mut CineUniform, sun_alt_deg: f64, overcast: f64) {
    let day = if sun_alt_deg.is_nan() { 1.0 } else { eo_look::math::smoothstep(-1.0, 5.0, sun_alt_deg) };
    if day <= 0.0 {
        return;
    }
    u.grade[3] = day as f32;
    let room = u.cam3[1] as f64;
    u.cam3[1] = (room + (3.85f64.max(room) - room) * day) as f32;
    let hc = u.cam0[1] as f64;
    u.cam0[1] = (hc + (0.78f64.max(hc) - hc) * day) as f32;
    let sroom = u.cam3[0] as f64;
    u.cam3[0] = (sroom + (4.40f64.max(sroom) - sroom) * day) as f32;
    let sc = u.cam0[0] as f64;
    u.cam0[0] = (sc + (0.88f64.max(sc) - sc) * day) as f32;
    u.cam5[0] *= (1.0 - 0.85 * day) as f32;
    let hexp = u.cam4[0] as f64;
    u.cam4[0] = (hexp + (1.38f64.max(hexp) - hexp) * day) as f32;
    let top = u.cam4[1] as f64;
    u.cam4[1] = (top + (3.55f64.min(top) - top) * day) as f32;
    let ov_raw = overcast.clamp(0.0, 1.0);
    let ov = eo_look::math::smoothstep(0.35, 0.90, ov_raw) * day;
    let clear = 1.0 - eo_look::math::smoothstep(0.25, 0.75, ov_raw);
    let golden = if sun_alt_deg.is_nan() {
        0.0
    } else {
        eo_look::math::smoothstep(3.0, 12.0, sun_alt_deg)
            * (1.0 - eo_look::math::smoothstep(26.0, 40.0, sun_alt_deg))
            * clear
            * day
    };
    u.cam1[2] += (0.58 * ov - 0.16 * golden) as f32;
    let lift = u.cam0[2] as f64;
    u.cam0[2] = (lift + (2.86f64.max(lift) - lift) * ov) as f32;
    if u.cam5[2] > 0.0 {
        let sat = u.cam5[2] as f64;
        u.cam5[2] = (sat + (0.88f64.max(sat) - sat) * day) as f32;
    }
    let detail_t = 1.27 - 0.13 * golden;
    let detail = u.cam3[2] as f64;
    if detail > detail_t {
        u.cam3[2] = (detail + (detail_t - detail) * day) as f32;
    }
    let unsharp_t = 0.36 - 0.16 * golden;
    let unsharp = u.cam5[1] as f64;
    if unsharp > unsharp_t {
        u.cam5[1] = (unsharp + (unsharp_t - unsharp) * day) as f32;
    }
    let rcas_t = 0.74 - 0.18 * golden;
    let rcas = u.cam5[3] as f64;
    if rcas > rcas_t {
        u.cam5[3] = (rcas + (rcas_t - rcas) * day) as f32;
    }
}

/// (`--photo-tonemap`) CPU reference of `look_cine_camera.wgsl` `cam_photo_tone_log`:
/// strictly monotonic C-infinity log-EV response pivoted about middle grey (0 EV) with
/// `+0.08 EV` balanced daylight key, rich shadow-to-mid contrast (`1.62`) easing into a
/// non-crushing velvety `0.48` toe below `-3.05 EV`, and clean `1.03` shoulder above `0.0 EV`.
pub fn photo_agx_tone_log(u: f64) -> f64 {
    let sp = |x: f64| x.max(0.0) + (-x.abs()).exp().ln_1p();
    let ue = u + 0.08;
    let k_toe = (1.62 - 0.48) * 0.46 * sp(3.05 / 0.46);
    let k_hi0 = (1.62 - 1.03) * 0.85 * sp(0.0);
    let z = 0.48 * ue + (1.62 - 0.48) * 0.46 * sp((ue + 3.05) / 0.46) - k_toe;
    z - (1.62 - 1.03) * 0.85 * sp(ue / 0.85) + k_hi0
}

/// (`--photo-tonemap`) CPU reference of `look_cine_camera.wgsl` `cam_photo_agx`:
/// Rec. 709 CIE xy chromaticity inset + primary rotation -> per-channel `photo_agx_tone_log`
/// & 6th-order AgX log-sigmoid -> restrained outset -> neutral-preserving Oklab print-emulsion
/// calibration (cerulean sky + earthy shadow/overcast green chroma restraint) -> soft Rec. 709
/// gamut mapping (`gamut`). Exposed scene linear -> display linear.
pub fn photo_agx_display(x: [f64; 3]) -> [f64; 3] {
    // Column-major matrices matching `look_cine_camera.wgsl` `cam_photo_agx`.
    const M_IN: [[f64; 3]; 3] = [
        [0.891679603, 0.053841243, 0.039286645],
        [0.058220129, 0.837361637, 0.068521677],
        [0.050100268, 0.108797121, 0.892191678],
    ];
    const M_OUT: [[f64; 3]; 3] = [
        [1.161590292, -0.043420590, -0.043420590],
        [-0.074695395, 1.130315487, -0.074695395],
        [-0.086894897, -0.086894897, 1.118115985],
    ];
    let mul = |m: &[[f64; 3]; 3], v: [f64; 3]| [0, 1, 2].map(|i| m[0][i] * v[0] + m[1][i] * v[1] + m[2][i] * v[2]);
    let g = 0.18f64.log2();
    let [lo_ev, hi_ev] = CAM_AGX_EV;
    let v = mul(&M_IN, x.map(|c| c.max(0.0))).map(|c| {
        let u = (g + photo_agx_tone_log(c.max(1e-10).log2() - g)).clamp(lo_ev, hi_ev);
        let t = (u - lo_ev) / (hi_ev - lo_ev);
        let (t2, t4) = (t * t, t * t * t * t);
        (15.5 * t4 * t2 - 40.14 * t4 * t + 31.96 * t4 - 6.868 * t2 * t + 0.4298 * t2 + 0.1191 * t - 0.00232).clamp(0.0, 1.0)
    });
    let l = luma(v);
    let v = v.map(|c| (l + (c - l) * 1.07).clamp(0.0, 1.0).powf(2.2));
    let mut out = mul(&M_OUT, v).map(|c| c.clamp(0.0, 1.0));
    let lab = oklab(out);
    let chroma = lab[1].hypot(lab[2]);
    if chroma > 1e-5 {
        let (ua, ub) = (lab[1] / chroma, lab[2] / chroma);
        let d_sky = (ua * -0.20791169 + ub * -0.97814760).clamp(-1.0, 1.0).acos();
        let w_sky = (1.0 - eo_look::math::smoothstep(0.0, 0.76794487, d_sky)) * eo_look::math::smoothstep(0.35, 0.62, lab[0]);
        let d_grn = (ua * -0.71933980 + ub * 0.69465837).clamp(-1.0, 1.0).acos();
        let w_grn = (1.0 - eo_look::math::smoothstep(0.0, 0.73303829, d_grn))
            * eo_look::math::smoothstep(0.06, 0.20, lab[0])
            * (1.0 - eo_look::math::smoothstep(0.68, 0.86, lab[0]));
        let dtheta = -0.10471976 * w_sky;
        let grn_c = 0.65 + (0.87 - 0.65) * eo_look::math::smoothstep(0.32, 0.56, lab[0]);
        let shd_c = 0.90 + (1.0 - 0.90) * eo_look::math::smoothstep(0.16, 0.40, lab[0]);
        let c_scale = (1.0 + 0.18 * w_sky * eo_look::math::smoothstep(0.48, 0.76, lab[0])) * (1.0 + (grn_c - 1.0) * w_grn) * shd_c;
        let (cs, sn) = (dtheta.cos(), dtheta.sin());
        let a2 = (lab[1] * cs - lab[2] * sn) * c_scale;
        let b2 = (lab[1] * sn + lab[2] * cs) * c_scale;
        out = oklab_inv([lab[0], a2, b2]);
    }
    gamut(out)
}

/// (`--lens-flare`) the most point sources the meter keeps a frame.
pub const CAM_FLARE_SOURCES: u32 = 64;
/// (`--lens-flare`) a cell's brightest 4 x 4 block counts as a source over this
/// mean exposed luminance (raised so wet metal hydrants and sign poles do not
/// trigger artificial 6-ray diffraction starbursts, only true point lamps).
pub const CAM_FLARE_DETECT: f64 = 7.5;
/// (`--lens-flare`) a source's brightest pixel stands at least this many times
/// over the mean of a ring `CAM_FLARE_RING_PX` round it (a point or a lamp's globe,
/// not an area of light such as a lit window), or `CAM_FLARE_ORB` times that over a
/// ring twice as wide (a near lamp's globe in its own glow, wider than the first
/// ring: the brightest lamp in the frame was missed and the small far ones drew).
pub const CAM_FLARE_POINT: f64 = 2.5;
pub const CAM_FLARE_RING_PX: f64 = 18.0;
pub const CAM_FLARE_ORB: f64 = 2.0;
/// (`--lens-flare`) the part of each pixel's exposed luminance over this floor
/// counts toward the source's flux; past `CAM_FLARE_FLUX_CAP` it grows only
/// logarithmically (the sun's disc).
pub const CAM_FLARE_FLUX_FLOOR: f64 = 1.0;
pub const CAM_FLARE_FLUX_CAP: f64 = 400.0;
/// (`--lens-flare`) the spikes: x their intensity at the core per unit of flux,
/// y the falloff's power, z its scale r0 (px of a 1080-line frame), w the
/// intensity (exposed) they are drawn down to.
/// The falloff's power is a straight edge's diffraction (intensity ~ 1/r^2 along the
/// spike), so a spike is visible out to a length that grows as the square root of
/// its source's flux: a brighter lamp's spikes are longer, a dim one's short or none.
pub const CAM_FLARE_SPIKE: [f64; 4] = [0.0022, 2.0, 2.4, 0.003];
/// (`--lens-flare`) the drawn length's cap and floor (px of a 1080-line frame): no
/// spike crosses a third of the frame; a source whose spikes would be shorter than
/// the floor draws none (a faint far light keeps its round bloom).
pub const CAM_FLARE_SPIKE_MAX_PX: f64 = 90.0;
pub const CAM_FLARE_SPIKE_MIN_PX: f64 = 12.0;
/// (`--lens-flare`) a spike's width (px of a 1080-line frame) at its core and its
/// growth along it (px per px): it fans out softly and its energy along a unit of
/// length is kept.
pub const CAM_FLARE_WIDTH: [f64; 2] = [1.0, 0.012];
/// (`--lens-flare`) each colour's spike length against green's (its wavelength's).
pub const CAM_FLARE_DISPERSION: [f64; 3] = [1.12, 1.0, 0.86];
/// (`--lens-flare`) the spikes' turn from the frame's horizontal (degrees).
pub const CAM_FLARE_ANGLE_DEG: f64 = 15.0;
/// (`--lens-flare`) the sun's ghosts' gain over the model's (a coated prime's ghosts
/// are faint: at 2.2 a stray hexagon read as a smear on the frame).
pub const CAM_FLARE_GHOST_GAIN: f64 = 0.8;
/// (`--white-balance`) the degree of adaptation along the colour temperature's
/// axis (log2 of blue over red) when the frame's light is warm and when it is
/// cool, at night and by day (`day_share` blends them): a camera's automatic
/// balance that keeps most of a golden hour's warmth (as a camera's "keep warm
/// atmosphere" does) and takes half the sky's blue out of a shaded street by day,
/// and at twilight and night leaves most of the light's colour (the blue hour
/// stays blue) while taking a quarter of a sodium street's orange out.
pub const CAM_WB_DEGREE: [[f64; 2]; 2] = [[0.25, 0.20], [0.15, 0.50]];
/// (`--white-balance`, `--wb-high-sun`) the degree a warm light takes by day under a
/// high sun: a camera's daylight balance renders sunlit grey neutral at midday (the
/// matched CC0 photograph of Mission and 3rd Streets, 1 August 2011, 12:06: sunlit
/// asphalt blue/red 0.93-1.00 in display-linear), where `CAM_WB_DEGREE`'s day 0.15
/// left the sun's 5200 K beam's asphalt at 0.64 on Folsom Street at noon (play mode,
/// with the measured aerosol). The whole cast: 0.6 gave 0.75, 0.8 0.79, 1.0 0.86
/// (0.93 a little further down the street). The warmth a golden hour keeps is a low sun's.
pub const CAM_WB_HIGH_SUN_DEGREE: f64 = 1.0;
/// (`--wb-high-sun`) the sun's altitudes (degrees) between which the warm degree moves
/// from `CAM_WB_DEGREE`'s day value to `CAM_WB_HIGH_SUN_DEGREE` (smoothstep): under 30
/// degrees the afternoon's and the golden hour's warmth is kept as before.
pub const CAM_WB_HIGH_SUN_DEG: [f64; 2] = [30.0, 50.0];
/// (`--white-balance`) the degree along the green-magenta axis (green over red and blue).
pub const CAM_WB_TINT_DEGREE: f64 = 0.35;

/// (`--white-balance`) the day's degree for a warm light at the sun's altitude:
/// `CAM_WB_DEGREE`'s day value, moved to `CAM_WB_HIGH_SUN_DEGREE` over
/// `CAM_WB_HIGH_SUN_DEG` with `high_sun` (`--wb-high-sun`; off: the day value).
pub fn wb_warm_degree(sun_alt_deg: f64, high_sun: bool) -> f64 {
    let day = CAM_WB_DEGREE[1][0];
    if !high_sun || sun_alt_deg.is_nan() {
        return day;
    }
    let t = eo_look::math::smoothstep(CAM_WB_HIGH_SUN_DEG[0], CAM_WB_HIGH_SUN_DEG[1], sun_alt_deg);
    day + (CAM_WB_HIGH_SUN_DEGREE - day) * t
}
/// (`--white-balance`) the largest correction a channel takes (log2), on each axis.
pub const CAM_WB_LIMIT: [f64; 2] = [0.45, 0.10];
/// (`--white-balance`) a block counts toward the estimate within these EV of
/// middle grey (after the meter: not the noise floor, not a lamp or the sun's
/// glint) and under the chroma (max - min over max) range's top (a red car or a
/// lawn is not the light's colour).
pub const CAM_WB_EV: [f64; 2] = [-4.5, 2.5];
pub const CAM_WB_CHROMA: [f64; 2] = [0.30, 0.65];
/// (`--white-balance`) the camera's grade (display space, after the curve): the
/// hour's keys' curves (contrast, pivot) with these balances and saturation in
/// place of the hour's tints: a faint cool shadow and warm highlight (a print's;
/// the highlights' balance never raises a channel, so the grade brings back no
/// plateau at 1), no extra saturation (the display transform's).
pub const CAM_SHOW_BALANCE: [[f64; 3]; 2] = [[0.985, 1.0, 1.02], [1.0, 0.985, 0.96]];
pub const CAM_SHOW_SAT: [f64; 2] = [0.97, 1.03];
/// (`--white-balance`) the hour's colour as the camera's white-balance preset,
/// in the scene before the curve (so a warm golden highlight rolls through the
/// display transform's soft gamut edge to white instead of being pushed past it
/// by a display-space tint): the hour's overall cast raised to this power (three
/// quarters of the hour's tint, in log), at unit luminance (`wb_preset`); and the
/// hour's saturation (the mean of its shadows' and highlights') as the camera's
/// colour rendering, about each colour's luminance in the scene (`wb_preset_sat`).
pub const CAM_SHOW_KEEP: f64 = 0.75;

/// (`--lens-halation`) the halo's growth with the weather: the weather's lamp
/// haze over clear air's (1: clear) per `CAM_HAL_HAZE` and the rain's rate (the
/// front glass's water: 1 - exp(-rate / `CAM_HAL_RAIN_MMH`)) add up to `h`;
/// the veil's share grows by `CAM_HAL_GAIN[0]` x h and the halation's by `[1]` x h.
pub const CAM_HAL_HAZE: f64 = 0.5;
pub const CAM_HAL_RAIN_MMH: f64 = 3.0;
pub const CAM_HAL_GAIN: [f64; 2] = [0.22, 0.45];
/// (`--lens-halation`) the bloom's cap on a source's energy (`CAM_BLOOM_CAP`)
/// rises by this x h: a lamp's light spreads cleanly in mist/rain without blowing out into a fog ball.
pub const CAM_HAL_CAP: f64 = 0.8;

/// The day's share over the sun's altitude (0 night, 1 day; -9 .. +2 deg).
pub fn day_share(sun_alt_deg: f64) -> f64 {
    let a = if sun_alt_deg.is_nan() { 90.0 } else { sun_alt_deg };
    let t = ((a + 9.0) / 11.0).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// (`--camera-tone`) the meter and the local exposure by the hour: the model's
/// (`camera_params`), the highlights' room a little lower by day
/// (`CAM_TONE_HIGHLIGHT_ROOM_EV`), the grain by `CAM_TONE_GRAIN`.
pub fn tone_params(sun_alt_deg: f64) -> CameraParams {
    let day = day_share(sun_alt_deg);
    let mix = |n: f64, d: f64| n + (d - n) * day;
    let base = camera_params(sun_alt_deg);
    CameraParams { highlight_room_ev: mix(base.highlight_room_ev, CAM_TONE_HIGHLIGHT_ROOM_EV).min(base.highlight_room_ev), grain: mix(CAM_TONE_GRAIN[0], CAM_TONE_GRAIN[1]), ..base }
}

/// (`--camera-tone`) the hour's keys under the camera's tone (`CAM_GRADE_KEYS`):
/// the model's, but by day the shadows' cool balance is neutral (the shade's
/// colour is the scene's, toward neutral by `CAM_TONE_SHADE_SAT`).
pub const CAM_TONE_GRADE_KEYS: [grade::GradeKey; grade::KEY_COUNT] = [
    CAM_GRADE_KEYS[0],
    CAM_GRADE_KEYS[1],
    CAM_GRADE_KEYS[2],
    CAM_GRADE_KEYS[3],
    grade::GradeKey { name: "cam-tone-day", shadow_balance: [1.0, 1.0, 1.0], ..CAM_GRADE_KEYS[4] },
    CAM_GRADE_KEYS[5],
];
/// (`--camera-tone` with `--grade-retune`) `CAM_TONE_GRADE_KEYS` over the retuned keys
/// (`CAM_GRADE_KEYS_RETUNE`): the day's shadows neutral, as without the switch.
pub const CAM_TONE_GRADE_KEYS_RETUNE: [grade::GradeKey; grade::KEY_COUNT] = [
    CAM_GRADE_KEYS_RETUNE[0],
    CAM_GRADE_KEYS_RETUNE[1],
    CAM_GRADE_KEYS_RETUNE[2],
    CAM_GRADE_KEYS_RETUNE[3],
    grade::GradeKey { name: "cam-tone-day-retune", shadow_balance: [1.0, 1.0, 1.0], ..CAM_GRADE_KEYS_RETUNE[4] },
    CAM_GRADE_KEYS_RETUNE[5],
];
/// The camera's keys in use: `CAM_GRADE_KEYS` (`CAM_TONE_GRADE_KEYS` with `tone`,
/// `--camera-tone`), or with `retune` (`--grade-retune`) their retuned sets.
pub fn cam_grade_keys(tone: bool, retune: bool) -> &'static [grade::GradeKey; grade::KEY_COUNT] {
    match (tone, retune) {
        (false, false) => &CAM_GRADE_KEYS,
        (true, false) => &CAM_TONE_GRADE_KEYS,
        (false, true) => &CAM_GRADE_KEYS_RETUNE,
        (true, true) => &CAM_TONE_GRADE_KEYS_RETUNE,
    }
}
/// (`--white-balance`) a camera key with the camera's grade (`CAM_SHOW_*`) in
/// place of the hour's tints (they move into the white balance: `wb_preset`).
pub fn show_key(k: &grade::GradeKey) -> grade::GradeKey {
    grade::GradeKey { shadow_balance: CAM_SHOW_BALANCE[0], highlight_balance: CAM_SHOW_BALANCE[1], sat_shadow: CAM_SHOW_SAT[0], sat_highlight: CAM_SHOW_SAT[1], gain: [1.0; 3], ..*k }
}

/// (`--camera-hue`) a camera key with no saturation of its own (its balances and
/// curve kept): under the hue-preserving curve a colour's chroma is the scene's.
pub fn hue_key(k: &grade::GradeKey) -> grade::GradeKey {
    grade::GradeKey { sat_shadow: 1.0, sat_highlight: 1.0, ..*k }
}

/// CPU reference of look_cine_camera.wgsl `cam_agx` (the per-channel filmic
/// curve; `lo` the toe's deep-shadow slope, `CAM_TOE[0]`, or the print's by the
/// hour): the AgX inset, the camera's response about grey (`tone_log_at`) in
/// log2, the range `CAM_AGX_EV`, the sigmoid's sixth-order fit,
/// `CAM_SATURATION` on the encoded values, the 2.2 power and the outset. Scene
/// value (grey 0.18) -> display linear.
pub fn agx_per_channel(x: [f64; 3], lo: f64) -> [f64; 3] {
    // (column-major, as the shader's constructors)
    const M_IN: [[f64; 3]; 3] = [
        [0.842479062253094, 0.0423282422610123, 0.0423756549057051],
        [0.0784335999999992, 0.878468636469772, 0.0784336],
        [0.0792237451477643, 0.0791661274605434, 0.879142973793104],
    ];
    const M_OUT: [[f64; 3]; 3] = [
        [1.19687900512017, -0.0528968517574562, -0.0529716355144438],
        [-0.0980208811401368, 1.15190312990417, -0.0980434501171241],
        [-0.0990297440797205, -0.0989611768448433, 1.15107367264116],
    ];
    let mul = |m: &[[f64; 3]; 3], v: [f64; 3]| [0, 1, 2].map(|i| m[0][i] * v[0] + m[1][i] * v[1] + m[2][i] * v[2]);
    let g = 0.18f64.log2();
    let [lo_ev, hi_ev] = CAM_AGX_EV;
    let v = mul(&M_IN, x.map(|c| c.max(0.0))).map(|c| {
        let u = (g + tone_log_at(c.max(1e-10).log2() - g, lo)).clamp(lo_ev, hi_ev);
        let v = (u - lo_ev) / (hi_ev - lo_ev);
        let (v2, v4) = (v * v, v * v * v * v);
        (15.5 * v4 * v2 - 40.14 * v4 * v + 31.96 * v4 - 6.868 * v2 * v + 0.4298 * v2 + 0.1191 * v - 0.00232).clamp(0.0, 1.0)
    });
    let l = luma(v);
    let v = v.map(|c| (l + (c - l) * CAM_SATURATION).clamp(0.0, 1.0).powf(2.2));
    mul(&M_OUT, v).map(|c| c.clamp(0.0, 1.0))
}

/// Rec. 709 luminance of a linear colour.
fn luma(c: [f64; 3]) -> f64 {
    0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]
}

/// Linear sRGB -> Oklab (L, a, b; Ottosson 2020).
pub fn oklab(c: [f64; 3]) -> [f64; 3] {
    let [r, g, b] = c.map(|v| v.max(0.0));
    let l = (0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b).cbrt();
    let m = (0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b).cbrt();
    let s = (0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b).cbrt();
    [
        0.2104542553 * l + 0.7936177850 * m - 0.0040720468 * s,
        1.9779984951 * l - 2.4285922050 * m + 0.4505937099 * s,
        0.0259040371 * l + 0.7827717662 * m - 0.8086757660 * s,
    ]
}

/// Oklab -> linear sRGB (`oklab`'s inverse).
pub fn oklab_inv(c: [f64; 3]) -> [f64; 3] {
    let [ll, a, b] = c;
    let l = (ll + 0.3963377774 * a + 0.2158037573 * b).powi(3);
    let m = (ll - 0.1055613458 * a - 0.0638541728 * b).powi(3);
    let s = (ll - 0.0894841775 * a - 1.2914855480 * b).powi(3);
    [
        4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s,
        -1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s,
        -0.0041960863 * l - 0.7034186147 * m + 1.7076147010 * s,
    ]
}

/// (`--camera-hue`) CPU reference of look_cine_camera.wgsl `cam_hue_tone`: the
/// per-channel curve on a grey of the colour's luminance (so a grey lands where
/// `agx_per_channel` puts it), the colour scaled by the display over the scene
/// luminance (its chromaticity kept), over `CAM_HUE_EV[0]` its Oklab chroma
/// faded to none at `CAM_HUE_EV[1]` (hue kept), then the display gamut's soft
/// edge (`gamut`): never a channel clipped alone.
pub fn hue_tone(x: [f64; 3], lo: f64) -> [f64; 3] {
    let x = x.map(|v| v.max(0.0));
    let y = luma(x);
    if !(y > 1e-10) {
        return [0.0; 3];
    }
    let yd = luma(agx_per_channel([y; 3], lo));
    let mut d = x.map(|v| v * yd / y);
    let ev = (y / 0.18).log2();
    if ev > CAM_HUE_EV[0] {
        let t = ((ev - CAM_HUE_EV[0]) / (CAM_HUE_EV[1] - CAM_HUE_EV[0])).clamp(0.0, 1.0);
        let k = 1.0 - t * t * (3.0 - 2.0 * t);
        let lab = oklab(d);
        d = oklab_inv([lab[0], lab[1] * k, lab[2] * k]);
    }
    gamut(d)
}

/// (`--white-balance`) the camera's white-balance preset for the hour (the keys'
/// weights `w`, `grade::key_weights`): each key's overall cast (the geometric
/// mean of its shadow and highlight balances, x its gain), the weighted
/// geometric mean raised to `CAM_SHOW_KEEP`, at unit luminance (a warm golden
/// hour, a cool blue hour, near neutral by day and at night).
/// (`--white-balance`) the hour's saturation as the camera's colour rendering
/// (the keys' mean of their shadows' and highlights' saturation, weighted by `w`).
pub fn wb_preset_sat(w: &[f64; grade::KEY_COUNT]) -> f64 {
    wb_preset_sat_with(&CAM_GRADE_KEYS, w)
}

/// `wb_preset_sat` over the camera's keys `keys` (`cam_grade_keys`: `--grade-retune`'s or the model's).
pub fn wb_preset_sat_with(keys: &[grade::GradeKey; grade::KEY_COUNT], w: &[f64; grade::KEY_COUNT]) -> f64 {
    let (mut s, mut ws) = (0.0, 0.0);
    for (k, wi) in keys.iter().zip(w.iter()) {
        s += wi * 0.5 * (k.sat_shadow + k.sat_highlight);
        ws += wi;
    }
    if ws > 0.0 { s / ws } else { 1.0 }
}

pub fn wb_preset(w: &[f64; grade::KEY_COUNT]) -> [f64; 3] {
    wb_preset_with(&CAM_GRADE_KEYS, w)
}

/// `wb_preset` over the camera's keys `keys` (`cam_grade_keys`: `--grade-retune`'s or the model's).
pub fn wb_preset_with(keys: &[grade::GradeKey; grade::KEY_COUNT], w: &[f64; grade::KEY_COUNT]) -> [f64; 3] {
    let mut l = [0.0; 3];
    let mut ws = 0.0;
    for (k, wi) in keys.iter().zip(w.iter()) {
        if *wi > 0.0 {
            for c in 0..3 {
                l[c] += wi * ((k.shadow_balance[c] * k.highlight_balance[c]).max(1e-6).sqrt() * k.gain[c]).max(1e-6).ln();
            }
            ws += wi;
        }
    }
    if ws <= 0.0 {
        return [1.0; 3];
    }
    let g = l.map(|v| (v / ws * CAM_SHOW_KEEP).exp());
    let y = 0.2126 * g[0] + 0.7152 * g[1] + 0.0722 * g[2];
    g.map(|v| v / y)
}

/// (`--camera-tone`) eo-look's grade's colour (saturation, the balances, the
/// gain) on a display colour, open at the top: nothing is clamped at 1 (the
/// gamut's soft edge, `gamut`, takes it after the table), only at 0.
fn grade_colour_open(s: [f64; 3], k: &grade::GradeKey) -> [f64; 3] {
    use eo_look::math::{mix, smoothstep};
    let luma = |c: [f64; 3]| 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2];
    let norm = |g: [f64; 3]| {
        let l = luma(g).max(1e-6);
        g.map(|v| v / l)
    };
    let yl = luma(s);
    let sat = mix(k.sat_shadow, k.sat_highlight, smoothstep(0.05, 0.6, yl));
    let s = s.map(|v| yl + (v - yl) * sat);
    let ws = 1.0 - smoothstep(0.0, k.split, yl);
    let wh = smoothstep(k.split, 1.0, yl) * (1.0 - smoothstep(CAM_TONE_WARM_TOP[0], CAM_TONE_WARM_TOP[1], yl));
    let (sb, hb, gn) = (norm(k.shadow_balance), norm(k.highlight_balance), norm(k.gain));
    [0, 1, 2].map(|i| (s[i] * mix(1.0, sb[i], ws) * mix(1.0, hb[i], wh) * gn[i]).max(0.0))
}

/// (`--camera-tone`) the camera's grade open at the top (`cam_grade` with
/// `grade_colour_open`): the key's S-curve over the mid-tones, then its colour,
/// its highlights' warm balance kept off a blue sky; a warm highlight may pass 1.
pub fn cam_grade_open(s: [f64; 3], k: &grade::GradeKey) -> [f64; 3] {
    use eo_look::math::{mix, smoothstep};
    let s = s.map(|v| v.clamp(0.0, 1.0));
    let y = 0.2126 * s[0] + 0.7152 * s[1] + 0.0722 * s[2];
    let yc = mix(y, s_curve(y, k.pivot, k.contrast), smoothstep(k.pivot - 0.2, k.pivot + 0.1, y));
    let s = if yc <= y {
        let g = if y > 1e-9 { yc / y } else { 1.0 };
        s.map(|v| v * g)
    } else {
        let g = if y < 1.0 - 1e-9 { (1.0 - yc) / (1.0 - y) } else { 1.0 };
        s.map(|v| 1.0 - (1.0 - v) * g)
    };
    let g = grade_colour_open(s, k);
    let w = sky_share(s);
    if w <= 0.0 {
        return g;
    }
    let sky = grade_colour_open(s, &grade::GradeKey { highlight_balance: [1.0, 1.0, 1.0], ..*k });
    [0, 1, 2].map(|i| mix(g[i], sky[i], w))
}

/// (`--camera-tone`) a key's open table (`cam_grade_open`), as `grade::bake_lut` lays one out.
pub fn cam_bake_lut_open(k: &grade::GradeKey) -> Vec<[f32; 3]> {
    let n = grade::LUT_SIZE;
    let step = 1.0 / (n - 1) as f64;
    let mut out = Vec::with_capacity(n * n * n);
    for b in 0..n {
        for g in 0..n {
            for r in 0..n {
                out.push(cam_grade_open([r as f64 * step, g as f64 * step, b as f64 * step], k).map(|v| v as f32));
            }
        }
    }
    out
}

/// (`--camera-tone`) the gamut's rational knee: `x` over `knee` brought under 1,
/// reaching it at `lim`.
pub fn gamut_knee(x: f64, knee: f64, lim: f64) -> f64 {
    if x <= knee {
        return x;
    }
    let s = (1.0 - knee) * (lim - knee) / ((lim - knee) - (1.0 - knee));
    knee + (x - knee) / (1.0 + (x - knee) / s)
}

/// (`--camera-tone`) the display gamut's soft edge (CPU reference of
/// look_cine_camera.wgsl `cam_gamut`; display linear in and out): a colour whose
/// brightest channel passes the knee (`CAM_TONE_GAMUT`) is brought under it by
/// darkening (its share of the excess x the colour's saturation: a grey is never
/// darkened) and then desaturating toward its luminance; a colour inside is left
/// alone; a luminance over 1 is white.
pub fn gamut(c: [f64; 3]) -> [f64; 3] {
    let [knee, lim, dark] = CAM_TONE_GAMUT;
    let luma = |c: [f64; 3]| 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2];
    let c = c.map(|v| v.max(0.0));
    let mx = c[0].max(c[1]).max(c[2]);
    if mx <= knee {
        return c;
    }
    let mn = c[0].min(c[1]).min(c[2]);
    let t = gamut_knee(mx, knee, lim);
    let c = c.map(|v| v * (t / mx).powf(dark * (mx - mn) / mx));
    let l = luma(c);
    let mx = c[0].max(c[1]).max(c[2]);
    if l >= t {
        return [l.min(1.0); 3];
    }
    let k = if mx > l + 1e-12 { ((t - l) / (mx - l)).min(1.0) } else { 1.0 };
    c.map(|v| (l + (v - l) * k).clamp(0.0, 1.0))
}
// ---------------------------------------------------------------------------
// (`--cine-camera`) the camera model's constants.

/// The meter's state buffer (cine_camera.wgsl `CamState`).
pub const CAM_STATE_BYTES: u64 = 96;
/// The histogram's bins over `CAM_HIST_EV` (log2 of the luminance exposed by
/// the hour's exposure: middle grey is log2 0.18 = -2.47).
pub const CAM_HIST_BINS: u32 = 128;
pub const CAM_HIST_EV: [f64; 2] = [-16.0, 10.0];
/// The bilateral grid: a cell is `CAM_CELL_PX` pixels square (8 x 8 threads of
/// 4 x 4 pixel blocks: one workgroup a column), `CAM_GRID_Z` slices over `CAM_GRID_EV`
/// (0.81 EV a slice).
pub const CAM_CELL_PX: u32 = 32;
pub const CAM_GRID_Z: u32 = 32;
pub const CAM_GRID_EV: [f64; 2] = [-16.0, 10.0];
/// The grid's own (edge-aware) base against the 5 x 5 cell blur of the whole
/// column: the blend keeps large shapes smooth without halos at strong edges.
pub const CAM_BILATERAL_SHARE: f64 = 0.65;
/// How fast the meter's correction converges (1/s, exponential), after a cut snaps it.
pub const CAM_ADAPT_RATE: f64 = 3.0;
/// The optical fall-off: this share of cos^4 of the field angle (a 26 deg half
/// field down, 16:9: the corners about 0.7 EV under the centre, a cine prime's
/// natural fall-off near wide open; the full cos^4 law would be 2 EV).
pub const CAM_VIGNETTE: f64 = 0.5;
/// Film grain: the standard deviation in display values at its peak (the
/// shadows and low mid-tones, display 0.12 .. 0.35), a little over a pixel
/// across (the photo finish's `ph_grain`: neighbours correlate as a demosaiced
/// sensor's do), none over display 0.65 (a clear sky stays a clean gradient); at
/// night and by day (a camera pushed to a higher ISO shows more), `camera_params`
/// blends them.
pub const CAM_GRAIN: [f64; 2] = [0.0065, 0.0042];
/// The lens's lateral colour: red against blue at the frame's corner (px of a
/// 1080-line frame), growing as the square of the radius (faint, at the edges only).
pub const CAM_LATERAL_CA: f64 = 0.35;
/// The shares of the frame at each end of its range the local exposure fits
/// into the display's room: the dark end of the meter's weight (the street, not
/// the sky's corners), the bright end of the whole frame unweighted (a sky gap
/// counts where it is, even at the top of the frame); the darkest and brightest
/// few percent may sit outside it (a doorway's black, a glint).
pub const CAM_RANGE_SHARE: [f64; 2] = [0.03, 0.99];
/// The share of the whole frame under its brightest sources: at night the
/// local exposure may expand the highlights (up to `highlight_expand`) until
/// this point sits at `top_ev` (a lamp's core burns to white instead of a
/// dim cream; the street under it keeps its level).
pub const CAM_TOP_SHARE: f64 = 0.999;
/// The camera's response under the sigmoid, in log2 about middle grey: the
/// contrast `CAM_CONTRAST` from the mid-tones down to about 3 EV under grey,
/// easing to `CAM_TOE[0]` in the deep shadows (centre `CAM_TOE[1]` EV, width
/// `CAM_TOE[2]` EV): a cine camera's long toe (a scene 4 EV under grey shows at
/// sRGB 17, 5 EV under at 10, 6 EV under at 6) instead of a crush at 4.5 EV
/// under, while the mid-shadows keep their depth (2 and 3 EV under at 54 and 30,
/// as before): night streets and canyon shade keep their texture, not a lift.
pub const CAM_TOE: [f64; 3] = [0.45, -3.1, 0.5];
/// How hard the detail's gain rolls off (EV): detail this far from its base
/// gets half the gain's lift, so an edge's step is not doubled.
pub const CAM_DETAIL_SPAN: f64 = 1.5;
/// The depth of field: a lens on a full-frame sensor (`CAM_SENSOR_MM` high; the
/// frame's vertical field gives the focal length: 24.6 mm at the cards' 52 deg)
/// at `CAM_F_NUMBER` (night, day), focused by the meter on the frame's middle
/// (the mean dioptre of its centre: the focus that blurs the subject least),
/// pulled at `CAM_FOCUS_RATE`; the blur circle (Gaussian lens: (f^2 / N) |1/S -
/// 1/D| on the sensor) gathered over `CAM_DOF_TAPS` taps where it is over 0.6 px,
/// at most `CAM_DOF_MAX_PX` across (px of a 1080-line frame). At f/4 a street
/// 3 m off with the focus far away blurs by about 2.5 px; past 10 m nothing does.
pub const CAM_SENSOR_MM: f64 = 24.0;
pub const CAM_F_NUMBER: [f64; 2] = [5.6, 8.0];
pub const CAM_FOCUS_RATE: f64 = 4.0;
pub const CAM_DOF_TAPS: u32 = 16;
pub const CAM_DOF_MAX_PX: f64 = 2.5;

/// The sun's glare (starburst and ghosts) at full strength, exposed units.
pub const CAM_FLARE_GAIN: f64 = 0.65;
/// The sun's veiling glare (the lens's scatter round the source: a core and a
/// compact 1/r^2 skirt), exposed units at its core with the sun fully visible.
pub const CAM_GLARE_VEIL: f64 = 0.75;
/// The sun's measured energy (mean exposed luminance over its disc) where its
/// glare starts and where it is full: log2.
pub const CAM_FLARE_EV: [f64; 2] = [2.5, 6.0];

/// The bloom: a tight optical PSF so normal sunlit walls and clouds stay sharp
/// while genuinely bright light sources glow cleanly without milky blur halos.
pub const CAM_BLOOM_VEIL: f64 = 0.0018;
pub const CAM_BLOOM_MIST: f64 = 0.022;
pub const CAM_BLOOM_MIST_EV: [f64; 2] = [0.8, 3.0];
pub const CAM_BLOOM_CAP: f64 = 24.0;
/// The levels' weights (half resolution to 1/128), summing to 1 and weighted toward
/// cinema-lens inner-to-mid octaves so sunlit glass mullions, water glints, and backlit
/// foliage bloom with a silky photographic halo rather than razor-digital edges (`--cinematic-shaders`).
pub const CAM_BLOOM_WEIGHTS: [f64; crate::sky::CAM_BLOOM_LEVELS] = [0.32, 0.24, 0.17, 0.12, 0.075, 0.045, 0.03];
/// Baseline tight inner-octave bloom weights restored when `--no-cinematic-shaders` is active.
pub const CAM_BLOOM_WEIGHTS_LEGACY: [f64; crate::sky::CAM_BLOOM_LEVELS] = [0.42, 0.27, 0.15, 0.08, 0.04, 0.025, 0.015];

/// Tight coated-prime optical PSF bloom weights (`--photoreal`): keeps sunlit edges and adjacent
/// dark glass/arches crisp with zero milky wide-octave veil while luminous sources keep a clean core.
pub const CAM_BLOOM_WEIGHTS_PHOTOREAL: [f64; crate::sky::CAM_BLOOM_LEVELS] = [0.46, 0.27, 0.14, 0.07, 0.035, 0.017, 0.008];

/// The level weights for sky.rs (`--cine-camera`).
pub fn bloom_level_weights() -> [f32; crate::sky::CAM_BLOOM_LEVELS] {
    let f = crate::look::shader_features();
    let weights = if f.photoreal {
        CAM_BLOOM_WEIGHTS_PHOTOREAL
    } else if f.cinematic_shaders {
        CAM_BLOOM_WEIGHTS
    } else {
        CAM_BLOOM_WEIGHTS_LEGACY
    };
    let s: f64 = weights.iter().sum();
    weights.map(|v| (v / s) as f32)
}

/// The bloom's WGSL constants and its prefilter's switch (sky.rs composes it before sky_bloom.wgsl);
/// (`--lens-halation`, `SF_CAM_HALATION`) the weather's halo, compiled in with its bit;
/// (`--anamorphic-lens`, `SF_CAM_ANAMORPHIC`) energy-conserving cylindrical horizontal bloom tent;
/// (`--bloom-karis`, `SF_BLOOM_KARIS`) Karis partial luminance-weighted prefilter average.
pub fn bloom_wgsl(camera: bool) -> String {
    let sf = crate::look::shader_features();
    let karis = sf.bloom_karis;
    let anamorphic = camera && sf.camera_bits & CAM_BIT_ANAMORPHIC != 0;
    format!(
        "\n// generated by cine_post.rs bloom_wgsl (`--cine-camera`, `--bloom-karis`, `--anamorphic-lens`)\nconst SF_CAMERA: bool = {camera};\nconst SF_BLOOM_KARIS: bool = {karis};\nconst SF_CAM_ANAMORPHIC: bool = {anamorphic};\n{}",
        bloom_part_wgsl(camera),
    )
}

/// Shared camera-bloom constants and `cam_bloom_part` helper without `SF_CAMERA`/`SF_BLOOM_KARIS`
/// declarations (composed after `look_common_source()` in `look_cine_camera.wgsl`).
fn bloom_part_wgsl(camera: bool) -> String {
    let f = |v: f64| format!("{:?}", v as f32);
    let halation = camera && crate::look::shader_features().camera_bits & CAM_BIT_HALATION != 0;
    format!(
        "const CAM_BLOOM_VEIL: f32 = {};\nconst CAM_BLOOM_MIST: f32 = {};\nconst CAM_BLOOM_MIST_EV: vec2<f32> = vec2<f32>({}, {});\nconst CAM_BLOOM_CAP: f32 = {};\nconst SF_CAM_HALATION: bool = {halation};\nconst CAM_HAL_HAZE: f32 = {};\nconst CAM_HAL_RAIN_MMH: f32 = {};\nconst CAM_HAL_GAIN: vec2<f32> = vec2<f32>({}, {});\nconst CAM_HAL_CAP: f32 = {};\n{}",
        f(CAM_BLOOM_VEIL),
        f(CAM_BLOOM_MIST),
        f(CAM_BLOOM_MIST_EV[0]),
        f(CAM_BLOOM_MIST_EV[1]),
        f(CAM_BLOOM_CAP),
        f(CAM_HAL_HAZE),
        f(CAM_HAL_RAIN_MMH),
        f(CAM_HAL_GAIN[0]),
        f(CAM_HAL_GAIN[1]),
        f(CAM_HAL_CAP),
        CAM_BLOOM_PART_WGSL,
    )
}

/// The share of a pixel (scene values `c`, the hour's exposure `e`) the lens
/// spreads, in scene values: the bloom's prefilter takes it from every tap and
/// the post pass takes it off the pixel, so the bloom moves light, it adds none.
/// (`--lens-halation`) the weather's water grows the veil's and the halation's
/// shares (`cam_halation`): the weather's lamp haze over clear air's (droplets in
/// the air scatter a source's light forward into a halo round it) and the rain's
/// rate (water on the front glass); both shaders read the same `skyu`.
const CAM_BLOOM_PART_WGSL: &str = "
fn cam_halation() -> f32 {
    if (!SF_CAM_HALATION) {
        return 0.0;
    }
    let haze = clamp((skyu.bloom_w2.w - 1.0) / CAM_HAL_HAZE, 0.0, 2.0);
    let rain = 1.0 - exp(-max(skyu.wet.z, 0.0) / CAM_HAL_RAIN_MMH);
    return select(haze, 0.0, haze != haze) + select(rain, 0.0, rain != rain);
}

fn cam_bloom_part(c: vec3<f32>, e: f32) -> vec3<f32> {
    let x = max(c, vec3<f32>(0.0)) * e;
    let l = dot(x, vec3<f32>(0.2126, 0.7152, 0.0722));
    if (!(l > 1e-12) || !(e > 0.0)) {
        return vec3<f32>(0.0);
    }
    var cap = CAM_BLOOM_CAP;
    var h = 0.0;
    if (SF_CAM_HALATION) {
        h = cam_halation();
        cap = CAM_BLOOM_CAP * (1.0 + CAM_HAL_CAP * h);
    }
    let lc = select(l, cap * (1.0 + log(l / cap)), l > cap);
    let mist = smoothstep(CAM_BLOOM_MIST_EV.x, CAM_BLOOM_MIST_EV.y, log2(lc));
    var share = CAM_BLOOM_VEIL + CAM_BLOOM_MIST * mist;
    if (SF_CAM_HALATION) {
        share = CAM_BLOOM_VEIL * (1.0 + CAM_HAL_GAIN.x * h) + CAM_BLOOM_MIST * (1.0 + CAM_HAL_GAIN.y * h) * mist;
    }
    return x * (lc / l) * share / e;
}

// (`--room-exposure`) In a room the lens spreads a source no brighter than the camera records it
// (`CAM_ROOM_BLOOM_WHITE` of the curve's input, near white on the print): a window 4000 times a
// dark room threw a white veil over its frame and wall. `e_street` the bloom's exposure out of
// doors (its gain held to 16), `e_room` the room's own, `room` the eye's share in it.
const CAM_ROOM_BLOOM_WHITE: f32 = 8.0;

fn cam_bloom_part_room(c: vec3<f32>, e_street: f32, e_room: f32, room: f32) -> vec3<f32> {
    let street = cam_bloom_part(c, e_street);
    if (!(room > 0.0) || !(e_room > 0.0)) {
        return street;
    }
    let l = dot(max(c, vec3<f32>(0.0)) * e_room, vec3<f32>(0.2126, 0.7152, 0.0722));
    let held = c * min(1.0, CAM_ROOM_BLOOM_WHITE / max(l, 1e-6));
    return mix(street, cam_bloom_part(held, e_room), clamp(room, 0.0, 1.0));
}
";

/// The meter and the local exposure by the hour (`camera_params`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CameraParams {
    /// The local exposure's strongest compression about middle grey: below it,
    /// above it (1: none). It compresses only as far as the frame's range needs.
    pub shadow_contrast: f64,
    pub highlight_contrast: f64,
    /// The display's room below and above middle grey (EV, after the meter):
    /// the frame's darkest and brightest few percent (`CAM_RANGE_SHARE`) are
    /// brought inside it by the local exposure, which does nothing to a frame
    /// that fits (the curve holds about -4 .. +4 EV: 7 and 244 of 255).
    pub shadow_room_ev: f64,
    pub highlight_room_ev: f64,
    /// The detail's gain against the grid's edge-aware base (1: none).
    pub detail: f64,
    /// The meter's window: the shares of the metered weight it averages between.
    pub window: [f64; 2],
    /// Where the window's log-average lands, EV against middle grey.
    pub compensation_ev: f64,
    /// The meter's largest correction of the hour's exposure, up and down (EV).
    pub max_lift_ev: f64,
    pub max_cut_ev: f64,
    /// The highlights' knee (EV over middle grey): the local exposure compresses
    /// or expands only what lies above it (by day a sunlit wall keeps its level
    /// while a sky gap comes down).
    pub knee_ev: f64,
    /// The local exposure's largest expansion of the highlights (1: none) and
    /// where it places the frame's brightest sources (`CAM_TOP_SHARE`), EV over grey.
    pub highlight_expand: f64,
    pub top_ev: f64,
    /// The grain's standard deviation at its peak (display values).
    pub grain: f64,
    /// The lens's f-number (the depth of field: wider open at night).
    pub f_number: f64,
}

/// By day (and through the golden hour) the meter averages the middle of the
/// frame's tones and may lift a shaded street by 1.3 EV over the hour's
/// exposure (the camera's long toe holds the rest) but never darkens a sunlit
/// frame under it; the local exposure fits a deep shade into the display's room
/// and brings a bright sky gap down above a knee 1.6 EV over grey (a sunlit wall
/// keeps its level) and raises the detail by
/// a fifth; at night it meters the lit part (the upper tones), keeps a darker
/// key and most of the shadows' depth (a lamp's pool against the unlit gap; the
/// camera's long toe holds the gap's texture), and expands the highlights by
/// up to half again until the frame's brightest sources sit 4 EV over grey (a
/// pushed night stock: the lamps burn, the street keeps its level), with more
/// grain. Blended over the sun at -9 .. +2 deg (the blue hour, the sun 4-8 deg
/// down, takes about a quarter of the day's; its exposure stays nearer the night's).
pub fn camera_params(sun_alt_deg: f64) -> CameraParams {
    let day = day_share(sun_alt_deg);
    let mix = |n: f64, d: f64| n + (d - n) * day;
    CameraParams {
        shadow_contrast: mix(0.88, 0.70),
        highlight_contrast: mix(0.75, 0.55),
        shadow_room_ev: mix(5.0, 3.5),
        highlight_room_ev: mix(3.5, 2.8),
        detail: mix(1.12, 1.22),
        window: [mix(0.75, 0.35), mix(0.99, 0.90)],
        // (the blue hour keeps nearer the night's darker key: the sky's glow over a dim street)
        compensation_ev: -1.4 + 0.9 * day * day,
        max_lift_ev: mix(0.75, 1.3),
        // by day the hour's exposure is a sunlit scene's (the meter rescues a shaded
        // street); a sunlit aerial or plaza is not pulled down (a golden aerial keeps its glow).
        max_cut_ev: mix(2.0, 0.0),
        knee_ev: mix(0.0, 1.6),
        highlight_expand: mix(1.5, 1.0),
        top_ev: 4.0,
        grain: mix(CAM_GRAIN[0], CAM_GRAIN[1]),
        f_number: mix(CAM_F_NUMBER[0], CAM_F_NUMBER[1]),
    }
}

/// The grade's keyframes under the camera model (`GRADE_KEYS` order, so
/// `grade::key_weights` blends them; `cam_grade` applies them): the curve's
/// flatter mid-tones take more contrast over the pivot; by day a sky-cool shade
/// against a slightly warm sun (daylight balanced for the sun and the sky
/// together, as a camera's daylight preset: the shade the sky lights reads cool
/// but near neutral, not navy), the golden hour a warm key against cool
/// shadows, the blue hour a cool ambient with warm lights, the night coloured
/// blacks. The balances stay within about 12 % a channel; the shadows' within 7
/// % by day (the long toe shows them).
pub const CAM_GRADE_KEYS: [grade::GradeKey; grade::KEY_COUNT] = [
    grade::GradeKey { name: "cam-night", contrast: 1.20, pivot: 0.30, sat_shadow: 0.90, sat_highlight: 1.25, shadow_balance: [0.93, 0.99, 1.10], highlight_balance: [1.06, 1.0, 0.92], split: 0.30, gain: [1.0, 1.0, 1.0] },
    grade::GradeKey { name: "cam-blue-hour", contrast: 1.16, pivot: 0.38, sat_shadow: 1.04, sat_highlight: 1.18, shadow_balance: [0.92, 0.98, 1.11], highlight_balance: [1.07, 1.0, 0.91], split: 0.36, gain: [0.97, 1.0, 1.05] },
    grade::GradeKey { name: "cam-golden-am", contrast: 1.14, pivot: 0.42, sat_shadow: 1.0, sat_highlight: 1.15, shadow_balance: [0.95, 0.985, 1.06], highlight_balance: [1.08, 1.0, 0.90], split: 0.38, gain: [1.01, 1.0, 0.97] },
    grade::GradeKey { name: "cam-golden-pm", contrast: 1.16, pivot: 0.42, sat_shadow: 1.0, sat_highlight: 1.20, shadow_balance: [0.95, 0.98, 1.065], highlight_balance: [1.12, 1.0, 0.84], split: 0.36, gain: [1.03, 1.0, 0.94] },
    grade::GradeKey { name: "cam-day", contrast: 1.12, pivot: 0.45, sat_shadow: 1.0, sat_highlight: 1.12, shadow_balance: [0.97, 0.995, 1.045], highlight_balance: [1.05, 1.0, 0.93], split: 0.40, gain: [1.015, 1.0, 0.975] },
    grade::GradeKey { name: "cam-overcast", contrast: 1.10, pivot: 0.45, sat_shadow: 0.97, sat_highlight: 1.04, shadow_balance: [0.97, 1.0, 1.035], highlight_balance: [1.02, 1.0, 0.98], split: 0.40, gain: [0.995, 1.0, 1.005] },
];

/// (`--grade-retune`, under review) `CAM_GRADE_KEYS` with the golden hours and the day
/// retuned (eo-look `RETUNE_GRADE_KEYS`' companions under the camera model): a little
/// less contrast at the golden hours (am 1.13, pm 1.15), less highlight saturation
/// (am 1.12, pm 1.15, day 1.10) and a milder warm/cool split and gain (the golden hours'
/// and the day's cast nearer neutral). The night, blue-hour and overcast keys are the
/// model's. Without the switch the camera's keys are `CAM_GRADE_KEYS`, as before.
pub const CAM_GRADE_KEYS_RETUNE: [grade::GradeKey; grade::KEY_COUNT] = [
    CAM_GRADE_KEYS[0],
    CAM_GRADE_KEYS[1],
    grade::GradeKey { name: "cam-golden-am-retune", contrast: 1.13, pivot: 0.42, sat_shadow: 1.0, sat_highlight: 1.12, shadow_balance: [0.955, 0.99, 1.055], highlight_balance: [1.06, 1.002, 0.915], split: 0.38, gain: [1.008, 1.0, 0.982] },
    grade::GradeKey { name: "cam-golden-pm-retune", contrast: 1.15, pivot: 0.42, sat_shadow: 1.0, sat_highlight: 1.15, shadow_balance: [0.96, 0.99, 1.05], highlight_balance: [1.085, 1.002, 0.885], split: 0.36, gain: [1.015, 1.0, 0.97] },
    grade::GradeKey { name: "cam-day-retune", contrast: 1.12, pivot: 0.45, sat_shadow: 1.0, sat_highlight: 1.10, shadow_balance: [0.97, 0.995, 1.045], highlight_balance: [1.028, 1.0, 0.962], split: 0.40, gain: [1.006, 1.0, 0.988] },
    CAM_GRADE_KEYS[5],
];

/// (`--photoreal`) camera grade keyframes: readable night mid-shadows (no black crush or blue push),
/// balanced golden-hour split keeping shaded granite neutral, punchier clear-day separation, and
/// high-contrast overcast wet-street response (`contrast: 1.32, pivot: 0.56`) anchoring wet darks
/// while pushing coastal overcast skies cleanly to luminous white.
pub const CAM_GRADE_KEYS_PHOTOREAL: [grade::GradeKey; grade::KEY_COUNT] = [
    grade::GradeKey { name: "cam-photo-night", contrast: 1.14, pivot: 0.24, sat_shadow: 0.96, sat_highlight: 1.20, shadow_balance: [0.98, 0.998, 1.025], highlight_balance: [1.05, 1.0, 0.93], split: 0.30, gain: [1.01, 1.0, 0.985] },
    grade::GradeKey { name: "cam-photo-blue-hour", contrast: 1.16, pivot: 0.38, sat_shadow: 1.02, sat_highlight: 1.16, shadow_balance: [0.95, 0.99, 1.07], highlight_balance: [1.06, 1.0, 0.92], split: 0.36, gain: [0.98, 1.0, 1.03] },
    grade::GradeKey { name: "cam-photo-golden-am", contrast: 1.16, pivot: 0.44, sat_shadow: 1.0, sat_highlight: 1.10, shadow_balance: [0.98, 0.996, 1.025], highlight_balance: [1.045, 1.002, 0.94], split: 0.38, gain: [1.004, 1.0, 0.992] },
    grade::GradeKey { name: "cam-photo-golden-pm", contrast: 1.18, pivot: 0.44, sat_shadow: 1.0, sat_highlight: 1.12, shadow_balance: [0.985, 0.996, 1.02], highlight_balance: [1.055, 1.002, 0.925], split: 0.36, gain: [1.006, 1.0, 0.988] },
    grade::GradeKey { name: "cam-photo-day", contrast: 1.18, pivot: 0.46, sat_shadow: 1.0, sat_highlight: 1.10, shadow_balance: [1.0, 1.0, 1.0], highlight_balance: [1.015, 1.0, 0.982], split: 0.40, gain: [1.002, 1.0, 0.996] },
    grade::GradeKey { name: "cam-photo-overcast", contrast: 1.50, pivot: 0.60, sat_shadow: 0.98, sat_highlight: 1.04, shadow_balance: [1.0, 1.0, 1.0], highlight_balance: [1.0, 1.0, 1.0], split: 0.42, gain: [1.0, 1.0, 1.0] },
];

/// (`--photoreal` with `--white-balance`) neutral-shadow print balance for camera LUT keys:
/// subtle +2% warm cyan-counterbalance on clear daytime shadows (`card1` neutral shadow fidelity)
/// and strictly neutral `[1.0; 3]` shadows at night/overcast.
pub fn photoreal_show_key(k: &grade::GradeKey) -> grade::GradeKey {
    let sb = if k.name.contains("day") { [1.022, 0.996, 0.982] } else { [1.0, 1.0, 1.0] };
    let hb = [1.0, 0.996, 0.990];
    grade::GradeKey { shadow_balance: sb, highlight_balance: hb, sat_shadow: 1.0, sat_highlight: 1.0, gain: [1.0; 3], ..*k }
}

/// (`--photoreal`) S-curve blend weight: spares deep night shadows (`pivot < 0.35`, `y < 0.12`)
/// to prevent black crush while shaping overcast (`pivot > 0.50`, `0.015..0.20`) and clear-day
/// lower midtones smoothly with strict `f(0) = 0`.
fn photoreal_s_weight(y: f64, pivot: f64) -> f64 {
    use eo_look::math::smoothstep;
    if pivot < 0.35 {
        smoothstep(0.12, pivot + 0.10, y)
    } else if pivot > 0.50 {
        smoothstep(0.015, 0.20, y)
    } else {
        smoothstep(0.06, pivot + 0.08, y)
    }
}

/// (`--photoreal`) camera grade preserving strict `f(0) = 0` and hour-appropriate shadow protection.
pub fn cam_grade_photoreal(s: [f64; 3], k: &grade::GradeKey) -> [f64; 3] {
    use eo_look::math::mix;
    let s = s.map(|v| v.clamp(0.0, 1.0));
    let y = 0.2126 * s[0] + 0.7152 * s[1] + 0.0722 * s[2];
    let yc = mix(y, s_curve(y, k.pivot, k.contrast), photoreal_s_weight(y, k.pivot));
    let s = if yc <= y {
        let g = if y > 1e-9 { yc / y } else { 1.0 };
        s.map(|v| v * g)
    } else {
        let g = if y < 1.0 - 1e-9 { (1.0 - yc) / (1.0 - y) } else { 1.0 };
        s.map(|v| 1.0 - (1.0 - v) * g)
    };
    let flat = grade::GradeKey { contrast: 1.0, ..*k };
    let g = grade::grade(s, &flat);
    let w = sky_share(s);
    if w <= 0.0 {
        return g;
    }
    let sky = grade::grade(s, &grade::GradeKey { highlight_balance: [1.0, 1.0, 1.0], ..flat });
    [0, 1, 2].map(|i| mix(g[i], sky[i], w))
}

/// (`--photoreal` with `--camera-tone`) open-top photographic camera grade.
pub fn cam_grade_open_photoreal(s: [f64; 3], k: &grade::GradeKey) -> [f64; 3] {
    use eo_look::math::mix;
    let s = s.map(|v| v.clamp(0.0, 1.0));
    let y = 0.2126 * s[0] + 0.7152 * s[1] + 0.0722 * s[2];
    let yc = mix(y, s_curve(y, k.pivot, k.contrast), photoreal_s_weight(y, k.pivot));
    let s = if yc <= y {
        let g = if y > 1e-9 { yc / y } else { 1.0 };
        s.map(|v| v * g)
    } else {
        let g = if y < 1.0 - 1e-9 { (1.0 - yc) / (1.0 - y) } else { 1.0 };
        s.map(|v| 1.0 - (1.0 - v) * g)
    };
    let g = grade_colour_open(s, k);
    let w = sky_share(s);
    if w <= 0.0 {
        return g;
    }
    let sky = grade_colour_open(s, &grade::GradeKey { highlight_balance: [1.0, 1.0, 1.0], ..*k });
    [0, 1, 2].map(|i| mix(g[i], sky[i], w))
}

pub fn cam_bake_lut_photoreal(k: &grade::GradeKey) -> Vec<[f32; 3]> {
    let n = grade::LUT_SIZE;
    let step = 1.0 / (n - 1) as f64;
    let mut out = Vec::with_capacity(n * n * n);
    for b in 0..n {
        for g in 0..n {
            for r in 0..n {
                out.push(cam_grade_photoreal([r as f64 * step, g as f64 * step, b as f64 * step], k).map(|v| v as f32));
            }
        }
    }
    out
}

pub fn cam_bake_lut_open_photoreal(k: &grade::GradeKey) -> Vec<[f32; 3]> {
    let n = grade::LUT_SIZE;
    let step = 1.0 / (n - 1) as f64;
    let mut out = Vec::with_capacity(n * n * n);
    for b in 0..n {
        for g in 0..n {
            for r in 0..n {
                out.push(cam_grade_open_photoreal([r as f64 * step, g as f64 * step, b as f64 * step], k).map(|v| v as f32));
            }
        }
    }
    out
}

/// The grade's S-curve on a luma (0..1), eo-look's: power curves either side of the pivot.
fn s_curve(y: f64, pivot: f64, k: f64) -> f64 {
    let y = y.clamp(0.0, 1.0);
    if y < pivot { pivot * (y / pivot).powf(k) } else { 1.0 - (1.0 - pivot) * ((1.0 - y) / (1.0 - pivot)).powf(k) }
}

/// How much of a display colour is a blue sky's (its blue over its red and
/// green, in the brighter half): the share `cam_grade` keeps the highlights'
/// warm balance off.
pub fn sky_share(s: [f64; 3]) -> f64 {
    use eo_look::math::smoothstep;
    let y = 0.2126 * s[0] + 0.7152 * s[1] + 0.0722 * s[2];
    smoothstep(0.01, 0.07, s[2] - 0.5 * (s[0] + s[1])) * smoothstep(0.2, 0.45, y)
}

/// The camera's grade on a display colour (sRGB-encoded, 0..1): a key's S-curve
/// only from just under its pivot up (eased in over the 0.3 below it: the camera's
/// own toe stays; the key's power curve under the pivot crushed a night street's
/// shadows to black), then eo-look's grade for the key's colour (saturation,
/// the balances, the gain), its highlights' warm balance kept off a blue sky (a
/// colourist's secondary: the warm key on the lit surfaces, the sky's own blue
/// protected instead of bleached to cream).
pub fn cam_grade(s: [f64; 3], k: &grade::GradeKey) -> [f64; 3] {
    use eo_look::math::{mix, smoothstep};
    let s = s.map(|v| v.clamp(0.0, 1.0));
    let y = 0.2126 * s[0] + 0.7152 * s[1] + 0.0722 * s[2];
    let yc = mix(y, s_curve(y, k.pivot, k.contrast), smoothstep(k.pivot - 0.2, k.pivot + 0.1, y));
    // as eo-look's grade: darker by a gain (black stays black), lighter by a gain on the way to white.
    let s = if yc <= y {
        let g = if y > 1e-9 { yc / y } else { 1.0 };
        s.map(|v| v * g)
    } else {
        let g = if y < 1.0 - 1e-9 { (1.0 - yc) / (1.0 - y) } else { 1.0 };
        s.map(|v| 1.0 - (1.0 - v) * g)
    };
    let flat = grade::GradeKey { contrast: 1.0, ..*k };
    let g = grade::grade(s, &flat);
    let w = sky_share(s);
    if w <= 0.0 {
        return g;
    }
    let sky = grade::grade(s, &grade::GradeKey { highlight_balance: [1.0, 1.0, 1.0], ..flat });
    [0, 1, 2].map(|i| mix(g[i], sky[i], w))
}

/// A camera key's table (`cam_grade`), as `grade::bake_lut` lays one out.
pub fn cam_bake_lut(k: &grade::GradeKey) -> Vec<[f32; 3]> {
    let n = grade::LUT_SIZE;
    let step = 1.0 / (n - 1) as f64;
    let mut out = Vec::with_capacity(n * n * n);
    for b in 0..n {
        for g in 0..n {
            for r in 0..n {
                out.push(cam_grade([r as f64 * step, g as f64 * step, b as f64 * step], k).map(|v| v as f32));
            }
        }
    }
    out
}

/// The filmic curve's constants: an AgX-style log sigmoid (Sobotka's formulation
/// and its inset and outset matrices, as published with Blender's AgX view; the
/// sixth-order fit of its sigmoid) over -10 .. +6.5 EV about middle grey.
pub const CAM_AGX_EV: [f64; 2] = [-12.47393, 4.026069];
/// The sharpen's strength in stops under RCAS's limit (0: the strongest, a
/// lobe of 3/16; 0.5: 0.13), on the range-compressed luminance after the
/// temporal resolve.
pub const CAM_SHARPEN_STOPS: f64 = 0.5;
/// The sharpen is off where the neighbourhood's range is under the first share
/// of its brightest and full over the second: a flat gradient (a clear sky, a
/// painted wall) is left smooth instead of having its noise raised.
pub const CAM_SHARPEN_GATE: [f64; 2] = [0.012, 0.05];
/// The scene's contrast about middle grey before the sigmoid (log over log):
/// the sigmoid alone is a flat film (about 0.8-1.1 at grey); 1.25 puts -3 EV at
/// sRGB 31, grey at 127, +2 EV at 201 and white near +5 EV.
pub const CAM_CONTRAST: f64 = 1.25;

/// The toe's constant: its curve passes through middle grey (`cam_tone_log`).
pub fn toe_offset() -> f64 {
    let sp = |x: f64| x.max(0.0) + (-x.abs()).exp().ln_1p();
    let [lo, u0, w] = CAM_TOE;
    (CAM_CONTRAST - lo) * w * sp(-u0 / w)
}

/// The camera's response in log2 about middle grey (`CAM_TOE`; CPU reference of
/// look_cine_camera.wgsl `cam_tone_log`).
pub fn tone_log(u: f64) -> f64 {
    tone_log_at(u, CAM_TOE[0])
}

/// (`--camera-print`) the toe's constant for a deep-shadow slope `lo` (`toe_offset`'s).
pub fn toe_offset_at(lo: f64) -> f64 {
    let sp = |x: f64| x.max(0.0) + (-x.abs()).exp().ln_1p();
    let [_, u0, w] = CAM_TOE;
    (CAM_CONTRAST - lo) * w * sp(-u0 / w)
}

/// The camera's response with the deep shadows' slope `lo` (`tone_log` at `CAM_TOE[0]`).
pub fn tone_log_at(u: f64, lo: f64) -> f64 {
    let sp = |x: f64| x.max(0.0) + (-x.abs()).exp().ln_1p();
    let [_, u0, w] = CAM_TOE;
    lo * u + (CAM_CONTRAST - lo) * w * sp((u - u0) / w) - toe_offset_at(lo)
}

/// (`--camera-print`) the toe's slope by day (the print's black; the night keeps the
/// cine camera's long toe, `CAM_TOE[0]`) and the detail's gain by day (the model's 1.22).
pub const CAM_PRINT_TOE_DAY: f64 = 0.85;
pub const CAM_PRINT_DETAIL_DAY: f64 = 1.35;

/// (`--camera-print`) a camera key under the print: the golden hours' shadow balance
/// neutral (the camera balanced for daylight, as the day's key under `--camera-tone`:
/// the shade shows the scene's own light, its sky blue and its warm bounce, instead of a
/// cool push over the whole shaded street); every other term the key's.
pub fn print_key(k: &grade::GradeKey) -> grade::GradeKey {
    if k.name.contains("golden") { grade::GradeKey { shadow_balance: [1.0; 3], ..*k } } else { *k }
}

/// (`--camera-print`) the toe's slope at the sun's altitude.
pub fn print_toe(sun_alt_deg: f64) -> f64 {
    CAM_TOE[0] + (CAM_PRINT_TOE_DAY - CAM_TOE[0]) * day_share(sun_alt_deg)
}
/// The look's saturation on the curve's encoded values (the sigmoid's inset
/// desaturates the mid-tones; a print stock's dyes give them back: sunlit
/// paint, foliage and brick read as colours, not tints).
pub const CAM_SATURATION: f64 = 1.18;

/// eo-look's curve as WGSL constants (`CN_*`) and `--anamorphic-lens` post guard (`SF_ANAMORPHIC_POST`).
pub fn wgsl() -> String {
    let c = grade::curve_params();
    let f = |v: f64| format!("{:?}", v as f32);
    let anam_post = crate::look::shader_features().camera_bits & CAM_BIT_ANAMORPHIC != 0;
    format!(
        "\n// generated by cine_post.rs wgsl (eo-look cinematic::grade)\nconst CN_X0: f32 = {};\nconst CN_Y0: f32 = {};\nconst CN_SLOPE: f32 = {};\nconst CN_TOE_POWER: f32 = {};\nconst CN_X1: f32 = {};\nconst CN_Y1: f32 = {};\nconst CN_RATE: f32 = {};\nconst CN_WHITE_X: f32 = {};\nconst CN_WHITEN_EV0: f32 = {};\nconst CN_WHITEN_EV1: f32 = {};\nconst CN_MAX_X: f32 = {:.1};\nconst SF_ANAMORPHIC_POST: bool = {anam_post};\n",
        f(c.x0),
        f(c.y0),
        f(c.slope),
        f(c.toe_power),
        f(c.x1),
        f(c.y1),
        f(c.rate),
        f(grade::CINE_WHITE_X),
        f(grade::CINE_WHITEN_EV[0]),
        f(grade::CINE_WHITEN_EV[1]),
        grade::CINE_MAX_X,
    )
}

/// The pass's uniform struct (look_cine.wgsl and cine_camera.wgsl).
pub const CINE_STRUCT_WGSL: &str = "
struct Cine {
    // x the bloom's share of the bright part (eo-look `CINE_BLOOM_SHARE`); yzw unused
    bloom: vec4<f32>,
    // x the display vignette, y the table's scale, z its offset (a texel centre); w (`--photo-tonemap`)
    // the daytime photographic AgX blend weight (0..1; 0 at night and blue hour)
    grade: vec4<f32>,
    // (`--cine-camera`) x local contrast in the shadows, y in the highlights, z the meter's largest lift (EV), w on
    cam0: vec4<f32>,
    // x, y the meter's window, z the compensation (EV), w the meter's largest cut (EV)
    cam1: vec4<f32>,
    // x grain, y the sun glare's gain, z debug bars, w lateral colour (px at the corner)
    cam2: vec4<f32>,
    // x, y the display's room below and above middle grey (EV), z the detail's gain, w the highlights' knee (EV)
    cam3: vec4<f32>,
    // x the highlights' largest expansion, y the brightest sources' place (EV), z the sun's veil, w the f-number
    cam4: vec4<f32>,
    // x (`--camera-tone`) the veiling glare's floor (a share of the metered mean); y (`--camera-sharpen`)
    // the unsharp mask's amount; z (`--camera-tone`) the shade's chroma kept; w (`--camera-sharpen`) the
    // sharpen's strength
    cam5: vec4<f32>,
    // (`--white-balance`) the adaptation's degree: x a warm light's temperature, y a cool one's, z the tint; w the
    // temperature's largest correction (log2)
    cam6: vec4<f32>,
    // (`--white-balance`) xyz the hour's white-balance preset, w the hour's saturation in the scene (0: none)
    cam7: vec4<f32>,
    // (`--camera-print`) x the toe's slope in the deep shadows, y its curve's constant;
    // z (`--sunlit-meter`) day share; w (`--shade-balance`) day share
    cam8: vec4<f32>,
    // (`--auto-exposure-v2`) x tunnel-bore awareness (0..1), y auto-exposure v2 on (1/0)
    cam9: vec4<f32>,
    // (`--room-exposure`) x the eye's share in a room, y an exposure held by hand, z the dusk's
    // largest under-correction, w the eye looking in at a door
    cam10: vec4<f32>,
    // (`--room-exposure`) x the doorway meter's most (EV), y the doorway's shadow lift, z the window hold
    cam11: vec4<f32>,
    // (`--room-local-exposure`) x the strength in a room, y the share out of doors
    cam12: vec4<f32>,
    // (`--water-line`) x the seconds since the eye left the water (0: dry)
    cam13: vec4<f32>,
};

// (`--cine-camera`) the meter's state (cine_camera.wgsl `cam_adapt` writes it, the post pass reads it).
struct CamState {
    // log2 of the exposure in use (the hour's x the meter's), smoothed
    ev: f32,
    // the meter's gain over the hour's exposure (the post's multiplier)
    gain: f32,
    // the metered log-average (log2, exposed by the hour's exposure)
    mean: f32,
    // the visible sun's mean exposed luminance over its disc (0: hidden or off the frame)
    sun_e: f32,
    // 1 once a frame has been metered
    init: f32,
    // the local exposure's compression in the shadows and the highlights (1: none), smoothed
    k_shadow: f32,
    k_high: f32,
    // the frame's range (EV about middle grey after the meter): its dark end (the bright end is
    // not kept; `EO_CAM_DEBUG` draws this one)
    lo: f32,
    // the lens's focus (dioptres: 1 / metres, 0 at infinity), pulled toward the centre's
    // subject (the mean dioptre of the frame's middle: the focus that blurs it least)
    focus: f32,
    // 1 once the frame has carried its distances (the resolve's alpha) and the focus is set
    focus_ok: f32,
    // (`--sunlit-meter`) the EV the sunlit hold took off the meter's correction (smoothed as
    // the exposure is): the local exposure gives it back to the shade
    held: f32,
    // (`--shade-balance`) the shade's correction along the colour temperature's axis (log2 a
    // channel: red up, blue down), smoothed as the exposure is
    shade_k: f32,
    // (`--white-balance`) the balance's gains on the scene's red, green and blue (smoothed),
    // and 1 once an estimate has set them
    wb_r: f32,
    wb_g: f32,
    wb_b: f32,
    wb_ok: f32,
    // Smoothed daylight hold excluding any extra stop-down from an opening.
    outdoor_held: f32,
    // (`--adapt-glare`) exposure-invariant dark-adaptation baseline, peak baseline, transient
    // burst envelope (0..1), organic shimmer phase (rad), and global tunnel-exit veil (0..1).
    glare_adapt_ev: f32,
    glare_peak_ev: f32,
    glare_burst: f32,
    glare_phase: f32,
    glare_veil: f32,
    // the eye's share in a room at the last frame, and the seconds left of a doorway's crossing
    room_prev: f32,
    crossing: f32,
};
";

/// (`--cine-camera`) the camera model's WGSL constants.
pub fn camera_wgsl() -> String {
    let f = |v: f64| format!("{:?}", v as f32);
    let night = format!(
        "const CAM_NIGHT_EXPOSURE: f32 = {};\nconst CAM_CALIBRATED_NIGHT: bool = {};\nconst CAM_NIGHT_ADAPTATION: bool = {};\n",
        f(crate::natural_sky::night_exposure() as f64),
        crate::natural_sky::calibrated_night(),
        crate::natural_sky::night_adaptation(),
    );
    // (`--room-exposure`) the room's curve: a soft film shoulder (four stops over the walls
    // is near white, nothing clips) with a mild toe, fitted to the offline reference of a room.
    let room = format!(
        "const CAM_CD_PER_UNIT: f32 = {};\nfn cam_room_curve(x: f32, toe: f32) -> f32 {{\n    let q = pow(max(x, 0.0), 1.45);\n    let c = q / (1.0 + q);\n    return c * pow(c / (c + 0.039), toe);\n}}\n",
        f(crate::scene_light::SceneLight::cd_per_unit())
    );
    night + &room + &format!(
        "\n// generated by cine_post.rs camera_wgsl (`--cine-camera`)\nconst CAM_HIST_BINS: u32 = {}u;\nconst CAM_HIST_LO: f32 = {};\nconst CAM_HIST_HI: f32 = {};\nconst CAM_CELL_PX: u32 = {}u;\nconst CAM_GRID_Z: u32 = {}u;\nconst CAM_GRID_LO: f32 = {};\nconst CAM_GRID_HI: f32 = {};\nconst CAM_BILATERAL_SHARE: f32 = {};\nconst CAM_ADAPT_RATE: f32 = {};\nconst CAM_ADAPT_RATE_FALL: f32 = {};\nconst CAM_ADAPT_RATE_RISE: f32 = {};\nconst CAM_ADAPT_DEADBAND_EV: f32 = {};\nconst CAM_VIGNETTE: f32 = {};\nconst CAM_FLARE_EV: vec2<f32> = vec2<f32>({}, {});\nconst CAM_AGX_LO: f32 = {};\nconst CAM_AGX_HI: f32 = {};\nconst CAM_CONTRAST: f32 = {};\nconst CAM_SATURATION: f32 = {};\nconst CAM_SHARPEN: f32 = {};\nconst CAM_SHARPEN_GATE: vec2<f32> = vec2<f32>({}, {});\nconst CAM_RANGE_SHARE: vec2<f32> = vec2<f32>({}, {});\nconst CAM_DETAIL_SPAN: f32 = {};\nconst CAM_TOP_SHARE: f32 = {};\nconst CAM_TOE: vec3<f32> = vec3<f32>({}, {}, {});\nconst CAM_TOE_K: f32 = {};\nconst CAM_SENSOR_MM: f32 = {};\nconst CAM_FOCUS_RATE: f32 = {};\nconst CAM_DOF_TAPS: i32 = {};\nconst CAM_DOF_MAX_PX: f32 = {};\n{}",
        CAM_HIST_BINS,
        f(CAM_HIST_EV[0]),
        f(CAM_HIST_EV[1]),
        CAM_CELL_PX,
        CAM_GRID_Z,
        f(CAM_GRID_EV[0]),
        f(CAM_GRID_EV[1]),
        f(CAM_BILATERAL_SHARE),
        f(CAM_ADAPT_RATE),
        f(CAM_ADAPT_RATE_FALL),
        f(CAM_ADAPT_RATE_RISE),
        f(CAM_ADAPT_DEADBAND_EV),
        f(CAM_VIGNETTE),
        f(CAM_FLARE_EV[0]),
        f(CAM_FLARE_EV[1]),
        f(CAM_AGX_EV[0]),
        f(CAM_AGX_EV[1]),
        f(CAM_CONTRAST),
        f(CAM_SATURATION),
        f(2f64.powf(-CAM_SHARPEN_STOPS)),
        f(CAM_SHARPEN_GATE[0]),
        f(CAM_SHARPEN_GATE[1]),
        f(CAM_RANGE_SHARE[0]),
        f(CAM_RANGE_SHARE[1]),
        f(CAM_DETAIL_SPAN),
        f(CAM_TOP_SHARE),
        f(CAM_TOE[0]),
        f(CAM_TOE[1]),
        f(CAM_TOE[2]),
        f(toe_offset()),
        f(CAM_SENSOR_MM),
        f(CAM_FOCUS_RATE),
        CAM_DOF_TAPS,
        f(CAM_DOF_MAX_PX),
        later_wgsl(),
    )
}

/// (camera track, round 2) the later features' switches (`SF_CAM_*`, from
/// `ShaderFeatures::camera_bits`) and constants, in the post pass and the meter.
fn later_wgsl() -> String {
    let f = |v: f64| format!("{:?}", v as f32);
    let bits = crate::look::shader_features().camera_bits;
    let mut o = format!(
        "// (camera track, round 2) the later features\nconst SF_CAM_TONE: bool = {};\nconst SF_CAM_WB: bool = {};\nconst SF_CAM_SHARPEN: bool = {};\nconst SF_CAM_FLARE: bool = {};\nconst SF_CAM_PRINT: bool = {};\nconst CAM_TONE_GAMUT: vec3<f32> = vec3<f32>({}, {}, {});\nconst CAM_WB_EV: vec2<f32> = vec2<f32>({}, {});\nconst CAM_WB_CHROMA: vec2<f32> = vec2<f32>({}, {});\nconst CAM_WB_TINT_LIMIT: f32 = {};\nconst CAM_SHARPEN_OVERSHOOT: f32 = {};\nconst CAM_TONE_SHADE_EV: vec2<f32> = vec2<f32>({}, {});\n",
        bits & CAM_BIT_TONE != 0,
        bits & CAM_BIT_WB != 0,
        bits & CAM_BIT_SHARPEN != 0,
        bits & CAM_BIT_FLARE != 0,
        bits & CAM_BIT_PRINT != 0,
        f(CAM_TONE_GAMUT[0]),
        f(CAM_TONE_GAMUT[1]),
        f(CAM_TONE_GAMUT[2]),
        f(CAM_WB_EV[0]),
        f(CAM_WB_EV[1]),
        f(CAM_WB_CHROMA[0]),
        f(CAM_WB_CHROMA[1]),
        f(CAM_WB_LIMIT[1]),
        f(CAM_SHARPEN_OVERSHOOT),
        f(CAM_TONE_SHADE_EV[0]),
        f(CAM_TONE_SHADE_EV[1]),
    );
    o += &format!("const SF_CAM_WB_LUMA: bool = {};\n", bits & CAM_BIT_WB_LUMA != 0);
    // (`--one-camera`, CA1) one metered camera with a plain response (one_camera.rs).
    o += &crate::one_camera::wgsl(crate::one_camera::enabled());
    // (`--sensor-noise`, with `--one-camera`) the sensor's noise in place of the grain (sensor_noise.rs).
    o += &crate::sensor_noise::wgsl(crate::sensor_noise::enabled());
    // (`--camera-colour`) the camera's colour rendering after the grade (camera_colour.rs).
    o += &crate::camera_colour::wgsl(crate::camera_colour::enabled());
    // (`--camera-curve`) one display tone curve on the lightness, after the colour (camera_curve.rs).
    o += &crate::camera_curve::wgsl(crate::camera_curve::enabled());
    o += &format!(
        "const SF_CAM_SHADE_BAL: bool = {};\nconst CAM_SHADE_BAL_EV: vec2<f32> = vec2<f32>({}, {});\nconst CAM_SHADE_BAL_PX_EV: vec2<f32> = vec2<f32>({}, {});\nconst CAM_SHADE_BAL_DEGREE: f32 = {};\nconst CAM_SHADE_BAL_LIMIT: f32 = {};\n",
        bits & CAM_BIT_SHADE_BAL != 0,
        f(CAM_SHADE_BAL_EV[0]),
        f(CAM_SHADE_BAL_EV[1]),
        f(CAM_SHADE_BAL_PX_EV[0]),
        f(CAM_SHADE_BAL_PX_EV[1]),
        f(CAM_SHADE_BAL_DEGREE),
        f(CAM_SHADE_BAL_LIMIT),
    );
    o += &format!(
        "const SF_CAM_SUNLIT: bool = {};\nconst CAM_SUNLIT_EV: vec2<f32> = vec2<f32>({}, {});\nconst CAM_SUNLIT_SHARE: vec2<f32> = vec2<f32>({}, {});\nconst CAM_SUNLIT_SHADE_EV: vec2<f32> = vec2<f32>({}, {});\n",
        bits & CAM_BIT_SUNLIT != 0,
        f(CAM_SUNLIT_EV[0]),
        f(CAM_SUNLIT_EV[1]),
        f(CAM_SUNLIT_SHARE[0]),
        f(CAM_SUNLIT_SHARE[1]),
        f(CAM_SUNLIT_SHADE_EV[0]),
        f(CAM_SUNLIT_SHADE_EV[1]),
    );
    o += &crate::look::sf_select(crate::wgsl!("cine_shadow.wgsl"));
    o += &format!(
        "const SF_CAM_HUE: bool = {};\nconst CAM_HUE_EV: vec2<f32> = vec2<f32>({}, {});\n",
        bits & CAM_BIT_HUE != 0,
        f(CAM_HUE_EV[0]),
        f(CAM_HUE_EV[1]),
    );
    o += &format!(
        "const CAM_FLARE_SOURCES: u32 = {}u;\nconst CAM_FLARE_DETECT: f32 = {};\nconst CAM_FLARE_POINT: f32 = {};\nconst CAM_FLARE_RING_PX: f32 = {};\nconst CAM_FLARE_ORB: f32 = {};\nconst CAM_FLARE_FLUX_FLOOR: f32 = {};\nconst CAM_FLARE_FLUX_CAP: f32 = {};\nconst CAM_FLARE_SPIKE: vec4<f32> = vec4<f32>({}, {}, {}, {});\nconst CAM_FLARE_SPIKE_MAX_PX: f32 = {};\nconst CAM_FLARE_SPIKE_MIN_PX: f32 = {};\nconst CAM_FLARE_WIDTH: vec2<f32> = vec2<f32>({}, {});\nconst CAM_FLARE_DISPERSION: vec3<f32> = vec3<f32>({}, {}, {});\nconst CAM_FLARE_ANGLE: f32 = {};\nconst CAM_FLARE_GHOST_GAIN: f32 = {};\n{}",
        CAM_FLARE_SOURCES,
        f(CAM_FLARE_DETECT),
        f(CAM_FLARE_POINT),
        f(CAM_FLARE_RING_PX),
        f(CAM_FLARE_ORB),
        f(CAM_FLARE_FLUX_FLOOR),
        f(CAM_FLARE_FLUX_CAP),
        f(CAM_FLARE_SPIKE[0]),
        f(CAM_FLARE_SPIKE[1]),
        f(CAM_FLARE_SPIKE[2]),
        f(CAM_FLARE_SPIKE[3]),
        f(CAM_FLARE_SPIKE_MAX_PX),
        f(CAM_FLARE_SPIKE_MIN_PX),
        f(CAM_FLARE_WIDTH[0]),
        f(CAM_FLARE_WIDTH[1]),
        f(CAM_FLARE_DISPERSION[0]),
        f(CAM_FLARE_DISPERSION[1]),
        f(CAM_FLARE_DISPERSION[2]),
        f(CAM_FLARE_ANGLE_DEG.to_radians()),
        f(CAM_FLARE_GHOST_GAIN),
        CAM_STARS_STRUCT_WGSL,
    );
    // (`--air-lens`) the sharpen's edge (read only behind `SF_AIR_LENS`)
    o += &format!("const CAM_AIR_SHARPEN_EDGE: vec2<f32> = vec2<f32>({}, {});\n", f(CAM_AIR_SHARPEN_EDGE[0]), f(CAM_AIR_SHARPEN_EDGE[1]));
    // (`--anamorphic-lens`) cylindrical anamorphic lens optics constants & guard
    o += &crate::anamorphic::wgsl(bits & CAM_BIT_ANAMORPHIC != 0);
    // (`--adapt-glare`) transient dark-to-light eye-adaptation glare constants & guard
    o += &crate::adapt_glare::wgsl(bits & CAM_BIT_ADAPT_GLARE != 0);
    // (`--hyper-tonemap`) unified sensitometric AgX + neutral-safe Oklab constants (empty when off)
    o += &crate::hyper_tonemap::wgsl(crate::look::shader_features().hyper_tonemap);
    if crate::look::shader_features().hyper_tonemap {
        o += &crate::window_view::wgsl();
    }
    o
}

/// (`--lens-flare`) the meter's list of the frame's point sources (cine_camera.wgsl
/// `cam_build` appends, the post pass reads): a count, then two vec4 a source: its
/// centre (px), its spikes' intensity at the core (exposed) and their drawn length
/// (px); its colour at unit luminance.
pub const CAM_STARS_STRUCT_WGSL: &str = "
struct CamStarsR {
    count: u32,
    pad0: u32,
    pad1: u32,
    pad2: u32,
    s: array<vec4<f32>>,
};
";

/// (`--lens-flare`) the list's buffer: 16 bytes of count, two vec4 a source.
pub const CAM_STARS_BYTES: u64 = 16 + CAM_FLARE_SOURCES as u64 * 32;

/// (`--anamorphic-lens`) Vintage 2x cylindrical anamorphic prime optical helpers (compiled in
/// only when `CAM_BIT_ANAMORPHIC` is active; zero-cost stubs stand in when `--no-anamorphic-lens`).
fn anam_prime_wgsl(on: bool) -> &'static str {
    if on {
        CAM_ANAM_PRIME_WGSL
    } else {
        CAM_ANAM_PRIME_STUB_WGSL
    }
}

const CAM_ANAM_PRIME_STUB_WGSL: &str = "
fn cam_anam_oval_fill(rn: f32) -> f32 { return 0.0; }
fn cam_anam_prime_point(pos: vec2<f32>, dims: vec2<f32>) -> vec3<f32> { return vec3<f32>(0.0); }
fn cam_anam_prime_bloom_veil(uv: vec2<f32>, dims: vec2<f32>, c: vec3<f32>, e_exp: f32) -> vec3<f32> { return vec3<f32>(0.0); }
fn cam_anam_prime_micro_glints(pos: vec2<f32>, dims: vec2<f32>, c: vec3<f32>, e_exp: f32) -> vec3<f32> { return vec3<f32>(0.0); }
fn cam_anam_prime_sun(pos: vec2<f32>, dims: vec2<f32>) -> vec3<f32> { return vec3<f32>(0.0); }
fn cam_anam_halation(c: vec3<f32>, b: vec3<f32>, part: vec3<f32>, uv: vec2<f32>, dims: vec2<f32>, e_bloom: f32) -> vec3<f32> { return vec3<f32>(0.0); }
";

const CAM_ANAM_PRIME_WGSL: &str = "
const ANAM_PRIME_LW: vec3<f32> = vec3<f32>(0.2126, 0.7152, 0.0722);
const ANAM_PRIME_OVAL_ASPECT: f32 = 1.90;

/// Strictly monotonically decreasing center-weighted filled translucent oval disc (`rn = 0` at
/// center, `0` past `1.18`): authentic coated-lens aperture ghost with zero hollow O-rings.
fn cam_anam_oval_fill(rn: f32) -> f32 {
    if (!(rn < 1.18)) {
        return 0.0;
    }
    let disc = 1.0 - smoothstep(0.68, 1.18, rn);
    let dome = 0.62 + 0.38 * exp(-1.6 * rn * rn);
    return disc * dome;
}

/// Chroma-preserving vintage 2x multi-coated anamorphic streak tint with ultra-subtle physical
/// coating spectral dispersion along the extreme outer feather (`u_along` in `0..1`):
/// - cool LEDs & neutral headlights -> H~=220 deg cobalt-cyan -> delicate deep-indigo feather;
/// - warm tungsten / sodium lamps & milk-glass pendants -> H~=30 deg amber-gold -> amber-copper;
/// - ruby-crimson taillights & rooftop neon -> rich ruby-crimson -> subtle deep-garnet feather;
/// - green signals -> preserved emerald -> subtle emerald-cyan feather.
fn cam_anam_coat_tint(src: vec3<f32>, u_along: f32) -> vec3<f32> {
    let s = max(src, vec3<f32>(0.0));
    let sl = max(dot(s, ANAM_PRIME_LW), 1e-5);
    let sn = s / sl;
    let sum_c = max(sn.r + sn.g + sn.b, 1e-4);
    let warm_idx = (sn.r - sn.b) / sum_c;
    let crimson_idx = (sn.r - max(sn.g, sn.b)) / max(sn.r, 1e-4);
    let ruby_w = smoothstep(0.45, 0.72, crimson_idx) * (1.0 - smoothstep(0.28, 0.48, sn.g / max(sn.r, 1e-4)));
    let green_idx = (sn.g - max(sn.r, sn.b)) / max(sn.g, 1e-4);
    let green_w = smoothstep(0.28, 0.56, green_idx);
    let warm_w = smoothstep(0.08, 0.34, warm_idx) * (1.0 - ruby_w) * (1.0 - green_w);
    let cool_w = max(1.0 - warm_w - ruby_w - green_w, 0.0);

    let u = clamp(u_along, 0.0, 1.0);
    let mid_t = smoothstep(0.06, 0.44, u);
    let disp_t = smoothstep(0.46, 0.96, u);
    let cool_c = mix(vec3<f32>(0.372, 0.946, 3.380), vec3<f32>(0.320, 0.380, 3.150), 0.72 * disp_t);
    let warm_c = mix(vec3<f32>(1.922, 0.807, 0.192), vec3<f32>(1.950, 0.440, 0.105), 0.72 * disp_t);
    let ruby_c = mix(vec3<f32>(3.150, 0.380, 0.260), vec3<f32>(2.650, 0.240, 0.520), 0.55 * disp_t);
    let grn_c = mix(vec3<f32>(0.280, 1.240, 0.720), vec3<f32>(0.220, 1.050, 1.150), 0.50 * disp_t);
    let coat_target = cool_c * cool_w + warm_c * warm_w + ruby_c * ruby_w + grn_c * green_w;
    let coat_amt = mix(0.18, 0.78, mid_t) * (1.0 - 0.18 * ruby_w);
    return mix(sn, coat_target, coat_amt);
}

/// Vintage 2x anamorphic prime point-source optics (`cam_stars`):
/// 1. Silky dual-lobe horizontal multi-coated diffraction streak with spectral outer-feather
///    dispersion and soft flux compression (zero white laser needles, zero midtone washout);
/// 2. Compact crystalline short cross-glint (squeezed vertical + subtle +/-56 deg iris glint);
/// 3. Filled translucent coated-lens vertical oval counter-ghosts (1.90x aspect, reflected across
///    optical center, strictly gated to bright isolated practicals, zero hollow O-rings).
fn cam_anam_prime_point(pos: vec2<f32>, dims: vec2<f32>) -> vec3<f32> {
    let n = min(cam_stars.count, CAM_FLARE_SOURCES);
    if (n == 0u) {
        return vec3<f32>(0.0);
    }
    let px = max(dims.y / 1080.0, 1e-4);
    let half = 0.5 * dims;
    let inv_dims = 1.0 / max(dims, vec2<f32>(1.0));
    var acc = vec3<f32>(0.0);
    for (var i = 0u; i < n; i = i + 1u) {
        let a = cam_stars.s[2u * i];
        let src = max(cam_stars.s[2u * i + 1u].rgb, vec3<f32>(0.0));
        let flux = a.z / (1.0 + 0.55 * a.z);
        let len_1080 = clamp(a.w / px * 2.35, 38.0, 260.0);
        let d = pos - a.xy;
        let dx = abs(d.x) / px;
        let dy = abs(d.y) / px;

        // 1. Multi-coated horizontal cylindrical streak with subtle outer-feather spectral dispersion.
        if (dx < len_1080 && dy < 22.0) {
            let u = dx / len_1080;
            let w_core = 1.25 + 0.0050 * dx;
            let w_skirt = 3.60 + 0.0155 * dx;
            let v_prof = 0.64 * exp(-(dy * dy) / (w_core * w_core)) / w_core
                + 0.36 * exp(-(dy * dy) / (w_skirt * w_skirt)) / w_skirt;
            let disp = vec3<f32>(1.05, 1.00, 0.94);
            let r_disp = vec3<f32>(dx) / disp;
            let fall = pow(vec3<f32>(18.0) / (vec3<f32>(18.0) + r_disp), vec3<f32>(1.55)) / disp;
            let taper = (1.0 - smoothstep(0.28, 1.0, u)) * (1.0 - smoothstep(14.0, 22.0, dy));
            let tint = cam_anam_coat_tint(src, u);
            acc = acc + tint * fall * (flux * 0.64 * v_prof * taper);
        }

        // 2. Subtle short cross-glint right around the lamp core (vertical + squeezed +/-56 deg).
        if (dx < 24.0 && dy < 24.0) {
            let v_len = clamp(len_1080 * 0.13, 7.0, 21.0);
            let wv = 1.15 + 0.022 * dy;
            let glint_v = (exp(-(dx * dx) / (wv * wv)) / wv)
                * pow(4.5 / (4.5 + dy), 2.2)
                * (1.0 - smoothstep(0.22, 1.0, dy / v_len));
            let d_len = clamp(len_1080 * 0.10, 5.5, 15.0);
            let d_px = d / px;
            let al0 = abs(d_px.x * 0.5591929 + d_px.y * 0.8290376);
            let ac0 = abs(-d_px.x * 0.8290376 + d_px.y * 0.5591929);
            let wd0 = 1.05 + 0.025 * al0;
            let g0 = (exp(-(ac0 * ac0) / (wd0 * wd0)) / wd0)
                * pow(3.8 / (3.8 + al0), 2.3)
                * (1.0 - smoothstep(0.20, 1.0, al0 / d_len));
            let al1 = abs(-d_px.x * 0.5591929 + d_px.y * 0.8290376);
            let ac1 = abs(-d_px.x * 0.8290376 - d_px.y * 0.5591929);
            let wd1 = 1.05 + 0.025 * al1;
            let g1 = (exp(-(ac1 * ac1) / (wd1 * wd1)) / wd1)
                * pow(3.8 / (3.8 + al1), 2.3)
                * (1.0 - smoothstep(0.20, 1.0, al1 / d_len));
            acc = acc + cam_anam_coat_tint(src, 0.10) * (flux * (0.20 * glint_v + 0.065 * (g0 + g1)));
        }

        // 3. Filled translucent coated-lens vertical oval counter-ghosts (1.90x aspect, zero O-rings).
        //    Extreme luminance gate (`a.z > 0.95`) and tightly capped gain ensure only direct sun or
        //    close-range intense glare spawns delicate counter-ghosts, eliminating faint floating ovals
        //    in dark night skies flanking bright architectural landmarks.
        if (a.z > 0.95) {
            let axis_px = half - a.xy;
            let axis_norm = length(axis_px * inv_dims);
            let ghost_gate = smoothstep(0.95, 1.85, a.z) * smoothstep(0.02, 0.08, axis_norm);
            if (ghost_gate > 0.001) {
                for (var g = 0; g < 2; g = g + 1) {
                    let frac = select(1.28, 0.52, g == 0);
                    let rad = select(
                        clamp(22.0 + 0.115 * len_1080, 26.0, 50.0),
                        clamp(14.0 + 0.075 * len_1080, 16.0, 32.0),
                        g == 0
                    );
                    let gc = half + axis_px * frac;
                    let q = (pos - gc) / px;
                    if (abs(q.x) < rad * 0.70 && abs(q.y) < rad * 1.25) {
                        let qe = vec2<f32>(q.x * ANAM_PRIME_OVAL_ASPECT, q.y);
                        let rn = length(qe) / max(rad, 1.0);
                        let fill = cam_anam_oval_fill(rn);
                        if (fill > 0.0) {
                            let base_t = cam_anam_coat_tint(src, select(0.76, 0.42, g == 0));
                            let coat_blush = select(vec3<f32>(1.14, 0.84, 0.48), vec3<f32>(0.55, 0.92, 1.45), g == 0);
                            let g_col = mix(base_t, coat_blush, select(0.22, 0.25, g == 0));
                            let gain = select(0.0025, 0.0040, g == 0);
                            acc = acc + g_col * (flux * ghost_gate * gain * fill);
                        }
                    }
                }
            }
        }
    }
    return select(min(acc, vec3<f32>(0.92)), vec3<f32>(0.0), any(acc != acc));
}

/// Dense continuous 8-pair spectral-dispersed horizontal HDR bloom streak (zero ghost beading) +
/// luminance-thresholded golden-hour & backlit Great Nave skylight warm optical veiling glare
/// (strictly zero on flat sunlit midtones, walls, clear sky, and shadows).
fn cam_anam_prime_bloom_veil(uv: vec2<f32>, dims: vec2<f32>, c: vec3<f32>, e_exp: f32) -> vec3<f32> {
    if (!(e_exp > 1e-6) || !(skyu.bloom.w > 0.5) || (SF_PHOTO_MODE && cine.bloom.y > 0.5)) {
        return vec3<f32>(0.0);
    }
    let dx_per_1080 = (dims.y / 1080.0) / max(dims.x, 1.0);
    let taps = array<f32, 8>(
        ANAM_BLOOM_TAPS_A.x, ANAM_BLOOM_TAPS_A.y, ANAM_BLOOM_TAPS_A.z, ANAM_BLOOM_TAPS_A.w,
        ANAM_BLOOM_TAPS_B.x, ANAM_BLOOM_TAPS_B.y, ANAM_BLOOM_TAPS_B.z, ANAM_BLOOM_TAPS_B.w,
    );
    let wts = array<f32, 8>(
        ANAM_BLOOM_WEIGHTS_A.x, ANAM_BLOOM_WEIGHTS_A.y, ANAM_BLOOM_WEIGHTS_A.z, ANAM_BLOOM_WEIGHTS_A.w,
        ANAM_BLOOM_WEIGHTS_B.x, ANAM_BLOOM_WEIGHTS_B.y, ANAM_BLOOM_WEIGHTS_B.z, ANAM_BLOOM_WEIGHTS_B.w,
    );
    var acc = vec3<f32>(0.0);
    for (var k = 0; k < 8; k = k + 1) {
        let du = taps[k] * dx_per_1080;
        let b_l = max(textureSampleLevel(bloom_tex, ph_lin, vec2<f32>(clamp(uv.x - du, 0.0, 1.0), uv.y), 0.0).rgb, vec3<f32>(0.0)) * e_exp;
        let b_r = max(textureSampleLevel(bloom_tex, ph_lin, vec2<f32>(clamp(uv.x + du, 0.0, 1.0), uv.y), 0.0).rgb, vec3<f32>(0.0)) * e_exp;
        let yl = dot(b_l, ANAM_PRIME_LW);
        let yr = dot(b_r, ANAM_PRIME_LW);
        let gl = smoothstep(ANAM_BLOOM_KNEE.x, ANAM_BLOOM_KNEE.y, yl) * max(yl - ANAM_BLOOM_KNEE.x, 0.0) / max(yl, 1e-4);
        let gr = smoothstep(ANAM_BLOOM_KNEE.x, ANAM_BLOOM_KNEE.y, yr) * max(yr - ANAM_BLOOM_KNEE.x, 0.0) / max(yr, 1e-4);
        let sum_pair = b_l * gl + b_r * gr;
        let sy = dot(sum_pair, ANAM_PRIME_LW);
        if (sy > 1e-5) {
            let u_tap = f32(k) / 7.0;
            let coated = cam_anam_coat_tint(sum_pair, u_tap) * sy;
            let tinted = mix(sum_pair, coated, 0.28 + 0.42 * u_tap);
            acc = acc + tinted * wts[k];
        }
    }

    // Restrained warm optical veiling glare around extreme HDR sun/skylight peaks (4 wide taps).
    let r_veil = vec2<f32>(34.0 * dx_per_1080, 18.0 / 1080.0);
    let b_wide = 0.25 * (
        max(textureSampleLevel(bloom_tex, ph_lin, clamp(uv + vec2<f32>(r_veil.x, r_veil.y), vec2<f32>(0.0), vec2<f32>(1.0)), 0.0).rgb, vec3<f32>(0.0)) +
        max(textureSampleLevel(bloom_tex, ph_lin, clamp(uv + vec2<f32>(-r_veil.x, r_veil.y), vec2<f32>(0.0), vec2<f32>(1.0)), 0.0).rgb, vec3<f32>(0.0)) +
        max(textureSampleLevel(bloom_tex, ph_lin, clamp(uv + vec2<f32>(r_veil.x, -r_veil.y), vec2<f32>(0.0), vec2<f32>(1.0)), 0.0).rgb, vec3<f32>(0.0)) +
        max(textureSampleLevel(bloom_tex, ph_lin, clamp(uv + vec2<f32>(-r_veil.x, -r_veil.y), vec2<f32>(0.0), vec2<f32>(1.0)), 0.0).rgb, vec3<f32>(0.0))
    ) * e_exp;
    let wide_y = dot(b_wide, ANAM_PRIME_LW);
    var veil = vec3<f32>(0.0);
    if (wide_y > 0.11) {
        let peak_gate = smoothstep(0.11, 0.42, wide_y);
        let cur_y = dot(max(c, vec3<f32>(0.0)), ANAM_PRIME_LW) * e_exp;
        let sh_guard = smoothstep(0.015, 0.14, cur_y + 0.25 * wide_y);
        let day_w = smoothstep(-0.04, 0.10, look.sun.y);
        let golden_w = smoothstep(0.01, 0.12, look.sun.y)
            * (1.0 - smoothstep(0.32, 0.56, look.sun.y))
            * (1.0 - smoothstep(0.35, 0.80, look.wx.x));
        let base_tint = mix(vec3<f32>(1.04, 0.99, 0.92), vec3<f32>(1.18, 0.93, 0.64), golden_w);
        let veil_tint = mix(base_tint, b_wide / max(wide_y, 1e-4), 0.45);
        let veil_gain = mix(0.055, 0.145 + 0.105 * golden_w, day_w);
        veil = min(veil_tint * (wide_y * veil_gain * peak_gate * sh_guard), vec3<f32>(0.11));
    }

    let out = acc * (ANAM_BLOOM_GAIN * 0.95) + veil;
    return select(min(out, vec3<f32>(ANAM_MAX_ADD * 0.68)), vec3<f32>(0.0), any(out != out));
}

/// Crisp micro-specular diamond glints off polished water, brass handrails, chrome, and glass.
/// Strictly gated above 2.40 exposed linear & peak-isolated so shadows and diffuse walls stay at 0.
fn cam_anam_prime_micro_glints(pos: vec2<f32>, dims: vec2<f32>, c: vec3<f32>, e_exp: f32) -> vec3<f32> {
    if (!(e_exp > 1e-6)) {
        return vec3<f32>(0.0);
    }
    let px = dims.y / 1080.0;
    let inv_dims = 1.0 / max(dims, vec2<f32>(1.0));
    let yc = dot(max(c, vec3<f32>(0.0)), ANAM_PRIME_LW) * e_exp;
    let offs = array<vec2<f32>, 4>(
        vec2<f32>(-2.0 * px, 0.0),
        vec2<f32>(2.0 * px, 0.0),
        vec2<f32>(0.0, -1.5 * px),
        vec2<f32>(0.0, 1.5 * px),
    );
    let wts = array<f32, 4>(0.15, 0.15, 0.07, 0.07);
    var acc = vec3<f32>(0.0);
    for (var k = 0; k < 4; k = k + 1) {
        let q_uv = clamp((pos + offs[k]) * inv_dims, vec2<f32>(0.0), vec2<f32>(1.0));
        let tap = max(textureSampleLevel(hdr, ph_lin, q_uv, 0.0).rgb, vec3<f32>(0.0)) * e_exp;
        let yt = dot(tap, ANAM_PRIME_LW);
        if (yt > 2.40) {
            let g_spec = smoothstep(2.40, 5.20, yt);
            let g_pin = smoothstep(0.28, 0.82, (yt - yc) / max(yt, 1e-4));
            let ex = max(yt - 2.40, 0.0);
            let e_g = min(ex / (1.0 + 0.35 * ex), 1.6);
            acc = acc + (tap / max(yt, 1e-4)) * (e_g * g_spec * g_pin * wts[k]);
        }
    }
    return select(min(acc, vec3<f32>(0.34)), vec3<f32>(0.0), any(acc != acc));
}

/// Restrained horizontal solar cylindrical flare + warm golden-hour solar veiling aura +
/// two filled translucent coated-lens 1.90x vertical oval ghosts (zero hollow O-rings), gated
/// strictly by unobstructed solar disc energy (`cam_state.sun_e`).
fn cam_anam_prime_sun(pos: vec2<f32>, dims: vec2<f32>) -> vec3<f32> {
    let le = log2(max(cam_state.sun_e, 1e-6));
    let s = smoothstep(CAM_FLARE_EV.x + 0.5, CAM_FLARE_EV.y + 0.5, le) * cine.cam2.y;
    if (s <= 0.0) {
        return vec3<f32>(0.0);
    }
    let sc = skyu.vp * vec4<f32>(skyu.atmo.xyz, 0.0);
    if (sc.w <= 1e-6) {
        return vec3<f32>(0.0);
    }
    let suv = vec2<f32>(sc.x / sc.w * 0.5 + 0.5, 0.5 - sc.y / sc.w * 0.5);
    let sp = suv * dims;
    let px = max(dims.y / 1080.0, 1e-4);
    let d = (pos - sp) / px;
    let key = max(look.key.rgb, vec3<f32>(0.0));
    let col = mix(vec3<f32>(1.0), key / max(dot(key, ANAM_PRIME_LW), 1e-6), 0.60);
    var out = vec3<f32>(0.0);

    // 1. Dual-lobe silky horizontal cylindrical solar streak with multi-coated spectral feather.
    let along = abs(d.x);
    let across = abs(d.y);
    if (along < ANAM_SUN_LEN_PX && across < 36.0) {
        let u = along / ANAM_SUN_LEN_PX;
        let w_core = 3.2 + 0.012 * along;
        let w_skirt = 9.5 + 0.032 * along;
        let v_band = 0.62 * exp(-(across * across) / (w_core * w_core))
            + 0.38 * exp(-(across * across) / (w_skirt * w_skirt));
        let h_fall = pow(1.0 + along / 44.0, -1.55) * (1.0 - smoothstep(0.32, 1.0, u));
        let tint = cam_anam_coat_tint(col, u);
        out = out + tint * (v_band * h_fall * ANAM_SUN_GAIN);
    }

    // 2. Restrained golden-hour solar veiling aura (tightly rolled off so shadows stay clean).
    let golden_w = smoothstep(0.01, 0.12, look.sun.y)
        * (1.0 - smoothstep(0.32, 0.56, look.sun.y))
        * (1.0 - smoothstep(0.35, 0.80, look.wx.x));
    if (golden_w > 0.001) {
        let r = length(d);
        let aura = (1.0 / (1.0 + (r / 42.0) * (r / 42.0))) * (1.0 - smoothstep(140.0, 320.0, r));
        out = out + mix(col, vec3<f32>(1.20, 0.90, 0.58), 0.55) * (0.13 * golden_w * aura);
    }

    // 3. Two filled translucent coated-lens 1.90x vertical oval ghosts along the optical axis (zero O-rings).
    let axis = vec2<f32>(0.5) - suv;
    for (var i = 0; i < 2; i = i + 1) {
        let frac = select(1.48, 0.68, i == 0);
        let rad = select(44.0, 26.0, i == 0);
        let g_tint = select(vec3<f32>(0.52, 0.82, 1.08), vec3<f32>(1.08, 0.74, 0.42), i == 0);
        let gc = (suv + axis * frac) * dims;
        let q = (pos - gc) / px;
        let rn = length(vec2<f32>(q.x * ANAM_PRIME_OVAL_ASPECT, q.y)) / rad;
        let fill = cam_anam_oval_fill(rn);
        if (fill > 0.0) {
            out = out + g_tint * (select(0.014, 0.020, i == 0) * fill);
        }
    }
    return select(min(out * s, vec3<f32>(ANAM_MAX_ADD * 0.72)), vec3<f32>(0.0), any(out != out));
}

/// Bounded warm red-orange 35mm filmic emulsion halation strictly around sharp bright-on-dark
/// practicals (streetlamps, crimson neon letters, backlit clock dial, evening market pendants).
/// Zero on uniform skies, flat sunlit walls, and dark shadows away from intense bright edges.
fn cam_anam_halation(
    c: vec3<f32>,
    b: vec3<f32>,
    part: vec3<f32>,
    uv: vec2<f32>,
    dims: vec2<f32>,
    e_bloom: f32,
) -> vec3<f32> {
    if (!(e_bloom > 1e-6)) {
        return vec3<f32>(0.0);
    }
    let r_uv = vec2<f32>(dims.y / max(dims.x, 1.0) * 1.15, 1.0) * (3.4 / 1080.0);
    let b_ring = 0.25 * (
        max(textureSampleLevel(bloom_tex, ph_lin, clamp(uv + vec2<f32>(r_uv.x, r_uv.y), vec2<f32>(0.0), vec2<f32>(1.0)), 0.0).rgb, vec3<f32>(0.0)) +
        max(textureSampleLevel(bloom_tex, ph_lin, clamp(uv + vec2<f32>(-r_uv.x, r_uv.y), vec2<f32>(0.0), vec2<f32>(1.0)), 0.0).rgb, vec3<f32>(0.0)) +
        max(textureSampleLevel(bloom_tex, ph_lin, clamp(uv + vec2<f32>(r_uv.x, -r_uv.y), vec2<f32>(0.0), vec2<f32>(1.0)), 0.0).rgb, vec3<f32>(0.0)) +
        max(textureSampleLevel(bloom_tex, ph_lin, clamp(uv + vec2<f32>(-r_uv.x, -r_uv.y), vec2<f32>(0.0), vec2<f32>(1.0)), 0.0).rgb, vec3<f32>(0.0))
    );
    let ex = max(mix(b, b_ring, 0.72) - part, vec3<f32>(0.0));
    let ex_y = dot(ex, ANAM_PRIME_LW) * e_bloom;
    if (!(ex_y > 0.016)) {
        return vec3<f32>(0.0);
    }
    let cur_y = dot(max(c, vec3<f32>(0.0)), ANAM_PRIME_LW) * e_bloom;
    let bright_gate = smoothstep(0.016, 0.18, ex_y);
    let dark_edge = (1.0 - smoothstep(0.16, 0.72, cur_y)) * smoothstep(0.004, 0.040, ex_y - 0.14 * cur_y);
    let ex_sum = max(ex.r + ex.g + ex.b, 1e-5);
    let warm_bias = 1.0 + 0.35 * smoothstep(0.04, 0.42, (ex.r - ex.b) / ex_sum);
    let hal_e = min(ex_y * (0.28 * bright_gate * dark_edge * warm_bias), 0.20);
    let out = vec3<f32>(1.0, 0.23, 0.045) * (hal_e / e_bloom);
    return select(out, vec3<f32>(0.0), any(out != out));
}
";

/// The pass's whole shader: photo.rs's (the look's common source, the old
/// display transform's helpers, the photo finish's lens and noise), the
/// constants, and look_cine.wgsl; (`--cine-camera`, `SF_CAMERA`) with the
/// camera model's bindings and constants and the bloom's share.
pub fn shader_source() -> String {
    // (`--cine-camera`) the model's bindings, constants and fragment path only when it is
    // compiled in; else a stub the pass's dead `SF_CAMERA` branch names.
    let cam = if crate::look::shader_features().camera {
        format!(
            "{}{}\n@group(0) @binding(9) var<storage, read> cam_state: CamState;\n@group(0) @binding(10) var cam_grid: texture_3d<f32>;\n{}{}",
            camera_wgsl(),
            bloom_part_wgsl(true),
            // (`--lens-flare` / `--anamorphic-lens` / `--adapt-glare`) the meter's point sources and optical streaks; stubs without them.
            {
                let bits = crate::look::shader_features().camera_bits;
                let has_flare = bits & CAM_BIT_FLARE != 0;
                let has_anam = bits & CAM_BIT_ANAMORPHIC != 0;
                let has_glare = bits & CAM_BIT_ADAPT_GLARE != 0;
                let mut s = String::new();
                if has_flare || has_anam || has_glare {
                    s.push_str("@group(0) @binding(11) var<storage, read> cam_stars: CamStarsR;\n");
                }
                s.push_str(anam_prime_wgsl(has_anam));
                if has_flare {
                    s.push_str(&crate::look::sf_select(crate::wgsl!("look_cine_flare.wgsl")));
                } else {
                    s.push_str("\nfn cam_spikes(pos: vec2<f32>, dims: vec2<f32>) -> vec3<f32> {\n    return vec3<f32>(0.0);\n}\n");
                }
                if has_anam {
                    s.push_str("\n");
                    s.push_str(crate::wgsl!("look_cine_anamorphic.wgsl"));
                } else {
                    s.push_str("\nfn cam_anamorphic(pos: vec2<f32>, uv: vec2<f32>, dims: vec2<f32>, e_exp: f32) -> vec3<f32> {\n    return vec3<f32>(0.0);\n}\n");
                }
                if has_glare {
                    s.push_str("\n");
                    s.push_str(crate::wgsl!("look_cine_adapt_glare.wgsl"));
                } else {
                    s.push_str("\nfn cam_adapt_glare(pos: vec2<f32>, uv: vec2<f32>, dims: vec2<f32>, e_exp: f32) -> vec3<f32> {\n    return vec3<f32>(0.0);\n}\n");
                }
                s
            },
            // (`--npc-hero`) the portrait focus (`// sf:PORTRAIT_DOF+`), compiled in only with it.
            {
                let mut camera = format!("\nconst CINEMATIC_SURFACES: bool = {};\n", cinematic_surfaces());
                if eo_landmarks::palace::cinematic() {
                    let [x, z] = eo_data::groundscale::plan(eo_landmarks::palace::CENTRE);
                    camera.push_str(&format!("\nconst PALACE_XZ: vec2<f32> = vec2<f32>({x:.5}, {z:.5});\n"));
                }
                let features = crate::look::shader_features();
                if features.anamorphic && features.camera_bits & CAM_BIT_FLARE != 0 {
                    camera.push_str(crate::wgsl!("anamorphic.wgsl"));
                }
                camera.push_str(&crate::look::sf_select(crate::wgsl!("look_cine_camera.wgsl")));
                if features.hyper_tonemap {
                    camera.push_str("\n");
                    if room_agx(features) {
                        camera.push_str(&crate::room_air::reach_source());
                    }
                    camera.push_str(crate::wgsl!("scene_response.wgsl"));
                    let mut hyper = crate::look::sf_select(crate::wgsl!("hyper_tonemap.wgsl"));
                    crate::indoor_meter::reach_display(&mut hyper);
                    camera.push_str(&hyper);
                }
                camera
            }
        )
    } else {
        "\nfn cine_camera(pos: vec2<f32>, dims: vec2<f32>) -> vec4<f32> {\n    return vec4<f32>(0.0);\n}\n".to_string()
    };
    format!(
        "{}\n{}\n{}\n{}\n{}",
        crate::photo::shader_source(),
        wgsl(),
        CINE_STRUCT_WGSL,
        crate::look::sf_select(crate::wgsl!("look_cine.wgsl")),
        cam
    )
}

/// (`--cine-camera`) the meter's, the grid's and the sun's compute passes.
pub fn camera_compute_source() -> String {
    let stars = if crate::look::shader_features().camera_bits & (CAM_BIT_FLARE | CAM_BIT_ANAMORPHIC | CAM_BIT_ADAPT_GLARE) != 0 {
        CAM_STARS_COMPUTE_WGSL
    } else {
        CAM_STARS_STUB_WGSL
    };
    format!(
        "{}\n{}{}\n{}\n{}",
        crate::look::look_common_source(),
        CINE_STRUCT_WGSL,
        camera_wgsl(),
        stars,
        crate::look::sf_select(crate::wgsl!("cine_camera.wgsl"))
    )
}

/// (`--lens-flare` / `--anamorphic-lens` / `--adapt-glare`) the meter's side of the source list: its binding, append, and foveal flux helper.
const CAM_STARS_COMPUTE_WGSL: &str = "
struct CamStarsW {
    count: atomic<u32>,
    pad0: u32,
    pad1: u32,
    pad2: u32,
    s: array<vec4<f32>>,
};
@group(0) @binding(10) var<storage, read_write> cam_stars: CamStarsW;

fn cam_star_push(a: vec4<f32>, b: vec4<f32>) {
    let i = atomicAdd(&cam_stars.count, 1u);
    if (i < CAM_FLARE_SOURCES) {
        cam_stars.s[2u * i] = a;
        cam_stars.s[2u * i + 1u] = b;
    }
}

fn cam_star_foveal_flux(dims: vec2<f32>) -> f32 {
    let n = min(atomicLoad(&cam_stars.count), CAM_FLARE_SOURCES);
    let inv_d = 1.0 / max(dims, vec2<f32>(1.0));
    var flux = 0.0;
    for (var i = 0u; i < n; i = i + 1u) {
        let a = cam_stars.s[2u * i];
        let uv = a.xy * inv_d;
        let dv = uv - vec2<f32>(0.5, 0.48);
        let w = 0.25 + 0.75 * exp(-dot(dv, dv) / (0.28 * 0.28));
        flux = flux + max(a.z, 0.0) * w;
    }
    return flux;
}
";

/// Without point-source optics: no list, append and foveal flux are stubs.
const CAM_STARS_STUB_WGSL: &str = "
fn cam_star_push(a: vec4<f32>, b: vec4<f32>) {}
fn cam_star_foveal_flux(dims: vec2<f32>) -> f32 {
    return 0.0;
}
";

/// The table's texels as RGBA f16 (alpha 1).
fn lut_bytes(lut: &[[f32; 3]]) -> Vec<u8> {
    let one = crate::ambient_bake::f16_bits(1.0);
    let mut out = Vec::with_capacity(lut.len() * 8);
    for t in lut {
        for v in [crate::ambient_bake::f16_bits(t[0]), crate::ambient_bake::f16_bits(t[1]), crate::ambient_bake::f16_bits(t[2]), one] {
            out.extend_from_slice(&v.to_le_bytes());
        }
    }
    out
}

/// A cut of the eye (`look::eye_jumped`'s level) as the exposure pass sees it: the highest since the
/// last frame that was drawn.
#[derive(Default)]
struct Cut(Mutex<(u8, bool)>);

impl Cut {
    fn set(&self, level: u8) {
        let mut c = self.0.lock().unwrap();
        *c = (if c.1 { level } else { c.0.max(level) }, false);
    }

    fn level(&self) -> u8 {
        self.0.lock().unwrap().0
    }

    fn drawn(&self) {
        self.0.lock().unwrap().1 = true;
    }
}

pub(crate) fn room_agx(f: crate::look::ShaderFeatures) -> bool {
    !crate::agx::enabled() && f.camera && f.hyper_tonemap && f.interior_volumes_active()
        && crate::sun_rule::interior_daylight() && crate::room_air::built()
}

/// The pipeline, its layout, its uniforms and the grade's table.
pub struct CineGpu {
    pub(crate) pipeline: wgpu::RenderPipeline,
    bgl: wgpu::BindGroupLayout,
    uniform: wgpu::Buffer,
    /// the same, the bloom marked as added upstream (photo mode's bind groups).
    uniform_upstream: wgpu::Buffer,
    /// the photo finish's uniform for this pass (zeros with the photo finish off: no lens).
    photo: wgpu::Buffer,
    rooms: Option<wgpu::Buffer>,
    agx: Option<wgpu::Buffer>,
    lut: wgpu::Texture,
    lut_view: wgpu::TextureView,
    sampler: wgpu::Sampler,
    /// each key's table (`grade::GRADE_KEYS` order; `--grade-retune`: `grade::RETUNE_GRADE_KEYS`), baked once.
    keys: Vec<Vec<[f32; 3]>>,
    /// (`--cine-camera`) the camera's keys' tables (`CAM_GRADE_KEYS`), when its code is compiled in.
    cam_keys: Vec<Vec<[f32; 3]>>,
    /// (`--white-balance`) the camera's keys the hour's preset is taken from (`CAM_GRADE_KEYS`;
    /// `--grade-retune`: `CAM_GRADE_KEYS_RETUNE`).
    wb_keys: &'static [grade::GradeKey; grade::KEY_COUNT],
    /// the weights the table in use was baked for.
    last: Mutex<Option<[f64; grade::KEY_COUNT]>>,
    /// how many times the table was baked and uploaded.
    uploads: std::sync::atomic::AtomicU64,
    /// (`--cine-camera`) the camera model's meter, made only when its code is compiled in.
    camera: Option<CameraGpu>,
    /// (`--npc-hero`, under the camera model) the portrait focus `(focus_m, f_number)`, None as before.
    portrait_dof: Mutex<Option<(f32, f32)>>,
    /// (`--room-exposure`) how far the eye looks into a room from outside (0..1).
    doorway: Mutex<f32>,
    /// (`--room-exposure`) the eye jumped or turned right round since the last frame.
    jumped: Cut,
    /// (`--indoor-white`) the balance toward the room's lamps: green's and blue's gain over red's
    /// (0: none).
    lamp_white: Mutex<[f32; 2]>,
    /// (eo-app `--clip`) the clip's own lens `(focus_m, f_number)`, None as before.
    clip_lens: Mutex<Option<(f32, f32)>>,
}

/// (`--cine-camera`) the meter's passes and their buffers; the grid's are sized with the frame.
struct CameraGpu {
    bgl: wgpu::BindGroupLayout,
    build: wgpu::ComputePipeline,
    adapt: wgpu::ComputePipeline,
    blur: wgpu::ComputePipeline,
    hist: wgpu::Buffer,
    state: wgpu::Buffer,
    /// (`--lens-flare`) the frame's point sources (`CAM_STARS_BYTES`), made only with its bit.
    stars: Option<wgpu::Buffer>,
    /// the frame's size the grid was made for, its buffers, texture and the passes' bind groups per post source.
    sized: Mutex<Option<CameraSized>>,
    /// the model on this frame (`CineGpu::write`).
    on: std::sync::atomic::AtomicBool,
}

struct CameraSized {
    size: (u32, u32),
    columns: (u32, u32),
    cells: wgpu::Buffer,
    cols: wgpu::Buffer,
    binds: [wgpu::BindGroup; 3],
    extra_binds: Vec<(wgpu::Texture, wgpu::Buffer, wgpu::Buffer, wgpu::BindGroup)>,
    grid_view: wgpu::TextureView,
    bytes: u64,
}

impl CameraGpu {
    fn new(device: &wgpu::Device) -> Self {
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("cine_camera.wgsl"), source: wgpu::ShaderSource::Wgsl(camera_compute_source().into()) });
        let cs = wgpu::ShaderStages::COMPUTE;
        let e = |binding, ty| wgpu::BindGroupLayoutEntry { binding, visibility: cs, ty, count: None };
        let ubuf = wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None };
        let sbuf = wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: false }, has_dynamic_offset: false, min_binding_size: None };
        let flare = crate::look::shader_features().camera_bits & (CAM_BIT_FLARE | CAM_BIT_ANAMORPHIC | CAM_BIT_ADAPT_GLARE) != 0;
        // the look, the sky, the frame, a linear sampler, the histogram, the state, the cells,
        // the columns, the grid texture, the pass's uniform; (`--lens-flare`) the source list.
        let mut entries = vec![
            e(0, ubuf),
            e(1, ubuf),
            e(2, wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable: true }, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false }),
            e(3, wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering)),
            e(4, sbuf),
            e(5, sbuf),
            e(6, sbuf),
            e(7, sbuf),
            e(8, wgpu::BindingType::StorageTexture { access: wgpu::StorageTextureAccess::WriteOnly, format: wgpu::TextureFormat::Rgba16Float, view_dimension: wgpu::TextureViewDimension::D3 }),
            e(9, ubuf),
        ];
        if flare {
            entries.push(e(10, sbuf));
        }
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some("cine-camera-bgl"), entries: &entries });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("cine-camera-layout"), bind_group_layouts: &[Some(&bgl)], immediate_size: 0 });
        let pipe = |entry: &str| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor { label: Some(entry), layout: Some(&layout), module: &module, entry_point: Some(entry), compilation_options: Default::default(), cache: None })
        };
        let buffer = |label, size| device.create_buffer(&wgpu::BufferDescriptor { label: Some(label), size, usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC, mapped_at_creation: false });
        Self {
            build: pipe("cam_build"),
            adapt: pipe("cam_adapt"),
            blur: pipe("cam_blur"),
            bgl,
            // the meter's histogram and the frame's plain one, then (`--white-balance`) the
            // balance's estimate (red, green, blue, weight).
            hist: buffer("cine-camera-hist", (2 * CAM_HIST_BINS as u64 + 4 + CAM_SUNLIT_SLOTS + CAM_SHADE_SLOTS + CAM_ROOM_SLOTS) * 4),
            state: buffer("cine-camera-state", CAM_STATE_BYTES),
            stars: flare.then(|| buffer("cine-camera-stars", CAM_STARS_BYTES)),
            sized: Mutex::new(None),
            on: Default::default(),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn make_bind_group(
        &self,
        device: &wgpu::Device,
        look: &wgpu::Buffer,
        src: &wgpu::TextureView,
        sky: &wgpu::Buffer,
        sampler: &wgpu::Sampler,
        cells: &wgpu::Buffer,
        cols: &wgpu::Buffer,
        grid_view: &wgpu::TextureView,
        cine: &wgpu::Buffer,
    ) -> wgpu::BindGroup {
        let mut entries = vec![
            wgpu::BindGroupEntry { binding: 0, resource: look.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 1, resource: sky.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(src) },
            wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::Sampler(sampler) },
            wgpu::BindGroupEntry { binding: 4, resource: self.hist.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 5, resource: self.state.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 6, resource: cells.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 7, resource: cols.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 8, resource: wgpu::BindingResource::TextureView(grid_view) },
            wgpu::BindGroupEntry { binding: 9, resource: cine.as_entire_binding() },
        ];
        if let Some(b) = &self.stars {
            entries.push(wgpu::BindGroupEntry { binding: 10, resource: b.as_entire_binding() });
        }
        device.create_bind_group(&wgpu::BindGroupDescriptor { label: Some("cine-camera-bg"), layout: &self.bgl, entries: &entries })
    }

    /// The grid for a frame of `size` and the passes' bind groups over the post's sources.
    #[allow(clippy::too_many_arguments)]
    fn ensure(&self, device: &wgpu::Device, size: (u32, u32), look: &wgpu::Buffer, srcs: [&wgpu::TextureView; 3], sky: &wgpu::Buffer, sampler: &wgpu::Sampler, cine: &wgpu::Buffer) -> wgpu::TextureView {
        let mut g = self.sized.lock().unwrap();
        let columns = (size.0.div_ceil(CAM_CELL_PX).max(1), size.1.div_ceil(CAM_CELL_PX).max(1));
        let n = columns.0 as u64 * columns.1 as u64;
        let buffer = |label, size| device.create_buffer(&wgpu::BufferDescriptor { label: Some(label), size, usage: wgpu::BufferUsages::STORAGE, mapped_at_creation: false });
        let cells = buffer("cine-camera-cells", n * CAM_GRID_Z as u64 * 8);
        let cols = buffer("cine-camera-columns", n * 8);
        let grid = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("cine-camera-grid"),
            size: wgpu::Extent3d { width: columns.0, height: columns.1, depth_or_array_layers: CAM_GRID_Z },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D3,
            format: wgpu::TextureFormat::Rgba16Float,
            usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let grid_view = grid.create_view(&Default::default());
        let binds = srcs.map(|src| self.make_bind_group(device, look, src, sky, sampler, &cells, &cols, &grid_view, cine));
        let bytes = n * CAM_GRID_Z as u64 * (8 + 8) + n * 8 + (2 * CAM_HIST_BINS as u64 + 4 + CAM_SUNLIT_SLOTS + CAM_SHADE_SLOTS + CAM_ROOM_SLOTS) * 4 + CAM_STATE_BYTES + self.stars.as_ref().map_or(0, |b| b.size());
        *g = Some(CameraSized { size, columns, cells, cols, binds, extra_binds: Vec::new(), grid_view: grid_view.clone(), bytes });
        grid_view
    }

    fn grid_view(&self, device: &wgpu::Device, look: &wgpu::Buffer, src: &wgpu::TextureView, sky: &wgpu::Buffer, sampler: &wgpu::Sampler, cine: &wgpu::Buffer) -> wgpu::TextureView {
        if let Some(t) = self.sized.lock().unwrap().as_ref() {
            return t.grid_view.clone();
        }
        let tex = src.texture();
        self.ensure(device, (tex.width(), tex.height()), look, [src, src, src], sky, sampler, cine)
    }

    fn dispatch_with(&self, enc: &mut wgpu::CommandEncoder, bg: &wgpu::BindGroup, columns: (u32, u32), lts: crate::lighting::Ts<'_>) {
        enc.clear_buffer(&self.hist, 0, None);
        if let Some(b) = &self.stars {
            enc.clear_buffer(b, 0, Some(16));
        }
        let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("cine-camera"),
            timestamp_writes: crate::lighting::compute_writes(lts, crate::lighting::Q_CINE_CAMERA),
        });
        pass.set_bind_group(0, bg, &[]);
        pass.set_pipeline(&self.build);
        pass.dispatch_workgroups(columns.0, columns.1, 1);
        pass.set_pipeline(&self.adapt);
        pass.dispatch_workgroups(1, 1, 1);
        pass.set_pipeline(&self.blur);
        pass.dispatch_workgroups(columns.0.div_ceil(4), columns.1.div_ceil(4), CAM_GRID_Z.div_ceil(4));
    }

    /// The meter's passes over post source `src` (before the post pass reads the meter).
    fn encode_timed(&self, enc: &mut wgpu::CommandEncoder, src: usize, lts: crate::lighting::Ts<'_>) {
        if !self.on.load(std::sync::atomic::Ordering::Relaxed) {
            crate::lighting::empty_span(enc, lts, crate::lighting::Q_CINE_CAMERA, "cine-camera (off)");
            return;
        }
        let g = self.sized.lock().unwrap();
        let Some(t) = g.as_ref() else {
            crate::lighting::empty_span(enc, lts, crate::lighting::Q_CINE_CAMERA, "cine-camera (unsized)");
            return;
        };
        self.dispatch_with(enc, &t.binds[src.min(2)], t.columns, lts);
        let _ = t.size;
    }

    /// The meter's passes over an arbitrary post-resolve HDR view `src`.
    #[allow(clippy::too_many_arguments)]
    fn encode_view(
        &self,
        enc: &mut wgpu::CommandEncoder,
        device: &wgpu::Device,
        look: &wgpu::Buffer,
        src: &wgpu::TextureView,
        sky: &wgpu::Buffer,
        sampler: &wgpu::Sampler,
        cine: &wgpu::Buffer,
        lts: crate::lighting::Ts<'_>,
    ) {
        if !self.on.load(std::sync::atomic::Ordering::Relaxed) {
            crate::lighting::empty_span(enc, lts, crate::lighting::Q_CINE_CAMERA, "cine-camera (off)");
            return;
        }
        let tex = src.texture();
        let size = (tex.width().max(1), tex.height().max(1));
        {
            let needs_ensure = self.sized.lock().unwrap().as_ref().is_none_or(|t| t.size != size);
            if needs_ensure {
                let _ = self.ensure(device, size, look, [src, src, src], sky, sampler, cine);
            }
        }
        let mut g = self.sized.lock().unwrap();
        let t = g.as_mut().unwrap();
        let idx = match t.extra_binds.iter().position(|(tx, lk, sk, _)| tx == tex && lk == look && sk == sky) {
            Some(i) => i,
            None => {
                if t.extra_binds.len() >= 8 {
                    t.extra_binds.clear();
                }
                let bg = self.make_bind_group(device, look, src, sky, sampler, &t.cells, &t.cols, &t.grid_view, cine);
                t.extra_binds.push((tex.clone(), look.clone(), sky.clone(), bg));
                t.extra_binds.len() - 1
            }
        };
        self.dispatch_with(enc, &t.extra_binds[idx].3, t.columns, lts);
    }
}

impl CineGpu {
    pub fn new(device: &wgpu::Device, output_format: wgpu::TextureFormat, room_air: Option<&wgpu::Buffer>, agx: Option<wgpu::Buffer>) -> Self {
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("look_cine.wgsl"), source: wgpu::ShaderSource::Wgsl(shader_source().into()) });
        let fs = wgpu::ShaderStages::FRAGMENT;
        let ubuf = wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None };
        let tex = |d| wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable: true }, view_dimension: d, multisampled: false };
        let samp = wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering);
        let e = |binding, ty| wgpu::BindGroupLayoutEntry { binding, visibility: fs, ty, count: None };
        let d2 = wgpu::TextureViewDimension::D2;
        let camera_in = crate::look::shader_features().camera;
        let rooms = room_agx(crate::look::shader_features()).then(|| room_air.expect("room air buffer for indoor AgX").clone());
        let mut entries = vec![e(0, ubuf), e(1, tex(d2)), e(2, ubuf), e(3, tex(d2)), e(4, samp), e(5, ubuf), e(6, tex(wgpu::TextureViewDimension::D3)), e(7, samp), e(8, ubuf)];
        if camera_in {
            // (`--cine-camera`) the meter's state and the local exposure's grid.
            entries.push(e(9, wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: true }, has_dynamic_offset: false, min_binding_size: None }));
            entries.push(e(10, tex(wgpu::TextureViewDimension::D3)));
            if crate::look::shader_features().camera_bits & (CAM_BIT_FLARE | CAM_BIT_ANAMORPHIC | CAM_BIT_ADAPT_GLARE) != 0 {
                // (`--lens-flare` / `--anamorphic-lens` / `--adapt-glare`) the meter's point sources.
                entries.push(e(11, wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: true }, has_dynamic_offset: false, min_binding_size: None }));
            }
        }
        if rooms.is_some() {
            entries.push(e(crate::room_air::BINDING, ubuf));
        }
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("cine-bgl"),
            // as the photo pass's (the look, the frame, the sky, the bloom, a linear
            // sampler, the photo uniform), then the table, its sampler, the pass's uniform.
            entries: &crate::agx::layout(entries),
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("cine-layout"), bind_group_layouts: &[Some(&bgl)], immediate_size: 0 });
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("post-cine"),
            layout: Some(&layout),
            vertex: wgpu::VertexState { module: &module, entry_point: Some("photo_vs"), compilation_options: Default::default(), buffers: &[] },
            primitive: Default::default(),
            depth_stencil: None,
            multisample: Default::default(),
            fragment: Some(wgpu::FragmentState {
                module: &module,
                entry_point: Some("cine_fs"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState { format: output_format, blend: None, write_mask: wgpu::ColorWrites::ALL })],
            }),
            multiview_mask: None,
            cache: None,
        });
        let buffer = |label, size| device.create_buffer(&wgpu::BufferDescriptor { label: Some(label), size, usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
        let uniform = buffer("cine-uniform", std::mem::size_of::<CineUniform>() as u64);
        let uniform_upstream = buffer("cine-uniform-photo-mode", std::mem::size_of::<CineUniform>() as u64);
        let photo = buffer("cine-photo-uniform", std::mem::size_of::<crate::photo::PhotoUniform>() as u64);
        let n = grade::LUT_SIZE as u32;
        let lut = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("cine-grade-lut"),
            size: wgpu::Extent3d { width: n, height: n, depth_or_array_layers: n },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D3,
            format: wgpu::TextureFormat::Rgba16Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let lut_view = lut.create_view(&Default::default());
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("cine-grade-sampler"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        // (`--grade-retune` / `--photoreal`) chosen at start like the camera's bits
        let sf = crate::look::shader_features();
        let retune = sf.grade_retune;
        let photoreal = sf.photoreal;
        let keys = grade::grade_keys_with(retune, photoreal).iter().map(grade::bake_lut).collect();
        // (`--cine-camera`) the camera's keys for its curve; (`--white-balance`) with the one grade's
        // balances; (`--camera-tone`) its own keys, the table open at the top.
        let bits = sf.camera_bits;
        let (wb, tone, print, hue) = (bits & CAM_BIT_WB != 0, bits & CAM_BIT_TONE != 0, bits & CAM_BIT_PRINT != 0, bits & CAM_BIT_HUE != 0);
        let wb_keys = if photoreal { &CAM_GRADE_KEYS_PHOTOREAL } else { cam_grade_keys(false, retune) };
        let cam_keys = if !camera_in {
            Vec::new()
        } else if photoreal {
            CAM_GRADE_KEYS_PHOTOREAL
                .iter()
                .map(|k| if print { print_key(k) } else { *k })
                .map(|k| if wb { photoreal_show_key(&k) } else { k })
                .map(|k| if hue { hue_key(&k) } else { k })
                .map(|k| if tone { cam_bake_lut_open_photoreal(&k) } else { cam_bake_lut_photoreal(&k) })
                .collect()
        } else {
            let keys = cam_grade_keys(tone, retune);
            // (`--camera-print`) the golden hours' shadows balanced as the day's (`print_key`);
            // (`--camera-hue`) no saturation in the grade (`hue_key`).
            keys.iter()
                .map(|k| if print { print_key(k) } else { *k })
                .map(|k| if wb { show_key(&k) } else { k })
                .map(|k| if hue { hue_key(&k) } else { k })
                .map(|k| if tone { cam_bake_lut_open(&k) } else { cam_bake_lut(&k) })
                .collect()
        };
        let camera = camera_in.then(|| CameraGpu::new(device));
        Self { pipeline, bgl, uniform, uniform_upstream, photo, rooms, agx, lut, lut_view, sampler, keys, cam_keys, wb_keys, last: Mutex::new(None), uploads: Default::default(), camera, portrait_dof: Mutex::new(None), doorway: Mutex::new(0.0), jumped: Cut::default(), lamp_white: Mutex::new([0.0; 2]), clip_lens: Mutex::new(None) }
    }

    /// One bind group per post source (the HDR scene, the resolved history 0, 1).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn bind_groups(&self, device: &wgpu::Device, look: &wgpu::Buffer, srcs: [&wgpu::TextureView; 3], sky: &wgpu::Buffer, bloom: &wgpu::TextureView, sampler: &wgpu::Sampler) -> [wgpu::BindGroup; 3] {
        // (`--cine-camera`) the meter's grid for this frame size and its passes' bind groups.
        let grid = self.camera.as_ref().map(|c| {
            let t = srcs[0].texture();
            c.ensure(device, (t.width(), t.height()), look, srcs, sky, sampler, &self.uniform)
        });
        srcs.map(|src| self.bind_group_with(device, look, src, sky, bloom, sampler, false, grid.as_ref()))
    }

    /// A bind group over one source; `upstream`: the bloom was added before
    /// this pass (photo mode's output), which then adds none and keeps the
    /// pixel's bright part.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn bind_group_over(&self, device: &wgpu::Device, look: &wgpu::Buffer, src: &wgpu::TextureView, sky: &wgpu::Buffer, bloom: &wgpu::TextureView, sampler: &wgpu::Sampler, upstream: bool) -> wgpu::BindGroup {
        let grid = self.camera.as_ref().map(|c| c.grid_view(device, look, src, sky, sampler, &self.uniform));
        self.bind_group_with(device, look, src, sky, bloom, sampler, upstream, grid.as_ref())
    }

    #[allow(clippy::too_many_arguments)]
    fn bind_group_with(
        &self,
        device: &wgpu::Device,
        look: &wgpu::Buffer,
        src: &wgpu::TextureView,
        sky: &wgpu::Buffer,
        bloom: &wgpu::TextureView,
        sampler: &wgpu::Sampler,
        upstream: bool,
        grid: Option<&wgpu::TextureView>,
    ) -> wgpu::BindGroup {
        let mut entries = vec![
            wgpu::BindGroupEntry { binding: 0, resource: look.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(src) },
            wgpu::BindGroupEntry { binding: 2, resource: sky.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(bloom) },
            wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::Sampler(sampler) },
            wgpu::BindGroupEntry { binding: 5, resource: self.photo.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 6, resource: wgpu::BindingResource::TextureView(&self.lut_view) },
            wgpu::BindGroupEntry { binding: 7, resource: wgpu::BindingResource::Sampler(&self.sampler) },
            wgpu::BindGroupEntry { binding: 8, resource: if upstream { &self.uniform_upstream } else { &self.uniform }.as_entire_binding() },
        ];
        if let Some(rooms) = &self.rooms {
            entries.push(wgpu::BindGroupEntry { binding: crate::room_air::BINDING, resource: rooms.as_entire_binding() });
        }
        if let (Some(c), Some(grid)) = (&self.camera, grid) {
            entries.push(wgpu::BindGroupEntry { binding: 9, resource: c.state.as_entire_binding() });
            entries.push(wgpu::BindGroupEntry { binding: 10, resource: wgpu::BindingResource::TextureView(grid) });
            if let Some(b) = &c.stars {
                entries.push(wgpu::BindGroupEntry { binding: 11, resource: b.as_entire_binding() });
            }
        }
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(if upstream { "cine-bg-photo-mode" } else { "cine-bg" }),
            layout: &self.bgl,
            entries: &crate::agx::bind(&self.agx, entries),
        })
    }

    /// (`--cine-camera`) the meter's state buffer (`CamState`), for `sky_bloom` exposure sync.
    pub fn camera_state_buffer(&self) -> Option<&wgpu::Buffer> {
        self.camera.as_ref().map(|c| &c.state)
    }

    /// (`--cine-camera`) the meter's passes over post source `src`, before the post pass.
    pub(crate) fn encode_camera(&self, enc: &mut wgpu::CommandEncoder, src: usize) {
        self.encode_camera_timed(enc, src, None);
    }

    /// (`--cine-camera`) as `encode_camera`, recording `lighting::Q_CINE_CAMERA` (or an empty span when off).
    pub(crate) fn encode_camera_timed(&self, enc: &mut wgpu::CommandEncoder, src: usize, lts: crate::lighting::Ts<'_>) {
        self.jumped.drawn();
        if let Some(c) = &self.camera {
            c.encode_timed(enc, src, lts);
        } else {
            crate::lighting::empty_span(enc, lts, crate::lighting::Q_CINE_CAMERA, "cine-camera (off)");
        }
    }

    /// (`--cine-camera`) the meter's passes over an arbitrary post-resolve HDR view `src`
    /// (e.g. TAAU / DoF / motion-blur output), caching the bind group by texture identity
    /// and recording `lighting::Q_CINE_CAMERA` (or an empty span when off).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode_camera_view(
        &self,
        enc: &mut wgpu::CommandEncoder,
        device: &wgpu::Device,
        look: &wgpu::Buffer,
        src: &wgpu::TextureView,
        sky: &wgpu::Buffer,
        sampler: &wgpu::Sampler,
        lts: crate::lighting::Ts<'_>,
    ) {
        self.jumped.drawn();
        if let Some(c) = &self.camera {
            c.encode_view(enc, device, look, src, sky, sampler, &self.uniform, lts);
        } else {
            crate::lighting::empty_span(enc, lts, crate::lighting::Q_CINE_CAMERA, "cine-camera (off)");
        }
    }

    /// The frame's uniforms (the photo finish's when it is on, else none) and
    /// the grade for the sun's altitude, the hour and the weather's overcast:
    /// the table is baked and uploaded only when the keys' weights have moved
    /// by more than `grade::LUT_STEP` since it was last (always the first time).
    /// Returns whether it was.
    /// `camera`: the camera model draws this frame (`--cine-camera`; sky.rs `camera_on`):
    /// its uniform terms, its meter's passes and its grade's keys.
    /// (`--npc-hero`) Focus the camera model's depth of field on `(focus_m, f_number)`; None: its own focus.
    pub(crate) fn set_clip_lens(&self, lens: Option<(f32, f32)>) {
        *self.clip_lens.lock().unwrap() = lens;
    }

    pub(crate) fn set_jumped(&self, jumped: u8) {
        self.jumped.set(jumped);
    }

    pub(crate) fn set_lamp_white(&self, gains: [f32; 2]) {
        *self.lamp_white.lock().unwrap() = gains;
    }

    pub(crate) fn set_doorway(&self, weight: f32) {
        *self.doorway.lock().unwrap() = weight;
    }

    pub(crate) fn set_portrait_dof(&self, target: Option<(f32, f32)>) {
        *self.portrait_dof.lock().unwrap() = target;
    }

    pub(crate) fn write(&self, queue: &wgpu::Queue, photo: Option<&crate::photo::PhotoUniform>, sun_alt_deg: f64, hour: f64, overcast: f64, camera: bool) -> bool {
        self.write_with_options(queue, photo, sun_alt_deg, hour, overcast, camera, None, false, true, 0.0, 0.0, 0.0, None, 0.0, 1.0)
    }

    /// As `write`, with Pillar 5 `--auto-exposure-v2`, tunnel-bore awareness (`bore_depth_m`),
    /// legacy single-pass DoF bypass (`allow_legacy_dof = false` when `--dof` or `--no-dof`),
    /// lift-car indoor adaptation weight (`lift_car_w`, `0.0` outside finished lift cars),
    /// covered-garage indoor exposure share (`garage_indoor` in `0.0..=1.0`), and underground
    /// station architectural exposure/WB adaptation (`station_indoor` in `0.0..=1.0`, `0.0`
    /// outdoors or when `--no-station-patina` is set).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn write_with_options(
        &self,
        queue: &wgpu::Queue,
        photo: Option<&crate::photo::PhotoUniform>,
        sun_alt_deg: f64,
        hour: f64,
        overcast: f64,
        camera: bool,
        bore_depth_m: Option<f64>,
        auto_exp_v2: bool,
        allow_legacy_dof: bool,
        lift_car_w: f64,
        garage_indoor: f32,
        station_indoor: f32,
        volumes_indoor: Option<f32>,
        room_white: f32,
        hour_exposure: f64,
    ) -> bool {
        let camera = camera && self.camera.is_some();
        let w = grade::key_weights(sun_alt_deg, hour, overcast);
        let bits = crate::look::shader_features().camera_bits;
        let mut u = if camera {
            let mut u = CineUniform::with_camera_v2(sun_alt_deg, bits, auto_exp_v2, bore_depth_m, allow_legacy_dof);
            u.apply_lift_car_indoor(lift_car_w);
            u.apply_garage_indoor(garage_indoor, sun_alt_deg);
            u
        } else {
            CineUniform::new()
        };
        // (`--indoor-meter`) every interior the eye can stand in, under one meter
        let meter = volumes_indoor.map(|v| v.max(garage_indoor).max(station_indoor));
        let garage_indoor = garage_indoor.max(volumes_indoor.unwrap_or(0.0));
        if camera && bits & CAM_BIT_WB != 0 {
            // (`--white-balance`) the hour's preset, in the scene before the curve (`--grade-retune`: its keys').
            let p = wb_preset_with(self.wb_keys, &w);
            // (`--camera-hue`) the hour's balance kept, its saturation not (the colour is the scene's).
            let sat = if bits & CAM_BIT_HUE != 0 { if bits & CAM_BIT_CHROMA != 0 { CAM_HUE_CHROMA } else { 1.0 } } else { wb_preset_sat_with(self.wb_keys, &w) };
            u.cam7 = [p[0] as f32, p[1] as f32, p[2] as f32, sat as f32];
        }
        if camera && crate::look::shader_features().air_lens {
            air_lens_terms(&mut u, sun_alt_deg);
        }
        if camera && crate::look::shader_features().hyper_tonemap {
            let indoor = lift_car_w.clamp(0.0, 1.0).max(f64::from(garage_indoor.clamp(0.0, 1.0))).max(f64::from(station_indoor.clamp(0.0, 1.0)));
            crate::hyper_tonemap::apply_uniform(&mut u, sun_alt_deg, overcast, bits, indoor);
        } else if camera && crate::look::shader_features().photoreal {
            // (merge #88) an underground station (`station_indoor`) is indoor too: its exposure is the station's.
            let indoor = lift_car_w.clamp(0.0, 1.0).max(f64::from(garage_indoor.clamp(0.0, 1.0))).max(f64::from(station_indoor.clamp(0.0, 1.0)));
            photoreal_terms(&mut u, sun_alt_deg, overcast, bits, indoor);
        } else if camera && crate::look::shader_features().photo_tonemap {
            // (merge #67) `--photoreal` takes precedence: both retune the same camera terms, and with
            // it on `grade.w` (the photographic AgX weight) stays 0, so `--photo-tonemap`'s curve is off.
            photo_tonemap_terms(&mut u, sun_alt_deg, overcast);
        }
        if camera {
            u.apply_indoor_white(room_white, crate::look::shader_features().hyper_tonemap);
            // (`--true-sunset`) the most a dusk is left darker than a full correction, EV
            u.cam10[2] = crate::lab::toggle_u32("dusk_cap_centi", 70) as f32 / 100.0;
            // (`--room-exposure`) the hyper camera's alone
            if crate::look::shader_features().hyper_tonemap {
                // (`--interior-light`) a garage deck and a station are rooms to it too
                let room = if crate::room_base::one_meter() { meter } else { volumes_indoor };
                u.cam10[0] = room.unwrap_or(0.0).clamp(0.0, 1.0) * crate::natural_sky::room_exposure();
                // (lab toggle `room_ev_centi`) a shot's EV100 held by hand (830 is EV 8.3), in place of the meter
                u.cam10[1] = crate::lab::toggle_u32("room_ev_centi", 0) as f32 / 100.0;
            }
        }
        let shade_exposure = camera && bits & CAM_BIT_SHADE_EXPOSURE != 0;
        let shade_indoor = if shade_exposure {
            let indoor = lift_car_w.max(f64::from(garage_indoor))
                .max(f64::from(station_indoor))
                .max(f64::from(bore_awareness(bore_depth_m)));
            u.apply_shade_exposure(sun_alt_deg, indoor, overcast);
            Some(indoor)
        } else {
            None
        };
        if camera && station_indoor > 0.0 && !crate::room_base::one_meter() {
            u.apply_station_indoor(station_indoor);
        }
        if let Some(indoor) = shade_indoor {
            if crate::look::shader_features().hyper_tonemap && !crate::one_camera::enabled() {
                u.apply_hyper_shade_exposure(sun_alt_deg, indoor);
            }
        }
        if camera && bits & CAM_BIT_DAYLIGHT_SHOULDER != 0 && crate::look::shader_features().daylight_shoulder_active() {
            // Write after the indoor print-toe adjustments. The meter reads only cam8.zw.
            let indoor = lift_car_w.max(f64::from(garage_indoor)).max(f64::from(station_indoor))
                .max(f64::from(bore_awareness(bore_depth_m)));
            let truth = eo_look::light_truth::light_truth();
            u.cam8[0] = if truth.true_dark || truth.luminance_view {
                0.0
            } else {
                daylight_shoulder::weight(sun_alt_deg, overcast, indoor)
            };
        }
        if let (true, Some(share)) = (camera, meter) {
            u.apply_indoor_meter(share, sun_alt_deg);
            if crate::indoor_meter::reach_on() {
                let room = if crate::room_base::one_meter() { share } else { volumes_indoor.unwrap_or(0.0) };
                u.apply_indoor_reach(room, share, sun_alt_deg, hour_exposure);
            }
            if crate::window_view::on() {
                u.apply_window_view(share, sun_alt_deg, crate::look::shader_features().hyper_tonemap && !crate::one_camera::enabled());
            }
        }
        if camera && eo_look::light_truth::light_truth().true_dark {
            true_dark_camera(&mut u);
        }
        // (`--luminance-view`, plan LI0.5) the scene's log2 luminance in place of the picture
        // (look_cine_camera.wgsl `cine_camera`, `cam2.z` > 1.5: before the meter and the curve).
        if camera && eo_look::light_truth::light_truth().luminance_view {
            u.cam2[2] = 2.0;
        }
        // (`--npc-hero`) the portrait focus in the bloom's spare words (look_cine_camera.wgsl `cam_coc`).
        if camera && crate::look::shader_features().hyper_tonemap {
            // (`--room-exposure`) looking in at a door (`cam10.w`), and its amounts in stops (lab
            // toggles): the meter's largest move toward the room, the shadows' lift through the
            // opening, and how far a room's view out of its windows is held down
            u.cam10[3] = *self.doorway.lock().unwrap() * crate::natural_sky::room_exposure();
            let ev = |name: &str, dflt: u32| crate::lab::toggle_u32(name, dflt).min(300) as f32 / 100.0;
            u.cam11 = [ev("door_meter_centi", 150), ev("door_lift_centi", 100), ev("window_hold_centi", 80), f32::from(self.jumped.level())];
            let [wg, wb] = *self.lamp_white.lock().unwrap();
            u.cam12 = [crate::natural_sky::room_local_exposure(), ev("local_out_centi", 0), wg, wb];
        }
        if camera && crate::look::shader_features().portrait_dof {
            if let Some((focus_m, f_num)) = *self.portrait_dof.lock().unwrap() {
                if focus_m.is_finite() && focus_m > 0.20 && f_num.is_finite() && f_num > 0.5 {
                    u.bloom[2] = 1.0 / focus_m.max(0.25);
                    u.bloom[3] = f_num.clamp(1.4, 16.0);
                }
            }
        }
        // the clip's lens takes the same words, its f-number negated (`cam_coc`).
        if camera {
            if let Some((focus_m, f_num)) = *self.clip_lens.lock().unwrap() {
                u.bloom[2] = 1.0 / focus_m.max(0.25);
                u.bloom[3] = -f_num.clamp(1.0, 32.0);
            }
        }
        u.cam13[0] = crate::water_line::age();
        queue.write_buffer(&self.uniform, 0, bytemuck::bytes_of(&u));
        queue.write_buffer(&self.uniform_upstream, 0, bytemuck::bytes_of(&CineUniform { bloom: [u.bloom[0], 1.0, 0.0, 0.0], ..u }));
        queue.write_buffer(&self.photo, 0, bytemuck::bytes_of(&photo.copied().unwrap_or_default()));
        if let Some(c) = &self.camera {
            // a change of model bakes the table again (its keys are the model's).
            if c.on.swap(camera, std::sync::atomic::Ordering::Relaxed) != camera {
                *self.last.lock().unwrap() = None;
            }
        }
        let mut last = self.last.lock().unwrap();
        if !grade::lut_needs_update(last.as_ref(), &w) {
            return false;
        }
        let lut = grade::blend_luts(if camera { &self.cam_keys } else { &self.keys }, &w);
        let n = grade::LUT_SIZE as u32;
        queue.write_texture(
            wgpu::TexelCopyTextureInfo { texture: &self.lut, mip_level: 0, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All },
            &lut_bytes(&lut),
            wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(n * 8), rows_per_image: Some(n) },
            wgpu::Extent3d { width: n, height: n, depth_or_array_layers: n },
        );
        *last = Some(w);
        self.uploads.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        true
    }

    /// The weights the table in use was baked for (None before the first frame).
    pub fn weights(&self) -> Option<[f64; grade::KEY_COUNT]> {
        *self.last.lock().unwrap()
    }

    /// How many times the table has been baked and uploaded.
    pub fn uploads(&self) -> u64 {
        self.uploads.load(std::sync::atomic::Ordering::Relaxed)
    }

    /// Bytes of its table and uniforms (and the camera model's meter and grid).
    pub fn bytes(&self) -> u64 {
        let n = grade::LUT_SIZE as u64;
        let cam = self.camera.as_ref().and_then(|c| c.sized.lock().unwrap().as_ref().map(|t| t.bytes)).unwrap_or(0);
        n * n * n * 8 + self.uniform.size() + self.uniform_upstream.size() + self.photo.size() + cam
    }
}

#[cfg(test)]
#[path = "cine_portal_tests.rs"]
mod cine_portal_tests;

#[cfg(test)]
mod tests {
    use super::*;

    /// `--sunlit-meter` hands the meter the hour's day share (none at night) and moves nothing
    /// else in the uniform; its band holds a sunlit dark asphalt and keeps a shaded pale wall out.
    #[test]
    fn the_sunlit_meter_moves_only_its_day_share() {
        let off = CineUniform::with_camera_bits(52.0, CAM_BIT_TONE | CAM_BIT_PRINT);
        let day = CineUniform::with_camera_bits(52.0, CAM_BIT_TONE | CAM_BIT_PRINT | CAM_BIT_SUNLIT);
        let night = CineUniform::with_camera_bits(-20.0, CAM_BIT_TONE | CAM_BIT_SUNLIT);
        assert_eq!(day.cam8[2], day_share(52.0) as f32);
        assert_eq!(day.cam8[2], 1.0, "a noon sun is full day");
        assert_eq!(night.cam8[2], 0.0, "no hold at night");
        assert_eq!(off.cam8[2], 0.0);
        let mut back = day;
        back.cam8[2] = 0.0;
        assert_eq!(back, off, "only cam8.z moves");
        // the play look at 12:30: sunlit asphalt -1.1 EV at the hour's exposure, a shaded pale wall about -2.3
        assert!(CAM_SUNLIT_EV[0] < -1.1 && CAM_SUNLIT_EV[0] > -2.3);
        assert!(CAM_SUNLIT_SHARE[0] < CAM_SUNLIT_SHARE[1]);
        assert_ne!(CAM_BITS_ALL & CAM_BIT_SUNLIT, 0);
        assert_eq!(CAM_BIT_SUNLIT & (CAM_BITS_ALL & !CAM_BIT_SUNLIT), 0, "its own bit");
    }

    /// `--shade-balance` hands the meter the hour's day share in `cam8.w` (none at night) and moves
    /// nothing else; its degree is the photograph's against the scene's, in log.
    #[test]
    fn the_shade_balance_moves_only_its_day_share() {
        let off = CineUniform::with_camera_bits(52.0, CAM_BIT_TONE | CAM_BIT_SUNLIT);
        let day = CineUniform::with_camera_bits(52.0, CAM_BIT_TONE | CAM_BIT_SUNLIT | CAM_BIT_SHADE_BAL);
        let night = CineUniform::with_camera_bits(-20.0, CAM_BIT_TONE | CAM_BIT_SHADE_BAL);
        assert_eq!(day.cam8[3], 1.0, "a noon sun is full day");
        assert_eq!(night.cam8[3], 0.0, "no balance at night");
        let mut back = day;
        back.cam8[3] = 0.0;
        assert_eq!(back, off, "only cam8.w moves");
        assert!((CAM_SHADE_BAL_DEGREE - 1.42f64.log2() / 2f64.log2()).abs() < 0.02);
        assert!(CAM_SHADE_BAL_EV[1] < CAM_SUNLIT_EV[0] - 0.1, "the shaded and sunlit bands do not overlap");
        assert!(CAM_SHADE_BAL_PX_EV[0] > CAM_SHADE_BAL_EV[0] && CAM_SHADE_BAL_PX_EV[1] < -1.1, "shaded asphalt takes it all, sunlit asphalt none");
        assert_ne!(CAM_BITS_ALL & CAM_BIT_SHADE_BAL, 0);
    }

    /// `--photo-meter` moves only the meter's key and lift, only by day, and draws the same shader text.
    #[test]
    fn photo_meter_moves_only_the_day_key() {
        let key = |u: &CineUniform| u.cam1[2] as f64;
        for alt in [-30.0, -9.0, -4.0, 0.0, 2.0, 10.0, 30.0, 70.0] {
            let off = CineUniform::with_camera_bits(alt, CAM_BIT_TONE | CAM_BIT_HUE);
            let on = CineUniform::with_camera_bits(alt, CAM_BIT_TONE | CAM_BIT_HUE | CAM_BIT_METER);
            let mut same = on;
            same.cam1[2] = off.cam1[2];
            same.cam0[2] = off.cam0[2];
            assert_eq!(bytemuck::bytes_of(&same), bytemuck::bytes_of(&off), "{alt} deg: only the key and the lift move");
            let lift = off.cam0[2] as f64 + (CAM_PHOTO_METER_LIFT_EV - camera_params(90.0).max_lift_ev) * day_share(alt);
            assert!((on.cam0[2] as f64 - lift).abs() < 1e-5, "{alt} deg: the lift {} against {lift}", on.cam0[2]);
            assert!(on.cam0[2] >= off.cam0[2], "{alt} deg: never less reach than the model's");
            let day = day_share(alt);
            let want = key(&off) + (CAM_PHOTO_METER_EV - camera_params(90.0).compensation_ev) * day * day;
            assert!((key(&on) - want).abs() < 1e-5, "{alt} deg: {} against {want}", key(&on));
            if day == 0.0 {
                assert_eq!(key(&on), key(&off), "{alt} deg: the night keeps its key");
                assert_eq!(on.cam0[2], off.cam0[2], "{alt} deg: the night keeps its lift");
            }
        }
        // by day it is the photo key, brighter than the model's
        let noon = CineUniform::with_camera_bits(70.0, CAM_BIT_TONE | CAM_BIT_METER);
        assert!((key(&noon) - CAM_PHOTO_METER_EV).abs() < 1e-5);
        assert!(CAM_PHOTO_METER_EV > camera_params(70.0).compensation_ev);
        // continuous in the sun's altitude
        let mut prev = photo_meter_compensation(-20.0, CAM_PHOTO_METER_EV);
        for i in 1..=400 {
            let c = photo_meter_compensation(-20.0 + i as f64 * 0.1, CAM_PHOTO_METER_EV);
            assert!((c - prev).abs() < 0.05, "a step of {} EV at {} deg", c - prev, -20.0 + i as f64 * 0.1);
            prev = c;
        }
        // the shaders are the same text with it
        for bits in [CAM_BIT_TONE | CAM_BIT_HUE, CAM_BITS_ALL & !(CAM_BIT_METER | CAM_BIT_CHROMA)] {
            let text = |b: u32| {
                let f = crate::look::ShaderFeatures { cinematic: true, camera: true, camera_bits: b, ..crate::look::ShaderFeatures::NONE };
                crate::look::with_shader_features(f, || (shader_source(), camera_compute_source()))
            };
            assert_eq!(text(bits), text(bits | CAM_BIT_METER), "the shader text with --photo-meter");
            assert_eq!(text(bits), text(bits | CAM_BIT_CHROMA), "the shader text with --camera-chroma (a uniform only)");
        }
        assert_eq!(CAM_BITS_ALL & CAM_BIT_METER, CAM_BIT_METER);
        assert_eq!(CAM_BITS_ALL & CAM_BIT_CHROMA, CAM_BIT_CHROMA);
        assert!(CAM_HUE_CHROMA > 1.0 && CAM_HUE_CHROMA <= wb_preset_sat(&[0.0, 0.0, 0.0, 0.0, 1.0, 0.0]).max(1.18), "a camera profile's gain, not past the per-channel curve's");
    }
    use wgpu::naga;

    /// (`--wb-high-sun`) a high sun's warmth is taken out, a low sun's kept as before.
    #[test]
    fn the_white_balance_neutralises_a_high_sun_and_keeps_a_low_ones_warmth() {
        let day = CAM_WB_DEGREE[1][0];
        for alt in [-5.0, 5.0, 15.0, 25.0, 30.0] {
            assert_eq!(wb_warm_degree(alt, true), day, "{alt}");
        }
        for alt in [50.0, 65.0, 80.0] {
            assert!((wb_warm_degree(alt, true) - CAM_WB_HIGH_SUN_DEGREE).abs() < 1e-12, "{alt}");
        }
        let mut last = day;
        for i in 0..=40 {
            let w = wb_warm_degree(30.0 + i as f64 * 0.5, true);
            assert!(w >= last && w <= CAM_WB_HIGH_SUN_DEGREE, "monotone");
            last = w;
        }
        // the switch off: the day's degree at every altitude
        for alt in [10.0, 40.0, 65.0] {
            assert_eq!(wb_warm_degree(alt, false), day);
        }
        // the uniform at a noon sun carries it (with the process's switch on)
        if eo_look::features::daylight().wb_high_sun {
            let u = CineUniform::with_camera_bits(65.0, CAM_BIT_WB);
            assert!((u.cam6[0] as f64 - CAM_WB_HIGH_SUN_DEGREE).abs() < 1e-3, "{:?}", u.cam6);
        }
    }

    /// Blender 5.3 OCIO Linear Rec.709 -> sRGB, AgX, Look None. Neutral
    /// steps must stay ordered and warm and cool samples must keep their hue.
    #[test]
    fn interior_daylight_gpu_room_agx() {
        let mut src = crate::wgsl!("agx_fit.wgsl").to_owned();
        src += r#"
@group(0) @binding(0) var<storage, read_write> results: array<vec4f>;
@compute @workgroup_size(1)
fn furnace(@builtin(global_invocation_id) id: vec3u) {
    let swatch = array(vec3f(.18), vec3f(.65,.29,.12), vec3f(.1,.17,.32),
                       vec3f(.8,.85,1.), vec3f(2.1,1.9,.83), vec3f(4.), vec3f(.01));
    let ramp = .18 * exp2(-11. + 19. * f32(id.x) / 511.);
    results[2u * id.x] = vec4f(agx_linear(swatch[id.x % 7u]), 1.);
    results[2u * id.x + 1u] = vec4f(agx_linear(vec3f(ramp)), 1.);
}
"#;
        let Some(rows) = crate::metal_energy_tests::read_grid(src, 512, 1) else { return };
        let samples = [
            [0.46132; 3], [0.72770, 0.55249, 0.41405], [0.35020, 0.46261, 0.58904],
            [0.73963, 0.75017, 0.77116], [0.85986, 0.84014, 0.76278], [0.91367; 3], [0.07250; 3],
        ];
        for (row, expected) in rows.iter().zip(samples) {
            for (&linear, s) in row.iter().zip(expected) {
                let display = if linear <= 0.0031308 { 12.92 * linear } else { 1.055 * linear.powf(1. / 2.4) - 0.055 };
                assert!((display - s).abs() < 3. / 255., "{display} vs {s}");
            }
        }
        assert!(rows.windows(2).all(|p| p[0][4] <= p[1][4] + 1e-6));
        assert!(rows[0][4] < 1e-5 && rows.last().unwrap()[4] > 0.999);
    }

    #[test]
    fn the_shader_validates_and_its_uniform_matches() {
        // (with photo mode's bloom test compiled in and out: `SF_PHOTO_MODE`)
        for photo_mode in [true, false] {
            let f = crate::look::ShaderFeatures { photo_mode, ..crate::look::ShaderFeatures::ALL };
            crate::look::with_shader_features(f, || {
                let src = shader_source();
                assert!(src.contains(&format!("const SF_PHOTO_MODE: bool = {photo_mode};")));
                let module = naga::front::wgsl::parse_str(&src).unwrap_or_else(|e| panic!("look_cine.wgsl: {}", e.emit_to_string(&src)));
                naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all()).validate(&module).expect("look_cine.wgsl validates");
                let (_, ty) = module.types.iter().find(|(_, t)| t.name.as_deref() == Some("Cine")).expect("Cine struct");
                let naga::TypeInner::Struct { span, .. } = &ty.inner else { panic!("Cine is a struct") };
                assert_eq!(*span as usize, std::mem::size_of::<CineUniform>());
                for entry in ["photo_vs", "cine_fs"] {
                    assert!(module.entry_points.iter().any(|e| e.name == entry), "{entry}");
                }
            });
        }
    }

    /// Film grain is added after temporal filtering. The camera has no material
    /// mask here, so clear water omits it across the frame and keeps display dither.
    #[test]
    fn clear_water_camera_omits_grain_and_keeps_display_dither() {
        for photoreal in [false, true] {
            for clear_water in [false, true] {
                let f = crate::look::ShaderFeatures { cinematic: true, camera: true, photoreal, clear_water, ..crate::look::ShaderFeatures::ALL };
                let src = crate::look::with_shader_features(f, shader_source);
                let camera = src.split_once("fn cine_camera(").expect("camera compiled in").1;
                assert_eq!(camera.contains("cine.cam2.x"), !clear_water);
                assert_eq!(camera.contains("cam_grain_photoreal("), photoreal && !clear_water);
                assert_eq!(camera.contains("cam_grain_filmic("), !photoreal && !clear_water);
                assert!(camera.contains("d = display_dither(d, pos);"));
                let dither = src.split_once("fn display_dither(").unwrap().1.split_once("\n}").unwrap().0;
                assert!(dither.contains("hash(pos, look.post2.w)"));
                assert!(dither.contains("hash(pos.yx * 1.31, look.post2.w + 3.7)"));
                let module = naga::front::wgsl::parse_str(&src).unwrap_or_else(|e| panic!("{}", e.emit_to_string(&src)));
                naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all()).validate(&module).expect("camera validates");
            }
        }
    }

    /// The radiance probe reads back under the cinematic look: the pass's copy
    /// of the encoding is look_camera.wgsl's, with eo-look's numbers, and it
    /// runs before the camera model, the bloom and the grade.
    #[test]
    fn the_probe_reads_back_under_the_cinematic_look() {
        let body = |src: &str, name: &str| {
            let at = src.find(&format!("fn {name}(")).unwrap_or_else(|| panic!("{name}"));
            let open = at + src[at..].find('{').unwrap();
            src[open..open + src[open..].find('}').unwrap()].to_string()
        };
        let cine = crate::wgsl!("look_cine.wgsl");
        assert_eq!(body(cine, "cn_probe_encode"), body(crate::wgsl!("look_camera.wgsl"), "cam_probe_encode"), "one encoding");
        let expr = format!("+ {:.1}) / {:.1}", -eo_look::probe::LOG2_MIN, eo_look::probe::LOG2_SPAN);
        assert!(body(cine, "cn_probe_encode").contains(&expr), "eo-look's span: {expr}");
        let fs = &cine[cine.find("fn cine_fs(").unwrap()..];
        let probe = fs.find("look.ao_params.z > 9.5").expect("the probe's early out");
        for later in ["cine_camera(", "bloom_tex", "cine_lut"] {
            assert!(fs.find(later).is_some_and(|at| at > probe), "the probe returns before {later}");
        }
    }

    /// A colour of luminance `y` (scene, exposed) with the chromaticity of `c`.
    fn at_luma(c: [f64; 3], y: f64) -> [f64; 3] {
        let l = luma(c);
        c.map(|v| v * y / l)
    }

    fn srgb8(c: [f64; 3]) -> [f64; 3] {
        c.map(|v| 255.0 * if v <= 0.0031308 { 12.92 * v } else { 1.055 * v.powf(1.0 / 2.4) - 0.055 })
    }

    fn hue_deg(c: [f64; 3]) -> f64 {
        let l = oklab(c);
        l[2].atan2(l[1]).to_degrees()
    }

    fn chroma(c: [f64; 3]) -> f64 {
        let l = oklab(c);
        l[1].hypot(l[2])
    }

    /// (`--camera-hue`) the diagnosis it fixes: the per-channel curve multiplies a
    /// shade's log chroma (blue/red 1.15 two stops under grey: open-sky shade on
    /// asphalt) by well over 1.5, the navy shade of the play look.
    #[test]
    fn the_per_channel_curve_inflates_shade_chroma() {
        let shade = at_luma([1.0, 1.04, 1.15], 0.18 * 0.25);
        let d = agx_per_channel(shade, CAM_TOE[0]);
        let gain = (d[2] / d[0]).ln() / 1.15f64.ln();
        assert!(gain > 1.6, "the per-channel curve's log chroma gain at -2 EV: {gain:.2}");
        let h = hue_tone(shade, CAM_TOE[0]);
        assert!(((h[2] / h[0]) / 1.15 - 1.0).abs() < 0.01, "the hue curve keeps the scene's 1.15: {:.3}", h[2] / h[0]);
    }

    /// The CPU port of `cam_agx` puts greys where `CAM_CONTRAST` documents the
    /// shader does: -3 EV at sRGB 31, grey at 127, +2 EV at 201.
    #[test]
    fn the_cpu_curve_matches_the_documented_greys() {
        for (ev, want) in [(-3.0, 31.0), (0.0, 127.0), (2.0, 201.0)] {
            let got = srgb8(agx_per_channel([0.18 * 2f64.powf(ev); 3], CAM_TOE[0]))[1];
            assert!((got - want).abs() < 4.0, "{ev} EV: sRGB {got:.1}, documented {want}");
        }
    }

    /// (`--camera-hue`) a grey lands where the per-channel curve puts it, from the deep
    /// shadows to past white (metering and exposure do not move).
    #[test]
    fn hue_tone_greys_match_the_per_channel_curve() {
        for lo in [CAM_TOE[0], CAM_PRINT_TOE_DAY] {
            for i in 0..=32 {
                let ev = -10.0 + 0.5 * i as f64;
                let y = 0.18 * 2f64.powf(ev);
                let (a, h) = (srgb8(agx_per_channel([y; 3], lo)), srgb8(hue_tone([y; 3], lo)));
                for c in 0..3 {
                    assert!((a[c] - h[c]).abs() < 0.5, "{ev} EV (toe {lo}): {a:?} vs {h:?}");
                }
            }
        }
    }

    /// (`--camera-hue`) under the knee a colour keeps its scene chromaticity (its
    /// channels' ratios and its Oklab hue), wherever the display gamut leaves it be.
    #[test]
    fn hue_tone_keeps_chromaticity_below_the_knee() {
        for c in [[1.0, 1.0, 0.6], [1.0, 0.95, 0.85], [1.0, 1.04, 1.15], [1.0, 1.12, 1.6], [0.55, 1.0, 0.45], [1.0, 0.45, 0.3]] {
            for i in 0..=16 {
                let ev = -6.0 + 0.5 * i as f64;
                let x = at_luma(c, 0.18 * 2f64.powf(ev));
                let d = hue_tone(x, CAM_TOE[0]);
                if d.iter().cloned().fold(0.0, f64::max) > CAM_TONE_GAMUT[0] {
                    continue; // the gamut's soft edge takes it (its own test)
                }
                for k in [0, 2] {
                    let (want, got) = (x[k] / x[1], d[k] / d[1]);
                    assert!((got / want - 1.0).abs() < 0.01, "{c:?} at {ev} EV: channel {k} ratio {got:.4} vs {want:.4}");
                }
                assert!((hue_deg(d) - hue_deg(x)).abs() < 0.5, "{c:?} at {ev} EV: hue {:.2} vs {:.2}", hue_deg(d), hue_deg(x));
            }
        }
    }

    /// (`--camera-hue`) over the knee a colour runs to white along its own hue:
    /// its Oklab chroma over lightness never rises, it is white by `CAM_HUE_EV[1]`,
    /// and its hue holds while it has any colour.
    #[test]
    fn hue_tone_runs_to_white_on_its_hue() {
        for c in [[1.0, 0.55, 0.25], [0.5, 1.0, 0.4], [0.45, 0.7, 1.0], [1.0, 0.3, 0.6]] {
            let mut last = f64::INFINITY;
            for i in 0..=24 {
                let ev = CAM_HUE_EV[0] + 0.25 * i as f64;
                let x = at_luma(c, 0.18 * 2f64.powf(ev));
                let d = hue_tone(x, CAM_TOE[0]);
                let lab = oklab(d);
                let cl = chroma(d) / lab[0].max(1e-9);
                assert!(cl <= last + 1e-6, "{c:?}: C/L rose at {ev} EV ({cl:.4} after {last:.4})");
                last = cl;
                if chroma(d) > 0.02 {
                    let dh = (hue_deg(d) - hue_deg(x) + 540.0) % 360.0 - 180.0;
                    assert!(dh.abs() < 2.0, "{c:?} at {ev} EV: hue moved {dh:.2} deg");
                }
                if ev >= CAM_HUE_EV[1] {
                    assert!(chroma(d) < 0.01, "{c:?} at {ev} EV: still coloured ({:.3})", chroma(d));
                }
            }
        }
    }

    /// (`--camera-hue`) brighter in the scene is never darker on the display, and
    /// nothing leaves the display's range or comes out NaN.
    #[test]
    fn hue_tone_is_monotone_and_in_gamut() {
        let mut seed = 0x9e37_79b9_u32;
        let mut rnd = || {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            seed as f64 / u32::MAX as f64
        };
        for _ in 0..400 {
            let c = [rnd() + 0.02, rnd() + 0.02, rnd() + 0.02];
            let mut last = -1.0;
            for i in 0..=40 {
                let ev = -12.0 + 0.5 * i as f64;
                let d = hue_tone(at_luma(c, 0.18 * 2f64.powf(ev)), CAM_TOE[0]);
                assert!(d.iter().all(|v| v.is_finite() && (0.0..=1.0).contains(v)), "{c:?} at {ev} EV: {d:?}");
                let l = luma(d);
                assert!(l >= last - 1e-9, "{c:?}: display luminance fell at {ev} EV ({l} after {last})");
                last = l;
            }
        }
    }

    /// (`--camera-hue`) no saturation is added after the curve: the grade keys' and
    /// the hour preset's are 1, their balances kept.
    #[test]
    fn hue_keys_add_no_saturation() {
        for k in CAM_TONE_GRADE_KEYS.iter().map(show_key).map(|k| hue_key(&k)) {
            assert_eq!((k.sat_shadow, k.sat_highlight), (1.0, 1.0), "{}", k.name);
            assert_eq!(k.shadow_balance, CAM_SHOW_BALANCE[0]);
        }
    }

    /// The sky's effects (sky_fx.wgsl, with the lamp glare) compose and validate
    /// with the look compiled in and out.
    #[test]
    fn the_glare_shader_validates_with_and_without_the_look() {
        for cinematic in [false, true] {
            let f = crate::look::ShaderFeatures { cinematic, ..crate::look::ShaderFeatures::NONE };
            crate::look::with_shader_features(f, || {
                let src = format!("{}\n{}", crate::look::look_common_source(), crate::wgsl!("sky_fx.wgsl"));
                let module = naga::front::wgsl::parse_str(&src).unwrap_or_else(|e| panic!("sky_fx.wgsl: {}", e.emit_to_string(&src)));
                naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all()).validate(&module).expect("sky_fx.wgsl validates");
                assert!(module.entry_points.iter().any(|e| e.name == "glare_vs") && module.entry_points.iter().any(|e| e.name == "glare_fs"));
            });
        }
        // the glare's parameters carry the look's mark (a negative w) and scale with the frame.
        let g = crate::sky::glare_params(1080);
        assert!(g[3] < 0.0 && (g[1] as f64 - grade::CINE_GLARE_LENGTH_PX).abs() < 1e-4);
        assert!((crate::sky::glare_params(540)[1] - g[1] * 0.5).abs() < 1e-4);
    }

    #[test]
    fn anamorphic_lens_tracks_camera_and_visible_sources() {
        use crate::look::{self, LookOptions, LookProfile, ShaderFeatures};
        use wgpu::naga;
        for (camera, enabled, flare) in [(false, true, true), (true, false, true), (true, true, false), (true, true, true)] {
            let mut o = LookOptions { look: LookProfile::Cinematic, anamorphic: enabled, ..Default::default() };
            o.sky.cine_camera = camera;
            o.sky.cam_bits = if flare { CAM_BITS_ALL } else { CAM_BITS_ALL & !(CAM_BIT_FLARE | CAM_BIT_ANAMORPHIC) };
            let f = ShaderFeatures::of(&o, false, false, false);
            assert_eq!(f.anamorphic, enabled && camera);
            let src = look::with_shader_features(f, shader_source);
            let meter = look::with_shader_features(f, camera_compute_source);
            assert_eq!(meter.contains("centre += moment"), enabled && camera && flare);
            let compute = naga::front::wgsl::parse_str(&meter).unwrap_or_else(|e| panic!("{}", e.emit_to_string(&meter)));
            naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
                .validate(&compute)
                .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&meter)));
            assert_eq!(src.contains("fn anamorphic_streak("), enabled && camera && flare);
            assert_eq!(src.contains("0.625 * cos(th)"), enabled && camera);
            assert_eq!(src.contains("var<storage, read> cam_stars"), camera && flare);
            let m = naga::front::wgsl::parse_str(&src).unwrap_or_else(|e| panic!("{}", e.emit_to_string(&src)));
            naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
                .validate(&m)
                .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&src)));
        }
    }

    /// (`--cine-camera`) the post pass with the model compiled in, the meter's
    /// passes and the bloom with and without it validate; the uniform and the
    /// state match their WGSL structs.
    #[test]
    fn the_camera_models_shaders_validate() {
        let validate = |name: &str, src: &str| {
            let module = naga::front::wgsl::parse_str(src).unwrap_or_else(|e| panic!("{name}: {}", e.emit_to_string(src)));
            naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all()).validate(&module).unwrap_or_else(|e| panic!("{name}: {e:?}"));
            module
        };
        for bits in [0, CAM_BIT_TONE, CAM_BIT_WB, CAM_BIT_HALATION, CAM_BIT_SHARPEN, CAM_BIT_FLARE, CAM_BIT_ANAMORPHIC, CAM_BIT_ADAPT_GLARE, CAM_BIT_RESOLVE, CAM_BIT_PRINT, CAM_BIT_HUE, CAM_BITS_ALL, CAM_BITS_ALL | CAM_BIT_ADAPT_GLARE] {
        let on = crate::look::ShaderFeatures { cinematic: true, camera: true, camera_bits: bits, ..crate::look::ShaderFeatures::NONE };
        crate::look::with_shader_features(on, || {
            let m = validate("look_cine.wgsl + camera", &shader_source());
            let (_, ty) = m.types.iter().find(|(_, t)| t.name.as_deref() == Some("Cine")).expect("Cine struct");
            let naga::TypeInner::Struct { span, .. } = &ty.inner else { panic!("Cine is a struct") };
            assert_eq!(*span as usize, std::mem::size_of::<CineUniform>());
            let (_, ty) = m.types.iter().find(|(_, t)| t.name.as_deref() == Some("CamState")).expect("CamState struct");
            let naga::TypeInner::Struct { span, .. } = &ty.inner else { panic!("CamState is a struct") };
            assert_eq!(*span as u64, CAM_STATE_BYTES, "the state buffer's size");
            let c = validate("cine_camera.wgsl", &camera_compute_source());
            for entry in ["cam_build", "cam_adapt", "cam_blur"] {
                assert!(c.entry_points.iter().any(|e| e.name == entry), "{entry}");
            }
            // the resolve leaves the distances in its alpha for the depth of field.
            // (with the escalators' step motion in front, as sky.rs `resolve_source`: the raw
            // resolve calls `esc_prev_point` inside its `sf:ESCALATORS` blocks)
            let r = format!("{}\n{}\n{}", crate::look::look_common_source(), crate::escalators::wgsl_motion(), crate::wgsl!("sky_resolve.wgsl"));
            assert!(r.contains("const SF_CAMERA: bool = true;"));
            // (`--camera-resolve`) its resolve follows its bit.
            assert!(r.contains(&format!("const SF_CAM_RESOLVE: bool = {};", bits & CAM_BIT_RESOLVE != 0)));
            validate("sky_resolve.wgsl + camera", &r);
            // (round 2) each later feature's switch follows its bit, in the pass, the meter and the bloom.
            let post = shader_source();
            assert!(post.contains(&format!("const SF_CAM_TONE: bool = {};", bits & CAM_BIT_TONE != 0)));
            assert!(post.contains(&format!("const SF_CAM_WB: bool = {};", bits & CAM_BIT_WB != 0)));
            assert!(post.contains(&format!("const SF_CAM_HALATION: bool = {};", bits & CAM_BIT_HALATION != 0)));
            assert!(camera_compute_source().contains(&format!("const SF_CAM_WB: bool = {};", bits & CAM_BIT_WB != 0)));
            assert!(post.contains(&format!("const SF_CAM_SHARPEN: bool = {};", bits & CAM_BIT_SHARPEN != 0)));
            assert!(post.contains(&format!("const SF_CAM_FLARE: bool = {};", bits & CAM_BIT_FLARE != 0)));
            assert!(post.contains(&format!("const SF_CAM_ANAMORPHIC: bool = {};", bits & CAM_BIT_ANAMORPHIC != 0)));
            assert!(post.contains(&format!("const SF_CAM_ADAPT_GLARE: bool = {};", bits & CAM_BIT_ADAPT_GLARE != 0)));
            assert!(post.contains(&format!("const SF_CAM_PRINT: bool = {};", bits & CAM_BIT_PRINT != 0)));
            assert!(post.contains(&format!("const SF_CAM_HUE: bool = {};", bits & CAM_BIT_HUE != 0)));
            // (`--lens-flare` / `--anamorphic-lens` / `--adapt-glare`) the source list is bound in the meter and the pass only with any of these bits.
            let flare = bits & (CAM_BIT_FLARE | CAM_BIT_ANAMORPHIC | CAM_BIT_ADAPT_GLARE) != 0;
            assert_eq!(post.contains("var<storage, read> cam_stars"), flare);
            assert_eq!(camera_compute_source().contains("var<storage, read_write> cam_stars"), flare);
            assert_eq!(post.contains("fn cam_adapt_glare_stars("), bits & CAM_BIT_ADAPT_GLARE != 0);
            // (`--one-camera`, CA1) the pass and the meter validate with it on as well.
            let off = crate::one_camera::wgsl(false);
            assert!(post.contains(&off) && camera_compute_source().contains(&off));
            validate("look_cine.wgsl + camera, --one-camera", &post.replace(&off, &crate::one_camera::wgsl(true)));
            validate("cine_camera.wgsl, --one-camera", &camera_compute_source().replace(&off, &crate::one_camera::wgsl(true)));
            // (`--sensor-noise`, with `--one-camera`) and with the sensor's noise on as well.
            let sn_off = crate::sensor_noise::wgsl(false);
            assert!(post.contains(&sn_off));
            validate("look_cine.wgsl + camera, --one-camera --sensor-noise", &post.replace(&off, &crate::one_camera::wgsl(true)).replace(&sn_off, &crate::sensor_noise::wgsl(true)));
            // (`--camera-colour`) and with the camera's colour rendering on.
            let cc_off = crate::camera_colour::wgsl(false);
            assert!(post.contains(&cc_off));
            validate("look_cine.wgsl + camera, --camera-colour", &post.replace(&cc_off, &crate::camera_colour::wgsl(true)));
            // (`--camera-curve`) and with the display tone curve on as well.
            let cu_off = crate::camera_curve::wgsl(false);
            assert!(post.contains(&cu_off));
            validate("look_cine.wgsl + camera, --camera-colour --camera-curve", &post.replace(&cc_off, &crate::camera_colour::wgsl(true)).replace(&cu_off, &crate::camera_curve::wgsl(true)));
            let src = format!("{}\n{}\n{}", crate::wgsl!("sky_common.wgsl"), bloom_wgsl(true), crate::wgsl!("sky_bloom.wgsl"));
            assert!(src.contains(&format!("const SF_CAM_HALATION: bool = {};", bits & CAM_BIT_HALATION != 0)));
            validate("sky_bloom.wgsl + camera", &src);
        });
        }
        for camera in [false, true] {
            let src = format!("{}\n{}\n{}", crate::wgsl!("sky_common.wgsl"), bloom_wgsl(camera), crate::wgsl!("sky_bloom.wgsl"));
            validate("sky_bloom.wgsl", &src);
        }
        // compiled out: the stub, and none of the model's bindings.
        crate::look::with_shader_features(crate::look::ShaderFeatures { cinematic: true, ..crate::look::ShaderFeatures::NONE }, || {
            let src = shader_source();
            assert!(!src.contains("cam_state") && !src.contains("cam_grid"));
            validate("look_cine.wgsl", &src);
        });
    }

    /// (`--cine-camera`) the bloom's levels sum to 1 and lean to the inner levels; the
    /// parameters move from the night's to the day's over the sun's altitude.
    #[test]
    fn the_camera_models_terms_hold() {
        let w = bloom_level_weights();
        assert!((w.iter().sum::<f32>() - 1.0).abs() < 1e-5);
        assert!(w.windows(2).all(|p| p[0] >= p[1]));
        let (n, d) = (camera_params(-20.0), camera_params(30.0));
        assert!(n.shadow_contrast > d.shadow_contrast && n.max_lift_ev < d.max_lift_ev && n.window[0] > d.window[0]);
        assert!(n.compensation_ev < d.compensation_ev);
        // the night keeps more of its shadows' depth, gives its lamps more room and raises less detail.
        assert!(n.shadow_room_ev > d.shadow_room_ev && n.highlight_room_ev > d.highlight_room_ev && n.detail < d.detail);
        for p in [n, d] {
            assert!(p.shadow_contrast > 0.5 && p.shadow_contrast <= 1.0 && p.highlight_contrast > 0.5 && p.highlight_contrast <= 1.0);
            assert!(p.detail >= 1.0 && p.detail < 1.5);
        }
        assert_eq!(camera_params(f64::NAN), d);
        let u = CineUniform::with_camera(30.0);
        assert_eq!(u.cam0[3], 1.0);
        assert_eq!(u.cam3[2], d.detail as f32);
        assert_eq!(u.cam2[3], CAM_LATERAL_CA as f32);
        assert!(CAM_RANGE_SHARE[0] < 0.1 && CAM_RANGE_SHARE[1] > 0.9 && CAM_TOP_SHARE > CAM_RANGE_SHARE[1]);
        assert_eq!(CineUniform::new().cam0[3], 0.0);
        // the night pushes its highlights and shows more grain; the day only compresses
        // them over a knee, and cuts a sunlit frame little.
        assert!(n.highlight_expand > 1.0 && d.highlight_expand == 1.0);
        assert!(d.knee_ev > n.knee_ev && d.knee_ev < d.highlight_room_ev && n.top_ev > n.highlight_room_ev);
        assert!(n.grain > d.grain && n.max_cut_ev > d.max_cut_ev);
        // the lens opens up at night (a shallower focus), stops down by day.
        assert!(n.f_number < d.f_number && n.f_number >= 1.4 && d.f_number <= 8.0);
        assert_eq!(u.cam4[3], d.f_number as f32);
        assert_eq!(u.cam3[3], d.knee_ev as f32);
        assert_eq!(u.cam4[2], CAM_GLARE_VEIL as f32);
    }

    /// (`--cine-camera`) the camera's response passes through middle grey with the
    /// mid-tones' contrast, rises everywhere, and rolls the shadows off slowly
    /// (a long toe, not a crush): 6 EV under grey lands about where 4.1 EV under
    /// would at the mid-tones' contrast (sRGB 6, not 0).
    #[test]
    fn the_camera_models_toe_is_long() {
        assert!(tone_log(0.0).abs() < 1e-9);
        let slope = |u: f64| (tone_log(u + 1e-4) - tone_log(u - 1e-4)) / 2e-4;
        assert!((slope(0.0) - CAM_CONTRAST).abs() < 0.01, "{}", slope(0.0));
        assert!((slope(-2.0) - CAM_CONTRAST).abs() < 0.1, "{}", slope(-2.0));
        assert!((slope(4.0) - CAM_CONTRAST).abs() < 0.01);
        assert!((slope(-9.0) - CAM_TOE[0]).abs() < 0.02);
        let mut last = f64::NEG_INFINITY;
        for i in -120..80 {
            let v = tone_log(i as f64 * 0.1);
            assert!(v > last);
            last = v;
        }
        assert!(tone_log(-6.0) > -6.0 && tone_log(-6.0) < -4.0, "{}", tone_log(-6.0));
        assert!(tone_log(-1.0) < -1.0);
    }

    /// (`--camera-print`) by day the deep shadows run to a print's black (the toe's
    /// slope near the mid-tones' contrast: 6 EV under grey a stop and more deeper than
    /// the long toe), the mid-shadows (2 EV under) within a tenth of a stop of the
    /// model's, the night's toe the model's; the detail is raised and the veiling floor
    /// gone by day only; without the bit the uniform is the model's.
    #[test]
    fn the_camera_print_deepens_the_days_black_only() {
        let (day, night) = (print_toe(30.0), print_toe(-20.0));
        assert!((day - CAM_PRINT_TOE_DAY).abs() < 1e-9 && (night - CAM_TOE[0]).abs() < 1e-9);
        assert!(tone_log_at(0.0, day).abs() < 1e-9 && (tone_log_at(-3.0, CAM_TOE[0]) - tone_log(-3.0)).abs() < 1e-12);
        assert!(tone_log_at(-6.0, day) < tone_log(-6.0) - 0.9, "{} {}", tone_log_at(-6.0, day), tone_log(-6.0));
        assert!((tone_log_at(-2.0, day) - tone_log(-2.0)).abs() < 0.1);
        let mut last = f64::NEG_INFINITY;
        for i in -120..80 {
            let v = tone_log_at(i as f64 * 0.1, day);
            assert!(v > last);
            last = v;
        }
        let base = CineUniform::with_camera_bits(30.0, CAM_BIT_TONE);
        let (pd, pn) = (CineUniform::with_camera_bits(30.0, CAM_BIT_TONE | CAM_BIT_PRINT), CineUniform::with_camera_bits(-20.0, CAM_BIT_TONE | CAM_BIT_PRINT));
        assert_eq!(base.cam8, [0.0; 4]);
        assert_eq!(pd.cam8, [day as f32, toe_offset_at(day) as f32, 0.0, 0.0]);
        assert_eq!((pd.cam3[2], pd.cam5[0]), (CAM_PRINT_DETAIL_DAY as f32, 0.0));
        let n0 = CineUniform::with_camera_bits(-20.0, CAM_BIT_TONE);
        assert_eq!((pn.cam3, pn.cam5), (n0.cam3, n0.cam5));
        assert_eq!(pn.cam8[0], CAM_TOE[0] as f32);
        assert_eq!(CineUniform { cam8: [0.0; 4], cam3: base.cam3, cam5: base.cam5, ..pd }, base);
        // the golden keys' shadows neutral, every other key and term as they were.
        for k in CAM_TONE_GRADE_KEYS.iter().chain(CAM_GRADE_KEYS.iter()) {
            let p = print_key(k);
            if k.name.contains("golden") {
                assert_eq!(p.shadow_balance, [1.0; 3]);
                assert_eq!(grade::GradeKey { shadow_balance: k.shadow_balance, ..p }, *k);
            } else {
                assert_eq!(p, *k);
            }
        }
        assert_eq!(CAM_GRADE_KEYS.iter().filter(|k| k.name.contains("golden")).count(), 2);
    }

    /// (`--cine-camera`) the camera's grade leaves the toe to the curve (a dark
    /// grey is not crushed by the key's S-curve), keeps black and white, and keeps
    /// the golden hour's warm highlight balance off a blue sky but not off a sunlit wall.
    #[test]
    fn the_camera_grade_spares_the_toe_and_the_sky() {
        let night = &CAM_GRADE_KEYS[0];
        let dark = [0.05, 0.05, 0.05];
        let g = cam_grade(dark, night);
        let y = 0.2126 * g[0] + 0.7152 * g[1] + 0.0722 * g[2];
        assert!(y > 0.044, "{g:?}");
        let crushed = grade::grade(dark, night);
        assert!(y > 0.2126 * crushed[0] + 0.7152 * crushed[1] + 0.0722 * crushed[2]);
        for k in &CAM_GRADE_KEYS {
            assert!(cam_grade([0.0; 3], k).iter().all(|v| v.abs() < 1e-9));
        }
        let pm = &CAM_GRADE_KEYS[3];
        let sky = [0.62, 0.72, 0.86];
        let wall = [0.80, 0.70, 0.58];
        assert!(sky_share(sky) > 0.9 && sky_share(wall) == 0.0);
        let gs = cam_grade(sky, pm);
        let warm = grade::grade(sky, &grade::GradeKey { contrast: 1.0, ..*pm });
        assert!(gs[2] - gs[0] > warm[2] - warm[0], "{gs:?} {warm:?}");
        assert_eq!(cam_bake_lut(pm).len(), grade::LUT_SIZE.pow(3));
    }

    /// (`--camera-tone`) the gamut's soft edge: a colour inside the knee and any grey are
    /// left alone; nothing passes 1; a golden highlight ramp through the hour's open grade
    /// keeps its hue's order and a rising red with no flat run at 1, where the model's
    /// clamped grade made one.
    #[test]
    fn the_camera_tone_gamut_keeps_hue_and_greys() {
        let [knee, lim, _] = CAM_TONE_GAMUT;
        assert!((gamut_knee(lim, knee, lim) - 1.0).abs() < 1e-9 && gamut_knee(0.5, knee, lim) == 0.5);
        for c in [[0.1, 0.4, 0.7], [0.79, 0.2, 0.05], [0.0, 0.0, 0.0]] {
            assert_eq!(gamut(c), c);
        }
        for v in [0.81, 0.9, 0.97, 1.0] {
            let g = gamut([v; 3]);
            assert!(g.iter().all(|x| (x - v).abs() < 1e-9), "{v} {g:?}");
        }
        let dec = |v: f64| if v <= 0.04045 { v / 12.92 } else { ((v + 0.055) / 1.055).powf(2.4) };
        let pm = &CAM_TONE_GRADE_KEYS[3];
        let (mut reds, mut plateau, mut base_plateau) = (Vec::new(), 0, 0);
        for i in 0..=60 {
            let t = 0.55 + 0.45 * i as f64 / 60.0;
            let d = [1.0, 0.86, 0.66].map(|v| v * t);
            let o = gamut(cam_grade_open(d, pm).map(dec));
            assert!(o.iter().all(|v| (0.0..=1.0).contains(v)), "{o:?}");
            assert!(o[0] >= o[1] - 1e-9 && o[1] >= o[2] - 1e-9, "the hue's order: {o:?}");
            reds.push(o[0]);
            plateau += (o[0] > 0.995 && o[2] < 0.9) as usize;
            let b = cam_grade(d, &CAM_GRADE_KEYS[3]);
            base_plateau += (b[0] > 0.999 && b[2] < 0.9) as usize;
        }
        assert!(reds.windows(2).all(|p| p[1] >= p[0] - 1e-9), "{reds:?}");
        assert_eq!(plateau, 0, "{reds:?}");
        assert!(base_plateau > 5, "the model's clamped grade plateaus: {base_plateau}");
    }

    /// (`--camera-tone`) the keys are the model's but for the day's neutral shadow balance;
    /// the open grade keeps the golden hour's warm balance nearer white than the model's.
    #[test]
    fn the_camera_tone_keys_keep_the_hours_look() {
        for i in [0, 1, 2, 3, 5] {
            assert_eq!(CAM_TONE_GRADE_KEYS[i], CAM_GRADE_KEYS[i]);
        }
        let day = &CAM_TONE_GRADE_KEYS[4];
        assert_eq!(day.shadow_balance, [1.0; 3]);
        assert_eq!(grade::GradeKey { shadow_balance: CAM_GRADE_KEYS[4].shadow_balance, name: CAM_GRADE_KEYS[4].name, ..*day }, CAM_GRADE_KEYS[4]);
        let pm = &CAM_TONE_GRADE_KEYS[3];
        let w = cam_grade_open([0.95, 0.95, 0.95], pm);
        let b = cam_grade([0.95, 0.95, 0.95], pm);
        assert!(w[0] - w[2] > b[0] - b[2], "{w:?} {b:?}");
        assert_eq!(cam_bake_lut_open(day).len(), grade::LUT_SIZE.pow(3));
        assert!(CAM_TONE_SHADE_SAT[0] == 1.0 && CAM_TONE_SHADE_SAT[1] < 1.0 && CAM_TONE_SHADE_SAT[1] > 0.4);
        assert!(CAM_TONE_SHADE_EV[0] < CAM_TONE_SHADE_EV[1] && CAM_TONE_SHADE_EV[1] <= 0.0);
    }

    /// (`--camera-tone`, `--camera-sharpen`, `--lens-flare`) the terms: the tone keeps the
    /// model's meter but for a lower highlights' room by day, a veil floor stronger at night,
    /// a lighter grain; each bit sets only its own uniform terms; the spikes' list and
    /// length hold.
    #[test]
    fn the_camera_later_terms_hold() {
        let (d, n) = (tone_params(30.0), tone_params(-20.0));
        let (d0, n0) = (camera_params(30.0), camera_params(-20.0));
        assert!(d.highlight_room_ev < d0.highlight_room_ev && (d.highlight_room_ev - CAM_TONE_HIGHLIGHT_ROOM_EV).abs() < 1e-9);
        assert_eq!(n.highlight_room_ev, n0.highlight_room_ev);
        assert_eq!((d.compensation_ev, d.max_lift_ev, d.shadow_contrast), (d0.compensation_ev, d0.max_lift_ev, d0.shadow_contrast));
        assert!(n.grain > d.grain && d.grain < d0.grain);
        let u0 = CineUniform::with_camera_bits(30.0, 0);
        assert_eq!((u0.cam5, u0.cam6, u0.cam7), ([0.0; 4], [0.0; 4], [0.0; 4]));
        assert_eq!(u0, CineUniform::with_camera_bits(30.0, CAM_BIT_HALATION | CAM_BIT_FLARE));
        let (td, tn) = (CineUniform::with_camera_bits(30.0, CAM_BIT_TONE), CineUniform::with_camera_bits(-20.0, CAM_BIT_TONE));
        assert!(tn.cam5[0] > td.cam5[0] && td.cam5[0] > 0.0 && tn.cam5[0] < 0.03);
        assert!(tn.cam5[2] == 1.0 && (td.cam5[2] as f64 - CAM_TONE_SHADE_SAT[1]).abs() < 1e-6);
        assert_eq!((td.cam5[1], td.cam5[3]), (0.0, 0.0));
        assert_eq!(td.cam3[1], d.highlight_room_ev as f32);
        let us = CineUniform::with_camera_bits(30.0, CAM_BIT_SHARPEN);
        assert_eq!(us.cam5[0], 0.0);
        assert!(us.cam5[1] > 0.0 && us.cam5[3] > 2f64.powf(-CAM_SHARPEN_STOPS) as f32 && us.cam5[3] <= 1.0);
        let uw = CineUniform::with_camera_bits(30.0, CAM_BIT_WB);
        assert_eq!(uw.cam6, [CAM_WB_DEGREE[1][0] as f32, CAM_WB_DEGREE[1][1] as f32, CAM_WB_TINT_DEGREE as f32, CAM_WB_LIMIT[0] as f32]);
        assert_eq!(CAM_STARS_BYTES, 16 + 32 * CAM_FLARE_SOURCES as u64);
        // a spike's length grows as the square root of its source's flux (a straight edge's
        // 1/r^2 diffraction): the brightest sources reach the drawn cap (a fifth of the frame's
        // height at most, not a third), a lamp at the flux cap a few tens of pixels, and a
        // source whose spikes would be under the floor draws none.
        let [k, p, r0, eps] = CAM_FLARE_SPIKE;
        assert_eq!(p, 2.0);
        let len = |flux: f64| r0 * ((k * flux / eps).powf(1.0 / p) - 1.0) * CAM_FLARE_DISPERSION[0];
        let hot = len(CAM_FLARE_FLUX_CAP * (1.0 + (1e6f64 / CAM_FLARE_FLUX_CAP).ln()));
        assert!(hot > CAM_FLARE_SPIKE_MAX_PX && CAM_FLARE_SPIKE_MAX_PX <= 1080.0 / 5.0, "{hot}");
        let lamp = len(CAM_FLARE_FLUX_CAP);
        assert!(lamp > 30.0 && lamp < 0.6 * CAM_FLARE_SPIKE_MAX_PX, "{lamp}");
        assert!((len(4.0 * CAM_FLARE_FLUX_CAP) / lamp - 2.0).abs() < 0.2, "four times the flux, twice the length");
        assert!(len(2.0 * eps / k) < CAM_FLARE_SPIKE_MIN_PX && CAM_FLARE_ORB > 1.0 && CAM_FLARE_GHOST_GAIN < 1.0);
        assert!(CAM_FLARE_DISPERSION[0] > 1.0 && CAM_FLARE_DISPERSION[2] < 1.0 && CAM_FLARE_DETECT > CAM_FLARE_FLUX_FLOOR);
    }

    /// (`--white-balance`) the camera's grade: every hour's key keeps its curve and
    /// takes the same near-neutral balances; a grey stays near grey; a bright warm
    /// colour is never pushed to a plateau at 1. The hour's colour moves into the
    /// white balance's preset: warm at golden hour and at night, cool at the blue
    /// hour, near neutral by day, at unit luminance and about half the hour's tint.
    #[test]
    fn the_show_grade_is_one_and_near_neutral() {
        for k in &CAM_GRADE_KEYS {
            let s = show_key(k);
            assert_eq!((s.contrast, s.pivot), (k.contrast, k.pivot));
            assert!(s.highlight_balance.iter().all(|v| *v <= 1.0));
            for v in [0.15, 0.4, 0.7] {
                let g = cam_grade([v; 3], &s);
                assert!((g[0] - g[2]).abs() < 0.04, "{} {v}: {g:?}", k.name);
            }
            for c in [[0.97, 0.85, 0.64], [0.92, 0.80, 0.60], [0.85, 0.74, 0.56]] {
                let g = cam_grade(c, &s);
                assert!(g[0] < 0.995, "{} {c:?}: {g:?}", k.name);
            }
        }
        let one = |i: usize| {
            let mut w = [0.0; grade::KEY_COUNT];
            w[i] = 1.0;
            wb_preset(&w)
        };
        let y = |p: [f64; 3]| 0.2126 * p[0] + 0.7152 * p[1] + 0.0722 * p[2];
        let (night, blue, pm, day) = (one(0), one(1), one(3), one(4));
        for p in [night, blue, pm, day] {
            assert!((y(p) - 1.0).abs() < 1e-9);
        }
        assert!(pm[0] > pm[2] && blue[2] > blue[0], "{pm:?} {blue:?}");
        let rb = |p: [f64; 3]| (p[0] / p[2]).ln();
        assert!(rb(day).abs() < rb(pm).abs() && rb(night).abs() < rb(pm).abs());
        let mut wd = [0.0; grade::KEY_COUNT];
        wd[1] = 1.0;
        assert!((wb_preset_sat(&wd) - 0.5 * (CAM_GRADE_KEYS[1].sat_shadow + CAM_GRADE_KEYS[1].sat_highlight)).abs() < 1e-12);
        let k = &CAM_GRADE_KEYS[3];
        let cast = |c: usize| (k.shadow_balance[c] * k.highlight_balance[c]).sqrt() * k.gain[c];
        assert!((rb(pm) - CAM_SHOW_KEEP * (cast(0) / cast(2)).ln()).abs() < 1e-9);
    }

    #[test]
    fn the_constants_are_eo_looks_curve() {
        let src = wgsl();
        let c = grade::curve_params();
        let get = |name: &str| -> f64 {
            let line = src.lines().find(|l| l.starts_with(&format!("const {name}:"))).unwrap_or_else(|| panic!("{name}"));
            line.split('=').nth(1).unwrap().trim().trim_end_matches(';').parse().unwrap()
        };
        for (n, v) in [("CN_X0", c.x0), ("CN_Y0", c.y0), ("CN_SLOPE", c.slope), ("CN_X1", c.x1), ("CN_Y1", c.y1), ("CN_RATE", c.rate), ("CN_WHITE_X", grade::CINE_WHITE_X)] {
            assert!((get(n) - v).abs() <= 1e-6 * v.abs(), "{n}");
        }
        let u = CineUniform::new();
        // the table's texel centres: 0 -> half a texel in, 1 -> half a texel short of the end.
        assert!((u.grade[2] - 0.5 / 32.0).abs() < 1e-9 && (u.grade[1] + u.grade[2] - 31.5 / 32.0).abs() < 1e-7);
        assert_eq!(lut_bytes(&[[0.5, 0.25, 1.0]]).len(), 8);
    }

    /// (`--grade-retune`) the camera's retuned keys replace the golden hours and the day
    /// only; their tone set keeps the day's shadows neutral as the model's does; without the
    /// switch the keys and the white balance's preset are the model's; with it the preset's
    /// warm cast by day and at the golden hours is milder (nearer neutral), within the keys'
    /// bounds (balances within 12 % a channel, the day's shadows within 7 %).
    #[test]
    fn the_retuned_camera_keys_replace_the_golden_hours_and_day_only() {
        assert_eq!(cam_grade_keys(false, false), &CAM_GRADE_KEYS);
        assert_eq!(cam_grade_keys(true, false), &CAM_TONE_GRADE_KEYS);
        assert_eq!(cam_grade_keys(false, true), &CAM_GRADE_KEYS_RETUNE);
        assert_eq!(cam_grade_keys(true, true), &CAM_TONE_GRADE_KEYS_RETUNE);
        for i in 0..grade::KEY_COUNT {
            assert_eq!(CAM_GRADE_KEYS_RETUNE[i] != CAM_GRADE_KEYS[i], matches!(i, 2..=4), "{}", CAM_GRADE_KEYS[i].name);
            let (tone, tone_re) = (&CAM_TONE_GRADE_KEYS_RETUNE[i], &CAM_GRADE_KEYS_RETUNE[i]);
            if i == 4 {
                assert_eq!(tone.shadow_balance, [1.0; 3]);
                assert_eq!(grade::GradeKey { shadow_balance: tone_re.shadow_balance, name: tone_re.name, ..*tone }, *tone_re);
            } else {
                assert_eq!(tone, tone_re);
            }
        }
        assert_eq!(CAM_GRADE_KEYS_RETUNE.iter().filter(|k| k.name.contains("golden")).count(), 2, "print_key finds the golden hours");
        for k in &CAM_GRADE_KEYS_RETUNE {
            for c in 0..3 {
                assert!((k.highlight_balance[c] - 1.0).abs() <= 0.12 && (k.shadow_balance[c] - 1.0).abs() <= 0.12, "{}", k.name);
            }
            assert!(cam_grade([0.0; 3], k).iter().all(|v| v.abs() < 1e-9), "{}", k.name);
            assert_eq!(cam_bake_lut(k).len(), grade::LUT_SIZE.pow(3));
        }
        assert!(CAM_GRADE_KEYS_RETUNE[4].shadow_balance.iter().all(|v| (v - 1.0).abs() <= 0.07));
        // the preset: the model's without the switch; milder with it (blue over red nearer 1)
        let w = |i: usize| {
            let mut w = [0.0; grade::KEY_COUNT];
            w[i] = 1.0;
            w
        };
        for i in 0..grade::KEY_COUNT {
            assert_eq!(wb_preset(&w(i)), wb_preset_with(&CAM_GRADE_KEYS, &w(i)));
            assert_eq!(wb_preset_sat(&w(i)), wb_preset_sat_with(&CAM_GRADE_KEYS, &w(i)));
            let (old, new) = (wb_preset(&w(i)), wb_preset_with(&CAM_GRADE_KEYS_RETUNE, &w(i)));
            if matches!(i, 2..=4) {
                assert!(new[2] / new[0] > old[2] / old[0] && new[2] / new[0] < 1.0, "{}: {old:?} -> {new:?}", CAM_GRADE_KEYS[i].name);
            } else {
                assert_eq!(old, new);
            }
        }
    }

    /// (`--auto-exposure-v2`) daytime stop-down (`mix(2.0, 1.0)`), tunnel-bore awareness in `cam8.z`,
    /// and legacy DoF bypass via `allow_legacy_dof = false`; off stays bit-identical to `with_camera_bits`.
    #[test]
    fn auto_exposure_v2_and_bore_awareness_terms_hold() {
        assert_eq!(bore_awareness(None), 0.0);
        assert_eq!(bore_awareness(Some(0.0)), 0.0);
        assert_eq!(bore_awareness(Some(-5.0)), 0.0);
        let mid = bore_awareness(Some(0.5 * crate::structures::BORE_ADAPT_M));
        let full = bore_awareness(Some(crate::structures::BORE_ADAPT_M * 1.5));
        assert!(mid > 0.2 && mid < 0.8, "mid bore awareness: {mid}");
        assert!((full - 1.0).abs() < 1e-6, "full bore awareness: {full}");

        let (n, d) = (camera_params_v2(-20.0), camera_params_v2(30.0));
        assert!((n.max_cut_ev - 2.0).abs() < 1e-9);
        assert!((d.max_cut_ev - CAM_MAX_CUT_EV_DAY_V2).abs() < 1e-9);
        assert!(n.max_cut_ev > d.max_cut_ev && d.max_cut_ev > 0.0);

        let base = CineUniform::with_camera_bits(30.0, CAM_BIT_TONE | CAM_BIT_PRINT);
        let off = CineUniform::with_camera_v2(30.0, CAM_BIT_TONE | CAM_BIT_PRINT, false, None, true);
        assert_eq!(off, base, "v2=false + allow_legacy_dof=true must be bit-identical");

        let on = CineUniform::with_camera_v2(30.0, CAM_BIT_TONE | CAM_BIT_PRINT | CAM_BIT_SUNLIT | CAM_BIT_SHADE_BAL, true, Some(crate::structures::BORE_ADAPT_M), false);
        assert!((on.cam1[3] as f64 - CAM_MAX_CUT_EV_DAY_V2).abs() < 1e-5);
        assert!((on.cam9[0] - 1.0).abs() < 1e-5, "cam9.x bore awareness");
        assert_eq!(on.cam9[1], 1.0, "cam9.y v2 active flag");
        assert_eq!(on.cam4[3], 0.0, "legacy cam_dof bypassed when allow_legacy_dof=false");
        assert_eq!(on.cam8[0], base.cam8[0], "cam8.x print toe preserved");
        assert_eq!(on.cam8[1], base.cam8[1], "cam8.y print offset preserved");
        assert_eq!(on.cam8[2], day_share(30.0) as f32, "cam8.z sunlit-meter preserved");
        assert_eq!(on.cam8[3], day_share(30.0) as f32, "cam8.w shade-balance preserved");

        let mut out_eq = on;
        out_eq.apply_lift_car_indoor(0.0);
        assert_eq!(out_eq, on, "lift_car_w=0.0 must be bit-identical outdoors");
        let mut indoor = on;
        indoor.apply_lift_car_indoor(1.0);
        assert_eq!(indoor.cam8[2], 0.0, "sunlit-meter off inside lift car");
        assert_eq!(indoor.cam8[3], 0.0, "shade-balance off inside lift car");
        assert_eq!(indoor.cam1[3], 0.0, "daytime v2 stop-down off inside lift car");
    }

    /// (`--bloom-karis`, `--rcas`, `--dof`, Photo Mode + `--cine-camera`)
    /// Validates `sky_bloom.wgsl`, `look_cine.wgsl`, `look_post.wgsl`, `photo_mode.wgsl`,
    /// verifies Karis firefly attenuation vs flat preservation, and verifies Photo Mode bloom conservation.
    #[test]
    fn pillar5_bloom_rcas_and_photo_mode_shaders_validate() {
        let validate = |name: &str, src: &str| {
            let module = naga::front::wgsl::parse_str(src).unwrap_or_else(|e| panic!("{name}: {}", e.emit_to_string(src)));
            naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
                .validate(&module)
                .unwrap_or_else(|e| panic!("{name}: {e:?}"));
            module
        };
        for bloom_karis in [false, true] {
            for camera in [false, true] {
                let f = crate::look::ShaderFeatures {
                    cinematic: true,
                    camera,
                    camera_bits: if camera { CAM_BITS_ALL } else { 0 },
                    photo_mode: true,
                    bloom_karis,
                    rcas: true,
                    dof: true,
                    auto_exposure_v2: true,
                    motion_blur: true,
                    ..crate::look::ShaderFeatures::NONE
                };
                crate::look::with_shader_features(f, || {
                    let bloom_src = format!("{}\n{}\n{}", crate::wgsl!("sky_common.wgsl"), bloom_wgsl(camera), crate::wgsl!("sky_bloom.wgsl"));
                    assert!(bloom_src.contains(&format!("const SF_BLOOM_KARIS: bool = {bloom_karis};")));
                    assert!(bloom_src.contains("var<storage, read> bl_cam_state: array<f32>;"));
                    validate("sky_bloom.wgsl (pillar5)", &bloom_src);
                    validate("look_cine.wgsl (pillar5)", &shader_source());
                    if camera {
                        validate("cine_camera.wgsl (pillar5)", &camera_compute_source());
                    }
                    let post_src = format!(
                        "{}\n{}\n{}\n{}",
                        crate::look::look_common_source(),
                        crate::look::DISPLAY_SHADER,
                        crate::look::camera_wgsl(),
                        crate::wgsl!("look_post.wgsl"),
                    );
                    validate("look_post.wgsl (pillar5)", &post_src);
                });
            }
        }
        // Photo Mode shader validates and carries `bloom_cam_part` matching `cine_post.rs` constants,
        // while `look_cine_camera.wgsl` skips duplicate bloom when Photo Mode composited it upstream.
        let pm_src = crate::look::sf_select(crate::wgsl!("photo_mode.wgsl"));
        validate("photo_mode.wgsl", &pm_src);
        assert!(pm_src.contains("fn bloom_cam_part("));
        assert!(pm_src.contains("else if (P.bloom.y < 0.0)"));
        assert!(pm_src.contains(&format!("{}", CAM_BLOOM_VEIL)));
        assert!(pm_src.contains(&format!("{}", CAM_BLOOM_MIST)));
        let cam_src = crate::wgsl!("look_cine_camera.wgsl");
        assert!(cam_src.contains("!(SF_PHOTO_MODE && cine.bloom.y > 0.5)"), "Photo Mode bloom conservation guard");
        assert!(cam_src.contains("SF_DOF"), "legacy cam_dof bypass hook");

        // Energy conservation check for Photo Mode + `--cine-camera` bloom_cam_part:
        // for any uniform HDR scene pixel `c` at exposure `e`, `max(c - share(c), 0) + share(c) == c`.
        let cam_bloom_cpu = |c: f64, e: f64| -> f64 {
            let x = c.max(0.0) * e;
            if !(x > 1e-12 && e > 0.0) {
                return 0.0;
            }
            let lc = if x > CAM_BLOOM_CAP { CAM_BLOOM_CAP * (1.0 + (x / CAM_BLOOM_CAP).ln()) } else { x };
            let t = ((lc.log2() - CAM_BLOOM_MIST_EV[0]) / (CAM_BLOOM_MIST_EV[1] - CAM_BLOOM_MIST_EV[0])).clamp(0.0, 1.0);
            let mist = t * t * (3.0 - 2.0 * t);
            let share = CAM_BLOOM_VEIL + CAM_BLOOM_MIST * mist;
            x * (lc / x) * share / e
        };
        for &c in &[0.05, 0.5, 4.0, 30.0, 200.0] {
            let part = cam_bloom_cpu(c, 0.6);
            assert!(part >= 0.0 && part < c, "part {part} must be a strict fraction of {c}");
            let conserved = (c - part).max(0.0) + part;
            assert!((conserved - c).abs() < 1e-9, "bloom energy not conserved at c={c}: {conserved}");
        }

        // Karis 2014 partial average: preserves uniform bright patches, suppresses isolated 1-tap fireflies.
        let karis_13 = |taps: [f64; 13], norm: f64| -> f64 {
            let [a, b, c, d, e, f, g, h, i, j, k, l, m] = taps;
            let gs = [(j + k + l + m) * 0.25, (a + b + d + e) * 0.25, (b + c + e + f) * 0.25, (d + e + g + h) * 0.25, (e + f + h + i) * 0.25];
            let bs = [0.5, 0.125, 0.125, 0.125, 0.125];
            let (mut num, mut den) = (0.0, 0.0);
            for idx in 0..5 {
                let w = bs[idx] / (1.0 + gs[idx] * norm);
                num += gs[idx] * w;
                den += w;
            }
            num / den
        };
        let flat = karis_13([5.0; 13], 1.0);
        assert!((flat - 5.0).abs() < 1e-9, "Karis must preserve uniform bright lamp: {flat}");
        let mut spike = [0.0; 13];
        spike[0] = 64.0; // single corner glint
        let plain = 64.0 * 0.03125;
        let karis = karis_13(spike, 1.0);
        assert!(karis < plain * 0.25, "Karis must suppress isolated firefly (~4:1+): karis={karis} plain={plain}");
    }

    /// (`--air-lens`) the volume, the resolve and the post pass validate with the switch's code
    /// in; without it the resolve's colour of the air is compiled out; its camera terms move
    /// only the day's highlights (room, expansion, chroma) and the night's key.
    #[test]
    fn the_air_lens_validates_and_moves_only_its_terms() {
        let validate = |name: &str, src: &str| {
            let module = naga::front::wgsl::parse_str(src).unwrap_or_else(|e| panic!("{name}: {}", e.emit_to_string(src)));
            naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all()).validate(&module).unwrap_or_else(|e| panic!("{name}: {e:?}"));
            module
        };
        let (vol_src, _) = crate::wgsl!("sky_volume.wgsl").split_once("// ---- noise module").expect("noise marker");
        for air_lens in [false, true] {
            let f = crate::look::ShaderFeatures { cinematic: true, camera: true, camera_bits: CAM_BITS_ALL, air_lens, ..crate::look::ShaderFeatures::ALL };
            crate::look::with_shader_features(f, || {
                let common = crate::look::look_common_source();
                assert!(common.contains(&format!("const SF_AIR_LENS: bool = {air_lens};")));
                validate("sky_volume (air-lens)", &format!("{common}\n{vol_src}\n{}", crate::wgsl!("sky_clouds.wgsl")));
                let rs = format!("{common}\n{}", crate::look::sf_select(crate::wgsl!("sky_resolve.wgsl")));
                assert_eq!(rs.contains("fn rs_air_chroma"), air_lens, "the resolve's colour of the air only with the switch");
                validate("sky_resolve (air-lens)", &rs);
                let post = shader_source();
                assert!(post.contains("const CAM_AIR_SHARPEN_EDGE"));
                validate("look_cine.wgsl + camera (air-lens)", &post);
            });
        }
        for alt in [-20.0, -10.0, -4.0, 2.0, 30.0, 60.0] {
            let base = CineUniform::with_camera_bits(alt, CAM_BITS_ALL);
            let mut u = base;
            air_lens_terms(&mut u, alt);
            let day = day_share(alt);
            assert!(u.cam3[1] >= base.cam3[1] && u.cam3[1] <= CAM_AIR_HIGHLIGHT_ROOM_EV.max(base.cam3[1] as f64) as f32 + 1e-6);
            assert!((u.cam1[2] - base.cam1[2] - (CAM_AIR_NIGHT_KEY_EV * (1.0 - day)) as f32).abs() < 1e-6);
            assert!((u.cam0[2] - base.cam0[2] - (CAM_AIR_NIGHT_KEY_EV * (1.0 - day)) as f32).abs() < 1e-6, "the night's lift moves with its key");
            assert!((u.cam4[0] as f64 - base.cam4[0] as f64 - (CAM_AIR_DAY_EXPAND - 1.0) * day).abs() < 1e-5);
            assert!(u.cam4[1] <= base.cam4[1] + 1e-6 && u.cam4[1] as f64 >= CAM_AIR_DAY_TOP_EV - 1e-5);
            // the push's knee: the model's at night, `CAM_AIR_DAY_PUSH_KNEE_EV` by day
            assert!((u.cam9[2] as f64 - (base.cam3[3] as f64 + (CAM_AIR_DAY_PUSH_KNEE_EV - base.cam3[3] as f64) * day)).abs() < 1e-5);
            assert_eq!(CineUniform { cam3: base.cam3, cam1: base.cam1, cam0: base.cam0, cam4: base.cam4, cam9: base.cam9, ..u }, base, "nothing else moves at {alt}");
            // the chroma only where the white balance's colour rendering is on
            let mut wb = base;
            wb.cam7[3] = 1.0;
            air_lens_terms(&mut wb, alt);
            assert!((wb.cam7[3] as f64 - (1.0 + (CAM_AIR_DAY_CHROMA - 1.0) * day)).abs() < 1e-5);
        }
        // by day the frame's brightest 0.1 % land near the photographs' 99.9th, short of white.
        let srgb = |l: f64| 255.0 * if l <= 0.0031308 { 12.92 * l } else { 1.055 * l.powf(1.0 / 2.4) - 0.055 };
        let top = srgb(agx_per_channel([0.18 * 2f64.powf(CAM_AIR_DAY_TOP_EV); 3], CAM_PRINT_TOE_DAY)[1]);
        assert!((236.0..250.0).contains(&top), "{top}");
        assert!(CAM_AIR_DAY_PUSH_KNEE_EV > 0.0 && CAM_AIR_DAY_PUSH_KNEE_EV < CAM_AIR_DAY_TOP_EV && CAM_AIR_DAY_EXPAND <= 2.0);
        // the city's aerosol layer is one medium in the volume and the resolve's colour of the air.
        let konst = |src: &str, name: &str| -> f32 {
            let at = src.find(&format!("const {name}: f32 = ")).unwrap_or_else(|| panic!("{name}"));
            let rest = &src[at + name.len() + 14..];
            rest[..rest.find(';').expect("a ;")].parse().expect("a number")
        };
        let (vol, rs) = (crate::wgsl!("sky_volume.wgsl"), crate::wgsl!("sky_resolve.wgsl"));
        assert_eq!(konst(vol, "VOL_AIR_URBAN_EXT_KM"), konst(rs, "RS_AIR_URBAN_EXT_KM"));
        assert_eq!(konst(vol, "VOL_AIR_URBAN_H_KM"), konst(rs, "RS_AIR_URBAN_H_KM"));
        let mut noon = CineUniform::with_camera_bits(60.0, CAM_BITS_ALL);
        air_lens_terms(&mut noon, 60.0);
        assert!((noon.cam3[1] as f64 - CAM_AIR_HIGHLIGHT_ROOM_EV).abs() < 1e-6, "the day's room");
        // the room's 99th percentile lands near the photographs' 240 on the curve, short of white.
        let srgb = |l: f64| 255.0 * if l <= 0.0031308 { 12.92 * l } else { 1.055 * l.powf(1.0 / 2.4) - 0.055 };
        let top = srgb(agx_per_channel([0.18 * 2f64.powf(CAM_AIR_HIGHLIGHT_ROOM_EV); 3], CAM_PRINT_TOE_DAY)[1]);
        assert!((232.0..246.0).contains(&top), "{top}");
    }

    #[test]
    fn filmic_halation_and_4k_resolution_independent_helpers_present_and_bounded() {
        let wsum: f64 = CAM_BLOOM_WEIGHTS.iter().sum();
        assert!((wsum - 1.0).abs() < 1e-9, "CAM_BLOOM_WEIGHTS must sum to 1.0: {wsum}");
        assert!(CAM_BLOOM_WEIGHTS.windows(2).all(|w| w[0] >= w[1]), "CAM_BLOOM_WEIGHTS must be non-increasing");
        let cam_src = crate::wgsl!("look_cine_camera.wgsl");
        let cine_src = crate::wgsl!("look_cine.wgsl");
        assert!(cam_src.contains("fn cam_filmic_halation("));
        assert!(cam_src.contains("fn cam_filmic_finish("));
        assert!(cam_src.contains("fn cam_grain_4k("));
        assert!(cam_src.contains("dims.y > 1440.0"));
        assert!(cine_src.contains("2.8 / 1080.0"));
    }

    #[test]
    fn one_meter_reads_every_interior_at_any_hour() {
        use crate::indoor_meter::{COMP_EV, CUT_EV, WINDOW};
        let bits = CAM_BIT_TONE | CAM_BIT_PRINT | CAM_BIT_METER | CAM_BIT_SUNLIT | CAM_BIT_SHADE_BAL;
        // by night it opens no further than the street's: a room with its lamps off stays dark
        for (sun, lift) in [(52.0, CAM_GARAGE_INDOOR_LIFT_EV), (-20.0, camera_params(-20.0).max_lift_ev)] {
            let street = CineUniform::with_camera_v2(sun, bits, true, None, false);
            let mut out = street;
            out.apply_indoor_meter(0.0, sun);
            assert_eq!(bytemuck::bytes_of(&out), bytemuck::bytes_of(&street), "the street's camera is untouched");
            let (mut garage, mut station) = (street, street);
            garage.apply_garage_indoor(1.0, sun);
            station.apply_station_indoor(1.0);
            for (place, mut eye) in [("room", street), ("garage", garage), ("station", station)] {
                eye.apply_indoor_meter(1.0, sun);
                let got = [eye.cam1[0], eye.cam1[1], eye.cam1[2], eye.cam1[3], eye.cam0[2], eye.cam8[2], eye.cam8[3]];
                let want = [WINDOW[0], WINDOW[1], COMP_EV, CUT_EV, lift, 0.0, 0.0];
                assert!(got.iter().zip(want).all(|(a, b)| (f64::from(*a) - b).abs() < 1e-5), "{place}, sun {sun}: {got:?}");
            }
        }
    }

    #[test]
    fn a_rooms_reach_leaves_the_street_and_the_deck() {
        let (sun, bits) = (29.5, CAM_BIT_TONE | CAM_BIT_METER);
        let street = CineUniform::with_camera_v2(sun, bits, true, None, false);
        let same = |a: &CineUniform, b: &CineUniform| bytemuck::bytes_of(a) == bytemuck::bytes_of(b);
        let mut out = street;
        out.apply_indoor_reach(0.0, 0.0, sun, 0.6);
        assert!(same(&out, &street), "outdoors");
        let mut deck = street;
        deck.apply_indoor_meter(1.0, sun);
        let mut room = deck;
        deck.apply_indoor_reach(0.0, 1.0, sun, 0.6);
        assert!((f64::from(deck.cam0[2]) - CAM_GARAGE_INDOOR_LIFT_EV).abs() < 1e-5, "a covered deck");
        room.apply_indoor_reach(1.0, 1.0, sun, 0.6);
        let want = crate::indoor_meter::reach_ev(sun, 0.6, crate::scene_light::SceneLight::cd_per_unit());
        assert!((f64::from(room.cam0[2]) - want).abs() < 1e-5 && want > CAM_GARAGE_INDOOR_LIFT_EV, "{want}");
        room.cam0[2] = deck.cam0[2];
        assert!(same(&room, &deck), "nothing but the limit");
    }

    #[test]
    fn a_room_has_its_own_white_and_the_street_keeps_its_own() {
        use crate::indoor_white::{LIMIT, WARM_DEGREE};
        let street = CineUniform::with_camera_v2(-20.0, CAM_BIT_TONE | CAM_BIT_WB, true, None, false);
        let plain = CineUniform::with_camera_v2(-20.0, CAM_BIT_TONE, true, None, false);
        for (from, share) in [(street, 0.0), (plain, 1.0)] {
            for hyper in [false, true] {
                let mut u = from;
                u.apply_indoor_white(share, hyper);
                if hyper && share > 0.0 {
                    // the hyper camera's fixed room balance takes the share
                    assert_eq!(u.cam7[0], 1.0 + share);
                    u.cam7 = from.cam7;
                }
                assert_eq!(bytemuck::bytes_of(&u), bytemuck::bytes_of(&from), "outdoors, or with no balance at all");
            }
        }
        let mut room = street;
        room.cam7 = [0.9, 1.0, 1.1, 1.0];
        let mut hyper = room;
        room.apply_indoor_white(1.0, false);
        hyper.apply_indoor_white(1.0, true);
        for u in [room, hyper] {
            assert!((f64::from(u.cam6[0]) - WARM_DEGREE).abs() < 1e-6 && (f64::from(u.cam6[3]) - LIMIT).abs() < 1e-6);
            assert_eq!(u.cam6[1], street.cam6[1], "a cool light as before");
        }
        assert!(room.cam7[..3].iter().all(|v| (v - 1.0).abs() < 1e-6) && hyper.cam7[0] == 2.0);
        assert!(crate::wgsl!("hyper_tonemap.wgsl").contains("clamp(cine.cam7.x - 1.0, 0.0, 1.0)"));
    }

    #[test]
    fn garage_indoor_exposure_opens_daytime_headroom_and_is_noop_outdoors() {
        let bits = CAM_BIT_TONE | CAM_BIT_PRINT | CAM_BIT_METER | CAM_BIT_SUNLIT | CAM_BIT_SHADE_BAL;
        let base_day = CineUniform::with_camera_v2(52.0, bits, true, None, false);
        let mut out = base_day;
        out.apply_garage_indoor(0.0, 52.0);
        assert_eq!(bytemuck::bytes_of(&out), bytemuck::bytes_of(&base_day), "0.0 must be bit-identical");

        let mut inside_day = base_day;
        inside_day.apply_garage_indoor(1.0, 52.0);
        assert!((inside_day.cam0[2] as f64 - CAM_GARAGE_INDOOR_LIFT_EV).abs() < 1e-4, "day lift headroom: {}", inside_day.cam0[2]);
        assert!((inside_day.cam1[0] as f64 - CAM_GARAGE_INDOOR_WINDOW[0]).abs() < 1e-4, "day indoor window lo: {}", inside_day.cam1[0]);
        assert!((inside_day.cam1[1] as f64 - CAM_GARAGE_INDOOR_WINDOW[1]).abs() < 1e-4, "day indoor window hi: {}", inside_day.cam1[1]);
        assert!((inside_day.cam1[2] as f64 - CAM_GARAGE_INDOOR_COMP_EV).abs() < 1e-4, "day indoor comp: {}", inside_day.cam1[2]);
        assert_eq!(inside_day.cam8[2], 0.0, "sunlit-meter hold released indoors");
        assert_eq!(inside_day.cam8[3], 0.0, "shade-balance released indoors");

        let base_night = CineUniform::with_camera_v2(-20.0, bits, true, None, false);
        let mut inside_night = base_night;
        inside_night.apply_garage_indoor(1.0, -20.0);
        assert!((inside_night.cam0[2] - base_night.cam0[2]).abs() < 1e-6, "night lift unchanged");
        assert!((inside_night.cam1[0] - base_night.cam1[0]).abs() < 1e-6, "night window lo unchanged");
        assert!((inside_night.cam1[1] - base_night.cam1[1]).abs() < 1e-6, "night window hi unchanged");
        assert!((inside_night.cam1[2] - base_night.cam1[2]).abs() < 1e-6, "night comp unchanged");

        // Verify `--garage-cinematic` glare-floor suppression & local contrast boost toggle cleanly.
        let _switches = crate::garage_lights::SWITCHES.lock().unwrap_or_else(|e| e.into_inner());
        crate::garage_lights::set_cinematic(true);
        let mut cine_on = base_day;
        cine_on.apply_garage_indoor(1.0, 52.0);
        assert!(cine_on.cam5[0].abs() < 1e-6, "cinematic indoor suppresses veiling glare lift");
        assert!(cine_on.cam3[2] > base_day.cam3[2], "cinematic indoor adds local contrast");
        crate::garage_lights::set_cinematic(false);
        let mut cine_off = base_day;
        cine_off.apply_garage_indoor(1.0, 52.0);
        crate::garage_lights::set_cinematic(true);
        assert!((cine_off.cam5[0] - base_day.cam5[0]).abs() < 1e-6, "no-garage-cinematic keeps glare");
        assert!((cine_off.cam3[2] - base_day.cam3[2]).abs() < 1e-6, "no-garage-cinematic keeps contrast");
    }

    #[test]
    fn photoreal_post_invariants_curves_and_shader_msl_validation() {
        // 1. Bloom weights sum to 1, strictly monotonic, and tighter outer tail than cinematic_shaders.
        let wsum: f64 = CAM_BLOOM_WEIGHTS_PHOTOREAL.iter().sum();
        assert!((wsum - 1.0).abs() < 1e-9, "CAM_BLOOM_WEIGHTS_PHOTOREAL sum: {wsum}");
        assert!(CAM_BLOOM_WEIGHTS_PHOTOREAL.windows(2).all(|w| w[0] >= w[1]));
        assert!(CAM_BLOOM_WEIGHTS_PHOTOREAL[6] < CAM_BLOOM_WEIGHTS[6]);
        crate::look::with_shader_features(
            crate::look::ShaderFeatures { cinematic: true, camera: true, cinematic_shaders: true, photoreal: true, ..crate::look::ShaderFeatures::ALL },
            || {
                let w = bloom_level_weights();
                assert!((w[0] as f64 - CAM_BLOOM_WEIGHTS_PHOTOREAL[0]).abs() < 1e-6);
            },
        );
        crate::look::with_shader_features(
            crate::look::ShaderFeatures { cinematic: true, camera: true, cinematic_shaders: false, photoreal: false, ..crate::look::ShaderFeatures::ALL },
            || {
                let w = bloom_level_weights();
                assert!((w[0] as f64 - CAM_BLOOM_WEIGHTS_LEGACY[0]).abs() < 1e-6);
            },
        );

        // 2. Strict f(0) = 0, middle-grey invariance, and C^1 monotonicity across all photoreal LUTs & toes.
        let to_srgb = |l: f64| if l <= 0.0031308 { 12.92 * l } else { 1.055 * l.powf(1.0 / 2.4) - 0.055 };
        for &lo in &CAM_PHOTOREAL_TOE {
            assert_eq!(tone_log_at(0.0, lo).abs() < 1e-12, true, "middle grey invariant for lo={lo}");
            assert_eq!(hue_tone([0.0; 3], lo), [0.0; 3], "f(0)=0 strictly for hue_tone lo={lo}");
            for key in &CAM_GRADE_KEYS_PHOTOREAL {
                let sk = photoreal_show_key(key);
                assert_eq!(cam_grade_open_photoreal([0.0; 3], &sk), [0.0; 3], "f(0)=0 in LUT {}", key.name);
                let mut prev = -1.0f64;
                for i in 0..=400 {
                    let ev = -8.0 + 13.0 * (i as f64 / 400.0);
                    let x = 0.18 * 2f64.powf(ev);
                    let d = hue_tone([x; 3], lo).map(to_srgb);
                    let g = gamut(cam_grade_open_photoreal(d, &sk).map(|v| {
                        let c = v.clamp(0.0, 2.0);
                        if c <= 0.04045 { c / 12.92 } else { ((c + 0.055) / 1.055).powf(2.4) }
                    }));
                    let l = luma(g);
                    assert!(l >= prev - 1e-9, "monotonicity broken for {} at ev={ev}: {l} < {prev}", key.name);
                    prev = l;
                }
                // Neutral middle grey card within +/-4% per channel after show key + gamut.
                let mid = hue_tone([0.18; 3], lo).map(to_srgb);
                let gmid = cam_grade_open_photoreal(mid, &sk);
                let mean = (gmid[0] + gmid[1] + gmid[2]) / 3.0;
                for c in gmid {
                    assert!((c - mean).abs() / mean < 0.04, "neutral grey drift in {}: {gmid:?}", key.name);
                }
            }
        }

        // 3. photoreal_terms guarantees f(0)=0 (cam5.x == 0) day & night, protects indoor exposure,
        // lifts midday without over-lifting golden hour or overcast, and preserves night tungsten WB.
        for (alt, ov) in [(-22.6, 0.0), (6.6, 0.0), (34.7, 0.85), (50.1, 0.0)] {
            let mut u = CineUniform::with_camera_bits(alt, CAM_BITS_ALL);
            u.cam7 = [1.0, 1.0, 1.0, CAM_HUE_CHROMA as f32];
            air_lens_terms(&mut u, alt);
            let before_comp = u.cam1[2];
            photoreal_terms(&mut u, alt, ov, CAM_BITS_ALL, 0.0);
            assert_eq!(u.cam5[0], 0.0, "veiling glare floor must be strictly 0 at alt={alt} ov={ov}");
            assert!(u.cam0[0] >= 0.94, "shadow_contrast protected from flat lift: {}", u.cam0[0]);
            assert!(u.cam3[0] >= 5.2, "shadow_room_ev widened: {}", u.cam3[0]);
            assert!(u.cam3[2] <= 1.08, "local detail restrained to avoid HF ringing: {}", u.cam3[2]);
            assert!(u.cam5[1] <= 0.45, "unsharp detail restrained: {}", u.cam5[1]);
            assert!(u.cam2[0] <= 0.005, "grain subtle for clean shadows & TAA stability: {}", u.cam2[0]);
            if alt > 40.0 && ov == 0.0 {
                assert!(u.cam1[2] > before_comp + 0.10 && u.cam1[2] < before_comp + 0.22, "midday clear lifts moderately: {}", u.cam1[2] - before_comp);
            } else if alt < 10.0 && alt > 0.0 && ov == 0.0 {
                assert!(u.cam1[2] <= before_comp, "golden canyon does not over-lift");
            } else if ov > 0.5 {
                assert!(u.cam1[2] < before_comp - 0.12 && u.cam1[2] > before_comp - 0.24, "overcast trims moderately to keep sky bright: {}", u.cam1[2] - before_comp);
                assert!(u.cam0[0] >= 0.98, "overcast disables bilateral shadow lift: {}", u.cam0[0]);
                assert!(u.cam8[0] > (CAM_PHOTOREAL_TOE[1] + 0.10) as f32, "overcast deepens H&D toe: {}", u.cam8[0]);
            } else if alt < -15.0 {
                assert!(u.cam1[2] > before_comp + 0.22, "night lifts exposure for breathable midtones");
                assert!(u.cam4[0] < 1.30, "night highlight expand moderated: {}", u.cam4[0]);
                assert!(u.cam6[0] < 0.10 && u.cam6[1] > 0.30, "night WB keeps tungsten warm & cools blue");
            }
        }
        // Indoor garage/lift exposure stays untouched by outdoor exposure delta.
        let mut indoor = CineUniform::with_camera_bits(50.1, CAM_BITS_ALL);
        let base_in = indoor.cam1[2];
        photoreal_terms(&mut indoor, 50.1, 0.0, CAM_BITS_ALL, 1.0);
        assert!((indoor.cam1[2] - base_in).abs() < 1e-6, "indoor exposure unchanged");

        // 4. WGSL & Apple Metal MSL validation for both photoreal=false and photoreal=true,
        // and strict bit-identical shader text when photoreal=false.
        // (wgpu builds naga's Metal writer on Apple targets only.)
        let validate_msl = |name: &str, src: &str| {
            let module = naga::front::wgsl::parse_str(src).unwrap_or_else(|e| panic!("{name}: {}", e.emit_to_string(src)));
            #[cfg_attr(not(target_os = "macos"), allow(unused_variables))]
            let info = naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
                .validate(&module)
                .unwrap_or_else(|e| panic!("{name}: {e:?}"));
            #[cfg(target_os = "macos")]
            {
                let opts = naga::back::msl::Options { lang_version: (2, 4), ..Default::default() };
                naga::back::msl::write_string(&module, &info, &opts, &naga::back::msl::PipelineOptions::default())
                    .unwrap_or_else(|e| panic!("{name} MSL: {e:?}"));
            }
        };
        for photoreal in [false, true] {
            for camera in [false, true] {
                let f = crate::look::ShaderFeatures {
                    cinematic: true,
                    camera,
                    camera_bits: if camera { CAM_BITS_ALL } else { 0 },
                    air_lens: photoreal,
                    cinematic_shaders: photoreal,
                    grade_retune: photoreal,
                    photoreal,
                    ..crate::look::ShaderFeatures::ALL
                };
                crate::look::with_shader_features(f, || {
                    let post = shader_source();
                    assert_eq!(post.contains("fn cam_grain_photoreal"), photoreal && camera);
                    validate_msl(&format!("cine_post photoreal={photoreal} camera={camera}"), &post);
                    if camera {
                        let comp = camera_compute_source();
                        validate_msl(&format!("cine_camera photoreal={photoreal}"), &comp);
                    }
                });
            }
        }
    }

    #[test]
    fn photo_tonemap_defaults_off_validates_shaders_and_lifts_overcast_day() {
        let def = crate::look::LookOptions::default();
        assert!(!def.photo_tonemap, "photo_tonemap must default off on medium");
        assert!(!crate::look::ShaderFeatures::ALL.photo_tonemap, "ALL leaves photo_tonemap off");
        assert!(!crate::look::ShaderFeatures::NONE.photo_tonemap, "NONE leaves photo_tonemap off");
        let on_opts = crate::look::LookOptions { photo_tonemap: true, ..def };
        assert!(crate::look::ShaderFeatures::of(&on_opts, false, false, false).photo_tonemap);

        let bits = CAM_BIT_TONE | CAM_BIT_PRINT | CAM_BIT_METER | CAM_BIT_HUE | CAM_BIT_SUNLIT | CAM_BIT_SHADE_BAL | CAM_BIT_SHARPEN;
        let base_day = CineUniform::with_camera_v2(52.0, bits, true, None, false);
        let mut clear = base_day;
        photo_tonemap_terms(&mut clear, 52.0, 0.0);
        assert!(clear.cam3[1] >= 3.84, "daytime highlight headroom lifted: {}", clear.cam3[1]);
        assert!(clear.cam0[1] >= 0.779, "daytime highlight_contrast floor lifted: {}", clear.cam0[1]);
        assert!(clear.cam3[0] >= 4.39, "daytime shadow room lifted: {}", clear.cam3[0]);
        assert!((clear.cam1[2] - base_day.cam1[2]).abs() < 1e-6, "clear-sky compensation unchanged");
        assert!((clear.cam0[2] - base_day.cam0[2]).abs() < 1e-6, "clear-sky max lift unchanged");
        assert!(clear.cam0[0] >= 0.879, "daytime shadow_contrast floor lifted: {}", clear.cam0[0]);
        assert!(clear.cam4[0] >= 1.37 && clear.cam4[1] <= 3.56, "daytime highlight push terms set: {:?}", clear.cam4);
        assert!(clear.cam5[2] >= 0.879, "daytime shadow chroma preserved: {}", clear.cam5[2]);
        assert!((clear.grade[3] - 1.0).abs() < 1e-5, "daytime AgX blend weight is 1.0: {}", clear.grade[3]);
        assert!(clear.cam3[2] <= 1.28 && clear.cam3[2] >= 1.26 && clear.cam3[2] < base_day.cam3[2], "daytime detail balanced: {}", clear.cam3[2]);
        assert!(clear.cam5[1] <= 0.37 && clear.cam5[1] >= 0.35 && clear.cam5[1] < base_day.cam5[1], "daytime unsharp balanced: {}", clear.cam5[1]);
        assert!(clear.cam5[3] <= 0.75 && clear.cam5[3] >= 0.73 && clear.cam5[3] < base_day.cam5[3], "daytime RCAS balanced: {}", clear.cam5[3]);

        // Without `--camera-print`, daytime veiling-glare floor is strongly attenuated to avoid black-floor lift.
        let mut no_print = CineUniform::with_camera_v2(52.0, bits & !CAM_BIT_PRINT, true, None, false);
        let glare_before = no_print.cam5[0];
        photo_tonemap_terms(&mut no_print, 52.0, 0.0);
        assert!(glare_before > 0.003 && no_print.cam5[0] < glare_before * 0.20, "daytime veiling-glare floor reduced: {} -> {}", glare_before, no_print.cam5[0]);

        let mut overcast = base_day;
        photo_tonemap_terms(&mut overcast, 52.0, 1.0);
        assert!(overcast.cam1[2] > base_day.cam1[2] + 0.50, "overcast compensation lifted: {} vs {}", overcast.cam1[2], base_day.cam1[2]);
        assert!(overcast.cam0[2] >= 2.85 && overcast.cam0[2] <= 2.88, "overcast lift headroom opened cleanly past 2.5 EV clamp: {}", overcast.cam0[2]);
        let mut indoor_ov = base_day;
        indoor_ov.apply_garage_indoor(1.0, 52.0);
        let indoor_lift = indoor_ov.cam0[2];
        photo_tonemap_terms(&mut indoor_ov, 52.0, 1.0);
        assert!((indoor_ov.cam0[2] - indoor_lift).abs() < 1e-5, "garage indoor lift headroom preserved: {} vs {}", indoor_ov.cam0[2], indoor_lift);

        // Clear golden-hour low sun eases midtone exposure & grazing micro-sharpening without
        // disturbing overcast lift or midday clarity.
        let base_golden = CineUniform::with_camera_v2(21.0, bits, true, None, false);
        let mut golden_clear = base_golden;
        photo_tonemap_terms(&mut golden_clear, 21.0, 0.0);
        assert!((golden_clear.cam1[2] - (base_golden.cam1[2] - 0.16)).abs() < 1e-4, "golden-hour clear exposure ease: {} vs {}", golden_clear.cam1[2], base_golden.cam1[2]);
        assert!(golden_clear.cam3[2] <= 1.15 && golden_clear.cam5[1] <= 0.21 && golden_clear.cam5[3] <= 0.57, "golden-hour micro-sharpening eased: detail={} unsharp={} rcas={}", golden_clear.cam3[2], golden_clear.cam5[1], golden_clear.cam5[3]);
        let mut golden_ov = base_golden;
        photo_tonemap_terms(&mut golden_ov, 21.0, 1.0);
        assert!(golden_ov.cam1[2] > base_golden.cam1[2] + 0.50, "overcast at low sun keeps full overcast lift: {} vs {}", golden_ov.cam1[2], base_golden.cam1[2]);

        for (label, alt) in [("blue-hour", -5.0), ("night", -20.0)] {
            let base = CineUniform::with_camera_v2(alt, bits, true, None, false);
            let mut after = base;
            photo_tonemap_terms(&mut after, alt, 1.0);
            assert_eq!(bytemuck::bytes_of(&after), bytemuck::bytes_of(&base), "{label} must remain byte-for-byte unchanged");
        }

        // Verify strict monotonicity, achromatic neutrality, velvety toe, airy cloud shoulder,
        // cerulean sky hue, clean meadow grass hue, and faithful skin hue on `photo_agx_display`.
        let srgb = |l: f64| 255.0 * if l <= 0.0031308 { 12.92 * l } else { 1.055 * l.powf(1.0 / 2.4) - 0.055 };
        let mut prev_log = f64::NEG_INFINITY;
        let mut prev_luma = -1.0;
        for step in -120..=80 {
            let ev = step as f64 * 0.1;
            let z = photo_agx_tone_log(ev);
            assert!(z > prev_log, "photo_agx_tone_log must be strictly monotonic at {ev} EV");
            prev_log = z;
            if (-60..=60).contains(&step) {
                let y = 0.18 * 2f64.powf(ev);
                let rgb = photo_agx_display([y; 3]);
                let spread = rgb[0].max(rgb[1]).max(rgb[2]) - rgb[0].min(rgb[1]).min(rgb[2]);
                assert!(spread < 1e-5, "achromatic neutrality failed at {ev} EV: {rgb:?}");
                assert!(rgb[1] >= prev_luma - 1e-9, "display luminance must stay monotonic at {ev} EV");
                prev_luma = rgb[1];
            }
        }
        let toe_srgb = srgb(photo_agx_display([0.18 * 2f64.powf(-4.0); 3])[1]);
        assert!((7.0..15.0).contains(&toe_srgb), "velvety deep shadow toe at -4 EV: {toe_srgb}");
        let shd_srgb = srgb(photo_agx_display([0.18 * 2f64.powf(-3.0); 3])[1]);
        assert!((17.0..24.0).contains(&shd_srgb), "rich photographic shadow depth at -3 EV: {shd_srgb}");
        let mid_srgb = srgb(photo_agx_display([0.18; 3])[1]);
        assert!((130.0..142.0).contains(&mid_srgb), "natural bright daylight middle grey at 0 EV: {mid_srgb}");
        let cloud_srgb = srgb(photo_agx_display([0.18 * 2f64.powf(2.6); 3])[1]);
        assert!((195.0..226.0).contains(&cloud_srgb), "airy cloud shoulder at +2.6 EV: {cloud_srgb}");
        let hue_deg = |c: [f64; 3]| {
            let lab = oklab(c);
            (lab[2].atan2(lab[1]).to_degrees()).rem_euclid(360.0)
        };
        let sky_out = photo_agx_display([0.246, 0.400, 0.708]);
        let sky_h = hue_deg(sky_out);
        let sky_c = oklab(sky_out)[1].hypot(oklab(sky_out)[2]);
        assert!((236.0..248.0).contains(&sky_h), "photographic cerulean sky hue: {sky_h}");
        assert!(sky_c < 0.075, "attenuated photographic sky chroma: {sky_c}");
        let grass_out = photo_agx_display([0.105, 0.148, 0.055]);
        let grass_h = hue_deg(grass_out);
        let grass_c = oklab(grass_out)[1].hypot(oklab(grass_out)[2]);
        assert!((114.0..128.0).contains(&grass_h), "natural sunlit meadow grass hue: {grass_h}");
        assert!(grass_c < 0.085, "restrained sunlit meadow grass chroma: {grass_c}");
        let ov_grass_out = photo_agx_display([0.042, 0.076, 0.025]);
        let ov_grass_c = oklab(ov_grass_out)[1].hypot(oklab(ov_grass_out)[2]);
        assert!(ov_grass_c < 0.072, "earthy muted overcast turf chroma (no kelly overshoot): {ov_grass_c}");
        let skin_in = [0.400, 0.250, 0.185];
        let skin_dh = ((hue_deg(photo_agx_display(skin_in)) - hue_deg(skin_in) + 180.0).rem_euclid(360.0)) - 180.0;
        assert!(skin_dh.abs() < 5.0, "skin tone hue preserved: dh={skin_dh}");

        let validate = |label: &str, src: &str| {
            let m = naga::front::wgsl::parse_str(src).unwrap_or_else(|e| panic!("{label}: {}", e.emit_to_string(src)));
            naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
                .validate(&m)
                .unwrap_or_else(|e| panic!("{label} validate: {e:?}"));
        };
        assert!(crate::wgsl!("look_cine_camera.wgsl").contains("mix(0.65, -0.94, shade_dom)"));
        assert!(crate::wgsl!("cine_camera.wgsl").contains("mix(0.65, -0.94, shade_dom)"));
        for photo_tonemap in [false, true] {
            for hue in [false, true] {
                let mut f = crate::look::ShaderFeatures::NONE;
                f.cinematic = true;
                f.camera = true;
                f.camera_bits = if hue { bits } else { bits & !CAM_BIT_HUE };
                f.auto_exposure_v2 = true;
                f.photo_tonemap = photo_tonemap;
                crate::look::with_shader_features(f, || {
                    validate("cine_camera.wgsl (photo_tonemap)", &camera_compute_source());
                    validate("look_cine.wgsl (photo_tonemap)", &shader_source());
                    let post_src = format!(
                        "{}\n{}\n{}\n{}",
                        crate::look::look_common_source(),
                        crate::look::DISPLAY_SHADER,
                        crate::look::camera_wgsl(),
                        crate::wgsl!("look_post.wgsl")
                    );
                    validate("look_post.wgsl (photo_tonemap)", &post_src);
                    let rs_src = format!(
                        "{}\n{}",
                        crate::look::look_common_source(),
                        crate::look::sf_select(crate::wgsl!("sky_resolve.wgsl"))
                    );
                    validate("sky_resolve.wgsl (photo_tonemap)", &rs_src);
                });
            }
        }
    }

    #[test]
    fn station_indoor_tone_preserves_mixed_cct_and_is_noop_outdoors() {
        let mut base = CineUniform::with_camera_v2(52.0, CAM_BITS_ALL, true, None, false);
        base.cam7 = [1.03, 1.0, 0.94, 1.15];
        let mut out = base;
        out.apply_station_indoor(0.0);
        assert_eq!(bytemuck::bytes_of(&out), bytemuck::bytes_of(&base), "0.0 must be bit-identical");

        let mut inside = base;
        inside.apply_station_indoor(1.0);
        assert!((inside.cam6[0] as f64 - CAM_STATION_INDOOR_WB_WARM).abs() < 1e-5, "warm AWB damped: {}", inside.cam6[0]);
        assert!((inside.cam6[1] as f64 - CAM_STATION_INDOOR_WB_COOL).abs() < 1e-5, "cool AWB damped: {}", inside.cam6[1]);
        assert!((inside.cam5[2] as f64 - CAM_STATION_INDOOR_SHADE_SAT).abs() < 1e-5, "shadow chroma preserved: {}", inside.cam5[2]);
        assert_eq!(inside.cam5[0], 0.0, "veiling floor zeroed for crisp deep blacks");
        assert_eq!(inside.cam8[2], 0.0, "outdoor sunlit-meter released underground");
        assert_eq!(inside.cam8[3], 0.0, "outdoor shade-balance released underground");
        assert!((inside.cam3[1] as f64 - CAM_STATION_INDOOR_HIGHLIGHT_ROOM_EV).abs() < 1e-4, "highlight room expanded: {}", inside.cam3[1]);
        assert!((inside.cam9[3] - 1.0).abs() < 1e-6, "station_w carried in cam9.w");
        assert_eq!(inside.cam7[0], 1.0, "outdoor hour WB neutralized underground");
    }

    /// (`--anamorphic-lens` / `--no-anamorphic-lens`) Verifies vintage 2x cinema-prime optical
    /// physics & strict kill-switch parity:
    /// 1. Chroma-preserving multi-coated tints (`H~=220 deg` cobalt-cyan -> deep indigo on cool LEDs,
    ///    `H~=30 deg` amber-gold -> amber-copper on tungsten/sodium lamps & pendants, ruby-crimson on
    ///    taillights & rooftop neon, emerald preserved on green signals).
    /// 2. Filled translucent coated-lens vertical oval counter-ghosts (`1.90x` aspect in `1.8..2.0`)
    ///    are strictly monotonically decreasing from center to edge (mathematically zero hollow O-rings).
    /// 3. Golden-hour/skylight veiling glare & bounded warm red-orange filmic halation stay strictly
    ///    zero on flat sunlit midtones, walls, skies, and dark shadows (zero shadow lift).
    /// 4. Naga WGSL + Apple Metal MSL 2.4 validation across all `(SF_CAM_ANAMORPHIC, SF_CAM_FLARE,
    ///    anamorphic, photoreal, game_cinematic, one_camera)` permutations and `sky_bloom.wgsl`.
    #[test]
    fn anamorphic_prime_optics_spectral_ovals_halation_and_kill_switch_hold() {
        let to_srgb = |l: f64| if l <= 0.0031308 { 12.92 * l } else { 1.055 * l.powf(1.0 / 2.4) - 0.055 };
        let hsv_hue_deg = |rgb: [f64; 3]| -> f64 {
            let mx = rgb[0].max(rgb[1]).max(rgb[2]).max(1e-9);
            let s = rgb.map(|c| to_srgb((c / mx).clamp(0.0, 1.0)));
            let cmax = s[0].max(s[1]).max(s[2]);
            let cmin = s[0].min(s[1]).min(s[2]);
            let d = (cmax - cmin).max(1e-9);
            let h = if (cmax - s[0]).abs() < 1e-9 {
                60.0 * (((s[1] - s[2]) / d).rem_euclid(6.0))
            } else if (cmax - s[1]).abs() < 1e-9 {
                60.0 * ((s[2] - s[0]) / d + 2.0)
            } else {
                60.0 * ((s[0] - s[1]) / d + 4.0)
            };
            h.rem_euclid(360.0)
        };

        // 1. Chroma-preserving hues + outer-feather spectral dispersion.
        let cool_mid = anam_prime_coat_tint([0.88, 1.00, 1.32], 0.44);
        let cool_far = anam_prime_coat_tint([0.88, 1.00, 1.32], 0.96);
        let h_cool_mid = hsv_hue_deg(cool_mid);
        let h_cool_far = hsv_hue_deg(cool_far);
        assert!((208.0..=230.0).contains(&h_cool_mid), "cool LED mid-streak should be cobalt-cyan (~220 deg), got {h_cool_mid:.1}");
        assert!(h_cool_far > h_cool_mid + 3.0 && h_cool_far <= 246.0, "cool LED outer feather should disperse toward deep indigo: {h_cool_mid:.1} -> {h_cool_far:.1}");

        let warm_mid = anam_prime_coat_tint([1.65, 0.90, 0.25], 0.44);
        let warm_far = anam_prime_coat_tint([1.65, 0.90, 0.25], 0.96);
        let h_warm_mid = hsv_hue_deg(warm_mid);
        let h_warm_far = hsv_hue_deg(warm_far);
        assert!((24.0..=38.0).contains(&h_warm_mid), "tungsten/sodium mid-streak should be amber-gold (~30 deg), got {h_warm_mid:.1}");
        assert!(h_warm_far < h_warm_mid - 2.0 && h_warm_far >= 14.0, "tungsten outer feather should disperse toward amber-copper: {h_warm_mid:.1} -> {h_warm_far:.1}");

        let ruby_mid = anam_prime_coat_tint([3.40, 0.32, 0.22], 0.44);
        let ruby_far = anam_prime_coat_tint([3.40, 0.32, 0.22], 0.96);
        assert!(ruby_mid[0] > ruby_mid[1] * 4.0 && ruby_mid[0] > ruby_mid[2] * 4.0, "ruby taillight/neon stays rich ruby-crimson: {ruby_mid:?}");
        assert!(ruby_far[0] > ruby_far[2] * 3.0, "ruby outer feather never turns blue: {ruby_far:?}");

        let green_mid = anam_prime_coat_tint([0.18, 1.30, 0.35], 0.44);
        assert!(green_mid[1] > green_mid[0] * 2.5 && green_mid[1] > green_mid[2] * 1.2, "green signal preserves emerald hue: {green_mid:?}");

        // 2. Filled translucent vertical oval counter-ghosts (1.8x-2.0x aspect, strictly zero hollow O-rings).
        assert!((1.80..=2.00).contains(&ANAM_PRIME_OVAL_ASPECT), "oval aspect in 1.8x..2.0x: {}", ANAM_PRIME_OVAL_ASPECT);
        let center = anam_prime_oval_fill(0.0);
        assert!((center - 1.0).abs() < 1e-9, "oval ghost peaks cleanly at center: {center}");
        let mut prev = center;
        for step in 1..=130 {
            let rn = step as f64 * 0.01;
            let v = anam_prime_oval_fill(rn);
            assert!(v.is_finite() && v >= 0.0 && v <= prev + 1e-12, "oval profile must decrease monotonically (zero hollow O-ring) at rn={rn}: {v} > {prev}");
            prev = v;
        }
        assert!(anam_prime_oval_fill(0.55) > 0.75, "oval interior stays genuinely filled & translucent");
        assert_eq!(anam_prime_oval_fill(1.20), 0.0, "oval vanishes cleanly past feather");

        // 3. Strict luminance threshold gates: zero shadow lift & zero midtone washout.
        for &(wide_y, cur_y) in &[(0.0, 0.0), (0.002, 0.35), (0.025, 1.1), (0.10, 0.02)] {
            assert_eq!(anam_prime_veil_gate(wide_y, cur_y), 0.0, "veil must stay zero at wide_y={wide_y} cur_y={cur_y}");
        }
        assert!(anam_prime_veil_gate(0.36, 0.12) > 0.5, "extreme golden/skylight HDR peak triggers restrained veil");
        for &(ex_y, cur_y) in &[(0.0, 0.0), (0.004, 0.02), (0.015, 0.05), (0.12, 0.85)] {
            assert_eq!(anam_prime_halation_gate(ex_y, cur_y), 0.0, "halation must stay zero on flat walls/skies/shadows: ex={ex_y} cur={cur_y}");
        }
        assert!(anam_prime_halation_gate(0.14, 0.04) > 0.4, "sharp bright-on-dark practical triggers bounded halation");

        // 4. Shader validation (Naga + Apple Metal MSL 2.4) & strict kill-switch parity.
        let validate_msl = |name: &str, src: &str| {
            let module = naga::front::wgsl::parse_str(src).unwrap_or_else(|e| panic!("{name}: {}", e.emit_to_string(src)));
            #[cfg_attr(not(target_os = "macos"), allow(unused_variables))]
            let info = naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
                .validate(&module)
                .unwrap_or_else(|e| panic!("{name}: {e:?}"));
            #[cfg(target_os = "macos")]
            {
                let opts = naga::back::msl::Options { lang_version: (2, 4), ..Default::default() };
                naga::back::msl::write_string(&module, &info, &opts, &naga::back::msl::PipelineOptions::default())
                    .unwrap_or_else(|e| panic!("{name} MSL: {e:?}"));
            }
        };
        for anam_lens in [false, true] {
            for flare in [false, true] {
                for anam_flag in [false, true] {
                    for photoreal in [false, true] {
                        let mut bits = CAM_BITS_ALL & !(CAM_BIT_FLARE | CAM_BIT_ANAMORPHIC);
                        if flare { bits |= CAM_BIT_FLARE; }
                        if anam_lens { bits |= CAM_BIT_ANAMORPHIC; }
                        let f = crate::look::ShaderFeatures {
                            cinematic: true,
                            cinematic_shaders: true,
                            camera: true,
                            camera_bits: bits,
                            anamorphic: anam_flag,
                            photoreal,
                            ..crate::look::ShaderFeatures::ALL
                        };
                        crate::look::with_shader_features(f, || {
                            let post = shader_source();
                            assert!(post.contains(&format!("const SF_CAM_ANAMORPHIC: bool = {anam_lens};")));
                            assert!(post.contains(&format!("const SF_ANAMORPHIC_POST: bool = {anam_lens};")));
                            assert_eq!(post.contains("fn cam_anam_coat_tint("), anam_lens, "heavy anamorphic prime code compiled out when off");
                            validate_msl(
                                &format!("cine_post anam_lens={anam_lens} flare={flare} anam={anam_flag} photoreal={photoreal}"),
                                &post,
                            );
                            let bloom = format!("{}\n{}\n{}", crate::wgsl!("sky_common.wgsl"), bloom_wgsl(true), crate::wgsl!("sky_bloom.wgsl"));
                            assert!(bloom.contains(&format!("const SF_CAM_ANAMORPHIC: bool = {anam_lens};")));
                            validate_msl(&format!("sky_bloom anam_lens={anam_lens}"), &bloom);
                        });
                    }
                }
            }
        }
    }

    #[test]
    fn hyper_tonemap_defaults_off_and_validates_wgsl_with_and_without_anamorphic() {
        let def = crate::look::LookOptions::default();
        assert!(!def.hyper_tonemap, "hyper_tonemap must default off");
        assert!(!crate::look::ShaderFeatures::ALL.hyper_tonemap, "ALL leaves hyper_tonemap off");
        assert!(!crate::look::ShaderFeatures::NONE.hyper_tonemap, "NONE leaves hyper_tonemap off");

        let validate = |label: &str, src: &str| {
            let m = naga::front::wgsl::parse_str(src).unwrap_or_else(|e| panic!("{label}: {}", e.emit_to_string(src)));
            let info = naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
                .validate(&m)
                .unwrap_or_else(|e| panic!("{label} validate: {e:?}"));
            #[cfg(target_os = "macos")]
            {
                let opts = naga::back::msl::Options { lang_version: (2, 4), ..Default::default() };
                naga::back::msl::write_string(&m, &info, &opts, &naga::back::msl::PipelineOptions::default())
                    .unwrap_or_else(|e| panic!("{label} MSL: {e:?}"));
            }
            #[cfg(not(target_os = "macos"))]
            let _ = info;
        };

        // Off must emit zero hyper_tonemap shader code.
        let mut f_off = crate::look::ShaderFeatures::NONE;
        f_off.cinematic = true;
        f_off.camera = true;
        f_off.camera_bits = CAM_BITS_ALL;
        crate::look::with_shader_features(f_off, || {
            let post = shader_source();
            assert!(!post.contains("cam_hyper_tonemap"), "off must strip hyper_tonemap completely");
            assert!(!post.contains("HYPER_VIGNETTE"), "off must omit hyper_tonemap constants");
        });

        // On validates WGSL + Apple Metal MSL cleanly with/without `--anamorphic-lens` and `--photoreal`.
        for anam in [false, true] {
            for photoreal in [false, true] {
                let mut f = crate::look::ShaderFeatures::NONE;
                f.cinematic = true;
                f.camera = true;
                f.camera_bits = if anam { CAM_BITS_ALL | CAM_BIT_ANAMORPHIC } else { CAM_BITS_ALL };
                f.anamorphic = anam;
                f.photoreal = photoreal;
                f.photo_tonemap = true;
                f.cinematic_shaders = true;
                f.auto_exposure_v2 = true;
                f.hyper_tonemap = true;
                for scene in [false, true] {
                    f.scene_tonemap = scene;
                    crate::look::with_shader_features(f, || {
                        validate("cine_camera.wgsl (hyper_tonemap)", &camera_compute_source());
                        validate("look_cine.wgsl (hyper_tonemap)", &shader_source());
                    });
                }
            }
        }
    }

    #[test]
    fn adapt_glare_validates_wgsl_and_metal_msl_across_all_permutations() {
        assert_eq!(CAM_BIT_ADAPT_GLARE & CAM_BITS_ALL, 0, "kept out of CAM_BITS_ALL so tiers stay untouched");
        let validate = |label: &str, src: &str| {
            let m = naga::front::wgsl::parse_str(src).unwrap_or_else(|e| panic!("{label}: {}", e.emit_to_string(src)));
            let info = naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
                .validate(&m)
                .unwrap_or_else(|e| panic!("{label} validate: {e:?}"));
            #[cfg(target_os = "macos")]
            {
                let opts = naga::back::msl::Options { lang_version: (2, 4), ..Default::default() };
                naga::back::msl::write_string(&m, &info, &opts, &naga::back::msl::PipelineOptions::default())
                    .unwrap_or_else(|e| panic!("{label} MSL: {e:?}"));
            }
            #[cfg(not(target_os = "macos"))]
            let _ = info;
        };

        for glare in [false, true] {
            for hyper in [false, true] {
                for anam in [false, true] {
                    for flare in [false, true] {
                        let mut bits = CAM_BITS_ALL & !(CAM_BIT_FLARE | CAM_BIT_ANAMORPHIC);
                        if flare {
                            bits |= CAM_BIT_FLARE;
                        }
                        if anam {
                            bits |= CAM_BIT_ANAMORPHIC;
                        }
                        if glare {
                            bits |= CAM_BIT_ADAPT_GLARE;
                        }
                        let mut f = crate::look::ShaderFeatures::NONE;
                        f.cinematic = true;
                        f.camera = true;
                        f.camera_bits = bits;
                        f.hyper_tonemap = hyper;
                        f.anamorphic = anam;
                        f.auto_exposure_v2 = true;
                        f.cinematic_shaders = true;
                        crate::look::with_shader_features(f, || {
                            let post = shader_source();
                            let comp = camera_compute_source();
                            assert_eq!(post.contains("fn cam_adapt_glare_stars("), glare, "glare={glare}");
                            assert_eq!(post.contains("const SF_CAM_ADAPT_GLARE: bool = true;"), glare);
                            let label = format!("glare={glare} hyper={hyper} anam={anam} flare={flare}");
                            validate(&format!("cine_camera.wgsl ({label})"), &comp);
                            validate(&format!("look_cine.wgsl ({label})"), &post);
                        });
                    }
                }
            }
        }
    }
}

/// (eo-app `--clip`) The lens `t` seconds in, from the keys that give one: `marks` is
/// `(time, focus_m or None for the camera's aim, f_number)` in increasing time. Between two marks
/// the focus is pulled evenly in dioptres and the iris evenly in stops, eased at both ends;
/// `aim_m` stands in where a mark leaves the focus to the aim.
pub fn lens_at(marks: &[(f64, Option<f64>, f64)], t: f64, aim_m: f64) -> Option<(f64, f64)> {
    let (first, last) = (marks.first()?, marks.last()?);
    let dioptres = |m: &(f64, Option<f64>, f64)| 1.0 / m.1.unwrap_or(aim_m).max(0.25);
    let i = marks.partition_point(|m| m.0 <= t);
    let (a, b) = if i == 0 { (first, first) } else if i == marks.len() { (last, last) } else { (&marks[i - 1], &marks[i]) };
    let x = if b.0 > a.0 { ((t - a.0) / (b.0 - a.0)).clamp(0.0, 1.0) } else { 0.0 };
    let x = x * x * (3.0 - 2.0 * x);
    let d = dioptres(a) + (dioptres(b) - dioptres(a)) * x;
    Some((1.0 / d.max(1e-6), a.2 * (b.2 / a.2).powf(x)))
}

#[cfg(test)]
mod clip_lens_tests {
    use super::lens_at;

    #[test]
    fn a_clips_lens_pulls_in_dioptres_and_stops() {
        assert!(lens_at(&[], 1.0, 5.0).is_none());
        let marks = [(1.0, Some(2.0), 2.0), (3.0, Some(20.0), 8.0)];
        let at = |t| lens_at(&marks, t, 7.0).unwrap();
        let near = |a: (f64, f64), b: (f64, f64)| (a.0 - b.0).abs() < 1e-9 && (a.1 - b.1).abs() < 1e-9;
        // held before the first and after the last
        assert!(near(at(0.0), (2.0, 2.0)) && near(at(9.0), (20.0, 8.0)));
        // half way: the mean of the dioptres (0.5 and 0.05), and one stop in two
        assert!(near(at(2.0), (1.0 / 0.275, 4.0)), "{:?}", at(2.0));
        // a mark without a distance holds the camera's aim
        assert!(near(lens_at(&[(0.0, None, 2.8)], 0.5, 7.0).unwrap(), (7.0, 2.8)));
    }

    /// (`--true-sunset`) what the meter gives back at dusk (EV), as cine_camera.wgsl has it.
    fn dusk_give_back(sun_deg: f64, street: f64, room: f64, cap: f64) -> f64 {
        let third = ((4.0 - sun_deg) * 0.85).clamp(0.0, 5.5) / 3.0;
        third.min(cap) * (1.0 - street) * eo_look::math::smoothstep(-6.0, -4.0, sun_deg) * (1.0 - room)
    }

    /// Three measured frames (lab y2 the full correction, c0 with the cap): the two lamplit dusk
    /// streets keep the full correction's exposure, the blue-dusk front is not touched. The rule
    /// before the cap took the streets 1.55 and 1.61 EV down and fails here; away from lamps the
    /// same suns give back the cap, so the rule does act.
    #[test]
    fn a_lamplit_dusk_keeps_its_exposure() {
        let cap = 0.7;
        // (name, sun deg, EV of the full correction, the wanted EV, its tolerance, by a lit street)
        for (name, sun, full, want, tol, street) in [
            ("mission-dusk-rain", -1.7, 12.50, 12.5, 0.3, 1.0),
            ("northbeach-dusk-rain", -1.7, 11.42, 11.5, 0.3, 1.0),
            ("28-reveal-mid", -6.1, 11.67, 11.67, 0.2, 1.0),
        ] {
            let got: f64 = full + dusk_give_back(sun, street, 0.0, cap);
            assert!((got - want).abs() <= tol, "{name}: EV {got:.2}");
        }
        // the camera goes by the sun's height where no lamp stands by
        assert!((dusk_give_back(-1.7, 0.0, 0.0, cap) - cap).abs() < 1e-9);
        assert!(dusk_give_back(-6.1, 0.0, 0.0, cap) == 0.0 && dusk_give_back(-1.7, 0.0, 1.0, cap) == 0.0);
        // and the shader is the same rule
        let w = crate::wgsl!("cine_camera.wgsl");
        for part in [
            "let back = min(clamp((4.0 - sun_deg) * 0.85, 0.0, 5.5) / 3.0, cine.cam10.z);",
            "corr = corr - skyu.more2.w * back * (1.0 - clamp(skyu.fog2.w, 0.0, 1.0)) * smoothstep(-6.0, -4.0, sun_deg)",
            "* (1.0 - clamp(cine.cam10.x, 0.0, 1.0));",
        ] {
            assert!(w.contains(part), "{part}");
        }
    }

    /// (`--room-exposure`) a doorway is made up in stops a second (cine_camera.wgsl): measured at
    /// 10 frames a second on the Beaver door, the eye 1 s in was still 2 stops under its settled
    /// EV 5.5. From a porch metered at EV 12 with the door's 1.5 stops taken before the threshold.
    #[test]
    fn a_doorway_is_made_up_within_a_second() {
        let step = |ev: f64, target: f64, dt: f64| {
            let gap: f64 = target - ev;
            let per_s = if gap > 0.0 { 4.0 } else { 7.0 };
            ev + gap.signum() * gap.abs().min((per_s * dt).max(gap.abs() * (1.0 - (-dt * 2.5).exp())))
        };
        // (log2 gain: EV 12 less the door's 1.5 outside, EV 5.5 inside)
        for (from, to, within_s) in [(-10.5f64, -5.5f64, 1.0f64), (-5.5, -10.5, 0.7)] {
            let (mut ev, dt) = (from, 0.1);
            for k in 1..=(within_s / dt).round() as usize {
                ev = step(ev, to, dt);
                assert!((ev - from).abs() <= (to - from).abs() + 1e-9, "frame {k}: no overshoot");
            }
            assert!((ev - to).abs() <= 0.5, "{from} to {to}: {ev}");
        }
        let w = crate::wgsl!("cine_camera.wgsl");
        for part in ["const CAM_OPEN_EV_S: f32 = 4.0;", "const CAM_CLOSE_EV_S: f32 = 7.0;",
            "ev = st.ev + sign(gap) * min(abs(gap), max(per_s * dt, abs(gap) * (1.0 - exp(-dt * 2.5))));"] {
            assert!(w.contains(part), "{part}");
        }
    }

    /// (`--room-exposure`) a room's picture median is its target: 0.425 by day (a day room, a
    /// shop, a station, a garage), 0.35 after dark (a home by its lamps). Against the n1-int
    /// linear frames (work/LIGHT/room/n3.py) the printed median is on target in every one.
    #[test]
    fn a_rooms_print_median_is_its_target() {
        // the window hold (hyper_tonemap) never turns the curve back
        let hold = |x: f64| {
            let t = ((x - 3.0) / 5.0).clamp(0.0, 1.0);
            x * (-0.8 * t * t * (3.0 - 2.0 * t)).exp2()
        };
        assert!((0..1000).all(|i| hold(3.0 + i as f64 * 0.005) < hold(3.005 + i as f64 * 0.005)));
        let srgb = |v: f64| if v <= 0.0031308 { 12.92 * v } else { 1.055 * v.powf(1.0 / 2.4) - 0.055 };
        let curve = |x: f64, toe: f64| {
            let q = x.powf(1.45);
            let c = q / (1.0 + q);
            c * (c / (c + 0.039)).powf(toe)
        };
        for (target, linear) in [(0.425, 0.151), (0.35, 0.1005)] {
            for toe in [0.27, 0.17] {
                let (mut lo, mut hi) = (-12.0f64, 6.0f64);
                for _ in 0..24 {
                    let at = 0.5 * (lo + hi);
                    if curve(at.exp2(), toe) < linear { lo = at } else { hi = at }
                }
                assert!((srgb(curve(lo.exp2(), toe)) - target).abs() < 0.005, "{target} {toe}");
                // in the picture, never over a plain mid-grey reading (18 %) by 0.6 stop
                assert!((linear / 0.18f64).log2() < 0.6, "{linear}");
            }
        }
        let w = crate::wgsl!("cine_camera.wgsl");
        for part in ["const CAM_ROOM_PRINT_DAY: f32 = 0.151;", "const CAM_ROOM_PRINT_NIGHT: f32 = 0.1005;", "cs.r > CAM_ROOM_SUN_WARM * cs.b",
            "room_ev = log2(0.18 * CAM_CD_PER_UNIT / max(look.key.w, 1e-12) * 100.0 / 12.5) - cine.cam10.y;"] {
            assert!(w.contains(part), "{part}");
        }
    }

    /// A room at night: on the two w-int homes' medians (log2 red over blue of the mid-tones) the
    /// lamps' balance alone leaves doelger's pink room as it was and takes the excess of
    /// short-lot's, whose light came through a doorway; both keep some warmth.
    #[test]
    fn a_room_lit_through_a_door_is_balanced_too() {
        let extra = |median: f64, blue: f64| ((median - blue.log2() - 1.6).max(0.0) * 0.85).min(1.2);
        let (doelger, short_lot) = (extra(2.65, 2.14), extra(3.80, 2.14));
        assert!(doelger == 0.0 && (short_lot - 0.94).abs() < 0.02, "{doelger} {short_lot}");
        let left = |median: f64, e: f64| median - 2.14f64.log2() - e;
        assert!(left(3.80, short_lot) - left(2.65, doelger) < 0.25 && left(3.80, short_lot) > 1.4);
        let (meter, show) = (crate::wgsl!("cine_camera.wgsl"), crate::wgsl!("hyper_tonemap.wgsl"));
        assert!(meter.contains("const CAM_LAMP_KEEP_EV: f32 = 1.6;") && meter.contains("if (cine.cam12.z > 0.0 && cine.cam10.x > 0.0) {"));
        assert!(show.contains("let extra = clamp(cam_state.lo, 0.0, 1.2);"));
    }

    /// (`--room-exposure`) a room's window: the lens spreads it as the camera records it, so the
    /// veil beside it is a few per cent of white and does not grow with how dark the room is.
    #[test]
    fn a_dark_rooms_window_keeps_its_frame() {
        use super::{CAM_BLOOM_CAP, CAM_BLOOM_MIST, CAM_BLOOM_MIST_EV, CAM_BLOOM_VEIL};
        let share = |x: f64| {
            let lc = if x > CAM_BLOOM_CAP { CAM_BLOOM_CAP * (1.0 + (x / CAM_BLOOM_CAP).ln()) } else { x };
            let t = ((lc.log2() - CAM_BLOOM_MIST_EV[0]) / (CAM_BLOOM_MIST_EV[1] - CAM_BLOOM_MIST_EV[0])).clamp(0.0, 1.0);
            lc * (CAM_BLOOM_VEIL + CAM_BLOOM_MIST * t * t * (3.0 - 2.0 * t))
        };
        // short-lot at 13 h: the pane reads 1236 on the room's curve at gain 3736; the pyramid
        // was built at gain 16 and printed at the room's
        let (pane, gain) = (1236.0f64, 3736.0);
        let was = share(pane * 16.0 / gain) * gain / 16.0;
        let now = share(pane.min(8.0));
        assert!(was > 20.0 && now < 0.25 && now / 8.0 < 0.03, "{was} {now}");
        // half of a wide pane's share at its edge lifts a wall at 0.34 by under a third
        assert!(0.34 + 0.5 * now < 0.34 * 1.34);
        assert!(crate::wgsl!("sky_bloom.wgsl").contains("bl_cam_state[22]"));
        assert!(crate::wgsl!("cine_camera.wgsl").contains("st.room_prev = share_now;"));
    }

    /// (`--room-exposure`) outside a door the meter opens no further than the lit side can take:
    /// the wall's top 2 % stays at or under the ceiling whatever the dark asks for.
    #[test]
    fn a_door_does_not_burn_the_wall_beside_it() {
        let open = |ask: f64, lit: f64, corr: f64| ask.clamp(0.0, 1.5).min((0.6 - lit - corr).max(0.0));
        // a shaded porch opens fully, a sunlit wall 0.9 stops under 1 takes 1.5, one at the ceiling none
        assert_eq!(open(2.0, -2.0, 0.0), 1.5);
        assert!((open(2.0, -0.4, 0.0) - 1.0).abs() < 1e-9);
        assert_eq!(open(2.0, 0.9, 0.0), 0.0);
        for lit in [-3.0, -1.0, 0.0, 0.5] {
            assert!(lit + open(2.0, lit, 0.0) <= 0.6 + 1e-9);
        }
        let w = crate::wgsl!("cine_camera.wgsl");
        assert!(w.contains("max(CAM_DOOR_CEIL - lit - corr, 0.0)) * door_w;") && w.contains("if (wa_cum[b] >= 0.98 * total) {"));
    }

    /// (`--far-lamp-light`) a wall over a lit street takes the street's return: half the
    /// hemisphere is ground sending back 0.15 of the lamp map's lux, at any height. With the
    /// film's n01 row 29 frame (road 4053 units under about 30 lux, albedo 0.1; a dark wall 70)
    /// a 10 lux street adds several times what the wall had from the sky.
    #[test]
    fn a_high_wall_takes_the_lit_streets_return() {
        let (rho, ground) = (0.15f64, 0.5f64);
        let unit = 4053.0 / (30.0 * 0.1);
        let wall = unit * 10.0 * rho * ground * 0.3;
        assert!(wall > 2.0 * 70.0 && wall < 905.0, "{wall}: more than the sky gave, less than the sky");
        let w = crate::wgsl!("look_light.wgsl");
        assert!(w.contains("const LK_POOL_RETURN_RHO: f32 = 0.15;") && w.contains("let ground = clamp(0.5 - 0.5 * n.y, 0.0, 1.0);"));
        let f = crate::look::ShaderFeatures { source_lighting: true, pool_return: true, ..crate::look::ShaderFeatures::NONE };
        assert!(f.pool_return_active() && !crate::look::ShaderFeatures { source_lighting: false, ..f }.pool_return_active());
    }

    /// (`--night-exposure`, by a lit street) the ground's median lands 1.5 stops under middle grey
    /// with no second lift: on the z-city-ground 20 h frames (ground 0.32 and 1.23 cd/m2 at the
    /// lamps' 800 x) the old exposure stood 1.7 to 3 stops over.
    #[test]
    fn a_lit_street_is_exposed_for_its_ground() {
        let key = 1.608f64 / 16121.0;
        for (cd, old_gain) in [(0.32f64, 1.197f64), (1.23, 0.801)] {
            let l = (cd * 800.0 * key).log2();
            let gain = (-5.2 - l).clamp(-4.0, 2.0);
            let over = old_gain.log2() + 0.8 - gain;
            assert!((0.9..3.5).contains(&over), "{cd}: {over}");
        }
        let (meter, show) = (crate::wgsl!("cine_camera.wgsl"), crate::wgsl!("hyper_tonemap.wgsl"));
        assert!(meter.contains("const CAM_NIGHT_GROUND_X: f32 = -5.2;") && show.contains("* (1.0 - held_night));"));
        assert!(crate::wgsl!("look_light.wgsl").contains("const LK_FL_FRONT: f32 = 0.2;"));
    }

    /// (`--night-exposure`) the night toe: a mirror of the meter's slope and `cam_night_toe`. A dim
    /// wide view's darkest fifth comes up off black, a lit street's frame is left as it was, what
    /// stands over the anchor never moves, and the curve stays monotone for any slope.
    #[test]
    fn the_night_toe_opens_dark_views_and_leaves_lit_streets() {
        let toe_of = |dim_ev: f64| 1.0 - ((-4.0 + 6.4) / (-4.0 - dim_ev).max(1e-3)).clamp(0.5, 1.0);
        let apply = |ev: f64, toe: f64| if ev >= -4.0 { ev } else { ev + ((-4.0 - ev) * toe).min(3.0) };
        // film frames of the n1 pictures: overlook -9, ferry -7, rain street -5.2
        assert!((toe_of(-9.0) - 0.5).abs() < 1e-9 && toe_of(-7.0) > 0.15 && toe_of(-7.0) < 0.25 && toe_of(-5.2) == 0.0);
        assert!(apply(-10.0, toe_of(-9.0)) > -8.0, "black ground is read");
        for toe in [0.0, 0.2, 0.5] {
            let mut last = f64::MIN;
            for i in 0..1600 {
                let out = apply(-16.0 + i as f64 * 0.01, toe);
                assert!(out >= last);
                last = out;
            }
            assert_eq!(apply(-3.0, toe), -3.0);
        }
        let w = crate::wgsl!("cine_camera.wgsl");
        for part in ["const CAM_NIGHT_TOE_WANT: f32 = -6.4;", "const CAM_NIGHT_TOE_SLOPE: f32 = 0.5;", "if (wa_cum[b] >= 0.2 * total) {"] {
            assert!(w.contains(part), "{part}");
        }
        assert!(crate::wgsl!("hyper_tonemap.wgsl").contains("return x * min(pow(y / 0.0625, -toe), 8.0);"));
    }

    /// (`--room-local-exposure`) a mirror of the grid (cam_build, cam_blur) and `cam_room_local`
    /// over a picture that changes only across: at an edge of 6 stops neither side's level leaves
    /// its own by 0.1 stop beyond 1 % of the width, and inside an area a texture keeps its contrast.
    #[test]
    fn local_exposure_leaves_no_halo() {
        const W: usize = 1280;
        let (lo, span, nz) = (-16.0f64, 26.0f64, 32usize);
        let cells = W.div_ceil(32);
        let run = |light: &dyn Fn(usize) -> f64| -> Vec<f64> {
            let mut g = vec![[0.0f64; 2]; cells * nz];
            for x in (0..W).step_by(4) {
                let p = (((0..4).map(|i| light(x + i).exp2()).sum::<f64>() / 4.0).log2() - lo) / span;
                let z = ((p * nz as f64) as usize).min(nz - 1);
                g[x / 32 * nz + z][0] += p * 8.0 / 64.0;
                g[x / 32 * nz + z][1] += 8.0 / 64.0;
            }
            let at = |g: &[[f64; 2]], c: isize, z: isize| {
                if c < 0 || c >= cells as isize || z < 0 || z >= nz as isize { [0.0; 2] } else { g[c as usize * nz + z as usize] }
            };
            let blurred: Vec<[f64; 2]> = (0..cells * nz)
                .map(|i| {
                    let (c, z) = ((i / nz) as isize, (i % nz) as isize);
                    let mut s = [0.0; 2];
                    for (dc, wc) in [(-1, 0.25), (0, 0.5), (1, 0.25)] {
                        for (dz, wz) in [(-1, 0.25), (0, 0.5), (1, 0.25)] {
                            let v = at(&g, c + dc, z + dz);
                            s = [s[0] + wc * wz * v[0], s[1] + wc * wz * v[1]];
                        }
                    }
                    s
                })
                .collect();
            let knee = |x: f64| if x >= 0.5 { x } else { 0.5 * (x + 0.5).max(0.0).powi(2) };
            (0..W)
                .map(|x| {
                    let own = ((light(x) - lo) / span).clamp(0.0, 1.0);
                    let fx = ((x as f64 + 0.5) / 32.0 - 0.5).clamp(0.0, (cells - 1) as f64);
                    let mut s = [0.0; 2];
                    for (k, wk) in [(-1.0, 1.0), (0.0, 2.0), (1.0, 1.0)] {
                        let fz = ((own + k * 2.0 / nz as f64) * nz as f64 - 0.5).clamp(0.0, (nz - 1) as f64);
                        for (c, wc) in [(fx as usize, 1.0 - fx.fract()), ((fx as usize + 1).min(cells - 1), fx.fract())] {
                            for (z, wz) in [(fz as usize, 1.0 - fz.fract()), ((fz as usize + 1).min(nz - 1), fz.fract())] {
                                let v = blurred[c * nz + z];
                                s = [s[0] + wk * wc * wz * v[0], s[1] + wk * wc * wz * v[1]];
                            }
                        }
                    }
                    let region = if s[1] > 1e-5 { s[0] / s[1] } else { own };
                    // (the frame's gain puts the dim side's level, light -2, at the anchor)
                    let over = lo + region * span - (-2.0);
                    light(x) + 0.25 * knee(-over - 2.0) - 0.65 * knee(over - 1.5)
                })
                .collect()
        };
        for edge in [656usize, 640, 671] {
            let out = run(&|x| if x < edge { -2.0 } else { 4.0 });
            for x in 0..W {
                if x.abs_diff(edge) > W / 100 {
                    let level = if x < edge { out[0] } else { out[W - 1] };
                    assert!((out[x] - level).abs() < 0.1, "{edge} {x} {} {level}", out[x]);
                }
            }
            assert!(out[W - 1] - out[0] > 2.5 && (out[0] + 2.0).abs() < 0.1, "the bright side stays the brightest");
        }
        // a texture of 1.5 stops in a patch 4 stops over keeps at least four fifths of its contrast
        let out = run(&|x| 2.0 + if x / 8 % 2 == 0 { 0.0 } else { 1.5 });
        assert!(out[648] - out[640] > 1.2, "{}", out[648] - out[640]);
        let w = crate::wgsl!("hyper_tonemap.wgsl");
        for part in ["const CAM_LOCAL_ANCHOR: f32 = 0.3;", "const CAM_LOCAL_OVER: vec2<f32> = vec2<f32>(1.5, 0.65);",
            "const CAM_LOCAL_UNDER: vec2<f32> = vec2<f32>(2.0, 0.25);", "let z = own + f32(k) * 2.0 / f32(CAM_GRID_Z);"] {
            assert!(w.contains(part), "{part}");
        }
    }

    /// The cut reaches the frame that is drawn: updates that draw nothing (a view that settles, a
    /// teleport's first pump) used to wipe it, and the exposure of the last place stayed.
    #[test]
    fn a_cut_lasts_until_a_frame_is_drawn() {
        let cut = crate::cine_post::Cut::default();
        cut.set(2);
        for _ in 0..3 {
            cut.set(0);
            assert_eq!(cut.level(), 2, "nothing drawn yet");
        }
        cut.drawn();
        assert_eq!(cut.level(), 2, "the frame that was drawn had it");
        cut.set(0);
        assert_eq!(cut.level(), 0, "one frame only");
        cut.set(1);
        cut.set(2);
        assert_eq!(cut.level(), 2);
        let src = include_str!("cine_post.rs");
        assert_eq!(src.matches("\n        self.jumped.drawn();\n").count(), 2, "both ways the meter is drawn");
    }

    /// (`--room-exposure`) a cut: two readings far apart and a jumped eye, the meter is the
    /// second at once, and follows its reading while the room's light settles; a walk does not.
    #[test]
    fn a_cut_starts_the_meter_at_its_own_reading() {
        // (cine_camera.wgsl: `cut` or a settling frame takes the target; else the crossing's step)
        let frame = |ev: f64, target: f64, cut: bool, settle: &mut f64, dt: f64| {
            if cut {
                *settle = -1.0;
                return target;
            }
            if *settle < 0.0 {
                *settle = (*settle + dt).min(0.0);
                return target;
            }
            ev + (target - ev).signum() * (target - ev).abs().min(4.0 * dt)
        };
        let (mut settle, dt) = (0.0, 1.0 / 60.0);
        let (street, room) = (-2.5, -7.9);
        let first = frame(street, room, true, &mut settle, dt);
        assert_eq!(first, room);
        assert_eq!(frame(first, room - 0.7, false, &mut settle, dt), room - 0.7, "the light still settling");
        let mut no_cut = 0.0;
        assert!((frame(street, room, false, &mut no_cut, dt) - street).abs() < 0.1, "a walk adapts over time");
        let w = crate::wgsl!("cine_camera.wgsl");
        for part in ["let jumped = cine.cam11.w > 1.5 ||", "crossing = -CAM_SETTLE_S;", "} else if (!cut && crossing < 0.0) {"] {
            assert!(w.contains(part), "{part}");
        }
        let at = ([0.0f32, 1.6, 0.0], [1.0f32, 0.0, 0.0]);
        let level = |eye, fwd| crate::look::eye_jumped(at, (eye, fwd));
        assert_eq!(level([0.0, 1.6, 1.5], [1.0, 0.0, 0.0]), 1);
        assert_eq!(level(at.0, [0.0, 0.0, 1.0]), 1);
        assert_eq!(level([30.0, 1.6, 0.0], [1.0, 0.0, 0.0]), 2);
        assert_eq!(level([0.05, 1.6, 0.0], [0.99, 0.0, 0.14]), 0);
    }

    /// (`--room-exposure`) deep shade by day reads (cine_camera.wgsl), from the c0 frames: the
    /// metered mean, the 90th percentile (both log2 of the hour-exposed light) and the hour's
    /// EV100 14.48. A porch at 39 cd/m2 wants EV 8.5 to 9.5, a shaded front at 270 EV 10.8 to 11.3;
    /// a view with sunlit parts is left as it is.
    #[test]
    fn deep_shade_by_day_is_opened() {
        let smooth = eo_look::math::smoothstep;
        let shade = |p90: f64| 1.0 - smooth(-4.5, -3.5, p90);
        for (name, mean, p90, gain_ev, low, high) in [
            ("05_front_door_from_the_last_steps", -8.95, -7.36, 3.32, 8.5, 9.5),
            ("02_passing_the_garage_door", -6.33, -5.41, 2.50, 10.8, 11.3),
        ] {
            let lifted: f64 = (-1.5 - 0.75 * mean as f64).clamp(0.0, 5.0);
            let got = gain_ev + (lifted.max(gain_ev) - gain_ev) * shade(p90);
            let ev = 14.48 - got;
            assert!((low..=high).contains(&ev), "{name}: EV {ev:.2}");
        }
        // sunlit streets (mission-day, castro-day: p90 about -2.2 and -2.5): nothing
        assert!(shade(-2.2) == 0.0 && shade(-2.5) == 0.0);
        let w = crate::wgsl!("cine_camera.wgsl");
        for part in ["const CAM_SHADE_P90: vec2<f32> = vec2<f32>(-4.5, -3.5);", "const CAM_SHADE_KEY: vec2<f32> = vec2<f32>(-1.5, -0.75);",
            "const CAM_SHADE_MOST_EV: f32 = 5.0;"] {
            assert!(w.contains(part), "{part}");
        }
    }
}
