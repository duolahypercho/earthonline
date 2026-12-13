//! (`--sensor-noise`, plan step CA1/CA2, with `--one-camera`) The one camera's
//! noise is a sensor's: added to the exposed scene light before the response,
//! its variance growing with the signal (photon shot noise) and with the ISO
//! the camera picks for the scene, at the level real photographs show at the
//! size the frames are judged at. It replaces the look's display grain.
//!
//! The finding it answers (rounds/r2/camera critic, most-named tell): an even,
//! coloured grain over the whole frame, sky included, read as an undenoised
//! render. Measured with `native/tools/critic/noise_level.py` (Immerkaer's
//! operator, the flattest tenth of 16 px blocks per band of display level) at
//! the pairs' scale (16:9, 1920 x 1080):
//!
//! - The renderer's own noise is small: the scene light before the meter and the
//!   grain (`--scene-light-capture`), shown through a plain response with no
//!   grain, reads 0.24 to 0.51 code values in the mid bands (s1, s5, e1).
//! - The display grain is what the critic saw: with it, the mid bands (Y 32 to
//!   127) read 1.39 to 1.53 code values (median of 16 stills); ten real
//!   photographs of the city read 0.95 to 1.16 (median, texture included) with
//!   a lower quartile under 0.6 code values. The grain is a correlated pattern
//!   a little over a pixel across, so the operator under-reads it: the
//!   difference is larger than these numbers say.
//!
//! The model: per pixel, sigma^2 = g a x + g^2 b on the exposed luminance x
//! (display-linear, the meter's average at 0.18), as luminance only (the
//! chromaticity kept), white from pixel to pixel (a downscaled sensor's noise
//! is), a new draw each frame.
//!
//! - `a` (`SHOT_A`): the median over display bands of the lower quartile, over
//!   the ten photographs, of sigma^2 / x after the 8-bit quantisation's own
//!   variance (1/12 of a code value squared) is taken off, with the sRGB slope
//!   at the band's centre converting code values to linear light: 8.7e-6. At
//!   middle grey that is a sigma of 0.69 % (0.38 code values), at the 8-bit
//!   floor, as the photographs at this size are.
//! - `b` (`READ_B`): the read floor is not resolved by daylight photographs (the
//!   darkest band's variance, 3.6e-8, is under the shot term there), so 0 until
//!   a night photograph measures it.
//! - Chroma: the photographs' Cb and Cr noise at this size equals the 8-bit
//!   floor (0.24 to 0.34 code values, quantisation alone gives 0.29), so the
//!   noise has no chroma share.
//! - `g`, the ISO over base: eo-look `tone::camera_iso` (the reference sheet's
//!   phone camera: f/1.8, 1/30 s slowest, ISO 50 to 3200) at the scene's EV100,
//!   read from the meter as a reflected-light meter does (ISO 2720,
//!   K = 12.5 cd s / m^2): the average luminance is the luminance the one
//!   camera puts at 0.18. Shot noise's variance is proportional to the gain
//!   (each stop of ISO halves the photons collected), the read floor's to its
//!   square. Daylight is at base ISO (g = 1).
//!
//! The source records: engine-loop refs/camera/SOURCES.md and
//! rounds/r3/camera/noise (real-pairs.json, the fit).
//!
//! Off (the default) the shaders are the ones before, text for text apart from
//! one `const SF_SENSOR_NOISE: bool = false;` and its constants.

use std::sync::OnceLock;

/// The command-line switch (off unless given; acts only with `--one-camera`).
pub const SWITCH: &str = "--sensor-noise";

/// Shot-noise variance per unit of exposed display-linear luminance at base ISO
/// (measured: see the module's notes).
pub const SHOT_A: f64 = 8.7e-6;

/// Read-noise variance at base ISO (not resolved by the daylight photographs).
pub const READ_B: f64 = 0.0;

/// The gain over base ISO for a scene of EV100 `ev100` (eo-look `tone::camera_iso`).
pub fn gain(ev100: f64) -> f64 {
    (eo_look::tone::camera_iso(ev100) / eo_look::tone::CAMERA_ISO_BASE).max(1.0)
}

/// The noise sigma (display-linear) at exposed luminance `y` for EV100 `ev100`.
pub fn sigma(y: f64, ev100: f64) -> f64 {
    let g = gain(ev100);
    (g * SHOT_A * y.max(0.0) + g * g * READ_B).sqrt()
}

/// The scene's EV100 from the one camera's exposure: the luminance (cd/m^2) it
/// puts at 0.18 is the frame's metered average L, and EV100 = log2(L 100 / K).
/// `exposure` is the renderer's units to display-linear (the hour's x the
/// meter's gain), `cd_per_unit` the renderer's unit in cd/m^2.
pub fn ev100_of_exposure(exposure: f64, cd_per_unit: f64) -> f64 {
    let l = 0.18 * cd_per_unit / exposure.max(1e-30);
    (l * 100.0 / eo_look::phys::METER_K).log2()
}

/// Whether `args` turn it on (the last of `--sensor-noise` / `--no-sensor-noise` wins).
pub fn in_args(args: &[String]) -> bool {
    let mut on = false;
    for a in args {
        if a == SWITCH {
            on = true;
        } else if a == "--no-sensor-noise" {
            on = false;
        }
    }
    on
}

/// Whether this process runs with it (read once from the command line).
pub fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| in_args(&std::env::args().collect::<Vec<_>>()))
}

/// The shader constants (the post pass's source).
pub fn wgsl(on: bool) -> String {
    let f = |v: f64| format!("{:?}", v as f32);
    let t = eo_look::tone::CAMERA_F_NUMBER * eo_look::tone::CAMERA_F_NUMBER / eo_look::tone::CAMERA_SLOWEST_S;
    format!(
        "const SF_SENSOR_NOISE: bool = {on};\nconst SN_SHOT_A: f32 = {};\nconst SN_READ_B: f32 = {};\nconst SN_CD_PER_UNIT: f32 = {};\nconst SN_METER_K: f32 = {};\nconst SN_ISO_LIMIT_EV: f32 = {};\nconst SN_ISO_BASE: f32 = {};\nconst SN_ISO_MAX: f32 = {};\n",
        f(SHOT_A),
        f(READ_B),
        f(eo_look::phys::lux_per_unit()),
        f(eo_look::phys::METER_K),
        f(t.log2()),
        f(eo_look::tone::CAMERA_ISO_BASE),
        f(eo_look::tone::CAMERA_ISO_MAX),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    /// By day the camera is at base ISO and the noise at middle grey is the
    /// measured 0.69 %; at night (EV100 4) the ISO rises and the noise with
    /// the square root of the gain.
    #[test]
    fn sensor_noise_follows_the_shot_noise_and_the_iso() {
        assert_eq!(gain(14.0), 1.0);
        let day = sigma(0.18, 14.0) / 0.18;
        assert!((day - 0.0069).abs() < 2e-4, "{day}");
        let night = sigma(0.18, 4.0);
        let g = gain(4.0);
        assert!(g > 8.0 && g <= 64.0, "{g}");
        assert!((night / sigma(0.18, 14.0) - g.sqrt()).abs() < 1e-9);
        // brighter pixels carry more noise in linear light, less as a share
        assert!(sigma(0.72, 14.0) > sigma(0.18, 14.0) && sigma(0.72, 14.0) / 0.72 < day);
        assert_eq!(sigma(0.0, 14.0), 0.0);
    }

    #[test]
    fn sensor_noise_reads_the_ev_from_the_exposure() {
        // the exposure that puts 1000 cd/m^2 at 0.18: EV100 = log2(1000 x 100 / 12.5) = 12.97
        let k = 16000.0;
        let e = 0.18 * k / 1000.0;
        assert!((ev100_of_exposure(e, k) - (8000.0f64).log2()).abs() < 1e-9);
    }

    #[test]
    fn sensor_noise_switch_reads_the_last_form() {
        let s = |v: &[&str]| in_args(&v.iter().map(|x| x.to_string()).collect::<Vec<_>>());
        assert!(!s(&[]));
        assert!(s(&["--sensor-noise"]));
        assert!(!s(&["--sensor-noise", "--no-sensor-noise"]));
        assert!(wgsl(false).contains("const SF_SENSOR_NOISE: bool = false;"));
        assert!(wgsl(true).contains("const SF_SENSOR_NOISE: bool = true;"));
    }
}
