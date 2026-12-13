//! (`--one-camera`, plan step CA1, first slice) One camera: the frame metered
//! and rendered as a stills camera with a plain response records it, with no
//! look stage tuned by eye between the light and the display.
//!
//! CA0 (`--scene-light-capture`) assigned the dark shade to the display chain,
//! not the light: in the play look the meter's middle grey lands at display
//! 0.064 to 0.088 and the log-log slope about grey is 1.7 to 2.1, where a plain
//! camera's is 1.0 (rounds/r1/camera, Docs/EARTH-ENGINE-PLAN.md 5.18). With
//! this switch, inside the cinematic camera (`--cine-camera`):
//!
//! - **The meter** reads the frame's arithmetic mean luminance, by the meter's
//!   own weights (`cam_meter_weight`), as a reflected-light meter does
//!   (ISO 2720: N^2/t = L S / K, L the average scene luminance), and puts it at
//!   middle grey. No key offset, no sunlit hold, and none of the look's
//!   lift and cut limits about the hour's exposure. Adaptation over time is
//!   the meter's as before.
//! - **The response** is plain: display-linear luminance is the exposed scene
//!   luminance (slope 1 in log-log, middle grey at `GREY_DISPLAY`) up to the
//!   knee, then a parabola that flattens at the saturation exposure
//!   (`SATURATION_OVER_GREY` times middle grey's) and holds 1.0 over it. The
//!   colour is scaled by the luminance's ratio (its chromaticity kept), and the
//!   display gamut's soft edge (`cam_gamut`) takes a channel over 1.
//! - **Skipped**: the local exposure, the highlight push, the shade balance,
//!   the shade's chroma pull and veil floor, the filmic finish and the hour's
//!   grade table. Kept: white balance, the lens (vignette, bloom, flare), the
//!   sharpen and the grain.
//!
//! Sources (refs/camera/SOURCES.md in the engine-loop harness):
//! - ISO 12232 standard output sensitivity: S_SOS = 10 lx s / H_SOS, H_SOS
//!   the exposure giving 118 in 8-bit output, 18 % of saturation in linear
//!   light. A metered tone is recorded as a medium tone (ISO 2720 meters).
//! - ISO 12232 saturation-based speed: S_sat = 78 lx s / H_sat, H_sat the
//!   largest exposure not clipped. A camera rated the same on both scales
//!   clips at 78 / 10 = 7.8 times the exposure that records 0.18.
//!
//! Not measured: the shape between the knee and the clip (C1 parabola, the
//! knee follows from the two ends), the camera's response under the noise
//! floor, and the 0.3-stop question of the lens transmittance factor q in
//! the meter's focal-plane exposure. CA8's raw chart frames replace them.
//!
//! Off (the default) the shaders are the ones before, text for text apart from
//! one `const SF_ONE_CAMERA: bool = false;`.

use std::sync::OnceLock;

/// The command-line switch (off unless given).
pub const SWITCH: &str = "--one-camera";

/// Display-linear value of the metered average (ISO 12232 SOS: 118 / 255 in
/// sRGB, 18 % of saturation in linear light).
pub const GREY_DISPLAY: f64 = 0.18;

/// The saturation exposure over the SOS grey exposure: 78 / 10.
pub const SATURATION_OVER_GREY: f64 = 7.8;

/// Where the response clips (display-linear input): 0.18 x 7.8 = 1.404.
pub fn clip_input() -> f64 {
    GREY_DISPLAY * SATURATION_OVER_GREY
}

/// The knee: a parabola from y = x with slope 1 to y = 1 with slope 0 at the
/// clip reaches half the run, so the knee is 2 - clip (0.596, +1.73 EV).
pub fn knee() -> f64 {
    2.0 - clip_input()
}

/// The response on luminance (display-linear in, display-linear out); CPU
/// reference of look_cine_camera.wgsl `cam_one_response_y`.
pub fn response_y(y: f64) -> f64 {
    let (k, s) = (knee(), clip_input());
    if !(y > 0.0) {
        0.0
    } else if y <= k {
        y
    } else if y < s {
        let t = y - k;
        k + t - t * t / (2.0 * (s - k))
    } else {
        1.0
    }
}

/// The meter's numeric guard (EV either way of the hour's exposure) in place of
/// the look's lift and cut limits: under the 12 EV jump that snaps the meter.
pub const RANGE_EV: f64 = 10.0;

/// A still is taken once the meter has reached its reading: the exposure in use
/// within this many EV of the one the frame's average calls for (a photographer's
/// half-press). CA1's measurement found the play look's stills taken mid-adaptation
/// (the capture's pixel test passes while the exposure still drifts a few
/// hundredths of a stop per check).
pub const SETTLED_EV: f64 = 0.05;

/// The meter's gap (EV): log2 of the exposure the frame's average calls for
/// (`log2 0.18 - mean`, `CamState`'s third word, with the switch on) less the one
/// in use (`log2 gain`, its second). None without the cinematic camera or before a
/// frame has been metered.
pub fn meter_gap_ev(ctx: &crate::GpuContext, renderer: &crate::Renderer) -> anyhow::Result<Option<f64>> {
    let Some(sb) = renderer.look.cine().and_then(|c| c.camera_state_buffer()) else {
        return Ok(None);
    };
    let b = ctx.device.create_buffer(&wgpu::BufferDescriptor { label: Some("one-camera-meter"), size: 32, usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
    let mut enc = ctx.device.create_command_encoder(&Default::default());
    enc.copy_buffer_to_buffer(sb, 0, &b, 0, 32);
    crate::pace::submit(&ctx.queue, [enc.finish()]);
    let s = crate::read_mapped(ctx, &b)?;
    let w = |k: usize| f32::from_le_bytes(s[4 * k..4 * k + 4].try_into().unwrap()) as f64;
    let (gain, mean, init) = (w(1), w(2), w(4));
    Ok(meter_gap(gain, mean, init))
}

/// `meter_gap_ev` on the state's words (gain, mean, init).
pub fn meter_gap(gain: f64, mean: f64, init: f64) -> Option<f64> {
    (init > 0.5 && gain > 0.0 && mean.is_finite()).then(|| (GREY_DISPLAY.log2() - mean) - gain.log2())
}

/// Whether `args` turn it on (the last of `--one-camera` / `--no-one-camera` wins).
pub fn in_args(args: &[String]) -> bool {
    let mut on = false;
    for a in args {
        if a == SWITCH {
            on = true;
        } else if a == "--no-one-camera" {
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

/// The shader constants (both the meter's and the post pass's sources).
pub fn wgsl(on: bool) -> String {
    let f = |v: f64| format!("{:?}", v as f32);
    format!(
        "const SF_ONE_CAMERA: bool = {on};\nconst ONE_CAM_KNEE: f32 = {};\nconst ONE_CAM_CLIP: f32 = {};\nconst ONE_CAM_RANGE_EV: f32 = {};\n",
        f(knee()),
        f(clip_input()),
        f(RANGE_EV)
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Middle grey lands at 0.18, the slope about it is 1, and the curve
    /// clips at 7.8 x grey's exposure, smooth (C1) at the knee.
    #[test]
    fn one_camera_response_is_plain_about_grey_and_clips_at_saturation() {
        assert_eq!(response_y(0.18), 0.18);
        let slope = |y: f64| ((response_y(y * 1.01)).log2() - (response_y(y / 1.01)).log2()) / (2.0 * 1.01f64.log2());
        for ev in [-6.0, -3.0, -1.0, 0.0, 1.0, 1.7] {
            assert!((slope(0.18 * 2f64.powf(ev)) - 1.0).abs() < 1e-6, "ev {ev}");
        }
        assert!((clip_input() - 1.404).abs() < 1e-9);
        assert!((response_y(clip_input()) - 1.0).abs() < 1e-12);
        assert_eq!(response_y(10.0), 1.0);
        let k = knee();
        let d = |y: f64| (response_y(y + 1e-6) - response_y(y - 1e-6)) / 2e-6;
        assert!((d(k - 1e-4) - d(k + 1e-4)).abs() < 1e-3);
        let mut last = 0.0;
        for i in 1..2000 {
            let y = i as f64 * 1e-3;
            let r = response_y(y);
            assert!(r >= last && r <= 1.0);
            last = r;
        }
    }

    #[test]
    fn one_camera_meter_gap_reads_the_state() {
        assert_eq!(meter_gap(1.0, 0.0, 0.0), None);
        let g = meter_gap(2.0, 0.18f64.log2() - 1.5, 1.0).unwrap();
        assert!((g - 0.5).abs() < 1e-12);
    }

    #[test]
    fn one_camera_switch_reads_the_last_form() {
        let s = |v: &[&str]| in_args(&v.iter().map(|x| x.to_string()).collect::<Vec<_>>());
        assert!(!s(&[]));
        assert!(s(&["--one-camera"]));
        assert!(!s(&["--one-camera", "--no-one-camera"]));
        assert!(wgsl(false).contains("const SF_ONE_CAMERA: bool = false;"));
        assert!(wgsl(true).contains("const SF_ONE_CAMERA: bool = true;"));
    }
}
