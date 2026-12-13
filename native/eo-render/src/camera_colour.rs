//! (`--camera-colour`, plan step CA1/CA7, the display grade's colour) The
//! camera's colour rendering: how much of a colour's chroma the display shows
//! at each display lightness, as one grade for every hour, weather and place.
//!
//! The colour match of 2026-12-10 (colourmatch.py over the play look's
//! frames, against real San Francisco photographs and the reference title's
//! gameplay frames of the same scene type) found the frames greyer than both
//! references in the mid-tones and highlights of every scene type but the
//! park, while the shadows matched: day street mid-tone saturation 0.034
//! against 0.076 (target) and 0.073 (photographs), highlight 0.028 against
//! 0.039 and 0.055, the clean sky's chroma 0.028 against 0.050 and 0.088.
//! A ledger of the chain (the scene light's chromaticity at the display's
//! lightness, CA0's capture beside the PNG) put the cause in two places:
//!
//! - **Mid-tones:** the display keeps the scene's chroma (1.09 times it), as
//!   the hue-preserving curve (`--camera-hue`) is built to. A camera's
//!   rendering does not: its curve acts on each channel, which multiplies the
//!   chroma of a mid-tone by about the curve's log-log slope there (1.3 gives
//!   1.28-1.33, 1.9 gives 1.80-2.02 on three wall and paint colours at grey;
//!   the play look's mid-tone slope is 1.29-2.96, rounds r2/camera).
//! - **Highlights and sky:** the chain keeps 0.61 of the scene's chroma (the
//!   hue curve's fade over `CAM_HUE_EV` and the shoulder's pull to white).
//!
//! This stage, after the hour's grade table and the gamut's soft edge, scales
//! each pixel's Oklab chroma (its lightness and hue kept) by
//! `g = 1 + (G(L) - 1) v(C) n(C)`:
//! - `G(L)` piecewise linear in display lightness through `KNOTS_L` /
//!   `GAIN` (none at and under the shadow band's top, middle grey, sunlit
//!   and sky);
//! - `v(C) = 1 / (1 + (C / C_SOFT)^2)`: a colour already strong gains less,
//!   so a saturated material is not pushed past its photograph;
//! - `n(C) = smoothstep(C_NEUTRAL_LO, C_NEUTRAL, C)`: a grey and a faint tint
//!   stay as they are (the photographs' sunlit asphalt reads Oklab C 0.001 to
//!   0.003 and photograph B's sunlit sidewalk C 0.021, where card7a's reads
//!   0.025 before this stage; their mid-tones are bimodal, greys and strong
//!   colours, where ours pile up in faint tints), so only what is already a
//!   colour gains;
//!
//! then back to linear light and through `cam_gamut` (a colour past the
//! display's edge is darkened and desaturated along its own hue, never clipped
//! a channel at a time).
//!
//! **Values.** Fitted, not tuned by eye: `GAIN`, `C_SOFT`, `C_NEUTRAL_LO` and
//! `C_NEUTRAL` minimise, over every scene type at once with one parameter set, the
//! distance of the frames' colour metrics (chroma mean and p90, saturation in
//! shadow, mid-tone and highlight bands, clean-sky chroma, foliage chroma) to
//! the owner's aim (2026-12-10): the midpoint of the target's gameplay grade
//! and the photographs where they agree, the nearer end of the two where they
//! disagree; a move of the neutral balance (read on the pixels that were
//! near-neutral before) away from the photographs costs as well, and so does
//! any metric that ends further from its aim than it began and outside the
//! measure's tolerance (the owner's rule: a change that moves colour away
//! from both references is a regression). The fit also grades the day
//! street's chroma spread (mid-tone share at C >= 0.06 and at 0.01-0.035,
//! the lower frame's bright share at C >= 0.035) against the same reference
//! sets, and holds the chroma of the pixels that were near-neutral and not
//! sky before (tolerance 0.002, the chroma of the photographs' sunlit
//! asphalt).
//! Fit and residuals: the engine loop's round w2r1/camera (`fit_colour3.py`,
//! `fit3b-on-before.json`), on the round's 22-frame before capture (engine
//! /camera 94d53719, play look). Cost 196.6 before, 190.1 after (penalty 1.3).
//!
//! The second fit (gain 2.0 and 3.14, `C_SOFT` 0.0275, an ease from 0 to
//! 0.019) moved the scene medians toward both references, but drawn it
//! turned faint tints into middle ones: card7a's sunlit sidewalk went from
//! C 0.025 to 0.048 (cream; photograph B's sunlit sidewalk reads 0.021), and the lower frame's bright share at
//! C >= 0.035 from 0.00-0.24 to 0.66-0.95, past both references.
//!
//! The first fit (gain 1.6, 1.5, 3.0 at L 0.30, 0.56, 0.86) moved the day
//! street's shadow saturation from 0.076 to 0.097, away from both references
//! (0.066 and 0.074), and foliage chroma past both: the shadows already
//! matched, so the first knot now sits at the shadow band's top (L 0.37) with
//! no gain there or below.
//!
//! Off (the default) the shaders are the ones before, text for text apart from
//! the constants this module writes (`SF_CAM_COLOUR` false).

use std::sync::OnceLock;

/// The command-line switch (off unless given).
pub const SWITCH: &str = "--camera-colour";
/// Its off form.
pub const SWITCH_OFF: &str = "--no-camera-colour";

/// Display Oklab lightness of the gain's knots: the top of colourmatch's
/// shadow band (L 0.37, linear Y about 0.05), middle grey (Oklab L of linear
/// 0.18 is 0.565), sunlit ground and sky.
pub const KNOTS_L: [f64; 3] = [0.37, 0.56, 0.86];

/// The chroma gain at each knot (`KNOTS_L`), constant past the ends: none in
/// the shadows (held at 1: they matched both references), then fitted (round
/// w2r1, `fit3b-on-before.json`: 1.0 at middle grey, 1.75 at the sunlit knot).
pub const GAIN: [f64; 3] = [1.0, 1.0, 1.75];

/// The chroma at which the gain over 1 is halved (Oklab C; fitted).
pub const C_SOFT: f64 = 0.071;

/// The gain eases in from none at `C_NEUTRAL_LO` to full at `C_NEUTRAL`
/// (Oklab C; both fitted): greys and faint tints keep their chroma.
pub const C_NEUTRAL_LO: f64 = 0.034;

/// See `C_NEUTRAL_LO`.
pub const C_NEUTRAL: f64 = 0.040;

fn smoothstep(e0: f64, e1: f64, x: f64) -> f64 {
    let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// `G(L)`: the gain at display lightness `l`, piecewise linear through the knots.
pub fn gain_at(l: f64) -> f64 {
    let [l0, l1, l2] = KNOTS_L;
    let [g0, g1, g2] = GAIN;
    if l <= l0 {
        g0
    } else if l <= l1 {
        g0 + (g1 - g0) * (l - l0) / (l1 - l0)
    } else if l <= l2 {
        g1 + (g2 - g1) * (l - l1) / (l2 - l1)
    } else {
        g2
    }
}

/// The chroma factor for a pixel of display lightness `l` and chroma `c`.
pub fn factor(l: f64, c: f64) -> f64 {
    let v = 1.0 / (1.0 + (c / C_SOFT).powi(2));
    let n = if C_NEUTRAL > C_NEUTRAL_LO { smoothstep(C_NEUTRAL_LO, C_NEUTRAL, c) } else { 1.0 };
    1.0 + (gain_at(l) - 1.0) * v * n
}

/// CPU reference of look_cine_camera.wgsl `cam_colour`: display linear in and out.
pub fn render(rgb: [f64; 3]) -> [f64; 3] {
    let lab = crate::cine_post::oklab(rgb.map(|v| v.max(0.0)));
    let c = lab[1].hypot(lab[2]);
    if !(c > 1e-6) {
        return rgb.map(|v| v.max(0.0));
    }
    let k = factor(lab[0], c);
    let out = crate::cine_post::oklab_inv([lab[0], lab[1] * k, lab[2] * k]);
    crate::cine_post::gamut(out.map(|v| v.max(0.0)))
}

/// Whether `args` turn it on (the last of `--camera-colour` / `--no-camera-colour` wins).
pub fn in_args(args: &[String]) -> bool {
    let mut on = false;
    for a in args {
        if a == SWITCH {
            on = true;
        } else if a == SWITCH_OFF {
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

/// The shot record's block: on or off, and the rendering's values.
pub fn record() -> serde_json::Value {
    serde_json::json!({
        "switch": SWITCH,
        "on": enabled(),
        "knots_l": KNOTS_L,
        "gain": GAIN,
        "c_soft": C_SOFT,
        "c_neutral_lo": C_NEUTRAL_LO,
        "c_neutral": C_NEUTRAL,
        "stage": "display linear, after the hour's grade table and the gamut's soft edge, before grain and dither; play look's path only (not with --one-camera)",
    })
}

/// The post pass's constants.
pub fn wgsl(on: bool) -> String {
    let f = |v: f64| format!("{:?}", v as f32);
    format!(
        "const SF_CAM_COLOUR: bool = {on};\nconst CAM_COLOUR_L: vec3<f32> = vec3<f32>({}, {}, {});\nconst CAM_COLOUR_GAIN: vec3<f32> = vec3<f32>({}, {}, {});\nconst CAM_COLOUR_C_SOFT: f32 = {};\nconst CAM_COLOUR_C_NEUTRAL_LO: f32 = {};\nconst CAM_COLOUR_C_NEUTRAL: f32 = {};\n",
        f(KNOTS_L[0]),
        f(KNOTS_L[1]),
        f(KNOTS_L[2]),
        f(GAIN[0]),
        f(GAIN[1]),
        f(GAIN[2]),
        f(C_SOFT),
        f(C_NEUTRAL_LO),
        f(C_NEUTRAL)
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lab(c: [f64; 3]) -> [f64; 3] {
        crate::cine_post::oklab(c)
    }

    /// A grey is left as it was, at every level.
    #[test]
    fn camera_colour_keeps_greys() {
        for i in 0..=40 {
            let y = i as f64 / 40.0;
            let o = render([y; 3]);
            for k in 0..3 {
                assert!((o[k] - y).abs() < 1e-9, "grey {y}: {o:?}");
            }
        }
    }

    /// A mid-tone colour keeps its lightness and hue and gains chroma by the
    /// knot's factor (inside the gamut, under the soft edge's knee).
    #[test]
    fn camera_colour_raises_chroma_at_its_lightness_and_hue() {
        // a sunlit sky blue (display linear; Oklab L 0.80, C 0.045): past the
        // neutral ease, between the middle-grey and sunlit knots
        let c = [0.40, 0.52, 0.70];
        let (a, b) = (lab(c), lab(render(c)));
        assert!((a[0] - b[0]).abs() < 1e-6, "lightness kept: {a:?} {b:?}");
        let (ha, hb) = (a[2].atan2(a[1]), b[2].atan2(b[1]));
        assert!((ha - hb).abs() < 1e-6, "hue kept");
        let (ca, cb) = (a[1].hypot(a[2]), b[1].hypot(b[2]));
        let want = factor(a[0], ca);
        assert!((cb / ca - want).abs() < 1e-6, "gain {} want {want}", cb / ca);
        assert!(want > 1.0);
    }

    /// The gain never lowers chroma, is none at a grey, and past the neutral
    /// ease a strong colour gains less than a weak one at the same lightness.
    #[test]
    fn camera_colour_gains_less_on_strong_colours() {
        for l in [0.2, 0.4, 0.56, 0.7, 0.9] {
            assert!((factor(l, 0.0) - 1.0).abs() < 1e-12, "a grey: l {l}");
            let mut last = f64::INFINITY;
            for i in 0..50 {
                let c = i as f64 * 0.005;
                let k = factor(l, c);
                assert!(k >= 1.0 - 1e-12, "l {l} c {c}: {k}");
                if c >= C_NEUTRAL {
                    assert!(k <= last + 1e-12, "falls with chroma: l {l} c {c}");
                    last = k;
                }
            }
        }
    }

    /// Output stays inside the display (0..1) for any input colour.
    #[test]
    fn camera_colour_stays_in_gamut() {
        for r in 0..=8 {
            for g in 0..=8 {
                for b in 0..=8 {
                    let c = [r as f64 / 8.0, g as f64 / 8.0, b as f64 / 8.0];
                    let o = render(c);
                    assert!(o.iter().all(|v| (0.0..=1.0).contains(v) && v.is_finite()), "{c:?} -> {o:?}");
                }
            }
        }
    }

    #[test]
    fn camera_colour_switch_reads_the_last_form() {
        let s = |v: &[&str]| in_args(&v.iter().map(|x| x.to_string()).collect::<Vec<_>>());
        assert!(!s(&[]));
        assert!(s(&[SWITCH]));
        assert!(!s(&[SWITCH, SWITCH_OFF]));
        assert!(wgsl(false).contains("const SF_CAM_COLOUR: bool = false;"));
        assert!(wgsl(true).contains("const SF_CAM_COLOUR: bool = true;"));
    }
}
