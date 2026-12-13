//! (`--camera-curve`, plan step CA7, the display grade's tone) One display
//! tone curve on the frame's lightness, as one grade for every weather and
//! place by day, faded out over dusk as the camera's own day-to-night blend.
//!
//! The colour match of 2026-12-10 (colourmatch.py over the play look's frames
//! with `--camera-colour`, round w2r1/camera, against real San Francisco
//! photographs and the reference title's gameplay frames of the same scene
//! type) found the frames' tone outside both references in the same way in
//! the day street, waterfront, park and golden-hour scene types: the deep
//! shadows too deep for the frame's median (day street Oklab L p1 0.118 and
//! p5 0.163 against 0.177 / 0.145 and 0.213 / 0.203, target / photographs),
//! the brightest tenth too low (p95 0.846 against 0.905 / 0.874, p99 0.895
//! against 0.949 / 0.933), and so the frames' dynamic range in stops too wide
//! (7.1 against 6.3 / 6.4) while the bright end sits flat.
//!
//! This stage, after the camera's colour rendering (`--camera-colour`) and
//! before the grain and dither, maps each pixel's display Oklab lightness
//! `L` (display linear light, as the PNG decodes) through one curve
//! `f(L) = L + TOE t(L) + HIGHLIGHT h(L) + MID m(L)`:
//! - `t(L) = L (1 - L / TOE_END)^2` under `TOE_END` (none over it): lifts
//!   the deepest shadows, none at black;
//! - `h(L) = 4 u^2 (1 - u)`, `u = (L - HIGHLIGHT_FROM) / (1 - HIGHLIGHT_FROM)`
//!   over `HIGHLIGHT_FROM`: raises the bright end, none at white;
//! - `m(L) = g(L) - (1 - L) g(0) - L g(1)`, `g(x) = d exp(-(d / MID_WIDTH)^2)`,
//!   `d = x - MID_PIVOT`: the mid-tones' slope about the pivot (`MID` < 0
//!   flattens it), less its small leak at black and white so both stay put;
//!
//! (by day: over dusk the terms fade with the camera model's day share,
//! `cine_post::day_share` of the sun's altitude, -9 .. +2 deg, the blend its
//! meter, room and grain already take; at night the curve is the identity,
//! because the night frames' tone moved away from the target's night frames
//! on every tone key when the day's curve was applied to them, round
//! w2r2/camera `sim/f_0.6_0.08_-0.3/score.tsv`: dynamic range 6.15 to 5.28
//! stops against 6.02, contrast 0.409 to 0.388 against 0.555; there is no
//! night photograph in the set to fit a night curve to)
//! and scales the pixel's linear light by `(f(L) / L)^3`: in Oklab that
//! scales `L`, `a` and `b` alike, so the hue and the saturation `C / L` are
//! kept and a grey stays a grey. A colour lifted past the display's top is
//! desaturated toward its own luminance until it fits (`fit_display`), never a
//! channel clipped alone; a colour inside is left as it is, so where the curve
//! is the identity the stage is too.
//!
//! **Values.** Fitted, not tuned by eye: the round w2r2/camera's simulation
//! (`simulate.py`) applies each candidate curve to every PNG of the round
//! w2r1 capture (play look, `--camera-colour`, engine/camera ec8ce32d) and
//! measures it with colourmatch.py itself; the chosen values minimise, over
//! every scene type at once with one parameter set, the distance of the
//! frames' tone and colour metrics to the owner's aim (2026-12-10): the
//! midpoint of the target's gameplay grade and the photographs where they
//! agree, the range between them where they disagree. The scene types weigh
//! as the owner's rule (day street 3, waterfront 1.5, wet 0.25, the rest 1). The exposure keys (median
//! lightness, sky over ground, spreads, white balance) belong to the scene
//! light and the meter: the fit does not chase them, it only pays for one that
//! ends further from the photographs than it began. 37 candidates by day
//! (`sim/rescore-all.txt`, `rescore.py`) chose the values; as built, with the
//! night fade (`sim/final_0.6_0.08_-0.3`), the grade cost goes from 650.2 to
//! 563.0, 56 metrics closer to their aim and 21 further (of 142, by more than
//! 0.05 of a tolerance).
//!
//! Off (the default) the shaders are the ones before, text for text apart from
//! the constants this module writes (`SF_CAM_CURVE` false).

use std::sync::OnceLock;

/// The command-line switch (off unless given).
pub const SWITCH: &str = "--camera-curve";
/// Its off form.
pub const SWITCH_OFF: &str = "--no-camera-curve";

/// The toe's weight (fitted: 0.6 of 0.3 / 0.45 / 0.6 / 0.75 / 0.9 / 1.2; the
/// slope at black 1.6).
pub const TOE: f64 = 0.6;
/// The toe acts under this display lightness.
pub const TOE_END: f64 = 0.35;
/// The bright end's weight (fitted at its bound: 0.08 keeps the slope at
/// white at 0.22, a shoulder; past 0.1 the curve would turn down before white).
pub const HIGHLIGHT: f64 = 0.08;
/// The bright end's term starts at this display lightness.
pub const HIGHLIGHT_FROM: f64 = 0.6;
/// The mid-tones' slope term's weight (fitted at its bound; the slope at the
/// pivot is 1 + MID, 0.7). The bound: the day street's mid-tones are already
/// narrower than both references (L p25 0.152 under the median against 0.170
/// and 0.210), so the fit may not flatten them further than this.
pub const MID: f64 = -0.3;
/// The mid-tones' pivot (display Oklab L).
pub const MID_PIVOT: f64 = 0.55;
/// The mid-tones' term's width (display Oklab L).
pub const MID_WIDTH: f64 = 0.2;

/// `f(L)` by day: the display lightness out for display lightness `l` in (clamped to 0..1).
pub fn curve(l: f64) -> f64 {
    curve_at(l, 1.0)
}

/// `f(L)` at the hour's day share `day` (0 night: the identity, 1 day).
pub fn curve_at(l: f64, day: f64) -> f64 {
    let l = l.clamp(0.0, 1.0);
    let day = day.clamp(0.0, 1.0);
    let t = if l < TOE_END { l * (1.0 - l / TOE_END).powi(2) } else { 0.0 };
    let u = ((l - HIGHLIGHT_FROM) / (1.0 - HIGHLIGHT_FROM)).clamp(0.0, 1.0);
    let h = 4.0 * u * u * (1.0 - u);
    let g = |x: f64| {
        let d = x - MID_PIVOT;
        d * (-(d / MID_WIDTH).powi(2)).exp()
    };
    // the mid-tones' term less its straight line between black and white (it is 0.0003 at
    // black and 0.003 at white before): black stays black and white stays white
    let m = g(l) - (1.0 - l) * g(0.0) - l * g(1.0);
    (l + day * (TOE * t + HIGHLIGHT * h + MID * m)).clamp(0.0, 1.0)
}

/// The hour's day share from the sun's direction's height (`look.sun.y`, the
/// sine of its altitude), as `cine_post::day_share` takes it from the altitude.
pub fn day_from_sun_y(sun_y: f64) -> f64 {
    crate::cine_post::day_share(sun_y.clamp(-1.0, 1.0).asin().to_degrees())
}

/// CPU reference of look_cine_camera.wgsl `cam_curve` by day: display linear in and out.
pub fn render(rgb: [f64; 3]) -> [f64; 3] {
    render_at(rgb, 1.0)
}

/// CPU reference of look_cine_camera.wgsl `cam_curve` at the hour's day share.
pub fn render_at(rgb: [f64; 3], day: f64) -> [f64; 3] {
    let x = rgb.map(|v| v.max(0.0));
    let l = crate::cine_post::oklab(x)[0].min(1.0);
    if !(l > 1e-6) {
        return x;
    }
    let s = (curve_at(l, day) / l).powi(3);
    fit_display(x.map(|v| v * s))
}

/// Rec. 709 luminance (display linear; the shader's `CAM_LW`).
pub fn luma(c: [f64; 3]) -> f64 {
    0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]
}

/// A colour the curve lifted past the display's top brought back inside by
/// desaturating it toward its own luminance (its luminance and, near enough,
/// its hue kept; a luminance over 1 is white); a colour inside is left as it
/// is, so the stage is the identity wherever the curve is (the gamut's soft
/// edge, `cam_gamut`, is not applied twice to what the grade already brought in).
pub fn fit_display(c: [f64; 3]) -> [f64; 3] {
    let c = c.map(|v| v.max(0.0));
    let mx = c[0].max(c[1]).max(c[2]);
    if mx <= 1.0 {
        return c;
    }
    let y = luma(c);
    if y >= 1.0 {
        return [1.0; 3];
    }
    let k = (1.0 - y) / (mx - y);
    c.map(|v| (y + (v - y) * k).clamp(0.0, 1.0))
}

/// Whether `args` turn it on (the last of `--camera-curve` / `--no-camera-curve` wins).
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

/// The shot record's block: on or off, and the curve's values.
pub fn record() -> serde_json::Value {
    serde_json::json!({
        "switch": SWITCH,
        "on": enabled(),
        "toe": TOE,
        "toe_end": TOE_END,
        "highlight": HIGHLIGHT,
        "highlight_from": HIGHLIGHT_FROM,
        "mid": MID,
        "mid_pivot": MID_PIVOT,
        "mid_width": MID_WIDTH,
        "day_share": "the terms fade with cine_post::day_share of the sun's altitude (-9 .. +2 deg); identity at night",
        "stage": "display linear, after the camera's colour rendering (--camera-colour), before grain and dither; play look's path only (not with --one-camera)",
    })
}

/// The post pass's constants.
pub fn wgsl(on: bool) -> String {
    let f = |v: f64| format!("{:?}", v as f32);
    format!(
        "const SF_CAM_CURVE: bool = {on};\nconst CAM_CURVE_W: vec3<f32> = vec3<f32>({}, {}, {});\nconst CAM_CURVE_AT: vec4<f32> = vec4<f32>({}, {}, {}, {});\n",
        f(TOE),
        f(HIGHLIGHT),
        f(MID),
        f(TOE_END),
        f(HIGHLIGHT_FROM),
        f(MID_PIVOT),
        f(MID_WIDTH)
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lab(c: [f64; 3]) -> [f64; 3] {
        crate::cine_post::oklab(c)
    }

    /// Black stays black, white stays white, and the curve only rises.
    #[test]
    fn camera_curve_is_monotone_and_fixes_the_ends() {
        assert!(curve(0.0).abs() < 1e-12);
        assert!((curve(1.0) - 1.0).abs() < 1e-12);
        let mut last = -1.0;
        for i in 0..=4000 {
            let y = curve(i as f64 / 4000.0);
            assert!(y > last, "rises at {}", i as f64 / 4000.0);
            last = y;
        }
    }

    /// A grey stays a grey (its lightness through the curve).
    #[test]
    fn camera_curve_keeps_greys_grey() {
        for i in 1..=40 {
            let y = i as f64 / 40.0;
            let o = render([y; 3]);
            assert!((o[0] - o[1]).abs() < 1e-9 && (o[1] - o[2]).abs() < 1e-9, "grey {y}: {o:?}");
            assert!((lab(o)[0] - curve(lab([y; 3])[0])).abs() < 1e-6, "grey {y}: {o:?}");
        }
    }

    /// A colour inside the display keeps its hue and saturation (C / L) and
    /// takes the curve's lightness.
    #[test]
    fn camera_curve_keeps_hue_and_saturation() {
        for c in [[0.05, 0.03, 0.02], [0.20, 0.25, 0.12], [0.40, 0.52, 0.70], [0.008, 0.010, 0.016]] {
            let (a, b) = (lab(c), lab(render(c)));
            assert!((b[0] - curve(a[0])).abs() < 1e-6, "{c:?}: {a:?} {b:?}");
            let (ha, hb) = (a[2].atan2(a[1]), b[2].atan2(b[1]));
            assert!((ha - hb).abs() < 1e-6, "hue kept: {c:?}");
            let (sa, sb) = (a[1].hypot(a[2]) / a[0], b[1].hypot(b[2]) / b[0]);
            assert!((sa - sb).abs() < 1e-6, "saturation kept: {c:?} {sa} {sb}");
        }
    }

    /// Where the curve leaves a lightness alone, so does the stage (no second
    /// soft edge on what the grade already brought inside).
    #[test]
    fn camera_curve_fit_is_the_identity_inside_the_display() {
        for c in [[0.95, 0.60, 0.20], [0.20, 0.55, 0.99], [1.0, 1.0, 1.0], [0.0, 0.0, 0.0]] {
            assert_eq!(fit_display(c), c);
        }
        let o = fit_display([1.3, 0.9, 0.5]);
        assert!(o.iter().all(|v| (0.0..=1.0).contains(v)));
        assert!((luma(o) - luma([1.3, 0.9, 0.5])).abs() < 1e-9);
    }

    /// At night the stage is the identity; over dusk it takes the camera's day share.
    #[test]
    fn camera_curve_fades_out_at_night() {
        for c in [[0.05, 0.03, 0.02], [0.20, 0.25, 0.12], [0.40, 0.52, 0.70]] {
            let o = render_at(c, 0.0);
            for k in 0..3 {
                assert!((o[k] - c[k]).abs() < 1e-12, "{c:?} -> {o:?}");
            }
        }
        assert!(day_from_sun_y((-12f64).to_radians().sin()) == 0.0);
        assert!((day_from_sun_y((50f64).to_radians().sin()) - 1.0).abs() < 1e-12);
        let dusk = day_from_sun_y((-4f64).to_radians().sin());
        assert!((dusk - crate::cine_post::day_share(-4.0)).abs() < 1e-9 && dusk > 0.0 && dusk < 1.0);
        let l = 0.1;
        assert!((curve_at(l, dusk) - (l + dusk * (curve(l) - l))).abs() < 1e-12);
    }

    /// Output stays inside the display (0..1) for any input colour.
    #[test]
    fn camera_curve_stays_in_gamut() {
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
    fn camera_curve_switch_reads_the_last_form() {
        let s = |v: &[&str]| in_args(&v.iter().map(|x| x.to_string()).collect::<Vec<_>>());
        assert!(!s(&[]));
        assert!(s(&[SWITCH]));
        assert!(!s(&[SWITCH, SWITCH_OFF]));
        assert!(wgsl(false).contains("const SF_CAM_CURVE: bool = false;"));
        assert!(wgsl(true).contains("const SF_CAM_CURVE: bool = true;"));
    }
}
