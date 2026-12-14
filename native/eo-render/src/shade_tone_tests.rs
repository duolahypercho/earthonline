//! (`--shade-tone`) the day camera's shadow response, look_cine_camera.wgsl `cam_shade_weight`,
//! `CAM_SHADE_T0`, `cam_shade_rise` and `cam_shade_gain`: a gain on the finished display.
//!
//! The law: from where the off curve first falls faster than one display stop a scene stop
//! (0.21 stop over grey) the display falls one stop a stop, down to the clear-sky shade's level
//! (faded out from 1.7 to 3.3 stops under grey); deeper it keeps the off curve's own shape, so
//! the contrast and texture of what is darker than the shade keep their stops. Under grey each
//! channel takes its own level's gain (its chroma then falls as its channel curve does).
//! Sources: one display stop a scene stop, the B39 shade critique ("about 1 display stop per
//! scene stop" in shade) and a colorimetric reproduction (no photograph here measures it
//! alone); the shade's level, the plain-camera Market Street photograph (2014, Canon EOS Rebel
//! T2i, `street-colour-check/real` J: shade at 0.152 of the sunlit asphalt, 2.74 stops) under
//! sunlit asphalt drawn up to half a stop under grey (sRGB 114-154 in the photographs, 123-132
//! on the sunlit meter's frames, cine_post.rs `CAM_SUNLIT_EV`); the fade's width, the off
//! curve's own largest bend.
//!
//! The street card: tone-input levels read through the off curve from the B39 captures' box
//! medians (`target/sf-resume/b39/day-base`, `day-st`, `critics/shade-tone/boxes.json`).
//!
//! Not met, and not the camera's: the photographs' shade at 0.15 to 0.19 of the sunlit side.
//! The captures' tone inputs put the shade 2.98 (Stockton road), 3.26 (Geary road) and 3.03
//! (Kerouac brick; 3.39 with the sky transport) stops under the sun, where the photograph's
//! 0.152 at one display stop a scene stop is 2.74: the card lands at 0.13, 0.11 and 0.09 (0.06).
//! A shaded lane dash only 1.3 scene stops over its road keeps 1.26 display stops (the
//! photograph's arrow paint 1.8 or more).

use crate::cine_post::{self, CAM_BITS_ALL};
use crate::look::{ShaderFeatures, sf_select, with_shader_features};
use crate::metal_energy_tests::read_grid;

/// Mirror of `CAM_SHADE_T0`: the level, in stops under grey, where the off curve's fall first
/// passes one display stop a scene stop.
const T0: f32 = -0.21074;
/// The fade from one stop a stop back to the off curve's own shape, stops under grey.
const FADE: (f32, f32) = (1.7, 3.3);
/// The meter's lift over the hour's exposure (log2 of `cam_state.gain`) in the B39 day-base
/// captures, by pose, and the switch's share there.
const POSE_METER_EV: [(&str, f32, f32); 5] = [
    ("01-kerouac-alley", 1.21, 1.0),
    ("02-stockton-approach", 1.50, 1.0),
    ("04-geary-underpass", 1.26, 1.0),
    ("mission-sidewalk", 2.50, 0.0),
    ("market-court", 2.50, 0.0),
];
/// Shade over sunlit on the street card: (name, sunlit level, shaded level, off, on), levels in
/// stops under grey, the ratios as predicted.
const SUN_SHADE: [(&str, f64, f64, f64, f64); 5] = [
    ("Stockton road", -0.72, 2.26, 0.0500, 0.1266),
    ("Stockton road, sky transport", -0.79, 2.21, 0.0518, 0.1275),
    ("Geary road", -0.89, 2.36, 0.0395, 0.1055),
    ("Kerouac brick", -0.06, 2.97, 0.0275, 0.0861),
    ("Kerouac brick, sky transport", -0.08, 3.31, 0.0178, 0.0562),
];
/// Dark things under their shaded road: (name, the road's level, off display stops under it,
/// on as predicted, the critique's floor).
const UNDER: [(&str, f64, f64, f64, f64); 5] = [
    ("Geary SUV tyre", 2.36, 4.13, 3.884, 3.5),
    ("Geary under the green car", 2.36, 2.39, 2.144, 0.0),
    ("Geary SUV contact band", 2.36, 1.07, 0.848, 0.0),
    ("Stockton parking meter", 2.26, 1.99, 1.668, 0.0),
    ("Stockton sign board", 2.26, 2.93, 2.608, 2.5),
];
/// The Stockton lane dash over its shaded road: off display stops over it, on as predicted.
const DASH: (f64, f64, f64) = (2.26, 2.23, 1.259);

fn smooth(a: f32, b: f32, x: f32) -> f32 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

fn luma32(c: [f32; 3]) -> f32 {
    0.2126 * c[0].max(0.0) + 0.7152 * c[1].max(0.0) + 0.0722 * c[2].max(0.0)
}

fn luma64(c: [f64; 3]) -> f64 {
    0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]
}

fn widen(c: [f32; 3]) -> [f64; 3] {
    c.map(f64::from)
}

fn bits(c: [f32; 3]) -> [u32; 3] {
    c.map(f32::to_bits)
}

/// Mirror of `cam_shade_weight`: the photographic day (`cine.grade.w`), the sunlit meter's
/// outdoor day share (`cine.cam8.z`, zero in a lift, garage or station), the bore's awareness
/// (`cine.cam9.x`: none from half of it, 10 m in), the sky's cover (`look.wx.x`) and the
/// meter's gain over the hour's exposure (`cam_state.gain`: all of the weight to a 1.6 EV lift,
/// none from 2.5).
fn weight(day: f32, outdoor: f32, bore: f32, overcast: f32, gain: f32) -> f32 {
    day.clamp(0.0, 1.0)
        * outdoor.clamp(0.0, 1.0)
        * (1.0 - smooth(0.0, 0.5, bore.clamp(0.0, 1.0)))
        * (1.0 - smooth(0.25, 0.75, overcast.clamp(0.0, 1.0)))
        * (1.0 - smooth(1.6, 2.5, gain.max(1e-6).log2()))
}

/// The weight of a clear outdoor day at a meter lift of `ev` stops.
fn day_weight(ev: f32) -> f32 {
    weight(1.0, 1.0, 0.0, 0.0, ev.exp2())
}

/// Mirror of `cam_shade_rise`: display stops added `t` stops under grey.
fn rise(t: f32) -> f32 {
    let v = (t - T0).clamp(0.0, FADE.1 - T0);
    if v <= 0.0 {
        return 0.0;
    }
    let u = v * (2.0 / (FADE.1 - T0)) - 1.0;
    (0.6958035 + u * (1.460193 + u * (0.8713188 + u * (-0.8680393 + u * (-1.771513 + u * (0.2636491 + u * (1.469456 + u * (-0.02490302 - 0.4341652 * u)))))))).max(0.0)
}

fn rise64(t: f64) -> f64 {
    f64::from(rise(t as f32))
}

/// Mirror of `cam_shade_gain` at weight `w`: the gain on each display channel.
fn gain(x: [f32; 3], w: f32) -> [f32; 3] {
    let c = x.map(|v| v.max(0.0));
    let y = luma32(c);
    // The shader's `!(w > 1e-3) || !(y > 1e-12) || y >= 0.18 * exp2(-CAM_SHADE_T0)`.
    if w.is_nan() || w <= 1e-3 || y.is_nan() || y <= 1e-12 || y >= 0.18 * (-T0).exp2() {
        return [1.0; 3];
    }
    let t = (0.18 / y).log2();
    let r = rise(t);
    let k = smooth(T0, T0 + 1.0, t);
    c.map(|v| (w * (r + k * (rise((0.18 / v.max(1e-12)).log2()) - r))).exp2())
}

/// The day's table on a display colour (linear), as play draws it: the day's key under the
/// print, the white balance and the hue curve (the pass's table), then the gamut's edge.
fn table(d: [f64; 3]) -> [f64; 3] {
    use eo_look::math::{linear_to_srgb, srgb_to_linear};
    let key = cine_post::hue_key(&cine_post::show_key(&cine_post::print_key(&cine_post::CAM_TONE_GRADE_KEYS[4])));
    cine_post::gamut(cine_post::cam_grade_open(d.map(linear_to_srgb), &key).map(srgb_to_linear))
}

/// A tone input's display colour with the switch off.
fn display(x: [f64; 3]) -> [f64; 3] {
    table(cine_post::photo_agx_display(x))
}

/// The off display luminance of grey `t` stops under middle grey.
fn off_grey(t: f64) -> f64 {
    let y = 0.18 * (-t).exp2();
    luma64(display([y; 3]))
}

/// The level, in stops under grey, of what sits `gap` display stops under (or over, negative)
/// grey `t_ref` stops under on the off curve.
fn level_off(t_ref: f64, gap: f64) -> f64 {
    let target = off_grey(t_ref) * (-gap).exp2();
    let (mut lo, mut hi) = (t_ref - 8.0, t_ref + 12.0);
    for _ in 0..80 {
        let mid = 0.5 * (lo + hi);
        if off_grey(mid) > target {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    0.5 * (lo + hi)
}

#[test]
fn shade_tone_off_leaves_camera_shaders_byte_identical() {
    use wgpu::naga;
    let raw: &str = crate::wgsl!("look_cine_camera.wgsl");
    // `before`: the file as it was before the switch (its tagged blocks cut out).
    // `with`: the file with the blocks in and no tags.
    let (mut before, mut with) = (String::with_capacity(raw.len()), String::with_capacity(raw.len()));
    let (mut cut, mut blocks) = (false, 0);
    for line in raw.split_inclusive('\n') {
        match line.trim() {
            "// sf:SHADE_TONE+" => {
                cut = true;
                blocks += 1;
            }
            "// sf:end" if cut => cut = false,
            _ => {
                with.push_str(line);
                if !cut {
                    before.push_str(line);
                }
            }
        }
    }
    assert_eq!(blocks, 3, "the functions, the gain read before the curve, the gain on the display");
    assert!(!before.contains("cam_shade") && !before.contains("shade_gain") && !before.contains("CAM_SHADE_T0"));
    assert_eq!(with.matches("fn cam_shade_").count(), 3);
    assert!(with.contains("let shade_gain = cam_shade_gain(x);") && with.contains("* shade_gain"));
    // The gain lands on the finished display: after the grain, before the dither.
    let at = |s: &str| raw.find(s).unwrap_or_else(|| panic!("the camera keeps {s}"));
    assert!(at("// sf:SHADOW_GRAIN") < at("* shade_gain") && at("* shade_gain") < at("// Display dither"));
    assert!(at("let shade_gain") < at("cam_photo_agx(x));"), "read from the tone input before the curve");

    // Off unless asked for, in every set a pipeline is made from.
    assert!(!ShaderFeatures::NONE.shade_tone && !ShaderFeatures::ALL.shade_tone);
    assert!(!ShaderFeatures::of(&crate::look::LookOptions::default(), false, false, false).shade_tone);

    for base in [ShaderFeatures::NONE, ShaderFeatures::ALL] {
        let select = |shade_tone: bool, src: &str| with_shader_features(ShaderFeatures { shade_tone, ..base }, || sf_select(src));
        assert_eq!(select(false, raw), select(false, before.as_str()), "off is the file before the switch");
        assert_eq!(select(true, raw), select(false, with.as_str()), "on adds the three blocks alone");
    }

    for (photo_tonemap, air_lens, camera_bits) in [(true, false, 0), (true, true, 0), (false, false, 0), (false, false, CAM_BITS_ALL), (true, false, CAM_BITS_ALL)] {
        let sources = |shade_tone: bool| {
            let f = ShaderFeatures { camera: true, cinematic: true, photo_tonemap, air_lens, camera_bits, shade_tone, ..ShaderFeatures::NONE };
            with_shader_features(f, || (sf_select(raw), cine_post::shader_source(), cine_post::camera_compute_source()))
        };
        let (off_file, off_pass, off_meter) = sources(false);
        let (on_file, on_pass, on_meter) = sources(true);
        assert!(!off_pass.contains("cam_shade") && !off_meter.contains("cam_shade"));
        assert_eq!(on_meter, off_meter, "the meter is not the switch's");
        assert_eq!(off_pass.matches(off_file.as_str()).count(), 1);
        assert_eq!(on_pass, off_pass.replacen(off_file.as_str(), &on_file, 1), "the pass differs by the camera file's blocks alone");
        assert_eq!(on_pass.matches("fn cam_shade_").count(), 3);
        if camera_bits == 0 {
            let module = naga::front::wgsl::parse_str(&on_pass).unwrap_or_else(|e| panic!("{}", e.emit_to_string(&on_pass)));
            naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
                .validate(&module)
                .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&on_pass)));
        }
    }
}

/// The rise is the off curve's fall in excess of one display stop a scene stop: the off curve's
/// slope comes up through one at `T0`, and the polynomial is within 0.01 stop of the sum.
#[test]
fn shade_tone_rise_is_the_off_curves_excess_fall() {
    const STEP: f64 = 1.0 / 64.0;
    let ts: Vec<f64> = (0..=640).map(|i| -2.0 + f64::from(i) * STEP).collect();
    let ld: Vec<f64> = ts.iter().map(|&t| off_grey(t).log2()).collect();
    let slope = |i: usize| -(ld[i + 1] - ld[i - 1]) / (2.0 * STEP);
    // Where the off curve's fall passes one stop a stop, nearest grey from over it.
    let i0 = ts.iter().position(|&t| t >= 0.0).unwrap();
    let mut i = i0;
    while slope(i) > 1.0 {
        i -= 1;
    }
    let cross = ts[i] + (1.0 - slope(i)) / (slope(i + 1) - slope(i)) * STEP;
    assert!((cross - f64::from(T0)).abs() < 0.01, "the off slope reaches one at {cross}");
    // The sum of the excess, faded out over `FADE`.
    let mut sum = 0.0;
    let mut prev: Option<f64> = None;
    for i in 1..ts.len() - 1 {
        let t = ts[i];
        let excess = if t >= f64::from(T0) { (slope(i) - 1.0) * (1.0 - f64::from(smooth(FADE.0, FADE.1, t as f32))) } else { 0.0 };
        if let Some(p) = prev {
            sum += 0.5 * (p + excess) * STEP;
        }
        prev = Some(excess);
        let got = rise64(t);
        assert!((got - sum).abs() < 0.01, "{t} stops under: rise {got} against the sum {sum}");
    }
    // None over `T0`, never falling, the same from the fade's end on.
    let mut last = 0.0;
    for i in 0..=1600 {
        let t = -6.0 + i as f32 / 100.0;
        let r = rise(t);
        assert!(r >= last - 1e-6, "{t}: {r} after {last}");
        if t <= T0 {
            assert_eq!(r, 0.0);
        }
        if t >= FADE.1 {
            assert_eq!(r, rise(FADE.1));
        }
        last = r;
    }
    assert!((rise(FADE.1) - 1.6618).abs() < 0.003, "{}", rise(FADE.1));
}

/// The display: one stop a scene stop from just under `T0` to the fade, the off curve's own
/// slope from the fade's end, never falling the wrong way, bending no harder than the off curve,
/// never darker, and the same bits over `T0`.
#[test]
fn shade_tone_cpu_mirror_falls_one_stop_a_stop_then_keeps_the_curve() {
    const STEP: f64 = 1.0 / 64.0;
    let ts: Vec<f64> = (0..=928).map(|i| -2.0 + f64::from(i) * STEP).collect(); // -2 .. 12.5
    let grey = |t: f64| [(0.18 * (-t).exp2()) as f32; 3];
    let off: Vec<f64> = ts.iter().map(|&t| off_grey(t)).collect();
    let on: Vec<f64> = ts.iter().zip(&off).map(|(&t, &d)| d * f64::from(gain(grey(t), 1.0)[0])).collect();
    let slope = |v: &[f64], i: usize| -(v[i + 1].log2() - v[i - 1].log2()) / (2.0 * STEP);
    let (mut bend_on, mut bend_off) = (0f64, 0f64);
    for i in 1..ts.len() - 1 {
        let t = ts[i];
        assert!(on[i] >= off[i] && on[i] < on[i - 1], "{t}: on {} off {}", on[i], off[i]);
        let (s_on, s_off) = (slope(&on, i), slope(&off, i));
        if t >= f64::from(T0) + 0.25 && t <= f64::from(FADE.0) - 0.05 {
            assert!((0.97..=1.03).contains(&s_on), "{t} stops under: {s_on} display stops a stop (off {s_off})");
        }
        if t >= f64::from(FADE.1) + 0.05 {
            assert!((s_on - s_off).abs() < 1e-6, "{t}: {s_on} against the off curve's {s_off}");
        }
        if t <= f64::from(T0) - 0.01 {
            assert_eq!(bits(gain(grey(t), 1.0)), bits([1.0; 3]), "{t}");
        }
        if i >= 2 && t >= -1.5 && t <= 11.0 {
            bend_on = bend_on.max((s_on - slope(&on, i - 1)).abs() * 4.0);
            bend_off = bend_off.max((s_off - slope(&off, i - 1)).abs() * 4.0);
        }
    }
    assert!(bend_on <= bend_off + 0.01, "bend per sixteenth of a stop: {bend_on} against the off curve's {bend_off}");
    eprintln!("shade-tone bend per 1/16 stop {bend_on:.4} (off {bend_off:.4}); grey +{:.4} stop", rise(0.0));
}

/// The street card: shade over sunlit rises (short of the photographs: the scene's shade), and
/// what is darker than the shaded road keeps its stops to within the fade.
#[test]
fn shade_tone_cpu_mirror_street_card() {
    for &(name, sun, shade, off_want, on_want) in &SUN_SHADE {
        let off = off_grey(shade) / off_grey(sun);
        let on = off * (rise64(shade) - rise64(sun)).exp2();
        assert!((off - off_want).abs() < 0.002, "{name}: off {off}");
        assert!((on - on_want).abs() < 0.003, "{name}: on {on} against the predicted {on_want}");
        assert!(on > 2.0 * off && on < 0.19, "{name}: {off} -> {on}");
        eprintln!("shade-tone {name}: shade / sunlit {off:.4} -> {on:.4}");
    }
    for &(name, road, off_gap, on_want, floor) in &UNDER {
        let dark = level_off(road, off_gap);
        let on = off_gap - (rise64(dark) - rise64(road));
        assert!((on - on_want).abs() < 0.02, "{name}: {on} display stops under the road, predicted {on_want}");
        assert!(on >= floor && on >= off_gap - 0.45 && on <= off_gap, "{name}: {off_gap} -> {on}");
        eprintln!("shade-tone {name}: {off_gap:.2} -> {on:.2} display stops under the shaded road");
    }
    let (road, off_gap, on_want) = DASH;
    let dash = level_off(road, -off_gap);
    let on = off_gap - (rise64(road) - rise64(dash));
    assert!((on - on_want).abs() < 0.02 && on > 1.0, "the lane dash: {on} over its road");
    eprintln!("shade-tone Stockton lane dash: {off_gap:.2} -> {on:.2} display stops over the shaded road");
}

/// Colour under grey follows each channel's level; grey and sunlit colours, black, night, a
/// covered sky, a station, the bore and the meter's largest lift are the same bits.
#[test]
fn shade_tone_cpu_mirror_leaves_grey_and_the_bore_alone() {
    // A blue-green shade colour: under grey its blue (the brighter channel) gains less than its
    // red, so its blue over red falls; from 3.3 stops under on every channel, the same gain.
    let tint = [0.5f32, 1.0, 1.9];
    let at = |t: f32| tint.map(|c| c * 0.18 * (-t).exp2() / luma32(tint));
    let g = gain(at(2.0), 1.0);
    assert!(g[2] < g[1] && g[1] < g[0], "{g:?}");
    let g = gain(at(4.6), 1.0);
    assert!((g[0] - g[2]).abs() < 1e-6 && (g[0] - rise(FADE.1).exp2()).abs() < 1e-5, "{g:?}");
    // A saturated colour whose luminance is over `T0`: the same bits, though a channel is dark.
    assert_eq!(bits(gain([0.6, 0.12, 0.004], 1.0)), bits([1.0; 3]));
    // Black and nothing.
    assert_eq!(bits(gain([0.0; 3], 1.0)), bits([1.0; 3]));
    assert_eq!(bits(gain([f32::NAN; 3], 1.0)), bits([1.0; 3]));

    // Night, a covered sky, a lift, garage or station, a bore and the meter's largest lift:
    // no weight (none past the shader's thousandth).
    let geary = 1.26f32.exp2();
    for (day, outdoor, bore, overcast, gain) in [
        (0.0, 1.0, 0.0, 0.0, geary),
        (1.0, 1.0, 0.0, 0.75, geary),
        (1.0, 1.0, 0.0, 1.0, geary),
        (1.0, 0.0, 0.0, 0.0, geary),
        (1.0, 1.0, 1.0, 0.0, geary),
        (1.0, 1.0, 0.5, 0.0, geary),
        (1.0, 1.0, 0.0, 0.0, 2.5f32.exp2()),
        (1.0, 1.0, 0.0, 0.0, 3.0f32.exp2()),
    ] {
        assert!(weight(day, outdoor, bore, overcast, gain) <= 1e-3, "{day} {outdoor} {bore} {overcast} {gain}");
    }
    assert_eq!(weight(1.0, 1.0, 0.0, 0.0, geary), 1.0);
    assert_eq!(weight(1.0, 1.0, 0.0, 0.25, geary), 1.0);
    assert_eq!(weight(0.5, 1.0, 0.0, 0.5, geary), 0.25);
    // The meter's lift: all of the weight to 1.6 EV, falling to none at 2.5, never rising.
    assert_eq!(day_weight(1.6), 1.0);
    let mut prev = 1.0;
    for i in 0..=64 {
        let w = day_weight(1.6 + 0.9 * i as f32 / 64.0);
        assert!(w <= prev && (0.0..=1.0).contains(&w), "{w} at {} EV", 1.6 + 0.9 * i as f32 / 64.0);
        prev = w;
    }
    assert!((day_weight(2.05) - 0.5).abs() < 1e-3);
    // The B39 poses: all of it in the three street frames, none where the meter exposes for
    // the shade (Mission, Market Court).
    for &(pose, ev, want) in &POSE_METER_EV {
        let w = day_weight(ev);
        assert!((w - want).abs() <= 1e-3, "{pose}: weight {w} at {ev} EV");
    }
    // The bore by the eye's depth in it: all of the weight at the portal, less with every
    // metre, none from 10 m in (03-stockton-interior is 15.4 m in).
    let in_bore = |depth_m: f64| weight(1.0, 1.0, cine_post::bore_awareness(Some(depth_m)), 0.0, geary);
    assert_eq!(weight(1.0, 1.0, cine_post::bore_awareness(None), 0.0, geary), 1.0);
    assert_eq!(in_bore(0.0), 1.0);
    for pair in [0.0, 2.0, 5.0, 8.0, 10.0, 15.43602901819914, 20.0, 40.0].windows(2) {
        let (near, far) = (in_bore(pair[0]), in_bore(pair[1]));
        assert!(far <= near && (far < near || far == 0.0), "{} m: {near}, {} m: {far}", pair[0], pair[1]);
        assert!(pair[1] < 10.0 || far == 0.0, "{} m in: {far}", pair[1]);
    }

    // A weight of a thousandth or less is off, bit for bit, over -20 to +6 EV.
    for w in [0.0, 1e-3, -1.0, f32::NAN] {
        for i in 0..=26 * 16 {
            let x = [1.2f32, 1.0, 0.7].map(|c| c * 0.18 * (-20.0 + i as f32 / 16.0).exp2());
            assert_eq!(bits(gain(x, w)), bits([1.0; 3]), "{x:?} at weight {w}");
        }
    }
}

/// The production functions on the GPU against the mirror: a warm ramp at full weight, the
/// five off states, a part weight, and a blue-green ramp.
#[test]
fn shade_tone_gpu_gain_matches_the_mirror() {
    /// -14 to +6 EV about grey, 1/16 EV a step.
    const COLS: u32 = 321;
    /// (day, outdoor, bore, overcast) a row, and the meter's lift in EV. Rows 1 to 5 have no
    /// weight (night, a covered sky, a station, 03-stockton-interior's bore, a lift past the
    /// meter's largest), row 6 a part weight, row 7 the blue-green ramp.
    const RIG: [[f32; 4]; 8] = [
        [1.0, 1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [1.0, 1.0, 0.0, 1.0],
        [1.0, 0.0, 0.0, 0.0],
        [1.0, 1.0, 0.868, 0.0],
        [1.0, 1.0, 0.0, 0.0],
        [0.5, 1.0, 0.125, 0.5],
        [1.0, 1.0, 0.0, 0.0],
    ];
    const METER_EV: [f32; 8] = [1.25, 1.25, 1.25, 1.25, 1.25, 3.0, 2.05, 1.25];
    const WARM: [f32; 3] = [1.2, 1.0, 0.7];
    const BLUE: [f32; 3] = [0.5, 1.0, 1.9];
    let f = ShaderFeatures { shade_tone: true, ..ShaderFeatures::NONE };
    let camera = with_shader_features(f, || sf_select(crate::wgsl!("look_cine_camera.wgsl")));
    let start = camera.find("fn cam_shade_weight(").expect("the switch keeps cam_shade_weight");
    let gain_at = camera.find("fn cam_shade_gain(").expect("the switch keeps cam_shade_gain");
    let end = gain_at + camera[gain_at..].find("\n}").expect("unterminated function") + 2;
    let shade = &camera[start..end];
    let wgsl_vec = |c: &[f32]| format!("vec{}f({})", c.len(), c.iter().map(|v| format!("{v:?}")).collect::<Vec<_>>().join(", "));
    let rig = RIG.iter().map(|r| wgsl_vec(&r[..])).collect::<Vec<_>>().join(", ");
    let meter = METER_EV.iter().map(|v| format!("{v:?}")).collect::<Vec<_>>().join(", ");
    let (warm, blue) = (wgsl_vec(&WARM), wgsl_vec(&BLUE));
    let src = format!(
        r#"
struct Cine {{ cam8: vec4f, cam9: vec4f, grade: vec4f }}
struct Sky {{ wx: vec4f }}
struct CamS {{ gain: f32 }}
var<private> look: Sky;
var<private> cine: Cine;
var<private> cam_state: CamS;
const CAM_LW: vec3f = vec3f(0.2126, 0.7152, 0.0722);
@group(0) @binding(0) var<storage, read_write> results: array<vec4f>;
{shade}
@compute @workgroup_size(1)
fn furnace(@builtin(global_invocation_id) id: vec3u) {{
    let rig = array<vec4f, 8>({rig})[id.y];
    cine.grade = vec4f(0., 0., 0., rig.x);
    cine.cam8 = vec4f(0., 0., rig.y, 0.);
    cine.cam9 = vec4f(rig.z, 0., 0., 0.);
    look.wx = vec4f(rig.w, 0., 0., 0.);
    cam_state.gain = exp2(array<f32, 8>({meter})[id.y]);
    let tint = select({warm}, {blue}, id.y == 7u);
    let x = tint * (.18 * exp2(-14. + f32(id.x) / 16.));
    let i = 2u * (id.y * {COLS}u + id.x);
    results[i] = vec4f(cam_shade_gain(x), 0.);
    results[i + 1u] = vec4f(x, 0.);
}}
"#
    );
    // No adapter: `read_grid` prints its SKIP line, as the file's other GPU tests.
    let Some(cells) = read_grid(src, COLS, RIG.len() as u32) else { return };
    let cols = COLS as usize;
    assert_eq!(cells.len(), cols * RIG.len());
    let row_weight = |row: usize| {
        let [day, outdoor, bore, overcast] = RIG[row];
        weight(day, outdoor, bore, overcast, METER_EV[row].exp2())
    };
    let threshold = 0.18 * (-T0).exp2();
    let out = |row: usize, col: usize| {
        let cell = cells[row * cols + col];
        ([cell[0], cell[1], cell[2]], [cell[4], cell[5], cell[6]])
    };
    for row in 0..RIG.len() {
        let w = row_weight(row);
        let mut prev: Option<(f64, f64)> = None;
        for col in 0..cols {
            let (got, x) = out(row, col);
            assert!(got.iter().all(|v| v.is_finite() && *v >= 1.0), "row {row} col {col}: {got:?}");
            let want = gain(x, w);
            for ch in 0..3 {
                assert!((got[ch] - want[ch]).abs() <= 2e-4 * want[ch], "row {row} col {col}: the shader's {got:?} against the mirror's {want:?}");
            }
            // No weight, and over `T0` (clear of the edge): the same bits.
            if w <= 1e-3 || luma32(x) >= threshold * 1.001 {
                assert_eq!(bits(got), bits([1.0; 3]), "row {row} col {col}");
            }
            // The warm ramp's display: never darker than off, falling with the input no faster.
            if row == 0 {
                let d = display(widen(x));
                let (y_off, y_on) = (luma64(d), luma64([0, 1, 2].map(|c| d[c] * f64::from(got[c]))));
                assert!(y_on >= y_off, "col {col}");
                if let Some((p_off, p_on)) = prev.filter(|_| y_off > 1e-7) {
                    assert!(y_on > p_on && y_on / p_on <= (y_off / p_off) * 1.002, "col {col}: step {} against off {}", y_on / p_on, y_off / p_off);
                }
                prev = Some((y_off, y_on));
            }
        }
    }
    // The five off rows have no weight; the part row has some, and lifts less than the full.
    assert!((1..=5).all(|row| row_weight(row) <= 1e-3));
    let part = row_weight(6);
    assert!(part > 0.1 && part < 0.11, "{part}");
    let (full, part) = (out(0, 176).0[1], out(6, 176).0[1]);
    assert!(1.0 < part && part < full, "{part} {full}");
    // The blue-green ramp: 2 stops under, blue gains least; past 4.3 under, all alike.
    let (g2, _) = out(7, 192);
    assert!(g2[2] < g2[1] && g2[1] < g2[0], "{g2:?}");
    let (g6, _) = out(7, 140);
    assert!((g6[0] - g6[2]).abs() <= 1e-5 * g6[0], "{g6:?}");
}
