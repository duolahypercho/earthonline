//! Use the final camera pass in display-code space. The meter, grade,
//! scene light and exposure must all be independent of the grain switch.
//!
//! With the switch the grain is the larger of two parts. The stock's: at most
//! one 8-bit code, with no boost from the meter's gain; by day it is all there
//! is. The sensor's: by night the exposure the meter asks for needs sensor
//! gain, and the grain and the display dither together make the noise a
//! full-frame camera's own picture carries at that ISO (a real night frame at
//! ISO 12800, measured at 1920 pixels across: sigma^2 = 0.0490 code + 0.710 in
//! 8-bit codes; the shot part follows the gain, the read part its square).

use crate::cine_post::{CAM_BITS_ALL, CAM_F_NUMBER, CAM_TONE_GRAIN, shader_source};
use crate::look::{ShaderFeatures, with_shader_features};

fn camera(enabled: bool, clear_water: bool, photoreal: bool) -> String {
    let features = ShaderFeatures {
        cinematic: true,
        cinematic_shaders: true,
        camera: true,
        camera_bits: CAM_BITS_ALL,
        photo_tonemap: true,
        shadow_grain: enabled,
        clear_water,
        photoreal,
        ..ShaderFeatures::NONE
    };
    with_shader_features(features, shader_source)
}

// Keep the actual assembled RGB grain and triangular dither operations.
fn stages(src: &str) -> (&str, &str, &str) {
    let end = src.find("EO_CAM_DEBUG=1").unwrap();
    let end = src[..end].rfind('\n').unwrap();
    let dither = src[..end].rfind("// Display dither:").unwrap();
    let grain = src[..dither].rfind("// film grain:").unwrap_or(dither);
    (&src[..grain], &src[grain..dither], &src[dither..end])
}

#[test]
fn camera_grain_switch_preserves_grade_dither_and_water_precedence() {
    for (water, photo) in [(false, false), (true, false), (true, true), (false, true)] {
        let off = camera(false, water, photo);
        let on = camera(true, water, photo);
        let (a, grain, dither) = stages(&off);
        let (b, limited, final_dither) = stages(&on);
        assert!(a == b && dither == final_dither);
        assert!(dither.contains("display_dither(d, pos)"));
        for shader in [&off, &on] {
            let body = shader.split_once("fn display_dither(").unwrap().1.split_once("\n}").unwrap().0;
            assert!(body.contains("hash(pos, look.post2.w)"));
            assert!(body.contains("hash(pos.yx * 1.31, look.post2.w + 3.7)"));
        }
        assert_eq!(limited.is_empty(), water);
        if water || photo {
            assert!(off == on);
        } else {
            assert_ne!(grain, limited);
        }
        let module = wgpu::naga::front::wgsl::parse_str(&on)
            .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&on)));
        wgpu::naga::valid::Validator::new(
            wgpu::naga::valid::ValidationFlags::all(),
            wgpu::naga::valid::Capabilities::all(),
        )
        .validate(&module)
        .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&on)));
    }
}

// Independent reference for the 1080p sensor tile, including the faint
// red/blue dye contribution to display luminance and the half-pixel centre.
fn pcg(v: u32) -> u32 {
    let q = v.wrapping_mul(747_796_405).wrapping_add(2_891_336_453);
    let w = ((q >> ((q >> 28) + 4)) ^ q).wrapping_mul(277_803_737);
    (w >> 22) ^ w
}

fn noise(x: u32, y: u32, seed: u32) -> f64 {
    let u = |a, b| (pcg(a ^ pcg(b ^ pcg(4 * seed + 5))) >> 8) as f64 / 8_388_608.0 - 1.0;
    (2.0 * u(x, y) + u(x + 1, y) + u(x, y + 1) + u(x + 1, y + 1)) * (3.0_f64 / 7.0).sqrt()
}

fn smooth(q: f64, a: f64, b: f64) -> f64 {
    let t = ((q - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

// The hour: the sun's altitude (degrees) and the hour's exposure, as the
// 13:00 and the 22:00 captures of the play look carry them.
const DAY: [f64; 2] = [52.73, 0.35275];
const NIGHT: [f64; 2] = [-33.35, 1.6083];
// The meter's gain in the night captures: an alley, an overlook, a lit street.
const ALLEY: f64 = 0.46035;
const OVERLOOK: f64 = 0.74076;
const LIT_STREET: f64 = 0.25567;

// 8-bit display code, the meter's gain, stock, render height, then the hour.
// By day: the pitch-black control, two measured shade levels, the sunlit
// wall, low gain, night stock, a bright endpoint, and the 4K noise path.
// By night: black, near black where the default grain has faded out, the
// alley's wall at two levels, the overlook, a street lit so brightly that
// the stock's part is the larger, the ISO's ceiling, dusk, and the 4K path.
const CHIPS: [[f64; 6]; 19] = [
    [0., 5.65685, CAM_TONE_GRAIN[1], 1080., DAY[0], DAY[1]],
    [1., 5.65685, CAM_TONE_GRAIN[1], 1080., DAY[0], DAY[1]],
    [17., 5.65685, CAM_TONE_GRAIN[1], 1080., DAY[0], DAY[1]],
    [84., 2.39148, CAM_TONE_GRAIN[1], 1080., DAY[0], DAY[1]],
    [190., 2.39148, CAM_TONE_GRAIN[1], 1080., DAY[0], DAY[1]],
    [65., 0.25, CAM_TONE_GRAIN[1], 1080., DAY[0], DAY[1]],
    [70., 7.26015, CAM_TONE_GRAIN[0], 1080., DAY[0], DAY[1]],
    [142., 1., CAM_TONE_GRAIN[1], 1080., DAY[0], DAY[1]],
    [255., 3., CAM_TONE_GRAIN[0], 1080., DAY[0], DAY[1]],
    [84., 2.39148, CAM_TONE_GRAIN[1], 2160., DAY[0], DAY[1]],
    [0., ALLEY, CAM_TONE_GRAIN[0], 1080., NIGHT[0], NIGHT[1]],
    [3., ALLEY, CAM_TONE_GRAIN[0], 1080., NIGHT[0], NIGHT[1]],
    [10., ALLEY, CAM_TONE_GRAIN[0], 1080., NIGHT[0], NIGHT[1]],
    [25., ALLEY, CAM_TONE_GRAIN[0], 1080., NIGHT[0], NIGHT[1]],
    [40., OVERLOOK, CAM_TONE_GRAIN[0], 1080., NIGHT[0], NIGHT[1]],
    [60., 0.1, CAM_TONE_GRAIN[0], 1080., NIGHT[0], NIGHT[1]],
    [25., 4., CAM_TONE_GRAIN[0], 1080., NIGHT[0], NIGHT[1]],
    [40., OVERLOOK, CAM_TONE_GRAIN[0], 1080., -7., NIGHT[1]],
    [25., ALLEY, CAM_TONE_GRAIN[0], 2160., NIGHT[0], NIGHT[1]],
];

// look_cine_camera.wgsl, the SHADOW_GRAIN block: the ISO per N^2 and unit of
// exposure at night, and the reference frame's noise per unit of display value.
const ISO_PER_EXPOSURE: f64 = 520.;
const REFERENCE_ISO: f64 = 12_800.;
const SHOT: f64 = 1.922e-4;
const READ: f64 = 1.092e-5;
// The display dither's variance, codes^2: triangular over +-1 code (1/6), then rounding (1/12).
const DITHER: f64 = 0.25;

/// The ISO the frame's exposure needs: 100 by day, the exposure triangle's by night.
fn iso([_, gain, _, _, altitude, hour]: [f64; 6]) -> f64 {
    let day = smooth(altitude, -9., 2.);
    let lens = CAM_F_NUMBER[0] + (CAM_F_NUMBER[1] - CAM_F_NUMBER[0]) * day;
    let night = ISO_PER_EXPOSURE * lens * lens * (hour * gain).max(0.);
    (100. * (night.max(100.) / 100.).powf(1. - day)).clamp(100., 25_600.)
}

/// The sensor's part of the grain, 8-bit codes: the reference camera's noise at that ISO less the dither's.
fn sensor(chip: [f64; 6]) -> f64 {
    let y = chip[0] / 255.;
    let s = iso(chip) / REFERENCE_ISO;
    let variance = (SHOT * y + READ * s) * s * 65_025. - DITHER;
    variance.max(0.).sqrt() * smooth(y, 0., 0.015) * (1. - smooth(y, 0.38, 0.74))
}

fn reference(chip: [f64; 6]) -> (f64, f64) {
    let [code, gain, stock, ..] = chip;
    let y = code / 255.;
    let fade = 1. - smooth(y, 0.38, 0.74);
    let speed = gain.clamp(0.5, 3.).sqrt();
    let old = 255. * stock * speed * 2.35 * smooth(y, 0.015, 0.10);
    let bounded = (255. * stock * speed.min(1.)).min(1.) * smooth(y, 0.015, 0.18);
    (old * fade, (bounded * fade).max(sensor(chip)))
}

#[test]
fn all_phases_separate_real_grain_from_wrong_seed() {
    let mut energy = 0.;
    let mut wrong = 0.;
    let mut count = 0;
    for seed in 0..64 {
        for y in 509..540 {
            for x in 386..417 {
                let g = noise(x, y, seed);
                energy += g * g;
                wrong += g * noise(x, y, (seed + 1) % 64);
                count += 1;
            }
        }
    }
    assert!((energy / count as f64 - 1.).abs() < 0.04);
    assert!((wrong / energy).abs() < 0.025);
    let (old, new) = reference(CHIPS[3]);
    assert!(old > 3.1 && new > 0.88 && new < 0.90);
    assert!(reference(CHIPS[2]).1 < 0.25);
}

#[test]
fn sensor_gain_is_nil_by_day_and_the_reference_frames_at_night() {
    // By day the camera stays at its base ISO whatever the meter's gain: the
    // stock alone, within one code at every display level.
    for gain in [0.25, 1., 5.65685, 16.] {
        for altitude in [2., 20., DAY[0]] {
            for stock in CAM_TONE_GRAIN {
                for code in 0..=255 {
                    let chip = [f64::from(code), gain, stock, 1080., altitude, 8.];
                    assert_eq!(iso(chip), 100.);
                    assert_eq!(sensor(chip), 0.);
                    assert!(reference(chip).1 <= 1.);
                }
            }
        }
    }
    // By night the ISO is the exposure triangle's, and the grain with the
    // display dither makes the reference frame's noise at that ISO.
    let frame = |code: f64, iso: f64| {
        let s = iso / REFERENCE_ISO;
        (0.0490 * code * s + 0.710 * s * s).sqrt()
    };
    for (code, measured) in [(10., 1.095), (25., 1.391), (40., 1.634), (65., 1.973)] {
        assert!((frame(code, REFERENCE_ISO) - measured).abs() < 2e-3);
    }
    for (gain, wanted) in [(ALLEY, 12_070.), (OVERLOOK, 19_410.), (LIT_STREET, 6_700.)] {
        let chip = |code: f64| [code, gain, CAM_TONE_GRAIN[0], 1080., NIGHT[0], NIGHT[1]];
        assert!((iso(chip(0.)) / wanted - 1.).abs() < 0.005, "gain {gain}: ISO {}", iso(chip(0.)));
        for code in [5., 10., 25., 40., 65., 90.] {
            let total = (sensor(chip(code)).powi(2) + DITHER).sqrt();
            let wanted = frame(code, iso(chip(code)));
            assert!((total - wanted).abs() < 2e-3, "gain {gain} code {code}: {total} codes, the frame's {wanted}");
        }
    }
    // The alley at night: 1.05, 1.34 and 1.58 codes with the dither at codes 10, 25 and 40.
    for (code, wanted) in [(10., 1.046), (25., 1.337), (40., 1.576)] {
        let grain = reference([code, ALLEY, CAM_TONE_GRAIN[0], 1080., NIGHT[0], NIGHT[1]]).1;
        assert!(((grain * grain + DITHER).sqrt() - wanted).abs() < 3e-3, "code {code}: grain {grain}");
    }
    // Black stays black, the highlights clean, and the ISO stops at the body's ceiling.
    let pushed = |code: f64| [code, 4., CAM_TONE_GRAIN[0], 1080., NIGHT[0], NIGHT[1]];
    assert_eq!(iso(pushed(0.)), 25_600.);
    for code in [0., 189., 220., 255.] {
        assert_eq!(sensor(pushed(code)), 0.);
    }
    // No exposure, no gain; dusk runs from the base ISO to the night's.
    assert_eq!(iso([40., 0., CAM_TONE_GRAIN[0], 1080., NIGHT[0], NIGHT[1]]), 100.);
    let mut last = 100.;
    for altitude in [2., 0., -3., -6., -9., -30.] {
        let v = iso([40., ALLEY, CAM_TONE_GRAIN[0], 1080., altitude, NIGHT[1]]);
        assert!(v >= last, "{altitude} deg: ISO {v} after {last}");
        last = v;
    }
    assert!((last / 12_070. - 1.).abs() < 0.005);
}

#[test]
fn sensor_constants_are_the_cameras_and_the_night_meters() {
    use eo_sky::night_photometry as night;
    let on = camera(true, false, false);
    let (_, grain, _) = stages(&on);
    // The lens and the day share are the camera model's.
    assert_eq!(CAM_F_NUMBER, [5.6, 8.0]);
    assert!(grain.contains("let sensor_lens = mix(5.6, 8.0, sensor_day);"));
    assert!(grain.contains("let sensor_day = smoothstep(-9.0, 2.0, asin(clamp(look.sun.y, -1.0, 1.0)) * 57.29578);"));
    for altitude in [-12., -9., -7., -3.5, 0., 2., 40.] {
        assert!((smooth(altitude, -9., 2.) - crate::cine_post::day_share(altitude)).abs() < 1e-12);
    }
    // ISO = 100 N^2 / (t 2^EV100). The shutter is the 180 degree one at 24
    // frames a second. The night meter shows its illuminance at its adapted
    // key: EV100 on the incident scale (ISO 2720, C = 250 lx s), at the
    // exposure the meter solves for the cinematic display.
    let shutter = f64::from(crate::motion_blur::DEFAULT_SHUTTER_SCALE) / 24.;
    let ev = night::NIGHT_METER_LUX / night::meter_key_scale() * 100. / eo_look::phys::METER_C;
    assert!((ev.log2() - 2.52).abs() < 0.01, "the night meter's EV100 is {}", ev.log2());
    let hour = night::meter_exposure(night::lamp_units_per_lux(NIGHT[0]), true);
    assert!((hour / NIGHT[1] - 1.).abs() < 0.02, "the night meter's exposure is {hour}, the captures carry {}", NIGHT[1]);
    let per = 100. / (shutter * ev * hour);
    assert!((per / ISO_PER_EXPOSURE - 1.).abs() < 0.02, "ISO per N^2 and unit of exposure is {per}");
    assert!(grain.contains("let sensor_night_iso = 520.0 * sensor_lens * sensor_lens * max(look.key.w * cam_state.gain, 0.0);"));
    assert!(grain.contains("100.0, 25600.0) / 12800.0;"));
    // The reference frame's noise, per unit of display value, less the dither the pass adds after.
    assert!((SHOT * 255. / 0.0490 - 1.).abs() < 1e-3 && (READ * 65_025. / 0.710 - 1.).abs() < 1e-3);
    assert!(grain.contains("(1.922e-4 * y + 1.092e-5 * sensor_speed) * sensor_speed - 0.25 * look.post2.y * look.post2.y;"));
    assert!(grain.contains("max(stock * density, sensor)"));
    // With the switch off none of it is compiled.
    let off = camera(false, false, false);
    assert!(!stages(&off).1.contains("sensor_"));
}

fn probe() -> String {
    use std::fmt::Write;
    let off = camera(false, false, false);
    let on = camera(true, false, false);
    let clear = camera(true, true, false);
    let mut src = String::from(r#"
struct Sensor { post2: vec4f, cam2: vec4f, key: vec4f, sun: vec4f, gain: f32 }
var<private> look: Sensor;
var<private> cine: Sensor;
var<private> cam_state: Sensor;
@group(0) @binding(0) var<storage, read_write> result: array<vec4f>;
"#);
    for name in ["CAM_LW", "SF_CAM_TONE", "SF_CINEMATIC_SHADERS", "SF_GAME_CINEMATIC", "SF_SENSOR_NOISE", "SF_ONE_CAMERA"] {
        let start = on.find(&format!("const {name}:")).unwrap();
        let decl = on[start..].split_once(';').unwrap().0;
        writeln!(src, "{decl};").unwrap();
    }
    for name in ["hash", "display_dither", "ph_pcg", "ph_rand", "ph_grain", "cam_grain_4k", "cam_grain_octave", "cam_grain_filmic"] {
        let start = on.find(&format!("fn {name}(")).unwrap();
        let end = start + on[start..].find("\n}").unwrap() + 2;
        writeln!(src, "{}", &on[start..end]).unwrap();
    }
    for (name, module) in [("original", &off), ("limited", &on), ("water", &clear)] {
        let (_, grain, dither) = stages(module);
        writeln!(src, r#"
fn {name}(pos: vec2f, dims: vec2f, code: f32) -> vec2f {{
    var d = vec3f(code / 255.0);
    {grain}
    let before_dither = dot(d, CAM_LW);
    {dither}
    return vec2f(before_dither, dot(d, CAM_LW)) * 255.0;
}}"#).unwrap();
    }
    writeln!(src, "const CHART = array<vec4f, {}>(", CHIPS.len()).unwrap();
    for [code, gain, stock, h, ..] in CHIPS {
        writeln!(src, "vec4f({code:.1}, {gain:.7}, {stock:.7}, {h:.1}),").unwrap();
    }
    // The hour as the pass reads it: the sine of the sun's altitude (`look.sun.y`), the hour's exposure (`look.key.w`).
    writeln!(src, ");\nconst HOUR = array<vec2f, {}>(", CHIPS.len()).unwrap();
    for [.., altitude, hour] in CHIPS {
        writeln!(src, "vec2f({:.9}, {hour:.7}),", altitude.to_radians().sin()).unwrap();
    }
    src.push_str(r#");
@compute @workgroup_size(1)
fn furnace(@builtin(global_invocation_id) i: vec3u) {
    let chip = CHART[i.y / 64u];
    let hour = HOUR[i.y / 64u];
    let dims = vec2f(chip.w * (16.0/9.0), chip.w);
    let pos = vec2f(397.5 + f32(i.y % 8u), 520.5 + f32(i.y / 8u % 8u));
    let phase = f32(i.x);
    look.post2 = vec4f(0., 1./255., 0., phase);
    look.sun = vec4f(0., hour.x, 0., 0.);
    look.key = vec4f(0., 0., 0., hour.y);
    cine.cam2 = vec4f(chip.z, 0., 0., 0.);
    cam_state.gain = chip.y;
    let j = 2u * (64u * i.y + i.x);
    let n = hash(pos, phase) + hash(pos.yx * 1.31, phase + 3.7) - 1.;
    result[j] = vec4f(original(pos, dims, chip.x), limited(pos, dims, chip.x));
    result[j + 1u] = vec4f(water(pos, dims, chip.x), n, phase);
}
"#);
    src
}

#[test]
fn camera_grain_gpu_calibrated_64_phase_chart() {
    let Some(values) = crate::metal_energy_tests::read_grid(probe(), 64, 64 * CHIPS.len() as u32) else {
        return;
    };
    for (chip, rows) in CHIPS.into_iter().zip(values.chunks_exact(64 * 64)) {
        let [code, _, _, height, ..] = chip;
        let (base, cap) = reference(chip);
        // Through dusk the ISO rides the GPU's own arc sine of the sun's height.
        let day = smooth(chip[4], -9., 2.);
        let tolerance = if day > 0. && day < 1. { 0.02 } else { 0.001 };
        let mut energy = [0.; 3];
        let mut wrong = 0.;
        for (i, row) in rows.iter().enumerate() {
            let [old, old_d, new, new_d, clean, clean_d, dither, phase] = row.map(f64::from);
            let seed = i as u32 % 64;
            let x = 397 + i as u32 / 64 % 8;
            let y = 520 + i as u32 / 512;
            assert_eq!(phase, seed as f64);
            assert!((clean - code).abs() < 0.001 && dither.abs() <= 1.);
            for (before, after) in [(old, old_d), (new, new_d), (clean, clean_d)] {
                assert!((after - (before + dither).clamp(0., 255.)).abs() < 0.001);
            }
            if height == 1080. {
                let dye = 0.18 * (0.2126 - 0.0722) - 0.06 * 0.7152;
                let pattern = noise(x, y, seed) + dye * noise(x + 17, y + 9, seed ^ 137);
                for (actual, sigma) in [(old, base), (new, cap)] {
                    let err = (actual - code - sigma * pattern).abs();
                    assert!(err < tolerance, "chip {chip:?} phase {seed} ({x},{y}) error {err} codes");
                }
                wrong += (new - code) * noise(x, y, (seed + 1) % 64);
            } else {
                // The high-resolution octave changes the pattern, not its gain.
                assert!(((new - code) * base - (old - code) * cap).abs() < 0.001);
            }
            for (acc, v) in energy.iter_mut().zip([old - code, new - code, dither]) {
                *acc += v * v;
            }
        }
        let [old, new, dither] = energy.map(|v| (v / rows.len() as f64).sqrt());
        eprintln!("display code {code} at {height}p, ISO {:.0}: RMS {old:.4} -> {new:.4}, dither {dither:.4}", iso(chip));
        assert!(dither > 0.30 && dither < 0.50);
        if base == 0. {
            assert!(old < 0.001);
        }
        if cap == 0. {
            assert!(new < 0.001);
            continue;
        }
        assert!((new / cap - 1.).abs() < 0.06);
        if height == 1080. {
            assert!((wrong / rows.len() as f64).abs() < 0.06 * cap.max(1.));
        }
        if sensor(chip) < cap {
            // The stock's part is the larger (all of the day, and a brightly
            // lit street at night): under the default, within one code.
            assert!(new < old && new < 1.06);
        }
    }
}
