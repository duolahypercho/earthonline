//! `--probe-even-classes` without a card: the composed shaders with and without the switch, naga's
//! Metal writer over them, and the classes' arithmetic (the sequences and `lp_integral`, in Rust) on
//! walls facing east and south under even light and under a room with a bright window.
use super::*;
use std::f32::consts::PI;

#[test]
fn without_the_switch_the_probe_shaders_are_the_text_as_it_was() {
    with(false, || {
        for text in ["    var count = 0u;\n", "    let factor = 2. * LK_PI / max(1., f32(count));\n", FOURTH, "anything"] {
            assert_eq!(specialize(text.to_owned()), text);
        }
        assert_eq!(code(), 0.0);
    });
    with(true, || assert_eq!(code(), 2.0));
}

/// Every form of the probe sources, with the switch: each place found once, the module sound,
/// and naga's Metal writer takes it.
#[test]
fn even_classes_probe_shaders_validate_and_write_metal_in_every_form() {
    use wgpu::naga;
    for (jitter, trace) in [(false, false), (false, true), (true, false), (true, true)] {
        let compose = |on: bool| crate::rt_gi::lumen::jitter::with(jitter, || with(on, || crate::rt_gi::lumen_source(trace, false)));
        let (was, now) = (compose(false), compose(true));
        assert!(!was.contains("lp_even"), "jitter {jitter} trace {trace}");
        assert_eq!(now.contains("cosines"), !trace || was.contains("fn lp_integral("), "jitter {jitter} trace {trace}");
        assert_eq!(now.contains("moved[cls]"), jitter, "jitter {jitter} trace {trace}");
        if was == now {
            continue;
        }
        let module = naga::front::wgsl::parse_str(&now).unwrap_or_else(|e| panic!("jitter {jitter} trace {trace}: {}", e.emit_to_string(&now)));
        let _info = naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all()).validate(&module).expect("sound");
        #[cfg(target_os = "macos")]
        {
            let options = naga::back::msl::Options { lang_version: (3, 1), ..Default::default() };
            naga::back::msl::write_string(&module, &_info, &options, &Default::default()).expect("Metal text");
        }
    }
}

#[derive(Clone, Copy)]
struct Rule {
    /// Divide by the sum of the cosines, not by the count.
    sum: bool,
    /// One point of R2 a frame for every class, not every fourth point.
    step: bool,
}
const BUILT: Rule = Rule { sum: false, step: false };
const EVEN_RULE: Rule = Rule { sum: true, step: true };

/// jitter.rs `lp_offset` over R2, and `EACH`.
fn offset(rule: Rule, frame: u32, class: u32) -> [f32; 2] {
    const STEP: [u32; 2] = [3242174889, 2447445414];
    const MOVED: [[f32; 2]; 4] = [[0.0, 0.0], [0.5, 0.25], [0.25, 0.75], [0.75, 0.5]];
    let n = if rule.step { frame % 1024 } else { (frame % 1024) * 4 + class };
    let at: [f32; 2] = std::array::from_fn(|k| (0x8000_0000u32.wrapping_add(n.wrapping_mul(STEP[k])) >> 8) as f32 / 16_777_216.0);
    if rule.step { std::array::from_fn(|k| (at[k] + MOVED[class as usize][k]).fract()) } else { at }
}

use crate::rt_gi::lumen::aim::tests::direction;

type Light = dyn Fn(glam::Vec3) -> f32;

/// A probe of each class: its 64 rays' light and cosine.
fn rays(rule: Rule, frame: u32, normal: glam::Vec3, light: &Light) -> [[(f32, f32); 64]; 4] {
    std::array::from_fn(|c| {
        let at = offset(rule, frame, c as u32);
        std::array::from_fn(|i| {
            let d = direction(i as u32, at);
            (light(d), normal.dot(d).max(0.0))
        })
    })
}

/// probe_filter.wgsl on a flat wall (each cell the four classes' cosine-weighted mean), then
/// `lp_integral` of class `class`'s probe.
fn gather(rule: Rule, rows: &[[(f32, f32); 64]; 4], class: usize) -> f32 {
    let (mut total, mut cosines, mut count) = (0.0f32, 0.0f32, 0u32);
    for i in 0..64 {
        let cos = rows[class][i].1;
        if cos <= 0.0 {
            continue;
        }
        let weight: f32 = rows.iter().map(|r| r[i].1).sum();
        total += rows.iter().map(|r| r[i].0 * r[i].1).sum::<f32>() / weight * cos;
        cosines += cos;
        count += 1;
    }
    if rule.sum { PI * total / cosines } else { 2.0 * PI * total / count.max(1) as f32 }
}

/// The history: weight 1/(n+1) down to 1/16 (the temporal stage's limit while the points move).
fn keep(value: &mut Option<f32>, k: u32, now: f32) {
    *value = Some(value.map_or(now, |v| v + (now - v) / (k.min(15) + 1) as f32));
}

fn truth(normal: glam::Vec3, light: &Light) -> f32 {
    let mut total = 0.0f64;
    let n = 24;
    for i in 0..64 {
        for a in 0..n {
            for b in 0..n {
                let d = direction(i, [(a as f32 + 0.5) / n as f32, (b as f32 + 0.5) / n as f32]);
                total += f64::from(light(d) * normal.dot(d).max(0.0));
            }
        }
    }
    (4.0 * std::f64::consts::PI * total / f64::from(64 * n * n)) as f32
}

/// Percent: how far the classes are from each other (rms about their mean), and how far their
/// mean over many frames is from the exact value.
fn classes(rule: Rule, normal: glam::Vec3, light: &Light) -> (f32, f32) {
    let exact = truth(normal, light);
    let (mut spread, mut means) = (0.0f32, 0.0f32);
    let lasts: Vec<u32> = (0..24).map(|k| 131 + k * 397).collect();
    for &last in &lasts {
        let mut value = [None; 4];
        for (k, frame) in (last - 64..=last).enumerate() {
            let rows = rays(rule, frame, normal, light);
            for c in 0..4 {
                keep(&mut value[c], k as u32, gather(rule, &rows, c));
            }
        }
        let value = value.map(Option::unwrap);
        let mean = value.iter().sum::<f32>() / 4.0;
        spread += value.iter().map(|v| (v / mean - 1.0).powi(2)).sum::<f32>() / 4.0;
        means += mean / exact;
    }
    (100.0 * (spread / lasts.len() as f32).sqrt(), 100.0 * (means / lasts.len() as f32 - 1.0))
}

fn window(d: glam::Vec3) -> f32 {
    if d.dot(glam::Vec3::new(0.93, 0.25, 0.27).normalize()) > 0.96 { 20.0 } else { 1.0 }
}

const EAST: glam::Vec3 = glam::Vec3::X;
const SOUTH: glam::Vec3 = glam::Vec3::Z;

#[test]
fn even_classes_agree_on_both_walls_and_keep_the_mean() {
    let flat: &Light = &|_| 1.0;
    let lit: &Light = &window;
    // wall, light, the most the classes may differ with the switch, the most the mean may be off
    for (name, normal, light, spread_limit, mean_limit) in [
        ("facing x, even light", EAST, flat, 0.02, 0.02),
        ("facing x, bright window", EAST, lit, 0.5, 2.5),
        ("facing z, even light", SOUTH, flat, 0.02, 0.02),
        ("facing z, bright window", SOUTH, lit, 2.2, 2.5),
    ] {
        let (was, was_mean) = classes(BUILT, normal, light);
        let (now, now_mean) = classes(EVEN_RULE, normal, light);
        eprintln!("even classes, {name}: classes differ {was:.2} -> {now:.2} %; mean against exact {was_mean:+.2} -> {now_mean:+.2} %");
        assert!(now <= spread_limit, "{name}: {now}");
        assert!(now_mean.abs() <= mean_limit, "{name}: mean off {now_mean}");
    }
    assert!(classes(BUILT, EAST, flat).0 > 2.0, "the fault is in the model");
    // the other way round and with no class shift at all the fixed directions would be back:
    // every class's one point must still move over the cell
    let points: Vec<[f32; 2]> = (0..16).map(|f| offset(EVEN_RULE, f, 0)).collect();
    for k in 0..2 {
        let (least, most) = points.iter().fold((1.0f32, 0.0f32), |(a, b), p| (a.min(p[k]), b.max(p[k])));
        assert!(most - least > 0.75, "16 frames cover {least}..{most} of a cell's side {k}");
    }
}

/// Frames after the light of a wall changes until a probe's history stays within 5 % of where it
/// settles (its mean over later frames), without the temporal clamp's shortening.
fn settle(rule: Rule, normal: glam::Vec3, from: &Light, to: &Light) -> u32 {
    let mut worst = 0;
    for start in [200u32, 517, 901, 1300] {
        let mut settled = [0.0f32; 4];
        for frame in start + 64..start + 320 {
            let rows = rays(rule, frame, normal, to);
            for (c, s) in settled.iter_mut().enumerate() {
                *s += gather(rule, &rows, c) / 256.0;
            }
        }
        let mut value = [None; 4];
        for k in 0..64 {
            let rows = rays(rule, start - 64 + k, normal, from);
            for c in 0..4 {
                keep(&mut value[c], k, gather(rule, &rows, c));
            }
        }
        let mut last_out = 0;
        for k in 0..160 {
            let rows = rays(rule, start + k, normal, to);
            for c in 0..4 {
                keep(&mut value[c], 64 + k, gather(rule, &rows, c));
                if (value[c].unwrap() / settled[c] - 1.0).abs() > 0.05 {
                    last_out = k + 1;
                }
            }
        }
        worst = worst.max(last_out);
    }
    worst
}

#[test]
fn even_classes_settle_as_fast_after_a_light_change() {
    let (dim, bright, lit): (&Light, &Light, &Light) = (&|_| 1.0, &|_| 3.0, &window);
    for (name, normal, from, to) in [
        ("x, light three times up", EAST, dim, bright),
        ("x, window opens", EAST, dim, lit),
        ("z, light three times up", SOUTH, dim, bright),
        ("z, window opens", SOUTH, dim, lit),
    ] {
        let (was, now) = (settle(BUILT, normal, from, to), settle(EVEN_RULE, normal, from, to));
        eprintln!("even classes settle, {name}: {was} -> {now} frames to 5 %");
        assert!(now <= was + 4, "{name}: {was} -> {now}");
    }
}
