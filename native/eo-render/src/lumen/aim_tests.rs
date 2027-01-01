//! `--probe-aim-rays` without a card: the plan's arithmetic as aim.wgsl `pa_make` does it
//! (the card test in hit_cache_tests.rs holds the shader's plan to the same `check`), that the
//! shared blocks do not add up to a bias over many frames, and that the modules are sound.
use std::f32::consts::PI;

pub(crate) const NONE: u32 = u32::MAX;
const MULTI: u32 = 256;
const SHARED: u32 = 512;

/// aim.wgsl `pa_direction_in`.
pub(crate) fn direction(cell: u32, offset: [f32; 2]) -> glam::Vec3 {
    let u = ((cell % 8) as f32 + offset[0]) * 0.25 - 1.0;
    let v = ((cell / 8) as f32 + offset[1]) * 0.25 - 1.0;
    let d = 1.0 - (u.abs() + v.abs());
    let r = 1.0 - d.abs();
    let phi = if r != 0.0 { PI * 0.25 * ((v.abs() - u.abs()) / r + 1.0) } else { 0.0 };
    let f = r * (2.0 - r * r).max(0.0).sqrt();
    let sign = |x: f32| if x > 0.0 { 1.0 } else if x < 0.0 { -1.0 } else { 0.0 };
    glam::Vec3::new(f * sign(u) * phi.cos().abs(), f * sign(v) * phi.sin().abs(), sign(d) * (1.0 - r * r))
}

fn block_cell(block: usize, k: usize) -> usize {
    (block / 4) * 16 + (block % 4) * 2 + (k / 2) * 8 + k % 2
}

pub(crate) fn block_of(cell: usize) -> usize {
    (cell / 16) * 4 + (cell % 8) / 2
}

/// What a plan must hold, whoever made it: `words` are a probe's 128 and `read` its cells.
/// Returns the rays, the shared blocks and the cells with more than one ray.
pub(crate) fn check(words: &[u32], read: u64) -> (u32, u32, u32) {
    let (slots, cells) = words.split_at(64);
    let reads = read.count_ones();
    let rays = slots.iter().filter(|&&w| w != NONE).count() as u32;
    assert!(rays <= reads, "{rays} rays for {reads} read cells");
    let mut used = [false; 64];
    let (mut shared, mut multi) = (std::collections::BTreeSet::new(), 0);
    for cell in 0..64 {
        let info = cells[cell];
        let (first, count) = ((info & 63) as usize, (info >> 6) & 7);
        if read >> cell & 1 == 0 {
            assert_eq!(count, 0, "an unread cell {cell} holds a value");
            continue;
        }
        assert!((1..=4).contains(&count), "read cell {cell} has {count} rays");
        for j in 0..count as usize {
            let word = slots[first + j];
            assert_ne!(word, NONE);
            used[first + j] = true;
            let from = (word & 63) as usize;
            assert!(read >> from & 1 == 1, "a ray into an unread cell");
            if info & SHARED != 0 {
                assert_eq!(block_of(from), block_of(cell));
                assert_eq!((count, word & MULTI), (1, 0));
                shared.insert(block_of(cell));
            } else {
                assert_eq!(from, cell);
                assert_eq!(word & MULTI != 0, count > 1);
            }
        }
        // the quarters of one cell's rays are distinct
        let quarters: std::collections::BTreeSet<u32> = (0..count as usize).map(|j| (slots[first + j] >> 6) & 3).collect();
        assert!(info & SHARED != 0 || count == 1 || quarters.len() == count as usize);
        multi += u32::from(count > 1);
    }
    assert_eq!(used.iter().filter(|&&u| u).count() as u32, rays, "a ray no cell reads");
    (rays, shared.len() as u32, multi)
}

/// aim.wgsl `pa_make` from the weights on: `before` the last frame's luminance by cell.
fn plan(before: &[f32; 64], cosine: &[f32; 64], read: u64, random: &mut impl FnMut() -> f32) -> [u32; 128] {
    let mut out = [0u32; 128];
    out[..64].fill(NONE);
    let is = |i: usize| read >> i & 1 == 1;
    let weight: [f32; 64] = std::array::from_fn(|i| if is(i) { before[i] * cosine[i].max(0.05) } else { 0.0 });
    let total: f32 = weight.iter().sum();
    let reads = read.count_ones();
    if !(total > 0.0) {
        for i in 0..64 {
            if is(i) {
                (out[i], out[64 + i]) = (i as u32, i as u32 | 64);
            }
        }
        return out;
    }
    let dim = 0.5 * total / reads as f32;
    let (mut shares, mut shared_reads, mut shared_blocks) = (0u32, 0u32, 0u32);
    for b in 0..16 {
        let cells: Vec<usize> = (0..4).map(|k| block_cell(b, k)).filter(|&i| is(i)).collect();
        let m = cells.len() as u32;
        if cells.iter().all(|&i| weight[i] <= dim) && m > 1 && shared_reads + m - shared_blocks - 1 <= 3 * (reads - shared_reads - m) {
            shares |= 1 << b;
            shared_reads += m;
            shared_blocks += 1;
        }
    }
    let mut extra = [0u32; 64];
    let mut freed = shared_reads - shared_blocks;
    while freed > 0 {
        let mut best = None;
        let mut most = 0.0;
        for i in 0..64 {
            if extra[i] == 0 && shares >> block_of(i) & 1 == 0 && weight[i] > most {
                most = weight[i];
                best = Some(i);
            }
        }
        let Some(best) = best else { break };
        extra[best] = freed.min(3);
        freed -= extra[best];
    }
    let mut next = 0usize;
    for b in 0..16 {
        let cells = (0..4).map(|k| block_cell(b, k)).filter(|&i| is(i));
        if shares >> b & 1 == 1 {
            let mut left = random() * cells.clone().map(|i| cosine[i].max(0.0) + 0.01).sum::<f32>();
            let mut taken = false;
            for i in cells {
                out[64 + i] = next as u32 | 64 | SHARED;
                if !taken {
                    out[next] = i as u32;
                    left -= cosine[i].max(0.0) + 0.01;
                    taken = left < 0.0;
                }
            }
            next += 1;
            continue;
        }
        for i in cells {
            let count = 1 + extra[i];
            let first = (random() * 4.0) as u32;
            for j in 0..count {
                out[next + j as usize] = i as u32 | ((first + j) & 3) << 6 | if count > 1 { MULTI } else { 0 };
            }
            out[64 + i] = next as u32 | count << 6;
            next += count as usize;
        }
    }
    out
}

fn random(seed: u64) -> impl FnMut() -> f32 {
    let mut s = seed;
    move || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        (s >> 40) as f32 / (1u64 << 24) as f32
    }
}

/// The mean over `frames` of the aimed integral, over the integral of the cells' true means,
/// and the mean rays. Every ray takes a random point of its cell or quarter.
fn mean_of(radiance: &dyn Fn(glam::Vec3) -> f32, normal: glam::Vec3, frames: u32) -> (f64, f64, f64) {
    let cosine: [f32; 64] = std::array::from_fn(|i| normal.dot(direction(i as u32, [0.5, 0.5])));
    let read = (0..64).fold(0u64, |m, i| m | u64::from(cosine[i] > -0.2) << i);
    let truth: f64 = (0..64u32)
        .filter(|&i| cosine[i as usize] > 0.0)
        .map(|i| {
            let n = 64;
            let mean: f64 = (0..n * n)
                .map(|k| f64::from(radiance(direction(i, [((k % n) as f32 + 0.5) / n as f32, ((k / n) as f32 + 0.5) / n as f32]))))
                .sum::<f64>() / f64::from(n * n);
            mean * f64::from(cosine[i as usize])
        })
        .sum();
    let mut r = random(0x9e37_79b9_7f4a_7c15);
    let mut before = [0f32; 64];
    let (mut sum, mut rays) = (0f64, 0u64);
    for frame in 0..frames + 1 {
        let words = plan(&before, &cosine, read, &mut r);
        let (used, ..) = check(&words, read);
        let answers: Vec<f32> = words[..64]
            .iter()
            .map(|&w| {
                if w == NONE {
                    return 0.0;
                }
                let mut at = [r(), r()];
                if w & MULTI != 0 {
                    let q = (w >> 6) & 3;
                    at = [((q & 1) as f32 + at[0]) * 0.5, ((q >> 1) as f32 + at[1]) * 0.5];
                }
                radiance(direction(w & 63, at))
            })
            .collect();
        let mut value = [0f32; 64];
        for i in 0..64 {
            let (first, count) = ((words[64 + i] & 63) as usize, ((words[64 + i] >> 6) & 7) as usize);
            if count > 0 {
                value[i] = answers[first..first + count].iter().sum::<f32>() / count as f32;
            }
            before[i] = value[i].max(0.7 * before[i]);
        }
        // the first frame has no history
        if frame > 0 {
            sum += (0..64).map(|i| f64::from(value[i] * cosine[i].max(0.0))).sum::<f64>();
            rays += u64::from(used);
        }
    }
    (sum / f64::from(frames) / truth, rays as f64 / f64::from(frames), f64::from(read.count_ones()))
}

#[test]
fn a_probes_plan_holds_its_rays_and_a_value_for_every_read_cell() {
    let mut r = random(7);
    for case in 0..4000 {
        let normal = glam::Vec3::new(r() - 0.5, r() - 0.5, r() - 0.5).normalize();
        let cosine: [f32; 64] = std::array::from_fn(|i| normal.dot(direction(i as u32, [0.5, 0.5])));
        let read = match case % 3 {
            0 => u64::MAX,
            1 => (0..64).fold(0u64, |m, i| m | u64::from(cosine[i] > -0.2) << i),
            _ => (0..64).fold(0u64, |m, i| m | u64::from(r() < 0.3) << i),
        };
        let spread = 1 + case % 7;
        let before: [f32; 64] = std::array::from_fn(|_| if r() < 0.1 * spread as f32 { r().powi(6) * 1000.0 } else { 0.0 });
        let words = plan(&before, &cosine, read, &mut r);
        let (rays, shared, multi) = check(&words, read);
        if before.iter().enumerate().all(|(i, &v)| v == 0.0 || read >> i & 1 == 0) {
            assert_eq!((rays, shared, multi), (read.count_ones(), 0, 0), "nothing known: the even plan");
            assert!((0..64).all(|i| words[i] == if read >> i & 1 == 1 { i as u32 } else { NONE }));
        }
    }
}

#[test]
fn shared_blocks_do_not_add_up_to_a_bias_over_many_frames() {
    let normals = [glam::Vec3::Z, glam::Vec3::Y, glam::Vec3::new(0.5, 0.6, -0.62).normalize()];
    for (k, normal) in normals.into_iter().enumerate() {
        // a smooth slope with a brighter side, and one bright cell among dark ones
        let side = (normal + glam::Vec3::new(0.9, 0.2, 0.1)).normalize();
        let gradient = move |d: glam::Vec3| 1.0 + 3.0 * (d.dot(side) + 1.0) + 40.0 * d.dot(side).max(0.0).powi(6);
        let cell = (0..64).max_by(|&a, &b| {
            let at = |c: u32| direction(c, [0.5, 0.5]).dot(side);
            at(a).total_cmp(&at(b))
        }).unwrap();
        let bright_cell = direction(cell, [0.5, 0.5]);
        let bright = move |d: glam::Vec3| if d.dot(bright_cell) > 0.985 { 500.0 } else { 1.0 };
        for (name, radiance) in [("gradient", &gradient as &dyn Fn(glam::Vec3) -> f32), ("bright cell", &bright)] {
            let (mean, rays, reads) = mean_of(radiance, normal, 40_000);
            eprintln!("probe aim, normal {k}, {name}: mean {mean:.4} of the truth, {rays:.1} rays for {reads} read cells");
            assert!((mean - 1.0).abs() < 0.008, "{name} along {normal}: {mean}");
            assert!(rays <= reads);
        }
    }
}

#[test]
fn a_constant_light_gives_every_read_cell_that_light() {
    let (mean, ..) = mean_of(&|_| 3.0, glam::Vec3::Z, 100);
    assert!((mean - 1.0).abs() < 1e-5, "{mean}");
}

#[test]
fn the_plan_maps_a_cell_as_the_trace_does_and_the_modules_are_sound() {
    let (trace, aim) = (crate::wgsl!("probe_trace.wgsl"), crate::wgsl!("aim.wgsl"));
    for line in [
        "let d = 1. - (abs(uv.x) + abs(uv.y));",
        "phi = (LK_PI * .25) * ((abs(uv.y) - abs(uv.x)) / r + 1.);",
        "let f = r * sqrt(2. - r * r);",
        "return vec3f(f * sign(uv.x) * abs(cos(phi)), f * sign(uv.y) * abs(sin(phi)), sign(d) * (1. - r * r));",
    ] {
        assert!(trace.contains(line) && aim.contains(line), "{line}");
    }
}

#[test]
fn lumen_probe_aim_guide_and_filter_compile_together() {
    use crate::look::{ShaderFeatures, with_shader_features};
    use crate::rt_gi;
    use wgpu::naga;

    let features = ShaderFeatures { rt_gi: true, surface_lighting: true, ..ShaderFeatures::NONE };
    for filter in [false, true] {
        with_shader_features(features, || rt_gi::with_lumen_screen_probes(true, || {
            super::super::probe_filter::with(filter, || {
                let source = super::pass_source(&rt_gi::lumen_source(true, false));
                let module = naga::front::wgsl::parse_str(&source)
                    .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&source)));
                naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
                    .validate(&module).unwrap_or_else(|e| panic!("{e:?}"));
            });
        }));
    }
}
