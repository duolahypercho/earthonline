// SPDX-License-Identifier: Apache-2.0
//! Optional, source-bound forehead correction for a 4K portrait.
//! All donor coordinates come from the local recipe. Only paired broad
//! differences are transferred. High-frequency structure stays on its UV.
use crate::pack::{Original, sha};
use anyhow::{Context, Result, ensure};
use serde_json::{Value, json};
use std::collections::BTreeMap;
use texpresso::{Algorithm, Format, Params};

const SIZE: usize = 4096;
const SIDE: usize = 512;
const RADIUS: usize = 8;
const NAME: [&str; 3] = ["head.bc3", "head.bc5", "skin.bc3"];
const CODEC: [Format; 3] = [Format::Bc3, Format::Bc5, Format::Bc3];
const ATLAS: usize = 256;
const PLANE: usize = ATLAS * ATLAS * 4;
type Mark = ([usize; 2], [isize; 2], f32, f32);

fn point(v: &Value) -> Result<[usize; 2]> {
    let xy = v
        .as_array()
        .filter(|m| m.len() == 2)
        .context("expected two coordinates")?;
    let read = |k: usize| {
        xy[k]
            .as_u64()
            .filter(|&n| n < SIZE as u64)
            .map(|n| n as usize)
            .context("invalid chart coordinate")
    };
    Ok([read(0)?, read(1)?])
}
fn window(recipe: &Value) -> Result<([usize; 2], Vec<Mark>)> {
    ensure!(
        recipe.as_object().is_some_and(|r| r
            .keys()
            .all(|k| matches!(k.as_str(), "version" | "source" | "origin" | "marks"))),
        "unknown local skin setting"
    );
    let origin = point(&recipe["origin"])?;
    ensure!(
        origin.iter().all(|&x| x % 256 == 0 && x + SIDE <= SIZE),
        "expected a 256-aligned study window"
    );
    let mut marks = Vec::new();
    let mut regions = Vec::<([usize; 2], usize)>::new();
    for m in recipe["marks"]
        .as_array()
        .filter(|a| (1..=2).contains(&a.len()))
        .context("expected one or two local marks")?
    {
        ensure!(
            m.as_object().is_some_and(|o| o.len() == 3),
            "expected target, donor and core"
        );
        let target = point(&m["target"])?;
        let donor = point(&m["donor"])?;
        let inner = m["core"]
            .as_u64()
            .filter(|&r| (8..=48).contains(&r))
            .context("invalid core radius")? as usize;
        let outer = inner + 20;
        for p in [target, donor] {
            let r = outer + RADIUS + 4;
            ensure!(
                (0..2).all(|i| p[i] >= origin[i] + r && p[i] + r < origin[i] + SIDE),
                "support outside the registered window"
            );
            ensure!(
                regions.iter().all(|&(q, s)| distance(p, q)
                    >= (outer + usize::from(p == donor) * RADIUS + s) as f64),
                "overlapping treatment or source"
            );
            regions.push((p, if p == target { outer } else { outer + RADIUS }));
        }
        ensure!(distance(target, donor) <= 256., "donor too distant");
        let offset = std::array::from_fn(|i| donor[i] as isize - target[i] as isize);
        marks.push((target, offset, inner as f32, outer as f32));
    }
    Ok((origin, marks))
}
fn distance(a: [usize; 2], b: [usize; 2]) -> f64 {
    (a[0].abs_diff(b[0]) as f64).hypot(a[1].abs_diff(b[1]) as f64)
}
type Maps = [Vec<u8>; 3];
type Pixel = [[u8; 4]; 3];
type Surface = [f32; 8];
fn index(level: usize, x: usize, y: usize) -> usize {
    let side = SIZE >> level;
    assert!(x < side && y < side);
    (SIZE * SIZE - side * side) * 4 / 3 + 16 * ((y / 4) * (side / 4) + x / 4)
}
fn decode(maps: &Maps, at: usize) -> [Pixel; 16] {
    let mut out = [[[0; 4]; 3]; 16];
    for i in 0..3 {
        for (o, p) in out
            .iter_mut()
            .zip(CODEC[i].decompress_block(&maps[i][at..at + 16]))
        {
            o[i] = p;
        }
    }
    out
}
// Move a source palette toward the local target mean without replacing its
// measured selector pattern. This competes with the native compressor.
fn shifted(source: &[u8], rgb: bool, mean: [f32; 4]) -> [u8; 8] {
    let mut data: [u8; 8] = source.try_into().unwrap();
    if rgb {
        for i in [0, 2] {
            let v = u16::from_le_bytes([data[i], data[i + 1]]);
            let mut w = 0u16;
            for (j, offset, bits) in [(0, 11, 31), (1, 5, 63), (2, 0, 31)] {
                let a = (v >> offset) & bits;
                let b = (a as f32 + mean[j] * bits as f32 / 255.)
                    .round()
                    .clamp(0., bits as f32) as u16;
                w |= b << offset;
            }
            data[i..i + 2].copy_from_slice(&w.to_le_bytes());
        }
    } else {
        for i in [0, 1] {
            data[i] = (data[i] as f32 + mean[0]).round().clamp(0., 255.) as u8;
        }
    }
    data
}
fn encode(maps: &mut Maps, at: usize, p: &[Pixel; 16]) -> [Pixel; 16] {
    for i in 0..3 {
        let rgba = p.map(|q| q[i]);
        let mut bytes = [0; 16];
        let opts = Params {
            algorithm: Algorithm::ClusterFit,
            ..Default::default()
        };
        CODEC[i].compress_block_masked(rgba, 0xffff, opts, &mut bytes);
        // Packed halves are independent. Keep source bits if recompression
        // increases error or makes no improvement. Skin alpha is measured depth.
        let source = &maps[i][at..at + 16];
        let raw = CODEC[i].decompress_block(source);
        for half in 0..2 {
            let channels = match (i, half) {
                (0, 0) => 3..4,
                (0, 1) => 0..3,
                (1, 0) => 0..1,
                (1, 1) => 1..2,
                (2, 0) => 3..4,
                (2, 1) => 0..1,
                _ => unreachable!(),
            };
            let start = 8 * half;
            let mut mean = [0.; 4];
            for c in channels.clone() {
                mean[c - channels.start] = raw
                    .iter()
                    .zip(rgba)
                    .map(|(a, b)| f32::from(b[c]) - f32::from(a[c]))
                    .sum::<f32>()
                    / 16.;
            }
            let err = |block: &[[u8; 4]; 16]| {
                let mut score = 0i32;
                for c in channels.clone() {
                    let diff = |k: usize| i32::from(block[k][c]) - i32::from(rgba[k][c]);
                    for k in 0..16 {
                        score += diff(k).pow(2);
                        if k % 4 != 0 {
                            score += (diff(k) - diff(k - 1)).pow(2);
                        }
                        if k >= 4 {
                            score += (diff(k) - diff(k - 4)).pow(2);
                        }
                    }
                }
                score
            };
            let original = &source[start..start + 8];
            let mut best: [u8; 8] = original.try_into().unwrap();
            let mut score = err(&raw);
            if !(i == 2 && half == 0) {
                let cooked: [u8; 8] = bytes[start..start + 8].try_into().unwrap();
                let shift = shifted(original, half == 1 && i != 1, mean);
                for choice in [shift, cooked] {
                    bytes[start..start + 8].copy_from_slice(&choice);
                    let test = err(&CODEC[i].decompress_block(&bytes));
                    if test < score {
                        best = choice;
                        score = test;
                    }
                }
            }
            bytes[start..start + 8].copy_from_slice(&best);
        }
        maps[i][at..at + 16].copy_from_slice(&bytes);
    }
    let actual = decode(maps, at);
    for (output, wanted) in actual.iter().zip(p) {
        assert_eq!(
            output[2][1..],
            wanted[2][1..],
            "changed contact or transmission"
        );
    }
    actual
}
fn srgb(v: u8) -> f32 {
    let x = v as f32 / 255.;
    if x <= 0.04045 {
        x / 12.92
    } else {
        ((x + 0.055) / 1.055).powf(2.4)
    }
}
fn byte(v: f32) -> u8 {
    (v.clamp(0., 1.) * 255.).round() as u8
}
fn rgb(v: f32) -> u8 {
    byte(if v <= 0.0031308 {
        v * 12.92
    } else {
        1.055 * v.powf(1. / 2.4) - 0.055
    })
}
fn from(p: Pixel) -> Surface {
    let [x, y] = [p[1][0], p[1][1]].map(|q| q as f32 / 127.5 - 1.);
    let z = (1. - x * x - y * y).max(0.).sqrt();
    let d = (x * x + y * y + z * z).sqrt().max(0.00001);
    [
        srgb(p[0][0]),
        srgb(p[0][1]),
        srgb(p[0][2]),
        p[0][3] as f32 / 255.,
        x / d,
        y / d,
        z / d,
        (p[2][0] as f32 / 255.).powi(4),
    ]
}
fn norm(v: Surface) -> f32 {
    (v[4] * v[4] + v[5] * v[5] + v[6] * v[6]).sqrt()
}
fn filtered(mut v: Surface) -> Surface {
    let len = norm(v).max(0.05);
    for k in 4..7 {
        v[k] /= len;
    }
    v[7] = (v[7] + (2. * (1. - len) / len).max(0.)).clamp(0., 1.);
    v
}
fn to(v: Surface, mut p: Pixel) -> Pixel {
    let inv = 1. / norm(v).max(1e-6);
    for k in 0..3 {
        p[0][k] = rgb(v[k]);
    }
    p[0][3] = byte(v[3]);
    for k in 0..2 {
        p[1][k] = byte(v[4 + k] * inv * 0.5 + 0.5);
    }
    p[2][0] = byte(v[7].max(0.).sqrt().sqrt());
    p
}
fn sample(base: &Maps, origin: [usize; 2]) -> Vec<Pixel> {
    let mut data = vec![[[0; 4]; 3]; SIDE * SIDE];
    for y in (0..SIDE).step_by(4) {
        for x in (0..SIDE).step_by(4) {
            let block = decode(base, index(0, x + origin[0], y + origin[1]));
            for (k, p) in block.iter().enumerate() {
                data[(y + k / 4) * SIDE + x + k % 4] = *p;
            }
        }
    }
    data
}
fn at(origin: [usize; 2], x: usize, y: usize) -> usize {
    (y - origin[1]) * SIDE + x - origin[0]
}
fn weight(d: f32, a: f32, b: f32) -> f32 {
    let t = ((b - d) / (b - a)).clamp(0., 1.);
    t * t * (3. - 2. * t)
}
// Preserve real target pores. Use only broad, paired differences of the
// same skin from translated donor neighborhoods, not a filtered output.
// The residual is a high-pass of the original and remains on the same UV.
fn transfer(
    base: &[Pixel],
    origin: [usize; 2],
    marks: &[Mark],
) -> Result<(Vec<Surface>, Vec<Surface>)> {
    let radius = RADIUS;
    let before = base.iter().copied().map(from).collect::<Vec<_>>();
    let mut after = before.clone();
    for ([cx, cy], [dx, dy], inner, outer) in marks.iter().copied() {
        let r = outer as usize;
        for y in cy - r..=cy + r {
            for x in cx - r..=cx + r {
                let d = (x.abs_diff(cx) as f32).hypot(y.abs_diff(cy) as f32);
                let t = weight(d, inner, outer);
                if t == 0. {
                    continue;
                }
                let id = at(origin, x, y);
                let donor = at(
                    origin,
                    x.checked_add_signed(dx).unwrap(),
                    y.checked_add_signed(dy).unwrap(),
                );
                let mut delta = [0.; 8];
                let mut total = 0.;
                for j in -(radius as isize)..=radius as isize {
                    for i in -(radius as isize)..=radius as isize {
                        let offset = j * SIDE as isize + i;
                        ensure!(
                            [id, donor]
                                .into_iter()
                                .all(|i| base[i.checked_add_signed(offset).unwrap()][2][1..]
                                    == [255, 0, 255]),
                            "incompatible skin coverage"
                        );
                        let a = before[id.checked_add_signed(offset).unwrap()];
                        let b = before[donor.checked_add_signed(offset).unwrap()];
                        let w = ((radius + 1 - i.unsigned_abs()) * (radius + 1 - j.unsigned_abs()))
                            as f32;
                        for k in 0..7 {
                            delta[k] += (b[k] - a[k]) * w;
                        }
                        delta[7] +=
                            (f32::from(base[donor.checked_add_signed(offset).unwrap()][2][0])
                                - f32::from(base[id.checked_add_signed(offset).unwrap()][2][0]))
                                / 255.
                                * w;
                        total += w;
                    }
                }
                for k in 0..7 {
                    after[id][k] += t * delta[k] / total;
                }
                after[id][7] = (f32::from(base[id][2][0]) / 255. + t * delta[7] / total).powi(4);
                ensure!(after[id][6] > 0.5, "invalid recipient normal");
                let len = norm(after[id]);
                for k in 4..7 {
                    after[id][k] /= len;
                }
            }
        }
    }
    Ok((before, after))
}

fn down(p: &[Surface], n: usize) -> Vec<Surface> {
    let mut q = vec![[0.; 8]; n * n / 4];
    for y in 0..n / 2 {
        for x in 0..n / 2 {
            let at = (y * 2 * n) + x * 2;
            let out = &mut q[y * n / 2 + x];
            for id in [at, at + 1, at + n, at + n + 1] {
                for k in 0..8 {
                    out[k] += p[id][k] * 0.25;
                }
            }
        }
    }
    q
}
fn delta_mip(
    origin: [usize; 2],
    maps: &mut Maps,
    level: usize,
    before: &[Surface],
    after: &[Surface],
    n: usize,
) -> Result<usize> {
    let mut blocks = std::collections::BTreeMap::<usize, Vec<(usize, usize)>>::new();
    let [ox, oy] = origin.map(|v| v >> level);
    for i in 0..before.len() {
        if before[i] == after[i] {
            continue;
        }
        let x = ox + i % n;
        let y = oy + i / n;
        blocks
            .entry(index(level, x, y))
            .or_default()
            .push((i, (y % 4) * 4 + x % 4));
    }
    let mut changed = 0;
    let mut border = [[0f64; 4]; 2];
    let mut border_pairs = 0usize;
    let mut altered = std::collections::BTreeMap::new();
    let mut original_bytes = std::collections::BTreeMap::new();
    let side = SIZE >> level;
    let offset = (SIZE * SIZE - side * side) * 4 / 3;
    for (pos, taps) in blocks {
        let source: [[u8; 16]; 3] =
            std::array::from_fn(|c| maps[c][pos..pos + 16].try_into().unwrap());
        let old = decode(maps, pos);
        let mut pixels = old;
        for (i, k) in taps {
            let a = if level == 0 {
                before[i]
            } else {
                filtered(before[i])
            };
            let b = if level == 0 {
                after[i]
            } else {
                filtered(after[i])
            };
            let mut v = from(old[k]);
            for j in 0..8 {
                v[j] += b[j] - a[j];
            }
            pixels[k] = to(v, old[k]);
        }
        if pixels == old {
            continue;
        }
        // Coarse BC blocks can straddle multiple face regions. Do not
        // recompress contact, validity or depth data on other surfaces.
        if old.iter().any(|v| v[2][1..] != [255, 0, 255]) {
            anyhow::bail!("mixed skin coverage in mip {level}");
        }
        let proposed = encode(maps, pos, &pixels);
        if proposed != old {
            original_bytes.insert(pos, source);
            altered.insert(pos, old);
        }
    }
    // Quantization can create jumps where the feather disappears. Recheck
    // newly exposed boundaries whenever a packed half is restored. Each
    // rollback removes a candidate, so this process must terminate.
    loop {
        let mut excess = [0f64; 4];
        let mut worst = [(0f64, 0usize); 4];
        for (&pos, old) in &altered {
            let proposed = decode(maps, pos);
            let block = (pos - offset) / 16;
            let x = block % (side / 4) * 4;
            let y = block / (side / 4) * 4;
            let mut gain = [0f64; 4];
            for (u, v, first, last, step) in [
                (x.wrapping_sub(1), y, 0, 3, 4),
                (x + 4, y, 3, 0, 4),
                (x, y.wrapping_sub(1), 0, 12, 1),
                (x, y + 4, 12, 0, 1),
            ] {
                if u >= side || v >= side {
                    continue;
                }
                let neighbor = index(level, u, v);
                if altered.contains_key(&neighbor) {
                    continue;
                }
                let original = decode(maps, neighbor);
                for j in 0..4 {
                    let a = delta(old[first + j * step], original[last + j * step]);
                    let b = delta(proposed[first + j * step], original[last + j * step]);
                    for c in 0..4 {
                        gain[c] += f64::from(b[c]) - f64::from(a[c]);
                    }
                }
            }
            for c in 0..4 {
                excess[c] += gain[c];
                if gain[c] > worst[c].0 {
                    worst[c] = (gain[c], pos);
                }
            }
        }
        if excess.iter().all(|&e| e <= 0.) {
            break;
        }
        for (c, m, l, h) in [(0, 0, 8, 16), (1, 1, 0, 16), (2, 2, 8, 16), (3, 0, 0, 8)] {
            if excess[c] > 0. {
                let pos = worst[c].1;
                let source = original_bytes[&pos];
                maps[m][pos + l..pos + h].copy_from_slice(&source[m][l..h]);
                if decode(maps, pos) == altered[&pos] {
                    altered.remove(&pos);
                }
            }
        }
    }
    for (&pos, &old) in &altered {
        let result = decode(maps, pos);
        if result != old {
            changed += 1;
        }
    }
    for (&pos, old) in &altered {
        let new = decode(maps, pos);
        let block = (pos - offset) / 16;
        let bx = block % (side / 4) * 4;
        let by = block / (side / 4) * 4;
        for k in 0..16 {
            let x = bx + k % 4;
            let y = by + k / 4;
            for (u, v) in [
                (x + 1, y),
                (x, y + 1),
                (x.wrapping_sub(1), y),
                (x, y.wrapping_sub(1)),
            ] {
                if u >= side || v >= side {
                    continue;
                }
                let p = index(level, u, v);
                if (u < x || v < y) && altered.contains_key(&p) {
                    continue;
                }
                let next = decode(maps, p);
                let j = v % 4 * 4 + u % 4;
                let prev = altered.get(&p).unwrap_or(&next);
                let a = delta(old[k], prev[j]);
                let b = delta(new[k], next[j]);
                if !altered.contains_key(&p) {
                    for c in 0..4 {
                        border[0][c] += f64::from(a[c]);
                        border[1][c] += f64::from(b[c]);
                    }
                    border_pairs += 1;
                }
            }
        }
    }
    ensure!(
        border_pairs == 0 || (0..4).all(|c| border[1][c] <= border[0][c] + 1e-7),
        "exterior gradient rose"
    );
    Ok(changed)
}
fn delta(p: Pixel, q: Pixel) -> [f32; 4] {
    let sq = |a: u8, b: u8| (a as f32 - b as f32).powi(2);
    [
        (0..3).map(|i| sq(p[0][i], q[0][i])).sum::<f32>() / 3.,
        (sq(p[1][0], q[1][0]) + sq(p[1][1], q[1][1])) / 2.,
        sq(p[2][0], q[2][0]),
        sq(p[0][3], q[0][3]),
    ]
}

// Require the actual face island, not a supplied atlas assumption. Rasterize
// the touched window at native texel centres and check non-face atlas roles.
fn chart(data: &[u8], origin: [usize; 2], marks: &[Mark]) -> Result<()> {
    ensure!(
        data.len() >= 16 && data.starts_with(b"EOH2"),
        "requires registered EOH2 head"
    );
    let u32at = |i: usize| u32::from_le_bytes(data[i..i + 4].try_into().unwrap()) as usize;
    let n = u32at(4);
    let ni = u32at(8);
    let nd = u32at(12);
    ensure!(
        (3..=1_000_000).contains(&n)
            && ni > 0
            && ni <= 6_000_000
            && ni % 3 == 0
            && nd <= n * 8
            && data.len() == 16 + n * 52 + ni * 4 + nd * 32,
        "invalid head payload"
    );
    let f = |i: usize| f32::from_le_bytes(data[i..i + 4].try_into().unwrap()) as f64;
    let mut mask = vec![0u8; SIDE * SIDE];
    let cross = |a: [f64; 2], b: [f64; 2], p: [f64; 2]| {
        (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0])
    };
    for i in (16 + n * 52..16 + n * 52 + ni * 4).step_by(12) {
        let ids = [u32at(i), u32at(i + 4), u32at(i + 8)];
        ensure!(ids.iter().all(|&x| x < n), "bad head index");
        let tri = ids.map(|v| 16 + 52 * v);
        // These transparent ocular draws are removed from the ordinary
        // atlas by take_eye_overlay. Their UVs address the optical pages.
        if tri
            .iter()
            .all(|&j| data[j + 51] == 0x75 && matches!(data[j + 48], 153 | 155))
        {
            continue;
        }
        let skin = tri
            .iter()
            .all(|&j| data[j + 51] == 17 && data[j + 48] == 158);
        let uv = tri.map(|j| [f(j + 24), f(j + 28)]);
        if !skin {
            ensure!(
                tri.iter()
                    .all(|&j| matches!(data[j + 51], 0x54 | 0x55 | 0x58 | 0x87)),
                "unknown or mixed face material"
            );
        }
        for (j, p) in tri.into_iter().zip(uv) {
            ensure!(
                p.iter().all(|&v| (0.0..=1.0).contains(&v)),
                "out-of-range UV"
            );
            let a = [f(j + 32) * 256., f(j + 36) * 256.];
            if skin {
                ensure!(
                    (a[0] - 2.5 - p[0] * 123.).abs() <= 0.006
                        && (a[1] - 2.5 - p[1] * 187.).abs() <= 0.006,
                    "unregistered skin chart"
                );
            } else {
                ensure!(a[0] >= 129. || a[1] >= 193., "non-skin role on face island");
            }
        }
        // Non-face roles address their own material pages in HD. The
        // crowd coordinates above prove they cannot sample this island.
        if !skin {
            continue;
        }
        let uv = uv.map(|p| {
            [
                p[0] * SIZE as f64 - origin[0] as f64,
                p[1] * SIZE as f64 - origin[1] as f64,
            ]
        });
        let start = |k: usize| {
            uv.iter()
                .map(|p| p[k])
                .fold(f64::INFINITY, f64::min)
                .floor()
                .max(0.) as usize
        };
        let end = |k: usize| {
            uv.iter()
                .map(|p| p[k])
                .fold(f64::NEG_INFINITY, f64::max)
                .ceil()
                .min(SIDE as f64) as usize
        };
        let [a, b, c] = uv;
        let area = cross(a, b, c);
        ensure!(area.abs() > 1e-9, "degenerate UV triangle");
        for y in start(1)..end(1) {
            for x in start(0)..end(0) {
                let p = [x as f64 + 0.5, y as f64 + 0.5];
                if [cross(a, b, p), cross(b, c, p), cross(c, a, p)]
                    .into_iter()
                    .all(|d| d / area >= -1e-8)
                {
                    mask[y * SIDE + x] = 1;
                }
            }
        }
    }
    for &([cx, cy], [dx, dy], _, outer) in marks {
        let d = outer as usize + RADIUS + 4;
        for y in cy - d..=cy + d {
            for x in cx - d..=cx + d {
                if distance([x, y], [cx, cy]) > d as f64 {
                    continue;
                }
                let donor = [
                    x.checked_add_signed(dx).unwrap(),
                    y.checked_add_signed(dy).unwrap(),
                ];
                ensure!(
                    mask[at(origin, x, y)] == 1 && mask[at(origin, donor[0], donor[1])] == 1,
                    "not a continuous skin chart"
                );
            }
        }
    }
    Ok(())
}

// Area integrate the actual decoded pigment delta into the registered
// face island. The resident donor digest requires byte-identical XY and
// ORM.g, so this deliberately leaves the two atlas detail planes intact.
fn project(
    origin: [usize; 2],
    before: &[Pixel],
    after: &[Pixel],
    atlas: &mut [u8],
) -> Result<usize> {
    ensure!(atlas.len() == PLANE * 3, "bad atlas size");
    let mut sums = vec![[0f64; 3]; 128 * 192];
    for (i, (a, b)) in before.iter().zip(after).enumerate() {
        if a[0][..3] == b[0][..3] {
            continue;
        }
        let x = origin[0] + i % SIDE;
        let y = origin[1] + i / SIDE;
        let p = [
            2.5 + x as f64 * 123. / SIZE as f64,
            2.5 + y as f64 * 187. / SIZE as f64,
        ];
        let q = [p[0] + 123. / SIZE as f64, p[1] + 187. / SIZE as f64];
        for v in p[1].floor() as usize..q[1].ceil() as usize {
            for u in p[0].floor() as usize..q[0].ceil() as usize {
                ensure!(
                    u >= 2 && u < 126 && v >= 2 && v < 190,
                    "change reaches outside face island"
                );
                let w = (q[0].min(u as f64 + 1.) - p[0].max(u as f64))
                    * (q[1].min(v as f64 + 1.) - p[1].max(v as f64));
                for k in 0..3 {
                    sums[v * 128 + u][k] += w * f64::from(srgb(b[0][k]) - srgb(a[0][k]));
                }
            }
        }
    }
    let mut count = 0;
    for (i, d) in sums.into_iter().enumerate() {
        if d == [0.; 3] {
            continue;
        }
        let pos = 4 * (i / 128 * ATLAS + i % 128);
        ensure!(
            atlas[pos + 3] == 255
                && atlas[PLANE + pos + 2..PLANE + pos + 4] == [255, 255]
                && atlas[2 * PLANE + pos] == 255
                && atlas[2 * PLANE + pos + 2..2 * PLANE + pos + 4] == [0, 255],
            "unsupported atlas coverage"
        );
        let old: [u8; 3] = atlas[pos..pos + 3].try_into().unwrap();
        for k in 0..3 {
            atlas[pos + k] = rgb(srgb(old[k]) + d[k] as f32);
        }
        count += usize::from(atlas[pos..pos + 3] != old);
    }
    ensure!(count > 0, "no visible change in the registered atlas");
    Ok(count)
}

/// Only the checked local pass can issue this binding. The whole-face
/// transfer must verify both ends before accepting an intermediate map.
pub struct LocalSkin(Value);

impl LocalSkin {
    pub fn output<'a>(&'a self, name: &str, expected: &str) -> Result<&'a str> {
        ensure!(
            matches!(name, "head.bc3" | "crowd.rgba")
                && self.0["recipe"]["source"][name] == expected,
            "wrong local source for {name}"
        );
        self.0["maps_sha256"][name]
            .as_str()
            .context("missing local result")
    }

    pub fn record(self) -> Value {
        self.0
    }
}

#[cfg(test)]
#[test]
fn verified_skin_binds_source_and_output_separately() {
    let skin = LocalSkin(json!({
        "recipe":{"source":{"head.bc3":"input","body.bc3":"body","crowd.rgba":"atlas"}},
        "maps_sha256":{"head.bc3":"output","body.bc3":"other"}
    }));
    assert_eq!(skin.output("head.bc3", "input").unwrap(), "output");
    assert!(skin.output("head.bc3", "output").is_err());
    assert!(skin.output("body.bc3", "body").is_err());
    assert!(skin.output("crowd.rgba", "atlas").is_err());
}

/// Apply one private recipe against the original, verified parts. Changes
/// are staged in memory, so any error leaves the caller's parts untouched.
/// Bind the recipe to the verified input, before sculpting, body fitting,
/// expression sampling, and global changes to the source complexion.
pub fn transfer_local(original: &mut Original, recipe: &Value) -> Result<LocalSkin> {
    let mut parts = BTreeMap::new();
    for name in NAME
        .into_iter()
        .chain(["head.eom", "provenance.json", "crowd.rgba"])
    {
        parts.insert(name.to_owned(), original.part(name)?);
    }
    let report = apply(recipe, &mut parts)?;
    for name in NAME.into_iter().chain(["crowd.rgba"]) {
        let bytes = parts.remove(name).context("missing transferred chart")?;
        original.updated.insert(name.to_owned(), bytes);
    }
    Ok(LocalSkin(report))
}

fn apply(recipe: &Value, parts: &mut BTreeMap<String, Vec<u8>>) -> Result<Value> {
    let (origin, marks) = window(recipe)?;
    ensure!(recipe["version"] == 1, "unsupported recipe version");
    let sources = &recipe["source"];
    let read = |name: &str| -> Result<&Vec<u8>> {
        let bytes = parts
            .get(name)
            .with_context(|| format!("missing part {name}"))?;
        ensure!(
            sources[name] == sha(bytes),
            "incorrect source hash for {name}"
        );
        Ok(bytes)
    };
    let proof: Value = serde_json::from_slice(read("provenance.json")?)?;
    let portrait = &proof["inputs"]["portrait"];
    ensure!(
        portrait["crowd_maps"] == true
            && portrait["skin_bc3"]["marker"] == 158
            && portrait["reference"].is_string(),
        "requires a registered skin source"
    );
    let mesh = read("head.eom")?;
    ensure!(
        proof["parts"]["head.eom"]["sha256"] == sources["head.eom"],
        "unbound head"
    );
    chart(mesh, origin, &marks)?;
    let mut maps = [
        read(NAME[0])?.clone(),
        read(NAME[1])?.clone(),
        read(NAME[2])?.clone(),
    ];
    for bytes in &maps {
        ensure!(bytes.len() == (SIZE * SIZE * 4 - 16) / 3, "incomplete mips");
    }
    let mut atlas = read("crowd.rgba")?.clone();
    let old = sample(&maps, origin);
    let (mut a, mut b) = transfer(&old, origin, &marks)?;
    let mut n = SIDE;
    let mut changed = [0usize; 11];
    let mut atlas_count = 0;
    for level in 0..=10 {
        changed[level] = delta_mip(origin, &mut maps, level, &a, &b, n)?;
        if level == 0 {
            let new = sample(&maps, origin);
            atlas_count = project(origin, &old, &new, &mut atlas)?;
        }
        if n > 1 {
            a = down(&a, n);
            b = down(&b, n);
            n /= 2;
        } else {
            // This window occupies a quarter of the next texel. The source
            // contribution to the correction decreases by area at each mip.
            for k in 0..8 {
                b[0][k] = a[0][k] + (b[0][k] - a[0][k]) * 0.25;
            }
        }
    }
    let mut output = BTreeMap::new();
    for (name, bytes) in NAME.into_iter().zip(maps) {
        output.insert(name, sha(&bytes));
        parts.insert(name.to_owned(), bytes);
    }
    output.insert("crowd.rgba", sha(&atlas));
    parts.insert("crowd.rgba".to_owned(), atlas);
    Ok(json!({
        "method":"same-donor registered paired differences with original pore residual, triangular radius 8 and smooth 20-texel feather",
        "source_reference":portrait["reference"],
        "source_dna":proof["inputs"]["face"]["sha256"],
        "recipe":recipe,
        "maps_sha256":output,
        "changed_blocks_by_mip":changed,
        "atlas_pigment_texels":atlas_count,
        "atlas":"area-integrated decoded linear pigment delta on registered face island. XY and ORM retained for donor binding.",
        "specular":"head alpha carries specular including cavity. Contact, coverage and thickness are retained.",
        "provenance":"Derived complexion of the same donor, with original pore structure and local low-frequency changes."
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bounds_and_source_overlap_are_rejected() {
        let mut recipe =
            json!({"origin":[0,0],"marks":[{"target":[100,100],"donor":[260,100],"core":30}]});
        assert!(window(&recipe).is_ok());
        recipe["marks"][0]["donor"] = json!([101, 100]);
        assert!(window(&recipe).is_err());
        recipe["marks"][0]["donor"] = json!([512, 100]);
        assert!(window(&recipe).is_err());
        recipe["marks"][0]["donor"] = json!([260, 100]);
        recipe["origin"] = json!([1, 0]);
        assert!(window(&recipe).is_err());
    }

    #[test]
    fn malformed_or_unregistered_source_never_mutates_parts() {
        let recipe = json!({"version":1,"origin":[0,0],"marks":[{"target":[100,100],"donor":[260,100],"core":30}]});
        let mut parts = BTreeMap::from([("provenance.json".to_owned(), vec![0u8; 4])]);
        let before = parts.clone();
        assert!(apply(&recipe, &mut parts).is_err());
        assert_eq!(parts, before);
    }

    #[test]
    fn recipient_microstructure_and_coverage_survive_a_flat_donor_shift() {
        let mut data =
            vec![[[110, 95, 83, 128], [128, 128, 0, 255], [140, 255, 0, 255]]; SIDE * SIDE];
        for (i, p) in data.iter_mut().enumerate() {
            p[1][0] += ((i % SIDE + i / SIDE) % 2) as u8;
            if i % SIDE > 200 {
                p[0][0] = 150;
            }
        }
        let mark = ([100, 100], [160, 0], 30., 50.);
        let (before, after) = transfer(&data, [0, 0], &[mark]).unwrap();
        let i = 100 * SIDE + 100;
        assert!(after[i][0] > before[i][0]);
        assert_eq!(
            after[i][4] - after[i + 1][4],
            before[i][4] - before[i + 1][4]
        );
        assert_eq!(before[i + 50], after[i + 50]);
        data[i + 160][2][1] = 254;
        assert!(transfer(&data, [0, 0], &[mark]).is_err());
    }
}
