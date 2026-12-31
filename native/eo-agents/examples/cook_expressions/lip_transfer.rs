// SPDX-License-Identifier: Apache-2.0
//! Source-bound upper and lower lip contrasts from the matched resident.
//! The private chart table contains no colour values or generated geometry.
use crate::pack::{Original, read, sha};
use anyhow::{Context, Result, ensure};
use serde_json::{Value, json};
use std::collections::BTreeSet;
use std::path::Path;

// The red accent mask followed by three tables of measured UV pairs.
// The table order is upper lip, lower lip, surrounding unpainted skin.
const SOURCE: &str = "311a012e4f7704c35bb0b6451c3a69c0e96906fdc88d1a9415cf90eca9539091";
const SIDE: usize = 1024;
const AREA: usize = SIDE * SIDE;
fn group<'a>(data: &mut &'a [u8], n: usize) -> Result<&'a [u8]> {
    let count =
        u32::from_le_bytes(data.get(..4).context("missing sample count")?.try_into()?) as usize;
    ensure!(count == n, "invalid sample count");
    let (a, b) = data[4..]
        .split_at_checked(n * 4)
        .context("truncated sample")?;
    *data = b;
    Ok(a)
}
fn uv(p: &[u8]) -> [usize; 2] {
    std::array::from_fn(|i| u16::from_le_bytes([p[2 * i], p[2 * i + 1]]) as usize)
}
fn point(block: &[u8], i: usize) -> [f32; 3] {
    let read = |i: usize| u16::from_le_bytes([block[i], block[i + 1]]) as usize;
    let a = read(8);
    let b = read(10);
    let j = (block[12 + i / 4] >> (2 * (i % 4))) & 3;
    let t = [0., 1., 1. / 3., 2. / 3.][usize::from(j)];
    [(11, 31), (5, 63), (0, 31)].map(|(sh, n)| {
        let x = ((a >> sh) & n) as f32;
        let y = ((b >> sh) & n) as f32;
        ((1. - t) * x + t * y) * 255. / n as f32
    })
}
fn sample(data: &[u8], side: usize, ids: &[u8]) -> [f32; 3] {
    let mut c: [Vec<f32>; 3] = Default::default();
    for v in ids.chunks_exact(4) {
        let [x, y] = uv(v).map(|p| p * side / 65536);
        let at = 16 * ((y / 4) * (side / 4) + x / 4);
        let px = point(&data[at..at + 16], (y % 4) * 4 + x % 4);
        for (channel, amount) in c.iter_mut().zip(px) {
            channel.push(amount);
        }
    }
    c.map(|mut d| {
        d.sort_by(f32::total_cmp);
        (d[(d.len() - 1) / 2] + d[d.len() / 2]) * 0.5
    })
}
fn contrast(data: &[u8], side: usize, controls: &[&[u8]; 3]) -> [[f32; 3]; 2] {
    let base = sample(data, side, controls[2]);
    [0, 1].map(|i| {
        let p = sample(data, side, controls[i]);
        std::array::from_fn(|j| p[j] - base[j])
    })
}
fn shift(block: &mut [u8], delta: [f32; 3]) -> bool {
    let before = [block[8], block[9], block[10], block[11]];
    let steps = std::array::from_fn(|k| (delta[k] * [31., 63., 31.][k] / 255.).round() as i16);
    crate::pigment::move_endpoints(block, steps);
    block[8..12] != before
}
fn stamp(mask: &[u8], delta: [[f32; 3]; 2]) -> Vec<[f32; 3]> {
    let mut colors = vec![[0.; 3]; AREA];
    for (idx, &w) in mask.iter().enumerate() {
        let y = idx / SIDE;
        let t = ((f32::from(w) - 160.) / 56.).clamp(0., 1.);
        let weight = t * t * (3. - 2. * t);
        if weight == 0. {
            continue;
        }
        // Use the registered upper lip contact coordinate and the separate lower
        // surface in the same chart. Keep the inner facing folds untouched.
        let half = if y < 589 { 0 } else { 1 };
        colors[idx] = delta[half].map(|d| d * weight);
    }
    colors
}

fn limit(shifts: &mut [[f32; 3]], side: usize) {
    // A color transition may not add more than one native endpoint step
    // across any two adjacent blocks. Relax only toward zero.
    let step = [255. / 31., 255. / 63., 255. / 31.];
    for p in shifts.iter_mut() {
        for k in 0..3 {
            p[k] = (p[k] / step[k]).round();
        }
    }
    // Leave a one-block guard. The registered swatch is internal,
    // including on the coarsest mip to which this filter applies.
    for x in 0..side {
        for i in [x, (side - 1) * side + x, x * side, (x + 1) * side - 1] {
            shifts[i] = [0.; 3];
        }
    }
    let mut changed = true;
    while changed {
        changed = false;
        for at in 0..shifts.len() {
            if shifts[at] == [0.; 3] {
                continue;
            }
            let mut d = shifts[at];
            for neighbor in [at - 1, at + 1, at - side, at + side] {
                for k in 0..3 {
                    let q = shifts[neighbor][k];
                    let limit = if q * d[k] < 0. { 0. } else { 1. + q.abs() };
                    d[k] = d[k].clamp(-limit, limit);
                }
            }
            if shifts[at] != d {
                changed = true;
                shifts[at] = d;
            }
        }
    }
    for p in shifts.iter_mut() {
        for k in 0..3 {
            p[k] *= step[k];
        }
    }
}
fn update(head: &mut [u8], mut shifts: Vec<[f32; 3]>) -> [usize; 11] {
    let mut n = SIDE;
    let mut counts = [0; 11];
    let mut offset = 0;
    for level in 0..=10 {
        if n >= 16 {
            limit(&mut shifts, n);
        }
        for (block, &d) in head[offset..offset + 16 * n * n]
            .chunks_exact_mut(16)
            .zip(&shifts)
        {
            if d != [0.; 3] && shift(block, d) {
                counts[level] += 1;
            }
        }
        if n == 1 {
            break;
        }
        offset += 16 * n * n;
        let mut smaller = vec![[0.; 3]; n * n / 4];
        for (i, o) in smaller.iter_mut().enumerate() {
            let b = 2 * (i / (n / 2)) * n + 2 * (i % (n / 2));
            *o = std::array::from_fn(|j| {
                (shifts[b][j] + shifts[b + 1][j] + shifts[b + n][j] + shifts[b + n + 1][j]) * 0.25
            });
        }
        n /= 2;
        shifts = smaller;
    }
    counts
}
fn atlas(head: &[u8], before: &[u8], atlas: &mut [u8]) -> usize {
    let mut accum = vec![[0.; 3]; 128 * 192];
    let lin = |color: f32| {
        let t = color / 255.;
        if t <= 0.04045 {
            t / 12.92
        } else {
            ((t + 0.055) / 1.055).powf(2.4)
        }
    };
    let enc = |t: f32| {
        let q = t.clamp(0., 1.);
        if q <= 0.0031308 {
            q * 12.92
        } else {
            1.055 * q.powf(1. / 2.4) - 0.055
        }
    };
    for (i, (a, b)) in before[..4096 * 4096]
        .chunks_exact(16)
        .zip(head[..4096 * 4096].chunks_exact(16))
        .enumerate()
    {
        if a == b {
            continue;
        }
        for j in 0..16 {
            let x = (i % 1024) * 4 + j % 4;
            let y = (i / 1024) * 4 + j / 4;
            let px = point(a, j);
            let py = point(b, j);
            let u = 2.5 + x as f32 * 123. / 4096.;
            let v = 2.5 + y as f32 * 187. / 4096.;
            let du = 123. / 4096.;
            let dv = 187. / 4096.;
            for iy in v.floor() as usize..(v + dv).ceil() as usize {
                for ix in u.floor() as usize..(u + du).ceil() as usize {
                    let s = (u + du).min((ix + 1) as f32) - u.max(ix as f32);
                    let t = (v + dv).min((iy + 1) as f32) - v.max(iy as f32);
                    for k in 0..3 {
                        accum[iy * 128 + ix][k] += s * t * (lin(py[k]) - lin(px[k]));
                    }
                }
            }
        }
    }
    let mut changed = 0;
    for (i, shift) in accum.iter().enumerate() {
        if *shift == [0.; 3] {
            continue;
        }
        let at = 4 * ((i / 128) * 256 + i % 128);
        for k in 0..3 {
            let old = atlas[at + k];
            let new = (255. * enc(lin(old as f32) + shift[k])).round() as u8;
            changed += usize::from(old != new);
            atlas[at + k] = new;
        }
    }
    changed
}

#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Request {
    pub crowd: std::path::PathBuf,
    pub registration: std::path::PathBuf,
}
fn membership(bytes: &[u8], groups: &[&[u8]; 3]) -> Result<()> {
    ensure!(
        matches!(bytes.get(..4), Some(b"EOH1" | b"EOH2")),
        "unregistered head"
    );
    let n =
        u32::from_le_bytes(bytes.get(4..8).context("missing head length")?.try_into()?) as usize;
    let rows = bytes
        .get(16..16 + 52 * n)
        .context("incomplete head chart")?;
    let mut positions = BTreeSet::new();
    for row in rows.chunks_exact(52).filter(|v| v[51] == 0x11) {
        let coords = [24, 28].map(|j| f32::from_le_bytes(row[j..j + 4].try_into().unwrap()));
        ensure!(
            coords.iter().all(|x| (0. ..=1.).contains(x)),
            "invalid lip chart"
        );
        positions.insert(coords.map(|x| (x * 65535.).round() as usize));
    }
    ensure!(
        groups
            .iter()
            .all(|ids| ids.chunks_exact(4).all(|v| positions.contains(&uv(v)))),
        "unmatched lip samples"
    );
    Ok(())
}

pub(super) fn apply(
    root: &Path,
    request: &Request,
    original: &mut Original,
    slot: usize,
) -> Result<Value> {
    let portrait = &original.proof["inputs"]["portrait"];
    ensure!(
        portrait["reference"] == "chr_0060"
            && portrait["skin_bc3"]["marker"] == 158
            && original.source
                == "9c4f1ded0eeb836e10d4735cab106a4be78117c408e0905de132a633d4d8d773"
            && matches!(
                original.target.as_str(),
                "7800638a75d0a96cd8c0cbaabea7f41a3b8f8736219e940c45b57f2eae0761d4"
                    | "7fa82ae0e60c357a3d67e35f9df802654dc3be8bedd77503c82d40ad80b14f57"
            ),
        "expected the registered smooth portrait"
    );
    let data = read(&root.join(&request.registration), 2 << 20)?;
    ensure!(sha(&data) == SOURCE, "unexpected lip chart");
    let (mask, mut table) = data.split_at_checked(AREA).context("truncated lip mask")?;
    let groups = [
        group(&mut table, 283)?,
        group(&mut table, 315)?,
        group(&mut table, 137)?,
    ];
    ensure!(table.is_empty(), "unexpected lip table data");
    membership(&original.head, &groups)?;
    let crowd = root.join(&request.crowd);
    let cast = crate::pigment::crowd_cast(&crowd, slot)?;
    let donor = &cast["actors"][slot - 1];
    ensure!(
        original.cast["actors"][0]["hero"]["melanin"] == donor["hero"]["melanin"],
        "inconsistent donor complexion"
    );
    let person = crowd.join(slot.to_string());
    let source = read(&person.join("head.bc3"), 2 << 20)?;
    let donor_mesh = read(&person.join("head.eom"), 16 << 20)?;
    ensure!(
        donor["sha256"]["head.bc3"] == sha(&source)
            && donor["sha256"]["head.eom"] == sha(&donor_mesh),
        "unregistered donor"
    );
    membership(&donor_mesh, &groups)?;
    drop(donor_mesh);
    let part = |name: &str| -> Result<Vec<u8>> {
        match original.updated.get(name) {
            Some(bytes) => Ok(bytes.clone()),
            None => original.part(name),
        }
    };
    let mut head = part("head.bc3")?;
    let mut ordinary = part("crowd.rgba")?;
    ensure!(
        source.len() == (1024 * 1024 - 4) * 4 / 3
            && head.len() == (4096 * 4096 - 4) * 4 / 3
            && ordinary.len() == 256 * 256 * 12,
        "invalid skin map extent"
    );
    let before = head.clone();
    let old = contrast(&head, 4096, &groups);
    let target = contrast(&source, 1024, &groups);
    let delta = std::array::from_fn(|i| std::array::from_fn(|j| target[i][j] - old[i][j]));
    let changes = update(&mut head, stamp(mask, delta));
    let post = contrast(&head, 4096, &groups);
    let input_atlas = sha(&ordinary);
    let count = atlas(&head, &before, &mut ordinary);
    ensure!(count > 0 && changes[0] > 0, "no eligible lip correction");
    let report = json!({
        "algorithm":"Measured resident upper and lower lip contrasts, matched face chart and original BC3 endpoint spans",
        "resident":slot,"donor":donor["sha256"]["head.bc3"],"donor_head":donor["sha256"]["head.eom"],
        "chart":SOURCE,"mask":"T_SkinAccentRegions_002 R",
        "chart_inputs":{
            "package":"e2bd427ee3efbed7ad83d10472e36c51b8ad9a684eb547cbefa92f3f86c72d55",
            "neutral_head":"9675862eca164b72a87249c7750cf3456ed464c5489ff78ce9e30cfcb61db9e3",
            "mask_r8":sha(mask),"tables":sha(&data[AREA..])
        },
        "crowd_cast_sha256":crate::pigment::CROWD,"input_atlas":input_atlas,
        "contrast_before":old,"contrast_donor":target,"contrast_after":post,
        "changed_blocks":changes,"atlas_channels_changed":count,
        "input_head":sha(&before),"output_head":sha(&head),"output_atlas":sha(&ordinary)
    });
    original.updated.insert("head.bc3".into(), head);
    original.updated.insert("crowd.rgba".into(), ordinary);
    Ok(report)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn correction_preserves_alpha_indices_and_endpoint_span() {
        let mut block = [
            171, 20, 74, 93, 130, 202, 41, 199, 0, 0, 0, 0, 228, 150, 193, 66,
        ];
        let packed = |r: u16, g: u16, b: u16| ((r << 11) | (g << 5) | b).to_le_bytes();
        block[8..10].copy_from_slice(&packed(25, 44, 17));
        block[10..12].copy_from_slice(&packed(18, 13, 9));
        let before = block;
        assert!(shift(&mut block, [255., -255., 16.45]));
        assert_eq!(block[..8], before[..8]);
        assert_eq!(block[12..], before[12..]);
        assert_eq!(block[8..10], packed(31, 31, 19));
        assert_eq!(block[10..12], packed(24, 0, 11));
        for j in 1..16 {
            for k in 0..3 {
                let span = |b: &[u8]| point(b, j)[k] - point(b, 0)[k];
                assert!((span(&block) - span(&before)).abs() < 0.00005);
            }
        }
        assert!(!shift(&mut block, [0.; 3]));
    }

    #[test]
    fn mask_transitions_are_bounded_in_native_endpoint_steps() {
        let mut data = vec![[110., -124., 10.]; 16 * 16];
        data[8 * 16 + 8] = [-50., 13., 0.];
        limit(&mut data, 16);
        for (i, &v) in data.iter().enumerate() {
            if [0, 15].contains(&(i % 16)) || [0, 15].contains(&(i / 16)) {
                assert_eq!(v, [0.; 3]);
                continue;
            }
            for j in [i - 1, i + 1, i - 16, i + 16] {
                for c in 0..3 {
                    assert!((v[c] - data[j][c]).abs() <= 255. / [31., 63., 31.][c] + 1e-5);
                }
            }
        }
        assert!(data[4 * 16 + 5][0] > 0.);
    }

    #[test]
    fn chart_table_and_corner_membership_are_checked() {
        for bytes in [&[][..], &[1, 0, 0, 0], &[3, 0, 0, 0, 42, 1, 2, 3]] {
            assert!(group(&mut &bytes[..], 1).is_err());
        }
        assert!(membership(b"EOH2", &[&[]; 3]).is_err());
        let mut data = &[1, 0, 0, 0, 0, 128, 0, 128][..];
        let sample = group(&mut data, 1).unwrap();
        assert!(data.is_empty());
        let mut head = [0; 68];
        head[..4].copy_from_slice(b"EOH2");
        head[4] = 1;
        head[40..44].copy_from_slice(&0.5_f32.to_le_bytes());
        head[44..48].copy_from_slice(&0.5_f32.to_le_bytes());
        head[67] = 0x11;
        membership(&head, &[sample; 3]).unwrap();
        head[67] = 0x14;
        assert!(membership(&head, &[sample; 3]).is_err());
    }
}
