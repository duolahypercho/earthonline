// SPDX-License-Identifier: Apache-2.0
//! Optional complexion transfer for the registered regional portrait.
//! Measure the crowd's broad pigment change against its matching swatch.
//! Keep the portrait's own relief, specular, thickness and spatial detail.
use crate::pack::{read, sha};
use anyhow::{Context, Result, ensure};
use serde_json::{Value, json};
use std::{
    collections::{BTreeMap, BTreeSet},
    path::Path,
};

// The atlas layout and marker 158 channel meanings belong to these exact
// source maps. Refuse other layouts, including already transferred maps.
const SOURCE: [(&str, &str); 3] = [
    (
        "head.bc3",
        "7d4f173746935c52dc86431342310d1d28f6ab12ee5873cdeae466516150b1d3",
    ),
    (
        "body.bc3",
        "05c7430f0f108a5f1fd04e2f2e3c4b4b89cc846effca4ca4ca736317d2fc8e20",
    ),
    (
        "crowd.rgba",
        "0bd01134f11cffb1be43afd6be3dff97434719e9f5eb529e4f5d17da729b6254",
    ),
];
pub(super) const CROWD: &str = "3a11d801542bd5928f6336b6e201252ee72e7a05fe93122e05e263a56707b50b";
pub(super) const BASELINE: usize = 2;
const ATLAS: usize = 256;
const FACE: usize = 1024;
const LOW: usize = 128;
type Rgb = [u8; 3];
type Shift = [i16; 3];

fn chain_bytes(side: usize) -> usize {
    (side * side - 4) * 4 / 3
}

fn check(
    parts: &BTreeMap<String, Vec<u8>>,
    local: Option<&crate::feather::LocalSkin>,
) -> Result<BTreeMap<&'static str, String>> {
    let mut verified = BTreeMap::new();
    for (name, expected) in SOURCE {
        let bytes = parts.get(name).with_context(|| format!("missing {name}"))?;
        let input = match local {
            Some(skin) if name != "body.bc3" => skin.output(name, expected)?,
            _ => expected,
        };
        let actual = sha(bytes);
        ensure!(actual == input, "{name} is not the registered portrait source");
        verified.insert(name, actual);
    }
    Ok(verified)
}

struct Sample {
    uv: BTreeSet<[u16; 2]>,
    face: Vec<u8>,
    body: Rgb,
    melanin: u8,
    files: Value,
}

impl Sample {
    fn read(crowd: &Path, cast: &Value, slot: usize) -> Result<Self> {
        let entry = &cast["actors"][slot - 1];
        let hero = &entry["hero"];
        ensure!(
            hero["res"] == FACE && hero["body_res"] == 0,
            "wrong crowd chart"
        );
        let melanin = u8::try_from(hero["melanin"].as_u64().context("missing melanin")?)?;
        let dir = crowd.join(slot.to_string());
        let file = |name: &str, limit| -> Result<Vec<u8>> {
            let bytes = read(&dir.join(name), limit)?;
            ensure!(
                entry["sha256"][name] == sha(&bytes),
                "resident {slot} {name} digest"
            );
            Ok(bytes)
        };
        let provenance: Value = serde_json::from_slice(&file("provenance.json", 4 << 20)?)?;
        ensure!(
            provenance["parts"]["head.eom"]["sha256"] == entry["sha256"]["head.eom"],
            "resident {slot} head source mismatch"
        );
        let license = provenance["inputs"]["face"]["license_sha256"]
            .as_str()
            .context("missing crowd licence")?;
        ensure!(
            license.len() == 64 && license.bytes().all(|b| b.is_ascii_hexdigit()),
            "invalid crowd licence digest"
        );
        let path = crowd.join("licenses").join(format!("{license}.txt"));
        ensure!(
            sha(&read(&path, 4 << 20)?) == license,
            "crowd licence mismatch"
        );
        let atlas = file("crowd.rgba", 12 * ATLAS * ATLAS)?;
        ensure!(atlas.len() == 12 * ATLAS * ATLAS, "bad atlas length");
        let swatch = &atlas[192 * ATLAS * 4..][..4];
        ensure!(
            swatch[3] == 255 && swatch[..3].iter().all(|&x| x > 0),
            "invalid body swatch"
        );
        // The crowd body chart is flat. A multi-tone source needs its own
        // UV correspondence and must not be reduced to a single pixel.
        for row in atlas[192 * ATLAS * 4..][..64 * ATLAS * 4].chunks_exact(ATLAS * 4) {
            ensure!(
                row[..32 * 4].chunks_exact(4).all(|p| p == swatch),
                "nonuniform body chart"
            );
        }
        let head = file("head.eom", 16 << 20)?;
        ensure!(head.starts_with(b"EOH1"), "bad resident head");
        let n = u32::from_le_bytes(head[4..8].try_into()?) as usize;
        let verts = head
            .get(16..16 + n * 52)
            .context("short resident vertex table")?;
        let mut uv = BTreeSet::new();
        for v in verts.chunks_exact(52).filter(|v| v[51] == 0x11) {
            let xy = [24, 28].map(|i| f32::from_le_bytes(v[i..i + 4].try_into().unwrap()));
            ensure!(
                xy.iter().all(|x| (0.0..=1.0).contains(x)),
                "invalid face UV"
            );
            uv.insert(xy.map(|x| (x * 65535.0).round() as u16));
        }
        let bc = file("head.bc3", chain_bytes(FACE))?;
        ensure!(
            bc.len() == chain_bytes(FACE),
            "incomplete resident mip chain"
        );
        let start = (FACE * FACE - LOW * LOW) * 4 / 3;
        let mut face = vec![0; 4 * LOW * LOW];
        texpresso::Format::Bc3.decompress(&bc[start..start + LOW * LOW], LOW, LOW, &mut face);
        Ok(Self {
            uv,
            face,
            body: swatch[..3].try_into()?,
            melanin,
            files: json!({
                "head.eom": entry["sha256"]["head.eom"],
                "head.bc3": entry["sha256"]["head.bc3"],
                "crowd.rgba": entry["sha256"]["crowd.rgba"],
                "provenance.json": entry["sha256"]["provenance.json"],
                "license_sha256": license,
                "license_path": format!("../licenses/{license}.txt"),
            }),
        })
    }

    fn pixel(&self, uv: [u16; 2]) -> Rgb {
        let [x, y] = uv.map(|u| usize::from(u) * LOW / 65536);
        let i = 4 * (y * LOW + x);
        self.face[i..i + 3].try_into().unwrap()
    }
}

fn difference(base: &Sample, target: &Sample) -> Result<(Shift, Shift, usize)> {
    ensure!(
        base.melanin == 182 && base.body == [107, 68, 51],
        "wrong complexion baseline"
    );
    let body = std::array::from_fn(|i| i16::from(target.body[i]) - i16::from(base.body[i]));
    let mut deltas = [Vec::new(), Vec::new(), Vec::new()];
    // Use only corresponding face skin corners. The median at mip 3
    // rejects seams, lashes and outliers without copying spots or pores.
    for &uv in base.uv.intersection(&target.uv) {
        let a = base.pixel(uv);
        let b = target.pixel(uv);
        for i in 0..3 {
            deltas[i].push(i16::from(b[i]) - i16::from(a[i]));
        }
    }
    let count = deltas[0].len();
    ensure!(count >= 20_000, "insufficient matched face UVs ({count})");
    let face = deltas.map(|mut d| *d.select_nth_unstable(count / 2).1);
    // The two independently sampled charts should agree to one red/blue
    // RGB565 step. A mismatch is evidence against a matched complexion.
    ensure!(
        (0..3).all(|i| (face[i] - body[i]).abs() <= 8),
        "incompatible face {face:?} and body {body:?} complexion shifts"
    );
    Ok((face, body, count))
}

/// Translate both endpoints by the same representable shift. Constrain
/// the offset before adding it so neither endpoint clips. This preserves
/// the exact endpoint span, every selector and every alpha bit.
fn shift_block(block: &mut [u8], shift: Shift) -> bool {
    let steps = std::array::from_fn(|i| {
        let amount = shift[i];
        (amount * [31, 63, 31][i] + 127 * amount.signum()) / 255
    });
    move_endpoints(block, steps)
}

/// Translate the RGB565 endpoints together. This preserves the endpoint
/// span and every BC3 selector and alpha bit. Return whether gamut limited it.
pub(super) fn move_endpoints(block: &mut [u8], steps: Shift) -> bool {
    let mut a = u16::from_le_bytes([block[8], block[9]]);
    let mut b = u16::from_le_bytes([block[10], block[11]]);
    let mut limited = false;
    for (step, bits, at) in [(steps[0], 31, 11), (steps[1], 63, 5), (steps[2], 31, 0)] {
        let x = ((a >> at) & bits) as i16;
        let y = ((b >> at) & bits) as i16;
        let offset = step.clamp(-x.min(y), bits as i16 - x.max(y));
        limited |= step != offset;
        let mask = !(bits << at);
        a = (a & mask) | (((x + offset) as u16) << at);
        b = (b & mask) | (((y + offset) as u16) << at);
    }
    block[8..10].copy_from_slice(&a.to_le_bytes());
    block[10..12].copy_from_slice(&b.to_le_bytes());
    limited
}

fn translate(map: &mut [u8], mut side: usize, body: bool, delta: Shift) -> usize {
    let mut offset = 0;
    let mut limited = 0;
    // The body skin chart is the second row, first column of a 4x4 page.
    // At 8px and 4px it shares a BC block with other materials.
    while side >= if body { 16 } else { 4 } {
        let stride = side / 4;
        let tile = if body { stride / 4 } else { stride };
        let row = if body { tile } else { 0 };
        for y in row..row + tile {
            let start = offset + y * stride * 16;
            for block in map[start..start + tile * 16].chunks_exact_mut(16) {
                limited += usize::from(shift_block(block, delta));
            }
        }
        offset += side * side;
        side /= 2;
    }
    limited
}

fn translate_atlas(atlas: &mut [u8], face: Shift, body: Shift) {
    for (y, row) in atlas[..4 * ATLAS * ATLAS]
        .chunks_exact_mut(4 * ATLAS)
        .enumerate()
    {
        let (width, delta) = if y < 192 { (128, face) } else { (32, body) };
        for rgba in row[..width * 4].chunks_exact_mut(4) {
            for i in 0..3 {
                rgba[i] = (i16::from(rgba[i]) + delta[i]).clamp(0, 255) as u8;
            }
        }
    }
}

pub(super) fn crowd_cast(crowd: &Path, resident: usize) -> Result<Value> {
    ensure!(
        (1..=8).contains(&resident),
        "expected crowd slot 1 through 8"
    );
    let bytes = read(&crowd.join("cast.json"), 4 << 20)?;
    ensure!(sha(&bytes) == CROWD, "unexpected crowd manifest");
    Ok(serde_json::from_slice(&bytes)?)
}

// Linear reflectance is an authored swatch in the pinned manifest.
// It is independent of the haircut, iris and complexion.
pub fn hair_color(crowd: &Path, resident: usize) -> Result<Value> {
    let cast = crowd_cast(crowd, resident)?;
    let rgb: [f64; 3] =
        serde_json::from_value(cast["actors"][resident - 1]["hero"]["hair_rgb"].clone())?;
    ensure!(
        rgb.iter().all(|v| (0.0..=1.0).contains(v)),
        "invalid hair swatch"
    );
    Ok(json!({
        "algorithm": "Authored linear RGB hair swatch from the registered cast",
        "crowd_cast_sha256": CROWD,
        "resident": resident,
        "hair_rgb": rgb,
    }))
}

/// Transfer an existing crowd complexion, using one-based cast slots.
/// The caller registers returned provenance and updates the melanin byte.
pub fn apply(
    crowd: &Path,
    resident: usize,
    parts: &mut BTreeMap<String, Vec<u8>>,
    local: Option<&crate::feather::LocalSkin>,
) -> Result<Value> {
    let cast = crowd_cast(crowd, resident)?;
    let input = check(parts, local)?;
    let base = Sample::read(crowd, &cast, BASELINE)?;
    let target = Sample::read(crowd, &cast, resident)?;
    let (face, body, count) = difference(&base, &target)?;
    // All checks precede the first write. The pinned lengths and chart
    // layout make the following block updates infallible.
    let head = translate(parts.get_mut("head.bc3").unwrap(), 4096, false, face);
    let torso = translate(parts.get_mut("body.bc3").unwrap(), 2048, true, body);
    translate_atlas(parts.get_mut("crowd.rgba").unwrap(), face, body);
    let outputs = SOURCE.map(|(name, _)| (name, sha(&parts[name])));
    Ok(json!({
        "algorithm": "Matched crowd complexion offsets in sRGB8, original BC3 selectors and alpha",
        "crowd_cast_sha256": CROWD,
        "baseline": BASELINE,
        "resident": resident,
        "melanin": target.melanin,
        "baseline_source": base.files,
        "resident_source": target.files,
        "baseline_body_srgb8": base.body,
        "resident_body_srgb8": target.body,
        "matched_face_uvs": count,
        "face_mip": 3,
        "face_delta_srgb8": face,
        "body_delta_srgb8": body,
        "limited_blocks": {"head": head, "body": torso},
        "input_sha256": input,
        "output_sha256": BTreeMap::from(outputs),
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn endpoint_span_and_alpha_survive_even_at_gamut_limits() {
        let mut b = [0x53; 16];
        b[8..10].copy_from_slice(&0xfac3u16.to_le_bytes());
        b[10..12].copy_from_slice(&0x20b1u16.to_le_bytes());
        let before = b;
        assert!(shift_block(&mut b, [100, 50, -80]));
        assert_eq!(&b[..8], &before[..8]);
        assert_eq!(&b[12..], &before[12..]);
        let span = |block: &[u8]| {
            let a = u16::from_le_bytes([block[8], block[9]]);
            let b = u16::from_le_bytes([block[10], block[11]]);
            i32::from(a) - i32::from(b)
        };
        assert_eq!(span(&b), span(&before));
        assert_ne!(b, before);
    }

    #[test]
    fn body_mips_only_touch_the_skin_subchart() {
        let mut bytes = vec![0; chain_bytes(32)];
        assert_eq!(translate(&mut bytes, 32, true, [32; 3]), 0);
        let blocks = bytes
            .chunks_exact(16)
            .enumerate()
            .filter_map(|(i, block)| block.iter().any(|&b| b != 0).then_some(i))
            .collect::<Vec<_>>();
        assert_eq!(blocks, [16, 17, 24, 25, 68]);
    }

    #[test]
    fn atlas_has_exact_boundaries_and_preserves_other_maps() {
        let mut bytes = vec![0; ATLAS * ATLAS * 12];
        translate_atlas(&mut bytes, [31; 3], [17; 3]);
        let pixel = |x, y| &bytes[4 * (y * ATLAS + x)..][..4];
        assert_eq!(pixel(127, 191), [31, 31, 31, 0]);
        assert_eq!(pixel(128, 191), [0; 4]);
        assert_eq!(pixel(31, 255), [17, 17, 17, 0]);
        assert_eq!(pixel(32, 255), [0; 4]);
        assert!(bytes[ATLAS * ATLAS * 4..].iter().all(|&v| v == 0));
    }

    #[test]
    fn invalid_slot_or_source_cannot_modify_parts() {
        let mut parts = BTreeMap::from([("head.bc3".into(), vec![0; 16])]);
        let before = parts.clone();
        for slot in [0, 1, 9] {
            assert!(apply(Path::new(""), slot, &mut parts, None).is_err());
            assert_eq!(parts, before);
        }
    }

    #[test]
    fn hair_source_is_bounded_and_independent_of_body_and_texture_files() {
        for slot in [0, 9, usize::MAX] {
            assert!(hair_color(Path::new(""), slot).is_err());
        }
        let Some(path) = std::env::var_os("EO_METAHUMAN_CROWD") else {
            return;
        };
        let root = Path::new(&path);
        let mut palette = BTreeSet::new();
        for slot in 1..=8 {
            let report = hair_color(root, slot).unwrap();
            let cast = crowd_cast(root, slot).unwrap();
            let hero = &cast["actors"][slot - 1]["hero"];
            assert_eq!(report["hair_rgb"], hero["hair_rgb"]);
            assert_eq!(report["resident"], slot);
            assert_eq!(report["crowd_cast_sha256"], CROWD);
            palette.insert(report["hair_rgb"].to_string());
        }
        assert_eq!(palette.len(), 4);
    }

    #[test]
    fn reject_inconsistent_body_tone_before_transfer() {
        let mut base = Sample {
            uv: (0..20_000).map(|u| [u, u]).collect(),
            face: vec![0; LOW * LOW * 4],
            body: [107, 68, 51],
            melanin: 182,
            files: Value::Null,
        };
        assert_eq!(difference(&base, &base).unwrap(), ([0; 3], [0; 3], 20_000));
        let target = Sample {
            uv: base.uv.clone(),
            face: base.face.clone(),
            body: [207, 165, 138],
            melanin: 54,
            files: Value::Null,
        };
        assert!(difference(&base, &target).is_err());
        base.uv.clear();
        assert!(difference(&base, &target).is_err());
    }
}
