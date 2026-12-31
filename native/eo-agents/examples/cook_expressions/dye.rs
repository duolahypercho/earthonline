// SPDX-License-Identifier: Apache-2.0
//! Optional dye on the registered DefaultGarment. Work on the cooked
//! albedo only, retaining seams, texture relief, masks and the original UVs.
use crate::pack::sha;
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::BTreeMap;

#[derive(Clone, Copy, Deserialize, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Palette {
    Clay,
    Indigo,
    Oat,
}

// Shifts in RGB565 steps. Each panel has the same dye on its distant
// swatch. The shoe upper has its own tile, separate from the piping.
type Shift = [i16; 3];
impl Palette {
    fn shifts(self) -> [Shift; 3] {
        match self {
            Self::Clay => [[10, -7, -6], [-1, -3, 0], [3, -1, -4]],
            Self::Indigo => [[-2, -7, 4], [0, -4, -5], [0, 1, 2]],
            Self::Oat => [[13, 13, 1], [1, 2, -4], [-1, -5, -5]],
        }
    }
}

const BODY: &str = "body.bc3";
const CROWD: &str = "crowd.rgba";
const SIDE: usize = 2048;
const ATLAS: usize = 256;
const MIPS: [usize; 9] = [SIDE, 1024, 512, 256, 128, 64, 32, 16, 8];
const GARMENT: &str = "651211849cbf1ea2c8d9bcf522b9adfe1a61f2c2f10dea694d0fd86b47b42c89";
const CLOTH: &str = "fe85306fd3280ab53937fb228118ef5781e6f6c9e7c481597c4c27c7ca4ead3e";
const BLOCKS: &str = "098f45639696dc10106a58f602dead2921e23734be5a44de62f92f47539f8f28";
const SWATCHES: &str = "7b9a8b7f239dc9cfbe200796a172b0b4807fefa4985f3421337731de92261488";

// Check precisely the licensed material and the two regions being edited.
// A complexion transfer may already have changed skin on both pages.
fn check(inputs: &Value, body: &[u8], crowd: &[u8]) -> Result<()> {
    let fabric = &inputs["fabric"];
    ensure!(
        inputs["garment"]["items"]["shirt_and_shorts"]["sha256"] == GARMENT
            && fabric["outputs"][0]["path"] == "cloth_color.rgba"
            && fabric["outputs"][0]["sha256"] == CLOTH
            && fabric["dyes_srgb"] == json!({"shirt":[78,112,116],"short":[63,73,91]})
            && inputs["authored_rest"]["native_fit"]["dye"].is_null(),
        "unregistered or previously dyed garment"
    );
    ensure!(
        body.len() == (SIDE * SIDE - 4) * 4 / 3 && crowd.len() == 12 * ATLAS * ATLAS,
        "wrong garment atlas size"
    );
    let mut blocks = Vec::with_capacity(body.len() / 2);
    let mut offset = 0;
    for side in MIPS {
        let bytes = side * side;
        blocks.extend_from_slice(&body[offset + bytes / 2..offset + bytes]);
        offset += bytes;
    }
    ensure!(sha(&blocks) == BLOCKS, "unexpected cloth blocks");
    let mut swatches = Vec::with_capacity(ATLAS * ATLAS);
    for row in crowd.chunks_exact(4 * ATLAS).take(ATLAS / 2) {
        swatches.extend_from_slice(&row[2 * ATLAS..]);
    }
    ensure!(sha(&swatches) == SWATCHES, "unexpected wardrobe swatches");
    Ok(())
}

// BC3 always uses four colours. On textured blocks a shared offset keeps
// the endpoint span exactly. The source encoder also uses distant endpoints
// for flat blocks. The repeated selector then constrains only one colour.
fn channel(a: i16, b: i16, max: i16, shift: i16, selectors: u32) -> (i16, i16) {
    let (x, y) = (a + shift, b + shift);
    if (0..=max).contains(&x) && (0..=max).contains(&y) {
        return (x, y);
    }
    match selectors {
        0 => (x.clamp(0, max), y.clamp(0, max)),
        0xffff_ffff => {
            // All pixels select (a + 2b) / 3. Redistribute overflow
            // while retaining that weighted sum in endpoint units.
            let sum = (x + 2 * y).clamp(0, 3 * max);
            let y = y.clamp(((sum - max + 1) / 2).max(0), (sum / 2).min(max));
            (sum - 2 * y, y)
        }
        _ => {
            let offset = shift.clamp(-a.min(b), max - a.max(b));
            (a + offset, b + offset)
        }
    }
}

fn tint(block: &mut [u8], shift: Shift) {
    let a = u16::from_le_bytes([block[8], block[9]]);
    let b = u16::from_le_bytes([block[10], block[11]]);
    let selectors = u32::from_le_bytes(block[12..16].try_into().unwrap());
    let (mut left, mut right) = (0, 0);
    for (delta, max, bit) in [(shift[0], 31, 11), (shift[1], 63, 5), (shift[2], 31, 0)] {
        let x = ((a >> bit) & max) as i16;
        let y = ((b >> bit) & max) as i16;
        let (x, y) = channel(x, y, max as i16, delta, selectors);
        debug_assert!((0..=max as i16).contains(&x) && (0..=max as i16).contains(&y));
        left |= (x as u16) << bit;
        right |= (y as u16) << bit;
    }
    block[8..10].copy_from_slice(&left.to_le_bytes());
    block[10..12].copy_from_slice(&right.to_le_bytes());
}

fn cloth(body: &mut [u8], shifts: [Shift; 3]) {
    let mut offset = 0;
    // The lower half splits into two complete BC3 tiles through 8x8.
    // The last three levels share blocks with skin and oral materials.
    for side in MIPS {
        let bytes = side * side;
        for row in body[offset + bytes / 2..offset + bytes].chunks_exact_mut(side * 4) {
            let (shirt, shorts) = row.split_at_mut(side * 2);
            for (tile, shift) in [(shirt, shifts[0]), (shorts, shifts[1])] {
                for block in tile.chunks_exact_mut(16) {
                    tint(block, shift);
                }
            }
        }
        offset += bytes;
    }
}

fn distant(crowd: &mut [u8], shifts: [Shift; 3]) {
    let deltas = shifts.map(|shift| {
        std::array::from_fn::<_, 3, _>(|i| {
            let max = [31, 63, 31][i];
            (shift[i] * 255 + shift[i].signum() * (max / 2)) / max
        })
    });
    for (y, row) in crowd.chunks_exact_mut(4 * ATLAS).take(128).enumerate() {
        for (x, rgba) in row.chunks_exact_mut(4).enumerate().skip(128) {
            let delta = deltas[if y >= 64 { 2 } else { usize::from(x >= 192) }];
            for i in 0..3 {
                rgba[i] = (i16::from(rgba[i]) + delta[i]).clamp(0, 255) as u8;
            }
        }
    }
}

pub fn apply(
    palette: Palette,
    inputs: &Value,
    parts: &mut BTreeMap<String, Vec<u8>>,
) -> Result<Value> {
    let body = parts.get(BODY).context("missing garment page")?;
    let crowd = parts.get(CROWD).context("missing crowd atlas")?;
    check(inputs, body, crowd)?;
    let before = json!({BODY: sha(body), CROWD: sha(crowd)});
    let shifts = palette.shifts();
    cloth(parts.get_mut(BODY).unwrap(), shifts);
    distant(parts.get_mut(CROWD).unwrap(), shifts);
    Ok(json!({
        "algorithm": "EO DefaultGarment RGB565 dye v1",
        "palette": palette,
        "source": before,
        "source_cloth_sha256": CLOTH,
        "rgb565_steps": {"shirt": shifts[0], "short": shifts[1], "shoe_upper": shifts[2]},
        "outputs": {BODY: sha(&parts[BODY]), CROWD: sha(&parts[CROWD])},
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keep_contrast_and_original_selectors() {
        let mut block = [0x69; 16];
        block[10..12].copy_from_slice(&0x4a42_u16.to_le_bytes());
        let before = block;
        tint(&mut block, [2, 3, -1]);
        assert_eq!(block[..8], before[..8]);
        assert_eq!(block[12..], before[12..]);
        for i in [8, 10] {
            let value = u16::from_le_bytes([block[i], block[i + 1]]);
            let source = u16::from_le_bytes([before[i], before[i + 1]]);
            assert_eq!(value, source + (2 << 11) + (3 << 5) - 1);
        }
    }

    #[test]
    fn flat_selectors_remain_exact_at_endpoint_limits() {
        assert_eq!(channel(10, 0, 31, -2, 0), (8, 0));
        for (a, b, shift) in [(30, 0, 13), (0, 16, -5), (2, 31, 3)] {
            let (x, y) = channel(a, b, 31, shift, u32::MAX);
            assert!((0..=31).contains(&x) && (0..=31).contains(&y));
            assert_eq!(x + 2 * y, a + 2 * b + 3 * shift);
        }
    }

    #[test]
    fn only_complete_cloth_blocks_are_tinted() {
        let mut page = vec![0x69; (SIDE * SIDE - 4) * 4 / 3];
        cloth(&mut page, Palette::Clay.shifts());
        let mut offset = 0;
        for side in MIPS {
            let bytes = side * side;
            assert!(page[offset..offset + bytes / 2].iter().all(|&x| x == 0x69));
            for block in page[offset + bytes / 2..offset + bytes].chunks_exact(16) {
                assert_eq!(block[..8], [0x69; 8]);
                assert_ne!(block[8..12], [0x69; 4]);
                assert_eq!(block[12..], [0x69; 4]);
            }
            offset += bytes;
        }
        assert_eq!(page[offset..], [0x69; 16]);
    }

    #[test]
    fn crowd_keeps_piping_masks_and_all_unrelated_charts() {
        let mut atlas = vec![100; 12 * ATLAS * ATLAS];
        distant(&mut atlas, Palette::Clay.shifts());
        for (i, pixel) in atlas.chunks_exact(4).enumerate() {
            let (x, y) = (i % ATLAS, i / ATLAS);
            if y < 128 && x >= 128 {
                assert_ne!(pixel[..3], [100; 3]);
                assert_eq!(pixel[3], 100);
            } else {
                assert_eq!(pixel, [100; 4]);
            }
        }
    }

    #[test]
    fn reject_foreign_pages_before_transfer() {
        let mut maps = BTreeMap::from([
            (BODY.into(), vec![0; (SIDE * SIDE - 4) * 4 / 3]),
            (CROWD.into(), vec![0; 12 * ATLAS * ATLAS]),
        ]);
        let inputs = json!({
            "garment":{"items":{"shirt_and_shorts":{"sha256":GARMENT}}},
            "fabric":{"outputs":[{"path":"cloth_color.rgba","sha256":CLOTH}],
                      "dyes_srgb":{"shirt":[78,112,116],"short":[63,73,91]}}
        });
        assert!(apply(Palette::Oat, &inputs, &mut maps).is_err());
        assert!(maps.values().flatten().all(|&x| x == 0));
        assert!(serde_json::from_value::<Palette>(json!("invalid")).is_err());
    }
}
