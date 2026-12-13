//! Rowan's colour map in the same texture array as the rest of the cast.
//! Four tiles with overlapping borders preserve detail without enlarging
//! every crowd atlas. The head uses bind-space coordinates in wardrobe.wgsl.
use crate::people::Atlas;
use anyhow::{Result, ensure};
use std::path::Path;

pub(crate) const INFO: &str =
    include_str!("../../../../public/assets/characters/rowan/skin.provenance.json");

pub(crate) fn verified(root: &Path) -> Result<Vec<u8>> {
    let manifest: serde_json::Value = serde_json::from_str(INFO)?;
    let data = std::fs::read(root.join("public/assets/characters/rowan/skin.png"))?;
    ensure!(
        manifest["sha256"] == eo_assets::glb::sha256_hex(&data),
        "Rowan skin SHA-256 mismatch"
    );
    Ok(data)
}

// Soften pigment variation before slicing so light bleeding across an atlas edge
// sees the adjoining cheek. The shader still handles the changing illumination.
// A binomial kernel in approximate linear light leaves the high-frequency
// blue component largely intact, with a broader red lobe beneath it.
fn diffuse_pigment(rgba: &mut [u8], width: usize) {
    let height = rgba.len() / (4 * width);
    let mut row_blur = vec![0f32; width * height];
    let sample = |p: usize, end: usize, step: usize, at: &dyn Fn(usize) -> f32| {
        (at(p.saturating_sub(2 * step))
            + 4. * at(p.saturating_sub(step))
            + 6. * at(p)
            + 4. * at((p + step).min(end - 1))
            + at((p + 2 * step).min(end - 1)))
            / 16.
    };
    for (channel, (step, mix)) in [(5, 0.50), (3, 0.32), (1, 0.18)].into_iter().enumerate() {
        for (y, row) in row_blur.chunks_exact_mut(width).enumerate() {
            for (x, dest) in row.iter_mut().enumerate() {
                *dest = sample(x, width, step, &|i| {
                    let c = rgba[4 * (y * width + i) + channel] as f32;
                    c * c
                });
            }
        }
        for (i, pixel) in rgba.chunks_exact_mut(4).enumerate() {
            let blurred = sample(i / width, height, step, &|y| {
                row_blur[y * width + i % width]
            });
            let c = pixel[channel] as f32;
            pixel[channel] = (c * c * (1. - mix) + blurred * mix).sqrt().round() as u8;
        }
    }
}

fn sample(u: f32, v: f32) -> f32 {
    let (ix, iy) = (u as u32, v as u32);
    let lattice = |x: u32, y: u32| {
        let bits = (x ^ y.wrapping_mul(0x9e37_79b9)).wrapping_mul(0x85eb_ca6b);
        let bits = (bits ^ (bits >> 16)).wrapping_mul(0xc2b2_ae35);
        (bits >> 16) as f32 / 32768. - 1.
    };
    let blend = |a: f32, b: f32, t: f32| a + (b - a) * t * t * (3. - 2. * t);
    let row = |j| blend(lattice(ix, j), lattice(ix + 1, j), u.fract());
    blend(row(iy), row(iy + 1), v.fract())
}

// Independent fields for the skin surface and the pigment. All positions and
// heights here are in millimetres in the rest pose. A pit has a smooth,
// compact rim so its slope is zero where it meets the surrounding skin.
fn relief(x: usize, y: usize) -> ([u8; 4], [u8; 4]) {
    let u = x as f32 * (188. / 1024.);
    let v = y as f32 * (220. / 1024.);
    let edge = u.min(188. - u).min(v.min(220. - v));
    let coverage = ((edge - 7.) / 12.).clamp(0., 1.);
    let dx = (u - 94.).abs();
    let region = |cx: f32, cy: f32, w: f32, h: f32| {
        (1. - ((dx - cx) / w).powi(2) - ((v - cy) / h).powi(2)).max(0.)
    };
    let cheek = region(34., 115., 31., 24.);
    let lid = region(33., 87., 23., 14.);
    let lip = (region(0., 157.5, 27.2, 10.) * 2.).min(1.);
    let oil = sample(39. + u / 5.4, 16. + v / 6.8);
    let gain = coverage * (0.66 + 0.32 * cheek - 0.41 * lid) * (1. - lip);
    let height = |a: f32, b: f32| {
        // Aperiodic depressions, independent of both capillary and oil fields.
        let n = sample(117. + a / 0.68, 281. + b / 0.76);
        let pit = (0.37 - n).max(0.);
        let grain = sample(352. + a / 1.88, 83. + b / 1.34);
        let fold = sample(577. + a / 0.68 + 0.33 * grain, 340. + b / 3.8);
        gain * (0.014 * grain - 0.034 * pit * pit) + lip * (0.043 * fold + 0.012 * n)
    };
    // Integrate over about one output texel. Positive tangent Y points up
    // the face, opposite the image rows. Encode the unit normal before mip filtering.
    let sx = (height(u - 0.19, v) - height(u + 0.19, v)) / 0.38;
    let sy = (height(u, v + 0.22) - height(u, v - 0.22)) / 0.44;
    let len = (1. + sx * sx + sy * sy).sqrt();
    let pack = |c: f32| ((c / len * 0.5 + 0.5) * 255.).round() as u8;
    let rough = 0.5 + coverage * (0.05 * oil - 0.021 * sample(u / 2.3, v / 2.7));
    (
        [pack(sx), pack(sy), pack(1.), 255],
        [255, (255. * rough).round() as u8, 0, 255],
    )
}

// Continue the soft colour variation across neutral areas around the lids
// and temples. Sample in the unsliced map so apron texels agree on all mips.
fn capillary_tint(x: usize, y: usize) -> [f32; 3] {
    // Millimetres in the 188 by 220 mm projection. Fade into the neutral
    // border so sampling a clamped texel cannot streak down the neck.
    let u = x as f32 * (188. / 1024.);
    let v = y as f32 * (220. / 1024.);
    let edge = u.min(188. - u).min(v.min(220. - v));
    let coverage = ((edge - 14.) / 18.).clamp(0., 1.);
    let tint = coverage * (sample(u / 7.8, v / 7.8) + 0.46 * sample(u / 2.1, v / 2.1));
    [2.4 * tint, 5.5 * tint, 4.9 * tint]
}

pub(crate) fn tiles(root: &Path, closeup: bool) -> Result<[Atlas; 4]> {
    let (w, h, mut rgba) = crate::packed_glb::decode_png_rgba(&verified(root)?)?;
    ensure!(
        (w, h) == (1024, 1024),
        "invalid Rowan complexion resolution"
    );
    if closeup {
        diffuse_pigment(&mut rgba, w as usize);
    }
    Ok(std::array::from_fn(|layer| {
        let mut maps = std::array::from_fn(|_| Vec::with_capacity(256 * 256 * 4));
        for j in 0..256 {
            for i in 0..256 {
                // A four texel apron on either side keeps the first three
                // mips continuous across the centre of the face.
                let coord = |tile: usize, k: usize| {
                    ((tile * 248 + k).saturating_sub(4) * 1024 / 496).min(1022)
                };
                let (x, y) = (coord(layer % 2, i), coord(layer / 2, j));
                let off = (y * 1024 + x) * 4;
                let tint = if closeup {
                    capillary_tint(x, y)
                } else {
                    [0.; 3]
                };
                for (k, delta) in tint.into_iter().enumerate() {
                    let sum: u32 = [0, 4, 4096, 4100]
                        .map(|d| u32::from(rgba[off + k + d]))
                        .into_iter()
                        .sum();
                    let albedo = ((sum + 2) / 4) as u8;
                    maps[0].push((albedo as f32 + delta).round() as u8);
                }
                maps[0].push(255);
                let (normal, orm) = if closeup {
                    relief(x, y)
                } else {
                    ([128, 128, 255, 255], [255, 166, 0, 255])
                };
                maps[1].extend(normal);
                maps[2].extend(orm);
            }
        }
        Atlas {
            res: 256,
            maps,
            ..Default::default()
        }
    }))
}

#[test]
fn rowan_complexion_is_verified_and_tile_borders_match() {
    for closeup in [false, true] {
        let tiles = tiles(
            &Path::new(env!("CARGO_MANIFEST_DIR")).join("../.."),
            closeup,
        )
        .unwrap();
        let normals = &tiles[0].maps[1];
        let orm = &tiles[0].maps[2];
        assert_eq!(
            normals.chunks_exact(4).any(|p| p[..2] != [128, 128]),
            closeup
        );
        assert_eq!(orm.chunks_exact(4).any(|p| p[1] != orm[1]), closeup);
        for map in 0..3 {
            for i in 0..256 {
                let a = (i * 256 + 248) * 4;
                let b = i * 256 * 4;
                for row in [0, 2] {
                    assert_eq!(
                        &tiles[row].maps[map][a..a + 32],
                        &tiles[row + 1].maps[map][b..b + 32]
                    );
                }
            }
            for col in 0..=1 {
                assert_eq!(
                    &tiles[col].maps[map][248 * 1024..],
                    &tiles[2 + col].maps[map][..8 * 1024]
                );
            }
        }
    }
}
#[test]
fn pigment_spread_preserves_flat_fields_opacity_and_channel_order() {
    let mut pixels = [111, 111, 111, 37].repeat(25 * 25);
    let original = pixels.clone();
    diffuse_pigment(&mut pixels, 25);
    assert_eq!(pixels, original);
    let mid = (12 * 25 + 12) * 4;
    pixels[mid..mid + 3].fill(255);
    diffuse_pigment(&mut pixels, 25);
    assert!(pixels[mid] < pixels[mid + 1] && pixels[mid + 1] < pixels[mid + 2]);
    assert!(pixels[mid + 20] > 111);
    assert_eq!(&pixels[mid + 21..mid + 24], &[111, 111, 37]);
}

#[test]
fn capillary_tint_fades_to_neutral_at_the_projection_border() {
    for k in 0..1024 {
        for (x, y) in [(0, k), (k, 0), (k, 1022), (1022, k)] {
            assert_eq!(capillary_tint(x, y), [0.; 3]);
        }
    }
    let mut spread = 0.0_f32;
    for x in 300..720 {
        let [r, g, b] = capillary_tint(x, 394);
        assert!(r.abs() <= g.abs() && b.abs() <= g.abs() && g.abs() < 8.1);
        spread = spread.max(g.abs());
    }
    assert!(spread > 2.);
}
