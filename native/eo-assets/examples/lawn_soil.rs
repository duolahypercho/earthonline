//! Cook Poly Haven Park Dirt as one native-resolution BC7 color + height map.
//! Run from native/ after downloading the two source files in the manifest.
use anyhow::{Result, ensure};
use eo_assets::{bc, lawn_atlas::SET, park_models::decode_image_bytes};
use eo_data::tables::sha256_hex;
use serde_json::json;
use std::{fs, path::Path};

const SIDE: usize = 8192;

fn main() -> Result<()> {
    let dir = SET.root().expect("external/lawn-detail");
    let mut inputs = Vec::new();
    let mut read = |kind: &str, hash: &str| -> Result<Vec<u8>> {
        let file = format!("park_dirt_{kind}_8k.jpg");
        let raw = fs::read(dir.join(&file))?;
        ensure!(sha256_hex(&raw) == hash, "source mismatch: {file}");
        let src = decode_image_bytes(&raw)?;
        ensure!((src.width as usize, src.height as usize) == (SIDE, SIDE));
        inputs.push(json!({"file": file,"sha256":hash,"url":format!("https://dl.polyhaven.org/file/ph-assets/Textures/jpg/8k/park_dirt/{file}")}));
        Ok(src.rgba)
    };
    let mut rgba = read(
        "diff",
        "8561fd52ddcb454a18f7ca692d0796fb1fe70a55567400a6179872beec84f57e",
    )?;
    {
        let heights = read(
            "disp",
            "875af4133278196b5d59be4f2d59322505fcfee182319b6c2a0fab63057c6f0b",
        )?;
        for (pixel, h) in rgba.chunks_exact_mut(4).zip(heights.chunks_exact(4)) {
            pixel[3] = h[0];
        }
    }
    if std::env::args().any(|a| a == "--quixel") {
        return quixel::cook(&dir, rgba, inputs);
    }
    let out = mip_chain(rgba, SIDE, true);
    let file = "park-dirt-8192.bc7";
    let record = json!({
        "source":"https://polyhaven.com/a/park_dirt","author":"Christopher Melani / Poly Haven",
        "license":"CC0-1.0","license_url":"https://polyhaven.com/license",
        "inputs":inputs,"cook":"cargo run --release -p eo-assets --example lawn_soil",
        "layout":"BC7 sRGB diffuse, linear displacement in alpha. 3 m square. 8192 through 4.",
        "file":file,"bytes":out.len(),"sha256":sha256_hex(&out)
    });
    fs::write(dir.join(file), out)?;
    let manifest = Path::new("assets/lawn-soil.provenance.json");
    let generated = serde_json::to_string_pretty(&record)? + "\n";
    if std::env::args().any(|a| a == "--manifest") {
        fs::write(manifest, generated)?;
    } else {
        ensure!(
            fs::read_to_string(manifest)? == generated,
            "cooked soil differs from manifest"
        );
    }
    println!("{file} {}", record["sha256"]);
    Ok(())
}

#[path = "lawn_soil/quixel.rs"]
mod quixel;

fn mip_chain(mut rgba: Vec<u8>, side: usize, srgb: bool) -> Vec<u8> {
    // Filter RGB in linear light. Height is linear in the alpha channel.
    let linear: [f32; 256] = std::array::from_fn(|i| {
        let v = i as f32 / 255.;
        if v <= 0.04045 {
            v / 12.92
        } else {
            ((v + 0.055) / 1.055).powf(2.4)
        }
    });
    let mut out = Vec::with_capacity(side * side * 4 / 3);
    let mut size = side;
    while size >= 4 {
        out.extend(bc::bc7_rgba(&rgba, size as u32, size as u32));
        if size == 4 {
            break;
        }
        // The next mip always fits behind the read cursor.
        for y in 0..size / 2 {
            for x in 0..size / 2 {
                let a = 8 * (y * size + x);
                for c in 0..4 {
                    let sum = [a, a + 4, a + 4 * size, a + 4 * size + 4]
                        .map(|i| {
                            let v = rgba[i + c];
                            if !srgb || c == 3 {
                                v as f32 / 255.
                            } else {
                                linear[v as usize]
                            }
                        })
                        .into_iter()
                        .sum::<f32>()
                        * 0.25;
                    let v = if !srgb || c == 3 {
                        sum
                    } else if sum <= 0.0031308 {
                        sum * 12.92
                    } else {
                        1.055 * sum.powf(1. / 2.4) - 0.055
                    };
                    rgba[4 * (y * (size / 2) + x) + c] = (v * 255.).round() as u8;
                }
            }
        }
        size /= 2;
        rgba.truncate(size * size * 4);
    }
    out
}
