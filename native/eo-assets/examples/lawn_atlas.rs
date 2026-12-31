//! Build the optional lawn material from the four original generated plates.
//! Run from native/ with cargo run --release -p eo-assets --example lawn_atlas.
//! The 4K working field is downsampled once before BC7 encoding.
use std::fs;
const RES: usize = 4096;
fn byte(x: f32) -> u8 {
    (255. * x.clamp(0., 1.)).round() as u8
}
fn to_linear(x: f32) -> f32 {
    if x < 0.04045 {
        x / 12.92
    } else {
        ((x + 0.055) / 1.055).powf(2.4)
    }
}
fn hash(x: u32, y: u32) -> f32 {
    let mut a = x.wrapping_mul(0x6c8e9cf5) ^ y.wrapping_mul(0xb5297a4d);
    a = (a ^ (a >> 16)).wrapping_mul(0x7feb352d);
    a = (a ^ (a >> 15)).wrapping_mul(0x846ca68b);
    ((a ^ (a >> 16)) >> 8) as f32 / 16777216. - 0.5
}
fn smooth(a: f32) -> f32 {
    a * a * (3. - 2. * a)
}
fn mix(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}
fn cell(x: f32, y: f32) -> f32 {
    let i = x as u32;
    let j = y as u32;
    let u = smooth(x.fract());
    let v = smooth(y.fract());
    mix(
        mix(hash(i, j), hash(i + 1, j), u),
        mix(hash(i, j + 1), hash(i + 1, j + 1), u),
        v,
    )
}
// Offline only. Upsample generated pigments in linear light and build
// continuous directional cell and fibre detail at the final texel scale.
fn cook(slot: usize, key: &str, raw: &[u8], im: &mut [u8]) {
    let a = eo_assets::park_models::decode_image_bytes(raw).unwrap();
    let w = a.width as usize;
    let h = a.height as usize;
    assert_eq!((w, h), (1254, 1254));
    let src: Vec<[f32; 3]> = a
        .rgba
        .chunks_exact(4)
        .map(|p| std::array::from_fn(|j| to_linear(p[j] as f32 / 255.)))
        .collect();
    let px = RES * RES;
    let mut normal = vec![0u8; px * 3];
    let mut orm = vec![0u8; px * 3];
    let mut field = vec![0f32; px];
    let mut heights = vec![0f32; px];
    let mut mean = 0f64;
    let mut sq = 0f64;
    let thin = slot == 0 || slot == 3;
    for y in 0..RES {
        let sy = (y as f32 + 0.5) * ((h - 1) as f32 / RES as f32);
        for x in 0..RES {
            let k = y * RES + x;
            let sx = (x as f32 + 0.5) * ((w - 1) as f32 / RES as f32);
            let (i, j) = (sx as usize, sy as usize);
            let base = j * w + i;
            let mut rgb: [f32; 3] = std::array::from_fn(|c| {
                let a = mix(src[base][c], src[base + 1][c], sx.fract());
                let b = mix(src[base + w][c], src[base + w + 1][c], sx.fract());
                mix(a, b, sy.fract())
            });
            let u = x as f32;
            let v = y as f32;
            let warp = cell(17. + u / 42., v / 76.) * 1.8;
            let micro = cell(
                (u + 2. + warp) / if thin { 2.3 } else { 3.7 },
                v / if thin { 11.7 } else { 4.6 },
            );
            let fine = hash(x as u32, y as u32) * 0.22 + micro;
            let amount = if slot == 3 { 0.026 } else { 0.055 };
            for j in 0..3 {
                rgb[j] = (rgb[j] * (1. + amount * fine)).clamp(0.008, 0.85);
            }
            let l = rgb[0] * 0.2126 + rgb[1] * 0.7152 + rgb[2] * 0.0722;
            let value = (l + 0.035).ln();
            mean += value as f64;
            sq += (value * value) as f64;
            field[k] = value;
            heights[k] = fine;
        }
    }
    let avg = (mean / px as f64) as f32;
    let sd = (sq / px as f64 - (mean / px as f64).powi(2)).sqrt() as f32;
    println!("{key} source {w} x {h} luminance variation {sd:.4}");
    assert!(sd > 0.01 && sd < 0.8);
    let n = RES as i32;
    for y in 0..n {
        for x in 0..n {
            let i = y as usize * RES + x as usize;
            let at = |a: i32, b: i32| {
                field[b.clamp(0, n - 1) as usize * RES + a.clamp(0, n - 1) as usize]
            };
            let radius = if thin { 18 } else { 29 };
            let broad =
                (at(x - radius, y) + at(x + radius, y) + at(x, y - radius) + at(x, y + radius))
                    * 0.25;
            let level = (field[i] - avg) / sd;
            let detail = (field[i] - broad) / sd;
            heights[i] = (0.39 * level + 0.54 * detail).clamp(-1.7, 1.7) + 0.15 * heights[i];
        }
    }
    for y in 0..n {
        for x in 0..n {
            let j = y as usize * RES + x as usize;
            let at = |a: i32, b: i32| {
                heights[b.clamp(0, n - 1) as usize * RES + a.clamp(0, n - 1) as usize]
            };
            let scale = [0.108, 0.092, 0.114, 0.068][slot];
            let gx = scale * (at(x - 2, y) - at(x + 2, y)) + 0.04 * (at(x - 11, y) - at(x + 11, y));
            // Rows go from tip to base. The OpenGL positive V axis points up.
            let gy = scale * (at(x, y + 2) - at(x, y - 2)) + 0.04 * (at(x, y + 11) - at(x, y - 11));
            let r = (1. + gx * gx + gy * gy).sqrt().recip();
            let nz = [gx * r, gy * r, r];
            normal[j * 3..j * 3 + 3].copy_from_slice(&nz.map(|z| byte(0.5 + 0.5 * z)));
            let ao = (1. + heights[j].min(0.) * 0.039).clamp(0.9, 1.);
            let rough = ([0.54, 0.47, 0.545, 0.64][slot] - 0.043 * heights[j] + (1. - r) * 0.3)
                .clamp(0.34, 0.77);
            orm[j * 3..j * 3 + 3].copy_from_slice(&[byte(ao), byte(rough), 0]);
        }
    }
    // One close-range lookup. Normalize for the engine’s existing living pigmentation.
    // The packing is R=reflectance gain, G=roughness, BA=encoded slope XY.
    for y in 0..2048 {
        for x in 0..2048 {
            let s = (((x as f32 - 64.) / 1919.).clamp(0., 1.) * 4094.).round() as usize;
            let t = (((y as f32 - 64.) / 1919.).clamp(0., 1.) * 4094.).round() as usize;
            let source = (4094 - t) * RES + s;
            let dst = 4 * ((slot / 2 * 2048 + y) * RES + slot % 2 * 2048 + x);
            let mut channels = [0f32; 4];
            for k in [source, source + 1, source + RES, source + RES + 1] {
                let pigment = ((field[k] - avg) / sd).clamp(-2.5, 2.5);
                let contrast = [0.14, 0.118, 0.121, 0.112][slot];
                channels[0] += (0.5 + contrast * (0.72 * pigment + 0.46 * heights[k]))
                    * (orm[3 * k] as f32 / 255.);
                channels[1] += orm[3 * k + 1] as f32 / 255.;
                channels[2] += normal[3 * k] as f32 / 255.;
                channels[3] += normal[3 * k + 1] as f32 / 255.;
            }
            im[dst..dst + 4].copy_from_slice(&channels.map(|v| byte(v * 0.25)));
        }
    }
}
// Correct contrast only in the level we upload. Recursively sharpening
// previously adjusted levels would cause rings. The texture lookup is unchanged.
fn filtered_level(source: &[u8], n: usize) -> Vec<u8> {
    let mut out = source.to_vec();
    if n < 64 || n > 2048 {
        return out;
    }
    let h = n / 2;
    let fade = if n == 64 { 0.68 } else { 1.0 };
    for y in 0..n {
        for x in 0..n {
            let (ox, oy) = (x / h * h, y / h * h);
            let slot = (y / h) * 2 + (x / h);
            let strength = [1.48, 0.78, 0.89, 1.67][slot] * fade;
            let i = 4 * (y * n + x);
            let base = source[i] as f32;
            let low = |r: usize| {
                let a = x.saturating_sub(r).max(ox);
                let b = (x + r).min(ox + h - 1);
                let c = y.saturating_sub(r).max(oy);
                let d = (y + r).min(oy + h - 1);
                (source[4 * (y * n + a)] as f32
                    + source[4 * (y * n + b)] as f32
                    + source[4 * (c * n + x)] as f32
                    + source[4 * (d * n + x)] as f32)
                    * 0.25
            };
            let detail = base - (0.37 * low(1) + 0.38 * low(2) + 0.25 * low(3));
            let delta = (strength * detail).clamp(-42., 42.);
            out[i] = (base + delta).clamp(12., 240.).round() as u8;
        }
    }
    out
}
fn main() -> anyhow::Result<()> {
    use eo_assets::lawn_atlas::{FILE, PLATES, SET};
    use eo_data::tables::sha256_hex;
    let root = SET
        .root()
        .ok_or_else(|| anyhow::anyhow!("missing external asset root"))?;
    let mut im = vec![0u8; 4 * RES * RES];
    let mut inputs = vec![];
    for (slot, (key, species)) in PLATES.iter().enumerate() {
        let file = format!("{key}.png");
        let raw = fs::read(root.join(&file))?;
        cook(slot, key, &raw, &mut im);
        inputs.push(serde_json::json!({"file":file,"species":species,"sha256":sha256_hex(&raw)}));
    }
    let mut out = Vec::new();
    let mut size = RES;
    loop {
        if size < RES {
            let filtered = filtered_level(&im, size);
            let blocks = eo_assets::bc::bc7_rgba(&filtered, size as u32, size as u32);
            assert_eq!(blocks.len(), size * size);
            out.extend_from_slice(&blocks);
        }
        if size == 4 {
            break;
        }
        let mut next = vec![0u8; size * size];
        for y in 0..size / 2 {
            for x in 0..size / 2 {
                let a = 8 * (y * size + x);
                for c in 0..4 {
                    let sum = [a, a + 4, a + size * 4, a + size * 4 + 4]
                        .iter()
                        .map(|i| im[i + c] as u16)
                        .sum::<u16>();
                    next[4 * (y * (size / 2) + x) + c] = ((sum + 2) / 4) as u8;
                }
            }
        }
        im = next;
        size /= 2;
    }
    let record = serde_json::json!({
    "source":"OpenAI ImageGen, four AI-generated 1254 x 1254 plant surface plates. No third-party photographs or scans.",
    "rights":"Owner-provided local pack under OpenAI terms of use (https://openai.com/policies/terms-of-use/). Source and cooked binaries excluded from Git.",
    "cook":"cargo run --release -p eo-assets --example lawn_atlas",
    "plates":inputs,"file":FILE,"sha256":sha256_hex(&out),"bytes":out.len(),
    "format":"BC7 UNORM 2048 to 4, row-major quadrants. R relative reflectance, G roughness, BA OpenGL normal XY."
    });
    let manifest = serde_json::to_string_pretty(&record)? + "\n";
    fs::write(root.join(FILE), out)?;
    fs::write(root.join("lawn-detail.provenance.json"), &manifest)?;
    if std::env::args().any(|arg| arg == "--manifest") {
        fs::write("assets/lawn-detail.provenance.json", manifest)?;
    } else {
        eo_assets::lawn_atlas::load(&root)?;
    }
    Ok(())
}
