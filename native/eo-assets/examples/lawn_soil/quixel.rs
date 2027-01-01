//! Cook licensed local scans into the same two bindings as --lawn-relief.
//! FFmpeg is used only to decode source EXRs. No network access at cook or play time.
use super::{SIDE, mip_chain};
use anyhow::{Result, ensure};
use eo_assets::park_models::decode_image_bytes;
use eo_data::tables::sha256_hex;
use serde_json::{Value, json};
use std::{fs, path::Path, process::Command};

struct Sources<'a> {
    dir: &'a Path,
    inputs: Vec<Value>,
}

impl Sources<'_> {
    fn read(&mut self, file: &str, listing: &str) -> Result<Vec<u8>> {
        let raw = fs::read(self.dir.join("quixel").join(file))?;
        self.inputs
            .push(json!({"file": file, "sha256":sha256_hex(&raw),
            "url":format!("https://www.fab.com/listings/{listing}")}));
        Ok(raw)
    }

    fn surface(&mut self, name: &str, listing: &str) -> Result<Vec<u8>> {
        let mut read = |channel: &str| -> Result<Vec<u8>> {
            let raw = self.read(&format!("{name}_8K_{channel}.jpg"), listing)?;
            let src = decode_image_bytes(&raw)?;
            ensure!((src.width as usize, src.height as usize) == (SIDE, SIDE));
            Ok(src.rgba)
        };
        let mut color = read("BaseColor")?;
        for (p, h) in color
            .chunks_exact_mut(4)
            .zip(read("Displacement")?.chunks_exact(4))
        {
            p[3] = h[0];
        }
        Ok(color)
    }

    // Decode linear half floats without a display conversion. Monochrome EXR maps
    // in these two packs contain only R. FFmpeg expands them into planar GBR.
    fn plant(&mut self, name: &str, listing: &str) -> Result<Plant> {
        let mut map = |kind: &str, planes: &[usize]| -> Result<Vec<Vec<u8>>> {
            let file = format!("{name}_Raw_4K_{kind}.exr");
            self.read(&file, listing)?;
            let decoded = Command::new("ffmpeg")
                .args(["-loglevel", "error", "-i"])
                .arg(self.dir.join("quixel").join(file))
                .args([
                    "-frames:v",
                    "1",
                    "-pix_fmt",
                    "gbrpf32le",
                    "-f",
                    "rawvideo",
                    "pipe:1",
                ])
                .output()?;
            ensure!(
                decoded.status.success() && decoded.stdout.len() == 3 * 4096 * 4096 * 4,
                "expected 4096-square EXR, {}",
                String::from_utf8_lossy(&decoded.stderr)
            );
            Ok(planes
                .iter()
                .map(|plane| {
                    decoded
                        .stdout
                        .chunks_exact(4096 * 4096 * 4)
                        .nth(*plane)
                        .unwrap()
                        .chunks_exact(4)
                        .map(|v| (255. * f32::from_le_bytes(v.try_into().unwrap())).round() as u8)
                        .collect()
                })
                .collect())
        };
        let [nx, ny] = map("Normal", &[2, 0])?.try_into().unwrap();
        Ok(Plant {
            mask: map("Opacity", &[2])?.remove(0),
            green: map("BaseColor", &[0])?.remove(0),
            rough: map("Roughness", &[2])?.remove(0),
            nx,
            ny,
        })
    }

    fn save(&mut self, name: &str, layout: &str, bytes: Vec<u8>) -> Result<()> {
        let file = format!("{name}.bc7");
        let record = json!({"author":"Quixel Megascans", "license":"Fab Standard License",
            "license_url":"https://www.fab.com/eula","inputs":self.inputs,
            "cook":"cargo run --release -p eo-assets --example lawn_soil -- --quixel",
            "layout":layout,"file":file,"bytes":bytes.len(),"sha256":sha256_hex(&bytes)});
        let path = format!("assets/{name}.provenance.json");
        let generated = serde_json::to_string_pretty(&record)? + "\n";
        if std::env::args().any(|a| a == "--manifest") {
            fs::write(path, generated)?;
        } else {
            ensure!(
                fs::read_to_string(path)? == generated,
                "{name} differs from manifest"
            );
        }
        fs::write(self.dir.join(&file), bytes)?;
        println!("{file} {}", record["sha256"]);
        self.inputs.clear();
        Ok(())
    }
}

struct Plant {
    mask: Vec<u8>,
    green: Vec<u8>,
    rough: Vec<u8>,
    nx: Vec<u8>,
    ny: Vec<u8>,
}

// Endpoints on the opacity sheets, in 1/5 texture coordinates. Follow the
// connected silhouette along each row so the curved grass does not repeat
// another blade, and rotate the normal's tangent basis with the crop.
impl Plant {
    fn strip(
        &self,
        dst: &mut [u8],
        x0: usize,
        y0: usize,
        width: usize,
        height: usize,
        base: [f32; 2],
        tip: [f32; 2],
    ) -> Result<()> {
        let (dx, dy) = (tip[0] - base[0], tip[1] - base[1]);
        let len = dx.hypot(dy);
        let (u, v) = (-dy / len, dx / len);
        let mut center = 0;
        let mut sum = 0.;
        for row in 0..height {
            let t = (row as f32 - 4.) / (height - 9) as f32;
            let t = t.clamp(0., 1.);
            let px = (base[0] + dx * t) * 5.;
            let py = (base[1] + dy * t) * 5.;
            let at = |i: i32| {
                let x = (px + u * i as f32).round().clamp(0., 4095.) as usize;
                let y = (py + v * i as f32).round().clamp(0., 4095.) as usize;
                y * 4096 + x
            };
            let inside = |i| self.mask[at(i)] > 128;
            let mid = (0..48)
                .flat_map(|r| [center - r, center + r])
                .find(|&i| inside(i))
                .ok_or_else(|| anyhow::anyhow!("lost opacity at {base:?} row {row}"))?;
            let mut a = mid;
            let mut b = mid;
            while mid - a < 270 && inside(a - 1) {
                a -= 1;
            }
            while b - mid < 270 && inside(b + 1) {
                b += 1;
            }
            center = (a + b) / 2;
            for x in 0..width {
                let f = ((x as f32 - 4.) / (width - 9) as f32).clamp(0.04, 0.96);
                let i = at(a + ((b - a) as f32 * f).round() as i32);
                let k = ((row + y0) * 1024 + x0 + x) * 4;
                let (nx, ny) = (self.nx[i] as f32 - 128., self.ny[i] as f32 - 128.);
                dst[k] = self.green[i];
                sum += dst[k] as f64;
                dst[k + 1] = self.rough[i];
                dst[k + 2] = (128. + u * nx + v * ny).round() as u8;
                dst[k + 3] = (128. - v * nx + u * ny).round() as u8;
            }
        }
        // Keep the live lawn's pigment and drying controls in charge of mean colour.
        let mean = (sum / (width * height) as f64) as f32;
        ensure!(mean > 1., "empty pigment");
        for row in y0..y0 + height {
            for x in x0..x0 + width {
                let k = (row * 1024 + x) * 4;
                dst[k] = (128. + (dst[k] as f32 - mean) * 78. / mean).clamp(65., 204.) as u8;
            }
        }
        Ok(())
    }
}

fn smooth(x: f32) -> f32 {
    let t = x.clamp(0., 1.);
    t * t * (3. - 2. * t)
}

pub(super) fn cook(dir: &Path, dirt: Vec<u8>, soil_sources: Vec<Value>) -> Result<()> {
    let mut src = Sources {
        dir,
        inputs: Vec::new(),
    };
    let mut leaves = vec![128; 1024 * 1024 * 4];
    {
        let grass = src.plant("Grass_Clumps_rbdoo", "d22b2fc3-9389-4d39-894c-5369a7e49ddf")?;
        for (i, (a, b)) in [
            ([421., 334.], [429., 151.]),
            ([177., 363.], [181., 127.]),
            ([233., 368.], [229., 109.]),
            ([299., 367.], [300., 132.]),
            ([368., 366.], [343., 170.]),
            ([479., 378.], [485., 166.]),
            ([645., 340.], [650., 89.]),
            ([689., 370.], [694., 181.]),
        ]
        .into_iter()
        .enumerate()
        {
            grass.strip(&mut leaves, i * 64, 0, 64, 1024, a, b)?;
        }
        let clover = src.plant(
            "Clover_Varieties_rbpof",
            "8747f1bc-1309-45f1-bf82-8d82338e9e61",
        )?;
        for (i, (a, b)) in [
            ([163., 100.], [199., 98.]),
            ([154., 96.], [122., 78.]),
            ([316., 240.], [310., 267.]),
            ([443., 240.], [438., 261.]),
            ([151., 458.], [183., 443.]),
            ([147., 469.], [121., 493.]),
            ([475., 544.], [484., 524.]),
            ([708., 568.], [730., 572.]),
        ]
        .into_iter()
        .enumerate()
        {
            clover.strip(
                &mut leaves,
                512 + (i % 2) * 256,
                (i / 2) * 256,
                256,
                256,
                a,
                b,
            )?;
        }
    }
    src.save("lawn-leaves-1024","4096-square EXRs. Eight blade strips and eight leaflets. Linear BC7 relative green, roughness, tangent XY. 1024 through 4.",mip_chain(leaves,1024,false))?;
    src.inputs.push(
        json!({"author":"Christopher Melani / Poly Haven","license":"CC0-1.0",
        "source":"https://polyhaven.com/a/park_dirt","inputs":soil_sources}),
    );
    let grass = src.surface(
        "Grass_Lawn_sfklehwa",
        "7c3a681a-2833-4d6e-a749-af3264f024cd",
    )?;
    let clover = src.surface("Clover_vlzlbjon", "85f9bb9b-e583-4e5c-9cfa-347b74ea73ca")?;
    // A 2 m periodic turf tile. Feather the 1.5 m clover and dirt insets
    // before the edge. Select clover by scan height to keep leaf outlines.
    let mut turf = grass;
    for (i, p) in turf.chunks_exact_mut(4).enumerate() {
        let (x, y) = (i % SIDE, i / SIDE);
        let (u, v) = (x as f32 / SIDE as f32 - 0.5, y as f32 / SIDE as f32 - 0.5);
        let edge = u.abs().max(v.abs());
        let cx = ((u / 0.75 + 0.5) * SIDE as f32).clamp(0., 8191.) as usize;
        let cy = ((v / 0.75 + 0.5) * SIDE as f32).clamp(0., 8191.) as usize;
        let c = &clover[(cy * SIDE + cx) * 4..][..4];
        let d = &dirt[((y * 2 + SIDE / 2) / 3 * SIDE + (x * 2 + SIDE / 2) / 3) * 4..][..4];
        let wave =
            (u * 33. + (v * 21.).sin() * 1.74).sin() + (v * 43. + (u * 15.).cos() * 2.4).sin();
        let leaf =
            smooth((0.375 - edge) * 19.) * smooth(wave * 0.99 + (c[3] as f32 - 128.) / 36. - 0.36);
        let earth =
            smooth((0.5 - edge) * 14.) * smooth(-wave * 0.85 + (125. - p[3] as f32) / 48. - 0.26);
        for j in 0..4 {
            let a = p[j] as f32;
            let b = a + (c[j] as f32 - a) * leaf;
            p[j] = (b + (d[j] as f32 - b) * earth).round() as u8;
        }
    }
    drop(dirt);
    drop(clover);
    src.save("lawn-turf-8192","2 m lawn, clover and exposed park dirt. BC7 sRGB base color with linear displacement. 8192 through 4.",mip_chain(turf,SIDE,true))
}
