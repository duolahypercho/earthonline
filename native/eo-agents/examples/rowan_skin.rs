//! Build the skinned face's diffuse map. The colour plate supplies complexion,
//! freckles, crease and follicle detail. Movable features have their own geometry
//! and must not be present a second time in the underlying surface.
use anyhow::{Result, ensure};
use eo_assets::glb::sha256_hex;
use glam::Vec3;
use std::{fs, path::Path};

fn fade(a: f32, b: f32, x: f32) -> f32 {
    let t = ((x - a) / (b - a)).clamp(0., 1.);
    t * t * (3. - 2. * t)
}

fn diffuse(plate: &[u8], x: f32, h: f32) -> Vec3 {
    let a = x.abs();
    // Registration at chin, lip closure, nose, pupil, brow and upper forehead.
    let mut py = 1284. - h * 5.79;
    for (start, change) in [(50., 0.17), (79., -0.21), (123., 1.63), (142., -1.35)] {
        py += (h - start).max(0.) * change;
    }
    let px = 601. + x * (5.43 + 0.4 * fade(70., 46., h));
    let sample = |dx: f32, dy: f32| {
        let i = 4
            * ((px + dx).round().clamp(0., 1198.) as usize
                + 1199 * (py + dy).round().clamp(0., 1311.) as usize);
        Vec3::new(plate[i] as f32, plate[i + 1] as f32, plate[i + 2] as f32)
    };
    let raw = sample(0., 0.);
    // Suppress broad directional falloff and retain short-range variance.
    let mut mean = Vec3::ZERO;
    for i in -2..=2 {
        for j in -2..=2 {
            mean += sample(7. * i as f32, 7. * j as f32);
        }
    }
    mean /= 25.;
    let base = Vec3::new(193., 137., 108.);
    let delta = raw - mean;
    let detail = delta.clamp(Vec3::splat(-80.), Vec3::splat(44.)) * 1.16;
    let cheek = fade(116., 94., h) * fade(60., 89., h) * fade(18., 44., a);
    let beard = fade(77., 55., h - 0.31 * a);
    let colour = (mean - base).clamp(Vec3::splat(-57.), Vec3::splat(39.)) * (0.54 + 0.22 * beard);
    // All masks are in millimetres. Keep the under-eye fold but clear the
    // fissure, brow hairs, alar opening, lip margins and hairline.
    let opening = |u: f32, v: f32| fade(1., 1.34, (u * u + v * v).sqrt());
    let eye = opening((a - 34.) / 18., (h - 123.) / 7.4);
    let brow = opening(
        (a - 34.) / 31.,
        (h - 141. + 0.009 * (a - 35.).powi(2)) / 12.,
    );
    let lip = opening(x / 27., (h - 49.) / 9.5);
    let nose = opening((a - 10.) / 9., (h - 79.) / 4.8);
    // Keep the entire transition inside the source jawline. Otherwise a
    // sliver of the plate background reads as a pale line on the cheek.
    let jawline = 38. + 22. * fade(0., 43., h) + 8. * fade(64., 101., h);
    let border = fade(0., 11., h)
        * fade(197., 178., h)
        * fade(jawline, jawline - 13., a)
        * fade(76., 58., a + 0.21 * (h - 120.).max(0.));
    let mask = eye * brow * lip * nose * border;
    base + mask * (detail + colour) + cheek * Vec3::new(5., -3., -3.) * border
}

fn main() -> Result<()> {
    let source = fs::read(std::env::args_os().nth(1).expect("Rowan source plate PNG"))?;
    let (w, h, rgba) = eo_agents::packed_glb::decode_png_rgba(&source)?;
    ensure!(
        (w, h) == (1199, 1312),
        "registration requires the original plate"
    );
    let mut rgb = Vec::with_capacity(1024 * 1024 * 3);
    for j in 0..1024 {
        for i in 0..1024 {
            let x = (i as f32 + 0.5) * 188. / 1024. - 94.;
            let y = 208. - (j as f32 + 0.5) * 220. / 1024.;
            rgb.extend(diffuse(&rgba, x, y).to_array().map(|c| c.round() as u8));
        }
    }
    let mut bytes = vec![];
    {
        let mut encoder = png::Encoder::new(&mut bytes, 1024, 1024);
        encoder.set_color(png::ColorType::Rgb);
        encoder.write_header()?.write_image_data(&rgb)?;
    }
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../public/assets/characters/rowan");
    fs::create_dir_all(&path)?;
    let info = serde_json::json!({
        "source":"Original fictional adult complexion generated with OpenAI image generation, registered and baked by native/eo-agents/examples/rowan_skin.rs",
        "source_sha256":sha256_hex(&source),
        "attribution":"Earth Online contributors",
        "license":"MIT",
        "width":1024,"height":1024,"format":"sRGB8",
        "url":"/assets/characters/rowan/skin.png",
        "bytes":bytes.len(),"sha256":sha256_hex(&bytes)
    });
    fs::write(path.join("skin.png"), bytes)?;
    fs::write(
        path.join("skin.provenance.json"),
        format!("{}\n", serde_json::to_string_pretty(&info)?),
    )?;
    Ok(())
}
