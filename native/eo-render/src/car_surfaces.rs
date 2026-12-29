//! (`--car-surfaces`) The surface library on the GPU (eo-agents
//! `automotive/surfaces.rs`): every layer in one 1024 x 1024 array with mips, BC7
//! where the device has it (about 22 MB for 16 layers, else 90 MB), made once and
//! only when at least one of its pictures is there. A layer whose picture is
//! missing or wrong is flat and said so. Without the switch, or with no set, one
//! flat texel is bound and the shader's code is left out.

use eo_agents::automotive::surfaces::{self, Layer};
use sha2::{Digest, Sha256};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, Ordering};

/// A picture's side.
pub const SIZE: usize = 1024;
/// Flat: no slope, no groove, the finish's own roughness.
const FLAT: [u8; 4] = [128, 128, 255, 128];

static ON: AtomicBool = AtomicBool::new(false);

pub fn set_car_surfaces(on: bool) {
    ON.store(on, Ordering::Relaxed);
}

#[cfg(test)]
thread_local! {
    /// (tests) `--car-surfaces` on this thread alone, with or without the pictures.
    static SCOPED: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// (tests) `body` with the switch as given.
#[cfg(test)]
pub(crate) fn with_car_surfaces<R>(on: bool, body: impl FnOnce() -> R) -> R {
    struct Restore(Option<bool>);
    impl Drop for Restore {
        fn drop(&mut self) {
            SCOPED.set(self.0);
        }
    }
    let _restore = Restore(SCOPED.replace(Some(on)));
    body()
}

/// Whether the shader's surfaces are compiled in: the switch (or the lab's toggle
/// `car_surfaces`) and the set on disk.
pub fn car_surfaces() -> bool {
    #[cfg(test)]
    if let Some(on) = SCOPED.get() {
        return on;
    }
    static THERE: OnceLock<bool> = OnceLock::new();
    crate::lab::toggle_bool("car_surfaces", ON.load(Ordering::Relaxed))
        && *THERE.get_or_init(|| repo().is_some_and(|r| surfaces::layers().iter().any(|l| picture(&r, l).is_file())))
}

fn repo() -> Option<PathBuf> {
    eo_data::DataPaths::discover().ok().map(|p| p.repo_root)
}

/// The index's `file`: a path from the checkout, or a name in the library's folder.
fn picture(repo: &Path, l: &Layer) -> PathBuf {
    if l.file.contains('/') { repo.join(&l.file) } else { repo.join("external/vehicle-surfaces").join(&l.file) }
}

fn read(path: &Path, l: &Layer) -> anyhow::Result<Vec<u8>> {
    let png = std::fs::read(path)?;
    let digest: String = Sha256::digest(&png).iter().map(|b| format!("{b:02x}")).collect();
    anyhow::ensure!(l.sha256.is_empty() || l.sha256.eq_ignore_ascii_case(&digest), "its SHA-256 is {digest}, not the index's");
    let (w, h, rgba) = eo_agents::packed_glb::decode_png_rgba(&png)?;
    anyhow::ensure!((w as usize, h as usize) == (SIZE, SIZE) && rgba.len() == SIZE * SIZE * 4, "{w} x {h}, not {SIZE} x {SIZE} RGBA");
    Ok(rgba)
}

/// The layers' pictures in the index's order, flat where one cannot be had (and
/// said why), and how many were read. `None` when none was.
pub fn load(repo: &Path, layers: &[Layer]) -> Option<(Vec<Vec<u8>>, usize)> {
    let mut read_count = 0;
    let pictures: Vec<Vec<u8>> = layers
        .iter()
        .map(|l| match read(&picture(repo, l), l) {
            Ok(rgba) => {
                read_count += 1;
                rgba
            }
            Err(e) => {
                eprintln!("car surfaces: {} ({}): {e:#}; flat", l.name, l.file);
                FLAT.repeat(SIZE * SIZE)
            }
        })
        .collect();
    (read_count > 0).then_some((pictures, read_count))
}

/// One level of 2 x 2 means (every channel is linear).
fn half(rgba: &[u8], side: usize) -> Vec<u8> {
    let h = side / 2;
    let mut out = vec![0u8; h * h * 4];
    for y in 0..h {
        for x in 0..h {
            for c in 0..4 {
                let at = |dx: usize, dy: usize| u32::from(rgba[((2 * y + dy) * side + 2 * x + dx) * 4 + c]);
                out[(y * h + x) * 4 + c] = ((at(0, 0) + at(1, 0) + at(0, 1) + at(1, 1) + 2) / 4) as u8;
            }
        }
    }
    out
}

/// (`--car-surfaces`) Each layer's tiles a metre, as the shader reads them; nothing without the switch.
pub fn wgsl() -> String {
    if !car_surfaces() {
        return String::new();
    }
    let cases: String = surfaces::layers()
        .iter()
        .enumerate()
        .map(|(i, l)| format!("        case {}u: {{ return {:.4}; }}\n", i + 1, 1000.0 / l.tile_mm))
        .collect();
    // (tone, gain): the gain undoes the mean darkening of a tile whose height is its colour
    let tones: String = surfaces::layers()
        .iter()
        .enumerate()
        .map(|(i, l)| format!("        case {}u: {{ return vec2f({:.4}, {:.4}); }}\n", i + 1, l.tone, 1.0 / (1.0 - l.tone * (1.0 - l.mean_b))))
        .collect();
    let reliefs: String = surfaces::layers()
        .iter()
        .enumerate()
        .map(|(i, l)| format!("        case {}u: {{ return vec4f({:.4}, {:.4}, {:.4}, {:.4}); }}\n", i + 1, l.relief, l.crease, l.darkest, l.dark_rough))
        .collect();
    // (`--muni-lrv4`) the light rail car's materials by their row of `AG_RAIL_LOOKS`
    let rail: String = eo_agents::rail::lrv4::SURFACES
        .iter()
        .filter_map(|(part, surface)| {
            let row = eo_agents::rail::lrv4::LOOKS.iter().position(|n| n == part)?;
            Some(format!("        case {row}u: {{ return {}u; }}\n", surfaces::layer_of(surface)))
        })
        .collect();
    format!("\nfn ag_sf_relief(layer: u32) -> vec4f {{\n    switch layer {{\n{reliefs}        default: {{ return vec4f(1.0, 0.0, 0.022, 0.0); }}\n    }}\n}}\nfn ag_sf_tone(layer: u32) -> vec2f {{\n    switch layer {{\n{tones}        default: {{ return vec2f(0.3, 1.0); }}\n    }}\n}}\nfn ag_sf_rail(row: u32) -> u32 {{\n    switch row {{\n{rail}        default: {{ return 0u; }}\n    }}\n}}\n")
        + &format!("\n// generated by car_surfaces.rs: tiles a metre, by layer\nfn ag_sf_per_m(layer: u32) -> f32 {{\n    switch layer {{\n{cases}        default: {{ return 25.0; }}\n    }}\n}}\n")
}

/// The array and its sampler at group 2, slots 27 and 28.
pub struct SurfaceGpu {
    view: wgpu::TextureView,
    sampler: wgpu::Sampler,
    pub bytes: u64,
}

impl SurfaceGpu {
    pub fn new(d: &wgpu::Device, q: &wgpu::Queue) -> Self {
        let set = car_surfaces().then(|| repo().and_then(|r| load(&r, surfaces::layers()))).flatten();
        let bc = d.features().contains(wgpu::Features::TEXTURE_COMPRESSION_BC);
        let (side, layers) = set.as_ref().map_or((1, 1), |(p, _)| (SIZE, p.len()));
        // BC7's smallest level is one 4 x 4 block.
        let mips = if set.is_none() { 1 } else if bc { SIZE.ilog2() - 1 } else { SIZE.ilog2() + 1 };
        let format = if set.is_some() && bc { wgpu::TextureFormat::Bc7RgbaUnorm } else { wgpu::TextureFormat::Rgba8Unorm };
        let tex = d.create_texture(&wgpu::TextureDescriptor {
            label: Some("car-surfaces"),
            size: wgpu::Extent3d { width: side as u32, height: side as u32, depth_or_array_layers: layers as u32 },
            mip_level_count: mips,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let mut bytes = 0;
        for layer in 0..layers {
            let mut level = set.as_ref().map_or_else(|| FLAT.to_vec(), |(p, _)| p[layer].clone());
            for mip in 0..mips {
                let s = (side >> mip).max(1);
                let blocks = format == wgpu::TextureFormat::Bc7RgbaUnorm;
                let packed = blocks.then(|| crate::car_wear::bc7_strips(&level, s));
                let data = packed.as_deref().unwrap_or(&level);
                let rows = if blocks { s / 4 } else { s };
                q.write_texture(
                    wgpu::TexelCopyTextureInfo { texture: &tex, mip_level: mip, origin: wgpu::Origin3d { x: 0, y: 0, z: layer as u32 }, aspect: wgpu::TextureAspect::All },
                    data,
                    // a row of BC7 blocks and a row of RGBA8 texels are both 4 bytes a texel of width
                    wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(s as u32 * 4), rows_per_image: Some(rows as u32) },
                    wgpu::Extent3d { width: s as u32, height: s as u32, depth_or_array_layers: 1 },
                );
                bytes += data.len() as u64;
                if mip + 1 < mips {
                    level = half(&level, s);
                }
            }
        }
        if let Some((pictures, read)) = &set {
            eprintln!("car surfaces: {read} of {} layers, {:.1} MB {format:?}", pictures.len(), bytes as f64 / 1e6);
        }
        let sampler = d.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("car-surfaces-sampler"),
            address_mode_u: wgpu::AddressMode::Repeat,
            address_mode_v: wgpu::AddressMode::Repeat,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Linear,
            anisotropy_clamp: 8,
            ..Default::default()
        });
        let view = tex.create_view(&wgpu::TextureViewDescriptor { dimension: Some(wgpu::TextureViewDimension::D2Array), ..Default::default() });
        SurfaceGpu { view, sampler, bytes }
    }

    pub fn layout_entries() -> [wgpu::BindGroupLayoutEntry; 2] {
        let fs = wgpu::ShaderStages::FRAGMENT;
        [
            wgpu::BindGroupLayoutEntry {
                binding: 27,
                visibility: fs,
                ty: wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable: true }, view_dimension: wgpu::TextureViewDimension::D2Array, multisampled: false },
                count: None,
            },
            wgpu::BindGroupLayoutEntry { binding: 28, visibility: fs, ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering), count: None },
        ]
    }

    /// The same two for the group that is made again when the wear masks are ready (car_wear.rs).
    pub(crate) fn wear_base(&self) -> [(u32, crate::car_wear::Res); 2] {
        use crate::car_wear::Res;
        [(27, Res::View(self.view.clone())), (28, Res::Sampler(self.sampler.clone()))]
    }

    pub fn entries(&self) -> [wgpu::BindGroupEntry<'_>; 2] {
        [
            wgpu::BindGroupEntry { binding: 27, resource: wgpu::BindingResource::TextureView(&self.view) },
            wgpu::BindGroupEntry { binding: 28, resource: wgpu::BindingResource::Sampler(&self.sampler) },
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn layer(name: &str, file: &str, sha256: &str) -> Layer {
        Layer { name: name.into(), file: file.into(), sha256: sha256.into(), tile_mm: 40.0, tone: 0.3, mean_b: 1.0, relief: 1.0, crease: 0.0, darkest: 0.022, dark_rough: 0.0 }
    }

    /// A computed ribbed tile, a missing file, a wrong size and a wrong digest: the
    /// good one loads, the others are flat; with none there is no set.
    #[test]
    fn car_surfaces_load_and_stand_flat_for_a_bad_file() {
        let repo = std::env::temp_dir().join(format!("eo-car-surfaces-{}", std::process::id()));
        let dir = repo.join("external/vehicle-surfaces");
        std::fs::create_dir_all(&dir).unwrap();
        let write = |name: &str, side: usize| {
            let mut rgba = vec![0u8; side * side * 4];
            for y in 0..side {
                for x in 0..side {
                    let h = 0.5 + 0.5 * (x as f32 / side as f32 * 8.0 * std::f32::consts::TAU).sin();
                    rgba[(y * side + x) * 4..][..4].copy_from_slice(&[128, 128, (h * 255.0) as u8, 128]);
                }
            }
            let mut png = png::Encoder::new(std::fs::File::create(dir.join(name)).unwrap(), side as u32, side as u32);
            png.set_color(png::ColorType::Rgba);
            png.set_depth(png::BitDepth::Eight);
            png.write_header().unwrap().write_image_data(&rgba).unwrap();
        };
        write("ribbed.png", SIZE);
        write("small.png", 16);
        let layers = [layer("rubber-ribbed", "ribbed.png", ""), layer("suede", "none.png", ""), layer("carpet-loop", "small.png", ""), layer("leather-fine", "ribbed.png", "00")];
        let (pictures, read) = load(&repo, &layers).unwrap();
        assert_eq!((pictures.len(), read), (4, 1));
        assert!(pictures.iter().all(|p| p.len() == SIZE * SIZE * 4));
        assert_ne!(pictures[0][..4], FLAT);
        assert!(pictures[1..].iter().all(|p| p.chunks_exact(4).all(|t| t == FLAT)));
        assert!(load(&repo, &layers[1..]).is_none());
        assert_eq!(half(&FLAT.repeat(4), 2), FLAT);
        std::fs::remove_dir_all(&repo).unwrap();
    }
}
