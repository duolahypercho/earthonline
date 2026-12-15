//! Only draw groups with extension maps need this texture array. The source
//! images are shared by sampler descriptors, and the cooked mip chains are
//! cached per image so a second atlas can reuse any matching layer.
use anyhow::{Result, ensure};
use eo_assets::extension_atlas::{Atlas, Image};
use eo_farshore::half::f16;
use glam::Vec4;
use sha2::{Digest, Sha256};
use std::fs::{self, File};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::Mutex;

static CACHE: Mutex<Option<PathBuf>> = Mutex::new(None);

/// Unset for tests and hosts without a cache. A disabled cache does no I/O.
pub fn configure_gltf_map_cache(dir: Option<PathBuf>) {
    *CACHE.lock().unwrap() = dir.map(|p| p.join("gltf-maps"));
}

/// Vertical bands keep the scratch storage proportional to width, even for
/// the uncompressed path. Each write starts and ends on a BC block row.
const ROWS: u32 = 64;

#[derive(Clone, Copy)]
struct Layout {
    width: u32,
    height: u32,
    bc7: bool,
}

impl Layout {
    fn new(width: u32, height: u32, compression: bool) -> Self {
        // Compressed textures require block-aligned base dimensions. Keep
        // small and odd base images exact, without changing their UV scale.
        Self {
            width,
            height,
            bc7: compression && width % 4 == 0 && height % 4 == 0,
        }
    }

    fn levels(self) -> u32 {
        self.width.max(self.height).ilog2() + 1
    }

    fn format(self) -> wgpu::TextureFormat {
        if self.bc7 {
            wgpu::TextureFormat::Bc7RgbaUnorm
        } else {
            wgpu::TextureFormat::Rgba16Float
        }
    }

    fn band(self, level: u32, y: u32) -> Band {
        let w = (self.width >> level).max(1);
        let h = ((self.height >> level).max(1) - y).min(ROWS);
        let block = if self.bc7 { 4 } else { 1 };
        Band {
            level,
            y,
            width: w.next_multiple_of(block),
            height: h.next_multiple_of(block),
            block,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct Band {
    level: u32,
    y: u32,
    width: u32,
    height: u32,
    block: u32,
}

impl Band {
    fn stride(self) -> u32 {
        if self.block == 4 {
            self.width * 4
        } else {
            self.width * 8
        }
    }

    fn len(self) -> usize {
        self.stride() as usize * (self.height / self.block) as usize
    }

    fn checksum(self, key: &[u8; 32], bytes: &[u8]) -> [u8; 32] {
        Sha256::new()
            .chain_update(key)
            .chain_update(self.level.to_le_bytes())
            .chain_update(self.y.to_le_bytes())
            .chain_update(bytes)
            .finalize()
            .into()
    }
}

// BC7 block rows are independent. Split
// large bands at block boundaries and put their bytes back in row order.
fn bc7_band(band: Band, pixels: &[u8]) -> Vec<u8> {
    let jobs = (pixels.len() / (64 * 1024)).min(8);
    let workers = if jobs < 2 || band.height == 4 {
        1
    } else {
        std::thread::available_parallelism()
            .map_or(1, usize::from)
            .min(jobs)
    };
    if workers == 1 {
        return eo_assets::bc::bc7_rgba(pixels, band.width, band.height);
    }
    let row = band.stride() as usize;
    let rows = (band.height as usize / 4).div_ceil(workers) * 4;
    std::thread::scope(|scope| {
        let mut parts = pixels.chunks(row * rows);
        let first = parts.next().unwrap();
        let jobs: Vec<_> = parts
            .map(|slice| {
                scope.spawn(move || {
                    eo_assets::bc::bc7_rgba(slice, band.width, (slice.len() / row) as u32)
                })
            })
            .collect();
        let mut bytes = eo_assets::bc::bc7_rgba(first, band.width, rows as u32);
        bytes.reserve_exact(band.len() - bytes.len());
        for job in jobs {
            bytes.extend(job.join().expect("BC7 worker"));
        }
        bytes
    })
}
#[derive(Default)]
struct Mip {
    y: u32,
    data: Vec<u8>,
    sum: Vec<Vec4>,
}

/// Stream each linear row to the next level before quantization. Packed
/// channels, including the components of a normal, are independent. The
/// shader normalizes the filtered direction after applying normalScale.
fn push_row(
    layout: Layout,
    level: u32,
    mips: &mut [Mip],
    row: &[Vec4],
    emit: &mut impl FnMut(Band, &[u8]),
) {
    let (mip, rest) = mips.split_first_mut().unwrap();
    let h = (layout.height >> level).max(1);
    let band = layout.band(level, mip.y / ROWS * ROWS);
    let data = &mut mip.data;
    if layout.bc7 {
        for p in row {
            data.extend_from_slice(&p.to_array().map(|v| (v * 255.0 + 0.5) as u8));
        }
        // Extend the last logical texel through any partial BC block.
        for _ in row.len()..band.width as usize {
            data.extend_from_within(data.len() - 4..);
        }
    } else {
        for p in row {
            data.extend_from_slice(bytemuck::bytes_of(
                &p.to_array().map(|v| f16::from_f32(v).to_bits()),
            ));
        }
    }
    mip.y += 1;
    if mip.y == h || mip.y % ROWS == 0 {
        if layout.bc7 {
            let stride = band.stride() as usize;
            while data.len() < stride * band.height as usize {
                data.extend_from_within(data.len() - stride..);
            }
            emit(band, &bc7_band(band, data));
        } else {
            emit(band, data);
        }
        data.clear();
    }
    let Some(next) = rest.first() else { return };
    let nw = (row.len() / 2).max(1);
    let nh = (h / 2).max(1);
    let start = next.y * h / nh;
    let end = (next.y + 1) * h / nh;
    mip.sum.resize(nw, Vec4::ZERO);
    for (x, sum) in mip.sum.iter_mut().enumerate() {
        let group = &row[x * row.len() / nw..(x + 1) * row.len() / nw];
        for pixel in group {
            *sum += *pixel;
        }
        if mip.y == end {
            *sum /= (end - start) as f32 * group.len() as f32;
        }
    }
    if mip.y == end {
        push_row(layout, level + 1, rest, &mip.sum, emit);
        mip.sum.fill(Vec4::ZERO);
    }
}

fn cook(image: &Image, layout: Layout, emit: &mut impl FnMut(Band, &[u8])) {
    let lut = std::array::from_fn::<_, 256, _>(|i| {
        let c = i as f32 / 255.;
        if !image.srgb {
            c
        } else if c <= 0.04045 {
            c / 12.92
        } else {
            ((c + 0.055) / 1.055).powf(2.4)
        }
    });
    let pixel = |x, y| {
        let i = ((y * image.width + x) * 4) as usize;
        let p = &image.rgba[i..i + 4];
        Vec4::new(
            lut[p[0] as usize],
            lut[p[1] as usize],
            lut[p[2] as usize],
            p[3] as f32 / 255.,
        )
    };
    let axis = |i: u32, src: u32, dst: u32| {
        let s = ((i as f32 + 0.5) * src as f32 / dst as f32 - 0.5).clamp(0., (src - 1) as f32);
        (s as u32, (s as u32 + 1).min(src - 1), s.fract())
    };
    let mut row = vec![Vec4::ZERO; layout.width as usize];
    let mut mips: Vec<_> = (0..layout.levels()).map(|_| Mip::default()).collect();
    for y in 0..layout.height {
        let (a, b, t) = axis(y, image.height, layout.height);
        for (x, p) in row.iter_mut().enumerate() {
            *p = if (layout.width, layout.height) == (image.width, image.height) {
                pixel(x as u32, y)
            } else {
                let (l, r, s) = axis(x as u32, image.width, layout.width);
                pixel(l, a)
                    .lerp(pixel(r, a), s)
                    .lerp(pixel(l, b).lerp(pixel(r, b), s), t)
            }
        }
        push_row(layout, 0, &mut mips, &row, emit);
    }
}

fn cache_key(image: &Image, layout: Layout) -> [u8; 32] {
    Sha256::new()
        .chain_update(include_bytes!("gltf_maps.rs"))
        .chain_update(image.width.to_le_bytes())
        .chain_update(image.height.to_le_bytes())
        .chain_update(layout.width.to_le_bytes())
        .chain_update(layout.height.to_le_bytes())
        .chain_update([image.srgb as u8, layout.bc7 as u8])
        .chain_update(&*image.rgba)
        .finalize()
        .into()
}

// Bands from successive mips interleave as rows become available. Derive
// every length and destination from the requested texture, never the file.
fn replay(
    path: &Path,
    key: &[u8; 32],
    layout: Layout,
    emit: &mut impl FnMut(Band, &[u8]),
) -> Option<()> {
    let mut file = File::open(path).ok()?;
    let mut y = vec![0; layout.levels() as usize];
    let count: u32 = (0..layout.levels())
        .map(|m| (layout.height >> m).max(1).div_ceil(ROWS))
        .sum();
    let mut bytes = Vec::new();
    for _ in 0..count {
        let mut level = [0];
        file.read_exact(&mut level).ok()?;
        let m = u32::from(level[0]);
        let pos = y.get_mut(m as usize)?;
        if *pos >= (layout.height >> m).max(1) {
            return None;
        }
        let band = layout.band(m, *pos);
        bytes.resize(band.len(), 0);
        file.read_exact(&mut bytes).ok()?;
        let mut digest = [0; 32];
        file.read_exact(&mut digest).ok()?;
        if band.checksum(key, &bytes) != digest {
            return None;
        }
        emit(band, &bytes);
        *pos += ROWS;
    }
    (file.read(&mut [0]).ok()? == 0).then_some(())
}

fn load_or_cook(
    dir: Option<&Path>,
    image: &Image,
    layout: Layout,
    mut emit: impl FnMut(Band, &[u8]),
) -> bool {
    let Some(dir) = dir else {
        cook(image, layout, &mut emit);
        return false;
    };
    let key = cache_key(image, layout);
    let name: String = key.iter().map(|b| format!("{b:02x}")).collect();
    let path = dir.join(format!("{name}.bin"));
    if replay(&path, &key, layout, &mut emit).is_some() {
        return true;
    }
    // On any rejected entry recook the whole layer. Its valid prefix, if
    // uploaded already, is overwritten before the view is handed to a draw.
    let tmp = path.with_extension(format!(
        "{}-{:?}.tmp",
        std::process::id(),
        std::thread::current().id()
    ));
    let mut file = fs::create_dir_all(dir)
        .and_then(|_| File::create(&tmp))
        .ok();
    cook(image, layout, &mut |band, bytes| {
        emit(band, bytes);
        if let Some(writer) = &mut file {
            let result = writer
                .write_all(&[band.level as u8])
                .and_then(|_| writer.write_all(bytes))
                .and_then(|_| writer.write_all(&band.checksum(&key, bytes)));
            if result.is_err() {
                file = None;
            }
        }
    });
    if file.take().is_none() || fs::rename(&tmp, &path).is_err() {
        let _ = fs::remove_file(&tmp);
    }
    false
}

pub(crate) fn upload(
    d: &wgpu::Device,
    q: &wgpu::Queue,
    atlas: &Atlas,
    compression: bool,
) -> Result<wgpu::TextureView> {
    let start = std::time::Instant::now();
    let w = atlas.images.iter().map(|im| im.width).max().unwrap_or(0);
    let h = atlas.images.iter().map(|im| im.height).max().unwrap_or(0);
    let layers = atlas.images.len() as u32;
    let limit = d.limits();
    ensure!(
        w.min(h) > 0
            && w.max(h) <= limit.max_texture_dimension_2d
            && layers <= limit.max_texture_array_layers,
        "unsupported glTF material array dimensions {w}x{h}x{layers}"
    );
    let layout = Layout::new(
        w,
        h,
        compression
            && d.features()
                .contains(wgpu::Features::TEXTURE_COMPRESSION_BC),
    );
    let tex = d.create_texture(&wgpu::TextureDescriptor {
        label: Some("glTF material extension maps"),
        size: wgpu::Extent3d {
            width: w,
            height: h,
            depth_or_array_layers: layers,
        },
        mip_level_count: layout.levels(),
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: layout.format(),
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    let cache = CACHE.lock().unwrap().clone();
    let mut hits = 0;
    for (z, image) in atlas.images.iter().enumerate() {
        ensure!(
            image.width.min(image.height) > 0
                && image.rgba.len() == image.width as usize * image.height as usize * 4,
            "invalid extension image"
        );
        let hit = load_or_cook(cache.as_deref(), image, layout, |band, bytes| {
            debug_assert_eq!(bytes.len(), band.len());
            q.write_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: &tex,
                    mip_level: band.level,
                    origin: wgpu::Origin3d {
                        x: 0,
                        y: band.y,
                        z: z as u32,
                    },
                    aspect: wgpu::TextureAspect::All,
                },
                bytes,
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(band.stride()),
                    rows_per_image: Some(band.height / band.block),
                },
                wgpu::Extent3d {
                    width: band.width,
                    height: band.height,
                    depth_or_array_layers: 1,
                },
            );
        });
        hits += u32::from(hit);
    }
    eprintln!(
        "startup: glTF maps {w}x{h} {:?}, {hits}/{layers} cached, {:.1} ms",
        layout.format(),
        start.elapsed().as_secs_f64() * 1e3
    );
    Ok(tex.create_view(&wgpu::TextureViewDescriptor {
        dimension: Some(wgpu::TextureViewDimension::D2Array),
        ..Default::default()
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pixels(width: u32, height: u32) -> Image {
        Image {
            width,
            height,
            srgb: false,
            rgba: (0..width * height * 4)
                .map(|i| (i * 37 % 251) as u8)
                .collect::<Vec<_>>()
                .into(),
        }
    }

    #[test]
    fn fallback_filters_srgb_before_averaging_and_preserves_linear_channels() {
        let layout = Layout::new(2, 1, true);
        assert_eq!(layout.format(), wgpu::TextureFormat::Rgba16Float);
        let mut image = Image {
            width: 2,
            height: 1,
            srgb: true,
            rgba: [128, 0, 255, 64, 0, 255, 128, 128].into(),
        };
        let read = |image: &Image| {
            let mut pixels = Vec::new();
            cook(image, layout, &mut |_, bytes| {
                pixels.extend(
                    bytes
                        .chunks_exact(2)
                        .map(|p| f16::from_bits(u16::from_ne_bytes([p[0], p[1]])).to_f32()),
                );
            });
            pixels
        };
        let colour = read(&image);
        assert!((colour[0] - 0.21586).abs() < 0.0002);
        assert!((colour[8] - 0.10793).abs() < 0.0002);
        assert!((colour[11] - 96. / 255.).abs() < 0.0002);
        image.srgb = false;
        let normal = read(&image);
        assert!((normal[0] - 128. / 255.).abs() < 0.0002);
        assert!((normal[8] - 64. / 255.).abs() < 0.0002);
        assert_eq!(normal[11], colour[11]);
    }

    #[test]
    fn bc7_blocks_preserve_alpha_and_cover_partial_mip_edges() {
        let layout = Layout::new(12, 8, true);
        assert_eq!(layout.format(), wgpu::TextureFormat::Bc7RgbaUnorm);
        assert!(!Layout::new(12, 8, false).bc7);
        assert!(!Layout::new(13, 8, true).bc7);
        let image = pixels(12, 8);
        let mut sizes = Vec::new();
        cook(&image, layout, &mut |band, bytes| {
            sizes.push((band.width, band.height));
            assert_eq!(bytes.len(), band.len());
            if band.level == 0 {
                assert_eq!(bytes, eo_assets::bc::bc7_rgba(&image.rgba, 12, 8));
            }
        });
        assert_eq!(sizes, [(12, 8), (8, 4), (4, 4), (4, 4)]);
        // A single source texel stretched across every layer and mip
        // remains constant, including the duplicated edge of the last block.
        let image = pixels(1, 1);
        let block = eo_assets::bc::bc7_rgba(&image.rgba.repeat(16), 4, 4);
        cook(&image, layout, &mut |_, bytes| {
            assert!(bytes.chunks_exact(16).all(|chunk| chunk == block));
        });
    }

    #[test]
    fn splitting_bc7_rows_preserves_encoded_bytes() {
        let image = pixels(768, ROWS);
        let band = Layout::new(image.width, image.height, true).band(0, 0);
        assert_eq!(
            bc7_band(band, &image.rgba),
            eo_assets::bc::bc7_rgba(&image.rgba, image.width, image.height)
        );
    }

    #[test]
    fn gpu_uploads_bc7_bands_and_partial_mips_on_supported_adapters() {
        let options = crate::GpuOptions::default();
        let ctx = match crate::GpuContext::new(
            crate::GpuContext::create_instance(&options),
            None,
            options,
        ) {
            Ok(ctx) => ctx,
            Err(e) if e.to_string().contains("no GPU adapter") => {
                eprintln!("SKIP GPU material maps: {e}");
                return;
            }
            Err(e) => panic!("{e}"),
        };
        let mut atlas = Atlas::default();
        atlas.images.push(pixels(12, ROWS + 4));
        atlas.images.push(pixels(1, 1));
        let supported = ctx
            .device
            .features()
            .contains(wgpu::Features::TEXTURE_COMPRESSION_BC);
        for compress in [false, true] {
            let view = upload(&ctx.device, &ctx.queue, &atlas, compress).unwrap();
            let texture = view.texture();
            let expected = if supported && compress {
                wgpu::TextureFormat::Bc7RgbaUnorm
            } else {
                wgpu::TextureFormat::Rgba16Float
            };
            assert_eq!(texture.format(), expected);
            assert_eq!(texture.mip_level_count(), 7);
            assert_eq!(texture.depth_or_array_layers(), 2);
            ctx.queue.submit([]);
            ctx.device
                .poll(wgpu::PollType::wait_indefinitely())
                .unwrap();
        }
    }

    #[test]
    fn cached_bands_round_trip_and_bad_content_is_recooked() {
        let dir = std::env::temp_dir().join(format!(
            "eo-gltf-maps-{}-{:?}",
            std::process::id(),
            std::thread::current().id()
        ));
        let mut image = pixels(12, ROWS * 2 + 4);
        let layout = Layout::new(image.width, image.height, true);
        let first_key = cache_key(&image, layout);
        let run = |im: &Image, l: Layout| {
            let mut out = std::collections::BTreeMap::new();
            let hit = load_or_cook(Some(&dir), im, l, |band, bytes| {
                out.insert((band.level, band.y), bytes.to_vec());
            });
            (hit, out)
        };
        fs::create_dir(&dir).unwrap();
        let (hit, original) = run(&image, layout);
        assert!(!hit);
        assert_eq!(original.len(), layout.levels() as usize + 3);
        assert_eq!(run(&image, layout), (true, original.clone()));
        let path = fs::read_dir(&dir).unwrap().next().unwrap().unwrap().path();
        let mut bytes = fs::read(&path).unwrap();
        *bytes.last_mut().unwrap() ^= 1;
        fs::write(&path, &bytes).unwrap();
        assert_eq!(run(&image, layout), (false, original));
        assert!(run(&image, layout).0);
        assert_ne!(
            first_key,
            cache_key(&image, Layout::new(12, image.height, false))
        );
        assert_ne!(
            first_key,
            cache_key(&image, Layout::new(16, image.height, true))
        );
        image.srgb = true;
        assert_ne!(first_key, cache_key(&image, layout));
        fs::remove_dir_all(dir).unwrap();
    }
}
