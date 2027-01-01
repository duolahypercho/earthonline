//! Copy only the game's own completed surface. The socket worker waits for
//! mapping, downsamples padded rows, and compresses the preview.
use anyhow::{Result, ensure};
use eo_render::wgpu;
use std::sync::mpsc;
use std::time::Duration;

pub(super) struct Readback {
    buffer: wgpu::Buffer,
    ready: mpsc::Receiver<Result<(), wgpu::BufferAsyncError>>,
    width: u32,
    height: u32,
    stride: u32,
    bytes_per_pixel: u32,
    bgra: bool,
    native_frame: bool,
}

impl Readback {
    pub(super) fn record(
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        tex: &wgpu::Texture,
    ) -> Result<Self> {
        Self::copy(device, encoder, tex, None)
    }

    pub(super) fn copy(
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        tex: &wgpu::Texture,
        reuse: Option<wgpu::Buffer>,
    ) -> Result<Self> {
        ensure!(
            tex.usage().contains(wgpu::TextureUsages::COPY_SRC),
            "game surface does not support capture"
        );
        let (bytes_per_pixel, bgra) = match tex.format().remove_srgb_suffix() {
            wgpu::TextureFormat::Bgra8Unorm => (4, true),
            wgpu::TextureFormat::Rgba8Unorm => (4, false),
            crate::display::HDR_FORMAT => (8, false),
            other => anyhow::bail!("unsupported surface format {other:?}"),
        };
        let (width, height) = (tex.width(), tex.height());
        let stride = (width * bytes_per_pixel).next_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT);
        let size = u64::from(stride) * u64::from(height);
        ensure!(
            size <= 64 * 1024 * 1024,
            "surface exceeds the 64 MiB preview limit"
        );
        let buffer = reuse.unwrap_or_else(|| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("live frame readback"),
                size,
                mapped_at_creation: false,
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            })
        });
        ensure!(buffer.size() == size, "capture buffer size changed");
        encoder.copy_texture_to_buffer(
            tex.as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer: &buffer,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(stride),
                    rows_per_image: None,
                },
            },
            tex.size(),
        );
        let (send, ready) = mpsc::channel();
        encoder.map_buffer_on_submit(&buffer, wgpu::MapMode::Read, .., move |result| {
            let _ = send.send(result);
        });
        Ok(Self {
            buffer,
            ready,
            width,
            height,
            stride,
            bytes_per_pixel,
            bgra,
            native_frame: false,
        })
    }

    /// The SDR video encoder consumes padded 8-bit rows. Convert HDR
    /// captures through the same display preview curve used by stills.
    pub(super) fn stream(self, out: &mut impl std::io::Write, copies: u32) -> Result<wgpu::Buffer> {
        self.ready.recv_timeout(Duration::from_secs(5))??;
        let mapped = self.buffer.slice(..).get_mapped_range()?;
        if self.bytes_per_pixel == 8 {
            let output_stride = (self.width * 4).next_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT) as usize;
            let mut rgba = vec![0; output_stride * self.height as usize];
            for (src, dst) in mapped.chunks_exact(self.stride as usize).zip(rgba.chunks_exact_mut(output_stride)) {
                let pixels = &src[..self.width as usize * 8];
                for (pixel, out) in pixels.chunks_exact(8).zip(dst.chunks_exact_mut(4)) {
                    out.copy_from_slice(&crate::display::preview(pixel));
                }
            }
            for _ in 0..copies {
                out.write_all(&rgba)?;
            }
        } else {
            for _ in 0..copies {
                out.write_all(&mapped)?;
            }
        }
        drop(mapped);
        self.buffer.unmap();
        Ok(self.buffer)
    }

    /// Only the shared game surface can request a full-size PNG. Check the
    /// real texture before queuing a readback or allocating the RGB image.
    pub(super) fn shared(
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        surface: &wgpu::Texture,
        native_frame: bool,
        offscreen: bool,
        edge: Option<&str>,
    ) -> Result<Self> {
        if native_frame {
            ensure!(
                offscreen && edge == Some("1920") && (surface.width(), surface.height()) == (1920, 1080),
                "native_frame needs an offscreen 1920x1080 host with EO_LIVE_FRAME_EDGE=1920"
            );
        }
        let mut capture = Self::record(device, encoder, surface)?;
        capture.native_frame = native_frame;
        Ok(capture)
    }

    pub(super) fn png(self) -> Result<Vec<u8>> {
        self.ready.recv_timeout(Duration::from_secs(4))??;
        let mapped = self.buffer.slice(..).get_mapped_range()?;
        let edge = self.width.max(self.height);
        let limit = if self.native_frame { edge } else { edge.min(960) };
        let scale = |v: u32| (v * limit / edge).max(1);
        let (w, h) = (scale(self.width), scale(self.height));
        let mut rgb = Vec::with_capacity((w * h * 3) as usize);
        for y in 0..h {
            let row = (y * self.height / h) * self.stride;
            for x in 0..w {
                let i = (row + (x * self.width / w) * self.bytes_per_pixel) as usize;
                if self.bytes_per_pixel == 8 {
                    rgb.extend_from_slice(&crate::display::preview(&mapped[i..i + 8])[..3]);
                } else {
                    let p = &mapped[i..i + 3];
                    if self.bgra {
                        rgb.extend_from_slice(&[p[2], p[1], p[0]]);
                    } else {
                        rgb.extend_from_slice(p);
                    }
                }
            }
        }
        drop(mapped);
        self.buffer.unmap();
        if std::env::var("EO_EDITOR_CHECK").as_deref() == Ok("1") {
            check_scene(&rgb, w as usize, h as usize)?;
        }
        let mut out = Vec::new();
        let mut encoder = png::Encoder::new(&mut out, w, h);
        encoder.set_color(png::ColorType::Rgb);
        encoder.set_depth(png::BitDepth::Eight);
        encoder.write_header()?.write_image_data(&rgb)?;
        Ok(out)
    }
}

// A failed submission can still produce both a valid PNG and an editor reply.
// Exclude the dock and perimeter so a live overlay cannot hide a blank scene.
fn check_scene(rgb: &[u8], width: usize, height: usize) -> Result<()> {
    let mut pixels = rgb.chunks_exact(3 * width)
        .skip(height / 4).take(height / 2)
        .flat_map(|row| row.chunks_exact(3).skip(width / 3).take(width / 3));
    let first = pixels.next().unwrap_or_default();
    ensure!(pixels.any(|p| p != first), "Editor proof received a uniform viewport");
    Ok(())
}

#[test]
fn editor_requires_scene_pixels_even_with_visible_dock() {
    let mut image = vec![0; 3 * 12 * 8];
    for row in image.chunks_exact_mut(36) {
        row[27..].fill(210);
    }
    assert!(check_scene(&image, 12, 8).is_err());
    image[4 * 36 + 6 * 3] = 48;
    check_scene(&image, 12, 8).unwrap();
}
