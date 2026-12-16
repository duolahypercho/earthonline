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
    bgra: bool,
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
        let bgra = match tex.format().remove_srgb_suffix() {
            wgpu::TextureFormat::Bgra8Unorm => true,
            wgpu::TextureFormat::Rgba8Unorm => false,
            other => anyhow::bail!("unsupported surface format {other:?}"),
        };
        let (width, height) = (tex.width(), tex.height());
        let stride = (width * 4).next_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT);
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
            bgra,
        })
    }

    /// The encoder consumes the padded rows directly and crops the stride.
    pub(super) fn stream(self, out: &mut impl std::io::Write, copies: u32) -> Result<wgpu::Buffer> {
        self.ready.recv_timeout(Duration::from_secs(5))??;
        let mapped = self.buffer.slice(..).get_mapped_range()?;
        for _ in 0..copies {
            out.write_all(&mapped)?;
        }
        drop(mapped);
        self.buffer.unmap();
        Ok(self.buffer)
    }

    pub(super) fn png(self) -> Result<Vec<u8>> {
        self.ready.recv_timeout(Duration::from_secs(4))??;
        let mapped = self.buffer.slice(..).get_mapped_range()?;
        let edge = self.width.max(self.height);
        let scale = |v: u32| (v * edge.min(960) / edge).max(1);
        let (w, h) = (scale(self.width), scale(self.height));
        let mut rgb = Vec::with_capacity((w * h * 3) as usize);
        for y in 0..h {
            let row = (y * self.height / h) * self.stride;
            for x in 0..w {
                let i = (row + (x * self.width / w) * 4) as usize;
                let p = &mapped[i..i + 3];
                if self.bgra {
                    rgb.extend_from_slice(&[p[2], p[1], p[0]]);
                } else {
                    rgb.extend_from_slice(p);
                }
            }
        }
        drop(mapped);
        self.buffer.unmap();
        let mut out = Vec::new();
        let mut encoder = png::Encoder::new(&mut out, w, h);
        encoder.set_color(png::ColorType::Rgb);
        encoder.set_depth(png::BitDepth::Eight);
        encoder.write_header()?.write_image_data(&rgb)?;
        Ok(out)
    }
}
