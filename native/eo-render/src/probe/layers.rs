//! Sparse clip evidence. Arm one scheduled layer after update, append the
//! copies after encode and read only after submitting that same encoder.
//! This never selects a new shadow refresh, probe face or scene draw.

use crate::{GpuContext, Renderer, virtual_shadow};
use anyhow::{Result, ensure};
use serde_json::{Value, json};
use wgpu::{StoreOp, Texture, TextureAspect, TextureFormat, TextureUsages};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Layer {
    Sun(u32),
    Probe(u32),
    /// The resident virtual atlas, never a fourth ordinary cascade.
    VirtualSun,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Ticket {
    frame: u64,
    face: u32,
}

#[derive(Default)]
pub(super) struct Retention {
    ticket: Option<Ticket>,
    stored: bool,
}

impl Retention {
    fn arm(&mut self, ticket: Ticket) -> Result<()> {
        ensure!(self.ticket.is_none(), "probe depth is already requested");
        self.ticket = Some(ticket);
        self.stored = false;
        Ok(())
    }

    pub(super) fn on_encode(&mut self, frame: u64, face: Option<u32>) -> StoreOp {
        let Some(ticket) = self.ticket else {
            return StoreOp::Discard;
        };
        if ticket.frame != frame || Some(ticket.face) != face || self.stored {
            *self = Self::default();
            return StoreOp::Discard;
        }
        self.stored = true;
        StoreOp::Store
    }

    fn release(&mut self, ticket: Ticket) {
        if self.ticket == Some(ticket) {
            *self = Self::default();
        }
    }
}

/// Dropping the request before the draw cancels probe depth retention.
#[must_use]
pub struct Request<'a> {
    renderer: &'a Renderer,
    layer: Layer,
    frame: u64,
    serial: u64,
    ticket: Option<Ticket>,
    virtual_sun: Option<virtual_shadow::DepthRequest>,
}

impl Drop for Request<'_> {
    fn drop(&mut self) {
        if let Some(ticket) = self.ticket {
            self.renderer
                .probe
                .state
                .lock()
                .unwrap()
                .retain_depth
                .release(ticket);
        }
    }
}

fn single_requested(
    face: u32,
    current: Option<(u32, glam::Vec3)>,
    counted: bool,
    bounds: &crate::FrameBounds,
) -> bool {
    let Some((scheduled, pos)) = current else {
        return false;
    };
    if bounds.probe_count.is_some() || scheduled != face || !pos.is_finite() {
        return false;
    }
    // The count-emulated list deliberately has no preplanned bound.
    // Both paths still need an actual single-owner draw before copying.
    match bounds.probe {
        None => counted,
        Some((eye, planned, limit)) => !counted && eye == pos && planned == face && limit > 0,
    }
}

/// None means this renderer has no diagnostic capture or the requested
/// layer is not being refreshed. Never fall back to the last stored layer.
pub fn prepare(renderer: &Renderer, layer: Layer) -> Result<Option<Request<'_>>> {
    match layer {
        Layer::Sun(i) => ensure!(i < 3, "invalid sun cascade"),
        Layer::Probe(i) => ensure!(i < 6, "invalid probe face"),
        Layer::VirtualSun => {}
    }
    let Some(draw) = &renderer.cluster_draw else {
        return Ok(None);
    };
    if !renderer.draw_bounds.lock().unwrap().capture.0 {
        return Ok(None);
    }
    let Some(bounds) = renderer.frame_bounds().filter(|m| m.frame > 0) else {
        return Ok(None);
    };
    let serial = draw
        .stats()
        .submitted_serial
        .checked_add(1)
        .ok_or_else(|| anyhow::anyhow!("camera serial overflow"))?;
    let mut virtual_sun = None;
    let ticket = match layer {
        Layer::Sun(i) => {
            if !bounds
                .shadow
                .is_some_and(|(_, mask, _)| mask & (1 << i) != 0)
            {
                return Ok(None);
            }
            None
        }
        Layer::VirtualSun => {
            if !bounds.shadow.is_some_and(|(_, mask, _)| mask & 1 != 0) {
                return Ok(None);
            }
            let Some(maps) = renderer.look.virtual_maps.as_ref() else {
                return Ok(None);
            };
            let Some(request) = maps.request_depth() else {
                return Ok(None);
            };
            virtual_sun = Some(request);
            None
        }
        Layer::Probe(face) => {
            let mut state = renderer.probe.state.lock().unwrap();
            if !single_requested(
                face,
                state.this_frame,
                renderer.probe.in_count_emulation(),
                &bounds,
            ) {
                return Ok(None);
            }
            let ticket = Ticket {
                frame: state.frame,
                face,
            };
            state.retain_depth.arm(ticket)?;
            Some(ticket)
        }
    };
    Ok(Some(Request {
        renderer,
        layer,
        frame: bounds.frame,
        serial,
        ticket,
        virtual_sun,
    }))
}

// A full single-sample 8192-square Depth16Unorm layer at the largest
// supported --shadow-map setting. Probe depth and color share one buffer.
const MAX_BYTES: u64 = 8192 * 8192 * 2;

#[derive(Clone, Copy)]
struct Plane {
    row: u32,
    pitch: u32,
    height: u32,
}

impl Plane {
    fn new(width: u32, height: u32, bpp: u32) -> Result<Self> {
        ensure!(
            (1..=8192).contains(&width) && (1..=8192).contains(&height),
            "unsupported layer extent"
        );
        let row = width * bpp;
        Ok(Self {
            row,
            pitch: row.next_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT),
            height,
        })
    }

    fn bytes(self) -> u64 {
        u64::from(self.pitch) * u64::from(self.height)
    }

    fn pack(self, mut bytes: Vec<u8>) -> Result<Vec<u8>> {
        ensure!(bytes.len() as u64 == self.bytes(), "incomplete layer read");
        if self.pitch != self.row {
            let row = self.row as usize;
            for y in 1..self.height as usize {
                let start = y * self.pitch as usize;
                bytes.copy_within(start..start + row, y * row);
            }
            bytes.truncate(row * self.height as usize);
        }
        Ok(bytes)
    }
}

struct Input<'a> {
    texture: &'a Texture,
    layer: u32,
    aspect: TextureAspect,
    plane: Plane,
}

impl<'a> Input<'a> {
    fn virtual_sun(texture: &'a Texture) -> Result<Self> {
        Self::new(texture, 3, TextureFormat::Depth16Unorm)
    }

    fn new(texture: &'a Texture, layer: u32, format: TextureFormat) -> Result<Self> {
        ensure!(
            texture.sample_count() == 1
                && texture.format() == format
                && layer < texture.depth_or_array_layers()
                && texture.usage().contains(TextureUsages::COPY_SRC),
            "secondary layer is not readable"
        );
        let (aspect, bpp) = match format {
            TextureFormat::Depth16Unorm => (TextureAspect::DepthOnly, 2),
            TextureFormat::Depth32Float => (TextureAspect::DepthOnly, 4),
            TextureFormat::Rgba16Float => (TextureAspect::All, 8),
            _ => anyhow::bail!("unsupported secondary layer format"),
        };
        let plane = Plane::new(texture.width(), texture.height(), bpp)?;
        Ok(Self {
            texture,
            layer,
            aspect,
            plane,
        })
    }

    fn copy(&self, enc: &mut wgpu::CommandEncoder, dst: &wgpu::Buffer, offset: u64) {
        // Depth copies require the whole XY extent, but just one array slice.
        enc.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: self.texture,
                mip_level: 0,
                origin: wgpu::Origin3d {
                    x: 0,
                    y: 0,
                    z: self.layer,
                },
                aspect: self.aspect,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: dst,
                layout: wgpu::TexelCopyBufferLayout {
                    offset,
                    bytes_per_row: Some(self.plane.pitch),
                    rows_per_image: Some(self.plane.height),
                },
            },
            wgpu::Extent3d {
                width: self.texture.width(),
                height: self.plane.height,
                depth_or_array_layers: 1,
            },
        );
    }
}

pub struct Pending {
    metadata: Value,
    depth: Plane,
    color: Option<Plane>,
    virtual_sun: Option<virtual_shadow::DepthStamp>,
    staging: wgpu::Buffer,
}

impl Request<'_> {
    /// Append to the same encoder as the requested draw, after every caster.
    /// Reject skipped draws and do not copy the previous contents.
    pub fn copy(self, ctx: &GpuContext, enc: &mut wgpu::CommandEncoder) -> Result<Option<Pending>> {
        let r = self.renderer;
        let Some(bounds) = r.frame_bounds().filter(|m| m.frame == self.frame) else {
            return Ok(None);
        };
        if !r
            .cluster_draw
            .as_ref()
            .is_some_and(|c| c.stats().submitted_serial == self.serial)
        {
            return Ok(None);
        }
        if !ctx
            .adapter
            .get_downlevel_capabilities()
            .flags
            .contains(wgpu::DownlevelFlags::DEPTH_TEXTURE_AND_BUFFER_COPIES)
        {
            return Ok(None);
        }
        let mut virtual_sun = None;
        let (kind, view, vp, depth, color) = match self.layer {
            Layer::Sun(i) => {
                if r.look.encoded_shadow_mask() & (1 << i) == 0 {
                    return Ok(None);
                }
                let vp = r.look.shadow_cascade_vps()[i as usize];
                let texture = r.look.shadow_layer_views()[i as usize].texture();
                (
                    "sun",
                    i,
                    vp,
                    Input::new(texture, i, TextureFormat::Depth16Unorm)?,
                    None,
                )
            }
            Layer::VirtualSun => {
                if r.look.encoded_shadow_mask() & 1 == 0 {
                    return Ok(None);
                }
                let (Some(maps), Some(request)) = (&r.look.virtual_maps, self.virtual_sun) else {
                    return Ok(None);
                };
                let Some(stamp) = maps.depth_stamp(request) else {
                    return Ok(None);
                };
                let Some(atlas) = r.look.shadow_layer_views().get(3) else {
                    return Ok(None);
                };
                let depth = Input::virtual_sun(atlas.texture())?;
                let vp = stamp.vp;
                virtual_sun = Some((maps, stamp));
                ("virtual_sun", 0, vp, depth, None)
            }
            Layer::Probe(face) => {
                let probe = &r.probe;
                let state = probe.state.lock().unwrap();
                if state.retain_depth.ticket != self.ticket || !state.retain_depth.stored {
                    return Ok(None);
                }
                let Some(draw) =
                    state
                        .encoded
                        .single_for_capture(state.frame, state.this_frame, &bounds)
                else {
                    return Ok(None);
                };
                if draw.face != face || draw.counted != probe.in_count_emulation() {
                    return Ok(None);
                }
                let vp = super::face_view_proj(draw.pos, face, probe.c.near, probe.c.far)
                    .to_cols_array_2d();
                let depth = Input::new(probe.depth.texture(), 0, TextureFormat::Depth32Float)?;
                let color = Input::new(
                    probe.raw_layers[face as usize].texture(),
                    face,
                    TextureFormat::Rgba16Float,
                )?;
                ensure!(
                    depth.texture.width() == color.texture.width()
                        && depth.plane.height == color.plane.height,
                    "probe depth/color extent mismatch"
                );
                ("probe", face, vp, depth, Some(color))
            }
        };
        ensure!(
            vp.iter().flatten().all(|x| x.is_finite()),
            "nonfinite layer projection"
        );
        let pixels = depth.plane.bytes() + color.as_ref().map_or(0, |c| c.plane.bytes());
        let size = pixels
            + if virtual_sun.is_some() {
                virtual_shadow::DepthStamp::BYTES
            } else {
                0
            };
        ensure!(
            pixels <= MAX_BYTES && size <= ctx.device.limits().max_buffer_size,
            "layer read exceeds buffer limit"
        );
        let staging = ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("secondary clip layer"),
            size,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        depth.copy(enc, &staging, 0);
        if let Some(c) = &color {
            c.copy(enc, &staging, depth.plane.bytes());
        }
        let virtual_sun = virtual_sun.map(|(maps, stamp)| {
            maps.copy_depth_bins(enc, &staging, pixels);
            stamp
        });
        let metadata = json!({
            "kind":kind,"view":view,"frame":self.frame,"serial":self.serial,
            "width":depth.texture.width(),"height":depth.plane.height,
            "view_projection_columns":vp,
            "depth_format":format!("{:?}",depth.texture.format()),
            "clear_depth":u32::from(color.is_none()), "reversed_z":color.is_some(),
            "color_format":color.as_ref().map(|_| "Rgba16Float"),
        });
        Ok(Some(Pending {
            metadata,
            depth: depth.plane,
            color: color.map(|c| c.plane),
            virtual_sun,
            staging,
        }))
    }
}

/// Native little-endian texels, top left first, with row padding removed.
/// The probe color preserves the pre-sky alpha used by probe_fill.wgsl.
pub struct Pixels {
    pub metadata: Value,
    pub depth: Vec<u8>,
    pub rgba16_float: Option<Vec<u8>>,
}

impl Pending {
    pub fn read(self, ctx: &GpuContext) -> Result<Pixels> {
        let mut raw = crate::read_mapped(ctx, &self.staging)?;
        ensure!(
            raw.len() as u64 == self.staging.size(),
            "incomplete secondary readback"
        );
        let mut metadata = self.metadata;
        if let Some(stamp) = self.virtual_sun {
            let end = self.depth.bytes() as usize;
            metadata["vsm"] = stamp.read(&raw[end..])?;
            raw.truncate(end);
        }
        let rgba16_float = self
            .color
            .map(|p| p.pack(raw.split_off(self.depth.bytes() as usize)))
            .transpose()?;
        Ok(Pixels {
            metadata,
            depth: self.depth.pack(raw)?,
            rgba16_float,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clip_probe_depth_arms_counted_and_planned_faces_without_substitution() {
        use crate::FrameBounds;
        let eye = glam::Vec3::Y;
        let job = Some((3, eye));
        let counted = FrameBounds {
            frame: 28,
            ..Default::default()
        };
        let planned = FrameBounds {
            probe: Some((eye, 3, 8)),
            ..counted
        };
        let counts = FrameBounds {
            probe_count: Some(eye),
            ..counted
        };
        assert!(single_requested(3, job, true, &counted));
        assert!(single_requested(3, job, false, &planned));
        assert!(!single_requested(3, job, false, &counted));
        assert!(!single_requested(3, job, true, &planned));
        assert!(!single_requested(3, job, true, &counts));
        assert!(!single_requested(3, None, true, &counted));
        assert!(!single_requested(2, job, true, &counted));
        assert!(!single_requested(
            3,
            Some((3, glam::Vec3::X)),
            false,
            &planned
        ));
    }

    #[test]
    fn clip_probe_depth_is_one_shot_and_does_not_follow_a_skipped_draw() {
        let t = Ticket { frame: 42, face: 5 };
        let mut r = Retention::default();
        assert_eq!(r.on_encode(41, Some(5)), StoreOp::Discard);
        r.arm(t).unwrap();
        assert!(r.arm(t).is_err());
        assert_eq!(r.on_encode(42, Some(5)), StoreOp::Store);
        assert!(r.stored);
        assert_eq!(r.on_encode(42, Some(5)), StoreOp::Discard);
        assert!(!r.stored);
        for (frame, face) in [(43, Some(5)), (42, Some(0)), (42, None)] {
            r.arm(t).unwrap();
            assert_eq!(r.on_encode(frame, face), StoreOp::Discard);
            assert_eq!(r.on_encode(42, Some(5)), StoreOp::Discard);
        }
    }

    #[test]
    fn cancelled_probe_depth_cannot_release_another_frame() {
        let t = Ticket { frame: 17, face: 2 };
        let mut r = Retention::default();
        r.arm(t).unwrap();
        r.release(t);
        assert_eq!(r.on_encode(17, Some(2)), StoreOp::Discard);
        r.arm(Ticket { frame: 18, ..t }).unwrap();
        r.release(t);
        assert_eq!(r.on_encode(18, Some(2)), StoreOp::Store);
    }

    #[test]
    fn layer_copies_strip_padding_without_losing_rows_or_alpha() {
        for (width, bpp) in [(128, 2), (129, 2), (63, 4), (5, 8)] {
            let p = Plane::new(width, 3, bpp).unwrap();
            assert_eq!(p.pitch % wgpu::COPY_BYTES_PER_ROW_ALIGNMENT, 0);
            let mut bytes = vec![0xff; p.bytes() as usize];
            let mut expected = vec![];
            for y in 0..p.height {
                for x in 0..p.row {
                    let v = (x + 3 * y) as u8;
                    bytes[(y * p.pitch + x) as usize] = v;
                    expected.push(v);
                }
            }
            assert!(p.pack(bytes[1..].to_vec()).is_err());
            assert_eq!(p.pack(bytes).unwrap(), expected);
        }
    }

    #[test]
    #[ignore = "requires a native GPU adapter with depth-layer copies"]
    fn vsm_clip_depth_copy_keeps_the_fourth_layer_and_same_encoder_bins_gpu() -> Result<()> {
        use wgpu::util::DeviceExt;
        let options = crate::GpuOptions::default();
        let ctx = GpuContext::new(GpuContext::create_instance(&options), None, options)?;
        let d = &ctx.device;
        let depth = d.create_texture(&wgpu::TextureDescriptor {
            label: Some("four sun layers"),
            size: wgpu::Extent3d {
                width: 132,
                height: 132,
                depth_or_array_layers: 4,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: TextureFormat::Depth16Unorm,
            usage: TextureUsages::RENDER_ATTACHMENT | TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let input = Input::virtual_sun(&depth)?;
        let extra = virtual_shadow::DepthStamp::BYTES;
        let words = vec![0x52u8; extra as usize];
        let bins = d.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("current bin words"),
            contents: &words,
            usage: wgpu::BufferUsages::COPY_SRC,
        });
        let offset = input.plane.bytes();
        let staging = d.create_buffer(&wgpu::BufferDescriptor {
            label: Some("clip depth test"),
            size: offset + extra,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut enc = d.create_command_encoder(&Default::default());
        for (layer, clear) in [(0, 0.), (3, 1.)] {
            let view = depth.create_view(&wgpu::TextureViewDescriptor {
                base_array_layer: layer,
                array_layer_count: Some(1),
                dimension: Some(wgpu::TextureViewDimension::D2),
                ..Default::default()
            });
            let _pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("distinct cascade and atlas"),
                color_attachments: &[],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(clear),
                        store: StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
        }
        input.copy(&mut enc, &staging, 0);
        enc.copy_buffer_to_buffer(&bins, 0, &staging, offset, extra);
        ctx.queue.submit([enc.finish()]);
        let mut raw = crate::read_mapped(&ctx, &staging)?;
        assert_eq!(raw.split_off(offset as usize), words);
        let pixels = input.plane.pack(raw)?;
        assert_eq!(pixels.len(), 132 * 132 * 2);
        assert!(pixels.iter().all(|&v| v == 0xff));
        Ok(())
    }

    #[test]
    fn shadow_extent_is_bounded_even_if_the_render_target_changes() {
        assert_eq!(Plane::new(4096, 4096, 2).unwrap().bytes(), 32 * 1024 * 1024);
        assert_eq!(Plane::new(8192, 8192, 2).unwrap().bytes(), MAX_BYTES);
        assert!(Plane::new(8193, 1, 2).is_err());
        assert!(Plane::new(1, 0, 2).is_err());
    }
}
