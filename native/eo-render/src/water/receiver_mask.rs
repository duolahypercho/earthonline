//! Diagnostic sea receivers on one still. No PPR hit test or post-glass visibility claim.
use super::{DRAW_ARGS_OFFSET, WaterGpu};
use anyhow::{Result, ensure};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{io::Read, path::Path};

const SIZE: [u32; 2] = [1920, 1080];
const PFM_HEADER: &[u8] = b"PF\n1920 1080\n-1.0\n";

/// Move the target out with its candidate. Unselected targets are dropped without readback.
pub struct WaterMask {
    pub(super) target: wgpu::Texture,
    pub(super) projection: Option<[String; 3]>,
    pub(super) generation: u64,
    pub(super) frame: usize,
    pub(super) scene_frame: u64,
    pub(super) water_frame: u64,
}

pub(super) fn requested() -> bool {
    crate::scene_light::enabled()
        && std::env::var_os("EO_LAB_WATER_MASK").as_deref() == Some(std::ffi::OsStr::new("1"))
}

impl WaterGpu {
    /// Called only by the lazy candidate closure. The preceding pass only read depth,
    /// the opaque scene copy, camera, patches and projected reflection buffer. Its
    /// glass and spray wrote HDR, which fs_copy does not read. Repeat just the sea.
    pub(super) fn replay_copy(
        &self,
        enc: &mut wgpu::CommandEncoder,
        look: &crate::look::LookGpu,
        bg: &wgpu::BindGroup,
        hdr: &wgpu::Texture,
        depth: &wgpu::TextureView,
        viewport: [u32; 2],
    ) -> Result<(wgpu::Texture, Option<[String; 3]>)> {
        let probe = self.projected.as_ref();
        ensure!(super::projected::requested() == probe.is_some(),
            "water projection witness missing, debug mode or incompatible shader variant");
        let z = depth.texture();
        ensure!(hdr.format() == wgpu::TextureFormat::Rgba16Float
            && hdr.sample_count() == 1 && z.sample_count() == 1
            && hdr.size().depth_or_array_layers == 1 && z.size().depth_or_array_layers == 1
            && [hdr.width(), hdr.height()] == SIZE && [z.width(), z.height()] == SIZE
            && viewport == SIZE, "water mask requires a full-size single-sample 1920x1080 copy draw");
        let target = self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("shot-water-receiver"),
            size: hdr.size(),
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: hdr.format(),
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let view = target.create_view(&Default::default());
        {
            let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("shot-water-receiver"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color { r: 0., g: 0., b: 0., a: -1. }),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: depth, depth_ops: None, stencil_ops: None,
                }),
                timestamp_writes: crate::pass_stamps::stamp("shot-water-receiver").render(),
                occlusion_query_set: None,
                multiview_mask: None,
            });
            // Full attachment viewport and scissor, as in the original pass.
            pass.set_pipeline(probe.map_or(&self.draw_copy, |p| &p.pipe));
            pass.set_bind_group(0, bg, &[]);
            look.bind_main(&mut pass);
            pass.set_index_buffer(self.index_buf.slice(..), wgpu::IndexFormat::Uint32);
            pass.draw_indexed_indirect(&self.count_buf, DRAW_ARGS_OFFSET);
        }
        Ok((target, probe.map(|p| p.hashes.clone())))
    }
}

// fs_copy writes exactly +1 alpha with replacement blending. Only the untouched
// clear contains -1. A zero-filled or incompatible readback must fail closed.
fn pgm(bytes: &[u8], [w, h]: [u32; 2]) -> Result<(Vec<u8>, usize)> {
    ensure!(bytes.len() == w as usize * h as usize * 8, "water mask size mismatch");
    let mut image = format!("P5\n{w} {h}\n255\n").into_bytes();
    image.reserve_exact(bytes.len() / 8);
    let mut count = 0;
    for pixel in bytes.chunks_exact(8) {
        match u16::from_le_bytes([pixel[6], pixel[7]]) {
            0xbc00 => image.push(0),
            0x3c00 => {
                image.push(255);
                count += 1;
            }
            alpha => anyhow::bail!("unexpected water replay alpha {alpha:#06x}"),
        }
    }
    Ok((image, count))
}

fn pfm_hash(file: &Path) -> Result<String> {
    let mut input = std::fs::File::open(file)?;
    let mut header = [0; PFM_HEADER.len()];
    input.read_exact(&mut header)?;
    ensure!(header.as_slice() == PFM_HEADER, "water replay and scene PFM extents differ");
    let mut hash = Sha256::new();
    hash.update(header);
    let mut size = 0;
    let mut chunk = [0u8; 16384];
    loop {
        let n = input.read(&mut chunk)?;
        if n == 0 { break; }
        hash.update(&chunk[..n]);
        size += n;
    }
    ensure!(size == SIZE[0] as usize * SIZE[1] as usize * 12, "water replay paired with invalid PFM");
    Ok(hash.finalize().iter().map(|b| format!("{b:02x}")).collect())
}

impl WaterMask {
    /// Read only the winning target, inside the shot's existing GPU turn.
    pub fn write(self, ctx: &crate::GpuContext, png: &Path, ppr: &Value, scene: &Value) -> Result<Value> {
        ensure!(ppr["generation"] == self.generation && ppr["shot_frame"] == self.frame
            && ppr["water_frame"] == self.water_frame && ppr["scene_frame"] == self.scene_frame
            && scene["frames_noted"] == self.scene_frame && ppr["active_size"] == json!(SIZE)
            && ppr["receiver_path"] == "copy" && ppr["receiver_encoded"] == true
            && crate::scene_light::recorded_frame() == Some(self.scene_frame),
            "water mask does not belong to the saved PPR and scene frame");
        let [width, height] = SIZE;
        let row = width * 8; // 15360 is a multiple of COPY_BYTES_PER_ROW_ALIGNMENT.
        let buf = ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("shot-water-mask-readback"),
            size: u64::from(row) * u64::from(height),
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut enc = ctx.device.create_command_encoder(&Default::default());
        enc.copy_texture_to_buffer(
            self.target.as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer: &buf,
                layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(row), rows_per_image: Some(height) },
            },
            self.target.size(),
        );
        crate::pace::submit(&ctx.queue, [enc.finish()]);
        let replay = crate::read_mapped(ctx, &buf)?;
        let (bytes, count) = pgm(&replay, SIZE)?;
        let hits = if let Some([project, draw, probe]) = self.projection {
            let active = ppr["active"].as_bool().ok_or_else(|| anyhow::anyhow!("missing projection decision"))?;
            ensure!(ppr["dispatch_encoded"] == active && ppr["shader_enabled"] == active,
                "inconsistent projection evidence");
            let mut info = super::projected::describe(&replay, SIZE, count, active)?;
            info["project_sha256"] = json!(project);
            info["water_sha256"] = json!(draw);
            info["variant_sha256"] = json!(probe);
            Some(info)
        } else { None };
        drop(replay);
        let pfm_sha256 = pfm_hash(&png.with_extension("scene.pfm"))?;
        let path = png.with_extension("water.pgm");
        std::fs::write(&path, &bytes)?;
        let mut receipt = json!({
            "kind": "water-copy-receiver",
            "scope": "Depth-tested sea copy before glass and spray. Projection hits and final visibility unmeasured.",
            "file": path.file_name().and_then(|s| s.to_str()),
            "rows": "top-to-bottom", "width": width, "height": height, "count": count,
            "generation": self.generation, "frame": self.frame,
            "water_frame": self.water_frame, "scene_frame": self.scene_frame,
            "capture_id": format!("{}-{}-{}", std::process::id(), self.scene_frame, self.generation),
            "sha256": eo_data::tables::sha256_hex(&bytes), "pfm_sha256": pfm_sha256,
        });
        if let Some(hits) = hits {
            receipt["scope"] = json!("Depth-tested sea before glass and spray. See projected_hits for the diagnostic replay.");
            receipt["projected_hits"] = hits;
        }
        Ok(receipt)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn water_ppr_mask_uses_only_alpha_and_keeps_top_row_first() -> Result<()> {
        let mut rgba = [0xff; 32]; // identical RGB, including non-finite values
        for (pixel, alpha) in rgba.chunks_exact_mut(8).zip([0xbc00u16, 0x3c00, 0x3c00, 0x3c00]) {
            pixel[6..].copy_from_slice(&alpha.to_le_bytes());
        }
        let (image, count) = pgm(&rgba, [2, 2])?;
        assert_eq!(count, 3);
        assert_eq!(image.as_slice(), b"P5\n2 2\n255\n\x00\xff\xff\xff");
        assert!(pgm(&rgba[..31], [2, 2]).is_err());
        assert!(pgm(&[0; 32], [2, 2]).is_err());
        Ok(())
    }
}
